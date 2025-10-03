# batch_bf_community_analysis_with_top3.py
import os
import glob
import pandas as pd
import numpy as np
import networkx as nx
from networkx.algorithms import community as nx_comm
from typing import Tuple, Optional, List

# ----------------- helpers -----------------
def _detect_cols(df: pd.DataFrame) -> Tuple[str, str, Optional[str]]:
    low = {c.lower(): c for c in df.columns}
    src = low.get("source") or low.get("from") or list(df.columns)[0]
    tgt = low.get("target") or low.get("to") or list(df.columns)[1]
    w   = low.get("weight") if "weight" in low else None
    return src, tgt, w

def _kingdom_from_name(n: str) -> str:
    s = str(n).lower()
    if s.startswith("bacteria_") or s.startswith("bact_") or s.startswith("b_") or "bacter" in s:
        return "Bacteria"
    if s.startswith("fungi_") or s.startswith("fungus_") or s.startswith("f_") or "fung" in s:
        return "Fungi"
    return "Unknown"

def load_bf_edges(bf_csv: str, positive_only: bool=False) -> pd.DataFrame:
    df = pd.read_csv(bf_csv)
    src, tgt, w = _detect_cols(df)
    use = [src, tgt] + ([w] if w else [])
    df = df[use].dropna(subset=[src, tgt]).copy()

    if w:
        df[w] = pd.to_numeric(df[w], errors="coerce")
        if positive_only:
            df = df[df[w] > 0]
        df[w] = df[w].fillna(1.0)
    else:
        df["Weight"] = 1.0
        w = "Weight"

    # drop self-loops
    df = df[df[src] != df[tgt]]

    # undirected dedupe
    a = df[src].astype(str)
    b = df[tgt].astype(str)
    key = pd.DataFrame({"u": np.minimum(a, b), "v": np.maximum(a, b)})
    df = df.loc[key.drop_duplicates().index].reset_index(drop=True)

    return df.rename(columns={src: "Source", tgt: "Target", w: "Weight"})

def build_bf_graph(bf_csv: str, positive_only: bool=False, min_degree: int=0) -> nx.Graph:
    df = load_bf_edges(bf_csv, positive_only=positive_only)
    G = nx.Graph()
    for s, t, w in df[["Source", "Target", "Weight"]].itertuples(index=False):
        s = str(s); t = str(t)
        G.add_edge(s, t, weight=float(w))
    for n in G.nodes():
        G.nodes[n]["kingdom"] = _kingdom_from_name(n)

    if min_degree > 0:
        G.remove_nodes_from([n for n, d in G.degree() if d < min_degree])
    return G

# --------------- communities ---------------
def bf_communities(G: nx.Graph, dominance_threshold: float=0.8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Detect communities on the BF graph and label them by composition.
    Adds top 3 most influential taxa per community (eigenvector centrality).
    Returns (community_summary_df, node_assignments_df).
    """
    if G.number_of_nodes() == 0:
        return pd.DataFrame(), pd.DataFrame()

    comms = list(nx_comm.greedy_modularity_communities(G, weight="weight"))
    node2cid = {n: cid for cid, nodes in enumerate(comms) for n in nodes}

    # per-node
    nodes = []
    for n in G.nodes():
        nodes.append({
            "node": n,
            "community_id": node2cid.get(n, -1),
            "kingdom": G.nodes[n].get("kingdom", "Unknown"),
            "degree": G.degree(n),
            "weighted_degree": G.degree(n, weight="weight"),
        })
    node_df = pd.DataFrame(nodes)

    # per-community
    rows = []
    for cid, grp in node_df.groupby("community_id"):
        nodes_in_comm = grp["node"].tolist()
        S = G.subgraph(nodes_in_comm).copy()

        size = len(nodes_in_comm)
        b = int((grp["kingdom"] == "Bacteria").sum())
        f = int((grp["kingdom"] == "Fungi").sum())
        fb = b / size if size else 0.0
        ff = f / size if size else 0.0
        if fb >= dominance_threshold and ff <= (1 - dominance_threshold):
            label = "bacteria-dominant"
        elif ff >= dominance_threshold and fb <= (1 - dominance_threshold):
            label = "fungi-dominant"
        else:
            label = "mixed"

        m = S.number_of_edges()
        dens = (2*m)/(size*(size-1)) if size > 1 else 0.0

        # NEW: compute eigenvector centrality and take top 3
        try:
            ev = nx.eigenvector_centrality_numpy(S, weight="weight")
        except Exception:
            ev = nx.eigenvector_centrality(S, weight="weight", max_iter=1000)

        top_nodes = sorted(ev.items(), key=lambda x: x[1], reverse=True)[:3]
        top3 = ";".join([f"{n}({val:.3f})" for n, val in top_nodes])

        rows.append({
            "community_id": cid,
            "size": size,
            "bacteria_count": b,
            "fungi_count": f,
            "bacteria_fraction": fb,
            "fungi_fraction": ff,
            "label": label,
            "internal_edges": m,
            "internal_density": dens,
            "top3_influential": top3,   # NEW column
        })

    comm_df = pd.DataFrame(rows).sort_values(["label", "size"], ascending=[True, False]).reset_index(drop=True)
    return comm_df, node_df

# --------------- batch runner ---------------
def process_many(files: List[str], condition: str,
                 out_dir: str = "bf_comm_output",
                 positive_only: bool=False,
                 min_degree: int=0,
                 dominance_threshold: float=0.8) -> pd.DataFrame:
    os.makedirs(os.path.join(out_dir, condition), exist_ok=True)
    overview_rows = []

    for fp in files:
        stem = os.path.splitext(os.path.basename(fp))[0]
        G = build_bf_graph(fp, positive_only=positive_only, min_degree=min_degree)
        comm_df, node_df = bf_communities(G, dominance_threshold=dominance_threshold)

        # save per-file results
        comm_path = os.path.join(out_dir, condition, f"{stem}_bf_communities_summary.csv")
        node_path = os.path.join(out_dir, condition, f"{stem}_bf_communities_nodes.csv")
        comm_df.to_csv(comm_path, index=False)
        node_df.to_csv(node_path, index=False)

        # aggregate overview metrics
        n_comms = len(comm_df)
        counts = comm_df["label"].value_counts().to_dict() if not comm_df.empty else {}
        overview_rows.append({
            "condition": condition,
            "file": fp,
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "n_communities": n_comms,
            "n_bacteria_dominant": counts.get("bacteria-dominant", 0),
            "n_fungi_dominant": counts.get("fungi-dominant", 0),
            "n_mixed": counts.get("mixed", 0),
            "mean_internal_density": float(comm_df["internal_density"].mean()) if not comm_df.empty else np.nan,
            "median_internal_density": float(comm_df["internal_density"].median()) if not comm_df.empty else np.nan,
        })

        print(f"[{condition}] {stem}: nodes={G.number_of_nodes()} edges={G.number_of_edges()} "
              f"comms={n_comms}  (mixed={counts.get('mixed',0)}, "
              f"B-dom={counts.get('bacteria-dominant',0)}, F-dom={counts.get('fungi-dominant',0)})")

    return pd.DataFrame(overview_rows)

# --------------------- main ---------------------
if __name__ == "__main__":
    F2D_GLOB = "F2D/cytoscape_bacteria_fungi_F2D.csv"
    F2F_GLOB = "F2F/cytoscape_bacteria_fungi_F2F.csv"

    POSITIVE_ONLY = False
    MIN_DEGREE = 0
    DOMINANCE_THR = 0.80
    OUT_DIR = "bf_comm_output"

    f2d_files = sorted(glob.glob(F2D_GLOB))
    f2f_files = sorted(glob.glob(F2F_GLOB))

    overview_f2d = process_many(f2d_files, "F2D", OUT_DIR, POSITIVE_ONLY, MIN_DEGREE, DOMINANCE_THR) if f2d_files else pd.DataFrame()
    overview_f2f = process_many(f2f_files, "F2F", OUT_DIR, POSITIVE_ONLY, MIN_DEGREE, DOMINANCE_THR) if f2f_files else pd.DataFrame()

    overview = pd.concat([overview_f2d, overview_f2f], ignore_index=True)
    overview.to_csv(os.path.join(OUT_DIR, "bf_communities_overview.csv"), index=False)

    print("\n=== Wrote overview ===")
    print(overview.to_string(index=False))

