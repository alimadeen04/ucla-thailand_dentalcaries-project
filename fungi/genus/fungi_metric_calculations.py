import pandas as pd
import networkx as nx
import numpy as np
from scipy.linalg import eigvalsh
from networkx.algorithms import community

# ------------ spectral helpers ------------
def _filtered_graph_for_spectral(G, mode="positive", weight_key="weight"):
    """
    Build the graph used for spectral metrics.
      mode='positive' -> keep only edges with w>0
      mode='abs'      -> use |w|
      mode='none'     -> unweighted (weight=1)
    Keeps all nodes; removes self-loops.
    """
    H = nx.Graph()
    H.add_nodes_from(G.nodes())
    for u, v, d in G.edges(data=True):
        w = float(d.get(weight_key, 1.0))
        if mode == "positive":
            if w <= 0:
                continue
        elif mode == "abs":
            w = abs(w)
        elif mode == "none":
            w = 1.0
        H.add_edge(u, v, weight=w)
    H.remove_edges_from(nx.selfloop_edges(H))
    return H

def _laplacian_fiedler_scipy(H):
    """Return (lambda2, lambda_min, lambda_max) for connected H using SciPy eigvalsh."""
    n = H.number_of_nodes()
    if n < 2:
        return 0.0, 0.0, 0.0
    # dense Laplacian; SciPy eigvalsh expects ndarray (not matrix)
    L = nx.laplacian_matrix(H, weight="weight").astype(float).toarray()
    vals = eigvalsh(L)           # sorted ascending
    # clip tiny numerical zeros
    vals[np.isclose(vals, 0.0, atol=1e-12)] = 0.0
    lam2 = float(vals[1]) if len(vals) > 1 else 0.0
    return lam2, float(vals[0]), float(vals[-1])

# ------------ metrics ------------
def compute_spectral_metrics(G, mode="positive", weight_key="weight"):
    """
    Returns:
      - fiedler_value        : whole-graph λ2 (0 if fragmented)
      - fiedler_value_LCC    : λ2 on largest connected component
      - num_zero_eigenvalues : #components in filtered graph
      - smallest_eigenvalue  : Laplacian min eigenvalue on LCC
      - largest_eigenvalue   : Laplacian max eigenvalue on LCC
    """
    if G.number_of_nodes() < 2:
        return {
            "fiedler_value": np.nan,
            "fiedler_value_LCC": np.nan,
            "num_zero_eigenvalues": np.nan,
            "largest_eigenvalue": np.nan,
            "smallest_eigenvalue": np.nan,
        }

    H = _filtered_graph_for_spectral(G, mode=mode, weight_key=weight_key)
    if H.number_of_nodes() == 0:
        return {
            "fiedler_value": np.nan,
            "fiedler_value_LCC": np.nan,
            "num_zero_eigenvalues": np.nan,
            "largest_eigenvalue": np.nan,
            "smallest_eigenvalue": np.nan,
        }

    comps = list(nx.connected_components(H)) if H.number_of_edges() > 0 else [{n} for n in H.nodes()]
    k = len(comps)

    # whole-graph λ2
    if k > 1:
        fiedler_full = 0.0
    else:
        fiedler_full, _, _ = _laplacian_fiedler_scipy(H)

    # LCC λ2 (cohesion inside biggest component)
    C = max(comps, key=len)
    S = H.subgraph(C).copy()
    if S.number_of_edges() == 0:
        fiedler_LCC, smallest_L, largest_L = 0.0, 0.0, 0.0
    else:
        fiedler_LCC, smallest_L, largest_L = _laplacian_fiedler_scipy(S)

    return {
        "fiedler_value": fiedler_full,
        "fiedler_value_LCC": fiedler_LCC,
        "num_zero_eigenvalues": k,
        "largest_eigenvalue": largest_L,
        "smallest_eigenvalue": smallest_L,
    }

def compute_modularity_metrics(G):
    try:
        comms = list(community.greedy_modularity_communities(G, weight="weight"))
        return {"modularity_score": community.modularity(G, comms, weight="weight"),
                "num_communities": len(comms)}
    except Exception:
        return {"modularity_score": np.nan, "num_communities": np.nan}

def compute_global_metrics(G):
    degrees = dict(G.degree())
    global_metrics = {
        "num_nodes": G.number_of_nodes(),
        "num_edges": G.number_of_edges(),
        "density": nx.density(G),  # <-- added here
        "avg_degree": np.mean(list(degrees.values())) if degrees else np.nan,
        "avg_degree_centrality": np.mean(list(nx.degree_centrality(G).values())) if G.number_of_nodes() else np.nan,
        "avg_closeness_centrality": np.mean(list(nx.closeness_centrality(G).values())) if G.number_of_nodes() else np.nan,
        "avg_eigenvector_centrality": np.mean(list(nx.eigenvector_centrality_numpy(G, weight='weight').values())) if G.number_of_nodes() else np.nan,
        "avg_clustering_coefficient": nx.average_clustering(G, weight="weight") if G.number_of_nodes() else np.nan,
    }

    try:
        global_metrics["graph_diameter"] = nx.diameter(G)
    except nx.NetworkXError:
        global_metrics["graph_diameter"] = np.nan
    try:
        global_metrics["avg_path_length"] = nx.average_shortest_path_length(G)
    except nx.NetworkXError:
        global_metrics["avg_path_length"] = np.nan

    # >>> spectral + modularity
    global_metrics.update(compute_spectral_metrics(G, mode="positive", weight_key="weight"))
    global_metrics.update(compute_modularity_metrics(G))
    return global_metrics

def compute_node_metrics(G):
    try:
        ev = nx.eigenvector_centrality_numpy(G, weight="weight")
    except Exception:
        ev = nx.eigenvector_centrality(G, weight="weight", max_iter=1000)

    # Build dataframe
    df = pd.DataFrame({
        "node": list(G.nodes()),
        "degree_centrality": pd.Series(nx.degree_centrality(G)),
        "closeness_centrality": pd.Series(nx.closeness_centrality(G)),
        "eigenvector_centrality": pd.Series(ev),
        "clustering_coefficient": pd.Series(nx.clustering(G, weight="weight")),
    })

    # Find max for each metric
    metrics = ["degree_centrality", "eigenvector_centrality", "clustering_coefficient", "closeness_centrality"]
    for m in metrics:
        top_row = df.loc[df[m].idxmax()]
        print(f"Highest {m}: Node={top_row['node']}, Value={top_row[m]:.4f}")

    return df

def process_edge_list(edge_file, prefix):
    edges = pd.read_csv(edge_file)
    edges.columns = edges.columns.str.strip()

    # numeric weights + drop self-loops
    G = nx.Graph()
    w = pd.to_numeric(edges["Weight"], errors="coerce").fillna(1.0)
    for s, t, wt in zip(edges["Source"], edges["Target"], w):
        if s == t:
            continue
        G.add_edge(s, t, weight=float(wt))

    global_metrics = compute_global_metrics(G)
    node_metrics = compute_node_metrics(G)

    pd.DataFrame([global_metrics]).to_csv(f"{prefix}_global_metrics.csv", index=False)
    node_metrics.to_csv(f"{prefix}_node_metrics.csv", index=False)

# --- example usage (bacteria–bacteria) ---
healthy_edges = "cytoscape_fungi_F2F.csv"
disease_edges = "cytoscape_fungi_F2D.csv"

process_edge_list(healthy_edges, "healthy")
process_edge_list(disease_edges, "disease")