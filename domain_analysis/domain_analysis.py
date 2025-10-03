# domain_analysis_bf_ratio.py
import pandas as pd
import numpy as np
from typing import Dict, Tuple

# -----------------------------
# Helpers
# -----------------------------
def _detect_cols(df: pd.DataFrame) -> Tuple[str, str, str]:
    """Return (source_col, target_col, weight_col or None) with case-insensitive matching."""
    low = {c.lower(): c for c in df.columns}
    src = low.get("source") or low.get("from") or list(df.columns)[0]
    tgt = low.get("target") or low.get("to") or list(df.columns)[1]
    w   = low.get("weight") if "weight" in low else None
    return src, tgt, w

def _count_unique_undirected_edges(csv_path: str, positive_only: bool=False) -> int:
    """Count unique undirected edges in a Cytoscape edge table (drop self-loops, optional w>0 filter)."""
    df = pd.read_csv(csv_path)
    src, tgt, w = _detect_cols(df)
    df = df[[src, tgt] + ([w] if w else [])].dropna(subset=[src, tgt])

    # optional: keep only positive-weight edges
    if positive_only and w:
        df[w] = pd.to_numeric(df[w], errors="coerce")
        df = df[df[w] > 0]

    # drop self-loops
    df = df[df[src] != df[tgt]]

    # make undirected canonical pair key
    a = df[src].astype(str)
    b = df[tgt].astype(str)
    key = pd.DataFrame({"u": np.minimum(a, b), "v": np.maximum(a, b)})
    # unique undirected edge count
    return int(len(key.drop_duplicates()))

def _bf_ratio(counts: Dict[str, int]) -> float:
    total = counts["bb"] + counts["ff"] + counts["bf"]
    return float(counts["bf"]) / float(total) if total > 0 else np.nan

# -----------------------------
# Main analysis
# -----------------------------
def cross_kingdom_ratio(healthy_files: Dict[str, str],
                        disease_files: Dict[str, str],
                        positive_only: bool=False) -> pd.DataFrame:
    """
    healthy_files/disease_files: dict with keys 'bb', 'ff', 'bf' -> CSV path
    positive_only: if True, counts only edges with Weight>0 when a Weight column exists
    returns a tidy DataFrame with ratios and counts.
    """
    # Count edges for each domain pair & condition
    healthy_counts = {
        "bb": _count_unique_undirected_edges(healthy_files["bb"], positive_only),
        "ff": _count_unique_undirected_edges(healthy_files["ff"], positive_only),
        "bf": _count_unique_undirected_edges(healthy_files["bf"], positive_only),
    }
    disease_counts = {
        "bb": _count_unique_undirected_edges(disease_files["bb"], positive_only),
        "ff": _count_unique_undirected_edges(disease_files["ff"], positive_only),
        "bf": _count_unique_undirected_edges(disease_files["bf"], positive_only),
    }

    # Compute ratios
    healthy_ratio = _bf_ratio(healthy_counts)
    disease_ratio = _bf_ratio(disease_counts)
    delta = disease_ratio - healthy_ratio  # >0 => cross-kingdom interactions increase in caries

    # Pack results
    rows = []
    rows.append({
        "condition": "healthy",
        "bb_edges": healthy_counts["bb"],
        "ff_edges": healthy_counts["ff"],
        "bf_edges": healthy_counts["bf"],
        "total_edges": sum(healthy_counts.values()),
        "bf_ratio_0to1": healthy_ratio,
    })
    rows.append({
        "condition": "caries",
        "bb_edges": disease_counts["bb"],
        "ff_edges": disease_counts["ff"],
        "bf_edges": disease_counts["bf"],
        "total_edges": sum(disease_counts.values()),
        "bf_ratio_0to1": disease_ratio,
    })
    out = pd.DataFrame(rows)
    out.loc[out["condition"] == "caries", "bf_ratio_delta_vs_healthy"] = delta

    return out

# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    # >>>> UPDATE THESE PATHS <<<<
    healthy_files = {
        "bb": "bacteria/genus/cytoscape_bacteria_F2F.csv",
        "ff": "fungi/genus/cytoscape_fungi_F2F.csv",
        "bf": "bacteria-fungi/cytoscape_bacteria_fungi_F2F.csv",
    }
    disease_files = {
        "bb": "bacteria/genus/cytoscape_bacteria_F2D.csv",
        "ff": "fungi/genus/cytoscape_fungi_F2D.csv",
        "bf": "bacteria-fungi/cytoscape_bacteria_fungi_F2D.csv",
    }

    # Set positive_only=True if you want to count only positive-weight edges when a Weight column exists
    df = cross_kingdom_ratio(healthy_files, disease_files, positive_only=False)
    print(df.to_string(index=False))
    df.to_csv("cross_kingdom_ratio_summary.csv", index=False)

    # Quick readout
    h = df.loc[df.condition == "healthy", "bf_ratio_0to1"].values[0]
    d = df.loc[df.condition == "caries", "bf_ratio_0to1"].values[0]
    print(f"\nCross-kingdom interaction ratio (B-F / total):")
    print(f"  Healthy: {h:.3f}   Caries: {d:.3f}   Δ(caries - healthy): {d - h:+.3f}")
    print("Low ratio → bacteria & fungi are separate; High ratio → strong cross-kingdom interaction.")
