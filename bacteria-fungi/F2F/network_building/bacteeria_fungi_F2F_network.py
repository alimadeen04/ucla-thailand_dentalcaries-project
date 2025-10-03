import pandas as pd

# Load correlation and p-value matrices
corr = pd.read_csv("correlation.tsv", sep="\t", index_col=0)
pvals = pd.read_csv("pvalues.tsv", sep="\t", index_col=0)

# Define thresholds
pval_threshold = 0.05
corr_threshold = 0.2

# Prepare list for edges
edges = []

for i in corr.index:
    for j in corr.columns:
        if i < j:  # avoid duplicates
            p = pvals.loc[i, j]
            r = corr.loc[i, j]
            if abs(r) >= corr_threshold and p < pval_threshold:
                edges.append([i, j, r])

# Convert to DataFrame
edge_df = pd.DataFrame(edges, columns=["Source", "Target", "Weight"])

# Save to CSV
edge_df.to_csv("cytoscape_bacteria_fungi_F2F.csv", index=False)