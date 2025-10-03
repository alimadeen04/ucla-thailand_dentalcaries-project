import pandas as pd

# Load bacterial and fungal tables (rows = samples, columns = taxa)
bacteria = pd.read_csv('bacteria_16S_final_ASV_table.csv', index_col=0)
fungi = pd.read_csv('fungi_ITS_final_ASV_table.csv', index_col=0)

# Define sample and taxonomy columns
sample_cols = [col for col in bacteria.columns if col.startswith("F2F") or col.startswith("F2D")]
tax_col = 'Genus'

# Add kingdom labels
bacteria["Kingdom"] = "Bacteria"
fungi["Kingdom"] = "Fungi"

# Keep only relevant columns
bacteria = bacteria[sample_cols + [tax_col, "Kingdom"]]
fungi = fungi[sample_cols + [tax_col, "Kingdom"]]

# Merge
combined = pd.concat([bacteria, fungi], ignore_index=True)

# Create a combined label like Bacteria__Prevotella
combined["Taxon"] = combined["Kingdom"] + "__" + combined["Genus"]

# Group by Taxon and sum
grouped = combined.groupby("Taxon")[sample_cols].sum()

# Add pseudocount
grouped += 1e-6

# Reset for FastSpar format
grouped = grouped.reset_index()
grouped = grouped.rename(columns={"Taxon": "#OTU ID"})
grouped = grouped[["#OTU ID"] + sample_cols]

# Split by sample type
f2d_cols = ["#OTU ID"] + [col for col in sample_cols if col.startswith("F2D")]
f2f_cols = ["#OTU ID"] + [col for col in sample_cols if col.startswith("F2F")]

# Save
grouped[f2d_cols].to_csv("labeled_bacteria_fungi_F2D_genus.tsv", sep='\t', index=False)
grouped[f2f_cols].to_csv("labeled_bacteria_fungi_F2F_genus.tsv", sep='\t', index=False)

print("✅ Saved genus-level files with domain labels preserved (e.g., Bacteria__ or Fungi__)")




