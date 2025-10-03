import pandas as pd

# Load your genus CSV
df = pd.read_csv('bacteria_F2F_by_genus.csv')

# Rename the first column to "#OTU ID" (required by FastSpar)
df = df.rename(columns={df.columns[0]: "#OTU ID"})

# Save as tab-delimited (TSV)
df.to_csv('bacteria_F2F_by_genus.tsv', sep='\t', index=False)

print("✅ Converted to BIOM-style TSV: bacteria_F2F_by_genus.tsv")
