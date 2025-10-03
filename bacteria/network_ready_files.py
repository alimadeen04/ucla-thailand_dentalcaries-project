"""
This script aims to create the following datasets
- F2D - Phyla 
- F2F - Phyla
- F2D - Genus 
- F2D - Genus
"""

import pandas as pd

# --- Load the data ---
file_path = 'bacteria_16S_final_ASV_table.csv'  # Change this
df = pd.read_csv(file_path)

# --- Identify sample columns ---
sample_cols = df.columns.tolist()
f2d_cols = [col for col in sample_cols if col.startswith("F2D")]
f2f_cols = [col for col in sample_cols if col.startswith("F2F")]

# --- Identify taxonomic metadata columns (e.g., Phylum, Genus) ---
taxa_cols = ['Phylum', 'Genus']  # Add more if needed

# --- Add pseudocount of 1e-6 to abundance data ---
df[f2d_cols] = df[f2d_cols] + 1e-6
df[f2f_cols] = df[f2f_cols] + 1e-6

# --- Subset the data for each condition ---
df_f2d = df[f2d_cols + taxa_cols].copy()
df_f2f = df[f2f_cols + taxa_cols].copy()

# --- Group by Phylum and sum abundances ---
f2d_phylum = df_f2d.groupby('Phylum')[f2d_cols].sum().reset_index()
f2f_phylum = df_f2f.groupby('Phylum')[f2f_cols].sum().reset_index()

# --- Group by Genus and sum abundances ---
f2d_genus = df_f2d.groupby('Genus')[f2d_cols].sum().reset_index()
f2f_genus = df_f2f.groupby('Genus')[f2f_cols].sum().reset_index()

# --- Save to CSV ---
f2d_phylum.to_csv("bacteria_F2D_by_phylum.csv", index=False)
f2f_phylum.to_csv("bacteria_F2F_by_phylum.csv", index=False)
f2d_genus.to_csv("bacteria_F2D_by_genus.csv", index=False)
f2f_genus.to_csv("bacteria_F2F_by_genus.csv", index=False)

print("✅ Files saved: F2D_by_phylum.csv, F2F_by_phylum.csv, F2D_by_genus.csv, F2F_by_genus.csv")
