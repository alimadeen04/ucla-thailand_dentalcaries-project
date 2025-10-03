# Oral Microbiome Cross-Kingdom Networks (Thailand Cohort)

This project investigates **bacteria–fungi interactions in the oral microbiome** of one-year-old children from Thailand, aiming to predict risk of future **dental caries**. The analysis builds on **16S rRNA (bacterial)** and **ITS (fungal)** sequencing data.

## Background
- Dental caries is one of the most common childhood diseases, influenced by complex microbial communities.
- Most microbiome studies focus only on bacteria. This project expands to include **cross-kingdom (bacteria–fungi) associations**.
- Inspired by Gao et al. (2021), which studied microbial community resilience via network complexity.

## Methods
- **Raw FASTQ processing** with quality control and trimming.
- **Co-occurrence network construction** using [FastSpar](https://github.com/scwatts/fastspar).
- Built three types of networks:
  - **Bacteria–Bacteria**
  - **Fungi–Fungi**
  - **Bacteria–Fungi (cross-kingdom)**
- Comparative analysis between **caries-free** and **caries** groups.

## Key Analyses
- Node-level metrics (degree, betweenness, eigenvector centrality).
- Global network properties (density, modularity, resilience).
- Edge rewiring and Jaccard similarity to quantify **cross-kingdom robustness**.
- Identification of **keystone taxa**.

## Results
- Caries networks showed a higher dominance of **fungi–fungi edges**.
- Cross-kingdom ratio shifts suggest altered microbial cooperation in caries.
- Highlighted fungal taxa as potential early indicators of disease risk.

## Tools & Environment
- Python (`networkx`, `pandas`, `matplotlib`)
- R (`igraph`, `NetCoMi`)
- Cytoscape for network visualization

## Authors
Alima Deen (Cornell University) – UCLA BIG Summer 2025
