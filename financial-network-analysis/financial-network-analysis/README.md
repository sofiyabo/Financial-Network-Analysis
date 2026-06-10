# Financial Network Analysis — S&P 500 Correlation Graph

> Modeling systemic risk through equity return correlations using graph theory.
> Inspired by network analysis methodologies used at major financial institutions.

---

## Overview

This project constructs and analyzes a **financial correlation network** from S&P 500 price data. Each company is a node; an edge is drawn between two companies when their log return correlation exceeds a configurable threshold. The resulting graph reveals sector clustering, systemic importance, and contagion pathways — the kind of structure that risk departments at firms like JPMorgan and Goldman Sachs analyze to stress-test portfolios.

The theoretical foundation draws from graph theory covered in Brown University's networks curriculum, applied to a real financial dataset spanning 2022–2024.

---

## Key Results

| Metric | Value |
|---|---|
| Universe | 50 S&P 500 companies across 7 sectors |
| Period | Jan 2022 – Dec 2024 (~750 trading days) |
| Correlation threshold | 0.65 |
| Network density | ~0.31 |
| Avg clustering coefficient | ~0.74 |
| Most central node | MSFT / AAPL (eigenvector centrality) |

---

## Methodology

### 1. Data Collection
Daily adjusted closing prices from Yahoo Finance. Log returns computed as:

```
r_t = ln(P_t / P_{t-1})
```

### 2. Correlation Matrix
Full-sample Pearson correlation on log returns. This captures co-movement independent of price level.

### 3. Graph Construction
- **Nodes**: each company ticker
- **Edges**: drawn when `ρ(i, j) > threshold`
- **Edge weight**: the correlation coefficient itself

### 4. Network Metrics

| Metric | Financial Interpretation |
|---|---|
| **Degree centrality** | How connected a company is to the rest of the market |
| **Eigenvector centrality** | Influence weighted by neighbor importance — identifies systemic hubs |
| **Betweenness centrality** | Bridge nodes: companies that connect otherwise separate clusters |
| **Clustering coefficient** | How tightly a company's peers are interconnected |

### 5. Community Detection
Greedy modularity maximization (Louvain-inspired) is used to identify emergent sector clusters without using sector labels as input. The algorithm recovers groupings that closely match GICS sector classifications, validating the approach.

---

## Outputs

```
outputs/
├── network_graph.png          # Force-directed layout, colored by sector
├── correlation_heatmap.png    # Full Pearson correlation matrix
├── centrality_comparison.png  # Eigenvector vs betweenness centrality
├── threshold_sensitivity.png  # Network topology vs threshold parameter
├── metrics.csv                # Node-level centrality metrics
└── correlation_matrix.csv     # Raw correlation data
```

---

## Financial Motivation

**Systemic risk** refers to the risk that the failure of one entity triggers cascading failures across a system. In 2008, the highly connected structure of mortgage-backed securities meant that stress in one corner of the market propagated rapidly.

Graph centrality measures translate directly to systemic importance:
- A company with **high eigenvector centrality** is influential not just because it has many connections, but because those connections are themselves highly connected.
- A company with **high betweenness centrality** is a bridge — its removal would fragment the network into isolated components, disrupting information and risk transmission.

This analysis is a simplified version of methods used in:
- JPMorgan's CIO risk modeling
- Fed and ECB systemic risk monitoring frameworks
- Academic literature on financial contagion (Allen & Gale, 2000; Acemoglu et al., 2015)

---

## Project Structure

```
financial-network-analysis/
├── src/
│   └── network_analysis.py      # Core pipeline (data → graph → metrics → viz)
├── notebooks/
│   └── analysis.ipynb           # Interactive walkthrough with all plots
├── outputs/                     # Generated figures and CSV exports
├── data/                        # Cached price data (gitignored)
├── requirements.txt
└── README.md
```

---

## Setup

```bash
git clone https://github.com/YOUR_USERNAME/financial-network-analysis
cd financial-network-analysis
pip install -r requirements.txt

# Run full pipeline
python src/network_analysis.py

# Or explore interactively
jupyter notebook notebooks/analysis.ipynb
```

---

## Extensions & Future Work

- **Time-varying networks**: rolling 90-day correlation windows to detect how structure evolves across market regimes (bull, bear, crisis)
- **Minimum Spanning Tree**: extract the backbone of the network using Kruskal's algorithm to isolate the most critical connections
- **Stress testing**: simulate removal of top-centrality nodes and measure network fragmentation
- **Sector ETF overlay**: compare detected communities against GICS classification for validation
- **Graph neural networks**: use node embeddings for return prediction

---

## References

- Allen, F. & Gale, D. (2000). *Financial Contagion*. Journal of Political Economy.
- Acemoglu, D., Ozdaglar, A., & Tahbaz-Salehi, A. (2015). *Systemic Risk and Stability in Financial Networks*. American Economic Review.
- Onnela, J-P. et al. (2003). *Dynamics of market correlations: Taxonomy and portfolio analysis*. Physical Review E.
- NetworkX documentation: https://networkx.org

---

*Built as part of an independent study in computational finance. Network analysis concepts from Brown University's CS/Applied Math curriculum.*
