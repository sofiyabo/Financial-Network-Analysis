"""
Financial Network Analysis — S&P 500 Correlation Graph
Inspired by systemic risk analysis at major financial institutions.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings("ignore")

# ─── CONFIG ────────────────────────────────────────────────────────────────────

TICKERS = {
    # Technology
    "AAPL": "Tech", "MSFT": "Tech", "GOOGL": "Tech", "NVDA": "Tech",
    "META": "Tech", "AMZN": "Tech", "TSLA": "Tech", "AMD": "Tech",
    "INTC": "Tech", "CRM": "Tech", "ADBE": "Tech", "ORCL": "Tech",

    # Financials
    "JPM": "Financial", "GS": "Financial", "BAC": "Financial", "MS": "Financial",
    "WFC": "Financial", "C": "Financial", "BLK": "Financial", "SCHW": "Financial",

    # Healthcare
    "JNJ": "Healthcare", "UNH": "Healthcare", "PFE": "Healthcare",
    "ABBV": "Healthcare", "MRK": "Healthcare", "TMO": "Healthcare",

    # Consumer Discretionary
    "HD": "Consumer", "MCD": "Consumer", "NKE": "Consumer",
    "SBUX": "Consumer", "TGT": "Consumer", "LOW": "Consumer",

    # Energy
    "XOM": "Energy", "CVX": "Energy", "SLB": "Energy", "COP": "Energy",

    # Industrials
    "CAT": "Industrial", "BA": "Industrial", "GE": "Industrial",
    "HON": "Industrial", "UPS": "Industrial",

    # Communication
    "VZ": "Telecom", "T": "Telecom", "NFLX": "Telecom", "DIS": "Telecom",
}

SECTOR_COLORS = {
    "Tech":       "#4C9BE8",
    "Financial":  "#E8954C",
    "Healthcare": "#5CB85C",
    "Consumer":   "#9B59B6",
    "Energy":     "#E74C3C",
    "Industrial": "#F39C12",
    "Telecom":    "#1ABC9C",
}

CORRELATION_THRESHOLD = 0.60
START_DATE = "2022-01-01"
END_DATE   = "2024-12-31"


# ─── 1. DATA COLLECTION ────────────────────────────────────────────────────────

def fetch_prices(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download adjusted closing prices from Yahoo Finance."""
    print(f"[1/4] Downloading price data for {len(tickers)} tickers...")
    raw = yf.download(tickers, start=start, end=end, auto_adjust=True, progress=False)
    prices = raw["Close"].dropna(axis=1, thresh=int(0.9 * len(raw)))
    print(f"      → {prices.shape[1]} tickers retained after NaN filtering.")
    return prices


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """Convert prices to log returns."""
    return np.log(prices / prices.shift(1)).dropna()


def compute_correlation_matrix(returns: pd.DataFrame) -> pd.DataFrame:
    """Rolling correlation over the full sample."""
    return returns.corr()


# ─── 2. GRAPH CONSTRUCTION ─────────────────────────────────────────────────────

def build_graph(corr_matrix: pd.DataFrame, threshold: float, sectors: dict) -> nx.Graph:
    """
    Create a weighted undirected graph.
    Edge weight = correlation coefficient (only if > threshold).
    """
    print(f"[2/4] Building correlation graph (threshold = {threshold})...")
    G = nx.Graph()

    tickers = corr_matrix.columns.tolist()
    for t in tickers:
        G.add_node(t, sector=sectors.get(t, "Other"))

    edge_count = 0
    for i, t1 in enumerate(tickers):
        for j, t2 in enumerate(tickers):
            if j <= i:
                continue
            corr = corr_matrix.loc[t1, t2]
            if corr > threshold:
                G.add_edge(t1, t2, weight=round(corr, 4))
                edge_count += 1

    print(f"      → {G.number_of_nodes()} nodes, {edge_count} edges.")
    return G


# ─── 3. NETWORK METRICS ────────────────────────────────────────────────────────

def compute_metrics(G: nx.Graph) -> pd.DataFrame:
    """
    Compute centrality and clustering metrics for each node.
    These map directly to systemic importance in financial risk analysis.
    """
    print("[3/4] Computing network metrics...")

    degree_cent    = nx.degree_centrality(G)
    betweenness    = nx.betweenness_centrality(G, weight="weight")
    eigenvector    = nx.eigenvector_centrality(G, weight="weight", max_iter=1000)
    clustering     = nx.clustering(G, weight="weight")
    weighted_degree = {n: sum(d["weight"] for _, _, d in G.edges(n, data=True))
                       for n in G.nodes()}

    df = pd.DataFrame({
        "degree_centrality":      degree_cent,
        "betweenness_centrality": betweenness,
        "eigenvector_centrality": eigenvector,
        "clustering_coeff":       clustering,
        "weighted_degree":        weighted_degree,
        "sector": nx.get_node_attributes(G, "sector"),
    }).sort_values("eigenvector_centrality", ascending=False)

    print("\n  ── Top 10 Systemic Nodes (Eigenvector Centrality) ──")
    print(df[["sector", "eigenvector_centrality", "betweenness_centrality",
              "clustering_coeff"]].head(10).to_string())
    return df


# ─── 4. VISUALISATION ──────────────────────────────────────────────────────────

def visualize_network(G: nx.Graph, metrics: pd.DataFrame, output_path: str):
    """
    Force-directed layout colored by sector.
    Node size ∝ eigenvector centrality.
    Edge opacity ∝ correlation strength.
    """
    print("[4/4] Rendering network graph...")

    fig, ax = plt.subplots(figsize=(18, 14))
    fig.patch.set_facecolor("#0D1117")
    ax.set_facecolor("#0D1117")

    pos = nx.spring_layout(G, weight="weight", seed=42, k=2.5)

    # Node styling
    node_colors = [SECTOR_COLORS.get(G.nodes[n]["sector"], "#888888") for n in G.nodes()]
    node_sizes  = [3000 * metrics.loc[n, "eigenvector_centrality"]
                   if n in metrics.index else 200 for n in G.nodes()]

    # Edges: draw in batches by weight for layered opacity
    edges     = G.edges(data=True)
    edge_list = [(u, v) for u, v, d in edges]
    edge_weights = [d["weight"] for _, _, d in G.edges(data=True)]
    alphas    = [(w - CORRELATION_THRESHOLD) / (1 - CORRELATION_THRESHOLD)
                 for w in edge_weights]

    for (u, v), alpha in zip(edge_list, alphas):
        nx.draw_networkx_edges(
            G, pos, edgelist=[(u, v)], ax=ax,
            width=0.8, alpha=max(0.05, alpha * 0.6),
            edge_color="#AAAAAA",
        )

    # Nodes
    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_color=node_colors,
                           node_size=node_sizes,
                           alpha=0.92, linewidths=1,
                           edgecolors="#FFFFFF")

    # Labels — only for high-centrality nodes to avoid clutter
    top_nodes = metrics.nlargest(20, "eigenvector_centrality").index.tolist()
    labels = {n: n for n in G.nodes() if n in top_nodes}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax,
                            font_size=8, font_color="white",
                            font_weight="bold")

    # Legend
    legend_elements = [
        mpatches.Patch(color=color, label=sector)
        for sector, color in SECTOR_COLORS.items()
    ]
    legend_elements.append(
        Line2D([0], [0], marker='o', color='w', markerfacecolor='white',
               markersize=10, label='Node size = Eigenvector Centrality')
    )
    ax.legend(handles=legend_elements, loc="lower left",
              framealpha=0.2, labelcolor="white", facecolor="#161B22",
              edgecolor="#30363D", fontsize=9)

    ax.set_title(
        "S&P 500 Financial Correlation Network  ·  2022–2024\n"
        f"threshold = {CORRELATION_THRESHOLD}  ·  "
        f"{G.number_of_nodes()} nodes  ·  {G.number_of_edges()} edges",
        color="white", fontsize=13, pad=16,
    )
    ax.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    print(f"      → Saved to {output_path}")
    plt.close()


# ─── PIPELINE ──────────────────────────────────────────────────────────────────

def run():
    tickers = list(TICKERS.keys())

    prices  = fetch_prices(tickers, START_DATE, END_DATE)
    returns = compute_returns(prices)
    corr    = compute_correlation_matrix(returns)

    G       = build_graph(corr, CORRELATION_THRESHOLD, TICKERS)
    metrics = compute_metrics(G)

    metrics.to_csv("outputs/metrics.csv")
    corr.to_csv("outputs/correlation_matrix.csv")
    visualize_network(G, metrics, "outputs/network_graph.png")

    print("\n✓ Analysis complete. Outputs saved to /outputs/")
    return G, metrics, corr


if __name__ == "__main__":
    G, metrics, corr = run()
