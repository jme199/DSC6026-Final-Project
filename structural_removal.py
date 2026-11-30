from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import shortest_path

BASE_DIR = Path(__file__).resolve().parent
EDGE_CANDIDATES = [
    BASE_DIR / "facebook_edges.csv",
    BASE_DIR / "data" / "facebook_edges.csv",
]
CENTRALITY_CANDIDATES = [
    BASE_DIR / "centrality_scores.csv",
    BASE_DIR / "data" / "centrality_scores.csv",
]
FIGURE_DIR = BASE_DIR / "robustness_figures"
REPORT_DIR = BASE_DIR / "report"

EXPECTED_NODES = 4039
EXPECTED_EDGES = 88234
TOP_K = 20
RANDOM_REPETITIONS = 50
SOURCE_BATCH_SIZE = 128
SEED_SELECTION_BASE = 602600
RANDOM_REMOVAL_BASE = 602700


def locate_file(candidates: list[Path], filename: str) -> Path:
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Required input file '{filename}' was not found. "
        f"Place it in the project root or the data directory."
    )


def load_inputs() -> tuple[nx.Graph, pd.DataFrame]:
    edge_path = locate_file(EDGE_CANDIDATES, "facebook_edges.csv")
    centrality_path = locate_file(CENTRALITY_CANDIDATES, "centrality_scores.csv")

    edges = pd.read_csv(edge_path)
    centrality = pd.read_csv(centrality_path)

    required_edges = {"Source", "Target"}
    required_centrality = {
        "Node_ID", "Betweenness", "Betweenness_Rank",
        "PageRank", "PageRank_Rank"
    }
    if not required_edges.issubset(edges.columns):
        raise ValueError("facebook_edges.csv must contain Source and Target.")
    if not required_centrality.issubset(centrality.columns):
        raise ValueError(
            "centrality_scores.csv must contain Node_ID, Betweenness, "
            "Betweenness_Rank, PageRank, and PageRank_Rank."
        )

    edges = edges[["Source", "Target"]].astype("int64")
    if (edges["Source"] == edges["Target"]).any():
        raise ValueError("Self-loops were found in facebook_edges.csv.")
    canonical = np.sort(edges.to_numpy(dtype=np.int64), axis=1)
    if len(np.unique(canonical, axis=0)) != len(canonical):
        raise ValueError("Duplicate undirected edges were found.")

    graph = nx.Graph()
    graph.add_edges_from(map(tuple, canonical.tolist()))
    graph.add_nodes_from(sorted(centrality["Node_ID"].astype(int).tolist()))

    if graph.number_of_nodes() != EXPECTED_NODES:
        raise ValueError(
            f"Expected {EXPECTED_NODES} nodes; found {graph.number_of_nodes()}."
        )
    if graph.number_of_edges() != EXPECTED_EDGES:
        raise ValueError(
            f"Expected {EXPECTED_EDGES} edges; found {graph.number_of_edges()}."
        )
    if centrality["Node_ID"].nunique() != EXPECTED_NODES:
        raise ValueError("Centrality records do not contain one row per node.")

    centrality["Node_ID"] = centrality["Node_ID"].astype("int64")
    return graph, centrality


def ranked_top_nodes(
    centrality: pd.DataFrame, score_column: str, rank_column: str
) -> list[int]:
    ordered = centrality.sort_values(
        [rank_column, "Node_ID"], ascending=[True, True], kind="mergesort"
    )
    nodes = ordered.head(TOP_K)["Node_ID"].astype(int).tolist()
    if len(nodes) != TOP_K:
        raise ValueError(f"Could not identify {TOP_K} nodes for {rank_column}.")
    return nodes


def select_intervention_nodes(
    all_nodes: list[int], pagerank_nodes: list[int], betweenness_nodes: list[int],
    trial_id: int
) -> tuple[list[int], list[int]]:
    eligible = sorted(set(all_nodes) - set(pagerank_nodes) - set(betweenness_nodes))
    if len(eligible) < TOP_K:
        raise ValueError("Not enough eligible nodes for initial seed selection.")
    seed_rng = np.random.default_rng(SEED_SELECTION_BASE + trial_id)
    initial_seeds = seed_rng.choice(eligible, size=TOP_K, replace=False).tolist()

    removable = sorted(set(all_nodes) - set(initial_seeds))
    removal_rng = np.random.default_rng(RANDOM_REMOVAL_BASE + trial_id)
    random_removed = removal_rng.choice(
        removable, size=TOP_K, replace=False
    ).tolist()
    return sorted(initial_seeds), sorted(random_removed)


def largest_component(graph: nx.Graph) -> nx.Graph:
    components = list(nx.connected_components(graph))
    if not components:
        return nx.Graph()
    selected = max(components, key=lambda component: (len(component), -min(component)))
    return graph.subgraph(selected).copy()


def exact_average_shortest_path_gcc(graph: nx.Graph) -> float:
    gcc = largest_component(graph)
    nodes = sorted(gcc.nodes())
    n = len(nodes)
    if n <= 1:
        return 0.0

    index = {node: position for position, node in enumerate(nodes)}
    rows, cols = [], []
    for source, target in gcc.edges():
        i, j = index[source], index[target]
        rows.extend((i, j))
        cols.extend((j, i))
    adjacency = csr_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=(n, n)
    )

    distance_sum = 0.0
    for start in range(0, n, SOURCE_BATCH_SIZE):
        source_indices = np.arange(start, min(start + SOURCE_BATCH_SIZE, n))
        distances = shortest_path(
            adjacency, directed=False, unweighted=True, indices=source_indices
        )
        distance_sum += float(np.sum(distances[np.isfinite(distances)]))
    return distance_sum / (n * (n - 1))


def calculate_structure(
    original_graph: nx.Graph, removed_nodes: list[int], strategy: str,
    trial_id: int | None
) -> dict:
    remaining = original_graph.copy()
    remaining.remove_nodes_from(removed_nodes)
    components = list(nx.connected_components(remaining))
    gcc = largest_component(remaining)
    gcc_size = gcc.number_of_nodes()
    gcc_fraction = gcc_size / EXPECTED_NODES
    path_length = exact_average_shortest_path_gcc(remaining)

    return {
        "Trial_ID": trial_id,
        "Removal_Strategy": strategy,
        "Removed_Nodes": json.dumps(sorted(int(node) for node in removed_nodes)),
        "GCC_Size": int(gcc_size),
        "GCC_Fraction": float(gcc_fraction),
        "Num_Components": int(len(components)),
        "Avg_Path_Length": float(path_length),
    }


def run_experiment(graph: nx.Graph, centrality: pd.DataFrame) -> pd.DataFrame:
    all_nodes = sorted(graph.nodes())
    pagerank_top20 = ranked_top_nodes(
        centrality, "PageRank", "PageRank_Rank"
    )
    betweenness_top20 = ranked_top_nodes(
        centrality, "Betweenness", "Betweenness_Rank"
    )

    records = [
        calculate_structure(graph, [], "Original", None),
        calculate_structure(graph, pagerank_top20, "PageRank_Top20", None),
        calculate_structure(graph, betweenness_top20, "Betweenness_Top20", None),
    ]

    for trial_id in range(RANDOM_REPETITIONS):
        _, random_removed = select_intervention_nodes(
            all_nodes, pagerank_top20, betweenness_top20, trial_id
        )
        records.append(
            calculate_structure(
                graph, random_removed, "Random_20", trial_id
            )
        )
        if (trial_id + 1) % 5 == 0:
            print(f"Completed random removal trials: {trial_id + 1}/{RANDOM_REPETITIONS}")

    results = pd.DataFrame(records)
    results.to_csv(
        BASE_DIR / "structural_removal_results.csv",
        index=False, float_format="%.17g"
    )
    return results


def create_summary(results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metric_columns = ["GCC_Size", "GCC_Fraction", "Num_Components", "Avg_Path_Length"]
    for strategy in ["Original", "PageRank_Top20", "Betweenness_Top20", "Random_20"]:
        subset = results[results["Removal_Strategy"] == strategy]
        row = {
            "Removal_Strategy": strategy,
            "Repetitions": int(len(subset)),
        }
        for metric in metric_columns:
            values = subset[metric].astype(float)
            row[f"{metric}_Mean"] = float(values.mean())
            row[f"{metric}_SD"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            row[f"{metric}_Min"] = float(values.min())
            row[f"{metric}_Max"] = float(values.max())
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(
        BASE_DIR / "structural_removal_summary.csv",
        index=False, float_format="%.17g"
    )
    return summary


def create_figures(results: pd.DataFrame) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    order = ["Original", "PageRank_Top20", "Betweenness_Top20", "Random_20"]
    labels = ["Original", "PageRank Top-20", "Betweenness Top-20", "Random 20"]
    metrics = [
        ("GCC_Size", "GCC size (nodes)", "gcc_size_comparison.png"),
        ("GCC_Fraction", "GCC fraction of original network", "gcc_fraction_comparison.png"),
        ("Num_Components", "Number of connected components", "component_count_comparison.png"),
        ("Avg_Path_Length", "Average shortest path length in GCC", "gcc_average_path_comparison.png"),
    ]

    for metric, ylabel, filename in metrics:
        data = [
            results.loc[results["Removal_Strategy"] == strategy, metric].to_numpy()
            for strategy in order
        ]
        fig, ax = plt.subplots(figsize=(9, 6))
        ax.boxplot(data, labels=labels, showmeans=True)
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " After Node Removal")
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURE_DIR / filename, dpi=220, bbox_inches="tight")
        plt.close(fig)

    random_data = results[results["Removal_Strategy"] == "Random_20"]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.plot(random_data["Trial_ID"], random_data["GCC_Fraction"], marker="o", linewidth=1)
    ax.set_xlabel("Trial ID")
    ax.set_ylabel("GCC fraction of original network")
    ax.set_title("GCC Fraction Across Random Removal Trials")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "random_removal_gcc_trials.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_report(results: pd.DataFrame, summary: pd.DataFrame) -> None:
    baseline = results.loc[results["Removal_Strategy"] == "Original"].iloc[0]
    random_rows = results[results["Removal_Strategy"] == "Random_20"]
    targeted = results[results["Removal_Strategy"].isin(
        ["PageRank_Top20", "Betweenness_Top20"]
    )]

    lines = [
        "# Node Removal and Network Robustness",
        "",
        "## 1. Method",
        "",
        "The analysis uses the standardized undirected, unweighted Facebook network "
        "with 4,039 nodes and 88,234 edges. PageRank and betweenness rankings were "
        "taken directly from `centrality_scores.csv`. The top 20 nodes under each "
        "ranking were removed once. A further 20 nodes were selected uniformly at "
        "random and removed in 50 independent trials.",
        "",
        "For each random trial, the protocol-defined initial seed set was generated "
        "using `602600 + Trial_ID`. Randomly removed nodes were sampled from the "
        "remaining node set using `602700 + Trial_ID`, excluding those initial seeds. "
        "This preserves the intervention-node selection rule shared with the paired "
        "diffusion experiment.",
        "",
        "The original graph was evaluated once as the baseline. The resulting "
        "experiment contains 53 structural records.",
        "",
        "## 2. Evaluation Metrics",
        "",
        "- **GCC size:** number of nodes in the largest connected component.",
        "- **GCC fraction:** GCC size divided by the original network size (4,039).",
        "- **Number of components:** number of connected components after removal.",
        "- **Average shortest path length:** exact unweighted average over ordered "
        "node pairs within the GCC. Shortest-path calculations were processed in "
        "batches of 128 source nodes.",
        "",
        "When multiple components had the same maximum size, the component with "
        "the smallest minimum node ID was selected.",
        "",
        "## 3. Results",
        "",
        "| Removal strategy | Repetitions | GCC size (mean ± SD) | GCC fraction (mean ± SD) | Components (mean ± SD) | Average path length (mean ± SD) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['Removal_Strategy']} | {int(row['Repetitions'])} | "
            f"{row['GCC_Size_Mean']:.2f} ± {row['GCC_Size_SD']:.2f} | "
            f"{row['GCC_Fraction_Mean']:.4f} ± {row['GCC_Fraction_SD']:.4f} | "
            f"{row['Num_Components_Mean']:.2f} ± {row['Num_Components_SD']:.2f} | "
            f"{row['Avg_Path_Length_Mean']:.4f} ± {row['Avg_Path_Length_SD']:.4f} |"
        )

    lines.extend([
        "",
        "## 4. Interpretation",
        "",
        f"The original network contains a GCC of {int(baseline['GCC_Size'])} nodes "
        f"({baseline['GCC_Fraction']:.4f} of the original network), with "
        f"{int(baseline['Num_Components'])} connected component(s) and an average "
        f"GCC path length of {baseline['Avg_Path_Length']:.4f}.",
        "",
    ])

    for _, row in targeted.iterrows():
        lines.append(
            f"- **{row['Removal_Strategy']}:** GCC size changed to "
            f"{int(row['GCC_Size'])} nodes ({row['GCC_Fraction']:.4f} of the original "
            f"network); the remaining graph has {int(row['Num_Components'])} "
            f"components and GCC average path length {row['Avg_Path_Length']:.4f}."
        )

    lines.extend([
        "",
        f"Across 50 random removals, the mean GCC size was "
        f"{random_rows['GCC_Size'].mean():.2f} ± "
        f"{random_rows['GCC_Size'].std(ddof=1):.2f} nodes, and the mean GCC fraction "
        f"was {random_rows['GCC_Fraction'].mean():.4f} ± "
        f"{random_rows['GCC_Fraction'].std(ddof=1):.4f}.",
        "",
        "The targeted-removal results should be compared with the random-removal "
        "distribution to assess structural vulnerability. These measurements describe "
        "network connectivity under node deletion; they do not by themselves establish "
        "changes in information diffusion.",
        "",
        "## 5. Figures",
        "",
        "The figures are saved in `robustness_figures/`: `gcc_size_comparison.png`, "
        "`gcc_fraction_comparison.png`, `component_count_comparison.png`, "
        "`gcc_average_path_comparison.png`, and `random_removal_gcc_trials.png`.",
        "",
    ])
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "D_network_robustness.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    start = time.time()
    print("Loading standardized network and centrality data...")
    graph, centrality = load_inputs()
    print(
        f"Validated network: {graph.number_of_nodes()} nodes, "
        f"{graph.number_of_edges()} edges"
    )

    print("Running structural node-removal experiments...")
    results = run_experiment(graph, centrality)

    print("Generating summary, figures, and report...")
    summary = create_summary(results)
    create_figures(results)
    write_report(results, summary)

    print(f"Completed {len(results)} structural records.")
    print(f"Elapsed time: {(time.time() - start) / 60:.2f} minutes")
    print("Generated: structural_removal_results.csv")
    print("Generated: structural_removal_summary.csv")
    print("Generated: robustness_figures/")
    print("Generated: report/D_network_robustness.md")


if __name__ == "__main__":
    main()
