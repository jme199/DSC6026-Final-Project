# Node Removal and Network Robustness

## 1. Method

The analysis uses the standardized undirected, unweighted Facebook network with 4,039 nodes and 88,234 edges. PageRank and betweenness rankings were taken directly from `centrality_scores.csv`. The top 20 nodes under each ranking were removed once. A further 20 nodes were selected uniformly at random and removed in 50 independent trials.

For each random trial, the protocol-defined initial seed set was generated using `602600 + Trial_ID`. Randomly removed nodes were sampled from the remaining node set using `602700 + Trial_ID`, excluding those initial seeds. This preserves the intervention-node selection rule shared with the paired diffusion experiment.

The original graph was evaluated once as the baseline. The resulting experiment contains 53 structural records.

## 2. Evaluation Metrics

- **GCC size:** number of nodes in the largest connected component.
- **GCC fraction:** GCC size divided by the original network size (4,039).
- **Number of components:** number of connected components after removal.
- **Average shortest path length:** exact unweighted average over ordered node pairs within the GCC. Shortest-path calculations were processed in batches of 128 source nodes.

When multiple components had the same maximum size, the component with the smallest minimum node ID was selected.

## 3. Results

| Removal strategy | Repetitions | GCC size (mean ± SD) | GCC fraction (mean ± SD) | Components (mean ± SD) | Average path length (mean ± SD) |
|---|---:|---:|---:|---:|---:|
| Original | 1 | 4039.00 ± 0.00 | 1.0000 ± 0.0000 | 1.00 ± 0.00 | 3.6925 ± 0.0000 |
| PageRank_Top20 | 1 | 3698.00 ± 0.00 | 0.9156 ± 0.0000 | 95.00 ± 0.00 | 5.3985 ± 0.0000 |
| Betweenness_Top20 | 1 | 3138.00 ± 0.00 | 0.7769 ± 0.0000 | 95.00 ± 0.00 | 5.2701 ± 0.0000 |
| Random_20 | 50 | 4018.70 ± 2.12 | 0.9950 ± 0.0005 | 1.20 ± 1.41 | 3.6941 ± 0.0080 |

## 4. Interpretation

The original network contains a GCC of 4039 nodes (1.0000 of the original network), with 1 connected component(s) and an average GCC path length of 3.6925.

- **PageRank_Top20:** GCC size changed to 3698 nodes (0.9156 of the original network); the remaining graph has 95 components and GCC average path length 5.3985.
- **Betweenness_Top20:** GCC size changed to 3138 nodes (0.7769 of the original network); the remaining graph has 95 components and GCC average path length 5.2701.

Across 50 random removals, the mean GCC size was 4018.70 ± 2.12 nodes, and the mean GCC fraction was 0.9950 ± 0.0005.

The targeted-removal results should be compared with the random-removal distribution to assess structural vulnerability. These measurements describe network connectivity under node deletion; they do not by themselves establish changes in information diffusion.

## 5. Figures

The figures are saved in `robustness_figures/`: `gcc_size_comparison.png`, `gcc_fraction_comparison.png`, `component_count_comparison.png`, `gcc_average_path_comparison.png`, and `random_removal_gcc_trials.png`.
