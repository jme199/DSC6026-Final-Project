# Intervention Diffusion and Integrated Evaluation

## Method

The analysis uses the standardized undirected Facebook network with 4,039 nodes and 88,234 edges. Four conditions were compared: the original graph, PageRank Top-20 removal, betweenness Top-20 removal, and removal of 20 random nodes.

For each `Trial_ID`, 20 initial seeds were sampled using `602600 + Trial_ID`. The random removal set was sampled using `602700 + Trial_ID`. All four conditions used the same initial seeds and the same live-edge random values generated with `602800 + Trial_ID`. This paired design isolates the effect of node removal.

The Independent Cascade model was tested at `p = 0.01, 0.02, 0.05, 0.10, 0.20`. Each probability used 200 trials. The primary setting was `p = 0.05`, giving 4,000 cascades in total. The first 50 random removal sets followed the shared `Trial_ID 0-49` protocol.

## Evaluation Metric

Diffusion impact was measured by the percentage drop in final activated nodes:

```text
Diffusion drop = 100 * (Baseline activated - Removed activated)
                 / Baseline activated
```

The report gives the mean activated nodes, network coverage, and mean diffusion drop. Confidence intervals were calculated from paired within-trial differences.

## Primary Results

| Condition | Activated nodes (mean +/- SD) | Coverage | Diffusion drop (95% CI) |
|---|---:|---:|---:|
| Baseline | 2,112.97 +/- 120.85 | 52.31% | 0.00% |
| PageRank Top-20 | 1,860.86 +/- 118.25 | 46.07% | 11.84% [11.18%, 12.50%] |
| Betweenness Top-20 | 1,840.44 +/- 140.44 | 45.57% | 12.79% [11.92%, 13.66%] |
| Random 20 | 2,094.45 +/- 120.24 | 51.86% | 0.87% [0.74%, 1.00%] |

At `p = 0.05`, both targeted strategies reduced diffusion much more than random removal. Betweenness removal produced the largest mean drop. It exceeded PageRank removal by 0.95 percentage points (95% CI [0.35, 1.55]).

## Sensitivity Analysis

| Probability | PageRank drop | Betweenness drop | Random drop |
|---:|---:|---:|---:|
| 0.01 | 11.82% | 13.89% | 2.26% |
| 0.02 | 18.52% | 22.70% | 0.96% |
| **0.05** | **11.84%** | **12.79%** | **0.87%** |
| 0.10 | 9.05% | 12.19% | 0.73% |
| 0.20 | 8.89% | 11.01% | 0.73% |

Targeted removal produced a larger reduction than random removal at every probability. The strongest relative effect occurred at `p = 0.02`. Betweenness removal also remained stronger than PageRank removal across all five settings.

## Integrated Interpretation

These results show that diffusion was more sensitive to which nodes were removed than to the number removed. Under the specified Independent Cascade model, removing high-betweenness nodes produced the largest reduction in simulated reach.

## Limitations and Conclusion

The experiment uses one static network and a simplified Independent Cascade model with a fixed probability for every edge. It does not represent timing, repeated exposure, content differences, or real user behavior.

Under the specified model, removing central nodes substantially reduced diffusion, while removing 20 random nodes had little effect. Betweenness removal produced the largest reduction in simulated reach across all tested probabilities.

## Figures and Reproduction

The figures are saved in `intervention_figures/`: `intervention_paired_primary.png`, `intervention_diffusion_drop_boxplot.png`, and `intervention_coverage_sensitivity.png`.

Run `python intervention_diffusion.py` from the repository root to reproduce the CSV files and figures.
