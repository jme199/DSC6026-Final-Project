# DSC6026 Final Project

**Information Diffusion and Critical Node Intervention in the SNAP Facebook Network**

This repository contains the data, analysis code, simulation records, figures, and report sections for the DSC6026 Social Network Analysis group project at City University of Hong Kong. Centrality rankings, community detection, a degree-corrected stochastic block model (DC-SBM), and independent cascade (IC) simulations are combined to examine information diffusion and network vulnerability.

## Research questions

1. **Seed selection:** Do PageRank Top-20 or betweenness Top-20 seeds achieve greater final diffusion reach?
2. **Node intervention:** How does removing these important nodes affect connectivity and diffusion compared with removing 20 random nodes?

## Dataset

The project uses the combined Facebook ego-network edge list from Stanford SNAP. The standardized graph is undirected, unweighted, and simple, with **4,039 nodes and 88,234 edges**. Original integer node IDs are retained. Each edge is stored once in canonical `(min, max)` order.

- `data/raw/facebook_combined.txt.gz` contains the original compressed edge list.
- `facebook_edges.csv` contains the shared cleaned edge table with `Source` and `Target` columns.
- `centrality_scores.csv` contains the shared centrality scores and ranks. `Degree_Count` stores the degree, and `Degree` stores degree centrality, calculated as `Degree_Count / (N - 1)`.
- `network_stats.csv` contains descriptive network statistics.

Dataset details and attribution are available on the [SNAP Facebook dataset page](https://snap.stanford.edu/data/egonets-Facebook.html).

## Analysis modules

| Member | Responsibility | Analysis entry point | Report section |
|---|---|---|---|
| A | Network construction, statistics, and centrality | `network_centrality.py` | [Network and centrality](report/A_network_centrality.md) |
| B | Louvain, DC-SBM, and structural bridging | `community_analysis.py` on the analysis branch | [Community structure](report/B_community_structure.md) |
| C | IC diffusion and seed selection | `seed_diffusion.py` | [Seed diffusion](report/C_seed_diffusion.md) |
| D | Node removal and structural robustness | `structural_removal.py` | [Network robustness](report/D_network_robustness.md) |
| E | Paired diffusion interventions | `intervention_diffusion.py` | [Intervention diffusion](report/E_intervention_diffusion.md) |

The `main` branch contains the shared inputs, A/C/D/E code and results, and all five report sections. B's complete code, labels, density matrix, bridge analysis, and figures are available on the [task-b-community-structure branch](https://github.com/jme199/DSC6026-Final-Project/tree/task-b-community-structure).

## Experimental configuration

| Parameter | Setting |
|---|---|
| Seed-set and removal size | 20 nodes |
| PageRank | Damping 0.85, tolerance `1e-8`, maximum 1,000 iterations |
| Betweenness | Exact, normalized, endpoints excluded |
| Ranking ties | Ascending integer node ID |
| Primary transmission probability | `p = 0.05` |
| Sensitivity probabilities | `0.01`, `0.02`, `0.10`, `0.20` |
| Formal IC trials | 200 paired trials per probability |
| C experiment | 2 strategies × 5 probabilities × 200 trials = 2,000 cascades |
| D experiment | Original graph + 2 targeted removals + 50 random removals = 53 records |
| E experiment | 4 conditions × 5 probabilities × 200 trials = 4,000 cascades |

The shared IC implementation is in [ic_core.py](ic_core.py). Each directed orientation of an undirected edge receives an independent uniform variate, and transmission is available when the draw is below `p`. Conditions within a trial share these variates. Variates are also reused across probabilities for the same trial ID. Coverage includes the initial seeds and uses the original 4,039 nodes as its denominator.

For C, the live-edge seed is `602900 + Trial_ID`. For E, initial seeds are sampled outside the union of the two targeted Top-20 sets using `602600 + Trial_ID`. Random removal excludes those initial seeds and uses `602700 + Trial_ID`. E's live-edge seed is `602800 + Trial_ID`. D and E use matching random removal sets for trial IDs 0–49.

Paired mean differences and two-sided 95% Student-t intervals accompany the diffusion comparisons. E's diffusion drop is calculated within each trial before averaging. The original-graph baseline in E uses E's random initial seeds.

The [final experimental protocol](Final_Experiment_Protocol.md) provides the complete parameter and interface specification.

## Reproducing the analyses

### Shared environment

The recorded core environment uses Python 3.12.7, NumPy 1.26.4, SciPy 1.16.3, and NetworkX 3.3. A and D also require pandas. C's figures were generated with Matplotlib 3.9.2. The analyses run on CPU.

```bash
git clone https://github.com/jme199/DSC6026-Final-Project.git
cd DSC6026-Final-Project

conda create -n dsc6026 python=3.12.7 -y
conda activate dsc6026
python -m pip install numpy==1.26.4 scipy==1.16.3 networkx==3.3 matplotlib==3.9.2 pandas
```

The shared edge and centrality CSVs are already included. From the repository root, reproduce C, D, and E with:

```bash
python seed_diffusion.py
python structural_removal.py
python intervention_diffusion.py
```

Running D before E allows E to cross-check the random removal sets against `structural_removal_results.csv`. C and E also support explicit input and output paths through command-line arguments; use `--help` to inspect the available options.

To rebuild A's shared inputs, first place the raw data at the path expected by A's script:

```bash
cp data/raw/facebook_combined.txt.gz data/facebook_combined.txt.gz
python network_centrality.py
```

The scripts regenerate their result CSVs and figures. A and D also regenerate their report drafts.

### Community and block analysis

B's DC-SBM analysis uses graph-tool 3.9. Its recorded environment and files are provided on the dedicated branch. A separate checkout keeps the branch-specific outputs together:

```bash
cd ..
git clone --branch task-b-community-structure --single-branch \
  https://github.com/jme199/DSC6026-Final-Project.git DSC6026-Community-Analysis
cd DSC6026-Community-Analysis

conda create -n dsc6026-b --override-channels -c conda-forge \
  python=3.12.7 numpy=1.26.4 scipy=1.16.3 networkx=3.3 \
  graph-tool-base=3.9 matplotlib-base=3.11.2
conda run -n dsc6026-b python community_analysis.py
```

### Pilot benchmark

From the `main` checkout, run:

```bash
python -m pilot.run_pilot
```

The `pilot/` directory holds the small-scale benchmark and its independent-seed records. Formal C and E results are stored in the root-level trial CSVs.

## Principal findings

- **Network structure:** Louvain identified 16 communities with modularity 0.834967. DC-SBM identified 60 blocks; the adjusted Rand index between the partitions was 0.373559.
- **Seed selection:** At `p = 0.05`, PageRank and betweenness seeds activated 2,240.17 and 2,238.33 nodes on average. The paired difference was 1.85 nodes, with a 95% interval of `[-0.22, 3.91]`, providing no clear primary-setting advantage for either strategy.
- **Structural vulnerability:** PageRank and betweenness removal left GCCs of 3,698 and 3,138 nodes. Random removal left a mean GCC of 4,018.70 nodes across 50 trials.
- **Diffusion intervention:** At `p = 0.05`, mean diffusion drops were 11.84% for PageRank removal, 12.79% for betweenness removal, and 0.87% for random removal. Betweenness removal exceeded PageRank removal by 0.95 percentage points, with a paired 95% interval of `[0.35, 1.55]`.

These findings describe one fixed network under the specified IC model. They quantify simulated reach and vulnerability, with uniform transmission probabilities and fixed rankings. The confidence intervals capture Monte Carlo uncertainty conditional on those settings.

## Repository layout

```text
DSC6026-Final-Project/
├── README.md
├── Final_Experiment_Protocol.md
├── GITHUB_SUBMISSION.txt
├── data/raw/facebook_combined.txt.gz
├── facebook_edges.csv
├── centrality_scores.csv
├── network_stats.csv
├── network_centrality.py
├── ic_core.py
├── seed_diffusion.py
├── seed_diffusion_trials.csv
├── seed_diffusion_summary.csv
├── structural_removal.py
├── structural_removal_results.csv
├── structural_removal_summary.csv
├── intervention_diffusion.py
├── intervention_diffusion_trials.csv
├── intervention_diffusion_summary.csv
├── diffusion_impact_comparison.csv
├── network_figures/
├── diffusion_figures/
├── robustness_figures/
├── intervention_figures/
├── pilot/
└── report/
    ├── A_network_centrality.md
    ├── B_community_structure.md
    ├── C_seed_diffusion.md
    ├── D_network_robustness.md
    └── E_intervention_diffusion.md
```

The community-analysis branch additionally contains `community_analysis.py`, `community_analysis_summary.json`, `louvain_communities.csv`, `sbm_block_labels.csv`, `block_connectivity_matrix.csv`, `bridge_analysis.csv`, `community_figures/`, and B's LaTeX section and bibliography.

The integrated final report is maintained in Overleaf using the official NeurIPS 2026 template. The Markdown files under `report/` document each module's methods and findings. The [submission checklist](GITHUB_SUBMISSION.txt) records file ownership by member.

## Dataset reference

Julian McAuley and Jure Leskovec. *Learning to Discover Social Circles in Ego Networks*. Advances in Neural Information Processing Systems 25, 2012. Method references are provided in the individual report sections.
