"""Run Member E's formal paired node-intervention diffusion experiment."""

import argparse
import csv
import json
import platform
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import networkx as nx
import numpy as np
import scipy
from scipy.stats import t

from ic_core import PreparedIC, intervention_nodes


ROOT = Path(__file__).resolve().parent
NODE_COUNT = 4039
EDGE_COUNT = 88234
TOP_K = 20
TRIALS = 200
SEED_BASE = 602800
MAIN_P = 0.05
PROBABILITIES = (0.01, 0.02, MAIN_P, 0.10, 0.20)
CONDITIONS = ("Baseline", "PageRank_Top20", "Betweenness_Top20", "Random_20")
REMOVAL_CONDITIONS = CONDITIONS[1:]
COLORS = {
    "Baseline": "#243447",
    "PageRank_Top20": "#17649a",
    "Betweenness_Top20": "#b54e14",
    "Random_20": "#5b8c5a",
}

TRIAL_FIELDS = (
    "Trial_ID", "Probability_p", "Removal_Strategy", "Initial_Seeds",
    "Removed_Nodes", "Live_Edge_Seed", "Final_Activated",
    "Activated_Fraction", "Rounds", "Round_Counts", "Diffusion_Drop_Pct",
)


def read_graph(path):
    """Load and validate the canonical SNAP Facebook graph."""
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or not {"Source", "Target"}.issubset(reader.fieldnames):
                raise ValueError(f"Expected Source and Target columns in {path}")
            edges = [(int(row["Source"]), int(row["Target"])) for row in reader]
    else:
        edges = list(nx.read_edgelist(path, nodetype=int, data=False).edges())
    canonical = sorted((min(u, v), max(u, v)) for u, v in edges if u != v)
    graph = nx.Graph()
    graph.add_nodes_from(sorted({node for edge in canonical for node in edge}))
    graph.add_edges_from(canonical)
    if (
        len(graph) != NODE_COUNT
        or graph.number_of_edges() != EDGE_COUNT
        or len(canonical) != EDGE_COUNT
        or nx.number_of_selfloops(graph)
    ):
        raise ValueError(f"Expected the simple SNAP Facebook graph in {path}")
    return graph


def read_top20(path, graph):
    """Read the two full-precision original-graph centrality rankings."""
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    if len(rows) != len(graph) or {int(row["Node_ID"]) for row in rows} != set(graph):
        raise ValueError(f"Centrality rows must contain each graph node exactly once: {path}")
    top = {}
    for name in ("PageRank", "Betweenness"):
        rank_field = f"{name}_Rank"
        ranked = sorted(rows, key=lambda row: int(row[rank_field]))
        if any(int(row[rank_field]) != rank for rank, row in enumerate(ranked, start=1)):
            raise ValueError(f"{rank_field} must run from 1 through {len(graph)}")
        top[name] = [int(row["Node_ID"]) for row in ranked[:TOP_K]]
    return top


def mean_sd_ci(values, confidence=0.95):
    """Return the mean, sample SD, and two-sided t interval for paired values."""
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if values.size > 1 else 0.0
    if values.size > 1:
        halfwidth = float(t.ppf((1 + confidence) / 2, values.size - 1) * sd / np.sqrt(values.size))
    else:
        halfwidth = 0.0
    return mean, sd, mean - halfwidth, mean + halfwidth


def simulate(graph, top20, trial_path):
    """Run 200 paired four-condition trials for each probability."""
    topology = PreparedIC.from_graph(graph)
    results = {}
    with trial_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=TRIAL_FIELDS)
        writer.writeheader()
        for p in PROBABILITIES:
            batch = {condition: [] for condition in CONDITIONS}
            for trial_id in range(TRIALS):
                seeds, random_removed = intervention_nodes(
                    graph.nodes, top20["PageRank"], top20["Betweenness"], trial_id
                )
                removed = {
                    "Baseline": [],
                    "PageRank_Top20": top20["PageRank"],
                    "Betweenness_Top20": top20["Betweenness"],
                    "Random_20": random_removed,
                }
                live_seed = SEED_BASE + trial_id
                uniforms = topology.live_arcs(live_seed)
                trial_outputs = {
                    condition: topology.cascade(seeds, p, uniforms, removed[condition])
                    for condition in CONDITIONS
                }
                baseline = trial_outputs["Baseline"]["final_activated"]
                for condition in CONDITIONS:
                    output = trial_outputs[condition]
                    drop_pct = 100 * (baseline - output["final_activated"]) / baseline
                    record = {
                        **output,
                        "drop_pct": drop_pct,
                        "initial_seeds": seeds,
                        "removed_nodes": removed[condition],
                        "live_edge_seed": live_seed,
                    }
                    batch[condition].append(record)
                    writer.writerow({
                        "Trial_ID": trial_id,
                        "Probability_p": f"{p:.2f}",
                        "Removal_Strategy": condition,
                        "Initial_Seeds": json.dumps(seeds),
                        "Removed_Nodes": json.dumps(removed[condition]),
                        "Live_Edge_Seed": live_seed,
                        "Final_Activated": output["final_activated"],
                        "Activated_Fraction": output["activated_fraction"],
                        "Rounds": output["rounds"],
                        "Round_Counts": json.dumps(output["round_counts"]),
                        "Diffusion_Drop_Pct": drop_pct,
                    })
                if any(
                    trial_outputs[condition]["final_activated"] > baseline
                    for condition in REMOVAL_CONDITIONS
                ):
                    raise AssertionError("Node removal increased reach under a paired live-edge draw")
                if any(
                    sum(output["round_counts"]) != output["final_activated"]
                    for output in trial_outputs.values()
                ):
                    raise AssertionError("Round counts do not sum to final activated nodes")
            file.flush()
            results[p] = batch
            print(f"p={p:.2f}: {TRIALS} paired four-condition trials complete", flush=True)
    return results


def activated_counts(records):
    return np.asarray([record["final_activated"] for record in records], dtype=float)


def drop_percentages(records):
    return np.asarray([record["drop_pct"] for record in records], dtype=float)


def write_summary(results, path):
    """Write condition summaries and paired baseline-minus-removal intervals."""
    rows = []
    for p, batch in results.items():
        baseline = activated_counts(batch["Baseline"])
        for condition in CONDITIONS:
            counts = activated_counts(batch[condition])
            drops = drop_percentages(batch[condition])
            differences = baseline - counts
            mean_count, sd_count, _, _ = mean_sd_ci(counts)
            mean_diff, sd_diff, lower_diff, upper_diff = mean_sd_ci(differences)
            mean_drop, sd_drop, lower_drop, upper_drop = mean_sd_ci(drops)
            rows.append({
                "Probability_p": f"{p:.2f}",
                "Analysis": "Main" if p == MAIN_P else "Sensitivity",
                "Removal_Strategy": condition,
                "Paired_Trials": TRIALS,
                "Mean_Activated": mean_count,
                "SD_Activated": sd_count,
                "Mean_Coverage_Pct": 100 * mean_count / NODE_COUNT,
                "Paired_Mean_Loss_Nodes": mean_diff,
                "Paired_SD_Loss_Nodes": sd_diff,
                "Paired_CI95_Lower_Loss_Nodes": lower_diff,
                "Paired_CI95_Upper_Loss_Nodes": upper_diff,
                "Mean_Diffusion_Drop_Pct": mean_drop,
                "SD_Diffusion_Drop_Pct": sd_drop,
                "CI95_Lower_Diffusion_Drop_Pct": lower_drop,
                "CI95_Upper_Diffusion_Drop_Pct": upper_drop,
            })
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_comparison(results, path):
    """Compare each targeted removal with paired random removal in percentage points."""
    rows = []
    for p, batch in results.items():
        random_drop = drop_percentages(batch["Random_20"])
        for condition in ("PageRank_Top20", "Betweenness_Top20"):
            targeted_drop = drop_percentages(batch[condition])
            difference = targeted_drop - random_drop
            mean, sd, lower, upper = mean_sd_ci(difference)
            rows.append({
                "Probability_p": f"{p:.2f}",
                "Analysis": "Main" if p == MAIN_P else "Sensitivity",
                "Targeted_Strategy": condition,
                "Paired_Trials": TRIALS,
                "Targeted_Mean_Drop_Pct": float(targeted_drop.mean()),
                "Random_Mean_Drop_Pct": float(random_drop.mean()),
                "Targeted_Minus_Random_Drop_PP": mean,
                "Paired_SD_Difference_PP": sd,
                "Paired_CI95_Lower_PP": lower,
                "Paired_CI95_Upper_PP": upper,
            })
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def make_figures(results, directory):
    """Generate publication-ready intervention figures."""
    directory.mkdir(parents=True, exist_ok=True)

    box_figure, box_axes = plt.subplots(2, 3, figsize=(10.6, 6.5), layout="constrained")
    box_figure.suptitle("Diffusion reduction after removing 20 nodes", fontsize=16, fontweight="bold")
    display_names = ("PageRank", "Betweenness", "Random")
    for (p, batch), axis in zip(results.items(), box_axes.flat):
        values = [drop_percentages(batch[condition]) for condition in REMOVAL_CONDITIONS]
        artists = axis.boxplot(
            values, tick_labels=display_names, patch_artist=True, widths=0.5,
            medianprops={"color": "#172838", "linewidth": 1.5},
            flierprops={"markersize": 2.5, "alpha": 0.55},
        )
        for patch, condition in zip(artists["boxes"], REMOVAL_CONDITIONS):
            color = COLORS[condition]
            patch.set(facecolor=color, alpha=0.38, edgecolor=color, linewidth=1.5)
        axis.axhline(0, color="#666666", linewidth=0.8)
        axis.set_title(f"p = {p:.2f}" + ("  -  Main" if p == MAIN_P else ""), loc="left",
                       fontweight="bold" if p == MAIN_P else "normal")
        axis.set_ylabel("Diffusion drop (%)")
        axis.grid(axis="y", alpha=0.25)
        axis.set_axisbelow(True)
        axis.spines[["top", "right"]].set_visible(False)
    note_axis = box_axes.flat[-1]
    note_axis.axis("off")
    note_axis.text(0.05, 0.82, "200 paired trials per probability", weight="bold",
                   transform=note_axis.transAxes)
    note_axis.text(0.05, 0.55,
                   "Each percentage is computed against the\nmatching baseline trial before averaging.",
                   transform=note_axis.transAxes, linespacing=1.45)
    box_figure.savefig(directory / "intervention_diffusion_drop_boxplot.png", dpi=180,
                       facecolor="white")
    plt.close(box_figure)

    curve_figure, curve_axis = plt.subplots(figsize=(8.3, 5.0), layout="constrained")
    probabilities = np.asarray(list(results), dtype=float)
    for condition, marker in zip(CONDITIONS, ("o", "s", "^", "D")):
        means = [100 * activated_counts(results[p][condition]).mean() / NODE_COUNT
                 for p in probabilities]
        curve_axis.plot(probabilities, means, marker=marker, linewidth=2.0,
                        color=COLORS[condition], label=condition.replace("_Top20", "").replace("_20", ""))
    curve_axis.set_xlabel("Propagation probability p")
    curve_axis.set_ylabel("Mean final network coverage (%)")
    curve_axis.set_title("Intervention effects across propagation probabilities", loc="left",
                         fontsize=14, fontweight="bold")
    curve_axis.set_xticks(probabilities)
    curve_axis.grid(alpha=0.25)
    curve_axis.spines[["top", "right"]].set_visible(False)
    curve_axis.legend(frameon=False, ncol=2)
    curve_figure.savefig(directory / "intervention_coverage_sensitivity.png", dpi=180,
                         facecolor="white")
    plt.close(curve_figure)

    main_batch = results[MAIN_P]
    baseline = activated_counts(main_batch["Baseline"])
    all_primary = np.concatenate(
        [baseline, *(activated_counts(main_batch[condition]) for condition in REMOVAL_CONDITIONS)]
    )
    global_low = 100 * all_primary.min() / NODE_COUNT - 1
    global_high = 100 * all_primary.max() / NODE_COUNT + 1
    paired_figure, paired_axes = plt.subplots(1, 3, figsize=(10.6, 3.8), sharey=True,
                                               layout="constrained")
    paired_figure.suptitle("Paired intervention outcomes at p = 0.05", fontsize=16,
                           fontweight="bold")
    for axis, condition, display in zip(paired_axes, REMOVAL_CONDITIONS, display_names):
        after = activated_counts(main_batch[condition])
        axis.scatter(100 * baseline / NODE_COUNT, 100 * after / NODE_COUNT, s=16,
                     alpha=0.48, color=COLORS[condition], edgecolors="none")
        axis.plot([global_low, global_high], [global_low, global_high], color="#555555",
                  linestyle="--", linewidth=1.0)
        axis.set_xlim(global_low, global_high)
        axis.set_ylim(global_low, global_high)
        axis.set_title(display)
        axis.set_xlabel("Baseline coverage (%)")
        axis.grid(alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5))
    paired_axes[0].set_ylabel("Coverage after removal (%)")
    paired_figure.savefig(directory / "intervention_paired_primary.png", dpi=180,
                          facecolor="white")
    plt.close(paired_figure)


def write_run_metadata(path, edge_path, centrality_path, top20):
    def portable_name(source):
        try:
            return str(source.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return str(source)

    payload = {
        "environment": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "networkx": nx.__version__,
            "matplotlib": matplotlib.__version__,
        },
        "inputs": {"edges": portable_name(edge_path), "centrality": portable_name(centrality_path)},
        "node_count": NODE_COUNT,
        "edge_count": EDGE_COUNT,
        "trials_per_probability": TRIALS,
        "probabilities": list(PROBABILITIES),
        "live_edge_seed_rule": "602800 + Trial_ID",
        "initial_seed_rule": "602600 + Trial_ID",
        "random_removal_rule": "602700 + Trial_ID",
        "top20": top20,
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def verify_outputs(results):
    if set(results) != set(PROBABILITIES):
        raise AssertionError("Probability batches are incomplete")
    for p, batch in results.items():
        if set(batch) != set(CONDITIONS) or any(len(records) != TRIALS for records in batch.values()):
            raise AssertionError(f"Incomplete condition records at p={p}")
        for trial_id in range(TRIALS):
            seeds = {tuple(batch[c][trial_id]["initial_seeds"]) for c in CONDITIONS}
            live_seeds = {batch[c][trial_id]["live_edge_seed"] for c in CONDITIONS}
            if len(seeds) != 1 or live_seeds != {SEED_BASE + trial_id}:
                raise AssertionError(f"Pairing failed at p={p}, Trial_ID={trial_id}")


def verify_random_removals(results, path):
    """Confirm Member E's first 50 random-removal sets match Member D's formal CSV."""
    if not path.exists():
        return "not_checked"
    with path.open(newline="", encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))
    random_rows = {
        int(row["Trial_ID"]): tuple(json.loads(row["Removed_Nodes"]))
        for row in rows
        if row["Removal_Strategy"] == "Random_20" and row["Trial_ID"] != ""
    }
    if set(random_rows) != set(range(50)):
        raise ValueError("D's random-removal CSV must contain Trial_ID 0 through 49")
    e_rows = results[MAIN_P]["Random_20"]
    for trial_id in range(50):
        if tuple(e_rows[trial_id]["removed_nodes"]) != random_rows[trial_id]:
            raise AssertionError(f"D/E random removal mismatch at Trial_ID={trial_id}")
    return "matched_trial_ids_0_to_49"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--edges", type=Path)
    parser.add_argument("--centrality", type=Path)
    parser.add_argument("--d-results", type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args()

    edge_path = args.edges or ROOT / "facebook_edges.csv"
    centrality_path = args.centrality or ROOT / "centrality_scores.csv"
    d_results_path = args.d_results or ROOT / "structural_removal_results.csv"
    graph = read_graph(edge_path)
    top20 = read_top20(centrality_path, graph)
    print(f"Edges: {edge_path}\nCentrality: {centrality_path}")
    print(f"PageRank Top-20: {top20['PageRank']}")
    print(f"Betweenness Top-20: {top20['Betweenness']}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    filenames = (
        "intervention_diffusion_trials.csv",
        "intervention_diffusion_summary.csv",
        "diffusion_impact_comparison.csv",
        "intervention_run_metadata.json",
    )
    with TemporaryDirectory(dir=args.output_dir, prefix=".intervention-diffusion-") as temp:
        staging = Path(temp)
        results = simulate(graph, top20, staging / filenames[0])
        verify_outputs(results)
        crosscheck = verify_random_removals(results, d_results_path)
        print(f"D/E random-removal cross-check: {crosscheck}")
        write_summary(results, staging / filenames[1])
        write_comparison(results, staging / filenames[2])
        write_run_metadata(staging / filenames[3], edge_path, centrality_path, top20)
        make_figures(results, staging / "intervention_figures")

        for filename in filenames:
            (staging / filename).replace(args.output_dir / filename)
        figure_destination = args.output_dir / "intervention_figures"
        figure_destination.mkdir(exist_ok=True)
        for figure in (staging / "intervention_figures").iterdir():
            figure.replace(figure_destination / figure.name)

    print("Completed 4,000 formal IC cascades and all Member E outputs.")


if __name__ == "__main__":
    main()
