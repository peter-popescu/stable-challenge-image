"""Render presentation figures from the analysis CSVs."""
import csv
import os
from pathlib import Path

OUT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(OUT.parents[1] / "experiment_outputs/cache/matplotlib"))

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

INK = "#172a2a"
MUTED = "#48605f"
TEAL = "#087c68"
BLUE = "#296799"
RED = "#ad4b37"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": "#adc1bd", "axes.titlecolor": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "svg.fonttype": "none",
    "axes.spines.top": False, "axes.spines.right": False,
})


def read(name):
    with (OUT / "data" / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    for suffix in ("png", "svg"):
        fig.savefig(OUT / "figures" / f"{name}.{suffix}", dpi=200, facecolor="white")
    plt.close(fig)


def bars(stats, sensitivity, labels):
    keys = ("loo", "fivefold", "macro", "aggregate", "disjoint_accuracy", "fewshot5", "knn5",
            "retrieval_map", "ari", "nmi", "dtd", "cifar100", "count", "distance", "mid_pet",
            "final_pet", "mid_geometric_pck", "final_geometric_pck", "final_photometric_pck", "singular_rank", "excitation",
            "between_to_within", "clean_to_corrupted")
    fig, ax = plt.subplots(figsize=(9.8, 7.7))
    fig.subplots_adjust(left=.33, right=.93, top=.87, bottom=.12)
    for i, key in enumerate(keys):
        row = stats["all", key]
        if not row["spearman"]:
            ax.text(.025, i, "insufficient coverage", color=MUTED, fontsize=8, va="center")
            continue
        v = float(row["spearman"])
        ax.barh(i, v, height=.57, color=TEAL if v >= 0 else RED, alpha=.85)
        loo = [float(r["spearman"]) for r in sensitivity if r["panel"] == "all"
               and r["metric"] == key and int(r["n"]) >= 3 and r["spearman"]]
        if loo:
            ax.plot([min(loo), max(loo)], [i, i], color=INK, lw=1, solid_capstyle="round")
            ax.scatter([min(loo), max(loo)], [i, i], marker="|", s=30, color=INK)
        r9 = stats["resnet9_only", key]
        if int(r9["n"]) >= 3 and r9["spearman"]:
            ax.scatter(float(r9["spearman"]), i, color=BLUE, edgecolor="white", s=27, zorder=4)
    ax.set_yticks(range(len(keys)), [f"{labels[k]}  ({stats['all', k]['n']})" for k in keys])
    ax.invert_yaxis()
    ax.set(xlim=(-1.07, 1.07), xlabel="Spearman ρ with reported leaderboard score")
    ax.set_xticks(np.linspace(-1, 1, 9))
    ax.axvline(0, color="#adc1bd", lw=1, zorder=0)
    ax.grid(axis="x", color="#e5edeb", lw=.7)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    fig.text(.045, .952, "Which metrics agree with the leaderboard?", fontsize=20, weight="bold")
    fig.text(.045, .915, "Six provisional matches. Counts show observed submissions per metric.", color=MUTED)
    handles = [
        Line2D([0], [0], color=INK, marker="|", label="Range after omitting one submission (≥3 pairs)"),
        Line2D([0], [0], color=BLUE, marker="o", linestyle="none", label="ResNet-9 only"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.085), ncol=2,
              frameon=False, fontsize=8)
    save(fig, "leaderboard_correlations")


def scatters(matched, stats, labels):
    keys = ("loo", "retrieval_map", "dtd", "mid_pet", "mid_geometric_pck", "aggregate")
    fig, axes = plt.subplots(2, 3, figsize=(12.3, 7.5), sharey=True)
    fig.subplots_adjust(left=.075, right=.97, top=.84, bottom=.15, wspace=.29, hspace=.42)
    names = {"Original R9": "Original", "Tuned R9": "Tuned", "R9/400": "R9/400",
             "Jitter R9": "Jitter", "R18/400": "R18/400", "R18/800": "R18/800"}
    right_labels = {"loo": {"Original R9"},
                    "retrieval_map": {"Original R9", "Jitter R9"}, "dtd": {"Original R9", "R9/400"},
                    "mid_pet": {"Jitter R9", "Tuned R9"},
                    "mid_geometric_pck": {"Jitter R9", "Tuned R9", "Original R9"},
                    "aggregate": {"Jitter R9", "Original R9"}}
    for ax, key in zip(axes.flat, keys):
        subset = [r for r in matched if r["metric"] == key and r["value"]]
        row = stats["all", key]
        ax.set_title(f"{labels[key]}   ρ {float(row['spearman']):+.2f} · n={row['n']}", loc="left", fontsize=10)
        for r in subset:
            x, y = float(r["value"]), float(r["leaderboard_pct"])
            r18 = r["architecture"] == "resnet18"
            epoch800 = r["label"] == "R18/800"
            color = BLUE if r18 else TEAL
            ax.scatter(x, y, s=43, color="white" if epoch800 else color, marker="D" if r18 else "o",
                       edgecolor=color, zorder=3)
            right = r["label"] in right_labels[key]
            ax.annotate(names[r["label"]], (x, y), xytext=(5 if right else -5, 5),
                        textcoords="offset points", ha="left" if right else "right", fontsize=7.4)
        if key not in ("aggregate", "retrieval_map"):
            ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
        ax.margins(x=.18)
        ax.set_ylim(59.9, 66.15)
        ax.grid(color="#e5edeb", lw=.7)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Leaderboard accuracy (%)")
    axes[1, 0].set_ylabel("Leaderboard accuracy (%)")
    fig.text(.075, .944, "Local and downstream scores vs. hidden performance", fontsize=20, weight="bold")
    fig.text(.075, .9, "Points show reported leaderboard accuracy and cached results for the matched candidates.", color=MUTED)
    handles = [Line2D([0], [0], marker=mark, color=color, markerfacecolor=fill,
                      linestyle="none", label=label) for mark, color, fill, label in [
                          ("o", TEAL, TEAL, "ResNet-9"), ("D", BLUE, BLUE, "ResNet-18/400"),
                          ("D", BLUE, "white", "ResNet-18/800 multiscale candidate"),
                      ]]
    fig.legend(handles=handles, frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(.5, .035))
    save(fig, "leaderboard_scatterplots")


def radar(profiles):
    profiles = [r for r in profiles if r["aggregate"] == "aggregate"]
    names = ("Original R9", "Jitter R9", "R9/400", "R18/400")
    colors = (TEAL, BLUE, "#96671f", "#753c8a")
    families = list(dict.fromkeys(r["family"] for r in profiles))
    labels = ["Limited-label\nclassification", "Semantic\norganization", "External\nclassification",
              "Dense\nsegmentation", "Correspondence", "Synthetic\nreasoning"]
    by_name = {(r["label"], r["family"]): r["score"] for r in profiles}
    angles = np.linspace(0, 2 * np.pi, len(families), endpoint=False)
    loop = np.r_[angles, angles[0]]
    fig, ax = plt.subplots(figsize=(8.4, 7.4), subplot_kw={"projection": "polar"})
    fig.subplots_adjust(top=.76, bottom=.19, left=.19, right=.81)
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    for name, color in zip(names, colors):
        data = [float(by_name[name, family]) for family in families]
        ax.fill(loop, data + data[:1], color=color, alpha=.065)
        ax.plot(loop, data + data[:1], color=color, lw=1.9, marker="o", ms=3, label=name)
    ax.set_xticks(angles, labels)
    ax.tick_params(axis="x", pad=17, labelsize=10)
    ax.set_ylim(0, 1)
    ax.set_rgrids([.25, .5, .75, 1], labels=[".25", ".50", ".75", "1"], angle=14, fontsize=8)
    ax.grid(color="#cbd9d6", lw=.7)
    ax.spines["polar"].set_color("#adc1bd")
    fig.text(.08, .944, "What fills the green area?", fontsize=20, weight="bold")
    fig.text(.08, .898, "Six downstream families scaled from 0 to 1 across the five complete submissions.", color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=4, frameon=False, fontsize=9)
    fig.text(.5, .055, "The balanced score averages the spokes. Shaded area illustrates the profile.",
             color=MUTED, ha="center", fontsize=9)
    save(fig, "downstream_radar")


def heatmap(rows):
    metrics = {
        "loo": "LOO", "disjoint_accuracy": "Class-disjoint", "fewshot5": "5-shot",
        "retrieval_map": "Retrieval", "ari": "ARI", "dtd": "DTD", "cifar100": "CIFAR-100",
        "count": "CLEVR count", "distance": "CLEVR dist.", "mid_pet": "Mid Pet", "final_pet": "Final Pet",
        "mid_geometric_pck": "Mid geo. PCK", "final_geometric_pck": "Final geo. PCK",
        "final_photometric_pck": "Final photo PCK",
        "excitation": "SADL excitation", "between_to_within": "B/W energy",
    }
    values = {(r["panel"], r["metric_x"], r["metric_y"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(15, 8.3))
    fig.subplots_adjust(left=.135, right=.91, bottom=.20, top=.82, wspace=.30)
    titles = {"trained_native": "Trained runs · native readouts",
              "resnet9_max2": "ResNet-9 trained runs · fixed max2"}
    cmap = plt.colormaps["RdBu"].copy()
    cmap.set_bad("#edf1ef")
    for ax, (panel, title) in zip(axes, titles.items()):
        size = len(metrics)
        matrix = np.full((size, size), np.nan)
        for i, a in enumerate(metrics):
            for j, b in enumerate(metrics):
                row = values.get((panel, a, b))
                if not row or i < j:
                    continue
                n = int(row["n"])
                v = float(row["spearman"]) if n >= 3 and row["spearman"] else None
                if v is not None:
                    matrix[i, j] = v
                ax.text(j, i, str(n) if v is not None else f"·{n}", ha="center", va="center",
                        fontsize=7, color="white" if v is not None and abs(v) >= .67 else MUTED)
        im = ax.imshow(matrix, vmin=-1, vmax=1, cmap=cmap, interpolation="nearest")
        ax.set_title(title, loc="left", fontsize=12, pad=11, weight="bold")
        ax.set_xticks(range(size), metrics.values(), rotation=47, ha="right", fontsize=8)
        ax.set_yticks(range(size), metrics.values(), fontsize=8)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
    cax = fig.add_axes((.925, .34, .009, .33))
    fig.colorbar(im, cax=cax, label="Spearman ρ", ticks=[-1, -.5, 0, .5, 1])
    fig.text(.055, .943, "Which downstream metrics move together?", fontsize=20, weight="bold")
    fig.text(.055, .898, "One terminal checkpoint per run. Cell labels give paired counts. Gray cells lack an interpretable coefficient.",
             color=MUTED)
    save(fig, "catalog_heatmap")


def main():
    (OUT / "figures").mkdir(exist_ok=True)
    matched = read("matched_metrics")
    stats = {(r["panel"], r["metric"]): r for r in read("leaderboard_correlations")}
    labels = {r["metric"]: r["label"] for r in read("metric_definitions")}
    bars(stats, read("leave_one_out"), labels)
    scatters(matched, stats, labels)
    radar(read("aggregate_profiles"))
    heatmap(read("catalog_correlations"))


if __name__ == "__main__":
    main()
