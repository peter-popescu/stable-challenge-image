"""Regenerate slide figures from the included CSV snapshots."""
import csv
import json
import os
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / "__pycache__/matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#182c3c", "text.color": "#182c3c",
                     "figure.facecolor": "white", "axes.facecolor": "white"})
BLUE, GREEN, ORANGE = "#275d9c", "#007b70", "#b45319"


def read(path):
    with (ROOT / path).open() as stream:
        return list(csv.DictReader(stream))


def save(fig, stem):
    for ext in ("svg", "pdf", "png"):
        fig.savefig(ROOT / "figures" / f"{stem}.{ext}", dpi=350, facecolor="white")
    plt.close(fig)


def footer(fig, text):
    fig.text(.02, .018, text, fontsize=10, color="#435567")


data = read("data/training.csv")
groups = [
    ("tuned-200-seed42", "R9 200", BLUE, "-"),
    ("tuned-400-seed43", "R9 400", BLUE, "--"),
    ("resnet18-tuned-1600", "R18 1600", GREEN, "-"),
    ("vit-multicrop-1600", "ViT multicrop 1600", ORANGE, "-"),
]


def progress(field, axis_label, name, divisor=1):
    fig, ax = plt.subplots(figsize=(9.4, 4.8), layout="constrained")
    fig.get_layout_engine().set(rect=(0, .10, 1, .90))
    for run, label, color, style in groups:
        pts = [p for p in data if p["run_id"] == run and p["series"] != "R9 tuned repeats" and p[field]]
        if len(pts) < 2:
            continue
        ax.plot([float(p[field])/divisor for p in pts], [100*float(p["loo"]) for p in pts],
                marker="o", markersize=5, lw=2.2, color=color, ls=style, label=label)
    for run, color, label in [
        ("resnet18-tuned-200-seed42", GREEN, "Shorter schedule endpoints"),
        ("resnet18-tuned-400-seed42", GREEN, None),
        ("vit-multicrop", ORANGE, None),
    ]:
        p = next(p for p in data if p["run_id"] == run and p["checkpoint_epoch"] == p["planned_epochs"])
        if p[field]:
            ax.scatter(float(p[field])/divisor,100*float(p["loo"]), marker="D", facecolor="white",
                       edgecolor=color, linewidth=1.6, s=70, zorder=5, label=label)
    if field == "checkpoint_epoch":
        vals = [100*float(p["loo"]) for p in data if p["series"] == "R9 tuned repeats" and p["checkpoint_epoch"] == "200"]
        ax.errorbar(200, mean(vals), yerr=stdev(vals), fmt="s", ms=5, capsize=4, color=BLUE,
                    zorder=6, label="R9 tuned · 3 seeds ± SD")
    ax.set(xlabel=axis_label, ylabel="Development LOO (%)", ylim=(63, 77.4))
    ax.set_title("LeJEPA training progress", loc="left", weight="bold", fontsize=18)
    ax.grid(axis="y", alpha=.23)
    ax.legend(loc="lower right", frameon=False, fontsize=10, ncol=2)
    note = "Lines connect milestones within one schedule. Diamonds mark separate schedules. R9 uses max2, R18 GAP, ViT patch mean."
    if field == "training_seconds":
        note = "Logged epoch time differs by hardware and timing scope. Historical R9 timing is unavailable."
    elif field == "optimizer_steps":
        note = "ViT counts attempted AMP updates. Missing step records are omitted. Diamonds mark separate schedules."
    footer(fig, note)
    save(fig, name)


progress("checkpoint_epoch", "Training epochs", "training_epochs")
progress("training_seconds", "Logged training hours", "training_time", 3600)
progress("optimizer_steps", "Optimizer steps (thousands)", "training_steps", 1000)

progression = read("data/progression.csv")
history = read("leaderboard.csv")
fig, ax = plt.subplots(figsize=(10.3, 5.6), layout="constrained")
fig.get_layout_engine().set(rect=(0, .13, 1, .87))
labels = [p["label"].removesuffix("¹") for p in progression]
for i, p in enumerate(progression):
    x = 100*float(p["loo"])
    cv = 100*float(p["fivefold"])
    ax.scatter(x, i, s=50, color=BLUE, zorder=4, label="Development LOO" if i == 0 else None)
    ax.scatter(cv, i, s=52, marker="s", facecolor="white", edgecolor=GREEN, zorder=4,
               label="Development five-fold" if i == 0 else None)
    matches = [
        h for h in history
        if h["score_pct"] and all(p[k] == h[k] for k in ("run_id", "checkpoint"))
        and (h["readout"] or h.get("local_candidate_readout")) == p["readout"]
    ]
    for h in matches:
        candidates = [e.get("sha256") for e in json.loads(p["exports"] or "[]")]
        if p["local_onnx_sha256"]:
            candidates.append(p["local_onnx_sha256"])
        verified = bool(h["onnx_sha256"] and h["onnx_sha256"] in candidates and h["identity_status"] == "verified")
        score = float(h["score_pct"])
        if verified:
            ax.plot([score, x], [i,i], color="#adb8c1", lw=1)
        row = i
        if not h["readout"]:
            row = len(labels)
            labels.append(f'R18 epoch {h["checkpoint"]} submission¹')
        ax.scatter(score, row, s=60, facecolor=ORANGE if verified else "white", edgecolor=ORANGE,
                   marker="D", label="Reported leaderboard" if i == 0 else None)
        ax.text(score-.28, row, f'{score:.2f}', ha="right", va="center", fontsize=9)
ax.set(yticks=range(len(labels)), yticklabels=labels, xlim=(58.5,80), xlabel="Accuracy (%)")
ax.invert_yaxis()
ax.grid(axis="x", alpha=.23)
ax.legend(loc="upper center", bbox_to_anchor=(.5, -0.18), ncol=3, frameon=False, fontsize=10)
ax.set_title("Development gains and reported leaderboard history", loc="left", fontsize=17, weight="bold")
footer(fig, "Hollow diamonds are public scores with unverified upload bytes.\n¹ Submitted epoch-800 pooling and development scores are unknown.")
save(fig, "progression_leaderboard")

data = read("data/downstream.csv")
fields = ["loo","fewshot5","retrieval_map","dtd_test","cifar100_test","final_pet_miou"]
values = np.array([[float(p[k])*100 if p[k] else np.nan for k in fields] for p in data])
fig, ax = plt.subplots(figsize=(9.3,4.4), layout="constrained")
fig.get_layout_engine().set(rect=(0,.10,1,.9))
ax.imshow(values, cmap="Blues", vmin=25, vmax=80, aspect="auto")
for j, row in enumerate(values):
    for i, value in enumerate(row):
        ax.text(i,j, f"{value:.1f}" if np.isfinite(value) else "—", ha="center", va="center",
                color="white" if value > 60 else "#182c3c", fontsize=13)
ax.set(yticks=range(len(data)), yticklabels=[p["label"] for p in data],
       xticks=range(6), xticklabels=["Local LOO","5-shot","Retrieval\nmAP","DTD","CIFAR-100","Pet\nmIoU"])
ax.tick_params(length=0)
for spine in ax.spines.values():
    spine.set_visible(False)
ax.set_title("Downstream trade-offs", loc="left", fontsize=18, weight="bold")
footer(fig, "All values in %. Pet uses final spatial maps. DTD averages three official splits. Compare models within each column.")
save(fig, "downstream_tradeoffs")

names = {"jitter-200-seed42":"Stronger jitter", "resnet9-more-views-200-seed42":"Six local views",
         "resnet9-full-resolution-200":"Two full-size views", "resnet9-no-photometric-200":"No photometric aug.",
         "resnet9-reconstruction-200":"Masked reconstruction"}
data = [p for p in read("data/energy.csv") if p["name"] in names]
fig, ax = plt.subplots(figsize=(9.2,4.7), layout="constrained")
fig.get_layout_engine().set(rect=(0,.14,1,.86))
y = np.arange(len(data))
for offset, field, color, label in [(-.17,"between_energy_change",BLUE,"Between classes"),
                                    (.17,"within_energy_change",ORANGE,"Within classes")]:
    ax.barh(y+offset, [100*float(p[field]) for p in data], height=.30, color=color, label=label)
ax.axvline(0, color="#182c3c", lw=1)
ax.set(yticks=y, yticklabels=[names[p["name"]] for p in data], xlabel="Energy change vs tuned R9 (%)")
ax.invert_yaxis()
ax.legend(loc="lower right", frameon=False, fontsize=10)
ax.grid(axis="x", alpha=.2)
ax.set_title("Higher rank can hide weaker class separation", loc="left", fontsize=15, weight="bold")
footer(fig, "Native max2 on 750 development images. Two-view replay rank rose 24.98 → 30.18 while between-class energy fell 47.9%.")
save(fig, "class_energy")
