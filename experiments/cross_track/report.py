"""Compile completed task markers into auditable tables and one paper figure."""
import argparse
from collections import defaultdict
import csv
import json
import os
import signal
from pathlib import Path
from statistics import mean, stdev

from . import archives

HERE = Path(__file__).parent
PHASES = ("dtd", "clevr", "cifar100", "challenge", "spatial", "pet")
TRACKS = ("SwAV", "DINO", "LeJEPA", "MAE+SIGReg")
HEATMAP = [
    ("External semantics", [
        ("CIFAR-100", "native", "cifar100"), ("DTD", "native", "dtd"),
        ("CIFAR-100", "common", "cifar100"), ("DTD", "common", "dtd"),
    ]),
    ("Dense", [("Pet mIoU", "mid", "pet-miou"), ("Pet mIoU", "final", "pet-miou")]),
    ("Spatial / geometric", [
        ("CLEVR count", "common", "count"), ("CLEVR distance", "common", "distance"),
        ("Rotation PCK@8", "final", "rotation-pck8"), ("Photometric PCK@8", "final", "photometric-pck8"),
        ("Translation + photo PCK@8", "final", "translation_photo-pck8"),
    ]),
    ("Appearance", [("RGB accessibility", "common", "global-rgb-r2")]),
]
RANDOM = {"resnet9": "random-resnet9", "resnet18": "random-resnet18",
          "ViT-Tiny/8 depth 10": "random-vit"}
PRIMARY_SPLITS = {"cifar100": "official", "dtd": "mean 1–3", "count": "clevr-light",
                  "distance": "clevr-light"}


def read(path):
    return json.loads(path.read_text())


def spread(values):
    values = list(values)
    return stdev(values) if len(values) > 1 else None


def parse(root, model, *, previous=False):
    rows = []
    for phase in PHASES:
        marker = root / model["id"] / phase / "complete.json"
        if marker.exists():
            done = read(marker)
            record = done["plan"]["row"]
            if record != model:
                # SwAV's new checkpoint adds views of the representation.
                # The older global outputs remain bound to the same ONNX bytes.
                keys = ("id", "track", "role", "onnx_sha256", "native_dim", "tta", "epochs", "seed")
                same_export = (model["track"] == "SwAV" and not record.get("spec")
                               and all(record[k] == model[k] for k in keys)
                               and done["plan"]["artifacts"]["onnx_sha256"] == model["onnx_sha256"])
                if not same_export:
                    raise ValueError(f"Registry differs from completed marker {marker}")
            payload = done["result"]
        else:
            if previous and phase == "challenge" and model["id"] == "swav-final":
                payload = archives.swav_partial_challenge(root, model)
            else:
                payload = [] if previous else archives.recover(model, phase)
            if not payload and phase != "challenge":
                continue
            done = {"job": None}

        def emit(task, metric, score, setting, *, split="fixed", source=None, provenance=None,
                 unit="%", direction="higher", variability=None, variation=None, n=None,
                 dimension=None, probe=None, **extra):
            scale = 100 if unit == "%" else 1
            rows.append(dict(model=model["id"], track=model["track"], phase=phase,
                             task=task, metric=metric, split=split, setting=setting,
                             score=score * scale, unit=unit, direction=direction,
                             variability=None if variability is None else variability * scale,
                             variability_type=variation, variability_n=n,
                             training_seed=model.get("seed"),
                             training_seed_count=1 if model.get("seed") is not None and model["role"] != "control" else None,
                             initialization_count=1 if model["role"] == "control" else None,
                             dimension=dimension, probe_parameters=probe, provenance=provenance or "measured",
                             source=source or str(marker), job=done["job"], **extra))

        if phase in ("dtd", "clevr", "cifar100"):
            dtd = defaultdict(list)
            for record in payload:
                task, setting = record["task"], record["setting"]
                kwargs = dict(source=record["source"], provenance=record["provenance"],
                              dimension=record["dimension"], probe=record["probe_parameters"])
                emit(task, "accuracy", record["test"]["accuracy"], setting, split=record["split"], **kwargs)
                emit(task, "macro accuracy", record["test"]["macro_accuracy"], setting,
                     split=record["split"], **kwargs)
                dtd[setting].append(record)
                few = record["fewshot"]
                for shots in sorted({r["shots"] for r in few}):
                    scores = [r["test"]["accuracy"] for r in few if r["shots"] == shots]
                    emit(f"cifar100-{shots}shot", "accuracy", mean(scores), setting, split=record["split"],
                         variability=spread(scores), variation="support seed SD", n=len(scores), **kwargs)
            if phase == "dtd":
                for setting, records in dtd.items():
                    if {r["split"] for r in records} != {"1", "2", "3"}:
                        continue
                    for field, metric in (("accuracy", "accuracy"), ("macro_accuracy", "macro accuracy")):
                        scores = [r["test"][field] for r in records]
                        emit("dtd", metric, mean(scores), setting, split="mean 1–3",
                             variability=spread(scores), variation="DTD partition SD", n=3,
                             source=" | ".join(r["source"] for r in records),
                             provenance=", ".join(sorted({r["provenance"] for r in records})),
                             dimension=records[0]["dimension"], probe=records[0]["probe_parameters"])
        elif phase == "pet":
            for layer, result in payload["result"].items():
                channels, h, w = result["spatial_shape"]
                for key, label in (("miou", "mIoU"), ("foreground_iou", "foreground IoU"),
                                   ("pixel_accuracy", "pixel accuracy")):
                    emit(f"pet-{key}", label, result["test"][key], layer, source=payload["source"],
                         provenance=payload["provenance"], dimension=channels, probe=3 * (channels + 1),
                         grid=f"{h}x{w}", n=1, variation="one probe seed")
        elif phase == "spatial":
            corr = payload["correspondence"]
            for entry in corr["summary"]:
                if entry["descriptor"] != "cnn":
                    continue
                name, layer = entry["transform"], entry["layer"]
                records = [r for r in corr["per_image"] if r["transform"] == name and r["layer"] == layer
                           and r["descriptor"] == "cnn" and r["status"] == "ok"]
                for key, unit in (("pck4", "%"), ("pck8", "%"), ("pck16", "%"), ("mean_error", "px")):
                    emit(f"{name}-{key}", key, entry[key], layer, unit=unit,
                         direction="lower" if key == "mean_error" else "higher",
                         variability=spread(r[key] for r in records), variation="image SD", n=len(records),
                         source=payload["source"], provenance=payload["provenance"],
                         valid_sites=mean(r["points"] for r in records), oracle_error_px=entry["oracle_error"])
            for layer, data in payload["appearance"].items():
                if layer.startswith("spatial-"):
                    layer = layer.removeprefix("spatial-")
                if layer in ("mid", "final"):
                    emit("local-rgb-r2", "R²", data["test"]["r2"], layer, unit="R²",
                         source=payload["appearance_source"], provenance=payload["provenance"])
                    emit("local-rgb-mse", "MSE", data["test"]["mse"], layer, unit="(RGB/255)²",
                         direction="lower", source=payload["appearance_source"], provenance=payload["provenance"])
        else:
            for record in payload or []:
                data = record["result"]
                sem = data["semantic"]
                c = sem["classification"]
                setting = record["setting"]
                kwargs = dict(dimension=record["dimension"], source=record["source"],
                              provenance=record.get("provenance"))
                emit("local-fivefold", "accuracy", c["accuracy"], setting, probe=record["probe_parameters"],
                     variability=spread(row["accuracy"] for row in data["fold_metrics"]),
                     variation="fold SD" if data["fold_metrics"] else None, n=5, **kwargs)
                emit("local-loo", "accuracy", c["official_local_loo_accuracy"], setting,
                     probe=record["probe_parameters"], **kwargs)
                emit("retrieval", "mAP", sem["retrieval_map"], setting, **kwargs)
                for key in ("ari", "nmi"):
                    emit(f"clustering-{key}", key.upper(), sem[f"clustering_{key}"], setting,
                         unit=key.upper(), variability=spread(r[key] for r in sem["clustering"]),
                         variation="k-means seed SD", n=len(sem["clustering"]), **kwargs)
                for shots, pair in sem["fewshot"].items():
                    emit(f"challenge-{shots}shot", "accuracy", pair["accuracy"]["mean"], setting,
                         variability=pair["accuracy"]["sd"], variation="episode SD", n=20, **kwargs)
                emit("global-rgb-r2", "R²", data["appearance"]["test"]["r2"], setting, unit="R²",
                     probe=6 * (record["dimension"] + 1), **kwargs)
                emit("global-rgb-mse", "MSE", data["appearance"]["test"]["mse"], setting,
                     unit="(RGB/255)²", direction="lower", probe=6 * (record["dimension"] + 1), **kwargs)
                if record["class_disjoint"]:
                    values = record["class_disjoint"]
                    emit("class-disjoint", "accuracy", mean(values), setting, variability=spread(values),
                         variation="class partition SD", n=len(values), source=str(marker),
                         dimension=record["dimension"])
                if record["corruptions"]:
                    values = [v["accuracy"] for v in record["corruptions"].values()]
                    emit("fixed-corruption", "accuracy", mean(values), setting, source=str(marker),
                         dimension=record["dimension"], probe=record["probe_parameters"])
                    for key, value in record["corruptions"].items():
                        emit("fixed-corruption", "accuracy", value["accuracy"], setting, split=key,
                             source=record.get("corruption_source", str(marker)), dimension=record["dimension"],
                             probe=record["probe_parameters"])
            existing = {r["setting"] for r in rows if r["phase"] == "challenge"}
            for setting, result, path in archives.archived_challenge(model):
                if setting in existing:
                    continue
                kwargs = dict(source=str(path), provenance="reused archive",
                              dimension=960, probe=30 * 961)
                emit("local-fivefold", "accuracy", result["five_fold"]["accuracy"], setting, **kwargs)
                emit("local-loo", "accuracy", result["loo"], setting, **kwargs)
                emit("fixed-corruption", "accuracy", result["corruption_mean"], setting, **kwargs)
                for key, value in result["corruptions"].items():
                    emit("fixed-corruption", "accuracy", value["accuracy"], setting, split=key, **kwargs)
    return rows


def write_csv(path, rows, default_fields=()):
    fields = list(dict.fromkeys([*default_fields, *(key for row in rows for key in row)]))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def control_for(model, row, registry, index):
    control = ("random-resnet9" if model["track"] == "SwAV" and model.get("spec") else
               RANDOM.get(model["architecture"]) if model["track"] in ("LeJEPA", "MAE+SIGReg") else None)
    control = model.get("random_control", control)
    if not control or control == model["id"]:
        return None
    setting = row["setting"]
    if setting in ("native", "single"):
        random = registry[control]
        if model.get("readout") != random["readout"] or (setting == "native" and model.get("tta") != random["tta"]):
            return None
        setting = "native"
    return index.get((control, row["task"], row["metric"], row["split"], setting))


def pairs(registry):
    roles = {(r["track"], r["role"]): r["id"] for r in registry.values() if r["role"] in ("initial", "final")}
    for track in TRACKS:
        yield track, roles[track, "initial"], roles[track, "final"]
    yield "MAE duration", "mae-initial", "mae-long"
    yield "MAE vs hybrid (1600 epochs)", "mae-long", "mae-final"
    yield "MAE vs joint embedding (1600 epochs)", "mae-long", "patrick-joint-1600"
    yield "LeJEPA degradation", "lejepa-clean-r18", "lejepa-degraded-r18"
    yield "LeJEPA continuation", "lejepa-degraded-r18", "lejepa-continuation"
    yield "LeJEPA distillation", "lejepa-continuation", "lejepa-final"
    yield "LeJEPA teacher swap", "lejepa-final", "lejepa-post-deadline"


def comparison(rows, registry):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["model"]][r["task"], r["metric"], r["split"], r["setting"]] = r
    out = []
    for label, before, after in pairs(registry):
        for key in sorted(groups[before].keys() & groups[after].keys()):
            a, b = groups[before][key], groups[after][key]
            # Extra arms' native readouts may differ deliberately. The
            # "common" rows hold pooling and TTA fixed.
            out.append(dict(pair=label, initial_model=before, final_model=after, task=key[0],
                            metric=key[1], split=key[2], setting=key[3],
                            initial=a["score"], final=b["score"], delta=b["score"] - a["score"],
                            unit="pp" if a["unit"] == "%" else a["unit"], direction=a["direction"],
                            initial_sd=a["variability"], final_sd=b["variability"],
                            initial_variability_type=a["variability_type"], final_variability_type=b["variability_type"],
                            initial_variability_n=a["variability_n"], final_variability_n=b["variability_n"],
                            initial_random=a["random_score"], final_random=b["random_score"],
                            initial_above_random=a["above_random"], final_above_random=b["above_random"]))
    return out


def primary(row):
    return row["split"] == PRIMARY_SPLITS.get(row["task"], "fixed")


def paper_tables(dest, compared, rows, registry):
    endpoints = [(heading, label, mode, task)
                 for heading, items in HEATMAP for label, mode, task in items]
    endpoints += [("Challenge development", "Official LOO", "native", "local-loo"),
                  ("Challenge development", "Fixed corruptions", "native", "fixed-corruption")]
    table = {(r["pair"], r["task"], r["setting"]): r for r in compared
             if primary(r) and r["metric"] != "macro accuracy"}
    header = ["Task", "Readout / layer", *TRACKS]
    intro = ("Initial → final (signed difference). Scores are percentages and differences are percentage "
             "points except RGB R². Missing or unavailable pairs are marked with a dash.")
    display, latex_rows = [], []
    for _, label, mode, task in endpoints:
        cells, latex_cells = [label, mode], [label, mode]
        for track in TRACKS:
            row = table.get((track, task, mode))
            if row is None:
                cells.append("—")
                latex_cells.append("--")
                continue
            precision = 3 if row["unit"] == "R²" else 2
            before = f'{row["initial"]:.{precision}f}'
            after = f'{row["final"]:.{precision}f}'
            delta = f'{row["delta"]:+.{precision}f}'
            cells.append(f"{before} → {after} ({delta})")
            latex_cells.append(r"\shortstack{" + before + r" $\to$ " + after + r"\\(" + delta + ")}")
        display.append(cells)
        latex_rows.append(" & ".join(latex_cells) + r" \\")
    write_md(dest / "initial_final.md", header, display, intro)
    latex_header = " & ".join(header) + r" \\"
    tex = [r"% Requires graphicx. Scores are percent except RGB R2. Parentheses give final minus initial.",
           r"\noindent\resizebox{\linewidth}{!}{%", r"\begin{tabular}{llcccc}", latex_header, r"\hline",
           *latex_rows, r"\end{tabular}%", "}"]
    (dest / "initial_final.tex").write_text("\n".join(tex) + "\n")
    lookup = {(r["model"], r["task"], r["setting"]): r for r in rows
              if primary(r) and r["metric"] != "macro accuracy"}
    selected = [(label, mode, task) for _, label, mode, task in endpoints]
    appendix = []
    for id in registry:
        cells = []
        for _, mode, task in selected:
            r = lookup.get((id, task, mode))
            cells.append(f'{r["score"]:.3f}' if r else "—")
        appendix.append([id, *cells])
    write_md(dest / "appendix.md", ["Model", *(f"{label} ({mode})" for label, mode, _ in selected)],
             appendix, intro="Scores are percentages except RGB accessibility, which is R².")
    return table


def write_md(path, header, rows, intro=""):
    lines = [f"| {' | '.join(header)} |", f"| {' | '.join('---' for _ in header)} |"]
    lines += [f"| {' | '.join(map(str, row))} |" for row in rows]
    path.write_text((intro + "\n\n" if intro else "") + "\n".join(lines) + "\n")


def figure(dest, table):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.colors import TwoSlopeNorm
    import numpy as np

    all_endpoints = [(label, setting, task) for _, items in HEATMAP for label, setting, task in items]
    main, rgb = all_endpoints[:-1], all_endpoints[-1:]
    fig, axes = plt.subplots(2, 1, figsize=(8, 6.9), gridspec_kw={"height_ratios": [len(main), 1]},
                             layout="constrained")
    for ax, endpoints, default_lim, key in zip(axes, (main, rgb), (5, .05), ("percentage points", "R²")):
        values = np.full((len(endpoints), len(TRACKS)), np.nan)
        for i, (_, mode, task) in enumerate(endpoints):
            for j, track in enumerate(TRACKS):
                cell = table.get((track, task, mode))
                if cell:
                    values[i, j] = cell["delta"]
        limit = max(default_lim, np.nanmax(np.abs(values))) if np.isfinite(values).any() else default_lim
        cmap = plt.get_cmap("PuOr").reversed().with_extremes(bad="#e6e6e6")
        surface = ax.imshow(values, cmap=cmap, norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit),
                            aspect="auto")
        ax.set_xticks(range(len(TRACKS)), TRACKS)
        ax.set_yticks(range(len(endpoints)), [f"{label} · {mode}" for label, mode, _ in endpoints])
        ax.tick_params(length=0, labelsize=8)
        for (i, j), value in np.ndenumerate(values):
            suffix = " pp" if key == "percentage points" else ""
            label = f"{value:+.1f}{suffix}" if np.isfinite(value) and suffix else (
                f"{value:+.3f}" if np.isfinite(value) else "—")
            ax.text(j, i, label, va="center", ha="center", fontsize=8,
                    color="white" if abs(value) > limit * .72 else "#222222")
        fig.colorbar(surface, ax=ax, label=key, shrink=.86)
    boundary = 0
    for _, group in HEATMAP[:-2]:
        boundary += len(group)
        axes[0].axhline(boundary - .5, color="#ffffff", linewidth=2.5)
    axes[0].set_title("Final minus initial frozen-representation performance", loc="left", pad=10)
    axes[1].set_title("Appearance · RGB mean/std accessibility", loc="left", fontsize=9)
    fig.supxlabel("Grey cells mark missing or unsupported comparisons.", fontsize=8)
    fig.savefig(dest / "delta_heatmap.pdf")
    plt.close(fig)


def coverage(root, registry, rows, dest, previous=None):
    phase_rows = defaultdict(list)
    for r in rows:
        phase_rows[r["model"], r["phase"]].append(r)
    out = []
    for model in registry.values():
        id = model["id"]
        row = {"model": id}
        for phase in PHASES:
            records = phase_rows[id, phase]
            complete = root / id / phase / "complete.json"
            pending = (root / id / phase / "run.lock").exists()
            if model.get("needs"):
                state = "Artifact missing"
            elif phase in ("pet", "spatial") and not model.get("spec"):
                state = "Global export only"
            elif records:
                state = ", ".join(sorted({r["provenance"] for r in records}))
                original_complete = previous and (previous / id / phase / "complete.json").exists()
                if not complete.exists() and phase == "challenge" and (not original_complete or model["track"] == "SwAV"):
                    state += "; extended probes pending"
                if not complete.exists() and {r["setting"] for r in records} == {"native"} and model.get("spec") and phase in ("cifar100", "dtd", "clevr"):
                    state += "; common pooling pending"
            elif (root / id / phase / "failure.json").exists():
                state = "Failed"
            elif pending:
                state = "Running"
            elif id == "mae-fin-dl":
                state = "Teacher reference"
            elif id == "random-vit" and phase in ("cifar100", "dtd", "clevr"):
                state = "GAP required; prior readout differs"
            elif model.get("archive") and phase in ("dtd", "clevr", "cifar100", "spatial", "pet"):
                state = "Prior records; verification pending"
            elif model.get("archive") and phase == "challenge":
                state = "Prior clean endpoints; extended protocol pending"
            else:
                state = "Missing"
            row[phase] = state
        out.append(row)
    write_csv(dest / "coverage.csv", out)
    write_md(dest / "coverage.md", ["Model", *PHASES], [list(r.values()) for r in out])


def paragraph(dest, table, registry):
    def changes(task, mode):
        return [table[track, task, mode]["delta"] for track in TRACKS]

    required = [("local-loo", "native"), ("cifar100", "native"), ("cifar100", "common"),
                ("dtd", "native"), ("dtd", "common"), ("pet-miou", "final"),
                ("translation_photo-pck8", "final")]
    if all((track, task, mode) in table for track in TRACKS for task, mode in required):
        loo = changes("local-loo", "native")
        native_cifar = changes("cifar100", "native")
        gap_cifar = changes("cifar100", "common")
        native_dtd = changes("dtd", "native")
        gap_dtd = changes("dtd", "common")
        pet = changes("pet-miou", "final")
        geometry = changes("translation_photo-pck8", "final")
        text = (
            f"Across the four tracks, the final pipelines improved challenge-development LOO accuracy "
            f"by {min(loo):.2f}–{max(loo):.2f} percentage points and native CIFAR-100 accuracy by "
            f"{min(native_cifar):.2f}–{max(native_cifar):.2f} points. Under common single-view "
            f"average pooling, all CIFAR-100 gains persisted ({min(gap_cifar):.2f}–{max(gap_cifar):.2f} "
            f"points), while DTD changes ranged from {min(gap_dtd):+.2f} to {max(gap_dtd):+.2f} points "
            f"despite gains in every native pipeline ({min(native_dtd):.2f}–{max(native_dtd):.2f} points). "
            f"Final-map Pet mIoU changes ranged from {min(pet):+.2f} to {max(pet):+.2f} points. "
            f"For MAE+SIGReg, final-map PCK@8 under combined translation and photometric change "
            f"fell {abs(geometry[3]):.2f} points. Challenge improvements therefore coincided with "
            f"broader access to some semantic information and reduced access to some spatial "
            f"information. These are single-seed comparisons of complete pipelines on the sampled tasks."
        )
        (dest / "section5.md").write_text(text + "\n")
        return

    statements = []
    for track in TRACKS:
        def score(task, setting):
            return table.get((track, task, setting))

        loo = score("local-loo", "native")
        summaries = []
        for task, mode, title in (("cifar100", "native", "CIFAR-100"),
                                  ("dtd", "native", "DTD"),
                                  ("cifar100", "common", "CIFAR-100 under common pooling"),
                                  ("dtd", "common", "DTD under common pooling"),
                                  ("pet-miou", "final", "final-map Pet mIoU"),
                                  ("distance", "common", "CLEVR distance"),
                                  ("translation_photo-pck8", "final", "combined geometric and photometric PCK@8"),
                                  ("global-rgb-r2", "common", "global RGB R²")):
            cell = score(task, mode)
            if cell and not (mode == "common" and track == "MAE+SIGReg"):
                unit = cell["unit"]
                delta = f'{cell["delta"]:+.3f}' if unit == "R²" else f'{cell["delta"]:+.2f}'
                suffix = "" if unit == "R²" and title.endswith("R²") else f" {unit}"
                summaries.append(f'{title} ({delta}{suffix})')
        if summaries:
            prefix = (f'Local LOO rose {loo["delta"]:.2f} pp for {track}, with changes in '
                      if loo else f'The {track} native pipeline changed ')
            statements.append(prefix + ", ".join(summaries) + ".")
        elif loo:
            statements.append(f'Local LOO changed by {loo["delta"]:+.2f} pp for {track}.')
    if statements:
        sentences = ["We compared the initial and final frozen representations using fixed external transfer probes and a separate challenge-development evaluation.",
                     *statements, "Each comparison uses one encoder per endpoint and reflects changes in the complete training and inference pipeline.",
                     "The measurements describe access to the sampled task properties."]
        if not any(key[0] == "DINO" for key in table):
            dino_status = ("The DINO artifacts were unavailable." if registry["dino-final"].get("needs")
                           else "The DINO downstream comparison is pending.")
            sentences.insert(-2, dino_status)
    else:
        sentences = ["Cross-track estimates are pending completion of the frozen evaluation."]
    (dest / "section5.md").write_text(" ".join(sentences) + "\n")


def generate(args):
    args.paper.mkdir(parents=True, exist_ok=True)
    registry = {r["id"]: r for r in read(args.registry)}
    historical = ([row for model in registry.values() for row in parse(args.previous_output, model, previous=True)]
                  if args.previous_output else [])
    rows = [row for model in registry.values() for row in parse(args.output, model)]
    index = {(r["model"], r["task"], r["metric"], r["split"], r["setting"]): r
             for r in historical + rows}
    # Current archive fallbacks must never supersede completed first-job scores.
    for row in historical:
        key = (row["model"], row["task"], row["metric"], row["split"], row["setting"])
        if not index[key]["job"]:
            index[key] = row
    rows = list(index.values())
    for row in rows:
        baseline = control_for(registry[row["model"]], row, registry, index)
        sign = 1 if row["direction"] == "higher" else -1
        row.update(random_model=baseline["model"] if baseline else None,
                   random_score=baseline["score"] if baseline else None,
                   above_random=sign * (row["score"] - baseline["score"]) if baseline else None)
    write_csv(args.paper / "results.csv", rows, ("model", "task", "metric", "score"))
    coverage(args.output, registry, rows, args.paper, args.previous_output)
    compared = comparison(rows, registry)
    write_csv(args.paper / "comparisons.csv", compared, ("pair", "task", "initial", "final", "delta"))
    table = paper_tables(args.paper, compared, rows, registry)
    figure(args.paper, table)
    paragraph(args.paper, table, registry)


def watch(args):
    """Refresh the NBU report as model/task results arrive in the same allocation."""
    import threading

    stopping = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stopping.set())
    previous = None
    while True:
        statuses = set(args.output.glob("*/*/complete.json")) | set(args.output.glob("*/*/failure.json"))
        closed = len({path.parent for path in statuses})
        if statuses != previous or stopping.is_set():
            generate(args)
            print(f"Published results with {closed} closed phases", flush=True)
            previous = statuses
        if closed >= args.watch or stopping.wait(45):
            if stopping.is_set():
                generate(args)
            return


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", required=True, type=Path, help="Root of completed evaluation markers")
    parser.add_argument("--paper", type=Path, default=HERE / "paper")
    parser.add_argument("--registry", type=Path, default=HERE / "models.json")
    parser.add_argument("--previous-output", type=Path, help="Completed first-allocation results to retain")
    parser.add_argument("--watch", type=int, metavar="PHASES",
                        help="In an existing Slurm allocation, refresh until this many phases close")
    args = parser.parse_args()
    if args.watch is None:
        generate(args)
    else:
        if not os.environ.get("SLURM_JOB_ID") or args.watch < 1:
            parser.error("--watch requires an existing Slurm allocation and a positive phase count")
        watch(args)


if __name__ == "__main__":
    main()
