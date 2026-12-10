"""Consolidate cached metadata and scores. Run from any directory."""
import csv
import json
import os
import re
from pathlib import Path
from statistics import mean, stdev

OUT = Path(__file__).resolve().parent
os.chdir(OUT.parent)
E = Path("experiment_outputs")
N = Path("/nbu/people/ppopescu/stable-challenge-image-next-round")
R = E / "next-round"
A = E / "augmentation-study/seed42-200-diversity-retry"
S = E / "sweeps/lejepa-lr-sigreg-seed42"
C = N / "cnn-round"
V = N / "vit-transfer"
L = N / "vit-locale"
D = N / "resnet18-degradation-400"
runs, rows = {}, {}


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, data, delimiter=","):
    fields = list(dict.fromkeys(key for row in data for key in row))
    with (OUT / path).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, delimiter=delimiter)
        writer.writeheader()
        writer.writerows(data)


def register(name, directory, record=None, native=None, arch=None, plan=None):
    record = record or {}
    config_path = next((p for p in [directory / "resolved.json", directory / "config.json"] if p.is_file()), None)
    config = load(config_path) if config_path else {}
    cfg = record.get("config") or config.get("config", config)
    arch = arch or record.get("architecture") or cfg.get("backbone", "resnet9")
    native = native or record.get("pooling") or cfg.get("readout") or {"resnet18": "gap", "vit-tiny-p8": "cls"}.get(arch, "max2")
    key = record.get("checkpoint")
    runs[name] = dict(directory=directory, architecture=arch, native_readout=native,
                      seed=cfg.get("seed"), planned_epochs=plan or record.get("training_horizon") or cfg.get("epochs"),
                      objective=cfg.get("objective") or ("SIGReg + masked reconstruction" if "reconstruction" in name else "SIGReg"),
                      encoder_parameters=record.get("parameters") or {"resnet9": 2437696, "resnet18": 4365480}.get(arch),
                      config_source=str(config_path or ""), augmentation_policy=json.dumps(cfg, separators=(",", ":")) if cfg else "",
                      terminal_checkpoint=key, terminal_hash=record.get("checkpoint_sha256"))


def add(name, epoch, readout, source, metrics=None, **evidence):
    run = runs[name]
    key = (name, int(epoch), readout)
    row = rows.setdefault(key, dict(run_id=name, checkpoint_epoch=int(epoch), evaluation_readout=readout,
                                    **{k: v for k, v in run.items() if k not in ("directory", "terminal_checkpoint", "terminal_hash")}))
    sources = row.setdefault("metric_sources", [])
    if str(source) not in sources:
        sources.append(str(source))
    aliases = dict(accuracy="fivefold", five_fold="fivefold", outer_accuracy="fivefold",
                   official_local_loo_accuracy="loo", official_local_loo="loo", macro_accuracy="macro",
                   retrieval="retrieval_map", fold_sd_accuracy="fold_sd")
    for k, val in (metrics or {}).items():
        k = aliases.get(k, k)
        if k in {"fivefold", "loo", "macro", "fold_sd", "fewshot5", "retrieval_map", "ari", "nmi",
                 "knn5", "dimensions", "rgb_r2", "rgb_mse", "appearance_r2", "global_rgb"} or k.startswith(("mid_", "final_")):
            val = float(val) if val not in (None, "") else None
            if val is not None and k in row and abs(row[k] - val) > 1e-8:
                item = [k, val, str(source)]
                conflicts = row.setdefault("alternate_metric_records", [])
                if item not in conflicts:
                    conflicts.append(item)
            elif val is not None:
                row[k] = val
    for k, v in evidence.items():
        if v is not None and v != "":
            row.setdefault(k, v)
    return row


manifest = R / "provenance/final-checkpoints.json"
for entry in load(manifest)["checkpoints"]:
    register(entry["name"], Path(entry["checkpoint"]).parent.parent, entry)
aliases = {"tuned-200-seed43": "winner-200-seed43", "tuned-200-seed44": "winner-200-seed44"}
for name in ("random-resnet9", "random-resnet18"):
    register(name, R / "frozen" / name, arch=name.removeprefix("random-"), plan="untrained")
    runs[name]["objective"] = "untrained"
for path in [R / "performance_matrix.csv", E / "green-area/downstream/performance_matrix.csv",
             R / "frozen/matrix.csv", R / "final-frozen/matrix.csv"]:
    for rec in read(path):
        name = rec.get("model", rec.get("name"))
        if "++" in name:
            if name not in runs:
                parts = [aliases.get(x, x) for x in name.split("++")]
                register(name, R / "frozen", arch="encoder pair", native="component-specific", plan="component-specific")
                runs[name].update(objective="frozen concatenation",
                                  encoder_parameters=sum(runs[p]["encoder_parameters"] for p in parts),
                                  terminal_checkpoint=[runs[p]["terminal_checkpoint"] for p in parts],
                                  seed=[runs[p]["seed"] for p in parts])
            add(name, 0, "concat avgmax + avgmax", path, rec)
            continue
        model, _, ro = name.partition("__")
        model = aliases.get(model, model)
        if model in runs:
            ep = runs[model]["planned_epochs"]
            add(model, ep if isinstance(ep, int) else 0, rec.get("readout") or ro, path, rec, source_matrix=rec.get("source_matrix"))

for path in [S / "comparison.csv", S / "continued-200/comparison.json"]:
    data = read(path) if path.suffix == ".csv" else load(path)
    if isinstance(data, dict):
        continue
    for rec in data:
        if rec.get("status", "completed") != "completed":
            continue
        cell = rec["name"]
        directory = path.parent / cell
        name = "tuned-200-seed42" if directory == S / "continued-200/lr-0.003_lambda-0.005" else ("sweep-" if path.suffix == ".csv" else "continued-") + cell
        if name not in runs:
            register(name, directory)
        if path.suffix == ".json":
            rec = dict(accuracy=rec["accuracy_200"], macro=rec["macro_200"],
                       loo=rec["official_loo_200"], fold_sd=rec["fold_sd_200"])
        add(name, 200 if path.suffix == ".json" else 100, "max2", path, rec)

for path in sorted((S / "continued-200").glob("*/config.json")):
    name = "tuned-200-seed42" if path.parent.name == "lr-0.003_lambda-0.005" else "continued-" + path.parent.name
    if name not in runs:
        register(name, path.parent, plan=200)

for rec in read(A / "comparison.csv"):
    name = {"control": "tuned-200-seed42", "jitter-strong": "jitter-200-seed42", "local-min10": "crop-200-seed42"}[rec["name"]]
    p = A / rec["name"] / ("epoch" + rec["epoch"]) / "provenance.json"
    meta = load(p)
    add(name, rec["epoch"], "max2", A / "comparison.csv", rec,
        checkpoint_path=meta.get("checkpoint"), checkpoint_sha256=meta.get("checkpoint_sha256"), evaluation_provenance=str(p))

for root in [L, C, V, D.parent]:
    for directory in sorted(root.iterdir()):
        name = directory.name
        if not directory.is_dir() or name in runs:
            continue
        if root == D.parent and directory != D:
            continue
        if not any((directory / cfg).is_file() for cfg in ("config.json", "resolved.json")):
            continue
        register(name, directory, native="gap" if root == V else None,
                 arch="ViT-Tiny p8 (Patrick recipe)" if root == V else None)

# Direct validation files carry the actual evaluated artifact's identity.
milestone = E / "milestone-evaluation/epoch150-vs200"
for name, run in runs.items():
    directory = run["directory"]
    horizon = run["planned_epochs"]
    if not isinstance(horizon, int):
        continue
    paths = set(directory.glob("epoch*/validation/results.json"))
    for pattern in ("validation/results.json", "cross_validation/results.json"):
        candidate = directory / pattern
        if candidate.is_file():
            paths.add(candidate)
    suffix = re.search(r"(baseline|winner)-200-seed(\d+)", name)
    if suffix:
        candidate = milestone / f"{suffix[1]}-seed-{suffix[2]}" / "validation/results.json"
        if candidate.is_file():
            paths.add(candidate)
    for p in sorted(paths):
        doc = load(p)
        data = doc.get("results", {}).get("trained", {})
        if not data:
            continue
        match = re.search(r"/epoch(\d+)/", str(p))
        epoch = int(match[1]) if match else (150 if p.is_relative_to(milestone) else 100 if name.startswith("sweep-") else horizon)
        model = doc.get("models", {}).get("trained", {})
        onnx = Path(model["path"]) if model.get("path") else None
        meta = load(p.parent.parent / "provenance.json")
        add(name, epoch, run["native_readout"], p, data["metrics"],
            checkpoint_path=meta.get("checkpoint"), checkpoint_sha256=meta.get("checkpoint_sha256"),
            evaluated_onnx=str(onnx) if onnx else None, evaluated_onnx_sha256=model.get("sha256"),
            evaluated_onnx_bytes=onnx.stat().st_size if onnx and onnx.is_file() else None)
    if name == "tuned-200-seed42":
        p = milestone / "winner-seed-42/validation/results.json"
        add(name, 150, "max2", p, load(p)["results"]["trained"]["metrics"])
    for p in sorted(directory.glob("epoch*/challenge.json")):
        data = load(p)
        epoch = int(p.parent.name[5:])
        scores = data.get("scores", {run["native_readout"]: data.get("metrics", {})})
        for ro, metrics in scores.items():
            add(name, epoch, ro, p, metrics, checkpoint_sha256=data.get("checkpoint_sha256"),
                training_seconds=data.get("cumulative_training_seconds"), optimizer_steps=data.get("steps"))

for p in sorted((V / "resnet18-milestones").glob("epoch*/readouts.json")):
    data = load(p)
    for ro, scores in data["scores"].items():
        add("resnet18-tuned-1600", data["epoch"], ro, p, scores, checkpoint_sha256=data.get("checkpoint_sha256"))


def add_endpoint(name, epoch, p, data, artifact_dir):
    for ro, scores in data.get("readouts", {}).items():
        meta = load(artifact_dir / "encoder.json")
        row = add(name, epoch, ro, p, scores, checkpoint_path=meta.get("spec", {}).get("checkpoint"), checkpoint_sha256=meta.get("checkpoint_sha256"))
        external = {k: v for k, v in data.get("external", {}).items() if k.startswith(ro + "-")}
        for k in ("external", "pet", "local_rgb", "correspondence", "corruption", "domains"):
            value = (external if k == "external" else (data.get(k) or {}).get(ro) if k in ("corruption", "domains") else data.get(k))
            if value:
                row.setdefault(k + "_results", value)
        dtd = [external[k]["accuracy"] for k in [f"{ro}-dtd-{i}" for i in (1, 2, 3)] if k in external]
        if len(dtd) == 3:
            row.setdefault("dtd_test", mean(dtd))
        if f"{ro}-cifar100-official" in external:
            row.setdefault("cifar100_test", external[f"{ro}-cifar100-official"]["accuracy"])
        if data.get("pet", {}).get("final"):
            row.setdefault("final_pet_miou", data["pet"]["final"]["miou"])
        export = data.get("exports", {}).get(ro) or {}
        if export:
            row.setdefault("exports", []).append(dict(metadata_path=str(artifact_dir / f"{ro}.json"),
                                                       **{k: export[k] for k in ("bytes", "sha256", "path", "checkpoint_sha256", "spec") if k in export}))
            row.setdefault("export_bytes", export.get("bytes"))


for p in [C / "downstream/comparison.json", V / "comparison.json", D / "evaluation/comparison.json"]:
    doc = load(p)
    for model, data in doc.get("endpoints", doc).items():
        name = {"degradation": D.name, "tuned-control": "resnet18-tuned-400-seed42"}.get(model, model)
        if name.startswith("lejepa-only") and name not in runs:
            register(name, C / "patrick" / name, native="gap", arch="ViT-Tiny (Patrick control)",
                     plan=1600 if name.endswith("1600") else 400)
        if name not in runs:
            continue
        directory = p.parent / model if p.parent != V else V / "downstream" / model
        if name.startswith("lejepa-only"):
            directory = C / "patrick" / name
            hp = directory.parent / "handoff-provenance.json"
            rec = load(hp)["runs"][name]
            runs[name].update(seed=rec["args"]["seed"], config_source=str(hp),
                              augmentation_policy=json.dumps(rec["args"], separators=(",", ":")),
                              encoder_parameters=load(V / "vit-multicrop/preflight-status.json")["parameters"])
            add(name, runs[name]["planned_epochs"], "gap", hp,
                handoff_evidence=rec["manifest"], evaluated_onnx_sha256=rec["hashes"]["model.onnx"])
        add_endpoint(name, runs[name]["planned_epochs"], p, data, directory)

for ep, data in load(V / "vit-multicrop-1600/development-endpoints.json").items():
    p = V / "vit-multicrop-1600/development-endpoints.json"
    ext = p.with_name("external-test-endpoints.json")
    add_endpoint("vit-multicrop-1600", int(ep), p, data | load(ext)[ep], V / f"downstream/vit-multicrop-1600-epoch{ep}")
    for ro in data["readouts"]:
        add("vit-multicrop-1600", ep, ro, ext)

p = R / "external/final_external_matrix.csv"
for data in read(p):
    model = aliases.get(data["model"], data["model"])
    if model not in runs or data["fewshot"] == "True":
        continue
    epoch = runs[model]["planned_epochs"]
    row = add(model, epoch if isinstance(epoch, int) else 0, data["readout"], p)
    row.setdefault("external_matrix_records", {})[data["task"]] = data
    if data["task"] in ("dtd", "cifar100"):
        row.setdefault(data["task"] + "_test", float(data["test_accuracy"]))

for p in [R / "final-frozen/exports/manifest.json", R / "frozen/exports/manifest.json"]:
    doc = load(p)
    if not isinstance(doc, list):
        continue
    for item in doc:
        model, _, ro = item["name"].partition("__")
        if model not in runs:
            continue
        horizon = runs[model]["planned_epochs"]
        row = add(model, horizon if isinstance(horizon, int) else 0, ro or "concat avgmax + avgmax", p)
        row.setdefault("exports", []).append({k: item[k] for k in ("path", "sha256", "size_bytes") if k in item})
        row.setdefault("export_bytes", item.get("size_bytes"))

# Attach exact retained/checkpoint archive references and measured resource data.
controls = {
    "tuned-200-seed42": ("original-200-seed42", 200, "max2"),
    "winner-200-seed43": ("baseline-200-seed43", 200, "max2"),
    "winner-200-seed44": ("baseline-200-seed44", 200, "max2"),
    "tuned-400-seed43": ("winner-200-seed43", 200, "max2"),
    "resnet9-original-400-seed42": ("original-200-seed42", 200, "max2"),
    "resnet18-tuned-200-seed42": ("tuned-200-seed42", 200, "max2"),
    "resnet18-tuned-400-seed42": ("resnet18-tuned-200-seed42", 200, "gap"),
    "resnet18-tuned-1600": ("resnet18-tuned-400-seed42", 400, "gap"),
    "vit-tiny-p8-sigreg-200": ("resnet9-sigreg-matched-200", 200, "max2"),
    "vit-tiny-p8-localereg-200": ("vit-tiny-p8-sigreg-200", 200, "cls"),
    "resnet9-localereg-200": ("resnet9-sigreg-matched-200", 200, "max2"),
    "vit-moderate": ("lejepa-only", 400, "gap"),
    "vit-multicrop": ("lejepa-only", 400, "gap"),
    "vit-multicrop-moderate": ("vit-multicrop", 400, "gap"),
    "vit-multicrop-1600": ("vit-multicrop", 400, "gap"),
    D.name: ("resnet18-tuned-400-seed42", 400, "gap"),
}
for name in ("jitter-200-seed42", "crop-200-seed42", "statpool-200-seed42", "resnet9-more-views-200-seed42",
             "resnet9-full-resolution-200", "resnet9-no-photometric-200", "resnet9-reconstruction-200"):
    controls[name] = ("tuned-200-seed42", 200, "max2")

for (name, epoch, ro), row in rows.items():
    run = runs[name]
    directory = run["directory"]
    candidates = sorted((directory / "checkpoints").glob(f"retained-epoch-{epoch-1:03d}-step-*"))
    candidates += [directory / f"epoch{epoch}" / file for file in ("encoder.ckpt", "encoder.pt", "model.pt")]
    if epoch == run["planned_epochs"] or "++" in name:
        if run["terminal_checkpoint"]:
            row.setdefault("checkpoint_path", run["terminal_checkpoint"])
        if run["terminal_hash"]:
            row.setdefault("checkpoint_sha256", run["terminal_hash"])
        candidates += [directory / file for file in ("checkpoints/last.ckpt", "last.pt")]
    paths = [str(p) for p in candidates if p.is_file()]
    if paths:
        row.setdefault("checkpoint_path", paths[0])
        row["checkpoint_path_candidates"] = paths
    if row.get("evaluated_onnx_bytes"):
        row.setdefault("export_bytes", row["evaluated_onnx_bytes"])
    for history in [directory / "history.json"]:
        if history.suffix == ".csv" and history.is_file():
            records = read(history)
        elif history.is_file():
            records = load(history)
        else:
            continue
        if isinstance(records, list) and records and isinstance(records[0], dict) and "seconds" in records[0]:
            subset = [x for x in records if int(x["epoch"]) <= epoch]
            if subset and int(subset[-1]["epoch"]) == epoch:
                row.setdefault("training_seconds", sum(float(x["seconds"]) for x in subset))
                row.setdefault("optimizer_steps", subset[-1].get("step"))
                row.setdefault("time_source", str(history))
    if name.startswith("sweep-"):
        ctrl = ("sweep-lr-0.001_lambda-0.02", epoch, "max2")
    elif "++" in name:
        row["control"] = " | ".join(f"{aliases.get(p,p)}@{runs[aliases.get(p,p)]['planned_epochs']}/avgmax" for p in name.split("++"))
        continue
    elif ro != run["native_readout"] and (name, epoch, run["native_readout"]) in rows:
        ctrl = (name, epoch, run["native_readout"])
    else:
        ctrl = controls.get(name)
    if ctrl:
        row["control"] = f"{ctrl[0]}@{ctrl[1]}/{ctrl[2]}"

# SADL was evaluated retrospectively on existing features.
p = N / "sadl/class-energy/class-energy.csv"
for rec in read(p):
    if rec["domain"] != "all":
        continue
    model = aliases.get(rec["name"], rec["name"])
    if model not in runs:
        continue
    ep = rec["epoch"] or runs[model]["planned_epochs"]
    if isinstance(ep, str) and not ep.isdigit():
        ep = 0
    key = (model, int(ep), rec["readout"])
    if key in rows:
        rows[key]["sadl_retrospective_energy"] = rec | {"source": str(p)}

for p in [E / "backbone-pooling/frozen-readouts/comparison.csv", E / "green-area/resnet18-pooling/comparison.csv"]:
    for rec in read(p):
        model = rec["checkpoint"]
        if model in runs:
            run = runs[model]
            add(model, run["planned_epochs"], rec["readout"], p, rec,
                checkpoint_path=run["terminal_checkpoint"], checkpoint_sha256=run["terminal_hash"])
            if (model, run["planned_epochs"], run["native_readout"]) in rows and rec["readout"] != run["native_readout"]:
                rows[model, run["planned_epochs"], rec["readout"]].setdefault("control", f'{model}@{run["planned_epochs"]}/{run["native_readout"]}')

p = N / "sadl/metrics.csv"
for rec in read(p):
    key = (aliases.get(rec["name"], rec["name"]), int(rec["epoch"] or 0), rec["readout"])
    if key in rows:
        rows[key].setdefault("sadl_retrospective_replays", []).append({k: v for k, v in rec.items() if v})
        add(*key, p)

for row in rows.values():
    name, epoch, ro = row["run_id"], row["checkpoint_epoch"], row["evaluation_readout"]
    run = runs[name]
    directory = run["directory"]
    p = directory / "resources.json"
    resource = load(p)
    epochs = resource.get("epochs", {})
    if isinstance(epochs, dict) and epoch > 0 and all(str(i) in epochs for i in range(1, epoch+1)):
        row.setdefault("training_seconds", sum(epochs[str(i)]["seconds"] for i in range(1, epoch+1)))
        row.setdefault("time_source", str(p))
        row.setdefault("training_gpu", resource.get("gpu"))
    if not row.get("encoder_parameters"):
        pre = load(directory / "preflight-status.json") or load(directory / "preflight.json")
        if name.startswith(("vit-tiny", "vit-moderate", "vit-multicrop")):
            row["encoder_parameters"] = pre.get("parameters")
    if not row.get("optimizer_steps") and name == "resnet18-tuned-1600":
        # The long-run schedule audit records 58 optimizer updates per completed epoch.
        p = directory / "preflight.json"
        updates = load(p).get("updates_per_epoch")
        if updates and row["seed"] == 42 and epoch:
            row["optimizer_steps"] = updates * epoch
            row["step_source"] = str(p) + " (updates/epoch; FP32)"
    if not row.get("optimizer_steps"):
        candidates = row.get("checkpoint_path_candidates", [])
        steps = [re.search(r"-step-(\d+)", path) for path in candidates]
        if any(steps):
            row["optimizer_steps"] = int(next(step[1] for step in steps if step))
    for export in row.get("exports", []):
        if export.get("metadata_path"):
            path = Path(export["metadata_path"]).with_suffix(".onnx")
            if path.is_file():
                export.setdefault("path", str(path))
    chk = row.get("checkpoint_path")
    if isinstance(chk, str):
        sidecar = Path(chk + ".archived.json")
        if sidecar.is_file():
            row["checkpoint_archive_record"] = str(sidecar)
            row["checkpoint_archive_metadata"] = load(sidecar)

# The winning screen and its continuation share the first 100 epochs.
for cell in ("lr-0.003_lambda-0.005", "lr-0.001_lambda-0.005"):
    a = ("sweep-" + cell, 100, "max2")
    b = ("tuned-200-seed42" if "0.003" in cell else "continued-" + cell, 100, "max2")
    if a not in rows:
        continue
    origin = rows.pop(a)
    if b not in rows:
        rows[b] = origin | {"run_id": b[0], "control": "sweep-lr-0.001_lambda-0.02@100/max2"}
    else:
        dest = rows[b]
        assert abs(dest["loo"] - origin["loo"]) < 1e-8
        for k, v in origin.items():
            dest.setdefault(k, v)
        dest["metric_sources"] = list(dict.fromkeys(dest["metric_sources"] + origin["metric_sources"]))
        dest["screening_checkpoint_evidence"] = {k: v for k, v in origin.items() if "checkpoint" in k or "onnx" in k}
    rows[b]["planned_epochs"] = 200

p = C / "offline-ensemble/results.json"
doc = load(p)
for item in doc["pairs"]:
    parts = item["components"]
    if any(part not in runs for part in parts):
        continue
    name = item["name"]
    register(name, p.parent, arch="encoder pair", native="component-specific", plan="component-specific")
    runs[name]["objective"] = "frozen concatenation"
    component_readouts = [doc["sources"][part]["readout"] for part in parts]
    ro = "concat " + " + ".join(component_readouts)
    row = add(name, 0, ro, p, item["metrics"] | {"dimensions": item["dimensions"]})
    row["control"] = " | ".join(f"{part}@{runs[part]['planned_epochs']}/{readout}" for part, readout in zip(parts, component_readouts))
    row["component_evidence"] = {part: doc["sources"][part] for part in parts}
    row["gain_over_best_component"] = item["gain_over_best_component"]

for p in (V / "resnet18-milestones").glob("epoch*/last_two_avgmax.json"):
    export = load(p)
    epoch = int(p.parent.name[5:])
    row = add("resnet18-tuned-1600", epoch, "last_two_avgmax", p)
    path = p.with_suffix(".onnx")
    row.setdefault("exports", []).append({"path": str(path), "sha256": export.get("sha256", export.get("onnx_sha256")),
                                          "size_bytes": path.stat().st_size, "metadata_path": str(p)})
    row["export_bytes"] = path.stat().st_size

BASE = ("original-200-seed42", 200, "max2")
TUNE = ("tuned-200-seed42", 200, "max2")
R18 = ("resnet18-tuned-400-seed42", 400, "gap")
SELECT = ("resnet18-tuned-400-seed42", 400, "last_two_avgmax")
PAIRS = [
    ("Optimization", "LR + SIGReg tuning", [BASE, ("baseline-200-seed43",200,"max2"), ("baseline-200-seed44",200,"max2")],
     [TUNE, ("winner-200-seed43",200,"max2"), ("winner-200-seed44",200,"max2")], "3 paired seeds"),
    ("Crops", "Smaller local crops", [TUNE], [("crop-200-seed42",200,"max2")], "1 seed"),
    ("Crops", "Six local views", [TUNE], [("resnet9-more-views-200-seed42",200,"max2")], "1 seed, view mix"),
    ("Crops", "Two full-resolution views", [TUNE], [("resnet9-full-resolution-200",200,"max2")], "1 seed, recipe"),
    ("Photometric", "Remove photometric aug.", [TUNE], [("resnet9-no-photometric-200",200,"max2")], "1 seed"),
    ("Architecture", "R9 → compact R18", [TUNE], [("resnet18-tuned-200-seed42",200,"gap")], "1 seed, recipe"),
    ("Duration", "R18 200 → 400 epochs", [("resnet18-tuned-200-seed42",200,"gap")], [R18], "1 seed, schedules"),
    ("Frozen pooling", "R18 GAP → multiscale", [R18], [SELECT], "same encoder"),
    ("Degradation", "Train with degradations", [R18], [(D.name,400,"gap")], "1 seed, clean"),
    ("Photometric", "Stronger jitter", [TUNE], [("jitter-200-seed42",200,"max2")], "1 seed"),
    ("Pooling during training", "R9 statistical training vs frozen statistics", [("tuned-200-seed42",200,"avgmaxstd")], [("statpool-200-seed42",200,"avgmaxstd")], "1 seed"),
    ("Frozen pooling", "R18 GAP → final statistics", [R18], [("resnet18-tuned-400-seed42",400,"avgmaxstd")], "same encoder"),
    ("Objective", "R9 LocaLeReg", [("resnet9-sigreg-matched-200",200,"max2")], [("resnet9-localereg-200",200,"max2")], "1 seed"),
    ("Objective", "ViT LocaLeReg", [("vit-tiny-p8-sigreg-200",200,"cls")], [("vit-tiny-p8-localereg-200",200,"cls")], "1 seed"),
    ("Objective", "R9 masked reconstruction", [TUNE], [("resnet9-reconstruction-200",200,"max2")], "1 seed"),
    ("Architecture", "Small ViT vs matched-recipe R9", [("resnet9-sigreg-matched-200",200,"max2")], [("vit-tiny-p8-sigreg-200",200,"cls")], "1 seed, recipe"),
    ("ViT transfer", "Patrick control → multicrop", [("lejepa-only",400,"gap")], [("vit-multicrop",400,"gap")], "1 seed, recipe"),
    ("ViT transfer", "Patrick control → moderate", [("lejepa-only",400,"gap")], [("vit-moderate",400,"gap")], "1 seed, recipe"),
    ("ViT transfer", "Multicrop strong → moderate", [("vit-multicrop",400,"gap")], [("vit-multicrop-moderate",400,"gap")], "1 seed"),
    ("Duration", "Original R9 200 → 400 epochs", [BASE], [("resnet9-original-400-seed42",400,"max2")], "1 seed, schedules"),
    ("Duration", "Tuned R9 seed 43, 200 → 400", [("winner-200-seed43",200,"max2")], [("tuned-400-seed43",400,"max2")], "1 seed, schedules"),
    ("Duration", "R18 400 → 1600 epochs", [R18], [("resnet18-tuned-1600",1600,"gap")], "1 seed, schedules"),
    ("Duration", "Multicrop ViT 400 → 1600 epochs", [("vit-multicrop",400,"gap")], [("vit-multicrop-1600",1600,"gap")], "1 seed, schedules"),
]


def identifier(key):
    return f"{key[0]}@{key[1]}/{key[2]}"


def format_pair(controls, treatments, metric):
    paired = [(rows.get(a, {}).get(metric), rows.get(b, {}).get(metric)) for a, b in zip(controls, treatments)]
    if any(None in pair for pair in paired):
        return "—"
    ctrl, arm = zip(*paired)
    delta = [100 * (b - a) for a, b in paired]
    sd = f" ± {stdev(delta):.2f}" if len(delta) > 1 else ""
    return f"{100*mean(ctrl):.2f} → {100*mean(arm):.2f} ({mean(delta):+.2f}{sd} pp)"


def md(path, columns, records, intro=""):
    def cell(value):
        return str(value).replace("|", "&#124;").replace("\n", " ") if value not in (None, "") else "—"
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"]*len(columns)) + " |"]
    lines += ["| " + " | ".join(map(cell, record)) + " |" for record in records]
    (OUT / path).write_text(intro + "\n\n" + "\n".join(lines) + "\n")


compact = []
appendix = []
for category, label, ctrl, arm, scope in PAIRS:
    loo, cv = [format_pair(ctrl, arm, metric) for metric in ("loo", "fivefold")]
    compact.append(dict(Category=category, Comparison=label, LOO=loo, Fivefold=cv, Evidence=scope))
    appendix.append([category, label, ", ".join(map(identifier, ctrl)), ", ".join(map(identifier, arm)), loo, cv, scope])
for name, epoch, ro in sorted(rows):
    if "++" not in name:
        continue
    parts = [aliases.get(x,x) for x in name.split("++")]
    keys = [(p, runs[p]["planned_epochs"], rows[name, epoch, ro].get("component_evidence", {}).get(p, {}).get("readout", "avgmax")) for p in parts]
    vals = []
    for metric in ("loo", "fivefold"):
        if all(rows.get(k, {}).get(metric) is not None for k in keys):
            best = max(keys, key=lambda k: rows[k][metric])
            vals.append(format_pair([best], [(name,epoch,ro)], metric))
        else:
            vals.append("—")
    appendix.append(["Ensemble", name, ", ".join(map(identifier, keys)), identifier((name,epoch,ro)), *vals, "Best component per metric"])

for metric, suffix in [("LOO", ""), ("Fivefold", "_FIVEFOLD")]:
    cols = ["Category", "Comparison", metric, "Evidence"]
    data = [{k: row[k] for k in cols} for row in compact[:9]]
    write(f"SLIDE_TABLE{suffix}.tsv", data, "\t")
    md(f"SLIDE_TABLE{suffix}.md", cols, [row.values() for row in data],
       "Scores in %. Parentheses show treatment minus its named control. ± is sample SD of paired seed differences. "
       "R9 crop and photometric controls use tuned R9/200; degradation uses tuned R18/400 GAP. "
       "On eight fixed corruptions, clean-trained GAP probes go from 49.80% to 73.43% (+23.63 pp).")

md("APPENDIX_TABLE.md", ["Category","Comparison","Control(s)","Treatment(s)","Local LOO","Five-fold","Evidence"],
   appendix, "Accuracy in %. Comparisons use their own controls. ± is paired seed SD. "
   "For degradation, GAP clean→corrupted is 49.80→73.43%; corrupted→corrupted is 69.37→73.72%. "
   "See master CSV for per-condition robustness and external probes. SADL was retrospective; no SADL training was performed.")

def serialized(value):
    return json.dumps(value, separators=(",", ":")) if isinstance(value, (dict,list)) else value

write("ALL_EXPERIMENTS.csv", [{k: serialized(v) for k, v in rows[key].items()} for key in sorted(rows)])
fields = ["run_id","architecture","objective","seed","planned_epochs","checkpoint_epoch","native_readout","evaluation_readout",
          "encoder_parameters","export_bytes","training_seconds","loo","fivefold","fewshot5","retrieval_map","dtd_test",
          "cifar100_test","final_pet_miou","control","config_source","checkpoint_path","metric_sources"]
pct = {"loo","fivefold","fewshot5","retrieval_map","dtd_test","cifar100_test","final_pet_miou"}
md("ALL_EXPERIMENTS.md", fields,
   [[f"{100 * rows[key][f]:.2f}" if f in pct and f in rows[key] else serialized(rows[key].get(f)) for f in fields] for key in sorted(rows)],
   "# LeJEPA experiment catalog\n\nAccuracy, mAP and mIoU columns are in %. — indicates missing metadata or evaluation. "
   "See the companion CSV for serialized resolved configurations, archival mappings, alternate measurements, export metadata and additional metrics. "
   "Epoch 0 marks frozen concatenation or an untrained control. SADL training was not performed.")

tracks = {
    "R9 tuned · 200": ["tuned-200-seed42"],
    "R9 tuned · 400": ["tuned-400-seed43"],
    "R18 · 1600": ["resnet18-tuned-1600"],
    "ViT multicrop · 1600": ["vit-multicrop-1600"],
    "R18 short schedules": ["resnet18-tuned-200-seed42", "resnet18-tuned-400-seed42"],
    "ViT multicrop · 400": ["vit-multicrop"],
    "R9 original seeds": ["original-200-seed42", "baseline-200-seed43", "baseline-200-seed44"],
    "R9 tuned repeats": ["tuned-200-seed42", "winner-200-seed43", "winner-200-seed44"],
}
curve = []
for label, IDs in tracks.items():
    for name, epoch, ro in sorted(rows):
        row = rows[name,epoch,ro]
        if name in IDs and ro == row["native_readout"] and "loo" in row:
            curve.append({"series": label, **{k: serialized(row.get(k)) for k in (
                "run_id","seed","planned_epochs","checkpoint_epoch","evaluation_readout","loo",
                "training_seconds","optimizer_steps","metric_sources")}})
write("data/training.csv", curve)

progression = [("R9 original", BASE), ("R9 tuned", TUNE), ("R9 tuned 400", ("tuned-400-seed43",400,"max2")),
               ("R9 strong jitter", ("jitter-200-seed42",200,"max2")),
               ("R18 GAP 200", ("resnet18-tuned-200-seed42",200,"gap")), ("R18 GAP 400", R18),
               ("R18 final stats 400", ("resnet18-tuned-400-seed42",400,"avgmaxstd")), ("R18 multiscale 400", SELECT),
               ("R18 multiscale 800¹", ("resnet18-tuned-1600",800,"last_two_avgmax"))]
write("data/progression.csv", [dict(label=label, run_id=k[0], checkpoint=k[1], readout=k[2],
                                    loo=rows[k]["loo"], fivefold=rows[k]["fivefold"],
                                    local_onnx_sha256=rows[k].get("evaluated_onnx_sha256"),
                                    exports=serialized(rows[k].get("exports")), source=serialized(rows[k]["metric_sources"]))
                               for label,k in progression])
downstream = [("R9 original",BASE), ("R9 tuned",TUNE), ("R18 200 GAP",("resnet18-tuned-200-seed42",200,"gap")),
              ("R18 400 stats",("resnet18-tuned-400-seed42",400,"avgmaxstd")), ("R18 1600 GAP",("resnet18-tuned-1600",1600,"gap")),
              ("ViT 400 mean",("vit-multicrop",400,"gap"))]
write("data/downstream.csv", [dict(label=label, id=identifier(k), **{f: rows[k].get(f) for f in
      ("loo", "fewshot5", "retrieval_map", "dtd_test", "cifar100_test", "final_pet_miou")}, source=serialized(rows[k]["metric_sources"]))
      for label,k in downstream])
p = N / "sadl/class-energy/matched-comparisons.csv"
write("data/energy.csv", [r | {"source": str(p)} for r in read(p) if r["domain"] == "all"])
print(f"{len(rows)} records across {len({k[0] for k in rows})} run IDs")
