"""Summarize completed historical endpoints while the new byte audit runs.

These readers verify saved plans and protocol metadata. For vector content
hashes and later probes, see the stricter Slurm-side checks in legacy.py.
"""
from hashlib import file_digest
import json
from pathlib import Path

EXPERIMENTS = Path("experiment_outputs")
GREEN = EXPERIMENTS / "green-area/downstream"
EXT = EXPERIMENTS / "next-round/external"
FOLDS = EXPERIMENTS / "validation/stratified-5fold-seed42.json"
DATA_SHA = "a5da94e1e90b6c62ce325706c8e9046bb3bd94231a621754d6eb76952fe367e4"
SOURCE = Path("experiments/lejepa")


def read(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def same_model(plan, row):
    spec = plan["spec"]
    current = row["spec"]
    return (plan["checkpoint_sha256"] == row.get("checkpoint_sha256")
            and all(spec.get(k) == current.get(k) for k in
                    ("name", "backbone", "loader", "spatial_adapter", "layer_info"))
            and spec.get("seed", 42) == current.get("seed", 42))


def settings(row):
    return {"native": "gap", "common": "gap"} if row["readout"] == "gap" else {
        "native": row["readout"], "common": "gap"}


def external(row, archive, task):
    green = row["archive"] == "green"
    parent = EXT / "clevr-light/clevr" if task == "clevr" else EXT / task
    ds_path = parent / "dataset.json"
    ds = read(ds_path)
    split_ids = ("1", "2", "3") if task == "dtd" else ("clevr-light",) if task == "clevr" else ("official",)
    endpoints = ("count", "distance") if task == "clevr" else (task,)
    name = row["spec"]["name"]
    meta_path = parent / "features" / name / "cache.json" if green else archive / task / "features.json"
    if not meta_path.exists():
        return []
    meta = read(meta_path)
    plan = meta["plan"]
    if not same_model(plan, row):
        return []
    if green:
        hashes = {"adapter_sha256": "next_round/frozen_readouts.py",
                  "source_sha256": "next_round/external_run.py",
                  "data_adapter_sha256": "next_round/external_data.py"}
        if (plan["dataset_plan_sha256"] != digest(ds_path)
                or any(plan[k] != digest(SOURCE / f) for k, f in hashes.items())):
            return []
    elif (plan["source_sha256"] != digest(SOURCE / "vit_locale/downstream.py")
          or plan["dataset_sha256"] != digest(ds_path)
          or digest(meta_path.with_name("dataset.json")) != digest(ds_path)):
        return []
    if digest(SOURCE / "next_round/external_probe.py") != "7726dbffce0d2899ea9198b74e50c2fd0e032388d155fc7c97f69c8bf474ec31":
        return []
    rows = []
    dims = {"gap": {"resnet9": 256, "resnet18": 320, "vit-tiny-p8": 192}[row["spec"]["backbone"]],
            "max2": 1024}
    for setting, kind in settings(row).items():
        for ep in endpoints:
            for split in split_ids:
                path = (parent / "results" / f"{name}--{kind}--{ep}--{split}.json" if green
                        else archive / task / f"{kind}-{ep}-{split}.json")
                if not path.exists():
                    continue
                result = read(path)
                if green:
                    p = result["plan"]
                    if (p["probe_sha256"] != digest(SOURCE / "next_round/external_probe.py")
                            or p["dataset_plan_sha256"] != digest(ds_path)
                            or list(p["features"].values()) != [meta["files"][f"{kind}.npy"]]
                            or (p["task"], p["split"]) != (ep, split)):
                        continue
                elif kind not in meta["sha256"] or not path.with_suffix(".npz").is_file():
                    continue
                if not result.get("refit_trainval") or "training-only population std" not in result["standardization"]:
                    continue
                n_classes = {"count": 8, "distance": 6, "dtd": 47, "cifar100": 100}[ep]
                dims_used = result.get("dimensions", dims[kind])
                rows.append(dict(task=ep, split=split, setting=setting, dimension=dims_used,
                                 test=result["test"], fewshot=result.get("fewshot", []), source=str(path),
                                 provenance="reused archive", probe_parameters=(dims_used + 1) * n_classes))
    return rows


def dense(row, archive, phase):
    green = row["archive"] == "green"
    name = row["spec"]["name"]
    if phase == "pet":
        parent = archive.parent.parent if archive.parent.name == "downstream" else archive.parent
        root = EXPERIMENTS / "external-eval/probes" / name if green else parent / "pet" / archive.name
        path = root / "results.json"
        if not path.exists():
            return None
        metadata = read(root / "cache/cache.json")
        plan = metadata["plan"]
        reference = read(EXPERIMENTS / "external-eval/probes/original-200-seed42/cache/cache.json")
        if (not same_model(plan, row)
                or metadata["splits"] != reference["splits"]
                or metadata["names"] != reference["names"]
                or (plan["input_size"], plan["cache_dtype"]) != (96, "float16")
                or plan["source"] != reference["plan"]["source"]
                or plan["code_sha256"] not in {digest(SOURCE / "downstream/segmentation.py"),
                    "396d87cecf4aead3ae17e90f626fe9f7f07110d24a7096491e05b6aaa2ae3b0d"}):
            return None
        result = read(path)
        if any(result[k] != read(root / k / "results.json") for k in ("mid", "final")):
            return None
        return dict(source=str(path), provenance="reused archive", result=result)
    corr = archive / "correspondence.json"
    appearance = archive / ("appearance.json" if green else "local_rgb.json")
    if not corr.exists() or not appearance.exists():
        return None
    if green:
        plan = read(GREEN / "extract-all-plan.json")
        if (plan["data_sha256"] != DATA_SHA
                or not any(same_model(s, row) for s in plan["models"])
                or next((h for f, h in plan["sources"].items() if f.endswith("/correspondence.py")), None)
                != digest(SOURCE / "downstream/correspondence.py")):
            return None
    elif not same_model(read(archive / "encoder.json"), row):
        return None
    result = read(corr)
    if result["input_size"] != 192 or result["thresholds_pixels"] != [4, 8, 16]:
        return None
    colors = read(appearance)
    if any(z["solver_dtype"] != "float64" for z in colors.values()):
        return None
    return dict(appearance=colors, correspondence=result, source=str(corr), appearance_source=str(appearance),
                provenance="reused archive")


def challenge(row, archive):
    configs = settings(row)
    results = []
    if row["archive"] == "green":
        m = read(archive / "cache/cache.json")["plan"]
        if not same_model(m, row) or m["data_sha256"] != DATA_SHA:
            return []
        semantic, color = read(archive / "semantic.json"), read(archive / "appearance.json")
        for mode, kind in configs.items():
            sem = semantic[kind]
            results.append(dict(setting=mode, dimension=sem["dimensions"],
                                probe_parameters=(sem["dimensions"] + 1) * 30,
                                source=str(archive / "semantic.json"), provenance="reused archive",
                                class_disjoint=[], corruptions={},
                                result=dict(semantic=sem, appearance=color[kind], fold_metrics=[])))
        return results
    marker = archive / "global.json"
    if marker.exists():
        plan = read(marker)["plan"]
        if (not same_model(plan, row) or plan["data_sha256"] != DATA_SHA
                or plan["folds_sha256"] != digest(FOLDS)):
            return []
    elif not (archive / "encoder.json").exists() or not same_model(read(archive / "encoder.json"), row):
        return []
    folds = read(FOLDS)["assignments"]
    corruptions = {}
    if (archive / "corruption.json").exists():
        c = read(archive / "corruption.json")
        if (same_model(c, row) and c["data_sha256"] == DATA_SHA and c["folds_sha256"] == digest(FOLDS)
                and c["policy_sha256"] == digest(SOURCE / "degradation_round/evaluate.py")):
            corruptions = c["readouts"]
    for mode, kind in configs.items():
        file = archive / "conditions" / kind / "results.json"
        if not file.exists():
            continue
        condition = read(file.with_name("plan.json"))
        if (condition["row_ids"] != [record["row_id"] for record in folds]
                or condition["labels"] != [record["label"] for record in folds]
                or any(digest(Path(src)) != sha for src, sha in condition["sources"].items())):
            continue
        result = read(file)
        shifts = {name: item["clean_to_corrupted"]
                  for name, item in corruptions.get(kind, {}).get("corruptions", {}).items()}
        results.append(dict(setting=mode, dimension=result["dimensions"],
                            probe_parameters=(result["dimensions"] + 1) * 30, result=result,
                            source=str(file), provenance="reused archive",
                            class_disjoint=[], corruptions=shifts,
                            corruption_source=str(archive / "corruption.json")))
    return results


def archived_challenge(row):
    """Fixed clean probes for the exact December exports and matched controls."""
    name = row["id"]
    if name == "lejepa-final":
        path = EXPERIMENTS / "dec04-tta/distill-high/flip-raw.json"
        if not path.is_file():
            return []
        meta = read(path)
        plan = meta["plan"]
        if (meta["sha256"] != row["onnx_sha256"]
                or [c["sha256"] for c in plan["checkpoints"]] != [row["checkpoint_sha256"]]
                or plan["source_sha256"] != "6abd21da9e0a3da1a29d51dd3af0b98eece80bb16ab3584ab8ae1a0162792dba"):
            return []
        scores_path = EXPERIMENTS / "dec04-tta/scores.json"
        # The scoring source is the archived export commit 8e032f4.
        results = [("native", meta["scores"], path),
                   ("single", read(scores_path)["distill-high"]["original"], scores_path)]
    elif name in ("lejepa-post-deadline", "lejepa-continuation"):
        case = "fin-dl-s0" if name.endswith("deadline") else "control"
        base = EXPERIMENTS / "post-deadline-fin-dl-s0"
        path = base / "evaluation" / case / "plan.json"
        if not path.is_file():
            return []
        plan = read(path)
        script = SOURCE / "degradation_round/post_deadline_teacher.py"
        if (plan["checkpoint_sha256"] != row["checkpoint_sha256"]
                or (script.exists() and plan["source_sha256"] != digest(script))):
            return []
        scores_path = base / "scores.json"
        single = read(scores_path)[case]["single"]
        results = [("single", single, scores_path)]
        if case == "fin-dl-s0":
            results.append(("native", single, scores_path))
    else:
        return []
    if (plan["data_sha256"] != DATA_SHA or plan["folds_sha256"] != digest(FOLDS)
            or plan["readout"] != "last_two_avgmax"):
        return []
    return results

def recover(row, phase):
    source = row.get("archive")
    if not source:
        return None
    archive = GREEN / row["spec"]["name"] if source == "green" else Path(source)
    if not archive.is_dir():
        return None
    if phase in ("pet", "spatial"):
        return dense(row, archive, phase)
    if phase == "challenge":
        return challenge(row, archive)
    return external(row, archive, phase)


def swav_partial_challenge(root, model):
    """Recover the completed clean probe from the interrupted first allocation."""
    subject = root / model["id"]
    folder = subject / "challenge/conditions/native"
    paths = [folder / "plan.json", folder / "results.json", subject / "smoke.json", folder / "predictions.npz"]
    if not all(path.is_file() for path in paths):
        return []
    plan, result, smoke = (read(path) for path in paths[:3])
    folds = read(FOLDS)["assignments"]
    if (smoke["onnx_sha256"] != model["onnx_sha256"]
            or result["dimensions"] != model["native_dim"]
            or plan["row_ids"] != [r["row_id"] for r in folds]
            or plan["labels"] != [r["label"] for r in folds]
            or any(digest(Path(src)) != sha for src, sha in plan["sources"].items())):
        return []
    return [dict(setting="native", dimension=result["dimensions"], result=result,
                 probe_parameters=30 * (result["dimensions"] + 1), provenance="recovered clean stage",
                 source=str(paths[1]), class_disjoint=[], corruptions={})]
