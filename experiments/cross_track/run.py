"""Execute frozen downstream probes inside one Slurm allocation."""
import argparse
import fcntl
import json
import os
from pathlib import Path
from statistics import mean, stdev
import traceback

import numpy as np
from PIL import Image
import torch

from experiments.lejepa.downstream import common, segmentation
from experiments.lejepa.next_round import external_probe, frozen
from experiments.lejepa.sweep import atomic_json, digest
from experiments.lejepa.vit_locale import downstream as suite
from experiments.lejepa.vit_locale.class_disjoint import DATA, FOLDS, development_index
from training_data import load_training_data

from . import legacy
from .adapters import Encoder

HERE = Path(__file__).parent
TASKS = ("dtd", "clevr", "cifar100", "challenge", "spatial", "pet")


def settings(row):
    if not row.get("spec"):
        return {"native": row["readout"]}
    out = {"native": row["readout"], "common": "gap"}
    if row.get("onnx") and row["tta"] != "none":
        out["single"] = row["readout"]
    return out


def representative_modes(enc, phase):
    modes = settings(enc.row)
    if enc.row["track"] == "SwAV" and enc.spec:
        modes["single"] = enc.row["readout"]
        # Original job already scored the exact ONNX externally and completed
        # native challenge for the initial model.
        if phase != "challenge" or enc.row["role"] == "initial":
            del modes["native"]
    owners = {}
    keys = {}
    for mode, kind in modes.items():
        signature = mode if mode == "native" and enc.row["tta"] != "none" else kind
        owners[mode] = keys.setdefault(signature, mode)
    return modes, owners


def batches(ds, batch_size=32):
    for start in range(0, len(ds), batch_size):
        images = [np.asarray(ds.image(i).resize((96, 96), Image.Resampling.BILINEAR),
                             dtype=np.float32) for i in range(start, min(len(ds), start + batch_size))]
        yield common.normalize(torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2) / 255)


def external(enc, task, root):
    ds = suite.external_dataset(task, root)
    modes, owners = representative_modes(enc, task)
    splits = getattr(ds, "split_sets", {"clevr-light" if task == "clevr" else "official": ds.splits})
    endpoints = ("count", "distance") if task == "clevr" else (task,)
    prior = {}
    for mode in set(owners.values()):
        if mode == "native" and enc.row["tta"] != "none":
            continue
        for ep in endpoints:
            for split in splits:
                prior[mode, ep, split] = legacy.external(enc, task, modes[mode], root / "dataset.json", ep, split)
    arrays = {}
    for mode in set(owners.values()):
        cached = [value[0] for key, value in prior.items() if key[0] == mode and value[0]]
        if cached:
            arrays[mode] = np.load(cached[0], mmap_mode="r")
    missing = sorted(set(owners.values()) - set(arrays))
    if missing:
        values = {mode: [] for mode in missing}
        for x in batches(ds):
            for mode, z in enc.embed(x, missing).items():
                if not np.isfinite(z).all():
                    raise ValueError("Nonfinite frozen embeddings")
                values[mode].append(z)
        for mode, parts in values.items():
            path = root / f"{mode}.npy"
            arrays[mode] = np.concatenate(parts)
            np.save(path, arrays[mode])
    rows = []
    for mode in set(owners.values()):
        x = arrays[mode]
        for index, ep in enumerate(endpoints):
            y = ds.labels[:, index] if task == "clevr" else ds.labels
            for split, roles in splits.items():
                _, result, origin = prior.get((mode, ep, split), (None, None, None))
                path = root / f"{mode}-{ep}-{split}"
                if result is None:
                    result = external_probe.probe(x, y, roles, path.with_suffix(".npz"))
                if task == "cifar100" and "fewshot" not in result:
                    path.mkdir(exist_ok=True)
                    result = dict(result, fewshot=external_probe.fewshot(x, y, roles, path))
                if not origin or task == "cifar100":
                    atomic_json(path.with_suffix(".json"), result)
                for setting, owner in owners.items():
                    if owner == mode:
                        rows.append(dict(task=ep, split=split, setting=setting, dimension=x.shape[1],
                                         source=str(origin or path.with_suffix(".json")),
                                         probe_parameters=(x.shape[1] + 1) * len(np.unique(y[roles["train"]])),
                                         provenance="reused" if origin else
                                         ("reprobed cached features" if mode not in missing else "measured"),
                                         test=result["test"], fewshot=result.get("fewshot", [])))
    return rows


def challenge(enc, root):
    from experiments.lejepa.cross_validate import evaluate_folds
    from experiments.lejepa.degradation_round.candidates import fit_probes, score
    from experiments.lejepa.degradation_round.evaluate import CORRUPTIONS, image_batches

    ids, labels, folds = development_index()
    ds = load_training_data(str(DATA))
    modes, owners = representative_modes(enc, "challenge")
    history = legacy.challenge_features(enc, ids) if enc.spec else {}
    features = {}
    rgb = common.normalize(common.rgb_images(ds, ids))
    for mode in set(owners.values()):
        if modes[mode] in history and (mode != "native" or enc.row["tta"] == "none"):
            features[mode] = history[modes[mode]]
        else:
            features[mode] = np.concatenate([enc.embed(x, (mode,))[mode] for x in rgb.split(32)])
    rows = []
    for mode, z in features.items():
        result = frozen.evaluate_one(mode, z, labels, ids, folds, ds, root)
        probes = fit_probes(z, labels, folds)
        corruptions = {}
        for kind, levels in CORRUPTIONS.items():
            for index, level in enumerate(levels, 1):
                changed = np.concatenate([enc.embed(x, (mode,))[mode]
                                          for x in image_batches(ds, ids, kind, level)])
                corruptions[f"{kind}_{index}"] = score(probes, changed, labels, folds)
        classes = np.unique(labels)
        partition_scores = []
        for seed in range(42, 54):
            halves = np.array_split(np.random.default_rng(seed).permutation(classes), 2)
            acc = []
            for half in halves:
                use = np.isin(labels, half)
                metrics, *_ = evaluate_folds(z[use], labels[use], folds[use])
                acc.append(metrics["accuracy"])
            partition_scores.append(mean(acc))
        for setting, owner in owners.items():
            if owner == mode:
                rows.append(dict(setting=setting, dimension=z.shape[1], result=result,
                                 probe_parameters=(z.shape[1] + 1) * len(classes),
                                 corruptions=corruptions, class_disjoint=partition_scores,
                                 source=str(root / "conditions" / mode / "results.json")))
    return rows


def dense(enc, phase, root):
    saved = legacy.dense(enc, phase)
    if phase == "pet":
        result = legacy.read(saved) if saved else segmentation.run(enc.spec, output_root=root)
        return dict(source=str(saved or root / enc.spec["name"] / "results.json"),
                    provenance="reused" if saved else "measured", result=result)
    if saved:
        appearance, correspondence = saved
    else:
        suite.challenge(enc.model, enc.spec, root, kinds=(), evaluate_global=False)
        appearance, correspondence = root / "local_rgb.json", root / "correspondence.json"
    return dict(appearance=legacy.read(appearance), correspondence=legacy.read(correspondence),
                source=str(correspondence), appearance_source=str(appearance),
                provenance="reused" if saved else "measured")


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=HERE / "models.json")
    parser.add_argument("--swav-root", type=Path, default=Path.cwd())
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--group", choices=("all", "onnx", "torch"), default="all")
    parser.add_argument("--smoke", action="store_true", help="Three real sample images on CPU")
    args = parser.parse_args()
    if not args.smoke and not os.environ.get("SLURM_JOB_ID"):
        parser.error("Use Slurm for evaluation")
    os.environ["SWAV_ROOT"] = str(args.swav_root.resolve())
    args.output.mkdir(parents=True, exist_ok=True)
    rows = legacy.read(args.registry)
    models = {}
    failed = False
    device = "cpu" if args.smoke else "cuda"
    if device == "cuda":
        # Match precision of the original RTX 2080 Ti evaluation allocation.
        # Ampere's default TF32 convolutions fail strict ONNX FP32 parity.
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
    images = common.normalize(common.rgb_images(load_training_data("data/sample.parquet"), [0, 1, 2]))
    for row in rows:
        name = row["id"]
        if row.get("needs") or (args.only and name not in args.only):
            continue
        if (args.group == "onnx" and row.get("spec")) or (args.group == "torch" and not row.get("spec")):
            continue
        root = args.output / name
        root.mkdir(exist_ok=True)
        try:
            enc = Encoder(row, device)
            check = enc.smoke(images)
            atomic_json(root / ("cpu-smoke.json" if args.smoke else "smoke.json"), check)
            print(name, check, flush=True)
            models[name] = enc
        except Exception:
            traceback.print_exc()
            failed = True
    if args.smoke:
        return int(failed)
    sources = [HERE / path for path in ("run.py", "adapters.py", "legacy.py", "swav.py", "dino.py")]
    sources += sorted(Path("experiments/lejepa/downstream").glob("*.py"))
    sources += [Path(module.__file__) for module in (suite, external_probe, frozen)]
    sources += [Path("evaluate.py"), DATA, FOLDS]
    plan_base = {str(path): digest(path) for path in sources}
    for phase in args.tasks:
        for name, enc in models.items():
            if phase in ("spatial", "pet") and not enc.spec:
                continue
            root = args.output / name / phase
            root.mkdir(exist_ok=True)
            marker = root / "complete.json"
            with (root / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                plan = dict(sources=plan_base, artifacts=enc.identities, row=enc.row, task=phase)
                try:
                    if marker.exists():
                        if legacy.read(marker)["plan"] != plan:
                            raise ValueError(f"Use a fresh output for changed provenance: {root}")
                        continue
                    print(f"{name}: {phase}", flush=True)
                    if phase in ("dtd", "clevr", "cifar100"):
                        result = external(enc, phase, root)
                    elif phase == "challenge":
                        result = challenge(enc, root)
                    else:
                        result = dense(enc, phase, root)
                    atomic_json(marker, dict(plan=plan, result=result, job=os.environ["SLURM_JOB_ID"]))
                except Exception as error:
                    traceback.print_exc()
                    failed = True
                    atomic_json(root / "failure.json", dict(error=str(error), job=os.environ["SLURM_JOB_ID"]))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
