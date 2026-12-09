"""Read established caches after checking row, feature and implementation provenance."""
from pathlib import Path
import json
import hashlib

import numpy as np

from experiments.lejepa.downstream import common, segmentation
from experiments.lejepa.next_round import clevr_light, external_probe, external_run
from experiments.lejepa.sweep import digest
from experiments.lejepa.vit_locale import downstream as suite
from experiments.lejepa.vit_locale.class_disjoint import DATA, FOLDS

GREEN = Path("experiment_outputs/green-area/downstream")


def read(path):
    return json.loads(path.read_text())


def same_encoder(saved, enc):
    spec = saved["spec"]
    keys = ("backbone", "loader", "spatial_adapter", "layer_info", "stage_widths", "stage_depths")
    return (saved["checkpoint_sha256"] == enc.identities.get("checkpoint_sha256")
            and all(spec.get(k) == enc.spec.get(k) for k in keys)
            and (saved["checkpoint_sha256"] is not None
                 or spec.get("seed", 42) == enc.spec.get("seed", 42)))


def preferred_archive(enc):
    archive = enc.row.get("archive")
    if archive == "green":
        return GREEN / enc.spec["name"]
    return Path(archive) if archive else None


def external(enc, task, kind, plan, endpoint, split):
    archive = preferred_archive(enc)
    if not archive:
        return None, None, None
    if enc.row["archive"] == "green":
        src = clevr_light.ROOT / "clevr" if task == "clevr" else external_run.ROOT / task
        folder = src / "features" / enc.spec["name"]
        meta, array = folder / "cache.json", folder / f"{kind}.npy"
        result = src / "results" / f"{enc.spec['name']}--{kind}--{endpoint}--{split}.json"
        if not meta.exists() or not array.exists():
            return None, None, None
        cache = read(meta)
        expected = clevr_light.expected_cache(cache["plan"]["spec"], src)
        current = cache["plan"] == expected
        expected_sha = cache["files"].get(array.name)
        if not current or cache["plan"]["dataset_plan_sha256"] != digest(plan):
            return None, None, None
    else:
        folder = archive / task
        meta, array = folder / "features.json", folder / f"{kind}.npy"
        result = folder / f"{kind}-{endpoint}-{split}.json"
        if not meta.exists() or not array.exists():
            return None, None, None
        cache = read(meta)
        if (cache["plan"]["dataset_sha256"] != digest(plan)
                or cache["plan"]["source_sha256"] != digest(suite.__file__)):
            return None, None, None
        expected_sha = cache["sha256"].get(kind)
    if not same_encoder(cache["plan"], enc) or expected_sha != digest(array):
        return None, None, None
    if not result.exists():
        return array, None, None
    saved = read(result)
    if "plan" in saved:
        p = saved["plan"]
        if (p.get("dataset_plan_sha256") != digest(plan)
                or p.get("probe_sha256") != digest(external_probe.__file__)
                or list(p.get("features", {}).values()) != [expected_sha]
                or p.get("task") != endpoint or p.get("split") != split):
            return array, None, None
    else:
        # The later suite did not store a per-result source hash. Its extraction
        # hash matches suite.external, which imports the unchanged historical
        # ridge protocol. Bind the result to the saved test predictions as well.
        from experiments.lejepa.error_analysis import classification_summary

        ds = read(plan)
        splits = ds.get("split_sets", {}).get(split, ds.get("splits"))
        labels = np.asarray(ds["labels"])
        if task == "clevr":
            labels = labels[:, ("count", "distance").index(endpoint)]
        try:
            with np.load(result.with_suffix(".npz")) as probes:
                recomputed, _ = classification_summary(labels[splits["test"]], probes["predictions"])
            if recomputed != saved["test"]:
                return array, None, None
        except (OSError, KeyError, ValueError):
            return array, None, None
    return array, saved, result


def challenge_features(enc, ids):
    archive = preferred_archive(enc)
    if not archive:
        return {}
    if enc.row["archive"] == "green":
        path = archive / "cache/embeddings.npz"
        meta = read(path.with_name("cache.json"))
        if (not same_encoder(meta["plan"], enc)
                or meta["plan"]["data_sha256"] != digest(DATA)
                or meta["plan"]["adapter_hash"] not in {digest(common.__file__),
                    "89338f72811f25d5a0d8ea690e808fc716eca64120c3e5aaca37befa87d0cf29"}
                or meta["files"][path.name] != digest(path)):
            return {}
    else:
        path = archive / "embeddings.npz"
        if not (archive / "encoder.json").exists() or not path.exists():
            return {}
        if not same_encoder(read(archive / "encoder.json"), enc):
            return {}
    valid = {}
    with np.load(path) as z:
        np.testing.assert_array_equal(z["row_ids"], ids)
        for kind in z.files:
            if kind == "row_ids":
                continue
            if enc.row["archive"] != "green":
                plan_path = archive / "conditions" / kind / "plan.json"
                if not plan_path.exists():
                    continue
                plan = read(plan_path)
                if (plan["feature_sha256"] != hashlib.sha256(z[kind].tobytes()).hexdigest()
                        or plan["row_ids"] != ids.tolist()
                        or any(digest(p) != sha for p, sha in plan["sources"].items())):
                    continue
            valid[kind] = z[kind]
    return valid


def dense(enc, phase):
    archive = preferred_archive(enc)
    if not archive:
        return None
    if phase == "pet":
        folder = (segmentation.OUTPUT / enc.spec["name"] if enc.row["archive"] == "green"
                  else ((archive.parent.parent if archive.parent.name == "downstream" else archive.parent)
                        / "pet" / archive.name))
        meta = folder / "cache/cache.json"
        if not meta.exists():
            return None
        record = read(meta)["plan"]
        if (not same_encoder(record, enc) or (record["code_sha256"], record["adapter_sha256"]) not in {
                    (digest(segmentation.__file__), digest(common.__file__)),
                    # Original green-area jobs. The CNN adapter and Pet protocol
                    # predate the output-root argument and global-only helpers.
                    ("396d87cecf4aead3ae17e90f626fe9f7f07110d24a7096491e05b6aaa2ae3b0d",
                     "89338f72811f25d5a0d8ea690e808fc716eca64120c3e5aaca37befa87d0cf29"),
                }
                or record["layers"] != common.layer_info(enc.spec)):
            return None
        if segmentation.completed_result(record["spec"], folder) is None:
            return None
        return folder / "results.json"
    if enc.row["archive"] == "green":
        plan = read(GREEN / "extract-all-plan.json")
        if plan["data_sha256"] != digest(DATA):
            return None
        match = any(r["spec"]["name"] == enc.spec["name"] and same_encoder(r, enc)
                    for r in plan["models"])
        appearance = archive / "appearance.json"
    else:
        meta = archive / "encoder.json"
        match = meta.exists() and same_encoder(read(meta), enc)
        appearance = archive / "local_rgb.json"
    correspondence = archive / "correspondence.json"
    if match and appearance.exists() and correspondence.exists():
        return appearance, correspondence
    return None
