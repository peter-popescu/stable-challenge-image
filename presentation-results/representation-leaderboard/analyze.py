"""Collect cached measurements and compute descriptive rank agreement."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from scipy.stats import kendalltau, pearsonr, spearmanr

OUT = Path(__file__).resolve().parent
PRESENTATION = OUT.parent
ROOT = PRESENTATION.parent
E = Path("experiment_outputs")
R = E / "next-round"
N = Path("/nbu/people/ppopescu/stable-challenge-image-next-round")
MANIFEST = R / "provenance/final-checkpoints.json"
PERFORMANCE = R / "performance_matrix.csv"
SPATIAL = R / "spatial_matrix.json"
DENSE = R / "dense_matrix.json"
EXTERNAL = R / "external/final_external_matrix.csv"
DISJOINT = N / "vit-locale/class_disjoint.json"
ENERGY = N / "sadl/class-energy/class-energy.csv"
SADL = N / "sadl/metrics.csv"
DEGRADATION = N / "resnet18-degradation-400/evaluation/comparison.json"
ENDPOINT_SOURCES = {
    N / "cnn-round/downstream/comparison.json",
    N / "vit-transfer/comparison.json",
    N / "vit-transfer/vit-multicrop-1600/development-endpoints.json",
    N / "vit-locale/matrix.json",
    DEGRADATION,
}
ALIASES = {
    "tuned-200-seed43": "winner-200-seed43",
    "tuned-200-seed44": "winner-200-seed44",
    "resnet18-tuned-400": "resnet18-tuned-400-seed42",
}
LABELS = {
    "original-200-seed42": "Original R9",
    "tuned-200-seed42": "Tuned R9",
    "tuned-400-seed43": "R9/400",
    "jitter-200-seed42": "Jitter R9",
    "resnet18-tuned-400-seed42": "R18/400",
    "resnet18-tuned-1600": "R18/800",
}
GEOMETRIC = ("translation", "rotation", "flip", "crop_resize")
TRANSFORMS = (*GEOMETRIC, "photometric", "translation_photo")
PROTOCOLS = {
    "local": "Fixed 750-image challenge split and official linear ridge protocol",
    "semantic": "750 challenge images, fixed episodes, normalized cosine and KMeans",
    "disjoint": "Mean of 24 independently probed 15-class sides over 12 fixed partitions",
    "dtd": "Official DTD splits 1–3, mean test accuracy after train+val refit",
    "cifar": "Official CIFAR-100 10k test, final refit on 50k train",
    "clevr": "CLEVR-light, 1000 train / 500 val / 2000 test, 1500 refit",
    "dense": "Oxford-IIIT Pet frozen linear trimap probe, official test",
    "spatial": "CNN PCK@8px on 32 images at 192px with fixed transforms and RF filtering",
    "corruption": "Fixed challenge folds, mean over 8 resize/blur/noise/JPEG conditions",
    "rank": "Centered singular-value entropy effective rank on 750 challenge embeddings",
    "sadl": "Common input, encoder eval, three fixed 256-image batches, native readout",
    "energy": "750 challenge embeddings, no feature standardization, all classes",
    "aggregate": "Six equally weighted families, min-max over complete matched cohort",
}
METRICS = {}


def register(protocol, scope, metrics):
    for name, label in metrics.items():
        METRICS[name] = dict(metric=name, label=label, scope=scope,
                             protocol=PROTOCOLS[protocol])


register("local", "pooled readout", {
    "loo": "Local LOO", "fivefold": "Local five-fold", "macro": "Local macro accuracy",
})
register("disjoint", "pooled readout", {
    "disjoint_accuracy": "Class-disjoint accuracy", "disjoint_macro": "Class-disjoint macro",
})
register("semantic", "pooled readout", {
    "fewshot5": "5-shot accuracy", "knn5": "5-NN accuracy", "retrieval_map": "Retrieval mAP",
    "ari": "Clustering ARI", "nmi": "Clustering NMI",
    "knn1": "1-NN accuracy", "knn10": "10-NN accuracy", "retrieval_macro_map": "Class-macro retrieval mAP",
    **{f"fewshot{shots}": f"{shots}-shot accuracy" for shots in (1, 10, 15)},
    **{f"fewshot{shots}_macro": f"{shots}-shot macro accuracy" for shots in (1, 5, 10, 15)},
})
register("dtd", "pooled readout", {"dtd": "DTD accuracy"})
register("cifar", "pooled readout", {"cifar100": "CIFAR-100 accuracy"})
register("clevr", "pooled readout", {"count": "CLEVR counting", "distance": "CLEVR distance"})
register("dense", "encoder spatial map", {"final_pet": "Final Pet mIoU", "mid_pet": "Mid Pet mIoU"})
for layer in ("mid", "final"):
    register("spatial", "encoder spatial map", {
        f"{layer}_{transform}_pck": f"{layer.title()} {transform.replace('_', ' ')} PCK"
        for transform in (*TRANSFORMS, "geometric")
    })
register("corruption", "pooled readout", {
    "clean_to_corrupted": "Clean → corrupted accuracy",
    "corrupted_to_corrupted": "Corrupted → corrupted accuracy",
    "clean_to_corrupted_drop": "Clean-to-corrupted accuracy drop",
})
register("rank", "pooled readout", {"singular_rank": "Pooled singular-value effective rank"})
register("sadl", "native encoder readout diagnostic", {
    "covariance_rank": "SADL covariance effective rank",
    "normalized_rank": "SADL normalized covariance rank",
    "excitation": "SADL excitation",
    "sadl_centered_fraction": "SADL centered energy fraction",
})
register("energy", "pooled readout", {
    "centered_energy": "Centered energy", "between_energy": "Between-class energy",
    "within_energy": "Within-class energy", "between_to_within": "Between/within energy",
})
register("aggregate", "mixed", {"aggregate": "Balanced downstream score",
                                 "aggregate_both_layers": "Balanced score, both layers"})

FAMILIES = {
    "Limited-label classification": ("disjoint_accuracy", "fewshot5"),
    "Semantic organization": ("knn5", "retrieval_map", "ari", "nmi"),
    "External classification": ("dtd", "cifar100"),
    "Dense segmentation": ("final_pet",),
    "Correspondence": ("final_geometric_pck", "final_photometric_pck", "final_translation_photo_pck"),
    "Synthetic reasoning": ("count", "distance"),
}


def read_csv(path):
    with (ROOT / path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def read_json(path):
    return json.loads((ROOT / path).read_text())


def write_csv(name, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    target = OUT / "data" / f"{name}.csv"
    with target.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields)
        writer.writeheader()
        writer.writerows(rows)


def canonical(name):
    return ALIASES.get(name, name)


def key(row):
    return row["run_id"], int(row["checkpoint_epoch"]), row["evaluation_readout"]


def terminal_epoch(row):
    planned = row["planned_epochs"]
    return int(planned) if planned.isdigit() else 0 if row["objective"] == "untrained" else None


def verify_checkpoints(submissions, manifest, catalog):
    """Compare local files only, with no model inference or feature computation."""
    import torch

    torch.set_num_threads(1)
    rows = []
    for s in submissions:
        name, epoch, pooling = s["key"]
        saved = s["local_candidate_checkpoint_sha256"]
        candidate = Path(s["local_candidate_checkpoint_path"])
        entry = manifest.get(name)
        reference = Path(entry["checkpoint"]) if entry else candidate
        expected = entry["checkpoint_sha256"] if entry else catalog[s["key"]]["checkpoint_sha256"]
        if not (ROOT / candidate).is_file():
            archive = json.loads(catalog[(name, epoch, pooling)]["checkpoint_archive_metadata"])
            assert archive["original_sha256"] == saved and archive["encoder_exactly_verified"]
            candidate = Path(archive["archive_path"])
            saved = archive["archive_sha256"]
        for path, digest in ((candidate, saved), (reference, expected)):
            with (ROOT / path).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == digest, path
        comparison = "identical file SHA-256"
        if saved != expected:
            a, b = [torch.load(ROOT / path, map_location="cpu", mmap=True, weights_only=True)
                    for path in (candidate, reference)]
            assert (a["epoch"], a["global_step"]) == (b["epoch"], b["global_step"])
            a, b = a["state_dict"], b["state_dict"]
            assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
            comparison = "identical state_dict tensors, epoch and global step"
        rows.append(dict(run_id=name, checkpoint_epoch=epoch, candidate_path=candidate,
                         candidate_file_sha256=saved, frozen_reference_path=reference,
                         frozen_reference_sha256=expected, comparison=comparison))
    write_csv("checkpoint_crosswalk", rows)


def collect(catalog, manifest):
    observations = defaultdict(dict)
    endpoint = {name: row["checkpoint_epoch"] for name, row in manifest.items()}
    endpoint.update({"random-resnet9": 0, "random-resnet18": 0, "random-vit-tiny-p8": 0})
    for row in catalog.values():
        if terminal_epoch(row) is not None:
            endpoint.setdefault(row["run_id"], terminal_epoch(row))

    def add(k, metric, value, source, measured_readout=None):
        if k in catalog and value not in (None, ""):
            observations[k][metric] = dict(value=float(value), source=str(source),
                                           measured_readout=measured_readout or k[2])

    for k, row in catalog.items():
        sources = [Path(p) for p in json.loads(row["metric_sources"])]
        conflicts = {item[0] for item in json.loads(row["alternate_metric_records"] or "[]")}
        for metric in ("fivefold", "loo", "macro"):
            if metric not in conflicts:
                add(k, metric, row[metric], "presentation-results/ALL_EXPERIMENTS.csv")
        shared = next((p for p in sources if p in ENDPOINT_SOURCES), None)
        pooling_source = shared or next((p for p in sources if p.name == "matrix.csv"
                                          and p.is_relative_to(R)), None)
        if pooling_source:
            for metric in ("fewshot5", "knn5", "retrieval_map", "ari", "nmi"):
                if metric not in conflicts:
                    add(k, metric, row[metric], pooling_source)

        external = json.loads(row["external_results"] or "{}")
        ro = k[2]
        if external and shared:
            splits = [external.get(f"{ro}-dtd-{i}") for i in (1, 2, 3)]
            if all(splits):
                add(k, "dtd", mean(x["accuracy"] for x in splits), shared)
            for metric, suffix in (("cifar100", "cifar100-official"),
                                   ("count", "count-clevr-light"), ("distance", "distance-clevr-light")):
                add(k, metric, external.get(f"{ro}-{suffix}", {}).get("accuracy"), shared)

    for row in read_csv(PERFORMANCE):
        name = canonical(row["model"])
        if name in endpoint:
            k = name, endpoint[name], row["readout"]
            for metric in ("fivefold", "loo", "macro", "fewshot5", "knn5", "retrieval_map", "ari", "nmi"):
                add(k, metric, row[metric], PERFORMANCE)

    for pattern in ("frozen/conditions/*/results.json", "frozen-new/*/conditions/*/results.json"):
        for source in sorted((ROOT / R).glob(pattern)):
            name, _, ro = source.parent.name.partition("__")
            name = canonical(name)
            if name not in endpoint:
                continue
            k = name, endpoint[name], ro
            if k not in catalog:
                continue
            semantic = read_json(source)["semantic"]
            if "fewshot5" in observations[k]:
                assert abs(semantic["fewshot"]["5"]["accuracy"]["mean"] -
                           observations[k]["fewshot5"]["value"]) < 1e-8, k
            source = source.relative_to(ROOT)
            for shots, result in semantic["fewshot"].items():
                if shots != "5":
                    add(k, f"fewshot{shots}", result["accuracy"]["mean"], source)
                add(k, f"fewshot{shots}_macro", result["macro_accuracy"]["mean"], source)
            for neighbors in ("1", "10"):
                add(k, f"knn{neighbors}", semantic["knn"][neighbors], source)
            add(k, "retrieval_macro_map", semantic["retrieval_macro_map"], source)

    protocols = {
        "dtd": "DTD official splits1/2/3; train1880,val1880,test1880; finalrefit3760",
        "cifar100": "CIFAR100 official50ktrain/10ktest; validation50perclass seed42; finalrefit50000",
        "count": "clevr-light-1000train-500val-2000test; finalrefit1500; NOT officialVTAB1k",
        "distance": "clevr-light-1000train-500val-2000test; finalrefit1500; NOT officialVTAB1k",
    }
    for row in read_csv(EXTERNAL):
        name, task = canonical(row["model"]), row["task"]
        if name in endpoint and row["fewshot"] == "False" and row["protocol"] == protocols.get(task):
            add((name, endpoint[name], row["readout"]), task, row["test_accuracy"], EXTERNAL)

    disjoint = read_json(DISJOINT)
    assert len(disjoint["partitions"]) == 12
    class_scores = defaultdict(list)
    for partition in disjoint["partitions"]:
        for side in partition["scores"]:
            for representation, scores in side.items():
                class_scores[representation].append(scores)
    for representation, scores in class_scores.items():
        name, _, ro = representation.partition("__")
        name = canonical(name)
        if name in endpoint and len(scores) == 24:
            for field in ("accuracy", "macro_accuracy"):
                metric = "disjoint_accuracy" if field == "accuracy" else "disjoint_macro"
                add((name, endpoint[name], ro), metric, mean(row[field] for row in scores), DISJOINT)

    spatial = defaultdict(dict)
    pet = defaultdict(dict)
    for row in read_json(SPATIAL):
        if row["descriptor"] == "cnn":
            name = canonical(row["model"])
            spatial[name, endpoint[name]][row["layer"], row["transform"]] = (row, SPATIAL)
    for row in read_json(DENSE):
        name = canonical(row["model"])
        pet[name, endpoint[name]][row["layer"]] = (row["pet"]["miou"], DENSE)

    for k, row in catalog.items():
        name, epoch, _ = k
        if row["architecture"] not in {"resnet9", "resnet18"}:
            continue
        sources = json.loads(row["metric_sources"])
        source = next((p for p in sources if Path(p) in ENDPOINT_SOURCES), None)
        if source:
            for item in json.loads(row["correspondence_results"] or "[]"):
                if item["descriptor"] == "cnn" and item["images"] == 32:
                    spatial[name, epoch].setdefault((item["layer"], item["transform"]), (item, source))
            for layer, item in json.loads(row["pet_results"] or "{}").items():
                pet[name, epoch].setdefault(layer, (item["miou"], source))

    for k in catalog:
        for layer, (value, source) in pet[k[:2]].items():
            add(k, f"{layer}_pet", value, source, layer)
        for layer in ("mid", "final"):
            for transform in TRANSFORMS:
                item = spatial[k[:2]].get((layer, transform))
                if item:
                    row, source = item
                    add(k, f"{layer}_{transform}_pck", row["pck8"], source, layer)
            geometry = [observations[k].get(f"{layer}_{transform}_pck") for transform in GEOMETRIC]
            if all(geometry):
                add(k, f"{layer}_geometric_pck", mean(item["value"] for item in geometry),
                    " | ".join(dict.fromkeys(item["source"] for item in geometry)), layer)

    for role, result in read_json(DEGRADATION).items():
        name = {"tuned-control": "resnet18-tuned-400-seed42",
                "degradation": "resnet18-degradation-400"}[role]
        for ro, data in result["corruption"].items():
            k = name, 400, ro
            scores = data["corruption_mean_accuracy"]
            for metric, value in scores.items():
                add(k, metric, value, DEGRADATION)
            add(k, "clean_to_corrupted_drop",
                data["clean_to_clean"]["accuracy"] - scores["clean_to_corrupted"], DEGRADATION)

    for row in read_csv(ENERGY):
        name = canonical(row["name"])
        epoch = int(row["epoch"]) if row["epoch"].isdigit() else endpoint.get(name)
        if row["domain"] != "all" or row["samples"] != "750" or epoch is None:
            continue
        for metric in ("centered_energy", "between_energy", "within_energy", "between_to_within"):
            add((name, epoch, row["readout"]), metric, row[metric], ENERGY)

    for folder in (E / "backbone-pooling/frozen-readouts", E / "green-area/resnet18-pooling"):
        for path in sorted((ROOT / folder).glob("*/results.json")):
            name = canonical(path.parent.name)
            if name in endpoint:
                doc = read_json(path)
                for ro, scores in doc["readouts"].items():
                    add((name, endpoint[name], ro), "singular_rank",
                        scores.get("diagnostics", {}).get("effective_rank"), path.relative_to(ROOT))

    checkpoint_keys = defaultdict(list)
    for k in catalog:
        checkpoint_keys[k[:2]].append(k)
    fields = {"encoder_effective_rank": "covariance_rank",
              "encoder_normalized_rank": "normalized_rank", "excitation": "excitation",
              "encoder_centered_fraction": "sadl_centered_fraction"}
    for row in read_csv(SADL):
        if (row["protocol"], row["mode"], row["batches"], row["views"], row["encoder_samples"],
                row["rolling"]) != ("common", "encoder_eval", "3", "1", "256", "False"):
            continue
        name = canonical(row["name"])
        for k in checkpoint_keys[name, int(row["epoch"])]:
            context = catalog[k]
            native = (name, k[1], row["readout"])
            known = {context["checkpoint_sha256"], catalog.get(native, {}).get("checkpoint_sha256")}
            entry = manifest.get(name)
            if entry and entry["checkpoint_epoch"] == k[1]:
                known.add(entry["checkpoint_sha256"])
            if row["checkpoint_sha256"] and row["checkpoint_sha256"] not in known:
                continue
            for field, metric in fields.items():
                add(k, metric, row[field], SADL, row["readout"])
    return observations


def coefficients(x, y):
    if len(x) < 2:
        return dict(spearman=None, kendall_tau_b=None, pearson=None, status="insufficient pairs")
    if len(set(x)) == 1 or len(set(y)) == 1:
        return dict(spearman=None, kendall_tau_b=None, pearson=None, status="constant input")
    return dict(spearman=float(spearmanr(x, y).statistic),
                kendall_tau_b=float(kendalltau(x, y).statistic),
                pearson=float(pearsonr(x, y).statistic),
                status="two pairs (rank coefficients degenerate)" if len(x) == 2 else "descriptive")


def leaderboard_stats(submissions, values, metrics, panel):
    rows = []
    sample = [(s, values.get(s["key"], {})) for s in submissions]
    for metric in metrics:
        observed = [(s, v[metric]["value"]) for s, v in sample if metric in v]
        missing = [s["run_id"] for s, v in sample if metric not in v]
        rows.append(dict(
            panel=panel, metric=metric, eligible=len(sample), n=len(observed),
            matched=" | ".join(s["run_id"] for s, _ in observed),
            missing=" | ".join(missing),
            **coefficients([v for _, v in observed], [float(s["score_pct"]) for s, _ in observed]),
        ))
    return rows


def aggregate(submissions, values, families, metric_name):
    selected = {metric for metrics in families.values() for metric in metrics}
    complete = [s["key"] for s in submissions if selected <= values[s["key"]].keys()]
    if not complete:
        raise ValueError("No matched submission has all aggregate inputs")
    bounds = {metric: (min(values[k][metric]["value"] for k in complete),
                       max(values[k][metric]["value"] for k in complete)) for metric in selected}
    metrics, profiles = [], []
    for s in submissions:
        k = s["key"]
        family_values = []
        for family, names in families.items():
            scaled = []
            for metric in names:
                record = values[k].get(metric)
                low, high = bounds[metric]
                raw = record["value"] if record else None
                norm = None if raw is None else (raw - low) / (high - low) if high > low else 0.5
                scaled.append(norm)
                metrics.append(dict(aggregate=metric_name, run_id=k[0], family=family, metric=metric,
                                    raw=raw, minimum=low, maximum=high, normalized=norm,
                                    weight=1 / len(families) / len(names)))
            score = mean(scaled) if all(v is not None for v in scaled) else None
            family_values.append(score)
            profiles.append(dict(aggregate=metric_name, run_id=k[0], label=LABELS[k[0]], family=family,
                                 score=score, weight=1 / len(families)))
        if k in complete:
            values[k][metric_name] = dict(value=mean(family_values), source="data/aggregate_metrics.csv",
                                          measured_readout="mixed")
    return complete, metrics, profiles


def catalog_statistics(catalog, values):
    # One terminal observation per trained run in each panel. The fixed-readout panel
    # uses max2 for every ResNet-9 and avoids cross-architecture/readout effects.
    groups = defaultdict(list)
    for k, row in catalog.items():
        name, epoch, ro = k
        if epoch != terminal_epoch(row) or not epoch or row["architecture"] == "encoder pair":
            continue
        if ro == row["native_readout"]:
            groups["trained_native"].append(k)
        if row["architecture"] == "resnet9" and ro == "max2":
            groups["resnet9_max2"].append(k)
        if row["architecture"] == "resnet18" and ro == "avgmaxstd":
            groups["resnet18_avgmaxstd"].append(k)
    table, cohorts, inputs = [], [], []
    for panel, keys in groups.items():
        for k in keys:
            cohorts.append(dict(panel=panel, run_id=k[0], checkpoint_epoch=k[1], readout=k[2],
                                architecture=catalog[k]["architecture"]))
            for metric, record in values[k].items():
                if METRICS[metric]["scope"] != "mixed":
                    inputs.append(cohorts[-1] | dict(metric=metric) | record)
        metrics = [m for m, d in METRICS.items() if d["scope"] != "mixed" and any(m in values[k] for k in keys)]
        for a, b in product(metrics, repeat=2):
            paired = [k for k in keys if a in values[k] and b in values[k]]
            table.append(dict(panel=panel, metric_x=a, metric_y=b, n=len(paired),
                              **coefficients([values[k][a]["value"] for k in paired],
                                             [values[k][b]["value"] for k in paired])))
    write_csv("catalog_correlations", table)
    write_csv("catalog_cohorts", cohorts)
    write_csv("catalog_inputs", inputs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-checkpoints", action="store_true", help=verify_checkpoints.__doc__)
    args = parser.parse_args()
    (OUT / "data").mkdir(exist_ok=True)
    catalog = {key(row): row for row in read_csv(PRESENTATION / "ALL_EXPERIMENTS.csv")}
    manifest = {row["name"]: row for row in read_json(MANIFEST)["checkpoints"]}
    submissions = []
    for row in read_csv(PRESENTATION / "leaderboard.csv"):
        name = row["run_id"]
        pooling = row["local_candidate_readout"]
        k = name, int(row["checkpoint"]), pooling
        assert k in catalog and row["readout"] in ("", pooling)
        assert row["local_candidate_checkpoint_sha256"] == catalog[k]["checkpoint_sha256"]
        assert row["reported_submission_identifier"] and not row["onnx_sha256"]
        submissions.append(row | dict(key=k, label=LABELS[name], architecture=catalog[k]["architecture"],
                                      seed=catalog[k]["seed"], association="provisional"))
    assert len(submissions) == 6 and len({s["key"] for s in submissions}) == 6
    if args.verify_checkpoints:
        verify_checkpoints(submissions, manifest, catalog)
    values = collect(catalog, manifest)
    for s in submissions:
        for metric, col in (("loo", "local_candidate_loo_pct"), ("fivefold", "local_candidate_fivefold_pct")):
            assert abs(values[s["key"]][metric]["value"] * 100 - float(s[col])) <= 0.0051
    both_layers = {
        family: tuple(member for m in members
                      for member in ((m, m.replace("final_", "mid_")) if m.startswith("final_") else (m,)))
        for family, members in FAMILIES.items()
    }
    complete, metrics, profiles = aggregate(submissions, values, FAMILIES, "aggregate")
    layered_keys, layered_metrics, layered_profiles = aggregate(
        submissions, values, both_layers, "aggregate_both_layers")
    write_csv("aggregate_metrics", metrics + layered_metrics)
    write_csv("aggregate_profiles", profiles + layered_profiles)
    r9 = [s for s in submissions if s["architecture"] == "resnet9"]
    panels = {
        "all": submissions,
        "exclude_r18_epoch800": [s for s in submissions if s["run_id"] != "resnet18-tuned-1600"],
        "resnet9_only": r9,
    }
    rows = [row for panel, cohort in panels.items()
            for row in leaderboard_stats(cohort, values, METRICS, panel)]
    write_csv("leaderboard_correlations", rows)
    sensitivity = []
    for omitted in submissions:
        for cohort_name, cohort in (("all", submissions), ("resnet9_only", r9)):
            if omitted not in cohort:
                continue
            for row in leaderboard_stats([s for s in cohort if s != omitted], values, METRICS, cohort_name):
                sensitivity.append(row | {"omitted": omitted["run_id"]})
    write_csv("leave_one_out", sensitivity)
    common = [s for s in submissions if s["key"] in complete and s["key"] in layered_keys]
    write_csv("aggregate_comparison", leaderboard_stats(
        common, values, ("aggregate", "aggregate_both_layers", "loo", "fivefold"), "same_complete_submissions"))
    write_csv("metric_definitions", list(METRICS.values()))
    write_csv("submission_matches", [{k: v for k, v in s.items() if k != "key"} for s in submissions])
    matched = []
    for s in submissions:
        for metric, definition in METRICS.items():
            record = values[s["key"]].get(metric)
            matched.append(dict(run_id=s["run_id"], label=s["label"], checkpoint_epoch=s["checkpoint"],
                                association=s["association"], analysis_readout=s["local_candidate_readout"],
                                architecture=s["architecture"], leaderboard_pct=s["score_pct"],
                                metric=metric, metric_label=definition["label"], scope=definition["scope"],
                                protocol=definition["protocol"], available=record is not None) | (record or {}))
    write_csv("matched_metrics", matched)
    catalog_statistics(catalog, values)


if __name__ == "__main__":
    main()
