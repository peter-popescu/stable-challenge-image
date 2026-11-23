"""Measure model selection across complementary development class sets."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..cross_validate import evaluate_folds, fixed_plan
from ..sweep import atomic_json, digest

DATA = Path('data/train.parquet')
FOLDS = Path('experiment_outputs/validation/stratified-5fold-seed42.json')
PAIRS = [('original-200-seed42', 'tuned-400-seed43'),
         ('jitter-200-seed42', 'tuned-400-seed43'),
         ('jitter-200-seed42', 'statpool-200-seed42'),
         ('tuned-200-seed43', 'tuned-200-seed44')]


def development_index():
    records = json.loads(FOLDS.read_text())['assignments']
    ids = np.asarray([r['row_id'] for r in records])
    labels = np.asarray([r['label'] for r in records])
    return ids, labels, fixed_plan(FOLDS, ids, labels, digest(DATA))


def historical():
    base = Path('experiment_outputs/next-round')
    manifest = json.loads((base / 'provenance/final-checkpoints.json').read_text())
    data_hash = digest(DATA)
    declared = {record['name']: record['checkpoint_sha256'] for record in manifest['checkpoints']}
    for path in sorted([*(base / 'frozen').glob('*/embeddings.npz'),
                        *(base / 'frozen-new').glob('*/*/embeddings.npz')]):
        meta = json.loads(path.with_name('cache.json').read_text())
        if path.parent.name in declared:
            assert meta['plan']['checkpoint_sha256'] == declared[path.parent.name]
        assert meta['plan']['data_sha256'] == data_hash
        assert meta['sha256'] == digest(path)
        yield path


def within_architecture(partitions):
    """Describe rank agreement among trained single-encoder readouts."""
    families = {'ResNet-9': ('resnet9-', 'original-', 'tuned-', 'jitter-', 'statpool-'),
                'ResNet-18': ('resnet18-',),
                'ViT-Tiny/8': ('vit-tiny-p8-',)}
    if not partitions:
        return {}
    names = sorted(partitions[0]['scores'][0])
    result = {}
    for family, prefixes in families.items():
        members = [n for n in names if '++' not in n and n.startswith(prefixes)]
        if len(members) < 2:
            continue
        rows = []
        for partition in partitions:
            row = {'seed': partition['seed']}
            for metric in ('accuracy', 'macro_accuracy'):
                a, b = ([side[n][metric] for n in members] for side in partition['scores'])
                rho = spearmanr(a, b).statistic if len(set(a)) > 1 and len(set(b)) > 1 else np.nan
                row[metric] = float(rho) if np.isfinite(rho) else None
            rows.append(row)
        summary = {}
        for metric in ('accuracy', 'macro_accuracy'):
            values = [row[metric] for row in rows if row[metric] is not None]
            if values:
                summary[metric] = dict(mean=float(np.mean(values)),
                                       sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
                                       minimum=min(values), maximum=max(values), count=len(values))
        result[family] = dict(representations=members, partitions=rows, summary=summary)
    return result


def evaluate(paths, output):
    ids, labels, folds = development_index()
    representations, bundles, sources = {}, {}, {}
    for path in paths:
        sources[str(path)] = digest(path)
        with np.load(path) as cache:
            np.testing.assert_array_equal(ids, cache['row_ids'])
            bundles[path.parent.name] = {k: cache[k] for k in cache.files if k != 'row_ids'}
            for kind, z in bundles[path.parent.name].items():
                representations[path.parent.name + '__' + kind] = z
    for left, right in PAIRS:
        if left in bundles and right in bundles:
            representations[left + '++' + right] = np.column_stack(
                [bundles[left]['avgmax'], bundles[right]['avgmax']])
    representations = {k: np.pad(z, ((0, 0), (0, 1024-z.shape[1])))
                       for k, z in sorted(representations.items())}
    classes = np.unique(labels)
    partitions = []
    aggregate = defaultdict(list)
    for seed in range(42, 54):
        halves = np.array_split(np.random.default_rng(seed).permutation(classes), 2)
        results = []
        for half in halves:
            mask = np.isin(labels, half)
            scores = {}
            for name, z in representations.items():
                metrics, split, _, _ = evaluate_folds(z[mask], labels[mask], folds[mask])
                scores[name] = {k: metrics[k] for k in ('accuracy', 'macro_accuracy')}
                scores[name]['folds'] = split
            results.append(scores)
        row = dict(seed=seed, classes=[sorted(h.tolist()) for h in halves], scores=results)
        for metric in ('accuracy', 'macro_accuracy'):
            a, b = ([r[n][metric] for n in representations] for r in results)
            rho = float(spearmanr(a, b).statistic)
            row[metric] = dict(spearman=rho if np.isfinite(rho) else None, transfer=[])
            if np.isfinite(rho):
                aggregate[metric + '_spearman'].append(rho)
            for left, right in (results, results[::-1]):
                selected = max(left, key=lambda n: left[n][metric])
                best = max(right, key=lambda n: right[n][metric])
                regret = right[best][metric] - right[selected][metric]
                aggregate[metric + '_regret'].append(regret)
                row[metric]['transfer'].append(dict(selected=selected, held_out=right[selected][metric],
                                                    best=best, regret=regret))
        partitions.append(row)
        print('Completed class partition', seed, flush=True)
    summary = {k: dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)), minimum=min(v), maximum=max(v))
               for k, v in aggregate.items()}
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(output / 'class_disjoint.json', dict(
        sources=sources, folds_sha256=digest(FOLDS), partitions=partitions, summary=summary, within_architecture=within_architecture(partitions),
        interpretation='Exploratory model-selection transfer with independent probes. Ties use lexicographic order.'))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    evaluate(list(historical()), args.output)


if __name__ == '__main__':
    main()
