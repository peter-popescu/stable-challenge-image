"""Decompose cached development embedding energy by label and challenge domain."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..cnn_round.handoff import DOMAINS
from .report import write_csv

FOLDS = Path('experiment_outputs/validation/stratified-5fold-seed42.json')
BASE = Path('experiment_outputs/next-round')
STORAGE = Path('/nbu/people/ppopescu/stable-challenge-image-next-round')
ENERGIES = ('centered_energy', 'between_energy', 'within_energy')
CONTROL = 'tuned-200-seed42'
PATRICK_400 = {'mae-e400', 'mae-jit-e400', 'lejepa-only', 'hyb-w03'}


def decompose(z, labels):
    """Return population-weighted scatter traces in squared embedding units."""
    z = np.asarray(z, dtype=np.float64)
    labels = np.asarray(labels)
    if z.ndim != 2 or not z.size or labels.shape != (len(z),) or not np.isfinite(z).all():
        raise ValueError('Expected a nonempty finite embedding matrix aligned with labels')
    centered = z - z.mean(axis=0)
    total = np.square(centered).sum() / len(z)
    between = within = 0.
    for label in np.unique(labels):
        members = centered[labels == label]
        centroid = members.mean(axis=0)
        between += len(members) * (centroid @ centroid)
        within += np.square(members - centroid).sum()
    between /= len(z)
    within /= len(z)
    np.testing.assert_allclose(total, between + within, rtol=1e-12, atol=1e-14)
    return dict(centered_energy=total, between_energy=between, within_energy=within,
                between_to_within=between / within if within else None,
                between_fraction=between / total if total else None,
                between_per_dimension=between / z.shape[1], within_per_dimension=within / z.shape[1])


def sources(storage):
    for root, pattern in ((BASE/'frozen', '*/embeddings.npz'),
                          (BASE/'frozen-new', '*/*/embeddings.npz')):
        for path in sorted(root.glob(pattern)):
            yield path.parent.name, path, path.parent.parent/'conditions', '__'
    for root in (storage/'cnn-round/downstream', storage/'cnn-round/patrick',
                 storage/'vit-locale/downstream', storage/'vit-transfer/downstream'):
        for path in sorted(root.glob('*/embeddings.npz')):
            # Historical bank has the broader readout coverage for this seed-42 control.
            if path.parent.name == 'random-resnet9':
                continue
            yield path.parent.name, path, path.parent/'conditions', ''
    path = Path('experiment_outputs/green-area/downstream/crop-200-seed42/cache/embeddings.npz')
    if path.is_file():
        yield 'crop-200-seed42', path, None, ''


def native(name):
    if name.startswith(('resnet18', 'random-resnet18', 'mae', 'hyb', 'lejepa-only', 'vit-moderate', 'vit-multicrop')):
        return 'gap'
    if name.startswith(('vit-tiny', 'random-vit-tiny')):
        return 'cls'
    return 'avgmaxstd' if name.startswith('statpool') else 'max2'


def architecture(name):
    if name.startswith(('resnet18', 'random-resnet18')):
        return 'resnet18'
    if native(name) in ('gap', 'cls'):
        return 'vit-tiny-p8'
    return 'resnet9'


def predictions(path, z, ids, labels, folds):
    if not path or not path.is_file():
        return None, None
    plan = json.loads(path.with_name('plan.json').read_text())
    if plan['feature_sha256'] != hashlib.sha256(z.tobytes()).hexdigest():
        raise ValueError(f'Embedding and prediction hashes disagree for {path}')
    with np.load(path) as bank:
        for key, expected in [('row_ids', ids), ('labels', labels), ('folds', folds)]:
            np.testing.assert_array_equal(bank[key], expected)
        pred = bank['pred']
    result = json.loads(path.with_name('results.json').read_text())
    return pred, result['semantic']['retrieval_map']


def milestones(storage):
    aug = Path('experiment_outputs/augmentation-study/seed42-200-diversity-retry')
    local = Path('experiment_outputs')
    runs = {
        CONTROL: aug/'control',
        'jitter-200-seed42': aug/'jitter-strong',
        'crop-200-seed42': aug/'local-min10',
        'statpool-200-seed42': local/'green-area/statpool',
        'resnet18-tuned-200-seed42': local/'backbone-pooling/resnet18-tuned-seed42',
        'tuned-400-seed43': local/'duration/tuned-seed43-400',
        **{name+'-seed42': BASE/'training'/name for name in
           ('resnet18-tuned-400', 'resnet9-more-views-200', 'resnet9-original-400')},
        **{path.name: path for path in (storage/'vit-locale').glob('*-200')},
    }
    for name, folder in runs.items():
        endpoint = 400 if '-400' in name else 200
        for path in sorted(folder.glob('epoch*/validation/embeddings.npz')):
            epoch = int(path.parents[1].name.removeprefix('epoch'))
            if epoch < endpoint:
                yield name, epoch, path


def measure_readout(name, kind, path, z, labels, masks, pred, retrieval, epoch=None):
    for domain, mask in masks.items():
        yield dict(name=name, architecture=architecture(name), readout=kind,
                   epoch=epoch, native=kind == native(name), domain=domain, samples=int(mask.sum()),
                   classes=len(np.unique(labels[mask])), dimensions=z.shape[1],
                   **decompose(z[mask], labels[mask]),
                   accuracy=float(np.mean(pred[mask] == labels[mask])) if pred is not None else None,
                   retrieval=retrieval if domain == 'all' else None, cache=str(path))


def measure(storage):
    fold_plan = json.loads(FOLDS.read_text())
    ids, labels, folds = (np.array([row[key] for row in fold_plan['assignments']])
                          for key in ('row_id', 'label', 'fold'))
    domain_labels = [label for group in DOMAINS.values() for label in group]
    if len(set(domain_labels)) != len(domain_labels) or set(labels) - set(domain_labels):
        raise ValueError('Challenge domains must uniquely cover the development labels')
    masks = {'all': np.ones(len(ids), dtype=bool)}
    masks.update({domain: np.isin(labels, classes) for domain, classes in DOMAINS.items()})
    rows = []
    for name, path, conditions, separator in sources(storage):
        with np.load(path) as bank:
            np.testing.assert_array_equal(bank['row_ids'], ids)
            for kind in sorted(set(bank.files) - {'row_ids'}):
                z = bank[kind]
                condition = f'{name}{separator}{kind}' if separator else kind
                pred_path = conditions/condition/'predictions.npz' if conditions else None
                pred, retrieval = predictions(pred_path, z, ids, labels, folds)
                rows.extend(measure_readout(name, kind, path, z, labels, masks, pred, retrieval))
    for name, epoch, path in milestones(storage):
        with path.with_name('predictions.csv').open() as stream:
            predictions_csv = list(csv.DictReader(stream))
        with np.load(path) as bank:
            for key, expected in [('row_id', ids), ('label', labels), ('fold', folds)]:
                np.testing.assert_array_equal(bank[key+'s'], expected)
                np.testing.assert_array_equal([int(row[key]) for row in predictions_csv], expected)
            pred = np.array([int(row['trained_outer_prediction']) for row in predictions_csv])
            rows.extend(measure_readout(name, native(name), path, bank['trained'], labels, masks,
                                        pred, None, epoch=epoch))
    return rows


def comparisons(rows):
    kinds = ('resnet9-full-resolution-200', 'resnet9-no-photometric-200',
             'resnet9-reconstruction-200', 'jitter-200-seed42',
             'statpool-200-seed42', 'resnet9-more-views-200-seed42')
    control = {(row['domain'], row['readout']): row for row in rows
               if row['name'] == CONTROL and row['epoch'] is None}
    for candidate in rows:
        if candidate['name'] not in kinds or candidate['readout'] != 'max2' or candidate['epoch'] is not None:
            continue
        ref = control[candidate['domain'], candidate['readout']]
        assert ref['dimensions'] == candidate['dimensions'] and ref['samples'] == candidate['samples']
        yield dict(name=candidate['name'], reference=CONTROL, domain=candidate['domain'],
                   readout=candidate['readout'], samples=candidate['samples'],
                   **{f'{field}_change': candidate[field]/ref[field]-1 for field in ENERGIES},
                   between_to_within=candidate['between_to_within'],
                   reference_between_to_within=ref['between_to_within'],
                   accuracy_change=candidate['accuracy']-ref['accuracy']
                   if candidate['accuracy'] is not None and ref['accuracy'] is not None else None)


def correlations(rows, sadl_rows):
    geometry = {(row['name'], row['readout']): row for row in sadl_rows if
                row['endpoint'] == 'True' and row['protocol'] == 'common' and row['mode'] == 'encoder_eval'}
    candidates = [row for row in rows if row['native'] and row['epoch'] is None and
                  not row['name'].startswith('random-')]
    # Retain the initial horizon and seed for the original Patrick comparison.
    # Keep repeat CNN seeds and alternate duration out of this cross-section.
    candidates = [row for row in candidates
                  if (not row['name'].startswith(('mae', 'hyb', 'lejepa-only')) or row['name'] in PATRICK_400)
                  and row['name'] not in ('tuned-200-seed43', 'tuned-200-seed44',
                                          'tuned-400-seed43', 'resnet18-tuned-400-seed42')]
    for domain in ('all', *DOMAINS):
        for group in ('all', 'resnet9', 'resnet18', 'vit-tiny-p8'):
            subset = [r for r in candidates if r['domain'] == domain and
                      (group == 'all' or r['architecture'] == group)]
            for task in ('accuracy', 'retrieval') if domain == 'all' else ('accuracy',):
                cohort = [r for r in subset if r[task] is not None and r['between_to_within'] is not None]
                matched = [r for r in cohort if (r['name'], r['readout']) in geometry]
                for name, sample in [('cached-native', cohort), ('matched-SADL', matched)]:
                    series = {'between_to_within': [r['between_to_within'] for r in sample]}
                    if name == 'matched-SADL':
                        for metric in ('encoder_normalized_rank', 'excitation'):
                            series[metric] = [float(geometry[r['name'], r['readout']][metric])
                                              for r in sample]
                    for metric, values in series.items():
                        scores = [r[task] for r in sample]
                        rho = (float(spearmanr(values, scores).statistic) if len(sample) >= 3
                               and len(set(values)) > 1 and len(set(scores)) > 1 else None)
                        yield dict(domain=domain, architecture=group, task=task, cohort=name,
                                   metric=metric, n=len(sample), spearman_rho=rho,
                                   runs=' | '.join(r['name'] for r in sample))


def figure(rows, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    subset = {row['domain']: row for row in rows if row['name'] == 'resnet9-full-resolution-200'}
    names = ['all', *DOMAINS]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(7.8, 4.2))
    for shift, metric, label in [(-.19, 'between_energy', 'Between classes'),
                                 (.19, 'within_energy', 'Within classes')]:
        ratios = [100*(1 + subset[name][f'{metric}_change']) for name in names]
        ax.bar(x+shift, ratios, width=.36, label=label)
    ax.axhline(100, color='#444', linewidth=1, linestyle='--')
    ax.set(xticks=x, xticklabels=['All images', 'Imagenette', 'Galaxy10', 'EuroSAT'],
           ylabel='Energy retained (% of tuned ResNet-9)', ylim=(0, 116))
    ax.legend(loc='lower left')
    ax.grid(axis='y', alpha=.22)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output/'two-view-energy-retention.png', dpi=165)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--storage', type=Path, default=STORAGE)
    args = p.parse_args()
    rows = measure(args.storage)
    contrasts = list(comparisons(rows))
    with (args.output.parent/'metrics.csv').open() as stream:
        sadl_rows = list(csv.DictReader(stream))
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output/'class-energy.csv', rows)
    write_csv(args.output/'matched-comparisons.csv', contrasts)
    write_csv(args.output/'correlations.csv', list(correlations(rows, sadl_rows)))
    figure(contrasts, args.output)
    print(f'{len(rows)} domain/readout rows, {len(contrasts)} matched contrasts')


if __name__ == '__main__':
    main()
