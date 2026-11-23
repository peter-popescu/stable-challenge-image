"""Aggregate fixed-batch replays and join one native downstream readout per run."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean, stdev

import numpy as np


def read(path, default=None):
    return json.loads(path.read_text()) if path.is_file() else default


def native_readout(spec):
    if spec.get('format') == 'patrick' or spec['backbone'] == 'resnet18':
        return 'gap'
    if spec['backbone'] == 'vit-tiny-p8':
        return 'cls'
    if spec['name'].startswith('statpool'):
        return 'avgmaxstd'
    return 'max2'


def select(items, **fields):
    return next((item for item in items if all(item.get(k) == v for k, v in fields.items())), {})


class Downstream:
    def __init__(self, storage):
        self.cnn = storage/'cnn-round/downstream'
        self.patrick = read(storage/'cnn-round/patrick/comparison.json', {}).get('endpoints', {})
        self.locale = read(storage/'vit-locale/matrix.json', {})
        self.history = Path('experiment_outputs/next-round')
        self.performance = read(self.history/'performance_matrix.json', [])
        self.external = read(self.history/'external/final_external_matrix.json', [])

    def scores(self, spec):
        name, epoch, kind = spec['name'], spec['epoch'], native_readout(spec)
        if name == 'resnet18-tuned-1600':
            p = self.cnn.parent/name/f'epoch{epoch}'/'challenge.json'
            metrics = read(p, {}).get('metrics', {})
            return dict(fivefold=metrics['accuracy']) if 'accuracy' in metrics else {}
        if name == 'resnet18-tuned-400':
            p = self.history/'training'/name/f'epoch{epoch}'/'validation/results.json'
            metrics = read(p, {}).get('results', {}).get('trained', {})
            historical = self.historical(name+'-seed42', kind) if spec.get('endpoint') else {}
            if 'accuracy' in metrics:
                historical['fivefold'] = metrics['accuracy']
            return historical
        if not spec.get('endpoint'):
            reference = spec.get('reference')
            if name in ('tuned-200-seed42', 'jitter-200-seed42'):
                aug = Path('experiment_outputs/augmentation-study/seed42-200-diversity-retry')
                arm = 'control' if name.startswith('tuned') else 'jitter-strong'
                reference = aug/arm/f'epoch{epoch}'/'validation'
            elif name in self.locale.get('training', {}):
                reference = self.cnn.parent.parent/'vit-locale'/name/f'epoch{epoch}'/'validation'
            elif reference:
                reference = Path(reference).parents[1]/f'epoch{epoch}'/'validation'
            if reference:
                score = read(Path(reference)/'results.json', {}).get('results', {}).get('trained', {})
                return {'fivefold': score['accuracy']} if 'accuracy' in score else {}
            return {}
        if name in self.patrick:
            run = self.patrick[name]
            metrics = run['readouts'].get(kind, {})
            texture = [v['accuracy'] for key, v in run['external'].items() if key.startswith(kind+'-dtd-')]
            return dict(fivefold=metrics.get('five_fold'), retrieval=metrics.get('retrieval'),
                        dtd=mean(texture) if len(texture) == 3 else None,
                        pet=run['pet'].get('final', {}).get('miou'))
        folder = self.cnn/name
        if folder.is_dir():
            sem = read(folder/'conditions'/kind/'results.json', {}).get('semantic', {})
            pet = read(self.cnn/'pet'/name/'results.json', {}).get('final', {}).get('test', {})
            texture = [read(path)['test']['accuracy'] for path in sorted((folder/'dtd').glob(kind+'-dtd-*.json'))]
            return dict(fivefold=sem.get('classification', {}).get('accuracy'), retrieval=sem.get('retrieval_map'),
                        dtd=mean(texture) if len(texture) == 3 else None, pet=pet.get('miou'))
        row = select(self.locale.get('challenge', []), encoder=name, readout=kind)
        if row:
            texture = [t['test'] for t in self.locale['external'] if t['encoder'] == name
                       and t['endpoint'].startswith(kind+'-dtd-')]
            pet = select(self.locale['dense'], encoder=name).get('pet', {})
            return dict(fivefold=row['accuracy'], retrieval=row['map'],
                        dtd=mean(texture) if len(texture) == 3 else None,
                        pet=pet.get('final', {}).get('test', {}).get('miou'))
        return self.historical(name, kind)

    def historical(self, name, kind):
        texture = select(self.external, model=name, readout=kind, task='dtd')
        row = select(self.performance, model=name, readout=kind)
        return dict(fivefold=row.get('fivefold'), retrieval=row.get('retrieval_map'),
                    pet=row.get('final_pet_miou'), dtd=texture.get('test_accuracy'))


def historical_image_scores(item):
    """Headline image table denominators with the same image means and smoothing."""
    h, z = item['encoder'], item['projector']
    dh, dz, n = h['width'], z['width'], h['samples']

    def factor(width):
        modes = min(width, n - 1)
        return modes * math.log1p(9 * width / modes) / (width * math.log(10))

    exc = item['excitation'] * factor(dh)
    tr = item['transmission'] * min(dh, dz, n - 1) / min(dh, dz)
    q_exc = item['endpoint_excitation'] * factor(dz)
    q = math.sqrt((item['regularizer_demand'] + 1e-6) * (q_exc + 1e-6))
    k = min(exc, tr)
    return dict(headline_demand=q, headline_excitation=exc, headline_transmission=tr,
                headline_supply=k, headline_gap=q-k, headline_active=float(q>k),
                headline_penalty=max(0., math.log(q+1e-6) - math.log(k+1e-6))**2)


def mean_energy(record):
    # Older replay files already store the two terms needed by the energy identity.
    if 'squared_mean_norm' in record:
        return record['squared_mean_norm']
    return max(0., record['total_energy'] - record['centered_energy'])


def summarize(replay, db):
    spec = replay['spec']
    downstream = db.scores(spec)
    groups = defaultdict(list)
    for record in replay['records']:
        groups[record['protocol'], record['mode']].append(record)
    rows = []
    for (protocol, mode), items in groups.items():
        row = dict(name=spec['name'], backbone=spec['backbone'], epoch=spec['epoch'],
                   endpoint=bool(spec.get('endpoint')), rolling=bool(spec.get('rolling')),
                   seed=spec.get('seed', replay.get('config', {}).get('seed', 42) if replay.get('config') else 42),
                   protocol=protocol, mode=mode, batches=len(items), views=items[0]['views'],
                   checkpoint_sha256=replay['checkpoint_sha256'], readout=native_readout(spec), **downstream)
        fields = {field: [item[field] for item in items] for field in
                  ('demand', 'supply', 'excitation', 'transmission', 'endpoint_excitation',
                   'regularizer_demand', 'gap', 'penalty', 'active', 'transmission_limited', 'sigreg')
                  if field in items[0]}
        if 'projector' in items[0]:
            headline = [historical_image_scores(item) for item in items]
            fields.update({key: [x[key] for x in headline] for key in headline[0]})
        for site in ('encoder', 'projector'):
            if site not in items[0]:
                continue
            record = items[0][site]
            for field in ('width', 'rank_ceiling', 'samples'):
                row[f'{site}_{field}'] = record[field]
            for field in ('effective_rank', 'normalized_rank', 'width_normalized_rank', 'rankme',
                          'rankme_normalized', 'centered_energy', 'total_energy', 'centered_fraction'):
                fields[f'{site}_{field}'] = [x[site][field] for x in items]
            shared_energy = [mean_energy(x[site]) for x in items]
            fields[f'{site}_squared_mean_norm'] = shared_energy
            fields[f'{site}_centered_to_mean_energy_ratio'] = [
                x[site]['centered_energy'] / shared if shared else None
                for x, shared in zip(items, shared_energy, strict=True)]
            for field in ('variance', 'sample_norms'):
                fields[f'{site}_mean_{field}'] = [mean(x[site][field]) for x in items]
        for field, values in fields.items():
            defined = all(value is not None for value in values)
            row[field] = mean(values) if defined else None
            row[f'{field}_sd'] = stdev(values) if defined and len(values) > 1 else None
        rows.append(row)
    return rows


def correlations(rows):
    from scipy.stats import spearmanr

    rows = [r for r in rows if r['protocol'] == 'common' and r['mode'] == 'encoder_eval'
            and r['endpoint'] and not r['name'].startswith('random-')]
    # Use the prespecified shorter R18 horizon and Patrick's seed-0 400-epoch
    # family for cross-sectional estimates. Other durations are trajectories.
    rows = [r for r in rows if r['name'] != 'resnet18-tuned-400'
            and (not r['name'].startswith(('mae', 'hyb', 'lejepa-only'))
                 or (r['seed'] == 0 and r['epoch'] == 400))]
    out = []
    for group in ('pooled', 'resnet9', 'resnet18', 'vit-tiny-p8', 'mean-pooled-vit', 'cls-vit'):
        if group == 'pooled':
            subset = rows
        elif group in ('mean-pooled-vit', 'cls-vit'):
            readout = 'gap' if group == 'mean-pooled-vit' else 'cls'
            subset = [r for r in rows if r['backbone'] == 'vit-tiny-p8' and r['readout'] == readout]
        else:
            subset = [r for r in rows if r['backbone'] == group]
        for x in ('encoder_normalized_rank', 'encoder_centered_fraction', 'excitation'):
            for y in ('fivefold', 'retrieval', 'dtd', 'pet'):
                pairs = [r for r in subset if r.get(y) is not None]
                xx, yy = [r[x] for r in pairs], [r[y] for r in pairs]
                rho = float(spearmanr(xx, yy).statistic) if len(pairs) >= 3 and len(set(xx)) > 1 and len(set(yy)) > 1 else None
                out.append(dict(group=group, geometry=x, task=y, n=len(pairs),
                                spearman_rho=rho, runs=';'.join(r['name'] for r in pairs)))
    return out


def write_csv(path, rows):
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)


def figures(output, replays, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    names = dict(zip(sorted({r['name'] for r in rows}), plt.get_cmap('tab20').colors * 3))
    common = [r for r in rows if r['protocol'] == 'common' and r['mode'] == 'encoder_eval']
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex='col')
    for group, column in [('resnet', 0), ('vit', 1)]:
        tracks = defaultdict(list)
        for row in common:
            if group in row['backbone']:
                tracks[row['name']].append(row)
        for name, track in tracks.items():
            if len(track) < 2:
                continue
            track.sort(key=lambda r: r['epoch'])
            for panel, field in enumerate(('encoder_normalized_rank', 'encoder_centered_fraction')):
                axes[panel, column].plot([row['epoch'] for row in track], [row[field] for row in track],
                                         '.-', color=names[name], label=name)
        axes[0, column].set_title('CNN' if column == 0 else 'ViT')
        axes[1, column].set_xlabel('Completed epoch')
        if axes[0, column].lines:
            axes[0, column].legend(fontsize=7)
    axes[0, 0].set_ylabel('Effective rank / rank ceiling')
    axes[1, 0].set_ylabel('Centered energy fraction')
    fig.tight_layout()
    fig.savefig(output/'learning-curves.png', dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), sharey=True)
    panels = [('CNN encoder', 'resnet', 'encoder'), ('ViT encoder', 'vit', 'encoder'),
              ('Projector, batch statistics', '', 'projector')]
    for ax, (title, architecture, site) in zip(axes, panels):
        for replay in replays:
            spec = replay['spec']
            if not spec.get('endpoint') or architecture not in spec['backbone']:
                continue
            mode = 'encoder_eval' if site == 'encoder' else 'projector_train_bn'
            batches = [r[site] for r in replay['records'] if r['mode'] == mode and r['protocol'] == 'common']
            if not batches:
                continue
            ceiling = batches[0]['rank_ceiling']
            eig = np.array([r['eigenvalues'][:ceiling] for r in batches])
            eig /= np.maximum(eig.sum(axis=1, keepdims=True), 1e-30)
            ax.plot(np.arange(1, ceiling+1)/ceiling, eig.mean(axis=0), color=names[spec['name']], label=spec['name'])
        ax.set(title=title, xlabel='Mode / rank ceiling', yscale='log')
        if ax.lines:
            ax.legend(fontsize=6)
    axes[0].set_ylabel('Fraction of centered covariance trace')
    fig.tight_layout()
    fig.savefig(output/'normalized-spectra.png', dpi=165)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharex=True, sharey=True)
    for ax, mode in zip(axes, ('projector_eval', 'projector_train_bn', 'train_replay')):
        ax.plot([0, 1], [0, 1], '--', color='grey', linewidth=1)
        for row in rows:
            if row['mode'] != mode or row['protocol'] != 'native' or not (row['endpoint'] or row['rolling']):
                continue
            ax.errorbar(row['demand'], row['supply'], xerr=row['demand_sd'], yerr=row['supply_sd'],
                        marker='o', linestyle='none', label=row['name'], color=names[row['name']], markersize=4)
        ax.set(xlim=(0, 1), ylim=(0, 1), title=mode.replace('_', ' '), xlabel='Demand')
    axes[0].set_ylabel('Supply')
    if len(axes[1].lines) > 1:
        axes[1].legend(fontsize=6, loc='lower right')
    fig.tight_layout()
    fig.savefig(output/'demand-vs-supply.png', dpi=165)
    plt.close(fig)


def logged_learning_curves(output):
    """Plot historical training telemetry separately from fixed-image replay."""
    import matplotlib.pyplot as plt

    storage = output.parent
    files = sorted((storage/'cnn-round').glob('*/embedding_spectra.jsonl'))
    files += sorted((storage/'vit-locale').glob('*/embedding_spectra.jsonl'))
    groups = (('ResNet-9', 'resnet9'), ('Compact ViT', 'vit-tiny'), ('Long ResNet-18', 'resnet18'))
    fig, axes = plt.subplots(2, len(groups), figsize=(15, 8), sharex='col')
    fields = [('covariance_effective_rank', 'Centered covariance effective rank'),
              ('rankme', 'Uncentered singular-value effective rank')]
    csv_rows = []
    for column, (title, prefix) in enumerate(groups):
        axes[0, column].set_title(title)
        axes[1, column].set_xlabel('Completed optimizer epochs before the logged step')
        for path in files:
            name = path.parent.name
            if not name.startswith(prefix):
                continue
            by_epoch = {}
            with path.open() as stream:
                for line in stream:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        # A live writer can leave the last line incomplete during this read.
                        if stream.readline():
                            raise
                        break
                    by_epoch[entry['epoch']] = entry
            for epoch, entry in sorted(by_epoch.items()):
                csv_rows.append(dict(name=name, epoch=epoch-1, step=entry['step'],
                                     **{key: entry[key] for key, _ in fields}))
            for panel, (metric, label) in enumerate(fields):
                ax = axes[panel, column]
                points = sorted((epoch-1, value[metric]) for epoch, value in by_epoch.items())
                if points:
                    x, y = zip(*points)
                    line, = ax.plot(x, y, alpha=.23, linewidth=.6)
                    window = min(21, len(y))
                    average = np.convolve(y, np.ones(window)/window, mode='valid')
                    start = window // 2
                    ax.plot(x[start:start+len(average)], average, label=name,
                            linewidth=1.4, color=line.get_color())
                if column == 0:
                    ax.set_ylabel(label)
                ax.grid(alpha=.18)
        if axes[0, column].lines:
            axes[0, column].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output/'logged-training-curves.png', dpi=165)
    plt.close(fig)
    write_csv(output/'logged-training-metrics.csv', csv_rows)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument('output', type=Path)
    a = p.parse_args()
    replays, unavailable = [], []
    for path in sorted((a.output/'replay').glob('*.json')):
        if path.name == 'protocol.json':
            continue
        result = read(path)
        if 'records' in result:
            replays.append(result)
        else:
            unavailable.append(result)
    if not replays:
        p.error('No completed replay files')
    db = Downstream(a.output.parent)
    rows = [row for replay in replays for row in summarize(replay, db)]
    write_csv(a.output/'metrics.csv', rows)
    write_csv(a.output/'correlations.csv', correlations(rows))
    figures(a.output, replays, rows)
    logged_learning_curves(a.output)
    (a.output/'unavailable.json').write_text(json.dumps(unavailable, indent=2)+'\n')
    print(f'Summarized {len(replays)} checkpoints or initializations in {len(rows)} rows')


if __name__ == '__main__':
    main()
