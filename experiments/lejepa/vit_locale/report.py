"""Consolidate the training, frozen evaluation and selection-transfer artifacts."""
import csv
import json
import os
from pathlib import Path

import numpy as np

from ..sweep import atomic_json
from .class_disjoint import evaluate, historical, within_architecture
from .train_round import MILESTONES

ROOT = Path('experiment_outputs/next-round/vit-locale')


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def curves(run, rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    metrics = run / 'metrics/metrics.csv'
    figure_path = run / 'curves.png'
    if not metrics.is_file():
        return
    curve_sources = [metrics, *run.glob('epoch*/validation/results.json'), run / 'resources.json']
    if figure_path.exists() and all(figure_path.stat().st_mtime_ns >= p.stat().st_mtime_ns
                                    for p in curve_sources if p.exists()):
        return
    with metrics.open() as f:
        records = list(csv.DictReader(f))
    figure, axes = plt.subplots(2, 3, figsize=(14, 7))
    for ax, key in zip(axes[0], ('lr-AdamW', 'loss_epoch', 'regularizer_epoch')):
        points = [(int(float(r['step'])), float(r[key])) for r in records if r.get(key)]
        if points:
            ax.plot(*zip(*points))
        ax.set(xlabel='Optimizer step', title=key)
    for ax, x, label in zip(axes[1, :2], ('epoch', 'hours'), ('Epoch', 'Training hours')):
        for k in ('accuracy', 'macro_accuracy', 'official_local_loo_accuracy'):
            ax.plot([r[x] for r in rows], [r[k] for r in rows], marker='o', label=k)
        ax.set(xlabel=label, ylabel='Accuracy')
    if rows:
        axes[1, 0].legend(fontsize=7)
    active = [float(r['cluster_size_sorted_0']) for r in records if r.get('cluster_size_sorted_0')]
    if active:
        axes[1, 2].plot(np.arange(len(active)), active, linewidth=.5)
    axes[1, 2].set(xlabel='Training step', title='Largest neighborhood')
    figure.tight_layout()
    figure.savefig(figure_path)
    plt.close(figure)


def report():
    training, global_rows, external_rows, dense_rows, exports = {}, [], [], [], []
    lines = ['# Compact ViT and LocaLeReg', '',
             'Single-seed recipe comparisons. Challenge labels and previously inspected external endpoints provide development evidence. Local scores do not establish hidden leaderboard performance.', '',
             '| Run | Epoch | Five-fold | Macro | LOO | Training hours |',
             '|---|---:|---:|---:|---:|---:|']
    for config in sorted(Path(__file__).parent.glob('*-200.json')):
        run = ROOT / config.stem
        resources = read(run / 'resources.json')
        rows = []
        for epoch in MILESTONES:
            result = read(run / f'epoch{epoch}/validation/results.json')
            if not result:
                continue
            metrics = result['results']['trained']['metrics']
            hours = sum(r['seconds'] for e, r in resources['epochs'].items() if int(e) <= epoch)/3600
            row = dict(epoch=epoch, hours=hours, **{k: metrics[k] for k in
                       ('accuracy', 'macro_accuracy', 'official_local_loo_accuracy')})
            rows.append(row)
            lines.append(f'| {run.name} | {epoch} | {row["accuracy"]:.2%} | {row["macro_accuracy"]:.2%} | '
                         f'{row["official_local_loo_accuracy"]:.2%} | {hours:.2f} |')
        training[run.name] = dict(config=read(config), progress=read(run / 'progress.json'),
                                  preflight=read(run / 'preflight.json'), milestones=rows, resources=resources)
        curves(run, rows)
    lines += ['', '## Frozen readouts', '',
              '| Encoder | Readout | Dim | Five-fold | Macro | LOO | 5-shot | kNN-5 | mAP | ARI | NMI | Global RGB R² |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    new_caches = []
    for run in sorted((ROOT / 'downstream').glob('*')):
        cache = run / 'embeddings.npz'
        if cache.is_file() and run.name != 'random-resnet9':
            new_caches.append(cache)
        for path in sorted(run.glob('conditions/*/results.json')):
            result = read(path)
            s = result['semantic']
            c = s['classification']
            row = dict(encoder=run.name, readout=path.parent.name, dimensions=result['dimensions'],
                       accuracy=c['accuracy'], macro_accuracy=c['macro_accuracy'],
                       loo=c['official_local_loo_accuracy'], fewshot=s['fewshot']['5']['accuracy']['mean'],
                       knn=s['knn']['5'], map=s['retrieval_map'], ari=s['clustering_ari'],
                       nmi=s['clustering_nmi'], rgb_r2=result['appearance']['test']['r2'])
            global_rows.append(row)
            lines.append(f'| {run.name} | {row["readout"]} | {row["dimensions"]} | {row["accuracy"]:.2%} | '
                         f'{row["macro_accuracy"]:.2%} | {row["loo"]:.2%} | {row["fewshot"]:.2%} | '
                         f'{row["knn"]:.2%} | {row["map"]:.3f} | {row["ari"]:.3f} | {row["nmi"]:.3f} | {row["rgb_r2"]:.3f} |')
        for dataset in ('dtd', 'cifar100', 'clevr'):
            for path in sorted((run / dataset).glob('*.json')):
                data = read(path)
                if 'test' in data and 'validation' in data:
                    external_rows.append(dict(encoder=run.name, dataset=dataset, endpoint=path.stem,
                                              validation=data['validation']['accuracy'],
                                              test=data['test']['accuracy'],
                                              macro=data['test']['macro_accuracy']))
        dense_rows.append(dict(encoder=run.name, status=read(run / 'status.json'),
                               pet=read(ROOT / 'pet' / run.name / 'results.json'),
                               local_rgb=read(run / 'local_rgb.json'),
                               correspondence=read(run / 'correspondence.json').get('summary', []),
                               geometry=read(run / 'geometry.json')))
        for model in sorted(run.glob('*.onnx')):
            artifact = read(model.with_suffix('.json'))
            if artifact:
                exports.append(dict(encoder=run.name, readout=model.stem, path=str(model), **artifact))
    lines += ['', '## External scores by official split', '',
              '| Encoder | Endpoint | Validation | Test | Macro |', '|---|---|---:|---:|---:|']
    for r in external_rows:
        lines.append(f'| {r["encoder"]} | {r["endpoint"]} | {r["validation"]:.2%} | {r["test"]:.2%} | {r["macro"]:.2%} |')
    lines += ['', '## Dense probes', '',
              '| Encoder | Feature map | Pet mIoU | Local RGB R² |',
              '|---|---|---:|---:|']
    for r in dense_rows:
        for layer in ('mid', 'final'):
            pet = r['pet'].get(layer, {}).get('test', {})
            rgb = r['local_rgb'].get(layer, {}).get('test', {})
            iou = pet.get('mean_iou', pet.get('miou'))
            iou_text = f'{iou:.3f}' if iou is not None else 'Pending'
            rgb_text = f'{rgb["r2"]:.3f}' if 'r2' in rgb else 'Pending'
            lines.append(f'| {r["encoder"]} | {layer} | {iou_text} | {rgb_text} |')
    lines += ['', '## Validated candidate exports', '',
              '| Encoder | Readout | Five-fold | LOO | MiB | Batch 1 ms | SHA256 |',
              '|---|---|---:|---:|---:|---:|---|']
    scores = {(r['encoder'], r['readout']): r for r in global_rows}
    for artifact in exports:
        row = scores[(artifact['encoder'], artifact['readout'])]
        artifact.update(accuracy=row['accuracy'], loo=row['loo'])
    exports.sort(key=lambda r: -r['accuracy'])
    for r in exports:
        artifact_link = Path(r['path']).relative_to(ROOT)
        lines.append(f'| {r["encoder"]} | [{r["readout"]}]({artifact_link}) | {r["accuracy"]:.2%} | '
                     f'{r["loo"]:.2%} | {r["bytes"]/1024**2:.3f} | '
                     f'{r["cpu"]["batches"]["1"]["median_batch_ms"]:.2f} | `{r["sha256"]}` |')
    if exports:
        lines += ['', 'The validated artifacts are listed in descending challenge five-fold accuracy. '
                  'Check the corresponding dense and global task profiles before selecting a candidate.']
    for artifact in exports:
        deployed = artifact.get('onnx_development')
        if deployed:
            lines += ['', f'The {artifact["readout"]} ONNX artifact scored '
                      f'{deployed["accuracy"]:.2%} five-fold and '
                      f'{deployed["official_local_loo_accuracy"]:.2%} LOO on the same development set. '
                      'The table uses the frozen readout scores.']
    historical_geometry = {}
    if new_caches:
        controls = {'original-200-seed42': 'max2', 'resnet18-tuned-400-seed42': 'gap',
                    'statpool-200-seed42': 'avgmaxstd', 'tuned-400-seed43': 'max2'}
        for path in historical():
            name = path.parent.name
            if name not in controls:
                continue
            output = ROOT / 'historical' / name
            output.mkdir(parents=True, exist_ok=True)
            if not (output / 'geometry.json').exists():
                from .class_disjoint import development_index
                from .downstream import geometry

                _, labels, _ = development_index()
                with np.load(path) as cache:
                    geometry(cache[controls[name]], labels, output)
            historical_geometry[name] = read(output / 'geometry.json')
    if new_caches:
        caches = [*historical(), *new_caches]
        selection_sources = read(ROOT / 'class_disjoint.json').get('sources', {})
        if set(selection_sources) != {str(path) for path in caches}:
            evaluate(caches, ROOT)
    selection = {}
    for path in (ROOT / 'historical/class_disjoint.json', ROOT / 'class_disjoint.json'):
        data = read(path)
        if data:
            if 'within_architecture' not in data:
                data['within_architecture'] = within_architecture(data['partitions'])
                atomic_json(path, data)
            selection = data
    if selection:
        lines += ['', '## Class-disjoint selection transfer', '',
                  'Each subset uses an independently fitted ridge probe. Pooled rank agreement describes '
                  'the representation roster and can reflect differences between architecture families. '
                  'Judge selection transfer from held-out subset accuracy and regret.', '',
                  '| Statistic | Mean | SD | Min | Max |', '|---|---:|---:|---:|---:|']
        for k, r in selection['summary'].items():
            lines.append(f'| {k} | {r["mean"]:.4f} | {r["sd"]:.4f} | {r["minimum"]:.4f} | {r["maximum"]:.4f} |')
        lines += ['', 'Within-family Spearman correlations are descriptive. They use trained single-encoder '
                  'readouts and exclude random controls and ensembles.', '',
                  '| Architecture | Readouts | Metric | Mean Spearman | SD | Partitions |',
                  '|---|---:|---|---:|---:|---:|']
        for family, group in selection['within_architecture'].items():
            for metric, row in group['summary'].items():
                sd = f'{row["sd"]:.3f}' if row['sd'] is not None else '—'
                lines.append(f'| {family} | {len(group["representations"])} | {metric} | '
                             f'{row["mean"]:.3f} | {sd} | {row["count"]} |')
        historical_summary = read(ROOT / 'historical/class_disjoint.json').get('summary', {})
        if (ROOT / 'class_disjoint.json').exists() and historical_summary:
            old = historical_summary['accuracy_regret']['mean']
            current = selection['summary']['accuracy_regret']['mean']
            lines += ['', f'Mean selection regret by accuracy was {100*old:.2f} percentage points '
                      f'for the historical roster and {100*current:.2f} for the expanded roster. '
                      'The roster change provides no evidence of improved selection transfer.']
    lines += ['', 'Historical controls and the earlier model-by-task matrices are in the '
              '[previous round report](../FINAL_REPORT.md).', '',
              'See `matrix.json` for resource use, geometry, dense probes and correspondence by transformation. '
              'Per-run PCA, segmentation montages, training curves and full probe artifacts are in the linked output tree.']
    atomic_json(ROOT / 'matrix.json', dict(training=training, challenge=global_rows, external=external_rows,
                                          dense=dense_rows, exports=exports, historical_geometry=historical_geometry,
                                          selection_transfer={k: selection[k] for k in ('summary', 'within_architecture')
                                                              if k in selection}))
    (ROOT / 'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    assert os.environ.get('SLURM_JOB_ID')
    report()
