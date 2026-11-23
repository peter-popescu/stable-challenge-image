"""Summarize ViT transfer results on the fixed development and external protocols."""
import json
import os
from pathlib import Path
from statistics import mean

from ..cnn_round.report import endpoint, pct, read
from ..cnn_round.train import ROOT as CNN_ROOT
from ..sweep import atomic_json
from .config import ARMS, HANDOFF, MILESTONES, ROOT

HISTORY = Path('experiment_outputs/next-round')
PRIOR_VIT = HISTORY/'vit-locale'
PATRICK = ('lejepa-only', 'lejepa-only-e1600', 'hyb-w03', 'hyb-w03-e1600')
PREVIOUS = ('vit-tiny-p8-sigreg-200', 'vit-tiny-p8-localereg-200')
CNN = {
    'tuned-400-seed43': (HISTORY/'frozen', 'max2', 'avgmaxstd'),
    'jitter-200-seed42': (HISTORY/'frozen', 'max2', 'avgmaxstd'),
    'resnet18-tuned-400-seed42': (HISTORY/'frozen-new/resnet18-tuned-400-seed42', 'gap', 'last_two_avgmax'),
}


def curves():
    result = {}
    total = 0.
    rows = []
    with (HANDOFF/'lejepa-only/log.jsonl').open() as stream:
        for line in stream:
            row = json.loads(line)
            total += row['sec']
            if 'probe' in row:
                rows.append(dict(epoch=row['epoch'], steps=row['epoch']*29, cumulative_training_seconds=total,
                                 scores={'gap': {'official_local_loo_accuracy': row['probe']}}))
    result['Patrick 400'] = rows
    for arm in ARMS:
        result[arm] = []
        for epoch in MILESTONES:
            row = read(ROOT/arm/f'epoch{epoch}'/'challenge.json')
            if row:
                result[arm].append(row)
    return result


def curve_plot(rows, output=ROOT/'learning-curves.png'):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, key, label, scale in zip(axes, ('epoch', 'steps', 'cumulative_training_seconds'),
            ('Epochs', 'Attempted optimizer steps', 'Cumulative training hours'), (1, 1, 3600)):
        for name, series in rows.items():
            if not series:
                continue
            for kind in series[0]['scores']:
                ax.plot([row[key]/scale for row in series],
                        [100*row['scores'][kind]['official_local_loo_accuracy'] for row in series],
                        marker='o' if kind=='gap' else 'x', linestyle='-' if kind=='gap' else '--',
                        label=name+' / '+kind)
        ax.set_xlabel(label)
        ax.grid(alpha=.25)
    axes[0].set_ylabel('Local LOO accuracy (%)')
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def reference_vit(root, name, pet_root=None):
    row = endpoint(root, name)
    if pet_root:
        pet = read(pet_root/name/'results.json')
        if pet:
            row['pet'] = {layer: value['test'] for layer, value in pet.items()}
    return row


def cnn_reference(name, spec, external, dense):
    root, native, alternative = spec
    row = dict(readouts={}, external={}, local_rgb={}, pet={})
    for kind in (native, alternative):
        data = read(root/'conditions'/f'{name}__{kind}'/'results.json')
        sem = data['semantic']
        cls = sem['classification']
        row['readouts'][kind] = dict(five_fold=cls['accuracy'], macro=cls['macro_accuracy'],
            loo=cls['official_local_loo_accuracy'], fewshot5=sem['fewshot']['5']['accuracy']['mean'],
            retrieval=sem['retrieval_map'], ari=sem['clustering_ari'], nmi=sem['clustering_nmi'],
            global_rgb=data['appearance']['test']['r2'])
    for item in external:
        if item['model'] == name:
            row['external'][item['readout']+'-'+item['task']] = dict(accuracy=item['test_accuracy'])
    for item in dense:
        if item['model'] == name:
            row['local_rgb'][item['layer']] = item['appearance']['r2']
            row['pet'][item['layer']] = item['pet']
    return row


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use Slurm')
    series = curves()
    curve_plot(series)
    results = {name: reference_vit(ROOT/'downstream', name) for name in ARMS}
    results.update({name: reference_vit(CNN_ROOT/'patrick', name) for name in PATRICK})
    results.update({name: reference_vit(PRIOR_VIT/'downstream', name, PRIOR_VIT/'pet') for name in PREVIOUS})
    external = read(HISTORY/'external/final_external_matrix.json')
    dense = read(HISTORY/'dense_matrix.json')
    results.update({name: cnn_reference(name, specs, external, dense) for name, specs in CNN.items()})
    atomic_json(ROOT/'comparison.json', dict(curves=series, endpoints=results,
        preflights={name: read(ROOT/name/'preflight-status.json') for name in ARMS},
        resources={name: read(ROOT/name/'history.json') for name in ARMS},
        resnet18_milestones=[read(path) for path in sorted((ROOT/'resnet18-milestones').glob('epoch*/readouts.json'))]))
    lines = ['# ViT LeJEPA augmentation transfer', '',
             'All new ViTs train on the 400-epoch recipe derived from Patrick’s verified control arguments. '
             'The native readout is patch mean. The two multicrop arms are recipe comparisons. '
             'The comparison JSON retains model identities, per-domain probes, diagnostics, '
             'transformation-specific correspondence, external endpoints and training resources.', '',
             '![Local LOO curves](learning-curves.png)', '',
             'Historical Patrick LOO comes from the training log. Times reflect the hardware and '
             'timing boundaries of each original run. Step counts include any AMP-overflow skips, '
             'which are tracked separately for the new runs.', '',
             '| Encoder | Readout | Five-fold | Macro | LOO | 5-shot | Retrieval mAP | ARI / NMI |',
             '|---|---|---:|---:|---:|---:|---:|---:|']
    for name, row in results.items():
        if not row['readouts']:
            lines.append(f'| {name} | pending | | | | | | |')
        for kind, r in row['readouts'].items():
            lines.append(f"| {name} | {kind} | {pct(r['five_fold'])} | {pct(r['macro'])} | {pct(r['loo'])} | "
                         f"{pct(r['fewshot5'])} | {r['retrieval']:.3f} | {r['ari']:.3f} / {r['nmi']:.3f} |")
    lines += ['', '## External test and dense probes', '',
              'Readout export selection uses challenge five-fold only. External test endpoints are reported separately.', '',
              '| Encoder / native readout | DTD mean | CIFAR-100 | Pet mid | Pet final | Final local color R² |',
              '|---|---:|---:|---:|---:|---:|']
    for name, row in results.items():
        native = 'cls' if name in PREVIOUS else (CNN[name][1] if name in CNN else 'gap')
        ext = row['external']
        dtd = [r['accuracy'] for k, r in ext.items() if k.startswith(native+'-dtd')]
        cifar = next((r['accuracy'] for k, r in ext.items() if k.startswith(native+'-cifar100')), None)
        color = row['local_rgb'].get('final')
        lines.append(f"| {name} / {native} | {pct(mean(dtd) if dtd else None)} | {pct(cifar)} | "
                     f"{pct(row['pet'].get('mid', {}).get('miou'))} | {pct(row['pet'].get('final', {}).get('miou'))} | "
                     f"{'pending' if color is None else f'{color:.3f}'} |")
    lines += ['', 'See [the full comparison](comparison.json) for the remaining readouts and diagnostics.']
    (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
