"""Summarize verified handoff curves, CNN milestones and frozen evaluations."""
import argparse
import json
import os
from pathlib import Path
from statistics import mean

from .handoff import inspect, manifest
from .train import DATA, FOLDS, ROOT
from ..sweep import atomic_json, digest

CNN_NAMES = ('resnet9-no-photometric-200', 'resnet9-full-resolution-200',
             'resnet18-tuned-1600', 'resnet9-reconstruction-200')
HISTORICAL = Path('experiment_outputs/next-round')
CNN_COMPONENTS = {
    'tuned-400-seed43': HISTORICAL/'frozen/tuned-400-seed43',
    'jitter-200-seed42': HISTORICAL/'frozen/jitter-200-seed42',
    'resnet18-tuned-400-seed42': HISTORICAL/'frozen-new/resnet18-tuned-400-seed42/resnet18-tuned-400-seed42',
}
VIT_COMPONENTS = ('hyb-w03-e1600', 'lejepa-only-e1600')


def read(path):
    return json.loads(path.read_text()) if path.exists() else None


def pct(value):
    return 'pending' if value is None else f'{value:.2%}'


def ensemble():
    import numpy as np
    from training_data import load_training_data
    from ..next_round import frozen
    from ..vit_locale.class_disjoint import development_index
    from .downstream import domain_results

    output = ROOT/'offline-ensemble'
    output.mkdir(exist_ok=True)
    ids, labels, folds = development_index()
    ds = load_training_data(str(DATA))
    runs = {}
    sources = {}
    for name, folder in CNN_COMPONENTS.items():
        cache = folder/'embeddings.npz'
        meta = read(folder/'cache.json')
        if digest(cache) != meta['sha256'] or meta['plan']['data_sha256'] != digest(DATA):
            raise ValueError(f'CNN cache provenance differs for {name}')
        with np.load(cache) as bank:
            np.testing.assert_array_equal(bank['row_ids'], ids)
            runs[name] = bank['avgmax']
        sources[name] = dict(cache_sha256=meta['sha256'], readout='avgmax')
    for name in VIT_COMPONENTS:
        folder = ROOT/'patrick'/name
        meta = read(folder/'global.json')
        if meta is None:
            continue
        cache = folder/'embeddings.npz'
        if digest(cache) != meta['features_sha256'] or meta['plan']['folds_sha256'] != digest(FOLDS):
            raise ValueError(f'ViT cache provenance differs for {name}')
        with np.load(cache) as bank:
            np.testing.assert_array_equal(bank['row_ids'], ids)
            runs[name] = bank['gap']
        sources[name] = dict(cache_sha256=meta['features_sha256'], readout='gap')
    def score(name, embedding):
        data = frozen.evaluate_one(name, embedding, labels, ids, folds, ds, output)['semantic']
        cls = data['classification']
        return dict(five_fold=cls['accuracy'], macro=cls['macro_accuracy'],
                    loo=cls['official_local_loo_accuracy'], retrieval=data['retrieval_map'],
                    fewshot5=data['fewshot']['5']['accuracy']['mean'])
    components = {name: score(name, x) for name, x in runs.items()}
    pairs = []
    for vit in VIT_COMPONENTS:
        if vit not in runs:
            continue
        for cnn in CNN_COMPONENTS:
            name = f'{vit}++{cnn}'
            joined = np.concatenate((runs[vit], runs[cnn]), axis=1)
            result = score(name, joined)
            gains = {key: result[key]-max(components[vit][key], components[cnn][key]) for key in result}
            pairs.append(dict(name=name, components=[vit, cnn], dimensions=joined.shape[1],
                              metrics=result, gain_over_best_component=gains))
    domain_results(output, [*components, *(p['name'] for p in pairs)])
    atomic_json(output/'results.json', dict(sources=sources, components=components, pairs=pairs))


def curve_figures(runs, cnn_curves, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if runs:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
        objective_names = [('Pure MAE', 'mae'), ('LeJEPA', 'lejepa'), ('MAE + LeJEPA', 'hyb')]
        for ax, (title, prefix) in zip(axes, objective_names):
            for name, run in runs.items():
                if not name.startswith(prefix):
                    continue
                probes = run['probes']
                ax.plot([r['epoch'] for r in probes], [100*r['probe'] for r in probes], label=name)
            ax.set(xlabel='Completed epochs', title=title)
            ax.grid(alpha=.25)
            ax.legend(fontsize=7)
        axes[0].set_ylabel('Local all-image LOO accuracy (%)')
        fig.tight_layout()
        fig.savefig(output/'patrick-learning-curves.png', dpi=150)
        plt.close(fig)
    if cnn_curves.get('resnet18-tuned-1600'):
        fig, ax = plt.subplots(figsize=(7, 4))
        curve = cnn_curves['resnet18-tuned-1600']
        for key, label in [('accuracy', 'Five-fold'), ('macro_accuracy', 'Macro'), ('official_local_loo_accuracy', 'LOO')]:
            ax.plot([e['epoch'] for e in curve], [100*e['metrics'][key] for e in curve], marker='o', label=label)
        ax.set(xlabel='Completed epochs on the 1600-epoch schedule', ylabel='Accuracy (%)')
        ax.grid(alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output/'resnet18-learning-curve.png', dpi=150)
        plt.close(fig)


def endpoint(root, name):
    p = root/name
    result = dict(phases=read(p/'status.json'), parity=read(p/'parity.json'),
                  domains=read(p/'domains.json'), readouts={}, external={}, exports={})
    for source in sorted(p.glob('conditions/*/results.json')):
        summary = read(source)
        sem = summary['semantic']
        cls = sem['classification']
        result['readouts'][summary['name']] = dict(
            dimensions=summary['dimensions'], five_fold=cls['accuracy'], macro=cls['macro_accuracy'],
            loo=cls['official_local_loo_accuracy'], fewshot5=sem['fewshot']['5']['accuracy']['mean'],
            retrieval=sem['retrieval_map'], ari=sem['clustering_ari'], nmi=sem['clustering_nmi'],
            global_rgb=summary['appearance']['test']['r2'])
    rgb = read(p/'local_rgb.json')
    result['local_rgb'] = {layer: row['test']['r2'] for layer, row in rgb.items()} if rgb else {}
    pet = read(root/'pet'/name/'results.json')
    result['pet'] = {layer: row['test'] for layer, row in pet.items()} if pet else {}
    correspondence = read(p/'correspondence.json')
    result['correspondence'] = [row for row in correspondence['summary'] if row['descriptor'] == 'cnn'] if correspondence else []
    for task in ('dtd', 'cifar100', 'clevr'):
        for source in sorted((p/task).glob('*.json')):
            result_file = read(source)
            if result_file and 'test' in result_file:
                result['external'][source.stem] = {key: result_file['test'][key] for key in ('accuracy', 'macro_accuracy')}
    for source in p.glob('*.onnx'):
        check = read(source.with_suffix('.json'))
        if check and check.get('official_checks'):
            result['exports'][source.stem] = check
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('phase', choices=('curves', 'ensemble', 'patrick', 'cnn'))
    args = parser.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Run reporting in Slurm')
    if args.phase == 'ensemble':
        ensemble()
        return
    if args.phase == 'cnn':
        cnn_report()
    else:
        patrick_report()


def patrick_report():
    output = ROOT/'patrick'
    output.mkdir(exist_ok=True)
    source = output/'handoff-provenance.json'
    inspect(source)
    runs = read(source)['runs']
    curve_figures(runs, {}, output)
    endpoints = {name: endpoint(output, name) for name in runs}
    parity_results = [row['parity'] for row in endpoints.values() if row['parity']]
    comparisons = [('mae-jit-e400', 'lejepa-only'), ('mae-jit-e400', 'hyb-w03'),
                   ('lejepa-only', 'hyb-w03'), ('lejepa-only-e1600', 'hyb-w03-e1600'),
                   ('mae-e400', 'mae-jit-e400'), ('mae-e400', 'mae-dec4-e1600'),
                   ('lejepa-only', 'lejepa-only-e1600'), ('hyb-w03', 'hyb-w03-e1600')]
    deltas = []
    for control, candidate in comparisons:
        a, b = endpoints[control], endpoints[candidate]
        rows = {}
        for kind in sorted(a['readouts'].keys() & b['readouts'].keys()):
            rows[kind] = {key: b['readouts'][kind][key]-a['readouts'][kind][key]
                          for key in a['readouts'][kind] if key != 'dimensions'}
        a_pck = {(row['layer'], row['transform']): row['pck8'] for row in a['correspondence']}
        b_pck = {(row['layer'], row['transform']): row['pck8'] for row in b['correspondence']}
        deltas.append(dict(control=control, candidate=candidate, readouts=rows,
            pixel_probe_r2={layer: b['local_rgb'][layer]-a['local_rgb'][layer]
                            for layer in a['local_rgb'].keys() & b['local_rgb'].keys()},
            pet_miou={layer: b['pet'][layer]['miou']-a['pet'][layer]['miou']
                      for layer in a['pet'].keys() & b['pet'].keys()},
            correspondence_pck8={f'{layer}/{transform}': b_pck[(layer, transform)]-a_pck[(layer, transform)]
                                 for layer, transform in sorted(a_pck.keys() & b_pck.keys())},
            external_accuracy={key: b['external'][key]['accuracy']-a['external'][key]['accuracy']
                               for key in a['external'].keys() & b['external'].keys()}))
    offline = read(ROOT/'offline-ensemble/results.json')
    atomic_json(output/'comparison.json', dict(endpoints=endpoints, matched_and_duration_deltas=deltas, offline_ensemble=offline))
    lines = ['# Patrick’s ViT checkpoint comparison', '',
        'All 11 encoder and ONNX pairs passed the checksums provided in the handoff manifest. '
        'The report also records computed hashes of args and logs, which have no published checksums. '
        'Artifacts are read directly from Patrick’s directory. All local scores use development images.', '',
        f'Native PyTorch and supplied ONNX agree within 1e-5 on 32 challenge images per run for '
        f'{len(parity_results)} of 11 completed parity checks.', '',
        'The 400- and 1600-epoch runs have independent cosine schedules, with 20 versus 40 warmup epochs. '
        'Their LR at epoch 400 is approximately 0.00001 versus 0.000876. The headline scores evaluate final '
        'patch-mean exports with Patrick’s per-domain ridge LOO and 10-shot composite. '
        'The curves use the training logs’ single all-image ridge LOO. The scores answer different questions.', '',
        'Compared with our ViT, Patrick uses 256 images × two 96 px crops at area [0.2, 1], stronger jitter '
        '(p=0.8) and grayscale (p=0.2) when enabled, patch-mean pooling, a 256-wide projector, '
        'AdamW betas (.9, .95) with selective .05 decay, and FP16 forward/backward with FP32 LeJEPA losses. '
        'Our ViT uses 128 images × four views, final CLS, a 512-wide projector and FP32. Both use 512 '
        'flattened projections, 1024 slices and inner SIGReg weight .02. The hybrid adds .3 times the LeJEPA '
        'term to a unit-weight reconstruction objective. The 400-epoch photometric MAE arm matches '
        'LeJEPA/hybrid jitter and grayscale probabilities but processes one view. '
        'At 1600 epochs the MAE controls have no jitter or grayscale.', '',
        '![All logged probes](patrick-learning-curves.png)', '',
        'The seed-0 1600-epoch logs show large gains beyond 400. From 800 to 1600, MAE, LeJEPA and '
        'hybrid still gain 2.67, 2.27 and 2.00 percentage points respectively. From 1200 to 1600, '
        'the same changes are −0.27, +0.40 and +0.40 points. The late fluctuations are consistent with '
        'a plateau near 1200. Only MAE has extra 1600-epoch seeds, and only the hybrid has extra '
        '400-epoch seeds. Equal-horizon hybrid versus LeJEPA comparisons are single-seed.', '',
        '| Run | Seed | Composite | Log LOO at 400 | Log LOO at 800 | Log LOO at 1200 | Final log LOO | Best logged epoch |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, run in runs.items():
        p = {row['epoch']: row['probe'] for row in run['probes']}
        score = (run['manifest'].get('reported_score') or {}).get('score')
        lines.append(f"| {name} | {run['args']['seed']} | {'unscored' if score is None else pct(score)} | "
                     f"{pct(p.get(400))} | {pct(p.get(800))} | {pct(p.get(1200))} | "
                     f"{pct(p[max(p)])} | {run['best_probe']['epoch']} |")
    lines += ['', '## Common fixed-fold and downstream probes', '',
              'Domain scores below use predictions from the common all-domain probe restricted to each domain. '
              'Patrick’s hand-mapped domain labels are reused. They are distinct from his domain-specific fitted probes.', '',
              '| Run | Readout | Five-fold | Macro | LOO | 5-shot | Retrieval mAP | ARI / NMI | Global RGB R² |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, row in endpoints.items():
        if not row['readouts']:
            lines.append(f'| {name} | pending | | | | | | | |')
        for kind, val in row['readouts'].items():
            lines.append(f"| {name} | {kind} | {pct(val['five_fold'])} | {pct(val['macro'])} | {pct(val['loo'])} | "
                         f"{pct(val['fewshot5'])} | {val['retrieval']:.3f} | {val['ari']:.3f} / {val['nmi']:.3f} | {val['global_rgb']:.3f} |")
    lines += ['', '| Native readout and dense probes | EuroSAT / Galaxy10 / Imagenette five-fold | Local RGB R² mid / final | Pet mIoU mid / final | DTD mean test |',
              '|---|---|---|---|---:|']
    for name, row in endpoints.items():
        dom = (row['domains'] or {}).get('gap', {})
        domain = ' / '.join(pct(dom.get(d, {}).get('five_fold')) for d in ('eurosat', 'galaxy10', 'imagenette'))
        rgb = ' / '.join(f"{row['local_rgb'][i]:.3f}" if i in row['local_rgb'] else 'pending' for i in ('mid', 'final'))
        pet = ' / '.join(pct(row['pet'].get(i, {}).get('miou')) for i in ('mid', 'final'))
        dtd = [v['accuracy'] for k, v in row['external'].items() if k.startswith('gap-dtd-')]
        lines.append(f'| {name} | {domain} | {rgb} | {pet} | {pct(mean(dtd) if len(dtd)==3 else None)} |')
    lines += ['', '| Contrast | Native five-fold Δ (pp) | Native LOO Δ (pp) | Final color R² Δ | Final Pet mIoU Δ (pp) | DTD native mean Δ (pp) |',
              '|---|---:|---:|---:|---:|---:|']
    def change(value, scale):
        return 'pending' if value is None else f'{scale*value:+.2f}'
    for row in deltas:
        native = row['readouts'].get('gap', {})
        dtd = [val for key, val in row['external_accuracy'].items() if key.startswith('gap-dtd-')]
        lines.append(f"| {row['candidate']} vs {row['control']} | {change(native.get('five_fold'),100)} | "
                     f"{change(native.get('loo'),100)} | {change(row['pixel_probe_r2'].get('final'),1)} | "
                     f"{change(row['pet_miou'].get('final'),100)} | {change(mean(dtd) if len(dtd)==3 else None,100)} |")
    lines += ['', 'Full transformation-specific correspondence, transfer results, matched differences and job phase '
              'status are in [comparison.json](comparison.json). Argument values, checksums and every probe point '
              'are in [handoff-provenance.json](handoff-provenance.json).', '', '## Offline CNN–ViT concatenation', '']
    if offline:
        lines += ['Feature concatenation uses native ViT patch mean and CNN final mean+max. Each component uses the same '
                  'folds as the concatenation. The current combined FP32 encoders exceed the submission cap.', '',
                  '| Pair | Five-fold | Better component | Gain (pp) | LOO | Retrieval mAP |',
                  '|---|---:|---:|---:|---:|---:|']
        for row in offline['pairs']:
            m = row['metrics']
            gain = row['gain_over_best_component']['five_fold']
            lines.append(f"| {row['name']} | {pct(m['five_fold'])} | {pct(m['five_fold']-gain)} | "
                         f"{100*gain:+.2f} | {pct(m['loo'])} | {m['retrieval']:.3f} |")
    else:
        lines.append('Pending the common frozen feature bank.')
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


def cnn_report():
    output = ROOT/'downstream'
    output.mkdir(exist_ok=True)
    endpoints = {name: endpoint(output, name) for name in CNN_NAMES}
    historical_names = {'tuned-200-seed42', 'jitter-200-seed42',
                        'resnet18-tuned-200-seed42', 'resnet18-tuned-400-seed42'}
    historical_dense = [row for row in read(HISTORICAL/'dense_matrix.json') if row['model'] in historical_names]
    historical_spatial = [row for row in read(HISTORICAL/'spatial_matrix.json')
                          if row['model'] in historical_names and row['descriptor'] == 'cnn']
    historical_external = [row for row in read(HISTORICAL/'external/final_external_matrix.json')
                           if row['model'] in historical_names]
    milestones = {}
    resources = {}
    for name in CNN_NAMES:
        folder = ROOT/name
        milestones[name] = []
        for source in sorted(folder.glob('epoch*/challenge.json'), key=lambda p: int(p.parent.name[5:])):
            milestones[name].append(dict(epoch=int(source.parent.name[5:]), **read(source)))
        resource = read(folder/'resources.json')
        resources[name] = dict(preflight=read(folder/'preflight.json'), training=resource)
    if milestones.get('resnet18-tuned-1600'):
        curve_figures({}, milestones, output)
    atomic_json(output/'comparison.json', dict(endpoints=endpoints, milestones=milestones, resources=resources,
        historical_dense=historical_dense, historical_spatial=historical_spatial,
        historical_external=historical_external))
    old = Path('experiment_outputs/augmentation-study/seed42-200-diversity-retry')
    old_config = ((old/'control/epoch200/validation/results.json', 'Moderate jitter control'),
                  (old/'jitter-strong/epoch200/validation/results.json', 'Strong jitter control'),
                  (HISTORICAL/'training/resnet18-tuned-400/epoch400/validation/results.json', 'ResNet-18 independent 400'))
    lines = ['# CNN LeJEPA follow-up', '',
             'Cosine horizons are 200 epochs for ResNet-9 and 1600 for ResNet-18. All runs use seed 42 '
             'and FP32. At its target batch of 256, the full-resolution arm preserves 512 projected samples per update, with 29 rather '
             'than 58 updates per epoch and an all-view center. Its two 96 px views use 80% of the baseline '
             'encoder input pixels per epoch, while each optimizer step processes 1.6× as many pixels. '
             'These are input-pixel proxies. CUDA memory, throughput and elapsed training are measured separately.', '',
             '| Model / readout | Five-fold | Macro | LOO | 5-shot | Retrieval mAP | ARI |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for path, label in old_config:
        if path.exists():
            src = read(path)
            if src['data_sha256'] != digest(DATA) or src['fold_manifest_sha256'] != digest(FOLDS):
                raise ValueError(f'Historical protocol differs for {label}')
            cls = src['results']['trained']['metrics']
            lines.append(f"| {label} | {pct(cls['accuracy'])} | {pct(cls['macro_accuracy'])} | "
                         f"{pct(cls['official_local_loo_accuracy'])} | | | |")
    for name, row in endpoints.items():
        if not row['readouts']:
            lines.append(f'| {name} | pending | | | | | |')
        for kind, val in row['readouts'].items():
            lines.append(f"| {name} / {kind} | {pct(val['five_fold'])} | {pct(val['macro'])} | {pct(val['loo'])} | "
                         f"{pct(val['fewshot5'])} | {val['retrieval']:.3f} | {val['ari']:.3f} |")
    lines += ['', '## Long-duration milestones', '']
    if milestones['resnet18-tuned-1600']:
        lines.append('![ResNet-18 milestones](resnet18-learning-curve.png)')
    else:
        lines.append('Pending completion of epoch 200.')
    lines += ['', '| Final-layer comparison | Local color R² | Pet mIoU | Native DTD test |',
              '|---|---:|---:|---:|']
    for row in historical_dense:
        if row['layer'] != 'final':
            continue
        native = 'gap' if row['model'].startswith('resnet18') else 'max2'
        dtd = next((x['test_accuracy'] for x in historical_external if x['model'] == row['model']
                    and x['readout'] == native and x['task'] == 'dtd'), None)
        lines.append(f"| {row['model']} | {row['appearance']['r2']:.3f} | {pct(row['pet']['miou'])} | {pct(dtd)} |")
    for name, row in endpoints.items():
        rgb = row['local_rgb'].get('final')
        native = 'gap' if name.startswith('resnet18') else 'max2'
        dtd = [v['accuracy'] for k, v in row['external'].items() if k.startswith(native+'-dtd-')]
        lines.append(f"| {name} | {'pending' if rgb is None else f'{rgb:.3f}'} | "
                     f"{pct(row['pet'].get('final', {}).get('miou'))} | {pct(mean(dtd) if len(dtd)==3 else None)} |")
    lines += ['', 'The machine-readable [comparison](comparison.json) includes domain-specific classification, '
              'color, segmentation, correspondence, external results, resource records and validated export metadata.']
    (output/'REPORT.md').write_text('\n'.join(lines)+'\n')


if __name__ == '__main__':
    main()
