"""Compare the long ViT run against Patrick's verified training logs."""
import json
import os

from ..cnn_round.handoff import manifest
from ..cnn_round.report import endpoint, pct, read
from ..sweep import atomic_json, digest
from .config import HANDOFF, LONG_ARM, LONG_ENDPOINTS, LONG_MILESTONES, ROOT
from .report import PATRICK, curve_plot


def reference_curves():
    entries = {entry['run']: entry for entry in manifest()['runs']}
    curves, sources = {}, {}
    for name in PATRICK:
        folder = HANDOFF/name
        hashes = {file: digest(folder/file) for file in ('args.json', 'log.jsonl')}
        if any(entries[name]['files'].get(file, sha) != sha for file, sha in hashes.items()):
            raise ValueError(f'Patrick’s handoff checksum changed for {name}')
        config = read(folder/'args.json')
        steps_per_epoch = 7500 // config['batch_size']
        log = [json.loads(line) for line in (folder/'log.jsonl').read_text().splitlines() if line.strip()]
        if [row['epoch'] for row in log] != list(range(1, config['epochs']+1)):
            raise ValueError(f'Incomplete training log for {name}')
        seconds, points = 0., []
        for row in log:
            seconds += row['sec']
            if 'probe' in row:
                points.append(dict(epoch=row['epoch'], steps=row['epoch']*steps_per_epoch,
                                   cumulative_training_seconds=seconds,
                                   scores={'gap': {'official_local_loo_accuracy': row['probe']}}))
        curves[f'Patrick {name}'] = points
        sources[name] = dict(sha256=hashes, attempted_steps_per_epoch=steps_per_epoch)
    return curves, sources


def main():
    if not os.environ.get('SLURM_JOB_ID'):
        raise RuntimeError('Use Slurm')
    output = ROOT/LONG_ARM
    output.mkdir(parents=True, exist_ok=True)
    curves, sources = reference_curves()
    curves[LONG_ARM] = [point for epoch in LONG_MILESTONES
                        if (point := read(output/f'epoch{epoch}'/'challenge.json'))]
    curve_plot(curves, output/'learning-curves.png')
    atomic_json(output/'learning-curves.json', dict(curves=curves, reference_sources=sources,
                step_basis='attempted optimizer steps', time_basis='summed per-epoch training time'))
    endpoints, external = {}, {}
    for epoch in LONG_ENDPOINTS:
        row = endpoint(ROOT/'downstream', f'{LONG_ARM}-epoch{epoch}')
        external[epoch] = {task: row.pop(task) for task in ('pet', 'external')}
        endpoints[epoch] = row
    atomic_json(output/'development-endpoints.json', endpoints)
    atomic_json(output/'external-test-endpoints.json', external)

    lines = [
        '# Strong-jitter multicrop ViT LeJEPA, 1600 epochs', '',
        '![Development LOO learning curves](learning-curves.png)', '',
        'The curves use attempted optimizer steps, including any AMP skips. The new run logs '
        'AMP skips separately. Cumulative training time sums each run’s logged epoch durations. '
        'Hardware and timing boundaries differ across runs.', '',
        '## Development milestones', '',
        '| Epoch | Attempted steps | Training hours | Patch mean five-fold | Mean/max/std five-fold |',
        '|---:|---:|---:|---:|---:|',
    ]
    for row in curves[LONG_ARM]:
        scores = row['scores']
        lines.append(f"| {row['epoch']} | {row['steps']} | {row['cumulative_training_seconds']/3600:.2f} | "
                     f"{pct(scores['gap']['accuracy'])} | {pct(scores['avgmaxstd']['accuracy'])} |")
    lines += ['', 'The [development endpoint results](development-endpoints.json) link readout scores '
              'to export validation records. Export selection uses development five-fold accuracy.',
              '', '## External test results', '',
              '[Oxford-IIIT Pet, DTD, CIFAR-100 and CLEVR test metrics](external-test-endpoints.json)']
    temporary = output/'REPORT.tmp'
    temporary.write_text('\n'.join(lines)+'\n')
    temporary.replace(output/'REPORT.md')


if __name__ == '__main__':
    main()
