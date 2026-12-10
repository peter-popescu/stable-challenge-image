"""Verify, prepare and report the matched post-deadline teacher comparison."""
import argparse
import csv
import importlib.metadata
import json
import os
from pathlib import Path
from statistics import median

from ..sweep import atomic_json, digest

TEACHER = 'fin-dl-s0'
HANDOFF = Path('/nbu/people/averma59/ssl-encoders-handoff')
ARCHIVE = Path('/nbu/people/ppopescu/stable-challenge-image-next-round/dec04')
INITIAL = ARCHIVE / 'baseline/retained-epoch-399-step-23200.ckpt'
SUBMISSION = Path('experiment_outputs/dec04-tta/distill-high/flip-raw.onnx')
SUBMISSION_HASH = 'cd419ee72623706e1c93e06d72394cd89414c7ed4ca12f5be4b029ebd70ce9d1'
ARCHITECTURE = dict(img_size=96, patch_size=8, embed_dim=192, depth=10, num_heads=3, num_classes=0)
HANDOFF_FILES = ('encoder.pt', 'model.onnx', 'model_zoom-flip.onnx', 'args.json', 'log.jsonl')
READOUT = 'last_two_avgmax'


def read_json(path):
    return json.loads(path.read_text())


def verify_file(path, expected):
    if digest(path) != expected:
        raise ValueError(f'SHA-256 mismatch for {path}')


def verify_handoff():
    folder = HANDOFF / TEACHER
    manifest = HANDOFF / 'manifest.json'
    entries = [row for row in read_json(manifest)['runs'] if row['run'] == TEACHER]
    if len(entries) != 1 or entries[0]['path'] != TEACHER:
        raise ValueError('Expected exactly one matching top-level handoff entry')
    entry = entries[0]
    handoff = read_json(folder / 'handoff.json')
    for key in ('run', 'seed', 'epochs', 'files', 'source_commit',
                'reported_score_zoom_flip', 'reported_shift_zoom_flip'):
        if entry[key] != handoff[key]:
            raise ValueError(f'Manifest and handoff disagree on {key}')
    if set(handoff['files']) != set(HANDOFF_FILES):
        raise ValueError('Unexpected hashed artifact set')
    for name, sha256 in handoff['files'].items():
        verify_file(folder / name, sha256)
    args = read_json(folder / 'args.json')
    expected_args = dict(epochs=1200, seed=0, patch_size=8, embed_dim=192,
                         depth=10, heads=3, pool='mean', feature_layers='')
    if any(args[key] != value for key, value in expected_args.items()):
        raise ValueError('Unexpected teacher arguments')
    if (entry['epochs'], entry['seed']) != (args['epochs'], args['seed']):
        raise ValueError('Teacher seed or duration disagrees with handoff')
    if any(handoff['architecture'][key] != value for key, value in ARCHITECTURE.items()):
        raise ValueError('Unexpected architecture metadata')
    epochs = [json.loads(line)['epoch'] for line in (folder / 'log.jsonl').read_text().splitlines()
              if line.strip()]
    if epochs != list(range(1, args['epochs'] + 1)):
        raise ValueError('Incomplete or unordered teacher training log')
    return dict(path=str(folder), manifest_sha256=digest(manifest),
                handoff_sha256=digest(folder / 'handoff.json'), metadata=handoff,
                args=args, verified_epochs=len(epochs))


def session(path):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])


def diagnostic_summary(rows, weight):
    result = {key: median(row[key] for row in rows) for key in rows[0]}
    result.update(
        cosine_similarity=1 - result['matching'],
        weighted_matching=weight * result['matching'],
        weighted_matching_over_ssl=median(weight * row['matching'] / row['ssl'] for row in rows),
        weighted_matching_grad_over_ssl=median(
            weight * row['matching_grad_norm'] / row['ssl_grad_norm'] for row in rows),
    )
    return result


def prepare(output):
    import numpy as np
    import torch
    from torch.nn import functional as F
    from training_data import load_training_data
    from ..cnn_round.handoff import load_encoder
    from ..vit_locale.class_disjoint import DATA, FOLDS, development_index
    from .distillation import TRAIN_IMAGES, TeacherViews, calibrate
    from .evaluate import image_batches

    record = verify_handoff()
    folder = Path(record['path'])
    checkpoint = folder / 'encoder.pt'
    old = read_json(ARCHIVE / 'distill-high/resolved.json')
    config = dict(old['config'])
    cache = output / 'teacher-targets.npy'
    config['teacher_cache'] = str(cache.resolve())
    verify_file(INITIAL, old['initialize']['sha256'])
    verify_file(DATA, old['data_sha256'])
    verify_file(FOLDS, read_json(ARCHIVE / 'eval-distill-high/plan.json')['folds_sha256'])
    verify_file(SUBMISSION, SUBMISSION_HASH)
    training_sources = ('main.py', 'model.py', 'resnet18.py', 'data.py', 'augmentation_policy.py',
                        'degradation.py', 'degradation_round/distillation.py')
    for name in training_sources:
        verify_file(Path(__file__).resolve().parents[1] / name,
                    digest(ARCHIVE / 'distill-high/source/lejepa' / name))
    packages = ('torch', 'torchvision', 'lightning', 'pytorch-lightning', 'stable-pretraining',
                'numpy', 'pillow', 'datasets', 'pyarrow', 'timm')
    versions = {name: importlib.metadata.version(name) for name in packages}
    archived_versions = {name.lower(): version for name, version in old['packages'].items()}
    if any(archived_versions.get(name) != version for name, version in versions.items()):
        raise ValueError(f'Current training dependencies differ from the archived run: {versions}')

    # The original adapter strictly checks the checkpoint configuration and loads all keys.
    teacher = load_encoder(dict(checkpoint=str(checkpoint))).requires_grad_(False)
    params = sum(p.numel() for p in teacher.parameters())
    if params != record['metadata']['architecture']['params']:
        raise ValueError(f'Unexpected teacher parameter count: {params}')
    ds = load_training_data(str(DATA)).select_columns(['image'])
    if len(ds) != TRAIN_IMAGES:
        raise ValueError('Expected the original 7,500 training rows')
    ids, _, _ = development_index()
    x = next(image_batches(ds, ids[np.linspace(0, len(ids) - 1, 8, dtype=int)])).cpu()
    with torch.inference_mode():
        native = teacher.pooled(x, ('gap',))['gap'].numpy()
    exported = session(folder / 'model.onnx').run(None, {'image': x.numpy()})[0]
    if native.shape != (len(x), 192) or exported.shape != (len(x), 1024):
        raise ValueError('Unexpected native readout width')
    if exported.dtype != np.float32 or np.count_nonzero(exported[:, 192:]):
        raise ValueError('Unexpected native ONNX output dtype or zero padding')
    np.testing.assert_allclose(exported[:, :192], native, atol=1e-5, rtol=0)
    record.update(checkpoint_architecture=ARCHITECTURE, parameter_count=params,
                  native_onnx_parity=dict(rows=len(x), max_abs_error=float(
                      np.abs(exported[:, :192] - native).max())),
                  training_versions=versions, gpu=torch.cuda.get_device_name())
    atomic_json(output / 'handoff-verification.json', record)
    print('Verified teacher handoff and native ONNX parity', flush=True)

    teacher.cuda()
    with torch.inference_mode():
        targets = torch.cat([F.normalize(teacher.pooled(batch, ('gap',))['gap'], dim=1).cpu()
                             for batch in image_batches(ds, np.arange(len(ds)))])
    temp = cache.with_suffix('.tmp.npy')
    np.save(temp, targets.numpy())
    temp.replace(cache)
    atomic_json(cache.with_suffix('.json'), dict(
        teacher=str(checkpoint), teacher_sha256=record['metadata']['files']['encoder.pt'],
        manifest_sha256=record['manifest_sha256'], data_sha256=old['data_sha256'],
        readout='L2-normalized final patch mean, single clean view, CLS excluded',
        rows=len(ds), order='source parquet order', targets_sha256=digest(cache)))
    TeacherViews(str(DATA), config, cache)
    del teacher
    torch.cuda.empty_cache()

    # Measure the same eight augmented batches as the original calibration.
    # Record magnitudes only. Training keeps the exact archived coefficient.
    rows = calibrate(config, INITIAL, cache)
    old_rows = read_json(ARCHIVE / 'teacher/calibration.json')['batches']
    weight = config['distillation_weight']
    atomic_json(output / 'initial-diagnostics.json', dict(
        fixed_coefficient=weight, batches_new_teacher=rows, batches_original_teacher=old_rows,
        new_teacher=diagnostic_summary(rows, weight), original_teacher=diagnostic_summary(old_rows, weight)))
    atomic_json(output / 'config.json', config)


def training_diagnostics(path, weight):
    with path.open(newline='') as stream:
        records = {int(row['epoch']) + 1: row for row in csv.DictReader(stream)
                   if row.get('distillation_epoch')}
    result = {}
    for epoch in (1, 25, 50, 75, 100):
        row = records[epoch]
        ssl, matching = float(row['loss_epoch']), float(row['distillation_epoch'])
        result[epoch] = dict(ssl=ssl, matching=matching, cosine_similarity=1 - matching,
                             weighted_matching=weight * matching,
                             weighted_matching_over_ssl=weight * matching / ssl,
                             total=float(row['total_loss_epoch']))
    return result


def finish(output):
    import numpy as np
    import torch
    from training_data import load_training_data
    from ..downstream.common import load
    from ..next_round.frozen_readouts import MultiReadout
    from ..vit_locale.class_disjoint import DATA, FOLDS, development_index
    from .candidates import evaluate, export_candidate
    from .evaluate import CORRUPTIONS, image_batches
    from .tta import Submission

    trained = output / 'training'
    checkpoint = (trained / 'checkpoints/last.ckpt').resolve(strict=True)
    if checkpoint.name != 'epoch=99-step=5800.ckpt':
        raise ValueError(f'Training did not reach the 100-epoch endpoint: {checkpoint}')
    old = read_json(ARCHIVE / 'distill-high/resolved.json')
    run = read_json(trained / 'resolved.json')
    if (run['config'] != dict(old['config'], teacher_cache=str((output / 'teacher-targets.npy').resolve()))
            or run['initialize']['sha256'] != old['initialize']['sha256']
            or run['data_sha256'] != old['data_sha256']):
        raise ValueError('Training recipe changed beyond the teacher cache')
    weight = run['config']['distillation_weight']
    diagnostics = {
        name: training_diagnostics(path / 'metrics/metrics.csv', weight)
        for name, path in {'hyb-w03-e1600': ARCHIVE / 'distill-high', TEACHER: trained}.items()
    }
    atomic_json(output / 'training-diagnostics.json', diagnostics)

    ds = load_training_data(str(DATA)).select_columns(['image'])
    ids, _, _ = development_index()
    samples = next(image_batches(ds, ids[:4])).cpu()
    archive_scores = {
        'initial': ARCHIVE / 'frozen-r18',
        'control': ARCHIVE / 'eval-distill-control',
        'hyb-w03-e1600': ARCHIVE / 'eval-distill-high',
    }
    rows, exports = {}, {}
    for name, cache_dir in (*archive_scores.items(), (TEACHER, None)):
        target = output / 'evaluation' / name
        target.mkdir(parents=True, exist_ok=True)
        if cache_dir is None:
            path = checkpoint
        else:
            archived = read_json(cache_dir / 'plan.json')
            path = INITIAL if name == 'initial' else Path(archived['checkpoint'])
            verify_file(path, archived['checkpoint_sha256'])
        plan = dict(checkpoint=str(path), checkpoint_sha256=digest(path), data_sha256=digest(DATA),
                    folds_sha256=digest(FOLDS), readout=READOUT, source_sha256=digest(__file__),
                    variants=['single', 'flip-raw'] if name in ('hyb-w03-e1600', TEACHER) else ['single'])
        plan_path = target / 'plan.json'
        if plan_path.exists() and read_json(plan_path) != plan:
            raise ValueError(f'Evaluation plan changed for {target}')
        atomic_json(plan_path, plan)
        model = MultiReadout(load(dict(checkpoint=str(path)), 'cuda'), 'resnet18', READOUT)
        flip = 'flip-raw' in plan['variants']

        def calculate(images, _):
            native = model(images)
            values = {'single': native}
            if flip:
                values['flip-raw'] = torch.stack((native, model(images.flip(-1)))).mean(0)
            return values

        scores = evaluate(target, ds, calculate, reuse=None)
        if cache_dir is not None:
            expected = read_json(cache_dir / 'scores.json')['readouts'][READOUT]
            compare_scores(scores['single'], expected)
        rows[name] = scores
        if name == 'hyb-w03-e1600':
            verify_file(SUBMISSION, SUBMISSION_HASH)
            sidecar = read_json(SUBMISSION.with_suffix('.json'))
            compare_scores(scores['flip-raw'], sidecar['scores'])
            verify_export(SUBMISSION, target, ids, samples, 'flip-raw')
        if name == TEACHER:
            model.cpu()
            for variant, recipe in [('single', 'original'), ('flip-raw', 'flip')]:
                export = export_candidate(
                    lambda _: Submission([model], READOUT, recipe, 'raw'),
                    variant, target, plan, scores[variant])
                export['real_images_max_abs_error'] = verify_export(
                    Path(export['path']), target, ids, samples, variant)
                exports[variant] = export
        del model
        print(f'Completed endpoint scores for {name}', flush=True)
        atomic_json(output / 'scores.json', rows)
    atomic_json(output / 'exports.json', exports)
    write_report(output, rows, diagnostics, exports, CORRUPTIONS)


def compare_scores(actual, archived):
    import numpy as np

    def values(row):
        return [row['loo'], row['five_fold']['accuracy'], row['corruption_mean'],
                *(row['corruptions'][key]['accuracy'] for key in sorted(row['corruptions']))]

    np.testing.assert_allclose(values(actual), values(archived), atol=1 / 750 + 1e-8, rtol=0)


def verify_export(path, target, ids, samples, variant):
    import numpy as np

    with np.load(target / 'features-clean.npz') as cache:
        np.testing.assert_array_equal(cache['row_ids'][:len(samples)], ids[:len(samples)])
        expected = cache[variant][:len(samples)]
    actual = session(path).run(None, {'image': samples.numpy()})[0]
    np.testing.assert_allclose(actual, expected, rtol=1e-3, atol=1e-4)
    return float(np.abs(actual - expected).max())


def write_report(output, rows, diagnostics, exports, corruptions):
    initial = read_json(output / 'initial-diagnostics.json')
    verification = read_json(output / 'handoff-verification.json')
    report = [
        '# Post-deadline teacher comparison', '',
        'This experiment is separate from the official December 4 submission.',
        f'Slurm job {os.environ["SLURM_JOB_ID"]} ran the original 100-epoch continuation on '
        f'{verification["gpu"]} from the archived 400-epoch degradation-trained R18, seed 42. '
        f'The coefficient stayed at {initial["fixed_coefficient"]}. The teacher cache used '
        'native single-view final patch means in parquet row order. The clean GAP probe at '
        'epochs 50 and 100 is recorded under `training/`.', '',
        'All endpoint rows use stages 3 and 4 mean/max pooling on the same 750 development '
        'images. Corruptions use clean-trained five-fold probes and the December 4 severities. '
        'The archived flip row uses the submitted checkpoint and recipe, with parity checked '
        'against the exact archived ONNX. Percentages below are local accuracies.', '',
        '| Student | View | LOO | Five-fold | Mean corruption |',
        '| --- | --- | ---: | ---: | ---: |',
    ]
    table = [(model, view, score) for model, variants in rows.items()
             for view, score in variants.items()]
    for model, view, score in table:
        report.append(f'| {model} | {view} | {score["loo"]:.2%} | '
                      f'{score["five_fold"]["accuracy"]:.2%} | {score["corruption_mean"]:.2%} |')
    report += ['', '| Student | View | ' + ' | '.join(
        f'{kind} {severity}' for kind, severities in corruptions.items()
        for severity in severities) + ' |', '| --- | --- |' + ' ---: |' * 8]
    cases = [f'{kind}_{i}' for kind, severities in corruptions.items()
             for i in range(1, len(severities) + 1)]
    for model, view, score in table:
        report.append(f'| {model} | {view} | ' + ' | '.join(
            f'{score["corruptions"][case]["accuracy"]:.2%}' for case in cases) + ' |')
    report += ['', 'The initialization diagnostics use eight augmented batches. Gradient norms '
                'are measured on the final residual stage.', '',
               '| Teacher | SSL | Cosine distance | Weighted distance / SSL | Weighted matching gradient / SSL gradient |',
               '| --- | ---: | ---: | ---: | ---: |']
    for name, label in [('original_teacher', 'hyb-w03-e1600'), ('new_teacher', TEACHER)]:
        stats = initial[name]
        report.append(f'| {label} | {stats["ssl"]:.5f} | {stats["matching"]:.5f} | '
                      f'{stats["weighted_matching_over_ssl"]:.2%} | '
                      f'{stats["weighted_matching_grad_over_ssl"]:.2%} |')
    report += ['', '| Teacher | Epoch | SSL | Cosine similarity | Weighted distance / SSL |',
               '| --- | ---: | ---: | ---: | ---: |']
    for name, epochs in diagnostics.items():
        for epoch, stats in epochs.items():
            report.append(f'| {name} | {epoch} | {stats["ssl"]:.5f} | '
                          f'{stats["cosine_similarity"]:.5f} | {stats["weighted_matching_over_ssl"]:.2%} |')
    report += ['', 'Both new ONNX files passed the official validator and numerical parity checks.', '']
    for variant, export in exports.items():
        path = Path(export['path']).resolve().relative_to(output.resolve())
        report.append(f'- [{variant}]({path}) · {export["bytes"] / 2**20:.2f} MiB · '
                      f'SHA-256 `{export["sha256"]}`')
    temp = output / 'REPORT.tmp'
    temp.write_text('\n'.join(report) + '\n')
    temp.replace(output / 'REPORT.md')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('phase', choices=('verify', 'prepare', 'finish'))
    parser.add_argument('output', type=Path, nargs='?')
    args = parser.parse_args()
    if args.phase == 'verify':
        result = verify_handoff()
        print(f'Verified all five artifacts, both manifests and {result["verified_epochs"]} epochs')
        return
    if not os.environ.get('SLURM_JOB_ID') or args.output is None:
        parser.error('Prepare and finish require a Slurm allocation and an output directory')
    import torch

    torch.set_num_threads(int(os.environ['SLURM_CPUS_PER_TASK']))
    (prepare if args.phase == 'prepare' else finish)(args.output)


if __name__ == '__main__':
    main()
