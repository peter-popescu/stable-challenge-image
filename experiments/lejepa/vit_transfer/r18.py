"""Evaluate available ResNet-18 archives without touching the live training state."""
import argparse
import json
import os

from .config import ROOT
from ..cnn_round.train import ROOT as CNN_ROOT
from ..sweep import atomic_json, digest

KINDS = ('gap', 'avgmax', 'avgmaxstd', 'all_means', 'last_two_avgmax', 'all_means_final_max')
# Best five-fold score from the independent 400-epoch ResNet-18 pooling study.
PROMISING = .7626666666666667
FINAL_EPOCHS = (1000, 1200, 1400, 1600)


def reference_candidate(root, data_hash, folds_hash):
    folder = root/'epoch800'
    baseline = json.loads((folder/'readouts.json').read_text())
    kind = baseline['best']
    artifact = folder/f'{kind}.onnx'
    validation = json.loads(artifact.with_suffix('.json').read_text())
    checkpoint = CNN_ROOT/'resnet18-tuned-1600/epoch800/encoder.ckpt'
    if (baseline['epoch'] != 800 or baseline['data_sha256'] != data_hash
            or baseline['folds_sha256'] != folds_hash or baseline['checkpoint_sha256'] != digest(checkpoint)
            or not validation['official_checks'] or validation['sha256'] != digest(artifact)):
        raise ValueError('The validated epoch-800 baseline no longer matches its recorded provenance')
    return dict(epoch=800, readout=kind, scores=baseline['scores'][kind], onnx_sha256=validation['sha256'])


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('epochs', nargs='*', type=int)
    parser.add_argument('--final', action='store_true', help='Compare the four final milestones to epoch 800')
    args = parser.parse_args()
    if args.final == bool(args.epochs):
        parser.error('Specify epochs or use --final')
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('Use Slurm')
    import numpy as np
    import torch
    from training_data import load_training_data
    from ..cross_validate import probe_embeddings
    from ..downstream.common import normalize, rgb_images
    from ..model import load_encoder
    from ..next_round.frozen_readouts import MultiReadout, readout_arrays, stage_maps
    from ..next_round.storage_guard import require_free_space
    from ..vit_locale.class_disjoint import DATA, FOLDS, development_index
    from .evaluate import validate_export

    ds = load_training_data(str(DATA))
    ids, labels, folds = development_index()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    torch.set_num_threads(4)
    root = ROOT/'resnet18-milestones'
    require_free_space(root)
    root.mkdir(parents=True, exist_ok=True)
    data_hash, folds_hash = digest(DATA), digest(FOLDS)
    baseline = reference_candidate(root, data_hash, folds_hash) if args.final else None
    comparison = dict(selection_metric='fixed_development_five_fold_accuracy', baseline=baseline, milestones={})
    failures = []
    for epoch in FINAL_EPOCHS if args.final else args.epochs:
        source = CNN_ROOT/'resnet18-tuned-1600'/f'epoch{epoch}'/'encoder.ckpt'
        result = root/f'epoch{epoch}'
        result.mkdir(exist_ok=True)
        state = torch.load(source, map_location='cpu', weights_only=False)
        if state['epoch'] != epoch-1 or state['hyper_parameters']['config']['epochs'] != 1600:
            raise ValueError(f'Unexpected ResNet-18 checkpoint epoch or schedule for {source}')
        del state
        model = load_encoder(source).to(device)
        values = {kind: [] for kind in KINDS}
        with torch.inference_mode():
            for rows in np.array_split(ids, 32):
                x = normalize(rgb_images(ds, rows).to(device))
                readouts = readout_arrays(stage_maps(model, x, 'resnet18'), 'resnet18')
                for kind in KINDS:
                    values[kind].append(readouts[kind].cpu().numpy())
        scores = {}
        for kind, arrays in values.items():
            metrics, *_ = probe_embeddings(np.concatenate(arrays), labels, folds)
            scores[kind] = {k: metrics[k] for k in ('accuracy', 'macro_accuracy', 'official_local_loo_accuracy')}
        best = max(scores, key=lambda kind: scores[kind]['accuracy'])
        record = dict(epoch=epoch, checkpoint_sha256=digest(source), data_sha256=data_hash,
                      folds_sha256=folds_hash, scores=scores, best=best)
        if baseline is None:
            record['promising_threshold'] = PROMISING
            candidates = [best] if scores[best]['accuracy'] >= PROMISING else []
        else:
            threshold = baseline['scores']['accuracy']
            record['delta_from_epoch800'] = {kind: values['accuracy']-threshold for kind, values in scores.items()}
            candidates = [kind for kind, delta in record['delta_from_epoch800'].items() if delta > 0]
            record.update(baseline=baseline, exports={})
        atomic_json(result/'readouts.json', record)
        print(epoch, json.dumps(scores), flush=True)
        for kind in candidates:
            path = result/f'{kind}.onnx'
            try:
                validate_export(MultiReadout(model, 'resnet18', kind), path)
            except Exception as error:
                if baseline is None:
                    raise
                failures.append(f'{epoch}/{kind}: {error}')
                record['exports'][kind] = dict(status='failed', error=str(error))
            else:
                if baseline is not None:
                    record['exports'][kind] = dict(status='validated', sha256=digest(path))
        if baseline is not None:
            atomic_json(result/'readouts.json', record)
            comparison['milestones'][epoch] = record
            atomic_json(root/'final-comparison.json', comparison)
    if failures:
        raise RuntimeError('ResNet-18 export validation failed for '+', '.join(failures))


if __name__ == '__main__':
    main()
