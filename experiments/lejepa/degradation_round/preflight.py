"""Validate the matched recipe and run the existing exact-batch GPU preflight."""
import argparse
import json
from pathlib import Path

from ..augmentation_policy import augmentation_metadata
from ..cnn_round.train import DATA, FOLDS, preflight
from ..next_round.storage_guard import require_free_space
from ..sweep import atomic_json, digest

CONTROL = Path('experiment_outputs/next-round/training/resnet18-tuned-400')


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()

    config = json.loads(args.config.read_text())
    control = json.loads((CONTROL / 'resolved.json').read_text())
    if config != dict(control['config'], degradation_probability=0.30):
        raise ValueError('The new training recipe must match the completed control plus degradation')
    data_hash, folds_hash = digest(DATA), digest(FOLDS)
    validation = json.loads((CONTROL / 'epoch400/validation/results.json').read_text())
    if validation['data_sha256'] != data_hash or validation['fold_manifest_sha256'] != folds_hash:
        raise ValueError('The evaluation data or folds differ from the completed control')
    storage = require_free_space(args.output)
    args.output.mkdir(parents=True)
    resolved = dict(config=config, augmentation=augmentation_metadata(config),
                    data_sha256=data_hash, folds_sha256=folds_hash, retain_every=100)
    atomic_json(args.output / 'launch-config.json', resolved)
    try:
        result = preflight(config, args.output)
    except Exception as error:
        atomic_json(args.output / 'preflight.json', dict(status='failed', error=repr(error)))
        raise
    atomic_json(args.output / 'preflight.json', dict(result, storage=storage, folds_sha256=folds_hash))


if __name__ == '__main__':
    main()
