"""Partition single-view class-energy tables and summarize cached perturbation pairs."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..cnn_round.handoff import DOMAINS
from .report import write_csv

AUGMENTATIONS = Path('experiment_outputs/augmentation-study/seed42-200-diversity-retry')


def partition(rows):
    """Split pooled between-class scatter using the within-domain scatters."""
    blocks = defaultdict(dict)
    for row in rows:
        key = row['name'], row['readout'], row['epoch']
        domain = row['domain']
        if domain in blocks[key]:
            raise ValueError(f'Duplicate domain {domain} for {key}')
        blocks[key][domain] = row
    for (name, readout, epoch), group in blocks.items():
        pooled = group['all']
        size = int(pooled['samples'])
        domains = [group[domain] for domain in DOMAINS]
        if sum(int(row['samples']) for row in domains) != size:
            raise ValueError(f'Incomplete domain coverage for {name}/{readout}/{epoch}')

        def weighted(field):
            return math.fsum(int(row['samples']) * float(row[field]) for row in domains) / size

        total = float(pooled['centered_energy'])
        classes = weighted('between_energy')
        images = weighted('within_energy')
        domain = float(pooled['between_energy']) - classes
        if domain < -1e-12 * total or not math.isclose(images, float(pooled['within_energy']),
                                                        rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f'Inconsistent class partition for {name}/{readout}/{epoch}')
        domain = max(domain, 0.)
        if not math.isclose(domain + classes + images, total, rel_tol=1e-12, abs_tol=1e-14):
            raise ValueError(f'Energy identity failed for {name}/{readout}/{epoch}')
        yield dict(name=name, readout=readout, epoch=epoch, samples=size, dimensions=pooled['dimensions'],
                   single_view_centered_energy=total,
                   between_domain_energy=domain, between_class_within_domain_energy=classes,
                   between_image_within_class_energy=images, between_view_within_image_energy=None,
                   between_domain_fraction=domain / total if total else None,
                   between_class_within_domain_fraction=classes / total if total else None,
                   between_image_within_class_fraction=images / total if total else None)


def controlled_pairs(root):
    """Recover two-view within-image energy from cached base-to-transform distances."""
    for path in sorted(root.glob('*/epoch*/invariance/invariance.npz')):
        with np.load(path) as bank:
            scale = np.maximum(np.linalg.norm(bank['base'].astype(np.float64), axis=1), 1e-12)
            if bank['row_ids'].shape != scale.shape:
                raise ValueError(f'Image alignment mismatch in {path}')
            for key in sorted(name for name in bank.files if name.endswith('_relative_l2')):
                distance = scale * bank[key]
                if distance.shape != scale.shape or not np.isfinite(distance).all():
                    raise ValueError(f'Invalid pair distances in {path}/{key}')
                yield dict(arm=path.parents[2].name, epoch=int(path.parents[1].name.removeprefix('epoch')),
                           transform=key.removesuffix('_relative_l2'), images=len(distance),
                           within_image_pair_energy=float(np.mean(np.square(distance)) / 4),
                           source=str(path))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('directory', type=Path, help='Directory containing class-energy.csv')
    args = parser.parse_args()
    with (args.directory/'class-energy.csv').open() as stream:
        partitions = list(partition(csv.DictReader(stream)))
    write_csv(args.directory/'hierarchical-energy.csv', partitions)
    pairs = list(controlled_pairs(AUGMENTATIONS))
    if pairs:
        write_csv(args.directory/'controlled-view-pairs.csv', pairs)
    print(f'{len(partitions)} cached hierarchies and {len(pairs)} controlled perturbation rows')


if __name__ == '__main__':
    main()
