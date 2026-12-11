"""Tabulate untouched Pascal JSON outputs, without fitting or changing any scores."""
import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import mean


SHIFTS = ('noise-0.05', 'noise-0.10', 'blur-1', 'blur-2', 'lowres-48', 'lowres-32', 'jpeg-20')
EVALUATOR = 'b029ef19c123f6ff3a8aca855fcba0335ff6744e'
DATA = 'a5da94e1e90b6c62ce325706c8e9046bb3bd94231a621754d6eb76952fe367e4'

PAIRS = (
    ('LeJEPA matched degradation (GAP)', 'lejepa-clean-gap', 'lejepa-degraded-gap'),
    ('LeJEPA clean pooling', 'lejepa-clean-gap', 'lejepa-clean-multiscale'),
    ('LeJEPA multiscale degradation', 'lejepa-clean-multiscale', 'lejepa-degraded-multiscale'),
    ('LeJEPA degraded continuation', 'lejepa-degraded-multiscale', 'lejepa-continuation-multiscale'),
    ('LeJEPA distillation vs continuation', 'lejepa-continuation-multiscale', 'lejepa-final-single'),
    ('LeJEPA submitted raw flip', 'lejepa-final-single', 'lejepa-final-flip-raw'),
    ('LeJEPA teacher swap, single view', 'lejepa-final-single', 'lejepa-post-single'),
    ('LeJEPA teacher swap, raw flip', 'lejepa-final-flip-raw', 'lejepa-post-flip-raw'),
    ('LeJEPA newer student raw flip', 'lejepa-post-single', 'lejepa-post-flip-raw'),
    ('Patrick broader recipe (native)', 'mae-hyb1600-single', 'mae-fin-dl-single'),
    ('Patrick 1,600-epoch hybrid raw flip', 'mae-hyb1600-single', 'mae-hyb1600-flip-raw'),
    ('Patrick fin-dl-s0 raw flip', 'mae-fin-dl-single', 'mae-fin-dl-flip-raw'),
    ('Patrick fin-dl-s0 zoom/flip', 'mae-fin-dl-single', 'mae-fin-dl-zoom-flip'),
    ('Patrick fin-dl-s0 zoom over raw flip', 'mae-fin-dl-flip-raw', 'mae-fin-dl-zoom-flip'),
    ('Patrick 1,600-epoch hybrid pooling', 'mae-hyb1600-single', 'mae-hyb1600-avgmaxstd'),
)


def read_records(output):
    manifest = Path(__file__).with_name('models.tsv')
    with manifest.open() as file:
        models = list(csv.DictReader(file, delimiter='\t'))
    records = {}
    for row in models:
        name = row['id']
        directory = output / 'scores'
        score = directory / f'{name}.json'
        fingerprint = directory / f'{name}.sha256'
        if not score.is_file() or not fingerprint.is_file():
            continue
        version, digest, data = fingerprint.read_text().split()
        if not (version == EVALUATOR and data == DATA and (row['sha256'] in (digest, 'derived'))):
            raise ValueError(f'Unexpected fingerprint for {name}')
        (path, result), = json.loads(score.read_text()).items()
        clean = result['clean']['score']
        shift = result['mean']
        if not isclose(mean(result[s]['score'] for s in SHIFTS), shift):
            raise ValueError(f'Invalid seven-shift mean for {name}')
        records[name] = dict(path=path, sha256=digest, clean=clean, shift=shift, drop=(clean-shift)/clean,
                             result=result)
    return records, [row['id'] for row in models if row['id'] not in records]


def write_csv(path, fields, rows):
    with path.open('w', newline='') as file:
        writer = csv.writer(file, lineterminator='\n')
        writer.writerow(fields)
        writer.writerows(rows)


def pct(value):
    return round(value * 100, 6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='Cluster output directory')
    parser.add_argument('destination', type=Path, help='Small result directory for Git')
    parser.add_argument('--job-id', help='Optional Slurm job ID to label the new scores')
    parser.add_argument('--partial', action='store_true', help='Summarize completed records only')
    args = parser.parse_args()
    records, missing = read_records(args.output)
    if missing and not args.partial:
        raise SystemExit(f'Missing required results: {", ".join(missing)}')
    args.destination.mkdir(parents=True, exist_ok=True)
    metadata = (args.output / 'software.json').read_text()
    # Some dependency imports logged to stdout in the original allocation.
    software = json.loads(metadata[metadata.index('{'):])
    raw = {'evaluator_commit': EVALUATOR, 'data_sha256': DATA, 'software': software, 'slurm_job_id': args.job_id, 'missing': missing,
        'models': {k: {x: row[x] for x in ('path', 'sha256', 'result')} for k, row in records.items()}}
    (args.destination / 'scores.json').write_text(json.dumps(raw, indent=2) + '\n')
    write_csv(args.destination / 'scores.csv',
              ['model', 'C_pct', 'S_pct', 'relative_drop_pct', *[s + '_pct' for s in SHIFTS]],
              [[name, *[pct(row[k]) for k in ('clean', 'shift', 'drop')],
                *[pct(row['result'][s]['score']) for s in SHIFTS]] for name, row in records.items()])

    def components():
        for name, row in records.items():
            for condition in ('clean', *SHIFTS):
                split = row['result'][condition]
                yield [name, condition, 'macro over domains', pct(split['score']),
                       pct(split['in_domain']), pct(split['few_shot'])]
                for domain, results in split['per_domain'].items():
                    yield [name, condition, domain, '',
                           pct(results['in_domain']), pct(results['few_shot'])]
            yield [name, 'seven-shift mean', 'macro over domains', pct(row['shift']),
                   *[pct(mean(row['result'][s][part] for s in SHIFTS))
                     for part in ('in_domain', 'few_shot')]]
            for domain in row['result']['clean']['per_domain']:
                yield [name, 'seven-shift mean', domain, '',
                       *[pct(mean(row['result'][s]['per_domain'][domain][part] for s in SHIFTS))
                         for part in ('in_domain', 'few_shot')]]

    write_csv(args.destination / 'components.csv',
              ['model', 'condition', 'domain', 'C_style_pct', 'domain_LOO_pct', '10shot_pct'],
              components())
    write_csv(args.destination / 'deltas.csv',
              ['comparison', 'before', 'after', 'delta_C_pp', 'delta_S_pp',
               'delta_relative_drop_pp', *['delta_' + s + '_pp' for s in SHIFTS]],
              [[title, a, b, *[pct(records[b][k] - records[a][k]) for k in ('clean', 'shift', 'drop')],
                *[pct(records[b]['result'][s]['score'] - records[a]['result'][s]['score']) for s in SHIFTS]]
               for title, a, b in PAIRS if a in records and b in records])
    swav_file = Path(__file__).with_name('evidence') / 'swav-paired.json'
    swav = json.loads(swav_file.read_text())
    swav_rows = []
    for role in ('baseline', 'degradation_0.3'):
        row = swav[role]
        c, shift = row['clean'], row['mean']
        swav_rows.append(['SwAV', 'matched degradation (5 paired seeds)', row['model'],
                          pct(c), pct(shift), pct((c-shift)/c), 'published rounded means'])
    selected = [('LeJEPA', 'matched degradation (seed 42)', 'lejepa-clean-gap'),
                ('LeJEPA', 'matched degradation (seed 42)', 'lejepa-degraded-gap'),
                ('MAE+SIGReg', 'broader recipe change (seed 0)', 'mae-hyb1600-single'),
                ('MAE+SIGReg', 'broader recipe change (seed 0)', 'mae-fin-dl-single')]
    new_rows = [[track, family, name, *[pct(records[name][key]) for key in ('clean', 'shift', 'drop')],
                 f'job {args.job_id}' if args.job_id else 'measured']
                for track, family, name in selected if name in records]
    write_csv(args.destination / 'cross_track.csv',
              ['track', 'comparison', 'model', 'C_pct', 'S_pct', 'relative_drop_pct', 'provenance'],
              [*swav_rows, *new_rows, ['DINO', 'author evaluation', '', '', '', '', 'handled by Chris']])
    print(f'{len(records)} complete, {len(missing)} missing')


if __name__ == '__main__':
    main()
