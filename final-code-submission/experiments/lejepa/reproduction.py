"""Shared data preparation and provenance helpers for the final recipe."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from evaluate import MEAN, STD

FOLDS = Path(__file__).resolve().parents[2] / 'configs' / 'stratified-5fold-seed42.json'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def atomic_json(path, document):
    tmp = path.with_suffix('.tmp.json')
    tmp.write_text(json.dumps(document, indent=2) + '\n')
    tmp.replace(path)


def development_index(data):
    plan = json.loads(FOLDS.read_text())
    if plan['data_sha256'] != digest(data):
        raise ValueError('The recorded development folds require the original challenge parquet')
    rows = plan['assignments']
    return tuple(np.asarray([row[field] for row in rows]) for field in ('row_id', 'label', 'fold'))


def rgb_images(ds, ids):
    images = [np.asarray(ds[int(row)]['image'].convert('RGB').resize(
        (96, 96), Image.Resampling.BILINEAR), dtype=np.float32) / 255 for row in ids]
    return torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)


def normalize(x):
    mean = torch.as_tensor(MEAN, device=x.device).reshape(1, 3, 1, 1)
    std = torch.as_tensor(STD, device=x.device).reshape(1, 3, 1, 1)
    return (x - mean) / std
