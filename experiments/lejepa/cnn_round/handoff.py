"""Verify Patrick's exported weights and reconstruct the logged learning curves."""
import json
from pathlib import Path

from ..sweep import atomic_json, digest

HANDOFF = Path('/nbu/people/averma59/ssl-encoders-handoff')
DOMAINS = {
    'imagenette': (2, 4, 6, 10, 11, 16, 21, 23, 26, 28),
    'galaxy10': (0, 3, 8, 12, 13, 18, 19, 20, 25, 29),
    'eurosat': (1, 5, 7, 9, 14, 15, 17, 22, 24, 27),
}


def manifest():
    return json.loads((HANDOFF/'manifest.json').read_text())


def inspect(output):
    runs = {}
    for spec in manifest()['runs']:
        name = spec['run']
        folder = HANDOFF/name
        hashes = {file: digest(folder/file) for file in ('encoder.pt', 'model.onnx', 'args.json', 'log.jsonl')}
        if any(hashes[file] != sha for file, sha in spec['files'].items()):
            raise ValueError(f'Handoff checksum mismatch for {name}')
        args = json.loads((folder/'args.json').read_text())
        with (folder/'log.jsonl').open() as stream:
            log = [json.loads(line) for line in stream if line.strip()]
        if (args['epochs'], args['seed']) != (spec['epochs'], spec['seed']):
            raise ValueError(f'Handoff arguments disagree with manifest for {name}')
        if [row['epoch'] for row in log] != list(range(1, args['epochs']+1)):
            raise ValueError(f'Missing, repeated or unordered epochs in {name}')
        probes = [r for r in log if 'probe' in r]
        runs[name] = dict(manifest=spec, args=args, hashes=hashes,
                          published_hashes=sorted(spec['files']), probes=probes,
                          best_probe=max(probes, key=lambda r: r['probe']),
                          training_seconds=sum(row['sec'] for row in log),
                          milestone_lrs={r['epoch']: r['lr'] for r in log if r['epoch'] % 200 == 0})
    atomic_json(output, dict(manifest_sha256=digest(HANDOFF/'manifest.json'), runs=runs))


def load_encoder(spec):
    import torch
    from ..vit_locale.vit import TinyViT

    artifact = torch.load(spec['checkpoint'], map_location='cpu', weights_only=True)
    config = artifact['config']
    expected = dict(img_size=96, patch_size=8, embed_dim=192, depth=10, num_heads=3, num_classes=0)
    if config != expected:
        raise ValueError(f'Unexpected handoff architecture: {config}')
    model = TinyViT()
    model.load_state_dict(artifact['state_dict'], strict=True)
    return model.eval()


def parity(model, spec, output):
    import numpy as np
    import onnxruntime as ort
    import torch
    from training_data import load_training_data
    from ..downstream.common import normalize, rgb_images
    from ..vit_locale.class_disjoint import development_index
    from .train import DATA

    data = load_training_data(str(DATA))
    ids, _, _ = development_index()
    torch.set_num_threads(2)
    x = normalize(rgb_images(data, ids[np.linspace(0, len(ids)-1, 32, dtype=int)]))
    model = model.cpu()
    with torch.inference_mode():
        native = model.pooled(x, ('gap',))['gap'].numpy()
        _, maps = model.tokens(x[:1], (5, 10))
        _, wide = model.tokens(torch.nn.functional.interpolate(x[:1], size=(192, 192), mode='bilinear'), (5, 10))
        assert all(maps[i].shape == (1, 192, 12, 12) and wide[i].shape == (1, 192, 24, 24)
                   for i in (5, 10))
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    artifact = HANDOFF/spec['name']/'model.onnx'
    session = ort.InferenceSession(str(artifact), options, providers=['CPUExecutionProvider'])
    exported = session.run(None, {'image': x.numpy()})[0]
    assert exported.shape == (len(x), 1024) and exported.dtype == np.float32
    assert np.all(exported[:, 192:] == 0)
    difference = np.abs(exported[:, :192] - native)
    np.testing.assert_allclose(exported[:, :192], native, atol=1e-5, rtol=0)
    atomic_json(output, dict(rows=len(x), maximum_absolute_difference=float(difference.max()),
                             onnx_bytes=artifact.stat().st_size, onnx_sha256=digest(artifact),
                             checkpoint_sha256=digest(spec['checkpoint']), normalized_maps=[5, 10]))
