"""Check the exact training configuration and temporary challenge export."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import lightning as pl
import onnx
import onnxruntime as ort
import torch
from torch.utils.data import DataLoader

from ..data import Views
from ..export import export_encoder
from ..model import make_encoder, make_method
from ..sweep import atomic_json, digest
from .method import spectrum


def source_hashes():
    base = Path(__file__).parent.parent
    files = [base / name for name in ('model.py', 'main.py', 'data.py', 'augmentation_policy.py',
                                      'export.py', 'readouts.py')]
    files.extend((base / 'vit_locale' / name) for name in
                 ('localereg.py', 'method.py', 'vit.py', 'preflight.py'))
    files.extend(Path(name) for name in ('training_data.py', 'export_onnx.py', 'uv.lock'))
    return {str(path): digest(path) for path in files}


def check_export(model, artifact):
    export_encoder(model, artifact, exact_width=True)
    graph = onnx.load(str(artifact), load_external_data=False)
    onnx.checker.check_model(graph)
    assert not any(onnx.external_data_helper.uses_external_data(x) for x in graph.graph.initializer)
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(artifact), options, providers=['CPUExecutionProvider'])
    image, = session.get_inputs()
    embedding, = session.get_outputs()
    assert image.name == 'image' and image.type == embedding.type == 'tensor(float)'
    assert isinstance(image.shape[0], str) and image.shape[1:] == [3, 96, 96]
    assert isinstance(embedding.shape[0], str) and embedding.shape[1:] == [1024]
    return dict(bytes=artifact.stat().st_size, sha256=digest(artifact),
                cpu=json.loads(subprocess.check_output([
                    sys.executable, '-m', 'experiments.lejepa.next_round.final_cpu_benchmark',
                    str(artifact)], text=True)))


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    assert os.environ.get('SLURM_JOB_ID')
    torch.use_deterministic_algorithms(True)
    c = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(c['seed'], workers=True)
    encoder = make_encoder(c)
    artifact = args.output / 'random-preflight.onnx'
    result = dict(config=c, source_hashes=source_hashes(), parameters=sum(x.numel() for x in encoder.parameters()),
                  export=check_export(encoder, artifact))
    if c['backbone'] == 'vit-tiny-p8':
        with torch.no_grad():
            for size in (48, 96):
                x = torch.zeros(2, 3, size, size)
                cls, maps = encoder.tokens(x, (5, 10))
                torch.testing.assert_close(encoder(x), cls)
                assert all(z.shape == (2, 192, size // 8, size // 8) for z in maps.values())
    del encoder
    pl.seed_everything(c['seed'], workers=True)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '4')))
    method = make_method(c).cuda()
    data = Path('data/train.parquet')
    dataset = Views(str(data), c)
    loader = DataLoader(dataset, batch_size=c['batch_size'], shuffle=True,
                        num_workers=c['workers'], drop_last=True)
    optimizer = torch.optim.AdamW(method.parameters(), lr=c['lr'] / c['warmup_epochs'],
                                  weight_decay=c['weight_decay'])
    torch.cuda.reset_peak_memory_stats()
    rows = []
    measured_start = None
    for step, batch in enumerate(loader):
        torch.cuda.synchronize()
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        out = method(global_views=[x.cuda() for x in batch['global']],
                     local_views=[x.cuda() for x in batch['local']])
        assert torch.isfinite(out.loss)
        stats = {k: float(v) for k, v in method.diagnostics.items()}
        torch.testing.assert_close(out.loss.detach(), torch.tensor(
            stats['invariance_weighted'] + stats['regularizer_weighted'], device='cuda'))
        if c['objective'] == 'localereg':
            sizes = [stats[f'cluster_size_sorted_{i}'] for i in range(c['clusters'])]
            assert sum(sizes) == c['batch_size'] and stats['cluster_active'] == sum(n >= 4 for n in sizes)
            assert stats['cluster_active'] > 1
        if step == 0:
            weight = method.projector[0].weight
            grad, = torch.autograd.grad(out.sigreg_loss, weight, retain_graph=True)
            assert torch.isfinite(grad).all() and grad.norm() > 0
            result['regularizer_projector_gradient_norm'] = float(grad.norm())
        out.loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(method.parameters(), c['gradient_clip'], error_if_nonfinite=True)
        optimizer.step()
        torch.cuda.synchronize()
        rows.append(dict(step=step, loss=float(out.loss.detach()), gradient_norm=float(norm),
                         seconds=time.perf_counter()-start, **stats))
        if step in (0, 11):
            geometry = spectrum(out.embedding)
            assert geometry['rankme'] > 1.05 and max(geometry['variances']) > 1e-6
            rows[-1]['geometry'] = geometry
        if step == 0:
            measured_start = time.perf_counter()
        if step == 11:
            break
    end_to_end_rate = c['batch_size'] * 11 / (time.perf_counter() - measured_start)
    result.update(status='passed', steps=rows, dataset_size=len(dataset), data_sha256=digest(data),
                  gpu=torch.cuda.get_device_name(), peak_allocated=torch.cuda.max_memory_allocated(),
                  peak_reserved=torch.cuda.max_memory_reserved(),
                  mean_images_per_second=c['batch_size'] * 11 / sum(r['seconds'] for r in rows[1:]),
                  end_to_end_images_per_second=end_to_end_rate,
                  estimated_training_hours=c['epochs'] * len(loader) * c['batch_size'] / end_to_end_rate / 3600)
    atomic_json(args.output / 'preflight.json', result)
    artifact.unlink()


if __name__ == '__main__':
    main()
