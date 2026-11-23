"""Audit the pinned SADL reference and benchmark the added forward/backward."""
import argparse
import importlib.util
import os
from pathlib import Path
from statistics import median
import time

import torch

from .loss import EPS, IMAGE_WEIGHT, capacities, sigreg_capacities, zero_sigreg

REFERENCE_SHA256 = 'bd39bc1dc872d71d1698fadffc6fa1409357d6f8e5deec20970ef71f21700a7e'


def audit(path, device):
    from stable_pretraining.methods.lejepa import SlicedEppsPulley
    from ..sweep import digest

    if digest(path) != REFERENCE_SHA256:
        raise ValueError('Pinned upstream regularizers.py checksum changed')
    spec = importlib.util.spec_from_file_location('upstream_sadl', path)
    upstream = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(upstream)
    reg = SlicedEppsPulley(num_slices=64).to(device)
    class FlattenedSIGReg(torch.nn.Module):
        def forward(self, values):
            return reg(values.reshape(-1, values.size(-1)))

    upstream_loss = upstream.CanonicalCapacityMatching(
        FlattenedSIGReg(), mode='reference_excitation_free_energy', demand_alpha=.5,
        ridge=1e-3, snr=9., eps=EPS, bridge_weight=IMAGE_WEIGHT).to(device)
    torch.manual_seed(174)
    h = (.2 * torch.randn(3, 32, 16, device=device) + 2).requires_grad_()
    z = torch.randn(3, 32, 24, device=device, requires_grad=True)
    d = reg(z.flatten(0, 1))
    d0 = zero_sigreg(reg, 96, z)
    actual_zero = reg(torch.zeros_like(z).flatten(0, 1))
    torch.testing.assert_close(d0, actual_zero, atol=1e-5, rtol=1e-6)
    reference = upstream_loss(h.transpose(0, 1), z, output_loss=d)
    actual = capacities(h, z, d, d0, reference=True)
    mapping = dict(excitation='input_capacity', transmission='canonical_capacity',
                   demand='target_capacity', supply='mincut_capacity', penalty='spectral_penalty')
    differences = {}
    for key, name in mapping.items():
        got, expected = getattr(actual, key), reference[name]
        torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-4, msg=lambda msg: f"{key}: {msg}")
        differences[key] = float((got-expected).detach().abs())
    dh, dz = torch.autograd.grad(actual.penalty, (h, z), allow_unused=True)
    upstream_grad = torch.autograd.grad(reference['loss'] - upstream_loss.output_weight * d, h)[0]
    torch.testing.assert_close(IMAGE_WEIGHT * dh, upstream_grad, atol=2e-5, rtol=2e-4)
    assert dz is None and dh.norm() > 0

    # Independently compute the image statistics from dense FP64 spectral definitions.
    hm, zm = h.mean(0).detach().double(), z.mean(0).detach().double()
    cov = lambda a, b: (a-a.mean(0)).T @ (b-b.mean(0)) / len(a)
    def exc(x):
        import math
        n, width = x.shape
        modes = min(n-1, width)
        eigs = torch.linalg.eigvalsh(cov(x, x)).clamp_min(0)
        return (9 * eigs / x.square().mean().clamp_min(EPS)).log1p().sum() / (
            modes * math.log1p(9 * width / modes))
    def whiten(x):
        vals, vecs = torch.linalg.eigh(cov(x, x))
        ridge = 1e-3 * vals.mean().clamp_min(EPS)
        return (vecs * (vals + ridge).rsqrt()) @ vecs.T
    def expected(hm, zm, d):
        import math
        singular = torch.linalg.svdvals(whiten(hm) @ cov(hm, zm) @ whiten(zm))
        tr = (9 * singular.square()).log1p().sum() / (
            min(len(hm)-1, hm.shape[1], zm.shape[1]) * math.log(10))
        qreg = (1-d.detach().double()/d0.double()).clamp(0, 1)
        q = ((qreg + EPS) * (exc(zm) + EPS)).sqrt()
        k = torch.minimum(exc(hm), tr)
        return q, exc(hm), tr, k, ((q+EPS).log()-(k+EPS).log()).clamp_min(0).square()
    image_errors = []
    for hh, zz in ((h, z), (h[:, :8], z[:, :8])):
        image = capacities(hh, zz, d, d0)
        for got, want in zip((image.demand, image.excitation, image.transmission, image.supply, image.penalty),
                             expected(hh.mean(0).detach().double(), zz.mean(0).detach().double(), d)):
            torch.testing.assert_close(got.double(), want, atol=3e-5, rtol=3e-4)
            image_errors.append(float((got.detach().double()-want).abs()))

    stability = {}
    for case, x in [('constant', torch.ones_like(h)),
                    ('near_constant', torch.ones_like(h) + h.detach().mul(1e-5)),
                    ('low_rank', h[..., :1].detach().repeat(1, 1, h.size(-1)))]:
        amp_type = torch.float16 if device.type == 'cuda' else torch.bfloat16
        x = x.requires_grad_()
        with torch.autocast(device.type, dtype=amp_type):
            result = capacities(x, z, d, d0)
        grad, endpoint_grad = torch.autograd.grad(result.penalty, (x, z), allow_unused=True)
        assert result.penalty.dtype is torch.float32 and torch.isfinite(result.penalty)
        assert grad.isfinite().all() and endpoint_grad is None
        stability[case] = dict(penalty=float(result.penalty.detach()), gradient_norm=float(grad.norm()))
    # Disjoint sample factors force the transmission branch to be the bottleneck.
    factors = torch.linalg.qr(torch.randn(128, 16, device=device).sub_(.3))[0]
    h_tr = factors[None, :, :8].detach().requires_grad_()
    z_tr = (factors[None, :, 8:] + .02 * h_tr.detach()).requires_grad_()
    channel = capacities(h_tr, z_tr, d0 * 0, d0)
    assert channel.transmission < channel.excitation and channel.demand > channel.supply
    g_tr, g_endpoint = torch.autograd.grad(channel.penalty, (h_tr, z_tr), allow_unused=True)
    assert g_endpoint is None and g_tr.isfinite().all() and g_tr.norm() > 0
    radial_error = abs(float((g_tr * h_tr).sum())) / float(g_tr.norm()*h_tr.norm())
    assert radial_error < 1e-4
    return dict(transmission_radial_relative_error=radial_error, reference_absolute_errors=differences, image_fp64_max_absolute_error=max(image_errors),
                reference_gradient_max_absolute_error=float((IMAGE_WEIGHT*dh-upstream_grad).abs().max()),
                stability=stability)


def integration(device):
    from ..main import Experiment as BaselineExperiment
    from .train import Experiment, vit_losses
    from ..vit_transfer.config import recipe
    from ..vit_transfer.train import build, losses
    import json

    cfg = json.loads(Path('experiments/lejepa/augmentations/control.json').read_text())
    cfg.update(n_slices=16)
    batch = {'global': [torch.randn(3, 3, 32, 32, device=device) for _ in range(2)],
             'local': [torch.randn(3, 3, 24, 24, device=device) for _ in range(2)]}
    torch.manual_seed(50)
    before = BaselineExperiment(cfg).to(device)
    torch.manual_seed(50)
    after = Experiment(dict(cfg, sadl_weight=0.)).to(device)
    after.log = lambda *args, **kwargs: None

    def add_shared_component(_module, _args, output):
        # Batch-normalized projection can retain variation despite this shared component.
        return output + 16.

    handles = [m.method.backbone.register_forward_hook(add_shared_component) for m in (before, after)]
    baseline = before.method(global_views=batch['global'], local_views=batch['local']).loss
    disabled = after.training_step(batch, 0)
    torch.testing.assert_close(baseline, disabled, rtol=0, atol=0)
    baseline.backward()
    disabled.backward()
    for initial, current in zip(before.parameters(), after.parameters(), strict=True):
        torch.testing.assert_close(initial.grad, current.grad, rtol=0, atol=0)
    torch.manual_seed(50)
    active = Experiment(dict(cfg, sadl_weight=IMAGE_WEIGHT)).to(device)
    assert active.state_dict().keys() == before.state_dict().keys()
    assert tuple(active.method.projector._forward_hooks) == ()
    active.log = active.log_dict = lambda *args, **kwargs: None
    handles.append(active.method.backbone.register_forward_hook(add_shared_component))
    enhanced = active.training_step(batch, 0)
    assert tuple(active.method.projector._forward_hooks) == ()
    enhanced.backward()
    for base, new in zip(before.method.projector.parameters(), active.method.projector.parameters(), strict=True):
        torch.testing.assert_close(base.grad, new.grad, rtol=0, atol=0)
    difference = sum((base.grad - new.grad).square().sum() for base, new in
                     zip(before.method.backbone.parameters(), active.method.backbone.parameters(), strict=True))
    assert torch.isfinite(difference) and difference > 0
    for handle in handles:
        handle.remove()
    with torch.no_grad():
        before.eval()
        active.eval()
        torch.testing.assert_close(before.method(images=batch['global'][0]).embedding,
                                   active.method(images=batch['global'][0]).embedding, rtol=0, atol=0)
    if device.type == 'cuda':
        cfg = dict(recipe('control'), slices=16)
        model, projector, reg = [m.to(device) for m in build(cfg)]
        views = [torch.randn(3, 3, 96, 96, device=device) for _ in range(2)]
        original = losses(model, projector, reg, views, cfg)[0]
        reg.global_step.zero_()
        zero = vit_losses(model, projector, reg, views, dict(cfg, sadl_weight=0.))[0]
        torch.testing.assert_close(original, zero, rtol=0, atol=0)
        reg.global_step.zero_()
        enhanced = vit_losses(model, projector, reg, views, dict(cfg, sadl_weight=IMAGE_WEIGHT))[0]
        enhanced.backward()
        assert all(p.grad.isfinite().all() for m in (model, projector) for p in m.parameters()
                   if p.grad is not None)
    return dict(disabled_loss_and_gradients_bitwise_equal=True, state_dict_keys_equal=True,
                projector_detached=True, scoped_hook_removed=True, vit_amp_checked=device.type == 'cuda')


def benchmark(device, repeats):
    from stable_pretraining.methods.lejepa import SlicedEppsPulley

    def sync():
        if device.type == 'cuda':
            torch.cuda.synchronize()

    result = {}
    for name, dims in {'resnet9': (4, 128, 1024, 512), 'statpool': (4, 128, 768, 512),
                       'resnet18': (4, 128, 320, 512), 'two-view-resnet9': (2, 256, 1024, 512),
                       'patrick-vit': (2, 256, 192, 256)}.items():
        views, batch, dh, dz = dims
        h = torch.randn(views, batch, dh, device=device).add_(1).requires_grad_()
        z = torch.randn(views, batch, dz, device=device).requires_grad_()
        reg = SlicedEppsPulley().to(device)
        samples = {False: [], True: []}
        for i in range(repeats + 2):
            for enabled in (bool(i % 2), not bool(i % 2)):
                reg.global_step.zero_()
                sync()
                if device.type == 'cuda':
                    torch.cuda.reset_peak_memory_stats()
                    allocated = torch.cuda.memory_allocated()
                start = time.perf_counter()
                gaussian = reg(z.flatten(0, 1))
                total = .005 * gaussian
                if enabled:
                    total = total + IMAGE_WEIGHT * sigreg_capacities(h, z, gaussian, reg).penalty
                torch.autograd.grad(total, (h, z), allow_unused=True)
                sync()
                elapsed = time.perf_counter() - start
                if i >= 2:
                    peak = torch.cuda.max_memory_allocated() - allocated if device.type == 'cuda' else None
                    samples[enabled].append((elapsed, peak))
        memory = {}
        for enabled in (False, True):
            storages = {}
            def pack(tensor):
                storage = tensor.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
                return tensor
            with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
                gaussian = reg(z.flatten(0, 1))
                total = .005 * gaussian
                if enabled:
                    total = total + IMAGE_WEIGHT * sigreg_capacities(h, z, gaussian, reg).penalty
                memory[enabled] = sum(storages.values())
        baseline, enabled = [median(t for t, _ in samples[flag]) * 1000 for flag in (False, True)]
        result[name] = dict(dimensions=dims, baseline_ms=baseline, sadl_ms=enabled,
                            added_ms=enabled-baseline, samples=samples,
                            added_saved_storage_bytes=memory[True]-memory[False])
    return result


def gpu_steps(repeats):
    """Full optimizer steps on one fixed real-image batch per target recipe."""
    import json

    from training_data import load_training_data
    from ..vit_transfer.config import recipe
    from ..vit_transfer.train import build, parameter_groups
    from .diagnose import DATA, SEED, fixed_inputs
    from .train import Experiment, vit_losses

    data = load_training_data(str(DATA)).select_columns(['image'])
    ids = torch.randperm(len(data), generator=torch.Generator().manual_seed(SEED))[:256]
    images = [data[int(i)]['image'].convert('RGB') for i in ids]
    cnn_cfg = json.loads(Path(__file__).with_name('resnet9-tuned-200.json').read_text())

    def runner(is_vit, config, batch):
        if is_vit:
            encoder, projector, sigreg = (module.cuda() for module in build(config))
            groups = parameter_groups(encoder, config['weight_decay']) + parameter_groups(projector, config['weight_decay'])
            optimizer = torch.optim.AdamW(groups, lr=config['lr'], betas=(.9, .95))
            scaler = torch.amp.GradScaler('cuda')

            def update():
                optimizer.zero_grad(set_to_none=True)
                previous_scale = scaler.get_scale()
                total = vit_losses(encoder, projector, sigreg, batch, config)[0]
                scaler.scale(total).backward()
                scaler.step(optimizer)
                scaler.update()
                return total.detach(), scaler.get_scale() < previous_scale
        else:
            module = Experiment(config).cuda()
            module.log = module.log_dict = lambda *args, **kwargs: None
            optimizer = module.configure_optimizers()[0][0]
            globals_count = config['global_views']
            views = {'global': batch[:globals_count], 'local': batch[globals_count:]}

            def update():
                optimizer.zero_grad(set_to_none=True)
                total = module.training_step(views, 0)
                total.backward()
                optimizer.step()
                return total.detach(), False

        return update

    report = {}
    for name, config, is_vit in [('resnet9', cnn_cfg, False), ('patrick-vit', recipe('control'), True)]:
        spec = {'format': 'patrick'} if is_vit else {}
        batch = [view.cuda() for view in fixed_inputs(config, spec, 'native', images, 0)[0]]
        runners = {}
        for enabled in (False, True):
            torch.manual_seed(config['seed'])
            runners[enabled] = runner(is_vit, dict(config, sadl_weight=IMAGE_WEIGHT if enabled else 0.), batch)
        records = {False: [], True: []}
        for i in range(repeats + 4):
            for enabled in (bool(i % 2), not bool(i % 2)):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                resident_bytes = torch.cuda.memory_allocated()
                start = time.perf_counter()
                total, skipped = runners[enabled]()
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                if not torch.isfinite(total):
                    raise FloatingPointError(f'{name} full-step loss is nonfinite')
                if i >= 4:
                    records[enabled].append(dict(ms=elapsed*1000, amp_skipped=skipped,
                        resident_bytes=resident_bytes, peak_bytes=torch.cuda.max_memory_allocated(),
                        peak_reserved_bytes=torch.cuda.max_memory_reserved()))
        if any(row['amp_skipped'] for samples in records.values() for row in samples):
            raise FloatingPointError(f'{name} skipped an optimizer step during timing')
        baseline, enhanced = [median(r['ms'] for r in records[key]) for key in (False, True)]
        added_peak = (median(r['peak_bytes']-r['resident_bytes'] for r in records[True])
                      - median(r['peak_bytes']-r['resident_bytes'] for r in records[False]))
        report[name] = dict(records=records, baseline_ms=baseline, sadl_ms=enhanced,
                            added_ms=enhanced-baseline, added_peak_bytes=added_peak)
        del runners, batch
    return report


def main():
    from ..sweep import atomic_json

    p = argparse.ArgumentParser(__doc__)
    p.add_argument('--reference', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--device', default='cpu')
    p.add_argument('--repeats', type=int, default=7)
    a = p.parse_args()
    if not os.environ.get('SLURM_JOB_ID'):
        p.error('Run the benchmark on Slurm')
    device = torch.device(a.device)
    torch.set_num_threads(int(os.environ.get('SLURM_CPUS_PER_TASK', '1')))
    # Preserve FP32 matrix products when the host exposes TF32.
    torch.set_float32_matmul_precision('highest')
    result = dict(device=a.device, job=os.environ['SLURM_JOB_ID'], threads=torch.get_num_threads(),
                  gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                  agreement=audit(a.reference, device))
    atomic_json(a.output, result)
    result['integration'] = integration(device)
    atomic_json(a.output, result)
    result['embedding_step_benchmark'] = benchmark(device, a.repeats)
    atomic_json(a.output, result)
    if device.type == 'cuda':
        result['full_step_benchmark'] = gpu_steps(a.repeats)
        atomic_json(a.output, result)
    print(result, flush=True)


if __name__ == '__main__':
    main()
