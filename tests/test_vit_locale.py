import torch

from experiments.lejepa.model import make_encoder, make_method
from experiments.lejepa.vit_locale import localereg
from experiments.lejepa.vit_locale.preflight import check_export


def test_localereg_shared_view_labels_size_filter_and_gradient(monkeypatch):
    proj = torch.randn(4, 8, 12, requires_grad=True)

    def assign(x, k):
        torch.testing.assert_close(x, proj[:2].mean(0))
        assert not x.requires_grad
        assert k == 4
        return torch.tensor([0, 0, 0, 0, 0, 1, 1, 2])

    monkeypatch.setattr(localereg, '_torch_kmeans_labels', assign)
    loss, stats = localereg.local_ball(proj, 2)
    grad, = torch.autograd.grad(loss, proj)
    assert stats['cluster_active'] == 1 and stats['cluster_kept_fraction'] == 5/8
    assert torch.isfinite(grad).all() and torch.all(grad[:, :5].abs().sum((1, 2)) > 0)
    assert grad[:, 5:].abs().sum() == 0
    fallback, stats = localereg.local_ball(proj, 2, min_size=6)
    assert fallback.isfinite() and stats['cluster_active'] == 0 and stats['cluster_fallback'] == 1


def test_matched_objective_weights():
    proj = torch.randn(4, 8, 512)
    for objective, lamb, weight in [('sigreg', .02, 1), ('localereg', .1, .9)]:
        model = make_method(dict(objective=objective, lamb=lamb, n_slices=16, clusters=4))
        loss, inv, reg = model._compute_loss(proj, 2, model.sigreg, lamb)
        torch.testing.assert_close(loss, inv * weight + lamb * reg)


def test_vit_tokens_readouts_and_export(tmp_path):
    model = make_encoder(dict(backbone='vit-tiny-p8')).eval()
    with torch.no_grad():
        for size in (48, 96, 192):
            x = torch.randn(2, 3, size, size)
            cls, maps = model.tokens(x, (5, 10))
            torch.testing.assert_close(cls, model(x))
            assert all(z.shape == (2, 192, size // 8, size // 8) for z in maps.values())
            expected = dict(cls=192, gap=192, avgmax=384, avgmaxstd=576,
                            cls_avgmaxstd=768, max2=768, block_means=768)
            readouts = model.pooled(x, expected)
            assert all(z.shape == (2, expected[k]) and z.isfinite().all() for k, z in readouts.items())
    metrics = check_export(model, tmp_path / 'untrained.onnx')
    print(metrics, flush=True)
    (tmp_path / 'untrained.onnx').unlink()
