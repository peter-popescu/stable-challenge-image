# Copyright (c) 2026 Alessio Borgi, Pavel Snopov, Kartik Tandon,
# Ines Garcia Redondo, Randall Balestriero, Claudio Battiloro
"""Euclidean LocaLeReg, adapted from LocaLeJEPA src/losses.py.
Upstream commit 771361c18d37e65df3dc188761ffb26751ce4e37.
Copyright and MIT license are reproduced in the accompanying LICENSE.
"""

import torch
import torch.nn.functional as F
from collections.abc import Callable
from functools import lru_cache
from numpy.polynomial.legendre import leggauss

def _sketch_test(
    z: torch.Tensor,
    target_phi: Callable[[torch.Tensor], torch.Tensor],
    *,
    knots: int,
    num_slices: int,
    t_max: float,
    t_scale: float = 1.0,
) -> torch.Tensor:
    """Sketched Epps-Pulley statistic shared by SIGReg, BallReg, SUSReg and SubReg.

    Squared error between the empirical characteristic function of random unit-norm
    1-D projections of ``z`` and ``target_phi(t)``, integrated on [0, t_max] with the
    trapezoid rule under the Gaussian window exp(-t^2/2). ECF symmetry lets [0, t_max]
    stand for [-t_max, t_max] (inner weights doubled). ``t_scale`` evaluates both
    characteristic functions at ``t_scale * t`` while keeping the window on ``t``.

    z : (..., N, D); the ECF is averaged over N and the statistic scaled by N, then
        averaged over the leading dims.
    """
    device = z.device
    u = torch.linspace(0, t_max, knots, device=device)
    dt = t_max / (knots - 1)
    weights = torch.full((knots,), 2.0 * dt, device=device)
    weights[[0, -1]] = dt
    weights = weights * torch.exp(-u.square() / 2.0)
    t = u * t_scale

    with torch.no_grad():
        phi = target_phi(t)

    A = torch.randn(z.size(-1), num_slices, device=device)
    A = A.div_(A.norm(p=2, dim=0))
    # (..., N, num_slices, knots); real and imaginary parts of the ECF error.
    x_t = (z @ A).unsqueeze(-1) * t
    err = (x_t.cos().mean(-3) - phi).square() + x_t.sin().mean(-3).square()
    return ((err @ weights) * z.size(-2)).mean()


def _validate_kmeans_input(x: torch.Tensor, num_clusters: int) -> tuple[int, int, int]:
    if x.ndim != 2:
        raise ValueError(f"k-means expects a 2D point cloud (N, D), got {tuple(x.shape)}")

    N, D = x.shape
    if N < 1:
        raise ValueError("k-means requires at least one point")

    K = min(max(int(num_clusters), 1), N)
    return N, D, K


@torch.no_grad()
def _torch_kmeans_labels(
    x: torch.Tensor,
    num_clusters: int,
    *,
    iters: int = 10,
    normalize: bool = True,
) -> torch.Tensor:
    """Assign a point cloud to k-means clusters using pure PyTorch.

    Parameters
    ----------
    x           : (N, D) point cloud used only for cluster assignment
    num_clusters: requested number of clusters; clipped to [1, N]
    iters       : number of Lloyd iterations
    normalize   : if True, L2-normalize points/centroids for cosine-like
                  neighborhoods

    Returns
    -------
    labels : (N,) long tensor with values in [0, K)
    """
    N, D, K = _validate_kmeans_input(x, num_clusters)
    x = x.float()
    if normalize:
        x = F.normalize(x, dim=-1)

    centroids = x[torch.randperm(N, device=x.device)[:K]]
    labels = torch.zeros(N, dtype=torch.long, device=x.device)

    for _ in range(max(int(iters), 1)):
        labels = torch.cdist(x, centroids).argmin(dim=-1)

        sums = torch.zeros_like(centroids)
        sums.scatter_add_(0, labels[:, None].expand(-1, D), x)

        counts = torch.bincount(labels, minlength=K)
        nonempty = counts > 0

        new_centroids = centroids.clone()
        new_centroids[nonempty] = sums[nonempty] / counts[nonempty, None]
        if normalize:
            new_centroids = F.normalize(new_centroids, dim=-1)

        centroids = new_centroids

    return labels


@lru_cache(maxsize=32)
def _ball_quadrature(d: int, n_quad: int, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gauss-Legendre nodes and density weights, which depend on neither the grid nor the radius."""
    x_np, w_np = leggauss(n_quad)
    x = torch.tensor(x_np, dtype=torch.float32, device=device)
    w = torch.tensor(w_np, dtype=torch.float32, device=device)

    weights = (1.0 - x.square()).clamp(min=0.0).pow((d - 1) / 2.0) * w
    return x, weights, weights.sum()


def _resolve_ball_radius(d: int, radius: float | None) -> float:
    """Resolve and validate the radius of a d-dimensional target ball."""
    if d < 1:
        raise ValueError(f"ball dimension must be >= 1, got {d}")

    R = float((d + 2) ** 0.5 if radius is None else radius)
    if R <= 0:
        raise ValueError(f"ball radius must be positive, got {R}")
    return R


def _ball_d_cf(
    t: torch.Tensor,
    d: int,
    radius: float | None = None,
    n_quad: int = 64,
) -> torch.Tensor:
    """Characteristic function of a 1-D projection of a uniform d-ball.

    If ``X`` is uniform on the centered ``d``-ball with radius ``R`` and ``a``
    is unit-norm, then ``a^T X`` has density proportional to
    ``(1 - (s/R)^2)^((d-1)/2)`` on ``[-R, R]``. This computes
    ``E[cos(t a^T X)]`` by Gauss-Legendre quadrature on ``[-1, 1]``.

    The default ``radius=sqrt(d+2)`` gives ``Cov[X] = I``.
    """
    R = _resolve_ball_radius(d, radius)
    x, weights, norm = _ball_quadrature(d, n_quad, str(t.device))

    cos_vals = torch.cos((R * t).unsqueeze(-1) * x.unsqueeze(0))
    return (cos_vals * weights.unsqueeze(0)).sum(-1) / norm


def ballreg_loss(
    proj: torch.Tensor,
    knots: int = 17,
    num_slices: int = 256,
    t_max: float = 3.0,
    radius: float | None = None,
    center: bool = False,
    scale_grid: bool = False,
    n_quad: int = 64,
) -> torch.Tensor:
    """Sketched uniform-ball regularization.

    The SIGReg statistic with a uniform-ball target instead of the isotropic
    Gaussian; the Gaussian integration window is kept.

    Parameters
    ----------
    proj  : (V, N, D) stacked projections from all views
    knots : number of integration knots
    num_slices: number of random sketch directions |A|
    t_max : half-width of the integration domain
    radius: ball radius. If None, uses sqrt(D + 2), which makes Cov[Unif ball] = I.
    center: if True, subtract per-view sample means before computing the test.
            This is useful for local clusters where the target should describe
            local residual shape rather than force every cluster centroid to zero.
    scale_grid: if True, measure frequency in units of 1/sigma_target instead of
                absolute units, i.e. evaluate the characteristic functions at
                ``t * sqrt(d + 2) / R``. See the comment below.
    n_quad: Gauss-Legendre quadrature nodes for the target CF

    Returns
    -------
    Scalar tensor (float32).
    """
    if proj.ndim != 3:
        raise ValueError(f"ballreg_loss expects proj with shape (V, N, D), got {tuple(proj.shape)}")

    proj = proj.float()
    if center:
        proj = proj - proj.mean(dim=-2, keepdim=True)

    d = proj.shape[-1]
    R = _resolve_ball_radius(d, radius)

    # The target CF only turns over at t ~ 1/sigma_target = sqrt(d + 2) / R, so on a
    # grid fixed in absolute units a small ball is nearly indistinguishable from a
    # collapsed distribution and the statistic barely penalizes collapse. Scaling the
    # grid equalizes that power across radii; it is a no-op at R = sqrt(d + 2).
    t_scale = (d + 2) ** 0.5 / R if scale_grid else 1.0
    return _sketch_test(
        proj,
        lambda t: _ball_d_cf(t, d=d, radius=R, n_quad=n_quad),
        knots=knots,
        num_slices=num_slices,
        t_max=t_max,
        t_scale=t_scale,
    )


def local_ball(proj, n_global, clusters=4, min_size=4):
    """Assign once per image, then center and test each view independently."""
    labels = _torch_kmeans_labels(proj[:n_global].mean(0).detach(), clusters)
    sizes = labels.bincount(minlength=clusters).tolist()
    active = [i for i, size in enumerate(sizes) if size >= min_size]
    losses = [ballreg_loss(proj[:, labels == i], center=True) for i in active]
    loss = torch.stack(losses).mean() if losses else ballreg_loss(proj, center=True)
    return loss, {
        'cluster_active': len(active),
        'cluster_kept_fraction': sum(sizes[i] for i in active) / proj.shape[1],
        'cluster_fallback': int(not active),
        **{f'cluster_size_sorted_{i}': size for i, size in enumerate(sorted(sizes, reverse=True))},
    }
