"""Capacity matching from SADL v1, adapted to view-major image embeddings."""
import math
from typing import NamedTuple

import torch

SNR = 9.
RIDGE = 1e-3
EPS = 1e-6
IMAGE_WEIGHT = .01


class Capacities(NamedTuple):
    penalty: torch.Tensor
    demand: torch.Tensor
    excitation: torch.Tensor
    transmission: torch.Tensor
    supply: torch.Tensor
    regularizer_demand: torch.Tensor
    endpoint_excitation: torch.Tensor


def center(values):
    return values - values.mean(0)


def identity(width, reference):
    return torch.eye(width, dtype=reference.dtype, device=reference.device)


def positive_logdet(matrix):
    return 2 * torch.linalg.cholesky(matrix).diagonal().log().sum()


def _excitation(values, centered, finite_batch):
    n, width = values.shape
    modes = min(n - 1, width) if finite_batch else width
    if finite_batch and n < width:
        covariance = centered @ centered.T / n
    else:
        covariance = centered.T @ centered / n
    energy = values.square().mean().clamp_min(EPS)
    logdet = positive_logdet(identity(len(covariance), values) + SNR * covariance / energy)
    return (logdet / (modes * math.log1p(SNR * width / modes))).clamp(0, 1)


def excitation(values):
    """Excitation of one [images, features] matrix."""
    if values.ndim != 2 or len(values) < 2:
        raise ValueError('Excitation requires a matrix of at least two images')
    with torch.autocast(values.device.type, enabled=False):
        values = values.float()
        return _excitation(values, center(values), True)


def _transmission(h, z, finite_batch):
    n, dh = h.shape
    dz = z.size(1)
    cov_h, cov_z, cross = h.T @ h / n, z.T @ z / n, h.T @ z / n
    scale_h = cov_h.diagonal().mean().clamp_min(EPS)
    scale_z = cov_z.diagonal().mean().clamp_min(EPS)
    lh = torch.linalg.cholesky(cov_h + RIDGE * scale_h * identity(dh, h))
    lz = torch.linalg.cholesky(cov_z + RIDGE * scale_z * identity(dz, z))
    whitened = torch.linalg.solve_triangular(lh, cross, upper=False)
    whitened = torch.linalg.solve_triangular(lz, whitened.T, upper=False)
    if dz > dh:
        whitened = whitened.T
    gram = whitened @ whitened.T
    modes = min(dh, dz, n - 1) if finite_batch else min(dh, dz)
    logdet = positive_logdet(identity(len(gram), h) + SNR * gram)
    return (logdet / (modes * math.log1p(SNR))).clamp(0, 1)


def capacities(h, z, regularizer, zero_regularizer, *, reference=False):
    """Compute the image loss from aligned [views, images, width] tensors.

    Reference mode uses the public commit's unsmoothed demand, concatenated
    samples and width denominators. It is for the upstream agreement audit.
    """
    if h.ndim != 3 or z.ndim != 3 or h.shape[:2] != z.shape[:2] or h.shape[1] < 2:
        raise ValueError('Expected aligned [views, images, features], with at least two images')
    with torch.autocast(h.device.type, enabled=False):
        h, z = h.float(), z.detach().float()
        if reference:
            # The public helper orders transmission as [image, view].
            h_mean, z_mean = h.flatten(0, 1), z.flatten(0, 1)
            h_channel = center(h.transpose(0, 1).reshape(-1, h.size(-1)))
            z_channel = center(z.transpose(0, 1).reshape(-1, z.size(-1)))
        else:
            h_mean, z_mean = h.mean(0), z.mean(0)
            h_channel, z_channel = center(h_mean), center(z_mean)
        k_exc = _excitation(h_mean, center(h_mean), not reference)
        k_tr = _transmission(h_channel, z_channel, not reference)
        q_exc = _excitation(z_mean, center(z_mean), not reference)
        q_reg = (1 - regularizer.detach().float() / zero_regularizer.detach().float()).clamp(0, 1)
        smoothing = 0. if reference else EPS
        q = ((q_reg + smoothing) * (q_exc + smoothing)).sqrt()
        k = torch.minimum(k_exc, k_tr)
        penalty = ((q + EPS).log() - (k + EPS).log()).relu().square()
    return Capacities(penalty, q, k_exc, k_tr, k, q_reg, q_exc)


def zero_sigreg(sigreg, num_samples, reference):
    """Exact EP energy at zero. Independent of slices, RNG and counters."""
    with torch.autocast(reference.device.type, enabled=False):
        phi = sigreg.ep.phi.float()
        weights = sigreg.ep.weights.float()
        return ((1 - phi).square() @ weights) * (num_samples * sigreg.ep.world_size)


def sigreg_capacities(h, z, gaussian, sigreg):
    return capacities(h, z, gaussian, zero_sigreg(sigreg, z.shape[0] * z.shape[1], z))


def image_weight(config):
    weight = float(config.get('sadl_weight', 0.))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError('sadl_weight must be finite and nonnegative')
    return weight

