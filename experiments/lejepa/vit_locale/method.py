"""Use the installed LeJEPA projector, multi-crop forward and SIGReg."""
import torch
from stable_pretraining.methods import LeJEPA

from .localereg import local_ball


class MatchedLeJEPA(LeJEPA):
    def __init__(self, config, **kwargs):
        super().__init__(**kwargs)
        self.config = config
        self.diagnostics = {}

    def _compute_loss(self, all_projected, n_global, sigreg, lamb):
        invariance = (all_projected - all_projected[:n_global].mean(0)).square().mean()
        if self.config['objective'] == 'localereg':
            regularizer, self.diagnostics = local_ball(
                all_projected, n_global, self.config['clusters'])
            invariant_weight = 1 - lamb
        else:
            regularizer = sigreg(all_projected.flatten(0, 1))
            invariant_weight = 1
        self.diagnostics.update(invariance_weighted=invariant_weight * invariance.detach(),
                                regularizer_weighted=lamb * regularizer.detach())
        return invariant_weight * invariance + lamb * regularizer, invariance, regularizer


@torch.no_grad()
def spectrum(x):
    centered = x.float() - x.float().mean(0)
    eigenvalues = torch.linalg.svdvals(centered).square() / (len(x) - 1)
    power = eigenvalues / eigenvalues.sum().clamp_min(1e-12)
    # RankMe uses the uncentered singular spectrum.
    singular = torch.linalg.svdvals(x.float())
    p = singular / singular.sum().clamp_min(1e-12)
    return {
        'rankme': float(torch.exp(-torch.special.xlogy(p, p).sum())) if p.sum() > 0 else 0.,
        'covariance_effective_rank': float(torch.exp(-torch.special.xlogy(power, power).sum())) if power.sum() > 0 else 0.,
        'mean_norm': float(x.float().norm(dim=1).mean()),
        'variances': centered.square().mean(0).tolist(),
        'covariance_eigenvalues': eigenvalues.tolist(),
    }
