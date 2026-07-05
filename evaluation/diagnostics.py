"""
State diagnostics for HASTE evaluation.

Measures state token utilisation via effective rank and pairwise similarity.
"""

import torch
from torch import Tensor


def compute_effective_rank(state: Tensor) -> float:
    """
    Effective rank of the state matrix via Shannon entropy of singular values.

    EffRank(S) = exp(-sum(sigma_hat * log(sigma_hat)))
    where sigma_hat = sigma / sum(sigma) are normalised singular values.

    Returns a scalar in [1, min(m, D)].
    1 = all tokens identical, min(m,D) = maximally diverse.
    """
    S = state.detach().float().mean(dim=0)
    sigma = torch.linalg.svdvals(S)
    sigma_hat = sigma / sigma.sum().clamp(min=1e-10)
    sigma_hat = sigma_hat[sigma_hat > 1e-10]
    entropy = -(sigma_hat * sigma_hat.log()).sum()
    return entropy.exp().item()


def compute_mean_pairwise_similarity(state: Tensor) -> float:
    """Mean cosine similarity between all pairs of state tokens."""
    normed = torch.nn.functional.normalize(state.detach().float(), dim=-1)
    sim = torch.bmm(normed, normed.transpose(1, 2))
    B, m, _ = sim.shape
    mask = ~torch.eye(m, device=sim.device, dtype=torch.bool).unsqueeze(0)
    return sim[mask.expand(B, -1, -1)].mean().item()
