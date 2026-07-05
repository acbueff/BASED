"""Gated delta rule accumulator: state += gate * (new - prev)."""

import torch
import torch.nn as nn
from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "gated_delta")
class GatedDeltaAccumulator(StateAccumulatorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        delta = new_encoding - prev_state
        g = self.gate(torch.cat([prev_state, new_encoding], dim=-1))
        return self.norm(prev_state + g * delta)
