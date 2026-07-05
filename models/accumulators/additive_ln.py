"""Additive accumulator with LayerNorm: s_k = LN(s_{k-1} + E(·))."""

import torch.nn as nn
from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "additive_ln")
class AdditiveLNAccumulator(StateAccumulatorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        return self.norm(prev_state + new_encoding)
