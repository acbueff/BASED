"""GRU-style gated accumulator: learned gate controls old vs new state mix."""

import torch
import torch.nn as nn
from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "gru_gate")
class GRUGateAccumulator(StateAccumulatorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.candidate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        combined = torch.cat([prev_state, new_encoding], dim=-1)
        z = torch.sigmoid(self.gate(combined))
        h_candidate = torch.tanh(self.candidate(combined))
        updated = (1 - z) * prev_state + z * h_candidate
        return self.norm(updated)
