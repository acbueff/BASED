"""
SSM-style encoder (simplified S4/Mamba-inspired).

Processes chunk hidden states through a 1D convolution + gated
linear recurrence, then selects m evenly-spaced output positions
as summary vectors.
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.encoders.base import ChunkEncoderBase
from models.registry import register


@register("encoder", "ssm")
class SSMEncoder(ChunkEncoderBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        state_dim: int = 64,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.conv = nn.Conv1d(hidden_dim, hidden_dim, kernel_size=4, padding=3, groups=hidden_dim)
        self.proj_in = nn.Linear(hidden_dim, state_dim * 2)
        self.proj_out = nn.Linear(state_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.state_dim = state_dim

    def forward(self, chunk_hidden: Tensor) -> Tensor:
        B, C, D = chunk_hidden.shape
        m = self.num_state_tokens

        x = chunk_hidden.transpose(1, 2)
        x = self.conv(x)[:, :, :C]
        x = x.transpose(1, 2)

        gates_and_vals = self.proj_in(x)
        gates = torch.sigmoid(gates_and_vals[:, :, :self.state_dim])
        vals = gates_and_vals[:, :, self.state_dim:]

        state = torch.zeros(B, self.state_dim, device=x.device, dtype=x.dtype)
        outputs = []
        for t in range(C):
            state = gates[:, t] * state + (1 - gates[:, t]) * vals[:, t]
            outputs.append(state)
        outputs = torch.stack(outputs, dim=1)

        indices = torch.linspace(0, C - 1, m).long().to(x.device)
        selected = outputs[:, indices, :]
        return self.norm(self.proj_out(selected))
