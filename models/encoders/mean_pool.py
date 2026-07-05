"""Mean pooling encoder: divide chunk into m groups, pool each, apply MLP."""

import torch
import torch.nn as nn
from torch import Tensor

from models.encoders.base import ChunkEncoderBase
from models.registry import register


@register("encoder", "mean_pool")
class MeanPoolEncoder(ChunkEncoderBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        mlp_hidden_factor: int = 2,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        mlp_hidden = hidden_dim * mlp_hidden_factor
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, chunk_hidden: Tensor) -> Tensor:
        B, C, D = chunk_hidden.shape
        m = self.num_state_tokens

        # Divide into m groups and pool each
        group_size = C // m
        remainder = C % m

        groups = []
        start = 0
        for i in range(m):
            end = start + group_size + (1 if i < remainder else 0)
            group = chunk_hidden[:, start:end, :].mean(dim=1)  # (B, D)
            groups.append(group)
            start = end

        pooled = torch.stack(groups, dim=1)  # (B, m, D)
        return self.norm(self.mlp(pooled))
