"""Attention-based merge accumulator: self-attention over concatenated old+new states."""

import torch
import torch.nn as nn
from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "attention_merge")
class AttentionMergeAccumulator(StateAccumulatorBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        num_heads: int = 4,
        num_layers: int = 2,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.queries = nn.Parameter(torch.randn(1, num_state_tokens, hidden_dim) * 0.02)
        layers = []
        for _ in range(num_layers):
            layers.append(nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True))
            layers.append(nn.LayerNorm(hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.num_layers = num_layers

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        B = prev_state.shape[0]
        kv = torch.cat([prev_state, new_encoding], dim=1)
        x = self.queries.expand(B, -1, -1)

        for i in range(self.num_layers):
            attn_out, _ = self.layers[i * 2](x, kv, kv)
            x = self.layers[i * 2 + 1](x + attn_out)

        return x
