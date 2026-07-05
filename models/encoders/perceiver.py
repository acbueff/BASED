"""
Perceiver cross-attention encoder.

Learns m query vectors that cross-attend to chunk hidden states,
producing m summary vectors. Uses multi-head cross-attention
followed by a feedforward layer.
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.encoders.base import ChunkEncoderBase
from models.registry import register


@register("encoder", "perceiver")
class PerceiverEncoder(ChunkEncoderBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        num_heads: int = 8,
        num_layers: int = 2,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.queries = nn.Parameter(torch.randn(1, num_state_tokens, hidden_dim) * 0.02)

        layers = []
        for _ in range(num_layers):
            layers.append(nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 2),
                nn.GELU(),
                nn.Linear(hidden_dim * 2, hidden_dim),
            ))
            layers.append(nn.LayerNorm(hidden_dim))
        self.layers = nn.ModuleList(layers)
        self.num_layers = num_layers

    def forward(self, chunk_hidden: Tensor) -> Tensor:
        B = chunk_hidden.shape[0]
        x = self.queries.expand(B, -1, -1)

        for i in range(self.num_layers):
            base = i * 4
            attn_out, _ = self.layers[base](x, chunk_hidden, chunk_hidden)
            x = self.layers[base + 1](x + attn_out)
            ff_out = self.layers[base + 2](x)
            x = self.layers[base + 3](x + ff_out)

        return x
