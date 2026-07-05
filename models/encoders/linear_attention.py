"""
Linear attention encoder.

Uses Taylor-expansion feature maps (elu+1) to approximate softmax
attention in O(C) time, then cross-attends m queries to the chunk.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from models.encoders.base import ChunkEncoderBase
from models.registry import register


def _elu_feature_map(x: Tensor) -> Tensor:
    return F.elu(x) + 1


@register("encoder", "linear_attention")
class LinearAttentionEncoder(ChunkEncoderBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        num_heads: int = 8,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.queries = nn.Parameter(torch.randn(1, num_state_tokens, hidden_dim) * 0.02)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.norm = nn.LayerNorm(hidden_dim)
        self.ff = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.GELU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ff_norm = nn.LayerNorm(hidden_dim)

    def forward(self, chunk_hidden: Tensor) -> Tensor:
        B, C, D = chunk_hidden.shape
        m = self.num_state_tokens
        H, d = self.num_heads, self.head_dim

        q = self.q_proj(self.queries.expand(B, -1, -1)).view(B, m, H, d).transpose(1, 2)
        k = self.k_proj(chunk_hidden).view(B, C, H, d).transpose(1, 2)
        v = self.v_proj(chunk_hidden).view(B, C, H, d).transpose(1, 2)

        q = _elu_feature_map(q)
        k = _elu_feature_map(k)

        kv = torch.einsum("bhcd,bhce->bhde", k, v)
        k_sum = k.sum(dim=2, keepdim=True)
        qkv = torch.einsum("bhmd,bhde->bhme", q, kv)
        normalizer = torch.einsum("bhmd,bhkd->bhm", q, k_sum).unsqueeze(-1).clamp(min=1e-6)
        out = qkv / normalizer

        out = out.transpose(1, 2).contiguous().view(B, m, D)
        x = self.norm(self.queries.expand(B, -1, -1) + self.out_proj(out))
        x = self.ff_norm(x + self.ff(x))
        return x
