"""
Sparse selection encoder.

Learns a scoring function over chunk positions, selects top-k,
then applies a small transformer to produce m summary vectors.
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.encoders.base import ChunkEncoderBase
from models.registry import register


@register("encoder", "sparse_select")
class SparseSelectEncoder(ChunkEncoderBase):

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        top_k: int = 32,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.top_k = top_k
        self.scorer = nn.Linear(hidden_dim, 1)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads=4, batch_first=True)
        self.queries = nn.Parameter(torch.randn(1, num_state_tokens, hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, chunk_hidden: Tensor) -> Tensor:
        B, C, D = chunk_hidden.shape
        k = min(self.top_k, C)

        scores = self.scorer(chunk_hidden).squeeze(-1)
        _, top_idx = scores.topk(k, dim=1)
        top_idx_sorted, _ = top_idx.sort(dim=1)

        selected = torch.gather(
            chunk_hidden, 1,
            top_idx_sorted.unsqueeze(-1).expand(-1, -1, D),
        )

        queries = self.queries.expand(B, -1, -1)
        attn_out, _ = self.attn(queries, selected, selected)
        return self.norm(queries + attn_out)
