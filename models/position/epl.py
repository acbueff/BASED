"""
EPL (Efficient Position Layout) position scheme.

Places state tokens immediately before the current chunk in position
space, minimizing RoPE attention decay between state and chunk tokens.
Positions grow with chunk_idx to reflect the document location.

Layout for chunk k:
  state: [k*C, k*C+1, ..., k*C+m-1]
  chunk: [k*C+m, k*C+m+1, ..., k*C+m+C-1]

This keeps state tokens adjacent to their chunk regardless of how
much history they compress, prioritizing local attention strength.
"""

import torch
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "epl")
class EPLPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, **kwargs):
        super().__init__(num_state_tokens)

    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        offset = chunk_idx * chunk_size
        positions = torch.arange(offset, offset + self.num_state_tokens, device=device)
        return positions.unsqueeze(0).expand(batch_size, -1)

    def get_chunk_start_position(self, chunk_idx: int, chunk_size: int) -> int:
        return chunk_idx * chunk_size + self.num_state_tokens
