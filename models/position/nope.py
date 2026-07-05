"""
NoPE (No Positional Encoding) position scheme.

State tokens all get position 0 — effectively no distinct positional
signal. Chunk tokens still get contiguous IDs starting from 0.
This tests whether state tokens need positional information at all.
"""

import torch
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "nope")
class NoPEPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, **kwargs):
        super().__init__(num_state_tokens)

    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        positions = torch.zeros(self.num_state_tokens, dtype=torch.long, device=device)
        return positions.unsqueeze(0).expand(batch_size, -1)

    def get_chunk_start_position(self, chunk_idx: int, chunk_size: int) -> int:
        return 0
