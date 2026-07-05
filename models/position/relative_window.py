"""
Relative window position scheme (Activation Beacon-style).

State tokens get positions evenly spaced across the history they
represent [0, chunk_idx * C). Chunk tokens start at chunk_idx * C.
This way state token positions "track" the document location of the
content they compressed, maintaining meaningful RoPE distance.

For chunk_idx=0 (no history), falls back to inherited_rope layout.
"""

import torch
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "relative_window")
class RelativeWindowPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, **kwargs):
        super().__init__(num_state_tokens)

    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        m = self.num_state_tokens
        if chunk_idx == 0:
            positions = torch.arange(m, device=device)
        else:
            history_len = chunk_idx * chunk_size
            positions = torch.linspace(0, history_len - 1, m, device=device).long()
        return positions.unsqueeze(0).expand(batch_size, -1)

    def get_chunk_start_position(self, chunk_idx: int, chunk_size: int) -> int:
        if chunk_idx == 0:
            return self.num_state_tokens
        return chunk_idx * chunk_size
