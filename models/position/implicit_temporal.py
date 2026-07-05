"""
Implicit-temporal position scheme (HiPPO / non-uniform-grid inspired).

Every existing HASTE position scheme places the m state tokens on a *uniform*
block of position ids (inherited_rope, learned_embed, nope at [0, m); EPL/
relative at a contiguous block adjacent to the chunk). That implicitly asserts
all m summaries refer to the same instant. But the state tokens summarise the
whole left-context, which spans many positions.

This scheme instead lays the m state tokens out on a *non-uniform grid over the
true history span* [0, kC), denser toward the recent past and sparser toward the
distant past. The position id of a state token therefore carries an intrinsic
temporal coordinate: recent history gets finer positional resolution, distant
history is compressed. This mirrors the idea behind HiPPO-style memories
(arXiv:2602.11212), where position is encoded by *where* on a compressed
timeline a memory lives rather than by an added embedding, and the
spatiotemporal-preservation motivation of PPE (arXiv:2510.22936).

It uses only `assign_positions` (which has access to `chunk_idx`), needs no
trainable parameters, and pairs naturally with NoPE-on-readout because the
temporal signal is in the layout itself.

Layout for chunk k (history span H = kC):
  state positions:  s_i = round( sin( (i+1)/m * pi/2 ) * (H-1) ),  i = 0..m-1
                    (strictly increasing, denser near H, i.e. recent)
  chunk positions:  [H, H+C)   (the current chunk's true absolute offset)
For k = 0 there is no history, so we fall back to the contiguous [0, m) layout
and place the chunk at [m, m+C), matching the other schemes.
"""

import math

import torch
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "implicit_temporal")
class ImplicitTemporalPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, **kwargs):
        super().__init__(num_state_tokens)
        # Fixed (non-trainable) non-uniform sampling fractions in (0, 1],
        # denser toward 1 (recent). sin is increasing on [0, pi/2].
        i = torch.arange(1, num_state_tokens + 1, dtype=torch.float32)
        fracs = torch.sin((i / num_state_tokens) * (math.pi / 2.0))
        self.register_buffer("fracs", fracs, persistent=False)

    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        m = self.num_state_tokens
        if chunk_idx <= 0:
            positions = torch.arange(m, device=device)
        else:
            history = chunk_idx * chunk_size
            fracs = self.fracs.to(device)
            positions = torch.round(fracs * (history - 1)).long()
            # Keep ids strictly non-decreasing and inside [0, history).
            positions = torch.clamp(positions, 0, history - 1)
            positions = torch.cummax(positions, dim=0).values
        return positions.unsqueeze(0).expand(batch_size, -1)

    def get_chunk_start_position(self, chunk_idx: int, chunk_size: int) -> int:
        if chunk_idx <= 0:
            return self.num_state_tokens
        return chunk_idx * chunk_size
