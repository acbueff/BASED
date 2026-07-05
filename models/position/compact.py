"""
Compact position scheme (M1 / B5·X1) — a DOCUMENTED-NULL ablation control (DEC15).

The M1 audit (verified) showed the default `prepend_hybrid` + `inherited_rope` path **already**
assigns compact `arange` position ids at both re-encode (`haste_model.py` `torch.arange(S)`) and
injection (`prepend_hybrid.py` `torch.arange(m+k+C)`); no retained/injected token carries an original
0…32K RoPE id. So "compact-position re-indexing" of injected facts is a **no-op** on the default path.

This scheme exists to make that null *explicit and runnable* as an ablation row, with an optional
sink-anchor reservation (`n_sink`) to probe the SelfExtend-style "protect the first few positions"
variant. With `n_sink=0` it is bit-identical to `inherited_rope` (assign_positions → arange(m);
chunk start → m), so the ablation reproduces the baseline exactly and confirms the audit. It is NOT a
claimed architectural lever (H\*'s position lever is "boundary-aware retention", per DEC15); the real
s_niah@32K fix is selection-side (M1 boundary-overlap + merge_buffer dedup).
"""

import torch
from torch import Tensor

from models.position.base import PositionSchemeBase
from models.registry import register


@register("position", "compact")
class CompactPosition(PositionSchemeBase):

    def __init__(self, num_state_tokens: int, n_sink: int = 0, **kwargs):
        super().__init__(num_state_tokens)
        # n_sink reserved sink-anchor ids at the front (0 = identical to inherited_rope → verified null).
        self.n_sink = int(n_sink)

    def assign_positions(
        self,
        batch_size: int,
        chunk_idx: int,
        chunk_size: int,
        device: str = "cpu",
    ) -> Tensor:
        # State tokens occupy compact ids after the reserved sink anchors: [n_sink, n_sink+m).
        positions = self.n_sink + torch.arange(self.num_state_tokens, device=device)
        return positions.unsqueeze(0).expand(batch_size, -1)

    def get_chunk_start_position(self, chunk_idx: int, chunk_size: int) -> int:
        return self.n_sink + self.num_state_tokens
