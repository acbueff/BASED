"""
Multi-timescale accumulator (a tractable realisation of hierarchical memory).

The flat HASTE recurrence integrates every chunk into one set of slots at a
single rate, so it cannot simultaneously hold a sharp record of the most recent
chunk and a slowly-decaying summary of the distant past. This accumulator gives
each of the m state slots its *own* learned retention rate, spread across a
range of timescales at initialisation (fast slots near the start of the slot
axis, slow slots near the end). Fast slots behave like short-term memory that
tracks recent chunks; slow slots behave like long-term memory that integrates
over the whole document.

This is the multi-resolution / "gist-of-gist" idea (cf. the hierarchical
gist-of-gist construction in "Forget, Then Recall", arXiv:2604.20920, and the
multi-grained representations in SHAREDLLM, arXiv:2603.04759) expressed entirely
within the fixed (B, m, D) state interface, so it needs no access to the chunk
index or to extra buffers. A light cross-slot mixing step lets the slow slots
inform the fast slots (coarse context conditioning fine updates).
"""

import torch
import torch.nn as nn
from torch import Tensor

from models.accumulators.base import StateAccumulatorBase
from models.registry import register


@register("accumulator", "multi_timescale")
class MultiTimescaleAccumulator(StateAccumulatorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)

        # Candidate update transform for the new chunk encoding.
        self.candidate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Per-step input salience gate from [prev_state, new_encoding].
        self.in_gate = nn.Linear(hidden_dim * 2, 1)

        # Cross-slot mixing: every slot can read the others (lets slow slots
        # condition fast slots). Cheap single-head attention over m slots.
        self.mix = nn.MultiheadAttention(hidden_dim, num_heads=1, batch_first=True)
        self.mix_norm = nn.LayerNorm(hidden_dim)

        # Per-slot retention logits spread across timescales: slot 0 retains
        # ~0.12 of its state (fast), the last slot ~0.88 (slow).
        retention_logit = torch.linspace(-2.0, 2.0, num_state_tokens)
        self.retention_logit = nn.Parameter(retention_logit.view(1, num_state_tokens, 1))

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, prev_state: Tensor, new_encoding: Tensor) -> Tensor:
        cand = self.candidate(new_encoding)                       # (B, m, D)

        g = torch.sigmoid(self.in_gate(torch.cat([prev_state, new_encoding], dim=-1)))  # (B, m, 1)
        # Per-slot retention (timescale prior, learned).
        r = torch.sigmoid(self.retention_logit)                   # (1, m, 1)

        # Gated write: fraction g of the candidate, otherwise keep prev_state.
        write = g * cand + (1.0 - g) * prev_state                 # (B, m, 1)*broadcast
        updated = r * prev_state + (1.0 - r) * write              # (B, m, D)

        # Cross-slot mixing so coarse (slow) slots inform fine (fast) slots.
        mixed, _ = self.mix(updated, updated, updated)
        updated = self.mix_norm(updated + mixed)

        return self.norm(updated)
