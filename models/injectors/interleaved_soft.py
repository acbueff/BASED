"""
Interleaved soft-token injector.

Inserts state tokens WITHIN the chunk at regular intervals instead of
prepending them all at position 0. This reduces the maximum RoPE distance
between any chunk token and its nearest state token from C to C/(2m).

Layout: [chunk_group_0, state_0, chunk_group_1, state_1, ..., chunk_group_{m-1}, state_{m-1}]
Total sequence length: C + m (same as prepend_soft)

Activation Beacon (ICLR 2025) showed interleaved placement outperforms
appended placement by 5.3 points (40.5 vs 35.2).
"""

import torch
from typing import Dict, Any
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "interleaved_soft")
class InterleavedSoftInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
    ) -> Dict[str, Any]:
        B, m, D = state_tokens.shape
        _, C, _ = chunk_embeds.shape
        device = chunk_embeds.device

        group_size = C // m
        remainder = C % m

        embeds_parts = []
        mask_parts = []
        loss_mask_parts = []
        pos = 0

        for i in range(m):
            g = group_size + (1 if i < remainder else 0)
            embeds_parts.append(chunk_embeds[:, pos:pos + g, :])
            mask_parts.append(torch.ones(B, g, device=device, dtype=chunk_attention_mask.dtype))
            loss_mask_parts.append(torch.ones(B, g, device=device, dtype=torch.bool))

            embeds_parts.append(state_tokens[:, i:i+1, :])
            mask_parts.append(torch.ones(B, 1, device=device, dtype=chunk_attention_mask.dtype))
            loss_mask_parts.append(torch.zeros(B, 1, device=device, dtype=torch.bool))

            pos += g

        inputs_embeds = torch.cat(embeds_parts, dim=1)
        attention_mask = torch.cat(mask_parts, dim=1)
        loss_mask = torch.cat(loss_mask_parts, dim=1)

        seq_len = inputs_embeds.shape[1]
        position_ids = torch.arange(seq_len, device=device).unsqueeze(0).expand(B, -1)

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "_loss_mask": loss_mask,
        }
