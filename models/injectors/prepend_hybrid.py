"""
Hybrid prepend injector — soft state + retained raw tokens + chunk.

Concatenates three segments as inputs_embeds:
  [soft state tokens (m) | retained raw tokens (k) | current chunk (C)]

Supports optional memory-type embeddings and gist gating for the
two-lane architecture (gist + fact specialization).

Loss is computed only on chunk positions.
"""

from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch import Tensor

from models.injectors.base import StateInjectorBase
from models.registry import register


@register("injector", "prepend_hybrid")
class PrependHybridInjector(StateInjectorBase):

    def __init__(self, hidden_dim: int, num_state_tokens: int, **kwargs):
        super().__init__(hidden_dim, num_state_tokens)
        self.type_embeddings = None
        self.gist_gate = None

    def set_type_embeddings(self, type_embeddings: nn.Module):
        self.type_embeddings = type_embeddings

    def set_gist_gate(self, gist_gate: nn.Module):
        self.gist_gate = gist_gate

    def prepare_inputs(
        self,
        state_tokens: Tensor,
        chunk_embeds: Tensor,
        chunk_attention_mask: Tensor,
        chunk_position_ids: Tensor,
        state_position_ids: Tensor,
        retained_embeds: Tensor = None,
        retained_position_ids: Tensor = None,
    ) -> Dict[str, Any]:
        B, m, D = state_tokens.shape
        _, C, _ = chunk_embeds.shape
        device = chunk_embeds.device
        mask_dtype = chunk_attention_mask.dtype

        gist = state_tokens
        chunk = chunk_embeds
        fact = retained_embeds

        # Apply gist gate before type embeddings (skip if m=0)
        if self.gist_gate is not None and m > 0:
            gist = self.gist_gate(gist)

        # Apply memory-type embeddings (skip gist if m=0)
        if self.type_embeddings is not None:
            if m > 0:
                gist, chunk, fact = self.type_embeddings(gist, chunk, fact)
            else:
                _, chunk, fact = self.type_embeddings(
                    torch.zeros(B, 1, D, device=device, dtype=chunk.dtype),
                    chunk, fact)
                gist = state_tokens  # keep as (B, 0, D)

        if fact is not None and fact.shape[1] > 0:
            k = fact.shape[1]
            inputs_embeds = torch.cat([gist, fact, chunk], dim=1)
            attention_mask = torch.cat([
                torch.ones(B, m, device=device, dtype=mask_dtype),
                torch.ones(B, k, device=device, dtype=mask_dtype),
                chunk_attention_mask,
            ], dim=1)
            position_ids = torch.arange(
                m + k + C, device=device, dtype=chunk_position_ids.dtype,
            ).unsqueeze(0).expand(B, -1)
            loss_mask = torch.zeros(B, m + k + C, device=device, dtype=torch.bool)
            loss_mask[:, m + k:] = True
        else:
            inputs_embeds = torch.cat([gist, chunk], dim=1)
            attention_mask = torch.cat([
                torch.ones(B, m, device=device, dtype=mask_dtype),
                chunk_attention_mask,
            ], dim=1)
            position_ids = torch.cat(
                [state_position_ids, chunk_position_ids], dim=1
            )
            loss_mask = torch.zeros(B, m + C, device=device, dtype=torch.bool)
            loss_mask[:, m:] = True

        return {
            "inputs_embeds": inputs_embeds,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "_loss_mask": loss_mask,
        }
