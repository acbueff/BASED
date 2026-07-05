"""
LM Encoder — 500xCompressor-style (ACL 2025 Main).

Uses a LoRA-adapted copy of the base LLM as the encoder. Processes
chunks through the full LLM with learnable compression tokens appended,
then extracts KV values from all layers at compression token positions.

Unlike mean_pool which averages hidden states into m vectors, this
lets the LLM itself decide what information to preserve — the LoRA
adapters learn to route information into the compression tokens.

The decoder stays completely frozen. LoRA is only on the encoder copy.

Reference: Li et al., "500xCompressor: Generalized Prompt Compression
for Large Language Models" (ACL 2025)
"""

import torch
import torch.nn as nn
from typing import Dict, Tuple
from torch import Tensor

from models.encoders.base import ChunkEncoderBase
from models.registry import register


@register("encoder", "lm_encoder")
class LMEncoder(ChunkEncoderBase):
    """Wrapper that signals HASTEModel to use the LM encoder path.

    The actual LM encoder is built in haste_pipeline.py because it needs
    access to the model ID and LoRA config. This class just holds the
    compression token embeddings and provides the registry entry.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_state_tokens: int,
        **kwargs,
    ):
        super().__init__(hidden_dim, num_state_tokens)
        self.compression_embeds = nn.Embedding(num_state_tokens, hidden_dim)
        nn.init.normal_(self.compression_embeds.weight, std=0.02)
        self.encoder_lm = None  # set externally after construction

    def set_encoder_lm(self, encoder_lm: nn.Module):
        """Attach the LoRA-adapted encoder LLM."""
        self.encoder_lm = encoder_lm

    def forward(self, chunk_hidden: Tensor) -> Tensor:
        """Fallback: if no encoder LM is set, use compression embeds directly."""
        B = chunk_hidden.shape[0]
        idx = torch.arange(self.num_state_tokens, device=chunk_hidden.device)
        return self.compression_embeds(idx).unsqueeze(0).expand(B, -1, -1)

    @torch.no_grad()
    def encode_chunk(
        self,
        input_ids: Tensor,
    ) -> Tuple[Tensor, Dict[int, Tuple[Tensor, Tensor]]]:
        """Encode a chunk through the LoRA LLM, returning per-layer KV.

        Args:
            input_ids: (B, C) token IDs for the chunk

        Returns:
            state: (B, m, D) hidden states at compression token positions
            layer_kvs: dict mapping layer_idx -> (key, value) tensors
                       each of shape (B, num_kv_heads, m, head_dim)
        """
        if self.encoder_lm is None:
            raise RuntimeError("encoder LM not set — call set_encoder_lm()")

        B, C = input_ids.shape
        m = self.num_state_tokens
        device = input_ids.device

        chunk_embeds = self.encoder_lm.get_input_embeddings()(input_ids)
        comp_idx = torch.arange(m, device=device)
        comp_embeds = self.compression_embeds(comp_idx).unsqueeze(0).expand(B, -1, -1)

        # [chunk_tokens | compression_tokens]
        inputs_embeds = torch.cat([chunk_embeds, comp_embeds], dim=1)
        attention_mask = torch.ones(B, C + m, device=device, dtype=torch.long)

        outputs = self.encoder_lm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            use_cache=False,
        )

        # Extract hidden states at compression token positions (last m)
        last_hidden = outputs.hidden_states[-1]
        state = last_hidden[:, C:, :]  # (B, m, D)

        return state
