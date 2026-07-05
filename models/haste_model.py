"""
HASTE Model — Composition class.

Assembles encoder + accumulator + injector + position from registry,
wraps a frozen base model, and provides forward_chunk() for training.
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from transformers import PreTrainedModel

from models.registry import build, get_class

# Ensure components are registered by importing their modules
import models.encoders  # noqa: F401
import models.accumulators  # noqa: F401
import models.injectors  # noqa: F401
import models.position  # noqa: F401


LAYER_FRACTION_MAP = {
    "embed": 0,
    "quarter": 0.25,
    "half": 0.5,
    "three_quarter": 0.75,
    "final": 1.0,
}


def _resolve_layer_index(extraction_layer: str, num_layers: int) -> int:
    if extraction_layer in LAYER_FRACTION_MAP:
        frac = LAYER_FRACTION_MAP[extraction_layer]
        return max(0, min(num_layers - 1, int(frac * num_layers)))
    try:
        return int(extraction_layer)
    except ValueError:
        raise ValueError(
            f"Unknown extraction_layer '{extraction_layer}'. "
            f"Use one of {list(LAYER_FRACTION_MAP.keys())} or an integer."
        )


class HASTEModel(nn.Module):

    def __init__(
        self,
        base_model: PreTrainedModel,
        encoder_type: str,
        accumulator_type: str,
        injector_type: str,
        position_scheme: str,
        num_state_tokens: int,
        chunk_size: int,
        extraction_layer: str = "half",
        encoder_kwargs: Optional[Dict] = None,
        accumulator_kwargs: Optional[Dict] = None,
        injector_kwargs: Optional[Dict] = None,
        position_kwargs: Optional[Dict] = None,
    ):
        super().__init__()

        self.base_model = base_model
        self.num_state_tokens = num_state_tokens
        self.chunk_size = chunk_size
        hidden_dim = base_model.config.hidden_size
        num_layers = base_model.config.num_hidden_layers
        self.hidden_dim = hidden_dim
        self.extraction_layer_idx = _resolve_layer_index(extraction_layer, num_layers)
        self.reencode_retained = False
        self.reencode_layers = 14
        # M2 (DEC15 / C3): block-form re-encode mask. None ⇒ the current DENSE causal re-encode
        # (unchanged; F21/O11/M1 reproduce). An int (64) gates the block-band path in
        # _reencode_retained: retained tokens are re-encoded under an EXPLICIT additive
        # block-causal mask (intra-block causal; cross-block = finfo.min), with block ids derived
        # from the retained tokens' ABSOLUTE positions (retained_positions // reencode_block_size),
        # robust to M1-dedup'd partial boundary blocks.
        self.reencode_block_size = None
        # Attention backend of the frozen base model. The read/re-encode passes
        # need a backend-aware causal mask: the SDPA all-ones helper returns None
        # (fine for SDPA's is_causal path) but eager reads None as no mask.
        self._attn_impl = getattr(base_model.config, "_attn_implementation", "sdpa")

        # Freeze base model (preserve LoRA params if PEFT is applied)
        is_peft = hasattr(base_model, "peft_config")
        if is_peft:
            for name, param in self.base_model.named_parameters():
                if "lora_" not in name:
                    param.requires_grad = False
        else:
            for param in self.base_model.parameters():
                param.requires_grad = False

        # Build components from registry
        self.encoder = build(
            "encoder", encoder_type,
            hidden_dim=hidden_dim,
            num_state_tokens=num_state_tokens,
            **(encoder_kwargs or {}),
        )
        self.accumulator = build(
            "accumulator", accumulator_type,
            hidden_dim=hidden_dim,
            num_state_tokens=num_state_tokens,
            **(accumulator_kwargs or {}),
        )
        self.injector = build(
            "injector", injector_type,
            hidden_dim=hidden_dim,
            num_state_tokens=num_state_tokens,
            num_layers=num_layers,
            num_kv_heads=getattr(base_model.config, "num_key_value_heads", 2),
            head_dim=hidden_dim // base_model.config.num_attention_heads,
            **(injector_kwargs or {}),
        )
        self.position = build(
            "position", position_scheme,
            num_state_tokens=num_state_tokens,
            hidden_dim=hidden_dim,
            **(position_kwargs or {}),
        )

        # Two-lane memory support (initialized via enable_two_lane)
        self._memory_dropout_mode = None  # None | "gist_only" | "fact_only" | "neither"

    def enable_two_lane(self, use_type_embeddings=True, use_gist_gate=False, gist_gate_bottleneck=256):
        """Enable two-lane memory with type embeddings and optional gist gate."""
        from models.memory_types import MemoryTypeEmbedding, GistGate
        ref_param = next(self.encoder.parameters())
        dev, dt = ref_param.device, ref_param.dtype
        if use_type_embeddings:
            te = MemoryTypeEmbedding(self.hidden_dim).to(device=dev, dtype=dt)
            self.type_embeddings = te
            if hasattr(self.injector, 'set_type_embeddings'):
                self.injector.set_type_embeddings(te)
        if use_gist_gate:
            gg = GistGate(self.hidden_dim, bottleneck=gist_gate_bottleneck).to(device=dev, dtype=dt)
            self.gist_gate = gg
            if hasattr(self.injector, 'set_gist_gate'):
                self.injector.set_gist_gate(gg)

    def set_memory_dropout(self, mode: str = None):
        """Set memory dropout mode.

        Args:
            mode: None (both lanes), "gist_only", "fact_only", "neither",
                  "fact_only_remove" (gist physically removed),
                  "gist_only_remove" (facts physically removed)
        """
        self._memory_dropout_mode = mode

    def get_fingerprint(self) -> Dict[str, str]:
        """Component fingerprint for experiment logging."""
        return {
            "encoder_class": type(self.encoder).__name__,
            "accumulator_class": type(self.accumulator).__name__,
            "injector_class": type(self.injector).__name__,
            "position_class": type(self.position).__name__,
        }

    def trainable_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def init_state(self, batch_size: int, device: str = "cuda") -> Tensor:
        """Initialize the accumulated state to zeros."""
        return torch.zeros(
            batch_size,
            self.num_state_tokens,
            self.hidden_dim,
            device=device,
            dtype=torch.bfloat16,
        )

    def _read_attention_mask(self, B: int, S: int, hidden: Tensor, device):
        """Backend-aware causal mask for read/re-encode passes.

        SDPA: reuse the stock all-ones helper (returns None -> is_causal path),
        preserving the exact canonical SDPA numbers. Eager (and any non-SDPA
        backend): build an explicit additive causal mask (0 on/below diagonal,
        finfo.min above), because eager reads a None mask as no masking and would
        otherwise re-encode the fact tokens bidirectionally — collapsing
        retrieval. An explicit additive mask is also valid for SDPA, but we keep
        the helper path for SDPA to guarantee byte-identical prior results.
        """
        if self._attn_impl == "sdpa":
            from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask_for_sdpa
            return _prepare_4d_causal_attention_mask_for_sdpa(
                attention_mask=torch.ones(B, S, device=device, dtype=torch.long),
                input_shape=(B, S), inputs_embeds=hidden, past_key_values_length=0,
            )
        if self._attn_impl == "eager":
            cm = torch.full((S, S), torch.finfo(hidden.dtype).min,
                            device=device, dtype=hidden.dtype)
            return torch.triu(cm, diagonal=1).view(1, 1, S, S)
        # flash_attention_2 / other: rely on the backend's own causal handling
        return None

    def _block_causal_mask(self, block_ids: Tensor, hidden: Tensor, device) -> Tensor:
        """Explicit additive block-causal mask for the block-form re-encode (M2 / C3).

        Token i attends to token j IFF (a) i and j are in the SAME block AND (b) j <= i
        (intra-block causal). Everything else — different blocks, OR same block but j > i —
        is masked with torch.finfo(hidden.dtype).min.

        F18-CRITICAL (silent-collapse hazard): this is an EXPLICIT additive mask, NEVER
        all-ones / None. A None or all-zeros mask would re-encode the fact tokens with full
        bidirectional cross-block attention, collapsing retrieval (the F18 class). The block
        structure cannot use SDPA's `is_causal` shortcut (it is not a single causal band), so
        the explicit additive mask is mandatory for BOTH SDPA and eager.

        Args:
            block_ids: (S,) or (1, S) LongTensor — the block id of each retained token, derived
                from ABSOLUTE positions as `retained_positions // reencode_block_size`. Robust to
                M1-dedup'd partial boundary blocks (a partial block is simply a smaller diagonal
                sub-block; the abs-position derivation keeps cross-block entries masked).
            hidden: (B, S, D) — only its dtype is used (for finfo.min and the mask dtype).
            device: tensor device for the returned mask.

        Returns:
            mask: (1, 1, S, S) additive mask (0.0 where attendable, finfo.min where masked).
        """
        bids = block_ids.flatten().to(device)
        S = bids.shape[0]
        neg = torch.finfo(hidden.dtype).min
        # same-block (S, S) boolean
        same_block = bids.unsqueeze(0) == bids.unsqueeze(1)      # (S, S): [query i, key j]
        # causal: key j <= query i
        ar = torch.arange(S, device=device)
        causal = ar.unsqueeze(1) >= ar.unsqueeze(0)              # (S, S): i (row) >= j (col)
        attendable = same_block & causal
        mask = torch.full((S, S), neg, device=device, dtype=hidden.dtype)
        mask = mask.masked_fill(attendable, 0.0)
        return mask.view(1, 1, S, S)

    def _extract_hidden_states(self, input_ids: Tensor, position_ids: Optional[Tensor] = None) -> Tensor:
        """Extract hidden states at the configured layer.

        Uses truncated forward (embedding + layers[0:L]) when the base model
        exposes a .model.layers attribute (Qwen2, Llama, Mistral, Gemma).
        Falls back to full forward + output_hidden_states otherwise.
        Truncated forward skips layers past the extraction point, roughly
        halving read-pass FLOPs when extracting at the midpoint.

        position_ids: (B, S) RoPE positions. Default arange(S). The M1 boundary-overlap path
            passes arange(S) - overlap_len so the chunk-proper tokens score at their NATIVE
            [0..C-1] positions (the trained/non-overlap distribution) while the left-overlap
            context tokens sit at preceding (negative) positions — this gives the boundary needle
            left context WITHOUT a +overlap_len RoPE shift on the scored tokens (removes the
            position-shift confound, code-review r2; the shift would otherwise conflate the
            left-context mechanism with position-OOD for the F23/O12 -> bisection attribution).
        """
        # Navigate through PEFT wrapper if present
        inner = getattr(self.base_model, "model", None)
        if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
            inner = inner.model  # PEFT: base_model.model.model
        has_layers = (
            inner is not None
            and hasattr(inner, "embed_tokens")
            and hasattr(inner, "layers")
            and self.extraction_layer_idx < len(inner.layers)
        )

        with torch.no_grad():
            if has_layers:
                hidden = inner.embed_tokens(input_ids)
                B, S = input_ids.shape
                if position_ids is not None:
                    pos_ids = position_ids.to(input_ids.device)
                    if pos_ids.dim() == 1:
                        pos_ids = pos_ids.unsqueeze(0).expand(B, -1)
                else:
                    pos_ids = torch.arange(S, device=input_ids.device).unsqueeze(0).expand(B, -1)
                extra_kwargs = {}
                if hasattr(inner, "rotary_emb"):
                    extra_kwargs["position_embeddings"] = inner.rotary_emb(hidden, pos_ids)
                # Backend-agnostic causal mask. The SDPA helper returns None for
                # an all-ones mask (relying on is_causal=True), but eager layers
                # interpret None as no masking -> bidirectional attention, which
                # corrupts the read pass. An explicit additive causal mask is
                # correct for both SDPA and eager.
                extra_kwargs["attention_mask"] = self._read_attention_mask(
                    B, S, hidden, input_ids.device)
                for i in range(self.extraction_layer_idx):
                    layer_out = inner.layers[i](hidden, **extra_kwargs)
                    hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out
            else:
                outputs = self.base_model(
                    input_ids=input_ids,
                    output_hidden_states=True,
                )
                hidden = outputs.hidden_states[self.extraction_layer_idx]

        return hidden.detach().requires_grad_(True)

    def _get_chunk_embeds(self, input_ids: Tensor) -> Tensor:
        """Get the input embeddings for a chunk (for prepending state tokens)."""
        return self.base_model.get_input_embeddings()(input_ids)

    def _reencode_retained(
        self,
        retained_ids: Tensor,
        num_layers: int = 14,
        retained_positions: Optional[Tensor] = None,
        position_subset: Optional[Tensor] = None,
    ) -> Tensor:
        """Re-encode retained token IDs through L decoder layers.

        Instead of raw embedding lookup, runs retained tokens through the
        first num_layers of the frozen decoder to produce contextualized
        representations that the decoder's retrieval heads can recognize.

        Args:
            retained_ids: (B, k) token IDs of retained tokens
            num_layers: number of decoder layers to process through
            retained_positions: (B, k) ABSOLUTE document positions of the retained tokens. When
                self.reencode_block_size is set (M2), block ids are derived as
                `retained_positions // reencode_block_size` and the re-encode runs under an
                EXPLICIT additive block-causal mask (intra-block causal; cross-block masked,
                F18-safe). None ⇒ the current dense causal re-encode (unchanged).
            position_subset: optional (j,) LongTensor of FLAT indices into the k retained tokens
                (NOT absolute positions). When given, only these rows of the re-encoded tensor are
                returned — used by the F4 per-needle manifold to extract one needle's embeddings.
                The re-encode still runs over ALL k tokens (so context is identical); the gather is
                a post-hoc slice. None ⇒ all k rows returned (unchanged).

        Returns:
            contextualized: (B, k, D) re-encoded representations — or (B, j, D) if position_subset.
        """
        inner = getattr(self.base_model, "model", None)
        if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
            inner = inner.model

        with torch.no_grad():
            h = inner.embed_tokens(retained_ids)
            B, S = retained_ids.shape
            pos_ids = torch.arange(S, device=retained_ids.device).unsqueeze(0).expand(B, -1)
            extra_kwargs = {}
            if hasattr(inner, "rotary_emb"):
                extra_kwargs["position_embeddings"] = inner.rotary_emb(h, pos_ids)

            # M2 block-band path: explicit additive block-causal mask (F18-safe), gated on
            # reencode_block_size AND the abs positions. None ⇒ the dense causal mask below.
            if self.reencode_block_size is not None and retained_positions is not None:
                block_ids = (retained_positions.flatten().to(retained_ids.device)
                             // self.reencode_block_size).long()
                extra_kwargs["attention_mask"] = self._block_causal_mask(
                    block_ids, h, retained_ids.device)
            else:
                # Backend-agnostic causal mask (see _extract_hidden_states): an
                # explicit additive causal mask keeps eager layers causal, where the
                # SDPA helper's None would otherwise yield bidirectional re-encoding.
                extra_kwargs["attention_mask"] = self._read_attention_mask(
                    B, S, h, retained_ids.device)

            n = min(num_layers, len(inner.layers))
            for i in range(n):
                layer_out = inner.layers[i](h, **extra_kwargs)
                h = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        h = h.detach()
        if position_subset is not None:
            sub = position_subset.to(h.device).long()
            h = h[:, sub, :]
        return h

    def _reencode_with_full_context(
        self,
        all_prefix_ids: Tensor,
        selected_positions: Tensor,
        num_layers: int = 14,
    ) -> Tensor:
        """Re-encode ALL prefix tokens together, extract at selected positions.

        Unlike _reencode_retained (which processes only the k selected tokens
        in isolation), this method processes the full prefix with mutual
        self-attention context. The selected positions then get rich
        contextualized representations that retrieval heads can recognize.

        Args:
            all_prefix_ids: (B, N) ALL token IDs from processed prefix chunks
            selected_positions: (B, k) document positions of retained tokens
                                (indices into all_prefix_ids)
            num_layers: number of decoder layers to process through

        Returns:
            contextualized: (B, k, D) re-encoded representations at selected positions
        """
        inner = getattr(self.base_model, "model", None)
        if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
            inner = inner.model

        with torch.no_grad():
            h = inner.embed_tokens(all_prefix_ids)
            B, N, D = h.shape
            pos_ids = torch.arange(N, device=all_prefix_ids.device).unsqueeze(0).expand(B, -1)
            extra_kwargs = {}
            if hasattr(inner, "rotary_emb"):
                extra_kwargs["position_embeddings"] = inner.rotary_emb(h, pos_ids)

            n = min(num_layers, len(inner.layers))
            for i in range(n):
                layer_out = inner.layers[i](h, **extra_kwargs)
                h = layer_out[0] if isinstance(layer_out, tuple) else layer_out

            # Extract hidden states at selected positions
            k = selected_positions.shape[1]
            # Clamp positions to valid range
            safe_pos = selected_positions.clamp(0, N - 1)
            idx = safe_pos.unsqueeze(-1).expand(-1, -1, D)  # (B, k, D)
            retained_hidden = torch.gather(h, 1, idx)

        return retained_hidden.detach()

    def forward_chunk(
        self,
        input_ids: Tensor,
        prev_state: Tensor,
        chunk_idx: int = 0,
        return_chunk_hidden: bool = False,
        retained_ids: Optional[Tensor] = None,
        retained_positions: Optional[Tensor] = None,
        reencode_retained: bool = False,
        reencode_layers: int = 14,
        _precomputed_retained_embeds: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor, Tensor]:
        """
        Process a single chunk with HASTE.

        Args:
            input_ids: (batch, chunk_size) — token IDs for this chunk
            prev_state: (batch, m, hidden_dim) — accumulated state from prior chunks
            chunk_idx: which chunk this is (for position scheme)
            return_chunk_hidden: if True, returns chunk_hidden as 4th element
            retained_ids: (batch, k) — token IDs of retained raw tokens from prior chunks
            retained_positions: (batch, k) — original document positions of retained tokens

        Returns:
            logits: (batch, seq_len, vocab_size) — full logits
            updated_state: (batch, m, hidden_dim) — new accumulated state
            loss_mask: (batch, seq_len) — True for positions to include in loss
            chunk_hidden: (batch, chunk_size, hidden_dim) — only if return_chunk_hidden=True
        """
        B, C = input_ids.shape
        m = self.num_state_tokens
        device = input_ids.device

        # 1-2. LM encoder path: use the LoRA LLM to produce state directly
        use_lm_encoder = (
            hasattr(self.encoder, "encoder_lm")
            and self.encoder.encoder_lm is not None
        )
        if use_lm_encoder:
            new_encoding = self.encoder.encode_chunk(input_ids)
            chunk_hidden = None
        else:
            # Standard path: extract hidden states, then encode
            chunk_hidden = self._extract_hidden_states(input_ids)  # (B, C, D)

        # 2. Encode chunk → m summary vectors (skip if LM encoder already did it)
        if not use_lm_encoder:
            new_encoding = self.encoder(chunk_hidden)  # (B, m, D)

        # 3. Accumulate state
        updated_state = self.accumulator(prev_state, new_encoding)  # (B, m, D)

        # 3b. Apply learned position embeddings (no-op for most schemes)
        injected_state = self.position.apply_position_embedding(updated_state)

        # 4. Assign positions
        state_position_ids = self.position.assign_positions(
            batch_size=B, chunk_idx=chunk_idx,
            chunk_size=C, device=device,
        )  # (B, m)
        chunk_start = self.position.get_chunk_start_position(chunk_idx, C)
        chunk_position_ids = torch.arange(
            chunk_start, chunk_start + C, device=device
        ).unsqueeze(0).expand(B, -1)  # (B, C)

        # 5. Get chunk embeddings and prepare injected inputs
        chunk_embeds = self._get_chunk_embeds(input_ids)  # (B, C, D)
        chunk_attention_mask = torch.ones(B, C, device=device, dtype=torch.long)

        # 5b. Get retained token embeddings if provided
        retained_embeds = None
        if _precomputed_retained_embeds is not None:
            retained_embeds = _precomputed_retained_embeds
        elif retained_ids is not None and retained_ids.shape[1] > 0:
            _reencode = reencode_retained or self.reencode_retained
            _reencode_L = reencode_layers if reencode_retained else self.reencode_layers
            if _reencode:
                # Thread retained_positions so the M2 block-band path can derive block ids from
                # ABSOLUTE positions (no-op when reencode_block_size is None → dense causal).
                retained_embeds = self._reencode_retained(
                    retained_ids, _reencode_L, retained_positions=retained_positions)
            else:
                retained_embeds = self._get_chunk_embeds(retained_ids)

        # Memory dropout for two-lane training
        # "zero" modes: zero out embeddings but keep positions (for training gradients)
        # "remove" modes: physically remove positions from sequence (for clean eval)
        remove_gist = False
        remove_fact = False
        if self._memory_dropout_mode == "gist_only":
            retained_embeds = None
        elif self._memory_dropout_mode == "fact_only":
            injected_state = torch.zeros_like(injected_state)
        elif self._memory_dropout_mode == "neither":
            injected_state = torch.zeros_like(injected_state)
            retained_embeds = None
        elif self._memory_dropout_mode == "fact_only_remove":
            remove_gist = True
        elif self._memory_dropout_mode == "gist_only_remove":
            remove_fact = True

        if remove_gist:
            # Skip gist state entirely — only [fact | chunk] or [chunk]
            inject_kwargs = dict(
                state_tokens=torch.zeros(B, 0, self.hidden_dim, device=device,
                                         dtype=injected_state.dtype),
                chunk_embeds=chunk_embeds,
                chunk_attention_mask=chunk_attention_mask,
                chunk_position_ids=chunk_position_ids,
                state_position_ids=torch.zeros(B, 0, device=device, dtype=chunk_position_ids.dtype),
            )
            if retained_embeds is not None:
                inject_kwargs["retained_embeds"] = retained_embeds
                inject_kwargs["retained_position_ids"] = retained_positions
        elif remove_fact:
            inject_kwargs = dict(
                state_tokens=injected_state,
                chunk_embeds=chunk_embeds,
                chunk_attention_mask=chunk_attention_mask,
                chunk_position_ids=chunk_position_ids,
                state_position_ids=state_position_ids,
            )
            # No retained_embeds
        else:
            inject_kwargs = dict(
                state_tokens=injected_state,
                chunk_embeds=chunk_embeds,
                chunk_attention_mask=chunk_attention_mask,
                chunk_position_ids=chunk_position_ids,
                state_position_ids=state_position_ids,
            )
            if retained_embeds is not None:
                inject_kwargs["retained_embeds"] = retained_embeds
                inject_kwargs["retained_position_ids"] = retained_positions

        model_inputs = self.injector.prepare_inputs(**inject_kwargs)

        # 6. Forward through base model (base weights frozen, but graph flows
        #    from logits back through state_tokens → encoder/accumulator)
        injector_loss_mask = model_inputs.pop("_loss_mask", None)
        model_inputs.pop("_kv_injection", None)
        # E1 / V3-A split-lane routing (DEC21/O21): scope the per-KV-head gates to EXACTLY this
        # injected-read forward. prefix_len = everything before the chunk segment (the chunk is
        # always the LAST segment under prepend_hybrid), derived from the assembled sequence so
        # dropout/remove modes are handled for free. Byte-neutral when no router is attached.
        _slr = getattr(self, "split_lane_router", None)
        if _slr is not None:
            _seq = model_inputs.get("inputs_embeds", model_inputs.get("input_ids"))
            _slr.begin_read(prefix_len=_seq.shape[1] - C)
            # No internal cache during a gated read: the router fails closed on any live cache
            # (dual-call double-append hazard); logits are unaffected by use_cache.
            model_inputs["use_cache"] = False
        try:
            outputs = self.base_model(**model_inputs)
        finally:
            if _slr is not None:
                _slr.end_read()
        logits = outputs.logits  # (B, seq_len, vocab_size)

        # 7. Loss mask: use injector-provided mask if available,
        #    otherwise default to prefix layout (state tokens first)
        if injector_loss_mask is not None:
            loss_mask = injector_loss_mask
        else:
            loss_mask = torch.zeros(B, m + C, device=device, dtype=torch.bool)
            loss_mask[:, m:] = True

        if return_chunk_hidden:
            return logits, updated_state, loss_mask, chunk_hidden
        return logits, updated_state, loss_mask
