"""
E1 / V3-A split-lane head routing (DEC21, O21).

Per-KV-head gates route each attention head of the FROZEN base decoder between two views of the
HASTE read sequence [state m | retained k | chunk C]:

  view E (exact lane)     — the unmodified v2 read: full causal attention over the whole injected
                            sequence (state + re-encoded facts + chunk).
  view S (streaming lane) — attention restricted to {the first n_sink positions} ∪ {the chunk
                            segment}: the sink+recent view (DuoAttention's streaming regime), i.e.
                            what truncation reads, plus a small sink prefix for softmax stability
                            (the attention-sink literature: evicting position-0 destabilizes the
                            normalizer).

Mechanism (per the DEC21-ratified design; code-review r2 verified): wrap each gated decoder
block's `self_attn.forward`; when a layer's gates are MIXED, compute SDPA twice (view E, view S)
with `o_proj` temporarily swapped to Identity, mix the two PRE-o_proj per-head outputs by the
KV-head gate alpha (broadcast over each GQA query-head group), then apply the real `o_proj`.
o_proj is bias-free in Qwen2, so post-hoc mixing at pre-o_proj is exact. Fast paths: alpha all-1
==> call the ORIGINAL forward untouched (byte-identity with v2 — the E1 Step-0 anchor); alpha
all-0 ==> a single call under the streaming mask.

F18 discipline: view S ALWAYS uses an explicit additive 4D mask (never None): received-mask
positions are preserved and the non-streaming keys masked with finfo.min via masked_fill (no
additive overflow). When the received mask is None (the SDPA is_causal path), an explicit causal
mask is constructed first.

Fail-closed (Step-0 scope): mixing with a live KV cache (`past_key_values is not None`) raises —
calling the wrapped attention twice would double-append to the cache (transformers 5.5.4
`Cache.update`). Step-0/PPL/teacher-forced-NIAH are single-forward evals and never hit this;
generation-based cells (RULER) are a Step-1 build item.

Scope: the router is ACTIVE only between `begin_read(prefix_len)` / `end_read()` — HASTEModel
wraps exactly the injected-read base forward with these, so the extraction / re-encode passes
(`_extract_hidden_states`, `_reencode_retained`) and any other base-model use stay ungated.
"""

from typing import List, Optional

import torch
import torch.nn as nn
from torch import Tensor


def _navigate_layers(base_model) -> List[nn.Module]:
    """Find the decoder layer list, navigating a PEFT wrapper if present.

    Mirrors HASTEModel._extract_hidden_states: base.model(.model).layers.
    """
    inner = getattr(base_model, "model", None)
    if inner is not None and hasattr(inner, "model") and not hasattr(inner, "layers"):
        inner = inner.model  # PEFT: base_model.model.model
    if inner is None or not hasattr(inner, "layers"):
        raise ValueError("SplitLaneRouter: could not locate decoder layers on the base model")
    return list(inner.layers)


class SplitLaneRouter:
    """Installs per-KV-head split-lane gates on a frozen decoder's attention modules."""

    ARG_ORDER = ("hidden_states", "position_embeddings", "attention_mask", "past_key_values")

    def __init__(self, base_model, n_sink: int = 16, eps: float = 1e-6):
        cfg = base_model.config
        self.num_layers = cfg.num_hidden_layers
        self.num_heads = cfg.num_attention_heads
        self.num_kv_heads = getattr(cfg, "num_key_value_heads", self.num_heads)
        self.q_per_kv = self.num_heads // self.num_kv_heads
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // self.num_heads)
        self.n_sink = int(n_sink)
        self.eps = float(eps)
        # alpha[l, g] in [0, 1]: 1 = exact lane (v2), 0 = streaming lane. Plain tensor for the
        # inference-only Step-0; Step-1 re-registers it as a trained parameter.
        self.alpha = torch.ones(self.num_layers, self.num_kv_heads)
        self._layers = _navigate_layers(base_model)
        if len(self._layers) != self.num_layers:
            raise ValueError(
                f"SplitLaneRouter: config says {self.num_layers} layers, found {len(self._layers)}")
        self._orig_forwards: Optional[list] = None
        # Read-scope state — set by HASTEModel around the injected-read base forward only.
        self._active = False
        self._prefix_len = 0
        # Telemetry: how many attention calls actually mixed (regression/self-test signal).
        self.calls_total = 0
        self.calls_mixed = 0

    # ── gate / layout control ──

    def set_alpha(self, alpha) -> None:
        """alpha: scalar, (num_kv_heads,), or (num_layers, num_kv_heads); clamped to [0, 1]."""
        a = torch.as_tensor(alpha, dtype=torch.float32)
        if a.dim() == 0:
            a = a.expand(self.num_layers, self.num_kv_heads).clone()
        elif a.dim() == 1:
            a = a.unsqueeze(0).expand(self.num_layers, self.num_kv_heads).clone()
        if a.shape != (self.num_layers, self.num_kv_heads):
            raise ValueError(f"alpha shape {tuple(a.shape)} != ({self.num_layers}, {self.num_kv_heads})")
        self.alpha = a.clamp(0.0, 1.0)

    def begin_read(self, prefix_len: int) -> None:
        self._active = True
        self._prefix_len = max(0, int(prefix_len))

    def end_read(self) -> None:
        self._active = False

    def saturation(self, eps: float = 0.05):
        """(frac_at_1, frac_at_0) — the GATE-COLLAPSE diagnostic (DEC21: pinned in e1_frozen_meta)."""
        a = self.alpha
        return float((a >= 1 - eps).float().mean()), float((a <= eps).float().mean())

    # ── install / uninstall ──

    def install(self) -> None:
        if self._orig_forwards is not None:
            raise RuntimeError("SplitLaneRouter already installed")
        self._orig_forwards = []
        for li, layer in enumerate(self._layers):
            attn = layer.self_attn
            orig = attn.forward
            self._orig_forwards.append(orig)
            attn.forward = self._make_wrapper(li, attn, orig)

    def uninstall(self) -> None:
        if self._orig_forwards is None:
            return
        for layer, orig in zip(self._layers, self._orig_forwards):
            layer.self_attn.forward = orig
        self._orig_forwards = None

    # ── masks ──

    def _streaming_mask(self, received_mask, S_q: int, K: int, dtype, device) -> Tensor:
        """Explicit additive 4D mask for view S. NEVER None (F18).

        Streaming-visible keys j (absolute index in the read sequence): j < n_sink OR
        j >= prefix_len. Non-streaming keys are masked with finfo.min via masked_fill on top of
        the base mask (the received additive mask, or an explicit causal one if None was
        received) — masked_fill, not addition, so there is no -inf overflow.
        """
        neg = torch.finfo(dtype).min
        if received_mask is None:
            if S_q == K:
                base = torch.full((S_q, K), neg, device=device, dtype=dtype)
                base = torch.triu(base, diagonal=1).view(1, 1, S_q, K)
            elif S_q == 1:
                base = torch.zeros(1, 1, 1, K, device=device, dtype=dtype)
            else:  # decode with q_len > 1: causal band ending at K
                base = torch.full((S_q, K), neg, device=device, dtype=dtype)
                base = torch.triu(base, diagonal=1 + (K - S_q)).view(1, 1, S_q, K)
        else:
            base = received_mask.clone()
            if base.dtype != dtype:
                base = base.to(dtype)
        j = torch.arange(K, device=device)
        disallowed = ~((j < self.n_sink) | (j >= self._prefix_len))  # (K,)
        if not bool(disallowed.any()):
            return base
        return base.masked_fill(disallowed.view(1, 1, 1, K), neg)

    # ── the wrapper ──

    def _make_wrapper(self, layer_idx: int, attn_module: nn.Module, orig_forward):
        router = self

        def wrapped(*args, **kwargs):
            # Normalize positional args onto names (transformers 5.5.4 Qwen2Attention order).
            for name, val in zip(router.ARG_ORDER, args):
                kwargs[name] = val
            hidden_states = kwargs["hidden_states"]
            attention_mask = kwargs.get("attention_mask", None)
            past = kwargs.get("past_key_values", None)

            a = router.alpha[layer_idx].to(device=hidden_states.device)
            router.calls_total += 1

            # Pass-through: router inactive (extract/re-encode/other passes) or all-exact gates.
            if (not router._active) or bool((a >= 1 - router.eps).all()):
                return orig_forward(**kwargs)

            # Fail CLOSED on ANY live cache in a non-pass-through path (Step-0 scope): the dual
            # call would double-append this layer's K/V (Cache.update), and dropping the cache
            # would silently orphan this layer's history for any later decode step — either way
            # generation is corrupted, so we refuse at the first gated forward. HASTEModel's
            # forward_chunk requests use_cache=False when a router is attached, so the
            # teacher-forced single-forward evals (PPL / NIAH-EM) never carry a cache here.
            # Generation-based cells (RULER) are a Step-1 build item — see e1_frozen_meta.json.
            if past is not None:
                raise RuntimeError(
                    "SplitLaneRouter: gated attention with a live KV cache is not supported in "
                    "the Step-0 build (teacher-forced single-forward evals only; forward_chunk "
                    "sets use_cache=False). Generation is a Step-1 build item.")

            B, S_q, _ = hidden_states.shape
            K = S_q
            mask_s = router._streaming_mask(
                attention_mask, S_q, K, hidden_states.dtype, hidden_states.device)

            # All-streaming fast path: one call under the streaming mask.
            if bool((a <= router.eps).all()):
                router.calls_mixed += 1
                kw = dict(kwargs)
                kw["attention_mask"] = mask_s
                return orig_forward(**kw)

            router.calls_mixed += 1
            orig_oproj = attn_module.o_proj
            attn_module.o_proj = nn.Identity()
            try:
                out_e, w_e = orig_forward(**kwargs)
                kw_s = dict(kwargs)
                kw_s["attention_mask"] = mask_s
                out_s, _ = orig_forward(**kw_s)
            finally:
                attn_module.o_proj = orig_oproj

            nh, hd = router.num_heads, router.head_dim
            a_q = a.repeat_interleave(router.q_per_kv).to(dtype=out_e.dtype)  # (num_heads,)
            mix = (out_e.view(B, S_q, nh, hd) * a_q.view(1, 1, nh, 1)
                   + out_s.view(B, S_q, nh, hd) * (1.0 - a_q).view(1, 1, nh, 1)).view(B, S_q, nh * hd)
            return orig_oproj(mix), w_e

        return wrapped


def attach_split_lane(haste_model, n_sink: int = 16) -> SplitLaneRouter:
    """Create + install a router on a HASTEModel's base model and register it so
    HASTEModel.forward_chunk scopes it to the injected-read forward (begin_read/end_read)."""
    router = SplitLaneRouter(haste_model.base_model, n_sink=n_sink)
    router.install()
    haste_model.split_lane_router = router
    return router
