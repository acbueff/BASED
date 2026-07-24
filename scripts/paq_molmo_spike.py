#!/usr/bin/env python
"""Phase-0 feasibility spike for porting PAQ-KV mechanics to Molmo-7B-D.

This script has two explicit modes:
  --selftest : CPU-only pure-logic checks (no model load, no network).
  --spike    : GPU feasibility probe on a minimal real multimodal input.

The spike prints and writes:
  - research/paq_molmo_spike.log
  - research/paq_molmo_spike.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import torch


MID = "allenai/Molmo-7B-D-0924"
OUT_JSON = Path("research/paq_molmo_spike.json")
OUT_LOG = Path("research/paq_molmo_spike.log")
MAX_NEW = 20
BLOCK_SIZE = 64
KEEP_BLOCK_RATIO = 0.05
T2A_MAX_ABS_TOL = 1e-3


def _force_ipv4() -> None:
    orig = socket.getaddrinfo

    def _ipv4_only(host: str, *args: Any, **kwargs: Any):
        rows = [r for r in orig(host, *args, **kwargs) if r[0] == socket.AF_INET]
        return rows or orig(host, *args, **kwargs)

    socket.getaddrinfo = _ipv4_only  # type: ignore[assignment]


def _set_offline_env() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _as_bool_tensor(values: Iterable[bool], device: torch.device) -> torch.Tensor:
    return torch.tensor(list(values), dtype=torch.bool, device=device)


def _allow_to_additive_bias(allow: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Convert bool allow-mask to additive attention bias (0 or finfo.min)."""
    neg = torch.finfo(dtype).min
    z = torch.zeros((), dtype=dtype, device=device)
    n = torch.full((), neg, dtype=dtype, device=device)
    return torch.where(allow, z, n)


def _build_restricted_allow_matrix(
    ctx_allowed: torch.Tensor,
    ctx_end: int,
    total_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Build full [total_len,total_len] boolean causal+restricted allow matrix.

    Rows in [ctx_end, total_len) are query rows (question/suffix/new decode tokens).
    For these rows, context columns [0, ctx_end) are controlled by `ctx_allowed`.
    """
    if ctx_allowed.dtype != torch.bool:
        raise TypeError("ctx_allowed must be bool tensor")
    if ctx_allowed.numel() != ctx_end:
        raise ValueError(f"ctx_allowed len={ctx_allowed.numel()} but ctx_end={ctx_end}")
    if total_len < ctx_end:
        raise ValueError(f"total_len={total_len} must be >= ctx_end={ctx_end}")

    causal = torch.tril(torch.ones((total_len, total_len), dtype=torch.bool, device=device))
    if total_len > ctx_end:
        q_rows = torch.arange(ctx_end, total_len, device=device)
        causal[q_rows[:, None], torch.arange(ctx_end, device=device)[None, :]] = ctx_allowed[None, :]
    return causal


def _build_restricted_attention_bias(
    ctx_allowed: torch.Tensor,
    ctx_end: int,
    total_len: int,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    allow2d = _build_restricted_allow_matrix(ctx_allowed=ctx_allowed, ctx_end=ctx_end, total_len=total_len, device=device)
    return _allow_to_additive_bias(allow2d.view(1, 1, total_len, total_len), dtype=dtype, device=device)


def _find_subsequence(haystack: List[int], needle: List[int]) -> int:
    if not needle:
        return -1
    lim = len(haystack) - len(needle) + 1
    for i in range(max(0, lim)):
        if haystack[i : i + len(needle)] == needle:
            return i
    return -1


def _image_paths() -> List[Path]:
    env = os.getenv("PAQ_MOLMO_SPIKE_IMAGES", "").strip()
    if env:
        out = [Path(p.strip()) for p in env.split(",") if p.strip()]
        out = [p for p in out if p.exists()]
        if out:
            return out[:2]

    base = Path("data/mmlongbench/mmlb_image")
    if not base.exists():
        return []
    files: List[Path] = []
    for pat in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        files.extend(base.rglob(pat))
    files = sorted({p.resolve() for p in files})
    return files[:2]


def _extract_visual_positions(image_input_idx: torch.Tensor, ctx_end: int) -> List[int]:
    flat = image_input_idx.reshape(-1).tolist()
    out = sorted({int(x) for x in flat if int(x) >= 0 and int(x) < ctx_end})
    return out


def _visual_block_ids(visual_positions: List[int], block_size: int = BLOCK_SIZE) -> List[int]:
    return sorted({p // block_size for p in visual_positions})


def _allowed_ctx_from_kept_visual_blocks(
    ctx_end: int,
    visual_positions: List[int],
    keep_blocks: Sequence[int],
    block_size: int = BLOCK_SIZE,
) -> List[bool]:
    keep = set(int(x) for x in keep_blocks)
    visual_set = set(int(x) for x in visual_positions)
    allowed = [True] * ctx_end  # non-visual context always allowed
    for p in visual_set:
        allowed[p] = (p // block_size) in keep
    return allowed


def _selftest() -> int:
    device = torch.device("cpu")
    dtype = torch.float32

    # Test 1: restricted allow matrix + additive conversion semantics.
    ctx_end = 5
    total_len = 9
    ctx_allowed = _as_bool_tensor([True, False, True, False, True], device=device)
    allow = _build_restricted_allow_matrix(ctx_allowed=ctx_allowed, ctx_end=ctx_end, total_len=total_len, device=device)
    assert allow.shape == (total_len, total_len)

    # Causal validity on pre-context rows.
    for r in range(ctx_end):
        for c in range(total_len):
            expected = c <= r
            assert bool(allow[r, c]) == expected, f"causal mismatch at row={r} col={c}"

    # Restricted context visibility on query rows.
    for r in range(ctx_end, total_len):
        for c in range(ctx_end):
            assert bool(allow[r, c]) == bool(ctx_allowed[c]), f"ctx restriction mismatch row={r} col={c}"
        for c in range(ctx_end, total_len):
            expected = c <= r
            assert bool(allow[r, c]) == expected, f"suffix causal mismatch row={r} col={c}"

    bias = _allow_to_additive_bias(allow.view(1, 1, total_len, total_len), dtype=dtype, device=device)
    neg = torch.finfo(dtype).min
    assert torch.all(bias[allow.view(1, 1, total_len, total_len)] == 0)
    assert torch.all(bias[~allow.view(1, 1, total_len, total_len)] == neg)
    assert torch.isfinite(bias).all()

    # Test 2: block->column helper matches a direct reference.
    ctx_end = 192
    visual_positions = [0, 1, 63, 64, 65, 66, 127, 128, 129, 191]
    keep_blocks = [1]
    got = _allowed_ctx_from_kept_visual_blocks(ctx_end, visual_positions, keep_blocks, block_size=64)
    ref = []
    visual = set(visual_positions)
    for col in range(ctx_end):
        if col not in visual:
            ref.append(True)
        else:
            ref.append((col // 64) in set(keep_blocks))
    assert got == ref

    print("[selftest] PASS - additive-bias semantics and block->column helper validated.")
    return 0


def _get_past_key_values(outputs: Any) -> Sequence[Tuple[torch.Tensor, torch.Tensor]]:
    past = getattr(outputs, "past_key_values", None)
    if past is None:
        raise RuntimeError("Missing past_key_values in model outputs")
    if not isinstance(past, (list, tuple)) or len(past) == 0:
        raise RuntimeError("past_key_values is empty or invalid")
    if not isinstance(past[0], (list, tuple)) or len(past[0]) != 2:
        raise RuntimeError("past_key_values is not legacy tuple[(k,v)] per layer")
    return past


def _batchify_for_model(enc: Dict[str, torch.Tensor], device: torch.device) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for k, v in enc.items():
        if not torch.is_tensor(v):
            v = torch.tensor(v)
        if k in ("input_ids",) and v.dim() == 1:
            v = v.unsqueeze(0)
        elif k in ("images", "image_masks", "image_input_idx") and v.dim() >= 2:
            v = v.unsqueeze(0)
        out[k] = v.to(device)
    return out


def _run_spike() -> int:
    _force_ipv4()
    _set_offline_env()

    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    log_f = OUT_LOG.open("w", encoding="utf-8")

    def emit(msg: str) -> None:
        print(msg, flush=True)
        log_f.write(msg + "\n")
        log_f.flush()

    result: Dict[str, Any] = {
        "reader": MID,
        "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "tests": {},
    }

    try:
        image_paths = _image_paths()
        if not image_paths:
            raise FileNotFoundError(
                "No probe images found. Set PAQ_MOLMO_SPIKE_IMAGES or place images under data/mmlongbench/mmlb_image."
            )
        pil_images = [Image.open(p).convert("RGB") for p in image_paths]
        result["images"] = [str(p) for p in image_paths]

        # transformers 5.5.4 <-> Molmo-2024 remote-code drift shim: newer from_pretrained warmup reads
        # model.all_tied_weights_keys, which Molmo's old PreTrainedModel subclass never sets. A class-level
        # default {} is shadowed by any instance/modern-init assignment, so it only affects models (Molmo) that
        # lack it; it is a memory-estimate path only. Process-local; not persisted.
        import transformers as _tf
        if not hasattr(_tf.PreTrainedModel, "all_tied_weights_keys"):
            _tf.PreTrainedModel.all_tied_weights_keys = {}
            result["shim_all_tied_weights_keys"] = True

        emit(f"[load] processor+model {MID} (offline, trust_remote_code=True)")
        t_load = time.time()
        proc = AutoProcessor.from_pretrained(MID, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            MID,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            device_map="cuda",
        ).eval()
        result["load_s"] = round(time.time() - t_load, 2)
        emit(f"[load] done in {result['load_s']}s")

        question_marker = "\n\nQuestion:"
        prompt = (
            "Context: These are document page images. Use only the page content.\n"
            "Summarize key visual details mentally before answering.\n\n"
            "Question: What object or scene is shown most prominently?\n"
            "Answer in one short sentence."
        )
        enc = proc.process(text=prompt, images=pil_images)
        batch = _batchify_for_model(enc, device=model.device)
        input_ids = batch["input_ids"]
        assert input_ids.dim() == 2 and input_ids.shape[0] == 1
        T = int(input_ids.shape[1])
        pos_full = torch.arange(T, device=model.device, dtype=torch.long).view(1, T)
        result["T"] = T

        ids_list = input_ids[0].tolist()
        marker_candidates = [
            proc.tokenizer.encode(question_marker, add_special_tokens=False),
            proc.tokenizer.encode(" Question:", add_special_tokens=False),
            proc.tokenizer.encode("\nQuestion:", add_special_tokens=False),
        ]
        q_start = -1
        q_marker_ids: List[int] = []
        for cand in marker_candidates:
            idx = _find_subsequence(ids_list, cand)
            if idx >= 0:
                q_start = idx
                q_marker_ids = cand
                break
        if q_start < 0:
            raise RuntimeError("Could not locate question marker tokens in encoded sequence")
        ctx_end = q_start
        suffix_ids = input_ids[:, ctx_end:]
        S = int(suffix_ids.shape[1])
        if S <= 0:
            raise RuntimeError("No suffix/question tokens after context boundary")
        suffix_pos = pos_full[:, ctx_end:]

        image_input_idx = batch["image_input_idx"]
        visual_positions = _extract_visual_positions(image_input_idx=image_input_idx, ctx_end=ctx_end)
        if not visual_positions:
            raise RuntimeError("No visual context positions detected from image_input_idx")

        result.update(
            {
                "ctx_end": ctx_end,
                "suffix_len": S,
                "question_marker_len": len(q_marker_ids),
                "n_visual_ctx_positions": len(visual_positions),
            }
        )
        emit(
            "[input] "
            f"T={T} ctx_end={ctx_end} suffix={S} n_images={len(image_paths)} "
            f"n_visual_ctx={len(visual_positions)}"
        )

        def model_full_forward(position_ids: Optional[torch.Tensor] = None, use_cache: bool = False):
            kwargs = dict(
                input_ids=input_ids,
                images=batch.get("images"),
                image_masks=batch.get("image_masks"),
                image_input_idx=batch.get("image_input_idx"),
                use_cache=use_cache,
                last_logits_only=False,
            )
            if position_ids is not None:
                kwargs["position_ids"] = position_ids
            return model(**kwargs)

        # T0: load + prefill on full [context|question] sequence.
        with torch.no_grad():
            out_t0 = model_full_forward(use_cache=True)
        logits_t0 = out_t0.logits
        past_t0 = _get_past_key_values(out_t0)
        t0_ok = (
            logits_t0.dim() == 3
            and logits_t0.shape[0] == 1
            and logits_t0.shape[1] == T
            and len(past_t0) > 0
            and isinstance(past_t0[0], (tuple, list))
            and len(past_t0[0]) == 2
        )
        result["tests"]["T0"] = {
            "pass": bool(t0_ok),
            "logits_shape": list(logits_t0.shape),
            "n_layers_cache": len(past_t0),
            "layer0_k_shape": list(past_t0[0][0].shape),
            "layer0_v_shape": list(past_t0[0][1].shape),
        }
        emit(
            "[T0] load+prefill "
            f"pass={t0_ok} logits_shape={list(logits_t0.shape)} cache_layers={len(past_t0)}"
        )

        # T1: explicit 1-D position_ids reproduces default argmax.
        with torch.no_grad():
            o_def = model_full_forward(position_ids=None, use_cache=False).logits[0, -1].float()
            o_pos = model_full_forward(position_ids=pos_full, use_cache=False).logits[0, -1].float()
        t1_argmax_match = int(o_def.argmax()) == int(o_pos.argmax())
        t1_max_abs = float((o_def - o_pos).abs().max().item())
        t1_ok = bool(t1_argmax_match)
        result["tests"]["T1"] = {
            "pass": t1_ok,
            "argmax_match": bool(t1_argmax_match),
            "max_abs_logit_diff_last_row": t1_max_abs,
        }
        emit(f"[T1] positions argmax_match={t1_argmax_match} max_abs_logit_diff={t1_max_abs:.6g}")

        def prefill_context_cache() -> Sequence[Tuple[torch.Tensor, torch.Tensor]]:
            with torch.no_grad():
                out = model(
                    input_ids=input_ids[:, :ctx_end],
                    images=batch.get("images"),
                    image_masks=batch.get("image_masks"),
                    image_input_idx=batch.get("image_input_idx"),
                    position_ids=pos_full[:, :ctx_end],
                    use_cache=True,
                    last_logits_only=False,
                )
            return _get_past_key_values(out)

        with torch.no_grad():
            native_full_logits = model_full_forward(position_ids=pos_full, use_cache=False).logits.float()
        native_suffix_logits = native_full_logits[:, ctx_end : ctx_end + S, :]
        native_suffix_argmax = native_suffix_logits.argmax(dim=-1)

        # T2a: all-true additive 4D mask reproduces native on teacher-forced suffix.
        past_ctx = prefill_context_cache()
        ctx_allowed_all = _as_bool_tensor([True] * ctx_end, device=model.device)
        total_len = ctx_end + S
        attn_mask_total = torch.ones((1, total_len), dtype=torch.long, device=model.device)
        bias_all = _build_restricted_attention_bias(
            ctx_allowed=ctx_allowed_all,
            ctx_end=ctx_end,
            total_len=total_len,
            dtype=model.dtype,
            device=model.device,
        )
        with torch.no_grad():
            out_all = model(
                input_ids=suffix_ids,
                attention_mask=attn_mask_total,
                attention_bias=bias_all,
                position_ids=suffix_pos,
                past_key_values=past_ctx,
                use_cache=False,
                last_logits_only=False,
            )
        logits_all = out_all.logits.float()
        arg_all = logits_all.argmax(dim=-1)
        max_abs = float((logits_all - native_suffix_logits).abs().max().item())
        argmax_matches = bool(torch.equal(arg_all, native_suffix_argmax))
        match_count = int((arg_all == native_suffix_argmax).sum().item())
        total_count = int(arg_all.numel())
        t2a_ok = bool(argmax_matches and max_abs <= T2A_MAX_ABS_TOL)
        result["tests"]["T2a"] = {
            "pass": t2a_ok,
            "argmax_matches": argmax_matches,
            "argmax_match_count": match_count,
            "argmax_total": total_count,
            "max_abs_logit_diff": max_abs,
            "tol": T2A_MAX_ABS_TOL,
        }
        emit(
            "[T2a] all-true==native "
            f"pass={t2a_ok} argmax_matches={argmax_matches} "
            f"({match_count}/{total_count}) max_abs_logit_diff={max_abs:.6g}"
        )

        eos_ids: set[int] = set()
        gc_eos = getattr(model.generation_config, "eos_token_id", None)
        if isinstance(gc_eos, (list, tuple)):
            eos_ids.update(int(x) for x in gc_eos)
        elif gc_eos is not None:
            eos_ids.add(int(gc_eos))
        if getattr(proc.tokenizer, "eos_token_id", None) is not None:
            eos_ids.add(int(proc.tokenizer.eos_token_id))

        def decode_with_ctx_mask(ctx_allowed_list: List[bool], max_new: int = MAX_NEW) -> Dict[str, Any]:
            past = prefill_context_cache()
            ctx_allowed = _as_bool_tensor(ctx_allowed_list, device=model.device)
            gen_ids: List[int] = []

            # 1) Teacher-force suffix once to seed decoding.
            s_total = ctx_end + S
            s_mask = torch.ones((1, s_total), dtype=torch.long, device=model.device)
            s_bias = _build_restricted_attention_bias(
                ctx_allowed=ctx_allowed,
                ctx_end=ctx_end,
                total_len=s_total,
                dtype=model.dtype,
                device=model.device,
            )
            with torch.no_grad():
                out = model(
                    input_ids=suffix_ids,
                    attention_mask=s_mask,
                    attention_bias=s_bias,
                    position_ids=suffix_pos,
                    past_key_values=past,
                    use_cache=True,
                    last_logits_only=False,
                )
            past = _get_past_key_values(out)
            tok = int(out.logits[0, -1].float().argmax().item())
            gen_ids.append(tok)
            next_pos = ctx_end + S

            # 2) Autoregressive decode with the same restricted mask semantics.
            while len(gen_ids) < max_new and tok not in eos_ids:
                past_len = int(past[0][0].shape[-2])
                total = past_len + 1
                step_mask = torch.ones((1, total), dtype=torch.long, device=model.device)
                step_bias = _build_restricted_attention_bias(
                    ctx_allowed=ctx_allowed,
                    ctx_end=ctx_end,
                    total_len=total,
                    dtype=model.dtype,
                    device=model.device,
                )
                with torch.no_grad():
                    out = model(
                        input_ids=torch.tensor([[tok]], dtype=torch.long, device=model.device),
                        attention_mask=step_mask,
                        attention_bias=step_bias,
                        position_ids=torch.tensor([[next_pos]], dtype=torch.long, device=model.device),
                        past_key_values=past,
                        use_cache=True,
                        last_logits_only=True,
                    )
                past = _get_past_key_values(out)
                tok = int(out.logits[0, -1].float().argmax().item())
                gen_ids.append(tok)
                next_pos += 1

            text = proc.tokenizer.decode(gen_ids, skip_special_tokens=True)
            return {"gen_ids": gen_ids, "text": text}

        # T2b: restrictive mask on MOST visual context columns changes decode.
        visual_blocks = _visual_block_ids(visual_positions, block_size=BLOCK_SIZE)
        keep_n = max(1, math.ceil(len(visual_blocks) * KEEP_BLOCK_RATIO))
        keep_blocks = visual_blocks[:keep_n]
        allowed_restrict = _allowed_ctx_from_kept_visual_blocks(
            ctx_end=ctx_end,
            visual_positions=visual_positions,
            keep_blocks=keep_blocks,
            block_size=BLOCK_SIZE,
        )

        out_alltrue = decode_with_ctx_mask([True] * ctx_end, max_new=MAX_NEW)
        out_restrict = decode_with_ctx_mask(allowed_restrict, max_new=MAX_NEW)
        t2b_changed = out_alltrue["gen_ids"] != out_restrict["gen_ids"]
        n_visual_allowed = sum(
            1 for p in visual_positions if p < len(allowed_restrict) and allowed_restrict[p]
        )
        result["tests"]["T2b"] = {
            "pass": bool(t2b_changed),
            "n_visual_blocks_total": len(visual_blocks),
            "n_visual_blocks_kept": len(keep_blocks),
            "keep_blocks": keep_blocks,
            "n_visual_columns_total": len(visual_positions),
            "n_visual_columns_kept": n_visual_allowed,
            "decoded_alltrue": out_alltrue["text"],
            "decoded_restrict": out_restrict["text"],
        }
        emit(
            "[T2b] restrictive mask changes output="
            f"{t2b_changed} (kept_visual_blocks={len(keep_blocks)}/{len(visual_blocks)}, "
            f"kept_visual_cols={n_visual_allowed}/{len(visual_positions)})"
        )
        emit(f"      alltrue  : {out_alltrue['text']!r}")
        emit(f"      restrict : {out_restrict['text']!r}")

        # T3: hook/patch LM self-attn to compute q->k softmax scores over context columns.
        blocks = list(model.model.transformer.blocks)  # type: ignore[attr-defined]
        n_layers = len(blocks)
        layer_hits = [0 for _ in range(n_layers)]
        layer_vecs: List[torch.Tensor] = []
        originals: List[Tuple[Any, Any]] = []

        def make_wrapped(layer_idx: int, orig_attn):
            def wrapped(
                self,
                q: torch.Tensor,
                k: torch.Tensor,
                v: torch.Tensor,
                attention_bias: Optional[torch.Tensor] = None,
                position_ids: Optional[torch.Tensor] = None,
                layer_past: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                use_cache: bool = False,
            ):
                # Reconstruct q/k exactly up to the SDPA call.
                B, Tq, C = q.size()
                dtype = k.dtype
                qq = q
                kk = k
                if self.q_norm is not None and self.k_norm is not None:
                    qq = self.q_norm(qq).to(dtype=dtype)
                    kk = self.k_norm(kk).to(dtype=dtype)
                qq = qq.view(B, Tq, self.config.n_heads, C // self.config.n_heads).transpose(1, 2)
                kk = kk.view(B, Tq, self.config.effective_n_kv_heads, C // self.config.n_heads).transpose(1, 2)
                if self.config.use_position_ids and self.config.rope:
                    qq, kk = self.rotary_emb(qq, kk, position_ids=position_ids)
                if layer_past is not None:
                    past_key, _ = layer_past
                    kk = torch.cat((past_key.to(kk.device), kk), dim=-2)
                query_len = qq.shape[-2]
                key_len = kk.shape[-2]
                if not self.config.use_position_ids and self.config.rope:
                    qq, kk = self.rotary_emb(qq, kk)
                if qq.size(1) != kk.size(1):
                    rep = qq.size(1) // kk.size(1)
                    kk = kk.repeat_interleave(rep, dim=1, output_size=qq.size(1))

                scores = torch.matmul(qq.float(), kk.float().transpose(-2, -1)) / math.sqrt(qq.shape[-1])
                if attention_bias is not None:
                    ab = attention_bias[:, :, key_len - query_len : key_len, :key_len]
                    if ab.dtype in (torch.bool, torch.int8, torch.uint8):
                        abf = ab.to(dtype=scores.dtype)
                        abf = torch.where(
                            abf > 0,
                            torch.zeros_like(abf),
                            torch.full_like(abf, torch.finfo(scores.dtype).min),
                        )
                    else:
                        abf = ab.to(dtype=scores.dtype)
                    scores = scores + abf
                probs = torch.softmax(scores, dim=-1)
                if key_len >= ctx_end:
                    vec = probs[0, :, :, :ctx_end].mean(dim=(0, 1)).detach().cpu()
                    layer_vecs.append(vec)
                layer_hits[layer_idx] += 1
                return orig_attn(
                    q,
                    k,
                    v,
                    attention_bias=attention_bias,
                    position_ids=position_ids,
                    layer_past=layer_past,
                    use_cache=use_cache,
                )

            return wrapped

        past_ctx = prefill_context_cache()
        t3_total = ctx_end + S
        t3_mask = torch.ones((1, t3_total), dtype=torch.long, device=model.device)
        try:
            for i, block in enumerate(blocks):
                orig = block.attention
                originals.append((block, orig))
                block.attention = types.MethodType(make_wrapped(i, orig), block)
            with torch.no_grad():
                model(
                    input_ids=suffix_ids,
                    attention_mask=t3_mask,
                    position_ids=suffix_pos,
                    past_key_values=past_ctx,
                    use_cache=False,
                    last_logits_only=False,
                )
        finally:
            for block, orig in originals:
                block.attention = orig

        layers_fired = sum(1 for h in layer_hits if h > 0)
        if layer_vecs:
            # One vector per layer call; average over layers.
            score_vec = torch.stack(layer_vecs, dim=0).mean(dim=0).tolist()
            finite = all(math.isfinite(float(x)) for x in score_vec)
            stdev = statistics.pstdev(score_vec) if len(score_vec) > 1 else 0.0
            stats = {
                "min": float(min(score_vec)),
                "max": float(max(score_vec)),
                "stdev": float(stdev),
            }
        else:
            score_vec = []
            finite = False
            stats = None

        t3_ok = bool(
            n_layers > 0
            and layers_fired == n_layers
            and len(score_vec) == ctx_end
            and finite
            and stats is not None
            and stats["stdev"] > 0.0
        )
        result["tests"]["T3"] = {
            "pass": t3_ok,
            "n_layers": n_layers,
            "layers_fired": layers_fired,
            "score_len": len(score_vec),
            "score_stats": stats,
        }
        emit(
            f"[T3] preview pass={t3_ok} layers_fired={layers_fired}/{n_layers} "
            f"score_len={len(score_vec)}/{ctx_end} stats={stats}"
        )

        gate = bool(
            result["tests"]["T2a"]["pass"]
            and result["tests"]["T2b"]["pass"]
            and result["tests"]["T3"]["pass"]
        )
        result["GATE_portable"] = gate
        result["peak_gib"] = round(float(torch.cuda.max_memory_allocated()) / (2**30), 2)
        with OUT_JSON.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)

        emit("=" * 90)
        emit(
            "GATE Molmo portability: "
            f"{gate} (T2a={result['tests']['T2a']['pass']} "
            f"T2b={result['tests']['T2b']['pass']} T3={result['tests']['T3']['pass']}) "
            f"peak={result['peak_gib']}GiB"
        )
        emit(f"[written] {OUT_JSON}")
        emit(f"[written] {OUT_LOG}")
        return 0 if gate else 2
    finally:
        log_f.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="PAQ-KV feasibility spike for Molmo-7B-D")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--selftest", action="store_true", help="Run CPU-only pure-logic checks")
    g.add_argument("--spike", action="store_true", help="Run GPU feasibility spike")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()
    return _run_spike()


if __name__ == "__main__":
    sys.exit(main())
