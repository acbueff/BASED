#!/usr/bin/env python
"""paq_internvl_reader — InternVL3.5-8B PAQ-KV reader-own selection (framing B).

Builds the PAQ-KV method arm with InternVL as a fully independent reader:
  - InternVL-native prompt construction + adaptive tile budget (TARGET_CTX=36000)
  - InternVL question->context attention preview (v0: mean heads + query rows, over layers)
  - InternVL-owned block selection at R=0.05 (stripe-64 over image-token runs)
  - Reversible restricted decode via 4D additive mask over retained KV
  - Comparator: cached ColQwen2 page ranking -> InternVL fresh read at matched 5% page budget

CPU paths:
  --selftest, --freeze, --verdict
GPU paths (orchestrator-owned):
  --identity-check, --decode
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import re
import socket
import stat
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import mmlb_scoring
import paq as P
import paqc_spike as C
import qselect_kv as Q

CELL = "mmlongdoc"
PIN = P.CONFIRM_PIN
MID = "OpenGVLab/InternVL3_5-8B-HF"
READER_DEFAULT = MID
PAQKV_ROWS_8B = "research/paqc_mmlo_topup_results.jsonl"
RETR_SCORES = "research/paq_retrieval_scores.json"
CACHED_RESULTS = P.OUT

META_OUT = "research/paq_internvl_frozen_meta.json"
RESULTS_OUT = "research/paq_internvl_results.jsonl"
IDENTITY_OUT = "research/paq_internvl_identity.json"
VERDICT_OUT = "research/paq_internvl_verdict.json"

R = C.R
BLOCK = C.BLOCK
TARGET_CTX = 36000
MODEL_CTX_LIMIT = 40960
GEN_MAX_NEW = C.GEN_MAX_NEW
CHUNK_TARGET = 8192
IMG_TOKEN_ID = 151671
Q_FLOOR, D_FLOOR = 300, 60
NONINF_MARGIN = -0.03


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE helpers (CPU-selftestable)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def tiles_per_page_policy(n_pages: int, target_ctx: int = TARGET_CTX) -> int:
    """Spec policy: clamp(round((0.85*TARGET_CTX/256)/n_pages), 1, 12)."""
    n = max(1, n_pages)
    raw = round((0.85 * target_ctx / 256.0) / n)
    return clamp(int(raw), 1, 12)


def image_token_runs(ids: Sequence[int], img_tok: int = IMG_TOKEN_ID) -> List[Tuple[int, int]]:
    runs: List[Tuple[int, int]] = []
    s = None
    for i, t in enumerate(ids):
        if t == img_tok and s is None:
            s = i
        elif t != img_tok and s is not None:
            runs.append((s, i))
            s = None
    if s is not None:
        runs.append((s, len(ids)))
    return runs


def chunk_bounds(
    runs: List[Tuple[int, int]],
    ctx_end: int,
    chunk_target: int = CHUNK_TARGET,
) -> List[Tuple[int, int, int, int]]:
    """Page-aligned prefill chunks over [0, ctx_end): (tok_s, tok_e, page_lo, page_hi)."""
    assert runs and ctx_end == runs[-1][1], "ctx_end must equal last image-run end"
    bounds: List[Tuple[int, int, int, int]] = []
    ts, plo = 0, 0
    for p, (_, e) in enumerate(runs):
        if (e - ts) >= chunk_target or p == len(runs) - 1:
            bounds.append((ts, e, plo, p + 1))
            ts, plo = e, p + 1
    assert bounds and bounds[0][0] == 0 and bounds[-1][1] == ctx_end
    for i in range(1, len(bounds)):
        assert bounds[i][0] == bounds[i - 1][1]
    return bounds


def _tile_counts_from_runs(runs: List[Tuple[int, int]]) -> List[int]:
    out = []
    for s, e in runs:
        n = e - s
        if n % 256 != 0:
            raise ValueError(f"image run length {n} not divisible by 256")
        out.append(n // 256)
    return out


def _tile_offsets(tile_counts: Sequence[int]) -> List[int]:
    off = [0]
    for n in tile_counts:
        off.append(off[-1] + int(n))
    return off


def _force_ipv4() -> None:
    _orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, socket.AF_INET, t, pr, fl)


def _add_mask(allowed_bool, dtype, device):
    import torch
    neg = torch.finfo(dtype).min
    return torch.where(
        allowed_bool,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), neg, dtype=dtype, device=device),
    )


def _script_hash(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _self_code_hash() -> str:
    return _script_hash(os.path.abspath(__file__))


def _interleave_text_and_images(text: str, image_paths: List[str], question: str) -> List[Dict]:
    parts = re.split(r"(<image>)", text)
    content: List[Dict] = []
    k = 0
    for part in parts:
        if part == "<image>":
            content.append({"type": "image", "url": image_paths[k]})
            k += 1
        elif part:
            content.append({"type": "text", "text": part})
    assert k == len(image_paths), f"image count mismatch {k} vs {len(image_paths)}"
    if "\n\nQuestion:" not in text:
        content.append({"type": "text", "text": "\n\nQuestion: " + question})
    return content


def _identity_gate_ok(identity_obj: Dict, reader: str, code_hash: str) -> Tuple[bool, Dict]:
    rows = identity_obj.get("rows", [])
    bound = (
        identity_obj.get("reader") == reader
        and identity_obj.get("code_hash") == code_hash
    )
    good_rows = [
        r for r in rows
        if r.get("chunked_eq_single") is True and r.get("single_eq_vanilla") is True
    ]
    has_large = any(int(r.get("n_pages", 0)) >= 30 for r in rows)
    ok = bound and len(rows) >= 2 and has_large and len(good_rows) == len(rows)
    detail = {
        "bound_reader_and_code_hash": bool(bound),
        "n_rows": len(rows),
        "n_rows_all_true": len(good_rows),
        "has_doc_ge_30_pages": bool(has_large),
        "ok": bool(ok),
    }
    return ok, detail


def _build_imputed_primary_rows(
    comp_rows: List[Dict],
    pin_docs: List[Dict],
    key_a: str,
    key_b: str,
) -> Tuple[List[Dict], int]:
    by_key = {(r["doc_name"], int(r["qi"])): r for r in comp_rows}
    out = [{"cell": r["cell"], "doc_name": r["doc_name"], key_a: r[key_a], key_b: r[key_b]} for r in comp_rows]
    n_missing = 0
    for d in pin_docs:
        dn = d["doc_name"]
        for qi, _q in enumerate(d["queries"]):
            if (dn, qi) in by_key:
                continue
            n_missing += 1
            out.append({"cell": CELL, "doc_name": dn, key_a: 0.0, key_b: 1.0})
    return out, n_missing


def _verdict_label(
    identity_ok: bool,
    n_paired: int,
    n_docs: int,
    primary_lb95: Optional[float],
    n_missing: int,
    imputed_lb95: Optional[float],
) -> str:
    if not identity_ok:
        return "READER2_NO_TRANSFER"
    if n_paired < Q_FLOOR or n_docs < D_FLOOR or primary_lb95 is None or primary_lb95 <= 0:
        return "READER2_NO_TRANSFER"
    if n_missing == 0:
        return "READER2_TRANSFERS"
    if imputed_lb95 is None or imputed_lb95 <= 0:
        return "READER2_NO_TRANSFER"
    return "READER2_TRANSFERS"


# ════════════════════════════════════════════════════════════════════════════════════════════════
# InternVL input/prefill/decode primitives (mirror paq_internvl_spike)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _apply_chat_template_internvl(proc, messages, tiles_per_page: int):
    kwargs = {"crop_to_patches": True, "min_patches": 1, "max_patches": int(tiles_per_page)}
    # Newer processors prefer processor_kwargs but support legacy pass-through.
    try:
        return proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            processor_kwargs=kwargs,
        )
    except TypeError:
        return proc.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
            **kwargs,
        )


def build_full_inputs_internvl(
    proc,
    model,
    item: Dict,
    keep_pages: Sequence[int],
    target_ctx: int = TARGET_CTX,
    tiles_override: Optional[int] = None,
) -> Tuple[Dict, Dict]:
    """InternVL analog of paqc_spike.build_full_inputs with adaptive tile budget."""
    txt, imgs, question, _sysp = K.render_context(item, keep_pages)
    n_pages = len(imgs)
    tiles_pp = int(tiles_override) if tiles_override is not None else tiles_per_page_policy(n_pages, target_ctx)
    content = _interleave_text_and_images(txt, imgs, question)
    messages = [{"role": "user", "content": content}]
    inputs = _apply_chat_template_internvl(proc, messages, tiles_pp)
    if model is not None:
        inputs = inputs.to(model.device)

    ids = inputs["input_ids"][0].tolist()
    img_tok = int(getattr(getattr(model, "config", None), "image_token_id", IMG_TOKEN_ID))
    runs = image_token_runs(ids, img_tok)
    n_image_tokens = sum(e - s for s, e in runs)
    ctx_end = runs[-1][1] if runs else len(ids)
    T = len(ids)

    mismatch_reason = None
    if len(runs) != n_pages:
        mismatch_reason = f"n_image_runs={len(runs)} != n_pages={n_pages}"

    tiles_real = []
    try:
        tiles_real = _tile_counts_from_runs(runs)
    except Exception as e:
        mismatch_reason = f"tile-count-parse-failed: {e}"

    meta = {
        "n_pages": n_pages,
        "tiles_per_page": tiles_pp,
        "n_image_runs": len(runs),
        "n_image_tokens": n_image_tokens,
        "ctx_end": ctx_end,
        "T": T,
        "realized_visual_fraction": round(n_image_tokens / max(1, target_ctx), 4),
        "run_mismatch_reason": mismatch_reason,
        "tile_counts": tiles_real,
    }
    return inputs, meta


def build_inputs_with_budget(
    proc,
    model,
    item: Dict,
    keep_pages: Sequence[int],
    target_ctx: int = TARGET_CTX,
) -> Tuple[Dict, Dict]:
    """Apply policy tiles/page, then shrink tiles until context fits or 1 tile/page."""
    initial = tiles_per_page_policy(len(keep_pages), target_ctx)
    tiles = initial
    last_inputs, last_meta = None, None
    while True:
        inputs, meta = build_full_inputs_internvl(
            proc, model, item, keep_pages, target_ctx=target_ctx, tiles_override=tiles
        )
        last_inputs, last_meta = inputs, meta
        if meta["T"] <= MODEL_CTX_LIMIT or tiles <= 1:
            meta["tiles_policy_initial"] = initial
            meta["tiles_policy_final"] = tiles
            meta["tiles_policy_downshifted"] = int(initial != tiles)
            return inputs, meta
        tiles -= 1


def prefill_context_internvl(model, inputs, ctx_end: int):
    import torch
    ids = inputs["input_ids"][:, :ctx_end]
    pos = torch.arange(ctx_end, device=model.device).view(1, ctx_end)
    kw = {}
    if inputs.get("pixel_values") is not None:
        kw["pixel_values"] = inputs["pixel_values"]
    if inputs.get("image_sizes") is not None:
        kw["image_sizes"] = inputs["image_sizes"]
    with torch.no_grad():
        out = model(
            input_ids=ids,
            position_ids=pos,
            attention_mask=None,
            use_cache=True,
            logits_to_keep=1,
            **kw,
        )
    return out.past_key_values


def prefill_context_chunked_internvl(
    model,
    inputs,
    runs: List[Tuple[int, int]],
    ctx_end: int,
    chunk_target: int = CHUNK_TARGET,
):
    import torch
    bounds = chunk_bounds(runs, ctx_end, chunk_target=chunk_target)
    tcounts = _tile_counts_from_runs(runs)
    toff = _tile_offsets(tcounts)
    pv = inputs.get("pixel_values")
    isz = inputs.get("image_sizes")
    past = None
    for ts, te, plo, phi in bounds:
        kw = {}
        if pv is not None and phi > plo:
            kw["pixel_values"] = pv[toff[plo]:toff[phi]]
        if isz is not None and phi > plo:
            kw["image_sizes"] = isz[plo:phi]
        pos = torch.arange(ts, te, device=model.device).view(1, te - ts)
        with torch.no_grad():
            out = model(
                input_ids=inputs["input_ids"][:, ts:te],
                position_ids=pos,
                attention_mask=None,
                past_key_values=past,
                use_cache=True,
                logits_to_keep=1,
                **kw,
            )
        past = out.past_key_values
        del out
    return past


def restricted_decode_internvl(
    model,
    proc,
    inputs,
    past,
    ctx_end: int,
    allowed_ctx: Sequence[bool],
    eos_set: Sequence[int],
    max_new: int = GEN_MAX_NEW,
):
    """Restricted greedy decode over retained KV with custom 4D additive mask."""
    import torch

    dev, dtype = model.device, model.dtype
    allowed_t = torch.tensor(allowed_ctx, dtype=torch.bool, device=dev)
    suffix_ids = inputs["input_ids"][:, ctx_end:]
    S = int(suffix_ids.shape[1])
    if S <= 0:
        return {"text": "", "gen_ids": []}
    suffix_pos = torch.arange(ctx_end, ctx_end + S, device=dev).view(1, S)

    ctx_block = allowed_t.view(1, 1, 1, ctx_end).expand(1, 1, S, ctx_end)
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool, device=dev)).view(1, 1, S, S)
    allow4d = torch.cat([ctx_block, causal], dim=-1)
    mask = _add_mask(allow4d, dtype, dev)

    try:
        with torch.no_grad():
            out = model(
                input_ids=suffix_ids,
                position_ids=suffix_pos,
                attention_mask=mask,
                past_key_values=past,
                use_cache=True,
            )
        tok = int(out.logits[0, -1].float().argmax())
        gen = [tok]
        cur = ctx_end + S
        npos = ctx_end + S
        while len(gen) < max_new and tok not in eos_set:
            kv = cur + 1
            tail = torch.ones(kv - ctx_end, dtype=torch.bool, device=dev)
            row = torch.cat([allowed_t, tail]).view(1, 1, 1, kv)
            m1 = _add_mask(row, dtype, dev)
            with torch.no_grad():
                out = model(
                    input_ids=torch.tensor([[tok]], device=dev),
                    position_ids=torch.tensor([[npos]], device=dev),
                    attention_mask=m1,
                    past_key_values=past,
                    use_cache=True,
                )
            tok = int(out.logits[0, -1].float().argmax())
            gen.append(tok)
            cur += 1
            npos += 1
    finally:
        past.crop(ctx_end)
    return {"text": proc.decode(gen, skip_special_tokens=True), "gen_ids": gen}


def preview_tok_scores_internvl(model, proc, past, ctx_end: int, question: str) -> List[float]:
    """InternVL v0 scorer: mean over heads + query rows, averaged over layers."""
    import torch

    mods = P._find_decoder_attn(model)
    cap = {"acc": None, "n": 0, "on": False}

    def mk():
        def hook(_module, _inp, out):
            if not cap["on"]:
                return
            a = None
            for o in (out if isinstance(out, (tuple, list)) else (out,)):
                if torch.is_tensor(o) and o.dim() == 4:
                    a = o
                    break
            if a is None:
                return
            s = a[0].float().mean(dim=0).mean(dim=0)[:ctx_end].cpu()
            cap["acc"] = s if cap["acc"] is None else cap["acc"] + s
            cap["n"] += 1
        return hook

    model.set_attn_implementation("eager")
    handles = [m.register_forward_hook(mk()) for _, m in mods]
    try:
        q_ids = proc.tokenizer.encode("\n\nQuestion: " + question, add_special_tokens=False)
        qpos = torch.arange(ctx_end, ctx_end + len(q_ids), device=model.device).view(1, len(q_ids))
        cap["acc"], cap["n"], cap["on"] = None, 0, True
        with torch.no_grad():
            model(
                input_ids=torch.tensor([q_ids], device=model.device),
                position_ids=qpos,
                attention_mask=None,
                past_key_values=past,
                use_cache=True,
            )
        cap["on"] = False
    finally:
        for h in handles:
            h.remove()
        past.crop(ctx_end)
        model.set_attn_implementation("sdpa")
    if cap["acc"] is None or cap["n"] == 0:
        return [0.0] * ctx_end
    return (cap["acc"] / cap["n"]).tolist()


# ════════════════════════════════════════════════════════════════════════════════════════════════
# Data/model utilities
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _pin_docs() -> List[Dict]:
    pin = json.load(open(PIN))
    return [d for d in pin["docs"] if d["cell"] == CELL]


def _cached_maps():
    paq8b = {}
    for line in open(PAQKV_ROWS_8B):
        r = json.loads(line)
        if r.get("cell") == CELL and r.get("paqkv_0.05") is not None:
            paq8b[(r["doc"], int(r["qi"]))] = r["paqkv_0.05"]

    baselines = {}
    for line in open(CACHED_RESULTS):
        r = json.loads(line)
        if r.get("cell") != CELL:
            continue
        b = r.get("by_b", {}).get(f"{R}", {}).get("acc", {})
        baselines[(r["doc_name"], int(r["qi"]))] = {
            "rf_8b": b.get("retrieval_fresh"),
            "full_8b": r.get("single", {}).get("full"),
            "oracle": r.get("single", {}).get("oracle"),
        }

    retr = json.load(open(RETR_SCORES)).get("perq", {})
    colq = {}
    for k, v in retr.items():
        cell, doc, qi = k.split("|")
        if cell == CELL:
            colq[(doc, int(qi))] = v.get("retrieval_fresh")
    return paq8b, baselines, colq


def _load_reader_model(reader_id: str = READER_DEFAULT):
    _force_ipv4()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from transformers import AutoProcessor, InternVLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(reader_id, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = InternVLForConditionalGeneration.from_pretrained(
        reader_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    return model, proc


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU: freeze
# ════════════════════════════════════════════════════════════════════════════════════════════════

def freeze_meta():
    if os.path.exists(META_OUT):
        print(f"[freeze] {META_OUT} already exists (frozen) — not overwriting")
        return json.load(open(META_OUT))
    pin_sha = _script_hash(PIN)
    this = os.path.abspath(__file__)
    paqc = os.path.abspath(os.path.join(os.path.dirname(this), "paqc_spike.py"))
    paq = os.path.abspath(os.path.join(os.path.dirname(this), "paq.py"))
    meta = {
        "name": "InternVL3.5-8B reader-own PAQ-KV transfer harness (framing B, mmlongdoc)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pin": PIN,
        "pin_sha256": pin_sha,
        "cell": CELL,
        "budget": R,
        "reader": MID,
        "scorer": "v0 (mean over all heads + question rows, averaged over layers)",
        "block": BLOCK,
        "TARGET_CTX": TARGET_CTX,
        "MODEL_CTX_LIMIT": MODEL_CTX_LIMIT,
        "budget_policy": "tiles_per_page = clamp(round((0.85*TARGET_CTX/256)/n_pages), 1, 12)",
        "image_token_id": IMG_TOKEN_ID,
        "code_hashes": {
            "paq_internvl_reader.py": _script_hash(this),
            "paqc_spike.py": _script_hash(paqc),
            "paq.py": _script_hash(paq),
        },
        "PRIMARY_BAR": (
            "READER2_TRANSFERS iff n_paired>=300 AND n_docs>=60 AND complete-case "
            "LB95(paqkv_iv-colqwen_iv)>0 AND (n_missing==0 OR adversarial-imputed LB95>0), with identity gate PASS."
        ),
        "STOP_rule": (
            "Any failure of power floor / complete-case LB95 / adversarial-imputed LB95 / identity gate -> "
            "READER2_NO_TRANSFER."
        ),
        "IDENTITY_GATE": (
            "research/paq_internvl_identity.json must exist, be bound to this reader+code hash, and have "
            "chunked_eq_single==True and single_eq_vanilla==True on >=2 docs including >=1 doc with n_pages>=30."
        ),
        "adversarial_policy": (
            "BINDING adversarial imputation: every missing pin query materialized in its doc cluster as "
            "paqkv_iv=0, colqwen_iv=1 before recomputing doc-cluster LB95."
        ),
    }
    json.dump(meta, open(META_OUT, "w"), indent=2)
    os.chmod(META_OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"[frozen] {META_OUT} (chmod 444)")
    return meta


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU: identity check (orchestrator path)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def identity_check(reader_id: str = READER_DEFAULT, limit: int = 0, max_new: int = 32):
    import torch

    docs_all = _pin_docs()
    docs_sorted = sorted(docs_all, key=lambda d: d["n_pages"], reverse=True)
    picks = []
    big = next((d for d in docs_sorted if d["n_pages"] >= 30), None)
    if big is not None:
        picks.append(big)
    for d in docs_sorted:
        if d is big:
            continue
        picks.append(d)
        if len(picks) >= max(2, limit or 2):
            break
    if limit:
        picks = picks[:limit]

    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_internvl_identity {os.getpid()} {time.time()}\n")
    try:
        model, proc = _load_reader_model(reader_id)
        img_tok = int(model.config.image_token_id)
        eos = C.eos_ids(model)
        rows = []
        for d in picks:
            q = d["queries"][0]
            item = C._item_for_query(d, q)
            all_pages = list(range(d["n_pages"]))
            try:
                inputs, meta = build_inputs_with_budget(proc, model, item, all_pages, target_ctx=TARGET_CTX)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "skip": "build-oom",
                })
                continue
            if meta["T"] > MODEL_CTX_LIMIT:
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "ctx_end": meta["ctx_end"],
                    "T": meta["T"],
                    "skip": "ctx-overflow",
                })
                continue
            ids = inputs["input_ids"][0].tolist()
            runs = image_token_runs(ids, img_tok)
            ctx_end = meta["ctx_end"]
            T = meta["T"]
            with torch.no_grad():
                gv = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=proc.tokenizer.pad_token_id,
                )
            van = gv[0, T:].tolist()
            try:
                past_single = prefill_context_internvl(model, inputs, ctx_end)
                out_single = restricted_decode_internvl(
                    model, proc, inputs, past_single, ctx_end, [True] * ctx_end, eos, max_new=max_new
                )
                del past_single
                torch.cuda.empty_cache()
                past_chunk = prefill_context_chunked_internvl(
                    model, inputs, runs, ctx_end, chunk_target=CHUNK_TARGET
                )
                out_chunk = restricted_decode_internvl(
                    model, proc, inputs, past_chunk, ctx_end, [True] * ctx_end, eos, max_new=max_new
                )
                del past_chunk
                torch.cuda.empty_cache()
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "ctx_end": ctx_end,
                    "T": T,
                    "tiles_per_page": meta["tiles_per_page"],
                    "chunked_eq_single": out_chunk["gen_ids"] == out_single["gen_ids"],
                    "single_eq_vanilla": out_single["gen_ids"] == van[:len(out_single["gen_ids"])],
                    "chunk_text": out_chunk["text"][:120],
                    "single_text": out_single["text"][:120],
                    "vanilla_text": proc.decode(van, skip_special_tokens=True)[:120],
                })
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "ctx_end": ctx_end,
                    "T": T,
                    "skip": "decode-oom",
                })
            print(
                f"  [ID] {d['doc_name'][:20]:20s} pages={d['n_pages']:3d} "
                f"ctx={meta['ctx_end']:5d} T={meta['T']:5d}",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
        out = {
            "reader": reader_id,
            "expected_reader": MID,
            "code_hash": _self_code_hash(),
            "chunk_target": CHUNK_TARGET,
            "target_ctx": TARGET_CTX,
            "ctx_limit": MODEL_CTX_LIMIT,
            "rows": rows,
        }
        ok, detail = _identity_gate_ok(out, reader_id, out["code_hash"])
        out["gate_check"] = detail
        out["verdict"] = "PASS" if ok else "FAIL"
        json.dump(out, open(IDENTITY_OUT, "w"), indent=2)
        print(f"IDENTITY-CHECK {out['verdict']} -> {IDENTITY_OUT}")
        return out
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU: decode (orchestrator path)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def decode(
    reader_id: str = READER_DEFAULT,
    limit: int = 0,
    with_random: bool = False,
    chunk: bool = True,
    max_new: int = GEN_MAX_NEW,
):
    assert os.path.exists(META_OUT), f"frozen meta missing: {META_OUT} (run --freeze first)"
    import torch

    paq8b, baselines, colq = _cached_maps()
    docs = _pin_docs()
    if limit:
        docs = docs[:limit]

    done = set()
    if os.path.exists(RESULTS_OUT):
        for line in open(RESULTS_OUT):
            try:
                r = json.loads(line)
                if r.get("reader") == reader_id:
                    done.add((r["doc"], int(r["qi"])))
            except Exception:
                pass

    def skip_doc(out_f, doc, reason: str, extra: Optional[Dict] = None):
        extra = extra or {}
        for qi, q in enumerate(doc["queries"]):
            if (doc["doc_name"], qi) in done:
                continue
            rec = {
                "cell": CELL,
                "reader": reader_id,
                "doc": doc["doc_name"],
                "qi": qi,
                "qid": q["id"],
                "n_pages": doc["n_pages"],
                "skip": reason,
                "mapping_mode": "internvl-native",
                "gold": q["gold_page_indices"],
            }
            rec.update(extra)
            out_f.write(json.dumps(rec) + "\n")
        out_f.flush()

    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_internvl_decode {os.getpid()} {time.time()}\n")
    try:
        model, proc = _load_reader_model(reader_id)
        img_tok = int(model.config.image_token_id)
        eos = C.eos_ids(model)
        out_f = open(RESULTS_OUT, "a")
        for doc in docs:
            dn = doc["doc_name"]
            if all((dn, qi) in done for qi in range(len(doc["queries"]))):
                continue
            all_pages = list(range(doc["n_pages"]))
            item0 = C._item_for_query(doc, doc["queries"][0])
            t0 = time.time()
            try:
                inp0, meta0 = build_inputs_with_budget(proc, model, item0, all_pages, target_ctx=TARGET_CTX)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                skip_doc(out_f, doc, "build-oom")
                continue
            if meta0["T"] > MODEL_CTX_LIMIT:
                skip_doc(
                    out_f,
                    doc,
                    "ctx-overflow",
                    {"ctx_end": meta0["ctx_end"], "T": meta0["T"], "tiles_per_page": meta0["tiles_per_page"]},
                )
                continue

            ids0 = inp0["input_ids"][0].tolist()
            runs0 = image_token_runs(ids0, img_tok)
            if len(runs0) != doc["n_pages"]:
                skip_doc(
                    out_f,
                    doc,
                    "image-run-mismatch",
                    {"n_image_runs": len(runs0), "n_pages": doc["n_pages"]},
                )
                continue
            ctx_end = int(meta0["ctx_end"])
            stripe = C.stripe_blocks(runs0, BLOCK)
            vis_tot = sum(b["ntok"] for b in stripe)
            tiles_doc = int(meta0["tiles_per_page"])
            try:
                past = (
                    prefill_context_chunked_internvl(model, inp0, runs0, ctx_end, CHUNK_TARGET)
                    if chunk else
                    prefill_context_internvl(model, inp0, ctx_end)
                )
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                skip_doc(out_f, doc, "prefill-oom", {"ctx_end": ctx_end, "T": meta0["T"], "tiles_per_page": tiles_doc})
                continue

            rand_sel = None
            if with_random:
                rng = random.Random(0)
                rand_sel = C.select_blocks([rng.random() for _ in stripe], stripe, R)

            for qi, q in enumerate(doc["queries"]):
                if (dn, qi) in done:
                    continue
                item = C._item_for_query(doc, q)
                rec = {
                    "cell": CELL,
                    "reader": reader_id,
                    "doc": dn,
                    "qi": qi,
                    "qid": q["id"],
                    "n_pages": doc["n_pages"],
                    "ctx_end": ctx_end,
                    "tiles_per_page": tiles_doc,
                    "mapping_mode": "internvl-native",
                    "gold": q["gold_page_indices"],
                    "paqkv_8b": paq8b.get((dn, qi)),
                    "rf_8b": baselines.get((dn, qi), {}).get("rf_8b"),
                    "full_8b": baselines.get((dn, qi), {}).get("full_8b"),
                    "oracle": baselines.get((dn, qi), {}).get("oracle"),
                    "paqkv_iv": None,
                    "full_iv": None,
                    "colqwen_iv": None,
                    "random_iv": None,
                }
                try:
                    inputs, meta_q = build_full_inputs_internvl(
                        proc,
                        model,
                        item,
                        all_pages,
                        target_ctx=TARGET_CTX,
                        tiles_override=tiles_doc,
                    )
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["skip"] = "query-build-oom"
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    continue
                if meta_q["T"] > MODEL_CTX_LIMIT:
                    rec["skip"] = "ctx-overflow"
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    continue

                idsq = inputs["input_ids"][0].tolist()
                runsq = image_token_runs(idsq, img_tok)
                ce = runsq[-1][1] if runsq else len(idsq)
                if ce != ctx_end or idsq[:ctx_end] != ids0[:ctx_end]:
                    rec["skip"] = "prefix-not-stable"
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    continue

                try:
                    tok_scores = preview_tok_scores_internvl(model, proc, past, ctx_end, q["question"])
                    bs = C.block_scores_from_tokens(tok_scores, stripe)
                    sel = C.select_blocks(bs, stripe, R)
                    vis_sel = sum(stripe[i]["ntok"] for i in sel)
                    rec["vis_sel"] = vis_sel
                    rec["realized_frac"] = round((vis_sel + (ctx_end - vis_tot)) / max(1, ctx_end), 4)
                    allowed = C.allowed_from_blocks(ctx_end, runs0, stripe, sel)
                    out_m = restricted_decode_internvl(model, proc, inputs, past, ctx_end, allowed, eos, max_new=max_new)
                    rec["paqkv_iv"] = mmlb_scoring.score_item("docqa", out_m["text"], item)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["skip_method"] = "decode-oom"

                try:
                    out_ful = restricted_decode_internvl(
                        model, proc, inputs, past, ctx_end, [True] * ctx_end, eos, max_new=max_new
                    )
                    rec["full_iv"] = mmlb_scoring.score_item("docqa", out_ful["text"], item)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["skip_full"] = "decode-oom"

                if with_random and rand_sel is not None:
                    try:
                        out_r = restricted_decode_internvl(
                            model,
                            proc,
                            inputs,
                            past,
                            ctx_end,
                            C.allowed_from_blocks(ctx_end, runs0, stripe, rand_sel),
                            eos,
                            max_new=max_new,
                        )
                        rec["random_iv"] = mmlb_scoring.score_item("docqa", out_r["text"], item)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        rec["skip_random"] = "decode-oom"

                cqs = colq.get((dn, qi))
                if cqs is None or len(cqs) != doc["n_pages"]:
                    rec["skip_colq"] = "missing-or-misaligned-retrieval-scores"
                else:
                    keep = Q.select_budget(cqs, [1] * doc["n_pages"], R)
                    rec["keep_colq"] = keep
                    try:
                        inp_col, meta_col = build_inputs_with_budget(proc, model, item, keep, target_ctx=TARGET_CTX)
                        if meta_col["T"] > MODEL_CTX_LIMIT:
                            rec["skip_colq"] = "ctx-overflow"
                        else:
                            in_len = inp_col["input_ids"].shape[1]
                            with torch.no_grad():
                                out = model.generate(
                                    **inp_col,
                                    max_new_tokens=max_new,
                                    do_sample=False,
                                    pad_token_id=proc.tokenizer.pad_token_id,
                                )
                            txt = proc.decode(out[0, in_len:], skip_special_tokens=True)
                            rec["colqwen_iv"] = mmlb_scoring.score_item("docqa", txt, item)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        rec["skip_colq"] = "read-oom"

                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                print(
                    f"  [D] {dn[:18]:18s} q{qi:02d} paq={rec.get('paqkv_iv')} "
                    f"colq={rec.get('colqwen_iv')} full={rec.get('full_iv')}",
                    flush=True,
                )

            del past
            torch.cuda.empty_cache()
            print(
                f"  [D] {dn[:22]:22s} done {time.time()-t0:.0f}s "
                f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
                flush=True,
            )
        out_f.close()
        del model
        torch.cuda.empty_cache()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU: verdict with binding adversarial imputation + hard identity gate
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _cl(rows: List[Dict], a: str, b: str) -> Optional[Dict]:
    rr = [x for x in rows if x.get(a) is not None and x.get(b) is not None]
    return P.cluster_lb95(rr, a, b) if rr else None


def verdict(reader_id: str = READER_DEFAULT):
    assert os.path.exists(META_OUT), f"missing frozen meta {META_OUT} (run --freeze first)"
    meta = json.load(open(META_OUT))
    code_hash = _self_code_hash()
    dedup = {}
    if os.path.exists(RESULTS_OUT):
        for line in open(RESULTS_OUT):
            r = json.loads(line)
            if r.get("reader") == reader_id:
                dedup[(r["doc"], int(r["qi"]))] = r
    rows = list(dedup.values())
    for r in rows:
        r["doc_name"] = r["doc"]

    pin_docs = _pin_docs()
    pin_nq = sum(len(d["queries"]) for d in pin_docs)

    comp = [r for r in rows if r.get("paqkv_iv") is not None and r.get("colqwen_iv") is not None]
    primary = _cl(rows, "paqkv_iv", "colqwen_iv")

    imputed_rows, n_missing = _build_imputed_primary_rows(comp, pin_docs, "paqkv_iv", "colqwen_iv")
    imputed_primary = P.cluster_lb95(imputed_rows, "paqkv_iv", "colqwen_iv") if imputed_rows else None

    primary_lb = None if primary is None else primary["lb95"]
    imputed_lb = None if imputed_primary is None else imputed_primary["lb95"]
    n_docs = len({r["doc"] for r in comp})

    id_obj = json.load(open(IDENTITY_OUT)) if os.path.exists(IDENTITY_OUT) else None
    id_ok = False
    id_detail = {"ok": False, "reason": "identity artifact missing"}
    if id_obj is not None:
        id_ok, detail = _identity_gate_ok(id_obj, reader_id, code_hash)
        id_detail = detail

    label = _verdict_label(
        identity_ok=id_ok,
        n_paired=len(comp),
        n_docs=n_docs,
        primary_lb95=primary_lb,
        n_missing=n_missing,
        imputed_lb95=imputed_lb,
    )
    fragile = bool((primary_lb is not None and primary_lb > 0) and (imputed_lb is None or imputed_lb <= 0))

    vs_full = _cl(rows, "paqkv_iv", "full_iv")
    vs_rand = _cl(rows, "paqkv_iv", "random_iv")
    cross_sel = _cl(rows, "paqkv_iv", "paqkv_8b")
    means = {}
    for k in ("paqkv_iv", "colqwen_iv", "full_iv", "random_iv", "paqkv_8b", "realized_frac"):
        vals = [r[k] for r in rows if r.get(k) is not None]
        means[k] = round(sum(vals) / len(vals), 4) if vals else None

    out = {
        "verdict": label,
        "fragile_to_missingness": fragile,
        "reader": reader_id,
        "cell": CELL,
        "budget": R,
        "mapping_mode": "internvl-native",
        "n_rows": len(rows),
        "n_paired": len(comp),
        "n_docs": n_docs,
        "n_pin_q": pin_nq,
        "n_missing": n_missing,
        "power_floors": {"Q_FLOOR": Q_FLOOR, "D_FLOOR": D_FLOOR},
        "identity_gate": id_detail,
        "PRIMARY_complete_case_LB95_paqkv_iv_minus_colqwen_iv": primary,
        "PRIMARY_imputed_LB95_paqkv_iv_minus_colqwen_iv": imputed_primary,
        "means": means,
        "SECONDARY": {
            "vs_full_iv": vs_full,
            "noninf_margin_descriptive": NONINF_MARGIN,
            "vs_random_iv": vs_rand,
            "cross_reader_paqkv_iv_minus_paqkv_8b": cross_sel,
        },
        "frozen_meta": meta,
        "provenance": {
            "results": RESULTS_OUT,
            "identity": IDENTITY_OUT,
            "meta": META_OUT,
            "pin": PIN,
        },
    }
    json.dump(out, open(VERDICT_OUT, "w"), indent=2)
    print("=" * 100)
    print(f"INTERNVL READER VERDICT ({reader_id}, cell={CELL}, b={R})")
    print("=" * 100)
    print(f"  paired={len(comp)}/{pin_nq} docs={n_docs} missing={n_missing} identity_ok={id_ok}")
    print(f"  primary LB95(paqkv_iv-colqwen_iv) = {primary}")
    print(f"  imputed LB95(paqkv_iv-colqwen_iv) = {imputed_primary}")
    print(f"  verdict={label} fragile_to_missingness={fragile}")
    print(f"[written] {VERDICT_OUT}")
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU selftest
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    mmlb_scoring.selftest()

    # budget policy clamp
    assert tiles_per_page_policy(1) == 12
    assert tiles_per_page_policy(20) == 6
    assert tiles_per_page_policy(80) == 1
    assert tiles_per_page_policy(9999) == 1

    # image token runs
    ids = [1, IMG_TOKEN_ID, IMG_TOKEN_ID, 2, IMG_TOKEN_ID, 3]
    assert image_token_runs(ids) == [(1, 3), (4, 5)]
    assert image_token_runs([1, 2, 3]) == []

    # chunk bounds page-aligned + MECE
    runs = [(2, 258), (260, 516), (518, 774)]  # three pages, each 256 image toks
    cb = chunk_bounds(runs, 774, chunk_target=400)
    assert cb[0][0] == 0 and cb[-1][1] == 774
    assert all(cb[i][0] == cb[i - 1][1] for i in range(1, len(cb)))
    for ts, te, plo, phi in cb:
        for p in range(plo, phi):
            s, e = runs[p]
            assert ts <= s and e <= te

    # tile count offsets
    tc = _tile_counts_from_runs(runs)
    assert tc == [1, 1, 1]
    assert _tile_offsets(tc) == [0, 1, 2, 3]

    # verdict tree incl imputation
    assert _verdict_label(True, 300, 60, 0.001, 0, None) == "READER2_TRANSFERS"
    assert _verdict_label(True, 300, 60, 0.001, 3, 0.002) == "READER2_TRANSFERS"
    assert _verdict_label(True, 300, 60, 0.001, 3, -0.01) == "READER2_NO_TRANSFER"
    assert _verdict_label(False, 300, 60, 0.5, 0, None) == "READER2_NO_TRANSFER"
    assert _verdict_label(True, 200, 60, 0.5, 0, None) == "READER2_NO_TRANSFER"

    # adversarial-imputation materialization
    comp = [{"cell": CELL, "doc_name": "d1", "qi": 0, "paqkv_iv": 1.0, "colqwen_iv": 0.0}]
    pin_docs = [
        {"doc_name": "d1", "queries": [{}, {}]},
        {"doc_name": "d2", "queries": [{}]},
    ]
    imp, miss = _build_imputed_primary_rows(comp, pin_docs, "paqkv_iv", "colqwen_iv")
    assert miss == 2
    assert len(imp) == 3
    add = [r for r in imp if r["doc_name"] != "d1" or (r["doc_name"] == "d1" and r["paqkv_iv"] == 0.0)]
    assert all(r["paqkv_iv"] == 0.0 and r["colqwen_iv"] == 1.0 for r in add)

    # cluster sign sanity
    pos = [{"cell": CELL, "doc_name": f"d{i}", "a": 1.0, "b": 0.0} for i in range(4)]
    lb_pos = P.cluster_lb95(pos, "a", "b")
    assert lb_pos["lb95"] > 0
    mix = (
        [{"cell": CELL, "doc_name": "d0", "a": 1.0, "b": 0.0}] +
        [{"cell": CELL, "doc_name": "d1", "a": 0.0, "b": 1.0}]
    )
    lb_mix = P.cluster_lb95(mix, "a", "b")
    assert lb_mix["lb95"] <= 0

    # identity-gate checker
    id_obj = {
        "reader": MID,
        "code_hash": "x",
        "rows": [
            {"n_pages": 31, "chunked_eq_single": True, "single_eq_vanilla": True},
            {"n_pages": 10, "chunked_eq_single": True, "single_eq_vanilla": True},
        ],
    }
    ok, detail = _identity_gate_ok(id_obj, MID, "x")
    assert ok and detail["ok"]

    print("paq_internvl_reader selftest: OK (budget clamp, runs, chunk MECE, imputation, verdict, cluster sign)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--identity-check", action="store_true", dest="identity")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--reader", default=READER_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="doc limit for identity/decode smoke runs")
    ap.add_argument("--with-random", action="store_true", dest="with_random")
    ap.add_argument("--no-chunk", action="store_true", dest="no_chunk")
    ap.add_argument("--max-new", type=int, default=GEN_MAX_NEW)
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.freeze:
        freeze_meta()
        return
    if args.identity:
        identity_check(args.reader, limit=args.limit, max_new=min(args.max_new, 64))
        return
    if args.decode:
        decode(
            reader_id=args.reader,
            limit=args.limit,
            with_random=args.with_random,
            chunk=not args.no_chunk,
            max_new=args.max_new,
        )
        return
    if args.verdict:
        verdict(args.reader)
        return
    ap.error("pass --selftest | --freeze | --identity-check | --decode | --verdict")


if __name__ == "__main__":
    main()

