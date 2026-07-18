#!/usr/bin/env python
"""paq_reader2_generality — 2nd-READER generality of the paqkv@5% selection (Track-B item 3, mmlongdoc only).

CLAIM TO SUPPORT: the paqkv@5% per-query block selection (frozen V0 scorer = mean question->context attention
over ALL heads+layers, stripe-64 blocks, nominal-5% visual-token budget) helps a reader it was NEVER tuned on —
i.e. the confirmed mmlongdoc beat (paqkv 0.4042 vs ColQwen2 0.3254) is a property of the SELECTION, not a
Qwen3-VL-8B artifact. Design: SELECT on the 8B (byte-identical config to the frozen screen/top-up), DECODE on a
DIFFERENT reader (default Qwen3-VL-32B-Instruct = same-family capacity/generality control; the harness is
parameterized by --reader for a later non-Qwen swap) via the SAME restricted-attention-mask mechanism, and
compare against the SAME deployable comparator re-run under that reader (ColQwen2 top-pages at the matched 5%
page budget, cached per-page scores, fresh read) — the headline comparison replicated under reader 2.

ARMS (per query, reader-2 backend):
  paqkv_sel_r2  [METHOD]     restricted decode over reader-2's own full prefill, mask = the 8B-derived per-query
                             stripe@5% selection mapped onto reader-2's token stream (exact if the visual-token
                             geometry matches — same processor family — else per-page proportional; recorded).
  colqwen_r2    [COMPARATOR] cached ColQwen2 per-page scores (research/paq_retrieval_scores.json, NO new ColQwen2
                             runs) -> top pages at the matched 5% page budget -> fresh generate read (the exact
                             paq_retrieval_arms accounting under reader 2).
  full_r2       [REFERENCE]  restricted decode with keep=100% (same-backend full-context ceiling).
  random_r2     [OPTIONAL, --with-random] seed-0 random stripe@5% (mechanism control), one draw per doc
                             (mirrors the frozen screen's random_5 arm).

MEMORY (32B @ ~64K ctx on 96GB): weights ~66GiB + KV ~16GiB (assumes 64L/8KV/128hd; verify on first load) leaves
little headroom, so the prefill is CHUNKED at page boundaries (default ~8192 tok/chunk; --no-chunk to disable).
Chunked-vs-single-shot identity MUST be validated with --identity-check (runs on the cached 8B too — do it
BEFORE the 32B download) since Qwen3-VL's DeepStack visual injection has to behave under chunked prefill.

FROZEN BAR (research/paq_reader2_frozen_meta.json via --freeze BEFORE GPU; --decode REFUSES without it):
  PRIMARY  doc-cluster LB95(paqkv_sel_r2 - colqwen_r2) > 0 on mmlongdoc -> READER2_TRANSFERS.
  STOP     LB95 <= 0 -> READER2_NO_TRANSFER: the win is reader-specific; scope the paper claim to the 8B and
           escalate to orchestrator + Sol review.

REUSE: paqc_spike build_full_inputs / full_positions / prefill_context / restricted_decode / stripe_blocks /
allowed_from_blocks / preview_tok_scores(scorer='v0') / eos_ids; paq.cluster_lb95 (the ONLY significance
instrument); mmlb_scoring; cached paqc_mmlo_topup_results.jsonl (8B paqkv rows incl. vis_sel_5 consistency
check) + paq_results.jsonl + paq_retrieval_scores.json. Sealed pin research/paqb_fresh_pin.json NOT read.

Usage:
  --selftest                          CPU pure logic
  --freeze                            write frozen bar (chmod 444)
  --select [--limit N]                GPU (8B): recompute per-query V0 stripe@5% selections -> selections JSON
  --identity-check [--reader ID]      GPU: chunked vs single-shot prefill vs vanilla generate on 2 docs
  --decode [--reader ID] [--limit N] [--with-random] [--no-chunk]   GPU (reader 2): decode all arms
  --verdict                           CPU: paired doc-cluster verdict
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import kg1_screen as K
import paq as P
import paqc_spike as C
import qselect_kv as Q
import mmlb_scoring

CELL = "mmlongdoc"
PIN = P.CONFIRM_PIN
SELECT_MODEL = K.MODEL_ID                                  # Qwen/Qwen3-VL-8B-Instruct (the frozen selector)
READER2_DEFAULT = "Qwen/Qwen3-VL-32B-Instruct"
PAQKV_ROWS = "research/paqc_mmlo_topup_results.jsonl"      # cached 8B rows (vis_sel_5 consistency + cross-reader)
CACHED_RESULTS = P.OUT                                     # rf_8b/full_8b/oracle per q
RETR_SCORES = "research/paq_retrieval_scores.json"         # cached ColQwen2 per-page scores per (cell|doc|qi)
SEL_OUT = "research/paq_reader2_selections.json"
META_OUT = "research/paq_reader2_frozen_meta.json"
RESULTS_OUT = "research/paq_reader2_results.jsonl"
IDENTITY_OUT = "research/paq_reader2_identity.json"
VERDICT_OUT = "research/paq_reader2_verdict.json"
R = C.R                                                    # 0.05
BLOCK = C.BLOCK                                            # 64
GEN_MAX_NEW = C.GEN_MAX_NEW                                # 128
CHUNK_TARGET = 8192
Q_FLOOR, D_FLOOR = 300, 60                                 # power floors (expected 444 q / 80 docs)
NONINF_MARGIN = -0.03                                      # reported (not gated) for paqkv_sel_r2 vs full_r2


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE (CPU-selftestable)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def chunk_bounds(runs: List[Tuple[int, int]], ctx_end: int, chunk_target: int = CHUNK_TARGET
                 ) -> List[Tuple[int, int, int, int]]:
    """PAGE-ALIGNED prefill chunks: (tok_start, tok_end, page_lo, page_hi) with page range [lo,hi). Cuts only at
    page-run ENDS so every image's tokens live in exactly one chunk (DeepStack/embed-splice safe). Greedy: extend
    until the chunk has >= chunk_target tokens. Covers [0, ctx_end) exactly; ctx_end == runs[-1][1]."""
    assert runs and ctx_end == runs[-1][1], "ctx_end must be the last visual run's end"
    bounds, ts, plo = [], 0, 0
    for p, (_, e) in enumerate(runs):
        if e - ts >= chunk_target or p == len(runs) - 1:
            bounds.append((ts, e, plo, p + 1))
            ts, plo = e, p + 1
    assert bounds[0][0] == 0 and bounds[-1][1] == ctx_end
    for i in range(1, len(bounds)):
        assert bounds[i][0] == bounds[i - 1][1]
    return bounds


def patch_offsets(grid_thw: List[Sequence[int]]) -> List[int]:
    """Cumulative pixel_values row offsets per image: image i owns rows [off[i], off[i+1]) (t*h*w patches)."""
    off = [0]
    for t, h, w in grid_thw:
        off.append(off[-1] + int(t) * int(h) * int(w))
    return off


def map_selection(sel_src: Sequence[int], runs_src: List[Tuple[int, int]], runs_dst: List[Tuple[int, int]],
                  block: int = BLOCK) -> Tuple[List[int], str]:
    """Map a stripe-block selection from the SELECTOR's token stream onto READER-2's stream.
    Same page count required. If per-page visual run LENGTHS match, the stripe partitions are structurally
    identical -> block indices transfer 1:1 ('exact'). Else map each selected src block's FRACTIONAL span within
    its page onto the dst page's blocks ('proportional' — overlap keeps the dst block)."""
    assert len(runs_src) == len(runs_dst), f"page count mismatch {len(runs_src)} vs {len(runs_dst)}"
    src_lens = [e - s for (s, e) in runs_src]
    dst_lens = [e - s for (s, e) in runs_dst]
    if src_lens == dst_lens:
        return sorted(set(int(i) for i in sel_src)), "exact"
    sb = C.stripe_blocks(runs_src, block)
    db = C.stripe_blocks(runs_dst, block)
    out = set()
    for i in sel_src:
        b = sb[i]
        p = b["page"]
        s0, _ = runs_src[p]
        L = max(1, src_lens[p])
        fs = (min(b["positions"]) - s0) / L
        fe = (max(b["positions"]) + 1 - s0) / L
        d0, _ = runs_dst[p]
        Ld = max(1, dst_lens[p])
        for j, d in enumerate(db):
            if d["page"] != p:
                continue
            gs = (min(d["positions"]) - d0) / Ld
            ge = (max(d["positions"]) + 1 - d0) / Ld
            if gs < fe and fs < ge:                       # overlap
                out.add(j)
    return sorted(out), "proportional"


def sel_config_hash(pin_sha: str) -> str:
    payload = json.dumps({"scorer": "v0", "block": BLOCK, "r": R, "model": SELECT_MODEL,
                          "cell": CELL, "pin_sha256": pin_sha}, sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def classify(lb_primary: Optional[float], n_q: int, n_docs: int,
             q_floor: int = Q_FLOOR, d_floor: int = D_FLOOR) -> str:
    if lb_primary is None or n_q < q_floor or n_docs < d_floor:
        return "INSUFFICIENT_POWER"
    return "READER2_TRANSFERS" if lb_primary > 0 else "READER2_NO_TRANSFER"


def _cl(rows: List[Dict], a: str, b: str) -> Optional[Dict]:
    rr = [x for x in rows if x.get(a) is not None and x.get(b) is not None]
    return P.cluster_lb95(rr, a, b) if rr else None


def selftest():
    mmlb_scoring.selftest()
    # chunk_bounds: page-aligned, MECE, respects chunk_target
    runs = [(2, 70), (72, 100), (105, 160), (161, 200)]
    cb = chunk_bounds(runs, 200, chunk_target=90)
    assert cb[0][0] == 0 and cb[-1][1] == 200
    assert all(cb[i][0] == cb[i - 1][1] for i in range(1, len(cb)))
    for (ts, te, plo, phi) in cb:                          # every chunk's pages fully inside [ts,te)
        for p in range(plo, phi):
            s, e = runs[p]
            assert ts <= s and e <= te, (ts, te, runs[p])
    assert cb[0] == (0, 100, 0, 2), cb                     # 98 >= 90 at page1's end
    one = chunk_bounds(runs, 200, chunk_target=10 ** 9)    # degenerate: one chunk == single-shot
    assert one == [(0, 200, 0, 4)]
    # patch_offsets
    assert patch_offsets([(1, 4, 6), (1, 2, 2)]) == [0, 24, 28]
    # map_selection exact: same run lengths (different offsets) -> identity indices
    runs_dst = [(3, 71), (75, 103), (110, 165), (166, 205)]
    sel, mode = map_selection([0, 3], runs, runs_dst)
    assert mode == "exact" and sel == [0, 3]
    # map_selection proportional: dst page0 has 2x the tokens -> src block 0 (first 64 of 68) covers the
    # dst blocks overlapping the first 64/68 fraction of a 136-token page (blocks 0 and 1, not the tail block)
    runs_dst2 = [(2, 138), (140, 168), (170, 225), (226, 265)]
    sb = C.stripe_blocks(runs, BLOCK)
    db2 = C.stripe_blocks(runs_dst2, BLOCK)
    sel2, mode2 = map_selection([0], runs, runs_dst2)
    assert mode2 == "proportional"
    assert all(db2[j]["page"] == 0 for j in sel2) and 0 in sel2 and len(sel2) >= 1
    frac_end = 64 / 68
    for j, d in enumerate(db2):
        if d["page"] != 0:
            continue
        gs = (min(d["positions"]) - 2) / 136
        assert (j in sel2) == (gs < frac_end), (j, gs, sel2)
    # proportional preserves page identity for a later page
    sel3, _ = map_selection([len(sb) - 1], runs, runs_dst2)     # last block lives on page 3
    assert sel3 and all(db2[j]["page"] == 3 for j in sel3)
    # page-count mismatch is refused
    try:
        map_selection([0], runs, runs_dst2[:3]); raise AssertionError("expected page-count assert")
    except AssertionError as e:
        assert "page count mismatch" in str(e)
    # mask math on the mapped selection (reuse the audited paqc_spike path)
    allowed = C.allowed_from_blocks(200, runs, sb, [0])
    assert allowed[2] and not allowed[66 + 2] and allowed[0] and allowed[71]
    # matched 5%-page comparator accounting == paq_retrieval_arms
    assert Q.select_budget([0.1, 0.9, 0.5, 0.2], [1, 1, 1, 1], 0.5) == [1, 2]
    # verdict tree + floors + cluster sign sanity
    assert classify(0.02, 444, 80) == "READER2_TRANSFERS"
    assert classify(-0.001, 444, 80) == "READER2_NO_TRANSFER"
    assert classify(0.02, 200, 80) == "INSUFFICIENT_POWER" and classify(None, 444, 80) == "INSUFFICIENT_POWER"
    rows = [{"cell": CELL, "doc_name": f"d{i}", "paqkv_sel_r2": 1.0, "colqwen_r2": 0.0} for i in range(4)]
    lb = _cl(rows, "paqkv_sel_r2", "colqwen_r2")
    assert lb["delta"] == 1.0 and lb["lb95"] > 0
    assert _cl([], "a", "b") is None
    # config hash stability
    assert sel_config_hash("x") == sel_config_hash("x") and sel_config_hash("x") != sel_config_hash("y")
    print("paq_reader2_generality selftest: OK (page-aligned chunk bounds MECE, patch offsets, selection "
          "mapping exact+proportional+page-guard, mask reuse, matched-budget accounting, verdict tree)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU — frozen bar
# ════════════════════════════════════════════════════════════════════════════════════════════════

def freeze_meta():
    import stat
    if os.path.exists(META_OUT):
        print(f"[freeze] {META_OUT} already exists (frozen) — not overwriting")
        return json.load(open(META_OUT))
    pin_sha = hashlib.sha256(open(PIN, "rb").read()).hexdigest()
    meta = {
        "name": "2nd-reader generality of the paqkv@5% selection — mmlongdoc cell (scoped-paper prereq item 3)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pin": PIN, "pin_sha256": pin_sha, "cell": CELL, "budget": R,
        "sealed_set_UNTOUCHED": "research/paqb_fresh_pin.json NOT read/used",
        "selection": {"model": SELECT_MODEL, "scorer": "v0 (mean question->context attention, ALL heads+layers)",
                      "block": BLOCK, "r": R, "config_hash": sel_config_hash(pin_sha),
                      "consistency": "recomputed selections must reproduce the cached top-up rows' vis_sel_5 "
                                     "token counts (mismatches counted + reported; GPU nondeterminism can flip "
                                     "near-ties — a mismatch rate > 5% of queries blocks the decode phase)"},
        "reader2_default": READER2_DEFAULT,
        "reader2_rationale": "same-family capacity/generality control (32B vs the 8B the selection was built "
                             "on); harness parameterized by --reader for a later non-Qwen swap (the mask path "
                             "requires the Qwen3-VL M-RoPE API; a non-Qwen reader is a follow-up build)",
        "arms": {"paqkv_sel_r2": "8B-derived per-query stripe@5% selection, restricted-attention decode on "
                                 "reader-2's own full prefill (mapping exact/proportional recorded)",
                 "colqwen_r2": "cached ColQwen2 page scores -> matched 5% page budget -> fresh generate read "
                               "(paq_retrieval_arms accounting under reader 2)",
                 "full_r2": "keep=100% restricted decode (same-backend ceiling)",
                 "random_r2": "OPTIONAL seed-0 random stripe@5%, one draw per doc"},
        "prefill": {"mode": "page-aligned chunked (~8192 tok) by default for the 32B memory envelope",
                    "identity_gate": "--identity-check MUST pass (chunked == single-shot token-exact on >=2 "
                                     "docs) on the decode reader before believing any arm; validate on the 8B "
                                     "first (no download needed)"},
        "PRIMARY_BAR": "doc-cluster LB95(paqkv_sel_r2 - colqwen_r2) > 0 on mmlongdoc (paq.cluster_lb95, seed 0, "
                       "n_boot 10000) -> READER2_TRANSFERS: the selection signal helps a reader it was never "
                       "tuned on (the headline comparison replicated under reader 2).",
        "SECONDARY_reported_not_gated": [
            f"paqkv_sel_r2 vs full_r2 (report LB95; non-inferiority margin {NONINF_MARGIN} descriptive only)",
            "paqkv_sel_r2 vs random_r2 if --with-random (mechanism under reader 2)",
            "cross-reader: full_r2 vs cached full_8b (capacity), paqkv_sel_r2 vs cached paqkv_8b",
            "mapping-mode counts (exact vs proportional) + realized token fractions"],
        "POWER_FLOORS": {"Q_FLOOR": Q_FLOOR, "D_FLOOR": D_FLOOR, "expected": {"n_q": 444, "n_docs": 80}},
        "MISSINGNESS": "OOM-skipped docs/queries recorded as explicit rows; complete-case primary + adversarial "
                       "worst-case (missing -> method 0 / comparator 1) reported; verdict FRAGILE if it flips.",
        "STOP_rule": "LB95(paqkv_sel_r2 - colqwen_r2) <= 0 -> READER2_NO_TRANSFER: scope the paper claim to the "
                     "8B reader; escalate to orchestrator + off-meter Sol review before any wording change.",
    }
    json.dump(meta, open(META_OUT, "w"), indent=2)
    os.chmod(META_OUT, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"[frozen] {META_OUT} (chmod 444)")
    return meta


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU helpers (orchestrator runs these)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _pin_docs() -> List[Dict]:
    pin = json.load(open(PIN))
    return [d for d in pin["docs"] if d["cell"] == CELL]


def _load_reader_model(model_id: str):
    """Any Qwen3-VL checkpoint, sdpa (paqc_spike.load_model_sdpa parameterized). The restricted-mask path needs
    the Qwen3-VL M-RoPE API (model.model.get_rope_index) — refuse anything else loudly."""
    C._ipv4(); os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    proc = AutoProcessor.from_pretrained(model_id, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa").eval()
    assert hasattr(model, "model") and hasattr(model.model, "get_rope_index"), \
        f"{model_id}: no get_rope_index — the restricted-mask path supports the Qwen3-VL family only"
    return model, proc


def prefill_context_chunked(model, inputs, full_pos, ctx_end, runs, chunk_target: int = CHUNK_TARGET):
    """Chunked page-aligned prefill of [0,ctx_end) -> retained KV cache. Causal, positions explicit, logits
    discarded per chunk. Identity vs paqc_spike.prefill_context is validated by --identity-check."""
    import torch
    bounds = chunk_bounds(runs, ctx_end, chunk_target)
    igt = inputs.get("image_grid_thw")
    pv = inputs.get("pixel_values")
    poff = patch_offsets(igt.tolist()) if igt is not None else None
    past = None
    for (ts, te, plo, phi) in bounds:
        kw = {}
        if pv is not None and phi > plo:
            kw["pixel_values"] = pv[poff[plo]:poff[phi]]
            kw["image_grid_thw"] = igt[plo:phi]
        with torch.no_grad():
            out = model(input_ids=inputs["input_ids"][:, ts:te],
                        position_ids=full_pos[:, :, ts:te].contiguous(),
                        past_key_values=past, use_cache=True, logits_to_keep=1, **kw)
        past = out.past_key_values
        del out
    return past


def _gen_read(model, proc, item, keep_pages, target_tokens, max_new=GEN_MAX_NEW):
    """Fresh generate read of a page subset (the kg1/paq_retrieval_arms read math via build_full_inputs)."""
    import torch
    inputs, _ = C.build_full_inputs(proc, model, item, keep_pages or [0], target_tokens)
    input_len = inputs["input_ids"].size(1)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=proc.tokenizer.pad_token_id)
    return proc.decode(out[0, input_len:], skip_special_tokens=True)


def _cached_maps():
    """(doc,qi) -> cached 8B paqkv / vis_sel_5 ; rf/full/oracle ; ColQwen2 per-page scores."""
    pk, cc = {}, {}
    for l in open(PAQKV_ROWS):
        r = json.loads(l)
        pk[(r["doc"], r["qi"])] = r                        # keep LAST
    for l in open(CACHED_RESULTS):
        r = json.loads(l)
        if r.get("cell") != CELL:
            continue
        acc = r.get("by_b", {}).get(f"{R}", {}).get("acc", {})
        cc[(r["doc_name"], r["qi"])] = {"rf_8b": acc.get("retrieval_fresh"),
                                        "full_8b": r.get("single", {}).get("full"),
                                        "oracle": r.get("single", {}).get("oracle")}
    retr = json.load(open(RETR_SCORES))["perq"]
    cq = {}
    for k, v in retr.items():
        cell, doc, qi = k.split("|")
        if cell == CELL:
            cq[(doc, int(qi))] = v["retrieval_fresh"]
    return pk, cc, cq


# ── Phase S: recompute the frozen-V0 per-query selections on the 8B ──
def select(limit: int = 0):
    import torch
    docs = _pin_docs()
    if limit:
        docs = docs[:limit]
    pin_sha = hashlib.sha256(open(PIN, "rb").read()).hexdigest()
    state = {"config": {"scorer": "v0", "block": BLOCK, "r": R, "model": SELECT_MODEL, "pin": PIN,
                        "pin_sha256": pin_sha, "config_hash": sel_config_hash(pin_sha)}, "docs": {}}
    if os.path.exists(SEL_OUT):
        state = json.load(open(SEL_OUT))
        assert state["config"]["config_hash"] == sel_config_hash(pin_sha), "stale selections config — remove file"
    pk, _, _ = _cached_maps()
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_reader2_select {os.getpid()} {time.time()}\n")
    try:
        model, proc = C.load_model_sdpa()                  # the 8B selector, sdpa (preview toggles eager)
        img_tok = model.config.image_token_id
        for doc in docs:
            dn = doc["doc_name"]
            if dn in state["docs"]:
                continue
            t0 = time.time(); torch.cuda.empty_cache()
            item0 = C._item_for_query(doc, doc["queries"][0])
            inp0, _ = C.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
            ids0 = inp0["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids0, img_tok)
            assert len(runs) == doc["n_pages"], f"runs {len(runs)} != pages {doc['n_pages']}"
            ctx_end = runs[-1][1]
            stripe = C.stripe_blocks(runs, BLOCK)
            fp0 = C.full_positions(model, inp0, img_tok)
            try:
                past = C.prefill_context(model, inp0, fp0, ctx_end)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                state["docs"][dn] = {"skip": "prefill-oom"}
                json.dump(state, open(SEL_OUT, "w"))
                print(f"  [S] {dn[:20]} PREFILL-OOM (recorded)", flush=True); continue
            drec = {"ctx_end": ctx_end, "runs": [[s, e] for (s, e) in runs],
                    "vis_tokens": sum(b["ntok"] for b in stripe), "queries": []}
            try:
                for qi, q in enumerate(doc["queries"]):
                    item = C._item_for_query(doc, q)
                    inputs, _ = C.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                    assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
                    fp = C.full_positions(model, inputs, img_tok)
                    ts = C.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                    sel = C.select_blocks(C.block_scores_from_tokens(ts, stripe), stripe, R)
                    vis_sel = sum(stripe[i]["ntok"] for i in sel)
                    cached = pk.get((dn, qi), {}).get("vis_sel_5")
                    match = (cached is None) or (vis_sel == cached)
                    drec["queries"].append({"qi": qi, "sel": sel, "vis_sel": vis_sel,
                                            "cached_vis_sel_5": cached, "match": bool(match)})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); del past
                state["docs"][dn] = {"skip": "preview-oom"}
                json.dump(state, open(SEL_OUT, "w"))
                print(f"  [S] {dn[:20]} PREVIEW-OOM (recorded)", flush=True); continue
            del past; torch.cuda.empty_cache()
            state["docs"][dn] = drec
            json.dump(state, open(SEL_OUT, "w"))
            print(f"  [S] {dn[:22]:22s} nq={len(drec['queries'])} ctx={ctx_end} "
                  f"match={sum(x['match'] for x in drec['queries'])}/{len(drec['queries'])} "
                  f"{time.time()-t0:.0f}s", flush=True)
        del model; torch.cuda.empty_cache()
        # consistency recomputed over ALL stored docs (resume-safe, not just this run's counters)
        allq = [q for d in state["docs"].values() for q in d.get("queries", [])]
        n_match = sum(1 for q in allq if q.get("cached_vis_sel_5") is not None and q["match"])
        n_mismatch = sum(1 for q in allq if not q["match"])
        state["consistency"] = {"n_q": len(allq), "n_vis_sel_match": n_match, "n_vis_sel_mismatch": n_mismatch}
        json.dump(state, open(SEL_OUT, "w"))
        print(f"[S] wrote {SEL_OUT}: {len(state['docs'])} docs, {len(allq)} q, "
              f"vis_sel match {n_match} / mismatch {n_mismatch}", flush=True)
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ── identity gate: chunked prefill == single-shot == vanilla generate (TEST-A discipline) ──
def identity_check(reader_id: str, n_docs: int = 2, max_new: int = 32, chunk_target: int = CHUNK_TARGET):
    import torch
    docs = sorted(_pin_docs(), key=lambda d: d["n_pages"])[:n_docs]   # smallest docs = cheapest identity probe
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_reader2_identity {os.getpid()} {time.time()}\n")
    try:
        model, proc = _load_reader_model(reader_id)
        img_tok = model.config.image_token_id
        eset = C.eos_ids(model)
        rows = []
        for doc in docs:
            q = doc["queries"][0]
            item = C._item_for_query(doc, q)
            inputs, _ = C.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
            ids = inputs["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids, img_tok); ctx_end = runs[-1][1]
            fp = C.full_positions(model, inputs, img_tok)
            T = inputs["input_ids"].shape[1]
            with torch.no_grad():
                gv = model.generate(**inputs, max_new_tokens=max_new, do_sample=False,
                                    pad_token_id=proc.tokenizer.pad_token_id)
            van = gv[0, T:].tolist()
            past_s = C.prefill_context(model, inputs, fp, ctx_end)
            res_s = C.restricted_decode(model, proc, inputs, past_s, fp, ctx_end, [True] * ctx_end, eset, max_new)
            del past_s; torch.cuda.empty_cache()
            past_c = prefill_context_chunked(model, inputs, fp, ctx_end, runs, chunk_target)
            res_c = C.restricted_decode(model, proc, inputs, past_c, fp, ctx_end, [True] * ctx_end, eset, max_new)
            del past_c; torch.cuda.empty_cache()
            row = {"doc": doc["doc_name"], "n_pages": doc["n_pages"], "ctx_end": ctx_end,
                   "chunked_eq_single": res_c["gen_ids"] == res_s["gen_ids"],
                   "single_eq_vanilla": res_s["gen_ids"] == van[:len(res_s["gen_ids"])],
                   "van_text": proc.decode(van, skip_special_tokens=True)[:80],
                   "chunk_text": res_c["text"][:80]}
            rows.append(row)
            print(f"  [ID] {doc['doc_name'][:20]:20s} ctx={ctx_end} chunk==single={row['chunked_eq_single']} "
                  f"single==vanilla={row['single_eq_vanilla']}", flush=True)
        del model; torch.cuda.empty_cache()
        verdict = "PASS" if all(r["chunked_eq_single"] for r in rows) else "FAIL"
        out = {"reader": reader_id, "chunk_target": chunk_target, "verdict": verdict, "rows": rows}
        json.dump(out, open(IDENTITY_OUT, "w"), indent=2)
        print(f"IDENTITY-CHECK {verdict} -> {IDENTITY_OUT}")
        return out
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


# ── Phase D: decode all arms on reader 2 ──
def decode(reader_id: str, limit: int = 0, with_random: bool = False, chunk: bool = True,
           max_new: int = GEN_MAX_NEW):
    assert os.path.exists(META_OUT), f"frozen bar {META_OUT} missing — run --freeze first (discipline)"
    assert os.path.exists(SEL_OUT), f"{SEL_OUT} missing — run --select first"
    import torch
    sel_state = json.load(open(SEL_OUT))
    cons = sel_state.get("consistency", {})
    if cons.get("n_q"):
        mism = cons.get("n_vis_sel_mismatch", 0) / max(1, cons["n_q"])
        assert mism <= 0.05, f"selection consistency mismatch rate {mism:.3f} > 5% — investigate before decode"
    pk, cc, cq = _cached_maps()
    docs = _pin_docs()
    if limit:
        docs = docs[:limit]
    done = set()
    if os.path.exists(RESULTS_OUT):
        for l in open(RESULTS_OUT):
            try:
                r = json.loads(l)
                if r.get("reader") == reader_id:
                    done.add((r["doc"], r["qi"]))
            except Exception:
                pass
    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_reader2_decode {os.getpid()} {time.time()}\n")
    try:
        model, proc = _load_reader_model(reader_id)
        img_tok = model.config.image_token_id
        eset = C.eos_ids(model)
        out_f = open(RESULTS_OUT, "a")

        def skip_doc(doc, reason, ctx=None):
            for qi, q in enumerate(doc["queries"]):
                if (doc["doc_name"], qi) in done:
                    continue
                out_f.write(json.dumps({"cell": CELL, "doc": doc["doc_name"], "qi": qi, "qid": q["id"],
                                        "reader": reader_id, "skip": reason, "ctx_end_r2": ctx,
                                        "gold": q["gold_page_indices"]}) + "\n")
            out_f.flush()

        for doc in docs:
            dn = doc["doc_name"]; n = doc["n_pages"]
            srec = sel_state["docs"].get(dn)
            if srec is None or srec.get("skip"):
                skip_doc(doc, f"no-selection:{(srec or {}).get('skip', 'missing')}"); continue
            if all((dn, qi) in done for qi in range(len(doc["queries"]))):
                continue
            t0 = time.time(); torch.cuda.empty_cache()
            runs8 = [tuple(x) for x in srec["runs"]]
            item0 = C._item_for_query(doc, doc["queries"][0])
            inp0, _ = C.build_full_inputs(proc, model, item0, list(range(n)), doc["target_tokens"])
            ids0 = inp0["input_ids"][0].tolist()
            runs2 = C1.image_token_runs(ids0, img_tok)
            assert len(runs2) == n, f"reader2 runs {len(runs2)} != pages {n}"
            ctx_end = runs2[-1][1]
            stripe2 = C.stripe_blocks(runs2, BLOCK)
            vis_tot = sum(b["ntok"] for b in stripe2)
            fp0 = C.full_positions(model, inp0, img_tok)
            try:
                past = (prefill_context_chunked(model, inp0, fp0, ctx_end, runs2)
                        if chunk else C.prefill_context(model, inp0, fp0, ctx_end))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache(); print(f"  [D] {dn[:20]} PREFILL-OOM (recorded)", flush=True)
                skip_doc(doc, "prefill-oom", ctx_end); continue
            rand_sel = None
            if with_random:                                # one seed-0 draw per doc (mirrors the screen arm)
                rng = random.Random(0)
                rand_sel = C.select_blocks([rng.random() for _ in stripe2], stripe2, R)
            for qi, q in enumerate(doc["queries"]):
                if (dn, qi) in done:
                    continue
                qs = next((x for x in srec["queries"] if x["qi"] == qi), None)
                if qs is None:
                    out_f.write(json.dumps({"cell": CELL, "doc": dn, "qi": qi, "qid": q["id"],
                                            "reader": reader_id, "skip": "no-selection-q"}) + "\n")
                    continue
                item = C._item_for_query(doc, q)
                inputs, _ = C.build_full_inputs(proc, model, item, list(range(n)), doc["target_tokens"])
                assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
                fp = C.full_positions(model, inputs, img_tok)
                inputs.pop("pixel_values", None)
                sel2, mapping = map_selection(qs["sel"], runs8, runs2)
                vis_sel = sum(stripe2[i]["ntok"] for i in sel2)
                rec = {"cell": CELL, "doc": dn, "qi": qi, "qid": q["id"], "n_pages": n, "reader": reader_id,
                       "ctx_end_r2": ctx_end, "mapping": mapping, "vis_tokens_r2": vis_tot,
                       "vis_sel_r2": vis_sel, "realized_frac_r2": round((vis_sel + (ctx_end - vis_tot)) / ctx_end, 4),
                       "gold": q["gold_page_indices"],
                       "paqkv_8b": pk.get((dn, qi), {}).get("paqkv_0.05"), **cc.get((dn, qi), {}),
                       "paqkv_sel_r2": None, "full_r2": None, "colqwen_r2": None}

                def dec(allowed):
                    return mmlb_scoring.score_item(
                        "docqa",
                        C.restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, max_new)["text"],
                        item)

                try:
                    rec["paqkv_sel_r2"] = dec(C.allowed_from_blocks(ctx_end, runs2, stripe2, sel2))
                    rec["full_r2"] = dec([True] * ctx_end)
                    if with_random and rand_sel is not None:
                        rec["random_r2"] = dec(C.allowed_from_blocks(ctx_end, runs2, stripe2, rand_sel))
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache(); rec["skip"] = "decode-oom"
                cqs = cq.get((dn, qi))
                if cqs is not None:
                    keep = Q.select_budget(cqs, [1] * n, R)          # MATCHED 5% page budget (retrieval arm math)
                    rec["keep_colq"] = keep
                    try:
                        rec["colqwen_r2"] = mmlb_scoring.score_item(
                            "docqa", _gen_read(model, proc, item, keep, doc["target_tokens"], max_new), item)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache(); rec["skip_colq"] = "read-oom"
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
                print(f"  [D] {dn[:18]:18s} q{qi} map={mapping} sel={rec['paqkv_sel_r2']} "
                      f"colq={rec['colqwen_r2']} full={rec['full_r2']}", flush=True)
            del past; torch.cuda.empty_cache()
            print(f"  [D] {dn[:22]:22s} done {time.time()-t0:.0f}s "
                  f"peak={torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
        out_f.close()
        del model; torch.cuda.empty_cache()
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")
    verdict(reader_id)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU — verdict
# ════════════════════════════════════════════════════════════════════════════════════════════════

def verdict(reader_id: str = READER2_DEFAULT):
    meta = json.load(open(META_OUT))
    dedup = {}
    for l in open(RESULTS_OUT):
        r = json.loads(l)
        if r.get("reader") == reader_id:
            dedup[(r["doc"], r["qi"])] = r
    rows = list(dedup.values())
    for r in rows:
        r["doc_name"] = r["doc"]                          # cluster_lb95 key
    pin_nq = sum(len(d["queries"]) for d in _pin_docs())

    comp = [r for r in rows if r.get("paqkv_sel_r2") is not None and r.get("colqwen_r2") is not None]
    n_docs = len({r["doc"] for r in comp})
    primary = _cl(rows, "paqkv_sel_r2", "colqwen_r2")
    vs_full = _cl(rows, "paqkv_sel_r2", "full_r2")
    vs_rand = _cl(rows, "paqkv_sel_r2", "random_r2")
    cross_full = _cl(rows, "full_r2", "full_8b")
    cross_sel = _cl(rows, "paqkv_sel_r2", "paqkv_8b")
    mean = lambda k: (lambda v: round(sum(v) / len(v), 4) if v else None)(
        [x[k] for x in rows if x.get(k) is not None])
    vd = classify(primary["lb95"] if primary else None, len(comp), n_docs)

    # adversarial worst-case on the primary: every pin query missing from the paired set -> method 0 / comparator 1
    n_missing = pin_nq - len(comp)
    base_sum = sum(r["paqkv_sel_r2"] - r["colqwen_r2"] for r in comp)
    worst = (base_sum - max(0, n_missing)) / max(1, len(comp) + max(0, n_missing))
    fragile = vd == "READER2_TRANSFERS" and worst <= 0

    out = {
        "verdict": vd, "fragile_to_missingness": bool(fragile), "reader": reader_id, "cell": CELL, "b": R,
        "n_rows": len(rows), "n_paired_primary": len(comp), "n_docs_primary": n_docs,
        "n_pin_q": pin_nq, "n_missing_vs_pin": n_missing, "worstcase_primary_delta": round(worst, 4),
        "n_skip_rows": sum(1 for r in rows if r.get("skip")),
        "mapping_counts": dict(collections.Counter(r.get("mapping") for r in rows if r.get("mapping"))),
        "means": {k: mean(k) for k in ("paqkv_sel_r2", "colqwen_r2", "full_r2", "random_r2",
                                       "paqkv_8b", "rf_8b", "full_8b", "oracle", "realized_frac_r2")},
        "PRIMARY_LB95_paqkv_sel_r2_minus_colqwen_r2": primary,
        "SECONDARY": {"vs_full_r2": vs_full, "noninf_margin_descriptive": NONINF_MARGIN,
                      "vs_random_r2": vs_rand, "cross_reader_full_r2_minus_full_8b": cross_full,
                      "cross_reader_paqkv_sel_r2_minus_paqkv_8b": cross_sel},
        "selection_consistency": json.load(open(SEL_OUT)).get("consistency") if os.path.exists(SEL_OUT) else None,
        "identity_check": json.load(open(IDENTITY_OUT)) if os.path.exists(IDENTITY_OUT) else "NOT RUN",
        "frozen_bar": meta["PRIMARY_BAR"],
        "provenance": {"pin": PIN, "selections": SEL_OUT, "paqkv_rows": PAQKV_ROWS,
                       "cached_results": CACHED_RESULTS, "retr_scores": RETR_SCORES, "meta": META_OUT},
    }
    json.dump(out, open(VERDICT_OUT, "w"), indent=2)
    print("=" * 100)
    print(f"2nd-READER GENERALITY — {reader_id} on mmlongdoc @ b={R} (doc-cluster LB95, seed 0)")
    print("=" * 100)
    m = out["means"]
    print(f"  paqkv_sel_r2={m['paqkv_sel_r2']}  colqwen_r2={m['colqwen_r2']}  full_r2={m['full_r2']}  "
          f"random_r2={m['random_r2']}")
    print(f"  cached 8B: paqkv={m['paqkv_8b']}  rf={m['rf_8b']}  full={m['full_8b']}  oracle={m['oracle']}")
    print(f"  PRIMARY LB95(paqkv_sel_r2 - colqwen_r2) = {primary}")
    print(f"  SECONDARY vs full_r2 = {vs_full}")
    print(f"  VERDICT: {vd} (fragile: {fragile}; paired {len(comp)}/{pin_nq}; mapping {out['mapping_counts']})")
    print(f"[written] {VERDICT_OUT}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--select", action="store_true")
    ap.add_argument("--identity-check", action="store_true", dest="identity")
    ap.add_argument("--decode", action="store_true")
    ap.add_argument("--verdict", action="store_true")
    ap.add_argument("--reader", default=READER2_DEFAULT)
    ap.add_argument("--limit", type=int, default=0, help="doc limit for smoke runs")
    ap.add_argument("--with-random", action="store_true", dest="with_random")
    ap.add_argument("--no-chunk", action="store_true", dest="no_chunk")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.freeze:
        freeze_meta(); return
    if args.select:
        select(args.limit); return
    if args.identity:
        identity_check(args.reader); return
    if args.decode:
        decode(args.reader, args.limit, args.with_random, not args.no_chunk); return
    if args.verdict:
        verdict(args.reader); return
    ap.error("pass --selftest | --freeze | --select | --identity-check | --decode | --verdict")


if __name__ == "__main__":
    main()
