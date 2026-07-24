#!/usr/bin/env python
"""paq_qwen25vl_reader — Qwen2.5-VL-7B PAQ-KV reader-own selection (framing B).

Builds the PAQ-KV method arm with Qwen2.5-VL as a fully independent reader:
  - Qwen M-RoPE prompt construction at each doc's pinned target_tokens budget
  - Qwen-owned question->context attention preview (v0)
  - Qwen-owned block selection at R=0.05 (stripe-64 over image-token runs)
  - Reversible restricted decode via 4D additive mask over retained KV
  - Comparator: cached ColQwen2 page ranking -> Qwen fresh read at matched 5% page budget

CPU paths:
  --selftest, --freeze, --verdict
GPU paths (orchestrator-owned):
  --identity-check, --decode
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import socket
import stat
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c1_selector as C1
import kg1_screen as K
import mmlb_scoring
import paq as P
import paqc_spike as C
import qselect_kv as Q

CELL = os.environ.get("PAQ_CELL", "mmlongdoc")
_CELL_SUFFIX = "" if CELL == "mmlongdoc" else "_" + CELL  # cell-specific output paths (mmlongdoc = unchanged)
PIN = P.CONFIRM_PIN
MID = "Qwen/Qwen2.5-VL-7B-Instruct"
READER_DEFAULT = MID
PAQKV_ROWS_8B = "research/paqc_mmlo_topup_results.jsonl"
RETR_SCORES = "research/paq_retrieval_scores.json"
CACHED_RESULTS = P.OUT

META_OUT = f"research/paq_qwen25vl{_CELL_SUFFIX}_frozen_meta.json"
RESULTS_OUT = f"research/paq_qwen25vl{_CELL_SUFFIX}_results.jsonl"
IDENTITY_OUT = f"research/paq_qwen25vl{_CELL_SUFFIX}_identity.json"
VERDICT_OUT = f"research/paq_qwen25vl{_CELL_SUFFIX}_verdict.json"

R = C.R
BLOCK = C.BLOCK
GEN_MAX_NEW = C.GEN_MAX_NEW
IMG_TOKEN_ID = 151655
Q_FLOOR, D_FLOOR = 300, 60
NONINF_MARGIN = -0.03
COVERAGE_FLOOR_FRAC = 0.9
TARGET_CTX = -1
BUDGET_POLICY = ("pin_target_tokens; per-image PRE-RESIZE to per_img_tokens=max(64,0.8*target//n_pages) budget "
                 "(Qwen2.5-VL proc ignores max_pixels) -> total visual <=0.8*target (~52K@65536), keeps ctx well "
                 "under the 128K limit; single-shot prefill; matched 5% blocks vs 5% pages")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE helpers (CPU-selftestable)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _force_ipv4() -> None:
    _orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, socket.AF_INET, t, pr, fl)


def _script_hash(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _self_code_hash() -> str:
    return _script_hash(os.path.abspath(__file__))


def _tracked_code_paths() -> Dict[str, str]:
    this = os.path.abspath(__file__)
    base = os.path.dirname(this)
    return {
        "paq_qwen25vl_reader.py": this,
        "paqc_spike.py": os.path.abspath(os.path.join(base, "paqc_spike.py")),
        "paq.py": os.path.abspath(os.path.join(base, "paq.py")),
    }


def _current_code_hashes() -> Dict[str, str]:
    return {name: _script_hash(path) for name, path in _tracked_code_paths().items()}


def _resolved_revision(reader_id: str) -> str:
    repo = reader_id.replace("/", "--")
    snaps = sorted({
        os.path.basename(os.path.normpath(p))
        for p in glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo}/snapshots/*"))
        if os.path.isdir(p)
    })
    assert len(snaps) == 1, (
        f"expected exactly one cached snapshot revision for {reader_id}; "
        f"found {len(snaps)}: {snaps}"
    )
    return snaps[0]


def _run_manifest_payload(
    pin_sha: str,
    code_hashes: Dict[str, str],
    reader: str,
    model_revision: str,
    budget: float,
    block: int,
    target_ctx: int,
    budget_policy: str,
    gen_max_new: int,
) -> Dict:
    return {
        "pin_sha": pin_sha,
        "code_hashes": code_hashes,
        "reader": reader,
        "model_revision": model_revision,
        "R": budget,
        "BLOCK": block,
        "TARGET_CTX": target_ctx,
        "budget_policy": budget_policy,
        "GEN_MAX_NEW": int(gen_max_new),
    }


def _run_manifest_sha(payload: Dict) -> str:
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def _identity_gate_ok(
    identity_obj: Dict,
    reader: str,
    code_hash: str,
    model_revision: Optional[str] = None,
) -> Tuple[bool, Dict]:
    rows = identity_obj.get("rows", [])
    bound = (
        identity_obj.get("reader") == reader
        and identity_obj.get("code_hash") == code_hash
        and (
            model_revision is None
            or identity_obj.get("model_revision") == model_revision
        )
    )
    non_skipped = [r for r in rows if not r.get("skip")]
    # AUTHORITATIVE faithfulness = teacher-forced: all-true 4D-mask argmax == native-causal argmax everywhere
    # (paqc_spike.identity_audit criterion — the test that validated the 8B method). NOT token-for-token generate
    # match (single_eq_vanilla), which flags the benign generate is_causal-fastpath kernel artifact.
    good_rows = [r for r in non_skipped if r.get("mask_faithful") is True]
    restrict_rows = [r for r in non_skipped if r.get("restrict_changes_output") is True]
    has_large = any(int(r.get("n_pages", 0)) >= 30 for r in non_skipped)
    n_distinct_docs = len({r.get("doc") for r in non_skipped if r.get("doc")})
    # restrictive-mask sensitivity: an IGNORED sparse mask would change NOTHING on ANY doc, so >=1 non-skipped
    # doc whose restrictive-mask decode differs from vanilla is conclusive proof the mask gates attention. We do
    # NOT require ALL docs to change: some doc queries are text-answerable (the correctly-applied mask leaves the
    # answer unchanged), which is about the question, not the mask.
    ok = (
        bound
        and len(non_skipped) >= 2
        and n_distinct_docs >= 2
        and has_large
        and len(good_rows) == len(non_skipped)
        and len(restrict_rows) >= 1
    )
    detail = {
        "bound_reader_and_code_hash": bool(bound),
        "n_rows": len(rows),
        "n_rows_non_skipped": len(non_skipped),
        "n_distinct_docs_non_skipped": n_distinct_docs,
        "n_rows_mask_faithful": len(good_rows),
        "n_rows_restrict_changes_output_true": len(restrict_rows),
        "has_doc_ge_30_pages": bool(has_large),
        "ok": bool(ok),
    }
    if model_revision is not None:
        detail["expected_model_revision"] = model_revision
        detail["bound_model_revision"] = identity_obj.get("model_revision") == model_revision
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
    pin_nq: int,
    n_missing: int,
    imputed_lb95: Optional[float],
) -> str:
    if not identity_ok:
        return "INCOMPATIBLE"
    if (
        n_paired < Q_FLOOR
        or n_docs < D_FLOOR
        or n_paired < (COVERAGE_FLOOR_FRAC * pin_nq)
    ):
        return "INCOMPLETE"
    if primary_lb95 is None or primary_lb95 <= 0:
        return "READER2_NO_TRANSFER"
    if n_missing == 0:
        return "READER2_TRANSFERS"
    if imputed_lb95 is None or imputed_lb95 <= 0:
        return "READER2_NO_TRANSFER"
    return "READER2_TRANSFERS"


def _pin_lookup(pin_docs: List[Dict]) -> Dict[Tuple[str, int], Dict]:
    out = {}
    for d in pin_docs:
        for qi, q in enumerate(d["queries"]):
            out[(d["doc_name"], int(qi))] = {
                "cell": d.get("cell", CELL),
                "qid": q["id"],
            }
    return out


def _filter_reader_rows_for_verdict(
    rows: List[Dict],
    reader_id: str,
    run_manifest_sha: str,
    frozen_max_new: int,
    pin_lookup: Dict[Tuple[str, int], Dict],
) -> Tuple[List[Dict], Dict]:
    dedup = {}
    n_scanned = 0
    n_dropped_manifest = 0
    n_dropped_max_new = 0
    n_off_pin = 0
    for r in rows:
        if r.get("reader") != reader_id:
            continue
        n_scanned += 1
        if r.get("run_manifest_sha") != run_manifest_sha:
            n_dropped_manifest += 1
            continue
        try:
            row_max_new = int(r.get("max_new"))
        except Exception:
            n_dropped_max_new += 1
            continue
        if row_max_new != int(frozen_max_new):
            n_dropped_max_new += 1
            continue
        try:
            qi = int(r.get("qi"))
        except Exception:
            n_off_pin += 1
            continue
        key = (r.get("doc"), qi)
        pin = pin_lookup.get(key)
        if pin is None or r.get("cell") != pin["cell"] or r.get("qid") != pin["qid"]:
            n_off_pin += 1
            continue
        rr = dict(r)
        rr["qi"] = qi
        dedup[key] = rr
    kept = list(dedup.values())
    stats = {
        "n_reader_rows_scanned": n_scanned,
        "n_dropped_manifest_mismatch": n_dropped_manifest,
        "n_dropped_max_new_mismatch": n_dropped_max_new,
        "n_off_pin_rows": n_off_pin,
        "n_kept_after_validation": len(kept),
        "coverage_floor_frac": COVERAGE_FLOOR_FRAC,
    }
    return kept, stats


# ════════════════════════════════════════════════════════════════════════════════════════════════
# Data/model utilities
# ════════════════════════════════════════════════════════════════════════════════════════════════

def build_full_inputs_q25(proc, model, item, keep_pages, target_tokens):
    """Qwen2.5-VL analog of paqc_spike.build_full_inputs, but PRE-RESIZES each page image to the per-image
    token budget. VERIFIED (CPU): Qwen2.5-VL's processor IGNORES the per-image max_pixels (content dict,
    processor_kwargs, and setattr all leave every page at native ~2500 tok), which blows a many-page doc past
    the 128K ctx limit (t480: 104pp -> 262K). Pre-resizing is processor-agnostic and reproduces the INTENDED
    per_img_tokens budget: with per_img_tokens = max(64, 0.8*target // n_img), total visual <= 0.8*target
    (~52K at target 65536) for big docs (native for small docs) -> every doc stays well under 128K. Byte-for-byte
    identical template/sysp/continue_final_message to paqc_spike.build_full_inputs; only the image pixels shrink."""
    from PIL import Image
    txt, imgs, question, sysp = K.render_context(item, keep_pages)
    n_img = max(1, len(imgs))
    per_img_tokens = max(64, int(0.8 * target_tokens) // n_img)
    per_img_px = per_img_tokens * 28 * 28
    parts = re.split(r"(<image>)", txt)
    content, k = [], 0
    for c in parts:
        if c == "<image>":
            im = Image.open(imgs[k]).convert("RGB")
            w, h = im.size
            if w * h > per_img_px:
                s = math.sqrt(per_img_px / float(w * h))
                im = im.resize((max(28, int(w * s)), max(28, int(h * s))))
            content.append({"type": "image", "image": im})
            k += 1
        elif c:
            content.append({"type": "text", "text": c})
    assert k == len(imgs), f"image count mismatch {k} vs {len(imgs)}"
    messages = [{"role": "user", "content": content},
                {"role": "assistant", "content": [{"type": "text", "text": sysp}]}]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=False,
                                      continue_final_message=True, return_dict=True,
                                      return_tensors="pt").to(model.device)
    return inputs, sysp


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
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(reader_id, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        reader_id,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation="sdpa",
    ).eval()
    assert hasattr(model.model, "get_rope_index"), "no get_rope_index"
    return model, proc


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU: freeze
# ════════════════════════════════════════════════════════════════════════════════════════════════

def freeze_meta():
    if os.path.exists(META_OUT):
        print(f"[freeze] {META_OUT} already exists (frozen) — not overwriting")
        return json.load(open(META_OUT))
    pin_sha = _script_hash(PIN)
    code_hashes = _current_code_hashes()
    model_revision = _resolved_revision(MID)
    run_manifest_payload = _run_manifest_payload(
        pin_sha=pin_sha,
        code_hashes=code_hashes,
        reader=MID,
        model_revision=model_revision,
        budget=R,
        block=BLOCK,
        target_ctx=TARGET_CTX,
        budget_policy=BUDGET_POLICY,
        gen_max_new=GEN_MAX_NEW,
    )
    meta = {
        "name": "Qwen2.5-VL-7B reader-own PAQ-KV transfer harness (framing B, mmlongdoc)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pin": PIN,
        "pin_sha256": pin_sha,
        "cell": CELL,
        "budget": R,
        "reader": MID,
        "model_revision": model_revision,
        "scorer": "v0 (mean over all heads + question rows, averaged over layers)",
        "block": BLOCK,
        "TARGET_CTX": TARGET_CTX,
        "budget_policy": BUDGET_POLICY,
        "GEN_MAX_NEW": GEN_MAX_NEW,
        "image_token_id": IMG_TOKEN_ID,
        "code_hashes": code_hashes,
        "run_manifest_sha": _run_manifest_sha(run_manifest_payload),
        "PRIMARY_BAR": (
            "READER2_TRANSFERS iff n_paired>=300 AND n_docs>=60 AND complete-case "
            "LB95(paqkv_q25-colqwen_q25)>0 AND (n_missing==0 OR adversarial-imputed LB95>0), with identity gate PASS."
        ),
        "STOP_rule": (
            "Identity gate fail -> INCOMPATIBLE; inadequate coverage/power floors -> INCOMPLETE; "
            "otherwise LB95<=0 -> READER2_NO_TRANSFER."
        ),
        "IDENTITY_GATE": (
            "research/paq_qwen25vl_identity.json must exist, be bound to this reader+code hash, and have "
            "matching model_revision, mask_faithful==True (teacher-forced: all-true 4D-mask argmax == native-causal "
            "argmax at every gen position, EAGER, same cache/positions — paqc_spike.identity_audit criterion; NOT "
            "token-for-token generate match, which flags the benign generate fastpath-kernel artifact) on all "
            "non-skipped rows, and restrict_changes_output==True on >=1 non-skipped doc (proof the sparse mask gates; "
            "an ignored mask changes nothing on ANY doc), across >=2 distinct non-skipped docs incl >=1 with n_pages>=30."
        ),
        "adversarial_policy": (
            "BINDING adversarial imputation: every missing pin query materialized in its doc cluster as "
            "paqkv_q25=0, colqwen_q25=1 before recomputing doc-cluster LB95."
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

    model_revision = _resolved_revision(reader_id)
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
        open(".haste_gpu.lock", "w").write(f"paq_qwen25vl_identity {os.getpid()} {time.time()}\n")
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
                inputs, _sysp = build_full_inputs_q25(proc, model, item, all_pages, d["target_tokens"])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "skip": "build-oom",
                })
                continue
            ids = inputs["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids, img_tok)
            if not runs:
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "skip": "no-image-runs",
                })
                continue
            ctx_end = runs[-1][1]
            T = len(ids)
            full_pos = C.full_positions(model, inputs, img_tok)
            with torch.no_grad():
                gv = model.generate(
                    **inputs,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=proc.tokenizer.pad_token_id,
                )
            van = gv[0, T:].tolist()
            try:
                past = C.prefill_context(model, inputs, full_pos, ctx_end)
                out_single = C.restricted_decode(
                    model, proc, inputs, past, full_pos, ctx_end, [True] * ctx_end, eos, max_new=max_new
                )
                allowed_restrict = [True] * ctx_end
                for s, e in runs:
                    for j in range(s, e):
                        allowed_restrict[j] = False
                out_restrict = C.restricted_decode(
                    model, proc, inputs, past, full_pos, ctx_end, allowed_restrict, eos, max_new=max_new
                )
                # TEACHER-FORCED faithfulness (paqc_spike.identity_audit criterion; the test that VALIDATED the
                # 8B method): all-true 4D-mask argmax == native-causal argmax at every gen position (EAGER, same
                # cache/positions). This is the AUTHORITATIVE gate — token-for-token generate divergence
                # (single_eq_vanilla=False) is the benign generate is_causal-fastpath kernel artifact, NOT a mask
                # defect (verified: max|Δlogit|=0.0 on Qwen2.5-VL when the SAME eager kernel is used).
                model.set_attn_implementation("eager")
                try:
                    lm, S, G = C._teacher_forced_logits(model, inputs, past, full_pos, ctx_end, van, use_4d_mask=True)
                    lu, _, _ = C._teacher_forced_logits(model, inputs, past, full_pos, ctx_end, van, use_4d_mask=False)
                finally:
                    model.set_attn_implementation("sdpa")
                n_mask_specific = sum(1 for i in range(G) if int(lm[S - 1 + i].argmax()) != int(lu[S - 1 + i].argmax()))
                max_logit_diff = max((float((lm[S - 1 + i] - lu[S - 1 + i]).abs().max()) for i in range(G)), default=0.0)
                del past
                torch.cuda.empty_cache()
                rows.append({
                    "doc": d["doc_name"],
                    "n_pages": d["n_pages"],
                    "ctx_end": ctx_end,
                    "T": T,
                    "mask_faithful": bool(n_mask_specific == 0),
                    "n_mask_specific_argmax_changes": int(n_mask_specific),
                    "max_masked_vs_unmasked_logit_absdiff": round(max_logit_diff, 5),
                    "single_eq_vanilla": out_single["gen_ids"] == van[:len(out_single["gen_ids"])],
                    "restrict_changes_output": out_restrict["gen_ids"] != van[:max_new],
                    "single_text": out_single["text"][:120],
                    "vanilla_text": proc.decode(van, skip_special_tokens=True)[:120],
                    "restrict_text": out_restrict["text"][:120],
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
                f"ctx={ctx_end:5d} T={T:5d}",
                flush=True,
            )
        del model
        torch.cuda.empty_cache()
        out = {
            "reader": reader_id,
            "expected_reader": MID,
            "model_revision": model_revision,
            "code_hash": _self_code_hash(),
            "rows": rows,
        }
        ok, detail = _identity_gate_ok(
            out,
            reader_id,
            out["code_hash"],
            model_revision=model_revision,
        )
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
    max_new: int = GEN_MAX_NEW,
):
    assert os.path.exists(META_OUT), f"frozen meta missing: {META_OUT} (run --freeze first)"
    meta = json.load(open(META_OUT))
    code_hash = _self_code_hash()
    resolved_revision = _resolved_revision(reader_id)
    current_hashes = _current_code_hashes()
    assert meta.get("reader") == reader_id, (
        f"frozen meta reader mismatch: meta={meta.get('reader')} run={reader_id}"
    )
    assert meta.get("model_revision") == resolved_revision, (
        f"frozen meta model_revision mismatch: meta={meta.get('model_revision')} "
        f"resolved={resolved_revision}"
    )
    assert meta.get("code_hashes") == current_hashes, (
        "frozen meta code_hashes do not match current files; re-freeze required"
    )
    manifest_payload = _run_manifest_payload(
        pin_sha=meta["pin_sha256"],
        code_hashes=meta["code_hashes"],
        reader=meta["reader"],
        model_revision=meta["model_revision"],
        budget=meta["budget"],
        block=meta["block"],
        target_ctx=meta["TARGET_CTX"],
        budget_policy=meta["budget_policy"],
        gen_max_new=meta["GEN_MAX_NEW"],
    )
    assert meta.get("run_manifest_sha") == _run_manifest_sha(manifest_payload), (
        "frozen meta run_manifest_sha mismatch; re-freeze required"
    )
    assert os.path.exists(IDENTITY_OUT), (
        f"identity artifact missing: {IDENTITY_OUT} (run --identity-check first)"
    )
    identity_obj = json.load(open(IDENTITY_OUT))
    assert identity_obj.get("verdict") == "PASS", "identity verdict is not PASS"
    assert identity_obj.get("reader") == reader_id, "identity reader mismatch"
    assert identity_obj.get("code_hash") == code_hash, "identity code_hash mismatch"
    assert identity_obj.get("model_revision") == resolved_revision, "identity model_revision mismatch"
    id_ok, id_detail = _identity_gate_ok(
        identity_obj,
        reader_id,
        code_hash,
        model_revision=resolved_revision,
    )
    assert id_ok, f"identity gate failed: {id_detail}"
    run_manifest_sha = meta["run_manifest_sha"]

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
                if (
                    r.get("reader") == reader_id
                    and r.get("run_manifest_sha") == run_manifest_sha
                    and int(r.get("max_new", -1)) == int(max_new)
                ):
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
                "mapping_mode": "qwen25-mrope-native",
                "gold": q["gold_page_indices"],
                "run_manifest_sha": run_manifest_sha,
                "max_new": int(max_new),
                "method_realized_frac": None,
                "colq_realized_vis_tokens": None,
                "colq_realized_frac": None,
                "colq_ctx_end": None,
            }
            rec.update(extra)
            out_f.write(json.dumps(rec) + "\n")
        out_f.flush()

    made = not os.path.exists(".haste_gpu.lock")
    if made:
        open(".haste_gpu.lock", "w").write(f"paq_qwen25vl_decode {os.getpid()} {time.time()}\n")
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
                inp0, _ = build_full_inputs_q25(proc, model, item0, all_pages, doc["target_tokens"])
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                skip_doc(out_f, doc, "build-oom")
                continue

            ids0 = inp0["input_ids"][0].tolist()
            runs0 = C1.image_token_runs(ids0, img_tok)
            if len(runs0) != doc["n_pages"]:
                skip_doc(
                    out_f,
                    doc,
                    "image-run-mismatch",
                    {"n_image_runs": len(runs0), "n_pages": doc["n_pages"]},
                )
                continue
            ctx_end = runs0[-1][1]
            stripe = C.stripe_blocks(runs0, BLOCK)
            vis_tot = sum(b["ntok"] for b in stripe)
            full_pos0 = C.full_positions(model, inp0, img_tok)
            try:
                past = C.prefill_context(model, inp0, full_pos0, ctx_end)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                skip_doc(out_f, doc, "prefill-oom", {"ctx_end": ctx_end, "T": len(ids0)})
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
                    "mapping_mode": "qwen25-mrope-native",
                    "gold": q["gold_page_indices"],
                    "paqkv_8b": paq8b.get((dn, qi)),
                    "rf_8b": baselines.get((dn, qi), {}).get("rf_8b"),
                    "full_8b": baselines.get((dn, qi), {}).get("full_8b"),
                    "oracle": baselines.get((dn, qi), {}).get("oracle"),
                    "run_manifest_sha": run_manifest_sha,
                    "max_new": int(max_new),
                    "paqkv_q25": None,
                    "full_q25": None,
                    "colqwen_q25": None,
                    "random_q25": None,
                    "method_realized_frac": None,
                    "colq_realized_vis_tokens": None,
                    "colq_realized_frac": None,
                    "colq_ctx_end": None,
                }
                try:
                    inputs, _ = build_full_inputs_q25(proc, model, item, all_pages, doc["target_tokens"])
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["skip"] = "query-build-oom"
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    continue

                idsq = inputs["input_ids"][0].tolist()
                runsq = C1.image_token_runs(idsq, img_tok)
                ce = runsq[-1][1] if runsq else len(idsq)
                if ce != ctx_end or idsq[:ctx_end] != ids0[:ctx_end]:
                    rec["skip"] = "prefix-not-stable"
                    out_f.write(json.dumps(rec) + "\n")
                    out_f.flush()
                    continue
                full_pos = C.full_positions(model, inputs, img_tok)

                try:
                    tok_scores = C.preview_tok_scores(
                        model, proc, past, ctx_end, full_pos, q["question"], scorer="v0"
                    )
                    bs = C.block_scores_from_tokens(tok_scores, stripe)
                    sel = C.select_blocks(bs, stripe, R)
                    vis_sel = sum(stripe[i]["ntok"] for i in sel)
                    rec["vis_sel"] = vis_sel
                    rec["realized_frac"] = round((vis_sel + (ctx_end - vis_tot)) / max(1, ctx_end), 4)
                    rec["method_realized_frac"] = rec["realized_frac"]
                    allowed = C.allowed_from_blocks(ctx_end, runs0, stripe, sel)
                    out_m = C.restricted_decode(
                        model, proc, inputs, past, full_pos, ctx_end, allowed, eos, max_new=max_new
                    )
                    rec["paqkv_q25"] = mmlb_scoring.score_item("docqa", out_m["text"], item)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["skip_method"] = "decode-oom"

                try:
                    out_ful = C.restricted_decode(
                        model, proc, inputs, past, full_pos, ctx_end, [True] * ctx_end, eos, max_new=max_new
                    )
                    rec["full_q25"] = mmlb_scoring.score_item("docqa", out_ful["text"], item)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    rec["skip_full"] = "decode-oom"

                if with_random and rand_sel is not None:
                    try:
                        out_r = C.restricted_decode(
                            model,
                            proc,
                            inputs,
                            past,
                            full_pos,
                            ctx_end,
                            C.allowed_from_blocks(ctx_end, runs0, stripe, rand_sel),
                            eos,
                            max_new=max_new,
                        )
                        rec["random_q25"] = mmlb_scoring.score_item("docqa", out_r["text"], item)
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
                        inp_col, _ = build_full_inputs_q25(proc, model, item, keep, doc["target_tokens"])
                        ids_col = inp_col["input_ids"][0].tolist()
                        runs_col = C1.image_token_runs(ids_col, img_tok)
                        colq_ctx_end = runs_col[-1][1] if runs_col else len(ids_col)
                        colq_vis_tokens = sum(e - s for s, e in runs_col)
                        rec["colq_ctx_end"] = int(colq_ctx_end)
                        rec["colq_realized_vis_tokens"] = int(colq_vis_tokens)
                        rec["colq_realized_frac"] = round(
                            rec["colq_realized_vis_tokens"] / max(1, rec["colq_ctx_end"]),
                            4,
                        )
                        in_len = inp_col["input_ids"].shape[1]
                        with torch.no_grad():
                            out = model.generate(
                                **inp_col,
                                max_new_tokens=max_new,
                                do_sample=False,
                                pad_token_id=proc.tokenizer.pad_token_id,
                            )
                        txt = proc.decode(out[0, in_len:], skip_special_tokens=True)
                        rec["colqwen_q25"] = mmlb_scoring.score_item("docqa", txt, item)
                    except torch.cuda.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        rec["skip_colq"] = "read-oom"

                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                print(
                    f"  [D] {dn[:18]:18s} q{qi:02d} paq={rec.get('paqkv_q25')} "
                    f"colq={rec.get('colqwen_q25')} full={rec.get('full_q25')}",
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
    resolved_revision = _resolved_revision(reader_id)

    assert meta.get("run_manifest_sha"), "frozen meta missing run_manifest_sha"
    frozen_manifest = meta["run_manifest_sha"]
    frozen_max_new = int(meta.get("GEN_MAX_NEW", GEN_MAX_NEW))

    pin_docs = _pin_docs()
    pin_nq = sum(len(d["queries"]) for d in pin_docs)
    pin_lookup = _pin_lookup(pin_docs)

    raw_rows = []
    if os.path.exists(RESULTS_OUT):
        for line in open(RESULTS_OUT):
            try:
                raw_rows.append(json.loads(line))
            except Exception:
                continue
    rows, row_stats = _filter_reader_rows_for_verdict(
        raw_rows,
        reader_id=reader_id,
        run_manifest_sha=frozen_manifest,
        frozen_max_new=frozen_max_new,
        pin_lookup=pin_lookup,
    )
    for r in rows:
        r["doc_name"] = r["doc"]

    comp = [r for r in rows if r.get("paqkv_q25") is not None and r.get("colqwen_q25") is not None]
    primary = _cl(rows, "paqkv_q25", "colqwen_q25")

    imputed_rows, n_missing = _build_imputed_primary_rows(comp, pin_docs, "paqkv_q25", "colqwen_q25")
    imputed_primary = P.cluster_lb95(imputed_rows, "paqkv_q25", "colqwen_q25") if imputed_rows else None

    primary_lb = None if primary is None else primary["lb95"]
    imputed_lb = None if imputed_primary is None else imputed_primary["lb95"]
    n_docs = len({r["doc"] for r in comp})

    id_obj = json.load(open(IDENTITY_OUT)) if os.path.exists(IDENTITY_OUT) else None
    id_ok = False
    id_detail = {"ok": False, "reason": "identity artifact missing"}
    if id_obj is not None:
        id_ok, detail = _identity_gate_ok(
            id_obj,
            reader_id,
            code_hash,
            model_revision=resolved_revision,
        )
        id_detail = detail

    label = _verdict_label(
        identity_ok=id_ok,
        n_paired=len(comp),
        n_docs=n_docs,
        primary_lb95=primary_lb,
        pin_nq=pin_nq,
        n_missing=n_missing,
        imputed_lb95=imputed_lb,
    )
    fragile = bool((primary_lb is not None and primary_lb > 0) and (imputed_lb is None or imputed_lb <= 0))

    vs_full = _cl(rows, "paqkv_q25", "full_q25")
    vs_rand = _cl(rows, "paqkv_q25", "random_q25")
    cross_sel = _cl(rows, "paqkv_q25", "paqkv_8b")
    means = {}
    for k in (
        "paqkv_q25",
        "colqwen_q25",
        "full_q25",
        "random_q25",
        "paqkv_8b",
        "realized_frac",
        "method_realized_frac",
        "colq_realized_frac",
    ):
        vals = [r[k] for r in rows if r.get(k) is not None]
        means[k] = round(sum(vals) / len(vals), 4) if vals else None
    n_skipped = sum(
        1 for r in rows
        if r.get("skip") or r.get("skip_method") or r.get("skip_colq") or r.get("skip_full")
    )
    row_validation = dict(row_stats)
    row_validation.update({
        "run_manifest_sha": frozen_manifest,
        "frozen_max_new": frozen_max_new,
        "n_skipped_rows": n_skipped,
        "paired_coverage_ratio": round(len(comp) / max(1, pin_nq), 4),
        "coverage_ok": bool(len(comp) >= (COVERAGE_FLOOR_FRAC * pin_nq)),
    })

    out = {
        "verdict": label,
        "fragile_to_missingness": fragile,
        "reader": reader_id,
        "cell": CELL,
        "budget": R,
        "mapping_mode": "qwen25-mrope-native",
        "n_rows": len(rows),
        "n_paired": len(comp),
        "n_docs": n_docs,
        "n_pin_q": pin_nq,
        "n_missing": n_missing,
        "power_floors": {"Q_FLOOR": Q_FLOOR, "D_FLOOR": D_FLOOR},
        "coverage_floor_frac": COVERAGE_FLOOR_FRAC,
        "row_validation": row_validation,
        "identity_gate": id_detail,
        "PRIMARY_complete_case_LB95_paqkv_q25_minus_colqwen_q25": primary,
        "PRIMARY_imputed_LB95_paqkv_q25_minus_colqwen_q25": imputed_primary,
        "means": means,
        "SECONDARY": {
            "vs_full_q25": vs_full,
            "noninf_margin_descriptive": NONINF_MARGIN,
            "vs_random_q25": vs_rand,
            "cross_reader_paqkv_q25_minus_paqkv_8b": cross_sel,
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
    print(f"QWEN2.5-VL READER VERDICT ({reader_id}, cell={CELL}, b={R})")
    print("=" * 100)
    print(
        f"  paired={len(comp)}/{pin_nq} docs={n_docs} missing={n_missing} "
        f"dropped={row_stats['n_dropped_manifest_mismatch'] + row_stats['n_dropped_max_new_mismatch']} "
        f"off_pin={row_stats['n_off_pin_rows']} identity_ok={id_ok}"
    )
    print(f"  primary LB95(paqkv_q25-colqwen_q25) = {primary}")
    print(f"  imputed LB95(paqkv_q25-colqwen_q25) = {imputed_primary}")
    print(f"  verdict={label} fragile_to_missingness={fragile}")
    print(f"[written] {VERDICT_OUT}")
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU selftest
# ════════════════════════════════════════════════════════════════════════════════════════════════

def selftest():
    mmlb_scoring.selftest()

    # verdict labels: incompatible / incomplete / no-transfer / transfers
    assert _verdict_label(False, 400, 80, 0.5, 400, 0, None) == "INCOMPATIBLE"
    assert _verdict_label(True, 299, 80, 0.5, 400, 0, None) == "INCOMPLETE"
    assert _verdict_label(True, 360, 80, 0.5, 450, 0, None) == "INCOMPLETE"
    assert _verdict_label(True, 400, 80, 0.0, 400, 0, None) == "READER2_NO_TRANSFER"
    assert _verdict_label(True, 400, 80, 0.001, 400, 3, -0.01) == "READER2_NO_TRANSFER"
    assert _verdict_label(True, 400, 80, 0.001, 400, 3, 0.002) == "READER2_TRANSFERS"

    # adversarial-imputation materialization
    comp = [{"cell": CELL, "doc_name": "d1", "qi": 0, "paqkv_q25": 1.0, "colqwen_q25": 0.0}]
    pin_docs = [
        {"doc_name": "d1", "queries": [{}, {}]},
        {"doc_name": "d2", "queries": [{}]},
    ]
    imp, miss = _build_imputed_primary_rows(comp, pin_docs, "paqkv_q25", "colqwen_q25")
    assert miss == 2
    assert len(imp) == 3
    add = [r for r in imp if r["doc_name"] != "d1" or (r["doc_name"] == "d1" and r["paqkv_q25"] == 0.0)]
    assert all(r["paqkv_q25"] == 0.0 and r["colqwen_q25"] == 1.0 for r in add)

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

    # row validation: drop mismatched manifest/max_new and off-pin rows; dedup by (doc,qi)
    pin_docs_rows = [
        {"cell": CELL, "doc_name": "d1", "queries": [{"id": "q1"}, {"id": "q2"}]},
        {"cell": CELL, "doc_name": "d2", "queries": [{"id": "q3"}]},
    ]
    pin_lookup = _pin_lookup(pin_docs_rows)
    fake_rows = [
        {"reader": MID, "run_manifest_sha": "m1", "max_new": GEN_MAX_NEW, "cell": CELL, "doc": "d1", "qi": 0, "qid": "q1", "paqkv_q25": 0.1},
        {"reader": MID, "run_manifest_sha": "m0", "max_new": GEN_MAX_NEW, "cell": CELL, "doc": "d1", "qi": 1, "qid": "q2"},
        {"reader": MID, "run_manifest_sha": "m1", "max_new": GEN_MAX_NEW + 1, "cell": CELL, "doc": "d2", "qi": 0, "qid": "q3"},
        {"reader": MID, "run_manifest_sha": "m1", "max_new": GEN_MAX_NEW, "cell": CELL, "doc": "d2", "qi": 0, "qid": "wrong"},
        {"reader": MID, "run_manifest_sha": "m1", "max_new": GEN_MAX_NEW, "cell": CELL, "doc": "d1", "qi": 0, "qid": "q1", "paqkv_q25": 0.9},
    ]
    kept_rows, kept_stats = _filter_reader_rows_for_verdict(
        fake_rows,
        reader_id=MID,
        run_manifest_sha="m1",
        frozen_max_new=GEN_MAX_NEW,
        pin_lookup=pin_lookup,
    )
    assert len(kept_rows) == 1
    assert kept_rows[0]["doc"] == "d1" and kept_rows[0]["qi"] == 0 and kept_rows[0]["paqkv_q25"] == 0.9
    assert kept_stats["n_dropped_manifest_mismatch"] == 1
    assert kept_stats["n_dropped_max_new_mismatch"] == 1
    assert kept_stats["n_off_pin_rows"] == 1

    # identity-gate checker: requires bound revision, >=2 distinct docs, and restrictive-mask sensitivity
    id_obj = {
        "reader": MID,
        "code_hash": "x",
        "model_revision": "rev1",
        "rows": [
            {"doc": "d1", "n_pages": 31, "mask_faithful": True, "restrict_changes_output": True},
            {"doc": "d2", "n_pages": 10, "mask_faithful": True, "restrict_changes_output": True},
        ],
    }
    ok, detail = _identity_gate_ok(id_obj, MID, "x", model_revision="rev1")
    assert ok and detail["ok"]
    id_one_doc = {
        "reader": MID,
        "code_hash": "x",
        "model_revision": "rev1",
        "rows": [
            {"doc": "d1", "n_pages": 31, "mask_faithful": True, "restrict_changes_output": True},
            {"doc": "d1", "n_pages": 31, "mask_faithful": True, "restrict_changes_output": True},
        ],
    }
    ok_one_doc, _ = _identity_gate_ok(id_one_doc, MID, "x", model_revision="rev1")
    assert not ok_one_doc
    # >=1 restrict-change is sufficient (mixed True/False PASSES: text-answerable queries don't change)
    id_mixed_restrict = {
        "reader": MID,
        "code_hash": "x",
        "model_revision": "rev1",
        "rows": [
            {"doc": "d1", "n_pages": 31, "mask_faithful": True, "restrict_changes_output": False},
            {"doc": "d2", "n_pages": 10, "mask_faithful": True, "restrict_changes_output": True},
        ],
    }
    ok_mixed, _ = _identity_gate_ok(id_mixed_restrict, MID, "x", model_revision="rev1")
    assert ok_mixed
    # ALL restrict-False FAILS (an ignored mask changes nothing on any doc)
    id_no_restrict = {
        "reader": MID,
        "code_hash": "x",
        "model_revision": "rev1",
        "rows": [
            {"doc": "d1", "n_pages": 31, "mask_faithful": True, "restrict_changes_output": False},
            {"doc": "d2", "n_pages": 10, "mask_faithful": True, "restrict_changes_output": False},
        ],
    }
    ok_no_restrict, _ = _identity_gate_ok(id_no_restrict, MID, "x", model_revision="rev1")
    assert not ok_no_restrict

    print("paq_qwen25vl_reader selftest: OK (imputation, verdict labels, row validation, identity gate)")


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
            max_new=args.max_new,
        )
        return
    if args.verdict:
        verdict(args.reader)
        return
    ap.error("pass --selftest | --freeze | --identity-check | --decode | --verdict")


if __name__ == "__main__":
    main()

