#!/usr/bin/env python
"""Automated InternVL PAQ-KV tuning harness (DEV-only, frozen pre-reg v2).

FROZEN pre-registration contract:
  research/design_notes/paq_internvl_tune_prereg_2026-07-24.md

Scope:
  - DEV pin only: research/paq_confirm_pin.json (cell=mmlongdoc; 80 docs / 444 queries)
  - Sealed pin is never opened
  - Reuses audited InternVL reader machinery from scripts/paq_internvl_reader.py
  - Stage commands:
      --selftest
      --freeze
      --cache-previews --split {all|tune|heldout}
      --frontier
      --tune
      --heldout
      --run-all
"""
from __future__ import annotations

import argparse
import builtins
import collections
import glob
import hashlib
import json
import math
import os
import platform
import random
import socket
import stat
import sys
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmlb_scoring
import paq as P
import paqc_spike as C
import paq_internvl_reader as R
import qselect_kv as Q


# =========================
# Constants (frozen policy)
# =========================

CELL = "mmlongdoc"
DEV_PIN_PATH = "research/paq_confirm_pin.json"
SEALED_PIN_PATH = "research/paqb_fresh_pin.json"
PRE_REG_PATH = "research/design_notes/paq_internvl_tune_prereg_2026-07-24.md"

R_GRID = [0.05, 0.10, 0.20, 0.30]
SCORERS = ("v0_mean_all", "lastq_mean", "max_heads", "entropy_wt")
AGGREGATIONS = ("mean", "max")
BOUNDARY_KEEP = ("off", "first_last")
DEFAULT_SCORER = "v0_mean_all"
DEFAULT_AGG = "mean"
DEFAULT_KEEP = "off"

DELTA_NONINFERIOR = 0.03
MISSING_COVERAGE_MAX = 0.05
BOOT_N = 10000
SEED = 0

SCRIPT_PATH = os.path.abspath(__file__)
SCRIPTS_DIR = os.path.dirname(SCRIPT_PATH)
BASE_DIR = os.path.abspath(os.path.join(SCRIPTS_DIR, ".."))
RESEARCH_DIR = os.path.join(BASE_DIR, "research")

FREEZE_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_frozen_manifest.json")
CHECKPOINT_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_checkpoints.json")

PREVIEW_INDEX_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_preview_index.jsonl")
PREVIEW_NPZ_DIR = os.path.join(RESEARCH_DIR, "paq_internvl_tune_preview_npz")

FRONTIER_ROWS_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_frontier_rows.jsonl")
FRONTIER_TABLE_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_frontier.json")

TUNE_ROWS_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_tune_rows.jsonl")
TUNE_SELECTION_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_selection.json")
CSTAR_LOCK_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_cstar_lock.json")

HELDOUT_ROWS_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_heldout_rows.jsonl")
VERDICT_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune_verdict.json")
DONE_PATH = os.path.join(RESEARCH_DIR, "paq_internvl_tune.DONE")

RETR_SCORES_PATH = os.path.join(RESEARCH_DIR, "paq_retrieval_scores.json")


# ==============
# Small utilities
# ==============

def _ensure_parent(path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _stable_json(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256_obj(obj: object) -> str:
    return _sha256_bytes(_stable_json(obj).encode("utf-8"))


def _sha256_path(path: str) -> str:
    with open(path, "rb") as f:
        return _sha256_bytes(f.read())


def _write_json(path: str, obj: object, indent: int = 2) -> None:
    _ensure_parent(path)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=indent)


def _chmod_444(path: str) -> None:
    os.chmod(path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)


def _is_oom_error(exc: BaseException) -> bool:
    return "out of memory" in str(exc).lower()


def _safe_doc_key(doc: str) -> str:
    out = []
    for ch in doc:
        out.append(ch if ch.isalnum() or ch in ("-", "_", ".") else "_")
    return "".join(out)


def _read_jsonl_dedup(path: str, key_fields: Sequence[str]) -> Dict[Tuple, Dict]:
    out: Dict[Tuple, Dict] = {}
    if not os.path.exists(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            key = tuple(row.get(k) for k in key_fields)
            out[key] = row
    return out


def _append_jsonl(path: str, row: Dict) -> None:
    _ensure_parent(path)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _dir_hash(path: str, glob_pat: str = "**/*") -> str:
    h = hashlib.sha256()
    files = sorted(glob.glob(os.path.join(path, glob_pat), recursive=True))
    for p in files:
        if not os.path.isfile(p):
            continue
        rel = os.path.relpath(p, path)
        h.update(rel.encode("utf-8"))
        with open(p, "rb") as f:
            h.update(hashlib.sha256(f.read()).digest())
    return h.hexdigest()


def _record_checkpoint(stage: str, status: str, detail: Optional[Dict] = None) -> None:
    ck = {}
    if os.path.exists(CHECKPOINT_PATH):
        try:
            ck = json.load(open(CHECKPOINT_PATH, "r", encoding="utf-8"))
        except Exception:
            ck = {}
    ck.setdefault("stages", {})
    ck["stages"][stage] = {
        "status": status,
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "detail": detail or {},
    }
    _write_json(CHECKPOINT_PATH, ck, indent=2)


def _model_code_hashes() -> Dict[str, str]:
    return {
        "paq_internvl_tune.py": _sha256_path(SCRIPT_PATH),
        "paq_internvl_reader.py": _sha256_path(os.path.join(SCRIPTS_DIR, "paq_internvl_reader.py")),
        "paqc_spike.py": _sha256_path(os.path.join(SCRIPTS_DIR, "paqc_spike.py")),
        "paq.py": _sha256_path(os.path.join(SCRIPTS_DIR, "paq.py")),
    }


# ==========================
# DEV pin / allowlist / split
# ==========================

def _load_dev_docs(pin_path: str = DEV_PIN_PATH) -> List[Dict]:
    obj = json.load(open(pin_path, "r", encoding="utf-8"))
    docs = [d for d in obj["docs"] if d.get("cell") == CELL]
    if len(docs) != 80:
        raise RuntimeError(f"expected 80 {CELL} docs in DEV pin, got {len(docs)}")
    return docs


def _doc_lookup(docs: Sequence[Dict]) -> Dict[str, Dict]:
    return {d["doc_name"]: d for d in docs}


def _allow_hash(pin_sha: str, cell: str, doc: str, qi: int, qid: str) -> str:
    payload = f"{pin_sha}|{cell}|{doc}|{qi}|{qid}"
    return _sha256_bytes(payload.encode("utf-8"))


def _build_allowlist_manifest(docs: Sequence[Dict], pin_sha: str) -> Dict:
    entries = []
    for d in docs:
        doc = d["doc_name"]
        for qi, q in enumerate(d["queries"]):
            qid = q["id"]
            entries.append({
                "doc": doc,
                "qi": int(qi),
                "qid": qid,
                "h": _allow_hash(pin_sha, CELL, doc, int(qi), qid),
            })
    entries.sort(key=lambda x: (x["doc"], x["qi"]))
    lookup = {f"{e['doc']}|{e['qi']}": {"qid": e["qid"], "h": e["h"]} for e in entries}
    return {
        "pin_sha256": pin_sha,
        "cell": CELL,
        "n_entries": len(entries),
        "entries_hash": _sha256_obj(entries),
        "lookup": lookup,
    }


def _assert_allowlisted(allow: Dict, doc: str, qi: int, qid: str) -> None:
    key = f"{doc}|{int(qi)}"
    row = allow["lookup"].get(key)
    if row is None:
        raise PermissionError(f"(doc,qi)=({doc},{qi}) not in DEV allowlist")
    if row["qid"] != qid:
        raise PermissionError(f"(doc,qi,qid)=({doc},{qi},{qid}) mismatches frozen DEV allowlist qid={row['qid']}")
    h = _allow_hash(allow["pin_sha256"], allow["cell"], doc, int(qi), qid)
    if h != row["h"]:
        raise PermissionError(f"hashed allowlist mismatch for ({doc},{qi})")


def _assign_tertiles(docs: Sequence[Dict]) -> Dict[str, int]:
    ordered = sorted(docs, key=lambda d: (int(d["n_pages"]), d["doc_name"]))
    n = len(ordered)
    out: Dict[str, int] = {}
    for i, d in enumerate(ordered):
        t = (i * 3) // n
        out[d["doc_name"]] = int(t)
    return out


def _stratified_split_docs(docs: Sequence[Dict], seed: int = SEED, tune_n: int = 40) -> Dict:
    if len(docs) != 80:
        raise ValueError("split expects exactly 80 DEV docs")
    tertile = _assign_tertiles(docs)
    bins: Dict[int, List[str]] = {0: [], 1: [], 2: []}
    for d in docs:
        bins[tertile[d["doc_name"]]].append(d["doc_name"])
    for t in bins:
        bins[t].sort()
    rng = random.Random(seed)
    for t in bins:
        rng.shuffle(bins[t])

    n_total = len(docs)
    raw = {t: (len(bins[t]) * tune_n / n_total) for t in bins}
    base = {t: int(math.floor(raw[t])) for t in bins}
    remain = tune_n - sum(base.values())
    order = sorted(bins.keys(), key=lambda t: (-(raw[t] - base[t]), t))
    for t in order[:remain]:
        base[t] += 1

    tune_docs = []
    held_docs = []
    for t in sorted(bins):
        k = base[t]
        tune_docs.extend(bins[t][:k])
        held_docs.extend(bins[t][k:])
    tune_docs = sorted(tune_docs)
    held_docs = sorted(held_docs)
    if len(tune_docs) != 40 or len(held_docs) != 40:
        raise RuntimeError("split cardinality mismatch")

    ct = collections.Counter(tertile[d] for d in tune_docs)
    ch = collections.Counter(tertile[d] for d in held_docs)
    return {
        "seed": seed,
        "tune_docs": tune_docs,
        "heldout_docs": held_docs,
        "tertile_by_doc": tertile,
        "counts": {
            "tune": {str(k): int(ct.get(k, 0)) for k in range(3)},
            "heldout": {str(k): int(ch.get(k, 0)) for k in range(3)},
        },
    }


def _config_obj(scorer: str, agg: str, keep: str, r: float) -> Dict:
    return {"scorer": scorer, "agg": agg, "keep": keep, "R": round(float(r), 4)}


def _config_hash(cfg: Dict) -> str:
    return _sha256_obj(cfg)


def _default_cfg_at_r(r: float) -> Dict:
    return _config_obj(DEFAULT_SCORER, DEFAULT_AGG, DEFAULT_KEEP, r)


def _freeze_manifest() -> Dict:
    if os.path.exists(FREEZE_PATH):
        return json.load(open(FREEZE_PATH, "r", encoding="utf-8"))

    docs = _load_dev_docs(DEV_PIN_PATH)
    pin_sha = _sha256_path(DEV_PIN_PATH)
    split = _stratified_split_docs(docs, seed=SEED, tune_n=40)
    allow = _build_allowlist_manifest(docs, pin_sha)
    pre_reg_sha = _sha256_path(PRE_REG_PATH)

    grid = {
        "R": R_GRID,
        "scorers": list(SCORERS),
        "aggregations": list(AGGREGATIONS),
        "boundary_keep": list(BOUNDARY_KEEP),
        "default": _default_cfg_at_r(R_GRID[0]) | {"R": "per-grid-R"},
        "neighbor_rule": "R* plus one adjacent R if exists",
        "selection_tie_rule": "higher paired delta, then keep=off, then lower R",
    }

    manifest = {
        "name": "paq_internvl_tune_frozen_manifest",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cell": CELL,
        "dev_pin_path": DEV_PIN_PATH,
        "dev_pin_sha256": pin_sha,
        "pre_registration_path": PRE_REG_PATH,
        "pre_registration_sha256": pre_reg_sha,
        "seed": SEED,
        "split": split,
        "allowlist": allow,
        "grid": grid,
        "missing_data_policy": {
            "retry_once": True,
            "conservative_impute": "method=0, comparator=actual_or_1_if_missing",
            "low_coverage_threshold": MISSING_COVERAGE_MAX,
        },
        "frozen_metric": {
            "type": "doc_cluster_bootstrap",
            "impl": "paq.cluster_lb95",
            "n_boot": BOOT_N,
            "seed": SEED,
            "lb95": "2.5th percentile",
        },
        "noninferiority_margin_delta": DELTA_NONINFERIOR,
        "code_hashes_at_freeze": _model_code_hashes(),
    }
    manifest["manifest_sha256"] = _sha256_obj(manifest)
    _write_json(FREEZE_PATH, manifest, indent=2)
    _chmod_444(FREEZE_PATH)
    return manifest


def _load_frozen_manifest() -> Dict:
    if not os.path.exists(FREEZE_PATH):
        raise RuntimeError(f"missing frozen manifest: {FREEZE_PATH} (run --freeze first)")
    return json.load(open(FREEZE_PATH, "r", encoding="utf-8"))


def _split_query_keys(manifest: Dict, docs_by_name: Dict[str, Dict], split: str) -> List[Tuple[str, int, str]]:
    if split not in ("all", "tune", "heldout"):
        raise ValueError(split)
    if split == "all":
        doc_names = sorted(docs_by_name.keys())
    elif split == "tune":
        doc_names = sorted(manifest["split"]["tune_docs"])
    else:
        doc_names = sorted(manifest["split"]["heldout_docs"])
    out: List[Tuple[str, int, str]] = []
    for dn in doc_names:
        d = docs_by_name[dn]
        for qi, q in enumerate(d["queries"]):
            out.append((dn, int(qi), q["id"]))
    return out


def _load_retrieval_page_scores() -> Dict[Tuple[str, int], List[float]]:
    obj = json.load(open(RETR_SCORES_PATH, "r", encoding="utf-8"))
    out: Dict[Tuple[str, int], List[float]] = {}
    perq = obj.get("perq", {})
    pref = f"{CELL}|"
    for k, v in perq.items():
        if not k.startswith(pref):
            continue
        _, doc, qi_s = k.split("|")
        out[(doc, int(qi_s))] = v.get("retrieval_fresh")
    return out


def _item_for_query(doc: Dict, q: Dict) -> Dict:
    return {
        "task": "docqa",
        "orig_id": doc["doc_name"],
        "doc_name": doc["doc_name"],
        "question": q["question"],
        "answer": q["answer"],
        "answer_format": q.get("answer_format"),
        "gold": {"gold_page_indices": q["gold_page_indices"]},
        "context_spec": {"page_images": doc["page_images"], "n_pages": doc["n_pages"]},
    }


def _assert_identity_gate(reader_id: str) -> Dict:
    if not os.path.exists(R.IDENTITY_OUT):
        raise RuntimeError(f"identity artifact missing: {R.IDENTITY_OUT}")
    ident = json.load(open(R.IDENTITY_OUT, "r", encoding="utf-8"))
    if ident.get("verdict") != "PASS":
        raise RuntimeError("identity verdict != PASS")
    model_revision = R._resolved_revision(reader_id)
    reader_code_hash = R._self_code_hash()
    ok, detail = R._identity_gate_ok(ident, reader_id, reader_code_hash, model_revision=model_revision)
    if not ok:
        raise RuntimeError(f"identity gate failed: {detail}")
    return {"identity": ident, "detail": detail, "model_revision": model_revision, "reader_code_hash": reader_code_hash}


# ===========================================
# Scorers + block aggregation/boundary helpers
# ===========================================

def _block_scores_max(tok_scores: Sequence[float], blocks: Sequence[Dict]) -> List[float]:
    out = []
    for b in blocks:
        seg = [tok_scores[j] for j in b["positions"]]
        out.append(max(seg) if seg else float("-inf"))
    return out


def _aggregate_block_scores(tok_scores: Sequence[float], blocks: Sequence[Dict], agg: str) -> List[float]:
    if agg == "mean":
        return C.block_scores_from_tokens(list(tok_scores), list(blocks))
    if agg == "max":
        return _block_scores_max(tok_scores, blocks)
    raise KeyError(agg)


def _first_last_select_same_budget(
    bscores: Sequence[float],
    blocks: Sequence[Dict],
    target_vis_tokens: int,
) -> List[int]:
    if not blocks:
        return []
    first_page = min(b["page"] for b in blocks)
    last_page = max(b["page"] for b in blocks)
    is_fl = [blocks[i]["page"] in (first_page, last_page) for i in range(len(blocks))]
    # STRICTLY NON-ADDITIVE (pre-reg §3): boundary blocks are PRIORITIZED within the SAME budget, not added on
    # top. Priority order = first/last-page blocks first (by score), then the rest (by score); greedily add until
    # cumulative visual tokens >= target, then STOP (same >=target overshoot rule as C.select_blocks). If the
    # boundary blocks alone would exceed the budget, only the highest-scored of them are taken (they REPLACE
    # lower-ranked blocks rather than granting extra capacity — critical on short docs at low R).
    order = sorted(range(len(blocks)), key=lambda i: (is_fl[i], bscores[i], -i), reverse=True)
    selected: List[int] = []
    vis = 0
    for i in order:
        if vis >= target_vis_tokens:
            break
        selected.append(i)
        vis += int(blocks[i]["ntok"])
    return sorted(selected)


def _select_blocks_for_config(
    tok_scores: Sequence[float],
    blocks: Sequence[Dict],
    r: float,
    agg: str,
    keep: str,
) -> Tuple[List[int], int, int]:
    bs = _aggregate_block_scores(tok_scores, blocks, agg)
    sel_off = C.select_blocks(bs, blocks, r)
    vis_off = int(sum(blocks[i]["ntok"] for i in sel_off))
    if keep == "off":
        return list(sel_off), vis_off, vis_off
    if keep == "first_last":
        sel = _first_last_select_same_budget(bs, blocks, target_vis_tokens=vis_off)
        vis = int(sum(blocks[i]["ntok"] for i in sel))
        return sel, vis, vis_off
    raise KeyError(keep)


def _entropy_weights_from_entropies(entropies: Sequence[float]) -> List[float]:
    raw = []
    finite = []
    for h in entropies:
        if h <= 0:
            w = float("inf")
        else:
            w = 1.0 / (h + 1e-6)
        raw.append(w)
        if math.isfinite(w):
            finite.append(w)
    cap = max(finite) if finite else 1.0
    capped = [cap if not math.isfinite(w) else w for w in raw]
    s = sum(capped)
    if s <= 0:
        return [1.0 / len(capped)] * len(capped)
    return [w / s for w in capped]


def _compute_scorers_from_layer_attn_numpy(
    layers: Sequence["np.ndarray"],  # type: ignore[name-defined]
    visual_cols_mask: Sequence[bool],
) -> Tuple[Dict[str, List[float]], Dict]:
    import numpy as np

    vis = np.array(visual_cols_mask, dtype=bool)
    if vis.ndim != 1:
        raise ValueError("visual mask must be 1D")
    if not layers:
        raise ValueError("empty layers")
    cdim = layers[0].shape[-1]
    if len(vis) != cdim:
        raise ValueError("visual mask length mismatch")

    v0_layers = []
    lastq_layers = []
    maxh_layers = []
    ent_base_layers = []
    entropies = []

    for a in layers:
        # a shape: (H, Sq, C)
        mean_heads = a.mean(axis=0)  # (Sq, C)
        v0_l = mean_heads.mean(axis=0)
        mh_l = a.max(axis=0).mean(axis=0)  # max over heads, mean over q rows
        vis_rows = mean_heads[:, vis]
        den = vis_rows.sum(axis=1, keepdims=True)
        den = np.maximum(den, 1e-12)
        p = vis_rows / den
        ent = float((-(p * np.log(np.clip(p, 1e-12, None))).sum(axis=1)).mean())

        v0_layers.append(v0_l)
        lastq_layers.append(v0_l)
        maxh_layers.append(mh_l)
        ent_base_layers.append(v0_l)
        entropies.append(ent)

    w = _entropy_weights_from_entropies(entropies)
    v0 = np.mean(np.stack(v0_layers, axis=0), axis=0)
    _n_lastq = max(1, len(lastq_layers) // 4)  # lastq_mean = mean over the LAST-QUARTER decoder layers (pre-reg §3)
    lq = np.mean(np.stack(lastq_layers[-_n_lastq:], axis=0), axis=0)
    mh = np.mean(np.stack(maxh_layers, axis=0), axis=0)
    ew = np.zeros_like(v0)
    for wi, vi in zip(w, ent_base_layers):
        ew = ew + wi * vi

    return (
        {
            "v0_mean_all": v0.tolist(),
            "lastq_mean": lq.tolist(),
            "max_heads": mh.tolist(),
            "entropy_wt": ew.tolist(),
        },
        {"layer_entropies": list(entropies), "entropy_weights": list(w)},
    )


def _capture_scorers_one_forward(
    model,
    proc,
    past,
    ctx_end: int,
    question: str,
    visual_cols_mask: Sequence[bool],
) -> Tuple[Dict[str, List[float]], Dict]:
    import numpy as np
    import torch

    mods = P._find_decoder_attn(model)
    if not mods:
        raise RuntimeError("no decoder attention modules found")
    vis_mask_t = torch.tensor(list(visual_cols_mask), dtype=torch.bool, device=model.device)
    if vis_mask_t.numel() != ctx_end:
        raise RuntimeError("visual mask size mismatch")

    cap = {"on": False}
    v0_layers = []
    lastq_layers = []
    maxh_layers = []
    ent_base_layers = []
    entropies = []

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
            ah = a[0].float()[:, :, :ctx_end]  # (H, Sq, C)
            mean_heads = ah.mean(dim=0)  # (Sq, C)
            v0_l = mean_heads.mean(dim=0).cpu().numpy()
            mh_l = ah.max(dim=0).values.mean(dim=0).cpu().numpy()

            vis_rows = mean_heads[:, vis_mask_t]
            den = vis_rows.sum(dim=1, keepdim=True).clamp_min(1e-12)
            p = vis_rows / den
            ent = float((-(p * p.clamp_min(1e-12).log()).sum(dim=1)).mean().item())

            v0_layers.append(v0_l)
            lastq_layers.append(v0_l)
            maxh_layers.append(mh_l)
            ent_base_layers.append(v0_l)
            entropies.append(ent)

        return hook

    model.set_attn_implementation("eager")
    handles = [m.register_forward_hook(mk()) for _, m in mods]
    try:
        q_ids = proc.tokenizer.encode("\n\nQuestion: " + question, add_special_tokens=False)
        qpos = torch.arange(ctx_end, ctx_end + len(q_ids), device=model.device).view(1, len(q_ids))
        cap["on"] = True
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

    if not v0_layers:
        raise RuntimeError("preview-capture-empty")

    w = _entropy_weights_from_entropies(entropies)
    v0 = np.mean(np.stack(v0_layers, axis=0), axis=0)
    _n_lastq = max(1, len(lastq_layers) // 4)  # lastq_mean = mean over the LAST-QUARTER decoder layers (pre-reg §3)
    lq = np.mean(np.stack(lastq_layers[-_n_lastq:], axis=0), axis=0)
    mh = np.mean(np.stack(maxh_layers, axis=0), axis=0)
    ew = np.zeros_like(v0)
    for wi, vi in zip(w, ent_base_layers):
        ew = ew + wi * vi

    return (
        {
            "v0_mean_all": v0.tolist(),
            "lastq_mean": lq.tolist(),
            "max_heads": mh.tolist(),
            "entropy_wt": ew.tolist(),
        },
        {"layer_entropies": list(entropies), "entropy_weights": list(w), "n_layers": len(v0_layers)},
    )


def _retry_once(fn, on_oom=None):
    attempts = 0
    while attempts < 2:
        attempts += 1
        try:
            return {"ok": True, "value": fn(), "attempts": attempts, "oom": False}
        except Exception as e:
            if _is_oom_error(e):
                if on_oom is not None:
                    on_oom()
                if attempts < 2:
                    continue
                return {"ok": False, "value": None, "attempts": attempts, "oom": True, "error": str(e)}
            raise
    return {"ok": False, "value": None, "attempts": attempts, "oom": True}


# ======================
# Preview cache (Stage 1)
# ======================

def _preview_entry_key(doc: str, qi: int) -> Tuple[str, int]:
    return (doc, int(qi))


def _load_preview_index() -> Dict[Tuple[str, int], Dict]:
    rows = _read_jsonl_dedup(PREVIEW_INDEX_PATH, key_fields=("doc", "qi"))
    out: Dict[Tuple[str, int], Dict] = {}
    for (_k, row) in rows.items():
        out[(row["doc"], int(row["qi"]))] = row
    return out


def _write_preview_entry(row: Dict) -> None:
    _append_jsonl(PREVIEW_INDEX_PATH, row)


def _npz_for_query(doc: str, qi: int, qid: str) -> str:
    h = _sha256_bytes(f"{doc}|{qi}|{qid}".encode("utf-8"))[:16]
    fn = f"{_safe_doc_key(doc)}__q{qi:03d}__{h}.npz"
    return os.path.join(PREVIEW_NPZ_DIR, fn)


def stage_cache_previews(split: str, reader_id: str = R.READER_DEFAULT, max_new: int = C.GEN_MAX_NEW) -> Dict:
    import numpy as np
    import torch

    man = _load_frozen_manifest()
    docs = _load_dev_docs(DEV_PIN_PATH)
    docs_by_name = _doc_lookup(docs)
    allow = man["allowlist"]
    query_keys = _split_query_keys(man, docs_by_name, split)
    _assert_identity_gate(reader_id)
    ret_scores = _load_retrieval_page_scores()

    os.makedirs(PREVIEW_NPZ_DIR, exist_ok=True)
    have = _load_preview_index()
    needed = set(query_keys)

    # Resume-safe: keep only rows with existing npz payload.
    done = set()
    for k, row in have.items():
        npz_path = row.get("npz_path")
        if npz_path and os.path.exists(npz_path):
            done.add(k)
    todo = [k for k in sorted(needed) if k[:2] not in done]

    if not todo:
        out = {"stage": "cache-previews", "split": split, "n_total": len(query_keys), "n_done": len(done), "n_new": 0}
        _record_checkpoint("cache-previews", "ok", out)
        return out

    by_doc = collections.defaultdict(list)
    for dn, qi, qid in todo:
        by_doc[dn].append((qi, qid))

    model, proc = R._load_reader_model(reader_id)
    eos_set = C.eos_ids(model)
    made = 0
    skipped = 0
    for dn in sorted(by_doc):
        doc = docs_by_name[dn]
        all_pages = list(range(doc["n_pages"]))
        # Prefix/prefill from first query with adaptive budget; query-specific inputs reuse tiles_override.
        q0 = doc["queries"][0]
        item0 = _item_for_query(doc, q0)
        try:
            inp0, meta0 = R.build_inputs_with_budget(proc, model, item0, all_pages, target_ctx=R.TARGET_CTX)
        except Exception as e:
            if _is_oom_error(e):
                torch.cuda.empty_cache()
                for qi, qid in by_doc[dn]:
                    _write_preview_entry({
                        "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "build-oom", "npz_path": None,
                    })
                    skipped += 1
                continue
            raise
        if meta0["T"] > R.MODEL_CTX_LIMIT:
            for qi, qid in by_doc[dn]:
                _write_preview_entry({
                    "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "ctx-overflow", "npz_path": None,
                })
                skipped += 1
            continue

        ids0 = inp0["input_ids"][0].tolist()
        img_tok = int(getattr(model.config, "image_token_id", R.IMG_TOKEN_ID))
        runs0 = R.image_token_runs(ids0, img_tok)
        ctx_end = int(meta0["ctx_end"])
        tiles_doc = int(meta0["tiles_per_page"])
        blocks = C.stripe_blocks(runs0, C.BLOCK)
        vis_mask = [not k for k in C.always_keep_ctx(ctx_end, runs0)]

        try:
            past = R.prefill_context_chunked_internvl(model, inp0, runs0, ctx_end, chunk_target=R.CHUNK_TARGET)
        except Exception as e:
            if _is_oom_error(e):
                torch.cuda.empty_cache()
                for qi, qid in by_doc[dn]:
                    _write_preview_entry({
                        "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "prefill-oom", "npz_path": None,
                    })
                    skipped += 1
                continue
            raise

        for qi, qid in sorted(by_doc[dn]):
            q = doc["queries"][qi]
            _assert_allowlisted(allow, dn, qi, qid)
            item = _item_for_query(doc, q)
            try:
                inp_q, meta_q = R.build_full_inputs_internvl(
                    proc,
                    model,
                    item,
                    all_pages,
                    target_ctx=R.TARGET_CTX,
                    tiles_override=tiles_doc,
                )
            except Exception as e:
                if _is_oom_error(e):
                    torch.cuda.empty_cache()
                    _write_preview_entry({
                        "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "query-build-oom", "npz_path": None,
                    })
                    skipped += 1
                    continue
                raise
            if meta_q["T"] > R.MODEL_CTX_LIMIT:
                _write_preview_entry({
                    "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "ctx-overflow", "npz_path": None,
                })
                skipped += 1
                continue
            ids_q = inp_q["input_ids"][0].tolist()
            runs_q = R.image_token_runs(ids_q, img_tok)
            ce = runs_q[-1][1] if runs_q else len(ids_q)
            if ce != ctx_end or ids_q[:ctx_end] != ids0[:ctx_end]:
                _write_preview_entry({
                    "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "prefix-not-stable", "npz_path": None,
                })
                skipped += 1
                continue

            def _clear():
                torch.cuda.empty_cache()

            pv = _retry_once(
                lambda: _capture_scorers_one_forward(model, proc, past, ctx_end, q["question"], vis_mask),
                on_oom=_clear,
            )
            if not pv["ok"]:
                _write_preview_entry({
                    "doc": dn, "qi": qi, "qid": qid, "split_hint": split, "skip": "preview-oom", "npz_path": None,
                })
                skipped += 1
                continue
            scores, scorer_aux = pv["value"]

            full_dec = _retry_once(
                lambda: R.restricted_decode_internvl(
                    model, proc, inp_q, past, ctx_end, [True] * ctx_end, eos_set, max_new=max_new
                ),
                on_oom=_clear,
            )
            full_iv = None
            full_retry_oom = False
            if full_dec["ok"]:
                full_iv = mmlb_scoring.score_item("docqa", full_dec["value"]["text"], item)
            else:
                full_retry_oom = True

            cqs = ret_scores.get((dn, qi))
            if cqs is None or len(cqs) != doc["n_pages"]:
                comp_scores = None
                comp_ranked = None
            else:
                comp_scores = [float(x) for x in cqs]
                comp_ranked = list(
                    sorted(range(len(comp_scores)), key=lambda i: (comp_scores[i], -i), reverse=True)
                )

            npz_path = _npz_for_query(dn, qi, qid)
            np.savez_compressed(
                npz_path,
                v0_mean_all=np.array(scores["v0_mean_all"], dtype=np.float32),
                lastq_mean=np.array(scores["lastq_mean"], dtype=np.float32),
                max_heads=np.array(scores["max_heads"], dtype=np.float32),
                entropy_wt=np.array(scores["entropy_wt"], dtype=np.float32),
                visual_mask=np.array(vis_mask, dtype=np.uint8),
            )
            npz_sha = _sha256_path(npz_path)

            row = {
                "doc": dn,
                "qi": qi,
                "qid": qid,
                "split_hint": split,
                "cell": CELL,
                "n_pages": doc["n_pages"],
                "ctx_end": ctx_end,
                "tiles_per_page": tiles_doc,
                "runs": [[int(s), int(e)] for (s, e) in runs0],
                "stripe_blocks": [{"page": int(b["page"]), "ntok": int(b["ntok"]), "n_pos": len(b["positions"])} for b in blocks],
                "preview_attempts": int(pv["attempts"]),
                "scorer_aux": scorer_aux,
                "comparator_page_scores": comp_scores,
                "comparator_ranked_pages": comp_ranked,
                "full_iv": full_iv,
                "full_retry_oom": bool(full_retry_oom),
                "npz_path": npz_path,
                "npz_sha256": npz_sha,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            }
            _write_preview_entry(row)
            made += 1
        del past
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    out = {
        "stage": "cache-previews",
        "split": split,
        "n_total_split_q": len(query_keys),
        "n_new_cached": made,
        "n_skipped": skipped,
    }
    _record_checkpoint("cache-previews", "ok", out)
    return out


def _assert_preview_coverage(manifest: Dict, split: str, docs_by_name: Dict[str, Dict]) -> Dict[Tuple[str, int], Dict]:
    need = {(d, qi) for d, qi, _ in _split_query_keys(manifest, docs_by_name, split)}
    have = _load_preview_index()
    miss = []
    for k in sorted(need):
        row = have.get(k)
        if row is None:
            miss.append((k, "missing-index"))
            continue
        npz_path = row.get("npz_path")
        if not npz_path or not os.path.exists(npz_path):
            miss.append((k, "missing-npz"))
    if miss:
        first = miss[:5]
        raise RuntimeError(f"preview cache incomplete for split={split}; examples={first} (run --cache-previews --split {split})")
    return have


# ======================
# Decode rows (GPU core)
# ======================

@dataclass(frozen=True)
class MethodJob:
    config: Dict
    config_hash: str


def _load_npz_scores(npz_path: str) -> Dict[str, List[float]]:
    import numpy as np

    arr = np.load(npz_path)
    return {
        "v0_mean_all": arr["v0_mean_all"].astype(float).tolist(),
        "lastq_mean": arr["lastq_mean"].astype(float).tolist(),
        "max_heads": arr["max_heads"].astype(float).tolist(),
        "entropy_wt": arr["entropy_wt"].astype(float).tolist(),
        "visual_mask": arr["visual_mask"].astype(int).tolist(),
    }


def _decode_comparator(
    model,
    proc,
    doc: Dict,
    item: Dict,
    page_scores: Sequence[float],
    r: float,
    tiles_doc: int,
    max_new: int,
) -> Dict:
    import torch

    keep = Q.select_budget(list(page_scores), [1] * doc["n_pages"], r)
    inp_col, meta_col = R.build_full_inputs_internvl(
        proc,
        model,
        item,
        keep,
        target_ctx=R.TARGET_CTX,
        tiles_override=int(tiles_doc),
    )
    if meta_col["T"] > R.MODEL_CTX_LIMIT:
        raise RuntimeError("comparator-ctx-overflow")
    in_len = int(inp_col["input_ids"].shape[1])
    with torch.no_grad():
        out = model.generate(
            **inp_col,
            max_new_tokens=max_new,
            do_sample=False,
            pad_token_id=proc.tokenizer.pad_token_id,
        )
    text = proc.decode(out[0, in_len:], skip_special_tokens=True)
    score = mmlb_scoring.score_item("docqa", text, item)
    colq_vis = int(meta_col["n_image_tokens"])
    colq_ctx = int(meta_col["ctx_end"])
    return {
        "score": float(score),
        "keep_colq": list(keep),
        "colq_realized_vis_tokens": colq_vis,
        "colq_ctx_end": colq_ctx,
        "colq_realized_frac": round(colq_vis / max(1, colq_ctx), 6),
    }


def _decode_stage_rows(
    rows_path: str,
    split: str,
    method_jobs: Sequence[MethodJob],
    comparator_rs: Sequence[float],
    include_full: bool,
    reader_id: str,
    max_new: int,
    stage_tag: str,
) -> Dict[Tuple, Dict]:
    import torch

    man = _load_frozen_manifest()
    docs = _load_dev_docs(DEV_PIN_PATH)
    docs_by_name = _doc_lookup(docs)
    allow = man["allowlist"]
    preview = _assert_preview_coverage(man, split, docs_by_name)
    _assert_identity_gate(reader_id)

    keys = _split_query_keys(man, docs_by_name, split)
    done = _read_jsonl_dedup(
        rows_path,
        key_fields=("stage", "arm", "doc", "qi", "r", "config_hash"),
    )
    done_keys = set(done.keys())

    by_doc = collections.defaultdict(list)
    for dn, qi, qid in keys:
        by_doc[dn].append((qi, qid))

    model, proc = R._load_reader_model(reader_id)
    eos = C.eos_ids(model)

    for dn in sorted(by_doc):
        doc = docs_by_name[dn]
        all_pages = list(range(doc["n_pages"]))
        q0 = doc["queries"][0]
        item0 = _item_for_query(doc, q0)
        try:
            inp0, meta0 = R.build_inputs_with_budget(proc, model, item0, all_pages, target_ctx=R.TARGET_CTX)
        except Exception as e:
            if _is_oom_error(e):
                torch.cuda.empty_cache()
                continue
            raise
        if meta0["T"] > R.MODEL_CTX_LIMIT:
            continue
        ids0 = inp0["input_ids"][0].tolist()
        img_tok = int(getattr(model.config, "image_token_id", R.IMG_TOKEN_ID))
        runs0 = R.image_token_runs(ids0, img_tok)
        ctx_end = int(meta0["ctx_end"])
        tiles_doc = int(meta0["tiles_per_page"])
        blocks = C.stripe_blocks(runs0, C.BLOCK)
        vis_tot = int(sum(b["ntok"] for b in blocks))

        try:
            past = R.prefill_context_chunked_internvl(model, inp0, runs0, ctx_end, chunk_target=R.CHUNK_TARGET)
        except Exception as e:
            if _is_oom_error(e):
                torch.cuda.empty_cache()
                continue
            raise

        for qi, qid in sorted(by_doc[dn]):
            q = doc["queries"][qi]
            _assert_allowlisted(allow, dn, qi, qid)
            pv = preview[(dn, qi)]
            if pv.get("skip"):
                continue

            item = _item_for_query(doc, q)
            inp_q, meta_q = R.build_full_inputs_internvl(
                proc,
                model,
                item,
                all_pages,
                target_ctx=R.TARGET_CTX,
                tiles_override=tiles_doc,
            )
            if meta_q["T"] > R.MODEL_CTX_LIMIT:
                continue
            ids_q = inp_q["input_ids"][0].tolist()
            runs_q = R.image_token_runs(ids_q, img_tok)
            ce = runs_q[-1][1] if runs_q else len(ids_q)
            if ce != ctx_end or ids_q[:ctx_end] != ids0[:ctx_end]:
                continue

            npz_scores = _load_npz_scores(pv["npz_path"])

            # Method jobs.
            for job in method_jobs:
                cfg = job.config
                row_key = (stage_tag, "method", dn, int(qi), round(float(cfg["R"]), 4), job.config_hash)
                if row_key in done_keys:
                    continue
                scorer = cfg["scorer"]
                agg = cfg["agg"]
                keep = cfg["keep"]
                tok_scores = npz_scores[scorer]
                sel, vis_sel, vis_off = _select_blocks_for_config(tok_scores, blocks, float(cfg["R"]), agg, keep)
                allowed = C.allowed_from_blocks(ctx_end, runs0, blocks, sel)

                def _clear():
                    torch.cuda.empty_cache()

                dec = _retry_once(
                    lambda: R.restricted_decode_internvl(
                        model, proc, inp_q, past, ctx_end, allowed, eos, max_new=max_new
                    ),
                    on_oom=_clear,
                )
                score = None
                if dec["ok"]:
                    score = float(mmlb_scoring.score_item("docqa", dec["value"]["text"], item))
                row = {
                    "stage": stage_tag,
                    "split": split,
                    "arm": "method",
                    "doc": dn,
                    "qi": int(qi),
                    "qid": qid,
                    "cell": CELL,
                    "r": round(float(cfg["R"]), 4),
                    "config": cfg,
                    "config_hash": job.config_hash,
                    "score": score,
                    "attempts": int(dec["attempts"]),
                    "retry_oom": bool(dec.get("oom", False)),
                    "vis_sel": int(vis_sel),
                    "vis_off": int(vis_off),
                    "vis_total": int(vis_tot),
                    "realized_vis_frac": round(vis_sel / max(1, vis_tot), 6),
                }
                _append_jsonl(rows_path, row)
                done_keys.add(row_key)

            # Comparator jobs.
            for r in comparator_rs:
                rr = round(float(r), 4)
                row_key = (stage_tag, "comparator", dn, int(qi), rr, "comparator")
                if row_key in done_keys:
                    continue
                page_scores = pv.get("comparator_page_scores")
                comp = {"ok": False, "value": None, "attempts": 1, "oom": False}
                if isinstance(page_scores, list) and len(page_scores) == doc["n_pages"]:
                    comp = _retry_once(
                        lambda: _decode_comparator(
                            model=model,
                            proc=proc,
                            doc=doc,
                            item=item,
                            page_scores=page_scores,
                            r=rr,
                            tiles_doc=tiles_doc,
                            max_new=max_new,
                        ),
                        on_oom=lambda: torch.cuda.empty_cache(),
                    )
                row = {
                    "stage": stage_tag,
                    "split": split,
                    "arm": "comparator",
                    "doc": dn,
                    "qi": int(qi),
                    "qid": qid,
                    "cell": CELL,
                    "r": rr,
                    "config": None,
                    "config_hash": "comparator",
                    "score": (float(comp["value"]["score"]) if comp["ok"] else None),
                    "attempts": int(comp["attempts"]),
                    "retry_oom": bool(comp.get("oom", False)),
                    "keep_colq": (comp["value"]["keep_colq"] if comp["ok"] else None),
                    "colq_realized_vis_tokens": (int(comp["value"]["colq_realized_vis_tokens"]) if comp["ok"] else None),
                    "colq_ctx_end": (int(comp["value"]["colq_ctx_end"]) if comp["ok"] else None),
                    "colq_realized_frac": (float(comp["value"]["colq_realized_frac"]) if comp["ok"] else None),
                }
                _append_jsonl(rows_path, row)
                done_keys.add(row_key)

            if include_full:
                row_key = (stage_tag, "full", dn, int(qi), "full", "full")
                if row_key not in done_keys:
                    row = {
                        "stage": stage_tag,
                        "split": split,
                        "arm": "full",
                        "doc": dn,
                        "qi": int(qi),
                        "qid": qid,
                        "cell": CELL,
                        "r": "full",
                        "config": None,
                        "config_hash": "full",
                        "score": pv.get("full_iv"),
                        "retry_oom": bool(pv.get("full_retry_oom", False)),
                    }
                    _append_jsonl(rows_path, row)
                    done_keys.add(row_key)

        del past
        torch.cuda.empty_cache()

    del model
    torch.cuda.empty_cache()
    return _read_jsonl_dedup(rows_path, key_fields=("stage", "arm", "doc", "qi", "r", "config_hash"))


# ==========================================
# Conservative pairing + bootstrap statistics
# ==========================================

def _cluster_mean_ci(rows: List[Dict], key: str) -> Optional[Dict]:
    if not rows:
        return None
    rr = []
    for r in rows:
        v = r.get(key)
        if v is None:
            continue
        rr.append({"cell": CELL, "doc_name": r["doc_name"], key: float(v), "_zero": 0.0})
    if not rr:
        return None
    return P.cluster_lb95(rr, key, "_zero", n_boot=BOOT_N, seed=SEED)


def _cluster_delta(rows: List[Dict], a: str, b: str) -> Optional[Dict]:
    rr = [r for r in rows if r.get(a) is not None and r.get(b) is not None]
    if not rr:
        return None
    return P.cluster_lb95(rr, a, b, n_boot=BOOT_N, seed=SEED)


def _paired_conservative_rows(
    keys: Sequence[Tuple[str, int, str]],
    a_scores: Dict[Tuple[str, int], Optional[float]],
    b_scores: Dict[Tuple[str, int], Optional[float]],
    a_name: str,
    b_name: str,
) -> Tuple[List[Dict], float]:
    rows = []
    n_cons = 0
    for dn, qi, _qid in keys:
        a = a_scores.get((dn, qi))
        b = b_scores.get((dn, qi))
        cons = False
        if a is None and b is None:
            a_use, b_use = 0.0, 1.0
            cons = True
        elif a is None:
            a_use, b_use = 0.0, float(b)
            cons = True
        elif b is None:
            a_use, b_use = float(a), 1.0
            cons = True
        else:
            a_use, b_use = float(a), float(b)
        if cons:
            n_cons += 1
        rows.append({
            "cell": CELL,
            "doc_name": dn,
            a_name: a_use,
            b_name: b_use,
            "conservative": cons,
        })
    frac = n_cons / max(1, len(rows))
    return rows, frac


def _method_scores_map(
    rows: Dict[Tuple, Dict],
    stage: str,
    split: str,
    cfg_hash: str,
    r: float,
) -> Dict[Tuple[str, int], Optional[float]]:
    out = {}
    rr = round(float(r), 4)
    for row in rows.values():
        if row.get("stage") != stage or row.get("split") != split or row.get("arm") != "method":
            continue
        if row.get("config_hash") != cfg_hash:
            continue
        if round(float(row.get("r")), 4) != rr:
            continue
        out[(row["doc"], int(row["qi"]))] = row.get("score")
    return out


def _arm_scores_map(rows: Dict[Tuple, Dict], stage: str, split: str, arm: str, r_value) -> Dict[Tuple[str, int], Optional[float]]:
    out = {}
    for row in rows.values():
        if row.get("stage") != stage or row.get("split") != split or row.get("arm") != arm:
            continue
        if row.get("r") != r_value:
            continue
        out[(row["doc"], int(row["qi"]))] = row.get("score")
    return out


# =====================
# Stage 2: Q1 frontier
# =====================

def stage_frontier(reader_id: str = R.READER_DEFAULT, max_new: int = C.GEN_MAX_NEW) -> Dict:
    man = _load_frozen_manifest()
    docs = _load_dev_docs(DEV_PIN_PATH)
    docs_by_name = _doc_lookup(docs)
    _assert_preview_coverage(man, "all", docs_by_name)

    jobs = []
    for r in R_GRID:
        cfg = _default_cfg_at_r(r)
        jobs.append(MethodJob(config=cfg, config_hash=_config_hash(cfg)))
    rows = _decode_stage_rows(
        rows_path=FRONTIER_ROWS_PATH,
        split="all",
        method_jobs=jobs,
        comparator_rs=R_GRID,
        include_full=True,
        reader_id=reader_id,
        max_new=max_new,
        stage_tag="frontier",
    )

    keys = _split_query_keys(man, docs_by_name, "all")
    table = []
    for r in R_GRID:
        cfg = _default_cfg_at_r(r)
        cfg_hash = _config_hash(cfg)
        m_map = _method_scores_map(rows, "frontier", "all", cfg_hash, r)
        c_map = _arm_scores_map(rows, "frontier", "all", "comparator", round(float(r), 4))
        f_map = _arm_scores_map(rows, "frontier", "all", "full", "full")

        pair_mc, cons_mc = _paired_conservative_rows(keys, m_map, c_map, "paqkv", "comparator")
        pair_mf, cons_mf = _paired_conservative_rows(keys, m_map, f_map, "paqkv", "full")

        d_mc = _cluster_delta(pair_mc, "paqkv", "comparator")
        d_mf = _cluster_delta(pair_mf, "paqkv", "full")
        m_ci = _cluster_mean_ci(pair_mc, "paqkv")
        c_ci = _cluster_mean_ci(pair_mc, "comparator")
        f_ci = _cluster_mean_ci(pair_mf, "full")

        # realized budgets
        method_vis = []
        comp_vis = []
        for row in rows.values():
            if row.get("stage") == "frontier" and row.get("split") == "all" and row.get("arm") == "method":
                if row.get("config_hash") == cfg_hash and round(float(row.get("r")), 4) == round(float(r), 4):
                    if row.get("vis_sel") is not None:
                        method_vis.append(float(row["vis_sel"]))
            if row.get("stage") == "frontier" and row.get("split") == "all" and row.get("arm") == "comparator":
                if round(float(row.get("r")), 4) == round(float(r), 4):
                    if row.get("colq_realized_vis_tokens") is not None:
                        comp_vis.append(float(row["colq_realized_vis_tokens"]))
        mvis = (sum(method_vis) / len(method_vis)) if method_vis else None
        cvis = (sum(comp_vis) / len(comp_vis)) if comp_vis else None
        ratio = (mvis / cvis) if (mvis is not None and cvis not in (None, 0.0)) else None

        table.append({
            "R": round(float(r), 4),
            "default_config_hash": cfg_hash,
            "n_q": len(keys),
            "conservative_frac_vs_comparator": round(cons_mc, 6),
            "conservative_frac_vs_full": round(cons_mf, 6),
            "means_ci": {"paqkv": m_ci, "comparator": c_ci, "full": f_ci},
            "delta_ci": {"paqkv_minus_comparator": d_mc, "paqkv_minus_full": d_mf},
            "realized_visual_tokens": {
                "method_mean_vis_sel": mvis,
                "comparator_mean_vis_sel": cvis,
                "method_over_comparator_ratio": ratio,
            },
        })

    out = {
        "stage": "frontier",
        "cell": CELL,
        "grid_R": R_GRID,
        "table": table,
        "notes": "Q1 descriptive frontier over all 80 DEV docs; no config selection.",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    _write_json(FRONTIER_TABLE_PATH, out, indent=2)
    _record_checkpoint("frontier", "ok", {"n_rows_file": len(rows), "out": FRONTIER_TABLE_PATH})
    return out


# =========================
# Stage 3: TUNE selection
# =========================

def _pick_r_star(frontier: Dict, tune_keys: Sequence[Tuple[str, int, str]], rows: Dict[Tuple, Dict]) -> Tuple[float, Optional[float], Dict]:
    # Full mean/halfwidth on TUNE (R-independent).
    f_map = _arm_scores_map(rows, "frontier", "all", "full", "full")
    f_rows, _ = _paired_conservative_rows(
        tune_keys,
        a_scores=f_map,
        b_scores=f_map,   # same map; this just materializes docs for mean CI
        a_name="full",
        b_name="_dummy",
    )
    f_ci = _cluster_mean_ci(f_rows, "full")
    if f_ci is None:
        raise RuntimeError("cannot compute full mean CI for R* rule")
    full_mean = float(f_ci["delta"])
    halfw = (float(f_ci["ub95"]) - float(f_ci["lb95"])) / 2.0

    per_r = []
    chosen = None
    for r in R_GRID:
        cfg_hash = _config_hash(_default_cfg_at_r(r))
        m_map = _method_scores_map(rows, "frontier", "all", cfg_hash, r)
        pair, _ = _paired_conservative_rows(tune_keys, m_map, f_map, "m", "f")
        m_mean = _cluster_mean_ci(pair, "m")
        mean_v = float(m_mean["delta"]) if m_mean is not None else float("-inf")
        within = abs(mean_v - full_mean) <= halfw
        per_r.append({"R": r, "default_mean": mean_v, "full_mean": full_mean, "full_halfwidth": halfw, "within_1_halfwidth": within})
        if chosen is None and within:
            chosen = r
    if chosen is None:
        chosen = max(R_GRID)

    i = R_GRID.index(chosen)
    neigh = None
    if i + 1 < len(R_GRID):
        neigh = R_GRID[i + 1]
    elif i - 1 >= 0:
        neigh = R_GRID[i - 1]
    return chosen, neigh, {"full_mean": full_mean, "full_halfwidth": halfw, "per_r": per_r}


def _doc_level_delta(rows: List[Dict], a: str, b: str) -> Dict[str, float]:
    by = collections.defaultdict(list)
    for r in rows:
        by[r["doc_name"]].append(float(r[a]) - float(r[b]))
    return {d: (sum(v) / len(v) if v else 0.0) for d, v in by.items()}


def _winner_from_doc_deltas(
    config_doc_delta: Dict[str, Dict[str, float]],
    config_meta: Dict[str, Dict],
    sampled_docs: Sequence[str],
) -> str:
    scored = []
    for cfg_h, dmap in config_doc_delta.items():
        vals = [dmap.get(d, 0.0) for d in sampled_docs]
        mean_delta = sum(vals) / max(1, len(vals))
        meta = config_meta[cfg_h]
        scored.append((cfg_h, mean_delta, meta["keep"], meta["R"]))
    scored.sort(key=lambda x: (x[1], x[2] == "off", -x[3]), reverse=True)
    return scored[0][0]


def stage_tune(reader_id: str = R.READER_DEFAULT, max_new: int = C.GEN_MAX_NEW) -> Dict:
    man = _load_frozen_manifest()
    docs = _load_dev_docs(DEV_PIN_PATH)
    docs_by_name = _doc_lookup(docs)
    _assert_preview_coverage(man, "all", docs_by_name)
    if not os.path.exists(FRONTIER_TABLE_PATH):
        stage_frontier(reader_id=reader_id, max_new=max_new)
    f_rows = _read_jsonl_dedup(
        FRONTIER_ROWS_PATH,
        key_fields=("stage", "arm", "doc", "qi", "r", "config_hash"),
    )

    tune_keys = _split_query_keys(man, docs_by_name, "tune")
    r_star, r_neighbor, r_rule = _pick_r_star(json.load(open(FRONTIER_TABLE_PATH, "r", encoding="utf-8")), tune_keys, f_rows)
    eval_rs = [r_star] + ([r_neighbor] if r_neighbor is not None else [])

    configs = []
    for rr in eval_rs:
        for s in SCORERS:
            for a in AGGREGATIONS:
                for k in BOUNDARY_KEEP:
                    cfg = _config_obj(s, a, k, rr)
                    configs.append(MethodJob(config=cfg, config_hash=_config_hash(cfg)))
    # Dedup in case eval_rs repeats.
    uniq = {}
    for j in configs:
        uniq[j.config_hash] = j
    jobs = [uniq[h] for h in sorted(uniq)]

    t_rows = _decode_stage_rows(
        rows_path=TUNE_ROWS_PATH,
        split="tune",
        method_jobs=jobs,
        comparator_rs=[],
        include_full=True,
        reader_id=reader_id,
        max_new=max_new,
        stage_tag="tune",
    )

    # Evaluate paired config - default(same R) on TUNE.
    results = []
    config_doc_delta = {}
    config_meta = {}
    for job in jobs:
        cfg = job.config
        cfg_h = job.config_hash
        d_cfg = _method_scores_map(t_rows, "tune", "tune", cfg_h, cfg["R"])
        d_def = _method_scores_map(t_rows, "tune", "tune", _config_hash(_default_cfg_at_r(cfg["R"])), cfg["R"])
        paired, cons_frac = _paired_conservative_rows(tune_keys, d_cfg, d_def, "cfg", "default")
        stat = _cluster_delta(paired, "cfg", "default")
        mean_delta = float(stat["delta"]) if stat is not None else float("-inf")
        low_cov = cons_frac > MISSING_COVERAGE_MAX
        results.append({
            "config": cfg,
            "config_hash": cfg_h,
            "paired_delta_cfg_minus_default": stat,
            "paired_delta_mean": mean_delta,
            "conservative_frac": round(cons_frac, 6),
            "low_coverage_flag": bool(low_cov),
        })
        config_doc_delta[cfg_h] = _doc_level_delta(paired, "cfg", "default")
        config_meta[cfg_h] = cfg

    eligible = [r for r in results if not r["low_coverage_flag"]]
    if not eligible:
        raise RuntimeError("no eligible config: all configs exceeded >5% conservative coverage on TUNE")

    def _rank_key(r):
        cfg = r["config"]
        return (
            float(r["paired_delta_mean"]),
            1 if cfg["keep"] == "off" else 0,
            -float(cfg["R"]),
        )

    ranked = sorted(eligible, key=_rank_key, reverse=True)
    winner = ranked[0]
    cstar = winner["config"]
    cstar_hash = winner["config_hash"]

    # Selection stability.
    tune_docs = sorted({d for d, _, _ in tune_keys})
    rng = random.Random(SEED)
    wf = collections.Counter()
    for _ in range(1000):
        sampled = [tune_docs[rng.randrange(len(tune_docs))] for _ in tune_docs]
        w = _winner_from_doc_deltas(config_doc_delta, config_meta, sampled)
        wf[w] += 1
    winner_freq = {h: round(wf[h] / 1000.0, 4) for h in sorted(wf)}

    loo_ranks = []
    for drop in tune_docs:
        keep_docs = [d for d in tune_docs if d != drop]
        scored = []
        for cfg_h, dmap in config_doc_delta.items():
            vals = [dmap.get(d, 0.0) for d in keep_docs]
            mean_delta = sum(vals) / max(1, len(vals))
            meta = config_meta[cfg_h]
            scored.append((cfg_h, mean_delta, meta["keep"], meta["R"]))
        scored.sort(key=lambda x: (x[1], x[2] == "off", -x[3]), reverse=True)
        rank = next((i + 1 for i, row in enumerate(scored) if row[0] == cstar_hash), None)
        loo_ranks.append({"drop_doc": drop, "rank_of_cstar": rank})

    sel = {
        "stage": "tune",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "r_star": r_star,
        "r_neighbor": r_neighbor,
        "r_rule": r_rule,
        "n_tune_docs": len(tune_docs),
        "n_tune_q": len(tune_keys),
        "configs_evaluated": len(results),
        "results": results,
        "ranked_eligible": ranked,
        "selected_cstar": cstar,
        "selected_cstar_hash": cstar_hash,
        "selection_stability": {
            "bootstrap_winner_frequency_n1000": winner_freq,
            "loo_rank_of_cstar": loo_ranks,
        },
        "frozen_tie_rule": "higher paired delta, then keep=off, then lower R",
    }
    _write_json(TUNE_SELECTION_PATH, sel, indent=2)

    # Hash lock after TUNE.
    lock = {
        "stage": "tune-lock",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cstar": cstar,
        "cstar_hash": cstar_hash,
        "r_star": r_star,
        "split_sha256": _sha256_obj(man["split"]),
        "freeze_manifest_sha256": man["manifest_sha256"],
        "code_hashes": _model_code_hashes(),
        "reader_binding": {
            "reader_id": reader_id,
            "reader_code_hash": R._self_code_hash(),
            "model_revision": R._resolved_revision(reader_id),
        },
        "cache_shas": {
            "preview_index_sha256": (_sha256_path(PREVIEW_INDEX_PATH) if os.path.exists(PREVIEW_INDEX_PATH) else None),
            "preview_npz_dir_sha256": (_dir_hash(PREVIEW_NPZ_DIR) if os.path.exists(PREVIEW_NPZ_DIR) else None),
            "frontier_rows_sha256": (_sha256_path(FRONTIER_ROWS_PATH) if os.path.exists(FRONTIER_ROWS_PATH) else None),
            "frontier_table_sha256": (_sha256_path(FRONTIER_TABLE_PATH) if os.path.exists(FRONTIER_TABLE_PATH) else None),
            "tune_rows_sha256": (_sha256_path(TUNE_ROWS_PATH) if os.path.exists(TUNE_ROWS_PATH) else None),
            "tune_selection_sha256": (_sha256_path(TUNE_SELECTION_PATH) if os.path.exists(TUNE_SELECTION_PATH) else None),
        },
        "metric_impl": {
            "cluster_lb95_file_sha256": _sha256_path(os.path.join(SCRIPTS_DIR, "paq.py")),
            "n_boot": BOOT_N,
            "seed": SEED,
        },
        "env": {
            "python": sys.executable,
            "python_version": sys.version,
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
        },
    }
    lock["lock_sha256"] = _sha256_obj(lock)
    _write_json(CSTAR_LOCK_PATH, lock, indent=2)
    _chmod_444(CSTAR_LOCK_PATH)
    _record_checkpoint("tune", "ok", {"selection": TUNE_SELECTION_PATH, "lock": CSTAR_LOCK_PATH, "cstar_hash": cstar_hash})
    return sel


# ===========================
# Stage 4: HELDOUT + verdict
# ===========================

def _verify_lock_exact() -> Dict:
    if not os.path.exists(CSTAR_LOCK_PATH):
        raise RuntimeError(f"missing C* lock: {CSTAR_LOCK_PATH} (run --tune first)")
    lock = json.load(open(CSTAR_LOCK_PATH, "r", encoding="utf-8"))
    man = _load_frozen_manifest()

    expected = {
        "split_sha256": _sha256_obj(man["split"]),
        "freeze_manifest_sha256": man["manifest_sha256"],
        "code_hashes": _model_code_hashes(),
        "cache_shas": {
            "preview_index_sha256": (_sha256_path(PREVIEW_INDEX_PATH) if os.path.exists(PREVIEW_INDEX_PATH) else None),
            "preview_npz_dir_sha256": (_dir_hash(PREVIEW_NPZ_DIR) if os.path.exists(PREVIEW_NPZ_DIR) else None),
            "frontier_rows_sha256": (_sha256_path(FRONTIER_ROWS_PATH) if os.path.exists(FRONTIER_ROWS_PATH) else None),
            "frontier_table_sha256": (_sha256_path(FRONTIER_TABLE_PATH) if os.path.exists(FRONTIER_TABLE_PATH) else None),
            "tune_rows_sha256": (_sha256_path(TUNE_ROWS_PATH) if os.path.exists(TUNE_ROWS_PATH) else None),
            "tune_selection_sha256": (_sha256_path(TUNE_SELECTION_PATH) if os.path.exists(TUNE_SELECTION_PATH) else None),
        },
    }
    if lock.get("split_sha256") != expected["split_sha256"]:
        raise RuntimeError("heldout refused: split hash mismatch with C* lock")
    if lock.get("freeze_manifest_sha256") != expected["freeze_manifest_sha256"]:
        raise RuntimeError("heldout refused: freeze manifest hash mismatch with C* lock")
    if lock.get("code_hashes") != expected["code_hashes"]:
        raise RuntimeError("heldout refused: code hash mismatch with C* lock")
    if lock.get("cache_shas") != expected["cache_shas"]:
        raise RuntimeError("heldout refused: cache hash mismatch with C* lock")
    return lock


def stage_heldout(reader_id: str = R.READER_DEFAULT, max_new: int = C.GEN_MAX_NEW) -> Dict:
    man = _load_frozen_manifest()
    docs = _load_dev_docs(DEV_PIN_PATH)
    docs_by_name = _doc_lookup(docs)
    _assert_preview_coverage(man, "heldout", docs_by_name)
    lock = _verify_lock_exact()
    cstar = lock["cstar"]
    r_star = float(lock["r_star"])
    default_cfg = _default_cfg_at_r(r_star)

    jobs = [
        MethodJob(config=cstar, config_hash=lock["cstar_hash"]),
        MethodJob(config=default_cfg, config_hash=_config_hash(default_cfg)),
    ]
    rows = _decode_stage_rows(
        rows_path=HELDOUT_ROWS_PATH,
        split="heldout",
        method_jobs=jobs,
        comparator_rs=[r_star],
        include_full=True,
        reader_id=reader_id,
        max_new=max_new,
        stage_tag="heldout",
    )

    keys = _split_query_keys(man, docs_by_name, "heldout")
    c_map = _method_scores_map(rows, "heldout", "heldout", lock["cstar_hash"], r_star)
    d_map = _method_scores_map(rows, "heldout", "heldout", _config_hash(default_cfg), r_star)
    q_map = _arm_scores_map(rows, "heldout", "heldout", "comparator", round(r_star, 4))
    f_map = _arm_scores_map(rows, "heldout", "heldout", "full", "full")

    pair_cd, cons_cd = _paired_conservative_rows(keys, c_map, d_map, "cstar", "default")
    pair_cq, cons_cq = _paired_conservative_rows(keys, c_map, q_map, "cstar", "comparator")
    pair_cf, cons_cf = _paired_conservative_rows(keys, c_map, f_map, "cstar", "full")

    stat_cd = _cluster_delta(pair_cd, "cstar", "default")
    stat_cq = _cluster_delta(pair_cq, "cstar", "comparator")
    stat_cf = _cluster_delta(pair_cf, "cstar", "full")

    lb_cq = float(stat_cq["lb95"]) if stat_cq is not None else float("-inf")
    if lb_cq > 0:
        q3_call = "SUPERIOR"
    elif lb_cq > -DELTA_NONINFERIOR:
        q3_call = "NONINFERIOR"
    else:
        q3_call = "NOT_NONINFERIOR"

    # recovery@full==1
    rec_num = 0
    rec_den = 0
    for dn, qi, _ in keys:
        fv = f_map.get((dn, qi))
        cv = c_map.get((dn, qi))
        if fv is None:
            continue
        if float(fv) >= 1.0:
            rec_den += 1
            rec_num += 1 if (cv is not None and float(cv) >= 1.0) else 0
    recovery = (rec_num / rec_den) if rec_den else None

    # realized budget match on HELDOUT at R*
    method_vis = []
    comp_vis = []
    for row in rows.values():
        if row.get("stage") != "heldout" or row.get("split") != "heldout":
            continue
        if row.get("arm") == "method" and row.get("config_hash") == lock["cstar_hash"] and round(float(row.get("r")), 4) == round(r_star, 4):
            if row.get("vis_sel") is not None:
                method_vis.append(float(row["vis_sel"]))
        if row.get("arm") == "comparator" and round(float(row.get("r")), 4) == round(r_star, 4):
            if row.get("colq_realized_vis_tokens") is not None:
                comp_vis.append(float(row["colq_realized_vis_tokens"]))
    mvis = (sum(method_vis) / len(method_vis)) if method_vis else None
    cvis = (sum(comp_vis) / len(comp_vis)) if comp_vis else None
    ratio = (mvis / cvis) if (mvis is not None and cvis not in (None, 0.0)) else None

    verdict = {
        "stage": "heldout",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "cell": CELL,
        "r_star": r_star,
        "cstar": cstar,
        "cstar_hash": lock["cstar_hash"],
        "n_heldout_docs": len(set(d for d, _, _ in keys)),
        "n_heldout_q": len(keys),
        "paired_lb95": {
            "cstar_minus_default": stat_cd,
            "cstar_minus_comparator": stat_cq,
            "cstar_minus_full": stat_cf,
        },
        "conservative_frac": {
            "cstar_minus_default": round(cons_cd, 6),
            "cstar_minus_comparator": round(cons_cq, 6),
            "cstar_minus_full": round(cons_cf, 6),
        },
        "q2_call": ("GAIN_BEYOND_BUDGET" if stat_cd is not None and float(stat_cd["lb95"]) > 0 else "NO_GAIN_BEYOND_BUDGET"),
        "q3_noninferiority_margin_delta": DELTA_NONINFERIOR,
        "q3_call": q3_call,
        "recovery_at_full_eq_1": {"num": rec_num, "den": rec_den, "rate": recovery},
        "realized_budget_match": {
            "method_mean_vis_sel": mvis,
            "comparator_mean_vis_sel": cvis,
            "method_over_comparator_ratio": ratio,
        },
        "lock_sha256": lock.get("lock_sha256"),
    }
    _write_json(VERDICT_PATH, verdict, indent=2)
    _record_checkpoint("heldout", "ok", {"verdict": VERDICT_PATH})
    return verdict


# ===========================
# Stage 0 / run-all wrappers
# ===========================

def stage_freeze() -> Dict:
    man = _freeze_manifest()
    _record_checkpoint("freeze", "ok", {"manifest": FREEZE_PATH})
    return man


def run_all(reader_id: str = R.READER_DEFAULT, max_new: int = C.GEN_MAX_NEW) -> Dict:
    stage_freeze()
    stage_cache_previews(split="all", reader_id=reader_id, max_new=max_new)
    stage_frontier(reader_id=reader_id, max_new=max_new)
    stage_tune(reader_id=reader_id, max_new=max_new)
    verdict = stage_heldout(reader_id=reader_id, max_new=max_new)
    with open(DONE_PATH, "w", encoding="utf-8") as f:
        f.write(json.dumps({
            "done": True,
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "verdict_path": VERDICT_PATH,
        }) + "\n")
    _record_checkpoint("run-all", "ok", {"done_marker": DONE_PATH})
    return verdict


# =========
# Selftests
# =========

def _selftest_split_and_stratification() -> None:
    docs = _load_dev_docs(DEV_PIN_PATH)
    s1 = _stratified_split_docs(docs, seed=SEED, tune_n=40)
    s2 = _stratified_split_docs(docs, seed=SEED, tune_n=40)
    assert s1["tune_docs"] == s2["tune_docs"], "split must be deterministic"
    assert s1["heldout_docs"] == s2["heldout_docs"], "split must be deterministic"
    assert len(s1["tune_docs"]) == 40 and len(s1["heldout_docs"]) == 40
    # Stratification sanity: each tertile split difference <= 1.
    for t in ("0", "1", "2"):
        a = s1["counts"]["tune"][t]
        b = s1["counts"]["heldout"][t]
        assert abs(a - b) <= 1, f"tertile {t} imbalance too high: tune={a}, heldout={b}"


def _selftest_scorer_math() -> None:
    import numpy as np

    # 2 layers, 2 heads, 2 query rows, 6 context columns.
    # visual cols are 2..5; non-visual cols 0..1.
    vis_mask = [False, False, True, True, True, True]
    l0 = np.array([
        # head 0
        [
            [10, 10, 1, 0, 0, 0],     # q0
            [10, 10, 1, 0, 0, 0],     # q1 (zero-entropy over visual: col2 only)
        ],
        # head 1
        [
            [10, 10, 1, 0, 0, 0],
            [10, 10, 1, 0, 0, 0],
        ],
    ], dtype=float)
    l1 = np.array([
        [
            [0, 0, 0.25, 0.25, 0.25, 0.25],
            [0, 0, 0.25, 0.25, 0.25, 0.25],
        ],
        [
            [0, 0, 0.25, 0.25, 0.25, 0.25],
            [0, 0, 0.25, 0.25, 0.25, 0.25],
        ],
    ], dtype=float)
    scorers, aux = _compute_scorers_from_layer_attn_numpy([l0, l1], vis_mask)

    # entropy weights must sum to 1
    ws = aux["entropy_weights"]
    assert abs(sum(ws) - 1.0) < 1e-9
    # zero-entropy layer gets capped to max finite weight, so with one finite layer -> 0.5/0.5
    assert abs(ws[0] - ws[1]) < 1e-6

    # max_heads: per-(layer,col) max over heads, then mean over layers (query-rows averaged).
    # On col2: l0 max=1, l1 max=0.25 => mean 0.625.
    mh = scorers["max_heads"]
    assert abs(mh[2] - 0.625) < 1e-6

    # lastq_mean = mean over the LAST-QUARTER layers (2 layers -> last 1 = l1 = 0.25 on visual cols),
    # which must DIFFER from v0_mean_all (mix of both layers -> 0.625 on col2).
    lqv = scorers["lastq_mean"]
    assert abs(lqv[2] - 0.25) < 1e-6, f"lastq_mean must use last-quarter layers, got {lqv[2]}"
    assert abs(scorers["v0_mean_all"][2] - 0.625) < 1e-6
    assert abs(lqv[2] - scorers["v0_mean_all"][2]) > 1e-3, "lastq_mean must not equal v0_mean_all here"

    # Non-visual columns are excluded from block scores by construction (blocks over visual cols only).
    blocks = [{"page": 0, "ntok": 2, "positions": [2, 3]}, {"page": 1, "ntok": 2, "positions": [4, 5]}]
    base = C.block_scores_from_tokens(scorers["v0_mean_all"], blocks)
    altered = [x for x in scorers["v0_mean_all"]]
    altered[0] += 1e6
    altered[1] -= 1e6
    base2 = C.block_scores_from_tokens(altered, blocks)
    assert all(abs(a - b) < 1e-9 for a, b in zip(base, base2)), "non-visual columns must not affect block scores"


def _selftest_budget_and_boundary() -> None:
    # Toy geometry with short first/last pages so first_last consumes (not adds) budget.
    runs = [(0, 16), (16, 112), (112, 208), (208, 224)]
    blocks = C.stripe_blocks(runs, block=32)
    # Synthetic token scores: middle blocks strongest.
    tok = [0.0] * 224
    for i, b in enumerate(blocks):
        val = [0.1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.2][i]
        for p in b["positions"]:
            tok[p] = val
    sel_off, vis_off, _ = _select_blocks_for_config(tok, blocks, r=0.25, agg="mean", keep="off")
    sel_fl, vis_fl, vis_target = _select_blocks_for_config(tok, blocks, r=0.25, agg="mean", keep="first_last")
    assert vis_target == vis_off
    assert vis_fl == vis_off, "first_last must consume same visual-token budget in this toy geometry"
    assert vis_fl <= sum(b["ntok"] for b in blocks)
    assert set(sel_fl) != set(sel_off), "boundary keep should alter selection while holding budget"

    # OVERFLOW case: boundary pages alone (256 tok) far exceed the budget (~32 tok at r=0.10). first_last MUST
    # truncate to the budget (non-additive), NOT force all boundary blocks (the pre-Sol bug gave 256).
    runs2 = [(0, 128), (128, 160), (160, 288)]  # page0=128 (4 blks), page1=32 (1), page2=128 (4)
    blocks2 = C.stripe_blocks(runs2, block=32)
    tok2 = [0.5] * 288
    _off2, voff2, _ = _select_blocks_for_config(tok2, blocks2, r=0.10, agg="mean", keep="off")
    _fl2, vfl2, _ = _select_blocks_for_config(tok2, blocks2, r=0.10, agg="mean", keep="first_last")
    maxblk = max(b["ntok"] for b in blocks2)
    assert vfl2 <= voff2 + maxblk, f"first_last must not exceed budget+1block (got {vfl2} vs off {voff2})"


def _selftest_config_hash_determinism() -> None:
    a = {"scorer": "v0_mean_all", "agg": "mean", "keep": "off", "R": 0.1}
    b = {"R": 0.1, "keep": "off", "agg": "mean", "scorer": "v0_mean_all"}
    c = {"scorer": "v0_mean_all", "agg": "mean", "keep": "first_last", "R": 0.1}
    assert _config_hash(a) == _config_hash(b)
    assert _config_hash(a) != _config_hash(c)


def _selftest_missing_data_policy() -> None:
    calls = {"n": 0}

    def fail_oom():
        calls["n"] += 1
        raise RuntimeError("CUDA out of memory")

    res = _retry_once(fail_oom)
    assert not res["ok"] and res["attempts"] == 2 and res["oom"]

    keys = [("d1", i, f"q{i}") for i in range(20)]
    a = {(k[0], k[1]): (None if i in (0, 1) else 1.0) for i, k in enumerate(keys)}
    b = {(k[0], k[1]): 0.7 for k in keys}
    paired, frac = _paired_conservative_rows(keys, a, b, "method", "comparator")
    assert abs(frac - 0.1) < 1e-9
    assert paired[0]["method"] == 0.0 and abs(paired[0]["comparator"] - 0.7) < 1e-9
    assert frac > MISSING_COVERAGE_MAX


def _selftest_allowlist_and_sealed_refusal() -> None:
    docs = _load_dev_docs(DEV_PIN_PATH)
    pin_sha = _sha256_path(DEV_PIN_PATH)
    allow = _build_allowlist_manifest(docs, pin_sha)

    # Valid key passes.
    d0 = docs[0]
    qid0 = d0["queries"][0]["id"]
    _assert_allowlisted(allow, d0["doc_name"], 0, qid0)

    # Invalid key is rejected.
    try:
        _assert_allowlisted(allow, "__not_in_manifest__", 0, "q")
        raise AssertionError("expected allowlist refusal")
    except PermissionError:
        pass

    # Sealed pin path is never opened.
    sealed_abs = os.path.abspath(os.path.join(BASE_DIR, SEALED_PIN_PATH))
    seen = {"sealed_opened": False}
    real_open = builtins.open

    def guard_open(path, *args, **kwargs):  # type: ignore[override]
        ap = os.path.abspath(path)
        if ap == sealed_abs:
            seen["sealed_opened"] = True
            raise AssertionError("sealed pin opened")
        return real_open(path, *args, **kwargs)

    builtins.open = guard_open  # type: ignore[assignment]
    try:
        # exercise allowlist + split helpers under guard
        _ = _stratified_split_docs(docs, seed=SEED, tune_n=40)
        _assert_allowlisted(allow, d0["doc_name"], 0, qid0)
    finally:
        builtins.open = real_open  # type: ignore[assignment]
    assert not seen["sealed_opened"], "sealed pin path must never be opened"


def selftest() -> None:
    _selftest_split_and_stratification()
    _selftest_scorer_math()
    _selftest_budget_and_boundary()
    _selftest_config_hash_determinism()
    _selftest_missing_data_policy()
    _selftest_allowlist_and_sealed_refusal()
    print("paq_internvl_tune selftest: OK")
    print("checks: split+stratification, scorer math, budget+first_last non-additive, config hash, missing-data policy, allowlist+sealed refusal")


# ======
# CLI
# ======

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--cache-previews", action="store_true", dest="cache_previews")
    ap.add_argument("--split", default="all", choices=["all", "tune", "heldout"])
    ap.add_argument("--frontier", action="store_true")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--heldout", action="store_true")
    ap.add_argument("--run-all", action="store_true", dest="run_all")
    ap.add_argument("--reader", default=R.READER_DEFAULT)
    ap.add_argument("--max-new", type=int, default=C.GEN_MAX_NEW)
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.freeze:
        out = stage_freeze()
        print(json.dumps({"stage": "freeze", "path": FREEZE_PATH, "manifest_sha256": out["manifest_sha256"]}, indent=2))
        return
    if args.cache_previews:
        out = stage_cache_previews(split=args.split, reader_id=args.reader, max_new=args.max_new)
        print(json.dumps(out, indent=2))
        return
    if args.frontier:
        out = stage_frontier(reader_id=args.reader, max_new=args.max_new)
        print(json.dumps({"stage": "frontier", "path": FRONTIER_TABLE_PATH, "n_rows": len(out["table"])}, indent=2))
        return
    if args.tune:
        out = stage_tune(reader_id=args.reader, max_new=args.max_new)
        print(json.dumps({
            "stage": "tune",
            "r_star": out["r_star"],
            "selected_cstar_hash": out["selected_cstar_hash"],
            "selection_path": TUNE_SELECTION_PATH,
            "lock_path": CSTAR_LOCK_PATH,
        }, indent=2))
        return
    if args.heldout:
        out = stage_heldout(reader_id=args.reader, max_new=args.max_new)
        print(json.dumps({
            "stage": "heldout",
            "verdict_path": VERDICT_PATH,
            "q2_call": out["q2_call"],
            "q3_call": out["q3_call"],
        }, indent=2))
        return
    if args.run_all:
        out = run_all(reader_id=args.reader, max_new=args.max_new)
        print(json.dumps({"stage": "run-all", "done": DONE_PATH, "verdict": VERDICT_PATH, "q3_call": out["q3_call"]}, indent=2))
        return

    ap.error("pass --selftest | --freeze | --cache-previews --split {all|tune|heldout} | --frontier | --tune | --heldout | --run-all")


if __name__ == "__main__":
    main()
