#!/usr/bin/env python
"""paqc_alr — PAQ-ALR **Phase 1**: suffix-only adapter architecture + identity/invariance harness +
data-availability/provenance prep. NO training, NO GPU here except the orchestrator-run --identity-checks.

Protocol (FROZEN): research/design_notes/paqc_ALR_stageA_protocol_2026-07-17.md — §Architecture (suffix-only
LoRA rank-16 on q_proj+o_proj, active ONLY for positions >= ctx_end; document-side K/V + vision tower frozen),
§Identity checks (5, ALL must pass before ANY training), §Data (MP-DocVQA + DUDE, provenance manifest doc-id +
OCR-MinHash vs LongDocURL + MMLongBench eval docs).

ADDITIVE ONLY: imports the FROZEN scripts/paqc_spike.py + paqb_prep.py primitives read-only; never mutates the
frozen scoring path. Sealed pin research/paqb_fresh_pin.json NEVER read.

── ADAPTER DESIGN: manual position-gated LoRA (NOT peft) ────────────────────────────────────────────────────
peft 0.19.1's LoraLayer applies the delta to EVERY token of every forward call of the wrapped Linear — it has
only call-level enable/disable (a caller-discipline guarantee, not one keyed on ctx_end). Here the gate is
STRUCTURAL: a forward pre-hook on the top model reads (past_key_values.get_seq_length(), input length) at call
entry, so every token's GLOBAL flat index is known and the LoRA delta is multiplied by (index >= ctx_end).
  * The document prefill (cache empty, positions [0, ctx_end)) => gate all-False => the delta branch is
    SKIPPED ENTIRELY — the prefill can never activate the adapter, whatever the caller does.
  * A call the pre-hook did not see (gate is cleared by a model post-hook after every tracked call) FAILS
    CLOSED: adapter off + fail_closed_count += 1 (strict mode raises instead).
  * q_proj/o_proj deltas at suffix positions cannot write into document positions under causal attention, and
    the document positions' residual stream is delta-free by the gate => the retained document K/V cache is
    byte-identical with the adapter installed/active/stepped (checks iv+v prove it).
  * B is ZERO-INIT (standard LoRA) => adapter-ON-at-init is an exact identity (check ii). A,B in fp32;
    the delta is cast back to the base dtype (bf16) at add time. alpha/r = 32/16 = 2.0; dropout 0.05
    (train-mode only; this module is .eval() by default).
  * LIMITATION (Phase-2 note): the gate is per-call, shared across the batch => batches must be B=1 or
    share (start, ctx_end). The mini screen trains per-sample (variable doc lengths), so this is fine.

── CACHE DISCIPLINE (the prior pollution bug) ───────────────────────────────────────────────────────────────
transformers 5.x DynamicCache is mutated IN PLACE by every forward that receives it (even use_cache=False),
so query qi would see q<i's suffix KV without per-query cropping. Mirror of the paq.py/eval_o13_arms.py fix:
`past.crop(ctx_end)` after EVERY preview/decode/teacher-forced forward. The frozen spike's restricted_decode /
preview_tok_scores already crop internally; the new teacher-forced training forward here crops explicitly.
DynamicCache internals (transformers 5.5.4): `past.layers[i].keys/.values`; _cache_kv_list() also supports the
legacy key_cache/value_cache layout.

USAGE (cwd is forced to the repo root):
  --selftest          CPU. Position-gating logic on toy tensors + real-DynamicCache crop semantics +
                      provenance MinHash units. MUST pass before the orchestrator runs anything on GPU.
  --identity-checks   GPU — ORCHESTRATOR ONLY (owns .haste_gpu.lock; this script never creates/removes it).
                      The 10 protocol-v2 checks on the SMALLEST-context confirm-pin docs: [--docs-per-cell 1]
                      [--limit-docs N] [--max-new 32] [--r 0.05] [--target-tokens N (OOM valve: shrink context)].
                      Byte-hash cache comparison (no GPU clone), sequential forwards + empty_cache, per-check
                      OOM guard. Writes research/paq_alr/paqc_alr_identity.json + a PASS/FAIL/OOM summary.
  --provenance        CPU. Build research/paq_alr/provenance_manifest.json: doc-id + pHash (reuses the frozen
                      research/paqb_bench_phash.json reference) + OCR-MinHash (tesseract; datasketch MinHash,
                      128 perms, word-4-shingles) for every training-side doc (local MP-DocVQA val + the
                      FETCHED DUDE / MP-DocVQA-train corpora under data/paq_alr when complete) vs ALL 531
                      eval docs. [--workers N] [--skip-longdocurl-ocr] [--limit-docs N]
                      [--include-partial-fetched]. Resumable (page-level caches).
  --data-scan         CPU. Report local availability of MP-DocVQA / DUDE / eval assets + blockers.
"""
from __future__ import annotations

import argparse
import ast
import collections
import contextlib
import glob
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn

_SCRIPTS = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_SCRIPTS)
sys.path.insert(0, _SCRIPTS)

ALR_DIR = "research/paq_alr"
CACHE_DIR = f"{ALR_DIR}/cache"
OUT_IDENTITY = f"{ALR_DIR}/paqc_alr_identity.json"
OUT_PROV = f"{ALR_DIR}/provenance_manifest.json"

LORA_RANK, LORA_ALPHA, LORA_DROPOUT = 16, 32, 0.05          # protocol §Hyperparameters (mini screen)
MINHASH_PERMS = 128
MINHASH_SEED = 1
SHINGLE_W = 4                                                # word 4-shingles over normalized OCR text
# PER-PAGE matching (mirrors the frozen pHash channel's min-per-page-Hamming semantics): doc-level Jaccard is
# miscalibrated for asymmetric lengths (a 3-page training doc fully CONTAINED in an 86-page eval doc has
# J ~= 0.03 and would never fire) — pages are comparable units, so page-vs-page Jaccard is threshold-stable.
MINHASH_DROP_T = 0.50                                        # any train-page vs eval-page est-J >= this -> drop doc
MINHASH_REVIEW_T = 0.30                                      # report-only band (surfaced, not dropped)
SHINGLE_DROP_T = 0.80                                        # exact shingle-containment >= this -> drop doc
SHINGLE_REVIEW_T = 0.50                                      # report-only band
MIN_PAGE_WORDS = 15                                          # blank/image-only pages excluded (degenerate sigs
                                                             # would spuriously match each other)
OCR_MAX_W = 1600                                             # downscale abnormally wide renders before tesseract

MPDOCVQA_VAL_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--lmms-lab--MP-DocVQA/snapshots/*/data/val-*.parquet")
MMLD_TEXT_GLOB = "data/mmlongbench/mmlb_data/documentQA/text_mmlongdoc_K*.jsonl"
LONGDOCURL_IMG_ROOT = "data/mmlongbench/mmlb_image/longdocurl"
BENCH_PHASH = "research/paqb_bench_phash.json"               # frozen pHash/dHash reference (531 docs, 40442 pages)
PAQB_EXT_DEV_PIN = "research/paqb_ext_dev_pin.json"          # 400 MP-DocVQA docs already used as PAQ-B selection dev

# ── FETCHED long-doc corpora (scripts/paqc_alr_fetch.py → data/paq_alr; AHS-uni no-auth HF mirrors) ──
# Corpus schema {document_id, page_number, image}; page_number == the ORIGINAL 0-based doc page number (== the
# lmms _pN suffix; verified in data/paq_alr/sample_verification.json). QA schema: {id, question{id,text,..},
# document{id,count_pages,..}, evidence{pages,tags,..}, answer{type,variants,..}}; evidence.pages are original
# doc page numbers; a DUDE evidence tag (name=inferred, target='pages') marks "no official evidence pages —
# all doc pages substituted" (9,527/21,254 answerable train rows) → those queries carry NO real gold page.
ALR_FETCH_ROOT = "data/paq_alr"
FETCHED_SOURCES = {
    "dude": {"corpus_glob": f"{ALR_FETCH_ROOT}/dude_corpus/data/train-*.parquet",
             "qa": {"train": f"{ALR_FETCH_ROOT}/dude_qa/data/train-00000-of-00001.parquet",
                    "val": f"{ALR_FETCH_ROOT}/dude_qa/data/val-00000-of-00001.parquet"},
             "ocr_cache": "dude_pages.jsonl"},
    # mpdocvqa-qa val == the 927 local lmms val docs (already covered by the base provenance pass) → train only
    "mpdocvqa_train": {"corpus_glob": f"{ALR_FETCH_ROOT}/mpdocvqa_corpus/data/train-*.parquet",
                       "qa": {"train": f"{ALR_FETCH_ROOT}/mpdocvqa_qa/data/train-00000-of-00001.parquet"},
                       "ocr_cache": "mpdocvqa_train_pages.jsonl"},
}
DUDE_LINEAGE_CSV = f"{ALR_FETCH_ROOT}/dude_meta/licenses_metadata_datalineage.csv"


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 1. SUFFIX-ONLY POSITION-GATED LoRA
# ════════════════════════════════════════════════════════════════════════════════════════════════

def gate_vector(start: int, length: int, ctx_end: int) -> List[bool]:
    """PURE. This call's tokens occupy GLOBAL flat indices [start, start+length) (start = cached KV length at
    call entry, 0 when no cache). True where index >= ctx_end (suffix: question preview + answer decode);
    False on the document side. CPU-selftested."""
    return [(start + i) >= ctx_end for i in range(length)]


_TARGET_PAT = re.compile(r"(?:layers|h)\.(\d+)\.(?:self_attn|attn)\.(q_proj|o_proj)$")


def find_target_linears(model: nn.Module) -> List[Tuple[str, nn.Module]]:
    """(name, module) for every TEXT-decoder self_attn q_proj/o_proj in (layer, name) order. The vision tower
    is excluded by name (matches paq._find_decoder_attn's convention). Works for Qwen3-VL
    (`...language_model.layers.<i>.self_attn.<q|o>_proj`) and the toy CPU model."""
    out = []
    for name, mod in model.named_modules():
        m = _TARGET_PAT.search(name)
        if m and "visual" not in name and "vision" not in name:
            out.append((int(m.group(1)), m.group(2), name, mod))
    out.sort(key=lambda t: (t[0], t[1]))
    assert out, "no q_proj/o_proj decoder targets found — check the model structure"
    return [(n, mod) for _, _, n, mod in out]


class SuffixLoRA(nn.Module):
    """Manual rank-r LoRA on every text-decoder q_proj+o_proj, position-gated to global indices >= ctx_end.

    Structural guarantees (see module docstring):
      * gate derived from the cache length at call entry (pre-hook) — prefill can never activate it;
      * gate cleared after every tracked call (post-hook) — untracked calls FAIL CLOSED (or raise, strict);
      * B zero-init => exact identity at init; delta skipped entirely when the gate is all-False;
      * base model params are frozen at attach() (requires_grad False); only A/B train.
    """

    def __init__(self, model: nn.Module, rank: int = LORA_RANK, alpha: int = LORA_ALPHA,
                 dropout: float = LORA_DROPOUT, param_dtype=torch.float32, strict: bool = True):
        super().__init__()
        self.rank, self.alpha, self.scaling = rank, alpha, alpha / rank
        self.dropout_p = float(dropout)
        self.strict = strict
        self.ctx_end: Optional[int] = None
        self.enabled = False
        self.fail_closed_count = 0
        self._gate: Optional[torch.Tensor] = None            # bool (S,) for the CURRENT tracked call
        self._model_ref = [model]                            # list-wrapped: NOT a registered submodule
        self._targets = find_target_linears(model)
        self.A = nn.ParameterDict(); self.B = nn.ParameterDict()
        for name, lin in self._targets:
            in_f = getattr(lin, "in_features", None) or lin.weight.shape[1]
            out_f = getattr(lin, "out_features", None) or lin.weight.shape[0]
            key = name.replace(".", "__")
            a = nn.Parameter(torch.empty(rank, in_f, dtype=param_dtype))
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.A[key] = a
            self.B[key] = nn.Parameter(torch.zeros(out_f, rank, dtype=param_dtype))   # ZERO-INIT => identity
        try:
            self.to(next(model.parameters()).device)
        except StopIteration:
            pass
        self._handles: list = []
        self.eval()                                          # dropout only under explicit .train()

    # ── lifecycle ──
    def attach(self) -> "SuffixLoRA":
        model = self._model_ref[0]
        for p in model.parameters():
            p.requires_grad_(False)                          # document tower + vision tower + all base FROZEN
        self._handles.append(model.register_forward_pre_hook(self._pre_call, with_kwargs=True))
        self._handles.append(model.register_forward_hook(self._post_call))
        for name, lin in self._targets:
            self._handles.append(lin.register_forward_hook(self._mk_delta_hook(name)))
        return self

    def detach_hooks(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._gate = None

    # ── call tracking (the ctx_end key) ──
    def _pre_call(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if ids is None and args and torch.is_tensor(args[0]):
            ids = args[0]
        x = ids if ids is not None else kwargs.get("inputs_embeds")
        past = kwargs.get("past_key_values")
        if x is None or self.ctx_end is None:
            self._gate = None                                # unknown call context -> fail closed downstream
            return
        start = int(past.get_seq_length()) if past is not None else 0
        S = int(x.shape[1])
        dev = next(iter(self.A.values())).device
        self._gate = (torch.arange(start, start + S, device=dev) >= int(self.ctx_end))

    def _post_call(self, module, args, out):
        self._gate = None                                    # stale gates must never leak into the next call

    # ── the delta ──
    def _mk_delta_hook(self, name: str):
        key = name.replace(".", "__")

        def hook(mod, inp, out):
            if not self.enabled:
                return None                                  # None => keep the module's own output verbatim
            g = self._gate
            x = inp[0]
            if g is None or g.numel() != x.shape[-2]:
                self.fail_closed_count += 1
                if self.strict:
                    raise RuntimeError(
                        f"SuffixLoRA[{name}]: enabled but call is untracked/mismatched "
                        f"(gate={'None' if g is None else int(g.numel())}, S={int(x.shape[-2])}) — "
                        f"fail-closed would silently drop the adapter; fix the call path.")
                return None
            if not bool(g.any()):
                return None                                  # pure document-side call: structurally inactive
            A = self.A[key]; B = self.B[key]
            h = x.to(A.dtype)
            if self.training and self.dropout_p > 0:
                h = torch.nn.functional.dropout(h, self.dropout_p)
            delta = (h @ A.t()) @ B.t() * self.scaling       # (..., S, out_f), fp32
            gate = g.to(device=delta.device, dtype=delta.dtype).view(*([1] * (x.dim() - 2)), -1, 1)
            return out + (delta * gate).to(out.dtype)

        return hook

    # ── weights ──
    def zero_(self):
        with torch.no_grad():
            for b in self.B.values():
                b.zero_()

    def perturb(self, std: float = 0.02, seed: int = 0):
        """Force B nonzero (deterministic) so cache-independence checks exercise a genuinely ACTIVE adapter."""
        gen = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for b in self.B.values():
                b.copy_(torch.randn(b.shape, generator=gen, dtype=torch.float32).to(b.dtype) * std)

    def max_abs_B(self) -> float:
        return max(float(b.abs().max()) for b in self.B.values())

    @contextlib.contextmanager
    def active(self, ctx_end: int):
        prev = (self.enabled, self.ctx_end)
        self.enabled, self.ctx_end = True, int(ctx_end)
        try:
            yield self
        finally:
            self.enabled, self.ctx_end = prev

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters())


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 2. THE 5 IDENTITY / INVARIANCE CHECKS (GPU; orchestrator-run)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _cache_kv_list(past) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """(K, V) per layer for a DynamicCache across transformers layouts (5.x .layers[i].keys/.values;
    legacy key_cache/value_cache)."""
    if hasattr(past, "layers"):
        return [(l.keys, l.values) for l in past.layers]
    return list(zip(past.key_cache, past.value_cache))


def _snapshot_cache(past) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    return [(k.detach().clone(), v.detach().clone()) for k, v in _cache_kv_list(past)]


def _cache_diff(past, snap) -> Dict:
    """Byte-level comparison of the CURRENT cache vs a snapshot. Returns {identical, max_abs_diff, note}."""
    cur = _cache_kv_list(past)
    if len(cur) != len(snap):
        return {"identical": False, "max_abs_diff": None, "note": f"layer count {len(cur)} != {len(snap)}"}
    worst = 0.0
    for (k, v), (k0, v0) in zip(cur, snap):
        if k.shape != k0.shape or v.shape != v0.shape:
            return {"identical": False, "max_abs_diff": None,
                    "note": f"shape {tuple(k.shape)}/{tuple(v.shape)} != {tuple(k0.shape)}/{tuple(v0.shape)}"}
        worst = max(worst, float((k - k0).abs().max()), float((v - v0).abs().max()))
        if not (torch.equal(k, k0) and torch.equal(v, v0)):
            return {"identical": False, "max_abs_diff": worst, "note": "content mismatch"}
    return {"identical": True, "max_abs_diff": worst, "note": ""}


def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Raw byte view of a tensor, moved to CPU ONE tensor at a time (no full-cache GPU clone). uint8 reinterpret
    (bf16-safe); falls back to lossless fp32 bytes if the dtype cannot be viewed as uint8."""
    t = t.detach().cpu().contiguous()
    try:
        return t.view(torch.uint8).numpy().tobytes()
    except Exception:
        return t.to(torch.float32).numpy().tobytes()


def _cache_fingerprint(past, upto: Optional[int] = None) -> str:
    """blake2b byte-hash of the cache K/V (optionally only positions [0, upto) along the sequence axis =
    dim -2). Streams one layer-tensor to CPU at a time => O(one KV tensor) extra host RAM, ZERO GPU clone
    (this is the OOM fix vs the old full-GPU-clone snapshot). Two byte-identical caches => identical digest."""
    import hashlib
    h = hashlib.blake2b(digest_size=16)
    for k, v in _cache_kv_list(past):
        if upto is not None:
            k, v = k[..., :upto, :], v[..., :upto, :]
        h.update(_tensor_bytes(k))
        h.update(_tensor_bytes(v))
    return h.hexdigest()


def _smallest_docs(by_cell: Dict[str, list], per_cell: int) -> Dict[str, list]:
    """Identity holds at ANY context size, so pick the SMALLEST-context docs (fewest n_pages, then
    target_tokens) with >= 2 queries — this is the OOM fix (the first-N docs include 25-page giants)."""
    out = {}
    for c in sorted(by_cell):
        cand = [d for d in by_cell[c] if len(d.get("queries", [])) >= 2] or by_cell[c]
        out[c] = sorted(cand, key=lambda d: (d["n_pages"], d.get("target_tokens", 0)))[:per_cell]
    return out


def _tok_cmp(ref: Dict, got: Dict) -> Dict:
    """Token-identity comparison of two decode results (+ first-logit diff when both captured)."""
    a, b = ref["gen_ids"], got["gen_ids"]
    L = min(len(a), len(b))
    mism = sum(a[i] != b[i] for i in range(L)) + abs(len(a) - len(b))
    d = None
    if ref.get("first_logits") is not None and got.get("first_logits") is not None:
        d = float((ref["first_logits"] - got["first_logits"]).abs().max())
    return {"token_identical": mism == 0, "n_token_mismatch": mism,
            "n_ref": len(a), "n_got": len(b), "first_logit_maxabsdiff": d}


def _v0_pipeline(S, C1, model, proc, inputs, past, full_pos, ctx_end, runs, blocks, question,
                 eset, r, max_new):
    """One frozen-path PAQ V0 pass: v0 preview -> top-r stripe blocks -> restricted decode (crops cache)."""
    toks = S.preview_tok_scores(model, proc, past, ctx_end, full_pos, question, scorer="v0")
    sel = S.select_blocks(S.block_scores_from_tokens(toks, blocks), blocks, r)
    allowed = S.allowed_from_blocks(ctx_end, runs, blocks, sel)
    res = S.restricted_decode(model, proc, inputs, past, full_pos, ctx_end, allowed, eset,
                              max_new=max_new, capture_first_logits=True)
    return sel, allowed, res


def _tf_adapter_step(S, model, lora, inputs, past, full_pos, ctx_end, allowed_ctx, teacher_ids, lr=1e-4):
    """ONE teacher-forced adapter optimizer step over the retained doc cache (training-style forward:
    suffix ++ teacher_ids under the restricted 4D mask, CE on the teacher positions). Crops the cache back.
    Returns (loss, B_delta_norm, base_grads_clean)."""
    dev = model.device; dtype = model.dtype
    suffix_ids = inputs["input_ids"][:, ctx_end:]
    Ssz = suffix_ids.shape[1]; G = len(teacher_ids)
    tf_ids = torch.cat([suffix_ids, torch.tensor([teacher_ids], device=dev)], dim=1)
    lastpos = int(full_pos[0, 0, inputs["input_ids"].shape[1] - 1])
    gen_pos = torch.tensor([[lastpos + 1 + i for i in range(G)]], device=dev).view(1, 1, G).expand(3, 1, G)
    tf_pos = torch.cat([full_pos[:, :, ctx_end:], gen_pos], dim=-1).contiguous()
    N = Ssz + G
    allowed_t = torch.tensor(allowed_ctx, dtype=torch.bool, device=dev)
    ctxblk = allowed_t.view(1, 1, 1, ctx_end).expand(1, 1, N, ctx_end)
    causal = torch.tril(torch.ones(N, N, dtype=torch.bool, device=dev)).view(1, 1, N, N)
    mask = S._add_mask(torch.cat([ctxblk, causal], dim=-1), dtype, dev)
    opt = torch.optim.AdamW(lora.parameters(), lr=lr)
    b_before = {k: b.detach().clone() for k, b in lora.B.items()}
    with torch.enable_grad():
        out = model(input_ids=tf_ids, position_ids=tf_pos, attention_mask=mask,
                    past_key_values=past, use_cache=True)
        logits = out.logits[0, Ssz - 1: Ssz + G - 1].float()             # predict each teacher token
        loss = torch.nn.functional.cross_entropy(logits, torch.tensor(teacher_ids, device=dev))
        loss.backward()
    opt.step()
    base_grads_clean = all(p.grad is None for p in model.parameters())
    b_delta = math.fsum(float((lora.B[k] - b_before[k]).norm()) for k in lora.B.keys())
    del out, logits
    past.crop(ctx_end)                                                   # the pollution-bug discipline
    return float(loss), b_delta, base_grads_clean


_OOM = getattr(torch.cuda, "OutOfMemoryError", RuntimeError)


def _is_oom(e: Exception) -> bool:
    return isinstance(e, _OOM) or ("out of memory" in str(e).lower())


CHECK_NAMES = {
    "01_adapter_off_eq_v0": "adapter-OFF == frozen PAQ V0 (token-identical)",
    "02_adapter_on_zero_init_identity": "adapter-ON @ zero init == identity",
    "03_full_mask_identity_with_adapter": "100%-keep identity holds with adapter",
    "04_crop_restores_doc_cache": "crop restores document cache byte-exactly",
    "05_optimizer_step_cache_invariant": "optimizer step leaves doc K/V byte-identical",
    "06_cross_query_order_invariance": "query output invariant to preceding-query order (+cache byte-stable)",
    "07_per_query_reset_bit_identity": "same query re-run on same cache is bit-identical",
    "08_no_prefix_write_byte_hash": "no KV write at positions < ctx_end (byte-hash after every decode)",
    "09_position_mrope_consistency": "suffix M-RoPE invariant to query length/order except the extension",
    "10_adapter_state_isolation": "inference/eval mode, dropout off, no state carried between queries",
}


def identity_checks(docs_per_cell: int = 1, max_new: int = 32, r: float = 0.05,
                    limit_docs: Optional[int] = None, target_tokens: Optional[int] = None,
                    out_path: str = OUT_IDENTITY) -> Dict:
    """The 10 protocol-v2 identity/invariance checks on confirm-pin docs. ALL must PASS before any training
    (cheapest falsification of the whole lane). ORCHESTRATOR-run: never creates/removes .haste_gpu.lock.

    OOM FIX (coordinator): (a) run on the SMALLEST-context docs — identity is size-independent; (b) compare
    caches by CPU-streamed BYTE-HASH (_cache_fingerprint), NEVER a full GPU clone (the old 2x-cache snapshot
    was the OOM); (c) run each check sequentially with torch.cuda.empty_cache() between and hold only ONE
    full-context decode state at a time; (d) each check is guarded — an OOM in one check is recorded as OOM,
    not a crash of the whole run."""
    import paqc_spike as S
    import c1_selector as C1
    if not os.path.exists(".haste_gpu.lock"):
        print("[note] .haste_gpu.lock absent — orchestrator owns GPU locking; this script does not touch it.")
    model, proc = S.load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = S.eos_ids(model)
    pin = json.load(open(S.CONFIRM_PIN))
    by_cell = collections.defaultdict(list)
    for d in pin["docs"]:
        by_cell[d["cell"]].append(d)
    picked = _smallest_docs(by_cell, docs_per_cell)                          # smallest-context, >=2 queries
    docs = sorted(((c, d) for c in sorted(picked) for d in picked[c]),
                  key=lambda cd: (cd[1]["n_pages"], cd[1].get("target_tokens", 0)))
    if limit_docs is not None:
        docs = docs[:limit_docs]
    print(f"[identity] docs (smallest-context first): "
          f"{[(c, d['doc_name'][:12], d['n_pages']) for c, d in docs]}", flush=True)
    rows: List[Dict] = []

    for cell, doc in docs:
        q0 = doc["queries"][0]
        q1 = doc["queries"][1] if len(doc["queries"]) > 1 else None
        meta = {"cell": cell, "doc": doc["doc_name"], "qid": q0["id"], "n_pages": doc["n_pages"]}
        t0 = time.time()

        def guard(name: str, fn):
            try:
                res = fn()
            except Exception as e:                                          # noqa: BLE001 (per-check isolation)
                torch.cuda.empty_cache()
                oom = _is_oom(e)
                res = {"pass": False, "oom": oom, "error": (str(e) if oom else repr(e))[:240]}
            torch.cuda.empty_cache()
            rows.append({**meta, "check": name, **res})
            return res

        # ── shared prefill (guarded: if the doc itself won't fit, mark ALL 10 OOM and move on) ──
        try:
            tgt = target_tokens or doc["target_tokens"]                    # orchestrator OOM valve: shrink context
            item0 = S._item_for_query(doc, q0)
            inputs0, _ = S.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), tgt)
            ids0 = inputs0["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids0, img_tok)
            ctx_end = runs[-1][1]
            blocks = S.stripe_blocks(runs, S.BLOCK)
            fp0_q0 = S.full_positions(model, inputs0, img_tok)
            inputs1 = fp1 = None
            if q1 is not None:
                item1 = S._item_for_query(doc, q1)
                inputs1, _ = S.build_full_inputs(proc, model, item1, list(range(doc["n_pages"])), tgt)
                assert inputs1["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "context prefix not q-stable"
                fp1 = S.full_positions(model, inputs1, img_tok)
            past = S.prefill_context(model, inputs0, fp0_q0, ctx_end)
            fp_prefill = _cache_fingerprint(past)                           # CPU byte-hash reference (no GPU clone)
            # frozen-path references (adapter NOT yet attached)
            sel_ref, allowed_ref, ref_masked = _v0_pipeline(S, C1, model, proc, inputs0, past, fp0_q0,
                                                            ctx_end, runs, blocks, q0["question"], eset, r, max_new)
            ref_full = S.restricted_decode(model, proc, inputs0, past, fp0_q0, ctx_end, [True] * ctx_end,
                                           eset, max_new=max_new, capture_first_logits=True)
            torch.cuda.empty_cache()
            lora = SuffixLoRA(model).attach()
            lora.ctx_end = ctx_end
            meta["ctx_end"] = ctx_end; meta["T"] = inputs0["input_ids"].shape[1]
        except Exception as e:                                              # noqa: BLE001
            for name in CHECK_NAMES:
                rows.append({**meta, "check": name, "pass": False, "oom": _is_oom(e),
                             "error": ("prefill: " + (str(e) if _is_oom(e) else repr(e)))[:240]})
            torch.cuda.empty_cache()
            print(f"  [identity] {cell}/{doc['doc_name'][:14]:14s} PREFILL-FAIL "
                  f"({'OOM' if _is_oom(e) else 'ERR'}) ({time.time() - t0:.0f}s)", flush=True)
            continue

        def dec_full(inp, fp, cap=False):
            return S.restricted_decode(model, proc, inp, past, fp, ctx_end, [True] * ctx_end, eset,
                                       max_new=max_new, capture_first_logits=cap)

        try:
            # (1) adapter machinery installed but OFF == frozen PAQ V0, token-identical
            def c01():
                lora.enabled = False
                sel, _a, got = _v0_pipeline(S, C1, model, proc, inputs0, past, fp0_q0, ctx_end, runs, blocks,
                                            q0["question"], eset, r, max_new)
                d = _tok_cmp(ref_masked, got); d["selection_identical"] = (sel == sel_ref)
                d["pass"] = d["token_identical"] and d["selection_identical"]; return d
            guard("01_adapter_off_eq_v0", c01)

            # (2) adapter ON at ZERO init == identity
            def c02():
                lora.enabled = True; lora.zero_()
                sel, _a, got = _v0_pipeline(S, C1, model, proc, inputs0, past, fp0_q0, ctx_end, runs, blocks,
                                            q0["question"], eset, r, max_new)
                d = _tok_cmp(ref_masked, got); d["selection_identical"] = (sel == sel_ref)
                d["pass"] = d["token_identical"] and d["selection_identical"]; return d
            guard("02_adapter_on_zero_init_identity", c02)

            # (3) 100%-keep (full mask) identity with the adapter (zero init)
            def c03():
                lora.enabled = True; lora.zero_()
                d = _tok_cmp(ref_full, dec_full(inputs0, fp0_q0, cap=True)); d["pass"] = d["token_identical"]; return d
            guard("03_full_mask_identity_with_adapter", c03)

            # (4) crop restores the reusable document cache exactly — with a genuinely ACTIVE adapter
            def c04():
                lora.enabled = True; lora.perturb(std=0.02, seed=0)
                _s, _a, _g = _v0_pipeline(S, C1, model, proc, inputs0, past, fp0_q0, ctx_end, runs, blocks,
                                          q0["question"], eset, r, max_new)
                d = {"cache_byte_identical": _cache_fingerprint(past) == fp_prefill,
                     "adapter_max_abs_B": lora.max_abs_B()}
                lora.enabled = False                                        # functional reuse: OFF re-decode == ref
                _s, _a, refun = _v0_pipeline(S, C1, model, proc, inputs0, past, fp0_q0, ctx_end, runs, blocks,
                                             q0["question"], eset, r, max_new)
                d["post_crop_redecode_identical"] = _tok_cmp(ref_masked, refun)["token_identical"]
                d["pass"] = d["cache_byte_identical"] and d["post_crop_redecode_identical"]; return d
            guard("04_crop_restores_doc_cache", c04)

            # (5) an optimizer step on the adapter does NOT alter the cached document K/V
            def c05():
                lora.enabled = True; lora.zero_()
                loss, b_delta, base_clean = _tf_adapter_step(S, model, lora, inputs0, past, fp0_q0, ctx_end,
                                                             allowed_ref, ref_masked["gen_ids"])
                d = {"cache_byte_identical": _cache_fingerprint(past) == fp_prefill,
                     "train_loss": round(loss, 4), "B_update_norm": round(b_delta, 6),
                     "step_effective": b_delta > 0, "base_grads_clean": base_clean,
                     "fail_closed_count": lora.fail_closed_count}
                d["pass"] = d["cache_byte_identical"] and d["step_effective"] and base_clean; return d
            guard("05_optimizer_step_cache_invariant", c05)

            # (6) cross-query ORDER invariance: q's output is independent of what queries ran before it
            #     (the DynamicCache in-place-mutation / cross-query-contamination failure mode), + cache byte-stable
            def c06():
                if q1 is None:
                    return {"pass": False, "skipped": "doc has < 2 queries"}
                lora.enabled = True; lora.perturb(std=0.02, seed=1)         # fixed active adapter for the whole check
                g0a = dec_full(inputs0, fp0_q0, cap=True); g1a = dec_full(inputs1, fp1, cap=True)
                g1b = dec_full(inputs1, fp1, cap=True); g0b = dec_full(inputs0, fp0_q0, cap=True)
                q0_inv = _tok_cmp(g0a, g0b); q1_inv = _tok_cmp(g1a, g1b)
                d = {"q0_order_invariant": q0_inv["token_identical"] and (q0_inv["first_logit_maxabsdiff"] == 0.0),
                     "q1_order_invariant": q1_inv["token_identical"] and (q1_inv["first_logit_maxabsdiff"] == 0.0),
                     "cache_byte_identical": _cache_fingerprint(past) == fp_prefill,
                     "q0_first_logit_absdiff": q0_inv["first_logit_maxabsdiff"],
                     "q1_first_logit_absdiff": q1_inv["first_logit_maxabsdiff"]}
                d["pass"] = d["q0_order_invariant"] and d["q1_order_invariant"] and d["cache_byte_identical"]; return d
            guard("06_cross_query_order_invariance", c06)

            # (7) per-query RESET bit-identity: same query, same prefilled cache, repeated -> bit-identical
            def c07():
                lora.enabled = True; lora.perturb(std=0.02, seed=2)
                a = dec_full(inputs0, fp0_q0, cap=True); b = dec_full(inputs0, fp0_q0, cap=True)
                cmp = _tok_cmp(a, b)
                d = {"token_identical": cmp["token_identical"], "first_logit_absdiff": cmp["first_logit_maxabsdiff"],
                     "cache_byte_identical": _cache_fingerprint(past) == fp_prefill}
                d["pass"] = cmp["token_identical"] and cmp["first_logit_maxabsdiff"] == 0.0 and d["cache_byte_identical"]
                return d
            guard("07_per_query_reset_bit_identity", c07)

            # (8) NO-prefix-write: after EVERY decode+crop, ALL KV at positions < ctx_end are byte-unchanged
            def c08():
                lora.enabled = True; lora.perturb(std=0.02, seed=3)
                pref0 = _cache_fingerprint(past, upto=ctx_end)
                checks = []
                # three DISTINCT decodes: q0 masked, q0 full, q1 full (if present)
                _s, _a, _g = _v0_pipeline(S, C1, model, proc, inputs0, past, fp0_q0, ctx_end, runs, blocks,
                                          q0["question"], eset, r, max_new)
                checks.append(_cache_fingerprint(past, upto=ctx_end) == pref0)
                dec_full(inputs0, fp0_q0)
                checks.append(_cache_fingerprint(past, upto=ctx_end) == pref0)
                if q1 is not None:
                    dec_full(inputs1, fp1)
                    checks.append(_cache_fingerprint(past, upto=ctx_end) == pref0)
                d = {"n_decodes_checked": len(checks), "all_prefix_stable": all(checks),
                     "prefix_hash_matches_prefill": pref0 == fp_prefill}
                d["pass"] = all(checks); return d
            guard("08_no_prefix_write_byte_hash", c08)

            # (9) position / M-RoPE consistency for suffix tokens (invariant to query length/order except the
            #     intended extension). Pure position-tensor check; no decode.
            def c09():
                if q1 is None:
                    return {"pass": False, "skipped": "doc has < 2 queries"}
                doc_pos_identical = bool(torch.equal(fp0_q0[:, :, :ctx_end], fp1[:, :, :ctx_end]))
                base0 = fp0_q0[:, :, ctx_end]; base1 = fp1[:, :, ctx_end]
                base_identical = bool(torch.equal(base0, base1))
                Sq0 = fp0_q0.shape[-1] - ctx_end
                suf0 = fp0_q0[:, 0, ctx_end:]                               # (3, Sq0)
                step_ok = bool(torch.equal(suf0, base0.view(3, 1) + torch.arange(Sq0, device=suf0.device)))
                dims_equal = bool(torch.equal(suf0[0], suf0[1]) and torch.equal(suf0[1], suf0[2]))  # text: t==h==w
                d = {"doc_positions_identical": doc_pos_identical, "suffix_base_identical": base_identical,
                     "suffix_monotonic_plus1": step_ok, "suffix_mrope_dims_equal": dims_equal}
                d["pass"] = doc_pos_identical and base_identical and step_ok and dims_equal; return d
            guard("09_position_mrope_consistency", c09)

            # (10) adapter-state isolation: inference/eval mode, dropout off, gate cleared between calls, strict
            def c10():
                lora.enabled = True; lora.perturb(std=0.02, seed=4)
                fc_before = lora.fail_closed_count
                training_flag = lora.training                              # must be eval (dropout inactive)
                dec_full(inputs0, fp0_q0)
                gate_cleared = lora._gate is None                          # post-hook clears it -> no carry-over
                fc_tracked = (lora.fail_closed_count == fc_before)         # a tracked decode never fails closed
                if q1 is not None:
                    dec_full(inputs1, fp1)
                    gate_cleared = gate_cleared and lora._gate is None
                d = {"eval_mode_dropout_off": (not training_flag), "gate_cleared_between_queries": gate_cleared,
                     "no_fail_closed_on_tracked": fc_tracked, "strict": lora.strict}
                d["pass"] = (not training_flag) and gate_cleared and fc_tracked and lora.strict; return d
            guard("10_adapter_state_isolation", c10)
        finally:
            lora.detach_hooks()
            del lora, past
            torch.cuda.empty_cache()
        last = [x for x in rows if x["doc"] == doc["doc_name"]][-len(CHECK_NAMES):]
        tag = "|".join("PASS" if x["pass"] else ("OOM" if x.get("oom") else "FAIL") for x in last)
        print(f"  [identity] {cell}/{doc['doc_name'][:14]:14s} ctx={ctx_end} {tag} "
              f"({time.time() - t0:.0f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    by_check = collections.defaultdict(list)
    for x in rows:
        by_check[x["check"]].append(x)
    summary = {}
    for ck in sorted(by_check):
        xs = by_check[ck]
        summary[ck] = {"pass": all(x["pass"] for x in xs), "n_pass": sum(x["pass"] for x in xs),
                       "n": len(xs), "n_oom": sum(1 for x in xs if x.get("oom"))}
    verdict = "PASS" if summary and all(s["pass"] for s in summary.values()) else "FAIL"
    out = {"verdict": verdict, "summary": summary, "rows": rows,
           "meta": {"docs_per_cell": docs_per_cell, "max_new": max_new, "r": r, "limit_docs": limit_docs,
                    "target_tokens_override": target_tokens, "n_docs": len(docs),
                    "rank": LORA_RANK, "alpha": LORA_ALPHA,
                    "targets": "q_proj+o_proj (text decoder only)",
                    "note": "PASS on ALL TEN is the protocol-v2 precondition for ANY training; FAIL/OOM => "
                            "suffix-only-cache-independence premise unproven => STOP, do not train."}}
    os.makedirs(ALR_DIR, exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=2)
    print("=" * 100)
    for ck in sorted(summary):
        s = summary[ck]
        st = "PASS" if s["pass"] else ("OOM" if s["n_oom"] == s["n"] else "FAIL")
        print(f"  CHECK {ck.split('_')[0]} {st:4s} ({s['n_pass']}/{s['n']}"
              f"{', ' + str(s['n_oom']) + ' OOM' if s['n_oom'] else ''})  {CHECK_NAMES.get(ck, ck)}")
    print(f"PAQ-ALR IDENTITY VERDICT: {verdict}   [written] {out_path}")
    print("=" * 100)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 3. CPU SELFTEST — position gating on toy tensors + real DynamicCache crop + provenance units
# ════════════════════════════════════════════════════════════════════════════════════════════════

class _ToyAttn(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)            # must NOT be adapted
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.o_proj(torch.tanh(self.q_proj(x)) + 0.1 * self.k_proj(x))


class _ToyLayer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.self_attn = _ToyAttn(d)

    def forward(self, x):
        return x + self.self_attn(x)


class _ToyModel(nn.Module):
    """Position-wise toy 'decoder' with real-looking module paths (layers.<i>.self_attn.q_proj) + a decoy
    `visual` branch that MUST be excluded. Its forward signature mirrors the HF call convention so the actual
    pre/post hooks (cache-length gate derivation) are exercised on CPU."""
    def __init__(self, d=16, n=3):
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(d) for _ in range(n)])
        self.visual = nn.Module()
        self.visual.layers = nn.ModuleList([_ToyLayer(d)])

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, **kw):
        x = inputs_embeds
        for l in self.layers:
            x = l(x)
        return x


class _FakeCache:
    def __init__(self, n):
        self.n = n

    def get_seq_length(self):
        return self.n


def selftest():
    torch.manual_seed(0)
    # ── gate_vector (pure) ──
    assert gate_vector(0, 6, 4) == [False] * 4 + [True] * 2          # mixed call straddling ctx_end
    assert gate_vector(0, 4, 4) == [False] * 4                       # document prefill: NEVER active
    assert gate_vector(4, 3, 4) == [True] * 3                        # question/answer suffix
    assert gate_vector(9, 1, 4) == [True]                            # single decode step
    assert gate_vector(0, 3, 0) == [True] * 3                        # degenerate ctx_end=0
    # ── target discovery: q/o only, layer order, visual excluded ──
    d, CE = 16, 4
    toy = _ToyModel(d=d, n=3)
    tgts = find_target_linears(toy)
    assert len(tgts) == 6 and all(n.split(".")[-1] in ("q_proj", "o_proj") for n, _ in tgts), tgts
    assert not any("visual" in n for n, _ in tgts)
    assert not any("k_proj" in n for n, _ in tgts)
    # ── attach; frozen base; zero-init identity through the REAL hook path ──
    x8 = torch.randn(1, 8, d)
    base8 = toy(inputs_embeds=x8).detach().clone()
    lora = SuffixLoRA(toy, rank=4, alpha=8, dropout=0.0).attach()
    assert all(not p.requires_grad for p in toy.parameters())
    assert lora.n_trainable() == 6 * 2 * 4 * d
    lora.enabled, lora.ctx_end = True, CE
    out = toy(inputs_embeds=x8)                                       # zero-init B -> exact identity
    assert torch.equal(out, base8), "zero-init adapter must be an exact identity"
    # ── perturbed adapter: positions < ctx_end NEVER see LoRA; >= ctx_end DO ──
    lora.perturb(std=0.05, seed=0)
    out = toy(inputs_embeds=x8)                                       # past=None -> start=0 -> mixed gate
    assert torch.equal(out[:, :CE], base8[:, :CE]), "document-side rows must be byte-identical"
    assert (out[:, CE:] - base8[:, CE:]).abs().max() > 1e-6, "suffix rows must actually change"
    # prefill-style call (cache empty, S=ctx_end): structurally inactive
    out_pre = toy(inputs_embeds=x8[:, :CE], past_key_values=_FakeCache(0))
    assert torch.equal(out_pre, base8[:, :CE])
    # suffix-style call (cache holds the doc): fully active; single decode step too
    xs = torch.randn(1, 3, d)
    lora.enabled = False
    base_s = toy(inputs_embeds=xs, past_key_values=_FakeCache(CE)).detach().clone()
    lora.enabled = True
    out_s = toy(inputs_embeds=xs, past_key_values=_FakeCache(CE))
    assert (out_s - base_s).abs().max() > 1e-6
    out_1 = toy(inputs_embeds=xs[:, :1], past_key_values=_FakeCache(9))
    assert (out_1 - base_s[:, :1]).abs().max() > 1e-6
    # ── fail-closed: gate cleared after each tracked call; untracked direct call -> off + counter (or raise) ──
    assert lora._gate is None, "post-hook must clear the gate"
    lora.strict = False
    n0 = lora.fail_closed_count
    y = toy.layers[0].self_attn.q_proj(x8[0])                         # untracked call
    assert torch.equal(y, x8[0] @ toy.layers[0].self_attn.q_proj.weight.t())
    assert lora.fail_closed_count == n0 + 1
    lora.strict = True
    try:
        toy.layers[0].self_attn.q_proj(x8[0]); raise AssertionError("strict mode must raise on untracked call")
    except RuntimeError:
        pass
    # gate-length mismatch is also fail-closed
    lora.strict = False; lora._gate = torch.tensor([True] * 5)
    n0 = lora.fail_closed_count
    _ = toy.layers[0].self_attn.q_proj(x8[0])
    assert lora.fail_closed_count == n0 + 1
    lora._gate = None
    # ── gradients: flow to A/B from suffix rows ONLY; never to the frozen base ──
    lora.enabled, lora.strict = True, True
    out = toy(inputs_embeds=x8)
    out[:, CE:].sum().backward()
    assert all(b.grad is not None and float(b.grad.abs().sum()) > 0 for b in lora.B.values())
    assert all(p.grad is None for p in toy.parameters())
    for p in lora.parameters():
        p.grad = None
    out = toy(inputs_embeds=x8)
    out[:, :CE].sum().backward()                                      # doc-side loss -> ZERO adapter grads
    assert all(float(p.grad.abs().sum()) == 0.0 for p in lora.parameters() if p.grad is not None)
    # ── active() context manager restores state; detach removes hooks ──
    lora.enabled = False
    with lora.active(7):
        assert lora.enabled and lora.ctx_end == 7
    assert not lora.enabled
    lora.detach_hooks()
    lora.enabled = True
    assert torch.equal(toy(inputs_embeds=x8), base8), "detached hooks must leave the base model untouched"
    # ── REAL transformers DynamicCache: per-query crop discipline restores bytes (the pollution-bug fix) ──
    from transformers.cache_utils import DynamicCache
    c = DynamicCache()
    k0, v0 = torch.randn(1, 2, 10, 4), torch.randn(1, 2, 10, 4)
    c.update(k0.clone(), v0.clone(), 0)
    snap = _snapshot_cache(c)
    c.update(torch.randn(1, 2, 3, 4), torch.randn(1, 2, 3, 4), 0)     # in-place suffix append (q_i)
    assert c.get_seq_length() == 13 and not _cache_diff(c, snap)["identical"]
    c.crop(10)                                                        # the fix: crop BEFORE q_{i+1}
    dd = _cache_diff(c, snap)
    assert dd["identical"] and dd["max_abs_diff"] == 0.0, dd
    # ── byte-hash fingerprint (the OOM-safe cache comparison used by identity checks 4-8) ──
    c2 = DynamicCache()
    c2.update(k0.clone(), v0.clone(), 0)
    fp_ref = _cache_fingerprint(c2)
    assert _cache_fingerprint(c2) == fp_ref                           # deterministic
    pref_ref = _cache_fingerprint(c2, upto=10)
    c2.update(torch.randn(1, 2, 4, 4), torch.randn(1, 2, 4, 4), 0)    # suffix append -> full hash MUST change
    assert _cache_fingerprint(c2) != fp_ref
    assert _cache_fingerprint(c2, upto=10) == pref_ref               # ...but positions < ctx_end unchanged (check 8)
    c2.crop(10)
    assert _cache_fingerprint(c2) == fp_ref                           # crop restores the exact bytes (check 4)
    cX = DynamicCache(); kk = k0.clone(); kk[0, 0, 5, 0] += 1.0       # one perturbed element -> different digest
    cX.update(kk, v0.clone(), 0)
    assert _cache_fingerprint(cX) != fp_ref
    # ── provenance units: MinHash est-Jaccard behaves ──
    ta = "Total revenue for fiscal year 1975 was 4.2 million dollars per the annual report table on page three."
    tb = ta.replace("4.2", "9.9").replace("1975", "1976")
    tc = "Completely unrelated slide deck about neural retrieval models and evaluation benchmarks in 2026."
    sa, sb, sc = (minhash_sig(t).hashvalues for t in (ta, tb, tc))
    j_ab = float((sa == sb).mean()); j_ac = float((sa == sc).mean()); j_aa = float((sa == sa).mean())
    assert j_aa == 1.0 and j_ab > 0.35 and j_ac < 0.10, (j_aa, j_ab, j_ac)
    assert _shingles("a b c d e", 4) == {"a b c d", "b c d e"}
    assert _norm_text("  A,B..  c!! ") == "a b c"
    # ── OCR-shingle exact-containment channel: a short doc fully embedded in a long one -> containment ~1.0 ──
    long_eval = _norm_text(ta + " " + tc + " and much more boilerplate text follows here for length padding")
    ev = _shingle_hashes(long_eval)
    cont_embedded = _shingle_containment(_shingle_hashes(_norm_text(ta)), ev)
    cont_unrelated = _shingle_containment(_shingle_hashes(_norm_text(
        "an entirely different passage concerning quantum chromodynamics lattice simulations")), ev)
    assert cont_embedded > 0.9 and cont_unrelated < 0.1, (cont_embedded, cont_unrelated)
    assert _shingle_containment(set(), ev) == 0.0                     # empty train doc -> no containment
    print("paqc_alr selftest: OK (gate pure+hooks: prefill can never activate; doc rows byte-identical; "
          "suffix rows adapted; fail-closed+strict; grads adapter-only & zero from doc rows; zero-init exact "
          "identity; DynamicCache crop byte-restores; byte-hash fingerprint/prefix; MinHash + shingle-containment)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# 4. DATA AVAILABILITY + PROVENANCE (v2 MULTI-CHANNEL): (1) source-id, (2) pHash [NON-OCR perceptual],
#    (3) OCR-MinHash page-est-Jaccard, (4) OCR-shingle exact containment, (5) source metadata/title;
#    (6) vision-embedding NN is a FLAGGED GPU follow-up (needs a vision encoder — Phase 2).
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", s.lower())).strip()


def _shingles(norm: str, w: int = SHINGLE_W) -> set:
    toks = norm.split()
    if len(toks) < w:
        return {norm} if norm else set()
    return {" ".join(toks[i:i + w]) for i in range(len(toks) - w + 1)}


def _shingle_hashes(norm: str, w: int = SHINGLE_W) -> set:
    """EXACT word-w-shingle set as 64-bit blake2b hashes (compact, hashable, corpus-scalable). Distinct from
    minhash_sig: MinHash ESTIMATES symmetric Jaccard; this supports EXACT asymmetric CONTAINMENT (fraction of
    a train doc's shingles that appear verbatim anywhere in the eval corpus) — the signal that catches a short
    training doc fully embedded in a long eval doc, where symmetric Jaccard is near zero."""
    import hashlib
    return {int.from_bytes(hashlib.blake2b(sh.encode(), digest_size=8).digest(), "big")
            for sh in _shingles(norm, w)}


def _shingle_containment(train_hashes: set, eval_hashes: set) -> float:
    """Fraction of a training doc's distinct shingle-hashes that occur in the eval-corpus shingle-hash set."""
    if not train_hashes:
        return 0.0
    return len(train_hashes & eval_hashes) / len(train_hashes)


def _source_id_match_titles(train_id: str, eval_titles: set) -> Optional[str]:
    """Channel 5 (source metadata): normalized-substring match of a training doc-id against eval doc-name/title
    metadata (min len ID_MATCH_MIN_LEN). For MP-DocVQA this is mostly None (UCSF industry-doc ids carry no
    title text) — it becomes load-bearing once DUDE (which ships titles/URLs) is added."""
    import paqb_prep as PB
    nid = re.sub(r"[^a-z0-9]", "", str(train_id).lower())
    if len(nid) < PB.ID_MATCH_MIN_LEN:
        return None
    for t in eval_titles:
        nt = re.sub(r"[^a-z0-9]", "", t)
        if len(nt) >= PB.ID_MATCH_MIN_LEN and (nid in nt or nt in nid):
            return t
    return None


def minhash_sig(text: str, perms: int = MINHASH_PERMS):
    """datasketch MinHash over word-4-shingles of normalized OCR text. Word shingles + normalization keep the
    signature stable under OCR noise at the character level; 128 perms => est-Jaccard s.e. ~= 0.044."""
    from datasketch import MinHash
    m = MinHash(num_perm=perms, seed=MINHASH_SEED)
    for sh in _shingles(_norm_text(text)):
        m.update(sh.encode())
    return m


def _tesseract_bytes(jpg: bytes) -> str:
    """Single-threaded tesseract (OMP_THREAD_LIMIT=1: with N worker processes, tesseract's own OpenMP
    spin-wait threads oversubscribe the box and collapse throughput ~60x — measured). Abnormally wide
    renders are downscaled to OCR_MAX_W first (word-set overlap vs full-res ~0.96; shingle-safe)."""
    try:
        from PIL import Image
        img = Image.open(io.BytesIO(jpg))
        if img.width > OCR_MAX_W:
            img = img.resize((OCR_MAX_W, int(img.height * OCR_MAX_W / img.width)), Image.BILINEAR)
            buf = io.BytesIO()
            img.convert("RGB").save(buf, "JPEG", quality=85)
            jpg = buf.getvalue()
    except Exception:
        pass
    env = dict(os.environ, OMP_THREAD_LIMIT="1")
    r = subprocess.run(["tesseract", "stdin", "stdout"], input=jpg, capture_output=True, timeout=120, env=env)
    return r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""


def _w_train_page(task):
    """Worker: one MP-DocVQA val page from parquet-embedded JPEG bytes -> {page, doc, phash, text}."""
    page_id, doc_id, jpg = task
    import paqb_prep as PB
    from PIL import Image
    try:
        ph = PB.phash64(Image.open(io.BytesIO(jpg)))
    except Exception:
        ph = None
    return {"page": page_id, "doc": doc_id, "phash": ph, "text": _tesseract_bytes(jpg)}


def _w_bench_page(task):
    """Worker: one on-disk benchmark page -> {page: relpath, doc, text} (pHash already in the frozen index)."""
    relpath, doc_id, abspath = task
    try:
        with open(abspath, "rb") as f:
            return {"page": relpath, "doc": doc_id, "text": _tesseract_bytes(f.read())}
    except Exception:
        return {"page": relpath, "doc": doc_id, "text": ""}


def _load_cache(path: str) -> Dict[str, Dict]:
    done = {}
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                done[r["page"]] = r
            except Exception:
                continue
    return done


def _run_pool(tasks, worker, cache_path: str, workers: int, label: str) -> Dict[str, Dict]:
    """Resumable page-level worker pool: results appended to cache_path as JSONL."""
    from concurrent.futures import ProcessPoolExecutor
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    done = _load_cache(cache_path)
    todo = [t for t in tasks if t[0] not in done]
    print(f"[{label}] {len(done)} cached, {len(todo)} to do (workers={workers})", flush=True)
    if todo:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex, open(cache_path, "a") as f:
            for i, r in enumerate(ex.map(worker, todo, chunksize=8)):
                done[r["page"]] = r
                f.write(json.dumps(r) + "\n")
                f.flush()                                    # progress must be visible + crash-safe
                if (i + 1) % 500 == 0:
                    rate = (i + 1) / (time.time() - t0)
                    print(f"  [{label}] {i + 1}/{len(todo)} ({rate:.1f} pages/s, "
                          f"eta {(len(todo) - i - 1) / max(rate, 1e-9) / 60:.0f}m)", flush=True)
    return done


def _mpdocvqa_shards() -> List[str]:
    return sorted(glob.glob(MPDOCVQA_VAL_GLOB))


def _iter_mpdocvqa_pages(limit_docs: Optional[int] = None):
    """Yield (page_id, doc_id, jpeg_bytes) for every UNIQUE val page (first occurrence wins). Streams one
    parquet shard at a time (image columns are large)."""
    import pyarrow.parquet as pq
    seen, docs = set(), set()
    for f in _mpdocvqa_shards():
        t = pq.read_table(f)
        cols = t.column_names
        img_cols = sorted((c for c in cols if c.startswith("image_")),
                          key=lambda c: int(c.split("_")[1]))          # numeric: image_1..image_20
        d = t.to_pydict()
        for i in range(t.num_rows):
            doc = d["doc_id"][i]
            if limit_docs is not None and doc not in docs and len(docs) >= limit_docs:
                continue
            docs.add(doc)
            pids = ast.literal_eval(d["page_ids"][i])
            for j, pid in enumerate(pids):
                if pid in seen:
                    continue
                img = d[img_cols[j]][i] if j < len(img_cols) else None
                if img is None or img.get("bytes") is None:
                    continue
                seen.add(pid)
                yield (pid, doc, img["bytes"])
        del t, d


def fetched_available(source: str) -> bool:
    """True iff BOTH the QA parquet(s) and at least one corpus shard of a fetched source are on disk."""
    src = FETCHED_SOURCES[source]
    return (all(os.path.exists(p) for p in src["qa"].values())
            and bool(glob.glob(src["corpus_glob"])))


def fetched_corpus_complete(source: str) -> Tuple[int, int]:
    """(n_local, n_pinned) corpus shards for a fetched source, per the fetch pin (0, 0 if unpinned)."""
    pin_path = f"{ALR_FETCH_ROOT}/fetch_pin.json"
    if not os.path.exists(pin_path):
        return 0, 0
    name = {"dude": "dude_corpus", "mpdocvqa_train": "mpdocvqa_corpus"}[source]
    s = json.load(open(pin_path))["sources"].get(name)
    if not s:
        return 0, 0
    have = sum(1 for rf, size in s["files"].items()
               if os.path.exists(os.path.join(ALR_FETCH_ROOT, name, rf))
               and os.path.getsize(os.path.join(ALR_FETCH_ROOT, name, rf)) == size)
    return have, len(s["files"])


def load_fetched_qa(source: str) -> Dict[str, Dict]:
    """Answerable QA rows of a fetched source, grouped per doc:
    doc_id -> {"count_pages": int, "queries": [{qid, question, answers, gold_pages (ORIGINAL 0-based doc page
    numbers; [] when DUDE evidence was inferred-all-pages, i.e. NO real gold), evidence_inferred, split}]}."""
    import pyarrow.parquet as pq
    src = FETCHED_SOURCES[source]
    out: Dict[str, Dict] = {}
    for split, path in sorted(src["qa"].items()):
        t = pq.read_table(path, columns=["question", "document", "evidence", "answer"]).to_pydict()
        for q, doc, ev, ans in zip(t["question"], t["document"], t["evidence"], t["answer"]):
            if ans["type"] != 0:                             # answerable only (test splits: all withheld)
                continue
            variants = [str(v) for v in (ans["variants"] or []) if str(v).strip()]
            if not variants:
                continue
            inferred = any(tg["name"] == 2 and tg["target"] == "pages" for tg in (ev["tags"] or []))
            gold_pages = [] if inferred else sorted(int(p) for p in (ev["pages"] or []))
            d = out.setdefault(str(doc["id"]), {"count_pages": int(doc["count_pages"]), "queries": []})
            d["queries"].append({"qid": str(q["id"]), "question": str(q["text"]), "answers": variants,
                                 "gold_pages": gold_pages, "evidence_inferred": inferred, "split": split})
    return out


def _iter_fetched_pages(source: str, wanted_docs: set, limit_docs: Optional[int] = None):
    """Yield (page_id, doc_id, jpeg_bytes) for every page of the wanted docs from a fetched corpus.
    page_id = f"{doc}_p{page_number}" — page_number is the ORIGINAL doc page number, so the id convention
    matches the lmms _pN suffix and _page_no(). Streams row batches (single large image column)."""
    import pyarrow.parquet as pq
    seen_docs: set = set()
    for f in sorted(glob.glob(FETCHED_SOURCES[source]["corpus_glob"])):
        pf = pq.ParquetFile(f)
        for batch in pf.iter_batches(batch_size=64, columns=["document_id", "page_number", "image"]):
            d = batch.to_pydict()
            for doc, pno, img in zip(d["document_id"], d["page_number"], d["image"]):
                doc = str(doc)
                if doc not in wanted_docs:
                    continue
                if limit_docs is not None and doc not in seen_docs and len(seen_docs) >= limit_docs:
                    continue
                if img is None or img.get("bytes") is None:
                    continue
                seen_docs.add(doc)
                yield (f"{doc}_p{int(pno)}", doc, img["bytes"])


def dude_url_titles() -> Dict[str, str]:
    """doc_id (url_md5) -> normalized source-URL slug text from the DUDE datalineage CSV — the channel-5
    title metadata DUDE ships (MP-DocVQA UCSF ids carry none). Empty dict when the CSV isn't fetched."""
    if not os.path.exists(DUDE_LINEAGE_CSV):
        return {}
    import csv
    out = {}
    with open(DUDE_LINEAGE_CSV, newline="") as f:
        for row in csv.DictReader(f):
            doc = (row.get("url_md5 (filename)") or "").strip()
            slug = (row.get("url") or "").rstrip("/").rsplit("/", 1)[-1]
            if doc and slug:
                out[doc] = _norm_text(re.sub(r"[-_+]", " ", slug))
    return out


def load_mmlongdoc_page_texts() -> Dict[str, Dict[str, str]]:
    """PER-PAGE OCR text for the mmlongdoc eval cell from the LOCAL text_mmlongdoc_K*.jsonl files
    (page_text_list aligned to page_list; union over all K files; pages deduped by relpath)."""
    per_doc: Dict[str, Dict[str, str]] = {}
    for path in sorted(glob.glob(MMLD_TEXT_GLOB)):
        for line in open(path):
            r = json.loads(line)
            doc = r["doc_name"]
            for p, t in zip(r.get("page_list", []), r.get("page_text_list", [])):
                per_doc.setdefault(doc, {})[p] = t or ""
    return per_doc


def load_mmlongdoc_texts() -> Dict[str, str]:
    """Per-doc concatenation of load_mmlongdoc_page_texts (kept for coverage reporting)."""
    return {doc: " ".join(t for _, t in sorted(pages.items()))
            for doc, pages in load_mmlongdoc_page_texts().items()}


def _page_no(pid: str) -> int:
    m = re.search(r"_p(?:age)?(\d+)", pid)
    return int(m.group(1)) if m else 0


def provenance(workers: int = 12, skip_longdocurl_ocr: bool = False,
               limit_docs: Optional[int] = None, out_path: str = OUT_PROV,
               include_partial_fetched: bool = False) -> Dict:
    """Build the protocol-required provenance manifest for every TRAINING-side doc vs ALL eval docs
    (LongDocURL + MMLongBench-Doc), five channels — drop on ANY hit:
      1. source-id  : paqb_prep._source_id_match (normalized substring, min len 6) vs the 531 bench doc ids.
      2. pHash      : min page Hamming vs the FROZEN research/paqb_bench_phash.json (40,442 pages); hit <= 6.
      3. OCR-MinHash: PER-PAGE datasketch MinHash (128 perms, word-4-shingles) — train page (tesseract) vs
                      eval page (mmlongdoc: local text_mmlongdoc_K*.jsonl per-page; longdocurl: tesseract over
                      the local page JPGs unless --skip-longdocurl-ocr). Hit: any page pair est-J >= 0.5;
                      [0.3, 0.5) reported only. Pages with < MIN_PAGE_WORDS normalized words are excluded on
                      BOTH sides (blank/image-only pages have degenerate sigs that spuriously match).
      4. shingle-containment (exact, asymmetric)  5. title metadata (DUDE: source-URL slug from the
                      datalineage CSV; MP-DocVQA UCSF ids carry no title text).
    TRAINING sides: the local lmms MP-DocVQA val parquet (always) + each FETCHED source under data/paq_alr
    (scripts/paqc_alr_fetch.py: DUDE train+val QA docs, MP-DocVQA train QA docs) whose corpus shards are ALL
    local (a partially-fetched corpus would silently weaken the OCR channels; --include-partial-fetched
    overrides for smoke tests). Report rows carry "source" ∈ {mpdocvqa_val, mpdocvqa_train, dude}."""
    import numpy as np
    import paqb_prep as PB
    t_start = time.time()
    bench = json.load(open(BENCH_PHASH))
    bench_u64 = np.array([v["phash"] for v in bench["index"].values()], dtype=np.uint64)
    bench_pages = list(bench["index"].keys())
    bench_ids = set(bench["bench_doc_ids"])

    def _page_sig(text: str) -> Optional[np.ndarray]:
        norm = _norm_text(text)
        if len(norm.split()) < MIN_PAGE_WORDS:
            return None
        return minhash_sig(norm).hashvalues

    # ── eval-side PER-PAGE OCR-MinHash signatures + a global EXACT shingle-hash corpus + title metadata ──
    ev_keys: List[Tuple[str, str, str]] = []                 # (cell, doc, page)
    ev_sigs: List[np.ndarray] = []
    eval_shingle_hashes: set = set()                         # union of ALL eval-page 4-shingle hashes (channel 4)
    eval_titles = {"mmlongdoc": set(), "longdocurl": set()}  # channel 5 (doc-name/title metadata)
    n_ev_blank = 0
    mm_pages = load_mmlongdoc_page_texts()
    for doc, pages_d in mm_pages.items():
        eval_titles["mmlongdoc"].add(_norm_text(doc))
        for p, t in sorted(pages_d.items()):
            s = _page_sig(t)
            if s is None:
                n_ev_blank += 1
            else:
                ev_keys.append(("mmlongdoc", doc, p)); ev_sigs.append(s)
                eval_shingle_hashes |= _shingle_hashes(_norm_text(t))
    ld_docs = sorted(os.listdir(LONGDOCURL_IMG_ROOT)) if os.path.isdir(LONGDOCURL_IMG_ROOT) else []
    eval_titles["longdocurl"] = {_norm_text(d) for d in ld_docs}
    if skip_longdocurl_ocr:
        ld_channel = "SKIPPED (no local OCR text for longdocurl; pHash+doc-id channels still cover it)"
    else:
        tasks = []
        for doc in ld_docs:
            ddir = os.path.join(LONGDOCURL_IMG_ROOT, doc)
            for fn in sorted(os.listdir(ddir)):
                if fn.endswith(".jpg"):
                    tasks.append((f"longdocurl/{doc}/{fn}", doc, os.path.join(ddir, fn)))
        pages = _run_pool(tasks, _w_bench_page, f"{CACHE_DIR}/longdocurl_ocr.jsonl", workers, "longdocurl-ocr")
        for r in pages.values():
            s = _page_sig(r["text"])
            if s is None:
                n_ev_blank += 1
            else:
                ev_keys.append(("longdocurl", r["doc"], r["page"])); ev_sigs.append(s)
                eval_shingle_hashes |= _shingle_hashes(_norm_text(r["text"]))
        ld_channel = f"tesseract over {len(pages)} local page JPGs"
    ev_mat = np.stack(ev_sigs) if ev_sigs else np.zeros((0, MINHASH_PERMS), np.uint64)
    all_eval_titles = eval_titles["mmlongdoc"] | eval_titles["longdocurl"]
    # ── training-side pages (parquet-embedded; pHash + tesseract per unique page; resumable) ──
    tasks = list(_iter_mpdocvqa_pages(limit_docs))
    pages = _run_pool(tasks, _w_train_page, f"{CACHE_DIR}/mpdocvqa_val_pages.jsonl", workers, "mpdocvqa-ocr")
    by_doc: Dict[str, List[Dict]] = collections.defaultdict(list)
    for r in pages.values():
        by_doc[r["doc"]].append(r)
    # ── FETCHED training-side sources (DUDE + MP-DocVQA train) — same worker, per-source resumable cache ──
    pools: List[Tuple[str, Dict[str, List[Dict]]]] = [("mpdocvqa_val", by_doc)]
    fetched_status = {}
    val_docs_local = set(by_doc)
    for src in FETCHED_SOURCES:
        if not fetched_available(src):
            fetched_status[src] = "ABSENT (run scripts/paqc_alr_fetch.py)"
            continue
        have, want = fetched_corpus_complete(src)
        if have < want and not include_partial_fetched:
            fetched_status[src] = f"SKIPPED — corpus {have}/{want} shards local (finish --full fetch first)"
            print(f"[provenance] {fetched_status[src]}", flush=True)
            continue
        qa = load_fetched_qa(src)
        wanted = set(qa) - (val_docs_local if src == "mpdocvqa_train" else set())
        tasks = list(_iter_fetched_pages(src, wanted, limit_docs))
        pgs = _run_pool(tasks, _w_train_page, f"{CACHE_DIR}/{FETCHED_SOURCES[src]['ocr_cache']}",
                        workers, f"{src}-ocr")
        bd: Dict[str, List[Dict]] = collections.defaultdict(list)
        for r in pgs.values():
            bd[r["doc"]].append(r)
        pools.append((src, bd))
        fetched_status[src] = f"{len(bd)} docs / {len(pgs)} pages (corpus {have}/{want} shards)"
    dude_titles = dude_url_titles()                          # channel 5 train-side title text (DUDE only)
    ext_pin_docs = set()
    if os.path.exists(PAQB_EXT_DEV_PIN):
        ext_pin_docs = {d["doc_name"] for d in json.load(open(PAQB_EXT_DEV_PIN)).get("docs", [])}
    # ── per-doc channels ──
    report = []
    for source, src_by_doc in pools:
        report.extend(_provenance_rows(source, src_by_doc, bench_ids, bench_u64, bench_pages,
                                       all_eval_titles, dude_titles, ev_keys, ev_mat, eval_shingle_hashes,
                                       ext_pin_docs, _page_sig))
    dropped = [r for r in report if r["dropped"]]
    kept = [r for r in report if not r["dropped"]]
    # deterministic doc-grouped 85/15 split SUGGESTION over kept docs (protocol: fresh held-out, never tuned on)
    import hashlib
    val_docs = sorted(r["doc_id"] for r in kept
                      if int(hashlib.sha1(("alrsplit:" + r["doc_id"]).encode()).hexdigest(), 16) % 100 < 15)
    out = {"meta": {"built": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "protocol": "research/design_notes/paqc_ALR_stageA_protocol_2026-07-17.md §Data (v2 multi-channel)",
                    "channels": {
                        "1_source_id": f"paqb_prep._source_id_match, min_len={PB.ID_MATCH_MIN_LEN} vs 531 bench ids",
                        "2_phash_NON_OCR": f"frozen {BENCH_PHASH}, min page Hamming<={PB.PHASH_HAMMING_THRESH} "
                                           f"(the perceptual NON-OCR channel)",
                        "3_ocr_minhash": {"unit": "PAGE-vs-PAGE est-Jaccard (doc-level Jaccard miscalibrated for "
                                                  "short-train-vs-long-eval)", "perms": MINHASH_PERMS,
                                          "shingle_w": SHINGLE_W, "drop_at": MINHASH_DROP_T,
                                          "review_at": MINHASH_REVIEW_T, "min_page_words": MIN_PAGE_WORDS,
                                          "longdocurl_text_source": ld_channel,
                                          "mmlongdoc_text_source": f"local text_mmlongdoc_K*.jsonl "
                                                                   f"({len(mm_pages)} docs, per-page)"},
                        "4_ocr_shingle_containment": {"unit": "EXACT 4-shingle-hash containment of a train doc in "
                                                              "the eval corpus (asymmetric; catches short-doc "
                                                              "embedding)", "drop_at": SHINGLE_DROP_T,
                                                      "review_at": SHINGLE_REVIEW_T,
                                                      "n_eval_shingle_hashes": len(eval_shingle_hashes)},
                        "5_source_metadata_title": {"unit": "train doc-id + DUDE source-URL slug (datalineage "
                                                            "CSV) vs eval doc-name/title metadata",
                                                    "n_dude_slugs": len(dude_titles),
                                                    "n_eval_titles": len(all_eval_titles)},
                        "6_vision_embedding_NN": "FLAGGED GPU FOLLOW-UP (Phase 2): SigLIP/CLIP page-embedding "
                                                 "cosine-NN train-vs-eval as a second non-OCR channel; needs GPU "
                                                 "+ a vision encoder, so deferred (pHash already covers non-OCR now)"},
                    "train_source": "lmms-lab/MP-DocVQA VAL parquet + fetched data/paq_alr sources "
                                    "(scripts/paqc_alr_fetch.py: AHS-uni dude-*/mpdocvqa-* pinned mirrors)",
                    "fetched_sources": fetched_status,
                    "n_eval_page_sigs": len(ev_keys), "n_eval_pages_blank": n_ev_blank,
                    "seconds": round(time.time() - t_start, 1)},
           "summary": {"n_train_docs": len(report), "n_dropped": len(dropped), "n_kept": len(kept),
                       "by_source": {s: {"n": sum(1 for r in report if r["source"] == s),
                                         "kept": sum(1 for r in kept if r["source"] == s)}
                                     for s in {r["source"] for r in report}},
                       "dropped_by_channel": {
                           "source_id": sum(1 for r in dropped if "source_id" in r["reasons"]),
                           "phash": sum(1 for r in dropped if any(x.startswith("phash") for x in r["reasons"])),
                           "ocr_minhash": sum(1 for r in dropped if any(x.startswith("minhash") for x in r["reasons"])),
                           "ocr_shingle": sum(1 for r in dropped if any(x.startswith("shingle") for x in r["reasons"])),
                           "title_meta": sum(1 for r in dropped if "title_meta" in r["reasons"])},
                       "n_minhash_review_band": sum(1 for r in report if r["minhash_review_band"]),
                       "n_shingle_review_band": sum(1 for r in report if r["shingle_review_band"]),
                       "n_train_pages_no_text": sum(r["n_pages_no_text"] for r in report),
                       "n_kept_in_paqb_ext_dev_pin": sum(1 for r in kept if r["in_paqb_ext_dev_pin"])},
           "suggested_split": {"rule": "sha1('alrsplit:'+doc_id) % 100 < 15 -> val (doc-grouped, deterministic)",
                               "n_train": len(kept) - len(val_docs), "n_val": len(val_docs),
                               "val_docs": val_docs},
           "report": report}
    os.makedirs(ALR_DIR, exist_ok=True)
    json.dump(out, open(out_path, "w"), indent=1)
    s = out["summary"]
    print("=" * 100)
    dc = s["dropped_by_channel"]
    print(f"PROVENANCE: {s['n_kept']}/{s['n_train_docs']} training docs KEPT "
          f"({s['n_dropped']} dropped: id={dc['source_id']} phash={dc['phash']} minhash={dc['ocr_minhash']} "
          f"shingle={dc['ocr_shingle']} title={dc['title_meta']}; review: minhash={s['n_minhash_review_band']} "
          f"shingle={s['n_shingle_review_band']}, blank-train-pages={s['n_train_pages_no_text']})")
    print(f"  by source: {s['by_source']}")
    print(f"  longdocurl OCR channel: {ld_channel} | fetched: {fetched_status}")
    print(f"  [written] {out_path}")
    print("=" * 100)
    return out


def _provenance_rows(source: str, by_doc: Dict[str, List[Dict]], bench_ids, bench_u64, bench_pages,
                     all_eval_titles, dude_titles, ev_keys, ev_mat, eval_shingle_hashes,
                     ext_pin_docs, _page_sig) -> List[Dict]:
    """Per-doc 5-channel rows for ONE training-side pool (the original single-pool provenance loop body,
    factored out verbatim + a 'source' field + the DUDE source-URL-slug title channel)."""
    import numpy as np
    import paqb_prep as PB
    rows = []
    for doc in sorted(by_doc):
        pgs = sorted(by_doc[doc], key=lambda r: _page_no(r["page"]))
        id_hit = PB._source_id_match(doc, bench_ids)
        title_hit = _source_id_match_titles(doc, all_eval_titles)     # channel 5: doc-id vs eval title metadata
        if not title_hit and source == "dude" and doc in dude_titles:
            title_hit = _source_id_match_titles(dude_titles[doc], all_eval_titles)
        min_h, nearest = 65, None
        n_blank = 0
        best_j, best_pair = 0.0, None
        train_sh: set = set()
        for r in pgs:
            if r.get("phash") is not None:
                h, j = PB._min_hamming_vec(int(r["phash"]), bench_u64)
                if h < min_h:
                    min_h, nearest = h, bench_pages[j]
            s = _page_sig(r["text"])
            if s is None:
                n_blank += 1
            else:
                train_sh |= _shingle_hashes(_norm_text(r["text"]))
                if len(ev_keys):
                    est = (ev_mat == s[None, :]).mean(axis=1)    # exact est-J vs EVERY eval page (no LSH approx)
                    bi = int(np.argmax(est))
                    if float(est[bi]) > best_j:
                        best_j = float(est[bi])
                        best_pair = {"train_page": r["page"], "cell": ev_keys[bi][0],
                                     "eval_doc": ev_keys[bi][1], "eval_page": ev_keys[bi][2]}
        containment = _shingle_containment(train_sh, eval_shingle_hashes)
        phash_hit = min_h <= PB.PHASH_HAMMING_THRESH
        mh_hit = best_j >= MINHASH_DROP_T
        sh_hit = containment >= SHINGLE_DROP_T
        reasons = ((["source_id"] if id_hit else []) + (["phash<=%d" % PB.PHASH_HAMMING_THRESH] if phash_hit else [])
                   + (["minhash>=%.2f" % MINHASH_DROP_T] if mh_hit else [])
                   + (["shingle>=%.2f" % SHINGLE_DROP_T] if sh_hit else [])
                   + (["title_meta"] if title_hit else []))
        rows.append({"doc_id": doc, "source": source, "n_pages": len(pgs), "n_pages_no_text": n_blank,
                     "source_id_match": id_hit, "title_meta_match": title_hit,
                     "phash_min_hamming": min_h, "nearest_benchmark_page": nearest,
                     "minhash_best_page_est_jaccard": round(best_j, 4), "minhash_best_pair": best_pair,
                     "minhash_review_band": MINHASH_REVIEW_T <= best_j < MINHASH_DROP_T,
                     "shingle_containment": round(containment, 4),
                     "shingle_review_band": SHINGLE_REVIEW_T <= containment < SHINGLE_DROP_T,
                     "in_paqb_ext_dev_pin": doc in ext_pin_docs,
                     "dropped": bool(reasons), "reasons": reasons})
    return rows


def data_scan():
    """Local availability of the protocol §Data sources + blockers. CPU, read-only."""
    rows = []

    def add(name, present, detail):
        rows.append((name, present, detail))

    shards = _mpdocvqa_shards()
    if shards:
        import pyarrow.parquet as pq
        n = sum(pq.ParquetFile(f).metadata.num_rows for f in shards)
        add("MP-DocVQA val (lmms-lab parquet)", True,
            f"{len(shards)} shards, {n} QA rows @ {os.path.dirname(shards[0])}")
    else:
        add("MP-DocVQA val (lmms-lab parquet)", False, "expected under ~/.cache/huggingface/hub")
    mp_h, mp_w = fetched_corpus_complete("mpdocvqa_train")
    add("MP-DocVQA train (fetched AHS-uni mirror)", fetched_available("mpdocvqa_train"),
        f"{ALR_FETCH_ROOT}/mpdocvqa_qa+mpdocvqa_corpus — corpus {mp_h}/{mp_w} shards; 36,230 train QA / "
        f"5,131 docs; fetch via scripts/paqc_alr_fetch.py (no-auth HF; lmms-lab ships NO train split; "
        f"official rrc.cvc.uab.es needs registration)")
    du_h, du_w = fetched_corpus_complete("dude")
    add("DUDE (fetched AHS-uni mirror)", fetched_available("dude"),
        f"{ALR_FETCH_ROOT}/dude_qa+dude_corpus — corpus {du_h}/{du_w} shards; 23,592/6,298 train/val QA over "
        f"2,972/743 docs (answerable w/ variants: 21,254/5,467; CAVEAT 9,527 train evidence-page sets are "
        f"INFERRED=all-pages, no real gold); fetch via scripts/paqc_alr_fetch.py")
    ext = "data/mmlongbench/mmlb_image/_ext_mpdocvqa"
    add("MP-DocVQA staged ext images", os.path.isdir(ext),
        f"{ext} (281 docs; PAQ-B selection-dev renders — parquet is the authoritative full-res source)")
    add("PAQ-B ext-dev pin (400 MP-DocVQA val docs)", os.path.exists(PAQB_EXT_DEV_PIN),
        f"{PAQB_EXT_DEV_PIN} — ALREADY USED for PAQ-B selection dev; overlap with ALR training pool is a "
        f"contamination decision for the orchestrator")
    add("LongDocURL eval images", os.path.isdir(LONGDOCURL_IMG_ROOT),
        f"{LONGDOCURL_IMG_ROOT} (396 docs) — NO local OCR text; OCR-MinHash channel needs tesseract pass")
    mm = glob.glob(MMLD_TEXT_GLOB)
    add("MMLongBench-Doc eval OCR text", bool(mm), f"{len(mm)} text_mmlongdoc_K*.jsonl files")
    add("Frozen bench pHash reference", os.path.exists(BENCH_PHASH),
        f"{BENCH_PHASH} (531 docs / 40,442 pages, Hamming<=6 + id-match convention)")
    add("tesseract (OCR-MinHash)", bool(subprocess.run(["which", "tesseract"], capture_output=True).stdout),
        "/usr/bin/tesseract")
    print("=" * 100)
    for name, present, detail in rows:
        print(f"  [{'OK  ' if present else 'MISS'}] {name}: {detail}")
    print("=" * 100)
    return rows


# ════════════════════════════════════════════════════════════════════════════════════════════════
# driver — NOTE: never touches .haste_gpu.lock (orchestrator owns GPU locking) and never reads the
# sealed research/paqb_fresh_pin.json.
# ════════════════════════════════════════════════════════════════════════════════════════════════

def main():
    os.chdir(_REPO)                                          # repo-relative paths, matching the frozen scripts
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--identity-checks", action="store_true", dest="identity_checks",
                    help="GPU; ORCHESTRATOR ONLY (it owns .haste_gpu.lock)")
    ap.add_argument("--provenance", action="store_true")
    ap.add_argument("--data-scan", action="store_true", dest="data_scan")
    ap.add_argument("--docs-per-cell", type=int, default=1, dest="docs_per_cell")
    ap.add_argument("--max-new", type=int, default=32, dest="max_new")
    ap.add_argument("--r", type=float, default=0.05)
    ap.add_argument("--target-tokens", type=int, default=None, dest="target_tokens",
                    help="identity-checks OOM valve: override the doc render budget to shrink context")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--skip-longdocurl-ocr", action="store_true", dest="skip_ld")
    ap.add_argument("--limit-docs", type=int, default=None, dest="limit_docs")
    ap.add_argument("--include-partial-fetched", action="store_true", dest="include_partial",
                    help="provenance: include a fetched source even if its corpus shards are incomplete "
                         "(smoke tests only — partial pages weaken the OCR channels)")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.data_scan:
        data_scan(); return
    if args.provenance:
        provenance(workers=args.workers, skip_longdocurl_ocr=args.skip_ld, limit_docs=args.limit_docs,
                   include_partial_fetched=args.include_partial); return
    if args.identity_checks:
        identity_checks(docs_per_cell=args.docs_per_cell, max_new=args.max_new, r=args.r,
                        limit_docs=args.limit_docs, target_tokens=args.target_tokens); return
    ap.error("pass --selftest | --identity-checks | --provenance | --data-scan")


if __name__ == "__main__":
    main()
