#!/usr/bin/env python
"""paq_systems_paqkv — systems/efficiency harness for the REAL below-page PAQ-KV method (the submitted one).

REPLACES the timings of scripts/paq_efficiency.py, which timed the WRONG object (Sol catch): the OLD
page-router (select pages -> fresh re-read). The submitted method (scripts/paqc_spike.py) is PAQ-KV:
  full-document prefill ONCE per doc (retained KV cache) -> per query:
    stripe-block V0 attention preview over the retained KV (preview_tok_scores)
    -> top-5%-budget stripe-block selection (select_blocks)
    -> RESTRICTED-ATTENTION greedy decode over the RETAINED KV (restricted_decode + allowed_from_blocks).
This harness times exactly that frozen path (reused verbatim from paqc_spike), against:
  (a) ColQwen2-fresh (CORRECTED loader: colqwen_loader_fix.load_colqwen_fixed — the custom_text_proj-LoRA-fixed
      ColQwen2; a raw ColQwen2.from_pretrained silently drops the trained projection LoRA): embed pages once
      per doc (stored multi-vector index), per query embed+score_multi_vector -> top-5% pages -> fresh read
      via the shared kg1_screen reader.
  (b) full-context: read ALL pages per query via the same shared reader.

THREE REGIMES (Sol/codex requirement):
  1. ONLINE-LATENCY (warm, per query): PAQ-KV = preview+select + restricted decode; ColQwen2 = query-embed
     + score + fresh read; full = read-all.
  2. COLD-START (per doc, end-to-end precompute): PAQ-KV = one full-doc prefill (inputs build + positions +
     prefill); ColQwen2 = page-embedding index build/store; full = 0.
  3. THROUGHPUT vs QUERIES-PER-DOC N in {1,2,4,8,16}: amortization curve total(N) = cold/doc / N + warm/query,
     from the measured components (arithmetic amortization — the components are measured, the curve is derived).
Also reported: peak VRAM per method, KV bytes RETAINED per doc (PAQ-KV, measured from the cache tensors) vs
stored index bytes per doc (ColQwen2), extra trained params (PAQ-KV 0 vs ColQwen2 ~2.2B checkpoint), mean
generated tokens per query.

HONEST-FRAMING ACCOUNTING (frozen in research/paq_systems_frozen_meta.json BEFORE any GPU):
  * restricted_decode applies an additive MASK over the FULL retained KV (the frozen mechanism is mask, NOT
    gather) -> the 5% budget buys NO decode FLOP/wall-clock sparsity. No decode-speed win is claimed.
  * the frozen paqc_spike path rebuilds full inputs per query (re-preprocesses ALL page images) only to obtain
    the question-suffix ids/positions; a deployment tokenizes the suffix directly. That rebuild is measured,
    reported as harness_excluded_per_q_s, and EXCLUDED from the online-latency headline (documented, not hidden).
  * expectation (frozen before GPU): PAQ-KV is NOT faster than ColQwen2-fresh per query and retains MORE state
    (full-doc KV, GiB-scale, vs a MB-scale page index). The genuine wins are: no separately-trained retriever
    checkpoint, no stored embedding index (selection rides the reader's own attention), reversible query-time
    re-selection, and cold-start amortization vs full-context re-reading.

DISCIPLINE: mmlongbench-doc (`mmlongdoc`) cell of research/paq_confirm_pin.json ONLY; the sealed pin
research/paqb_fresh_pin.json is NOT read/used. The GPU lock (.haste_gpu.lock) is OWNED BY THE ORCHESTRATOR —
this script never creates or removes it. No git.

Usage:
  --selftest                      CPU: pure accounting/curve/crossover/table (mirrors paq_efficiency --selftest)
  --freeze-meta                   write the frozen measurement protocol + expectation (CPU; BEFORE any GPU)
  --run [--ndocs 8] [--qmax 4] [--budget 0.05] [--max-new 128]     GPU (orchestrator runs)
Env for --run: /home/andbu/miniconda3/envs/ml/bin/python with HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 (ColQwen2
needs online; the 8B is offline-cached; IPv4 forced inside the loaders).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import stat
import sys
import time
from typing import Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kg1_screen as K
import c1_selector as C1
import qselect_kv as Q
import mmlb_scoring
import paqc_spike as S                      # the FROZEN PAQ-KV path (reused verbatim, never re-implemented)

PIN = S.CONFIRM_PIN                          # research/paq_confirm_pin.json (NOT the sealed fresh pin)
CELL = "mmlongdoc"
META = "research/paq_systems_frozen_meta.json"
OUT = "research/paq_systems_paqkv.json"
N_GRID = [1, 2, 4, 8, 16]
NDOCS_DEFAULT = 8
QMAX_DEFAULT = 4
FREEZE_NDOCS = 10                            # frozen candidate doc list (run uses a prefix of it)
BUDGET_DEFAULT = S.R                         # 0.05
MAX_NEW_DEFAULT = S.GEN_MAX_NEW              # 128 (matches the accuracy runs)
METHODS = ("PAQ-KV", "ColQwen2-fresh", "full-context")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# PURE (CPU-selftestable): accounting, amortization curve, crossover, table
# ════════════════════════════════════════════════════════════════════════════════════════════════

def summarize(m: Dict, n_grid: List[int] = N_GRID) -> Dict:
    """m: per-method raw totals -> per-doc/per-query derived costs + the regime-3 amortization curve.
    Raw keys per method: n_docs, n_queries, extra_params, peak_vram_bytes, cold_s (total), select_s (total),
    decode_s (total: restricted decode OR fresh read), harness_excluded_s (total), state_bytes (total KV
    retained / index stored), state_kind, gen_tokens (total)."""
    out = {}
    for name, d in m.items():
        nd = max(1, d.get("n_docs", 0)); nq = max(1, d.get("n_queries", 0))
        cold = d.get("cold_s", 0.0); sel = d.get("select_s", 0.0); dec = d.get("decode_s", 0.0)
        cold_pd = cold / nd
        warm_pq = (sel + dec) / nq
        out[name] = {
            "n_docs": d.get("n_docs"), "n_queries": d.get("n_queries"),
            "extra_trained_params_B": round(d.get("extra_params", 0) / 1e9, 3),
            "peak_vram_GiB": round(d.get("peak_vram_bytes", 0) / 2**30, 2),
            "cold_start_per_doc_s": round(cold_pd, 3),                       # regime 2
            "online_select_per_q_s": round(sel / nq, 3),
            "online_decode_or_read_per_q_s": round(dec / nq, 3),
            "online_latency_per_q_s": round(warm_pq, 3),                     # regime 1
            "harness_excluded_per_q_s": round(d.get("harness_excluded_s", 0.0) / nq, 3),
            "per_doc_state_GiB": round(d.get("state_bytes", 0) / 2**30 / nd, 4),
            "state_kind": d.get("state_kind"),
            "mean_gen_tokens_per_q": round(d.get("gen_tokens", 0) / nq, 1),
            "amortized_s_per_query_at_N": {str(n): round(cold_pd / n + warm_pq, 3) for n in n_grid},  # regime 3
        }
    return out


def crossover_grid(summ: Dict, a: str = "PAQ-KV", others=("ColQwen2-fresh", "full-context"),
                   n_grid: List[int] = N_GRID) -> Dict:
    """Regime 3 verdict: for each comparator, the smallest N in the grid where A's amortized per-query total
    beats it (None = never on the grid), plus the analytic break-even N* (None if warm_a >= warm_b)."""
    ca, wa = summ[a]["cold_start_per_doc_s"], summ[a]["online_latency_per_q_s"]
    res = {}
    for b in others:
        cb, wb = summ[b]["cold_start_per_doc_s"], summ[b]["online_latency_per_q_s"]
        grid_n = next((n for n in n_grid if ca / n + wa < cb / n + wb), None)
        exact = round((ca - cb) / (wb - wa), 2) if wb > wa else None         # N* : ca/N+wa = cb/N+wb
        res[f"{a}_beats_{b}"] = {"first_N_on_grid": grid_n, "break_even_N_exact": exact}
    return res


_TABLE_ROWS = [
    ("extra trained params (B)", "extra_trained_params_B"),
    ("peak VRAM (GiB)", "peak_vram_GiB"),
    ("REGIME 2: cold-start /doc (s)", "cold_start_per_doc_s"),
    ("REGIME 1: select+score /q (s)", "online_select_per_q_s"),
    ("REGIME 1: decode|read /q (s)", "online_decode_or_read_per_q_s"),
    ("REGIME 1: online latency /q (s)", "online_latency_per_q_s"),
    ("harness-excluded /q (s)", "harness_excluded_per_q_s"),
    ("per-doc state (GiB)", "per_doc_state_GiB"),
    ("mean gen tokens /q", "mean_gen_tokens_per_q"),
]


def render_table(summ: Dict, n_grid: List[int] = N_GRID) -> str:
    cols = list(summ)
    w0 = 34
    lines = ["  " + "systems metric".ljust(w0) + "".join(c.rjust(18) for c in cols),
             "  " + "-" * (w0 + 18 * len(cols))]
    for label, key in _TABLE_ROWS:
        cells = "".join((f"{summ[c].get(key)}" if summ[c].get(key) is not None else "-").rjust(18) for c in cols)
        lines.append("  " + label.ljust(w0) + cells)
    lines.append("  " + "-" * (w0 + 18 * len(cols)))
    for n in n_grid:
        label = f"REGIME 3: s/query @ N={n}"
        cells = "".join(f"{summ[c]['amortized_s_per_query_at_N'][str(n)]}".rjust(18) for c in cols)
        lines.append("  " + label.ljust(w0) + cells)
    return "\n".join(lines)


def selftest():
    m = {
        "PAQ-KV": {"n_docs": 2, "n_queries": 8, "extra_params": 0, "peak_vram_bytes": 50 * 2**30,
                   "cold_s": 120.0, "select_s": 40.0, "decode_s": 80.0, "harness_excluded_s": 16.0,
                   "state_bytes": 8 * 2**30, "state_kind": "retained KV cache (bf16)", "gen_tokens": 160},
        "ColQwen2-fresh": {"n_docs": 2, "n_queries": 8, "extra_params": 2.2e9, "peak_vram_bytes": 25 * 2**30,
                           "cold_s": 20.0, "select_s": 8.0, "decode_s": 96.0, "harness_excluded_s": 0.0,
                           "state_bytes": 100 * 2**20, "state_kind": "stored multi-vector page index (fp32)",
                           "gen_tokens": 200},
        "full-context": {"n_docs": 2, "n_queries": 8, "extra_params": 0, "peak_vram_bytes": 60 * 2**30,
                         "cold_s": 0.0, "select_s": 0.0, "decode_s": 560.0, "harness_excluded_s": 0.0,
                         "state_bytes": 0, "state_kind": "none", "gen_tokens": 200},
    }
    s = summarize(m)
    # regime 2: cold-start per doc
    assert s["PAQ-KV"]["cold_start_per_doc_s"] == 60.0
    assert s["ColQwen2-fresh"]["cold_start_per_doc_s"] == 10.0
    assert s["full-context"]["cold_start_per_doc_s"] == 0.0
    # regime 1: warm online latency per query (select + decode/read)
    assert s["PAQ-KV"]["online_latency_per_q_s"] == 15.0          # (40+80)/8
    assert s["ColQwen2-fresh"]["online_latency_per_q_s"] == 13.0  # (8+96)/8
    assert s["full-context"]["online_latency_per_q_s"] == 70.0    # 560/8
    assert s["PAQ-KV"]["harness_excluded_per_q_s"] == 2.0         # excluded, but visible
    # regime 3: amortization curve total(N) = cold/doc/N + warm/q
    c = s["PAQ-KV"]["amortized_s_per_query_at_N"]
    assert c["1"] == 75.0 and c["2"] == 45.0 and c["4"] == 30.0 and c["16"] == 18.75, c
    assert s["full-context"]["amortized_s_per_query_at_N"]["16"] == 70.0
    # crossovers: PAQ-KV beats full-context from N=2 (75>70 at N=1; 45<70 at N=2); never beats ColQwen2
    x = crossover_grid(s)
    assert x["PAQ-KV_beats_full-context"]["first_N_on_grid"] == 2, x
    assert abs(x["PAQ-KV_beats_full-context"]["break_even_N_exact"] - 60.0 / 55.0) < 0.01
    assert x["PAQ-KV_beats_ColQwen2-fresh"]["first_N_on_grid"] is None      # warm 15 > 13, cold 60 > 10
    assert x["PAQ-KV_beats_ColQwen2-fresh"]["break_even_N_exact"] is None
    # state + params accounting
    assert s["PAQ-KV"]["per_doc_state_GiB"] == 4.0 and s["PAQ-KV"]["extra_trained_params_B"] == 0.0
    assert s["ColQwen2-fresh"]["extra_trained_params_B"] == 2.2
    assert s["ColQwen2-fresh"]["per_doc_state_GiB"] == round(100 * 2**20 / 2**30 / 2, 4)   # 50 MiB/doc
    # table renders every method column + every regime row
    tbl = render_table(s)
    assert all(name in tbl for name in m) and "REGIME 3: s/query @ N=16" in tbl
    # frozen-meta dict: protocol + honest expectation must be present (no file write in selftest)
    md = _meta_dict(ndocs_frozen=2, _pin_docs=[{"doc_name": "docA", "n_pages": 3, "queries": [1, 2]},
                                               {"doc_name": "docB", "n_pages": 4, "queries": [1]}],
                    _pin_sha="0" * 64)
    for k in ("method_under_test", "regimes", "exclusions_and_artifacts", "honest_expectation_frozen_before_GPU",
              "population", "protocol", "discipline"):
        assert k in md, k
    assert md["population"]["docs"] == ["docA", "docB"]
    assert "NOT faster" in md["honest_expectation_frozen_before_GPU"]["latency"]
    assert "paqb_fresh_pin" in md["discipline"]["sealed_pin_UNTOUCHED"]
    print("paq_systems_paqkv selftest: OK (regime-1/2 accounting, regime-3 curve+crossover, table, frozen-meta keys)")
    print(render_table(s))
    print("  crossovers:", json.dumps(crossover_grid(s)))


# ════════════════════════════════════════════════════════════════════════════════════════════════
# FROZEN META (write BEFORE any GPU; chmod 444; never overwritten)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _meta_dict(ndocs_frozen: int, _pin_docs: Optional[List[Dict]] = None, _pin_sha: Optional[str] = None) -> Dict:
    if _pin_docs is None:
        pin = json.load(open(PIN))
        _pin_docs = [d for d in pin["docs"] if d["cell"] == CELL][:ndocs_frozen]
        _pin_sha = hashlib.sha256(open(PIN, "rb").read()).hexdigest()
    return {
        "name": "PAQ-KV systems/efficiency harness — frozen measurement protocol + honest expectation",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "replaces": "scripts/paq_efficiency.py timings (WRONG object: it timed the OLD page-router "
                    "select->fresh-reread, not the submitted PAQ-KV restricted-attention method — Sol catch)",
        "method_under_test": "PAQ-KV (scripts/paqc_spike.py FROZEN path, reused verbatim): full-doc prefill ONCE "
                             "(build_full_inputs -> full_positions -> prefill_context, retained KV) -> per query: "
                             "eager stripe-block V0 preview (preview_tok_scores -> block_scores_from_tokens -> "
                             "select_blocks @ r=0.05) -> restricted-attention greedy decode over the RETAINED KV "
                             "(restricted_decode with allowed_from_blocks). NOT page selection + fresh reread.",
        "comparators": {
            "ColQwen2-fresh": "CORRECTED loader colqwen_loader_fix.load_colqwen_fixed (custom_text_proj LoRA "
                              "patched; raw from_pretrained silently drops it). Per doc: embed pages once "
                              "(process_images batches of 8, stored fp32-cpu multi-vector index). Per query: "
                              "process_queries + embed + score_multi_vector -> top-5% pages (select_budget) -> "
                              "fresh read via the shared kg1_screen reader.",
            "full-context": "read ALL pages per query via the same shared reader (no precompute).",
            "shared_reader": "kg1_screen.load_reader (Qwen3-VL-8B sdpa) — same checkpoint the PAQ-KV path decodes "
                             "with, so reader cost is method-neutral.",
        },
        "population": {"pin": PIN, "pin_sha256": _pin_sha, "cell": CELL,
                       "docs": [d["doc_name"] for d in _pin_docs],
                       "n_pages": [d["n_pages"] for d in _pin_docs],
                       "queries_per_doc": [len(d["queries"]) for d in _pin_docs],
                       "note": f"first {len(_pin_docs)} {CELL} confirm-pin docs, frozen order; --run uses the "
                               f"first --ndocs of THIS list with queries capped at --qmax (default "
                               f"{QMAX_DEFAULT}) per doc. mmlongdoc ONLY."},
        "regimes": {
            "1_online_latency_warm_per_query": "PAQ-KV = preview+select + restricted decode (over retained KV); "
                                               "ColQwen2 = query-embed + score + top-5% fresh read; "
                                               "full = read-all. Timed with torch.cuda.synchronize + perf_counter.",
            "2_cold_start_per_doc": "PAQ-KV = one full-doc prefill end-to-end (image preprocessing + positions + "
                                    "prefill forward); ColQwen2 = page-embedding index build/store; full = 0.",
            "3_throughput_vs_queries_per_doc": f"amortized s/query at N in {N_GRID}: total(N) = cold/doc / N + "
                                               "warm/q, derived from the MEASURED components (arithmetic "
                                               "amortization, not 31 separate GPU reruns) + grid/analytic "
                                               "crossover N where PAQ-KV overtakes each comparator.",
        },
        "also_reported": ["peak VRAM per method (reset_peak_memory_stats per phase; phase order: PAQ-KV with the "
                          "8B alone -> unload -> reader alone (full-context) -> reader+ColQwen2 co-resident (the "
                          "honest ColQwen2 deployment memory picture))",
                          "KV bytes RETAINED per doc (PAQ-KV; measured from the DynamicCache tensors, analytic "
                          "config-derived fallback flagged if the layout changes)",
                          "stored index bytes per doc (ColQwen2 multi-vector, as stored fp32-cpu by the frozen "
                          "comparator path; a deployment could halve it at bf16 — reported as measured)",
                          "extra trained params (PAQ-KV 0 — rides the reader; ColQwen2 = whole separate ~2.2B "
                          "checkpoint counted by parameter sum)",
                          "mean generated tokens per query (decode length is EOS-dependent; reported so latency "
                          "differences can be normalized)"],
        "exclusions_and_artifacts": {
            "per_query_input_rebuild": "the frozen paqc_spike path rebuilds full inputs per query (re-preprocesses "
                                       "ALL page images) only to obtain the question-suffix ids/positions; a "
                                       "deployment tokenizes the suffix directly. Measured, reported as "
                                       "harness_excluded_per_q_s, EXCLUDED from the online-latency headline.",
            "no_flop_sparsity": "restricted_decode applies an additive MASK over the full retained KV (frozen "
                                "mechanism = mask, NOT gather) -> the 5% budget buys NO decode FLOP/wall-clock "
                                "sparsity. This harness does NOT claim decode-speed wins for PAQ-KV.",
            "no_accuracy_claim": "this harness times; accuracy claims live in the frozen screen/topup verdicts.",
        },
        "honest_expectation_frozen_before_GPU": {
            "latency": "PAQ-KV per-query online latency is expected NOT faster than ColQwen2-fresh (eager preview "
                       "over ~17-92K retained KV + masked full-KV decode vs one query embed + a ~5%-page fresh "
                       "read); expected faster than full-context read-all per query.",
            "vram_state": "PAQ-KV peak VRAM and per-doc retained state expected HIGHER than ColQwen2-fresh "
                          "(full-doc KV is GiB-scale; the multi-vector page index is MB-scale).",
            "cold_start": "PAQ-KV full-doc prefill expected same order or slower than ColQwen2 page embedding; "
                          "both are once-per-doc.",
            "genuine_claims": "the defensible systems wins are: (1) ZERO separately-trained retriever checkpoint "
                              "(~2.2B avoided) — selection rides the reader's own attention; (2) NO stored "
                              "embedding index artifact; (3) reversible query-time re-selection over the same "
                              "retained KV at zero re-embedding cost; (4) cold-start amortization vs full-context "
                              "re-reading as queries/doc grows.",
            "do_not_inflate": "measurements are reported as-is in BOTH directions; the paper claim is the "
                              "checkpoint/index/reversibility trade, not raw speed.",
        },
        "protocol": {"budget_r": BUDGET_DEFAULT, "scorer": "v0", "block": S.BLOCK, "max_new": MAX_NEW_DEFAULT,
                     "n_grid": N_GRID, "ndocs_default": NDOCS_DEFAULT, "qmax_default": QMAX_DEFAULT,
                     "timing": "torch.cuda.synchronize() + time.perf_counter() around each component",
                     "oom_policy": "an OOM doc/query is recorded as a skip row and excluded from means (visible, "
                                   "not silent)"},
        "discipline": {"sealed_pin_UNTOUCHED": "research/paqb_fresh_pin.json is NOT read/used by this harness",
                       "gpu_lock": "owned by the orchestrator; this script never creates/removes .haste_gpu.lock",
                       "no_git": "harness writes only research/paq_systems_*.json"},
    }


def freeze_meta() -> Dict:
    if os.path.exists(META):
        print(f"[meta] already frozen: {META} (not overwritten)")
        return json.load(open(META))
    meta = _meta_dict(FREEZE_NDOCS)
    json.dump(meta, open(META, "w"), indent=2)
    os.chmod(META, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)      # 444 frozen
    print(f"[frozen] {META} (chmod 444)")
    return meta


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU measurement (orchestrator runs; NO lock handling here — orchestrator owns .haste_gpu.lock)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _t():
    import torch
    torch.cuda.synchronize(); return time.perf_counter()


def kv_state_bytes(past, model, ctx_end: int):
    """Measured bytes of the retained KV cache (transformers 5.x DynamicCache: .layers[i].keys/.values;
    4.x: .key_cache/.value_cache). Falls back to the config-derived analytic size, flagged."""
    try:
        tensors = []
        layers = getattr(past, "layers", None)
        if layers:
            for l in layers:
                for a in ("keys", "values"):
                    t = getattr(l, a, None)
                    if t is not None and hasattr(t, "numel"):
                        tensors.append(t)
        elif getattr(past, "key_cache", None):
            tensors = list(past.key_cache) + list(past.value_cache)
        if tensors:
            return sum(t.numel() * t.element_size() for t in tensors), "measured"
    except Exception:
        pass
    tc = getattr(model.config, "text_config", model.config)
    hd = getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads)
    return tc.num_hidden_layers * 2 * tc.num_key_value_heads * hd * 2 * ctx_end, "analytic(config)"


def _frozen_docs(ndocs: int) -> List[Dict]:
    meta = json.load(open(META))
    names = meta["population"]["docs"]
    assert ndocs <= len(names), f"--ndocs {ndocs} exceeds the {len(names)} frozen docs; refreeze deliberately"
    pin = json.load(open(PIN))
    by = {d["doc_name"]: d for d in pin["docs"] if d["cell"] == CELL}
    return [by[n] for n in names[:ndocs]]


def measure_paqkv(docs: List[Dict], r: float, max_new: int, qmax: int) -> Dict:
    """The REAL method: prefill once/doc (retained KV) -> per query preview+select+restricted decode."""
    import torch
    torch.cuda.reset_peak_memory_stats()                    # peak covers weights + prefill + decode
    model, proc = S.load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = S.eos_ids(model)
    tot = {"n_docs": 0, "n_queries": 0, "extra_params": 0, "cold_s": 0.0, "select_s": 0.0, "decode_s": 0.0,
           "harness_excluded_s": 0.0, "state_bytes": 0, "state_kind": None, "gen_tokens": 0}
    rows = []
    for doc in docs:
        dn = doc["doc_name"]
        torch.cuda.empty_cache()
        # ── regime 2: cold start = inputs build + positions + ONE full-doc prefill ──
        item0 = S._item_for_query(doc, doc["queries"][0])
        try:
            t0 = _t()
            inp0, _ = S.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
            ids0 = inp0["input_ids"][0].tolist()
            runs = C1.image_token_runs(ids0, img_tok)
            assert len(runs) == doc["n_pages"], f"runs {len(runs)} != pages {doc['n_pages']}"
            ctx_end = runs[-1][1]
            stripe = S.stripe_blocks(runs, S.BLOCK)
            fp0 = S.full_positions(model, inp0, img_tok)
            past = S.prefill_context(model, inp0, fp0, ctx_end)
            cold = _t() - t0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"method": "PAQ-KV", "doc": dn, "skip": "prefill-oom"})
            print(f"  [paqkv] PREFILL-OOM {dn[:20]} -> skip doc (RECORDED)", flush=True)
            continue
        kvb, kvsrc = kv_state_bytes(past, model, ctx_end)
        tot["n_docs"] += 1; tot["cold_s"] += cold; tot["state_bytes"] += kvb
        tot["state_kind"] = f"retained full-doc KV cache (bf16, {kvsrc})"
        vis_tot = sum(b["ntok"] for b in stripe)
        # ── regime 1: warm per-query path over the retained KV ──
        for qi, q in enumerate(doc["queries"][:qmax]):
            item = S._item_for_query(doc, q)
            try:
                tb = _t()   # harness artifact: full input rebuild just for the suffix ids/positions (excluded)
                inputs, _ = S.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
                fp = S.full_positions(model, inputs, img_tok)
                inputs.pop("pixel_values", None)
                t_build = _t() - tb
                ts = _t()   # ONLINE select: eager preview over retained KV -> stripe scores -> top-r blocks
                toks = S.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer="v0")
                sel = S.select_blocks(S.block_scores_from_tokens(toks, stripe), stripe, r)
                allowed = S.allowed_from_blocks(ctx_end, runs, stripe, sel)
                t_select = _t() - ts
                td = _t()   # ONLINE decode: restricted-attention greedy decode over the RETAINED KV
                res = S.restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, max_new)
                t_decode = _t() - td
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({"method": "PAQ-KV", "doc": dn, "qi": qi, "skip": "query-oom"})
                print(f"  [paqkv] QUERY-OOM {dn[:16]} q{qi} (RECORDED)", flush=True)
                continue
            ngen = len(res["gen_ids"])
            vis_sel = sum(stripe[i]["ntok"] for i in sel)
            tot["n_queries"] += 1; tot["select_s"] += t_select; tot["decode_s"] += t_decode
            tot["harness_excluded_s"] += t_build; tot["gen_tokens"] += ngen
            rows.append({"method": "PAQ-KV", "doc": dn, "qi": qi, "qid": q["id"], "ctx_end": ctx_end,
                         "n_pages": doc["n_pages"], "cold_s_doc": round(cold, 2), "kv_bytes": kvb,
                         "select_s": round(t_select, 3), "decode_s": round(t_decode, 3),
                         "harness_build_s": round(t_build, 3), "gen_tokens": ngen,
                         "n_sel_blocks": len(sel), "n_blocks": len(stripe),
                         "realized_frac": round((vis_sel + (ctx_end - vis_tot)) / ctx_end, 4)})
            print(f"  [paqkv] {dn[:18]:18s} q{qi} ctx={ctx_end} sel={len(sel)}/{len(stripe)}blk "
                  f"select={t_select:.2f}s decode={t_decode:.2f}s gen={ngen} (build={t_build:.2f}s excl) "
                  f"cold={cold:.1f}s kv={kvb/2**30:.2f}GiB", flush=True)
        del past; torch.cuda.empty_cache()
    tot["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
    del model
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {"raw": tot, "rows": rows}


def measure_read_methods(docs: List[Dict], r: float, qmax: int) -> Dict:
    """Phase B: shared reader alone -> full-context; then + CORRECTED ColQwen2 -> ColQwen2-fresh."""
    import torch
    from PIL import Image
    torch.cuda.reset_peak_memory_stats()                    # peak(full-context) covers reader weights + read-all
    reader, rproc = K.load_reader()
    ntok = lambda txt: len(rproc.tokenizer.encode(txt, add_special_tokens=False))   # approx (re-tokenized)
    rows = []

    # ── full-context: read ALL pages per query (no cold start) ──
    full = {"n_docs": len(docs), "n_queries": 0, "extra_params": 0, "cold_s": 0.0, "select_s": 0.0,
            "decode_s": 0.0, "harness_excluded_s": 0.0, "state_bytes": 0, "state_kind": "none", "gen_tokens": 0}
    for doc in docs:
        dn = doc["doc_name"]; keep_all = list(range(doc["n_pages"]))
        for qi, q in enumerate(doc["queries"][:qmax]):
            item = S._item_for_query(doc, q)
            try:
                t0 = _t()
                txt, imgs, qq, sysp = K.render_context(item, keep_all)
                out = reader(txt, imgs, qq, sysp, doc["target_tokens"])
                t_read = _t() - t0
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({"method": "full-context", "doc": dn, "qi": qi, "skip": "read-oom"})
                print(f"  [full] READ-OOM {dn[:16]} q{qi} (RECORDED)", flush=True)
                continue
            g = ntok(out["output"])
            full["n_queries"] += 1; full["decode_s"] += t_read; full["gen_tokens"] += g
            rows.append({"method": "full-context", "doc": dn, "qi": qi, "qid": q["id"],
                         "input_len": out["input_len"], "read_s": round(t_read, 3), "gen_tokens": g})
            print(f"  [full] {dn[:18]:18s} q{qi} in_len={out['input_len']} read={t_read:.1f}s gen={g}", flush=True)
    full["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())

    # ── ColQwen2-fresh (CORRECTED loader): index once/doc, per query embed+score -> top-5% fresh read ──
    from colqwen_loader_fix import load_colqwen_fixed       # forces IPv4 + online + XET-off on import
    cq, cqp = load_colqwen_fixed()
    torch.cuda.reset_peak_memory_stats()                    # peak(colqwen) = reader + retriever co-resident
    col = {"n_docs": 0, "n_queries": 0, "extra_params": int(sum(p.numel() for p in cq.parameters())),
           "cold_s": 0.0, "select_s": 0.0, "decode_s": 0.0, "harness_excluded_s": 0.0,
           "state_bytes": 0, "state_kind": "stored multi-vector page index (fp32-cpu, as the frozen "
                                           "comparator path stores it)", "gen_tokens": 0}
    for doc in docs:
        dn = doc["doc_name"]; pages = doc["page_images"]; n = len(pages)
        try:
            t0 = _t()                                       # regime 2: page-embedding index build/store
            pil = [Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB") for p in pages]
            embs = []
            with torch.no_grad():
                for i in range(0, len(pil), 8):
                    bi = cqp.process_images(pil[i:i + 8]).to(cq.device)
                    embs.extend(list(cq(**bi).float().cpu()))
            t_index = _t() - t0
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            rows.append({"method": "ColQwen2-fresh", "doc": dn, "skip": "embed-oom"})
            print(f"  [colq] EMBED-OOM {dn[:20]} -> skip doc (RECORDED)", flush=True)
            continue
        ibytes = int(sum(e.numel() * e.element_size() for e in embs))
        col["n_docs"] += 1; col["cold_s"] += t_index; col["state_bytes"] += ibytes
        for qi, q in enumerate(doc["queries"][:qmax]):
            item = S._item_for_query(doc, q)
            try:
                ts = _t()                                   # regime 1 select: query embed + late-interaction score
                with torch.no_grad():
                    bq = cqp.process_queries([q["question"]]).to(cq.device)
                    qe = cq(**bq).float().cpu()
                    score = cqp.score_multi_vector(qe, embs)[0].tolist()
                keep = Q.select_budget(score, [1] * n, r)
                t_select = _t() - ts
                td = _t()                                   # regime 1 read: fresh read of the top-5% pages
                txt, imgs, qq, sysp = K.render_context(item, keep)
                out = reader(txt, imgs, qq, sysp, doc["target_tokens"])
                t_read = _t() - td
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rows.append({"method": "ColQwen2-fresh", "doc": dn, "qi": qi, "skip": "query-oom"})
                print(f"  [colq] QUERY-OOM {dn[:16]} q{qi} (RECORDED)", flush=True)
                continue
            g = ntok(out["output"])
            col["n_queries"] += 1; col["select_s"] += t_select; col["decode_s"] += t_read; col["gen_tokens"] += g
            rows.append({"method": "ColQwen2-fresh", "doc": dn, "qi": qi, "qid": q["id"],
                         "index_s_doc": round(t_index, 2), "index_bytes": ibytes, "n_keep_pages": len(keep),
                         "select_s": round(t_select, 3), "read_s": round(t_read, 3),
                         "input_len": out["input_len"], "gen_tokens": g})
            print(f"  [colq] {dn[:18]:18s} q{qi} keep={len(keep)}/{n}pg select={t_select:.2f}s "
                  f"read={t_read:.1f}s gen={g} (index={t_index:.1f}s, {ibytes/2**20:.1f}MiB)", flush=True)
    col["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated())
    del cq
    import gc; gc.collect(); torch.cuda.empty_cache()
    return {"full": {"raw": full}, "col": {"raw": col}, "rows": rows}


def run(ndocs: int, qmax: int, budget: float, max_new: int):
    assert os.path.exists(META), f"frozen meta missing — run --freeze-meta (CPU) BEFORE any GPU: {META}"
    docs = _frozen_docs(ndocs)
    print(f"[systems] {len(docs)} {CELL} docs (frozen order), qmax={qmax}, r={budget}, max_new={max_new}", flush=True)
    print(f"[systems] docs: {[d['doc_name'][:24] for d in docs]}", flush=True)
    t_all = time.time()
    pa = measure_paqkv(docs, budget, max_new, qmax)                       # phase A: 8B alone
    rd = measure_read_methods(docs, budget, qmax)                         # phase B: reader, then +ColQwen2
    m = {"PAQ-KV": pa["raw"], "ColQwen2-fresh": rd["col"]["raw"], "full-context": rd["full"]["raw"]}
    summ = summarize(m)
    xover = crossover_grid(summ)
    out = {"frozen_meta": META, "pin": PIN, "cell": CELL,
           "params": {"ndocs": ndocs, "qmax": qmax, "budget_r": budget, "max_new": max_new, "n_grid": N_GRID},
           "raw": m, "summary": summ, "crossovers": xover,
           "rows": pa["rows"] + rd["rows"],
           "wall_s_total": round(time.time() - t_all, 1),
           "honest_note": "PAQ-KV retains the FULL-doc KV (mask, not gather) -> no decode sparsity speedup and "
                          "GiB-scale state; the claimed wins are 0 extra trained params, no stored index, "
                          "reversible query-time re-selection, and cold-start amortization vs full-context. "
                          "See frozen_meta for the pre-GPU expectation."}
    json.dump(out, open(OUT, "w"), indent=1)
    print("=" * 100)
    print(f"PAQ-KV SYSTEMS TABLE  (n_docs={ndocs}, qmax={qmax}, r={budget}, wall={out['wall_s_total']}s)")
    print(render_table(summ))
    print("  crossovers:", json.dumps(xover))
    print(f"[written] {OUT}")
    print("=" * 100)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--freeze-meta", action="store_true", dest="freeze_meta")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--ndocs", type=int, default=NDOCS_DEFAULT, help=f"docs from the frozen list (default {NDOCS_DEFAULT})")
    ap.add_argument("--qmax", type=int, default=QMAX_DEFAULT, help=f"queries per doc cap (default {QMAX_DEFAULT})")
    ap.add_argument("--budget", type=float, default=BUDGET_DEFAULT)
    ap.add_argument("--max-new", type=int, default=MAX_NEW_DEFAULT, dest="max_new")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.freeze_meta:
        freeze_meta(); return
    if args.run:
        run(args.ndocs, args.qmax, args.budget, args.max_new); return
    ap.error("pass --selftest | --freeze-meta | --run")


if __name__ == "__main__":
    main()
