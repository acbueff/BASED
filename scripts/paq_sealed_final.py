#!/usr/bin/env python
"""paq_sealed_final — ONE-TOUCH sealed confirmatory harness for the scoped mmlongdoc paper (BASED-MM PAQ).

CONFIRMATORY TEST: paqkv@5% vs ColQwen2-fresh(CORRECTED loader)@5% on a pin's mmlongdoc docs ->
single-cell doc-cluster LB95(paqkv - rf) + adversarial worst-case imputation (missing paqkv -> 0, missing
rf -> 1). VERDICT = MANDATE_CONFIRMED iff the COMPLETE-CASE LB95 > 0 AND (zero skips OR the ADVERSARIAL
LB95 > 0) -- the adversarial clause binds only when there are skips, so a biased subset from differential
OOMs cannot false-confirm (Sol sign-off 2026-07-19). Both LB95s, means, n and n_skip are reported.

Both arms reuse the EXACT cached code paths so the DEV pin REPRODUCES the known numbers:
  paqkv@5%  = the frozen scripts/paqc_spike.py path, imported verbatim, mirroring run_screen's paqkv-only
              arm: build_full_inputs(all pages) -> full_positions -> prefill_context (once/doc) -> per query
              preview_tok_scores(scorer='v0') -> block_scores_from_tokens(stripe 64) -> select_blocks(r=.05)
              -> restricted_decode(allowed_from_blocks) -> mmlb_scoring.score_item.  [= paqc_mmlo_topup arm]
  rf@5%     = colqwen_loader_fix.load_colqwen_fixed (custom_text_proj LoRA PATCHED) -> embed pages once/doc
              (batch 8) -> score_multi_vector per query -> qselect_kv.select_budget(scores,[1]*n,0.05) ->
              FRESH read via kg1_screen.render_context + kg1_screen.load_reader + mmlb_scoring — the SAME
              read path paq_retrieval_arms.phase_b used to produce the cached rf.  Two-phase, memory-safe
              (ColQwen2 freed before the reader; reader freed before the paqkv model).

DEV REPRODUCTION TARGET (research/paq_colqwen_corrected_beat.json, 80 mmlongdoc docs / 444 q):
  paqkv 0.4042  rf_corr 0.3282  beat +0.0771  [doc-cluster LB95 +0.0396]
  --dev-validate hard-asserts paqkv in [0.394,0.414], rf in [0.318,0.338], beat in [0.06,0.09]
  (assert SKIPPED under --limit: a subset is not the reproduction population — reported informationally).

SEALED-PIN GUARD: research/paqb_fresh_pin.json (chmod-444, held-out, evaluated EXACTLY ONCE) is REFUSED —
by resolved path, by symlink, and by content sha256 tripwire — unless BOTH --authorized-final is passed AND
the exact confirmation phrase is typed interactively on a TTY. --limit and --dev-validate are FORBIDDEN on
the sealed pin (no partial sealed runs). The orchestrator's DEV dry-run never passes --authorized-final.
The actual sealed run is HELD for explicit human authorization.

Usage (env: /home/andbu/miniconda3/envs/ml/bin/python, cwd-independent — the script chdirs to the repo):
  --selftest                      CPU: LB95 / imputation / verdict logic on synthetic data + subprocess
                                  PROOF that the sealed-pin guard refuses without --authorized-final.
  --write-meta                    CPU: write the frozen-meta JSON (protocol + bar + DEV target + sealed-pin
                                  sha256 recorded WITHOUT reading its contents). Required BEFORE any GPU.
  --dev-validate [--limit N]      GPU: run both arms on the DEV pin and validate reproduction.
  --pin P --cell mmlongdoc        GPU: run on pin P (default DEV). Sealed pin additionally requires
      [--authorized-final]        --authorized-final + interactive typed confirmation (HUMAN ONLY).
  --verdict-only                  CPU: recompute the verdict from existing row artifacts (no GPU).
  --guard-check                   run ONLY the guard for the given --pin, then exit (never touches the pin
                                  contents or the GPU) — used by the selftest to prove refusal.

Network: phase 1 (ColQwen2) needs ONLINE HF hub — colqwen_loader_fix's import forces IPv4, pops
HF_HUB_OFFLINE and sets HF_HUB_DISABLE_XET=1. The Qwen3-VL-8B reader/decoder phases run offline-cached.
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

SCRIPTS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(SCRIPTS)
sys.path.insert(0, SCRIPTS)
os.chdir(REPO)                                        # all repo paths below are relative to the BASED root

DEV_PIN = "research/paq_confirm_pin.json"
SEALED_PIN = "research/paqb_fresh_pin.json"
META = "research/paq_sealed_final_mm_frozen_meta.json"
CELL = "mmlongdoc"
BUDGET = 0.05
SCORER = "v0"
MAX_NEW = 128                                          # == paqc_spike.GEN_MAX_NEW (the topup/screen setting)
N_BOOT, BOOT_SEED = 10000, 0
CONFIRM_PHRASE = "RUN THE SEALED MMLONGDOC FINAL ONCE"
GUARD_EXIT = 13                                        # sealed-pin guard refusal
ARM_MISMATCH_EXIT = 14                                 # frozen-component sha mismatch at sealed time
DEV_FAIL_EXIT = 4                                      # --dev-validate reproduction failure
PREFLIGHT_FAIL_EXIT = 5                                 # blind preflight failure (abort WITHOUT consuming the test)
LOCK_CONTENTION_EXIT = 6                                # another LIVE process holds the GPU lock
DEV_TARGET = {"paqkv": (0.394, 0.414), "rf": (0.318, 0.338), "beat": (0.06, 0.09)}
DEV_KNOWN = {"paqkv": 0.4042, "rf_corr": 0.3282, "beat": 0.0771, "beat_lb95": 0.0396,
             "source": "research/paq_colqwen_corrected_beat.json (80 mmlongdoc DEV docs, 444 q)"}
FROZEN_COMPONENTS = ["scripts/paq_sealed_final.py", "scripts/paqc_spike.py", "scripts/colqwen_loader_fix.py",
                     "scripts/kg1_screen.py", "scripts/mmlb_scoring.py", "scripts/qselect_kv.py",
                     "scripts/paq.py", "scripts/c1_selector.py"]

BANNER = r"""
################################################################################################
##                                                                                            ##
##   SEALED-PIN GUARD — research/paqb_fresh_pin.json IS THE HELD-OUT ONE-TOUCH FINAL SET      ##
##                                                                                            ##
##   It is evaluated EXACTLY ONCE, under explicit HUMAN authorization only.                   ##
##   Requirements to proceed:  (1) --authorized-final on the command line                     ##
##                             (2) the exact confirmation phrase typed interactively (TTY)    ##
##   --limit / --dev-validate are FORBIDDEN on the sealed pin (no partial sealed runs).       ##
##   Orchestrators and agents: DO NOT pass --authorized-final. STOP HERE.                     ##
##                                                                                            ##
################################################################################################
"""


# ════════════════════════════════════════════════════════════════════════════════════════════════
# guard (pure-ish: path + byte-hash only; NEVER parses the sealed pin's contents)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def pin_is_sealed(pin_path: str) -> bool:
    """True iff pin_path IS the sealed set: same resolved path (catches symlinks/relative spellings) OR the
    same bytes (sha256 tripwire — a copy/rename of the sealed pin is STILL the sealed set)."""
    rp = os.path.realpath(pin_path)
    srp = os.path.realpath(os.path.join(REPO, SEALED_PIN))
    if rp == srp:
        return True
    if os.path.isfile(rp) and os.path.isfile(srp) and os.path.getsize(rp) == os.path.getsize(srp):
        if _sha256_file(rp) == _sha256_file(srp):
            return True
    return False


def _refuse(msg: str):
    print(f"GUARD REFUSED: {msg}", flush=True)
    print(f"[guard] sealed pin UNTOUCHED. exit {GUARD_EXIT}.", flush=True)
    sys.exit(GUARD_EXIT)


def verify_frozen_components(hard: bool):
    """Compare on-disk component sha256s to the frozen meta. hard=True (sealed run): mismatch -> exit 14."""
    if not os.path.exists(META):
        if hard:
            print(f"[guard] frozen meta {META} MISSING — sealed run forbidden without it.", flush=True)
            sys.exit(ARM_MISMATCH_EXIT)
        return
    meta = json.load(open(META))
    want = meta.get("component_sha256", {})
    bad = []
    for p, h in want.items():
        got = _sha256_file(p) if os.path.exists(p) else "MISSING"
        if got != h:
            bad.append((p, h[:12], got[:12] if got != "MISSING" else got))
    if bad:
        for p, w, g in bad:
            print(f"[guard] FROZEN-COMPONENT MISMATCH: {p} meta={w}.. disk={g}..", flush=True)
        if hard:
            print("[guard] the sealed final must run the EXACT frozen code. Re-freeze deliberately "
                  f"(rm {META}; --write-meta) before arming. exit {ARM_MISMATCH_EXIT}.", flush=True)
            sys.exit(ARM_MISMATCH_EXIT)
        print("[guard] (DEV run: warning only)", flush=True)


def sealed_guard(args, is_sealed: bool):
    """The HARD GUARD. Returns silently for non-sealed pins; for the sealed pin it exits unless BOTH
    --authorized-final AND the interactive typed confirmation are supplied (plus frozen-code verification)."""
    if not is_sealed:
        return
    print(BANNER, flush=True)
    if not args.authorized_final:
        _refuse("this is the SEALED pin and --authorized-final was NOT passed. "
                "Only a human may authorize the one-touch sealed run.")
    if args.limit:
        _refuse("--limit is forbidden on the sealed pin (no partial sealed runs).")
    if args.dev_validate:
        _refuse("--dev-validate is forbidden on the sealed pin (DEV-only mode).")
    if not sys.stdin.isatty():
        _refuse("interactive typed confirmation required, but stdin is not a TTY. "
                "Run from an interactive terminal (tmux is fine).")
    print(f'To proceed, type EXACTLY (without quotes): "{CONFIRM_PHRASE}"', flush=True)
    try:
        typed = input("confirmation> ")
    except EOFError:
        _refuse("no confirmation input received.")
    if typed.strip() != CONFIRM_PHRASE:
        _refuse("confirmation phrase mismatch.")
    verify_frozen_components(hard=True)
    print("[guard] AUTHORIZED: sealed one-touch confirmed by interactive human input.", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# frozen meta (BEFORE any GPU)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def write_meta():
    if os.path.exists(META):
        print(f"[meta] {META} already exists (frozen) — refusing to overwrite. "
              "To refreeze deliberately: chmod u+w + rm it, then rerun --write-meta.")
        return json.load(open(META))
    meta = {
        "name": "PAQ SEALED ONE-TOUCH FINAL — mmlongdoc-scoped confirmatory (paqkv@5% vs ColQwen2-fresh "
                "CORRECTED-loader @5%) — FROZEN PROTOCOL (harness built 2026-07-19; NOT YET RUN on sealed)",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "supersedes": "research/paqc_sealed_final_frozen_meta.json (two-cell pass rule; longdocurl cell "
                      "subsequently closed on DEV — all selection lanes dead — so the scoped paper and this "
                      "confirmatory are mmlongdoc-ONLY; the sealed longdocurl docs remain UNEVALUATED)",
        "cell": CELL,
        "protocol": {
            "paqkv_arm": "frozen scripts/paqc_spike.py path imported verbatim (== run_screen paqkv-only arm "
                         "== paqc_mmlo_topup, config_hash 8900dffe lineage): build_full_inputs(all pages, "
                         "target_tokens=pin) -> full_positions -> prefill_context once/doc (sdpa) -> per "
                         "query preview_tok_scores(scorer='v0', eager toggle) -> block_scores_from_tokens "
                         "(64-tok stripe) -> select_blocks(r=0.05 nominal-visual) -> restricted_decode "
                         "(4D additive mask, greedy, max_new=128) -> mmlb_scoring.score_item(docqa)",
            "rf_arm": "colqwen_loader_fix.load_colqwen_fixed (custom_text_proj LoRA PATCHED = the CORRECTED "
                      "loader) -> embed pages once/doc (batch 8) -> score_multi_vector per query -> "
                      "qselect_kv.select_budget(scores, [1]*n_pages, 0.05) -> FRESH read via "
                      "kg1_screen.render_context + kg1_screen.load_reader (greedy, max_new=128) + "
                      "mmlb_scoring.score_item — the SAME path paq_retrieval_arms.phase_b used for the "
                      "cached rf, so DEV rf reproduces",
            "phasing": "memory-safe: ColQwen2 scored+freed, then the 8B reader (rf reads) freed, then the "
                       "8B paqkv model; resume-safe jsonl artifacts per phase",
            "statistic": "single-cell doc-cluster paired bootstrap paq.cluster_lb95(rows,'paqkv','rf'), "
                         "n_boot=10000, seed=0; LB95 = 2.5th pct (two-sided 95% CI lower end)",
            "imputation": "PRIMARY = complete-case (both arms present). ADVERSARIAL worst-case reported "
                          "alongside: missing/OOM paqkv -> 0.0, missing/OOM rf -> 1.0, over ALL expected "
                          "(doc,query) rows of the pin's cell",
            "generation": {"do_sample": False, "max_new_tokens": MAX_NEW},
            "budget_r": BUDGET, "scorer": SCORER, "block": 64, "seed": 0,
        },
        "PRE_REGISTERED_BAR": "VERDICT = MANDATE_CONFIRMED iff complete-case doc-cluster "
                              "LB95(paqkv@5% - rf_corrected@5%) > 0 AND (zero skips OR adversarial-imputation "
                              "LB95 > 0) on the sealed mmlongdoc cell. Strengthened per Sol sign-off "
                              "2026-07-19: the adversarial clause binds ONLY when there are skips, so a "
                              "biased subset from differential OOMs cannot false-confirm; with zero skips the "
                              "complete-case bar is unbiased and binds alone. Means, n, n_skip, and BOTH "
                              "LB95s (complete-case + adversarial) are reported.",
        "dev_reproduction_gate": {
            "pin": DEV_PIN, "pin_sha256": _sha256_file(DEV_PIN),
            "known_numbers": DEV_KNOWN,
            "assert_windows": {k: list(v) for k, v in DEV_TARGET.items()},
            "rule": "--dev-validate must land inside ALL assert windows on the FULL 80-doc DEV cell before "
                    "the sealed run may be armed; under --limit the hard assert is SKIPPED (subset != "
                    "reproduction population) and results are informational only.",
            "note": "beat/rf windows absorb the 4 DEV queries whose cached rf was missing (fresh rf reads "
                    "all 444) and greedy-decode kernel jitter.",
        },
        "sealed_set": {
            "file": SEALED_PIN,
            "sha256": _sha256_file(SEALED_PIN),               # byte-hash ONLY; contents NOT read/parsed
            "contents_read": False,
            "expected_cell_counts": "mmlongdoc 45 docs / 244 q (as recorded 2026-07-16 in "
                                    "paqc_sealed_final_frozen_meta.json — NOT re-derived from the pin here)",
            "discipline": "chmod-444 + UNTOUCHED until the one-touch; evaluated EXACTLY ONCE under human "
                          "authorization; guard refuses by path, symlink, and content-sha256 tripwire",
            "power_caveat": "244 q < the 250-q confirmatory floor -> report CI width in the paper",
        },
        "guard": {"confirm_phrase": CONFIRM_PHRASE, "requires": ["--authorized-final", "interactive TTY "
                  "typed confirmation", "frozen-component sha256 match"], "refusal_exit_code": GUARD_EXIT,
                  "forbidden_on_sealed": ["--limit", "--dev-validate"]},
        "component_sha256": {p: _sha256_file(p) for p in FROZEN_COMPONENTS},
        "env": {"python": "/home/andbu/miniconda3/envs/ml/bin/python",
                "colqwen_phase": "ONLINE (HF_HUB_OFFLINE popped, HF_HUB_DISABLE_XET=1, IPv4 forced by "
                                 "colqwen_loader_fix import)",
                "reader_and_paqkv_phases": "offline-cached Qwen/Qwen3-VL-8B-Instruct"},
    }
    json.dump(meta, open(META, "w"), indent=1)
    os.chmod(META, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)   # 444 frozen
    print(f"[meta] frozen {META} (chmod 444); sealed-pin sha256={meta['sealed_set']['sha256'][:16]}.. "
          "(bytes hashed, contents NOT read)")
    return meta


# ════════════════════════════════════════════════════════════════════════════════════════════════
# artifacts + pure verdict math (CPU-selftestable)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _paths(tag: str):
    b = f"research/paq_sealed_final_{tag}"
    return {"rfsel": f"{b}_rfsel.json", "rf_rows": f"{b}_rf_rows.jsonl",
            "paqkv_rows": f"{b}_paqkv_rows.jsonl", "verdict": f"{b}_verdict.json"}


def _load_rows(path: str):
    """Dedup-keep-last jsonl rows keyed (cell,doc,qi) — resume-safe."""
    dd = {}
    if os.path.exists(path):
        for l in open(path):
            l = l.strip()
            if not l:
                continue
            try:
                r = json.loads(l)
            except Exception:
                continue
            dd[(r["cell"], r["doc"], r["qi"])] = r
    return dd


def _atomic_json(obj, path: str):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def beat_stats(expected_rows):
    """PURE verdict math over the EXPECTED (doc,query) grid. expected_rows: dicts with cell, doc_name, qi and
    paqkv / rf in [0,1] or None (missing/OOM). Returns complete-case + adversarial cluster-LB95s, means,
    counts. VERDICT = MANDATE_CONFIRMED iff complete-case LB95 > 0 (pre-registered bar)."""
    import paq as P
    n = len(expected_rows)
    miss_p = [r for r in expected_rows if r["paqkv"] is None]
    miss_r = [r for r in expected_rows if r["rf"] is None]
    complete = [r for r in expected_rows if r["paqkv"] is not None and r["rf"] is not None]
    adversarial = [{"cell": r["cell"], "doc_name": r["doc_name"], "qi": r["qi"],
                    "paqkv": 0.0 if r["paqkv"] is None else r["paqkv"],
                    "rf": 1.0 if r["rf"] is None else r["rf"]} for r in expected_rows]

    def mean(rs, k):
        return round(sum(r[k] for r in rs) / len(rs), 4) if rs else None

    beat_cc = P.cluster_lb95(complete, "paqkv", "rf", n_boot=N_BOOT, seed=BOOT_SEED) if complete else None
    beat_adv = P.cluster_lb95(adversarial, "paqkv", "rf", n_boot=N_BOOT, seed=BOOT_SEED) if adversarial else None
    complete_case_ok = bool(beat_cc and beat_cc["lb95"] > 0)
    adversarial_robust = bool(beat_adv and beat_adv["lb95"] > 0)
    zero_skips = (len(complete) == n)
    # Binding bar (Sol sign-off 2026-07-19): complete-case LB95>0 AND (no skips OR adversarial LB95>0),
    # so a biased subset produced by differential OOMs cannot false-confirm.
    confirmed = complete_case_ok and (zero_skips or adversarial_robust)
    return {
        "n_expected": n, "n_complete": len(complete),
        "n_missing_paqkv": len(miss_p), "n_missing_rf": len(miss_r),
        "n_docs": len({r["doc_name"] for r in expected_rows}),
        "means_complete_case": {"paqkv": mean(complete, "paqkv"), "rf": mean(complete, "rf")},
        "means_adversarial": {"paqkv": mean(adversarial, "paqkv"), "rf": mean(adversarial, "rf")},
        "beat_complete_case": beat_cc, "beat_adversarial": beat_adv,
        "adversarial_robust": adversarial_robust,
        "complete_case_ok": complete_case_ok, "zero_skips": zero_skips,
        "VERDICT": "MANDATE_CONFIRMED" if confirmed else "NOT_CONFIRMED",
    }


def _expected_grid(docs):
    return [(d, qi, q) for d in docs for qi, q in enumerate(d["queries"])]


def _dev_check(stats, limited: bool):
    """DEV reproduction assertion (tolerance windows); hard assert only on the FULL DEV cell."""
    obs = {"paqkv": stats["means_complete_case"]["paqkv"], "rf": stats["means_complete_case"]["rf"],
           "beat": (stats["beat_complete_case"] or {}).get("delta")}
    checks = {}
    for k, (lo, hi) in DEV_TARGET.items():
        v = obs.get(k)
        checks[k] = {"observed": round(v, 4) if v is not None else None, "window": [lo, hi],
                     "pass": (v is not None and lo <= v <= hi)}
    ok = all(c["pass"] for c in checks.values())
    out = {"known": DEV_KNOWN, "checks": checks,
           "hard_assert": "SKIPPED (--limit: subset != reproduction population)" if limited else "APPLIED",
           "DEV_REPRODUCED": (None if limited else ok)}
    if limited:
        print(f"[dev-validate] --limit run: hard assert SKIPPED. informational: {json.dumps(checks)}")
    elif ok:
        print(f"[dev-validate] REPRODUCED: {json.dumps(checks)}")
    else:
        print(f"[dev-validate] FAILED reproduction: {json.dumps(checks)}")
    return out, (True if limited else ok)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU phase 1 — ColQwen2 (CORRECTED loader) page scores + top-5% selection (online)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def phase_rf_scores(docs, tag):
    path = _paths(tag)["rfsel"]
    data = json.load(open(path)) if os.path.exists(path) else {"perq": {}, "doc_skip": {}}
    need = []
    for d in docs:
        dn = d["doc_name"]
        if dn in data["doc_skip"]:
            continue
        if any(f"{d['cell']}|{dn}|{qi}" not in data["perq"] for qi in range(len(d["queries"]))):
            need.append(d)
    if not need:
        print(f"[rf-score] all {len(docs)} docs already scored -> {path}", flush=True)
        return
    print(f"[rf-score] scoring {len(need)}/{len(docs)} docs with the CORRECTED ColQwen2 loader ...", flush=True)
    from colqwen_loader_fix import load_colqwen_fixed      # forces IPv4 + ONLINE + XET off at import
    import torch
    from PIL import Image
    import kg1_screen as K
    import qselect_kv as Q
    cq, cqp = load_colqwen_fixed()                         # asserts custom_text_proj LoRA PATCHED_OK

    @torch.no_grad()
    def embeds(page_paths):                                # verbatim: paq_retrieval_arms.phase_a batch-8 path
        imgs = [Image.open(os.path.join(K.IMAGE_ROOT, p)).convert("RGB") for p in page_paths]
        out = []
        for i in range(0, len(imgs), 8):
            bi = cqp.process_images(imgs[i:i + 8]).to(cq.device)
            out.extend(list(cq(**bi).float().cpu()))
        return out

    @torch.no_grad()
    def qscore(question, pe):
        bq = cqp.process_queries([question]).to(cq.device)
        qe = cq(**bq).float().cpu()
        return cqp.score_multi_vector(qe, pe)[0].tolist()

    for di, d in enumerate(need):
        pages, dn, cell = d["page_images"], d["doc_name"], d["cell"]
        n = len(pages)
        try:
            pe = embeds(pages)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            data["doc_skip"][dn] = "colqwen-oom"
            _atomic_json(data, path)
            print(f"  [rf-score] colqwen-OOM skip {dn} (RECORDED)", flush=True)
            continue
        for qi, q in enumerate(d["queries"]):
            sc = qscore(q["question"], pe)
            data["perq"][f"{cell}|{dn}|{qi}"] = {"retrieval_fresh": sc,
                                                 "keep": Q.select_budget(sc, [1] * n, BUDGET), "n_pages": n}
        _atomic_json(data, path)
        print(f"  [rf-score] [{di+1}/{len(need)}] {dn[:22]:22s} pages={n} q={len(d['queries'])}", flush=True)
    del cq
    torch.cuda.empty_cache()
    print(f"[rf-score] wrote {path}", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU phase 2 — FRESH rf reads (the exact paq_retrieval_arms.phase_b read path)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def phase_rf_read(docs, tag):
    P = _paths(tag)
    sel = json.load(open(P["rfsel"]))
    done = _load_rows(P["rf_rows"])
    todo = [(d, qi, q) for (d, qi, q) in _expected_grid(docs) if (d["cell"], d["doc_name"], qi) not in done]
    if not todo:
        print(f"[rf-read] all {len(_expected_grid(docs))} queries already read -> {P['rf_rows']}", flush=True)
        return
    print(f"[rf-read] reading {len(todo)} queries fresh (corrected-rf@{BUDGET}) ...", flush=True)
    import torch
    import kg1_screen as K
    import mmlb_scoring
    reader, _ = K.load_reader()

    def read(item, keep):                                  # verbatim: paq_retrieval_arms.phase_b read
        txt, imgs, q, sysp = K.render_context(item, keep or [0])
        return mmlb_scoring.score_item("docqa", reader(txt, imgs, q, sysp, item["target_tokens"])["output"], item)

    out_f = open(P["rf_rows"], "a")
    t0 = time.time()
    for i, (d, qi, q) in enumerate(todo):
        cell, dn = d["cell"], d["doc_name"]
        key = f"{cell}|{dn}|{qi}"
        rec = {"cell": cell, "doc": dn, "qi": qi, "qid": q["id"], "n_pages": d["n_pages"]}
        if key not in sel["perq"]:
            rec.update({"rf": None, "skip": sel["doc_skip"].get(dn, "no-colqwen-scores")})
        else:
            keep = sel["perq"][key]["keep"]
            item = {"task": "docqa", "orig_id": dn, "doc_name": dn, "question": q["question"],
                    "answer": q["answer"], "answer_format": q.get("answer_format"),
                    "gold": {"gold_page_indices": q["gold_page_indices"]},
                    "context_spec": {"page_images": d["page_images"], "n_pages": d["n_pages"]},
                    "target_tokens": d["target_tokens"]}
            try:
                rec.update({"rf": read(item, keep), "keep": keep})
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec.update({"rf": None, "keep": keep, "skip": "read-oom"})
        out_f.write(json.dumps(rec) + "\n")
        out_f.flush()
        if (i + 1) % 25 == 0 or i + 1 == len(todo):
            print(f"  [rf-read] {i+1}/{len(todo)} ({(time.time()-t0)/(i+1):.1f}s/q)", flush=True)
    out_f.close()
    del reader
    torch.cuda.empty_cache()
    print(f"[rf-read] wrote {P['rf_rows']}", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# GPU phase 3 — paqkv@5% (the frozen paqc_spike path, mirroring run_screen's paqkv-only arm)
# ════════════════════════════════════════════════════════════════════════════════════════════════

def phase_paqkv(docs, tag):
    P = _paths(tag)
    done = _load_rows(P["paqkv_rows"])
    if all((d["cell"], d["doc_name"], qi) in done for (d, qi, _q) in _expected_grid(docs)):
        print(f"[paqkv] all docs already scored -> {P['paqkv_rows']}", flush=True)
        return
    import torch
    import paqc_spike as C
    import c1_selector as C1
    import mmlb_scoring
    model, proc = C.load_model_sdpa()
    img_tok = model.config.image_token_id
    eset = C.eos_ids(model)
    out_f = open(P["paqkv_rows"], "a")

    def write_skips(doc, reason, ctx_end=None):
        """OOM-skipped doc: one explicit row per not-yet-done query (adversarially imputed at verdict)."""
        for qi, q in enumerate(doc["queries"]):
            if (doc["cell"], doc["doc_name"], qi) in done:
                continue
            out_f.write(json.dumps({"cell": doc["cell"], "doc": doc["doc_name"], "qi": qi, "qid": q["id"],
                                    "n_pages": doc["n_pages"], "ctx_end": ctx_end, "paqkv": None,
                                    "skip": reason}) + "\n")
        out_f.flush()

    torch.cuda.reset_peak_memory_stats()
    peak = 0.0
    for doc in docs:
        cell, dn, nq = doc["cell"], doc["doc_name"], len(doc["queries"])
        if all((cell, dn, qi) in done for qi in range(nq)):
            print(f"  [paqkv] skip done {dn[:18]} ({nq} q)", flush=True)
            continue
        t0 = time.time()
        torch.cuda.empty_cache()
        item0 = C._item_for_query(doc, doc["queries"][0])
        inp0, _ = C.build_full_inputs(proc, model, item0, list(range(doc["n_pages"])), doc["target_tokens"])
        ids0 = inp0["input_ids"][0].tolist()
        runs = C1.image_token_runs(ids0, img_tok)
        assert len(runs) == doc["n_pages"], f"runs {len(runs)} != pages {doc['n_pages']}"
        ctx_end = runs[-1][1]
        stripe = C.stripe_blocks(runs, C.BLOCK)
        fp0 = C.full_positions(model, inp0, img_tok)
        try:
            past = C.prefill_context(model, inp0, fp0, ctx_end)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"  [paqkv] PREFILL-OOM {dn[:18]} -> skip doc (RECORDED)", flush=True)
            write_skips(doc, "prefill-oom", ctx_end)
            continue
        # phase 1: previews -> per-query stripe selections (mirrors run_screen incl. OOM guard)
        perq_sel, inps = [], []
        try:
            for qi, q in enumerate(doc["queries"]):
                item = C._item_for_query(doc, q)
                inputs, _ = C.build_full_inputs(proc, model, item, list(range(doc["n_pages"])), doc["target_tokens"])
                assert inputs["input_ids"][0].tolist()[:ctx_end] == ids0[:ctx_end], "prefix not query-stable"
                fp = C.full_positions(model, inputs, img_tok)
                inputs.pop("pixel_values", None)           # decode reuses `past`; free per-query image tensors
                inps.append((item, inputs, fp))
                ts = C.preview_tok_scores(model, proc, past, ctx_end, fp, q["question"], scorer=SCORER)
                perq_sel.append(C.select_blocks(C.block_scores_from_tokens(ts, stripe), stripe, BUDGET))
        except torch.cuda.OutOfMemoryError:
            del past
            torch.cuda.empty_cache()
            print(f"  [paqkv] PHASE1-OOM {dn[:18]} -> skip doc (RECORDED)", flush=True)
            write_skips(doc, "phase1-oom", ctx_end)
            continue
        vis_tot = sum(b["ntok"] for b in stripe)
        # phase 2: restricted decodes
        for qi, q in enumerate(doc["queries"]):
            if (cell, dn, qi) in done:
                continue
            item, inputs, fp = inps[qi]
            rec = {"cell": cell, "doc": dn, "qi": qi, "qid": q["id"], "n_pages": doc["n_pages"],
                   "scorer": SCORER, "ctx_end": ctx_end, "vis_tokens": vis_tot,
                   "vis_sel_5": sum(stripe[i]["ntok"] for i in perq_sel[qi]),
                   "gold": q["gold_page_indices"]}
            rec["realized_frac_5"] = round((rec["vis_sel_5"] + (ctx_end - vis_tot)) / ctx_end, 4)
            try:
                allowed = C.allowed_from_blocks(ctx_end, runs, stripe, perq_sel[qi])
                txt = C.restricted_decode(model, proc, inputs, past, fp, ctx_end, allowed, eset, MAX_NEW)["text"]
                rec["paqkv"] = mmlb_scoring.score_item("docqa", txt, item)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                rec.update({"paqkv": None, "skip": "decode-oom"})
                print(f"  [paqkv] DECODE-OOM {dn[:16]} q{qi}", flush=True)
            out_f.write(json.dumps(rec) + "\n")
            out_f.flush()
        peak = max(peak, torch.cuda.max_memory_allocated() / 2**30)
        del past
        torch.cuda.empty_cache()
        print(f"  [paqkv] {dn[:18]:18s} nq={nq} ctx={ctx_end} peak={peak:.1f}GiB {time.time()-t0:.0f}s", flush=True)
    out_f.close()
    del model
    torch.cuda.empty_cache()
    print(f"[paqkv] wrote {P['paqkv_rows']} (peak {peak:.1f} GiB)", flush=True)


# ════════════════════════════════════════════════════════════════════════════════════════════════
# verdict
# ════════════════════════════════════════════════════════════════════════════════════════════════

def compute_verdict(docs, tag, args, is_sealed):
    P = _paths(tag)
    rf = _load_rows(P["rf_rows"])
    pk = _load_rows(P["paqkv_rows"])
    expected = []
    for (d, qi, q) in _expected_grid(docs):
        key = (d["cell"], d["doc_name"], qi)
        expected.append({"cell": d["cell"], "doc_name": d["doc_name"], "qi": qi, "qid": q["id"],
                         "paqkv": pk.get(key, {}).get("paqkv"), "rf": rf.get(key, {}).get("rf"),
                         "skip_paqkv": pk.get(key, {}).get("skip"), "skip_rf": rf.get(key, {}).get("skip")})
    stats = beat_stats(expected)
    n_skip = sum(1 for r in expected if r["skip_paqkv"] or r["skip_rf"]
                 or r["paqkv"] is None or r["rf"] is None)
    out = {"mode": "SEALED" if is_sealed else "DEV", "pin": args.pin, "pin_sha256": _sha256_file(args.pin),
           "cell": args.cell, "budget_r": BUDGET, "scorer": SCORER, "limit": args.limit or None,
           "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "frozen_meta": META, "n_skip": n_skip,
           "prereg_bar": "MANDATE_CONFIRMED iff complete-case doc-cluster LB95(paqkv@5% - rf_corrected@5%) > 0 "
                         "AND (zero skips OR adversarial-imputation LB95 > 0)",
           **stats}
    if args.dev_validate:
        out["dev_validation"], dev_ok = _dev_check(stats, limited=bool(args.limit))
    print("=" * 100)
    print(f"PAQ SEALED-FINAL VERDICT [{out['mode']}] cell={args.cell} n_docs={stats['n_docs']} "
          f"n_q={stats['n_expected']} n_complete={stats['n_complete']} n_skip={n_skip}")
    print(f"  means (complete-case): paqkv={stats['means_complete_case']['paqkv']} "
          f"rf={stats['means_complete_case']['rf']}")
    print(f"  beat complete-case : {stats['beat_complete_case']}")
    print(f"  beat ADVERSARIAL   : {stats['beat_adversarial']}  (missing paqkv->0, rf->1)")
    print(f"  VERDICT: {stats['VERDICT']}  (adversarial_robust={stats['adversarial_robust']})")
    json.dump(out, open(P["verdict"], "w"), indent=1)
    print(f"[written] {P['verdict']}")
    print("=" * 100)
    if args.dev_validate and not dev_ok:
        sys.exit(DEV_FAIL_EXIT)
    return out


# ════════════════════════════════════════════════════════════════════════════════════════════════
# CPU SELFTEST — LB95 / imputation / verdict math on synthetic data + the GUARD-REFUSAL PROOF
# ════════════════════════════════════════════════════════════════════════════════════════════════

def _clb_reference(rows, a, b, n_boot=10000, seed=0):
    """VERBATIM the single-cell doc-cluster bootstrap that produced the DEV verdict
    (colqwen_rescore_read.clb) — the selftest proves paq.cluster_lb95 (single cell) matches it exactly."""
    import random as _r
    rr = [r for r in rows if r.get(a) is not None and r.get(b) is not None]
    by = collections.defaultdict(list)
    for r in rr:
        by[r["doc_name"]].append(r[a] - r[b])
    docs = list(by)
    pt = sum(v for d in docs for v in by[d]) / sum(len(by[d]) for d in docs)
    rng = _r.Random(seed)
    dist = []
    for _ in range(n_boot):
        s = [docs[rng.randrange(len(docs))] for _ in docs]
        vals = [v for d in s for v in by[d]]
        dist.append(sum(vals) / len(vals))
    dist.sort()
    return {"delta": round(pt, 4), "lb95": round(dist[250], 4), "ub95": round(dist[9750], 4)}


def selftest():
    import random
    import subprocess
    import paq as P
    import qselect_kv as Q
    import mmlb_scoring
    mmlb_scoring.selftest()

    # ── 1. cluster_lb95: degenerate constant-diff case + determinism ──
    rows = [{"cell": CELL, "doc_name": f"d{i}", "paqkv": 1.0, "rf": 0.5} for i in range(8) for _ in range(3)]
    lb = P.cluster_lb95(rows, "paqkv", "rf", n_boot=2000, seed=0)
    assert abs(lb["delta"] - 0.5) < 1e-12 and abs(lb["lb95"] - 0.5) < 1e-12 and abs(lb["ub95"] - 0.5) < 1e-12
    assert P.cluster_lb95(rows, "paqkv", "rf", n_boot=2000, seed=0) == lb          # seeded determinism

    # ── 2. single-cell cluster_lb95 == the DEV-verdict clb (colqwen_rescore_read) EXACTLY ──
    rng = random.Random(7)
    rows2 = []
    for i in range(40):
        for _ in range(rng.randint(3, 8)):
            rows2.append({"cell": CELL, "doc_name": f"doc{i}",
                          "paqkv": rng.choice([0.0, 0.4, 1.0]), "rf": rng.choice([0.0, 0.5, 1.0])})
    got = P.cluster_lb95(rows2, "paqkv", "rf", n_boot=N_BOOT, seed=BOOT_SEED)
    ref = _clb_reference(rows2, "paqkv", "rf", n_boot=N_BOOT, seed=BOOT_SEED)
    assert round(got["delta"], 4) == ref["delta"] and round(got["lb95"], 4) == ref["lb95"] \
        and round(got["ub95"], 4) == ref["ub95"], (got, ref)

    # ── 3. imputation + verdict assembly (beat_stats is the production function) ──
    exp = ([{"cell": CELL, "doc_name": f"g{i}", "qi": j, "paqkv": 1.0, "rf": 0.0} for i in range(10) for j in range(3)]
           + [{"cell": CELL, "doc_name": "m1", "qi": 0, "paqkv": None, "rf": 0.5},     # missing method
              {"cell": CELL, "doc_name": "m2", "qi": 0, "paqkv": 0.5, "rf": None}])    # missing baseline
    s = beat_stats(exp)
    assert s["n_expected"] == 32 and s["n_complete"] == 30
    assert s["n_missing_paqkv"] == 1 and s["n_missing_rf"] == 1
    assert s["means_complete_case"] == {"paqkv": 1.0, "rf": 0.0}
    assert s["beat_complete_case"]["delta"] == 1.0 and s["beat_complete_case"]["lb95"] == 1.0
    # adversarial: m1 -> paqkv 0 (diff -0.5), m2 -> rf 1 (diff -0.5); 12 docs, point = mean per-query diff
    assert s["means_adversarial"]["paqkv"] == round((30 * 1.0 + 0.0 + 0.5) / 32, 4)
    assert s["means_adversarial"]["rf"] == round((30 * 0.0 + 0.5 + 1.0) / 32, 4)
    assert s["beat_adversarial"]["delta"] < 1.0 and s["beat_adversarial"]["lb95"] <= s["beat_complete_case"]["lb95"]
    assert s["VERDICT"] == "MANDATE_CONFIRMED"      # 2 skips but adversarial still clears (10 strong docs)
    neg = [{"cell": CELL, "doc_name": f"n{i}", "qi": 0, "paqkv": 0.0, "rf": 1.0} for i in range(6)]
    assert beat_stats(neg)["VERDICT"] == "NOT_CONFIRMED"

    # ── 3b. BINDING bar (Sol sign-off 2026-07-19): complete-case passes, but skips present AND adversarial
    #        fails -> NOT_CONFIRMED (the old complete-case-only bar would have wrongly confirmed) ──
    biased = ([{"cell": CELL, "doc_name": f"c{i}", "qi": 0, "paqkv": 1.0, "rf": 0.0} for i in range(3)]
              + [{"cell": CELL, "doc_name": f"s{i}", "qi": 0, "paqkv": 0.0, "rf": None} for i in range(6)])
    sb = beat_stats(biased)
    assert sb["complete_case_ok"] and sb["beat_complete_case"]["lb95"] > 0        # complete-case alone WOULD pass
    assert (not sb["zero_skips"]) and (not sb["adversarial_robust"])              # but there are skips + adv fails
    assert sb["VERDICT"] == "NOT_CONFIRMED", sb                                   # -> binding bar rejects it

    # ── 4. pin_is_sealed unit checks (path + symlink; DEV pin must NOT trip) ──
    assert pin_is_sealed(SEALED_PIN) and pin_is_sealed(os.path.join(REPO, SEALED_PIN))
    assert not pin_is_sealed(DEV_PIN)
    import tempfile
    tdir = tempfile.mkdtemp(prefix="paq_guard_selftest_")
    link = os.path.join(tdir, "innocent_looking_pin.json")
    os.symlink(os.path.join(REPO, SEALED_PIN), link)
    assert pin_is_sealed(link), "symlink to the sealed pin must be detected"

    # ── 5. GUARD-REFUSAL PROOF (subprocess; --guard-check never touches pin contents or GPU) ──
    py = sys.executable
    me = os.path.abspath(__file__)

    def run(argv, stdin=subprocess.DEVNULL):
        r = subprocess.run([py, me] + argv, stdin=stdin, capture_output=True, text=True, cwd=REPO, timeout=300)
        return r.returncode, r.stdout + r.stderr

    rc, out = run(["--pin", SEALED_PIN, "--cell", CELL, "--guard-check"])
    assert rc == GUARD_EXIT and "--authorized-final" in out and "SEALED-PIN GUARD" in out, (rc, out[-800:])
    print("  [guard-test 1] sealed pin WITHOUT --authorized-final -> REFUSED (exit 13)  ✓")

    rc, out = run(["--pin", SEALED_PIN, "--cell", CELL, "--guard-check", "--authorized-final"])
    assert rc == GUARD_EXIT and "TTY" in out, (rc, out[-800:])
    print("  [guard-test 2] sealed + --authorized-final but NON-INTERACTIVE stdin -> REFUSED (exit 13)  ✓")

    rc, out = run(["--pin", link, "--cell", CELL, "--guard-check"])
    assert rc == GUARD_EXIT, (rc, out[-800:])
    print("  [guard-test 3] SYMLINK to the sealed pin, no authorization -> REFUSED (exit 13)  ✓")

    rc, out = run(["--pin", SEALED_PIN, "--cell", CELL, "--guard-check", "--authorized-final", "--limit", "5"])
    assert rc == GUARD_EXIT and "--limit" in out, (rc, out[-800:])
    print("  [guard-test 4] sealed + --limit (partial sealed run) -> REFUSED (exit 13)  ✓")

    rc, out = run(["--pin", DEV_PIN, "--cell", CELL, "--guard-check"])
    assert rc == 0 and "NOT the sealed pin" in out, (rc, out[-800:])
    print("  [guard-test 5] DEV pin -> guard passes through (exit 0), no authorization needed  ✓")

    # typed-phrase checks need a real TTY on stdin -> use a pty
    import pty
    def pty_run(argv, typed):
        m, s = pty.openpty()
        p = subprocess.Popen([py, me] + argv, stdin=s, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, cwd=REPO)
        os.close(s)
        os.write(m, typed.encode() + b"\n")
        outb, _ = p.communicate(timeout=300)
        os.close(m)
        return p.returncode, outb.decode(errors="replace")

    rc, out = pty_run(["--pin", SEALED_PIN, "--cell", CELL, "--guard-check", "--authorized-final"],
                      "wrong phrase")
    assert rc == GUARD_EXIT and "mismatch" in out, (rc, out[-800:])
    print("  [guard-test 6] sealed + --authorized-final + TTY but WRONG phrase -> REFUSED (exit 13)  ✓")

    if os.path.exists(META):
        rc, out = pty_run(["--pin", SEALED_PIN, "--cell", CELL, "--guard-check", "--authorized-final"],
                          CONFIRM_PHRASE)
        assert rc == 0 and "GUARD_CHECK: PASSED" in out, (rc, out[-800:])
        print("  [guard-test 7] full authorization path viable (guard-check exits BEFORE any run)  ✓")
    else:
        print("  [guard-test 7] SKIPPED (frozen meta absent; authorized path requires it) — run --write-meta first")

    print("paq_sealed_final selftest: OK (cluster_lb95 degenerate+deterministic; single-cell == DEV-verdict "
          "clb EXACTLY; complete-case + adversarial imputation + verdict; sealed-pin guard REFUSES without "
          "--authorized-final, on symlinks, without a TTY, on wrong phrase, and on --limit; DEV pin passes)")


# ════════════════════════════════════════════════════════════════════════════════════════════════
# driver
# ════════════════════════════════════════════════════════════════════════════════════════════════

def preflight(docs, args, is_sealed):
    """BLIND (non-scoring) pin validation BEFORE any model forward, so a data problem aborts WITHOUT
    consuming the one-shot (Sol sign-off 2026-07-19): frozen pin-hash match, full doc/query schema, unique
    query ids, page-count envelope, and FULL image decodability. No accuracy is computed here -> reading
    structure/images does not touch the statistical test."""
    import glob as _glob
    import kg1_screen as K
    from PIL import Image
    problems = []
    # (0) bind the pin to the frozen expectation (redundant with the guard for the sealed pin; explicit here)
    fmeta = json.load(open(META)) if os.path.exists(META) else {}
    want_sha = (fmeta.get("sealed_set", {}).get("sha256") if is_sealed
                else fmeta.get("dev_reproduction_gate", {}).get("pin_sha256"))
    got_sha = _sha256_file(args.pin)
    if want_sha and got_sha != want_sha:
        problems.append(f"pin sha256 {got_sha[:16]}.. != frozen-meta expected {want_sha[:16]}..")
    seen_qids = set()
    for d in docs:
        dn = d.get("doc_name", "?")
        for f in ("doc_name", "queries", "page_images", "n_pages", "target_tokens"):
            if f not in d:
                problems.append(f"{dn}: missing doc field {f!r}")
        if "page_images" in d and "n_pages" in d and len(d["page_images"]) != d["n_pages"]:
            problems.append(f"{dn}: n_pages {d['n_pages']} != len(page_images) {len(d['page_images'])}")
        if d.get("n_pages", 0) > 110:
            problems.append(f"{dn}: n_pages {d.get('n_pages')} > 110 envelope")
        for q in d.get("queries", []):
            for qf in ("id", "question", "answer", "gold_page_indices"):
                if qf not in q:
                    problems.append(f"{dn}: a query is missing {qf!r}"); break
            qid = q.get("id")
            if qid is not None:
                if qid in seen_qids:
                    problems.append(f"{dn}: duplicate query id {qid!r}")
                seen_qids.add(qid)
        for p in d.get("page_images", []):
            fp = os.path.join(K.IMAGE_ROOT, p)
            if not os.path.exists(fp):
                problems.append(f"{dn}: missing image {p}")
            else:
                try:
                    Image.open(fp).verify()                    # decode-verify EVERY page (Sol #2)
                except Exception as e:                         # noqa: BLE001 (any decode failure aborts the run)
                    problems.append(f"{dn}: unreadable image {p} ({e})")
    # ColQwen/reader revision reliability (Sol #6): each model must have EXACTLY ONE cached snapshot ==
    # refs/main, so the online loader AND colqwen_loader_fix._ckpt_custom_text_proj's glob resolve the SAME,
    # recorded revision (no ambiguous glob, no mid-load drift). Abort-before-consuming if not.
    for mid in ("vidore/colqwen2-v1.0", "vidore/colqwen2-base", "Qwen/Qwen3-VL-8B-Instruct"):
        cbase = os.path.expanduser(f"~/.cache/huggingface/hub/models--{mid.replace('/', '--')}")
        snaps = sorted(os.path.basename(s) for s in _glob.glob(os.path.join(cbase, "snapshots", "*"))
                       if os.path.isdir(s))
        refp = os.path.join(cbase, "refs", "main")
        ref = open(refp).read().strip() if os.path.exists(refp) else None
        if len(snaps) != 1:
            problems.append(f"{mid}: expected exactly 1 cached snapshot, found {len(snaps)} {snaps} "
                            "(ambiguous resolved revision)")
        elif ref and snaps[0] != ref:
            problems.append(f"{mid}: cached snapshot {snaps[0][:12]} != refs/main {ref[:12]}")
    if problems:
        print(f"[preflight] FAILED ({len(problems)} problems) -> aborting WITHOUT consuming the test:", flush=True)
        for pr in problems[:25]:
            print(f"    - {pr}", flush=True)
        return False
    print(f"[preflight] OK: {len(docs)} docs / {sum(len(d['queries']) for d in docs)} queries; "
          "pin-sha bound, full schema, unique query ids, page-count envelope, ALL images decodable.", flush=True)
    return True


def write_manifest(docs, tag, args, is_sealed):
    """Provenance manifest bound to THIS run (Sol sign-off 2026-07-19): pin sha (+ match vs frozen meta),
    counts, frozen-component shas (+ meta agreement), the HASHED DEV-pass artifact, the ACTUAL resolved
    model revisions (cache refs/main), package versions incl. colpali-engine, env, budget recording."""
    import importlib.metadata as _md

    def _ver(pkg):
        try:
            return _md.version(pkg)
        except Exception:
            return None

    def _ref(model_id):                                        # ACTUAL resolved revision, not a glob-guess
        r = os.path.expanduser(f"~/.cache/huggingface/hub/models--{model_id.replace('/', '--')}/refs/main")
        return open(r).read().strip() if os.path.exists(r) else None

    fmeta = json.load(open(META)) if os.path.exists(META) else {}
    comp = {p: _sha256_file(p) for p in FROZEN_COMPONENTS}
    want_sha = (fmeta.get("sealed_set", {}).get("sha256") if is_sealed
                else fmeta.get("dev_reproduction_gate", {}).get("pin_sha256"))
    pin_sha = _sha256_file(args.pin)
    dvp = _paths("dev")["verdict"]
    devv = json.load(open(dvp)) if os.path.exists(dvp) else None
    man = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "mode": "SEALED" if is_sealed else "DEV",
        "pin": args.pin, "pin_sha256": pin_sha, "pin_sha_matches_frozen_meta": (want_sha == pin_sha),
        "cell": args.cell, "n_docs": len(docs), "n_queries": sum(len(d["queries"]) for d in docs),
        "budget_r": BUDGET, "scorer": SCORER, "seed": BOOT_SEED, "max_new": MAX_NEW,
        "component_sha256": comp, "component_sha_matches_frozen_meta": comp == fmeta.get("component_sha256"),
        "dev_pass_artifact": {
            "path": dvp, "sha256": _sha256_file(dvp) if os.path.exists(dvp) else None,
            "verdict": (devv or {}).get("VERDICT"),
            "paqkv": ((devv or {}).get("means_complete_case") or {}).get("paqkv"),
            "rf": ((devv or {}).get("means_complete_case") or {}).get("rf"),
            "beat": ((devv or {}).get("beat_complete_case") or {}).get("delta"),
            "DEV_REPRODUCED": ((devv or {}).get("dev_validation") or {}).get("DEV_REPRODUCED")},
        "models": {   # online-"main" loader; the recorded revision IS the actually-resolved commit (refs/main)
            "colqwen_adapter": {"id": "vidore/colqwen2-v1.0", "revision_main": _ref("vidore/colqwen2-v1.0")},
            "colqwen_base": {"id": "vidore/colqwen2-base", "revision_main": _ref("vidore/colqwen2-base")},
            "reader": {"id": "Qwen/Qwen3-VL-8B-Instruct", "revision_main": _ref("Qwen/Qwen3-VL-8B-Instruct")}},
        "package_versions": {p: _ver(p) for p in
                             ("transformers", "peft", "torch", "colpali-engine", "huggingface_hub")},
        "env": {k: os.environ.get(k) for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HUB_DISABLE_XET")},
        "env_note": "captured at manifest time (run start); colqwen_loader_fix pops HF offline + forces IPv4 "
                    "at its import during phase_rf_scores (the documented ColQwen2-online exception).",
        "budget_recording": "paqkv rows record vis_tokens/vis_sel_5/realized_frac_5 (5%-of-context); rf rows "
                            "record keep(pages)+n_pages (5%-of-pages) -> cross-granularity 5% auditable",
        "outputs": _paths(tag),
    }
    mpath = f"research/paq_sealed_final_{tag}_manifest.json"
    json.dump(man, open(mpath, "w"), indent=1)
    print(f"[manifest] wrote {mpath} (pin_sha_match={man['pin_sha_matches_frozen_meta']}, "
          f"component_sha_match={man['component_sha_matches_frozen_meta']})", flush=True)
    return man


def _lock():
    if os.path.exists(".haste_gpu.lock"):
        held = open(".haste_gpu.lock").read().strip()
        parts = held.split()
        pid = int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
        alive = False
        if pid is not None and pid != os.getpid():
            try:
                os.kill(pid, 0); alive = True          # signal ok -> process is alive
            except ProcessLookupError:
                alive = False                          # no such process -> stale lock
            except PermissionError:
                alive = True                           # exists but not ours to signal -> alive
        if alive:                                      # Sol sign-off 2026-07-19: contention is FATAL
            print(f"[lock] FATAL: GPU lock held by a LIVE process: {held!r}. Refusing to run concurrently "
                  f"(a co-resident GPU job could corrupt this one-shot). exit {LOCK_CONTENTION_EXIT}.", flush=True)
            sys.exit(LOCK_CONTENTION_EXIT)
        print(f"[lock] stale lock {held!r} (pid not alive) -> taking over.", flush=True)
    open(".haste_gpu.lock", "w").write(f"paq_sealed_final {os.getpid()} {time.time()}\n")
    return True


def run(args, is_sealed):
    tag = "sealed" if is_sealed else "dev"
    pin = json.load(open(args.pin))
    docs = [d for d in pin["docs"] if d["cell"] == args.cell]
    if args.limit:
        docs = docs[:args.limit]
    nq = sum(len(d["queries"]) for d in docs)
    print(f"[run] mode={tag.upper()} pin={args.pin} cell={args.cell} docs={len(docs)} q={nq} "
          f"r={BUDGET} scorer={SCORER}", flush=True)
    if args.verdict_only:
        compute_verdict(docs, tag, args, is_sealed)
        return
    if not preflight(docs, args, is_sealed):   # blind structural/image check; aborts WITHOUT consuming the test
        sys.exit(PREFLIGHT_FAIL_EXIT)
    made = _lock()
    try:
        write_manifest(docs, tag, args, is_sealed)   # provenance manifest bound to this run
        phase_rf_scores(docs, tag)     # ColQwen2 CORRECTED loader (online), freed before the reader
        phase_rf_read(docs, tag)       # fresh rf reads (kg1 reader), freed before the paqkv model
        phase_paqkv(docs, tag)         # the frozen paqc_spike paqkv@5% arm
    finally:
        if made and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")
    compute_verdict(docs, tag, args, is_sealed)


def main():
    ap = argparse.ArgumentParser(description="ONE-TOUCH sealed confirmatory harness (mmlongdoc scoped paper)")
    ap.add_argument("--pin", default=DEV_PIN, help=f"pin path (default DEV = {DEV_PIN})")
    ap.add_argument("--cell", default=CELL, choices=[CELL], help="benchmark cell (mmlongdoc-scoped)")
    ap.add_argument("--dev-validate", action="store_true", dest="dev_validate",
                    help="run on DEV and assert reproduction of the known numbers (skipped under --limit)")
    ap.add_argument("--authorized-final", action="store_true", dest="authorized_final",
                    help="HUMAN-ONLY: required (with interactive typed confirmation) for the sealed pin")
    ap.add_argument("--limit", type=int, default=0, help="restrict to the first N docs (DEV only)")
    ap.add_argument("--selftest", action="store_true", help="CPU selftest incl. the guard-refusal proof")
    ap.add_argument("--write-meta", action="store_true", dest="write_meta",
                    help="write the frozen-meta JSON (required BEFORE any GPU run)")
    ap.add_argument("--guard-check", action="store_true", dest="guard_check",
                    help="run ONLY the sealed-pin guard for --pin, then exit (no pin read, no GPU)")
    ap.add_argument("--verdict-only", action="store_true", dest="verdict_only",
                    help="recompute the verdict from existing row artifacts (CPU)")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.write_meta:
        write_meta()
        return

    is_sealed = pin_is_sealed(args.pin)
    sealed_guard(args, is_sealed)                        # exits 13/14 unless authorized (sealed only)
    if args.guard_check:
        if is_sealed:
            print("GUARD_CHECK: PASSED — authorization accepted; exiting WITHOUT reading the pin or "
                  "touching the GPU (guard-check mode).")
        else:
            print(f"GUARD_CHECK: {args.pin} is NOT the sealed pin — no authorization required. PASSED.")
        return

    if not os.path.exists(META):
        raise SystemExit(f"frozen meta {META} missing — run --write-meta first (discipline: meta BEFORE GPU).")
    verify_frozen_components(hard=is_sealed)
    if args.dev_validate and os.path.realpath(args.pin) != os.path.realpath(DEV_PIN):
        raise SystemExit("--dev-validate is only valid on the DEV pin")
    run(args, is_sealed)


if __name__ == "__main__":
    main()
