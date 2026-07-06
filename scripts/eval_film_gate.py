#!/usr/bin/env python3
"""FILM pivot gate — zero-train test of the D6 (reader-training) escape after G0.5 landed INDETERMINATE.

G0.5: prompting closes ~half the reader gap (Qwen3-8B full_plain 0.42 -> full_selfask 0.53), leaving a real
+0.12 residual to the oracle_multi 0.65 ceiling. Does data-centric reader-training capture that residual?
Test the RELEASED FILM-7B (Mistral-7B-Instruct-v0.2 + IN2 SFT) vs its EXACT backbone, on our harness, zero-train.
Pre-registered bar (film_gate_frozen_meta.json): FILM_best - Mistral_full_selfask >= +0.06 (CI-clean) -> fund a
scaled probe; FILM_best >= 0.53 -> immediate fund; else KILL -> boundary paper.

  CPU self-test:  python scripts/eval_film_gate.py --selftest
  Smoke (GPU):    python scripts/eval_film_gate.py --n 3 --smoke      (triggers ~30GB FILM+Mistral download)
  Full  (GPU):    python scripts/eval_film_gate.py --n 200 --out paper_results_film_gate.json --audit scratchpad/film_audit.jsonl
"""
import argparse, json, socket, sys
from pathlib import Path
import numpy as np

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT)); sys.path.insert(0, str(HASTE_ROOT / "scripts"))
from eval_g0_gate import build_read_messages, score_answer, G0_ANSWER_DIRECTIVE
from eval_g0_5_probe import SELFASK_DIRECTIVE

FILM_ID = "In2Training/FILM-7B"
MISTRAL_ID = "mistralai/Mistral-7B-Instruct-v0.2"
IMMEDIATE_FUND = 0.53   # FILM_best >= this (beats our 8B thinking reader's best prompt) -> fund
GO_MARGIN      = 0.06   # FILM_best - Mistral_full_selfask >= this (residual CI-lo), CI-clean -> scaled probe


def film_verdict(film, mistral, film_best_ci_lo_vs_mistral_selfask):
    """film/mistral: dict{full_plain, full_selfask, oracle_multi_plain}. Pre-registered decision."""
    film_best = max(film["full_plain"], film["full_selfask"])
    mistral_selfask = mistral["full_selfask"]
    margin = film_best - mistral_selfask
    if film_best >= IMMEDIATE_FUND:
        v = "IMMEDIATE_FUND (FILM_best >= 0.53 beats the 8B thinking reader's best prompt outright)"
    elif margin >= GO_MARGIN and film_best_ci_lo_vs_mistral_selfask > 0:
        v = "GO_scaled_probe (FILM beats its backbone's best prompt by >=+0.06 CI-clean -> fund a scaled Qwen3 IN2 probe)"
    elif margin <= 0:
        v = "KILL (FILM <= backbone best prompt -> released trained reader also fails to beat prompting -> boundary paper)"
    else:
        v = "MIDDLE->KILL_for_funding (0 < margin < +0.06 or CI touches 0; window too narrow for the recipe cost)"
    return {"film_best": film_best, "mistral_full_selfask": mistral_selfask, "margin": round(margin, 4),
            "ci_lo_vs_backbone_selfask": film_best_ci_lo_vs_mistral_selfask, "verdict": v,
            "film": film, "mistral": mistral}


def _selftest():
    checks = []
    def ck(c, l): checks.append((bool(c), l))
    F = {"full_plain": 0.40, "full_selfask": 0.55, "oracle_multi_plain": 0.60}
    M = {"full_plain": 0.30, "full_selfask": 0.40, "oracle_multi_plain": 0.55}
    ck(film_verdict(F, M, 0.05)["verdict"].startswith("IMMEDIATE_FUND"), "FILM_best 0.55>=0.53 -> immediate fund")
    F2 = {"full_plain": 0.40, "full_selfask": 0.49, "oracle_multi_plain": 0.60}
    ck(film_verdict(F2, M, 0.02)["verdict"].startswith("GO_scaled"), "FILM 0.49 - Mistral 0.40 = +0.09 CI-clean -> GO")
    ck(film_verdict(F2, M, -0.01)["verdict"].startswith("MIDDLE"), "same margin but CI touches 0 -> middle/kill")
    F3 = {"full_plain": 0.38, "full_selfask": 0.42, "oracle_multi_plain": 0.60}
    ck(film_verdict(F3, M, 0.0)["verdict"].startswith("MIDDLE"), "FILM_best 0.42 - Mistral 0.40 = +0.02 in (0,0.06) -> middle")
    F4 = {"full_plain": 0.35, "full_selfask": 0.38, "oracle_multi_plain": 0.55}
    ck(film_verdict(F4, M, 0.0)["verdict"].startswith("KILL"), "FILM 0.38 <= Mistral selfask 0.40 -> KILL")
    ck(score_answer("unanswerable", ["X"])["refused"] is True, "refusal-first reused")
    ck("bridge" in SELFASK_DIRECTIVE, "selfask directive imported")
    n_ok = sum(1 for c in checks if c[0])
    print(f"eval_film_gate self-test: {n_ok}/{len(checks)} passed")
    for ok, l in checks:
        if not ok: print(f"  FAIL: {l}")
    return n_ok == len(checks)


def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--target-ctx", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--out", type=str, default="paper_results_film_gate.json")
    ap.add_argument("--audit", type=str, default=None)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    _ipv4()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import eval_o12_matched_budget as H
    import eval_o13_arms as O
    from r3_recall_prepilot import load_musique_2hop
    from r3_reader_pilot import oracle_multi_score_vec
    from eval_helmet_pilot import load_pg19_filler

    n = 3 if args.smoke else args.n
    audit = open(HASTE_ROOT / args.audit, "w") if args.audit else None
    print(f"FILM pivot gate | FILM={FILM_ID} | backbone={MISTRAL_ID} | n={n}", flush=True)

    ref_tok = AutoTokenizer.from_pretrained(MISTRAL_ID)
    filler_texts = load_pg19_filler(ref_tok)
    filler_pool = [ft[i:i+300] for ft in filler_texts for i in range(0, min(len(ft), 8000), 300)]
    rng = np.random.default_rng(args.seed)
    trials, excluded = load_musique_2hop(n, ref_tok, filler_pool, rng, args.target_ctx, args.budget)
    print(f"  MuSiQue-2hop: {len(trials)} trials ({excluded} excluded)", flush=True)

    def ctx_text(P, idxs): return "\n".join(f"Passage {i+1}: {P[i]}" for i in sorted(idxs))
    def full_text(P): return "\n".join(f"Passage {i+1}: {p}" for i, p in enumerate(P))

    # precompute oracle_multi selection (base-independent) per trial
    om_idx = []
    for t in trials:
        _, idx = O.select_passages_by_score(t["passages"], oracle_multi_score_vec(len(t["passages"]), t["gold_indices"]), ref_tok, args.budget)
        om_idx.append(idx)

    def run_reader(model_id, tag):
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=H.DTYPE, attn_implementation="sdpa").to(H.DEVICE).eval()
        @torch.no_grad()
        def read(ctx, t, directive, cell):
            enc = tok.apply_chat_template(build_read_messages(H.INSTRUCTION, ctx, t["question"], directive),
                                          tokenize=True, add_generation_prompt=True, return_tensors="pt", return_dict=True)
            ids = enc["input_ids"].to(H.DEVICE); mask = enc["attention_mask"].to(H.DEVICE)
            out = mdl.generate(ids, attention_mask=mask, max_new_tokens=128, do_sample=False,
                               pad_token_id=(tok.pad_token_id or tok.eos_token_id))
            pred = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip()
            s = score_answer(pred, t["answers"])
            if audit is not None:
                audit.write(json.dumps({"reader": tag, "cell": cell, "gold": t["answers"], "pred": pred[:90],
                                        "em": s["em"], "refused": s["refused"]}) + "\n")
            return s["em"]
        cells = {"full_plain": [], "full_selfask": [], "oracle_multi_plain": []}
        for i, t in enumerate(trials):
            P = t["passages"]
            cells["full_plain"].append(read(full_text(P), t, G0_ANSWER_DIRECTIVE, "full_plain"))
            cells["full_selfask"].append(read(full_text(P), t, SELFASK_DIRECTIVE, "full_selfask"))
            cells["oracle_multi_plain"].append(read(ctx_text(P, om_idx[i]), t, G0_ANSWER_DIRECTIVE, "oracle_multi_plain"))
        del mdl; torch.cuda.empty_cache()
        return cells

    print("  loading FILM-7B (downloads ~15GB if absent)...", flush=True)
    film_cells = run_reader(FILM_ID, "FILM")
    print("  loading Mistral-7B-Instruct-v0.2 backbone (downloads ~15GB if absent)...", flush=True)
    mistral_cells = run_reader(MISTRAL_ID, "Mistral")
    if audit is not None:
        audit.close()

    def mean(a): return float(np.mean(a)) if a else 0.0
    film = {k: mean(v) for k, v in film_cells.items()}
    mistral = {k: mean(v) for k, v in mistral_cells.items()}
    # paired CI: FILM_best_arm vs Mistral full_selfask
    film_best_arm = "full_selfask" if film["full_selfask"] >= film["full_plain"] else "full_plain"
    ci = H.paired_delta_ci(film_cells[film_best_arm], mistral_cells["full_selfask"], seed=args.seed)
    v = film_verdict(film, mistral, ci["ci_lo"])
    out = {"film": film, "mistral": mistral, "film_best_arm": film_best_arm, "paired_ci_vs_backbone_selfask": ci,
           "verdict": v,
           "_meta": {"FILM": FILM_ID, "backbone": MISTRAL_ID, "n": len(trials), "excluded": excluded,
                     "budget": args.budget, "seed": args.seed, "commit": H.git_commit(), "smoke": args.smoke,
                     "frozen_meta": "film_gate_frozen_meta.json"}}
    json.dump(out, open(HASTE_ROOT / args.out, "w"), indent=2, default=str)
    print("\n=== FILM pivot gate (MuSiQue-2hop @16K) ===")
    print("  FILM:", {k: round(x, 3) for k, x in film.items()})
    print("  Mistral:", {k: round(x, 3) for k, x in mistral.items()})
    print("  paired (FILM_best - Mistral_selfask):", {k: round(vv, 4) if isinstance(vv, float) else vv for k, vv in ci.items()})
    print("  verdict:", v["verdict"])
    print(f"  -> {HASTE_ROOT / args.out}")


if __name__ == "__main__":
    main()
