#!/usr/bin/env python3
"""G0 — BASED pre-build reader-ceiling gate (LEAN+D3 scope). ZERO-TRAIN.

Answers, in ONE run, the questions that decide the whole post-D1 portfolio (design note
research/design_notes/d1dead_repick_2026-07-05.md + g0_frozen_meta.json), via the frozen MECE tree in
g0_verdict.py:
  - Does the MuSiQue-2hop opening SURVIVE a working reader (Qwen2.5-7B-Instruct)?          [gates 1-3]
  - Does a FREE thinking reader (Qwen3-8B-thinking) close the recognition gap for free?    [gate 4]
  - Is D3 (answer-attention retriever) alive, DE-CONFOUNDED of answer-token leakage?        [gate 6]
  - Is D7 (precision / minimal-context reading) alive?                                      [gate 7]
  - Decoder-native escape hatch (sp_qattn vs rerank at 7B)?                                 [gate 8]

READER-EVAL PROTOCOL amended 2026-07-06 (Fable review of the metric-invalidity finding; validity grounds,
thresholds unchanged): (i) concise + explicit-'unanswerable' instruction so substring-EM is valid on chatty
instruct models and refusals don't false-positive; refusal checked FIRST in scoring. (ii) MAX_GEN 128
(non-thinking) / 2048 (thinking) + record hit_cap. (iii) gate-3 ceiling = oracle_multi (perfect selection
for a faithful 2-hop reader = BOTH hop passages). (iv) R_think ceiling = its own oracle_multi. (v) refusal
rate per arm + token-F1/normalized-EM secondaries + a human audit of raw generations. (vi) a R_base+CoT-on-
full diagnostic cell. (vii) the D3 probe scores ans_hop by SELECT-BY-BUDGET (comparable to rerank_ans_hop),
not sink-vulnerable argmax-top-1.

The run is HUMAN-GATED. Prereqs: 7B heads derived (retrieval_heads_qwen25_7b.json); GPU-SMOKE --n 3 --smoke
first; hold the flock; force IPv4; detached + poll.

  CPU self-test:  python scripts/eval_g0_gate.py --selftest
  Smoke (GPU):    HASTE_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct python scripts/eval_g0_gate.py --n 3 --smoke
  Full  (GPU):    HASTE_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct python scripts/eval_g0_gate.py --n 200 \
                    --out paper_results_g0_lean_musique.json --audit scratchpad/g0_audit.jsonl
"""
import argparse, json, re, socket, sys
from pathlib import Path
from collections import Counter
import numpy as np

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT)); sys.path.insert(0, str(HASTE_ROOT / "scripts"))
from g0_verdict import g0_verdict   # pure (no torch); the frozen MECE verdict tree

R_BASE_ID  = "Qwen/Qwen2.5-7B-Instruct"
R_THINK_ID = "Qwen/Qwen3-8B"
NONTHINK_MAX_GEN = 128
THINK_MAX_GEN    = 2048

G0_ANSWER_DIRECTIVE = (" Give ONLY the answer entity or phrase, as briefly as possible, with no explanation. "
                       "If the passages do not contain the answer, reply exactly: unanswerable")
G0_NOCTX_DIRECTIVE = (" Give ONLY the answer entity or phrase, as briefly as possible, with no explanation. "
                      "If you do not know, reply exactly: unanswerable")
G0_COT_DIRECTIVE = (" Reason step by step. Then on a FINAL line write exactly 'Answer: <entity>' "
                    "(or 'Answer: unanswerable').")


# ══════════════════════════════════════════════════════════════════════════════
# PURE LOGIC (CPU-testable; no model, no GPU)
# ══════════════════════════════════════════════════════════════════════════════

def mask_answer_in_passage(passage, answers):
    """De-confound the D3 answer-attention probe: remove the literal answer string(s) so answer-conditioned
    attention cannot fire on a lexical copy. Case-insensitive, longest-first, neutral placeholder."""
    out = passage
    for a in sorted((a for a in answers if a and a.strip()), key=len, reverse=True):
        out = re.compile(re.escape(a.strip()), re.IGNORECASE).sub("[ENTITY]", out)
    return out


def parse_thinking_output(text):
    """Qwen3 thinking: '<think> ... </think> answer' -> (answer, had_close). No close tag -> (whole, False)."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    return text.strip(), False


def parse_cot_answer(text):
    """Extract the answer after the final 'Answer:' line of a CoT generation (fallback: whole text)."""
    m = list(re.finditer(r"answer\s*:\s*(.+)", text, re.IGNORECASE))
    return m[-1].group(1).strip() if m else text.strip()


def rerank_top1_indices(rerank_scores):
    return [int(np.argmax(rerank_scores))]


def build_read_messages(instruction, context_text, question, directive=G0_ANSWER_DIRECTIVE):
    """Chat messages for an instruct/thinking reader. Concise+'unanswerable' directive appended so
    substring-EM is valid and refusals are explicit. Empty context_text -> noctx (no passages block)."""
    head = f"{instruction}{directive}"
    body = f"{head}\n\n{context_text}\n\nQuestion: {question}" if context_text else f"{head}\n\nQuestion: {question}"
    return [{"role": "user", "content": body}]


def _norm(s):
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def token_f1(pred, gold):
    p, g = Counter(_norm(pred).split()), Counter(_norm(gold).split())
    if not p or not g:
        return 0.0
    overlap = sum((p & g).values())
    if overlap == 0:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def score_answer(pred, answers):
    """Refusal FIRST (bare/prefixed 'unanswerable' -> refused, em=0) so a hedge naming the entity cannot
    false-positive. Then contains-EM over answers∪aliases (primary) + normalized-exact + max token-F1."""
    p = pred.strip().lower()
    if p == "unanswerable" or p.startswith("unanswerable"):
        return {"refused": True, "em": 0.0, "squad_em": 0.0, "f1": 0.0}
    ans = [a for a in answers if a and a.strip()]
    em = 1.0 if any(a.strip().lower() in pred.lower() for a in ans) else 0.0
    sem = 1.0 if any(_norm(a) == _norm(pred) for a in ans) else 0.0
    f1 = max((token_f1(pred, a) for a in ans), default=0.0)
    return {"refused": False, "em": em, "squad_em": sem, "f1": f1}


def run_ircot(question, n_passages, retrieve_fn, reason_fn, max_steps=4, k=4, max_passages=12):
    """Minimal faithful IRCoT: retrieve -> reason -> (reasoning drives next retrieval) until an answer is
    declared or max_steps. retrieve_fn(query, exclude)->ranked idxs; reason_fn(collected,q,cot)->sentence.
    n_forward = n_steps reasoning gens + 1 final answer gen."""
    collected, cot, query, steps = [], [], question, 0
    for step in range(max_steps):
        steps = step + 1
        for idx in retrieve_fn(query, set(collected))[:k]:
            if idx not in collected and len(collected) < max_passages:
                collected.append(int(idx))
        sentence = reason_fn(collected, question, cot)
        cot.append(sentence)
        if re.search(r"answer is|the answer:|so the answer", sentence.lower()) or step == max_steps - 1:
            break
        query = sentence
    return {"collected": sorted(collected), "cot": cot, "n_steps": steps, "n_forward": steps + 1}


def build_verdict_inputs(rbase_arms, rerank_ans_hop, sp_qattn_ans_hop, opening_ci_lo, full_refusal_rate,
                         think_full, think_oracle_multi, answer_masked_ans_hop, question_ans_hop,
                         think_oracle_answer_only=None, escalated=False):
    """Map harness arm means -> the EXACT keys g0_verdict expects (CPU-tested round-trip). Short arm names
    ('rerank','ircot','rerank_top1') -> verdict '*_em' names. gate-3 ceiling = oracle_multi."""
    rb = {
        "full": rbase_arms["full"], "noctx": rbase_arms["noctx"],
        "oracle_answer_only": rbase_arms["oracle_answer_only"], "oracle_multi": rbase_arms["oracle_multi"],
        "full_refusal_rate": full_refusal_rate,
        "rerank_em": rbase_arms["rerank"], "ircot_em": rbase_arms["ircot"],
        "rerank_ans_hop": rerank_ans_hop, "sp_qattn_ans_hop": sp_qattn_ans_hop,
        "rerank_top1_em": rbase_arms["rerank_top1"], "rerank_budget_em": rbase_arms["rerank"],
        "opening_ci_lo": opening_ci_lo,
    }
    return {
        "R_base": rb,
        "R_think": {"full": think_full, "oracle_multi": think_oracle_multi,
                    "oracle_answer_only": think_oracle_answer_only},
        "attn_probe": {"answer_masked_ans_hop": answer_masked_ans_hop, "question_ans_hop": question_ans_hop},
        "escalated": escalated,
    }


# ══════════════════════════════════════════════════════════════════════════════
# CPU SELF-TEST
# ══════════════════════════════════════════════════════════════════════════════

def _selftest():
    checks = []
    def ck(cond, label): checks.append((bool(cond), label))

    # answer-masking
    m = mask_answer_in_passage("Steve Hillage founded it; Steve HILLAGE was English.", ["Steve Hillage"])
    ck("Steve Hillage" not in m and "[ENTITY]" in m, "mask removes answer (all occ, case-insensitive)")
    ck("Bombardier" not in mask_answer_in_passage("Bombardier Aerospace.", ["Bombardier Aerospace", "Bombardier"]),
       "mask longest-first, no leftover")

    # thinking / cot parse
    ck(parse_thinking_output("<think>x</think>Paris")[0] == "Paris", "thinking strips </think>")
    ck(parse_thinking_output("no tags")[1] is False, "thinking fallback flagged")
    ck(parse_cot_answer("step1. step2.\nAnswer: Cologne") == "Cologne", "cot parses final Answer:")

    # scoring: refusal FIRST (the hedge false-positive the metric-fix targets)
    ck(score_answer("unanswerable", ["Mike Medavoy"]) == {"refused": True, "em": 0.0, "squad_em": 0.0, "f1": 0.0},
       "bare 'unanswerable' -> refused, em 0")
    ck(score_answer("unanswerable, though Mike Medavoy is mentioned", ["Mike Medavoy"])["refused"] is True,
       "prefixed 'unanswerable...' -> refused (no hedge FP)")
    ck(score_answer("Bombardier Aerospace", ["Bombardier"])["em"] == 1.0, "concise answer contains gold -> em 1")
    ck(score_answer("Paris", ["Cologne"])["em"] == 0.0, "wrong concise answer -> em 0")
    ck(score_answer("Cologne", ["Cologne"])["squad_em"] == 1.0, "normalized-exact secondary")
    ck(abs(token_f1("Cabo Delgado Province", "Cabo Delgado") - 0.8) < 0.01, "token_f1 partial overlap")

    # rerank_top1 + chat messages
    ck(rerank_top1_indices(np.array([0.1, 0.9, 0.3])) == [1], "rerank_top1 argmax")
    msgs = build_read_messages("Answer.", "Passage 1: X.", "Who?")
    ck("Who?" in msgs[0]["content"] and "Passage 1: X." in msgs[0]["content"]
       and "unanswerable" in msgs[0]["content"], "read msg embeds ctx+q+concise directive")
    ck("Passage" not in build_read_messages("Answer.", "", "Who?", G0_NOCTX_DIRECTIVE)[0]["content"],
       "noctx msg has no passage block")

    # IRCoT control
    def retrieve_fn(query, exclude):
        rank = [5, 3] if "bridgex" in query.lower() else ([0, 1] if "alpha" in query.lower() else [0])
        return [i for i in rank if i not in exclude]
    calls = {"n": 0}
    def reason_fn(c, q, cot):
        calls["n"] += 1
        return "The first hop is bridgeX." if calls["n"] == 1 else "So the answer is Y."
    r = run_ircot("find alpha then bridgeX", 10, retrieve_fn, reason_fn, max_steps=4, k=4)
    ck(5 in r["collected"], "IRCoT reasoning re-query reaches the bridge passage")
    ck(r["n_steps"] == 2 and r["n_forward"] == 3, "IRCoT stops on answer; n_forward=n_steps+1")
    ck(len(run_ircot("q", 100, lambda q, e: list(range(100)), lambda c, q, ct: "x",
                     max_steps=5, k=50, max_passages=12)["collected"]) <= 12, "IRCoT max_passages cap")

    # harness->verdict round-trip (the key-drift the smoke caught) with the AMENDED keys
    fake = {"full": 0.45, "noctx": 0.08, "oracle_answer_only": 0.30, "oracle_multi": 0.67,
            "bm25": 0.13, "dense": 0.20, "rerank": 0.30, "rerank_top1": 0.30, "ircot": 0.25}
    vi = build_verdict_inputs(fake, 0.55, 0.12, 0.12, 0.10, 0.55, 0.70, 0.40, 0.38)
    try:
        ck(g0_verdict(vi, "LEAN")["terminal"]["gate"] == "post-8", "round-trip runs; post-8")
    except Exception as e:
        ck(False, f"round-trip raised {type(e).__name__}: {e}")

    n_ok = sum(1 for c in checks if c[0])
    print(f"eval_g0_gate pure-logic self-test: {n_ok}/{len(checks)} passed")
    for ok, label in checks:
        if not ok:
            print(f"  FAIL: {label}")
    return n_ok == len(checks)


# ══════════════════════════════════════════════════════════════════════════════
# GPU MAIN  (HUMAN-GATED — smoke tiny first)
# ══════════════════════════════════════════════════════════════════════════════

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
    ap.add_argument("--ircot-steps", type=int, default=4)
    ap.add_argument("--out", type=str, default="paper_results_g0_lean_musique.json")
    ap.add_argument("--audit", type=str, default=None, help="jsonl path to dump raw generations for the human audit")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if _selftest() else 1)
    _ipv4()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from rank_bm25 import BM25Okapi
    import eval_o12_matched_budget as H
    import eval_o13_arms as O
    from r3_recall_prepilot import load_musique_2hop
    from r3_reader_pilot import oracle_multi_score_vec
    from eval_helmet_pilot import load_pg19_filler

    n = 3 if args.smoke else args.n
    audit = open(HASTE_ROOT / args.audit, "w") if args.audit else None
    print(f"G0 LEAN+D3 (amended metric) | R_base={R_BASE_ID} | R_think={R_THINK_ID} | n={n} | budget={args.budget}", flush=True)

    ref_tok = AutoTokenizer.from_pretrained(R_BASE_ID)
    filler_texts = load_pg19_filler(ref_tok)
    filler_pool = [ft[i:i+300] for ft in filler_texts for i in range(0, min(len(ft), 8000), 300)]
    rng = np.random.default_rng(args.seed)
    trials, excluded = load_musique_2hop(n, ref_tok, filler_pool, rng, args.target_ctx, args.budget)
    print(f"  MuSiQue-2hop: {len(trials)} trials ({excluded} excluded golds>{args.budget})", flush=True)

    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)
    sbert, _ = O.load_dense_model()

    def sel_indices(P, score_vec):
        _, chosen = O.select_passages_by_score(P, score_vec, ref_tok, args.budget)
        return chosen
    def ctx_text(P, idxs):
        return "\n".join(f"Passage {i+1}: {P[i]}" for i in sorted(idxs))
    def full_text(P):
        return "\n".join(f"Passage {i+1}: {p}" for i, p in enumerate(P))

    per_trial = []
    for t in trials:
        P = t["passages"]
        bm = BM25Okapi([p.lower().split() for p in P]); bm_s = bm.get_scores(t["question"].lower().split())
        dn_s = np.array(O.dense_passage_scores(sbert, P, t["question"]))
        rr_s = np.array(reranker.predict([(t["question"], p) for p in P]))
        arms = {"bm25": sel_indices(P, bm_s), "dense": sel_indices(P, dn_s), "rerank": sel_indices(P, rr_s),
                "rerank_top1": rerank_top1_indices(rr_s),
                "oracle_answer_only": sel_indices(P, oracle_multi_score_vec(len(P), t["answer_gold_indices"])),
                "oracle_multi": sel_indices(P, oracle_multi_score_vec(len(P), t["gold_indices"]))}
        per_trial.append({"arms": arms, "trial": t})

    def load_reader(mid):
        tok = AutoTokenizer.from_pretrained(mid)
        mdl = AutoModelForCausalLM.from_pretrained(mid, dtype=H.DTYPE, attn_implementation="sdpa").to(H.DEVICE).eval()
        return tok, mdl

    @torch.no_grad()
    def generate(tok, mdl, messages, thinking=False, max_new=None):
        enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True,
                                      **({"enable_thinking": True} if thinking else {}))
        ids = enc["input_ids"].to(H.DEVICE); mask = enc["attention_mask"].to(H.DEVICE)
        mnt = max_new if max_new is not None else (THINK_MAX_GEN if thinking else NONTHINK_MAX_GEN)
        out = mdl.generate(ids, attention_mask=mask, max_new_tokens=mnt, do_sample=False,
                           pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        hit_cap = (out.shape[1] - ids.shape[1]) >= mnt
        gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        if thinking:
            ans, had = parse_thinking_output(gen)
            return ans, {"hit_cap": hit_cap, "had_think_close": had, "raw": gen}
        return gen.strip(), {"hit_cap": hit_cap, "had_think_close": True, "raw": gen}

    def read(tok, mdl, ctx, t, thinking=False, directive=G0_ANSWER_DIRECTIVE, cot=False, arm="", reader=""):
        d = G0_COT_DIRECTIVE if cot else directive
        pred, info = generate(tok, mdl, build_read_messages(H.INSTRUCTION, ctx, t["question"], d),
                              thinking=thinking, max_new=(512 if cot else None))   # CoT needs room to reach 'Answer:'
        if cot:
            pred = parse_cot_answer(pred)
        s = score_answer(pred, t["answers"]); s["hit_cap"] = info["hit_cap"]; s["had_think_close"] = info["had_think_close"]
        if audit is not None:
            audit.write(json.dumps({"reader": reader, "arm": arm, "q": t["question"], "gold": t["answers"],
                                    "pred": pred, "raw": info["raw"][:400], "em": s["em"], "refused": s["refused"],
                                    "hit_cap": info["hit_cap"], "had_think_close": info["had_think_close"]}) + "\n")
        return s

    def run_ircot_reader(tok, mdl, P, t):
        bm = BM25Okapi([p.lower().split() for p in P])
        def retrieve_fn(query, exclude):
            return [int(i) for i in np.argsort(-bm.get_scores(query.lower().split()))]
        def reason_fn(collected, question, cot):
            prompt = (f"{ctx_text(P, collected)}\n\nQuestion: {question}\nReasoning so far: {' '.join(cot)}\n"
                      f"Write ONE next reasoning step; if you can answer, start it 'So the answer is'.")
            return generate(tok, mdl, [{"role": "user", "content": prompt}], max_new=64)[0]
        r = run_ircot(t["question"], len(P), retrieve_fn, reason_fn, max_steps=args.ircot_steps)
        s = read(tok, mdl, ctx_text(P, r["collected"]), t, arm="ircot", reader="R_base")   # concise final answer
        return s, r["n_forward"]

    def ans_hop_hit(idxs, agi):
        return 1.0 if (set(idxs) & set(agi)) else 0.0

    ARMS = ("full", "noctx", "oracle_answer_only", "oracle_multi", "bm25", "dense", "rerank", "rerank_top1",
            "ircot", "cot_full")
    acc = {a: [] for a in ARMS}; refus = {a: [] for a in ARMS}; f1s = {a: [] for a in ARMS}
    ircot_forwards = []; ans_hop = {"rerank": [], "sp_qattn": []}

    # ── R_base arms ──
    print("  loading R_base...", flush=True)
    tb, mb = load_reader(R_BASE_ID)
    def rec(name, s):
        acc[name].append(s["em"]); refus[name].append(1.0 if s["refused"] else 0.0); f1s[name].append(s["f1"])
    for pt in per_trial:
        t, P, arms = pt["trial"], pt["trial"]["passages"], pt["arms"]
        rec("full", read(tb, mb, full_text(P), t, arm="full", reader="R_base"))
        rec("noctx", read(tb, mb, "", t, directive=G0_NOCTX_DIRECTIVE, arm="noctx", reader="R_base"))
        for a in ("oracle_answer_only", "oracle_multi", "bm25", "dense", "rerank", "rerank_top1"):
            rec(a, read(tb, mb, ctx_text(P, arms[a]), t, arm=a, reader="R_base"))
        s_ir, nf = run_ircot_reader(tb, mb, P, t); rec("ircot", s_ir); ircot_forwards.append(nf)
        rec("cot_full", read(tb, mb, full_text(P), t, cot=True, arm="cot_full", reader="R_base"))   # diagnostic
        ans_hop["rerank"].append(ans_hop_hit(arms["rerank"], t["answer_gold_indices"]))

    # ── sp_qattn escape hatch + D3 de-confounded probe — EAGER, 7B heads ──
    print("  sp_qattn + D3 probe (eager, 7B heads)...", flush=True)
    heads, thr, n_heads = O.load_retrieval_heads()
    probe = {"answer_masked_ans_hop": [], "question_ans_hop": []}
    mb.set_attn_implementation("eager")
    try:
        for pt in per_trial:
            t, P = pt["trial"], pt["trial"]["passages"]; agi = t["answer_gold_indices"]
            # sp_qattn: question->context, pick {hop1, hop2}
            ctx_ids, spans = H._passage_token_spans(P, tb)
            s1 = O.score_context_qattn(mb, ctx_ids, tb.encode(f"\nQuestion: {t['question']}\nAnswer:", add_special_tokens=False), heads)
            ps1 = np.array(O.passage_scores_from_token_scores(s1, spans)); hop1 = int(np.argmax(ps1))
            hop2 = next((int(i) for i in np.argsort(-ps1) if int(i) != hop1), hop1)
            ans_hop["sp_qattn"].append(ans_hop_hit({hop1, hop2}, agi))
            # D3 probe on the answer-MASKED context; SELECT-BY-BUDGET recall (comparable to rerank_ans_hop)
            Pm = [mask_answer_in_passage(p, t["answers"]) for p in P]
            ctx_m, spans_m = H._passage_token_spans(Pm, tb)
            ans_str = t["answers"][0] if t["answers"] else ""
            sa = np.array(O.passage_scores_from_token_scores(
                O.score_context_qattn(mb, ctx_m, tb.encode(f"\nAnswer: {ans_str}", add_special_tokens=False), heads), spans_m))
            sq = np.array(O.passage_scores_from_token_scores(
                O.score_context_qattn(mb, ctx_m, tb.encode(f"\nQuestion: {t['question']}\nAnswer:", add_special_tokens=False), heads), spans_m))
            _, chosen_a = O.select_passages_by_score(Pm, sa, tb, args.budget)
            _, chosen_q = O.select_passages_by_score(Pm, sq, tb, args.budget)
            probe["answer_masked_ans_hop"].append(ans_hop_hit(chosen_a, agi))
            probe["question_ans_hop"].append(ans_hop_hit(chosen_q, agi))
    finally:
        mb.set_attn_implementation("sdpa")
    del mb; torch.cuda.empty_cache()

    # ── R_think (free-lunch adversary): full + oracle_multi (its ceiling) + oracle_answer_only (secondary) ──
    print("  loading R_think (Qwen3-8B thinking)...", flush=True)
    tt, mt = load_reader(R_THINK_ID)
    think = {"full": [], "oracle_multi": [], "oracle_answer_only": []}
    think_refus = {"full": [], "oracle_multi": []}; think_nocap = {"full": [], "oracle_multi": []}
    for pt in per_trial:
        t, P, arms = pt["trial"], pt["trial"]["passages"], pt["arms"]
        sf = read(tt, mt, full_text(P), t, thinking=True, arm="full", reader="R_think")
        sm = read(tt, mt, ctx_text(P, arms["oracle_multi"]), t, thinking=True, arm="oracle_multi", reader="R_think")
        sa = read(tt, mt, ctx_text(P, arms["oracle_answer_only"]), t, thinking=True, arm="oracle_answer_only", reader="R_think")
        think["full"].append(sf["em"]); think["oracle_multi"].append(sm["em"]); think["oracle_answer_only"].append(sa["em"])
        think_refus["full"].append(1.0 if sf["refused"] else 0.0); think_refus["oracle_multi"].append(1.0 if sm["refused"] else 0.0)
        think_nocap["full"].append(0.0 if sf["had_think_close"] else 1.0)   # no </think> emitted = think-truncated
        think_nocap["oracle_multi"].append(0.0 if sm["had_think_close"] else 1.0)
    del mt; torch.cuda.empty_cache()
    if audit is not None:
        audit.close()

    # ── aggregate + verdict ──
    def mean(a): return float(np.mean(a)) if a else 0.0
    R_base = {a: mean(acc[a]) for a in ARMS}
    rerank_ans_hop = mean(ans_hop["rerank"]); sp_qattn_ans_hop = mean(ans_hop["sp_qattn"])
    best_arm = max(("full", "rerank", "ircot"), key=lambda a: R_base[a])
    open_ci = H.paired_delta_ci(acc["oracle_multi"], acc[best_arm], seed=args.seed)   # ceiling = oracle_multi
    verdict_inputs = build_verdict_inputs(
        R_base, rerank_ans_hop, sp_qattn_ans_hop, open_ci["ci_lo"], mean(refus["full"]),
        mean(think["full"]), mean(think["oracle_multi"]),
        mean(probe["answer_masked_ans_hop"]), mean(probe["question_ans_hop"]),
        think_oracle_answer_only=mean(think["oracle_answer_only"]), escalated=False)
    v = g0_verdict(verdict_inputs, scope="LEAN")

    out = {
        "verdict_inputs": verdict_inputs, "verdict": v,
        "diagnostics": {
            "R_base_arm_em": R_base, "R_base_refusal_rate": {a: mean(refus[a]) for a in ARMS},
            "R_base_f1": {a: mean(f1s[a]) for a in ARMS},
            "R_think": {"full": mean(think["full"]), "oracle_multi": mean(think["oracle_multi"]),
                        "oracle_answer_only": mean(think["oracle_answer_only"]),
                        "refusal_full": mean(think_refus["full"]), "refusal_oracle_multi": mean(think_refus["oracle_multi"]),
                        "think_truncated_full": mean(think_nocap["full"]), "think_truncated_oracle_multi": mean(think_nocap["oracle_multi"])},
            "recall": {"rerank_ans_hop": rerank_ans_hop, "sp_qattn_ans_hop": sp_qattn_ans_hop},
            "probe": {"answer_masked_ans_hop": mean(probe["answer_masked_ans_hop"]), "question_ans_hop": mean(probe["question_ans_hop"])},
            "ircot_mean_forwards": mean(ircot_forwards), "opening_best_baseline": best_arm, "opening_delta_ci": open_ci,
            "cot_full_em": R_base["cot_full"],
            "just_use_thinking_absolute": {"R_think_full": mean(think["full"]),
                                           "R_base_oracle_multi": R_base["oracle_multi"],
                                           "delta": mean(think["full"]) - R_base["oracle_multi"]},
        },
        "_meta": {"scope": "LEAN+D3", "metric": "amended-2026-07-06 (concise+unanswerable, refusal-first, MAX_GEN 128/2048, gate3=oracle_multi)",
                  "R_base": R_BASE_ID, "R_think": R_THINK_ID, "n": len(trials), "excluded_golds_over_budget": excluded,
                  "budget": args.budget, "seed": args.seed, "target_ctx": args.target_ctx,
                  "heads": str(O.RETRIEVAL_HEADS_PATH.name), "n_heads": n_heads, "commit": H.git_commit(),
                  "smoke": args.smoke, "audit": args.audit, "frozen_meta": "g0_frozen_meta.json (LEAN+D3, amended 2026-07-06)"},
    }
    json.dump(out, open(HASTE_ROOT / args.out, "w"), indent=2, default=str)
    print("\n=== G0 LEAN+D3 (amended metric, MuSiQue-2hop @16K) ===")
    print("  R_base EM:", {k: round(x, 3) for k, x in R_base.items()})
    print("  R_base refusal:", {k: round(mean(refus[k]), 2) for k in ARMS})
    print("  R_think:", out["diagnostics"]["R_think"])
    print("  recall:", out["diagnostics"]["recall"], "| probe:", out["diagnostics"]["probe"])
    print(f"  IRCoT mean forwards: {mean(ircot_forwards):.1f}")
    for g in v["order"]:
        tag = {"pass": "PASS", "fail": "FAIL", "indet": "INDET"}[g["status"]]
        print(f"  [{tag}] {g['gate']} (margin {g['margin']:+.3f}): {g['detail']}")
    print(f"  >>> TERMINAL @ {v['terminal']['gate']}: {v['terminal']['action']}")
    print(f"  -> {HASTE_ROOT / args.out}")


if __name__ == "__main__":
    main()
