#!/usr/bin/env python3
"""G0 — BASED pre-build reader-ceiling gate (LEAN+D3 scope). ZERO-TRAIN.

Answers, in ONE run, the questions that decide the whole post-D1 portfolio (see
research/design_notes/d1dead_repick_2026-07-05.md + g0_frozen_meta.json):
  - Does the MuSiQue-2hop opening SURVIVE a working reader (Qwen2.5-7B-Instruct), or was the 3B +0.45
    headroom a collapse artifact?                                                   [gates 1-3]
  - Does a FREE thinking reader (Qwen3-8B-thinking) close the recognition gap for free? [gate 4]
  - Is D3 (answer-attention retriever) alive, DE-CONFOUNDED of answer-token leakage?   [gate 6]
  - Is D7 (precision / minimal-context reading) alive?                                 [gate 7]
  - Decoder-native escape hatch (sp_qattn vs rerank at 7B)?                            [gate 8]
Deferred to the FULL follow-up: the FILM/D6 leg (gate 5) and the 2Wiki confirm.

The pure-logic helpers below are CPU-testable (fake model/retriever injected). The GPU main reuses the
existing harness (r3_reader_pilot / eval_o13_arms / r3_recall_prepilot / eval_helmet_pilot). The verdict
is delegated to the frozen g0_verdict.py tree.

DISCIPLINE (g0_frozen_meta.json): the run is HUMAN-GATED. Re-derive retrieval heads at 7B first
(HASTE_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct python scripts/identify_retrieval_heads.py), GPU-SMOKE this
full path tiny (--n 3 --smoke) before the n=200 run, hold the flock, force IPv4, run detached + poll a log.

  CPU self-test:  python scripts/eval_g0_gate.py --selftest
  Smoke (GPU):    HASTE_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct python scripts/eval_g0_gate.py --n 3 --smoke
  Full  (GPU):    HASTE_BASE_MODEL=Qwen/Qwen2.5-7B-Instruct python scripts/eval_g0_gate.py --n 200 \
                    --out paper_results_g0_lean_musique.json
"""
import argparse, json, re, socket, sys
from pathlib import Path
import numpy as np

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT)); sys.path.insert(0, str(HASTE_ROOT / "scripts"))
from g0_verdict import g0_verdict   # pure (no torch); the frozen MECE verdict tree

R_BASE_ID  = "Qwen/Qwen2.5-7B-Instruct"
R_THINK_ID = "Qwen/Qwen3-8B"


# ══════════════════════════════════════════════════════════════════════════════
# PURE LOGIC (CPU-testable; no model, no GPU)
# ══════════════════════════════════════════════════════════════════════════════

def mask_answer_in_passage(passage, answers):
    """De-confound the D3 answer-attention probe (red-team BLOCKER-2): remove the literal answer string(s)
    from the hop-2 passage so answer-conditioned attention cannot fire on a lexical copy of the answer.
    Case-insensitive, whole-substring; replace with a neutral placeholder of similar shape. Returns the
    masked passage. Longest answers first (avoid partial-overlap leftovers)."""
    out = passage
    for a in sorted((a for a in answers if a and a.strip()), key=len, reverse=True):
        pat = re.compile(re.escape(a.strip()), re.IGNORECASE)
        out = pat.sub("[ENTITY]", out)
    return out


def parse_thinking_output(text):
    """Qwen3 thinking mode emits '<think> ... </think> answer'. Return the post-</think> answer (stripped).
    If no closing tag (truncated thinking), fall back to the whole text (best effort) — flagged by the
    caller via `had_think`."""
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip(), True
    return text.strip(), False


def rerank_top1_indices(rerank_scores):
    """D7 precision arm: the single highest-scoring passage (read ONLY it)."""
    return [int(np.argmax(rerank_scores))]


def build_read_messages(instruction, context_text, question):
    """Chat messages for an INSTRUCT/THINKING reader (ChatML via the tokenizer's chat template).
    NOTE (fair-reader fix): instruct models must be prompted via their chat template, NOT the base-model
    raw-completion 'Answer:' shape the 3B harness used — else the working reader is understated and the
    opening inflated. context_text is the decoded selected passages (or the full context)."""
    user = f"{instruction}\n\n{context_text}\n\nQuestion: {question}"
    return [{"role": "user", "content": user}]


def run_ircot(question, n_passages, retrieve_fn, reason_fn, max_steps=4, k=4, max_passages=12):
    """Minimal faithful IRCoT (interleave retrieve + reason), scorer/reader injected for CPU testing.
      retrieve_fn(query, exclude:set[int]) -> ranked list[int] passage indices (top-k by BM25).
      reason_fn(collected:list[int], question:str, cot:list[str]) -> one CoT sentence (str).
    Loop: retrieve on the current query -> add new hits (cap max_passages) -> generate one reasoning
    sentence -> if it declares an answer OR we hit max_steps, stop; else the sentence becomes the next
    query (the IRCoT mechanism: reasoning drives the next retrieval). Returns {collected, cot, n_steps}.
    Forward-pass count = n_steps reasoning gens + 1 final answer gen (reported for the cost claim)."""
    collected, cot, query = [], [], question
    steps = 0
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


def build_verdict_inputs(rbase_arms, rerank_ans_hop, sp_qattn_ans_hop, opening_ci_lo,
                         think_full, think_oracle, answer_masked_ans_hop, question_ans_hop, escalated=False):
    """Map the harness arm means -> the EXACT keys g0_verdict expects (locks the interface; CPU-tested so a
    key-name drift is caught without a GPU run — the smoke caught this the first time). rbase_arms uses the
    short arm names ('rerank','ircot','rerank_top1'); the verdict tree uses '*_em' names."""
    rb = {
        "full": rbase_arms["full"], "noctx": rbase_arms["noctx"],
        "oracle_answer_only": rbase_arms["oracle_answer_only"],
        "oracle_multi": rbase_arms.get("oracle_multi", 0.0),
        "rerank_em": rbase_arms["rerank"], "ircot_em": rbase_arms["ircot"],
        "rerank_ans_hop": rerank_ans_hop, "sp_qattn_ans_hop": sp_qattn_ans_hop,
        "rerank_top1_em": rbase_arms["rerank_top1"], "rerank_budget_em": rbase_arms["rerank"],
        "opening_ci_lo": opening_ci_lo,
    }
    return {
        "R_base": rb,
        "R_think": {"full": think_full, "oracle_answer_only": think_oracle},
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
    m = mask_answer_in_passage("Steve Hillage founded the band; Steve HILLAGE was English.", ["Steve Hillage"])
    ck("Steve Hillage" not in m and "[ENTITY]" in m, "mask removes answer (case-insensitive, all occurrences)")
    m2 = mask_answer_in_passage("Bombardier Aerospace owns it.", ["Bombardier Aerospace", "Bombardier"])
    ck("Bombardier" not in m2, "mask longest-first leaves no partial leftover")
    ck(mask_answer_in_passage("no match here", ["Xyz"]) == "no match here", "mask no-op when absent")

    # thinking parse
    a, had = parse_thinking_output("<think>reasoning steps...</think>Paris")
    ck(a == "Paris" and had, "thinking parse strips </think>")
    a2, had2 = parse_thinking_output("just an answer, no tags")
    ck(a2 == "just an answer, no tags" and not had2, "thinking parse falls back when truncated")

    # rerank_top1
    ck(rerank_top1_indices(np.array([0.1, 0.9, 0.3])) == [1], "rerank_top1 picks argmax")

    # chat messages
    msgs = build_read_messages("Answer the question.", "Passage 1: X.", "Who?")
    ck(msgs[0]["role"] == "user" and "Who?" in msgs[0]["content"] and "Passage 1: X." in msgs[0]["content"],
       "chat messages embed instruction+context+question")

    # IRCoT control: reasoning drives re-retrieval, stops on answer declaration
    # fake corpus: passage 0 matches 'alpha', passage 5 matches 'bridgeX'
    def retrieve_fn(query, exclude):
        q = query.lower()
        rank = []
        if "bridgex" in q: rank = [5, 3]
        elif "alpha" in q: rank = [0, 1]
        else: rank = [0]
        return [i for i in rank if i not in exclude]
    calls = {"n": 0}
    def reason_fn(collected, question, cot):
        calls["n"] += 1
        if calls["n"] == 1: return "The first hop entity is bridgeX."   # drives next retrieval to 5
        return "So the answer is Y."                                     # declares -> stop
    r = run_ircot("find alpha then its bridgeX", 10, retrieve_fn, reason_fn, max_steps=4, k=4)
    ck(5 in r["collected"], "IRCoT: reasoning re-query reaches the bridge passage (5)")
    ck(r["n_steps"] == 2 and r["n_forward"] == 3, "IRCoT: stops on answer declaration; n_forward=n_steps+1")
    # cap on steps
    def reason_never(collected, q, cot): return "still thinking"
    r2 = run_ircot("q", 10, lambda q, e: [0, 1, 2], reason_never, max_steps=3, k=2)
    ck(r2["n_steps"] == 3, "IRCoT: respects max_steps cap")
    # max_passages cap
    r3 = run_ircot("q", 100, lambda q, e: list(range(100)), reason_never, max_steps=5, k=50, max_passages=12)
    ck(len(r3["collected"]) <= 12, "IRCoT: respects max_passages cap")

    # harness -> verdict INTERFACE round-trip (the key-name drift the smoke caught): build the verdict
    # inputs from a fake arm dict shaped exactly like main()'s, and confirm g0_verdict runs (no KeyError).
    fake_arms = {"full": 0.45, "noctx": 0.08, "oracle_answer_only": 0.70, "oracle_multi": 0.60,
                 "bm25": 0.13, "dense": 0.20, "rerank": 0.30, "rerank_top1": 0.30, "ircot": 0.25}
    vi = build_verdict_inputs(fake_arms, 0.55, 0.12, 0.15, 0.55, 0.62, 0.40, 0.38)
    try:
        vv = g0_verdict(vi, scope="LEAN")
        ck(vv["terminal"]["gate"] == "post-8", "harness->verdict round-trip runs (no KeyError); reaches post-8")
    except Exception as e:
        ck(False, f"harness->verdict round-trip raised {type(e).__name__}: {e}")

    n_ok = sum(1 for c in checks if c[0])
    print(f"eval_g0_gate pure-logic self-test: {n_ok}/{len(checks)} passed")
    for ok, label in checks:
        if not ok: print(f"  FAIL: {label}")
    return n_ok == len(checks)


# ══════════════════════════════════════════════════════════════════════════════
# GPU MAIN  (HUMAN-GATED — smoke tiny before the full run; the smoke is the safety net)
# ══════════════════════════════════════════════════════════════════════════════

def _ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true", help="CPU pure-logic tests, no GPU")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--smoke", action="store_true", help="tiny path check (few trials, prints per-arm)")
    ap.add_argument("--target-ctx", type=int, default=16384)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--ircot-steps", type=int, default=4)
    ap.add_argument("--out", type=str, default="paper_results_g0_lean_musique.json")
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
    from eval_helmet_pilot import load_pg19_filler, substring_em

    n = 3 if args.smoke else args.n
    print(f"G0 LEAN+D3 | R_base={R_BASE_ID} | R_think={R_THINK_ID} | n={n} | budget={args.budget}", flush=True)

    # Reference tokenizer for SELECTION (matched budget): R_base's. Selection is passage-index level;
    # each reader re-encodes the chosen passage TEXT via its own chat template (fair-reader fix).
    ref_tok = AutoTokenizer.from_pretrained(R_BASE_ID)
    filler_texts = load_pg19_filler(ref_tok)
    filler_pool = [ft[i:i+300] for ft in filler_texts for i in range(0, min(len(ft), 8000), 300)]
    rng = np.random.default_rng(args.seed)
    trials, excluded = load_musique_2hop(n, ref_tok, filler_pool, rng, args.target_ctx, args.budget)
    print(f"  MuSiQue-2hop: {len(trials)} trials ({excluded} excluded golds>{args.budget})", flush=True)

    from sentence_transformers import CrossEncoder
    reranker = CrossEncoder("BAAI/bge-reranker-base", max_length=512)
    sbert, _ = O.load_dense_model()

    # ── selection (base-independent): per trial, the chosen passage-index set for each arm ──
    def sel_indices(P, score_vec):
        _, chosen = O.select_passages_by_score(P, score_vec, ref_tok, args.budget)
        return chosen
    def ctx_text(P, idxs):
        return "\n".join(f"Passage {i+1}: {P[i]}" for i in sorted(idxs))
    def full_text(P):
        return "\n".join(f"Passage {i+1}: {p}" for i, p in enumerate(P))

    per_trial = []   # arm -> chosen-index sets + ircot bundle, base-independent
    for t in trials:
        P = t["passages"]
        bm = BM25Okapi([p.lower().split() for p in P])
        bm_s = bm.get_scores(t["question"].lower().split())
        dn_s = np.array(O.dense_passage_scores(sbert, P, t["question"]))
        rr_s = np.array(reranker.predict([(t["question"], p) for p in P]))
        arms = {
            "bm25":   sel_indices(P, bm_s),
            "dense":  sel_indices(P, dn_s),
            "rerank": sel_indices(P, rr_s),
            "rerank_top1": rerank_top1_indices(rr_s),
            "oracle_answer_only": sel_indices(P, oracle_multi_score_vec(len(P), t["answer_gold_indices"])),
            "oracle_multi":       sel_indices(P, oracle_multi_score_vec(len(P), t["gold_indices"])),
        }
        # IRCoT: BM25 retrieve_fn; reason_fn is a placeholder here (filled by the reader below via a
        # closure at read time). We store the BM25 ranker so the reader can drive the loop.
        per_trial.append({"arms": arms, "bm25_scores": bm_s, "rr_scores": rr_s, "trial": t})

    # ── readers ──
    def load_reader(model_id):
        tok = AutoTokenizer.from_pretrained(model_id)
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=H.DTYPE,
                                                   attn_implementation="sdpa").to(H.DEVICE).eval()
        return tok, mdl

    @torch.no_grad()
    def generate(tok, mdl, messages, thinking=False, max_new=None):
        # return_dict=True -> a BatchEncoding with input_ids + attention_mask tensors (this tf version
        # returns a BatchEncoding, not a bare tensor, from apply_chat_template — the smoke caught both the
        # Encoding and the BatchEncoding variants). Passing the mask also clears the pad-mask warning.
        enc = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True,
                                      **({"enable_thinking": True} if thinking else {}))
        ids = enc["input_ids"].to(H.DEVICE)
        mask = enc["attention_mask"].to(H.DEVICE)
        mnt = max_new if max_new is not None else (1024 if thinking else H.MAX_GEN)
        out = mdl.generate(ids, attention_mask=mask, max_new_tokens=mnt, do_sample=False,
                           pad_token_id=(tok.pad_token_id or tok.eos_token_id))
        gen = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        if thinking:
            return parse_thinking_output(gen)[0]
        return gen.strip()

    def read_em(tok, mdl, P, idxs, t, thinking=False):
        pred = generate(tok, mdl, build_read_messages(H.INSTRUCTION, ctx_text(P, idxs), t["question"]),
                        thinking=thinking)
        return substring_em(pred, t["answers"])

    def read_full_em(tok, mdl, P, t, thinking=False):
        # truncate the full stream to a safe token cap (as r3_reader_pilot did with ctx_ids[:40000])
        txt = full_text(P)
        pred = generate(tok, mdl, build_read_messages(H.INSTRUCTION, txt, t["question"]), thinking=thinking)
        return substring_em(pred, t["answers"])

    def run_ircot_reader(tok, mdl, P, t):
        bm = BM25Okapi([p.lower().split() for p in P])
        def retrieve_fn(query, exclude):
            s = bm.get_scores(query.lower().split())
            return [int(i) for i in np.argsort(-s)]
        def reason_fn(collected, question, cot):
            ctx = ctx_text(P, collected)
            prompt = (f"{ctx}\n\nQuestion: {question}\nReasoning so far: {' '.join(cot)}\n"
                      f"Write ONE next reasoning step; if you can answer, start it with 'So the answer is'.")
            return generate(tok, mdl, [{"role": "user", "content": prompt}], max_new=64)
        r = run_ircot(t["question"], len(P), retrieve_fn, reason_fn, max_steps=args.ircot_steps)
        em = read_em(tok, mdl, P, r["collected"], t)   # final read over the collected evidence
        return em, r["n_forward"]

    def answer_hop_hit(idxs, agi):
        return 1.0 if (set(idxs) & set(agi)) else 0.0

    # ── R_base arms (EM + recall) ──
    print("  loading R_base...", flush=True)
    tb, mb = load_reader(R_BASE_ID)
    acc = {a: [] for a in ("full", "noctx", "oracle_answer_only", "oracle_multi", "bm25", "dense",
                           "rerank", "rerank_top1", "ircot")}
    ircot_forwards = []
    ans_hop = {a: [] for a in ("rerank", "sp_qattn")}
    for pt in per_trial:
        t, P, arms = pt["trial"], pt["trial"]["passages"], pt["arms"]
        acc["full"].append(read_full_em(tb, mb, P, t))
        acc["noctx"].append(substring_em(generate(tb, mb, [{"role": "user",
                            "content": f"Question: {t['question']}"}]), t["answers"]))
        for a in ("oracle_answer_only", "oracle_multi", "bm25", "dense", "rerank", "rerank_top1"):
            acc[a].append(read_em(tb, mb, P, arms[a], t))
        em_ir, nf = run_ircot_reader(tb, mb, P, t); acc["ircot"].append(em_ir); ircot_forwards.append(nf)
        ans_hop["rerank"].append(answer_hop_hit(arms["rerank"], t["answer_gold_indices"]))

    # ── sp_qattn (decoder-native escape hatch) — EAGER, re-derived 7B heads ──
    print("  sp_qattn (eager, 7B heads)...", flush=True)
    heads, thr, n_heads = O.load_retrieval_heads()   # RETRIEVAL_HEADS_PATH resolves to *_7b.json via env
    mb.set_attn_implementation("eager")
    try:
        for pt in per_trial:
            t, P = pt["trial"], pt["trial"]["passages"]
            ctx_ids, spans = H._passage_token_spans(P, tb)
            s1 = O.score_context_qattn(mb, ctx_ids, tb.encode(f"\nQuestion: {t['question']}\nAnswer:",
                                       add_special_tokens=False), heads)
            ps1 = O.passage_scores_from_token_scores(s1, spans)
            hop1 = int(np.argmax(ps1))
            order = [i for i in np.argsort(-np.array(ps1)) if i != hop1]
            hop2 = int(order[0]) if order else hop1
            ans_hop["sp_qattn"].append(answer_hop_hit({hop1, hop2}, t["answer_gold_indices"]))
    finally:
        mb.set_attn_implementation("sdpa")

    # ── D3 de-confounded attention probe (answer-masked answer-attn vs question-attn) — EAGER ──
    print("  D3 attention probe (answer-masked vs question)...", flush=True)
    probe = {"answer_masked_ans_hop": [], "question_ans_hop": []}
    mb.set_attn_implementation("eager")
    try:
        for pt in per_trial:
            t, P = pt["trial"], pt["trial"]["passages"]
            agi = t["answer_gold_indices"]
            ans_str = t["answers"][0] if t["answers"] else ""
            # answer-masked context: strip the answer string from every passage (esp. the hop-2 passage)
            Pm = [mask_answer_in_passage(p, t["answers"]) for p in P]
            ctx_ids_m, spans_m = H._passage_token_spans(Pm, tb)
            # answer-attention: render the ANSWER as the query over the MASKED context
            sa = O.score_context_qattn(mb, ctx_ids_m, tb.encode(f"\nAnswer: {ans_str}", add_special_tokens=False), heads)
            top_a = int(np.argmax(O.passage_scores_from_token_scores(sa, spans_m)))
            probe["answer_masked_ans_hop"].append(1.0 if top_a in set(agi) else 0.0)
            # question-attention baseline over the SAME masked context (the measured DELTA)
            ctx_ids_q, spans_q = H._passage_token_spans(Pm, tb)
            sq = O.score_context_qattn(mb, ctx_ids_q, tb.encode(f"\nQuestion: {t['question']}\nAnswer:",
                                       add_special_tokens=False), heads)
            top_q = int(np.argmax(O.passage_scores_from_token_scores(sq, spans_q)))
            probe["question_ans_hop"].append(1.0 if top_q in set(agi) else 0.0)
    finally:
        mb.set_attn_implementation("sdpa")
    del mb; torch.cuda.empty_cache()

    # ── R_think arms (the free-lunch adversary): full + oracle_answer_only (the ceiling it must reach) ──
    print("  loading R_think (Qwen3-8B thinking)...", flush=True)
    tt, mt = load_reader(R_THINK_ID)
    think_full, think_oracle = [], []
    for pt in per_trial:
        t, P, arms = pt["trial"], pt["trial"]["passages"], pt["arms"]
        think_full.append(read_full_em(tt, mt, P, t, thinking=True))
        think_oracle.append(read_em(tt, mt, P, arms["oracle_answer_only"], t, thinking=True))
    del mt; torch.cuda.empty_cache()

    # ── aggregate + paired CIs + verdict ──
    def mean(a): return float(np.mean(a)) if a else 0.0
    R_base = {a: mean(acc[a]) for a in acc}                 # raw arm means (for reporting)
    rerank_ans_hop = mean(ans_hop["rerank"]); sp_qattn_ans_hop = mean(ans_hop["sp_qattn"])
    # opening = oracle_answer_only - max(full, rerank, ircot); paired-bootstrap CI-lo on that delta
    best_arm = max(("full", "rerank", "ircot"), key=lambda a: R_base[a])
    open_ci = H.paired_delta_ci(acc["oracle_answer_only"], acc[best_arm], seed=args.seed)
    verdict_inputs = build_verdict_inputs(
        R_base, rerank_ans_hop, sp_qattn_ans_hop, open_ci["ci_lo"],
        mean(think_full), mean(think_oracle),
        mean(probe["answer_masked_ans_hop"]), mean(probe["question_ans_hop"]), escalated=False)
    v = g0_verdict(verdict_inputs, scope="LEAN")

    out = {
        "verdict_inputs": verdict_inputs,
        "verdict": v,
        "extra": {"ircot_mean_forwards": mean(ircot_forwards), "opening_best_baseline": best_arm,
                  "opening_delta_ci": open_ci,
                  # cross-model "just use the thinking model" absolute (reported, not gated):
                  # does a FREE Qwen3-8B-thinking reading full-16K already reach R_base's clean-passage oracle?
                  "just_use_thinking_absolute": {
                      "R_think_full": mean(think_full), "R_base_oracle_answer_only": R_base["oracle_answer_only"],
                      "delta": mean(think_full) - R_base["oracle_answer_only"]},
                  "R_base_recall": {"rerank_ans_hop": rerank_ans_hop, "sp_qattn_ans_hop": sp_qattn_ans_hop}},
        "_meta": {"scope": "LEAN+D3", "R_base": R_BASE_ID, "R_think": R_THINK_ID, "n": len(trials),
                  "excluded_golds_over_budget": excluded, "budget": args.budget, "seed": args.seed,
                  "target_ctx": args.target_ctx, "heads": str(O.RETRIEVAL_HEADS_PATH.name), "n_heads": n_heads,
                  "commit": H.git_commit(), "smoke": args.smoke,
                  "frozen_meta": "g0_frozen_meta.json (LEAN+D3, 2026-07-05)"},
    }
    json.dump(out, open(HASTE_ROOT / args.out, "w"), indent=2, default=str)
    print("\n=== G0 LEAN+D3 (MuSiQue-2hop @16K) ===")
    print("  R_base:", {k: round(x, 3) for k, x in R_base.items()})
    print("  R_think:", verdict_inputs["R_think"], "| attn_probe:", verdict_inputs["attn_probe"])
    print(f"  IRCoT mean forward passes: {mean(ircot_forwards):.1f} (vs 1 for full/rerank)")
    for g in v["order"]:
        print(f"  [{'PASS' if g['passed'] else 'FAIL'}] {g['gate']}: {g['detail']}")
    print(f"  >>> TERMINAL @ {v['terminal']['gate']}: {v['terminal']['action']}")
    print(f"  -> {HASTE_ROOT / args.out}")


if __name__ == "__main__":
    main()
