#!/usr/bin/env python3
"""Build the O13 cell-B gold-rewrite corpus (Gemma 3 27B, LOCAL, ml env).

Cell B (the informative cell) is a SINGLE-VARIABLE copy of cell A: only the gold passage's SURFACE FORM
changes. Per REV_2026-07-05_o13-build-design__fable.md Fork 2 / BLOCKER-2, we REWRITE THE GOLD as a natural
declarative (question + reader identical to cell A), NOT paraphrase the question — so a full-context floor is
attributable to the evidence form alone, and the reader task is unchanged.

Gemma rewrites the fact so that:
  - HARD gate: the primary answer string is contained VERBATIM (SubEM + the oracle ceiling require it).
  - SOFT gate (recorded, not blocking): the ORIGINAL question is NOT contained verbatim (break the
    template's interrogative leak). Entity overlap is expected to survive — that's honest, and O13's
    scope rule (bm25 gold-selected rate) handles it.
  - Natural declarative that still links the answer to the question's subject (answerability preserved).

Trial index i <-> tqa_data[i] (the eval harness uses `ex = tqa_data[idx]`, generate_structured_rag_tqa_trials),
so rewrites keyed by str(i) align with eval_o13_arms.apply_cellB_gold_rewrite.

Output: o13_cellB_goldrewrite_corpus.json = {rewrites:{i:str}, quality:{...}, _meta:{...}}.

Usage (GPU, ml env, under the flock):
    python scripts/build_o13_cellB_corpus.py --n 200 --seed 42 --out o13_cellB_goldrewrite_corpus.json
Smoke (CPU, mock generator, no GPU):
    python scripts/build_o13_cellB_corpus.py --n 4 --smoke
"""
import argparse
import json
import re
import sys
from pathlib import Path

HASTE_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HASTE_ROOT))
sys.path.insert(0, str(HASTE_ROOT / "scripts"))


def rewrite_prompt(question, primary, attempt):
    """Escalating-explicitness prompt. attempt 0..N tightens the constraints."""
    base = (f"Rewrite the following fact as ONE natural, self-contained encyclopedic sentence.\n"
            f"Fact: the answer to \"{question}\" is \"{primary}\".\n"
            f"Requirements:\n"
            f"- The sentence MUST contain the exact string \"{primary}\".\n"
            f"- Do NOT copy or quote the question; state the fact plainly in your own words.\n"
            f"- Keep it factual and self-contained (a reader who sees only this sentence and is later "
            f"asked the question should be able to answer).\n")
    if attempt >= 1:
        base += "- Rephrase entirely; use natural aliases where fluent; ~30-40 words max.\n"
    if attempt >= 2:
        base += (f"- IMPORTANT: none of the words of the question should appear as a contiguous phrase; "
                 f"only the necessary subject/entity may recur.\n")
    return base + "Sentence:"


def question_verbatim_in(text, question):
    """True if the question (minus trailing '?') is a verbatim substring (case-insensitive)."""
    q = question.strip().rstrip("?").strip().lower()
    return len(q) > 0 and q in text.lower()


def _question_core(question):
    """Strip leading wh-word + trailing '?' for a last-resort declarative fallback."""
    q = question.strip().rstrip("?").strip()
    return re.sub(r"^(who|what|where|when|which|whom|whose|why|how|name the|in what|in which)\s+",
                  "", q, flags=re.IGNORECASE).strip() or q


def fallback_sentence(question, primary):
    """Last resort: guarantees the primary answer verbatim + preserves answerability (question subject),
    without the verbatim interrogative. Conservative (may retain entity words -> BM25 findable)."""
    return (f"It is a well-documented fact that {primary} is directly associated with "
            f"{_question_core(question)}.")


def paraphrase_prompt(question):
    return ("Paraphrase this question so it asks for the SAME answer but shares as FEW words as possible "
            "with the original (change the phrasing/structure; keep only unavoidable proper nouns). "
            f"Return ONLY the paraphrased question.\nQuestion: {question}\nParaphrase:")


def add_paraphrases(generator, corpus, tqa, max_attempts=3):
    """Add question paraphrases (cell B2: natural gold + paraphrased question -> the maximal SEMANTIC family;
    neither the retriever's query words nor the reader's question words appear verbatim in the natural gold).
    Paraphrase quality gate: must end with '?' and share < 60% of the original content words (best-effort)."""
    import re
    def content_words(s):
        return set(w for w in re.findall(r"[a-z0-9]+", s.lower()) if len(w) > 3)
    paras, low_overlap_fail = {}, []
    for i in list(corpus["rewrites"].keys()):
        q = tqa[int(i)]["question"]
        base = content_words(q)
        best = None
        for _ in range(max_attempts):
            out = generator([paraphrase_prompt(q)])[0].strip().split("\n")[0].strip().strip('"')
            if not out:
                continue
            ov = (len(content_words(out) & base) / max(len(base), 1))
            if best is None or ov < best[1]:
                best = (out, ov)
            if out.endswith("?") and ov < 0.6:
                break
        paras[i] = best[0] if best else q
        if best and best[1] >= 0.6:
            low_overlap_fail.append(i)
    corpus["question_paraphrases"] = paras
    corpus["quality"]["paraphrase_high_overlap"] = low_overlap_fail
    return corpus


def build(generator, tqa, n, max_attempts=5):
    rewrites, quality = {}, {"answer_gate_fail": [], "question_soft_fail": [], "fallback_used": [],
                            "spot_check": []}
    for i in range(min(n, len(tqa))):
        ex = tqa[i]
        question, primary, answers = ex["question"], ex["primary_answer"], ex["answers"]
        best = None
        for attempt in range(max_attempts):
            out = generator([rewrite_prompt(question, primary, attempt)])[0].strip()
            out = out.split("\n")[0].strip().strip('"')
            has_ans = primary.strip().lower() in out.lower()
            q_leak = question_verbatim_in(out, question)
            if has_ans and not q_leak:
                best = out; break
            if has_ans and best is None:               # keep first answer-containing attempt as backup
                best = out
        if best is None or primary.strip().lower() not in best.lower():
            best = fallback_sentence(question, primary)
            quality["fallback_used"].append(i)
        if primary.strip().lower() not in best.lower():
            quality["answer_gate_fail"].append(i)      # should never happen (fallback guarantees it)
        if question_verbatim_in(best, question):
            quality["question_soft_fail"].append(i)
        rewrites[str(i)] = best
        if i < 20:
            quality["spot_check"].append({"i": i, "question": question, "primary": primary,
                                          "rewrite": best})
    return rewrites, quality


class MockGen:
    """CPU smoke: deterministic outputs for both the gold-rewrite and the paraphrase prompts."""
    def __call__(self, prompts):
        p = prompts[0]
        if p.startswith("Paraphrase"):
            m = re.search(r"Question: (.+?)\nParaphrase:", p, re.S)
            q = m.group(1).strip() if m else "the query"
            return [f"Regarding the matter above, what is the relevant detail concerning {q.rstrip('?')}?"]
        m = re.search(r'is \"(.+?)\"\.', p)                       # the primary from the fact line
        primary = m.group(1) if m else "ANSWER"
        return [f"Historical records confirm that {primary} is the recognized figure in this matter."]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--context-lengths", type=str, default="16384")   # for tqa max_examples parity
    ap.add_argument("--out", type=str, default="o13_cellB_goldrewrite_corpus.json")
    ap.add_argument("--mode", choices=["build", "add-paraphrases"], default="build",
                    help="build = gold rewrites (cell B); add-paraphrases = add cell-B2 question paraphrases "
                         "to an existing corpus (reuses the gold rewrites).")
    ap.add_argument("--smoke", action="store_true", help="CPU mock generator, no GPU/Gemma")
    args = ap.parse_args()

    from eval_helmet_pilot import load_trivia_qa_data
    n_ctx = len(args.context_lengths.split(","))
    tqa = load_trivia_qa_data(max_examples=args.n * n_ctx + 20)      # SAME call the eval harness makes
    gen = MockGen() if args.smoke else __import__("build_e0_corpus").GemmaGenerator(seed=args.seed,
                                                                                    max_new_tokens=80)

    if args.mode == "add-paraphrases":
        corpus = json.load(open(HASTE_ROOT / args.out))
        print(f"loaded {len(tqa)} TriviaQA; adding cell-B2 paraphrases to {args.out} "
              f"({len(corpus['rewrites'])} rewrites)")
        corpus = add_paraphrases(gen, corpus, tqa)
        import hashlib
        json.dump(corpus, open(HASTE_ROOT / args.out, "w"), indent=2)
        h = hashlib.sha256(open(HASTE_ROOT / args.out, "rb").read()).hexdigest()[:16]
        print(f"  paraphrases: {len(corpus['question_paraphrases'])} | "
              f"high_overlap: {len(corpus['quality'].get('paraphrase_high_overlap', []))} | "
              f"corpus sha256[:16]={h}")
        for i in ("0", "1", "2"):
            print(f"  [{i}] Q: {tqa[int(i)]['question']}\n      P: {corpus['question_paraphrases'][i]}")
        return

    print(f"loaded {len(tqa)} TriviaQA examples; building cell-B rewrites for n={args.n}")
    rewrites, quality = build(gen, tqa, args.n)
    n_done = len(rewrites)
    save = {"rewrites": rewrites, "quality": quality,
            "_meta": {"n": n_done, "seed": args.seed, "generator": ("mock" if args.smoke else
                      "google/gemma-3-27b-it"),
                      "construction": "single-variable gold rewrite; question+reader identical to cell A",
                      "answer_gate": "HARD (primary verbatim in rewrite)",
                      "question_gate": "SOFT (original question not verbatim; recorded)",
                      "review": "REV_2026-07-05_o13-build-design__fable.md Fork 2 / BLOCKER-2"}}
    outp = HASTE_ROOT / args.out
    json.dump(save, open(outp, "w"), indent=2)
    print(f"  rewrites: {n_done} | fallback_used: {len(quality['fallback_used'])} | "
          f"question_soft_fail: {len(quality['question_soft_fail'])} | "
          f"answer_gate_fail: {len(quality['answer_gate_fail'])}")
    print(f"  -> {outp}")


if __name__ == "__main__":
    main()
