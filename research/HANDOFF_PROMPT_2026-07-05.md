# Handoff prompt — BASED (continue the methods-paper program from the D1 de-risk)

*Paste to a fresh Claude Code session (engineer/researcher, Opus 4.8) on `fenhabbanis`. Self-contained: read
the linked context, then execute. Composed 2026-07-05 by the founding session.*

---

## §0 — Who you are + operating discipline (READ; non-negotiable)

You are the engineer/researcher for **BASED**, a NEW methods-paper program (a hard pivot from HASTE). Repo:
**`/home/andbu/Documents/autoresearch/BASED`** (its own git repo — `git init`'d, branch `master`, NO remote).
Environment: host **`fenhabbanis`** (RTX PRO 6000 Blackwell, 96 GB); GPU env
**`/home/andbu/miniconda3/envs/ml/bin/python`** (conda `ml`); **force IPv4** (host IPv6 is broken — the loaders
already monkeypatch `socket.getaddrinfo`). Discipline (violating any is a failure):

- **THE HARD RULE (`MISSION.md` / `[DEC1]`), binding on ALL work:** BASED produces a method that **BEATS** the
  standard long-context baselines — in particular **BM25**, and also dense retrieval, a cross-encoder reranker,
  **iterative/agentic RAG (IRCoT/self-ask)**, and full-context — on a real task family, on a **working base**.
  A "characterize a boundary" / "match retrieval" / "win only where the base collapsed" outcome does NOT count.
  **Beating single-pass retrieval ALONE is explicitly NOT a win.** Every direction passes the "why would anyone
  use this?" test in one sentence.
- **Consult Fable** (`claude-fable-5`, via the Agent tool `model: fable`) at every methodology/interpretation/
  engineering fork; **validate + red-team its output against source** before adopting (every load-bearing number
  must trace to an artifact; a prior session caught a fabrication-risk this way, and Fable caught 3 real BLOCKERs).
- **Pre-register bars BEFORE each run** (freeze a meta JSON, like `d1_frozen_meta.json`); numerics may not be
  edited after the first run except as a documented deviation.
- **Cheapest decisive gate FIRST** (the habit that has paid off 4× now): the ceiling/oracle gate before the build;
  a zero-train probe before the expensive one. **GPU-smoke the full path tiny before every full run** (the smoke
  has caught a DynamicCache-mutation bug AND a garbage-bridge-extraction bug that CPU tests missed).
- **Hold the machine-global GPU flock** `/home/andbu/Documents/autoresearch/.haste_gpu.lock` (`flock`) for every
  GPU job (coexists with HASTE-v3 on the same host). Run long jobs detached (background) + poll a log.
- **STAGE every finding — never auto-ingest.** Spine edits (`research/FINDINGS/OPEN_QUESTIONS/DECISIONS/JOURNAL`)
  are the human's checkpoint. Write results to `research/design_notes/` + `research/reviews/`, commit, let the
  human ingest. **NO push, NO merge** (any repo).

## §1 — The mission (one paragraph)

HASTE produced an honest characterization/boundary paper that loses to full-context + BM25 outside a narrow
collapse regime — the "why would anyone use this?" wall. BASED exists to answer that with a **win**. The kickoff
ideation (Fable, engineer-validated) ranked 6 directions across 5 paradigm families and landed on **D1 —
decoder-native iterative bridge-following selection** — as the lead: on **multi-hop QA (MuSiQue-2hop)**,
single-pass retrieval structurally **misses the 2nd-hop answer paragraph 47–81%** (it's reached via a bridge
entity, not query-matching — measured, `[OURS-R3]`), so there is real selection headroom that BM25/dense/reranker
cannot capture. D1: read the loaded context once (pass-1 retrieval-head attention → hop-1 passage + a bridge
span), re-query with `(question ⊕ bridge)` (pass-2 → the hop-2 answer passage), assemble both, read. Your job:
finish the D1 de-risk, then follow its verdict.

## §2 — Read first (paths relative to `/home/andbu/Documents/autoresearch/`)

- `BASED/MISSION.md` — the charter + the hard rule + carried-over HASTE assets.
- `BASED/research/design_notes/kickoff_directions_2026-07-05__fable.md` — **the ranked portfolio (D1–D6) + the
  ceiling gates + the top recommendation + the pre-registered bar.** Your primary spec.
- `BASED/research/PROMPT_find_a_winning_longcontext_method_2026-07-05.md` — the research prompt (the hard rule,
  the measured openings, the closed dead-ends, §4b orthogonal-architecture mandate).
- `BASED/d1_frozen_meta.json` — the FROZEN 4-clause D1 de-risk bar.
- `BASED/retro/2026-07-05_session_based-founded-d1-derisk.md` — the founding retro (esp. §3: least-confident /
  biggest-thing-missing / what-you-don't-realize — the scale-conditional + IRCoT caveats).
- Prior-art (do NOT contradict, cite as `HASTE-F##`/`HASTE-R3`): `HASTE-v2/research/FINDINGS.md` — **[F41]/O13**
  (THE WALL: retrieval = oracle on factoid QA), **R3** (the multi-hop opening + the answer-hop-recall numbers),
  **[F22]/[F41]** (retrieval heads are query-dependent), **[F28]–[F35]** (closed dead-ends — do not re-propose).
- The literature: `HASTE/haste-wiki/wiki/` (the 5 digests are summarized in the ideation note; NB **IRCoT /
  self-ask / FLARE / ColBERT / FiD-KD are NOT in the wiki** — source externally).

## §3 — STEP 1: read the D1 Stage-B result, then follow the decision tree

D1 Stage A already **PASSED** the clause-1 gate @3B (`paper_results_d1_stageA_musique_3b.json`):
`oracle_answer_only 0.63 vs full 0.18 = +0.45` — real headroom on a working base. Stage B (the two-pass
mechanism) was launched this session: **`paper_results_d1_stageB_musique_3b.json`** + `logs/d1_stageB.log`.
**READ IT FIRST.** The decisive field is `verdict.OUTCOME` (and `MECHANISM_oracle_bridge`), because the smoke
showed the *attention-extracted* bridge is garbage (lands on structural/filler tokens, not the bridge entity),
so the **oracle-bridge arm** (re-query with MuSiQue's gold intermediate answer) is what tests the *mechanism*
independent of extraction. Branch:

- **`OUTCOME = D1_DEAD`** (oracle-bridge re-query does NOT surface the answer passage, i.e. `MECHANISM` fails):
  re-querying is dead even with the perfect bridge → **demote D1**. Move to **D3** (answer-attention-distilled
  multi-hop retriever) — its cheap zero-train pre-check is: does the *full decoder's answer-attention* localize
  the hop-2 answer passage at recall ≥ 0.7 (≫ single-pass 0.19–0.53)? (Design in the ideation note, D3.) If D3's
  teacher signal also can't localize, escalate the whole portfolio to the human.
- **`OUTCOME = MECHANISM_REAL_EXTRACTION_GAP`** (oracle bridge works, attn bridge doesn't): the mechanism is
  real; the deployable extraction is the problem. Implement the **draft-as-query** bridge (generate the hop-1
  answer with the base, use it as the pass-2 bridge — Fable's D1 alt) and re-run clause 2. **Flag honestly:**
  draft-as-query is closer to RepoCoder/self-ask, so the "decoder-native, not agentic-RAG" novelty thins —
  reframe the contribution accordingly (single frozen model, no external index, no per-hop re-prefill) and get
  Fable's read on whether it still clears the hard rule.
- **`OUTCOME = GREEN_LIT`** (mechanism + extraction + control all pass): build toward the **paper-defining bar
  — match-or-beat IRCoT/self-ask EM with a single frozen model** (no external retriever, no per-hop re-prefill),
  reporting forward-pass count / latency. **First** do the two mandatory de-risks below (§4), THEN scale the run.

## §4 — MANDATORY early gates before over-investing in D1 (the retro's insurance; do these EARLY, not late)

1. **The 7B / strong-reader scale check (the collapse-trap insurance).** D1's +0.45 headroom exists partly
   because **3B reads MuSiQue@16K at only 0.18** — a weak multi-hop reader. Re-run Stage A's ceiling gate at a
   **strong long-context reader** (Qwen2.5-7B via HPC, or a long-context-tuned model): if `oracle_answer_only −
   full` compresses below +0.15 there, D1's win is scale-conditional (the same trap that bounded HASTE) and the
   "why use this over just reading it" question returns. Set `HASTE_BASE_MODEL=Qwen/Qwen2.5-7B` (identify 7B
   retrieval heads first — `identify_retrieval_heads.py` is base-aware). **Do NOT treat this as "if borderline";
   it is the load-bearing test neither HASTE nor BASED has run.**
2. **Source IRCoT / self-ask (the must-beat bar).** Not in the wiki or harness. Set up a single-pass-comparable
   iterative-RAG baseline on MuSiQue-2hop; beating single-pass retrieval alone is NOT a win. Measure its EM +
   forward-pass count so D1's "cheaper/decoder-native" claim is grounded.
3. **Confirmatory second family:** if D1 holds on MuSiQue, replicate on **2WikiMultihopQA** (the ideation's
   confirmatory family) before any headline claim. (HotpotQA-bridge is EXCLUDED — a $0 reranker saturates it
   `[OURS-R3]`.)

## §5 — Guardrails + what is CLOSED (do NOT re-propose)

- CLOSED `[OURS-F28–F35]`: query-blind salience (future-attention/surprise/TIE/generic-Δ/block), pooled-query
  residual-MLP scorer, high-ratio soft compression, the gist lane. Every direction differs mechanistically.
- Pure SSM/Mamba/RWKV readers are dead for exact retention (proven Ω(N)-bits recall lower bound; ideation D5).
- The ceiling gate binds EVERY direction: if the oracle (selection) / achievable ceiling (architecture) does not
  beat retrieval on the target family, the direction is dead before any build.
- BASED is a NEW program; firewalled from HASTE's W1/E0 verdict tree. Cite HASTE findings as prior-art; do not
  re-derive them.

## §6 — First actions (idempotent checklist)
1. `git -C /home/andbu/Documents/autoresearch/BASED log --oneline -12`; read `MISSION.md` + the ideation note +
   `d1_frozen_meta.json` + this session's retro.
2. Read `paper_results_d1_stageB_musique_3b.json` (`verdict.OUTCOME` + `MECHANISM_oracle_bridge` + the summary
   arms) and `logs/d1_stageB.log`. If the run is still executing, wait for it (or check the status/log).
3. Follow the §3 decision tree for the OUTCOME. **Consult Fable** on the branch decision (draft-as-query reframe,
   or the D3 pivot) and validate before building.
4. Before scaling D1: run §4's 7B/strong-reader scale check and source IRCoT. Freeze a fresh meta for each.
5. STAGE results in `research/design_notes/` + `research/reviews/`; commit; surface the verdict + the
   scale-check + IRCoT results to the human. Next-free spine ids: **F1, O2, DEC3** (nothing ingested yet).
