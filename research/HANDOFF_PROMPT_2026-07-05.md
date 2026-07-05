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

## §3 — STEP 1: D1 is DEAD (result in) — Fable-review the negative, then re-choose from the reframed fork

**D1 Stage A PASSED** (`paper_results_d1_stageA_musique_3b.json`: `oracle_answer_only 0.63 vs full 0.18 =
+0.45`), **but Stage B FAILED decisively → `OUTCOME = D1_DEAD`** (`paper_results_d1_stageB_musique_3b.json`,
run 2026-07-05, n=100 MuSiQue-2hop @16K @3B). The measured verdict (engineer-validated from the JSON):
- **The mechanism does not work.** Even re-queried with the **GOLD bridge**, two-pass qattn reaches the hop-2
  answer passage at only **ans_hop 0.16** — WORSE than a $0 cross-encoder **rerank (0.49)**, dense (0.30), bm25
  (0.19). MECHANISM (oracle-bridge − rerank) = **−0.33, CI [−0.43,−0.24]**. clause4 (oracle − wrong bridge) =
  +0.06 (the bridge barely helps). The attention-extracted bridge is garbage (`"Consul of France"` vs gold
  `"Steve Hillage"`). qattn DOES find the query-matched hop-1 (sp_qattn all-golds 0.315, not random) — it just
  **cannot follow the bridge to the non-query-matched hop-2 answer passage.** The "decoder follows the bridge
  through its own attention" hypothesis is FALSE at 3B.

**Do NOT simply pivot to D3 on autopilot — the Stage-B data reframes the whole selection thesis. START by
dispatching Fable to result-review this negative + re-rank the portfolio, and VALIDATE its numbers.** Give
Fable these measured facts (all in the JSON) to weigh:
1. **The reranker is a STRONG baseline on MuSiQue-2hop** (ans_hop **0.49**, all-golds **0.69**) — the multi-hop
   "opening" is real but NARROWER than the ideation assumed; a $0 single-pass reranker already captures most of
   it, and the **decoder-native selector is worse than it**. This weakens the whole decoder-native-selection
   family (D1/D2), and it RAISES D3's bar: D3 (answer-attention-distilled retriever) must beat rerank's
   0.49/0.69, not just vanilla dense — its zero-train pre-check (does the FULL decoder's ANSWER-attention — a
   different signal from D1's question→context qattn — localize hop-2 at recall ≥ 0.7?) is still worth running,
   but D1's failure is a caution that the decoder's attention may not localize the non-query-matched passage.
2. **The bottleneck may be the READER, not selection.** rerank recalls both golds 69% but the reader only
   answers **EM 0.26**; oracle_answer_only (the CLEAN answer passage alone) gets **EM 0.63**. So (a) when the
   evidence IS retrieved, the 3B reader still fails most multi-hop reads (reinforcing the scale/collapse-trap
   concern), and (b) the reader is **distracted by over-selection** (clean single passage 0.63 ≫ 256-token
   multi-passage 0.26 — the `hop_necessity < 0` pattern). This points AWAY from more selection work and toward
   **D6** (data-centric reader training, IN²/FILM — improve the multi-hop reader) and/or a **precision** angle
   (select JUST the answer passage), and it makes the **7B/strong-reader question (§4.1) urgent** — the reader,
   not the selector, may be what's failing.
3. **The honest fork for Fable + the human:** (a) **D3** (answer-attention retriever, must beat the strong
   reranker); (b) **D6** (train the multi-hop reader — the reader-bottleneck evidence supports this); (c)
   reconsider whether decoder-native *selection* is a dead family for BASED given a $0 reranker beats it, and
   whether the real win is reader-side. Pick with Fable, pre-register, gate cheaply — do not build before the
   ceiling gate for the new pick passes.

## §4 — MANDATORY gates for whatever direction you pick next (the retro's insurance)

1. **The 7B / strong-reader scale check — now URGENT (it's the measured bottleneck, not just insurance).**
   Stage B showed the 3B READER is what's failing (rerank recalls 0.69 all-golds but reads only EM 0.26;
   oracle_answer_only EM 0.63). Before any direction that assumes a "working base," re-establish the ceiling on
   a **strong long-context reader** (Qwen2.5-7B via HPC, or a long-context-tuned model): does the reader read
   MuSiQue@16K materially better (compressing the oracle−full headroom), and does it stop being distracted by
   over-selection? Set `HASTE_BASE_MODEL=Qwen/Qwen2.5-7B` (`identify_retrieval_heads.py` is base-aware). This is
   the load-bearing test neither HASTE nor BASED has run, and Stage B makes it central.
2. **Source IRCoT / self-ask + keep the reranker as a first-class baseline.** Not in the wiki/harness. Any
   selection/retrieval direction must beat the **reranker (0.49/0.69 on MuSiQue)** AND iterative RAG — beating
   single-pass BM25/dense alone is NOT a win. Measure IRCoT EM + forward-pass count.
3. **Confirmatory second family** = **2WikiMultihopQA** before any headline claim. (HotpotQA-bridge EXCLUDED —
   a $0 reranker saturates it `[OURS-R3]`.)

## §5 — Guardrails + what is CLOSED (do NOT re-propose)

- CLOSED `[OURS-F28–F35]`: query-blind salience (future-attention/surprise/TIE/generic-Δ/block), pooled-query
  residual-MLP scorer, high-ratio soft compression, the gist lane. Every direction differs mechanistically.
- Pure SSM/Mamba/RWKV readers are dead for exact retention (proven Ω(N)-bits recall lower bound; ideation D5).
- The ceiling gate binds EVERY direction: if the oracle (selection) / achievable ceiling (architecture) does not
  beat retrieval on the target family, the direction is dead before any build.
- BASED is a NEW program; firewalled from HASTE's W1/E0 verdict tree. Cite HASTE findings as prior-art; do not
  re-derive them.

## §6 — First actions (idempotent checklist)
1. `git -C /home/andbu/Documents/autoresearch/BASED log --oneline -14`; read `MISSION.md` + the ideation note +
   this session's retro + `paper_results_d1_stageB_musique_3b.json` (D1 is DEAD — the numbers are in §3).
2. **Dispatch Fable to result-review the D1_DEAD negative + re-rank the portfolio** given the two reframing
   facts (reranker strong 0.49/0.69; the reader — not selection — is the bottleneck, EM 0.26 vs oracle 0.63).
   **Validate Fable's numbers against the JSON before adopting** (a prior session caught a fabrication-risk).
3. Pick the next direction from the §3 fork (D3 answer-attention retriever / D6 reader training / reader-side
   precision) WITH Fable; **freeze a fresh meta** with a pre-registered ceiling gate + the must-beat bar
   (reranker + IRCoT); run the cheapest gate FIRST (do not build before the gate passes).
4. Run §4's 7B/strong-reader check early (the reader is the measured bottleneck) and source IRCoT/self-ask.
5. STAGE in `research/design_notes/` + `research/reviews/`; commit; surface to the human. Next-free spine ids:
   **F1, O2, DEC3** (nothing ingested yet). NO push/merge.
