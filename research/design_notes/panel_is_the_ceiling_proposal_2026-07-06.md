# PROPOSAL (human sign-off): STOP the methods hunt → deliver the audit paper "The Panel Is the Ceiling"

*Engineer/researcher, 2026-07-06 (Opus 4.8). A proposed DEC amendment + paper skeleton, after the SCC L2 probe
fired NO-GO below its pre-registered bar. Two Fable consults this session ratified the ruling (STOP SCC; the
full-arc audit is Findings-calibre, not a workshop note). STAGED — the human ingests the spine + amends the
directive. Candidate ids F1/O2/DEC3.*

---

## What I'm asking you to decide

The 2026-07-06 endgame directive said: *boundary paper off the table; if SCC dies, pivot to the next
BM25-beating method.* That directive presupposed a live pivot target. **There isn't one — and that is now a
measured fact, not a judgment.** The directive's own commissioned deep search returned NO_WIN across all
surveyed paradigms; its single carve-out (SCC) has died below its pre-registered kill bar; the two residual
candidates are (a) a knife-edge n≈90 slice whose *best case* is workshop-scale and (b) a mechanism owned by
published prior art. I'm proposing we **amend the directive and deliver the audit paper.** Only you can amend it.

## Why the methods hunt is exhausted (the full arc, all pre-registered + measured)

**Four method families, each closed at a gate with a NAMED wall:**
1. **Selection** — recall wall + free-CoT recovery (G0/G0.5, MuSiQue-2hop: oracle_multi−full=+0.155 real but
   rerank ans_hop 0.455 ≪ needed ~0.65; CoT recovers 50–74% of the gap; selection HURTS a thinking reader).
2. **Compression / gist** — HASTE F28–F36 sharp closures (query-blind salience, pooled scorer, high-ratio soft
   compression, the gist lane — all dead).
3. **Reader-training** — FILM/IN² diff-in-diff ≈ 0 (the +0.105 was generic SFT, not residual closure).
4. **Structured executable aggregation (SCC)** — the **extraction × aggregation conjunction** result (this
   session): SCC's edge needs BOTH reliable per-doc extraction AND non-trivial Python aggregation, and on real
   exhaustive benchmarks at 7B these **provably fail to coincide** — L3-legal has extraction (typing ~1.0) but
   trivial group-by aggregation (map-reduce ties, retrieval N/A → not DEC1); L2 has non-trivial filter
   aggregation but a classification wall (typing 0.78, SCC 0.22 — **retrieval beats it**); L4 amplifies the wall
   multiplicatively (r^(k−1) chain survival). See `scc_l2_probe_NOGO_2026-07-06.md`.

**The interesting shape (not "nothing works"):** the oracle HEADROOM is real and localizable everywhere
(gold-records→Python = 1.0; oracle_multi−full = +0.155; full-context walled ~0.3 and infeasible on 55% of Loong
Set1 items) — but it is **uncapturable zero-train at 7–8B**, for four distinct, measured reasons.

**Two convergent deep searches** (Fable 8-direction + workflow `wf_8ec54443` 5-paradigm) independently found
every published "beats-full" long-context result beats only vanilla-full or weak single-pass RAG/IRCoT — never
the composed panel. A reproducibility-audit claim with teeth (genre: "BM25 still beats dense").

**Positive exhibits** (the paper isn't all-negative): the L3-legal clean zero-train win (0.78 vs full 0.37,
where retrieval structurally can't play — a genuine demarcation datum); the query-dependent attention-head
signal (HASTE-F41/F22, 100% vs ~40% gold recall); a practitioner decision-map (which baseline wins where + why).

## Why the residual candidates are dead (Fable-ruled)

- **Extreme-length SELECTION (handoff backup): KILL.** A superposition of closures — G0 selection wall + QRHead
  (arXiv:2506.09944) owns the attention-head selector as published prior art (same Qwen2.5-7B, +4.8 over its
  best baseline, never faced thinking-full/reranker/IRCoT) + F41 shows dense retrieval saturates the oracle on
  query-matchable content. Do not reopen.
- **L4-chain longest-path at extreme length: NOT a last shot — a paper CELL.** Best case = "SCC wins on
  Loong-L4-long (n≈90, English, paper-only)" = workshop-scale; doesn't change the destination. And it's a
  knife-edge between two deaths: multiplicative edge-extraction amplification (needs per-edge P&R ≥ ~0.98,
  unseen anywhere) or the parser-trap (if edges are regex-extractable, the LLM contributes nothing).
- **14B re-probe of SCC: reject as a method rescue.** Scaling to fix 案由 classification concedes the thesis
  (the win becomes "a bigger model classifies better", and the panel improves too) AND walks into RAH prior art
  (frontier backbones already do executable-record aggregation at 81–90% on OOLONG-synth). A 14B **typing-only
  footnote probe** is allowed (scale-solubility of the wall), never as a rescue.

## Proposed DEC3 amendment (for your sign-off)

1. **SCC → CLOSED-NEGATIVE**, finding = the extraction×aggregation conjunction (the wall + the mechanism).
2. **Extreme-length selection → CLOSED** (prior art + measured closures).
3. **Directive amendment:** BASED delivers **"The Panel Is the Ceiling: A Pre-Registered Audit of Long-Context
   Methods at Working Scale"** — thesis: at 7–8B, across selection / compression / reader-training / structured
   aggregation, the standard retrieval panel (BM25 + dense + cross-encoder reranker + IRCoT + full) is unbeaten
   on real benchmarks; the oracle headroom is real, localizable, and uncapturable; here is the mechanistic map +
   the conjunction conditions any future method must satisfy. Venue calibration (honest): a strong
   ACL/EMNLP **Findings / analysis-track** paper if written sharply — NOT the top-venue methods paper MISSION
   demanded, and this amendment records that MISSION's hard rule, as scoped, is **unsatisfiable at working
   scale**, with the rigorous demonstration as the contribution.

## Paper skeleton ("The Panel Is the Ceiling")

- **§1 Claim + the panel** the literature omits (thinking-full + reranker + IRCoT composed).
- **§2 The openings are real** (oracle headroom map: MuSiQue oracle_multi−full; Loong oracle-table=1.0;
  full infeasible on 55%).
- **§3 Four walls** (selection / compression / reader-training / structured-aggregation), each a pre-registered
  gate with paired stats + the named failure mode.
- **§4 The conjunction result** (SCC): extraction × aggregation must co-hold; measured non-coincidence
  (L2/L3/L4). The L3-legal positive + the retrieval-beats-SCC negative side by side.
- **§5 Practitioner map** + when a future method could win (the conjunction conditions).
- **§6 Limitations:** the "7B artifact" attack → scoped-regime defense + the 14B typing footnote probe;
  RAH/QRHead prior-art positioning; judge-free metric validated vs the official Loong judge on a sample.

## Two OPTIONAL pre-registered ~1-GPU-hour paper-CELL probes (run only if you want the map complete; NOT rescues)
- **L4 edge-extraction / parser-trap probe** (n=10 long L4): (a) regex edge-recall on gold-chain edges (high →
  parser trap), (b) LLM per-edge P&R (kill-for-L4 if <0.98), (c) does Python longest-path over extracted edges
  reproduce gold. Adds the L4 map cell either way.
- **14B typing footnote probe** (n=20 L2, per-doc 案由 accuracy only): ≥0.9 → "wall is scale-soluble, where RAH
  prior art already operates"; <0.9 → "wall persists to 14B." Either sentence strengthens §6.

## My recommendation
**Adopt the amendment and write the paper.** Run the two cheap probes first only if you want §4/§6 airtight
before drafting (≤2 GPU-hours total, both with kill bars, neither a rescue). I will not ingest the spine or
start the paper without your sign-off.
