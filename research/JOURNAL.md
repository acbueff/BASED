# BASED — JOURNAL

### 2026-07-05 — BASED program opened (hard pivot from HASTE)
Founded as a methods-paper program after HASTE's characterization/boundary framing hit the "why would anyone
use this?" wall (loses to full-context + BM25 outside a narrow collapse regime; O13 sharpened it — even a
perfect oracle can't beat retrieval on factoid QA). Charter: MISSION.md; hard rule: DEC1. Copied the reusable
HASTE-v2 harnesses/baselines/loaders/stats (no checkpoints/corpora/results). Kickoff = the research prompt
`research/PROMPT_find_a_winning_longcontext_method_2026-07-05.md` (generate + rank winning-method directions
under the hard rule; anchor on the measured retrieval-weakness openings — multi-hop/aggregation/synthesis —
not the factoid WALL). Next: dispatch the ideation, engineer-validate, pick the top direction + its cheapest
oracle-gated decisive experiment. Next-free ids: F1 / O2 / DEC3.


### 2026-07-05 — kickoff ideation delivered (Fable) → LEAD = D1 (decoder-native iterative bridge-following)
Fable ran the kickoff research prompt (5 parallel wiki-digest sub-agents + synthesis) → `research/design_notes/
kickoff_directions_2026-07-05__fable.md`: 6 ranked directions, 5 paradigm families, 4 orthogonal to
frozen-decoder+selection (D3 learned-retriever, D6 training-regime, D4 recurrent/TTT-memory, D5 SSM-hybrid — §4b
satisfied). Engineer-validated every load-bearing [OURS] claim EXACTLY from our R3/O13 artifacts. **TOP = D1**:
two attention passes over the loaded context — pass-1 retrieval-head attention → hop-1 passage + bridge entity;
pass-2 re-query (question⊕bridge) → the query-invisible hop-2 answer passage — beating single-pass BM25/dense/rerank
on MuSiQue-2hop where they miss the answer paragraph 47-81% [OURS-R3]. Ceiling gate clears +0.425 on our data; the
reframe (find the query-invisible answer paragraph, don't chain hops in-context) sidesteps the 1.5B reasoning floor.
Rejected/closed: pure-SSM readers (Ω(N) recall lower bound), attention-arch-for-accuracy (efficiency not accuracy),
HotpotQA-bridge (reranker-saturated 0.875). NEXT (human-gated): the zero-train D1 Stage-A/B de-risk at Qwen2.5-3B
(reuse r3_reader_pilot + eval_o13_arms qattn + r3_recall_prepilot MuSiQue loader; 4-clause pre-registered bar). NB
de-risk is zero-TRAIN but needs ~a day of net-new two-pass bridge-extraction code. Must-beat = IRCoT (external).
Next-free ids: F1 / O2 / DEC3.

### 2026-07-05 (PM) — D1 de-risk RAN → D1 DEAD; reader is the bottleneck; portfolio re-opens
D1 (decoder-native iterative bridge-following) de-risked at 3B under the frozen 4-clause bar (`d1_frozen_meta.json`).
Stage A (clause 1) PASSED decisively (oracle_answer_only 0.63 vs full 0.18 = +0.45; real headroom on a working
base). Built the two-pass bridge selector (`scripts/d1_bridge_selector.py`, CPU 6/6, base-aware 3B retrieval
heads 29@p95) + an oracle-bridge arm (after the smoke showed attn-bridge extraction is garbage). Stage B (n=100)
→ **D1_DEAD**: even the GOLD bridge gives two-pass qattn ans_hop 0.16 << rerank 0.49 (MECHANISM -0.33
[-0.43,-0.24]); clause4 bridge-vs-wrong +0.06. The decoder's question->context attention finds the query-matched
hop-1 (all-golds 0.315) but does NOT follow the bridge to the non-query-matched hop-2. REFRAME: (1) the reranker
is a strong MuSiQue baseline (0.49/0.69) — decoder-native selection loses to a $0 reranker → the selection family
(D1/D2) is weakened, D3's bar rises; (2) the READER, not selection, is the bottleneck (rerank recalls 0.69 all-golds
but reads EM 0.26; clean answer passage reads 0.63 — reader distracted by over-selection). Points toward D6
(reader training) + makes the 7B/strong-reader check central. Handoff: `research/HANDOFF_PROMPT_2026-07-05.md`
(Fable-review the negative → re-pick the direction with Fable; must beat reranker+IRCoT). Next-free ids F1/O2/DEC3.