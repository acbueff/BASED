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