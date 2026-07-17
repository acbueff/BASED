# PAQ longdocurl FRONTIER extensions — training / architecture / maths / algorithms (2026-07-17)

**Author:** Fable research agent (Stream D-frontier), commissioned by
`research/PROMPT_PAQ_longdocurl_extensions_2026-07-17.md`. IDEATION + LITERATURE + DESIGN only — no GPU run,
no git, sealed pin `research/paqb_fresh_pin.json` UNTOUCHED (never read; sha/permissions untouched).
**Relationship to prior notes:** supersedes-and-extends `design_notes/paqc_longdocurl_extensions_2026-07-17.md`
(the CPU/training-free shortlist) on the axes that note deliberately excluded (training, architecture, model
maths, algorithms). Folds Sol's Stream-D verdict (`reviews/paqc_streamD_2026-07-17/sol_verdict.txt`) and
composes with — never duplicates — the frozen P0 protocol v2
(`design_notes/paqc_P0_miss_anatomy_protocol_2026-07-17.md`). Internal evidence verified against
`paqc_topup_verdict.json`, `paqc_e2_paqkv_design_2026-07-16.md` §3.1, `paq_verdict.json`,
`paqc_scorer_verdict.json`, the B-lane STOP (`paqb_data_harness_spec_2026-07-16.md`), the C1-TTT postmortem,
and the BASED/HASTE/LAGOM wikis.

---

## 0. TL;DR

1. **A numbers correction that reframes the whole problem.** The commissioning prompt lists longdocurl
   full-context as 0.5141 — that is the 30-doc screen value. On the 80-doc DEV pin the verified numbers are:
   **paqkv@5% 0.5315 | rf 0.5124 | full-context 0.5456 | gold-page oracle 0.6092** (463 q). So on longdocurl
   the current method is **−0.014 BELOW reading everything**, and the bar (rf + ~0.039 ≈ **0.5515**) sits only
   **+0.006 above full-context**. Meanwhile **oracle − full = +0.064 [LB95 +0.032]** is a *significant*,
   measured super-full headroom. The mandate therefore does NOT require a miracle: it requires (a) stopping
   the hard mask from LOSING to full-context, then (b) capturing ≥ ~10% of the proven oracle−full headroom.
2. **The wall decomposes into three taxes, and we have never measured the middle one.** oracle − paqkv
   (+0.078) = selection tax (wrong blocks picked) + **read-mode tax** (same evidence, but read through a
   binary mask at original positions vs a fresh contiguous read) + nothing else (resolution is ruled out —
   prefill is native-res for 79/80 docs). The read-mode tax is unmeasured and is exactly where training and
   architecture bite. **F0 (mask-tax decomposition, ~2 GPU-hr) is the recommended first probe**: decode with
   the mask set to the *gold pages* and compare against the cached fresh-read oracle. It re-prices every
   candidate in this note before any build.
3. **Ranked frontier shortlist** (mechanism class; decisive gate cost; honest p(clears the +0.04 bar)):
   - **F0 mask-tax decomposition** — diagnostic; ~2 GPU-hr; adjudicates F1/F2/F3 at once.
   - **F1 graded visibility (soft mask)** — architecture, training-free; λ-family with full-context (λ=0) and
     paqkv (λ=∞) as verified endpoints; ~2–3 GPU-hr screen sweep; **p ≈ 15–25%**.
   - **F2 PAQ-R cache-compatible conversion LoRA** — training; adapter on q/o/MLP only (cached K/V stay
     byte-identical → prefill-once survives), trained OFF-benchmark UNDER the restricted mask; staged
     ~6 GPU-hr pilot then ~1–2 GPU-day; **p ≈ 20–30%** (the biggest honest bet in this note).
   - **F3 decode-position re-basing** — architecture, training-free, ~1-line; rides F0's docs; p ≤ 10% alone,
     composes with everything.
   - **F4 dual-channel prefill (interleaved per-page STRUCTURED text)** — input architecture; conversion
     prosthetic for dense tables with the strongest external evidence in this note (LongDocURL's own
     ablation: +14.6 at 7B from a structure-preserving text channel; naive extraction is WORSE than pixels
     — parser quality is the entire effect); ~2 GPU-hr ceiling gate first; **p ≈ 20–30%** vs an
     honestly-text-matched baseline.
   - **F5 capacity diagnostic + distill-under-mask** — params/training; ~2 GPU-hr diagnostic gates a
     distillation recipe that folds into F2.
   - **F6 per-layer/per-head mask allocation** — architecture ("true Quest", designed-never-built; MoA's
     uniform→heterogeneous 25%→98% is the literature's loudest number here); conditional on F1's signal;
     p ≈ 10%.
   - **F7 algorithmic reading upgrades** (anchor-union draft conditioning, draft-attention scoring,
     decomposition/verification, selection-diversified best-of-N — the last being a diversity axis the rf
     baseline structurally lacks) — iteration pieces owned by P0's C-ITER gate; honest projection
     +0.01–0.03 per piece, +0.02–0.04 combined → stack partners, not bar-clearers alone.
   - **F8 test-time training** — mostly ranked LOW with published negatives on the record (raw-NTP fails
     conversion ×3 papers; Cartridges 12–48× over budget; TTRL wrong for systematic errors; VLM-TTA audited
     as illusory), EXCEPT one live conditional: **F8-a visual qTTT** — per-doc, W_Q-only, cache-frozen by
     construction, gains concentrated on multi-hop/comprehension; strictly gated behind F2-G1; p ≤ 10%.
4. **The stack endgame** (what plausibly clears): [F1-or-F2, whichever F0 says owns the read-mode tax] +
   [F4 iff both its gates fire] + [F3 iff it moved] + the P0-graduating arm (C-STRUCT or C-ITER), frozen as
   ONE config, one 80-doc DEV bar, then Sol + human + sealed one-touch. Program-level honest p(DEV clears) ≈
   **30–40%**; p(sealed confirms | DEV clears) ≈ 60–70%.
5. **Discipline unchanged:** off-benchmark training only (MP-DocVQA + DUDE + synthetic; MoLoRAG BANNED as
   contaminated), pHash+MinHash provenance vs all 40,442 benchmark pages, every knob selected on external dev,
   mmlongdoc **no-regression bar** on every candidate (V1's lesson), one-touch sealed discipline, all bars
   frozen before GPU.

---

## 1. The wall, reframed on verified numbers

### 1.1 The verified 80-doc DEV table (longdocurl, 463 q / 80 docs)

| arm | acc | vs rf | LB95 |
|---|---|---|---|
| ColQwen2-fresh (rf) | 0.5124 | — | — |
| paqkv@5% (the method) | 0.5315 | +0.0191 | **−0.0192** (HOLD) |
| full-context | **0.5456** | +0.0332 | **−0.001** (straddles) |
| gold-page oracle (fresh read) | **0.6092** | +0.0968 | **+0.0605** |

Bar: doc-cluster bootstrap SE ≈ 0.020 at 80 docs → **Δ ≥ ~+0.039 vs rf** (≈ +0.040 at the sealed 73 docs),
i.e. an absolute target of ≈ **0.5515**. (Sol's caveat stands: this is a planning approximation from the
current outcome distribution — a method that also *reduces per-doc variance* lowers the needed Δ.)

Three structural facts follow:

- **F-A. The hard mask currently LOSES to reading everything on longdocurl** (0.5315 < 0.5456), while on
  mmlongdoc it wins (0.4042 > 0.3965). The budget curve agrees: longdocurl is monotone in budget
  (0.4722 / 0.5172 / 0.5222 at 2.5/5/10%) — more visible context is better; mmlongdoc is non-monotone
  (0.3974 / 0.4023 / 0.3984) — selection denoises there. **The two cells want opposite things from the mask.**
- **F-B. The target is only +0.006 above full-context**, and full−rf already straddles zero (LB95 −0.001).
  So the mandate = "beat full-context by a hair, significantly." The E2 design note said this before the
  DEV run: *"landing exactly AT the ceiling FAILS the predeclared bar on longdocurl. The win there requires
  beating full-context — the selection must DENOISE, not merely preserve."*
- **F-C. Super-full headroom is real and significant: oracle − full = +0.064 [LB95 +0.032].** Restricting the
  reader to the *right* evidence, read *fresh and contiguous*, beats reading everything. The question this
  note answers: which part of that +0.064 is reachable by a *deployable, standalone* PAQ variant — and via
  which mechanism class (mask architecture, reader training, input representation, position maths, algorithm).

### 1.2 The three-tax decomposition (and the one we never measured)

For the oracle−paqkv gap (+0.078) there are exactly three candidate carriers (resolution is eliminated:
the CPU audit shows prefill is already native-res for 79/80 DEV docs, and the oracle's per-image cap never
binds):

1. **Selection tax** — V0@5% picks the wrong blocks. Measured bounds: only **10.4%** of queries are
   selection-capturable at all (oracle=1, paqkv=0); every pure-selection chooser ceiling is ≤ +0.024 except
   the banned ColQwen2-union. P0 (frozen, authorized) measures block/page recall on the misses.
2. **Read-mode (mask) tax** — *the same evidence*, read through a binary restricted-attention mask at
   original scattered positions with all-page scaffold visible, converts worse than the oracle's fresh,
   contiguous, gold-pages-only read. **This has never been measured** — the page_attend arm (0.4784 screen)
   confounds it with selection quality (V0-selected pages, not gold). The E2 design *assumed* it is ~0
   ("every block's K/V was computed with full-document attention during prefill — no fragmentation by
   construction"); the conversion evidence says the assumption deserves a direct test.
3. **Conversion wall** — 39.1% of queries fail even at the fresh-read oracle: reader capability, question
   ambiguity, or metric. Dead to any selector; attackable only by reader-side change (training, channel,
   capacity) — and any reader-side fix must survive the K5 objection (it must not lift rf equally).

**Everything in this note is organized around measuring tax #2 first (F0), then attacking whichever of
#2/#3 carries the mass (F1–F5).** If F0 finds the read-mode tax ≈ 0 AND P0 finds the misses recall-bound,
the honest conclusion is that no standalone PAQ variant clears +0.04 on longdocurl, and the human's
"revisit target" fork is the science-preserving exit — this note says so explicitly rather than laundering
optimism (per the P0 discipline: no falling back to the wrapper).

### 1.3 Why training/architecture is the right frontier (and what it must not be)

- Selection-side is exhausted: V0/V1/tile/budget/ensemble ceilings ≤ +0.024; the only clearing union is the
  banned wrapper. (§4 maps every proposal here against the dead-end list.)
- The conversion mass (39.1%) plus the read-mode tax (unmeasured, plausibly several points given F-A) is
  the only pool big enough to fund Δ +0.04.
- The reader's decode path has **never been trained** in this program: Lane B trained a *selector* (a
  1152-head attention mixture — overfit, STOP); the *answering* path is untouched territory. The internal
  precedents that matter are therefore NOT "learned selection failed" but the HASTE-wiki reader-interface
  results: a frozen reader over a novel evidence interface fails until a small adapter teaches it to read
  that interface (LLoCO 18.75→30.67; HASTE F27 generic-ICAE 0.000 → needle-supervised 0.824 → raw+LoRA
  0.987; CEPE collapses without KL-distillation to the full-context teacher). PAQ's restricted-attention
  decode IS such a novel interface — Swiss-cheese visibility over a long cache — and the reader meets it
  zero-shot today.
- What it must not be: a second model in the loop (wrapper), a resolution lever (structurally dead), a
  pure-selection rule (ceiling-capped), or benchmark-tuned anything (provenance/anti-leak discipline §5).

## 2. Conversion-wall synthesis — what the wikis and literature say

*(Sources: the BASED/HASTE/LAGOM wikis + a five-lane literature sweep [reader-training, TTT, mask/KV
architecture, iterative reading, LongDocURL/ColQwen landscape] run for this note; §7 appendix has the
consolidated citation list; per-candidate Related-work paragraphs carry the specifics.)*

1. **Reader capability, not selection, is the measured bottleneck at long visual lengths — and our
   conversion wall has a published twin.** MMLongBench (NeurIPS'25, in-wiki): "OCR and cross-modality
   retrieval are the bottlenecks"; "stronger-reasoning models degrade less". MM-Doc-R1 (arXiv:2604.13579)
   measures the gold-evidence ceiling of Qwen2.5-VL-7B on MMLongBench-Doc at **46.8** — i.e. >50% failure
   *with gold pages*, the same anatomy as our 39.1% wall. And tables are the known hard axis at every
   scale: on longdocurl GPT-4o itself scores Text 70.7 vs **Table 60.3** (Deng et al., ACL 2025). Our
   anatomy is the norm, not an artifact.
1b. **The two cells reward different things — the published statistics say so.** longdocurl: ~89 pages/doc,
   **0.5% unanswerable, 32.5% list answers, 37.1% cross-element** (exhaustive aggregation over long spans;
   no free abstention points). MMLongBench-Doc: 47.5 pages, 20.6% unanswerable, 17.6% list,
   figure/chart-weighted. A method that wins dispersed atomic-fact QA (ours) faces a structurally different
   demand profile on longdocurl — structure parsing + aggregation — which is exactly where the F-candidates
   aim.
1c. **The baseline's retriever is documented-weak on precisely our corpus genre — the field moved past
   better embeddings.** ViDoRe-V2 (arXiv:2505.17166): the ColQwen family collapses to ~0.55–0.58 nDCG@5 on
   realistic long-report corpora (ESG ~0.50), with table-structured queries hardest (VisR-Bench,
   arXiv:2508.07493); ColPali-family training assumes single-page relevance. Meanwhile every 2026 system
   ≥60 on longdocurl (HiEvi-RAG 65.7, GPT-4o+structured-text 66.2) wins via what happens BETWEEN selection
   and decoding — text channels, verification, decomposition — not via a better retriever. Also useful for
   the paper: no published row pairs Qwen3-VL-8B full-context vs ColQwen2 on longdocurl — our measured
   full 0.5456 > rf 0.5124 appears to be a novel, publishable datapoint, consistent with the field's
   direction (Docopilot-8B native reading > InternVL2-8B+RAG; MMProLong +7.1 from long-context
   pretraining alone).
2. **Reading a compressed/selected/masked evidence interface is a learned skill.** The strongest cross-program
   evidence (HASTE wiki, §1.3 above) says a small LoRA on the *reading* interface is repeatedly the unlock,
   and that the mainstream recipe is **self-distillation from the model's own full-context/gold-evidence
   distribution on generic documents, with the compression ratio randomized at train time and benchmarks held
   out** — plus two standing warnings: train-time attention must match eval-time (LongLoRA S²-Attn), and
   single-seed adapter gains can evaporate (HASTE F8's 3-seed failure).
3. **Selection-beats-full deltas are small everywhere** (+0.19 STaR-KV at 40% budget; +2.63% ReFreeKV;
   the largest is a *weak* reader improving 53.8→58.6 under light pruning). Consistent with our ceilings:
   scorer polish will not fund +0.04 — the reader, the mask semantics, iteration, or the input channel must.
4. **Multi-hop failure is a mechanism, not a tuning gap**: single-pass retrieval misses the 2nd hop 47–81%
   of the time (BASED wiki prior-art number); draft-conditioned re-selection moved recall 86.0→90.3
   training-free (HASTE wiki). C-ITER (in P0) is the right first test; F2's training objective teaches the
   same skill natively (locate-then-answer).
5. **Structure loss under hard token subsetting is a named failure family** (gist-failures: exact-recall
   craters while RAG-style tasks survive; "lost by the boundary"). longdocurl's table-cell-needs-header
   evidence is exactly the boundary-loss case — the mechanism motivating soft masks (F1) and structural
   completion (P0's C-STRUCT).

## 3. Candidates (ranked, cheapest-decisive-first within tiers)

Format per candidate: (i) mechanism; (ii) why it can crack longdocurl specifically; (iii) implementation
(and training recipe if it trains); (iv) falsification-first kill-gate; (v) honest projected effect vs the
+0.04 bar; (vi) cost; (vii) novelty + related work; (viii) dead-end collision check.

### F0 — MASK-TAX DECOMPOSITION PROBE (diagnostic; run first)

(i) **Mechanism.** Two new decode arms over the existing harness, no method change:
- **mask-gold**: restricted decode with `allowed` = (all blocks of the gold pages) ∪ scaffold — i.e. the
  ORACLE's evidence through PAQ's read path (original positions, other-page scaffold visible, binary mask).
- **mask-gold+rebase**: same, plus F3's query-position re-basing (suffix positions moved adjacent to the
  last gold block; §F3).
Compare against three cached/known anchors: fresh-read oracle (0.609), paqkv@5% (0.5315), full (0.5456).
Then: **read-mode tax = oracle − mask-gold** (position/mask/scaffold component isolated by the rebase arm);
**selection tax = mask-gold − paqkv**.

(ii) **Why decisive for longdocurl.** Every Tier-1 candidate bets on a different tax: F1/F3 bet the
read-mode tax is large; F2 bets conversion-under-mask is trainable; P0's C-STRUCT bets structure completion
matters. One ~2 GPU-hr run prices all of them. It also directly tests the E2 design's "no fragmentation by
construction" assumption, which is currently load-bearing and unverified.

(iii) **Implementation.** `allowed_from_pages(ctx_end, runs, gold_pages)` already exists in
`scripts/paqc_spike.py`; the arm is a ~20-line addition to the P0 driver (`paqc_p0_miss.py`). Gold pages
from the eval annotations (DEV pin only — this is a diagnostic, never a method: gold labels never feed a
deployable path). Run on P0's frozen 27 miss + 15 control docs (all queries, ~250 decodes/arm) — or, if the
human prefers not to reopen P0 v2, as a standalone X-probe on the same doc IDs immediately after P0.
**Protocol point for the human/orchestrator:** adding arms to the frozen P0 requires a v3 re-freeze +
off-meter Sol ping (the v1→v2 precedent); the alternative (standalone probe, same docs, same stratified
estimator) costs ~30 extra prefill-minutes and keeps P0 sealed. I recommend the standalone form.

(iv) **Kill-gate (it IS one).** Pre-freeze the decision table:
- read-mode tax ≥ +0.03 (stratified Δ̂ on the 42-doc sample, oracle vs mask-gold) → F1/F2/F3 are funded;
  the tax's rebase-arm share decides F3's priority.
- read-mode tax < +0.01 AND P0 shows misses are recall-bound → selection is the wall and is ceiling-capped
  → recommend the "revisit target" fork to the human (this note's honest STOP condition).
- middle band → F2 remains the primary bet (conversion trainable even where the zero-shot tax is small).

(v) **Effect.** n/a (diagnostic). (vi) **Cost.** ~2 GPU-hr (42 prefills amortized with P0's own run + ~500
short decodes). (vii) **Novelty.** None claimed — internal instrumentation. (viii) **Dead-end check.** Not a
selection tweak, not resolution, not a wrapper; gold labels used diagnostically only (same standing as the
oracle arm itself).

### F1 — GRADED VISIBILITY: the soft-mask λ-family (architecture; training-free)

(i) **Mechanism.** Replace the binary additive mask with a graded one: selected blocks and scaffold get 0;
unselected context gets **−λ** (finite) instead of −inf. Softmax renormalization then *suppresses but does
not delete* unselected content: with per-query selection unchanged, the selection becomes a **per-query
attention prior** rather than a hard gate. Two frozen variants:
- **F1-a (uniform λ):** one scalar; λ=0 ≡ full-context, λ=∞ ≡ paqkv — both endpoints already verified in
  the harness (TEST-A identity; screen arms), so the family *contains both current arms* and the sweep asks
  whether the interior beats both ends.
- **F1-b (score-shaped):** penalty −λ·(1 − s̃_b) with s̃_b the min-max-normalized V0 block score — the
  attention prior follows the evidence distribution (2 params: λ, plus the normalization floor).
A one-line note on why this is not "just turn selection off": at moderate λ (2–4 nats), unselected mass is
suppressed ~7–50× post-softmax but a strongly matching key (a table header adjacent to a selected cell; a
caption; the second hop once the draft names it) can still win attention. Exclusion becomes emphasis.

(ii) **Why longdocurl.** Fact F-A: the hard mask *loses* to full-context there while winning on mmlongdoc —
longdocurl wants more context, mmlongdoc wants less noise. A graded mask is the only training-free mechanism
that can serve both with ONE frozen config: strong emphasis ≈ hard selection where evidence is atomic;
graded access preserves the 2-D structure (headers/captions/units) that binary masking strands. It attacks
the read-mode tax exactly where F0 will (if F-A's sign is causal) locate it. And per Sol's correction, this
is NOT ceiling-capped by the answer-union analysis: a graded read can produce answers neither the hard-mask
nor the full read produced.

(iii) **Implementation.** `_add_mask` currently maps bool→{0, −inf}; change to float penalties (build the
row as 0/−λ/−λ·(1−s̃) instead of 0/min). Identity tests: λ=0 reproduces the cached full rows token-for-token;
λ≥30 reproduces paqkv rows (numerically −30 nats ≈ hard for bf16 softmax). Freeze the grid BEFORE GPU:
λ ∈ {1, 2, 3, 4, 6} for F1-a; {(2, floor 0.2), (4, floor 0.2)} for F1-b. Sweep on the 30-doc screen (BOTH
cells, 321 q, cached baselines paired); select ONE (variant, λ) on the screen; confirm at 80-doc DEV.
Report attention-mass shares (selected vs unselected) so "measurably ≠ full-context" is documented.

(iv) **Kill-gate.** Screen sweep (~2–3 GPU-hr, 5–7 arms × 321 short decodes off one prefill set): KILL
unless some frozen-grid λ gives **screen longdocurl (softpaq − rf) ≥ +0.035 AND mmlongdoc Δ(soft − hard
paqkv) ≥ −0.02**. (The screen's small-n means this is a trigger, not a graduation — same two-stage logic as
P0.) Note the screen's own λ=∞ and λ=0 anchors are already on disk: 0.5172 and 0.5141 — the interior must
beat both by a visible margin to survive.

(v) **Effect vs the bar.** Ceiling unknown (this is the first arm family whose ceiling is NOT bounded by
answer-unions of existing arms). Plausible landing zone if the read-mode tax is real: full + (0.005–0.02) →
delta vs rf +0.038–0.053. p(clears the DEV bar alone) ≈ **15–25%**. Variance bonus: a graded read should
track full-context's per-doc profile (its delta-sd vs rf is what made full−rf straddle at +0.033); any
interior improvement with full-like variance clears more easily than paqkv-like variance.

(vi) **Cost.** ~2–3 GPU-hr screen; +~5 GPU-hr 80-doc confirm for the one chosen config.

(vii) **Novelty + related work.** The soft-bias operator itself now has a direct text-LLM precedent:
**DySCO** (Ye, Zhang, Yin, Yen, Chen — Princeton PLI, arXiv:2602.22175, 2026) adds `+log(β)` to the
pre-softmax logits of selected tokens (equivalent by softmax shift-invariance to our −λ on unselected),
everything visible, training-free — and reports **+6.7 LongBench-v2 and +2.8 MRCR at 128K**. PASTA
(ICLR 2024, arXiv:2311.02262) showed graded head-subset reweighting (+22% avg) for instructed spans.
So F1's *direction* is literature-validated, which raises confidence the interior of the λ-family is
non-trivial; the honest novelty claim shrinks to the port that matters for the paper: **graded visibility
over a retained VISUAL M-RoPE cache, scored by the reader's own per-query re-selection, under prefill-once
amortization, on dense-document VQA** (DySCO is text, YaRN-based, QRHead-scored, reasoning-benchmarks).
Cite DySCO prominently; do not claim the operator. Cousins: Quest (ICML 2024, arXiv:2406.10774 — retained-
but-masked per-head page selection, the architecture nearest ours), the wiki's CALM two-stream ablation,
STaR-KV's entropy-adaptive temperature. One mechanism warning from the sink literature (arXiv:2309.17453,
2410.10781): masking the softmax's release valve strands attention mass — our scaffold-always-visible
design already keeps BOS/system tokens (the sink) visible, worth stating as a design property.

(viii) **Dead-end check.** Not a scorer swap (V0 unchanged), not a budget gate (budget unchanged), not a
union of existing arms (new answer distribution), no second model. The efficiency story is unchanged
*truthfully*: PAQ-KV's decode already attends the full cache width under the additive mask — graded
visibility costs zero extra FLOPs; the method's economics remain "prefill-once, no re-read, no index".

### F2 — PAQ-R: cache-compatible conversion adaptation, trained UNDER the mask (training; the big bet)

(i) **Mechanism.** A LoRA adapter on **q_proj, o_proj, and MLP (gate/up/down) ONLY — k_proj/v_proj excluded
at every layer** — so the K/V of any token computed with adapters on equals the base model's K/V... more
precisely: adapters are ACTIVE only on the per-query suffix forwards (question + generated tokens),
and the document prefill runs pure-base. Because k/v projections carry no LoRA anywhere, the *cached* context
K/V used at decode are byte-identical to today's, and one prefilled cache serves both the frozen baseline
arms and the adapted reader. This is exactly the published **Activated-LoRA** pattern (Greenewald et al.,
IBM, NeurIPS 2025, arXiv:2504.12397): adapt only tokens after an invocation point; the paper *proves* prior
tokens' K/V equal the base model's and measures **median quality gap 0.0% vs standard LoRA** across 28
task-model pairs (caveat: needs somewhat higher rank, r≥32, because it cannot reshape context-token
representations; never demonstrated on a VLM — that port is ours). One design decision it surfaces: the V0
preview runs adapters-OFF (selection stays the frozen, validated scorer; the adapter must not co-adapt the
selector).
**Training matches inference exactly** (the codex/Sol packed-context principle from the B-lane review, now
applied to the *reader*): each training example is (packed multi-page doc prefix → base-weights KV) +
(V0-selected 5% restricted mask) + (question suffix, adapters on) + the objective below.
**The existence proof this bet rests on** is now published, on the text side: **Block-Attention** (Sun, Wang
et al., ICLR 2025, arXiv:2409.15355) — zero-shot, forcing an 8B to decode over independently-encoded KV
blocks costs ~20 points (Llama3-8B → 48.0 avg); after **20K samples** of matched-format SFT it reads 68.4 vs
67.9 for full self-attention, and Mistral-7B under the trained restriction *beats* dense (62.3 vs 59.6).
**Sparse RAG** (ICLR 2025, arXiv:2405.16178) shows the same with a rank-4 LoRA: trained selective-cache
decoding beats dense RAG while attending to 22–39% of the caches. Restricted-attention reading penalties are
trainable away with 10⁴-scale matched-format data — and our required margin over full-context is +0.006
(§1.1), far less than what Block-Attention recovered. (Milder shift in our favor: their blocks are
independently encoded; our cache is prefilled with full attention and only *masked* at decode.)

(ii) **Why longdocurl.** It attacks the two biggest untapped masses at once: the 39.1% conversion wall
(train grounded evidence→answer extraction on dense/tabular pages) and the read-mode tax (the reader has
never *seen* Swiss-cheese attention; F0 measures how much that costs; F2 trains it away — the LLoCO/F27/CEPE
precedent class, §2.2). It is also the only candidate that can *create* wins on queries where no current arm
is correct (39.1% of the set) — the pool every selection-side idea is locked out of.

(iii) **Implementation & training recipe.**
- **Data (provenance-clean by construction):** MP-DocVQA val (5,187 q, on disk, pHash-cleared) + DUDE train
  (fetch; PDF→page-JPG via the byte-identical render path) + a **rendered-synthetic structural curriculum**:
  programmatically generated financial-style tables/manuals (HTML→page images) with generated QA over cells,
  row/column aggregates, header lookups, and cross-page (2-hop) references — synthetic pages are
  provenance-clean by construction and target the exact failure family (2-D structural evidence). Hash ALL
  real training pages (64-bit pHash, Hamming ≤6, + OCR-text MinHash) against all 40,442 benchmark pages.
- **Packing:** MP-DocVQA/DUDE docs are ≤~25 pages; pack 2–5 documents per training context to 30–60K tokens
  (multi-doc packing matches the long-prefill positional regime; the question targets one packed doc — the
  others are in-context hard negatives, the strongest distractor form we can build off-benchmark). Include
  the ICAE lesson: multi-block concatenation examples must be IN training or the reader won't handle stitched
  visibility.
- **Mask curriculum:** per example, sample the mask from {V0@2.5%, V0@5%, V0@10%, gold-pages, full} with
  frozen probabilities (0.15/0.4/0.15/0.15/0.15) — budget-randomization is the HASTE-wiki recipe lesson;
  including full keeps the adapter from destroying full-context behavior; including gold-pages teaches the
  ceiling regime. V0 selections computed with the base model (frozen scorer — the adapter must not co-adapt
  the selector; preview runs adapters-OFF at train AND inference, so the deployed selector stays the frozen,
  already-validated V0).
- **Objective — two frozen recipe variants, decided at G1, not after benchmark contact:**
  - **F2-SFT (primary): mask-matched SFT** — answer CE (+ prompt-loss-weight ~0.1 per the LAGOM
    instruction-modelling lesson: huge "instruction" [the doc], short output) **+ a grounded LOCATE
    prefix**: train the output format "`p<page>: <answer>`" — a short page/region citation before the
    answer (teaches evidence-seeking; cheap to strip at scoring; doubles as instrumentation and as the hook
    for C-ITER's second pass). RAFT-style mix: ~80% of examples have gold evidence inside the mask, ~20%
    distractor-only teaching calibrated failure (RAFT, arXiv:2403.10131: P<100% beats 100%; RetRobust,
    ICLR 2024: ~1K mixed-relevance examples already remove retrieval-noise degradation).
  - **F2-RL (challenger): evidence-rewarded GRPO** — the **DocR1/EviGRPO** recipe (arXiv:2508.07313):
    reward = format + answer-ANLS + **evidence-block/page F1** (we get block attribution free from the
    LOCATE output), KL-anchored to base, single-page→multi-page curriculum. Why it earns a seat: DocR1
    moved a strong Qwen2.5-VL-7B **+14.3 on MultiHiertt, +10.6 on TAT-Doc, +9.3 on MultiChartQA from only
    4.8K samples** — dense financial multi-table content, the closest published proxy for our failure
    slice, and its ablation says mixed-data SFT gave only modest gains where evidence-rewarded GRPO gave
    double digits. GRPO is also architecturally cheap HERE: group rollouts share one prefill (prefill-once
    is a rollout-economics gift). Risk: RL infra on one 96 GB card next to 30–60K-token prefills; preprint
    status; reward hacking on numeric ANLS — hence challenger, not primary.
  - Ablation seat (not primary): self-distillation KL to the base model's own gold-pages-fresh distribution
    (the label-free HASTE-wiki recipe) — kept as ablation because our failure mode is *conversion*, where
    the base teacher is itself weak (39.1% wall), so gold answers/rewards are the better signal.
- **Hygiene:** r=32 (aLoRA needs headroom; LoRA-learns-less evidence says α=2r, all-module spread, lr
  ~1e-4: arXiv:2405.09673), dropout 0.05; ≤2 epochs over ~15–25K examples (SFT) or 5–10K (RL); 3 seeds
  trained, ONE primary seed frozen by external-dev selection before any benchmark decode (anti-gaming: no
  best-seed). Mix **10–25% general multimodal replay** — EMT (arXiv:2309.10313) shows even ONE epoch of
  narrow LoRA measurably degrades off-domain VLM behavior; the replay mix is not optional. Model-Tailor-
  style post-hoc parameter masking (ICML 2024, arXiv:2402.12048) is the rescue lever if mmlongdoc regresses.
- **Compute reality:** packed 30–60K-token visual examples, batch 1 + grad-accum, bf16, grad-ckpt on a
  96 GB Blackwell: ~2–5 s/step → 15K steps ≈ **10–20 GPU-hr per seed** (SFT); F2-RL ≈ 1K docs × (prefill +
  8 shared-prefill rollouts) ≈ 1.5–2.5 GPU-days. This is the program's largest single spend — hence the
  gate ladder below.

(iv) **Kill-gates (staged, falsification-first).**
- **G0 (CPU, ~1–2 days):** data build + provenance + packed-render selftests + mask-curriculum sampler +
  a 20-example overfit sanity (loss ↓ on CPU-scale truncations). No GPU verdict.
- **G1 (pilot, ~6 GPU-hr incl. eval):** 3K-step adapter on the pilot mix; evaluate on an EXTERNAL packed
  dev set (held-out MP-DocVQA/DUDE docs, packed long, V0@5% masks): PROCEED iff masked-regime accuracy
  lifts ≥ +0.05 over base under identical masks AND the same adapter changes rf-regime reading (contiguous
  retrieved-pages input) by < +0.01 — the **differential gate**, K5's objection made falsifiable. KILL
  otherwise (an adapter that helps everything equally is a generic reader upgrade a reviewer will hand to
  the baseline; an adapter that helps nothing is dead).
- **G2 (full train + DEV, ~1.5–2.5 GPU-day):** frozen config → 80-doc DEV, BOTH cells:
  longdocurl LB95(paqkv_R@5% − rf) > 0 AND mmlongdoc LB95(paqkv_R − paqkv_base) ≥ −0.02 (no-regression).
  Also decode the rf+adapter control arm (same reader for the baseline — the strongest honest comparison;
  report it regardless of which way it cuts).
- **G3:** Sol + codex cross-family review → human → (only then) the sealed one-touch under the frozen
  sealed-final protocol (which requires a fresh ColQwen2 pass and adversarial imputation as already frozen).

(v) **Effect vs the bar.** The pool is 39.1% (conversion) + whatever F0 assigns to the read-mode tax +
part of the 10.4% (better conversion also converts marginal selections). Literature anchoring, honestly
read: classic doc-VQA is SATURATED for this reader (Qwen3-VL-8B DocVQA 96.1 — no headroom there), and the
gains that reproduce on strong 7–8B bases live exactly on our failure slice: dense-table/multi-hop numerics
(DocR1 +9–14 from 4.8K RL samples; Docopilot +11 MMLongBench-Doc acc from multipage-native FT; Table-LLaVA's
structure curriculum; the one *visual*-RAFT datapoint, M-LongDoc, is the sober one at +4.6% relative).
Block-Attention's full recovery of a −20 restriction penalty is the mask-component anchor. Projected
honestly: **+0.02–0.06 overall** (table-slice concentrated), p(clears DEV alone) ≈ **20–30%**; p rises
stacked with F1/F3 (the adapter trains under the *chosen* soft-mask/rebase config — train-matches-inference
again).
- **Sanity guard the C1 way:** if G1's masked-regime lift lands < +0.02, the conversion wall is probably
  not adapter-sized at 8B (see F5's capacity diagnostic) — report and stop rather than scale up.

(vi) **Cost.** G0 ~2 CPU-days; G1 ~6 GPU-hr; G2 ~1.5–2.5 GPU-day. Data assets (packed renders, synthetic
tables) are reusable for F5 and any future reader work.

(vii) **Novelty + related work.** The claimed wedge: **cache-compatible reader adaptation for
restricted-attention decoding over a visual document cache** — (a) adapters that provably leave the shared
document cache byte-identical (aLoRA, arXiv:2504.12397 — text-only to date; the VLM port is ours),
(b) trained under the deployed mask distribution (train-matches-inference for *masks*: Block-Attention
arXiv:2409.15355 and Sparse RAG arXiv:2405.16178 do this for text-RAG block layouts; the 2601.18527
preprint does GRPO under top-k KV compression with modest gains; none touch a VLM, none use
query-conditioned re-selected masks over a retained cache), (c) grounded locate-then-answer output for doc
VQA under sparse visibility (grounding-supervised doc-QA exists single-page: Doc-CoB arXiv:2505.18603,
BBox-DocVQA arXiv:2511.15090; not under masks). RAFT (arXiv:2403.10131) is the text-RAG cousin;
LLoCO/ICAE/CEPE are the compressed-interface cousins; M-LongDoc (arXiv:2411.06176) is the visual
retrieval-aware-tuning cousin at page granularity. The literature agent's explicit gap-scan: *"no paper
fine-tunes a reader under attention-selected sub-page KV masks over visual documents"* — the slot is open;
if a closer neighbor lands, it demotes novelty, not feasibility.

(viii) **Dead-end check.** NOT the B-lane redux: B trained the *selector* on tiny cached attention features
(1152 weights, overfit); F2 trains the *reader* on tens of thousands of supervised examples — standard SFT
territory with the program's provenance discipline. NOT K5's generic reader-improvement: the differential
gate (G1) kills exactly that case. NOT a wrapper: one model, one adapter, no retriever. Selector stays the
frozen V0 (no selection-side claim touched). mmlongdoc no-regression is a frozen bar, not a hope.

### F3 — DECODE-POSITION RE-BASING (architecture; training-free; ~one line)

(i) **Mechanism.** The suffix (question + generated tokens) currently sits at positions ctx_end… (~130K on
big docs) — up to ~100K rotary-distance from the evidence it must read. Re-base the suffix's M-RoPE
positions to sit just after the LAST selected block's position (max over selected positions + margin;
text positions are the shared scalar across the three M-RoPE dims). Cached K/V untouched (nothing is
gathered or recomputed); only the *relative distances* question↔evidence shrink. Generated tokens stay
monotone after the re-based start.

(ii) **Why longdocurl.** The large-doc dead zone (44–102 pages; every arm ≈ 0.48; even the oracle only
0.534 on the screen's large half) is consistent with long-distance attention decay — and longdocurl's docs
are systematically longer than mmlongdoc's (~89 vs ~48 pages on the published corpora). Frozen-model
position-remapping has strong precedent: **STRING** (He et al., ICLR 2025, arXiv:2410.18745) shifts QUERY
position indices only — the paper states "no influence on caching keys and values", our exact constraint —
and gains **RULER@128K: Llama-3.1-70B 66.6→81.7, Qwen2-72B 53.7→84.6**, training-free. Lost-in-the-middle
(TACL 2024, arXiv:2307.03172) and the wiki's untrained-Qwen primacy result say the U-shape is
architectural; Found-in-the-Middle (ACL-Findings 2024, arXiv:2406.16008) gets +10 on RAG by *debiasing*
positional attention. Under a binary mask the intervening content is invisible anyway — there is no
semantic reason the question must "stand" 100K tokens away from what it reads. Honesty: all of this is
1-D text RoPE evidence on synthetic recall; the M-RoPE port and the recall→doc-VQA-accuracy conversion are
both ours to demonstrate.

(iii) **Implementation.** In `restricted_decode` and `preview_tok_scores`, derive the suffix position base
as `min(ctx_end, max(selected_positions)+G)` (G≈64) instead of ctx_end. Guard: never below the last
scaffold position of the last selected page (keeps page-label adjacency sane). Identity: with keep=100%
the re-base is a no-op by construction (max position = ctx_end−1). Two arms: rebase-hard (with current
binary mask) and, if F1 lives, rebase-soft.

(iv) **Kill-gate (two independent cheap forms — run either).**
- **(a) LIM probe (mechanism pre-gate, ~1 GPU-hr, no method change):** hold gold-page content fixed, vary
  its POSITION in the packed context (early/middle/late permutations of the same doc's pages on ~15 docs),
  decode under mask-gold. If accuracy is position-flat, position is not our bottleneck → F3 dead before any
  build (and F0's read-mode tax must be carried by mask semantics instead — cleanly separating F1's
  mechanism from F3's).
- **(b) Rebase arm riding F0:** +1 decode arm (~250 decodes ≈ 45 GPU-min). KILL if Δ(paqkv+rebase − paqkv)
  < +0.01 on the 42-doc stratified estimate, with the large-doc stratum reported separately (the mechanism
  predicts the effect concentrates there — a mechanism-consistency check, per the P0 causal-evidence
  discipline).

(v) **Effect.** +0.00–0.03 alone (STRING's +3 was on synthetic recall; conversion to doc-VQA accuracy is
undemonstrated). p(clears alone) ≤ 10% — its value is (a) it is nearly free, (b) it composes with F1/F2
(and F2 can train under it), (c) if F0's rebase arm moves mask-gold visibly, it upgrades every other lane's
projection.

(vi) **Cost.** ~1 GPU-hr marginal. (vii) **Novelty.** Query-side-only position re-basing over a *retained
masked* cache (no re-packing, no key recompute) appears unclaimed in the visual-doc setting; STRING/
SelfExtend re-map everything for text. Modest but real. (viii) **Dead-end check.** Not selection, not
resolution, not budget; M-RoPE hazard consciously avoided (cache positions untouched; only new-token
position ids change, the exact degree of freedom `full_pos` already parameterizes).

### F4 — DUAL-CHANNEL PREFILL: interleaved per-page STRUCTURED text (input architecture)

(i) **Mechanism.** Render the document prefix as [page-label, page-image, page-structured-text] per page —
structured text from a deterministic **structure-preserving** parser (table→Markdown/HTML, reading-order
paragraphs; MinerU/Docling/PP-StructureV3-class, run on the page JPGs, cached per doc; per-page token cap
~512, frozen). The KV pool now contains TEXT blocks alongside visual stripes; V0 scores both identically
(question→content attention is modality-agnostic); selection naturally goes cross-channel; decode can
convert numerals/cells/units from text tokens — the regime the LM was actually trained for — instead of
transcribing pixels.

(ii) **Why longdocurl.** This is now the single best-evidenced external lever for this exact cell. The
LongDocURL paper's own cross-modality ablation (Deng et al., ACL 2025, arXiv:2412.18424): Qwen2-VL-7B
**30.7 (pixels) → 45.3 (+14.6)** with structure-preserving Docmind text; Gemini-1.5-Pro +16.7; GPT-4o
66.2 with the text channel vs 64.4 pixels — while **naive extraction (PyMuPDF) is catastrophically WORSE
than pixels (−28 for GPT-4o)**. Independent replications of the direction: a fine-tuned 7B on Japanese
securities-report tables goes 0.876 (image) → 0.939 (+text) → 0.966 (HTML) — and beats zero-shot 72B pixel
reading by ~28 points (arXiv:2505.17625); DocVLM feeds compressed OCR tokens (64/page) alongside image
tokens into a frozen VLM: Qwen2-VL DocVQA 84.4→91.2 (CVPR 2025, arXiv:2412.08746); MM-Doc-R1: with a text
channel, Table flips from the worst to the BEST evidence category (arXiv:2604.13579); GPT-4o's own
LongDocURL profile is Text 70.7 vs Table 60.3 — tables are the known hard axis at every scale. The
counter-literature is equally clear about the failure mode: **parser quality is the entire effect**
(OHRBench, ICCV 2025, arXiv:2412.02592: "none of current OCR solutions is competent" naively; semantic OCR
noise degrades end-QA). Hence: structure-preserving parser or don't build. mmlongdoc risk is low (atomic
facts survive either channel; budget curve says selection quality, not channel, binds there) but the
no-regression bar still applies — its figure/chart-heavy items must not be crowded out by text blocks.

(iii) **Implementation.** Extend `_split_interleave`/`build_full_inputs` with a text segment per page;
extend `always_keep_ctx`/`stripe_blocks` so OCR tokens form their own 64-token blocks POOLED WITH visual
blocks under one budget (the 5% budget stays defined over the doc's total content tokens — honest
accounting: report realized channel shares). Parser frozen to ONE structure-preserving stack
(MinerU/Docling/PP-StructureV3-class, per (i) — not a bare OCR engine), outputs cached to
disk (CPU pre-pass, no GPU). KV growth: +~30–60% context tokens on dense docs; peak KV ~28 GB at the
biggest longdocurl docs — inside the 77 GiB observed peak envelope, but the top mmlongdoc docs (199K) need
the frozen per-page OCR cap to stay under memory; policy frozen before GPU.

(iv) **Kill-gates.**
- **G1 conversion-ceiling gate (~2 GPU-hr, the falsifier):** on P0's 27 miss-docs, decode the ORACLE arm
  ± OCR (fresh gold-pages read with OCR text appended): if oracle+OCR − oracle < +0.02 stratified, the
  channel cannot fund the bar → DEAD (the wall is not pixel-transcription). This gate needs no method
  build at all — it is a pure ceiling measurement, cheapest in this note after F0.
- **G2 method arm (screen, ~1 GPU-day incl. re-prefills):** paqkv-dual vs **rf and rf+OCR** (the retrieved
  pages re-read with their OCR text — the honest baseline; Sol's evidence-matching). PROCEED iff
  paqkv-dual − rf+OCR ≥ +0.035 on screen longdocurl with mmlongdoc no-regression.
- **G3:** 80-doc DEV bar as usual.

(v) **Effect.** The published deltas at 7B scale (+14.6 LongDocURL; +6.3 to +8.9 financial tables) are
from weaker readers than Qwen3-VL-8B, whose native OCR is strong (DocVQA 96.1) — the honest reason to
discount toward the low end; the counter-argument is that its long-context *dense-table* conversion is
exactly what has NOT saturated (our own 39.1% wall; GPT-4o's table gap persists at frontier scale).
Projected **+0.02–0.08 (wide, table-slice concentrated)**; p(clears vs rf+OCR) ≈ **20–30%**;
p(clears vs rf-as-published) higher but that claim is weaker and must be labeled (both bars reported; the
mandate-grade claim is the matched one).

(vi) **Cost.** Parser pre-pass CPU-only; G1 ~2 GPU-hr; G2 ~1 GPU-day (both cells re-prefilled).

(vii) **Novelty + related work.** OCR/text-hybrid doc-QA is established practice (the LongDocURL ablation
itself; MMLongBench-Doc's OCR+LLM baselines beating 12/14 LVLMs; DocOwl-line structure learning
arXiv:2403.12895/2409.03420; DocVLM's compressed OCR-in-context arXiv:2412.08746; MDocAgent's dual-channel
retrieval arXiv:2503.13964). The PAQ-native twist is **unified below-page KV selection over an interleaved
pixel+structured-text cache with per-query re-selection** — evidence chosen across channels by one scorer,
read under one mask, prefilled once. Nobody in the surveyed landscape co-locates both channels in one
retained cache and lets a per-query selector arbitrate between them; the nearest philosophical relative is
PDF-WuKong's learned in-model sparse sampler over interleaved text+figures (arXiv:2410.05970).

(viii) **Dead-end check.** Not resolution (adds a channel, not pixels; K4 untouched); not a second *model*
in the answer path (OCR is deterministic preprocessing, same class as the render pipeline — but this IS a
judgment call the human should ratify, since a reviewer could read "OCR engine" as a pipeline component;
the fairness arms make the comparison honest either way); not a selection tweak (selector unchanged).

### F5 — CAPACITY DIAGNOSTIC + DISTILL-UNDER-MASK (params → training)

(i) **Mechanism.** Two stages. **Stage A (diagnostic):** run Qwen3-VL-32B (fits: ~64 GB weights bf16 +
gold-pages-only contexts ≤ ~20K tokens ≈ 5 GB KV) on the 48 P0 misses + 40 control queries, oracle-style
(fresh gold pages, native res): measures whether the conversion wall is 8B-capacity-bound. **Stage B
(conditional method):** if ≥ ~40% of the miss-conversions are rescued by scale, distill: teacher = 32B
answers + locate rationales on the OFF-benchmark corpus (MP-DocVQA/DUDE/synthetic, §F2 data), student =
the F2 adapter trained on teacher outputs (distill-under-mask). The deployable method stays the 8B + LoRA
— "a reader-training recipe a smaller model can run" per the commissioning prompt; the 32B never ships.

(ii) **Why longdocurl.** Directly interrogates the 39.1% mass: if a bigger frozen reader converts the same
gold evidence, the wall is capacity/knowledge, and distillation gives F2 a teacher that actually clears it
(fixing F2's weakest link: CE on gold answers teaches format, a strong teacher teaches *procedure*). If the
32B does NOT rescue, that is decisive negative information: the wall is question/metric-bound, F2's ceiling
drops, and the honest program answer strengthens the "revisit target" fork.

(iii) **Implementation.** Stage A is inference-only (transformers, bf16, gold pages from annotations,
same scoring); ~90 queries × 2 arms (32B, and 8B re-decode as the paired control) ≈ 2 GPU-hr. Stage B
reuses F2's entire pipeline with teacher-generated targets (+~4 GPU-hr teacher labeling over ~20K examples
at ~0.7 s/q… realistically batched overnight; then the same G1/G2 ladder).

(iv) **Kill-gate.** Stage A: if 32B miss-rescue < 25% → Stage B DEAD (and F2's projection is cut in half —
frozen consequence, written before the run). Mechanism check: rescues must concentrate in
table/aggregation question types (else it's noise).

(v) **Effect.** Stage B inherits F2's band shifted by teacher quality: **+0.02–0.07 if Stage A fires
strongly**; p(clears | Stage A ≥ 40% rescue) ≈ 30–40%; unconditional p ≈ **12–20%**.

(vi) **Cost.** Stage A ~2 GPU-hr (+ one-time 32B download); Stage B ≈ F2's cost + ~0.5 GPU-day labeling.

(vii) **Novelty.** Distillation per se none; *mask-conditioned* distillation for cache-restricted decoding
inherits F2's wedge. The diagnostic itself is the valuable, publishable anatomy either way ("is the
conversion wall capacity-bound?" — a number reviewers will want regardless of outcome).

(viii) **Dead-end check.** Not "use a bigger model" (32B is scaffolding, never deployed); not the wrapper;
teacher data provenance identical to F2's.

### F6 — PER-LAYER / PER-HEAD MASK ALLOCATION ("true Quest"; conditional architecture)

(i) **Mechanism.** The mask is currently ONE global keep-set for all 36 layers × 32 heads (the E2 note
lists per-layer/per-head selection as designed-but-unbuilt). Allocate visibility by head class: retrieval-
heavy heads (top-quartile by the wiki's retrieval-score maths, computed once offline on off-benchmark
probes) get the selected blocks; local/structural heads get selected blocks ∪ a structural halo (row-band
neighbors); a small frozen set of diffuse heads keeps FULL visibility (the "peripheral vision" channel —
the per-head version of F1's graded access). One frozen allocation rule, no benchmark tuning.

(ii) **Why longdocurl.** Same read-mode-tax logic as F1, but head-resolved — and the uniform-vs-
heterogeneous evidence is the strongest single number in the mask literature: **MoA** (arXiv:2406.14909)
lifts fact-retrieval **25%→98%** at the SAME attention density by replacing one uniform rule with
per-head/per-layer heterogeneous spans; **Ada-KV** (arXiv:2407.11550) +9.3 LongBench at 20% cache from
head-wise budget reallocation alone; **VL-Cache** (ICLR 2025, arXiv:2410.23317) shows per-layer budgets
hold DocVQA at 10% cache on document VLMs specifically; SparseMM (arXiv:2506.05344) finds sparse
query-dependent "visual heads" in MLLMs; DuoAttention/RazorAttention (arXiv:2410.10819, 2407.15891)
formalize the retrieval-vs-streaming head split (streaming heads don't need far blocks at all). Heads
specialize; one global keep-set for 36×32 head-slots is the design the literature most consistently
penalizes. Two cautions: retrieval heads are causal when masked (hallucination-onto-sinks is the starving
signature, arXiv:2404.15574), and head identities do NOT transfer across model families (arXiv:2606.21249:
Qwen and OLMo move in opposite directions) — every head class must be measured on Qwen3-VL itself, on
off-benchmark probes. If F1's uniform λ shows signal but plateaus, the head-resolved version is the
natural second step; if F1 is flat, F6 is unlikely to differ → strictly conditional.

(iii) **Implementation.** Per-layer mask injection via forward pre-hooks swapping the additive mask tensor
per layer (the sdpa path takes the mask as an argument — moderate surgery, CPU-selftestable against
`allowed_matrix`); head-level requires expanding the 4D mask on the head dim (memory: S×kv_len×32 bool per
layer — build per-layer on the fly, ~0.5 GB transient). Head classes computed offline from MP-DocVQA
probes with the wiki's retrieval-score recipe (~600 probes, CPU + one cheap GPU pass).

(iv) **Kill-gate.** Only triggers if F1 shows interior-λ signal ≥ +0.02 but < the bar. Then: one frozen
allocation arm on the screen (~2–3 GPU-hr). KILL below screen-longdocurl +0.035 as in F1.

(v) **Effect.** +0.00–0.03 over F1's best; p(clears alone) ≈ **10%**; real role = F1's upgrade path.

(vi) **Cost.** ~3 GPU-hr conditional. (vii) **Novelty.** Quest/HeadKV/DuoAttention are eviction/efficiency
methods with binary per-head budgets on TEXT; a per-head-class *visibility policy* over a retained VLM
cache for accuracy is a fair wedge. (viii) **Dead-end check.** Not a scorer swap (V0 still ranks blocks);
not V1-redux (no benchmark-derived heads — off-benchmark probe selection only, the exact discipline the
B-lane review demanded).

### F7 — ALGORITHMIC READING: draft-anchored re-selection, decomposition, verification (post-P0; conditional)

C-ITER (draft → re-preview → re-decode) is FROZEN inside P0 and is not re-designed here. What this section
adds is the literature-informed **upgrade path if P0's C-ITER arm shows signal**, plus the honest effect
accounting the P0 protocol asked for.

(i) **Mechanisms (three composable pieces, all over the SAME retained cache — re-selection is nearly free
post-prefill, which is PAQ's structural advantage in this whole family):**
- **Anchor-union draft conditioning** (upgrade to C-ITER): re-score with [question ∥ *extracted entities/
  sections/years* from the draft] rather than the raw draft (Iter-RetGen's error analysis: 65% of residual
  failures = retrieval misled by wrong first-pass reasoning); new selection = top-k(conditioned) ∪ top-m
  original anchors (a wrong draft must never evict the hop-1 evidence); re-decode with the ORIGINAL
  question (already frozen in P0); revise ONLY on new-evidence contradiction/completion — intrinsic
  re-asking without new evidence is net-harmful (Huang et al., ICLR 2024, arXiv:2310.01798: HotpotQA
  49.0→43.0 over two intrinsic rounds).
- **Draft-attention block scoring** (the mechanistically purest extension of reversibility): score blocks
  by the attention mass of the DRAFT's generated tokens over block keys (sink-filtered), union with
  question-attention. Attrieval (arXiv:2503.09819) does exactly this in text — Llama-3.1-8B MuSiQue 63 vs
  53, HotpotQA 71 vs 59 — on the diagnosis that *the draft's attention reveals second-hop facts even when
  the draft doesn't verbalize them*. AttentionPredictor (arXiv:2502.04077) independently documents
  within-generation "query shifting" — the mechanistic reason committing one selection loses, i.e. direct
  literature support for the paper's reversibility jewel worth citing regardless of this lane's fate.
- **Sub-question decomposition + per-sub-question re-selection** for list/cross-element queries
  (longdocurl is 32.5% list answers, 37.1% cross-element — exhaustive aggregation punishes single-shot
  selection), and/or a **verification pass** before emitting (HiEvi-RAG's ablations on longdocurl itself:
  verification −4.5, decomposition −2.7, iteration −1.9 when removed; arXiv:2607.04625 — a heavy
  re-encoding pipeline, but the *ablation structure* tells us which algorithmic pieces carry value).
- **Selection-diversified best-of-N (the PAQ-native form of self-consistency).** Sample N=8–16 answers per
  query, perturbing the BLOCK SELECTION across samples (jitter the top-k boundary / resample near-threshold
  blocks) rather than only temperature — decorrelating exactly the systematic table-misread errors that
  plain temperature-BoN leaves correlated; confidence-weighted vote (Self-Calibration, arXiv:2503.00031:
  SC-level accuracy at ~16 samples). The honest 8B-multimodal band for vanilla SC is +3.4–4.4pp at N=128
  (MMMU, per arXiv:2509.05542) — discounted for extractive/list answers → **+0.01–0.03 here**. The
  K5-fairness argument is specific and testable: rf's evidence set is FIXED per query (no selection to
  diversify — its only diversity axis is temperature) and its N decodes cost N fresh re-reads, while ours
  ride one cache. The decisive screen experiment is paqkv-BoN(selection-diverse) vs paqkv-BoN(temperature)
  vs rf-BoN(temperature) at matched N: if selection-diversity beats temperature-diversity, the differential
  is mechanism-specific, not generic test-time compute. (~0.5 GPU-day, one cell.) A per-doc verified
  cheatsheet across queries (Dynamic Cheatsheet, EACL'26, arXiv:2504.07952) is the same ask-many-native
  logic at near-zero cost — expect ≤+0.01–0.02 at 8B with only ~5.8 q/doc, compose-only.

(ii) **Gating.** Answer-confidence gates are leaky at 8B (AUROC ≈ 0.6–0.75; verbalized confidence
near-uninformative; FLARE's gate is ~random and mis-gated iteration went net-NEGATIVE on MuSiQue —
arXiv:2501.12835 Table 1). The better-classified trigger is the QUERY (multi-hop/list-type routing,
AdaptiveRAG-style), which for us is cheap: gold-page count is unavailable at test time but list-answer
format and question type are detectable from the question itself.

(iii) **Honest effect.** The text literature's rescue arithmetic diluted to our corpus (10.4% capturable,
~30–40% multi-hop, leaky gates, one extra decode): **+0.01–0.02 overall for the iteration pieces, +0.01–0.03
for selection-diverse BoN** — stack partners, NOT bar-clearers alone (though BoN + iteration together, both
riding the same cache, plausibly reach +0.02–0.04 combined at 2–16× decode cost, which the amortization
story absorbs honestly: decodes are the cheap currency of prefill-once). On the multi-hop slice
specifically ≈ +0.03–0.05 (0.462 → ~0.49–0.51). MM-Doc-R1's +10.0 on multi-evidence questions (vs +5.7
single) is the visual-domain confirmation that iteration differentially rescues exactly our weak stratum
(arXiv:2604.13579 — note it trains on longdocurl, so its absolute numbers are contaminated for comparison;
its mechanism evidence stands).

(iv) **Cost/novelty/dead-ends.** Costs one preview + one decode per fired query (≤2 rounds, frozen);
novelty: the iterative digest's explicit gap-scan found NO published answer-conditioned re-selection inside
a frozen sparse-KV *visual* reader (Attrieval = text + prompt re-injection; SpecKV arXiv:2506.08373 =
draft-model KV compression; Quest/Recycled-Attention = state-conditioned, no draft semantics) — the slot is
open and composes with the paper's reversibility narrative. Collision check: this is P0-owned machinery
plus upgrades; no external retriever; MoLoRAG (arXiv:2509.07666) and MM-Doc-R1 are related-work ONLY
(benchmark-contaminated training data).

### F8 — TEST-TIME TRAINING / PER-DOC ADAPTATION (mostly negative; ONE live conditional variant)

The commissioning prompt names TTT explicitly. The literature pass sharpened the picture: the bulk of the
family stays LOW-ranked with reasons on the record, and one variant earns a conditional lane.

**The negative case (most of the family):**
- **Raw-document NTP does not fix conversion — three independent published negatives.** Cartridges' own
  ablation (NTP-on-corpus fails their FinanceBench-style eval; distillation objective needed, +8.6 ChRF
  over NTP; arXiv:2506.06266), EntiGraph's raw-CPT baseline (barely moves without 600M diverse synthetic
  tokens; ICLR'25, arXiv:2409.07431), Ovadia's FT-vs-RAG (RAG ≈0.875 vs FT ≈0.50 on new-knowledge QA;
  EMNLP'24, arXiv:2312.05934). LIFT's authors concede gains are *local extraction*, "not the capacity to
  associate information across a document" (arXiv:2412.13626). And distilling toward full-context behavior
  cannot exceed the thing it distills — our full-context is 0.5456, below the bar.
- **Cartridges' cost kills it at our budget**: ~240 H100-min per ICL-quality cartridge (Llama-8B), 12–48×
  our ~5–20 GPU-min/doc envelope, and the paper's curves say undertrained cartridges are strictly WORSE.
  (The one clever salvage — a mini-cartridge distilled from a hi-res full-attention teacher-view of the
  same model, appended-KV so nothing is invalidated — is recorded as an overnight/offline idea only.)
- **Per-doc TTRL/GRPO is structurally wrong here**: majority-vote pseudo-rewards fail where errors are
  SYSTEMATIC (table misreads are), and ~5.8 queries/doc is far too few for stable RL (arXiv:2504.16084 +
  the LAGOM verifier-alignment lesson: a proxy reward can improve 7× while the target stays flat).
- **The VLM-TTA field is audited as largely illusory** even for classification ("The Illusion of
  Progress?", arXiv:2506.24000: most methods since TPT add ~nothing under fair eval and damage
  calibration); there is NO published TTT/TTA for generative long-doc VLM QA — first-of-kind risk cuts
  both ways.

**The live variant — F8-a "visual qTTT" (conditional; rides F2's infrastructure):**
qTTT (arXiv:2512.13898) is, on closer read, architecturally OURS: per-DOCUMENT (question-agnostic →
amortizes over ~5.8 q/doc), W_Q-only updates (the frozen block-KV cache stays valid **by construction** —
same constraint class as F2's adapter), ~28 s/doc at 4B/8K, and its gains concentrate on **multi-hop and
comprehension, not summarization** (MuSiQue 7.5→30.5; QuALITY 76.2→87.0; QMSum flat) — conversion-adjacent,
not recall-flavored. Two successors refine it: EASE-TTT (+≤1.9pp over qTTT at ≤1.7B, arXiv:2606.06906) and
Self-Guided TTT (Meta/UVA, arXiv:2607.09415: model marks relevant spans, LoRA-r16 W_Q, Qwen3-4B-Thinking
LongBench-v2 40.4→47.7). The internal C1 kill was a *replication-lane triage* (text, pre-build, different
task regime), not a refutation of the mechanism. The visual port: after prefill, 16–32 NTP steps on
text-target streams over the ~10–20 densest pages (targets = interleaved structured text if F4 exists,
else self-transcriptions filtered by 2-sample agreement — never train on low-agreement spans), W_Q-LoRA
r=8–16, THROUGH the restricted mask; one adaptation per doc, est. 3–15 GPU-min/doc at 8B (the long-cache
backward is the unmeasured item — flag before building). Free bonus: W_Q updates also move the preview
scorer, so selection adapts per-document without touching the cache.
- **Gate:** strictly conditional on F2-G1 passing (if offline mask-training doesn't transfer, per-doc
  training won't either) — then a 10-doc pilot (~3 GPU-hr) on screen docs; KILL below +0.02 on those docs.
- **Honest effect:** low-single-digit points, could be zero (4B→8B shrinkage; gold-page failures are
  short-effective-context, weakening the score-dilution rationale; transcription-noise risk on exactly the
  hardest tables). p(clears alone) ≤ 10%; its role, if alive, is a per-doc top-up on the F2 stack — and the
  first-of-kind slot ("TTT for generative long-doc VLM QA") is confirmed open by the sweep.

### Adjuncts (sub-bar by construction; free riders only)

- **A1. Content-free-query scorer calibration** (prior note's 3c): subtract a generic-probe attention
  profile from V0 scores (TF-IDF-style lift). Ceiling-capped by the 10.4% pool; keep only if P0's recall
  taxonomy shows systematic sink/position bias in V0 selections; ~0 marginal cost inside any screen run.
- **A2. Multi-hop budget split** (HASTE fixing-multi-key maths: per-page floors + saturation transform so
  one dense region can't monopolize the 5% budget). Same cap; a C-ITER companion, not a lane.
- **A3. Attention-temperature on the suffix** (YaRN's 1/√t logic under masked decode): one scalar, rides
  any F1 sweep for free; watch-item only.

## 4. What this note does NOT propose (dead-end collision map)

| dead end (killed) | nearest idea here | why no collision |
|---|---|---|
| K1 scorer ensembles (≤+0.021) | F6 head-classes | F6 changes *visibility semantics*, not the block ranking; V0 stays the only scorer |
| K2 budget gates (≤+0.023) | F1 λ | λ modulates *how* unselected content is suppressed, not how much is selected |
| K3 geometry (tile∨stripe +0.024) | P0's C-STRUCT | owned by P0; F-candidates don't re-litigate geometry |
| K4 read-resolution (structurally dead) | F4 OCR | F4 adds a *channel*, not pixels; no upscaling anywhere |
| K5 generic reader-side improvement (no differential vs rf) | F2/F5 | the G1 differential gate *requires* the adapter to help the masked regime and NOT the rf regime; rf+adapter is a mandatory reported control |
| C-ROUTE wrapper (mandate-fail) | — | no candidate runs ColQwen2 or any second model in the answer path |
| B-lane learned selector mixture (overfit STOP) | F2 | F2 trains the READER on ~20K supervised examples, not a 1152-weight selector on cached features; selector frozen at V0 |
| V1 expert-head scorer (NO-GO; hurt mmlongdoc) | F6 | heads chosen off-benchmark for *visibility classes*, never as the scorer; mmlongdoc no-regression bar frozen on every candidate |
| 3f query expansion (helps ColQwen2 too; not pursued) | F7 | draft/decomposition conditioning feeds OUR selector only, inside the cache; rf cannot consume it without becoming a different (reported) baseline |
| qTTT-LM (killed variant; "do not re-run as-was") | F8-a | F8-a is NOT as-was: visual port, per-doc amortized, gated strictly behind F2-G1 evidence that mask-regime training transfers at all; the C1 kill was replication-lane triage in a different (text, aggregation-task) regime — stated openly so the human can veto the distinction |

## 5. Probe ladder (cheapest-decisive-first), stack endgame, and honest odds

| # | probe | cost | what it decides |
|---|---|---|---|
| 0 | **P0 v2 (already frozen & authorized)** | ~3–4 GPU-hr | recall-vs-conversion on the misses; gates C-STRUCT / C-ITER (→F7) |
| 1 | **F0 mask-tax decomposition** (+ F3 rebase arm riding it; optional LIM position probe) | ~2–3 GPU-hr | sizes the read-mode tax → funds/kills F1-F2-F3; tests E2's core assumption |
| 2 | **F4-G1 oracle±structured-text ceiling gate** | ~2 GPU-hr | is the conversion wall pixel-transcription? (funds/kills F4 before any build; framing-neutral, no method change) |
| 3 | **F5-Stage-A 32B capacity diagnostic** | ~2 GPU-hr | is the wall capacity-bound? (re-prices F2 up or down; publishable anatomy either way) |
| 4 | **F1 soft-mask screen sweep** | ~2–3 GPU-hr | does graded visibility beat both of its own endpoints? |
| 5 | **F2-G0/G1 data build + pilot adapter** | 2 CPU-days + ~6 GPU-hr | does mask-regime training transfer differentially? (the big bet's cheap kill) |
| 6 | conditional: F2-G2 full train (SFT or EviGRPO) / F4-G2 / F6 / F7 BoN screen / F8-a pilot | 0.5–2.5 GPU-day each | the mandate run candidates + stack partners |

Everything through row 5 costs **~13–16 GPU-hr total** and settles which (if any) mandate-grade
configuration gets built. Note the diagnostics rows 1–3 are mutually independent and individually
decisive — they can run in any order or interleaved with P0 on the GPU lock. The stack endgame: freeze ONE
combined config — [F1 λ* or hard mask, per F0/F1] + [F4 dual-channel iff both its gates fire] + [F3 iff it
moved] + [F2 adapter trained under exactly that final config] + [P0's graduating arm if any] — then the
single 80-doc DEV bar, Sol/codex review, human sign-off, sealed one-touch (fresh ColQwen2 pass + adversarial
imputation per the frozen protocol). No post-hoc member shopping: the stack is frozen before its bar run.
(If F4 joins the stack, the baseline side of the sealed run gains the rf+structured-text control arm and
the fresh ColQwen2 pass must cover it — priced into F4-G2's GPU-day, flagged for the sealed protocol
re-freeze.)

**Honest odds** (my estimates, stated to be argued with): p(some Tier-1 probe shows a fundable ≥ +0.03
signal) ≈ 50–60%; p(the frozen stack clears the 80-doc DEV bar) ≈ **30–40%**; p(sealed confirms | DEV
clears) ≈ 60–70% (winner's curse + 73-doc power + distribution shift); **net p(mandate satisfied on
longdocurl) ≈ 20–28%**. If F0+P0 return "no read-mode tax, recall-bound misses," the honest number drops
to ≤ 10% and this note recommends surfacing the mandate-vs-science tension (the retro's fork (c)) rather
than spending the sealed set.

## 6. Flags for the orchestrator / human

1. **F0 protocol choice:** amend P0 to v3 (adds mask-gold arms; requires re-freeze + off-meter Sol ping) vs
   run F0 standalone on the same 42 docs right after P0 (~30 min extra prefill). I recommend standalone —
   P0 v2 stays sealed as authorized.
2. **F4's parser question is a mandate-interpretation call**: is a deterministic structure-preserving
   parser (MinerU/Docling-class, run once per doc like the render pipeline) "preprocessing", or a pipeline
   component (wrapper-adjacent)? The fairness arms (rf+structured-text reported) make the comparison honest
   either way, but the human should ratify the framing BEFORE the G2 build (G1's ceiling gate is
   framing-neutral and can run regardless). Note the counter-risk is real and published: naive text
   extraction HURTS (−28 for GPT-4o on longdocurl) — if F4 proceeds, parser choice is a frozen, audited
   config item, not an afterthought.
3. **F2 is the program's largest proposed spend** (~2–3 GPU-days end-to-end). The G0/G1 ladder exists so
   that ~6 GPU-hr buys the kill/fund decision; no full train without G1's differential gate passing + human
   look at the pilot numbers.
4. **mmlongdoc protection is frozen into every gate** (no-regression LB95 ≥ −0.02): the mmlongdoc beat is
   the paper's crown asset; no longdocurl lever may spend it.
5. **The numbers correction (§1.1) should propagate**: the commissioning prompt's full-context 0.5141 is
   the screen value; 80-doc full is 0.5456. Any future bar arithmetic that used 0.5141 for the DEV cell
   overstates the headroom above full by ~3 points.
6. **Sealed discipline unchanged**: nothing in this note touches `paqb_fresh_pin.json`; every candidate's
   path to the sealed set runs through the existing frozen sealed-final protocol, one variant, one touch.

## 7. Literature appendix (per-lane; citations backing §2–§3)

All IDs below were found and (unless flagged) verified against arXiv/ACL/CVPR pages by the literature
agents this session. Items marked ⚠ are lightly-verified (very recent preprints or IDs from memory) —
re-verify before manuscript citation. Full per-lane digests are in the session transcripts; the ACL-2025
adaptive-retrieval tables were read from a saved PDF in the session scratchpad.

**Mask / KV architecture (F1, F6):** DySCO — soft additive log(β) bias on selected tokens, +6.7
LongBench-v2 @128K, training-free (arXiv:2602.22175, Princeton PLI 2026); PASTA attention steering, +22%
avg (ICLR'24, arXiv:2311.02262); Quest — retained-but-masked per-head page selection, lossless at ~2.4–5K
budgets (ICML'24, arXiv:2406.10774); MoA — uniform→heterogeneous per-head/layer masks: fact-retrieval
25%→98% at equal density (arXiv:2406.14909); Ada-KV head-wise budgets +9.3 LongBench @20% (arXiv:
2407.11550); VL-Cache per-layer budgets hold DocVQA at 10% cache on doc-VLMs (ICLR'25, arXiv:2410.23317);
SparseMM query-dependent visual heads (arXiv:2506.05344); SnapKV (NeurIPS'24, arXiv:2404.14469);
PyramidKV ⚠ (arXiv:2406.02069); H2O ⚠ (arXiv:2306.14048); RocketKV coarse→fine (ICML'25, arXiv:
2502.14051); FreeKV (arXiv:2505.13109) / CAKE (arXiv:2503.12491); retrieval heads — sparse, causal,
mask-them-and-hallucinate (arXiv:2404.15574); QRHead/QRRetriever query-focused heads, +>10% multi-hop
retrieval, validated on Qwen (EMNLP'25, arXiv:2506.09944); DuoAttention (ICLR'25, arXiv:2410.10819);
RazorAttention (ICLR'25, arXiv:2407.15891); SeerAttention gate-only self-distilled selector, backbone
frozen (arXiv:2410.13276; -R arXiv:2506.08889); head/RoPE effects are family-specific — measure on Qwen
itself ⚠ (arXiv:2606.21249); attention-sink mechanics (arXiv:2309.17453, 2410.10781; Softpick arXiv:
2504.20966); Nüwa — spatial-anchor restoration recovers grounding 7%→47% under pruning ⚠ (arXiv:
2602.02951); index-preserving doc-VLM pruning (arXiv:2509.06415); TALENT table-to-structured-text
(arXiv:2510.07098).

**Positions (F3):** STRING — query-side position shifts, keys/values untouched: RULER@128K Llama-3.1-70B
66.6→81.7, Qwen2-72B 53.7→84.6 (ICLR'25, arXiv:2410.18745); lost-in-the-middle ⚠ (TACL'24, arXiv:
2307.03172); Found-in-the-Middle positional-attention debiasing, +10 RAG (ACL-Findings'24, arXiv:
2406.16008); RoPE long-distance theory (arXiv:2502.11276; ⚠2605.15514); multimodal RoPE redesigns as
background (HoPE arXiv:2505.20444; Circle-RoPE arXiv:2505.16416); wiki: partial-YaRN per-modality
rescaling (chaichana2026), untrained-Qwen U-shape (chowdhury2026, in haste-integration).

**Reader training (F2, F5):** Block-Attention — the anchor: −20 restricted-attention penalty erased with
20K SFT samples; trained restriction BEATS dense on Mistral-7B (ICLR'25, arXiv:2409.15355); Sparse RAG —
rank-4 LoRA, trained selective-cache decode beats dense at 22–39% budget (ICLR'25, arXiv:2405.16178);
aLoRA — adapter active only after invocation, prior K/V provably base-identical, quality gap ~0 (NeurIPS
'25, arXiv:2504.12397; serving arXiv:2512.17910); DocR1/EviGRPO — evidence-rewarded GRPO, 4.8K samples:
MultiHiertt +14.3, TAT-Doc +10.6 on Qwen2.5-VL-7B ⚠preprint (arXiv:2508.07313); Docopilot — multipage-
native FT, MMLongBench-Doc 17.4→28.8, no single-page regression (CVPR'25, arXiv:2507.14675); M-LongDoc —
the one visual-RAFT datapoint, +4.6% relative (EMNLP'25, arXiv:2411.06176); RAFT (arXiv:2403.10131);
RetRobust — 1K mixed-relevance examples suffice (ICLR'24, arXiv:2310.01558); InstructRAG (ICLR'25, arXiv:
2406.13629); GRPO-under-KV-compression, modest gains, ranking↛accuracy ⚠ (arXiv:2601.18527); SV-RAG dual
LoRAs (ICLR'25, arXiv:2411.01106); Table-LLaVA/MMTab structure curriculum (ACL'24, arXiv:2406.08100);
DocOwl-1.5/2 structure learning + page compression (arXiv:2403.12895, 2409.03420); DocVAL teacher-
distilled grounding traces, +6.8 ANLS on 12B ⚠ (arXiv:2511.22521); Doc-CoB ⚠ (arXiv:2505.18603);
BBox-DocVQA ⚠ (arXiv:2511.15090); LoRA-learns-less (α=2r, all-module, forgets less; TMLR'24, arXiv:
2405.09673); EMT — 1 epoch of narrow VLM LoRA already degrades off-domain (arXiv:2309.10313); Model
Tailor post-hoc rescue (ICML'24, arXiv:2402.12048); LLoCO (arXiv:2404.07979); ICAE/gist-failure lessons
(wiki: ge2024-icae, deng2024-gistfailures); Docmatix data reservoir (HF blog 2024); Qwen3-VL TR — DocVQA
96.1, single-page saturated (arXiv:2511.21631).

**Iterative / algorithmic reading (F7):** Iter-RetGen — iteration saturates at pass 2; 65% of residual
failures = misled by wrong first reasoning (EMNLP-Findings'23, arXiv:2305.15294); IRCoT (ACL'23, arXiv:
2212.10509); FLARE — and its net-NEGATIVE mis-gating on MuSiQue (EMNLP'23, arXiv:2305.06983; benchmark
arXiv:2501.12835 ACL'25 — 35 gating methods, self-knowledge AUROC ceiling ~0.71); Self-RAG (ICLR'24,
arXiv:2310.11511); Stop-RAG learned stopping ⚠ (arXiv:2510.14337); DRAGIN attention-entropy triggering
(ACL'24, arXiv:2403.10081); intrinsic self-correction is net-harmful without new evidence (ICLR'24,
arXiv:2310.01798); CoVe factored verification: −77% hallucinated facts at −36% true-fact cost
(ACL-Findings'24, arXiv:2309.11495); semantic entropy (Nature 630:625, 2024); verbalized confidence
uninformative at ≤9B (arXiv:2412.14737; VLM-worse: arXiv:2505.20236); Attrieval — draft-attention
retrieval, MuSiQue 63 vs 53 on 8B ⚠ (arXiv:2503.09819); SpecKV draft-conditioned KV importance (ICLR'26,
arXiv:2506.08373); AttentionPredictor — within-generation query shifting, mechanistic support for
reversibility (NeurIPS'25, arXiv:2502.04077); Recycled Attention ⚠ (arXiv:2411.05787); InfiniRetri ⚠
(arXiv:2502.12962); MM-Doc-R1 — +10.0 multi-evidence vs +5.7 single from multi-turn RL; gold-evidence
ceiling 46.8 at 7B; trains ON longdocurl (contaminated for comparison) ⚠ (arXiv:2604.13579); SimpleDoc
(EMNLP'25, arXiv:2506.14035); MDocAgent (arXiv:2503.13964); ViDoRAG (EMNLP'25, arXiv:2502.18017); Doc-V*
⚠ (arXiv:2604.13731); ReadAgent (ICML'24, arXiv:2402.09727); HiEvi-RAG — longdocurl 65.7; ablations:
verification −4.5, decomposition −2.7, iteration −1.9 ⚠ (arXiv:2607.04625); BRIDGE multi-hop doc
benchmark ⚠ (arXiv:2603.07931); MoLoRAG — related-work ONLY, benchmark-contaminated (EMNLP'25, arXiv:
2509.07666).

**Landscape / benchmark anatomy (§1–§2, F4):** LongDocURL (ACL'25, arXiv:2412.18424) — taxonomy, 0.5%
unanswerable, 32.5% list, 37.1% cross-element; GPT-4o 64.5 (Table 60.3 < Text 70.7); **cross-modality
ablation: Qwen2-VL-7B 30.7→45.3 (+14.6) with structure-preserving text; naive PyMuPDF −28 vs pixels**;
MMLongBench-Doc (NeurIPS'24, arXiv:2407.01523) — 20.6% unanswerable, OCR+LLM beats 12/14 LVLMs;
MMLongBench (NeurIPS'25, arXiv:2505.10610); ColPali (ICLR'25, arXiv:2407.01449 — TabFQuAD 83.9 but
DocVQA 54.4; single-page training bias); ViDoRe-V2 collapse on report corpora to ~0.55 nDCG@5 ⚠exact
decimals (arXiv:2505.17166); VisR-Bench table-query weakness (arXiv:2508.07493); M3DocRAG (arXiv:
2411.04952); securities-report table QA — image 0.876 → +text 0.939 → HTML 0.966 at 7B (arXiv:
2505.17625); DocVLM compressed OCR-in-context, Qwen2-VL DocVQA 84.4→91.2 (CVPR'25, arXiv:2412.08746);
OHRBench — "OCR hinders RAG" naively; semantic noise degrades end-QA (ICCV'25, arXiv:2412.02592);
PDF-WuKong in-model sparse text+figure sampler (IJCV'26, arXiv:2410.05970); Beyond Bag-of-Patches layout
supervision +2.4 nDCG@5 ⚠ (arXiv:2605.08421); MMProLong +7.1 from 128K continued pretraining ⚠ (arXiv:
2605.13831); no frontier-lab longdocurl numbers for 2026 models found (flagged by the landscape agent);
no public leaderboard exists.

**Test-time training / adaptation (F8, and F7's BoN):** qTTT — per-doc W_Q-only NTP-TTT, KV cache frozen
by construction; +6.1pp over FLOP-matched thinking (Qwen3-4B; MuSiQue 7.5→30.5, QMSum flat); ~28 s/doc at
4B/8K (arXiv:2512.13898); EASE-TTT +≤1.9pp over qTTT at ≤1.7B (arXiv:2606.06906); Self-Guided TTT —
self-marked spans + W_Q LoRA, Qwen3-4B LongBench-v2 40.4→47.7 ⚠cache-frozen ambiguity (arXiv:2607.09415);
TTT-NN (ICLR'24, arXiv:2305.18466; reproduction arXiv:2511.16691) — perplexity/recall-flavored;
ARC-TTT — TTT lifts *reasoning* only with isomorphic auxiliary tasks + meta-training (ICML'25, arXiv:
2411.07279); SEAL self-edits (arXiv:2506.10943); TTRL majority-vote RL — fails on systematic errors
(arXiv:2504.16084); LIFT — local extraction only, authors' own concession (arXiv:2412.13626/2502.14644);
Cartridges — self-study KV distillation, beats length-degraded ICL, composes across 10-Ks, but ~240
H100-min/cartridge and NTP-ablation negative (arXiv:2506.06266); Doc-to-LoRA hypernetwork, <1 s/doc but
text-only + lane-sized port ⚠numbers (arXiv:2602.15902); EntiGraph — raw-CPT negative anchor (ICLR'25,
arXiv:2409.07431); Ovadia FT-vs-RAG (EMNLP'24, arXiv:2312.05934); TTT-E2E — even the originating lab needs
meta-learned inits (arXiv:2512.23675); VLM-TTA audited as illusory ("Illusion of Progress?", arXiv:
2506.24000); DocTTT — OCR-level doc-visual TTT precedent only (WACV'25, arXiv:2501.12898); self-consistency
— GSM8K +17.9 at 540B but 8B-VLM band +3.4–4.4 at N=128 (ICLR'23 arXiv:2203.11171; DreamPRM-1.5 arXiv:
2509.05542); Self-Calibration ~16-sample SC (arXiv:2503.00031); Dynamic Cheatsheet cross-query memory,
frontier-scale gains ⚠points-vs-relative ambiguity (EACL'26, arXiv:2504.07952); MACT — agentic test-time
scaling ON longdocurl, RL-confounded ⚠ragged extraction (arXiv:2508.03404); Table-R1 / TaTToo — table
test-time-scaling pointers, numbers not extracted ⚠ (arXiv:2505.23621, 2510.06217); aLoRA serving — up to
58× on cached prompts (arXiv:2512.17910). Verification note: the qTTT margin reads +6.1pp in the fetched
HTML vs +6.5pp in internal program notes — same ballpark, likely a version/slice difference; both recorded.
