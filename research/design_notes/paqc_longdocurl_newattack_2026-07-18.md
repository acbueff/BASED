# One more genuinely-new attack on longdocurl — ranked shortlist with falsification-first gates (2026-07-18)

**Author:** Fable research-ideation agent (post-ALR-failure commission). CPU/thinking + repo-reading +
web-search only — **no GPU run, no git, sealed pin `research/paqb_fresh_pin.json` untouched/never read.**
**Builds on and supersedes-where-contradicted:** `paqc_longdocurl_extensions_2026-07-17.md` (Stream D CPU
shortlist), `paqc_longdocurl_frontier_extensions_2026-07-17.md` (F0–F8 ladder), and
`paq_longdocurl_training_architecture_extensions_2026-07-17.md` (Sol: PAQ-ALR/VERA/EASE/R2/STRUCT-3) —
updated for two decisive events those notes predate: **P0 = STOP (conversion wall confirmed empirically)**
and **PAQ-ALR = decisive NO-BEAT (off-benchmark reader-training does not transfer; adapter degrades BOTH
cells)**. All new numbers in §1.2 were computed fresh on CPU from `research/paqc_topup_results.jsonl`
(80 longdocurl DEV docs / 463 q) with a doc-cluster bootstrap matching the frozen instrument's design.

**Mandate restated:** a METHOD (no ColQwen2 wrapper, no boundary/parity paper) that beats ColQwen2 on
longdocurl with doc-cluster LB95 > 0, without breaking the confirmed mmlongdoc beat (+0.079, LB95 +0.041).
Effective point-delta bar vs rf ≈ **+0.039** (absolute ≈ 0.5515) at 80-doc DEV power; ≈ +0.040 at sealed-73.

---

## 0. TL;DR

1. **The one genuinely-unmeasured lever is READ-MODE, and it is now decision-dominant.** The oracle reads
   gold pages FRESH + CONTIGUOUS (0.6092); paqkv reads V0-selected blocks MASKED-IN-PLACE (0.5315); nobody
   has decomposed the +0.078 gap into read-mode tax vs evidence-coverage tax. **X0 (the F0 mask-tax probe,
   extended, ~3–4 GPU-hr) is the single cheapest-decisive first probe** — it funds or kills the entire
   read-mode family (gather-and-reread, soft mask, rebase) in one run.
2. **New CPU facts computed for this note (fresh, §1.2):**
   - The oracle−paqkv headroom is almost entirely a **multi-gold-page phenomenon**: n_gold=1 gap +0.072;
     n_gold=2 gap +0.073 (0.462→0.535); n_gold≥3 gap **+0.117** (0.491→0.608). Weighted, the multi-gold
     slice (46.4% of queries) alone contributes ≈ **+0.039 pooled — exactly the bar**. ColQwen2 is weakest
     there too (0.417/0.415). Any winning lever must win the multi-gold slice.
   - **union(paqkv, full) = 0.5654, delta vs rf +0.0530, doc-cluster LB95 +0.0196** — a pure-PAQ two-mask
     ensemble ceiling that CLEARS (thin). Disagreements: full-only-right 3.9% (18 q), paqkv-only-right
     1.3% (6 q). This prices the whole adaptive-visibility / self-consistency family (§3-N4): even PERFECT
     arbitration lands LB95 ≈ +0.02 — real but thin.
   - union(paqkv, oracle) = 0.6365 (LB95 vs rf +0.089): the gather-and-reread family's generous outer bound.
3. **Post-mortem verdicts on the three prior manuscripts (§2):** DEAD post-evidence: F2/PAQ-ALR (ran, failed),
   STRUCT-3 (P0: structure_specific −0.0044), R2/C-ITER (P0: 3/48), scorer-math, evidence-GRPO,
   F5-Stage-B distill. STILL-LIVE and folded into the new ranking: F0 (→X0), F1 soft mask, F3 rebase
   (rider), F4 dual-channel text, F5-Stage-A capacity DIAGNOSTIC (upgraded, §3-N3), F7 selection-diverse
   BoN (upgraded to PAQ-SCV with full-cache self-verification), F8-a/PAQ-EASE (retained per commission,
   honesty-downgraded), VERA (folded into N4/N5 as a conditional trigger).
4. **Ranked shortlist** (mechanism → gate → honest p(clears 80-doc DEV alone)):
   - **N0 X0 read-mode + nomination decomposition probe** — diagnostic, ~3–4 GPU-hr, decides N1/N2/F3.
   - **N1 PAQ-GR: gather-and-reread with masked-cache backstop** (self-selected pages re-prefilled fresh
     contiguous, appended after the retained cache) — **p ≈ 0.12–0.18**.
   - **N2 F1 soft-mask λ-family** (graded visibility) — ~2–3 GPU-hr frozen-grid screen — **p ≈ 0.12–0.18**.
   - **N3 CAP-D capacity diagnostic** (Qwen3-VL-32B + 8B-Thinking on the 181 oracle-miss queries + controls,
     ~2–3 GPU-hr) — not a method; **directly answers "is the conversion wall reader-capacity-bound"** — run
     in the first GPU session alongside X0.
   - **N4 PAQ-SCV: mask-jittered drafts + full-cache self-verification** (incl. Self-Route-style
     answerability-gated 5%→full escalation) — **p ≈ 0.08–0.12** (ceiling-capped thin, §1.2).
   - **N5 PAQ-LIST: per-page enumerate-then-merge for list/cross-element queries** — **p ≈ 0.08–0.12**.
   - **N6 F4 dual-channel structured-text prefill** — strongest external evidence of anything here
     (+14.6 on longdocurl itself at 7B), training-free, wrapper-adjacency needs human ratification —
     **p ≈ 0.15–0.25 vs rf as-published, 0.10–0.20 vs the honest rf+text-matched baseline.**
   - **N7 PAQ-EASE / F8-a per-instance TTT** — structurally immune to ALR's transfer failure but lacking a
     test-time training signal that isn't circular — **p ≤ 0.08**, strictly last, double-gated.
5. **Brutal bottom line (§6): p(a genuinely-new method clears the 80-doc DEV bar) ≈ 0.25–0.30; p(it also
   survives the sealed one-touch) ≈ 0.15–0.20.** The modal outcome remains the mmlongdoc-scoped one-cell
   paper. If X0 finds read-mode tax < +0.01 AND CAP-D says the wall is capacity/metric-bound AND F4-G1's
   ceiling gate returns < +0.02, the honest number drops to **≤ 0.05–0.08** and this note's explicit
   recommendation is: STOP — the scoped paper is the rational endpoint, and we will have bought that answer
   for ~8–10 GPU-hr of diagnostics rather than another training-lane failure.

---

## 1. Ground truth

### 1.1 Verified anchors (unchanged)

longdocurl 80-doc DEV (463 q): **rf(ColQwen2-fresh) 0.5124 · paqkv@5% 0.5315 · full-context 0.5456 ·
gold-page fresh oracle 0.6092**; oracle−full = +0.064 (LB95 +0.032, proven super-full headroom);
bar ≈ +0.039 vs rf. P0: misses are NOT page-recall-bound (page-recall 0.906) but within-gold-page block
coverage median 0.20, on-gold precision 0.20 → **conversion/coverage wall, empirically confirmed**;
39.1% of queries fail even at the fresh native-res gold-page oracle; only 10.4% selection-capturable.
mmlongdoc (crown asset, must not regress): paqkv 0.4042 vs rf 0.3254.

The four DEAD attacks (never re-proposed here): (1) pure selection-under-the-mask (P0 STOP: C-STRUCT
structure_specific −0.0044, C-ITER 3/48, matched-budget-25 best at +0.0153 and "not a method");
(2) ColQwen2-hybrid router (wrapper, mandate-fail; Sol concurs); (3) read-resolution (structurally dead:
79/80 docs native-res ≥ prefill cap, JPG corpus); (4) reader-training-under-the-mask (PAQ-ALR: Stage-A GO
was ANSWER-FORMAT learning; longdocurl transfer 0.4504 vs rf 0.5124 = −0.062/LB95 −0.105; −0.081 vs bare
paqkv; mmlongdoc adapter-vs-anchored-off −0.066 LB95 −0.106 → degrades BOTH cells).

### 1.2 NEW CPU evidence (computed 2026-07-18 from `paqc_topup_results.jsonl`, 463 q / 80 docs, doc-cluster bootstrap)

| quantity | value | reading |
|---|---|---|
| union(paqkv@5, full) | 0.5654; vs rf **+0.0530, LB95 +0.0196**; vs paqkv LB95 +0.0213 | a pure-PAQ 2-mask oracle-chooser CLEARS, but thin — caps family N4 |
| paqkv/full joint errors | full-only-right 18 q (3.9%), paqkv-only-right 6 q (1.3%), both-wrong 45.6% | an escalation gate must capture ~most of 18 q while flipping few of 6 |
| union(paqkv@5, oracle) | 0.6365; vs rf LB95 **+0.0892** | outer bound for gather-and-reread (perfect nomination) |
| acc by n_gold: 1 / 2 / ≥3 (n=248/162/53) | paqkv .586/.462/.491 · full .609/.459/.514 · oracle .658/.535/**.608** · rf .595/.417/.415 | oracle−paqkv headroom ≈ **all in multi-gold** (+0.039 pooled from the 46.4% multi-gold slice); rf collapses there (single-page-relevance bias) |
| union(paqkv@5, page-complete@5) | 0.5375; vs rf LB95 −0.0142 | whole-page masking at 5% budget stays selection-recall-capped — page-COMPLETE reads need K beyond the 5% page count |

Two prior measurements that discipline the gather-and-reread framing (§3-N1): **fresh-contiguous reading of
self-selected pages at the 5% page budget is ALREADY MEASURED — it is PAQ-T's read-eval: 0.518 on longdocurl
(+0.006 vs rf, LB95 −0.018, parity)** with the best available page ranker (expert-head recall@b ≈ 0.68). And
the diffuse V0 block selection touches gold pages at 0.906 (P0, on misses). The gap between those two recalls
(0.68 concentrated vs 0.91 diffuse) is the specific opening N1 exploits — not "re-read pages" per se, which
at 5% is parity, done, measured.

### 1.3 What any winner must arithmetically do

Beat full-context by ≥ +0.006 significantly (bar 0.5515 vs full 0.5456) — i.e. genuinely DENOISE or CONVERT
better, concentrated in the multi-gold slice; and hold mmlongdoc no-regression (LB95 ≥ −0.02 vs paqkv). Every
candidate below is scored against exactly this.

---

## 2. Post-mortem: what survives from the three prior manuscripts

| candidate (source) | status after P0 + ALR | disposition |
|---|---|---|
| F2 / PAQ-ALR (Fable-F2 ≡ Sol-#1) | **DEAD — ran, decisive NO-BEAT.** Off-benchmark mask-matched training = format learning, no transfer; degrades both cells | none; its corpus/harness assets remain reusable |
| PAQ-STRUCT-3 (Sol-#2) | **DEAD.** Its own gate ("≥25% high-recall-miss rescue") failed in P0: 8/48 rescued and structure_specific = −0.0044 (gain was budget) | none |
| PAQ-R2 / C-ITER (Sol-#4, F7-core) | **DEAD as a standalone.** P0: 3/48 rescued (gate needed ≥1/3); intrinsic re-selection under the same mask doesn't rescue conversion | constrained-state variant only as an N4/N5 sub-component |
| scorer-math / adaptive budget (Sol-#7) | **DEAD** (selection-side; P0 adjudicated conversion-bound; V0∨V1 knife-edge undeployable per Sol's own review) | none |
| evidence-GRPO (Sol-#6, F2-RL) | **DE-FUNDED.** Post-SFT follow-up whose SFT died; off-benchmark RL inherits the same transfer wall; in-domain banned | none |
| F5 Stage-B distill-under-mask | **DE-FUNDED** (reader-training family; inherits ALR's transfer failure) | Stage-A diagnostic UPGRADED → N3 |
| F0 mask-tax probe | **LIVE, now decision-dominant** | → N0 (X0), extended |
| F1 soft-mask λ | **LIVE** (untested; read-mode family) | → N2 |
| F3 decode-position rebase | **LIVE rider** (~free arm inside X0) | inside N0 |
| F4 dual-channel structured text | **LIVE** (untested; strongest external evidence; conversion lever that needs NO training) | → N6 |
| F7 selection-diversified BoN | **LIVE** (untested) | upgraded → N4 (adds full-cache self-verification) |
| F8-a visual qTTT / PAQ-EASE (Sol-#5) | **LIVE but honesty-downgraded** (see N7: the frontier doc's own gate logic tied it to F2-G1-class evidence, which now reads negative) | → N7, last |
| PAQ-VERA (Sol-#3) | **CONDITIONAL** — its trigger (generation-time evidence need) survives; its action (re-rank + re-read within query) is the C-ITER family that failed. Keep only the trigger, wired to N4/N5 | folded |
| F6 per-head visibility | conditional on N2 signal (unchanged) | parked |

**The generalized ALR lesson (binding on everything below):** conversion on longdocurl is not fixable by
weights learned OFF this distribution; a credible lever must either (a) change what the reader SEES at
inference (read-mode, coverage, channel — N1/N2/N6), (b) restructure the reading PROCEDURE without new
weights (N4/N5), or (c) adapt using signal from the TEST DOC ITSELF (N7 — and there the missing ingredient
is a non-circular training signal, which is why it ranks last).

---

## 3. The ranked shortlist

### N0 — X0: read-mode + nomination decomposition probe (run FIRST; ~3–4 GPU-hr)

**(i) Mechanism.** Extends the frontier doc's F0 with the two measurements the GR family needs. Arms over
P0's frozen 27 miss + 15 control docs (~250 decodes/arm, prefills shared; standalone probe — P0 v2 stays
sealed):
1. **mask-gold**: restricted decode, `allowed` = all blocks of gold pages ∪ scaffold (oracle evidence through
   PAQ's read path, original positions). → read-mode tax = cached-oracle − mask-gold; coverage/selection tax
   = mask-gold − cached-paqkv.
2. **mask-gold + rebase** (F3 rider, ~1 line): suffix positions re-based adjacent to the last gold block —
   splits the tax's positional share from its mask-semantics share.
3. **GR-gold-append** (new, the GR mechanism control): gold pages re-rendered and APPENDED fresh-contiguous
   after ctx_end with the cache masked to scaffold-only — measures whether append-re-prefill reproduces the
   fresh oracle (it should ≈ oracle; if it doesn't, the append plumbing is broken → kill N1 before any build).
4. **GR-V0@K=8** (one frozen deployable point): top-8 pages by V0 block-score mass, appended fresh, masked
   cache retained at 2.5% as backstop (the N1 method, one configuration, no K shopping).
5. **Nomination curve (free, CPU, from the same preview pass):** gold-page recall@K∈{2,4,6,8,12} of pages
   ranked by V0 block-score mass — the arithmetic gate for N1 (needs ≥~0.85 @K≤8; the concentrated-vs-diffuse
   opening of §1.2 is real only if this curve rises well above the 0.68 page-ranking recall).

**(ii) Pre-frozen decision table.**
- read-mode tax ≥ +0.03 (stratified Δ̂) → N1 and N2 funded; rebase share decides whether F3 rides along.
- tax < +0.01 AND nomination-recall@8 < 0.80 → the read-mode family is DEAD (N1/N2/F3 all), the wall is
  coverage×conversion only → weight shifts to N6/N5 and the STOP branch of §6 becomes live.
- GR-V0@8 ≥ full+0.02 on the stratified estimate → N1 goes straight to a 30-doc screen.

**(iii) Cost/novelty/collisions.** ~3–4 GPU-hr; diagnostic (gold labels never in a deployable path — same
standing as the oracle arm); no selection tweak, no wrapper, no training. This one run prices N1, N2, F3
and re-prices N4 before any method build. It also finally tests the E2 design's load-bearing "no
fragmentation by construction" assumption.

### N1 — PAQ-GR: gather-and-reread with masked-cache backstop (the read-mode METHOD)

**(i) Mechanism.** Per query: (a) V0 block scores from the retained cache as today; (b) rank pages by
selected-block score mass; (c) re-prefill the top-K (frozen K≈8) pages fresh, contiguous, native-res,
APPENDED after ctx_end (append-only — no gathering of old KV, M-RoPE legal by construction, cache
untouched/reusable for the next query by cropping back to ctx_end); (d) decode attending to [scaffold +
2.5% masked cache backstop + the fresh appended pages]. The reader reads its own nominated evidence the way
the oracle reads gold: fresh, contiguous, complete pages — with the masked cache as a safety net where
nomination misses.

**(ii) Genuinely new vs the dead four + prior notes.** Not selection-under-the-mask (the mask and scorer are
unchanged; what changes is the READ MODE of the nominated evidence); not resolution (same native res); not
training; not a wrapper (nomination is the reader's own attention — no second model). Vs PAQ-T page-routing
(parity, measured): PAQ-T read top-b(5%)-pages fresh with a 0.68-recall concentrated ranker and NO backstop;
N1 reads K=8 pages nominated by the 0.91-recall diffuse block signal WITH the masked backstop, targeting the
multi-gold slice where 100% within-page coverage + contiguity is exactly what paqkv lacks (block coverage
0.20). Vs the killed read-resolution: no upscaling anywhere. The 2026 re-prefill systems literature
(ContiguousKV arXiv:2601.13631; position-independent cache reuse; CacheWeaver arXiv:2606.19667) optimizes
re-prefill LATENCY — none uses reader-attention self-nomination for an ACCURACY claim on visual docs; the
accuracy-side slot appears open.

**(iii) Why longdocurl specifically.** The oracle's +0.064-above-full is a fresh-contiguous-read phenomenon
concentrated in the multi-gold slice (§1.2) — the one slice where rf structurally collapses (0.417/0.415).
N1 is the only candidate that delivers oracle-STYLE reading of self-selected evidence. Worst case degrades
gracefully toward paqkv (backstop), which is also the mmlongdoc no-regression story.

**(iv) Gate.** X0 arms 3–5 (above). Then a 30-doc screen (~3 GPU-hr) only if funded; kill unless screen
longdocurl (GR − rf) ≥ +0.035 with mmlongdoc Δ(GR − paqkv) ≥ −0.02.

**(v) Honest effect vs the bar.** Crude model: with nomination recall r@8 and captured-conversion ≈ 0.57–0.58
(oracle diluted by ~5 distractor pages), miss-case ≈ 0.40 (backstop on harder-than-average queries):
r=0.80 → ≈0.545; r=0.85 → ≈0.553; r=0.90 → ≈0.562. **It needs r ≥ ~0.85 AND near-oracle conversion — both
uncertain, both measured by X0 for ~nothing.** p(clears DEV alone) ≈ **0.12–0.18**. Efficiency honesty: adds
one ~8-page re-prefill per query (~8–10% of doc tokens); the prefill-once story becomes "one coarse prefill
+ a small per-query foveal re-read" — priced, not hidden (it is the E1-Fovea economics, page-granular).

**(vi) mmlongdoc risk.** Medium-low with the backstop (worst case ≈ paqkv minus interference); measured at
the screen, hard no-regression bar.

### N2 — F1 soft-mask λ-family (graded visibility; unchanged design, post-ALR rationale sharpened)

Unchanged mechanism from the frontier note (unselected blocks get −λ, not −inf; endpoints λ=0 ≡ full 0.5456
and λ=∞ ≡ paqkv 0.5315 both already on disk; frozen grid λ∈{1,2,3,4,6} + 2 score-shaped variants; screen
~2–3 GPU-hr). What ALR's failure changes: the WEIGHT-side fix for "the reader can't convert fragmented
visibility" is dead, which makes the INPUT-side fix (don't fragment — suppress) the cheapest surviving
attack on the same coverage pathology P0 measured (block coverage 0.20: at λ≈2–4 the un-selected 80% of a
gold page is suppressed ~7–50× but a strongly-matching header/caption/cell key can still win attention —
exclusion becomes emphasis). DySCO (arXiv:2602.22175, +6.7 LongBench-v2 @128K training-free) is the direct
text precedent; the port (visual M-RoPE cache, per-query re-selection, one prefill) is ours. **New flag this
note adds — the two-cell λ tension:** longdocurl wants small λ (full beats paqkv there), mmlongdoc wants
large λ (selection denoises). A single frozen λ may not serve both; the score-shaped variant (−λ·(1−s̃)) is
the design intended to reconcile them, and BOTH cells are in the screen. If only a per-cell λ clears, that
is a disclosed-hyperparameter framing call for the human, stated before the run, not discovered after.
Kill-gate: interior must beat BOTH its own endpoints by ≥ +0.02 on screen longdocurl AND hold mmlongdoc
≥ −0.02. p(clears DEV alone) ≈ **0.12–0.18** (I discount Fable's 15–25% slightly: the interior-beats-both
requirement is a real non-convexity bet, and the conversion wall caps everyone).

### N3 — CAP-D: the capacity diagnostic (rank-high per commission; ~2–3 GPU-hr; not a method)

**(i) What.** Inference-only, on the **181 oracle-miss queries** (paqkv=0 ∧ oracle=0 — the 39.1% wall) + 40
paired controls (oracle=1), gold pages fresh at native res: arm A **Qwen3-VL-32B-Instruct** (fits 96GB bf16
with gold-pages-only contexts); arm B **Qwen3-VL-8B-Thinking** (same evidence, test-time compute instead of
params); arm C the 8B-Instruct re-decode control (pairing/replay).

**(ii) Why this directly answers the human's core question.** The 39.1% wall is the largest single mass in
the problem. Three outcomes, all decisive:
- **Neither arm rescues ≥25%** → the wall is question/metric/annotation-bound → NO reader-side or read-mode
  lever can reach it; every candidate in this note is capped by the remaining ~21% (read-mode + capture
  pools); overall p collapses (§6) and the scoped paper is rationally the endpoint — **buy this answer for
  2 GPU-hr before spending on any method**.
- **32B rescues ≥40%, 8B-Thinking doesn't** → capacity-bound at 8B → no 8B method wins; the honest paper
  gains a strong "capacity-bound anatomy" section; mandate at 8B ≈ unreachable (say so).
- **8B-Thinking rescues ≥25–40%** → an inference-time conversion lever EXISTS at 8B scale. Honesty: swapping
  to the Thinking checkpoint changes the reader for the baseline too — the fair form is "PAQ-mask + thinking
  decode vs ColQwen2-pages + thinking decode", a new differential that must be measured, not assumed
  (thinking may lift rf equally = K5). But it would be the first evidence the wall is procedure-bound,
  funding N4/N5 upward revisions.
Rescues must concentrate in table/aggregation strata (mechanism-consistency check, frozen).

**(iii) Cost/collisions.** ~2–3 GPU-hr + a one-time 32B download; diagnostic only, never deployed → no
wrapper/capacity-swap concern; publishable anatomy either way (reviewers will ask for exactly this number).

### N4 — PAQ-SCV: mask-jittered drafts + full-cache self-verification (reversibility, new use; pure-PAQ)

**(i) Mechanism.** Per query, over the ONE retained cache: sample N≈6–8 drafts under PERTURBED selections
(jitter the top-k boundary / resample near-threshold blocks — decorrelating evidence coverage, which
temperature-BoN cannot do: with within-page coverage ~0.20, different jitters see different fifths of the
gold page); then **verify drafts under the all-true (full-visibility) mask** — one teacher-forced scoring
forward per draft (cheap vs decode) — emit the draft the full-context evidence supports most. Includes as
its degenerate 2-arm form the **answerability-gated escalation**: ask the masked reader Self-Route-style
"answerable from what you see?"; if no, decode once with the full mask (same cache, zero re-prefill).
Optional trigger upgrade from VERA: fire jittering only on entropy-spike queries.

**(ii) Genuinely new vs dead/known.** Not selection improvement (selections are sampled, not improved); not
a wrapper (one model, one cache — the "verifier" is the same reader under a different mask); not C-ITER
(no re-selection from a draft; the draft SET spans coverage). Prior art to cite, honestly: Speculative RAG
(arXiv:2407.08223) drafts per retrieved-subset + verifier — but uses TWO models, fresh contexts, text-RAG;
Self-Route (arXiv:2407.16833) routes RAG-vs-long-context by self-assessed answerability — text, two
pipelines. The PAQ twist — subsets as REVERSIBLE MASKS over one retained visual cache, self-verification
under the full mask, zero extra prefill — appears unclaimed, and it is the paper-native use of
reversibility (many selections per query, not just many queries per prefill).

**(iii) Honest ceiling (the reason this ranks mid-pack despite elegance).** §1.2: the PERFECT paqkv∨full
arbiter = LB95 +0.0196 — clears, thin. Jittered-N widens the union beyond 0.5654 by an unmeasured amount
(new answer distributions), and full-cache verification is bounded by the same model whose free decode gets
0.5456. Realistic capture of a leaky self-verifier (8B self-assessment AUROC ~0.6–0.75) on an 18-vs-6-query
disagreement census: realized ≈ +0.01–0.025 over paqkv → +0.03–0.044 vs rf, LB95 likely straddling.
p(clears DEV alone) ≈ **0.08–0.12**. Cost: gate = 30-doc screen, N=6, ~2–3 GPU-hr (decodes are the cheap
currency of prefill-once — the one family whose cost story is genuinely free). mmlongdoc risk: low
(verification can only pick among drafts incl. the current one; freeze "emit current-method draft on tie").

### N5 — PAQ-LIST: per-page enumerate-then-merge for list/cross-element queries

**(i) Mechanism.** Detect list/aggregation queries from the question text (frozen regex/type rule — no gold
signal); for each of the top-P pages by V0 mass (P≈6, frozen): one per-page micro-decode over the cache
("extract the items/cells on this page relevant to Q") with the mask = that page's blocks ∪ scaffold; merge
+ dedupe programmatically; one final compose decode. All passes ride the SAME retained cache — K micro-reads
per query is exactly what reversibility makes ~free.

**(ii) Why longdocurl specifically.** longdocurl is 32.5% list answers + 37.1% cross-element (its own
taxonomy), scored FRACTIONALLY — partial lists earn partial credit, so coverage-completion lifts scores
continuously, not just on flips; and §1.2 localizes the entire bar-sized headroom in the multi-gold slice
where single-shot decode must aggregate across fragments (block coverage 0.20). Single-shot fails there even
at the oracle (n_gold≥2 oracle .535/.608 ≪ 1-gold .658) — enumeration attacks the one conversion failure
mode that is PROCEDURAL rather than capacity: exhaustive aggregation.

**(iii) Genuinely new vs dead/known.** Not selection (V0 unchanged; pages read COMPLETELY via mask);
not C-ITER (fixed per-page programmatic sweep, no draft-conditioned re-selection); not a wrapper (no
second model; the merge is code). The agentic literature (HiEvi-RAG arXiv:2607.04625 — its ablation credits
decomposition −2.7 and verification −4.5 on longdocurl itself; Doc-V* arXiv:2604.13731; MAGE-RAG
arXiv:2606.15906) does decomposition with heavy multi-model re-encoding pipelines; per-page enumeration
inside a frozen masked cache appears unclaimed.

**(iv) Gate (dead-pool rescue, falsification-first, ~1–2 GPU-hr).** On the oracle-MISS list/cross-element
queries (subset of the 181) run enumeration AT GOLD PAGES (diagnostic): if it rescues < 25% of them, the
procedure doesn't fix aggregation even with perfect evidence → DEAD before any method build. (This is the
only candidate whose gate directly samples the 39.1% pool.) Then a 30-doc method screen if funded.

**(v) Honest effect.** Fires on ~30–35% of queries; realistic lift on fired set +0.05–0.10 (fractional-credit
completion) → overall +0.015–0.035; needs the fractional tail to cooperate. p(clears DEV alone) ≈
**0.08–0.12**; composes with N1 (enumerate over GR's fresh pages) and N4. mmlongdoc risk: low (type-gated;
mmlongdoc is only 17.6% list).

### N6 — F4 dual-channel structured-text prefill (surviving conversion lever; human framing call required)

Unchanged design from the frontier note (interleave [page-label, page-image, ≤512-token structure-preserving
parser text] per page; V0 scores both channels; one budget; MinerU/Docling-class parser frozen, CPU
pre-pass). Post-ALR re-rationale: this is now the ONLY surviving lever that attacks the 39.1% conversion
wall head-on WITHOUT training — it replaces pixel-transcription of table cells (the measured failure) with
reading text tokens, the regime the LM is actually good at. External evidence remains the strongest in this
entire program: LongDocURL's own ablation (arXiv:2412.18424) Qwen2-VL-7B 30.7→45.3 (+14.6) with
structure-preserving text (naive extraction −28 — parser quality IS the effect); DocVLM (arXiv:2412.08746);
the securities-table +text/+HTML ladder (arXiv:2505.17625). Discounts: Qwen3-VL-8B's OCR is far stronger
than the ablation's reader (DocVQA 96.1 — saturated single-page), so the honest projection is the low end;
and the mandate-grade comparison is vs **rf+text-matched** (Sol's evidence-matching), a stiffer bar.
**Gates unchanged and cheap:** G1 ceiling gate ~2 GPU-hr, framing-neutral, no build — oracle±structured-text
on the P0 miss docs; DEAD if < +0.02 (the wall is then not pixel-transcription, which would also be decisive
anatomy). G2 method screen ~1 GPU-day only if G1 fires. p(clears vs rf-as-published) ≈ **0.15–0.25**;
vs rf+text ≈ 0.10–0.20. **Human must ratify the parser-as-preprocessing framing BEFORE G2** (it is a
deterministic pre-pass like the render pipeline — but a reviewer could read it as a pipeline component;
the fairness arms keep it honest either way). mmlongdoc risk: low-medium (KV growth on 199K-token docs needs
the frozen per-page cap; no-regression bar applies).

### N7 — PAQ-EASE / F8-a: per-instance, query-only test-time adaptation (last; double-gated)

**(i) The commission's point, stated fairly:** ALR died of TRANSFER — off-benchmark weights didn't move
longdocurl. Per-instance TTT trains on THE test document at test time, so there is no domain gap by
construction; W_Q-only/suffix-only updates keep the cache frozen (identity checks already built and passed
in the ALR lane — that infrastructure is reusable); qTTT-class results (arXiv:2512.13898: MuSiQue 7.5→30.5;
EASE-TTT arXiv:2606.06906; Self-Guided TTT arXiv:2607.09415) show per-doc Q-only adaptation lifting
multi-hop/comprehension, not just recall, at 4B-scale text.

**(ii) The honest problem: what is the training signal?** Distinguish three per-instance objectives:
- raw NTP on doc content — **negative on the record ×3** (Cartridges' own ablation, EntiGraph raw-CPT,
  Ovadia) and visual KV positions lack LM targets;
- attention-KL toward V0's block targets (EASE's recipe) — **circular here**: P0 says the reader already
  FINDS the evidence (page-recall 0.906); pulling attention harder toward V0's picks reinforces the
  selection that already isn't the problem;
- cross-mask answer-consistency (Sol's L_cons per-instance) — the only non-circular option (adapt until
  jittered masks with equivalent evidence agree), but it risks converging agreement onto a WRONG answer —
  it optimizes precision of consensus, not correctness, exactly TTRL's systematic-error failure mode.
So the mechanism most likely to help (consistency) is a strict subset of what N4 gets WITHOUT any weight
updates (N4 selects among diverse drafts instead of collapsing them). That is why N7 ranks last despite its
structural immunity to the ALR failure.

**(iii) Gate (only if N4's screen shows jitter-disagreement is informative AND X0 finds a nonzero read-mode
tax):** 15-doc pilot, 5 steps rank-8 W_Q-LoRA, cross-mask-consistency objective, ~3 GPU-hr, with BOTH frozen
controls: random-block-target (must NOT reproduce the gain) and per-query reset (gains must survive).
Kill below +0.015 net. p(clears DEV alone) ≤ **0.08**. mmlongdoc: per-doc adapters discarded per query; the
no-regression bar still applies to the fired subset.

Riders and non-lanes: **F3 rebase** rides X0 (~free; p alone ≤ 0.10; composes); **F6 per-head visibility**
strictly conditional on N2 interior signal; **cross-query cheatsheet** (Dynamic Cheatsheet-style; CQC-RAG
arXiv:2606.13438 is the text cousin) ≤ +0.01–0.02 at 5.8 q/doc — compose-only; prompt-only CoT/format
steering — rejected (transfers to rf equally; Sol's dead-end table already bans it).

---

## 4. Dead-end collision map (what this note does NOT propose)

| dead/banned | nearest here | why no collision |
|---|---|---|
| pure selection (P0 STOP) | N1's page nomination | nomination feeds a READ-MODE change; scorer/mask/budget of the core method untouched; N1's gate is nomination-RECALL arithmetic, not a new scorer |
| ColQwen2 wrapper | N4 "verifier" | same reader, same cache, different mask — no second model anywhere in this note |
| read-resolution | N1 fresh re-read | native res only; re-prefill adds contiguity+completeness, not pixels |
| reader-training (ALR) | N7 | per-INSTANCE, no off-benchmark corpus, no transfer step; and ranked last with the signal-circularity objection stated |
| STRUCT-3 / C-ITER / scorer-math / GRPO / Stage-B distill | — | declared dead in §2; not re-proposed |
| boundary/parity framing | §6 | the STOP branch recommends the scoped mmlongdoc paper, not a longdocurl boundary paper |
| more-docs power chase | — | effect-size, not power, is binding (+0.02 stable at 30→80 docs); no candidate proposes more data |

## 5. Sequencing and budget (cheapest-decisive-first)

| step | what | cost | decides |
|---|---|---|---|
| 1 | **X0** (mask-gold, +rebase, GR-gold-append, GR-V0@8, nomination curve) | ~3–4 GPU-hr | funds/kills N1, N2, F3; re-prices N4 |
| 2 | **CAP-D** (32B + 8B-Thinking on the 181 + controls) | ~2–3 GPU-hr | capacity vs procedure vs metric-bound → global p |
| 3 | **F4-G1** ceiling (oracle±structured-text, miss docs; parser pre-pass CPU) | ~2 GPU-hr | funds/kills N6 |
| 4 | **N5 dead-pool gate** (enumeration at gold pages, oracle-miss list queries) | ~1–2 GPU-hr | funds/kills N5 |
| 5 | conditional screens: N1 / N2 / N4 / N6-G2 / N7 | 2–3 GPU-hr each (N6-G2 ~1 GPU-day) | the mandate candidates |
| 6 | ONE frozen stack config → 80-doc DEV bar → Sol/codex review → human → sealed one-touch | ~5 GPU-hr + review | the mandate |

Rows 1–4 ≈ **8–11 GPU-hr and are decision-COMPLETE**: every family in this note is funded or killed by
them. Discipline unchanged: bars frozen before GPU; mmlongdoc no-regression (LB95 ≥ −0.02) on every
candidate; no post-hoc member shopping in the stack; sealed pin touched once, last, only after Sol sign-off
+ human authorization; adversarial imputation per the frozen sealed protocol.

## 6. The brutally honest bottom line

- **p(read-mode tax ≥ +0.03)** ≈ 0.25–0.35 (evidence cuts both ways: paqkv already BEATS fresh-page-parity
  PAQ-T, and all-true-mask ≡ full — the mask machinery per se is benign; but Block-Attention's −20-pt
  zero-shot restriction penalty and STRING's position gains say fragmented/distant reading can tax hard).
- **p(some candidate clears the 80-doc DEV bar, LB95>0):** ≈ **0.25–0.30** (N1 0.12–0.18, N2 0.12–0.18,
  N6 0.10–0.25, N4/N5 0.08–0.12 each, N7 ≤0.08 — heavily overlapping failure causes: the same conversion
  wall caps them all, so these do NOT add linearly).
- **p(mandate: DEV clear AND sealed-73 confirms AND mmlongdoc holds):** ≈ **0.15–0.20** (winner's curse +
  smaller sealed cell + one-touch discipline).
- **The STOP condition, stated in advance:** if X0 returns read-mode tax < +0.01 with nomination-recall@8
  < 0.80, AND CAP-D returns "no arm rescues ≥25%" (question/metric-bound), AND F4-G1 < +0.02 — then every
  mechanism class in this note is measured-out, p ≤ 0.05–0.08, and the rational program decision is to stop
  attacking longdocurl and ship the scoped mmlongdoc paper (which is already powered, audited, and
  mechanistically clean). That outcome is roughly as likely as not (~40–50%), and it would be bought for
  ~8–11 GPU-hr of diagnostics instead of another multi-day lane.
- **The modal outcome of this whole exercise is the one-cell scoped paper.** The genuinely-new levers above
  are real and cheap to adjudicate — but none is a favorite, and this note deliberately declines to
  manufacture one.

## 7. Sources (this note's new citations; frontier-doc appendix still applies)

Speculative RAG (arXiv:2407.08223); Self-Route / RAG-vs-LC hybrid (arXiv:2407.16833); Adaptive-k context
selection (arXiv:2506.08479); ContiguousKV re-prefill systems (arXiv:2601.13631), CacheWeaver
(arXiv:2606.19667), Adaptive KV reuse (arXiv:2605.24022) — latency-side re-prefill, no accuracy-side
self-nomination claim; qTTT (arXiv:2512.13898), EASE-TTT (arXiv:2606.06906), Self-Guided TTT
(arXiv:2607.09415), LoRA-TTT (arXiv:2502.02069); HiEvi-RAG (arXiv:2607.04625), Doc-V* (arXiv:2604.13731),
MAGE-RAG (arXiv:2606.15906), AVIR (arXiv:2601.11976), MHier/MMRAG-DocQA (arXiv:2508.00579); LongDocURL +
cross-modality ablation (arXiv:2412.18424); DocVLM (arXiv:2412.08746); DySCO (arXiv:2602.22175); STRING
(arXiv:2410.18745); Block-Attention (arXiv:2409.15355); CQC-RAG (arXiv:2606.13438); Qwen3-VL-Embedding/
Reranker (arXiv:2601.04720 — noted as baseline-drift risk only); Qwen3-VL TR (arXiv:2511.21631). Internal:
`paqc_topup_results.jsonl`, `paqc_p0_verdict.json`, `paq_t_readeval_combined_verdict` numbers, the three
prior manuscripts, `paq_alr/` ALR verdicts, CROSS_LANE_LOG entries 2026-07-16→18.
