# LEDGER-V de-risk & pre-registration (LV0, 2026-07-07)

**Lane:** LEDGER-V — the SCC/LEDGER verified-executable-ledger METHOD ported to long VIDEO on **EC-Bench**
(arXiv:2603.29943). **No GPU, no training.** Status set by this note: **FROZEN** (`ledger_v_frozen_meta.json`,
git-committed + `chmod 444`; sha256 pin lands in LV1a's verdict tree). Fable go/no-go: **GO-WITH-CHANGES,
P≈0.15** (all three bar changes folded before freeze).

Mechanism (unchanged from path1 §3–§5, modality-pivoted): stream long video → per-segment **verified** typed
event records with gold-checkable temporal spans → **read-once coverage guarantee** (exhaustive scan) →
**deterministic Python** enumeration/counting over a deduplicated ledger. Working scale (7–8B VLM + Python; no
frontier reasoner). The DEC1 hard rule binds: must **beat the composed panel** (BM25/dense/reranker/IRCoT/
full-context) on a real public benchmark.

---

## 1. Data audit — the VoiceGiraffe discipline (all source-verified 2026-07-07)

A real paper is not a released dataset. I pulled the **actual data**, not the paper's promise.

| Check | Result | Method |
|---|---|---|
| Annotations released | **YES** — HF `vai-org/EC-Bench`, non-gated, 919 kB, **all 1699 rows pulled** | HF datasets-server `/rows`, IPv4-forced |
| Videos self-download | **YES** from YouTube `video_url`; **link-rot = 2.7%** (146/150 live, 2×404 removed, 2×401/403 embed-restricted) | oEmbed probe of all 150 unique video ids |
| Gold spans | **100% coverage** — 0/1699 rows without `clips`; `[H:MM:SS,H:MM:SS]` second-level intervals | field scan |
| Enum/count subset | **the whole benchmark**: Enumeration 858 + Counting 841 = **1699** over **150 videos**, 6 balanced reasoning cats (A–F, 276–293 each) | `task_type`/`question_type` counts |
| Duration | 150 videos >30min, **median 47min, avg ~57min, ~145h** | paper HTML + row scan |
| Never-happens / zero | **only 9/1699 (0.5%)** counting items = "0"; enumeration "None" ≈ absent | answer scan |
| LVBench exposure | videos built on **LVBench** + domain expansion → raw-video pretraining exposure plausible; **QA newly annotated** (no answer leakage) | paper HTML |
| License | data **CC-BY-NC-SA-4.0**, code MIT, academic-only | GitHub README + HF |
| Landscape | best MLLM 29.98/23.74; **best working-scale MLLM Qwen3-VL-8B 19.49/11.41**; human 78.57/82.97 → **~50–65pt gap** | paper HTML |
| Modality | audio-only 21/12, video-only 25/15, joint 27/21 → **video-primary, audio complementary** | paper HTML |

**Verdict: data audit PASSES.** Downloadable today, gold spans on every item, low link-rot, a source-verified
~50–65pt oracle gap. This retires the largest chunk of the DRAFT's uncertainty (data risk), which is why LV0
freezes rather than blocks — unlike the native-audio LEDGER/QRHEAD-A lanes (VoiceGiraffe still 404).

### 1a. The single most important discovery: the oracle is NOT bracket-counting

`count != #gold-clips` in **~48%** of counting items (440/841 match). A gold `clip` is an evidence **window**,
and a single window frequently contains **multiple** counted instances (answer 2, 1 clip = "Boy, Girl"; answer
4, 1 clip = three tools in one span). Consequences, all folded into the freeze:

1. **The oracle upper bound is `gold-span-restricted VLM + Python`, not pure-CPU Python-over-brackets.**
   Within-span instance recognition uses the *same* 7–8B VLM. So `LV_P01_oracle` is a GPU-light measurement in
   LV-P01, not a CPU tautology.
2. **The extraction wall is TWO-legged:** (P1a) coverage/localization recall over the full video, and (P1b)
   within-span instance recognition + aggregation. Both ride the 7–8B VLM; counting **compounds** (one phantom
   or missed instance shifts the count, zero partial credit under exact match).
3. **The parser-trap answer is now iron-clad and pre-registered:** you cannot count brackets to get the answer
   — within-span event *recognition* requires the VLM. "You wrote a parser" does **not** fire.

### 1b. The never-happens family is essentially gone — scope accordingly

9/1699 zero-answers (0.5%) is not a result and not a headline. **Drop "which event never happens."** Scope the
paper to enumerating/counting **present** sparse events. The anti-gaming logic survives ("you can't count what
you never scanned"), but the crispest headline is retired. **Do NOT synthesize negative queries** — that
forfeits the DEC1 real-public-benchmark claim. CoMET-Bench (2606.15320) has a genuine 26.6% negative subset +
Rejection-F1 but is **UNRELEASED** → watch-list; adopt the moment it releases.

---

## 2. The frozen composed video panel (A1–A8)

DEC1 gate arms = **A7** (ASR+caption → BM25/dense/cross-encoder-rerank/IRCoT/8B reader) + **A4** (full-context
VLM). **A5** (thinking-VLM + list-then-count decomposition, Qwen3-VL-8B, FLOP-noted, **no under-prompting**) =
the eater-check. Honest video/method neighbors: **A1** uniform-VLM (Qwen2.5-VL-7B), **A2** keyframe/AKS, **A3**
Video-RAG (2411.13093), **A6** map-reduce, **A8** HPP-style programmatic frame-probe (multi-query search →
gap-threshold merge → VLM cluster-verify). More arms ⇒ harder bar ⇒ more honest. Per Fable, **A8 is the
realized run's real opponent, not the reranker.**

---

## 3. Novelty firewall (source-verified 2026-07-07)

**What is new:** *per-segment VERIFIED typed event records + a read-once EXHAUSTIVE COVERAGE guarantee (the
anti-omission mechanism no query-driven probe or caption-RAG has) + deterministic Python enumeration/counting
at working scale (7–8B VLM + Python, no coding-agent planner, no frontier reasoner), faced against the composed
video panel on EC-Bench's gold-span enum/count.*

| Prior art | What it is | Why LEDGER-V differs |
|---|---|---|
| **HPP** 2606.21734 (2026-06-19) — **THE scoop** | programmatic probing of hierarchically-segmented video; counting = multi-query timestamp **search** → gap-threshold merge → VLM cluster-verify (coding-agent planner) | (i) query-driven **search**, NOT read-once **exhaustive coverage** → misses un-searched sparse events; (ii) evaluated on MCQ (LongVideoBench/EgoSchema/VideoMME/MLVU), **not** EC-Bench enum/count with gold spans; (iii) **no composed-panel** confrontation; (iv) heavier planner. Mechanism overlap (merge≈dedup, VLM-verify≈verify) is **real** → included as arm **A8**, window tightened to a delta paper. |
| Semantic Event Graphs 2601.06097 | YOLO proximity → temporal scene graphs + Gemini-2.5-Flash | no verify/coverage/executable-count; not counting-targeted; tiny eval (5 videos, frontier answerer) |
| Video-RAG 2411.13093 | ASR+OCR+object aux-text RAG → VLM | no verify, no coverage, no execution = arm A3 |
| DATE/TASS/T\* | retrieval-based frame sampling/search | not record-extraction + coverage + aggregation |
| EC-Bench / CoMET-Bench | benchmarks | no method (CoMET unreleased) |
| SCC/LEDGER lineage | text/audio ledger | this is its **first video** instantiation |

**Exclusive window ≈ 2–4 months and closing** (was 3–6): HPP + CoMET-Bench show the programmatic-video-counting
space is being colonized. **Run LV-P01 within weeks.**

---

## 4. Self red-team

- **Is P1 (extraction) really the first decisive kill, or is the eater?** The eater (A5) is unlikely to fire
  given the ~50–65pt gap, *but* our A5 is stronger than the published non-decomposition MLLMs (24–30% is not
  the eater ceiling). Still, ~0.85 it survives. The binding kill is **P1b within-span precision**, per Fable:
  false-positive compounding over 60+ segments of a 47-min stream. Hence P1b runs **first**, gold-span-
  restricted — a ~1-day falsifier that also localizes *which leg* died (paper-content even on NO-GO).
- **Is the oracle biased?** Yes — EC-Bench QA derives from LVBench videos (raw-video exposure plausible; QA
  new). Contamination is video-familiarity, not answer leakage. `contamination_rule` forces a non-LVBench-
  trained headline engine + per-source reporting + a non-LVBench domain-expansion arm if separable.
- **Is any bar gameable?** The 0.60 question-level bar was *anti*-gameable but **mis-calibrated high** (would
  kill lanes that still clear DEC1); lowered to **0.45** on Fable's argument (max panel ~25–30%, win ~35%).
  The 0.9/0.9 precision/recall legs stay hard. Negative-query synthesis is forbidden (forfeits the benchmark
  claim).
- **Is "beats vanilla-full but loses to X" pre-empted?** A3 (Video-RAG) + A7 (reranker/IRCoT) + A8 (HPP) are
  all in the frozen panel, so no strong arm is left unmeasured.

---

## 5. Fable go/no-go (verdict folded)

**GO-WITH-CHANGES, P(clears §0) ≈ 0.15.** Kept eater 0.85; cut extraction leg 0.33→0.25 (counting-side
false-positive compounding); raised realized 0.60→0.65 (deterministic counting crushes long-context VLMs *if*
extraction clears). Three changes, **all folded into the frozen meta:**

1. **Split LV_P1 → P1b (within-span recognition, gold-span-restricted, RUN FIRST) + P1a (coverage recall).**
2. **Question-level exact 0.60 → 0.45** (keep 0.9/0.9 legs hard).
3. **Pre-register a sparse-event stratum (≤2 instances/video)** as the ledger-vs-HPP(A8) battleground; report
   its realized margin separately.

Plus: the realized headline becomes *"coverage-guaranteed verified ledger beats programmatic search on sparse
events, under a composed panel"*; A8 is the real opponent; never-happens narrows-but-doesn't-kill; don't
synthesize negatives.

**Folded LV0 estimate: P ≈ 0.16** (harness 0.18, Fable 0.15). Above both live lanes (PIXLEDGER 0.12, C1 0.10–
0.12). The falsifier is cheap (LV_P01 + gold-span P1b ≈ 1–2 GPU-light days) and the death is informative —
**fund the gate, not the lane.**

---

## 6. PAPER-FEASIBLE + LV1a handoff

**PAPER-FEASIBLE: YES** (conditional on LV-P01 surviving the gold-span-restricted P1b gate). Deliverables and
the LV1a loader/harness spec are in `ledger_v_frozen_meta.json` → `LV1a_handoff` (EC-Bench loader with the
4-id link-rot skiplist + sparse-event stratum flag; gold-span-restricted oracle round-trip; A5 eater mock;
verdict tree ordered P01→eater→**P1b-first**→P1a→RUN; extraction VLM Qwen2.5-VL-7B, eater Qwen3-VL-8B thinking).
