# DS0 — long-context dataset/benchmark exhaustiveness sweep (2026-07-07)

**Agent:** DS0 (Opus 4.8). **No GPU. Does NOT edit frozen metas or the spine — proposes deltas only.**

**The question, adversarially:** *Are we CERTAIN there is no RELEASED (downloadable-today) long-context
dataset that could (a) REVIVE a parked lane — above all the hour-scale NATIVE-AUDIO sparse-event
aggregation / temporal-localization substrate VoiceGiraffe (2605.27976) would give but hasn't released — or
(b) strengthen / re-anchor an ACTIVE lane (C1 text aggregation on OOLONG; PIXLEDGER long docs on LongDocURL)?*
Default assumption: NOT certain. This note makes the search exhaustive enough to justify a certain answer.

**Discipline (the VoiceGiraffe rule):** a real paper is NOT a released dataset. Every surviving candidate below
was verified against the **actual GitHub API / HuggingFace API** (repo resolves AND contains data, not a
"coming soon" promise), not the paper's release sentence. HTTP/API status recorded.

---

## 1. The result table

Legend: **DL-now** = downloadable today (source-verified); **Task** = A(ggregation/counting) / L(ocalization
w/ gold spans) / M(ulti-hop) / P(erception/transcription); **Gold** = evidence granularity; **Contam** =
training-set / eval; **Panel?** = does the composed BM25/dense/reranker/IRCoT/full/thinking panel apply.

| Dataset | DL-now (verified) | Scale / duration | Task | Gold granularity | Contam | Panel? | Lane served | VERDICT |
|---|---|---|---|---|---|---|---|---|
| **BLAB** 2505.03054 | **YES** — HF `oreva/blab_long_audio`, CC-BY-4.0, public/non-gated (mod. 2026-05-12); code `github.com/orevaahia/brutally_long_audio_bench` (200) | 833h; **avg ~51 min/sample** (genuinely hour-scale) | L + speaker-**count** + duration + emotion; **NOT** sparse-event counting | word/NE/ad **start–end timestamps** (WhisperX word-align); speaker-count = single aggregate | eval, clean | partial (localization) | **QRHEAD-A side-probe (Q-G1x)** | **STRENGTHENS the Q-G1x existence side-probe** (hour-scale + gold spans + released → strictly better than AudioMarathon ≤5min). **Does NOT revive LEDGER** (its "counting" is speaker-count, a single per-file aggregate, not the sparse "how-many-times/never-happens" family; mostly conversational speech → loses the non-speech acoustic-event tier the QRHEAD-A "cascades-lossy-on-non-speech" premise needs). **Corrects the frozen metas**, which dismissed BLAB as "51-min speech, no counting" — it is hour-scale, HAS gold localization spans, and has *some* non-speech (duration/emotion tasks). |
| **EC-Bench** 2603.29943 | **YES** — `github.com/matsuolab/EC-Bench` (200), data+code public (arXiv perpetual license; videos untrimmed) | **152 videos >30 min** (median 47, avg ~57 min) | **A + L + ZERO-count** ("never happens") + enumeration; 6 cats incl. Speech/Audio | **gold [start,end] second-level** evidence intervals per query (1,699 queries) | **eval, clean** | **YES** (frames+captions retrieval/rerank/IRCoT) | **LEDGER *method* — VIDEO/omni** | **REVIVES the LEDGER method on RELEASED data — but VIDEO-primary, not native audio.** It is the *exact* task family LEDGER was built for (enumeration + sparse-event counting + never-happens + gold temporal spans + a ~50-pt human-model gap = oracle headroom) and the composed panel applies. **BUT** modality ablation: audio-only 21% vs video-only 25% → queries need visual evidence; audio is complementary. → It is a **method-pivot / new-lane candidate (video-LEDGER)**, NOT a native-audio revival. *This is the single reason the audio answer is CERTAIN-for-native-audio but NOT-CERTAIN-for-the-method.* |
| **LAT-Bench** / "Listening with Time" 2604.22245 | partial — repo `alanshaoTT/LAT-Audio-Repo` (200), HF collection `mcshao/lat-audio` | LAT-Bench 40h eval, **≤30 min/sample**; LAT-Chronicle **1.2k h** | L + dense-caption + temporal-grounding; **NOT** aggregation | sentence-level 102ms (speech) / event-level 809ms (non-speech) | **LAT-Chronicle is a TRAINING set (contam)**; LAT-Audio is **already a QRHEAD-A panel arm** | yes | — | **NOT a revival.** ≤30 min, captioning/localization not sparse-event aggregation; the big companion set is a training corpus; the framework is already in the panel-to-beat. |
| GlobeAudio 2606.08194 | YES — HF `iNLP-Lab/GlobeAudio` (200) | short clips | P (MCQ, multilingual/cultural) | MCQ options | eval | n/a | — | Off-target: perception MCQ, not hour-scale aggregation/localization. |
| SpotSound 2604.13023; STAR-Bench 2510.24693; PolyBench 2603.05128; MECAT 2507.23511; AudioTime 2407.02857; Geo-ATBench 2603.10623 | mostly YES | **seconds–minutes** | L / P / SED / spatial | frame/clip | eval/mixed | n/a | — | Off-target (HASTE trap ii): all short-regime or perception/tagging; none hour-scale sparse-event aggregation. |
| SpectCount 2606.06907 | method + **synthetic** | synthetic signals | A (spectrotemporal counting) | synthetic | **training/synthetic (contam)** | no | — | Trap iii: synthetic training-data method, not a released eval substrate. |
| **LongBench-Pro** 2601.02872 | **YES** — HF `caskcsg/LongBench-Pro`, public/non-gated (mod. 2026-01-07) | 8K–256K token buckets | **A** (T6 Aggregation & Clustering: doc-clustering, subset-cluster-ID, global-frequency) + broad | task-level (no per-span oracle for the aggregation cell) | eval | yes | **C1-text (generalization)** | **COMPLEMENT to OOLONG, not better.** OOLONG is purpose-built retrieval-shortcut-resistant for the *dispersed-aggregation* regime; LongBench-Pro's aggregation cell is a good **generalization/breadth** set but lacks OOLONG's per-chunk-atomic oracle. Keep OOLONG primary; LongBench-Pro optional breadth. |
| NovelHopQA 2506.02000 | YES | long narrative | M (multi-hop) | passage-level | eval | yes | C1 (weak) | Not better than OOLONG for dispersed-aggregation; multi-hop narrative overlaps MuSiQue regime (where retrieval saturates). |
| **CiteVQA** 2605.12882 | **YES** — HF `opendatalab/CiteVQA`, MIT, parquet-viewable (1,900 rows); GitHub `opendatalab/CiteVQA` + PDF-download script | 711 PDFs, avg **40.6 pp**, EN+ZH; multi-doc 48% | **A — cross-page synthesis incl. explicit NUMERIC aggregation over tables** (e.g. summed investments) | **element-level bboxes + page indices + necessity flags** per evidence item | eval (validation-split) | yes | **PIXLEDGER (best fit)** | **STRONGEST released doc substrate — a genuine re-anchor candidate.** Ships **bbox gold AND numeric cross-page aggregation** at 40-page scale, downloadable today, MIT. Fable's judgment: **CiteVQA > LongDocURL on oracle granularity (bbox vs evidence-page) at comparable aggregation difficulty.** Directly serves PIXLEDGER's dual-channel + Python-aggregation + pixel-citation product. |
| **DocScope** 2605.08888 | **YES** — HF `MiliLab/DocScope`, CC-BY-NC-SA-4.0, public/non-gated (`pdfs/`+`benchmark.json`, 205 MB, 730 test + 394 val) | 273 docs, avg 51pp / max 100pp·143k tok; 1,124 Qs; **57.7% multi-page** | **verifiable QA** (cross-page) — but multi-page Qs are **evidence-GATHERING, not numeric CALCULATION** | **3-level gold: page + bbox (normalized [x1y1x2y2]) + atomic facts**; 4-stage protocol (Page-Localization / Region-Grounding / Fact-Extraction / Answer-Verification) | eval, clean | yes (incl. visual-retrieval) | **PIXLEDGER (finest oracle)** | **FINEST oracle + a MILD scoop.** Fully downloadable, finest gold (bbox+facts) AND a verification protocol mirroring PIXLEDGER's dual-channel. BUT its cross-page task is *evidence-gathering* not *numeric aggregation* (weaker task fit than CiteVQA). **Scoop = LOW-to-MODERATE** (verified from source): it scores end-to-end trajectory prediction + 2 agentic-RAG baselines (SimpleDoc/VidoRAG) but **never runs a composed panel vs a long-context reader with oracle decomposition** — the PIXLEDGER framing is NOT scooped; DocScope reads as substrate/protocol, not competing method. |
| **FinMMDocR** 2512.24903 (AAAI 2026) | **PARTIAL** — `github.com/BUPT-Reasoning-Lab/FinMMDocR`, Apache-2.0; `test.json`(5MB, all 1200 Qs) + OCR/text downloadable, BUT **full page images "to be released post-acceptance"** — only sample doc `0000` ships today → **visual substrate NOT fully available** (a partial-release/VoiceGiraffe-adjacent trap) | 1,200 Qs, 837 docs, avg ~43–51 pp | **A** — cross-page (65.0% = 780/1200) multi-step numeric | **gold EVIDENCE PAGES + modality tags** (NO bbox) + `python_solution` (executable, per-variable page citations) + `ground_truth` float | eval, clean | yes (OCR/text panel) | **PIXLEDGER (numeric oracle leg)** | **COMPLEMENT, but visual-blocked today.** Best released *cross-page-numeric* substrate with a genuine **executable oracle** (gold pages + python solutions + floats — like DocFinQA but multimodal, heavier calc). Usable NOW for the **OCR/text + executable-numeric** leg; the **VLM/visual leg is blocked** until page images release. Not the bbox oracle primary. |
| FinBalance 2606.15949; FCMBench 2601.00150; M-Longdoc 2411.06176; QO-Bench 2606.04646 | mostly YES | multi-doc / long-doc | A / retrieval-diagnosis | fact/element | eval | yes | PIXLEDGER (extra) | Additional released doc/eval candidates (accounting reconciliation, financial-credit multimodal, super-long multimodal, typed-event-tuple retrieval). Note as breadth; none clearly beats LongDocURL as the bbox-oracle primary. |

---

## 2. Per-lane reading (mine, pre-Fable)

**LEDGER (native-audio hour-scale sparse-event aggregation) — CERTAIN for native audio, NOT-CERTAIN for the
method.** No released *native-audio* dataset gives the hour-scale sparse-event aggregation oracle-headroom
VoiceGiraffe's Event-Tracking would (BLAB's counting is speaker-count; LAT-Bench is ≤30min captioning;
AudioMarathon/ChronosAudio/LongSpeech all fail scale or family — re-confirmed, plus a fresh Jun–Jul-2026 sweep
turned up nothing new). **However**, **EC-Bench** delivers the *exact method target* — enumeration + sparse
counting + never-happens + gold [start,end] spans + a ~50-pt oracle gap, panel-applicable — on **RELEASED
video**. So the honest answer splits: certain that *native audio* is blocked; **not certain that the LEDGER
method is blocked** — it can be re-anchored to released long video (a pivot decision for the human).

**QRHEAD-A — CERTAIN for the funded hour-scale beat-the-panel headline; a substrate UPGRADE exists for the
authorized side-probe.** Nothing released revives the hour-scale native-audio beat-the-panel headline. **But
BLAB is a strictly better substrate for the Q0/Fable-authorized G1 head-existence side-probe (Q-G1x)** than the
current default (AudioMarathon, ≤5min): BLAB is hour-scale (avg 51min), ships gold localization spans, is
CC-BY-4.0 released, and has some non-speech. Propose amending the Q-G1x *side-probe substrate* (not the funded
bars).

**C1-TTT (text aggregation) — CERTAIN. OOLONG stays.** LongBench-Pro's aggregation cell and NovelHopQA are
breadth/generalization complements, not a better dispersed-aggregation substrate; OOLONG is purpose-built
retrieval-shortcut-resistant with a per-chunk-atomic oracle. No re-anchor warranted.

**PIXLEDGER (long docs / cross-page numeric) — NOT CERTAIN.** Two released substrates strengthen or re-anchor:
**DocScope** (bbox + a verification protocol mirroring PIXLEDGER's dual-channel — a cleaner oracle *and* a
scoop threat) and **FinMMDocR** (released cross-page multi-step numeric). Both are human-ratify amendment
candidates; DocScope additionally demands a novelty re-check.

---

## 3. Reconciled Fable findings

The Fable investigation ran an independent 4-agent web sweep (audio / video-omni / text / documents), each
verifying downloadability from the actual HF/GitHub pages. Fable's team **refined and sharpened** my findings;
it **contradicted none of substance**. No tie-breakers needed. The three material refinements (all adopted):

1. **BLAB & EC-Bench ship URLs, not media.** Fable verified that both HF repos contain **only JSON
   annotations** — BLAB `oreva/blab_long_audio` = 535 MB of localization/counting JSONs + a loader (audio via
   **YouTube URLs**, dataset-viewer broken); EC-Bench `vai-org/EC-Bench` = 919 kB annotations (videos via a
   `video_url` column). → **Neither is turnkey; both carry real YouTube link-rot risk** and require
   self-downloading 152 long videos / 200-files-per-task of hour-long audio. This tempers both proposals: BLAB
   is an hour-scale *option* for Q-G1x but **not a clean swap** for AudioMarathon (which is Apache-2.0 and
   ships its audio) — propose it as an *added hour-scale arm*, not a replacement; EC-Bench's revival path is
   real but its acquisition cost/robustness must be budgeted. License nuance: EC-Bench GitHub says
   CC-BY-NC-SA-4.0 (raw-video copyright disclaimed) vs HF tag cc-by-sa-4.0.

2. **LongBench-Pro cannot support an oracle — schema-verified.** Fable pulled the datasets-server schema:
   fields are `id/context/language/token_length/primary_task/secondary_task/…/answer/difficulty` with **NO
   evidence-span / supporting-passage field**. The T6 Aggregation cell is genuine but **tiny (~180 samples,
   ~90 EN)** and ships **no gold granularity**. → downgrade from "complement" to **breadth-only,
   oracle-incapable**; it strictly cannot re-anchor C1 (which needs OOLONG's per-chunk-atomic oracle).

3. **LAT-Bench is contaminated-by-design.** Fable confirmed LAT-Bench is a **held-out subset of LAT-Chronicle**
   (its own 1.2k-h training corpus, same construction/distribution) → trap-iii for any model touched by
   Chronicle. License CC-BY-NC-4.0, audio via source URLs. Confirms "not a revival."

**Video/omni neighborhood (source-verified by Fable's team — reinforce the audio-vs-video asymmetry):**

| Dataset | DL-now (verified) | Scale | Task | Gold | Note |
|---|---|---|---|---|---|
| **CoMET-Bench** 2606.15320 | **NO — UNRELEASED** (no GitHub/HF, no "available at" — a VoiceGiraffe trap-i) | 600 videos, avg 33.8 min | **the BEST task-match found**: conditional multi-event grounding + counting + a **dedicated NEGATIVE-query subset (26.6% zero-instance) + Rejection-F1 anti-gaming** + all-instance span sets | gold sets {(start,end)} of ALL matching instances | **Watch-list.** If it releases, it is a *better* LEDGER-method substrate than EC-Bench (it has the genuine "never-happens" family EC-Bench only permits by annotation). Unreleased today. |
| **ExtremeWhenBench** 2606.12300 | **YES** — HF `min1321/extreme-when-bench` (CC-BY-4.0 annots, Apache-2.0 code); videos self-download | 194 videos, mean **75.7 min, max 9h** | open-form NL temporal grounding (2,273 q) — **grounding only, no counting** | gold intervals/query | Genuinely hour+-scale, released, permissive — but **no aggregation** → not the LEDGER family; a localization complement. |
| **LVOmniBench** 2603.19217 | **YES** — HF `KD-TAO/LVOmniBench`, 93.7 GB **gated** (accept-terms); **videos hosted DIRECTLY** (no link-rot) | 275 videos, 10–90 min, 1,014 MCQ | **OMNI (A+V joint reasoning required)**, incl. counting + temporal-localization categories | MCQ (A–D) — **no gold-span output** | **The only released benchmark here where audio is FIRST-CLASS (joint A+V, not complementary) AND counting exists** — the closest thing to a released omni substrate for the audio-lane *method*. Weakened by MCQ format (no span oracle) and gated 93.7 GB. |
| **LongShOTBench** 2512.16978 | PARTIAL (site claims data+leaderboard; files unverified) | 274 videos, avg ~41 min | **OMNI (vision+speech+non-speech audio)**, temporally-grounded + quantitative reasoning | rubric-weighted + temporal criteria | Another omni option with non-speech audio; verify release before use. |
| VideoZeroBench 2604.01569 | **NO** — "will be made publicly available" | 500 q, 5-level | spatio-temporal evidence verification | intervals + bboxes | Trap-i (unreleased). |
| Counting-Stars 2403.11802; RULER CWE/FWE; BABILong; TimeScope; MusTBench 2605.29300 | mixed | — | synthetic counting / needle-splicing / music grounding | synthetic / none | Trap-ii/iii (synthetic, trivial oracle) or no release link (MusTBench). Excluded. |

*(These are Fable's team's primary-source checks, reported directly. Two important corrections vs my initial
read: CoMET-Bench — the single best task-match — is **UNRELEASED** (a trap, watch-list), and **LVOmniBench**
is the one released benchmark where audio is first-class rather than complementary.)*

**Text-lane complements Fable's team verified (none beat OOLONG, none has a gold-span oracle except by
synthetic construction):** **LOFT-SQL** (2406.13121, DeepMind, `github.com/google-deepmind/loft`, `download.sh`,
128K–1M) — the only *verified-downloadable* natural group-by/statistics/counting-over-long-serialized-tables
task; overlaps the HoloBench DB-operations regime already in C1's secondary set. Counting-Stars / BABILong
(synthetic-insertion counting, trivial oracle), EMB-S 2601.20276 (best gold-evidence annotation swept but a
*retrieval* benchmark not aggregation), Michelangelo 2409.12640 (unreleased). → OOLONG stays primary; LOFT-SQL
is the strongest natural-aggregation complement if C1 wants a group-by generalization cell.

**Extra doc candidates Fable's team verified:** **CiteVQA** (folded into the main table — the headline doc
finding), MMDocRAG 2505.16470 (HF `MMDocIR/MMDocRAG`; cross-page quote-selection RAG, **has train usage** →
contamination caution), MMDocIR 2501.08828 (page-labels + layout bboxes, but a *retrieval* benchmark with a
73.8K **training** set → not eval-clean), M-LongDoc 2411.06176 (open-ended, no fine gold → weak oracle).

---

## 4. VERDICT — search-coverage that justifies each answer

**Coverage:** WebSearch across audio (priority, incl. a dedicated Jun–Jul-2026 fresh-release pass) + text +
document + omni/video; arXiv-listing + HF-hub + GitHub-API source checks; two independent sweeps (DS0 + Fable's
4-agent team) that converged. Every surviving candidate was resolved against the live repo/HF API, not the
paper's promise.

| Lane | Answer | Justification |
|---|---|---|
| **LEDGER — native audio** | **CERTAIN (blocked)** | No released native-audio dataset provides hour-scale sparse-event aggregation with gold spans. BLAB (closest) = speaker-count not sparse-event, speech-dominant, audio-via-URLs. VoiceGiraffe still 404. Two independent sweeps found nothing. |
| **LEDGER — the *method*** | **NOT CERTAIN** | **EC-Bench** (RELEASED, 152 videos >30min, gold [start,end] spans, enumeration+counting, zero-answers permitted, ~50-pt oracle gap, panel-applies) revives the exact method on **video** (videos self-download from YouTube; "never-happens" is annotation-permitted, not a named subset). The task-superior **CoMET-Bench** (dedicated negative-query subset + Rejection-F1) is **UNRELEASED** (watch-list). **LVOmniBench** (RELEASED, videos hosted directly, omni A+V-joint + counting) is the closest *omni* substrate where audio is first-class — but MCQ, no span oracle. Human pivot decision: require *native audio*, or accept the *verified-executable-ledger method* on released video/omni? If the latter, it is live TODAY. |
| **QRHEAD-A — funded headline** | **CERTAIN (blocked)** | Nothing released revives the hour-scale native-audio beat-the-panel headline. |
| **QRHEAD-A — side-probe (Q-G1x)** | **substrate OPTION found** | BLAB adds a released *hour-scale* gold-span localization arm for the authorized G1 existence check (vs AudioMarathon ≤5min) — an *added* arm (audio-via-URLs caveat), not a swap. |
| **C1-TTT — text** | **CERTAIN** | OOLONG stays primary. LongBench-Pro = breadth-only, no gold spans (oracle-incapable); NovelHopQA overlaps the retrieval-saturated multi-hop regime. No re-anchor. |
| **PIXLEDGER — docs** | **NOT CERTAIN (strongest signal in the sweep)** | **CiteVQA** (RELEASED, MIT, element-level **bbox + numeric cross-page aggregation** at 40pp) is judged **> LongDocURL on oracle granularity at comparable difficulty** — a genuine re-anchor candidate available today. **DocScope** (finest bbox+facts oracle + a verification protocol mirroring the dual-channel; scoop LOW-to-MODERATE) and **FinMMDocR** (ideal cross-page-numeric task + executable oracle, but page images blocked until post-acceptance) also strengthen. All human-ratify amendment candidates. |

**Bottom line:** *Certain* that no released dataset revives the **native-audio** lanes' funded hour-scale
headline (VoiceGiraffe remains uniquely required; two independent sweeps converged). *Not certain* on two axes
the metas did not fully price: (1) the LEDGER **method** is revivable TODAY on released **video** (EC-Bench;
CoMET-Bench is the better match but unreleased); (2) **PIXLEDGER** has a released substrate — **CiteVQA** — that
is *better than its current LongDocURL anchor* on oracle granularity (bbox + numeric cross-page aggregation),
plus DocScope (finest oracle) and FinMMDocR (executable numeric, visual-blocked today). These are the human's
calls; §5 proposes the meta amendments.

---

## 5. Proposed meta amendments (human ratifies — DS0 does NOT edit frozen metas)

- **[LEDGER / three-paths §5 fallback ladder] — ADD a video/omni pivot rung.** Record EC-Bench (2603.29943) as a
  RELEASED substrate that revives the LEDGER *method* (verified-executable event ledger over enumeration /
  sparse counting with gold temporal spans) on **long video**, with the composed panel applicable and a ~50-pt
  oracle gap. Caveats: video-primary (audio-only 21% vs video-only 25% → audio complementary); zero-answers are
  annotation-permitted, NOT a dedicated "never-happens" subset; videos self-downloaded from YouTube (link-rot);
  built on LVBench (raw-video pretraining exposure plausible, QA new); CC-BY-NC. This is a *method-modality
  pivot*, not an audio-lane unblock — human decides whether the program's identity is "native audio" or "the
  verified-executable-ledger method." **Watch-list: CoMET-Bench (2606.15320)** is the task-superior match
  (dedicated negative-query subset + Rejection-F1 anti-gaming) but is **UNRELEASED**. **Omni option:
  LVOmniBench (2603.19217)** is released with videos hosted directly and audio first-class (A+V joint) + a
  counting category, but MCQ format (no span oracle).
- **[QRHEAD-A / `AUTHORIZED_cheap_side_probe_G1_existence` + Q-G1x default substrate] — ADD BLAB as an
  hour-scale arm.** BLAB (2505.03054, HF `oreva/blab_long_audio`, CC-BY-4.0) ships gold localization spans at
  avg-51-min scale — a stronger *hour-scale* existence-check substrate than AudioMarathon (≤5min). Propose:
  run G1 existence on BLAB's localization tasks *in addition to* AudioMarathon (keep AudioMarathon as the
  short-ctx control + because it ships its own audio). Contamination clause re-derives against BLAB's QA
  (human-annotated + WhisperX). NOT a fix for the funded lane. Also corrects the frozen-meta characterization of
  BLAB ("51-min speech, no counting" → hour-scale, gold localization spans, some non-speech, but speaker-count
  not sparse-event).
- **[PIXLEDGER / `benchmark` + `novelty_firewall`] — a substrate re-anchor + a novelty re-check.** (1)
  *Substrate (headline):* **CiteVQA (2605.12882, HF `opendatalab/CiteVQA`, MIT)** ships **element-level bbox +
  page-index gold with genuine numeric cross-page aggregation** at 40pp scale, downloadable today — Fable's
  team judges it **> LongDocURL on oracle granularity at comparable aggregation difficulty**. It is the
  strongest re-anchor/generalization candidate for PIXLEDGER's dual-channel + Python-aggregation + pixel-citation
  product. Runner-ups: **DocScope** (finest bbox+facts oracle + a verification protocol mirroring the
  dual-channel, but its cross-page task is evidence-gathering not numeric calc); **FinMMDocR** (ideal
  cross-page-numeric + executable oracle, but the visual page-image substrate is blocked until post-acceptance
  — usable now only via the OCR/text leg). (2) *Novelty:* DocScope is a **fourth** entry (after
  DocLens/TALENT/DocVAL) in "inference-time, region-grounded, answer-verified long-doc reasoning" — but its
  scoop threat is **LOW-to-MODERATE** (verified: it never runs a composed panel vs a long-context reader with
  oracle decomposition; the PIXLEDGER framing is not scooped). Still, the P0d novelty firewall should log
  DocScope + note MMDocRAG/MMDocIR **carry training sets** (contamination caution if used). None auto-adopted;
  all are DEC candidates. **Caution:** none of these changes the binding P1 SCC-gate risk (P≈0.35) — a better
  substrate does not fix the dual-channel precision/recall/question-level death; it only cleans the oracle.

