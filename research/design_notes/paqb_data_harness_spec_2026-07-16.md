# PAQ-T-LoRA Path-B — data + harness scout report & spec (2026-07-16)

*B-lane data/harness scout (opus-4.8[1m]). SCOUT + REPORT + this one spec. No training, no GPU, no large
downloads — availability CHECK + provenance/harness PLAN only. Grounds the REVISE/HOLD staged sequence in
`paqt_lora_calibration_design_2026-07-16.md` §8 (a)(b)(c). Machine: fenhabbanis. Env: `~/miniconda3/envs/ml`.*

---

## 0. Bottom line (availability verdict)
- **Benchmarks (MMLongBench-Doc + LongDocURL): PRESENT** on disk, 107 GB, `data/mmlongbench/mmlb_image/` +
  `.../mmlb_data/documentQA/*_K64.jsonl`. All page images + gold `ans_page_list` present. No fetch needed.
- **Fresh held-out set: FEASIBLE, counts CONFIRMED exactly** — **73 LongDocURL + 45 MMLongDoc** docs sit OUTSIDE
  the current 80-doc-per-cell pin (matches the review's ~73/~45). All pinned docs ⊂ eligible; images all present.
- **Training data (MP-DocVQA, DUDE): ABSENT locally, but FETCHABLE — no blocker.** Both public+ungated on HF;
  IPv4 to huggingface.co works (HTTP 200, ~0.1 s). `lmms-lab/MP-DocVQA` (image-native parquet, `answer_page_idx`
  gold) is the cheapest/cleanest source (~4.7 GB val split). DUDE (`jordyvl/DUDE_loader`, 21 GB) is a heavier,
  pdf2image-gated secondary.
- **Provenance hashing: BUILDABLE NOW.** `imagehash` is MISSING but not needed — perceptual pHash/dHash is a
  ~20-line PIL+numpy+scipy.fftpack routine (all present). `datasketch` present (MinHash) but MinHash-on-OCR is
  BLOCKED (no OCR engine: pytesseract/fitz/pdf2image all absent) — recommend perceptual **image** hash, no OCR.
- **Harness: mostly BUILDABLE NOW on CPU + benchmark data; only the actual feature DUMP + real transfer numbers
  are GPU/external-data-gated.** One caveat that IS load-bearing: the existing per-head cache
  (`paq_t_gate_scores.json`) stores **only recall@b per head (scalar)** — a per-head *mixture* needs the **raw
  per-(layer,head,page) attention scores**, which are NOT cached anywhere → a new raw-feature dump is required
  (reuses the frozen `paq_t_gate.score` hook; persist `pg` instead of reducing to recall).

**No hard blocker stalls Path B.** The only real cost items are (i) a ~4.7 GB IPv4 fetch and (ii) two GPU
inference-only feature dumps (external + our fresh set). Everything else is CPU-buildable now.

---

## 1. DATA AVAILABILITY (this machine)

### 1a. Benchmarks already used — PRESENT
| item | path | note |
|---|---|---|
| image root | `data/mmlongbench/mmlb_image/` | `IMAGE_ROOT` in `scripts/kg1_screen.py:46`; `_coarse_content` joins page paths onto this |
| longdocurl pages | `mmlb_image/longdocurl/` | **396 doc dirs, 33 913 jpg pages** |
| mmlongbench-doc pages | `mmlb_image/mmlongbench-doc/` | **135 doc dirs, 6 529 jpg pages** (pin cell name = `mmlongdoc`, image prefix = `mmlongbench-doc/`) |
| gold QA (K64) | `mmlb_data/documentQA/{longdocurl,mmlongdoc}_K64.jsonl` | keys: `id, doc_name, question, answer, ans_page_list (GOLD pages), answer_sources, answer_format, page_list, length` |
| pin | `research/paq_confirm_pin.json` | 80 docs/cell; manifest `eligible_docs` = 153 (long) / 125 (mmlo) |
Total benchmark page images to hash for provenance = **40 442** (33 913 + 6 529). `answer_sources` (e.g. `Text`,
`Table`, `Figure`, `Chart`) is per-query → directly usable to stratify the 61-loss-bucket by evidence source
(review §7 / risk).

### 1b. Training data — ABSENT, fetchable (IPv4 OK, ungated)
Nothing DocVQA/DUDE-shaped anywhere under `/home/andbu` or HF cache (`~/.cache/huggingface/{hub,datasets}`).
IPv4 probe: `huggingface.co` → HTTP 200 in ~0.11 s. Force IPv4 in any fetcher (see IPv4 shim in every `*_gate.py`).

**PRIMARY — `lmms-lab/MP-DocVQA`** (public, ungated, **8.57 GB total**):
- Splits present: **val = 4.69 GB (29 shards), test = 3.88 GB (23 shards). NO train split on this mirror.**
  `test` has no answers (RRC-held-out) → **use `val` as the external dev/train pool** (~5 k questions, image-native,
  fully page-labeled; still 100 % off-benchmark vs our cells).
- Parquet features (verified via datasets-server `/info`, no download): `questionId, question, doc_id, page_ids,
  answers, answer_page_idx, data_split, image_1 … image_20` — **`answer_page_idx` = gold evidence page**; images
  embedded inline (up to 20 pages/doc). Ideal triplet source: gold = `answer_page_idx`, in-doc hard-negs = other
  `image_*` of the same `doc_id`.
- Fetch: `huggingface_hub.snapshot_download("lmms-lab/MP-DocVQA", repo_type="dataset", allow_patterns=["data/val-*"])`
  → ~4.7 GB. Disk: **176 GB free on `/` (90 % used)** — fits, but watch the 90 %; skip `test` (no gold).
- A genuine MP-DocVQA **train** (~36 k q) exists only via `rubentito/mp-docvqa` (data NOT hosted on HF — repo has 2
  files, loader-only → RRC registration/login, offline-hostile). **Not recommended**; val is enough for the cheap
  transfer test and a CAPS-scale LoRA.

**SECONDARY — `jordyvl/DUDE_loader`** (public, ungated, **21.4 GB**):
- One big binary tar `data/DUDE_train-val-test_binaries.tar.gz` (21.2 GB) + a loader that **requires
  `pdf2image` (poppler)** to render PDFs → the datasets-server itself fails to load it without pdf2image.
  `pdf2image`, `poppler`, `pytesseract`, `fitz` are **all absent** in `ml`. → DUDE needs extra deps + 21 GB + a
  custom render path. **Defer**; add only if MP-DocVQA-val scale/diversity proves insufficient.

**Not useful:** `HuggingFaceM4/DocumentVQA` (9.6 GB) is single-page SP-DocVQA → no page-selection signal.
`nielsr/mpdocvqa`, `jordyvl/mpdocvqa` = 401 (gated/private).

---

## 2. FRESH HELD-OUT SET (reserve OUTSIDE the 80-doc pin)

**Counts reproduced from raw K64 + confirm pin (readonly), exact:**
| cell | docs in jsonl | eligible (≥3 gold-q, union ≤110 pp) | pinned | **FRESH outside pin** | pinned⊄eligible |
|---|---|---|---|---|---|
| longdocurl | 317 | 153 | 80 | **73** | 0 |
| mmlongdoc | 135 | 125 | 80 | **45** | 0 |

- All 80 pinned docs are in `eligible` (0 outside) → `fresh = eligible \ pinned` is clean, no re-derivation risk.
- Fresh docs' page images live in the SAME tree (`mmlb_image/{longdocurl,mmlongbench-doc}/<doc>/…`) — sampled 30
  pages across fresh docs, **0 missing**. No new download for the fresh set.
- Query volume (from the pin's ~5.8 q/doc long, ~5.5 q/doc mmlo): fresh ≈ **~420 long + ~250 mmlo queries** — well
  above the confirmatory floors (≥250 q/cell) if we want the fresh set itself to be a full confirmatory pin.

**Build path (straightforward, small code):** `paq.build_pin` (`scripts/paq.py:255`) selects the FIRST-80 of the
seed-0-shuffled eligible list; it has **no exclude/offset arg**, so it can't emit the fresh set as-is. Write a thin
`build_fresh_pin(exclude_doc_names=<pinned>)` that **reuses the exact eligibility block verbatim** (lines 281-306:
≥3 gold queries, union own-doc pages ≤ `MAX_UNION_PAGES=110`, same `_docof`/`_pageno`), then takes
`eligible \ pinned` (all 73/45), and writes the same `{manifest, docs:[…page_images, queries, gold_page_indices…]}`
schema. Do NOT touch frozen `paq.py`/pins (chmod 444 on `paq_pinned_subset.json`, `paq_t_gate.py`, etc.); put it in
a new `scripts/paqb_fresh_pin.py`, output `research/paqb_fresh_pin.json`, then orchestrator freezes it (chmod 444 +
sha256). CPU, seconds. **Buildable NOW.**

---

## 3. PROVENANCE-HASH PLAN (exclude any training page that overlaps the FULL benchmarks)

**Libs (verified in `ml`):** PIL 12.1.1 ✔, numpy 2.2.6 ✔, scipy 1.17.1 (`scipy.fftpack.dct`) ✔, cv2 4.13.0 ✔,
sklearn 1.8.0 ✔, datasketch 1.10.0 ✔. **MISSING:** `imagehash`, `pytesseract`, `fitz`, `pdf2image`, `faiss`.

**Method = perceptual IMAGE hash (no OCR, no new deps).** Rendered page images make image-hash the direct, robust
signal; OCR (for datasketch MinHash) is blocked and unnecessary. Plan:

1. **Reference index (NOW, CPU):** compute a 64-bit **pHash** (32×32 grayscale → `scipy.fftpack.dct` 2-D → keep
   top-left 8×8 low-freq block → median-threshold → 64-bit) for **ALL 40 442 benchmark pages** (full benchmarks,
   NOT just the pin — per BLOCKER-1). Also store an 8-bit-bucketed **dHash** as a cheap corroborator. Persist
   `research/paqb_benchmark_phash.json` = `{sha_or_path: {phash: uint64, dhash: uint64, doc, cell}}`. Cost:
   pHash ≈ 1-2 ms + jpeg decode/query ≈ few ms → ~5-15 min single-thread, or parallelize with a `Pool`.
   Optional acceleration: bucket by high bits / build a BK-tree over Hamming distance (pure Python, no faiss).
2. **Training-page check (AFTER fetch, CPU):** for every MP-DocVQA (and DUDE) page, compute pHash; nearest-neighbour
   Hamming distance to the benchmark index. **Exclude the whole training DOC** if ANY of its pages is within
   Hamming ≤ **6 / 64** of any benchmark page (near-dup threshold; sweep 4-10 on a labelled handful, report the
   sweep). Cheap exact-first pass: also compare `doc_id`/filename stems (MP-DocVQA doc ids are UCSF industry-doc
   ids; benchmark `doc_name` are hashes/report slugs → expect ~no exact hits, but log any).
3. **Provenance report:** `research/paqb_provenance.json` = per training doc `{kept|excluded, min_hamming,
   nearest_benchmark_page}` + the excluded-doc list + counts. Only KEPT docs enter triplet building. Persist the
   threshold + hash params in the frozen meta so the exclusion is auditable.

**Corroboration (optional, cheap):** re-hash excluded candidates with cv2 ORB/`img_hash` or a second algo (aHash) to
confirm true dups vs pHash collisions before dropping borderline docs. **NOW-buildable + selftestable** on
benchmark pages alone (identity: a page hashes Hamming-0 to itself; a resized/re-jpeg'd copy stays ≤ threshold).

---

## 4. HARNESS SPEC — external-selection + per-head-mixture transfer test (review §8(b))

Goal (cheapest-first, before ANY Q/K LoRA): **does a regularized FROZEN per-head MIXTURE, trained on OFF-benchmark
attention features, lift OUR fresh-held-out gold-recall vs an externally-selected baseline?** If not → a bigger
Q/K LoRA is unlikely to → STOP/report (review §8(b) futility gate).

### 4.1 Attention-feature DUMP (`scripts/paqb_feat_dump.py`) — GPU inference-only, reuse the frozen path
Reuse `paq_t_gate.score`'s machinery verbatim (`P._load_model_eager`, `P._find_decoder_attn`,
`C1.image_token_runs`, the `mk(li)` forward hook, `past.crop(n_ctx)` KV-cache fix). **The one change:** the hook
currently reduces to recall in-hook and discards scores; instead **persist the raw per-page vector** `pg` = (H,
npages) per layer, i.e. stack to a per-query matrix **S ∈ R^{(nL·nH) × npages}** of question→page attention
(nL·nH = **1152** (layer,head) pairs on Qwen3-VL-8B; e.g. 36 L × 32 H). Store fp16 + `gold_page_indices`, `n_pages`,
`doc_name`, `cell`, `qid`. Size ≈ 1152 × ~45 pp × 2 B ≈ **~100 KB/query** (≤ 253 KB at 110 pp) → external ~5 k q ≈
**~0.5-1.3 GB**; our fresh set ~670 q ≈ **~70-170 MB**. Two dump targets, IDENTICAL rendering/scoring:
- **External dev:** MP-DocVQA-val docs (post-provenance-filter). MP-DocVQA images are inline parquet bytes, but
  `_coarse_content` opens `os.path.join(K.IMAGE_ROOT, page_path)` (relative to `mmlb_image`) → **stage external
  jpgs under `mmlb_image/_ext_mpdocvqa/<doc_id>/pageN.jpg` and pass relative paths** so the render/resize/token
  path is **byte-identical** to the benchmark path (this simultaneously satisfies review MAJOR-5: same packed
  context, same page-token aggregation + positional regime, positives + in-doc hard-negs in ONE prefill).
- **Our fresh set:** the `paqb_fresh_pin.json` docs (§2). Touch benchmarks ONCE (eval only; no selection here).

Deterministic scoring resolution (review BLOCKER-4): fix `--page-tokens` + `--target-total` ONCE for BOTH dumps
(the gate used 256 / 16000); no per-doc OOM ladder — if a doc OOMs, record it and impute adversarially at verdict
time, don't switch its resolution.

### 4.2 Per-head MIXTURE trainer (`scripts/paqb_mixture.py`) — CPU, on cached features
- **Model:** per-query page score `f(page) = Σ_{lh} w_lh · φ(S[lh, page])`, `w ∈ R^1152`. `φ` = per-head per-query
  normalization chosen on external dev (identity | z-score across the query's pages | softmax(temp)); temp/norm is
  a hyperparam selected externally (review BLOCKER-2: EVERYTHING external).
- **Objective:** rank gold pages above in-doc non-gold. Two interchangeable, both CPU, both regularized:
  (i) **pairwise logistic** on (gold, sampled hard-neg) page pairs — hard-neg = the model's own highest-scoring
  NON-gold page in the same doc (CAPS self-mining, matches the LoRA loss it de-risks); or
  (ii) **listwise softmax-CE** over a doc's pages with gold as target. L2 (ridge) primary; add L1/non-neg as
  ablation to force a sparse few-head mixture (interpretable + closer to the single-expert-head baseline).
  Implement as a tiny `torch` linear (1152→1, Adam, few epochs) or `sklearn.LogisticRegression` on pairwise diffs —
  both trivial CPU.
- **Selection is external-only (anti-leak):** pick `φ`/temp, regularization strength, epochs, seed by **held-out
  external-DOC CV** (fold split by MP-DocVQA `doc_id`, mirroring `paq_t_gate.expert_head_cv`'s doc-level split at
  `:66` — never split by query). Emit ONE frozen `w` + config → `research/paqb_mixture_frozen.json`. No best-seed
  cherry-pick; report all seeds as robustness (review BLOCKER-9).

### 4.3 TRANSFER GATE (`scripts/paqb_transfer_gate.py`) — CPU, on cached fresh-set features
Apply the frozen external `w` to OUR fresh-set feature matrices → `recall@b` (reuse `paq_t_gate.recall_at_b`,
`Q.select_budget`, `Q.needle_cov`, `b_pages(n)=round(0.05·n)`), **answerable-only**, per cell.
- **PRIMARY gate (transfer):** paired **doc-cluster bootstrap** LB95( recall(mixture-w) − recall(baseline) ) > 0,
  per cell, where **baseline = the best SINGLE (layer,head) chosen on the SAME external dev** (NOT the benchmark-
  picked 21_11/21_18 — those are the leak BLOCKER-2 flags; report them only as a diagnostic ceiling). Cluster =
  fresh doc. If mixture doesn't beat the externally-selected single head → mixture adds nothing → **STOP** (no
  Q/K LoRA).
- **Diagnostics (not gates):** signed recall-shortfall mass + **no-new-loss** check (review MAJOR-7: does w create
  NEW below-baseline queries?); mixture-recall vs ColQwen2-recall on the fresh set — note ColQwen2 fresh-set scores
  are **NOT cached** (cache only covers the 80-doc pin) → a separate ColQwen2 embedding pass on the 73/45 fresh
  docs is needed to make this comparison (small, deferrable to the read-eval stage).
- Reuse the existing paired doc-cluster bootstrap in the PAQ verdict code (`paq.score_and_route` / the readeval
  verdict) rather than re-rolling it, for an apples-to-apples CI with the confirmatory result.

### 4.4 Selftests (CPU, NOW)
- `paqb_mixture`: synthetic features where head "k*" alone perfectly ranks gold on train docs but a "spike" head
  only helps 2 docs → CV must pick k*, held-out recall must reflect k*'s true value (mirror
  `paq_t_gate.selftest`'s no-selection-on-test assertion). A planted 2-head mixture must beat any single head.
- `paqb_provenance`: a page hashes Hamming-0 to itself; a re-jpeg'd/resized copy stays ≤ threshold; a random page
  is > threshold.
- `paqb_fresh_pin`: `fresh ∩ pinned = ∅`, `|fresh|` = 73/45, every emitted page path exists.

---

## 5. Buildable-NOW vs data/GPU-blocked

| item | status | blocker |
|---|---|---|
| `paqb_fresh_pin.py` (73+45 fresh set) | **NOW (CPU)** | none — benchmark data present |
| benchmark pHash reference index (40 442 pages) | **NOW (CPU)** | none |
| provenance filter code + selftests | **NOW (CPU)** | training pages needed only to RUN it |
| `paqb_mixture.py` + `paqb_transfer_gate.py` + selftests | **NOW (CPU)** | trainable/testable on synthetic; real run needs dumped features |
| MP-DocVQA-val fetch (~4.7 GB) | small step | IPv4 fetch (works); disk 176 GB free ok — human ok to download |
| provenance run on MP-DocVQA pages | after fetch (CPU) | data fetch |
| external + fresh-set feature DUMP (raw `pg`) | **GPU inference-only** | HUMAN GPU gate; ~inference cost, no training |
| real mixture train + transfer LB95 | after dumps (CPU) | features |
| Q/K LoRA (review §8(c)) | only if transfer gate passes | GPU + design-review-clean + human |

---

## 6. Flags / risks for the orchestrator
- **No absent-and-unfetchable blocker.** The one MP-DocVQA nuance: the ungated HF mirror is **val-only** (no train);
  val (~5 k page-labeled q) is sufficient and still off-benchmark — but state it as "MP-DocVQA **val** as external
  dev", not "train", in the paper (BLOCKER-1 disjointness is unaffected; the source docs are UCSF industry docs,
  disjoint from our report/slide PDFs — the pHash filter enforces it regardless).
- **Raw-feature gap:** the cached `paq_t_gate_scores.json` is recall-only → the mixture CANNOT be trained from it;
  a new raw dump is mandatory. Budget the GPU dump twice (external + fresh).
- **DUDE is a heavier bet:** 21 GB + pdf2image/poppler install + custom render → only if val-scale is too small.
- **Thin headroom (from the review):** moving ALL 61 loss-queries → tie is only +1.8 pp pooled; longdoc needs
  ~+1.8 pp just to reach LB95=0. The transfer gate must show the mixture GROWS wins (raises recall on currently-
  missed gold), not merely reshuffles — the no-new-loss + shortfall-mass diagnostics are there to catch a wash.
- **Anti-leak discipline is the whole game:** external-only selection of φ/temp/reg/head-baseline/seed; benchmark
  fresh set touched once at the gate. The benchmark-picked expert heads (21_11/21_18, gate verdict PAQ_T_VIABLE
  gap −1.9 pt) are DIAGNOSTIC-ONLY here.
