# MM0 — D1 COUNTLEDGER release re-verification (LIVE, 2026-07-08)

**Agent:** MM0 (RESEARCHER, READONLY-ish). **Discipline:** the VoiceGiraffe / LAT-Chronicle scar — *a real
paper is NOT a released dataset*. Every load-bearing D1 substrate + number re-verified against the LIVE HF /
GitHub API + project page **today (2026-07-08)**, not the paper's promise. Evidence = exact URL + what was seen.

**Headline (bar-critical):** the AV-Reasoner CG-AV-Counting number the plan quotes as "Long Acc ≈35.8" is
**mislabeled**. On the re-evaluated 2025-07-22 leaderboard the AV-Reasoner-7B **Long Acc = 22.30**; the **35.83**
figure is its **Ref Acc** (a different, easier metric — evaluation given the reference clue clips). Bar (iii)
must be re-encoded. All three D1 data substrates + the baseline checkpoint are otherwise release-clean.

---

## 1. Verification table [substrate × verified-state-today × evidence(URL) × gold-shape/number × verdict]

| # | Substrate | Verified state TODAY (2026-07-08) | Evidence (URL + what I saw) | Gold shape / number | Verdict |
|---|---|---|---|---|---|
| 1 | **CG-AV-Counting** `CG-Bench/CG-AV-Counting` | Public, **`gated:"auto"`** (click-through), lastModified **2025-07-22**. Videos HF-hosted: **`videos.zip.part000–032`** (33 parts, 32×4 GiB + tail 1.82 GB ≈ **137 GB**) + **`ref_videos.zip.part000–003`** (≈15.7 GB) + `cg-av-counting.json` (1.57 MB) + `cg-av-counting_dataviewer.json` (0.75 MB). | `api/datasets/CG-Bench/CG-AV-Counting` (gated=auto) + `/tree/main?recursive=true` (part list verified). README `resolve/main/README.md` (HTTP 200): "**1,027 multimodal questions and 5,845 annotated clues over 497 long videos**… supports both **black-box and white-box** evaluation." **Auth caveat:** `resolve/.../cg-av-counting.json` → **HTTP 401** ("restricted… must be authenticated"); tree/README are public but the *bytes* need a logged-in HF account that accepted the gate + `HF_TOKEN`. | Machine-checkable **numeric count**: eval `gt` is an int, scored by exact-match Acc + off-by-one (OBOA) + MAE + RMSE (`eval/black_box_evaluation.py`: `abs(float(gt)-float(pred))<1e-5`). Clues = **reference-interval** records (5,845; drive Ref/clue acc). **NO prose-gold trap** — anti-LongDocURL check PASSES. | ✅ RELEASED (auto-gate). ⚠️ download needs HF token+gate-accept. |
| 2 | **EC-Bench** `vai-org/EC-Bench` | Public, **ungated**, lastModified 2026-03-18. **Annotations only**: 3 files = `.gitattributes`, `README.md` (cc-by-sa-4.0), **`video_info.json`** (916 KB, **1,699 rows**). | `api/datasets/vai-org/EC-Bench` (gated:false); `resolve/main/video_info.json` fetched → 1,699 rows; keys **exactly match `scripts/ecbench_data.py`** (`video_id, video_type, question_id, question_type, task_type, question, clips, answer, count_details, video_url`); `task_type` = **Counting 841 / Enumeration 858** (=1699); `video_url` = YouTube (`youtube.com/watch?v=…`). | Counting `answer` = integer string ("2"); Enumeration `answer` = comma-list; `clips` = `[H:MM:SS,H:MM:SS]` gold spans. Machine-checkable. **yt-dlp:** probe-week pulled at ~50 KB/s w/ skiplist; `ecbench_data.py` reflects it (`LINK_ROT_SKIPLIST` = 4 ids, `ytdlp_command()` builder, `bestvideo[height<=480]`). | ✅ annotations / ⚠️ media via yt-dlp (slow, survivable). |
| 3 | **UnAV-100** `ttgeng233/UnAV-100` | Public, **ungated**, lastModified 2026-01-05. **Raw videos HF-hosted**: `unav_raw_videos.tar.gz.part_00–12` (**13 parts**) + `data/{train,validation,test}.parquet`. | `api/datasets/ttgeng233/UnAV-100` (gated:false) siblings list = 18 files (3 parquet + 13 video parts + README + .gitattributes). | Dense AV-event span labels (train/val/test parquet) → D1 SFT training substrate; media directly downloadable. | ✅ RELEASED training substrate. |
| 4 | **AV-Reasoner-7B** `lulidong/AV-Reasoner-7B` (code `github.com/AV-Reasoner/AV-Reasoner`; page `av-reasoner.github.io`) | Checkpoint **public**, `gated:"auto"`, lastMod 2025-06-06. 4-shard `pytorch_model-0000{1..4}-of-00004.bin` + `config.json`/tokenizer/`trainer_state.json`. `lulidong/AV-Reasoner` → **307 redirect** to `AV-Reasoner-7B` (renamed). GitHub repo alive (pushed **2025-07-22**, `eval/` = `interface_long_acc.py`, `interface_ref_acc.py`, `interface_clue_acc.py`, `black_box_evaluation.py`, `white_box_evaluation.py`). | `api/models/lulidong/AV-Reasoner-7B` (siblings show .bin shards). `av-reasoner.github.io` re-evaluated **2025-07-22** leaderboard (HTTP 200), row parsed by column against the header. | **⚠️ NUMBER CORRECTION (gates bar iii):** AV-Reasoner-7B **CG-AV-Counting Long Acc = 22.30** (OBOA 48.30, MAE 3.15, RMSE 5.89). The doc's "≈35.8 Long Acc" is actually **Ref Acc = 35.83** (given reference clue clips — easier). AV-Reasoner-Thinking Long Acc 21.03. Base Ola-7B Long 17.92 / Ref 25.33 (the doc's "25.33→35.8" = the **Ref-Acc** lift, not Long). | ✅ checkpoint public (auto-gate); ⚠️ bar-iii number was wrong metric. |
| R1 | **LAT-Chronicle** `mcshao/LAT-Chronicle` | Public but **7 files = `README.md` + `Figures/*.png` (5) only** — no task files, no audio. | `api/datasets/mcshao/LAT-Chronicle` siblings = `.gitattributes, Figures/{comparison,data-figure,data-tabel,pipeline,scen}.png, README.md`. | No data of any kind. | ❌ STILL A TRAP (VoiceGiraffe-style). Use nowhere. |
| R2 | **VCBench** `github.com/buaaplay/VCBench` | **404**. | `api.github.com/repos/buaaplay/VCBench` → **HTTP 404**. | — | ❌ UNRELEASED / dead. Watch-list only. |
| R3 | **BLAB** `oreva/blab_long_audio` | Public; **QA JSONs only, audio NOT hosted**. | `api/datasets/oreva/blab_long_audio` siblings = 8 task JSONs (`word_localization.json`, `advertisement_localization.json`, `speaker_number_estimation.json`, …) + loader `blab_long_audio.py` + `croissant.json` — **no audio files** (loader fetches YouTube). | QA only; media = YouTube URLs via loader. | ⚠️ QA hosted / audio not — never a primary substrate. |

---

## 2. Frontier / baseline context on CG-AV-Counting Long Acc (re-eval 2025-07-22, av-reasoner.github.io)

Black-box **Long Acc** (full long video), the metric bar (iii) names:

| Model | Modality | Long Acc | (Ref Acc) |
|---|---|---|---|
| Human (full-video) | A+V | **85.00** | 91.53 |
| Gemini 2.5 Pro | A+V | **40.80** | 47.42 |
| Gemini 2.5 Flash | A+V | 36.90 | 41.48 |
| GPT-4.1 | V | 27.17 | 37.39 |
| **AV-Reasoner (Ours)** | A+V | **22.30** | **35.83** |
| Qwen2.5-Omni-7B | A+V | 22.30 | 33.05 |
| AV-Reasoner-Thinking (Ours) | A+V | 21.03 | 34.08 |
| Qwen2.5-VL-7B | V | 20.84 | 27.45 |
| Ola-7B (AV-Reasoner base) | A+V | 17.92 | 25.33 |

Notes: (a) **Long ≠ Ref.** `Ref Acc` = the model is scored on the reference clue clips (`ref_videos.zip`), which
leaks localization — a materially easier setting than `Long Acc`. The eval code exposes them as separate
interfaces (`interface_long_acc.py` vs `interface_ref_acc.py`). (b) AV-Reasoner's headline gain is on **Ref Acc**
(25.33→35.83, +10.5); its **Long Acc is essentially flat vs its Ola-7B base** (17.92→22.30) and **below**
Gemini/GPT-4.1 — consistent with the paper's own OOD-negative ("reasoning in language space fails OOD").

---

## 3. Bars this affects

**Bar (iii) — MUST be re-encoded before freeze.** Current plan text (§3-D1.5): *"CG-AV-Counting Long Acc >
AV-Reasoner-7B (≈35.8 …) AND > the caption+LRM arm."* The **35.8 is the wrong metric** (Ref Acc). The freeze
must encode:
- **AV-Reasoner-7B CG-AV-Counting Long Acc = 22.30** (re-eval 2025-07-22, av-reasoner.github.io; checkpoint
  `lulidong/AV-Reasoner-7B`). If bar iii is the honest long-video setting, the AV-Reasoner target is **22.30**,
  not 35.8.
- **Gold-shape caveat the freeze must carry:** COUNTLEDGER must be evaluated on the **same interface** as the
  quoted number — `interface_long_acc.py` (black-box, full long video, numeric-count exact-match Acc). Do **not**
  compare a COUNTLEDGER Long-Acc run against AV-Reasoner's **Ref Acc (35.83)** — that is apples-to-oranges and
  would set the bar ~13.5 pts too high against a leakier setting.
- **Framing note (not a bar):** because AV-Reasoner Long Acc (22.30) sits *below* Gemini 2.5 Pro (40.80) and
  GPT-4.1 (27.17), "beat the published 7B SOTA on Long Acc" is a **weak** bar; the meaningful frontier reference
  for the win-story is **Gemini 2.5 Pro 40.80 ≪ human 85.00** (frontier, not a 7B method). Keep bar iii as
  "> AV-Reasoner-7B Long Acc 22.30 AND > caption+LRM arm on identical trials," but report the frontier gap for
  context.

**All D1 substrates are release-clean (no VoiceGiraffe/LAT-Chronicle-class trap in any D1 dependency):**
- CG-AV-Counting ✅ (headline eval) — auto-gate; ⚠️ the ~137 GB video pull needs a logged-in HF account that
  accepted the gate + `HF_TOKEN` (tree/README public, bytes are not). Not a blocker; a fetch-step prereq for
  MM-D1-EVAL.
- EC-Bench ✅ (second family) — annotations hosted; media via the existing `scripts/ecbench_data.py` yt-dlp
  pipeline (~50 KB/s, 4-id skiplist).
- UnAV-100 ✅ (SFT training substrate) — raw videos + parquet hosted, ungated.
- AV-Reasoner-7B ✅ (published-SOTA panel arm) — checkpoint public (auto-gate), eval code live.
- Gold shape for both benchmarks is **machine-checkable numeric** (no prose-gold trap): CG-AV via exact-match /
  OBOA / MAE / RMSE on int `gt`; EC-Bench via int (Counting) / item-set (Enumeration) on `answer`.

**Rejects re-confirmed traps → used nowhere:** LAT-Chronicle (README+figures only) ❌, VCBench (GitHub 404) ❌,
BLAB (QA-only, audio unhosted) ⚠️.
