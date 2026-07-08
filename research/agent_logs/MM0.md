# MM0 — D1 COUNTLEDGER release re-verification (RESEARCHER)

**Date:** 2026-07-08. **Role:** RESEARCHER (web-enabled, READONLY-ish). **Working dir:** `.../BASED`.
**Scope:** re-verify every load-bearing D1 release + number against the LIVE HF/GitHub API + project page TODAY
(the VoiceGiraffe / LAT-Chronicle scar). Did NOT move a bar / edit frozen meta / ingest spine / run GPU / touch
other agents' files.

## What I did
Hit the HF hub API (`/api/datasets/*`, `/api/models/*`, `/tree/main?recursive=true`, `resolve/main/*`), the HF
datasets-server, the GitHub API (`api.github.com/repos/*`), and `av-reasoner.github.io`, all over forced IPv4.
Cross-checked gold shapes against the AV-Reasoner eval source (`eval/black_box_evaluation.py`,
`interface_long_acc.py`, `interface_ref_acc.py`) and against `scripts/ecbench_data.py`.

## Findings (see `research/design_notes/mm0_release_verification_2026-07-08.md` for the full table + evidence)

1. **CG-AV-Counting** `CG-Bench/CG-AV-Counting` — ✅ RELEASED (`gated:"auto"`). `videos.zip.part000–032` (33
   parts ≈137 GB) + `ref_videos.zip.part000–003` + `cg-av-counting.json` + `cg-av-counting_dataviewer.json`
   all present in the live tree. README: 1,027 Qs / 5,845 clues / 497 long videos, black-box + white-box.
   Gold = **machine-checkable numeric count** (exact-match Acc/OBOA/MAE/RMSE on int `gt`) + reference-interval
   clue records → **no prose-gold trap** (anti-LongDocURL PASS). ⚠️ CAVEAT: `resolve/…/cg-av-counting.json`
   → HTTP 401; the ~137 GB pull needs a logged-in HF account that accepted the gate + `HF_TOKEN` (tree/README
   public; bytes are not).
2. **EC-Bench** `vai-org/EC-Bench` — ✅ annotations-only, ungated. `video_info.json` = **1,699 rows**
   (Counting 841 / Enumeration 858), keys exactly match `scripts/ecbench_data.py`; YouTube `video_url`s. yt-dlp
   feasibility (~50 KB/s + 4-id skiplist) is reflected in `ecbench_data.py` (`LINK_ROT_SKIPLIST`,
   `ytdlp_command()`). ⚠️ media via yt-dlp (slow, survivable).
3. **UnAV-100** `ttgeng233/UnAV-100` — ✅ RELEASED training substrate, ungated. `unav_raw_videos.tar.gz.part_00–12`
   (13 parts) + `data/{train,validation,test}.parquet` hosted.
4. **AV-Reasoner-7B** `lulidong/AV-Reasoner-7B` — ✅ checkpoint public (`gated:"auto"`; 4 `.bin` shards);
   `lulidong/AV-Reasoner` 307→`AV-Reasoner-7B`; GitHub `AV-Reasoner/AV-Reasoner` live (pushed 2025-07-22, eval/).
   **⚠️ BAR-CRITICAL number correction:** re-eval 2025-07-22 leaderboard → AV-Reasoner-7B **CG-AV-Counting
   Long Acc = 22.30** (NOT 35.8). The doc's "35.8" is the **Ref Acc = 35.83** (given the reference clue clips —
   easier). AV-Reasoner-Thinking Long 21.03; Ola-7B base Long 17.92 / Ref 25.33 (the doc's "25.33→35.8" = the
   Ref-Acc lift). Frontier Long Acc: Gemini 2.5 Pro 40.80, Flash 36.90, GPT-4.1 27.17, Qwen2.5-VL-7B 20.84,
   Human 85.00.
5. Rejects re-confirmed: **LAT-Chronicle** `mcshao/LAT-Chronicle` ❌ (README + 5 figures only, no data);
   **VCBench** `github.com/buaaplay/VCBench` ❌ (GitHub API 404); **BLAB** `oreva/blab_long_audio` ⚠️ (8 QA JSONs
   + loader only, audio unhosted). All used nowhere in D1.

## Self red-team
- Could the 401 on CG-AV mean the videos aren't really hosted? No — the recursive tree lists all 33 `videos.zip`
  parts with LFS oids and 4 GiB sizes; 401 is the auto-gate on the *bytes*, not a missing-file error. Distinct
  from LAT-Chronicle (whose tree genuinely has no data files).
- Did I misread the leaderboard columns? Verified against the header order (Long: Acc/OBOA/MAE/RMSE | Ref:
  Acc/OBOA/MAE/RMSE | White: WCS/IFA) and against the Human/Ola rows; the split is corroborated by the two
  distinct eval interfaces in the repo (`interface_long_acc.py` vs `interface_ref_acc.py`). High confidence.
- Gold-shape (no prose-gold): confirmed from eval code, not the paper — `gt` is cast to float and matched
  numerically; EC-Bench `answer` is int/item-list. Solid.

── HANDOFF FOOTER ─────────────────────────────
STEP: MM0            STATUS: DONE
RAN: LIVE re-verification of all D1 releases + the AV-Reasoner bar-iii number against HF/GitHub API + project page (2026-07-08); no GPU, no bar/meta/spine edits.
RESULT: AV-Reasoner-7B CG-AV-Counting **Long Acc = 22.30** (re-eval 2025-07-22, av-reasoner.github.io; ckpt lulidong/AV-Reasoner-7B) — the doc's "≈35.8" is the **Ref Acc (35.83)**, a different/easier metric (evaluation on the reference clue clips). All 3 D1 data substrates (CG-AV-Counting ✅ auto-gate, EC-Bench ✅ annotations, UnAV-100 ✅ raw video) + the AV-Reasoner checkpoint are release-clean; both benchmark golds are machine-checkable numeric (no prose-gold trap).
FROZEN-META: none — MM0 is READONLY; no meta touched (D1 meta not yet frozen; that is MM-D1-FREEZE's job).
ARTIFACTS:
  - research/design_notes/mm0_release_verification_2026-07-08.md — the [substrate × state × evidence(URL) × gold-shape/number × verdict] table + frontier context + "bars this affects" note.
  - research/agent_logs/MM0.md — this log.
CPU-TESTS: N/A (no code written)     GPU-RUN-CMD: N/A
SPINE-DELTAS-PROPOSED:
  - F?: The widely-cited AV-Reasoner CG-AV-Counting "≈35.8" is **Ref Acc**, not Long Acc; the true **Long Acc = 22.30** (flat vs the Ola-7B base 17.92, below Gemini/GPT-4.1) — evidence that language-space counting RL gives little OOD long-video gain, and a caution to freeze the correct metric/interface.
  - O?: On CG-AV Long Acc the published 7B SOTA (22.30) is a weak bar vs the frontier (Gemini 2.5 Pro 40.80 ≪ human 85.00) — is "beat AV-Reasoner-7B Long Acc" the right headline, or should the win-story anchor on the frontier gap?
BLOCKERS: none — no substrate FAILED re-verification. Two non-blocking prereqs for downstream: (a) CG-AV video bytes need a logged-in HF account that accepted the auto-gate + HF_TOKEN (tree/README are public; resolve → 401); (b) EC-Bench media is yt-dlp @ ~50 KB/s.
HANDOFF → MM-D1-FREEZE: encode bar (iii) as **CG-AV-Counting Long Acc > AV-Reasoner-7B = 22.30** (re-eval 2025-07-22, av-reasoner.github.io) **AND > caption+LRM on identical trials** — NOT 35.8. GOLD-SHAPE CAVEAT the freeze MUST carry: evaluate COUNTLEDGER on the SAME interface as the quoted number, `interface_long_acc.py` (black-box, full long video, numeric-count exact-match); do NOT compare against AV-Reasoner's Ref Acc (35.83, reference-clip setting — apples-to-oranges, ~13.5 pts too high). Report the frontier gap (Gemini 2.5 Pro 40.80, human 85.00) as context. All D1 substrate golds are machine-checkable numeric — bars i/ii unaffected.
NOVELTY-WATCH: none new this pass; VCBench still 404 (unreleased), LAT-Chronicle still a data-less trap.
───────────────────────────────────────────────
