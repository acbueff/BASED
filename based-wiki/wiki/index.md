---
type: index
last_updated: 2026-07-08
total_pages: 62
total_sources: 13
---

# BASED-MM Research Wiki Index

Long context in **audio (LALM)** and **visual (VLM)** language models, oriented to BASED's hard rule: *beat the
baselines*. See [[overview]] for the frontier (A1–A6) and [[based-integration]] for the per-source map.

## Quick Navigation
- [[overview]] — the frontier, the baseline catalog, the WALL vs the OPENINGS
- [[based-integration]] — every source → a BASED aim (A#)
- [[where-to-beat-baselines-mmllm]] — synthesis: the buildable wins
- [[efficiency-for-long-mm-context]] — synthesis: A3 efficiency

---

## Papers

### Benchmarks & Evaluation
| Paper | Year | Modality | Rel. | Summary |
|-------|------|----------|------|---------|
| [[he2025-audiomarathon]] | 2025 | audio | high | Minute-scale (90–300s) 10-task long-audio benchmark + pruning/eviction study; human 87.6 vs best 70.5. |
| [[ye2026-voicegiraffe]] | 2026 | audio | high | Hour-scale native bilingual audio-QA; isolates Event-Tracking memory gap; E2E/cascaded/LRM axis. |
| [[wang2025-mmlongbench]] | 2025 | multimodal | high | 13,331 ex, 5 categories × 5 standardized lengths (8K–128K), 46 models; Visual-RAG = built-in dilution instrument; NIAH weak proxy, DocVQA best proxy. |

### Efficiency & Compression
| Paper | Year | Modality | Rel. | Summary |
|-------|------|----------|------|---------|
| [[han2026-star-kv]] | 2026 | vision | high | Subspace-MI query-conditioned KV re-weighting for GUI VLMs; beats full cache at 40% budget (49.94 vs 49.75, UI-TARS-1.5-7B). |
| [[ni2026-refreekv]] | 2026 | text | high | Threshold-free adaptive KV budget (Frobenius-norm stop, T=1%); EXCEEDS full cache +2.63% on Qwen2.5-7B at 76% budget. |

### Audio LMs & methods
| Paper | Year | Modality | Rel. | Summary |
|-------|------|----------|------|---------|
| [[rouard2025-calm]] | 2026 | audio | high | Continuous-latent audio LM + one-step consistency head; beats discrete RVQ on quality *and* speed; Pocket TTS. |
| [[chaichana2026-partial-yarn]] | 2026 | audio | high | Partial YaRN + VLAT: modality-decoupled RoPE extension of the audio window (A4). |

### Surveys & resources
| Paper | Year | Modality | Rel. | Summary |
|-------|------|----------|------|---------|
| [[lin2025-vlm-survey-26k]] | 2025 | vision | medium | Trends across 26K VLM papers; instruction-tuning ≫ from-scratch encoders; long-context under-served. |
| [[luo2026-lalm-survey]] | 2026 | audio | medium | LALM architectures + alignment + trustworthiness taxonomy. |
| [[su2025-alm-survey]] | 2025 | audio | medium | Systematic ALM survey across speech/music/sound; taxonomy + eval/datasets. |
| [[liu2025-lclm-survey]] | 2025 | text | medium | Text long-context taxonomy (data/arch/workflow/infra/eval) BASED ports to MM. |
| [[potatochka-vlm-collection]] | 2025 | vision | peripheral | Curated VLM reading list; mined for long-video/token-reduction/VideoRoPE entries. |
| [[junha2024-vlm-list]] | 2024 | vision | peripheral | Categorized VLM bibliography (foundations → video → distillation → CLIP efficiency). |
| [[audiomlpapers-feed]] | 2026 | audio | peripheral | Weekly scored audio-ML feed (ORCA connector collapse, V2A, EVC). |
| [[audiomlpapers-best]] | 2026 | audio | peripheral | The audio-ML canon (Whisper, WavLM, EnCodec, AudioLM, VALL-E, MusicGen, CLAP). |

---

## Concepts
| Concept | Aim | Key Papers |
|---------|-----|------------|
| [[cascaded-vs-e2e-inference]] | baseline axis | ye2026 he2025 luo2026 |
| [[audio-token-pruning]] | A3 | he2025 calm ye2026 |
| [[kv-eviction]] | A3 | he2025 ye2026 |
| [[discrete-vs-continuous-audio-tokens]] | A6/A3 | calm audiomlpapers-best luo2026 |
| [[positional-extension]] | A4 | chaichana2026 liu2025 |
| [[video-rope]] | A4/A2 | potatochka chaichana2026 lin2025 |
| [[long-range-memory-persistence]] | A5 | ye2026 he2025 calm |
| [[multi-hop-audio-reasoning]] | A5 | ye2026 he2025 |
| [[consistency-models-audio]] | A3 | calm |
| [[q-former-connector]] | A6 | audiomlpapers-feed luo2026 junha2024 |
| [[visual-token-reduction]] | A2/A3 | potatochka junha2024 he2025 |
| [[retrieval-augmentation]] | baseline | ye2026 liu2025 |

---

## Entities

### Models
[[qwen2.5-omni]] · [[qwen3-omni]] · [[salmonn]] · [[audio-flamingo-3]] · [[phi-4-multimodal]] · [[whisper]] · [[calm]]

### Benchmarks
[[audiomarathon]] · [[voicegiraffe]] · [[mmlongbench]] · [[mmau]] · [[air-bench]] · [[audiobench]] · [[blab]]

### Datasets
[[librispeech-long]] · [[race-audio]] · [[desed-gtzan-tau]] · [[voxceleb]] · [[laion-disco-12m]]

### Tools
[[fastv]] · [[dart]] · [[snapkv]] · [[streamingllm]] · [[h2o]] · [[tova]] · [[kvpress]]

---

## Comparisons
| Title | Items |
|-------|-------|
| [[long-audio-benchmarks]] | MMAU → AudioMarathon → VoiceGiraffe |
| [[token-pruning-vs-kv-eviction]] | prefill vs decode compression |

## Math Explainers
| Explainer | Key Equations |
|-----------|---------------|
| [[consistency-model-loss]] | TrigFlow noising, continuous-time consistency, CALM loss, LSD |
| [[yarn-derivation]] | RoPE, PI, NTK-by-parts/YaRN, Partial YaRN |

## Synthesis Articles
| Article | Themes |
|---------|--------|
| [[where-to-beat-baselines-mmllm]] | A5 memory opening, cascaded baseline, the hard rule |
| [[efficiency-for-long-mm-context]] | A3; why vision tricks don't port to audio |

## Visualizations
| Visualization | Script | Description |
|---------------|--------|-------------|
| [[viz-audiomarathon-tasks]] | viz/scripts/audiomarathon_tasks.py | Per-task human–model gap on AudioMarathon |
| [[viz-voicegiraffe-memory]] | viz/scripts/voicegiraffe_memory.py | Event-Tracking vs Causal-Alignment asymmetry |
