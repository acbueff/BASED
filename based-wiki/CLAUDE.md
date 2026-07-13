# BASED-MM Research Wiki — Schema

This wiki serves the **BASED** research program's pivot into **multimodal long context**: developing a
long-context method for **audio** (LALMs) or **visual/video** (VLMs) language models that **beats the
literature baselines** — and, along the way, cataloguing the current baseline methods, benchmarks,
evaluations, and datasets in this field.

It is a sibling of the text-only `HASTE/haste-wiki` (long-context for a frozen text decoder). Where HASTE's
wiki mined the literature to fix a text selector, this wiki mines the **audio + vision** long-context
literature to find where a *practitioner-beating* method is buildable under BASED's hard rule.

**BASED's hard rule (binding — see `../MISSION.md`)**: the method must WIN — beat the standard long-context
baselines on accuracy (for text: BM25/dense/reranker/RAG/full-context; the multimodal analogues are catalogued
here), or generalize across long-context tasks better than any of them. "Characterize a boundary," "match a
baseline," or "win only where the base model collapsed" does **not** count.

**Audiences**: (1) a human researcher reading in Obsidian, (2) an LLM loading context for a future BASED session.

**BASED-MM frontier** (the targets for every "Ideas for BASED" section — cite these identifiers):
- **A1** long-context **audio** understanding at minute→hour scale (beat E2E / cascaded-caption / RAG baselines) — [[audiomarathon]], [[voicegiraffe]]
- **A2** long-context **video/visual** understanding (beat baselines) — [[mmlongbench]]
- **A3** **efficiency**: token pruning / KV eviction / continuous tokens to make long MM context tractable *without* losing accuracy
- **A4** **positional / context extension** for MM (RoPE → YaRN / Partial-YaRN, VideoRoPE, TMRoPE) that generalizes to unseen lengths
- **A5** **long-range memory persistence & multi-hop aggregation** — the biggest measured opening (humans ≫ models on event tracking)
- **A6** **representation / connector** quality (Q-Former collapse; discrete-vs-continuous audio tokens)

**The WALL (do not fight)**: short-clip, single-domain classification is near-saturated (e.g., music-genre ~100
F1); a method that only wins there fails the "why would anyone use this?" test.
**The OPENINGS (where oracle ≫ baseline)**: multi-hop event tracking, sparse-event aggregation over hour-scale
audio, long-range memory persistence, temporal localization, paralinguistic/pitch perception.

See `wiki/overview.md` for the full A#-frontier catalog, the baseline catalog, and the benchmark/dataset map.

---

## Directory Layout

```
based-wiki/
├── CLAUDE.md                     # This file — schema and conventions
├── wiki/
│   ├── index.md                  # Master catalog by category
│   ├── log.md                    # Append-only chronological operations record
│   ├── overview.md               # BASED-MM pivot narrative + A#-frontier + baseline/benchmark catalog
│   ├── based-integration.md      # Master map: how every source connects to a BASED aim (A#)
│   ├── concepts/                 # Technique / algorithm articles
│   ├── papers/                   # Per-paper summaries (themed subdirs)
│   │   ├── audio-lm/             # LALM architectures + audio generation/understanding methods
│   │   ├── vision-lm/            # VLM architectures + video/visual long-context methods
│   │   ├── benchmarks-eval/      # long-context MM benchmarks (AudioMarathon, VoiceGiraffe, MMLongBench...)
│   │   ├── efficiency-compression/ # token pruning, KV eviction, continuous tokens, context compression
│   │   └── surveys/              # field surveys + curated paper lists/resources
│   ├── entities/
│   │   ├── models/               # Qwen2.5-Omni, Audio-Flamingo, SALMONN, Qwen2.5-VL, CALM...
│   │   ├── benchmarks/           # AudioMarathon, VoiceGiraffe, MMAU, MMLongBench...
│   │   ├── datasets/             # LibriSpeech-long, DESED, GTZAN, VoxCeleb, LAION-Disco-12M...
│   │   └── tools/                # FastV, DART, SnapKV, TOVA, kvpress...
│   ├── comparisons/              # Side-by-side analysis
│   ├── math/                     # Formal derivations (consistency loss, YaRN, attention complexity)
│   ├── synthesis/                # Cross-cutting articles aimed at a BASED A#-frontier
│   └── viz/{scripts,images}      # matplotlib source + generated PNGs
├── raw/images/{paper-slug}/      # Extracted paper figures (>5KB) + manifest.md
```

`raw/` is immutable source material. The LLM owns `wiki/`. The BASED research spine
(`../research/{FINDINGS,OPEN_QUESTIONS,DECISIONS,JOURNAL}.md`) and `../MISSION.md` are **read-only inputs**.

---

## Article Types and Frontmatter

Every page starts with YAML frontmatter. Six article types (mirrors haste-wiki, retargeted to `based_*`):

### Paper Summary (`papers/`)
```yaml
---
type: paper
title: "Paper Title"
authors: [Last1, Last2, ...]
year: 2026
arxiv: "2510.07293"            # null if non-arXiv
source_url: https://...
tags: [long-context-audio, benchmark, token-pruning]
modality: audio                # audio | vision | video | multimodal | text
based_relevance: high          # high | medium | low | peripheral
based_connection: "One line: how this connects to a BASED aim (name the A#)"
---
```

**Structure by depth:**
- `high` (800-1500 w): TL;DR, Key Contributions, Method (equations/pseudocode), Results (real numbers), **Ideas for BASED**, Limitations, Key Figures, See Also
- `medium` (400-800 w): TL;DR, Key Contributions, Method, Results, **Ideas for BASED**, Limitations, See Also
- `low` (200-400 w): TL;DR, Key Contributions, **Ideas for BASED**, See Also
- `peripheral` (100-200 w): TL;DR, **Ideas for BASED** (1-2 sentences), See Also

**The `Ideas for BASED` section is REQUIRED on every paper.** It must name *what specifically* could be
borrowed/adapted AND *which BASED aim (A1–A6) or the WALL/OPENING it targets*. Never invent numbers; quote
real figures from the source and trace to `source_url`/arXiv id. Flag contradictions between sources.

### Concept (`concepts/`), Entity (`entities/`), Comparison, Math, Synthesis
Same shapes as haste-wiki, with `based_role:` replacing `haste_role:`. Concepts: Definition, Intuition, Formal
Description (LaTeX), Variants, Role in BASED, Key Papers, See Also. Entities carry `subtype: model|benchmark|dataset|tool`.

---

## Conventions

- **Wiki files**: lowercase-hyphenated. **Paper summaries**: `{author}{year}-{short}.md`.
- **Links**: Obsidian wikilinks `[[page]]` / `[[page|alias]]`. **Images**: `![[raw/images/{slug}/fig-N.png]]` + caption.
- **Math**: `$$…$$` (display) / `$…$` (inline). **Tags**: frontmatter only. Headers: ATX, ≤ H4.
- **BASED identifiers**: write aims as `A1`…`A6` in prose so they are greppable.
- **Minimum linking**: each paper → ≥2 concepts + ≥1 entity; each concept → ≥3 papers; every page ends with "See Also".

## Relevance ratings
- **high**: directly bears on a buildable BASED method or its headline benchmarks/baselines
  (AudioMarathon, VoiceGiraffe, CALM, token-pruning/KV-eviction, Partial-YaRN, MMLongBench).
- **medium**: adjacent technique/model BASED could borrow from or compete with.
- **low**: background / model report.
- **peripheral**: curated list or tangential resource (stub with an `Ideas for BASED` line).

## Guardrails
- **Faithful extraction**: real numbers/methods only, traced to source; never invent. Flag contradictions.
- **`raw/` immutable**; LLM owns `wiki/`; spine + MISSION read-only.
- **Win-oriented, not encyclopedic**: every paper ends with concrete `Ideas for BASED` tied to an A#/WALL/OPENING.
- **Honest coverage**: record in `log.md` what was ingested vs. deferred and why.

## Log Format
Each entry in `log.md`: `## [YYYY-MM-DD] operation | title` — operations: `scaffold`, `ingest`, `query`, `lint`, `update`, `visualize`.
