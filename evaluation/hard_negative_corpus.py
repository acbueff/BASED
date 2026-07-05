"""E0/A8 hard-negative corpus generator (D4, RT-6a / DEC20).

Builds the eval-family-blind, NO-NIAH-template training corpus over PG19-TRAIN. Four constructions
(sft_recovery_directions_post_dec19.md §A8):
  (a) CFI   — an embedding-near, factually-DIFFERENT, non-contradictory distractor per gold span (NEGATIVE)
  (b) KPR   — an entity/key-RENAMED gold copy (POSITIVE) forcing context-reading over key-matching
  (c) NoLiMa— a lexical-DECOUPLED needle (the query word ABSENT from the gold span) vs a literal-match trap
  (d) IN2   — multi-segment integration (>=2 far-apart gold segments the answer must combine)

Each record carries the schema `train_downstream_selector.build_hard_negative_labels` consumes:
  {chunk_ids, span_bounds, gold_span_idx, distractor_span_idx, pairs, construction, text}
where `pairs` are aligned (gold_span_idx, matched_distractor_span_idx) for the contrastive margin.

CPU-first: the ASSEMBLER + the four construction builders are programmatic and tokenizer-injected (a mock
whitespace tokenizer in the CPU test; the real Qwen tokenizer at build time). The FREE-FORM distractor /
IN2-question generation uses a LOCAL Gemma 3 27B on fenhabbanis (ml env) — NO external API (RT-9a); that path
is GPU-gated (`generate_free_form_local` raises unless an injected generator is supplied). Every record is
run through `hard_negative_leak_filter.filter_corpus` before training (the caller does this — the W1 guard).
"""


class SpanRole:
    FILLER = "filler"
    GOLD = "gold"
    DISTRACTOR = "distractor"


def assemble_record(segments, tokenizer, construction, chunk_size=None):
    """Concatenate `segments` (each {"text": str, "role": FILLER/GOLD/DISTRACTOR, "pair_with": idx|None})
    into ONE corpus record, tracking each segment's token bounds as a span. `tokenizer.encode(text)->[int]`.
    `pair_with` on a GOLD segment names the segment-list index of its matched DISTRACTOR -> an aligned
    (gold_span_idx, distractor_span_idx) margin pair. Returns the record dict. Fails closed on a pair whose
    referent is not a DISTRACTOR, or an empty gold set."""
    ids, bounds, roles, texts = [], [], [], []
    seg_span_idx = []                       # segment-list index -> span index (they coincide here: 1 span/seg)
    for k, seg in enumerate(segments):
        toks = list(tokenizer.encode(seg["text"]))
        if not toks:
            raise ValueError(f"segment {k} ({seg.get('role')}) encoded to empty")
        s = len(ids)
        ids.extend(toks)
        e = len(ids)
        bounds.append([s, e])
        roles.append(seg["role"])
        texts.append(seg["text"])
        seg_span_idx.append(len(bounds) - 1)
    gold_span_idx = [seg_span_idx[k] for k, s in enumerate(segments) if s["role"] == SpanRole.GOLD]
    distr_span_idx = [seg_span_idx[k] for k, s in enumerate(segments) if s["role"] == SpanRole.DISTRACTOR]
    if not gold_span_idx:
        raise ValueError("a hard-negative record must contain >=1 GOLD span")
    pairs = []
    for k, seg in enumerate(segments):
        if seg["role"] == SpanRole.GOLD and seg.get("pair_with") is not None:
            pw = seg["pair_with"]
            if not (0 <= pw < len(segments)) or segments[pw]["role"] != SpanRole.DISTRACTOR:
                raise ValueError(f"gold segment {k} pair_with={pw} does not point at a DISTRACTOR segment")
            pairs.append([seg_span_idx[k], seg_span_idx[pw]])
    text = " ".join(texts)
    if chunk_size is not None:
        ids = ids[:chunk_size]
    rec = {
        "chunk_ids": ids, "span_bounds": bounds,
        "gold_span_idx": gold_span_idx, "distractor_span_idx": distr_span_idx,
        "pairs": pairs, "construction": construction, "text": text,
    }
    return rec


# ── the four construction builders (programmatic; the free-form text is provided or Gemma-generated) ──
def make_cfi(gold_text, distractor_text, filler_before, filler_after, tokenizer):
    """CFI: [filler] GOLD [DISTRACTOR = embedding-near, factually-different, non-contradictory] [filler].
    The distractor is labeled NEGATIVE and paired to the gold for the margin (yuan2024-lveval CFI)."""
    segs = [
        {"text": filler_before, "role": SpanRole.FILLER},
        {"text": gold_text, "role": SpanRole.GOLD, "pair_with": 2},
        {"text": distractor_text, "role": SpanRole.DISTRACTOR},
        {"text": filler_after, "role": SpanRole.FILLER},
    ]
    return assemble_record(segs, tokenizer, "CFI")


def make_kpr(renamed_gold_text, original_key_distractor_text, filler_before, filler_after, tokenizer):
    """KPR: the gold copy has its entity/key RENAMED (POSITIVE) — forcing context-reading over key-matching;
    the matched distractor keeps the original/wrong key (NEGATIVE), paired for the margin (yuan2024-lveval)."""
    segs = [
        {"text": filler_before, "role": SpanRole.FILLER},
        {"text": renamed_gold_text, "role": SpanRole.GOLD, "pair_with": 2},
        {"text": original_key_distractor_text, "role": SpanRole.DISTRACTOR},
        {"text": filler_after, "role": SpanRole.FILLER},
    ]
    return assemble_record(segs, tokenizer, "KPR")


def make_nolima(decoupled_gold_text, literal_match_distractor_text, filler_before, filler_after, tokenizer):
    """NoLiMa: the GOLD needle is lexically DECOUPLED from the query (the query word ABSENT from the gold,
    ROUGE-L 0.067; modarressi2025); the DISTRACTOR is a literal query-word match (the trap a PMI/BoW cheat
    scores). Paired for the margin. NB (RT-8c): this SINGLE-hop corpus generator must stay DISJOINT from the
    held-out NoLiMa-TWO-hop eval generator."""
    segs = [
        {"text": filler_before, "role": SpanRole.FILLER},
        {"text": decoupled_gold_text, "role": SpanRole.GOLD, "pair_with": 2},
        {"text": literal_match_distractor_text, "role": SpanRole.DISTRACTOR},
        {"text": filler_after, "role": SpanRole.FILLER},
    ]
    return assemble_record(segs, tokenizer, "NoLiMa")


def make_in2(gold_segments, distractor_segments, filler, tokenizer):
    """IN2: multi-segment integration — >=2 GOLD segments placed FAR APART (interleaved with fillers +
    distractors) that the answer must combine (an2024-makeyourllmful). Each gold is paired to a distractor
    for the margin (cycled if fewer distractors than golds)."""
    if len(gold_segments) < 2:
        raise ValueError("IN2 requires >=2 gold segments (multi-segment integration)")
    if not distractor_segments:
        raise ValueError("IN2 requires >=1 distractor segment for the margin pairs")
    segs = []
    # layout: F g0 F d0 F g1 F d1 ... interleaving golds and distractors far apart
    for i, g in enumerate(gold_segments):
        segs.append({"text": filler, "role": SpanRole.FILLER})
        segs.append({"text": g, "role": SpanRole.GOLD, "_gold_i": i})
        segs.append({"text": filler, "role": SpanRole.FILLER})
        segs.append({"text": distractor_segments[i % len(distractor_segments)], "role": SpanRole.DISTRACTOR})
    # resolve pair_with: each gold -> the DISTRACTOR that follows it (its index in `segs`)
    for k, s in enumerate(segs):
        if s["role"] == SpanRole.GOLD:
            # the next distractor after this gold
            for j in range(k + 1, len(segs)):
                if segs[j]["role"] == SpanRole.DISTRACTOR:
                    s["pair_with"] = j
                    break
    return assemble_record(segs, tokenizer, "IN2")


# ── r2 (A3, haste_v2_aaai_strengthening_directions §3): INSERTION-SHAPED golds, template-universe-disjoint ──
# The r1 corpus's golds were arbitrary PG19 prose — nothing taught "rank an INSERTED, off-theme, ATOMIC fact
# into a budget against ambient prose", which IS the selection task (§0 problem 3). The INSERT construction
# supplies retrieval-shaped golds from a DIVERSE programmatic template grammar that is DISJOINT from every
# eval template (leak-filtered downstream; belt-and-braces banned-phrase check here). Defensibility: this is
# construction-ADJACENT (insertion-flavored) but template-universe-disjoint — the DuoAttention-defended
# position (synthetic recall supervision + transfer earns the claim); it extends F6 cross-template to
# cross-template-UNIVERSE. Do NOT claim construction-blindness for an INSERT-bearing corpus.

BANNED_EVAL_PHRASES = ("special magic", "magic number", "grabbed the", "journeyed to the",
                       "the value of")   # NIAH/RULER/bAbI/vt signature phrases — belt-and-braces (leak filter is the guard)

INSERT_FACT_TEMPLATES = (
    "The registry code recorded for {key} is {value}.",
    "According to the ledger, the {key} entry reads {value}.",
    "For {key}, the archived reference number is listed as {value}.",
    "{key} was catalogued under identifier {value}.",
    "The inspection report states that the {key} figure equals {value}.",
    "In the appendix, {key} carries the serial mark {value}.",
    "Auditors filed {value} as the certified total for {key}.",
    "The {key} shipment bears consignment stamp {value}.",
    "A marginal note assigns {key} the cipher {value}.",
    "Records from the bureau give {key} the docket reference {value}.",
    "The {key} account closed at a balance of {value}.",
    "Surveyors fixed the {key} boundary post at elevation {value}.",
)

INSERT_QUERY_TEMPLATES = (
    "What is the registry code recorded for {key}?",
    "What does the ledger entry for {key} read?",
    "Which reference number is archived for {key}?",
    "Under which identifier was {key} catalogued?",
    "What figure does the inspection report state for {key}?",
    "Which serial mark does {key} carry in the appendix?",
)


def _assert_templates_clean(templates=INSERT_FACT_TEMPLATES + INSERT_QUERY_TEMPLATES,
                            banned=BANNED_EVAL_PHRASES):
    for t in templates:
        low = t.lower()
        for b in banned:
            if b in low:
                raise ValueError(f"insertion template contains a banned eval phrase {b!r}: {t!r}")


_assert_templates_clean()


def render_insert_fact(key, value, rng, templates=INSERT_FACT_TEMPLATES):
    """One insertion-shaped atomic fact from the disjoint template grammar. `rng`: random.Random."""
    return templates[rng.randrange(len(templates))].format(key=key, value=value)


def render_insert_query(key, rng, templates=INSERT_QUERY_TEMPLATES):
    return templates[rng.randrange(len(templates))].format(key=key)


def make_insert(fact_text, distractor_fact_text, filler_before, filler_after, tokenizer):
    """INSERT (single-value): [filler] GOLD=inserted atomic fact [DISTRACTOR=another key's inserted fact]
    [filler]. The distractor is an inserted fact about a DIFFERENT key (the mk-style competitor), labeled
    NEGATIVE and margin-paired to the gold — so the head learns key-conditioned discrimination BETWEEN
    inserted facts, not just fact-vs-prose."""
    segs = [
        {"text": filler_before, "role": SpanRole.FILLER},
        {"text": fact_text, "role": SpanRole.GOLD, "pair_with": 2},
        {"text": distractor_fact_text, "role": SpanRole.DISTRACTOR},
        {"text": filler_after, "role": SpanRole.FILLER},
    ]
    return assemble_record(segs, tokenizer, "INSERT")


def make_insert_mv(fact_texts, distractor_texts, filler, tokenizer):
    """INSERT_MV (multi-value coverage — §0 problem 2/3 + the O9 lever): >=2 GOLD inserted facts sharing ONE
    key (different values), interleaved far apart with fillers + other-key distractors; every gold is
    margin-paired. Teaches the head to keep MULTIPLE co-keyed facts in the budget (the mv weakness both the
    r1 corpus and the query-aware control missed)."""
    if len(fact_texts) < 2:
        raise ValueError("INSERT_MV requires >=2 gold facts (multi-value coverage)")
    if not distractor_texts:
        raise ValueError("INSERT_MV requires >=1 distractor fact for the margin pairs")
    segs = []
    for i, g in enumerate(fact_texts):
        segs.append({"text": filler, "role": SpanRole.FILLER})
        segs.append({"text": g, "role": SpanRole.GOLD})
        segs.append({"text": filler, "role": SpanRole.FILLER})
        segs.append({"text": distractor_texts[i % len(distractor_texts)], "role": SpanRole.DISTRACTOR})
    for k, s in enumerate(segs):
        if s["role"] == SpanRole.GOLD:
            for j in range(k + 1, len(segs)):
                if segs[j]["role"] == SpanRole.DISTRACTOR:
                    s["pair_with"] = j
                    break
    rec = assemble_record(segs, tokenizer, "INSERT_MV")
    return rec


# ── template-distance stamp (§5.6: token-set Jaccard, converts "templates differ" into a number) ─────
_TEMPLATE_STOPWORDS = frozenset(
    "a an and are all as at by for in is it of on the to them was what which under list separated".split())


def template_token_jaccard(a, b, strip_stopwords=False):
    """Token-set Jaccard between two template strings (lowercased, {placeholders} stripped). With
    strip_stopwords=True, function words are removed first — the CONTENT-word overlap (the headline
    disjointness number: raw Jaccard is inflated by 'What is the … for'-class function words)."""
    import re as _re
    tok = lambda s: set(_re.sub(r"\{[a-z_]+\}", " ", s.lower()).replace("?", " ").replace(":", " ").split())
    A, B = tok(a), tok(b)
    if strip_stopwords:
        A, B = A - _TEMPLATE_STOPWORDS, B - _TEMPLATE_STOPWORDS
    if not A and not B:
        return 0.0
    return len(A & B) / max(1, len(A | B))


def template_distance_stamp(train_templates, eval_templates):
    """{max_jaccard_content (headline, stopword-stripped), max_jaccard_raw, per_train_max_content, …} — the
    quantified 'disjoint' claim stamped into the corpus _meta (the opus-4.7 F6 ask, REVIEWER_FEEDBACK §04).
    Callers pass the eval-suite template strings (e.g. build_e0_corpus.EVAL_TEMPLATE_STRINGS)."""
    per_train_c, per_train_r = {}, {}
    for t in train_templates:
        per_train_c[t] = round(max((template_token_jaccard(t, e, strip_stopwords=True)
                                    for e in eval_templates), default=0.0), 4)
        per_train_r[t] = round(max((template_token_jaccard(t, e) for e in eval_templates), default=0.0), 4)
    return {"max_jaccard_content": max(per_train_c.values(), default=0.0),
            "max_jaccard_raw": max(per_train_r.values(), default=0.0),
            "per_train_max_content": per_train_c, "n_eval_templates": len(list(eval_templates))}


# ── the LOCAL free-form generator (Gemma 3 27B, ml env) — GPU-gated (RT-9a: NO external API) ──
def generate_free_form_local(prompts, generator=None):
    """Generate free-form distractor / IN2-question text with a LOCAL model (Gemma 3 27B on fenhabbanis,
    ml env) — NO external API (RT-9a). `generator`: a callable prompts->[text] (inject the real local model
    at GPU-integration, or a stub in the CPU test). RAISES if none is supplied (the CPU path uses programmatic
    text; the local-model path is the GPU-gated step)."""
    if generator is None:
        raise RuntimeError(
            "generate_free_form_local requires an injected LOCAL generator (Gemma 3 27B, ml env) — this is the "
            "GPU-gated corpus-generation step. NO external API (RT-9a). The programmatic constructions "
            "(make_kpr/make_nolima/make_in2 + fact-swap CFI) need no model; only free-form distractors do.")
    return generator(prompts)


def build_corpus(records, leak_report=None):
    """Trivial collector + a schema/consistency check over a list of assembled records. Returns
    {"per_chunk": records, "_meta": {...}}. The caller MUST run hard_negative_leak_filter.filter_corpus on
    `records` BEFORE training (the W1 guard is not this module's job — kept separable + testable) and pass
    the resulting `leak_report` here. The W1-load-bearing property is NOT asserted on faith (RT-7): it is
    stamped VERIFIED only if a leak_report with zero surviving leaks is supplied, else UNVERIFIED."""
    for i, r in enumerate(records):
        for key in ("chunk_ids", "span_bounds", "gold_span_idx", "pairs", "construction", "text"):
            if key not in r:
                raise ValueError(f"record {i} missing schema key '{key}'")
    by_constr = {}
    for r in records:
        by_constr[r["construction"]] = by_constr.get(r["construction"], 0) + 1
    leak_verified = bool(leak_report) and leak_report.get("n_rejected", None) is not None and not leak_report.get("empty_splits")
    return {"per_chunk": records,
            "_meta": {"n_records": len(records), "by_construction": by_constr,
                      "generation": "local Gemma 3 27B / programmatic (no external API, RT-9a)",
                      "leak_filtered": leak_report is not None,
                      "no_niah_templates": ("VERIFIED via leak filter" if leak_verified
                                            else "UNVERIFIED — run hard_negative_leak_filter.filter_corpus and pass leak_report")}}
