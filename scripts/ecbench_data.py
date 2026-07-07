"""EC-Bench loader (LEDGER-V lane) — HF vai-org/EC-Bench annotations + YouTube self-download with the
link-rot skiplist + the [H:MM:SS,H:MM:SS] gold-span parser + the enum/count subset + the FROZEN
sparse-event (<=2 instances/video) stratum flag.

Schema AUDITED FROM SOURCE 2026-07-07 (LV0 data audit; HF vai-org/EC-Bench, non-gated, all 1699 rows):
  per-item fields: video_id, video_type, question_id, question_type ('A'..'F'), task_type
  ('Counting'|'Enumeration'), question, clips (gold evidence spans, second-level [H:MM:SS,H:MM:SS]),
  answer (free-response: an INTEGER for Counting, a comma-list of items for Enumeration), count_details
  (per-instance breakdown, when shipped), video_url (YouTube).

CRITICAL (LV0, pre-registered): count != #gold-clips in ~48% of counting items — a gold `clip` is an
evidence WINDOW, and instances WITHIN it need the VLM. So the oracle is NOT bracket-counting (# of clips);
within-span event RECOGNITION requires the perception engine (parser-trap check, see ledger_v.py). This
module only LOADS + parses + scopes + strata-flags; the VLM extraction is GPU and runs at LV-P01.

SCOPE (whole benchmark is the subset): Enumeration 858 + Counting 841 = 1699 over 150 videos. Never-happens
family is absent (9/1699 zero-answers) -> scoped out of the headline (LV0).
"""
from __future__ import annotations
import ast
import json
import re

from loong_common import norm_title as _norm  # REUSE: casefold+whitespace label normalization

# ── link-rot skiplist (FROZEN, LV0 oEmbed audit 2026-07-07): 2 removed (404) + 2 embed-restricted (401/403) ──
# yt-dlp may still recover the embed-restricted pair, but LV-P01 must SKIP these ids by default so a dead
# download never silently drops rows without accounting. Overridable at LV-P01 with --no-skiplist.
LINK_ROT_SKIPLIST = frozenset({"Aiem1w_TvaA", "CgvJqGxzRfE", "NfkaggRL52Y", "S8vPx-u9p_A"})

TASK_TYPES = ("Counting", "Enumeration")
# comma variants seen in enumeration gold (CJK fullwidth comma + ideographic + ASCII)
_COMMA_SPLIT = re.compile(r"[,，、;；]")


# ─────────────────────────── span parser: [H:MM:SS,H:MM:SS] -> seconds ───────────────────────────

def _hms_to_sec(t: str):
    """'H:MM:SS' / 'MM:SS' / 'SS' (optionally with a .frac) -> float seconds. Returns None if unparseable."""
    t = str(t).strip()
    if not t:
        return None
    parts = t.split(":")
    try:
        parts = [float(p) for p in parts]
    except ValueError:
        return None
    sec = 0.0
    for p in parts:                 # left-to-right, most-significant first (h, m, s)
        sec = sec * 60 + p
    return sec


def parse_span(s):
    """Parse ONE 'start,end' interval (optionally wrapped in [] and/or with H:MM:SS parts) -> (start,end)
    seconds, or None. Accepts '[0:00:12,0:00:45]', '0:00:12,0:00:45', '12,45', '[00:12, 00:45]'."""
    if s is None:
        return None
    if isinstance(s, (list, tuple)) and len(s) == 2:
        a, b = _hms_to_sec(s[0]), _hms_to_sec(s[1])
        return (a, b) if a is not None and b is not None else None
    txt = str(s).strip().strip("[]").strip()
    if "," not in txt:
        return None
    a_raw, b_raw = txt.split(",", 1)
    a, b = _hms_to_sec(a_raw), _hms_to_sec(b_raw)
    if a is None or b is None:
        return None
    return (a, b) if b >= a else (b, a)   # normalize order


_BRACKET_GROUP = re.compile(r"\[([^\[\]]+)\]")   # each [start,end] interval in a multi-clip string


def parse_clips(clips):
    """The `clips` field ships (LV0 audit) as ONE-OR-MORE '[H:MM:SS,H:MM:SS]' intervals separated by
    commas/newlines/whitespace (the DOMINANT EC-Bench form, e.g. '[0:03:19,0:03:23], [0:44:58,0:44:59]'),
    a stringified python list ('[[..],[..]]' / "['..','..']"), or an actual list of pairs. Return a list of
    (start,end) second tuples (dropping unparseable entries). Empty -> []."""
    if clips is None:
        return []
    if isinstance(clips, str):
        stripped = clips.strip()
        # stringified python list "[[..],[..]]" / "['..','..']" -> literal_eval then fall through to the loop
        if stripped.startswith("[[") or re.match(r"^\[\s*['\"]", stripped):
            try:
                clips = ast.literal_eval(stripped)
            except (ValueError, SyntaxError):
                clips = None
            if clips is None:
                return []
            # fall through to the list-handling loop below
        else:
            # one-or-more bracketed '[start,end]' intervals (the dominant form): extract each bracket group
            groups = _BRACKET_GROUP.findall(stripped)
            if groups:
                out = []
                for g in groups:
                    sp = parse_span(g)
                    if sp:
                        out.append(sp)
                return out
            # no bracket groups -> a bare 'start,end'
            one = parse_span(stripped)
            return [one] if one else []
    out = []
    for c in (clips if isinstance(clips, (list, tuple)) else [clips]):
        sp = parse_span(c)
        if sp:
            out.append(sp)
    return out


# ─────────────────────────── gold parsing (count int vs enum set) ───────────────────────────

def _split_items(ans):
    return [x for x in (_norm(p) for p in _COMMA_SPLIT.split(str(ans))) if x]


def parse_gold(row):
    """Judge-free structured gold for an EC-Bench row, keyed by task_type:
      Counting    -> {'kind':'count', 'n': <int>}
      Enumeration -> {'kind':'enum',  'items': frozenset(<normalized item labels>)}
    Raises ValueError on an unparseable/out-of-scope task_type or a non-integer count answer."""
    tt = str(row.get("task_type", "")).strip().capitalize()
    ans = row.get("answer")
    if tt == "Counting":
        n = _parse_int(ans)
        if n is None:
            raise ValueError(f"Counting answer not an integer: {ans!r}")
        return {"kind": "count", "n": n}
    if tt == "Enumeration":
        items = frozenset(_split_items(ans))
        if not items:
            raise ValueError(f"Enumeration answer parses to no items: {ans!r}")
        return {"kind": "enum", "items": items}
    raise ValueError(f"task_type {row.get('task_type')!r} out of LEDGER-V scope (expected Counting|Enumeration)")


def _parse_int(ans):
    if isinstance(ans, bool):
        return None
    if isinstance(ans, (int, float)):
        return int(ans)
    m = re.search(r"-?\d+", str(ans))
    return int(m.group()) if m else None


def gold_instance_count(gold):
    """Number of gold answer instances (for the sparse-event stratum + oracle record construction)."""
    return gold["n"] if gold["kind"] == "count" else len(gold["items"])


# ─────────────────────────── the FROZEN sparse-event stratum (<=2 instances/video) ───────────────────────────

SPARSE_MAX = 2   # LV0/Fable pre-registered: items whose gold answer has <=2 instances = the ledger-vs-A8 battleground


def is_sparse(gold):
    """The pre-registered ledger-vs-HPP(A8) stratum: gold answer has <=2 instances. Query-driven SEARCH
    structurally misses un-searched sparse events, so read-once EXHAUSTIVE coverage is worth a paper
    precisely here. (Reported SEPARATELY from the dense-count stratum — LV0 frozen meta.)"""
    return gold_instance_count(gold) <= SPARSE_MAX


# ─────────────────────────── loader (annotations -> scoped, strata-flagged rows) ───────────────────────────

def _parse_rows(raw):
    """Core: given a list of raw annotation dicts, attach parsed fields and scope/strata flags. Returns
    (rows, stats). Every drop is COUNTED (no silent caps). Rows in the link-rot skiplist are KEPT but flagged
    video_available=False so LV-P01 accounts for them explicitly."""
    rows, stats = [], {"n_total": 0, "n_in_scope": 0, "n_sparse": 0,
                       "by_task_type": {}, "by_question_type": {}, "by_video_type": {},
                       "dropped_unparseable": 0, "drop_reasons": {},
                       "n_skiplist_rows": 0, "skiplist_videos": set()}
    for r in raw:
        stats["n_total"] += 1
        _bump(stats["by_task_type"], r.get("task_type"))
        _bump(stats["by_question_type"], r.get("question_type"))
        _bump(stats["by_video_type"], r.get("video_type"))
        try:
            r["gold"] = parse_gold(r)
        except (ValueError, KeyError) as e:
            stats["dropped_unparseable"] += 1
            key = f"{r.get('task_type')}"
            stats["drop_reasons"].setdefault(key, str(e)[:90])
            continue
        r["spans"] = parse_clips(r.get("clips"))
        r["n_gold_clips"] = len(r["spans"])
        r["gold_instance_count"] = gold_instance_count(r["gold"])
        r["is_sparse"] = is_sparse(r["gold"])
        # count != #clips: a span is a WINDOW, not one-per-instance (LV0). Flag the multi-instance-per-span
        # items where a naive bracket-count would be WRONG (the parser-trap evidence, per-row).
        r["bracket_count_wrong"] = (r["gold"]["kind"] == "count"
                                    and r["n_gold_clips"] != r["gold"]["n"])
        vid = r.get("video_id")
        r["video_available"] = vid not in LINK_ROT_SKIPLIST
        if not r["video_available"]:
            stats["n_skiplist_rows"] += 1
            stats["skiplist_videos"].add(vid)
        r["is_in_scope"] = True                    # whole benchmark is enum+count = in scope (LV0)
        stats["n_in_scope"] += 1
        if r["is_sparse"]:
            stats["n_sparse"] += 1
        rows.append(r)
    stats["skiplist_videos"] = sorted(stats["skiplist_videos"])
    return rows, stats


def load_ecbench(path, task_types=TASK_TYPES, sparse_only=False, drop_unavailable=False):
    """Load EC-Bench annotations from a local .json (list) / .jsonl file. Filters to `task_types`
    (default both), optionally to the sparse stratum, optionally dropping link-rot-skiplisted videos.
    Returns (rows, stats). See _parse_rows for the per-row fields attached."""
    raw = _read_json_any(path)
    if task_types:
        want = {t.capitalize() for t in task_types}
        raw = [r for r in raw if str(r.get("task_type", "")).capitalize() in want]
    rows, stats = _parse_rows(raw)
    if sparse_only:
        rows = [r for r in rows if r["is_sparse"]]
    if drop_unavailable:
        before = len(rows)
        rows = [r for r in rows if r["video_available"]]
        stats["dropped_unavailable"] = before - len(rows)
    return rows, stats


def load_ecbench_hf(split="test", cache_dir=None):
    """Load from HF vai-org/EC-Bench via `datasets` (GPU/online box only; imported lazily so the CPU
    self-test never needs the network). Force IPv4 externally on fenhabbanis (IPv6 hangs). Returns
    (rows, stats)."""
    from datasets import load_dataset  # lazy: not imported on the CPU test path
    ds = load_dataset("vai-org/EC-Bench", split=split, cache_dir=cache_dir)
    return _parse_rows([dict(r) for r in ds])


# ─────────────────────────── YouTube self-download (GPU/online; honors the skiplist) ───────────────────────────

def ytdlp_command(video_id, video_url, out_dir, fmt="bestvideo[height<=480]+bestaudio/best"):
    """Return the yt-dlp argv to self-download ONE video (LV-P01 fetch step). Returns None for a skiplisted
    id so a dead link is never fetched. Kept as a pure command builder so it is CPU-testable; the actual
    subprocess call happens only in the LV-P01 fetch loop under --download."""
    if video_id in LINK_ROT_SKIPLIST:
        return None
    out_tmpl = f"{out_dir.rstrip('/')}/%(id)s.%(ext)s"
    return ["yt-dlp", "-f", fmt, "--merge-output-format", "mp4",
            "-o", out_tmpl, "--no-playlist", str(video_url)]


# ─────────────────────────── io helpers ───────────────────────────

def _read_json_any(path):
    with open(path, encoding="utf-8") as f:
        head = f.read(1)
        f.seek(0)
        if head == "[":
            data = json.load(f)
            return data if isinstance(data, list) else data.get("data", [])
        out = []
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out


def _bump(d, k):
    d[str(k)] = d.get(str(k), 0) + 1


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--ecbench", help="path to EC-Bench annotations .json/.jsonl")
    ap.add_argument("--hf", action="store_true", help="load from HF vai-org/EC-Bench (needs network + datasets)")
    ap.add_argument("--sparse-only", action="store_true")
    a = ap.parse_args()
    if a.hf:
        rows, stats = load_ecbench_hf()
    elif a.ecbench:
        rows, stats = load_ecbench(a.ecbench, sparse_only=a.sparse_only)
    else:
        ap.error("pass --ecbench <path> or --hf")
    print(json.dumps({k: v for k, v in stats.items()}, ensure_ascii=False, indent=2, default=list))
    for r in rows[:3]:
        print(r["task_type"], "->", r["gold"], "| spans", r["spans"], "| sparse", r["is_sparse"])
