"""LEDGER-V GPU wiring (LV-P01) — the real per-segment event extractor (Qwen2.5-VL-7B) + the A5 thinking-VLM
eater (Qwen3-VL-8B), plus the YouTube section-download + frame-decode plumbing. Imported lazily by
ledger_v.build_real_arms so the CPU self-test never touches torch / yt-dlp / ffmpeg.

Constraints honored on fenhabbanis (2026-07-07):
  - Force IPv4 (broken IPv6): the caller installs the AF_INET shim; yt-dlp gets --force-ipv4.
  - yt-dlp needs ffmpeg + a modern JS runtime (node>=20) both in the ml env bin -> passed explicitly.
  - Sustained YouTube bandwidth on this box is ~50 KB/s, so downloads are SECTION-ONLY:
      * segment_extractor: downloads ONLY the gold [start,end] window (P1b is gold-span-restricted).
      * vlm_thinking (A5 eater): downloads K short uniform clips across the whole video = a faithful,
        bandwidth-feasible "uniform frame sampling" (1 frame per uniform timestamp).
  - Link-rot skiplist honored by YouTube id parsed from video_url (the dataset's video_id is an integer).

The extractor emits ledger event records {segment,event,t,span}. For COUNTING every instance uses
ledger_v.COUNT_INSTANCE_LABEL (count is over #records; P1b precision/recall = count-cardinality match). For
ENUMERATION the record's event is the normalized distinct type label (ENUMERATE dedups).
"""
from __future__ import annotations
import os
import re
import subprocess
import sys

import ecbench_data as ED
import ledger_v as L
from loong_common import norm_title as _norm

ML_BIN = os.path.dirname(sys.executable)                      # .../envs/ml/bin
YTDLP = os.path.join(ML_BIN, "yt-dlp")
FFMPEG_DIR = ML_BIN
NODE = os.path.join(ML_BIN, "node")
VID_CACHE = os.environ.get("LEDGER_V_VID_CACHE",
                           "/tmp/claude-1000/-home-andbu-Documents-autoresearch/"
                           "d794f48e-137b-4354-b73e-e8b4155cbab8/scratchpad/vids")
HEIGHT = int(os.environ.get("LEDGER_V_HEIGHT", "360"))        # <=360p keeps section downloads small
MAX_SPAN_FRAMES = int(os.environ.get("LEDGER_V_SPAN_FRAMES", "12"))
EATER_CLIPS = int(os.environ.get("LEDGER_V_EATER_CLIPS", "24"))   # uniform samples across the whole video
MAX_NEW = int(os.environ.get("LEDGER_V_MAX_NEW", "256"))


# ─────────────────────────── youtube id + downloads (section-only) ───────────────────────────

def youtube_id(url):
    m = re.search(r"(?:v=|youtu\.be/|/shorts/)([A-Za-z0-9_-]{11})", str(url or ""))
    return m.group(1) if m else None


def _fmt_ts(sec):
    sec = max(0.0, float(sec)); h = int(sec // 3600); m = int((sec % 3600) // 60); s = sec - 3600 * h - 60 * m
    return f"{h}:{m:02d}:{s:06.3f}"


def download_section(vid, url, start, end, tag=""):
    """Download ONE [start,end] window (<=HEIGHT p) to the cache. Returns a local mp4 path or None
    (skiplisted / failed). Cached by (vid,start,end)."""
    if vid in ED.LINK_ROT_SKIPLIST or vid is None:
        return None
    os.makedirs(VID_CACHE, exist_ok=True)
    out = os.path.join(VID_CACHE, f"{vid}_{int(start)}_{int(end)}{tag}.mp4")
    if os.path.exists(out) and os.path.getsize(out) > 1024:
        return out
    section = f"*{_fmt_ts(start)}-{_fmt_ts(end)}"
    cmd = [YTDLP, "--force-ipv4", "--ffmpeg-location", FFMPEG_DIR, "--js-runtimes", f"node:{NODE}",
           "-f", f"bestvideo[height<={HEIGHT}]+bestaudio/best/best[height<={HEIGHT}]",
           "--download-sections", section, "--merge-output-format", "mp4",
           "-o", out.replace(".mp4", ".%(ext)s"), "--no-playlist", "-q", "--no-warnings", str(url)]
    # googlevideo CDN throws transient 503s on range requests; a retry usually lands a healthy node.
    # Timeout/retries are env-tunable so a long detached run can fail fast on dead links instead of
    # burning the full 600s x 3 per unreachable span (LEDGER_V_DL_TIMEOUT / LEDGER_V_DL_RETRIES).
    timeout = int(os.environ.get("LEDGER_V_DL_TIMEOUT", "600"))
    retries = max(1, int(os.environ.get("LEDGER_V_DL_RETRIES", "3")))
    for attempt in range(retries):
        try:
            subprocess.run(cmd, timeout=timeout, check=True,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            if attempt < retries - 1:
                import time
                time.sleep(3)
                continue
            return None
        if os.path.exists(out) and os.path.getsize(out) > 1024:
            return out
        if attempt < retries - 1:
            import time
            time.sleep(3)
    return out if os.path.exists(out) and os.path.getsize(out) > 1024 else None


def video_duration(url):
    """Cheap metadata-only duration (sec) via yt-dlp --print, or None."""
    cmd = [YTDLP, "--force-ipv4", "--js-runtimes", f"node:{NODE}", "--skip-download",
           "--no-warnings", "-O", "%(duration)s", str(url)]
    try:
        out = subprocess.run(cmd, timeout=120, check=True, capture_output=True, text=True).stdout.strip()
        return float(out.splitlines()[0]) if out else None
    except Exception:
        return None


# ─────────────────────────── frame decode (pyav) ───────────────────────────

def decode_frames(path, max_frames):
    """Uniformly sample up to max_frames PIL images from a clip (pyav; decord not installed). Empty on error."""
    import av
    from PIL import Image
    try:
        container = av.open(path)
        stream = container.streams.video[0]
        total = stream.frames or 0
        frames = []
        if total and total > 0:
            idxs = set(int(round(i * (total - 1) / max(1, max_frames - 1))) for i in range(max_frames))
            for i, frame in enumerate(container.decode(stream)):
                if i in idxs:
                    frames.append(Image.fromarray(frame.to_ndarray(format="rgb24")))
                if len(frames) >= max_frames:
                    break
        else:  # no frame count -> decode all, then subsample
            allf = [Image.fromarray(f.to_ndarray(format="rgb24")) for f in container.decode(stream)]
            if allf:
                step = max(1, len(allf) // max_frames)
                frames = allf[::step][:max_frames]
        container.close()
        return frames
    except Exception:
        return []


# ─────────────────────────── model loading ───────────────────────────

def load_extractor(model_id):
    import torch
    from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    proc = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, proc


def load_eater(model_id):
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    proc = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, proc


def _run_vlm(model, proc, images, prompt):
    """Single-turn multi-image generation. Returns decoded text (assistant turn only)."""
    import torch
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images if images else None, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return proc.decode(gen, skip_special_tokens=True).strip()


# ─────────────────────────── prompts + parsing ───────────────────────────

_EXTRACT_COUNT = (
    "These frames were sampled from a video segment ({a:.0f}s-{b:.0f}s of a longer video).\n"
    "Question about the FULL video: \"{q}\"\n"
    "Looking ONLY at THIS segment, list every distinct occurrence of exactly what the question asks to "
    "count. Output one line per occurrence in the form: DESCRIPTION | approx_seconds\n"
    "If NONE occur in this segment, output exactly: NONE")

_EXTRACT_ENUM = (
    "These frames were sampled from a video segment ({a:.0f}s-{b:.0f}s of a longer video).\n"
    "Question about the FULL video: \"{q}\"\n"
    "Looking ONLY at THIS segment, list each DISTINCT item/type that answers the question and is visible "
    "here. Output one short label per line. If NONE are present, output exactly: NONE")

_EATER_COUNT = (
    "These {k} frames are uniformly sampled across an entire long video, in time order.\n"
    "Question: \"{q}\"\n"
    "Think step by step: first enumerate every instance you can identify (with its approximate frame), "
    "then count them. Finish with a final line exactly: ANSWER: <integer>")

_EATER_ENUM = (
    "These {k} frames are uniformly sampled across an entire long video, in time order.\n"
    "Question: \"{q}\"\n"
    "Think step by step: enumerate every distinct item/type that answers the question. "
    "Finish with a final line exactly: ANSWER: item1, item2, item3")


def _parse_lines(text):
    lines = []
    for ln in (text or "").splitlines():
        ln = ln.strip().lstrip("-*0123456789. )").strip()
        if not ln or ln.upper() == "NONE":
            continue
        if re.match(r"^(here|in this|the following|based on|looking)", ln.lower()):
            continue
        lines.append(ln)
    return lines


def _final_answer(text):
    m = re.search(r"ANSWER\s*:\s*(.+)", text or "", re.IGNORECASE | re.DOTALL)
    return m.group(1).strip() if m else (text or "").strip()


# ─────────────────────────── the two injected arms ───────────────────────────

def make_segment_extractor(model, proc, log=None):
    def segment_extractor(row, segment):
        a, b = segment
        vid = youtube_id(row.get("video_url"))
        if a is None or vid is None:
            return []
        path = download_section(vid, row.get("video_url"), a, b, tag="_p1b")
        if not path:
            if log is not None:
                log.setdefault("download_fail", []).append((vid, a, b))
            return []
        frames = decode_frames(path, MAX_SPAN_FRAMES)
        if not frames:
            return []
        kind = row["gold"]["kind"]
        q = row.get("question", "")
        prompt = (_EXTRACT_COUNT if kind == "count" else _EXTRACT_ENUM).format(a=a, b=b, q=q)
        text = _run_vlm(model, proc, frames, prompt)
        recs = []
        for ln in _parse_lines(text):
            if kind == "count":
                desc, _, ts = ln.partition("|")
                t = ED._hms_to_sec(ts.strip()) if ":" in ts else None
                try:
                    t = float(re.search(r"[\d.]+", ts).group()) if t is None and ts.strip() else t
                except Exception:
                    t = None
                recs.append({"segment": segment, "event": L.COUNT_INSTANCE_LABEL,
                             "t": (a if t is None else t), "span": desc.strip()[:120]})
            else:
                lab = _norm(ln.split("|")[0])
                if lab:
                    recs.append({"segment": segment, "event": lab, "t": a, "span": ln[:120]})
        return recs
    return segment_extractor


def make_vlm_thinking(model, proc, log=None):
    _dur_cache = {}
    _frame_cache = {}

    def vlm_thinking(row):
        vid = youtube_id(row.get("video_url"))
        url = row.get("video_url")
        if vid is None or vid in ED.LINK_ROT_SKIPLIST:
            return {"kind": row["gold"]["kind"], "n": 0} if row["gold"]["kind"] == "count" else "NONE"
        if vid not in _frame_cache:
            dur = _dur_cache.get(vid) or video_duration(url)
            _dur_cache[vid] = dur
            frames = []
            if dur and dur > 0:
                ts = [dur * (i + 0.5) / EATER_CLIPS for i in range(EATER_CLIPS)]
                for t in ts:
                    p = download_section(vid, url, t, t + 1.2, tag="_eater")
                    if p:
                        fs = decode_frames(p, 1)
                        if fs:
                            frames.append(fs[0])
            _frame_cache[vid] = frames
            if log is not None:
                log.setdefault("eater_frames", {})[vid] = len(frames)
        frames = _frame_cache[vid]
        if not frames:
            return {"kind": row["gold"]["kind"], "n": 0} if row["gold"]["kind"] == "count" else "NONE"
        kind = row["gold"]["kind"]
        prompt = (_EATER_COUNT if kind == "count" else _EATER_ENUM).format(k=len(frames), q=row.get("question", ""))
        text = _run_vlm(model, proc, frames, prompt)
        return _final_answer(text)
    return vlm_thinking


def build_real_arms(extract_id, eater_id, log=None):
    """Load both VLMs and return (segment_extractor, vlm_thinking). Called from ledger_v.build_real_arms."""
    ex_model, ex_proc = load_extractor(extract_id)
    ea_model, ea_proc = load_eater(eater_id)
    return make_segment_extractor(ex_model, ex_proc, log), make_vlm_thinking(ea_model, ea_proc, log)
