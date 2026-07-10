"""MM-D1-PROBE GPU wiring — Qwen2.5-VL-7B + InternVL3.5-8B extractors, 12 vs 48-frame+audio cells.

Imported lazily from countledger_probe.build_real_extractors so CPU --selftest never touches torch.
Reuses ledger_v_gpu section-download + pyav frame decode (IPv4, ~50 KB/s section-only discipline).
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import Callable, Dict, List, Optional, Tuple

import countledger_probe as P
import ecbench_data as ED
import ledger_v as L
import ledger_v_gpu as LG
from loong_common import norm_title as _norm

ML_BIN = os.path.dirname(sys.executable)
YTDLP = os.path.join(ML_BIN, "yt-dlp")
NODE = os.path.join(ML_BIN, "node")
MAX_NEW = int(os.environ.get("COUNTLEDGER_PROBE_MAX_NEW", "256"))


def _extract_audio_text(path: str) -> str:
    """Cheap section ASR for the 48-frame+audio cells (whisper if installed, else empty)."""
    try:
        import whisper
        model = whisper.load_model(os.environ.get("COUNTLEDGER_WHISPER", "tiny"))
        result = model.transcribe(path, fp16=False)
        return (result.get("text") or "").strip()[:2000]
    except Exception:
        return ""


def load_qwen(model_id: str):
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_id, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    proc = AutoProcessor.from_pretrained(model_id)
    model.eval()
    return model, proc


def load_internvl(model_id: str):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", trust_remote_code=True)
    proc = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model.eval()
    return model, proc


def _run_qwen(model, proc, images, prompt: str) -> str:
    import torch
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images if images else None, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return proc.decode(gen, skip_special_tokens=True).strip()


def _run_internvl(model, proc, images, prompt: str) -> str:
    import torch
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
    gen = out[0][inputs["input_ids"].shape[1]:]
    return proc.decode(gen, skip_special_tokens=True).strip()


def _parse_lines(text: str) -> List[str]:
    lines = []
    for ln in (text or "").splitlines():
        ln = ln.strip().lstrip("-*0123456789. )").strip()
        if not ln or ln.upper() == "NONE":
            continue
        if re.match(r"^(here|in this|the following|based on|looking|step\s*\d)", ln.lower()):
            continue
        lines.append(ln)
    return lines


def _prompt_for(style: str, a: float, b: float, q: str, audio_note: str = "") -> str:
    base = (P.PROMPT_ENUM_FIRST_COUNT if style == "enum_first" else P.PROMPT_STANDARD_COUNT)
    txt = base.format(a=a, b=b, q=q)
    if audio_note:
        txt += f"\n\nAudio transcript for this segment (ASR):\n{audio_note}"
    return txt


def make_extractor(model, proc, family: str, max_frames: int, use_audio: bool,
                   prompt_style: str = "standard", log: Optional[dict] = None):
    run_fn = _run_qwen if family == "qwen" else _run_internvl

    def segment_extractor(row: dict, segment: Tuple) -> List[dict]:
        a, b = segment
        vid = LG.youtube_id(row.get("video_url"))
        if a is None or vid is None:
            return []
        # Per-video dead-skip: once a video hard-fails a download, skip its remaining spans this run
        # (shared across all cells via `log`) so one dead video costs one timeout, not one-per-span.
        if log is not None and vid in log.get("dead_videos", set()):
            return []
        path = LG.download_section(vid, row.get("video_url"), a, b, tag="_probe")
        if not path:
            if log is not None:
                log.setdefault("download_fail", []).append((vid, a, b))
                log.setdefault("dead_videos", set()).add(vid)
            return []
        if log is not None:
            log.setdefault("download_ok", []).append((vid, a, b))
        frames = LG.decode_frames(path, max_frames)
        if not frames:
            return []
        audio_txt = _extract_audio_text(path) if use_audio else ""
        prompt = _prompt_for(prompt_style, a, b, row.get("question", ""), audio_txt)
        text = run_fn(model, proc, frames, prompt)
        recs = []
        for ln in _parse_lines(text):
            if row["gold"]["kind"] != "count":
                lab = _norm(ln.split("|")[0])
                if lab:
                    recs.append({"segment": segment, "event": lab, "t": a, "span": ln[:120]})
                continue
            desc, _, ts = ln.partition("|")
            t = ED._hms_to_sec(ts.strip()) if ":" in ts else None
            try:
                t = float(re.search(r"[\d.]+", ts).group()) if t is None and ts.strip() else t
            except Exception:
                t = None
            recs.append({"segment": segment, "event": L.COUNT_INSTANCE_LABEL,
                         "t": (a if t is None else t), "span": desc.strip()[:120]})
        return recs

    return segment_extractor


def build_probe_extractors(cells: Optional[List[str]] = None,
                           log: Optional[dict] = None) -> Dict[str, Callable]:
    """Load models once per family and return segment_extractor callables per probe cell."""
    want = set(cells) if cells else set(P.PROBE_CELLS_2X2) | {P.ENUM_FIRST_ARM["cell_id"]}
    cache: Dict[str, Tuple] = {}

    def _get(model_id: str, family: str):
        key = model_id
        if key not in cache:
            cache[key] = load_qwen(model_id) if family == "qwen" else load_internvl(model_id)
        return cache[key]

    all_cfgs = dict(P.PROBE_CELLS_2X2)
    all_cfgs[P.ENUM_FIRST_ARM["cell_id"]] = P.ENUM_FIRST_ARM
    out: Dict[str, Callable] = {}
    for cid, cfg in all_cfgs.items():
        if cid not in want:
            continue
        model, proc = _get(cfg["model_id"], cfg["model_family"])
        out[cid] = make_extractor(
            model, proc, cfg["model_family"], cfg["frames"], cfg.get("audio", False),
            prompt_style=cfg.get("prompt_style", "standard"), log=log)
    return out
