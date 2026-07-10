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


def _records_from_text(text: str, row: dict, segment: Tuple, a: float) -> List[dict]:
    """Parse one model completion into ledger event records. Shared by the greedy make_extractor and the
    sample-k make_sampling_extractor so both parse IDENTICALLY (count rows -> COUNT_INSTANCE_LABEL records
    with a parsed/fallback timestamp; enum rows -> normalized label records). `a` is the segment start,
    used as the timestamp fallback when a line has no parseable seconds."""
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
        return _records_from_text(text, row, segment, a)

    return segment_extractor


# ─────────────────────────── CP-0 sample-k arm (GPU; wired but NOT run here) ───────────────────────────

def _run_qwen_sample(model, proc, images, prompt: str, k: int, temperature: float, top_p: float,
                     log: Optional[dict] = None) -> List[str]:
    """ONE batched sampling generate per segment: num_return_sequences=k, do_sample=True, in a SINGLE
    generate() call so the expensive visual prefill (12-48 frames) is shared across the k samples (config
    efficiency_note — a k-loop of separate generates is ~k*prefill and blows the ~4-6 GPU-h budget).
    Returns k decoded completion strings.

    (Nuance: HF `num_return_sequences=k` expands the batch to k identical prompts, so this is ONE batched
    kernel-parallel generate — not a KV-prefix-shared decode; that would need custom cache handling, out
    of scope for CP-0. The one-generate() form is exactly what the config mandates.)

    OOM FALLBACK: on CUDA OOM the batched call drops to a k-loop of num_return_sequences=1 generates
    (lower peak memory, higher wall) and logs it. Reproducibility: the caller seeds torch once at run
    start (config seed); per-sample determinism across resume is not guaranteed under sampling (accepted
    for a ceiling probe)."""
    import torch
    content = [{"type": "image", "image": im} for im in images] + [{"type": "text", "text": prompt}]
    messages = [{"role": "user", "content": content}]
    text = proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = proc(text=[text], images=images if images else None, return_tensors="pt").to(model.device)
    plen = inputs["input_ids"].shape[1]
    gen_kwargs = dict(max_new_tokens=MAX_NEW, do_sample=True, temperature=temperature, top_p=top_p)
    try:
        with torch.no_grad():
            out = model.generate(**inputs, num_return_sequences=k, **gen_kwargs)
        # out: (k, plen+gen). The single prompt is expanded to k identical rows, so all share plen.
        return [proc.decode(out[i][plen:], skip_special_tokens=True).strip() for i in range(out.shape[0])]
    except Exception as e:  # noqa: BLE001 — only OOM is swallowed; everything else re-raises below
        oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
        is_oom = (oom_cls is not None and isinstance(e, oom_cls)) or "out of memory" in str(e).lower()
        if not is_oom:
            raise
        if log is not None:
            log["oom_fallback_segments"] = log.get("oom_fallback_segments", 0) + 1
        print(f"[cp0] WARN: batched k={k} sampling OOM; falling back to a k-loop for this segment", flush=True)
        torch.cuda.empty_cache()
        outs = []
        for _ in range(k):
            with torch.no_grad():
                o = model.generate(**inputs, num_return_sequences=1, **gen_kwargs)
            outs.append(proc.decode(o[0][plen:], skip_special_tokens=True).strip())
        return outs


def make_sampling_extractor(model, proc, family: str, max_frames: int, use_audio: bool,
                            k: int, temperature: float, top_p: float, log: Optional[dict] = None):
    """CP-0 sample-k extractor (Qwen only), mirroring make_extractor's download/decode/audio plumbing but
    returning, PER SEGMENT, a LIST OF k record-lists — one parsed record-list per returned sample sequence
    (each record keeps event/t/span exactly as make_extractor builds them). Uses ONE batched generate
    (`_run_qwen_sample`; OOM -> k-loop). Prompt is PROMPT_STANDARD_COUNT verbatim (config MF-6; NOT enum-
    first). Not run here — importable/gated; the orchestrator runs it on GPU via cp0_run.py.

    A dead/empty segment returns k empty lists so downstream clustering sees a consistent k-wide shape."""
    if family != "qwen":
        raise ValueError(f"CP-0 sampling extractor is Qwen-only (config base_model); got family={family!r}")

    def segment_extractor(row: dict, segment: Tuple) -> List[List[dict]]:
        empty = [[] for _ in range(k)]
        a, b = segment
        vid = LG.youtube_id(row.get("video_url"))
        if a is None or vid is None:
            return empty
        # Per-video dead-skip shared via `log` (one dead video costs one timeout, not one-per-span).
        if log is not None and vid in log.get("dead_videos", set()):
            return empty
        path = LG.download_section(vid, row.get("video_url"), a, b, tag="_probe")
        if not path:
            if log is not None:
                log.setdefault("download_fail", []).append((vid, a, b))
                log.setdefault("dead_videos", set()).add(vid)
            return empty
        if log is not None:
            log.setdefault("download_ok", []).append((vid, a, b))
        frames = LG.decode_frames(path, max_frames)
        if not frames:
            return empty
        audio_txt = _extract_audio_text(path) if use_audio else ""
        prompt = _prompt_for("standard", a, b, row.get("question", ""), audio_txt)
        texts = _run_qwen_sample(model, proc, frames, prompt, k, temperature, top_p, log=log)
        return [_records_from_text(t, row, segment, a) for t in texts]

    return segment_extractor


def build_cp0_extractors(arms: Dict[str, dict], base_model: str, k: int, temperature: float,
                         top_p: float, log: Optional[dict] = None) -> Dict[str, Callable]:
    """Load the frozen Qwen base ONCE and build one sample-k extractor per CP-0 arm (both arms share the
    same model; only frames/audio differ). GPU only; called lazily by cp0_run.py under --run. `arms` maps
    arm_id -> {"frames": int, "audio": bool} (from the CP-0 config arms_run_both_kill_on_max)."""
    model, proc = load_qwen(base_model)
    out: Dict[str, Callable] = {}
    for arm_id, acfg in arms.items():
        out[arm_id] = make_sampling_extractor(
            model, proc, "qwen", int(acfg["frames"]), bool(acfg.get("audio", False)),
            int(k), float(temperature), float(top_p), log=log)
    return out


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
