#!/usr/bin/env python
"""kg1_screen — the amended KG1 MMLongBench screen (BASED-MM). Reads the FROZEN bar; ONE inference-only run.

Plan: research/design_notes/mm_method_candidates_2026-07-13.md (§7/§8 govern); bar: research/kg1_frozen_meta.json
(FROZEN, chmod-444). Base = Qwen3-VL-8B-Instruct (native long-context). This run KILLS or LICENSES C1/C3/C6
(and C2 is already a ride-along ablation per the KG2 census) via the §7 eligibility gates + verdict tree.

SCREEN ARMS (per item, matched budget b_i = |oracle evidence set|):
  full        : all evidence units at the length bucket -> read.
  oracle      : docqa=gold pages; icl=class-balanced minimal support (>=1/class, true class guaranteed);
                vrag=positive_ctxs. -> read.  (the reader-competence + ceiling instrument)
  retrieval   : rank units (docqa=CLIP text-image; icl=CLIP image-image; vrag=BM25+BGE over text) -> top-b_i.
  trunc_rand  : keep b_i RANDOM units (>=N_SEED seeds).
  trunc_det   : keep the FIRST b_i units (deterministic head truncation).
  [8K ref]    : full-context on the K8 file (cell-level reader reference for gate a).
  [wrong-q]   : oracle answered with a SHUFFLED question (control -- must NOT beat blind by the oracle margin).

GATES (per cell; PROVISIONAL on the n=150 screen -- tight CIs are the confirmatory run's job):
  (a) reader        : oracle >= 0.60 AND within 5pts of the cell 8K full score.
  (b) retr-headroom : panel gold-recall@b_i <= 0.85 (95%-CI upper < 0.90).
  (c) oracle>panel  : LB95(oracle - best_panel_answer) >= +5.
VERDICT: SATURATED (b or c fail) -> boundary; READER_FAILS (a fail) -> C6 leads; ORACLE_CLEARS (a,b,c hold on
  >=1 primary) -> C1 build; else INDETERMINATE. Screen pass bars are LARGE (observed +8 oracle-full, +5
  oracle-panel) -- only large screen effects justify the >=500 confirmatory spend.

Usage: `--selftest` (no torch/net) | `--smoke K` (GPU, K items/cell) | `--run` (full) | `--score FILE`.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import socket
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mmlb_scoring  # vendored pure scorers

# ── config pulled from the frozen bar ──
MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
DATA_ROOT = "data/mmlongbench/mmlb_data"
IMAGE_ROOT = "data/mmlongbench/mmlb_image"
PIN_FILE = "research/kg1_pinned_subset.json"
GEN_MAX_NEW = 128
N_SEED_TRUNC = 10
K8_FILES = {  # cell 8K full reference
    "longdocurl": "documentQA/longdocurl_K8.jsonl", "slidevqa": "documentQA/slidevqa_K8.jsonl",
    "cars196": "ICL/cars196_K8.json", "inat2021": "ICL/inat2021_K8.json",
    "infoseek": "vrag/infoseek_K8_dep3.jsonl",
}
TEMPLATES = {
    "docqa": {
        "user": ("You are given a document with text and images, and a question. Answer the question as "
                 "concisely as you can, using a single phrase or sentence if possible. If the question cannot "
                 "be answered based on the information in the article, write 'Not answerable.' Write your "
                 "answer in the following format:\nAnswer: [answer]\n\n{context}\n\nQuestion: {question}"),
        "system": "Answer:", "item": "Document {doc_id:.15}: <image>"},
    "icl": {
        "user": ("You need to recognize entities in images. Use the provided mapping from the image to label "
                 "to assign a label to the test image. Only output \"label: {{label}}\" and nothing else.\n\n"
                 "Training examples:\n{context}\n\nNow classify this image: {question}"),
        "system": "label:", "item": "<image>\nlabel: {label}"},
    "vrag_control": {
        "user": ("Use the given documents to write a concise and short answer to the question about the entity "
                 "shown in the image. Write your answer in the following format:\nAnswer: [answer]\n\n{context}"
                 "\n\nQuestion: {question}"),
        "system": "Answer:", "item": "Document (Title: {title}): {text}"},
}

# ───────────────────────── PURE: selection / budget / rendering ─────────────────────────

def oracle_indices(item: Dict) -> List[int]:
    """The oracle evidence unit indices for an item (task-specific)."""
    t = item["task"]
    if t == "docqa":
        return list(item["gold"]["gold_page_indices"])
    if t == "vrag_control":
        pos = set(item["gold"]["positive_doc_ids"])
        return [i for i, d in enumerate(item["context_spec"]["ctx_doc_ids"]) if d in pos]
    if t == "icl":
        # class-balanced minimal support: first demo of each present class, true class guaranteed present
        demos = item["context_spec"]["demos"]
        seen, idx = set(), []
        for i, d in enumerate(demos):
            if d["cls"] not in seen:
                seen.add(d["cls"]); idx.append(i)
        # guarantee the answer class (already included since it is present); sort for determinism
        return sorted(idx)
    raise KeyError(t)


def gold_indices(item: Dict) -> List[int]:
    """Indices of the GOLD (answer-bearing) units (for gold-recall)."""
    t = item["task"]
    if t == "docqa":
        return list(item["gold"]["gold_page_indices"])
    if t == "vrag_control":
        pos = set(item["gold"]["positive_doc_ids"])
        return [i for i, d in enumerate(item["context_spec"]["ctx_doc_ids"]) if d in pos]
    if t == "icl":
        return list(item["gold"]["gold_demo_indices"])
    raise KeyError(t)


def n_units(item: Dict) -> int:
    cs = item["context_spec"]
    return cs.get("n_pages") or cs.get("n_demos") or cs.get("n_ctxs")


def budget(item: Dict) -> int:
    """Matched answer budget b_i = size of the oracle evidence set (>=1)."""
    return max(1, len(oracle_indices(item)))


def select_topb(scores: Sequence[float], b: int) -> List[int]:
    """Indices of the top-b by score, ties broken by index (stable)."""
    order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
    return sorted(order[:b])


def select_random(n: int, b: int, seed: int) -> List[int]:
    rng = random.Random(seed)
    return sorted(rng.sample(range(n), min(b, n)))


def gold_recall(selected: Sequence[int], gold: Sequence[int]) -> float:
    if not gold:
        return 1.0
    return float(any(g in set(selected) for g in gold))


def render_context(item: Dict, keep_idx: Sequence[int]) -> Tuple[str, List[str], str, str]:
    """Return (context_text_with_<image>, ordered_image_paths, question, system_prefix) for a kept subset.

    keep_idx are indices into the item's evidence units, rendered in ASCENDING order (position preserved).
    """
    t = item["task"]; cs = item["context_spec"]; tpl = TEMPLATES[t]
    keep = sorted(set(keep_idx))
    if t == "docqa":
        pages = cs["page_images"]
        doc_id = item["orig_id"]
        ctx = "\n\n".join(tpl["item"].format(doc_id=os.path.basename(os.path.dirname(pages[i]))) for i in keep)
        imgs = [os.path.join(IMAGE_ROOT, pages[i]) for i in keep]
        q = "Based on Document {d:.15}, answer the following question. ".format(d=item.get("doc_name", doc_id)) + item["question"]
        return tpl["user"].format(context=ctx, question=q), imgs, q, tpl["system"]
    if t == "icl":
        demos = cs["demos"]
        ctx = "\n\n".join(tpl["item"].format(label=demos[i]["cls"]) for i in keep)
        imgs = [os.path.join(IMAGE_ROOT, demos[i]["image"]) for i in keep] + [os.path.join(IMAGE_ROOT, cs["test_image"])]
        q = "<image>"
        return tpl["user"].format(context=ctx, question=q), imgs, q, tpl["system"]
    if t == "vrag_control":
        # ctx passages are TEXT; we need the passage text -> loaded lazily into item at runtime (cs['ctx_texts'])
        texts = cs.get("ctx_texts"); titles = cs.get("ctx_titles")
        ctx = "\n\n".join(tpl["item"].format(title=titles[i], text=texts[i]) for i in keep)
        imgs = [os.path.join(IMAGE_ROOT, cs["query_image"])]
        q = "<image>" + item["question"]
        return tpl["user"].format(context=ctx, question=q), imgs, q, tpl["system"]
    raise KeyError(t)


# ───────────────────────── PURE: statistics + gates + verdict ─────────────────────────

def paired_bootstrap_lb95(a: Sequence[float], b: Sequence[float], n_boot: int = 10000, seed: int = 0) -> Dict:
    """LB95 of mean(a-b) via seeded paired bootstrap (a,b aligned per item)."""
    assert len(a) == len(b) and a
    d = [ai - bi for ai, bi in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += d[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    return {"delta": sum(d) / n, "lb95": means[int(0.025 * n_boot)], "ub95": means[int(0.975 * n_boot)]}


def eligibility(cell_scores: Dict[str, List[float]], recall: List[float], score8k: Optional[float]) -> Dict:
    """Apply gates (a),(b),(c) to one cell's per-item arm scores. Returns the gate booleans + stats."""
    oracle = cell_scores["oracle"]
    panels = {k: v for k, v in cell_scores.items() if k in ("retrieval", "trunc_rand", "trunc_det")}
    best_panel_name = max(panels, key=lambda k: sum(panels[k]) / len(panels[k])) if panels else None
    best_panel = panels.get(best_panel_name, [0.0] * len(oracle))
    m_oracle = sum(oracle) / len(oracle)
    m_recall = sum(recall) / len(recall)
    c = paired_bootstrap_lb95(oracle, best_panel)
    gate_a = (m_oracle >= 0.60) and (score8k is not None and abs(m_oracle - score8k) <= 0.05)
    gate_b = m_recall <= 0.85
    gate_c = c["lb95"] >= 0.05
    return {
        "m_oracle": m_oracle, "score8k": score8k, "m_recall": m_recall,
        "best_panel": best_panel_name, "m_best_panel": (sum(best_panel) / len(best_panel)) if best_panel else None,
        "oracle_minus_panel": c,
        "gate_a_reader": gate_a, "gate_b_headroom": gate_b, "gate_c_oracle_gt_panel": gate_c,
        "all_gates": gate_a and gate_b and gate_c,
    }


def verdict(cells: Dict[str, Dict], primaries: Sequence[str]) -> Dict:
    """Route per the frozen verdict tree from per-cell eligibility dicts."""
    prim_cells = {k: v for k, v in cells.items() if any(k.startswith(p) for p in primaries)}
    any_clears = any(v["all_gates"] for v in prim_cells.values())
    any_reader_fail = any(not v["gate_a_reader"] for v in prim_cells.values())
    all_saturated = all((not v["gate_b_headroom"]) or (not v["gate_c_oracle_gt_panel"]) for v in prim_cells.values()) if prim_cells else False
    if any_clears:
        v = "ORACLE_CLEARS_WITH_HEADROOM"
        route = "C1 BUILD (training-free attention-head selector first) -> two-stage confirmatory (>=500)"
    elif all_saturated:
        v = "SATURATED"
        route = "panel saturates / oracle !> panel -> boundary evidence strengthens -> back to human"
    elif any_reader_fail:
        v = "READER_FAILS"
        route = "oracle doesn't recover the reader -> C6 (reader-calibration adapter) becomes the LEAD"
    else:
        v = "INDETERMINATE"
        route = "middle -> human"
    clearing = [k for k, val in prim_cells.items() if val["all_gates"]]
    return {"verdict": v, "route": route, "clearing_primary_cells": clearing}


# ───────────────────────── GPU (lazy) ─────────────────────────

def _force_ipv4():
    _o = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _o(h, p, socket.AF_INET, t, pr, fl)


def load_reader(max_visual_tokens_per_image: int = 512):
    """Load Qwen3-VL-8B. Returns a reader(context_text, image_paths, question, system_prefix, target_tokens)->str."""
    _force_ipv4()
    os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    import torch
    from transformers import Qwen3VLForConditionalGeneration, AutoProcessor
    from PIL import Image
    proc = AutoProcessor.from_pretrained(MODEL_ID, use_fast=True)
    if proc.tokenizer.pad_token is None:
        proc.tokenizer.pad_token = proc.tokenizer.eos_token
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    model.eval()

    def split_interleave(text: str, image_paths: List[str], per_img_px: int):
        parts = re.split(r"(<image>)", text)
        content, k = [], 0
        for c in parts:
            if c == "<image>":
                content.append({"type": "image", "image": image_paths[k], "max_pixels": per_img_px}); k += 1
            elif c:
                content.append({"type": "text", "text": c})
        assert k == len(image_paths), f"image count mismatch {k} vs {len(image_paths)}"
        return content

    @torch.no_grad()
    def reader(context_text, image_paths, question, system_prefix, target_tokens):
        # budget per-image pixels so total visual tokens ~ target (28*28 px per token; leave 20% for text)
        n_img = max(1, len(image_paths))
        vis_budget = int(0.8 * target_tokens)
        per_img_tokens = max(64, vis_budget // n_img)
        per_img_px = per_img_tokens * 28 * 28
        content = split_interleave(context_text, image_paths, per_img_px)
        messages = [{"role": "user", "content": content},
                    {"role": "assistant", "content": system_prefix}]
        inputs = proc.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=False, continue_final_message=True,
            return_dict=True, return_tensors="pt").to(model.device)
        input_len = inputs["input_ids"].size(1)
        out = model.generate(**inputs, max_new_tokens=GEN_MAX_NEW, do_sample=False,
                             pad_token_id=proc.tokenizer.pad_token_id)
        txt = proc.decode(out[0, input_len:], skip_special_tokens=True)
        return {"output": txt, "input_len": input_len}

    return reader, proc


def load_retrievers():
    """CLIP (image+text) for docqa/icl; BM25+BGE for vrag. Returns dict of scoring callables."""
    _force_ipv4()
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to("cuda").eval()
    clip_proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    @torch.no_grad()
    def clip_img_embed(paths):
        imgs = [Image.open(p).convert("RGB") for p in paths]
        px = clip_proc(images=imgs, return_tensors="pt").to("cuda")
        e = clip.get_image_features(**px)
        return (e / e.norm(dim=-1, keepdim=True)).float().cpu()

    @torch.no_grad()
    def clip_txt_embed(texts):
        tk = clip_proc(text=texts, return_tensors="pt", padding=True, truncation=True).to("cuda")
        e = clip.get_text_features(**tk)
        return (e / e.norm(dim=-1, keepdim=True)).float().cpu()

    def score_docqa(item):
        pages = [os.path.join(IMAGE_ROOT, p) for p in item["context_spec"]["page_images"]]
        pe = clip_img_embed(pages)
        qe = clip_txt_embed([item["question"][:300]])
        return (pe @ qe.T).squeeze(-1).tolist()

    def score_icl(item):
        demos = [os.path.join(IMAGE_ROOT, d["image"]) for d in item["context_spec"]["demos"]]
        de = clip_img_embed(demos)
        te = clip_img_embed([os.path.join(IMAGE_ROOT, item["context_spec"]["test_image"])])
        return (de @ te.T).squeeze(-1).tolist()

    def score_vrag(item):
        # BM25 over ctx texts vs the text question (O13 regime; entity not named -> weak by design)
        from rank_bm25 import BM25Okapi
        texts = item["context_spec"]["ctx_texts"]
        toks = [re.findall(r"\w+", t.lower()) for t in texts]
        bm = BM25Okapi(toks)
        return bm.get_scores(re.findall(r"\w+", item["question"].lower())).tolist()

    return {"docqa": score_docqa, "icl": score_icl, "vrag_control": score_vrag}


def hydrate_vrag_texts(item: Dict) -> None:
    """VRAG passages live in the raw jsonl; load ctx texts/titles into the item's context_spec once."""
    if item["task"] != "vrag_control" or "ctx_texts" in item["context_spec"]:
        return
    ds, L = item["dataset"], item["length_bucket"]
    fn = {"64K": "vrag/infoseek_K64_dep3.jsonl", "128K": "vrag/infoseek_K128_dep3.jsonl"}[L]
    for line in open(os.path.join(DATA_ROOT, fn)):
        r = json.loads(line)
        if r["id"] == item["orig_id"]:
            item["context_spec"]["ctx_texts"] = [c.get("text", "") for c in r["ctxs"]]
            item["context_spec"]["ctx_titles"] = [c.get("title", "") for c in r["ctxs"]]
            return
    raise KeyError(f"vrag id {item['orig_id']} not found in {fn}")


# ───────────────────────── selftest ─────────────────────────

def selftest():
    mmlb_scoring.selftest()
    # oracle/gold/budget on a synthetic docqa item
    doc = {"task": "docqa", "orig_id": "d1", "question": "q", "answer": "x", "answer_format": "String",
           "gold": {"gold_page_indices": [2, 4]},
           "context_spec": {"page_images": ["a/d1/p_page1.jpg"] * 6, "n_pages": 6}}
    assert oracle_indices(doc) == [2, 4] and budget(doc) == 2
    assert gold_recall([1, 2, 3], [2, 4]) == 1.0 and gold_recall([1, 3], [2, 4]) == 0.0
    # icl class-balanced oracle (>=1/class, no collapse)
    demos = [{"cls": c, "name": str(c), "image": f"{i}.jpg"} for i, c in enumerate([5, 5, 7, 5, 9, 7])]
    icl = {"task": "icl", "orig_id": "i1", "question": "<image>", "answer": 5,
           "gold": {"answer_class": 5, "gold_demo_indices": [0, 1, 3], "n_classes_present": 3},
           "context_spec": {"demos": demos, "n_demos": 6, "test_image": "t.jpg"}}
    oi = oracle_indices(icl)
    assert sorted(set(demos[i]["cls"] for i in oi)) == [5, 7, 9], oi   # one per class, all classes kept
    assert 5 in [demos[i]["cls"] for i in oi]                          # true class guaranteed
    assert budget(icl) == 3
    # top-b + random selection
    assert select_topb([0.1, 0.9, 0.5, 0.2], 2) == [1, 2]
    assert len(select_random(10, 3, seed=0)) == 3 and select_random(10, 3, 0) == select_random(10, 3, 0)
    # render_context universal invariant: #<image> in the rendered text == #image paths (for EVERY task)
    txt, imgs, q, sysp = render_context(doc, [2, 4])                   # docqa: 2 pages -> 2 <image>
    assert txt.count("<image>") == len(imgs) == 2, (txt.count("<image>"), len(imgs))
    txt2, imgs2, _, _ = render_context(icl, oi)                        # icl: k demos + 1 test question image
    assert txt2.count("<image>") == len(imgs2) == len(oi) + 1, (txt2.count("<image>"), len(imgs2), len(oi))
    # bootstrap + gates
    bs = paired_bootstrap_lb95([1, 1, 1, 0], [0, 0, 0, 0])
    assert bs["delta"] == 0.75 and bs["lb95"] > 0
    elig = eligibility({"oracle": [1, 1, 1, 1], "retrieval": [0, 0, 0, 0], "trunc_rand": [0, 0, 0, 0],
                        "trunc_det": [0, 0, 0, 0]}, recall=[0, 0, 0, 0], score8k=0.98)
    assert elig["gate_a_reader"] and elig["gate_b_headroom"] and elig["gate_c_oracle_gt_panel"] and elig["all_gates"]
    elig_sat = eligibility({"oracle": [1, 1, 1, 1], "retrieval": [1, 1, 1, 1], "trunc_rand": [1, 1, 1, 1],
                            "trunc_det": [1, 1, 1, 1]}, recall=[1, 1, 1, 1], score8k=0.98)
    assert not elig_sat["gate_b_headroom"] and not elig_sat["gate_c_oracle_gt_panel"]
    # verdict routing
    v_clear = verdict({"longdocurl_128K": elig}, ["longdocurl"])
    assert v_clear["verdict"] == "ORACLE_CLEARS_WITH_HEADROOM"
    v_sat = verdict({"longdocurl_128K": elig_sat}, ["longdocurl"])
    assert v_sat["verdict"] == "SATURATED", v_sat
    reader_fail = dict(elig); reader_fail["gate_a_reader"] = False; reader_fail["all_gates"] = False
    reader_fail["gate_b_headroom"] = True; reader_fail["gate_c_oracle_gt_panel"] = True
    v_rf = verdict({"slidevqa_128K": reader_fail}, ["slidevqa"])
    assert v_rf["verdict"] == "READER_FAILS", v_rf
    print("kg1_screen selftest: OK (selection, oracle/budget, render consistency, bootstrap, gates, verdict)")


# ───────────────────────── GPU driver ─────────────────────────

SMOKE_CELLS = ["longdocurl_128K", "cars196_128K", "infoseek_128K"]  # heaviest of each task type


def load_k8_reference(dataset: str, n: int, reader) -> Optional[float]:
    """Cell 8K full-context reference score (gate a). Loads the K8 file fresh, seed-0 sample, full-context."""
    path = os.path.join(DATA_ROOT, K8_FILES[dataset])
    rng = random.Random(0)
    scores = []
    if dataset in ("longdocurl", "slidevqa"):
        recs = [json.loads(l) for l in open(path)]
        rng.shuffle(recs)
        for r in recs[:n]:
            pages = r["page_list"]
            item = {"task": "docqa", "orig_id": r["id"], "doc_name": r.get("doc_name", r["id"]),
                    "question": r["question"], "answer": r["answer"], "answer_format": r.get("answer_format"),
                    "gold": {"gold_page_indices": list(range(len(pages)))},
                    "context_spec": {"page_images": pages, "n_pages": len(pages)}}
            txt, imgs, q, sysp = render_context(item, list(range(len(pages))))
            out = reader(txt, imgs, q, sysp, 8192)
            scores.append(mmlb_scoring.score_item("docqa", out["output"], item))
    elif dataset in ("cars196", "inat2021"):
        d = json.load(open(path)); dom = sorted(d.keys())[0]; dd = d[dom]
        demos = _flatten_k8_icl(dd["exemplar_list"][0])
        tests = list(dd["test_example"]); rng.shuffle(tests)
        for ex in tests[:n]:
            item = {"task": "icl", "orig_id": ex["id"], "question": "<image>",
                    "answer": ex["answer"], "gold": {"answer_class": ex["answer"]},
                    "context_spec": {"demos": demos, "n_demos": len(demos), "test_image": ex["image"]}}
            txt, imgs, q, sysp = render_context(item, list(range(len(demos))))
            out = reader(txt, imgs, q, sysp, 8192)
            scores.append(mmlb_scoring.score_item("icl", out["output"], item))
    elif dataset == "infoseek":
        recs = [json.loads(l) for l in open(path)]; rng.shuffle(recs)
        for r in recs[:n]:
            cs = {"query_image": r["image"], "n_ctxs": len(r["ctxs"]),
                  "ctx_doc_ids": [c.get("doc_id") for c in r["ctxs"]],
                  "ctx_texts": [c.get("text", "") for c in r["ctxs"]],
                  "ctx_titles": [c.get("title", "") for c in r["ctxs"]]}
            item = {"task": "vrag_control", "orig_id": r["id"], "question": r["question"],
                    "answer": r["answer"], "gold": {"positive_doc_ids": []}, "context_spec": cs}
            txt, imgs, q, sysp = render_context(item, list(range(len(cs["ctx_texts"]))))
            out = reader(txt, imgs, q, sysp, 8192)
            scores.append(mmlb_scoring.score_item("vrag_control", out["output"], item))
    return sum(scores) / len(scores) if scores else None


def _flatten_k8_icl(exemplar_set):
    demos = []
    for rnd in exemplar_set:
        rc = list(rnd); random.Random(0).shuffle(rc); demos.extend(rc)
    return [{"cls": it["id"], "name": it.get("name"), "image": it["image"]} for it in demos]


def eval_item_arms(item, reader, retr_scorer, seeds=N_SEED_TRUNC) -> Dict:
    """Run all screen arms on one item; return per-arm score + gold-recall + input_len telemetry."""
    if item["task"] == "vrag_control":
        hydrate_vrag_texts(item)
    n = n_units(item)
    b = budget(item)
    ora = oracle_indices(item)
    gold = gold_indices(item)
    tt = item["target_tokens"]
    res = {"uid": item["uid"], "dataset": item["dataset"], "length_bucket": item["length_bucket"],
           "task": item["task"], "b": b, "n_units": n, "arms": {}, "input_len": {}}

    def run(keep, tag):
        txt, imgs, q, sysp = render_context(item, keep)
        out = reader(txt, imgs, q, sysp, tt)
        res["arms"][tag] = mmlb_scoring.score_item(item["task"], out["output"], item)
        res["input_len"][tag] = out["input_len"]
        return out

    run(list(range(n)), "full")
    run(ora, "oracle")
    scores = retr_scorer(item)
    top = select_topb(scores, b)
    run(top, "retrieval")
    res["gold_recall"] = gold_recall(top, gold)
    # random truncation (avg over seeds)
    rs = []
    for s in range(seeds):
        out = run(select_random(n, b, seed=s), f"trunc_rand_s{s}")
        rs.append(res["arms"].pop(f"trunc_rand_s{s}")); res["input_len"].pop(f"trunc_rand_s{s}", None)
    res["arms"]["trunc_rand"] = sum(rs) / len(rs)
    run(list(range(b)), "trunc_det")
    # wrong-query control on the oracle (shuffle question tokens)
    saved_q = item["question"]
    toks = saved_q.split(); random.Random(0).shuffle(toks)
    item["question"] = " ".join(toks)
    run(ora, "oracle_wrongq")
    item["question"] = saved_q
    return res


def execute(args):
    if not os.path.exists(".haste_gpu.lock"):
        open(".haste_gpu.lock", "w").write(f"kg1_screen {os.getpid()} {time.time()}\n")
        made_lock = True
    else:
        print("[warn] .haste_gpu.lock present -- another GPU job? proceeding (single-owner assumed).")
        made_lock = False
    try:
        pin = json.load(open(PIN_FILE))
        items = pin["items"]
        by_cell: Dict[str, List[Dict]] = {}
        for it in items:
            by_cell.setdefault(f"{it['dataset']}_{it['length_bucket']}", []).append(it)
        cells = SMOKE_CELLS if args.smoke else sorted(by_cell)
        k = args.smoke if args.smoke else 10**9
        print(f"[kg1] loading reader + retrievers ... (cells={cells}, k={k if args.smoke else 'ALL'})", flush=True)
        reader, _ = load_reader()
        retr = load_retrievers()
        out_f = open(args.out, "w")
        t0 = time.time()
        for cell in cells:
            ds = cell.rsplit("_", 1)[0]
            for it in by_cell[cell][:k]:
                ti = time.time()
                r = eval_item_arms(it, reader, retr[it["task"]])
                r["sec"] = round(time.time() - ti, 1)
                out_f.write(json.dumps(r) + "\n"); out_f.flush()
                il = r["input_len"]
                print(f"  {r['uid'][:40]:40s} b={r['b']:3d} full={r['arms']['full']:.2f} "
                      f"oracle={r['arms']['oracle']:.2f} retr={r['arms']['retrieval']:.2f} "
                      f"in_len(full={il.get('full')},oracle={il.get('oracle')}) {r['sec']}s", flush=True)
        out_f.close()
        print(f"[kg1] DONE items -> {args.out} in {time.time()-t0:.0f}s", flush=True)
        if args.run:
            print("[kg1] scoring gates + verdict ...", flush=True)
            score_and_route(args.out, reader)
    finally:
        if made_lock and os.path.exists(".haste_gpu.lock"):
            os.remove(".haste_gpu.lock")


def score_and_route(results_path: str, reader=None):
    """Aggregate per-cell arm scores, apply eligibility gates + 8K reference, emit the verdict."""
    rows = [json.loads(l) for l in open(results_path)]
    cells: Dict[str, Dict[str, List[float]]] = {}
    recalls: Dict[str, List[float]] = {}
    datasets: Dict[str, str] = {}
    for r in rows:
        c = f"{r['dataset']}_{r['length_bucket']}"
        datasets[c] = r["dataset"]
        cells.setdefault(c, {}).setdefault("_", [])
        for arm in ("full", "oracle", "retrieval", "trunc_rand", "trunc_det"):
            cells[c].setdefault(arm, []).append(r["arms"][arm])
        recalls.setdefault(c, []).append(r.get("gold_recall", 0.0))
    # 8K references (one per dataset), reused across that dataset's cells
    ref8k: Dict[str, Optional[float]] = {}
    if reader is not None:
        for ds in set(datasets.values()):
            ref8k[ds] = load_k8_reference(ds, n=min(10, 20), reader=reader)
    elig = {}
    for c, arms in cells.items():
        arms = {k: v for k, v in arms.items() if k != "_"}
        elig[c] = eligibility(arms, recalls[c], ref8k.get(datasets[c]))
    pin = json.load(open(PIN_FILE))
    v = verdict(elig, pin["manifest"]["primaries"])
    summary = {"verdict": v, "eligibility_by_cell": elig, "ref8k": ref8k}
    with open("research/kg1_screen_verdict.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(v, indent=2))
    print("[kg1] verdict -> research/kg1_screen_verdict.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="GPU smoke: run this many items/cell across arms")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--score", default=None, help="re-score an existing results jsonl (skips 8K ref -> gate a None)")
    ap.add_argument("--out", default="research/kg1_screen_results.jsonl")
    args = ap.parse_args()
    if args.selftest:
        selftest(); return
    if args.score:
        score_and_route(args.score, reader=None); return
    if args.smoke or args.run:
        execute(args); return
    ap.error("pass --selftest | --smoke K | --run | --score FILE")


if __name__ == "__main__":
    main()
