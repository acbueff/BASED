#!/usr/bin/env python
"""mmlb_scoring — the MMLongBench scoring path, VENDORED verbatim from upstream utils.py.

Source: github.com/EdinburghNLP/MMLongBench utils.py @ commit 2ca7f3d2fd1bbf338bb2ab50d742f86e2e7a60f9
(pinned in research/kg1_frozen_meta.json). Vendored (not imported) so the KG1 harness is self-contained and
the scoring is committed + reproducible. Only the PURE metrics KG1 uses are copied: doc_qa (docQA), cls_acc
(ICL), sub_em (VRAG). NO torch / rouge / openai / llm-judge deps. Behaviour must match upstream EXACTLY --
do not "improve" these functions.
"""
from __future__ import annotations

import json
import math
import re
import string
import unicodedata
from collections import Counter
from math import isclose


# ── normalization (upstream) ──
def remove_articles(text):
    return re.sub(r"\b(a|an|the)\b", " ", text)


def white_space_fix(text):
    return " ".join(text.split())


def remove_punc(text):
    exclude = set(string.punctuation)
    return "".join(ch for ch in text if ch not in exclude)


def lower(text):
    return text.lower()


def normalize_answer(s):
    return white_space_fix(remove_articles(remove_punc(lower(s))))


# ── F1 / substring-EM (upstream) ──
def f1_score(prediction, ground_truth):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)
    ZERO_METRIC = (0, 0, 0)
    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return ZERO_METRIC
    precision = 1.0 * num_same / len(prediction_tokens)
    recall = 1.0 * num_same / len(ground_truth_tokens)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1, precision, recall


def substring_exact_match_score(prediction, ground_truth):
    return normalize_answer(ground_truth) in normalize_answer(prediction)


def drqa_metric_max_over_ground_truths(metric_fn, prediction, ground_truths):
    if isinstance(ground_truths, str):
        ground_truths = [ground_truths]
    elif isinstance(ground_truths[0], list):
        ground_truths = [gt for sub in ground_truths for gt in sub]
    return max(metric_fn(prediction, gt) for gt in ground_truths)


# ── output parsing (upstream) ──
def parse_output(output, prefix="Answer:"):
    def lstrip_string(s, sub):
        return re.sub(f"^{re.escape(sub)}", "", s, flags=re.IGNORECASE)
    patterns = [re.compile(f"(?:{prefix})(.*)", flags=re.IGNORECASE | re.DOTALL),
                re.compile(r"(?:^)(.*)", flags=re.IGNORECASE | re.DOTALL)]
    for pat in patterns:
        matches = pat.search(output)
        if matches is not None:
            return lstrip_string(matches[1].strip(), prefix).strip()
    return None


def extract_class_num(prediction):
    prediction = white_space_fix(prediction)
    m = re.search(r"label:\s*(\d+)", prediction, re.IGNORECASE)
    if m:
        return int(m.group(1))
    m = re.search(r"\b(\d+)\b(?!.*\b\d+\b)", prediction)
    if m:
        return int(m.group(1))
    numbers = re.findall(r"\d+", prediction)
    if numbers:
        return int(numbers[0])
    return -1


# ── docQA scoring (upstream) ──
def get_docqa_clean_string(s):
    s = str(s).lower().strip().replace(",", "")
    for suffix in ["kg", "meters", "acres", "minutes", "miles", "mile", "feet",
                   "million", "thousand", "billion", "mm", "m"]:
        s = re.sub(re.escape(suffix) + r"$", "", s).strip()
    s = re.sub(r"^['\"]|['\"]$", "", s).strip()
    s = s.strip().strip("$").strip().strip("£").strip().strip("%").strip()
    return s


def is_float_equal(reference, prediction, include_percentage=False) -> bool:
    gt_result = [reference / 100, reference, reference * 100] if include_percentage else [reference]
    return any(isclose(item, prediction, rel_tol=0.01) for item in gt_result)


def need_exact_match_check(s):
    patterns = [r"https://", r".*\.(py|ipynb)$", r"^page", r"^\d+(-\d+|\s\d+)?$",
                r"(a\.m\.|p\.m\.)", r"^\d{4}[-/\s]\d{1,2}[-/\s]\d{1,2}$",
                r"^\d{1,2}[-/\s]\d{1,2}[-/\s]\d{2,4}$", r"^\d{4}[-/\s]\d{1,2}$",
                r"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}$"]
    return any(re.search(p, s) for p in patterns)


def extract_number_list(pred):
    pred_clean = pred.replace(",", "")
    numbers = []
    for match_tuple in re.findall(r"(-?\d+(\.\d*)?|-?\.\d+)", pred_clean):
        try:
            num = float(match_tuple[0])
            if math.isfinite(num):
                numbers.append(num)
        except ValueError:
            continue
    return numbers


def get_str_type(num_str):
    try:
        num = float(get_docqa_clean_string(num_str))
        return "Integer" if (num == int(num) and "%" not in num_str) else "Float"
    except Exception:
        return "String"


def eval_docqa_score(gt, pred, answer_type):
    if answer_type == "Integer":
        gt = float(get_docqa_clean_string(str(gt)))
        assert int(gt) == gt
        gt = int(gt)
        pred = get_docqa_clean_string(str(pred))
        pred_num_list = [int(n) for n in extract_number_list(pred) if int(n) == n]
        score = any(gt == p for p in pred_num_list)
    elif answer_type == "Float":
        gt = float(get_docqa_clean_string(str(gt)))
        pred = get_docqa_clean_string(str(pred))
        score = any(is_float_equal(gt, p, include_percentage=True) for p in extract_number_list(pred))
    elif answer_type in ["String", "None"]:
        score = (gt in pred) if need_exact_match_check(gt) else f1_score(pred, gt)[0]
    elif answer_type == "List":
        gt_list = json.loads(gt)
        merge_flag = [isinstance(it, str) and get_str_type(it) == "String" and not need_exact_match_check(it)
                      for it in gt_list]
        merged = " ".join([it for it, m in zip(gt_list, merge_flag) if m]).strip()
        if merged:
            gt_list = [merged] + [it for it, m in zip(gt_list, merge_flag) if not m]
        scores = []
        for g in gt_list:
            assert not isinstance(g, list)
            gt_type = "Integer" if isinstance(g, int) else ("Float" if isinstance(g, float) else get_str_type(g))
            scores.append(eval_docqa_score(g, pred, gt_type))
        score = sum(scores) / len(json.loads(gt))
    else:
        raise KeyError("Wrong answer type:", answer_type)
    return float(score)


# ── the KG1 public API: one scorer per task, applied to a RAW model output string ──
def score_docqa(raw_output, answer, answer_format, system_prefix="Answer:"):
    parsed = parse_output(raw_output, prefix=system_prefix)
    pred = parsed if parsed is not None else raw_output
    return eval_docqa_score(answer, pred, answer_format or "String")


def score_icl(raw_output, answer_class, system_prefix="label:"):
    parsed = parse_output(raw_output, prefix=system_prefix)
    pred = parsed if parsed is not None else raw_output
    return float(int(extract_class_num(pred) == answer_class))


def score_vrag(raw_output, answers, system_prefix="Answer:"):
    parsed = parse_output(raw_output, prefix=system_prefix)
    pred = parsed if parsed is not None else raw_output
    base = drqa_metric_max_over_ground_truths(substring_exact_match_score, pred, answers)
    return float(base)


# ── MM-NIAH counting (soft_acc): sum(extracted) == sum(answer) (upstream) ──
def normalize_answer_with_punc(s):
    return white_space_fix(remove_articles(lower(s)))


def _turn_int_list(lst):
    out = []
    for it in lst:
        try:
            out.append(int(it))
        except Exception:
            pass
    return out


def extract_cnt_list(prediction):
    prediction = normalize_answer_with_punc(prediction)
    m = re.findall(r"\[[\d\s,]+\]", prediction, re.IGNORECASE | re.DOTALL)
    if m:
        try:
            return json.loads(m[-1])
        except json.JSONDecodeError:
            pass
    m = re.findall(r"\[.*?\]", prediction, re.IGNORECASE | re.DOTALL)
    if m:
        try:
            return _turn_int_list(json.loads(m[-1]))
        except json.JSONDecodeError:
            pass
    return [int(x) for x in re.findall(r"\d+", prediction)]


def score_count(raw_output, answer, system_prefix="Answer:"):
    parsed = parse_output(raw_output, prefix=system_prefix)
    pred = parsed if parsed is not None else raw_output
    return float(int(sum(extract_cnt_list(pred)) == sum(answer)))


def score_item(task, raw_output, item):
    """Dispatch on the pinned item's task -> [0,1] score."""
    if task == "docqa":
        return score_docqa(raw_output, item["answer"], item.get("answer_format"))
    if task == "icl":
        return score_icl(raw_output, item["gold"]["answer_class"])
    if task == "vrag_control":
        return score_vrag(raw_output, item["answer"])
    if task == "niah_count":
        return score_count(raw_output, item["answer"])
    raise KeyError(f"unknown task {task}")


def selftest():
    # docQA String -> F1
    assert score_docqa("Answer: The Robin", "THE ROBIN", "String") == 1.0
    assert 0.0 < score_docqa("Answer: robin bird section", "the robin", "String") < 1.0
    # docQA Integer
    assert score_docqa("Answer: 42", "42", "Integer") == 1.0
    assert score_docqa("Answer: 43", "42", "Integer") == 0.0
    # docQA exact-match branch (page/date patterns): substring check
    assert score_docqa("Answer: page 5", "page 5", "String") == 1.0
    # ICL cls_acc
    assert score_icl("label: 38", 38) == 1.0
    assert score_icl("label: 12", 38) == 0.0
    assert score_icl("I think the class is 38", 38) == 1.0  # last-number fallback
    # VRAG sub_em over aliases
    assert score_vrag("Answer: it is in Switzerland", ["Confoederatio Helvetica", "Switzerland"]) == 1.0
    assert score_vrag("Answer: France", ["Switzerland"]) == 0.0
    # dispatch
    it = {"task": "icl", "gold": {"answer_class": 7}}
    assert score_item("icl", "label: 7", it) == 1.0
    # niah counting (soft_acc = sum match)
    assert score_count("Answer: [1, 1, 1]", [3]) == 1.0        # sum 3 == 3
    assert score_count("Answer: [1, 1]", [3]) == 0.0           # sum 2 != 3
    assert score_count("Answer: I found 2 keys", [2]) == 1.0   # digit fallback
    assert score_item("niah_count", "Answer: [2]", {"answer": [2]}) == 1.0
    print("mmlb_scoring selftest: OK (docqa, icl, vrag, niah_count, dispatch)")


if __name__ == "__main__":
    selftest()
