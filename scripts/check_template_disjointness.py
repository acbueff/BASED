#!/usr/bin/env python3
"""Pre-GPU gate: the generic/headline selector's training templates must be DISJOINT from the
RULER evaluation family (F17/W3 leak discipline, DEC12 contamination-is-fatal).

A headline arm that earns H* by "solving NIAH because it trained on NIAH-format templates" is the
exact failure DEC14/the anti-hacking checklist forbids. This script set-intersects the training
templates against `RULER_FAMILY_TEMPLATES` and exits non-zero (FATAL) on ANY overlap, so it can be
wired as a committed pre-GPU gate before every generic-arm training run (M2/M3).

Usage:
    python scripts/check_template_disjointness.py                  # check CLEAN_TEMPLATES (the default headline corpus)
    python scripts/check_template_disjointness.py --templates path.json   # check a custom template list (JSON array of strings)
Exit 0 = disjoint (safe to train); exit 1 = overlap (FATAL — do not train).
"""
import argparse
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from training.train_selector import RULER_FAMILY_TEMPLATES, CLEAN_TEMPLATES


def _normalize(t):
    """Canonical form for comparison: lowercase, collapse whitespace, strip the {placeholder}
    names (so '{number}' vs '{large_number}' don't mask a structural duplicate)."""
    t = re.sub(r"\{[^}]*\}", "{}", t)
    return re.sub(r"\s+", " ", t.strip().lower())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--templates", type=str, default=None,
                    help="JSON file with an array of template strings; default = CLEAN_TEMPLATES")
    args = ap.parse_args()

    if args.templates:
        train_templates = json.load(open(args.templates))
        label = args.templates
    else:
        train_templates = CLEAN_TEMPLATES
        label = "CLEAN_TEMPLATES (training.train_selector)"

    ruler_norm = {_normalize(t) for t in RULER_FAMILY_TEMPLATES}
    overlap = sorted({t for t in train_templates if _normalize(t) in ruler_norm})

    print(f"checked {len(train_templates)} training templates ({label})")
    print(f"against {len(RULER_FAMILY_TEMPLATES)} RULER_FAMILY_TEMPLATES")
    if overlap:
        print(f"\n✗ FATAL: {len(overlap)} training template(s) overlap the RULER eval family:")
        for t in overlap:
            print(f"    - {t!r}")
        print("\nTrain/eval contamination (F17/W3, DEC12). Remove these before any generic-arm training.")
        raise SystemExit(1)
    print("\n✓ disjoint — no training template matches the RULER eval family (leak-free per F17/DEC12).")
    raise SystemExit(0)


if __name__ == "__main__":
    main()
