#!/usr/bin/env python
"""kg2_mrope_census — the C2 (REANCHOR / STRING-remap) under-training census (BASED-MM, KG1 CPU step).

WHY (design note §3 + §7 correction 1): C2 = training-free M-RoPE position-ID remapping (STRING port). STRING's
mechanism assumes the frozen model UNDER-TRAINS large relative distances, so remapping the inference position
IDs onto well-trained SMALL offsets recovers accuracy. That premise only bites when the inference length sits
in an EXTRAPOLATION / under-trained tail relative to the base's native training window.

§7 swapped the KG1 base from Qwen2.5-VL-7B (native-32K -> 128K is pure YaRN extrapolation, a BOUNDARY regime)
to Qwen3-VL-8B-Instruct (native long-context). This census asks, DATA-ONLY on CPU: does 64K/128K inference on
Qwen3-VL-8B actually visit an under-trained relative-distance tail? If NOT, C2's premise is undermined on the
base swap alone and C2 stays DEMOTED to a ride-along C1 ablation (NO standalone GPU) -- "C2 dies for free."

WHAT THE CPU CENSUS CAN AND CANNOT SETTLE:
  CAN: (a) native trained window (max_position_embeddings) vs the {64K,128K} inference lengths; (b) whether
       rope_scaling applies post-hoc extrapolation (rope_type != "default" would flag a stretched base);
       (c) the RoPE frequency/wavelength table -> whether 128K is even REPRESENTABLE without rotation aliasing.
  CANNOT: the WITHIN-window "rare-long-document" under-training STRING also invokes (position-pair frequency in
       pretraining) is unobservable without the pretraining corpus or a GPU perplexity-vs-distance probe. For a
       candidate already DEMOTED to an ablation, that GPU probe is not worth it -- so a CPU "premise undermined"
       is a DEMOTE-CONFIRM, not a claim that remap can NEVER help.

VERDICT:
  C2_PREMISE_UNDERMINED : inference_max <= native_window AND rope_type == "default" (no extrapolation tail at
                          64K/128K) -> keep C2 as a ride-along C1 ablation only; NO standalone GPU arm.
  C2_PREMISE_LIVE       : inference_max > native_window OR an extrapolation rope_type is set -> the tail is
                          real; a standalone C2 arm is motivated (revisit the demotion).

Usage: `--selftest` (no net/model) | `--run [--config PATH]` (reads the cached Qwen3-VL-8B config.json).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from typing import Dict, List, Optional

# the two KG1 inference lengths (design note §7); tokens
KG1_LENGTHS = {"64K": 65536, "128K": 131072}
DEFAULT_CONFIG_GLOB = os.path.expanduser(
    "~/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/*/config.json"
)
# rope_type values that indicate a post-hoc extrapolation of a shorter-trained base
EXTRAPOLATION_ROPE_TYPES = {"yarn", "linear", "dynamic", "longrope", "su"}


def find_config(path: Optional[str]) -> str:
    if path:
        return path
    hits = sorted(glob.glob(DEFAULT_CONFIG_GLOB))
    if not hits:
        raise FileNotFoundError(f"no Qwen3-VL-8B config at {DEFAULT_CONFIG_GLOB}")
    return hits[0]


def extract_rope_facts(cfg: Dict) -> Dict:
    """Pull the position/rope facts from a (possibly nested text_config) VLM config."""
    tc = cfg.get("text_config", cfg)
    rope_scaling = tc.get("rope_scaling") or {}
    return {
        "native_window": int(tc.get("max_position_embeddings", cfg.get("max_position_embeddings", 0))),
        "rope_theta": float(tc.get("rope_theta", cfg.get("rope_theta", 0.0))),
        "head_dim": int(tc.get("head_dim", (tc.get("hidden_size", 0) // max(1, tc.get("num_attention_heads", 1))))),
        "rope_type": str(rope_scaling.get("rope_type", "default")).lower(),
        "mrope_section": rope_scaling.get("mrope_section"),
        "mrope_interleaved": bool(rope_scaling.get("mrope_interleaved", False)),
        "rope_scaling_raw": rope_scaling,
    }


def rope_wavelength_table(head_dim: int, theta: float) -> List[Dict]:
    """Per-frequency-band wavelength (in tokens) for standard RoPE: lambda_i = 2*pi*theta**(2i/d).

    Used to confirm 128K is REPRESENTABLE (longest wavelength >> 128K => no rotation aliasing at that distance).
    """
    d = head_dim
    bands = []
    for i in (0, d // 4, d // 2 - 1):  # highest-freq, mid, lowest-freq dimension pair
        exponent = (2.0 * i) / d
        wavelength = 2.0 * math.pi * (theta ** exponent)
        bands.append({"dim_pair": i, "wavelength_tokens": wavelength})
    return bands


def verdict(facts: Dict, lengths: Dict[str, int]) -> Dict:
    inference_max = max(lengths.values())
    native = facts["native_window"]
    rope_type = facts["rope_type"]
    is_extrapolation_type = rope_type in EXTRAPOLATION_ROPE_TYPES
    within_native = inference_max <= native
    undermined = within_native and not is_extrapolation_type

    # representability check (longest wavelength vs 128K)
    wl = rope_wavelength_table(facts["head_dim"], facts["rope_theta"]) if facts["rope_theta"] > 0 else []
    longest_wl = max((b["wavelength_tokens"] for b in wl), default=0.0)
    representable = longest_wl > inference_max

    v = "C2_PREMISE_UNDERMINED" if undermined else "C2_PREMISE_LIVE"
    return {
        "verdict": v,
        "inference_max": inference_max,
        "native_window": native,
        "inference_as_frac_of_native": round(inference_max / native, 4) if native else None,
        "rope_type": rope_type,
        "is_extrapolation_type": is_extrapolation_type,
        "within_native_window": within_native,
        "longest_wavelength_tokens": longest_wl,
        "representable_no_aliasing": representable,
        "wavelength_bands": wl,
        "routing": (
            "keep C2 as a ride-along C1 ablation only; NO standalone GPU arm (base is native long-context, "
            "64K/128K sit mid-window with no extrapolation tail; within-window rare-long-doc under-training is "
            "unobservable on CPU and not worth a GPU probe for a demoted candidate)"
            if undermined else
            "the inference length exceeds the native window or a stretched rope_type is set -> a standalone C2 "
            "arm IS motivated; revisit the §7 demotion before the run"
        ),
    }


def run(config_path: Optional[str], lengths: Dict[str, int]) -> Dict:
    cfg_file = find_config(config_path)
    cfg = json.load(open(cfg_file))
    facts = extract_rope_facts(cfg)
    out = {
        "census": "KG2_mrope_undertraining",
        "model": cfg.get("architectures", ["?"])[0],
        "config_path": cfg_file,
        "facts": facts,
        "lengths": lengths,
        **verdict(facts, lengths),
    }
    return out


def selftest() -> None:
    """Pure logic checks -- no network, no model, no config file."""
    # native-256K default-rope base at 128K -> UNDERMINED
    f_native = {"native_window": 262144, "rope_theta": 5_000_000.0, "head_dim": 128,
                "rope_type": "default", "mrope_section": [24, 20, 20], "mrope_interleaved": True,
                "rope_scaling_raw": {}}
    v = verdict(f_native, KG1_LENGTHS)
    assert v["verdict"] == "C2_PREMISE_UNDERMINED", v
    assert v["within_native_window"] and not v["is_extrapolation_type"], v
    assert v["representable_no_aliasing"], v  # theta=5M => longest wavelength >> 128K

    # native-32K base stretched to 128K via yarn -> LIVE (the Qwen2.5-VL boundary case §7 excludes)
    f_yarn = {"native_window": 32768, "rope_theta": 1_000_000.0, "head_dim": 128,
              "rope_type": "yarn", "mrope_section": [16, 24, 24], "mrope_interleaved": False,
              "rope_scaling_raw": {"rope_type": "yarn", "factor": 4.0}}
    v2 = verdict(f_yarn, KG1_LENGTHS)
    assert v2["verdict"] == "C2_PREMISE_LIVE", v2
    assert not v2["within_native_window"], v2

    # native-128K exactly-at-inference, default rope -> UNDERMINED (128K <= 131072? boundary: use == native)
    f_edge = {"native_window": 131072, "rope_theta": 1_000_000.0, "head_dim": 128,
              "rope_type": "default", "mrope_section": None, "mrope_interleaved": False,
              "rope_scaling_raw": {}}
    v3 = verdict(f_edge, KG1_LENGTHS)
    assert v3["verdict"] == "C2_PREMISE_UNDERMINED", v3  # 131072 <= 131072

    # wavelength table monotone increasing with dim pair
    wl = rope_wavelength_table(128, 5_000_000.0)
    assert wl[0]["wavelength_tokens"] < wl[-1]["wavelength_tokens"], wl
    print("kg2_mrope_census selftest: OK (3 verdict cases + wavelength monotonicity)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--config", default=None, help="path to Qwen3-VL-8B config.json (default: HF cache glob)")
    ap.add_argument("--out", default=None, help="write the census JSON here")
    args = ap.parse_args()

    if args.selftest:
        selftest()
        return
    if args.run:
        out = run(args.config, KG1_LENGTHS)
        js = json.dumps(out, indent=2)
        print(js)
        if args.out:
            with open(args.out, "w") as f:
                f.write(js)
            print(f"\n[written] {args.out}", file=sys.stderr)
        return
    ap.error("pass --selftest or --run")


if __name__ == "__main__":
    main()
