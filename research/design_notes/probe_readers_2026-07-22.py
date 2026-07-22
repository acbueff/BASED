#!/usr/bin/env python
"""CPU-only coupling probe: which cached readers expose the Qwen3-VL machinery PAQ-KV's
masked decode depends on (M-RoPE get_rope_index, model class, processor image-cap kwarg)?
No weights loaded, no GPU, no network — config + class introspection only."""
import os, json, glob, socket
# force offline + ipv4 (belt and suspenders; we don't hit network anyway)
os.environ["HF_HUB_OFFLINE"] = "1"; os.environ["TRANSFORMERS_OFFLINE"] = "1"; os.environ["HF_HUB_DISABLE_XET"] = "1"
import transformers
print("transformers", transformers.__version__)

HUB = os.path.expanduser("~/.cache/huggingface/hub")
READERS = {
    "Qwen3-VL-8B (reader)":   "models--Qwen--Qwen3-VL-8B-Instruct",
    "Qwen2.5-VL-7B (same-fam)": "models--Qwen--Qwen2.5-VL-7B-Instruct",
    "InternVL3.5-8B (cross-fam)": "models--OpenGVLab--InternVL3_5-8B-HF",
}

def snap(d):
    s = sorted(glob.glob(os.path.join(HUB, d, "snapshots", "*")))
    return s[0] if s else None

for name, d in READERS.items():
    print("\n" + "=" * 78)
    print(name, "|", d)
    sp = snap(d)
    if not sp:
        print("  NOT CACHED / no snapshot"); continue
    cfgp = os.path.join(sp, "config.json")
    cfg = json.load(open(cfgp))
    arch = cfg.get("architectures")
    print("  architectures:", arch)
    print("  model_type:", cfg.get("model_type"))
    tcfg = cfg.get("text_config", {})
    print("  rope_scaling:", cfg.get("rope_scaling") or tcfg.get("rope_scaling"))
    print("  image_token_id/index:", cfg.get("image_token_id", cfg.get("image_token_index")))
    # try to resolve the model class transformers would use and check for get_rope_index / M-RoPE
    for aname in (arch or []):
        cls = getattr(transformers, aname, None)
        print(f"  transformers.{aname}: {'FOUND' if cls else 'MISSING'}")
        if cls is not None:
            # the .model submodule class is where get_rope_index lives for Qwen-VL
            has_gri_top = hasattr(cls, "get_rope_index")
            print(f"    {aname}.get_rope_index attr: {has_gri_top}")
    # processor: does it take max_pixels (Qwen) vs tiling (InternVL)?
    pcfgp = os.path.join(sp, "preprocessor_config.json")
    if os.path.exists(pcfgp):
        pc = json.load(open(pcfgp))
        print("  preprocessor keys:", sorted(pc.keys())[:20])
        print("  image_processor_type:", pc.get("image_processor_type"))
        print("  has max_pixels:", "max_pixels" in pc, "| has crop/tiles hint:",
              any(k in pc for k in ("max_dynamic_patch", "min_dynamic_patch", "crop_size", "image_seq_length")))
