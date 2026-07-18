#!/usr/bin/env python
"""ColQwen2 loader fix (Sol review catch, 2026-07-19).

DEFECT: vidore/colqwen2-v1.0 is a PEFT adapter whose `custom_text_proj` (final retrieval projection) is a
LoRA target. Under peft 0.19.1 / transformers 5.5.4 the key remap inserts `language_model` into the module
path (right for the LM layers, WRONG for the top-level custom_text_proj), so the checkpoint's
`base_model.model.custom_text_proj.lora_A/B.weight` never load -> that LoRA runs RANDOM -> ColQwen2's
retrieval embeddings are degraded -> the cached rf comparator (paq_results.jsonl) is a WEAKENED baseline.

This script: (1) loads ColQwen2 as the harnesses do, (2) DIAGNOSES whether custom_text_proj's LoRA matches
the checkpoint, (3) PATCHES it (copies the 2 checkpoint tensors onto the correct module), (4) VERIFIES, and
exposes `load_colqwen_fixed()` for the re-score. `--diag` runs diagnose+patch+verify and reports.
"""
import os, sys, glob, socket

# force IPv4 (broken IPv6 hangs); ColQwen2 needs ONLINE + XET off (do NOT set HF offline here)
_orig = socket.getaddrinfo
socket.getaddrinfo = lambda *a, **k: [r for r in _orig(*a, **k) if r[0] == socket.AF_INET]
os.environ["HF_HUB_DISABLE_XET"] = "1"
os.environ.pop("HF_HUB_OFFLINE", None); os.environ.pop("TRANSFORMERS_OFFLINE", None)

import torch
from safetensors import safe_open

COLQWEN_ID = "vidore/colqwen2-v1.0"


def _ckpt_custom_text_proj():
    f = glob.glob(os.path.expanduser(
        "~/.cache/huggingface/hub/models--vidore--colqwen2-v1.0/snapshots/*/adapter_model.safetensors"))[0]
    out = {}
    with safe_open(f, "pt") as g:
        for k in g.keys():
            if "custom_text_proj" in k and "lora" in k:
                out[k] = g.get_tensor(k)
    return out


def _model_ctp_lora_params(cq):
    return {n: p for n, p in cq.named_parameters() if "custom_text_proj" in n and "lora" in n}


def diagnose_and_patch(cq, apply=True):
    ck = _ckpt_custom_text_proj()
    mp = _model_ctp_lora_params(cq)
    print("=== checkpoint custom_text_proj LoRA tensors ===")
    for k, v in ck.items():
        print(f"   {k:60s} shape={tuple(v.shape)} norm={v.float().norm().item():.4f}")
    print("=== MODEL custom_text_proj LoRA params (BEFORE patch) ===")
    for n, p in mp.items():
        print(f"   {n:70s} shape={tuple(p.shape)} norm={p.detach().float().norm().item():.4f}")
    if not mp:
        print("!! no custom_text_proj lora params found on the model — inspecting module tree:")
        for n, m in cq.named_modules():
            if "custom_text_proj" in n:
                print("   module:", n, type(m).__name__)
        return {"status": "NO_MODEL_LORA"}

    # map checkpoint keys -> model param names by lora_A/lora_B role
    def role(k): return "lora_A" if "lora_A" in k else ("lora_B" if "lora_B" in k else None)
    ck_by_role = {role(k): v for k, v in ck.items() if role(k)}
    patched = []
    with torch.no_grad():
        for n, p in mp.items():
            r = "lora_A" if "lora_A" in n else ("lora_B" if "lora_B" in n else None)
            if r and r in ck_by_role:
                src = ck_by_role[r].to(p.dtype).to(p.device)
                if src.shape != p.shape:
                    print(f"!! SHAPE MISMATCH {n}: model {tuple(p.shape)} vs ckpt {tuple(src.shape)}")
                    continue
                pre = p.detach().float().norm().item()
                matches = torch.allclose(p.detach().float().cpu(), src.float().cpu(), atol=1e-4)
                print(f"   {r}: model-norm {pre:.4f} vs ckpt-norm {src.float().norm().item():.4f} | already-matches={matches}")
                if apply and not matches:
                    p.copy_(src); patched.append(n)
    if apply:
        print("=== AFTER patch — verify model now matches checkpoint ===")
        ok = True
        for n, p in _model_ctp_lora_params(cq).items():
            r = "lora_A" if "lora_A" in n else "lora_B"
            m = torch.allclose(p.detach().float().cpu(), ck_by_role[r].float().cpu(), atol=1e-4)
            print(f"   {n:70s} matches_ckpt={m}")
            ok = ok and m
        return {"status": "PATCHED_OK" if ok else "PATCH_FAILED", "patched": patched}
    return {"status": "DIAGNOSED"}


def load_colqwen_fixed(dtype=torch.bfloat16):
    from colpali_engine.models import ColQwen2, ColQwen2Processor
    cq = ColQwen2.from_pretrained(COLQWEN_ID, torch_dtype=dtype, device_map="cuda").eval()
    res = diagnose_and_patch(cq, apply=True)
    assert res["status"] == "PATCHED_OK", f"custom_text_proj patch failed: {res}"
    cqp = ColQwen2Processor.from_pretrained(COLQWEN_ID)
    return cq, cqp


if __name__ == "__main__":
    from colpali_engine.models import ColQwen2
    print("[fix] loading ColQwen2", COLQWEN_ID, "...", flush=True)
    cq = ColQwen2.from_pretrained(COLQWEN_ID, torch_dtype=torch.bfloat16, device_map="cuda").eval()
    res = diagnose_and_patch(cq, apply=("--diag" in sys.argv or "--patch" in sys.argv or len(sys.argv) == 1))
    print("[fix] RESULT:", res)
