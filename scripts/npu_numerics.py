#!/usr/bin/env python3
"""
NumPy model of the RK3588 NPU's number formats for the matrix products of a
Qwen3 .asmbin (Q8_0), on top of the reference of scripts/verify_ref.py:

  fp16   weights (dequantized Q8_0) and activations rounded to fp16, fp32 sums
         (what the NPU's fp16 path computes: on real inputs its products match
         exact sums of the same fp16 inputs to 1e-7)
  w8a8   int8 weights with one scale per row, int8 activations with one scale
         per token, exact integer sums (the int8 path, as RKLLM's W8A8)
  w8     int8 weights only, fp32 activations
  a8     int8 activations only, Q8_0 weights

Every projection of every layer uses the format; the embedding and the LM
head stay as in the reference. Prints the cosine and the largest difference
of the logits after the prompt against the reference.

  python3 scripts/npu_numerics.py --model models/qwen3-0.6b-q8_0.asmbin \\
      --prompt "Explain ..." fp16 w8a8
"""

import argparse
import importlib.util
import os

import numpy as np

spec = importlib.util.spec_from_file_location(
    "verify_ref", os.path.join(os.path.dirname(os.path.abspath(__file__)), "verify_ref.py"))
vr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vr)
REF_MV = vr.AsmBinModel.matvec_q8_f32


def main():
    ap = argparse.ArgumentParser(description="NPU number formats against the NumPy reference")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", required=True, help="prompt text, or a file holding it")
    ap.add_argument("formats", nargs="+", choices=["fp16", "w8a8", "w8", "a8"])
    args = ap.parse_args()
    prompt = open(args.prompt).read() if os.path.isfile(args.prompt) else args.prompt
    model = vr.AsmBinModel(args.model)
    ids = model.format_chat_prompt(prompt)
    cache = {}

    def dequant(wq, ws):
        key = ("f32", id(wq))
        if key not in cache:
            m, k = wq.shape
            cache[key] = (wq.reshape(m, k // 32, 32).astype(np.float32) * ws[:, :, None]).reshape(m, k)
        return cache[key]

    def w8(wq, ws):
        key = ("w8", id(wq))
        if key not in cache:
            w = dequant(wq, ws)
            sw = np.abs(w).max(axis=1) / 127.0
            sw[sw == 0] = 1.0
            cache[key] = (np.clip(np.rint(w / sw[:, None]), -127, 127), sw)
        return cache[key]

    def a8(x):
        sa = np.abs(x).max() / 127.0 or 1.0
        return np.clip(np.rint(x / sa), -127, 127), sa

    def mv_fp16(wq, ws, x):
        key = ("f16", id(wq))
        if key not in cache:
            cache[key] = dequant(wq, ws).astype(np.float16).astype(np.float32)
        return (cache[key] @ x.astype(np.float16).astype(np.float32)).astype(np.float32)

    def mv_w8a8(wq, ws, x):
        wi, sw = w8(wq, ws)
        xi, sa = a8(x)
        return ((wi.astype(np.int64) @ xi.astype(np.int64)) * sw * sa).astype(np.float32)

    def mv_w8(wq, ws, x):
        wi, sw = w8(wq, ws)
        return ((wi @ x.astype(np.float64)) * sw).astype(np.float32)

    def mv_a8(wq, ws, x):
        xi, sa = a8(x)
        return REF_MV(wq, ws, (xi * sa).astype(np.float32))

    formats = {"fp16": mv_fp16, "w8a8": mv_w8a8, "w8": mv_w8, "a8": mv_a8}

    def run(fmt):
        def mv(wq, ws, x):
            if fmt is None or wq is model.emb_q:
                return REF_MV(wq, ws, x)
            return formats[fmt](wq, ws, x)
        vr.AsmBinModel.matvec_q8_f32 = staticmethod(mv)
        kc = np.zeros((model.n_layers, len(ids) + 1, model.n_kv_heads, model.head_dim), dtype=np.float32)
        vc = np.zeros_like(kc)
        for p, t in enumerate(ids):
            logits = model.forward_token(t, p, kc, vc, compute_logits=(p == len(ids) - 1))
        return logits.astype(np.float64)

    ref = run(None)
    for fmt in args.formats:
        a = run(fmt)
        cos = float(a @ ref / (np.linalg.norm(a) * np.linalg.norm(ref)))
        top = "same" if np.argmax(a) == np.argmax(ref) else "different"
        print(f"{len(ids)} tokens | {fmt}: cosine {cos:.6f}, max |dlogit| {np.abs(a - ref).max():.3f}, top token {top}")


if __name__ == "__main__":
    main()
