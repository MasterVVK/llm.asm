#!/usr/bin/env python3
"""
Quality of quantized .asmbin files against the BF16 checkpoint: the weights of
each file (Q8_0, Q4_0, Q4_K; embedding, the seven projections and an untied
LM head) are dequantized into the PyTorch model, and its logits at every position of a text
are compared with those of the original weights (computed in fp32):
perplexity, mean and 99th-percentile KL divergence, and how often the top
token is the same. This measures the files, not the asm kernels (those are
checked against the Q8_0 path and the NumPy reference separately).

usage: scripts/quant_quality.py --hf-dir models/qwen3-0.6b-bf16 --text a.txt [--text b.txt]
                                [--ctx 512] [--threads 8] [--windows N] [--one-model]
                                model.asmbin [model2.asmbin ...]
"""
import argparse
import copy
import math
import os
import struct
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_weights import dequantize_q4_0_rows, dequantize_q4k_rows  # noqa: E402

HEADER = "<4sIIIIIIIIIffIIIIQQQQQQQI4s"


def align64(n):
    return (n + 63) & ~63


def dequant_q8_0(buf, M, K):
    a = np.frombuffer(buf, dtype=np.uint8).reshape(M, K + K // 16)
    q = a[:, :K].view(np.int8).astype(np.float32).reshape(M, K // 32, 32)
    d = a[:, K:].copy().view("<f2").astype(np.float32).reshape(M, K // 32, 1)
    return (q * d).reshape(M, K)


def load_asmbin(path):
    """(name, float32 [M, K]) of the embedding, the projections and an untied
    LM head, one matrix at a time."""
    data = np.memmap(path, dtype=np.uint8, mode="r")
    h = struct.unpack_from(HEADER, bytes(data[:128]), 0)
    (magic, version, dim, hidden, n_layers, n_heads, n_kv, head_dim, vocab, _, _, _, _, _, _, flags,
     _, off_emb, off_layers, stride, _, _, off_lm_head, q4_mask, _) = h
    assert magic == b"ASML" and version in (2, 4), (magic, version)
    mask = (q4_mask & 0x7F or 0x7F) if flags & 8 else 0
    q4k = bool(flags & 32)
    rs = lambda k, q4: (k // 2 + k // 16) if q4 else (k + k // 16)

    def mat(off, M, K, kind):
        buf = bytes(data[off : off + M * rs(K, kind != "q8")])
        if kind == "q8":
            return dequant_q8_0(buf, M, K)
        return dequantize_q4k_rows(buf, M, K) if kind == "q4k" else dequantize_q4_0_rows(buf, M, K)

    yield "embed", mat(off_emb, vocab, dim, "q4_0" if flags & 16 else "q8")
    qd, kvd = n_heads * head_dim, n_kv * head_dim
    names = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
             "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
    shapes = [(qd, dim), (kvd, dim), (kvd, dim), (dim, qd), (hidden, dim), (hidden, dim), (dim, hidden)]
    for l in range(n_layers):
        pos = 4 * (2 * dim + 2 * head_dim)
        for i, (name, (M, K)) in enumerate(zip(names, shapes)):
            pos = align64(pos)
            kind = ("q4k" if q4k else "q4_0") if mask >> i & 1 else "q8"
            yield f"{l}.{name}", mat(off_layers + l * stride + pos, M, K, kind)
            pos += M * rs(K, kind != "q8")
    if off_lm_head:
        yield "lm_head", mat(off_lm_head, vocab, dim, "q8")


def load_into(model, w):
    """Copy the (name, array) pairs of load_asmbin into the model; when tied,
    the LM head is the embedding."""
    with torch.no_grad():
        for key, arr in w:
            if key in ("embed", "lm_head"):
                (model.model.embed_tokens if key == "embed" else model.lm_head).weight.copy_(torch.from_numpy(arr))
                continue
            l, name = key.split(".", 1)
            mod = model.model.layers[int(l)]
            for part in name.split("."):
                mod = getattr(mod, part)
            mod.weight.copy_(torch.from_numpy(arr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True)
    ap.add_argument("--text", action="append", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--windows", type=int, default=0,
                    help="only this many windows, spread evenly over all of them (0 = all)")
    ap.add_argument("--one-model", action="store_true",
                    help="one model in memory (Qwen3-8B): keep the BF16 log-probabilities of all "
                         "windows (windows x ctx x vocab x 4 bytes) and load the files in turn")
    ap.add_argument("models", nargs="+")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    tok = AutoTokenizer.from_pretrained(args.hf_dir)
    chunks = []
    for path in args.text:
        ids = tok.encode(open(path, encoding="utf-8").read(), add_special_tokens=False)
        chunks += [ids[i : i + args.ctx] for i in range(0, len(ids) - 1, args.ctx) if len(ids[i : i + args.ctx]) > 1]
    if 0 < args.windows < len(chunks):
        chunks = [chunks[i * len(chunks) // args.windows] for i in range(args.windows)]
    n_tok = sum(len(c) - 1 for c in chunks)
    print(f"{len(chunks)} chunks, {n_tok} predicted tokens (ctx {args.ctx})", flush=True)

    base = AutoModelForCausalLM.from_pretrained(args.hf_dir, torch_dtype=torch.float32).eval()
    names = [os.path.basename(path) for path in args.models]
    stats = {name: {"nll": 0.0, "kld": [], "same": 0} for name in ["BF16"] + names}

    def logprobs(m, c):
        return torch.log_softmax(m(torch.tensor([c])).logits[0, :-1].float(), -1)

    def score(name, c, pb, pq):
        tgt = torch.tensor(c[1:])
        st = stats[name]
        st["nll"] += float(-pq[torch.arange(len(tgt)), tgt].sum())
        if pb is not None:
            st["kld"].append((pb.exp() * (pb - pq)).sum(-1))
            st["same"] += int((pb.argmax(-1) == pq.argmax(-1)).sum())

    with torch.no_grad():
        if args.one_model:              # BF16 first, then each file's weights in the same model
            base_lp = [logprobs(base, c) for c in chunks]
            for c, pb in zip(chunks, base_lp):
                score("BF16", c, None, pb)
            for path, name in zip(args.models, names):
                load_into(base, load_asmbin(path))
                for c, pb in zip(chunks, base_lp):
                    score(name, c, pb, logprobs(base, c))
        else:                           # one copy of the model per file, chunk by chunk
            models = []
            for path, name in zip(args.models, names):
                m = copy.deepcopy(base)
                load_into(m, load_asmbin(path))
                models.append((name, m))
            for c in chunks:
                pb = logprobs(base, c)
                score("BF16", c, None, pb)
                for name, m in models:
                    score(name, c, pb, logprobs(m, c))
    print(f"{'BF16 (fp32 compute)':32s} PPL {math.exp(stats['BF16']['nll'] / n_tok):8.3f}")
    for name in names:
        st = stats[name]
        kd = torch.cat(st["kld"])
        print(f"{name:32s} PPL {math.exp(st['nll'] / n_tok):8.3f}  KLD mean {float(kd.mean()):.5f} "
              f"p99 {float(kd.quantile(0.99)):.4f}  top-1 same {100 * st['same'] / n_tok:.2f}%")


if __name__ == "__main__":
    main()
