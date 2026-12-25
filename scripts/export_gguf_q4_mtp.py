#!/usr/bin/env python3
"""
The MTP block of a Qwen4 GGUF (llama.cpp's qwen4exp: its nextn layer, after
the trunk's layers) into an MTP file for asm-llm --mtp, next to the .asmbin v7
of the same GGUF (scripts/export_gguf_q4.py).

The block drafts the token after the next one: eh_proj of [enorm(embedding of
the next token) ; hnorm(the trunk's four streams before its final mixer)] for
each stream (hnorm is one RMS norm over all of them), then one layer of full
attention with the QSA indexer and the experts, as the trunk's attention
layers, then a head mixer of its own before the trunk's LM head. The layer is
written the way export_gguf_q4.py writes an attention layer (the same v6 and
v7 descriptors and an expert table entry). The GGUF keeps the block's matrices
in Q5_K: they are repacked into asm Q5_K rows, exactly; F32 and BF16 tensors
become F32, exactly. If one of its dense matrices (projections, mixers, shared
expert, eh_proj, head mixer) has another type, or with --dense-q8, all of them
become Q8_0 rows, requantized where the GGUF has fewer bits. A draft only
chooses the token the trunk then checks, so that can cost acceptance, never a
different text.

Layout (offsets absolute in this file, 64-byte aligned):
  0    char[4] "AMTP", u32 version (1: dense rows in Q8_0; 2: of the type below)
  8    u32 dim, hyper-connection streams, their low rank, experts, experts
       used, expert dim, heads, kv heads, head dim, shared expert dim, vocab,
       flags (4: the QSA indexer, as in the v7 header)
  56   u64 offset of the v6 descriptor (16 u64), of the v7 descriptor (16
       u64), of the expert table entry (u64 gate/up, u64 down, u32 their
       types, u64 0)
  80   u64 offsets of eh_proj ([dim][2 dim]), enorm (F32 [dim]), hnorm
       (F32 [streams x dim]), the head mixer's norm (F32 [streams x dim]), its
       down ([low rank][streams x dim]) and up ([streams x dim][low rank])
  128  u64 file size
  136  u32 the GGUF's block count (the trunk's layers + 1), u32 type of the dense
       rows (0 Q8_0, 4 Q5_K)
  144  u64 CRC-32 of what was written before the header (0 in older files)
  Every norm's weight is (1 + w), as in the GGUF.

  python3 scripts/export_gguf_q4_mtp.py MODEL.gguf OUT.mtp [--dense-q8] [--exact-map MAP.json]
"""
import argparse
import importlib.util
import json
import os
import struct
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q4 = load("export_gguf_q4")
ew, em, eq = q4.ew, q4.em, q4.eq

MAGIC = b"AMTP"
HEADER = 256


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("gguf")
    ap.add_argument("out")
    ap.add_argument("--exact-map", help="write where the requantized tensors went (JSON)")
    ap.add_argument("--dense-q8", action="store_true", help="the dense matrices as Q8_0 rows (file version 1)")
    a = ap.parse_args()
    g = em.GGUF(a.gguf)
    kv = g.kv
    if kv.get("general.architecture") != "qwen4exp":
        raise SystemExit("not a qwen4exp GGUF")
    P = "qwen4exp."
    if kv.get(P + "nextn_predict_layers", 0) != 1:
        raise SystemExit("no MTP block (nextn_predict_layers != 1)")
    blocks = kv[P + "block_count"]
    dim = kv[P + "embedding_length"]
    n_heads = kv[P + "attention.head_count"]
    n_kv = kv[P + "attention.head_count_kv"]
    head_dim = kv[P + "attention.key_length"]
    n_exp = kv[P + "expert_count"]
    n_used = kv[P + "expert_used_count"]
    exp_dim = kv[P + "expert_feed_forward_length"]
    sh_dim = kv[P + "expert_shared_feed_forward_length"]
    hc = kv[P + "hyper_connection.count"]
    hc_lr = kv[P + "hyper_connection.low_rank"]
    vocab = g.tensors["token_embd.weight"][0][1]
    b = f"blk.{blocks - 1}."
    if b + "nextn.eh_proj.weight" not in g.tensors or b + "attn_q.weight" not in g.tensors:
        raise SystemExit(f"{b}: not an MTP block of full attention")
    qd = n_heads * head_dim
    hq = np.arange(qd * 2).reshape(n_heads, 2, head_dim)
    q_rows, gate_rows = hq[:, 0].reshape(-1), hq[:, 1].reshape(-1)
    dense = [b + n + ".weight" for n in
             ("attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp",
              "hc_attn_down_inject", "hc_attn_up", "hc_ffn_down_inject", "hc_ffn_up",
              "nextn.eh_proj", "nextn.hc_head_down", "nextn.hc_head_up")]
    q5 = not a.dense_q8 and all(g.tensors[n][1] == q4.Q5_K and g.tensors[n][0][0] % 256 == 0 for n in dense)

    def dense_rows(name, perm=None):
        if not q5:
            return q4.q8_rows(g, name, perm)
        d, K, M, _ = q4.raw(g, name, None)
        r = q4.q5k_to_asm(d, M, K)
        return (r if perm is None else r[perm]).tobytes()

    t0 = time.time()
    rec = [] if a.exact_map else None
    with open(a.out, "wb") as raw_out:
        out = q4.Recorder(ew.Summed(raw_out), rec)
        out.write(b"\0" * HEADER)
        d = [0] * q4.DESC
        d7 = [0] * q4.DESC
        d[0] = eq.KIND_ATTENTION
        flags7 = 0

        def put(desc, slot, data):
            desc[slot] = ew.pad64(out)
            out.write(data if isinstance(data, bytes) else np.ascontiguousarray(data).tobytes())

        put(d, 3, q4.f32(g, b + "attn_q_norm.weight"))
        put(d, 4, q4.f32(g, b + "attn_k_norm.weight"))
        d[5] = ew.pad64(out)
        out.write(dense_rows(b + "attn_q.weight", q_rows))
        out.write(dense_rows(b + "attn_k.weight"))
        out.write(dense_rows(b + "attn_v.weight"))
        out.write(dense_rows(b + "attn_q.weight", gate_rows))
        put(d, 8, dense_rows(b + "attn_output.weight"))
        if b + "indexer.q_proj.weight" in g.tensors:
            flags7 |= q4.F7_QSA
            put(d7, 12, q4.f32(g, b + "indexer.q_proj.weight"))
            put(d7, 13, q4.f32(g, b + "indexer.k_proj.weight"))
            put(d7, 14, q4.f32(g, b + "indexer.q_norm.weight"))
            put(d7, 15, q4.f32(g, b + "indexer.k_norm.weight"))
        put(d, 10, q4.f32(g, b + "ffn_gate_inp.weight"))
        d[11] = ew.pad64(out)
        out.write(dense_rows(b + "ffn_gate_shexp.weight"))
        out.write(dense_rows(b + "ffn_up_shexp.weight"))
        put(d, 12, dense_rows(b + "ffn_down_shexp.weight"))
        put(d, 13, q4.f32(g, b + "ffn_gate_inp_shexp.weight"))
        for k, part in ((0, "attn"), (3, "ffn")):
            put(d7, k, q4.f32(g, b + f"hc_{part}_norm.weight"))
            put(d7, k + 1, dense_rows(b + f"hc_{part}_down_inject.weight"))
            put(d7, k + 2, dense_rows(b + f"hc_{part}_up.weight"))
        nextn = []
        for n in ("eh_proj", "enorm", "hnorm", "hc_head_norm", "hc_head_down", "hc_head_up"):
            name = b + f"nextn.{n}.weight"
            nextn.append(ew.pad64(out))
            out.write(q4.f32(g, name).tobytes() if "norm" in n else dense_rows(name))
        off_gu = ew.pad64(out)
        for e in range(n_exp):
            rows = (e * exp_dim, (e + 1) * exp_dim)
            gm, t_g = q4.expert_matrix(g, b + "ffn_gate_exps.weight", rows)
            um, t_u = q4.expert_matrix(g, b + "ffn_up_exps.weight", rows)
            if t_g != t_u:
                raise SystemExit("gate and up of different types")
            out.write(gm)
            out.write(um)
        off_down = ew.pad64(out)
        for e in range(n_exp):
            dm, t_d = q4.expert_matrix(g, b + "ffn_down_exps.weight", (e * dim, (e + 1) * dim))
            out.write(dm)
        off_desc = ew.pad64(out)
        out.write(struct.pack(f"<{q4.DESC}Q", *d))
        off_desc7 = ew.pad64(out)
        out.write(struct.pack(f"<{q4.DESC}Q", *d7))
        off_table = ew.pad64(out)
        out.write(struct.pack("<QQIIQ", off_gu, off_down, t_g, t_d, 0))
        size = ew.pad64(out)
        hdr = struct.pack("<4sI12I", MAGIC, 2 if q5 else 1, dim, hc, hc_lr, n_exp, n_used, exp_dim, n_heads, n_kv,
                          head_dim, sh_dim, vocab, flags7)
        hdr += struct.pack("<3Q", off_desc, off_desc7, off_table)
        hdr += struct.pack("<6Q", *nextn)
        hdr += struct.pack("<QII", size, blocks, q4.TYPE_Q5_K if q5 else 0)
        hdr += struct.pack("<Q", out.f.crc)
        assert len(hdr) <= HEADER, len(hdr)
        out.seek(0)
        out.write(hdr + b"\0" * (HEADER - len(hdr)))
    if rec is not None:
        json.dump(rec, open(a.exact_map, "w"))
    name = {em.TYPE_Q4_K: "Q4_K", em.TYPE_Q8_0: "Q8_0", q4.TYPE_IQ4_XS: "IQ4_XS", q4.TYPE_Q5_K: "Q5_K"}
    print(f"{a.out}: the MTP block {b[:-1]}, dense {'Q5_K' if q5 else 'Q8_0'}, experts gate/up {name[t_g]}, down {name[t_d]}, "
          f"{size / 2**20:.1f} MiB, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
