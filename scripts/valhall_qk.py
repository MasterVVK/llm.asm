#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""
The GPU expert kernels of aarch64/shaders/KERNELS.md (aarch64/shaders/mm_qk.vasm),
checked offline:

  - make_rows: random asm Q4_K, Q5_K or IQ4_XS rows (scripts/export_weights.py's
    and scripts/export_gguf_q4.py's layouts);
  - cpu_repack: the CPU's 4-row repack of them (repack_q4k_4x4, repack_q5k_4x4,
    repack_iq4xs_4x4);
  - gpu_tiles: the G4K / G5K / G8 tiles made from that repack, as the copy
    thread makes them;
  - quantize_x: the CPU's int8 activations (quantize_core), bit for bit;
  - reference: the CPU batch kernels' float steps, bit for bit
    (reference_iq4: matmul_iq4xs_4x4b_*'s);
  - batch_buffers: the rows with their scale tables, the padding and the work
    list of a batch of experts (group_rows: the grouped rows of section 4);
  - the kernel run in the emulator on them, compared with the reference bit for
    bit; with --scatter the -DOUT=scatter form into a row table (section 13);
  - with --write, the files of a case for gputest's kq mode on the board
    (KERNELS.md section 11) and the expected time of its dispatch.

--extreme (iq4) draws edge values instead of typical ones: codes at the grid's
ends (kv -127, 113), scales -32 and 31, fp16 d subnormal, huge, zero and of
either sign, activation blocks of one magnitude (every int8 +-127), tiny ones
(subnormal x and xs: inv = +inf), huge ones (to 1e24) and zeros.

  python3 -I scripts/valhall_qk.py [--type q4k|q5k|iq4] [--M 128] [--K 512] [--slots 5,12,1] [--seed 1]
      [--extreme] [--scatter] [--write PREFIX [--emulate]]
"""

import argparse
import os
import sys

import numpy as np

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import valhall_asm as va  # noqa: E402
import valhall_emu as ve  # noqa: E402

ROOT = os.path.dirname(HERE)
KERNEL = os.path.join(ROOT, 'aarch64', 'shaders', 'mm_qk.vasm')
REC = {'q4k': 1536, 'q5k': 1792, 'iq4': 2304}     # bytes of a sub-block record of a 64-row tile
f32 = np.float32
# iq4_kv (aarch64/matmuliq.s): the IQ4_NL grid, the int8 weight of each 4-bit code
KV = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)


def fmul32(a, b):
    """a * b rounded once to float32 (the product of two float32 is exact in float64)."""
    return (np.asarray(a, f32).astype(np.float64) * np.asarray(b, f32).astype(np.float64)).astype(f32)


# ---- weights -------------------------------------------------------------------

def make_rows(kind, M, K, rng):
    """Random asm rows [M][bytes]: Q4_K = packed codes (K/2), then a 16-byte header per
    super-block (fp16 d, fp16 dmin, (sc & 15) | (m & 15) << 4 x 8, u32 of the high bits);
    Q5_K = the Q4_K row of the low 4 bits, then 32 bytes of fifth bits per super-block."""
    nsb = K // 256
    q = rng.integers(0, 16, (M, K), dtype=np.uint8)
    sc = rng.integers(0, 64, (M, nsb, 8), dtype=np.uint32)
    mn = rng.integers(0, 64, (M, nsb, 8), dtype=np.uint32)
    d = (rng.random((M, nsb)) * 3e-3 + 1e-5).astype(np.float16)
    dm = (rng.random((M, nsb)) * 3e-3 + 1e-5).astype(np.float16)
    qq = q.reshape(M, K // 64, 2, 32)
    packed = (qq[:, :, 0, :] | (qq[:, :, 1, :] << 4)).astype(np.uint8).reshape(M, K // 2)
    hdr = np.zeros((M, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:2] = d.astype('<f2').view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 2:4] = dm.astype('<f2').view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 4:12] = ((sc & 15) | ((mn & 15) << 4)).astype(np.uint8)
    sh = np.arange(8, dtype=np.uint32) * 2
    hi = np.sum(((sc >> 4) & 3) << sh, axis=-1) + np.sum(((mn >> 4) & 3) << (sh + 16), axis=-1)
    hdr[:, :, 12:16] = hi.astype('<u4').view(np.uint8).reshape(M, nsb, 4)
    rows = np.concatenate([packed, hdr.reshape(M, nsb * 16)], axis=1)
    if kind == 'q4k':
        return rows
    # fifth bits: [row][sb][pair][first/second sub-block][j]; byte b of part P holds, for
    # k-group kg = 4 P + k and j = 4 kg + b, the first's at bit 2k and the second's at 2k + 1
    f = rng.integers(0, 2, (M, nsb, 4, 2, 32), dtype=np.uint32)
    h = np.zeros((M, nsb, 4, 2, 4), dtype=np.uint32)
    for part in range(2):
        for k in range(4):
            j = 4 * (4 * part + k) + np.arange(4)
            h[:, :, :, part, :] |= (f[:, :, :, 0, j] << (2 * k)) | (f[:, :, :, 1, j] << (2 * k + 1))
    return np.concatenate([rows, h.astype(np.uint8).reshape(M, K // 8)], axis=1)


def decode_rows(kind, rows, M, K):
    """-> codes q [M, K] (0..15 or 0..31), sc, m [M, K/32] (0..63), d, dmin [M, K/256] (f32)."""
    nsb = K // 256
    packed = rows[:, :K // 2].reshape(M, K // 64, 32)
    q = np.stack([packed & 15, packed >> 4], axis=2).reshape(M, K).astype(np.uint8)
    h = np.ascontiguousarray(rows[:, K // 2:K // 2 + K // 16]).reshape(M, nsb, 16)
    d = h[:, :, 0:2].copy().view('<f2')[..., 0].astype(f32)
    dm = h[:, :, 2:4].copy().view('<f2')[..., 0].astype(f32)
    b = h[:, :, 4:12].astype(np.uint32)
    hb = h[:, :, 12:16].copy().view('<u4').astype(np.uint32)
    sh = np.arange(8, dtype=np.uint32) * 2
    sc = (b & 15) | (((hb >> sh) & 3) << 4)
    mn = (b >> 4) | (((hb >> (sh + 16)) & 3) << 4)
    if kind == 'q5k':
        hh = rows[:, K // 2 + K // 16:].reshape(M, nsb, 4, 2, 4).astype(np.uint32)
        f = np.zeros((M, nsb, 4, 2, 32), dtype=np.uint8)
        for part in range(2):
            for k in range(4):
                j = 4 * (4 * part + k) + np.arange(4)
                f[:, :, :, 0, j] = (hh[:, :, :, part, :] >> (2 * k)) & 1
                f[:, :, :, 1, j] = (hh[:, :, :, part, :] >> (2 * k + 1)) & 1
        q = q + (f.reshape(M, K) << 4)
    return q, sc.reshape(M, K // 32), mn.reshape(M, K // 32), d, dm


def cpu_repack(kind, rows, M, K):
    """repack_q4k_4x4 / repack_q5k_4x4 (aarch64/matmulq4.s): per group of 4 rows and
    super-block, [64: the headers rearranged][per block pair: 8 k-groups x (rows 0..3 x 4
    bytes), and for Q5_K H0, H1: rows 0..3 x 4 bytes of the pair's fifth-bit parts 0, 1]."""
    nsb = K // 256
    _, sc, mn, _, _ = decode_rows('q4k', rows, M, K)
    sc, mn = sc.reshape(M, nsb, 8), mn.reshape(M, nsb, 8)
    h = np.ascontiguousarray(rows[:, K // 2:K // 2 + K // 16]).reshape(M, nsb, 16)
    packed = rows[:, :K // 2].reshape(M, nsb, 4, 8, 4)          # [row][sb][pair][kg][byte]
    pair_bytes = 160 if kind == 'q5k' else 128
    out = np.zeros((M // 4, nsb, 64 + 4 * pair_bytes), dtype=np.uint8)
    for g in range(M // 4):
        r4 = slice(4 * g, 4 * g + 4)
        s, m = sc[r4], mn[r4]                                    # [4 rows][nsb][8]
        # byte p of a 16-byte vector: sub-block j = p // 4 (+ 4), row r = p % 4
        v0 = (s[:, :, 0:4] | ((m[:, :, 0:4] >> 4) << 6)).transpose(1, 2, 0).reshape(nsb, 16)
        v1 = (s[:, :, 4:8] | ((m[:, :, 4:8] >> 4) << 6)).transpose(1, 2, 0).reshape(nsb, 16)
        v2 = ((m[:, :, 0:4] & 15) | ((m[:, :, 4:8] & 15) << 4)).transpose(1, 2, 0).reshape(nsb, 16)
        v3 = np.concatenate([h[r4, :, 0:2].transpose(1, 0, 2).reshape(nsb, 8),
                             h[r4, :, 2:4].transpose(1, 0, 2).reshape(nsb, 8)], axis=1)
        out[g, :, 0:64] = np.concatenate([v0, v1, v2, v3], axis=1)
        kg = packed[r4].transpose(1, 2, 3, 0, 4).reshape(nsb, 4, 128)  # [sb][pair][kg x rows x 4]
        if kind == 'q4k':
            out[g, :, 64:] = kg.reshape(nsb, 512)
        else:
            hb = rows[r4, K // 2 + K // 16:].reshape(4, nsb, 4, 2, 4)   # [row][sb][pair][part][b]
            hp = hb.transpose(1, 2, 3, 0, 4).reshape(nsb, 4, 32)       # [sb][pair][H0: rows x 4, H1]
            out[g, :, 64:] = np.concatenate([kg, hp], axis=2).reshape(nsb, 640)
    return out.reshape(-1)


def gpu_tiles(kind, cpu, M, K):
    """The G4K / G5K tiles (KERNELS.md sections 2 and 3) made from the CPU repack: per 4-row
    group (one lane) and super-block, the headers give Sj and Mj (Q4K_DECODE, Q4K_SM2), the
    k-groups the codes of each sub-block, regrouped 8 consecutive weights per word, and for
    Q5_K H0, H1 the fifth-bit words F."""
    nsb, G, T, S = K // 256, M // 4, M // 64, K // 32
    pair_bytes = 160 if kind == 'q5k' else 128
    src = cpu.reshape(G, nsb, 64 + 4 * pair_bytes)
    # Q4K_DECODE: sc and m bytes [j][r], d and dmin of rows 0..3
    v0, v1, v2 = (src[:, :, 16 * i:16 * i + 16].astype(np.uint32) for i in range(3))
    sc = np.concatenate([v0 & 0x3F, v1 & 0x3F], axis=2).reshape(G, nsb, 8, 4)
    mn = np.concatenate([((v0 >> 6) << 4) | (v2 & 15), ((v1 >> 6) << 4) | (v2 >> 4)], axis=2).reshape(G, nsb, 8, 4)
    dd = np.ascontiguousarray(src[:, :, 48:64]).view('<f2').astype(f32)        # [G][sb][d 0..3, dmin 0..3]
    # Q4K_SM2: Sj = f32(sc) * d, Mj = f32(m) * dmin, per row
    Sj = fmul32(sc.astype(f32), dd[:, :, None, 0:4]).reshape(T, 16, S, 4)
    Mj = fmul32(mn.astype(f32), dd[:, :, None, 4:8]).reshape(T, 16, S, 4)
    pairs = src[:, :, 64:].reshape(G, nsb, 4, pair_bytes)
    # row r's packed group of a pair: byte 4 kg + b = k-group kg's byte 4 r + b
    c = pairs[..., :128].reshape(G, nsb, 4, 8, 4, 4).transpose(0, 1, 2, 4, 3, 5).reshape(G, nsb, 4, 4, 32)
    q = np.stack([c & 15, c >> 4], axis=3)                     # [G][sb][pair][sub-block of the pair][row][32]
    w = q.reshape(G, S, 4, 4, 2, 4)                            # [G][s][row][n][low/high 4][b]
    g16 = (w[..., 0, :] | (w[..., 1, :] << 4))                 # byte 4 n + b of the row's 16
    codes = g16.reshape(T, 16, S, 2, 2, 2, 8).transpose(0, 2, 5, 3, 1, 4, 6).reshape(T, S, 1024)
    parts = [codes] + [x.transpose(0, 2, 1, 3).copy().view(np.uint8).reshape(T, S, 256) for x in (Sj, Mj)]
    if kind == 'q5k':
        # value i = 16 P + 4 k + b of a pair's sub-block o: bit 2k + o of byte b of part P (H0, H1);
        # F's bit 8 b + 2 n + l holds weight 8 n + 4 l + b
        hp = pairs[..., 128:].reshape(G, nsb, 4, 2, 4, 4).astype(np.uint32)   # [G][sb][pair][P][row][b]
        i = np.arange(32)
        sel = hp.transpose(3, 5, 0, 1, 2, 4)[i // 16, i % 4]                 # [i][G][sb][pair][row]
        pos = (8 * (i % 4) + 2 * (i // 8) + (i // 4) % 2).astype(np.uint32)
        F = np.stack([(((sel >> (2 * ((i // 4) % 4) + o).astype(np.uint32)[:, None, None, None, None]) & 1)
                       << pos[:, None, None, None, None]).sum(axis=0, dtype=np.uint32) for o in (0, 1)], axis=3)
        parts.append(F.reshape(T, 16, S, 4).transpose(0, 2, 1, 3).copy().view(np.uint8).reshape(T, S, 256))
    return np.concatenate(parts, axis=2).reshape(-1)


# ---- IQ4_XS gate/up: G8 (KERNELS.md section 14) ---------------------------------------

def make_rows_iq4(M, K, rng, extreme=False):
    """Random asm IQ4_XS rows [M][K/2 + K/16] (scripts/export_gguf_q4.py iq4xs_to_asm): the codes
    packed as the Q4_K rows' (per pair of sub-blocks, byte j = code j of the first | code j of
    the second << 4), then per super-block 16 bytes: fp16 d, the 8 signed scales sc_j = ls - 32
    (int8), 6 zero bytes. Typical: |d| log-uniform in 2^-20 .. 2^-8 (fp16 subnormals included,
    as in real experts, where d = max scale / 32), either sign. extreme: codes mostly 0 and 15
    (kv -127 and 113), scales mostly -32 and 31, d subnormal, huge (to 65504), zero, the
    smallest normals, typical or any finite, of either sign; every 8th row's d all subnormal."""
    nsb = K // 256
    if extreme:
        q = np.where(rng.random((M, K)) < 0.6, rng.choice(np.array([0, 15], np.uint8), (M, K)),
                     rng.integers(0, 16, (M, K), dtype=np.uint8)).astype(np.uint8)
        sc = np.where(rng.random((M, nsb, 8)) < 0.5, rng.choice(np.array([-32, 31]), (M, nsb, 8)),
                      rng.integers(-32, 32, (M, nsb, 8)))
        kind = rng.integers(0, 6, (M, nsb))
        kind[::8] = 0                       # every 8th row all subnormal: with tiny x, subnormal outputs
        bits = np.select([kind == 0, kind == 1, kind == 2, kind == 3, kind == 4],
                         [rng.integers(1, 0x400, (M, nsb)),           # subnormal
                          rng.integers(0x7800, 0x7C00, (M, nsb)),     # 32768 .. 65504
                          np.zeros((M, nsb), np.int64),               # zero
                          rng.integers(0x400, 0x800, (M, nsb)),       # the smallest normals
                          rng.integers(0x1000, 0x2400, (M, nsb))],    # 2^-11 .. 2^-6
                         rng.integers(1, 0x7C00, (M, nsb)))           # any finite
    else:
        q = rng.integers(0, 16, (M, K), dtype=np.uint8)
        sc = rng.integers(-32, 32, (M, nsb, 8))
        bits = np.exp2(rng.uniform(-20, -8, (M, nsb))).astype(np.float16).view(np.uint16).astype(np.int64)
    d = (bits | (rng.integers(0, 2, (M, nsb)) << 15)).astype(np.uint16).view(np.float16)
    qq = q.reshape(M, K // 64, 2, 32)
    packed = (qq[:, :, 0, :] | (qq[:, :, 1, :] << 4)).astype(np.uint8).reshape(M, K // 2)
    hdr = np.zeros((M, nsb, 16), dtype=np.uint8)
    hdr[:, :, 0:2] = d.astype('<f2').view(np.uint8).reshape(M, nsb, 2)
    hdr[:, :, 2:10] = sc.astype(np.int8).view(np.uint8)
    return np.concatenate([packed, hdr.reshape(M, nsb * 16)], axis=1)


def decode_iq4(rows, M, K):
    """asm IQ4_XS rows -> codes q [M, K] (0..15), signed scales sc [M, K/32], d [M, K/256] (f32)."""
    nsb = K // 256
    packed = rows[:, :K // 2].reshape(M, K // 64, 32)
    q = np.stack([packed & 15, packed >> 4], axis=2).reshape(M, K).astype(np.uint8)
    h = np.ascontiguousarray(rows[:, K // 2:]).reshape(M, nsb, 16)
    d = h[:, :, 0:2].copy().view('<f2')[..., 0].astype(f32)
    sc = h[:, :, 2:10].copy().view(np.int8).astype(np.int32)
    return q, sc.reshape(M, K // 32), d


def cpu_repack_iq4(rows, M, K):
    """repack_iq4xs_4x4 (aarch64/matmuliq.s): per group of 4 rows and super-block, 64 bytes of
    headers [sc_j of rows 0..3 as bytes [j][r], j < 4 then j >= 4][fp16 d of rows 0..3][zeros],
    then the 4 rows' codes as repack_q4k_4x4 lays them (4 block pairs x 8 k-groups x rows
    0..3 x 4 bytes): 576 bytes."""
    nsb = K // 256
    h = np.ascontiguousarray(rows[:, K // 2:]).reshape(M, nsb, 16)
    packed = rows[:, :K // 2].reshape(M, nsb, 4, 8, 4)                   # [row][sb][pair][kg][byte]
    out = np.zeros((M // 4, nsb, 576), dtype=np.uint8)
    for g in range(M // 4):
        r4 = slice(4 * g, 4 * g + 4)
        out[g, :, 0:32] = h[r4, :, 2:10].transpose(1, 2, 0).reshape(nsb, 32)   # byte 4 j + r
        out[g, :, 32:40] = h[r4, :, 0:2].transpose(1, 0, 2).reshape(nsb, 8)
        out[g, :, 64:] = packed[r4].transpose(1, 2, 3, 0, 4).reshape(nsb, 512)
    return out.reshape(-1)


def gpu_tiles_iq4(cpu, M, K):
    """The G8 tiles (KERNELS.md section 14) made from the CPU repack, as the tile maker makes
    them: per 4-row group (lane L = g % 16 of tile g / 16) and super-block, the headers give
    S_j of rows 0..3 as IQ4X_S2 forms them (sxtl and scvtf of sc_j, fcvtl of d, fmul); the
    k-groups give the codes of each sub-block (2 p: the low nibbles of pair p, 2 p + 1 the
    high ones), looked up in kv (TBL). The record of sub-block s (2304 bytes) holds at
    + 256 (4 h + r) + 16 L the 16 int8 of row 4 L + r for k = 32 s + 16 h .. + 15, in k
    order, and at + 2048 + 16 L the f32 S_j of rows 4 L .. 4 L + 3."""
    nsb, G, T, S = K // 256, M // 4, M // 64, K // 32
    src = cpu.reshape(G, nsb, 576)
    sc = np.ascontiguousarray(src[:, :, 0:32]).view(np.int8).reshape(G, nsb, 8, 4)    # [G][sb][j][r]
    d = np.ascontiguousarray(src[:, :, 32:40]).view('<f2').astype(f32)               # [G][sb][r]
    Sj = fmul32(sc.astype(f32), d[:, :, None, :]).reshape(T, 16, S, 4)
    # row r's packed group of a pair: byte 4 kg + b = k-group kg's byte 4 r + b
    c = src[:, :, 64:].reshape(G, nsb, 4, 8, 4, 4).transpose(0, 1, 2, 4, 3, 5).reshape(G, nsb, 4, 4, 32)
    q = np.stack([c & 15, c >> 4], axis=3)                     # [G][sb][pair][low/high][row][32]
    v = KV[q].view(np.uint8).reshape(T, 16, S, 4, 2, 16)       # [T][L][s][row][h][16]
    w = v.transpose(0, 2, 4, 3, 1, 5).reshape(T, S, 2048)      # chunk 4 h + r, lane L at + 16 L
    s8 = Sj.transpose(0, 2, 1, 3).copy().view(np.uint8).reshape(T, S, 256)
    return np.concatenate([w, s8], axis=2).reshape(-1)


def tile_values_iq4(tiles, M, K):
    """The int8 weights [M, K] and S_j [M, K/32] (f32) that G8 tiles hold (to check a repack)."""
    t = tiles.reshape(M // 64, K // 32, 2304)
    w = t[:, :, :2048].reshape(M // 64, K // 32, 2, 4, 16, 16)            # [T][s][h][r][L][16]
    vals = w.transpose(0, 4, 3, 1, 2, 5).reshape(M, K).view(np.int8)     # [T][L][r][s][h][16]
    S = t[:, :, 2048:].copy().view(f32).reshape(M // 64, K // 32, 16, 4).transpose(0, 2, 3, 1)
    return vals, S.reshape(M, K // 32)


def reference_iq4(q, sc, d, xq, xs):
    """The CPU batch kernels on the IQ4_XS repack (matmul_iq4xs_4x4b_*: MM4X4BIQ4, and the
    _u forms' same steps): from acc = +0, per sub-block s in order, S_j = fmul(f32(sc),
    f32(d)) (IQ4X_S2), isum = the int32 sum of kv[q] * x (TBL, SDOT), t = fmul(S_j, xs) and
    acc = fma(f32(isum), t, acc) (fmla). No minimum term."""
    M, K = q.shape
    S = fmul32(sc.astype(f32), np.repeat(d, 8, axis=1))
    isum = np.einsum('isk,psk->pis', KV[q].reshape(M, K // 32, 32).astype(np.int64),
                     xq.reshape(-1, K // 32, 32).astype(np.int64))
    acc = np.zeros((xq.shape[0], M), dtype=f32)
    for s in range(K // 32):
        t = fmul32(S[None, :, s], xs[:, s][:, None])
        acc = ve.fma32(isum[:, :, s].astype(f32), t, acc)
    return acc


def make_x_extreme(n, K, rng):
    """Activations [n][K] whose blocks of 32 are, at random: typical; of one magnitude with
    random signs (every int8 +-127); tiny (to 1e-45: subnormal x, inv = +inf, xs subnormal or
    0); huge (1e18 .. 1e24, no overflow downstream); zeros; one nonzero value. The last slot's
    blocks are all tiny (to 1e-39), so its outputs in rows of small Sj come out subnormal."""
    B = K // 32
    kind = rng.integers(0, 6, (n, B))
    kind[-1] = 2
    top = np.full((n, B, 1), -36.0)
    top[-1] = -39.0
    x = rng.standard_normal((n, B, 32)) * 4
    sign = np.where(rng.random((n, B, 32)) < 0.5, -1.0, 1.0)
    one = np.zeros((n, B, 32))
    one[np.arange(n)[:, None], np.arange(B)[None, :], rng.integers(0, 32, (n, B))] = 1
    picks = {1: sign * 10.0 ** rng.uniform(-3, 3, (n, B, 1)),
             2: rng.standard_normal((n, B, 32)) * 10.0 ** rng.uniform(-45, top),
             3: rng.standard_normal((n, B, 32)) * 10.0 ** rng.uniform(18, 24, (n, B, 1)),
             4: np.zeros((n, B, 32)),
             5: one * rng.standard_normal((n, B, 1)) * 10.0 ** rng.uniform(-3, 3, (n, B, 1))}
    for k, val in picks.items():
        x = np.where((kind == k)[..., None], val, x)
    return x.reshape(n, K).astype(f32)


# ---- activations ---------------------------------------------------------------

def quantize_x(x):
    """quantize_core: per block of 32, xs = max|x| * f32(1/127), int8 = round-half-even(
    x * (127 / max|x|)) in [-127, 127], xf = f32(sum of the int8) * xs."""
    P, K = x.shape
    b = x.astype(f32).reshape(P, K // 32, 32)
    amax = np.max(np.abs(b), axis=-1)
    xs = fmul32(amax, f32(1 / 127))
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        inv = np.where(amax > 0, f32(127) / amax, f32(0)).astype(f32)   # +inf for max |x| < 2^-121
        v = (b * inv[..., None]).astype(f32)
    xq = np.clip(np.where(np.isnan(v), f32(0), np.rint(v)), -127, 127).astype(np.int8)   # fcvtns: NaN -> 0
    xf = fmul32(np.sum(xq.astype(np.int32), axis=-1).astype(f32), xs)
    return xq.reshape(P, K), xs, xf


def reference(q, sc, mn, d, dm, xq, xs, xf):
    """The CPU batch kernels: out[p][i] = the sub-blocks' steps of KERNELS.md section 1."""
    M, K = q.shape
    S = fmul32(sc.astype(f32), np.repeat(d, 8, axis=1))
    Mj = fmul32(mn.astype(f32), np.repeat(dm, 8, axis=1))
    isum = np.einsum('isk,psk->pis', q.reshape(M, K // 32, 32).astype(np.int64),
                     xq.reshape(-1, K // 32, 32).astype(np.int64))
    acc = np.zeros((xq.shape[0], M), dtype=f32)
    for s in range(K // 32):
        t = fmul32(S[None, :, s], xs[:, s][:, None])
        acc = ve.fma32(isum[:, :, s].astype(f32), t, acc)
        acc = ve.fma32(-Mj[None, :, s], xf[:, s][:, None], acc)
    return acc


# ---- a batch -------------------------------------------------------------------

def group_rows(xq, xs, xf):
    """Slots' quantized rows [n][K] (n a multiple of 4) -> the grouped rows of KERNELS.md
    section 4: per group of 4 slots their 4 rows of moe_q8_item's layout (int8, xs, xf), then
    the group's scale table (per sub-block xs, xf of the 4 slots)."""
    n, K = xq.shape
    rows = np.concatenate([xq.view(np.uint8), xs.astype(f32).view(np.uint8), xf.astype(f32).view(np.uint8)],
                          axis=1).reshape(n // 4, 4 * (K + K // 4))
    tab = np.stack([xs, xf], axis=2).astype(f32).reshape(n // 4, 4, K // 32, 2).transpose(0, 2, 1, 3)
    return np.concatenate([rows, tab.reshape(n // 4, -1).view(np.uint8)], axis=1).reshape(-1)


def batch_buffers(kind, experts, K, M):
    """experts: list of (tiles, xq, xs, xf) per expert. -> the rows buffer (per group of 4
    slots: the 4 rows of moe_q8_item's layout, then the group's scale table), the work list,
    the slot bytes, the first slot of each expert, the number of slots, the workgroups. An
    expert's slots are padded to a multiple of 4 with its last row. The work list has an
    entry per warp (tile, 4 slots), by expert, then tile, then slots, and empty entries that
    fill the last workgroup."""
    tile = (K // 32) * REC[kind]
    groups, work, slot, firsts = [], [], [], []
    nslot = off = 0
    for tiles, xq, xs, xf in experts:
        n = xq.shape[0]
        idx = list(range(n)) + [n - 1] * (-n % 4)
        firsts.append(nslot)
        groups.append(group_rows(xq[idx], xs[idx], xf[idx]))
        for T in range(M // 64):
            for g0 in range(0, len(idx), 4):
                work.append((off + T * tile, nslot + g0, 4, 64 * T))
        slot.append(tiles)
        off += len(tiles)
        nslot += len(idx)
    work += [(0, 0, 0, 0)] * (-len(work) % 4)
    wgs = len(work) // 4
    return (np.concatenate(groups), np.array(work, dtype=np.uint32).reshape(-1), np.concatenate(slot),
            firsts, nslot, wgs)


def fau_u6(kind):
    """u6, the weight bytes per iteration (2 records). mm_iq4_gu does not read it (its step is
    its own), so it gets mm_q4k_gu's value: the gate/up dispatch's FAU is the same table."""
    return 2 * REC['q4k' if kind == 'iq4' else kind]


def run_kernel(kind, experts, K, M, rowtab=None, out_rows=0, u56=None):
    """The kernel in the emulator on a batch -> out [slots][M] f32, the first slot of each
    expert. With rowtab (u32 per slot: -DOUT=scatter) the output has out_rows rows of
    0xDEADBEEF, slot p's going to row rowtab[p]. u56: other values of u5, u6 (iq4 reads
    neither)."""
    scatter = rowtab is not None
    prog = va.assemble_file(KERNEL, {'K': K, 'TYPE': kind, 'OUT': 'scatter' if scatter else 'slots'}, 'mm_qk')
    meta = {'regs': '64', 'preload_mask': hex(prog.preload_mask()), 'wg_size': '64 1 1'}
    rows, work, slot, firsts, nslot, wgs = batch_buffers(kind, experts, K, M)
    nout = out_rows if scatter else nslot
    mem = ve.Memory()
    out = mem.alloc(4 * nout * M)
    mem.fill_u32(out, np.full(nout * M, 0xDEADBEEF, dtype=np.uint32))
    ins = (slot, rows, work.view(np.uint8)) + ((rowtab.astype('<u4').view(np.uint8),) if scatter else ())
    bufs = [mem.alloc(len(b)) for b in ins]
    for addr, b in zip(bufs, ins):
        mem.write(addr, b)
    entries = len(work) // 4
    u5, u6 = u56 or (0x0F0F0F0F | (0x10101010 << 32), fau_u6(kind))
    fau = [out, bufs[0], bufs[1], bufs[2], M | (entries << 32), u5, u6, 64] + bufs[3:]
    ve.emulator_for(prog.code(), meta).run((wgs, 1, 1), fau, mem)
    return mem.u32(out, nout * M).view(f32).reshape(nout, M), firsts


def scatter_rows(slots, seed):
    """A per-slot row table like the engine's into buf_my[t][j] (KERNELS.md section 13): each
    pair of the batch at its own row of a larger output, in no order; an expert's padding
    slots at its last pair's row. -> (the table, u32 per padded slot; the rows of the
    output; each expert's pair rows)."""
    rng = np.random.default_rng(seed + 1000)
    pairs = sum(slots)
    out_rows = pairs + pairs // 4 + 3                    # rows no pair has stay 0xDEADBEEF
    rows = rng.permutation(out_rows)[:pairs]
    table, per_expert, k = [], [], 0
    for n in slots:
        mine = rows[k:k + n]
        k += n
        per_expert.append(mine)
        table += list(mine) + [mine[-1]] * (-n % 4)
    return np.array(table, dtype=np.uint32), out_rows, per_expert


def tile_codes(kind, tiles, M, K):
    """The codes [M, K] that G4K / G5K tiles hold (to check a repack)."""
    t = tiles.reshape(M // 64, K // 32, REC[kind])
    b8 = t[:, :, :1024].reshape(M // 64, K // 32, 2, 2, 16, 2, 8)            # [T][s][h][pair][L][row][8]
    b8 = b8.transpose(0, 4, 3, 5, 1, 2, 6).reshape(M // 64, 16, 2, 2, K // 32, 2, 2, 4)
    codes = np.stack([b8 & 15, b8 >> 4], axis=-2).reshape(M, K)           # [row][s][h][w][low/high][b]
    if kind == 'q5k':
        F = t[:, :, 1536:].copy().view('<u4').reshape(M // 64, K // 32, 16, 4).transpose(0, 2, 3, 1)
        bits = (F[..., None] >> np.array([8 * b + 2 * n + l for n in range(4) for l in range(2)
                                          for b in range(4)], dtype=np.uint32)) & 1
        codes = codes + (bits.reshape(M, K) << 4)
    return codes


def make_batch(kind, M, K, slots, seed, extreme=False):
    """Random experts with the given pair counts -> [(tiles, xq, xs, xf)], the reference
    outputs of each expert's pairs, and whether every repack kept the codes (iq4: the int8
    weights and S_j). extreme: iq4's edge values (make_rows_iq4, make_x_extreme)."""
    rng = np.random.default_rng(seed)
    experts, refs, codes_ok = [], [], True
    for n in slots:
        if kind == 'iq4':
            rows = make_rows_iq4(M, K, rng, extreme)
            q, sc, d = decode_iq4(rows, M, K)
            tiles = gpu_tiles_iq4(cpu_repack_iq4(rows, M, K), M, K)
            vals, S = tile_values_iq4(tiles, M, K)
            Sref = fmul32(sc.astype(f32), np.repeat(d, 8, axis=1))
            codes_ok &= bool((vals == KV[q]).all()) and bool((S.view(np.uint32) == Sref.view(np.uint32)).all())
            if extreme:
                x = make_x_extreme(n, K, rng)
            else:
                x = (rng.standard_normal((n, K)) * rng.random((n, 1)) * 4).astype(f32)
                x[:, :32] = 0                                    # a block of zeros: xs = 0
            xq, xs, xf = quantize_x(x)
            experts.append((tiles, xq, xs, xf))
            refs.append(reference_iq4(q, sc, d, xq, xs))
            continue
        rows = make_rows(kind, M, K, rng)
        q, sc, mn, d, dm = decode_rows(kind, rows, M, K)
        tiles = gpu_tiles(kind, cpu_repack(kind, rows, M, K), M, K)
        codes_ok &= bool((tile_codes(kind, tiles, M, K) == q).all())
        x = (rng.standard_normal((n, K)) * rng.random((n, 1)) * 4).astype(f32)
        x[:, :32] = 0                                            # a block of zeros: xs = 0
        xq, xs, xf = quantize_x(x)
        experts.append((tiles, xq, xs, xf))
        refs.append(reference(q, sc, mn, d, dm, xq, xs, xf))
    return experts, refs, codes_ok


def check(kind, M, K, slots, seed, verbose=True, scatter=False, extreme=False, u56=None):
    """Random experts of a batch through the repacks, the reference and the kernel -> failures.
    scatter: the -DOUT=scatter kernel into the rows of scatter_rows, the others untouched.
    extreme, u56: as for make_batch and run_kernel. A reference with an infinity or a NaN
    counts as a failure (their bits are not what the case is for)."""
    experts, refs, codes_ok = make_batch(kind, M, K, slots, seed, extreme)
    fails = 0 if codes_ok else 1
    if not codes_ok:
        print(f'{kind} tiles: codes WRONG')
    if not all(np.isfinite(r).all() for r in refs):
        fails += 1
        print(f'{kind}: the reference has infinities or NaNs')
    if scatter:
        table, out_rows, per_expert = scatter_rows(slots, seed)
        got, _ = run_kernel(kind, experts, K, M, table, out_rows, u56)
        want = np.full((out_rows, M), 0xDEADBEEF, dtype=np.uint32)
        for ref, mine in zip(refs, per_expert):
            want[mine] = ref.view(np.uint32)
        same = got.view(np.uint32) == want
        fails += int(not same.all())
        if not same.all():
            bad = np.argwhere(~same)[:4]
            print(f'{kind} scatter: {int((~same).sum())} of {same.size} words differ, e.g. at {bad.tolist()}')
    else:
        got, firsts = run_kernel(kind, experts, K, M, u56=u56)
        for e, ref in enumerate(refs):
            g = got[firsts[e]:firsts[e] + ref.shape[0]]
            same = g.view(np.uint32) == ref.view(np.uint32)
            if not same.all():
                fails += 1
                bad = np.argwhere(~same)[:4]
                print(f'{kind} expert {e}: {int((~same).sum())} of {same.size} outputs differ, e.g. at '
                      f'{bad.tolist()}: {g[tuple(bad[0])]!r} vs {ref[tuple(bad[0])]!r}')
    if verbose:
        sub = ''
        if extreme:
            def subn(a):
                return np.count_nonzero((a != 0) & (np.abs(a) < np.finfo(f32).tiny))
            outs = np.concatenate([r.reshape(-1) for r in refs])
            ts = [fmul32(tile_values_iq4(e[0], M, K)[1][None], e[2][:, None]) for e in experts]
            sub = (f' (extreme: subnormal xs {sum(subn(e[2]) for e in experts)}, t = Sj * xs '
                   f'{sum(subn(t) for t in ts)}, outputs {subn(outs)} of {outs.size}; max |out| {np.abs(outs).max():.3g})')
        print(f'{kind}{" scatter" if scatter else ""}: M {M}, K {K}, slots {",".join(map(str, slots))}: '
              f'kernel vs reference {"bit-identical" if not fails else f"{fails} FAILURES"}{sub}')
    return fails


# cycles of a core per warp and sub-block: the larger of the issue and LS bounds of the
# listing (q4k 61 and 64, q5k 77 and 68, iq4 50 and 76: 19 loads) over the 75 % that
# probe_kmix44 reached (window 4)
CYCLES = {'q4k': 64 / 0.75, 'q5k': 77 / 0.75, 'iq4': 76 / 0.75}


def expected(kind, M, K, slots, work, slot_bytes, wgs, mhz=1006, cores=4, dram_gbs=15.7):
    """The expected time of a dispatch: (seconds without and with the idle warps' slots held,
    seconds of DRAM for the weights, useful operations)."""
    active = int(work.reshape(-1, 4)[:, 2].sum()) // 4      # warps with slots
    t_busy = active * (K // 32) * CYCLES[kind] / cores / (mhz * 1e6)
    held = active / (4 * wgs)
    return t_busy, t_busy / held, slot_bytes / (dram_gbs * 1e9), 2 * sum(slots) * M * K


def write_case(prefix, kind, M, K, slots, seed, emulate=False, scatter=False, extreme=False):
    """Files for gputest's kq mode (KERNELS.md section 11): PREFIX.slot (in0, the tiles),
    PREFIX.rows (in1, groups of 4 rows and their tables), PREFIX.work (in2, an entry per
    warp), PREFIX.expect (the outputs of every slot, the CPU kernels' bits) and PREFIX.txt
    (the parameters, with the FAU entries). scatter: for -DOUT=scatter, also PREFIX.rowtab
    (in3, the table of scatter_rows); the expected output is then the larger buffer, its
    rows without a pair 0xDEADBEEF. extreme: iq4's edge values (make_batch).
    -> a dict of the parameters."""
    experts, refs, codes_ok = make_batch(kind, M, K, slots, seed, extreme)
    if not codes_ok:
        sys.exit(f'{prefix}: a repack lost codes')
    if not all(np.isfinite(r).all() for r in refs):
        sys.exit(f'{prefix}: the reference has infinities or NaNs')
    rows, work, slot, firsts, nslot, wgs = batch_buffers(kind, experts, K, M)
    files = [('slot', slot), ('rows', rows), ('work', work.view(np.uint8))]
    if scatter:
        table, out_rows, per_expert = scatter_rows(slots, seed)
        expect = np.full((out_rows, M), 0xDEADBEEF, dtype=np.uint32)
        for ref, mine in zip(refs, per_expert):
            expect[mine] = ref.view(np.uint32)
        files.append(('rowtab', table))
    else:
        expect = np.zeros((nslot, M), dtype=np.uint32)
        for e, ref in enumerate(refs):
            n = ref.shape[0]
            idx = list(range(n)) + [n - 1] * (-n % 4)        # the padding slots repeat the last pair
            expect[firsts[e]:firsts[e] + len(idx)] = ref[idx].view(np.uint32)
    for ext, b in files + [('expect', expect)]:
        b.tofile(f'{prefix}.{ext}')
    t_busy, t_held, t_dram, ops = expected(kind, M, K, slots, work, len(slot), wgs)
    u4 = f'0x{((len(work) // 4) << 32) | M:016x}'
    info = dict(kind=kind, M=M, K=K, slots=list(slots), seed=seed, padded=nslot, wgs=wgs, entries=len(work) // 4,
                out_bytes=expect.nbytes, in_bytes=sum(b.nbytes for _, b in files),
                u4=u4, u6=fau_u6(kind), ops=ops, t_busy=t_busy, t_held=t_held, t_dram=t_dram,
                fau=f'out,in0,in1,in2,{u4},0x101010100f0f0f0f,{fau_u6(kind)},64' + (',in3' if scatter else ''))
    if extreme:
        info['extreme'] = True
    with open(f'{prefix}.txt', 'w') as f:
        for k, v in info.items():
            f.write(f'{k} {v}\n')
    if emulate:
        got, _ = run_kernel(kind, experts, K, M, table, out_rows) if scatter else run_kernel(kind, experts, K, M)
        info['emulated'] = bool((got.view(np.uint32) == expect).all())
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--type', choices=('q4k', 'q5k', 'iq4'), default='q4k')
    ap.add_argument('--M', type=int, default=128)
    ap.add_argument('--K', type=int, default=512)
    ap.add_argument('--slots', default='5,12,1', help='pairs of each expert of the batch')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--write', metavar='PREFIX', help='write the files of a gputest kq case instead')
    ap.add_argument('--emulate', action='store_true', help='with --write: also run the kernel in the emulator')
    ap.add_argument('--scatter', action='store_true', help='the -DOUT=scatter kernel (KERNELS.md section 13)')
    ap.add_argument('--extreme', action='store_true', help='iq4: edge values instead of typical ones')
    args = ap.parse_args()
    slots = [int(s) for s in args.slots.split(',')]
    if args.extreme and args.type != 'iq4':
        sys.exit('--extreme is for --type iq4')
    if args.write:
        info = write_case(args.write, args.type, args.M, args.K, slots, args.seed, args.emulate, args.scatter,
                          args.extreme)
        print(' '.join(f'{k}={v}' for k, v in info.items()))
        return
    sys.exit(1 if check(args.type, args.M, args.K, slots, args.seed, scatter=args.scatter,
                        extreme=args.extreme) else 0)


if __name__ == '__main__':
    main()
