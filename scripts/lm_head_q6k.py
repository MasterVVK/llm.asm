#!/usr/bin/env python3
"""Qwen4's LM head in Q6_K for an existing .asmbin v7.

scripts/export_gguf_q4.py keeps the GGUF's Q6_K LM head as it is (asm Q6_K
rows, flag 8 of the v7 flags). A file made before that has the head
requantized to Q8_0; this tool gives it the exact head without converting the
whole model again, also where the GGUF is no longer at hand:

  lm_head_q6k.py rows GGUF OUT       the asm Q6_K rows of output.weight, checked
                                     against the GGUF's values, into OUT
  lm_head_q6k.py append ASMBIN ROWS  ROWS at the end of the .asmbin (64-byte
                                     aligned) as its LM head: the offset at 112,
                                     the size at 104, the flag at 236; the Q8_0
                                     head stays in the file, unused

`rows` needs NumPy; `append` only the standard library.
"""
import importlib.util
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OFF_SIZE, OFF_LM, OFF_DIM, OFF_VOCAB, OFF_VER, OFF_FLAGS7 = 104, 112, 8, 32, 4, 236
F7_LMH_Q6K = 8


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def rows(gguf, out):
    import numpy as np
    eq4 = load("export_gguf_q4")
    g = eq4.em.GGUF(gguf)
    b, K, M, t = eq4.raw(g, "output.weight")
    if t != eq4.Q6_K:
        raise SystemExit(f"output.weight: type {t}, not Q6_K")
    with open(out, "wb") as f:
        step = 4096
        for a in range(0, M, step):
            n = min(step, M - a)
            part = b[a * (K // 256) * 210:(a + n) * (K // 256) * 210]
            asm = eq4.q6k_to_asm(part, n, K)
            # the values back from the asm rows, against the GGUF's
            w = eq4.q6k_asm_dequant(asm, n, K)
            ref = eq4.em.q6k_dequant(part, n, K)
            if not np.array_equal(w, ref):
                raise SystemExit(f"rows {a}..{a + n}: the asm rows do not give the GGUF's values")
            f.write(asm.tobytes())
    print(f"{out}: {M} x {K}, {M * K // 256 * 210} bytes, the GGUF's values exactly")


def append(asmbin, rows_path):
    with open(asmbin, "r+b") as f:
        hdr = f.read(512)
        ver, dim, vocab = (struct.unpack_from("<I", hdr, o)[0] for o in (OFF_VER, OFF_DIM, OFF_VOCAB))
        flags7, = struct.unpack_from("<I", hdr, OFF_FLAGS7)
        if hdr[:4] != b"ASML" or ver != 7:
            raise SystemExit("not an .asmbin v7")
        want = vocab * (dim // 256) * 210
        have = os.path.getsize(rows_path)
        if have != want:
            raise SystemExit(f"{rows_path}: {have} bytes, {want} expected for {vocab} x {dim}")
        if flags7 & F7_LMH_Q6K:
            raise SystemExit("the LM head is Q6_K already")
        end = f.seek(0, 2)
        off = (end + 63) & ~63
        f.write(b"\0" * (off - end))
        with open(rows_path, "rb") as r:
            while True:
                buf = r.read(1 << 24)
                if not buf:
                    break
                f.write(buf)
        size = f.tell()
        pad = (-size) & 63
        f.write(b"\0" * pad)
        size += pad
        f.flush()
        os.fsync(f.fileno())
        f.seek(OFF_SIZE)
        f.write(struct.pack("<QQ", size, off))
        f.seek(OFF_FLAGS7)
        f.write(struct.pack("<I", flags7 | F7_LMH_Q6K))
        f.flush()
        os.fsync(f.fileno())
    print(f"{asmbin}: LM head Q6_K at {off}, size {size}")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "rows":
        rows(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "append":
        append(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(__doc__)
