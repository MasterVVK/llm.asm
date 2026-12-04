#!/usr/bin/env python3
"""
Check of a separate (untied) LM head, the layout of Qwen3-8B, without an 8B
checkpoint.

  untied_head.py make SRC_DIR DST_DIR
      DST_DIR becomes the tied Qwen3 checkpoint SRC_DIR (one BF16
      model.safetensors, e.g. Qwen3-0.6B) with tie_word_embeddings false and one
      more shard whose lm_head row i is the embedding row (i + 1) % vocab. The
      shard of SRC_DIR is linked, not copied.
  untied_head.py check TIED.bin UNTIED.bin
      the --dump-logits files of the tied and of the untied export on the same
      prompt: they must be the same logits shifted by one, bit for bit, since the
      engine computes every row of the LM head with the same instructions.
"""
import json
import os
import shutil
import struct
import sys

import numpy as np


def make(src, dst):
    os.makedirs(dst, exist_ok=True)
    with open(os.path.join(src, "model.safetensors"), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
        meta = hdr["model.embed_tokens.weight"]
        if meta["dtype"] != "BF16":
            raise SystemExit("a BF16 embedding is expected")
        vocab, dim = meta["shape"]
        a, b = meta["data_offsets"]
        f.seek(8 + n + a)
        emb = f.read(b - a)
    row = 2 * dim
    lm_head = emb[row:] + emb[:row]                 # row i = embedding row (i + 1) % vocab
    h = json.dumps({"lm_head.weight": {"dtype": "BF16", "shape": [vocab, dim],
                                       "data_offsets": [0, len(lm_head)]}}).encode()
    h += b" " * (-len(h) % 8)
    with open(os.path.join(dst, "zz-lm_head.safetensors"), "wb") as o:   # read after the source shard
        o.write(struct.pack("<Q", len(h)) + h + lm_head)
    link = os.path.join(dst, "model-tied.safetensors")
    if not os.path.lexists(link):
        os.symlink(os.path.abspath(os.path.join(src, "model.safetensors")), link)
    weight_map = {k: "model-tied.safetensors" for k in hdr if k != "__metadata__"}
    weight_map["lm_head.weight"] = "zz-lm_head.safetensors"
    with open(os.path.join(dst, "model.safetensors.index.json"), "w") as o:
        json.dump({"metadata": {}, "weight_map": weight_map}, o)
    with open(os.path.join(src, "config.json")) as f:
        cfg = json.load(f)
    cfg["tie_word_embeddings"] = False
    with open(os.path.join(dst, "config.json"), "w") as o:
        json.dump(cfg, o, indent=2)
    shutil.copy(os.path.join(src, "tokenizer.json"), dst)
    print(f"{dst}: lm_head = the embedding shifted by one row ({vocab} x {dim})")


def check(tied_path, untied_path):
    tied = np.fromfile(tied_path, dtype=np.float32)
    untied = np.fromfile(untied_path, dtype=np.float32)
    if tied.size and tied.size == untied.size and np.array_equal(untied, np.roll(tied, -1)):
        print(f"PASS: {tied.size} logits, the untied ones are the tied ones shifted by one")
        return 0
    print(f"FAIL: {tied.size} / {untied.size} logits")
    return 1


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "make":
        make(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        sys.exit(check(sys.argv[2], sys.argv[3]))
    else:
        raise SystemExit(__doc__)
