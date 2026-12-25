"""Make an overlay for asm-llm's --overlay: the pages in which two .asmbin files differ.

    python3 scripts/make_overlay.py BASE.asmbin OTHER.asmbin OUT.ovl
    python3 scripts/make_overlay.py --apply BASE.asmbin OVERLAY OUT.asmbin

BASE and OTHER have the same size and tensors at the same offsets, e.g. a
Qwen4 model and the same model with its dense rows in 6-bit codes: the engine
maps the overlay's pages over the base file's, so the board keeps one large
file and a small one. --apply writes the whole other file again.

Layout, little-endian, pages of 4096 bytes:
  "ASMOVL1\\0", u64 size of the base file, u64 extents n, u64 CRC-32 of the
    extents' pages (0 in older ones), by which the engine tells a text that was
    kept with another overlay of the same pages (--docs of scripts/serve.py)
  n entries of 32 bytes: u64 offset in the base file, u64 bytes (both whole
    pages; the last page of the file filled with zeros), 16 bytes: the base
    file's own at that offset, which the engine compares before it maps
  zeros to a whole page, then the extents' pages in the order of the table
"""

import argparse
import os
import struct
import zlib

import numpy as np

PAGE = 4096
MAGIC = b"ASMOVL1\0"
CHUNK = 1 << 26
GAP = 16  # equal pages between two differing ones that do not end an extent


def read(path, at, length):
    # whole chunks, not a mapping: two files a page at a time are seeks on a disk
    return np.fromfile(path, np.uint8, length, offset=at)


def extents(base, other, size):
    """[first byte, end) of every run of differing pages, whole pages."""
    pages = []
    for at in range(0, size, CHUNK):
        d = read(base, at, CHUNK) != read(other, at, CHUNK)
        d = np.pad(d, (0, -len(d) % PAGE)).reshape(-1, PAGE).any(1)
        pages.append(at // PAGE + np.flatnonzero(d))
    pages = np.concatenate(pages)
    if not len(pages):
        raise SystemExit("the files are the same")
    cut = np.flatnonzero(np.diff(pages) > GAP + 1)
    first, last = pages[np.r_[0, cut + 1]], pages[np.r_[cut, len(pages) - 1]]
    return [(int(a) * PAGE, (int(b) + 1) * PAGE) for a, b in zip(first, last)]


def whole_pages(data):
    return data.ljust(-(-len(data) // PAGE) * PAGE, b"\0")


def make(base, other, out):
    size = os.path.getsize(base)
    if os.path.getsize(other) != size:
        raise SystemExit("the sizes of the files differ")
    runs = extents(base, other, size)
    head = struct.pack("<8sQQQ", MAGIC, size, len(runs), 0)
    for a, b in runs:
        head += struct.pack("<QQ16s", a, b - a, read(base, a, 16).tobytes())
    crc = 0
    with open(out, "wb") as f:
        f.write(whole_pages(head))
        for a, b in runs:
            for at in range(a, b, CHUNK):
                pages = whole_pages(read(other, at, min(CHUNK, b - at)).tobytes())
                crc = zlib.crc32(pages, crc)
                f.write(pages)
        f.seek(24)
        f.write(struct.pack("<Q", crc))
    total = sum(b - a for a, b in runs)
    print(f"{out}: {len(runs)} extents, {total / 2**20:.1f} MiB over {size / 2**30:.2f} GiB")


def apply(base, overlay, out):
    size = os.path.getsize(base)
    magic, base_size, n, _ = struct.unpack("<8sQQQ", read(overlay, 0, 32).tobytes())
    if magic != MAGIC or base_size != size:
        raise SystemExit("not an overlay of this file")
    table = read(overlay, 32, 32 * n).tobytes()
    entries = list(struct.iter_unpack("<QQ16s", table))
    if any(read(base, off, 16).tobytes().ljust(16, b"\0") != was for off, _, was in entries):
        raise SystemExit("not an overlay of this file")
    pos = -(-(32 + 32 * n) // PAGE) * PAGE
    with open(out, "wb") as f:
        for at in range(0, size, CHUNK):
            f.write(read(base, at, CHUNK))
        for off, length, _ in entries:
            f.seek(off)
            for at in range(0, length, CHUNK):
                f.write(read(overlay, pos + at, min(CHUNK, length - at)))
            pos += length
        f.truncate(size)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--apply", action="store_true", help="base and overlay -> the whole file")
    ap.add_argument("base")
    ap.add_argument("other")
    ap.add_argument("out")
    a = ap.parse_args()
    (apply if a.apply else make)(a.base, a.other, a.out)


if __name__ == "__main__":
    main()
