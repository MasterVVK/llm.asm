"""Check Qwen4 MTP output limits and per-request statistics in one server.

Pass the engine command with its model, --ple, --mtp and --mtp-pq options.
Use the four-layer Qwen4 fixture with the same vocabulary as the full model.
"""

import re
import struct
import subprocess
import sys
import tempfile


def read(stream, fmt):
    return struct.unpack(fmt, stream.read(struct.calcsize(fmt)))


def generate(proc, limit):
    # One Qwen4 im_start ID. Bit 16 selects the token-ID input protocol.
    proc.stdin.write(struct.pack("<4s4I", b"REQ1", 4, limit, 1 << 16, 248045))
    proc.stdin.flush()
    ids = []
    while True:
        token, size = read(proc.stdout, "<II")
        if token == 0xFFFFFFFF:
            prompt, count, *_ = read(proc.stdout, "<IIQQII")
            assert (size, prompt, count, len(ids)) == (1, 1, limit, limit)
            return ids
        assert token < 248320, (token, size)
        ids.append(token)
        assert len(proc.stdout.read(size)) == size


def check(command):
    limits = [8, 1, 2, 3, 4, 5]
    args = ["--serve", "--mtp-spec", "--mtp-stats", "--mtp-draft", "3",
            "--mtp-gate", "0", "--mtp-first", "0"]
    with tempfile.TemporaryFile() as log:
        with subprocess.Popen(command + args, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=log) as proc:
            try:
                ready = read(proc.stdout, "<6I")
                assert ready[:2] == (0xFFFFFFFD, 248320), ready
                outputs = [generate(proc, n) for n in limits]
            finally:
                proc.stdin.close()
        log.seek(0)
        stats = log.read().decode(errors="replace")
    assert proc.returncode == 0, stats
    counts = re.findall(r"(\d+) drafts, (\d+) of them", stats)
    assert len(counts) == len(limits), stats
    for n, ids, (drafts, hits) in zip(limits, outputs, counts):
        assert ids == outputs[0][:n], (n, ids)
        # Rejecting every draft gives the most passes. Each pass also
        # supplies one token from the trunk, so it needs at most n-2 drafts.
        maximum = sum(min(3, i) for i in range(n - 1))
        assert 0 <= int(hits) <= int(drafts) <= maximum, (n, drafts, hits)
        print(n, "tokens,", drafts, "drafts,", hits, "accepted")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    check(sys.argv[1:])
