"""Bound the first QKV product rank from the exact byte inputs, before product rounding."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import tail_head_muon as h
from .report_nvfp4_tail import write


def stats(tokens, label, digest):
    data = np.ascontiguousarray(tokens, dtype=np.int64)
    if sha256(data.tobytes()).hexdigest() != digest:
        raise ValueError("Different token windows")
    x = data.reshape(-1, 8, 513)[:, :, :-1].reshape(-1, 4096)
    if x.min() < 0 or x.max() > 256:
        raise ValueError("Expected bytes and separator ID 256")
    n = np.array([np.unique(row).size for row in x])
    return {
        "split": label,
        "batches": len(n),
        "first": int(n[0]),
        "min": int(n.min()),
        "p05": float(np.quantile(n, 0.05)),
        "median": float(np.median(n)),
        "p95": float(np.quantile(n, 0.95)),
        "max": int(n.max()),
        "below64": int((n < 64).sum()),
        "distinct_overall": np.unique(x).size,
    }


def report(root, tokens):
    r = json.loads(h.path(root, "pre", 713).read_text())
    data = np.load(tokens, mmap_mode="r")
    size = 8 * 513
    train = size * 3000
    held = size * 16
    if data.ndim != 1 or data.size < train + held:
        raise ValueError("Require disjoint windows")
    rows = [
        stats(data[:train], "train", r["tokens"]),
        stats(data[-held:], "heldout", r["heldout"]),
    ]
    write(root / h.DEST / "distinct_tokens.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=h.study.ROOT)
    p.add_argument("--tokens", type=Path, default=h.job.TOKENS)
    a = p.parse_args()
    report(a.root, a.tokens)
