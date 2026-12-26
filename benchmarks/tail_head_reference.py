"""Same-optimizer all-MXFP8 reference with an offline 8+2 update diagnostic."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import tail_head_muon as h

study = h.study
original_source = h.source
original_compare = h.compare
ordinary = h.job.grouped.orthogonalize


def source():
    return sha256(Path(__file__).read_bytes() + original_source().encode()).hexdigest()


def hybrid(direction, group):
    """Only for the wide or square QKV probe. Preserve the original scaling and BF16 math."""
    if (
        direction.shape[1] > direction.shape[2]
        or group["ns_steps"] != 5
        or tuple(group["ns_coefficients"]) != (3.4445, -4.775, 2.0315)
    ):
        raise ValueError("Expected ordinary five-step QKV input")
    x = ordinary(direction, {**group, "ns_steps": 8})
    for _ in range(2):
        gram = torch.bmm(x, x.mT)
        delta = torch.baddbmm(gram, gram, gram, beta=-1.5, alpha=0.5)
        x = torch.baddbmm(x, delta, x, beta=2.0)
    return x


def compare(grads, moment, group):
    base = original_compare(grads, moment, group)
    # Limit the substitution to the hypothetical update. Training uses NS5.
    with patch.object(h.job.grouped, "orthogonalize", hybrid):
        alt = original_compare(grads, moment, group)
    for v, w in zip(base, alt, strict=True):
        for k, t in w.items():
            if k.startswith(("head_", "whole_")):
                v["hybrid_" + k] = t
            elif v[k] != t:
                raise ValueError("Hybrid probe changed momentum or gradient")
    return base


def load(root, seed):
    r = json.loads(h.path(root, "mx", seed).read_text())
    with patch.object(h, "source", source):
        h.check(r, study.read(root, "mx", seed))
    if not all("hybrid_head_nv_error" in z for z in r["diagnostic"]["rows"]):
        raise ValueError("Incomplete hybrid diagnostic")
    return r


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=study.ROOT)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = parser.parse_args()
    study.tail_grid.setup()
    h.tail_margins.check(a.root)
    (a.root / h.DEST).mkdir(exist_ok=True)
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(h, "source", source),
        patch.object(h, "compare", compare),
    ):
        ids = h.job.eden_matrix.make_ids(study.CONFIG, h.job.TOKENS, False)
        for seed in study.SEEDS[a.shard :: 2]:
            h.train(a.root, "mx", seed, ids)
            load(a.root, seed)
