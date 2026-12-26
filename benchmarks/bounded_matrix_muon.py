"""Bound the working set of batched Muon without splitting any logical matrix."""

import argparse
import json
from collections import defaultdict
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_matrix_muon as study


def batches(params, limit_bytes):
    """Estimate two BF16 iterates plus two simultaneous square intermediates.

    This is a scheduling heuristic. It is not a bound on allocated bytes or
    a guarantee that data stays in cache. Keep groups balanced to avoid tails.
    """
    if limit_bytes <= 0:
        raise ValueError("Expected positive working set target")
    buckets = defaultdict(list)
    for param in params:
        buckets[param.shape].append(param)
    for (m, n), weights in buckets.items():
        footprint = 4 * (m * n + min(m, n) ** 2)
        cap = max(1, limit_bytes // footprint)
        groups = (len(weights) + cap - 1) // cap
        base, extra = divmod(len(weights), groups)
        start = 0
        for i in range(groups):
            end = start + base + int(i < extra)
            yield weights[start:end]
            start = end


class BoundedMuon(study.GroupedMatrixMuon):
    def __init__(self, model, masters, *, mib):
        super().__init__(model, masters)
        self.plans = [
            {**group, "params": batch}
            for group in self.muon.param_groups
            for batch in batches(group["params"], mib * 2**20)
        ]

    def step(self):
        # Preserve the original order for state comparisons and serialization.
        original = self.muon.param_groups
        try:
            self.muon.param_groups = self.plans
            super().step()
        finally:
            self.muon.param_groups = original


def run(output, name, mode, reverse, mib):
    if output.exists():
        raise FileExistsError(output)
    tmp = output.with_suffix(".pending")
    with patch.object(study, "GroupedMatrixMuon", partial(BoundedMuon, mib=mib)):
        study.run(tmp, name, mode, reverse, True)
    doc = json.loads(tmp.read_text())
    doc["target_mib"] = mib
    doc["hashes"][Path(__file__).name] = sha256(Path(__file__).read_bytes()).hexdigest()
    tmp.write_text(json.dumps(doc, allow_nan=False, indent=2))
    tmp.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("name", choices=study.matrix.MODELS)
    p.add_argument("mode", choices=["mx", "fixed"])
    p.add_argument("--mib", type=int, default=64)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a.output, a.name, a.mode, a.reverse, a.mib)
