"""Audit whole-step capture with matched D512 projection interventions."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_eden_factorial as harness
from . import train_eden_projection as train
from .eden_matrix import MODELS, make_ids, parameters
from .train_direct_projection import NAME, SPEC, control, direct_layer


class Projection(train.Projection):
    def __init__(self, source, mode, *, stack, compact_o):
        super().__init__(
            source, mode if mode == "mx" else "fixed", stack, compact_o, SPEC.tokens
        )
        self.policy = mode

    def forward(self, x):
        if self.policy == "mx":
            return super().forward(x)
        fn = direct_layer if self.policy == "direct" else control
        return fn(x.contiguous(), self.weight, packing="fixed")


def run(a):
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    cfg = json.loads((a.training / "mx" / NAME / "adamw" / "mx-711.json").read_text())

    def make(*_args, **_kwargs):
        return parameters(Path("."), NAME, "adamw", "mx")

    pairs = {}
    cases = {k: (k, "fixed") for k in ("mx", "fixed", "direct")}
    with (
        patch.dict(MODELS, {NAME: SPEC}),
        patch.dict(harness.CASES, cases),
        patch.object(harness, "parameters", make),
        patch.object(harness, "Projection", Projection),
    ):
        ids = make_ids(make(), a.tokens, False)
        for case in reversed(cases) if a.reverse else cases:
            pair = [harness.Runner(ids, case, cfg, r) for r in (False, True)]
            harness.compare_states(pair)
            before, after = [harness.sample(r, 3, verify=True) for r in pair]
            torch.testing.assert_close(before, after, atol=0, rtol=0)
            harness.compare_states(pair)
            pairs[case] = pair
            print("checked", case, flush=True)
        doc = harness.measure(pairs)
        doc.update(
            device=cfg["device"],
            torch=cfg["torch"],
            init=cfg["init_hash"],
            tokens=cfg["tokens_hash"],
            reverse=a.reverse,
        )
        a.dest.write_text(json.dumps(doc, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    p.add_argument("training", type=Path)
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    if a.dest.exists():
        raise FileExistsError(a.dest)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a)
