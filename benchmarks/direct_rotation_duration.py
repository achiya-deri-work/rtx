"""Paired forward-only Hadamard intervention on the frozen projection study."""

import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import torch

from . import direct_rotation as rotation
from . import direct_scale_duration as study
from .report_direct_scale_duration import summarize, verify
from .report_eden_duration import paired
from .report_eden_matrix import write

MODES = ("static", "refresh")


def source():
    h = hashlib.sha256(study.source().encode())
    for path in (__file__, rotation.__file__):
        h.update(Path(path).read_bytes())
    return h.hexdigest()


def train(root, mode, seed, tokens):
    args = study.parameters(root / mode, study.NAME, "muon", "fixed", steps=study.STEPS)
    args.mlp_precision = "fixed"
    args.output.mkdir(parents=True, exist_ok=True)
    ids = study.make_ids(args, tokens, False)
    # One independent sign pattern per projection. No consumption of
    # PyTorch's default generator, including on the initial held-out pass.
    gen = torch.Generator().manual_seed(seed + 39112)
    shapes = (args.steps + 1, 2 * args.depth, 32)
    bank = torch.randint(65536, shapes, dtype=torch.int32, generator=gen)
    signature = hashlib.sha256(bank.numpy().tobytes()).hexdigest()
    bank = bank.cuda()
    active = bank[0].clone()
    slots = iter(range(2 * args.depth))
    factory = study.train.make_training_step

    class Layer(study.train.Projection):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            self.slot = next(slots)

        def forward(self, x):
            if self.mode == "bf16":
                return super().forward(x)
            pattern = active if self.training else bank[0]
            return rotation.projection(x.contiguous(), self.weight, pattern[self.slot])

    position = 0

    def build(*a, **kw):
        step, model, forward, meta = factory(*a, **kw)
        if next(slots, None) is not None:
            raise RuntimeError("Expected all projection slots")

        def update(t):
            nonlocal position
            position += 1
            if mode == "refresh":
                active.copy_(bank[position])
            return step(t)

        return update, model, forward, meta

    torch.compiler.reset()
    with (
        patch.object(study.train, "Projection", Layer),
        patch.object(study.train, "make_training_step", build),
    ):
        study.train.run(args, seed, ids)
    if position != args.steps:
        raise ValueError("Incomplete rotation schedule")
    return signature


def run(root, controls, shard, tokens):
    mx, gate = study.controls(controls)
    base = [study.load(controls, "base", seed) for seed in study.SEEDS]
    records = mx + base
    verify(records)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    digest = source()
    pairs, curves = [], []
    for i, control in enumerate(mx):
        if shard is not None and i % 2 != shard:
            continue
        seed = control["seed"]
        if shard is not None:
            board = hashlib.sha256(
                str(torch.cuda.get_device_properties(0).uuid).encode()
            ).hexdigest()
            if board != control["board_hash"]:
                raise ValueError("Wrong board for this seed")
        start = None
        modes = MODES if i in (0, 3) else MODES[::-1]
        for mode in modes:
            dest = study.path(root, mode, seed)
            if shard is not None and not dest.exists():
                print("START", seed, mode, flush=True)
                signature = train(root, mode, seed, tokens)
                r = json.loads(dest.read_text())
                r.update(
                    strategy=mode,
                    digest=study.source(),
                    shard=shard,
                    board_hash=board,
                    rotation_source=digest,
                    signs=signature,
                )
                dest.write_text(json.dumps(r, indent=2, allow_nan=False) + "\n")
            r = study.load(root, mode, seed)
            if r["rotation_source"] != digest:
                raise ValueError("Rotation recipe changed")
            identity = (r["signs"], r["records"][0]["native"])
            if start is not None and start != identity:
                raise ValueError("Unmatched initial sign pattern or native readout")
            start = identity
            records.append(r)
            verify(records)
            print("DONE", seed, mode, r["records"][-1]["native"], flush=True)
            trajectory, stats = paired(control, r)
            pairs.append({"policy": mode, "seed": seed, **stats})
            curves.extend({"policy": mode, "seed": seed, **x} for x in trajectory)
    if shard is None:
        means = [
            summarize([r for r in pairs if r["policy"] == mode], gate) for mode in MODES
        ]
        write(root, "pairs", pairs)
        write(root, "summary", means)
        write(root, "trajectory", curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("controls", type=Path)
    opts = p.add_mutually_exclusive_group(required=True)
    opts.add_argument("--shard", type=int, choices=(0, 1))
    opts.add_argument("--report", action="store_true")
    p.add_argument(
        "--tokens",
        type=Path,
        default=Path("training_data/tinystories-train-00000.byte_tokens.npy"),
    )
    a = p.parse_args()
    with (
        patch.dict(study.MODELS, {study.NAME: study.SPEC}),
        patch.dict(study.COUNTS, {study.NAME: (study.PARAMS, study.PARAMS)}),
    ):
        run(a.root, a.controls, a.shard, a.tokens)
