"""Measure the effect of one backward intervention on next-batch routing."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import masked_e32_gradients as study

MODES = (
    "nv",
    "dw",
    "dx",
    "routed_dw",
    "route",
    "out_dx",
    "shared_dw",
    "qkv_dw",
    "out_dw",
)


def snapshot(arm):
    r = list(study.routes(arm))
    idx = torch.stack(r[::2])
    weights = torch.stack(r[1::2])
    assert weights.isfinite().all() and (weights >= 0).all()
    assert ((idx >= 0) & (idx < 8192)).all()
    assert (idx.sort(-1).values.diff(dim=-1) > 0).all()
    bits = idx.new_zeros(6, 32, 8192, dtype=torch.int32)
    bits.scatter_(2, idx, 1)
    assert (bits.sum(1) == 4).all()
    return bits, weights.new_zeros(bits.shape).scatter_(2, idx, weights)


def measure(routes, other, hidden):
    x, weights = routes
    y, alt = other
    lost = (x * (1 - y)).sum(1)
    full = (lost == 4).sum(1)
    changed = (lost > 0).sum(1)
    replaced = lost.sum(1)
    masked = lost[:, hidden].sum(1)
    visible = lost[:, ~hidden].sum(1)
    assert (replaced == masked + visible).all()
    err = (weights - alt).square().sum((1, 2))
    den = weights.square().sum((1, 2))
    return torch.stack([changed, full, replaced, masked, visible, err, den], 1)


def probe(arm, ids, trace, raw):
    steps = trace["steps"]
    rows = []
    for j, step in enumerate(steps):
        while arm.cursor < step - 1:
            arm.advance(min(93, step - 1 - arm.cursor))
        saved = [v.detach().clone() for v in study.state(arm)]
        rng = arm.rng.clone()
        trials = []
        for mode in ("all", *MODES[1:], "nv"):
            study.restore(arm, saved, step - 1, rng)
            study.select(arm, mode)
            arm.advance(1)
            assert arm.history[-1] == trace["logs"][j][mode], (step, mode)
            if mode == "all":
                before = snapshot(arm)
                labels = ids[step - 1, 1].flatten() != -100
                targets = before[0][:, :, labels].sum(-1)
                assert (targets.sum(1) == 4 * 1232).all()
                zero = raw[j, 0, 0, -1, 92:124, 1] == 0
                np.testing.assert_array_equal(zero, targets[-1].cpu().numpy() == 0)
            else:
                study.job.equal(before, snapshot(arm))
            # Forward only, following batch. The final step uses the first validation batch.
            torch.cuda.set_rng_state(arm.rng)
            loss, acc = arm.fn(ids[step])
            assert torch.equal(torch.cuda.get_rng_state(), arm.rng)
            after = snapshot(arm)
            next_label = ids[step, 1].flatten() != -100
            assert next_label.sum() == 1232
            if mode == "all":
                reference = after
            metrics = measure(reference, after, next_label)
            trials.append(
                {
                    "mode": mode,
                    "loss": loss.item(),
                    "accuracy": acc.item(),
                    "metrics": metrics.tolist(),
                }
            )
            del loss, acc
        assert arm.cursor == step
        assert all(not any(x[:6]) for x in trials[0]["metrics"])
        rows.append({"step": step, "targets": targets.tolist(), "trials": trials})
        if step in (1, 64, 384, 1500):
            print("paired routes", step, flush=True)
    return rows


def run(board, root, seeds):
    arm = None
    for seed in seeds:
        a, ids, ref, meta = study.archive.inputs(board, seed)
        source = root / f"{a.opt}{seed}.npz"
        path = root / f"routes_{a.opt}{seed}.json"
        if path.exists():
            raise FileExistsError(path)
        with np.load(source, allow_pickle=False) as f:
            trace = json.loads(f["metadata"].item())
            raw = f["data"]
        assert trace["meta"] == meta
        if arm is None:
            arm = study.make(a, ids, ref)
        study.reset(arm, a, ids, ref)
        rows = probe(arm, ids, trace, raw)
        assert arm.history == ref["history"]["publish"]
        doc = {
            "meta": meta,
            "rows": rows,
            "replay": sha256(source.read_bytes()).hexdigest(),
            "source": {
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(Path, (__file__, study.__file__))
            },
        }
        with path.open("x") as f:
            json.dump(doc, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=study.archive.SEEDS,
        default=study.archive.SEEDS,
    )
    args = p.parse_args()
    study.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.root, args.seeds)
