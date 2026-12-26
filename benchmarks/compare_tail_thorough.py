"""Pair the old fused decoder and retuned decoder within a single precision."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch._inductor import config

from . import profile_tail_thorough as frozen

perf = frozen.perf
full = frozen.study.full


@torch.no_grad()
def difference(old, new):
    errors = []
    for x, y in zip(old, new, strict=True):
        d = (x.float() - y.float()).abs()
        errors.append(
            torch.stack(((x != y).sum(), d.max(), d.norm(), x.float().norm()))
        )
    counts, maxima, diff, norm = torch.stack(errors).T
    return {
        "changed_elements": int(counts.sum()),
        "max_abs": float(maxima.max()),
        "relative_l2": float(diff.norm() / norm.norm().clamp_min(1e-15)),
    }


def run(reference, trials, dest, mode):
    if dest.exists():
        raise FileExistsError(dest)
    ref, plans, hashes = frozen.load(reference, trials)
    if perf.job.board() != ref["board"]:
        raise ValueError("Different board")
    cfg = argparse.Namespace(**ref["setup"])
    cfg.layout = perf.layers.Layout(**cfg.layout)
    cfg.profile = cfg.tune = False
    anchor = {
        key: {role: frozen.space.base(ref, key, role) for role in frozen.space.ROLES}
        for key in ("mx", "nv")
    }
    anchor["rope"] = frozen.space.base(ref, "shared", "rope")
    # The paired harness calls these slots mx and nv. Both execute the
    # requested precision. Only the schedule differs at graph capture.
    labels = {"mx": "prior", "nv": "tuned"}

    states = {}

    class Pair(full.WholeModel):
        def __init__(self, slot, args, ids):
            with frozen.deploy(anchor if slot == "mx" else plans):
                super().__init__(mode, args, ids)
            states[slot] = self

    with (
        TemporaryDirectory() as tmp,
        patch.object(perf, "Runner", Pair),
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=full.BackwardDraws(cfg.layout, cfg.batch * 512),
        ),
    ):
        cfg.dest = Path(tmp) / "pair.json"
        perf.run(cfg)
        row = json.loads(cfg.dest.read_text())
    if ref["tokens"] != row["tokens"] or any(
        model[key] != ref["models"][mode][key]
        for model in row["models"].values()
        for key in ("init", "rng")
    ):
        raise ValueError("Changed initial weights, inputs or rounding stream")
    for obj in (row["models"], *row["groups"], row["summary"]):
        for key, label in labels.items():
            obj[label] = obj.pop(key)
    row["summary"].pop("all_pass")
    n = len(states["mx"].params)
    state = [r.tensors() for r in (states["mx"], states["nv"])]
    row["state_difference"] = {
        k: difference(*(v[s] for v in state))
        for k, s in (
            ("params", slice(n)),
            ("masters", slice(n, 2 * n)),
            ("optimizer", slice(2 * n, None)),
        )
    }
    row["setup"].update(dest=str(dest), compile="decoder_and_loss", precision=mode)
    row.update(
        control=frozen.digest(reference),
        trials=hashes,
        search=frozen.tuning.source(),
        harness=frozen.digest(Path(frozen.__file__)),
        driver=frozen.digest(Path(__file__)),
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(row, f, indent=1, allow_nan=False)
    print("PASS", mode, dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trials", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("mode", choices=("mx", "nv"))
    args = parser.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.trials, args.dest, args.mode)
