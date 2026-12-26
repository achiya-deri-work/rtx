"""Sustain fullgraph prenorm training for 512 timed steps plus eight held-out batches."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch._inductor import config

from . import profile_tail_situ_norm as study
from . import sustain_tail_fast as sustain

perf = study.perf


def run(reference, dest):
    if dest.exists():
        raise FileExistsError(dest)
    ref = study.full.report.read(reference)
    cfg = ref["setup"]
    layout = perf.layers.Layout(**cfg["layout"])
    apply = perf.layers.apply

    def reuse(model, mode, tokens, tune):
        def plans(mode, role, width):
            p = ref["models"][mode]["plans"][role]
            spec = p["specs"][p["index"]]
            return (tuple(spec) if isinstance(spec, list) else spec,)

        with patch.object(perf.layers, "plans", plans):
            return apply(model, mode, tokens, False)

    with (
        TemporaryDirectory() as temp,
        patch.object(perf, "Runner", study.full.WholeModel),
        patch.object(perf.layers, "CommonBlock", study.Block),
        patch.object(perf.layers, "apply", reuse),
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=study.full.BackwardDraws(layout, cfg["batch"] * 512),
        ),
    ):
        out = Path(temp) / "sustained.json"
        sustain.run(reference, out)
        row = json.loads(out.read_text())
    prior = reference.parent / "sustained" / reference.name
    if prior.exists():
        previous = json.loads(prior.read_text())
        if any(
            row[field] != previous[field]
            for field in ("tokens", "board", "heldout", "steps", "reps", "control")
        ):
            raise ValueError("Different input stream or reference")
        for mode, r in row["models"].items():
            if any(
                r[field] != previous["models"][mode][field] for field in ("init", "rng")
            ):
                raise ValueError("Different initialization or random stream")
        row["prior"] = sha256(prior.read_bytes()).hexdigest()
    row["setup"].update(
        compile="decoder_and_loss",
        dest=str(dest),
        tune=False,
        qkv="recompute_in_dw_pack",
        situ="prenorm",
    )
    row["situ_source"] = study.source()
    row["sustained_source"] = sha256(Path(__file__).read_bytes()).hexdigest()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x") as f:
        json.dump(row, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(args.reference, args.dest)
