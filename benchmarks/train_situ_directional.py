"""Train E128 with independent row and column scales on the routed weights."""

import argparse
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.kernels import situ_square_weights as square

from . import situ_directional as kernel
from . import train_situ_h128_learning as base
from . import train_situ_projection_rng as inline
from .train_situ_scale_cycle import paths

control = inline.control
ROOT = Path("docs/nvfp4_goal/directional")


def fingerprints():
    return {
        "study": control.signature(ROOT / "protocol.md"),
        "source": control.signature(Path(__file__)),
        "kernel": control.signature(Path(kernel.__file__)),
    }


def trial(opt, seed):
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = seed
    ids = control.stream(a, seed)
    mp, np = paths(opt, seed)
    mx, nv = map(control.study.load, (mp, np))
    control.match(mx, nv)
    assert a.share_input == "codes" and a.depth == 4
    assert nv["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert nv["torch"] == str(torch.__version__)
    assert nv["data"] == control.digest([ids[: control.STEPS]])
    assert nv["validation"] == control.digest([ids[control.LIMIT :]])
    counts = Counter()
    rewrite = inline.TrainingSeeds(inline.ROLES)

    def factory(rows, width, gate, native, panel):
        assert native and (rows, width) == ((256, 768) if gate else (768, 128))
        counts["gate" if gate else "down"] += 1
        return kernel.Directional(rows, width, gate, native, panel)

    def prefix(args, arm, live):
        assert args.seed == seed and arm == "publish"
        assert live.init == nv["init"] and live.history[0] != nv["history"][0]
        assert counts["gate"] == counts["down"] >= 4

    with (
        control.study.scale.wide_repair_plans(),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        patch.object(square, "StreamingSquareWeights", factory),
        patch.object(base, "ensure_prefix", prefix),
    ):
        result = control.trial(a, ids, "directional", mx, rewrite)
    control.match(mx, result)
    assert counts["gate"] == counts["down"] >= 4
    assert all(rewrite.counts[k] == 4 for k in inline.ROLES)
    assert rewrite.counts["bytes"] == inline.REMOVED
    assert result["history"][0] != nv["history"][0]
    assert result["consumed"] == control.digest([ids[: result["step"]]])
    result.update(
        **fingerprints(),
        mx=control.signature(mp),
        nv=control.signature(np),
        counts=dict(rewrite.counts),
        banks=dict(counts),
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", default=control.SEEDS, choices=control.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    control.settings()
    with (
        torch._dynamo.config.patch(recompile_limit=48),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            dest = args.out / f"{args.opt}{seed}.json"
            if dest.exists():
                raise FileExistsError(dest)
            print("start", args.opt, seed, flush=True)
            control.write(dest, trial(args.opt, seed))
            print("saved", dest, flush=True)
