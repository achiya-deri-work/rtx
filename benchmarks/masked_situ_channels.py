"""D512 channel rotation training on the matched SiTU token experiment harness."""

import argparse
import gc
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import masked_situ_tokens as study
from . import report_situ_tokens as previous
from . import situ_channel_rotation as channel

train = study.train
KEYS = ("mx", *channel.PLANS)


def capture(a, key, ids):
    rules = study.study.streams.Rules("nn")
    torch.compiler.reset()
    with (
        config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False),
        channel.use(key) if key != "mx" else nullcontext({}) as counts,
    ):
        arm = train.DecoderArm(
            a, "mx" if key == "mx" else "publish", ids, model_factory=train.build
        )
    assert arm.replay.graph is not None
    if key != "mx":
        assert (
            rules.round.counts["situ"] == 6 and rules.round.counts["projections"] == 12
        )
        assert counts == dict.fromkeys(("dy", "gate", "x", "z"), 54)
    return arm, dict(counts)


def run(opt, seed):
    control = previous.load(previous.DEFAULT, opt, seed)
    with patch.object(study, "KEYS", KEYS), patch.object(study, "capture", capture):
        record = study.run(opt, seed)
    for k in ("mx", "16", "1"):
        assert record["history"][k] == control["history"][k]
        for f in ("native", "common"):
            assert record["final"][f][k] == control["final"][f][k]
    record["plans"] = channel.PLANS
    record["channel_sources"] = {
        p.name: previous.angle.digest(p)
        for p in map(Path, (__file__, channel.__file__))
    }
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for s in args.seeds:
            dest = args.out / f"tokens_{args.opt}{s}.json"
            if dest.exists():
                raise FileExistsError(dest)
            data = run(args.opt, s)
            with dest.open("x") as f:
                json.dump(data, f, allow_nan=False)
            print("saved", dest, flush=True)
            gc.collect()


if __name__ == "__main__":
    main()
