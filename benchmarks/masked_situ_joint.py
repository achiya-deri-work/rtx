"""Combine SiTU scale rounding and token rotations on masked D512 and D1024."""

import argparse
import gc
import json
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config
from torch.utils.cpp_extension import load

from . import masked_rounding_width as wide
from . import masked_situ_tokens as tokens
from . import report_situ_angle as angle
from . import situ_token_rotation as rot

train = wide.train
streams = wide.streams
timing = wide.timing
CONTROLS = ("mx", "s16", "n16")
NEW = {512: ("n1", "n2", "n4"), 1024: ("s1", "n1", "s4", "n4")}


class NearestPartner(rot.Token, streams.Nearest):
    def __init__(self, op, span):
        if type(op) is not streams.Nearest or op._compile_key[-1] != "half_down":
            raise ValueError("Expected a nearest dense operand")
        super().__init__(rot.Prepare(*op._compile_key[:-1]))
        self.span = span
        self._compile_key = (*self._compile_key, "tokens", span)


@contextmanager
def select(span):
    if span not in rot.SPANS:
        raise ValueError(span)
    counts = Counter()
    standard = rot.tile.DenseJoint
    original = rot.dual.DualGradient

    def dual(partials=False, rotated=True):
        if not rotated:
            return original(partials, rotated)
        counts["dy"] += 1
        return rot.Dual(partials, rotated, span=span)

    def derivative(*args, **kwargs):
        counts["gate"] += 1
        return rot.Derivative(*args, **kwargs, span=span)

    def pair(a, b, *args):
        if type(a) is not streams.Nearest or b.interleaved:
            raise ValueError("Expected only dense SiTU dW partners")
        counts["x" if a.interleaved else "z"] += 1
        return standard(a, NearestPartner(b, span), *args)

    with (
        patch.object(rot.dual, "DualGradient", dual),
        patch.object(rot.adj, "Derivative", derivative),
        patch.object(rot.tile, "DenseJoint", pair),
    ):
        yield counts


def capture(a, k, ids):
    depth = train.SHAPES[a.plans["width"]][1]
    nearest = k.startswith("n")
    span = 16 if k == "mx" else int(k[1:])
    rewrite = (
        wide.Rewrite(nearest)
        if depth == 8
        else streams.Rules("nearest" if nearest else "nn")
    )
    torch.compiler.reset()
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        select(span) if nearest else rot.use(span) as counts,
    ):
        arm = train.DecoderArm(
            a, "mx" if k == "mx" else "publish", ids, model_factory=train.build
        )
    assert arm.replay.graph is not None
    if k != "mx":
        assert counts == dict.fromkeys(("dy", "x", "z", "gate"), 9 * depth), counts
        assert (
            rewrite.round.counts["situ"] == depth
            and rewrite.round.counts["projections"] == 2 * depth
        )
    assert rewrite.changed == 2 * depth * nearest
    return arm, dict(counts)


def parent(width, opt, seed):
    if width == 512:
        return angle.DEFAULT / f"training_{opt}{seed}.json"
    return wide.tail.ROOT / "rounding_width" / f"{opt}{seed}.json"


def sources():
    return {
        p.name: sha256(p.read_bytes()).hexdigest()
        for p in map(
            Path,
            (
                __file__,
                rot.__file__,
                wide.__file__,
                streams.__file__,
                train.__file__,
                timing.__file__,
                streams.inline.__file__,
                streams.inline.dense.__file__,
                rot.tile.__file__,
                rot.dual.__file__,
                rot.adj.__file__,
            ),
        )
    }


def run(width, opt, seed):
    raw = parent(width, opt, seed).read_bytes()
    ref = json.loads(raw)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid) and ref[
        "torch"
    ] == str(torch.__version__)
    a = tokens.source.config(opt, seed)
    plan = (wide.tail.ROOT / f"d{width}/plans.json").read_bytes()
    a.plans = json.loads(plan)
    a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = wide.tail.additional_holdout(a)
    assert (
        ref["extra"] == window
        and ref["validation"] == train.job.digest([held])
        and ref["data"] == train.job.digest(ids[: a.steps].split(64))
    )
    keys = CONTROLS + NEW[width]
    arms = {}
    counts = {}

    def make(k):
        arm, counts[k] = capture(a, k, ids)
        assert arm.init == ref["init"]
        assert (arm.opt.dense_plan is not None) == a.group_dense_muon
        if k != "mx":
            assert arm.history[0][:2] == ref["history"]["nn"][0][:2]
        arms[k] = arm
        return arm

    def check(current):
        for k, arm in current.items():
            train.verify(arm, opt)
            if k != "mx":
                assert torch.equal(arm.rng, current["s16"].rng)
                assert wide.tail.names(arm) == wide.tail.names(current["s16"])
        for k, label in zip(CONTROLS, wide.KEYS, strict=True):
            arm = current[k]
            assert arm.history == ref["history"][label][: arm.cursor], (
                width,
                opt,
                k,
                arm.cursor,
            )
        assert len({x.history[0][2] for x in current.values()}) == len(keys)
        return {k: arm.check(held) for k, arm in current.items()}

    with patch.object(timing, "REPEATS", 32):
        result = timing.interleave(
            keys, (seed + train.OPTS.index(opt)) % 2, make, check
        )
    mx = arms["mx"]
    mxscore = mx.check(extra)
    rng = ref["final"]["rng"] if width == 512 else ref["rng"]["nn"]
    final = {}
    checkpoints = {}
    for k in NEW[width]:
        arm = arms[k]
        assert arm.cursor == 524
        records = []
        for step in (570, *range(663, 1501, 93)):
            arm.advance(step - arm.cursor)
            train.verify(arm, opt)
            records.append([step, arm.check(held)])
        assert arm.cursor == 1500 and torch.isfinite(torch.tensor(arm.history)).all()
        assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
        assert sha256(arm.rng.numpy()).hexdigest() == rng
        native = arm.check(extra)
        common = train.common_readout(mx, arm, extra, {"mx": mxscore})["publish"]
        assert arm.check(extra) == native
        final[k] = {"native": native, "common": common}
        checkpoints[k] = records
        result["history"][k] = arm.history
        print("final", width, opt, seed, k, native, common, flush=True)
    result.update(
        width=width,
        counts=counts,
        final=final,
        late=checkpoints,
        rng=rng,
        archive=sha256(raw).hexdigest(),
        screen=sha256(plan).hexdigest(),
        source=sources(),
        **{
            k: ref[k]
            for k in (
                "opt",
                "seed",
                "device",
                "torch",
                "extra",
                "data",
                "validation",
                "init",
            )
        },
    )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument("--width", type=int, choices=NEW, required=True)
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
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
        for seed in args.seeds:
            target = args.out / f"d{args.width}_{args.opt}{seed}.json"
            if target.exists():
                raise FileExistsError(target)
            result = run(args.width, args.opt, seed)
            with target.open("x") as f:
                json.dump(result, f, allow_nan=False)
            print("saved", target, flush=True)
            gc.collect()
