"""Paired transfer of two-choice QK and O dX to two dense masked-byte encoders."""

import argparse
import gc
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import report_projection_dy as prior
from . import selective_dx as dx
from . import train_dense_projection_dy as base
from .train_e32_activation_dw import fresh

train = base.train
KEYS = (*prior.KEYS, "dx")
SEEDS = (741, 744, 745, 746)


def sources():
    return {
        **base.dense.sources(),
        **{
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    dx.__file__,
                    dx.direct.__file__,
                    base.fit.__file__,
                    dx.situ_angle.__file__,
                    train.job.__file__,
                    Path(__file__).with_name("train_e32_activation_dw.py"),
                    Path(__file__).with_name("e32_masked.py"),
                ),
            )
        },
    }


def capture(a, ids, key):
    width = a.plans["width"]
    depth = train.SHAPES[width][1]
    rule = base.wide.Rewrite(False) if width == 1024 else base.wide.streams.Rules("nn")
    context = (
        dx.specialize(width)
        if key == "dx"
        else base.fit.specialize(key)
        if key == "dy"
        else nullcontext({})
    )
    torch.compiler.reset()
    with (
        config.patch(post_grad_custom_pre_pass=rule, fx_graph_cache=False),
        context as calls,
    ):
        arm = train.DecoderArm(
            a, "mx" if key == "mx" else "publish", ids, model_factory=train.build
        )
    assert arm.replay.graph is not None and not rule.changed
    assert (arm.opt.dense_plan is not None) == a.group_dense_muon
    assert all(
        layer.self_attn.qk_norm is not None and not layer.self_attn.causal
        for layer in arm.model.layers
    )
    if key != "mx":
        assert (
            rule.round.counts["situ"] == depth
            and rule.round.counts["projections"] == 2 * depth
        )
    if key == "dx":
        assert calls == {
            "o": 9 * depth,
            "qkv": 9 * depth,
            "fresh" if width == 512 else "prepared": 18 * depth,
        }, calls
    elif key == "dy":
        assert calls["dy"] == 18 * depth
    return arm, {"sites": dict(calls), "compiled": dict(rule.round.counts)}


@torch.no_grad()
def restore(arm, a, ids):
    initial = train.build(a, arm.key)
    rng = torch.cuda.get_rng_state()
    arm.init = train.job.digest(initial.parameters())
    arm.model.load_state_dict(initial.state_dict(), strict=True)
    train.job.equal(initial.parameters(), arm.model.parameters())
    opt = arm.opt
    assert not opt.banks
    opt.step.zero_()
    for buf in opt.tensors:
        buf.zero_()
    for w, master in opt.ordinary:
        master.copy_(w)
        for buf in opt.adam.state[master].values():
            buf.zero_()
    for w, master, *_ in opt.embedded:
        master.copy_(w)
    arm.cursor = arm.replay.count = arm.replay.warmup = 0
    arm.history.clear()
    arm.phase_times.clear()
    arm.rng = rng
    arm.ids = ids


def restart(arm, a, ids):
    restore(arm, a, ids)
    arm.advance(12)
    return arm


def score(arms, batches):
    native = {k: r.check(batches) for k, r in arms.items()}
    out = {}
    for k, r in arms.items():
        common = (
            native[k]
            if k == "mx"
            else train.common_readout(arms["mx"], r, batches, native)["publish"]
        )
        assert native[k] == r.check(batches)
        assert torch.isfinite(torch.tensor([native[k], common])).all()
        out[k] = {
            "native": native[k],
            "common": common,
            "rng": sha256(r.rng.numpy()).hexdigest(),
        }
    return out


def run(width, opt, out, seeds):
    model = f"D{width}"
    path, source = prior.inputs(model, opt, 741, prior.ROOT)
    old = json.loads(path.read_bytes())
    prior.verify(old, model, opt, 741, json.loads(source.read_bytes()))
    assert old["meta"]["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert old["meta"]["torch"] == str(torch.__version__)
    plan = (base.wide.tail.ROOT / f"d{width}/plans.json").read_bytes()
    assert old["plan"] == sha256(plan).hexdigest()
    held_ids, window = fresh(train.DATA)
    hold = torch.from_numpy(held_ids).cuda()
    arms, counts = {}, {}
    for seed in seeds:
        dest = out / f"d{width}_{opt}{seed}.json"
        if dest.exists():
            raise FileExistsError(dest)
        print("start", width, opt, seed, flush=True)
        a = base.dense.tokens.source.config(opt, seed)
        a.plans = json.loads(plan)
        a.plans["situ"]["nv"]["adjoint_path"] = "paired_evict"
        ids, task = train.batches(train.DATA, a)
        held = ids[a.steps :]
        extra, previous = base.wide.tail.additional_holdout(a)
        assert old["extra"] == previous and previous["start"] == window["stop"]
        assert task == dict(old["task"], mask_seed=8000 + seed)
        data = train.job.digest(ids[: a.steps].split(64))
        validation = train.job.digest([held])
        assert validation == old["meta"]["validation"]
        if seed == 741:
            assert data == old["meta"]["data"]
        final = {}
        earlier = {}

        def create(key, a=a, ids=ids):
            if key in arms:
                return restart(arms[key], a, ids)
            arm, counts[key] = capture(a, ids, key)
            # Replaying the actual first twelve updates checks every captured
            # state reset, including the private optimizer workspaces.
            initial = arm.history.copy()
            initial_rng = arm.rng.clone()
            restart(arm, a, ids)
            assert arm.history == initial and torch.equal(initial_rng, arm.rng)
            arms[key] = arm
            return arm

        def check(
            current, held=held, seed=seed, earlier=earlier, extra=extra, final=final
        ):
            nv = current["nv"]
            step = nv.cursor
            for key, r in current.items():
                train.verify(r, opt)
                assert base.wide.tail.names(r) == base.wide.tail.names(nv)
                if key != "mx":
                    assert (
                        torch.equal(r.rng, nv.rng)
                        and r.history[0][:2] == nv.history[0][:2]
                    )
            assert len({current[k].history[0][2] for k in KEYS[1:]}) == 3
            scores = {k: r.check(held) for k, r in current.items()}
            if seed == 741:
                ref = next(t["scores"] for t in old["checks"] if t["step"] == step)
                for key in prior.KEYS:
                    assert current[key].history == old["history"][key][:step], (
                        key,
                        step,
                    )
                    assert scores[key] == ref[key]
            if step == 1500:
                for r in current.values():
                    assert torch.stack(
                        [t.isfinite().all() for t in r.opt.state()]
                    ).all()
                earlier.update(score(current, extra))
                if seed == 741:
                    assert all(earlier[k] == old["final"][k] for k in prior.KEYS)
                final.update(score(current, hold))
            return scores

        reverse = bool((seed + train.OPTS.index(opt)) % 2)
        with patch.object(base.timing, "REPEATS", 93):
            doc = base.timing.interleave(KEYS, reverse, create, check)
        if seed == 741:
            assert arms["nv"].init == old["meta"]["init"]
        doc.update(
            opt=opt,
            width=width,
            seed=seed,
            reverse=reverse,
            task=task,
            extra=previous,
            window=window,
            anchor=prior.digest(path),
            plan=old["plan"],
            sources=sources(),
            counts=counts,
            final=final,
            earlier=earlier,
            meta=dict(old["meta"], data=data, init=arms["nv"].init),
            reused=seed != seeds[0],
        )
        with dest.open("x") as stream:
            json.dump(doc, stream, allow_nan=False)
        print(
            "saved",
            dest.name,
            {k: v["native"][0] for k, v in final.items()},
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=train.OPTS)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--widths", type=int, nargs="+", choices=(512, 1024), default=(512, 1024)
    )
    parser.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    base.fit.study.setup()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for w in args.widths:
            run(w, args.opt, args.out, args.seeds)
            gc.collect()
