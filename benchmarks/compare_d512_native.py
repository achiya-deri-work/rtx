"""Exact native CUDA scale draws with the frozen D512 layer schedules."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from torch._inductor import config

from . import compare_d512_adjoint as bench
from . import compare_d512_stripes as stripes
from .d512_native_rng import NativeDraws
from .situ_native_draw import prepare

study = bench.study
perf = study.perf
pair = study.pair
CASES = {8: "d512-m8-1", 16: "d512-m16-1", 32: "d512-m32-0"}


def control(size, stripe=False):
    if stripe and size != 32:
        raise ValueError("Only the 32K QKV schedule uses the 12-tile raster")
    kind = "stripes" if stripe else ("ordered" if size == 8 else "rotary")
    path = study.ROOT / "update" / kind / "lt" / (CASES[size] + ".json")
    record = json.loads(path.read_text())
    if perf.job.board() != record["board"] or str(torch.__version__) != record["torch"]:
        raise ValueError("Changed board or Torch")
    return record, study.frozen.digest(path)


def raster(ref):
    return (
        stripes.deploy(ref["setup"]["stripe"])
        if "stripe" in ref["setup"]
        else nullcontext()
    )


def capture(ref, role, m, key, args, dy):
    torch.compiler.reset()
    torch.manual_seed(321)
    plans = ref["frozen"]
    mode = "mx" if key == "mx" else "nv"
    hint = study.full.BackwardDraws(perf.layers.Layout(), m)
    hint.expected = (hint.expected[("situ", "out", "qkv").index(role)],)
    rewrite = NativeDraws() if key == "nv" else None
    layer = study.dense_fn(mode, role, plans[mode][role], ref, m)
    with (
        config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=hint,
            post_grad_custom_pre_pass=rewrite,
            fx_graph_cache=False,
        ),
        raster(ref),
        study.space.dispatch(plans),
        bench.layer.dispatch(*ref["setup"]["token_panel"]),
    ):
        result = pair.capture(layer, args, dy)
    if rewrite and rewrite.counts[{"out": "o"}.get(role, role)] != 1:
        raise AssertionError(rewrite.counts)
    return result


@torch.no_grad()
def exact(arms, args, dy):
    for case in ("original", "fresh", "zero"):
        if case == "fresh":
            torch.manual_seed(811)
            args[0].normal_(std=0.4)
            dy.normal_(std=0.01)
        elif case == "zero":
            args[0][::7].zero_()
            dy[::5].zero_()
        start = torch.cuda.get_rng_state()

        def replay(key, start=start):
            torch.cuda.set_rng_state(start)
            f, b, y, grad = arms[key]
            f.replay()
            b.replay()
            return (y, *grad, torch.cuda.get_rng_state())

        for i, (a, b) in enumerate(zip(replay("prior"), replay("nv"), strict=True)):
            if not torch.equal(
                a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
            ):
                raise AssertionError((case, i, int((a != b).sum())))


def compare(size, role, dest, stripe=False):
    ref, digest = control(size, stripe)
    m = size * 1024
    args, _, (dy,) = study.frozen.tuning.inputs("mx", role, m, 512, 1280, 873)
    oracle = study.float_reference(role, args, dy)
    reverse = ref["setup"]["reverse"]
    arms, checks = {}, {}
    for key in ("mx", "prior", "nv")[:: -1 if reverse else 1]:
        arms[key] = capture(ref, role, m, key, args, dy)
        torch.manual_seed(321)
        checks[key] = pair.screen(arms[key], oracle)
    del oracle
    exact(arms, args, dy)
    with torch.no_grad():
        torch.manual_seed(827)
        args[0].normal_(std=0.4)
        dy.normal_(std=0.01)
    observations = [perf.devices.observe()]
    result = {}
    for base in ("prior", "mx"):
        data = pair.measure(arms, (base, "nv")[:: -1 if reverse else 1], replays=24)
        ratios, speed = pair.speed(
            [
                [("mx" if label == base else "nv", *t) for label, *t in g]
                for g in data["groups"]
            ]
        )
        print("SPEED", m, role, base, speed, ratios, flush=True)
        result[base] = {**data, "speed": speed, "ratios": ratios}
        observations.append(perf.devices.observe())
    exact(arms, args, dy)
    with dest.open("x") as f:
        json.dump(
            {
                "role": role,
                "tokens": m,
                "board": ref["board"],
                "reference": digest,
                "checks": checks,
                "results": result,
                "telemetry": observations,
                "exact": True,
            },
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("size", type=int, choices=CASES)
    p.add_argument("directory", type=Path)
    p.add_argument("roles", choices=("situ", "qkv", "out"), nargs="+")
    p.add_argument("--stripe", action="store_true")
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    prepare()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        for role in a.roles:
            out = a.directory / (
                f"{role}{a.size}" + ("stripe" if a.stripe else "") + ".json"
            )
            if out.exists():
                raise FileExistsError(out)
            compare(a.size, role, out, a.stripe)
