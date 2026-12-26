"""Check alternate expert-local dW tiles against both 128-row operand packs."""

import argparse
import json
import random
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from rtx.experimental_situ_moe import _reuse_pack
from rtx.kernels import situ_square_weights
from rtx.kernels.situ_partner_tile import PartnerTile

from .compare_situ_step import schedules


@contextmanager
def geometry(gate_key, down_key):
    baseline = situ_square_weights.ReusePack

    def choose(partner, grad):
        key = down_key if partner.weight_z else gate_key
        if key == "base":
            return baseline(partner, grad)
        cols, threads = map(int, key.split("x"))
        return PartnerTile(partner, grad, cols, threads)

    with patch.object(situ_square_weights, "ReusePack", choose):
        yield


def trial(idx, gate):
    shape, plans = schedules(idx, wide=True)
    e, c, top, d, h = shape
    n = e * c // top
    w = d if gate else h
    torch.manual_seed(473)

    def rand(*shape):
        return torch.rand(*shape, device="cuda")

    def codes(shape, high):
        return torch.randint(high, shape, device="cuda", dtype=torch.uint8)

    data = codes((e * c, w // 2), 256)
    scales = codes((e * c, w // 16), 127).view(torch.float8_e4m3fn)
    outer = rand(1) * 0.002
    tmp = rand(e * (2 * h if gate else d), c // 16).bfloat16()
    args = [
        data,
        scales,
        outer,
        rand(128),
        tmp,
        tmp.max().float().reshape(1),
        rand(*tmp.shape),
    ]
    if not gate:
        args.append(rand(e * c))
    gt = rand(e * c, 2 * h // 16).bfloat16() if gate else rand(n, d // 16).bfloat16()
    grad = [gt, gt.max().float().reshape(1), rand(*gt.shape), rand(1)]
    plan = plans["nv"]
    tile = plan.x_tile if gate else plan.z_tile

    def pack():
        return _reuse_pack(args, grad, e, gate, gate, tile, gate and plan.reverse_x)

    graphs = {}
    buffers = {}
    for key in ("base", "32x128", "64x128", "64x256"):
        with geometry(key, key):
            pack()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
                buffers[key] = pack()
            graphs[key] = graph
    for seed in (441, 442, 443):
        torch.manual_seed(seed)
        data.random_(0, 256)
        scales.view(torch.uint8).random_(0, 127)
        args[3].uniform_()
        if not gate:
            args[-1].uniform_(-1, 1)
        if seed == 443:
            data[:128].zero_()
            scales.view(torch.uint8)[128:256].zero_()
        for key, graph in graphs.items():
            for buf in buffers[key]:
                buf.view(torch.uint8).fill_(0xA5 if key == "base" else 0x5A)
            graph.replay()
            for i, (a, b) in enumerate(zip(buffers[key], buffers["base"], strict=True)):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(
                        (
                            idx,
                            gate,
                            key,
                            i,
                            (a.view(torch.uint8) != b.view(torch.uint8)).sum().item(),
                        )
                    )
    rng = random.Random(712)
    records = []
    results = {key: [] for key in graphs}
    for j in range(18):
        for key in rng.sample(list(graphs), len(graphs)):
            a, b = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            a.record()
            for _ in range(16):
                graphs[key].replay()
            b.record()
            if j >= 2:
                records.append((a, b, key))
    torch.cuda.synchronize()
    for a, b, key in records:
        results[key].append(a.elapsed_time(b) * 1000 / 16)
    print(
        idx,
        gate,
        tile,
        {k: round(median(v), 3) for k, v in results.items()},
        flush=True,
    )
    return {"shape": shape, "gate": gate, "tile": tile, "samples_us": results}


def first_hit(idx, root, before_joint=False, before_dy=False):
    from contextlib import nullcontext
    from dataclasses import asdict

    from rtx.autotune import situ_experts

    original = situ_experts._space

    def prior(*args, **kwargs):
        axes, seeds = original(*args, **kwargs)
        return axes, tuple(
            p
            for p in seeds
            if not p.scatter_dy
            and p.dy_tile != "64x64x256"
            and not (
                before_joint
                and p.adjoint == "paired_wide"
                and p.x_tile.startswith("64x")
            )
        )

    from .compare_situ_mx import inputs

    shape, _ = schedules(idx, wide=True)
    args, ids, inv, _ = inputs(shape)

    def tune():
        return situ_experts.tune_situ_experts(
            *args[:3],
            (ids, args[3], inv),
            route_gradient="hidden",
            rotation_size=16,
            square_weights=True,
            output_dir=root,
        )

    state = torch.cuda.get_rng_state()
    with (
        patch.object(situ_experts, "_space", prior)
        if before_joint or before_dy
        else nullcontext()
    ):
        result = tune()
        again = tune()
    assert torch.equal(state, torch.cuda.get_rng_state())
    assert again.session_id == "cache" and again.config == result.config
    rows = [
        json.loads(line)
        for line in (root / "observations.jsonl").read_text().splitlines()
    ]
    trials = [
        {
            "schedule": r["config"],
            "status": r["outcome"]["status"],
            "median_ms": r["outcome"]["median_ms"],
        }
        for r in rows
    ]
    print(
        shape,
        len(rows),
        result.config.x_tile,
        result.config.z_tile,
        result.median_ms,
        flush=True,
    )
    return {
        "shape": shape,
        "config": asdict(result.config),
        "median_ms": result.median_ms,
        "elapsed_s": result.elapsed_s,
        "trials": trials,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--first-hit", action="store_true")
    p.add_argument("--before-joint", action="store_true")
    p.add_argument("--before-dy", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output")
    with torch.cuda.stream(torch.cuda.Stream()):
        data = []
        for idx in a.indices:
            if a.first_hit or a.before_joint or a.before_dy:
                root = a.out.with_suffix("") / str(idx)
                root.mkdir(parents=True, exist_ok=False)
                data.append(first_hit(idx, root, a.before_joint, a.before_dy))
            else:
                for gate in (True, False):
                    data.append(trial(idx, gate))
            a.out.write_text(json.dumps(data, indent=1) + "\n")
