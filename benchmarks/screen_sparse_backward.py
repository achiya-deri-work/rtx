"""Screen MXFP8 expert backward schedules on a trained D768/H256 sparse fixture.

Derivative inputs include a synthetic hidden gradient. Confirm shortlisted
schedules in the full sparse step before enabling them.
"""

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import torch

from rtx._moe_execution import layout, plan
from rtx._nvfp4_moe import _config, prepared
from rtx.kernels.mxfp8_moe import compile_movement
from rtx.kernels.mxfp8_moe_buffers import compile_expert_quant
from rtx.kernels.mxfp8_moe_saved import Derivative, Prepare
from rtx.kernels.mxfp8_saved import launch
from rtx.kernels.nvfp4_moe_backward import RouteFromIndex


def measure(key, fn, out, refs, results):
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        fn()
    graph.replay()
    if key.split(":")[0] not in refs:
        refs[key.split(":")[0]] = [t.clone() for t in out]
    diffs = [
        int((t.view(torch.uint8) != r.view(torch.uint8)).sum())
        for t, r in zip(out, refs[key.split(":")[0]])
    ]
    t0, t1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for j in range(6):
        t0.record()
        for _ in range(64):
            graph.replay()
        t1.record()
        t1.synchronize()
        times.append(t0.elapsed_time(t1) * 1000 / 64)
    print(key, round(statistics.median(times), 2), diffs)
    results[key] = {"us": times, "diffs": diffs}


def run(fixture):
    results, refs = {}, {}

    def test(key, fn, out):
        measure(key, fn, out, refs, results)

    torch.manual_seed(731)
    x, gu, down, ids, w, inv, dy = torch.load(
        fixture, map_location="cuda", weights_only=True
    )
    route = SimpleNamespace(expert_ids=ids, route_weights=w, inverse=inv)
    saved = prepared(x.requires_grad_(), gu, down, route).grad_fn.saved_tensors
    pre, p, out = saved[-3:]
    n, d, e, m, k, h = 7680, 768, 60, 512, 4, 256
    builder = plan(layout((n, d, e, m, k, h), _config(k), "nvfp4_backward")[0])[0]
    assert (
        x.shape == (n, d)
        and ids.shape == (e, m)
        and gu.shape == (e, 2 * h, d)
        and down.shape == (e, d, h)
    )
    z = [torch.empty(v.shape, dtype=v.dtype, device="cuda") for v in builder.buffers]
    _, _, params, _ = builder.steps[0]

    def weights(name, mode="staged", tokens=8, raster="features", **kwargs):
        cfg = replace(params[2], **kwargs)
        if mode == "staged" and any(
            cfg.transposed_rejection(a, b) for a, b, *_ in params[1]
        ):
            return
        f = compile_expert_quant(e, params[1], cfg, mode, "operand", tokens, raster)
        test(
            "weight:" + name,
            lambda: f(
                down.view(-1, h),
                (down.view(-1, h), gu.view(-1, d)),
                (z[0], z[2]),
                (z[1], z[3]),
            ),
            z[:4],
        )

    weights("base")
    for th in (2, 4, 8):
        for order in ("features", "tokens"):
            weights(f"warp{th}{order}", "warp", th, order)
    for eng in ["register", "cp_async"]:
        for rows in (64, 128):
            for nw in (4, 8):
                for tk in (32, 64, 128):
                    for pad in [1, 8] if eng == "register" else [8]:
                        weights(
                            f"{eng}{rows}_{nw}_{tk}_{pad}",
                            transposed_load_engine=eng,
                            transposed_tile_rows=rows,
                            num_warps=nw,
                            transposed_tile_k=tk,
                            transposed_smem_padding=pad,
                        )
    for g in [2, 1, 4]:
        for first in (False, True):
            op = Prepare(n, e, m, k, False, g, first, False)
            test(
                f"prepare:{g}_{first}",
                lambda op=op: launch(op, m, d, x, dy, ids, inv, w, *z[4:11]),
                z[4:11],
            )
    z[11].normal_()
    for g in [2, 1, 4]:
        op = Derivative(e, False, g, True, False)
        test(
            f"derivative:{g}",
            lambda op=op: launch(op, m, h, z[11], pre, pre, p, p, *z[12:18]),
            z[12:18],
        )
    f = compile_movement(*builder.steps[4][2])
    test("route:base", lambda: f(dy, ids, inv, w, out, out, z[18]), [z[18]])
    for warps in (4, 8):
        op = RouteFromIndex(d, m, m, warps)
        test(
            f"route:{warps}",
            lambda op=op: launch(op, e * m, d, dy, z[4], out, z[18]),
            [z[18]],
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        records = run(args.fixture)
    args.output.write_text(json.dumps(records, allow_nan=False))
    if any(sum(r["diffs"]) for r in records.values()):
        raise AssertionError("Backward candidate changed output bytes")
