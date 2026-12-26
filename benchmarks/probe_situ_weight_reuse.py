"""Bound H128 training gains from a producer supplying up-to-date weight data.

Compare identical MS-EDEN VJPs. By default the supplied factors and packs
are constructed outside timing. --refresh includes all scans and both packs
at the specified reuse intervals. Run in a standalone process
since the probe temporarily substitutes weight producers during graph capture.
"""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch

from rtx import experimental_situ_eden as eden
from rtx import experimental_situ_moe as moe
from rtx._frozen_situ import _input_factors

from .compare_situ_joined import replay
from .compare_situ_mx import (
    candidate,
    capture,
    cases,
    inputs,
    measure,
    oracle,
    screen,
    speed,
)


class WithRefresh:
    def __init__(self, refresh, forward, period):
        self.refresh = refresh
        self.forward = forward
        self.period = period
        self.iteration = 0

    def replay(self):
        if self.iteration % self.period == 0:
            self.refresh.replay()
        self.forward.replay()
        self.iteration += 1


def probe(idx, periods=()):
    shape, _ = cases("moe")[idx]
    if shape[-1] != 128:
        raise ValueError("Only H128 square weights")
    data = json.loads(Path("docs/nvfp4_goal/expertorder.json").read_text())
    cfg = next(
        row["arms"]["nv"]["config"] for row in data if tuple(row["shape"]) == shape
    )
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    x, gu, down, _ = args
    e = len(gu)
    native_down = moe.SiTUExpertSchedule(**cfg).plan(
        rotation_size=16, square_weights=True
    ).adjoint_path in ("strips", "strips_wide")
    with torch.no_grad():
        dummy = x.new_zeros((128, x.shape[1]))

        def produce():
            gate = gu.flatten(0, 1)
            weight = down.flatten(0, 1)
            f = eden._peaks(dummy if periods else x, gate, weight, 0.5, True, e)[2]
            return (
                torch.stack((f[1], f[3])),
                moe._square_weights(gate, f[1:2], e, True, True, cfg["dx_panel"]),
                moe._square_weights(
                    weight, f[3:], e, False, native_down, cfg["down_panel"]
                ),
            )

        factors, g_pack, w_pack = produce()
        if periods:
            refresh = torch.cuda.CUDAGraph()
            with torch.cuda.graph(refresh, stream=torch.cuda.current_stream()):
                factors, g_pack, w_pack = produce()
            refresh.replay()

    def cached_factors(
        tokens, gate, weight, alpha, compiled, experts, fixed_weight_scale
    ):
        assert alpha == 0.5 and not fixed_weight_scale and experts == e
        r, scale = _input_factors(tokens, factors, compiled)
        # Square packing ignores the row scales of both weights.
        return r, scale.new_empty(gate.shape[0] + weight.shape[0]), scale

    def cached_pack(weight, scale, experts, gate, native, panel):
        assert (
            experts == e
            and native == (gate or native_down)
            and panel == cfg["dx_panel" if gate else "down_panel"]
        )
        return g_pack if gate else w_pack

    graphs = {}
    row = {
        "shape": shape,
        "config": cfg,
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "producer_cost_included": bool(periods),
        "pack_bytes": sum(t.nbytes for t in (*g_pack, *w_pack)),
        "arms": {},
    }
    for arm in ("dynamic", "packs") if periods else ("dynamic", "factors", "packs"):
        torch.compiler.reset()
        with ExitStack() as stack:
            if arm != "dynamic":
                stack.enter_context(patch.object(eden, "_peaks", cached_factors))
            if arm == "packs":
                stack.enter_context(patch.object(moe, "_square_weights", cached_pack))
            fn, _ = candidate("moe", "nv", cfg, 0, ids, inv, rotation_size=16)
            g = graphs[arm] = capture(fn, args, dy)
            ms, scores = screen(g, ref)
            row["arms"][arm] = {"screen_ms": ms, "cosine_rel_l2": scores}
            print(shape, arm, ms, flush=True)

    for seed in (700, 701):
        with torch.no_grad():
            x.normal_()
            dy.normal_(std=0.01)
            if periods:
                # Change both banks after capture to catch stale copies.
                gu.normal_(std=0.018 if seed == 700 else 0.022)
                down.normal_(std=0.024 if seed == 700 else 0.016)
                refresh.replay()
        for name, g in graphs.items():
            torch.manual_seed(seed)
            replay(g)
            values = (g[2], *g[3], torch.cuda.get_rng_state())
            if name == "dynamic":
                expected = values
            else:
                for a, b in zip(values, expected, strict=True):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)
    row["exact_replay_seeds"] = [700, 701]
    if periods:
        for period in periods:
            assert period > 0 and 12 % period == 0
            graphs[f"refresh_{period}"] = (
                WithRefresh(refresh, graphs["packs"][0], period),
                *graphs["packs"][1:],
            )
    for arm in [f"refresh_{p}" for p in periods] if periods else ("factors", "packs"):
        pair = measure({"mx": graphs["dynamic"], "nv": graphs[arm]}, ("mx", "nv"), 12)
        # Remap temporary labels used by the timing helper. Both arms use NVFP4.
        ratios, relative = speed(pair["groups"])
        labels = {"mx": "dynamic", "nv": arm}
        for group in pair["groups"]:
            group[:] = [(labels[key], *times) for key, *times in group]
        pair["ms"] = {labels[k]: v for k, v in pair["ms"].items()}
        row[arm] = dict(**pair, ratios=ratios, dynamic_over_cached=relative)
        print("paid" if periods else "ceiling", idx, arm, relative, flush=True)
    return row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("indices", nargs="+", type=int, choices=(1, 2, 3))
    p.add_argument("--refresh", type=int, nargs="+", choices=(1, 2, 3, 4, 6, 12))
    a = p.parse_args()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.indices:
            rows.append(probe(idx, a.refresh))
            a.output.write_text(json.dumps(rows, indent=1, allow_nan=False) + "\n")
