"""Compare H256 dual packing with both existing controls on complete routed experts."""

import argparse
import json
from pathlib import Path

import torch

from benchmarks.profile_sparse_moe import compiled, measure
from benchmarks.sparse_swiglu import capture
from rtx._nvfp4_moe import prepared
from rtx.fp4 import _outer_tensor_scale
from rtx.routing import BalancedRouting


def arm(policy, inputs, outer):
    x, gu, down, ids, weights, inverse, dy = inputs
    leaves = x, gu, down, weights

    @compiled
    def forward(x, gu, down, weights):
        route = BalancedRouting(ids, weights, inverse)
        return prepared(x, gu, down, route, outer=outer, swiglu_pack=policy)

    def train():
        y = forward(*leaves)
        return y, *torch.autograd.grad(y, leaves, dy)

    joint, outputs = capture(train)
    f, y = capture(forward, *leaves)

    # The backward may overwrite donated buffers. Replay it only together
    # with the forward that produced its saved values.
    return {"forward": f, "combined": joint}, outputs, y


def study(path, output):
    inputs = torch.load(path, weights_only=True, map_location="cuda")
    x, gu, down, _, weights, _, dy = inputs
    outer = torch.cat([_outer_tensor_scale(t, "power2") for t in (x, gu, down)])
    for t in (x, gu, down, weights):
        t.requires_grad_()
    controls = ("separate", "power2")
    candidate = "power2_mxfp8"
    arms = {p: arm(p, inputs, outer) for p in (*controls, candidate)}
    checks = []
    original = x.detach().clone()
    for changed in (False, True):
        if changed:
            with torch.no_grad():
                x.mul_(0.75)
                dy.neg_()
        for graphs, joint, split in arms.values():
            for graph in graphs.values():
                graph.replay()
            torch.testing.assert_close(split, joint[0], rtol=0, atol=0)
        got = arms[candidate][1]
        torch.testing.assert_close(got, arms["power2"][1], rtol=0, atol=0)
        if not all(t.isfinite().all() for t in got):
            raise FloatingPointError(candidate)
        checks.append(
            [int((a != b).sum()) for a, b in zip(arms["separate"][1], got, strict=True)]
        )
    with torch.no_grad():
        x.copy_(original)
        dy.neg_()
    print("differences vs separate", checks)
    result = {}
    for baseline in controls:
        for phase in arms[candidate][0]:
            left, right = (arms[p][0] for p in (baseline, candidate))
            key = baseline + "_" + phase
            result[key] = measure(
                left[phase].replay,
                right[phase].replay,
                repeats=32,
                metadata={
                    "device": torch.cuda.get_device_name(),
                    "torch": str(torch.__version__),
                    "A": baseline,
                    "B": candidate,
                    "phase": phase,
                    "shapes": [list(t.shape) for t in inputs],
                    "different_vs_separate": checks,
                    "exact_vs_power2": True,
                },
            )
            print(key, result[key]["summary"])
            output.write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        study(args.fixture, args.output)
