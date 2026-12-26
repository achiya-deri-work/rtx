"""Compare dense MS-EDEN full backward with 64-row partner transposes."""

import argparse
import json
from pathlib import Path

import torch

from .compare_situ_mx import candidate, capture, inputs, measure, oracle, screen, speed
from .situ_dense_tile import tile


def run(idx, registered):
    r = json.loads(Path("docs/nvfp4_goal/densewide.json").read_text())[idx]
    shape = r["shape"]
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    nv = r["arms"]["nv"]["config"]
    mx = r["arms"]["mx"]["config"]["gate_tile"]
    variants = ["base", "64x256", "32x128", "64x128", "64x256_gu", "64x256_z"]
    if registered:
        variants = ["base", "64x32x128" if idx == 0 else "64x64x256"]
    graphs = {}
    checks = {}
    for label in [*variants, "mx"]:
        use_mx = label == "mx"
        fn, _ = candidate(
            "dense",
            "mx" if use_mx else "nv",
            nv | {"joint_tile": label}
            if registered and label not in ("mx", "base")
            else nv,
            ("128x64", "64x64", "128x128").index(mx) if use_mx else 0,
            None,
            None,
            rotation_size=16,
        )
        torch.compiler.reset()
        with tile("base" if use_mx or registered else label):
            g = graphs[label] = capture(fn, args, dy)
        checks[label] = screen(g, ref)
        print(idx, label, checks[label][0], flush=True)
    for seed in (612, 613, 614):
        torch.manual_seed(seed)
        with torch.no_grad():
            for a, std in zip(args, (1, 0.02, 0.02), strict=True):
                a.normal_(std=std)
            dy.normal_(std=0.01)
        for key in variants:
            torch.manual_seed(seed)
            f, b, y, grads = graphs[key]
            f.replay()
            b.replay()
            if key == "base":
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                torch.testing.assert_close(
                    (y, grads), graphs["base"][2:], rtol=0, atol=0
                )
    choice = min(variants[1:], key=lambda k: checks[k][0][1])
    pairs = {}
    for arm in ("base", "mx"):
        pair = measure({"mx": graphs[arm], "nv": graphs[choice]}, ("mx", "nv"), 16)
        ratios, gain = speed(pair["groups"])
        pairs[arm] = dict(pair, ratios=ratios, speedup=gain)
        print(idx, choice, arm, gain, flush=True)
    return {
        "shape": shape,
        "checks": checks,
        "choice": choice,
        "registered": registered,
        "incumbent": pairs["base"],
        "nv": nv,
        "mx": mx,
        **pairs["mx"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    p.add_argument("--registered", action="store_true")
    a = p.parse_args()
    if a.out.exists():
        p.error("Use a fresh output path")
    with torch.cuda.stream(torch.cuda.Stream()):
        rows = []
        for idx in a.indices:
            rows.append(run(idx, a.registered))
            a.out.write_text(json.dumps(rows, allow_nan=False, indent=1) + "\n")
