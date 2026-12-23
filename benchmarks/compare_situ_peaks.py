"""Compare current-step SiTU peak schedules with the rest of each plan held fixed."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

from rtx.experimental_situ_eden import SiTUSchedule, situ_eden

from .compare_fused_situ_eden import capture, measure


def compare(shape, config):
    torch.manual_seed(713)
    m, k, h = shape

    def rand(*dims, std=1.0):
        return torch.randn(*dims, device="cuda").mul_(std).bfloat16()

    args = [
        t.requires_grad_()
        for t in (rand(m, k), rand(2 * h, k, std=0.02), rand(k, h, std=0.02))
    ]
    dy = rand(m, k, std=0.01)
    arms = {}
    state = torch.cuda.get_rng_state()
    checks = {}
    plan = SiTUSchedule(**config)
    for name in ("previous", "joint"):
        selected = replace(plan, joint_peaks=name == "joint")

        def fn(*t, selected=selected):
            return situ_eden(*t, schedule=selected)

        torch.cuda.set_rng_state(state)
        y = fn(*args)
        eager = (y, *torch.autograd.grad(y, args, dy))
        f, b, y, grads = arms[name] = capture(fn, args, dy)
        torch.cuda.set_rng_state(state)
        f.replay()
        b.replay()
        actual = {"eager": eager, "compiled": (y, *grads)}
        if name == "previous":
            reference = actual
        for path, values in actual.items():
            if not all(torch.isfinite(t).all() for t in values):
                raise RuntimeError(f"Nonfinite {path} output or gradient in {name}")
            diffs = [
                int((t != ref).sum())
                for t, ref in zip(values, reference[path], strict=True)
            ]
            if any(diffs):
                raise RuntimeError(f"Mismatch in {path} {name} {diffs}")
            checks[path] = diffs
    return dict(
        shape=shape,
        config=config,
        checks=checks,
        **measure(arms, ("previous", "joint"), 8),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--plans", type=Path, default=Path("docs/dense_situ_pingpong/selected.json")
    )
    parser.add_argument("--indices", nargs="+", type=int)
    opts = parser.parse_args()
    plans = json.loads(opts.plans.read_text())
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in opts.indices or range(len(plans)):
            item = plans[i]
            print(item["shape"], flush=True)
            torch.compiler.reset()
            rows.append(compare(**item))
            opts.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
