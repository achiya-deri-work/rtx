"""Control for marker overhead by timing complete D512 O updates from outside."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

from . import check_projection_boundary as boundary


def run(reverse):
    import paired_bench

    torch.manual_seed(967)

    def draw(n, s, grad=True):
        return (
            torch.randn(n, 512, device="cuda").mul_(s).bfloat16().requires_grad_(grad)
        )

    args = draw(4096, 1), draw(512, 0.02), draw(4096, 0.01, False)
    arms = {
        k: boundary.capture(k, args)
        for k in (("nv", "mx") if reverse else ("mx", "nv"))
    }
    boundary.check(arms, args, 968)
    initial = torch.cuda.get_rng_state()

    def reset(_):
        torch.cuda.set_rng_state(initial)

    def op(label):
        k, mode = label.split("_")
        f, b, _, _ = arms[k][mode]

        def unit():
            f.replay()
            if b is not None:
                b.replay()

        return unit

    tests = [
        ("mx_split", "nv_split"),
        ("mx_joint", "nv_joint"),
        ("nv_split", "nv_joint"),
        ("mx_split", "mx_joint"),
    ]
    results = {}
    for a, b in tests[::-1] if reverse else tests:
        first, second = (b, a) if reverse else (a, b)
        meta = {
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "command": "python -P -m benchmarks.compare_projection_boundary",
            "A": first,
            "B": second,
            "reverse": reverse,
            "config": boundary.fixed.WIN,
            "source": sha256(Path(boundary.__file__).read_bytes()).hexdigest(),
        }
        rec = paired_bench.measure(
            op(first),
            op(second),
            metadata=meta,
            warmup=4,
            repeats=48,
            gap=4,
            prepare=reset,
        )
        results[a + "_vs_" + b] = rec
        print(
            a,
            b,
            rec["summary"]["speedup_a_over_b"] ** (-1 if reverse else 1),
            flush=True,
        )
    boundary.check(arms, args, 969)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        data = run(args.reverse)
    with args.out.open("x") as f:
        json.dump(data, f, allow_nan=False)
