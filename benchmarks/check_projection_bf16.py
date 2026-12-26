"""Separate the 12-warp launch, native conversion and disjoint-store effects."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path

import torch

from . import compare_projection_bf16 as study
from .compare_projection_replay_depth import capture_set, measure, speed

live = study.live
supply = live.supply
WIN = (2, 2, 2, 64, 64, 4, "independent", "error", 12)
CASES = {
    "compact": study.BASE,
    "original_fit": (*WIN[:-2], "clamp", 12),
    "ring": (*study.BASE[:-2], "error", 12),
    "chosen": WIN,
}


def capture(inputs):
    op = torch.compile(
        partial(
            supply.direct_projection,
            fwd=supply.Pipeline(stages=2, unroll=3, stripe=2).key,
            dx="coop_3",
            dw="64x64",
            parallel="dw_first",
            prepack=False,
        ),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )
    arms = {k: study.capture(inputs, op, cfg) for k, cfg in CASES.items()}
    live.check(inputs, arms)
    mx, cfg = supply.plan("mx", 1, supply.MXFP8Problem(4096, 512, 512))
    arms["mx"] = capture_set(mx, inputs, (1, 8))
    for f, b, out, grads in arms["mx"].values():
        f.replay()
        b.replay()
        assert all(
            t.isfinite().all() for t in (*out, *(v for pair in grads for v in pair))
        )
    return arms, cfg


def run(reverse):
    from paired_bench import measure as repeated

    torch.manual_seed(942)

    def sample(rows, scale, grad=True):
        return (
            torch.randn(rows, 512, device="cuda")
            .mul_(scale)
            .bfloat16()
            .requires_grad_(grad)
        )

    inputs = [
        (sample(4096, 1), sample(512, 0.02), sample(4096, 0.01, False))
        for _ in range(8)
    ]
    arms, mx_cfg = capture(inputs)
    metadata = {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "reverse": reverse,
        "plans": CASES,
        "mx": mx_cfg,
        "sources": {
            **study.sources(),
            Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }
    json.dumps(metadata, allow_nan=False)
    paired = {}
    sequence = [(1, "mx"), (8, "mx"), (8, "compact"), (8, "original_fit"), (8, "ring")]
    for n, ref in sequence[::-1] if reverse else sequence:
        pair = measure(
            {
                "mx": (*arms[ref][n][:2], None, None),
                "nv": (*arms["chosen"][n][:2], None, None),
            },
            ("mx", "nv")[:: -1 if reverse else 1],
            12,
        )
        pair["ratios"], pair["speedup"] = speed(pair["groups"])
        paired[f"{n}_{ref}"] = pair
        print(n, ref, pair["speedup"], flush=True)

    # One call per graph and one address set. Isolate steady forward dispatch
    # from the alternating F/B replay protocol above. Packing remains in-graph.
    diagnostic = repeated(
        arms["mx"][1][0].replay,
        arms["chosen"][1][0].replay,
        metadata=dict(
            metadata,
            command="python -P -m benchmarks.check_projection_bf16",
            A="mx",
            B="chosen",
            calls=1,
        ),
        repeats=128,
        gap=4,
    )
    print("forward-only", diagnostic["summary"], flush=True)
    live.check(inputs, {k: arms[k] for k in CASES})
    return dict(metadata, pairs=paired, diagnostic=diagnostic)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with torch.cuda.stream(torch.cuda.Stream()):
        record = run(args.reverse)
    with args.out.open("x") as f:
        json.dump(record, f, allow_nan=False)
