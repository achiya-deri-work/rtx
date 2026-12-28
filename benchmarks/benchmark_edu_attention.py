"""Compare compiled packed attention training on four real length profiles, without corpus data."""

import argparse
import json
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch

import rtx
from rtx import _mxfp8_cute as mx

from . import train_packed_text as text
from .compare_situ_backward import capture
from .profile_packed_batch import full_attention, fused_attention, joint_attention
from .readme_bench import errors

PROFILES = Path(__file__).with_name("edu_attention_lengths.json")
ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def measure(arm):
    forward, backward = arm[:2]
    events = [
        [torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in range(12)
    ]
    for start, middle, end in events:
        start.record()
        forward.replay()
        middle.record()
        backward.replay()
        end.record()
    end.synchronize()
    return [
        median(row[i].elapsed_time(row[j]) for row in events)
        for i, j in ((0, 1), (1, 2), (0, 2))
    ]


def run(folder, precision, *, inverse=False, paired_rows=False):
    torch.manual_seed(743)
    n = text.SIZE
    x = torch.randn(n, 1024, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    attn = rtx.MXFP8Attention(
        1024,
        num_heads=16,
        head_dim=64,
        device="cuda",
        dtype=torch.bfloat16,
        autotune="off",
    )
    norm = torch.nn.RMSNorm(1024, device="cuda", eps=1e-5)
    opt = rtx.optim.Muon(
        attn,
        weight_storage=precision,
        qkv_mode="head",
        autotune="balanced",
        autotune_cache_dir=folder / precision,
    )
    lengths = torch.tensor(json.loads(PROFILES.read_text()), dtype=torch.int32)
    if (
        lengths.shape != (4, 100)
        or not (lengths.sum(1) == n).all()
        or lengths.min() < 0
        or lengths.max() > 1024
    ):
        raise ValueError("Invalid packed length profiles")
    offsets = torch.nn.functional.pad(
        lengths.cumsum(1, dtype=torch.int32), (1, 0)
    ).cuda()
    tables = text.Tables(offsets[0])
    layer = SimpleNamespace(
        attn=attn, pre=norm, ragged_bound=text.BOUND, plan=(2, 9, 2, 29, 1)
    )
    plan = tuple(mx.native_plan(64, True, hq=16, hk=16, bound=1024, batch=100))
    joint = SimpleNamespace(attn=attn, pre=norm, ragged_bound=1024, plan=plan)
    opt.autotune_(lambda: full_attention(layer, x, *tables.args))
    leaves = (x, norm.weight, *attn.parameters())

    def build(fn, block):
        def forward(x, *parameters):
            return fn(block, x, *tables.args)

        return capture(forward, leaves, dy)

    if paired_rows:
        old = SimpleNamespace(attn=attn, pre=norm, ragged_bound=1024, plan=(2, 9, 4, 41, 6))
        fn = fused_attention if precision == "nvfp4" else joint_attention
        arms = {"A": build(fn, old), "B": build(fn, joint)}
    elif inverse:
        arms = {"A": build(joint_attention, joint), "B": build(fused_attention, joint)}
    else:
        arms = {"A": build(full_attention, layer), "B": build(joint_attention, joint)}
    groups = []
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        tables.set(offsets[i])
        with torch.no_grad():
            x.normal_()
            dy.normal_()
        rng = torch.cuda.get_rng_state()
        for forward, backward, *_ in arms.values():
            torch.cuda.set_rng_state(rng)
            forward.replay()
            backward.replay()
        _, _, ref, grads = arms["A"]
        _, _, y, got = arms["B"]
        rel = errors(grads, got)
        if not torch.equal(ref, y) or not all(v <= 0.005 for v in rel):
            raise ValueError(f"Output or gradient mismatch {rel}")
        for key in "ABBA":
            for graph in arms[key][:2]:
                graph.replay()
        times = {"A": [], "B": []}
        for key in order:
            times[key].append(measure(arms[key]))
        a, b = [[median(col) for col in zip(*rows)] for rows in times.values()]
        ratios = [u / v for u, v in zip(a, b, strict=True)]
        groups.append(
            {"order": order, "grad_relative_l2": rel, "ms": times, "speedup": ratios}
        )
        print(precision, i, a, b, ratios, max(rel), flush=True)
    result = {
        "device": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "projections": precision,
        "control": old.plan if paired_rows else plan if inverse else layer.plan,
        "candidate": plan,
        "columns": ["forward", "backward", "combined"],
        "groups": groups,
    }
    prefix = "edu-attention-inverse" if inverse else "edu-attention"
    if paired_rows:
        prefix = "edu-attention-paired"
    (folder / f"{prefix}-{precision}.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--precision", choices=["nvfp4", "mxfp8"], default="nvfp4")
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument(
        "--paired-rows",
        action="store_true",
        help="Compare the previous packed schedule with lane-local P and dS pairs",
    )
    comparison.add_argument(
        "--inverse",
        action="store_true",
        help="Compare separate vs fused inverse and NVFP4 gradient packing",
    )
    args = parser.parse_args()
    if args.inverse and args.precision != "nvfp4":
        parser.error("--inverse requires NVFP4 projections")
    args.folder.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.folder, args.precision, inverse=args.inverse, paired_rows=args.paired_rows)
