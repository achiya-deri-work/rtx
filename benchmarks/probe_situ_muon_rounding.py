"""Reconstruct the step-525 Muon solves on the actual pre-update tensors."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import situ_dense_muon as dense
from .compare_situ_published_model import Arm, settings
from .train_situ_panels import REFERENCE, STUDY, ShareGradient, load, scale, stream


def stages(x):
    a, b, c = 3.4445, -4.775, 2.0315
    if x.shape[-2] > x.shape[-1]:
        x = x.mT
    norm = torch.linalg.vector_norm(x, dim=(-1, -2), keepdim=True)
    yield norm
    x = x / norm.clamp(min=1e-7)
    yield x
    for _ in range(5):
        gram = torch.bmm(x, x.mT)
        yield gram
        delta = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
        yield delta
        x = torch.baddbmm(x, delta, x, beta=a)
        yield x


def compare(rows, parts, clip, rate):
    def diff(a, b):
        return int((a != b).sum())

    entries = []
    looks = []
    for p, m, buf, grad in parts:
        z = p.detach().clone()
        z.grad = grad
        entries.append((z, m.clone(), buf.clone(), rows))
        g = grad.float() * clip
        look = g.lerp(buf.lerp(g, 0.05), 0.95).bfloat16().view(-1, rows, p.shape[1])
        looks.append(look)
    dense.reference(entries, clip)
    group = [(p.detach().clone(), m.clone(), b.clone()) for p, m, b, _ in parts]
    for (z, _, _), (_, _, _, grad) in zip(group, parts, strict=True):
        z.grad = grad
    dense.grouped([(rows, group)], clip, rate, independent_norms=False)
    counts = [
        [diff(x, y) for x, y in zip(a[:3], b, strict=True)]
        for a, b in zip(entries, group, strict=True)
    ]
    names = ["norm", "normalized"] + [
        f"{name}{i}" for i in range(5) for name in ("gram", "poly", "step")
    ]
    traces = zip(stages(torch.cat(looks)), *(stages(x) for x in looks), strict=True)
    first = {}
    for name, (full, *small) in zip(names, traces, strict=True):
        other = torch.cat(small)
        if diff(full, other):
            i = (full != other).nonzero()[0].tolist()
            first = {
                "stage": name,
                "at": i,
                "full": float(full[tuple(i)]),
                "independent": float(other[tuple(i)]),
                "count": diff(full, other),
            }
            break
    return {
        "rows": rows,
        "shape": list(parts[0][0].shape),
        "differences": counts,
        "first": first,
    }


@torch.no_grad()
def inspect(state, rate):
    return [compare(rows, parts, state["clip"], rate) for rows, parts in state["plan"]]


def probe(out):
    ref = load(REFERENCE)
    target = load(STUDY / "muon/publish713.json")
    assert str(torch.cuda.get_device_properties(0).uuid) == target["device"]
    a = argparse.Namespace(tokens=32768, tall=False, depth=4)
    scale.configure(a, ref)
    a.seed = 713
    a.steps = 4500
    a.bf16_router = True
    a.group_dense_muon = True
    a.inline_phases = False
    a.qk_tiles = ref["qk_tiles"]
    a.bank_plan = ref["nv"]
    ids = stream(a, a.seed)
    original = dense.grouped
    state = {}

    def snapshot(plan, clip, rates):
        if torch.cuda.is_current_stream_capturing():
            state["plan"] = [
                (
                    rows,
                    [
                        (p.clone(), m.clone(), buf.clone(), p.grad.clone())
                        for p, m, buf in parts
                    ],
                )
                for rows, parts in plan
            ]
            state["clip"] = clip.clone()
        return original(plan, clip, rates, independent_norms=False)

    with patch.object(dense, "grouped", snapshot):
        arm = Arm(a, "publish", ids)
        arm.advance(525 - arm.cursor)
    assert arm.history == target["history"][:525]
    values = inspect(state, arm.opt.rates)
    arm.advance(1)
    assert arm.history == target["history"][:526]
    print(values, flush=True)
    with out.open("x") as f:
        json.dump(
            {"step": 525, "seed": a.seed, "prefix": 526, "groups": values},
            f,
            allow_nan=False,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    settings()
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        config.patch(post_grad_custom_pre_pass=ShareGradient(), fx_graph_cache=False),
        scale.wide_repair_plans(),
    ):
        probe(args.out)
