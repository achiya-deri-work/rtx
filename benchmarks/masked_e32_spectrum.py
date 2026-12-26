"""Locate amplification within the actual E32 Muon step and a parallel FP32 solve."""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from . import trace_masked_e32_gradients as trace

study = trace.study
STEPS = (1, 4, 16, 32, 64, 384, 756, 1128, 1500)
GROUPS = ("v", "o", "shared", "routed_gu", "routed_down")
STAGES = ("look", "unit", "ns1", "ns2", "ns3", "ns4", "ns5", "actual")


def matrices(values):
    # Leave each expert, head and gate/up half as a separate matrix. Put
    # the shorter axis first so the Gram is at most 512 by 512.
    qkv, out, pair, down, gu, d, *_ = values
    return (
        qkv[:, 16:].reshape(-1, 64, 512),
        out.reshape(-1, 512, 512),
        torch.cat((pair, down), 1).reshape(-1, 512, 512),
        gu.reshape(-1, 128, 512),
        d.reshape(-1, 512, 128).mT,
    )


def unit(x):
    return x / x.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-7)


def weak_basis(x):
    """Small-axis eigenspace left after the leading modes span >=99% of look energy."""
    gram = (x @ x.mT).cpu().double()
    eig, cols = torch.linalg.eigh(gram)
    eig = eig.clamp_min(0)
    live = eig.sum(1) > 0
    weak = eig.cumsum(1) <= 0.01 * eig.sum(1, keepdim=True)
    return cols.mT.float().to(x.device), weak.to(x.device), live.to(x.device)


def iterate(x):
    gram = x @ x.mT
    return 3.4445 * x + (-4.775 * gram + 2.0315 * (gram @ gram)) @ x


def metrics(x, y, basis, weak, live):
    # Norm change is computed separately within each matrix.
    a, b = x.square().sum((1, 2)), y.square().sum((1, 2))
    e = ((x - y) ** 2).sum((1, 2))
    radial = (a.sqrt() - b.sqrt()).square()

    def small(z):
        return ((basis @ z).square().sum(-1) * weak).sum(-1)

    return torch.stack(
        (
            a,
            b,
            e,
            radial,
            small(x),
            small(y - x),
            (~weak).sum(-1),
            live.float(),
            e * (~live),
        ),
        1,
    )


def decompose(x, y, actual_x, actual_y):
    left, right = unit(x), unit(y)
    basis, weak, live = weak_basis(left)
    rows = [metrics(x, y, basis, weak, live)]
    for i in range(6):
        if i:
            left, right = iterate(left), iterate(right)
        rows.append(metrics(left, right, basis, weak, live))
    rows.append(metrics(actual_x, actual_y, basis, weak, live))
    mismatch = torch.stack(
        (
            (left - actual_x).square().sum((1, 2)),
            (right - actual_y).square().sum((1, 2)),
        ),
        1,
    )
    return torch.stack(rows).cpu().numpy(), mismatch.cpu().numpy()


@torch.no_grad()
def sample(arm, saved):
    observed = trace.measure(arm, saved)
    before = {id(p): v for p, v in zip(study.state(arm), saved, strict=True)}
    masters = {id(p): m for p, m, *_ in (*arm.opt.banks, *arm.opt.embedded)}
    rate = -3e-4 * 0.2 * math.sqrt(512)
    actual = trace.pack(
        [
            (masters[id(p)] - before[id(masters[id(p)])] * (1 - 3e-5)) / rate
            if id(p) in masters
            else torch.zeros_like(p)
            for p in trace.parameters(arm)
        ]
    )
    return matrices(observed["look"]), matrices(actual), observed


def run(arm, a, ids, ref, meta, root):
    study.reset(arm, a, ids, ref)
    with np.load(
        study.archive.CONTROL.parent / "gradients" / f"muon{a.seed}.npz",
        allow_pickle=False,
    ) as f:
        old = f["data"][:, 0]
        info = json.loads(f["metadata"].item())
    assert info["meta"] == meta and info["keys"][0] == "nv"
    log = {name: [] for name in GROUPS}
    for step in STEPS:
        while arm.cursor < step - 1:
            arm.advance(min(93, step - 1 - arm.cursor))
        saved = [v.detach().clone() for v in study.state(arm)]
        rng = arm.rng.clone()
        study.select(arm, "all")
        arm.advance(1)
        assert arm.history[-1] == info["logs"][info["steps"].index(step)]["all"]
        x, u, reference = sample(arm, saved)
        routing = trace.verify_routes(arm)
        end_rng = arm.rng.clone()
        study.restore(arm, saved, step - 1, rng)
        study.select(arm, "nv")
        arm.advance(1)
        y, v, test = sample(arm, saved)
        assert arm.history == ref["history"]["publish"][:step] and torch.equal(
            arm.rng, end_rng
        )
        study.job.equal(routing, study.routes(arm))
        replay = torch.stack(
            [trace.stats(reference[k], test[k]) for k in info["fields"]]
        )
        np.testing.assert_array_equal(
            replay.cpu().numpy(), old[info["steps"].index(step)]
        )
        for key, xx, yy, uu, vv in zip(GROUPS, x, y, u, v, strict=True):
            data, errors = decompose(xx.float(), yy.float(), uu, vv)
            assert np.isfinite(data).all() and np.isfinite(errors).all()
            log[key].append((data, errors))
        print(a.seed, step, "matched", flush=True)
        del saved, reference, test, x, y, u, v
    result = arm.check(ids[a.steps :])
    expected = ref["checks"][-1]["validation"]["publish"]
    assert result == expected, (result, expected)
    metadata = {
        "meta": meta,
        "steps": STEPS,
        "stages": STAGES,
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    with (root / f"spectrum{a.seed}.npz").open("xb") as f:
        np.savez_compressed(
            f,
            metadata=json.dumps(metadata),
            **{k: np.stack([d for d, e in r]) for k, r in log.items()},
            **{k + "_error": np.stack([e for d, e in r]) for k, r in log.items()},
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    study.setup()
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(3)
    with torch.cuda.stream(torch.cuda.Stream()):
        owner = None
        for seed in study.archive.SEEDS:
            cfg, tokens, base, header = study.archive.inputs(1, seed)
            if owner is None:
                owner = study.make(cfg, tokens, base)
            run(owner, cfg, tokens, base, header, args.out)
