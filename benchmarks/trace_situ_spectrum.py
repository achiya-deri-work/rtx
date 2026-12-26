"""Short-axis spectra of SiTU derivatives in matched D512 optimizer replays."""

import argparse
import gc
import json
from hashlib import sha256
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import report_masked_gradient_trace as prior
from . import trace_out_operands as source

trace = source.trace
train = source.train
ROLES = ("gate", "up", "down")
CUTS = (0, 1, 8, 32, 64, 128, 256, 384, 512)
STEPS = (1, 32, 64, 128, 256, *trace.STEPS[-11:])
PAIRS = ("backward", "local", "propagation")


def matrices(packed):
    _, _, gu, down = packed
    depth = len(gu)
    return (
        torch.cat(
            (gu.reshape(depth, 2, 1280, 512), down.reshape(depth, 1, 512, 1280).mT), 1
        )
        .view(-1, 1280, 512)
        .float()
    )


def project(x, v):
    terms = (x @ v).square().sum(-2)
    return torch.stack([terms[:, l:r].sum(-1) for l, r in pairwise(CUTS)], -1)


def basis(x):
    y = x.double()
    values, v = torch.linalg.eigh(y.mT @ y)
    vec = v.flip(-1).float()
    assert (
        torch.isfinite(vec).all() and values[:, 0].min() >= -1e-14 * values[:, -1].max()
    )
    return vec


def solve(x):
    # Match the batched orientation and BF16 normalization used in the trainer.
    z = x.reshape(6, 3, 1280, 512)
    gu = z[:, :2].contiguous().view(12, 1280, 512)
    down = z[:, 2].mT.contiguous()

    def run(t, n):
        return trace.solver._batched_zeropower(
            t, (3.4445, -4.775, 2.0315), 5, 1e-7, norm_batch=n
        )

    return (
        torch.cat(
            (run(gu, 2).reshape(6, 2, 1280, 512), run(down, 1).mT.unsqueeze(1)), 1
        )
        .view(-1, 1280, 512)
        .float()
    )


def counterfactual(a, b, v, reference):
    # Keep the error inside or outside the largest modes of the fixed basis.
    d = b - a
    rows = []
    for rank in (8, 32, 128, 256):
        p = v[:, :, :rank]
        top = (d @ p) @ p.mT
        rows.append(
            torch.stack(
                [((solve(z) - reference) ** 2).sum((1, 2)) for z in (a + top, b - top)]
            )
        )
    return torch.stack(rows)


def analyze(state, fields, muon):
    vals = {
        key: {f: matrices(value[f]) for f in fields} for key, value in state.items()
    }
    a, b, c = vals["shadow"], vals["nv"], vals["prop"]
    anchor = "look" if muon else "moment"
    if muon:
        for u in (a, b, c):
            assert torch.equal(solve(u["look"]), u["solve"])
    rows = []
    edits = []
    for key in (a, b):
        v = basis(key[anchor])
        data = []
        for f in fields:
            tensors = (a[f], b[f], b[f] - a[f], b[f] - c[f], c[f] - a[f])
            x = torch.stack([project(t, v) for t in tensors])
            stats = torch.stack([t.square().sum((-1, -2)) for t in tensors])
            torch.testing.assert_close(x.sum(-1), stats, rtol=1e-5, atol=1e-24)
            data.append(x)
        rows.append(torch.stack(data))
        if muon:
            edits.append(counterfactual(a["look"], b["look"], v, a["solve"]))
    return torch.stack(rows), torch.stack(edits) if edits else torch.empty(0)


def run(opt, seed):
    meta, history = prior.read(prior.DEFAULT, opt, seed)
    parent = prior.phase.load_pair(prior.phase.DEFAULT, opt, seed)["nn"][1]
    assert meta["torch"] == str(torch.__version__) and meta["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    )
    a = source.config(opt, seed)
    a.grad = "nm"
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == meta["data"]
    arms = {
        k: trace.Arm(a, "publish", ids, model_factory=fn)
        for k, fn in (
            ("nv", train.build),
            ("prop", trace.split.build),
            ("shadow", trace.phase.build),
        )
    }
    nv = arms["nv"]
    assert all(
        t.init == meta["init"] and source.tail.names(t) == source.tail.names(nv)
        for t in arms.values()
    )
    fields = [f for f in meta["fields"] if f not in ("weight", "clip", "visible")]
    results, edits = [], []
    for step in STEPS:
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))
        if step > 1:
            for k in ("shadow", "prop"):
                arm = arms[k]
                source.tail.copy_state(arm, list(nv.opt.state()))
                arm.cursor = step - 1
                arm.rng = nv.rng.clone()
        state = {k: trace.step(t) for k, t in arms.items()}
        assert nv.history == parent["history"]["B"][:step]
        assert torch.equal(arms["prop"].rng, nv.rng)
        t = meta["steps"].index(step)
        for i, pair in enumerate(PAIRS):
            l, r = trace.PAIRS[pair]
            x = torch.stack(
                [trace.stats(state[l][f], state[r][f]) for f in meta["fields"]]
            )
            np.testing.assert_array_equal(x.cpu().numpy(), history[t, i])
        y, z = analyze(state, fields, opt == "muon")
        results.append(y.cpu().numpy())
        edits.append(z.cpu().numpy())
        print(opt, seed, step, flush=True)
        del state
    info = {
        "opt": opt,
        "seed": seed,
        "steps": STEPS,
        "fields": fields,
        "cuts": CUTS,
        "roles": ROLES,
        "archive": sha256(
            (prior.DEFAULT / f"{opt}{seed}.npz").read_bytes()
        ).hexdigest(),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    source.__file__,
                    trace.__file__,
                    trace.solver._batched_zeropower.__code__.co_filename,
                ),
            )
        },
    }
    return np.stack(results), np.stack(edits), info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", nargs="+", type=int, choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    assert not torch.backends.cuda.matmul.allow_tf32
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.out / f"spectrum_{args.opt}{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            x, edits, meta = run(args.opt, seed)
            with path.open("xb") as f:
                np.savez_compressed(f, data=x, edits=edits, metadata=json.dumps(meta))
            gc.collect()
