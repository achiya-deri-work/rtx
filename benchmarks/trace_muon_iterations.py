"""Compare Muon iterations in BF16 and FP32 at the same NVFP4 training states."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from torch.utils.cpp_extension import load

from .trace_situ_spectrum import prior, source, trace, train

# Rows, columns and number of independent matrices per layer, in trace.pack order.
SHAPES = ((64, 512, 24), (512, 512, 1), (1280, 512, 2), (512, 1280, 1))
PAIRS = ("bf16", "fp32", "round_mx", "round_nv")


def iterations(t, n, dtype):
    x = t.to(dtype)
    tall = x.size(-2) > x.size(-1)
    if tall:
        x = x.mT
    norm = torch.cat(
        [
            torch.linalg.vector_norm(part, dim=(-1, -2), keepdim=True)
            for part in x.split(n)
        ]
    )
    x = x / norm.clamp_min(1e-7)
    yield x.mT if tall else x
    for _ in range(5):
        g = torch.bmm(x, x.mT)
        z = torch.baddbmm(g, g, g, beta=-4.775, alpha=2.0315)
        x = torch.baddbmm(x, z, x, beta=3.4445)
        yield x.mT if tall else x


def analyze(a, b):
    parts = []
    for idx, (m, k, n) in enumerate(SHAPES):
        streams = [
            iterations(s["look"][idx].reshape(-1, m, k), n, dtype)
            for dtype in (torch.bfloat16, torch.float32)
            for s in (a, b)
        ]
        rows = []
        for i, group in enumerate(zip(*streams, strict=True)):
            if i == 5:
                for x, s in zip(group[:2], (a, b), strict=True):
                    assert torch.equal(x.reshape_as(s["solve"][idx]), s["solve"][idx])
            ma, mb, fa, fb = [x.float().reshape(6, n, 1, -1) for x in group]
            pairs = ((ma, mb), (fa, fb), (fa, ma), (fb, mb))
            rows.append(
                torch.stack([trace.stats((l,), (r,))[..., :3] for l, r in pairs])
            )
        parts.append(torch.stack(rows))
    return torch.cat(parts, dim=3)


def run(seed):
    meta, history = prior.read(prior.DEFAULT, "muon", seed)
    ref = prior.phase.load_pair(prior.phase.DEFAULT, "muon", seed)["nn"][1]
    assert meta["torch"] == str(torch.__version__) and meta["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    )
    a = source.config("muon", seed)
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == meta["data"]
    nv, mx = (
        trace.Arm(a, "publish", ids, model_factory=f)
        for f in (train.build, trace.phase.build)
    )
    assert nv.init == mx.init == meta["init"] and source.tail.names(
        nv
    ) == source.tail.names(mx)
    rows = []
    for i, step in enumerate(trace.STEPS):
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))
        if step > 1:
            source.tail.copy_state(mx, list(nv.opt.state()))
            mx.cursor = step - 1
            mx.rng = nv.rng.clone()
        b, c = trace.step(nv), trace.step(mx)
        assert (
            nv.history == ref["history"]["B"][:step]
            and mx.history[-1][:2] == nv.history[-1][:2]
        )
        stats = torch.stack([trace.stats(c[f], b[f]) for f in meta["fields"]])
        np.testing.assert_array_equal(stats.cpu().numpy(), history[i, 0])
        rows.append(analyze(c, b).cpu().numpy())
        del b, c
        if step in (1, 64, 384, 1500):
            print(seed, step, flush=True)
    return np.stack(rows), {
        "seed": seed,
        "steps": trace.STEPS,
        "pairs": PAIRS,
        "archive": sha256((prior.DEFAULT / f"muon{seed}.npz").read_bytes()).hexdigest(),
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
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
        for seed in train.SEEDS:
            path = args.out / f"iterations_muon{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            x, meta = run(seed)
            with path.open("xb") as f:
                np.savez_compressed(f, data=x, metadata=json.dumps(meta))
            gc.collect()
