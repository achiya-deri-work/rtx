"""Measure error across tokens in the actual O input-gradient pack, including pre-round scales."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from rtx.kernels.eden_dual_gradient import DualGradient
from rtx.kernels.mxfp8_saved import launch

from . import e32_masked
from . import trace_out_operands as source

train, trace, direct = source.train, source.trace, source.direct


def components(dy, q, s, f, mask):
    """Return additive squared norms. No normalization by small unmasked signals."""
    n, d = dy.shape
    dummy = f.new_empty(128)
    qx, tx, qw, tw, peaks = direct._dual_peaks_fake(dy, dummy, dummy)
    scratch = peaks.new_empty(2 * n * d // 4096)
    launch(
        DualGradient(True, False),
        n,
        d,
        dy,
        dummy,
        dummy,
        qx,
        tx,
        qw,
        tw,
        scratch,
        peaks,
    )
    assert torch.equal(qx, q)
    tiled = (
        tx.view(n // 128, 4, 32, d // 128, 2, 4)
        .permute(0, 3, 4, 2, 1, 5)
        .reshape_as(tx)
    )
    before = source.decode(q, tiled, 1.0)
    after = source.decode(q, s, f[0])
    y = dy.float()

    def stats(z):
        a = z.view(16, 512, d)
        total = a.sum(1)
        selected = (a * mask[..., None]).sum(1)
        other = total - selected
        return torch.stack(
            [
                z.square().sum(),
                total.square().sum(),
                total.sum(0).square().sum(),
                selected.square().sum(),
                other.square().sum(),
            ]
        )

    return torch.stack([stats(t) for t in (y, before - y, after - before, after - y)])


def run(root, opt, seed):
    raw = (root / f"operands_{opt}{seed}.npz").read_bytes()
    prior = trace.split.audit.load_pair(trace.split.audit.DEFAULT, opt, seed)["nn"][1]
    assert prior["torch"] == str(torch.__version__) and prior["device"] == str(
        torch.cuda.get_device_properties(0).uuid
    )
    a = source.config(opt, seed)
    ids, _ = train.batches(train.DATA, a)
    nv = trace.Arm(a, "publish", ids, model_factory=train.build)
    assert (
        nv.init == prior["init"]
        and train.job.digest(ids[:1500].split(64)) == prior["data"]
    )

    def empty(*shape, dtype):
        return torch.empty(*shape, dtype=dtype, device="cuda")

    layers = {}
    for block in nv.model.layers:
        ptr = block.self_attn.out_proj.weight.data_ptr()
        layers[ptr] = (
            empty(8192, 512, dtype=torch.bfloat16),
            empty(8192, 256, dtype=torch.uint8),
            empty(8192, 32, dtype=torch.float8_e4m3fn),
            empty(2, dtype=torch.float32),
        )
    assert len(layers) == 6
    original = direct._axes_impl
    calls = {ptr: 0 for ptr in layers}

    def observe(y, u, sources, **kw):
        out = original(y, u, sources, **kw)
        if y.shape[-1] == 512:
            ptr = sources[1].data_ptr()
            calls[ptr] += 1
            for dst, t in zip(layers[ptr], (y, out[0], out[1], out[4]), strict=True):
                dst.copy_(t)
        return out

    rows = []
    with patch.object(direct, "_axes_impl", observe):
        for step in trace.STEPS:
            while nv.cursor < step:
                nv.advance(min(93, step - nv.cursor))
            assert nv.history == prior["history"]["B"][:step]
            assert set(calls.values()) == {min(step, 9)}
            mask = ids[step - 1, 0] == e32_masked.MASK
            values = torch.stack(
                [components(*buffers, mask) for buffers in layers.values()]
            )
            assert torch.isfinite(values).all() and (values[:, :, 0] > 0).all()
            rows.append(values.tolist())
    print(opt, seed, "exact history", nv.cursor, flush=True)
    return {
        "opt": opt,
        "seed": seed,
        "steps": trace.STEPS,
        "rows": rows,
        "archive": sha256(raw).hexdigest(),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, source.__file__, direct.__file__))
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.root / f"bias_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.root, args.opt, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()
