"""Separate repeatable gradient differences from variation across NVFP4 draws."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import masked_gradient_trace as trace

train = trace.train
STEPS = (1, 12, 96, 384, 756, 1128, 1500)
COUNT = 8


def run(opt, seed, path):
    ref = trace.split.audit.load_pair(trace.split.audit.DEFAULT, opt, seed)["nn"][1]
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid) and ref[
        "torch"
    ] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((trace.phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
        cross=True,
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    nv, sample, shadow = [
        trace.Arm(a, "publish", ids, model_factory=factory)
        for factory in (train.build, train.build, trace.phase.build)
    ]
    assert nv.init == sample.init == shadow.init == ref["init"]
    fields = ["raw", "update"] + (["look", "solve"] if opt == "muon" else [])
    seed_gen = torch.Generator(device="cuda")
    records = []
    for step in STEPS:
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))

        def repeat(arm, rng, step=step):
            if step > 1:
                trace.phase.tail.copy_state(arm, list(nv.opt.state()))
            elif arm.cursor:
                # Torch allocates AdamW state on the first step. Restore the
                # original weights and zero those now allocated buffers.
                src = [*nv.opt.params, *nv.opt.tensors, nv.opt.step]
                extra = list(arm.opt.state())[len(src) :]
                trace.phase.tail.copy_state(arm, [*src, *map(torch.zeros_like, extra)])
            arm.cursor = step - 1
            arm.rng = rng.clone()
            state = trace.step(arm)
            assert arm.history[-1][:2] == ref["history"]["B"][step - 1][:2]
            return {k: state[k] for k in fields}

        target = repeat(shadow, nv.rng)
        # Require the MXFP8 shadow to be invariant under a changed CUDA RNG.
        check = repeat(
            shadow, seed_gen.manual_seed(900000000 + seed * 2000 + step).get_state()
        )
        for k in fields:
            for u, v in zip(target[k], check[k], strict=True):
                assert torch.equal(u, v)
        del check
        means = {
            k: tuple(torch.zeros_like(x, dtype=torch.float32) for x in target[k])
            for k in fields
        }

        def measure(state, target=target):
            return torch.stack([trace.stats(target[k], state[k]) for k in fields])

        rows = []
        for j in range(COUNT):
            number = (seed * 2000 + step) * COUNT + j
            state = repeat(sample, seed_gen.manual_seed(number).get_state())
            rows.append(measure(state))
            for k in fields:
                for total, tensor in zip(means[k], state[k], strict=True):
                    total.add_(tensor, alpha=1 / COUNT)
            del state
        actual = trace.step(nv)
        assert nv.history == ref["history"]["B"][:step]
        row = torch.stack([measure(actual), *rows, measure(means)])
        assert torch.isfinite(row).all()
        assert not torch.equal(rows[0], rows[-1])
        records.append(row.cpu().numpy())
        print(opt, seed, step, nv.history[-1], flush=True)
        del actual, means, target
    meta = {
        k: ref[k] for k in ("device", "opt", "seed", "archive", "torch", "init", "data")
    }
    meta.update(
        fields=fields,
        steps=STEPS,
        count=COUNT,
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(Path, (__file__, trace.__file__))
        },
    )
    with path.open("xb") as f:
        np.savez_compressed(
            f, data=np.stack(records), metadata=json.dumps(meta, allow_nan=False)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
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
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            run(args.opt, seed, args.out / f"draws_{args.opt}{seed}.npz")
            gc.collect()
