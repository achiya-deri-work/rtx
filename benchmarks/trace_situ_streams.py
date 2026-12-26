"""Cross paired SiTU sign and scale draws with O and QKV rounding streams."""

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
from . import report_situ_draws as audit
from . import situ_draw_inputs as inputs

train = trace.train
STEPS = (1, 12, 96, 384, 756, 1128, 1500)
COUNT = 8


def contrasts(x):
    """Rows are a 4-bit mask. For each subset return its mean signed contrast."""
    if x.shape[0] != 16:
        raise ValueError("Expected all sixteen corners")
    for stride in (1, 2, 4, 8):
        a, b = x.view(8 // stride, 2, stride, -1).unbind(1)
        x = torch.stack((a + b, a - b), dim=1).view_as(x)
    return x.mul_(1 / 16)


def energy(states, target, fields):
    # Retain the logical matrix axes but never archive parameter-sized tensors.
    out = []
    for f in fields:
        parts = []
        for j, ref in enumerate(target[f]):
            delta = torch.stack([v[f][j] for v in states]).float().sub_(ref.float())
            h = contrasts(delta)
            parts.append(h.square_().sum(-1).flatten(2, 3))
        out.append(torch.cat(parts, 2))
    return torch.stack(out, dim=1)


def run(opt, seed, path, rewrite):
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
        for factory in (train.build, inputs.build, trace.phase.build)
    ]
    assert nv.init == sample.init == shadow.init == ref["init"]
    fields = ["raw", "update"] + (["look", "solve"] if opt == "muon" else [])
    seed_gen = torch.Generator(device="cuda")
    bank = sample.model.layers[-1].mlp.bank
    expected_fields, expected = audit.load(audit.depth.DEFAULT, opt, seed)
    assert fields == expected_fields
    records, coeffs = [], []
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

        def measure(state, target=target):
            return torch.stack([trace.stats(target[k], state[k]) for k in fields])

        rows = []
        terms = []
        for pair in range(COUNT // 2):
            number = (seed * 2000 + step) * COUNT + 2 * pair
            left = inputs.draw(seed_gen, number)
            right = inputs.draw(seed_gen, number + 1)
            states = []
            for mask in range(16):
                inputs.fill(bank, left, right, rewrite.roles, mask)
                state = repeat(sample, nv.rng)
                assert torch.equal(sample.rng, nv.rng)
                assert rewrite.roles == ["situ", "o", "qkv"] * 6
                states.append(state)
            stats = torch.stack(list(map(measure, states)))
            assert torch.isfinite(stats).all()
            expected_pair = expected[STEPS.index(step), 1 + 2 * pair : 3 + 2 * pair]
            np.testing.assert_array_equal(stats[[0, 15]].cpu().numpy(), expected_pair)
            # In the final block no attention rounding choice changes MLP derivatives.
            for mask in range(4, 16):
                for k in (2, 3):
                    assert torch.equal(
                        states[mask]["raw"][k][-1], states[mask % 4]["raw"][k][-1]
                    )
            terms.append(energy(states, target, fields).cpu().numpy())
            rows.append(stats.cpu().numpy())
            del states, state, stats
        actual = trace.step(nv)
        assert nv.history == ref["history"]["B"][:step]
        np.testing.assert_array_equal(
            measure(actual).cpu().numpy(), expected[STEPS.index(step), 0]
        )
        records.append(np.stack(rows))
        coeffs.append(np.stack(terms))
        print(
            opt,
            seed,
            step,
            nv.history[-1],
            round(torch.cuda.max_memory_allocated() / 2**30, 2),
            flush=True,
        )
        del actual, target
    meta = {
        k: ref[k] for k in ("device", "opt", "seed", "archive", "torch", "init", "data")
    }
    meta.update(
        fields=fields,
        steps=STEPS,
        count=COUNT,
        roles=rewrite.roles,
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (__file__, trace.__file__, inputs.__file__, inputs.direct.__file__),
            )
        },
    )
    with path.open("xb") as f:
        np.savez_compressed(
            f,
            data=np.stack(records),
            energy=np.stack(coeffs),
            metadata=json.dumps(meta, allow_nan=False),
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
    rewrite = inputs.Explicit()
    with (
        torch._inductor.config.patch(
            post_grad_custom_pre_pass=rewrite, fx_graph_cache=False
        ),
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            run(args.opt, seed, args.out / f"{args.opt}{seed}.npz", rewrite)
            gc.collect()
