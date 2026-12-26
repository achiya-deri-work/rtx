"""Time split projection trajectories, then reuse live states for a fixed-weight QK/V/O readout."""

import argparse
import json
from contextlib import contextmanager
from hashlib import sha256
from itertools import product
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from . import profile_tail_precision as bench
from . import tail_margins
from . import tail_precision as study
from . import tail_projection_split as split

job = study.job
NATIVE = {"mx": "mmm", "nv_qkv": "nnm", "nv_o": "mmn"}
MASKS = tuple("".join(p) for p in product("mn", repeat=3))
WINDOW = (2600, 2700, 2800, 2900, 3000)


def source():
    return sha256(
        Path(__file__).read_bytes()
        + bench.fingerprint().encode()
        + split.source().encode()
    ).hexdigest()


def projection(old, mode):
    if mode == "m":
        return study.layers.Projection(old, "mx", stack=True, tokens=4096)
    if mode == "n":
        return job.tail.Linear(old, "nv")
    raise ValueError(mode)


class ReadQKV(nn.Module):
    """Use the exact fused QKV kernels and select channels after projection."""

    def __init__(self, old, qk, v):
        super().__init__()
        self.qk = projection(old, qk)
        self.v = projection(old, v)

    def forward(self, x):
        return torch.cat((self.qk(x)[..., :1024], self.v(x)[..., 1024:]), -1)


@contextmanager
def policy(model, mask):
    if mask not in MASKS:
        raise ValueError(mask)
    saved = []
    qk, v, o = mask
    try:
        for layer in model.layers:
            a = layer.self_attn
            saved.append((a, a.qkv_proj, a.out_proj))
            a.qkv_proj = (
                projection(a.qkv_proj, qk) if qk == v else ReadQKV(a.qkv_proj, qk, v)
            )
            a.out_proj = projection(a.out_proj, o)
        yield
    finally:
        for a, qkv, out in saved:
            a.qkv_proj = qkv
            a.out_proj = out


@torch.no_grad()
def readouts(r, evaluators, step):
    model = r.model
    model.eval()
    rng = torch.cuda.get_rng_state()
    held = r.ids[study.CONFIG.steps :]
    results = {}
    try:
        for mask in MASKS:
            if mask not in evaluators:
                with policy(model, mask):
                    evaluate = job.replay.Replay(
                        lambda t: job.metrics(model, t), held[0], warmup=2
                    )
                    vals = [torch.stack(evaluate(t)) for t in held]
                    if evaluate.graph is None or not torch.equal(
                        vals[-1], torch.stack(job.metrics(model, held[-1]))
                    ):
                        raise ValueError("Graph readout changed")
                    evaluators[mask] = evaluate
            else:
                vals = [torch.stack(evaluators[mask](t)) for t in held]
            values = torch.stack(vals)
            if not values.isfinite().all():
                raise ValueError("Nonfinite validation")
            results[mask] = values.mean(0).tolist()
        if not rng.equal(torch.cuda.get_rng_state()):
            raise ValueError("Evaluation changed RNG")
        ref = r.ref["records"][step // 100]["native"]
        if results[NATIVE[r.name]] != [ref["loss"], ref["accuracy"]]:
            raise ValueError(("Native validation diverged", r.name, step))
        return results
    finally:
        model.train()


def contribution(ref, test):
    ref, test = ref.float(), test.float()
    return torch.stack(
        (
            ref.square().sum(),
            test.square().sum(),
            (ref * test).sum(),
            (ref - test).square().sum(),
        )
    )


@torch.no_grad()
def local_errors(r):
    """Hold the input of each projection fixed, including the input to O."""
    rows = {}
    hooks = []

    def measure(a, i, qkv):
        def hook(module, args, output):
            x = args[0]
            ref = nn.functional.linear(x, module.weight)

            def parts(y):
                if not qkv:
                    return {"O": y}
                q, k, v = y.reshape(*y.shape[:2], 3, 8, 64).unbind(2)
                qn, kn = a.qk_norm(q, k)
                return {"Q": q, "K": k, "V": v, "Q_norm": qn, "K_norm": kn}

            baseline = parts(ref)
            for mode in ("m", "n"):
                y = projection(module, mode)(x)
                if mode == NATIVE[r.name][0 if qkv else 2] and not y.equal(output):
                    raise ValueError("Local projection mismatch")
                for name, val in parts(y).items():
                    key = i, name, mode
                    sums = contribution(baseline[name], val)
                    rows[key] = rows.get(key, 0) + sums

        return hook

    for i, layer in enumerate(r.model.layers):
        a = layer.self_attn
        hooks.extend(
            [
                a.qkv_proj.register_forward_hook(measure(a, i, True)),
                a.out_proj.register_forward_hook(measure(a, i, False)),
            ]
        )
    try:
        r.model.eval()
        for t in r.ids[study.CONFIG.steps :]:
            job.metrics(r.model, t)
    finally:
        for handle in hooks:
            handle.remove()
        r.model.train()
    return [
        {"layer": i, "part": name, "mode": mode, "sums": stats}
        for (i, name, mode), stats in zip(
            rows, torch.stack(list(rows.values())).tolist(), strict=True
        )
    ]


def resume(r, rng, state, dest):
    if job.digest(r.tensors) != state:
        raise ValueError("Changed state after timing")
    torch.cuda.set_rng_state(rng)
    evaluators = {}
    data = {}
    for i in range(518, study.CONFIG.steps):
        loss, acc, norm = r.runner(r.ids[i])
        if i + 1 in WINDOW:
            data[i + 1] = readouts(r, evaluators, i + 1)
            print("READOUT", r.name, i + 1, data[i + 1][NATIVE[r.name]], flush=True)
    if not torch.isfinite(torch.stack([loss, acc, norm])).all():
        raise ValueError("Invalid replay")
    local = local_errors(r)
    end = job.digest(r.model.parameters())
    rand = job.digest([torch.cuda.get_rng_state()])
    if (end, rand) != (r.ref["final"], r.ref["rng"]) or any(
        s["step"].item() != 3000 for s in r.opt.adam.state.values()
    ):
        raise ValueError("Final weights, RNG or update count changed")
    record = {
        "name": r.name,
        "seed": r.ref["seed"],
        "source": source(),
        "reference": r.identity,
        "state518": state,
        "final": end,
        "rng": rand,
        "results": data,
        "local": local,
    }
    with dest.open("x") as f:
        json.dump(record, f, indent=2, allow_nan=False)


def run(args):
    captured = []
    dest = args.root / "split"
    dest.mkdir(exist_ok=True)
    phases = bench.phases

    def observe(r):
        measurements = phases(r)
        path = dest / f"readout-{r.name}-{args.seed}.json"
        if r.name != "mx" or not any(item[0].name == "mx" for item in captured):
            captured.append(
                (r, torch.cuda.get_rng_state(), measurements["state518"], path)
            )
        return measurements

    # Do all additional evaluation outside both timing passes. Each repeat has
    # its own RNG and the original instrumented step 518 is verified first.
    for arm in list(split.SPLIT)[:: 1 - 2 * args.shard]:
        args.arm = arm
        with study.recipe(), patch.object(bench, "phases", observe):
            bench.run(args)
    for entry in captured:
        resume(*entry)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    p.add_argument("--root", type=Path, default=study.ROOT)
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    args = p.parse_args()
    args.seed = study.SEEDS[args.shard]
    study.tail_grid.setup()
    tail_margins.check(args.root)
    with split.experiment(), torch.cuda.stream(torch.cuda.Stream()):
        run(args)
