"""Full factorial dX substitutions at matched D512 training states.

The local dW rule stays NVFP4 in all eight arms. Compare each arm with a
common all-MXFP8 dX / NVFP4 dW reference to isolate propagation. Also
compare with the earlier full-MXFP8 backward reference.
"""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.cpp_extension import load

from . import masked_gradient_paths as paths
from . import masked_gradient_trace as trace

split = paths.split
train = paths.train
NAMES = ("none", "mlp", "out", "mlp_out", "qkv", "mlp_qkv", "attention", "all")
REFS = ("all", "shadow")


def build(a, key):
    model = paths.build(a, key)
    for layer in model.layers:
        layer.mlp.use_x = bool(a.mask & 1)
        layer.self_attn.out_proj.use_x = bool(a.mask & 2)
        layer.self_attn.qkv_proj.use_x = bool(a.mask & 4)
    return model


def check_last(arms):
    # dX changes affect only operations upstream of the modified path.
    for mask, name in enumerate(NAMES):
        model = arms[name].model
        last = model.layers[-1]
        native = arms[NAMES[0]].model.layers[-1]
        for w in ("gate_up_proj", "down_proj"):
            assert torch.equal(
                getattr(last.mlp, w).weight.grad, getattr(native.mlp, w).weight.grad
            )
        for w, keep in (("out_proj", 1), ("qkv_proj", 3)):
            ref = arms[NAMES[mask & keep]].model.layers[-1].self_attn
            assert torch.equal(
                getattr(last.self_attn, w).weight.grad, getattr(ref, w).weight.grad
            )
    assert torch.equal(
        arms["shadow"].model.embed_tokens.weight.grad,
        arms["all"].model.embed_tokens.weight.grad,
    )


def run(opt, seed, out):
    ref = split.audit.load_pair(split.audit.DEFAULT, opt, seed)["nn"][1]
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
        grad="nn",
        cross=True,
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {}
    for i, name in enumerate((*NAMES, "shadow")):
        a.mask = i
        arms[name] = trace.Arm(
            a,
            "publish",
            ids,
            model_factory=trace.phase.build if name == "shadow" else build,
        )
    native = arms["none"]
    assert all(
        t.init == ref["init"]
        and trace.phase.tail.names(t) == trace.phase.tail.names(native)
        for t in arms.values()
    )
    fields = ("raw", "update")
    data = []
    for step in trace.STEPS:
        while native.cursor < step - 1:
            native.advance(min(93, step - 1 - native.cursor))
        for name, arm in arms.items():
            if name != "none" and step > 1:
                trace.phase.tail.copy_state(arm, list(native.opt.state()))
                arm.cursor = step - 1
                arm.rng = native.rng.clone()
        states = {k: trace.step(t) for k, t in arms.items()}
        assert native.history == ref["history"]["B"][:step]
        for key, arm in arms.items():
            assert arm.history[-1][:2] == native.history[-1][:2]
            if key != "shadow":
                assert torch.equal(arm.rng, native.rng)
        check_last(arms)
        x = torch.stack(
            [
                torch.stack(
                    [
                        torch.stack(
                            [trace.stats(states[r][f], states[k][f]) for f in fields]
                        )
                        for k in NAMES
                    ]
                )
                for r in REFS
            ]
        )
        assert torch.isfinite(x).all() and not x[0, -1, :, :, :, 2].any()
        data.append(x.cpu().numpy())
        del states, x
        print(opt, seed, step, native.history[-1], flush=True)
    meta = {
        k: ref[k] for k in ("opt", "seed", "init", "data", "device", "torch", "archive")
    }
    meta.update(
        fields=fields,
        steps=trace.STEPS,
        modes=NAMES,
        refs=REFS,
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    paths.__file__,
                    trace.__file__,
                    split.__file__,
                    trace.phase.__file__,
                    paths._Fork.forward.__code__.co_filename,
                ),
            )
        },
    )
    with (out / f"{opt}{seed}.npz").open("xb") as f:
        np.savez_compressed(
            f, data=np.stack(data), metadata=json.dumps(meta, allow_nan=False)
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
        torch._dynamo.config.patch(recompile_limit=128),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            run(args.opt, seed, args.out)
            gc.collect()
