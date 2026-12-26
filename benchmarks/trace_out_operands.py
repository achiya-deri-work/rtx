"""Separate O backward operand errors on the dense bidirectional encoder."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.cpp_extension import load

from rtx import experimental_direct_projection as direct

from . import masked_gradient_trace as trace
from . import report_gradient_paths as paths

train = trace.train
tail = trace.phase.tail
MODES = ("nn", "decoded", "dy", "weight", "both")
FIELDS = ("raw", "update")


def decode(q, s, f):
    """Invert SM120's physical scale layout and E2M1 packing into FP32."""
    rows, cols = s.shape
    scale = (
        s.float()
        .view(rows // 128, cols // 8, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(rows, cols, 1)
    )
    codes = torch.stack((q & 15, q >> 4), -1).view(rows, cols, 16)
    mag = (codes & 7).float()
    levels = torch.where(mag <= 4, mag * 0.5, torch.where(mag < 7, mag - 2, 6.0))
    return (torch.where(codes < 8, levels, -levels) * scale * f).flatten(1)


class _Operand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, flags):
        ctx.save_for_backward(x, w, flags)
        return direct._direct_forward(x, w, "projection_wide")

    @staticmethod
    def backward(ctx, grad):
        x, w, flags = ctx.saved_tensors
        y = grad.contiguous()
        draws = torch.rand(y.numel() // 8 + 256, device=y.device, dtype=torch.float32)
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = direct._direct_axes(
            y, draws[256:], [x, w]
        )
        _, dw = direct._direct_products(
            [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], "plain", "64x64", False
        )
        left = torch.where(flags[0], y.float(), decode(qx, ax, fx[0]))
        right = torch.where(flags[1], w.T.float(), decode(wt, wa, fx[1]))
        return (left @ right.T).bfloat16(), dw, None


class Out(torch.nn.Module):
    def __init__(self, module, mode):
        super().__init__()
        assert module.plan == {
            "prepack": False,
            "fwd": "projection_wide",
            "dx": "plain",
            "dw": "64x64",
            "parallel": "dw_first",
        }
        self.weight = module.weight
        if mode not in MODES[1:]:
            raise ValueError(mode)
        self.register_buffer(
            "flags",
            torch.tensor(
                [mode in ("dy", "both"), mode in ("weight", "both")],
                device=self.weight.device,
            ),
            persistent=False,
        )

    def forward(self, x):
        return _Operand.apply(
            x.contiguous().view(-1, x.shape[-1]), self.weight, self.flags
        ).view_as(x)


def build(a, key):
    model = train.build(a, key)
    for layer in model.layers:
        att = layer.self_attn
        att.out_proj = Out(att.out_proj, a.mode)
    return model


def config(opt, seed):
    return SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((trace.phase.ROOT / "d512/plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
        cross=True,
    )


def replay(opt, seed, modes, factory):
    ref = trace.split.audit.load_pair(trace.split.audit.DEFAULT, opt, seed)["nn"][1]
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid) and ref[
        "torch"
    ] == str(torch.__version__)
    a = config(opt, seed)
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    arms = {
        "nn": trace.Arm(a, "publish", ids, model_factory=train.build),
        "shadow": trace.Arm(a, "publish", ids, model_factory=trace.phase.build),
    }
    nv = arms["nn"]
    for mode in modes[1:]:
        a.mode = mode
        arms[mode] = trace.Arm(a, "publish", ids, model_factory=factory)
    assert all(
        arm.init == ref["init"] and tail.names(arm) == tail.names(nv)
        for arm in arms.values()
    )
    data = []
    for step in trace.STEPS:
        while nv.cursor < step - 1:
            nv.advance(min(93, step - 1 - nv.cursor))
        if step > 1:
            for k, arm in arms.items():
                if k != "nn":
                    tail.copy_state(arm, list(nv.opt.state()))
                    arm.cursor = step - 1
                    arm.rng = nv.rng.clone()
        states = {k: trace.step(arm) for k, arm in arms.items()}
        assert nv.history == ref["history"]["B"][:step]
        for k, arm in arms.items():
            assert arm.history[-1][:2] == nv.history[-1][:2]
            if k != "shadow":
                assert torch.equal(arm.rng, nv.rng)
                for i in (1, 2, 3):
                    assert torch.equal(
                        states[k]["raw"][i][-1], states["nn"]["raw"][i][-1]
                    )
        x = torch.stack(
            [
                torch.stack(
                    [trace.stats(states["shadow"][f], states[k][f]) for f in FIELDS]
                )
                for k in modes
            ]
        )
        assert torch.isfinite(x).all()
        data.append(x.cpu().numpy())
        del states, x
        if step in (1, 32, 64, 1500):
            print(opt, seed, step, flush=True)
    meta = {
        k: ref[k] for k in ("opt", "seed", "init", "data", "device", "torch", "archive")
    }
    meta.update(
        fields=FIELDS,
        steps=trace.STEPS,
        modes=modes,
        source={
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    trace.__file__,
                    trace.phase.__file__,
                    train.__file__,
                    direct.__file__,
                    factory.__code__.co_filename,
                ),
            )
        },
    )
    return meta, np.stack(data)


def main(modes=MODES, factory=build, prefix="operands"):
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
    assert not torch.backends.cuda.matmul.allow_tf32
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            path = args.out / f"{prefix}_{args.opt}{seed}.npz"
            if path.exists():
                raise FileExistsError(path)
            meta, data = replay(args.opt, seed, modes, factory)
            old, prior = paths.read(paths.DEFAULT, args.opt, seed)
            assert list(meta["steps"]) == old["steps"]
            np.testing.assert_array_equal(data[:, 0], prior[:, 1, 0])
            with path.open("xb") as f:
                np.savez_compressed(f, data=data, metadata=json.dumps(meta))
            gc.collect()


if __name__ == "__main__":
    main()
