"""Separate down dW errors on learned states with local FP32 products."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.cpp_extension import load

from rtx.models.decoder import situ_glu

from . import e32_masked
from . import masked_down_source as study

train = study.train
src = study.src
eden = src.eden
STEPS = (0, 384, 756, 1128, 1500)


def decode(q, s, f):
    h, m2 = q.shape
    m = 2 * m2
    codes = torch.stack((q & 15, q >> 4), -1).view(h, m // 16, 16).int()
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=q.device)
    scale = (
        s.float()
        .view(h // 128, m // 128, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(h, m // 16, 1)
    )
    return (torch.where(codes < 8, 1.0, -1.0) * table[codes % 8] * scale * f).view(h, m)


def rotate(x, signs):
    m, k = x.shape
    v = x.float() * torch.where(signs.repeat(m // 128)[:, None] < 0.5, -1.0, 1.0)
    t = v.T.reshape(k, m // 16, 16)
    for j in (1, 2, 4, 8):
        a, b = t.view(k, m // (2 * j), 2, j).unbind(2)
        t = torch.stack((a + b, a - b), 2)
    return t.view(k, m) * 0.25


def relative(a, b):
    return (a - b).norm() / b.norm()


@torch.no_grad()
def local(layer, x, dy):
    g, w = layer.gate_up_proj.weight, layer.down_proj.weight
    x = x.reshape(-1, x.shape[-1]).contiguous()
    dy = dy.reshape_as(x).contiguous()
    m = x.shape[0]
    h = w.shape[1]
    capture = src.base._Capture()
    plan = eden._DenseRotationPlan(
        **{key: getattr(layer.plan, key) for key in eden._DENSE_FIELDS}
    )
    eden._SiTU.forward(capture, x, g, w, 0.5, plan, False, None)
    _, pre, *packed = capture.saved
    gu = pre.view(m // 8, h // 8, 8, 8, 2).transpose(1, 2).reshape(m, h, 2)
    z = situ_glu(*gu.float().unbind(-1))
    z0 = situ_glu(*(x.float() @ g.float().T).chunk(2, dim=1))
    oracle = dy.float().T @ z0
    at_pre = dy.float().T @ z
    sw, sx = torch.rand(2, 128, device=x.device).unbind()
    _, tx, q, tw, peak = eden._dual_peaks(dy, sx, sw)
    first = [*packed[6:9], sx, tx, peak[:1], torch.rand_like(tx, dtype=torch.float32)]
    second = [*packed[9:12], sw, tw, peak[1:], torch.rand_like(tw, dtype=torch.float32)]
    az = rotate(z, sw)
    ay = rotate(dy, sw)
    result = {
        "pre_error": relative(at_pre, oracle),
        "pre_z": relative(z, z0),
        "rotation": relative(ay @ az.T, at_pre),
    }
    for key in src.MODES[:-1]:
        inp = second if key in ("nn", "scale") else [pre, second[2], *second[2:]]
        if key == "nn":
            out = src.base._native(
                first,
                inp,
                1,
                "projection",
                plan.down_tile,
                plan.z_tile,
                joint_tile=plan.joint_tile,
            )
        else:
            out = src.pair(first, inp, key != "z")
        b, sb, sa, f = out[4:]
        yq = decode(q, sa, f[0])
        zq = decode(b, sb, f[1])
        if key == "nn":
            result["dy_only"] = relative(yq @ az.T, at_pre)
            result["dy_operand"] = relative(yq, ay)
            control = yq
        else:
            assert torch.equal(control, yq)
        native = eden._product(
            q, b, sa, sb, f, [], plan.down_dw_tile, plan.adjoint_warps, False, 1, 16
        )[0].float()
        result[key + "_z_operand"] = relative(zq, az)
        result[key + "_z_only"] = relative(ay @ zq.T, at_pre)
        result[key + "_arithmetic"] = relative(native, yq @ zq.T)
        result[key + "_local"] = relative(native, at_pre)
        result[key + "_total"] = relative(native, oracle)
        result[key + "_floor"] = (sb.view(torch.uint8) == 8).float().mean()
    values = torch.stack(list(result.values()))
    assert values.isfinite().all()
    result = dict(zip(result, values.tolist(), strict=True))
    assert (
        result["rotation"] < 1e-4
        and max(result[k + "_arithmetic"] for k in src.MODES[:-1]) < 0.004
    )
    return result


def sample(arm, held, t):
    # Probe a fixed validation batch separately from the ordered training graph.
    saves = []

    def keep(module, args, out):
        saves.append((module, args[0].detach(), out))

    handles = [layer.mlp.register_forward_hook(keep) for layer in arm.model.layers]
    try:
        loss, _ = e32_masked.score(arm.model, held)
        assert len(saves) == len(handles)
        grads = torch.autograd.grad(loss, [row[2] for row in saves])
    finally:
        for handle in handles:
            handle.remove()
    rows = []
    for i, ((layer, x, _), dy) in enumerate(zip(saves, grads, strict=True)):
        rows.append(
            {"step": t, "block": i + 1, "loss": loss.item(), **local(layer, x, dy)}
        )
    return rows


def run(opt, seed):
    ref = study.split.audit.load_pair(study.split.audit.DEFAULT, opt, seed)["nn"][1]
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((study.trace.phase.ROOT / "d512" / "plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
    )
    ids, _ = train.batches(train.DATA, a)
    assert train.job.digest(ids[: a.steps].split(64)) == ref["data"]
    assert train.job.digest([ids[a.steps :]]) == ref["validation"]
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    arm = study.trace.Arm(a, "publish", ids, model_factory=train.build)
    assert arm.init == ref["init"] and str(torch.__version__) == ref["torch"]
    rows = []
    for t in STEPS:
        while arm.cursor < t:
            arm.advance(min(93, t - arm.cursor))
        assert arm.history == ref["history"]["B"][:t]
        torch.cuda.manual_seed(31000 + seed)
        rows.extend(sample(arm, ids[a.steps], t))
        print(opt, seed, t, rows[-1]["nn_local"], rows[-1]["both_local"], flush=True)
    return {
        "opt": opt,
        "seed": seed,
        "device": ref["device"],
        "rows": rows,
        "init": arm.init,
        "data": ref["data"],
        "source": {
            **study.hashes(),
            Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    }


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
    assert not torch.backends.cuda.matmul.allow_tf32
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in args.seeds:
            result = run(args.opt, seed)
            with (args.out / f"local_{args.opt}{seed}.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
