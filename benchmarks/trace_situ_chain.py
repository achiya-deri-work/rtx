"""Trace SiTU VJPs from saved preactivations to both packed contractions.

Keep one incoming gradient fixed. Decode actual RHT16 operands on the path
that produced each final derivative. Split bilinear cross terms equally
between the two inputs. The decomposition includes all remaining arithmetic
and rounding as an explicitly measured residual.
"""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

import rtx.experimental_direct_projection as direct

from . import measure_down_operands as probe
from .measure_down_reduction import inverse

eden = probe.eden
train = probe.train
STAGES = ("pre", "dy", "down_weight", "adjoint", "partner", "rounding")


def jac(pre):
    g, u = pre
    t = torch.tanh(g / 4)
    v = torch.tanh(u / 25)
    sig = g.sigmoid()
    a = 4 * t * sig
    return torch.cat(
        (((1 - t.square()) * sig + a * (1 - sig)) * (25 * v), a * (1 - v.square())), 1
    )


def split_product(a, b, aq, bq):
    """Split aq @ bq - a @ b symmetrically, including half the interaction."""
    return (aq - a) @ ((b + bq) * 0.5), ((a + aq) * 0.5) @ (bq - b)


def decode(grad, prepared, signs, left_transpose):
    q = grad[0]
    b, sb, sa, f = prepared
    arot = probe.decode(q, sa, f[0])
    brot = probe.decode(b, sb, f[1])
    a = inverse(arot, signs)
    other = inverse(brot, signs)
    left = a.T if left_transpose else a.T.contiguous()
    return left, other, probe.relative(left @ other, arot @ brot.T)


def metrics(values, prefix, ref, observed, pieces):
    total = observed - ref
    base = ref.norm()
    residual = total - sum(pieces)
    values[prefix + "_relative"] = total.norm() / base
    values[prefix + "_ratio"] = observed.norm() / base
    for label, term in zip(STAGES, (*pieces, residual), strict=True):
        values[prefix + "_" + label] = term.norm() / base
        values[prefix + "_" + label + "_share"] = (
            term * total
        ).sum() / total.square().sum()


def derivative_operands(ctx, dy):
    calls = {}
    original = eden._backward_mm

    def capture(
        grad, partner, signs, orientation, draws, plan, tile, mode, *args, **kw
    ):
        result = original(
            grad, partner, signs, orientation, draws, plan, tile, mode, *args, **kw
        )
        # Down and gate/up dW can use the same tile. Only the latter
        # projects 2H rows. Skip the independent down weight derivative.
        if mode == plan.down_dw_tile and grad[0].shape[0] == 512:
            return result
        assert mode not in calls and kw.get("prepared") is not None
        calls[mode] = (grad, kw["prepared"], signs)
        return result

    ctx.needs_input_grad = (True, True, True)
    ctx.saved_tensors = ctx.saved
    with patch.object(eden, "_backward_mm", capture):
        dx, dg, _ = eden._SiTU.backward(ctx, dy)
    return dx.float(), dg.float(), calls


@torch.no_grad()
def local(layer, x, dy):
    x = x.reshape(-1, x.shape[-1]).contiguous()
    dy = dy.reshape_as(x).contiguous()
    g, w = layer.gate_up_proj.weight, layer.down_proj.weight
    m, h = x.shape[0], w.shape[1]
    ctx = probe.src.base._Capture()
    plan = eden._DenseRotationPlan(
        **{key: getattr(layer.plan, key) for key in eden._DENSE_FIELDS}
    )
    eden._SiTU.forward(ctx, x, g, w, 0.5, plan, False, None)
    dx, dg, calls = derivative_operands(ctx, dy)
    r, pre = ctx.saved[:2]
    eq = r[:, None]
    xs, gs, ws, ys = x.float(), g.float(), w.float(), dy.float()
    gu = pre.view(m // 8, h // 8, 8, 8, 2).transpose(1, 2).reshape(m, h, 2)
    j0 = jac((xs @ gs.T).chunk(2, 1))
    j1 = jac(gu.float().unbind(-1))
    yq, wq, check0 = decode(*calls["adjoint_paired_wide"], False)
    adx, gq, check1 = decode(*calls["row_restore"], False)
    adw, xq, check2 = decode(*calls[plan.gu_dw_tile], True)
    adx = adx / eq
    adw = adw.T / eq
    xq = xq * eq
    dz = ys @ ws
    dzq = yq @ wq
    from_dy, from_down = split_product(ys, ws, yq, wq)
    # The order of the preactivation and down-product changes is averaged.
    avg_j = (j0 + j1) * 0.5
    step_pre = (j1 - j0) * ((dz + dzq) * 0.5).repeat(1, 2)
    step_dy = avg_j * from_dy.repeat(1, 2)
    step_w = avg_j * from_down.repeat(1, 2)
    first = j0 * dz.repeat(1, 2)
    current = j1 * dzq.repeat(1, 2)
    steps = (step_pre, step_dy, step_w)
    values = {
        "rotation": torch.stack((check0, check1, check2)).amax(),
        "chain": probe.relative(first + sum(steps), current),
        "dz_relative": probe.relative(dzq, dz),
        "jac_relative": probe.relative(j1, j0),
        "adj_x_relative": probe.relative(adx, current),
        "adj_w_relative": probe.relative(adw, current),
        "w_relative": probe.relative(wq, ws),
        "g_relative": probe.relative(gq, gs),
        "x_relative": probe.relative(xq, xs),
        "dy_relative": probe.relative(yq, ys),
    }

    def measure(name, output, expected, earlier, ad, weight, aq, wq):
        pieces = (*earlier, *split_product(ad, weight, aq, wq))
        metrics(values, name, expected, output, pieces)

    measure("dx", dx, first @ gs, [t @ gs for t in steps], current, gs, adx, gq)
    for index, name in enumerate(("gate", "up")):
        sl = slice(index * h, (index + 1) * h)
        measure(
            name,
            dg[sl],
            first[:, sl].T @ xs,
            [t[:, sl].T @ xs for t in steps],
            current[:, sl].T,
            xs,
            adw[:, sl].T,
            xq,
        )
    out = torch.stack(list(values.values()))
    assert torch.isfinite(out).all()
    row = dict(zip(values, out.tolist(), strict=True))
    assert row["chain"] < 1e-5 and row["rotation"] < 1e-5
    assert max(row[f"{key}_rounding"] for key in ("dx", "gate", "up")) < 0.004
    return row


@torch.no_grad()
def projection(layer, x, dy, name):
    w = layer.weight
    x = x.reshape(-1, w.shape[1]).contiguous()
    dy = dy.reshape(-1, w.shape[0]).contiguous()
    u = torch.rand(dy.numel() // 8 + 256, device=dy.device)
    q, sa, _, _, f, _, _, _, b, sb = direct._direct_axes(dy, u[256:], [x, w])
    actual = direct._gemm(q, b, sa, sb, f, layer.plan["dx"]).float()
    yq = probe.decode(q, sa, f[0])
    wq = probe.decode(b, sb, f[1]).T
    y, w = dy.float(), w.float()
    ref = y @ w
    terms = split_product(y, w, yq, wq)
    error = actual - ref
    values = {
        "relative": probe.relative(actual, ref),
        "ratio": actual.norm() / ref.norm(),
        "dy": probe.relative(yq, y),
        "weight": probe.relative(wq, w),
        "rounding": probe.relative(actual, yq @ wq),
    }
    for key, term in zip(
        ("dy", "weight", "rounding"), (*terms, error - sum(terms)), strict=True
    ):
        values[key + "_share"] = (term * error).sum() / error.square().sum()
    result = torch.stack(list(values.values()))
    assert torch.isfinite(result).all() and values["rounding"] < 0.004
    return {name + "_" + k: v for k, v in zip(values, result.tolist(), strict=True)}


def sample(arm, held, t):
    # Capture the same forward, then request gradients at all three
    # boundaries. Run local VJPs after the graph has finished backprop.
    modules = [
        p
        for layer in arm.model.layers
        for p in (layer.self_attn.qkv_proj, layer.self_attn.out_proj, layer.mlp)
    ]
    saves = {}

    def keep(module, args, out):
        assert module not in saves
        saves[module] = (args[0].detach(), out)

    handles = [p.register_forward_hook(keep) for p in modules]
    try:
        loss, _ = probe.e32_masked.score(arm.model, held)
        grads = torch.autograd.grad(loss, [saves[p][1] for p in modules])
    finally:
        for hook in handles:
            hook.remove()
    rows = []
    for j in range(0, len(modules), 3):
        row = {"step": t, "block": j // 3 + 1, "loss": loss.item()}
        for pos, name in enumerate(("qkv", "out", "situ")):
            module = modules[j + pos]
            args = module, saves[module][0], grads[j + pos]
            row.update(local(*args) if name == "situ" else projection(*args, name))
        # The shared training loop prints two scalar diagnostics per batch.
        row.update(nn_local=row["dx_relative"], both_local=row["gate_relative"])
        rows.append(row)
    return rows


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
        patch.object(probe, "sample", sample),
    ):
        for seed in args.seeds:
            record = probe.run(args.opt, seed)
            for row in record["rows"]:
                del row["nn_local"], row["both_local"]
            for fn in (__file__, inverse.__code__.co_filename):
                path = Path(fn)
                record["source"][path.name] = sha256(path.read_bytes()).hexdigest()
            with (args.out / f"chain_{args.opt}{seed}.json").open("x") as f:
                json.dump(record, f, allow_nan=False)
