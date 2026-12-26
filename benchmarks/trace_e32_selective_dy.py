"""Separate gradient and partner errors on recorded NVFP4 projection operands."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import masked_e32_spectrum as spectrum
from . import train_e32_selective_dy as train

pack = train.pack
STEPS = (16, 64, 384, 756, 1128, 1500)
CANDIDATES = ("nv", "qko", "dy", "qko_three")


def decode(q, s, outer):
    # Undo the [128 rows, 128 values] scale layout of the paired GEMM.
    m, k = q.size(0), 2 * q.size(1)
    scales = (
        s.float()
        .reshape(m // 128, k // 128, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, k // 16, 1)
    )
    table = torch.tensor(
        [0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6],
        device=q.device,
        dtype=torch.float32,
    )
    codes = torch.stack([q & 15, q >> 4], -1).long().reshape(m, k // 16, 16)
    return (table[codes] * (scales * outer)).view(m, k)


def stats(x, y):
    return torch.stack([x.square().sum(), y.square().sum(), (x - y).square().sum()])


def outputs(y, u, x, w, key, plan):
    with pack.specialize(key) as changed:
        qx, ax, qw, aw, fx, fw, xt, xa, wt, wa = pack.direct._axes_impl(
            y, u, [x, w], seeded=True
        )
    assert sum(changed.values()) == 1
    _, dx, dw, order = plan
    assert order == "dw_first"
    gx, gw = pack.direct._direct_products(
        [qx, wt, ax, wa, fx], [qw, xt, aw, xa, fw], dx, dw, False
    )
    return {"dx": (qx, ax, fx, wt, wa, gx), "dw": (qw, aw, fw, xt, xa, gw)}


@torch.no_grad()
def compare(y, u, x, w, plan, role, step, block, weight_grad, moment, clip):
    results = {}
    for key in CANDIDATES:
        if role == "o" and key == "dy":
            continue
        results[key] = outputs(y, u, x, w, key, plan)
    assert torch.equal(results["nv"]["dw"][-1], weight_grad)
    rows = []
    for direction in ("dx", "dw"):
        row = direction == "dx"
        raw = y.float() if row else y.T.float()
        partner = w.T.float() if row else x.T.float()
        q0, _, f0, p0, s0, _ = results["nv"][direction]
        ref_partner = decode(p0, s0, f0[1])
        target = raw @ partner.T
        target_p = raw @ ref_partner.T
        for key, out in results.items():
            q, s, f, p, t, product = out[direction]
            assert torch.equal(p, p0) and torch.equal(
                t.view(torch.uint8), s0.view(torch.uint8)
            )
            assert f[1].item() == (1 / 1024 if row else 1 / 128)
            dy = decode(q, s, f[0])
            decoded = dy @ ref_partner.T
            grad_only = dy @ partner.T
            actual = product.float()
            metrics = {
                "dy": stats(raw, dy),
                "partner": stats(partner, ref_partner),
                "dy_only": stats(target, grad_only),
                "partner_only": stats(target, target_p),
                "both": stats(target, decoded),
                "kernel": stats(target, actual),
                "accum": stats(decoded, actual),
            }
            if not row:
                versions = {
                    "dy_only": grad_only,
                    "partner_only": target_p,
                    "both": decoded,
                    "kernel": actual,
                }
                split_stats(metrics, "dw", target, versions)
                if moment is not None:
                    solution = solver(target, moment, clip)
                    split_stats(
                        metrics,
                        "ns",
                        solution,
                        {k: solver(g, moment, clip) for k, g in versions.items()},
                    )
            if key == "nv":
                native = dy
            if role == "qkv":

                def v(t, row=row):
                    return t[:, 1024:] if row else t[1024:]

                metrics["v"] = stats(v(raw), v(dy))
                metrics["v_change"] = stats(v(native), v(dy))
                metrics["qk"] = stats(
                    raw[:, :1024] if row else raw[:1024],
                    dy[:, :1024] if row else dy[:1024],
                )
                if key != "dy":
                    assert torch.equal(
                        q[:, 512:] if row else q[1024:],
                        q0[:, 512:] if row else q0[1024:],
                    )
                    if f[0] == f0[0]:
                        assert torch.equal(v(native), v(dy))
            values = torch.stack(list(metrics.values()))
            assert torch.isfinite(values).all() and (values[:, 0] > 0).all()
            assert metrics["accum"][2] < 0.0001 * metrics["accum"][0], (
                role,
                key,
                direction,
                metrics["accum"],
            )
            rows.append(
                {
                    "step": step,
                    "block": block,
                    "role": role,
                    "direction": direction,
                    "key": key,
                    "outer": f[0].item(),
                    "stats": dict(zip(metrics, values.tolist(), strict=True)),
                }
            )
    return rows


def solver(dw, moment, clip):
    """One counterfactual solve with fixed global clip and previous momentum."""
    g = dw.bfloat16().float() * clip
    look = g.lerp(moment.lerp(g, 0.05), 0.95).bfloat16().float()
    u = spectrum.unit(look.view(-1, 64 if dw.shape[0] == 1536 else 512, 512))
    for _ in range(5):
        u = spectrum.iterate(u)
    return u.reshape_as(dw)


def split_stats(metrics, prefix, target, versions):
    roles = ("q", "k", "v") if target.shape[0] == 1536 else ("o",)
    for i, name in enumerate(roles):
        region = slice(512 * i, 512 * (i + 1))
        for key, value in versions.items():
            metrics[f"{prefix}_{name}_{key}"] = stats(target[region], value[region])


def capture(a, ids, ref):
    tape = []
    original = pack.direct._axes_impl

    def trace(y, u, sources, *, seeded=False):
        if torch.cuda.is_current_stream_capturing():
            assert seeded and len(sources) == 2
            tape.append(tuple(v.detach().clone() for v in (y, u, *sources)))
        return original(y, u, sources, seeded=seeded)

    with patch.object(pack.direct, "_axes_impl", trace):
        arm, _ = train.base.capture(a, "nv", ids, ref)
    assert len(tape) == 12
    return arm, tape


def run(board, root, seeds):
    arm = None
    for seed in seeds:
        a, ids, ref, meta, plan = train.setup(board, seed)
        path = root / f"operands_{a.opt}{seed}.json"
        if path.exists():
            raise FileExistsError(path)
        if arm is None:
            arm, tape = capture(a, ids, ref)
        else:
            train.base.reuse(arm, a, ids, ref)
        rows = []
        for step in STEPS:
            while arm.cursor < step - 1:
                arm.advance(min(93, step - 1 - arm.cursor))
            params = {
                (name, i): getattr(layer.self_attn, name + "_proj").weight
                for i, layer in enumerate(arm.model.layers, 1)
                for name in ("qkv", "out")
            }
            weights = {k: p.detach().clone() for k, p in params.items()}
            moments = {
                id(p): buf.clone()
                for p, _, buf, _ in arm.opt.embedded
                if id(p) in {id(t) for t in params.values()}
            }
            assert len(moments) == (12 if board else 0)
            arm.advance(1)
            assert arm.history == ref["history"]["publish"][:step]
            clip = (1 / (torch.tensor(arm.history[-1][2], device="cuda") + 1e-6)).clamp(
                max=1
            )
            for y, u, x, w in tape:
                name = "qkv" if w.shape[0] == 1536 else "out"
                (block,) = [
                    i
                    for (r, i), value in weights.items()
                    if r == name and torch.equal(w, value)
                ]
                weights.pop((name, block))
                param = params[name, block]
                rows.extend(
                    compare(
                        y,
                        u,
                        x,
                        w,
                        a.tuning[name + "nv"],
                        "qkv" if name == "qkv" else "o",
                        step,
                        block,
                        param.grad,
                        moments.get(id(param)),
                        clip,
                    )
                )
            assert not weights
            print(a.opt, seed, "verified", step, flush=True)
        assert arm.check(ids[a.steps :]) == ref["checks"][-1]["validation"]["publish"]
        doc = {
            "meta": meta,
            "plan": plan,
            "rows": rows,
            "source": {
                **train.sources(),
                Path(spectrum.__file__).name: sha256(
                    Path(spectrum.__file__).read_bytes()
                ).hexdigest(),
                Path(__file__).name: sha256(Path(__file__).read_bytes()).hexdigest(),
            },
        }
        with path.open("x") as f:
            json.dump(doc, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=[0, 1])
    p.add_argument("out", type=Path)
    p.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        choices=train.base.archive.SEEDS,
        default=train.base.archive.SEEDS,
    )
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train.base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.board, args.out, args.seeds)
