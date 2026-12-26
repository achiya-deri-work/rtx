"""Token and sample cancellation in the measured D512 activation gradient."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.cpp_extension import load

from . import measure_down_operands as probe

eden = probe.eden
train = probe.train


def inverse(rotated, signs):
    """The transpose of H D is D H for this normalized, symmetric H."""
    m = rotated.shape[1]
    s = torch.where(signs.repeat(m // 128) < 0.5, -1.0, 1.0)
    return (probe.rotate(rotated.T, torch.ones_like(signs)) * s).T.contiguous()


def token_energy(y, z, yq, zq):
    # Each token contributes one outer product. Evaluate the error via
    # dy z^T + yq dz^T to avoid subtracting nearly equal squared norms.
    def dot(a, b):
        return (a * b).sum(1).double()

    yl, zl = dot(y, y), dot(z, z)
    ey, ez = yq - y, zq - z
    ss = yl * zl
    ee = dot(ey, ey) * zl + dot(yq, yq) * dot(ez, ez) + 2 * dot(ey, yq) * dot(z, ez)
    return ss, ee.clamp_min(0)


def groups(y, z, yq, zq, length):
    def parts(a, b):
        return torch.bmm(
            a.reshape(-1, length, a.size(1)).transpose(1, 2),
            b.reshape(-1, length, b.size(1)),
        )

    ref = parts(y, z)
    delta = parts(yq, zq) - ref
    return ref.square().sum((1, 2)).double(), delta.square().sum((1, 2)).double()


def reduction(y, z, yq, zq, ref, approx, length):
    signal, noise = token_energy(y, z, yq, zq)
    ss, ee = groups(y, z, yq, zq, length)
    total = ref.norm().double()
    err = (approx - ref).norm().double()
    s = signal.sum().sqrt()
    e = noise.sum().sqrt()
    batch = ss.sum().sqrt()
    delta = ee.sum().sqrt()
    return {
        "token_relative": e / s,
        "sequence_relative": delta / batch,
        "relative": err / total,
        "signal_within": batch / s,
        "signal_across": total / batch,
        "signal_total": total / s,
        "noise_within": delta / e,
        "noise_across": err / delta,
        "noise_total": err / e,
        "effective_tokens": signal.sum().square() / signal.square().sum(),
        "error_tokens": noise.sum().square() / noise.square().sum(),
    }


def oracle_correction(y, z, yq, zq, ref, approx, length):
    # Exact group mean component added back to the approximate product.
    # Score the leverage of this subspace, independent of implementation cost.
    def mean_product(a, b):
        ya = a.view(-1, length, a.size(1)).mean(1)
        zb = b.view(-1, length, b.size(1)).mean(1)
        return (ya.T @ zb) * length

    common = mean_product(y, z)
    corrected = approx + (common - mean_product(yq, zq))
    return probe.relative(corrected, ref), common.norm() / ref.norm()


@torch.no_grad()
def local(layer, x, dy, mask):
    g, w = layer.gate_up_proj.weight, layer.down_proj.weight
    x = x.reshape(-1, x.shape[-1]).contiguous()
    dy = dy.reshape_as(x).contiguous()
    m = x.shape[0]
    h = w.shape[1]
    cap = probe.src.base._Capture()
    plan = eden._DenseRotationPlan(
        **{k: getattr(layer.plan, k) for k in eden._DENSE_FIELDS}
    )
    eden._SiTU.forward(cap, x, g, w, 0.5, plan, False, None)
    _, pre, *packed = cap.saved
    gu = pre.view(m // 8, h // 8, 8, 8, 2).transpose(1, 2).reshape(m, h, 2)
    z = probe.situ_glu(*gu.float().unbind(-1))
    sw, sx = torch.rand(2, 128, device=x.device).unbind()
    _, tx, q, tw, peak = eden._dual_peaks(dy, sx, sw)
    first = [*packed[6:9], sx, tx, peak[:1], torch.rand_like(tx, dtype=torch.float32)]
    second = [*packed[9:12], sw, tw, peak[1:], torch.rand_like(tw, dtype=torch.float32)]
    out = probe.src.base._native(
        first,
        second,
        1,
        "projection",
        plan.down_tile,
        plan.z_tile,
        joint_tile=plan.joint_tile,
    )
    b, sb, sa, f = out[4:]
    arot = probe.decode(q, sa, f[0])
    brot = probe.decode(b, sb, f[1])
    y = dy.float()
    yq, zq = inverse(arot, sw), inverse(brot, sw)
    ref = y.T @ z
    approx = yq.T @ zq
    stats = reduction(y, z, yq, zq, ref, approx, 512)
    stats["inverse_diff"] = probe.relative(approx, arot @ brot.T)
    stats["dy_only"] = probe.relative(yq.T @ z, ref)
    stats["z_only"] = probe.relative(y.T @ zq, ref)
    for size in (16, 128, 512, m):
        stats[f"correct_{size}"], stats[f"common_{size}"] = oracle_correction(
            y, z, yq, zq, ref, approx, size
        )
    # Exact replacement of a selected projection in token space. Masked
    # rows are known at the model input and need no gradient data to select.
    mask = mask.reshape(-1)
    for role, select in (("masked", mask), ("visible", ~mask)):
        keep = select.float().view(-1, 1)
        sub = (y * keep).T @ z
        diff = (yq * keep).T @ zq - sub
        stats[role + "_signal"] = sub.norm() / ref.norm()
        stats[role + "_noise"] = diff.norm() / ref.norm()
    metrics = torch.stack(list(stats.values()))
    assert metrics.isfinite().all() and stats["inverse_diff"] < 1e-4
    result = dict(zip(stats, metrics.tolist(), strict=True))
    # Require an exact replay of the earlier native down gradient metric.
    native = eden._product(
        q, b, sa, sb, f, [], plan.down_dw_tile, plan.adjoint_warps, False, 1, 16
    )[0].float()
    result["nn_local"] = probe.relative(native, ref).item()
    bb, ss, st, ff = probe.src.pair(first, [pre, second[2], *second[2:]], True)[4:]
    both = eden._product(
        q, bb, st, ss, ff, [], plan.down_dw_tile, plan.adjoint_warps, False, 1, 16
    )[0].float()
    result["both_local"] = probe.relative(both, ref).item()
    return result


_sample = probe.sample


def sample(arm, held, t):
    mask = held[0] == probe.e32_masked.MASK
    assert torch.all(mask.sum(1) == probe.e32_masked.HIDDEN)

    with patch.object(probe, "local", partial(local, mask=mask)):
        rows = _sample(arm, held, t)
    return rows


def run(opt, seed):
    with patch.object(probe, "sample", sample):
        data = probe.run(opt, seed)
    data["source"][Path(__file__).name] = sha256(
        Path(__file__).read_bytes()
    ).hexdigest()
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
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
    with (
        torch._dynamo.config.patch(recompile_limit=64),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        for seed in train.SEEDS:
            result = run(args.opt, seed)
            with (args.out / f"reduction_{args.opt}{seed}.json").open("x") as f:
                json.dump(result, f, allow_nan=False)
