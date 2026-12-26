"""Offline NVFP4 projection fitting. Runtime uses unmodified frozen Eden kernels."""

import torch

from rtx._frozen_eden import _fixed_operand

from .eden_qkv_source import decode
from .reference_ms_eden import fp4_rne

OUTER = 2**-10
BLOCK = 16


def codes(q):
    # q contains exactly representable signed E2M1 values.
    a = q.abs()
    i = torch.where(a <= 2, a * 2, torch.where(a == 6, 7, a + 2))
    return i.to(torch.uint8) | ((q < 0).to(torch.uint8) << 3)


def encode(q, s):
    n, k = q.shape
    c = codes(q)
    data = c[:, ::2] | (c[:, 1::2] << 4)
    scales = (
        (s / OUTER)
        .reshape(n // 128, 4, 32, k // 128, 2, 4)
        .permute(0, 3, 4, 2, 1, 5)
        .reshape(n, k // 16)
        .to(torch.float8_e4m3fn)
    )
    return data, scales


def unpack(data, scales):
    n, b = scales.shape
    s = (
        scales.float()
        .reshape(n // 128, b // 8, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(n, b)
        * OUTER
    )
    w = decode(data, scales, OUTER).float()
    return w, s


def alternatives(center):
    # 17 consecutive positive E4M3 values near amax/6, including clipping candidates.
    code = (
        (center.abs().amax(-1) / (6 * OUTER))
        .clamp(2**-6, 448)
        .to(torch.float8_e4m3fn)
        .view(torch.uint8)
        .int()
    )
    ids = (code[:, None] + torch.arange(-6, 11, device=center.device)).clamp(8, 126)
    return ids.byte().view(torch.float8_e4m3fn).float() * OUTER


def metric_matrices(x, z, reg):
    # Minimize ||Z Q.T - X W.T||^2 / T + lambda ||Q-W||^2 .
    # Z is the activation the frozen kernel actually consumes.
    h = z.T @ z / len(z)
    c = x.T @ z / len(z)
    ridge = h.diagonal().mean() * reg
    for mat in (h, c):
        mat.diagonal().add_(ridge)
    return h, c


def sweep(weight, decoded, scales, h, c, *, reverse=False):
    """One block coordinate sweep. Compare every candidate with leaving the block unchanged."""
    n, k = weight.shape
    rows = torch.arange(n, device=weight.device)
    residual = weight @ c - decoded @ h
    blocks = (
        h.view(k // BLOCK, BLOCK, k // BLOCK, BLOCK)
        .diagonal(dim1=0, dim2=2)
        .permute(2, 0, 1)
    )
    inverse = torch.linalg.inv_ex(blocks)[0]
    for j in reversed(range(k // BLOCK)) if reverse else range(k // BLOCK):
        sl = slice(j * BLOCK, (j + 1) * BLOCK)
        r = residual[:, sl]
        here = decoded[:, sl]
        target = here + r @ inverse[j]
        s = alternatives(target)
        proposal = fp4_rne(target[:, None, :] / s[:, :, None]) * s[:, :, None]
        delta = proposal - here[:, None, :]
        change = (
            delta
            * ((delta.view(-1, BLOCK) @ blocks[j]).view_as(delta) - 2 * r[:, None, :])
        ).sum(-1)
        best = change.argmin(1)
        improve = change[rows, best] < 0
        scales[:, j] = torch.where(improve, s[rows, best], scales[:, j])
        d = torch.where(improve[:, None], delta[rows, best], 0.0)
        here.add_(d)
        residual.addmm_(d, h[sl], alpha=-1)
    return decoded, scales


def pack_result(decoded, s):
    q = decoded.reshape(*s.shape, 16) / s[..., None]
    data, scales = encode(q.flatten(1), s)
    if not torch.equal(decode(data, scales, OUTER).float(), decoded):
        raise ValueError("Invalid fitted weight layout")
    return data, scales


@torch.no_grad()
def fit(w, data, scale, x=None):
    weight = w.float()
    original, s = unpack(data, scale)
    decoded = original.clone()
    if x is None:
        h = c = torch.eye(w.shape[1], device=w.device)
    else:
        if x.ndim != 2 or x.shape[1] != w.shape[1] or x.shape[0] % 128:
            raise ValueError("Calibration requires whole 128-row tiles")
        a, b, f = _fixed_operand(x.contiguous(), False)
        z = decode(a, b, f[0]).float()
        h, c = metric_matrices(x.float(), z, 0.03)
    sweep(weight, decoded, s, h, c)
    if x is not None:
        sweep(weight, decoded, s, h, c, reverse=True)
    d = decoded - original
    # Verify the complete quadratic objective, independently of per-block scores.
    change = (d * (d @ h - 2 * (weight @ c - original @ h))).sum(1)
    if not torch.isfinite(change).all() or change.max() > 1e-6:
        raise ValueError("Invalid or increased fit objective")
    return pack_result(decoded, s)
