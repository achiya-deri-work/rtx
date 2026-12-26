"""Is amax/4 still useful after rotation? Compare decoded 4/6 with amax/6 on trained inputs."""

import argparse
from pathlib import Path

import torch

from . import probe_muon_hadamard as probe
from .eden_qkv_source import decode
from .reference_ms_eden import fp4_rne
from .report_eden_matrix import write


def rotate(x, signs):
    mask = 1 - 2 * ((signs[:, None] >> torch.arange(16, device=x.device)) & 1)
    y = x.float() * mask.flatten()
    for j in range(7):
        a, b = y.reshape(-1, 2, 1 << j).unbind(1)
        y = torch.stack((a + b, a - b), 1)
    return y.view_as(x) * (128**-0.5)


def candidate(x, level, outer):
    # Keep division in FP32. Multiplying by a rounded reciprocal puts
    # 1.7812498807907104 / 6 exactly on an E4M3 midpoint.
    divisor = x.new_tensor(level * outer)
    s = (x.abs().amax(-1, keepdim=True) / divisor).clamp(2**-6, 448).to(
        torch.float8_e4m3fn
    ).float() * outer
    return fp4_rne(x * s.reciprocal()) * s


def compare(x, actual, outer):
    a = x.reshape(-1, 16)
    q6, q4 = [candidate(a, k, outer) for k in (6, 4)]

    def block_error(q):
        # The CuTe encoder accumulates four pairs per lane before adding halves.
        d = (q - a).reshape(-1, 2, 4, 2)
        pairs = torch.addcmul(d[..., 1].square(), d[..., 0], d[..., 0])
        halves = sum(pairs.unbind(-1))
        return halves[:, 0] + halves[:, 1]

    e6, e4 = map(block_error, (q6, q4))
    use4 = e4 < e6
    # Compare to the real packed result. Near ties can flip with FP32 reduction order.
    got = actual.reshape(-1, 16)
    e = block_error(got)
    mismatches = (got != torch.where(use4[:, None], q4, q6)).any(-1)
    if mismatches.any() or e.sum() > e6.sum():
        raise ValueError((int(mismatches.sum()), len(e)))
    return q6.view_as(x), {
        "blocks": len(e),
        "four": int(use4.sum()),
        "mismatches": int(mismatches.sum()),
        "sse6": e6.sum().item(),
        "sse46": e.sum().item(),
    }


@torch.no_grad()
def run(root, seed, out):
    samples, meta = probe.inputs(root, seed)
    masks, keys, _ = probe.train.schedule(seed)
    rows = []
    for i, (x, w) in enumerate(samples):
        mask = masks[i].cuda()
        target = x.float() @ w.float().T
        for size in (0, 128):
            packed = probe.train.pack.pack(x, w, mask, keys[0, i].cuda(), size, "46")
            row = {
                "seed": seed,
                "samples_hash": meta["samples_hash"],
                "layer": i // 2,
                "projection": "o" if i % 2 else "qkv",
                "rht": size,
            }
            six = []
            fit = []
            for j, t in enumerate((x, w)):
                outer = 2 ** (-7 - 3 * j)
                actual = decode(*packed[2 * j : 2 * j + 2], outer).float()
                q, stats = compare(
                    rotate(t, mask) if size else t.float(), actual, outer
                )
                six.append(q)
                fit.append(actual)
                row.update({"xw"[j] + "_" + k: v for k, v in stats.items()})
            row["signal"] = target.square().sum().item()
            for name, (a, b) in (("six", six), ("fit", fit)):
                row[name] = (a @ b.T - target).square().sum().item()
            rows.append(row)
    write(out, f"six{seed}", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--seed", type=int, required=True, choices=(711, 712))
    p.add_argument("--out", type=Path, default=probe.train.ROOT)
    a = p.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with probe.snap.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        run(a.root, a.seed, a.out)
