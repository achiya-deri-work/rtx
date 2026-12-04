"""Compare equivalent Q prologue forward factorizations on contiguous packed BF16 input."""
import argparse
import json
import random
import statistics
import time
from pathlib import Path

import torch
import triton
import triton.language as tl

from rtx.kernels.qk_prologue import _amax_bits, _forward, _mxfp8_scale


@triton.jit
def _prepare_affine(W, LOG, A, D: tl.constexpr):
    h = tl.program_id(0)
    d = tl.arange(0, D)
    tl.store(A + h * D + d, tl.load(W + d) * tl.exp(tl.load(LOG + h)))


@triton.jit
def _prepare_table(W, LOG, S, C, TAB, T, H: tl.constexpr, D: tl.constexpr, R: tl.constexpr):
    row = tl.program_id(0) * R + tl.arange(0, R)
    t = row // H
    d = tl.arange(0, D // 2)
    offsets = t[:, None] * (D // 2) + d[None, :]
    s = tl.load(S + offsets, (t < T)[:, None], 0)
    c = tl.load(C + offsets, (t < T)[:, None], 0)
    w0 = tl.load(W + d)
    w1 = tl.load(W + d + D // 2)
    if LOG is not None:
        gain = tl.exp(tl.load(LOG + (row % H)))
        w0 = w0[None, :] * gain[:, None]
        w1 = w1[None, :] * gain[:, None]
    out = TAB + row[:, None] * (2 * D) + d[None, :]
    tl.store(out, c * w0, (t < T)[:, None])
    tl.store(out + D // 2, s * w1, (t < T)[:, None])
    tl.store(out + D, s * w0, (t < T)[:, None])
    tl.store(out + 3 * (D // 2), c * w1, (t < T)[:, None])


@triton.jit
def _apply(X, W, LOG, S, C, TAB, Y, SF, RSTD, T, H: tl.constexpr, D: tl.constexpr,
           BT: tl.constexpr, BH: tl.constexpr, MX: tl.constexpr, KIND: tl.constexpr):
    # One tile spans BT tokens and BH heads. A position-dependent coefficient
    # has no head axis until broadcast into the multiplies that consume it.
    r = tl.arange(0, BT * BH)
    t0 = tl.program_id(0) // triton.cdiv(H, BH) * BT
    h0 = tl.program_id(0) % triton.cdiv(H, BH) * BH
    t = t0 + r // BH
    h = h0 + r % BH
    row = t * H + h
    active = (t < T) & (h < H)
    d = tl.arange(0, D // 2)
    off = row[:, None] * D + d[None, :]
    a = tl.load(X + off, active[:, None], 0).to(tl.float32)
    b = tl.load(X + off + D // 2, active[:, None], 0).to(tl.float32)
    rs = tl.rsqrt(tl.sum(a * a + b * b, 1) / D + 1e-5)
    tl.store(RSTD + row, rs, active)
    if KIND != "per_head":
        rs *= tl.exp(tl.load(LOG + h, h < H, 0))
    a *= rs[:, None]
    b *= rs[:, None]
    if KIND == "per_head":
        ptr = TAB + row[:, None] * (2 * D) + d[None, :]
        p = tl.load(ptr, active[:, None], 0)
        q = tl.load(ptr + D // 2, active[:, None], 0)
        u = tl.load(ptr + D, active[:, None], 0)
        v = tl.load(ptr + 3 * (D // 2), active[:, None], 0)
        left = a * p - b * q
        right = a * u + b * v
    else:
        pos = t0 + tl.arange(0, BT)
        if KIND == "shared":
            ptr = TAB + pos[:, None] * (2 * D) + d[None, :]
            p = tl.load(ptr, (pos < T)[:, None], 0)
            q = tl.load(ptr + D // 2, (pos < T)[:, None], 0)
            u = tl.load(ptr + D, (pos < T)[:, None], 0)
            v = tl.load(ptr + 3 * (D // 2), (pos < T)[:, None], 0)
        else:
            ptr = pos[:, None] * (D // 2) + d[None, :]
            s = tl.load(S + ptr, (pos < T)[:, None], 0)
            c = tl.load(C + ptr, (pos < T)[:, None], 0)
            w0 = tl.load(W + d)
            w1 = tl.load(W + d + D // 2)
            if KIND == "fold":
                p, q, u, v = c * w0, s * w1, s * w0, c * w1
            else:
                a *= w0[None, :]
                b *= w1[None, :]
                p, q, u, v = c, s, s, c
        a = tl.reshape(a, (BT, BH, D // 2))
        b = tl.reshape(b, (BT, BH, D // 2))
        left = tl.reshape(a * p[:, None, :] - b * q[:, None, :], (BT * BH, D // 2))
        right = tl.reshape(a * u[:, None, :] + b * v[:, None, :], (BT * BH, D // 2))
    if MX:
        blocks: tl.constexpr = max(1, D // 64)
        width: tl.constexpr = min(32, D // 2)
        l = tl.reshape(left, (BT * BH, blocks, width))
        rgt = tl.reshape(right, (BT * BH, blocks, width))
        al, ar = _amax_bits(l), _amax_bits(rgt)
        sp = SF + row[:, None] * (D // 32) + tl.arange(0, blocks)[None, :]
        if D == 32:
            il, sl = _mxfp8_scale(tl.maximum(al, ar))
            ir = il
        else:
            il, sl = _mxfp8_scale(al)
            ir, sr = _mxfp8_scale(ar)
            tl.store(sp + blocks, sr, active[:, None])
        tl.store(sp, sl, active[:, None])
        left = tl.reshape(l * il[:, :, None], (BT * BH, D // 2))
        right = tl.reshape(rgt * ir[:, :, None], (BT * BH, D // 2))
    tl.store(Y + off, left, active[:, None])
    tl.store(Y + off + D // 2, right, active[:, None])


def graph_of(launch, repetitions):
    launch()  # includes the first JIT invocation outside capture
    graph = torch.cuda.CUDAGraph()
    graph.capture_begin(capture_error_mode="thread_local")
    for _ in range(repetitions):
        launch()
    graph.capture_end()
    return graph


def sample(graphs, repetitions, rounds, rng):
    times = {key: [] for key in graphs}
    for _ in range(rounds):
        keys = list(graphs)
        rng.shuffle(keys)
        for key in keys:
            graph = graphs[key]
            graph.replay()
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            graph.replay()
            stop.record()
            stop.synchronize()
            times[key].append(1000 * start.elapsed_time(stop) / repetitions)
    return times


def tiles(heads):
    # Offer head sharing up to the whole head group and multi-token CTAs
    # for both small-head problems and throughput at long sequence lengths.
    token_warps = [(1, 1), (1, 4), (2, 4), (4, 4), (8, 4), (4, 8)]
    if heads <= 8:
        token_warps.extend([(8, 1), (16, 2), (16, 4), (32, 4), (64, 4), (64, 8)])
    return sorted({(tokens, heads_in_tile, warps)
                   for heads_in_tile in (1, 4, 8, 16, 32, 64) if heads_in_tile <= heads
                   for tokens, warps in token_warps
                   if 4 <= tokens * heads_in_tile <= 128} | {(1, 1, 1)})


@torch.no_grad()
def measure(t, h, d, mx, seed):
    seed += t + 173 * h + 11 * d + int(mx)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    dev = "cuda"
    x = torch.randn(t, h, d, device=dev, dtype=torch.bfloat16)
    weight = 0.65 + 0.7 * torch.rand(d, device=dev)
    log_gain = 0.35 * torch.randn(h, device=dev)
    affine = torch.empty((h, d), device=dev)
    angles = torch.randn(t, d // 2, device=dev)
    sin, cos = angles.sin(), angles.cos()
    y = torch.empty_like(x, dtype=torch.float8_e4m3fn if mx else x.dtype)
    scale = torch.empty((t, h, d // 32), dtype=torch.uint8, device=dev)
    rstd = torch.empty((t, h), device=dev)
    tables = {k: torch.empty((t, n, 2*d), device=dev) for k, n in (("shared", 1), ("per_head", h))}
    ids = torch.linspace(0, t-1, min(t, 19), device=dev).long()
    xv = x[ids].float()
    rs = (xv.square().mean(-1) + 1e-5).rsqrt()
    a, b = (xv * rs[..., None] * weight).chunk(2, -1)
    s, c = sin[ids, None], cos[ids, None]
    expected = torch.cat((a*c-b*s, a*s+b*c), -1) * log_gain.exp()[None, :, None]
    def check():
        actual = y.view(torch.uint8)[ids].view(y.dtype).float() if mx else y[ids].float()
        if mx:
            blocks = expected.unflatten(-1, (-1, 32))
            amax = blocks.abs().amax(-1)
            codes = scale[ids].int()
            ideal = (amax.double() / 448).log2().ceil().clamp(-126, 127).int() + 127
            boundary = torch.ldexp(torch.full_like(amax, 448.), torch.minimum(codes, ideal) - 127)
            assert bool(((codes == ideal) | (((codes-ideal).abs() == 1) &
                         torch.isclose(amax, boundary, rtol=4e-6, atol=0))).all())
            actual = (actual.unflatten(-1, (-1, 32)) * scale[ids].view(torch.float8_e8m0fnu).float()[...,None]).flatten(-2)
        rel = ((actual-expected).norm() / expected.norm()).item()
        assert rel < (0.033 if mx else 0.003), rel
        torch.testing.assert_close(rstd[ids], rs, rtol=2e-5, atol=2e-6)
        return rel

    # Use the same number of invocations for all arms in a shape. Keep
    # very large per-head table builds bounded and launch overhead amortized.
    repetitions = 20 if t*h*d <= 1_048_576 else 6 if t*h*d <= 16_777_216 else 2
    kinds = ("baseline", "direct", "fold", "shared", "per_head")
    prep_cfg = {}
    def prep(kind, cfg):
        rows, warps = cfg
        n = h if kind == "per_head" else 1
        _prepare_table[(triton.cdiv(t*n, rows),)](weight, log_gain if kind == "per_head" else None,
                        sin, cos, tables[kind], t, n, d, rows, num_warps=warps, enable_fp_fusion=False)
    for kind in tables:
        options = [(4, 1), (8, 2), (16, 4), (32, 4), (64, 8)]
        g = {cfg: graph_of(lambda cfg=cfg: prep(kind, cfg), repetitions) for cfg in options}
        times = sample(g, repetitions, 3, rng)
        prep_cfg[kind] = min(times, key=lambda cfg: statistics.median(times[cfg]))
        del g
    def launch(kind, cfg, prepared=False):
        if kind == "baseline":
            rows, warps = cfg
            _prepare_affine[(h,)](weight, log_gain, affine, d, num_warps=1)
            _forward[(triton.cdiv(t*h, rows),)](x, affine, sin, cos, y, scale, rstd, t, 1e-5,
                    *x.stride(), *affine.stride(), *sin.stride(), *cos.stride(), h, d, rows, mx,
                    num_warps=warps, enable_fp_fusion=False)
        else:
            bt, bh, warps = cfg
            if kind in tables and not prepared:
                prep(kind, prep_cfg[kind])
            _apply[(triton.cdiv(t, bt)*triton.cdiv(h, bh),)](x, weight, log_gain, sin, cos,
                   tables.get(kind), y, scale, rstd, t, h, d, bt, bh, mx, kind,
                   num_warps=warps, enable_fp_fusion=False)
    result = {}
    finalists = {}
    for kind in kinds:
        configs = ([(4,1),(4,2),(8,2),(8,4),(16,4),(16,8),(32,4),(32,8),(64,4),(64,8)]
                   if kind == "baseline" else tiles(h))
        g = {}
        max_error = 0
        for cfg in configs:
            run = lambda cfg=cfg, kind=kind: launch(kind, cfg)
            g[cfg] = graph_of(run, repetitions)
            max_error = max(max_error, check())
        screening = sample(g, repetitions, 3, rng)
        ranked = sorted(configs, key=lambda cfg: statistics.median(screening[cfg]))
        for cfg in ranked[:2]:
            finalists[kind, cfg] = g[cfg]
        result[kind] = {"screened": len(configs), "max_relative_l2": max_error}
        del g
    rerank = sample(finalists, repetitions, 3, rng)
    selected = {k: min((cfg for kind,cfg in finalists if kind == k),
                       key=lambda cfg: statistics.median(rerank[k,cfg])) for k in kinds}
    chosen = {k: finalists[k, cfg] for k,cfg in selected.items()}
    for k in tables:
        chosen[k+"_cached"] = graph_of(lambda k=k: launch(k, selected[k], True), repetitions)
        result[k+"_cached"] = {}
    final = sample(chosen, repetitions, 9, rng)
    for k, vals in final.items():
        result[k].update(median_us=statistics.median(vals), samples_us=vals)
        plain = k.removesuffix("_cached")
        result[k]["config"] = selected[plain]
        if plain in tables:
            result[k]["build_config"] = prep_cfg[plain]
    return {"tokens": t, "heads": h, "width": d, "output": "mxfp8" if mx else "bf16",
            "repetitions": repetitions, "arms": result}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tokens", nargs="+", type=int, default=[512,4096,8192,32768])
    parser.add_argument("--heads", nargs="+", type=int, default=[1,4,16,32,64])
    parser.add_argument("--widths", nargs="+", type=int, default=[32,64,128])
    parser.add_argument("--seed", type=int, default=4291)
    args = parser.parse_args()
    done = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            record = json.loads(line)
            done.add(tuple(record[k] for k in ("tokens","heads","width","output")))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), args.out.open("a", buffering=1) as out:
        for t in args.tokens:
            for h in args.heads:
                for d in args.widths:
                    for mx in (False,True):
                        if (t,h,d,"mxfp8" if mx else "bf16") in done:
                            continue
                        start = time.monotonic()
                        record = measure(t,h,d,mx,args.seed)
                        record.update(torch=torch.__version__, triton=triton.__version__, gpu=torch.cuda.get_device_name())
                        out.write(json.dumps(record)+"\n")
                        print(t,h,d,record["output"],round(time.monotonic()-start,1),flush=True)


if __name__ == "__main__":
    main()
