"""Compare output projection backward recipes on packed MXFP8 attention.

Experiment only. The linear runners are private to one benchmark process and
one CUDA stream. No serving, tuning cache or model defaults are changed.
"""
import argparse
from functools import lru_cache
import json
import math
from pathlib import Path

import torch
from torch import Tensor
import torch.nn.functional as F
import triton
import triton.language as tl

import rtx
from benchmarks._fused_output_backward import FUSED_TILES, fused_projection, scale_tile, store_transpose
from rtx import fp8_bwd as linear
from rtx._qk_mxfp8_attention import _launch_packed_backward
from rtx._qk_mxfp8_encoder import _Combined, _launch
from rtx._qk_mxfp8_schedule import PANELS, PLANS, candidates
from rtx.bwd_autotune import bwd_config_from_dict, bwd_config_to_dict, tune_mxfp8_backward
from rtx.kernels.qk_mxfp8_output_backward import _rows
from rtx.kernels.qk_mxfp8_ds import _square_mx, _square_row_scales, _token_mx
from rtx.kernels.qk_mxfp8_output import load_output, restore_output
from benchmarks.profile_transformer_stack import PACKS, PLAN_IDS, positions, paired, error


@triton.jit
def _transpose(X, XS, ROW, Y, YS, P: tl.constexpr, W: tl.constexpr, TILE: tl.constexpr,
               SQUARE: tl.constexpr, M: tl.constexpr, N: tl.constexpr):
    i = tl.program_id(0) * M + tl.arange(0, M)
    j = tl.program_id(1) * N + tl.arange(0, N)
    g = tl.program_id(0) * (M // 32) + tl.arange(0, M // 32)
    r = tl.load(ROW + i)
    x = tl.load(X + r[:, None] * W + j[None, :], r[:, None] >= 0, 0.)
    if XS is None:
        data, codes = _token_mx(x, M, N)
    elif SQUARE:
        # Reuse the exact E4M3 bytes and E8M0 codes written by attention.
        first = tl.load(ROW + 32 * g)
        codes = tl.load(XS + first[None, :] * (W // 32) + j[:, None] // 32,
                        first[None, :] >= 0, 127)
        data = x
    else:
        s = tl.load(XS + r[:, None] * (W // 32) + tl.program_id(1) * (N // 32)
                    + tl.arange(0, N // 32)[None, :], r[:, None] >= 0, 127)
        scale = (s.to(tl.int32) << 23).to(tl.float32, bitcast=True)
        decoded = (x.to(tl.float32).reshape(M, N // 32, 32) * scale[:, :, None]).reshape(M, N)
        data, codes = _token_mx(decoded, M, N)
    store_transpose(data, codes, Y, YS, i, j, g, P, TILE)


@triton.jit
def _prepare(DO, O, OS, CU, P, S, DELTA, ZERO, T, D: tl.constexpr, H: tl.constexpr, M: tl.constexpr):
    b, head = tl.program_id(2), tl.program_id(1)
    first = tl.load(CU + b) + tl.program_id(0) * M
    end = tl.load(CU + b + 1)
    if first >= end:
        return
    r = first + tl.arange(0, M)
    row = r * H + head
    idx = row[:, None] * D + tl.arange(0, D)[None, :]
    valid = r < end
    do = tl.load(DO + idx, valid[:, None], 0.).to(tl.float32)
    o = load_output(O, OS, None, row, 0, valid, D, M, D).to(tl.float32)
    data, code = _square_mx(do, M, D)
    scale = (code.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    wide = (data.to(tl.float32).reshape(M//32, 32, D//32, 32) * scale[:, None, :, None]).reshape(M, D)
    tl.store(P + idx, data, valid[:, None])
    tl.store(S + row[:, None] * (D // 32) + tl.arange(0, D // 32)[None, :],
             _square_row_scales(code, M, D), valid[:, None])
    tl.store(DELTA + head * T + r, tl.sum(o * wide, 1), valid)
    tl.store(ZERO + idx, 0., valid[:, None])


# Matched budgets. Each candidate keeps the numerical rule of its seed.
# dO prep rows and warps, then transpose tile rows, columns and warps.
MX_TILES = ((32,2,64,64,4), (32,4,64,64,4), (64,4,64,64,4), (64,8,64,64,4),
            (32,4,128,64,4), (64,4,128,64,4), (32,4,64,128,4),
            (64,4,64,128,8), (32,2,32,128,4), (32,4,32,128,4), (64,4,64,128,4))
# Fused BF16 dO GEMM M, N, K, warps and stages.
BF_TILES = ((64,128,32,4,3), (64,128,32,4,4), (64,128,64,4,2), (64,128,64,4,3),
            (128,128,32,4,3), (128,128,32,8,3), (32,128,64,2,2),
            (32,128,32,2,3), (64,128,32,2,3), (32,128,64,4,3), (128,128,32,4,2))


def prepare(do, o, os, cu, bound, variant=0):
    m, warps = MX_TILES[variant][:2]
    t, h, d = o.shape
    state = (torch.empty_like(o, dtype=torch.float8_e4m3fn), torch.empty_like(os),
             o.new_empty((h, t), dtype=torch.float32), torch.empty_like(o, dtype=torch.float32))
    _prepare[(triton.cdiv(bound, m), h, cu.numel() - 1)](
        do, o, os, cu, *state, t, d, h, m, num_warps=warps)
    return state


def pack(x, xs, rows, data, scales, layout, square, variant=0):
    m, n, warps = MX_TILES[variant][2:]
    w, p = data.shape
    tile = scale_tile(layout)
    _transpose[(p // m, w // n)](x, xs, rows, data, scales.view(torch.uint8),
                                   p, w, tile, square, m, n, num_warps=warps)


def tune(folder, t, w, e):
    path = folder / f"tune{w}_{e}.json"
    if not path.exists():
        def source(rows, width):
            return torch.randn(rows, width, device="cuda", dtype=torch.bfloat16)
        result = tune_mxfp8_backward(source(t, e), source(t, w), source(e, w),
                                    policy=rtx.AutotunePolicy.preset("balanced", allow_bf16_dw=False),
                                    cache_dir=folder / "cache")
        path.write_text(json.dumps(bwd_config_to_dict(result.config), indent=2))
    return str(path)


@lru_cache(None)
def runners(path, t, w, e, batch, device, stream, fused=False):
    config = bwd_config_from_dict(json.loads(Path(path).read_text()))
    if config.dw.backend != "decomposed" or (not fused and config.dx.backend != "decomposed"):
        raise ValueError("study requires decomposed MXFP8 winners")
    # Only reuse the GEMM and split reduction from the dW winner. O already
    # exists in E4M3, and the contraction must respect sequence boundaries.
    p = triton.cdiv(t + 32 * batch, 128) * 128
    dx = None
    if not fused:
        dx = linear._build_matmul_runner(problem=linear.MXFP8Problem(t, w, e),
                                          config=config.dx, device=device)
    problem = linear.MXFP8Problem(e, w, p)
    if reason := config.dw.implementation_rejection(problem):
        raise ValueError(reason)
    dw = linear._build_matmul_runner(problem=problem, config=config.dw, device=device, compile_quantizer=False)
    return dx, dw, config.dw


def products(dy, weight, o, os, cu, mode, path, variant=0):
    t, e = dy.shape
    w = weight.size(1)
    if mode == "linear":
        cfg = configuration(path)
        return linear.mxfp8_linear_backward(dy, restore_output(o, os).flatten(1), weight, config=cfg)
    b = cu.numel() - 1
    dx, dw, cfg = runners(path, t, w, e, b, dy.device, torch.cuda.current_stream().cuda_stream, mode == "fused")
    rows = cu.new_empty(dw.quantized_b.shape[1])
    _rows[(rows.numel() // 32,)](cu, rows, t, b, max(2, triton.next_power_of_2(b)))
    if mode == "fused":
        return fused_projection(dy, weight, o, os, rows, dw, cfg, variant, pack)
    do = dy.new_empty((t, w))
    grad = torch.empty_like(weight)
    dx(dy, weight, do)
    pack(dy, None, rows, dw.quantized_a, dw.scales_a, cfg.quant_a.scale_layout, False, variant)
    pack(o.view(torch.float8_e4m3fn), os, rows, dw.quantized_b, dw.scales_b,
         cfg.resolved_quant_b().scale_layout, mode == "square", variant)
    dw.matmul(grad)
    return do, grad


@lru_cache(None)
def configuration(path):
    return bwd_config_from_dict(json.loads(Path(path).read_text()))


@torch.library.custom_op("rtx_study::projection_backward", mutates_args=(), device_types="cuda")
def _backward(dy: Tensor, saved: list[Tensor], bound: int, causal: bool, plan: int,
              mode: str, path: str, variant: int) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    weight, o, maximum, inv, cu, v, vs, w, gain, sin, cos, q, qs, qr, k, ks, kr, os = saved
    if mode == "restore":
        from rtx.kernels.qk_mxfp8_projection import _launch_projection_dgrad
        restored = restore_output(o, os)
        dw = dy.T @ restored.flatten(1)
        state = (torch.empty_like(o, dtype=torch.float8_e4m3fn), torch.empty_like(os),
                 torch.empty_like(maximum), torch.empty_like(o, dtype=torch.float32))
        _launch_projection_dgrad(dy, weight, None, state[0], state[1], cu, bound, out=restored,
                                 delta=state[2], head_dim=o.size(-1), decoded=True, scratch=state[3],
                                 head_major=True, tile=BF_TILES[variant])
        del restored
    elif mode == "fused":
        state, dw = products(dy, weight, o, os, cu, mode, path, variant)
    else:
        do, dw = products(dy, weight, o, os, cu, mode, path, variant)
        state = prepare(do, o, os, cu, bound, variant)
        del do
    dq, dk, dqkv = _launch_packed_backward(
        q, qs, k, ks, None, None, o, maximum, inv, cu, cu, bound, 1 / math.sqrt(q.size(-1)), bound,
        mx_dp=True, do_square=True, v_payload=v.view(torch.float8_e4m3fn), v_scales=vs,
        mx_ds=True, mx_dv=True, qk_square=True, schedule=PANELS, causal=causal,
        plan=plan, direct_dv=True, out_scales=os, projection_state=state)
    _, _, da, dg = _launch(dq, dk, w, gain, sin, cos, q, qs, qr, k, ks, kr, dqkv)
    return dqkv, dw, da, dg


@_backward.register_fake
def _fake(dy, saved, bound, causal, plan, mode, path, variant):
    weight, o, _, _, _, v, _, w, gain = saved[:9]
    return (dy.new_empty((len(o), 8 + 2 * v.size(1), o.size(2))), torch.empty_like(weight),
            torch.empty_like(w), torch.empty_like(gain))


class _Study(torch.autograd.Function):
    @staticmethod
    def forward(ctx, qkv, weight, w, gain, sin, cos, eps, cu, bound, causal, residual, mode, path, plan, variant):
        ctx.mode, ctx.path, ctx.variant = mode, path, variant
        store = "square" if mode == "square" else "mxfp8"
        return _Combined.forward(ctx, qkv, weight, w, gain, sin, cos, eps, cu, bound, causal,
                                 plan, store, residual)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        grads = _backward(dy.contiguous(), list(ctx.saved_tensors), *ctx.options, ctx.mode, ctx.path, ctx.variant)
        return (*grads, None, None, None, None, None, None, dy if ctx.needs_input_grad[10] else None, None, None, None, None)


@torch.compiler.allow_in_graph
def study(*args):
    return _Study.apply(*args)


def attention(x, layer, sin, cos, cu, bound, mode, path, norm=None, residual=None, schedule=None):
    from rtx._qk_mxfp8_encoder import combined_attention

    def project(value):
        if norm is not None:
            value = norm(value).bfloat16()
        weights = [p.weight.bfloat16() for p in (layer.q_proj, layer.k_proj, layer.v_proj)]
        return F.linear(value, torch.cat(weights))

    if norm is not None and torch.is_grad_enabled():
        projected = torch.utils.checkpoint.checkpoint(project, x, use_reentrant=False, preserve_rng_state=False)
    else:
        projected = project(x)
    args = (projected.view(len(x), -1, layer.head_dim), layer.out_proj.weight.bfloat16(),
            layer.qk_weight, layer.log_gain, sin, cos, layer.eps, cu, bound, layer.causal)
    if schedule is None and mode in ("restore", "square_restore"):
        storage = "square" if mode == "square_restore" else "mxfp8"
        return combined_attention(*args, PLAN_IDS["combined_restore_o"], storage, residual)
    return study(*args, residual, mode, path, *(schedule or (0, 0)))


class Workload(torch.nn.Module):
    def __init__(self, d, hk, causal, mlp):
        super().__init__()
        self.layers = torch.nn.ModuleList()
        for _ in range(4 if mlp else 1):
            w = 8 * d
            block = [rtx.MXFP8SelfAttention(w, num_kv_heads=hk, causal=causal, device="cuda")]
            if mlp:
                def norm():
                    return torch.nn.LayerNorm(w, device="cuda", dtype=torch.bfloat16)
                block += [norm(), norm(), rtx.MXFP8MLP(w, 3*w//2, config=mlp, device="cuda",
                                                     backward_state="recompute")]
            self.layers.append(torch.nn.ModuleList(block))

    def forward(self, x, sin, cos, cu, bound, mode, path, schedule):
        for block in self.layers:
            if len(block) == 1:
                x = attention(x, block[0], sin, cos, cu, bound, mode, path, schedule=schedule)
            else:
                x = attention(x, block[0], sin, cos, cu, bound, mode, path, block[1], x, schedule)
                x = x + block[3](block[2](x))
        return x


def select(model, inputs, dy, path, mode, args):
    from rtx.autotune import attention_plans
    x, sin, cos, cu, bound = inputs
    block = model.layers[0]
    params = (x, *block[0].parameters())
    if args.mlp:
        params += tuple(block[1].parameters())
    plans = candidates(len(x), len(cu)-1, bound, args.d, args.kv, args.causal, True)
    policy = rtx.AutotunePolicy.preset("balanced", calls_per_sample=3, max_seconds=180)
    policy = attention_plans.effort(policy, True)
    seen = set()
    def run(plan, variant):
        if (plan, variant) not in seen:
            print("trial", mode, plan, variant, flush=True)
            seen.add((plan, variant))
        y = attention(x, block[0], sin, cos, cu, bound, mode, path,
                      block[1] if args.mlp else None, x if args.mlp else None, (plan, variant))
        return (y.detach(), *torch.autograd.grad(y, params, dy))
    # Two coordinates. Use the same full attention training boundary for
    # both searches, including the exact checkpoint/residual policy.
    def search(fn, choices):
        # Keep both graph executables and all outputs live until the last
        # comparison with this seed has completed.
        live = [attention_plans._capture(fn, 0, policy.warmup)]
        seed, ref = live[0]
        scores = [(1., 0)]
        results = {}
        for index in choices[1:]:
            graph, actual = attention_plans._capture(fn, index, policy.warmup)
            live.append((graph, actual))
            errors = attention_plans._errors(ref, actual, .005)
            if errors is None:
                results[index] = None
                continue
            timing = attention_plans.compare(seed, graph, repeats=policy.calls_per_sample, gap=0.)
            rows = [dict(weight=1, timing=timing, errors=errors)]
            results[index] = rows
            score = attention_plans._score(rows, policy.finalist_margin)
            if score is not None:
                scores.append((score, index))
        torch.cuda.current_stream().synchronize()
        return max(scores)[1], results

    plan, panels = search(lambda p: run(p, 0), plans)
    variants = tuple(range(1 + 16 - len(plans)))
    if len(variants) > min(len(MX_TILES), len(BF_TILES), len(FUSED_TILES)):
        raise ValueError("too few legal tiles to match the 16-trial study budget")
    variant, projection = search(lambda v: run(plan, v), variants)
    schedule = plan, variant
    info = dict(plans=[PLANS[p].name for p in plans], variants=variants,
                trials=len(plans)+len(variants)-1, plan_results=panels,
                projection_results=projection, chosen=schedule, winner=PLANS[plan].name,
                tile={"restore": BF_TILES, "fused": FUSED_TILES}.get(mode, MX_TILES)[variant])
    print("selected", mode, info["winner"], variant, len(panels), len(projection), flush=True)
    return schedule, info


def bench(args):
    from benchmarks.profile_transformer_stack import passes_screen, replay_variation
    lengths = PACKS[args.pack]
    t, w = sum(lengths), 8 * args.d
    path = tune(args.output, t, w, w)
    torch.manual_seed(913)
    mlp = rtx.MXFP8MLPConfig.from_dict(json.loads(args.mlp.read_text())) if args.mlp else None
    model = Workload(args.d, args.kv, args.causal, mlp)
    fn = torch.compile(model, fullgraph=True, dynamic=False) if mlp else model
    x = torch.randn(t, w, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    params = (x, *model.parameters())
    inputs = x, *positions(lengths, args.d)
    record = dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  args={k: str(v) for k,v in vars(args).items()}, lengths=lengths, seed=913,
                  names=["output", "x", *dict(model.named_parameters())], results={})

    selected = {}
    record["search"] = {}
    if args.selections:
        previous = json.loads(args.selections.read_text())
        if (previous["lengths"] != lengths or previous["names"] != record["names"]
                or any(previous["args"][key] != str(getattr(args, key))
                       for key in ("pack", "d", "kv", "causal", "mlp"))):
            raise ValueError("mismatched selection workload")
        record["search"] = previous["search"]
    for arm in (args.baseline, *args.modes):
        if args.selections:
            selected[arm] = tuple(record["search"][arm]["chosen"])
        elif args.shared_long_first:
            selected[arm] = next(i for i, plan in enumerate(PLANS) if plan.long_first), 0
        elif args.matched:
            selected[arm], record["search"][arm] = select(model, inputs, dy, path, arm, args)
        else:
            selected[arm] = None

    def capture(mode):
        def step():
            y = fn(*inputs, mode, path, selected[mode])
            return (y, *torch.autograd.grad(y, params, dy))
        for _ in range(4):
            step()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        y = fn(*inputs, mode, path, selected[mode])
        live = torch.cuda.memory_allocated() - base
        gradients = torch.autograd.grad(y, params, dy)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        del gradients, y
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            values = step()
        graph.replay()
        repeat = [error(a,b) for a,b in zip(values, step(), strict=True)]
        if not passes_screen(repeat):
            raise ValueError(f"graph replay error {repeat}")
        return (graph, values), dict(live=live, peak=peak, repeat=repeat)

    record["selection"] = selected
    ref, record["baseline"] = capture(args.baseline)
    captures = [ref]
    for mode in args.modes:
        alt, row = capture(mode)
        captures.append(alt)
        row["errors"] = [error(x, y) for x, y in zip(alt[1], ref[1], strict=True)]
        row["passed"] = passes_screen(row["errors"])
        row["variations"] = replay_variation(ref, alt)
        if not all(passes_screen(v[k]) and (mlp is not None or max(v[k]) <= .005)
                   for v in row["variations"] for k in ("repeat_a", "repeat_b")):
            raise ValueError(f"same-arm replay failed for {mode}")
        timing = paired(ref[0].replay, alt[0].replay, dict(baseline=args.baseline, candidate=mode))
        row["timing"] = timing
        record["results"][mode] = row
        print(args.pack, mode, timing["summary"], "max error", max(row["errors"]), flush=True)
        name = "stack" if mlp else args.pack
        (args.output / (name + ".json")).write_text(json.dumps(record, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pack", choices=("images", "text"), default="images")
    parser.add_argument("--d", type=int, choices=(64,128), default=64)
    parser.add_argument("--kv", type=int, choices=(2,8), default=8)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--mlp", type=Path)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--selections", type=Path, help="Replay recorded search winners in a fresh process")
    selector.add_argument("--shared-long-first", action="store_true", help="Force the same causal traversal across all arms")
    selector.add_argument("--matched", action="store_true", help="Match 16 full sublayer trials per arm")
    parser.add_argument("--baseline", choices=("restore", "rescale"), default="restore")
    parser.add_argument("--modes", nargs="+", choices=("rescale", "square", "linear", "fused"),
                        default=["rescale", "square"])
    args = parser.parse_args()
    if args.baseline in args.modes:
        parser.error("choose a candidate distinct from the baseline")
    if args.shared_long_first and not args.causal:
        parser.error("the long-first control is for causal packs")
    if args.matched and "linear" in args.modes:
        parser.error("linear is the standalone control without the custom transpose tiles")
    args.output.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        bench(args)
