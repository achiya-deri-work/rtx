"""Profile packed transformer training. Run each case in a fresh process.

Use --trace under nsys with --capture-range=cudaProfilerApi and --cuda-graph-trace=node.
Use --counters for an isolated ungraphed iteration under ncu --profile-from-start off.
"""
import argparse
from collections import Counter
from dataclasses import replace
from itertools import accumulate
import json
import os
from pathlib import Path
import statistics
import time

import torch
from torch import nn
import rtx
from rtx._qk_mxfp8_schedule import PANELS, PLANS
from rtx.self_attention import _run

PLAN_IDS = {plan.name: i for i, plan in enumerate(PLANS)
            if plan.name in ("default", "combined_qkv") or plan.local_dkv or plan.restore_o}

OUTPUT_MODES = {"output": "mxfp8_residual", "native": "mxfp8"}

PACKS = {
    "small": [256] * 16,
    "images": [256, 576, 1024, 1600, 2304, 400, 784, 1248] * 2,
    "flat": [1024] * 16,
    "mid": [2048] * 8,
    "long": [4096] * 4,
    "outlier": [8192] * 2,
    "text": [512, 1024, 1536, 2048, 3072, 4096, 2816, 1280],
}


class _FixedAttention(rtx.MXFP8SelfAttention):
    """Apply an explicit plan for reproducible comparisons without first-hit search."""
    def forward(self, x, *, sin, cos, cu_seqlens, max_seqlen, checkpoint_norm=None, residual=None):
        args = self._arguments(x, sin, cos, cu_seqlens, max_seqlen)
        return _run(*args, PANELS, self.plan, checkpoint_norm=checkpoint_norm, residual=residual)


class Stack(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.checkpoint_projection = args.checkpoint_projection
        self.fuse_residual = args.fuse_residual
        width = args.d * 8
        backend = "prequant" if args.prequant else "onchip"
        cfg = rtx.MXFP8MLPConfig(backward_overlap=not args.serial, saved_reblock=args.reblock,
                                 gate_backend=backend,
                                 down_backend=backend, recompute_backend=backend)
        if args.mlp_config:
            cfg = rtx.MXFP8MLPConfig.from_dict(json.loads(Path(args.mlp_config).read_text()))
            if args.reblock:
                if cfg.saved_reblock:
                    raise ValueError("use a config with separate decode for the baseline")
                cfg = replace(cfg, saved_reblock=True)
        self.layers = nn.ModuleList()

        def norm():
            return nn.LayerNorm(width, device="cuda", dtype=torch.bfloat16)

        for _ in range(args.depth):
            if args.attention_plan not in ("default", "combined_qkv"):
                attn = _FixedAttention(width, num_kv_heads=args.kv, causal=args.causal, device="cuda")
                attn.plan = PLAN_IDS[args.attention_plan]
            else:
                layout = "combined" if args.attention_plan == "combined_qkv" else "separate"
                attn = rtx.MXFP8Attention(width, num_kv_heads=args.kv, causal=args.causal, device="cuda",
                                              config=rtx.MXFP8AttentionConfig(qkv_projection=layout))
            attn.config = replace(attn.config, output_storage=args.output_storage,
                                  output_backward=getattr(args, "output_backward", "bf16"))
            mlp = rtx.MXFP8MLP(width, width * 3 // 2, config=cfg, device="cuda",
                               backward_state=args.save)
            self.layers.append(nn.ModuleList([norm(), attn, norm(), mlp]))

    def forward(self, x, sin, cos, offsets, bound):
        for norm1, attn, norm2, mlp in self.layers:
            y = attn(x if self.checkpoint_projection else norm1(x), sin=sin, cos=cos,
                     cu_seqlens=offsets, max_seqlen=bound, residual=x if self.fuse_residual else None,
                     checkpoint_norm=norm1 if self.checkpoint_projection else None)
            x = y if self.fuse_residual else x + y
            x = x + mlp(norm2(x))
        return x


@torch.no_grad()
def error(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-12))


def passes_screen(errors):
    return all(0 <= x < .1 for x in errors) and errors[0] <= .01


def check(candidate, reference):
    errors = [error(a, b) for a, b in zip(candidate, reference, strict=True)]
    if not passes_screen(errors):
        raise ValueError(f"unexpected replay relative L2 {errors}")
    return errors


def audit(model, inputs, params, dy):
    # Count each underlying storage once. Exclude inputs, parameters and tables.
    seen = {t.untyped_storage().data_ptr() for t in (*inputs[:-1], *params)}
    held = Counter()
    outputs = []

    def save(t):
        storage = t.untyped_storage()
        if storage.data_ptr() not in seen:
            seen.add(storage.data_ptr())
            held[f"{t.dtype} {tuple(t.shape)}"] += storage.nbytes()
            if t.dtype == torch.bfloat16 and t.shape == (dy.size(0), 8, dy.size(1)//8):
                outputs.append(t.detach().flatten(1))
        return t

    upstream = []
    def record(module, args, y):
        y.register_hook(lambda grad: upstream.append(grad.detach()))
    hooks = [layer[1].register_forward_hook(record) for layer in model.layers]
    with torch.autograd.graph.saved_tensors_hooks(save, lambda x: x):
        y = model(*inputs)
    for hook in hooks:
        hook.remove()
    torch.autograd.grad(y, params, dy)
    rows = []
    with torch.no_grad():
        for o, grad, layer in zip(outputs, reversed(upstream), model.layers, strict=True):
            w = layer[1].out_proj.weight
            # Simulate one rounding at the saved O boundary. Keep the same
            # upstream gradients and BF16 GEMMs to isolate that perturbation.
            blocks = o.float().view(-1, 32)
            scale = (blocks.abs().amax(1, keepdim=True) / 448).log2().ceil().clamp_min(-126).exp2()
            packed = ((blocks / scale).to(torch.float8_e4m3fn).float() * scale).view_as(o)
            from rtx.kernels.qk_mxfp8_projection import packed_output_projection_dgrad_delta

            def delta(t):
                d = w.size(1) // 8
                return packed_output_projection_dgrad_delta(
                    grad.contiguous(), w, t.view(-1, 8, d), d, inputs[-2], inputs[-1], True)[2]

            ref_delta = delta(o)

            def probe(value):
                value = value.bfloat16()
                return dict(o=error(value, o), projection=error(value @ w.T, o @ w.T),
                            dw=error(grad.T @ value, grad.T @ o), delta=error(delta(value), ref_delta))
            residual = (blocks - packed.view_as(blocks)) / scale
            # One signed nibble per value, scale derived from the E4M3 binade.
            spacing = (packed.view_as(blocks).abs()/scale).log2().floor().clamp_min(-6).exp2()/8
            corrected = packed + ((residual * 16 / spacing).round().clamp(-8, 7)
                                  * spacing * scale / 16).view_as(o)
            rows.append(dict(mx=probe(packed), residual=probe(corrected)))
    return dict(eager_unique_bytes=held, o_rounding=rows)


def sample(fn, repeats=24):
    result = []
    for _ in range(4):
        fn()
    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for _ in range(repeats):
        a.record()
        fn()
        b.record()
        b.synchronize()
        result.append(a.elapsed_time(b))
    return result


def paired(a, b, metadata, *, prepare=None):
    # Same order and estimator as the external paired_bench runner used for
    # the study. Keep reproduction independent of local developer tools.
    from .bench_saved_activations import ORDERS
    arms = {"A": a, "B": b}
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def run(arm):
        if prepare is not None:
            prepare(arm)
        start.record()
        arms[arm]()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    for arm in "AB" * 5:
        run(arm)
    groups = []
    for index, order in enumerate(ORDERS):
        if index:
            time.sleep(4)
        group = dict(order=order, A=[], B=[])
        for arm in order:
            group[arm].append(run(arm))
        groups.append(group)
    ratios = [statistics.median(g["B"]) / statistics.median(g["A"]) for g in groups]
    return dict(metadata=metadata, groups=groups, gap_s=4, clock="cuda", warmup=5, repeats=1,
                summary=dict(group_b_over_a=ratios, speedup_a_over_b=1/statistics.median(ratios),
                             median_ms={k: statistics.median(v for g in groups for v in g[k]) for k in arms}))


def replay_variation(a, b):
    def snapshot(pair):
        graph, tensors = pair
        graph.replay()
        return tuple(t.detach().clone() for t in tensors)

    def compare(x, y):
        return [error(i, j) for i, j in zip(x, y, strict=True)]

    aa, bb = snapshot(a), snapshot(b)
    rows = []
    for _ in range(12):
        x, y = snapshot(a), snapshot(b)
        rows.append(dict(repeat_a=compare(x, aa), repeat_b=compare(y, bb), between=compare(x, y)))
        aa, bb = x, y
    return rows


def positions(lengths, d):
    offsets = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32, device="cuda")
    pos = torch.cat([torch.arange(n, device="cuda") for n in lengths])
    angle = pos[:, None] * 10000.**(-torch.arange(d//2, device="cuda") * 2 / d)
    return angle.sin(), angle.cos(), offsets, max(lengths)


def projection_error(layer, x, inputs):
    """Hold the incoming Q, K and V gradients fixed and isolate dX rounding."""
    from rtx._qk_mxfp8_projected import _projected_qkv

    weights = [proj.weight.detach() for proj in (layer.q_proj, layer.k_proj, layer.v_proj)]
    qkv = [nn.functional.linear(x, w).view(len(x), -1, layer.head_dim) for w in weights]
    y = _projected_qkv(*qkv, layer.out_proj.weight, layer.qk_weight, layer.log_gain, *inputs,
                       eps=layer.eps, state="output", tuning_policy=False, causal=layer.causal, schedule=PANELS)
    gen = torch.Generator(device=x.device).manual_seed(7319)
    dy = torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    dx, *grads = torch.autograd.grad(y, (x, *qkv), dy)
    gradient = torch.cat([g.flatten(1) for g in grads], dim=1)
    weight = torch.cat(weights)
    reference = gradient.float() @ weight.float()
    return dict(separate=error(dx, reference), combined=error(gradient @ weight, reference))


def attention_only(args):
    """Use the tuner's entire sublayer, including dX and all parameter gradients."""
    from rtx.autotune.attention_plans import _capture, _errors
    from rtx.autotune.self_attention import _example

    torch.manual_seed(513)
    lengths = PACKS[args.pack]
    x = torch.randn(sum(lengths), 8 * args.d, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    layer = rtx.MXFP8SelfAttention(8 * args.d, num_kv_heads=args.kv, causal=args.causal, device="cuda",
                                    config=rtx.MXFP8AttentionConfig(output_storage=args.output_storage))
    tables = positions(lengths, args.d)
    inputs = layer._arguments(x, *tables)
    run = _example(inputs, tuple(t is not None and t.requires_grad for t in inputs[0]), None)
    a, ref = _capture(run, PLAN_IDS[args.attention_plan], 3)
    for _ in range(24):
        a.replay()
    torch.cuda.current_stream().synchronize()
    # The captured graph holds raw pointers. Both closures must keep their
    # input tensors, including the separately allocated dY, alive to the end.
    candidate_run = run
    candidate = args.candidate_plan
    if args.compare in OUTPUT_MODES:
        layer.config = replace(layer.config, output_storage=OUTPUT_MODES[args.compare])
        inputs = layer._arguments(x, *tables)
        candidate_run = _example(inputs, tuple(t is not None and t.requires_grad for t in inputs[0]), None)
        candidate = args.candidate_plan or args.attention_plan
    b, actual = _capture(candidate_run, PLAN_IDS[candidate], 3)
    # Native MX changes both operands. Report the cross-precision distance
    # separately from the same-precision tuning gate.
    errors = _errors(ref, actual, float("inf") if args.compare == "native" else .005)
    if errors is None:
        raise ValueError("attention output or gradient failed the tuner comparison")
    data = paired(a.replay, b.replay, dict(pack=args.pack, d=args.d, hk=args.kv, causal=args.causal,
                                         baseline=args.attention_plan, candidate=candidate,
                                         candidate_storage=layer.config.output_storage))
    record = dict(data=data, errors=errors, lengths=lengths, seed=513, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), cuda=torch.version.cuda)
    if args.compare == "native":
        record["within_tuning_tolerance"] = max(errors) <= .005
    if args.candidate_plan == "combined_qkv":
        record["dx_vs_fp32"] = projection_error(layer, x, tables)
    Path(args.output).write_text(json.dumps(record, allow_nan=False, indent=2))
    print(args.output, data["summary"])


def main(args):
    torch.manual_seed(913)
    lengths = PACKS[args.pack]
    model = Stack(args)
    x = torch.randn(sum(lengths), args.d*8, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    dy = torch.randn_like(x)
    inputs = x, *positions(lengths, args.d)
    params = (x, *model.parameters())
    record = dict(case=vars(args), lengths=lengths, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                  ordinal=os.environ.get("CUDA_VISIBLE_DEVICES"), seed=913)
    def calibrate(stack, options):
        import tempfile
        with tempfile.TemporaryDirectory() as cache:
            norm, first = stack.layers[0][:2]
            config = replace(first.config, qkv_projection="auto",
                             max_extra_scratch_bytes=2*x.numel())
            layer = rtx.MXFP8Attention(x.size(1), num_kv_heads=args.kv, causal=args.causal,
                                       config=config, autotune="balanced", device="cuda",
                                       autotune_cache_dir=cache,
                                       tuning_policy=rtx.AutotunePolicy.preset("quick", max_seconds=90,
                                                                                calls_per_sample=2))
            layer.load_state_dict(first.state_dict())
            layer.autotune_(x if args.checkpoint_projection else norm(x), sin=inputs[1], cos=inputs[2],
                            cu_seqlens=inputs[3], max_seqlen=inputs[4],
                            checkpoint_norm=norm if args.checkpoint_projection else None,
                            residual=x if args.fuse_residual else None)
            winner = next(iter(layer._plans.values()))
            for block in stack.layers:
                fixed = _FixedAttention(x.size(1), num_kv_heads=args.kv, causal=args.causal, config=config,
                                        device="cuda")
                fixed.load_state_dict(block[1].state_dict())
                fixed.plan = winner
                block[1] = fixed
            return dict(plan=PLANS[winner].name, output_backward=options.output_backward,
                        trials=[json.loads(f.read_text()) for f in Path(cache).rglob("*.json")])

    if args.calibrate:
        record["calibration"] = calibrate(model, args)
        params = (x, *model.parameters())
    if args.audit:
        Path(args.output).write_text(json.dumps(audit(model, inputs, params, dy), allow_nan=False, indent=2))
        return
    compiled = torch.compile(model, fullgraph=True, dynamic=False)

    def step():
        out = compiled(*inputs)
        return out, *torch.autograd.grad(out, params, dy)

    for _ in range(4):
        step()
    torch.cuda.synchronize()
    if args.counters:
        torch.cuda.cudart().cudaProfilerStart()
        step()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    y = compiled(*inputs)
    record.update(live=torch.cuda.memory_allocated()-base, fwd_peak=torch.cuda.max_memory_allocated()-base)
    grads = torch.autograd.grad(y, params, dy)
    torch.cuda.synchronize()
    record.update(peak=torch.cuda.max_memory_allocated()-base, base=base)
    del grads, y
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        captured = step()
    for _ in range(4):
        graph.replay()
    torch.cuda.synchronize()
    record["capture_live"] = torch.cuda.memory_allocated()-base
    record["replay_errors"] = check(captured, step())
    with torch.no_grad():
        x.neg_()
    graph.replay()
    record["changed_errors"] = check(captured, step())
    with torch.no_grad():
        x.neg_()
    if args.trace:
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for label, fn in (("compiled", step), ("graph", graph.replay)):
            with torch.cuda.nvtx.range(label):
                fn()
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return
    if args.paired:
        record["pair"] = paired(step, graph.replay, metadata=dict(pack=args.pack, depth=args.depth))
    if args.compare:
        other = argparse.Namespace(**vars(args))
        if args.compare == "mx-backward":
            other.output_backward = "mxfp8"
        elif args.compare == "attention":
            other.attention_plan = args.candidate_plan
        elif args.compare in OUTPUT_MODES:
            other.output_storage = OUTPUT_MODES[args.compare]
            if args.candidate_plan:
                other.attention_plan = args.candidate_plan
        elif args.compare == "checkpoint":
            other.checkpoint_projection = True
            if args.candidate_plan:
                other.attention_plan = args.candidate_plan
        elif args.compare == "reblock":
            other.reblock = True
        elif args.compare == "prequant":
            if args.prequant:
                raise ValueError("use the on-chip baseline with --compare prequant")
            other.prequant = True
        else:
            if args.save != "mxfp8":
                raise ValueError("use the saved MXFP8 baseline with --compare recompute")
            other.save = "recompute"
            other.reblock = False
        if args.candidate_config:
            other.mlp_config = args.candidate_config
        alt = Stack(other)
        alt.load_state_dict(model.state_dict())
        if args.calibrate:
            record["candidate_calibration"] = calibrate(alt, other)
        candidate = torch.compile(alt, fullgraph=True, dynamic=False)
        def other_step():
            y = candidate(*inputs)
            return y, *torch.autograd.grad(y, (x, *alt.parameters()), dy)
        for _ in range(4):
            other_step()
        if args.compare in OUTPUT_MODES or args.compare == "mx-backward":
            torch.cuda.synchronize()
            other_base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            value = candidate(*inputs)
            record["candidate_live"] = torch.cuda.memory_allocated() - other_base
            result = torch.autograd.grad(value, (x, *alt.parameters()), dy)
            torch.cuda.synchronize()
            record["candidate_peak"] = torch.cuda.max_memory_allocated() - other_base
            del value, result
        other_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(other_graph, stream=torch.cuda.current_stream()):
            other_result = other_step()
        graph.replay()
        other_graph.replay()
        # Preserve timing and repeat controls even for a failed candidate.
        record["candidate_errors"] = [error(a, b) for a, b in zip(other_result, captured, strict=True)]
        record["gradient_names"] = ["x", *dict(alt.named_parameters())]
        record["variation"] = replay_variation((graph, captured), (other_graph, other_result))
        # Retain the entire control distribution on a failed replay screen.
        # A single outlier should not hide the other arm or the failing index.
        record["variation_failures"] = [
            [index, name, errors.index(max(errors)), max(errors)]
            for index, row in enumerate(record["variation"])
            for name, errors in row.items() if not passes_screen(errors)]
        if not passes_screen(record["candidate_errors"]):
            errors = record["candidate_errors"]
            record["variation_failures"].append([-1, "candidate", errors.index(max(errors)), max(errors)])
        record["pair"] = paired(graph.replay, other_graph.replay,
                                metadata=dict(baseline=vars(args), candidate=vars(other)))
    record["compiled_ms"] = sample(step)
    record["graph_ms"] = sample(graph.replay)
    # Split timing at the natural autograd boundary on the compiled path.
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    splits = []
    for _ in range(26):
        events[0].record()
        out = compiled(*inputs)
        events[1].record()
        torch.autograd.grad(out, params, dy)
        events[2].record()
        events[2].synchronize()
        del out
        splits.append([a.elapsed_time(b) for a, b in zip(events, events[1:])])
    record["compiled_split_ms"] = splits[2:]
    if args.kernel_profile:
        # Profile separately from event timing. Sum of kernel durations
        # includes concurrent work on the MLP backward streams.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as profile:
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
        durations, counts = Counter(), Counter()
        for event in profile.events():
            if event.device_type == torch.autograd.DeviceType.CUDA:
                durations[event.name] += event.time_range.elapsed_us() / 3
                counts[event.name] += 1
        if not counts:
            raise RuntimeError("no CUDA events recorded")
        record["kernels"] = [dict(name=name, us=us, calls=counts[name]/3)
                             for name, us in durations.most_common()]
    if args.output_storage == "bf16":
        record.update(audit(model, inputs, params, dy))
    Path(args.output).write_text(json.dumps(record, allow_nan=False, indent=2))
    if record.get("variation_failures"):
        raise ValueError(f"replay variation screen failed, diagnostic only: {args.output}")
    print(args.output, [statistics.median(record[k]) for k in ("compiled_ms", "graph_ms")])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", choices=PACKS, default="images")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--kv", type=int, choices=(8, 2), default=8)
    parser.add_argument("--d", type=int, choices=(64, 128), default=64)
    parser.add_argument("--causal", action="store_true")
    parser.add_argument("--serial", action="store_true")
    parser.add_argument("--reblock", action="store_true")
    parser.add_argument("--mlp-config", help="Use a complete exported MXFP8MLPConfig JSON schedule")
    parser.add_argument("--candidate-config", help="Second exported schedule for --compare recompute")
    parser.add_argument("--attention-plan", choices=PLAN_IDS, default="default")
    parser.add_argument("--kernel-profile", action="store_true")
    parser.add_argument("--calibrate", action="store_true", help="Tune each arm on block one before compilation")
    parser.add_argument("--output-backward", choices=("bf16", "mxfp8"), default="bf16")
    parser.add_argument("--output-storage", choices=("bf16", "mxfp8", "mxfp8_square", "mxfp8_residual"), default="bf16")
    parser.add_argument("--attention-only", action="store_true", help="Compare eager attention graphs without the stack")
    parser.add_argument("--candidate-plan", choices=PLAN_IDS)
    parser.add_argument("--checkpoint-projection", action="store_true")
    parser.add_argument("--full-bf16-reduction", action="store_true",
                        help="Disable reduced precision BF16 GEMM reductions in both arms of this process")
    parser.add_argument("--fuse-residual", action="store_true", help="Add the skip inside both output projections")
    parser.add_argument("--prequant", action="store_true")
    parser.add_argument("--save", choices=("mxfp8", "bf16", "recompute"), default="mxfp8")
    parser.add_argument("--output", default="transformer.json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--audit", action="store_true")
    mode.add_argument("--trace", action="store_true")
    mode.add_argument("--paired", action="store_true", help="Compare compiled calls with manual graph replay")
    mode.add_argument("--compare", choices=("prequant", "recompute", "reblock", "attention", "checkpoint", "mx-backward", *OUTPUT_MODES))
    mode.add_argument("--counters", action="store_true")
    with torch.cuda.stream(torch.cuda.Stream()):
        args = parser.parse_args()
        if args.full_bf16_reduction:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        if args.calibrate and (args.attention_only or args.compare not in (None, "mx-backward")):
            parser.error("--calibrate requires a stack or --compare mx-backward")
        if args.compare == "mx-backward" and (args.output_storage not in ("mxfp8", "mxfp8_square")
                                              or args.output_backward != "bf16"):
            parser.error("--compare mx-backward requires MXFP8 output and BF16 output backward")
        if args.output_storage != "bf16" and (args.compare not in (None, "mx-backward", "attention") or args.audit):
            parser.error("explicit output storage requires standalone profiling or a matched attention comparison")
        if args.fuse_residual and args.attention_only:
            parser.error("--fuse-residual requires the transformer stack")
        if args.attention_only and args.compare not in ("attention", *OUTPUT_MODES):
            parser.error("--attention-only requires --compare attention, output or native")
        if args.checkpoint_projection or args.compare == "checkpoint":
            if args.checkpoint_projection and args.compare == "checkpoint":
                parser.error("--compare checkpoint starts without projection checkpointing")
        if args.compare == "attention" and not args.candidate_plan:
            parser.error("--compare attention requires --candidate-plan")
        for name, storage in ((args.attention_plan, args.output_storage),
                              (args.candidate_plan, OUTPUT_MODES.get(args.compare, args.output_storage))):
            if name and PLANS[PLAN_IDS[name]].restore_o and (
                    storage not in ("mxfp8", "mxfp8_square") or args.output_backward != "bf16"):
                parser.error("restore plans require native MXFP8 O and BF16 projection gradients")
        if args.candidate_plan and args.compare not in ("attention", "checkpoint", "native"):
            parser.error("--candidate-plan requires --compare attention, checkpoint or native")
        if args.mlp_config and (args.compare == "prequant" or args.prequant or args.reblock or args.serial):
            parser.error("a complete MLP config replaces individual schedule switches")
        if args.mlp_config and args.compare == "recompute" and not args.candidate_config:
            parser.error("supply the matching recomputation schedule in --candidate-config")
        if args.candidate_config and args.compare != "recompute":
            parser.error("--candidate-config requires --compare recompute")
        if args.compare == "reblock" and args.reblock:
            parser.error("--compare reblock starts with the separate decoder")
        if (args.reblock or args.compare == "reblock") and args.save != "mxfp8":
            parser.error("reblocking requires --save mxfp8")
        if args.attention_only:
            attention_only(args)
        else:
            main(args)
