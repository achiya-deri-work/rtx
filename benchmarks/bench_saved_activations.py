"""Compare live activation memory and warmed forward + backward graph replay.

Run as a module. Optional --reference-root points to another RTX source tree.
Both workers stay warm. Each sample replays a fixed graph without optimizer
updates. Use "attention" for compiled projected attention and "packed"
for compiled transformer blocks with the same projections. Both use
--pack images, text or long and a fixed 16,384 tokens.
No profiling hooks are installed during memory or timing measurements.
"""
import argparse
import gc
import json
import multiprocessing as mp
from pathlib import Path
import statistics
import sys
import time
import traceback

ORDERS = ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")


def workload(kind, state, tokens, overlap):
    import torch
    import rtx
    from torch.nn.functional import linear

    torch.manual_seed(913)

    def leaf(*shape):
        return (torch.randn(*shape, device="cuda", dtype=torch.bfloat16) * .05).requires_grad_()

    x = leaf(tokens, 512)
    if kind == "glu":
        module = rtx.MXFP8GLU(512, 768, device="cuda", backward_state=state)
        return lambda: module(x), (x, *module.parameters()), torch.randn_like(leaf(tokens, 768).detach())
    if kind == "mlp":
        cfg = rtx.MXFP8MLPConfig(backward_overlap=overlap)
        module = rtx.MXFP8MLP(512, 768, config=cfg, device="cuda", backward_state=state)
        return lambda: module(x), (x, *module.parameters()), torch.randn_like(x)

    # Keep the projections inside the region so the temporary V can die.
    if tokens % 64:
        raise ValueError("Use a multiple of 64 tokens")
    h = 2 if kind == "gqa" else 8
    lengths = [tokens//32, tokens//16, 3*tokens//32, tokens//16] * 4
    cu = torch.tensor([0, *lengths], device="cuda", dtype=torch.int32).cumsum(0, dtype=torch.int32)
    blocks = []
    params = [x]
    stack = kind == "stack"
    for _ in range(4 if stack else 1):
        weights = [leaf(n, 512) for n in (512, 64*h, 64*h, 512)]
        layer = rtx.RMSNormRoPEScale(8, 64, initial_scale=1., output_format="mxfp8",
                                     backward_state="output" if stack else state,
                                     tuning_policy=False, device="cuda")
        params.extend((*weights, *layer.parameters()))
        mlp = None
        if stack:
            cfg = rtx.MXFP8MLPConfig(backward_overlap=overlap)
            mlp = rtx.MXFP8MLP(512, 768, config=cfg, device="cuda", backward_state=state)
            params.extend(mlp.parameters())
        blocks.append((weights, layer, mlp))
    angle = torch.randn(tokens, 32, device="cuda")
    sin, cos = angle.sin(), angle.cos()
    if hasattr(rtx, "mxfp8_self_attention"):
        def attend(x, weights, layer):
            return rtx.mxfp8_self_attention(
                x, *weights, head_dim=64, qk_weight=layer.rmsnorm_weight,
                log_gain=layer.scales, sin=sin, cos=cos, cu_seqlens=cu,
                max_seqlen=max(lengths), causal=h == 2,
                config=rtx.MXFP8AttentionConfig(backward_state=layer.backward_state),
            )
    else:
        # Archived baseline predates the sublayer API.
        from rtx._qk_mxfp8_projected import packed_projected_attention

        def attend(x, weights, layer):
            q, k, v = [linear(x, w).view(tokens, -1, 64) for w in weights[:3]]
            return packed_projected_attention(layer, q, k, v, weights[3], sin, cos, cu,
                                              max(lengths), causal=h == 2)

    def forward():
        hidden = x
        for weights, layer, mlp in blocks:
            norm = torch.nn.functional.layer_norm(hidden, (512,)) if stack else hidden
            y = attend(norm, weights, layer)
            del norm
            if mlp is None:
                return y
            hidden = hidden + y
            hidden = hidden + mlp(torch.nn.functional.layer_norm(hidden, (512,)))
        return hidden

    return forward, tuple(params), torch.randn_like(x)


def packed_workload(pack, depth, attention_only):
    """Profile the same compiled training stack in two checkouts."""
    import torch
    from benchmarks.profile_transformer_stack import PACKS, Stack, positions

    torch.manual_seed(913)
    text = pack == "text"
    d = 128 if text else 64
    options = argparse.Namespace(
        depth=depth, d=d, causal=text, kv=2 if text else 8,
        checkpoint_projection=True, fuse_residual=True, prequant=True,
        save="mxfp8", mlp_config=None, serial=False, reblock=False,
        attention_plan="combined_restore_o", output_storage="mxfp8")
    if attention_only:
        from benchmarks.profile_transformer_stack import _FixedAttention, PLAN_IDS

        class AttentionStack(torch.nn.ModuleList):
            def forward(self, x, sin, cos, offsets, bound):
                for layer in self:
                    x = layer(x, sin=sin, cos=cos, cu_seqlens=offsets, max_seqlen=bound, residual=x)
                return x

        import rtx
        config = rtx.MXFP8AttentionConfig(output_storage="mxfp8")
        model = AttentionStack()
        for _ in range(depth):
            layer = _FixedAttention(8*d, num_kv_heads=options.kv, causal=text, config=config, device="cuda")
            layer.plan = PLAN_IDS[options.attention_plan]
            model.append(layer)
    else:
        model = Stack(options)
    lengths = PACKS[pack]
    x = torch.randn(sum(lengths), d * 8, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    inputs = x, *positions(lengths, d)
    compiled = torch.compile(model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    return lambda: compiled(*inputs), (x, *model.parameters()), dy


def prepare(kind, state, tokens, overlap, depth=1):
    import torch
    if kind in ("packed", "attention"):
        forward, params, dy = packed_workload(state, depth, kind == "attention")
    else:
        forward, params, dy = workload(kind, state, tokens, overlap)

    def step():
        out = forward()
        return (out, *torch.autograd.grad(out, params, dy))

    for _ in range(4):
        step()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = torch.cuda.memory_allocated()
    y = forward()
    torch.cuda.synchronize()
    live = torch.cuda.memory_allocated() - start
    fwd_peak = torch.cuda.max_memory_allocated() - start
    grads = torch.autograd.grad(y, params, dy)
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() - start
    del grads, y
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        outputs = step()
    graph_bytes = torch.cuda.memory_allocated() - start
    for _ in range(5):
        graph.replay()
    torch.cuda.synchronize()
    # CUDA graphs store addresses. Keep parameters, inputs, tables, offsets
    # and the upstream gradient alive even when a second graph is prepared.
    stats = dict(live_bytes=live, forward_peak_bytes=fwd_peak, peak_bytes=peak,
                 graph_live_bytes=graph_bytes,
                 replay_growth_bytes=torch.cuda.memory_allocated() - start - graph_bytes)
    return graph, outputs, step, stats


def worker(pipe, root, args, arm):
    try:
        sys.path.insert(0, str(root))
        import torch
        import rtx
        if Path(rtx.__file__).resolve().parent != root / "rtx":
            raise RuntimeError("wrong RTX checkout")
        with torch.cuda.stream(torch.cuda.Stream()):
            state = args.reference_state if arm == "A" else args.state
            graph, outputs, keepalive, stats = prepare(args.kind, state, args.tokens, arm == "B" and args.overlap, args.depth)
            stats.update(state=state, torch=str(torch.__version__), gpu=torch.cuda.get_device_name())
            reference = [t.detach().float().cpu().numpy() for t in outputs]
            pipe.send((stats, reference))
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            start.record()
            end.record()
            end.synchronize()
            while (request := pipe.recv()):
                if request == "check":
                    if not torch.equal(outputs[0].detach().float().cpu(), torch.from_numpy(reference[0])):
                        raise RuntimeError("Forward changed across fixed-input replays")
                    if not all(t.isfinite().all() for t in outputs):
                        raise RuntimeError("Nonfinite gradients after replay")
                    pipe.send(True)
                    continue
                start.record()
                for _ in range(args.repeats):
                    graph.replay()
                end.record()
                end.synchronize()
                pipe.send(start.elapsed_time(end) / args.repeats)
    except Exception:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def receive(pipe):
    value = pipe.recv()
    if isinstance(value, str):
        raise RuntimeError(value)
    return value


def compare(args):
    import numpy as np
    ctx = mp.get_context("spawn")
    workers, pipes, reports, tensors = {}, {}, {}, {}
    root = Path(__file__).resolve().parents[1]
    groups = []
    try:
        for arm, tree in (("A", args.reference_root or root), ("B", root)):
            pipes[arm], child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, tree.resolve(), args, arm))
            process.start()
            child.close()
            workers[arm] = process
            reports[arm], tensors[arm] = receive(pipes[arm])
        errors = []
        for a, b in zip(tensors["A"], tensors["B"], strict=True):
            if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError("mismatched or nonfinite outputs")
            errors.append(float(np.linalg.norm(a-b) / max(float(np.linalg.norm(a)), 1e-12)))
        if args.kind in ("packed", "attention"):
            # Same full-stack screen as profile_transformer_stack.
            if args.kind == "attention" and args.depth == 1 and max(errors) > .005:
                raise ValueError(f"attention gradient regression {errors}")
            if errors[0] > .01 or not all(0 <= e < .1 for e in errors):
                raise ValueError(f"packed stack gradient regression {errors}")
        elif args.reference_state == args.state and max(errors) > .001:
            raise ValueError(f"same-policy gradient regression {errors}")
        for i, order in enumerate(ORDERS):
            if i:
                time.sleep(args.gap)
            samples = dict(order=order, A=[], B=[])
            for arm in order:
                pipes[arm].send(True)
                samples[arm].append(receive(pipes[arm]))
            groups.append(samples)
        for pipe in pipes.values():
            pipe.send("check")
            receive(pipe)
    finally:
        for arm, proc in workers.items():
            if proc.is_alive():
                try:
                    pipes[arm].send(False)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            proc.join()
            pipes[arm].close()
    median = statistics.median
    ratios = [median(g["A"]) / median(g["B"]) for g in groups]
    return dict(kind=args.kind, tokens=args.tokens, depth=4 if args.kind == "stack" else args.depth,
                overlap=args.overlap, gap_s=args.gap,
                repeats=args.repeats, arms=reports, relative_l2=errors, groups=groups,
                median_ms={k: median(v for g in groups for v in g[k]) for k in "AB"},
                speedups=ratios, speedup=median(ratios))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("glu", "mlp", "encoder", "gqa", "stack", "packed", "attention"))
    parser.add_argument("--depth", type=int, default=1, help="Depth of packed or attention stacks")
    parser.add_argument("--pack", choices=("images", "text", "long"))
    parser.add_argument("--reference-root", type=Path)
    parser.add_argument("--reference-state")
    parser.add_argument("--state")
    parser.add_argument("--overlap", action="store_true", help="Enable candidate MLP backward overlap")
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--gap", type=float, default=4.)
    args = parser.parse_args()
    if (args.repeats < 1 or (args.tokens is not None and args.tokens < 1) or args.gap < 0
            or (args.overlap and args.kind not in ("mlp", "stack"))):
        parser.error("Check tokens, repeats, gap and MLP overlap")
    if args.kind in ("packed", "attention"):
        if args.depth < 1 or args.state or args.reference_state or args.tokens is not None:
            parser.error("packed and attention use --pack and a positive --depth with fixed token count and precision")
        args.tokens = 16384
        args.state = args.reference_state = args.pack or "images"
    elif args.depth != 1 or args.pack:
        parser.error("--depth and --pack require packed or attention")
    else:
        args.tokens = 8192 if args.tokens is None else args.tokens
    attention = args.kind in ("encoder", "gqa")
    args.state = args.state or ("output" if attention else "mxfp8")
    if (attention or args.kind == "stack") and 3*args.tokens//32 > 8192:
        parser.error("The largest packed length exceeds 8192")
    if not args.reference_state:
        args.reference_state = args.state if args.reference_root or args.overlap else (
            "input" if attention else "recompute" if args.kind in ("mlp", "stack") else "bf16")
    print(json.dumps(compare(args), indent=2, allow_nan=False))
