"""Profile complete CUDA-graph training updates on the RTX five-model panel."""

import argparse
import itertools
import json
import os
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

import rtx

from .model_autotune import MODELS, Block, Transformer, counts, effort, inputs


@dataclass(frozen=True)
class SparsePlan:
    """Use public NVFP4 experts directly. Block tuning assumes MXFP8 experts."""

    attention: object
    recipe: str = "nvfp4"

    def __call__(self, x, attention, ffn, pre, mid, **tables):
        residual = x + attention(
            pre(x.float()).bfloat16(), plan=self.attention, **tables
        )
        return residual + ffn(mid(residual.float()).bfloat16())


class RecordedRouter(torch.nn.Module):
    """Counter capture only. Preserve the route-weight derivative as an explicit output."""

    def __init__(self, path, router):
        super().__init__()
        ids, weights, inverse = torch.load(path, weights_only=True, map_location="cuda")
        self.register_buffer("projection_weight", router.projection_weight.detach())
        self.register_buffer("ids", ids)
        self.register_buffer("inverse", inverse)
        self.weights = torch.nn.Parameter(weights)

    def forward(self, x, *, cu_seqlens=None):
        from rtx.routing import BalancedRouting

        return BalancedRouting(self.ids, self.weights, self.inverse)


def configure(spec, root, for_counters):
    torch.manual_seed(810)
    policy = replace(
        effort("balanced"),
        allow_saved_mxfp8=True,
        max_extra_saved_bytes=128 << 20,
        allow_residual_fusion=True,
    )
    opts = {
        "mode": "balanced",
        "cache": root / ("nvfp4_winners" if spec.experts else "winners"),
        "policy": policy,
        "backend": "nvfp4" if spec.experts else "mxfp8",
        "device": "cuda",
    }
    block = Block(spec, **opts)
    x = torch.randn(
        spec.tokens, spec.width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    tables = inputs(spec, "cuda")
    start = time.monotonic()
    if spec.experts:
        block.warm(x, tables)
        plan = SparsePlan(block.attn.plan_for(x, **tables))
        if for_counters:
            block.ffn.router = RecordedRouter(root / "routes.pt", block.ffn.router)
        else:
            with torch.enable_grad():
                h = x + block.attn(
                    block.pre(x.float()).bfloat16(), plan=plan.attention, **tables
                )
                route = block.ffn.router(block.mid(h.float()).bfloat16())
            counts_per_token = torch.bincount(
                route.expert_ids.flatten().long(), minlength=spec.tokens
            )
            assert (
                counts_per_token.shape == (spec.tokens,)
                and (counts_per_token == spec.top_k).all()
            )
            assert route.expert_ids.shape == (spec.experts, spec.capacity)
            torch.save(tuple(t.detach().cpu() for t in route), root / "routes.pt")
            del h, route
    else:
        plan = rtx.tune_transformer_block(
            x,
            block.attn,
            block.ffn,
            block.pre,
            block.mid,
            **tables,
            depth=spec.depth,
            tuning_policy=policy,
            autotune_cache_dir=opts["cache"],
            refinement="selective",
        )
    out = plan(x, block.attn, block.ffn, block.pre, block.mid, **tables)
    grads = torch.autograd.grad(out, (x, *block.parameters()), torch.randn_like(out))
    if not torch.stack([t.isfinite().all() for t in (out, *grads)]).all():
        raise FloatingPointError("Nonfinite block")
    print("preflight", plan.recipe, plan.attention.name, time.monotonic() - start)
    return plan, tables, opts


def sample_gradients(model):
    # Norms cover every element. A deterministic slice checks direction too.
    parts = []
    for p in model.parameters():
        if p.grad is None:
            raise RuntimeError("Missing parameter gradient")
        flat = p.grad.detach().reshape(-1)
        parts.append(
            torch.cat(
                (flat.norm().view(1), flat[:: max(1, flat.numel() // 128)][:128])
            ).float()
        )
    result = torch.cat(parts)
    if not result.isfinite().all():
        raise FloatingPointError("Invalid gradients")
    return result


def kernels(graph, path):
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as trace

    torch.cuda.synchronize()
    with trace(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        graph.replay()
        torch.cuda.synchronize()
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text())["traceEvents"]
    return [
        [k["name"], k["dur"], k.get("args", {}).get("registers per thread")]
        for k in sorted(events, key=lambda e: e.get("ts", 0))
        if k.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
    ]


def profile(spec, root, plan, tables, opts):
    import gc

    from .refine_transformer_block import Bound

    start = time.monotonic()
    torch.manual_seed(811)
    # Router replay binds each layer by identity. Keep the bound blocks compiled.
    if spec.experts:
        torch._dynamo.config.recompile_limit = max(
            torch._dynamo.config.recompile_limit, spec.depth
        )
    model = Transformer(spec, **opts)
    info = counts(model, spec)
    print(info)

    def compile_one(f):
        return torch.compile(
            f,
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False, "emulate_precision_casts": True},
        )

    for i, layer in enumerate(model.layers):
        model.layers[i] = compile_one(Bound(layer, plan))

    def head(x, targets):
        x = model.norm(x.float()).bfloat16()
        logits = torch.nn.functional.linear(x, model.embedding.weight[:257].bfloat16())
        return torch.nn.functional.cross_entropy(logits.float(), targets)

    head_fn = compile_one(head)
    data = torch.randint(0, 257, (48, 2, spec.tokens), device="cuda")
    ids, targets = data[0].clone().unbind(0)

    def fwd():
        x = model.embedding(ids).bfloat16()
        for layer in model.layers:
            x = layer(x, tables)
        return head_fn(x, targets)

    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True, capturable=True)
    gc.collect()
    torch.cuda.empty_cache()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for j in range(3):
            opt.zero_grad(set_to_none=True)
            loss = fwd()
            loss.backward()
            print("warm", j, loss.item(), torch.cuda.max_memory_allocated() / 2**30)
            if j < 2:
                opt.step()
        ref = sample_gradients(model)
        expected = loss.item()
        opt.zero_grad(set_to_none=True)
        del loss
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        gs = [torch.cuda.CUDAGraph() for _ in range(3)]
        pool = torch.cuda.graph_pool_handle()
        with torch.cuda.graph(gs[0], pool=pool, stream=stream):
            loss = fwd()
        with torch.cuda.graph(gs[1], pool=pool, stream=stream):
            loss.backward()
        with torch.cuda.graph(gs[2], pool=pool, stream=stream):
            opt.step()
        gs[0].replay()
        gs[1].replay()
        grad = sample_gradients(model)
        err = ((ref - grad).norm() / ref.norm()).item()
        loss_error = abs(loss.item() - expected)
        print("replay", loss.item(), err, loss_error)
        if not (err < 0.01 and loss_error < 0.001):
            raise FloatingPointError("Replay mismatch")
        gs[2].replay()
        for _ in range(5):
            for g in gs:
                g.replay()
        torch.cuda.synchronize()
        # Count transient buffers during capture. Replay reuses the pool silently.
        capture_peak = torch.cuda.max_memory_allocated()
        losses = torch.empty(40, device="cuda")
        torch.cuda.reset_peak_memory_stats()
        live = torch.cuda.memory_allocated()
        phases = ["forward", "backward", "adamw"]
        samples = []
        events = [
            [torch.cuda.Event(enable_timing=True) for _ in range(4)] for _ in range(40)
        ]

        for i, row in enumerate(events):
            ids.copy_(data[i + 1, 0])
            targets.copy_(data[i + 1, 1])
            row[0].record()
            for k, graph in enumerate(gs):
                graph.replay()
                row[k + 1].record()
            losses[i].copy_(loss.detach())
        torch.cuda.synchronize()
        for row in events:
            samples.append([a.elapsed_time(b) for a, b in itertools.pairwise(row)])
        growth = torch.cuda.memory_allocated() - live
        peak = torch.cuda.max_memory_allocated()
        if not losses.isfinite().all():
            raise FloatingPointError("Nonfinite step")
        sample_gradients(model)
        # Synchronize only around this full train-loop window.
        wall = time.perf_counter()
        for i in range(16):
            ids.copy_(data[i + 1, 0])
            targets.copy_(data[i + 1, 1])
            for graph in gs:
                graph.replay()
        torch.cuda.synchronize()
        wall_ms = (time.perf_counter() - wall) * 1000 / 16
        steps = {int(opt.state[p]["step"].item()) for p in model.parameters()}
        assert steps == {64}, steps
        sample_gradients(model)
        print("complete", wall_ms, capture_peak / 2**30)
        summary = {
            "params": info,
            "spec": asdict(spec),
            "gpu": os.environ.get(
                "CUDA_VISIBLE_DEVICES", str(torch.cuda.current_device())
            ),
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "recipe": plan.recipe,
            "attention": plan.attention.name,
            "replay_allocated": peak,
            "growth": growth,
            "capture_peak": capture_peak,
            "replay_reserved": torch.cuda.max_memory_reserved(),
            "loss_error": loss_error,
            "grad_error": err,
            "losses": losses.tolist(),
            "phases": phases,
            "ms": samples,
            "wall_ms": wall_ms,
        }
        (root / "step.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        traces = {}
        for phase, graph in zip(phases, gs):
            traces[phase] = kernels(graph, root / (phase + ".trace.json"))
            print(phase, len(traces[phase]), sum(k[1] for k in traces[phase]) / 1e3)
        (root / "kernels.json").write_text(json.dumps(traces, allow_nan=False))
    print("finished", time.monotonic() - start)


def counters(spec, plan, tables, opts, root):
    from .model_autotune import capture
    from .refine_transformer_block import Bound

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        torch.manual_seed(810)
        block = Bound(Block(spec, **opts), plan)
        if spec.experts:
            block.block.ffn.router = RecordedRouter(
                root / "routes.pt", block.block.ffn.router
            )
        x = torch.randn(
            spec.tokens,
            spec.width,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        graph, values, _ = capture(
            block, x, tables, torch.randn_like(x), True, round_residual=True
        )
        if not torch.stack([v.isfinite().all() for v in values]).all():
            raise FloatingPointError("Nonfinite block replay")
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        graph.replay()
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        if not torch.stack([v.isfinite().all() for v in values]).all():
            raise FloatingPointError("Nonfinite profiled replay")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=MODELS)
    parser.add_argument("root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepare", action="store_true", help="Tune and check one representative block"
    )
    mode.add_argument(
        "--repeat",
        action="store_true",
        help="Verify the prior plan and write a second profile",
    )
    mode.add_argument(
        "--counters",
        action="store_true",
        help="Profile one block under Nsight Compute using previously saved routes",
    )

    args = parser.parse_args()
    root = args.root / args.case
    root.mkdir(exist_ok=True, parents=True)
    if (args.repeat or args.counters) and not (root / "plan.txt").exists():
        parser.error("Run the full profile first with the same model and root")
    spec = replace(MODELS[args.case], recipe="projected")
    print(args.case, spec, torch.__version__, torch.cuda.get_device_name())
    plan, tables, opts = configure(spec, root, args.counters)
    if args.counters:
        if (root / "plan.txt").read_text() != repr(plan):
            raise RuntimeError("Profile plan changed")
        return counters(spec, plan, tables, opts, root)
    if args.repeat and (root / "plan.txt").read_text() != repr(plan):
        raise RuntimeError("Plan changed on repeat")
    (root / ("preflight.txt" if args.prepare else "plan.txt")).write_text(repr(plan))
    if args.repeat:
        root = root / "repeat"
        root.mkdir(exist_ok=True)
    if not args.prepare:
        profile(spec, root, plan, tables, opts)


if __name__ == "__main__":
    main()
