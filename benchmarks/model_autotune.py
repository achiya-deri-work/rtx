"""Shape-sensitive training checks for the public RTX transformer modules."""

import argparse
import json
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from itertools import accumulate
from pathlib import Path
from statistics import median

import torch
from torch import nn
from torch.nn import functional as F

import rtx


@dataclass(frozen=True)
class Model:
    width: int
    depth: int
    heads: int
    kv: int
    lengths: tuple[int, ...]
    hidden: int
    experts: int = 0
    top_k: int = 0
    shared: int = 0
    causal: bool = False
    recipe: str = "ordinary"

    @property
    def tokens(self):
        return sum(self.lengths)

    @property
    def capacity(self):
        return self.tokens * self.top_k // self.experts if self.experts else None


MODELS = {
    "dense512": Model(512, 8, 8, 8, (512,) * 4, 1536),
    "dense1024": Model(1024, 12, 8, 2, (2048,) * 4, 2816, causal=True),
    "moe512": Model(512, 8, 8, 8, (256, 576, 1024, 1600, 256, 384), 128, 32, 4, 256),
    "moe768": Model(768, 8, 12, 12, (512,) * 60, 256, 60, 4),
    "moe1b": Model(1024, 12, 8, 8, (1024,) * 25, 256, 100, 4, 288),
}


def inputs(spec, device):
    offsets = torch.tensor(
        list(accumulate(spec.lengths, initial=0)), dtype=torch.int32, device=device
    )
    pos = torch.cat([torch.arange(n, device=device) for n in spec.lengths])
    d = spec.width // spec.heads
    angle = pos[:, None] * 10000.0 ** (-torch.arange(d // 2, device=device) * 2 / d)
    return {
        "sin": angle.sin(),
        "cos": angle.cos(),
        "cu_seqlens": offsets,
        "max_seqlen": max(spec.lengths),
    }


class Block(nn.Module):
    def __init__(self, spec, *, mode, cache, policy, backend, device):
        super().__init__()
        self.fused = spec.recipe == "fused"
        if spec.experts and spec.recipe in ("saved", "fused", "projected_saved"):
            raise ValueError("saved and fused exercise dense SwiGLU only")
        opts = {
            "autotune": mode,
            "tuning_policy": policy,
            "autotune_cache_dir": str(cache),
            "device": device,
        }
        config = (
            rtx.MXFP8AttentionConfig(
                projection_precision="mxfp8",
                output_storage="mxfp8",
                max_extra_scratch_bytes=32 * 1024**2 if spec.recipe == "projected_scratch" else 0,
            )
            if spec.recipe in ("projected", "projected_saved", "projected_scratch")
            else rtx.MXFP8AttentionConfig()
        )
        self.attn = rtx.MXFP8Attention(
            spec.width,
            spec.heads,
            num_kv_heads=spec.kv,
            causal=spec.causal,
            config=config,
            **opts,
        )
        self.pre = nn.RMSNorm(spec.width, eps=1e-5, device=device)
        self.mid = nn.RMSNorm(spec.width, eps=1e-5, device=device)
        if spec.experts:
            self.ffn = rtx.BalancedMoE(
                spec.width,
                spec.experts,
                spec.hidden,
                top_k=spec.top_k,
                num_shared_experts=int(bool(spec.shared)),
                shared_hidden_features=spec.shared or spec.hidden,
                # Both benchmark arms replay an outer graph, including the
                # eager capture control. Match the dense MLP timing surface.
                shared_measurement_mode="outer_capture",
                backend=backend,
                **opts,
            )
            nn.init.normal_(self.ffn.router.projection_weight, std=0.01)
        else:
            self.ffn = rtx.MXFP8MLP(
                spec.width,
                spec.hidden,
                measurement_mode="outer_capture",
                backward_state="mxfp8"
                if spec.recipe in ("saved", "projected_saved")
                else "recompute",
                **opts,
            )

    def warm(self, x, tables):
        self.attn.autotune_(x, **tables)
        if self.fused:
            self.ffn.autotune_norm_(
                x,
                norm_weight=self.mid.weight,
                norm_policy="checkpointed_fused",
                residual=x,
            )

    def forward(self, x, tables):
        branch = self.attn(self.pre(x.float()).bfloat16(), **tables)
        if self.fused:
            out, summed = self.ffn(
                branch,
                residual=x,
                norm_weight=self.mid.weight,
                norm_policy="checkpointed_fused",
            )
            return summed + out
        x = x + branch
        return x + self.ffn(self.mid(x.float()).bfloat16())


class Transformer(nn.Module):
    """The outer model owns embedding, final RMSNorm and tied classifier."""

    def __init__(self, spec, **opts):
        super().__init__()
        self.embedding = nn.Embedding(258, spec.width, device=opts["device"])
        nn.init.trunc_normal_(self.embedding.weight, std=0.02, a=-0.04, b=0.04)
        self.layers = nn.ModuleList(Block(spec, **opts) for _ in range(spec.depth))
        self.norm = nn.RMSNorm(spec.width, eps=1e-5, device=opts["device"])

    def forward(self, ids, tables):
        x = self.embedding(ids).bfloat16()
        for layer in self.layers:
            x = layer(x, tables)
        return F.linear(self.norm(x.float()).bfloat16(), self.embedding.weight[:257].bfloat16())


def prepare(spec, cache, backend, policy):
    torch.manual_seed(810)
    block = Block(
        spec,
        mode="balanced",
        cache=cache,
        backend=backend,
        policy=policy,
        device="cuda",
    )
    x = torch.randn(
        spec.tokens, spec.width, device="cuda", dtype=torch.bfloat16, requires_grad=True
    )
    tables = inputs(spec, "cuda")
    start = time.monotonic()
    block.warm(x, tables)
    plan = block.attn.plan_for(x, **tables)
    print("attention", plan.name, plan.index, time.monotonic() - start, flush=True)
    dy = torch.randn_like(x)
    y = block(x, tables)
    grads = torch.autograd.grad(y, (x, *block.parameters()), dy)
    torch.cuda.synchronize()
    if not torch.stack([torch.isfinite(t).all() for t in (y, *grads)]).all():
        raise FloatingPointError("Nonfinite block output or gradient")
    print("block ready", time.monotonic() - start, len(grads), flush=True)
    return block, x, tables, dy, plan


def counts(model, spec):
    total = sum(p.numel() for p in model.parameters())
    inactive = (spec.experts - spec.top_k) * 3 * spec.width * spec.hidden * spec.depth
    return {"total": total, "active": total - inactive}


def families(spec, backend):
    expected = {"mxfp8_self_attention"}
    if spec.experts:
        expected.update(("balanced_router_affinity", "balanced_routing"))
        if backend == "mxfp8":
            expected.add("mxfp8_balanced_experts")
    if not spec.experts or spec.shared:
        expected.add("mxfp8_norm_mlp" if spec.recipe == "fused" else "mxfp8_recompute_mlp")
    return expected


def warm(spec, cache, backend, policy):
    """Reject a fallback or a new search masquerading as fresh-process reuse."""
    from unittest.mock import patch

    from rtx.autotune import attention_plans, winners

    resolved = {}
    original = winners.load_runtime_winner

    def checked(key, *args, **kwargs):
        if Path(kwargs["root"]).resolve() != cache.resolve():
            raise RuntimeError(f"Unexpected cache root for {key.family}")
        result = original(key, *args, **kwargs)
        if result is None:
            raise RuntimeError(f"Missing or rejected warm winner {key.relative_path}")
        data = json.loads((cache / key.relative_path).read_text())
        metadata = data["metadata"]
        evidence = metadata.get("tuning_evidence", {})
        decision = evidence.get("winner_decision") or {}
        confirmation = (decision.get("confirmation") or {}).get("status")
        if confirmation == "deadline":
            print(f"{key.family}: finalist confirmation ran out of time", flush=True)
        resolved[key.family] = {
            "key": str(key.relative_path),
            "config": data["config"],
            "id": data["config_id"],
            "trials": evidence.get("attempted_trials", len(metadata.get("trials", []))),
            "decision": decision.get("reason"),
            "confirmation": confirmation,
            "median_ms": data["median_ms"],
        }
        return result

    with (
        patch.object(winners, "load_runtime_winner", checked),
        patch.object(attention_plans, "load_runtime_winner", checked),
    ):
        model = prepare(spec, cache, backend, policy)
    expected = families(spec, backend)
    if resolved.keys() != expected:
        raise RuntimeError(f"Expected {expected}, got {list(resolved)}")
    return model, resolved


def capture(block, x, tables, dy, compiled, memory=None, *, round_residual=False):
    options = {"triton.cudagraphs": False}
    if round_residual:
        # Match the CuTe packer's BF16 skip before the FP32 RMS reduction.
        # Inductor otherwise keeps x + branch in FP32 across the fused norm.
        options["emulate_precision_casts"] = True
    fn = torch.compile(block, fullgraph=True, dynamic=False, options=options) if compiled else block
    leaves = (x, *block.parameters())

    def step():
        out = fn(x, tables)
        return (out, *torch.autograd.grad(out, leaves, dy))

    for _ in range(3):
        step()
    if memory is not None:
        torch.cuda.synchronize()
        start = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        with torch.enable_grad():
            out = fn(x, tables)
            memory["live_forward_bytes"] = torch.cuda.memory_allocated() - start
            gradients = torch.autograd.grad(out, leaves, dy)
            memory["step_peak_bytes"] = torch.cuda.max_memory_allocated() - start
            del gradients, out
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        results = step()
    graph.replay()
    torch.cuda.synchronize()
    return graph, results, step


def compare(reference, actual):
    """Report relative L2 separately for the output, input adjoint and parameters."""
    stats = []
    for a, b in zip(reference, actual, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            raise ValueError("Mismatched output or gradient metadata")
        stats.append(
            torch.stack(((b.float() - a.float()).square().sum(), a.float().square().sum()))
        )
    values = torch.stack(stats).double()
    values = torch.cat((values[:2], values[2:].sum(0, keepdim=True)))
    errors = (values[:, 0] / values[:, 1].clamp_min(1e-30)).sqrt().tolist()
    if not all(0 <= v < float("inf") for v in errors):
        raise FloatingPointError(errors)
    return errors


def timings(a, b, gap, repeats):
    groups = []
    events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
    for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")):
        if i:
            time.sleep(gap)
        for _ in range(5):
            a.replay()
            b.replay()
        events[0].record()
        for j, arm in enumerate(order, 1):
            for _ in range(repeats):
                (a if arm == "A" else b).replay()
            events[j].record()
        events[-1].synchronize()
        ms = [events[j].elapsed_time(events[j + 1]) / repeats for j in range(8)]
        groups.append({"order": order, "ms": ms})
    return summarize(groups, gap, repeats)


def summarize(groups, gap, repeats):
    def middle(group, arm):
        return median(t for t, k in zip(group["ms"], group["order"]) if k == arm)

    ratios = [middle(g, "B") / middle(g, "A") for g in groups]
    return {
        "groups": groups,
        "repeats": repeats,
        "gap": gap,
        "ratios": ratios,
        "speedup": 1 / median(ratios),
        "reference_ms": median(middle(g, "A") for g in groups),
        "tuned_ms": median(middle(g, "B") for g in groups),
    }


def verify(
    spec,
    cache,
    backend,
    policy,
    compiled,
    gap,
    reference_root=None,
    control="off",
    reference_effort="quick",
):
    (block, x, tables, dy, plan), resolved = warm(spec, cache, backend, policy)
    reference = {}
    if control == "bf16":
        from .model_bf16 import BF16Block

        fixed = BF16Block(spec, block)
    elif control in ("projection_seed", "core_seed"):
        from rtx._attention_projection import CORE_STRIDE, PANEL_STRIDE

        fixed = Block(
            spec,
            mode="cache",
            cache=cache,
            policy=policy,
            backend=backend,
            device="cuda",
        )
        fixed.ffn = block.ffn
        # Pin the same traversal, output storage and combined/separate path.
        seed = (plan.index % CORE_STRIDE if control == "core_seed" else
                plan.index // CORE_STRIDE * CORE_STRIDE + plan.index % PANEL_STRIDE)
        fixed.attn._plans[plan.signature] = seed
        assert fixed.attn.plan_for(x, **tables).index == seed
    elif control == "ordinary":
        fixed = Block(
            replace(spec, recipe="ordinary"),
            mode="cache",
            cache=cache,
            policy=policy,
            backend=backend,
            device="cuda",
        )
        if spec.recipe in ("projected", "projected_scratch"):
            fixed.ffn = block.ffn
        else:
            fixed.ffn.require_cached_()
        fixed.warm(x, tables)
    elif reference_root is None:
        fixed = Block(spec, mode="off", cache=cache, policy=None, backend=backend, device="cuda")
    else:
        (fixed, *_), reference = warm(
            spec, reference_root / "cache", backend, effort(reference_effort)
        )
    fixed.load_state_dict(block.state_dict())
    memory = {"reference": {}, "tuned": {}}
    rounding = spec.recipe == "fused"
    a, ref, step_a = capture(
        fixed, x, tables, dy, compiled, memory["reference"], round_residual=rounding
    )
    b, tuned, step_b = capture(
        block, x, tables, dy, compiled, memory["tuned"], round_residual=rounding
    )
    errors = compare(ref, tuned)
    print("reference vs tuned", errors, flush=True)
    if (
        max(errors) > 0.01
        and control != "bf16"
        and not (
            control == "ordinary"
            and spec.recipe in ("projected", "projected_saved", "projected_scratch")
        )
    ):
        raise RuntimeError(f"Review schedule differences before timing: {errors}")
    # Force new activations, routing and gradients into both captured programs.
    with torch.no_grad():
        x.normal_()
        dy.normal_()
    checks = []
    for graph, values, step in ((a, ref, step_a), (b, tuned, step_b)):
        expected = step()
        graph.replay()
        checks.append(compare(expected, values))
    if max(max(row) for row in checks) > 0.01:
        raise RuntimeError(f"Changed-input replay mismatch: {checks}")
    timing = timings(a, b, gap, 5 if spec.tokens <= 8192 else 2)
    print("speedup", timing["speedup"], "replay", checks, flush=True)
    return {
        "plan": plan.name,
        "winners": resolved,
        "timing": timing,
        "replay": checks,
        "reference": reference_effort if reference else control,
        "memory": memory,
        "reference_winners": reference,
        "relative_l2": errors,
        "compiled": compiled,
        "emulate_precision_casts": compiled and rounding,
    }


def whole(spec, cache, backend, policy):
    """Run one full-depth forward and backward after binding one copy of each repeated shape."""
    (block, x, tables, dy, plan), resolved = warm(spec, cache, backend, policy)
    del block, dy
    model = Transformer(
        spec,
        mode="balanced",
        cache=cache,
        backend=backend,
        policy=policy,
        device="cuda",
    )
    for layer in model.layers:
        layer.warm(x, tables)
        if layer.attn.plan_for(x, **tables).index != plan.index:
            raise RuntimeError("Inconsistent plan across identical layers")
    ids = torch.randint(258, (spec.tokens,), device="cuda")
    labels = torch.randint(257, (spec.tokens,), device="cuda")
    torch.cuda.reset_peak_memory_stats()
    loss = F.cross_entropy(model(ids, tables).float(), labels)
    loss.backward()
    norms = torch.stack([p.grad.float().norm() for p in model.parameters()])
    if not torch.isfinite(loss) or not torch.isfinite(norms).all():
        raise FloatingPointError("Nonfinite model loss or gradient")
    return dict(
        **counts(model, spec),
        loss=loss.item(),
        grad_norm=norms.norm().item(),
        peak_bytes=torch.cuda.max_memory_allocated(),
        plan=plan.name,
        configs={k: v["id"] for k, v in resolved.items()},
    )


def effort(name):
    return rtx.AutotunePolicy.preset(name, allow_bf16_dw=False, finalist_rounds=2)


def check_effort(root, name, *, prepare=False):
    # Compatible runtime winners can be reused across budgets, hiding a requested search.
    marker = root / "effort.txt"
    if prepare:
        root.mkdir(exist_ok=True, parents=True)
        if not marker.exists():
            marker.write_text(name + "\n")
    if not marker.exists() or marker.read_text().strip() != name:
        raise ValueError(f"Use a separate root prepared with --effort {name} for {root}")


def suite(args):
    """Separate processes make the first reuse independent of in-memory choices."""
    models = MODELS if args.model == "all" else (args.model,)
    rows = []
    variants = {}
    reference = args.reference_effort if args.reference_root else args.control
    for name in models:
        for phase in ("prepare", "verify", "whole"):
            cmd = [
                sys.executable,
                "-m",
                "benchmarks.model_autotune",
                name,
                str(args.root),
                "--phase",
                phase,
                "--effort",
                args.effort,
                "--backend",
                args.backend,
                "--gap",
                str(args.gap),
                "--recipe",
                args.recipe,
                "--control",
                args.control,
            ]
            if args.eager:
                cmd.append("--eager")
            if args.reference_root and phase == "verify":
                cmd.extend(["--compare-" + args.reference_effort, str(args.reference_root)])
            subprocess.run(cmd, check=True)
        prefix = f"{name}-{args.backend}"
        if args.recipe != "ordinary":
            prefix += f"-{args.recipe}"
        block = json.loads((args.root / f"{prefix}-verify-vs-{reference}.json").read_text())
        full = json.loads((args.root / f"{prefix}-whole.json").read_text())
        winners = block["winners"]
        if full["configs"] != {key: value["id"] for key, value in winners.items()}:
            raise RuntimeError(f"Different winners across fresh processes for {prefix}")
        for family, winner in winners.items():
            variants.setdefault(family, {}).setdefault(winner["id"], []).append(name)
        missed = [key for key, value in winners.items() if value["confirmation"] == "deadline"]
        rows.append(
            f"{name:10} {full['total']:>13,} {full['active']:>12,} "
            f"{block['timing']['speedup']:>7.3f}x  {', '.join(missed) or '-'}"
        )
    print(f"model              total       active  vs {reference}  expired confirmations")
    print(*rows, sep="\n")
    for family, choices in sorted(variants.items()):
        print(
            family,
            " | ".join(f"{key[:10]} {','.join(names)}" for key, names in choices.items()),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=(*MODELS, "all"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--backend", choices=("mxfp8", "nvfp4"), default="mxfp8")
    parser.add_argument(
        "--recipe",
        choices=("ordinary", "saved", "fused", "projected", "projected_saved", "projected_scratch"),
        default="ordinary",
    )
    parser.add_argument(
        "--control",
        choices=("off", "bf16", "ordinary", "projection_seed", "core_seed"),
        default="off",
    )
    parser.add_argument(
        "--effort",
        choices=("quick", "balanced", "thorough", "extensive"),
        default="balanced",
    )
    parser.add_argument("--phase", choices=("suite", "prepare", "verify", "whole"), default="suite")
    references = parser.add_mutually_exclusive_group()
    references.add_argument(
        "--compare-quick",
        type=Path,
        help="Use a separate quick cache as the timing reference",
    )
    references.add_argument(
        "--compare-balanced",
        type=Path,
        help="Use a separate balanced cache as the timing reference",
    )
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--gap", type=float, default=4.0)
    args = parser.parse_args()
    args.reference_effort = "balanced" if args.compare_balanced else "quick"
    args.reference_root = args.compare_quick or args.compare_balanced
    if args.control == "projection_seed" and args.recipe not in (
        "projected",
        "projected_saved",
        "projected_scratch",
    ):
        parser.error("--control projection_seed requires MXFP8 projections")
    if args.reference_root and args.control != "off":
        parser.error("choose either --control or a reference effort")
    if args.control == "ordinary" and args.recipe == "ordinary":
        parser.error("--control ordinary requires a different recipe")
    if args.recipe in ("saved", "fused", "projected_saved") and (
        args.model == "all" or MODELS[args.model].experts
    ):
        parser.error("saved and fused require a dense model")
    if args.model == "all" and args.phase != "suite":
        parser.error("all requires --phase suite")
    if args.reference_root and (
        args.reference_root.resolve() == args.root.resolve()
        or args.phase not in ("suite", "verify")
    ):
        parser.error("a reference effort needs a separate directory and the suite or verify phase")
    if args.backend == "nvfp4" and (args.model == "all" or not MODELS[args.model].experts):
        parser.error("NVFP4 applies to routed experts only")
    if args.phase == "suite":
        return suite(args)
    check_effort(args.root, args.effort, prepare=args.phase == "prepare")
    if args.reference_root:
        check_effort(args.reference_root, args.reference_effort)
    spec = replace(MODELS[args.model], recipe=args.recipe)
    policy = effort(args.effort)
    with torch.cuda.stream(torch.cuda.Stream()):
        print(
            args.model,
            args.backend,
            torch.__version__,
            torch.cuda.get_device_name(),
            flush=True,
        )
        common = spec, args.root / "cache", args.backend, policy
        start = time.monotonic()
        if args.phase == "prepare":
            *_, plan = prepare(*common)
            result = {"plan": plan.name}
        elif args.phase == "verify":
            result = verify(
                *common,
                not args.eager,
                args.gap,
                args.reference_root,
                args.control,
                args.reference_effort,
            )
        else:
            result = whole(*common)
        result.update(
            seconds=time.monotonic() - start,
            spec=asdict(spec),
            model=args.model,
            backend=args.backend,
            effort=args.effort,
            torch=str(torch.__version__),
            gpu=str(torch.cuda.get_device_properties(0).uuid),
            cuda=torch.version.cuda,
        )
        phase = f"verify-vs-{result['reference']}" if args.phase == "verify" else args.phase
        variant = "" if args.recipe == "ordinary" else f"-{args.recipe}"
        target = args.root / f"{args.model}-{args.backend}{variant}-{phase}.json"
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        print(target, flush=True)


if __name__ == "__main__":
    main()
