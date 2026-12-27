"""Full bidirectional encoder updates with dynamic or optimizer-owned weight packing."""

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from statistics import median
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

import rtx
from rtx import _mxfp8_cute as mx
from rtx._routing_sequence import pooled_route
from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_eden_layers import EdenSiTU
from rtx.fp8 import mxfp8_linear
from rtx.optim import _adam, _muon, _Packed
from rtx.optim._bind import Bindings
from rtx.optim._experts import mx_config
from rtx.routing import BalancedRouter

# Width, depth, gated width, experts, shared width, batch in 512-token sequences.
MODELS = {
    "dense512": (512, 8, 1536, 0, 0, 16),
    "dense1024": (1024, 8, 2560, 0, 0, 16),
    "moe303": (768, 8, 256, 60, 0, 30),
    "e128": (768, 8, 128, 128, 512, 64),
    "moe1b": (1024, 12, 256, 100, 256, 25),
}
KW = {"device": "cuda", "dtype": torch.bfloat16}


class Dynamic(_Packed):
    """Same optimizer math, with real BF16 banks and no packed publication."""

    @torch.no_grad()
    def __init__(self, model, muon, storage):
        b = Bindings(model, (), ("off", None, None), storage)
        for p, s in b.slots.items():
            if s.bank is not None:
                p.set_(s.master.bfloat16())
                layer = nn.Module()
                layer.weight = p
                model.set_submodule(s.name.removesuffix(".weight"), layer)
                s.bank = None
        self._slots = b.slots
        self._units = [SimpleNamespace(edges=tuple(b.slots), data=())]
        self._device = next(iter(b.slots)).device
        self._muon = muon
        self._capture = None
        other = [p for p in model.parameters() if p.requires_grad and p not in b.slots]
        torch.optim.Optimizer.__init__(
            self,
            [
                {
                    "params": list(b.slots),
                    "momentum": 0.95,
                    "nesterov": True,
                    "ns_steps": 5,
                    "adjust_lr_fn": "match_rms_adamw",
                },
                {"params": other},
            ],
            {"lr": 3e-4, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.01},
        )
        for p, s in b.slots.items():
            self.state[p]["master"] = s.master

    def _update(self, control=None):
        scalars = {}
        group = self.param_groups[0]
        dense, banks = {}, {}
        if self._muon:
            from rtx.optim import _gram

            dense, banks = _gram.update(self, control, dynamic=True)
        for p, s in self._slots.items():
            if p in banks:
                _gram.bank(self, p, banks[p], out=p)
            elif p in dense:
                continue
            elif self._muon:
                _muon(s, self.state[p], p.grad, group, out=p)
            else:
                _adam(s, self.state[p], p.grad, group, scalars, control, out=p)

    @torch.no_grad()
    def step(self):
        if self._capture is None:
            self._update()
        else:
            self._replay()
        self._step_fallback()


class SequenceRouter(BalancedRouter):
    sinkhorn_history = "full"

    def forward(self, x, *, cu_seqlens=None):
        if self.routing_scope == "sequence_sinkhorn_pooled":
            return super().forward(x, cu_seqlens=cu_seqlens)
        if cu_seqlens is not None:
            raise ValueError("Use sequence_sinkhorn_pooled for explicit offsets")
        return pooled_route(self, x, 512, sinkhorn_history=self.sinkhorn_history)


class Block(nn.Module):
    def __init__(self, spec, recipe, tune, recovery=()):
        super().__init__()
        d, _, h, e, shared, batch = spec
        self.recipe = recipe
        self.plan = tuple(mx.native_plan(64, True, hk=d // 64, hq=d // 64, bound=512, batch=batch))
        self.tune = tune
        self.pre = nn.RMSNorm(d, eps=1e-5, device="cuda")
        self.mid = nn.RMSNorm(d, eps=1e-5, device="cuda")
        self.attn = rtx.MXFP8Attention(d, num_heads=d // 64, head_dim=64, autotune="off", **KW)
        if e:
            opts = {}
            if recipe == "nv" and h == 128:
                opts = {
                    "situ_square_weights": True,
                    "situ_route_gradient": "hidden",
                    "situ_rotation_size": 16,
                    "situ_shared_rotation_size": 16,
                }
            elif recipe == "nv" and "dual" in recovery:
                opts = {"situ_route_gradient": "hidden", "situ_rotation_size": 16}
            backend = {"mx": "mxfp8", "hybrid": "nvfp4", "nv": "nvfp4_situ_eden"}[recipe]
            self.ffn = rtx.BalancedMoE(
                d,
                e,
                h,
                top_k=4,
                shared_hidden_features=shared or h,
                num_shared_experts=int(bool(shared)),
                backend=backend,
                autotune="off",
                config=mx_config() if recipe == "mx" else None,
                **KW,
                **opts,
            )
            if e == 128:
                from rtx.experimental_e128 import E128Router

                self.ffn.router = E128Router.from_router(self.ffn.router)
            else:
                from rtx.routing import RoutingKernelConfig

                config = None
                if "native" in recovery:
                    config = RoutingKernelConfig(
                        qb_backend="native_warp_fused",
                        qb_threads=256,
                        metadata_backend="cute",
                        quota_cache_items=4,
                        quota_threads=256,
                        quota_early_exit=True,
                        packed_row_backend="warp",
                    )
                self.ffn.router = SequenceRouter(
                    d,
                    e,
                    top_k=4,
                    device="cuda",
                    backend="cute",
                    config=config,
                    autotune="off",
                    affinity_precision="bf16_fp32",
                    affinity_layout="row_broadcast",
                )
        elif recipe == "nv":
            self.ffn = EdenSiTU(
                nn.Parameter(torch.empty(2 * h, d, **KW)), nn.Parameter(torch.empty(d, h, **KW))
            )
        else:
            self.ffn = (rtx.MXFP8MLP if recipe == "mx" else rtx.NVFP4MLP)(d, h, **KW, **tune)

    def attention(self, x, cu, sin, cos):
        a = self.attn
        if getattr(self, "bf16_core", False):
            from rtx.optim._attention import fixed_attention

            return fixed_attention(
                a, x, sin, cos, 512, pre=self.pre if self.fused_pre else None, fused=self.fused_rotary
            )
        if getattr(self, "fused_pre", False):
            from rtx.optim._prenorm import rmsnorm_linear

            values = rmsnorm_linear(x, a, self.pre.weight, self.pre.eps).chunk(3, -1)
            out = mx._apply(
                *(t.view(len(x), -1, 64) for t in values),
                cu,
                512,
                0,
                False,
                a.eps,
                self.plan,
                None,
                0,
                a.qk_weight,
                a.log_gain,
                sin,
                cos,
            )
            return a.out_proj(out.flatten(1))
        if hasattr(a, "_rtx_owned"):
            return a(x, cu_seqlens=cu, max_seqlen=512, sin=sin, cos=cos)
        weights = [p.weight for p in (a.q_proj, a.k_proj, a.v_proj)]
        if self.recipe == "nv":
            values = direct_projection(x, torch.cat(weights), prepack=True).chunk(3, dim=-1)
        else:
            values = mxfp8_linear(x, torch.cat(weights), **self.tune).chunk(3, dim=-1)
        out = mx._apply(
            *(t.view(t.size(0), -1, 64) for t in values),
            cu,
            512,
            0,
            False,
            a.eps,
            self.plan,
            None,
            0,
            a.qk_weight,
            a.log_gain,
            sin,
            cos,
        ).flatten(1)
        if self.recipe == "nv":
            return direct_projection(out, a.out_proj.weight, prepack=True)
        return mxfp8_linear(out, a.out_proj.weight, **self.tune)

    def forward(self, x, cu, sin, cos):
        value = x if getattr(self, "fused_pre", False) else self.pre(x.float()).bfloat16()
        x = x + self.attention(value, cu, sin, cos)
        hidden = self.mid(x.float()).bfloat16()
        if getattr(getattr(self.ffn, "router", None), "routing_scope", None) == "sequence_sinkhorn_pooled":
            return x + self.ffn(hidden, cu_seqlens=cu)
        return x + self.ffn(hidden)


class Encoder(nn.Module):
    def __init__(self, spec, recipe, tune, recovery=()):
        super().__init__()
        d, depth, *_ = spec
        self.embed = nn.Embedding(258, d, **KW)
        self.layers = nn.ModuleList(Block(spec, recipe, tune, recovery) for _ in range(depth))
        self.norm = nn.RMSNorm(d, eps=1e-5, device="cuda")
        with torch.no_grad():
            for n, p in self.named_parameters():
                if p.ndim >= 2 and "router" not in n and "qk_weight" not in n and "log_gain" not in n:
                    nn.init.trunc_normal_(p, std=0.02, a=-0.04, b=0.04)
                    if "out_proj" in n or "down" in n:
                        p.mul_(1 / math.sqrt(2 * depth))

    def forward(self, ids, idx, labels, *tables):
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x, *tables)
        logits = F.linear(self.norm(x.index_select(0, idx).float()).bfloat16(), self.embed.weight[:257])
        return F.cross_entropy(logits.float(), labels)


def prepare(args, spec, recipe, packed):
    torch.manual_seed(741)
    start = time.monotonic()
    mem = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    d, _, _, _, _, batch = spec
    t = batch * 512
    pos = torch.arange(t, device="cuda") % 512
    angle = pos[:, None] * (10000.0 ** (-torch.arange(32, device="cuda").float() / 32))
    tables = (torch.arange(0, t + 1, 512, dtype=torch.int32, device="cuda"), angle.sin(), angle.cos())
    ids = torch.randint(256, (t,), device="cuda")
    idx = (
        torch.rand(batch, 512, device="cuda").argsort(1)[:, :77]
        + torch.arange(batch, device="cuda")[:, None] * 512
    ).flatten()
    labels = ids[idx]
    ids[idx] = 257
    tune = {
        "autotune": "off" if packed else args.effort,
        "autotune_cache_dir": str(args.root / "dynamic"),
    }
    recovery = getattr(args, "recovery", ())
    model = Encoder(spec, recipe, tune, recovery)
    fused = "clip" in recovery
    n = sum(p.numel() for p in model.parameters())
    storage = "nvfp4" if recipe == "nv" else "auto"
    print("init", packed, n, flush=True)
    if packed:
        opt = getattr(rtx.optim, args.optimizer)(
            model,
            weight_storage=storage,
            autotune=args.effort,
            autotune_cache_dir=args.root / "packed",
            **({"qkv_mode": "head"} if "head" in recovery else {}),
        )
        if args.delayed:
            opt.enable_delayed_experts_()
    else:
        opt = Dynamic(model, args.optimizer == "Muon", storage)
        if opt._muon and args.effort != "off":
            from rtx.autotune.effort import AutotunePolicy
            from rtx.optim._gram import tune as tune_gram
            from rtx.optim._tuning import Search

            opt.gram_results = {}
            tune_gram(
                opt, Search((args.effort, AutotunePolicy.preset(args.effort), args.root / "packed"), {})
            )
    if hasattr(args, "configure"):
        args.configure(model, opt)
    params = list(model.parameters())
    if args.effort != "off":
        x = torch.randn(t, d, **KW, requires_grad=True)
        for layer in model.layers:
            if packed:
                opt.autotune_(lambda layer=layer: layer(x, *tables))
            else:
                layer(x, *tables).backward(torch.randn_like(x))
        opt.zero_grad(set_to_none=True)
        del x
    print("warmed", packed, time.monotonic() - start, flush=True)
    if "whole" in recovery:
        model.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    elif not args.eager:
        for block in model.layers:
            block.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})

    def fb():
        opt.zero_grad(set_to_none="release" in recovery)
        loss = model(ids, idx, labels, *tables)
        loss.backward()
        norm = None if fused else nn.utils.clip_grad_norm_(params, 1.0)
        return loss.detach(), norm

    torch.manual_seed(933)
    initial, norm = fb()

    def step():
        if fused:
            opt.step(max_grad_norm=1.0)
        else:
            opt.step()

    step()
    print("fb", float(initial), float(opt.last_grad_norm if fused else norm), flush=True)
    fb()
    if "release" in recovery:
        # Capture uses its own allocator pool. Drop the last warmup gradients
        # before entering capture so that memory can back the private pool.
        opt.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        loss, norm = fb()
    opt.capture_step_()

    def run():
        graph.replay()
        step()
        torch.cuda.synchronize()

    run()
    assert all(
        v.dtype == torch.float32 for st in opt.state.values() for v in st.values() if torch.is_tensor(v)
    )
    stats = {
        "parameters": n,
        "initial": float(initial),
        "startup": time.monotonic() - start,
        "allocated": torch.cuda.memory_allocated() - mem,
        "peak": torch.cuda.max_memory_allocated() - mem,
    }
    stats["gram"] = getattr(opt, "gram_results", {})
    if packed:
        stats["schedules"] = {k: v for k, v in opt.tuning_results.items() if k.startswith("layers.0.")}
    print(
        "ready", packed, {k: v for k, v in stats.items() if k not in ("schedules", "gram")}, flush=True
    )
    return (
        run,
        (loss, opt.last_grad_norm if fused else norm),
        stats,
        (graph, opt, model, ids, idx, labels, tables),
    )


def bench(args, spec, recipe):
    arms = {}
    for name in ("A", "B") if args.single is None else (args.single,):
        arms[name] = prepare(args, spec, recipe, name == "B")
    if len(arms) == 2:
        assert abs(arms["A"][2]["initial"] - arms["B"][2]["initial"]) < 0.01
    times = {k: [] for k in arms}
    for _ in range(3):
        for run, *_ in arms.values():
            run()
    for i, order in enumerate(("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB")[: args.rounds]):
        if i:
            time.sleep(args.gap)
        for k in order:
            if k in arms:
                start = time.perf_counter()
                arms[k][0]()
                times[k].append(1000 * (time.perf_counter() - start))
    result = {
        "spec": spec,
        "recipe": recipe,
        "delayed": args.delayed,
        "optimizer": args.optimizer,
        "effort": args.effort,
        "compiled": not args.eager,
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "gap": args.gap,
        "arms": {},
    }
    for name, (_, values, stats, _) in arms.items():
        stats.update(
            samples=times[name],
            ms=median(times[name]),
            final=float(values[0]),
            grad_norm=float(values[1]),
            repairs=getattr(arms[name][3][1], "expert_repairs", 0),
        )
        assert math.isfinite(stats["final"] + stats["grad_norm"])
        result["arms"][name] = stats
    # Sample separate events outside the wall-time windows, so instrumentation
    # does not add latency to the ratio. Include the fallback optimizer step.
    for name, (_, values, stats, (graph, opt, *_)) in arms.items():
        phases = []
        for _ in range(6):
            a, b, c = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
            a.record()
            graph.replay()
            b.record()
            opt.step()
            c.record()
            c.synchronize()
            phases.append((a.elapsed_time(b), b.elapsed_time(c)))
        stats["fb_update_ms"] = phases
        assert math.isfinite(float(values[0] + values[1]))
    if len(arms) == 2:
        result["speedup"] = result["arms"]["A"]["ms"] / result["arms"]["B"]["ms"]
    print("result", recipe, result.get("speedup"), flush=True)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--models", choices=MODELS, nargs="+", default=list(MODELS))
    p.add_argument(
        "--recipes", choices=["mx", "hybrid", "nv"], nargs="+", default=["mx", "hybrid", "nv"]
    )
    p.add_argument("--optimizer", choices=["AdamW", "Muon"], required=True)
    p.add_argument("--effort", choices=["off", "balanced"], default="balanced")
    p.add_argument("--rounds", type=int, default=4, choices=range(1, 5))
    p.add_argument("--gap", type=float, default=4.0)
    p.add_argument("--eager", action="store_true")
    p.add_argument("--single", choices=["A", "B"])
    p.add_argument("--delayed", action="store_true")
    args = p.parse_args()
    if args.delayed and (args.models != ["e128"] or args.recipes != ["nv"] or args.single != "B"):
        p.error("--delayed requires --models e128 --recipes nv --single B")
    torch._dynamo.config.recompile_limit = 64
    args.root.mkdir(exist_ok=True, parents=True)
    if len(args.models) * len(args.recipes) > 1:
        # Each shape owns conditional routing graphs. Starting a new process
        # avoids reusing an old conditional node after a Dynamo reset.
        for name in args.models:
            for recipe in args.recipes:
                subprocess.run(
                    [sys.executable, *sys.argv, "--models", name, "--recipes", recipe], check=True
                )
        return
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for name in args.models:
        for recipe in args.recipes:
            suffix = "delayed" if args.delayed else args.single or "AB"
            path = args.root / f"{name}-{recipe}-{args.optimizer}-{args.effort}-{suffix}.json"
            if path.exists():
                continue
            print("case", path, flush=True)
            with torch.cuda.stream(stream):
                record = bench(args, MODELS[name], recipe)
            path.write_text(json.dumps(record) + "\n")
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
