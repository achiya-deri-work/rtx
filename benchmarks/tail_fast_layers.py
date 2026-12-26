"""Match the D512 training recipe and screen F+B schedules before capture."""

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from statistics import median

import torch
from torch import nn

from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_mxfp8_glu import saved_situ
from rtx.experimental_situ_eden import situ_eden
from rtx.fp8 import MXFP8Problem, mxfp8_linear

from . import tail_batch_study as batch
from .tune_eden_projection import schedules


@dataclass(frozen=True)
class Layout:
    width: int = 512
    hidden: int = 1280
    depth: int = 16
    head: int = 64

    def __post_init__(self):
        if (
            self.width % 256
            or self.hidden % 128
            or self.head not in (64, 128)
            or min(self.width, self.hidden, self.depth) <= 0
        ):
            raise ValueError("Expected aligned layers")


def backbone(layout, seed, device="cuda"):
    from unittest.mock import patch

    from rtx.models import decoder

    from . import nvfp4_tail as tail

    if layout == Layout():
        return tail.build(tail.Policy(), layout.depth, seed, device)
    torch.manual_seed(seed)
    cfg = decoder.DecoderConfig(
        vocab_size=257,
        num_layers=layout.depth,
        hidden_size=layout.width,
        intermediate_size=layout.hidden,
        num_attention_heads=layout.width // layout.head,
        mlp_activation="situ",
        embedding_scale=False,
        post_sublayer_norm=False,
    )
    with (
        patch.object(nn.init, "trunc_normal_", tail.truncated),
        patch.object(
            decoder.DecoderConfig,
            "residual_initializer_range",
            lambda self, i: tail.Policy().sigma(layout.depth),
        ),
    ):
        model = decoder.DecoderOnlyTransformer(cfg, device=device)
    for layer in model.layers:
        layer.mlp = batch.study.layers.StackSiTU(layer.mlp, "fixed")
    return model


def plans(mode, role, d):
    if mode not in ("mx", "nv") or role not in ("qkv", "out", "situ"):
        raise ValueError("Unknown arithmetic")
    if role == "situ":
        if mode == "mx":
            return ("128x64", "64x64", "128x128")
        return ("", "64x32x128", "64x64x256")
    if mode == "mx":
        return (1, 0, 2, 3)
    if role == "qkv":
        return (
            ("projection_wide", "plain", "64x128", "dw_first"),
            ("plain", "plain", "64x128", "serial"),
            ("projection_wide", "k256", "plain", "dx_first"),
            ("k256", "plain", "64x128", "dx_first"),
        )
    tile = "64x64" if d <= 512 else "64x128"
    return (
        ("plain", "plain", tile, "dw_first"),
        ("projection_wide", "plain", tile, "dx_first"),
        ("plain", "k256", "64x128", "serial"),
        ("k256", "plain", tile, "dx_first"),
    )


@lru_cache(maxsize=64)
def shared_schedules(spec, tokens, n, k):
    return schedules(spec, MXFP8Problem(tokens, n, k))


class Projection(nn.Module):
    def __init__(self, source, mode, spec, tokens):
        super().__init__()
        self.weight = source.weight
        self.mode = mode
        self.spec = spec
        if mode == "mx":
            self.f, self.b = shared_schedules(spec, tokens, *self.weight.shape)

    def forward(self, x):
        x = x.contiguous()
        if self.mode == "mx":
            return mxfp8_linear(
                x,
                self.weight,
                autotune=False,
                dynamic_config=self.f,
                backward_config=self.b,
            )
        f, dx, dw, order = self.spec
        return direct_projection(x, self.weight, fwd=f, dx=dx, dw=dw, parallel=order)


class SiTU(nn.Module):
    def __init__(self, mlp, mode, spec):
        super().__init__()
        self.source = mlp.source
        self.mode = mode
        self.spec = spec
        self.schedule = mlp.schedule
        if mode == "nv" and spec:
            self.schedule = replace(
                self.schedule, adjoint_path="paired_wide", joint_tile=spec
            )

    def forward(self, x):
        gu = self.source.gate_up_proj.weight
        down = self.source.down_proj.weight
        if self.mode == "mx":
            return saved_situ(
                x.view(-1, x.shape[-1]), gu, down, gate_tile=self.spec
            ).view_as(x)
        return situ_eden(x, gu, down, schedule=self.schedule, rotation_size=16)


def variant(layer, mode, role, spec, tokens):
    if role == "situ":
        return SiTU(layer.mlp, mode, spec)
    att = layer.self_attn
    return Projection(
        att.qkv_proj if role == "qkv" else att.out_proj, mode, spec, tokens
    )


def screen(modules, x, dy):
    # Eager capture of each complete forward and VJP. Same x, W, dY and random state.
    def capture(mod):
        args = x, *mod.parameters()

        def f():
            y = mod(x)
            return (y, *torch.autograd.grad(y, args, dy))

        for _ in range(3):
            f()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs = f()
        return graph, outputs

    graphs = [capture(m) for m in modules]
    stats = []
    for graph, outputs in graphs:
        torch.cuda.manual_seed(8047)
        graph.replay()
        rng = torch.cuda.get_rng_state()
        if not stats:
            ref = outputs
            start_rng = rng
        errors = [
            ((v.float() - u.float()).norm() / u.float().norm().clamp_min(1e-15)).item()
            for v, u in zip(outputs, ref, strict=True)
        ]
        if not start_rng.equal(rng) or not all(e <= 0.005 for e in errors):
            raise ValueError(("Tuning changed arithmetic", errors))
        stats.append({"errors": errors, "samples": []})
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for p in range(6):
        for i in range(len(graphs))[:: 1 - 2 * (p % 2)]:
            graph = graphs[i][0]
            graph.replay()
            start.record()
            for _ in range(12):
                graph.replay()
            end.record()
            end.synchronize()
            stats[i]["samples"].append(start.elapsed_time(end) / 12)
    return min(range(len(stats)), key=lambda i: median(stats[i]["samples"])), stats


def apply(model, mode, tokens, tune):
    layout = model.config
    d = layout.hidden_size
    record = {}
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        torch.cuda.manual_seed(8113)
        for role in ("qkv", "out", "situ"):
            specs = plans(mode, role, d)
            idx = 0
            stats = []
            if tune:
                x = torch.randn(tokens, d, device="cuda").bfloat16().requires_grad_()
                dy = (
                    torch.randn(tokens, d * (3 if role == "qkv" else 1), device="cuda")
                    * 0.01
                ).bfloat16()
                mods = [variant(model.layers[0], mode, role, s, tokens) for s in specs]
                idx, stats = screen(mods, x, dy)
                del mods, x, dy
            record[role] = {"specs": specs, "index": idx, "stats": stats}
            print(
                "SELECTED",
                mode,
                role,
                tokens,
                specs[idx],
                [round(1000 * median(r["samples"]), 1) for r in stats],
                flush=True,
            )
            shared = None
            for layer in model.layers:
                mod = variant(layer, mode, role, specs[idx], tokens)
                if role == "situ":
                    if shared is None:
                        shared = mod.schedule
                    mod.schedule = shared
                    layer.mlp = mod
                    if mode == "nv":
                        record[role]["plan"] = asdict(mod.schedule)
                elif role == "qkv":
                    layer.self_attn.qkv_proj = mod
                else:
                    layer.self_attn.out_proj = mod
    return record


def attention_core(qkv, q_weight, k_weight, cos, sin, eps):
    """One compiled graph for QK norm, interleaved FP32 RoPE and causal SDPA."""
    from rtx.models.decoder import _apply_rope

    b, t, c = qkv.shape
    d = q_weight.shape[0]
    q, k, v = qkv.reshape(b, t, 3, c // (3 * d), d).permute(2, 0, 3, 1, 4).unbind(0)

    def prepare(x, w):
        xf = x.float()
        u = (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps) * w.float()).to(
            x.dtype
        )
        return _apply_rope(u, cos, sin)

    y = nn.functional.scaled_dot_product_attention(
        prepare(q, q_weight), prepare(k, k_weight), v, is_causal=True
    )
    return y.transpose(1, 2).reshape(b, t, c // 3)


def normalized(value, weight, eps):
    z = value.float()
    return (
        z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps) * weight.float()
    ).to(value.dtype)


class CommonBlock(nn.Module):
    """Keep quantized random draws outside compiler transformations."""

    def __init__(self, block, norm, core):
        super().__init__()
        self.block, self.norm, self.core = block, norm, core
        if block.self_attn.attention_dropout or block.self_attn.qk_norm is None:
            raise ValueError("Expected QK normalization without dropout")

    def forward(self, x):
        l = self.block
        a = l.self_attn
        n = l.input_layernorm
        qkv = a.qkv_proj(self.norm(x, n.weight, n.eps))
        c, s = a.rope.values(qkv.shape[1])
        qk = a.qk_norm
        y = self.core(qkv, qk.q_weight, qk.k_weight, c, s, qk.eps)
        x = x + l.post_attention_layernorm(a.out_proj(y))
        n = l.pre_feedforward_layernorm
        return x + l.post_feedforward_layernorm(l.mlp(self.norm(x, n.weight, n.eps)))


def compile_common(model, opts, *, fused=False):
    norm = torch.compile(normalized, fullgraph=True, dynamic=False, options=opts)
    if fused:
        from .tail_fast_rope import core

        if model.config.head_dim != 64:
            raise ValueError("Fused trial requires D64 heads")
    else:
        core = torch.compile(
            attention_core, fullgraph=True, dynamic=False, options=opts
        )
    model.layers = nn.ModuleList(CommonBlock(l, norm, core) for l in model.layers)
