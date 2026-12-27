"""Static 303M sparse byte MLM study on a single SM120. Run once per activation."""

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import rtx
from benchmarks.sparse_checkpoint import CheckpointWriter
from benchmarks.train_byte_attention import IGNORE, MASK, examples, step_policy
from benchmarks.train_decoder import _atomic_json, _atomic_torch_save, _sha256
from benchmarks.train_moe_convergence import Trainer, digest
from benchmarks.train_moe_precision import windows
from rtx.autotune.pingpong import experts
from rtx.moe import DEFAULT_MOE_CONFIG
from rtx.routing import RoutingKernelConfig

D, H, E, K, DEPTH, LENGTH, TOKENS = 768, 256, 60, 4, 8, 512, 7680


FORMATS = {"swiglu": "nvfp4", "situ": "nvfp4", "bf16": "bf16", "mxfp8": "mxfp8"}


def mx_config():
    p = DEFAULT_MOE_CONFIG.prepared
    return experts(
        replace(
            DEFAULT_MOE_CONFIG,
            training_state="gate_up_bf16",
            save_expert_output=True,
            prepared=replace(
                p,
                capacity_multiple=128,
                backward_preparation="joint",
                recompute=replace(p.recompute, glu_grad_store="exchange"),
                input_preparation="quantize_once",
            ),
        )
    )


SWIGLU_PACKS = ("separate", "recompute", "power2", "exact", "power2_mxfp8")


def configure_swiglu_pack(model, policy):
    if policy not in SWIGLU_PACKS:
        raise ValueError("Unknown SwiGLU packing policy")
    for b in model.blocks:
        if policy != "separate" and (
            b.precision != "nvfp4" or b.activation != "silu" or H != 256
        ):
            raise ValueError("Fused packing requires the H256 NVFP4 swiglu arm")
        b.swiglu_pack = policy


QKV_MODES = ("bf16", "mxfp8", "vector")


def qkv_options(mode):
    """Explicit linear schedules shared by the model and isolated benchmark."""
    if mode not in QKV_MODES:
        raise ValueError(f"Unknown QKV mode: {mode}")
    options = {}
    if mode == "vector":
        from rtx.autotune.pingpong import backward, forward_choices
        from rtx.fp8 import DEFAULT_MXFP8_PREQUANT_CONFIG
        from rtx.fp8_bwd import DEFAULT_MXFP8_BWD_CONFIG

        options = {
            "dynamic_config": next(forward_choices(DEFAULT_MXFP8_PREQUANT_CONFIG)),
            "backward_config": backward(
                replace(DEFAULT_MXFP8_BWD_CONFIG, quant_schedule="vector_quad")
            ),
        }
    return options


def configure_qkv(model, mode, *, warp_norm=False):
    """Pin the combined QKV projection independently of attention and output storage."""
    if mode not in QKV_MODES or (mode != "bf16" and not model.blocks[0].mx_attention):
        raise ValueError("MXFP8 QKV requires the MXFP8 attention study")
    if warp_norm and (
        model.attention_mode != "mxfp8" or model.blocks[0].precision != "nvfp4"
    ):
        raise ValueError(
            "Warp norm requires the NVFP4 expert and MXFP8 attention study"
        )
    model.warp_norm = warp_norm
    options = qkv_options(mode)
    for block in model.blocks:
        block.qkv_mode = mode
        block.qkv_options = options


def damp_residual(branch, k, *, group_size=None):
    """Scale each token's branch before adding it to the unmodified skip."""
    if not k:
        return branch
    a = branch.float()
    if group_size is not None:
        a = a.unflatten(-1, (-1, group_size))
    inv = torch.rsqrt(1.0 + (k * k) * a.square().mean(dim=-1, keepdim=True))
    return (a * inv).reshape_as(branch).to(branch.dtype)


class Block(nn.Module):
    def __init__(self, activation, precision="nvfp4", *, attention="bf16", residual_k=None, moe_group64_k=None):
        super().__init__()
        if precision not in FORMATS.values() or (
            precision != "nvfp4" and activation != "silu"
        ):
            raise ValueError("Only NVFP4 experts support SiTU in this study")
        if attention not in ("bf16", "mxfp8"):
            raise ValueError("Expected bf16 or mxfp8 attention")
        self.mx_attention = attention == "mxfp8"
        if self.mx_attention:
            self.attention_config = rtx.MXFP8AttentionConfig(
                qkv_projection="combined", output_storage="mxfp8"
            )
            # The BF16 control has neither affine Q/K weights nor learned gain.
            self.register_buffer("unit_qk", torch.ones(2, 1, 64), persistent=False)
            self.register_buffer(
                "zero_gain", torch.zeros(D // 64, 1, 1), persistent=False
            )
        if residual_k is not None and moe_group64_k is not None:
            raise ValueError("Choose either all-branch or grouped MoE damping")
        if (residual_k if moe_group64_k is None else moe_group64_k) not in (None, 0.0, 0.5, 1.0, 2.0):
            raise ValueError("Invalid branch damping factor")
        self.residual_k = residual_k
        self.moe_group64_k = moe_group64_k
        self.inverse_pack = None
        self.qkv_mode = "bf16"
        self.sequence_transport = False
        self.qkv_options = {}
        self.swiglu_pack = "separate"
        self.rms_pack = False
        self.fast_backward = False
        self.bf16_residual_grad = False
        self.activation = activation
        self.precision = precision
        self.cfg = mx_config() if precision == "mxfp8" else None
        self.pre = nn.RMSNorm(D, eps=1e-5)
        self.mid = nn.RMSNorm(D, eps=1e-5)
        self.qkv = nn.Linear(D, 3 * D, bias=False, dtype=torch.bfloat16)
        self.out = nn.Linear(D, D, bias=False, dtype=torch.bfloat16)
        self.router = rtx.BalancedRouter(
            D,
            E,
            top_k=K,
            router_dim=64,
            autotune="off",
            affinity_precision="bf16_fp32",
            config=RoutingKernelConfig(
                qb_backend="native_warp",
                metadata_backend="cute",
                quota_cache_items=4,
                quota_threads=256,
                quota_early_exit=True,
                flat_row_backend="warp",
                flat_column_shards_forward=8,
                flat_column_shards_backward=8,
            ),
        )
        # Logical views feed the grouped kernels. AdamW decays every matrix.
        self.gu = nn.Parameter(torch.empty(E * 2 * H, D, dtype=torch.bfloat16))
        self.down = nn.Parameter(torch.empty(E * D, H, dtype=torch.bfloat16))
        nn.init.normal_(self.router.projection_weight, std=0.01)
        for p in (self.gu, self.qkv.weight, self.down, self.out.weight):
            std = (
                0.02 / math.sqrt(2 * DEPTH)
                if p is self.down or p is self.out.weight
                else 0.02
            )
            nn.init.trunc_normal_(p, std=std, a=-2 * std, b=2 * std)

    def expert_output(self, y):
        """Dampen the combined expert update once, before the skip or deferred add."""
        if self.moe_group64_k is not None:
            return damp_residual(y, self.moe_group64_k, group_size=64)
        return damp_residual(y, self.residual_k)

    def attention(self, x, sin, cos, cu=None, *, add_residual=True, normalized=None):
        if add_residual and self.residual_k is not None:
            branch = self.attention(x, sin, cos, cu, add_residual=False, normalized=normalized)
            return x + damp_residual(branch, self.residual_k)
        if self.mx_attention:
            z = self.pre(x.float()).bfloat16() if normalized is None else normalized
            if self.qkv_mode != "bf16":
                from rtx._mxfp8_cute_projected import projected_cute

                if self.inverse_pack and torch.is_grad_enabled() and x.size(0) in (2 * TOKENS, 4 * TOKENS):
                    from benchmarks.sparse_qkv import joint

                    return joint(
                        z, self.qkv.weight, self.out.weight, self.unit_qk,
                        self.zero_gain, sin, cos, cu, x if add_residual else None,
                        *self.inverse_pack,
                    )
                # Same native projected attention schedule as the combined BF16
                # control. Keep the single QKV parameter visible to AdamW.
                qkv = rtx.mxfp8_linear(
                    z, self.qkv.weight, autotune="off", **self.qkv_options
                )
                # Decode O once for delta and dW. The FP32 GEMM result is
                # temporary and fits under the measured 2×/4× training peak.
                restore = x.size(0) in (2 * TOKENS, 4 * TOKENS)
                return projected_cute(
                    qkv.view(x.size(0), -1, 64),
                    None,
                    None,
                    self.out.weight,
                    self.unit_qk,
                    self.zero_gain,
                    sin,
                    cos,
                    cu,
                    LENGTH,
                    False,
                    1e-5,
                    x if add_residual else None,
                    (0, True, restore, restore),
                    None,
                    0,
                    None,
                    None,
                )
            return rtx.mxfp8_self_attention(
                z,
                *self.qkv.weight.chunk(3),
                self.out.weight,
                head_dim=64,
                cu_seqlens=cu,
                max_seqlen=LENGTH,
                qk_weight=self.unit_qk,
                log_gain=self.zero_gain,
                sin=sin,
                cos=cos,
                config=self.attention_config,
                residual=x if add_residual else None,
            )
        q, k, v = (
            self.qkv(self.pre(x.float()).bfloat16())
            .view(-1, LENGTH, 3, D // 64, 64)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )

        def rotate(t):
            a, b = F.rms_norm(t.float(), (64,), eps=1e-5).chunk(2, -1)
            return torch.cat((a * cos - b * sin, a * sin + b * cos), -1).bfloat16()

        a = F.scaled_dot_product_attention(rotate(q), rotate(k), v)
        update = self.out(a.transpose(1, 2).reshape(-1, D))
        return x + update if add_residual else update

    def route(self, z):
        if self.sequence_transport:
            if hasattr(self, "hard_layout") and z.shape[0] == 4 * TOKENS:
                from benchmarks.sparse_random_groups import route

                return route(self.router, z, self.hard_layout, wide=self.segmented_wide)
            from rtx._routing_sequence import route
            return route(self.router, z, LENGTH)
        return self.router(z)

    def forward(
        self, x, sin, cos, cu=None, *, defer=False, branch=None,
        normalized=None, next_norm=None, ordered_norm=False,
    ):
        if next_norm is not None and (self.residual_k is not None or self.moe_group64_k is not None):
            raise ValueError("Branch damping requires a separate expert output")
        packed_input = None
        if defer:
            from rtx._rms_residual import residual_norm

            if self.rms_pack or self.bf16_residual_grad:
                raise ValueError(
                    "Warp norm needs ordinary FP32 expert gradients and separate packing"
                )
            if normalized is None:
                z, x = residual_norm(x, branch, self.pre)
            else:
                z = normalized
            x = self.attention(x, sin, cos, cu, normalized=z)
            z, x = residual_norm(x, None, self.mid)
        else:
            x = self.attention(x, sin, cos, cu)
        if self.rms_pack:
            from rtx._nvfp4_moe import _rms_pack

            z, token, scales, _ = _rms_pack(
                x, self.mid.weight, self.nvfp4_outer[:1], self.mid.eps
            )
            packed_input = (token, scales)
        elif not defer:
            z = self.mid(x.float()).bfloat16()
        route = self.route(z)
        gu = self.gu.view(E, 2 * H, D)
        down = self.down.view(E, D, H)
        if self.precision == "bf16":
            y = rtx.bf16_routed_experts(z, gu, down, route)
        elif self.precision == "mxfp8":
            y = rtx.mxfp8_routed_experts(z, gu, down, route, config=self.cfg)
        elif (
            hasattr(self, "gu_peaks")
            or hasattr(self, "nvfp4_outer")
            or self.swiglu_pack != "separate"
        ):
            from rtx._nvfp4_moe import prepared

            outer = getattr(self, "nvfp4_outer", None)
            y = prepared(
                z,
                gu,
                down,
                route,
                activation=self.activation,
                peaks=(self.gu_peaks, self.down_peaks)
                if outer is None and hasattr(self, "gu_peaks")
                else None,
                swiglu_pack=self.swiglu_pack,
                outer=outer,
                packed_input=packed_input,
                fast_backward=self.fast_backward,
                bf16_residual=self.bf16_residual_grad,
                packed_weights=(
                    self.gu_packed,
                    self.gu_scales,
                    self.down_packed,
                    self.down_scales,
                )
                if hasattr(self, "gu_packed")
                else None,
                route_dot=getattr(self, "route_dot", False),
                ordered_norm=ordered_norm,
                residual_norm=(
                    None if next_norm is None else (x, next_norm.weight, next_norm.eps)
                ),
            )
        else:
            if next_norm is not None:
                raise ValueError("Combine norm requires prepared NVFP4 experts")
            y = rtx.nvfp4_routed_experts(z, gu, down, route, activation=self.activation)
        if next_norm is not None:
            return y
        y = self.expert_output(y)
        return (x, y) if defer else x + y.bfloat16()


class IdentityProjection(nn.Linear):
    """Trainable change of basis without drawing from the initialization RNG."""

    def __init__(self):
        super().__init__(D, D, bias=False, dtype=torch.bfloat16)

    def reset_parameters(self):
        nn.init.eye_(self.weight)


class Encoder(nn.Module):
    def __init__(self, activation, precision="nvfp4", *, attention="bf16", residual_k=None,
                 moe_group64_k=None, dense_interfaces=False, interface_study=None, interface_seed=0):
        super().__init__()
        self.embed = nn.Embedding(MASK + 1, D)
        nn.init.trunc_normal_(self.embed.weight, std=0.02, a=-0.04, b=0.04)
        phase = torch.outer(torch.arange(LENGTH), 10000.0 ** (-torch.arange(32) / 32))
        self.register_buffer("sin", phase.sin())
        self.register_buffer("cos", phase.cos())
        self.warp_norm = False
        self.combine_norm = False
        self.attention_mode = attention
        self.blocks = nn.ModuleList(
            Block(activation, precision, attention=attention, residual_k=residual_k,
                  moe_group64_k=moe_group64_k)
            for _ in range(DEPTH)
        )
        self.norm = nn.RMSNorm(D, eps=1e-5)
        self.interface_study = interface_study
        self.untied = None
        if interface_study:
            from benchmarks.sparse_interfaces import ARMS, projections

            self.input_proj, self.output_proj = projections(interface_study, D, interface_seed, IdentityProjection)
            if not ARMS[interface_study][2]:
                self.untied = nn.Parameter(self.embed.weight[:MASK].detach().clone())
        else:
            self.input_proj = IdentityProjection() if dense_interfaces else nn.Identity()
            self.output_proj = IdentityProjection() if dense_interfaces else nn.Identity()

    def input_table(self):
        table = self.embed.weight
        if isinstance(self.input_proj, nn.Linear):
            table = table.bfloat16()
        return self.input_proj(table)

    def token_inputs(self, ids):
        if self.interface_study:
            # Scatter repeated token gradients in FP32 before the table GEMM backward.
            return F.embedding(ids, self.input_table().float()).bfloat16()
        return self.input_proj(self.embed(ids).bfloat16())

    def classifier_weight(self):
        return self.embed.weight[:MASK] if self.untied is None else self.untied

    def attention_inputs(self, ids, pos=None, cu=None):
        if self.attention_mode == "bf16":
            return self.sin, self.cos, None
        if pos is None:
            pos = torch.arange(ids.numel(), device=ids.device) % LENGTH
        if cu is None:
            cu = torch.arange(
                0, ids.numel() + 1, LENGTH, dtype=torch.int32, device=ids.device
            )
        return self.sin[pos], self.cos[pos], cu

    def encode(self, x, ids, pos, cu):
        tables = self.attention_inputs(ids, pos, cu)
        if self.warp_norm:
            # The next norm owns both residual inputs. Its backward returns
            # the unrounded FP32 gradient to the expert and BF16 to the skip.
            branch = normalized = None
            fuse = self.combine_norm and self.training and ids.size(0) in (2 * TOKENS, 4 * TOKENS)
            for i, layer in enumerate(self.blocks):
                if fuse and i + 1 < len(self.blocks):
                    x, normalized = layer(
                        x, *tables, defer=True, normalized=normalized,
                        next_norm=self.blocks[i + 1].pre, ordered_norm=self.combine_norm == "ordered",
                    )
                else:
                    x, branch = layer(
                        x, *tables, defer=True, branch=branch, normalized=normalized
                    )
            x = x + branch.bfloat16()
        else:
            for layer in self.blocks:
                x = layer(x, *tables)
        return x

    def forward(self, ids, pos, cu, supervised=None):
        x = self.encode(self.token_inputs(ids), ids, pos, cu)
        if supervised is not None:
            x = x.index_select(0, supervised)
        x = self.output_proj(self.norm(x.float()).bfloat16())
        return F.linear(x, self.classifier_weight().bfloat16()).float()


def configure_wide_qb(model):
    """Change just the column selector, preserving the optimizer and transport."""
    for block in model.blocks:
        router = block.router
        router.config = replace(router.config, qb_backend="native_warp_wide")
        router._refresh_selection_spec()


def configure_sequence_transport(model, length=LENGTH):
    """Use the same two routing scopes in training, validation and diagnostics."""
    from rtx._routing_sequence import group_size

    if length != LENGTH:
        raise ValueError("Sequence transport requires the encoder's fixed length")
    group = group_size(length, E, K)
    if TOKENS % (group * length):
        raise ValueError("Validation window must contain full assignment groups")
    for block in model.blocks:
        block.sequence_transport = True
        block.router.config = replace(
            block.router.config,
            packed_row_backend="warp",
            packed_repair_backend="split_warp",
        )
        block.router._refresh_selection_spec()
    return group


def fingerprint(tensors):
    h = hashlib.sha256()
    digest(h, (t.detach().cpu() for t in tensors))
    return h.hexdigest()


@torch.no_grad()
def diagnostics(model, ids, previous):
    # Separate fixed batch. The eager probe does not participate in the loss.
    from rtx._nvfp4_moe import _gate
    from rtx.fp4 import _outer_tensor_scale

    stats = {}
    ids = ids.cuda()
    x = model.token_inputs(ids)
    tables = model.attention_inputs(ids)
    for i, b in enumerate(model.blocks):
        z = b.mid(b.attention(x, *tables).float()).bfloat16()
        route = b.route(z)
        slots = route.inverse
        choices = slots // route.expert_ids.size(1)
        weights = route.route_weights.flatten()[slots]
        gu = b.gu.view(E, 2 * H, D)
        if b.precision == "bf16":
            pre = torch.bmm(z[route.expert_ids], gu.mT)
        elif b.precision == "mxfp8":
            # Inspect the actual BF16 preactivations retained by the training path.
            with torch.enable_grad():
                y = rtx.mxfp8_routed_experts(
                    z.requires_grad_(), gu, b.down.view(E, D, H), route, config=b.cfg
                )
                pre = y.grad_fn.saved_tensors[8].detach()
                assert (
                    pre.shape == (ids.numel() * K, 2 * H)
                    and pre.dtype == torch.bfloat16
                )
                del y
        else:
            # The optimizer already reduced each 128-element weight block.
            peak = getattr(b, "gu_peaks", gu)
            if hasattr(b, "nvfp4_outer"):
                factors = b.nvfp4_outer[:2]
                block_max = z.view(-1, 16).abs().amax(1).float()
                stats[f"layer{i}/x_above_range"] = (
                    (block_max > 2688 * factors[0]).float().sum()
                )
                stats[f"layer{i}/x_below_floor"] = (
                    (block_max < (6 / 64) * factors[0]).float().mean()
                )
            else:
                factors = torch.cat(
                    [_outer_tensor_scale(t, "power2") for t in (z, peak)]
                )
            pre = _gate(z, gu, route.expert_ids, slots, factors, "amax")
        g, u = pre.float().chunk(2, -1)
        prod = (
            F.silu(g) * u
            if b.activation == "silu"
            else (4 * (g / 4).tanh() * g.sigmoid()) * (25 * (u / 25).tanh())
        )

        def rms(t):
            return torch.linalg.vector_norm(t, dtype=torch.float32) / math.sqrt(
                t.numel()
            )

        metrics = {
            "router_entropy": -(weights * weights.clamp_min(1e-20).log()).sum(1).mean(),
            "router_top1": weights.max(1).values.mean(),
            "router_weight_rms": rms(b.router.projection_weight),
            "gate_rms": rms(g),
            "up_rms": rms(u),
            "gate_above_4": (g.abs() > 4).float().mean(),
            "up_above_25": (u.abs() > 25).float().mean(),
            "product_rms": rms(prod),
            "product_max": prod.abs().amax(),
            "product_zero": (prod.bfloat16() == 0).float().mean(),
            "residual_rms": rms(x),
            "gu_weight_rms": rms(b.gu),
            "down_weight_rms": rms(b.down),
        }
        if i in previous:
            metrics["route_retention"] = (
                (choices[:, :, None] == previous[i][:, None, :]).any(-1).float().mean()
            )
        previous[i] = choices
        stats.update({f"layer{i}/{name}": val for name, val in metrics.items()})
        del pre, g, u, prod
        x = b(x, *tables)
    return dict(zip(stats, torch.stack(list(stats.values())).tolist(), strict=True))


def join_windows(*windows):
    """One routing pool, preserving each window's segment and position resets."""
    if len(windows) == 1:
        return windows[0]
    ids, labels, pos, cu = zip(*windows, strict=True)
    boundaries = [cu[0]]
    offset = ids[0].numel()
    for tokens, ends in zip(ids[1:], cu[1:], strict=True):
        boundaries.append(ends[1:] + offset)
        offset += tokens.numel()
    return torch.cat(ids), torch.cat(labels), torch.cat(pos), torch.cat(boundaries)


def validation_replay(model, example):
    """Keep a separate forward graph so validation never binds optimizer gradients."""
    buf = tuple(t.cuda() for t in example)

    def forward():
        ids, labels, pos, cu = buf
        # Preserve the training forward dispatch, including quantization.
        logits = model(ids, pos, cu).detach()
        return F.cross_entropy(logits, labels), (logits.argmax(-1) == labels).sum()

    for _ in range(2):
        reference = forward()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        result = forward()
    graph.replay()
    torch.testing.assert_close(result, reference)

    def replay(batch):
        for dst, src in zip(buf, batch, strict=True):
            dst.copy_(src, non_blocking=True)
        graph.replay()
        return result

    return replay


def run(args):
    archive = getattr(args, "checkpoint_archive", None)
    with CheckpointWriter(
        args.out / args.arm,
        background=getattr(args, "async_checkpoint", False) or archive is not None,
        retain=getattr(args, "keep_eval_checkpoints", False),
        archive=archive / args.arm if archive is not None else None,
        max_pending=getattr(args, "archive_max_pending", 16),
    ) as writer:
        return _run(args, writer)


def _run(args, writer):
    started = time.monotonic()
    windows_per_update = getattr(args, "windows_per_update", 1)
    if windows_per_update not in (1, 2, 4):
        raise ValueError("Expected one, two or four windows per update")
    train_tokens = TOKENS * windows_per_update
    trim_warmup = getattr(args, "trim_warmup", False)
    torch.manual_seed(args.seed)
    path = args.out / args.arm
    path.mkdir(parents=True, exist_ok=False)
    act = "situ" if args.arm == "situ" else "silu"
    precision = FORMATS[args.arm]
    data = np.load(args.corpus, mmap_mode="r")
    if data.dtype != np.uint16:
        raise ValueError("Expected uint16 FineWeb")
    offsets, validation = windows(
        data,
        args.steps * windows_per_update,
        args.val_batches,
        args.seed,
        tokens=TOKENS,
    )

    def batch(start, rate, seed, evaluation=False):
        ids, labels, pos, cu = examples(
            data[start : start + TOKENS],
            LENGTH,
            mlm=True,
            seed=seed,
            rate=rate,
            evaluation=evaluation,
        )
        return ids, labels, pos, cu[: 1 + TOKENS // LENGTH]

    valid = [batch(o, 0.15, 901 + i, True) for i, o in enumerate(validation)]
    targets = [(v[1] != IGNORE).sum().item() for v in valid]
    residual_k = getattr(args, "residual_k", None)
    moe_group64_k = getattr(args, "moe_group64_k", None)
    if (residual_k is not None or moe_group64_k is not None) and getattr(args, "combine_norm", False):
        raise ValueError("Branch damping cannot be combined with --combine-norm")
    interface = getattr(args, "interface_study", None)
    study = interface or getattr(args, "optimizer_study", None)
    interfaces = study in ("D", "E", "F", "G", "H", "I")
    if interface:
        from benchmarks.sparse_interfaces import ARMS, HEAD_ROWS, probe as interface_probe, supervised_batch

        if windows_per_update != 4 or getattr(args, "randomized_groups", None):
            raise ValueError("Use four windows with fixed routing for interface studies")
    model = Encoder(act, precision, attention=getattr(args, "attention", "bf16"),
                    residual_k=residual_k, moe_group64_k=moe_group64_k,
                    dense_interfaces=interfaces, interface_study=interface, interface_seed=args.seed).cuda()
    count = sum(p.numel() for p in model.parameters())
    cfg = {
        "arm": args.arm,
        "attention": model.attention_mode,
        "seed": args.seed,
        "steps": args.steps,
        "peak_lr": args.lr,
        "tokens": train_tokens,
        "length": LENGTH,
        "depth": DEPTH,
        "d": D,
        "h": H,
        "experts": E,
        "top_k": K,
        "parameters": count,
        "active": count - (E - K) * DEPTH * 3 * D * H,
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "device": os.getenv("CUDA_VISIBLE_DEVICES"),
        "initial": fingerprint(model.parameters()),
        "validation": fingerprint(t for v in valid for t in v),
        "targets": sum(targets),
        "corpus_sha256": _sha256(args.corpus),
        "data_offsets": hashlib.sha256(
            np.asarray(offsets, dtype=np.int64).tobytes()
        ).hexdigest(),
        "router": "bf16_fp32",
        "gate_scale": "amax" if precision == "nvfp4" else None,
        "forward": precision,
        "backward": "bf16" if precision == "bf16" else "mxfp8",
        "optimizer": "AdamW fp32 masters beta=.9/.95 wd=.1 clip=1",
        "source": _sha256(Path(__file__)),
    }
    if windows_per_update > 1:
        cfg.update(windows_per_update=windows_per_update, validation_tokens=TOKENS)
    if writer.archive is not None:
        cfg["checkpoint_archive"] = str(writer.archive.resolve())
        cfg["archive_max_pending"] = writer.max_pending
    if writer.pool is not None:
        cfg["async_checkpoint"] = True
    qkv = getattr(args, "qkv", "bf16")
    warp_norm = getattr(args, "warp_norm", False)
    configure_qkv(model, qkv, warp_norm=warp_norm)
    if warp_norm:
        cfg["warp_norm"] = True
    if qkv != "bf16":
        cfg["qkv"] = qkv
    pack = getattr(args, "swiglu_pack", "separate")
    configure_swiglu_pack(model, pack)
    if pack != "separate":
        cfg["swiglu_pack"] = pack
    trainer_type = Trainer
    weight_pack = getattr(args, "weight_pack", "forward")
    rms_pack = getattr(args, "rms_pack", False)
    fast_backward = getattr(args, "fast_backward", False)
    bf16_residual_grad = getattr(args, "bf16_residual_grad", False)
    outer_scales = getattr(args, "outer_scales", "current")
    if (
        getattr(args, "execution", "reference") != "reference"
        or outer_scales != "current"
        or weight_pack != "forward"
        or rms_pack
        or fast_backward
        or bf16_residual_grad
    ):
        from benchmarks.sparse_update import configure_study

        trainer_type = configure_study(
            model,
            args.execution,
            outer_scales=outer_scales,
            weight_pack=weight_pack,
            rms_pack=rms_pack,
            fast_backward=fast_backward,
            bf16_residual_grad=bf16_residual_grad,
        )
        if rms_pack:
            cfg["rms_pack"] = True
        if bf16_residual_grad:
            cfg["bf16_residual_grad"] = True
        if fast_backward:
            cfg["fast_backward"] = True
        if weight_pack != "forward":
            cfg["weight_pack"] = weight_pack
        if outer_scales != "current":
            cfg["outer_scales"] = outer_scales
        cfg["execution"] = args.execution
        cfg["expert_moments"] = "bf16" if args.execution == "compact" else "fp32"
    if getattr(args, "inverse_pack", False):
        if windows_per_update not in (2, 4):
            raise ValueError("Inverse packing requires 2× or 4× windows")
        from benchmarks.sparse_qkv import enable
        enable(model)
        cfg["inverse_pack"] = True
    if residual_k is not None:
        cfg["residual_k"] = residual_k
    if moe_group64_k is not None:
        cfg["moe_group64_k"] = moe_group64_k
    if getattr(args, "combine_norm", False):
        if (not warp_norm or outer_scales != "hybrid" or windows_per_update not in (2, 4)
                or bf16_residual_grad or rms_pack):
            raise ValueError("Combine norm needs 2× or 4× hybrid warp norm with FP32 expert gradients")
        model.combine_norm = args.combine_norm
        cfg["combine_norm"] = args.combine_norm
    if getattr(args, "auto_wide_qb", False):
        configure_wide_qb(model)
        cfg["qb_backend"] = "native_warp_wide"
    randomized = getattr(args, "randomized_groups", None)
    if randomized or getattr(args, "sequence_transport", False):
        group = configure_sequence_transport(model)
        if randomized:
            from benchmarks.sparse_random_groups import PATTERNS, Schedule

            if windows_per_update != 4 or args.execution != "wide":
                raise ValueError("Randomized groups require four windows and wide execution")
            cfg.update(sinkhorn_tokens=LENGTH, assignment_patterns=PATTERNS,
                       grouping_seed=870000 + args.seed, validation_group=group,
                       randomized_groups=randomized)
        else:
            cfg.update(sinkhorn_tokens=LENGTH, assignment_sequences=group)
    if trim_warmup:
        cfg["trim_warmup"] = True
    comparison = getattr(args, "expert_optimizer", "adamw") != "adamw"
    if comparison or study:
        from benchmarks.sparse_muon_study import MatrixLog, configure

        trainer_type = configure(args, cfg)
        if study:
            cfg.update(optimizer_study=study, dense_interfaces=interfaces,
                       initial_shared=fingerprint(
                           p for name, p in model.named_parameters()
                           if not name.startswith(("input_proj.", "output_proj.", "untied"))
                       ) if interfaces or interface else cfg["initial"])
            if interface:
                incoming, outgoing, tied = ARMS[interface]
                cfg.update(interface_study=interface, input_interface=incoming,
                           output_interface=outgoing, tied_classifier=tied,
                           supervised_rows=HEAD_ROWS, interface_gemm="torch_bf16")
    windows_to_save = getattr(args, "capture_muon_windows", ())
    if windows_to_save:
        if args.expert_optimizer != "full_overlap" or any(
            end < 4 or end > args.steps for end in windows_to_save
        ):
            raise ValueError(
                "Capture requires full_overlap and complete four-step windows"
            )
        cfg["capture_muon_windows"] = list(windows_to_save)
    capture_steps = {end - j for end in windows_to_save for j in range(4)}
    _atomic_json(path / "config.json", cfg)
    print(cfg, flush=True)
    trainer = trainer_type(
        torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    )
    if windows_per_update > 1:
        evaluate = validation_replay(trainer.model, valid[0])
        # Keep 120 elements per thread in the cached column reduction.
        for layer in model.blocks:
            router = layer.router
            if router.config.flat_row_backend == "warp_cached":
                router.config = replace(
                    router.config,
                    flat_column_shards_forward=8 * windows_per_update,
                    flat_column_shards_backward=8 * windows_per_update,
                )
                router._refresh_selection_spec()
        example = join_windows(*([valid[0], valid[-1]] * (windows_per_update // 2)))
        if randomized:
            schedule = Schedule(model, args.seed, args.steps, wide=randomized == "wide")
            _atomic_json(path / "groups.json", schedule.entries)
        trainer.capture(supervised_batch(example) if interface else example, trim_warmup=trim_warmup)
        if randomized:
            schedule.check(trainer, example)
    else:
        trainer.capture(valid[0], trim_warmup=trim_warmup)
        evaluate = trainer.replay
    if capture_steps:
        # Separate graph-owned slots. Reuse the normalized lookahead before
        # the solver overwrites either of the ping-pong buffers.
        trainer.capture_inputs = [
            torch.empty_like(p).view(-1, 768 if i % 2 else 256, p.size(1))
            for i, (p, _, _) in enumerate(trainer.large)
        ]
    trainer.prepare_update()
    if getattr(trainer, "tuning_info", None):
        _atomic_json(path / "muon_tuning.json", trainer.tuning_info)
    trainer.reset_optimizer()
    if fingerprint(model.parameters()) != cfg["initial"]:
        raise RuntimeError("warmup changed model")
    if comparison or study:
        trainer.check_peaks()
        matrix_log = MatrixLog(model, trainer, path)
    if trim_warmup:
        torch.cuda.empty_cache()
    _atomic_json(
        path / "startup.json",
        {
            "seconds": time.monotonic() - started,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "reserved": torch.cuda.memory_reserved(),
            "free": torch.cuda.mem_get_info()[0],
            "allocation_retries": torch.cuda.memory_stats()["num_alloc_retries"],
        },
    )
    torch.cuda.reset_peak_memory_stats()
    stream = hashlib.sha256()
    prev = {}
    best = math.inf
    log = (path / "metrics.jsonl").open("x", buffering=1)

    def emit(row):
        line = json.dumps(row, allow_nan=False)
        print(
            {k: v for k, v in row.items() if not k.startswith(("layer", "experts/", "interface/singular"))},
            flush=True,
        )
        log.write(line + "\n")

    def validate(step):
        nonlocal best
        extra = {}
        if comparison or study:
            # Record the last training gradients before any validation replay.
            trainer.check_peaks()
            extra = matrix_log.write(step)
        if trim_warmup:
            torch.cuda.empty_cache()
        values = (
            torch.stack([torch.stack(evaluate(v)) for v in valid]).cpu().numpy()
        )
        bits = float(values[:, 0] @ np.array(targets) / sum(targets) / math.log(2))
        acc = float(values[:, 1].sum() / sum(targets))
        probe = diagnostics(model, valid[0][0], prev)
        if interface:
            probe.update(interface_probe(model, valid[0]))
        if outer_scales == "hybrid":
            trainer.outer.check()
            if any(v for k, v in probe.items() if k.endswith("/x_above_range")):
                raise FloatingPointError(
                    "RMSNorm output exceeded the NVFP4 scale bound"
                )
            probe["outer/range_violations"] = 0
            probe["outer/max_x_scale"] = trainer.outer.scales[:, 0].max().item()
        emit(
            {
                "step": step,
                "tokens": step * train_tokens,
                "stream": stream.hexdigest(),
                "val/bits": bits,
                "val/accuracy": acc,
                "val/loss": bits * math.log(2),
                **extra,
                **probe,
            }
        )
        improved = step and bits < best
        save = step and (step % args.save_every == 0 or step == args.steps)
        if improved or save:
            weights = model.state_dict()
        best_state = latest = None
        if improved:
            best = bits
            best_state = {"model": weights, "config": cfg, "step": step, "bits": bits}
        if save:
            latest = {
                "model": weights,
                "config": cfg,
                "step": step,
                "master": trainer.master,
                "optimizer": trainer.opt.state_dict(),
                **(
                    {
                        "expert_optimizer": trainer.expert_state_dict() if comparison else {"layout": "adamw"},
                        "master_names": [
                            name for name, _ in model.named_parameters()
                        ],
                        "rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(),
                        "lr": lr,
                        "val_bits": bits,
                        "val_accuracy": acc,
                    }
                    if comparison or study
                    else {}
                ),
                "stream": stream.hexdigest(),
                "best": best,
            }
        writer.submit(best_state, latest)
        return bits, acc

    validate(0)
    train = time.monotonic()
    t0 = train
    history = []
    elapsed = 0
    for i in range(1, args.steps + 1):
        lr, rate = step_policy(i, args.steps, args.lr)
        j = (i - 1) * windows_per_update
        draws = []
        for index in range(j, j + windows_per_update):
            window = batch(offsets[index], rate, args.seed + index + 1)
            digest(stream, window)
            draws.append(window)
        draw = join_windows(*draws)
        n = int((draw[1] != IGNORE).sum())
        trainer.lr.fill_(lr)
        if randomized:
            schedule.step(i)
        loss, hit = trainer.replay(supervised_batch(draw) if interface else draw)
        if study and (i % args.eval_every == 0 or i == args.steps):
            matrix_log.before_update()
        if comparison:
            trainer.optimizer_step(lr)
            if i in capture_steps:
                _atomic_torch_save(
                    path / "lookaheads" / f"{i}.pt",
                    (i, lr, [x.cpu() for x in trainer.capture_inputs]),
                )
        else:
            trainer.update_graph.replay()
        loss, norm, hit = torch.stack([loss, trainer.norm, hit]).tolist()
        if not math.isfinite(loss + norm):
            raise FloatingPointError((i, loss, norm))
        history.append((loss, norm, hit, n))
        check = i % args.eval_every == 0 or i == args.steps
        if i % args.log_every == 0 or check or i == 1:
            dt = time.monotonic() - t0
            elapsed += dt
            a = np.array(history)
            t = sum(a[:, 3])
            mean = float(a[:, 0] @ a[:, 3] / t)
            row = {
                "step": i,
                "tokens": i * train_tokens,
                "train/loss": mean,
                "train/bits": mean / math.log(2),
                "train/accuracy": float(sum(a[:, 2]) / t),
                "train/mask": rate,
                "train/lr": lr,
                "train/grad_norm": float(a[:, 1].mean()),
                "train/grad_max": float(a[:, 1].max()),
                "train/clip_fraction": float((a[:, 1] > 1).mean()),
                "speed/tok_s": train_tokens * len(a) / dt,
                "speed/step_ms": dt * 1000 / len(a),
                "speed/train_s": elapsed,
                "memory/allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "memory/reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            if check:
                for j, b in enumerate(model.blocks):
                    for label, p in (
                        ("gate", b.gu),
                        ("down", b.down),
                        ("router", b.router.projection_weight),
                        ("attention", b.qkv.weight),
                    ):
                        row[f"layer{j}/{label}_grad_rms"] = float(
                            torch.linalg.vector_norm(p.grad, dtype=torch.float32)
                            / math.sqrt(p.numel())
                        )
            emit(row)
            history.clear()
            if check:
                bits, acc = validate(i)
            t0 = time.monotonic()
    log.close()
    writer.flush()
    _atomic_json(
        path / "done.json",
        {
            "steps": i,
            "stream": stream.hexdigest(),
            "best": best,
            "bits": bits,
            "accuracy": acc,
            "train_seconds": elapsed,
            "wall_seconds": time.monotonic() - train,
            "peak_allocated": torch.cuda.max_memory_allocated(),
            "peak_reserved": torch.cuda.max_memory_reserved(),
            "allocation_retries": torch.cuda.memory_stats()["num_alloc_retries"],
        },
    )


def resolve_execution(args):
    """Keep explicit control arms intact, including the narrow reference."""
    args.auto_wide_qb = False
    if args.execution is None:
        if args.outer_scales == "hybrid" or args.expert_optimizer != "adamw":
            # These recipes already require wide execution or explicit compact.
            args.execution = "wide"
        else:
            args.execution = "reference"
            args.auto_wide_qb = args.windows_per_update > 1 or args.sequence_transport


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("arm", choices=list(FORMATS))
    p.add_argument(
        "--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy")
    )
    p.add_argument(
        "--execution",
        choices=("reference", "columns", "wide", "compact"),
        help="Default to wide for hybrid scales or expert optimizer studies. "
        "Otherwise keep the reference optimizer and use wide QB for multiple "
        "windows or sequence transport. Explicit reference keeps narrow QB.",
    )
    p.add_argument(
        "--outer-scales",
        choices=("current", "hybrid"),
        default="current",
        help="Hybrid uses RMSNorm bounds and update-time weight scales with NVFP4 wide/compact",
    )
    p.add_argument("--weight-pack", choices=("forward", "writeback"), default="forward")
    p.add_argument(
        "--swiglu-pack",
        choices=SWIGLU_PACKS,
        default="separate",
        help="H256 SwiGLU product policy. recompute rebuilds the BF16 product during backward",
    )
    p.add_argument("--rms-pack", action="store_true")
    p.add_argument("--fast-backward", action="store_true")
    p.add_argument(
        "--bf16-residual-grad",
        action="store_true",
        help="Round residual gradients to BF16 at the expert boundary with --fast-backward",
    )
    p.add_argument("--warp-norm", action="store_true")
    p.add_argument("--inverse-pack", action="store_true",
                   help="Pack QKV gradients directly during inverse RoPE for the vector QKV study")
    damping = p.add_mutually_exclusive_group()
    damping.add_argument("--moe-group64-k", type=float, choices=(0.0, 0.5, 1.0, 2.0),
                         help="Dampen only the combined MoE update per token and 64 channels")
    damping.add_argument("--residual-k", type=float, choices=(0.0, 0.5, 1.0, 2.0),
                   help="Dampen attention and MoE branches before addition. Zero is the unfused control.")
    combine = p.add_mutually_exclusive_group()
    combine.add_argument("--ordered-combine-norm", dest="combine_norm", action="store_const",
                         const="ordered", default=False, help="Use the D768 compiled reduction order")
    combine.add_argument("--combine-norm", action="store_true",
                   help="Fuse expert combine, residual and next RMSNorm in 2×/4× hybrid training")
    p.add_argument("--qkv", choices=QKV_MODES, default="bf16")
    p.add_argument("--attention", choices=("bf16", "mxfp8"), default="bf16")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument(
        "--sequence-transport", action="store_true",
        help="Per-sequence Sinkhorn with QB and repair over minimal whole-sequence groups",
    )
    p.add_argument(
        "--randomized-groups", choices=("wide", "reference"),
        help="Randomize hard group sizes for 4× sequence training. Both modes use the same partitions.",
    )
    p.add_argument(
        "--windows-per-update",
        type=int,
        choices=(1, 2, 4),
        default=1,
        help="Train on 1, 2 or 4 windows of 7,680 tokens per optimizer update",
    )
    p.add_argument(
        "--trim-warmup",
        action="store_true",
        help="Release unused eager buffers before capture and before training",
    )
    p.add_argument("--seed", type=int, default=841)
    p.add_argument("--interface-study", choices=list("CEFGHIJ"),
                   help="Matched residual Muon study with BF16 boundary projections")
    p.add_argument(
        "--optimizer-study", choices=list("ABCDE"),
        help="A/D AdamW, B expert Muon, C/E expert and Q/K/V/O Muon. "
             "D/E add two identity-initialized AdamW projections.",
    )
    p.add_argument(
        "--expert-optimizer",
        choices=(
            "adamw",
            "dion3",
            "torch",
            "dion3x2",
            "full",
            "gram",
            "full_sym",
            "full_pair",
            "full_overlap",
            "full_split",
            "full_three",
            "full_four",
            "delayed_three",
            "delayed_four",
            "full_pair_overlap",
            "gram_sym",
        ),
        default=None,
    )
    p.add_argument(
        "--torch-muon-streams",
        type=int,
        default=0,
        help="Concurrent stock Newton-Schulz solves, 0 runs stock Muon.step",
    )
    p.add_argument(
        "--capture-muon-windows",
        type=int,
        nargs="+",
        default=(),
        metavar="END",
        help="Save four normalized full_overlap inputs ending at each END. Adds 540 MiB per saved step and changes timing.",
    )
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument(
        "--async-checkpoint",
        action="store_true",
        help="Stage one immutable CPU snapshot and overlap disk I/O with training",
    )
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument(
        "--checkpoint-archive", type=Path,
        help="Write to the SSD output directory and move retained steps to this HDD root in a separate process",
    )
    p.add_argument(
        "--archive-max-pending", type=int, default=16,
        help="Maximum unarchived step files per run on SSD (default 16)",
    )
    p.add_argument(
        "--keep-eval-checkpoints",
        action="store_true",
        help="Retain each saved update for swappable QKV evaluation",
    )
    p.add_argument("--val-batches", type=int, default=32)
    args = p.parse_args()
    if args.interface_study:
        if args.optimizer_study or args.expert_optimizer not in (None, "full_split"):
            p.error("Interface studies require residual Muon without --optimizer-study")
        args.expert_optimizer = "full_split"
    if args.optimizer_study:
        expected = "adamw" if args.optimizer_study in "AD" else "full_split"
        if args.expert_optimizer not in (None, expected):
            p.error("Conflicting optimizer study and expert optimizer")
        args.expert_optimizer = expected
    elif args.expert_optimizer is None:
        args.expert_optimizer = "adamw"
    resolve_execution(args)
    if args.checkpoint_archive and not args.keep_eval_checkpoints:
        p.error("--checkpoint-archive requires --keep-eval-checkpoints")
    if args.archive_max_pending < 1:
        p.error("--archive-max-pending must be positive")
    if args.torch_muon_streams and (
        args.expert_optimizer != "torch" or not 1 <= args.torch_muon_streams <= 32
    ):
        p.error(
            "--torch-muon-streams requires --expert-optimizer torch and 1 to 32 streams"
        )
    if args.expert_optimizer != "adamw" or args.optimizer_study:
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_fp16_accumulation = False
    if (
        min(
            args.steps,
            args.log_every,
            args.eval_every,
            args.save_every,
            args.val_batches,
            args.lr,
        )
        <= 0
    ):
        p.error("positive sizes required")
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        torch._dynamo.config.patch(recompile_limit=24),
    ):
        run(args)
