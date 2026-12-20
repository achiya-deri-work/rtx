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


def configure_swiglu_pack(model, policy):
    if policy not in ("separate", "power2", "exact"):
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


class Block(nn.Module):
    def __init__(self, activation, precision="nvfp4", *, attention="bf16"):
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
        self.qkv_mode = "bf16"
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
                quota_cache_items=8,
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

    def attention(self, x, sin, cos, cu=None, *, add_residual=True, normalized=None):
        if self.mx_attention:
            z = self.pre(x.float()).bfloat16() if normalized is None else normalized
            if self.qkv_mode != "bf16":
                from rtx._mxfp8_cute_projected import projected_cute

                # Same native projected attention schedule as the combined BF16
                # control. Keep the single QKV parameter visible to AdamW.
                qkv = rtx.mxfp8_linear(
                    z, self.qkv.weight, autotune="off", **self.qkv_options
                )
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
                    (0, True, False),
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
        update = self.out(a.transpose(1, 2).reshape(TOKENS, D))
        return x + update if add_residual else update

    def forward(self, x, sin, cos, cu=None, *, defer=False, branch=None):
        packed_input = None
        if defer:
            from rtx._rms_residual import residual_norm

            if self.rms_pack or self.bf16_residual_grad:
                raise ValueError(
                    "Warp norm needs ordinary FP32 expert gradients and separate packing"
                )
            z, x = residual_norm(x, branch, self.pre)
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
        route = self.router(z)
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
            )
        else:
            y = rtx.nvfp4_routed_experts(z, gu, down, route, activation=self.activation)
        return (x, y) if defer else x + y.bfloat16()


class Encoder(nn.Module):
    def __init__(self, activation, precision="nvfp4", *, attention="bf16"):
        super().__init__()
        self.embed = nn.Embedding(MASK + 1, D)
        nn.init.trunc_normal_(self.embed.weight, std=0.02, a=-0.04, b=0.04)
        phase = torch.outer(torch.arange(LENGTH), 10000.0 ** (-torch.arange(32) / 32))
        self.register_buffer("sin", phase.sin())
        self.register_buffer("cos", phase.cos())
        self.warp_norm = False
        self.attention_mode = attention
        self.blocks = nn.ModuleList(
            Block(activation, precision, attention=attention) for _ in range(DEPTH)
        )
        self.norm = nn.RMSNorm(D, eps=1e-5)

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

    def forward(self, ids, pos, cu):
        x = self.embed(ids).bfloat16()
        tables = self.attention_inputs(ids, pos, cu)
        if self.warp_norm:
            # The next norm owns both residual inputs. Its backward returns
            # the unrounded FP32 gradient to the expert and BF16 to the skip.
            branch = None
            for layer in self.blocks:
                x, branch = layer(x, *tables, defer=True, branch=branch)
            x = x + branch.bfloat16()
        else:
            for layer in self.blocks:
                x = layer(x, *tables)
        return F.linear(
            self.norm(x.float()).bfloat16(), self.embed.weight[:MASK].bfloat16()
        ).float()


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
    x = model.embed(ids).bfloat16()
    tables = model.attention_inputs(ids)
    for i, b in enumerate(model.blocks):
        z = b.mid(b.attention(x, *tables).float()).bfloat16()
        route = b.router(z)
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
                assert pre.shape == (TOKENS * K, 2 * H) and pre.dtype == torch.bfloat16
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


def run(args):
    started = time.monotonic()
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
        data, args.steps, args.val_batches, args.seed, tokens=TOKENS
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
    model = Encoder(act, precision, attention=getattr(args, "attention", "bf16")).cuda()
    count = sum(p.numel() for p in model.parameters())
    cfg = {
        "arm": args.arm,
        "attention": model.attention_mode,
        "seed": args.seed,
        "steps": args.steps,
        "peak_lr": args.lr,
        "tokens": TOKENS,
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
    if trim_warmup:
        cfg["trim_warmup"] = True
    _atomic_json(path / "config.json", cfg)
    print(cfg, flush=True)
    trainer = trainer_type(
        torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
    )
    trainer.capture(valid[0], trim_warmup=trim_warmup)
    trainer.prepare_update()
    trainer.reset_optimizer()
    if fingerprint(model.parameters()) != cfg["initial"]:
        raise RuntimeError("warmup changed model")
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
        print({k: v for k, v in row.items() if not k.startswith("layer")}, flush=True)
        log.write(line + "\n")

    def validate(step):
        nonlocal best
        if trim_warmup:
            torch.cuda.empty_cache()
        values = (
            torch.stack([torch.stack(trainer.replay(v)) for v in valid]).cpu().numpy()
        )
        bits = float(values[:, 0] @ np.array(targets) / sum(targets) / math.log(2))
        acc = float(values[:, 1].sum() / sum(targets))
        probe = diagnostics(model, valid[0][0], prev)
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
                "tokens": step * TOKENS,
                "stream": stream.hexdigest(),
                "val/bits": bits,
                "val/accuracy": acc,
                "val/loss": bits * math.log(2),
                **probe,
            }
        )
        if step and bits < best:
            best = bits
            _atomic_torch_save(
                path / "best.pt",
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "step": step,
                    "bits": bits,
                },
            )
        if step and (step % args.save_every == 0 or step == args.steps):
            _atomic_torch_save(
                path / "latest.pt",
                {
                    "model": model.state_dict(),
                    "config": cfg,
                    "step": step,
                    "master": trainer.master,
                    "optimizer": trainer.opt.state_dict(),
                    "stream": stream.hexdigest(),
                    "best": best,
                },
            )
            if getattr(args, "keep_eval_checkpoints", False):
                # The next atomic replacement of latest.pt leaves this inode intact.
                os.link(path / "latest.pt", path / f"step-{step}.pt")
        return bits, acc

    validate(0)
    train = time.monotonic()
    t0 = train
    history = []
    elapsed = 0
    for i, start in enumerate(offsets, 1):
        lr, rate = step_policy(i, args.steps, args.lr)
        draw = batch(start, rate, args.seed + i)
        digest(stream, draw)
        n = int((draw[1] != IGNORE).sum())
        trainer.lr.fill_(lr)
        loss, hit = trainer.replay(draw)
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
                "tokens": i * TOKENS,
                "train/loss": mean,
                "train/bits": mean / math.log(2),
                "train/accuracy": float(sum(a[:, 2]) / t),
                "train/mask": rate,
                "train/lr": lr,
                "train/grad_norm": float(a[:, 1].mean()),
                "train/grad_max": float(a[:, 1].max()),
                "train/clip_fraction": float((a[:, 1] > 1).mean()),
                "speed/tok_s": TOKENS * len(a) / dt,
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
        default="reference",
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
        choices=("separate", "power2", "exact"),
        default="separate",
        help="Fused H256 SwiGLU with per-row NVFP4 outer factors",
    )
    p.add_argument("--rms-pack", action="store_true")
    p.add_argument("--fast-backward", action="store_true")
    p.add_argument(
        "--bf16-residual-grad",
        action="store_true",
        help="Round residual gradients to BF16 at the expert boundary with --fast-backward",
    )
    p.add_argument("--warp-norm", action="store_true")
    p.add_argument("--qkv", choices=QKV_MODES, default="bf16")
    p.add_argument("--attention", choices=("bf16", "mxfp8"), default="bf16")
    p.add_argument("--steps", type=int, default=12000)
    p.add_argument(
        "--trim-warmup",
        action="store_true",
        help="Release unused eager buffers before capture and before training",
    )
    p.add_argument("--seed", type=int, default=841)
    p.add_argument("--lr", type=float, default=0.00035)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-every", type=int, default=3000)
    p.add_argument(
        "--keep-eval-checkpoints",
        action="store_true",
        help="Retain each saved update for swappable QKV evaluation",
    )
    p.add_argument("--val-batches", type=int, default=32)
    args = p.parse_args()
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
