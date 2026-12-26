"""H128 publication inside matched compiled TinyStories training updates."""

import argparse
import itertools
import json
import math
import time
from dataclasses import replace
from pathlib import Path
from statistics import median

import torch
from torch import nn

from rtx.experimental_direct_projection import direct_projection
from rtx.experimental_situ_eden import situ_eden
from rtx.experimental_situ_moe import SHARED_SCHEDULE
from rtx.experimental_situ_step import published_situ_experts
from rtx.kernels.expert_adamw import ExpertAdamW
from rtx.kernels.expert_muon import FullMomentum, FullPublish
from rtx.kernels.mxfp8_saved import launch
from rtx.models import DecoderConfig, DecoderOnlyTransformer

from .compare_situ_backward import ORDERS
from .compare_situ_publish import summaries
from .compare_situ_step import dynamic
from .eden_matrix import make_ids
from .eden_sparse import SparseSiTU
from .g2detr_grouped_muon import _batched_zeropower
from .muon_projection_replay import Replay
from .train_dense_situ import digest
from .train_eden_projection import Projection

ROOT = Path("docs/nvfp4_goal/published_grid")


class Bank(SparseSiTU):
    def __init__(self, source, arm, record):
        count, capacity, k, _, hidden = record["shape"]
        super().__init__(
            source,
            "mx" if arm == "mx" else "fixed",
            count=count,
            hidden=hidden,
            shared=512,
            tokens=count * capacity // k,
            top_k=k,
            plan=record["nv"],
            mx_variant=2,
        )
        self.publish = arm == "publish"
        self.graph_cast = False
        self.share_input = None
        self.shared_early_quarters = 4
        self.reverse = count == 128
        self.shared_schedule = SHARED_SCHEDULE
        if self.publish:
            gu, down = summaries((self.gate_up, self.down))
            self.register_buffer("gu_peak", gu, persistent=False)
            self.register_buffer("down_peak", down, persistent=False)

    def forward(self, x):
        if self.mode in ("mx", "bf16"):
            return super().forward(x)
        z = x.flatten(0, 1)
        route = self.route(z)
        if self.publish and self.share_input:
            from rtx.experimental_situ_step import _published_banks

            return _published_banks(
                z,
                self.gate_up,
                self.down,
                route,
                (self.gu_peak, self.down_peak),
                self.shared_gate_up,
                self.shared_down,
                schedule=self.plan,
                shared_schedule=self.shared_schedule,
                reverse=self.reverse,
                graph_cast=self.graph_cast,
                share_codes=self.share_input == "codes",
                early_quarters=self.shared_early_quarters,
            ).view_as(x)
        if self.publish:
            y = published_situ_experts(
                z,
                self.gate_up,
                self.down,
                route,
                (self.gu_peak, self.down_peak),
                schedule=self.plan,
                reverse=self.reverse,
                graph_cast=self.graph_cast,
                **getattr(self, "preparation", {}),
            )
        else:
            y = dynamic("nv", self.plan, z, self.gate_up, self.down, route)
        shared = situ_eden(
            z,
            self.shared_gate_up,
            self.shared_down,
            schedule=self.shared_schedule,
            rotation_size=16,
        )
        return (y + shared.float()).bfloat16().view_as(x)


class Direct(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.weight = layer.weight
        self.plan = ("k256", "k256", "64x128", "serial")

    def forward(self, x):
        f, dx, dw, order = self.plan
        if getattr(self, "neighbor_scales", False):
            from .situ_neighbors import OutputProjection

            y = OutputProjection.apply(
                x.contiguous().flatten(0, 1), self.weight, False, f, dx, dw, order
            )
            return y.view_as(x)
        return direct_projection(
            x.contiguous(), self.weight, fwd=f, dx=dx, dw=dw, parallel=order
        )


@torch.no_grad()
def build(a, arm):
    torch.manual_seed(a.seed)
    # The router-only pair uses published maxima in both arms.
    wide = bool(getattr(a, "wide", False)) or (
        getattr(a, "control", None) == "original" and arm == "publish"
    )
    share_input = getattr(a, "share_input", None) if arm == "publish" else None
    if arm == "original":
        arm = "publish"
    projection_arm = getattr(a, "masked_projection_arm", arm)
    if getattr(a, "expert_record", None) is not None:
        record = {
            "shape": list(a.expert_record["shape"]),
            "nv": dict(a.expert_record["nv"]),
        }
    else:
        record = json.loads((ROOT / f"reg{a.experts}0.json").read_text())
    if getattr(a, "scale_pool", False):
        count, _, k, _, _ = record["shape"]
        rows, rem = divmod(a.batch * a.seq * k, count)
        if rem or rows % 128:
            raise ValueError("Expected exact H128 expert tiles")
        record["shape"][1] = rows
        if getattr(a, "down_panel", None):
            record["nv"]["down_panel"] = a.down_panel
        if getattr(a, "dx_panel", None) is not None:
            record["nv"]["dx_panel"] = a.dx_panel
        if getattr(a, "token_stripe", False):
            record["nv"]["dy_tile"] = "64x64x128_stripe64"
        if getattr(a, "half_panel", False):
            record["nv"].update(wide_down=False, dx_k128=False, half_panel=True)
    if arm == "publish" and getattr(a, "bank_plan", None):
        record["nv"] = a.bank_plan
    _, _, _, width, _ = record["shape"]
    cfg = DecoderConfig(
        vocab_size=258 if getattr(a, "masked_bytes", False) else 257,
        max_seq_len=a.seq,
        num_layers=a.depth,
        hidden_size=width,
        intermediate_size=512,
        num_attention_heads=width // 64,
        mlp_activation="situ",
        post_sublayer_norm=False,
    )
    model = DecoderOnlyTransformer(cfg, device="cuda")

    def init(weight, std):
        tmp = torch.empty_like(weight, dtype=torch.float32)
        weight.copy_(nn.init.trunc_normal_(tmp, std=std, a=-2 * std, b=2 * std))

    init(model.embed_tokens.weight, 0.02)
    for layer in model.layers:
        layer.mlp.residual_initializer_range = 0.02 / math.sqrt(2 * a.depth)
        layer.mlp = Bank(layer.mlp, arm, record)
        if arm == "publish" and getattr(a, "preparation", None):
            layer.mlp.reverse = a.preparation["reverse"]
            layer.mlp.preparation = {
                k: v for k, v in a.preparation.items() if k != "reverse"
            }
        if arm == "mx" and getattr(a, "mx_routed", None) is not None:
            layer.mlp.cfg = a.mx_routed
        layer.mlp.graph_cast = getattr(a, "graph_cast", False)
        layer.mlp.share_input = share_input
        layer.mlp.shared_early_quarters = getattr(a, "shared_early_quarters", 4)
        if getattr(a, "bf16_router", False):
            # Keep the expert dot, Sinkhorn and quota policy at their
            # original precision. Only the latent projection changes.
            layer.mlp.router.affinity_precision = "bf16_fp32"
            if not wide:
                layer.mlp.router._refresh_selection_spec()
        if wide:
            router = layer.mlp.router
            router.config = replace(
                router.config,
                qb_backend=getattr(a, "qb_backend", "native_warp_wide"),
                flat_row_backend=getattr(a, "flat_row_backend", "warp_cached"),
            )
            router._refresh_selection_spec()
        att = layer.self_attn
        assert (
            att.qk_norm is not None
            and att.rope.cos.dtype == att.rope.sin.dtype == torch.float32
        )
        for name, std in (
            ("qkv_proj", 0.02),
            ("out_proj", 0.02 / math.sqrt(2 * a.depth)),
        ):
            linear = getattr(att, name)
            init(linear.weight, std)
            setattr(
                att,
                name,
                Projection(linear, "mx", True, tokens=a.batch * a.seq)
                if projection_arm == "mx"
                else Direct(linear),
            )
    if getattr(a, "front", None):
        from .situ_h128_front import install

        install(model, a.front)
    if getattr(a, "masked_bytes", False):
        if (
            a.front != "paired"
            or getattr(a, "prenorm", None)
            or (
                getattr(a, "paired_core", None)
                and (
                    a.core != "packed"
                    or a.attention_plan is not None
                    or not a.rotary_panels
                )
            )
        ):
            raise ValueError("Masked byte study requires paired SDPA")
        for layer in model.layers:
            layer.self_attn.causal = False
            if getattr(a, "sample_sinkhorn", True):
                layer.mlp.sinkhorn_length = a.seq
                router = layer.mlp.router
                router.config = replace(router.config, packed_row_backend="warp")
                router._refresh_selection_spec()
        if getattr(a, "ordered_embedding", False):
            from .masked_embedding import install as install_lookup

            install_lookup(model)
        if getattr(a, "stabilization", "rms") != "rms":
            from .masked_stabilization import install_variant

            a.base_init = digest(model.parameters())
            install_variant(model, a.stabilization)
    if getattr(a, "tuning", None):
        from .situ_h128_front import apply_schedule

        apply_schedule(
            model, arm, a.tuning, a.batch * a.seq, projection_arm=projection_arm
        )
    if getattr(a, "paired_core", None):
        from .situ_h128_front import install_core

        install_core(
            model,
            a.batch,
            a.seq,
            a.attention_plan,
            packed_grad=arm == "publish" and getattr(a, "core", "") == "packed",
        )
    if arm == "publish" and getattr(a, "qk_tiles", 1) != 1:
        if a.core != "packed" or not a.paired_core or a.prenorm:
            raise ValueError("Tile comparison requires the packed QKV adjoint")
        for layer in model.layers:
            layer.self_attn.qk_tiles = a.qk_tiles
    if getattr(a, "rotary_panels", None) and arm in ("mx", "publish"):
        from .situ_h128_front import install_rotary_panels

        install_rotary_panels(model, arm, a.rotary_panels)
        if arm == "publish" and getattr(a, "neighbor_scales", False):
            if a.batch * a.seq != 32768 or a.core != "packed":
                raise ValueError("Expected the E128 32K packed QKV training graph")
            for layer in model.layers:
                attn = layer.self_attn
                qkv = attn.qkv_proj
                qkv.plan = ((*qkv.plan[0], True), *qkv.plan[1:])
                attn.out_proj.neighbor_scales = True
    if arm == "publish" and getattr(a, "last_mx_forward", False):
        from .situ_last_forward import install as install_last

        install_last(model, a)
    if getattr(a, "align_head", False):
        from .situ_h128_front import align_head

        align_head(model)
    if getattr(a, "prenorm", None):
        from .situ_h128_front import install_prenorm

        install_prenorm(model, arm, a.prenorm, a.batch * a.seq)
    return model


def evaluate(model, batch):
    logits = model(batch[:, :-1].contiguous()).flatten(0, 1).float()
    target = batch[:, 1:].flatten()
    return torch.nn.functional.cross_entropy(logits, target), (
        logits.argmax(1) == target
    ).float().mean()


def objective(model, metric=evaluate):
    return torch.compile(
        lambda batch: metric(model, batch),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )


def settings():
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False


def split_rows(name, width):
    if name.endswith("qkv_proj.weight"):
        return 64
    if name.endswith("gate_up_proj.weight"):
        return width // 2
    if name.endswith("shared_gate_up"):
        return 512
    return width


class Update:
    """A single clip for all gradients, with direct BF16 expert writeback."""

    def __init__(self, model, opt, schedules=None, *, group_dense_muon=False):
        self.embedded = []
        self.ordinary = []
        self.banks = []
        self.tensors = []
        self.muon = opt == "muon"
        self.schedules = schedules
        if schedules is not None and not self.muon:
            raise ValueError("Expert solver schedules require Muon")
        self.params = list(model.parameters())
        self.step = self.params[0].new_zeros((), dtype=torch.float32)
        self.lr = self.step.new_tensor(3e-4)
        width = model.config.hidden_size
        self.rates = self.step.new_tensor([1 - 3e-5, -3e-4 * 0.2 * math.sqrt(width)])
        owners = {
            id(p): (layer.mlp, i)
            for layer in model.layers
            if not getattr(layer.mlp, "dense_only", False)
            for i, p in enumerate((layer.mlp.gate_up, layer.mlp.down))
        }
        for name, p in model.named_parameters():
            master = p.detach().float().clone()
            self.tensors.append(master)
            if id(p) in owners:
                bank, i = owners[id(p)]
                peak = (bank.gu_peak, bank.down_peak)[i] if bank.publish else None
                first = torch.zeros_like(master)
                second = None if self.muon else torch.zeros_like(master)
                self.banks.append((p, master, first, second, peak, i))
                self.tensors.append(first)
                if second is not None:
                    self.tensors.append(second)
            elif (
                self.muon
                and name.startswith("layers.")
                and p.ndim == 2
                and ".router." not in name
            ):
                rows = split_rows(name, p.shape[0])
                buf = torch.zeros_like(master)
                self.tensors.append(buf)
                self.embedded.append((p, master, buf, rows))
            else:
                self.ordinary.append((p, master))
        self.dense_plan = None
        if group_dense_muon:
            from .situ_dense_muon import groups, rate_table

            if not self.muon or len(self.embedded) != 4 * len(model.layers):
                raise ValueError("Expected four dense Muon projections per block")
            expanded = all(getattr(layer.mlp, "dense_only", False) for layer in model.layers)
            self.dense_plan = groups(self.embedded, width, expanded=expanded)
            self.dense_rates = rate_table(self.dense_plan) if expanded else self.rates
        self.adam = torch.optim.AdamW(
            [m for _, m in self.ordinary],
            lr=3e-4,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            fused=True,
            capturable=True,
        )

    def state(self):
        yield from self.params
        yield from self.tensors
        yield self.step
        for _, m in self.ordinary:
            s = self.adam.state[m]
            yield from (s["step"], s["exp_avg"], s["exp_avg_sq"])

    @torch.no_grad()
    def __call__(self):
        self.step.add_(1)
        norms = torch._foreach_norm(
            [p.grad for p in self.params], 2, dtype=torch.float32
        )
        norm = torch.linalg.vector_norm(torch.stack(norms))
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        for p, m in self.ordinary:
            m.grad = p.grad.float() * clip
        self.adam.step()
        for p, m in self.ordinary:
            p.copy_(m)
        if self.embedded:
            from .situ_dense_muon import grouped, reference

            if self.dense_plan is None:
                reference(self.embedded, clip)
            else:
                grouped(self.dense_plan, clip, self.dense_rates)
        if not self.muon:
            scalars = torch.stack(
                (
                    clip,
                    self.lr * 0.1,
                    self.lr / (1 - 0.9**self.step),
                    (1 - 0.95**self.step).sqrt(),
                )
            )
        for p, m, first, second, peak, i in self.banks:
            n = p.numel()
            g = p.grad
            assert (
                n % 1024 == 0
                and g.is_contiguous()
                and g.dtype == torch.bfloat16
                and g.data_ptr() % 8 == 0
            )
            collect = peak is not None
            if self.muon:
                look = torch.empty_like(g)
                launch(FullMomentum(), n, 1, first, g, clip, look)
                matrices = look if i else look.view(-1, 128, p.shape[-1])
                if self.schedules is not None:
                    from .situ_h128_muon import solve

                    solve(matrices, m, p, peak, self.rates, schedule=self.schedules[i])
                    continue
                delta = _batched_zeropower(matrices, (3.4445, -4.775, 2.0315), 5, 1e-7)
                launch(
                    FullPublish(collect, False),
                    n,
                    1,
                    m,
                    delta.contiguous(),
                    p,
                    peak if collect else p.new_empty(0),
                    self.rates,
                )
            else:
                launch(
                    ExpertAdamW(collect_peaks=collect),
                    n,
                    1,
                    m,
                    g,
                    first,
                    second,
                    p,
                    scalars,
                    *((peak,) if collect else ()),
                )
        return norm


class Arm:
    def __init__(self, a, key, ids, *, model_factory=None):
        self.key = key
        self.ids = ids
        self.cursor = 0
        factory = build if model_factory is None else model_factory
        self.model = factory(a, "publish" if key in ("batched", "serial") else key)
        self.init = digest(self.model.parameters())
        self.opt = Update(
            self.model,
            a.opt,
            getattr(a, "schedules", None) if key != "batched" else None,
            group_dense_muon=getattr(a, "group_dense_muon", False) and key != "serial",
        )
        if getattr(a, "masked_bytes", False):
            from .e32_masked import score

            self.fn = objective(self.model, score)
        else:
            self.fn = objective(self.model)
        self.phase_events = None
        if getattr(a, "inline_phases", False):
            self.phase_events = [
                torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)
            ]
            self.phase_times = []
        self.replay = Replay(self.update, ids[0])
        self.history = []
        self.rng = torch.cuda.get_rng_state()
        self.advance(12)
        self.boundaries = [] if getattr(a, "audit_boundaries", False) else None
        self.memory = torch.cuda.memory_allocated()
        print("warm", key, self.history[-1], flush=True)

    def update(self, batch):
        events = self.phase_events
        if events:
            events[0].record()
        self.model.zero_grad(set_to_none=True)
        loss, acc = self.fn(batch)
        if events:
            events[1].record()
        loss.backward()
        if events:
            events[2].record()
        norm = self.opt()
        if events:
            events[3].record()
        return loss.detach(), acc.detach(), norm

    def advance(self, count):
        audit = getattr(self, "boundaries", None)
        if audit is not None:
            # Allocate events before timing, then queue the whole block without
            # synchronizing between updates. Read only after the usual metrics.
            pairs = [
                (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                for _ in range(count)
            ]
            for left, right in pairs:
                left.record()
                right.record()
            torch.cuda.current_stream().synchronize()
            wall = time.perf_counter()
        torch.cuda.set_rng_state(self.rng)
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        batches = self.ids[self.cursor : self.cursor + count].unbind()
        if audit is None:
            metrics = [self.replay(t) for t in batches]
        else:
            metrics = [
                self.replay(t, timing=p) for t, p in zip(batches, pairs, strict=True)
            ]
        end.record()
        self.rng = torch.cuda.get_rng_state()
        self.cursor += count
        self.history.extend(torch.stack([torch.stack(row) for row in metrics]).tolist())
        if audit is not None:
            wall_ms = 1000 * (time.perf_counter() - wall) / count
            audit.append(
                {
                    "wall_ms": wall_ms,
                    "graph_ms": [left.elapsed_time(right) for left, right in pairs],
                    "gaps_us": [
                        1000 * p[1].elapsed_time(q[0])
                        for p, q in itertools.pairwise(pairs)
                    ],
                    "first_us": 1000 * start.elapsed_time(pairs[0][0]),
                    "last_us": 1000 * pairs[-1][1].elapsed_time(end),
                }
            )
        if self.phase_events and self.cursor > count:
            # Each event holds the final replay of the block. The readback
            # above has already synchronized those events.
            events = self.phase_events
            self.phase_times.append(
                [events[i].elapsed_time(events[i + 1]) for i in range(3)]
            )
        return start.elapsed_time(end) / count

    def check(self, holdout):
        assert self.opt.step.item() == self.cursor and len(self.history) == self.cursor
        for bank in (layer.mlp for layer in self.model.layers):
            if not getattr(bank, "dense_only", False) and bank.publish:
                equal(
                    (bank.gu_peak, bank.down_peak), summaries([bank.gate_up, bank.down])
                )
        torch.cuda.set_rng_state(self.rng)
        readings = []
        for t in holdout:
            loss, acc = self.fn(t)
            readings.append(torch.stack((loss.detach(), acc.detach())))
            del loss, acc
        return torch.stack(readings).mean(0).tolist()


def equal(left, right):
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        if not torch.equal(x, y):
            raise AssertionError(
                (i, x.shape, (x.float() - y.float()).abs().max().item())
            )


def profile(arm):
    """Separate annotated capture after training. Revisit earlier training rows."""
    buf = torch.empty_like(arm.ids[0])
    torch.cuda.set_rng_state(arm.rng)
    graph = torch.cuda.CUDAGraph()
    start, fwd, bwd, end = [
        torch.cuda.Event(enable_timing=True, external=True) for _ in range(4)
    ]
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        start.record()
        arm.model.zero_grad(set_to_none=True)
        loss, acc = arm.fn(buf)
        fwd.record()
        loss.backward()
        bwd.record()
        norm = arm.opt()
        end.record()
    rows = []
    for i, batch in enumerate(arm.ids[:20]):
        buf.copy_(batch)
        graph.replay()
        end.synchronize()
        assert torch.isfinite(torch.stack((loss.detach(), acc, norm))).all()
        if i >= 4:
            rows.append(
                [start.elapsed_time(fwd), fwd.elapsed_time(bwd), bwd.elapsed_time(end)]
            )
    return rows


def compare(a, ids, *, arm_factory=None):
    keys = (a.control, "publish")
    changed_forward = a.control in ("nv46", "inline")
    if a.control == "nv46" and not getattr(a, "neighbor_scales", False):
        raise ValueError("The NVFP4 scale control requires a neighboring-scale arm")
    if a.control == "inline" and not getattr(a, "last_mx_forward", False):
        raise ValueError("The inline control requires a final mixed projection arm")
    arms = {}
    setup = {}
    for key in keys[::-1] if a.reverse else keys:
        start = time.monotonic()
        before = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        arms[key] = (arm_factory or Arm)(a, key, ids)
        arms[key].memory -= before
        setup[key] = {
            "seconds": time.monotonic() - start,
            "peak_extra_bytes": torch.cuda.max_memory_allocated() - before,
        }
    left, right = (arms[k] for k in keys)
    assert left.init == right.init
    if a.control == "serial":
        assert left.opt.dense_plan is None and right.opt.dense_plan is not None
        for base, trial in zip(left.model.layers, right.model.layers, strict=True):
            assert base.mlp.share_input == trial.mlp.share_input == a.share_input
            assert (
                base.mlp.plan == trial.mlp.plan
                and base.mlp.publish
                and trial.mlp.publish
            )
            assert base.mlp.router.config == trial.mlp.router.config
    result = {
        "experts": a.experts,
        "seed": a.seed,
        "depth": a.depth,
        "opt": a.opt,
        "control": a.control,
        "reverse": a.reverse,
        "steps": a.steps,
        "tokens": a.batch * a.seq,
        "torch": str(torch.__version__),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "init": left.init,
        "params": sum(p.numel() for p in left.model.parameters()),
        "data": digest([ids[: a.steps]]),
        "validation": digest([ids[a.steps :]]),
        "resident_bytes": {k: r.memory for k, r in arms.items()},
        "checks": [],
        "groups": [],
        "setup": setup,
        "orders": [
            s.translate(str.maketrans("AB", "BA")) if a.reverse else s for s in ORDERS
        ],
    }

    def check():
        # Two resident graph pools leave little room for a third activation
        # stack on large models. Keep the historical validation mode by default.
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not getattr(a, "eval_no_grad", False)
        ):
            val = {k: r.check(ids[a.steps :]) for k, r in arms.items()}
        for k, r in arms.items():
            assert torch.isfinite(torch.tensor(r.history + [val[k] + [0]])).all()
        if changed_forward:
            # Different forward rounding changes gradients, but never RNG draws.
            assert torch.equal(left.rng, right.rng)
            assert left.history[0] != right.history[0]
        elif a.control != "mx":
            equal(left.opt.state(), right.opt.state())
            assert torch.equal(left.rng, right.rng)
            assert left.history == right.history and val[a.control] == val["publish"]
        checkpoint = {"step": left.cursor, "validation": val}
        if getattr(a, "masked_bytes", False):
            from .e32_masked import common_readout

            checkpoint["common_mx"] = common_readout(left, right, ids[a.steps :], val)
        result["checks"].append(checkpoint)
        print("checked", left.cursor, val, flush=True)

    check()
    for i, order in enumerate(ORDERS):
        if i:
            time.sleep(4)
        group = {k: [] for k in keys}
        for label in order:
            k = keys[(label == "B") ^ a.reverse]
            group[k].append(arms[k].advance(a.repeats))
        result["groups"].append(group)
        check()
    assert left.cursor == right.cursor == a.steps
    result["ratios"] = [
        median(g[a.control]) / median(g["publish"]) for g in result["groups"]
    ]
    result["gain"] = 1 / median([1 / r for r in result["ratios"]])
    result["history"] = {k: r.history for k, r in arms.items()}
    if getattr(a, "audit_boundaries", False):
        result["boundaries"] = {k: r.boundaries for k, r in arms.items()}
    print("ratios", result["ratios"], result["gain"])
    if getattr(a, "inline_phases", False):
        result["phase_ms"] = {k: r.phase_times for k, r in arms.items()}
        result["inline_phases"] = True
    elif a.profile:
        if getattr(a, "scale_pool", False):
            # Phase profiling recaptures the step. Release the two previous
            # private pools before allocating a third one at 32K tokens.
            torch.cuda.synchronize()
            for arm in arms.values():
                arm.model.zero_grad(set_to_none=True)
                del arm.replay
        result["phase_ms"] = {k: profile(r) for k, r in arms.items()}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--control",
        choices=("rescan", "mx", "original"),
        default="rescan",
        help="original compares the standard router to wide QB and cached columns with NVFP4 summaries in both arms",
    )
    parser.add_argument("--opt", choices=("muon", "adamw"), required=True)
    parser.add_argument("--experts", choices=(64, 128), type=int, required=True)
    parser.add_argument("--seed", type=int, default=711)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=32)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument(
        "--wide",
        type=Path,
        help="Use wide QB and cached Sinkhorn in both arms and check against this standard run",
    )
    a = parser.parse_args()
    if a.wide and a.control != "mx":
        parser.error("--wide requires the original MXFP8 vs NVFP4 comparison")
    if a.repeats < 1 or a.depth < 1 or a.out.exists():
        parser.error("Choose a fresh output and positive repeats and depth")
    a.steps = 12 + 16 * a.repeats
    a.seq = 512
    a.batch = 16 if a.experts == 128 else 8
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        ids = make_ids(
            a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
        )
        report = compare(a, ids)
    if a.wide:
        reference = json.loads(a.wide.read_text())
        for field in (
            "init",
            "data",
            "validation",
            "control",
            "depth",
            "device",
            "opt",
            "steps",
            "seed",
            "tokens",
            "experts",
            "reverse",
            "history",
            "checks",
        ):
            if report[field] != reference[field]:
                raise ValueError(f"Wide routing changed {field}")
        report["matched_wide"] = a.wide.name
    with a.out.open("x") as f:
        json.dump(report, f, allow_nan=False)


if __name__ == "__main__":
    main()
