"""Matched 303M studies of expert and residual projection optimizers."""

import csv
import math
import statistics
from functools import partial

import torch
from torch import nn

from benchmarks.sparse_muon import (
    A,
    B,
    C,
    ExpertTrainer,
    FullTrainer,
    MatrixTrainer,
    MuonPolicy,
    matrices,
)
from benchmarks.train_sparse_mlm import DEPTH, D, E, H
from rtx import VirtualLayer

MUON = {
    "momentum": 0.95,
    "nesterov": True,
    "weight_decay": 0.1,
    "ns_coefficients": (A, B, C),
    "ns_steps": 5,
    "eps": 1e-7,
    "adjust_lr_fn": "match_rms_adamw",
}


def full_modes():
    from benchmarks.sparse_muon_tune import PairSchedule

    return {
        "full_sym": (False, 0),
        "full_pair": (True, 0),
        "full_overlap": (False, 12),
        "full_split": (False, 5),
        "full_pair_overlap": (
            PairSchedule(gram_stages=4, fit="no_q_gram", mirror=True),
            12,
        ),
    }


def configure(args, cfg):
    if (
        args.arm,
        args.attention,
        args.qkv,
        args.warp_norm,
        args.execution,
        args.outer_scales,
    ) != ("swiglu", "mxfp8", "vector", True, "wide", "hybrid"):
        raise ValueError("Use Arm D with --execution wide --outer-scales hybrid")
    if args.eval_every != args.save_every or not args.keep_eval_checkpoints:
        raise ValueError("Retain every evaluation checkpoint")
    study = "C" if getattr(args, "interface_study", None) else getattr(args, "optimizer_study", None)
    if study:
        expected = "adamw" if study in "AD" else "full_split"
        if args.expert_optimizer != expected or getattr(args, "weight_pack", "forward") != "forward":
            raise ValueError("Optimizer study requires matching expert optimizer and forward packing")
        cfg.update(attention_optimizer="muon" if study in "CE" else "adamw",
                   muon_matrices={"A": 0, "B": 1440, "C": 1472, "D": 0, "E": 1472}[study])
        if expected == "adamw":
            from benchmarks.sparse_update import FusedTrainer

            cfg.update(expert_optimizer="adamw", muon=None, eval_every=args.eval_every,
                       save_every=args.save_every, log_every=args.log_every)
            return FusedTrainer
    cfg.update(
        optimizer="AdamW on non-experts only, FP32 beta=.9/.95 matrix wd=.1, global clip=1",
        expert_optimizer=args.expert_optimizer,
        muon=MUON,
        expert_matrices=3 * DEPTH * E,
        solver="torch BF16"
        if args.expert_optimizer == "torch"
        else "64 rows by momentum, single CTA FP16 Gram, no fraction multiplier",
        eval_every=args.eval_every,
        save_every=args.save_every,
        log_every=args.log_every,
    )
    if args.expert_optimizer == "torch":
        streams = getattr(args, "torch_muon_streams", 0)
        if streams:
            cfg["solver"] = f"torch BF16, {streams} concurrent matrix solves"
        return partial(TorchTrainer, peak=args.lr, streams=streams)
    if args.expert_optimizer in ("delayed_three", "delayed_four"):
        from benchmarks.sparse_muon_delayed import DelayedTrainer

        n = 3 if args.expert_optimizer == "delayed_three" else 4
        if args.steps % 4 or args.save_every % 4:
            raise ValueError("Use complete four-step blocks and checkpoint boundaries")
        cfg["solver"] = f"256 rows, {n} BF16 steps with four-step delayed correction"
        cfg["muon"] = dict(MUON, prefix=n, correction_period=4)
        return partial(DelayedTrainer, iterations=n, seed=args.seed)
    if args.expert_optimizer in ("full_three", "full_four"):
        n = 3 if args.expert_optimizer == "full_three" else 4
        cfg["solver"] = f"256 rows, {n} BF16 steps, next-bank EMA in groups of 12"
        cfg["muon"] = dict(MUON, ns_steps=n)
        return partial(FullTrainer, symmetry=True, iterations=n, momentum_chunk=12)
    if args.expert_optimizer == "full_split":
        _, chunk = full_modes()["full_split"]
        cfg["solver"] = (
            f"256 rows, five BF16 steps, 60 matrices per solve, EMA in groups of {chunk}"
        )
        trainer = FullTrainer
        if study in ("C", "E"):
            trainer = ResidualTrainer
            cfg.update(optimizer="AdamW except experts and Q/K/V/O, FP32 beta=.9/.95 matrix wd=.1, global clip=1",
                       attention_solver="independent square BF16 NS5, FP32 Nesterov")
        return partial(trainer, symmetry=True, split=True, momentum_chunk=chunk)
    if args.expert_optimizer in ("full_overlap", "full_pair_overlap"):
        pair, chunk = full_modes()[args.expert_optimizer]
        solver = (
            "three BF16 steps plus mirrored FP16 pair without Q Gram residual"
            if pair
            else "five BF16 steps"
        )
        cfg["solver"] = f"256 rows, {solver}, next-bank EMA in groups of {chunk}"
        return partial(FullTrainer, symmetry=True, paired=pair, momentum_chunk=chunk)
    if args.expert_optimizer == "full_pair":
        cfg["solver"] = "256 rows, three direct BF16 steps and one FP16 polynomial pair"
        return partial(FullTrainer, symmetry=True, paired=True)
    if args.expert_optimizer in ("full_sym", "gram_sym"):
        restarted = args.expert_optimizer == "gram_sym"
        mode = (
            "FP16 Gram (3,2), FP32 norms" if restarted else "BF16 direct Newton-Schulz"
        )
        cfg["solver"] = (
            f"256 rows, {mode}, CuTe symmetric Gram and cuBLASLt wide products"
            if restarted
            else f"256 rows, {mode}, autotuned CuTe symmetric Gram and tiled BF16 apply"
        )
        return partial(
            FullTrainer, segments=(3, 2) if restarted else None, symmetry=True
        )
    if args.expert_optimizer == "full":
        cfg["solver"] = "256 rows, BF16 direct Newton-Schulz, batched cuBLASLt"
        return FullTrainer
    if args.expert_optimizer == "gram":
        cfg["solver"] = "256 rows, FP16 Gram (3,2), FP32 norms, batched cuBLASLt"
        return partial(FullTrainer, segments=(3, 2))
    if args.expert_optimizer == "dion3x2":
        cfg["solver"] = "64 rows by momentum, single CTA FP16 Gram, 2x selected-row LR"
        return partial(MatrixTrainer, policy=MuonPolicy(fraction_scale=True))
    return MatrixTrainer


def attention_masters(model, small):
    """Use module identity so the router and vocabulary never enter Muon."""
    masters = {id(p): w for p, w in small}
    weights = []
    for block in model.blocks:
        for p, n in ((block.qkv.weight, 3), (block.out.weight, 1)):
            w = masters[id(p)]
            if w.shape != (n * D, D) or not w.is_contiguous():
                raise ValueError("Expected contiguous QKV and output projections")
            weights.append(w)
    if len({id(w) for w in weights}) != 2 * DEPTH:
        raise ValueError("Expected independent projections per layer")
    return weights


def attention_direction(grad, momentum):
    """Torch Muon on a batch of independent square matrices in layer/QKVO order."""
    beta = MUON["momentum"]
    momentum.lerp_(grad, 1 - beta)
    x = grad.lerp(momentum, beta).bfloat16()
    x.div_(x.norm(dim=(-2, -1), keepdim=True).clamp_min_(MUON["eps"]))
    for _ in range(MUON["ns_steps"]):
        gram = torch.bmm(x, x.mT)
        poly = torch.baddbmm(gram, gram, gram, beta=B, alpha=C)
        x = torch.baddbmm(x, poly, x, beta=A)
    return x


class ResidualTrainer(FullTrainer):
    """Share the expert clip, LR adjustment and decay for 768-wide projections."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.attention = attention_masters(model, self.small)
        selected = {id(w) for w in self.attention}
        for group in self.opt.param_groups:
            group["params"] = [w for w in group["params"] if id(w) not in selected]
        remaining = {id(w) for g in self.opt.param_groups for w in g["params"]}
        if remaining != {id(w) for _, w in self.small} - selected:
            raise RuntimeError("Residual Muon partition mismatch")
        self.attention_ema = self.lr.new_zeros(4 * DEPTH, D, D)

    def step_dense(self):
        super().step_dense()
        grad = torch.cat([w.grad.view(-1, D, D) for w in self.attention])
        direction = attention_direction(grad, self.attention_ema)
        for layer, x in enumerate(direction.view(DEPTH, 4, D, D).unbind()):
            qkv, out = self.attention[2 * layer:2 * layer + 2]
            qkv.mul_(self.rates[0]).addcmul_(x[:3].view_as(qkv), self.rates[1])
            out.mul_(self.rates[0]).addcmul_(x[3], self.rates[1])

    def reset_optimizer(self):
        super().reset_optimizer()
        self.attention_ema.zero_()

    def expert_state_dict(self):
        return dict(super().expert_state_dict(), attention_ema=self.attention_ema,
                    attention_layout="layer_qkvo")


def parts(down, n):
    return [
        f"expert_{e:02d}_{part}"
        for e in range(n)
        for part in (("down",) if down else ("gate", "up"))
    ]


@torch.no_grad()
def virtual_bank(master, down):
    # Only FP32 optimizer weights need logical leaves. Keep the exact same
    # BF16 forward/backward graph and gradient storage in both arms.
    n = len(matrices(master, down)) // (1 if down else 2)
    modules = {}
    for key, view in zip(parts(down, n), master.split(D if down else H), strict=True):
        layer = nn.Module()
        layer.weight = nn.Parameter(view)
        modules[key] = layer
    bank = VirtualLayer(modules, packed_shape=tuple(master.shape))
    master.set_(bank.weight)
    grad = torch.empty_like(master)
    for p, v, g in zip(
        bank.parameters(),
        master.split(D if down else H),
        grad.split(D if down else H),
        strict=True,
    ):
        if p.data_ptr() != v.data_ptr() or p.shape != v.shape:
            raise RuntimeError("Muon logical weight lost its FP32 bank alias")
        p.grad = g
    return bank, grad


class TorchTrainer(ExpertTrainer):
    def __init__(self, model, peak, streams=0):
        super().__init__(model)
        self.peak = peak
        self.streams = streams
        self.banks = []
        self.gradients = []
        names = []
        for i, (_, w, _) in enumerate(self.large):
            bank, grad = virtual_bank(w, bool(i % 2))
            self.banks.append(bank)
            self.gradients.append(grad)
            names.extend(f"blocks.{i // 2}.{k}" for k in bank.projections)
        leaves = [p for bank in self.banks for p in bank.parameters()]
        if len(set(names)) != 3 * E * DEPTH or len(leaves) != len(names):
            raise RuntimeError("Expected one distinct weight per expert projection")
        self.muon = torch.optim.Muon(
            [{"params": leaves, "param_names": names}], lr=0.0, **MUON
        )

    def _prepare(self):
        norm, clip = self.update_dense()
        for (p, _, _), grad in zip(self.large, self.gradients, strict=True):
            grad.copy_(p.grad).mul_(clip)
        return norm

    def _publish(self):
        for p, w, peak in self.large:
            p.copy_(w)
            torch.amax(p.view(-1, 128).abs(), dim=1, out=peak)
        self.outer.refresh()

    @torch.no_grad()
    def prepare_update(self):
        self._prepare()
        self.muon.step()  # allocate Torch momentum with zero LR
        self._publish()
        self.before = torch.cuda.CUDAGraph()
        self.after = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.before, stream=torch.cuda.current_stream()):
            self.norm = self._prepare()
        # Torch's alpha is a Python scalar. Capture only the constant plateau,
        # and run the unmodified optimizer eagerly for warmup and decay.
        if self.streams:
            from benchmarks.sparse_muon_streams import StreamSolves

            self.parallel = StreamSolves(
                self.muon, [w for _, w, _ in self.large], self.banks, self.streams
            )
        else:
            self.hold = torch.cuda.CUDAGraph()
            self.muon.param_groups[0]["lr"] = self.peak
            with torch.cuda.graph(self.hold, stream=torch.cuda.current_stream()):
                self.muon.step()
        with torch.cuda.graph(self.after, stream=torch.cuda.current_stream()):
            self._publish()

    @torch.no_grad()
    def reset_optimizer(self):
        super().reset_optimizer()
        torch._foreach_zero_([v["momentum_buffer"] for v in self.muon.state.values()])

    def optimizer_step(self, lr):
        self.before.replay()
        self.muon.param_groups[0]["lr"] = lr
        if self.streams:
            self.parallel.step(lr)
        elif lr == self.peak:
            self.hold.replay()
        else:
            self.muon.step()
        self.after.replay()

    def expert_state_dict(self):
        return self.muon.state_dict()


def summary(x):
    """Exact midpoint median for even element counts. Each row is one matrix."""
    x = x.float().flatten(1)
    lo, hi = torch.aminmax(x, dim=1)
    mid = x.median(dim=1).values
    if x.size(1) % 2 == 0:
        mid = (mid - (-x).median(dim=1).values) * 0.5
    norm = x.norm(dim=1)
    return {
        "min": lo,
        "median": mid,
        "max": hi,
        "mean": x.mean(dim=1),
        "l2": norm,
        "rms": norm / math.sqrt(x.size(1)),
    }


def logical(name, x):
    if name.endswith((".gu", ".down")):
        down = name.endswith(".down")
        names = [name.rsplit(".", 1)[0] + "." + k for k in parts(down, E)]
        return names, x.view(-1, D, H) if down else x.view(-1, H, D)
    if name.endswith(".qkv.weight"):
        return [name.replace("qkv", part) for part in "qkv"], x.view(3, D, D)
    return [name], x.reshape(1, *x.shape) if x.ndim else x.reshape(1, 1)


class MatrixLog:
    def __init__(self, model, trainer, path):
        self.tensors = []
        self.path = path
        self.before = None
        for (name, p), q, w in zip(
            model.named_parameters(), trainer.params, trainer.master, strict=True
        ):
            if p is not q:
                raise RuntimeError("Master does not match model order")
            self.tensors.append((name, p, w, torch.empty_like(w)))

    @torch.no_grad()
    def before_update(self):
        self.before = [w.clone() for _, _, w, _ in self.tensors]

    @torch.no_grad()
    def write(self, step):
        rows = []
        for index, (name, p, w, last) in enumerate(self.tensors):
            names, m = logical(name, w)
            _, published = logical(name, p)
            fields = summary(m)
            fields.update({"visible_" + k: v for k, v in summary(published).items()})
            if step:
                _, g = logical(name, p.grad)
                _, old = logical(name, last)
                delta = (m - old).flatten(1).norm(dim=1)
                fields["change_l2"] = delta
                fields["change_over_prior"] = delta / old.flatten(1).norm(
                    dim=1
                ).clamp_min(1e-30)
                fields.update({"grad_" + k: v for k, v in summary(g).items()})
                if self.before is not None:
                    _, prev = logical(name, self.before[index])
                    fields["update_l2"] = (m - prev).flatten(1).norm(dim=1)
                    fields["update_over_weight"] = fields["update_l2"] / prev.flatten(1).norm(
                        dim=1
                    ).clamp_min(1e-30)
            last.copy_(w)
            values = torch.stack(list(fields.values()), 1).tolist()
            for key, line in zip(names, values, strict=True):
                if not all(map(math.isfinite, line)):
                    raise FloatingPointError((step, key, line))
                rows.append(
                    dict(
                        step=step,
                        name=key,
                        shape="x".join(map(str, m.shape[1:])),
                        **dict(zip(fields, line, strict=True)),
                    )
                )
        # Fixed schema. Initial weights have no preceding gradient or change.
        keys = list(rows[0])
        if not step:
            keys += ["change_l2", "change_over_prior"] + [
                "grad_" + k for k in ("min", "median", "max", "mean", "l2", "rms")
            ]
        dest = self.path / f"matrices-{step}.csv"
        tmp = dest.with_suffix(".tmp")
        with tmp.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(dest)
        self.before = None
        out = {
            "weights/l2": math.sqrt(sum(r["l2"] ** 2 for r in rows)),
            "weights/min": min(r["min"] for r in rows),
            "weights/max": max(r["max"] for r in rows),
        }
        norms = [r["l2"] for r in rows if "x" in r["shape"]]
        for label, fn in (("min", min), ("median", statistics.median), ("max", max)):
            out[f"weights/matrix_l2/{label}"] = fn(norms)
        for role in ("gate", "up", "down"):
            group = [r for r in rows if r["name"].endswith("_" + role)]
            if len(group) != DEPTH * E:
                raise RuntimeError("Expected each expert exactly once")
            for key in ("l2", "rms", "min", "median", "max") + (
                ("grad_l2", "change_over_prior") if step else ()
            ):
                data = [r[key] for r in group]
                for label, fn in (
                    ("min", min),
                    ("median", statistics.median),
                    ("max", max),
                ):
                    out[f"experts/{role}/{key}/{label}"] = fn(data)
        return out
