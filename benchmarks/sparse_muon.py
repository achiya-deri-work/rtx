"""Expert-only Muon and Dion3 (Muon variant) probes for the Arm D encoder.

Private trainer experiment. The same five-step polynomial and post-update
momentum damping are used at both fractions. Nesterov is applied before
normalization. No NorMuon.
"""

import math
from dataclasses import dataclass

import torch

from benchmarks.sparse_update import FusedTrainer, ScaleTrainer
from rtx.kernels.expert_gram import ExpertGram
from rtx.kernels.expert_muon import (
    Accumulate,
    FullMomentum,
    FullPublish,
    Gather,
    NormalizeGram,
    Publish,
)
from rtx.kernels.mxfp8_saved import launch

A, B, C = 3.4445, -4.775, 2.0315


@dataclass(frozen=True)
class MuonPolicy:
    """Dion3 selection and learning rate controls for the sparse study."""

    nesterov: bool = True
    select_by: str = "momentum"
    fraction_scale: bool = False

    def __post_init__(self):
        if self.select_by not in ("momentum", "direction"):
            raise ValueError("Select by momentum or direction")
        if self.select_by == "direction" and not self.nesterov:
            raise ValueError("Direction selection requires Nesterov")

    def lr_scale(self, rows):
        # torch.optim.Muon(adjust_lr_fn="match_rms_adamw") sees each
        # individual 256 x 768 (or 768 x 256) matrix, never a packed bank.
        scale = 0.2 * math.sqrt(max(768, 256))
        return scale * math.sqrt(256 / rows) if self.fraction_scale else scale


def matrices(bank, down):
    """Independent expert matrices with the short dimension first."""
    if bank.ndim != 2 or bank.shape[1] != (256 if down else 768):
        raise ValueError("Expected a flat Arm D expert bank")
    if (
        not bank.shape[0]
        or bank.shape[0] % (768 if down else 512)
        or not bank.is_contiguous()
    ):
        raise ValueError("Expected whole contiguous experts")
    if down:
        return bank.view(-1, 768, 256).mT
    return bank.view(-1, 256, 768)


def direct(x):
    """Independent FP32 oracle on already normalized matrices."""
    x = x.float()
    for _ in range(5):
        g = x @ x.mT
        z = torch.baddbmm(g, g, g, beta=B, alpha=C)
        x = torch.baddbmm(x, z, x, beta=A)
    return x


def gram(x, eye):
    """Batched cuBLAS reference with restarts after iterations two and four."""
    for steps in (2, 2, 1):
        r = torch.bmm(x, x.mT)
        z = torch.baddbmm(r, r, r, beta=B, alpha=C)
        q = torch.add(z, eye, alpha=A)
        if steps == 2:
            rz = torch.baddbmm(r, r, z, beta=A)
            r = torch.baddbmm(rz, z, rz, beta=A)
            z = torch.baddbmm(r, r, r, beta=B, alpha=C)
            q = torch.baddbmm(q, q, z, beta=A)
        x = torch.bmm(q, x)
    return x


def solve(x, backend, eye=None):
    if x.ndim != 3 or x.shape[0] == 0 or x.shape[1:] not in ((64, 768), (256, 768)):
        raise ValueError("Expected nonempty [B, 64 or 256, 768] directions")
    if x.dtype != torch.float16:
        raise TypeError("Expected normalized FP16 directions")
    if backend == "torch":
        if eye is None:
            eye = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
        return gram(x, eye)
    if backend not in ("cta", "cluster") or x.size(1) != 64:
        raise ValueError("The custom solvers require 64 selected rows")
    if not x.is_cuda or not x.is_contiguous() or x.data_ptr() % 16:
        raise ValueError("Expected 16-byte aligned contiguous CUDA input")
    if torch.cuda.get_device_capability(x.device) != (12, 0):
        raise ValueError("The experimental kernels target SM120")
    y = torch.empty_like(x)
    launch(
        ExpertGram(1 if backend == "cta" else 2),
        len(x),
        1,
        x.view(torch.int32),
        y.view(torch.int32),
    )
    return y


def selected_rows(momentum, rows):
    if rows == 256:
        return None
    if rows != 64:
        raise ValueError("Expected 64 or 256 short-axis rows")
    # Stable tie break by short-axis index for zero gradients and replay.
    scores = torch.linalg.vector_norm(momentum, ord=1, dim=-1)
    return scores.argsort(dim=-1, descending=True, stable=True)[:, :rows]


def prepare(momentum, index):
    x = (
        momentum
        if index is None
        else momentum.gather(1, index.unsqueeze(2).expand(-1, -1, 768))
    )
    norm = torch.linalg.vector_norm(x, dim=(1, 2), keepdim=True)
    return (x / (norm + 1e-7)).half()


def update_bank(
    master,
    grad,
    momentum,
    model,
    peaks,
    lr,
    clip,
    *,
    down,
    rows,
    backend,
    eye,
    policy=MuonPolicy(),
):
    """Reference data movement around the selectable solver. All state is in place."""
    w = matrices(master, down)
    g = matrices(grad, down)
    m = matrices(momentum, down)
    clipped = g.float() * clip
    m.add_(clipped)
    lookahead = clipped.lerp(m * 0.05, 0.95) if policy.nesterov else m
    index = selected_rows(m if policy.select_by == "momentum" else lookahead, rows)
    x = prepare(lookahead, index)
    direction = solve(x, backend, eye).float()
    step = lr * policy.lr_scale(rows)
    w.mul_(1.0 - lr * 0.1)
    if index is None:
        w.addcmul_(direction, -step)
        m.mul_(0.95)
    else:
        ix = index.unsqueeze(2).expand(-1, -1, 768)
        w.scatter_(1, ix, w.gather(1, ix).addcmul_(direction, -step))
        m.scatter_(1, ix, m.gather(1, ix).mul_(0.95))
    model.copy_(master)
    torch.amax(model.view(-1, 128).abs(), dim=1, out=peaks)


def _check_tensor(t, shape, dtype, device, alignment):
    if (
        t is None
        or t.device != device
        or t.dtype != dtype
        or t.shape != shape
        or not t.is_contiguous()
        or t.data_ptr() % alignment
    ):
        raise ValueError(
            f"Expected contiguous {shape} {dtype} on {device} aligned to {alignment} bytes"
        )


@torch.no_grad()
def update_experts(
    banks, lr, clip, *, rows, backend, group_layers=8, policy=MuonPolicy()
):
    """Batched update. Each bank carries its own logical FP32 momentum."""

    if (
        rows not in (64, 256)
        or backend not in ("cta", "cluster", "torch")
        or (rows == 256 and backend != "torch")
    ):
        raise ValueError("Unsupported solver or row count")
    if group_layers < 1 or not banks or len(banks) % 2:
        raise ValueError("Expected pairs of gate/up and down banks")
    if not lr.is_cuda or torch.cuda.get_device_capability(lr.device) != (12, 0):
        raise ValueError("Expected SM120")
    for scalar in (lr, clip):
        _check_tensor(scalar, (), torch.float32, lr.device, 4)
    # Check all pointer contracts before mutating any bank.
    for j, (p, w, m, peak) in enumerate(banks):
        shape = matrices(w, bool(j % 2)).shape
        _check_tensor(w, w.shape, torch.float32, lr.device, 16)
        _check_tensor(m, shape, torch.float32, lr.device, 16)
        _check_tensor(p, w.shape, torch.bfloat16, lr.device, 8)
        _check_tensor(p.grad, w.shape, torch.bfloat16, lr.device, 8)
        _check_tensor(peak, (w.numel() // 128,), torch.bfloat16, lr.device, 2)
    eye = (
        torch.eye(rows, device=lr.device, dtype=torch.float16)
        if backend == "torch"
        else None
    )
    for start in range(0, len(banks), group_layers * 2):
        group = banks[start : start + group_layers * 2]
        batch = sum(len(m) for _, _, m, _ in group)
        x = torch.empty((batch, rows, 768), device=lr.device, dtype=torch.float16)
        offset = 0
        indices = []
        for j, (p, w, m, peak) in enumerate(group):
            down = bool(j % 2)
            n = len(m)
            data = x[offset : offset + n]
            offset += n
            scores = m.new_empty((n, 256))
            sq = torch.empty_like(scores)
            launch(
                Accumulate(down, policy.nesterov, policy.select_by == "direction"),
                n * 256,
                1,
                m,
                p.grad,
                clip,
                scores,
                sq,
            )
            if rows == 64:
                ids = scores.argsort(dim=-1, descending=True, stable=True)[:, :64]
                selected_sq = sq.gather(1, ids)
                packed_ids = ids.int().contiguous()
                order = torch.arange(64, device=m.device, dtype=torch.int32)
                inverse = torch.full_like(scores, -1, dtype=torch.int32)
                inverse.scatter_(1, ids, order.expand(n, -1))
            else:
                selected_sq = sq
                packed_ids = inverse = torch.empty(
                    0, device=m.device, dtype=torch.int32
                )
            indices.append(inverse)
            scale = (selected_sq.sum(1).sqrt() + 1e-7).reciprocal()
            launch(
                Gather(down, rows, policy.nesterov),
                n,
                1,
                m,
                packed_ids,
                scale,
                data.view(torch.int32),
                p.grad,
                clip,
            )
        out = solve(x, backend, eye)
        offset = 0
        for j, ((p, w, m, peak), index) in enumerate(zip(group, indices, strict=True)):
            delta = out[offset : offset + len(m)]
            offset += len(m)
            launch(
                Publish(bool(j % 2), rows, policy.lr_scale(rows)),
                w.numel(),
                1,
                w,
                delta.view(torch.int32),
                index,
                p,
                peak,
                lr,
            )


class ExpertTrainer(ScaleTrainer):
    """Clip once globally, then use AdamW exclusively for non-expert weights."""

    publish_gradients = FusedTrainer.publish_gradients

    def __init__(self, model):
        if getattr(model, "weight_pack", None) == "writeback" or not getattr(
            model, "hybrid_outer", False
        ):
            raise ValueError("Expected hybrid NVFP4 with forward packing")
        super().__init__(model, direct_grad=True)
        expert_ids = {id(w) for _, w, _ in self.large}
        for group in self.opt.param_groups:
            group["params"] = [w for w in group["params"] if id(w) not in expert_ids]
        if {id(w) for g in self.opt.param_groups for w in g["params"]} != {
            id(w) for _, w in self.small
        }:
            raise RuntimeError("AdamW parameter partition mismatch")

    def step_dense(self):
        self.opt.step()

    def update_dense(self):
        small = [m.grad for _, m in self.small]
        large = [p.grad for p, _, _ in self.large]
        norms = torch._foreach_norm(small, 2) + torch._foreach_norm(
            large, 2, dtype=torch.float32
        )
        norm = torch.linalg.vector_norm(torch.stack(norms))
        clip = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_(small, clip)
        self.step_dense()
        torch._foreach_copy_(*zip(*self.small, strict=True))
        return norm, clip


class FullTrainer(ExpertTrainer):
    """Full Muon, with physical-order EMA and no row selection."""

    def __init__(
        self,
        model,
        *,
        segments=None,
        symmetry=False,
        tune=None,
        paired=False,
        momentum_chunk=0,
        iterations=5,
        split=False,
    ):
        from benchmarks.sparse_muon_lt import FullSolver

        super().__init__(model)
        device = self.lr.device
        if torch.cuda.get_device_capability(device) != (12, 0):
            raise ValueError("Full Muon study requires SM120")
        eligible = symmetry and segments is None
        if tune and not eligible:
            raise ValueError("Only direct BF16 symmetric Muon supports tuning")
        self.tune = eligible if tune is None else tune
        if paired and not self.tune:
            raise ValueError("The FP16 pair needs the tuned direct BF16 prefix")
        if momentum_chunk < 0 or (momentum_chunk and not self.tune):
            raise ValueError("Bank overlap requires the tuned full-width solver")
        if iterations != 5 and (
            iterations not in (3, 4) or not momentum_chunk or paired
        ):
            raise ValueError("Short direct solves require bank overlap without a pair")
        self.iterations = iterations
        if split and (not momentum_chunk or paired or iterations != 5):
            raise ValueError("Split banks require five direct iterations and overlap")
        self.split = split
        self.capture_inputs = None
        self.momentum_chunk = momentum_chunk
        self.worker = torch.cuda.Stream(device=device) if momentum_chunk else None
        self.pair = None
        if paired:
            from benchmarks.sparse_muon_tune import PairSchedule

            self.pair = (
                paired
                if isinstance(paired, PairSchedule)
                else PairSchedule(gram_stages=4)
            )
        self.schedules = {}
        self.tuning_info = {}
        self.solver = (
            None
            if self.tune
            else FullSolver(device, segments=segments, symmetry=symmetry)
        )
        self.rates = self.lr.new_tensor([1.0, 0.0])
        self.momentum = [torch.zeros_like(w) for _, w, _ in self.large]

    @torch.no_grad()
    def prepare_update(self):
        if self.tune:
            from benchmarks.sparse_muon_tune import select

            for down, name in ((False, "gate_up"), (True, "down")):
                self.schedules[down], self.tuning_info[name] = select(
                    self.lr.device, down
                )
        super().prepare_update()

    @torch.no_grad()
    def reset_optimizer(self):
        super().reset_optimizer()
        torch._foreach_zero_(self.momentum)

    def expert_state_dict(self):
        return {"momentum": self.momentum, "layout": "physical_ema"}

    def optimizer_step(self, lr):
        # Torch computes both coefficients as Python scalars before casting.
        self.rates[0].fill_(1 - lr * 0.1)
        self.rates[1].fill_(-lr * (0.2 * math.sqrt(768)))
        self.update_graph.replay()

    def step(self, batch, lr):
        self.lr.fill_(lr)
        loss, _ = self.replay(batch)
        self.optimizer_step(lr)
        return torch.stack((loss, self.norm)).tolist()

    @torch.no_grad()
    def update(self):
        for i, (p, w, peak) in enumerate(self.large):
            shape = (60 * 768, 256) if i % 2 else (120 * 256, 768)
            _check_tensor(w, shape, torch.float32, self.lr.device, 16)
            _check_tensor(p, shape, torch.bfloat16, self.lr.device, 8)
            _check_tensor(p.grad, shape, torch.bfloat16, self.lr.device, 8)
            _check_tensor(peak, (w.numel() // 128,), torch.bfloat16, self.lr.device, 2)
            _check_tensor(self.momentum[i], shape, torch.float32, self.lr.device, 16)
        if self.tune:
            from benchmarks.sparse_muon_tune import update

            if len(self.schedules) != 2:
                raise ValueError("Call prepare_update before updating tuned Muon")
        if self.split and self.capture_inputs is not None:
            raise ValueError("Capture lookaheads with unsplit banks")
        norm, clip = self.update_dense()
        if self.split:
            from benchmarks.sparse_muon_tune import split_banks

            split_banks(
                self.schedules,
                self.large,
                self.momentum,
                clip,
                self.rates,
                self.worker,
                self.momentum_chunk,
            )
            self.outer.refresh()
            return norm
        if self.worker is not None:
            from benchmarks.sparse_muon_tune import overlap_banks

            overlap_banks(
                self.schedules,
                self.large,
                self.momentum,
                clip,
                self.rates,
                self.pair,
                self.worker,
                self.momentum_chunk,
                iterations=self.iterations,
                feedback=getattr(self, "feedback", None),
                capture=self.capture_inputs,
            )
            self.outer.refresh()
            return norm
        for (p, w, peak), m in zip(self.large, self.momentum, strict=True):
            # Only one bank's scratch is live at a time. The view preserves
            # gate/up boundaries and keeps down in its native tall layout.
            rows = 768 if p.size(1) == 256 else 256
            if self.tune:
                down = rows == 768
                update(
                    self.schedules[down],
                    down,
                    w,
                    p,
                    m,
                    p.grad,
                    clip,
                    peak,
                    self.rates,
                    pair=self.pair,
                )
                continue
            if self.solver.segments:
                direction = torch.empty_like(p, dtype=torch.float16)
                packed = direction.view(torch.int32)
                partial = w.new_empty((w.numel() // (256 * 768), 1536))
                launch(
                    FullMomentum(True), w.numel(), 1, m, p.grad, clip, packed, partial
                )
                inv = partial.sum(1).sqrt_().clamp_min_(1e-7).reciprocal_()
                launch(NormalizeGram(), w.numel(), 1, packed, partial, inv)
                result = self.solver(direction.view(-1, rows, p.size(1)))
                delta = result.view(torch.int32)
            else:
                direction = torch.empty_like(p)
                launch(FullMomentum(), w.numel(), 1, m, p.grad, clip, direction)
                delta = self.solver(direction.view(-1, rows, p.size(1)))
            launch(FullPublish(), w.numel(), 1, w, delta, p, peak, self.rates)
        self.outer.refresh()
        return norm


class MatrixTrainer(ExpertTrainer):
    """Graph-capturable experimental expert update. Other parameters use AdamW."""

    def __init__(
        self, model, *, rows=64, backend="cta", group_layers=8, policy=MuonPolicy()
    ):
        self.policy = policy
        super().__init__(model)
        self.rows, self.backend, self.group_layers = rows, backend, group_layers
        self.experts = []
        for i, (p, w, peak) in enumerate(self.large):
            shape = matrices(w, bool(i % 2)).shape
            if peak is None or w.grad is not None:
                raise ValueError(
                    "Expected direct Arm D expert gradients with peak buffers"
                )
            momentum = w.new_zeros(shape)
            self.experts.append((p, w, momentum, peak))

    @torch.no_grad()
    def reset_optimizer(self):
        super().reset_optimizer()
        torch._foreach_zero_([m for _, _, m, _ in self.experts])

    def expert_state_dict(self):
        return {"momentum": [m for _, _, m, _ in self.experts]}

    def optimizer_step(self, lr):
        self.update_graph.replay()

    def update(self):
        norm, clip = self.update_dense()
        update_experts(
            self.experts,
            self.lr,
            clip,
            rows=self.rows,
            backend=self.backend,
            group_layers=self.group_layers,
            policy=self.policy,
        )
        self.outer.refresh()
        return norm
