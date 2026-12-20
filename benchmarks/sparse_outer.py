"""Writeback-time scales for the static D768 NVFP4 encoder."""

import math

import torch


def factors(gamma, gu_peaks, down_peaks):
    # An affine RMSNorm output is bounded by sqrt(D) * max(abs(gamma)).
    # Leave 1% headroom for FP32 reduction and BF16 output rounding.
    bound = gamma.abs().amax(1) * (math.sqrt(gamma.shape[1]) * 1.01)
    maxima = torch.stack(
        (bound.clamp_min(84.0), gu_peaks.amax(1).float(), down_peaks.amax(1).float()),
        dim=1,
    )
    target = (maxima / 2688.0).clamp_min(torch.finfo(torch.float32).tiny)
    scales = torch.where(maxima > 0, torch.exp2(torch.ceil(torch.log2(target))), 1.0)
    return scales, maxima


def _refresh(gamma, gu_peaks, down_peaks, scales, violations):
    values, maxima = factors(torch.stack(gamma), gu_peaks, down_peaks)
    scales.copy_(values)
    # Sticky device counters survive CUDA graph replay. No host sync per step.
    violations.add_(~(torch.isfinite(maxima) & (maxima <= values * 2688.0)))


class OuterScales:
    """Own batched peak buffers, with stable per-block views for graph replay."""

    def __init__(self, blocks, *, compile_update=True):
        if any(hasattr(b, "gu_packed") for b in blocks):
            raise ValueError(
                "Use a fresh model when switching from writeback to forward packing"
            )
        self.gamma = tuple(b.mid.weight for b in blocks)
        device = self.gamma[0].device
        self.scales = torch.empty((len(blocks), 3), device=device, dtype=torch.float32)
        self.violations = torch.zeros_like(self.scales, dtype=torch.int32)
        self.peaks = {}
        for name in ("gu", "down"):
            first = getattr(blocks[0], name)
            storage = first.new_empty((len(blocks), first.numel() // 128))
            self.peaks[name] = storage
            for block, buf in zip(blocks, storage, strict=True):
                p = getattr(block, name)
                if p.shape != first.shape or p.numel() % 128:
                    raise ValueError("Expected uniform aligned expert matrices")
                block.register_buffer(name + "_peaks", buf, persistent=False)
        for block, row in zip(blocks, self.scales, strict=True):
            block.register_buffer("nvfp4_outer", row, persistent=False)
        self.update = (
            torch.compile(
                _refresh,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            if compile_update
            else _refresh
        )

    @torch.no_grad()
    def refresh(self):
        self.update(
            self.gamma,
            self.peaks["gu"],
            self.peaks["down"],
            self.scales,
            self.violations,
        )

    def check(self):
        if self.violations.any().item():
            raise FloatingPointError(
                f"Invalid NVFP4 scale ranges [X, GU, down]: {self.violations.tolist()}"
            )


@torch.no_grad()
def prepare_evaluation(model, *, weight_pack="forward"):
    if weight_pack == "writeback":
        state = PackedOuter(model.blocks, compile_update=False)
        state.rebuild(model.blocks)
        return state
    if weight_pack != "forward":
        raise ValueError("Unknown weight packing mode")
    # Install only after state_dict load and device placement. Evaluation has
    # no optimizer, so reduce the restored BF16 weights once.
    state = OuterScales(model.blocks, compile_update=False)
    for name, peaks in state.peaks.items():
        for block, dest in zip(model.blocks, peaks, strict=True):
            dest.copy_(getattr(block, name).view(-1, 128).abs().amax(1))
    state.refresh()
    state.check()
    return state


def _refresh_input(gamma, scales, violations):
    bound = torch.stack(gamma).abs().amax(1) * (math.sqrt(gamma[0].numel()) * 1.01)
    values = torch.exp2(torch.ceil(torch.log2(bound.clamp_min(84.0) / 2688.0)))
    scales[:, 0].copy_(values)
    violations[:, 0].add_(~(torch.isfinite(bound) & (bound <= values * 2688.0)))


class PackedOuter(OuterScales):
    """Static NVFP4 study only. Model owns the derived buffers across replays."""

    def __init__(self, blocks, *, compile_update=True):
        from rtx.kernels.expert_adamw import WEIGHT_SCALE

        self.gamma = tuple(b.mid.weight for b in blocks)
        device = self.gamma[0].device
        self.scales = torch.full(
            (len(blocks), 3), WEIGHT_SCALE, dtype=torch.float32, device=device
        )
        self.violations = torch.zeros_like(self.scales, dtype=torch.int32)
        self.banks = {}
        for block, row, flags in zip(blocks, self.scales, self.violations, strict=True):
            block.register_buffer("nvfp4_outer", row, persistent=False)
            for index, name in enumerate(("gu", "down"), start=1):
                p = getattr(block, name)
                if (
                    p.ndim != 2
                    or p.dtype != torch.bfloat16
                    or not p.is_contiguous()
                    or p.device != device
                    or p.size(0) % 128
                    or p.size(1) % 128
                    or p.numel() >= 2**31
                    or p.numel() == 0
                ):
                    raise ValueError(
                        "Expected complete contiguous 128-tile BF16 expert weights"
                    )
                n, k = p.shape
                data = p.new_empty((n, k // 2), dtype=torch.uint8)
                scales = p.new_empty(
                    (n // 128, k // 128, 1024), dtype=torch.float8_e4m3fn
                )
                block.register_buffer(name + "_packed", data, persistent=False)
                block.register_buffer(name + "_scales", scales, persistent=False)
                self.banks[id(p)] = (data, scales, flags[index : index + 1])
        self.update = (
            torch.compile(
                _refresh_input,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
            if compile_update
            else _refresh_input
        )

    @torch.no_grad()
    def refresh(self):
        self.update(self.gamma, self.scales, self.violations)

    @torch.no_grad()
    def rebuild(self, blocks):
        from rtx.kernels.expert_adamw import Writeback
        from rtx.kernels.mxfp8_saved import launch

        for b in blocks:
            for p in (b.gu, b.down):
                launch(
                    Writeback(pack_k=p.size(1)),
                    p.numel(),
                    1,
                    p.float(),
                    p,
                    *self.banks[id(p)],
                )
        self.refresh()
        self.check()
