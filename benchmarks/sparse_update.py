"""Static sparse trainer. Expert optimizer arithmetic is independent of GEMM format."""

from dataclasses import replace

import torch

from benchmarks.train_moe_convergence import Trainer
from rtx.kernels.expert_adamw import ExpertAdamW, Writeback
from rtx.kernels.mxfp8_saved import launch
from rtx.moe import BalancedMoE


def _routed_parameters(model):
    """Keep VirtualLayer matrices separate. Only the study blocks consume peak buffers."""
    for layer in model.modules():
        if isinstance(layer, BalancedMoE):
            for bank in (layer.gate_up, layer.down):
                for p in bank.parameters():
                    yield layer, None, p
        elif getattr(layer, "precision", None) in ("bf16", "mxfp8", "nvfp4") and all(
            isinstance(getattr(layer, field, None), torch.nn.Parameter)
            for field in ("gu", "down")
        ):
            for field in ("gu", "down"):
                yield layer, field, getattr(layer, field)


class ScaleTrainer(Trainer):
    def __init__(self, model, *, direct_grad=False):
        self.large = []
        self.small = []
        self.outer = None
        self.banks = {}
        if getattr(model, "weight_pack", "forward") == "writeback":
            from benchmarks.sparse_outer import PackedOuter

            self.outer = PackedOuter(model.blocks)
            self.banks = self.outer.banks
        elif getattr(model, "hybrid_outer", False):
            from benchmarks.sparse_outer import OuterScales

            self.outer = OuterScales(model.blocks)
        experts = {}
        for layer, name, p in _routed_parameters(model):
            if (
                p.dtype != torch.bfloat16
                or p.ndim != 2
                or not p.is_contiguous()
                or p.numel() % 1024
                or p.data_ptr() % 8
            ):
                raise ValueError("Expected aligned contiguous BF16 expert matrices")
            peak = None
            if name is not None and layer.precision == "nvfp4":
                if self.outer is None:
                    peak = p.new_empty(p.numel() // 128)
                    layer.register_buffer(name + "_peaks", peak, persistent=False)
                elif not self.banks:
                    peak = getattr(layer, name + "_peaks")
            experts[id(p)] = peak
        if not experts:
            raise ValueError("Expected routed expert parameters")
        super().__init__(model, direct_grad_ids=experts if direct_grad else ())
        for p, m in zip(self.params, self.master, strict=True):
            if id(p) in experts:
                self.large.append((p, m, experts[id(p)]))
            else:
                self.small.append((p, m))
        with torch.no_grad():
            self.write_parameters()
            self.check_peaks()

    def check_peaks(self):
        for p, m, peak in self.large:
            assert torch.equal(p, m.bfloat16())
            if peak is not None:
                assert torch.equal(peak, p.view(-1, 128).abs().amax(1))

    def write_parameters(self):
        torch._foreach_copy_(*zip(*self.small, strict=True))
        for p, m, peak in self.large:
            if id(p) in self.banks:
                launch(
                    Writeback(pack_k=p.size(1)), p.numel(), 1, m, p, *self.banks[id(p)]
                )
            elif peak is None:
                p.copy_(m)
            else:
                launch(Writeback(), p.numel(), 1, m, p, peak)
        if self.outer is not None:
            self.outer.refresh()
            self.outer.check()


class FusedTrainer(ScaleTrainer):
    """Single captured shape. All experts participate and share a step count."""

    moment_dtype = torch.float32

    def __init__(self, model):
        super().__init__(model, direct_grad=True)
        for _, m, _ in self.large:
            assert m.grad is None
            self.opt.state[m] = {
                "step": torch.zeros_like(self.lr),
                "exp_avg": torch.zeros_like(m, dtype=self.moment_dtype),
                "exp_avg_sq": torch.zeros_like(m, dtype=self.moment_dtype),
            }

    def publish_gradients(self):
        torch._foreach_copy_(
            [m.grad for _, m in self.small], [p.grad for p, _ in self.small]
        )
        # Use the graph-owned contiguous BF16 gradients directly. This study
        # has one static pool and does not accumulate across microbatches.
        if self.graphs:
            raise ValueError("FusedTrainer expects one static graph")
        for p, _, _ in self.large:
            assert p.grad.is_contiguous() and p.grad.data_ptr() % 8 == 0

    def update(self):
        small = [m.grad for _, m in self.small]
        large = [p.grad for p, _, _ in self.large]
        norms = torch._foreach_norm(small, 2) + torch._foreach_norm(
            large, 2, dtype=torch.float32
        )
        norm = torch.linalg.vector_norm(torch.stack(norms))
        clip = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        torch._foreach_mul_(small, clip)
        self.opt.step()
        torch._foreach_copy_(*zip(*self.small, strict=True))
        steps = [self.opt.state[m]["step"] for _, m, _ in self.large]
        torch._foreach_add_(steps, 1.0)
        step = steps[0]
        scalars = torch.stack(
            (
                clip,
                self.lr * 0.1,
                self.lr / (1.0 - 0.9**step),
                (1.0 - 0.95**step).sqrt(),
            )
        )
        for p, m, peak in self.large:
            state = self.opt.state[m]
            bank = self.banks.get(id(p))
            launch(
                ExpertAdamW(
                    collect_peaks=peak is not None,
                    pack_k=p.size(1) if bank is not None else 0,
                ),
                p.numel(),
                1,
                m,
                p.grad,
                state["exp_avg"],
                state["exp_avg_sq"],
                p,
                scalars,
                *(bank if bank is not None else (peak,) if peak is not None else ()),
            )
        if self.outer is not None:
            self.outer.refresh()
        return norm


class CompactTrainer(FusedTrainer):
    """Only expert moments use BF16 storage. Updates and master weights stay FP32."""

    moment_dtype = torch.bfloat16


def configure_study(
    model,
    arm,
    *,
    outer_scales="current",
    weight_pack="forward",
    rms_pack=False,
    fast_backward=False,
    bf16_residual_grad=False,
):
    if bf16_residual_grad and not fast_backward:
        raise ValueError("BF16 residual gradients require the specialized backward")
    if (rms_pack or fast_backward) and outer_scales != "hybrid":
        raise ValueError(
            "Fused RMS packing and specialized backward require hybrid scaling"
        )
    if weight_pack not in ("forward", "writeback"):
        raise ValueError("Unknown weight packing mode")
    if weight_pack == "writeback" and (
        outer_scales != "hybrid"
        or any(
            getattr(b, "swiglu_pack", "separate") != "separate" for b in model.blocks
        )
    ):
        raise ValueError(
            "Writeback packing requires hybrid scaling and separate product packing"
        )
    model.weight_pack = weight_pack
    if outer_scales not in ("current", "hybrid"):
        raise ValueError("Expected current or hybrid outer scales")
    if outer_scales == "hybrid":
        if arm not in ("compact", "wide") or any(
            b.precision != "nvfp4" for b in model.blocks
        ):
            raise ValueError(
                "Hybrid scales require NVFP4 experts and wide or compact execution"
            )
        model.hybrid_outer = True
    if arm not in ("reference", "columns", "scales", "dot", "fused", "wide", "compact"):
        raise ValueError(f"Unknown execution recipe {arm}")
    if arm in ("scales", "dot") and any(b.precision != "nvfp4" for b in model.blocks):
        raise ValueError(f"{arm} requires NVFP4 experts")
    for block in model.blocks:
        block.rms_pack = rms_pack
        block.fast_backward = fast_backward
        block.bf16_residual_grad = bf16_residual_grad
        block.route_dot = arm == "dot"
        router = block.router
        router.config = replace(
            router.config,
            flat_row_backend="warp" if arm == "reference" else "warp_cached",
            qb_backend="native_warp_wide"
            if arm in ("wide", "compact")
            else "native_warp",
        )
        router._refresh_selection_spec()
    return (
        CompactTrainer
        if arm == "compact"
        else FusedTrainer
        if arm in ("fused", "wide")
        else ScaleTrainer
        if arm in ("scales", "dot")
        else Trainer
    )
