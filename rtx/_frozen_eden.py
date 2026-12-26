"""Prepacked inference for the fixed-scale projections and dense SiTU study."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ._frozen_situ import FrozenShared
from .experimental_eden_layers import EdenProjection, _matrix
from .experimental_situ_eden import _aligned, _alloc, _product
from .experimental_situ_moe import _pad


@torch.library.custom_op(
    "rtx_experimental::eden_fixed_operand", mutates_args=(), device_types="cuda"
)
def _fixed_operand(x: Tensor, weight: bool) -> tuple[Tensor, Tensor, Tensor]:
    """Use the training packer with zero tiles on the unused side."""
    from .fp4 import _check_sm12x
    from .kernels.eden_projection import PairPack
    from .kernels.mxfp8_saved import launch

    _check_sm12x(x.device)
    if x.ndim != 2 or not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Expected a contiguous BF16 matrix")
    rows, d = x.shape
    _aligned(rows, d)
    if x.data_ptr() % 16:
        x = x.clone()
    q, s, f = _fixed_operand_fake(x, weight)
    m = 0 if weight else rows
    launch(PairPack(d, True), m, rows - m, x, x, f, q, s, q, s)
    return q, s, f


@_fixed_operand.register_fake
def _fixed_operand_fake(x, weight):
    return (*_alloc(x, *x.shape), x.new_empty(2, dtype=torch.float32))


@dataclass(frozen=True)
class _Plan:
    gate: str
    tile: str
    k128: bool


def _plans(dense, k):
    # A K256 stage needs full 256-column panels. The smaller output
    # tiles have their own fixed staging, independent of this choice.
    tiles = [("plain", not dense)]
    if k % 256 == 0:
        tiles.append(("plain", dense))
    tiles.extend((tile, False) for tile in ("64x128", "64x64"))
    return tuple(
        _Plan(gate, tile, small)
        for tile, small in tiles
        for gate in (("tma", "pingpong") if dense else ("",))
    )


def _select_plan(run, x, k, n, dense, cache, policy, cache_dir):
    """Share identical packed SiTU contexts across dense and MoE callers."""
    m, d = x.shape
    key = (x.device, m)
    plan = cache.get(key)
    if plan is None:
        plans = _plans(dense, k)
        if torch.compiler.is_compiling():
            return plans[0]
        from .autotune.frozen_situ import select_frozen

        plan = select_frozen(
            run,
            (x,),
            plans,
            policy,
            cache_dir,
            "frozen_eden_situ" if dense else "frozen_eden_projection",
            {
                "shape": [m, d, k, n],
                "precision": "nvfp4_row_46" if dense else "nvfp4_fixed_46",
            },
            reference_plan=plans[0],
        )
        cache[key] = plan
    return plan


class FrozenEden(nn.Module):
    def __init__(self, source, policy, cache_dir):
        super().__init__()
        for parameter in source.parameters():
            _matrix(parameter)
            if not parameter.is_cuda:
                raise ValueError("Expected RTX weights on CUDA")
        if type(source) is EdenProjection:
            self.n, self.d = source.weight.shape
            self.k = self.d
            self.shared = None
            q, s, _ = _fixed_operand(source.weight, True)
            self.register_buffer("q", q)
            self.register_buffer("s", s)
        else:
            self.d, self.k = source.down_weight.shape
            self.n = self.d
            self.shared = FrozenShared(source.gate_up_weight, source.down_weight)
        self.policy = policy.for_pass()
        self.cache_dir = cache_dir
        self._plans = {}
        self.eval()

    def train(self, mode=True):
        if mode:
            raise RuntimeError("Frozen Eden is inference only")
        return super().train(False)

    def _apply(self, fn, recurse=True):
        for t in self.buffers():
            if fn(t.new_empty(0)).dtype != t.dtype:
                raise TypeError("Frozen Eden cannot change dtype")
        self._plans.clear()
        return super()._apply(fn, recurse)

    def _run(self, x, plan):
        if self.shared is not None:
            return self.shared(x, plan.gate, plan.tile, plan.k128)
        q, s, f = _fixed_operand(_pad(x), False)
        return _product(q, self.q, s, self.s, f, [], plan.tile, 16, plan.k128)[0][
            : x.shape[0]
        ]

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Frozen Eden requires inference")
        dense = self.shared is not None
        device = self.shared.g.device if dense else self.q.device
        if (
            x.ndim < 2
            or x.shape[-1] != self.d
            or x.dtype != torch.bfloat16
            or x.device != device
            or not x.is_contiguous()
            or not x.numel()
        ):
            raise ValueError(
                "Expected nonempty contiguous BF16 input on the packed device"
            )
        flat = x.view(-1, self.d)
        m = flat.shape[0]
        padded = (m + 127) // 128 * 128
        if padded * max(self.d, self.n, 2 * self.k if dense else 0) >= 2**31:
            raise ValueError("Expected 32-bit element indexing")
        plan = _select_plan(
            self._run,
            flat,
            self.k,
            self.n,
            dense,
            self._plans,
            self.policy,
            self.cache_dir,
        )
        return self._run(flat, plan).view(*x.shape[:-1], self.n)
