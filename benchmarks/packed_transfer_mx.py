"""Full packed MXFP8 hidden linears for trained E32 and E128 decoder comparator."""

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

import rtx
from rtx._frozen_situ import FrozenMX, _check_inputs, _run
from rtx.autotune.frozen_situ import select_frozen
from rtx.moe import _config_key

from .compare_situ_mx import mx_experts
from .frozen_mx_shared import ROWS, TILES, FrozenMXShared


@dataclass(frozen=True)
class Plan:
    vector: int
    gate: str


PLANS = tuple(Plan(v, tile) for tile in TILES for v in (1, 0))


class MXPool(nn.Module):
    """Share one routed weight pack across all pool sizes and candidate plans."""

    def __init__(self, source, policy, cache):
        super().__init__()
        e, width, hidden = source.down.shape
        if (
            (e, width) not in ((32, 512), (32, 768), (128, 768))
            or hidden != 128
            or source.router.top_k != 4
        ):
            raise ValueError("Expected E32 D512/D768 or E128 D768, H128, top four")
        self.router = deepcopy(source.router).requires_grad_(False)
        self.routed = FrozenMX(source.gate_up, source.down, mx_experts(1, 1024))
        self.shared = FrozenMXShared(source.shared_gate_up, source.shared_down)
        self.keys = {
            (c, v): _config_key(mx_experts(v, c))
            for c in (n * 4 // e for n in ROWS)
            for v in (1, 0)
        }
        self.policy = policy.for_pass()
        self.cache = cache
        self.plans = {}
        self.eval()

    def apply_plan(self, x, ids, weights, inv, plan):
        bank = self.routed
        _check_inputs(x, ids, weights, inv, bank.e, bank.d, bank.g.device, bank.h)
        c = ids.shape[1]
        shape = (x.shape[0], bank.d, bank.e, c, inv.shape[1], bank.h)
        routed = _run(
            shape,
            self.keys[c, plan.vector],
            "situ_frozen_forward",
            [x, bank.g, bank.b, ids, weights, inv, bank.sg, bank.sb],
        )[0]
        return (routed + self.shared(x, plan.gate).float()).bfloat16()

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Expected inference")
        z = x.view(-1, x.shape[-1])
        n = z.shape[0]
        inputs = (z, *self.router(z))
        plan = self.plans.get(n)
        if plan is None:
            if torch.compiler.is_compiling():
                raise RuntimeError("Warm up the inference comparison first")
            plan = select_frozen(
                self.apply_plan,
                inputs,
                PLANS,
                self.policy,
                self.cache,
                f"study_mx_e{self.routed.e}",
                {
                    "shape": [n, self.routed.d, self.routed.e, 4, 128, self.shared.h],
                    "precision": "mxfp8_row",
                },
                reference_plan=PLANS[0],
            )
            self.plans[n] = plan
        return self.apply_plan(*inputs, plan).view_as(x)


@torch.inference_mode(False)
@torch.no_grad()
def prepare(session, model, cache):
    src = deepcopy(model)
    for block, original in zip(src.layers, model.layers, strict=True):
        for name in ("qkv_proj", "out_proj"):
            weight = getattr(original.self_attn, name).weight
            layer = nn.Linear(
                weight.shape[1],
                weight.shape[0],
                bias=False,
                device="meta",
                dtype=weight.dtype,
            )
            layer.weight = weight
            setattr(block.self_attn, name, layer)
        block.mlp = MXPool(original.mlp, session.policy, cache)
    result = session.prepare(
        src.eval(),
        config=rtx.MXFP8WeightOnlyConfig(),
        filter_fn=lambda m, name: name.endswith((".qkv_proj", ".out_proj")),
    )
    if (
        result.lm_head.weight is not result.embed_tokens.weight
        or result.lm_head.weight.data_ptr() == model.lm_head.weight.data_ptr()
        or any(
            not isinstance(module, rtx.MXFP8Linear) or module.weight_mode == "dynamic"
            for b in result.layers
            for module in (b.self_attn.qkv_proj, b.self_attn.out_proj)
        )
    ):
        raise ValueError("Invalid MXFP8 snapshot")
    return result
