"""All-MXFP8 hidden linears for D512 and D1024 SiTU controls."""

import json
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from pathlib import Path

import torch
from torch import Tensor, nn

import rtx
from rtx import _mlp_forward
from rtx.autotune.frozen_situ import select_frozen
from rtx.experimental_mxfp8_glu import _key, _policy, _validate_buffers

from . import trained_eden_inference as dense
from .frozen_mx_shared import FP8, TILES
from .trained_moe_prefill import RECIPE

D, H = 512, 1280


def load(root, board):
    # The writer predates later kernel edits. Match its recorded source and
    # master digest, then verify both restored readouts under today's code.
    s = dense.snap
    seed = 711 + board
    meta = json.loads((dense.OUT / f"setup{board}.json").read_text())["meta"]
    args, ids = s.saved.parameters(root, "mx", s.saved.TOKENS)
    model, forward, init = s.model_for(args, seed, ids)
    blob = torch.load(
        root / f"base-{seed}-2800.pt", map_location="cpu", weights_only=True
    )
    proof = json.loads((root / f"base-{seed}.json").read_text())
    if (
        proof["source"] != sha256(Path(s.saved.__file__).read_bytes()).hexdigest()
        or proof["checks"] != 31
    ):
        raise ValueError("Snapshot writer changed")
    if (blob["step"], blob["seed"], blob["arm"], blob["board"], blob["source"]) != (
        2800,
        seed,
        "base",
        s.saved.board(),
        meta["source"],
    ):
        raise ValueError("Wrong snapshot or device")
    assert meta["torch"] == str(torch.__version__) and meta["board"] == blob["board"]
    assert (
        init["tokens_hash"] == blob["tokens_hash"] == meta["tokens"] == proof["stream"]
    )
    assert init["init_hash"] == blob["init_hash"] == proof["init"]
    assert init["validation_hash"] == meta["validation"]
    assert blob["names"] == [n for n, _ in model.named_parameters()]
    assert s.digest(blob["masters"]) == blob["master_hash"] == meta["master"]
    torch._foreach_copy_(list(model.parameters()), [p.cuda() for p in blob["masters"]])
    assert s.digest(model.parameters()) == blob["bf16_hash"]
    log = json.loads(s.study.path(root, "base", seed).read_text())
    s.study.checked(
        log,
        s.study.NAME,
        "muon",
        "fixed",
        seed,
        identity=RECIPE,
        steps=s.study.STEPS,
        mlp_arm="fixed",
    )
    held = ids[s.study.STEPS :]
    model.eval()
    for label, mode in (("native", "fixed"), ("common", "bf16")):
        for module in model.modules():
            if isinstance(module, (s.Crossover, s.study.train.StackSiTU)):
                module.mode = mode
        loss, acc = (
            torch.stack([torch.stack(forward(t)) for t in held]).mean(0).tolist()
        )
        assert (
            {"loss": loss, "accuracy": acc}
            == meta["original"][label]
            == log["records"][28][label]
        )
    for layer in model.layers:
        layer.mlp = layer.mlp.source
        for name in ("qkv_proj", "out_proj"):
            w = getattr(layer.self_attn, name).weight
            linear = nn.Linear(D, w.shape[0], bias=False, dtype=w.dtype, device="meta")
            linear.weight = w
            setattr(layer.self_attn, name, linear)
    return model.eval(), held, meta


@dataclass(frozen=True)
class Tile:
    gate: str


def config(m, tile, width=D, hidden=H):
    if (
        tile not in TILES
        or m not in (128, 512, 4096, 8192)
        or (width, hidden) not in ((512, 1280), (1024, 2560))
    ):
        raise ValueError("Expected a trained D512 H1280 or D1024 H2560 prefill shape")
    args = 8192, width, hidden, width, tile
    if reason := _mlp_forward._rejection(_key(*args), m, 2 * hidden, width, width):
        raise ValueError(reason)
    c = _policy(*args)
    assert c.gate_backend == c.down_backend == "prequant"
    assert all(
        q.scale_layout == "row_major"
        for q in (
            c.gate_prequant.quant,
            c.gate_prequant.resolved_weight_quant(),
            c.down_quant,
        )
    )
    return c


@torch.library.custom_op(
    "rtx_experimental::dense_prefill_mx", mutates_args=("out",), device_types="cuda"
)
def _execute(x: Tensor, weights: list[Tensor], out: list[Tensor], tile: str) -> None:
    from rtx.kernels.mxfp8 import MXFP8Problem
    from rtx.kernels.mxfp8_gemm import compile_mxfp8_gemm
    from rtx.kernels.mxfp8_glu_prequant import compile_prequant_glu
    from rtx.kernels.mxfp8_quant import compile_mxfp8_quant

    m = x.shape[0]
    width, hidden = weights[2].shape
    c = config(m, tile, width, hidden)
    u = torch.uint8
    _validate_buffers(
        x,
        [x, *weights, *out],
        [
            ((m, width), torch.bfloat16),
            ((2 * hidden, width), FP8),
            ((2 * hidden, width // 32), u),
            ((width, hidden), FP8),
            ((width, hidden // 32), u),
            ((m, width), FP8),
            ((m, width // 32), u),
            ((m, hidden), FP8),
            ((m, hidden // 32), u),
            ((m, width), torch.bfloat16),
        ],
    )
    g, sg, w, sw = weights
    q, sq, z, sz, y = out
    gate = c.gate_prequant
    with torch.cuda.device(x.device):
        compile_mxfp8_quant(m, width, gate.quant, _byte_scales=True)(x, q, sq)
        gemm = replace(gate.gemm, glu_silu_math=c.gate_up.glu_silu_math)
        compile_prequant_glu(
            MXFP8Problem(m, 2 * hidden, width), gemm, "situ", "mxfp8", _byte_scales=True
        )(q, g, sq, sg, z, sz)
        compile_mxfp8_gemm(
            MXFP8Problem(m, width, hidden), c.down_gemm, _byte_scales=True
        )(z, w, sz, sw, y)


@_execute.register_fake
def _fake(x, weights, out, tile):
    pass


class FrozenDense(nn.Module):
    def __init__(self, mlp, policy, cache):
        super().__init__()
        from rtx.kernels.mxfp8_quant import compile_mxfp8_quant

        width, hidden = self.dims = tuple(mlp.down_proj.weight.shape)
        _validate_buffers(
            mlp.gate_up_proj.weight,
            [mlp.gate_up_proj.weight, mlp.down_proj.weight],
            [((2 * hidden, width), torch.bfloat16), ((width, hidden), torch.bfloat16)],
        )
        self.policy, self.cache, self.plans = policy.for_pass(), cache, {}
        c = config(8192, TILES[0], width, hidden)
        for name, proj, quant in (
            ("g", mlp.gate_up_proj, c.gate_prequant.resolved_weight_quant()),
            ("w", mlp.down_proj, c.down_quant),
        ):
            w = proj.weight
            q = torch.empty_like(w, dtype=FP8)
            s = w.new_empty((w.shape[0], w.shape[1] // 32), dtype=torch.uint8)
            compile_mxfp8_quant(
                *w.shape, quant, interleave_rows=name == "g", _byte_scales=True
            )(w, q, s)
            self.register_buffer(name, q)
            self.register_buffer("s" + name, s)
        self.eval()

    def apply_plan(self, x, plan):
        width, hidden = self.dims
        m = x.shape[0]
        y = torch.empty_like(x)
        scratch = [
            x.new_empty((m, n), dtype=t)
            for n, t in (
                (width, FP8),
                (width // 32, torch.uint8),
                (hidden, FP8),
                (hidden // 32, torch.uint8),
            )
        ]
        _execute(x, [self.g, self.sg, self.w, self.sw], [*scratch, y], plan.gate)
        return y

    def forward(self, x):
        if self.training or torch.is_grad_enabled():
            raise RuntimeError("Expected inference")
        width, hidden = self.dims
        flat = x.view(-1, width)
        m = len(flat)
        if m not in self.plans:
            if torch.compiler.is_compiling():
                raise RuntimeError("Warm each shape first")
            plans = tuple(map(Tile, TILES))
            self.plans[m] = select_frozen(
                self.apply_plan,
                (flat,),
                plans,
                self.policy,
                self.cache,
                "study_dense_mx",
                {"shape": [m, width, hidden], "precision": "mxfp8_row"},
                reference_plan=plans[0],
            )
        return self.apply_plan(flat, self.plans[m]).view_as(x)


@torch.inference_mode(False)
@torch.no_grad()
def prepare(session, model, mode, cache):
    if mode != "mx":
        return dense.prepare(session, model, mode)
    src = deepcopy(model)
    for layer in src.layers:
        layer.mlp = FrozenDense(layer.mlp, session.policy, cache)
    net = session.prepare(
        src,
        config=rtx.MXFP8WeightOnlyConfig(),
        filter_fn=lambda m, name: name.endswith((".qkv_proj", ".out_proj")),
    )
    assert net.lm_head.weight is net.embed_tokens.weight
    assert all(not list(b.mlp.parameters()) for b in net.layers)
    assert all(
        isinstance(m, rtx.MXFP8Linear) and m.weight_mode != "dynamic"
        for m in dense.targets(net)
    )
    return net
