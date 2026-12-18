"""Single-process diagnostic for the packed ViT. Run with a private compiler cache.

The benchmark captures an alternate gate/up epilogue into a CUDA graph. It
uses existing kernels under temporary Python hooks and never changes RTX
dispatch in a caller. It expects the prequant schedules from this study.
"""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx import mlp
from rtx._glu_saved import _product_grad, _packed_product_grad
from rtx._mlp_forward import _allocate
from rtx.kernels.mxfp8 import MXFP8Problem
from rtx.kernels.mxfp8_gemm import compile_mxfp8_gemm
from rtx.kernels.mxfp8_glu_prequant import compile_prequant_glu
from rtx.kernels.mxfp8_quant import compile_mxfp8_dual_quant, compile_mxfp8_quant
from benchmarks.compiled_packed_imagenette import OPTIONS, build
from benchmarks.probe_packed_imagenette import compare, install_resized, load_model
from benchmarks.train_packed_imagenette import Images, stage, loss_fn

try:
    from paired_bench import measure
except ModuleNotFoundError:
    from benchmarks.profile_transformer_stack import paired as measure


@contextmanager
def retain(state):
    # Only during warmed capture, one forward per untied weight before backward.
    pending = {}
    counts = [0, 0]

    def forward(x, w, down, activation, c, y, *, config_key, return_hidden):
        assert return_hidden and activation == "silu" and c.gate_backend == c.down_backend == "prequant"
        m, k = x.shape
        n = w.shape[0]
        o, h = down.shape
        assert n == 2*h and k == o == 512 and h == 1024
        data, codes, (qx, qw, sx, sw), (qd, sd) = _allocate(x, w, down, c)
        p = c.gate_prequant
        assert p.quant_launches == "dual"
        compile_mxfp8_dual_quant(m, n, k, p.quant, p.resolved_weight_quant().scale_layout,
            interleave_weight=True, _byte_scales=True)(x, w, qx, qw, sx, sw)
        cfg = replace(p.gemm, glu_silu_math=c.gate_up.glu_silu_math)
        if state == "bf16":
            saved = x.new_empty((m, n))
        else:
            assert state == "mxfp8"
            saved = (data.new_empty((2*m, h)), codes.new_empty((2*m, h//32)))
        compile_prequant_glu(MXFP8Problem(m, n, k), cfg, activation, "mxfp8",
                             _byte_scales=True, save_gu=state)(qx, qw, sx, sw, data, (codes, saved))
        compile_mxfp8_quant(o, h, c.down_quant, _byte_scales=True)(down, qd, sd)
        compile_mxfp8_gemm(MXFP8Problem(m, o, h), c.down_gemm, _byte_scales=True)(data, qd, codes, sd, y)
        assert w.data_ptr() not in pending
        pending[w.data_ptr()] = saved
        counts[0] += 1
        return data, codes

    def derivative(x, w, dh, activation, key):
        saved = pending.pop(w.data_ptr())
        counts[1] += 1
        if state == "bf16":
            return _product_grad(saved, dh, activation)
        values, codes = saved
        return _packed_product_grad(values.view(torch.uint8), codes, dh, activation)

    with patch.object(mlp, "_run_forward", forward), patch.object(mlp, "_derivative_launch", derivative):
        yield counts
    if pending or counts[0] != counts[1] or not counts[0]:
        raise RuntimeError(f"incomplete saved preactivation path {counts}")


def inputs_from_checkpoint(snapshot, batch):
    master, _ = load_model(snapshot)
    for layer in master.modules():
        if isinstance(layer, (torch.nn.Linear, rtx.MXFP8MLP)) and layer is not master.head:
            layer.bfloat16()
    sample = {}

    def hook(layer, args, y):
        sample["x"] = args[0].detach()
        y.retain_grad()
        sample["y"] = y

    target = master.blocks[2].mlp
    handle = target.register_forward_hook(hook)
    loss_fn(master(batch, None, bf16_stream=True), batch[-1]).backward()
    handle.remove()
    return sample["x"], sample["y"].grad.detach(), target


def slice_or_repeat(x, tokens):
    return x.repeat((tokens + len(x) - 1) // len(x), 1)[:tokens].contiguous()


def capture_mlp(layer, x, dy, state):
    def fn():
        layer.zero_grad(set_to_none=True)
        x.grad = None
        y = layer(x)
        y.backward(dy)
        return y.detach(), x.grad, layer.gate_up_weight.grad, layer.down_weight.grad

    graph = torch.cuda.CUDAGraph()
    with retain(state) if state else nullcontext():
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        graph.capture_begin(capture_error_mode="thread_local")
        try:
            values = fn()
        finally:
            graph.capture_end()
    graph.replay()
    return graph, values


class Gelu(torch.nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        params = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        self.gate_up_weight = torch.nn.Parameter(params["blocks.2.fc.weight"].bfloat16().cuda())
        self.down_weight = torch.nn.Parameter(params["blocks.2.down.weight"].bfloat16().cuda())

    def forward(self, x):
        f = torch.nn.functional
        return f.linear(f.gelu(f.linear(x, self.gate_up_weight)), self.down_weight)


class DenseSwiGLU(torch.nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.gate_up_weight = torch.nn.Parameter(layer.gate_up_weight.detach().clone())
        self.down_weight = torch.nn.Parameter(layer.down_weight.detach().clone())

    def forward(self, x):
        f = torch.nn.functional
        gate, up = f.linear(x, self.gate_up_weight).chunk(2, dim=-1)
        return f.linear(f.silu(gate) * up, self.down_weight)


def micro(snapshot, images, desc, args):
    x0, dy0, layer = inputs_from_checkpoint(snapshot, images.batch(*desc[:3]))
    x = slice_or_repeat(x0, args.tokens).requires_grad_()
    dy = slice_or_repeat(dy0, args.tokens)
    layer.config = mlp._parse(args.plan.read_text())
    if args.gelu or args.dense:
        # Same input and upstream gradient. Different trained functions with
        # equal projection parameter counts. Compare speed, not gradient error.
        dense = Gelu(args.gelu) if args.gelu else DenseSwiGLU(layer)
        a = torch.compile(dense, fullgraph=True, dynamic=False, options=OPTIONS)
        b = torch.compile(layer, fullgraph=True, dynamic=False, options=OPTIONS)
        left, ref = capture_mlp(a, x, dy, None)
        right, alt = capture_mlp(b, x, dy, None)
        if not all(t.isfinite().all() for t in (*ref, *alt)):
            raise ArithmeticError("Nonfinite MLP results")
        return measure(left.replay, right.replay, metadata=dict(case="architecture", tokens=len(x),
                       A="gelu" if args.gelu else "bf16_swiglu", B="mxfp8_swiglu"))
    baseline, ref = capture_mlp(layer, x, dy, None)
    saved, alt = capture_mlp(layer, x, dy, args.state)
    checks = {name: compare(a, b) for name, a, b in zip(("y", "dx", "dgate", "ddown"), ref, alt, strict=True)}
    torch.testing.assert_close(ref[0], alt[0], atol=0, rtol=0)
    if any(m["cosine"] < .98 for m in checks.values()):
        raise RuntimeError(checks)
    print(checks, flush=True)
    return measure(baseline.replay, saved.replay,
                   metadata=dict(case="mlp", tokens=len(x), checks=checks, A="product", B=args.state))


@torch.library.custom_op("vit_diagnostic::aligned_grad", mutates_args=())
def aligned_grad(x: torch.Tensor, w: torch.Tensor, down: torch.Tensor, dy: torch.Tensor,
                 data: torch.Tensor, codes: torch.Tensor, token: torch.Tensor,
                 activation: str, key: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from rtx._saved_mlp import _saved_backward
    def pad(t):
        return torch.nn.functional.pad(t, (0, 0, 0, 32))
    dx, dg, dd = _saved_backward(pad(x), w, down, pad(dy), pad(data), pad(codes), token,
                                 activation, key, True, True, True)
    return dx[:len(x)], dg, dd


@aligned_grad.register_fake
def fake_aligned(x, w, down, dy, data, codes, token, activation, key):
    return torch.empty_like(x), torch.empty_like(w), torch.empty_like(down)


@contextmanager
def aligned_mlp():
    from rtx import _saved_mlp
    backward, down_only = _saved_mlp._static_grads

    def aligned(x, w, down, dy, data, codes, token, activation, key, *needs):
        assert x.size(0) == 14176 and codes is not None and all(needs)
        return aligned_grad(x, w, down, dy, data, codes, token, activation, key)

    with patch.object(_saved_mlp, "_static_grads", (aligned, down_only)):
        yield


def full(snapshot, images, desc, args):
    inputs = tuple(t.clone() for t in images.batch(*desc[:3]))
    snapshot["mlp_config"] = json.loads(args.plan.read_text())
    arms = {"A": build(snapshot, inputs, None, None)}
    if args.pad_plan:
        assert args.tokens == 14176
        snapshot["mlp_config"] = json.loads(args.pad_plan.read_text())
        with aligned_mlp():
            arms["B"] = build(snapshot, inputs, None, None)
    else:
        with retain(args.state) as counts:
            arms["B"] = build(snapshot, inputs, None, None)
        assert counts == [24, 24], counts
    checks = {arm: v[3]() for arm, v in arms.items()}
    torch.testing.assert_close(arms["A"][2][1], arms["B"][2][1], atol=0, rtol=0)
    print(checks, flush=True)

    def train(arm):
        stage(inputs, images, desc)
        arms[arm][1].replay()

    if args.trace:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStart()
        for arm in arms:
            arms[arm][0]()
            torch.cuda.synchronize()
            with torch.cuda.nvtx.range("step/" + arm):
                train(arm)
                torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        return dict(summary=dict(checks=checks))
    return measure(lambda: train("A"), lambda: train("B"), prepare=lambda arm: arms[arm][0](),
                   metadata=dict(case="classifier", tokens=len(inputs[0]), checks=checks,
                                 A="product", B="pad32" if args.pad_plan else args.state))


def main(args):
    images = Images(args.data)
    install_resized(images)
    ids, _, aug, size = next(images.epoch(98326))
    desc = ids, -1 if args.tokens == 14176 else 0, aug, size
    snapshot = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if args.full and args.tokens not in (14176, 16384):
        raise ValueError("classifier requires a real pack")
    result = (full if args.full else micro)(snapshot, images, desc, args)
    result["plan"] = json.loads(args.plan.read_text())
    if args.pad_plan:
        result["pad_plan"] = json.loads(args.pad_plan.read_text())
    args.output.write_text(json.dumps(result, allow_nan=False))
    print(result["summary"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "checkpoint", "plan", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--tokens", type=int, required=True)
    p.add_argument("--state", choices=("bf16", "mxfp8"), default="bf16")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_true")
    mode.add_argument("--dense", action="store_true", help="Compare with standard BF16 SwiGLU")
    mode.add_argument("--gelu", type=Path, help="Compare with the original GELU checkpoint")
    p.add_argument("--pad-plan", type=Path, help="Pad only the MLP from 14,176 to 14,208 rows")
    p.add_argument("--trace", action="store_true")
    args = p.parse_args()
    if (args.trace or args.pad_plan) and not args.full:
        p.error("--trace and --pad-plan require --full")
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    with torch.cuda.stream(torch.cuda.Stream()):
        main(args)
