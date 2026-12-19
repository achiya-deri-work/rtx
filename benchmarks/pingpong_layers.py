"""Matched RTX layer comparisons including packing, gradient preparation and reduction."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import torch

import rtx
from benchmarks.cute49_trials import graph, measure, observe
from rtx.autotune.pingpong import backward, experts, mlp
from rtx.configs.pingpong import pingpong_config
from rtx.kernels.mxfp8 import MXFP8Problem


def linear(m, k, n, arm, fp4, regional=False):
    from rtx._bwd_search import native_decomposed_leg
    from rtx.fp8 import DEFAULT_MXFP8_PREQUANT_CONFIG
    from rtx.kernels.mxfp8_bwd import MXFP8BwdConfig
    from rtx.nvfp4_inference_autotune import _NATIVE_DYNAMIC_ANCHOR

    back = MXFP8BwdConfig()
    back = replace(
        back,
        dx=native_decomposed_leg(back.dx, MXFP8Problem(m, k, n)),
        dw=native_decomposed_leg(back.dw, MXFP8Problem(n, k, m)),
    )
    assert back.implementation_rejection(MXFP8Problem(m, n, k)) is None
    cfg = _NATIVE_DYNAMIC_ANCHOR if fp4 else DEFAULT_MXFP8_PREQUANT_CONFIG
    if fp4:
        cfg = replace(
            cfg,
            gemm=rtx.NVFP4GemmConfig(
                scale_layout="mma128",
                scale_role="tma",
                atom_layout_m=4,
                stages=3,
                store_vec=2,
            ),
        )
    if regional:
        from rtx.nvfp4_inference_autotune import preferred_jit_row_region_config

        cfg = preferred_jit_row_region_config(MXFP8Problem(m, n, k))
    if arm:
        cfg = replace(
            cfg,
            gemm=pingpong_config(
                fp4=fp4, fragment=regional, tile_k=256 if fp4 else 128
            ),
        )
        back = backward(back, include_dw=arm == "all")
    cls = rtx.NVFP4Linear if fp4 else rtx.MXFP8Linear
    return cls(
        k,
        n,
        device="cuda",
        autotune="off",
        dynamic_config=cfg,
        backward_config=back,
        **({"scaling": "jit_row_region" if regional else "current"} if fp4 else {}),
    )


def swiglu(x, k, h, arm):
    from rtx.autotune.mlp import make_mlp_adapter, mlp_structural_seeds

    mod = rtx.MXFP8MLP(k, h, device="cuda", backward_state="mxfp8")
    adapter = make_mlp_adapter(x, *mod.parameters(), backward_state="mxfp8")
    cfg = mlp_structural_seeds(adapter, "mxfp8", "train")[0]
    mod.config = mlp(cfg, forward=arm != "dx", gate=arm == "gate") if arm else cfg
    assert adapter.rejection(mod.config) is None, adapter.rejection(mod.config)
    return mod


def moe(x, k, h, arm):
    from rtx.autotune.moe import rejection
    from rtx.moe import DEFAULT_MOE_CONFIG

    shape = (x.size(0), k, 36, x.size(0) // 6, 6, h)
    c = DEFAULT_MOE_CONFIG
    c = replace(
        c,
        prepared=replace(
            c.prepared,
            recompute=replace(c.prepared.recompute, glu_grad_store="exchange"),
            backward_preparation="joint",
            input_preparation="quantize_once",
        ),
    )
    if arm:
        c = experts(
            c,
            gate=arm == "gate",
            stages=None if arm != "dx" else ("gate_dx", "down_dx", "down"),
        )
    assert rejection(c, shape) is None, rejection(c, shape)
    return rtx.BalancedMoE(
        k,
        36,
        h,
        top_k=6,
        shared_hidden_features=128,
        num_shared_experts=0,
        device="cuda",
        config=c,
        autotune="off",
        router_options={"autotune": "off"},
    )


def run(kind, shape, arm, quick):
    m, k, h = shape
    torch.manual_seed(498)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(
        (m, h if kind in ("mx", "fp4", "region") else k), device="cuda", dtype=x.dtype
    )
    owners = []
    graphs = {}
    for label, mode in (("base", None), ("pingpong", arm)):
        torch.manual_seed(817)
        if kind == "mlp":
            model = swiglu(x, k, h, mode)
        elif kind == "moe":
            model = moe(x, k, h, mode)
        else:
            model = linear(m, k, h, mode, kind != "mx", kind == "region")
        if owners:
            model.load_state_dict(owners[0][0].state_dict())
        compiled = torch.compile(
            model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        params = (x, *model.parameters())
        results = []

        def step(compiled=compiled, params=params, results=results):
            y = compiled(x)
            results[:] = [y, *torch.autograd.grad(y, params, dy)]

        graphs[label] = graph(step)
        owners.append((model, compiled, results))
    for i in range(2):
        if i:
            with torch.no_grad():
                x.normal_()
                dy.normal_()
        for g in graphs.values():
            g.replay()
        torch.testing.assert_close(owners[0][2], owners[1][2], atol=0, rtol=0)
        if i == 0:
            ref = owners[0][2][0].clone()
        else:
            assert not torch.equal(owners[0][2][0], ref)
    if quick:
        return measure(graphs, 2, True)
    try:
        from paired_bench import measure as paired
    except ModuleNotFoundError as exc:
        if exc.name != "paired_bench":
            raise
        return measure(graphs, 2, False)

    return paired(
        graphs["base"].replay,
        graphs["pingpong"].replay,
        metadata={
            "kind": kind,
            "shape": shape,
            "arm": arm,
            "steps_per_replay": 8,
            "seed": 817,
            "command": "python -m benchmarks.pingpong_layers "
            + kind
            + " OUTPUT --arm "
            + arm,
        },
        repeats=2,
        observe=observe,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=("mx", "fp4", "mlp", "moe", "region"))
    p.add_argument("output", type=Path)
    p.add_argument("--arm", choices=("all", "dx", "gate"), default="all")
    p.add_argument("--quick", action="store_true")
    args = p.parse_args()
    cases = [(2048, 768, 2048), (8192, 1536, 4096), (16384, 768, 2048)]
    if args.kind == "moe":
        cases = [(9216, 768, 128), (3072, 768, 384)]
    data = {}
    for shape in cases:
        torch._dynamo.reset()
        with torch.cuda.stream(torch.cuda.Stream()):
            record = run(args.kind, shape, args.arm, args.quick)
        data[str(shape)] = record
        print(shape, record.get("speedup", record.get("summary")), flush=True)
        args.output.write_text(json.dumps(data, indent=2) + "\n")
