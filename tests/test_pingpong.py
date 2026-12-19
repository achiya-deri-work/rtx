"""SM120 native schedules against ordinary RTX graphs with the same quantized inputs."""

from dataclasses import replace

import pytest
import torch

from rtx.configs.mxfp8 import MXFP8GemmConfig, MXFP8Problem
from rtx.configs.nvfp4 import NVFP4GemmConfig, NVFP4Problem
from rtx.configs.pingpong import pingpong_config

gpu = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0),
    reason="SM120 required",
)


def test_legal_tiles():
    for fp4, cls in [(True, NVFP4Problem), (False, MXFP8Problem)]:
        c = pingpong_config(fp4=fp4)
        p = cls(128, 128, 128)
        assert c.rejection(p) is None and c.num_threads == 384
        for name in ("m", "n", "k"):
            assert c.rejection(replace(p, **{name: 96}))
        for kw in (
            {"grid_swizzle": 2},
            {"grid_swizzle": 1.0},
            {"stages": 1},
            {"atom_layout_m": 8},
            {"scale_role": "consumers"},
            {"tile_k": 64},
            {"epilogue": "direct"},
        ):
            assert replace(c, **kw).rejection(p)
    assert pingpong_config(fp4=True, layout="row_major").rejection(
        NVFP4Problem(128, 128, 128)
    )


@gpu
@pytest.mark.parametrize(
    "experts,m,n,k,layout,byte",
    [
        (1, 128, 128, 128, "mma128", False),
        (1, 384, 256, 384, "row_major", True),
        (1, 8192, 768, 2048, "row_major", False),
        (7, 384, 256, 384, "mma128", True),
        (36, 1536, 128, 768, "row_major", True),
        (36, 128, 768, 1536, "mma128", False),
    ],
)
def test_mx(experts, m, n, k, layout, byte):
    from rtx.kernels.mxfp8_gemm import compile_mxfp8_gemm
    from rtx.kernels.mxfp8_moe_prepared import compile_expert_packed_gemm
    from rtx.kernels.mxfp8_quant import MXFP8QuantConfig, compile_mxfp8_quant

    torch.manual_seed(177)
    problem = MXFP8Problem(m, n, k)

    def quant(rows):
        rows *= experts
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
        shape = (rows // 128, k // 128, 512) if layout == "mma128" else (rows, k // 32)
        s = x.new_empty(shape, dtype=torch.float8_e8m0fnu)
        compile_mxfp8_quant(rows, k, MXFP8QuantConfig(scale_layout=layout))(x, q, s)
        if experts > 1:
            s = s.view(rows, -1)
        return q, s.view(torch.uint8) if byte else s

    a, sa = quant(m)
    b, sb = quant(n)
    base = MXFP8GemmConfig(
        scale_layout=layout, scale_role="tma" if layout == "mma128" else "consumers"
    )

    def run(c, out):
        if experts == 1:
            fn = compile_mxfp8_gemm(problem, c, _byte_scales=byte)
            fn(a, b, sa, sb, out)
        else:
            fn = compile_expert_packed_gemm(experts, problem, c, _byte_scales=byte)
            fn(a, b, sa, sb, out, out)

    alt = pingpong_config(
        layout=layout,
        raster="m" if experts == 7 else "n",
        swizzle=2 if m == 8192 else 1,
    )
    check_replay(run, base, alt, a, sa, (experts * m, n))


def check_replay(run, base, alt, a, sa, shape):
    y = torch.empty(shape, device="cuda", dtype=torch.bfloat16)
    ref = torch.empty_like(y)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(alt, y)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run(alt, y)
        for step in range(3):
            run(base, ref)
            y.fill_(float("nan"))
            graph.replay()
            torch.testing.assert_close(y, ref, rtol=0, atol=0)
            if step == 0:
                for buf in (a, sa):
                    raw = buf.view(torch.uint8)
                    raw.copy_(raw.roll(1, dims=0))
            elif step == 1:
                a.view(torch.uint8).zero_()
                sa.view(torch.uint8).fill_(124)
    torch.cuda.current_stream().wait_stream(stream)


@gpu
@pytest.mark.parametrize(
    "mode,tile", [("pair", 128), ("product_kernel", 256), ("unit", 128)]
)
def test_nvfp4(mode, tile):
    import rtx
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_block_gemm, compile_nvfp4_gemm

    torch.manual_seed(713)
    m, n, k = 4096, 1536, 768
    problem = NVFP4Problem(m, n, k)
    pair = torch.tensor([0.0137, 0.0093], device="cuda")

    def quant(rows, scale):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        v = rtx.quantize_nvfp4(
            x, tensor_scale=scale, config=rtx.NVFP4QuantConfig(scale_layout="mma128")
        )
        return v.qdata, v.scale.view(rows // 128, k // 128, 1024)

    a, sa = quant(m, pair[0])
    b, sb = quant(n, pair[1])
    factor = pair if mode == "pair" else pair.prod().reshape(1)

    def run(c, out):
        if mode == "unit":
            compile_nvfp4_block_gemm(problem, c)(a, b, sa, sb, out)
        else:
            compile_nvfp4_gemm(problem, c, outer_factor_mode=mode)(
                a, b, sa, sb, out, factor
            )

    base = NVFP4GemmConfig(scale_layout="mma128", scale_role="tma")
    check_replay(
        run, base, pingpong_config(fp4=True, tile_k=tile, swizzle=2), a, sa, (m, n)
    )


DEVICE = {
    "capability": [12, 0],
    "multiprocessor_count": 170,
    "shared_memory_per_block_optin": 101376,
}


@pytest.mark.parametrize("name", ["mx", "dx", "fp4", "region", "delayed", "moe"])
def test_opening(name):
    from rtx.autotune import adapters
    from rtx.autotune.effort import AutotunePolicy, make_effort_autotuner
    from rtx.autotune.moe import make_moe_adapter, make_moe_tuner
    from rtx.autotune.store import InMemoryTuningStore

    factory, problem = {
        "mx": (adapters.make_mxfp8_prequant_adapter, MXFP8Problem(8192, 4096, 1536)),
        "dx": (adapters.make_mxfp8_bwd_adapter, MXFP8Problem(8192, 4096, 1536)),
        "fp4": (adapters.make_nvfp4_dynamic_adapter, NVFP4Problem(8192, 4096, 1536)),
        "delayed": (
            adapters.make_nvfp4_delayed_adapter,
            NVFP4Problem(8192, 4096, 1536),
        ),
        "region": (
            adapters.make_nvfp4_jit_row_region_adapter,
            NVFP4Problem(8192, 4096, 1536),
        ),
        "moe": (make_moe_adapter, (9216, 768, 36, 1536, 6, 128)),
    }[name]
    adapter = factory(problem, None, device=DEVICE)
    build = make_moe_tuner if name == "moe" else make_effort_autotuner
    policy = AutotunePolicy.preset("quick", allow_bf16_dw=False)
    tuner = build(adapter, InMemoryTuningStore(), policy)
    choices = [
        p.config for p in tuner.coverage_proposals if "pingpong" in str(p.config)
    ]
    assert choices, name
    for c in choices:
        assert adapter.rejection(c) is None
        assert adapter.config_id(c) != adapter.config_id(adapter.initial_config)
        assert adapter.config_id(
            adapter.deserialize_fn(adapter.serialize_fn(c))
        ) == adapter.config_id(c)
        adapter.extra_features_fn(c)


@gpu
def test_mlp_search():
    import rtx
    from rtx.autotune.mlp import make_mlp_adapter, mlp_structural_seeds

    x = torch.randn(2048, 768, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    model = rtx.MXFP8MLP(768, 2048, device="cuda", backward_state="mxfp8")
    for state in ("recompute", "mxfp8"):
        adapter = make_mlp_adapter(x, *model.parameters(), backward_state=state)
        seeds = mlp_structural_seeds(adapter, "mxfp8", "train")
        assert any(s.down_gemm.mma_schedule == "pingpong" for s in seeds[:6])


@gpu
@pytest.mark.parametrize(
    "layout,math,activation",
    [
        ("row_major", "division", "silu"),
        ("mma128", "shared_reciprocal", "silu"),
        ("row_major", "approx_reciprocal", "silu"),
        ("mma128", "division", "gelu"),
        ("row_major", "division", "relu"),
    ],
)
def test_swiglu_bytes(layout, math, activation):
    from rtx.configs.glu import MXFP8GLUGemmConfig, MXFP8GLUPrequantConfig
    from rtx.configs.pingpong import pingpong_glu_config
    from rtx.kernels.mxfp8_glu_prequant import compile_prequant_glu
    from rtx.kernels.mxfp8_quant import MXFP8QuantConfig, compile_mxfp8_quant

    torch.manual_seed(23)
    m, n, k = 8192, 768, 384
    p = MXFP8Problem(m, n, k)
    q = MXFP8QuantConfig(scale_layout=layout)
    base = MXFP8GLUGemmConfig(
        atom_layout_m=4,
        scale_role="tma" if layout == "mma128" else "consumers",
        scale_layout=layout,
        glu_silu_math=math,
    )
    alt = pingpong_glu_config(layout=layout, silu_math=math)
    config = MXFP8GLUPrequantConfig(quant=q, gemm=alt)
    assert config.rejection(p, "mxfp8") is None
    assert config.rejection(p, "bf16")

    def pack(r):
        x = torch.randn((r, k), device="cuda", dtype=torch.bfloat16)
        x[0].zero_()
        payload = x.new_empty(x.shape, dtype=torch.float8_e4m3fn)
        shape = (r, k // 32) if layout == "row_major" else (r // 128, k // 128, 512)
        scales = x.new_empty(shape, dtype=torch.float8_e8m0fnu)
        compile_mxfp8_quant(r, k, q)(x, payload, scales)
        return payload, scales

    a, sa = pack(m)
    b, sb = pack(n)

    def run(c):
        out = a.new_empty((m, n // 2))
        codes = a.new_empty((m, n // 64), dtype=torch.uint8)
        fn = compile_prequant_glu(p, c, activation, "mxfp8")
        fn(a, b, sa, sb, out, codes)
        return out.view(torch.uint8), codes

    torch.testing.assert_close(run(alt), run(base), rtol=0, atol=0)
    with pytest.raises(ValueError, match="recomputed"):
        compile_prequant_glu(p, alt, "silu", "mxfp8", save_gu="mxfp8")


@gpu
@pytest.mark.parametrize("xr,wr", [(5, 4), (3, 7)])
def test_region(xr, wr):
    import rtx
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_jit_region_gemm

    torch.manual_seed(647)
    m, n, k = 4096, 768, 768
    p = NVFP4Problem(m, n, k)

    def pack(rows):
        x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16)
        t = rtx.quantize_nvfp4(
            x,
            tensor_scale=torch.tensor(0.0137, device=x.device),
            config=rtx.NVFP4QuantConfig(scale_layout="mma128"),
        )
        return t.qdata, t.scale.view(rows // 128, k // 128, 1024)

    a, sa = pack(m)
    b, sb = pack(n)
    factors = torch.rand((m + xr - 1) // xr + (n + wr - 1) // wr, device="cuda")

    def run(c):
        out = torch.empty((m, n), device="cuda", dtype=torch.bfloat16)
        compile_nvfp4_jit_region_gemm(p, c, xr, wr)(a, b, sa, sb, out, factors)
        return out

    base = NVFP4GemmConfig(
        atom_layout_m=4, scale_layout="mma128", scale_role="tma", stages=3, store_vec=2
    )
    ref = run(base)
    if wr % 2 == 0:
        fragment = replace(
            base,
            regional_scale_epilogue="fragment_registers",
            regional_epilogue_values=2,
        )
        torch.testing.assert_close(
            run(pingpong_config(fp4=True, tile_k=256, fragment=True)),
            run(fragment),
            rtol=0,
            atol=0,
        )
    for tile in (128, 256):
        torch.testing.assert_close(
            run(pingpong_config(fp4=True, tile_k=tile)), ref, rtol=0, atol=0
        )
