from __future__ import annotations

import unittest

import torch

from rtx import MXFP8Linear, mxfp8_linear, quantize_mxfp8
from rtx.kernels.mxfp8 import MXFP8FwdConfig, MXFP8Problem, normalize_fwd_config
from rtx.kernels.mxfp8_fwd import compile_mxfp8_fwd


def _reference_to_mx(
    x: torch.Tensor, *, scale_rounding: str = "infinity"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent E4M3/E8M0 reference (scale-vector size 32)."""

    shape = x.shape
    storage_k = (shape[-1] + 31) // 32 * 32
    padded = torch.nn.functional.pad(x, (0, storage_k - shape[-1]))
    blocks = padded.reshape(*shape[:-1], storage_k // 32, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True).float()
    amax_bits = amax.view(torch.int32)
    exponent = ((amax_bits >> 23) & 0xFF) - 127 - 8
    if scale_rounding == "infinity":
        exponent += (amax_bits & 0x7FFFFF) > 0x600000
    elif scale_rounding != "floor":
        raise ValueError(f"unknown scale rounding {scale_rounding!r}")
    scale_code = (exponent.clamp(-127, 128) + 127).to(torch.uint8)
    scale_code = torch.where(
        torch.isnan(amax), torch.full_like(scale_code, 255), scale_code
    )
    scale = (scale_code.int() << 23).view(torch.float32).clamp_min(2**-126)
    values = (blocks.float() / scale).clamp(-448, 448)
    return (
        values.to(torch.float8_e4m3fn).reshape(*shape[:-1], storage_k),
        scale_code.view(torch.float8_e8m0fnu).squeeze(-1),
    )


def _reference_linear(x: torch.Tensor, weight: torch.Tensor, *, exact_rounding: bool = False) -> torch.Tensor:
    k = x.shape[-1]
    flat_x = x.reshape(-1, k)
    qx, sx = _reference_to_mx(flat_x)
    qw, sw = _reference_to_mx(weight)
    dx = qx.float() * sx.float().repeat_interleave(32, dim=-1)
    dw = qw.float() * sw.float().repeat_interleave(32, dim=-1)
    if exact_rounding:
        # FP32 cuBLAS accumulation can land on a BF16 midpoint even when the
        # exact sum is just above it. Do not reject a more accurate TC result.
        # Direct nearest-even rounding avoids an FP64 -> FP32 -> BF16 tie.
        from benchmarks.diagnose_mxfp8_rounding import round_fp64_to_bf16
        total = dx.double() @ dw.double().T
        return round_fp64_to_bf16(total).reshape(*x.shape[:-1], weight.shape[0])
    return (dx @ dw.T).bfloat16().reshape(*x.shape[:-1], weight.shape[0])


class MXFP8ConfigTests(unittest.TestCase):
    def test_empty_and_negative_problem_extents_are_rejected(self) -> None:
        for axis in range(3):
            for value in (0, -1):
                shape=[1,1,1]
                shape[axis]=value
                with self.subTest(shape=shape), self.assertRaisesRegex(ValueError, 'positive'):
                    MXFP8Problem(*shape).validate()
        MXFP8Problem(1,1,1).validate()

    def test_quantizer_register_decrease_fits_initial_allocation(self) -> None:
        config = normalize_fwd_config(load_engine="tma", schedule="three_role",
                                      quantizer_warps=16, bf16_tile_k=32,
                                      bf16_swizzle="none", bf16_stages=2)
        self.assertIn("initial CTA register ceiling", config.implementation_rejection(
            MXFP8Problem(96, 768, 1280)))
        self.assertIsNone(normalize_fwd_config(config, quantizer_warps=8).implementation_rejection(
            MXFP8Problem(96, 768, 1280)))

    def test_implicit_consumer_budget_preserves_explicit_register_requests(self) -> None:
        problem = MXFP8Problem(128, 128, 128)
        config = normalize_fwd_config(load_engine="tma", schedule="three_role")
        self.assertIsNone(config.implementation_rejection(problem))
        explicit = normalize_fwd_config(config, consumer_registers=232)
        self.assertEqual(explicit.consumer_registers, 232)
        self.assertIn("per-CTA register file", explicit.implementation_rejection(problem))

    def test_tma_checks_physical_stride_for_each_orientation(self) -> None:
        config = normalize_fwd_config(load_engine="tma")
        self.assertIn("TMA A BF16 row stride", config.implementation_rejection(
            MXFP8Problem(33, 511, 257)))
        self.assertIsNone(config.implementation_rejection(MXFP8Problem(33, 511, 264)))
        self.assertIn("TMA A BF16 row stride", config.oriented_implementation_rejection(
            MXFP8Problem(33, 512, 264), "transpose", "row"))
        self.assertIn("TMA B BF16 row stride", config.oriented_implementation_rejection(
            MXFP8Problem(40, 511, 264), "transpose", "transpose"))
        # Logical K can be odd when both physical row strides remain aligned.
        self.assertIsNone(config.oriented_implementation_rejection(
            MXFP8Problem(40, 512, 257), "transpose", "transpose"))
        self.assertIsNone(MXFP8FwdConfig().implementation_rejection(
            MXFP8Problem(33, 511, 257)))

    def test_default_config_is_explicitly_implemented(self) -> None:
        problem = MXFP8Problem(37, 70, 128)
        self.assertIsNone(MXFP8FwdConfig().implementation_rejection(problem))
        self.assertIsNone(
            normalize_fwd_config(
                tile_m=256,
                k_unroll=2,
                maxrregcount=192,
                raster="m",
                grid_swizzle=4,
            ).implementation_rejection(MXFP8Problem(512, 512, 512))
        )
        self.assertIsNone(
            MXFP8FwdConfig(load_engine="tma").implementation_rejection(problem)
        )
        self.assertIsNone(
            normalize_fwd_config(
                load_engine="tma", schedule="warp_specialized"
            ).implementation_rejection(problem)
        )
        self.assertIn(
            "requires full M/N/K tiles",
            normalize_fwd_config(load_engine="cpasync").implementation_rejection(
                problem
            ),
        )
        self.assertIn(
            "scale_rounding",
            normalize_fwd_config(
                scale_rounding="nearest"
            ).implementation_rejection(problem),
        )

    def test_logical_k_is_padded_only_to_the_scale_block(self) -> None:
        problem = MXFP8Problem(1, 1, 33)
        problem.validate()
        self.assertEqual(problem.k, 33)
        self.assertEqual(problem.storage_k, 64)
        self.assertEqual(MXFP8Problem(1, 1, 32).storage_k, 32)

    def test_scalar_vector_tail_is_legal_but_cpasync_tail_is_not(self) -> None:
        problem = MXFP8Problem(65, 129, 33)
        scalar_vector = normalize_fwd_config(quant_vec=4, quant_load_bits=64)
        self.assertIsNone(scalar_vector.implementation_rejection(problem))
        self.assertIn(
            "requires full M/N/K tiles",
            normalize_fwd_config(load_engine="cpasync").implementation_rejection(
                problem
            ),
        )

    def test_64_row_and_three_role_schedules_are_legal(self) -> None:
        problem = MXFP8Problem(512, 1536, 1536)
        tile64 = normalize_fwd_config(tile_m=64)
        self.assertEqual(tile64.num_mma_warps, 4)
        self.assertIsNone(tile64.implementation_rejection(problem))
        three_role = normalize_fwd_config(
            load_engine="tma",
            schedule="three_role",
            bf16_tile_k=32,
            bf16_stages=2,
            mxfp8_stages=2,
            quantizer_warps=4,
        )
        self.assertEqual(three_role.num_threads, 416)
        self.assertIsNone(three_role.implementation_rejection(problem))

    def test_advertised_cta_reuse_coordinates_fit_default_warp_geometry(self) -> None:
        from rtx.kernels.mxfp8 import CTA_REUSE_TILE_COORDINATES
        problem = MXFP8Problem(512, 512, 512)
        for coordinate in CTA_REUSE_TILE_COORDINATES:
            with self.subTest(coordinate=coordinate):
                config = normalize_fwd_config(cta_reuse_tile=coordinate)
                self.assertIsNone(config.implementation_rejection(problem))

    def test_compound_reuse_tile_enters_a_legal_wide_tma_basin(self) -> None:
        problem = MXFP8Problem(512, 1536, 1536)
        config = normalize_fwd_config(
            cta_reuse_tile=(128, 256, 2, 1, 96, 160)
        )
        self.assertEqual((config.tile_m, config.tile_n), (128, 256))
        self.assertEqual(config.mxfp8_stages, 1)
        self.assertEqual(config.quant_load_bits, 128)
        self.assertEqual(config.num_threads, 672)
        self.assertIsNone(config.implementation_rejection(problem))
        misaligned = normalize_fwd_config(config, quantizer_warps=2)
        self.assertIn(
            "complete warpgroups",
            misaligned.implementation_rejection(problem),
        )
        overprovisioned = normalize_fwd_config(config, quantizer_warps=8)
        self.assertIsNotNone(overprovisioned.implementation_rejection(problem))
        unsupported_n_atoms = normalize_fwd_config(
            config, tile_m=64, tile_n=384
        )
        self.assertIn(
            "1, 2, or 4 N atoms",
            unsupported_n_atoms.implementation_rejection(problem),
        )

    def test_cluster_reuse_compound_enters_real_dsmem_basins(self) -> None:
        problem = MXFP8Problem(512, 512, 256)
        for operand, raster in (("a", "n"), ("b", "m")):
            with self.subTest(operand=operand):
                config = normalize_fwd_config(
                    cluster_reuse_tile=(operand, 2)
                )
                self.assertEqual(config.cluster_size, 2)
                self.assertEqual(config.raster, raster)
                self.assertEqual(config.mxfp8_stages, 1)
                self.assertEqual(
                    config.a_swizzle if operand == "a" else config.b_swizzle,
                    "none",
                )
                self.assertIsNone(config.implementation_rejection(problem))
        illegal = normalize_fwd_config(
            normalize_fwd_config(cluster_reuse_tile=("a", 2)),
            a_swizzle="128b",
        )
        self.assertIn(
            "unswizzled A",
            illegal.implementation_rejection(problem),
        )

    def test_cpasync_cluster_compound_skips_shared_operand_staging(self) -> None:
        problem = MXFP8Problem(1024, 1024, 256)
        for operand, raster in (("a", "n"), ("b", "m")):
            for cluster_size in (2, 4, 8):
                with self.subTest(operand=operand, cluster_size=cluster_size):
                    config = normalize_fwd_config(
                        cpasync_cluster_reuse_tile=(
                            operand,
                            cluster_size,
                            4,
                            "bf16x2",
                            "bf16_bits",
                        )
                    )
                    self.assertEqual(config.load_engine, "cpasync")
                    self.assertEqual(config.schedule, "cooperative")
                    self.assertEqual(config.quant_load_bits, 128)
                    self.assertEqual(config.cluster_size, cluster_size)
                    self.assertEqual(config.raster, raster)
                    self.assertIsNone(config.implementation_rejection(problem))
                    self.assertIsNone(
                        config.oriented_implementation_rejection(
                            problem, "transpose", "transpose"
                        )
                    )

    def test_tma_epilogue_rejects_ragged_output_tiles(self) -> None:
        config = normalize_fwd_config(
            tile_m=64, epilogue="tma", store_vec=4
        )
        self.assertIn(
            "full M/N output tiles",
            config.implementation_rejection(MXFP8Problem(65, 129, 128)),
        )

    def test_logical_transpose_exposes_proven_ldmatrix_vector_path(self) -> None:
        problem = MXFP8Problem(128, 128, 128)
        vector = normalize_fwd_config(
            load_engine="tma",
            schedule="three_role",
            bf16_tile_k=32,
            bf16_swizzle="none",
            quant_vec=8,
            quant_load_bits=128,
        )
        self.assertIsNone(
            vector.oriented_implementation_rejection(
                problem, "row", "transpose"
            )
        )
        unsupported = normalize_fwd_config(
            load_engine="tma",
            schedule="three_role",
            bf16_swizzle="none",
            quant_vec=4,
            quant_load_bits=64,
        )
        self.assertIn(
            "staged ldmatrix x4 path",
            unsupported.oriented_implementation_rejection(
                problem, "row", "transpose"
            ),
        )
        scalar = normalize_fwd_config(
            load_engine="tma", schedule="three_role", quant_load_bits=16
        )
        self.assertIsNone(
            scalar.oriented_implementation_rejection(
                problem, "transpose", "transpose"
            )
        )

    def test_cpasync_ldmatrix_is_a_compound_oriented_pipeline(self) -> None:
        candidate = normalize_fwd_config(
            cpasync_ldmatrix_pipeline=(4, 1, "bf16x2", "bf16_bits")
        )
        self.assertEqual(candidate.load_engine, "cpasync")
        self.assertEqual(candidate.bf16_tile_k, 32)
        self.assertEqual(candidate.bf16_swizzle, "none")
        self.assertEqual(candidate.quant_vec, 8)
        self.assertEqual(candidate.quant_load_bits, 128)
        self.assertIsNone(
            candidate.oriented_implementation_rejection(
                MXFP8Problem(256, 256, 256), "transpose", "transpose"
            )
        )

    def test_baseline_compiles_without_a_visible_gpu(self) -> None:
        compiled = compile_mxfp8_fwd(
            MXFP8Problem(128, 128, 128), MXFP8FwdConfig()
        )
        self.assertIsNotNone(compiled)

    def test_oriented_cpasync_cluster_compiles_without_a_visible_gpu(self) -> None:
        problem = MXFP8Problem(256, 256, 256)
        config = normalize_fwd_config(
            cpasync_cluster_reuse_tile=(
                "a",
                2,
                4,
                "bf16x2",
                "bf16_bits",
            )
        )
        compiled = compile_mxfp8_fwd(
            problem,
            config,
            a_orientation="transpose",
            b_orientation="transpose",
        )
        self.assertIsNotNone(compiled)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class MXFP8CudaTests(unittest.TestCase):
    def test_fused_preparation_seed_forward_and_both_gradients(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        from rtx.autotune.preparation_mxfp8 import backward_plan_config, fused_forward_preparation_seeds

        torch.manual_seed(417)
        # Dyadic samples keep the reference accumulator exact at K=128.
        x, weight, dy = (torch.randint(-64, 65, (128, 128), device="cuda").bfloat16() / 32
                         for _ in range(3))
        x.requires_grad_()
        weight.requires_grad_()
        output = mxfp8_linear(x, weight, forward_config=fused_forward_preparation_seeds()[0],
                              backward_config=backward_plan_config("fused"), autotune="off")
        dx, dw = torch.autograd.grad(output, (x, weight), dy)
        for actual, expected in ((output, _reference_linear(x.detach(), weight.detach())),
                                 (dx, _reference_linear(dy, weight.detach().T)),
                                 (dw, _reference_linear(dy.T, x.detach().T))):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fused_frontend_uses_direct_fullgraph_lowering(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        import rtx.fp8 as fp8_frontend

        torch.manual_seed(121)
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        layer = MXFP8Linear(
            128,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            config=normalize_fwd_config(tile_m=64, maxrregcount=191),
            backend="fused",
            autotune="off",
        ).eval().requires_grad_(False)
        expected = layer(x)
        compiled = torch.compile(layer, fullgraph=True, dynamic=False)
        actual = compiled(x)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        launchers = tuple(fp8_frontend._INDUCTOR_FUSED_LAUNCHERS.values())
        self.assertTrue(launchers)
        self.assertTrue(any(len(launcher.runners) for launcher in launchers))

    def test_packed_inference_states_use_direct_fullgraph_lowerings(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        torch.manual_seed(1201)
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        dynamic = MXFP8Linear(
            128,
            128,
            device="cuda",
            dtype=torch.bfloat16,
            autotune="off",
        ).eval().requires_grad_(False)
        packed = dynamic.to_quantized_weight().eval()

        expected_dynamic_x = packed(x)
        compiled_dynamic_x = torch.compile(
            packed, fullgraph=True, dynamic=False
        )
        actual_dynamic_x = compiled_dynamic_x(x)

        packed_x = quantize_mxfp8(x)
        expected_packed = packed(packed_x)
        compiled_packed = torch.compile(
            packed, fullgraph=True, dynamic=False
        )
        actual_packed = compiled_packed(packed_x)
        torch.cuda.synchronize()

        torch.testing.assert_close(
            actual_dynamic_x, expected_dynamic_x, rtol=0, atol=0
        )
        torch.testing.assert_close(
            actual_packed, expected_packed, rtol=0, atol=0
        )

    def test_prequant_frontend_is_fullgraph_compileable(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        torch.manual_seed(122)
        x = torch.randn(128, 128, device="cuda", dtype=torch.bfloat16)
        layer = MXFP8Linear(
            128, 128, device="cuda", dtype=torch.bfloat16, backend="prequant"
        ).eval().requires_grad_(False)
        expected = layer(x)
        compiled = torch.compile(layer, fullgraph=True, dynamic=False)
        actual = compiled(x)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_fused_mxfp8_matches_round_to_infinity_reference(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        cases = [
            ((128,), 128, 128),
            ((37,), 70, 128),
            ((2, 3), 77, 128),
            ((5,), 129, 256),
            ((3,), 5, 1),
            ((7,), 11, 17),
            ((2, 5), 19, 33),
            ((9,), 131, 127),
        ]
        for leading, n, k in cases:
            with self.subTest(leading=leading, n=n, k=k):
                torch.manual_seed(123)
                x = (torch.randn(*leading, k, device="cuda") * 0.5).bfloat16()
                weight = (torch.randn(n, k, device="cuda") * 0.5).bfloat16()
                actual = mxfp8_linear(x, weight)
                expected = _reference_linear(x, weight)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_ragged_rows_vector_loads_fall_back_without_changing_math(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        torch.manual_seed(124)
        x = torch.randn(17, 33, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(29, 33, device="cuda", dtype=torch.bfloat16)
        config = normalize_fwd_config(quant_vec=8, quant_load_bits=128)
        actual = mxfp8_linear(x, weight, config=config, autotune="off")
        expected = _reference_linear(x, weight)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_real_schedule_variants_match_reference(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(257, 385, 256)
        variants = [
            normalize_fwd_config(tile_m=64),
            normalize_fwd_config(tile_m=256),
            normalize_fwd_config(tile_n=256),
            normalize_fwd_config(tile_k=256, k_unroll=2),
            normalize_fwd_config(atom_layout_m=2),
            normalize_fwd_config(atom_layout_m=8),
            normalize_fwd_config(maxrregcount=192),
            normalize_fwd_config(quant_vec=2),
            normalize_fwd_config(quant_vec=4),
            normalize_fwd_config(quant_vec=8),
            normalize_fwd_config(quant_vec=8, quant_math="bf16x2"),
            normalize_fwd_config(quant_vec=8, quant_amax="bf16_bits"),
            normalize_fwd_config(quant_vec=8, reduction="redux"),
            normalize_fwd_config(mxfp8_stages=2),
            normalize_fwd_config(mxfp8_stages=3),
            normalize_fwd_config(load_engine="tma"),
            normalize_fwd_config(
                load_engine="tma",
                schedule="warp_specialized",
                quant_vec=4,
            ),
            normalize_fwd_config(
                load_engine="tma",
                schedule="warp_specialized",
                bf16_tile_k=32,
                bf16_stages=4,
                bf16_swizzle="64b",
                quant_vec=8,
            ),
            normalize_fwd_config(
                load_engine="tma",
                schedule="three_role",
                bf16_tile_k=32,
                bf16_stages=2,
                mxfp8_stages=2,
                quantizer_warps=4,
                quant_vec=8,
            ),
            normalize_fwd_config(a_swizzle="none"),
            normalize_fwd_config(a_swizzle="32b"),
            normalize_fwd_config(a_swizzle="64b"),
            normalize_fwd_config(b_swizzle="none"),
            normalize_fwd_config(b_swizzle="32b"),
            normalize_fwd_config(b_swizzle="64b"),
            normalize_fwd_config(a_ldmatrix_matrices=1),
            normalize_fwd_config(a_ldmatrix_matrices=2),
            normalize_fwd_config(b_ldmatrix_matrices=1),
            normalize_fwd_config(b_ldmatrix_matrices=2),
            normalize_fwd_config(raster="m"),
            normalize_fwd_config(grid_swizzle=2),
            normalize_fwd_config(raster="m", grid_swizzle=4),
            normalize_fwd_config(
                quant_vec=4,
                mxfp8_stages=2,
                a_swizzle="64b",
                b_swizzle="32b",
                raster="m",
                grid_swizzle=2,
            ),
            normalize_fwd_config(
                load_engine="tma",
                quant_vec=4,
                a_swizzle="64b",
                b_swizzle="32b",
                raster="m",
                grid_swizzle=2,
            ),
        ]
        torch.manual_seed(321)
        x = (torch.randn(problem.m, problem.k, device="cuda") * 0.5).bfloat16()
        weight = (
            torch.randn(problem.n, problem.k, device="cuda") * 0.5
        ).bfloat16()
        expected = _reference_linear(x, weight, exact_rounding=True)
        for config in variants:
            with self.subTest(config=config):
                out = torch.empty_like(expected)
                compile_mxfp8_fwd(problem, config)(x, weight, out)
                torch.cuda.synchronize()
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_long_k_aggressive_schedule_matches_baseline(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(129, 193, 1536)
        aggressive = normalize_fwd_config(
            atom_layout_m=8,
            quant_vec=8,
            k_unroll=2,
            maxrregcount=160,
            a_swizzle="none",
            b_swizzle="none",
            raster="m",
            grid_swizzle=2,
        )
        torch.manual_seed(991)
        x = (torch.randn(problem.m, problem.k, device="cuda") * 0.5).bfloat16()
        weight = (
            torch.randn(problem.n, problem.k, device="cuda") * 0.5
        ).bfloat16()
        baseline = torch.empty(
            (problem.m, problem.n), device="cuda", dtype=torch.bfloat16
        )
        actual = torch.empty_like(baseline)
        specialized = torch.empty_like(baseline)
        compile_mxfp8_fwd(problem, MXFP8FwdConfig())(x, weight, baseline)
        compile_mxfp8_fwd(problem, aggressive)(x, weight, actual)
        compile_mxfp8_fwd(
            problem,
            normalize_fwd_config(
                load_engine="tma",
                schedule="warp_specialized",
                atom_layout_m=8,
                quant_vec=8,
                k_unroll=2,
            ),
        )(x, weight, specialized)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)
        torch.testing.assert_close(specialized, baseline, rtol=0, atol=0)

    def test_cpasync_full_tiles_match_baseline(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(256, 256, 256)
        torch.manual_seed(733)
        x = torch.randn(
            problem.m, problem.k, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            problem.n, problem.k, device="cuda", dtype=torch.bfloat16
        )
        baseline = torch.empty(
            (problem.m, problem.n), device="cuda", dtype=torch.bfloat16
        )
        actual = torch.empty_like(baseline)
        compile_mxfp8_fwd(problem, MXFP8FwdConfig())(x, weight, baseline)
        compile_mxfp8_fwd(
            problem,
            normalize_fwd_config(
                load_engine="cpasync",
                bf16_tile_k=32,
                bf16_stages=4,
                bf16_swizzle="64b",
                quant_vec=8,
            ),
        )(x, weight, actual)
        torch.cuda.synchronize()
        torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    def test_vectorized_packed_quantizer_matches_baseline(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(128, 128, 128)
        torch.manual_seed(811)
        x = torch.randn(
            problem.m, problem.k, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            problem.n, problem.k, device="cuda", dtype=torch.bfloat16
        )
        baseline = torch.empty(
            (problem.m, problem.n), device="cuda", dtype=torch.bfloat16
        )
        compile_mxfp8_fwd(problem, MXFP8FwdConfig())(x, weight, baseline)
        for tile_m in (64, 128):
            with self.subTest(tile_m=tile_m):
                actual = torch.empty_like(baseline)
                compile_mxfp8_fwd(
                    problem,
                    normalize_fwd_config(
                        tile_m=tile_m,
                        load_engine="tma",
                        bf16_tile_k=32,
                        bf16_swizzle="none",
                        quant_vec=8,
                        quant_math="bf16x2",
                        quant_amax="bf16_bits",
                        quant_load_bits=128,
                    ),
                )(x, weight, actual)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, baseline, rtol=0, atol=0)

    def test_tma_epilogue_full_tiles_match_direct_store(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(128, 256, 128)
        torch.manual_seed(1229)
        x = torch.randn(
            problem.m, problem.k, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            problem.n, problem.k, device="cuda", dtype=torch.bfloat16
        )
        direct = torch.empty(
            (problem.m, problem.n), device="cuda", dtype=torch.bfloat16
        )
        base = normalize_fwd_config(tile_m=64, quant_vec=8)
        compile_mxfp8_fwd(problem, base)(x, weight, direct)
        for store_vec in (1, 2, 4):
            with self.subTest(store_vec=store_vec):
                actual = torch.empty_like(direct)
                compile_mxfp8_fwd(
                    problem,
                    normalize_fwd_config(
                        base,
                        epilogue="tma",
                        epilogue_stages=1,
                        store_vec=store_vec,
                    ),
                )(x, weight, actual)
                torch.cuda.synchronize()
                torch.testing.assert_close(actual, direct, rtol=0, atol=0)

    def test_persistent_grid_and_locality_orders_match_nonpersistent(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        # 8 * 12 = 96 logical tiles on this 70-SM RTX: a one-wave persistent
        # launch necessarily makes some CTAs execute a second work tile.
        problem = MXFP8Problem(512, 1536, 128)
        torch.manual_seed(1881)
        x = torch.randn(
            problem.m, problem.k, device="cuda", dtype=torch.bfloat16
        )
        weight = torch.randn(
            problem.n, problem.k, device="cuda", dtype=torch.bfloat16
        )
        expected = torch.empty(
            (problem.m, problem.n), device="cuda", dtype=torch.bfloat16
        )
        base = normalize_fwd_config(tile_m=64, quant_vec=8)
        compile_mxfp8_fwd(problem, base)(x, weight, expected)
        for reuse in ("none", "x", "weight"):
            with self.subTest(reuse=reuse):
                actual = torch.empty_like(expected)
                config = normalize_fwd_config(
                    base,
                    persistent=True,
                    persistent_waves=1,
                    reuse=reuse,
                )
                compile_mxfp8_fwd(problem, config)(x, weight, actual)
                torch.cuda.synchronize()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

        staged = normalize_fwd_config(
            base,
            load_engine="tma",
            schedule="three_role",
            bf16_tile_k=32,
            bf16_swizzle="none",
            bf16_stages=1,
            mxfp8_stages=1,
            quantizer_warps=4,
            quant_load_bits=128,
            quant_math="bf16x2",
            quant_amax="bf16_bits",
            epilogue="tma",
            epilogue_stages=2,
            store_vec=4,
            persistent=True,
            persistent_waves=1,
            reuse="none",
        )
        staged_out = torch.empty_like(expected)
        staged_runner = compile_mxfp8_fwd(problem, staged)
        for _ in range(8):
            staged_out.fill_(float("nan"))
            staged_runner(x, weight, staged_out)
            torch.cuda.synchronize()
            torch.testing.assert_close(
                staged_out, expected, rtol=0, atol=0
            )

    def test_wide_cta_reuse_tile_matches_reference(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(256, 256, 256)
        config = normalize_fwd_config(
            cta_reuse_tile=(128, 256, 2, 1, 96, 160)
        )
        torch.manual_seed(127)
        x = torch.randn(problem.m, problem.k, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(
            problem.n, problem.k, device="cuda", dtype=torch.bfloat16
        )
        out = torch.empty(
            problem.m, problem.n, device="cuda", dtype=torch.bfloat16
        )
        compile_mxfp8_fwd(problem, config)(x, weight, out)
        torch.cuda.synchronize()
        expected = _reference_linear(x, weight)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_clustered_native_operand_reuse_matches_unclustered(self) -> None:
        if torch.cuda.get_device_capability()[0] != 12:
            self.skipTest("native kernel requires SM120/SM121")
        problem = MXFP8Problem(512, 512, 256)
        torch.manual_seed(191)
        x = torch.randn(problem.m, problem.k, device="cuda", dtype=torch.bfloat16)
        weight = torch.randn(
            problem.n, problem.k, device="cuda", dtype=torch.bfloat16
        )
        for transport in ("tma", "cpasync"):
            for operand, cluster_size in (
                ("a", 2),
                ("b", 2),
                ("a", 4),
                ("b", 4),
            ):
                with self.subTest(
                    transport=transport,
                    operand=operand,
                    cluster_size=cluster_size,
                ):
                    config = normalize_fwd_config(
                        **(
                            {"cluster_reuse_tile": (operand, cluster_size)}
                            if transport == "tma"
                            else {
                                "cpasync_cluster_reuse_tile": (
                                    operand,
                                    cluster_size,
                                    4,
                                    "bf16x2",
                                    "bf16_bits",
                                )
                            }
                        )
                    )
                    actual = torch.empty(
                        problem.m,
                        problem.n,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    expected = torch.empty_like(actual)
                    compile_mxfp8_fwd(problem, config)(x, weight, actual)
                    compile_mxfp8_fwd(
                        problem,
                        normalize_fwd_config(
                            config, cluster_reuse="none", cluster_size=1
                        ),
                    )(x, weight, expected)
                    torch.cuda.synchronize()
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
