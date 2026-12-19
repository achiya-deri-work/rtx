from __future__ import annotations

import os
import unittest
from importlib.metadata import PackageNotFoundError
from unittest.mock import Mock, patch

import torch

from rtx import runtime


class RuntimeContractTests(unittest.TestCase):
    def setUp(self) -> None:
        runtime.validate_runtime_environment.cache_clear()

    def tearDown(self) -> None:
        runtime.validate_runtime_environment.cache_clear()

    def test_supported_native_stack(self) -> None:
        versions = {
            "torchao": "0.18.0+cu132",
            "nvidia-cutlass-dsl": "4.9.0",
            "apache-tvm-ffi": "0.1.13.post2",
            "cuda-python": "13.3.1",
            "numpy": "2.3.2",
            "pyarrow": "25.0.0",
            "einops": "0.8.2",
        }
        for torch_version in ("2.14.1+cu132", "2.15.0+cu132"):
            with self.subTest(torch=torch_version):
                runtime.validate_runtime_environment.cache_clear()
                with (
                    patch.object(torch, "__version__", torch_version),
                    patch.object(torch.version, "cuda", "13.2"),
                    patch.object(
                        runtime,
                        "package_version",
                        side_effect=versions.__getitem__,
                    ),
                ):
                    resolved = runtime.validate_runtime_environment()
                self.assertEqual(resolved["cuda"], "13.2")
                self.assertEqual(resolved["nvidia-cutlass-dsl"], "4.9.0")
                self.assertEqual(resolved["cuda-python"], "13.3.1")
                self.assertEqual(resolved["torchao"], "0.18.0+cu132")

    def test_retired_and_unqualified_torch_versions_are_rejected(self) -> None:
        for version in ("2.12.1", "2.13.0", "2.14.0", "2.14.2", "2.15.1"):
            with self.subTest(version=version), patch.object(torch, "__version__", version):
                runtime.validate_runtime_environment.cache_clear()
                with self.assertRaises(RuntimeError) as raised:
                    runtime.validate_runtime_environment()
                self.assertIn(f"PyTorch {version} is unsupported", str(raised.exception))

    def test_public_version_preserves_exact_contract_with_cuda_build_tag(self) -> None:
        self.assertEqual(runtime._public_version("0.18.0+cu132"), "0.18.0")
        self.assertEqual(runtime._public_version("4.9.0"), "4.9.0")

    def test_cute_compiler_separates_winners_and_compiled_objects(self) -> None:
        from rtx._fa4.cache_utils import _compute_source_fingerprint
        from rtx.autotune import DeviceFingerprint

        prop = Mock(major=12, minor=0, total_memory=2**35, multi_processor_count=170, uuid="test")
        prop.name = "test"
        self.addCleanup(_compute_source_fingerprint.cache_clear)

        def keys(value):
            with (
                patch.dict(os.environ, CUTE_DSL_USE_EXTENSION_COMPILER=value),
                patch.object(torch.cuda, "is_available", return_value=True),
                patch.object(torch.cuda, "get_device_properties", return_value=prop),
            ):
                _compute_source_fingerprint.cache_clear()
                return DeviceFingerprint.current(0).identifier, _compute_source_fingerprint()

        default = keys("")
        self.assertEqual(default, keys("1"))
        legacy = keys("0")
        self.assertEqual(legacy, keys("off"))
        for a, b in zip(default, legacy, strict=True):
            self.assertNotEqual(a, b)

    def test_reports_every_stack_mismatch_together(self) -> None:
        def missing_or_old(distribution: str) -> str:
            if distribution == "apache-tvm-ffi":
                raise PackageNotFoundError(distribution)
            return "0.0.0"

        with (
            patch.object(torch, "__version__", "2.11.0+cu130"),
            patch.object(torch.version, "cuda", "13.0"),
            patch.object(runtime, "package_version", side_effect=missing_or_old),
        ):
            with self.assertRaisesRegex(RuntimeError, "PyTorch 2.11.0") as raised:
                runtime.validate_runtime_environment()
        message = str(raised.exception)
        self.assertIn("CUDA 13.0", message)
        self.assertIn("torchao 0.0.0", message)
        self.assertIn("nvidia-cutlass-dsl 0.0.0", message)
        self.assertIn("apache-tvm-ffi is not installed", message)
        self.assertIn("cuda-python 0.0.0", message)
        self.assertIn("pyarrow 0.0.0", message)


if __name__ == "__main__":
    unittest.main()
