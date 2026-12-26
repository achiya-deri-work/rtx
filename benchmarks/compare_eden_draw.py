"""Test a native Philox draw scheduled in backward, with an isolated RTX copy."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch


@torch.library.custom_op(
    "rtx_experimental::eden_uniform",
    mutates_args=(),
    device_types="cuda",
    tags=(torch.Tag.nondeterministic_seeded,),
)
def uniform(dy: torch.Tensor, count: int) -> torch.Tensor:
    """GPU generator for stochastic rounding. dY supplies device and scheduling."""
    return torch.rand(count, device=dy.device, dtype=torch.float32)


@uniform.register_fake
def fake(dy, count):
    return dy.new_empty((count,), dtype=torch.float32)


def worker(out, dense):
    if dense:
        import rtx.experimental_situ_eden as projection

        from . import compare_situ_rng as bench
    else:
        import rtx.experimental_eden_projection as projection

        from . import compare_eden_rng as bench

    if not hasattr(projection, "draw_uniform"):
        raise ValueError("Expected isolated source")

    def capture(fn, args, dy):
        with patch.object(projection, "draw_uniform", uniform):
            return bench.capture(fn, args, dy)

    doc = {
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
        "method": "aten_rand_backward",
        "rows": [],
    }
    if dense:
        with torch.cuda.stream(torch.cuda.Stream()):
            for row in json.loads(Path("docs/nvfp4_goal/densewide.json").read_text()):
                torch.compiler.reset()
                doc["rows"].append(bench.compare(row, capture))
                out.write_text(json.dumps(doc, allow_nan=False) + "\n")
        return
    with (
        torch.cuda.stream(torch.cuda.Stream()),
        patch.object(bench, "aten_capture", capture),
    ):
        for n, idx in bench.CASES:
            torch.compiler.reset()
            row = bench.compare(n, idx, profile=True)
            doc["rows"].append(row)
            out.write_text(json.dumps(doc, allow_nan=False) + "\n")


def isolate(output, dense):
    # The convergence study hashes its training source. Keep it immutable
    # and make the intervention explicit for the comparison process.
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="rtx-eden-draw-") as d:
        dst = Path(d) / "rtx"
        shutil.copytree(root / "rtx", dst, ignore=shutil.ignore_patterns("__pycache__"))
        p = dst / "experimental_eden_projection.py"
        old = "draws = torch.rand(total, device=dy.device, dtype=torch.float32)"
        new = "draws = draw_uniform(dy,total) if draw_uniform is not None else torch.rand(total, device=dy.device,dtype=torch.float32)"
        if dense:
            p = dst / "experimental_situ_eden.py"
            old = "draw = torch.rand(\n                    512 + 2 * (n + p), device=dy.device, dtype=torch.float32\n                )"
            new = "draw = draw_uniform(dy,512 + 2 * (n + p)) if draw_uniform is not None else torch.rand(512+2*(n+p),device=dy.device,dtype=torch.float32)"
        s = p.read_text()
        if s.count(old) != 1:
            raise ValueError("Changed projection source")
        p.write_text(s.replace(old, new) + "\ndraw_uniform = None\n")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join((d, str(root)))}
        subprocess.run(
            [
                sys.executable,
                "-P",
                "-m",
                "benchmarks.compare_eden_draw",
                str(output),
                "--worker",
                *(["--dense"] if dense else []),
            ],
            check=True,
            env=env,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--dense", action="store_true")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError(a.output)
    (worker if a.worker else isolate)(a.output, a.dense)
