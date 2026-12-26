"""Inspect the E36 gate and grouped projection binaries used on SM120."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def inspect(root, tool):
    data = {}
    for key in ("PingPongGemm", "WidePanelGemm", "FmaGate", "Fused"):
        (path,) = root.glob(f"*{key}_object_at_*.cubin")
        output = subprocess.check_output(
            [tool, "-res-usage", "-sass", str(path)], text=True
        )
        data[key] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "registers": int(re.search(r"REG:(\d+)", output)[1]),
            "stack": int(re.search(r"STACK:(\d+)", output)[1]),
            "local_ops": len(re.findall(r" (?:LDL|STL)[. ]", output)),
            "mma": output.count("OMMA.SF."),
            "calls": output.count("CALL.REL"),
            "stores_3d": output.count("UTMASTG.3D"),
            "tanh": output.count("MUFU.TANH"),
        }
    return data


def build():
    from rtx.configs.nvfp4 import NVFP4Problem
    from rtx.configs.pingpong import pingpong_config
    from rtx.kernels.nvfp4_gemm import compile_nvfp4_grouped_gemm
    from rtx.kernels.situ_eden import compile_fused

    for wide in (False, True):
        compile_fused(
            1280,
            256,
            768,
            "gate_fma_row" if wide else "gate_tma_row",
            16,
            36,
            False,
            16,
            False,
            True,
        )
        compile_nvfp4_grouped_gemm(
            NVFP4Problem(1280, 384, 128),
            pingpong_config(fp4=True),
            experts=36,
            outer_factor_mode="pair",
            wide_panel=wide,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--build", action="store_true")
    p.add_argument("--tool", default="/usr/local/cuda-13.2/bin/cuobjdump")
    a = p.parse_args()
    if a.build:
        a.folder.mkdir()
        os.environ.update(
            CUTE_DSL_KEEP="ptx,cubin", CUTE_DSL_DUMP_DIR=str(a.folder.resolve())
        )
        build()
    print(json.dumps(inspect(a.folder, a.tool), indent=2))
