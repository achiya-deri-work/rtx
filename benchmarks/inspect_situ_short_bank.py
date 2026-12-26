"""Check emitted native block-scaled instructions and resource use for E128."""

import argparse
import json
import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path


def inspect(out, tool):
    from cutlass import BFloat16, Float32, Int64, Uint8

    from rtx.kernels.mxfp8_saved import _compile
    from rtx.kernels.situ_short_bank import Short

    records = []
    for name, op in [
        ("down", Short(768, False, 4, 4)),
        ("loop", Short(768, True, 8, 2, 16, 4, 512, 2)),
        ("unrolled", Short(768, True, 8, 8, 16, 4, 512, 12)),
    ]:
        prior = set(out.glob("*.cubin"))
        _compile(
            op,
            (
                Uint8,
                Uint8,
                Uint8,
                Uint8,
                Float32,
                Float32,
                Uint8 if op.gate else BFloat16,
                Uint8,
                Int64,
                Int64,
            ),
            0,
        )
        (binary,) = set(out.glob("*.cubin")) - prior
        sass = subprocess.check_output(
            [tool, "-res-usage", "-sass", str(binary)], text=True
        )
        ptx = binary.with_suffix(".ptx").read_text()
        assert "mxf4nvf4.block_scale.scale_vec::4X" in ptx and "OMMA.SF." in sass
        records.append(
            {
                "op": name,
                "sha256": sha256(binary.read_bytes()).hexdigest(),
                "registers": int(re.search(r"REG:(\d+)", sass)[1]),
                "stack": int(re.search(r"STACK:(\d+)", sass)[1]),
                "local": len(re.findall(r" (?:LDL|STL)[. ]", sass)),
                "mma": sass.count("OMMA.SF."),
                "tanh": sass.count("MUFU.TANH"),
            }
        )
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tool", default="/usr/local/cuda-13.2/bin/cuobjdump")
    a = p.parse_args()
    a.folder.mkdir()
    os.environ.update(
        CUTE_DSL_KEEP="ptx,cubin", CUTE_DSL_DUMP_DIR=str(a.folder.resolve())
    )
    rows = inspect(a.folder, a.tool)
    print(rows)
    (a.folder / "code.json").write_text(json.dumps(rows, indent=2) + "\n")
