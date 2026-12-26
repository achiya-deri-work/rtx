"""Disassemble the four barrier policies for every tested geometry."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def inspect(folder, tool):
    folder.mkdir()
    os.environ.update(
        CUTE_DSL_KEEP="ptx,cubin", CUTE_DSL_DUMP_DIR=str(folder.resolve())
    )
    from . import probe_projection_commit as probe

    rows = {}
    for spec in probe.plans():
        before = set(folder.glob("*.cubin"))
        probe.build(spec)
        (cubin,) = set(folder.glob("*.cubin")) - before
        ptx = cubin.with_suffix(".ptx").read_text()
        sass = subprocess.check_output(
            [tool, "-res-usage", "-sass", str(cubin)], text=True
        )
        key = "_".join(map(str, spec))
        (folder / (key + ".sass")).write_text(sass)
        words = re.findall(r"/\* (0x[0-9a-f]{16}) \*/", sass)
        code = b"".join(int(x, 16).to_bytes(8, "little") for x in words)
        rows[key] = {
            "machine_sha256": hashlib.sha256(code).hexdigest(),
            "code_bytes": len(code),
            "sha256": hashlib.sha256(cubin.read_bytes()).hexdigest(),
            "regs": int(re.search(r"REG:(\d+)", sass)[1]),
            "stack": int(re.search(r"STACK:(\d+)", sass)[1]),
            "local": len(re.findall(r" (?:LDL|STL)[. ]", sass)),
            "instructions": len(re.findall(r"/\*[0-9a-f]+\*/\s+(?!/)", sass)),
            "wait": ptx.count("griddepcontrol.wait"),
            "expect": ptx.count("mbarrier.expect_tx"),
            "arrive_expect": ptx.count("mbarrier.arrive.expect_tx"),
            "control": [
                line.split(";")[0].strip()
                for line in sass.splitlines()
                if any(op in line for op in ("ACQBULK", "BAR.SYNC"))
            ],
        }
        assert rows[key]["instructions"] * 16 == len(code) > 0
    (folder / "resources.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tool", default="/usr/local/cuda-13.2/bin/cuobjdump")
    a = p.parse_args()
    inspect(a.folder, a.tool)
