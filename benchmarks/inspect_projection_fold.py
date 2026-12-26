"""Inspect the three D512 packer bodies and the registered control on SM120."""

import argparse
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path


def build(folder, tool):
    folder.mkdir()
    os.environ.update(
        CUTE_DSL_KEEP="ptx,cubin", CUTE_DSL_DUMP_DIR=str(folder.resolve())
    )
    import torch

    from . import probe_projection_fold as fold
    from . import probe_projection_preset as preset
    from .probe_projection_handoff import _pack_pair_fake, launch

    x = torch.randn((4096, 512), device="cuda", dtype=torch.bfloat16)
    w = torch.randn_like(x[:512])
    q, s, t, u, f = _pack_pair_fake(x, w, x.new_empty(0, dtype=torch.float32), True)
    results = {}
    cases = [
        ("fold", fold, fold.BASE),
        *(("fold", fold, (4, 7168, mode)) for mode in (1, 2, 3)),
        ("fold", fold, (4, 4608, 3)),
        ("fold", fold, (8, 4608, 1)),
        *(("preset", preset, (4, 7168, mode)) for mode in (1, 2)),
    ]
    for name, study, spec in cases:
        before = set(folder.glob("*.cubin"))
        launch(study.pack(spec), 4096, 512, x, w, f, q, s, t, u)
        torch.cuda.synchronize()
        (path,) = set(folder.glob("*.cubin")) - before
        sass = subprocess.check_output(
            [tool, "-res-usage", "-sass", str(path)], text=True
        )
        results[name + "_" + "_".join(map(str, spec))] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "registers": int(re.search(r"REG:(\d+)", sass)[1]),
            "stack": int(re.search(r"STACK:(\d+)", sass)[1]),
            "local_ops": len(re.findall(r" (?:LDL|STL)[. ]", sass)),
            "instructions": len(re.findall(r"/\*[0-9a-f]+\*/\s+(?!/)", sass)),
            "loads_128": sass.count("LDG.E.128"),
            "ptx_divs": path.with_suffix(".ptx").read_text().count("div.rn.f32"),
            "rcps": sass.count("MUFU.RCP"),
        }
    (folder / "resources.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--tool", default="/usr/local/cuda-13.2/bin/cuobjdump")
    args = parser.parse_args()
    build(args.folder, args.tool)
