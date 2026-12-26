"""Repeat H128 prepared training on the two shapes also timed with fresh packing."""

import argparse
import json
from pathlib import Path


def run(root, gpu, experts):
    import torch

    from . import compare_situ_adam_finish as adam
    from . import compare_situ_adam_pack as pack

    root.mkdir(parents=True, exist_ok=True)
    path = root / f"e{experts}_gpu{gpu}.json"
    if path.exists():
        raise FileExistsError(path)
    with torch.cuda.stream(torch.cuda.Stream()):
        result = (
            adam.trial(6, bool(gpu))
            if experts == 64
            else pack.run(bool(gpu), pressure=True, screen_only=False, muon=True)
        )
    with path.open("x") as f:
        json.dump(result, f, allow_nan=False)


def report(root):
    from . import report_situ_adam_finish as adam
    from . import report_situ_adam_pack as pack
    from .report_nvfp4_tail import write

    rows = []
    devices = set()
    for gpu in (0, 1):
        a, b = (
            json.loads((root / f"e{e}_gpu{gpu}.json").read_text()) for e in (64, 128)
        )
        assert a["device"] == b["uuid"] and a["torch"] == b["torch"]
        assert b["reverse"] == bool(gpu) and b["optimizer"] == "muon"
        devices.add(a["device"])
        rows.extend(adam.rows(a, 6, gpu))
        for r in pack.rows(b, gpu):
            rows.append(
                {
                    "experts": 128,
                    "tokens": 8192,
                    **r,
                    "pooled": r["base_p50_us"] / r["writer_p50_us"],
                    "minimum": min(r[f"group{i}"] for i in range(1, 5)),
                }
            )
    assert len(devices) == 2
    write(root / "timing.csv", rows)
    for r in rows:
        if r["control"] in ("mx", "dynamic", "square") and r["phase"] in (
            "forward",
            "backward",
            "total",
        ):
            print(
                r["experts"],
                r["device"],
                r["writer"],
                r["control"],
                r["phase"],
                *(
                    round(r[k], 4)
                    for k in ("base_p50_us", "writer_p50_us", "paired", "minimum")
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--gpu", type=int, choices=(0, 1), help="Run on one visible device")
    p.add_argument("--experts", type=int, choices=(64, 128))
    args = p.parse_args()
    if (args.gpu is None) != (args.experts is None):
        p.error("Specify both --gpu and --experts for measurement or neither to audit")
    if args.gpu is None:
        report(args.root)
    else:
        run(args.root, args.gpu, args.experts)
