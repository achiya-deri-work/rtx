"""H128 transfer of optimizer packing and backward ordering to E32 and E64."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx.experimental_situ_moe import SiTUExpertSchedule

from . import compare_situ_adam_pack as base
from . import compare_situ_step as schedules
from .compare_situ_packed_decoder import sequence
from .situ_backward_order import InputFirst
from .train_situ_router_projection import signature

ROOT = Path("docs/nvfp4_goal/directional/writeback/transfer")
CASES = {
    5: (32, 512, 4, 512, 128),
    0: (32, 1024, 4, 512, 128),
    6: (64, 512, 8, 1024, 128),
}


def source(idx):
    return Path("docs/nvfp4_goal") / (
        "paired_fma/adj0.json" if idx == 5 else "last_use/streamreg0.json"
    )


def hashes(idx):
    return {
        str(p.resolve().relative_to(Path.cwd())): signature(p)
        for p in (
            Path(__file__),
            Path(base.__file__),
            Path(base.pub.__file__),
            source(idx),
            Path("benchmarks/situ_adam_pack.py"),
            Path("benchmarks/situ_backward_order.py"),
            Path("benchmarks/situ_directional.py"),
            ROOT / "protocol.md",
        )
    }


def plans(idx):
    shape, p = schedules.schedules(idx, wide=True)
    assert tuple(shape) == CASES[idx]
    row = next(
        r
        for r in json.loads(source(idx).read_text())
        if tuple(r["shape"]) == CASES[idx]
    )
    assert json.loads(json.dumps(p["mx"].to_dict())) == row["mx"]
    return {"mx": p["mx"], "nv": SiTUExpertSchedule(**row["nv"])}


def run(idx, reverse):
    shape = CASES[idx]
    cfg = plans(idx)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    arms = {}
    counts = {}
    setup = {}
    keys = ("separate", "dynamic", "staged", "mx")
    # Earlier E64 trials chose ascending CTA order for the joint current pack.
    original = base.grid.build

    def ascending(key, plans, work, ref, optimizer, order):
        return original(
            key,
            plans,
            work,
            ref,
            optimizer,
            "registered_forward" if order == "registered" else order,
        )

    for key in keys[::-1] if reverse else keys:
        print("build", idx, key, flush=True)
        start = time.perf_counter()
        rewrite = InputFirst(("routed",), share_gradient=False)
        with (
            config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
            patch.object(base.grid, "build", ascending),
        ):
            arms[key] = base.build(key, cfg, work, ref)
        setup[key] = time.perf_counter() - start
        assert (
            rewrite.counts["routed"]
            == rewrite.counts["input_first"]
            == int(key != "mx")
        ), rewrite.counts
        counts[key] = dict(rewrite.counts)
    base.verify(arms, work, ["staged"])
    for arm in arms.values():
        arm.opt.restore(work[0][1:3])
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    groups = []
    for g, order in enumerate(("AB" * 4, *base.pub.ORDERS), start=-1):
        if reverse:
            order = order.translate(str.maketrans("AB", "BA"))
        if g > 0:
            time.sleep(4)
        records = []
        for name in sequence(g, order, reverse):
            key = {"delayed": "staged", "fresh": "dynamic", "mx": "mx"}[name]
            torch.manual_seed(5200 + g * 100 + sum(r["key"] == key for r in records))
            samples = base.pub.clock(arms[key], 6, traffic)
            records.append({"key": key, "ms": samples})
        if g >= 0:
            groups.append(records)
        for key in ("staged", "dynamic", "mx"):
            base.valid(arms[key])
        print(idx, g, flush=True)
    return {
        "case": idx,
        "shape": shape,
        "mx": cfg["mx"].to_dict(),
        "nv": asdict(cfg["nv"]),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "setup_s": setup,
        "reverse": reverse,
        "sweep_mib": 256,
        "updates": 6,
        "sources": hashes(idx),
        "counts": counts,
        "checks": {k: r.checks for k, r in arms.items()},
        "groups": groups,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--cases", type=int, nargs="+", default=list(CASES), choices=CASES)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for idx in a.cases:
            path = a.out / f"case{idx}gpu{int(a.reverse)}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(idx, a.reverse)
            with path.open("x") as dst:
                json.dump(result, dst, allow_nan=False)
