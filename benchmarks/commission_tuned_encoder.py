"""Measure a separate, one-time schedule search for a bidirectional encoder."""

import argparse
import json
import os
from hashlib import sha256
from pathlib import Path
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from . import check_dense_eden_stack as dense
from . import train_tuned_e128 as routed
from . import tune_masked_dense as screen
from .report_dense_eden_stack import reference_dir

OPTS = ("adamw", "muon")


def read(path):
    return json.loads(path.read_bytes())


def save(path, record):
    with path.open("x") as f:
        json.dump(record, f, allow_nan=False)


def stamp():
    torch.cuda.synchronize()
    return perf_counter()


def metadata(board, width, kind):
    return {
        "opt": OPTS[board],
        "width": width,
        "kind": kind,
        "pid": os.getpid(),
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
    }


def dense_args(opt, width):
    source = reference_dir(width, opt)
    ref = read(source / f"{opt}742.json")
    plans = source / "plans.json"
    if not plans.exists():
        plans = Path("docs/nvfp4_goal/masked_dense") / f"d{width}" / "plans.json"
    assert sha256(plans.read_bytes()).hexdigest() == ref["screen"]
    a = SimpleNamespace(
        opt=opt,
        seed=742,
        batch=16,
        seq=512,
        steps=1500,
        inline_phases=True,
        masked_bytes=True,
        group_dense_muon=opt == "muon",
        plans=read(plans),
    )
    return a, ref


def dense_mx(width):
    args, _, _, dy = screen.bench.inputs((8192, width, screen.SHAPES[width][0]))
    reference = screen.bench.oracle(args, None, None, dy)
    rows = []
    for idx in range(3):
        op, plan = screen.bench.candidate("dense", "mx", None, idx, None, None)
        ms, scores = screen.bench.screen(screen.bench.capture(op, args, dy), reference)
        rows.append({"config": plan, "ms": ms, "scores": scores})
    result = {
        "situ": {"plan": min(rows, key=lambda r: r["ms"][2])["config"], "rows": rows}
    }
    for role, n in (("qkv", 3 * width), ("out", width)):
        w = (torch.randn(n, width, device="cuda") * 0.02).bfloat16().requires_grad_()
        rows = screen.mx_trials(args[0], w)
        result[role] = {
            "plan": min(rows, key=lambda r: median(r["ms"]))["config"],
            "rows": rows,
        }
    return result


def run(board, width, folder, kind):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (kind + ".json")
    if path.exists():
        raise FileExistsError(path)
    opt = OPTS[board]
    rec = metadata(board, width, kind)
    if width == 768:
        routed.job.control.settings()
    else:
        dense.job.settings()
    torch.cuda.reset_peak_memory_stats()
    start = stamp()
    if width == 768:
        if kind == "publication":
            result = routed.run(board, folder, kind)
            assert result["selection"]["trials"] == 2
        else:
            with routed.job.packed.test.setup(opt):
                result = routed.search.tune(opt, folder, kind == "nv")
            assert all(r["trials"] > 0 for r in result.values())
    elif kind == "nv":
        a, ref = dense_args(opt, width)
        model = dense.build(a, "publish")
        assert dense.job.digest(model.parameters()) == ref["init"]
        result = dense.tune(model, folder / "training")
        assert [t["trials"] for t in result[:3]] == [32] * 3
    elif kind == "mx":
        result = dense_mx(width)
    else:
        raise ValueError(kind)
    save(path, result)
    rec.update(
        seconds=stamp() - start,
        peak=torch.cuda.max_memory_allocated(),
        result_hash=sha256(path.read_bytes()).hexdigest(),
        source=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    save(folder / (kind + ".setup.json"), rec)
    print("search", rec, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("width", type=int, choices=(512, 768, 1024))
    p.add_argument("folder", type=Path)
    p.add_argument("kind", choices=("mx", "nv", "publication"))
    args = p.parse_args()
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.width, args.folder, args.kind)
