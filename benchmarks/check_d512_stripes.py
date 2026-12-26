"""Transfer the selected QKV raster and compare outputs, gradients and draws."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from . import compare_d512_stripes as search
from . import report_d512_directions as report
from .compare_d512_adjoint import replay

bench = search.bench
root = bench.ROOT / "update" / "stripes"
digest = bench.frozen.digest


def selection():
    path = bench.ROOT.parent / "d512-m32-0.json"
    ref, plans, hashes = bench.frozen.load(path, bench.ROOT / "trials" / path.stem)
    record = json.loads((root / "screen.json").read_text())
    if (
        record["reference"] != digest(path)
        or record["source"] != digest(Path(search.__file__))
        or record["trials"] != hashes
        or record["board"] != ref["board"]
    ):
        raise ValueError("Changed screen inputs")
    rows = record["rows"]
    if [(row["width"], row["plan"]) for row in rows] != [
        (w, plans["nv"]["qkv"] | {"f": t}) for w in search.STRIPES for t in search.TILES
    ] or any(
        len(row["samples_us"]) != 6
        or not all(0 < v < float("inf") for v in row["samples_us"])
        for row in rows
    ):
        raise ValueError("Incomplete stripe screen")
    choice = min(range(len(rows)), key=lambda i: median(rows[i]["samples_us"]))
    if record["choice"] != choice:
        raise ValueError("Wrong winner")
    report.verify(record["result"], "qkv", 32768, False)
    return ref, plans, rows[choice]


def capture(ref, plans, args, dy):
    torch.compiler.reset()
    torch.manual_seed(321)
    hint = bench.full.BackwardDraws(bench.perf.layers.Layout(), 32768)
    hint.expected = hint.expected[2:3]
    op = bench.dense_fn("nv", "qkv", plans["nv"]["qkv"], ref, 32768)
    with (
        bench.config.patch(
            fallback_random=True,
            emulate_precision_casts=True,
            joint_custom_pre_pass=hint,
        ),
        bench.space.dispatch(plans),
    ):
        return bench.pair.capture(op, args, dy)


def run(dest):
    ref, plans, row = selection()
    other = json.loads((bench.ROOT.parent / "d512-m16-1.json").read_text())
    board = bench.perf.job.board()
    if board != other["board"] or board == ref["board"] or dest.exists():
        raise ValueError("Expected second board and new output file")
    args, _, (dy,) = bench.frozen.tuning.inputs("mx", "qkv", 32768, 512, 1280, 873)
    control = capture(ref, plans, args, dy)
    plans["nv"]["qkv"] = row["plan"]
    checked = []
    with search.deploy(row["width"]):
        challenger = capture(ref, plans, args, dy)
        for case in ("original", "fresh", "zeros"):
            with torch.no_grad():
                if case == "fresh":
                    torch.manual_seed(945)
                    args[0].normal_(std=0.4)
                    args[1].normal_(1, 0.1)
                    args[2].normal_(std=0.02)
                    dy.normal_(std=0.01)
                if case == "zeros":
                    args[0][::7].zero_()
                    args[2][::5].zero_()
                    dy[::11].zero_()
            if not all(
                torch.equal(x.view(torch.uint8), y.view(torch.uint8))
                for x, y in zip(replay(control), replay(challenger), strict=True)
            ):
                raise ValueError(("Different QKV trajectory", case))
            checked.append(case)
        del challenger, control
        torch.cuda.empty_cache()
        ref["setup"]["reverse"] = True
        result = bench.run_role("qkv", ref, plans)
    report.verify(result, "qkv", 32768, True)
    with dest.open("x") as f:
        json.dump(
            {
                "board": board,
                "screen": digest(root / "screen.json"),
                "source": digest(Path(__file__)),
                "checked": checked,
                "result": result,
            },
            f,
            allow_nan=False,
            indent=1,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    bench.perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), bench.perf.batch.mixed.experiment():
        run(a.dest)
