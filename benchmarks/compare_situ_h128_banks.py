"""Screen the common input preparation and validate a full 32K Muon trajectory."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from rtx.experimental_situ_eden import _peaks, _prepare
from rtx.experimental_situ_step import _bank_peaks, _published_grid, _published_peaks

from . import compare_situ_published_model as job
from .compare_situ_mx import inputs
from .compare_situ_publish import summaries
from .profile_tail_updates import observe
from .profile_trained_eden import timed
from .report_situ_h128_dx import ROOT, audit, load
from .situ_h128_muon import Schedule


@torch.no_grad()
def capture(ref, tokens):
    e, _, k, d, h = ref["bank"]
    (x, gu, down, _), _, inv, _ = inputs((e, tokens * k // e, k, d, h))
    sg, sd = (
        torch.randn(*s, device=x.device).mul_(0.02).bfloat16()
        for s in ((1024, d), (d, 512))
    )
    peaks = summaries((gu, down))

    def run(mode):
        if mode == "nv":
            r, f = _published_peaks(x, *peaks, e, True)
        else:
            r, ones, f, df = _bank_peaks(x, sg, sd, *peaks, e, True)
        packed = _published_grid(
            x, gu, down, r, f, inv, 128, 128, e == 128, mode == "codes"
        )
        if mode == "nv":
            dr, ones, df = _peaks(x, sg, sd, 0.5, True)
        else:
            dr = r
        if mode != "codes":
            packed.extend(_prepare(x, [df[:1], dr], "linear_native_row"))
        return [r, f, dr, ones, df, *packed]

    graphs = {}
    for mode in ("nv", "peaks", "codes"):
        run(mode)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            out = run(mode)
        # Retain the closure and every captured input allocation.
        graphs[mode] = (graph, out, run)

    def check():
        for graph, _, _ in graphs.values():
            graph.replay()
        for mode in ("peaks", "codes"):
            for idx, (a, b) in enumerate(
                zip(graphs["nv"][1], graphs[mode][1], strict=True)
            ):
                if not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(("Changed prepared operand", mode, idx))

    check()
    x[::11] = 0
    x[1::23] *= 100
    inv.copy_(inv.roll(1, 0))
    check()
    return graphs, check


@torch.no_grad()
def screen(ref):
    cases = {n: capture(ref, n) for n in (4096, 8192, 16384, 32768)}
    # timed() reports other/reference. Here both policies use NVFP4.
    rows = timed({n: g for n, (g, _) in cases.items()}, bool(ref["reverse"]))
    for _, check in cases.values():
        check()
    factors = {
        n: {
            row["other"]: median(1 / g for g in row["groups"])
            for row in rows
            if row["tokens"] == n
        }
        for n in cases
    }
    large = factors[32768]
    return {"timings": rows, "speed": factors, "winner": max(large, key=large.get)}


def run(a):
    ref = load(ROOT / f"hdxorder{a.experts}.json")
    assert str(torch.cuda.get_device_properties(0).uuid) == ref["device"]
    assert str(torch.__version__) == ref["torch"]
    before = observe()
    if a.mode == "screen":
        result = screen(ref)
    else:
        a.opt, a.control, a.front = "muon", "original", ref["front"]
        a.wide = a.profile = a.scale_pool = a.paired_core = a.align_head = True
        a.schedules = (Schedule(**ref["schedule"]),) * 2
        a.seq, a.batch = ref["seq"], ref["tokens"] // ref["seq"]
        a.tuning, a.down_panel, a.dx_panel = ref["selected"], 128, 128
        a.graph_cast = a.token_stripe = True
        a.core, a.attention_plan, a.prenorm = "packed", None, None
        a.depth, a.seed, a.reverse = ref["depth"], ref["seed"], ref["reverse"]
        a.repeats, a.steps = ref["repeats"], ref["steps"]
        a.share_input = a.mode
        ids = job.make_ids(
            a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
        )
        result = job.compare(a, ids)
        audit(result)
        for key in (
            "data",
            "validation",
            "init",
            "device",
            "params",
            "tokens",
            "orders",
            "steps",
        ):
            assert result[key] == ref[key], key
        assert result["history"]["publish"] == ref["history"]["publish"]
        for new, old in zip(result["checks"], ref["checks"], strict=True):
            assert new["validation"]["publish"] == old["validation"]["publish"]
        for name in ("original", "publish"):
            print(
                name,
                "median F/B/update ms",
                [median(vals) for vals in zip(*result["phase_ms"][name], strict=True)],
            )
    result.update(
        before=before,
        after=observe(),
        mode=a.mode,
        bank=ref["bank"],
        device=ref["device"],
        torch=ref["torch"],
    )
    with a.output.open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("complete", a.mode, result.get("speed", result.get("gain")))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experts", type=int, choices=(64, 128))
    p.add_argument("mode", choices=("screen", "peaks", "codes"))
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
