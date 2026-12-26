"""Assign exclusive E32 and E128 forward and backward time to logical operations."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .report_e32_route_overlap import verify
from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval


def phases(call, arm, layers):
    nv = arm.startswith("nv")
    names = [clean(r[3]) for r in call]

    def find(sub):
        return [i for i, n in enumerate(names) if sub in n]

    def each(sub):
        seq = find(sub)
        assert len(seq) == layers, (sub, seq)
        return seq

    def match(i, *parts):
        return any(k in names[i] for k in parts)

    tags = ["Residual, norm and other"] * len(call)

    def mark(a, b, label):
        assert a < b and set(tags[a:b]) == {"Residual, norm and other"}, (
            a,
            b,
            label,
            tags[a:b],
        )
        tags[a:b] = [label] * (b - a)

    flashf = each("flash_fwd_kernel")
    flashb = each("flash_bwd_dot_do_o")
    wide = layers == 4
    ends = (
        find("TokenReduce")[: layers * 6][5::6]
        if wide and nv
        else find("TokenReduce")[:layers]
    )
    for i, end in zip(flashf, ends, strict=True):
        assert (
            match(i - 2 if wide else i - 3, "Gemm")
            and match(i + 2, "Gemm")
            and match(i - 1, "Rotary")
        )
        if wide:
            assert match(i - 5, "Gemm") and match(i - 4, "Rotary")
            mark(i - 7, i - 6, "QK norm and RoPE")
            mark(i - 6, i - 4, "QKV")
            mark(i - 4, i - 3, "QK norm and RoPE")
            mark(i - 3, i - 1, "QKV")
            mark(i - 1, i, "QK norm and RoPE")
        else:
            mark(i - 4, i - 2, "QKV")
            mark(i - 2, i, "QK norm and RoPE")
        mark(i, i + 1, "Attention")
        mark(i + 1, i + 3, "O")
        route = next(j for j in range(i + 4, end) if match(j, "routing_flatFlatRows"))
        hard = max(j for j in range(route, end) if match(j, "FixedColumns")) + 1
        last = max(j for j in range(hard, end) if match(j, "StableMetadata"))
        mark(i + 4, route, "Router scores")
        mark(route, hard, "Sinkhorn")
        mark(hard, last + 1, "QB, repair and metadata")
        mark(last + 1, end + 1, "Routed SiTU")
        for j in range(hard, last):
            if match(
                j,
                "MXFP8",
                "MixedPeaks",
                "DensePack",
                "PairedSaveGate",
                "PingPongGemm",
                "situ_edenFused",
            ):
                tags[j] = "Shared SiTU"
        if wide:
            if nv:
                assert (
                    match(last + 4, "FmaGate")
                    and match(last + 7, "edenFused")
                    and match(last + 8, "PingPongGemm")
                )
                tags[last + 5 : last + 9] = ["Shared SiTU"] * 4
            else:
                assert match(end - 3, "PrequantGLU") and match(end - 1, "MXFP8Gemm")
                tags[end - 4 : end] = ["Shared SiTU"] * 4
    back = find("log_softmax_backward")[0]
    opt = names.index("reduce_kernel", names.index("fill_reverse_indices_kernel"))
    assert names[opt - 1] == "vectorized_elementwise_kernel"
    mark(ends[-1] + 2, back, "Head and loss")
    mark(back, back + 3, "Head and loss")
    mark(names.index("fill_reverse_indices_kernel"), opt, "Embedding and head")
    shared = each(
        "DualGradientpartialsTrue_rotatedTrue" if nv else "MXFP8OrientedDualQuantKernel"
    )
    routed = each("TokenTilewidth" if nv else "Preparetokens")
    for s, r, end, i in zip(
        shared, routed, each("MetadataBackwardKernel"), flashb, strict=True
    ):
        start = (
            min(r, max(j for j in find("ScatterRow") if j < end))
            if nv
            else r - 1 - int(wide)
        )
        assert "TokenReduce" in names[end - 1]
        mark(s, start, "Shared SiTU")
        mark(start, end, "Routed SiTU")
        proj = i - (5 if nv else 3)
        assert "Gemm" in names[i - 1] and match(
            proj, "DualGradient", "VectorQuad", "InputGradient"
        )
        assert match(end + 10, "FlatRows") and match(end + 11, "log_sigmoid")
        mark(end, end + 11, "Sinkhorn and metadata")
        mark(end + 11, proj - 3, "Router scores")
        mark(proj, i, "O")
        mark(i, i + 3, "Attention")
        if wide:
            assert match(i + 3, "Rotary", "qk_Pack")
            stop = i + (9 if nv else 7)
            assert match(stop - 1, "Gemm")
            mark(i + 3, stop + 2, "QKV + QK norm and RoPE")
        else:
            assert match(i + 3, "Rotary")
            mark(i + 3, i + (11 if nv else 9), "QKV + QK norm and RoPE")
    times, _ = interval(call)
    for phase, lo, hi in (("forward", 0, back), ("backward", back, opt)):
        span = (call[hi][1] - call[lo][1]) / 1000
        sums = defaultdict(float)
        for tag, t in zip(tags[lo:hi], times[lo:hi], strict=True):
            sums[tag] += t / 1000
        sums["Gaps"] = span - sum(sums.values())
        assert sums["Gaps"] >= 0
        yield phase, dict(sums, total=span)


def report(folder, raw):
    wide = "widephase"
    for model, stem, layers in (("E32", "dyprofile", 6), ("E128", wide, 4)):
        for board in (0, 1):
            path = stem + str(board)
            archive = (
                folder.parent / "masked_e32" / "stack" / "gradient_reuse"
                if layers == 6
                else folder
            )
            run = json.loads((archive / (path + ".json")).read_bytes())
            if layers == 6:
                verify(archive, board, run)
                assert run["sites"] == {"nv_side_direct_count": 6}
            else:
                ref = json.loads(
                    (
                        folder.parent
                        / "masked_e128"
                        / (("adamw", "muon")[board] + "741.json")
                    ).read_bytes()
                )
                assert run["init"] == ref["init"] and run["history"] == {
                    k: v[:24] for k, v in ref["history"].items()
                }
            for arm, _, rows in graphs(raw / (path + ".sqlite"), "expert"):
                calls = defaultdict(list)
                for row in rows:
                    calls[row[-1]].append(row)
                assert len(calls) == 12
                for step, call in enumerate(calls.values(), 13):
                    for phase, stats in phases(call, arm, layers):
                        for label, us in stats.items():
                            yield {
                                "model": model,
                                "board": board,
                                "arm": arm[:2],
                                "step": step,
                                "phase": phase,
                                "label": label,
                                "us": us,
                            }


def summarize(data):
    grouped = defaultdict(list)
    for r in data:
        key = (r["model"], r["board"], r["phase"], r["label"], r["arm"])
        grouped[key].append(r["us"])
    for (model, board, phase, label, key) in grouped:
        if key != "mx":
            continue

        def avg(role, k, context=(model, board, phase)):
            values = grouped[(*context, role, k)]
            assert len(values) == 12
            return mean(values) / 1000

        mx = avg(label, "mx")
        nv = avg(label, "nv")
        yield {
            "model": model,
            "GPU": board,
            "phase": phase,
            "operation": label,
            "mx_ms": mx,
            "mx_pct": mx * 100 / avg("total", "mx"),
            "nv_ms": nv,
            "nv_pct": nv * 100 / avg("total", "nv"),
            "speed": mx / nv,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("raw", type=Path)
    a = p.parse_args()
    data = list(report(a.folder, a.raw))
    write(a.folder / "phases.csv", data)
    write(a.folder / "summary.csv", list(summarize(data)))
