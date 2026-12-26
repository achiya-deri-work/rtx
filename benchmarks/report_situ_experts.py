"""Join routed SiTU graph timelines to per-node counters by launch identity."""

import argparse
import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import median

from .report_situ_backward import counters


def operation(name, case, seen, grid, registers, shared=None):
    if "ReusePack" in name:
        if not case.get("square_weights"):
            raise ValueError("Square weights missing from capture metadata")
        return "X + scales" if seen["gradient peaks"] else "weighted Z + scales"
    if "JointPartners" in name:
        e, c, k, d, h = case["shape"]
        m = e * c
        plan = case["plan"]
        down = not seen["gradient peaks"]
        family = "down" if down else "gate_up"

        def tiles(key, elements):
            return elements // (128 * int(plan[key].split("x")[0]))

        def rounds(elements):
            return min(1024, elements // 8192)

        if down:
            count = (
                tiles("z_tile", m * h)
                + tiles("down_tile", e * d * h)
                + rounds(m * d)
                + rounds(m * d // k)
            )
        else:
            count = (
                tiles("gu_tile", 2 * e * d * h)
                + tiles("x_tile", m * d)
                + 2 * rounds(2 * m * h)
            )
        if (
            plan["partner_fusion"] not in (family, "both")
            or grid != (count, 1, 1)
            or seen[family]
        ):
            raise ValueError(f"Unexpected joint {family} grid {grid}")
        seen[family] += 1
        return "weighted Z + down + scales" if down else "gate/up + X + scales"
    if "PingPongGemm" in name:
        e, c, _, d, h = case["shape"]
        shape = name.split("gmemalign16o")[1]
        for rows, inner, op in [
            (d, c, "down dW"),
            (c, d, "hidden GEMM"),
            (c, 2 * h, "dX"),
            (2 * h, c, "gate/up dW"),
        ]:
            if shape.startswith(f"{rows}{inner}{e}{inner}1"):
                # At capacity == model width the first MX product consumes
                # the token gradient, before the SiTU derivative.
                if c == d and rows == d and inner == c and case["arm"] != "eden":
                    return "down dW" if seen["derivative"] else "hidden GEMM"
                if c == 2 * h and rows == c and inner == c:
                    # Both input signatures are identical. The short kernel
                    # name omits output factors and launch order can vary.
                    return "dX or gate/up dW"
                return op
    if "situ_edenPrepare" in name:
        # Inductor may move the row pack past the first dW. Only the
        # transpose takes an int32 token index. For the four paired partners
        # validate launch sizes against this study's 16/32-column schedules.
        e, c, k, d, h = case["shape"]
        m = e * c
        if "_object_at__tensorptrbf16_gmem" in name:
            if "tensorptri32_" in name:
                op, expected = "G gather + transpose", m * d // 4096
            else:
                op, expected = "G row pack", m * d // (k * 512)
        else:
            # Filter by launch geometry first. A 128 x C transpose uses
            # exactly 128*(C+1)-1 FP32 scratch elements. At C=16, weighted
            # Z and gate/up may also tie. The latter needs gradient peaks
            # from the derivative, while Z is issued before the projection.
            options = (
                ("weighted Z + scales", m * h // 2048, m * d, 16),
                ("down partner + scales", e * d * h // 2048, m * d // k, 16),
                ("gate/up partner + scales", 2 * e * d * h // 2048, 2 * m * h, 16),
                ("X partner + scales", m * d // 4096, 2 * m * h, 32),
            )
            matches = [
                (label, cols)
                for label, tiles, gradient, cols in options
                if grid[0] == tiles + min(1024, gradient // 8192)
            ]
            if len(matches) > 1 and shared is not None:
                matches = [v for v in matches if shared == 4 * (128 * (v[1] + 1) - 1)]
            if {v[0] for v in matches} == {
                "weighted Z + scales",
                "gate/up partner + scales",
            }:
                matches = [
                    v
                    for v in matches
                    if v[0].startswith("gate" if seen["gradient peaks"] else "weighted")
                ]
            if len(matches) > 1 and shared is None:
                matches = [
                    v
                    for v in matches
                    if registers in ((54, 55, 56) if v[1] == 32 else (40,))
                ]
            if len(matches) != 1 or seen[matches[0][0]]:
                raise ValueError(
                    f"Unknown partner grid {grid} or registers {registers}"
                )
            op = matches[0][0]
            seen[op] += 1
            return op
        if grid != (expected, 1, 1):
            raise ValueError(f"Unexpected {op} grid {grid} vs {expected}")
        return op
    if "Derivativeexperts" in name:
        seen["derivative"] += 1
        return "MX derivative"
    for key, op in (
        ("CastRow", "G cast + row pack"),
        ("situ_token_dw", "G cast"),
        ("GradientPeaks", "gradient peaks"),
        ("DownPeaks", "down scaling maxima"),
        ("PackedGather", "packed G gather"),
        ("GatherGradient", "packed G gather"),
        ("adjointHidden", "hidden GEMM"),
        ("Derivativedirectionpaired", "paired derivatives + route dot"),
        ("Derivativedirectionx", "dX derivative + route dot"),
        ("Derivativedirectionw", "dW derivative"),
        ("situ_edenFused", "fused adjoint + route dot"),
        ("TokenReduce", "dX combine"),
        ("ExpertQuantPortfolio", "MX weights"),
        ("Preparetokens", "MX gradient prep"),
        ("RoutedMovement", "MX route gradient"),
        ("RouteFromIndex", "MX route gradient"),
        ("distribution_elementwise", "RNG"),
        ("fused_rand", "RNG"),
        ("triton_", "scales and reductions"),
    ):
        if key in name:
            seen[op] += 1
            return op
    raise ValueError(name)


def forward_operation(name):
    # Avoid relying on Inductor ordering. Two MX quantizers can have
    # identical short names, so attribute them to a common category.
    if "SquareWeights" in name:
        if "_gateTrue_" in name:
            return "gate/up square pack"
        if "_gateFalse_" in name:
            return "down square pack"
    for fragment, label in (
        ("rows_Peaks", "current maxima and equalization"),
        ("finish_Peaks", "finalize maxima"),
        ("situ_edenPrepare", "activation or row weight pack"),
        ("Gathertokens", "gather"),
        ("situ_edenFused", "gate/up GEMM + SiTU"),
        ("situ_eden_gateGate", "gate/up GEMM + SiTU"),
        ("GateEpilogue", "gate/up GEMM + SiTU"),
        ("PingPongGemm", "down GEMM"),
        ("TokenReduce", "combine"),
        ("NVFP4DualQuantKernel", "dual pack"),
        ("NVFP4QuantKernel", "quantize"),
        ("triton_", "compiler pointwise or reduction"),
    ):
        if fragment in name:
            return label
    return name.split("_object")[0][:125]


def collect(timeline, counts, *, include_forward=False):
    cases = json.loads(timeline.with_suffix(".json").read_text())
    matched = json.loads(counts.with_suffix(".json").read_text()) if counts else []
    counter_cases = {(r["index"], r["arm"]) for r in matched}
    src = iter(counters(counts)) if counts else iter(())
    db = sqlite3.connect(f"file:{timeline}?mode=ro", uri=True)
    graphs = [
        r[0]
        for r in db.execute(
            "select distinct graphId from CUPTI_ACTIVITY_KIND_KERNEL where graphId is not null order by graphId"
        )
    ]
    result = []
    current = iter(matched)
    for case, f, b in zip(cases, graphs[::2], graphs[1::2], strict=True):
        join = (case["index"], case["arm"]) in counter_cases
        if join:
            check = next(current)
            if any(check[k] != case[k] for k in ("shape", "arm", "index")) or (
                case["arm"] == "eden"
                and (
                    check.get("rotation_size", 128) != case.get("rotation_size", 128)
                    or check.get("square_weights", False)
                    != case.get("square_weights", False)
                    or check.get("plan") != case.get("plan")
                )
            ):
                raise ValueError("mismatched counter case")
        seen = defaultdict(int)
        phases = {}
        for graph in (f, b):
            nodes = []
            if graph == b and join and case["arm"] == "eden":
                for _ in range(2):
                    if "FillFunctor" not in next(src)[0]:
                        raise ValueError("Unexpected graph RNG setup")
            rows = defaultdict(list)
            for r in db.execute(
                """select graphNodeId,v.value,gridX,gridY,gridZ,blockX,blockY,blockZ,registersPerThread,dynamicSharedMemory,streamId,start,end
            from CUPTI_ACTIVITY_KIND_KERNEL a join StringIds v on a.shortName=v.id where graphId=? order by graphNodeId,start""",
                (graph,),
            ):
                rows[r[0]].append(r)
            if len({r[-3] for launches in rows.values() for r in launches}) != 1:
                raise ValueError("expected single-stream graph")
            for values in rows.values():
                v = values[0]
                if len(values) != case["count"] or any(
                    r[:-2] != v[:-2] for r in values
                ):
                    raise ValueError("changed node")
                metrics = {}
                if join:
                    name, grid, block, metrics = next(src)
                    if (
                        v[1] not in name
                        or grid != v[2:5]
                        or block != v[5:8]
                        or metrics["reg"] != v[8]
                    ):
                        raise ValueError(
                            (graph, v[1][:70], name[:70], grid, block, v[2:9])
                        )
                if graph == b or include_forward:
                    samples = [(r[-1] - r[-2]) / 1000 for r in values]
                    nodes.append(
                        dict(
                            op=operation(v[1], case, seen, v[2:5], v[8], v[9])
                            if graph == b
                            else forward_operation(v[1]),
                            kernel=v[1].split("_object")[0][:125],
                            grid=v[2:5],
                            block=v[5:8],
                            shared=v[9],
                            registers=v[8],
                            us=median(samples),
                            samples_us=samples,
                            **metrics,
                        )
                    )
            if graph == f and not include_forward:
                continue
            spans = [
                (max(x[-1] for x in replay) - min(x[-2] for x in replay)) / 1000
                for replay in zip(*rows.values(), strict=True)
            ]
            gaps = [
                s - sum(n["samples_us"][i] for n in nodes) for i, s in enumerate(spans)
            ]
            if graph == f:
                phases.update(
                    forward_span_us=median(spans),
                    forward_gaps_us=median(gaps),
                    forward_nodes=nodes,
                )
            else:
                phases.update(
                    backward_span_us=median(spans), gaps_us=median(gaps), nodes=nodes
                )
        result.append(dict(**case, **phases))
    if next(src, None) is not None or next(current, None) is not None:
        raise ValueError("extra counter rows")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("timeline", type=Path)
    p.add_argument("--counters", type=Path)
    p.add_argument("--include-forward", action="store_true")
    p.add_argument("report", type=Path)
    args = p.parse_args()
    args.report.write_text(
        json.dumps(
            collect(args.timeline, args.counters, include_forward=args.include_forward),
            allow_nan=False,
        )
        + "\n"
    )
