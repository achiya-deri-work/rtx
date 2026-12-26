"""Verify same-state E32 training and isolate the backward QKV region in Nsight Systems."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean

from .report_e32_current import OUT as PRIOR
from .report_e32_current import step
from .report_e32_stack import distribution
from .report_e32_traces import clean, graphs, write
from .report_masked_profile import interval

OUT = PRIOR.parent / "rotary"
MX, NV = "mx_repair", "nv_repair"


def timing(root, board):
    from .compare_masked_updates import order, paired

    ref = json.loads((PRIOR / f"e32repair{board}.json").read_bytes())
    rec = json.loads((root / f"rotstudy{board}.json").read_bytes())
    for field in ("ref", "tokens", "steps", "grouped", "screen", "chosen"):
        assert rec[field] == ref[field]
    assert rec["counts"][NV] == ref["counts"][NV]
    keys = [MX, NV, "tile1", "tile2", "tile4"]
    rows = rec["rows"]
    assert [r["key"] for r in rows] == [
        k for g in range(4) for k in order(keys, g, bool(board))
    ]
    for a, b in combinations(keys, 2):
        assert rec["pairs"][f"{a}_to_{b}"] == paired(rows, a, b)
    for k in keys:
        base = MX if k == MX else NV
        if k.startswith("tile"):
            assert rec["rotary_counts"][k] == dict(ref["dense_counts"], rotary=6)
        assert (
            rec["history"][k] == ref["history"][base] and len(rec["history"][k]) == 524
        )
        for chk, other in zip(rec["checks"], ref["checks"], strict=True):
            assert chk["step"] == other["step"]
            assert chk["scores"][k] == other["scores"][base]
        samples = [r for r in rows if r["key"] == k]
        assert [(r["group"], r["step"]) for r in samples] == [
            (i // 4, 44 + 32 * i) for i in range(16)
        ]
        row = {"board": board, "arm": k}
        for f in ("wall_ms", "gpu_ms"):
            row.update(distribution([r[f] for r in samples], f))
        for i, f in enumerate(("forward_ms", "backward_ms", "optimizer_ms")):
            row.update(distribution([r["phase_ms"][i] for r in samples], f))
        for f in ("resident", "peak"):
            row[f + "_MiB"] = rec["setup"][k][f] / 2**20
        for label, control in (("mx", MX), ("control", base)):
            for f in ("wall_ms", "gpu_ms"):
                res = paired(rows, control, k, f)
                tag = f.split("_")[0] + "_vs_" + label
                row[tag] = res["speed"]
                row[tag + "_wins"] = sum(v > 1 for v in res["groups"])
        print(
            board,
            k,
            *(
                round(row[f], 5)
                for f in (
                    "wall_ms_p50",
                    "backward_ms_p50",
                    "wall_vs_mx",
                    "wall_vs_control",
                    "wall_vs_control_wins",
                    "gpu_vs_control",
                )
            ),
        )
        yield row


def regions(rows):
    names = [clean(r[3]) for r in rows]
    times, gap = interval(rows)
    ends = [i for i, n in enumerate(names) if "flash_bwd_convert_dq" in n]
    assert len(ends) == 6
    prep, gemm, span = [], [], 0
    for i in ends:
        first = next(j for j in range(i + 1, i + 14) if "PingPongGemm" in names[j])
        assert "PingPongGemm" in names[first + 1]
        pack = names[i + 1 : first]
        assert sum("RoundAxes" in n for n in pack) == 1
        assert sum("GradientPeaks" in n for n in pack) == 1
        fused = pack[0].startswith("qk_Pack")
        if fused:
            assert pack[1].startswith("value_Pack") and len(pack) == 4
        else:
            assert "Rotary" in pack[0] and "DualGradient" in pack[3] and len(pack) == 6
        # Inductor moves both QK affine reductions after the GEMMs in the fused arm.
        reduce_at = first + 2 if fused else i + 2
        assert names[reduce_at].startswith("triton_red_fused_sum_")
        assert names[reduce_at + 1].startswith("triton_per_fused__to_copy_sum_")
        if fused:
            prep.extend((reduce_at, reduce_at + 1))
        prep.extend(range(i + 1, first))
        gemm.extend((first, first + 1))
        last = max(first + 1, reduce_at + 1)
        span += rows[last][2] - rows[i][2]
    assert len(set(prep + gemm)) == len(prep) + 12
    other = [i for i, n in enumerate(names) if n.startswith("flash_")]

    def ms(idx):
        return sum(times[i] for i in idx) / 1e6

    return {
        "graph_ms": (sum(times) + gap) / 1e6,
        "gap_ms": gap / 1e6,
        "sdpa_ms": ms(other),
        "prep_ms": ms(prep),
        "prep_launches": len(prep),
        "qkv_gemm_ms": ms(gemm),
        "qkv_span_ms": span / 1e6,
        "rounds": step(rows)["rounds"],
    }


def profile(path, board):
    records = {}
    for arm, _, rows in graphs(path, "updated"):
        groups = defaultdict(list)
        for row in rows:
            groups[row[-1]].append(row)
        assert len(groups) == 12
        records[arm] = [regions(r) for r in groups.values()]
        print(
            board,
            arm,
            {k: round(mean(r[k] for r in records[arm]), 4) for k in records[arm][0]},
        )
    assert set(records) == {NV, "tile1"}
    for arm, vals in records.items():
        for i, r in enumerate(vals):
            assert r["rounds"] == records[NV][i]["rounds"]
            yield dict(board=board, arm=arm, step=i + 13, **r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=OUT)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--traces", type=Path)
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    write(
        args.out / "updates.csv",
        [row for i in range(2) for row in timing(args.root, i)],
    )
    if args.traces:
        write(
            args.out / "profile.csv",
            [
                row
                for i in range(2)
                for row in profile(args.traces / f"rottrace{i}.sqlite", i)
            ],
        )
