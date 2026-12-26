"""Rescore the bidirectional 8K/32K whole-update studies from timing windows."""

import argparse
import json
from pathlib import Path
from statistics import median

from .compare_masked_updates import paired
from .confirm_dense_pack import verify
from .report_e32_stack import distribution
from .report_e32_traces import write
from .report_masked_e128 import verify_pair

ROOT = Path("docs/nvfp4_goal")
TARGET = 1.25


def measure(path, model, opt, arm, tokens, *, base="mx"):
    run = json.loads(path.read_bytes())
    if arm == "B":
        seed = run["seed"]
        if model == "E128-depth8":
            from .report_deep_e128 import read
            from .report_deep_e128 import verify as verify_deep

            assert tokens == 32768
            verify_deep(run, opt, seed, read(path.parent.parent / path.name))
        else:
            verify_pair(run, opt, seed, tokens)
        if "overlap" in path.parts and model == "D512":
            verify(run, seed, run["recipe"]["width"], opt, overlap=True)
        elif "confirm1024" in path.parts or "pack_grid" in path.parts:
            verify(run, seed, run["recipe"]["width"], opt)
        rows = [dict(r, key=r["arm"]) for r in run["rows"]]
        base = "A"
        ratios = run["ratios"]["wall_ms"]
        steps = run["steps"]
    else:
        seed = 741
        assert run.get("opt", run.get("meta", {}).get("opt")) == opt
        rows = run["rows"]
        if model == "E32":
            from .report_e32_route_overlap import verify as verify_routing

            board = int(opt == "muon")
            verify_routing(path.parent, board, run)
            matched = path.parent.name == "residual"
            if matched:
                from .report_e32_residual import check

                check(path, board, run)
                assert path.stem == f"ematch{board}"
                assert arm in ("nv_side_v4_count", "nv_side_norm2_count")
                assert base == "mx" + arm[2:]
                assert run["history"][arm] == run["history"]["nv_side_direct_count"]
                assert run["history"][base] == run["history"]["mx_side_count"]
                reverse = False
            elif arm in ("nv_side_cast_count", "nv_side_direct_count"):
                variant = arm.split("_")[2]
                assert path.stem == f"e{variant}{board}"
                assert run["sites"] == {arm: 6}
                assert run["plans"][arm] == run["plans"]["nv_side_count"]
                reverse = variant == "cast"
            else:
                assert arm == "nv_side_count"
                reverse = path.name.startswith("ecombine")
            assert run["reverse"] == (bool(board) ^ reverse)
            assert run["count_tile"] == [512, 2]
            if not matched:
                assert base == "mx_side_count"
                assert run["history"][arm] == run["history"]["nv"]
                assert run["history"][base] == run["history"]["mx"]
            assert run["variants"][base][1] == run["variants"][arm][1] == 2048
            shared = run["plans"][arm]["shared"]
            assert shared["down_parallel"] == shared["gu_parallel"] == "dw_first"
            assert shared["down_dw_tile"] == shared["gu_dw_tile"] == "64x128"
        ratios = run["pairs"][base + "_to_" + arm]["groups"]
        steps = 524
        assert [r["step"] for r in run["checks"]] == [12, 140, 268, 396, 524]
        assert all(len(run["history"][k]) == steps for k in [base, arm])
    assert ratios == paired(rows, base, arm)["groups"]
    timing = {}
    for k, name in ((base, "mx"), (arm, "nv")):
        sample = [r for r in rows if r["key"] == k]
        assert all(sum(r["group"] == g for r in sample) == 4 for g in range(4))
        timing.update(distribution([r["wall_ms"] for r in sample], name + "_ms"))
        for i, p in enumerate(("fwd", "bwd", "opt")):
            timing[name + "_" + p + "_ms"] = median(r["phase_ms"][i] for r in sample)
    return dict(
        model=model,
        opt=opt,
        tokens=tokens,
        seed=seed,
        steps=steps,
        arm=arm,
        baseline=base,
        target=TARGET,
        speed=paired(rows, base, arm)["speed"],
        minimum=min(ratios),
        passes=sum(v >= TARGET for v in ratios),
        gap_ms=max(0, timing["nv_ms_p50"] - timing["mx_ms_p50"] / TARGET),
        **timing,
        source=str(path.relative_to(ROOT)),
    )


def records(*, active=False):
    dense = ROOT / "masked_dense"
    refresh = dense / "refresh"
    for seed in range(741, 744):
        for model, opt, folder, tokens in (
            ("D512", "adamw", refresh / "overlap", 8192),
            ("D512", "muon", refresh / "overlap", 8192),
            ("D1024", "adamw", dense / "d1024", 8192),
            ("D1024", "muon", refresh / "confirm1024", 8192),
            ("E128", "adamw", ROOT / "masked_e128", 32768),
            ("E128", "muon", ROOT / "masked_e128", 32768),
        ):
            yield measure(folder / f"{opt}{seed}.json", model, opt, "B", tokens)
        if active:
            for opt in ("adamw", "muon"):
                path = ROOT / "masked_e128" / "depth8" / f"{opt}{seed}.json"
                yield measure(path, "E128-depth8", opt, "B", 32768)
    if active:
        return
    for i, opt in enumerate(("adamw", "muon")):
        for variant in ("cast", "direct"):
            yield measure(
                ROOT
                / "masked_e32"
                / "stack"
                / "gradient_reuse"
                / f"e{variant}{i}.json",
                "E32",
                opt,
                f"nv_side_{variant}_count",
                8192,
                base="mx_side_count",
            )
    for i, opt in enumerate(("adamw", "muon")):
        for tile in ("v4", "norm2"):
            yield measure(
                ROOT / "masked_e32" / "stack" / "residual" / f"ematch{i}.json",
                "E32",
                opt,
                f"nv_side_{tile}_count",
                8192,
                base=f"mx_side_{tile}_count",
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument(
        "--active",
        action="store_true",
        help="Include the eight-block E128 and omit deferred E32 studies",
    )
    args = p.parse_args()
    write(args.out, list(records(active=args.active)))
