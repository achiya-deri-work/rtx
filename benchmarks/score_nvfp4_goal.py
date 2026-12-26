"""Rebuild per-shape comparisons from the paired graph observations."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def quantile(samples, q):
    s = sorted(samples)
    x = (len(s) - 1) * q
    a = int(x)
    return s[a] + (s[min(a + 1, len(s) - 1)] - s[a]) * (x - a)


def observations(row, forward_only, candidate):
    if forward_only:
        for group in row["groups"]:
            yield [group["A"], group["B"]]
    else:
        for group in row["groups"]:
            yield [[r[1:] for r in group if r[0] == a] for a in ("mx", candidate)]


def handoff_record(data):
    """Translate the registered four-way Direct comparison into scorecard fields."""
    if (
        data.get("runtime") is not True
        or data.get("shape") != [4096, 512, 512]
        or data.get("checked_seeds") != {f"wave{i}": [711, 712, 713] for i in range(4)}
    ):
        raise ValueError("Expected a registered handoff comparison")

    def name(key):
        return key.replace("wave", "nv")

    trials = {}
    for key, config in data["plans"].items():
        if key.startswith("wave"):
            config = {
                "fwd": f"handoff_{config['stages']}",
                "dw": config["dw"],
                "prepack": False,
                "parallel": "dw_first",
            }
        trials[name(key)] = {"config": config, "ms": data["ms"][key]}
    selection = {name(k): name(v) for k, v in data["selected"].items()}
    for idx in range(4):
        if trials[f"nv{idx}"]["config"] != {
            "fwd": f"handoff_{3 + idx // 2}",
            "dw": ("64x64", "64x128")[idx % 2],
            "prepack": False,
            "parallel": "dw_first",
        }:
            raise ValueError("Unexpected K512 projection schedule")
    # compare_projection_wave validates each candidate on seeds 711, 712, 713.
    return dict(
        data["pairs"]["mx"],
        shape=data["shape"],
        reverse=data["reverse"],
        trials=trials,
        selected=selection,
        checks=len(data["checked_seeds"][data["selected"]["wave"]]),
        incumbent=data["pairs"]["base"],
        nv=trials[selection["nv"]]["config"],
    )


def score(label, row):
    if label.startswith("projection_direct/"):
        trials = row["trials"]
        selected = row["selected"]
        if (
            row["reverse"] is not label.endswith("1")
            or row["checks"] != 3
            or row["replays_per_sample"] != 12
            or len(row["incumbent"]["groups"]) != 4
            or row["nv"] != trials[selected["nv"]]["config"]
            or row["nv"]["prepack"] is not False
        ):
            raise ValueError(
                "Expected paired direct projections with matched replay checks"
            )
        if label.startswith("projection_direct/fork") and (
            row.get("baseline") != "serial_direct"
            or row["nv"].get("parallel") != "dw_first"
            or any(
                trials[f"nv{j}"]["config"]
                != {**trials[f"base{j}"]["config"], "parallel": "dw_first"}
                or trials[f"base{j}"]["config"].get("parallel", "serial") != "serial"
                for j in range(4)
            )
        ):
            raise ValueError("Expected serial and dw_first with matching schedules")
        for arm in ("mx", "base", "nv"):
            keys = [f"{arm}{j}" for j in range(4)]
            if any(len(trials[k]["ms"]) != 2 for k in keys) or selected[arm] != min(
                keys, key=lambda k: median(t[2] for t in trials[k]["ms"])
            ):
                raise ValueError("Expected four candidates selected by joint time")

    if label.startswith("last_use/"):
        plan = row["nv"]
        if (
            row.get("boundary") != "fp32"
            or row.get("reverse") is not label.endswith("1")
            or plan.get("adjoint") != "paired_stream"
            or plan.get("fixed_weight_scale")
            or not all(plan.get(k) is True for k in ("joint_scatter", "scatter_dy"))
            or set(row.get("checks", {})) != {"base", "nv", "mx"}
            or row.get("control_adjoint")
            != ("paired_fma" if row["shape"][0] == 32 else "paired_wide")
            or len(row.get("incumbent", {}).get("groups", [])) != 4
        ):
            raise ValueError(
                "Expected FP32 last-use comparison against the previous schedule and MXFP8"
            )
    if label.startswith("paired_fma/"):
        plan = row["nv"]
        if (
            plan.get("adjoint") != "paired_fma"
            or not plan.get("joint_scatter")
            or plan.get("fixed_weight_scale")
            or set(row.get("checks", {})) != {"base", "nv", "mx"}
            or len(row.get("incumbent", {}).get("groups", [])) != 4
            or any(
                len(
                    row.get("stress", {})
                    .get(kind, {})
                    .get("base", {})
                    .get("groups", [])
                )
                != 4
                for kind in ("zero_rows", "zero_weights")
            )
        ):
            raise ValueError("Expected corrected paired derivative and both controls")
    if label.startswith("joint_scatter/"):
        plan = row["nv"]
        if (
            row.get("choice") != "joint"
            or not all(
                plan.get(k) is True
                for k in (
                    "joint_scatter",
                    "weights_first",
                    "grouped_scales",
                    "scatter_input",
                )
            )
            or plan.get("fixed_weight_scale")
            or plan.get("overlap_scan") not in ("gate_cta", "gate_stream")
            or set(row.get("checks", {})) != {"base", "joint", "mx"}
            or len(row.get("incumbent", {}).get("groups", [])) != 4
        ):
            raise ValueError("Expected registered joint scatter with both controls")
    if label.startswith("projection_stores/") and (
        row.get("nv", {}).get("wide_store") is not True
        or row["nv"].get("k128") is not False
        or row.get("reverse", False) is not label.startswith("projection_stores/rev")
    ):
        raise ValueError("Expected the registered K256 forward store and capture order")
    fwd = label in ("infer", "frozen", "frozen_row")
    candidate = "grouped" if label == "scatter_5090_mx" else "nv"
    if label.startswith("fma_panels/"):
        plan = row["nv"]
        if (
            row.get("choice") != "fma"
            or plan.get("gate") != "fma"
            or plan.get("wide_down") is not True
            or not plan.get("down_panel")
            or plan.get("fixed_weight_scale")
            or plan.get("overlap_scan")
            not in ("gate_cta", "gate_stream", "down_stream")
            or set(row.get("checks", {})) != {"base", "fma", "mx"}
        ):
            raise ValueError("Expected the registered FMA gate and wide panel")
    if label.startswith("retention/"):
        plan = row["nv"]
        order = "down_stream" if row["shape"][1] < 512 else "gate_stream"
        if (
            row.get("choice") != "stream"
            or not plan.get("weights_first")
            or plan.get("overlap_scan") != order
            or set(row.get("checks", {})) != {"base", "stream", "mx"}
        ):
            raise ValueError("Expected the registered streaming pack and both controls")
    if label.startswith("bank_scales/"):
        plan = row["nv"]
        order = "down_cta" if row["shape"][1] < 512 else "gate_cta"
        if (
            row.get("choice") != "registered"
            or not plan.get("weights_first")
            or plan.get("overlap_scan") != order
            or set(row.get("checks", {})) != {"base", "registered", "mx"}
        ):
            raise ValueError("Expected the registered block maximum and both controls")
    if label.startswith("overlap/"):
        plan = row["nv"]
        if (
            not row.get("locked")
            or not row.get("registered")
            or not plan["weights_first"]
            or plan["overlap_scan"] not in ("gate", "down")
            or row["choice"] != plan["overlap_scan"][0] + "1_2048"
        ):
            raise ValueError("Expected a locked square weight overlap comparison")
    if label.startswith("gate_exchange/"):
        if not row["logical"] or row["stages"] != 3:
            raise ValueError("Expected the logical register gate")
        candidate = "register"
        row = {"shape": row["shape"], **row["pairs"]["mx"]}
    groups = list(observations(row, fwd, candidate))
    assert len(groups) == 4
    shape = row["shape"]
    tokens = shape[0] if len(shape) == 3 else shape[0] * shape[1] // shape[2]
    thresholds = (
        1.35,
        1.20 if label.startswith(("proj", "pairedpack")) else 1.35,
        None,
    )
    for i, phase in enumerate(
        ("forward",) if fwd else ("forward", "backward", "joint")
    ):
        samples = [[], []]
        ratios = []
        for group in groups:
            pair = []
            for k, arm in enumerate(group):
                assert len(arm) == 4
                values = [t if fwd else t[i] for t in arm]
                samples[k].extend(values)
                pair.append(median(values))
            ratios.append(pair[0] / pair[1])
        value = 1 / median(1 / t for t in ratios)
        assert abs(value - (row["speedup"] if fwd else row["speedup"][i])) < 1e-6
        floor = thresholds[i]
        info = {
            "study": label,
            "shape": "x".join(map(str, shape)),
            "tokens": tokens,
            "phase": phase,
            "target": floor,
            "groups_at_target": sum(r >= floor for r in ratios) if floor else None,
            "speedup": round(value, 5),
            "min_group": round(min(ratios), 5),
            "max_group": round(max(ratios), 5),
            "samples_per_arm": len(samples[0]),
        }
        for arm, ts in zip(("mx", "nv"), samples, strict=True):
            for p in (50, 95, 99):
                info[f"{arm}_p{p}_us"] = round(1000 * quantile(ts, p / 100), 3)
        yield info


# Preferred comparable single-microbatch studies, in order of precedence.
# Use both phases from one schedule. Exclude fixed outer MoE weights,
# gradient accumulation, six-call graphs and changed RNG lowering.
STUDIES = {
    "dense": ("dense_tiles/registered0", "densewide", "rht16", "dense"),
    "routed": (
        "last_use/streamreg0",
        "paired_fma/adj0",
        "joint_scatter/jreg0",
        "fma_panels/freg0",
        "retention/evreg0",
        "bank_scales/blockreg0",
        "overlap/or0",
        "gate_exchange/prod0b",
        "gate_exchange/layerlog1",
        "gradient_tiles/dydirect0",
        "gradient_tiles/dydirect1",
        "partner_tiles/reg_tile0",
        "partner_tiles/reg_tile1",
        "rowpanel0",
        "scatter_5090_mx",
        "expertorder",
        "expertwide",
        "panels_dynamic",
        "moe",
        "h256",
    ),
    "projection": (
        "projection_direct/handoff/confirm0",
        "projection_direct/fork0",
        "projection_direct/dir0",
        "projection_stores/regstore0",
        "projwidebase0",
        "projcompact",
        "projexpanded",
        "projtuned",
    ),
}
REPEATS = {
    "projection_direct/handoff/confirm0": "projection_direct/handoff/confirm1",
    "projection_direct/fork0": "projection_direct/fork1",
    "projection_direct/dir0": "projection_direct/dir1",
    "last_use/streamreg0": "last_use/streamreg1",
    "paired_fma/adj0": "paired_fma/adj1",
    "joint_scatter/jreg0": "joint_scatter/jreg1",
    "fma_panels/freg0": "fma_panels/freg1",
    "retention/evreg0": "retention/evreg1",
    "bank_scales/blockreg0": "bank_scales/blockreg1",
    "overlap/or0": "overlap/or1",
    "dense_tiles/registered0": "dense_tiles/registered1",
    "gate_exchange/prod0b": "gate_exchange/layerlog1",
    "gradient_tiles/dydirect0": "gradient_tiles/dydirect1",
    "partner_tiles/reg_tile0": "partner_tiles/reg_tile1",
    "rowpanel0": "rowpanel1",
    "densewide": "densewide_confirm",
    "expertorder": "expertorder_confirm",
    "projcompact": "projcompact_confirm",
    "projwidebase0": "projwidebase1",
    "projection_stores/regstore0": "projection_stores/regstore1",
}


def coverage(rows):
    """Summarize one full comparison per shape without mixing phase winners."""
    index = {}
    for row in rows:
        # Keep short-capacity panels as diagnostics. Their two-card
        # comparison disagreed, so the tuner retains its streaming seed.
        if (
            row["study"].startswith("fma_panels/")
            and int(row["shape"].split("x")[1]) < 512
        ):
            continue
        key = row["study"], row["shape"]
        index.setdefault(key, {})[row["phase"]] = row
    for family, studies in STUDIES.items():
        shapes = sorted(
            {shape for study, shape in index if study in studies},
            key=lambda s: tuple(map(int, s.split("x"))),
        )
        for shape in shapes:
            study = next(k for k in studies if (k, shape) in index)
            pair = index[study, shape]
            item = {
                "workload": family,
                "shape": shape,
                "tokens": pair["forward"]["tokens"],
                "study": study,
            }
            if family == "projection":
                _, d, n = map(int, shape.split("x"))
                item["workload"] = "O" if d == n else "QKV" if n == 3 * d else "GQA"
            for phase in ("forward", "backward"):
                r = pair[phase]
                item[phase] = r["speedup"]
                item[phase + "_groups"] = r["groups_at_target"]
                item[phase + "_median_gap_us"] = round(
                    max(0, r["nv_p50_us"] - r["mx_p50_us"] / r["target"]), 3
                )
            repeat = index.get((REPEATS.get(study), shape))
            if study.startswith("projection_direct/") and repeat is None:
                raise ValueError("Missing second GPU direct projection comparison")
            if study == "last_use/streamreg0" and repeat is None:
                raise ValueError("Missing second GPU last-use comparison")
            if study == "paired_fma/adj0" and repeat is None:
                raise ValueError("Missing second GPU paired derivative comparison")
            if study == "joint_scatter/jreg0" and repeat is None:
                raise ValueError("Missing second GPU joint scatter comparison")
            item["repeat"] = REPEATS[study] if repeat else None
            for phase in ("forward", "backward"):
                item["repeat_" + phase] = repeat[phase]["speedup"] if repeat else None
                item["repeat_" + phase + "_groups"] = (
                    repeat[phase]["groups_at_target"] if repeat else None
                )
            item["pass_both"] = all(
                p[phase]["groups_at_target"] == 4
                for p in (pair, repeat)
                if p is not None
                for phase in ("forward", "backward")
            )
            yield item


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=Path("docs/nvfp4_goal"))
    root = p.parse_args().folder
    rows = []
    for name in (
        "dense",
        "moe",
        "h256",
        "last_use/streamreg0",
        "last_use/streamreg1",
        "paired_fma/adj0",
        "paired_fma/adj1",
        "joint_scatter/jreg0",
        "joint_scatter/jreg1",
        "fma_panels/freg0",
        "fma_panels/freg1",
        "retention/evreg0",
        "retention/evreg1",
        "bank_scales/blockreg0",
        "bank_scales/blockreg1",
        "overlap/or0",
        "overlap/or1",
        "gate_exchange/prod0b",
        "gate_exchange/layerlog1",
        "gradient_tiles/dydirect0",
        "gradient_tiles/dydirect1",
        "partner_tiles/reg_tile0",
        "partner_tiles/reg_tile1",
        "rowpanel_first",
        "rowpanel0",
        "rowpanel1",
        "infer",
        "frozen",
        "frozen_row",
        "fixed",
        "rht16",
        "combined",
        "densepair",
        "densedual",
        "densedual_confirm",
        "densejoin",
        "densejoin_confirm",
        "dense_tiles/registered0",
        "dense_tiles/registered1",
        "densewide",
        "densewide_confirm",
        "expertwide",
        "expertorder",
        "expertorder_confirm",
        "scatter_5090_mx",
        "step2",
        "step4",
        "stepwide",
        "castphase",
        "projdual",
        "projdual_confirm",
        "projtuned",
        "projcompact",
        "projcompact_confirm",
        "projexpanded",
        "projwide",
        "pairedpack5090",
        "projrng",
        "projdraw",
        "projwidepack",
        "projwidepack_repeat",
        "projwidebase0",
        "projwidebase1",
        "projection_stores/regstore0",
        "projection_direct/dir0",
        "projection_direct/dir1",
        "projection_direct/handoff/confirm0",
        "projection_direct/handoff/confirm1",
        "projection_direct/fork0",
        "projection_direct/fork1",
        "projection_stores/regstore1",
        "projection_stores/revstore0",
        "projection_stores/revstore1",
        "projwidepack1",
        "denserng",
        "projlong",
        "panels",
        "panels_dynamic",
        "proj",
        "projfixed",
        "projconfirm",
        "projjoint",
    ):
        src = root / (name + ".json")
        if not src.exists():
            continue
        data = json.loads(src.read_text())
        if name.startswith("projection_direct/handoff/"):
            data = [handoff_record(data)]
        if name == "scatter_5090_mx" and (data["mode"], data["A"], data["B"]) != (
            "mx",
            "mx",
            "grouped4",
        ):
            raise ValueError("Expected grouped NVFP4 training against MXFP8")
        for row in data if isinstance(data, list) else data["rows"]:
            if name.startswith("dense_tiles/") and (
                not row.get("registered")
                or row["choice"] not in ("64x32x128", "64x64x256")
            ):
                raise ValueError("Expected a registered dense transpose confirmation")
            if name.startswith("gradient_tiles/") and (
                not row.get("direct") or row["chosen"] != "direct"
            ):
                raise ValueError(
                    "Expected confirmed token transpose with gradient scatter"
                )
            if name.startswith("partner_tiles/") and (
                not row.get("registered") or row["chosen"] != "registered"
            ):
                raise ValueError("Expected a fixed SiTU schedule confirmation")
            rows.extend(score(name, row))
    for filename, items in (("scorecard", rows), ("coverage", list(coverage(rows)))):
        if items:
            with (root / (filename + ".csv")).open("w", newline="") as f:
                writer = csv.DictWriter(
                    f, fieldnames=list(items[0]), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(items)
    for row in rows:
        if row["target"] and row["groups_at_target"] < 4:
            print(row["study"], row["shape"], row["phase"], row["speedup"])


if __name__ == "__main__":
    main()
