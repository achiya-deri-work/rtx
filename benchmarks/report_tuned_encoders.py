"""Audit and summarize full updates on three tuned bidirectional encoders."""

import argparse
import json
from hashlib import sha256
from math import isfinite
from pathlib import Path
from statistics import mean, median

from . import report_dense_eden_stack as dense
from . import report_masked_dense as task
from . import report_tuned_e128 as routed
from .plot_tuned_encoders import render
from .report_masked_e128 import OPTS, SEEDS, measure, valid, verify_data, write

ROOT = Path("docs/nvfp4_goal/tuned_encoders")
WIDTHS = {512: "active", 1024: "wide"}
END, LIMIT = 1500, 2400


def read(file):
    return json.loads(file.read_bytes())


def original(width, opt, anchors=dense.ROOT):
    return read(anchors / ("stack" if width == 512 else "stack1024") / f"{opt}.json")


def check_continuation(t, pair, corpus):
    assert t["capacity"] == LIMIT
    costs = {
        k: sum(r["wall_ms"] for r in pair["rows"] if r["arm"] == k) * 93 for k in "AB"
    }
    assert costs == t["paired_ms"]
    spent = costs["B"]
    cursor = END
    for r in t["rows"]:
        count = min(
            93,
            LIMIT - cursor,
            int((costs["A"] - spent) / (spent / (cursor - 12)) * 0.98) - 1,
        )
        assert count == r["count"] and count > 0
        cursor += count
        assert r["step"] == cursor
        assert 0 < r["wall_ms"] < float("inf") and 0 < r["gpu_ms_per_step"] < float(
            "inf"
        )
        spent += r["wall_ms"]
    assert cursor == t["step"] == END + len(t["history"]) > END
    assert (
        cursor == LIMIT
        or int((costs["A"] - spent) / (spent / (cursor - 12)) * 0.98) <= 1
    )
    assert t["elapsed_ms"] == spent and t["fraction"] == spent / costs["A"]
    assert all(
        valid((loss, acc)) and isfinite(grad) and grad > 0
        for loss, acc, grad in t["history"]
    )
    assert valid(t["end"]) and t["start"] == next(
        r["native"] for r in reversed(pair["rows"]) if r["arm"] == "B"
    )
    assert (
        len(bytes.fromhex(t["consumed"])) == len(bytes.fromhex(t["train_bytes"])) == 32
    )
    if corpus:
        import numpy as np

        from .e32_masked import corrupt

        verify_data(corpus, pair, task.TOKENS)
        raw = np.load(corpus, mmap_mode="r")
        assert len(raw) >= (LIMIT + 16) * task.TOKENS
        assert sha256(raw[: LIMIT * task.TOKENS]).hexdigest() == t["train_bytes"]
        used = corrupt(
            raw[: cursor * task.TOKENS].reshape(-1, 16, 512), 8000 + pair["seed"]
        )
        assert sha256(used).hexdigest() == t["consumed"]
        assert sha256(used[:END]).hexdigest() == pair["data"]


def verify_dense(d, width, opt, seed, anchor, corpus=None):
    assert (d["opt"], d["width"], d["seed"]) == (opt, width, seed)
    raw = (dense.reference_dir(width, opt) / f"{opt}{seed}.json").read_bytes()
    assert d["reference"] == sha256(raw).hexdigest()
    ref = json.loads(raw)
    reuse = seed == 741
    assert ("pair" in d) != reuse
    pair = anchor["train"] if reuse else d["pair"]
    task.verify(pair, opt, seed, width=width, screen=anchor["train"]["screen"])
    for k in (
        "torch",
        "device",
        "params",
        "data",
        "init",
        "task",
        "validation",
        "history",
        "screen",
        "orders",
        "start_scores",
    ):
        assert pair[k] == ref[k], k
    assert pair["device"] == anchor["train"]["device"] and pair["group_dense_muon"] == (
        opt == "muon"
    )
    assert d["counts"] == anchor["train"]["counts"]
    assert "benchmarks/compare_dense_tuned_seeds.py" in d["source"]
    assert all(len(bytes.fromhex(v)) == 32 for v in d["source"].values())
    for row, old in zip(pair["rows"], ref["rows"], strict=True):
        for key in ("step", "arm", "group", "native", "common"):
            assert row.get(key) == old.get(key), key
    for plan, prior in zip(d["tuning"], anchor["restart"]["tuning"], strict=True):
        assert plan["trials"] == 0 and plan["seconds"] >= 0
        assert {k: v for k, v in plan.items() if k != "seconds"} == {
            k: v for k, v in prior.items() if k != "seconds"
        }
        if "phases" in plan:
            dense.check_retention(plan)
    t = d["continuation"]
    check_continuation(t, pair, corpus)
    if reuse:
        assert d["start_state"] == anchor["train"]["marks"][0]
    for mark, n, history in (
        (d["start_state"], END, pair["history"]["B"]),
        (t["final_state"], t["step"], t["history"]),
    ):
        assert mark["cursor"] == n and mark["history"] == history[-8:]
        for key in ("rng", "state"):
            assert len(bytes.fromhex(mark[key]["digest"])) == 32
            for field in ("bytes", "tensors"):
                assert mark[key][field] == anchor["train"]["marks"][0][key][field]
    for key in ("rng", "state"):
        assert d["start_state"][key] != t["final_state"][key]
    phases, row, curve = measure(pair, task.TOKENS)
    end = curve[-1]
    row.update(
        groups_passed=sum(x >= 1.25 for x in pair["ratios"]["wall_ms"]),
        mx_loss=end["mx_loss"],
        mx_error_pct=100 * (1 - end["mx_acc"]),
        mx_seconds=t["paired_ms"]["A"] / 1000,
        nv_equal_data_seconds=t["paired_ms"]["B"] / 1000,
        nv_equal_clock_seconds=t["elapsed_ms"] / 1000,
        clock_fraction=t["fraction"],
        within_budget=0.995 <= t["fraction"] <= 1.0,
        nv_steps=t["step"],
    )
    for tag, (loss, acc) in (
        ("equal_data_nv", t["start"]),
        ("equal_data_nv_as_mx", (end["common_loss"], end["common_acc"])),
        ("equal_clock_nv", t["end"]),
    ):
        row[tag + "_loss"] = loss
        row[tag + "_error_pct"] = 100 * (1 - acc)
        row[tag + "_delta_loss"] = loss - end["mx_loss"]
        row[tag + "_delta_error_pp"] = 100 * (end["mx_acc"] - acc)
    return pair, phases, row


def aggregate(model, opt, records):
    assert len(records) == 3 and [r["seed"] for r in records] == list(SEEDS)
    assert all((r["model"], r["optimizer"]) == (model, opt) for r in records)
    valid_clock = [r for r in records if r["within_budget"]]
    out = {
        "model": model,
        "optimizer": opt,
        "seeds": len(records),
        "groups_passed": sum(r["groups_passed"] for r in records),
        "gpu_passed": sum(r["gpu_passed"] for r in records),
        "wall_min": min(r["wall_ms_min"] for r in records),
        "clock_matches": len(valid_clock),
        "clock_loss_wins": sum(r["equal_clock_nv_delta_loss"] < 0 for r in valid_clock),
        "clock_error_wins": sum(
            r["equal_clock_nv_delta_error_pp"] < 0 for r in valid_clock
        ),
    }
    for k in (
        "wall_ms_speed",
        "gpu_ms_speed",
        "mx_ktps",
        "nv_ktps",
        "mx_mib",
        "nv_mib",
        "f_ratio",
        "b_ratio",
        "opt_ratio",
    ):
        out[k] = median(r[k] for r in records)
    for k in (
        "mx_loss",
        "mx_error_pct",
        "equal_data_nv_loss",
        "equal_data_nv_delta_loss",
        "equal_data_nv_delta_error_pp",
        "equal_data_nv_as_mx_delta_loss",
        "equal_clock_nv_loss",
        "equal_clock_nv_delta_loss",
        "equal_clock_nv_delta_error_pp",
    ):
        out[k] = (
            mean(r[k] for r in records)
            if len(valid_clock) == 3 or not k.startswith("equal_clock")
            else None
        )
    return out


def report(
    root=ROOT,
    out=ROOT,
    inputs=None,
    corpus=None,
    *,
    anchors=dense.ROOT,
    e128=routed.FOLDER,
):
    summary, phases, rows = [], [], []
    pending = []
    identities = {}
    start_rng = {}
    devices = {}
    for width in (*WIDTHS, 768):
        model = "E128" if width == 768 else f"D{width}"
        for i, opt in enumerate(OPTS):
            if width == 768:
                search = read(e128 / f"{opt}.search.json")
                list(routed.verify_search(search, opt))
                routed.check_resume(search)
            else:
                anchor = original(width, opt, anchors)
                dense.review(
                    **anchor,
                    reference=(
                        dense.reference_dir(width, opt) / f"{opt}741.json"
                    ).read_bytes(),
                )
            records = []
            for seed in SEEDS:
                if width == 768:
                    pair = read(e128 / f"{opt}{seed}.json")
                    timings, row, _ = routed.verify_run(pair, search, opt, seed)
                    if corpus:
                        routed.verify_data(pair, corpus)
                    targets = pair["extra"]["targets"]
                else:
                    name = f"{model.lower()}/{opt}{seed}.json"
                    path = (
                        inputs / f"{WIDTHS[width]}{i}" / f"matched{seed}.json"
                        if inputs
                        else root / name
                    )
                    d = read(path)
                    pair, timings, row = verify_dense(
                        d, width, opt, seed, anchor, corpus
                    )
                    if inputs:
                        for k, v in {**pair["sources"], **d["source"]}.items():
                            assert sha256(Path(k).read_bytes()).hexdigest() == v, k
                        pending.append((out / name, path))
                    targets = pair["task"]["validation_targets"]
                    rng = d["start_state"]["rng"]
                    assert start_rng.setdefault((model, seed), rng) == rng
                identity = tuple(
                    pair[k] for k in ("init", "task", "validation", "data")
                )
                assert identities.setdefault((model, seed), identity) == identity
                assert devices.setdefault(opt, pair["device"]) == pair["device"]
                assert [r["precision"] for r in timings] == ["mx", "nv"]
                phases.extend({"model": model, **r} for r in timings)
                common = {
                    k: v
                    for k, v in row.items()
                    if not k.startswith("equal_clock_nv_as_mx")
                }
                result = {
                    "model": model,
                    **common,
                    "targets": targets,
                    "gpu_passed": sum(x >= 1.25 for x in pair["ratios"]["gpu_ms"]),
                }
                for arm in timings:
                    result[arm["precision"] + "_ktps"] = arm["wall_ktps"]
                    result[arm["precision"] + "_mib"] = arm["resident_mib"]
                for phase in ("f", "b", "opt"):
                    name = phase + "_ms_p50"
                    result[phase + "_ratio"] = timings[0][name] / timings[1][name]
                rows.append(result)
                records.append(result)
            summary.append(aggregate(model, opt, records))
    assert len(set(devices.values())) == 2
    for model in ("D512", "D1024", "E128"):
        for j in (0, 3):
            assert len({identities[model, s][j] for s in SEEDS}) == 3
    for dest, path in pending:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(path.read_bytes())
    write(out / "seeds.csv", rows)
    write(out / "updates.csv", phases)
    write(out / "summary.csv", summary)
    (out / "index.html").write_text(render(summary, rows))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=ROOT)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--anchors", type=Path, default=dense.ROOT)
    p.add_argument("--e128", type=Path, default=routed.FOLDER)
    a = p.parse_args()
    for row in report(
        a.folder, a.folder, a.inputs, a.corpus, anchors=a.anchors, e128=a.e128
    ):
        print(
            row["model"],
            row["optimizer"],
            row["groups_passed"],
            row["wall_ms_speed"],
            row["clock_matches"],
            row["equal_clock_nv_delta_loss"],
        )
