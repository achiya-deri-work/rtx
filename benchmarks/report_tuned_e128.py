"""Audit the live E128 training bindings, complete updates and fresh restart."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from .report_deep_e128 import OPTS, ROOT, SEEDS, read, verify_clock, verify_data, write
from .report_dense_eden_stack import check_retention

FOLDER = ROOT / "depth8" / "tuned"
LIMITS = {
    "nv": {"out": 32, "qkv_f": 12, "qkv_b": 12, "experts": 12},
    "mx": {"qkv_f": 6, "qkv_b": 18, "out_f": 5, "out_b": 18, "experts": 9},
}


def collect_search(folder):
    pub = read(folder / "publication.json")
    trials = {}
    for precision, budget in LIMITS.items():
        for role in budget:
            name = f"{precision}_{role}"
            paths = [folder / name / "observations.jsonl"]
            if name == "nv_out":
                paths.append(folder / name / "qualification" / "observations.jsonl")
            entries = []
            for path in paths:
                for line in path.read_text().splitlines():
                    r = json.loads(line)
                    assert r["features"]["context.device.uuid=" + pub["device"]] == 1
                    out = r["outcome"]
                    phase = next(
                        (
                            k.split("=")[1]
                            for k in r["features"]
                            if k.startswith("context.workload.phase=")
                        ),
                        role,
                    )
                    entries.append(
                        {
                            "plan": r["config"],
                            "context": r["context_id"],
                            "phase": phase,
                            "ms": out["median_ms"],
                            "status": out["status"],
                            "elapsed_s": r["elapsed_s"],
                            "compile_ms": out["compile_ms"],
                            "error": out.get("error"),
                            "eligible": out["metadata"]
                            .get("sampling", {})
                            .get("collection", {})
                            .get("stationary", False)
                            and not out["metadata"].get("screen_only", False),
                        }
                    )
            trials[name] = entries
    return {
        "publication": pub,
        "trials": trials,
        **{p: read(folder / (p + ".json")) for p in ("nv", "mx")},
    }


def collect(folder):
    return {
        **collect_search(folder),
        **{p: read(folder / (p + ".json")) for p in ("save", "resume")},
    }


def check_bindings(bindings, doc, precision):
    assert bindings == [
        [i, k, doc[precision][k]["context"], 0]
        for i in range(8)
        for k in LIMITS[precision]
    ]


def check_selection(selected, cold):
    assert selected["trials"] == 0
    for k in ("plan", "ms", "context"):
        assert selected[k] == cold[k]


def verify_search(doc, opt):
    pub = doc["publication"]
    ref = read(ROOT / "depth8" / f"{opt}742.json")
    assert pub["device"] == ref["device"] and pub["seed"] == 742 and pub["opt"] == opt
    assert (
        len(pub["bytes"]) == 9 and len(set(pub["bytes"])) == 1 and pub["bytes"][0] > 3e9
    )
    cold = pub["selection"]
    assert cold["trials"] == 2
    for writer in ("grouped", "per_bank"):
        check_bindings(pub["bindings"][writer], doc, "nv")
    for stage in ("search", "holdout"):
        pair = pub[stage]
        assert all(len(g) == 4 and min(g) > 0 for k in pair for g in pair[k])
        assert all(len(pair[k]) == 4 for k in ("grouped", "per_bank"))
        if stage == "search":
            ratios = [
                median(g) / median(b)
                for g, b in zip(pair["grouped"], pair["per_bank"], strict=True)
            ]
            challenge = median(ratios) > 1.002 and sum(v > 1 for v in ratios) >= 3
            winner = "per_bank" if challenge else "grouped"
            assert cold["plan"] == {"publication": winner, "backward": "panel"}
            assert cold["ms"] == median(map(median, pair[winner]))
    for precision, roles in LIMITS.items():
        assert doc[precision].keys() == roles.keys()
        for key, limit in roles.items():
            name = f"{precision}_{key}"
            picked = doc[precision][key]
            rows = doc["trials"][name]
            ok = [r for r in rows if r["status"] == "ok" and r["eligible"]]
            assert all(0 < r["ms"] < float("inf") for r in ok)
            assert any(
                all(row[k] == picked[k] for k in ("plan", "ms", "context"))
                for row in ok
            )
            if name == "nv_out":
                assert sum(r["phase"] != "training" for r in rows) == limit
                check_retention(picked, reload=False)
                for arm in ("bf16", "columns"):
                    p = picked["phases"][arm]
                    for phase, k in (
                        ("forward", "forward"),
                        ("backward", "backward"),
                        ("training", "joint"),
                    ):
                        assert any(
                            r["phase"] == phase
                            and r["ms"] == p[k]
                            and (
                                r["plan"] == p["plan"]
                                if phase != "forward"
                                else all(
                                    r["plan"][f] == p["plan"][f]
                                    for f in ("fwd", "prepack")
                                )
                            )
                            for r in ok
                        )
            else:
                assert len(rows) == limit and min(r["ms"] for r in ok) == picked["ms"]
            yield {
                "opt": opt,
                "role": name,
                "trials": len(rows),
                "eligible": len(ok),
                "timing_s": sum(r["elapsed_s"] for r in rows),
                "us": picked["ms"] * 1e3,
                "plan": json.dumps(picked["plan"], sort_keys=True),
            }


def check_resume(doc):
    save = doc["save"]
    assert len(bytes.fromhex(save["checkpoint"])) == 32
    for stage in ("save", "resume"):
        run = doc[stage]
        assert (
            run["checkpoint"] == save["checkpoint"]
            and run["snapshots"] == save["snapshots"]
        )
        for k in ("opt", "seed", "device"):
            assert run[k] == doc["publication"][k]
        check_selection(run["selection"], doc["publication"]["selection"])
        mode = run["selection"]["plan"]["publication"]
        check_bindings(run["bindings"][mode], doc, "nv")
        assert [v["step"] for v in run["snapshots"]] == [105, 198]
        for mark in run["snapshots"]:
            assert (
                mark["layouts"]["tensors"] == 64 and mark["parameters"]["tensors"] == 98
            )
            for k in ("rng", "state", "parameters", "layouts"):
                assert len(bytes.fromhex(mark[k]["digest"])) == 32
    archived = read(ROOT / "depth8" / "restart" / (save["opt"] + "742.json"))
    assert save["snapshots"] == archived["runs"][0]["snapshots"]


def verify_run(d, doc, opt, seed):
    ref = read(ROOT / "depth8" / f"{opt}{seed}.json")
    for k in (
        "opt",
        "seed",
        "torch",
        "device",
        "data",
        "validation",
        "init",
        "params",
        "depth",
        "capacity_steps",
        "screen",
        "task",
        "mx_wide",
        "equal_data",
        "extra",
        "start_scores",
    ):
        assert d[k] == ref[k], k
    assert not d["repairs"]
    assert all(
        len(bytes.fromhex(d["sources"][f"benchmarks/{stem}.py"])) == 32
        for stem in ("compare_tuned_e128", "train_tuned_e128", "tune_e128_stack")
    )
    check_selection(d["stack"]["selection"], doc["publication"]["selection"])
    writer = d["stack"]["selection"]["plan"]["publication"]
    assert d["recipe"] == dict(ref["recipe"], B="nvfp4_" + writer)
    for key, precision in (("publish", "nv"), ("mx", "mx")):
        check_bindings(d["stack"]["bindings"][key], doc, precision)
    for role in (
        "qkv",
        "routed",
        "shared",
        "shared_dx",
        "shared_output",
        "mx_dx",
        "mx_output",
    ):
        assert d["counts"][role] == 8
    for row, old in zip(d["rows"], ref["rows"], strict=True):
        assert all(
            row.get(k) == old.get(k) for k in ("arm", "step", "native", "common")
        )
    assert d["history"]["A"] == ref["history"]["A"]
    limit = min(len(d["history"]["B"]), len(ref["history"]["B"]))
    assert d["archived_steps"] == limit >= 1500
    assert d["history"]["B"][:limit] == ref["history"]["B"][:limit]
    return verify_clock(d, opt, seed)


def report(folder, inputs=None, seeds=SEEDS, corpus=None):
    folder.mkdir(parents=True, exist_ok=True)
    trials, phases, summary = [], [], []
    for i, opt in enumerate(OPTS):
        path = folder / f"{opt}.search.json"
        doc = collect(inputs[i]) if inputs else read(path)
        trials.extend(verify_search(doc, opt))
        check_resume(doc)
        if inputs:
            path.write_text(json.dumps(doc, allow_nan=False) + "\n")
        for seed in seeds:
            name = folder / f"{opt}{seed}.json"
            raw = (inputs[i] / f"train{seed}.json" if inputs else name).read_bytes()
            d = json.loads(raw)
            if inputs:
                for filename, expected in d["sources"].items():
                    assert sha256(Path(filename).read_bytes()).hexdigest() == expected
            p, s, _ = verify_run(d, doc, opt, seed)
            if corpus:
                verify_data(d, corpus)
            phases.extend(p)
            summary.append(s)
            print(
                opt,
                seed,
                s["wall_ms_speed"],
                s["groups_passed"],
                s["equal_data_nv_delta_loss"],
                s["equal_clock_nv_delta_loss"],
            )
            if inputs:
                name.write_bytes(raw)
    write(folder / "trials.csv", trials)
    write(folder / "updates.csv", phases)
    write(folder / "seeds.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--folder", type=Path, default=FOLDER)
    p.add_argument("--corpus", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    p.add_argument("--inputs", type=Path, nargs=2)
    a = p.parse_args()
    report(a.folder, a.inputs, a.seeds, a.corpus)
