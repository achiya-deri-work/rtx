"""Rebuild split-fit, half-tile, K256 and graph submission evidence."""

import argparse
import json
from pathlib import Path
from statistics import mean, median

from rtx.configs.projection_pipeline import FRONT_PACK

from .report_e32_stack import ORDERS, distribution, ratio
from .report_projection_turns import ROOT as TURNS
from .report_projection_turns import audit, screen_rows, write

ROOT = TURNS.parent / "split_fit"


def queue(doc, gpu, single):
    rows = doc["rows"]
    assert doc["connections"] == ("1" if single else "default")
    assert doc["reverse"] == bool(gpu) and doc["growth"] == 0
    assert doc["grad"] == {
        "dx": "coop_3",
        "dw": "64x64",
        "parallel": "dw_first",
        "prepack": False,
    }
    assert doc["plan"] == FRONT_PACK.key
    assert len(rows) == 128
    for key in ("mx", "nv"):
        assert len({r["rng"] for r in rows if r["k"] == key}) == 1
    for mode in ("fresh", "reuse", "queue", "joint"):
        current = [r for r in rows if r["mode"] == mode]
        assert len(current) == 32
        result = {"gpu": gpu, "connections": doc["connections"], "mode": mode}
        for g, order in enumerate(ORDERS):
            assert [r["k"] for r in current if r["g"] == g] == [
                "nv" if (c == "B") ^ bool(gpu) else "mx" for c in order
            ]
        for key in ("mx", "nv"):
            arm = [r for r in current if r["k"] == key]
            result[key + "_pending"] = sum(r["pending"] for r in arm)
            result[key + "_submit_us"] = median(r["submit_us"] for r in arm)
            if mode == "queue":
                assert result[key + "_pending"] == 16
        phases = ("joint",) if mode == "joint" else ("fwd", "bwd", "joint")
        for r in current:
            assert len(r["us"]) == (1 if mode == "joint" else 12)
            assert all(len(t) == len(phases) and min(t) > 0 for t in r["us"])
        for j, phase in enumerate(phases):
            values = {}
            for key in ("mx", "nv"):
                arm = [r for r in current if r["k"] == key]
                samples = [mean(t[j] for t in r["us"]) for r in arm]
                result.update(distribution(samples, key + "_" + phase + "_us"))
                values[key] = [
                    median(samples[start : start + 4]) for start in range(0, 16, 4)
                ]
            groups = [x / y for x, y in zip(values["mx"], values["nv"], strict=True)]
            result[phase + "_speed"] = ratio(groups)
            result[phase + "_min"] = min(groups)
        yield result


def rebuild(root=ROOT, out=ROOT):
    pairs, screens, launches = [], [], []
    devices = set()
    for gpu in (0, 1):
        default = json.loads((root / f"queue0{gpu}.json").read_bytes())
        devices.add(default["device"])
        for single in (0, 1):
            doc = json.loads((root / f"queue{single}{gpu}.json").read_bytes())
            for k in ("device", "torch", "source"):
                assert doc[k] == default[k]
            launches.extend(queue(doc, gpu, single))
        for label in ("half", "split", "wide"):
            pair = json.loads((root / f"{label}pair{gpu}.json").read_bytes())
            assert (
                pair["uuid"] == default["device"] and pair["torch"] == default["torch"]
            )
            assert pair["reverse"] == bool(gpu)
            assert set(pair["results"]) == {"1", "8"}
            screens.extend(screen_rows(root / f"{label}{gpu}.json", pair, label, gpu))
            for n, data in pair["results"].items():
                assert set(data) == {"mx", "serial", "mx_control"}
                for k, r in data.items():
                    assert r["replays_per_sample"] == 12
                    row = {
                        "gpu": gpu,
                        "study": label,
                        "calls": int(n),
                        "base": "front" if k == "serial" else "mx",
                        "candidate": "front"
                        if k == "mx_control" or pair["choice"][n] == pair["base"]
                        else "selected",
                    }
                    pairs.append(audit(row, r, bool(gpu)))
    assert len(devices) == 2
    write(out / "screens.csv", screens)
    write(out / "paired.csv", pairs)
    write(out / "queue.csv", launches)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?", default=ROOT)
    a = p.parse_args()
    rebuild(a.root, a.root)
