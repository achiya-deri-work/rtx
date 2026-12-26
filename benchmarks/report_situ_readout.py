"""Check every held-out score and summarize residual precision probes."""

import argparse
import math
from pathlib import Path
from statistics import median

import torch

from . import probe_situ_readout as outputs
from . import probe_situ_rounding as rounding
from .report_situ_live_loop import load, task, write


def audit(doc, module, opt, key):
    refpath = task.paths(opt)[key]
    archive = load(refpath)
    assert (doc["opt"], doc["key"]) == (opt, key)
    assert doc["source"] == task.signature(Path(module.__file__))
    assert doc["protocol"] == task.signature(module.ROOT / "protocol.md")
    assert doc["control"] == task.signature(refpath)
    assert doc["torch"] == archive["torch"]
    assert doc["history"] == archive["history"][:300]
    plan = [(s, k) for s in (100, 200, 300) for k in module.KEYS]
    assert module.KEYS[0] == "track"
    for row, (step, name) in zip(doc["rows"], plan, strict=True):
        assert (row["step"], row["mode"]) == (step, name)
        assert 0 < row["ms"] < math.inf and 0 < row["extra"] < math.inf
        values = torch.tensor(row["values"], dtype=torch.float32)
        assert values.shape == (16, 2)
        assert (
            (values[:, 0] >= 0).all()
            and (values[:, 1] >= 0).all()
            and (values[:, 1] <= 1).all()
        )
        # CPU and CUDA may sum the same 16 FP32 scores in different orders.
        torch.testing.assert_close(
            values.mean(0),
            torch.tensor(row["score"], dtype=torch.float32),
            atol=1e-6,
            rtol=0,
        )
        if name == "track":
            assert row["score"] == task.expected(archive, key, step)
            reference = values
            score = row["score"]
        check = task.compare_batches(reference, values)
        assert all(row[k] == v for k, v in check.items())
        if not any(check["mismatches"]):
            assert row["score"] == score


def report(folder):
    summary = []
    for module, prefix in ((outputs, ""), (rounding, "round_")):
        for opt, key in (
            ("muon", "nv"),
            ("adamw", "mx"),
            ("muon", "mx"),
            ("adamw", "nv"),
        ):
            if module is outputs and (opt == "muon") != (key == "nv"):
                continue
            doc = load(folder / f"{prefix}{opt}_{key}.json")
            audit(doc, module, opt, key)
            for name in module.KEYS:
                rows = [r for r in doc["rows"] if r["mode"] == name]
                summary.append(
                    {
                        "study": "rounding" if prefix else "outputs",
                        "opt": opt,
                        "training": key,
                        "mode": name,
                        "batches": len(rows) * 16,
                        "loss_changes": sum(r["mismatches"][0] for r in rows),
                        "accuracy_changes": sum(r["mismatches"][1] for r in rows),
                        "loss_max_delta": max(r["max_delta"][0] for r in rows),
                        "accuracy_max_delta": max(r["max_delta"][1] for r in rows),
                        "extra_mib": max(r["extra"] for r in rows) / 2**20,
                        "median_ms": median(r["ms"] for r in rows),
                        "max_ms": max(r["ms"] for r in rows),
                    }
                )
    write(folder / "results.csv", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=outputs.ROOT)
    report(p.parse_args().out)
