"""Measure one dW intervention at a time in the bidirectional D512 Muon graph."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from . import report_masked_precision_gradients as audit

DEFAULT = audit.DEFAULT / "roles"
GROUPS = (("v", "o"), ("qk", "situ"))
ROLES = ("none", "v", "o", "qk", "situ", "all")


def read(root, seed):
    refs = audit.load_pair(audit.DEFAULT, "muon", seed)
    meta = refs["nm"]
    rows = {"none": refs["nn"], "all": meta}
    for i, roles in enumerate(GROUPS):
        device = json.loads(
            (
                audit.phase.ROOT / "d512" / f"{audit.phase.OPTS[i]}{seed}.json"
            ).read_bytes()
        )["device"]
        for arm in ("nn", *(("all",) if seed == 741 else ()), *roles):
            r = json.loads((root / f"g{i}_{seed}_{arm}.json").read_bytes())
            assert (
                r["role_source"]
                == sha256(
                    Path(__file__).with_name("masked_gradient_roles.py").read_bytes()
                ).hexdigest()
            )
            assert r["grad"] == arm and r["device"] == device
            for key in (
                "archive",
                "init",
                "data",
                "validation",
                "extra",
                "torch",
                "source",
                "seed",
                "opt",
            ):
                assert r[key] == meta[key]
            if arm == "nn":
                assert r["history"] == refs["nn"]["history"][:105]
                assert r["records"] == refs["nn"]["records"][:2]
                continue
            assert r["rng"] == meta["rng"]
            if arm == "all":
                for field in ("history", "records", "additional"):
                    assert r[field] == meta[field]
                continue
            assert r["history"][0][:2] == meta["history"][0][:2]
            h = np.array(r["history"])
            assert h.shape == (1500, 3) and np.isfinite(h).all() and (h[:, 2] > 0).all()
            assert [p["step"] for p in r["records"]] == list(audit.phase.STEPS)
            rows[arm] = r
    assert len({rows[k]["history"][0][2] for k in ROLES}) == len(ROLES)
    return rows


def score(r, window, evaluator):
    if window == "extra":
        return r["additional"][evaluator]
    if window == "late":
        return np.mean([p[evaluator] for p in r["records"][-4:]], axis=0)
    return r["records"][-1][evaluator]


def report(root):
    runs = [read(root, seed) for seed in audit.phase.SEEDS]
    outputs = []
    for readout in ("native", "common"):
        for window in ("held", "late", "extra"):
            for role in ROLES:
                scores = np.array([score(r[role], window, readout) for r in runs])
                base = np.array([score(r["none"], window, readout) for r in runs])
                assert (
                    np.isfinite(scores).all()
                    and (scores[:, 0] > 0).all()
                    and (scores[:, 1] <= 1).all()
                )
                losses, acc = (scores - base).T
                row = {
                    "readout": readout,
                    "window": window,
                    "mx_dw": role,
                    "loss": mean(scores[:, 0]),
                    "acc_pct": 100 * mean(scores[:, 1]),
                    "delta": mean(losses),
                    "sd": stdev(losses),
                    "wins": sum(losses < 0),
                    "acc_delta_pp": 100 * mean(acc),
                    **{
                        f"delta_{s}": loss
                        for s, loss in zip(audit.phase.SEEDS, losses, strict=True)
                    },
                }
                outputs.append(row)
                if readout == "native":
                    print(
                        window,
                        role,
                        *(
                            round(float(row[k]), 6)
                            for k in (
                                "loss",
                                "acc_pct",
                                "delta",
                                "sd",
                                "delta_741",
                                "delta_742",
                                "delta_743",
                            )
                        ),
                    )
    audit.phase.write(root / "summary.csv", outputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT)
    report(parser.parse_args().root)
