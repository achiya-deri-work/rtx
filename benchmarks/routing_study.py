"""Audit active flat routing proposals and paired FFN evaluations."""

import argparse
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from rtx.autotune import _opening
from rtx.autotune.effort import AutotunePolicy
from rtx.autotune.outcomes import TrialOutcome
from rtx.autotune.routing import make_flat_effort_autotuner, make_routing_adapter
from rtx.autotune.store import InMemoryTuningStore
from rtx.routing import RoutingKernelConfig

from .search_learning import ROUTE
from .search_stability import ARMS, deployment, read


def catalog(db):
    """Exercise planning only. No synthetic or historical score participates."""
    totals = Counter()
    seen = set()
    policy = AutotunePolicy.preset(
        "balanced",
        hierarchical_search=True,
        allow_bf16_dw=False,
        finalist_rounds=2,
        seed=83471,
    )
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        for (raw,) in con.execute(
            "SELECT context FROM searches WHERE family=?", (ROUTE,)
        ):
            ctx = json.loads(raw)
            w, device, tags = ctx["workload"], ctx["device"], ctx["tags"]
            key = json.dumps(
                [
                    device["name"],
                    device["multiprocessor_count"],
                    w,
                    tags["workload"],
                    tags["initial"],
                ],
                sort_keys=True,
            )
            totals["sessions"] += 1
            if key in seen:
                continue
            seen.add(key)
            a = make_routing_adapter(
                w["m"],
                w["n"],
                w["k"],
                None,
                phase=w["phase"],
                device=device,
                tags=tags,
                initial=RoutingKernelConfig.from_dict(tags["initial"]),
                sinkhorn_iterations=w["sinkhorn_iterations"],
                dual_iterations=w["dual_iterations"],
                repair_rounds=w["repair_rounds"],
            )
            tuner = make_flat_effort_autotuner(a, InMemoryTuningStore(), policy)
            _opening.apply(tuner, policy)
            totals["contexts"] += 1
            ids = {a.config_id(a.initial_config)}
            probes = set()
            for p in tuner.coverage_proposals:
                cid = a.config_id(p.config)
                if (
                    cid in ids
                    or a.rejection(p.config)
                    or a.config_id(a.deserialize(a.serialize(p.config))) != cid
                ):
                    raise ValueError("duplicate, illegal or non-reloadable candidate")
                ids.add(cid)
                totals["proposals"] += 1
                if p.metadata.get("probe") in (
                    "cached_forward",
                    "cached_backward",
                    "cached_joint",
                ):
                    if p.parent_config_id not in ids or not _opening.device_supported(
                        device
                    ):
                        raise ValueError("unanchored or out-of-scope routing control")
                    probes.add(p.metadata["probe"])
            if _opening.device_supported(device):
                totals["5090_contexts"] += 1
            if probes:
                totals["with_contrasts"] += 1
                totals.update(probes)
    return dict(totals)


def audit(root, index):
    row = deployment(read(root, index))
    result = {}
    for arm in ARMS:
        (journal,) = (root / f"{index}-{arm}/cache/routing_effort").rglob(
            "observations.jsonl"
        )
        trials = list(map(json.loads, journal.read_text().splitlines()))
        trace = []
        for x in trials:
            o = TrialOutcome.from_dict(x["outcome"])
            trace.append(
                {
                    "id": x["config_id"],
                    "probe": x["metadata"].get("probe") or x["strategy"],
                    "status": o.status,
                    "eligible": o.timing_eligible,
                    "ms": o.median_ms,
                    "s": x["elapsed_s"],
                }
            )
        result[arm] = trace
    row["routing_trials"] = result
    row["other_winners_identical"] = all(
        d["id"] == row["cold"]["quality"]["winners"][k]["id"]
        for k, d in row["cold"]["current"]["winners"].items()
        if k != ROUTE
    )
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("db", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.root
    final = root / "paired"

    def fixed(path):
        data = json.loads(path.read_text())
        if not all(d["valid"] for d in data["checks"].values()):
            raise ValueError("failed assignment or gradient check")
        return data

    report = {
        "catalog": catalog(args.db),
        "first": [audit(root / "retry" if i == 5 else root, i) for i in (1, 2, 5, 9)],
        "combined": [audit(final / board, 1) for board in ("gpu0", "gpu1")],
        "previous": fixed(final / "gpu0/previous.json"),
        "fixed_gpu1": fixed(final / "gpu1/fixed.json"),
        "fixed_96": fixed(root / "fixed-2.json"),
        "router": {
            name: fixed(root / f"router-{name}.json")
            for name in ("previous", "current")
        },
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
