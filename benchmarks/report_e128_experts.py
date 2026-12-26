"""Audit expert placement and combine loss effects with matched projection controls."""

import argparse
from pathlib import Path

from . import prefill_e128_experts as task
from . import report_e128_projections as audit

LABELS = {
    "nv": "None (NVFP4)",
    "shared": "All shared",
    "routed": "All routed",
    "experts": "All experts",
    "first": "First experts",
    "last": "Final experts",
    "last_shared": "Final shared",
    "shared_qkv": "All shared + final QKV",
    "last_qkv": "Final experts + final QKV",
    "mx": "Full MXFP8",
}
PALETTE = [
    "#536471",
    "#008881",
    "#ad5112",
    "#6739ae",
    "#9d7333",
    "#1d62ab",
    "#b34265",
    "#075541",
    "#403e90",
    "#151f31",
]


def check_quality(doc, old, projections):
    assert doc["checked"] == [[i, n] for i in range(4) for n in audit.TOKENS]
    for name in task.CASES:
        mode = doc["modes"][name]
        assert mode["layout"] == task.LAYOUT[name]
        if name in ("nv", "mx"):
            assert mode["plans"] == old["modes"][name]["plans"]
    # Each independent change to the packed modules adds a fixed byte count.
    sizes = {k: m["bytes"] for k, m in doc["modes"].items()}
    diff = {k: v - sizes["nv"] for k, v in sizes.items()}
    qkv = projections["modes"]["qkv"]["bytes"] - sizes["nv"]
    assert diff["shared"] + diff["routed"] == diff["experts"]
    assert 4 * diff["last"] == 4 * diff["first"] == diff["experts"]
    assert 4 * diff["last_shared"] == diff["shared"]
    assert diff["shared_qkv"] - diff["shared"] == diff["last_qkv"] - diff["last"] == qkv
    assert diff["experts"] + projections["modes"]["attention"]["bytes"] == sizes["mx"]
    return audit.score_rows(doc, old, task.CASES, "warm_s")


def effects(doc, projections):
    for n in audit.TOKENS:
        g = doc["captures"][str(n)]
        p = projections["captures"][str(n)]
        gains = {k: g["nv"]["loss"] - v["loss"] for k, v in g.items()}
        gap = gains["mx"]
        qkv = g["nv"]["loss"] - p["qkv"]["loss"]
        attention = g["nv"]["loss"] - p["attention"]["loss"]
        yield {
            "optimizer": doc["meta"]["opt"],
            "tokens": n,
            "mx_gap": gap,
            **{
                f"{k}_percent": 100 * gains[k] / gap if gap > 0 else None
                for k in task.CASES[1:-1]
            },
            "shared_routed_interaction": gains["experts"]
            - gains["shared"]
            - gains["routed"],
            "attention_experts_interaction": gap - gains["experts"] - attention,
            "shared_qkv_interaction": gains["shared_qkv"] - gains["shared"] - qkv,
            "last_qkv_interaction": gains["last_qkv"] - gains["last"] - qkv,
            "last_minus_first_gain": gains["last"] - gains["first"],
        }


def report(folder):
    scores, times, attribution = [], [], []
    for i in (0, 1):
        path = folder / f"quality{i}.json"
        doc = audit.load(path)
        old = audit.check_origin(doc, i, runner=task)
        projections = audit.load(task.projections.ROOT / path.name)
        audit.check_origin(projections, i)
        audit.check_quality(projections, old)
        scores.extend(check_quality(doc, old, projections))
        attribution.extend(effects(doc, projections))
        for ref in ("nv", "mx"):
            timing = audit.load(folder / f"{ref}{i}.json")
            times.extend(audit.compare(timing, ref, audit.digest(path), i, runner=task))
    assert len(scores) == 100 and len(times) == 150 and len(attribution) == 10
    audit.publish(folder, scores, times, attribution, labels=LABELS, palette=PALETTE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=task.ROOT)
    report(parser.parse_args().out)
