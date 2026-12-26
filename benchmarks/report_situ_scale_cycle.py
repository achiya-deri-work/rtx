"""Matched late-window effects of cycling only the routed NVFP4 weight scales."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from . import report_situ_neighbors as earlier
from . import train_situ_scale_cycle as run
from .report_nvfp4_tail import write
from .report_situ_h128_learning import SEEDS, audit, comparisons, load, match, points
from .report_situ_h128_pool import CORPUS, crossing, stream_hash, sustained
from .report_situ_panels import late_pairs

control = run.control


def verify_cycle(d, mx, nv):
    match(mx, nv)
    match(mx, d)
    assert d["offsets"] == list(run.OFFSETS)
    assert d["recipe"] == "cycle"
    assert d["study"] == control.signature(run.ROOT / "protocol.md")
    assert d["source"] == control.signature(Path(run.__file__))
    mp, np = run.paths(d["opt"], d["seed"])
    assert d["mx"] == control.signature(mp) and d["nv"] == control.signature(np)
    assert all(d["counts"][role] == 4 for role in run.inline.ROLES)
    assert d["counts"]["bytes"] == run.inline.REMOVED
    assert d["history"][:100] == nv["history"][:100]
    assert d["history"][100] != nv["history"][100]
    assert d["fixed"][0] == nv["fixed"][0]
    idx = sorted(row["step"] for row in d["fixed"] + d["budget"])
    assert d["checks"] == [[n, (n - 101) % 8 if n > 100 else 8] for n in idx]
    assert d["consumed"] == stream_hash(CORPUS, d["seed"], d["step"])
    audit(
        d,
        128,
        d["opt"],
        d["seed"],
        "publish",
        study=control.ROOT,
        pool=load(control.REFERENCE) if d["opt"] == "muon" else nv,
        changed_forward=True,
    )


CYCLE_LABELS = {
    "title": "Routed weight scale cycling",
    "question": "Does cycling the weight scales help?",
    "description": "Only routed gate/up and down weights change during training. Every validation uses ordinary scales.",
    "treatment": "Scale cycling",
    "short": "Cycle",
}


def report(
    folder, partial=False, *, recipe="cycle", verify=verify_cycle, labels=CYCLE_LABELS
):
    tables = defaultdict(list)
    for opt in ("muon", "adamw"):
        controls = []
        effects = []
        groups = defaultdict(list)
        for seed in SEEDS:
            path = folder / f"{opt}{seed}.json"
            if partial and not path.exists():
                continue
            mp, np = run.paths(opt, seed)
            mx = earlier.checked(mp, opt, seed, "mx")
            nv = earlier.checked(np, opt, seed, "nv")
            d = load(path)
            verify(d, mx, nv)
            controls.append(mx)
            late = {}
            for key, doc in (("ordinary", nv), (recipe, d)):
                timings = sustained(mx, doc)
                timings.update(
                    recipe=key,
                    setup_s=doc["setup_s"],
                    resident_bytes=doc["resident_bytes"],
                    peak_bytes=doc["peak_bytes"],
                )
                tables["speed"].append(timings)
                scores = list(points(mx, doc))
                groups[key].extend(scores)
                late[key] = list(late_pairs(scores))
                for name, rows in (
                    ("curves", scores),
                    ("seeds", late[key]),
                    ("crossings", [crossing(scores, m) for m in ("native", "bf16")]),
                ):
                    tables[name].extend({**row, "recipe": key} for row in rows)
            paired = list(earlier.effects(late["ordinary"], late[recipe]))
            print(
                opt,
                seed,
                "fixed/time Δloss",
                *[round(p["native_loss"], 6) for p in paired],
            )
            tables["effects"].extend(paired)
            effects.extend(paired)
        if len(controls) == 3:
            margins = control.frozen(controls)
            assert load(control.ROOT / opt / "margins.json") == margins
            for key, records in groups.items():
                tables["summary"].extend(
                    {**row, "recipe": key} for row in comparisons(records, margins)
                )
            changes = list(earlier.combine(effects))
            passes = (
                changes[0]["native_loss"] < 0
                and changes[0]["bf16_loss"] < 0
                and changes[1]["native_loss"] <= 0
            )
            tables["change"].extend(
                {**row, "passes_direction_check": passes} for row in changes
            )
    if not partial:
        assert len(tables["effects"]) == 12 and len(tables["summary"]) == 40
    if not partial:
        template = Path(__file__).with_suffix(".html").read_text()
        for name, value in dict(labels, recipe=recipe).items():
            template = template.replace(f"__{name.upper()}__", value)
        data = json.dumps(tables["curves"], allow_nan=False, separators=(",", ":"))
        (folder / "index.html").write_text(template.replace("__POINTS__", data))
    for name, rows in tables.items():
        write(folder / f"{name}.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=run.ROOT)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    report(a.folder, a.partial)
