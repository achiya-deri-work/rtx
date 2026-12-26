"""Check QKV panel timings and attribute the interval before attention backward."""

import argparse
import json
import math
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path
from statistics import median

from .report_nvfp4_tail import write


def intervals(path, tokens):
    """Within each step, consider all streams and attribute only the exposed time."""
    samples = defaultdict(list)
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as db:
        rows = db.execute("""
        SELECT n.text,n.start,s.value,k.start,k.end
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON s.id=k.shortName
        JOIN CUPTI_ACTIVITY_KIND_RUNTIME r ON r.correlationId=k.correlationId
        JOIN NVTX_EVENTS n ON r.start BETWEEN n.start AND n.end AND n.globalTid=r.globalTid
        WHERE n.text LIKE 'situ_E%' ORDER BY k.start
        """)
        steps = defaultdict(list)
        for label, step, name, start, end in rows:
            steps[label, step].append((name, start, end))
        assert len(steps) == 24
        for (label, _), nodes in steps.items():
            last = nodes[0][1]
            step = []
            for name, start, end in nodes:
                if name.startswith("flash_bwd_dot_do_o_kernel"):
                    clears = list(
                        db.execute(
                            """
                        SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET
                        WHERE start < ? AND end > ? AND bytes = ?
                        """,
                            (start, last, tokens * 768 * 4),
                        )
                    )
                    if len(clears) != 1 or start <= last:
                        raise ValueError((label, start, last, clears))
                    a, b = clears[0]
                    step.append((start - last, min(b, start) - max(a, last)))
                last = max(last, end)
            assert len(step) == 4
            samples[label].append([sum(col) / 1000 for col in zip(*step, strict=True)])
    for label, group in sorted(samples.items()):
        assert len(group) == 12
        yield {
            "tokens": tokens,
            "label": label,
            "replays": len(group),
            "buffers_per_step": 4,
            "buffer_mib": tokens * 768 * 4 / 2**20,
            "gaps_us": median(x for x, _ in group),
            "exposed_clear_us": median(y for _, y in group),
            "remainder_us": median(x - y for x, y in group),
        }


def screen(path, ref, mx, attention):
    record = json.loads(path.read_text())
    assert record["tokens"] == ref["tokens"] and record["gpu"] == ref["device"]
    assert record["torch"] == ref["torch"]
    assert record["mx"] == mx and record["attention"] == attention
    rows = record["samples"]
    control = rows[0]
    assert control["plan"] is None and len(rows) == 29
    assert len({str(row["plan"]) for row in rows}) == len(rows)
    for row in rows:
        times = row["us"]
        assert len(times) == 10 and all(t > 0 and math.isfinite(t) for t in times)
        plan = row["plan"] or [ref["tokens"], "default", "control"]
        yield {
            "tokens": record["tokens"],
            "format": "mx" if mx else "nv",
            "attention": attention,
            "rows": plan[0],
            "tile": plan[1],
            "order": plan[2],
            "us": median(times),
            "speed": median(control["us"]) / median(times),
            "wins": sum(a < b for a, b in zip(times, control["us"], strict=True)),
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--traces", type=Path)
    p.add_argument("--updates", action="store_true")
    p.add_argument("--guarded", action="store_true")
    args = p.parse_args()
    out = args.folder
    if args.traces:
        write(
            out / "clears.csv",
            [
                row
                for i in (1, 0)
                for row in intervals(args.traces / f"nodes{i}.sqlite", 65536 >> i)
            ],
        )
    else:
        rows = []
        updates = []
        for i in (1, 0):
            ref = json.loads((out.parent / f"update{i}registered.json").read_text())
            selected = {}
            for mode in ("nv", "mx"):
                for attention in (False, True):
                    path = out / f"{mode}{i}{'attn' if attention else ''}.json"
                    group = list(screen(path, ref, mode == "mx", attention))
                    best = min(group, key=lambda r: r["us"])
                    if attention:
                        assert (
                            best["order"] == "stream"
                            and best["wins"] >= 9
                            and best["speed"] >= 1.03
                        )
                        selected[mode] = [best["rows"], best["tile"]]
                    print(path.name, round(group[0]["us"], 1), best)
                    rows.extend(group)
            if args.updates or args.guarded:
                from .report_situ_h128_half import summary
                from .report_situ_share_dy import verify

                trained = json.loads((out / f"update{i}.json").read_text())
                verify(trained, ref)
                assert trained["rotary_panels"] == selected
                updates.extend([summary(ref, "registered"), summary(trained, "stream")])
                if args.guarded:
                    guarded = json.loads((out / f"guard{i}.json").read_text())
                    verify(guarded, trained)
                    updates.append(summary(guarded, "independent_norms"))
        write(out / "screen.csv", rows)
        if updates:
            write(out / "steps.csv", updates)
