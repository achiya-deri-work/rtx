"""Verify the survey records and recompute reported paired speedups without CUDA."""
import json
import math
from pathlib import Path
from statistics import geometric_mean, median

ROOT = Path(__file__).parent
ORDERS = ["ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"]
LIMIT = {"out": .08, "dq": .12, "dk": .12, "dv": .12, "dw": .12, "affine": .20, "gain": .30}


def check(timing):
    assert timing["orders"] == ORDERS
    blocks = timing["blocks_us"]
    assert len(blocks) == 4
    ratios = []
    for block, speed in zip(blocks, timing["block_speedups"], strict=True):
        assert len(block["A"]) == len(block["B"]) == 4
        assert all(math.isfinite(t) and t > 0 for arm in block.values() for t in arm)
        row = [a/b for a, b in zip(block["A"], block["B"], strict=True)]
        assert median(row) == speed
        ratios.extend(row)
    assert median(ratios) == timing["paired_speedup"]
    return median(ratios)


def compare(record):
    assert record["sources"]["fa4"]["pin"] == "064643897f27c3d7b2058743d9e4dbdbf0d66325"
    assert record["sources"]["fa2"]["flash_impl_override"] is None
    assert record["pairs"] == sum(n*(n+1)//2 if record["causal"] else n*n for n in record["lengths"])
    prior, fa2, fa4 = (record["results"][key] for key in record["controls"])
    assert record["controls"][0].endswith("@6") and record["candidate"].endswith("@8")
    for x in (prior, fa2, fa4):
        for key, limit in LIMIT.items():
            assert math.isfinite(x["max_abs"][key])
            assert 0 <= x["relative_l2"][key] < (.001 if x is prior else limit)
    return (prior["median_us"]["B"], check(prior), check(fa2), check(fa4),
            min(fa2["block_speedups"] + fa4["block_speedups"]))


def check_rows():
    directory = ROOT / "rows"
    for name in ("b_m64_image", "c_g64_long", "b_m128_ragged2k"):
        record = json.loads((directory / f"{name}.json").read_text())
        assert record["case"] == name
        assert len(record["pauses_s"]) == 3 and min(record["pauses_s"]) >= 4
        print("head-major", name, compare(record))
    for group, count in (("pairs", 16), ("repeat", 3), ("final", 2)):
        records = [json.loads(s) for s in (directory / f"{group}.jsonl").read_text().splitlines()]
        assert len(records) == len({r["case"] for r in records}) == count
        speeds = []
        for r in records:
            assert len(r["pauses_s"]) == 3 and min(r["pauses_s"]) >= 4
            assert len(set(r["live_bytes"])) == 1 and r["arm"].endswith("@8")
            distances = r["relative_l2_vs_fa2"]
            for key, limit in LIMIT.items():
                assert 0 <= r["relative_l2"][key] <= .001
                a, b = (distances[arm][key] for arm in ("A", "B"))
                assert 0 <= a < limit and 0 <= b < limit and b <= a + .0005
            speeds.append(check(r["timing"]))
        print(group, "geomean", geometric_mean(speeds))


def main():
    data = json.loads((ROOT / "gpu.json").read_text())
    for category, rows in data.items():
        for name, record in rows.items():
            assert record["case"] == name
            assert len(record["pauses_s"]) == 3 and min(record["pauses_s"]) >= 4
            if category in ("baseline", "post"):
                check(record["timing"])
                assert max(record["relative_l2"].values()) < .001
            elif category == "public":
                assert len(set(record["live_bytes"])) == 1
                for timing in record["results"].values():
                    check(timing)
            else:
                compare(record)
    final = data["comp"] | data["refine"]
    assert len(final) == 22
    rows = []
    for name, record in sorted(final.items()):
        t, prior, a, b, low = compare(record)
        rows.append((prior, min(a, b), low))
        print(f"| {name} | {t:,.1f} | {prior:.3f} | {a:.3f} | {b:.3f} | {low:.3f} |")
    for column in zip(*rows):
        print(f"geomean {geometric_mean(column):.4f}, min {min(column):.4f}, >=1.20 {sum(x>=1.20 for x in column)}")
    for name, record in sorted(data["repeat"].items()):
        print("repeat", name, compare(record))
    followup = ROOT / "followup"
    for name in ("b_m64_padded", "c_g128_1024"):
        print("consolidated", name, compare(json.loads((followup / f"{name}.json").read_text())))
    records = [json.loads(line) for line in (followup / "pairs.jsonl").read_text().splitlines()]
    assert len(records) == len({row["case"] for row in records}) == 10
    for row in records:
        assert len(row["pauses_s"]) == 3 and min(row["pauses_s"]) >= 4
        assert len(set(row["live_bytes"])) == 1
        assert row["max_abs"]["out"] == row["max_abs"]["dw"] == 0
        assert all(0 <= row["relative_l2"][key] < .001 for key in LIMIT)
    print("D128 follow-up geomean", geometric_mean(check(row["timing"]) for row in records))
    check_rows()


if __name__ == "__main__":
    main()
