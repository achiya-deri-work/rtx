"""Validate the two E32 shape comparisons and the selection measurements."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

from .probe_situ_dx_tail import variants
from .report_situ_compact_banks import layer, write
from .score_nvfp4_goal import quantile
from .situ_dx_tail import TAILS


def report(root):
    phases, screens = [], []
    for idx in (0, 5):
        for gpu in (0, 1):
            doc = json.loads((root / f"tail{idx}-{gpu}.json").read_text())
            assert doc["tail"] == TAILS[idx]
            change = (
                {"dy_tile": "64x64x128_parallel"}
                if idx == 0
                else {"overlap_scan": "compact_cta"}
            )
            assert doc["effective_nv"] == doc["nv"] | change
            phases.extend(layer(doc, "tail", idx, gpu))
            for kind, scheme in (
                ("screen", False),
                ("warps", True),
                ("lookup", "batch"),
            ):
                path = root / f"{kind}{idx}-{gpu}.json"
                if not path.exists():
                    continue
                raw = json.loads(path.read_text())
                assert raw["board"] == doc["board"] and raw["shape"] == doc["shape"]
                assert raw["exact"] is True
                times = raw["times_us"]
                assert times.keys() == set(variants(scheme)) | {"prior"}
                for key, t in times.items():
                    assert len(t) == 14 and all(0 < v < math.inf for v in t)
                    screens.append(
                        {
                            "gpu": gpu,
                            "tokens": doc["shape"][1] * 8,
                            "screen": kind,
                            "variant": key,
                            "p50_us": median(t),
                            "p95_us": quantile(t, 0.95),
                            "p99_us": quantile(t, 0.99),
                            "speed": median(times["prior"]) / median(t),
                        }
                    )
    assert {r["variant"] for r in screens if r["tokens"] == 8192} == set(
        variants(False)
    ) | set(variants(True)) | set(variants("batch")) | {"prior"}
    for idx, choice in TAILS.items():
        assert any(
            r["variant"] == choice and r["tokens"] == (4096 if idx else 8192)
            for r in screens
        )
    write(root / "phases.csv", phases)
    write(root / "screens.csv", screens)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    report(p.parse_args().root)
