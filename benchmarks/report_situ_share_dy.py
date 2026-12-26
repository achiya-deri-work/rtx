"""Check the paired E128 identity-cast experiment against its saved controls."""

import argparse
from pathlib import Path

from .report_nvfp4_tail import write
from .report_situ_h128_dx import ROOT, load
from .report_situ_h128_half import summary
from .report_situ_h128_scale import hashes
from .report_situ_published_model import audit
from .situ_share_dy import _READERS


def verify(run, control):
    audit(run)
    counts = run["share_dy"]
    if set(counts) != set(_READERS) or set(counts.values()) != {control["depth"]}:
        raise ValueError(f"Unexpected compiled SiTU readers {counts}")
    for key in control.keys() - {
        "setup",
        "groups",
        "ratios",
        "gain",
        "phase_ms",
        "resident_bytes",
        "search_s",
    }:
        if run[key] != control[key]:
            raise ValueError(f"Changed E128 control or trajectory {key}")


def report(folder):
    rows = []
    for name, path in (
        ("new32", ROOT / "banks/scale/profile/fused32.json"),
        ("new128", ROOT / "half/final128.json"),
    ):
        control = load(path)
        run = load(folder / f"{name}.json")
        verify(run, control)
        if (run["data"], run["validation"]) != hashes(run["tokens"]):
            raise ValueError("Training or validation tokens changed")
        for label, record in (("control", control), ("shared", run)):
            row = summary(record, label)
            rows.append(row)
            print(
                label,
                *(
                    round(row[k], 5)
                    for k in (
                        "tokens",
                        "mx_p50_ms",
                        "nv_p50_ms",
                        "nv_targets_s",
                        "fb",
                        "step",
                        "min_group",
                        "max_group",
                        "remaining_ms",
                    )
                ),
            )
    write(folder / "steps.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
