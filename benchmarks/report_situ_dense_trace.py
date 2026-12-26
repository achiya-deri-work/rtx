"""Attribute selected kernel families on every replay before taking medians."""

import argparse
from pathlib import Path

from .report_nvfp4_tail import write
from .report_situ_model_trace import summarize


def classify(name):
    if "routing_" in name:
        return "routing kernels"
    if "flash_" in name:
        return "BF16 attention"
    if "FullMomentum" in name:
        return "Muon lookahead"
    if "BF16Apply" in name or "SymGram" in name or "NormalizeBF16" in name:
        return "expert Muon solver"
    if "pingpong" in name:
        return "ping pong GEMMs"
    if "MXFP8GemmKernel" in name:
        return "MXFP8 GEMMs"
    if "Packpartials" in name:
        return "QK and V gradient packing"
    if "PublishedGrid" in name:
        return "expert weight preparation"
    if "RoundAxes" in name:
        return "round both gradient axes"
    if "PartnerTile" in name:
        return "partner tiles"
    if "rtxkernelssitu_eden_adjointHidden" in name or "Derivative" in name:
        return "SiTU hidden and derivative"
    return "other"


def report(folder):
    rows = []
    for i in (1, 0):
        for row in summarize(folder / f"nodes{i}.sqlite", classify=classify):
            rows.append({"tokens": 32768 if i else 65536, **row})
    write(folder / "families.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    report(p.parse_args().folder)
