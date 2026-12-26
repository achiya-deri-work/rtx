"""Render paired conditional effects for each E36 optimizer and bank policy."""

import argparse
from pathlib import Path

from .eden_matrix import OPTIMIZERS, SEEDS
from .plot_eden_factorial import render, series
from .report_eden_banks_cross import SCALES, load


def snapshot(base, root):
    rows = load(base, root)
    data = []
    for scale in SCALES:
        for opt in OPTIMIZERS:
            keys = {
                "mx": "mx",
                "projection": "projection",
                "situ": "situ_" + scale,
                "fixed": scale,
            }
            runs = {
                seed: {
                    key: series(rows[opt, arm, seed]["records"])
                    for key, arm in keys.items()
                }
                for seed in SEEDS
            }
            data.append(
                {
                    "label": "E36 · "
                    + ("fixed" if scale == "constant" else scale)
                    + " weights",
                    "optimizer": opt,
                    "runs": runs,
                }
            )
    render(
        root,
        data,
        title="E36 precision effects",
        heading="Which layers drive the E36 loss gap?",
        note="The top pair uses dynamic NVFP4 expert scales. The bottom pair fixes their outer multiplier at 2⁻¹⁰. Both pairs share the MXFP8 SiTU controls.",
        targets=122880,
        starts=(200, 300, 400),
        initial=200,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    snapshot(args.base, args.root)
