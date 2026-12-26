"""Mean held-out projection loss differences. Run after both duration reports."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean


def curves(root):
    seeds = range(711, 715)
    values = {}
    for mode in ("mx", "base", "fit", "near", "both"):
        arm = "mx" if mode == "mx" else "fixed"
        runs = [
            json.loads(
                (root / mode / "dense18" / "muon" / f"{arm}-{seed}.json").read_text()
            )
            for seed in seeds
        ]
        for r in runs:
            if r["strategy"] != mode or [a["step"] for a in r["records"]] != list(
                range(0, 3001, 100)
            ):
                raise ValueError("Incomplete duration series")
        for readout in ("native", "common"):
            y = [
                mean(r["records"][j][readout]["loss"] for r in runs)
                for j in range(1, 31)
            ]
            values[mode, readout] = y
    return {
        k: [a - b for a, b in zip(v, values["mx", k[1]], strict=True)]
        for k, v in values.items()
        if k[0] != "mx"
    }


def render(root):
    data = curves(root)
    series = (
        ("base", "Stochastic", "#175eaa"),
        ("fit", "Refit", "#008260"),
        ("near", "Nearest", "#b75514"),
        ("both", "Refit + nearest", "#8034aa"),
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1040" height="650" viewBox="0 0 1040 650" role="img" aria-labelledby="title desc">',
        '<title id="title">Muon validation loss above MXFP8</title>',
        '<desc id="desc">Mean differences for four NVFP4 projection recipes across four seeds. Lower is better. Native and common BF16 readouts.</desc>',
        '<rect width="1040" height="650" fill="#fafbfd"/>',
        '<g font-family="DejaVu Sans, sans-serif" fill="#132339">',
    ]

    def label(x, y, text, size=14, attr=""):
        parts.append(f'<text x="{x}" y="{y}" font-size="{size}" {attr}>{text}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        parts.append(
            f'<line x1="{x1}" x2="{x2}" y1="{y1}" y2="{y2}" stroke="{color}" stroke-width="{width}"/>'
        )

    label(36, 38, "Muon validation loss above MXFP8", 24, 'font-weight="bold"')
    label(
        36,
        64,
        "Four-seed mean at matched steps   /   D512   /   4,096 targets per update   /   Lower is better",
    )
    for i, (_, title, color) in enumerate(series):
        x = 94 + 212 * i
        line(x, 94, x + 25, 94, color, 4)
        label(x + 35, 99, title)
    top = math.ceil(100 * max(max(v) for v in data.values()))
    low = min(0, math.floor(100 * min(min(v) for v in data.values())))

    def pos(i):
        return 94 + 29 * i

    for j, (key, title) in enumerate(
        (("native", "Native precision"), ("common", "Common BF16 readout"))
    ):
        offset = 152 + 246 * j
        label(36, offset - 19, title, 16, 'font-weight="bold"')

        def y(v, offset=offset):
            return offset + 180 * (top - v * 100) / (top - low)

        for i in range(low, top + 1):
            py = y(i / 100)
            line(
                94,
                py,
                pos(29),
                py,
                "#b6c6d5" if i == 0 else "#dbe3ea",
                2 if i == 0 else 1,
            )
            label(79, py + 4, f"{i / 100:.2f}", 12, 'text-anchor="end"')
        for i in (0, 4, 9, 14, 19, 24, 29):
            line(pos(i), offset, pos(i), offset + 180, "#e5ebf2")
            label(
                pos(i), offset + 201, f"{(i + 1) * 100:,}", 12, 'text-anchor="middle"'
            )
        for mode, _, color in series:
            points = " ".join(
                f"{pos(i)},{y(v):.2f}" for i, v in enumerate(data[mode, key])
            )
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.2" stroke-linejoin="round"/>'
            )
            parts.append(
                f'<circle cx="{pos(29)}" cy="{y(data[mode, key][-1]):.2f}" r="3" fill="{color}"/>'
            )
    label(515, 630, "Optimizer step", 14, 'text-anchor="middle"')
    parts.append("</g></svg>")
    (root / "loss.svg").write_text("\n".join(parts) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    render(p.parse_args().root)
