"""Interactive four-policy precision comparisons from verified checkpoints."""

import argparse
import json
from pathlib import Path

from .report_eden_duration import quality
from .report_eden_factorial import CELLS, MODELS, OPTIMIZERS, SEEDS, audit


def series(records):
    return [
        {
            **quality(point),
            "step": point["step"],
            "rate": point.get("tokens_per_second", 0) / 1000,
            "memory": point.get("peak_allocated", 0) / 2**30,
            "grad": point.get("grad_norm_mean"),
            "clipped": point.get("clipped"),
        }
        for point in records
    ]


DEFAULT_LABELS = {
    "DESCRIPTION": "Projections cover QKV and O. SiTU covers the entire feed-forward block, including shared and routed experts.",
    "P_TITLE": "Projection effect at each SiTU precision",
    "S_TITLE": "SiTU effect at each projection precision",
    "P_LABEL": "NV projections",
    "S_LABEL": "NV SiTU",
    "P_HINT": "Switch QKV and O together. Each curve keeps SiTU fixed at the indicated precision.",
    "S_HINT": "Switch the feed-forward layers together. Each curve keeps the projections fixed at the indicated precision.",
}


def render(
    root, data, *, title, heading, note, targets, starts, initial, labels=DEFAULT_LABELS
):
    template = Path(__file__).with_suffix(".html").read_text()
    options = "".join(
        f"<option{' selected' if n == initial else ''}>{n}</option>" for n in starts
    )
    if labels.keys() != DEFAULT_LABELS.keys():
        raise ValueError("Missing comparison labels")
    values = {
        **labels,
        "TITLE": title,
        "HEADING": heading,
        "NOTE": note,
        "TARGETS": f"{targets:,}",
        "START": options,
        "STUDIES": json.dumps(data, allow_nan=False, separators=(",", ":")),
    }
    for key, value in values.items():
        template = template.replace(f"__{key}__", value)
    (root / "index.html").write_text(template)


def snapshot(base, root, models=MODELS, optimizers=OPTIMIZERS):
    data = []
    for model in models:
        for opt in optimizers:
            arms, _ = audit(base, root, model, opt)
            runs = {
                seed: {cell: series(arms[cell][i]["records"]) for cell in CELLS}
                for i, seed in enumerate(SEEDS)
            }
            label = "32M dense" if model == "dense32" else "82M MoE"
            data.append({"label": label, "optimizer": opt, "runs": runs})
    render(
        root,
        data,
        title="3,000-step layer precision effects",
        heading="Where does the NVFP4 gap come from?",
        note="",
        targets=131072,
        starts=(200, 600, 1500, 2500),
        initial=600,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    snapshot(args.base, args.root)
