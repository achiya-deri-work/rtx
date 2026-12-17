"""Regenerate the forward comparison from the raw per-block evidence."""
import json
from pathlib import Path
from statistics import geometric_mean

import matplotlib.pyplot as plt

folder = Path(__file__).resolve().parent
rows = json.loads((folder / "forward.json").read_text())["rows"]
fig, axes = plt.subplots(1, 2, figsize=(13, 6.6), dpi=150)
fig.subplots_adjust(top=.78, bottom=.12, left=.16, right=.96, wspace=.65)
fig.text(.015, .93, "RTX 5090   /   MXFP8 attention forward", fontsize=20, weight="bold", color="#11283b")
fig.text(.015, .875, "Speed relative to the faster of BF16 FA2 and FA4 per workload  •  Includes BF16 input packing",
         fontsize=12, color="#42576a")
for axis, causal in zip(axes, (False, True)):
    group = [r for r in rows if r["case"]["causal"] == causal]
    ratios = [min(r["pairs"][b]["speedup"] for b in ("fa2", "fa4")) for r in group]
    axis.set_title(("Causal" if causal else "Bidirectional") + f"    {geometric_mean(ratios):.2f}× geometric mean",
                   loc="left", color="#11283b", weight="bold", fontsize=12, pad=10)
    axis.barh(range(len(group)), ratios, height=.64, color=["#137b72" if r >= 1 else "#b55019" for r in ratios])
    axis.set_yticks(range(len(group)), [r["name"] for r in group], fontsize=9)
    axis.invert_yaxis()
    axis.set_xlim(0, 2.4)
    axis.set_xticks([0, .5, 1, 1.5, 2], ["0", "0.5", "1×", "1.5", "2×"])
    axis.tick_params(length=0, pad=5, colors="#324a5d")
    axis.spines[:].set_visible(False)
    axis.axvline(1, color="#11283b", linestyle="--", linewidth=1.2)
    for y, ratio in enumerate(ratios):
        axis.text(max(1., ratio) + .04, y, f"{ratio:.2f}×", va="center", fontsize=9, color="#11283b")
fig.text(.015, .025, "24 synthetic inputs   /   Four paired timing blocks   /   Dashed line = parity   /   Model timings reported separately",
         color="#42576a", fontsize=10)
fig.savefig(folder / "forward.png", facecolor="white")
