"""Plot paired validation curves after the initial warmup. Requires Matplotlib."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).parent
colors = {"bf16": "#21518b", "mx": "#c44d0a"}


def plot(current, previous):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.labelcolor": "#384d63", "text.color": "#152f45",
                         "xtick.color": "#475868", "ytick.color": "#475868"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), gridspec_kw={"height_ratios": [1.9, 1]})
    fig.subplots_adjust(left=.085, right=.976, top=.79, bottom=.13, wspace=.26, hspace=.2)
    fig.text(.04, .925, "TinyStories   /   18-layer byte models", size=18, weight="bold")
    fig.text(.04, .862, "Held-out loss from step 512   ·   lower is better   ·   mean of two seeds", size=11)
    tasks = [("bidi", "Masked bytes  ·  MHA"), ("causal", "Next byte  ·  MHA"), ("causal_gqa", "Next byte  ·  GQA")]
    for col, (task, title) in enumerate(tasks):
        pairs = [r for r in current if r["config"]["task"] == task]
        base = [r for r in previous if r["config"]["task"] == task]
        a, b = axes[:, col]
        a.set_title(title, loc="left", fontsize=12, weight="bold", pad=8)
        steps = np.array(sorted(map(int, pairs[0]["bf16"]["curve"])))[1:]
        values = {}
        for key, name, style in [("bf16", "BF16", "-"), ("mx", "MXFP8", "--")]:
            values[key] = np.array([[r[key]["curve"][str(x)] for x in steps] for r in pairs])
            a.plot(steps, values[key].mean(0), style, color=colors[key], lw=2.1, label=name)
            a.scatter([2048], [np.mean([r[key]["bits"] for r in base])], s=42, marker="D",
                      color=colors[key], zorder=3)
        delta = values["mx"] - values["bf16"]
        b.axhline(0, color="#354758", lw=.85)
        b.fill_between(steps, delta.min(0), delta.max(0), color="#c9dfe4", lw=0)
        b.plot(steps, delta.mean(0), color="#126b65", marker="o", markersize=3, lw=1.6)
        lim = max(.01, np.ceil(abs(delta).max() * 100) / 100)
        b.set_ylim(-lim * 1.12, lim * 1.12)
        b.set_yticks([-lim, 0, lim], [f"−{lim:.2f}", "0", f"+{lim:.2f}"])
        for ax in (a, b):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#d8e2e7", lw=.7)
            ax.set_xlim(300, 8410)
            ax.set_xticks([512, 2048, 4096, 6144, 8192])
            ax.tick_params(length=0, pad=5)
        a.tick_params(labelbottom=False)
        if not col:
            a.set_ylabel("Bits per target")
            b.set_ylabel("MXFP8 − BF16")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right",
               bbox_to_anchor=(.982, .95), ncol=2, frameon=False)
    fig.text(.5, .026, "Optimizer step    ·    diamonds mark 6-layer endpoints    ·    shading spans both seed differences",
             ha="center", color="#475868")
    fig.savefig(ROOT / "learning.png", dpi=150)


if __name__ == "__main__":
    plot(json.loads((ROOT / "summary.json").read_text()), json.loads((ROOT.parent / "summary.json").read_text()))
