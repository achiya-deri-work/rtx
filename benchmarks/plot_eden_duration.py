"""Turn audited long-horizon runs into one self-contained interactive report."""

import argparse
import json
from pathlib import Path

from .eden_duration import ARMS, MODELS, load
from .eden_matrix import OPTIMIZERS, SEEDS
from .report_eden_duration import group, quality


def snapshot(root, models=MODELS):
    experiments = []
    for model in models:
        for opt in OPTIMIZERS:
            summary, _, _ = group(root, model, opt)
            runs = {}
            for seed in SEEDS:
                pair = {}
                for arm in ARMS:
                    r = load(root, model, opt, arm, seed)
                    pair[arm] = [
                        {
                            **quality(p),
                            "step": p["step"],
                            "grad": p.get("grad_norm_mean"),
                            "clipped": p.get("clipped"),
                            "memory": p.get("peak_allocated", 0) / 2**30,
                            "rate": p.get("tokens_per_second", 0) / 1000,
                        }
                        for p in r["records"]
                    ]
                runs[seed] = pair
            experiments.append({"stats": summary, "runs": runs})
    template = Path(__file__).with_suffix(".html").read_text()
    data = json.dumps(experiments, allow_nan=False, separators=(",", ":"))
    (root / "index.html").write_text(template.replace("__STUDIES__", data))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    snapshot(p.parse_args().root)
