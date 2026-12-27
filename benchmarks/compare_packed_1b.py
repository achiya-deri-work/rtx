"""Export paired held-out metrics and layer diagnostics from the overnight 1B study."""

import argparse
import csv
import json
from pathlib import Path

import torch
import torch.nn.functional as F


def summarize(root):
    fused = ("nv_norm_mxattn", "mx_norm")
    arms = ("nv", "mx", "nv_norm", "nv_mxattn", *fused)
    shared = json.loads((root / "common.json").read_text())
    validation = []
    for arm in arms:
        path = root / arm
        if not (path / "metrics.jsonl").exists():
            continue
        meta = json.loads((path / "manifest.json").read_text())
        if any(meta[k] != shared[k] for k in shared):
            raise ValueError(f"{arm} is not matched")
        for line in (path / "metrics.jsonl").read_text().splitlines():
            entry = json.loads(line)
            if entry["event"] == "validation":
                validation.append((arm, entry["step"], entry["val_loss"], entry["val_accuracy"]))
    yield "validation", ["arm", "step", "loss", "accuracy"], validation
    pair = fused if all((root / name).is_dir() for name in fused) else ("nv", "mx")
    a, b = (root / name for name in pair)
    update_rows = []
    activation_rows = []
    for path in sorted(a.glob("probe-*.pt")):
        if not (b / path.name).is_file():
            continue
        step = int(path.stem.split("-")[1])

        def load(folder, key=path.name):
            return torch.load(folder / key, map_location="cpu", weights_only=True)

        r, s = load(a), load(b)
        keep = (
            (r["expert_ids"].unsqueeze(-1) == s["expert_ids"].unsqueeze(-2)).any(-1).float().mean((1, 2))
        )
        for name, x in r["activations"].items():
            y = s["activations"][name]
            layer, kind = name.split(".")
            activation_rows.append(
                (
                    step,
                    layer,
                    kind,
                    keep[int(layer)].item(),
                    *(
                        block[k][:, 1].square().mean().sqrt().item()
                        for k in ("value", "gradient")
                        for block in (x, y)
                    ),
                )
            )
        if not step:
            continue
        key = f"update-{step:05d}.pt"
        r, s = load(a, key)["matrices"], load(b, key)["matrices"]
        if r.keys() != s.keys():
            raise ValueError("Different parameter names")
        for name, x in r.items():
            y = s[name]
            if x["shape"] != y["shape"] or x["muon"] != y["muon"]:
                raise ValueError(name)
            groups = (
                (("gate", slice(0, None, 2)), ("up", slice(1, None, 2)))
                if "gate_up" in name
                else (("", slice(None)),)
            )
            for part, idx in groups:
                cosine = F.cosine_similarity(x["samples"][idx], y["samples"][idx], dim=-1, eps=1e-30)
                row = [step, name, part, x["muon"], len(cosine), *cosine.median(0).values.tolist()]
                for block in (x, y):
                    row.extend(
                        block[k][idx, 1].median().item() for k in ("weight", "grad", "moment", "update")
                    )
                    row.extend(
                        block[k][idx].median().item() for k in ("relative", "gain", "cos_update_grad")
                    )
                update_rows.append(row)
    yield (
        "activations",
        ["step", "layer", "site", "top4_overlap", "nv_rms", "mx_rms", "nv_grad_rms", "mx_grad_rms"],
        activation_rows,
    )
    yield (
        "updates",
        [
            "step",
            "name",
            "part",
            "muon",
            "matrices",
            "sample_cos_grad",
            "sample_cos_moment",
            "sample_cos_update",
            *[
                arm + "_" + metric
                for arm in ("nv", "mx")
                for metric in (
                    "weight_rms",
                    "grad_rms",
                    "moment_rms",
                    "update_rms",
                    "relative",
                    "gain",
                    "cos_update_grad",
                )
            ],
        ],
        update_rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name, fields, rows in summarize(args.root):
        with (args.output / (name + ".csv")).open("w") as f:
            csv.writer(f).writerows([fields, *rows])
        print(name, len(rows))
