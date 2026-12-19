"""Post-hoc diagnostic. Evaluate all causal checkpoints with BF16 FA2 on two disjoint sets."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.train_cute_byte import (
    BOUND,
    SEP,
    TOKENS,
    Model,
    examples,
    split_windows,
)


def pack(data, off):
    ids, y, pos, cu = examples(data[off : off + TOKENS], BOUND, mlm=False, seed=0, evaluation=True)
    # Classify each prediction from the preceding four bytes within that same packed segment.
    # 0 = new context, 1 = most recent previous occurrence had this same continuation, 2 = different.
    group = np.zeros(TOKENS, dtype=np.int64)
    x = ids.tolist()
    for a, b in zip(cu.tolist(), cu.tolist()[1:]):
        past = {}
        for i in range(a + 3, b - 1):
            key = tuple(x[i - 3 : i + 1])
            if key in past:
                group[i] = 1 if past[key] == x[i + 1] else 2
            past[key] = x[i + 1]
    group[y.numpy() == -100] = 3
    return ids, y, pos, cu, torch.from_numpy(group)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--corpus", type=Path, default=Path("training_data/byte150/fineweb.npy"))
    args = parser.parse_args()
    root = args.root
    data = np.load(args.corpus, mmap_mode="r")
    _, offsets = split_windows(data, TOKENS, 2048, 160, 923)
    if SEP not in data[offsets[32] : offsets[96]]:
        raise ValueError("validation samples share a document")
    batches = [pack(data, off) for off in list(offsets[:32]) + list(offsets[96:128])]
    batches = [tuple(t.cuda() for t in b) for b in batches]
    group = torch.stack([b[-1] for b in batches]).reshape(2, -1).cpu().numpy()
    results = []
    for task in ["causal", "causal_gqa"]:
        model = Model(task).eval().cuda()
        for seed in [923, 927]:
            folder = root / f"{task}-{seed}"
            for r in json.loads((folder / "metrics.json").read_text()):
                arm = r["arm"]
                ck = torch.load(
                    folder / (arm + ".pt"),
                    weights_only=True,
                    map_location="cpu",
                    mmap=True,
                )
                if (
                    ck["arm"] != arm
                    or ck["step"] != 2048
                    or ck["stream"] != r["stream"]
                    or ck["meta"]["seed"] != seed
                    or ck["meta"]["task"] != task
                ):
                    raise ValueError("checkpoint mismatch")
                model.load_state_dict(ck["model"])
                bits = torch.stack(
                    [F.cross_entropy(model(x, pos, cu), y, reduction="none") for x, y, pos, cu, _ in batches]
                )
                bits = bits.reshape(2, -1).cpu().double().numpy() / math.log(2)
                for j, split in enumerate(["original", "fresh"]):
                    losses = bits[j]
                    idx = group[j]
                    mean = float(losses[idx < 3].mean())
                    if j == 0 and not abs(mean - r["common"]["bits"]) < 1.0e-5:
                        raise ValueError("original evaluation did not reproduce")
                    slices = {
                        label: {"n": int((idx == i).sum()), "bits": float(losses[idx == i].mean())}
                        for i, label in enumerate(["new", "repeat", "other"])
                    }
                    results.append(
                        dict(
                            task=task,
                            seed=seed,
                            arm=arm,
                            split=split,
                            bits=mean,
                            **slices,
                        )
                    )
                    print(
                        task,
                        seed,
                        split,
                        arm,
                        *(round(x, 5) for x in [mean] + [s["bits"] for s in slices.values()]),
                    )
    (root / "causal-slices.json").write_text(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
