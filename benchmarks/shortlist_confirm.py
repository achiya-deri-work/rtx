"""Fresh paired checks of opposing decisions from a frozen shortlist study."""
import argparse
import json
import math
from pathlib import Path

import torch

from .shortlist_pool import SEED, digest, gemm_fixture, measure, panel, qk_fixture
from .shortlist_study import POLICIES, score


def confirm(folder, family, a, b, indices, budget):
    report = score(folder, family)
    env = panel.metadata()
    env.pop("uuid")
    if report["env"] != env:
        raise ValueError("incompatible execution environment")
    specs = json.loads((folder / "pools.json").read_text())["test"]
    dest = folder / f"paired-{budget}-{a}-{b}.json"
    result = dict(report=digest(report), a=a, b=b, budget=budget, cases={})
    if dest.exists():
        raise FileExistsError(dest)
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        for i in indices:
            spec = specs[i]
            ids = [report["policies"][name]["budgets"][budget]["runs"][i]["selected"]
                   for name in (a, b)]
            if None in ids or ids[0] == ids[1]:
                raise ValueError("need two distinct measured candidates")
            torch.manual_seed(SEED + i)
            prepare, targets = (qk_fixture if family == "qk" else gemm_fixture)(spec["shape"])
            arms = [measure(prepare, targets, spec["candidates"][j]["config"]) for j in ids]
            reps = max(5, math.ceil(5 / min(r["first"]["ms"] for r, _ in arms)))
            timing = panel.evaluate_timing(arms[0][1][0], arms[1][1][0], reps, 4.)
            result["cases"][i] = dict(shape=spec["shape"], ids=ids,
                                       measurements=[r for r, _ in arms], timing=timing)
            print(i, spec["shape"], ids, timing["speedup"], flush=True)
            for _, (graph, _, _) in arms:
                graph.reset()
            del arms
            panel.write(dest, result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("family", choices=("qk", "gemm"))
    parser.add_argument("a", choices=POLICIES)
    parser.add_argument("b", choices=POLICIES)
    parser.add_argument("indices", type=int, nargs="+")
    parser.add_argument("--budget", default="b4")
    args = parser.parse_args()
    confirm(args.root / args.family, args.family, args.a, args.b, args.indices, args.budget)


if __name__ == "__main__":
    main()
