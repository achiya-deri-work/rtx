"""Separate the cost of numerical probes from the matched-RNG training control."""

import argparse
import json
from functools import partial
from pathlib import Path

import torch

from .compare_eden_pack import paired
from .compare_situ_mx import capture, screen
from .direct_scale_probe import projection


def compare(n, reverse):
    m, d = 4096, 512
    torch.manual_seed(732)
    x, w, y = [
        torch.randn(*s, device="cuda").mul_(a).bfloat16()
        for s, a in [((m, d), 1.0), ((n, d), 0.02), ((m, n), 0.01)]
    ]
    args = x.requires_grad_(), w.requires_grad_()
    modes = ["base", "fit", "near", "both", "near_reserved", "both_reserved"]
    graphs = {}
    for k in reversed(modes) if reverse else modes:
        torch.compiler.reset()
        fn = partial(projection, mode=k.split("_")[0], reserve=k.endswith("_reserved"))
        graphs[k] = capture(fn, args, y)
    results = []
    for seed in (711, 712, 713):
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            w.normal_(std=0.02)
            y.normal_(std=0.01)
        ref = x.float() @ w.float().T, y.float() @ w.float(), y.float().T @ x.float()
        state = torch.cuda.get_rng_state()
        after = {}
        for k, g in graphs.items():
            torch.cuda.set_rng_state(state)
            g[0].replay()
            g[1].replay()
            after[k] = torch.cuda.get_rng_state()
        assert not torch.equal(after["base"], state)
        for k in modes:
            same_rng = after["base"] if k not in ("near", "both") else state
            assert torch.equal(same_rng, after[k]), k
            expected_f = graphs["fit" if k.startswith(("fit", "both")) else "base"]
            expected_b = graphs["near" if k.startswith(("near", "both")) else "base"]
            assert torch.equal(expected_f[2], graphs[k][2])
            for a, b in zip(expected_b[3], graphs[k][3], strict=True):
                assert torch.equal(a, b)
        scores = {}
        for k, g in graphs.items():
            torch.cuda.set_rng_state(state)
            scores[k] = screen(g, ref)
        results.append({"seed": seed, "screen": scores})
    pairs = {}
    order = ("near", "both") if not reverse else ("both", "near")
    for mode in order:
        pairs[mode] = paired(graphs["base"], graphs[mode])
        print(n, mode, pairs[mode]["speedup"], flush=True)
    return {"shape": (m, d, n), "checks": results, "pairs": pairs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reverse", action="store_true")
    a = parser.parse_args()
    rows = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for n in (512, 1536) if a.reverse else (1536, 512):
            rows.append(compare(n, a.reverse))
            a.output.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
