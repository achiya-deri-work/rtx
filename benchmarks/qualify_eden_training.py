"""Train-path module tuning, fresh-process lookup and timed fullgraph replays."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from rtx.experimental_eden_layers import EdenProjection, EdenSiTU

from .compare_situ_mx import capture, measure, speed

CASES = {
    "qkv": ("direct", 4096, 512, 1536),
    "small": ("situ", 4096, 512, 1280),
    "out": ("rht16", 8192, 768, 768),
    "gqa": ("rht16", 8192, 1024, 1536),
    "large": ("situ", 8192, 1024, 2560),
    "compact": ("direct", 4096, 512, 512),
}


def setup(case):
    policy, m, d, n = CASES[case]
    torch.manual_seed(713)

    def draw(*shape, scale=1):
        return torch.randn(*shape, device="cuda").mul_(scale).bfloat16()

    x = draw(m // 512, 512, d).requires_grad_()
    if policy == "situ":
        g = nn.Parameter(draw(2 * n, d, scale=0.02))
        w = nn.Parameter(draw(d, n, scale=0.006))
        pair = [EdenSiTU(g, w) for _ in range(2)]
    else:
        w = nn.Parameter(draw(n, d, scale=0.02))
        pair = [EdenProjection(w, gradient_policy=policy) for _ in range(2)]
    dy = draw(*x.shape[:-1], d if policy == "situ" else n, scale=0.01)
    return x, pair, dy


@torch.no_grad()
def compare(arms, x, dy):
    errors = []
    for seed in (845, 846, 847):
        torch.manual_seed(seed)
        with torch.no_grad():
            x.normal_()
            dy.normal_(std=0.01)
            if seed == 847:
                x.flatten(0, 1)[::13] = 0
                dy.flatten(0, 1)[::9] = 0
        for name in ("mx", "nv"):
            torch.manual_seed(seed)
            f, b, y, grads = arms[name]
            f.replay()
            b.replay()
            if name == "mx":
                reference = (y, *grads)
                state = torch.cuda.get_rng_state()
            else:
                assert torch.equal(state, torch.cuda.get_rng_state())
                row = [
                    float(
                        (a.float() - r.float()).norm()
                        / r.float().norm().clamp_min(1e-20)
                    )
                    for a, r in zip((y, *grads), reference, strict=True)
                ]
                if not all(e <= 0.005 for e in row):
                    raise ValueError(row)
                errors.append(row)
    return errors


def run(case, root, history, reverse):
    x, (base, tuned), dy = setup(case)
    state = torch.cuda.get_rng_state()
    start = time.perf_counter()
    tuned.autotune_(x, effort="quick", output_dir=root / "cache")
    elapsed = time.perf_counter() - start
    assert torch.equal(state, torch.cuda.get_rng_state())
    result = tuned.tuning_result(x.flatten(0, 1))
    assert tuned.tuning_result(x[:1]) is None
    doc = {
        "case": case,
        "args": CASES[case],
        "elapsed": elapsed,
        "context": result.context_id,
        "config": asdict(result.config),
        "evaluations": result.evaluated_trials,
        "median_ms": result.median_ms,
    }
    print("tuned", case, result.evaluated_trials, elapsed, doc["config"], flush=True)
    if history is None:
        assert result.evaluated_trials > 0
        return doc
    if result.evaluated_trials or any(
        doc[k] != history[k] for k in ("context", "config", "case")
    ):
        raise ValueError("Cache mismatch")
    models = {"mx": base, "nv": tuned}
    graphs = {}
    for name in reversed(models) if reverse else models:
        torch.compiler.reset()
        mod = models[name]
        graphs[name] = capture_module(mod, x, dy)
    doc["errors"] = compare(graphs, x, dy)
    # The historical helper calls its two labels mx/nv. Both arms here
    # use the same NVFP4 recipe and share the same BF16 parameters.
    with torch.no_grad():
        torch.manual_seed(848)
        x.normal_()
        dy.normal_(std=0.01)
    result = measure(graphs, ("mx", "nv"), 12)
    ratios, gain = speed(result["groups"])
    doc.update(
        reverse=reverse,
        ratios=ratios,
        speedup=gain,
        ms={"default": result["ms"]["mx"], "tuned": result["ms"]["nv"]},
        groups=[
            [["default" if r[0] == "mx" else "tuned", *r[1:]] for r in group]
            for group in result["groups"]
        ],
        replays=result["replays_per_sample"],
    )
    print("speed", case, gain, flush=True)
    return doc


def capture_module(mod, x, dy):
    def layer(x, *weights):
        return mod(x)

    return capture(layer, (x, *mod.parameters()), dy)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--cases", nargs="+", choices=list(CASES), default=list(CASES))
    p.add_argument("--replay", action="store_true")
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    a.root.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()):
        for case in reversed(a.cases) if a.reverse else a.cases:
            cache = a.root / (case + ".json")
            out = a.root / (case + "_replay.json") if a.replay else cache
            if out.exists():
                raise FileExistsError(out)
            result = run(
                case,
                a.root,
                json.loads(cache.read_text()) if a.replay else None,
                a.reverse,
            )
            out.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
