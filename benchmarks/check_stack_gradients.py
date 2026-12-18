"""Separate same-graph variation from changing saved MLP state in packed training."""
import json

import torch

from .bench_saved_activations import prepare


def replay(graph, outputs):
    graph.replay()
    return [x.detach().float().clone() for x in outputs]


def relative(left, right):
    values = []
    for ref, other in zip(left, right, strict=True):
        values.append((ref-other).norm() / ref.norm().clamp_min(1.e-12))
    return torch.stack(values).tolist()


def compare(tokens=8192, repeats=12):
    with torch.cuda.stream(torch.cuda.Stream()):
        ga, a, inputs_a, _ = prepare("stack", "recompute", tokens, False)
        gb, b, inputs_b, _ = prepare("stack", "mxfp8", tokens, True)
        prev_a, prev_b = replay(ga, a), replay(gb, b)
        modes = {"recompute_repeat": [], "save_repeat": [], "recompute_vs_save": []}
        for _ in range(repeats):
            x, y = replay(ga, a), replay(gb, b)
            modes["recompute_repeat"].append(relative(prev_a, x))
            modes["save_repeat"].append(relative(prev_b, y))
            modes["recompute_vs_save"].append(relative(x, y))
            prev_a, prev_b = x, y
        return dict(tokens=tokens, repeats=repeats, torch=str(torch.__version__),
                    gpu=torch.cuda.get_device_name(), relative_l2=modes)


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, allow_nan=False))
