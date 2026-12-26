"""Check isolated dense D512 SiTU captures for the gradient direction study."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import masked_situ_angle as study
from . import verify_gate_grid as single

train, inline = study.train, study.streams.inline


class LayerRules:
    def __init__(self, nearest):
        self.nearest = nearest
        self.round = inline.DenseScaleRounding()
        self.changed = 0

    def __call__(self, graph):
        self.round(graph)
        if self.nearest:
            for node in list(graph.nodes):
                if node.target == inline._pair._opoverload:
                    inline._replace(node, study.streams.nearest, node.args)
                    self.changed += 1


def direct(opt):
    reverse = opt == "muon"
    torch.manual_seed(741)
    plan = (study.archive.ROOT / "d512/plans.json").read_bytes()
    cfg = json.loads(plan)["situ"]
    cfg["nv"]["adjoint_path"] = "paired_evict"
    schedule = train.SiTUSchedule(**cfg["nv"])
    args, _, _, dy = single.bench.inputs((8192, 512, 1280))
    graphs = {}
    for name in study.KEYS[::-1] if reverse else study.KEYS:

        def fn(x, g, w, k=name):
            if k == "mx":
                return train.saved_situ(x, g, w, **cfg["mx"])
            return train.situ_eden(x, g, w, schedule=schedule, rotation_size=16)

        rules = LayerRules(name == "nearest" or name.endswith("_near"))
        torch.compiler.reset()
        with (
            study.angle.use(study.grid(name)),
            config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False),
        ):
            graphs[name] = single.capture(fn, args, dy)
        assert rules.round.counts["situ"] == (name != "mx")
        assert rules.changed == 2 * rules.nearest
    checks = []
    for seed in train.SEEDS:
        with torch.no_grad():
            torch.cuda.manual_seed(seed)
            args[0].normal_()
            dy.normal_(std=0.01)
        oracle = single.bench.oracle(args, None, None, dy)
        errors = {}
        for k in study.KEYS:
            f, b, y, gs = graphs[k]
            torch.cuda.manual_seed(seed + 10)
            f.replay()
            b.replay()
            assert all(t.isfinite().all() for t in (y, *gs))
            if k == "nn":
                baseline = y.detach().clone()
                after = torch.cuda.get_rng_state()
            elif k != "mx":
                assert torch.equal(baseline, y) and torch.equal(
                    after, torch.cuda.get_rng_state()
                )
            errors[k] = [
                float((t.detach().float() - ref).norm() / ref.norm())
                for t, ref in zip((y, *gs), oracle, strict=True)
            ]
            assert max(errors[k]) < 0.5
        assert len({tuple(v[1:]) for v in errors.values()}) == len(study.KEYS)
        checks.append(errors)
    rows = []
    for g in graphs.values():
        single.measure(g)
    for i in range(4):
        if i:
            time.sleep(4)
        for k in study.timing.order(study.KEYS, i, reverse):
            rows.append((i, k, single.measure(graphs[k])))
    with patch.object(single, "CASES", study.KEYS):
        ratios = single.score(rows, reverse)
    return {
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "torch": str(torch.__version__),
        "opt": opt,
        "plan": sha256(plan).hexdigest(),
        "checks": checks,
        "rows": rows,
        "ratios": ratios,
        "source": {
            **study.source(),
            **{
                p.name: sha256(p.read_bytes()).hexdigest()
                for p in map(
                    Path,
                    (
                        __file__,
                        single.__file__,
                        single.bench.__file__,
                        single.capture.__code__.co_filename,
                    ),
                )
            },
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    args = p.parse_args()
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        record = direct(args.opt)
        single.write(args.root / f"layer_{args.opt}.json", record)
        print(record["ratios"])
