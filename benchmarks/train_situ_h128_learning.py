"""Matched token and measured GPU-time H128 learning study on HOME."""

import argparse
import copy
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import stdev

import torch

from .compare_situ_published_model import (
    ROOT,
    Arm,
    build,
    digest,
    make_ids,
    objective,
    settings,
)
from .situ_h128_muon import Schedule

STEPS = 3000
LIMIT = 4500
SEEDS = (711, 712, 713)
LATE = tuple(range(2600, 3100, 100))
TOKENS = Path("training_data/tinystories-train-00000.byte_tokens.npy")
STUDY = ROOT / "model" / "learning"


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, allow_nan=False)
        f.write("\n")


def frozen(controls):
    assert [c["seed"] for c in controls] == list(SEEDS)
    assert all(c["arm"] == "mx" and c["step"] == STEPS for c in controls)
    return [stdev(c["fixed"][-1]["native"][i] for c in controls) for i in range(2)]


def common_model(a):
    # Keep the independent BF16 readout unchanged across front-end experiments.
    a = copy.copy(a)
    a.front = a.tuning = None
    a.rotary_panels = None
    a.bf16_router = False
    model = build(a, "mx").eval()
    for layer in model.layers:
        layer.self_attn.qkv_proj.mode = "bf16"
        layer.self_attn.out_proj.mode = "bf16"
        layer.mlp.mode = "bf16"
    return model


@torch.no_grad()
def common_eval(fn, held):
    before = torch.cuda.get_rng_state()
    value = torch.stack([torch.stack(fn(t)) for t in held]).mean(0)
    assert torch.equal(before, torch.cuda.get_rng_state())
    return value.tolist()


def ensure_prefix(a, arm, model):
    if hasattr(a, "panel_reference"):
        baseline = a.panel_reference
        assert baseline["init"] == model.init
        assert baseline["validation"] == digest([model.ids[LIMIT:]])
        assert baseline["data"] == digest([model.ids[:524]])
        if getattr(a, "neighbor_scales", False) or getattr(a, "last_mx_forward", False):
            # The intervention must change the forward trajectory on seed 711.
            assert arm == "publish" and baseline["history"][arm] != model.history[:524]
            return
        if a.opt == "muon":
            assert baseline["device"] == str(torch.cuda.get_device_properties(0).uuid)
            assert baseline["history"][arm] == model.history[:524]
        return
    if hasattr(a, "router_reference"):
        baseline = a.router_reference
        assert arm == "publish" and baseline["init"] == model.init
        assert baseline["validation"] == digest([model.ids[LIMIT:]])
        assert baseline["data"] == digest([model.ids[:524]])
        if a.opt == "muon":
            assert baseline["device"] == str(torch.cuda.get_device_properties(0).uuid)
            assert baseline["history"][arm] == model.history[:524]
        return
    if hasattr(a, "large_reference"):
        baseline = a.large_reference
        assert baseline["device"] == str(torch.cuda.get_device_properties(0).uuid)
        assert baseline["init"] == model.init
        assert baseline["validation"] == digest([model.ids[LIMIT:]])
        assert baseline["data"] == digest([model.ids[:524]])
        if a.opt == "muon":
            assert baseline["history"][arm] == model.history[:524]
        return
    gpu = int(a.experts == 64)
    path = ROOT / "model" / f"pum{a.experts}{a.opt}mx{gpu}.json"
    if getattr(a, "front", None):
        path = ROOT / "model" / "front" / f"hfront{a.experts}tuned.json"
    baseline = json.loads(path.read_text())
    assert baseline["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert baseline["init"] == model.init and baseline["validation"] == digest(
        [model.ids[LIMIT:]]
    )
    assert baseline["data"] == digest([model.ids[:524]])
    if getattr(a, "front", None):
        assert baseline["front"] == a.front and baseline["selected"] == a.tuning
        assert baseline["arms"][arm + "_new"]["history"] == model.history[:524]
    else:
        assert baseline["history"][arm] == model.history[:524]


class Training:
    def __init__(self, a, arm, ids, reference):
        self.a = a
        self.held = ids[LIMIT:]
        self.key = arm
        self.ms = 0.0
        self.intervals = []
        self.reference = reference
        self.fixed = []
        self.budget = []
        self.peak = 0
        self.resident = 0
        self.common = common_model(a)
        self.readout = objective(self.common)
        init = digest(self.common.parameters())
        self.zero = common_eval(self.readout, self.held)
        torch.cuda.synchronize()
        before = torch.cuda.memory_allocated()
        start = time.monotonic()
        self.live = Arm(a, arm, ids)
        self.setup_s = time.monotonic() - start
        assert init == self.live.init
        self.resident = torch.cuda.memory_allocated() - before
        self.readout_bytes = sum(
            t.numel() * t.element_size() for t in self.common.parameters()
        )
        if reference:
            assert reference["init"] == init and reference["zero"] == self.zero
        self.advance(100)
        self.read("fixed", 100)

    def advance(self, n):
        left = self.live.cursor
        assert left < n <= LIMIT
        torch.cuda.reset_peak_memory_stats()
        mean = self.live.advance(n - left)
        elapsed = mean * (n - left)
        assert elapsed > 0
        if left >= 100:
            self.peak = max(self.peak, torch.cuda.max_memory_allocated())
            self.ms += elapsed
            self.intervals.append([n, elapsed])

    def read(self, kind, refstep):
        n = self.live.cursor
        native = self.live.check(self.held)
        self.common.load_state_dict(self.live.model.state_dict(), strict=True)
        bf16 = common_eval(self.readout, self.held)
        if not all(math.isfinite(x) for x in [*native, *bf16]):
            raise ValueError("Invalid readout")
        point = {
            "step": n,
            "refstep": refstep,
            "ms": self.ms,
            "native": native,
            "bf16": bf16,
        }
        getattr(self, kind).append(point)
        print(
            "eval",
            self.a.experts,
            self.a.opt,
            self.a.seed,
            self.key,
            kind,
            refstep,
            n,
            round(self.ms / 1000, 3),
            round(native[0], 6),
            round(native[1], 6),
            round(bf16[0], 6),
            flush=True,
        )

    def run(self):
        targets = (
            [
                (p["refstep"], p["ms"])
                for p in self.reference["fixed"]
                if p["step"] in LATE
            ]
            if self.reference
            else []
        )
        next_fixed = 200
        while next_fixed <= STEPS or targets:
            goal = next_fixed if next_fixed <= STEPS else LIMIT
            if targets and self.ms:
                ref, target = targets[0]
                remaining = (target - self.ms) * (self.live.cursor - 100) / self.ms
                if remaining <= 0.8:
                    if abs(self.ms - target) > 0.002 * target:
                        raise ValueError(("Missed budget", ref, self.ms, target))
                    self.read("budget", ref)
                    targets.pop(0)
                    continue
                goal = min(goal, self.live.cursor + max(1, int(0.92 * remaining)))
            self.advance(goal)
            if goal == next_fixed and goal <= STEPS:
                if goal == 600 and self.a.seed == 711:
                    ensure_prefix(self.a, self.key, self.live)
                self.read("fixed", goal)
                next_fixed += 100
        assert torch.isfinite(torch.tensor(self.live.history)).all()
        assert all(torch.isfinite(t).all() for t in self.live.opt.state())
        assert all(
            s["step"].item() == self.live.cursor
            for s in self.live.opt.adam.state.values()
        )
        return {
            "seed": self.a.seed,
            "opt": self.a.opt,
            "experts": self.a.experts,
            "arm": self.key,
            "init": self.live.init,
            "zero": self.zero,
            "step": self.live.cursor,
            "params": sum(p.numel() for p in self.live.model.parameters()),
            "data": digest([self.live.ids[:STEPS]]),
            "consumed": digest([self.live.ids[: self.live.cursor]]),
            "validation": digest([self.held]),
            "tokens": self.a.seq * self.a.batch,
            "peak_bytes": self.peak,
            "eval_model_bytes": self.readout_bytes,
            "ids_bytes": self.live.ids.nbytes,
            "resident_bytes": self.resident,
            "setup_s": self.setup_s,
            "history": self.live.history,
            "fixed": self.fixed,
            "budget": self.budget,
            "intervals": self.intervals,
            "device": str(torch.cuda.get_device_properties(0).uuid),
            "torch": str(torch.__version__),
            "protocol": hashlib.sha256(
                (getattr(self.a, "study", STUDY) / "protocol.md").read_bytes()
            ).hexdigest(),
        }


def cohort(a, ids):
    controls = []
    path = a.out / f"e{a.experts}_{a.opt}"
    path.mkdir(exist_ok=True)
    for arm in ("mx", "publish"):
        for i, seed in enumerate(SEEDS):
            a.seed = seed
            dest = path / f"{arm}{seed}.json"
            control = controls[i] if arm == "publish" else None
            if dest.exists():
                result = json.loads(dest.read_text())
                assert (
                    result["arm"],
                    result["seed"],
                    result["experts"],
                    result["opt"],
                ) == (arm, seed, a.experts, a.opt)
                assert result["device"] == str(torch.cuda.get_device_properties(0).uuid)
                assert (
                    result["protocol"]
                    == hashlib.sha256((STUDY / "protocol.md").read_bytes()).hexdigest()
                )
                assert result["data"] == digest([ids[:STEPS]]) and result[
                    "validation"
                ] == digest([ids[LIMIT:]])
            else:
                gc.collect()
                torch.cuda.empty_cache()
                print("start", a.experts, a.opt, arm, seed, flush=True)
                result = Training(a, arm, ids, control).run()
                write(dest, result)
            if arm == "mx":
                controls.append(result)
        if arm == "mx":
            margins = frozen(controls)
            dest = path / "margins.json"
            if dest.exists():
                assert json.loads(dest.read_text()) == margins
            else:
                write(dest, margins)
            print("frozen", a.experts, a.opt, margins, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--experts", type=int, choices=(64, 128), required=True)
    parser.add_argument(
        "--optimizers", nargs="+", choices=("muon", "adamw"), default=["muon", "adamw"]
    )
    a = parser.parse_args()
    a.steps = LIMIT
    a.batch = 16 if a.experts == 128 else 8
    a.seq = 512
    a.depth = 4
    a.wide = True
    a.out.mkdir(parents=True, exist_ok=True)
    settings()
    # Each new seed owns two fresh router instances (training and BF16
    # evaluation). Dynamo guards their identity even at identical shapes.
    # Allow one specialization per model plus headroom, only in this study.
    with (
        torch._dynamo.config.patch(recompile_limit=32),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        ids = make_ids(a, TOKENS, False)
        for opt in a.optimizers:
            a.opt = opt
            a.schedules = (Schedule(gram_k=32),) * 2 if a.opt == "muon" else None
            cohort(a, ids)


if __name__ == "__main__":
    main()
