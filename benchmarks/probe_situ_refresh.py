"""Measure refreshing frozen MXFP8 experts once per validation pass."""

import argparse
import time
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from rtx._frozen_situ import FrozenMX

from . import eden_sparse
from . import live_situ_mx_output as live
from .frozen_mx_shared import FrozenMXShared
from .probe_situ_rounding import compiled
from .situ_muon_symmetric import install

pair = live.pair


class Packed(torch.nn.Module):
    def __init__(self, src):
        super().__init__()
        assert src.mode == "mx"
        self.router = src.router
        self.tile = src.shared_gate_tile
        self.sparse = FrozenMX(src.gate_up, src.down, src.cfg)
        self.shared = FrozenMXShared(src.shared_gate_up, src.shared_down)

    def forward(self, x):
        z = x.flatten(0, 1)
        y = self.sparse(z, *self.router(z))
        return (y + self.shared(z, self.tile).float()).bfloat16().view_as(x)

    @torch.no_grad()
    def refresh(self, src):
        fresh = Packed(src)
        for old, new in ((self.sparse, fresh.sparse), (self.shared, fresh.shared)):
            for name in ("g", "sg", "b", "sb"):
                getattr(old, name).copy_(getattr(new, name))


class Readout:
    @torch.no_grad()
    def __init__(self, model, sample):
        memo = {id(x): x for it in (model.parameters(), model.buffers()) for x in it}
        packed = deepcopy(model, memo)
        banks = []
        for b, src in zip(packed.layers, model.layers, strict=True):
            b.mlp = Packed(src.mlp)
            banks.append((b.mlp, src.mlp))

        def refresh():
            for new, src in banks:
                new.refresh(src)

        fn = compiled(packed, "round")
        self.batch = sample.clone()
        for _ in range(3):
            refresh()
            fn(self.batch)
        self.refresh = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.refresh, stream=torch.cuda.current_stream()):
            refresh()
        self.forward = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.forward, stream=torch.cuda.current_stream()):
            self.result = torch.stack(fn(self.batch))
        self.model = packed

    @torch.no_grad()
    def read(self, held):
        start = time.perf_counter()
        self.refresh.replay()
        values = []
        for x in held:
            self.batch.copy_(x)
            self.forward.replay()
            values.append(self.result.clone())
        values = torch.stack(values)
        means = values.mean(0).tolist()
        return values, {"ms": 1000 * (time.perf_counter() - start), "score": means}


def run(opt, key):
    c = pair.control
    a = c.configuration(opt, c.study.load(c.REFERENCE))
    a.seed = 711
    ids = c.stream(a, 711)
    held = ids[c.LIMIT :]
    orig = c.study.load(pair.paths(opt)[key])
    device = str(torch.cuda.get_device_properties(0).uuid)
    assert (
        orig["device"] == device
        and orig["validation"] == c.digest([held])
        and orig["data"] == c.digest([ids[:3000]])
        and orig["torch"] == str(torch.__version__)
    )
    vec, lanes = (8, 16) if opt == "muon" else (4, 32)
    rewrite = live.Matched(pair.live.study.inline.ROLES, vector=vec, lanes=lanes)
    with (
        patch.object(eden_sparse, "saved_situ_experts", live.saved),
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        c.study.scale.wide_repair_plans(),
        install(True),
    ):
        arm = pair.job.Arm(a, "mx" if key == "mx" else "publish", ids)
        arm.advance(88)
        model = arm.model if key == "mx" else pair.live.view(arm.model, a)
        ref = arm.fn if key == "mx" else pair.job.objective(model)
        _, warm = pair.evaluate(ref, held, True)
        assert warm["score"] == pair.expected(orig, key, 100)
        print("original", warm, flush=True)
        before = torch.cuda.memory_allocated()
        start = time.perf_counter()
        fast = Readout(model, held[0])
        fast.read(held)
        setup = time.perf_counter() - start
        extra = torch.cuda.memory_allocated() - before
        print("setup", setup, extra, flush=True)
        rows = []
        for step in (100, 200, 300):
            if step != 100:
                arm.advance(100)
            assert arm.history == orig["history"][:step]
            for i in range(4):
                values = {}
                row = {"step": step, "reverse": bool(i % 2)}
                for name in ("base", "refresh")[:: (-1) ** i]:
                    values[name], row[name] = (
                        pair.evaluate(ref, held, True)
                        if name == "base"
                        else fast.read(held)
                    )
                row.update(pair.compare_batches(values["base"], values["refresh"]))
                assert row["base"]["score"] == pair.expected(orig, key, step)
                assert torch.equal(arm.rng, torch.cuda.get_rng_state())
                print(
                    step,
                    i,
                    row["mismatches"],
                    row["max_delta"],
                    *(round(row[n]["ms"], 2) for n in ("base", "refresh")),
                    flush=True,
                )
                rows.append(row)
        return {
            "opt": opt,
            "key": key,
            "setup_s": setup,
            "extra": extra,
            "rows": rows,
            "device": device,
            "torch": str(torch.__version__),
            "counts": dict(rewrite.counts),
            "validation": orig["validation"],
            "data": orig["data"],
            "history": arm.history,
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("opt", choices=("adamw", "muon"))
    p.add_argument("arm", choices=("mx", "nv"))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    pair.control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        pair.control.write(args.out, run(args.opt, args.arm))
