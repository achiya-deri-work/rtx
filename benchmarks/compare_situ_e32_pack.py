"""Fresh versus optimizer-owned E32 on the same tuned forward and backward."""

import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

import torch

from . import compare_situ_e32 as tuned
from . import situ_bank_finish as batch

base = tuned.base
screen = tuned.screen
KEYS = ("fresh", "compact", "grouped")
ROOT = Path("docs/nvfp4_goal/directional/writeback/banks/e32")


class Grouped(base.Update):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        assert not self.muon
        self.publication = batch.Banks(self.banks, 0)
        self.state = [self.step]
        for w in self.banks:
            self.state.extend([w.master, w.m, w.v, w.outer, w.next, *w.layouts])

    @torch.no_grad()
    def __call__(self, grads):
        norm = torch.linalg.vector_norm(
            torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
        )
        clip = (1 / (norm + 1e-6)).clamp(max=1)
        self.step.add_(1.0)
        rates = torch.stack(
            (
                clip,
                self.lr * 0.1,
                self.lr / (1.0 - 0.9**self.step),
                (1.0 - 0.95**self.step).sqrt(),
            )
        )
        for g, w in zip(grads, self.banks, strict=True):
            assert (
                g.dtype == torch.bfloat16
                and g.is_contiguous()
                and g.shape == w.master.shape
                and g.data_ptr() % 8 == 0
            )
            batch.launch(
                w.writer,
                g.numel(),
                1,
                w.master,
                g,
                w.m,
                w.v,
                rates,
                w.next,
                w.peaks[:-1],
                *w.layouts,
            )
        self.publication.publish()
        return norm


def build(k, plans, work, ref):
    original = base.build
    registered = base.grid.build

    def ascending(key, plans, work, ref, optimizer, order):
        return registered(
            key,
            plans,
            work,
            ref,
            optimizer,
            "registered_forward" if order == "registered" else order,
        )

    def run(mode, cfg, args, oracle):
        assert mode == "staged"
        if k == "fresh":
            with patch.object(base.grid, "build", ascending):
                return original("dynamic", cfg, args, oracle)
        if k == "separate":
            with patch.object(
                base, "RoutedWriter", screen.trace.task.finish.RoutedWriter
            ):
                return original("separate", cfg, args, oracle)
        with patch.object(base, "Update", Grouped if k == "grouped" else base.Update):
            return original("staged", cfg, args, oracle)

    with patch.object(base, "build", run):
        return screen.build(tuned.PLAN, plans, work, ref)


def sources(idx):
    return {
        **tuned.sources(idx),
        **{
            str(p.resolve().relative_to(Path.cwd())): tuned.signature(p)
            for p in (Path(__file__), Path(batch.__file__), ROOT / "protocol.md")
        },
    }


def order(i, reverse):
    for k in tuned.order(i, reverse):
        yield dict(zip(tuned.ARMS, KEYS, strict=True))[k]


def run(i, reverse):
    shape = screen.trace.transfer.CASES[i]
    plans = screen.trace.transfer.plans(i)
    work = base.pub.inputs(shape)
    ref = base.pub.oracle(*work)
    runs = {}
    setup = {}
    for k in ("separate", *(KEYS[::-1] if reverse else KEYS)):
        print("build", i, k, flush=True)
        torch.manual_seed(708)
        t = time.monotonic()
        runs[k] = build(k, plans, work, ref)
        setup[k] = time.monotonic() - t
    base.verify(runs, work, ["grouped", "compact"])
    for arm in runs.values():
        arm.opt.restore(work[0][1:3])
    groups = []
    traffic = torch.zeros(64 * 1024**2, device="cuda")
    for g in range(-1, 4):
        if g > 0:
            time.sleep(4)
        records = []
        for k in order(g, reverse):
            torch.manual_seed(6411 + 100 * g + sum(r["key"] == k for r in records))
            ms = base.pub.clock(runs[k], 6, traffic)
            records.append({"key": k, "ms": ms})
        base.equal(runs["compact"], runs["grouped"])
        for k in KEYS:
            base.valid(runs[k])
        if g >= 0:
            groups.append(records)
        print("group", i, g, flush=True)
    return {
        "shape": shape,
        "case": i,
        "plan": tuned.PLAN,
        "setup": setup,
        "torch": str(torch.__version__),
        "groups": groups,
        "reverse": reverse,
        "device": str(torch.cuda.get_device_properties(0).uuid),
        "checks": {k: v.checks for k, v in runs.items()},
        "sources": sources(i),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--reverse", action="store_true")
    a = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        for i in (0, 5) if a.reverse else (5, 0):
            target = a.out / f"pack{i}gpu{int(a.reverse)}.json"
            if target.exists():
                raise FileExistsError(target)
            d = run(i, a.reverse)
            with target.open("x") as f:
                json.dump(d, f, allow_nan=False)
