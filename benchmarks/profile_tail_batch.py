"""Measure whole training updates at equal token counts on the paired 4K and 8K runs."""

import argparse
import gc
import importlib.util
import json
import sys
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

from . import profile_tail_precision as bench
from . import tail_batch_study as batch

job, study = batch.job, batch.study
DEST = batch.DEST / "timing"
PAIRS = {"batch": ("mx4", "mx"), "pre": ("mx", "pre"), "vo": ("mx", "vo")}


def source():
    return sha256(
        Path(__file__).read_bytes()
        + bench.fingerprint().encode()
        + batch.source().encode()
    ).hexdigest()


def reference(key, seed):
    if key == "mx4":
        return batch.reference("mx", seed)
    return batch.read(key, seed), sha256(batch.path(key, seed).read_bytes()).hexdigest()


@contextmanager
def recipe(key):
    if key == "mx4":
        with study.recipe(), patch.object(job, "optimizer", batch.train.h.heads):
            yield
    else:
        with batch.recipe(key):
            yield


class Runner:
    def __init__(self, key, seed, all_ids):
        self.key = key
        self.multiple = 2 if key == "mx4" else 1
        self.limit = 250 * self.multiple
        self.ref, self.identity = reference(key, seed)
        cfg = study.CONFIG if key == "mx4" else batch.CONFIG
        self.ids = all_ids if key == "mx4" else batch.Stream(all_ids)
        if (
            job.board(),
            job.digest([self.ids[: cfg.steps]]),
            job.digest([self.ids[cfg.steps :]]),
        ) != (self.ref["board"], self.ref["tokens"], self.ref["heldout"]):
            raise ValueError("Board or data changed")
        with recipe(key):
            original = job.optimizer

            def setup(model, masters):
                self.model, self.masters = model, masters
                self.opt = original(model, masters)
                if job.digest(model.parameters()) != self.ref["init"]:
                    raise ValueError("Changed initialization")
                return self.opt

            class Capture(job.replay.Replay):
                def __call__(runner, tokens):
                    if (
                        runner.step.__name__ == "full"
                        and runner.count == cfg.interval
                        and not hasattr(self, "runner")
                    ):
                        self.runner = runner
                        raise bench.base.Ready
                    return super().__call__(tokens)

            with (
                patch.object(job, "optimizer", setup),
                patch.object(job.replay, "Replay", Capture),
            ):
                try:
                    job.train(cfg, self.ref["name"], seed, self.ids)
                except bench.base.Ready:
                    pass
                else:
                    raise ValueError("Capture boundary missing")
            if self.runner.graph is None:
                raise ValueError("Missing training graph")
            self.rng = torch.cuda.get_rng_state()
            self.tensors = list(
                job.replay.state_tensors(self.model, self.masters, self.opt)
            )
            self.position = 200 * self.multiple
            self.results = []
            self.verify(4)

    def advance(self):
        for _ in range(self.multiple):
            self.results.append(torch.stack(self.runner(self.ids[self.position])))
            self.position += 1

    @torch.no_grad()
    def verify(self, index):
        ref = self.ref["records"][index]
        if self.position != ref["step"] or any(
            v["step"].item() != self.position for v in self.opt.adam.state.values()
        ):
            raise ValueError("Lost optimizer step")
        if self.results:
            x = torch.stack(self.results)
            values = {
                "train_loss": x[:, 0].mean(),
                "train_acc": x[:, 1].mean(),
                "grad_norm": x[:, 2].mean(),
                "max_norm": x[:, 2].max(),
                "clip_rate": (x[:, 2] > 1).float().mean(),
            }
            if len(x) != 50 * self.multiple or any(
                v.item() != ref[k] for k, v in values.items()
            ):
                raise ValueError(("Training mismatch", self.key, self.position))
        self.model.eval()
        for label in ("native", "common"):
            job.tail.common(self.model, label == "common")
            actual = torch.stack(
                [
                    torch.stack(job.metrics(self.model, t))
                    for t in self.ids[self.ref["steps"] :]
                ]
            ).mean(0)
            if actual.tolist() != [ref[label]["loss"], ref[label]["accuracy"]]:
                raise ValueError(("Validation mismatch", label, self.position))
        job.tail.common(self.model, False)
        self.model.train()
        print("VERIFIED", self.key, self.position, flush=True)

    def finish(self):
        with recipe(self.key):
            torch.cuda.set_rng_state(self.rng)
            self.advance()
            self.advance()
            self.rng = torch.cuda.get_rng_state()
            self.verify(5)
            end = job.digest(self.tensors)
            ph = bench.phases(self)
            ph["end_state"] = ph.pop("state518")
            return {"updates": self.position, "state": end, "phases": ph}


def time_pair(paired, pair, seed, ids):
    path = DEST / f"{pair}-{seed}.json"
    keys = PAIRS[pair][:: 1 if seed % 2 else -1]
    if path.exists():
        data = json.loads(path.read_text())
        if (
            data["metadata"]["source"] != source()
            or data["metadata"]["board"] != job.board()
            or data["metadata"]["references"]
            != {k: reference(k, seed)[1] for k in keys}
        ):
            raise ValueError("Existing timing changed")
        return
    runners = {
        label: Runner(key, seed, ids) for label, key in zip("AB", keys, strict=True)
    }
    current = None

    def prepare(label):
        nonlocal current
        if current is not None:
            current.rng = torch.cuda.get_rng_state()
        current = runners[label]
        torch.cuda.set_rng_state(current.rng)

    meta = {
        "command": sys.argv,
        "A": keys[0],
        "B": keys[1],
        "seed": seed,
        "board": job.board(),
        "helper": sha256(Path(paired.__file__).read_bytes()).hexdigest(),
        "source": source(),
        "references": {r.key: r.identity for r in runners.values()},
        "tokens_per_repeat": 8192,
        "boundary": "3 x 8192 targets per sample, full updates, GPU data, optimizer and metrics included",
    }
    out = paired.measure(
        runners["A"].advance,
        runners["B"].advance,
        metadata=meta,
        gap=4,
        warmup=0,
        repeats=3,
        prepare=prepare,
        observe=bench.base.observe,
    )
    current.rng = torch.cuda.get_rng_state()
    for r in runners.values():
        out[r.key] = r.finish()
    print(pair, out["summary"], flush=True)
    with path.open("x") as f:
        json.dump(out, f, allow_nan=False, indent=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=int, choices=study.SEEDS[:2])
    p.add_argument("--pairs", choices=PAIRS, nargs="+")
    p.add_argument(
        "--helper",
        type=Path,
        default=Path.home() / ".codex/skills/gpu-benchmarking/scripts/paired_bench.py",
    )
    a = p.parse_args()
    study.tail_grid.setup()
    batch.train.h.tail_margins.check(study.ROOT)
    spec = importlib.util.spec_from_file_location("paired_bench", a.helper)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    DEST.mkdir(exist_ok=True, parents=True)
    with torch.cuda.stream(torch.cuda.Stream()), batch.mixed.experiment():
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for pair in a.pairs or list(PAIRS)[:: 1 if a.seed % 2 else -1]:
            time_pair(helper, pair, a.seed, ids)
            gc.collect()
