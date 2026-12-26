"""Paired complete update and projection-only measurements on the D512 Muon runs."""

import argparse
import json
import time
from hashlib import sha256
from pathlib import Path
from statistics import median
from unittest.mock import patch

import torch

from . import muon_mixed_forward as mixed
from . import probe_muon_hadamard as probe
from . import profile_projection_muon as timing
from .muon_mixed_forward import job
from .profile_eden_factorial import BATCH, ORDERS, sample, summary

CASES = ("mx", *mixed.MODES)
DEST = job.ROOT / "mixed"


def fingerprint():
    h = sha256(job.study.source().encode())
    for module in (mixed, job, job.grouped, timing, timing.harness, probe):
        h.update(Path(module.__file__).read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


class Layer(timing.Projection):
    def forward(self, x):
        if self.case in mixed.MODES:
            return mixed.projection(x.contiguous(), self.weight, self.case)
        return super().forward(x)


def build(ids, key, cfg, reference):
    with (
        patch.object(timing, "Projection", Layer),
        patch.object(timing.study.train, "HiddenMuon", job.grouped.GroupedHiddenMuon),
    ):
        runner = timing.Runner(ids, key, cfg, True)
    sample(runner, 100 - runner.position)
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    v = sample(runner, 100, verify=True)
    loss, norm = (x.contiguous() for x in v.unbind(1))
    check = {
        "train_loss": loss.mean().item(),
        "grad_norm_mean": norm.mean().item(),
        "grad_norm_max": norm.max().item(),
        "clipped": (norm > 1).sum().item(),
    }
    for k, value in check.items():
        if value != reference["records"][2][k]:
            raise ValueError((key, k, value, reference["records"][2][k]))
    check.update(
        extra_bytes=torch.cuda.max_memory_allocated() - before, position=runner.position
    )
    print("CHECKED", key, check, flush=True)
    return runner, check


def samples(pairs, reverse, measure):
    rows = []
    for g, order in enumerate(ORDERS):
        if g:
            time.sleep(4)
        for j, letter in enumerate(order):
            challengers = list(pairs)
            offset = (j + 2 * g) % len(pairs)
            challengers = challengers[offset:] + challengers[:offset]
            if g in (1, 2):
                challengers.reverse()
            for mode in challengers:
                name = mode if (letter == "B") ^ reverse else "base"
                rows.append(
                    {
                        "group": g,
                        "slot": j,
                        "pair": mode,
                        "arm": name,
                        "ms": measure(pairs[mode][name]),
                    }
                )
    stats = {}
    for mode in pairs:

        def values(name, g=None, m=mode):
            return [
                r["ms"]
                for r in rows
                if r["pair"] == m
                and r["arm"] == name
                and (g is None or g == r["group"])
            ]

        ratios = [median(values(mode, g)) / median(values("base", g)) for g in range(4)]
        stats[mode] = {
            "groups": ratios,
            "cost": median(ratios),
            "base": summary(values("base")),
            "candidate": summary(values(mode)),
        }
        print("TIMED", mode, stats[mode], flush=True)
    return {"samples": rows, "stats": stats}


def full(seed):
    reverse = seed == 712
    cfg = job.study.load(job.HISTORY, "mx", seed)
    _args, ids = job.saved.parameters(Path("."), "mx", job.saved.TOKENS)
    references = {m: job.control(job.ROOT, m, seed) for m in ("base", "mx")}
    references.update({m: mixed.run(job.ROOT, m, seed, True) for m in mixed.MODES})
    pairs = {}
    checks = {}
    for key in reversed(CASES) if reverse else CASES:
        pairs[key] = {}
        checks[key] = {}
        for arm in (key, "base") if reverse else ("base", key):
            pairs[key][arm], checks[key][arm] = build(ids, arm, cfg, references[arm])
    doc = samples(pairs, reverse, lambda r: sample(r, BATCH))
    phases = {}
    for key, pair in pairs.items():
        phases[key] = {}
        for arm, r in pair.items():
            if r.position != 200 + 16 * BATCH:
                raise ValueError("Unmatched training position")
            phases[key][arm] = timing.phases(r, True)
    bases = [pair["base"] for pair in pairs.values()]
    for r in bases[1:]:
        timing.harness.compare_states([bases[0], r])
    doc.update(
        checks=checks,
        phases=phases,
        batch=BATCH,
        tokens=cfg["tokens_hash"],
        init=cfg["init_hash"],
    )
    return doc


@torch.no_grad()
def projections(seed, root):
    reverse = seed == 712
    operands, meta = probe.inputs(root, seed)

    def functions(mode):
        def op(x, w, sign, key):
            if mode == "base":
                return mixed.original(x, w, mode="base", reserve=False)
            if mode == "mx":
                return mixed.mx(x, w)
            return mixed.projection(x, w, mode)

        return torch.compile(
            op, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )

    cases = {}
    modes = ("base", *CASES)
    with patch.object(probe, "functions", functions):
        for mode in reversed(modes) if reverse else modes:
            cases[mode] = probe.capture(operands, [None] * 12, [None] * 12, mode)
    for mode in mixed.MODES:
        for i, y in enumerate(cases[mode][1]):
            for j, k in enumerate("o" if i % 2 else "qkv"):
                control = "mx" if k in mixed.ROLES[mode] else "base"
                if not torch.equal(
                    y[:, 512 * j : 512 * (j + 1)],
                    cases[control][1][i][:, 512 * j : 512 * (j + 1)],
                ):
                    raise ValueError((mode, i, k))
    pairs = {m: {"base": cases["base"][0], m: cases[m][0]} for m in CASES}
    for _ in range(4):
        for graph, _, _ in cases.values():
            probe.measure(graph)
    doc = samples(pairs, reverse, lambda g: probe.measure(g) * 0.001)
    doc.update(
        snapshot=meta, batch=probe.REPS, scores={m: c[2] for m, c in cases.items()}
    )
    return doc


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, required=True, choices=(0, 1))
    p.add_argument("--snapshots", type=Path)
    p.add_argument("--out", type=Path, default=DEST)
    a = p.parse_args()
    seed = 711 + a.shard
    torch.backends.cuda.matmul.allow_tf32 = False
    with job.saved.recipe(), torch.cuda.stream(torch.cuda.Stream()):
        if job.saved.board() != job.study.load(job.HISTORY, "mx", seed)["board_hash"]:
            raise ValueError("Wrong board")
        kind = "projection" if a.snapshots else "step"
        output = a.out / f"{kind}{a.shard}.json"
        if output.exists():
            raise FileExistsError(output)
        if a.snapshots:
            data = projections(seed, a.snapshots)
        else:
            # Several specialized projection branches coexist during interleaving.
            torch._dynamo.config.recompile_limit = 32
            torch.use_deterministic_algorithms(True)
            torch.utils.deterministic.fill_uninitialized_memory = False
            data = full(seed)
        data.update(
            seed=seed,
            board=job.saved.board(),
            source=fingerprint(),
            torch=str(torch.__version__),
            device=torch.cuda.get_device_name(),
            orders=ORDERS,
            reverse=bool(a.shard),
        )
        with output.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
