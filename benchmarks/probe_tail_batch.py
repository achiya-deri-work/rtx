"""Compare real 8K gradients to averaged 4K gradients at fixed optimizer states."""

import argparse
import json
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import torch

from . import tail_batch_study as batch
from . import tail_step_loss as probe

study, job, s = batch.study, batch.job, probe.s
DEST = batch.DEST / "probe"
PAIRS = 4


def source():
    return sha256(
        Path(__file__).read_bytes() + batch.source().encode() + probe.source().encode()
    ).hexdigest()


def flat(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors])


class Restored:
    def __init__(self, seed, example):
        self.model = study.build("pre", 16, seed)
        self.mx = study.build("mx", 16, seed)
        if [(k, p.shape) for k, p in self.model.named_parameters()] != [
            (k, p.shape) for k, p in self.mx.named_parameters()
        ]:
            raise ValueError("Different parameter order")
        self.masters = [
            p.detach().float().clone().requires_grad_() for p in self.model.parameters()
        ]
        self.opt = s.h.heads(self.model, self.masters)
        probe.step(self.model, self.masters, self.opt, example, "nv")
        self.ts = s.tensors(self.model, self.masters, self.opt)
        self.hidden = [p for p, _ in self.opt.slices]
        if len(self.hidden) != 16 * 4:
            raise ValueError("Expected all 64 Muon parameters")

    def load(self, path, checks):
        data = torch.load(path, map_location="cpu", weights_only=True)
        self.rng = data["rng"]
        self.state = [v.cuda() for v in data["state"]]
        if any(
            (a.shape, a.dtype) != (b.shape, b.dtype)
            for a, b in zip(self.ts, self.state, strict=True)
        ):
            raise ValueError("Optimizer state layout changed")
        self.restore(self.rng)
        if s.checksum(self.ts) != checks["before"]:
            raise ValueError("Unmatched training state")
        self.initial = flat(self.hidden)
        with torch.no_grad():
            torch._foreach_copy_(
                list(self.mx.parameters()), list(self.model.parameters())
            )

    @torch.no_grad()
    def restore(self, rng):
        torch._foreach_copy_(self.ts, self.state)
        torch.cuda.set_rng_state(rng)

    def update(self, case, t, rng):
        self.restore(rng)
        model = self.mx if case == "mx" else self.model
        model.train()
        study.common(model, case == "bf16")
        model.zero_grad(set_to_none=True)
        with batch.mixed.policy(None, case) if case == "vo" else nullcontext():
            loss, _ = job.metrics(model, t)
            loss.backward()
        for p, m in zip(model.parameters(), self.masters, strict=True):
            m.grad = p.grad.float()
        raw = flat(v.grad for v in self.hidden)
        norm = torch.nn.utils.clip_grad_norm_(self.masters, 1.0, foreach=True)
        clipped = flat(v.grad for v in self.hidden)
        self.opt.step()
        with torch.no_grad():
            torch._foreach_copy_(list(self.model.parameters()), self.masters)
        return (
            (raw, clipped, flat(self.hidden) - self.initial),
            torch.cuda.get_rng_state(),
            loss.detach(),
            norm,
        )


def stats(ref, trials):
    # All sums refer to one state and a given A, B pair. The shared scale
    # is the RMS length of the two single-batch reference vectors.
    def dot(a, b):
        return torch.dot(a, b)

    def sq(a):
        return dot(a, a)

    a, b, ab = ref
    ra, rb, rc = sq(a), sq(b), sq(ab)
    signal = (ra + rb) * 0.5
    ref_mean = (a + b) * 0.5
    fields = {
        "ref_rms": signal.sqrt(),
        "ref_corr": dot(a, b) / (ra * rb).sqrt(),
        "ref8_ratio": (rc / signal).sqrt(),
        "ref_rebatch": (sq(ab - ref_mean) / rc).sqrt(),
    }
    errs = [tuple(u - v for u, v in zip(t, ref, strict=True)) for t in trials]

    def energy(i):
        return sum(sq(t[i]) for t in errs) / len(errs)

    e4 = (energy(0) + energy(1)) * 0.5
    e8 = energy(2)
    avg = sum(sq((t[0] + t[1]) * 0.5) for t in errs) / len(errs)
    fields.update(
        rel4=(e4 / signal).sqrt(),
        rel8=(e8 / rc).sqrt(),
        avg_rel=(avg / sq(ref_mean)).sqrt(),
        error8_ratio=(e8 / e4).sqrt(),
        avg_error_ratio=(avg / e4).sqrt(),
        alignment=sum(dot(t[0], t[1]) for t in errs) / len(errs) / e4,
        err4_sq=e4,
        err8_sq=e8,
    )
    if len(errs) == 2:
        variance = [0.5 * sq(u - v) for u, v in zip(*errs, strict=True)]
        fields["draw4"] = (variance[0] + variance[1]) * 0.5 / e4
        fields["draw8"] = variance[2] / e8
    else:
        fields["draw4"] = fields["draw8"] = torch.zeros_like(e4)
    values = torch.stack(list(fields.values()))
    if not values.isfinite().all():
        raise ValueError("Nonfinite diagnostic")
    return dict(zip(fields, values.tolist(), strict=True))


def one_pair(r, seed, n, j, ids, checks):
    first = n + 2 * j
    inputs = (ids[first], ids[first + 1], ids[first : first + 2].view(16, 513))
    rngs = {}
    for d in range(2):
        for i in range(3):
            torch.cuda.manual_seed(seed * 1000000 + n * 100 + j * 10 + d * 3 + i)
            rngs[d, i] = torch.cuda.get_rng_state()
    if j == 0:
        rngs[0, 0] = r.rng
    ends = {}
    rows = []
    for case in ("bf16", "mx", "pre", "vo"):
        trials = []
        draws = 1 if case in ("bf16", "mx") else 2
        for draw in range(draws):
            vectors = []
            losses = []
            norms = []
            for i, t in enumerate(inputs):
                v, after, loss, norm = r.update(case, t, rngs[draw, i])
                if case == "pre":
                    ends[draw, i] = after
                    if j == draw == i == 0 and s.checksum(r.ts) != checks["after"]:
                        raise ValueError("Changed next update")
                if case == "vo" and not after.equal(ends[draw, i]):
                    raise ValueError("Rounding streams differ")
                if case in ("mx", "bf16") and not after.equal(rngs[draw, i]):
                    raise ValueError("Unexpected random draws")
                vectors.append(v)
                losses.append(loss)
                norms.append(norm)
            trials.append(vectors)
            if not torch.stack([*losses, *norms]).isfinite().all():
                raise ValueError("Invalid step")
        if case == "bf16":
            reference = trials[0]
            continue
        for idx, kind in enumerate(("gradient", "clipped", "master_delta")):
            values = stats(
                [x[idx] for x in reference],
                [[x[idx] for x in sample] for sample in trials],
            )
            rows.append(
                {
                    "seed": seed,
                    "step": n,
                    "pair": j,
                    "arm": case,
                    "kind": kind,
                    **values,
                }
            )
        del trials
    return rows


def run(states, seed, ids):
    folder = states / str(seed)
    info = json.loads((folder / "manifest.json").read_text())
    control, _ = batch.reference("pre", seed)
    if (
        info["source"],
        info["seed"],
        info["final"],
        job.board(),
        job.digest([ids[:3000]]),
    ) != (s.source(), seed, control["final"], control["board"], control["tokens"]):
        raise ValueError("Snapshot or stream identity mismatch")
    r = Restored(seed, ids[0])
    for n in s.STEPS:
        path = DEST / f"{seed}-{n}.json"
        checks = info["checks"][str(n)]
        meta = {
            "source": source(),
            "seed": seed,
            "step": n,
            "checks": checks,
            "tokens": job.digest([ids[n : n + 2 * PAIRS]]),
            "board": job.board(),
        }
        if path.exists():
            if json.loads(path.read_text())["meta"] != meta:
                raise ValueError("Changed probe")
            continue
        r.load(folder / f"{n}.pt", checks)
        rows = [v for j in range(PAIRS) for v in one_pair(r, seed, n, j, ids, checks)]
        with path.open("x") as f:
            json.dump({"meta": meta, "rows": rows}, f, allow_nan=False, indent=1)
        print(
            "VERIFIED",
            seed,
            n,
            "peak MiB",
            round(torch.cuda.max_memory_allocated() / 2**20),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("states", type=Path)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    a = p.parse_args()
    study.tail_grid.setup()
    DEST.mkdir(parents=True, exist_ok=True)
    with torch.cuda.stream(torch.cuda.Stream()), batch.mixed.experiment():
        ids = job.eden_matrix.make_ids(study.CONFIG, job.TOKENS, False)
        for seed in study.SEEDS[a.shard :: 2]:
            run(a.states, seed, ids)
