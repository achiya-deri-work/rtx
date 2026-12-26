"""Hold upstream gradients and Muon state fixed across three local expert passes."""

import argparse
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch

from rtx.models.decoder import situ_glu

from . import train_situ_muon_rms as study

adam, exact, kernel = study.adam, study.exact, study.kernel
ROOT = exact.ROOT.parent / "alignment"
SEED = 731
FIELDS = ("grad", "look", "ns3", "ns4", "ns5", "ns3_vs5", "ns4_vs5", "grad_ratio")


def sources(idx):
    return {
        "parent": study.sources(idx),
        "extra": {
            str(p): adam.layer.writers.tuned.signature(p)
            for p in (
                Path("benchmarks/probe_situ_muon_alignment.py"),
                Path("benchmarks/compare_situ_mx.py"),
                ROOT / "protocol.md",
            )
        },
    }


@torch.enable_grad()
def fp32(work, weights):
    (x, _, _, p), ids, _, dy = work
    a = x.detach().float()[ids]
    g, w = [v.detach().float().requires_grad_() for v in weights]
    y = situ_glu(*(a @ g.mT).chunk(2, dim=-1)) @ w.mT
    upstream = dy.detach().float()[ids] * p.detach().float().unsqueeze(-1)
    return torch.autograd.grad(y, (g, w), upstream)


def cos(x, y):
    x, y = x.float().flatten(1), y.float().flatten(1)
    return (x * y).sum(1) / (x.norm(dim=1) * y.norm(dim=1))


def metrics(rows, ref):
    grad = rows[0].float().flatten(1).norm(dim=1) / ref[0].float().flatten(1).norm(
        dim=1
    )
    return torch.stack(
        [
            *(cos(a, b) for a, b in zip(rows, ref, strict=True)),
            cos(rows[2], ref[-1]),
            cos(rows[3], ref[-1]),
            grad,
        ],
        dim=-1,
    )


def path(g, m, clip, down):
    look = torch.empty_like(g)
    kernel.launch(kernel.FullMomentum(), g.numel(), 1, m.clone(), g, clip, look)
    results = [g, look.clone()]
    launch = kernel.launch
    count = 0

    def collect(op, n, d, *args):
        nonlocal count
        launch(op, n, d, *args)
        if isinstance(op, kernel.BF16Apply):
            count += 1
            if count >= 3:
                results.append(args[-1].view(torch.bfloat16).clone())

    with patch.object(kernel, "launch", collect):
        direction = kernel.direction(look, down)
    assert count == 5 and torch.equal(direction, results[-1])
    return [r.view(-1, 512, 128) if down else r.view(-1, 128, 512) for r in results]


def clip_factor(grads):
    norm = torch.linalg.vector_norm(
        torch.stack(torch._foreach_norm(list(grads), 2, dtype=torch.float32))
    )
    return (1 / (norm + 1e-6)).clamp(max=1)


class Observe:
    def __init__(self, layer, work, nv, mx, records):
        self.layer, self.work, self.nv, self.mx, self.records = (
            layer,
            work,
            nv,
            mx,
            records,
        )
        self.step = 0

    @torch.no_grad()
    def replay(self):
        self.step += 1
        nv, mx = self.nv, self.mx
        if self.step not in exact.study.STEPS:
            nv.graphs[2].replay()
            return
        weights = adam.weights(nv.opt)
        for dst, src in zip(mx.opt.params, weights, strict=True):
            dst.copy_(src)
        mx.graphs[0].replay()
        mx.graphs[1].replay()
        oracle = fp32(self.work, mx.opt.params)
        if self.step == 1 and self.layer == 0:
            (_, _, _, p), ids, inv, dy = self.work
            with torch.enable_grad():
                inputs = [
                    v.detach().float().requires_grad_()
                    for v in (self.work[0][0], *mx.opt.params, p)
                ]
                reference = adam.base.pub.oracle(inputs, ids, inv, dy)[2:4]
                for x, y in zip(oracle, reference, strict=True):
                    torch.testing.assert_close(x, y, rtol=0, atol=0)
        # Backpropagating through the transposed FP32 reference can return
        # strided views. Round directly into the optimizer's bank layout.
        grads = {
            "fp": tuple(
                g.bfloat16(memory_format=torch.contiguous_format) for g in oracle
            ),
            "nv": nv.values[2:4],
            "mx": mx.values[2:4],
        }
        clips = {name: clip_factor(g) for name, g in grads.items()}
        expected = []
        for i, master in enumerate(weights):
            paths = {
                name: path(g[i], nv.opt.banks[i].m, clips[name], bool(i))
                for name, g in grads.items()
            }
            delta = exact.normalized(paths["nv"][-1]).view_as(master)
            expected.append(torch.add(master * nv.opt.rates[0], delta, alpha=-exact.LR))
            for name, series in paths.items():
                values = metrics(series, paths["fp"])
                for proj, v in (
                    [("down", values)]
                    if i
                    else [("gate", values[0::2]), ("up", values[1::2])]
                ):
                    self.records.append(
                        (
                            self.step,
                            self.layer,
                            proj,
                            name,
                            clips[name].item(),
                            v.tolist(),
                        )
                    )
        nv.graphs[2].replay()
        for w, pred in zip(weights, expected, strict=True):
            torch.testing.assert_close(w, pred, rtol=0, atol=0)


def run(folder, tokens):
    idx = 5 if tokens == 4096 else 0
    meta = exact.parent.load(exact.parent.ROOT / str(tokens) / "setup.json")
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert meta["sources"] == exact.parent.sources(idx) and meta["torch"] == str(
        torch.__version__
    )
    assert torch.get_float32_matmul_precision() == "highest"
    ref = exact.parent.load(exact.ROOT / str(tokens) / f"{SEED}.json")
    arrays = adam.data(SEED, tokens, adam.STEPS)
    assert ref["hashes"] == [adam.corpus.digest(t) for t in arrays]
    tensors = [torch.as_tensor(t.astype("int64"), device="cuda") for t in arrays]
    arms = exact.study.capture.graphs(idx, meta)
    keep, rows, group = [], [], []
    for layer, ((work, nv), (same, mx)) in enumerate(
        zip(arms["selected"], arms["mx"], strict=True)
    ):
        assert work is same
        bound, rates = kernel.bind(nv)
        keep.append(rates)
        observer = Observe(layer, work, bound, mx, rows)
        group.append((work, replace(bound, graphs=(*bound.graphs[:2], observer))))
    result = adam.train(tokens, SEED, group, *tensors, adam.STEPS, "selected")
    assert result == ref["selected"]
    folder.mkdir(exist_ok=True, parents=True)
    adam.corpus.control.write(
        folder / f"alignment{tokens}.json",
        {
            "sources": sources(idx),
            "seed": SEED,
            "device": meta["device"],
            "torch": meta["torch"],
            "tokens": tokens,
            "hashes": ref["hashes"],
            "records": rows,
            "fields": FIELDS,
            "replay": result,
        },
    )
    print("verified", tokens, len(rows), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.folder, args.tokens)
