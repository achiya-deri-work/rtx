"""Replay both optimizer graphs with identical expert gradients on the first update."""

import argparse
from pathlib import Path

import torch

from . import measure_situ_muon_rms as study

adam, parent = study.adam, study.parent


def logical(values):
    gu, down = values
    return (*gu.chunk(2, 1), down.mT)


def spectral(g):
    # CPU double isolates the exact polynomial from the BF16 iteration.
    a = g.detach().cpu().double()
    values = torch.linalg.eigvalsh(a @ a.mT).clamp_min(0).flip(1)
    v = (values / values.sum(1, keepdim=True)).sqrt()
    tail = v[:, 16:].square().sum(1)
    for _ in range(5):
        v = v * (3.4445 + v.square() * (-4.775 + 2.0315 * v.square()))
    return (
        tail,
        v[:, 16:].square().sum(1) / v.square().sum(1),
        6e-5 * v.square().mean(1).sqrt(),
    )


@torch.no_grad()
def swap(nv, mx, block, ref):
    initial = [v.bfloat16() for v in adam.weights(nv.opt)]
    mx.opt.restore(initial)
    mx.graphs[0].replay()
    mx.graphs[1].replay()
    saved = [[t.clone() for t in arm.values[2:4]] for arm in (nv, mx)]
    result = []
    assert torch.equal(nv.opt.rates, mx.opt.rates)
    for path, gradients in zip(("nv", "mx"), saved, strict=True):
        for arm in (nv, mx):
            arm.opt.restore(initial)
            for buf, src in zip(arm.values[2:4], gradients, strict=True):
                buf.copy_(src)
            arm.graphs[2].replay()
        if path == "nv":
            assert nv.norm.item() == ref[block + 3]
        for a, b in zip(adam.weights(nv.opt), adam.weights(mx.opt), strict=True):
            assert torch.equal(a, b), (block, path, (a - b).abs().max().item())
        for name, w, after, g in zip(
            ("gate", "up", "down"),
            logical(initial),
            logical(adam.weights(nv.opt)),
            logical(gradients),
            strict=True,
        ):
            rms = (after - w.float() * nv.opt.rates[0]).square().mean((1, 2)).sqrt()
            tail, post, pred = spectral(g)
            result.append(
                [
                    block,
                    path,
                    name,
                    torch.stack((rms.cpu().double(), pred, tail, post), dim=1).tolist(),
                ]
            )
    return result


def run(tokens, out):
    idx = 5 if tokens == 4096 else 0
    src = parent.ROOT / str(tokens)
    meta = parent.load(src / "setup.json")
    assert meta["sources"] == parent.sources(idx)
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    arms = study.capture.graphs(idx, meta)
    rows = {}
    for seed in adam.SEEDS:
        arrays = adam.data(seed, tokens, adam.STEPS)
        ref = parent.load(src / f"{seed}.json")
        assert ref["hashes"] == [adam.corpus.digest(a) for a in arrays]
        hist = ref["selected"]["history"][0]
        batch = torch.as_tensor(arrays[0][0].astype("int64"), device="cuda")
        model = adam.build(tokens, seed, arms["selected"])
        assert adam.job.digest(model.parameters()) == ref["selected"]["init"]
        loss, acc = adam.job.evaluate(model, batch)
        assert [loss.item(), acc.item()] == hist[:2]
        loss.backward()
        records = []
        for i, ((work, nv), (same, mx)) in enumerate(
            zip(arms["selected"], arms["mx"], strict=True)
        ):
            assert work is same
            records.extend(swap(nv, mx, i, hist))
        rows[str(seed)] = records
        print("identical masters", tokens, seed, flush=True)
    out.mkdir(exist_ok=True, parents=True)
    adam.corpus.control.write(
        out / f"spectrum{tokens}.json",
        {
            "tokens": tokens,
            "device": meta["device"],
            "torch": str(torch.__version__),
            "source": adam.layer.writers.tuned.signature(Path(__file__)),
            "metrics": ["actual", "predicted", "gradient_tail", "polynomial_tail"],
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.tokens, args.out)
