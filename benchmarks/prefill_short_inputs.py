"""Time changes in routing work from 64 windows beyond the first prefill."""

import argparse
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import prefill_short_mixed as mix
from .report_short_mixed import NAMES, load

base = mix.base
WINDOWS = tuple(range(1, 1024, 16))


class Cycle:
    def __init__(self, captured, rows):
        self.graph, self.x = captured[:2]
        self.rows = rows
        assert len(rows) == base.profile.REPS
        self.index = 0

    def replay(self):
        self.x.copy_(self.rows[self.index])
        self.graph.replay()
        self.index = (self.index + 1) % len(self.rows)


def capture(net, held, shape, ref):
    batches = base.batches(held, shape)
    x = batches[0, :, :-1].clone().contiguous()
    torch.compiler.reset()
    fn = torch.compile(
        net, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(2):
        y = fn(x)
    assert base.signature(y) == ref["hash"]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(x)
    graph.replay()
    assert torch.equal(out, y)
    return graph, x, out, fn


def check(captures, rows, ref, labels=None):
    result = {}
    for name, (g, x, y, fn) in captures.items():
        hashes = []
        for idx, ids in zip(WINDOWS, rows, strict=True):
            x.copy_(ids)
            g.replay()
            if labels is not None:
                assert torch.equal(y, fn(ids))
                expected = ref[name]["windows"][idx]
                logits = y.flatten(0, 1).float()
                target = labels[idx].reshape(-1)
                assert torch.isfinite(logits).all()
                assert (
                    torch.nn.functional.cross_entropy(logits, target).item()
                    == expected[0]
                )
                assert (logits.argmax(1) == target).float().mean().item() == expected[1]
            hashes.append(base.signature(y))
        result[name] = hashes
    return result


def run(a):
    i = int(a.optimizer == "muon")
    ref = load(a.out, f"run{i}")
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    assert meta == ref["meta"]
    base.configure(model, True)
    before = mix.short.cache_signature(a.cache)
    assert before == ref["observations"]
    doc = {
        "meta": meta,
        "observations": before,
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "origin": ref["source"],
        "windows": WINDOWS,
        "replays": base.profile.REPS,
        "orders": base.profile.ORDERS,
        "gap": 4,
        "hashes": {},
        "telemetry": [],
    }
    nets = {}
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        bf = base.study.setup.prepare(session, model, "linear_bf16")
        for name in NAMES:
            if name in ("nv", "mx"):
                net = base.study.prepare(session, model, name, a.cache)
            else:
                net = mix.compose(nets["nv"], nets["mx"], bf, name)
            nets[name] = net
            assert base.memory(net) == ref["modes"][name]["bytes"]
            for shape in mix.short.SHAPES:
                x = base.batches(held, shape)[0, :, :-1].contiguous()
                y = net(x)
                assert base.signature(y) == next(
                    c["hash"]
                    for c in ref["modes"][name]["calls"]
                    if c["shape"] == list(shape)
                )
            print("ready", name, flush=True)
        del bf
        captures = {}
        batches = {}
        cases = {}
        for shape in mix.short.SHAPES:
            n = shape[1]
            old = ref["captures"][str(n)]
            caps = captures[n] = {}
            for name in NAMES[::-1] if i else NAMES:
                caps[name] = capture(nets[name], held, shape, old[name])
                print("capture", n, name, flush=True)
            rows = batches[n] = [
                base.batches(held, shape)[j, :, :-1].contiguous() for j in WINDOWS
            ]
            hashes = [base.signature(v) for v in rows]
            assert len(set(hashes)) == len(rows)
            doc["hashes"][n] = {
                "input": hashes,
                "out": check(caps, rows, old, base.batches(held, shape)[:, :, 1:]),
            }
            for b in range(4):
                cases[f"{n}-{b}"] = {
                    ("nv" if key == "mx" else "full_nv" if key == "nv" else key): (
                        Cycle(caps[key], rows[16 * b : 16 * (b + 1)]),
                    )
                    for key in NAMES
                }
        assert before == mix.short.cache_signature(a.cache)
        doc["telemetry"].append(base.study.devices.observe())
        doc["timings"] = base.profile.timed(cases, bool(i))
        doc["telemetry"].append(base.study.devices.observe())
        for row in doc["timings"]:
            base.paired(row, bool(i))
        for group in cases.values():
            assert all(c[0].index == 0 for c in group.values())
        for n, caps in captures.items():
            assert doc["hashes"][n]["out"] == check(
                caps, batches[n], ref["captures"][str(n)]
            )
        assert before == mix.short.cache_signature(a.cache)
        mix.write(a.out / f"inputs{i}.json", doc)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    p.add_argument("checkpoint", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    if (a.out / f"inputs{int(a.optimizer == 'muon')}.json").exists():
        raise FileExistsError(a.out)
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a)
