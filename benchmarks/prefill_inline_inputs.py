"""Check full prefill on changing inputs, with BF16 and final-layer controls."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import rtx

from . import prefill_inline_situ as study
from . import prefill_short_inputs as rotating
from . import prefill_short_mixed as mixed

base = study.base


def capture(nets, held, shape, ref):
    n = shape[0] * shape[1]
    batches = base.batches(held, shape)
    # 64 distinct prefill batches, spaced evenly through the held-out set.
    indices = list(range(1, len(batches), len(batches) // 64))
    inputs = [batches[i, :, :-1].contiguous() for i in indices]
    hashes = [base.signature(x) for x in inputs]
    assert len(set(hashes)) == len(indices) == 64
    graphs, records, expected = {}, {}, {}
    for name, net in nets.items():
        if name in ref:
            graph = rotating.capture(net, held, shape, ref[name])
        else:
            graph, record = base.capture(net, name, held, shape)
            records[name] = record
        # The BF16 reference sets a static routing capacity on the module.
        # Check this shape while its compiled function still owns that capacity.
        g, x, y, fn = graph
        h = sha256()
        for tokens in inputs:
            x.copy_(tokens)
            g.replay()
            torch.testing.assert_close(y, fn(tokens), atol=0, rtol=0)
            h.update(base.signature(y).encode())
        expected[name] = h.hexdigest()
        graphs[name] = graph
        print("capture", n, name, flush=True)
    return (
        graphs,
        inputs,
        {"indices": indices, "hashes": hashes, "scores": records, "compiled": expected},
    )


def check(graphs, rows):
    digests = {}
    for n, group in graphs.items():
        outputs = {}
        for name, (g, x, y, _) in group.items():
            h = sha256()
            for tokens in rows[n]:
                x.copy_(tokens)
                g.replay()
                h.update(base.signature(y).encode())
            outputs[name] = h.hexdigest()
        assert outputs["prior"] == outputs["nv"]
        digests[n] = outputs
    return digests


def cases(graphs, rows):
    result = {}
    for n, group in graphs.items():
        for i in range(4):
            ids = rows[n][16 * i : 16 * (i + 1)]
            for candidate, others in (
                ("nv", ("prior", "mx", "bf16")),
                ("mixed", ("mx",)),
            ):
                result[f"{n}-{i}-{candidate}"] = {
                    ("nv" if name == candidate else name): (
                        rotating.Cycle(group[name], ids),
                    )
                    for name in (candidate, *others)
                }
    return result


def source():
    h = sha256(study.source().encode())
    for f in (__file__, rotating.__file__, mixed.__file__):
        h.update(Path(f).read_bytes())
    return h.hexdigest()


def run(a):
    ref = json.loads(a.timing.read_bytes())
    before = study.signature(a.cache)
    assert ref["source"] == study.source() and before == ref["observations"]
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    assert meta == ref["meta"]
    assert json.loads(json.dumps(base.configure(model, True))) == ref["router"]
    reverse = a.optimizer == "muon"
    nets = {}
    doc = {
        "source": source(),
        "origin": ref["source"],
        "meta": meta,
        "observations": before,
        "batches": {},
        "orders": base.profile.ORDERS,
        "replays": base.profile.REPS,
        "gap": 4,
    }
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        for name in ("nv", "mx", "prior"):
            net, row = study.prepare(session, model, name, held, a.cache)
            assert row["plans"] == ref["modes"][name]["plans"]
            for key, c in row["calls"].items():
                assert c["hash"] == ref["modes"][name]["calls"][key]["hash"]
            nets[name] = net
        nets["bf16"] = base.study.prepare(session, model, "bf16", a.cache)
        nets["mixed"] = mixed.compose(nets["nv"], nets["mx"], nets["bf16"], "last_qkv")
        doc["bytes"] = {k: base.memory(v) for k, v in nets.items()}
        if reverse:
            nets = dict(reversed(nets.items()))
        graphs, rows = {}, {}
        for shape in study.SHAPES:
            n = shape[0] * shape[1]
            graphs[n], rows[n], doc["batches"][n] = capture(
                nets, held, shape, ref["captures"][str(n)]
            )
        assert before == study.signature(a.cache)
        doc["outputs"] = check(graphs, rows)
        assert all(
            v == doc["batches"][n]["compiled"] for n, v in doc["outputs"].items()
        )
        pairs = cases(graphs, rows)
        doc["telemetry"] = [base.study.devices.observe()]
        doc["timings"] = base.profile.timed(pairs, reverse)
        doc["telemetry"].append(base.study.devices.observe())
        for row in doc["timings"]:
            base.paired(row, reverse)
        assert all(g[0].index == 0 for case in pairs.values() for g in case.values())
        assert doc["outputs"] == check(graphs, rows)
        assert before == study.signature(a.cache)
        assert study.digest(model.state_dict().values()) == meta["weights"]
    with a.out.open("x") as f:
        json.dump(doc, f, allow_nan=False, indent=2)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    for arg in ("checkpoint", "cache", "timing", "out"):
        p.add_argument(arg, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    base.settings()
    # Preserve the first experiment's two sharing choices. The follow-up
    # driver imports the same setup and leaves the joint candidates enabled.
    with torch.cuda.stream(torch.cuda.Stream()), patch("rtx._inline_situ.SHARING", ()):
        run(args)
