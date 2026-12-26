"""Confirm packed-vs-dynamic equality and measure calibrated NVFP4 directly against MXFP8."""

import json
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import fit_trained_situ as situ
from . import profile_trained_eden as profile

ev = profile.ev
exp = profile.exp


def confirm(a):
    prior = json.loads((a.out / f"timing{a.shard}.json").read_text())
    signature = ev.cache_signature(a.cache)
    with rtx.inference(cache_dir=a.cache, policy=exp.POLICY) as session:
        models, ids, doc = ev.setup(a, "base", session)
        if doc["meta"] != prior["meta"] or prior["source"] != ev.source():
            raise ValueError("Mismatched model")
        models["dynamic"] = situ.dynamic(models["bf16"])
        graphs = {}
        captures = {}
        keys = ("dynamic", "nv", "calibrated", "mx")
        for shape in reversed(exp.SHAPES):
            n = shape[0] * shape[1]
            graphs[n] = {}
            captures[n] = {}
            for mode in reversed(keys) if a.shard else keys:
                graph, rec = profile.capture(models[mode], ids, shape)
                src = "nv" if mode == "dynamic" else mode
                ref = prior["captures"][str(n)][src]
                if rec["hash"] != ref["hash"] or rec.get("compiled_quality") != ref.get(
                    "compiled_quality"
                ):
                    raise ValueError(("Changed replay output", mode, n))
                graphs[n][mode] = graph
                captures[n][mode] = rec
                print("MATCHED", mode, n, flush=True)
        # The paired harness calls its control "nv". Relabel each pair explicitly.
        bundle = {}
        for n, values in graphs.items():
            bundle[f"pack_{n}"] = {"nv": values["nv"], "dynamic": values["dynamic"]}
            bundle[f"fit_{n}"] = {"nv": values["calibrated"], "mx": values["mx"]}
        rows = profile.timed(bundle, not a.shard)
        for r in rows:
            pair, n = r["tokens"].split("_")
            r["tokens"] = int(n)
            r["reference"] = "calibrated" if pair == "fit" else "nv"
            r["reference_us"] = r.pop("nv_us")
            r["speedup"] = r.pop("nv_speedup")
            for s in r["samples"]:
                if s["arm"] == "nv":
                    s["arm"] = r["reference"]
        for n, group in graphs.items():
            for mode, (graph, _, out, _) in group.items():
                graph.replay()
                if exp.signature(out) != captures[n][mode]["hash"]:
                    raise ValueError("Changed replay output after interleaving")
    if ev.cache_signature(a.cache) != signature:
        raise ValueError("Unexpected tuning")
    doc.update(
        captures=captures,
        timings=rows,
        reverse=not a.shard,
        orders=profile.ORDERS,
        replays=profile.REPS,
        source=ev.source(),
        script=sha256(Path(__file__).read_bytes()).hexdigest(),
    )
    with (a.out / f"confirm{a.shard}.json").open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False
    with (
        exp.snap.saved.recipe(),
        torch.no_grad(),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        confirm(exp.arguments())
