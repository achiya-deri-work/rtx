"""Cold and reloaded full-model E128 prefill for three projection and expert formats."""

import argparse
import json
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import profile_trained_eden as profile
from . import trained_moe_prefill as study
from .compare_frozen_banks import plans
from .compare_trained_quota import configure
from .report_trained_moe_prefill import paired
from .snapshot_e128_prefill import restore, settings
from .trained_eden_inference import POLICY, elapsed, memory, signature

SHAPES = ((16, 512), (8, 512), (4, 512), (1, 512), (1, 128))
MODES = ("nv", "mx", "bf16")


def source():
    h = sha256(study.source().encode())
    h.update(Path(__file__).read_bytes())
    for name in (
        "snapshot_e128_prefill",
        "compare_frozen_banks",
        "compare_trained_quota",
    ):
        h.update(Path(__file__).with_name(name + ".py").read_bytes())
    for name in ("rtx/_frozen_banks.py", "rtx/autotune/frozen_situ.py"):
        h.update(Path(name).read_bytes())
    return h.hexdigest()


def batches(held, shape):
    # All shapes use the same validation windows. A 128-token prefill
    # measures the first 128 targets of each 512-target window.
    b, t = shape
    return held.flatten(0, 1)[:, : t + 1].view(-1, b, t + 1)


def verify_mx(model, packed, held):
    # The E32 oracle takes a training stream followed by validation. Here
    # we already have the validation slice and five E128 pool sizes.
    def inputs(ids, shape):
        return batches(ids, shape)[0, :, :-1].contiguous()

    study.verify_mx(model, packed, held, shapes=SHAPES, inputs=inputs)


def evidence(net, mode, *, shapes=SHAPES):
    if mode == "nv":
        records = plans(net)
        for record, layer in zip(records, net.layers, strict=True):
            record["reuse"] = {
                key[1]: active for key, active in layer.mlp.moe._reuse_plans.items()
            }
            assert set(record["reuse"]) == {b * t for b, t in shapes}
        return records
    if mode == "mx":
        return [{n: asdict(p) for n, p in b.mlp.plans.items()} for b in net.layers]
    return []


def set_pool(net, mode, n):
    if mode == "bf16":
        for block in net.layers:
            block.mlp.pool = n


def capture(net, mode, held, shape):
    n = shape[0] * shape[1]
    set_pool(net, mode, n)
    validation = batches(held, shape)
    x = validation[0, :, :-1].contiguous().clone()
    changed = validation[1, :, :-1].contiguous()
    torch.compiler.reset()

    def compile_and_run():
        f = torch.compile(
            net, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
        )
        return f, f(x)

    (fn, y), seconds = elapsed(compile_and_run)
    z = fn(changed)
    assert not y.equal(z) and torch.isfinite(y).all() and torch.isfinite(z).all()
    fn(x)
    eager = net(x)
    relative = float((y.float() - eager.float()).norm() / eager.float().norm())
    assert 0 <= relative < 0.4
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(x)
    for tokens, oracle in ((changed, z), (validation[0, :, :-1], y)):
        x.copy_(tokens)
        graph.replay()
        assert torch.equal(out, oracle)
    scores = profile.ev.score(fn, validation)
    row = {
        "hash": signature(out),
        "eager_relative_l2": relative,
        "compile_s": seconds,
        "loss": scores["loss"],
        "accuracy": scores["accuracy"],
        "targets": n * len(validation),
    }
    return (graph, x, out, fn), row


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    model, held, meta = restore(args.optimizer, args.snapshot)
    original = configure(model, True)
    mode_order = MODES[::-1] if args.optimizer == "muon" else MODES
    cached = json.loads(args.reload.read_text()) if args.reload else None
    before = profile.ev.cache_signature(args.cache)
    if cached is not None:
        if (
            cached["source"] != source()
            or cached["meta"] != meta
            or before != cached["observations"]
        ):
            raise ValueError("Changed source, checkpoint or tuning journal")
    elif before:
        raise ValueError("Choose a fresh cache for the cold pass")
    args.cache.mkdir(parents=True, exist_ok=True)
    with rtx.inference(
        cache_dir=args.cache, policy=POLICY, tune_shared_input=True
    ) as session:
        modes = {}
        nets = {}
        for mode in mode_order:

            def make(mode=mode):
                return study.prepare(session, model, mode, args.cache)

            net, prep = elapsed(make)
            nets[mode] = net
            calls = []
            for shape in SHAPES:
                n = shape[0] * shape[1]
                set_pool(net, mode, n)
                x = batches(held, shape)[0, :, :-1].contiguous()

                def apply(net=net, x=x):
                    return net(x)

                y, first = elapsed(apply)
                z, second = elapsed(apply)
                assert torch.equal(y, z) and torch.isfinite(z).all()
                calls.append(
                    {
                        "shape": list(shape),
                        "first_s": first,
                        "warm_s": second,
                        "hash": signature(y),
                    }
                )
                print("ready", mode, n, round(first, 3), round(second, 4), flush=True)
            modes[mode] = {
                "prep_s": prep,
                "calls": calls,
                "bytes": memory(net),
                "plans": evidence(net, mode),
            }
        sig = profile.ev.cache_signature(args.cache)
        doc = {
            "meta": meta,
            "source": source(),
            "router": original,
            "modes": modes,
            "policy": asdict(POLICY),
            "observations": sig,
        }
        if not sig:
            raise ValueError("No inference trials")
        if cached is not None:
            if before != sig:
                raise ValueError("Retuned in fresh process")
            for mode, row in modes.items():
                ref = cached["modes"][mode]
                assert [x["hash"] for x in ref["calls"]] == [
                    x["hash"] for x in row["calls"]
                ]
                assert ref["bytes"] == row["bytes"] and ref["plans"] == json.loads(
                    json.dumps(row["plans"])
                )
            graphs, captures = {}, {}
            for shape in SHAPES:
                n = shape[0] * shape[1]
                graphs[n], captures[n] = {}, {}
                for mode, net in nets.items():
                    graphs[n][mode], captures[n][mode] = capture(net, mode, held, shape)
                    print("captured", mode, n, captures[n][mode]["loss"], flush=True)
                # Keep every kernel choice fixed and only disable input reuse.
                if any(p["reuse"][n] for p in modes["nv"]["plans"]):
                    net = nets["nv"]
                    for layer in net.layers:
                        layer.mlp.moe.tune_shared_input = False
                    try:
                        graphs[n]["separate"], captures[n]["separate"] = capture(
                            net, "separate", held, shape
                        )
                        for field in ("hash", "loss", "accuracy"):
                            assert (
                                captures[n]["nv"][field]
                                == captures[n]["separate"][field]
                            )
                    finally:
                        for layer in net.layers:
                            layer.mlp.moe.tune_shared_input = True
            reverse = args.optimizer == "muon"
            assert profile.ev.cache_signature(args.cache) == sig
            times = profile.timed(graphs, reverse)
            for n, group in graphs.items():
                for mode, (graph, _, out, _) in group.items():
                    graph.replay()
                    assert signature(out) == captures[n][mode]["hash"]
            doc.update(
                captures=captures,
                timings=times,
                orders=profile.ORDERS,
                replays=profile.REPS,
                paired=[paired(row, reverse) for row in times],
                setup_hash=sha256(args.reload.read_bytes()).hexdigest(),
            )
        study.setup.write(args.out, doc)

        if cached is not None:
            verify_mx(model, nets["mx"], held)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("muon", "adamw"))
    p.add_argument("snapshot", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--reload", type=Path)
    args = p.parse_args()
    settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args)
