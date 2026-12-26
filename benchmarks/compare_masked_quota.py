"""Isolate the 512-proposal quota algorithm on trained 128-token batches."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

import rtx

from . import qualify_masked_inference as study
from .compare_trained_quota import configure as set_threshold
from .report_trained_moe_prefill import paired


def replay(captured, batches):
    graph, buf, out, _ = captured
    digest = sha256()
    for batch in batches:
        buf.copy_(batch)
        graph.replay()
        digest.update(study.base.signature(out).encode())
    return digest.hexdigest()


def compare(a):
    base = study.base
    original = json.loads(a.timed.read_text())
    model, held, meta = study.saved.restore(a.board, 741, a.checkpoint)
    assert original["meta"] == meta
    x, y = study.windows(held, (1, 128))
    assert len(x) == 256

    def verify_cache():
        assert original["observations"] == base.profile.ev.cache_signature(a.cache)
        assert original["winners"] == json.loads(json.dumps(study.winners(a.cache)))

    verify_cache()
    configs, records, graphs, nets, cycles = {}, {}, {}, {}, {}
    modes = base.MODES[::-1] if a.board else base.MODES
    with rtx.inference(
        cache_dir=a.cache,
        policy=base.POLICY,
        tune_inline_situ=True,
        tune_shared_input=True,
    ) as session:
        for policy in ("direct", "segmented"):
            configs[policy] = set_threshold(model, policy == "segmented")
            for mode in modes:
                key = policy + "_" + mode
                net = study.prepare(session, model, mode, a.cache)
                nets[key] = net
                study.configure(net, mode, (1, 128))
                ref = original["captures"]["128"]
                assert (
                    base.signature(net(x[0]))
                    == original["modes"][mode]["calls"]["128"]["hash"]
                )
                cycle, graph, info = study.capture(net, x, y)
                assert info["inputs"] == ref["inputs"]
                for metric in ("loss", "accuracy", "targets", "cycle"):
                    assert info[metric] == ref["scores"][mode][metric], (key, metric)
                graphs[key] = graph
                cycles[key] = (cycle,)
                info["all_logits"] = replay(graph, x)
                records[key] = info
                assert info["all_logits"] == records["direct_" + mode]["all_logits"]
                print("verified", key, info["loss"], flush=True)
        # The shared paired timer labels the trial A as nv. Store the actual
        # format separately when comparing the two schedules within one format.
        cases = {
            mode: {
                "nv": cycles["segmented_" + mode],
                "direct": cycles["direct_" + mode],
            }
            for mode in modes
        }
        cases[128] = {mode: cycles["segmented_" + mode] for mode in modes}
        verify_cache()
        timings = base.profile.timed(cases, bool(a.board))
        for entry in timings:
            paired(entry, bool(a.board))
        for key, graph in graphs.items():
            assert records[key]["all_logits"] == replay(graph, x)
        verify_cache()
    doc = {
        "meta": meta,
        "board": a.board,
        "timed_hash": sha256(a.timed.read_bytes()).hexdigest(),
        "source": sha256(Path(__file__).read_bytes()).hexdigest(),
        "configs": configs,
        "checks": records,
        "timings": timings,
        "orders": base.profile.ORDERS,
        "replays": base.profile.REPS,
        "gap": 4,
    }
    with a.out.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    for name in ("checkpoint", "cache", "timed", "out"):
        p.add_argument(name, type=Path)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    study.saved.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        compare(args)
