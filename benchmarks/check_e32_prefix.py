"""Check suffix dependence in the matched MXFP8 decoder at initialization."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from . import compare_situ_e32_decoder as decoder
from .profile_e32_shared import ROOT


@torch.no_grad()
def check(board):
    job = decoder.job
    job.settings()
    record = json.loads((ROOT / f"stackmxadamw{board}.json").read_text())
    a = decoder.configure(
        SimpleNamespace(
            tokens=record["tokens"],
            depth=6,
            control="mx",
            opt="adamw",
            reverse=record["reverse"],
            repeats=32,
            no_events=False,
        )
    )
    a.tuning = record["stack"]
    a.wide = True
    a.qb_backend = "native_warp_fused"
    model = job.build(a, "mx")
    assert job.digest(model.parameters()) == record["init"]
    data = job.make_ids(
        a, Path("training_data/tinystories-train-00000.byte_tokens.npy"), False
    )
    assert job.digest([data[: a.steps]]) == record["data"]
    router = model.layers[0].mlp.router
    base = data[0, :, :-1].contiguous()
    cut = 256

    def run(ids):
        saved = []
        handle = router.register_forward_hook(
            lambda mod, args, route: saved.append((args[0].clone(), route))
        )
        try:
            logits = model(ids)
        finally:
            handle.remove()
        ((z, route),) = saved
        expert, idx = (route.inverse // route.expert_ids.shape[1]).sort(dim=1)
        weights = route.route_weights.flatten()[route.inverse].gather(1, idx)
        return z, expert, weights, logits.flatten(0, 1)

    ref = run(base)
    result = {
        "seed": a.seed,
        "tokens": record["tokens"],
        "prefix": cut,
        "arm": "mx",
        "samples": {},
    }
    for name in ("repeat", "one_byte", "half_sequence"):
        ids = base.clone()
        if name == "one_byte":
            ids[0, cut] = (ids[0, cut] + 1) % 256
        if name == "half_sequence":
            ids[0, cut:] = data[1, 0, cut:-1]
        z, e, w, logits = run(ids)
        assert torch.equal(z[:cut], ref[0][:cut]) and torch.equal(
            z[a.seq :], ref[0][a.seq :]
        )
        changes = {}
        for region, s in (
            ("prefix", slice(0, cut)),
            ("other_sequences", slice(a.seq, None)),
        ):

            def diff(left, right, s=s):
                return int((left[s] != right[s]).any(dim=1).sum())

            changes[region] = {
                "expert_sets": diff(e, ref[1]),
                "mixtures": diff(w, ref[2]),
                "logits": diff(logits, ref[3]),
                "argmax": int((logits[s].argmax(-1) != ref[3][s].argmax(-1)).sum()),
                "logit_rms_delta": float(
                    (logits[s].float() - ref[3][s].float()).square().mean().sqrt()
                ),
            }
            if name == "repeat":
                assert not any(changes[region].values())
        result["samples"][name] = changes
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = check(args.board)
    print(result)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2)
