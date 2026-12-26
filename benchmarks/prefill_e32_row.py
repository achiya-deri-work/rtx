"""Transfer the E128 routed weight-grid screen to all six saved E32 checkpoints."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch

import rtx
from rtx._frozen_eden import _Plan
from rtx._frozen_situ import ForwardPlan

from . import prefill_e128_row as study

base = study.base.study
saved = base.saved


def source():
    h = sha256(study.source().encode())
    h.update((study.ROOT / "transfer.md").read_bytes())
    h.update(Path(__file__).read_bytes())
    return h.hexdigest()


def archive(opt, seed):
    label = saved.key("moe82", opt, seed)
    return json.loads((saved.OUT / f"quality-{label}.json").read_bytes())


def load(storage, opt, seed):
    # The training recipe now has an updated RoPE constructor. Use the
    # pinned writer and verify the actual held-out readout on each model.
    name = "moe82"
    label = saved.key(name, opt, seed)
    path = saved.record_path(saved.OUT, name, opt, seed)
    log = json.loads(path.read_bytes())
    saved.checks.checked(log, name, opt, "fixed", seed)
    blob = torch.load(storage / f"{label}.pt", map_location="cpu", weights_only=True)
    meta = blob["meta"]
    assert meta == archive(opt, seed)["meta"]
    assert meta == json.loads((path.parent / f"{label}.json").read_bytes())
    assert meta["source"] == base.ORIGIN and log["recipe_id"] == base.RECIPE
    assert meta["board"] == saved.board() and meta["key"] == label
    assert meta["log"] == sha256(path.read_bytes()).hexdigest()
    assert meta["hash"] == saved.digest(blob["state"].values())
    args = saved.matrix.parameters(saved.OUT / "train", name, opt, "fixed")
    ids = saved.matrix.make_ids(args, saved.TOKENS, False)
    model = None

    class Built(Exception):
        pass

    def construct(*args, **kwargs):
        nonlocal model
        _, model, _, init = saved.make_training_step(*args, **kwargs)
        for key in ("init_hash", "tokens_hash", "train_hash", "validation_hash"):
            assert init[key] == log[key]
        raise Built

    with patch.object(saved.train, "make_training_step", construct):
        try:
            saved.train.run(args, seed, ids)
        except Built:
            pass
    model.load_state_dict(blob["state"], strict=True)
    assert saved.digest(model.state_dict().values()) == meta["hash"]
    return model.eval(), ids[saved.matrix.STEPS :], meta


def score(net, batches, original):
    row, routes = base.ev.route_score(net, batches)
    row["expert_overlap"] = (
        (original.unsqueeze(-1) == routes.unsqueeze(-2))
        .any(-1)
        .float()
        .mean((0, 2, 3))
        .tolist()
    )
    return row


def plans(i):
    doc = json.loads((base.DEST / "banks" / f"run{i}" / "timing.json").read_bytes())
    return [
        {k: p[k]["8192"] for k in ("routed", "shared")}
        for p in doc["modes"]["separate"]["plans"]
    ]


def run(a):
    cache = a.out / f"transfer-cache{a.shard}"
    before = study.short.cache_signature(cache)
    for name, opt, seed in saved.cases(a.shard):
        if name != "moe82":
            continue
        output = a.out / f"row-{opt}-{seed}.json"
        if output.exists():
            raise FileExistsError(output)
        prev = archive(opt, seed)
        assert before == prev["observations"] and before
        model, batches, meta = load(a.storage, opt, seed)
        with rtx.inference(cache_dir=cache, policy=base.exp.POLICY) as session:
            net = base.prepare(session, model, "nv", cache)
            # Pin the archived H768 shared plan as the newer tuner has
            # a different workload key. The frozen linears reuse the journal.
            for layer, plan in zip(net.layers, plans(a.shard), strict=True):
                bank = layer.mlp.moe
                device = bank.routed.outer.device
                bank._plans[(device, 8192, 1024, 0)] = ForwardPlan(**plan["routed"])
                bank._shared_plans[(device, 8192)] = _Plan(**plan["shared"])
            baseline, routes = base.ev.route_score(model, batches)
            assert all(baseline[k] == prev["scores"]["nv"][k] for k in baseline)
            buffers, stats = study.packs(net, model)
            rows = {}
            for mode in study.MODES:
                study.install(buffers, mode)
                r = rows[mode] = score(net, batches, routes)
                if mode == "nv":
                    assert r == prev["scores"]["nv"]
                print(meta["key"], mode, r["loss"], r["accuracy"], flush=True)
            study.install(buffers, "nv")
            assert score(net, batches, routes) == rows["nv"]
            assert before == study.short.cache_signature(cache)
            assert saved.digest(model.state_dict().values()) == meta["hash"]
            base.setup.write(
                output,
                {
                    "source": source(),
                    "meta": meta,
                    "observations": before,
                    "scores": rows,
                    "weights": stats,
                    "plans": plans(a.shard),
                    "bytes": base.exp.memory(net),
                },
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("storage", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("shard", type=int, choices=(0, 1))
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.no_grad(), torch.cuda.stream(torch.cuda.Stream()):
        run(p.parse_args())
