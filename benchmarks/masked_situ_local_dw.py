"""Separate early and late SiTU local dW from dX on matched NVFP4 training."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor import config

from . import masked_gradient_paths as paths
from . import masked_situ_tokens as protocol
from . import report_situ_tokens as reference

train = protocol.train
KEYS = ("mx", "16", "first", "middle", "last", "all")


def layers(mode):
    return {
        "mx": (),
        "16": (),
        "first": (0, 1),
        "middle": (2, 3),
        "last": (4, 5),
        "all": tuple(range(6)),
    }[mode]


def select(layer, plans):
    mx = train.Dense(layer, True, plans)
    mixed = paths.SiTU(mx, plans["nv"], False, True)
    mixed.use_x = False
    mixed.use_gate = mixed.use_down = True
    return mixed


def capture(a, mode, ids):
    def model(args, key):
        m = train.build(args, key)
        assert len(m.layers) == 6
        for i in layers(mode):
            m.layers[i].mlp = select(m.layers[i].mlp, args.plans["situ"])
        return m

    rules = protocol.study.streams.Rules("nn")
    torch.compiler.reset()
    with config.patch(post_grad_custom_pre_pass=rules, fx_graph_cache=False):
        arm = train.DecoderArm(
            a, "mx" if mode == "mx" else "publish", ids, model_factory=model
        )
    assert arm.replay.graph is not None
    if mode != "mx":
        assert (
            rules.round.counts["situ"] == 6 and rules.round.counts["projections"] == 12
        ), rules.round.counts
    return arm, dict(rules.round.counts)


original = protocol.run


def run(opt, seed):
    rec = original(opt, seed)
    prior = reference.load(reference.DEFAULT, opt, seed)
    for k in ("mx", "16"):
        assert rec["history"][k] == prior["history"][k]
        for f in ("native", "common"):
            assert rec["final"][f][k] == prior["final"][f][k]
    assert rec["final"]["rng"] == prior["final"]["rng"]
    rec["blocks"] = {k: layers(k) for k in KEYS}
    rec["source"].update(
        {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path,
                (
                    __file__,
                    paths.__file__,
                    paths._Fork.forward.__code__.co_filename,
                    paths.split.phase.__file__,
                ),
            )
        }
    )
    return rec


if __name__ == "__main__":
    with (
        torch._dynamo.config.patch(recompile_limit=128),
        patch.multiple(protocol, KEYS=KEYS, capture=capture, run=run),
    ):
        protocol.main()
