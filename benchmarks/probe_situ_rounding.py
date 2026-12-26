"""Pin residual rounding in the E128 no-grad readout at each prenorm input."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F

from . import probe_situ_readout as probe

KEYS = (
    "track",
    "off",
    "view",
    "xor",
    "round",
    "round_attention",
    "round_expert",
    "all",
)
ROOT = probe.ROOT


def boundary(x, mode):
    if mode == "view":
        return x.view(torch.int16).view(torch.bfloat16)
    if mode == "xor":
        return -torch.bitwise_xor(x.view(torch.int16), -32768).view(torch.bfloat16)
    # Explicit round-to-nearest-even on finite values is a diagnostic oracle.
    bits = x.float().view(torch.int32)
    return ((bits + 32767 + ((bits >> 16) & 1)) & -65536).view(torch.float32).bfloat16()


def score(model, batch, mode):
    x = model.embed_tokens(batch[:, :-1].contiguous()) * model._embedding_multiplier
    for layer in model.layers:
        x = x + layer.post_attention_layernorm(
            layer.self_attn(layer.input_layernorm(x))
        )
        if mode != "round_expert":
            x = boundary(x, mode)
        x = x + layer.post_feedforward_layernorm(
            layer.mlp(layer.pre_feedforward_layernorm(x))
        )
        if mode != "round_attention":
            x = boundary(x, mode)
    logits = model.lm_head(model.final_norm(x)).flatten(0, 1).float()
    targets = batch[:, 1:].flatten()
    return F.cross_entropy(logits, targets), (
        logits.argmax(1) == targets
    ).float().mean()


def compiled(model, key):
    if key in ("track", "off"):
        return probe.job.objective(model)
    if key == "all":
        return torch.compile(
            lambda batch: probe.job.evaluate(model, batch),
            fullgraph=True,
            dynamic=False,
            options={"triton.cudagraphs": False, "emulate_precision_casts": True},
        )
    return torch.compile(
        lambda batch: score(model, batch, key),
        fullgraph=True,
        dynamic=False,
        options={"triton.cudagraphs": False},
    )


def run(opt, key):
    from torch._inductor import config

    refpath = probe.loop.paths(opt)[key]
    archive = probe.control.study.load(refpath)
    a = probe.control.configuration(
        opt, probe.control.study.load(probe.control.REFERENCE)
    )
    a.seed = 711
    assert archive["device"] == str(torch.cuda.get_device_properties(0).uuid)
    ids = probe.control.stream(a, 711)
    held = ids[probe.control.LIMIT :]
    assert archive["validation"] == probe.control.digest([held])
    rewrite = probe.loop.live.study.inline.TrainingSeeds(
        probe.loop.live.study.inline.ROLES
    )
    rows = []
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        probe.control.study.scale.wide_repair_plans(),
    ):
        trainer = probe.job.Arm(a, "publish" if key == "nv" else "mx", ids)
        model = probe.loop.live.view(trainer.model, a) if key == "nv" else trainer.model
        fns = {k: compiled(model, k) for k in KEYS}
        for step in (100, 200, 300):
            trainer.advance(step - trainer.cursor)
            assert trainer.history == archive["history"][:step]
            for name, fn in fns.items():
                if step == 100:
                    with torch.set_grad_enabled(name == "track"):
                        fn(held[0])
                    torch.cuda.synchronize()
                batches, obs = probe.loop.evaluate(fn, held, name == "track")
                if name == "track":
                    assert obs["score"] == probe.loop.expected(archive, key, step)
                    expected = batches
                obs.update(probe.loop.compare_batches(expected, batches))
                obs.update(step=step, mode=name, values=batches.tolist())
                rows.append(obs)
                assert torch.equal(trainer.rng, torch.cuda.get_rng_state())
                print(
                    step,
                    name,
                    obs["mismatches"],
                    round(obs["ms"], 1),
                    round(obs["extra"] / 2**20, 2),
                    flush=True,
                )
    return {
        "source": probe.loop.signature(Path(__file__)),
        "protocol": probe.loop.signature(ROOT / "protocol.md"),
        "opt": opt,
        "control": probe.loop.signature(refpath),
        "torch": str(torch.__version__),
        "key": key,
        "rows": rows,
        "history": trainer.history,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=("muon", "adamw"))
    p.add_argument("arm", choices=("nv", "mx"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    dest = args.out / f"round_{args.opt}_{args.arm}.json"
    assert not dest.exists()
    probe.control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        probe.control.write(dest, run(args.opt, args.arm))
