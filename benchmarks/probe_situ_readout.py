"""Identify which BF16 intermediates are needed by the compiled MXFP8 validation."""

import argparse
from pathlib import Path

import torch
from torch._inductor import config
from torch.nn import functional as F

from . import compare_situ_live_loop as loop

ROOT = loop.ROOT / "residual"
job = loop.job
control = loop.control
KEYS = ("track", "off", "residual", "residual_embed", "attention", "expert", "embed")


def anchor(model, batch, placement):
    """Return selected residuals to retain observable BF16 values during fusion."""
    ids = batch[:, :-1].contiguous()
    word = model.embed_tokens(ids)
    saved = [word] if placement in ("embed", "residual_embed") else []
    x = word * model._embedding_multiplier
    for layer in model.layers:
        x = x + layer.post_attention_layernorm(
            layer.self_attn(layer.input_layernorm(x))
        )
        if placement in ("residual", "residual_embed", "attention"):
            saved.append(x)
        x = x + layer.post_feedforward_layernorm(
            layer.mlp(layer.pre_feedforward_layernorm(x))
        )
        if placement in ("residual", "residual_embed", "expert"):
            saved.append(x)
    logits = model.lm_head(model.final_norm(x)).flatten(0, 1).float()
    targets = batch[:, 1:].flatten()
    return (
        F.cross_entropy(logits, targets),
        (logits.argmax(1) == targets).float().mean(),
        tuple(saved),
    )


def compiled(model, key):
    if key in ("track", "off"):
        return job.objective(model)

    @torch.compile(fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
    def fn(batch):
        return anchor(model, batch, key)

    def wrapped(batch):
        loss, acc, _ = fn(batch)
        return loss, acc

    return wrapped


def run(opt, key):
    refpath = loop.paths(opt)[key]
    archive = control.study.load(refpath)
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = 711
    assert archive["device"] == str(torch.cuda.get_device_properties(0).uuid)
    ids = control.stream(a, 711)
    held = ids[control.LIMIT :]
    assert archive["validation"] == control.digest([held])
    rewrite = loop.live.study.inline.TrainingSeeds(loop.live.study.inline.ROLES)
    rows = []
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        trainer = job.Arm(a, "publish" if key == "nv" else "mx", ids)
        model = loop.live.view(trainer.model, a) if key == "nv" else trainer.model
        fns = {k: compiled(model, k) for k in KEYS}
        for step in (100, 200, 300):
            trainer.advance(step - trainer.cursor)
            assert trainer.history == archive["history"][:step]
            for name, fn in fns.items():
                if step == 100:
                    with torch.set_grad_enabled(name == "track"):
                        fn(held[0])
                    torch.cuda.synchronize()
                batches, obs = loop.evaluate(fn, held, name == "track")
                if name == "track":
                    assert obs["score"] == loop.expected(archive, key, step)
                    expected = batches
                obs.update(loop.compare_batches(expected, batches))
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
        "source": loop.signature(Path(__file__)),
        "protocol": loop.signature(ROOT / "protocol.md"),
        "opt": opt,
        "control": loop.signature(refpath),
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
    dest = args.out / f"{args.opt}_{args.arm}.json"
    assert not dest.exists()
    control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        control.write(dest, run(args.opt, args.arm))
