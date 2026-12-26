"""Validate an NVFP4 training graph through a second, weight-sharing MXFP8 view."""

import argparse
import time
from copy import deepcopy
from pathlib import Path

import torch
from torch._inductor import config

from . import situ_h128_front as front
from . import train_situ_finish as study

job = study.job
control = study.control
ROOT = study.ROOT / "live"


def view(model, a):
    """The source owns every parameter. Never move, load or update the view."""
    if (a.batch, a.seq, a.experts, len(model.layers)) != (64, 512, 128, 4):
        raise ValueError("Expected the E128 four-layer 32K control")
    if any(
        not layer.mlp.publish
        or layer.self_attn.forward.__func__ is not front._packed_attention
        for layer in model.layers
    ):
        raise ValueError("Expected the published NVFP4 banks and packed QKV")
    memo = {id(t): t for seq in (model.parameters(), model.buffers()) for t in seq}
    target = deepcopy(model, memo)
    for layer in target.layers:
        bank = layer.mlp
        bank.mode = "mx"
        bank.publish = False
        bank.share_input = None
        del bank.gu_peak, bank.down_peak
        attn = layer.self_attn
        attn.out_proj = job.Projection(attn.out_proj, "mx", True, tokens=32768)
        attn.qkv_proj = job.Projection(attn.qkv_proj, "mx", True, tokens=32768)
    front.apply_schedule(target, "mx", a.tuning, 32768)
    front.install_rotary_panels(target, "mx", a.rotary_panels)
    before = dict(model.named_parameters(remove_duplicate=False))
    after = dict(target.named_parameters(remove_duplicate=False))
    assert before.keys() == after.keys() and all(
        p is after[k] for k, p in before.items()
    )
    assert all(b is model.get_buffer(k) for k, b in target.named_buffers())
    assert target.embed_tokens.weight is target.lm_head.weight
    return target


def read(fn, held):
    # Retain the grad-enabled compiled forward used for the original scores.
    # Drop the graph for each minibatch before evaluating the next one.
    values = []
    for batch in held:
        loss, acc = fn(batch)
        values.append(torch.stack((loss.detach(), acc.detach())))
        del loss, acc
    return torch.stack(values).mean(0).tolist()


def run(opt, folder):
    parent = folder / opt / "finish711.json"
    archive = study.inline.ROOT / opt / "inline711.json"
    old = control.study.load(archive)
    reference = control.study.load(parent)
    assert reference["inline"] == control.signature(archive)
    assert reference["source"] == control.signature(Path(study.__file__))
    assert old["device"] == str(torch.cuda.get_device_properties(0).uuid) and old[
        "torch"
    ] == str(torch.__version__)
    a = control.configuration(opt, control.study.load(control.REFERENCE))
    a.seed = 711
    ids = control.stream(a, 711)
    held = ids[control.LIMIT :]
    assert (
        control.digest([ids[:3000]]) == old["data"]
        and control.digest([held]) == old["validation"]
    )
    rewrite = study.inline.TrainingSeeds(study.inline.ROLES)
    with (
        config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False),
        control.study.scale.wide_repair_plans(),
    ):
        start = time.perf_counter()
        arm = job.Arm(a, "publish", ids)
        arm.advance(88)
        setup = time.perf_counter() - start
        assert arm.init == old["init"] and arm.history == old["history"][:100]
        assert all(rewrite.counts[k] == 4 for k in study.inline.ROLES)
        before = torch.cuda.memory_allocated()
        state = control.digest(arm.opt.state())
        rng = torch.cuda.get_rng_state()
        t = time.perf_counter()
        shared = view(arm.model, a)
        build = time.perf_counter() - t
        added = torch.cuda.memory_allocated() - before
        assert torch.equal(torch.cuda.get_rng_state(), rng)
        fns = {"nv": arm.fn, "mx": job.objective(shared)}
        warm = {}
        for name, fn in fns.items():
            t = time.perf_counter()
            scores = read(fn, held)
            warm[name] = {"values": scores, "seconds": time.perf_counter() - t}
        assert warm["nv"]["values"] == old["fixed"][0]["native"]
        assert torch.equal(torch.cuda.get_rng_state(), rng) and state == control.digest(
            arm.opt.state()
        )
        print("warmup", opt, build, added, warm, flush=True)
        torch.cuda.reset_peak_memory_stats()
        rows = []
        loop = time.perf_counter()
        for end in range(200, 3001, 100):
            t = time.perf_counter()
            gpu = arm.advance(100) * 100
            wall = 1000 * (time.perf_counter() - t)
            row = {"step": end, "gpu_ms": gpu, "train_ms": wall}
            order = (
                ("nv", "mx") if (end // 100) % 2 == int(opt == "muon") else ("mx", "nv")
            )
            row["first"] = order[0]
            for name in order:
                t = time.perf_counter()
                row[name] = read(fns[name], held)
                row[name + "_ms"] = 1000 * (time.perf_counter() - t)
            assert torch.equal(arm.rng, torch.cuda.get_rng_state())
            rows.append(row)
            print("score", opt, end, row["nv"], row["mx"], round(wall, 1), flush=True)
        total = 1000 * (time.perf_counter() - loop)
        peak = torch.cuda.max_memory_allocated()
        assert arm.history == old["history"][:3000] and arm.opt.step.item() == 3000
        assert all(
            row["nv"] == p["native"]
            for row, p in zip(rows, old["fixed"][1:], strict=True)
        )
        for row, fork in zip(rows[-5:], reference["rows"][:5], strict=True):
            assert row["step"] == fork["refstep"] and row["mx"] == fork["readout"], (
                row,
                fork["readout"],
            )
        assert all(torch.isfinite(p).all() for p in arm.opt.state())
        return {
            "opt": opt,
            "parent": control.signature(parent),
            "source": control.signature(Path(__file__)),
            "protocol": control.signature(ROOT / "protocol.md"),
            "setup_s": setup,
            "view_s": build,
            "additional_bytes": added,
            "peak_bytes": peak,
            "warm": warm,
            "loop_ms": total,
            "rows": rows,
            "history": arm.history,
            "device": old["device"],
            "torch": old["torch"],
            "initial": arm.init,
            "data": old["data"],
            "validation": old["validation"],
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("opt", choices=("muon", "adamw"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out / "live" / (args.opt + ".json")
    path.parent.mkdir(parents=True, exist_ok=True)
    assert not path.exists()
    control.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        result = run(args.opt, args.out)
        control.write(path, result)
        print("saved", path, flush=True)
