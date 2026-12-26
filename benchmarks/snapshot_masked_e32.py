"""Export the NVFP4-trained bidirectional E32 only after an exact replay."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch._inductor import config

from rtx.experimental_situ_inductor import E32SiTUBackward

from . import compare_situ_e32_decoder as experiment
from . import compare_situ_published_model as job
from .e32_masked import batches
from .report_e32_masked import OPTS, SEEDS, measurements
from .report_masked_stabilization import CONTROL
from .train_dense_situ import digest


def inputs(board, seed):
    opt = OPTS[board]
    screen = [
        CONTROL.parent / "maskstack0.json",
        CONTROL.parents[1] / "quant_prep/e32_decoder/stack/stack1.json",
    ][board].read_bytes()
    log = (CONTROL / f"mlm{seed}{opt}{board}.json").read_bytes()
    ref = json.loads(log)
    measurements(ref, screen, board, seed, sample=True)
    assert ref["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert ref["torch"] == str(torch.__version__)
    args = SimpleNamespace(
        tokens=8192,
        control="mx",
        opt=opt,
        seed=seed,
        depth=6,
        repeats=93,
        reverse=ref["reverse"],
        no_events=False,
    )
    a = experiment.configure(args)
    a.wide = a.masked_bytes = a.sample_sinkhorn = True
    a.qb_backend = "native_warp_fused"
    a.tuning = json.loads(screen)["selected"]
    a.expert_record["nv"]["dy_tile"] = "64x64x128_parallel"
    assert a.preparation == ref["preparation"]
    assert a.expert_record["nv"] == ref["plans"]["publish"]["nv"]
    ids, task = batches(
        Path("training_data/tinystories-train-00000.byte_tokens.npy"), a
    )
    assert task == ref["task"]
    assert digest([ids[: a.steps]]) == ref["data"]
    assert digest([ids[a.steps :]]) == ref["validation"]
    meta = {
        k: ref[k]
        for k in (
            "device",
            "torch",
            "opt",
            "seed",
            "steps",
            "params",
            "init",
            "router",
            "data",
            "validation",
        )
    }
    meta["log_sha256"] = sha256(log).hexdigest()
    return a, ids, ref, meta


def snapshot(board, seed, path):
    from torch.utils.cpp_extension import load

    if path.exists():
        raise FileExistsError(path)
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    a, ids, ref, meta = inputs(board, seed)
    rewrite = E32SiTUBackward()
    with config.patch(post_grad_custom_pre_pass=rewrite, fx_graph_cache=False):
        arm = experiment.DecoderArm(a, "publish", ids)
    assert dict(rewrite.counts) == ref["counts"]["publish"]
    assert arm.init == ref["init"]
    for record in ref["checks"]:
        end = record["step"]
        while arm.cursor < end:
            arm.advance(a.repeats)
        assert arm.cursor == end and arm.history == ref["history"]["publish"][:end], end
        assert arm.check(ids[a.steps :]) == record["validation"]["publish"], end
        print("matched", end, flush=True)
    state = {k: v.detach().cpu() for k, v in arm.model.state_dict().items()}
    meta["weights"] = digest(state.values())
    with path.open("xb") as f:
        torch.save({"state": state, "meta": meta}, f)
    print("saved", meta["weights"], flush=True)


def restore(board, seed, path):
    a, ids, _, meta = inputs(board, seed)
    snapshot = torch.load(path, map_location="cpu", weights_only=True)
    meta["weights"] = digest(snapshot["state"].values())
    if snapshot["meta"] != meta:
        raise ValueError("Snapshot no longer matches reference")
    model = job.build(a, "publish")
    assert digest(model.parameters()) == meta["init"]
    model.load_state_dict(snapshot["state"], strict=True)
    assert digest(model.state_dict().values()) == meta["weights"]
    assert model.lm_head.weight is model.embed_tokens.weight
    with torch.no_grad():
        for layer in model.layers:
            assert not layer.self_attn.causal and layer.self_attn.qk_norm is not None
            assert layer.mlp.sinkhorn_length == a.seq
            bank = layer.mlp
            # The current optimizer maxima are non-persistent training buffers.
            gu, down = job.summaries((bank.gate_up, bank.down))
            bank.gu_peak.copy_(gu)
            bank.down_peak.copy_(down)
    return model.eval(), ids[a.steps :], meta


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("seed", type=int, choices=SEEDS)
    p.add_argument("path", type=Path)
    args = p.parse_args()
    job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        snapshot(args.board, args.seed, args.path)
        model, held, meta = restore(args.board, args.seed, args.path)
        print("restored", meta["weights"], tuple(held.shape))
