"""Resume a tuned dense masked encoder in a new process and check frozen inference."""

import json
import os
from dataclasses import asdict
from types import SimpleNamespace

import torch

import rtx
from rtx._frozen_eden import FrozenEden

from . import check_dense_eden_stack as test


@torch.no_grad()
def restore(arm, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    before = [p.data_ptr() for p in arm.opt.state()]
    arm.model.load_state_dict(state["model"], strict=True)
    for src, dst in zip(state["optimizer"], arm.opt.state(), strict=True):
        assert src.shape == dst.shape and src.dtype == dst.dtype
        dst.copy_(src)
    assert before == [p.data_ptr() for p in arm.opt.state()]
    arm.history = state["history"]
    arm.rng = state["rng"]
    arm.cursor = arm.replay.count = state["cursor"]


def resume(opt, root, doc):
    assert doc["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert doc["torch"] == str(torch.__version__) and doc["pid"] != os.getpid()
    assert doc["opt"] == opt
    a = SimpleNamespace(
        opt=opt,
        seed=741,
        batch=16,
        seq=512,
        steps=1500,
        inline_phases=True,
        masked_bytes=True,
        group_dense_muon=opt == "muon",
        plans=json.loads((root / "plans.json").read_bytes()),
    )
    ids, task = test.train.batches(test.train.DATA, a)
    held = ids[a.steps :]
    assert task == doc["task"]
    assert test.job.digest(ids[: a.steps].split(64)) == doc["data"]
    assert test.job.digest([held]) == doc["validation"]
    tuning = []

    def factory(a, key):
        model = test.build(a, key)
        tuning.extend(test.tune(model, root / "training"))
        for r, prior in zip(tuning, doc["tuning"], strict=True):
            assert (
                r["trials"] == 0
                and r["key"] == prior["key"]
                and r["plan"] == prior["plan"]
            )
        return model

    with test.harness(a.plans["width"]) as rule:
        arm = test.train.DecoderArm(a, "publish", ids, model_factory=factory)
        assert arm.init == doc["init"]
        restore(arm, root / "state.pt")
        test.verify(arm, opt)
        marks = [test.mark(arm)]
        assert marks[0] == doc["marks"][0]
        score = arm.check(held)
        assert score == [r["native"] for r in doc["rows"] if r["arm"] == "B"][-1]
        arm.ids = torch.cat([ids[: a.steps], ids[:8]])
        arm.advance(8)
        test.verify(arm, opt)
        marks.append(test.mark(arm))
        assert marks == doc["marks"]
        print("resume matched", score, marks[-1]["cursor"], flush=True)
        restore(arm, root / "state.pt")
        assert test.mark(arm) == marks[0]

    return (
        arm.model,
        held,
        {"tuning": tuning, "marks": marks, "score": score, "counts": dict(rule.counts)},
    )


def frozen_plans(model):
    assert model.lm_head.weight is model.embed_tokens.weight
    plans = []
    for role, layer in test.layers(model):
        assert isinstance(layer, FrozenEden) and not list(layer.parameters())
        assert len(layer._plans) == 1
        plans.append({"key": role, "plan": asdict(next(iter(layer._plans.values())))})
    assert len(plans) == 3 * model.config.num_layers
    return plans


def compiled(model, stage):
    fn = torch.compile(
        model, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False}
    )
    for _ in range(3):
        fn(stage)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        out = fn(stage)
    return fn, graph, out


def infer(model, held, root):
    cache = root / "inference"
    policy = rtx.AutotunePolicy.preset("quick", max_trials=8, max_seconds=90)
    weights = test.job.digest(model.parameters())
    samples = [held[i, 0].contiguous() for i in range(2)]
    stage = samples[0].clone()
    with rtx.inference(model, policy=policy, cache_dir=cache) as frozen:
        eager = [frozen(x) for x in samples]
        for x, y in zip(samples, eager, strict=True):
            assert torch.isfinite(y).all()
            torch.testing.assert_close(model(x), y, rtol=0, atol=0)
        assert not torch.equal(*eager)
        plans = frozen_plans(frozen)
        print("eager matched", plans[:3], flush=True)
        live, packed = [compiled(m, stage) for m in (model, frozen)]
        for sample in samples:
            stage.copy_(sample)
            want = live[0](sample)
            assert torch.isfinite(want).all()
            for fn, graph, out in (live, packed):
                torch.testing.assert_close(fn(sample), want, rtol=0, atol=0)
                graph.replay()
                torch.testing.assert_close(out, want, rtol=0, atol=0)
        print("graphs matched", flush=True)
        buffers = sum(
            t.nbytes for _, layer in test.layers(frozen) for t in layer.buffers()
        )
        original = sum(
            t.nbytes for _, layer in test.layers(model) for t in layer.parameters()
        )
        obs = cache / "frozen_situ/observations.jsonl"
        before = obs.read_bytes()
        assert before
        with rtx.inference(model, policy=policy, cache_dir=cache) as reload:
            for x, y in zip(samples, eager, strict=True):
                assert torch.equal(reload(x), y)
            assert frozen_plans(reload) == plans
        assert obs.read_bytes() == before
        hashes = test.fingerprint(enumerate(eager))
    assert model.training and test.job.digest(model.parameters()) == weights
    return {
        "plans": plans,
        "original": original,
        "buffers": buffers,
        "observations": len(before.splitlines()),
        "eager": hashes,
        "samples": len(samples),
        "compiled": True,
        "graph": True,
        "reuse": True,
    }


def run(opt, root, width):
    doc = json.loads((root / "train.json").read_bytes())
    assert doc["recipe"]["width"] == width
    model, held, result = resume(opt, root, doc)
    result.update(
        opt=opt,
        device=doc["device"],
        torch=doc["torch"],
        pid=os.getpid(),
        inference=infer(model, held, root),
    )
    with (root / "restart.json").open("x") as f:
        json.dump(result, f, allow_nan=False)
    print("verified", opt, flush=True)


if __name__ == "__main__":
    test.main(run)
