"""Use MXFP8 O input gradients only through step 64, then resume NVFP4."""

import argparse
import gc
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.utils.cpp_extension import load

from . import trace_input_paths as paths

train, tail = paths.train, paths.trace.phase.tail
CUT = 64


def run(root, opt, seed):
    raw = (root / f"training_{opt}{seed}.json").read_bytes()
    record = json.loads(raw)
    assert record["device"] == str(torch.cuda.get_device_properties(0).uuid) and record[
        "torch"
    ] == str(torch.__version__)
    a = SimpleNamespace(
        opt=opt,
        seed=seed,
        batch=16,
        seq=512,
        steps=1500,
        masked_bytes=True,
        inline_phases=True,
        plans=json.loads((paths.trace.phase.ROOT / "d512/plans.json").read_bytes()),
        group_dense_muon=opt == "muon",
        grad="nn",
        cross=True,
        mask=paths.NAMES.index("out"),
    )
    ids, _ = train.batches(train.DATA, a)
    held = ids[a.steps :]
    extra, window = tail.additional_holdout(a)
    assert train.job.digest(ids[: a.steps].split(64)) == record["data"]
    assert (
        record["extra"] == window and train.job.digest([held]) == record["validation"]
    )
    mx = train.DecoderArm(a, "mx", ids, model_factory=train.build)
    nv = train.DecoderArm(a, "publish", ids, model_factory=train.build)
    early = train.DecoderArm(a, "publish", ids, model_factory=paths.build)
    assert mx.init == nv.init == early.init == record["init"]
    assert tail.names(nv) == tail.names(early)
    assert mx.history == record["history"]["mx"][:12]
    assert (
        nv.history[0][:2] == early.history[0][:2]
        and nv.history[0][2] != early.history[0][2]
    )
    for layer in early.model.layers:
        o, q = layer.self_attn.out_proj, layer.self_attn.qkv_proj
        assert o.use_x and not any(
            (
                o.use_w,
                q.use_x,
                q.use_w,
                layer.mlp.use_x,
                layer.mlp.use_gate,
                layer.mlp.use_down,
            )
        )
    for arm in (nv, early):
        arm.advance(CUT - arm.cursor)
        train.verify(arm, opt)
    assert nv.history == record["history"]["nn"][:CUT] and torch.equal(
        nv.rng, early.rng
    )
    control = nv.check(held)
    tail.copy_state(nv, list(early.opt.state()))
    nv.history = early.history.copy()
    assert nv.check(held) == early.check(held)
    checks = [[CUT, nv.check(held)]]
    for step in range(105, a.steps + 1, 93):
        nv.advance(step - nv.cursor)
        checks.append([step, nv.check(held)])
    train.verify(nv, opt)
    assert nv.cursor == a.steps
    assert torch.isfinite(torch.tensor(nv.history)).all()
    assert torch.stack([t.isfinite().all() for t in nv.opt.state()]).all()
    rng = sha256(nv.rng.numpy()).hexdigest()
    assert rng == record["final"]["rng"]
    native = nv.check(extra)
    common = train.common_readout(mx, nv, extra, {"mx": mx.check(extra)})["publish"]
    assert native == nv.check(extra)
    print(opt, seed, native, common, flush=True)
    return {
        "seed": seed,
        "opt": opt,
        "cut": CUT,
        "control": control,
        "checks": checks,
        "history": nv.history,
        "native": native,
        "common": common,
        "rng": rng,
        "archive": sha256(raw).hexdigest(),
        "source": {
            p.name: sha256(p.read_bytes()).hexdigest()
            for p in map(
                Path, (__file__, paths.__file__, paths.paths.__file__, tail.__file__)
            )
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("opt", choices=train.OPTS)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--seeds", type=int, nargs="+", choices=train.SEEDS, default=train.SEEDS
    )
    args = p.parse_args()
    load(
        name="rtx_e32_capture",
        sources=[str(Path(__file__).with_name("situ_e32_capture.cpp"))],
        with_cuda=True,
        is_python_module=False,
    )
    train.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        for seed in args.seeds:
            path = args.root / f"early_{args.opt}{seed}.json"
            if path.exists():
                raise FileExistsError(path)
            result = run(args.root, args.opt, seed)
            with path.open("x") as f:
                json.dump(result, f, allow_nan=False)
            gc.collect()
