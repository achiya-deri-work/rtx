"""Controlled first-two-block O and V backward interventions in bidirectional E32."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import e32_masked as task
from . import report_e32_selective_dy as archive
from . import trace_e32_selective_dy as probe

train = probe.train
base = train.base
job = base.study.job
# Native fallback, original V input, original O input, original incoming gradients.
FLAGS = {
    "nv": (True, False, False, False),
    "decoded": (False, False, False, False),
    "v": (False, True, False, False),
    "o": (False, False, True, False),
    "vo": (False, True, True, False),
    "dy": (False, False, False, True),
    "both": (False, True, True, True),
}
KEYS = ("mx", *FLAGS, "qko_dx")
STEPS = (12, 384, 756, 1128, 1500)


def fresh(path):
    data = np.load(path, mmap_mode="r")
    n = 8192
    stop = len(data) - 144 * n
    start = stop - 256 * n
    assert start >= 1500 * n
    raw = data[start:stop].reshape(256, 16, 512)
    ids = task.corrupt(raw, 19875)
    return ids, {
        "start": start,
        "stop": stop,
        "seed": 19875,
        "bytes": sha256(raw).hexdigest(),
        "inputs": sha256(ids).hexdigest(),
        "targets": 256 * 16 * 77,
    }


def lookup(device):
    pos = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
    values = pos + [-x for x in pos]
    return torch.tensor(
        [[values[i % 16], values[i // 16]] for i in range(256)],
        dtype=torch.float32,
        device=device,
    )


def unpack(q, s, f, table):
    m, k = q.shape[0], q.shape[1] * 2
    blocks = (
        s.float()
        .reshape(m // 128, k // 128, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, k // 16, 1)
    )
    payload = table.index_select(0, q.flatten().int()).view(m, k // 16, 16)
    return (payload * (blocks * f)).view(m, k)


def choose(result, x, y, take_x, take_dy, table):
    # For QKV take only V rows. Each 512-row submatrix starts on a complete
    # scale-layout tile, preserving the original joint outer factor.
    _, _, q, s, _, f, p, t, _, _ = result
    grad = unpack(q[-512:], s[-512:], f[0], table)
    act = unpack(p, t, f[1], table)
    left = torch.where(take_dy, y[:, -512:].T.float(), grad)
    right = torch.where(take_x, x.T.float(), act)
    return (left @ right.T).bfloat16()


def capture(a, ids, ref):
    flags = torch.tensor(FLAGS["nv"], device="cuda")
    table = lookup("cuda")
    targets = {}
    products = {}
    visits = []
    original_init = job.Update.__init__
    original_step = job.Update.__call__
    original_axes = probe.pack.direct._axes_impl

    def init(opt, model, *args, **kwargs):
        original_init(opt, model, *args, **kwargs)
        assert len(model.layers) == 6
        for i, layer in enumerate(model.layers):
            att = layer.self_attn
            assert (
                not att.causal
                and att.qk_norm is not None
                and layer.mlp.sinkhorn_length == 512
            )
            for j, w in enumerate((att.qkv_proj.weight, att.out_proj.weight)):
                targets[w.data_ptr()] = (i, j, w)
        assert len(targets) == 12

    def axes(y, u, sources, *, seeded=False):
        result = original_axes(y, u, sources, seeded=seeded)
        assert seeded and len(sources) == 2
        x, w = sources
        i, j, p = targets[w.data_ptr()]
        assert w.shape == p.shape and y.shape == (8192, 512 if j else 1536)
        if i < 2:
            assert (i, j) not in products
            products[i, j] = (p, choose(result, x, y, flags[1 + j], flags[3], table))
        return result

    @torch.no_grad()
    def before_clip(opt):
        assert set(products) == {(0, 0), (0, 1), (1, 0), (1, 1)}
        for p, trial in products.values():
            dw = p.grad[-512:]
            assert dw.shape == trial.shape == (512, 512) and dw.dtype == torch.bfloat16
            dw.copy_(torch.where(flags[0], dw, trial))
        visits.append(sorted(products))
        products.clear()
        return original_step(opt)

    with (
        patch.object(job.Update, "__init__", init),
        patch.object(job.Update, "__call__", before_clip),
        patch.object(probe.pack.direct, "_axes_impl", axes),
    ):
        arm, _ = base.capture(a, "nv", ids, ref)
    assert (
        arm.history == ref["history"]["publish"][:12]
        and len(visits) == 9
        and not products
    )
    # The CUDA graph references the device lookup by address. Its storage
    # must remain owned after the Python capture closure is released.
    arm.activation_lut = table
    return arm, flags, visits


def preflight(arm, flags, a, ids, ref):
    assert torch.equal(arm.activation_lut, lookup("cuda"))

    def observe(key):
        flags.copy_(torch.tensor(FLAGS[key], device="cuda"))
        reset(arm, a, ids, ref)
        arm.advance(1)
        assert arm.history[0][:2] == ref["history"]["publish"][0][:2]
        return torch.stack(
            [
                w.grad[-512:].float()
                for l in arm.model.layers[:2]
                for w in (l.self_attn.qkv_proj.weight, l.self_attn.out_proj.weight)
            ]
        )

    native = observe("nv")
    assert arm.history[0] == ref["history"]["publish"][0]
    decoded = observe("decoded")
    err = ((native - decoded).norm(dim=(1, 2)) / native.norm(dim=(1, 2))).tolist()
    print("preflight", a.opt, a.seed, err, flush=True)
    assert all(e < 0.01 for e in err)
    assert torch.equal(native, observe("nv"))
    return err


def reset(arm, a, ids, ref):
    if arm.key == "mx":
        base.prior.reset_mx(arm, a, ids, ref)
    else:
        with patch.object(base.study, "select"):
            base.study.reset(arm, a, ids, ref)
    arm.replay.count = arm.replay.warmup = 0
    arm.phase_times.clear()


def train_one(key, arm, mx, a, ids, ref, old, extra, hold):
    reset(arm, a, ids, ref)
    checks = []
    ctrl = key in ("nv", "mx", "qko_dx")
    for step in STEPS:
        while arm.cursor < step:
            arm.advance(min(step - arm.cursor, 93))
        assert arm.cursor == arm.replay.count == step
        if key != "mx":
            assert arm.history[0][:2] == old["history"]["nv"][0][:2]
        score = arm.check(ids[1500:])
        checks.append({"step": step, "native": score})
        if ctrl:
            assert arm.history == old["history"][key][:step], (key, step)
            assert score == old["checks"][len(checks) - 1]["scores"][key]
    assert torch.stack([t.isfinite().all() for t in arm.opt.state()]).all()
    assert torch.isfinite(torch.tensor(arm.history)).all()

    def evaluate(x):
        score = arm.check(x)
        common = score if key == "mx" else base.prior.common(mx, arm, x)
        assert torch.isfinite(torch.tensor([score, common])).all()
        return {"native": score, "common": common}

    prior = evaluate(extra)
    rng = sha256(arm.rng.numpy()).hexdigest()
    if ctrl:
        assert dict(prior, rng=rng) == old["final"][key]
    if key != "mx":
        assert rng == old["final"]["nv"]["rng"]
    new = evaluate(hold)
    assert arm.check(hold) == new["native"]
    print(a.opt, a.seed, key, prior["native"], new["native"], new["common"], flush=True)
    return {
        "key": key,
        "flags": FLAGS.get(key),
        "history": arm.history.copy(),
        "checks": checks,
        "prior": prior,
        "fresh": new,
        "rng": rng,
    }


def run(board, out):
    out.mkdir(parents=True, exist_ok=True)
    fresh_ids, window = fresh(
        Path("training_data/tinystories-train-00000.byte_tokens.npy")
    )
    hold = torch.from_numpy(fresh_ids).cuda()
    mx = nv = dx = None
    for seed in archive.SEEDS:
        a, ids, ref, meta, plan = train.setup(board, seed)
        path = archive.ROOT / f"{a.opt}{seed}.json"
        old = json.loads(path.read_bytes())
        archive.verify(old, a.opt, seed)
        extra, existing = base.prior.additional_holdout(a)
        assert existing == old["extra"] and meta == old["meta"] and plan == old["plan"]
        assert window["stop"] == existing["start"]
        if nv is None:
            nv, flags, visits = capture(a, ids, ref)
            mx, _ = train.capture(a, ids, ref, "mx")
            dx, _ = train.capture(a, ids, ref, "qko_dx")
        errors = preflight(nv, flags, a, ids, ref)
        for key in KEYS:
            dest = out / f"{a.opt}{seed}_{key}.json"
            if dest.exists():
                raise FileExistsError(dest)
            if key in FLAGS:
                flags.copy_(torch.tensor(FLAGS[key], device="cuda"))
            arm = mx if key == "mx" else dx if key == "qko_dx" else nv
            d = train_one(key, arm, mx, a, ids, ref, old, extra, hold)
            assert torch.equal(nv.activation_lut, lookup("cuda"))
            files = (
                __file__,
                probe.__file__,
                task.__file__,
                base.study.__file__,
                job.__file__,
            )
            sources = {
                Path(f).name: sha256(Path(f).read_bytes()).hexdigest() for f in files
            }
            d.update(
                meta=meta,
                plan=plan,
                window=window,
                visits=visits,
                preflight=errors,
                controls=sha256(path.read_bytes()).hexdigest(),
                source={**train.sources(), **sources},
            )
            with dest.open("x") as f:
                json.dump(d, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("board", type=int, choices=(0, 1))
    p.add_argument("out", type=Path)
    args = p.parse_args()
    base.study.setup()
    torch.set_float32_matmul_precision("highest")
    with (
        torch._dynamo.config.patch(recompile_limit=96),
        torch.cuda.stream(torch.cuda.Stream()),
    ):
        run(args.board, args.out)
