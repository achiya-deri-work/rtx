"""Change only H128 routed weight grids on the archived E128 inference graphs."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import torch

import rtx
from rtx._frozen_situ import FrozenNV

from . import situ_short_bank as short

base = short.base
ROOT = short.DEST / "row"
MODES = ("nv", "row", "gate", "down", "minimum", "half")


def source():
    h = sha256(short.source().encode())
    h.update(Path(__file__).read_bytes())
    h.update((ROOT / "protocol.md").read_bytes())
    return h.hexdigest()


def native(mask):
    m, b = mask.shape
    return (
        mask.view(m // 128, 4, 32, b // 8, 2, 4).permute(0, 3, 4, 2, 1, 5).reshape(m, b)
    )


def decode(data, scales, outer):
    m, b = scales.shape
    codes = torch.stack((data & 15, data >> 4), -1).view(m, b, 16)
    grid = outer.new_tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    values = grid[(codes & 7).long()]
    s = (
        scales.float()
        .view(m // 128, b // 8, 2, 32, 4, 4)
        .permute(0, 4, 3, 1, 2, 5)
        .reshape(m, b, 1)
    )
    return torch.where(codes < 8, values, -values) * (s * outer)


def select(square, row, mask):
    data = torch.where(
        mask.unsqueeze(-1), row[0].view(*mask.shape, 8), square[0].view(*mask.shape, 8)
    )
    s = torch.where(native(mask), row[1].view(torch.uint8), square[1].view(torch.uint8))
    return data.view_as(square[0]), s.view(square[1].dtype)


def compare(w, gate, square, row, outer):
    if gate:
        e, hh, d = w.shape
        w = w.view(e, 2, hh // 2, d).transpose(1, 2).reshape(-1, d)
    w = w.float().reshape(*square[1].shape, 16)

    def error(pair):
        return (decode(*pair, outer) - w).square().sum(-1)

    a, b = error(square), error(row)
    norm = w.square().sum().item()
    assert 0 < norm and torch.isfinite(a).all() and torch.isfinite(b).all()
    options = {"nv": square, "row": row}
    stats = {"energy": norm, "nv": a.sum().item(), "row": b.sum().item()}
    for name, factor in (("minimum", 1.0), ("half", 0.5)):
        mask = b < a * factor
        pair = options[name] = select(square, row, mask)
        loss = error(pair)
        assert torch.equal(loss, torch.where(mask, b, a))
        stats[name] = loss.sum().item()
        stats[name + "_fraction"] = mask.float().mean().item()
    return options, stats


def packs(net, model):
    result = []
    stats = []
    for layer, orig in zip(net.layers, model.layers, strict=True):
        bank = layer.mlp.moe.routed
        assert bank.square_weights and bank.panel == 0 and bank.h == 128
        src = orig.mlp
        row = FrozenNV(src.gate_up, src.down, square_weights=False)
        assert row.outer.equal(bank.outer)
        for i, key in enumerate(("g", "b")):
            dst = getattr(bank, key), getattr(bank, "s" + key)
            square = tuple(t.clone() for t in dst)
            other = getattr(row, key), getattr(row, "s" + key)
            options, rec = compare(
                src.down if i else src.gate_up, not i, square, other, bank.outer[i]
            )
            result.append((dst, options, "down" if i else "gate"))
            stats.append(rec)
    return result, stats


def install(buffers, mode):
    if mode not in MODES:
        raise ValueError(mode)
    for dst, opts, role in buffers:
        choice = ("row" if role == mode else "nv") if mode in ("gate", "down") else mode
        for target, src in zip(dst, opts[choice], strict=True):
            target.copy_(src)


def references(i):
    old, small = [
        json.loads((p / f"timing{i}.json").read_bytes())
        for p in (short.DEST, short.DEST / "short")
    ]
    assert old["meta"] == small["meta"] and old["router"] == small["router"]
    return {b * t: (small if b * t <= 512 else old) for b, t in base.SHAPES}


def evaluate(graph, validation):
    g, x, y, fn = graph

    def apply(ids):
        x.copy_(ids)
        g.replay()
        return y

    for idx in (1, 0):
        ids = validation[idx, :, :-1].contiguous()
        assert torch.equal(apply(ids), fn(ids))
    sig = base.signature(y)
    scores = base.profile.ev.score(apply, validation)
    scores["hash"] = sig
    return scores


def run(a):
    i = int(a.optimizer == "muon")
    refs = references(i)
    before = short.cache_signature(a.cache)
    assert before == refs[128]["observations"] and before
    model, held, meta = base.restore(a.optimizer, a.checkpoint)
    assert meta == refs[128]["meta"]
    router = base.configure(model, True)
    assert json.loads(json.dumps(router)) == refs[128]["router"]
    doc = {
        "meta": meta,
        "observations": before,
        "router": router,
        "source": source(),
        "scores": {},
    }
    with rtx.inference(
        cache_dir=a.cache, policy=base.POLICY, tune_shared_input=True
    ) as session:
        net = base.study.prepare(session, model, "nv", a.cache)
        doc["bytes"] = base.memory(net)
        for shape in base.SHAPES:
            n = shape[0] * shape[1]
            ref = refs[n]["modes"]["nv"]
            assert doc["bytes"] == ref["bytes"]
            x = base.batches(held, shape)[0, :, :-1].contiguous()
            assert base.signature(net(x)) == next(
                c["hash"] for c in ref["calls"] if c["shape"] == list(shape)
            )
            print("ready", n, flush=True)
        assert before == short.cache_signature(a.cache)
        plans = doc["plans"] = base.evidence(net, "nv")
        for idx, p in enumerate(json.loads(json.dumps(plans))):
            for n, ref in refs.items():
                for key in ("routed", "shared", "reuse"):
                    assert (
                        p[key][str(n)] == ref["modes"]["nv"]["plans"][idx][key][str(n)]
                    )
        buffers, doc["weights"] = packs(net, model)
        print("pack", doc["weights"][0], flush=True)
        for shape in base.SHAPES:
            n = shape[0] * shape[1]
            val = base.batches(held, shape)
            graph, rec = base.capture(net, "nv", held, shape)
            prev = refs[n]["captures"][str(n)]["nv"]
            for k in ("hash", "loss", "accuracy", "targets"):
                assert prev[k] == rec[k], (n, k)
            cases = doc["scores"][n] = {}
            for mode in MODES:
                install(buffers, mode)
                row = cases[mode] = evaluate(graph, val)
                print(n, mode, row["loss"], row["accuracy"], flush=True)
            assert all(cases["nv"][k] == rec[k] for k in ("hash", "loss", "accuracy"))
            install(buffers, "nv")
            assert evaluate(graph, val) == cases["nv"]
            del graph
        assert before == short.cache_signature(a.cache)
        assert short.digest(model.state_dict().values()) == meta["weights"]
    with a.out.open("x") as f:
        json.dump(doc, f, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("optimizer", choices=("adamw", "muon"))
    for key in ("checkpoint", "cache", "out"):
        p.add_argument(key, type=Path)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    base.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(a)
