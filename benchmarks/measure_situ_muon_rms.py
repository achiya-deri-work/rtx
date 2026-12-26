"""Read per-matrix FP32 master changes while reproducing a matched E32 cohort."""

import argparse
from dataclasses import replace
from pathlib import Path

import torch

from . import train_situ_bound_clip as capture

parent, adam = capture.parent, capture.adam
ROOT = parent.ROOT / "rms"
STEPS = (1, 10, 100, 500, 1000)
SEED = 731


class Measure:
    def __init__(self, arm, layer, rows):
        self.arm = arm
        self.layer = layer
        self.rows = rows
        self.step = 0

    @torch.no_grad()
    def replay(self):
        self.step += 1
        _, _, update = self.arm.graphs
        if self.step not in STEPS:
            update.replay()
            return
        opt = self.arm.opt
        weights = adam.weights(opt)
        before = [a.clone() for a in weights]
        update.replay()

        def split(values):
            gu, down = values
            return (*gu.chunk(2, dim=1), down)

        def rms(x):
            return x.float().square().mean(dim=(1, 2)).sqrt()

        for name, old, new, g in zip(
            ("gate", "up", "down"),
            split(before),
            split(weights),
            split(self.arm.values[2:4]),
            strict=True,
        ):
            assert old.dtype == new.dtype == torch.float32
            assert (
                old.shape == (32, 512, 128)
                if name == "down"
                else old.shape == (32, 128, 512)
            )
            scale = rms(old)
            net = rms(new - old)
            update_rms = rms(new - old * opt.rates[0])
            stats = torch.stack(
                [scale, rms(g), update_rms, net, update_rms / scale], dim=1
            )
            self.rows.append((self.step, self.layer, name, stats))


def run(out, tokens):
    src = parent.ROOT / str(tokens)
    idx = 5 if tokens == 4096 else 0
    meta = parent.load(src / "setup.json")
    assert meta["device"] == str(torch.cuda.get_device_properties(0).uuid)
    assert meta["sources"] == parent.sources(idx)
    assert meta["torch"] == str(torch.__version__)
    ref = parent.load(src / f"{SEED}.json")
    arrays = adam.data(SEED, tokens, adam.STEPS)
    assert ref["hashes"] == [adam.corpus.digest(a) for a in arrays]
    tensors = [torch.as_tensor(a.astype("int64"), device="cuda") for a in arrays]
    arms = capture.graphs(idx, meta)
    folder = out / str(tokens)
    folder.mkdir(parents=True, exist_ok=False)
    for key in ("selected", "mx"):
        rows = []
        graphs = []
        for i, (work, arm) in enumerate(arms[key]):
            probe = Measure(arm, i, rows)
            graphs.append((work, replace(arm, graphs=(*arm.graphs[:2], probe))))
        result = adam.train(tokens, SEED, graphs, *tensors, adam.STEPS, key)
        assert result == ref[key]
        data = {
            "seed": SEED,
            "tokens": tokens,
            "device": meta["device"],
            "torch": meta["torch"],
            "hashes": ref["hashes"],
            "reference": adam.layer.writers.tuned.signature(src / f"{SEED}.json.gz"),
            "source": adam.layer.writers.tuned.signature(Path(__file__)),
            "rates": arm.opt.rates.tolist(),
            "metrics": ["weight", "gradient", "direction_step", "net_step", "relative"],
            "rows": [(s, l, k, v.tolist()) for s, l, k, v in rows],
        }
        adam.corpus.control.write(folder / f"{key}.json", data)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--tokens", type=int, choices=(4096, 8192), required=True)
    args = p.parse_args()
    adam.job.settings()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.out, args.tokens)
