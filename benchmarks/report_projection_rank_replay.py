"""Check screen optimism at one and eight calls using archived direct pairs."""

import json
from pathlib import Path
from statistics import median

from .report_projection_burst import ROOT
from .report_projection_turns import audit, name, screen_rows, write

SETS = {
    "panels": ("panels", "screen", "pair"),
    "half": ("split_fit", "half", "halfpair"),
    "split": ("split_fit", "split", "splitpair"),
    "wide": ("split_fit", "wide", "widepair"),
    "fold": ("fold", "fold", "foldpair"),
    "preset": ("fold", "preset", "presetpair"),
    "burst": ("burst", "screen", "pair"),
    "turns": ("turns", "turnsscreen", "turnspair"),
    "residency": ("turns", "residencyscreen", "residencypair"),
}


def replay(root: Path):
    devices = {}
    for label, (folder, screen, pair) in SETS.items():
        for gpu in (0, 1):
            src = root / folder / f"{screen}{gpu}.json"
            doc = json.loads((root / folder / f"{pair}{gpu}.json").read_bytes())
            assert doc["reverse"] == bool(gpu)
            assert doc["uuid"] == devices.setdefault(gpu, doc["uuid"])
            list(screen_rows(src, doc, label, gpu))
            data = json.loads(src.read_bytes())["us"]
            for depth in (1, 8):
                samples = data[f"{depth}_1"]
                base = name(doc["base"])
                winner = name(doc["choice"][str(depth)])

                def times(sl, samples=samples):
                    return {
                        k: median(row[0] for row in v[sl]) for k, v in samples.items()
                    }

                train = times(slice(8))
                test = times(slice(8, None))
                full = times(slice(None))
                other = times(slice(None), data[f"{9 - depth}_1"])
                early = min(train, key=train.get)
                direct = doc["results"][str(depth)]["serial"]
                assert direct["replays_per_sample"] == 12
                audited = audit({"calls": depth}, direct, bool(gpu))
                yield {
                    "gpu": gpu,
                    "study": label,
                    "calls": depth,
                    "baseline": "warp" if folder == "turns" else "front",
                    "candidates": len(samples),
                    "early": early,
                    "first8_speed": train[base] / train[early],
                    "next8_speed": test[base] / test[early],
                    "early_retained": int(early == winner),
                    "winner": winner,
                    "changed": int(base != winner),
                    "screen_speed": full[base] / full[winner],
                    "other_depth_speed": other[base] / other[winner],
                    "direct_speed": audited["fwd_speed"],
                    "direct_wins": sum(v[0] > 1 for v in direct["ratios"]),
                }
    assert len(set(devices.values())) == 2


def rebuild(root=ROOT.parent, out=ROOT):
    rows = list(replay(root))
    write(out / "ranking.csv", rows)


if __name__ == "__main__":
    rebuild()
