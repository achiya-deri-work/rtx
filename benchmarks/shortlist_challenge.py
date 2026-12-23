"""New QK shapes to challenge an opening identified after the first tournament."""
import argparse
import json
from pathlib import Path

import torch

from .shortlist_pool import collect, digest, panel, pool, qk_fixture
from .shortlist_study import POLICIES, rank, replay, summarize


def challenge(folder):
    path = folder / "challenge.json"
    if path.exists():
        raise FileExistsError(path)
    models = {k: json.loads((folder / f"{k}.json").read_text()) for k in POLICIES}
    lock = json.loads((folder / "orders.json").read_text())
    if any(digest(m) != lock["policies"][k]["model"] for k, m in models.items()):
        raise ValueError("ranker changed")
    env = panel.metadata()
    env.pop("uuid")
    if any(env[k] != v for k, v in lock["env"].items() if k != "source"):
        raise ValueError("hardware or software changed")
    specs = []
    for d in (32, 64, 128):
        for m, h in ((1536, 20), (3072, 5), (5120, 10), (7168, 28)):
            spec = pool("qk", (m, h, d))
            orders = {k: rank(k, v, "qk", spec) for k, v in models.items()}
            orders["wide"] = list(dict.fromkeys([0, 1, 3, 4, *orders["structural"]]))
            specs.append(dict(spec=spec, orders=orders))
    panel.write(path, dict(env=env, frozen=digest(lock), shapes=specs))
    with torch.cuda.stream(torch.cuda.Stream()), torch.no_grad():
        prep, _ = qk_fixture((512, 2, 32))
        prep(specs[0]["spec"]["candidates"][0]["config"])
        for i, s in enumerate(specs):
            record = collect("qk", s["spec"], env, 100+i)
            panel.write(folder / f"challenge-{i:02d}.json", record)
            s["rows"] = record["rows"]
            print(i, s["spec"]["shape"], flush=True)
    for k in (*POLICIES, "wide"):
        runs = [replay(s["rows"], dict(order=s["orders"][k], seconds=0.), builds=4) for s in specs]
        stats = summarize(runs)
        print(k, stats["mean"], stats["worst"], stats["within"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    challenge(p.parse_args().root / "qk")
