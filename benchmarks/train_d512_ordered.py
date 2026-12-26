"""Compare D512 formats with the same ordered byte embedding gradient."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from . import d512_embedding as embedding
from . import train_d512_adjoint as train

perf = train.study.perf
root = train.study.ROOT / "adjoint"
digest = train.frozen.digest


def run(name, dest):
    if dest.exists():
        raise FileExistsError(dest)
    with TemporaryDirectory() as tmp, embedding.deploy():
        path = Path(tmp) / name
        train.run(train.study.ROOT.parent / name, root / name, path)
        row = json.loads(path.read_text())
    prior = root / "lt" / name
    control = json.loads(prior.read_text())
    if any(
        row[k] != control[k]
        for k in ("board", "selection", "tokens", "frozen", "trials")
    ):
        raise ValueError("Unmatched graph")
    row["setup"].update(dest=str(dest), embedding=[1, 32])
    row.update(
        embedding_driver=digest(Path(__file__)),
        embedding_source=digest(Path(embedding.__file__)),
        panel_control=digest(prior),
    )
    with dest.open("x") as f:
        json.dump(row, f, indent=1, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("case", choices=["d512-m8-1", "d512-m16-1", "d512-m32-0"])
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    perf.batch.study.tail_grid.setup()
    with torch.cuda.stream(torch.cuda.Stream()), perf.batch.mixed.experiment():
        run(a.case + ".json", a.dest)
