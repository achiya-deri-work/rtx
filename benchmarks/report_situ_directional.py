"""Compare independently scaled routed weights with paired E128 controls."""

import argparse
from pathlib import Path

from . import report_situ_scale_cycle as shared
from . import train_situ_directional as run

LABELS = {
    "title": "Directional routed weight scales",
    "question": "Do finer routed weight scales improve training?",
    "description": "The new pack fits a scale per 16 weights along each matrix direction. Ordinary NVFP4 shares one scale across a 16 × 16 square. Native evaluation uses the forward scales from each recipe.",
    "treatment": "Directional NVFP4",
    "short": "Directional",
}


def verify(d, mx, nv):
    shared.match(mx, nv)
    shared.match(mx, d)
    assert d["recipe"] == "directional"
    assert all(d[k] == v for k, v in run.fingerprints().items())
    assert d["reference"] == run.control.signature(run.control.REFERENCE)
    assert d["independent_norms"]
    mp, np = run.paths(d["opt"], d["seed"])
    assert d["mx"] == run.control.signature(mp) and d["nv"] == run.control.signature(np)
    assert all(d["counts"][role] == 4 for role in run.inline.ROLES)
    assert d["counts"]["bytes"] == run.inline.REMOVED
    assert d["banks"]["gate"] == d["banks"]["down"] >= 4
    assert d["history"][0] != nv["history"][0]
    assert d["consumed"] == shared.stream_hash(shared.CORPUS, d["seed"], d["step"])
    shared.audit(
        d,
        128,
        d["opt"],
        d["seed"],
        "publish",
        study=run.control.ROOT,
        pool=shared.load(run.control.REFERENCE) if d["opt"] == "muon" else nv,
        changed_forward=True,
    )


def report(folder, partial=False):
    shared.report(folder, partial, recipe="directional", verify=verify, labels=LABELS)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=run.ROOT)
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    report(a.folder, a.partial)
