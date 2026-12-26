"""Local SiTU derivative, Muon comparisons and archived trace validation."""

import pytest
import torch

from benchmarks import compare_situ_mx as reference
from benchmarks import report_situ_muon_alignment as audit

probe = audit.probe


def test_expert_autograd():
    rng = torch.Generator().manual_seed(781)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng, requires_grad=True)

    ids = torch.tensor([[2, 1], [0, 2], [1, 0]])
    inv = ids.flatten().argsort().view(3, 2)
    x, g, w, p = tensor(3, 16), tensor(3, 16, 16), tensor(3, 16, 8), tensor(3, 2)
    work = ((x, g, w, p), ids, inv, tensor(3, 16))
    expected = reference.oracle(*work)[2:4]
    actual = probe.fp32(work, (g, w))
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_direction_vs_fifth():
    x = torch.eye(2).view(2, 1, 2)
    y = x.flip(0)
    rows = probe.metrics([2 * x, x, y, -x, x], [x, x, y, x, x])
    torch.testing.assert_close(
        rows, torch.tensor([[1.0, 1.0, 1.0, -1.0, 1.0, 0.0, -1.0, 2.0]] * 2)
    )


@pytest.mark.parametrize(
    "field",
    (
        "missing",
        "duplicate",
        "cosine",
        "fp",
        "clip",
        "state",
        "source",
        "seed",
        "ratio",
    ),
)
def test_guard(field):
    d = audit.load(probe.ROOT / "alignment8192.json")
    row = next(r for r in d["records"] if r[3] == "fp")
    if field == "missing":
        d["records"].pop()
    elif field == "duplicate":
        d["records"].append(row)
    elif field == "cosine":
        row[5][-1][6] = 1.1
    elif field == "fp":
        row[5][0][0] = 0.95
    elif field == "clip":
        row[4] = 0.0
    elif field == "state":
        d["replay"]["records"][-1]["grads"] = "x"
    elif field == "source":
        d["sources"]["extra"] = {}
    elif field == "seed":
        d["seed"] = 733
    elif field == "ratio":
        row[5][1][-1] = float("nan")
    with pytest.raises(AssertionError):
        audit.verify(d, 8192)


def test_tables(tmp_path):
    for p in probe.ROOT.glob("*.json.gz"):
        (tmp_path / p.name).symlink_to(p.resolve())
    rows = audit.report(tmp_path)
    assert len(rows) == 2 * 5 * 3 * (18 + 3 + 1)
    for r in rows:
        count = (
            32 if r["layer"] != "all" else (576 if r["projection"] == "all" else 192)
        )
        assert r["matrices"] == count
    assert (tmp_path / "summary.csv").read_bytes() == (
        probe.ROOT / "summary.csv"
    ).read_bytes()
