"""Document boundaries and held-out masked-byte accounting."""

import numpy as np
import pytest
import torch

from benchmarks.train_packed_text import BOUND, Tables, boundaries, describe


def test_document_packing_uses_raw_delimiters_and_never_pads_tokens():
    raw = np.zeros(4096, dtype=np.uint16)
    raw[[0, 522, 2047, 2052]] = 256
    initial = raw.copy()
    fixed = boundaries(raw, 2048, "fixed")
    story = boundaries(raw, 2048, "story")
    np.testing.assert_array_equal(fixed, [[0, 512, 1024, 1536, 2048]] * 2)
    np.testing.assert_array_equal(
        story, [[0, 1, 523, 2048, 2048], [0, 5, 2048, 2048, 2048]]
    )
    np.testing.assert_array_equal(raw, initial)
    assert describe(story)["sequences"] == 5
    assert describe(story)["pairs"] == 1 + 522**2 + 1525**2 + 5**2 + 2043**2
    assert describe(fixed)["pairs"] == 4096 * 512
    assert story.dtype == np.int32
    np.testing.assert_array_equal(np.diff(story).sum(1), [2048, 2048])


def test_bad_packs_cannot_silently_drop_tokens():
    with pytest.raises(ValueError, match="Too many"):
        boundaries(np.full(1024, 256, dtype=np.uint16), 1024, "story")
    with pytest.raises(ValueError, match="bound"):
        boundaries(np.zeros(BOUND + 512, dtype=np.uint16), BOUND + 512, "story")
    with pytest.raises(ValueError, match="complete"):
        boundaries(np.zeros(1023, dtype=np.uint16), 1024, "fixed")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA table refresh")
def test_table_refresh_uses_local_positions_at_same_addresses():
    offsets = torch.tensor(
        [[0, 512, 1024, 1536, 2048], [0, 1, 523, 2048, 2048]],
        dtype=torch.int32,
        device="cuda",
    )
    tables = Tables(offsets[0])
    addresses = [t.data_ptr() for t in tables.args]
    for row in (0, 1, 0):
        cu = offsets[row]
        tables.set(cu)
        assert [t.data_ptr() for t in tables.args] == addresses
        pos = torch.cat([torch.arange(n, device="cuda") for n in cu.diff().tolist()])
        phase = pos.float()[:, None] * (
            10000.0 ** (-torch.arange(32, device="cuda").float() / 32)
        )
        torch.testing.assert_close(
            tables.args, (cu, phase.sin(), phase.cos()), rtol=0, atol=0
        )


def test_mass_is_ratio_of_sums_and_empty_slots_are_ignored():
    from types import SimpleNamespace

    from benchmarks.audit_packed_text import aggregate, retained_rows

    route = SimpleNamespace(
        inverse=torch.tensor([[0, 2], [1, 4], [3, 5]], dtype=torch.int32),
        expert_ids=torch.tensor([[0, 1], [0, 2], [1, 2]], dtype=torch.int32),
    )
    prob = torch.tensor([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2], [0.0, 0.6, 0.4]])
    rows = retained_rows(prob, route).numpy()
    summary = aggregate(rows, [1, 0, 2])
    assert summary["mass"] == pytest.approx((0.9 + 0.5 + 1) / (0.9 + 0.8 + 1))
    assert summary["mean"] == pytest.approx((1 + 0.5 / 0.8 + 1) / 3)
    assert summary["overlap"] == pytest.approx(5 / 6)
    assert summary["worst_seq"] == pytest.approx((0.5 / 0.8 + 1) / 2)
    assert summary["sequences"] == 2


def test_byte_metric_excludes_separator_without_changing_other_logits():
    from types import SimpleNamespace

    from benchmarks.train_packed_text import score_sums

    model = SimpleNamespace(
        norm=torch.nn.Identity(),
        embed=SimpleNamespace(weight=torch.eye(257, dtype=torch.bfloat16)),
    )
    hidden = model.embed.weight[[20, 1, 42, 2]]
    metrics = score_sums(
        model, hidden, torch.tensor([1, 3, 0]), torch.tensor([1, 256, 20])
    )
    assert metrics[[1, 3, 4]].tolist() == [2, 2, 2]
    # The 257-way softmax stays the same even when we exclude a label.
    base_loss = np.log(256 + np.e) - 1
    assert float(metrics[0]) == pytest.approx(base_loss * 3 + 1)
    assert float(metrics[2]) == pytest.approx(base_loss * 2)


def test_report_weights_time_by_tokens_and_compares_both_validation_layouts(tmp_path):
    import json

    from benchmarks.report_packed_text import build

    for train in ("fixed", "story"):
        d = tmp_path / train
        d.mkdir()
        (d / "manifest.json").write_text(
            json.dumps(
                {
                    "layout": train,
                    "batch_tokens": 512,
                    "steps": 7,
                    "train": {"pairs": 7 * 512**2},
                    "inputs": "same",
                }
            )
        )
        (d / "done.json").write_text("{}")
        (d / "plans.json").write_text('{"gram":{"winner":1}}')
        (d / "steps.csv").write_text(
            "step,tokens,loss,accuracy,norm,clip,seconds,repairs,pairs\n"
            + "".join(
                f"{i},{i * 512},0.3,0.9,2,0.5,{s},0,{512**2}\n"
                for i, s in enumerate([10] * 5 + [1, 3], 1)
            )
        )
        events = [
            {
                "event": "validation",
                "layout": layout,
                "tokens": step * 512,
                "step": step,
                "time": step + 1,
                "val_accuracy": 0.6,
                "val_loss": 0.8,
                "byte_loss": 0.79,
                "byte_accuracy": 0.65 if layout == "story" else 0.61,
            }
            for step in (0, 7)
            for layout in ("fixed", "story")
        ]
        (d / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    out = tmp_path / "report"
    build(tmp_path / "fixed", tmp_path / "story", out)
    report = json.loads((out / "results.json").read_text())
    assert report["same_schedule"]
    assert report["fixed"]["stats"]["tokens_per_second"] == 256
    assert report["fixed"]["stats"]["samples"] == 2
    assert report["story"]["latest"]["fixed_byte_accuracy"] == 0.61
    assert report["story"]["latest"]["story_byte_accuracy"] == 0.65
    path = tmp_path / "story" / "manifest.json"
    path.write_text(path.read_text().replace("same", "different"))
    with pytest.raises(AssertionError, match="inputs"):
        build(tmp_path / "fixed", tmp_path / "story", out)
