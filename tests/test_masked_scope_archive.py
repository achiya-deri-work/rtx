"""Cross-check all bidirectional transport scope comparisons."""


def test_sample_scope_archive_and_control(tmp_path):
    from pathlib import Path

    from benchmarks.report_masked_scope import compare

    archive = Path(__file__).resolve().parents[1] / "docs/nvfp4_goal/masked_e32"
    actual = archive / "per_sample"
    for source in actual.glob("mlm*.json"):
        (tmp_path / source.name).symlink_to(source)
    compare(tmp_path, archive)
    for name in ("updates", "scores", "summary", "scope", "scope_summary"):
        assert (tmp_path / f"{name}.csv").read_bytes() == (
            actual / f"{name}.csv"
        ).read_bytes()
