"""Build a standalone E128 dashboard from the paired measurement records."""

import argparse
import json
from pathlib import Path

from .report_masked_e128 import ROOT, report


def render(root):
    dashboard(
        root,
        report(root),
        model="E128",
        tokens="32K",
        architecture="Four D768 blocks · top four of 128 H128 experts · 64 samples",
        protocol="protocol.md",
    )


def dashboard(root, records, *, model, tokens, architecture, protocol):
    curves, timings, runs, summary = records
    data = json.dumps(
        [curves, timings, runs, summary], allow_nan=False, separators=(",", ":")
    )
    template = Path(__file__).with_suffix(".html").read_text()
    for key, value in (
        ("model", model),
        ("tokens", tokens),
        ("architecture", architecture),
        ("protocol", protocol),
    ):
        template = template.replace("{{" + key + "}}", value)
    (root / "index.html").write_text(template.replace("/*DATA*/", data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    render(parser.parse_args().root)
