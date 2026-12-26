"""Reuse the audited five-window dashboard with explicit forward-only labels."""

from pathlib import Path
from unittest.mock import patch

from . import view_tail_precision as view


def build(root):
    text = view.HTML.replace(
        "Which layers benefit from NVFP4?",
        "Where does MXFP8 forward help NVFP4 training?",
    )
    text = text.replace(
        "The indicated precision applies in both directions.",
        "The mixed recipes change only the listed forward projections to MXFP8. Every other hidden linear and all mixed-recipe backward GEMMs stay in NVFP4. Both controls use their own precision throughout.",
    )
    text = text.replace("grouped Muon", "per-head QKV Muon")
    text = text.replace(
        "nv_proj:'NVFP4 projections'",
        "gate:'MX gate/up',vo:'MX V/O',both:'MX gate/up + V/O'",
    )
    text = text.replace("['QKV','O','SiTU','Loss'", "['Recipe','Loss'")
    start = text.index(" return [['pre','nv_proj','nv_qkv']")
    end = text.index("  (+r.late_native_loss)", start)
    text = text[:start] + " return [names[a]," + text[end:]
    text = text.replace(
        "function render(){",
        "el('arm').value='gate';el('reference').value='pre';function render(){",
    )
    with patch.object(view, "HTML", text):
        view.build(root)


if __name__ == "__main__":
    build(Path("docs/nvfp4_goal/tail/precision/mixed"))
