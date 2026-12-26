"""Aggregate one-step SiTU dW controls using the matched step-loss audit."""

from . import report_tail_step_loss as report
from . import tail_situ_parts as parts


def run():
    rows = list(parts.validate())
    per, summary = report.summarize([{**r, "control": "nv"} for r in rows])
    report.write(parts.DEST / "seeds.csv", per)
    report.write(parts.DEST / "summary.csv", summary)
    print(len(rows), "paired updates")
    for r in summary:
        print(
            r["step"],
            r["case"],
            *[round(r[k] * 1e6, 1) for k in ("actual", "lo", "hi", "draw_sd")],
            r["lower"],
        )


if __name__ == "__main__":
    run()
