"""Standalone drill-down into matched validation errors, regenerated from the report."""

from itertools import groupby
from math import ceil


def _plot(rows, limit):
    def point(r):
        return (32 + r["step"] * 0.18, 65 - 50 * r["delta_error_pp"] / limit)

    dots = "".join(
        f'<circle cx="{point(r)[0]:.1f}" cy="{point(r)[1]:.1f}" r="3"><title>'
        f"Update {r['step']:,} · {r['delta_error_pp']:+.3f} pp</title></circle>"
        for r in rows
    )
    line = " ".join(f"{point(r)[0]:.1f},{point(r)[1]:.1f}" for r in rows)
    return f'''<svg viewBox="0 0 610 149" role="img" aria-label="Change in masked error by update">
    <rect x="32" y="15" width="540" height="50" fill="#fdf1e8"/>
    <rect x="32" y="65" width="540" height="50" fill="#e6f5ef"/>
    <path d="M32 65H572" stroke="#415a6b" stroke-dasharray="3 4"/>
    <g font-size="12" text-anchor="middle" fill="#496078">
    <text x="15" y="20">+{limit:g}</text><text x="15" y="69">0</text><text x="15" y="115">−{limit:g}</text>
    <text x="32" y="136">0</text><text x="212" y="136">1,000</text>
    <text x="392" y="136">2,000</text><text x="572" y="136">3,000</text></g>
    <polyline points="{line}" fill="none" stroke="#1e507c" stroke-width="2"/>
    <g fill="#1e507c">{dots}</g></svg>'''


def _entry(r):
    return f"""<tr><td>{r["step"]:,}</td><td>{r["error_global_pct"]:.3f}%</td><td>{r["error_pools_pct"]:.3f}%</td>
    <td>{r["delta_error_pp"]:+.3f}</td><td>{r["loss_global"]:.5f}</td><td>{r["loss_pools"]:.5f}</td></tr>"""


def write_view(path, rows):
    limit = ceil(max(abs(r["delta_error_pp"]) for r in rows) * 10) / 10 or 0.1
    blocks = []
    for (e, fmt, opt), items in groupby(
        rows, lambda r: (r["experts"], r["format"], r["optimizer"])
    ):
        *short, last = items
        assert last["window"] == 128
        objective = "Muon + AdamW" if opt == "muon" else "AdamW"
        precision = "NVFP4" if fmt == "nv" else "MXFP8"
        blocks.append(f"""<article><h2>E{e} · {precision} · {objective}</h2>
        <b>{last["error_global_pct"]:.3f}% → {last["error_pools_pct"]:.3f}%</b>
        <p>{last["delta_error_pp"]:+.3f} pp on {last["targets"]:,} targets · {last["speed"]:.3f}× throughput</p>
        {_plot(short, limit)}
        <details><summary>Validation at each update</summary><table>
        <thead><tr><th>Step</th><th>Error G</th><th>Error P</th><th>Δ pp</th><th>Loss G</th><th>Loss P</th></tr></thead>
        <tbody>{"".join(map(_entry, short))}</tbody><tfoot>{_entry(last)}</tfoot>
        </table><p>Shaded final row uses the larger window.</p></details></article>""")
    path.write_text(
        """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Masked byte error · Global and four-pool routing</title>
<style>
body{background:#f3f6f8;color:#183049;max-width:1270px;margin:auto;padding:3vw;font:16px/1.5 system-ui;font-variant-numeric:tabular-nums}
h1,h2,p{margin:0 0 10px}h1{font-size:clamp(23px,3vw,34px)}h2{font-size:17px}b{font-size:23px}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,490px),1fr));gap:16px;margin:22px 0}
article{padding:20px;background:white;border:1px solid #d8e3eb;border-radius:12px;min-width:0}
svg{width:100%}details{overflow:auto}summary,a{color:#1e507c;cursor:pointer}
table{width:100%;text-align:right;font-size:14px;border-collapse:collapse}td,th{padding:5px;white-space:nowrap}
tfoot{background:#e8eff7}p{max-width:100ch;font-size:15px}
</style><h1>What changes when four pools balance independently?</h1>
<p>Global (G) → four pools (P) at 3,000 updates on the larger validation window. Throughput covers updates 1,001–3,000. Seed 741.</p>
<p>Lines show the change in masked byte error in percentage points on the regular window. Below zero favors four pools. Each point is a measured checkpoint. Lines only connect observations.</p>
<main>"""
        + "".join(blocks)
        + """</main><a href="history.csv">All checkpoints</a> · <a href="final.csv">Larger window</a> · <a href="../protocol.md">Protocol</a></html>"""
    )
