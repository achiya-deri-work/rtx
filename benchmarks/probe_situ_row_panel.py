"""H256 prototype. Full dynamic row-scaled weights, grouped scatter and down panels."""

import argparse
import json
from pathlib import Path

import torch

from rtx import experimental_situ_eden as eden
from rtx import experimental_situ_moe as moe

from .compare_situ_mx import candidate, capture, inputs, measure, oracle, screen, speed


def panelize(t, e, d, panel, block):
    # Group rows by output panel for the projection. Scales are stored by
    # 128-row MMA tile. Keep original order in the saved training operands.
    return (
        t.view(e, d // panel, panel // block, -1)
        .transpose(0, 1)
        .contiguous()
        .view_as(t)
    )


class _Row(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x,
        gu,
        down,
        panel,
        plan,
        grouped,
        first,
        ids,
        weights,
        inverse,
        dx_panel,
        reverse_x,
        scatter,
    ):
        e, d, _h = down.shape
        ctx.grouped = ctx.hidden = ctx.joint_peaks = True
        ctx.experts = e
        ctx.dx_panel = dx_panel
        ctx.reverse_x = reverse_x
        ctx.plan = plan
        gu, down = gu.flatten(0, 1), down.flatten(0, 1)
        r, ones, f = eden._peaks(
            x, gu, down, 0.5, torch.compiler.is_compiling(), e, False
        )
        rg, rd = ones.split((gu.shape[0], down.shape[0]))
        fx, fg, fz, fd = f.split(1)
        if scatter and not first:
            aq, sa, r, index = moe._scatter(x, fx, r, inverse, grouped)
        gq, gs = eden._prepare(gu, [fg, rg], "linear_gu_row", experts=e)
        wq, ws = eden._prepare(down, [fd, rd], "linear_down_row")
        if scatter and first:
            aq, sa, r, index = moe._scatter(x, fx, r, inverse, grouped)
        if not scatter:
            q, s = eden._prepare(x, [fx, r], "linear_input_row")
            aq, sa, r, index = moe._gather(q, s, r, ids, inverse)
        pre, z, sz = eden._product(
            aq,
            gq,
            sa,
            gs,
            f[:2],
            [r],
            "gate_" + plan.gate_path + "_row",
            plan.gate_warps,
            False,
            e,
        )
        if panel:
            b = panelize(wq, e, d, panel, 1)
            sb = panelize(ws, e, d, panel, 128)
            out = moe._panel_project(
                z, b, sz, sb, f[2:], ids, weights, inverse, panel, plan.down_k128, True
            )
        else:
            raw = eden._product(
                z, wq, sz, ws, f[2:], [], "plain", plan.gate_warps, plan.down_k128, e
            )[0]
            out = moe._reduce(raw, ids, weights, inverse, True)
        ctx.save_for_backward(
            r,
            pre,
            aq,
            sa,
            fx,
            gq,
            gs,
            fg,
            wq,
            ws,
            fd,
            z,
            sz,
            fz,
            ids,
            weights,
            inverse,
            None,
            index,
        )
        return out

    backward = staticmethod(eden._SiTU.backward)


def trial(row):
    shape = row["shape"]
    _e, c, k, d, h = shape
    assert k <= 8 and c % 128 == d % 256 == 0 and h == 256
    args, ids, inv, dy = inputs(shape)
    ref = oracle(args, ids, inv, dy)
    cfg = row["trials"]["nv"][row["selected"]["nv"]]["config"]
    s = moe.SiTUExpertSchedule(**cfg)
    plan = s.plan(rotation_size=16)
    fn, _ = candidate(
        "moe", "nv", dict(cfg, expert_width=h), 0, ids, inv, rotation_size=16
    )
    orig = capture(fn, args, dy)
    data = {"shape": shape, "config": cfg, "trials": {"original": screen(orig, ref)}}
    print(shape, "original", data["trials"]["original"][0], flush=True)
    best = 1e10
    winner = None
    for panel, first in ((0, True), (0, False), (384, True), (256, True), (128, True)):

        def op(x, g, w, v, panel=panel, first=first):
            return _Row.apply(
                x,
                g,
                w,
                panel,
                plan,
                True,
                first,
                ids,
                v,
                inv,
                s.dx_panel,
                s.reverse_x,
                True,
            )

        g = capture(op, args, dy)
        ms, err = screen(g, ref)
        label = f"panel{panel}_first{int(first)}"
        data["trials"][label] = [ms, err]
        print(shape, label, ms, flush=True)
        for seed in (711, 712, 713):
            torch.manual_seed(seed)
            with torch.no_grad():
                args[0].normal_()
                args[1].normal_(std=0.02)
                args[2].normal_(std=0.02)
                dy.normal_(std=0.01)
                ids.add_(1).remainder_(args[0].size(0))
                inv.copy_(inv.roll(1, 0))
            for graph in (orig, g):
                torch.manual_seed(seed)
                graph[0].replay()
                graph[1].replay()
                if graph is orig:
                    state = torch.cuda.get_rng_state()
                else:
                    assert torch.equal(state, torch.cuda.get_rng_state())
            for a, b in zip([orig[2], *orig[3]], [g[2], *g[3]], strict=True):
                torch.testing.assert_close(a, b, atol=0, rtol=0)
        if ms[0] < best:
            best = ms[0]
            winner = g
            data["winner"] = label
        ref = oracle(args, ids, inv, dy)
    mx, mxcfg = candidate("moe", "mx", {}, row["selected"]["mx"], ids, inv)
    assert (
        json.loads(json.dumps(mxcfg))
        == row["trials"]["mx"][row["selected"]["mx"]]["config"]
    )
    a = capture(mx, args, dy)
    data["mx"] = screen(a, ref)
    for name, control in (("vs_original", orig), ("vs_mx", a)):
        pair = measure({"mx": control, "nv": winner}, ("mx", "nv"), 12)
        ratios, sp = speed(pair["groups"])
        data[name] = {"ratios": ratios, "speedup": sp, **pair}
        print(shape, data["winner"], name, sp, flush=True)
    return data


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("indices", type=int, nargs="+")
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    archive = json.loads(Path("docs/nvfp4_goal/h256.json").read_text())
    if isinstance(archive, dict):
        archive = archive["rows"]
    runs = []
    with torch.cuda.stream(torch.cuda.Stream()):
        for index in a.indices:
            torch.compiler.reset()
            runs.append(trial(archive[index]))
            a.out.write_text(json.dumps(runs, allow_nan=False, indent=2) + "\n")
