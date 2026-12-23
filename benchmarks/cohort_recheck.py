"""Screen mirrored interaction trials and replay shortlisted edits on fresh inputs."""

import argparse
import gc
import gzip
import json
import math
import os
import random
import sqlite3
import time
from copy import deepcopy
from pathlib import Path
from statistics import median

from .analyze_interactions import controlled, paired_finalists
from .reverse_ablation import ACCEPT_SPEEDUP, ROUTE, cube, fixture


def passes(gains):
    return len(gains) >= 2 and all(ACCEPT_SPEEDUP <= g < math.inf for g in gains)


def shortlist(db):
    db.row_factory = sqlite3.Row
    rows = []
    for r in db.execute("""SELECT c.*, r.model, r.device, r.spec, r.effort, r.source, r.fold, s.context
      FROM contrasts c JOIN runs r USING(run) JOIN searches s USING(run,session)
      WHERE c.valid AND r.fold='train' ORDER BY c.run,c.session"""):
        g = controlled(r)
        if not passes(g["passes"]):
            continue
        arms = json.loads(r["arms"])
        rows.append(
            (
                r,
                arms[0]["config_id"],
                arms[0]["config"],
                arms[-1]["config_id"],
                r["mutation"],
                dict(json.loads(r["edits"])),
                "contrast",
                g["passes"],
            )
        )
    for r in db.execute(
        """SELECT m.*, s.context,s.confirmation,r.source,r.spec
      FROM mutation_examples m JOIN searches s USING(run,session) JOIN runs r USING(run)
      WHERE m.strategy='grouped_mutation' AND m.fold='train' AND m.config_id=s.winner
      AND m.speedup>=? ORDER BY m.run,m.session,m.seq""",
        (ACCEPT_SPEEDUP,),
    ):
        g = paired_finalists(r)
        if passes(g):
            rows.append(
                (
                    r,
                    r["parent"],
                    json.loads(r["parent_config"]),
                    r["config_id"],
                    r["coordinate"],
                    json.loads(r["edits"]),
                    "grouped",
                    g,
                )
            )
    result = []
    for r, parent, base, winner, group, edits, origin, g in rows:
        ctx = json.loads(r["context"])
        # Only the logical workload and evaluator contract are needed on another host.
        ctx = {k: ctx[k] for k in ("workload", "tags")}
        result.append(
            {
                "session": r["session"],
                "model": r["model"],
                "family": r["family"],
                "source": r["source"],
                "effort": r["effort"],
                "spec": json.loads(r["spec"]),
                "device": r["device"],
                "parent": parent,
                "base": base,
                "winner": winner,
                "group": group,
                "edits": edits,
                "context": ctx,
                "method": "winner",
                "origin": origin,
                "screen": g,
            }
        )
    if len({c["model"] for c in result}) != len(result):
        raise ValueError("use distinct replay identifiers")
    return result


def six_hour_controls(db, cohort, cases):
    """Recreate held-out transfers and additional controls for the December 23 cohort."""
    from rtx.autotune.core import stable_id
    from rtx.autotune.mlp import active_schedule
    from rtx.mlp import MLP_CONFIG_REVISION, MXFP8MLPConfig

    by_id = {c["model"]: c for c in cases}
    controls = []
    for donor, target in (
        (268, 142),
        (268, 10),
        (372, 122),
        (372, 208),
        (372, 196),
        (372, 184),
        (268, 284),
        (268, 152),
    ):
        c = by_id[donor]
        (r,) = db.execute(
            """SELECT s.context,s.session,r.spec,r.effort,r.device,r.fold,t.config,s.winner
            FROM searches s JOIN runs r USING(run) JOIN trials t USING(run,session)
            WHERE r.model=? AND r.fold!='train' AND s.family=? AND t.config_id=s.winner
            AND t.eligible AND r.effort='thorough' AND r.source=?""",
            (target, c["family"], c["source"]),
        )
        ctx = json.loads(r["context"])
        if db.execute(
            """SELECT 1 FROM searches s JOIN runs r USING(run) WHERE r.fold='train'
                         AND s.family=? AND json_extract(s.context,'$.workload')=json_extract(?,'$.workload')""",
            (c["family"], r["context"]),
        ).fetchone():
            raise ValueError("target workload already seen")
        controls.append(
            dict(
                c,
                model=target,
                device=r["device"],
                spec=json.loads(r["spec"]),
                effort=r["effort"],
                session=r["session"],
                context={k: ctx[k] for k in ("tags", "workload")},
                local_winner=r["winner"],
                anchor=json.loads(r["config"]),
                donor=donor,
                fold=r["fold"],
                origin="transfer",
            )
        )

    for target, effort in ((372, "extensive"), (184, "thorough")):
        parent = (
            by_id[372]
            if target == 372
            else next(c for c in controls if c["model"] == target)
        )
        with gzip.open(cohort / parent["device"] / f"m{target}-{effort}.json.gz") as f:
            (w,) = [
                w for w in json.load(f)["winners"] if w["family"] == parent["family"]
            ]
        case = dict(
            parent,
            model=1000 + target,
            donor=372,
            origin="alternative",
            anchor=w["config"],
            local_winner=w["metadata"]["tuning_evidence"]["winner_decision"][
                "config_id"
            ],
        )
        if target != 372:
            case["target"] = target
        controls.append(case)

    # Donor 268 does not produce distinct legal endpoints on 142 or 152.
    # Apply its edits on the held-out schedule as a separate diagnostic.
    for target in (142, 152):
        c = next(c for c in controls if c["model"] == target)
        full = deepcopy(c["anchor"])
        full["gate_prequant"]["quant"].update(
            c["edits"]["cooperative_quant.vector"],
            num_warps=c["edits"]["cooperative_quant.warps"],
        )
        cfg = MXFP8MLPConfig.from_dict(dict(full, revision=MLP_CONFIG_REVISION))
        controls.append(
            dict(
                c,
                model=1000 + target,
                target=target,
                origin="rebase",
                base=c["anchor"],
                parent=c["local_winner"],
                winner=stable_id(active_schedule(cfg, "mxfp8", "train", "mxfp8")),
            )
        )
    return controls


def replay(c, root, board):
    import torch

    from rtx.autotune.outcomes import raise_if_fatal_device_context_error

    from . import tuning_regression as panel

    env = panel.metadata()
    if env["source"] != c["source"] or board.split("-")[0] not in env["gpu"]:
        raise RuntimeError("GPU or source mismatch")
    log = {
        "case": c,
        "board": board,
        "env": env,
        "before": panel.observe(),
        "blocks": [],
    }
    n = 0
    with torch.cuda.stream(torch.cuda.Stream()):
        for j in range(16):
            seed = 632915 + j
            a = fixture(c, root / "cache", seed)
            plan, configs = cube(a, c)
            if j == 0:
                log["plan"] = plan
            elif plan != log["plan"]:
                raise RuntimeError("changed replay controls")
            control = plan["ids"][0]
            order = list(configs)
            random.Random(seed).shuffle(order)
            block = {"seed": seed, "records": []}
            log["blocks"].append(block)
            if c["family"] == ROUTE:
                ev = a.evaluator.__self__
                block["changes"] = {
                    k: ev.assignment_changes(configs[control], v)
                    for k, v in configs.items()
                    if k != control
                }
            for k in order + order[::-1]:
                t = time.monotonic()
                o = a.evaluate(configs[k])
                raise_if_fatal_device_context_error(o.error)
                block["records"].append(
                    {
                        "cid": k,
                        "eligible": o.timing_eligible,
                        "elapsed": time.monotonic() - t,
                        "outcome": o.as_dict(),
                    }
                )
                if not o.successful:
                    log["invalid"] = o.status
                    break
            if c["family"] == ROUTE:
                ev.close()
                del ev
            # Release the previous seed's evaluator and CUDA graphs outside
            # measurement and capture before allocating the next fixture.
            del a, configs
            gc.collect()
            if "invalid" in log:
                break
            n += all(r["eligible"] for r in block["records"])
            print(c["model"], j, n, flush=True)
            if n >= 12:
                break
    log["after"] = panel.observe()
    return log


def block_ratio(plan, block):
    ids = plan["ids"]
    order = [r["cid"] for r in block["records"]]
    n = len(plan["configs"])
    if (
        len(order) != 2 * n
        or order != order[::-1]
        or set(order[:n]) != set(plan["configs"])
    ):
        raise ValueError("incomplete mirrored block")

    def measured(row):
        o = row["outcome"]
        t = o["median_ms"]
        if not row["eligible"] or o["status"] != "ok" or not t or not 0 < t < math.inf:
            return False
        m = o.get("metadata", {})
        return (
            not m.get("screen_only")
            and m.get("sampling", {}).get("collection", {}).get("stationary")
            is not False
        )

    if not all(measured(r) for r in block["records"]):
        return None
    times = {
        k: median(r["outcome"]["median_ms"] for r in block["records"] if r["cid"] == k)
        for k in plan["configs"]
    }
    full = ids[-1]
    alt = min((v, k) for k, v in times.items() if k != full)
    return {
        "parent": times[ids[0]] / times[full],
        "best": alt[0] / times[full],
        "control": alt[1],
        "ms": times,
        "changes": sum(block.get("changes", {}).get(full, [])),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--db", type=Path)
    p.add_argument("--six-hour-controls", action="store_true")
    p.add_argument("--board")
    p.add_argument("--model", type=int)
    args = p.parse_args()
    path = args.root / "cases.json"
    if args.db:
        with sqlite3.connect(args.db.resolve().as_uri() + "?mode=ro", uri=True) as db:
            cases = shortlist(db)
            if args.six_hour_controls:
                cases += six_hour_controls(db, args.db.parent, cases)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cases, indent=2))
        for c in cases:
            print(c["device"], c["model"], c["group"])
        return
    if args.six_hour_controls or args.board is None or args.model is None:
        p.error("provide --db to prepare cases or both --board and --model to replay")
    (c,) = [c for c in json.loads(path.read_text()) if c["model"] == args.model]
    dest = args.root / args.board
    dest.mkdir(exist_ok=True, parents=True)
    out = dest / f"{args.model}.json.gz"
    if out.exists():
        raise FileExistsError(out)
    data = replay(c, dest, args.board)
    tmp = out.with_suffix(".partial")
    with gzip.open(tmp, "wt") as f:
        json.dump(data, f, allow_nan=False)
    os.replace(tmp, out)


if __name__ == "__main__":
    main()
