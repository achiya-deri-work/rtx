"""Summarize the Nsight Systems and Compute outputs from profile_fa4_sweep.sh."""
import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import sqlite3
from statistics import median

from score_fa4_release import useful_bf16_flops


def role(symbol):
    if "FlashAttentionForward" in symbol:
        return "forward"
    if "FlashAttentionBackwardDKDV" in symbol or "FlashAttentionBackwardDQ" in symbol:
        return "backward"
    return "helper"


def timelines(folder, metadata):
    with sqlite3.connect(folder / "trace.sqlite") as db:
        by_launch = defaultdict(list)
        for cid, start, end, name in db.execute("""
                SELECT correlationId, start, end, value FROM CUPTI_ACTIVITY_KIND_KERNEL
                JOIN StringIds ON id = demangledName ORDER BY start"""):
            by_launch[cid].append((start, end, name, role(name)))
        transfers = []
        tables = {r[0] for r in db.execute("SELECT name FROM sqlite_master")}
        for kind in ("MEMCPY", "MEMSET"):
            table = "CUPTI_ACTIVITY_KIND_" + kind
            if table not in tables:
                continue
            direction = "copyKind" if kind == "MEMCPY" else "NULL"
            for cid, start, end, size, code in db.execute(
                    f"SELECT correlationId,start,end,bytes,{direction} FROM {table}"):
                transfers.append(dict(kind=kind, code=code, bytes=size, correlation=cid))
                if cid not in by_launch:
                    raise ValueError(f"{folder}: unassigned {kind} activity")
                by_launch[cid].append((start, end, kind, "helper"))
    assert len(by_launch) == metadata["replays"], folder
    shares, kernels = [], defaultdict(list)
    expected = Counter(metadata["setup"]["training"]["cuda_kernel_symbols"])
    for actions in by_launch.values():
        observed = Counter(name for _, _, name, _ in actions if name not in ("MEMSET", "MEMCPY"))
        assert observed == expected, (folder, observed - expected, expected - observed)
        boundaries = sorted({t for start, end, _, _ in actions for t in (start, end)})
        span = boundaries[-1] - boundaries[0]
        durations = Counter()
        for left, right in zip(boundaries, boundaries[1:]):
            live = {r for start, end, _, r in actions if start <= left < end}
            # Attribute overlap to the main kernel. Count hidden helper time separately.
            if "forward" in live and "backward" in live:
                raise ValueError("forward overlaps its backward")
            if "helper" in live and len(live) > 1:
                durations["hidden_helper"] += right - left
            category = next((r for r in ("forward", "backward", "helper") if r in live), "gap")
            durations[category] += right - left
        shares.append({k: 100 * durations[k] / span for k in
                       ("forward", "backward", "helper", "gap", "hidden_helper")} | {"span_us": span / 1000})
        by_symbol = Counter()
        for start, end, name, _ in actions:
            by_symbol[name] += (end - start) / 1000
        for name, us in by_symbol.items():
            kernels[name].append(us)
    return dict(medians={k: median(s[k] for s in shares) for k in shares[0]},
                replays=shares, kernel_us={k: median(v) for k, v in kernels.items()},
                transfers=transfers, kernels_per_replay=expected.total())


METRICS = {
    "ns": "gpu__time_duration.sum",
    "cycles": "sm__cycles_elapsed.sum",
    "issued_ops": "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "tensor": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "dram": "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "read": "dram__bytes_op_read.sum",
    "write": "dram__bytes_op_write.sum",
    "l2_bytes": "lts__t_bytes.sum",
    "l2_hit": "lts__t_sector_hit_rate.pct",
    "l2": "lts__throughput.avg.pct_of_peak_sustained_elapsed",
    "occupancy": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "local_ld": "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
    "local_st": "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
    "regs": "launch__registers_per_thread",
    "waves": "launch__waves_per_multiprocessor",
}
STALLS = ("barrier", "long_scoreboard", "short_scoreboard", "math_pipe_throttle",
          "mio_throttle", "wait", "not_selected")
METRICS.update({s: f"smsp__warp_issue_stalled_{s}_per_warp_active.pct" for s in STALLS})
ADDITIVE = {"ns", "cycles", "issued_ops", "read", "write", "l2_bytes", "local_ld", "local_st"}


def counters(folder, meta):
    with (folder / "metrics.csv").open() as f:
        reader = csv.DictReader(f)
        next(reader)  # units
        nodes = []
        for row in reader:
            values = {k: float(row[v].replace(",", "")) for k, v in METRICS.items()}
            name = row["Kernel Name"]
            nodes.append(dict(name=name, role=role(name), grid=row["Grid Size"], **values))
    expected = Counter(meta["setup"]["training"]["cuda_kernel_symbols"])
    assert expected == Counter(n["name"] for n in nodes), folder
    groups = {}
    for category in ("forward", "backward", "helper"):
        selected = [x for x in nodes if x["role"] == category]
        if not selected:
            continue
        duration = sum(x["ns"] for x in selected)
        groups[category] = {k: sum(x[k] for x in selected) if k in ADDITIVE else
                            sum(x["ns"] * x[k] for x in selected) / duration for k in METRICS}
    for category in ("forward", "backward"):
        useful = useful_bf16_flops(meta["shape"], "forward")
        if category == "backward":
            useful = useful_bf16_flops(meta["shape"], "training") - useful
        groups[category]["issued_over_useful"] = groups[category]["issued_ops"] / useful
    return dict(groups=groups, nodes=nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = {}
    for folder in sorted(args.input.iterdir()):
        if not folder.is_dir():
            continue
        meta = json.loads((folder / "timeline.json").read_text())
        compute = json.loads((folder / "compute.json").read_text())
        assert all(meta[k] == compute[k] for k in ("case", "shape", "env", "uuid", "torch", "cuda"))
        assert meta["setup"]["inputs_sha256"] == compute["setup"]["inputs_sha256"]
        rows[folder.name] = dict(timeline=timelines(folder, meta), counters=counters(folder, compute),
                                 shape=meta["shape"], env=meta["env"], uuid=meta["uuid"], torch=meta["torch"],
                                 cuda=meta["cuda"], relative_l2=meta["setup"]["training"]["relative_l2"])
    args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
