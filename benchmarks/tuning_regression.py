"""Compare tuning budgets on a reproducible panel of compiled RTX training blocks."""

import argparse
import hashlib
import itertools
import json
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from . import model_autotune as suite

EFFORTS = ("quick", "balanced", "thorough")
ARMS = ("off", *EFFORTS)
DEVICES = ("5090-0", "5090-1", "5070-laptop", "5060-laptop")
TARGETS = {"quick": 0.95, "balanced": 0.98, "thorough": 0.98}
SCHEMA = 1
ROOT = Path(__file__).resolve().parents[1]


def panel(rotation):
    """Ten fixed token counts, an equal-work pack contrast, two rotating holdouts."""
    if type(rotation) is not int or rotation < 0:
        raise ValueError("rotation must be a nonnegative integer")
    result = dict(suite.MODELS)
    lengths = {
        "dense512": (1024,) * 4,
        "dense1024": (1024,) * 4,
        "moe512": (256, 576, 1024, 1600, 256, 384) * 2,
        "moe768": (512,) * 30,
        "moe1b": (512,) * 25,
    }
    for name, pack in lengths.items():
        result[name + "-alt"] = replace(result[name], lengths=pack)
    # Same total tokens as moe512 with a different number and skew of images.
    result["moe512-skew"] = replace(
        result["moe512"], lengths=(64, 144, 256, 576, 1024, 1444, 324, 144, 120)
    )
    for names in (("dense512", "dense1024"), ("moe512", "moe768", "moe1b")):
        name = names[rotation % len(names)]
        # Twelve rotations before repeating a pack. The sparse dimensions
        # keep 32-row capacity alignment without inflating the laptop workload.
        spec = result[name]
        visit = (rotation % 12) // len(names)
        if name in ("dense512", "moe512"):
            count = (6 if name == "dense512" else 3) + visit
            pack = (256, 576, 1216 + 256 * visit) + (512,) * (count - 3)
        elif name == "dense1024":
            pack = (640 + 128 * visit,) * 5
        elif name == "moe768":
            pack = (640 + 128 * visit,) * 15
        else:
            pack = (576 + 96 * visit,) * 25
        result[f"{name}-rotate{rotation}"] = replace(spec, lengths=pack)
    return result


def source_id():
    digest = hashlib.sha256()
    for p in sorted((ROOT / "rtx").rglob("*.py")) + [Path(suite.__file__)]:
        digest.update(str(p.relative_to(ROOT)).encode())
        digest.update(p.read_bytes())
    return digest.hexdigest()


def write(path, payload):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def metadata():
    import cutlass
    import triton

    props = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select exactly one GPU with CUDA_VISIBLE_DEVICES")
    return {
        "gpu": props.name,
        "uuid": str(props.uuid),
        "vram_bytes": props.total_memory,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "triton": triton.__version__,
        "cutlass": cutlass.__version__,
        "source": source_id(),
    }


def observe():
    dev = os.environ["CUDA_VISIBLE_DEVICES"]
    query = "memory.free,power.draw,clocks.sm,temperature.gpu,utilization.gpu,driver_version"
    data = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            dev,
            "--query-gpu=" + query,
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    jobs = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            dev,
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    if any(pid.strip() != str(os.getpid()) for pid in jobs if pid.strip()):
        raise RuntimeError("competing GPU process detected, retry in an idle window")
    return dict(zip(query.split(","), map(str.strip, data.split(",")), strict=True))


def shared_winner(source):
    from rtx.autotune.core import stable_id

    paths = list((source / "runtime_winners" / "mxfp8_recompute_mlp").glob("*/*.json"))
    if len(paths) != 1:
        raise ValueError("expected one shared MLP winner")
    path = paths[0]
    winner = json.loads(path.read_text())
    if winner["family"] != "mxfp8_recompute_mlp" or stable_id(winner["config"]) != winner["config_id"]:
        raise ValueError("invalid shared MLP identity")
    return path, winner


def seed_shared_control(case, spec, root, env, cache):
    """Carry only the deployed shared MLP into a deeper qualification."""
    if not spec.experts or not spec.shared:
        raise ValueError("shared control requires MoE with a shared expert")
    quick = cold_record(case, spec, root, "quick", env)
    source = root / "quick" / quick.get("cache", "cache")
    path, winner = shared_winner(source)
    dest = cache / path.relative_to(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    write(dest, winner)
    return winner


def check_control(control, winner):
    meta = winner["metadata"]
    if meta["tuning_evidence"]["session_id"] == control["metadata"]["tuning_evidence"]["session_id"]:
        raise ValueError("shared MLP reused Quick without a deeper search")
    if winner["config_id"] != control["config_id"]:
        decision = meta["deployment_decision"].get("deployment_qualification", {})
        if not decision.get("promoted") or decision.get("incumbent") != control["config"]:
            raise ValueError("shared challenger was not qualified against Quick")


def cold(case, spec, root, effort, *, shared_control=False):
    dest = root / effort
    before = observe()
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "cold.json").exists():
        raise FileExistsError(f"already measured {dest}")
    # An interrupted attempt may already have written winners. Keep that
    # evidence and never bill a retry against its partially warm cache.
    cache = Path(tempfile.mkdtemp(prefix="cache-", dir=dest))
    os.environ["RTX_AUTOTUNE_CACHE_DIR"] = str(cache)
    env = metadata()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    policy = suite.effort(effort)
    if shared_control:
        if effort == "quick":
            raise ValueError("Quick cannot refine itself")
        control = seed_shared_control(case, spec, root, env, cache)
        policy = replace(policy, cache_behavior="refine")
    with torch.cuda.stream(torch.cuda.Stream()):
        *_, plan = suite.prepare(spec, cache, "mxfp8", policy)
        torch.cuda.synchronize()
    seconds = time.monotonic() - start
    row = {
        "schema": SCHEMA,
        "case": case,
        "spec": asdict(spec),
        "effort": effort,
        "cache": cache.name,
        "env": env,
        "before": before,
        "after": observe(),
        "cold_seconds": seconds,
        "plan": plan.index,
        "cold_peak_bytes": torch.cuda.max_memory_allocated(),
    }
    if shared_control:
        check_control(control, shared_winner(cache)[1])
        row["shared_quick_control"] = control["config_id"]
    write(dest / "cold.json", row)
    print(case, effort, "cold", round(seconds, 2), flush=True)


def worker():
    _, action, root, case, rotation, option = sys.argv[1:]
    root = Path(root)
    spec = panel(int(rotation))[case]
    if action in ("cold", "refine-shared"):
        cold(case, spec, root, option, shared_control=action == "refine-shared")
    elif action == "confirm":
        confirm(case, spec, root, option)
    elif action == "verify":
        verify(case, spec, root, float(option))
    else:
        raise ValueError(action)


def cold_record(case, spec, root, effort, env):
    row = json.loads((root / effort / "cold.json").read_text())
    expected = {
        "case": case,
        "schema": SCHEMA,
        "spec": json.loads(json.dumps(asdict(spec))),
        "effort": effort,
        "env": env,
    }
    for key, value in expected.items():
        if row.get(key) != value:
            raise ValueError(f"stale {case}/{effort} {key}, use a new run directory")
    cache = row.get("cache", "cache")
    if (
        not isinstance(cache, str)
        or Path(cache).name != cache
        or not cache.startswith("cache")
    ):
        raise ValueError("invalid cold cache path")
    return row


def profile(block, x, tables, dy):
    from torch._dynamo.utils import compilation_time_metrics

    def counters():
        return {k: sum(v) for k, v in compilation_time_metrics.items()}

    before = counters()
    memory = {}
    start = time.monotonic()
    graph, values, step = suite.capture(block, x, tables, dy, True, memory)
    compile_times = {
        k: v - before.get(k, 0.0)
        for k, v in counters().items()
        if v > before.get(k, 0.0)
    }
    # Top-level forward compilation includes the AOT trace. The lazy backward
    # compilation is billed separately. Nested compiler events overlap.
    seconds = sum(
        compile_times.get(key, 0.0)
        for key in ("_compile.compile_inner", "compile_fx.<locals>.bw_compiler")
    )
    return (
        graph,
        values,
        step,
        {
            "memory": memory,
            "setup_s": time.monotonic() - start,
            "compile_s": seconds,
            "compiler_events_s": compile_times,
        },
    )


def evaluate_timing(a, b, repeats, gap):
    groups = []
    for order in ("ABBABAAB", "BAABABBA", "BAABABBA", "ABBABAAB"):
        if groups:
            time.sleep(gap)
        before = observe()
        for _ in range(5):
            a.replay()
            b.replay()
        events = [torch.cuda.Event(enable_timing=True) for _ in range(9)]
        events[0].record()
        for j, arm in enumerate(order, 1):
            graph = a if arm == "A" else b
            for _ in range(repeats):
                graph.replay()
            events[j].record()
        events[-1].synchronize()
        samples = [
            left.elapsed_time(right) / repeats
            for left, right in itertools.pairwise(events)
        ]
        groups.append(
            {"order": order, "ms": samples, "before": before, "after": observe()}
        )
    return suite.summarize(groups, gap, repeats)


def verify(case, spec, root, gap):
    env = metadata()
    before = observe()
    cold_data = {e: cold_record(case, spec, root, e, env) for e in EFFORTS}
    with torch.cuda.stream(torch.cuda.Stream()):
        # Pin one stream of inputs for all arms, independent of any search RNG.
        torch.manual_seed(810)
        fixed = suite.Block(
            spec, mode="off", cache=root, policy=None, backend="mxfp8", device="cuda"
        )
        x = torch.randn(
            spec.tokens,
            spec.width,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        tables = suite.inputs(spec, "cuda")
        dy = torch.randn_like(x)
        graphs = {}
        owners = []
        results = {}
        gen = torch.Generator(device="cuda").manual_seed(811)
        alternate = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
        grad = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
        initial = x.detach().clone()
        upstream = dy.clone()
        for name in ARMS:
            result = {}
            if name == "off":
                block = fixed
            else:
                start = time.monotonic()
                (block, *_, plan), winners = suite.warm(
                    spec,
                    root / name / cold_data[name].get("cache", "cache"),
                    "mxfp8",
                    suite.effort(name),
                )
                result["reload_s"] = time.monotonic() - start
                if plan.index != cold_data[name]["plan"]:
                    raise RuntimeError("attention plan changed on reload")
                result["winners"] = winners
                result["cold"] = cold_data[name]
                block.load_state_dict(fixed.state_dict())
            with torch.no_grad():
                x.copy_(initial)
                dy.copy_(upstream)
            graph, values, step, stats = profile(block, x, tables, dy)
            result.update(stats)
            if name == "off":
                reference = tuple(v.detach().clone() for v in values)
            result["relative_l2"] = suite.compare(reference, values)
            with torch.no_grad():
                x.copy_(alternate)
                dy.copy_(grad)
            expected = step()
            graph.replay()
            result["replay"] = suite.compare(expected, values)
            if name == "off":
                changed = tuple(v.detach().clone() for v in values)
            result["changed_relative_l2"] = suite.compare(changed, values)
            if (
                max(
                    *result["replay"],
                    *result["relative_l2"],
                    *result["changed_relative_l2"],
                )
                > 0.01
            ):
                raise RuntimeError(
                    f"{case}/{name} failed numerical gate: {result['relative_l2']}, {result['replay']}, {result['changed_relative_l2']}"
                )
            # Keep input weights, bound runtime resources and graph outputs alive through the final replay.
            owners.append((block, values, step))
            graphs[name] = graph
            results[name] = result
            print(
                case,
                name,
                "compiled",
                result["compile_s"],
                "errors",
                result["changed_relative_l2"],
                flush=True,
            )
            del expected, step
        # Capture and checks are complete before timing any pair. Each effort
        # has its own adjacent off measurements to account for clock drift.
        for name in EFFORTS:
            timing = evaluate_timing(
                graphs["off"], graphs[name], 6 if spec.tokens <= 8192 else 2, gap
            )
            results[name]["timing"] = timing
            print(case, name, "speedup", timing["speedup"], flush=True)
    row = {
        "schema": SCHEMA,
        "env": env,
        "case": case,
        "spec": asdict(spec),
        "tokens": spec.tokens,
        "before": before,
        "after": observe(),
        "arms": results,
        "gap_s": gap,
    }
    write(root / "verified.json", row)


def checked_timing(timing, gap):
    if timing["gap"] != gap or not math.isfinite(gap) or gap < 0:
        raise ValueError("inconsistent gap")
    groups = timing["groups"]
    if [g["order"] for g in groups] != [
        "ABBABAAB",
        "BAABABBA",
        "BAABABBA",
        "ABBABAAB",
    ]:
        raise ValueError("unbalanced paired groups")
    if any(
        len(g["ms"]) != 8 or not all(0 < t < math.inf for t in g["ms"]) for g in groups
    ):
        raise ValueError("invalid event timings")
    return suite.summarize(groups, timing["gap"], timing["repeats"])


def score(row):
    """Compare time per useful token after normalizing by the adjacent off arm."""
    if row["schema"] != SCHEMA or set(row["arms"]) != set(ARMS):
        raise ValueError("incomplete or unknown result")
    arms = row["arms"]
    times = {}
    off = []
    for name in EFFORTS:
        timing = arms[name]["timing"]
        times[name] = checked_timing(timing, row["gap_s"])
        off.append(times[name]["reference_ms"])
    relative = {"off": 1.0, **{name: 1 / times[name]["speedup"] for name in EFFORTS}}
    best = min(relative, key=relative.get)
    metrics = {}
    for arm, data in arms.items():
        ms = statistics.median(off) if arm == "off" else times[arm]["tuned_ms"]
        ratios = [1.0] * 4 if arm == "off" else times[arm]["ratios"]
        flags = []
        if max(ratios) - min(ratios) > 0.02:
            flags.append("spread")
        if min(ratios) < 1 < max(ratios):
            flags.append("mixed")
        if min(ratios) > 1.02:
            flags.append("regression")
        if arm in TARGETS and relative[best] / relative[arm] < TARGETS[arm]:
            # Require separation even between the fastest group of this arm
            # and the slowest group of the empirical best, relative to off.
            other = [1.0] * 4 if best == "off" else times[best]["ratios"]
            flags.append(
                "budget miss" if max(other) / min(ratios) < TARGETS[arm] else "review"
            )
        if any(
            w["confirmation"] == "deadline" for w in data.get("winners", {}).values()
        ):
            flags.append("deadline")
        errors = (*data["relative_l2"], *data["changed_relative_l2"], *data["replay"])
        if len(errors) != 9 or not all(0 <= e <= 0.01 for e in errors):
            raise ValueError("invalid numerical comparison")
        metrics[arm] = {
            "speedup": 1 / relative[arm],
            "ratios": ratios,
            "latency_ms": ms,
            "tokens_per_s": 1000 * row["tokens"] / ms,
            "gap_pct": 100 * (relative[arm] / relative[best] - 1),
            "cold_s": data.get("cold", {}).get("cold_seconds"),
            "compile_s": data["compile_s"],
            "setup_s": data["setup_s"],
            "step_peak_bytes": data["memory"]["step_peak_bytes"],
            "max_relative_l2": max(errors),
            "flags": flags,
        }
    result = {"best": best, "metrics": metrics}
    controls = {name: entry["cold"]["shared_quick_control"] for name, entry in arms.items()
                if "shared_quick_control" in entry.get("cold", {})}
    if controls:
        quick = arms["quick"]["winners"]["mxfp8_recompute_mlp"]["id"]
        if controls != {"balanced": quick, "thorough": quick}:
            raise ValueError("missing or mismatched Quick control")
        result["shared_quick_control"] = quick
    return result


def confirm(case, spec, root, arm):
    """Retest only a separated budget miss directly against the fastest arm."""
    record = (root / "verified.json").read_bytes()
    row = json.loads(record)
    best = score(row)["best"]
    env = metadata()
    if env != row["env"] or best == "off" or arm == best:
        raise ValueError("incompatible confirmation")
    observe()
    with torch.cuda.stream(torch.cuda.Stream()):
        blocks = []
        for name in (best, arm):
            cold_data = cold_record(case, spec, root, name, env)
            result, winners = suite.warm(
                spec,
                root / name / cold_data.get("cache", "cache"),
                "mxfp8",
                suite.effort(name),
            )
            if winners != row["arms"][name]["winners"]:
                raise RuntimeError("winner changed since the original comparison")
            blocks.append(result)
        a, x, tables, dy, _ = blocks[0]
        b = blocks[1][0]
        b.load_state_dict(a.state_dict())
        left, ref, _step_a = suite.capture(a, x, tables, dy, True)
        right, other, _step_b = suite.capture(b, x, tables, dy, True)
        errors = [suite.compare(ref, other)]
        with torch.no_grad():
            gen = torch.Generator(device="cuda").manual_seed(811)
            x.normal_(generator=gen)
            dy.normal_(generator=gen)
        left.replay()
        right.replay()
        errors.append(suite.compare(ref, other))
        if max(map(max, errors)) > 0.01:
            raise RuntimeError(f"confirmation failed numerical gate: {errors}")
        timing = evaluate_timing(left, right, 8, row["gap_s"])
    write(
        root / f"confirm-{arm}.json",
        {
            "record": hashlib.sha256(record).hexdigest(),
            "best": best,
            "arm": arm,
            "timing": timing,
            "errors": errors,
        },
    )


def apply_confirmation(path, result):
    for arm, data in result["metrics"].items():
        file = path.parent / f"confirm-{arm}.json"
        if "budget miss" not in data["flags"] or not file.is_file():
            continue
        confirmation = json.loads(file.read_text())
        if (
            confirmation["record"] != hashlib.sha256(path.read_bytes()).hexdigest()
            or confirmation["best"] != result["best"]
            or confirmation["arm"] != arm
        ):
            raise ValueError("stale confirmation")
        timing = confirmation["timing"]
        if (
            timing["gap"] != result["gap_s"]
            or len(confirmation["errors"]) != 2
            or any(
                len(v) != 3 or not all(0 <= e <= 0.01 for e in v)
                for v in confirmation["errors"]
            )
        ):
            raise ValueError("invalid confirmation")
        direct = checked_timing(timing, result["gap_s"])
        data["direct_gap_pct"] = 100 * (statistics.median(direct["ratios"]) - 1)
        if min(direct["ratios"]) <= 1 / TARGETS[arm]:
            data["flags"].remove("budget miss")
            data["flags"].append("review")
        else:
            data["flags"].append("confirmed")


def run_case(root, case, rotation, gap, env, *, shared_control=False):
    base = root / case
    base.mkdir(parents=True, exist_ok=True)
    spec = panel(rotation)[case]
    for name in EFFORTS:
        refine = shared_control and name != "quick" and spec.experts and spec.shared
        if (base / name / "cold.json").exists():
            record = cold_record(case, spec, base, name, env)
            if bool(refine) != ("shared_quick_control" in record):
                raise ValueError("shared Quick control changed, use a new directory")
        else:
            launch("refine-shared" if refine else "cold", base, case, rotation, name)
    target = base / "verified.json"
    if not target.exists():
        launch("verify", base, case, rotation, gap)
    row = json.loads(target.read_text())
    if (
        row["env"] != env
        or row["gap_s"] != gap
        or row["case"] != case
        or row["spec"] != json.loads(json.dumps(asdict(spec)))
    ):
        raise ValueError("mismatched verification record, use a new directory")
    result = score(row)
    if result["best"] != "off":
        for arm, metric in result["metrics"].items():
            if (
                "budget miss" in metric["flags"]
                and not (base / f"confirm-{arm}.json").exists()
            ):
                launch("confirm", base, case, rotation, arm)
    return result


def launch(phase, base, case, rotation, option):
    cache = base / option / "cache" if phase in ("cold", "refine-shared") else base / "runtime"
    env = {
        **os.environ,
        "RTX_AUTOTUNE_CACHE_DIR": str(cache),
        "TORCHINDUCTOR_CACHE_DIR": str(base / "inductor"),
    }
    cmd = [
        sys.executable,
        "-m",
        "benchmarks.tuning_regression",
        "--worker",
        phase,
        str(base),
        case,
        str(rotation),
        str(option),
    ]
    log = base / f"{phase}-{option}.log"
    print("running", case, phase, option, log, flush=True)
    with log.open("a") as stream:
        subprocess.run(
            cmd, check=True, env=env, stdout=stream, stderr=subprocess.STDOUT
        )


def compare_baseline(previous, label, key, env, result):
    """Screen same-device changes relative to off across code revisions."""
    if previous is None or key not in previous["rows"]:
        return
    old = previous["rows"][key]
    device = previous["devices"][label]
    if (
        previous["schema"] != SCHEMA
        or old["spec"] != result["spec"]
        or old["gap_s"] != result["gap_s"]
        or any(env[k] != device[k] for k in env if k != "source")
    ):
        raise ValueError(f"incompatible historical result for {key}")
    for name in EFFORTS:
        current = result["metrics"][name]
        control = old["metrics"][name]
        current["historical_slowdown_pct"] = 100 * (
            control["speedup"] / current["speedup"] - 1
        )
        if min(current["ratios"]) > 1.02 * max(control["ratios"]):
            current["flags"].append("historical regression")


def report(root, rotation, previous=None):
    rows = {}
    sources = set()
    pending = {}
    devices = {}
    seen = {}
    for label in DEVICES:
        pending[label] = []
        for case, spec in panel(rotation).items():
            path = root / label / case / "verified.json"
            if not path.exists():
                pending[label].append(case)
                continue
            row = json.loads(path.read_text())
            if (
                row["case"] != case
                or row["spec"] != json.loads(json.dumps(asdict(spec)))
                or row["tokens"] != spec.tokens
            ):
                raise ValueError(f"workload mismatch in {path}")
            env = row["env"]
            if label != seen.setdefault(
                env["uuid"], label
            ) or env != devices.setdefault(label, env):
                raise ValueError("duplicate device or mixed device/software provenance")
            check_device(label, env["gpu"])
            sources.add(env["source"])
            if len(sources) > 1:
                raise ValueError("mixed RTX sources in one campaign")
            rows[f"{label}/{case}"] = {
                **score(row),
                "spec": row["spec"],
                "gap_s": row["gap_s"],
            }
            apply_confirmation(path, rows[f"{label}/{case}"])
            compare_baseline(
                previous, label, f"{label}/{case}", env, rows[f"{label}/{case}"]
            )
    summary = {
        "schema": SCHEMA,
        "targets": TARGETS,
        "rotation": rotation,
        "devices": devices,
        "pending": pending,
        "rows": rows,
    }
    write(root / "scorecard.json", summary)
    lines = [
        "# RTX tuning quality",
        "",
        f"Rotation {rotation}. {len(rows)} of {len(DEVICES) * len(panel(rotation))} device and workload pairs measured.",
        "",
        "| GPU / case | Effort | Cold s | Compile s | Peak MiB | k tokens/s | vs off | Gap to best | Direct gap | Flags |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for key, row in rows.items():
        for name, d in row["metrics"].items():
            direct = f"{d['direct_gap_pct']:.2f}%" if "direct_gap_pct" in d else "—"
            cold = "—" if name == "off" else f"{d['cold_s']:.1f}"
            lines.append(
                f"| {key} | {name} | {cold} | {d['compile_s']:.2f} | {d['step_peak_bytes'] / 2**20:.1f} | {d['tokens_per_s'] / 1e3:.1f} | {d['speedup']:.3f}× | {d['gap_pct']:.2f}% | {direct} | {', '.join(d['flags'])} |"
            )
    lines.extend(["", "## Unmeasured", ""])
    lines.extend(
        f"- {label} — {', '.join(missing)}"
        for label, missing in pending.items()
        if missing
    )
    path = root / "scorecard.md"
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text("\n".join(lines) + "\n")
    temp.replace(path)
    print("\n".join(lines[: 7 + 4 * len(rows)]))
    return summary


def check_device(label, gpu):
    if label.split("-")[0] not in gpu or ("laptop" in label) != (
        "laptop" in gpu.lower()
    ):
        raise ValueError(f"expected {label}, found {gpu}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--device", choices=DEVICES)
    parser.add_argument("--rotation", type=int, default=0)
    parser.add_argument("--cases", nargs="+", default=["all"])
    parser.add_argument("--gap", type=float, default=4.0)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--quick-shared-control", action="store_true",
                        help="Qualify deeper shared MLP searches against the Quick winner")
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Prior scorecard.json from the same hardware and software",
    )
    parser.add_argument(
        "--gate",
        action="store_true",
        help="Fail on missing requested cases or consistent slowdowns against off or the tuning budget targets",
    )
    args = parser.parse_args()
    if args.rotation < 0 or not math.isfinite(args.gap) or args.gap < 0:
        parser.error("rotation and gap must be nonnegative")
    available = panel(args.rotation)
    cases = list(available) if args.cases == ["all"] else args.cases
    if set(cases) - available.keys():
        parser.error(f"choose cases from {list(available)}")
    root = args.root.resolve()
    if not args.report_only:
        if not args.device or not os.getenv("CUDA_VISIBLE_DEVICES"):
            parser.error("select one CUDA_VISIBLE_DEVICES and provide --device")
        # A parent CUDA context looks like a competing job to each child.
        info = subprocess.check_output(
            [
                sys.executable,
                "-c",
                "import json; from benchmarks.tuning_regression import metadata; print(json.dumps(metadata()))",
            ],
            text=True,
        )
        env = json.loads(info)
        check_device(args.device, env["gpu"])
        for case in cases:
            run_case(root / args.device, case, args.rotation, args.gap, env,
                     shared_control=args.quick_shared_control)
    elif not root.is_dir():
        parser.error("missing results directory")
    prior = json.loads(args.baseline.read_text()) if args.baseline else None
    summary = report(root, args.rotation, prior)
    if args.gate:
        for label in (args.device,) if args.device else DEVICES:
            for case in cases:
                row = summary["rows"].get(f"{label}/{case}")
                if (
                    not row
                    or row["gap_s"] < 4
                    or any(
                        {
                            "regression",
                            "budget miss",
                            "historical regression",
                        }.intersection(d["flags"])
                        for d in row["metrics"].values()
                    )
                ):
                    raise SystemExit(1)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker()
    else:
        main()
