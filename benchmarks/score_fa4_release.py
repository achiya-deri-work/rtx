"""Score speed and calibrated whole-training BF16 capacity on the frozen 5070 Laptop corpus."""
import argparse
import hashlib
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

if __package__:
    from .bench_rtx_fa4 import CASES, PIN, PIN_DIGEST, SMOKE_CASES, SUITES, TIMING_PROTOCOL, source_digest
else:
    from bench_rtx_fa4 import CASES, PIN, PIN_DIGEST, SMOKE_CASES, SUITES, TIMING_PROTOCOL, source_digest


ARMS = {"rtx", "fa2", "fa4"}
GOAL = 1.20
BORDERLINE = GOAL * 1.01
CAPACITY_PROTOCOL = "rtx-fa4-capacity-v1"
CAPACITY_GOAL = 0.94
CAPACITY_BORDERLINE = 0.9494
# The 5070 Laptop register-only BF16 MMA reference in docs/fa4_ordinary_5070.
# A throttled or inefficient new calibration cannot decrease the denominator.
CAPACITY_FLOOR = 507.8
ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_EVIDENCE = [ROOT / "docs/fa4_release_5070.json", ROOT / "docs/fa4_packed16_5070.json"]
RECEIPTS = ROOT / "docs/fa4_ordinary_5070"
DEFAULT_EVIDENCE = [RECEIPTS / name for name in ("medium_smoke.json", "medium_packed.json", "medium_skew_confirm.json")]
DEFAULT_EVIDENCE.extend(sorted(RECEIPTS.glob("capacity*.json")))
DEFAULT_EVIDENCE.extend(sorted(RECEIPTS.glob("release_*.json")))
CORPUS_SHA = "413ff73fbfe8af52ef8d43ec3b7eb2df48b38e3242e6a0b0b6c48c7c8aea3cd8"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def corpus():
    manifest = {k: {"shape": asdict(CASES[k]), "seed": 1234 + list(CASES).index(k)}
                for k in (*SMOKE_CASES, *SUITES["packed16"])}
    if digest(manifest) != CORPUS_SHA:
        raise ValueError("Benchmark shapes or seeds differ from the original release corpus")
    return json.loads(canonical(manifest))


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def useful_bf16_flops(shape, phase="training"):
    """Direct dense BF16 MMA work on visible pairs, including both QK evaluations in training."""
    if not isinstance(shape, dict):
        shape = asdict(shape)
    check(phase in ("training", "forward"), "unknown attention phase")
    pairs = 0
    for q, k in zip(shape["q_lengths"], shape["k_lengths"], strict=True):
        check(type(q) is int and type(k) is int and min(q, k) >= 0, "invalid sequence lengths")
        if shape["causal"]:
            n = min(q, k)
            pairs += n * (n + 1) // 2 + n * max(0, k - q)
        else:
            pairs += q * k
    return pairs * shape["hq"] * shape["d"] * (14 if phase == "training" else 4)


def stack_identity(env, capacity=False):
    stack = {k: env["rtx"][k] for k in ("torch", "cuda", "device", "capability", "sms", "versions")}
    check(stack["device"] == "NVIDIA GeForce RTX 5070 Laptop GPU" and stack["capability"] == [12, 0],
          "requires the RTX 5070 Laptop SM120 GPU")
    if capacity:
        check(stack["sms"] == 36 and isinstance(env["rtx"].get("gpu_uuid"), str)
              and env["rtx"]["gpu_uuid"].strip(), "capacity requires 36 SMs and a physical GPU UUID")
        return stack
    uuids = {env[name].get("gpu_uuid") for name in ARMS}
    check(len(uuids) == 1, "backend workers used different physical GPUs")
    for name in ARMS:
        check(all(env[name].get(k) == v for k, v in stack.items()), f"{name} runtime mismatch")
    check(env["fa4"].get("pin") == PIN and env["fa4"].get("cute_py_sha256") == PIN_DIGEST,
          "unverified upstream FA4 revision or source digest")
    check(env["fa2"].get("sdp_backend") == "FLASH_ATTENTION" and
          "flash_impl_override" in env["fa2"] and env["fa2"]["flash_impl_override"] is None,
          "requires native Torch flash attention without an implementation override")
    return stack


def phase_oracle(row, phase, arms, *, require_capture=False):
    expected_outputs = {"o"} if phase == "forward" else {"o", "dq", "dk", "dv"}
    oracle = {}
    for arm in sorted(arms):
        setup = row["setup"][arm][phase]
        errors = setup["relative_l2"]
        check(set(errors) == expected_outputs and
              all(type(v) in (int, float) and math.isfinite(v) and 0 <= v <= 0.025 for v in errors.values()),
              f"{phase}/{arm}: missing or failing FP32 oracle")
        oracle[arm] = errors
        kernels = setup["cuda_kernel_symbols"]
        check(isinstance(kernels, list) and kernels and all(isinstance(k, str) and k for k in kernels),
              f"{phase}/{arm}: missing CUDA graph symbols")
        if arm == "fa2":
            for tag in (["flash_fwd"] if phase == "forward" else ["flash_fwd", "flash_bwd"]):
                check(any("pytorch_flash" in k and tag in k for k in kernels), f"{phase}: native {tag} unverified")
        if require_capture:
            check(positive(setup.get("capture_instantiate_wall_ms")), f"{phase}: missing public CUDA graph capture")
            tags = ("flash_fwd",) if phase == "forward" else ("flash_fwd", "flash_bwd")
            for tag in tags:
                check(any("rtx" in k.lower() and tag in k.lower() and "preprocess" not in k.lower()
                          and "postprocess" not in k.lower() for k in kernels),
                      f"{phase}: missing public RTX {tag} kernel")
    return oracle


def gate_result(ratios, goal, borderline):
    groups = [ratios[i:i + 6] for i in range(0, len(ratios), 6)]
    wins = [sum(r >= goal for r in group) for group in groups]
    if len(ratios) % 6:
        status = "screen"
    elif any(w < 5 for w in wins):
        status = "fail"
    elif any(w == 5 or sorted(g, reverse=True)[4] <= borderline for g, w in zip(groups, wins)):
        status = "borderline"
    else:
        status = "pass"
    return {"status": status, "wins_per_group": wins, "median_ratio": statistics.median(ratios)}


def phase_result(row, phase, pairs, protocol, oracle):
    raw = row["phases"][phase]
    order, samples = raw["order"], raw["samples_us"]
    check(type(pairs) is int and pairs > 0 and len(order) == pairs * 2, f"{phase}: bad block count")
    check(all(len(x) == 3 and set(x) == ARMS for x in order) and
          all(b == a[::-1] for a, b in zip(order[::2], order[1::2])), f"{phase}: unbalanced blocks")
    if protocol == TIMING_PROTOCOL:
        for i in range(0, len(order) - 5, 6):
            check(len({tuple(seq) for seq in order[i:i + 6]}) == 6, f"{phase}: missing a positional permutation")
        for arm in ARMS:
            warm = raw["prewarm_ms"][arm]
            check(len(warm) == len(order) and all(math.isfinite(t) and t > 0 for t in warm),
                  f"{phase}: missing measured prewarm intervals for {arm}")
    check(set(samples) == ARMS and all(len(ts) == len(order) for ts in samples.values()),
          f"{phase}: unmatched timing blocks")
    check(all(type(t) in (int, float) and math.isfinite(t) and t > 0 for ts in samples.values() for t in ts),
          f"{phase}: invalid latency")
    ratios = [min(fa2, fa4) / rtx for rtx, fa2, fa4 in zip(samples["rtx"], samples["fa2"], samples["fa4"])]
    check(all(math.isfinite(r) for r in ratios), f"{phase}: nonfinite paired speedup")
    return {**gate_result(ratios, GOAL, BORDERLINE), "paired_faster_baseline_over_rtx": ratios,
            "median_us": {a: statistics.median(ts) for a, ts in samples.items()},
            "relative_l2": oracle,
            "position_counts": {a: [sum(seq.index(a) == i for seq in order) for i in range(3)] for a in sorted(ARMS)},
            "max_over_min_us": {a: max(ts) / min(ts) for a, ts in samples.items()}}


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def clock_interval(sample, sms, previous):
    check(sample["clock_method"] == "matched-sm-clock64-globaltimer-v1" and sample["clock_valid"] is True,
          "invalid hardware clock sampling")
    check(sample["sm_count"] == sms and positive(sample["elapsed_ms"]), "invalid block duration or SM count")
    check(sample["elapsed_ms"] >= 5, "clock measurement shorter than 5 ms")
    rows = sample["sm_clock_bounds"]
    check(isinstance(rows, list) and len(rows) == sms, "incomplete clock coverage")
    ids, ticks = set(), []
    last_ns, last_ticks = previous
    for sm, start, end, ns_start, ns_end in rows:
        check(all(type(x) is int and x >= 0 for x in (sm, start, end, ns_start, ns_end))
              and end > start and ns_end > ns_start, "invalid raw SM clock interval")
        check(start > last_ticks.get(sm, -1), "SM cycle samples overlap or repeat")
        span_ms = (ns_end - ns_start) / 1e6
        check(abs(span_ms - sample["elapsed_ms"]) <= max(0.100, 0.02 * sample["elapsed_ms"]),
              "SM globaltimer and CUDA-event interval disagree")
        ticks.append(end - start)
        ids.add(sm)
    check(len(ids) == sms, "duplicate SM identifier")
    starts = [row[3] for row in rows]
    ends = [row[4] for row in rows]
    check(min(starts) > last_ns, "hardware clock blocks overlap or repeat")
    tolerance_ns = max(100000, 0.02 * sample["elapsed_ms"] * 1e6)
    check(max(starts) - min(starts) <= tolerance_ns and max(ends) - min(ends) <= tolerance_ns,
          "excessive cross-SM sampling skew")
    mean_cycles = sum(ticks) / sms
    check(positive(sample["sm_cycles"]) and math.isclose(sample["sm_cycles"], mean_cycles, rel_tol=1e-12),
          "SM cycle integral mismatch")
    check(type(sample["replays"]) is int and sample["replays"] > 0, "invalid block replay count")
    return ids, mean_cycles, (max(ends), {row[0]: row[2] for row in rows})


def capacity_calibration(report, env):
    cal = report["calibration"]
    sms = env["sms"]
    check(cal["gpu_uuid"] == env["gpu_uuid"] and cal["kind"] == "dense-bf16-fp32-mma",
          "calibration must measure dense BF16 MMA on the same physical GPU")
    samples = cal["samples"]
    check(isinstance(samples, list) and len(samples) >= 3, "need three warmed calibration blocks")
    rates, devices, previous = [], [], (-1, {})
    for sample in samples:
        ids, ticks, previous = clock_interval(sample, sms, previous)
        devices.append(ids)
        # 8 CTAs per SM, 8 warps per CTA, 1024 loops, 8 m16n8k16 instructions per loop.
        ops = sms * 8 * 8 * 1024 * 8 * (2 * 16 * 8 * 16) * sample["replays"]
        check(type(sample["flops"]) is int and sample["flops"] == ops, "invalid calibration FLOP count")
        rates.append(ops / (sms * ticks))
    check(all(d == devices[0] for d in devices), "calibration SM identifiers changed")
    measured = max(rates)
    check(min(rates) >= .95 * measured and measured <= 512,
          "unstable calibration or measured rate above 512 dense BF16 FLOPs/SM-cycle")
    check(positive(cal["ops_per_sm_cycle"]) and math.isclose(cal["ops_per_sm_cycle"], measured, rel_tol=1e-8),
          "calibration rate disagrees with raw samples")
    return max(CAPACITY_FLOOR, measured), devices[0]


def capacity_phase(row, phase, calibration, ids, min_replays):
    raw = row["phases"][phase]
    flops = useful_bf16_flops(row["shape"], phase)
    check(type(raw["useful_flops"]) is int and raw["useful_flops"] == flops, "incorrect useful BF16 FLOP count")
    samples = raw["samples"]
    check(isinstance(samples, list) and samples, "no capacity timing blocks")
    ratios, latency, previous = [], [], (-1, {})
    for sample in samples:
        matched, cycles, previous = clock_interval(sample, len(ids), previous)
        check(matched == ids, "calibration and public graph used different SMs")
        check(sample["replays"] >= min_replays, "insufficient public graph replays")
        fraction = flops * sample["replays"] / (len(ids) * cycles * calibration)
        check(positive(fraction) and fraction <= 1., "capacity exceeds 100% or is invalid; remeasure")
        ratios.append(fraction)
        latency.append(1000 * sample["elapsed_ms"] / sample["replays"])
    return {**gate_result(ratios, CAPACITY_GOAL, CAPACITY_BORDERLINE), "capacity_fraction": ratios, "useful_flops": flops,
            "calibrated_ops_per_sm_cycle": calibration, "median_public_us": statistics.median(latency)}


def case_state(attempts, phase):
    if not attempts:
        return "missing"
    if len({a["inputs_sha256"] for a in attempts if "inputs_sha256" in a}) > 1:
        return "invalid"
    status_key = "status" if phase == "training" else "forward_status"
    statuses = [a.get(status_key, "pending") for a in attempts]
    if "invalid" in statuses:
        return "invalid"
    accepted = [a for a, status in zip(attempts, statuses) if status in ("pass", "borderline")]
    if "fail" in statuses:
        return "conflict" if accepted else "fail"
    if not accepted:
        return "screen" if "screen" in statuses else "pending"
    if "borderline" in statuses:
        # Copies of the same observations or replaying the same order seed cannot confirm a result.
        for i, a in enumerate(accepted):
            for b in accepted[i + 1:]:
                same_process = a.get("run_id") is not None and a["run_id"] == b.get("run_id")
                if same_process or a["order_seed"] == b["order_seed"]:
                    continue
                if a["criterion"] == "capacity":
                    blocks = set(a[f"clock_blocks_{phase}_sha256"])
                    independent = blocks.isdisjoint(b[f"clock_blocks_{phase}_sha256"])
                else:
                    independent = a[f"raw_{phase}_sha256"] != b[f"raw_{phase}_sha256"]
                if independent:
                    return "pass"
        return "needs_confirmation"
    return "pass"


def best_status(statuses):
    return next(s for s in ("pass", "invalid", "conflict", "needs_confirmation", "fail", "screen", "pending", "missing")
                if s in statuses)


def case_decision(attempts):
    def gates_for(phase):
        gates = {}
        for gate in ("speed", "capacity"):
            rows = [a for a in attempts if a["criterion"] == gate]
            if phase == "forward":
                rows = [a for a in rows if "forward_status" in a or a.get("integrity_invalid")]
            gates[gate] = case_state(rows, phase)
        return gates

    gates, forward = gates_for("training"), gates_for("forward")
    hashes = {a["inputs_sha256"] for a in attempts if "inputs_sha256" in a}
    invalid = len(hashes) > 1 or any(a.get("integrity_invalid") for a in attempts)
    return {"status": "invalid" if invalid else best_status(gates.values()), "gates": gates,
            "forward_status": "invalid" if invalid else best_status(forward.values()), "forward_gates": forward,
            "forward_capacity_status": "invalid" if invalid else forward["capacity"]}


def score(evidence, candidate=None, device=None):
    manifest = corpus()
    groups, ignored = {}, []
    for source, report in evidence:
        env = report.get("environment", {})
        capacity = report.get("timing_protocol") == CAPACITY_PROTOCOL
        arms = {"rtx"} if capacity else ARMS
        if set(env) != arms:
            ignored.append({"source": source, "reason": "incorrect worker arms for evidence protocol"})
            continue
        sha = env["rtx"].get("rtx_py_sha256", "")
        if not isinstance(sha, str) or not re.fullmatch("[0-9a-f]{64}", sha):
            ignored.append({"source": source, "reason": "missing RTX source digest"})
            continue
        if candidate and not sha.startswith(candidate):
            continue
        if device and env["rtx"].get("gpu_uuid") != device:
            continue
        try:
            stack = stack_identity(env, capacity)
            rtx = env["rtx"]
            if capacity or "rtx_native_sha256" in rtx or "dispatch_env_sha256" in rtx:
                check(isinstance(rtx.get("rtx_native_sha256"), str) and
                      re.fullmatch("[0-9a-f]{64}", rtx["rtx_native_sha256"]), "invalid native code SHA")
                knobs = rtx.get("dispatch_env_sha256")
                check(isinstance(knobs, dict) and all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v)
                                                      for v in knobs.values()), "invalid dispatch settings SHA")
        except (ValueError, KeyError, TypeError) as exc:
            ignored.append({"source": source, "reason": str(exc)})
            continue
        # When an experiment has runtime variants, the producer must record the
        # full variant identity here or give each implementation its own source digest.
        identity = {"rtx_py_sha256": sha, "rtx_native_sha256": env["rtx"].get("rtx_native_sha256"),
                    "dispatch_env_sha256": env["rtx"].get("dispatch_env_sha256"),
                    "runtime": stack, "candidate_config": report.get("candidate_config", {})}
        identity_sha = digest(identity)
        group = groups.setdefault(identity_sha, {**identity, "identity_sha256": identity_sha, "cases": defaultdict(list)})
        for name, row in report.get("cases", {}).items():
            if name not in manifest:
                ignored.append({"source": source, "case": name, "reason": "outside the frozen 25-case corpus"})
                continue
            attempt = {"source": source, "order_seed": report.get("order_seed"), "run_id": report.get("run_id"),
                       "gpu_uuid": env["rtx"].get("gpu_uuid"), "timing_protocol": report.get("timing_protocol"),
                       "criterion": "capacity" if capacity else "speed"}
            group["cases"][name].append(attempt)
            integrity_checked = False
            try:
                check(all(row.get(k) == v for k, v in manifest[name].items()), "workload shape or input seed mismatch")
                check(type(attempt["order_seed"]) is int, "missing timing-order seed")
                check(type(report.get("replays")) is int and report["replays"] > 0, "invalid replay count")
                if capacity:
                    check(isinstance(attempt["run_id"], str) and attempt["run_id"].strip(),
                          "capacity requires a fresh process run identifier")
                phases = row.get("phases", {})
                # Early capacity receipts could measure either phase without a declaration.
                declared = "phases" in report or not capacity
                if declared:
                    selected = report.get("phases", ["forward", "training"])
                    check(selected in (["forward"], ["training"], ["forward", "training"]), "invalid phase selection")
                    check(set(phases).issubset(selected), "timed phase outside declared selection")
                    if "phases" in report:
                        attempt["selected_phases"] = selected
                if not phases and not report.get("complete"):
                    attempt["status"] = "pending"
                    continue
                has_input_hash = identity["rtx_native_sha256"] is not None or any(
                    "inputs_sha256" in setup for setup in row["setup"].values())
                if has_input_hash:
                    rtx_setup = row["setup"]["rtx"]
                    h = rtx_setup.get("inputs_sha256")
                    check(isinstance(h, str) and re.fullmatch("[0-9a-f]{64}", h), "missing RTX input digest")
                    check(rtx_setup.get("dtype") == "torch.bfloat16", "requires BF16 RTX inputs")
                    attempt["inputs_sha256"] = h
                oracles = {p: phase_oracle(row, p, {"rtx"}, require_capture=capacity)
                           for p in ("forward", "training") if p in phases}
                integrity_checked = True
                comparators = arms - {"rtx"}
                if has_input_hash:
                    for arm in comparators:
                        setup = row["setup"][arm]
                        check(setup.get("inputs_sha256") == attempt["inputs_sha256"], f"{arm}: input digest mismatch")
                        check(setup.get("dtype") == "torch.bfloat16", f"{arm}: requires BF16 inputs")
                if capacity:
                    rate, ids = capacity_calibration(report, env["rtx"])
                for phase, oracle in oracles.items():
                    key = phase + "_capacity" if capacity else phase
                    try:
                        if capacity:
                            attempt[key] = {**capacity_phase(row, phase, rate, ids, report["replays"]), "relative_l2": oracle}
                            attempt[f"clock_blocks_{phase}_sha256"] = [
                                digest(sorted(s["sm_clock_bounds"])) for s in phases[phase]["samples"]]
                            observations = [[s["elapsed_ms"], s["sm_cycles"], s["replays"]] for s in phases[phase]["samples"]]
                        else:
                            oracle.update(phase_oracle(row, phase, comparators))
                            attempt[key] = phase_result(row, phase, report["pairs"], attempt["timing_protocol"], oracle)
                            observations = phases[phase]["samples_us"]
                        attempt[f"raw_{phase}_sha256"] = digest(observations)
                    except (ValueError, KeyError, TypeError, OverflowError) as exc:
                        attempt[key] = {"status": "invalid", "reason": str(exc)}
                    if phase == "forward":
                        attempt["forward_status"] = attempt[key]["status"]
                if declared:
                    check(set(phases) == set(selected) or not report.get("complete"),
                          "missing required phase in a finished report")
                if "training" not in phases or (declared and not set(selected).issubset(phases)):
                    check(phases or not report.get("complete"), "finished report contains no timed phase")
                    attempt["status"] = "pending"
                    if report.get("error"):
                        attempt["run_error"] = str(report["error"])[-2000:]
                    continue
                training = attempt["training_capacity" if capacity else "training"]
                attempt["status"] = training["status"]
                if "reason" in training:
                    attempt["reason"] = training["reason"]
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                attempt.update(status="invalid", reason=str(exc), integrity_invalid=not integrity_checked)
                if "forward" in row.get("phases", {}):
                    attempt["forward_status"] = "invalid"
    for group in groups.values():
        devices = {a["gpu_uuid"] for attempts in group["cases"].values() for a in attempts}
        case_rows = {}
        for name in manifest:
            attempts = group["cases"].get(name, [])
            if len(devices) > 1:
                decisions = {d or "unknown": case_decision([a for a in attempts if a["gpu_uuid"] == d]) for d in devices}
                case_rows[name] = {"by_device": decisions, "attempts": attempts}
                for field in ("status", "forward_status", "forward_capacity_status"):
                    case_rows[name][field] = best_status([v[field] for v in decisions.values()])
                for field in ("gates", "forward_gates"):
                    case_rows[name][field] = {gate: best_status([v[field][gate] for v in decisions.values()])
                                              for gate in ("speed", "capacity")}
            else:
                case_rows[name] = {**case_decision(attempts), "attempts": attempts}
        group["cases"] = case_rows
        group["counts"] = dict(Counter(c["status"] for c in case_rows.values()))
        group["observed_gpu_uuids"] = sorted(d for d in devices if d is not None)
        group["pass"] = group["counts"].get("pass") == len(manifest)
        if len(devices) > 1:
            # A whole single-device pass still counts when the input also
            # includes another laptop. Split the decision instead of pooling.
            group["device_counts"] = {
                device or "unknown": dict(Counter(row["by_device"][device or "unknown"]["status"] for row in case_rows.values()))
                for device in devices
            }
            group["pass"] = any(c.get("pass") == len(manifest) for c in group["device_counts"].values())
    return {"corpus_sha256": CORPUS_SHA, "training_threshold": GOAL, "fifth_win_borderline_ceiling": BORDERLINE,
            "capacity_threshold": CAPACITY_GOAL, "capacity_fifth_win_borderline_ceiling": CAPACITY_BORDERLINE,
            "minimum_calibrated_ops_per_sm_cycle": CAPACITY_FLOOR,
            "candidates": list(groups.values()), "ignored": ignored}


def load_runs(paths):
    for path in paths:
        obj = json.loads(Path(path).read_text())
        if "runs" in obj:
            for tag, run in obj["runs"].items():
                yield f"{path}#{tag}", run
        else:
            yield str(path), obj


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path, nargs="*")
    parser.add_argument("--candidate", help="select RTX source SHA256 by full digest or unique prefix")
    parser.add_argument("--identity", help="select an exact implementation and software stack by identity digest prefix")
    parser.add_argument("--device", help="select one physical GPU by its recorded UUID")
    parser.add_argument("--list-open", action="store_true", help="print only workloads still open on one implementation and GPU")
    parser.add_argument("--phase", choices=("training", "forward"), default="training", help="phase for --list-open")
    parser.add_argument("--output", type=Path, help="write machine-readable scoring and all attempts")
    parser.add_argument("--details", action="store_true", help="show per-case ratios and block wins")
    parser.add_argument("--require-pass", action="store_true", help="exit 1 unless a single candidate passes all 25")
    args = parser.parse_args()
    candidate = args.candidate
    if not (args.reports or candidate or args.identity):
        candidate = source_digest(ROOT, "rtx")
    report = score(load_runs(args.reports or DEFAULT_EVIDENCE), candidate, args.device)
    if not report["candidates"] and not args.reports and candidate and not args.candidate:
        parser.error(f"no published measurements for the current RTX source {candidate}")
    hashes = {c["rtx_py_sha256"] for c in report["candidates"]}
    if args.candidate and len(hashes) != 1:
        parser.error("--candidate must match exactly one RTX source digest in the supplied reports")
    if args.identity:
        report["candidates"] = [c for c in report["candidates"] if c["identity_sha256"].startswith(args.identity)]
        if len(report["candidates"]) != 1:
            parser.error("--identity must match exactly one implementation and stack")
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if args.list_open:
        if len(report["candidates"]) != 1:
            parser.error("--list-open requires exactly one candidate; select --identity")
        group = report["candidates"][0]
        if len(group["observed_gpu_uuids"]) != 1 or "device_counts" in group:
            parser.error("--list-open requires exactly one known physical GPU; select --device")
        field = "status" if args.phase == "training" else "forward_status"
        for name, row in group["cases"].items():
            if row[field] != "pass":
                print(name)
        return int(args.require_pass and not group["pass"])
    for group in report["candidates"]:
        print("identity", group["identity_sha256"][:16], "source", group["rtx_py_sha256"][:16],
              group["runtime"]["torch"], group["counts"], "release pass" if group["pass"] else "release incomplete/failed")
        if len(group["observed_gpu_uuids"]) > 1:
            print("  Per-device status", group["device_counts"])
        if args.details:
            for name, case in group["cases"].items():
                for a in case["attempts"]:
                    if "median_ratio" in a.get("training_capacity", {}):
                        t = a["training_capacity"]
                        f = a.get("forward_capacity")
                        forward = f"forward capacity {f['median_ratio']:.2%} ({case['forward_capacity_status']})  " if f and "median_ratio" in f else ""
                        print(f"  {name}  {case['status']}  {forward}training capacity {t['median_ratio']:.2%}"
                              f"  wins {t['wins_per_group']}  {a['source']}")
                    elif any("median_ratio" in a.get(p, {}) for p in ("forward", "training")):
                        for phase in ("forward", "training"):
                            result = a.get(phase, {})
                            if "median_ratio" in result:
                                print(f"  {name}  {phase} {result['median_ratio']:.3f}x  {result['status']}"
                                      f"  wins {result['wins_per_group']}  {a['source']}")
                    elif "median_ratio" in a.get("forward_capacity", {}):
                        print(f"  {name}  {case['status']}  forward capacity {a['forward_capacity']['median_ratio']:.2%}"
                              f" ({case['forward_capacity_status']})  {a['source']}")
                    else:
                        print(f"  {name}  {a['status']}  {a.get('reason', '')}  {a['source']}")
    for item in report["ignored"]:
        print("Ignored", item)
    return int(args.require_pass and not any(c["pass"] for c in report["candidates"]))


if __name__ == "__main__":
    raise SystemExit(main())
