"""CPU checks for the ordinary-attention release evidence and paired acceptance rule."""
import copy
import json
import math

import pytest

from benchmarks.bench_rtx_fa4 import candidate_provenance
from benchmarks.score_fa4_release import HISTORICAL_EVIDENCE, corpus, load_runs, score


CASE = "packed_gqa128"


def report(fa2, fa4=None):
    raw = json.loads(HISTORICAL_EVIDENCE[0].read_text())
    row = raw["cases"][CASE]
    raw["cases"] = {CASE: row}
    raw["pairs"] = len(fa2) // 2
    for phase, data in row["phases"].items():
        data["order"] = (data["order"] * ((len(fa2) + 5) // 6))[:len(fa2)]
        data["samples_us"] = {"rtx": [1.] * len(fa2), "fa2": fa2, "fa4": fa4 if fa4 is not None else fa2}
    return raw


def evaluate(*raws):
    return score([(str(i), r) for i, r in enumerate(raws)])["candidates"][0]["cases"][CASE]


def test_baseline_coverage_and_candidate_separation():
    groups = score(load_runs(HISTORICAL_EVIDENCE))["candidates"]
    assert len(corpus()) == 25
    assert groups[0]["counts"] == {"pass": 1, "fail": 4, "missing": 20}
    assert groups[1]["counts"] == {"fail": 20, "missing": 5}
    assert all(not group["pass"] for group in groups)


def test_faster_baseline_is_selected_within_each_block():
    raw = report([1.1, 1.3] * 3, [1.3, 1.1] * 3)
    result = evaluate(raw)
    assert result["status"] == "fail"
    assert result["attempts"][0]["training"]["wins_per_group"] == [0]
    assert result["attempts"][0]["training"]["median_ratio"] == 1.1


def test_complete_single_source_release_requires_every_case():
    a = report([1.3] * 6)
    row = a["cases"][CASE]
    a["cases"] = {k: {**row, **template} for k, template in corpus().items()}
    assert score([("full", a)])["candidates"][0]["pass"]
    a["cases"].pop(CASE)
    assert not score([("short", a)])["candidates"][0]["pass"]


@pytest.mark.parametrize("ratios", [[1.21] * 6, [1.3] * 5 + [1.1]])
def test_borderline_confirmation_needs_fresh_runs(ratios):
    first = report(ratios)
    first["run_id"] = "first"
    rerun = copy.deepcopy(first)
    assert evaluate(first, rerun)["status"] == "needs_confirmation"
    rerun["order_seed"] += 1
    rerun["cases"][CASE]["phases"]["training"]["samples_us"]["rtx"][0] *= 0.999
    assert evaluate(first, rerun)["status"] == "needs_confirmation"
    rerun["run_id"] = "fresh"
    assert evaluate(first, rerun)["status"] == "pass"
    rerun["cases"][CASE]["phases"]["training"]["samples_us"]["rtx"] = [2.] * 6
    assert evaluate(first, rerun)["status"] == "conflict"


@pytest.mark.parametrize("change", ["order", "geometry", "seed", "oracle", "symbols", "nonfinite", "inputs"])
def test_invalid_evidence_cannot_pass(change):
    raw = report([1.3] * 6)
    row = raw["cases"][CASE]
    if change == "order":
        row["phases"]["training"]["order"][1] = row["phases"]["training"]["order"][0]
    elif change == "geometry":
        row["shape"]["d"] = 64
    elif change == "seed":
        row["seed"] += 1
    elif change == "oracle":
        del row["setup"]["fa4"]["training"]["relative_l2"]["dv"]
    elif change == "symbols":
        row["setup"]["fa2"]["training"]["cuda_kernel_symbols"] = ["pytorch_flash::flash_fwd_kernel"]
    elif change == "nonfinite":
        row["phases"]["training"]["samples_us"]["rtx"][0] = float("nan")
    else:
        for arm in ("rtx", "fa2", "fa4"):
            row["setup"][arm].update(inputs_sha256=("a" if arm == "rtx" else "b") * 64, dtype="torch.bfloat16")
    assert evaluate(raw)["status"] == "invalid"


def test_progress_and_forward_only_do_not_count_as_training_pass():
    raw = report([1.3] * 4)
    assert evaluate(raw)["status"] == "screen"
    del raw["cases"][CASE]["phases"]["training"]
    raw["complete"] = False
    assert evaluate(raw)["status"] == "pending"


def test_native_sources_and_dispatch_are_part_of_candidate_identity(tmp_path, monkeypatch):
    root = tmp_path / "rtx"
    root.mkdir()
    src = root / "attention.cu"
    src.write_text("one")
    a = candidate_provenance(tmp_path)
    src.write_text("two")
    b = candidate_provenance(tmp_path)
    assert a["rtx_native_sha256"] != b["rtx_native_sha256"]
    monkeypatch.setenv("RTX_FA4_TEST_VARIANT", "alternate")
    c = candidate_provenance(tmp_path)
    assert b["dispatch_env_sha256"] != c["dispatch_env_sha256"]
    raw = report([1.3] * 6)
    others = [copy.deepcopy(raw) for _ in range(3)]
    for run, provenance in zip(others, (a, b, c)):
        run["environment"]["rtx"].update(provenance)
    assert len(score([(str(i), r) for i,r in enumerate(others)])["candidates"]) == 3


def test_each_six_block_group_must_win_five():
    raw = report([1.3] * 4 + [1.1] * 2 + [1.3] * 6)
    result = evaluate(raw)
    assert result["attempts"][0]["training"]["wins_per_group"] == [4, 6]
    assert result["status"] == "fail"


@pytest.mark.parametrize("arm,field,value", [("fa4", "pin", "other"),
    ("fa2", "flash_impl_override", "FA4"), ("rtx", "device", "other GPU")])
def test_invalid_baseline_or_hardware_is_excluded(arm, field, value):
    raw = report([1.3] * 6)
    raw["environment"][arm][field] = value
    summary = score([("invalid", raw)])
    assert not summary["candidates"]
    assert len(summary["ignored"]) == 1


def test_six_block_rotation_balances_position_and_context_turnaround():
    import random
    from collections import Counter
    from benchmarks.bench_rtx_fa4 import timing_orders

    arms = ["rtx", "fa2", "fa4"]
    for seed in range(12):
        orders = timing_orders(arms, 6, random.Random(seed))
        for group in (orders[:6], orders[6:]):
            assert len({tuple(order) for order in group}) == 6
            assert all(b == a[::-1] for a, b in zip(group[::2], group[1::2]))
            turnarounds = [a[-1] for a, b in zip(group, group[1:]) if a[-1] == b[0]]
            assert Counter(turnarounds) == Counter(arms)


def test_prewarm_target_is_shared_for_short_and_long_graphs():
    from benchmarks.bench_rtx_fa4 import warmup_plan

    assert warmup_plan({"fast": 10., "slow": 50.}, 10) == (10., {"fast": 1000, "slow": 200})
    assert warmup_plan({"fast": 10000., "slow": 20000.}, 10) == (80., {"fast": 8, "slow": 4})


def test_updated_protocol_requires_full_permutations_and_prewarm_evidence():
    import random
    from benchmarks.bench_rtx_fa4 import TIMING_PROTOCOL, timing_orders

    raw = report([1.3] * 6)
    raw["timing_protocol"] = TIMING_PROTOCOL
    for data in raw["cases"][CASE]["phases"].values():
        data["order"] = timing_orders(list(data["samples_us"]), 3, random.Random(21))
        data["prewarm_ms"] = {a: [10.] * 6 for a in data["samples_us"]}
    assert evaluate(raw)["status"] == "pass"
    raw["cases"][CASE]["phases"]["training"]["order"] = raw["cases"][CASE]["phases"]["training"]["order"][:2] * 3
    assert evaluate(raw)["status"] == "invalid"


def test_physical_device_identity_and_full_candidate_fingerprint():
    a = report([1.3] * 6)
    for env in a["environment"].values():
        env["gpu_uuid"] = "gpu-a"
    a["environment"]["rtx"]["gpu_uuid"] = "gpu-b"
    assert score([("mixed arms", a)])["ignored"]
    a["environment"]["rtx"]["gpu_uuid"] = "gpu-a"
    a["environment"]["rtx"]["rtx_native_sha256"] = "a" * 64
    assert score([("incomplete candidate provenance", a)])["ignored"]
    del a["environment"]["rtx"]["rtx_native_sha256"]
    row = a["cases"][CASE]
    a["cases"] = {k: {**row, **template} for k, template in corpus().items()}
    single = score([("a", a)])["candidates"][0]
    assert single["pass"] and single["observed_gpu_uuids"] == ["gpu-a"]
    b = copy.deepcopy(a)
    for env in b["environment"].values():
        env["gpu_uuid"] = "gpu-b"
    mixed = score([("a", a), ("b", b)])["candidates"][0]
    assert mixed["observed_gpu_uuids"] == ["gpu-a", "gpu-b"] and mixed["pass"]
    # No single device covers all 25 when two complementary rows are removed.
    a["cases"].pop(CASE)
    b["cases"].pop("dense_mha64")
    mixed = score([("a", a), ("b", b)])["candidates"][0]
    assert mixed["counts"]["pass"] == 25 and not mixed["pass"]


def capacity_report(fractions, rate=507.8):
    from benchmarks.score_fa4_release import CAPACITY_PROTOCOL, useful_bf16_flops

    paired = report([1.3] * 6)
    rtx = paired["environment"]["rtx"]
    rtx.update(gpu_uuid="GPU-test", rtx_native_sha256="1" * 64, dispatch_env_sha256={})
    raw = {**paired, "timing_protocol": CAPACITY_PROTOCOL, "run_id": "capacity-process",
           "replays": 1, "environment": {"rtx": rtx}, "complete": True}
    row = raw["cases"][CASE]
    setup = row["setup"]["rtx"]
    setup.update(dtype="torch.bfloat16", inputs_sha256="a" * 64)
    row["setup"] = {"rtx": setup}

    timestamp_ns = 1000000

    def clock(cycles, replays):
        nonlocal timestamp_ns
        high = round(cycles)
        # Deliberately unequal SM readings test integration across the full chip.
        ticks = [high] * 35 + [high + 36]
        mean_cycles = sum(ticks) / 36
        elapsed_ms = mean_cycles / 2e6
        start_ns = timestamp_ns
        end_ns = start_ns + round(elapsed_ms * 1e6)
        timestamp_ns = end_ns + 1000000
        return {"clock_valid": True, "clock_method": "matched-sm-clock64-globaltimer-v1",
                "sm_count": 36, "replays": replays, "elapsed_ms": elapsed_ms, "sm_cycles": mean_cycles,
                "sm_clock_bounds": [[i, start_ns * 2, start_ns * 2 + t, start_ns, end_ns] for i, t in enumerate(ticks)]}

    ops = 36 * 8 * 8 * 1024 * 8 * 4096 * 128
    calibration = [{**clock(ops / 36 / rate, 128), "flops": ops} for _ in range(3)]
    raw["calibration"] = {"gpu_uuid": rtx["gpu_uuid"], "kind": "dense-bf16-fp32-mma",
                          "ops_per_sm_cycle": ops / 36 / calibration[0]["sm_cycles"],
                          "samples": calibration}
    flops = useful_bf16_flops(row["shape"])
    row["phases"] = {"training": {"useful_flops": flops,
                     "samples": [clock(flops * 1024 / 36 / rate / fraction, 1024) for fraction in fractions]}}
    return raw


def test_capacity_useful_flops_count_bottom_right_rectangular_pairs():
    from benchmarks.score_fa4_release import useful_bf16_flops

    shape = dict(q_lengths=[2, 4, 0, 5], k_lengths=[4, 2, 8, 0], causal=True, hq=8, d=64)
    assert useful_bf16_flops(shape) == (7 + 3) * 8 * 64 * 14
    assert useful_bf16_flops(shape, "forward") == (7 + 3) * 8 * 64 * 4
    assert useful_bf16_flops({**shape, "causal": False}) == 16 * 8 * 64 * 14


def test_capacity_without_baselines_and_independent_confirmation():
    first = capacity_report([.941] * 6)
    assert evaluate(first)["status"] == "needs_confirmation"
    fresh = capacity_report([.943] * 6)
    fresh["order_seed"] += 1
    assert evaluate(first, fresh)["status"] == "needs_confirmation"
    fresh["run_id"] = "independent"
    assert evaluate(first, fresh)["gates"] == {"speed": "missing", "capacity": "pass"}
    failed = capacity_report([.939] * 6)
    assert evaluate(first, fresh, failed)["status"] == "conflict"
    decisive = capacity_report([.98] * 6)
    row = evaluate(decisive)
    assert row["status"] == "pass"
    assert row["attempts"][0]["training_capacity"]["median_ratio"] == pytest.approx(.98, rel=1e-5)
    assert evaluate(capacity_report([.97] * 4 + [.92] * 2 + [.98] * 6))["status"] == "fail"
    assert evaluate(capacity_report([.98] * 3))["status"] == "screen"
    assert evaluate(capacity_report([.98] * 6, rate=400))["status"] == "fail"


@pytest.mark.parametrize("ratios,wins,status", [
    ([math.nextafter(.94, 0.)] * 6, 0, "fail"),
    ([.94] * 6, 6, "borderline"),
    ([.98] * 4 + [.9494, .94], 6, "borderline"),
    ([.98] * 4 + [math.nextafter(.9494, 1.), .94], 6, "pass"),
    ([.98] * 5 + [.93], 5, "borderline"),
])
def test_capacity_gate_boundaries(ratios, wins, status):
    from benchmarks.score_fa4_release import gate_result

    metadata = score([])
    assert metadata["capacity_threshold"] == .94
    assert metadata["capacity_fifth_win_borderline_ceiling"] == .9494
    result = gate_result(ratios, metadata["capacity_threshold"], metadata["capacity_fifth_win_borderline_ceiling"])
    assert result["wins_per_group"] == [wins]
    assert result["status"] == status


@pytest.mark.parametrize("shared_blocks", [1, 6])
def test_capacity_confirmation_needs_six_fresh_hardware_intervals(shared_blocks):
    first = capacity_report([.941] * 6)
    fresh = capacity_report([.943] * 6)
    fresh["order_seed"] += 1
    fresh["run_id"] = "another-process"
    a = first["cases"][CASE]["phases"]["training"]["samples"]
    b = fresh["cases"][CASE]["phases"]["training"]["samples"]
    # The attempt remains internally chronological, with a fresh aggregate
    # digest even if every underlying hardware measurement was reused.
    for i in range(shared_blocks):
        b[i] = copy.deepcopy(a[i])
        b[i]["sm_clock_bounds"].reverse()
        b[i]["elapsed_ms"] = math.nextafter(b[i]["elapsed_ms"], math.inf)
    result = evaluate(first, fresh)
    assert [a["status"] for a in result["attempts"]] == ["borderline", "borderline"]
    assert result["status"] == "needs_confirmation"


@pytest.mark.parametrize("fault", ["hardware", "flops", "public_flops", "too_high", "median_clock", "repeated_sm",
                                  "elapsed", "ids", "cal_samples", "cal_denominator", "oracle", "missing_kernel",
                                  "no_capture", "replays", "input", "seed", "shape"])
def test_corrupted_capacity_evidence_is_rejected(fault):
    raw = capacity_report([.98] * 6 if fault != "too_high" else [1.005] * 6)
    row = raw["cases"][CASE]
    data = row["phases"]["training"]
    s = data["samples"][0]
    if fault == "hardware":
        raw["calibration"]["gpu_uuid"] = "GPU-other"
    elif fault == "flops":
        raw["calibration"]["samples"][0]["flops"] //= 2
    elif fault == "public_flops":
        data["useful_flops"] += 1
    elif fault == "median_clock":
        s["sm_cycles"] -= 1
    elif fault == "repeated_sm":
        s["sm_clock_bounds"][0][0] = s["sm_clock_bounds"][1][0]
    elif fault == "elapsed":
        s["sm_clock_bounds"][0][-1] += 500000000
    elif fault == "ids":
        s["sm_clock_bounds"][0][0] += 36
    elif fault == "cal_samples":
        raw["calibration"]["samples"].pop()
    elif fault == "cal_denominator":
        raw["calibration"]["ops_per_sm_cycle"] *= .9
    elif fault == "oracle":
        row["setup"]["rtx"]["training"]["relative_l2"]["dk"] = .026
    elif fault == "missing_kernel":
        row["setup"]["rtx"]["training"]["cuda_kernel_symbols"] = ["rtx_flash_fwd", "rtx_flash_bwd_preprocess"]
    elif fault == "no_capture":
        del row["setup"]["rtx"]["training"]["capture_instantiate_wall_ms"]
    elif fault == "replays":
        s["replays"] = 0
    elif fault == "input":
        del row["setup"]["rtx"]["inputs_sha256"]
    elif fault == "seed":
        row["seed"] += 1
    elif fault == "shape":
        row["shape"]["d"] += 1
    assert evaluate(raw)["status"] == "invalid"


def test_speed_and_capacity_alternatives_have_independent_evidence():
    c = capacity_report([.98] * 6)
    s = report([.95] * 6)
    s["environment"]["rtx"].update(c["environment"]["rtx"])
    for backend in s["environment"]:
        s["environment"][backend]["gpu_uuid"] = "GPU-test"
        s["cases"][CASE]["setup"][backend].update(inputs_sha256="a" * 64, dtype="torch.bfloat16")
    assert evaluate(s, c)["gates"] == {"speed": "fail", "capacity": "pass"}
    assert evaluate(s, c)["status"] == "pass"
    c["cases"][CASE]["setup"]["rtx"]["inputs_sha256"] = "b" * 64
    assert evaluate(s, c)["status"] == "invalid"
    for phase in s["cases"][CASE]["phases"].values():
        phase["samples_us"]["rtx"] = [.7] * 6
    c["cases"][CASE]["setup"]["rtx"]["inputs_sha256"] = "a" * 64
    c["cases"][CASE]["setup"]["rtx"]["training"]["relative_l2"]["dk"] = .05
    assert evaluate(s, c)["status"] == "invalid"


@pytest.mark.parametrize("fault", ["fa2_oracle", "fa4_input", "rtx_oracle", "rtx_geometry"])
def test_only_candidate_integrity_errors_revoke_separate_capacity_pass(fault):
    capacity = capacity_report([.98] * 6)
    speed = report([1.3] * 6)
    speed["environment"]["rtx"].update(capacity["environment"]["rtx"])
    row = speed["cases"][CASE]
    for arm, env in speed["environment"].items():
        env["gpu_uuid"] = "GPU-test"
        row["setup"][arm].update(inputs_sha256="a" * 64, dtype="torch.bfloat16")
    if fault == "rtx_geometry":
        row["shape"]["d"] += 1
    elif fault == "fa4_input":
        row["setup"]["fa4"]["inputs_sha256"] = "b" * 64
    else:
        arm = fault.split("_")[0]
        row["setup"][arm]["training"]["relative_l2"]["dk"] = .03
    result = evaluate(speed, capacity)
    assert result["gates"] == {"speed": "invalid", "capacity": "pass"}
    assert result["status"] == ("invalid" if fault.startswith("rtx") else "pass")


def test_list_open_limits_to_one_physical_device(tmp_path, monkeypatch, capsys):
    from benchmarks.score_fa4_release import main

    raw = capacity_report([.98] * 6)
    path = tmp_path / "cases.json"
    path.write_text(json.dumps(raw))
    monkeypatch.setattr("sys.argv", ["score", "--list-open", str(path)])
    assert main() == 0
    assert set(capsys.readouterr().out.splitlines()) == set(corpus()) - {CASE}
    other = copy.deepcopy(raw)
    other["environment"]["rtx"]["gpu_uuid"] = other["calibration"]["gpu_uuid"] = "GPU-two"
    path.write_text(json.dumps({"runs": {"a": raw, "b": other}}))
    with pytest.raises(SystemExit):
        main()
    monkeypatch.setattr("sys.argv", ["score", "--list-open", "--device", "GPU-two", str(path)])
    assert main() == 0
    assert set(capsys.readouterr().out.splitlines()) == set(corpus()) - {CASE}


@pytest.mark.parametrize("fault", ["reused", "reused_ticks", "reversed", "skew", "short", "unstable_calibration", "impossible_calibration"])
def test_capacity_clock_intervals_are_independent_and_reliable(fault):
    raw = capacity_report([.98] * 6, rate=520 if fault == "impossible_calibration" else 507.8)
    samples = raw["cases"][CASE]["phases"]["training"]["samples"]
    if fault == "reused":
        samples[1] = copy.deepcopy(samples[0])
    elif fault == "reused_ticks":
        for old, new in zip(samples[0]["sm_clock_bounds"], samples[1]["sm_clock_bounds"]):
            new[1:3] = old[1:3]
    elif fault == "reversed":
        samples.reverse()
    elif fault == "skew":
        bound = samples[0]["sm_clock_bounds"][0]
        offset = round(samples[0]["elapsed_ms"] * 100000)
        bound[3] += offset
        bound[4] += offset
    elif fault == "short":
        samples[0]["elapsed_ms"] = 1.
    elif fault == "unstable_calibration":
        c = raw["calibration"]["samples"][0]
        for bound in c["sm_clock_bounds"]:
            bound[2] += bound[2] - bound[1]
        c["sm_cycles"] *= 2
    assert evaluate(raw)["status"] == "invalid"


def test_forward_capacity_qualifies_independently_of_training(tmp_path, monkeypatch, capsys):
    from benchmarks.score_fa4_release import main, useful_bf16_flops

    def forward_only(fraction):
        raw = capacity_report([fraction] * 6)
        row = raw["cases"][CASE]
        phase = row["phases"].pop("training")
        phase["useful_flops"] = useful_bf16_flops(row["shape"], "forward")
        for sample in phase["samples"]:
            sample["replays"] = sample["replays"] * 7 // 2
        row["phases"]["forward"] = phase
        return raw

    a, b = forward_only(.941), forward_only(.943)
    assert evaluate(a)["forward_capacity_status"] == "needs_confirmation"
    b["run_id"] = "fresh-forward"
    b["order_seed"] += 1
    result = evaluate(a, b)
    assert result["forward_capacity_status"] == result["forward_status"] == "pass"
    assert result["status"] == "pending"
    path = tmp_path / "forward.json"
    path.write_text(json.dumps({"runs": {"a": a, "b": b}}))
    monkeypatch.setattr("sys.argv", ["score", "--list-open", "--phase", "forward", str(path)])
    assert main() == 0 and CASE not in capsys.readouterr().out.splitlines()
    monkeypatch.setattr("sys.argv", ["score", "--list-open", str(path)])
    assert main() == 0 and CASE in capsys.readouterr().out.splitlines()


def test_borderline_capacity_cannot_pool_two_gpus():
    a, b = capacity_report([.941] * 6), capacity_report([.943] * 6)
    b["run_id"] = "fresh"
    b["order_seed"] += 1
    b["environment"]["rtx"]["gpu_uuid"] = b["calibration"]["gpu_uuid"] = "GPU-other"
    assert evaluate(a, b)["status"] == "needs_confirmation"


def test_capacity_training_only_declaration_must_match_measured_phases():
    raw = capacity_report([.97] * 6)
    raw["phases"] = ["training"]
    assert evaluate(raw)["status"] == "pass"
    assert evaluate(raw)["forward_capacity_status"] == "missing"
    raw["phases"] = ["forward"]
    assert evaluate(raw)["status"] == "invalid"


def test_default_score_selects_the_current_source_only(tmp_path, monkeypatch):
    from benchmarks import score_fa4_release as scorer

    old, current = report([1.3] * 6), report([1.1] * 6)
    current["environment"]["rtx"]["rtx_py_sha256"] = "b" * 64
    path = tmp_path / "measurements.json"
    path.write_text(json.dumps({"runs": {"old": old, "current": current}}))
    monkeypatch.setattr(scorer, "DEFAULT_EVIDENCE", [path])
    monkeypatch.setattr(scorer, "source_digest", lambda *_: "b" * 64)
    out = tmp_path / "score.json"
    monkeypatch.setattr("sys.argv", ["score", "--output", str(out)])
    assert scorer.main() == 0
    current_only, = json.loads(out.read_text())["candidates"]
    assert current_only["rtx_py_sha256"] == "b" * 64
    assert current_only["cases"][CASE]["status"] == "fail"
    monkeypatch.setattr("sys.argv", ["score", str(path), "--output", str(out)])
    assert scorer.main() == 0
    assert len(json.loads(out.read_text())["candidates"]) == 2


@pytest.mark.parametrize("selected", ["training", "forward"])
def test_speed_report_can_explicitly_measure_one_phase(selected):
    raw = report([1.3] * 6)
    raw["phases"] = [selected]
    row = raw["cases"][CASE]
    other = "forward" if selected == "training" else "training"
    del row["phases"][other]
    for arm in row["setup"].values():
        del arm[other]
    result = evaluate(raw)
    assert result["gates"]["speed"] == ("pass" if selected == "training" else "pending")
    assert result["forward_gates"]["speed"] == ("pass" if selected == "forward" else "missing")
    assert result["attempts"][0]["selected_phases"] == [selected]
    raw["phases"] = [other]
    assert evaluate(raw)["status"] == "invalid"
    del raw["phases"]
    assert evaluate(raw)["status"] == "invalid"
    raw["complete"] = False
    assert evaluate(raw)["status"] == "pending"


@pytest.mark.parametrize("fault", ["oracle", "native_bwd", "declaration"])
def test_single_phase_speed_requires_full_training_proof(fault):
    raw = report([1.3] * 6)
    row = raw["cases"][CASE]
    del row["phases"]["forward"]
    raw["phases"] = ["training"]
    if fault == "oracle":
        del row["setup"]["fa4"]["training"]["relative_l2"]["dk"]
    elif fault == "native_bwd":
        row["setup"]["fa2"]["training"]["cuda_kernel_symbols"] = ["pytorch_flash::flash_fwd_kernel"]
    else:
        raw["phases"].append("training")
    assert evaluate(raw)["status"] == "invalid"
