"""Verify small-pool graph identities and rescore every input independently."""

import json
from hashlib import sha256
from pathlib import Path
from statistics import median

from . import compare_trained_quota as experiment
from . import trace_trained_moe as tracing
from .report_trained_moe_prefill import measurement, paired, study, write


def check_configs(configs):
    direct = configs["direct"]
    if (
        direct["autotune"] != "off"
        or not direct["config"]["segmented_quotas"]
        or direct["config"]["quota_threshold"] != 1024
        or configs["segmented"]
        != {**direct, "config": {**direct["config"], "quota_threshold": 512}}
    ):
        raise ValueError("Unmatched router settings")


def report():
    rows = []
    kernels = []
    trace = Path(tracing.__file__).read_bytes()
    # Archived traces precede the unused-local rename.
    trace_versions = {
        sha256(v).hexdigest()
        for v in (trace, trace.replace(b"graph, _x, out, _fn", b"graph, x, out, fn"))
    }
    for i in (0, 1):
        ref = measurement(study.DEST / f"prefill{i}.json", "prefill", i, study.source())
        log = json.loads((study.DEST / f"quota{i}.json").read_text())
        if (
            log["meta"] != ref["meta"]
            or log["prefill"] != ref["source"]
            or log["orders"] != list(study.prof.ORDERS)
            or log["replays"] != 16
            or log["source"]
            != sha256(Path(experiment.__file__).read_bytes()).hexdigest()
        ):
            raise ValueError("Different run")
        check_configs(log["configs"])
        if (
            len(log["hashes"]) != experiment.INPUTS
            or len({r["input"] for r in log["hashes"]}) != experiment.INPUTS
        ):
            raise ValueError("Incomplete input coverage")
        for mode in ("nv", "mx"):
            for variant in ("direct", "segmented"):
                key = f"{variant}_{mode}"
                if (
                    ref["captures"]["128"][mode]["hash"] != log["captures"][key]["hash"]
                    or log["hashes"][0][key] != log["captures"][key]["hash"]
                ):
                    raise ValueError("Original logits changed")
            if any(
                r[f"direct_{mode}"] != r[f"segmented_{mode}"] for r in log["hashes"]
            ):
                raise ValueError("Quota plans disagree")
            for n in (128, 512):
                tr = json.loads((study.DEST / f"trace-{i}-{mode}-{n}.json").read_text())
                if (
                    tr["model"] != log["meta"]
                    or tr["source"] not in trace_versions
                    or tr["hash"] != ref["captures"][str(n)][mode]["hash"]
                    or tr["tokens"] != n
                    or tr["mode"] != mode
                    or tr["replays"] != tracing.REPLAYS
                ):
                    raise ValueError("Unmatched trace")
                for row in tr["kernels"]:
                    if "QuotaKernel" in row["name"] or "CachedQuota" in row["name"]:
                        kernels.append({"gpu": i, "mode": mode, "tokens": n, **row})
        expected = {
            f"{j}-{k}"
            for j in range(experiment.INPUTS)
            for k in ("nv", "mx", "formats")
        }
        for rec in log["timings"]:
            expected.remove(rec["tokens"])
            j, k = rec["tokens"].split("-")
            if rec["other"] != ("mx" if k == "formats" else "direct"):
                raise ValueError("Unexpected comparator")
            result = paired(rec, bool(i))
            rows.append(
                {
                    "gpu": i,
                    "input": int(j),
                    "candidate": "segmented_" + ("nv" if k == "formats" else k),
                    "baseline": "segmented_mx" if k == "formats" else "direct_" + k,
                    **{
                        name.replace("nv_", "candidate_").replace(
                            "other_", "baseline_"
                        ): value
                        for name, value in result.items()
                        if name not in ("other", "tokens")
                    },
                }
            )
        if expected:
            raise ValueError("Missing pairs")
    for i in (0, 1):
        for baseline in ("direct_nv", "direct_mx", "segmented_mx"):
            group = [r for r in rows if r["gpu"] == i and r["baseline"] == baseline]
            print(
                i,
                baseline,
                [
                    (name, round(median(r[name] for r in group), 4))
                    for name in ("candidate_p50", "baseline_p50", "speed")
                ],
                "range",
                min(r["speed"] for r in group),
                max(r["speed"] for r in group),
                "wins",
                sum(r["speed"] > 1 for r in group),
            )
    write(study.DEST / "quota.csv", rows)
    write(study.DEST / "quota_kernels.csv", kernels)


if __name__ == "__main__":
    report()
