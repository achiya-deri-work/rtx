# Choosing SiTU schedules when the optimizer packs the weights

[Expert Muon at 4K and 8K](decoder/muon/README.md) compares the E32 precision gap under two matched optimizers. [Explore the paired trajectories](decoder/muon/index.html).

Use the complete training update to choose between prepared schedules. The cheapest backward can put more time into gradient clipping, and grouping publication helps more when there are many weight banks. The [previous peak experiment](../transfer/finish/backward/gate/floor/adjoint/README.md) showed this on the same E32 layer.

The [experimental tuner](../../../../../rtx/autotune/situ_prepared.py) shares RTX's device fingerprint, kernel context, observation format, trial journal and per-context lock. It consumes a paired run of all legal schedules. It keeps the incumbent unless a challenger improves the median ratio by over 0.2% and wins at least three of four groups. This is a noise threshold for this study. It is not a confidence interval. A complete matching session can be reloaded without building or timing candidates. An incomplete session cannot contribute individual timings to a different session.

## What held up on the two HOME RTX 5090s?

For E128, **keep grouped publication with the panel backward**. It won all four independent confirmation groups with each optimizer. Relative to the other NVFP4 writer, the median complete-step gain was 0.60% for AdamW and 0.08% for Muon. Treat the Muon result as a practical tie. The two one-time comparisons took 94 and 102 seconds including compilation, checks, confirmation and pauses. Cache lookup in a fresh process took 0.50 and 0.53 ms.

For E32, **keep the measured graph itself**. Rebuilding the graphs in reverse order put the cached schedule up to 2.59% behind the fastest. The following additional check was designed after that finding. We rotated the build order, timed all six resident candidates with the cached choice as incumbent, then froze the selection. We reversed the timing order and used new RNG seeds for four confirmation groups with four-second pauses. The same six graphs stayed allocated throughout. The table compares the two ways of choosing on those same allocations.

| Tokens | GPU | Cached schedule behind best | Bound schedule behind best | Bound gain over per-bank restoration |
|---:|---:|---:|---:|---:|
| 4,096 | 0 | 1.42% | 0.00% | 0.81% |
| 4,096 | 1 | 0.00% | 0.00% | 0.41% |
| 8,192 | 0 | 3.03% | 0.00% | 1.93% |
| 8,192 | 1 | 1.11% | 0.00% | 1.04% |

Grouped publication with direct gradient maxima won all four [resident comparisons](resident.csv). This is a small sample. We have no evidence that any one schedule always wins after recapture. Checking the six resident graphs cost 0.48–0.54 seconds per case after 7.8–10.5 seconds of setup. Only use this path when enough updates will reuse the same graphs.

## Convergence

After selecting on seed 721, we loaded each E128 winner in a new process and trained on seed 722. Both matched their archived NVFP4 training histories exactly across all 3,000 updates each, including loss, accuracy and gradient norm. All 70 validation loss and accuracy pairs matched, with no scale repairs or nonfinite states. The MXFP8 control comes from the previous matched runs. We verified corpus hashes and retained those runs as the control. This replay adds no independent seed to the original study.

| Optimizer | Step 3,000 primary loss, NVFP4 / MXFP8 | Accuracy, NVFP4 / MXFP8 | Prior three-seed throughput ratio |
|---|---:|---:|---:|
| AdamW | 0.60823 / 0.60533 | 80.654% / 80.703% | 1.379× |
| Muon with AdamW | 0.57512 / 0.56578 | 81.597% / 81.889% | 1.344× |

The [three-seed study](../holdout/README.md) still determines the quality conclusion. Native AdamW passed both fixed-data splits. Native Muon missed both, though it beat MXFP8 at matched training time. The E32 checks establish matched updates for supplied routes. The [six-block E32 study](decoder/README.md) checks those decisions with a live router and AdamW at both pool sizes.

## Which options are eligible?

| Training workload | Publication | Backward |
|---|---|---|
| E128 four-block decoder, D768, H128, top four, 32K, AdamW or Muon | Group the eight banks or finish each separately | Existing panel schedule |
| E32 routed layer, D512, H128, top four, 4K or 8K, AdamW | Finish each bank separately or group the two banks | Previous gate schedule, fused input-gradient restoration, or restoration plus direct gradient maxima |

Every schedule uses two directional weight fits, the preceding committed peak divided by 768 and 4/6 selection. Weight gradients retain matching RHT16 rotations and live MS-EDEN corrections. Fresh scaling, MXFP8, different optimizer policies and inference each require a separate comparison. The scope of the E32 experiment is a routed layer with preassigned routes. E128 includes routing, attention, the shared branch, clipping and optimizer checks.

## Using the result

Run [reproduce.sh](reproduce.sh) with Bash from the repository root in the [training environment](../../method.md). It uses both HOME 5090s and a new temporary cache. The [model adapter](../../../../../benchmarks/tune_situ_prepared.py) dispatches the selected publication option before graph capture. The [layer adapter](../../../../../benchmarks/tune_situ_prepared_layer.py) constructs the selected combination of publication and backward. Both isolate tuning from the live optimizer and training stream. Use a fresh process to reload with the same cache and source revision.

For another integration, construct a supported `PreparedWorkload` and supply `tune_situ_prepared` with a versioned recipe, cache directory and a measurement callback. The callback receives the complete candidate tuple. It must use independent state, match the training data, gradients, RNG, parameters, optimizer state and scale history, and return four groups of four positive complete-update latencies in milliseconds for each candidate. Raise on a mismatch. Omit the callback to require a hit. For E128, bind `result.config` to the trainer before compilation. For E32, pass it as the incumbent to [bind_situ_prepared](../../../../../rtx/autotune/situ_binding.py) with the actual independent graphs, an isolated timing callback and an optimizer reset callback. Keep the returned graph. The [binding example](../../../../../benchmarks/bind_situ_prepared.py) shows reset and RNG isolation. A graph-local choice expires with those buffers. The ordinary dynamic-weight layer tuner cannot see the optimizer or the compiled update and is unchanged. This path is opt-in and limited to the tested workloads.

[Protocol](protocol.md) · [Schedule results](schedules.csv) · [Learning replay](learning.csv) · [Independent convergence controls](../holdout/README.md)

Regenerate the tables from the archived JSONs with `python -P -m benchmarks.report_situ_prepared`. Include `--verify-data` to recompute the hashes from the local corpus. Search times include setup, verification and four-second gaps. The E128 search clock also includes the reserved confirmation groups. Reload times cover the selector and journal lookup only. Training and compilation of the selected graph follow that lookup.
