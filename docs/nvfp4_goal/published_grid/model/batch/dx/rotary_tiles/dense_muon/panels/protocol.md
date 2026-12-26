# E128 update boundary audit

Use the [grouped dense Muon environment and per-device config arrays](../protocol.md), an empty output directory, GPU 1 at 32K and GPU 0 at 64K. Keep the same four groups of eight interleaved blocks, four-second pauses, GPU assignments and order reversal. Each precision has 12 warmups and 512 measured updates. Keep the ordinary run separate from the clock audit.

```bash
tokens=$((65536 >> gpu))
python -m benchmarks.screen_situ_hidden_panels "$tokens" "$OUT/screen$gpu.json"
python -m benchmarks.compare_situ_h128_scale "$OUT/update${gpu}registered.json" "${config[@]}" --hidden-panels
python -m benchmarks.tune_situ_hidden_panels "$OUT" "$gpu"
python -m benchmarks.tune_situ_hidden_panels "$OUT" "$gpu" --reload
python -m benchmarks.compare_situ_h128_scale "$OUT/update${gpu}winners.json" "${config[@]}" --hidden-panels --bank-winners "$OUT"
```

Copy the four historical prototype files (update0.json, update1.json, update0audit.json and update1audit.json) from this directory into the new output folder. These benchmark-only prototype runs predate registration. To repeat the timing audit on the registered implementation, use a fresh file with --hidden-panels --audit-boundaries. Do not overwrite the original measurement.

The tuning commands spend eight trials on each standalone training path. The shared branch uses dense RHT16. The routed branch uses dynamic square weights and fixed assignments. Both benchmark inputs are synthetic. The complete decoder uses the exact plans from the reload records. Its routed weight scales come from the optimizer and its inputs share codes across the branches. Compare the winner transfer against the fixed registered schedule.

After both cards finish, run `python -m benchmarks.report_situ_hidden_panels "$OUT"`. The report verifies the training and validation token hashes, configuration, logged training triplets and validation pairs against the earlier grouped Muon records within each precision. The ordinary run is the primary speed comparison. The audit adds CUDA events to isolate the gaps. Results include the cost of those events.

The hidden GEMM screen uses 10 routed and 15 shared plans plus each original implementation. It compares every output byte against the original on random inputs, then replays with zeros introduced in the gradient, preactivation and scale. It times eight rounds of twelve replays per plan after two warmup rounds, reversing the order every round. The training experiment uses 65,536 routed rows or 16,384 shared rows per panel. Both use the corrected derivative. Streaming reads are enabled only for shared 32K.

The boundary audit primes all events and synchronizes the stream before each block. No host synchronization is added between steps. Three clocks cover the same 32 updates.

* Graph time averages 32 CUDA event pairs around graph replay. This includes forward, loss and accuracy, backward, clipping and optimizer.
* Block time uses one CUDA event pair across all 32 replays, including token copies, three scalar clones per step and GPU stalls. First and last edges plus 31 internal gaps and 32 graph spans must reconstruct the block within two microseconds.
* Wall time runs from RNG restoration through the CPU history update, including the blocking metric readback. This is a benchmark with device-resident data. It excludes startup, holdout evaluation, printing, deliberate pauses and checkpoints.

Report medians over 16 block means for each precision. Gap percentiles use all 496 inner boundaries per precision. Clock differences use paired samples before taking medians.
