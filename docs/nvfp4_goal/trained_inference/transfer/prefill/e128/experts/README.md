# Expert precision on trained E128 prefill

[Interactive comparison](index.html) · [Protocol](protocol.md) · [Quality and memory](quality.csv) · [Timings](timing.csv) · [Effects](effects.csv)

**For 4K–8K prefill, the final expert block plus final QKV gave a useful intermediate option.** Keeping the other three blocks and final O in NVFP4 recovered 33–46% of the loss reduction from switching the whole model to MXFP8. The extra latency over NVFP4 was 2.85–3.57%. It used 108.12 MiB of packed model storage. The extra 18.19 MiB over NVFP4 mostly comes from the final 128 routed experts.

The shared experts plus final QKV used only 92.82 MiB and recovered 28–38% of the gap. Its 4.50–6.54% latency cost includes packing both formats in each block. [Final QKV alone](../projections/README.md) remains the lighter choice at 90.71 MiB. The controls used 89.92 MiB for NVFP4 and 163.75 MiB for MXFP8.

## Results at 4K and 8K

Each cell under recovery is the reduction in held-out loss relative to NVFP4, divided by the reduction from full MXFP8. The expert columns cover the specified branches in every block. The final three columns use both expert branches and the QKV projection in the fourth block only.

| Checkpoint | Tokens | Shared recovery | Routed recovery | All expert recovery | Final experts + QKV recovery | Latency vs NVFP4 | Speed vs MXFP8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| AdamW | 8,192 | 19.6% | 37.9% | 51.8% | 34.4% | +3.57% | 1.103× |
| AdamW | 4,096 | 10.6% | 26.2% | 49.4% | 33.2% | +3.50% | 1.143× |
| Muon | 8,192 | 11.0% | 50.2% | 57.0% | 43.2% | +3.27% | 1.115× |
| Muon | 4,096 | 8.4% | 47.9% | 58.8% | 45.6% | +2.85% | 1.137× |

The final experts plus final QKV reduced loss by 0.00051–0.00092 and improved accuracy by 0.0017–0.0427 percentage points at 4K–8K. All four groups agreed on the direction of each speed comparison in the table. At 2K, speed relative to MXFP8 was 1.108× on AdamW and 1.035× on Muon. Neither 128-token result and only one 512-token result cleared the timing threshold. Keep the short-input choice separate.

Full MXFP8 had the lowest loss on all ten checkpoint and shape combinations. It increased latency by 14.21–18.17% at 4K–8K. Changing only the routed experts improved both loss and accuracy in all ten comparisons but needed 157.42 MiB. Switching both expert branches throughout the model needed 159.53 MiB and added 6.11–9.35% latency at 4K–8K.

Placement mattered even for the same storage cost. At 4K–8K, changing both expert branches in the final block alone recovered 14–25% of the gap. The same change in the first block worsened loss on both Muon inputs. The ordering reversed on AdamW at 128 tokens. There is no single placement rule established across models or optimizers.

## Model and controls

The [parent study](../README.md) provides two NVFP4-trained 165.6M TinyStories byte decoders. Both trained for 3,000 updates with seed 711 and FP32 routing. One used AdamW on GPU 0 and one used Muon plus AdamW on GPU 1. Both GPUs are RTX 5090s. Interpret comparisons within each checkpoint and batch. Each of four D768 blocks has causal BF16 attention, 12 heads of width 64, QK normalization, FP32 rotary tables, RMS prenorm, a shared H512 SiTU branch and 128 routed H128 SiTU experts with four selected per token. The model ties the head to its embedding.

Each intervention changes only the indicated frozen operands. Switching a branch changes its gate, up and down products together. All attention projections stay NVFP4 except the two combinations with the final QKV projection and the full MXFP8 control. Full MXFP8 also changes every output projection. The router runs once per block. It can choose different experts downstream when earlier computations change. The benchmark uses a single balanced routing pool for each batch. It tests GPU-resident prefill through logits. Independent request serving, sampling and incremental decoding remain untested.

Scores cover the same 1,024 held-out windows with 512 targets each, batched in groups of 1, 4, 8 and 16. For the 128-token case we used the first 128 targets of each window with batch size one. Reusing windows across shapes gives paired comparisons, with only one trained checkpoint per optimizer. The [effects table](effects.csv) reports how much of the full MXFP8 loss reduction each change recovered. An interaction is the joint reduction minus the sum of the individual reductions. The attention and QKV terms use the matched [projection study](../projections/README.md).

## Verification and timing

We checked the original weights, router, plans, trial journals, eager and compiled control output hashes, held-out losses and accuracies against the archived runs. For each layer and shape we fed both expert banks identical normalized embedding probes. The two routers had to agree and recombining the separated branches had to reproduce both original banks exactly. The mixed versions had to match their corresponding component sums. These probes check branch wiring. The held-out scores come from full decoder passes.

The NVFP4 control reuses packed inputs across the two branches. Mixed branches require separate input packs. Each variant reuses the selected plans for the corresponding original modules, with no new tuning trials. Packed size counts parameters and buffers for a single model, excluding scratch, graphs and activations. All snapshots and graphs remained resident together for timing. The mixed preparation times measure assembly from both warmed snapshots. They cannot predict cold startup.

Each fullgraph compilation has its own CUDA Graph. Replay had to match compiled outputs on a changed input and on return to the initial input. We checked its original hash again after timing. Each observation averages 16 replays. Each pair uses ABBABAAB, BAABABBA, BAABABBA and ABBABAAB with four-second gaps and labels reversed on GPU 1. There are 16 observations per arm. Use the file's reference field because the first slot in both timing files is internally called nv. Speed is the median of four group ratios of reference time to candidate time. Latency change uses the inverse ratios. We require at least 2% in speed and all four groups agreeing on direction.

| Optimizer | Scores and preparation | Paired with NVFP4 | Paired with MXFP8 |
|---|---|---|---|
| AdamW | [Scores](quality0.json) | [Samples](nv0.json) | [Samples](mx0.json) |
| Muon + AdamW | [Scores](quality1.json) | [Samples](nv1.json) | [Samples](mx1.json) |

## Reproduction

Follow the [parent protocol](../protocol.md) for the environment, snapshots and tuning journals. Use the same GPUs and a new output directory. Set work to the directory containing the parent snapshots. Run the following in separate shells with i=0 for AdamW and i=1 for Muon.

```bash
export CUDA_VISIBLE_DEVICES="$i" CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=4 TORCHINDUCTOR_COMPILE_THREADS=4
opt=adamw
if [ "$i" = 1 ]; then opt=muon; fi
mkdir -p "$out"
cp -a "$work/cache$i" "$out/cache$i"
python -m benchmarks.prefill_e128_experts "$opt" "$work/$opt.pt" "$out/cache$i" "$out"
# After both workers finish
python -m benchmarks.report_e128_experts --out "$out"
```

The [runner](../../../../../../../benchmarks/prefill_e128_experts.py) uses the experimental frozen MXFP8 controls and the existing RTX inference session. The [audit](../../../../../../../benchmarks/report_e128_experts.py) checks the complete score and timing matrix, packed byte changes, control records and timing groups before generating the tables and chart.
