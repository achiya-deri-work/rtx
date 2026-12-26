# Reproducing the E36 study

Start at the checkout root with the Torch 2.15.0+cu132 and CuTe DSL 4.9 environment. Use local SM120 GPUs with no other work. Set the training data path to the same local byte-token file. The reports include training and validation hashes. The data itself stays local.

## Layer checks and cache separation

```bash
export PYTHONPATH=$PWD OMP_NUM_THREADS=3 TORCHINDUCTOR_COMPILE_THREADS=4
out=$(mktemp -d)
for i in 0 1; do
    export CUDA_VISIBLE_DEVICES=$i
    python -m benchmarks.probe_situ_constant_banks "$out/breg$i.json" 1 --full
    python -m benchmarks.tune_eden_banks "$out/btune$i.json" "$out/cache$i"
    python -m benchmarks.tune_eden_banks "$out/btune${i}_reload.json" "$out/cache$i" --reload
done
python -m pytest -q tests/test_situ_overlap.py tests/test_situ_square.py \
    tests/test_mxfp8_situ.py tests/test_situ_publish.py tests/test_eden_banks.py \
    tests/test_eden_matrix.py tests/test_eden_duration.py tests/test_eden_factorial.py \
    tests/test_eden_sparse.py tests/test_nvfp4_goal.py
```

## Fresh study

The driver retires Dynamo guards before each new model. Training uses no manual CUDA graph capture. The input range probes run outside measured training intervals. A 100-step smoke run exercises all nine models per optimizer without estimating throughput. Use a separate empty output directory for each step count and source version.

```bash
data=$PWD/training_data/tinystories-train-00000.byte_tokens.npy
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eden_banks "$out/train" muon --tokens "$data" &
pid=$!
CUDA_VISIBLE_DEVICES=1 python -m benchmarks.eden_banks "$out/train" adamw --tokens "$data"
wait "$pid"
python -m benchmarks.report_eden_banks "$out/train"
```

## Historical audit

The archived runs used a worker with the same training step, prior to adding the between-model compiler reset, smoke option and formatting edits. On both cards, Dynamo hit its eight-graph limit while compiling the first update of the ninth model because previously guarded routers were deallocated. These attempts ended at step zero. Each worker was relaunched in a fresh process with a copy of the first eight verified results. It checked those records and trained only the missing seed 713 dynamic arm from its original initialization.

Rebuild the recorded CSVs in a scratch tree with the original source identity. This also verifies the raw manifests against all 18 trajectories. Leave the other historical patches unapplied.

```bash
scratch=$(mktemp -d)
cp -r benchmarks rtx "$scratch/"
mkdir -p "$scratch/docs/nvfp4_goal"
cp -r docs/nvfp4_goal/constant_banks docs/nvfp4_goal/e36 "$scratch/docs/nvfp4_goal/"
(
    cd "$scratch"
    export PYTHONPATH=$PWD
    git apply --no-index docs/nvfp4_goal/e36/training.patch
    python -m benchmarks.report_eden_banks docs/nvfp4_goal/e36
)
for f in runs curves pairs summary; do
    cmp "docs/nvfp4_goal/e36/$f.csv" "$scratch/docs/nvfp4_goal/e36/$f.csv"
done
```

## Compiler guard check

After adding the reset, a [separate smoke run](smoke.json) passed all nine AdamW models in one process on GPU 0. The initialization, first 100 training batches, validation data, optimizer settings and step-zero evaluations matched the study. Post-update trajectories vary across executions with ordinary nondeterministic training. This checks compiler lifetime and successful updates. It contributes no extra convergence seeds or timing samples.

```bash
CUDA_VISIBLE_DEVICES=0 python -m benchmarks.eden_banks "$out/smoke" adamw --steps 100 --tokens "$data"
```
