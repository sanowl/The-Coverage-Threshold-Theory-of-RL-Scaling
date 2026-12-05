# The Coverage Threshold Theory of RL Scaling

Code for the proposal *The Coverage Threshold Theory of RL Scaling*. The idea in brief:
under on-policy RL with binary verifiable rewards, a prompt only gives gradient when a
group contains both a success and a failure. That means a run of compute `C` (rollouts
per prompt, `nG`) can only learn prompts with base solve probability `p ≥ τ(C) = κ/C`.
Mean reward is then the survival function of `log p` read out as `τ` slides down. When
`log p` is logistic, this is exactly the ScaleRL sigmoid, with:

| ScaleRL constant | This theory | Measured pre-RL by |
|---|---|---|
| `A`     | `Pr[p > 0]` (coverage) | large-k pass@k |
| `C_mid` | `κ·e^(−μ)` ∝ 1/median p | median per-prompt pass@1 |
| `B`     | `1/s` (inverse spread of log p) | IQR(log p̂)/2.197 |
| `R₀`    | `E[p]` | mean pass@1 |

## Layout

```
coverage_threshold/     the library (CPU only: numpy/scipy/matplotlib)
  theory.py             mixed-group prob, τ(C), exact step read-out (plug-in p̂ and
                        Beta-posterior smoothed), ScaleRL closed form,
                        relaxed model (per-prompt logistic ODE, s_eff = √(s²+w²), w)
  distributions.py      synthetic prompt sets (Section 8 example, Beta, power-law, band)
  estimation.py         p̂, unbiased pass@k, histogram summary + logistic GOF,
                        binomial-censored logistic fit, implied coverage, detection prob.
  fitting.py            ScaleRL sigmoid fit, κ fit (Prediction 1 test), onset vs 1/p̂,
                        curve-overlay distance (Prediction 4)
  subsets.py            narrow/wide subsets with matched A and median (P2), band (P3)
  heldout.py            held-out read-out with a transfer kernel w_T (Section 11)
  simulate.py           tabular GRPO / Dr. GRPO / DAPO simulator (no transfer)
  plotting.py           Figures 1–5
scripts/
  worked_example.py     Section 8 + Figure 1 (seconds)
  simulate_predictions.py  all six predictions inside the toy simulator
pilot/                  GPU pilot of Section 13 (written, NOT run here)
  common.py             prompt template + grader, also the verl reward function
  build_prompt_pool.py  Step 1: MATH train + GSM8K train (+ test sets as held-out)
  sample_base.py        Step 2: vLLM, 512 samples/prompt, T=1.0, 2k tokens, FP16
  analyze_histogram.py  Steps 3–4: histogram, gates, predicted curve, written before RL
  make_datasets.py      verl parquet for full pool / narrow+wide / band subsets
  run_grpo.sh           Steps 5/7/8: verl GRPO, G=8, batch 256, lr 1e-6, KL 0, clip 0.2
  eval_checkpoints.sh   merge FSDP ckpts → HF, per-prompt solve rates per checkpoint
  analyze_run.py        Step 6: κ from early ckpts, Prediction 1, B fit, onset, figures
tests/                  fast unit tests
```

## Quick start (CPU)

```bash
pip install -r requirements.txt
python -m pytest -q tests                               # ~2 s
python scripts/worked_example.py --out figures          # Section 8 / Figure 1
python scripts/simulate_predictions.py --quick          # toy sim, ~1 s
python scripts/simulate_predictions.py --N 5000 --c-max 4096   # larger (minutes)
```

The worked example reproduces Section 8: R₀ = 0.078, A = 0.65, C_mid = 20, B = 1.25, with
the closed form within 0.04 of the exact read-out at low compute. One correction to the
text: right at C_mid the gap is ≈0.03, and it only falls to ≈0.01 by about 5·C_mid
(C ≈ 100).

## GPU pilot (Section 13)

Needs `pip install -r requirements-gpu.txt` (vLLM, verl, datasets, math-verify) and
H100-class GPUs. Run the cheap half (steps 2–4) first and check the gates in
`summary.json` before spending any RL compute.

```bash
python pilot/build_prompt_pool.py
python pilot/sample_base.py --model Qwen/Qwen3-1.7B-Base --prompts data/pool.jsonl \
    --n 512 --out data/base_counts.jsonl                     # ~40 GPU-h
python pilot/analyze_histogram.py --counts data/base_counts.jsonl --out runs/prediction

python pilot/make_datasets.py --pool data/pool.jsonl --out data/verl/full
G=8  SEED=0 RUN=g8_s0  DATA=data/verl/full bash pilot/run_grpo.sh
G=8  SEED=1 RUN=g8_s1  DATA=data/verl/full bash pilot/run_grpo.sh
RUN=g8_s0 bash pilot/eval_checkpoints.sh; RUN=g8_s1 bash pilot/eval_checkpoints.sh
python pilot/analyze_run.py --base data/base_counts.jsonl --runs runs/g8_s0 runs/g8_s1 \
    --n-calib 2 --out runs/analysis_g8

G=32 SEED=0 RUN=g32_s0 DATA=data/verl/full bash pilot/run_grpo.sh      # Prediction 4
python pilot/make_datasets.py --pool data/pool.jsonl --counts data/base_counts.jsonl \
    --subset spread --out data/verl                                    # Prediction 2
```

**Checkpoints.** Compute per step is `BATCH·G/N`, so `run_grpo.sh` derives `save_freq` so
the first checkpoint lands at C ≈ `C_FIRST` (default 4) for any subset size or G, and a
background pruner keeps ~`N_KEEP` (default 16) log-spaced checkpoints plus the latest one
for resuming (`PRUNE=0` keeps all). The kept steps and their C values are in
`run_config.json`, which is written *before* training so a crashed run can still be
evaluated. Frequent saves cost wall-clock time; raise `C_FIRST` if saving is slow.

**Analysis.** κ is fitted against the Beta-posterior read-out (`posterior_readout`), not the
plug-in p̂ = k/n read-out, which is a step function in κ. Prediction 1 passes when every
held-out budget is within `min(2 × pooled seed SD, --abs-tol)` (default 0.05), so a noisier
run cannot pass more easily; it needs ≥ 2 seeds. B is predicted from the censored logistic
fit, which also reports `A_implied`: coverage corrected for solvable prompts that got 0 of
512 successes (model-based, so read it next to the observed A, not in place of it).

Before running, check the verl config keys in `run_grpo.sh` (FP16 rollout dtype,
`rollout_data_dir`, the model-merger CLI) against your verl version, and check the
rollout-dump field names in `analyze_run.group_fractions`.

## Caveats on the toy simulator

`simulate.py` is a check of the mechanism, not evidence about LLMs. Each prompt is an
independent Bernoulli logit with exact GRPO gradients and no transfer. Two things it
shows that the paper glosses over:

- **G-invariance depends on update normalization.** With a per-group mean gradient and a
  fixed prompt batch, a larger G gives fewer optimizer steps per rollout and a smaller
  push per informative group. Curves at matched nG therefore need not overlay
  (Prediction 4). The paper's argument assumes each informative group buys a fixed-size
  update.
- **The asymptote check (P6) is built in.** p = 0 prompts have θ = −∞ and never move, so
  the simulator can only test how fast the final rewards approach A, not that the
  ceiling is A.
- **The step read-out misses at mid compute.** Calibrated on the first two checkpoints,
  the read-out is off by ≈0.09 later in the quick run (well outside seed noise), and the
  fitted C_mid is ≈2× the predicted one. The per-prompt rise has finite width
  (`response_width`), so the relaxed model is the fairer comparison.
- **k₀ grows with difficulty in the logit model.** A prompt starting at logit
  log(p/(1−p)) needs ~|logit|/(lr·step) successes to rise, so onset scales sub-linearly in
  1/p (Section 14, risk 3). Use `lr` to move between the step regime and the
  dynamics-dominated regime.
