#!/usr/bin/env bash
# Step 5 / 7 / 8: GRPO with verl (Section 13 pilot settings).
#
#   G=8  C_MAX=2048 SEED=0 DATA=data/verl/full  RUN=g8_s0  bash pilot/run_grpo.sh
#   G=32 C_MAX=2048 SEED=0 DATA=data/verl/full  RUN=g32_s0 bash pilot/run_grpo.sh   # Prediction 4
#   G=8  C_MAX=2048 SEED=0 DATA=data/verl/narrow RUN=narrow bash pilot/run_grpo.sh  # Prediction 2
#
# C_MAX is rollouts per prompt (nG); epochs = C_MAX / G. lr is held fixed across ALL runs
# (it enters kappa). KL = 0, clip 0.2, FP16 rollouts.
#
# Checkpoints: compute per step is BATCH*G/N, so a fixed save_freq puts the first checkpoint
# at very different C for different N and G (e.g. step 50 is C~68 on a 1.5k-prompt subset,
# already past C_mid). SAVE_FREQ is therefore derived so the first save lands at C ~ C_FIRST,
# and a pruner keeps only ~N_KEEP log-spaced checkpoints (plus the latest, for resuming),
# because kappa is fitted on the earliest checkpoints and the curve is read on a log-C axis.
# Set PRUNE=0 to keep everything.
#
# Config keys follow verl's ppo_trainer schema; check them against your verl version
# (including that it writes latest_checkpointed_iteration.txt, which the pruner relies on).
set -euo pipefail

MODEL=${MODEL:-Qwen/Qwen3-1.7B-Base}
DATA=${DATA:-data/verl/full}
RUN=${RUN:-g8_s0}
G=${G:-8}
C_MAX=${C_MAX:-2048}
SEED=${SEED:-0}
BATCH=${BATCH:-256}
LR=${LR:-1e-6}
NGPU=${NGPU:-4}
C_FIRST=${C_FIRST:-4}
N_KEEP=${N_KEEP:-16}
PRUNE=${PRUNE:-1}
OUT=runs/${RUN}
CKPT_DIR=${OUT}/ckpts

if (( C_MAX % G != 0 )); then
  echo "C_MAX (${C_MAX}) must be a multiple of G (${G})" >&2
  exit 1
fi
EPOCHS=$(( C_MAX / G ))
mkdir -p "${OUT}"

# Record the run configuration BEFORE training, so eval/analysis work on a crashed or
# partial run (C = step * BATCH * G / N), and derive SAVE_FREQ and the kept steps.
SAVE_FREQ=$(python3 - <<EOF
import json, math
import numpy as np, pandas as pd
N = len(pd.read_parquet("${DATA}/train.parquet"))
if N < ${BATCH}:
    raise SystemExit(f"train set has {N} prompts < batch ${BATCH}")
steps_per_epoch = N // ${BATCH}              # verl drops the last partial batch
total = steps_per_epoch * ${EPOCHS}
c_per_step = ${BATCH} * ${G} / N
save_freq = int("${SAVE_FREQ:-0}") or max(1, round(${C_FIRST} / c_per_step))
saves = np.arange(save_freq, total + 1, save_freq)
if saves.size == 0 or saves[-1] != total:
    saves = np.append(saves, total)            # verl also saves at the final step
want = np.geomspace(saves[0], total, min(${N_KEEP}, saves.size))
keep = sorted({int(saves[np.argmin(np.abs(np.log(saves) - np.log(w)))]) for w in want})
json.dump(dict(model="${MODEL}", data="${DATA}", G=${G}, batch=${BATCH}, lr=${LR}, N=N,
               seed=${SEED}, c_max=${C_MAX}, epochs=${EPOCHS}, total_steps=total,
               save_freq=save_freq, keep_steps=keep,
               keep_C=[s * c_per_step for s in keep]),
          open("${OUT}/run_config.json", "w"), indent=2)
open("${OUT}/keep_steps.txt", "w").write("\n".join(map(str, keep)) + "\n")
print(save_freq)
EOF
)
echo "save_freq=${SAVE_FREQ} (first checkpoint at C ~ ${C_FIRST}); kept steps: $(tr '\n' ' ' < "${OUT}/keep_steps.txt")"

# Delete completed checkpoints that are not on the log-spaced schedule. Never touches the
# latest checkpoint (needed to resume) or anything at/after it (may still be writing).
prune_once() {
  local latest_file="${CKPT_DIR}/latest_checkpointed_iteration.txt"
  [ -f "${latest_file}" ] || return 0
  local latest; latest=$(cat "${latest_file}")
  for d in "${CKPT_DIR}"/global_step_*; do
    [ -d "${d}" ] || continue
    local st=${d##*_}
    if (( st < latest )) && ! grep -qx "${st}" "${OUT}/keep_steps.txt"; then
      rm -rf "${d}"
    fi
  done
}

PRUNE_PID=""
if [ "${PRUNE}" = "1" ]; then
  ( while true; do prune_once; sleep 60; done ) &
  PRUNE_PID=$!
  trap '[ -n "${PRUNE_PID}" ] && kill "${PRUNE_PID}" 2>/dev/null || true' EXIT
fi

python3 -m verl.trainer.main_ppo \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  data.train_files="${DATA}/train.parquet" \
  data.val_files="${DATA}/train.parquet" \
  data.train_batch_size=${BATCH} \
  data.max_prompt_length=1024 \
  data.max_response_length=2048 \
  data.shuffle=True \
  data.seed=${SEED} \
  actor_rollout_ref.model.path="${MODEL}" \
  actor_rollout_ref.actor.optim.lr=${LR} \
  actor_rollout_ref.actor.ppo_mini_batch_size=${BATCH} \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.kl_loss_coef=0.0 \
  actor_rollout_ref.actor.entropy_coeff=0.0 \
  actor_rollout_ref.actor.clip_ratio=0.2 \
  actor_rollout_ref.rollout.name=vllm \
  actor_rollout_ref.rollout.dtype=float16 \
  actor_rollout_ref.rollout.n=${G} \
  actor_rollout_ref.rollout.temperature=1.0 \
  actor_rollout_ref.rollout.top_p=1.0 \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
  custom_reward_function.path=pilot/common.py \
  custom_reward_function.name=compute_score \
  trainer.project_name=coverage-threshold \
  trainer.experiment_name="${RUN}" \
  trainer.logger='["console"]' \
  trainer.n_gpus_per_node=${NGPU} \
  trainer.nnodes=1 \
  trainer.total_epochs=${EPOCHS} \
  trainer.save_freq=${SAVE_FREQ} \
  trainer.test_freq=-1 \
  trainer.val_before_train=False \
  trainer.default_local_dir="${CKPT_DIR}" \
  trainer.rollout_data_dir="${OUT}/rollouts" \
  "$@" 2>&1 | tee "${OUT}/train.log"

if [ "${PRUNE}" = "1" ]; then prune_once; fi
