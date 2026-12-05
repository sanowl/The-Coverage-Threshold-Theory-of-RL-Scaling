#!/usr/bin/env bash
# Per-prompt solve rates at every saved checkpoint of a run (Section 13: use per-prompt
# rates, not only the batch mean). Merges verl FSDP shards to HF format, then samples.
#
#   RUN=g8_s0 N_EVAL=64 bash pilot/eval_checkpoints.sh
set -euo pipefail
RUN=${RUN:?set RUN}
N_EVAL=${N_EVAL:-64}
OUT=runs/${RUN}
DATA=$(python3 -c "import json;print(json.load(open('${OUT}/run_config.json'))['data'])")
POOL=${POOL:-data/pool.jsonl}

# restrict the prompt file to the run's training ids
python3 - <<EOF
import json
ids = set(json.load(open("${DATA}/ids.json")))
with open("${POOL}") as f, open("${OUT}/train_prompts.jsonl", "w") as g:
    for line in f:
        if json.loads(line)["id"] in ids:
            g.write(line)
EOF

for d in "${OUT}"/ckpts/global_step_*; do
  step=${d##*_}
  [ -f "${OUT}/step${step}_counts.jsonl" ] && [ ! -f "${OUT}/step${step}.partial" ] && continue
  touch "${OUT}/step${step}.partial"
  python3 -m verl.model_merger merge --backend fsdp \
      --local_dir "${d}/actor" --target_dir "${d}/hf"
  python3 pilot/sample_base.py --model "${d}/hf" --prompts "${OUT}/train_prompts.jsonl" \
      --n "${N_EVAL}" --out "${OUT}/step${step}_counts.jsonl"
  rm -f "${OUT}/step${step}.partial"
done
