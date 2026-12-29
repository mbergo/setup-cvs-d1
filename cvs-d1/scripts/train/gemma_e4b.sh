#!/usr/bin/env bash
# A LoRA for a Gemma 4 base, run ON a GPU box. The base is the 4th argument (default gemma-4-e4b):
#   nohup bash scripts/train/gemma_e4b.sh RUN TRAIN.jsonl[.gz] [VAL.jsonl[.gz]|-] [BASE] > train.log 2>&1 < /dev/null &
#   BASE: gemma-4-e4b (24 GB is enough; 48 GB for texts up to 16K tokens), gemma-4-12b (about 40 GB), gemma-4-26b-a4b
#   (about 80 GB), or any Hugging Face id of a Gemma 4 checkpoint. The memory for 12B and 26B is 2 bytes per weight plus
#   room for activations, not measured: neither has been trained here yet.
# Several bases on one box with several GPUs (an a4-highgpu-8g has 8 B200): one run per GPU, each in its own shell:
#   CUDA_VISIBLE_DEVICES=0 nohup bash scripts/train/gemma_e4b.sh lora_e4b TRAIN.jsonl.gz - gemma-4-e4b     > e4b.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=1 nohup bash scripts/train/gemma_e4b.sh lora_12b TRAIN.jsonl.gz - gemma-4-12b     > 12b.log 2>&1 &
#   CUDA_VISIBLE_DEVICES=2 nohup bash scripts/train/gemma_e4b.sh lora_26b TRAIN.jsonl.gz - gemma-4-26b-a4b > 26b.log 2>&1 &
# MAX_LENGTH (default 8192) is the longest text in tokens; raise it on a GPU with the memory (MAX_LENGTH=16384).
# TRAIN holds one question per line: {"state", "question", "target"} (docs/finetune.md); the released Qwen adapter was
# trained on runs/jev_all/train.jsonl.gz (scripts/train/jev_soft_targets.py), which works here unchanged.
# Steps:
#   1. preflight: the bare base on data/ova/eval.jsonl (the 398 questions with every option listed, as `cvs-d1 serve`
#      sends them). For gemma-4-e4b it must reproduce reports/competitors/eval_local: 86.9%, at least 84.9% here. A
#      wrong chat template, tokenizer or readout shows at this step, before any GPU hour is spent on training. The other
#      bases have no recorded number: they must score at least 75%, far above what a broken readout gives
#   2. cvs-d1 finetune --base BASE: a new LoRA r64 on the attention projections -> runs/RUN
#   3. the same 398 questions for the best and the last checkpoint -> reports/RUN[_last]/eval
# TRAIN should list the options in each question too (cvs_d1.core.options.with_option_lists), since the server does.
# Needs HF_TOKEN of an account that accepted the Gemma licence. Nothing here calls a paid API.
set -uo pipefail
RUN=${1:?run name}; TRAIN=${2:?training JSONL}; VAL=${3:-}; BASE=${4:-gemma-4-e4b}
[[ $VAL == - ]] && VAL=
MAX_LENGTH=${MAX_LENGTH:-8192}
FLOOR=75; [[ $BASE == gemma-4-e4b ]] && FLOOR=84.9
PRE=runs/preflight_${BASE//[^A-Za-z0-9_.-]/_}
mkdir -p runs reports
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date +%H:%M:%S)] $RUN: $*"; }
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
uv sync --quiet --extra gpu && log "env ready"
PY=.venv/bin/python

EVAL=data/ova/eval.jsonl
log "preflight: bare $BASE on $EVAL"
$PY -m cvs_d1.cli eval --base "$BASE" --data $EVAL --out $PRE > $PRE.log 2>&1 \
  || { log "PREFLIGHT FAILED"; tail -30 $PRE.log; exit 1; }
$PY - $PRE/report.json "$FLOOR" <<'EOF' || { log "PREFLIGHT MISMATCH: not training"; exit 1; }
import json, sys
preds = json.load(open(sys.argv[1]))["predictions"]
acc = 100 * sum(p["correct"] for p in preds) / len(preds)
floor = float(sys.argv[2])
print(f"preflight: {len(preds)} questions, {acc:.1f}% correct, floor {floor}% (E4B recorded: reports/competitors/eval_local/README.md)")
sys.exit(not floor <= acc <= 100)
EOF

log "train"
$PY -m cvs_d1.cli finetune --base "$BASE" --data "$TRAIN" ${VAL:+--val "$VAL"} --lr 2e-4 --soft-weight 0.5 \
  --max-length $MAX_LENGTH --batch-tokens $MAX_LENGTH --grad-accum 2 --out runs/$RUN > runs/$RUN.log 2>&1 || { log "TRAIN FAILED"; tail -30 runs/$RUN.log; exit 1; }

for ad in adapter adapter_last; do
  [[ $ad == adapter_last ]] && cmp -s runs/$RUN/adapter/adapter_model.safetensors runs/$RUN/adapter_last/adapter_model.safetensors && continue
  R=reports/$RUN${ad#adapter}
  $PY -m cvs_d1.cli eval --adapter runs/$RUN/$ad --data $EVAL --out $R/eval > /dev/null 2>> runs/$RUN.eval.log \
    && log "EVAL $R/eval done" || log "EVAL $R/eval FAILED"
done
log "ALL DONE: serve with  cvs-d1 serve --adapter runs/$RUN/adapter   (or mount it at /adapter in deploy/Dockerfile.gemma)"
