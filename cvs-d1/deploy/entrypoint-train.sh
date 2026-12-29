#!/usr/bin/env bash
# Vertex AI custom job: one LoRA per GPU, one base each, then the results go to the bucket.
#   entrypoint-train.sh gs://BUCKET/path/train.jsonl.gz gs://BUCKET/path/out [BASE ...]
# Vertex mounts every bucket of the project at /gcs/BUCKET, so gs://b/x is the file /gcs/b/x.
# Bases default to the three Gemma 4 sizes; each runs scripts/train/gemma_e4b.sh on its own GPU (CUDA_VISIBLE_DEVICES).
set -uo pipefail
TRAIN_DATA=${1:?gs:// path of the training JSONL}
OUT_DIR=${2:?gs:// folder to receive runs/ and reports/}
shift 2
BASES=${*:-gemma-4-e4b gemma-4-12b gemma-4-26b-a4b}

data=/gcs/${TRAIN_DATA#gs://}
out=/gcs/${OUT_DIR#gs://}
export MAX_LENGTH=${MAX_LENGTH:-16384}   # a B200 has the memory for the long texts
cd /app || exit 1
nvidia-smi --query-gpu=index,name,memory.total --format=csv

gpu=0
for base in $BASES; do
  echo "GPU $gpu: training $base"
  CUDA_VISIBLE_DEVICES=$gpu bash scripts/train/gemma_e4b.sh "lora_$base" "$data" - "$base" > "train_$base.log" 2>&1 &
  gpu=$((gpu + 1))
done
wait

mkdir -p "$out"
cp -R runs reports train_*.log "$out/" 2> /dev/null
ok=0
for base in $BASES; do
  if [ -f "runs/lora_$base/adapter/adapter_config.json" ]; then
    echo "$base: adapter at $OUT_DIR/runs/lora_$base/adapter"; ok=$((ok + 1))
  else
    echo "$base: FAILED, see $OUT_DIR/train_$base.log"
  fi
done
[ "$ok" -gt 0 ]
