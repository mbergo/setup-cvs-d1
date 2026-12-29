#!/usr/bin/env bash
# cvs-d1 on Vertex AI, in one pass. Plain gcloud, top to bottom.
#
#   bash deploy.sh          # build the image, upload the model, deploy it behind one endpoint
#   bash deploy.sh down     # undeploy, delete the endpoint and the models (the images stay)
#
# What comes up:
#   - one Vertex AI endpoint (the load balancer in front; Google runs it, nothing to size)
#   - MIN_REPLICAS to MAX_REPLICAS machines behind it, each with one GPU, added and removed by GPU load
#   - the cvs-d1 server with the Gemma 4 base BASE, zero-shot (no adapter) unless TRAIN=1 produced one
#
# What it needs: gcloud logged in (gcloud auth login), a project with billing, and GPU quota in REGION for
# MACHINE_TYPE. The server's source is the cvs-d1/ folder next to this script (cvs-d1/SOURCE_COMMIT says which commit).
#
# Settings: edit the block below, or export the variable before running (export BASE=gemma-4-12b).
# Everything printed also goes to the log file named at the end; LOG_S3_* copies that file to a bucket.

set -euo pipefail
cd "$(dirname "$0")"    # this folder, whatever directory the script is called from

# ---------------------------------------------------------------------------------------------------- settings
PROJECT=${PROJECT:-$(gcloud config get-value project 2> /dev/null)}
REGION=${REGION:-us-central1}
NAME=${NAME:-cvs-d1}                                  # prefix of everything created
BASE=${BASE:-gemma-4-e4b}                             # gemma-4-e4b | gemma-4-12b | gemma-4-26b-a4b
BUILD=${BUILD:-0}                                     # 0 = use the ready-made image below (fast); 1 = build the image in
                                                      # your project (20 to 60 min; downloads the base from Hugging Face)
PREBUILT_IMAGE=${PREBUILT_IMAGE:-us-central1-docker.pkg.dev/pinot01/cvs-d1/cvs-d1-gemma:gemma-4-e4b}   # public; E4B only
WEIGHTS_BUCKET=${WEIGHTS_BUCKET:-}                    # plan B when Hugging Face is unreachable: gs://bucket/folder holding
                                                      # the base's files (REFERENCE.md); builds the image from them

MACHINE_TYPE=${MACHINE_TYPE:-a2-ultragpu-1g}          # 1 x A100 80 GB: fits all three bases
ACCELERATOR=${ACCELERATOR:-nvidia-a100-80gb}          # must match MACHINE_TYPE (a3-highgpu-1g: nvidia-h100-80gb)
MIN_REPLICAS=${MIN_REPLICAS:-1}                       # machines always on. For a big batch, set it equal to MAX_REPLICAS:
MAX_REPLICAS=${MAX_REPLICAS:-8}                       # a new machine takes minutes to join, the batch would wait for it
GPU_TARGET=${GPU_TARGET:-60}                          # % of GPU busy time that makes the endpoint add a machine
STARTUP_PERIOD=${STARTUP_PERIOD:-60}                  # seconds between startup checks; the model has 3 of them to load.
                                                      # 60 is enough for E4B on an A100; use 180 for gemma-4-26b-a4b

TRAIN=${TRAIN:-0}                                     # 1 = train LoRAs first, on one machine with 8 x B200 (REFERENCE.md)
TRAIN_DATA=${TRAIN_DATA:-}                            # local training file, one question per line (cvs-d1/docs/finetune.md)
TRAIN_MACHINE=${TRAIN_MACHINE:-a4-highgpu-8g}         # the only machine with B200 on Google Cloud: 8 of them
TRAIN_ACCELERATOR=${TRAIN_ACCELERATOR:-NVIDIA_B200}
TRAIN_BASES=${TRAIN_BASES:-gemma-4-e4b gemma-4-12b gemma-4-26b-a4b}   # one per GPU, in parallel

LOG_S3_ENDPOINT=${LOG_S3_ENDPOINT:-https://s3.sm4.tech}   # copy of the log: an S3-compatible endpoint and a bucket;
LOG_S3_BUCKET=${LOG_S3_BUCKET:-main}                  # the keys come from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in the environment

# ------------------------------------------------------------------------------------------- derived names
STAMP=$(date +%Y%m%d-%H%M%S)
REPO_URL=$REGION-docker.pkg.dev/$PROJECT/$NAME
IMAGE=$REPO_URL/cvs-d1-gemma:$BASE-$STAMP
TRAIN_IMAGE=$REPO_URL/cvs-d1-train:$STAMP
BUCKET=gs://$PROJECT-$NAME
MODEL_ID=$NAME-$BASE-$STAMP
LOG=$PWD/vertex-deploy-$STAMP.log
case $TRAIN_DATA in "" | /*) ;; *) TRAIN_DATA=$PWD/$TRAIN_DATA ;; esac   # the script changes folder below

# The Hugging Face repo of each base and the commit to bake: these are the three bases src/cvs_d1/engine/gemma4.py knows.
# Checked on 2026-12-29; the build stops if the repo's main branch moved past this commit, so a new model is reviewed first.
if [ "$BASE" = gemma-4-e4b ]; then
  GEMMA_REPO=google/gemma-4-E4B-it
  GEMMA_REVISION=4ecc2ba63bcac23ba4a767fc87025b1450f84c9c
elif [ "$BASE" = gemma-4-12b ]; then
  GEMMA_REPO=google/gemma-4-12B-it
  GEMMA_REVISION=43c9d014b231474fa7212dbb48a762566c2b255d
elif [ "$BASE" = gemma-4-26b-a4b ]; then
  GEMMA_REPO=google/gemma-4-26B-A4B
  GEMMA_REVISION=24548b62aa021d562695c04aaf7758a1ea47990b
else
  echo "BASE must be gemma-4-e4b, gemma-4-12b or gemma-4-26b-a4b (got '$BASE')" >&2
  exit 64
fi

# --------------------------------------------------------------------------------------------------- the log
# Everything below is printed and written to $LOG. When the script ends, for any reason, the log is copied
# to the S3 bucket if LOG_S3_ENDPOINT and LOG_S3_BUCKET are set and the aws command exists.
exec > >(tee -a "$LOG") 2>&1
finish() {
  echo
  echo "Log: $LOG"
  if [ -n "$LOG_S3_ENDPOINT" ] && [ -n "$LOG_S3_BUCKET" ] && command -v aws > /dev/null; then
    aws --endpoint-url "$LOG_S3_ENDPOINT" s3 cp "$LOG" "s3://$LOG_S3_BUCKET/cvs-d1-vertex/$LOG" && echo "Log copied to s3://$LOG_S3_BUCKET/cvs-d1-vertex/$LOG"
  else
    echo "Log not copied to s3://$LOG_S3_BUCKET: it needs the aws command and AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in the environment"
  fi
}
trap finish EXIT

echo "cvs-d1 on Vertex AI: project $PROJECT, region $REGION, base $BASE, $MIN_REPLICAS to $MAX_REPLICAS x $MACHINE_TYPE"
[ -n "$PROJECT" ] || { echo "no project: gcloud config set project PROJECT_ID" >&2; exit 64; }
ACCOUNT=$(gcloud auth list --filter=status:ACTIVE --format='value(account)')
[ -n "$ACCOUNT" ] || { echo "not logged in: gcloud auth login" >&2; exit 64; }
echo "logged in as $ACCOUNT"

# ------------------------------------------------------------------------------------------------- 0. source
# Everything the images need is in cvs-d1/: the server's code, its container files, the 398-question preflight set.
cd cvs-d1
echo "[0/7] building the cvs-d1 source at commit $(cat SOURCE_COMMIT)"

# ------------------------------------------------------------------------------------------------------ down
if [ "${1:-}" = down ]; then
  echo "[down] removing everything named $NAME-* in $REGION (images and the bucket stay)"
  for endpoint in $(gcloud ai endpoints list --region "$REGION" --filter="displayName=$NAME" --format='value(name.basename())'); do
    for deployed in $(gcloud ai endpoints describe "$endpoint" --region "$REGION" --format='value(deployedModels.id)' | tr ';' ' '); do
      echo "undeploying $deployed from endpoint $endpoint"
      gcloud ai endpoints undeploy-model "$endpoint" --region "$REGION" --deployed-model-id "$deployed" --quiet
    done
    echo "deleting endpoint $endpoint"
    gcloud ai endpoints delete "$endpoint" --region "$REGION" --quiet
  done
  for model in $(gcloud ai models list --region "$REGION" --filter="displayName:$NAME-" --format='value(name.basename())'); do
    echo "deleting model $model"
    gcloud ai models delete "$model" --region "$REGION" --quiet
  done
  echo "[down] done"
  exit 0
fi

# ------------------------------------------------------------------------------------------------ 1. APIs
echo "[1/7] enabling the APIs (Vertex AI, Artifact Registry, Cloud Build, Cloud Storage)"
gcloud services enable aiplatform.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  storage.googleapis.com --project "$PROJECT"

# ------------------------------------------------------------------------------------ 2. image repository
echo "[2/7] Artifact Registry repository $REPO_URL"
if ! gcloud artifacts repositories describe "$NAME" --location "$REGION" --project "$PROJECT" > /dev/null 2>&1; then
  gcloud artifacts repositories create "$NAME" --location "$REGION" --repository-format docker --project "$PROJECT"
fi

# ------------------------------------------------------------------------------------- 3. optional training
# One Vertex custom job on a machine with 8 B200: one LoRA per GPU for each base in TRAIN_BASES (docs/finetune.md).
# The job reads the training file from the bucket and writes runs/ and reports/ back to it. If the job fails, the
# script says so and goes on: the endpoint then serves the bare base (reports/competitors/eval_local: 86.9% for E4B).
ADAPTER_URI=
if [ "$TRAIN" = 1 ]; then
  echo "[3/7] training on $TRAIN_MACHINE (8 x B200): $TRAIN_BASES"
  [ -f "$TRAIN_DATA" ] || { echo "TRAIN_DATA must be a local file (got '$TRAIN_DATA')" >&2; exit 64; }
  if ! gcloud storage buckets describe "$BUCKET" --project "$PROJECT" > /dev/null 2>&1; then
    gcloud storage buckets create "$BUCKET" --location "$REGION" --project "$PROJECT"
  fi
  gcloud storage cp "$TRAIN_DATA" "$BUCKET/train/$STAMP/$(basename "$TRAIN_DATA")" --project "$PROJECT"
  gcloud builds submit --config deploy/cloudbuild.train.yaml --substitutions "_IMAGE=$TRAIN_IMAGE" --project "$PROJECT"
  JOB=$(gcloud ai custom-jobs create --region "$REGION" --project "$PROJECT" --display-name "$NAME-train-$STAMP" \
    --worker-pool-spec "replica-count=1,machine-type=$TRAIN_MACHINE,accelerator-type=$TRAIN_ACCELERATOR,accelerator-count=8,container-image-uri=$TRAIN_IMAGE" \
    --args "$BUCKET/train/$STAMP/$(basename "$TRAIN_DATA"),$BUCKET/out/$STAMP,$TRAIN_BASES" \
    --format 'value(name)')
  echo "training job $JOB; streaming its log (this takes hours)"
  gcloud ai custom-jobs stream-logs "$JOB" --region "$REGION" --project "$PROJECT" || true
  STATE=$(gcloud ai custom-jobs describe "$JOB" --region "$REGION" --project "$PROJECT" --format 'value(state)')
  if [ "$STATE" = JOB_STATE_SUCCEEDED ] && gcloud storage ls "$BUCKET/out/$STAMP/runs/lora_$BASE/adapter/adapter_config.json" > /dev/null 2>&1; then
    ADAPTER_URI=$BUCKET/out/$STAMP/runs/lora_$BASE/adapter
    echo "training done: the endpoint will serve the adapter $ADAPTER_URI"
  else
    echo "TRAINING DID NOT PRODUCE AN ADAPTER FOR $BASE (job state $STATE): serving the bare base instead"
    echo "the job's own log is in $BUCKET/out/$STAMP/ and in the Vertex AI console under Training > Custom jobs"
  fi
else
  echo "[3/7] no training (TRAIN=0): the endpoint serves the base $BASE as published"
fi

# -------------------------------------------------------------------------------------- 4. serving image
# Three ways to get the image, in order of preference:
#   ready-made (default): the public image built from this same source, pulled from inside Google; nothing to build.
#   WEIGHTS_BUCKET set:   Cloud Build copies the base's files from your bucket and builds the image from them.
#   BUILD=1:              Cloud Build builds the image here, downloading the base from Hugging Face (20 to 60 min).
if [ -n "$WEIGHTS_BUCKET" ]; then
  echo "[4/7] building $IMAGE from the weights in $WEIGHTS_BUCKET"
  gcloud builds submit --config deploy/cloudbuild.gemma-from-bucket.yaml --project "$PROJECT" \
    --substitutions "_IMAGE=$IMAGE,_GEMMA_BASE=$BASE,_WEIGHTS_BUCKET=$WEIGHTS_BUCKET"
elif [ "$BUILD" = 1 ] || [ "$BASE" != gemma-4-e4b ]; then
  # THE MODEL IS DOWNLOADED HERE, once, into the image: the machines never download anything when they start.
  echo "[4/7] building $IMAGE with $GEMMA_REPO @ $GEMMA_REVISION"
  gcloud builds submit --config deploy/cloudbuild.gemma.yaml --project "$PROJECT" \
    --substitutions "_IMAGE=$IMAGE,_GEMMA_BASE=$BASE,_GEMMA_REPO=$GEMMA_REPO,_GEMMA_REVISION=$GEMMA_REVISION"
else
  IMAGE=$PREBUILT_IMAGE
  echo "[4/7] using the ready-made image $IMAGE (set BUILD=1 to build your own)"
fi

# ------------------------------------------------------------------------------------------ 5. the model
# Vertex forwards each request to /v1/systemone (Jev's API, docs/api.md) and checks /health on port 8000.
# Vertex's own login protects the endpoint, so the container runs open (CVS_D1_ALLOW_OPEN=1).
# The startup check gives the server time to load the model before health checks begin.
# With an adapter, --artifact-uri makes Vertex copy that folder and hand it to the server (deploy/entrypoint-gemma.sh).
echo "[5/7] uploading model $MODEL_ID"
gcloud ai models upload --region "$REGION" --project "$PROJECT" --model-id "$MODEL_ID" --display-name "$MODEL_ID" \
  --container-image-uri "$IMAGE" --container-ports 8000 \
  --container-predict-route /v1/systemone --container-health-route /health \
  --container-env-vars CVS_D1_ALLOW_OPEN=1 \
  --container-startup-probe-exec "curl,-fs,http://localhost:8000/health" \
  --container-startup-probe-period-seconds "$STARTUP_PERIOD" --container-startup-probe-timeout-seconds 10 \
  --container-deployment-timeout-seconds 3600 \
  ${ADAPTER_URI:+--artifact-uri "$ADAPTER_URI"}

# --------------------------------------------------------------------------------------- 6. the endpoint
echo "[6/7] endpoint $NAME"
ENDPOINT=$(gcloud ai endpoints list --region "$REGION" --project "$PROJECT" --filter="displayName=$NAME" --format='value(name.basename())' | head -n 1)
if [ -z "$ENDPOINT" ]; then
  gcloud ai endpoints create --region "$REGION" --project "$PROJECT" --display-name "$NAME"
  ENDPOINT=$(gcloud ai endpoints list --region "$REGION" --project "$PROJECT" --filter="displayName=$NAME" --format='value(name.basename())' | head -n 1)
fi
echo "endpoint id $ENDPOINT"
# what is already deployed there, to be removed once the new model is live
OLD_DEPLOYED=$(gcloud ai endpoints describe "$ENDPOINT" --region "$REGION" --project "$PROJECT" --format='value(deployedModels.id)' | tr ';' ' ')

# ------------------------------------------------------------------------------------- 7. the machines
# $MIN_REPLICAS to $MAX_REPLICAS machines of $MACHINE_TYPE, one GPU each, scaled on GPU busy time.
# --traffic-split 0=100 sends all traffic to the model being deployed. If this step fails with a quota message,
# the project has no GPU quota in $REGION yet: request it in the console (IAM & Admin > Quotas) and run again.
echo "[7/7] deploying $MIN_REPLICAS to $MAX_REPLICAS x $MACHINE_TYPE ($ACCELERATOR) behind endpoint $ENDPOINT"
gcloud ai endpoints deploy-model "$ENDPOINT" --region "$REGION" --project "$PROJECT" \
  --model "$MODEL_ID" --display-name "$MODEL_ID" \
  --machine-type "$MACHINE_TYPE" --accelerator "type=$ACCELERATOR,count=1" \
  --min-replica-count "$MIN_REPLICAS" --max-replica-count "$MAX_REPLICAS" \
  --autoscaling-metric-specs "gpu-duty-cycle=$GPU_TARGET" \
  --traffic-split 0=100

for deployed in $OLD_DEPLOYED; do
  echo "undeploying the previous model $deployed"
  gcloud ai endpoints undeploy-model "$ENDPOINT" --region "$REGION" --project "$PROJECT" --deployed-model-id "$deployed" --quiet
done

# ----------------------------------------------------------------------------------------------- test
URL=https://$REGION-aiplatform.googleapis.com/v1/projects/$PROJECT/locations/$REGION/endpoints/$ENDPOINT:rawPredict
echo "sending cvs-d1/examples/request.json to $URL"
curl -s -X POST "$URL" -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H "Content-Type: application/json" --data @examples/request.json
echo
echo
echo "UP. Endpoint $ENDPOINT in $REGION, model $MODEL_ID, $MIN_REPLICAS to $MAX_REPLICAS x $MACHINE_TYPE."
echo "Call it with a Google access token and Jev's request body (docs/api.md):"
echo "  curl -X POST $URL -H \"Authorization: Bearer \$(gcloud auth print-access-token)\" -H 'Content-Type: application/json' --data @cvs-d1/examples/request.json"
echo "Container logs: gcloud logging read 'resource.type=aiplatform.googleapis.com/Endpoint' --project $PROJECT --limit 50"
echo "Take it down: bash deploy.sh down"
