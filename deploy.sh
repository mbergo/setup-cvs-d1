#!/usr/bin/env bash
# cvs-d1 on Vertex AI, in one pass. Plain gcloud, top to bottom.
#
#   bash deploy.sh          # upload the model, deploy it behind one endpoint on the GPUs the project has quota for
#   bash deploy.sh quotas   # print the GPU quotas of the project in REGION, and stop
#   bash deploy.sh down     # undeploy, delete the endpoint and the models (the images stay)
#
# What comes up:
#   - one Vertex AI endpoint (the load balancer in front; Google runs it, nothing to size)
#   - MIN_REPLICAS to MAX_REPLICAS machines behind it, each with one GPU, added and removed by GPU load
#   - the cvs-d1 server with the Gemma 4 base BASE, as published (no training)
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

MACHINE_TYPE=${MACHINE_TYPE:-a2-ultragpu-1g}          # 1 x A100 80 GB: fits all three bases. If the project has no quota
ACCELERATOR=${ACCELERATOR:-nvidia-a100-80gb}          # for it, step 7 falls back to another GPU with quota (see there)
MIN_REPLICAS=${MIN_REPLICAS:-1}                       # machines always on. For a big batch, set it equal to MAX_REPLICAS:
MAX_REPLICAS=${MAX_REPLICAS:-8}                       # a new machine takes minutes to join, the batch would wait for it
GPU_TARGET=${GPU_TARGET:-60}                          # % of GPU busy time that makes the endpoint add a machine
STARTUP_PERIOD=${STARTUP_PERIOD:-60}                  # seconds between startup checks; the model has 3 of them to load.
                                                      # 60 is enough for E4B on an A100; use 180 for gemma-4-26b-a4b

TRAIN=${TRAIN:-0}                                     # training is not in this branch (see the training branch)

LOG_S3_ENDPOINT=${LOG_S3_ENDPOINT:-https://s3.sm4.tech}   # copy of the log: an S3-compatible endpoint and a bucket;
LOG_S3_BUCKET=${LOG_S3_BUCKET:-main}                  # the keys come from AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY in the environment

# ------------------------------------------------------------------------------------------- derived names
STAMP=$(date +%Y%m%d-%H%M%S)
REPO_URL=$REGION-docker.pkg.dev/$PROJECT/$NAME
IMAGE=$REPO_URL/cvs-d1-gemma:$BASE-$STAMP
MODEL_ID=$NAME-$BASE-$STAMP
LOG=$PWD/vertex-deploy-$STAMP.log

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

# How many GPUs of one kind this project may run in REGION for serving (0 when none). Google's name for each kind is
# custom_model_serving_nvidia_<gpu>_gpus; the console shows the same names under IAM & Admin > Quotas.
quota() {
  gcloud alpha services quota list --service=aiplatform.googleapis.com --consumer="projects/$PROJECT" \
    --flatten='consumerQuotaLimits[].quotaBuckets[]' --format='value(consumerQuotaLimits.quotaBuckets.effectiveLimit)' \
    --filter="metric:aiplatform.googleapis.com/custom_model_serving_$1 AND consumerQuotaLimits.quotaBuckets.dimensions.region=$REGION" \
    2> /dev/null | head -n 1 | grep -E '^[0-9]+$' || echo 0
}

if [ "${1:-}" = quotas ]; then
  echo "GPU quotas of $PROJECT in $REGION (machines you may run at once, one GPU each):"
  echo "  A100 80 GB  (a2-ultragpu-1g):  $(quota nvidia_a100_80gb_gpus)"
  echo "  H100 80 GB  (a3-highgpu-1g):   $(quota nvidia_h100_gpus)"
  echo "  A100 40 GB  (a2-highgpu-1g):   $(quota nvidia_a100_gpus)"
  echo "  L4 24 GB    (g2-standard-12):  $(quota nvidia_l4_gpus)   (E4B only)"
  echo "  B200 (training, a4-highgpu-8g): $(gcloud alpha services quota list --service=aiplatform.googleapis.com --consumer="projects/$PROJECT" --flatten='consumerQuotaLimits[].quotaBuckets[]' --format='value(consumerQuotaLimits.quotaBuckets.effectiveLimit)' --filter="metric:aiplatform.googleapis.com/custom_model_training_nvidia_b200_gpus AND consumerQuotaLimits.quotaBuckets.dimensions.region=$REGION" 2> /dev/null | head -n 1 | grep -E '^[0-9]+$' || echo 0)"
  echo "Request more: console > IAM & Admin > Quotas, filter custom_model_serving_nvidia_a100_80gb_gpus, region $REGION."
  exit 0
fi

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
# Vertex AI pulls images with its own service account; it needs to exist and to be allowed to read this repository.
# (A fresh project has neither: the first real run stopped at step 5 without these two lines.)
PROJECT_NUMBER=$(gcloud projects describe "$PROJECT" --format 'value(projectNumber)')
gcloud beta services identity create --service aiplatform.googleapis.com --project "$PROJECT" > /dev/null 2>&1 || true
gcloud artifacts repositories add-iam-policy-binding "$NAME" --location "$REGION" --project "$PROJECT" \
  --member "serviceAccount:service-$PROJECT_NUMBER@gcp-sa-aiplatform.iam.gserviceaccount.com" \
  --role roles/artifactregistry.reader > /dev/null

# -------------------------------------------------------------------------------------------- 3. training
# This branch serves the base as published. Training an adapter first lives in the `training` branch of this repository.
if [ "$TRAIN" = 1 ]; then
  echo "TRAIN=1 is not available in this branch: use the training branch of the repository" >&2
  exit 64
fi
echo "[3/7] no training: the endpoint serves the base $BASE as published"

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
echo "[5/7] uploading model $MODEL_ID"
upload() {
  gcloud ai models upload --region "$REGION" --project "$PROJECT" --model-id "$MODEL_ID" --display-name "$MODEL_ID" \
    --container-image-uri "$IMAGE" --container-ports 8000 \
    --container-predict-route /v1/systemone --container-health-route /health \
    --container-env-vars CVS_D1_ALLOW_OPEN=1 \
    --container-startup-probe-exec "curl,-fs,http://localhost:8000/health" \
    --container-startup-probe-period-seconds "$STARTUP_PERIOD" --container-startup-probe-timeout-seconds 10 \
    --container-deployment-timeout-seconds 3600
}
if ! upload; then
  # The ready-made image lives in another project. A project that may not pull images from outside itself (an
  # organization policy) refuses it here. Then the image is built inside this project and the upload is tried again.
  if [ "$IMAGE" = "$PREBUILT_IMAGE" ]; then
    echo "the ready-made image was refused; building the image inside $PROJECT instead (20 to 60 min)"
    IMAGE=$REPO_URL/cvs-d1-gemma:$BASE-$STAMP
    gcloud builds submit --config deploy/cloudbuild.gemma.yaml --project "$PROJECT" \
      --substitutions "_IMAGE=$IMAGE,_GEMMA_BASE=$BASE,_GEMMA_REPO=$GEMMA_REPO,_GEMMA_REVISION=$GEMMA_REVISION"
    upload
  else
    exit 1
  fi
fi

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
# Which GPU: the configured one if the project has quota for it in REGION; otherwise the first of the fallbacks that
# has quota and fits the base (L4 24 GB and A100 40 GB take only the E4B and the 12B respectively). MAX_REPLICAS is
# capped by the quota. With no quota anywhere, stop here and say what to request: nothing was created in this step.
echo "[7/7] checking GPU quota in $REGION"
if [ "$ACCELERATOR" = nvidia-a100-80gb ]; then QUOTA=$(quota nvidia_a100_80gb_gpus)
elif [ "$ACCELERATOR" = nvidia-h100-80gb ]; then QUOTA=$(quota nvidia_h100_gpus)
elif [ "$ACCELERATOR" = nvidia-tesla-a100 ]; then QUOTA=$(quota nvidia_a100_gpus)
elif [ "$ACCELERATOR" = nvidia-l4 ]; then QUOTA=$(quota nvidia_l4_gpus)
else QUOTA=$MAX_REPLICAS   # a GPU this script does not know how to look up: trust the settings
fi
if [ "$QUOTA" = 0 ]; then
  echo "no quota for $ACCELERATOR; looking for another GPU with quota"
  if   [ "$(quota nvidia_a100_80gb_gpus)" != 0 ]; then MACHINE_TYPE=a2-ultragpu-1g; ACCELERATOR=nvidia-a100-80gb; QUOTA=$(quota nvidia_a100_80gb_gpus)
  elif [ "$(quota nvidia_h100_gpus)" != 0 ]; then MACHINE_TYPE=a3-highgpu-1g; ACCELERATOR=nvidia-h100-80gb; QUOTA=$(quota nvidia_h100_gpus)
  elif [ "$(quota nvidia_a100_gpus)" != 0 ] && [ "$BASE" != gemma-4-26b-a4b ]; then MACHINE_TYPE=a2-highgpu-1g; ACCELERATOR=nvidia-tesla-a100; QUOTA=$(quota nvidia_a100_gpus)
  elif [ "$(quota nvidia_l4_gpus)" != 0 ] && [ "$BASE" = gemma-4-e4b ]; then MACHINE_TYPE=g2-standard-12; ACCELERATOR=nvidia-l4; QUOTA=$(quota nvidia_l4_gpus)
  else
    echo "NO GPU QUOTA in $REGION for any machine that fits $BASE. Request it (console > IAM & Admin > Quotas," >&2
    echo "filter custom_model_serving_nvidia_a100_80gb_gpus, region $REGION), then run this script again." >&2
    echo "Everything up to here is kept; the endpoint has no machines yet." >&2
    exit 1
  fi
fi
if [ "$QUOTA" -lt "$MAX_REPLICAS" ]; then
  echo "quota allows $QUOTA x $ACCELERATOR: MAX_REPLICAS lowered from $MAX_REPLICAS to $QUOTA"
  MAX_REPLICAS=$QUOTA
fi
if [ "$MIN_REPLICAS" -gt "$MAX_REPLICAS" ]; then MIN_REPLICAS=$MAX_REPLICAS; fi
echo "[7/7] deploying $MIN_REPLICAS to $MAX_REPLICAS x $MACHINE_TYPE ($ACCELERATOR) behind endpoint $ENDPOINT"
# gcloud waits 30 minutes for this and then gives up, while Google keeps working for up to 60 (finding a machine with a
# GPU can take that long). So when gcloud stops waiting, the script keeps checking the endpoint until the machine is in.
if ! gcloud ai endpoints deploy-model "$ENDPOINT" --region "$REGION" --project "$PROJECT" \
  --model "$MODEL_ID" --display-name "$MODEL_ID" \
  --machine-type "$MACHINE_TYPE" --accelerator "type=$ACCELERATOR,count=1" \
  --min-replica-count "$MIN_REPLICAS" --max-replica-count "$MAX_REPLICAS" \
  --autoscaling-metric-specs "gpu-duty-cycle=$GPU_TARGET" \
  --traffic-split 0=100; then
  echo "gcloud stopped waiting; Google is still deploying. Checking every minute, for up to 40 more minutes..."
  for _ in $(seq 1 40); do
    sleep 60
    DEPLOYED=$(gcloud ai endpoints describe "$ENDPOINT" --region "$REGION" --project "$PROJECT" --format='value(deployedModels.id)' | tr ';' ' ')
    for d in $DEPLOYED; do
      case " $OLD_DEPLOYED " in *" $d "*) ;; *) echo "machine is in (deployed model $d)"; break 2 ;; esac
    done
    echo "$(date +%H:%M) still deploying"
  done
  NEW_DEPLOYED=$(gcloud ai endpoints describe "$ENDPOINT" --region "$REGION" --project "$PROJECT" --format='value(deployedModels.id)' | tr ';' ' ')
  if [ "$NEW_DEPLOYED" = "$OLD_DEPLOYED" ]; then
    echo "THE MACHINE DID NOT COME UP IN TIME. The region may have no $MACHINE_TYPE free right now: try again later, or" >&2
    echo "another REGION. Vertex AI console > Online prediction > endpoint $NAME shows the deployment's state." >&2
    exit 1
  fi
fi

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
