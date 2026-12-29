# cvs-d1 on Vertex AI

One script, plain `gcloud`, top to bottom: [`deploy.sh`](deploy.sh). The step-by-step guide is [README.md](README.md); this page is the reference. It builds the serving image once (the model is
downloaded into it, nothing is downloaded when a machine starts), uploads it as a Vertex AI model, and deploys it behind
one endpoint on 1 to 8 machines with one GPU each. The model is served as published; training lives in the `training` branch.

```
                      gcloud ai endpoints          a2-ultragpu-1g, 1 x A100 80 GB each
 your batch script ──► one endpoint (the  ──┬──► machine 1: cvs-d1 serve, Gemma 4 base
                       load balancer;       ├──► machine 2
                       Google runs it)      ├──► ...                      added and removed by GPU load,
                                            └──► machine 8 (MAX_REPLICAS)  between MIN_REPLICAS and MAX_REPLICAS
```

## Before you start

- `gcloud` installed and logged in: `gcloud auth login`, then `gcloud config set project YOUR_PROJECT`.
- Billing on the project, and GPU quota in the region for the machine type (console: IAM & Admin > Quotas, search
  `custom_model_serving_nvidia_a100_80gb_gpus` for `a2-ultragpu-1g`). With no quota the last step fails with a quota
  message and everything before it stays in place; request the quota and run the script again.
- A clone of this repository; run the script from inside it. The image is built from the `cvs-d1/` folder here.

## Run

```bash
bash deploy.sh                 # Gemma 4 E4B from the ready-made image, 1 to 8 x A100 80 GB, us-central1
BUILD=1 bash deploy.sh         # same, building the image in your own project
BASE=gemma-4-12b bash deploy.sh                          # other bases are always built (20 to 60 min)
BASE=gemma-4-26b-a4b STARTUP_PERIOD=180 bash deploy.sh
MIN_REPLICAS=8 bash deploy.sh  # all 8 machines on from the start, for a big batch
bash deploy.sh quotas          # GPU quotas of the project in REGION: what the deploy can use right now
bash deploy.sh down            # undeploy, delete the endpoint and the models; images stay
```

Every setting is a variable at the top of the script; export it or edit it there.

| Variable | Default | Meaning |
|---|---|---|
| `PROJECT` | gcloud's current project | Google Cloud project |
| `REGION` | `us-central1` | region of everything |
| `BASE` | `gemma-4-e4b` | `gemma-4-e4b`, `gemma-4-12b` or `gemma-4-26b-a4b` |
| `MACHINE_TYPE` / `ACCELERATOR` | `a2-ultragpu-1g` / `nvidia-a100-80gb` | one GPU per machine; without quota for it, step 7 falls back to H100, A100 40 GB or L4 (E4B only), whichever has quota |
| `MIN_REPLICAS` / `MAX_REPLICAS` | 1 / 8 | machines always on / at most; `MAX_REPLICAS` is capped by the quota |
| `GPU_TARGET` | 60 | % GPU busy time that adds a machine |
| `STARTUP_PERIOD` | 60 | seconds between startup checks; 3 checks to load the model. 180 for the 26B |
| `BUILD` | 0 | 0 uses the ready-made public image (E4B); 1 builds the image in your project from Hugging Face |
| `PREBUILT_IMAGE` | the public E4B image | which ready-made image `BUILD=0` uses |
| `WEIGHTS_BUCKET` | empty | gs:// folder with the base's files: builds the image from them (plan B below) |
| `LOG_S3_ENDPOINT` / `LOG_S3_BUCKET` | `https://s3.sm4.tech` / `main` | where the log is copied; needs `aws` and the `AWS_*` keys |

What a run prints, in order: `[1/7]` APIs, `[2/7]` image repository, `[3/7]` "no training",
`[4/7]` the image: ready-made by default, or a 20 to 60 minute build when `BUILD=1`, another base or `WEIGHTS_BUCKET`;
`[5/7]` model upload, `[6/7]` endpoint,
`[7/7]` machines (several minutes), then one real request from `examples/request.json` and its answer, then `UP.` with the
endpoint id and the `curl` to call it. Everything printed is also in `vertex-deploy-<timestamp>.log` in the repository root.

## Call it

The endpoint speaks Jev's API ([cvs-d1/docs/api.md](cvs-d1/docs/api.md)) on `rawPredict`; the login is Google's:

```bash
URL=https://REGION-aiplatform.googleapis.com/v1/projects/PROJECT/locations/REGION/endpoints/ENDPOINT_ID:rawPredict
curl -X POST "$URL" -H "Authorization: Bearer $(gcloud auth print-access-token)" \
  -H 'Content-Type: application/json' --data @examples/request.json
```

A Google access token lives one hour. A sender for large JSONL files (fixed URL, token refreshed on 401) is a pending
piece.

## Plan B: the base's files from your own bucket

When Cloud Build in your project cannot reach Hugging Face and the ready-made image cannot be pulled, the image can be
built from a copy of the base's files in a bucket of your project:

1. Get the files from someone who can download them: `python3 -c "from huggingface_hub import snapshot_download;
   snapshot_download('google/gemma-4-E4B-it', revision='4ecc2ba63bcac23ba4a767fc87025b1450f84c9c', local_dir='gemma-4-e4b')"`
   produces a folder of about 16 GB.
2. Put it in a bucket of the project: `gcloud storage cp -r gemma-4-e4b gs://YOUR_PROJECT_ID-cvs-d1/weights/`.
3. Run `WEIGHTS_BUCKET=gs://YOUR_PROJECT_ID-cvs-d1/weights/gemma-4-e4b bash deploy.sh`. Stage 4 copies the folder into
   the build and bakes it into the image (`cvs-d1/deploy/Dockerfile.gemma-from-bucket`); nothing is downloaded from outside.

## Costs

Machines are billed while deployed, idle or not: `MIN_REPLICAS` of them always, up to `MAX_REPLICAS` under load. Take the
endpoint down when the work is done. The image build is a few dollars of Cloud Build time plus storage for the image
(16 to 55 GB, by base). 

## If it fails

| Message | Meaning | Do |
|---|---|---|
| `not logged in` / `no project` | gcloud has no account or project | `gcloud auth login`, `gcloud config set project ...` |
| `PERMISSION_DENIED` enabling APIs or creating things | the account lacks Owner/Editor on the project | ask the project owner for the role |
| step 4: `main moved: review the new revision` | the Hugging Face repo changed since the pinned commit | check the new commit on huggingface.co, update `GEMMA_REVISION` in the script and in `cvs-d1/deploy/Dockerfile.gemma` |
| step 4: build `TIMEOUT` | the download or build took over 2 hours | run again; the layers before the model are cached |
| step 7: `NO GPU QUOTA` | no GPU quota for any machine that fits the base, in the region | `bash deploy.sh quotas` shows what there is; request more in the console (IAM & Admin > Quotas), run again |
| step 5: `the ready-made image was refused` | the project may not pull images from another project | nothing: the script builds the image inside the project and goes on (20 to 60 min) |
| step 5: `Service Agent ... does not have permission` | the Vertex service account cannot read the image repository | step 2 grants it; run again. If it persists, your account lacks the right to change the repository's permissions |
| step 7: `FAILED_TO_DEPLOY ... Machine type temporarily unavailable` | Google has no free machine of that type in the region at this moment (seen for real on 2026-12-29 with `g2-standard-12` in `us-central1`) | run again in a few minutes, or with another `REGION`; nothing was created, nothing is billed |
| step 7: `THE MACHINE DID NOT COME UP IN TIME` | Google found no free machine of that type in the region within about 70 minutes | run again later, or with another `REGION`; the console shows the deployment's state |
| step 7: `Model server exited unexpectedly` or deployment timeout | the server did not answer `/health` in time | raise `STARTUP_PERIOD` (180 for the 26B); read the container log below |
| the test request returns 401 | the token expired or the account has no `aiplatform.user` role | run again; it fetches a fresh token |
| the test request returns 404 | the endpoint is not in `REGION`, or the model is still starting | wait a minute and retry the printed `curl` |

Container logs: `gcloud logging read 'resource.type=aiplatform.googleapis.com/Endpoint' --project PROJECT --limit 50`.

## What was checked, and what was not

- Every `gcloud` command and option in the script comes from the help of gcloud 596 and the Vertex AI documentation
  (custom container requirements, machine types, `rawPredict`, `deployModel`, `models.upload`).
- The Hugging Face repos of the three bases are public (no licence gate, no token) and the pinned commits were current on
  2026-12-29.
- Run for real on 2026-12-29 against a project without GPU quota: the image built (40 min) and the quota check works.
  The model upload first failed on the service agent's permission, which step 2 now grants.
- Second real run, 2026-12-29, with L4 quota: steps 5 and 6 passed (model registered from the ready-made image, endpoint
  created), step 7 picked the L4 by quota and Google answered after 35 minutes that no `g2-standard-12` was available in
  `us-central1` at that moment. Nothing was left running.
- Not yet proven: a machine with a GPU starting under Vertex AI and answering a request.
