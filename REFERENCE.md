# cvs-d1 on Vertex AI

One script, plain `gcloud`, top to bottom: [`deploy.sh`](deploy.sh). The step-by-step guide is [README.md](README.md); this page is the reference. It builds the serving image once (the model is
downloaded into it, nothing is downloaded when a machine starts), uploads it as a Vertex AI model, and deploys it behind
one endpoint on 1 to 8 machines with one GPU each. Optionally it trains LoRA adapters first, on one machine with 8 B200.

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
bash deploy.sh down            # undeploy, delete the endpoint and the models; images stay
```

Every setting is a variable at the top of the script; export it or edit it there.

| Variable | Default | Meaning |
|---|---|---|
| `PROJECT` | gcloud's current project | Google Cloud project |
| `REGION` | `us-central1` | region of everything |
| `BASE` | `gemma-4-e4b` | `gemma-4-e4b`, `gemma-4-12b` or `gemma-4-26b-a4b` |
| `MACHINE_TYPE` / `ACCELERATOR` | `a2-ultragpu-1g` / `nvidia-a100-80gb` | one GPU per machine; `a3-highgpu-1g` / `nvidia-h100-80gb` for H100 |
| `MIN_REPLICAS` / `MAX_REPLICAS` | 1 / 8 | machines always on / at most |
| `GPU_TARGET` | 60 | % GPU busy time that adds a machine |
| `STARTUP_PERIOD` | 60 | seconds between startup checks; 3 checks to load the model. 180 for the 26B |
| `BUILD` | 0 | 0 uses the ready-made public image (E4B); 1 builds the image in your project from Hugging Face |
| `PREBUILT_IMAGE` | the public E4B image | which ready-made image `BUILD=0` uses |
| `WEIGHTS_BUCKET` | empty | gs:// folder with the base's files: builds the image from them (plan B below) |
| `TRAIN` / `TRAIN_DATA` | 0 / empty | `TRAIN=1` with a local training file trains first (below) |
| `LOG_S3_ENDPOINT` / `LOG_S3_BUCKET` | `https://s3.sm4.tech` / `main` | where the log is copied; needs `aws` and the `AWS_*` keys |

What a run prints, in order: `[1/7]` APIs, `[2/7]` image repository, `[3/7]` training or "no training",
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

## Training an adapter (LoRA), step by step

Off by default (`TRAIN=0`). `TRAIN=1` with a training file turns it on; the whole deploy then takes hours, not 30 minutes,
and stage 4 builds the image in your project (the ready-made image has no adapter).

### T1. Make the training file (as long as writing the questions takes)

1. Create a plain text file named `train.jsonl`. One question per line, each line a JSON object with three fields:
   `state` (the text), `question` (what to ask about it) and `target` (the right answer). Three kinds of question:

   ```json
   {"state": "Ticket 4411: the invoice was charged twice and the customer asks for a refund.", "question": {"type": "binary", "instruction": "Does the customer ask for money back?"}, "target": true}
   {"state": "Ticket 4411: the invoice was charged twice and the customer asks for a refund.", "question": {"type": "multiclass", "instruction": "Which team should handle this?", "candidates": [{"id": "billing", "description": "billing and refunds"}, {"id": "tech", "description": "outages and bugs"}]}, "target": "billing"}
   {"state": "Ticket 4411: the invoice was charged twice and the customer asks for a refund.", "question": {"type": "multilabel", "instruction": "Which topics appear?", "candidates": [{"id": "invoice", "description": "an invoice"}, {"id": "refund", "description": "a refund"}, {"id": "outage", "description": "a service outage"}]}, "target": ["invoice", "refund"]}
   ```

   - `binary`: the target is `true` or `false`, no candidates.
   - `multiclass`: the target is the `id` of exactly one candidate.
   - `multilabel`: the target is a list of candidate ids, possibly empty `[]`.
   - Several lines may share the same `state`; the model reads the text once for all of them.
2. Write only questions whose answer **can be worked out from the text**. A question the text does not answer teaches
   the model to guess. Hard is good; unanswerable is noise.
3. How many: a few hundred lines already train a first adapter (the project's recorded run used 508 questions on 207
   texts). More texts of different kinds help more than more questions on the same texts.
4. Check the file before sending it. In the terminal, from the folder of the file:

   ```bash
   wc -l train.jsonl                                   # how many questions
   python3 -c "import json,sys; [json.loads(l) for l in open('train.jsonl')]; print('every line is valid JSON')"
   ```

   If the second command prints an error, it names the line that is broken: fix it and run it again.
5. Optional: `gzip train.jsonl` makes `train.jsonl.gz`, which the script accepts too. Keep the file where you can
   point to it with a full path (for example `/home/you/train.jsonl`).

### T2. Ask Google for the training machine (5 min to ask; minutes to days until granted)

Training runs on one machine with 8 B200 GPUs, which needs its own quota, like the GPU quota of the README:

1. Console > **IAM & Admin** > **Quotas & System Limits**.
2. Filter `custom_model_training_nvidia_b200_gpus`, pick the row of your region, tick it, **Edit quotas**, value `8`.
3. Submit and wait for Google's email. Without it, stage 3 fails with a quota message, the script says
   `TRAINING DID NOT PRODUCE AN ADAPTER` and goes on with the plain base; nothing else is lost.

### T3. Run it (hours)

```bash
TRAIN=1 TRAIN_DATA=/full/path/to/train.jsonl bash deploy.sh
```

Stage `[3/7]` now does real work. What you see, in order:

| You see | What is happening | Time |
|---|---|---|
| `[3/7] training on a4-highgpu-8g (8 x B200): gemma-4-e4b gemma-4-12b gemma-4-26b-a4b` | the stage starts | |
| `Creating gs://YOUR_PROJECT_ID-cvs-d1/...` | a storage bucket for the data and the results (first time only) | under 1 min |
| `Copying file://... to gs://...` | your training file goes to the bucket | seconds |
| `Created [https://cloudbuild...]` then build lines | Google builds the training image (no weights inside; the job downloads the bases) | 10 to 20 min |
| `training job projects/.../customJobs/...; streaming its log` | the machine with 8 GPUs is being started | 10 to 15 min before the first log line |
| `GPU 0: training gemma-4-e4b`, `GPU 1: ...`, `GPU 2: ...` | one adapter per GPU, the three sizes at the same time | |
| `preflight: 398 questions, 86.9% correct, floor 84.9%` (per base) | before training, each base is checked on the project's 398 questions; a wrong setup stops here, before spending GPU hours | 5 to 15 min |
| `train` ... then `EVAL ... done` and `ALL DONE` (per base) | the training itself, then the trained adapter is measured on the same 398 questions | hours; the project's full run took over 10 hours on one older GPU; the B200 is faster, no number measured yet |
| `gemma-4-e4b: adapter at gs://.../runs/lora_gemma-4-e4b/adapter` | the job finished and says where each adapter is | |
| `training done: the endpoint will serve the adapter gs://...` | the script picked the adapter of your `BASE` | |

Then stages 4 to 7 run as usual, and the model deployed in D7 carries the adapter.

If you close the terminal while it waits, the job keeps running on Google's side: see it in the console under
**Vertex AI > Training > Custom jobs**. Run the same command again later and it starts a new job, so instead, if you
only want to serve an adapter that already finished, wait for the pending "serve an existing adapter" option.

### T4. Read the results (2 min)

Everything the job produced is in the bucket, under the run's timestamp:

```bash
gcloud storage ls gs://YOUR_PROJECT_ID-cvs-d1/out/            # one folder per run
gcloud storage ls -r gs://YOUR_PROJECT_ID-cvs-d1/out/TIMESTAMP/ | head -40
```

- `train_gemma-4-e4b.log` (one per base): the full log of that base, including the preflight score and the final
  `EVAL` lines.
- `runs/lora_<base>/adapter/`: the adapter itself (three small files).
- `reports/lora_<base>/eval/report.json`: the adapter's answers on the 398 questions. To see the score:

  ```bash
  gcloud storage cat gs://YOUR_PROJECT_ID-cvs-d1/out/TIMESTAMP/reports/lora_gemma-4-e4b/eval/report.json \
    | python3 -c "import json,sys; p=json.load(sys.stdin)['predictions']; print(f'{100*sum(x[\"correct\"] for x in p)/len(p):.1f}% of {len(p)} questions')"
  ```

  Compare it with the base's preflight line in the log (86.9% for the small base): that difference is what the
  training bought.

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
(16 to 55 GB, by base). The training job is billed for the 8-GPU machine for as long as it runs.

## If it fails

| Message | Meaning | Do |
|---|---|---|
| `not logged in` / `no project` | gcloud has no account or project | `gcloud auth login`, `gcloud config set project ...` |
| `PERMISSION_DENIED` enabling APIs or creating things | the account lacks Owner/Editor on the project | ask the project owner for the role |
| step 4: `main moved: review the new revision` | the Hugging Face repo changed since the pinned commit | check the new commit on huggingface.co, update `GEMMA_REVISION` in the script and in `cvs-d1/deploy/Dockerfile.gemma` |
| step 4: build `TIMEOUT` | the download or build took over 2 hours | run again; the layers before the model are cached |
| step 7: `quota` in the message | no GPU quota for the machine type in the region | request it in the console (IAM & Admin > Quotas), run again |
| step 7: `Model server exited unexpectedly` or deployment timeout | the server did not answer `/health` in time | raise `STARTUP_PERIOD` (180 for the 26B); read the container log below |
| the test request returns 401 | the token expired or the account has no `aiplatform.user` role | run again; it fetches a fresh token |
| the test request returns 404 | the endpoint is not in `REGION`, or the model is still starting | wait a minute and retry the printed `curl` |

Container logs: `gcloud logging read 'resource.type=aiplatform.googleapis.com/Endpoint' --project PROJECT --limit 50`.
Training job logs: Vertex AI console > Training > Custom jobs, or `gs://PROJECT-cvs-d1/out/<timestamp>/train_<base>.log`.

## What was checked, and what was not

- Every `gcloud` command and option in the script comes from the help of gcloud 596 and the Vertex AI documentation
  (custom container requirements, machine types, `rawPredict`, `deployModel`, `models.upload`).
- The Hugging Face repos of the three bases are public (no licence gate, no token) and the pinned commits were current on
  2026-12-29.
- Not yet proven: a real run with GPU quota. The first run with quota is the test; see the table above.
