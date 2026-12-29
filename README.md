# Setup CVS-D1

> **Note: adapter training (LoRA) is disabled in this setup because of time constraints.** The model is served as
> published. ~~When time allows, training a small adapter on a few hundred of our own questions is a job of a few GPU
> hours, at almost no cost next to the serving machines, and in this project's measurements such adapters added
> between 5 and 17 points of accuracy on this kind of task (the exact gain for this base is not measured yet).
> The `training` branch of this repository holds the ready-to-run version.~~

## The pieces, in plain words

- **The model** is a reader. You give it a text and questions about the text; it answers each question with
  *yes/no*, or by picking one option, and says how sure it is. It never writes paragraphs. It only judges.
- **The weights** are the model's brain, saved as one big file (16 to 55 GB, depending on the size you choose).
  They are published openly by their maker. We download them once and put them inside our software image.
- **The base** is which size of the model you use: small (fast, the default), medium or large. All three fit on the
  machine we use. Their names are in `REFERENCE.md`.
- **The model is used as published.** ~~No training is involved~~: the base answers from what it already knows, and on
  the project's test of 398 questions the small base gets 86.9% right that way.
- **The image** is a box with our software, the weights, and everything they need, built once and reused.
- **A machine** is one computer with one GPU (the chip that runs the model). One machine serves one copy of the model.
- **The endpoint** is the front door. You send requests to one address; Google spreads them over the machines
  behind it, and adds or removes machines as the load changes. You never talk to a machine directly.
- **Quota** is Google's permission to rent GPUs in a region. New projects have zero. You request it; Google grants it in
  minutes to days. Nothing with a GPU runs before that.
- **Vertex AI** is the Google Cloud service that runs all of the above for us.

## Part A: things to have before you start

### A1. A Google Cloud project with billing (10 min if you create one)

1. Open https://console.cloud.google.com and log in with your Google account.
2. Top bar, left of the search box: click the project name, then **New project**. Give it a name, click **Create**.
3. Wait for the notification bell to say the project was created, then click it to switch to the new project.
4. Left menu > **Billing** > **Link a billing account**. Pick the account that pays. Without this, nothing can be created.
5. Write down the **project ID** (the lowercase one with numbers, shown under the project name on the dashboard).
   The commands below use it as `YOUR_PROJECT_ID`.

If the project already exists, you only need step 5, and the role **Owner** or **Editor** on it (ask the project owner).

### A2. GPU quota (5 min to ask; minutes to days until granted)

1. Left menu > **IAM & Admin** > **Quotas & System Limits**.
2. In the filter box type `custom_model_serving_nvidia_a100_80gb_gpus` and press Enter.
3. Pick the row for the region you will use (`us-central1` unless you change it) and tick its box.
4. Click **Edit quotas** (top right). Type `8` as the new value (one GPU per machine, 8 machines), a one-line reason
   ("serving a decision model on Vertex AI"), your phone, then **Submit request**.
5. Google answers by email. To see what the project has right now, from inside the repository folder (Part C):

   ```bash
   bash deploy.sh quotas
   ```

   It prints one line per GPU type with the number of machines allowed. The deploy uses the first type that has quota
   and never asks for more machines than the quota allows; with zero everywhere it stops at step D7 and says what to
   request.

### A3. A terminal with `git` and `gcloud` (10 min)

1. Open a terminal (Linux or macOS). On Windows, install WSL first (Microsoft Store > Ubuntu) and use its terminal.
2. Check git: type `git --version`. You should see a version number. If not: `sudo apt install git` (Ubuntu) or
   `xcode-select --install` (macOS).
3. Install gcloud: follow https://cloud.google.com/sdk/docs/install for your system. At the end, **close the terminal
   and open a new one**, so the command is found.
4. Check it: type `gcloud version`. You should see `Google Cloud SDK` and a number.

Nothing else. No passwords from anyone: the model weights are public, the code is public.

## Part B: log in and pick the project (2 min)

1. Type `gcloud auth login` and press Enter. The browser opens.
2. In the browser, pick your Google account, click **Allow**. The page says you are authenticated.
3. Back in the terminal you should see `You are now logged in as [your@email]`.
4. Type `gcloud config set project YOUR_PROJECT_ID` (the ID from A1, step 5). You should see `Updated property [core/project]`.
5. Type `gcloud config get-value project`. It prints the project ID back. You are set.

## Part C: get the code (1 min)

1. Type `git clone https://github.com/mbergo/setup-cvs-d1.git`. You see `Cloning into 'setup-cvs-d1'...` and then your prompt again.
2. Type `cd setup-cvs-d1`.
3. Type `ls`. You should see `README.md  REFERENCE.md  cvs-d1  deploy.sh`. The `cvs-d1` folder is the server's source
   code, copied here at one fixed commit (`cvs-d1/SOURCE_COMMIT`); you never need to open it.

Every command below is typed from inside this folder.

## Part D: run the deploy (15 to 30 min, mostly waiting)

Type exactly:

```bash
bash deploy.sh
```

It is one script that runs from top to bottom and prints a numbered line when each stage starts. Here is every stage,
what you see, and how long it takes. You do not type anything until it ends.

### D1. `[1/7] enabling the APIs` (1 to 2 min)

Turns on the Google services the script uses: Vertex AI, Artifact Registry, Cloud Build, Cloud Storage.
You see `Operation ... finished successfully`.

### D2. `[2/7] Artifact Registry repository` (under 1 min)

Creates the shelf where the image will be stored. First time: `Created repository [cvs-d1]`. Next times: nothing,
it already exists.

### D3. ~~`[3/7] no training`~~ (0)

~~Prints one line and moves on.~~ The model is used as published.

### D4. `[4/7] using the ready-made image` (seconds)

The image with the software and the weights is already built and published (it was built from this same source).
Nothing to download from outside Google. The stage prints the image name and moves on.

### D5. `[5/7] uploading model` (2 to 5 min)

Registers the image as a Vertex AI model. You see `Waiting for operation ...` and then `Uploaded Vertex AI model`.

If the project is not allowed to pull images from outside itself (a company policy), this step says
`the ready-made image was refused; building the image inside ...` and builds the image in your project: 20 to 60
minutes of build lines, then the upload again. Nothing to do on your side.

### D6. `[6/7] endpoint` (under 1 min)

Creates the front door. First time: `Created Vertex AI endpoint`. The script then prints `endpoint id` followed by a
long number. That number is the address you will call.

### D7. `[7/7] checking GPU quota` then `deploying 1 to N x <machine>` (10 to 60 min)

First the script reads the project's GPU quota and prints which GPU it will use and how many machines at most
(the A100 80 GB if the project may run it; otherwise the first of H100, A100 40 GB, L4 that has quota). Then it
starts the first machine and loads the model onto its GPU: `Waiting for operation ...` for a long time, then
`Deployed a model to the endpoint`. Finding a free GPU machine can take Google up to an hour; if the first wait runs
out you see `gcloud stopped waiting; Google is still deploying` and the script keeps checking every minute. Only after
40 more minutes does it give up, with `THE MACHINE DID NOT COME UP IN TIME`: then try again later or in another region.

**If it says `NO GPU QUOTA`:** the project has no GPU quota yet (Part A2). Everything before it is kept and no machine
was created. Request the quota, wait for Google's email, and run the same command again: it skips what exists and goes
straight to the machines.

### D8. The test request (seconds)

The script sends one real request (the file `cvs-d1/examples/request.json`, a short text with a few questions) and prints the
answer: a JSON with `"questions": [...]`, one entry per question, each with the chosen answer and a confidence
between 0 and 1.

### D9. `UP.` (done)

The last lines print the endpoint id, the exact `curl` command to call it, where the machine logs are, and how to take
it all down. Everything the script printed is also saved to a file named `vertex-deploy-<date>.log` in the folder.
If something failed, this file is what to send.

## Part E: call it yourself (seconds)

1. Copy the `curl` command the script printed at the end. It looks like this:

   ```bash
   curl -X POST https://us-central1-aiplatform.googleapis.com/v1/projects/YOUR_PROJECT_ID/locations/us-central1/endpoints/ENDPOINT_ID:rawPredict \
     -H "Authorization: Bearer $(gcloud auth print-access-token)" \
     -H 'Content-Type: application/json' --data @cvs-d1/examples/request.json
   ```

2. Paste it in the terminal and press Enter. You get the same JSON answer as in D8.
3. Open `cvs-d1/examples/request.json` in any text editor. Change the `"state"` text and the questions. Save.
4. Run the same `curl` again. The answers follow your new text.

The `Bearer` part is your own Google login; it is valid for one hour, and the command fetches a fresh one each time.
The full request format (question types, options, images) is in `cvs-d1/docs/api.md`.

## Part F: use 8 machines for a big batch

1. By default the endpoint keeps 1 machine on and adds up to 8 when the GPUs are busy. A new machine takes 10 to 25
   minutes to join. For a large batch, start all 8 at once:

   ```bash
   MIN_REPLICAS=8 bash deploy.sh
   ```

   (Skips what exists; only D7 runs again, 10 to 25 min.)
2. Send the work through the endpoint address from D6, one request per text, with a fresh Google token every hour.
   A sender for large JSONL files is a pending piece; until then any HTTP client that can refresh the token works.

## Part G: take it down when done (5 to 10 min)

```bash
bash deploy.sh down
```

Machines are billed every hour they are on, busy or idle. You see `undeploying ...`, `deleting endpoint ...`,
`deleting model ...`, then `[down] done`.

## Other sizes, other regions, weights from a bucket

All of that is a variable at the top of `deploy.sh` and is explained in [`REFERENCE.md`](REFERENCE.md). The default
run above needs none of it.

## When something fails

The table in [`REFERENCE.md`](REFERENCE.md) lists each message, what it means and what to do.
The two most common: not logged in (do Part B again) and no quota (Part A2).

## What is proven and what is not

Every command in the script comes from Google's own documentation and from the `gcloud` help, and the script was run
against a real project without GPU quota: every stage up to the machines was accepted. What no one has seen yet is a machine with a GPU actually starting under Vertex AI: the first
run on a project with quota is that test. Treat its result as the first real number.
