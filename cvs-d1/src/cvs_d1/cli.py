"""cvs-d1: serve | classify | eval | calibrate | compare | bench | finetune | rlcd | merge | deploy"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

DEFAULT_ADAPTER = "weights/cvs_d1_4b_vision"
HUB_ADAPTER = "Jwuthrich/selfjev-4b-vision"  # what DEFAULT_ADAPTER holds, for a pip install with no checkout
ADAPTER_FILES = ["adapter_model.safetensors", "adapter_config.json", "model.json"]
# The first module a command imports from each extra, and the extra that provides it.
EXTRAS = dict.fromkeys(("fastapi", "uvicorn", "multipart", "torch", "transformers", "peft", "safetensors", "huggingface_hub"), "serve")
EXTRAS |= {"boto3": "deploy", "bitsandbytes": "quant", "accelerate": "quant"}


def _adapter(path):
    """A local adapter directory, or a Hugging Face repo id downloaded to the HF cache (DEFAULT_ADAPTER → HUB_ADAPTER)."""
    if not path or Path(path).exists():
        return path
    repo = HUB_ADAPTER if path == DEFAULT_ADAPTER else path
    if repo.count("/") != 1 or repo.startswith((".", "/", "~")):
        raise SystemExit(f"adapter not found: {path}")
    from huggingface_hub import snapshot_download

    print(f"adapter {path} not found locally; downloading {repo} from Hugging Face", file=sys.stderr)
    return snapshot_download(repo, allow_patterns=ADAPTER_FILES)


def _scorer(a):
    """The model behind every command: the shared-prefix tree (transformers, exact) or vLLM on merged weights."""
    if a.engine == "vllm":
        from .engine.vllm import VllmScorer

        return VllmScorer(a.model_dir, max_length=a.max_length)
    if a.engine == "ollama":
        from .engine.ollama import OllamaScorer

        try:
            return OllamaScorer(a.ollama_model, a.ollama_host, max_length=a.max_length)
        except RuntimeError as e:
            raise SystemExit(f"{e}\nget the model: ollama pull hf.co/Jwuthrich/selfjev-4b-vision-GGUF:Q8_0") from None
    from .engine.tree import TreeServer

    return TreeServer(
        a.adapter,
        max_length=a.max_length,
        max_batch_tokens=a.max_batch_tokens,
        merge=not getattr(a, "fine_tuning", False),
        quantize=a.quantize,
        quantized_model=a.quantized_model,
        base=a.base,
    )


def _calibration(a, scorer):
    if not a.calibration:
        return None
    from .evaluation import calibration

    return calibration.load(a.calibration, scorer.meta, scorer.meta.get("prompt_sha"))


def _model_args(p):
    p.add_argument(
        "--adapter", default=DEFAULT_ADAPTER, help=f"LoRA adapter dir or Hugging Face repo (default {DEFAULT_ADAPTER}, else {HUB_ADAPTER})"
    )
    p.add_argument(
        "--base",
        help="base model: gemma-4-e4b, gemma-4-12b, gemma-4-26b-a4b or a Hugging Face id (default: the adapter's base, else Qwen3.5-4B)",
    )
    p.add_argument(
        "--engine",
        default="tree",
        choices=["tree", "vllm", "ollama"],
        help="tree: exact, any number of questions; vllm: merged weights; ollama: a GGUF served by Ollama (no torch)",
    )
    p.add_argument("--model-dir", help="--engine vllm: merged checkpoint from `cvs-d1 merge`")
    p.add_argument("--ollama-model", default="cvs-d1-4b", help="--engine ollama: the model name in Ollama")
    p.add_argument("--ollama-host", default="http://localhost:11434", help="--engine ollama: where Ollama listens")
    p.add_argument("--max-length", type=int, default=32768, help="state + longest question, in tokens; longer input is an error")
    p.add_argument("--max-batch-tokens", type=int, default=16384, help="packed tokens per forward pass")
    p.add_argument("--quantize", choices=["8bit", "4bit"], help="bitsandbytes weights for an 8 GB GPU (extra: quant)")
    p.add_argument(
        "--quantized-model", help="a pre-quantized checkpoint (dir or Hugging Face repo, `cvs-d1 quantize` writes one); replaces --adapter"
    )
    p.add_argument("--calibration", help="calibration JSON from `cvs-d1 calibrate` (must match model/adapter/prompt)")


def _finetune_args(p, rlcd=False):
    p.add_argument("--data", required=True, help="training JSONL or .jsonl.gz (state, question, target per line)")
    p.add_argument("--val", help="validation JSONL (default: 5%% of --data, at most 1,000 questions)")
    p.add_argument("--out", required=True, help="run directory: adapter/, adapter_last/, train_meta.json")
    p.add_argument("--init", required=rlcd, help=f"adapter to start from, e.g. {DEFAULT_ADAPTER}" + (" or a finetune run" if rlcd else ""))
    p.add_argument(
        "--base",
        help="base model: gemma-4-e4b, gemma-4-12b, gemma-4-26b-a4b or a Hugging Face id (default: the adapter's base, else Qwen3.5-4B)",
    )
    p.add_argument("--no-options-in-question", action="store_true", help="do not list every option in the question text")
    p.add_argument("--epochs", type=int, help="default: 1, or enough for 10 optimizer steps on small data (at most 10)")
    p.add_argument("--lr", type=float, help="default 2e-4 (finetune from scratch), 5e-5 (from --init, rlcd)")
    p.add_argument("--lora-r", type=int, default=64, help="LoRA rank when starting without --init")
    p.add_argument("--max-length", type=int, default=16384, help="longer questions are dropped and counted, never truncated")
    p.add_argument("--batch-tokens", type=int, default=16384, help="packed tree tokens per micro-batch (at least --max-length)")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-every", type=int, default=150)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument(
        "--soft-weight", type=float, default=0.5, help='rows with "soft" (a teacher\'s probabilities) train on (1 - w) x label + w x soft'
    )
    if rlcd:
        p.add_argument(
            "--reward", default="log=1,brier=1,spherical=1", help="weights of log, brier, spherical (proper), accuracy, confident_miss"
        )
        p.add_argument("--samples", type=int, default=8, help="sampled reports per question")
        p.add_argument("--sigma", type=float, default=0.3, help="sd of the Gaussian around the logits")
        p.add_argument("--beta", type=float, default=0.05, help="KL penalty to the --init model")


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="cvs-d1", description="Serve, evaluate and fine-tune cvs-d1-4b, an open decisions model with Jev's API."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="HTTP server with Jev's decisions API (POST /api/alpha/decisions) and POST /classify")
    _model_args(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-options-in-question", action="store_true", help="for adapters trained without the option list")
    p.add_argument(
        "--fine-tuning",
        action="store_true",
        help="also serve /v1/files and /v1/fine_tuning/jobs (LoRA unmerged; training needs GPU memory next to serving, e.g. a 48 GB card)",
    )
    p.add_argument("--home", default=os.environ.get("CVS_D1_HOME", str(Path.home() / ".cvs-d1" / "server")), help="fine-tuning state")
    p = sub.add_parser("classify", help="answer one request in the internal schema (a JSON file, or - for stdin)")
    p.add_argument("request")
    p.add_argument("--no-options-in-question", action="store_true", help="for adapters trained without the option list")
    _model_args(p)
    p = sub.add_parser("eval", help="evaluate JSONL examples; writes report.json and report.md")
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--split", nargs="*", help="only these splits (e.g. test); default all")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    _model_args(p)
    p = sub.add_parser("calibrate", help="fit temperatures on a calibration-split report; thresholds on a validation-split report")
    p.add_argument("--fit", required=True, help="report.json from `cvs-d1 eval --split calibration`")
    p.add_argument("--thresholds", help="report.json from `cvs-d1 eval --split validation`")
    p.add_argument("--out", required=True)
    p = sub.add_parser("compare", help="side-by-side markdown of two or more eval reports")
    p.add_argument("reports", nargs="+")
    p.add_argument("--names", nargs="*")
    p.add_argument("--out")
    p = sub.add_parser("bench", help="latency / throughput / memory on synthetic requests")
    _model_args(p)
    p.add_argument("--lengths", default="512,2048,8192")
    p.add_argument("--questions", default="1,4,16")
    p.add_argument("--repeats", type=int, default=20, help="max samples per row (at least 3; ~60 s budget per row)")
    p.add_argument("--out", required=True)
    _finetune_args(sub.add_parser("finetune", help="LoRA fine-tune cvs-d1's recipe (Qwen3.5 + shared-prefix tree) on your data"))
    _finetune_args(sub.add_parser("rlcd", help="RLCD (proper-scoring-rule training) from a fine-tuned adapter"), rlcd=True)
    p = sub.add_parser("quantize", help="write a 4-bit or 8-bit checkpoint of an adapter merged into Qwen3.5-4B (needs a CUDA GPU)")
    p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--bits", required=True, choices=["8bit", "4bit"])
    p.add_argument("--out", required=True)
    p = sub.add_parser("merge", help="merge a LoRA adapter into Qwen3.5-4B for --engine vllm")
    p.add_argument("--adapter", default=DEFAULT_ADAPTER)
    p.add_argument("--out", required=True)
    p = sub.add_parser("deploy", help="deploy a server: `cvs-d1 deploy aws|gcp up|down|status|list|machines`, `cvs-d1 deploy gcp group up`")
    dsub = p.add_subparsers(dest="provider", required=True)
    aws = dsub.add_parser("aws", help="an EC2 GPU box running `cvs-d1 serve` (pip install cvs-d1[deploy])")
    aws.add_argument("action", choices=["up", "down", "status", "list", "machines"])
    aws.add_argument("--name", default="cvs-d1", help="deployment name (tags, state file)")
    aws.add_argument("--instance", default="g6.xlarge", help="EC2 type; see `cvs-d1 deploy aws machines`")
    aws.add_argument("--region", default="us-east-2")
    aws.add_argument("--allow-cidr", default="0.0.0.0/0", help="who may reach the API port (the API key still applies)")
    aws.add_argument("--ref", default="master", help="git ref of this repository to deploy")
    aws.add_argument("--api-key", help="default: a new random key, printed once and kept in the state file")
    aws.add_argument("--max-hours", type=float, help="terminate the box after this many hours (a cost cap for trials)")
    aws.add_argument("--ssh", action="store_true", help="also a key pair and port 22 from this machine, for debugging")
    aws.add_argument("--no-wait", action="store_true", help="return once the instance runs, before the server is ready")
    aws.add_argument("--fine-tuning", action="store_true", help="also serve the fine-tuning routes (jobs train on the box: 48 GB GPU)")
    gcp = dsub.add_parser("gcp", help="a Compute Engine GPU VM, or a load-balanced autoscaling fleet of them (needs the gcloud CLI)")
    gcp.add_argument("action", choices=["up", "down", "status", "list", "machines", "group"])
    gcp.add_argument("group_action", nargs="?", choices=["up", "down", "status"], help="after `group`: the fleet action")
    gcp.add_argument("--name", default="cvs-d1", help="deployment name (resource names, labels, state file)")
    gcp.add_argument(
        "--project",
        default=os.environ.get("CLOUDSDK_CORE_PROJECT"),
        help="GCP project id (default: CLOUDSDK_CORE_PROJECT, then the project gcloud is set to)",
    )
    gcp.add_argument("--zone", default="us-central1-a", help="`up`: where the VM runs")
    gcp.add_argument("--regions", default="us-central1", help="`group up`: comma-separated regions, one autoscaling group in each")
    gcp.add_argument("--machine-type", help="one GPU per VM; see `cvs-d1 deploy gcp machines` (default a2-ultragpu-1g)")
    gcp.add_argument(
        "--accelerator", choices=["l4", "a100", "h100"], help="the GPU; picks its default machine type when --machine-type is absent"
    )
    gcp.add_argument("--size", help=argparse.SUPPRESS)  # forte | lobisomem | marcus
    gcp.add_argument("--base", default="gemma-4-e4b", help="base model: gemma-4-e4b, gemma-4-12b, gemma-4-26b-a4b or a Hugging Face id")
    gcp.add_argument("--adapter", help="a gs:// folder with a LoRA to serve on top of the base (default: the bare base)")
    gcp.add_argument(
        "--fine-tuning", action="store_true", help="`up`: also serve the fine-tuning routes (jobs train on the VM, next to serving)"
    )
    gcp.add_argument("--min", type=int, default=2, help="`group up`: fewest VMs per region")
    gcp.add_argument("--max", type=int, default=6, help="`group up`: most VMs per region")
    gcp.add_argument(
        "--target", type=float, default=0.7, help="`group up`: grow a group when its VMs pass this share of --rps-per-instance"
    )
    gcp.add_argument(
        "--rps-per-instance", type=float, default=8.0, help="`group up`: requests per second one VM is trusted with (measure it)"
    )
    gcp.add_argument("--allow-cidr", default="0.0.0.0/0", help="`up`: who may reach the API port (the API key still applies)")
    gcp.add_argument("--ref", default="HEAD", help="git ref of this repository to deploy")
    gcp.add_argument("--bucket", help="gs:// bucket for the source archive (default gs://<project>-cvs-d1, created if missing)")
    gcp.add_argument("--models-from", help="gs:// copy of a Hugging Face cache, for networks that cannot reach huggingface.co")
    gcp.add_argument("--api-key", help="default: a new random key, printed once and kept in the state file")
    gcp.add_argument("--max-hours", type=float, help="`up`: delete the VM after this many hours (a cost cap for trials)")
    gcp.add_argument("--spot", action="store_true", help="Spot VMs: cheaper, can be reclaimed at any time")
    gcp.add_argument("--no-wait", action="store_true", help="return once the resources exist, before the server is ready")
    gcp.add_argument("--dry-run", action="store_true", help="print the gcloud commands and create nothing")
    a = ap.parse_args(argv)
    try:
        if a.cmd != "deploy" and "gemma" in (getattr(a, "base", None) or "").lower() and getattr(a, "adapter", None) == DEFAULT_ADAPTER:
            a.adapter = None  # the default adapter is a Qwen3.5 LoRA: a Gemma base without --adapter is the bare base
        for k in () if a.cmd == "deploy" else ("adapter", "init"):  # deploy's --adapter is a gs:// folder for the VM
            own = getattr(a, "engine", "tree") in ("vllm", "ollama") or getattr(
                a, "quantized_model", None
            )  # these take their own model flags
            if getattr(a, k, None) and not (k == "adapter" and own):
                setattr(a, k, _adapter(getattr(a, k)))
        _run(a)
    except ModuleNotFoundError as e:
        root = (e.name or "").split(".")[0]
        if root == "vllm":
            raise SystemExit("--engine vllm needs vLLM: pip install vllm") from e
        extra = "train" if a.cmd in ("finetune", "rlcd") else EXTRAS.get(root)
        if not extra:
            raise
        raise SystemExit(f"cvs-d1 {a.cmd} needs the {extra} extra ({root} is missing): pip install 'cvs-d1[{extra}]'") from e


def _run(a):
    if a.cmd == "serve":
        from .server.app import serve

        scorer = _scorer(a)
        home = Path(a.home) if a.fine_tuning else None
        serve(scorer, a.host, a.port, _calibration(a, scorer), not a.no_options_in_question, fine_tuning_home=home, init_adapter=a.adapter)
    elif a.cmd == "classify":
        from .core.answers import classify
        from .core.options import with_option_lists

        scorer = _scorer(a)
        req = json.load(sys.stdin) if a.request == "-" else json.loads(Path(a.request).read_text())
        req = req if a.no_options_in_question else with_option_lists(req)  # as cvs-d1-4b was trained
        print(json.dumps(classify(scorer, req, _calibration(a, scorer)), indent=2))
    elif a.cmd == "eval":
        from .evaluation.evaluate import run

        scorer = _scorer(a)
        rep = run(scorer, a.data, a.split, _calibration(a, scorer), a.out, a.limit)
        print((Path(a.out) / "report.md").read_text())
        print(f"n={rep['meta']['n']} -> {a.out}/report.json")
    elif a.cmd == "calibrate":
        from .evaluation.calibration import fit

        print(json.dumps(fit(a.fit, a.thresholds, a.out), indent=2))
    elif a.cmd == "compare":
        from .evaluation.evaluate import compare

        md = compare([json.loads(Path(r).read_text()) for r in a.reports], a.names or [Path(r).parent.name for r in a.reports])
        if a.out:
            Path(a.out).write_text(md)
        print(md)
    elif a.cmd == "bench":
        from .evaluation.benchmark import default_grid, run

        t0 = time.perf_counter()
        scorer = _scorer(a)
        grid = default_grid(tuple(map(int, a.lengths.split(","))), tuple(map(int, a.questions.split(","))))
        run(scorer, grid, a.repeats, out_dir=a.out, load_ms=1e3 * (time.perf_counter() - t0))
        print((Path(a.out) / "bench.md").read_text())
    elif a.cmd in ("finetune", "rlcd"):
        from .training.finetune import train

        extra = {}
        if a.cmd == "rlcd":
            extra = {"reward_weights": {k: float(v) for k, v in (x.split("=") for x in a.reward.split(","))}}
            extra |= {"samples": a.samples, "sigma": a.sigma, "beta": a.beta}
        train(a.cmd, a.data, a.out, val=a.val, init=a.init, options_in_question=not a.no_options_in_question, epochs=a.epochs, lr=a.lr,
              lora_r=a.lora_r, max_length=a.max_length, batch_tokens=a.batch_tokens, grad_accum=a.grad_accum, eval_every=a.eval_every,
              seed=a.seed, soft_weight=a.soft_weight, base=a.base, **extra)  # fmt: skip
    elif a.cmd == "deploy" and a.provider == "gcp":
        _deploy_gcp(a)
    elif a.cmd == "deploy":
        from .deploy import aws

        if a.action == "machines":
            for k, (gpu, price, use) in aws.MACHINES.items():
                print(f"{k:13s} {gpu:22s} ${price:.3f}/h  {use}")
        elif a.action == "up":
            rec = aws.up(a.name, a.instance, a.region, a.allow_cidr, a.ref, a.api_key, a.max_hours, a.ssh, not a.no_wait, a.fine_tuning)
            print(json.dumps({k: rec[k] for k in rec if k != "security_group"}, indent=2))
        elif a.action == "list":
            print(json.dumps([{k: r[k] for k in ("name", "region", "instance_type", "endpoint")} for r in aws.listing()], indent=2))
        else:
            print(json.dumps(getattr(aws, a.action)(a.name), indent=2, default=str))
    elif a.cmd == "quantize":
        from .engine.qwen35 import Qwen35Scorer

        sc = Qwen35Scorer(adapter=a.adapter, quantize=a.bits)
        sc.model.save_pretrained(a.out)
        sc.tokenizer.save_pretrained(a.out)
        print(f"{a.bits} checkpoint -> {a.out}")
    elif a.cmd == "merge":
        from .engine.vllm import merge

        merge(a.adapter, a.out)
        print(f"merged -> {a.out}")


def _deploy_gcp(a):
    import shlex

    from .deploy import gcp

    show = lambda rec: {k: v for k, v in rec.items() if k != "commands"}
    if a.action == "machines":
        for k, (gpu, _, _, price, use) in gcp.MACHINES.items():
            print(f"{k:15s} {gpu:15s} {f'${price:.3f}/h' if price else 'see pricing':12s} {use}")
        return
    if a.action == "list":
        keep = ("name", "kind", "project", "machine_type", "endpoint")
        print(json.dumps([{k: r.get(k) for k in keep} for r in gcp.listing()], indent=2))
        return
    common = {
        "machine_type": a.machine_type, "accelerator": a.accelerator, "size": a.size, "base": a.base, "adapter": a.adapter,
        "ref": a.ref, "api_key": a.api_key, "hf_token": os.environ.get("HF_TOKEN"), "models_from": a.models_from,
        "bucket": a.bucket, "spot": a.spot, "wait": not a.no_wait, "dry_run": a.dry_run,
    }  # fmt: skip
    if a.action == "group":
        if not a.group_action:
            raise SystemExit("cvs-d1 deploy gcp group up|down|status")
        if a.group_action == "up":
            rec = gcp.group_up(a.name, a.project, a.regions.split(","), a.min, a.max, a.target, a.rps_per_instance, **common)
        elif a.group_action == "down":
            rec = gcp.group_down(a.name, a.dry_run)
        else:
            rec = gcp.group_status(a.name)
    elif a.action == "up":
        rec = gcp.up(a.name, a.project, a.zone, fine_tuning=a.fine_tuning, allow_cidr=a.allow_cidr, max_hours=a.max_hours, **common)
    elif a.action == "down":
        rec = gcp.down(a.name, a.dry_run)
    else:
        rec = gcp.status(a.name)
    if a.dry_run:
        print("\n".join(shlex.join(c) for c in rec["commands"]))
    else:
        print(json.dumps(show(rec), indent=2, default=str))


if __name__ == "__main__":
    main()
