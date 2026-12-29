"""One-command GCP deployment of a cvs-d1 server, and a load-balanced autoscaling fleet of them.

  cvs-d1 deploy gcp up --machine-type a2-ultragpu-1g --accelerator a100 --fine-tuning   # one VM, one GPU
  cvs-d1 deploy gcp up --base gemma-4-12b --dry-run                                     # print the commands, create nothing
  cvs-d1 deploy gcp status --name prod
  cvs-d1 deploy gcp down --name prod
  cvs-d1 deploy gcp group up --name fleet --regions us-central1,us-east1 --min 2 --max 100
  cvs-d1 deploy gcp group status --name fleet
  cvs-d1 deploy gcp group down --name fleet

Needs the gcloud CLI, logged in to a project with GPU quota (nothing else: no Python cloud library). Every step is a
gcloud command, and --dry-run prints them instead of running them. One VM holds one GPU and one `cvs-d1 serve`; a fleet
is one managed instance group per region behind one global HTTP load balancer, each group autoscaling on the load
balancer's request rate, so capacity grows by adding VMs (and regions), never GPUs per VM.

The box: Google's Deep Learning VM image (NVIDIA driver and CUDA installed), this repository's source at a commit
(packed by `git archive`, uploaded to a bucket of the project: the VM clones nothing), `uv sync --extra serve --extra
gpu`, the base model pre-downloaded, and `cvs-d1 serve` as a systemd service on port 8000 behind a Bearer key. The key,
and the Hugging Face token when given, travel as instance metadata, not in the startup script. State lives in
~/.cvs-d1/deployments/gcp-<name>.json; every resource is named cvs-d1-<name>[-...] and labelled project=cvs-d1.

Run against a real project on 2026-12-28, one without GPU quota. Proven there, created and removed for real: the bucket
and source upload, the firewall rule, and a whole two-region fleet (instance template, health check, backend service,
both regional groups with their autoscalers, URL map, proxy and the balancer's address), and `group down` after a
`group up` that failed halfway. NOT proven: no VM ever started (every one was refused with QUOTA_EXCEEDED), so the boot
script, a healthy backend and a request served through the balancer first show on a project that has GPU quota.
"""

import json
import secrets
import shlex
import subprocess
import sys
import tempfile
import time
import unicodedata
import urllib.request
from pathlib import Path

STATE = Path.home() / ".cvs-d1" / "deployments"
PORT = 8000
IMAGE_FAMILY, IMAGE_PROJECT = "common-cu129-ubuntu-2204-nvidia-580", "deeplearning-platform-release"
HEALTH_CHECK_RANGES = "130.211.0.0/22,35.191.0.0/16"  # Google's load balancers and health checkers
SOURCE_FILES = ("pyproject.toml", "uv.lock", "README.pypi.md", "LICENSE", "src")  # what `uv sync` and the server need
# One GPU per machine type. $/h is on-demand in us-central1, read 2026-12-28; None = not read, see the pricing page.
MACHINES = {
    "g2-standard-8": ("1x L4, 24 GB", 24, "l4", None, "the cheapest GPU, and the easiest quota to get in bulk"),
    "a2-highgpu-1g": ("1x A100, 40 GB", 40, "a100", 3.673, "mid-size bases, longer texts"),
    "a2-ultragpu-1g": ("1x A100, 80 GB", 80, "a100", 5.069, "the default: every base fits, long texts, fine-tuning next to serving"),
    "a3-highgpu-1g": ("1x H100, 80 GB", 80, "h100", None, "fastest; Google sells it as Spot only: add --spot"),
}
DEFAULT_MACHINE = {"l4": "g2-standard-8", "a100": "a2-ultragpu-1g", "h100": "a3-highgpu-1g"}
SIZES = {"forte": "g2-standard-8", "lobisomem": "a2-highgpu-1g", "marcus": "a2-ultragpu-1g"}  # --size: three steps up
# GPU memory a base needs, in GB. Gemma 4 E4B is measured (an L4 serves it); the others are 2 bytes per weight plus room
# for activations, not measured.
BASES = {"gemma-4-e4b": 24, "gemma-4-12b": 40, "gemma-4-26b-a4b": 80}
DEFAULT_BASE = "gemma-4-e4b"


def machine_for(machine_type=None, accelerator=None, size=None, base=None, spot=False) -> str:
    """The machine type for the flags given; raises SystemExit when they contradict each other or the base does not fit."""
    if size:
        plain = unicodedata.normalize("NFKD", size).encode("ascii", "ignore").decode().lower()
        hit = [m for k, m in SIZES.items() if k in plain]
        if len(hit) != 1:
            raise SystemExit(f"unknown --size {size!r}")
        machine_type = machine_type or hit[0]
    machine_type = machine_type or DEFAULT_MACHINE.get((accelerator or "a100").lower())
    if machine_type not in MACHINES:
        raise SystemExit(f"unknown machine type or accelerator ({machine_type or accelerator}); see `cvs-d1 deploy gcp machines`")
    gpu, gb, family, _, _ = MACHINES[machine_type]
    if accelerator and accelerator.lower() != family:
        raise SystemExit(f"{machine_type} carries {gpu}, not --accelerator {accelerator}")
    if family == "h100" and not spot:
        raise SystemExit(f"{machine_type} is sold as Spot only when it has one GPU: add --spot (the VM can be reclaimed)")
    need = BASES.get((base or "").lower())
    if need and gb < need:
        fits = ", ".join(m for m, (_, g, *_) in MACHINES.items() if g >= need)
        raise SystemExit(f"{base} needs about {need} GB of GPU memory; {machine_type} has {gb} GB. These fit: {fits}")
    return machine_type


def startup_script(base=DEFAULT_BASE, fine_tuning=False, adapter=None, models_from=None) -> str:
    """The boot script (GCE runs it on every boot: the install part runs once). It holds no secret: the API key and the
    Hugging Face token are read from instance metadata. adapter: a gs:// folder with a LoRA to serve. models_from: a
    gs:// copy of a Hugging Face cache (`hub/`), for networks that cannot reach huggingface.co."""
    serve = f"cvs-d1 serve --host 0.0.0.0 --port {PORT}"
    if base:
        serve += f" --base {shlex.quote(base)}"
    if adapter:
        serve += " --adapter /opt/cvs-d1/adapter"
    if fine_tuning:
        serve += " --fine-tuning --home /opt/cvs-d1/state"
    get_adapter = f"gcloud storage cp -r {shlex.quote(adapter.rstrip('/') + '/*')} /opt/cvs-d1/adapter/\n" if adapter else ""
    if models_from:
        get_model = f"gcloud storage rsync -r {shlex.quote(models_from.rstrip('/'))} /opt/cvs-d1/hf\n"
        offline = "Environment=HF_HUB_OFFLINE=1\nEnvironment=TRANSFORMERS_OFFLINE=1\n"
    else:  # the server downloads what is missing on its first start; fetching it here keeps that out of the first request
        get_model = (
            f'sudo -u cvsd1 env HF_HOME=/opt/cvs-d1/hf HF_TOKEN="$HF_TOKEN" /opt/cvs-d1/.local/bin/uv run --project /opt/cvs-d1/app'
            f' --no-sync python -c "from cvs_d1.engine.gemma4 import BASES; from huggingface_hub import snapshot_download;'
            f" b='{base}'; 'gemma' in b.lower() and snapshot_download(BASES.get(b, b))\"\n"
        )
        offline = ""
    return f"""#!/bin/bash
set -euxo pipefail
exec >> /var/log/cvs-d1-setup.log 2>&1
meta() {{ curl -sf -H 'Metadata-Flavor: Google' "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || true; }}
API_KEY=$(meta cvs-d1-api-key); HF_TOKEN=$(meta hf-token); SOURCE=$(meta cvs-d1-source)
if [ ! -f /opt/cvs-d1/.installed ]; then
  id cvsd1 > /dev/null 2>&1 || useradd --create-home --home-dir /opt/cvs-d1 --shell /bin/bash cvsd1
  mkdir -p /opt/cvs-d1/app /opt/cvs-d1/adapter /opt/cvs-d1/hf /opt/cvs-d1/state
  gcloud storage cp "$SOURCE" /tmp/cvs-d1-src.tar.gz
  tar -xzf /tmp/cvs-d1-src.tar.gz -C /opt/cvs-d1/app
  {get_adapter}  chown -R cvsd1:cvsd1 /opt/cvs-d1
  sudo -u cvsd1 bash -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
  sudo -u cvsd1 bash -c 'cd /opt/cvs-d1/app && /opt/cvs-d1/.local/bin/uv sync --frozen --no-dev --extra serve --extra gpu'
  {get_model}  chown -R cvsd1:cvsd1 /opt/cvs-d1
  touch /opt/cvs-d1/.installed
fi
cat > /etc/cvs-d1.env <<ENV
CVS_D1_API_KEYS=$API_KEY
HF_TOKEN=$HF_TOKEN
ENV
chmod 600 /etc/cvs-d1.env
cat > /etc/systemd/system/cvs-d1.service <<'UNIT'
[Unit]
Description=cvs-d1 decisions API
After=network-online.target

[Service]
User=cvsd1
WorkingDirectory=/opt/cvs-d1/app
EnvironmentFile=/etc/cvs-d1.env
Environment=HF_HOME=/opt/cvs-d1/hf
{offline}ExecStart=/opt/cvs-d1/.local/bin/uv run --no-sync {serve}
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now cvs-d1
"""


# Failures that pass on their own. Seen on a real project (2026-12-28): the connection to Google dropping in the middle
# of a command, and "The resource ... is not ready" for a resource whose previous operation is still running.
TRANSIENT = ("ConnectionError", "Connection aborted", "RemoteDisconnected", "Connection reset", "timed out",
             "HTTPError 500", "HTTPError 502", "HTTPError 503", "is not ready")  # fmt: skip
GONE = ("was not found", "notFound", "NOT_FOUND", "does not exist", "matched no objects")  # a delete of what is not there


class Runner:
    """Runs gcloud commands, or (dry_run) only records them. `commands` is what ran or would run, in order.

    A command that fails on the network is tried again (3 attempts); a create that then says "already exists" did its
    work on the lost attempt. `failed` collects the check=False commands that failed for a reason not listed in ok_if."""

    def __init__(self, project=None, dry_run=False):
        self.project, self.dry_run, self.commands, self.failed = project, dry_run, [], []

    def __call__(self, *args, check=True, capture=False, ok_if=()) -> str:
        cmd = ["gcloud", *map(str, args), *(["--project", self.project] if self.project else []), "--quiet"]
        self.commands.append(cmd)
        if self.dry_run:
            return ""
        for attempt in range(3):
            r = subprocess.run(cmd, text=True, capture_output=True)
            err = r.stderr or ""
            if not r.returncode or not any(t in err for t in TRANSIENT):
                break
            time.sleep(10 * (attempt + 1))
        if not capture and err:
            print(err, end="", file=sys.stderr)  # gcloud reports its progress on stderr
        if r.returncode and attempt and "already exists" in err:
            return ""
        if r.returncode and not any(t in err for t in ok_if):
            if check:
                raise SystemExit(f"failed ({r.returncode}): {shlex.join(cmd)}\n{err}".rstrip())
            self.failed.append(shlex.join(cmd))
        return (r.stdout or "").strip()

    def must_be_clean(self, name):
        """After the deletes of a `down`: keep the state file and stop when one of them failed, so no VM is forgotten."""
        if self.failed:
            raise SystemExit(f"'{name}' is NOT fully removed (its state file is kept); these failed:\n  " + "\n  ".join(self.failed)
                             + f"\nrun `cvs-d1 deploy gcp down --name {name}` again")  # fmt: skip

    def text(self) -> str:
        return "\n".join(shlex.join(c) for c in self.commands)


def _state(name) -> Path:
    return STATE / f"gcp-{name}.json"


def _save(name, record):
    STATE.mkdir(parents=True, exist_ok=True)
    _state(name).write_text(json.dumps(record, indent=2))
    _state(name).chmod(0o600)  # holds the API key


def _load(name) -> dict:
    if not _state(name).exists():
        raise SystemExit(f"no GCP deployment named '{name}' ({_state(name)} is missing); `cvs-d1 deploy gcp list` shows what exists")
    return json.loads(_state(name).read_text())


def _healthy(url: str) -> bool:
    try:
        return json.loads(urllib.request.urlopen(f"{url}/health", timeout=5).read()).get("status") == "ok"
    except Exception:
        return False


def _secret_file(tmp: Path, name: str, value: str) -> Path:
    p = tmp / name
    p.write_text(value)
    p.chmod(0o600)
    return p


def _pack_source(ref: str, out: Path, repo=None) -> str:
    """git archive of what the server needs at `ref` -> out; returns the commit hash."""
    repo = repo or Path(__file__).resolve().parents[3]
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], text=True, capture_output=True)
    if ref == "HEAD" and (dirty := git("status", "--porcelain", "--", *SOURCE_FILES).stdout.strip()):
        # The VM runs the commit, not the working tree: without this the fleet would quietly serve the older code.
        raise SystemExit("the VM runs committed code, and these changes are not committed:\n" + dirty
                         + "\ncommit them, or pass --ref <commit> to deploy an earlier state on purpose")  # fmt: skip
    found = git("rev-parse", "--verify", f"{ref}^{{commit}}")
    if found.returncode:
        raise SystemExit(f"--ref {ref!r} is not a commit of this repository")
    sha = found.stdout.strip()
    packed = git("archive", "--format=tar.gz", "-o", str(out), sha, *SOURCE_FILES)
    if packed.returncode:  # a file the server needs is missing from that commit
        raise SystemExit(f"cannot pack commit {sha[:12]}: {packed.stderr.strip()}")
    return sha


def _default_project() -> str | None:
    """The project the gcloud CLI is set to (`gcloud config set project ...`), or None when there is none."""
    try:
        r = subprocess.run(["gcloud", "config", "get-value", "project"], text=True, capture_output=True)
    except OSError:  # no gcloud on this machine
        return None
    value = r.stdout.strip()
    return value if not r.returncode and value and value != "(unset)" else None


def _upload(g: Runner, name, project, bucket, ref, tmp: Path) -> tuple[str, str]:
    """Create the bucket if missing and put the source archive in it; returns (gs:// url, commit)."""
    bucket = bucket or f"gs://{project}-cvs-d1"
    archive = tmp / "src.tar.gz"
    sha = "dry-run" if g.dry_run else _pack_source(ref, archive)
    if g.dry_run or g("storage", "buckets", "describe", bucket, check=False, capture=True) == "":
        g("storage", "buckets", "create", bucket, "--uniform-bucket-level-access", check=False, capture=True)  # exists: fine
    url = f"{bucket.rstrip('/')}/{name}/src-{sha[:12]}.tar.gz"
    g("storage", "cp", archive, url)
    return url, sha


def _instance_flags(name, machine, tmp: Path, api_key, source, hf_token, script: str, spot, max_hours) -> list[str]:
    """Flags shared by `instances create` and `instance-templates create`."""
    files = [f"startup-script={_secret_file(tmp, 'startup.sh', script)}", f"cvs-d1-api-key={_secret_file(tmp, 'api-key', api_key)}"]
    if hf_token:
        files.append(f"hf-token={_secret_file(tmp, 'hf-token', hf_token)}")
    flags = [
        f"--machine-type={machine}",
        f"--image-family={IMAGE_FAMILY}",
        f"--image-project={IMAGE_PROJECT}",
        "--boot-disk-size=200GB",
        "--boot-disk-type=pd-ssd",
        "--maintenance-policy=TERMINATE",  # a VM with a GPU cannot live-migrate
        f"--tags=cvs-d1-{name}",
        f"--labels=project=cvs-d1,name=cvs-d1-{name}",
        "--scopes=storage-ro,logging-write,monitoring-write",
        f"--metadata=install-nvidia-driver=True,cvs-d1-source={source}",
        "--metadata-from-file=" + ",".join(files),
    ]
    if spot:
        flags += ["--provisioning-model=SPOT", "--instance-termination-action=DELETE"]
    elif max_hours:  # a cost cap: Compute Engine deletes the VM after this long
        flags += [f"--max-run-duration={int(max_hours * 3600)}s", "--instance-termination-action=DELETE"]
    return flags


def up(
    name,
    project,
    zone="us-central1-a",
    machine_type=None,
    accelerator=None,
    size=None,
    base=DEFAULT_BASE,
    adapter=None,
    fine_tuning=False,
    allow_cidr="0.0.0.0/0",
    ref="HEAD",
    api_key=None,
    hf_token=None,
    models_from=None,
    bucket=None,
    max_hours=None,
    spot=False,
    wait=True,
    dry_run=False,
):
    """Launch one VM with one GPU; returns the deployment record (endpoint, key, commands). Raises if `name` exists."""
    project = project or _default_project()
    if not project:
        raise SystemExit("no project: pass --project, set CLOUDSDK_CORE_PROJECT, or run `gcloud config set project ...`")
    if _state(name).exists() and not dry_run:
        raise SystemExit(f"deployment '{name}' exists ({_state(name)}); `cvs-d1 deploy gcp down --name {name}` first")
    machine = machine_for(machine_type, accelerator, size, base, spot)
    api_key = api_key or "sj-" + secrets.token_urlsafe(24)
    g = Runner(project, dry_run)
    record = {"name": name, "kind": "vm", "project": project, "zone": zone, "machine_type": machine, "base": base,
              "adapter": adapter, "fine_tuning": fine_tuning, "api_key": api_key, "instance": f"cvs-d1-{name}"}  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        source, record["commit"] = _upload(g, name, project, bucket, ref, tmp)
        record["source"] = source
        g("compute", "firewall-rules", "create", f"cvs-d1-{name}", f"--allow=tcp:{PORT}", f"--source-ranges={allow_cidr}",
          f"--target-tags=cvs-d1-{name}", f"--description=cvs-d1 {name}: API port")  # fmt: skip
        try:
            g("compute", "instances", "create", f"cvs-d1-{name}", f"--zone={zone}",
              *_instance_flags(name, machine, tmp, api_key, source, hf_token, startup_script(base, fine_tuning, adapter, models_from),
                               spot, max_hours))  # fmt: skip
        except SystemExit:  # e.g. no quota or no capacity: leave nothing behind
            g("compute", "firewall-rules", "delete", f"cvs-d1-{name}", check=False, capture=True)
            g("storage", "rm", source, check=False, capture=True)
            raise
    record["commands"] = g.commands
    if dry_run:
        return record | {"dry_run": True}
    ip = g("compute", "instances", "describe", f"cvs-d1-{name}", f"--zone={zone}",
           "--format=value(networkInterfaces[0].accessConfigs[0].natIP)", capture=True)  # fmt: skip
    record |= {"endpoint": f"http://{ip}:{PORT}", "launched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _save(name, {k: v for k, v in record.items() if k != "commands"})
    if wait:
        record["ready"] = _wait(record["endpoint"])
    return record


def _wait(url, minutes=40) -> bool:
    deadline = time.time() + minutes * 60
    while not _healthy(url) and time.time() < deadline:
        time.sleep(20)
    return _healthy(url)


def down(name, dry_run=False):
    rec = _load(name)
    if rec.get("kind") == "group":
        return group_down(name, dry_run)
    g = Runner(rec["project"], dry_run)
    g("compute", "instances", "delete", rec["instance"], f"--zone={rec['zone']}", check=False, ok_if=GONE)
    g("compute", "firewall-rules", "delete", f"cvs-d1-{name}", check=False, ok_if=GONE)
    g("storage", "rm", rec["source"], check=False, ok_if=GONE)
    if not dry_run:
        g.must_be_clean(name)
        _state(name).unlink()
    return rec | {"commands": g.commands}


def status(name):
    rec = _load(name)
    if rec.get("kind") == "group":
        return group_status(name)
    g = Runner(rec["project"])
    state = g(
        "compute", "instances", "describe", rec["instance"], f"--zone={rec['zone']}", "--format=value(status)", check=False, capture=True
    )
    return rec | {"state": state or "not found", "healthy": _healthy(rec["endpoint"])}


def listing():
    return [json.loads(p.read_text()) for p in sorted(STATE.glob("gcp-*.json"))] if STATE.exists() else []


def group_up(
    name,
    project,
    regions=("us-central1",),
    min_replicas=2,
    max_replicas=6,
    target=0.7,
    rps_per_instance=8.0,
    machine_type=None,
    accelerator=None,
    size=None,
    base=DEFAULT_BASE,
    adapter=None,
    ref="HEAD",
    api_key=None,
    hf_token=None,
    models_from=None,
    bucket=None,
    spot=False,
    wait=True,
    dry_run=False,
):
    """A fleet: one autoscaling managed instance group per region, all behind one global HTTP load balancer.

    Each group holds min_replicas..max_replicas VMs (one GPU each) and grows when its VMs pass `target` of
    rps_per_instance requests per second, the rate one VM is trusted with: measure it on a single VM first
    (docs/gcp_runbook.md). VMs take traffic only from Google's load balancer; clients reach the balancer's address, and
    the API key still applies. Fine-tuning is not offered on a fleet: a job would train on one VM and its model would
    exist only there."""
    project = project or _default_project()
    if not project:
        raise SystemExit("no project: pass --project, set CLOUDSDK_CORE_PROJECT, or run `gcloud config set project ...`")
    if _state(name).exists() and not dry_run:
        raise SystemExit(f"deployment '{name}' exists ({_state(name)}); `cvs-d1 deploy gcp group down --name {name}` first")
    if not 0 < min_replicas <= max_replicas:
        raise SystemExit("--min must be at least 1 and at most --max")
    if not 0 < target <= 1 or rps_per_instance <= 0:
        raise SystemExit("--target is a share between 0 and 1, and --rps-per-instance is positive")
    regions = [r for r in regions if r]
    if not regions or len(set(regions)) != len(regions):
        raise SystemExit("--regions needs one or more distinct regions, e.g. us-central1,us-east1")
    machine = machine_for(machine_type, accelerator, size, base, spot)
    api_key = api_key or "sj-" + secrets.token_urlsafe(24)
    g, n = Runner(project, dry_run), f"cvs-d1-{name}"
    record = {"name": name, "kind": "group", "project": project, "regions": regions, "machine_type": machine, "base": base,
              "adapter": adapter, "min": min_replicas, "max": max_replicas, "target": target,
              "rps_per_instance": rps_per_instance, "api_key": api_key}  # fmt: skip
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        source, record["commit"] = _upload(g, name, project, bucket, ref, tmp)
        record["source"] = source
        _save_partial = lambda: None if dry_run else _save(name, {k: v for k, v in record.items() if k != "commands"})
        _save_partial()  # from here on `group down` can remove whatever exists, even after a failure halfway
        g("compute", "firewall-rules", "create", n, f"--allow=tcp:{PORT}", f"--source-ranges={HEALTH_CHECK_RANGES}",
          f"--target-tags={n}", f"--description=cvs-d1 {name}: load balancer and health checks only")  # fmt: skip
        script = startup_script(base, False, adapter, models_from)
        g("compute", "instance-templates", "create", n,
          *_instance_flags(name, machine, tmp, api_key, source, hf_token, script, spot, None))  # fmt: skip
    g("compute", "health-checks", "create", "http", n, "--global", f"--port={PORT}", "--request-path=/health",
      "--check-interval=15s", "--timeout=10s", "--healthy-threshold=2", "--unhealthy-threshold=3")  # fmt: skip
    g("compute", "backend-services", "create", n, "--global", "--protocol=HTTP", "--port-name=http", f"--health-checks={n}",
      "--load-balancing-scheme=EXTERNAL_MANAGED", "--timeout=300s", "--connection-draining-timeout=120s")  # fmt: skip
    for region in regions:
        mig = f"{n}-{region}"
        # ANY: the group places VMs in whichever zones of the region have the machine type and capacity. The default
        # (spread evenly over every zone) is refused for a GPU machine type, which no region offers in all its zones.
        g("compute", "instance-groups", "managed", "create", mig, f"--region={region}", f"--template={n}", f"--size={min_replicas}",
          f"--health-check={n}", "--initial-delay=2400", "--target-distribution-shape=ANY",
          "--instance-redistribution-type=NONE")  # fmt: skip
        g("compute", "instance-groups", "managed", "set-named-ports", mig, f"--region={region}", f"--named-ports=http:{PORT}")
        g("compute", "backend-services", "add-backend", n, "--global", f"--instance-group={mig}", f"--instance-group-region={region}",
          "--balancing-mode=RATE", f"--max-rate-per-instance={rps_per_instance:g}")  # fmt: skip
        g("compute", "instance-groups", "managed", "set-autoscaling", mig, f"--region={region}", f"--min-num-replicas={min_replicas}",
          f"--max-num-replicas={max_replicas}", f"--target-load-balancing-utilization={target:g}", "--cool-down-period=2400")  # fmt: skip
    g("compute", "url-maps", "create", n, f"--default-service={n}")
    g("compute", "target-http-proxies", "create", n, f"--url-map={n}")
    g("compute", "forwarding-rules", "create", n, "--global", f"--target-http-proxy={n}", "--ports=80",
      "--load-balancing-scheme=EXTERNAL_MANAGED")  # fmt: skip
    record["commands"] = g.commands
    if dry_run:
        return record | {"dry_run": True}
    ip = g("compute", "forwarding-rules", "describe", n, "--global", "--format=value(IPAddress)", capture=True)
    record |= {"endpoint": f"http://{ip}", "launched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    _save(name, {k: v for k, v in record.items() if k != "commands"})
    if wait:
        record["ready"] = _wait(record["endpoint"], minutes=60)
    return record


def group_down(name, dry_run=False):
    """Remove a fleet, front to back; each step tolerates a resource that is already gone (a failed `group up`)."""
    rec = _load(name)
    g, n = Runner(rec["project"], dry_run), f"cvs-d1-{name}"
    g("compute", "forwarding-rules", "delete", n, "--global", check=False, ok_if=GONE)
    g("compute", "target-http-proxies", "delete", n, check=False, ok_if=GONE)
    g("compute", "url-maps", "delete", n, check=False, ok_if=GONE)
    g("compute", "backend-services", "delete", n, "--global", check=False, ok_if=GONE)
    for region in rec["regions"]:
        g("compute", "instance-groups", "managed", "delete", f"{n}-{region}", f"--region={region}", check=False, ok_if=GONE)
    g("compute", "health-checks", "delete", n, "--global", check=False, ok_if=GONE)
    g("compute", "instance-templates", "delete", n, check=False, ok_if=GONE)
    g("compute", "firewall-rules", "delete", n, check=False, ok_if=GONE)
    g("storage", "rm", rec["source"], check=False, ok_if=GONE)
    if not dry_run:
        g.must_be_clean(name)
        _state(name).unlink()
    return rec | {"commands": g.commands}


def group_status(name):
    rec = _load(name)
    g, n = Runner(rec["project"]), f"cvs-d1-{name}"
    groups = {}
    for region in rec["regions"]:
        out = g("compute", "instance-groups", "managed", "describe", f"{n}-{region}", f"--region={region}",
                "--format=value(targetSize,status.isStable)", check=False, capture=True)  # fmt: skip
        size, _, stable = out.partition("\t")
        groups[region] = {"instances": int(size) if size.isdigit() else None, "stable": stable == "True"}
    endpoint = rec.get("endpoint")
    return rec | {
        "groups": groups,
        "instances": sum(v["instances"] or 0 for v in groups.values()),
        "healthy": bool(endpoint) and _healthy(endpoint),
    }
