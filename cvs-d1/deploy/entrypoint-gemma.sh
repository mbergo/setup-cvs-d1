#!/usr/bin/env bash
# Starts `cvs-d1 serve` on the Gemma 4 base baked into the image (CVS_D1_BASE). PORT is honoured (Cloud Run sets it).
# An adapter is served when it is mounted at /adapter, or when Vertex AI hands one over in AIP_STORAGE_URI
# (the gs:// copy Vertex makes of the folder given to `gcloud ai models upload --artifact-uri`).
set -euo pipefail
if [[ -z "${CVS_D1_API_KEYS:-}" && "${CVS_D1_ALLOW_OPEN:-0}" != 1 ]]; then
  echo "refusing to start: CVS_D1_API_KEYS is empty, so the API would answer anyone. Set it, or CVS_D1_ALLOW_OPEN=1 on a private network." >&2
  exit 64
fi
PY="uv run --no-sync python"

adapter_dir=/adapter
if [[ ! -f /adapter/adapter_config.json && -n "${AIP_STORAGE_URI:-}" ]]; then
  # Fetch the adapter files from the bucket with the machine's own credentials (no gcloud in the image: the metadata
  # server hands out a token for the service account the model runs as, which Vertex lets read this folder).
  bucket_and_path=${AIP_STORAGE_URI#gs://}
  bucket=${bucket_and_path%%/*}
  path=${bucket_and_path#*/}
  token=$(curl -fs -H "Metadata-Flavor: Google" \
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token" \
    | $PY -c "import json, sys; print(json.load(sys.stdin)['access_token'])")
  mkdir -p /tmp/adapter
  for f in adapter_config.json adapter_model.safetensors model.json; do
    object=$($PY -c "import urllib.parse, sys; print(urllib.parse.quote(sys.argv[1], safe=''))" "$path/$f")
    curl -fs -H "Authorization: Bearer $token" -o "/tmp/adapter/$f" \
      "https://storage.googleapis.com/storage/v1/b/$bucket/o/$object?alt=media" \
      || { [[ $f == model.json ]] || echo "could not fetch $AIP_STORAGE_URI/$f" >&2; rm -f "/tmp/adapter/$f"; }
  done
  if [[ -f /tmp/adapter/adapter_config.json && -f /tmp/adapter/adapter_model.safetensors ]]; then
    adapter_dir=/tmp/adapter
    echo "adapter fetched from $AIP_STORAGE_URI"
  else
    echo "no usable adapter at $AIP_STORAGE_URI: serving the bare base" >&2
  fi
fi

args=(--host 0.0.0.0 --port "${PORT:-8000}")
if [[ -f $adapter_dir/adapter_config.json ]]; then
  args+=(--adapter "$adapter_dir")   # the base is read from the adapter's own config
else
  args+=(--base "${CVS_D1_BASE:-gemma-4-e4b}")   # bare base, zero-shot
fi
exec uv run --no-sync cvs-d1 serve "${args[@]}" "$@"
