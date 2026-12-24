#!/bin/sh
# DistLLM installer — DEPRECATED COPY.
#
# The canonical installer is scripts/install.sh in this repository; all logic
# lives there and this file is a thin shim. Run it from a checkout:
#
#   ./install.sh                 # CUDA/Docker Compose install (previous root behaviour)
#   ./install.sh --pip           # local pip install into ~/.distllm (scripts/ default)
#   ./install.sh --docker --dry-run   # print the plan without changing anything
#
# --docker mode (the old root behaviour): checks curl, git and docker, detects
# the NVIDIA driver/CUDA version, selects Dockerfile.cuda12.1 / Dockerfile.cuda12.6
# or Dockerfile accordingly, builds the image, runs `docker compose up -d`, and
# waits for the API server /health endpoint on http://localhost:8000.
#
# One-liner (distllm.ai is not configured in this repo — no CNAME or hosting):
#
#   curl -sfL https://raw.githubusercontent.com/dev25bansal-ops/distributed-llm/master/scripts/install.sh | bash
#
# Do not add logic here; edit scripts/install.sh instead.
# The curl | sh environment has no checkout, so this shim cannot resolve the
# canonical file in that case.
set -e

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)

if [ ! -f "$SCRIPT_DIR/scripts/install.sh" ]; then
    echo "This is the shim; the real installer is scripts/install.sh (not found next to this file)." >&2
    echo "Fetch it: curl -sfL https://raw.githubusercontent.com/dev25bansal-ops/distributed-llm/master/scripts/install.sh -o install.sh" >&2
    exit 1
fi

# Pass --docker first so the historical root-script behaviour is the default;
# a later --pip on the command line overrides it (last flag wins).
exec sh "$SCRIPT_DIR/scripts/install.sh" --docker "$@"
