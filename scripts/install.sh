#!/bin/sh
# DistLLM — installer (canonical). The repo-root install.sh is a thin shim
# that forwards here; all installer logic lives in this file. POSIX sh
# compatible (verified with dash); works via `curl ... | sh` or `bash`.
#
#   curl -sfL https://raw.githubusercontent.com/dev25bansal-ops/distributed-llm/master/scripts/install.sh | sh
#
# Modes:
#   (default)    Local pip install: clone into ${DISTLLM_DIR:-~/.distllm}/distributed-llm,
#                `pip install -e .`, optional CUDA torch + ".[backends]",
#                wrapper scripts in ~/.distllm/bin. Starts nothing.
#   --docker     CUDA-aware Docker Compose install (the historical root
#                install.sh flow): check curl/git/docker, detect CUDA, pick
#                Dockerfile.cuda12.1 / Dockerfile.cuda12.6 / Dockerfile,
#                build, bring up coordinator + 2 workers, wait for /health.
#   --pip        Same as the default (explicit form; the root shim passes
#                --docker first, so a user-supplied --pip overrides it).
#   --dry-run    Print the commands that would run and change nothing.
#                Combinable with --docker; intended for CI smoke tests.
#   --help       Show usage.
#
# The last of --pip/--docker wins. Environment: DISTLLM_DIR (install dir),
# DISTLLM_MODEL (--docker mode summary only; docker-compose.yml pins the
# model). Note: distllm.ai is not configured in this repo (no CNAME or
# hosting config), so the raw GitHub URL above is the advertised one-liner.

set -eu

REPO_URL="https://github.com/dev25bansal-ops/distributed-llm.git"

MODE="pip"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: install.sh [--pip | --docker] [--dry-run] [--help]

  --pip       Local pip install into ~/.distllm (default)
  --docker    CUDA/Docker Compose install (coordinator + 2 workers)
  --dry-run   Print planned commands without changing anything
  --help      Show this help

Environment: DISTLLM_DIR overrides the install directory.
EOF
}

for arg in "$@"; do
    case "$arg" in
        --pip)     MODE="pip" ;;
        --docker)  MODE="docker" ;;
        --dry-run) DRY_RUN=1 ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$arg" >&2; usage >&2; exit 2 ;;
    esac
done

# run CMD... — execute CMD, or just print it under --dry-run.
run() {
    if [ "$DRY_RUN" = "1" ]; then
        printf '  [dry-run] %s\n' "$*"
    else
        "$@"
    fi
}

# ── CUDA detection (pure functions; unit-tested by
#    tests/infrastructure/test_install_sh_cuda_ptr.py) ──────────────────────
#
# cuda_version_from_smi_header: read the CUDA version from plain `nvidia-smi`
# output. There is NO `--query-gpu=cuda_version` field (nvidia-smi answers
# `Field "cuda_version" is not a valid field to query.` and exits 0), so the
# version comes from the table header: modern drivers print
# `CUDA UMD Version: 13.5`, older ones `CUDA Version: 12.4`. Same parsing as
# distllm/cli/devices.py::_nvidia_smi_cuda_version — keep the two in sync.
cuda_version_from_smi_header() {
    # stdin: full or partial `nvidia-smi` output; stdout: "MAJOR.MINOR" or "".
    awk '
        /CUDA UMD Version:/ { sub(/.*CUDA UMD Version:[ \t]*/, ""); v = $1 }
        !v && /CUDA Version:/ { sub(/.*CUDA Version:[ \t]*/, ""); v = $1 }
        END {
            if (v != "") {
                sub(/[|,\r].*/, "", v)
                if (v ~ /^[0-9]+\.[0-9]+/) print v
            }
        }
    ' | head -1 | cut -d. -f1,2
}

# cuda_from_driver_major: fall back to the NVIDIA CUDA compatibility table
# when the header is unreadable. The FIRST column of that table gives the
# toolkit a Linux driver branch supports (drivers >= 580.x: CUDA 13.0;
# >= 570.x: CUDA 12.8; >= 560.x: CUDA 12.6; >= 550.x: CUDA 12.4;
# >= 525.x: CUDA 12.0; >= 450.x: CUDA 11.x; older: unsupported here).
# Conservative on purpose: it returns the per-branch *floor* version, which
# maps to the oldest CUDA image the driver can still run. Input is the
# driver's leading integer (e.g. 570 or 570.86.10 -> 570); stdout "MAJOR.MINOR".
cuda_from_driver_major() {
    d="$1"
    case "$d" in
        ''|*[!0-9]*) return 0 ;;
    esac
    if [ "$d" -ge 580 ]; then
        echo "13.0"
    elif [ "$d" -ge 570 ]; then
        echo "12.8"
    elif [ "$d" -ge 560 ]; then
        echo "12.6"
    elif [ "$d" -ge 550 ]; then
        echo "12.4"
    elif [ "$d" -ge 525 ]; then
        echo "12.0"
    elif [ "$d" -ge 450 ]; then
        echo "11.0"
    else
        return 0
    fi
}

# select_dockerfile: map a CUDA "MAJOR.MINOR" version to the docker image
# tag and Dockerfile to build. Echoes "TAG DOCKERFILE"; for versions older
# than the supported floor it echoes "12.1.0 Dockerfile.cuda12.1" and warns
# on stderr. Pure: no filesystem or docker access.
select_dockerfile() {
    v="$1"
    cuda_major="${v%%.*}"
    cuda_minor="${v#*.}"
    case "$cuda_major" in
        ''|*[!0-9]*) cuda_major=0 ;;
    esac
    case "$cuda_minor" in
        ''|*[!0-9]*) cuda_minor=0 ;;
    esac
    if [ "$cuda_major" -ge 13 ] || { [ "$cuda_major" -eq 12 ] && [ "$cuda_minor" -ge 8 ]; }; then
        echo "12.8.0 Dockerfile"
    elif [ "$cuda_major" -eq 12 ] && [ "$cuda_minor" -ge 6 ]; then
        echo "12.6.0 Dockerfile.cuda12.6"
    elif [ "$cuda_major" -eq 12 ] && [ "$cuda_minor" -ge 1 ]; then
        echo "12.1.0 Dockerfile.cuda12.1"
    else
        printf 'WARN: CUDA %s.%s is below the supported floor (12.1); trying CUDA 12.1.\n' \
            "$cuda_major" "$cuda_minor" >&2
        echo "12.1.0 Dockerfile.cuda12.1"
    fi
}

# detect_cuda_version: nvidia-smi header first, then NVML's driver->CUDA
# compatibility via `nvidia-smi --query-gpu=driver_version` as a fallback,
# then nvcc. Echoes "MAJOR.MINOR" and returns 0 if anything was found;
# echoes nothing and returns 1 otherwise. Each probe is isolated so a broken
# tool or missing binary cannot kill the script (set -e).
detect_cuda_version() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        hdr=$(nvidia-smi 2>/dev/null || true)
        v=$(printf '%s\n' "$hdr" | cuda_version_from_smi_header)
        if [ -n "$v" ]; then
            echo "$v"
            return 0
        fi
        drv=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' \r' || true)
        drv_major="${drv%%.*}"
        v=$(cuda_from_driver_major "$drv_major")
        if [ -n "$v" ]; then
            echo "$v"
            return 0
        fi
    fi
    if command -v nvcc >/dev/null 2>&1; then
        v=$(nvcc --version 2>/dev/null | sed -n 's/.*release \([0-9][0-9]*\.[0-9][0-9]*\).*/\1/p' | head -1 || true)
        if [ -n "$v" ]; then
            echo "$v"
            return 0
        fi
    fi
    return 1
}

# Test hook: `DISTLLM_INSTALL_SOURCE_ONLY=1 . scripts/install.sh` defines the
# pure helpers above and stops before any side effect (used by
# tests/infrastructure/test_install_sh_cuda_ptr.py). Executed directly, the
# var just exits 0 cleanly.
if [ "${DISTLLM_INSTALL_SOURCE_ONLY:-0}" = "1" ]; then
    # shellcheck disable=SC2317  # exit branch is reached when executed, not sourced
    return 0 2>/dev/null || exit 0
fi

BOLD="\033[1m"
GREEN="\033[0;32m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
CYAN="\033[0;36m"
NC="\033[0m"

# Portable colored line: expand escapes in DATA, not in the format string.
# (POSIX printf has no %b in every shell; expand explicitly instead.)
color() {
    c="$1"
    shift
    printf '%b%s%b\n' "$c" "$*" "$NC"
}

color "${BOLD}${CYAN}" "DistLLM — Distributed LLM Inference"
color "${CYAN}" "Pool GPUs across all your devices to run models no single machine can handle"
printf '\n'

# ── Detect OS ──────────────────────────────────────────────────────────
OS="$(uname -s)"
ARCH="$(uname -m)"
PLATFORM=""
case "$OS" in
    Linux)   PLATFORM="linux" ;;
    Darwin)  PLATFORM="macos" ;;
    MINGW*|MSYS*) PLATFORM="windows" ;;
    *)       color "$YELLOW" "Unknown OS: $OS. Attempting install anyway..." ;;
esac
printf '%b  OS:%b %s  %bArch:%b %s  %bPlatform:%b %s%b\n' \
    "$BOLD" "$NC" "$OS" "$BOLD" "$NC" "$ARCH" "$BOLD" "$NC" "$PLATFORM" "$NC"

# ============================================================================
# --docker mode: CUDA-aware Docker Compose install
# (Ported from the former repo-root install.sh, with the clone URL fixed.)
# ============================================================================
if [ "$MODE" = "docker" ]; then
    info()  { printf "${CYAN} INFO${NC}  %s\n" "$*"; }
    ok()    { printf "${GREEN}  OK${NC}  %s\n" "$*"; }
    warn()  { printf "${YELLOW} WARN${NC}  %s\n" "$*"; }
    fail()  { printf "${RED}FAIL${NC}  %s\n" "$*"; exit 1; }

    DISTLLM_DIR="${DISTLLM_DIR:-$HOME/.distllm}"
    MODEL="${DISTLLM_MODEL:-roneneldan/TinyStories-1M}"

    info "Checking prerequisites..."
    for cmd in curl git docker; do
        if ! command -v "$cmd" >/dev/null 2>&1; then
            if [ "$DRY_RUN" = "1" ]; then
                warn "$cmd not found (ignored under --dry-run)"
            else
                fail "$cmd is required but not installed. Install it and re-run."
            fi
        fi
    done
    ok "curl, git, docker found (or ignored: dry-run)"

    if ! docker info >/dev/null 2>&1; then
        if [ "$DRY_RUN" = "1" ]; then
            warn "Docker daemon not reachable (ignored under --dry-run)"
        else
            fail "Docker daemon is not running. Start Docker and re-run."
        fi
    fi
    ok "Docker daemon running (or ignored: dry-run)"

    # CUDA detection: nvidia-smi table header (CUDA UMD Version / CUDA
    # Version), then driver->CUDA compatibility, then nvcc. The old code
    # parsed `--query-gpu=driver_version` AS IF it were a CUDA version
    # (driver 621.47 was reported as "CUDA 621.47"); see the helpers above.
    CUDA_VERSION=$(detect_cuda_version || true)
    if [ -n "$CUDA_VERSION" ]; then
        CUDA_MAJOR="${CUDA_VERSION%%.*}"
        CUDA_MINOR="${CUDA_VERSION#*.}"
        info "CUDA detected: $CUDA_VERSION"
    else
        CUDA_MAJOR=""
        CUDA_MINOR=""
    fi
    CUDA_MINOR="${CUDA_MINOR:-0}"

    if [ -z "$CUDA_MAJOR" ]; then
        if [ "$DRY_RUN" = "1" ]; then
            warn "No CUDA detected (dry-run: assuming 12.8 to print the plan)."
            CUDA_MAJOR=12
            CUDA_MINOR=8
        else
            fail "No NVIDIA GPU / CUDA detected. Distributed LLM requires CUDA-capable GPUs."
        fi
    fi

    # Map CUDA version to Docker image tag / Dockerfile
    SELECTION=$(select_dockerfile "$CUDA_MAJOR.$CUDA_MINOR")
    CUDA_TAG="${SELECTION%% *}"
    DOCKERFILE="${SELECTION#* }"
    ok "CUDA $CUDA_MAJOR.$CUDA_MINOR detected, using $DOCKERFILE"

    # Determine docker compose command ($DC intentionally unquoted: two words)
    if docker compose version >/dev/null 2>&1; then
        DC="docker compose"
    elif docker-compose version >/dev/null 2>&1; then
        DC="docker-compose"
    elif [ "$DRY_RUN" = "1" ]; then
        warn "Docker Compose not found (ignored under --dry-run)"
        DC="docker compose"
    else
        fail "Neither 'docker compose' nor 'docker-compose' found. Install Docker Compose."
    fi

    # nvidia-container-toolkit check (best-effort auto-install on apt/yum)
    if ! docker info 2>/dev/null | grep -qi "nvidia"; then
        warn "nvidia-container-toolkit not detected."
        if [ "$DRY_RUN" = "1" ]; then
            echo "  [dry-run] would install nvidia-container-toolkit (apt/yum) and reconfigure the docker runtime"
        else
            if [ -f /etc/os-release ]; then
                # shellcheck source=/dev/null
                . /etc/os-release
                OS_ID="${ID:-unknown}"
            else
                OS_ID="unknown"
            fi
            case "$OS_ID" in
                ubuntu|debian)
                    curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | \
                        gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg 2>/dev/null || true
                    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
                        sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
                        tee /etc/apt/sources.list.d/nvidia-container-toolkit.list 2>/dev/null || true
                    if apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit 2>/dev/null; then
                        :
                    else
                        warn "Could not install nvidia-container-toolkit. Install manually: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
                    fi
                    ;;
                rhel|centos|fedora|rocky|almalinux)
                    curl -fsSL https://nvidia.github.io/libnvidia-container/stable/rpm/nvidia-container-toolkit.repo | \
                        tee /etc/yum.repos.d/nvidia-container-toolkit.repo 2>/dev/null || true
                    yum install -y nvidia-container-toolkit 2>/dev/null || \
                        warn "Could not install nvidia-container-toolkit. Install manually."
                    ;;
                *)
                    warn "Unsupported OS ($OS_ID). Install nvidia-container-toolkit manually."
                    ;;
            esac
            if command -v nvidia-ctk >/dev/null 2>&1; then
                nvidia-ctk runtime configure --runtime=docker 2>/dev/null || true
                if pidof dockerd >/dev/null 2>&1; then
                    kill -s SIGHUP "$(pidof dockerd)" 2>/dev/null || true
                fi
                ok "nvidia-container-toolkit installed and configured"
            fi
        fi
    fi

    # Clone / update repo. Fresh clones go directly into $DISTLLM_DIR (the
    # historical root-script layout); a checkout left by pip mode at
    # $DISTLLM_DIR/distributed-llm is reused if present.
    if [ -d "$DISTLLM_DIR/.git" ]; then
        REPO_CLONE="$DISTLLM_DIR"
    elif [ -d "$DISTLLM_DIR/distributed-llm/.git" ]; then
        REPO_CLONE="$DISTLLM_DIR/distributed-llm"
    else
        REPO_CLONE="$DISTLLM_DIR"
    fi
    if [ -d "$REPO_CLONE/.git" ]; then
        info "Updating existing installation at $REPO_CLONE"
        cd "$REPO_CLONE"
        run git pull --ff-only 2>/dev/null || true
    else
        info "Cloning repository to $REPO_CLONE"
        run git clone --depth 1 "$REPO_URL" "$REPO_CLONE"
        cd "$REPO_CLONE" 2>/dev/null || true
    fi

    info "Building DistLLM Docker image (CUDA ${CUDA_TAG})..."
    if [ "$DRY_RUN" != "1" ] && [ ! -f "$DOCKERFILE" ]; then
        warn "$DOCKERFILE not found, falling back to Dockerfile"
        DOCKERFILE="Dockerfile"
    fi
    export DOCKER_BUILDKIT=1
    if [ "$DRY_RUN" = "1" ]; then
        run $DC build \
            --build-arg "CUDA_VERSION=$CUDA_TAG" \
            --build-arg "TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;9.0"
    else
        $DC build \
          --build-arg "CUDA_VERSION=$CUDA_TAG" \
          --build-arg "TORCH_CUDA_ARCH_LIST=8.0;8.6;8.9;9.0" \
          2>&1 | tail -5
    fi
    ok "Docker image built"

    info "Starting coordinator + 2 worker nodes via Docker Compose..."
    run $DC up -d

    if [ "$DRY_RUN" = "1" ]; then
        echo "  [dry-run] would wait for http://localhost:8000/health"
    else
        info "Waiting for API server at http://localhost:8000/health ..."
        ATTEMPTS=0
        MAX_ATTEMPTS=60
        until curl -sf http://localhost:8000/health >/dev/null 2>&1; do
            ATTEMPTS=$((ATTEMPTS + 1))
            if [ "$ATTEMPTS" -ge "$MAX_ATTEMPTS" ]; then
                warn "Timed out waiting for API server. Check logs: $DC logs"
                break
            fi
            sleep 2
        done
    fi

    printf '\n'
    if [ "$DRY_RUN" = "1" ]; then
        # Honest dry-run summary: nothing was built or started, so do NOT
        # print the "DistLLM is running!" box (that only belongs to real mode).
        printf '  [dry-run] plan complete — nothing was built, started, or changed.\n'
        printf '  Planned: model=%s cuda=%s.%s services=coordinator,node_0,node_1\n' \
            "$MODEL" "$CUDA_MAJOR" "$CUDA_MINOR"
        printf '  Run without --dry-run to execute the plan.\n'
        printf '\n'
        exit 0
    fi
    printf '╔══════════════════════════════════════════════════════════════╗\n'
    printf '║  %bDistLLM is running!%b                                   ║\n' "$GREEN" "$NC"
    printf '╠══════════════════════════════════════════════════════════════╣\n'
    printf '║  %bYour API is at%b                                           ║\n' "$CYAN" "$NC"
    printf '║  %bhttp://localhost:8000%b                                    ║\n' "$GREEN" "$NC"
    printf '╠══════════════════════════════════════════════════════════════╣\n'
    printf '║  Model:     %s          ║\n' "$MODEL"
    printf '║  CUDA:      %s.%s                                       ║\n' "$CUDA_MAJOR" "$CUDA_MINOR"
    printf '║  Services:  coordinator, node_0, node_1                    ║\n'
    printf '╠══════════════════════════════════════════════════════════════╣\n'
    printf '║  %bUseful commands:%b                                          ║\n' "$YELLOW" "$NC"
    printf '║  %s logs -f             # tail logs        ║\n' "$DC"
    printf '║  %s down                # stop all          ║\n' "$DC"
    printf '║  curl http://localhost:8000/v1/chat/completions  # test API║\n'
    printf '╚══════════════════════════════════════════════════════════════╝\n'
    printf '\n'
    exit 0
fi

# ============================================================================
# pip mode (default): local install + wrapper scripts, starts nothing
# ============================================================================

# ── Check Python ───────────────────────────────────────────────────────
PYTHON=""
for cmd in python3 python; do
    if command -v "$cmd" >/dev/null 2>&1; then
        PYTHON="$cmd"
        break
    fi
done

if [ -z "$PYTHON" ]; then
    color "$YELLOW" "Python not found. Please install Python 3.10+ from https://python.org"
    exit 1
fi

# Portable version extraction (BSD grep on macOS has no -P).
PY_VER="$($PYTHON --version 2>&1 | sed -n 's/.* \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p')"
PY_VER="${PY_VER:-0.0}"
PY_MAJOR="${PY_VER%%.*}"
PY_MINOR="${PY_VER#*.}"

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    color "$YELLOW" "Python 3.10+ required. Found: $PYTHON ($PY_VER)"
    exit 1
fi
printf '%b  Python:%b %s (%s)\n' "$BOLD" "$NC" "$PYTHON" "$PY_VER"

# ── Check CUDA (optional, for NVIDIA GPUs) ────────────────────────────
CUDA_AVAILABLE=0
if command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_AVAILABLE=1
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
    printf '%b  GPU:%b %s\n' "$BOLD" "$NC" "$GPU_NAME"
fi

# ── Install ─────────────────────────────────────────────────────────────
printf '\n'
color "${BOLD}" "Installing DistLLM..."

INSTALL_DIR="${DISTLLM_DIR:-$HOME/.distllm}"
run mkdir -p "$INSTALL_DIR"

if [ -d "$INSTALL_DIR/distributed-llm" ]; then
    printf '  Updating existing installation...\n'
    cd "$INSTALL_DIR/distributed-llm"
    run git pull --ff-only 2>/dev/null || true
else
    printf '  Cloning repository...\n'
    run git clone --depth 1 "$REPO_URL" "$INSTALL_DIR/distributed-llm"
    cd "$INSTALL_DIR/distributed-llm" 2>/dev/null || true
fi

# Install core package
printf '  Installing Python package (core)...\n'
run "$PYTHON" -m pip install --quiet -e . 2>/dev/null

if [ "$CUDA_AVAILABLE" = "1" ]; then
    printf '  Installing with CUDA support...\n'
    run "$PYTHON" -m pip install --quiet torch --index-url https://download.pytorch.org/whl/cu128 2>/dev/null || true
    run "$PYTHON" -m pip install --quiet -e ".[backends]" 2>/dev/null || true
fi

# ── Path setup ──────────────────────────────────────────────────────────
SHELL_NAME="$(basename "${SHELL:-bash}" 2>/dev/null || echo 'bash')"
PROFILE_FILE="$HOME/.${SHELL_NAME}rc"
if [ "$SHELL_NAME" = "zsh" ]; then
    PROFILE_FILE="$HOME/.zshrc"
fi

INSTALL_BIN="$INSTALL_DIR/bin"
run mkdir -p "$INSTALL_BIN"

if [ "$DRY_RUN" = "1" ]; then
    printf '  [dry-run] would write wrapper scripts to %s (distllm, distllm-coordinator, distllm-node, distllm-api)\n' "$INSTALL_BIN"
else
    cat > "$INSTALL_BIN/distllm" << 'SCRIPT'
#!/usr/bin/env bash
exec python -m distllm.cli.main "$@"
SCRIPT
    chmod +x "$INSTALL_BIN/distllm"

    cat > "$INSTALL_BIN/distllm-coordinator" << 'SCRIPT'
#!/usr/bin/env bash
exec python -m distllm.core.coordinator "$@"
SCRIPT
    chmod +x "$INSTALL_BIN/distllm-coordinator"

    cat > "$INSTALL_BIN/distllm-node" << 'SCRIPT'
#!/usr/bin/env bash
exec python -m distllm.dist.worker "$@"
SCRIPT
    chmod +x "$INSTALL_BIN/distllm-node"

    cat > "$INSTALL_BIN/distllm-api" << 'SCRIPT'
#!/usr/bin/env bash
exec python -m distllm.api.server "$@"
SCRIPT
    chmod +x "$INSTALL_BIN/distllm-api"
fi

# Add to PATH if not already there
case ":$PATH:" in
    *:$INSTALL_BIN:*) ;;
    *)
        printf '\n'
        color "$YELLOW" "  Add to your PATH:"
        # shellcheck disable=SC2016  # $PATH is printed literally for the user
        printf '  export PATH="$PATH:%s"\n' "$INSTALL_BIN"
        printf '\n'
        # shellcheck disable=SC2016  # $PATH is printed literally for the user
        printf '  Or run: echo '\''export PATH="$PATH:%s"'\'' >> %s\n' "$INSTALL_BIN" "$PROFILE_FILE"
        ;;
esac

# ── Done ────────────────────────────────────────────────────────────────
if [ "$DRY_RUN" = "1" ]; then
    # Honest dry-run summary: nothing was cloned or installed.
    printf '\n'
    printf '  [dry-run] plan complete — nothing was cloned, installed, or changed.\n'
    printf '  Planned install dir: %s (bin wrappers: distllm, distllm-coordinator, distllm-node, distllm-api)\n' "$INSTALL_DIR"
    printf '  Run without --dry-run to execute the plan.\n'
    exit 0
fi
printf '\n'
color "${GREEN}${BOLD}" "✓ DistLLM installed!"
printf '\n'
color "${BOLD}" "  Quick start (local mode):"
printf '  $ distllm-coordinator --model HuggingFaceTB/SmolLM-135M --local --chat\n'
printf '\n'
color "${BOLD}" "  Cluster mode (multi-device):"
printf '  Machine 1: $ %bdistllm-coordinator --model meta-llama/Llama-3.2-1B --port 50050%b\n' "$CYAN" "$NC"
printf '  Machine 2: $ %bdistllm-node --node-id worker0 --model meta-llama/Llama-3.2-1B \\\n' "$CYAN"
printf '                        --start-layer 0 --end-layer 5 --total-layers 12 \\\n'
printf '                        --host <IP_OF_MACHINE_2> --coordinator-host <IP_OF_MACHINE_1> --port 50051%b\n' "$NC"
printf '\n'
color "${BOLD}" "  API server:"
printf '  $ distllm-api --model HuggingFaceTB/SmolLM-135M --local --port 8000\n'
printf '\n'
printf '%b  Documentation:%b https://github.com/dev25bansal-ops/distributed-llm\n' "$BOLD" "$NC"
printf '%b  Need help?%b https://github.com/dev25bansal-ops/distributed-llm/issues\n' "$BOLD" "$NC"
