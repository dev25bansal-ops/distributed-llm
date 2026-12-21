#!/usr/bin/env bash
# DistLLM — installer (canonical). The repo-root install.sh is a thin shim
# that forwards here; all installer logic lives in this file.
#
#   curl -sfL https://raw.githubusercontent.com/dev25bansal-ops/distributed-llm/master/scripts/install.sh | bash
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

set -e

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
        *) echo "Unknown argument: $arg" >&2; usage >&2; exit 2 ;;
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

BOLD="\033[1m"
GREEN="\033[0;32m"
YELLOW="\033[0;33m"
RED="\033[0;31m"
CYAN="\033[0;36m"
NC="\033[0m"

echo -e "${BOLD}${CYAN}DistLLM — Distributed LLM Inference${NC}"
echo -e "${CYAN}Pool GPUs across all your devices to run models no single machine can handle${NC}"
echo ""

# ── Detect OS ──────────────────────────────────────────────────────────
OS="$(uname -s)"
ARCH="$(uname -m)"
PLATFORM=""
case "$OS" in
    Linux)   PLATFORM="linux" ;;
    Darwin)  PLATFORM="macos" ;;
    MINGW*|MSYS*) PLATFORM="windows" ;;
    *)       echo -e "${YELLOW}Unknown OS: $OS. Attempting install anyway...${NC}" ;;
esac
echo -e "  ${BOLD}OS:${NC} $OS  ${BOLD}Arch:${NC} $ARCH  ${BOLD}Platform:${NC} $PLATFORM"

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

    # CUDA detection (driver version as proxy, as the root script did).
    CUDA_MAJOR=""
    CUDA_MINOR=""
    if command -v nvidia-smi >/dev/null 2>&1; then
        CUDA_VERSION=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)
        CUDA_MAJOR=$(echo "$CUDA_VERSION" | cut -d. -f1)
        CUDA_MINOR=$(echo "$CUDA_VERSION" | cut -d. -f2)
        info "NVIDIA driver detected: $CUDA_VERSION"
    elif command -v nvcc >/dev/null 2>&1; then
        CUDA_MAJOR=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//' | cut -d. -f1)
        CUDA_MINOR=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//' | cut -d. -f2)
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
    if [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 8 ]; then
        CUDA_TAG="12.8.0"
        DOCKERFILE="Dockerfile"
    elif [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 6 ]; then
        CUDA_TAG="12.6.0"
        DOCKERFILE="Dockerfile.cuda12.6"
    elif [ "$CUDA_MAJOR" -ge 12 ] && [ "$CUDA_MINOR" -ge 1 ]; then
        CUDA_TAG="12.1.0"
        DOCKERFILE="Dockerfile.cuda12.1"
    else
        warn "CUDA $CUDA_MAJOR.$CUDA_MINOR is not officially supported. Trying CUDA 12.1."
        CUDA_TAG="12.1.0"
        DOCKERFILE="Dockerfile.cuda12.1"
    fi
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
                . /etc/os-release
                OS_ID="$ID"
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
                    apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit 2>/dev/null || \
                        warn "Could not install nvidia-container-toolkit. Install manually: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html"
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

    printf "\n"
    if [ "$DRY_RUN" = "1" ]; then
        printf "  [dry-run] plan complete — nothing was built or started.\n"
    fi
    printf "╔══════════════════════════════════════════════════════════════╗\n"
    printf "║  ${GREEN}DistLLM is running!${NC}                                   ║\n"
    printf "╠══════════════════════════════════════════════════════════════╣\n"
    printf "║  ${CYAN}Your API is at${NC}                                           ║\n"
    printf "║  ${GREEN}http://localhost:8000${NC}                                    ║\n"
    printf "╠══════════════════════════════════════════════════════════════╣\n"
    printf "║  Model:     ${MODEL}          ║\n"
    printf "║  CUDA:      ${CUDA_MAJOR}.${CUDA_MINOR}                                       ║\n"
    printf "║  Services:  coordinator, node_0, node_1                    ║\n"
    printf "╠══════════════════════════════════════════════════════════════╣\n"
    printf "║  ${YELLOW}Useful commands:${NC}                                          ║\n"
    printf "║  %s logs -f             # tail logs        ║\n" "$DC"
    printf "║  %s down                # stop all          ║\n" "$DC"
    printf "║  curl http://localhost:8000/v1/chat/completions  # test API║\n"
    printf "╚══════════════════════════════════════════════════════════════╝\n"
    printf "\n"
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
    echo -e "${YELLOW}Python not found. Please install Python 3.10+ from https://python.org${NC}"
    exit 1
fi

# Portable version extraction (BSD grep on macOS has no -P).
PY_VER="$($PYTHON --version 2>&1 | sed -n 's/.* \([0-9][0-9]*\)\.\([0-9][0-9]*\).*/\1.\2/p')"
PY_VER="${PY_VER:-0.0}"
PY_MAJOR="${PY_VER%%.*}"
PY_MINOR="${PY_VER#*.}"

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 10 ]; }; then
    echo -e "${YELLOW}Python 3.10+ required. Found: $PYTHON ($PY_VER)${NC}"
    exit 1
fi
echo -e "  ${BOLD}Python:${NC} $PYTHON ($PY_VER)"

# ── Check CUDA (optional, for NVIDIA GPUs) ────────────────────────────
CUDA_AVAILABLE=0
if command -v nvidia-smi >/dev/null 2>&1; then
    CUDA_AVAILABLE=1
    GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
    echo -e "  ${BOLD}GPU:${NC} $GPU_NAME"
fi

# ── Install ─────────────────────────────────────────────────────────────
echo ""
echo -e "${BOLD}Installing DistLLM...${NC}"

INSTALL_DIR="${DISTLLM_DIR:-$HOME/.distllm}"
run mkdir -p "$INSTALL_DIR"

if [ -d "$INSTALL_DIR/distributed-llm" ]; then
    echo -e "  Updating existing installation..."
    cd "$INSTALL_DIR/distributed-llm"
    run git pull --ff-only 2>/dev/null || true
else
    echo -e "  Cloning repository..."
    run git clone --depth 1 "$REPO_URL" "$INSTALL_DIR/distributed-llm"
    cd "$INSTALL_DIR/distributed-llm" 2>/dev/null || true
fi

# Install core package
echo -e "  Installing Python package (core)..."
run "$PYTHON" -m pip install --quiet -e . 2>/dev/null

if [ "$CUDA_AVAILABLE" = "1" ]; then
    echo -e "  Installing with CUDA support..."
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
    echo "  [dry-run] would write wrapper scripts to $INSTALL_BIN (distllm, distllm-coordinator, distllm-node, distllm-api)"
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
        echo ""
        echo -e "  ${YELLOW}Add to your PATH:${NC}"
        echo -e "  export PATH=\"\$PATH:$INSTALL_BIN\""
        echo ""
        echo -e "  Or run: echo 'export PATH=\"\$PATH:$INSTALL_BIN\"' >> $PROFILE_FILE"
        ;;
esac

# ── Done ────────────────────────────────────────────────────────────────
echo ""
if [ "$DRY_RUN" = "1" ]; then
    echo -e "  [dry-run] plan complete — nothing was installed."
    echo ""
fi
echo -e "${GREEN}${BOLD}✓ DistLLM installed!${NC}"
echo ""
echo -e "  ${BOLD}Quick start (local mode):${NC}"
echo -e "  $ distllm-coordinator --model HuggingFaceTB/SmolLM-135M --local --chat"
echo ""
echo -e "  ${BOLD}Cluster mode (multi-device):${NC}"
echo -e "  Machine 1: $ ${CYAN}distllm-coordinator --model meta-llama/Llama-3.2-1B --port 50050${NC}"
echo -e "  Machine 2: $ ${CYAN}distllm-node --node-id worker0 --model meta-llama/Llama-3.2-1B \\"
echo -e "                        --start-layer 0 --end-layer 5 --total-layers 12 \\"
echo -e "                        --coordinator-host <IP_OF_MACHINE_1> --port 50051${NC}"
echo ""
echo -e "  ${BOLD}API server:${NC}"
echo -e "  $ distllm-api --model HuggingFaceTB/SmolLM-135M --local --port 8000"
echo ""
echo -e "  ${BOLD}Documentation:${NC} https://github.com/dev25bansal-ops/distributed-llm"
echo -e "  ${BOLD}Need help?${NC} https://github.com/dev25bansal-ops/distributed-llm/issues"
