#!/usr/bin/env bash
# lzllm installer (spec/SPEC_24_install_script.md)
#
#   bash -c "$(curl -fsSL https://raw.githubusercontent.com/shiv0057/lzllm/main/install.sh)"
#   bash install.sh --uninstall
#
# Installs the source + Python engine environment (uv, ROCm or CUDA torch) under $LZLLM_PREFIX and the prebuilt
# Rust front end from GitHub Releases (built with cargo if it cannot be downloaded); links `lzllm` into
# $LZLLM_BIN_DIR. The Rust `lzllm` is the only command; it starts the Python engine itself.
# Running it again updates. Models in ~/.lzllm are never touched.
#
# Environment:
#   LZLLM_PREFIX   source + .venv          (default ~/.local/share/lzllm)
#   LZLLM_BIN_DIR  command links           (default ~/.local/bin)
#   LZLLM_GPU      rocm | cuda             (default: detected)
#   LZLLM_REPO     git URL to clone        (default https://github.com/shiv0057/lzllm.git)
#   LZLLM_BRANCH   branch                  (default main)
#   LZLLM_RUST_URL Rust front end tarball  (default: the main-latest release asset)
set -euo pipefail

REPO="${LZLLM_REPO:-https://github.com/shiv0057/lzllm.git}"
BRANCH="${LZLLM_BRANCH:-main}"
PREFIX="${LZLLM_PREFIX:-$HOME/.local/share/lzllm}"
BIN_DIR="${LZLLM_BIN_DIR:-$HOME/.local/bin}"
RUST_URL="${LZLLM_RUST_URL:-https://github.com/shiv0057/lzllm/releases/download/main-latest/lzllm-x86_64-linux.tar.gz}"

if [ -t 1 ]; then B=$'\e[1m'; G=$'\e[32m'; Y=$'\e[33m'; R=$'\e[31m'; D=$'\e[2m'; N=$'\e[0m'; else B= G= Y= R= D= N=; fi
step() { printf '%s==>%s %s\n' "$G$B" "$N" "$*"; }
warn() { printf '%swarning:%s %s\n' "$Y$B" "$N" "$*" >&2; }
die()  { printf '%serror:%s %s\n' "$R$B" "$N" "$*" >&2; exit 1; }

if [ "${1:-}" = "--uninstall" ]; then
    step "removing $PREFIX and the links in $BIN_DIR (models in ~/.lzllm are kept)"
    for l in lzllm lzllm-py; do      # lzllm-py: installs before the Python CLI was removed
        if [ -L "$BIN_DIR/$l" ] && [[ "$(readlink "$BIN_DIR/$l")" == "$PREFIX"/* ]]; then rm -f "$BIN_DIR/$l"; fi
    done
    rm -rf "$PREFIX"
    step "done"
    exit 0
fi
[ $# -eq 0 ] || die "unknown argument: $1 (only --uninstall)"

# 1. platform and tools
[ "$(uname -s)" = Linux ] && [ "$(uname -m)" = x86_64 ] || die "lzllm supports Linux x86_64 only (this is $(uname -s) $(uname -m))"
for t in git curl tar sha256sum; do command -v "$t" >/dev/null || die "$t is required"; done

# 2. GPU backend
gpu="${LZLLM_GPU:-}"
if [ -z "$gpu" ]; then
    if grep -qs 0x1002 /sys/class/drm/*/device/vendor; then gpu=rocm
    elif command -v nvidia-smi >/dev/null; then gpu=cuda
    else die "no AMD or NVIDIA GPU found; set LZLLM_GPU=rocm or LZLLM_GPU=cuda to choose"; fi
fi
case "$gpu" in
    rocm)
        step "GPU backend: AMD ROCm"
        if [ -e /dev/kfd ] && ! [ -r /dev/kfd ] || ! id -nG | grep -qwE 'render|video'; then
            warn "your user may lack GPU access: sudo usermod -aG render,video \$USER (then log in again)"
        fi ;;
    cuda)
        step "GPU backend: NVIDIA CUDA"
        drv="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 || true)"
        if [ -n "$drv" ] && [ "${drv%%.*}" -lt 580 ] 2>/dev/null; then
            warn "NVIDIA driver $drv is older than R580 (CUDA 13); see README to switch torch to cu126"
        fi ;;
    *) die "LZLLM_GPU must be rocm or cuda (got '$gpu')" ;;
esac

# 3. uv
if ! command -v uv >/dev/null; then
    step "installing uv"
    curl -fsSL https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv >/dev/null || die "uv was installed but is not on PATH"
fi

# 4. source
if [ -d "$PREFIX/.git" ]; then
    step "updating $PREFIX"
    [ -z "$(git -C "$PREFIX" status --porcelain --untracked-files=no)" ] || die "$PREFIX has local changes; commit or discard them first"
    git -C "$PREFIX" fetch --depth 1 origin "$BRANCH"
    git -C "$PREFIX" checkout -q -B "$BRANCH" FETCH_HEAD
elif [ -e "$PREFIX" ] && [ -n "$(ls -A "$PREFIX" 2>/dev/null)" ]; then
    die "$PREFIX exists and is not an lzllm checkout; set LZLLM_PREFIX to another directory"
else
    step "cloning $REPO ($BRANCH) into $PREFIX"
    mkdir -p "$(dirname "$PREFIX")"
    git clone -q --depth 1 --branch "$BRANCH" "$REPO" "$PREFIX"
fi

# 5. Python environment (torch is several GB on the first run)
step "installing the Python environment (uv sync --extra $gpu)"
(cd "$PREFIX" && uv sync --frozen --extra "$gpu")

# 6. Rust front end
step "downloading the Rust front end"
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
mkdir -p "$PREFIX/bin"
if curl -fsSL "$RUST_URL" -o "$tmp/lzllm.tar.gz"; then
    if curl -fsSL "$RUST_URL.sha256" -o "$tmp/lzllm.tar.gz.sha256" 2>/dev/null; then
        (cd "$tmp" && echo "$(cut -d' ' -f1 lzllm.tar.gz.sha256)  lzllm.tar.gz" | sha256sum -c --quiet -) \
            || die "checksum mismatch for $RUST_URL"
    else
        warn "no checksum file next to $RUST_URL; not verified"
    fi
    tar -xzf "$tmp/lzllm.tar.gz" -C "$tmp" lzllm
    install -m 755 "$tmp/lzllm" "$PREFIX/bin/lzllm"
elif command -v cargo >/dev/null; then
    warn "could not download $RUST_URL; building it with cargo (a few minutes)"
    (cd "$PREFIX/rust" && cargo build --release --locked)
    install -m 755 "$PREFIX/rust/target/release/lzllm" "$PREFIX/bin/lzllm"
else
    die "could not download $RUST_URL and cargo is not installed (https://rustup.rs), so the lzllm command cannot be installed"
fi

# 7. commands
mkdir -p "$BIN_DIR"
ln -sfn "$PREFIX/bin/lzllm" "$BIN_DIR/lzllm"
if [ -L "$BIN_DIR/lzllm-py" ] && [[ "$(readlink "$BIN_DIR/lzllm-py")" == "$PREFIX"/* ]]; then
    rm -f "$BIN_DIR/lzllm-py"      # the Python CLI is gone (spec/SPEC_27_rust_only_frontend.md)
fi
step "installed: $BIN_DIR/lzllm"
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) warn "$BIN_DIR is not on PATH; add it, e.g.:  echo 'export PATH=\"$BIN_DIR:\$PATH\"' >> ~/.bashrc" ;;
esac
cat <<EOF

${B}next:${N}
  lzllm selftest                    ${D}# check the GPU kernels${N}
  lzllm tune                        ${D}# measure this machine (GPU order, offload, policy ranking)${N}
  lzllm                             ${D}# open the TUI, then: /pull Qwen/Qwen3-8B, /compress ..., /load ...${N}
  bash install.sh --uninstall       ${D}# or re-run the curl line to update${N}
EOF
