#!/usr/bin/env bash
# One-click installer for PyTICC (macOS and Linux).
# Syncs a single unified .venv via uv and installs global wrapper commands
# (`pyticc`, `pyticc-python`, `pyticc-ui`) into ~/.local/bin (or --bin-dir).

set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_BIN="${REPO_DIR}/.venv/bin"
BIN_DIR="${HOME}/.local/bin"

BACKEND="auto"
WITH_FORTRAN=1
WITH_UI=1
WITH_EXAMPLES=1
WITH_DEV=1
EDIT_PATH=1
UNINSTALL=0

MARKER="# Managed by PyTICC install.sh"

usage() {
    cat <<'EOF'
Usage: ./install.sh [OPTIONS]

One-click deployment for PyTICC. Sets up a unified .venv with uv and installs
global commands (`pyticc`, `pyticc-python`, `pyticc-ui`) so you never need to
type `.venv/bin/...` or manually activate virtual environments.

Options:
  --cpu                Force CPU-only JAX backend
  --cuda12             Install Linux JAX with CUDA 12 (NVIDIA driver >= 525)
  --cuda13             Install Linux JAX with CUDA 13 (NVIDIA driver >= 580)
  --backend MODE       Backend selection: auto (default), cpu, cuda12, cuda13
  --ui / --no-ui       Include or skip the terminal UI extra (default: include)
  --fortran / --no-fortran
                       Include or skip meson/ninja for Fortran PES (default: include)
  --examples / --no-examples
                       Include or skip matplotlib for examples (default: include)
  --no-dev             Skip dev tools (pytest, ruff)
  --bin-dir DIR        Directory for global commands (default: ~/.local/bin)
  --no-path-edit       Do not modify shell profile (~/.zshrc, ~/.bashrc)
  --uninstall          Remove PyTICC global commands from --bin-dir
  -h, --help           Show this help message
EOF
}

log() {
    printf '[PyTICC] %s\n' "$*"
}

warn() {
    printf '[PyTICC] Warning: %s\n' "$*" >&2
}

die() {
    printf '[PyTICC] Error: %s\n' "$*" >&2
    exit 1
}

sh_single_quote() {
    # Safely single-quote a string for POSIX sh.
    printf "'%s'" "$(printf '%s' "$1" | sed "s/'/'\\\\''/g")"
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu)
            BACKEND="cpu"
            shift
            ;;
        --cuda12)
            BACKEND="cuda12"
            shift
            ;;
        --cuda13)
            BACKEND="cuda13"
            shift
            ;;
        --backend)
            [[ $# -ge 2 ]] || die "--backend requires an argument (auto|cpu|cuda12|cuda13)"
            BACKEND="$2"
            shift 2
            ;;
        --ui)
            WITH_UI=1
            shift
            ;;
        --no-ui)
            WITH_UI=0
            shift
            ;;
        --fortran)
            WITH_FORTRAN=1
            shift
            ;;
        --no-fortran)
            WITH_FORTRAN=0
            shift
            ;;
        --examples)
            WITH_EXAMPLES=1
            shift
            ;;
        --no-examples)
            WITH_EXAMPLES=0
            shift
            ;;
        --dev)
            WITH_DEV=1
            shift
            ;;
        --no-dev)
            WITH_DEV=0
            shift
            ;;
        --bin-dir)
            [[ $# -ge 2 ]] || die "--bin-dir requires a directory path"
            BIN_DIR="$2"
            shift 2
            ;;
        --no-path-edit)
            EDIT_PATH=0
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "Unknown option: $1 (run ./install.sh --help for usage)"
            ;;
    esac
done

remove_managed_wrapper() {
    local target="${BIN_DIR}/$1"
    if [[ -f "$target" ]] && grep -Fq "$MARKER" "$target" 2>/dev/null; then
        rm -f "$target"
        log "Removed ${target}"
    fi
}

if [[ "$UNINSTALL" -eq 1 ]]; then
    remove_managed_wrapper "pyticc"
    remove_managed_wrapper "pyticc-python"
    remove_managed_wrapper "pyticc-ui"
    log "Uninstall complete. Virtual environment at ${REPO_DIR}/.venv was left untouched."
    exit 0
fi

ensure_uv() {
    if command -v uv >/dev/null 2>&1; then
        return 0
    fi
    for candidate in "${HOME}/.local/bin" "${HOME}/.cargo/bin"; do
        if [[ -x "${candidate}/uv" ]]; then
            export PATH="${candidate}:${PATH}"
            return 0
        fi
    done

    log "uv not found; installing uv..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        die "Neither curl nor wget is available. Please install uv manually: https://docs.astral.sh/uv/"
    fi

    for candidate in "${HOME}/.local/bin" "${HOME}/.cargo/bin"; do
        if [[ -x "${candidate}/uv" ]]; then
            export PATH="${candidate}:${PATH}"
            break
        fi
    done
    command -v uv >/dev/null 2>&1 || die "uv installation finished, but 'uv' is still not on PATH."
}

detect_backend() {
    case "$BACKEND" in
        cpu|cuda12|cuda13)
            return 0
            ;;
        auto)
            ;;
        *)
            die "Invalid --backend '${BACKEND}'. Expected auto, cpu, cuda12, or cuda13."
            ;;
    esac

    local os_name
    os_name="$(uname -s)"
    if [[ "$os_name" != "Linux" ]]; then
        BACKEND="cpu"
        log "Detected ${os_name}: selecting CPU backend."
        return 0
    fi

    if command -v nvidia-smi >/dev/null 2>&1; then
        local driver_raw driver_major
        driver_raw="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n 1 | tr -d '[:space:]')"
        driver_major="${driver_raw%%.*}"
        if [[ "$driver_major" =~ ^[0-9]+$ ]]; then
            if (( driver_major >= 580 )); then
                BACKEND="cuda13"
                log "Detected NVIDIA driver ${driver_raw}: selecting cuda13 backend."
                return 0
            elif (( driver_major >= 525 )); then
                BACKEND="cuda12"
                log "Detected NVIDIA driver ${driver_raw}: selecting cuda12 backend."
                return 0
            else
                warn "NVIDIA driver ${driver_raw} is older than 525; falling back to CPU backend."
            fi
        fi
    fi

    BACKEND="cpu"
    log "No compatible NVIDIA GPU detected: selecting CPU backend."
}

write_wrapper() {
    local name="$1"
    local target="$2"
    local dest="${BIN_DIR}/${name}"
    local q_venv_bin q_target
    q_venv_bin="$(sh_single_quote "${VENV_BIN}")"
    q_target="$(sh_single_quote "${target}")"

    cat >"$dest" <<EOF
#!/usr/bin/env sh
${MARKER}
set -eu
VENV_BIN=${q_venv_bin}
case ":\${PATH:-}:" in
    *":\${VENV_BIN}:"*) ;;
    *) export PATH="\${VENV_BIN}\${PATH:+:\${PATH}}" ;;
esac
exec ${q_target} "\$@"
EOF
    chmod +x "$dest"
}

ensure_bin_dir_in_path() {
    case ":${PATH}:" in
        *":${BIN_DIR}:"*)
            return 0
            ;;
    esac

    local path_expr="${BIN_DIR}"
    if [[ "$BIN_DIR" == "${HOME}/"* ]]; then
        path_expr="\$HOME/${BIN_DIR#"${HOME}/"}"
    fi
    local export_line="export PATH=\"${path_expr}:\$PATH\""

    if [[ "$EDIT_PATH" -eq 0 ]]; then
        warn "${BIN_DIR} is not in your PATH. Add this line to your shell profile:"
        printf '  %s\n' "$export_line"
        return 0
    fi

    local rc_file=""
    case "${SHELL:-}" in
        */zsh)
            rc_file="${ZDOTDIR:-$HOME}/.zshrc"
            ;;
        */bash)
            if [[ "$(uname -s)" == "Darwin" && -f "${HOME}/.bash_profile" ]]; then
                rc_file="${HOME}/.bash_profile"
            else
                rc_file="${HOME}/.bashrc"
            fi
            ;;
        *)
            rc_file="${HOME}/.profile"
            ;;
    esac

    if [[ -f "$rc_file" ]] && grep -Fq "$export_line" "$rc_file" 2>/dev/null; then
        log "PATH entry already exists in ${rc_file}."
    else
        printf '\n# Added by PyTICC install.sh\n%s\n' "$export_line" >>"$rc_file"
        log "Added ${BIN_DIR} to PATH in ${rc_file}."
    fi
    log "Run 'source ${rc_file}' (or open a new terminal) to use commands immediately."
}

check_fortran_compiler() {
    [[ "$WITH_FORTRAN" -eq 1 ]] || return 0
    local fc
    for fc in "${FC:-}" gfortran flang-new ifx ifort nvfortran; do
        if [[ -n "$fc" ]] && command -v "$fc" >/dev/null 2>&1; then
            return 0
        fi
    done
    if [[ "$(uname -s)" == "Darwin" ]]; then
        warn "No Fortran compiler found. For compiled Fortran PES, install one via: brew install gcc"
    else
        warn "No Fortran compiler found. For compiled Fortran PES, install gfortran (e.g. 'sudo apt install gfortran' or 'module load gcc')."
    fi
}

main() {
    ensure_uv
    detect_backend

    local sync_args=()
    [[ "$WITH_FORTRAN" -eq 1 ]] && sync_args+=(--extra fortran)
    [[ "$WITH_UI" -eq 1 ]] && sync_args+=(--extra ui)
    [[ "$WITH_EXAMPLES" -eq 1 ]] && sync_args+=(--extra examples)
    [[ "$BACKEND" == "cuda12" ]] && sync_args+=(--extra cuda12)
    [[ "$BACKEND" == "cuda13" ]] && sync_args+=(--extra cuda13)
    [[ "$WITH_DEV" -eq 0 ]] && sync_args+=(--no-dev)

    log "Syncing unified environment in ${REPO_DIR}/.venv ..."
    log "Running: uv sync ${sync_args[*]:-}"
    (
        cd "$REPO_DIR"
        uv sync "${sync_args[@]}"
    )

    mkdir -p "$BIN_DIR"
    write_wrapper "pyticc" "${VENV_BIN}/pyticc"
    write_wrapper "pyticc-python" "${VENV_BIN}/python"
    if [[ "$WITH_UI" -eq 1 && -x "${VENV_BIN}/pyticc-ui" ]]; then
        write_wrapper "pyticc-ui" "${VENV_BIN}/pyticc-ui"
    else
        remove_managed_wrapper "pyticc-ui"
    fi

    ensure_bin_dir_in_path
    check_fortran_compiler

    log "Installed global commands in ${BIN_DIR}:"
    log "  pyticc <input.toml | script.py>   Run TOML input or Python script directly"
    log "  pyticc-python <script.py>         Run Python using PyTICC's environment"
    if [[ "$WITH_UI" -eq 1 && -x "${BIN_DIR}/pyticc-ui" ]]; then
        log "  pyticc ui / pyticc-ui             Launch the terminal interface"
    fi
    log "  pyticc info                       Check JAX devices and Fortran tools"
    printf '\n'
    "${BIN_DIR}/pyticc" info
}

main
