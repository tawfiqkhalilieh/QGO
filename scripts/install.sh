#!/bin/sh
# QGo Quantum Compiler & Standard Library Installer (Linux / macOS)
#
# Remote one-liner:
#   curl -fsSL https://raw.githubusercontent.com/tawfiqkhalilieh/QGO/main/scripts/install.sh | sh
#
# Local checkout:
#   ./scripts/install.sh
#
# Options:
#   --prefix <dir>     Install prefix (default: ${QGO_HOME:-$HOME/.qgo})
#   --from-source      Build from source with cargo (skip prebuilt release lookup)
#   --version <tag>    Install a specific GitHub Release tag (e.g. v1.0.0)
#   --branch <name>    Git branch when building from remote source (default: main)
#   --no-modify-path   Do not modify shell profile files
#   -h, --help         Show this help message

set -eu

REPO_OWNER="tawfiqkhalilieh"
REPO_NAME="QGO"
REPO_URL="https://github.com/${REPO_OWNER}/${REPO_NAME}"

QGO_INSTALL_PREFIX="${QGO_HOME:-$HOME/.qgo}"
QGO_FROM_SOURCE="${QGO_FROM_SOURCE:-0}"
QGO_VERSION="${QGO_VERSION:-latest}"
QGO_BRANCH="${QGO_BRANCH:-main}"
QGO_MODIFY_PATH=1

say() {
    printf '[qgo-install] %s\n' "$1"
}

warn() {
    printf '[qgo-install] warning: %s\n' "$1" >&2
}

err() {
    printf '[qgo-install] error: %s\n' "$1" >&2
    exit 1
}

need_cmd() {
    if ! command -v "$1" >/dev/null 2>&1; then
        err "required command '$1' was not found in PATH"
    fi
}

print_help() {
    cat <<'EOF'
QGo Installer (Linux / macOS)

Usage:
  install.sh [OPTIONS]

Options:
  --prefix <dir>     Installation directory (default: $QGO_HOME or $HOME/.qgo)
  --from-source      Build from source using cargo instead of downloading a release binary
  --version <tag>    Release tag to download (e.g. v1.0.0; default: latest)
  --branch <name>    Git branch for remote source builds (default: main)
  --no-modify-path   Do not add QGo to shell startup files (~/.bashrc, ~/.zshrc, etc.)
  -h, --help         Show this help message

Environment Variables:
  QGO_HOME           Default install prefix (overridden by --prefix)
  QGO_FROM_SOURCE    Set to 1 to force building from source
  QGO_VERSION        Default release tag
  QGO_BRANCH         Default git branch for remote source builds
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --prefix)
            [ "$#" -ge 2 ] || err "--prefix requires a directory argument"
            QGO_INSTALL_PREFIX="$2"
            shift 2
            ;;
        --prefix=*)
            QGO_INSTALL_PREFIX="${1#*=}"
            shift
            ;;
        --from-source)
            QGO_FROM_SOURCE=1
            shift
            ;;
        --version)
            [ "$#" -ge 2 ] || err "--version requires a tag argument"
            QGO_VERSION="$2"
            shift 2
            ;;
        --version=*)
            QGO_VERSION="${1#*=}"
            shift
            ;;
        --branch)
            [ "$#" -ge 2 ] || err "--branch requires a branch name"
            QGO_BRANCH="$2"
            shift 2
            ;;
        --branch=*)
            QGO_BRANCH="${1#*=}"
            shift
            ;;
        --no-modify-path)
            QGO_MODIFY_PATH=0
            shift
            ;;
        -h|--help)
            print_help
            exit 0
            ;;
        *)
            err "unknown option: $1 (run with --help for usage)"
            ;;
    esac
done

detect_target() {
    _os="$(uname -s)"
    _arch="$(uname -m)"

    case "$_os" in
        Linux)  _target_os="unknown-linux-gnu" ;;
        Darwin) _target_os="apple-darwin" ;;
        *)      err "unsupported operating system: $_os" ;;
    esac

    case "$_arch" in
        x86_64|amd64)  _target_arch="x86_64" ;;
        aarch64|arm64) _target_arch="aarch64" ;;
        *)             err "unsupported CPU architecture: $_arch" ;;
    esac

    printf '%s-%s' "$_target_arch" "$_target_os"
}

find_local_repo() {
    if [ -f "./Cargo.toml" ] && [ -f "./crates/qgo_driver/Cargo.toml" ] && [ -d "./std" ]; then
        pwd
        return 0
    fi
    case "$0" in
        */*)
            _script_dir="$(cd "$(dirname "$0")" 2>/dev/null && pwd || true)"
            if [ -n "$_script_dir" ]; then
                _repo_cand="$(cd "$_script_dir/.." 2>/dev/null && pwd || true)"
                if [ -n "$_repo_cand" ] && [ -f "$_repo_cand/Cargo.toml" ] && [ -f "$_repo_cand/crates/qgo_driver/Cargo.toml" ] && [ -d "$_repo_cand/std" ]; then
                    printf '%s' "$_repo_cand"
                    return 0
                fi
            fi
            ;;
    esac
    return 1
}

download_file() {
    _url="$1"
    _dest="$2"
    if command -v curl >/dev/null 2>&1; then
        curl -fsSL "$_url" -o "$_dest"
    elif command -v wget >/dev/null 2>&1; then
        wget -qO "$_dest" "$_url"
    else
        return 1
    fi
}

verify_sha256() {
    _file="$1"
    _sums="$2"
    _fname="$(basename "$_file")"
    _expected="$(awk -v f="$_fname" '$2 == f || $2 == ("*" f) { print $1; exit }' "$_sums" 2>/dev/null || true)"
    [ -n "$_expected" ] || return 0

    if command -v sha256sum >/dev/null 2>&1; then
        _actual="$(sha256sum "$_file" | awk '{ print $1 }')"
    elif command -v shasum >/dev/null 2>&1; then
        _actual="$(shasum -a 256 "$_file" | awk '{ print $1 }')"
    else
        warn "neither sha256sum nor shasum found; skipping checksum verification"
        return 0
    fi

    if [ "$_actual" != "$_expected" ]; then
        err "SHA256 checksum mismatch for $_fname (expected $_expected, got $_actual)"
    fi
    say "SHA256 checksum verified."
}

install_from_release() {
    _target="$(detect_target)"
    _archive="qgo-${_target}.tar.gz"
    if [ "$QGO_VERSION" = "latest" ]; then
        _base_url="${REPO_URL}/releases/latest/download"
    else
        _base_url="${REPO_URL}/releases/download/${QGO_VERSION}"
    fi

    _tmpdir="$(mktemp -d)"
    say "Checking prebuilt release for ${_target} (${QGO_VERSION})..."
    if ! download_file "${_base_url}/${_archive}" "${_tmpdir}/${_archive}" 2>/dev/null; then
        rm -rf "$_tmpdir"
        return 1
    fi

    if download_file "${_base_url}/SHA256SUMS.txt" "${_tmpdir}/SHA256SUMS.txt" 2>/dev/null; then
        verify_sha256 "${_tmpdir}/${_archive}" "${_tmpdir}/SHA256SUMS.txt"
    fi

    need_cmd tar
    mkdir -p "${_tmpdir}/extract"
    tar -xzf "${_tmpdir}/${_archive}" -C "${_tmpdir}/extract"

    _bin_src="$(find "${_tmpdir}/extract" -type f -name qgo | head -n 1)"
    [ -n "$_bin_src" ] || { rm -rf "$_tmpdir"; return 1; }

    mkdir -p "${QGO_INSTALL_PREFIX}/bin" "${QGO_INSTALL_PREFIX}/std"
    cp "$_bin_src" "${QGO_INSTALL_PREFIX}/bin/qgo"
    chmod +x "${QGO_INSTALL_PREFIX}/bin/qgo"

    _std_src="$(find "${_tmpdir}/extract" -type d -name std | head -n 1)"
    if [ -n "$_std_src" ]; then
        cp -R "$_std_src/." "${QGO_INSTALL_PREFIX}/std/"
    fi

    rm -rf "$_tmpdir"
    return 0
}

install_from_source_dir() {
    _src_dir="$1"
    need_cmd cargo
    say "Building qgo release binary from ${_src_dir}..."
    (cd "$_src_dir" && cargo build --release -p qgo_driver --bin qgo)

    _built_bin="${_src_dir}/target/release/qgo"
    [ -f "$_built_bin" ] || err "expected compiled binary at ${_built_bin}"

    mkdir -p "${QGO_INSTALL_PREFIX}/bin" "${QGO_INSTALL_PREFIX}/std"
    cp "$_built_bin" "${QGO_INSTALL_PREFIX}/bin/qgo"
    chmod +x "${QGO_INSTALL_PREFIX}/bin/qgo"

    if [ -d "${_src_dir}/std" ]; then
        rm -rf "${QGO_INSTALL_PREFIX}/std"
        mkdir -p "${QGO_INSTALL_PREFIX}/std"
        cp -R "${_src_dir}/std/." "${QGO_INSTALL_PREFIX}/std/"
    fi
}

install_from_remote_source() {
    need_cmd git
    need_cmd cargo
    _tmpdir="$(mktemp -d)"
    say "Cloning ${REPO_URL} (branch: ${QGO_BRANCH})..."
    if ! git clone --depth 1 --branch "${QGO_BRANCH}" "${REPO_URL}.git" "${_tmpdir}/qgo" 2>/dev/null; then
        warn "branch '${QGO_BRANCH}' not found; cloning default repository branch..."
        git clone --depth 1 "${REPO_URL}.git" "${_tmpdir}/qgo"
    fi
    install_from_source_dir "${_tmpdir}/qgo"
    rm -rf "$_tmpdir"
}

write_env_scripts() {
    cat > "${QGO_INSTALL_PREFIX}/env" <<EOF
#!/bin/sh
# QGo shell environment helper
export QGO_HOME="${QGO_INSTALL_PREFIX}"
case ":\${PATH}:" in
    *:"${QGO_INSTALL_PREFIX}/bin":*) ;;
    *) export PATH="${QGO_INSTALL_PREFIX}/bin:\${PATH}" ;;
esac
EOF
    chmod +x "${QGO_INSTALL_PREFIX}/env"

    cat > "${QGO_INSTALL_PREFIX}/env.fish" <<EOF
# QGo fish shell environment helper
set -gx QGO_HOME "${QGO_INSTALL_PREFIX}"
if not contains "${QGO_INSTALL_PREFIX}/bin" \$PATH
    set -gx PATH "${QGO_INSTALL_PREFIX}/bin" \$PATH
end
EOF
}

update_posix_profile() {
    _rc="$1"
    _marker_start="# >>> qgo initialize >>>"
    _marker_end="# <<< qgo initialize <<<"

    if [ -f "$_rc" ] && grep -Fq "$_marker_start" "$_rc" 2>/dev/null; then
        # Replace existing managed block idempotently
        _tmp="$(mktemp)"
        awk -v s="$_marker_start" -v e="$_marker_end" '
            $0 == s { skip = 1; next }
            $0 == e { skip = 0; next }
            !skip { print }
        ' "$_rc" > "$_tmp"
        mv "$_tmp" "$_rc"
    fi

    mkdir -p "$(dirname "$_rc")"
    cat >> "$_rc" <<EOF
${_marker_start}
[ -f "${QGO_INSTALL_PREFIX}/env" ] && . "${QGO_INSTALL_PREFIX}/env"
${_marker_end}
EOF
}

update_fish_profile() {
    _rc="$1"
    _marker_start="# >>> qgo initialize >>>"
    _marker_end="# <<< qgo initialize <<<"

    if [ -f "$_rc" ] && grep -Fq "$_marker_start" "$_rc" 2>/dev/null; then
        _tmp="$(mktemp)"
        awk -v s="$_marker_start" -v e="$_marker_end" '
            $0 == s { skip = 1; next }
            $0 == e { skip = 0; next }
            !skip { print }
        ' "$_rc" > "$_tmp"
        mv "$_tmp" "$_rc"
    fi

    mkdir -p "$(dirname "$_rc")"
    cat >> "$_rc" <<EOF
${_marker_start}
test -f "${QGO_INSTALL_PREFIX}/env.fish"; and source "${QGO_INSTALL_PREFIX}/env.fish"
${_marker_end}
EOF
}

configure_shell_path() {
    _updated=""
    for _rc in "$HOME/.bashrc" "$HOME/.bash_profile" "$HOME/.zshrc" "$HOME/.profile"; do
        if [ -f "$_rc" ]; then
            update_posix_profile "$_rc"
            _updated="${_updated} ${_rc}"
        fi
    done

    if [ -f "$HOME/.config/fish/config.fish" ] || command -v fish >/dev/null 2>&1; then
        update_fish_profile "$HOME/.config/fish/config.fish"
        _updated="${_updated} $HOME/.config/fish/config.fish"
    fi

    # If no shell rc file existed yet, initialize ~/.profile (and ~/.zshrc on macOS)
    if [ -z "$_updated" ]; then
        update_posix_profile "$HOME/.profile"
        _updated="$HOME/.profile"
        if [ "$(uname -s)" = "Darwin" ]; then
            update_posix_profile "$HOME/.zshrc"
            _updated="${_updated} $HOME/.zshrc"
        fi
    fi

    say "Updated shell profile(s):${_updated}"
}

main() {
    say "Installing QGo into ${QGO_INSTALL_PREFIX}..."

    if _local_repo="$(find_local_repo)"; then
        say "Detected local QGo repository at ${_local_repo}."
        install_from_source_dir "$_local_repo"
    elif [ "$QGO_FROM_SOURCE" = "1" ]; then
        install_from_remote_source
    else
        if ! install_from_release; then
            warn "prebuilt release archive not available; falling back to building from source with cargo..."
            install_from_remote_source
        fi
    fi

    write_env_scripts

    if [ "$QGO_MODIFY_PATH" = "1" ]; then
        configure_shell_path
    else
        say "Skipping PATH modification (--no-modify-path)."
    fi

    _ver="$("${QGO_INSTALL_PREFIX}/bin/qgo" --version)"
    say "Installed ${_ver} to ${QGO_INSTALL_PREFIX}/bin/qgo"
    say "Standard library installed to ${QGO_INSTALL_PREFIX}/std"
    printf '\nTo start using qgo in your current shell, run:\n\n  . "%s/env"\n\nOr open a new terminal and run:\n\n  qgo --version\n' "${QGO_INSTALL_PREFIX}"
}

main
