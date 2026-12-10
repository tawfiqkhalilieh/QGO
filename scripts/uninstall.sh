#!/bin/sh
# QGo Uninstaller (Linux / macOS)
#
# Usage:
#   ./scripts/uninstall.sh [--prefix <dir>]

set -eu

QGO_INSTALL_PREFIX="${QGO_HOME:-$HOME/.qgo}"
MARKER_START="# >>> qgo initialize >>>"
MARKER_END="# <<< qgo initialize <<<"

say() {
    printf '[qgo-uninstall] %s\n' "$1"
}

err() {
    printf '[qgo-uninstall] error: %s\n' "$1" >&2
    exit 1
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
        -h|--help)
            printf 'Usage: uninstall.sh [--prefix <dir>]\n'
            exit 0
            ;;
        *)
            err "unknown option: $1"
            ;;
    esac
done

clean_profile() {
    _rc="$1"
    if [ -f "$_rc" ] && grep -Fq "$MARKER_START" "$_rc" 2>/dev/null; then
        _tmp="$(mktemp)"
        awk -v s="$MARKER_START" -v e="$MARKER_END" '
            $0 == s { skip = 1; next }
            $0 == e { skip = 0; next }
            !skip { print }
        ' "$_rc" > "$_tmp"
        mv "$_tmp" "$_rc"
        say "Removed QGo PATH block from ${_rc}"
    fi
}

for _rc in "$HOME/.bashrc" "$HOME/.bash_profile" "$HOME/.zshrc" "$HOME/.profile" "$HOME/.config/fish/config.fish"; do
    clean_profile "$_rc"
done

if [ -d "$QGO_INSTALL_PREFIX" ]; then
    rm -rf "$QGO_INSTALL_PREFIX"
    say "Removed ${QGO_INSTALL_PREFIX}"
else
    say "Install directory ${QGO_INSTALL_PREFIX} was not found (nothing to remove)."
fi

say "QGo has been uninstalled. Restart your shell to refresh PATH."
