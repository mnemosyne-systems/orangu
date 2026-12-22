#!/bin/sh
# Copyright (C) 2026 The orangu community
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.
# Usage: curl -fsSL https://mnemosyne-systems.github.io/orangu/install.sh | sh
# Override install directory: INSTALL_DIR=/usr/local/bin sh install.sh
set -e

REPO="mnemosyne-systems/orangu"
INSTALL_DIR="${INSTALL_DIR:-$HOME/.local/bin}"
# The cheat sheet goes next to the configuration, not on the PATH.
DOC_DIR="${DOC_DIR:-$HOME/.orangu}"
CHEATSHEET="orangu-cheatsheet-en.pdf"

if command -v curl >/dev/null 2>&1; then
    fetch()    { curl -fsSL "$1"; }
    fetch_to() { curl -fsSL -o "$2" "$1"; }
elif command -v wget >/dev/null 2>&1; then
    fetch()    { wget -qO- "$1"; }
    fetch_to() { wget -qO "$2" "$1"; }
else
    echo "error: curl or wget is required" >&2; exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    sha256_of() { sha256sum < "$1" | cut -d' ' -f1; }
elif command -v shasum >/dev/null 2>&1; then
    sha256_of() { shasum -a 256 < "$1" | cut -d' ' -f1; }
elif command -v openssl >/dev/null 2>&1; then
    sha256_of() { openssl dgst -sha256 < "$1" | sed 's/.*[ =]//'; }
else
    echo "error: sha256sum, shasum or openssl is required" >&2; exit 1
fi

command -v tar >/dev/null 2>&1 || { echo "error: tar is required" >&2; exit 1; }

# Detect OS and architecture
case "$(uname -s)" in
    Linux)  OS="linux" ;;
    Darwin) OS="darwin" ;;
    *)      echo "error: unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac

case "$(uname -m)" in
    x86_64)        ARCH="x86_64" ;;
    aarch64|arm64) ARCH="aarch64" ;;
    *)             echo "error: unsupported architecture: $(uname -m)" >&2; exit 1 ;;
esac

# On Linux, detect glibc vs musl
if [ "$OS" = "linux" ]; then
    if ldd --version 2>&1 | grep -qi musl; then LIBC="musl"; else LIBC="gnu"; fi
    TARGET="${ARCH}-unknown-linux-${LIBC}"
else
    TARGET="${ARCH}-apple-darwin"
fi

echo "Platform: ${TARGET}"

# Resolve latest release
RELEASE=$(fetch "https://api.github.com/repos/${REPO}/releases/latest") || RELEASE=""
VERSION=$(printf '%s\n' "$RELEASE" | grep '"tag_name"' | sed 's/.*"tag_name": *"\([^"]*\)".*/\1/')
[ -n "$VERSION" ] || { echo "error: could not fetch latest release" >&2; exit 1; }
echo "Version:  ${VERSION}"

ASSET="orangu-${VERSION}-${TARGET}.tar.gz"
URL="https://github.com/${REPO}/releases/download/${VERSION}/${ASSET}"

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "Downloading ${ASSET}..."
fetch_to "$URL" "${TMP}/${ASSET}" || { echo "error: download failed: ${URL}" >&2; exit 1; }

# The archive has to be the one the release lists. A release whose own file
# list names no SHA256SUMS was published without one; when it does name it,
# not getting it is an error like a wrong checksum is.
if printf '%s\n' "$RELEASE" | grep -q '"name": *"SHA256SUMS"'; then
    SUMS_URL="https://github.com/${REPO}/releases/download/${VERSION}/SHA256SUMS"
    fetch_to "$SUMS_URL" "${TMP}/SHA256SUMS" || { echo "error: download failed: ${SUMS_URL}" >&2; exit 1; }
    EXPECTED=$(awk -v name="$ASSET" '$2 == name || $2 == "*" name { print $1; exit }' "${TMP}/SHA256SUMS")
    [ -n "$EXPECTED" ] || { echo "error: SHA256SUMS does not list ${ASSET}" >&2; exit 1; }
    ACTUAL=$(sha256_of "${TMP}/${ASSET}")
    if [ "$ACTUAL" != "$EXPECTED" ]; then
        echo "error: ${ASSET} does not match its checksum; nothing was installed" >&2
        echo "  expected ${EXPECTED}" >&2
        echo "  got      ${ACTUAL}" >&2
        exit 1
    fi
    echo "Verified: SHA-256 ${ACTUAL}"
else
    echo "warning: release ${VERSION} has no SHA256SUMS, so ${ASSET} was not verified" >&2
fi

tar -xzf "${TMP}/${ASSET}" -C "$TMP" || { echo "error: could not extract ${ASSET}" >&2; exit 1; }

mkdir -p "$INSTALL_DIR"
[ -w "$INSTALL_DIR" ] || { echo "error: ${INSTALL_DIR} is not writable — try sudo or set INSTALL_DIR" >&2; exit 1; }

# The whole stack: the editor plus the coordinator, the inference server, the
# benchmarking tool and the model builder — every executable the release
# archive carries.
for bin in orangu orangu-coordinator orangu-server orangu-bench orangu-gguf; do
    [ -f "${TMP}/${bin}" ] || { echo "error: ${bin} not found in archive" >&2; exit 1; }
    cp "${TMP}/${bin}" "${INSTALL_DIR}/${bin}"
    chmod +x "${INSTALL_DIR}/${bin}"
    echo "Installed: ${INSTALL_DIR}/${bin}"
done

# The four-page cheat sheet — setup, coding, review, merge and push. Older
# archives do not carry it, so its absence is not an error.
CHEATSHEET_INSTALLED=""
if [ -f "${TMP}/${CHEATSHEET}" ]; then
    mkdir -p "$DOC_DIR"
    if cp "${TMP}/${CHEATSHEET}" "${DOC_DIR}/${CHEATSHEET}" 2>/dev/null; then
        echo "Installed: ${DOC_DIR}/${CHEATSHEET}"
        CHEATSHEET_INSTALLED="yes"
    else
        echo "warning: could not write the cheat sheet to ${DOC_DIR}"
    fi
fi

case ":${PATH}:" in
    *":${INSTALL_DIR}:"*) ;;
    *) echo "warning: ${INSTALL_DIR} is not in your PATH — add: export PATH=\"${INSTALL_DIR}:\$PATH\"" ;;
esac

echo ""
echo "Run 'orangu --help' to get started."
echo "Run 'orangu -s' to set up shell completions (every binary has -s: orangu-server, orangu-coordinator, orangu-bench, orangu-gguf)."
if [ -n "$CHEATSHEET_INSTALLED" ]; then
    echo "Setup, coding, review, merge and push on four pages: ${DOC_DIR}/${CHEATSHEET}"
fi
