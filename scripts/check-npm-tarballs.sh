#!/usr/bin/env bash
# Checks the npm packages in dist/ for one version, then installs and imports the Linux one.
set -euo pipefail
RELEASE_VERSION="${1:?usage: check-npm-tarballs.sh VERSION}"
ROOT_TGZ="dist/glrmask-node-${RELEASE_VERSION}.tgz"
test -f "$ROOT_TGZ"
WEB_TGZ="dist/glrmask-web-${RELEASE_VERSION}.tgz"
test -f "$WEB_TGZ"
test "$(tar -xOzf "$WEB_TGZ" package/package.json | jq -r .name)" = '@glrmask/web'
test "$(tar -xOzf "$WEB_TGZ" package/package.json | jq -r .version)" = "$RELEASE_VERSION"
tar -tzf "$WEB_TGZ" | grep -F 'package/pkg/glrmask_wasm_bg.wasm'
PKG_JSON="$(tar -xOzf "$ROOT_TGZ" package/package.json)"
test "$(printf '%s' "$PKG_JSON" | jq -r .name)" = '@glrmask/node'
test "$(printf '%s' "$PKG_JSON" | jq -r .version)" = "$RELEASE_VERSION"
# The thin root must not embed binaries or the retired fat manifest.
if tar -tzf "$ROOT_TGZ" | grep -E 'package/glrmask\..+\.node|package/native-manifest\.json'; then
  echo 'Thin root must not contain native binaries or native-manifest.json' >&2
  exit 1
fi
tar -xOzf "$ROOT_TGZ" package/platform-manifest.json > /tmp/platform-manifest.json
test "$(jq -r .version /tmp/platform-manifest.json)" = "$RELEASE_VERSION"
test "$(jq -r '.targets | keys | length' /tmp/platform-manifest.json)" -eq 8
for tag in win32-x64-msvc win32-arm64-msvc darwin-x64 darwin-arm64 linux-x64-gnu linux-arm64-gnu linux-x64-musl linux-arm64-musl; do
  TGZ="dist/glrmask-node-${tag}-${RELEASE_VERSION}.tgz"
  test -f "$TGZ" || { echo "Missing platform tarball $TGZ" >&2; exit 1; }
  NAME="$(tar -xOzf "$TGZ" package/package.json | jq -r .name)"
  test "$NAME" = "@glrmask/node-${tag}"
  test "$(tar -xOzf "$TGZ" package/package.json | jq -r .version)" = "$RELEASE_VERSION"
  # Provenance: the binary inside the platform tarball must match the
  # size/sha256 recorded in the thin root's platform-manifest.json.
  EXPECTED_SIZE="$(jq -r ".targets[\"$tag\"].size" /tmp/platform-manifest.json)"
  EXPECTED_SHA="$(jq -r ".targets[\"$tag\"].sha256" /tmp/platform-manifest.json)"
  tar -xOzf "$TGZ" "package/glrmask.${tag}.node" > /tmp/check.node
  test "$(stat -c%s /tmp/check.node)" = "$EXPECTED_SIZE"
  test "$(sha256sum /tmp/check.node | cut -d' ' -f1)" = "$EXPECTED_SHA"
done
mkdir consumer
printf '{"name":"release-smoke","version":"0.0.0","private":true}\n' > consumer/package.json
cd consumer
npm install --ignore-scripts --no-audit --no-fund --no-save \
  "../dist/glrmask-node-${RELEASE_VERSION}.tgz" \
  "../dist/glrmask-node-linux-x64-gnu-${RELEASE_VERSION}.tgz"
node --input-type=module -e "import { Grammar, Vocab } from '@glrmask/node'; if (!Grammar || !Vocab) throw Error('Missing exports')"
