#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

if ! command -v rustup >/dev/null; then
  curl -fsSL --retry 3 https://sh.rustup.rs | sh -s -- -y --no-modify-path --default-toolchain none
  export PATH="${CARGO_HOME:-$HOME/.cargo}/bin:$PATH"
fi
export RUSTUP_TOOLCHAIN=1.92.0
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal --target wasm32-unknown-unknown --no-self-update

# Use the matching release binary to avoid compiling the CLI on every Pages build.
version=0.2.130
host=$(rustc --print host-tuple)
bundle="wasm-bindgen-$version-${host/%-linux-gnu/-linux-musl}"
url="https://github.com/wasm-bindgen/wasm-bindgen/releases/download/$version/$bundle.tar.gz"
mkdir -p target/tools/bin
curl -fsSL --retry 3 "$url" -o target/tools/bindgen.tar.gz
digest=$(curl -fsSL --retry 3 "$url.sha256sum" | cut -d' ' -f1)
echo "$digest  target/tools/bindgen.tar.gz" | sha256sum -c -
tar -xzf target/tools/bindgen.tar.gz -C target/tools/bin --strip-components=1 "$bundle/wasm-bindgen"

pnpm install --frozen-lockfile
pnpm build
