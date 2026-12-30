#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
command -v cargo >/dev/null || { echo 'Install the Rust toolchain, then run this script again.' >&2; exit 1; }
cargo build --release --locked
./target/release/semantic-cloud setup
printf '\nStart the app with ./target/release/semantic-cloud and choose a folder.\n'
