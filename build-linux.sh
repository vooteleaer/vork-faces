#!/bin/sh
# A static Linux vork-faces (musl, x86_64), into target/linux. In
# rust:1-bookworm, with vork-storage beside this repository:
#
#     docker run --rm -v "$PWD/..:/src" -w /src/vork-faces rust:1-bookworm sh build-linux.sh
set -e
apt-get update -qq && apt-get install -y -qq --no-install-recommends musl-tools >/dev/null
rustup target add x86_64-unknown-linux-musl
export CARGO_TARGET_DIR=/src/vork-faces/target/linux-build
cargo build --release --target x86_64-unknown-linux-musl
mkdir -p target/linux && cp $CARGO_TARGET_DIR/x86_64-unknown-linux-musl/release/vork-faces target/linux/
ls -l target/linux
