#!/usr/bin/env bash
# Build llama.cpp from source with native CPU optimizations
set -e

LLAMA_DIR="${LLAMA_DIR:-/tmp/llama.cpp}"

if [ ! -d "$LLAMA_DIR" ]; then
    echo "Cloning llama.cpp..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp.git "$LLAMA_DIR"
fi

cd "$LLAMA_DIR"
echo "Configuring with native CPU optimizations..."
cmake -B build -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
echo "Building (using $(nproc) cores)..."
cmake --build build --config Release -j"$(nproc)"
echo "Done. Binaries in $LLAMA_DIR/build/bin/"
