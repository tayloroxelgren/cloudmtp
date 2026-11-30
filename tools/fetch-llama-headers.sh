#!/bin/sh
# Fetch the llama.cpp public headers needed to compile against libllama.so.
#
# The tag must match the build that provides libllama.so, otherwise the struct
# layouts may not match the library (`llama-server --version` prints the build).
#
#   ./fetch-llama-headers.sh b12887 [dir]      # dir defaults to ./inc
set -eu

TAG=${1:?usage: fetch-llama-headers.sh <llama.cpp tag> [dir]}
DIR=${2:-inc}
BASE=${LLAMA_CPP_RAW:-https://raw.githubusercontent.com/ggml-org/llama.cpp}

mkdir -p "$DIR"
for f in \
    include/llama.h \
    ggml/include/ggml.h \
    ggml/include/ggml-cpu.h \
    ggml/include/ggml-backend.h \
    ggml/include/ggml-opt.h \
    ggml/include/gguf.h \
    ggml/include/ggml-alloc.h
do
    curl -fsSL -o "$DIR/$(basename "$f")" "$BASE/$TAG/$f"
done

echo "fetched llama.cpp $TAG headers into $(cd "$DIR" && pwd)"
