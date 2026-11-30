# Builds the CloudMTP checker. It links the llama.cpp build in BUILD, so it is
# compiled on the checker machine.
#
#   make                      both programs into bin/
#   make test                 unit tests (no model needed)
#   make integration          checker tests against the real model in MODEL
#
# BUILD must contain libllama.so and libggml-cpu-*.so; TAG is the llama.cpp
# release BUILD came from (see `llama-server --version`).
#
# Without `make`, the checker can be built directly:
#   tools/fetch-llama-headers.sh b12887 internal/checker/inc
#   CGO_CFLAGS="-I$PWD/internal/checker/inc" \
#   CGO_LDFLAGS="-L$BUILD -lllama -lggml -lggml-base -lm -Wl,-rpath,$BUILD" \
#   go build -tags llama -o mtp-checker ./cmd/mtp-checker

GO     ?= go
BUILD  ?= $(HOME)/Desktop/llama-cpu/llama-b12887
TAG    ?= b12887
MODEL  ?= $(HOME)/Desktop/gemma-4-E4B-it-Q4_K_M.gguf

GO_SOURCES := $(shell find cmd internal -name '*.go') go.mod
ABUILD     := $(abspath $(BUILD))
CHECKER_ENV := CGO_CFLAGS="-I$(CURDIR)/internal/checker/inc" \
               CGO_LDFLAGS="-L$(ABUILD) -lllama -lggml -lggml-base -lm -Wl,-rpath,$(ABUILD)"

.PHONY: all test integration clean

all: bin/mtp-checker

internal/checker/inc/.tag-$(TAG): tools/fetch-llama-headers.sh
	tools/fetch-llama-headers.sh $(TAG) internal/checker/inc
	@touch $@

bin/mtp-checker: $(GO_SOURCES) internal/llamacore/checker_core.c internal/llamacore/checker_core.h internal/checker/inc/.tag-$(TAG)
	@mkdir -p bin
	env $(CHECKER_ENV) $(GO) build -tags llama -o $@ ./cmd/mtp-checker
	# ggml loads the CPU backend from the executable's directory unless -backend-dir says otherwise
	for f in $(BUILD)/libggml-cpu-*.so; do ln -sf "$$(readlink -f "$$f")" bin/; done

test:
	$(GO) vet ./...
	$(GO) test ./...

integration: bin/mtp-checker
	env $(CHECKER_ENV) MTP_MODEL=$(MODEL) MTP_BACKEND_DIR=$(ABUILD) $(GO) test -tags llama -count=1 -v ./internal/checker -run Llama

clean:
	rm -rf bin internal/checker/inc
