# Builds the two CloudMTP programs. The orchestrator is plain Go; the checker
# links the llama.cpp build in BUILD, so it is compiled on the checker machine.
#
#   make               both programs into bin/
#   make test          unit tests, no model needed
#   make integration   the checker's core against the real model in MODEL
#   make smoke         both programs on the real model, driven with curl
#
# BUILD holds libllama.so and libggml-cpu-*.so; TAG is the llama.cpp release it
# came from (`llama-server --version`), whose headers are fetched to compile.

GO    ?= go
BUILD ?= $(HOME)/Desktop/llama-cpu/llama-b12887
TAG   ?= b12887
MODEL ?= $(HOME)/Desktop/gemma-4-E4B-it-Q4_K_M.gguf

ABUILD := $(abspath $(BUILD))
INC    := internal/llamacore/inc
LLAMA  := CGO_CFLAGS="-I$(CURDIR)/$(INC)" CGO_LDFLAGS="-L$(ABUILD) -Wl,-rpath,$(ABUILD)"
SRC    := $(shell find cmd internal -name '*.go') go.mod

.PHONY: all test integration smoke clean

all: bin/mtp-server bin/mtp-checker

bin/mtp-server: $(SRC)
	$(GO) build -o $@ ./cmd/mtp-server

bin/mtp-checker: $(SRC) $(INC)/.$(TAG)
	$(LLAMA) $(GO) build -tags llama -ldflags "-X main.backendDir=$(ABUILD)" -o $@ ./cmd/mtp-checker

# llama.cpp's headers, from the release that built BUILD so the structs match
$(INC)/.$(TAG):
	mkdir -p $(INC)
	for f in include/llama.h ggml/include/ggml.h ggml/include/ggml-cpu.h ggml/include/ggml-backend.h \
	         ggml/include/ggml-opt.h ggml/include/ggml-alloc.h ggml/include/gguf.h; do \
	    curl -fsSL -o $(INC)/$$(basename $$f) https://raw.githubusercontent.com/ggml-org/llama.cpp/$(TAG)/$$f || exit 1; \
	done
	touch $@

test:
	$(GO) vet ./...
	$(GO) test -race ./...

integration: $(INC)/.$(TAG)
	$(LLAMA) MTP_MODEL=$(MODEL) MTP_BACKEND_DIR=$(ABUILD) $(GO) test -tags llama -count=1 -v ./internal/llamacore

smoke: all
	sh scripts/smoke.sh $(MODEL)

clean:
	rm -rf bin $(INC)
