# Phase 1 verify probe: links the stock libllama.so of an existing llama.cpp build.
#
#   make                                   build the probe (also fetches headers)
#   make results                           every prompt, both modes, JSON into results/
#   make results KV=q8_0 OUT=results-q8_0  same with a q8_0 KV cache
#   make greedy                            greedy continuations for the draft machine
#
# `results` and `greedy` need a llama-server serving MODEL at SERVER; with KV other
# than f16 it must run with the same cache types (-ctk TYPE -ctv TYPE).
#
# BUILD must contain libllama.so and libggml-cpu-*.so; TAG is the llama.cpp release
# that BUILD came from (see `llama-server --version`).

BUILD  ?= $(HOME)/Desktop/llama-cpu/llama-b12887
TAG    ?= b12887
MODEL  ?= $(HOME)/Desktop/gemma-4-E4B-it-Q4_K_M.gguf
SERVER ?= http://127.0.0.1:8099
CFLAGS ?= -O2 -Wall -Wextra
KV     ?= f16
OUT    ?= results

PROMPTS := short medium long

all: mtp-verify-probe

inc/.tag-$(TAG): ../fetch-llama-headers.sh
	../fetch-llama-headers.sh $(TAG) inc
	touch $@

mtp-verify-probe: mtp-verify-probe.c inc/.tag-$(TAG)
	$(CC) $(CFLAGS) -o $@ mtp-verify-probe.c -I inc -L$(BUILD) -lllama -lggml-base -lm -Wl,-rpath,$(abspath $(BUILD))
	# ggml loads the CPU backend from the executable's directory, as it does for
	# llama-server in the build directory itself
	for f in $(BUILD)/libggml-cpu-*.so; do ln -sf "$$(readlink -f "$$f")" .; done

results: mtp-verify-probe
	mkdir -p $(OUT)
	for p in $(PROMPTS); do \
	    ./run_probe.py --model $(MODEL) --server $(SERVER) --prompt-file prompts/$$p.txt --kv $(KV) --raw $(OUT)/$$p.json || exit 1; \
	    ./run_probe.py --model $(MODEL) --server $(SERVER) --prompt-file prompts/$$p.txt --kv $(KV) --mode selfcheck --raw $(OUT)/$$p.selfcheck.json || exit 1; \
	done

greedy: mtp-verify-probe
	mkdir -p $(OUT)
	for p in $(PROMPTS); do \
	    ./run_probe.py --model $(MODEL) --server $(SERVER) --prompt-file prompts/$$p.txt --kv $(KV) --mode export --raw $(OUT)/$$p.greedy.json || exit 1; \
	done

clean:
	rm -rf inc mtp-verify-probe libggml-cpu-*.so

.PHONY: all results greedy clean
