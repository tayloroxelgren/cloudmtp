//go:build llama

// Package llamacore is the checker's model: e4b in one llama.cpp context whose
// KV cache is shared by several sequences, behind the checker.Core interface.
// Every file carries the `llama` tag, so other builds skip the package and need
// no llama.cpp headers; `make bin/mtp-checker` supplies them and the -L flags.
package llamacore

/*
#cgo LDFLAGS: -lllama -lggml -lggml-base -lm
#include <stdlib.h>
#include <string.h>
#include "llama.h"

static void quiet(enum ggml_log_level level, const char * text, void * user) {}

static void core_init(const char * backend_dir) {
	if (getenv("MTP_LLAMA_VERBOSE") == NULL) llama_log_set(quiet, NULL);
	llama_backend_init();
	if (backend_dir[0] != '\0') ggml_backend_load_all_from_path(backend_dir);
}

static int kv_type(const char * name) {
	for (int t = 0; t < GGML_TYPE_COUNT; t++) {
		const char * n = ggml_type_name((enum ggml_type) t);
		if (n != NULL && strcmp(n, name) == 0) return t;
	}
	return -1;
}

// A whole request is one batch (n_batch = n_ctx); llama.cpp splits it into
// ubatches. Outputs are only requested for the drafts and the token before them.
static struct llama_context * core_context(struct llama_model * m, int n_ctx, int n_seq, int n_out, int threads, int kv) {
	struct llama_context_params p = llama_context_default_params();
	p.n_ctx = p.n_batch = (uint32_t) n_ctx;
	p.n_seq_max = (uint32_t) n_seq;
	p.n_outputs_max = (uint32_t) n_out;
	p.n_threads = p.n_threads_batch = threads;
	p.kv_unified = true; // sessions share the cache, so each can use the whole context
	p.type_k = p.type_v = (enum ggml_type) kv;
	return llama_init_from_model(m, p);
}

// Decode tokens[0..n) at positions pos.. of sequence seq and store the most
// likely next token after each of tokens[from..n) in out. 0 on success.
static int core_decode(struct llama_context * ctx, struct llama_batch_ext * b, int seq, int pos,
                       const int32_t * tokens, int n, int from, int32_t * out) {
	llama_batch_ext_clear(b);
	for (int i = 0; i < n; i++) {
		int32_t idx = llama_batch_ext_add_token(b, seq, tokens[i]);
		llama_pos p = pos + i;
		if (idx < 0 || !llama_batch_ext_set_pos(b, idx, &p) ||
		    (i >= from && !llama_batch_ext_set_output_logits(b, idx, true))) return -1;
	}
	if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b) != 0) return -1;
	const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
	for (int i = from; i < n; i++) {
		const float * logits = llama_get_logits_ith(ctx, i);
		if (logits == NULL) return -1;
		int best = 0;
		for (int v = 1; v < n_vocab; v++) if (logits[v] > logits[best]) best = v;
		out[i - from] = best;
	}
	return 0;
}
*/
import "C"

import (
	"fmt"
	"sync"
	"unsafe"
)

// Core is a loaded model. The checker serializes its calls.
type Core struct {
	model  *C.struct_llama_model
	ctx    *C.struct_llama_context
	batch  *C.struct_llama_batch_ext
	ctxLen int
}

var initOnce sync.Once

// New loads model into a context of ctxLen tokens shared by up to maxSeq
// sequences, with a KV cache of type kvType (f16, q8_0, ...). A decode may ask
// for at most maxOutputs predictions. backendDir, when set, is where ggml loads
// its backend libraries (libggml-cpu-*.so) from.
func New(model string, ctxLen, maxSeq, maxOutputs, threads int, kvType, backendDir string) (*Core, error) {
	cModel, cKV, cDir := C.CString(model), C.CString(kvType), C.CString(backendDir)
	defer C.free(unsafe.Pointer(cModel))
	defer C.free(unsafe.Pointer(cKV))
	defer C.free(unsafe.Pointer(cDir))

	initOnce.Do(func() { C.core_init(cDir) })
	kv := C.kv_type(cKV)
	if kv < 0 {
		return nil, fmt.Errorf("unknown KV cache type %q", kvType)
	}
	// Without repacking, the weights stay in the mmapped model file, so their
	// pages are shared with a llama-server serving the same file (--no-repack).
	mp := C.llama_model_default_params()
	mp.use_extra_bufts = false
	m := C.llama_model_load_from_file(cModel, mp)
	if m == nil {
		return nil, fmt.Errorf("cannot load model %s", model)
	}
	ctx := C.core_context(m, C.int(ctxLen), C.int(maxSeq), C.int(maxOutputs), C.int(threads), kv)
	if ctx == nil {
		C.llama_model_free(m)
		return nil, fmt.Errorf("cannot create a %d-token %s context", ctxLen, kvType)
	}
	return &Core{model: m, ctx: ctx, batch: C.llama_batch_ext_init(ctx), ctxLen: int(C.llama_n_ctx_seq(ctx))}, nil
}

// CtxLen is the number of tokens a sequence can hold.
func (c *Core) CtxLen() int { return c.ctxLen }

// Decode appends tokens to sequence seq at positions pos.. and returns the most
// likely next token after each of tokens[from:].
func (c *Core) Decode(seq, pos int, tokens []int32, from int) ([]int32, error) {
	if from < 0 || from >= len(tokens) {
		return nil, fmt.Errorf("decode of %d tokens from %d", len(tokens), from)
	}
	out := make([]int32, len(tokens)-from)
	if C.core_decode(c.ctx, c.batch, C.int(seq), C.int(pos), (*C.int32_t)(unsafe.Pointer(&tokens[0])),
		C.int(len(tokens)), C.int(from), (*C.int32_t)(unsafe.Pointer(&out[0]))) != 0 {
		return nil, fmt.Errorf("decode of %d tokens at position %d failed", len(tokens), pos)
	}
	return out, nil
}

// Truncate keeps the first n tokens of sequence seq.
func (c *Core) Truncate(seq, n int) error {
	if !C.llama_memory_seq_rm(C.llama_get_memory(c.ctx), C.llama_seq_id(seq), C.llama_pos(n), -1) {
		return fmt.Errorf("cannot truncate sequence %d to %d tokens", seq, n)
	}
	return nil
}

// Close releases the model.
func (c *Core) Close() {
	C.llama_batch_ext_free(c.batch)
	C.llama_free(c.ctx)
	C.llama_model_free(c.model)
}
