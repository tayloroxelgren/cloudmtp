//go:build llama

// Package llamacore wraps the llama.cpp calls the checker needs: one KV cache
// per sequence and a batched decode that reports the distribution after chosen
// positions. Every file here carries the `llama` tag, so builds without it skip
// the package entirely and need no llama.cpp headers. `make bin/mtp-checker`
// supplies the headers and the linker flags.
package llamacore

/*
#include <stdlib.h>
#include "checker_core.h"
*/
import "C"

import (
	"errors"
	"fmt"
	"unsafe"
)

// Pair is the top two tokens of one position's distribution.
type Pair struct {
	Top1        int32
	Top1Logprob float32
	Top2        int32
	Top2Logprob float32
}

// Core holds the model and one context shared by several sequences. Its calls
// must be serialized by the caller.
type Core struct {
	c      *C.mtp_core
	ctxLen int
}

// New loads model into a context that holds ctxLen tokens, shared by up to
// maxSeq sequences. kvType is llama.cpp's name for the KV cache type. When
// backendDir is not empty, ggml loads its backend libraries from there instead
// of from the executable's directory.
func New(model string, ctxLen, maxSeq, threads int, kvType, backendDir string) (*Core, error) {
	cModel, cKV, cDir := C.CString(model), C.CString(kvType), C.CString(backendDir)
	defer func() {
		C.free(unsafe.Pointer(cModel))
		C.free(unsafe.Pointer(cKV))
		C.free(unsafe.Pointer(cDir))
	}()
	var errBuf [512]C.char
	c := C.mtp_core_create(cModel, C.int(ctxLen), C.int(maxSeq), C.int(threads), cKV, cDir,
		&errBuf[0], C.int(len(errBuf)))
	if c == nil {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	return &Core{c: c, ctxLen: int(C.mtp_core_ctx_len(c))}, nil
}

// CtxLen is the number of tokens a sequence can hold.
func (l *Core) CtxLen() int { return l.ctxLen }

// Len is the number of tokens the sequence holds.
func (l *Core) Len(seq int) int {
	return int(C.mtp_core_len(l.c, C.int(seq)))
}

// Truncate keeps the first n tokens of the sequence and drops the rest.
func (l *Core) Truncate(seq, n int) error {
	var errBuf [512]C.char
	if C.mtp_core_truncate(l.c, C.int(seq), C.int(n), &errBuf[0], C.int(len(errBuf))) != 0 {
		return errors.New(C.GoString(&errBuf[0]))
	}
	return nil
}

// Clear empties the sequence.
func (l *Core) Clear(seq int) error {
	var errBuf [512]C.char
	if C.mtp_core_clear(l.c, C.int(seq), &errBuf[0], C.int(len(errBuf))) != 0 {
		return errors.New(C.GoString(&errBuf[0]))
	}
	return nil
}

// Decode appends tokens to the sequence, the first at position pos, and leaves
// them in the cache. For every token from index logitsFrom on it returns the
// distribution after that token.
func (l *Core) Decode(seq, pos int, tokens []int32, logitsFrom int) ([]Pair, error) {
	if len(tokens) == 0 || logitsFrom < 0 || logitsFrom >= len(tokens) {
		return nil, fmt.Errorf("decode needs 1..N tokens and a logitsFrom below N (got %d tokens, logitsFrom %d)", len(tokens), logitsFrom)
	}
	ids := make([]int32, 2*(len(tokens)-logitsFrom))
	lps := make([]float32, len(ids))
	var errBuf [512]C.char
	n := int(C.mtp_core_decode(l.c, C.int(seq), C.int(pos),
		(*C.int32_t)(unsafe.Pointer(&tokens[0])), C.int(len(tokens)), C.int(logitsFrom),
		(*C.int32_t)(unsafe.Pointer(&ids[0])), (*C.float)(unsafe.Pointer(&lps[0])),
		&errBuf[0], C.int(len(errBuf))))
	if n < 0 {
		return nil, errors.New(C.GoString(&errBuf[0]))
	}
	out := make([]Pair, n)
	for i := range out {
		out[i] = Pair{
			Top1:        ids[2*i],
			Top1Logprob: lps[2*i],
			Top2:        ids[2*i+1],
			Top2Logprob: lps[2*i+1],
		}
	}
	return out, nil
}

// Close releases the model and the context.
func (l *Core) Close() {
	if l.c != nil {
		C.mtp_core_free(l.c)
		l.c = nil
	}
}
