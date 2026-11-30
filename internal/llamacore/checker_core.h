// checker_core.h — the libllama calls behind the checker adapter.
//
// Compiled by cgo as part of internal/checker, in builds with the `llama` tag.
// The llama.cpp headers are fetched into inc/ by tools/fetch-llama-headers.sh and
// must match the libllama.so that is linked against; the build passes -I to them.
#ifndef CHECKER_CORE_H
#define CHECKER_CORE_H

#include <stdint.h>

typedef struct mtp_core mtp_core;

// Load the model and create one context that holds up to max_seq sequences.
// kv_type is llama.cpp's name for the KV cache type (f16, q8_0, ...). When
// backend_dir is not empty, ggml looks there for its backend libraries
// (libggml-cpu-*.so) instead of next to the executable. Returns NULL and writes
// a message to err.
mtp_core * mtp_core_create(const char * model_path, int n_ctx, int max_seq, int n_threads,
                           const char * kv_type, const char * backend_dir,
                           char * err, int err_len);

// Release the model and the context.
void mtp_core_free(mtp_core * c);

// Number of tokens a sequence can hold.
int mtp_core_ctx_len(const mtp_core * c);

// Number of tokens the sequence holds.
int mtp_core_len(const mtp_core * c, int seq);

// Keep the first n tokens of the sequence and drop the rest. 0 on success.
int mtp_core_truncate(mtp_core * c, int seq, int n, char * err, int err_len);

// Drop every token of the sequence. 0 on success.
int mtp_core_clear(mtp_core * c, int seq, char * err, int err_len);

// Decode tokens[0..n) as the sequence's positions pos..pos+n-1, leaving them in
// the cache. For every token from index logits_from on, store the two most likely
// next tokens: out_ids[2*i] and out_lps[2*i] for the best, [2*i+1] for the
// second (ids are token ids, lps are log-probabilities). Returns the number of
// stored distributions, or -1 with a message in err.
int mtp_core_decode(mtp_core * c, int seq, int pos, const int32_t * tokens, int n, int logits_from,
                    int32_t * out_ids, float * out_lps, char * err, int err_len);

#endif
