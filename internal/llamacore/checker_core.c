// checker_core.c — see checker_core.h.
#include "checker_core.h"

#include "llama.h"

#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct mtp_core {
    struct llama_model *      model;
    struct llama_context *    ctx;
    struct llama_batch_ext *  batch;
    llama_memory_t            mem;
    int                       n_vocab;
    int                       n_ubatch;
    int                       n_ctx_seq;
};

static int fail(char * err, int err_len, const char * fmt, ...) {
    if (err != NULL && err_len > 0) {
        va_list ap;
        va_start(ap, fmt);
        vsnprintf(err, (size_t) err_len, fmt, ap);
        va_end(ap);
    }
    return -1;
}

static void quiet_log(enum ggml_log_level level, const char * text, void * user) {
    (void) level;
    (void) text;
    (void) user;
}

// llama.cpp is initialized once per process. backend_dir is only read during
// that call, so it only has to outlive mtp_core_create.
static pthread_once_t g_backend_once = PTHREAD_ONCE_INIT;
static const char *  g_backend_dir   = NULL;

static void backend_init(void) {
    if (getenv("MTP_LLAMA_VERBOSE") == NULL) {
        llama_log_set(quiet_log, NULL);
    }
    llama_backend_init();
    if (g_backend_dir != NULL && g_backend_dir[0] != '\0') {
        ggml_backend_load_all_from_path(g_backend_dir);
    }
}

static int parse_kv_type(const char * s, enum ggml_type * out) {
    if      (strcmp(s, "f32") == 0)   *out = GGML_TYPE_F32;
    else if (strcmp(s, "f16") == 0)   *out = GGML_TYPE_F16;
    else if (strcmp(s, "bf16") == 0)  *out = GGML_TYPE_BF16;
    else if (strcmp(s, "q8_0") == 0)  *out = GGML_TYPE_Q8_0;
    else if (strcmp(s, "q4_0") == 0)  *out = GGML_TYPE_Q4_0;
    else if (strcmp(s, "q4_1") == 0)  *out = GGML_TYPE_Q4_1;
    else if (strcmp(s, "q5_0") == 0)  *out = GGML_TYPE_Q5_0;
    else if (strcmp(s, "q5_1") == 0)  *out = GGML_TYPE_Q5_1;
    else if (strcmp(s, "iq4_nl") == 0) *out = GGML_TYPE_IQ4_NL;
    else return -1;
    return 0;
}

mtp_core * mtp_core_create(const char * model_path, int n_ctx, int max_seq, int n_threads,
                           const char * kv_type_name, const char * backend_dir,
                           char * err, int err_len) {
    if (model_path == NULL || model_path[0] == '\0') {
        fail(err, err_len, "no model path");
        return NULL;
    }
    if (n_ctx <= 0) {
        n_ctx = 4096;
    }
    if (max_seq <= 0) {
        max_seq = 1;
    }
    enum ggml_type kv_type = GGML_TYPE_F16;
    if (kv_type_name != NULL && kv_type_name[0] != '\0' && parse_kv_type(kv_type_name, &kv_type) != 0) {
        fail(err, err_len, "unknown KV cache type %q (f16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl, f32, bf16)", kv_type_name);
        return NULL;
    }

    g_backend_dir = backend_dir;
    pthread_once(&g_backend_once, backend_init);
    g_backend_dir = NULL;

    struct llama_model_params mp = llama_model_default_params();
    mp.progress_callback = NULL;
    struct llama_model * model = llama_model_load_from_file(model_path, mp);
    if (model == NULL) {
        fail(err, err_len, "cannot load model %s", model_path);
        return NULL;
    }

    // Sessions share one KV cache instead of splitting it, so each can use the
    // whole context.
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = (uint32_t) n_ctx;
    cp.n_seq_max       = (uint32_t) max_seq;
    cp.n_threads       = n_threads > 0 ? n_threads : 4;
    cp.n_threads_batch = cp.n_threads;
    cp.kv_unified      = max_seq > 1;
    cp.type_k          = kv_type;
    cp.type_v          = kv_type;
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == NULL) {
        llama_model_free(model);
        fail(err, err_len, "cannot create a %d-token context (type %s) for %s", n_ctx, ggml_type_name(kv_type), model_path);
        return NULL;
    }

    struct mtp_core * c = calloc(1, sizeof(*c));
    if (c == NULL) {
        llama_free(ctx);
        llama_model_free(model);
        fail(err, err_len, "out of memory");
        return NULL;
    }
    c->model    = model;
    c->ctx      = ctx;
    c->batch    = llama_batch_ext_init(ctx);
    c->mem      = llama_get_memory(ctx);
    c->n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(model));
    c->n_ubatch = (int) llama_n_ubatch(ctx);
    c->n_ctx_seq = (int) llama_n_ctx_seq(ctx);
    if (c->batch == NULL || c->mem == NULL) {
        mtp_core_free(c);
        fail(err, err_len, "cannot set up the context");
        return NULL;
    }
    return c;
}

void mtp_core_free(mtp_core * c) {
    if (c == NULL) {
        return;
    }
    if (c->batch != NULL) {
        llama_batch_ext_free(c->batch);
    }
    if (c->ctx != NULL) {
        llama_free(c->ctx);
    }
    if (c->model != NULL) {
        llama_model_free(c->model);
    }
    free(c);
}

int mtp_core_ctx_len(const mtp_core * c) {
    return c->n_ctx_seq;
}

int mtp_core_len(const mtp_core * c, int seq) {
    return (int) llama_memory_seq_pos_max(c->mem, (llama_seq_id) seq) + 1;
}

int mtp_core_truncate(mtp_core * c, int seq, int n, char * err, int err_len) {
    if (n < 0) {
        return fail(err, err_len, "cannot truncate to %d", n);
    }
    if (n >= mtp_core_len(c, seq)) {
        return 0;
    }
    if (!llama_memory_seq_rm(c->mem, (llama_seq_id) seq, n, -1)) {
        return fail(err, err_len, "cannot truncate sequence %d to %d tokens", seq, n);
    }
    return 0;
}

int mtp_core_clear(mtp_core * c, int seq, char * err, int err_len) {
    if (mtp_core_len(c, seq) == 0) {
        return 0;
    }
    if (!llama_memory_seq_rm(c->mem, (llama_seq_id) seq, -1, -1)) {
        return fail(err, err_len, "cannot clear sequence %d", seq);
    }
    return 0;
}

// Decode n tokens at positions pos0.. as sequence seq, with the output on for
// indices >= lfrom (INT_MAX for none). 0 on success.
static int decode(struct mtp_core * c, int seq, const int32_t * toks, int n, int pos0, int lfrom) {
    llama_batch_ext_clear(c->batch);
    for (int i = 0; i < n; i++) {
        int32_t r = llama_batch_ext_add_token(c->batch, (llama_seq_id) seq, toks[i]);
        if (r < 0) {
            return -1;
        }
        llama_pos p = pos0 + i;
        if (!llama_batch_ext_set_pos(c->batch, r, &p)) {
            return -1;
        }
        if (i >= lfrom && !llama_batch_ext_set_output_logits(c->batch, r, true)) {
            return -1;
        }
    }
    return llama_process(c->ctx, LLAMA_PROCESS_TYPE_DECODE, c->batch) == 0 ? 0 : -1;
}

// The two most likely tokens of a logit row, with log-softmax values.
static void top2_of(const struct mtp_core * c, const float * logits, int32_t ids[2], float lps[2]) {
    const int n = c->n_vocab;
    float mx = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (logits[i] > mx) {
            mx = logits[i];
        }
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += exp((double) logits[i] - mx);
    }
    const float lse = (float) ((double) mx + log(sum));

    ids[0] = ids[1] = -1;
    lps[0] = lps[1] = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (logits[i] > lps[0]) {
            ids[1] = ids[0];
            lps[1] = lps[0];
            ids[0] = (int32_t) i;
            lps[0] = logits[i];
        } else if (logits[i] > lps[1]) {
            ids[1] = (int32_t) i;
            lps[1] = logits[i];
        }
    }
    lps[0] -= lse;
    lps[1] -= lse;
}

int mtp_core_decode(mtp_core * c, int seq, int pos, const int32_t * tokens, int n, int logits_from,
                    int32_t * out_ids, float * out_lps, char * err, int err_len) {
    if (n <= 0 || logits_from < 0 || logits_from >= n) {
        return fail(err, err_len, "decode needs 1..N tokens and a logits_from below N (n=%d, logits_from=%d)", n, logits_from);
    }
    if (pos < 0 || pos + n > c->n_ctx_seq) {
        return fail(err, err_len, "positions %d..%d do not fit in the %d-token context", pos, pos + n - 1, c->n_ctx_seq);
    }

    // One ubatch at a time; only the ubatch that reaches logits_from pays for output.
    int out = 0;
    for (int i = 0; i < n; i += c->n_ubatch) {
        const int len = (n - i < c->n_ubatch) ? n - i : c->n_ubatch;
        int lfrom = logits_from - i;
        if (lfrom < 0) {
            lfrom = 0;
        }
        if (lfrom >= len) {
            lfrom = INT_MAX;
        }
        if (decode(c, seq, tokens + i, len, pos + i, lfrom) != 0) {
            return fail(err, err_len, "llama_process failed at position %d (%d tokens)", pos + i, len);
        }
        for (int j = (lfrom == INT_MAX) ? len : lfrom; j < len; j++) {
            const float * logits = llama_get_logits_ith(c->ctx, j);
            if (logits == NULL) {
                return fail(err, err_len, "no logits for position %d", pos + i + j);
            }
            top2_of(c, logits, &out_ids[2 * out], &out_lps[2 * out]);
            out++;
        }
    }
    return out;
}
