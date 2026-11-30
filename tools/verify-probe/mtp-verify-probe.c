// mtp-verify-probe.c — CloudMTP Phase 1 "verifier plumbing" probe.
//
// Answers, for a context + candidate token batch, the question the MTP server
// needs from the checker:
//
//     for every j in 0..K:  top-k of P_target(. | ctx, c_1..c_j)
//
// Distribution j decides candidate c_{j+1} (1-based); distribution K is the
// "bonus" prediction. All K+1 distributions come out of ONE batched decode,
// which is what stock llama-server b12887 cannot do over HTTP (its `echo`
// parameter is accepted but ignored, and `n_probs` only covers generated tokens).
//
// This is a test harness, not a proposal to replace llama-server: it links the
// stock libllama.so from the existing build and nothing else.
//
// Usage: mtp-verify-probe <model.gguf> [verify|selfcheck|export] [--kv TYPE] [--n N]
//   verify (default): distributions for the candidates + timing sweep
//   selfcheck:        batched vs sequential greedy, corrupted-draft rejection
//   export:           --n (default 256) greedy continuation tokens as JSON
//   --kv TYPE:        KV cache type for K and V (f16, q8_0, q4_0, ...; default f16)
//
// stdin:  line 1: context token ids (space separated)
//         line 2: candidate token ids
// stdout: JSON (single line)
//
// Build: make BUILD=/path/to/llama-b12887 TAG=b12887   (see README.md)

#include "llama.h"

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TOPK     8
#define MAX_TOK  8192
#define NSELF    16   // self-check: 16 drafts + 1 bonus

typedef struct { llama_token id; float lp; } ent;

static struct llama_context *  g_ctx;
static struct llama_batch_ext * g_batch;
static int                     g_n_vocab;
static float *                 g_scratch;   // n_vocab floats, for top-k selection

static void die(const char * msg) {
    fprintf(stderr, "mtp-verify-probe: %s\n", msg);
    exit(1);
}

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void quiet(enum ggml_log_level level, const char * text, void * user) {
    (void) level; (void) text; (void) user;
}

// read one line of whitespace-separated ints; returns count
static int read_ids(llama_token * out, int max) {
    int n = 0;
    int c;
    while ((c = getchar()) != EOF && c != '\n') {
        if (isspace(c)) continue;
        ungetc(c, stdin);
        long v;
        if (scanf("%ld", &v) != 1) die("bad token id on stdin");
        if (n >= max) die("too many tokens");
        out[n++] = (llama_token) v;
    }
    return n;
}

// top-k of a logit row, as (id, log-softmax value)
static void topk_of(const float * logits, int k, ent * out) {
    const int n = g_n_vocab;
    float mx = -INFINITY;
    for (int i = 0; i < n; i++) {
        if (logits[i] > mx) mx = logits[i];
    }
    double sum = 0.0;
    for (int i = 0; i < n; i++) {
        sum += exp((double) logits[i] - mx);
    }
    const float lse = (float) ((double) mx + log(sum));

    memcpy(g_scratch, logits, (size_t) n * sizeof(float));
    for (int j = 0; j < k; j++) {
        int   best = -1;
        float bv   = -INFINITY;
        for (int i = 0; i < n; i++) {
            if (g_scratch[i] > bv) { bv = g_scratch[i]; best = i; }
        }
        g_scratch[best] = -INFINITY;
        out[j].id = (llama_token) best;
        out[j].lp = bv - lse;
    }
}

// decode toks[0..n) at positions pos0.. as sequence 0; logits are requested for
// batch indices >= lfrom (use INT_MAX for none). Returns ms spent in
// llama_process + synchronize. After the call, llama_get_logits_ith(ctx, i) is
// valid for every requested index i of THIS batch.
static double decode(const llama_token * toks, int n, llama_pos pos0, int lfrom) {
    llama_batch_ext_clear(g_batch);
    for (int i = 0; i < n; i++) {
        int32_t r = llama_batch_ext_add_token(g_batch, 0, toks[i]);
        if (r < 0) die("llama_batch_ext_add_token failed");
        llama_pos p = pos0 + i;
        if (!llama_batch_ext_set_pos(g_batch, r, &p)) die("llama_batch_ext_set_pos failed");
        if (i >= lfrom && !llama_batch_ext_set_output_logits(g_batch, r, true)) {
            die("llama_batch_ext_set_output_logits failed");
        }
    }
    const double t0 = now_ms();
    if (llama_process(g_ctx, LLAMA_PROCESS_TYPE_DECODE, g_batch) != 0) die("llama_process failed");
    llama_synchronize(g_ctx);
    return now_ms() - t0;
}

// drop everything the sequence holds at positions >= from
static void rollback(llama_pos from) {
    llama_memory_t mem = llama_get_memory(g_ctx);
    if (!llama_memory_seq_rm(mem, 0, from, -1)) die("llama_memory_seq_rm failed");
}

// out[0] must already be decided by the caller. Decodes out[0..n-2], one token
// per step, filling out[1..n-1]. lp[i] / lp2[i] = top-1 and top-2 log-probability
// of the sequential distribution that decided out[i] (lp[0], lp2[0] are the caller's).
static void greedy_seq(llama_pos pos0, int n, llama_token * out, float * lp, float * lp2) {
    ent e[TOPK];
    for (int i = 0; i + 1 < n; i++) {
        decode(&out[i], 1, pos0 + i, 0);
        topk_of(llama_get_logits_ith(g_ctx, 0), TOPK, e);
        out[i + 1] = e[0].id;
        if (lp)  lp[i + 1]  = e[0].lp;
        if (lp2) lp2[i + 1] = e[1].lp;
    }
}

static void print_top(const ent * e, int k) {
    putchar('[');
    for (int j = 0; j < k; j++) {
        printf("%s{\"id\":%d,\"lp\":%.5f}", j ? "," : "", e[j].id, e[j].lp);
    }
    putchar(']');
}

// KV cache type by llama.cpp's name for it
static enum ggml_type kv_type(const char * s) {
    if (!strcmp(s, "f32"))   return GGML_TYPE_F32;
    if (!strcmp(s, "f16"))   return GGML_TYPE_F16;
    if (!strcmp(s, "bf16"))  return GGML_TYPE_BF16;
    if (!strcmp(s, "q8_0"))  return GGML_TYPE_Q8_0;
    if (!strcmp(s, "q4_0"))  return GGML_TYPE_Q4_0;
    if (!strcmp(s, "q4_1"))  return GGML_TYPE_Q4_1;
    if (!strcmp(s, "q5_0"))  return GGML_TYPE_Q5_0;
    if (!strcmp(s, "q5_1"))  return GGML_TYPE_Q5_1;
    if (!strcmp(s, "iq4_nl")) return GGML_TYPE_IQ4_NL;
    die("unknown --kv type (f16, q8_0, q4_0, q4_1, q5_0, q5_1, iq4_nl, f32, bf16)");
    return GGML_TYPE_F16;
}

int main(int argc, char ** argv) {
    if (argc < 2) die("usage: mtp-verify-probe <model.gguf> [verify|selfcheck|export] [--kv TYPE] [--n N]");
    const char * mode    = "verify";
    const char * kv_name = NULL;
    int n_export = 256;
    for (int i = 2; i < argc; i++) {
        if (!strcmp(argv[i], "--kv") && i + 1 < argc) {
            kv_name = argv[++i];
        } else if (!strcmp(argv[i], "--n") && i + 1 < argc) {
            n_export = atoi(argv[++i]);
        } else if (!strcmp(argv[i], "verify") || !strcmp(argv[i], "selfcheck") || !strcmp(argv[i], "export")) {
            mode = argv[i];
        } else {
            die("unknown argument (usage: mtp-verify-probe <model.gguf> [verify|selfcheck|export] [--kv TYPE] [--n N])");
        }
    }

    if (!getenv("VERBOSE")) llama_log_set(quiet, NULL);
    llama_backend_init();

    struct llama_model_params mp = llama_model_default_params();
    mp.progress_callback = NULL;
    struct llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) die("failed to load model");

    // same shape as the llama-server runs: -c 4096 -t 4, default batch/ubatch
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 4096;
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    if (kv_name) {
        cp.type_k = cp.type_v = kv_type(kv_name);
    }
    const char * kv_type_name = ggml_type_name(cp.type_k);
    const double t_ctx0 = now_ms();
    struct llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("failed to create context");
    g_ctx = ctx;
    const double t_init_ms = now_ms() - t_ctx0;

    const struct llama_vocab * vocab = llama_model_get_vocab(model);
    g_n_vocab = llama_vocab_n_tokens(vocab);
    g_scratch = malloc((size_t) g_n_vocab * sizeof(float));
    g_batch   = llama_batch_ext_init(g_ctx);
    const int ubatch = (int) llama_n_ubatch(g_ctx);
    const int nbatch = (int) llama_n_batch(g_ctx);

    static llama_token ctx_ids[MAX_TOK], cand[MAX_TOK];
    const int n_ctx_t = read_ids(ctx_ids, MAX_TOK);
    const int n_cand  = read_ids(cand, MAX_TOK);
    if (n_ctx_t <= 0 || n_cand <= 0) die("need a context and at least one candidate");

    // ---- 1. prefill the context (logits only for its last token) -------------
    double t_pre = 0;
    int pos = 0, last_n = 0;
    while (pos < n_ctx_t) {
        int n = n_ctx_t - pos;
        if (n > ubatch) n = ubatch;
        const bool last = (pos + n == n_ctx_t);
        t_pre += decode(ctx_ids + pos, n, pos, last ? n - 1 : INT_MAX);
        pos += n;
        last_n = n;
    }
    // distribution 0: P(. | ctx), from the last prompt token's logits
    ent p0[TOPK];
    topk_of(llama_get_logits_ith(g_ctx, last_n - 1), TOPK, p0);

    if (!strcmp(mode, "export")) {
        // ---- greedy continuation, one token per decode ------------------------
        // Lets a machine that cannot run the checker measure how often a draft
        // model agrees with it: draft from the same context and compare.
        if (n_export < 1 || n_export > MAX_TOK) die("--n out of range");
        static llama_token g[MAX_TOK];
        static float lp[MAX_TOK];
        g[0]  = p0[0].id;
        lp[0] = p0[0].lp;
        const double t0 = now_ms();
        greedy_seq(n_ctx_t, n_export, g, lp, NULL);
        const double t_gen = now_ms() - t0;
        printf("{\"mode\":\"export\",\"n_ctx_tokens\":%d,\"kv_type\":\"%s\",\"prefill_ms\":%.1f,\"greedy\":[",
               n_ctx_t, kv_type_name, t_pre);
        for (int i = 0; i < n_export; i++) printf("%s%d", i ? "," : "", g[i]);
        printf("],\"logprobs\":[");
        for (int i = 0; i < n_export; i++) printf("%s%.5f", i ? "," : "", lp[i]);
        printf("],\"decode_ms\":%.1f,\"decode_tokens_per_second\":%.2f}\n",
               t_gen, (n_export - 1) / (t_gen / 1000.0));
        return 0;
    }

    if (!strcmp(mode, "selfcheck")) {
        // ---- reference: greedy stream, one token per decode -------------------
        static llama_token g[NSELF + 1];
        float lp[NSELF + 1], lp2[NSELF + 1];
        g[0]   = p0[0].id;
        lp[0]  = p0[0].lp;
        lp2[0] = p0[1].lp;
        greedy_seq(n_ctx_t, NSELF + 1, g, lp, lp2);
        rollback(n_ctx_t);

        // ---- the first NSELF tokens as one draft batch -----------------------
        // batch index i = distribution after g[0..i]; index i < 15 decides
        // g[i+1] (draft i+1), index 15 decides g[16] (the bonus token).
        decode(g, NSELF, n_ctx_t, 0);
        int n_match = 0, i_mismatch = -1;
        float max_dlp = 0.0f;
        llama_token bonus = -1;
        ent be[NSELF][TOPK];
        for (int i = 0; i < NSELF; i++) {
            topk_of(llama_get_logits_ith(g_ctx, i), TOPK, be[i]);
            if (be[i][0].id == g[i + 1]) n_match++; else i_mismatch = i + 1;
            const float d = fabsf(be[i][0].lp - lp[i + 1]);
            if (d > max_dlp) max_dlp = d;
            if (i == NSELF - 1) bonus = be[i][0].id;
        }
        const int drafts_accepted = n_match - 1;             // indices 0..14
        const int bonus_ok        = (bonus == g[NSELF]);
        rollback(n_ctx_t);

        // ---- corrupt draft #4: must be rejected at index 3, correction g[3] ---
        static llama_token c[NSELF + 1];
        memcpy(c, g, sizeof(g));
        c[3] = (g[3] + 1) % g_n_vocab;
        decode(c, NSELF, n_ctx_t, 0);
        ent e0[TOPK], e1[TOPK], e2[TOPK];
        topk_of(llama_get_logits_ith(g_ctx, 0), TOPK, e0);
        topk_of(llama_get_logits_ith(g_ctx, 1), TOPK, e1);
        topk_of(llama_get_logits_ith(g_ctx, 2), TOPK, e2);
        rollback(n_ctx_t);
        const int prefix_ok = (e0[0].id == g[1]) && (e1[0].id == g[2]);
        const int rejected  = (e2[0].id != c[3]);
        const int corr_ok   = (e2[0].id == g[3]);

        printf("{\"mode\":\"selfcheck\",\"n_ctx_tokens\":%d,\"kv_type\":\"%s\",\"greedy\":[", n_ctx_t, kv_type_name);
        for (int i = 0; i <= NSELF; i++) printf("%s%d", i ? "," : "", g[i]);
        printf("],\"batch\":{\"drafts_accepted\":%d,\"of\":%d,\"bonus\":%d,\"bonus_matches_sequential\":%s,"
               "\"first_mismatch_decides\":%d,\"max_abs_logprob_diff_batched_vs_sequential\":%.6f},\"positions\":[",
               drafts_accepted, NSELF - 1, (int) bonus, bonus_ok ? "true" : "false", i_mismatch, max_dlp);
        for (int i = 0; i < NSELF; i++) {
            printf("%s{\"decides\":%d,\"seq_id\":%d,\"seq_lp\":%.4f,\"seq_top2_lp\":%.4f,"
                   "\"bat_id\":%d,\"bat_lp\":%.4f,\"bat_top2_lp\":%.4f,\"match\":%s}",
                   i ? "," : "", i + 1, g[i + 1], lp[i + 1], lp2[i + 1],
                   be[i][0].id, be[i][0].lp, be[i][1].lp, be[i][0].id == g[i + 1] ? "true" : "false");
        }
        printf("],");
        printf("\"corrupt\":{\"draft4\":%d,\"prefix_still_accepted\":%s,\"rejected\":%s,"
               "\"correction\":%d,\"correction_is_true_greedy\":%s}}\n",
               c[3], prefix_ok ? "true" : "false", rejected ? "true" : "false",
               (int) e2[0].id, corr_ok ? "true" : "false");
        (void) nbatch; (void) t_init_ms; (void) ubatch;
        return 0;
    }

    // ---- 2. the verification pass proper -------------------------------------
    const double t_verify = decode(cand, n_cand, n_ctx_t, 0);

    int accepted = 0, reject_at = -1;
    llama_token correction = -1, bonus = -1;
    // distribution 0 (prefill) decides cand[0]
    if (p0[0].id == cand[0]) {
        accepted++;
    } else {
        reject_at   = 0;
        correction  = p0[0].id;
    }
    printf("{\"n_ctx_tokens\":%d,\"prefill_ms\":%.1f,\"n_cand\":%d,\"verify_ms\":%.1f,\"n_vocab\":%d,\"kv_type\":\"%s\","
           "\"positions\":[{\"decides\":0,\"cand\":%d,\"match\":%s,\"top\":",
           n_ctx_t, t_pre, n_cand, t_verify, g_n_vocab, kv_type_name,
           cand[0], p0[0].id == cand[0] ? "true" : "false");
    print_top(p0, TOPK);
    for (int i = 0; i < n_cand; i++) {
        ent e[TOPK];
        topk_of(llama_get_logits_ith(g_ctx, i), TOPK, e);   // distribution after cand[0..i]
        if (i < n_cand - 1) {
            const bool m = (e[0].id == cand[i + 1]);
            if (m && reject_at < 0) accepted++;
            if (!m && reject_at < 0) { reject_at = i + 1; correction = e[0].id; }
            printf("},{\"decides\":%d,\"cand\":%d,\"match\":%s,\"top\":", i + 1, cand[i + 1], m ? "true" : "false");
        } else {
            if (reject_at < 0) bonus = e[0].id;
            printf("},{\"decides\":\"bonus\",\"match\":null,\"top\":");
        }
        print_top(e, TOPK);
    }
    rollback(n_ctx_t);
    printf("}],\"greedy\":{\"accepted\":%d,\"reject_at\":%d,\"correction\":%d,\"bonus\":%d},",
           accepted, reject_at, (int) correction, (int) bonus);

    // ---- 3. timing sweep: one batched pass vs K sequential decodes -----------
    static llama_token ext[64];
    for (int i = 0; i < 32; i++) ext[i] = cand[i % n_cand];
    const int Ks[] = { 1, 2, 4, 8, 16, 32 };
    const int R = 5;   // first repetition is a warm-up, discarded
    printf("\"timing_ms\":{");
    for (size_t ki = 0; ki < sizeof(Ks) / sizeof(Ks[0]); ki++) {
        const int K = Ks[ki];
        double b = 0, bl = 0, s = 0;
        for (int r = 0; r < R; r++) {
            double t = decode(ext, K, n_ctx_t, 0);        // K positions with logits
            rollback(n_ctx_t);
            if (r) b += t;
            t = decode(ext, K, n_ctx_t, K - 1);           // logits only for the last position
            rollback(n_ctx_t);
            if (r) bl += t;
            double ts = 0;
            for (int i = 0; i < K; i++) ts += decode(ext + i, 1, n_ctx_t + i, 0);   // K sequential steps
            rollback(n_ctx_t);
            if (r) s += ts;
        }
        printf("%s\"%d\":{\"batched\":%.1f,\"batched_last_logit_only\":%.1f,\"sequential\":%.1f}",
               ki ? "," : "", K, b / (R - 1), bl / (R - 1), s / (R - 1));
    }
    printf("},\"reps\":%d,\"n_ubatch\":%d,\"n_batch\":%d,\"ctx_init_ms\":%.1f}\n", R - 1, ubatch, nbatch, t_init_ms);
    return 0;
}
