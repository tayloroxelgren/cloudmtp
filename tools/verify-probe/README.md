# verify-probe — Phase 1 verifier plumbing check

Answers the Phase 1 question *can the checker return its next-token distribution
for every position of a candidate batch in one pass?* on real hardware, and
measures what that pass costs.

The roadmap used to say stock `llama-server` does this via `echo=true` +
`logprobs`. It does not (checked on llama.cpp b12887): `echo` is accepted and
ignored on `/v1/completions` and `/completions`, and `logprobs`/`n_probs` only
cover *generated* tokens. Over HTTP the only way to score each candidate is a
separate decode step, so there is no batching gain. This tool links the stock
`libllama.so` of an existing build and requests logits on every position instead.

It is a test harness, not a proposed production component.

## What it does

Reads a context and candidate token ids on stdin (one line each) and, in the
default mode:

1. prefills the context (logits only for its last token), giving distribution 0, `P(. | ctx)`;
2. decodes **all candidates in one batch with logits on every position**, giving
   distribution j = `P(. | ctx, c_1..c_j)` for j = 1..K;
3. reports the top-8 of each (token id and log-probability), walks the greedy
   acceptance rule over them, then rolls the KV cache back;
4. times one batched pass against K sequential decode steps for K = 1..32.

Distribution j decides candidate c_{j+1}; distribution K is the bonus prediction.

`selfcheck` mode tests losslessness: it generates 16 tokens one decode at a
time, feeds them back as one batch (expecting all accepted and the 17th token as
bonus), then corrupts draft #4 and expects it rejected at index 3 with the true
greedy token as correction.

`export` mode writes the checker's greedy continuation (`--n` tokens, default
256). A machine that cannot run the checker can draft from the same contexts and
compare position by position to measure draft/checker agreement.

`--kv TYPE` selects the KV cache type (`f16`, the default, or `q8_0`, `q4_0`, …).

## Build and run

```sh
make                      # BUILD=… TAG=… to point at another llama.cpp build
# a llama-server serving the model, for /tokenize and the cross-check:
llama-server -m <model.gguf> --port 8099 -c 4096 -np 1 -t 4 --cache-ram 0
make results              # every prompt, both modes, JSON into results/
make results KV=q8_0 OUT=results-q8_0   # with a q8_0 KV cache (server needs -ctk q8_0 -ctv q8_0)
make greedy               # greedy continuations into results/
```

`make` fetches the public headers for `TAG` with `../fetch-llama-headers.sh`
and compiles against `BUILD`'s `libllama.so`. `TAG` must be the release `BUILD`
came from (`llama-server --version`), or the struct layouts may not match. Single
runs:

```sh
./run_probe.py --prompt-file prompts/medium.txt
./run_probe.py --prompt-file prompts/medium.txt --mode selfcheck
./run_probe.py --prompt-file prompts/long.txt --no-cross-check --raw /tmp/long.json
./run_probe.py --prompt-file prompts/long.txt --kv q8_0 --mode export --raw /tmp/long.greedy.json
```

The driver is standard-library Python. With the cross-check on (default) the
candidates are llama-server's own greedy continuation, so the probe's
distributions can be compared with what the server reported for the same tokens.

The context is prefill-only in this harness; a real round would decode the last
committed token together with the drafts (K+1 tokens).

## Results

Measured 2026-11-30 with the defaults (`BUILD` = llama.cpp b12887, CPU backend,
`TAG` = b12887).

- CPU: Intel Core i7-7700T (4 cores / 8 threads), AVX2; 15 GiB RAM; no GPU
- OS: Debian 13, Linux 6.12; model: `gemma-4-E4B-it-Q4_K_M.gguf`
- Probe: 4 threads, 4096 context, default batch (2048) and ubatch (512), weight
  repacking enabled (llama.cpp default)
- Each figure is the mean of 4 runs after 1 warm-up, in one process

### It agrees with llama-server

Greedy, 4 drafts plus the bonus prediction, same prompt:

| Prompt | Context tokens | Prefill | Same token at all 5 positions | Max \|logprob diff\| vs llama-server |
|---|---|---|---|---|
| short | 10 | 0.3 s (32 tok/s) | yes | 0.038 |
| medium | 501 | 8.6 s (58 tok/s) | yes | 0.047 |
| long | 2228 | 38.7 s (58 tok/s) | yes | 0.051 |

### One batched pass vs K sequential steps

| Drafts K | short (10 tok) | medium (501 tok) | long (2228 tok) |
|---|---|---|---|
| 1 | 120 ms (1.0×) | 124 ms (1.0×) | 138 ms (1.0×) |
| 2 | 173 ms (1.4×) | 181 ms (1.4×) | 193 ms (1.4×) |
| 4 | 214 ms (2.3×) | 243 ms (2.0×) | 273 ms (2.0×) |
| 8 | 408 ms (2.4×) | 432 ms (2.3×) | 480 ms (2.3×) |
| 16 | 576 ms (3.3×) | 627 ms (3.1×) | 714 ms (3.1×) |
| 32 | 1091 ms (3.5×) | 1230 ms (3.2×) | 1391 ms (3.2×) |

Speedup is sequential time divided by batched time. Raw numbers, including the
same sweep with logits only on the last position, are in `results/`.

- A decode step costs 120–138 ms (7–8 tok/s).
- Each extra position in the batch costs 30–45 ms, of which 15–21 ms is the
  transformer layers and the rest the output projection over the 262k vocabulary.
- Context length barely matters: going from 10 to 2228 tokens adds 12–28 %.

### Losslessness self-check

| Prompt | Drafts accepted (of 15) | Bonus = sequential 17th token | Max \|logprob diff\| batched vs sequential | Position deciding a different token | Corrupted draft #4 |
|---|---|---|---|---|---|
| short | 15 | yes | 0.091 | none | rejected, correction right, prefix intact |
| medium | 14 | no | 0.052 | #16 (the bonus) | rejected, correction right, prefix intact |
| long | 14 | yes | 0.086 | #9 | rejected, correction right, prefix intact |

Batched and sequential decoding are close but not bit-identical. Where the top
two candidates are within ~0.1 logprob the order can flip:

- medium, position 16: sequential `" spanning"` at −1.022 (runner-up −1.077); batched `" over"` at −1.042 (runner-up −1.066)
- long, position 9: sequential `"This"` at −0.655 (runner-up −0.749); batched `"The"` at −0.699 (runner-up −0.705)

Both flips recurred at the same positions in an independent run the same day.
The output of strict greedy verification is therefore the checker's greedy output
*under batched arithmetic*, the same property llama.cpp's own speculative
decoding has.

## What this means for CloudMTP

- The plumbing works: one call returns all K+1 distributions with token ids.
- A real round processes K+1 tokens, so 4 drafts cost roughly 250–320 ms of
  checker time. Plain decoding produces just over 2 tokens in that time, so a
  round needs at least 2 of its 4 drafts accepted to cover the checker alone,
  before draft and network time.
- Batching removes about two-thirds of a decode step's cost per position on this
  CPU, not all of it. The README's compute-bound framing holds only partly here.

## Caveats

- One machine, one model, one quantization. An earlier run the same day, with
  more of the desktop's usual processes running, was up to about 20 % slower (a
  single step took 142–150 ms). Treat the figures as ±20 %.
- The probe does not exercise the draft model, the network, or the Go server.
- A `q8_0` KV cache, the type the checker will use, runs fine, but it changes
  output: in one 256-token export per prompt it produced the same greedy tokens as
  `f16` only up to token 26–30, then a different continuation. Whether that costs
  quality is unmeasured; a perplexity run with and without it would tell.
- The two near-tie flips are consistent with, but not proven to be caused by, the
  repacked weight kernels; `--no-repack` was not tested.

## Files

| File | Purpose |
|---|---|
| `mtp-verify-probe.c` | the probe |
| `run_probe.py` | driver: tokenizes via llama-server, runs the probe, prints tables, cross-checks |
| `Makefile` | build against an existing llama.cpp build |
| `../fetch-llama-headers.sh` | download the public headers for a llama.cpp release tag |
| `prompts/` | the three prompts of the baseline benchmark methodology |
| `results/` | JSON from the run above |
