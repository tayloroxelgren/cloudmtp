# CloudMTP Roadmap

## Models

| Role | Model | Quantization |
|---|---|---|
| Drafter (local) | [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main) | Q4_K_M |
| Decoder / checker (MTP server) | [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main) | Q4_K_M, KV cache `q8_0` |

## Stack

Three Go programs, standard library only (`net/http`, `encoding/json`, `log/slog`, `testing`). The checker also links the llama.cpp build through a small cgo core:

- **`mtp-server` (orchestrator)** — Go. Owns all MTP logic: receives candidate batches from the agent, calls the checker, applies the acceptance policy, decides what the agent does next. Performs no inference itself.
- **`mtp-agent` (draft client)** — Go, runs on the local machine next to the e2b llama-server. Owns the conversation context and chat template, drafts candidates, relays decisions, and runs the local benchmarks.
- **`mtp-checker`** — Go, runs on the server machine next to llama-server and links the build's `libllama.so`. Holds e4b and one KV cache per session; verifies a candidate batch in one pass and answers over HTTP, in the same JSON the orchestrator serves. Protocol in the [README](README.md#the-checker-adapter-mtp-checker).
- **Transport** — plain HTTP request/response per round with JSON, on both hops. The protocol is lock-step — the agent can't draft until it gets the decision — so request/response semantics fit exactly, and every round is curl-debuggable. The draft client's requests and the checker's answers share one contract (`internal/protocol`), so the orchestrator passes a verdict through.
- **Inference** — llama.cpp on both machines. Drafting only needs normal generation, so the draft worker is stock `llama-server`. Stock `llama-server` cannot return logits for every position of a candidate batch (`echo=true` is accepted and ignored; `logprobs` covers generated tokens only — checked on b12887), which is why the checker is its own binary. Do *not* enable `-md`/server-side speculation on the checker — that path currently returns placeholder logprobs (llama.cpp issue #27972).

```
mtp-agent ──HTTP/JSON── mtp-server ──HTTP/JSON── mtp-checker (e4b)
     │
     └─HTTP/JSON── llama-server (e2b, drafter)
```

Zero third-party dependencies: the Go module builds offline and `mtp-server` and `mtp-agent` cross-compile with `GOOS=linux GOARCH=amd64 go build`. `mtp-checker` is compiled on the checker machine, where it needs `gcc` and the llama.cpp headers for the build's release tag (`make` fetches them).

## Phase 1 — Foundations

- **Orchestration server:** ~~build `mtp-server` in Go with basic responses~~ — built. `cmd/mtp-server` serves `POST /verify`, `GET /status` and `GET /health`. It forwards rounds to `mtp-checker`, which owns each session's state; K is capped by the checker's `-max-drafts` (default 4) at startup, not tuned at runtime.
- **Automated benchmarking:** build a way to run automated LLM benchmarks and gather performance data. Runs on the draft device (the local machine hosting e2b).
- **Verifier plumbing:** get the checker's distribution for every position of a candidate batch in one pass. **Stock `llama-server` can't** (`echo=true` + `logprobs` returns generated tokens only). **Works through `libllama`**: one batched decode with logits on every position returns all K+1 distributions (token ids + log-probs), checked against llama-server's own output by [tools/verify-probe](tools/verify-probe/README.md). Measured there on the i7-7700T: 120–140 ms for the first token plus 30–45 ms per extra position, almost independent of context length. A 4-draft round therefore costs ~250–320 ms of checker time, which plain decoding needs for just over 2 tokens. Exposed to the orchestrator by `mtp-checker` (below). Caveat: batched decoding is not bit-identical to sequential at near-ties, and which close candidate wins can depend on the shape of the batch.
- **Checker binary:** ~~build `mtp-checker` per the README outline~~ — built (`cmd/mtp-checker`, `internal/checker`, `internal/llamacore`): sessions with least-recently-used eviction, a `q8_0` KV cache and a 64k context by default. It maps the model file without repacking the weights, so next to a llama-server run with `--no-repack` there is one copy of e4b in RAM. `make test` runs it on a scripted model, `make integration` on the real one (rounds over the cache, rejected drafts, eviction, prompts longer than a ubatch).

## Phase 2 — Speculative logic (offline)

- **Acceptance logic in the orchestration server:** ~~compare proposed tokens against verifier output, keep the good tokens, discard the unused ones~~ — built. `mtp-checker` applies strict greedy, judging each draft against the most likely token after the previous one; the verdict's `emitted` is the accepted drafts plus the correction or bonus. Unit-tested on a scripted model and on the real one.
- **Baseline benchmarks:** run base benchmarks and gather performance data on the models over a small benchmark set. Start with e2b draft speed and e2b→e4b per-position agreement: a 4-draft round must accept at least 2 drafts just to cover the checker's time (see Phase 1), so these two numbers decide whether a round beats plain decoding. e2b does not run on the checker dev machine, so measure on the draft machine: the checker exports its greedy continuations (`make greedy` in `tools/verify-probe`), the draft machine drafts from the same contexts, and the two are compared position by position.
- **Transport smoke tests:** ~~send tokens back and forth to the llama.cpp instances without wiring up the full flow~~ — `make smoke` starts `mtp-checker` and `mtp-server` on the real model, plays a few rounds with curl and polls `/status` and `/health`.

## Phase 3 — Integration

- Connect the orchestration server to the models. Orchestrator to `mtp-checker` is done (`make smoke`); the draft worker — `mtp-agent` and the e2b llama-server — against the orchestrator is not.
- Benchmark the models' end-to-end performance.

## Phase 4 — Performance tuning

- Adjust variables: draft length K, sampling settings, network cadence.
- **Performance tuning:** profile the end-to-end round (draft / network / verify breakdown), tune llama-server flags on both machines (threads, `-fa`, batch/ubatch sizes, KV cache quantization), and tune the orchestrator's HTTP handling against the key metric.

## Phase 5 — Multi-user support (optional)

- Multiple agents connected to one orchestrator concurrently: per-session context state, isolation between rounds.
- Scheduling multiple draft sessions against the single checker worker.
- Test other model pairings.

## Backlog (post-Phase 5)

- Pipeline parallelism.
- DSD-style adaptive verification: strict checks for key tokens, τ-relaxed acceptance for low-impact tokens (+15–20% over strict).
- Robustness: connection recovery, KV cache invalidation, long-context (64k) behavior.
