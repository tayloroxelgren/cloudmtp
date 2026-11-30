# CloudMTP Roadmap

## Models

| Role | Model | Quantization |
|---|---|---|
| Drafter (local) | [unsloth/gemma-4-E2B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/tree/main) | Q4_K_M |
| Decoder / checker (MTP server) | [unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF/tree/main) | Q4_K_M |

## Stack

Two custom Go programs, standard library only (`net/http`, `encoding/json`, `log/slog`, `testing`). Everything else is stock llama.cpp; the one exception is how the checker exposes batched logits, which llama-server does not offer (see Inference and Phase 1):

- **`mtp-server` (orchestrator)** — Go. Owns all MTP logic: receives candidate batches from the agent, calls the checker, applies the acceptance policy, decides what the agent does next. Performs no inference itself.
- **`mtp-agent` (draft client)** — Go, runs on the local machine next to the e2b llama-server. Owns the conversation context and chat template, drafts candidates, relays decisions, and runs the local benchmarks.
- **Transport** — plain HTTP request/response per round (`POST /verify` with JSON). The protocol is lock-step — the agent can't draft until it gets the decision — so request/response semantics fit exactly, and every round is curl-debuggable. Persistent JSON-lines over `net.Conn` is the stdlib upgrade path if per-request overhead ever shows up (it won't — model compute dominates by orders of magnitude).
- **Inference** — llama.cpp on both machines. Drafting only needs normal generation, so the draft worker is stock `llama-server`. The checker must return logits for every position of a candidate batch in one pass, which stock `llama-server` does not do (`echo=true` is accepted and ignored; `logprobs` covers generated tokens only — checked on b12887). Open decision: a small dedicated checker binary on top of `libllama`, or a patched `llama-server`. Do *not* enable `-md`/server-side speculation on the checker — that path currently returns placeholder logprobs (llama.cpp issue #27972).

```
mtp-agent ──HTTP/JSON── mtp-server ──HTTP/JSON── checker (e4b)
     │
     └─HTTP/JSON── llama-server (e2b, drafter)
```

Zero third-party Go dependencies: the module builds offline, and both binaries cross-compile with `GOOS=linux GOARCH=amd64 go build`.

## Phase 1 — Foundations

- **Orchestration server:** build `mtp-server` in Go with basic responses; the speculative decoding level (K) and other settings are configured ahead of time, not tuned at runtime.
- **Automated benchmarking:** build a way to run automated LLM benchmarks and gather performance data. Runs on the draft device (the local machine hosting e2b).
- **Verifier plumbing:** get the checker's distribution for every position of a candidate batch in one pass. **Stock `llama-server` can't** (`echo=true` + `logprobs` returns generated tokens only). **Works through `libllama`**: one batched decode with logits on every position returns all K+1 distributions (token ids + log-probs), checked against llama-server's own output by [tools/verify-probe](tools/verify-probe/README.md). Measured there on the i7-7700T: 120–140 ms for the first token plus 30–45 ms per extra position, almost independent of context length. A 4-draft round therefore costs ~250–320 ms of checker time, which plain decoding needs for just over 2 tokens. Still open: how the checker exposes it (dedicated binary vs. patched `llama-server`), and that batched decoding is not bit-identical to sequential at near-ties.

## Phase 2 — Speculative logic (offline)

- **Acceptance logic in the orchestration server:** compare proposed tokens against verifier output, keep the good tokens, discard the unused ones.
  - Unit tests covering the acceptance logic.
  - Not yet connected to actual model outputs — pure logic on fixtures.
- **Baseline benchmarks:** run base benchmarks and gather performance data on the models over a small benchmark set. Start with e2b draft speed and e2b→e4b per-position agreement: a 4-draft round must accept at least 2 drafts just to cover the checker's time (see Phase 1), so these two numbers decide whether a round beats plain decoding.
- **Transport smoke tests:** send tokens back and forth to the llama.cpp instances without wiring up the full flow.

## Phase 3 — Integration

- Connect the orchestration server to the models running in llama.cpp (draft + checker).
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
