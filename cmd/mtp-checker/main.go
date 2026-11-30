// Command mtp-checker is the checker side of CloudMTP. It runs on the checker
// machine next to llama-server, loads the target model through that build's
// libllama, and answers verification requests over HTTP in the same JSON the
// orchestrator uses.
//
// Build it with `make bin/mtp-checker`, which supplies the llama.cpp headers and
// the linker flags for the llama.cpp build on that machine.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/tayloroxelgren/cloudmtp/internal/checker"
)

func main() {
	var (
		listen      = flag.String("listen", "127.0.0.1:8098", "address to serve on")
		model       = flag.String("model", "", "checker model (.gguf)")
		ctxLen      = flag.Int("ctx", 65536, "tokens the KV cache holds")
		kvType      = flag.String("kv", "q8_0", "KV cache type: f16, q8_0, q4_0, ...")
		maxSessions = flag.Int("max-sessions", 4, "sessions kept in the KV cache; the least recently used is evicted")
		maxDrafts   = flag.Int("max-drafts", 16, "most drafts a request may carry")
		threads     = flag.Int("threads", 4, "CPU threads")
		backendDir  = flag.String("backend-dir", "", "directory with llama.cpp's backend libraries (libggml-cpu-*.so); default: the executable's directory")
	)
	flag.Parse()
	if *model == "" {
		flag.Usage()
		os.Exit(2)
	}

	started := time.Now()
	core, err := checker.NewLlamaCore(*model, *ctxLen, *maxSessions, *threads, *kvType, *backendDir)
	if err != nil {
		slog.Error("cannot load the model", "err", err)
		os.Exit(1)
	}
	defer core.Close()
	slog.Info("checker ready", "model", *model, "ctx", core.CtxLen(), "kv", *kvType,
		"max_sessions", *maxSessions, "load_ms", time.Since(started).Milliseconds())

	srv := &http.Server{
		Addr:              *listen,
		Handler:           checker.NewHandler(checker.NewService(core, *maxSessions, *maxDrafts)),
		ReadHeaderTimeout: 10 * time.Second,
	}
	slog.Info("listening", "addr", *listen)
	if err := srv.ListenAndServe(); err != nil {
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
