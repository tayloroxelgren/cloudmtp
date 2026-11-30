//go:build llama

// Command mtp-checker runs on the checker machine next to llama-server: it loads
// the target model through that build's libllama and verifies drafts over HTTP.
// Build it with `make bin/mtp-checker`.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"

	"github.com/tayloroxelgren/cloudmtp/internal/checker"
	"github.com/tayloroxelgren/cloudmtp/internal/llamacore"
)

// backendDir is where ggml finds libggml-cpu-*.so; `make` sets it to the build.
var backendDir string

func main() {
	listen := flag.String("listen", ":8098", "address to serve on; the default takes requests from other machines")
	model := flag.String("model", "", "checker model (.gguf)")
	ctxLen := flag.Int("ctx", 65536, "tokens the KV cache holds, shared by all sessions")
	kv := flag.String("kv", "q8_0", "KV cache type: f16, q8_0, q4_0, ...")
	sessions := flag.Int("max-sessions", 4, "sessions kept in the cache; the least recently used is evicted")
	drafts := flag.Int("max-drafts", 4, "most drafts a request may carry")
	threads := flag.Int("threads", 4, "CPU threads")
	flag.StringVar(&backendDir, "backend-dir", backendDir, "directory with llama.cpp's libggml-cpu-*.so")
	flag.Parse()
	if *model == "" {
		flag.Usage()
		os.Exit(2)
	}

	core, err := llamacore.New(*model, *ctxLen, *sessions, *drafts+1, *threads, *kv, backendDir)
	if err != nil {
		slog.Error("cannot load the model", "err", err)
		os.Exit(1)
	}
	defer core.Close()
	slog.Info("listening", "addr", *listen, "model", *model, "ctx", core.CtxLen(), "kv", *kv)
	err = http.ListenAndServe(*listen, checker.NewHandler(checker.NewService(core, *sessions, *drafts)))
	slog.Error("server stopped", "err", err)
	os.Exit(1)
}
