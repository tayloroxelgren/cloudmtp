// Command mtp-server is the CloudMTP orchestrator. It performs no inference: it
// takes a draft client's request, has the checker verify it, and returns what the
// round produced. It also serves the status and health endpoints a client polls.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"
	"time"

	"github.com/tayloroxelgren/cloudmtp/internal/orchestrator"
)

func main() {
	var (
		listen    = flag.String("listen", "127.0.0.1:8080", "address to serve on")
		checkerAt = flag.String("checker", "http://127.0.0.1:8098", "address of the checker adapter (mtp-checker)")
		maxDrafts = flag.Int("max-drafts", 16, "most drafts a request may carry")
	)
	flag.Parse()

	checker, err := orchestrator.NewHTTPChecker(*checkerAt)
	if err != nil {
		slog.Error("bad checker address", "err", err)
		os.Exit(2)
	}
	srv := &http.Server{
		Addr:              *listen,
		Handler:           orchestrator.NewHandler(orchestrator.NewService(checker, *maxDrafts)),
		ReadHeaderTimeout: 10 * time.Second,
	}
	slog.Info("listening", "addr", *listen, "checker", *checkerAt)
	if err := srv.ListenAndServe(); err != nil {
		slog.Error("server stopped", "err", err)
		os.Exit(1)
	}
}
