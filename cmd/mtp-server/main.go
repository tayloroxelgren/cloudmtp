// Command mtp-server is the CloudMTP orchestrator: the draft client's endpoint
// in front of mtp-checker. It performs no inference.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"net/url"
	"os"

	"github.com/tayloroxelgren/cloudmtp/internal/orchestrator"
)

func main() {
	listen := flag.String("listen", "127.0.0.1:8080", "address to serve on")
	checker := flag.String("checker", "http://127.0.0.1:8098", "address of mtp-checker")
	flag.Parse()
	if u, err := url.Parse(*checker); err != nil || u.Scheme == "" || u.Host == "" {
		slog.Error("want -checker http://host:port", "got", *checker)
		os.Exit(2)
	}

	slog.Info("listening", "addr", *listen, "checker", *checker)
	err := http.ListenAndServe(*listen, orchestrator.NewHandler(*checker))
	slog.Error("server stopped", "err", err)
	os.Exit(1)
}
