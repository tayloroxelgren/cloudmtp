// Command mtp-server is the CloudMTP orchestrator: the draft client's endpoint
// in front of mtp-checker. It performs no inference.
package main

import (
	"flag"
	"log/slog"
	"net/http"
	"os"

	"github.com/tayloroxelgren/cloudmtp/internal/orchestrator"
)

func main() {
	listen := flag.String("listen", ":8080", "address to serve on; the default takes requests from other machines")
	checker := flag.String("checker", "http://127.0.0.1:8098", "address of mtp-checker")
	flag.Parse()
	handler, err := orchestrator.NewHandler(*checker)
	if err != nil {
		slog.Error("bad -checker", "err", err)
		os.Exit(2)
	}

	slog.Info("listening", "addr", *listen, "checker", *checker)
	err = http.ListenAndServe(*listen, handler)
	slog.Error("server stopped", "err", err)
	os.Exit(1)
}
