package orchestrator

import (
	"encoding/json"
	"errors"
	"net/http"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// NewHandler serves the orchestrator over HTTP.
//
//	POST /verify             protocol.AgentRequest -> protocol.RoundResponse
//	GET  /status?session=s   []protocol.Status, for polling
//	GET  /health             {"ok":true,"sessions":1,"checker":"ok"}
//
// Errors are {"error":"..."} with 400 for a malformed request and 502 when the
// checker could not be reached, refused the round or answered inconsistently.
func NewHandler(svc *Service) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("POST /verify", func(w http.ResponseWriter, r *http.Request) {
		var req protocol.AgentRequest
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		round, err := svc.Verify(r.Context(), &req)
		if err != nil {
			code := http.StatusInternalServerError
			if errors.Is(err, ErrInvalid) {
				code = http.StatusBadRequest
			} else if errors.Is(err, ErrChecker) {
				code = http.StatusBadGateway
			}
			writeError(w, code, err.Error())
			return
		}
		writeJSON(w, http.StatusOK, round)
	})

	mux.HandleFunc("GET /status", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, svc.Status(r.URL.Query().Get("session")))
	})

	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		body := map[string]any{"ok": true, "sessions": len(svc.Status(""))}
		if err := svc.CheckerUp(r.Context()); err != nil {
			body["checker"] = err.Error()
		} else {
			body["checker"] = "ok"
		}
		writeJSON(w, http.StatusOK, body)
	})

	return mux
}

func writeError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
