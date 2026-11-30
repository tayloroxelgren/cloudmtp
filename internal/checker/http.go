package checker

import (
	"encoding/json"
	"errors"
	"net/http"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// NewHandler serves the checker adapter over HTTP. It speaks the same JSON as the
// orchestrator, so a verdict can be forwarded unchanged.
//
//	POST /verify  protocol.VerifyRequest  -> protocol.VerifyResponse
//	GET  /health  {"ok":true,"sessions":2,"ctx_len":65536}
//
// Errors are {"error":"..."} with 400 for a malformed request, 409 when the
// session's cache holds fewer tokens than n_past, 413 when the context is full
// and 500 when the model fails.
func NewHandler(svc *Service) http.Handler {
	mux := http.NewServeMux()

	mux.HandleFunc("POST /verify", func(w http.ResponseWriter, r *http.Request) {
		var req protocol.VerifyRequest
		dec := json.NewDecoder(r.Body)
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil {
			writeError(w, http.StatusBadRequest, err.Error())
			return
		}
		resp, err := svc.Verify(&req)
		if err != nil {
			writeServiceError(w, err)
			return
		}
		writeJSON(w, http.StatusOK, resp)
	})

	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]any{
			"ok":       true,
			"sessions": svc.Sessions(),
			"ctx_len":  svc.CtxLen(),
		})
	})

	return mux
}

func writeServiceError(w http.ResponseWriter, err error) {
	code := http.StatusInternalServerError
	switch {
	case errors.Is(err, ErrInvalid):
		code = http.StatusBadRequest
	case errors.Is(err, ErrOutOfSync):
		code = http.StatusConflict
	case errors.Is(err, ErrContextFull):
		code = http.StatusRequestEntityTooLarge
	}
	writeError(w, code, err.Error())
}

func writeError(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}
