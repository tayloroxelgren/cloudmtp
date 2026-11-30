// Package protocol is the JSON contract shared by the draft client, the
// orchestrator and the checker. The orchestrator forwards a Request to the
// checker as is and returns its Verdict unchanged.
package protocol

import (
	"encoding/json"
	"net/http"
)

// Request is one round. The checker remembers each session's context, so a
// request carries only what is new: Committed is the whole context for a new
// session (or one the checker answered 409 for), new text such as a user turn
// later, and empty otherwise. Drafts are the candidates to verify.
type Request struct {
	Session   string  `json:"session"`
	Committed []int32 `json:"committed,omitempty"`
	Drafts    []int32 `json:"drafts,omitempty"`
}

// Verdict is the checker's answer under strict greedy acceptance. Emitted is
// the accepted prefix of the drafts followed by the checker's own next token:
// the correction of the first rejected draft, or a bonus token when every
// draft (possibly none) was accepted. The client appends Emitted to its
// context. NPast is the number of tokens in the checker's cache; the last
// emitted token is not among them yet.
type Verdict struct {
	Session   string  `json:"session"`
	Accepted  int     `json:"accepted"`
	Emitted   []int32 `json:"emitted"`
	NPast     int     `json:"n_past"`
	CheckerMS float64 `json:"checker_ms"`
}

// Status is the orchestrator's record of one session, for polling.
type Status struct {
	Session       string   `json:"session"`
	Rounds        int      `json:"rounds"`
	TokensEmitted int      `json:"tokens_emitted"`
	Last          *Verdict `json:"last"`
}

// WriteJSON writes v as the response body with status code.
func WriteJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	_ = json.NewEncoder(w).Encode(v)
}

// WriteError writes {"error": msg} with status code.
func WriteError(w http.ResponseWriter, code int, msg string) {
	WriteJSON(w, code, map[string]string{"error": msg})
}
