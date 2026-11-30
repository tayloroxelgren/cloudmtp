// Package protocol defines the JSON contract between the draft client, the
// orchestrator and the checker. The orchestrator speaks it to the draft client
// and the checker adapter speaks it to the orchestrator, so a verdict can be
// passed through unchanged.
package protocol

const (
	// NoToken marks an absent token in a response.
	NoToken int32 = -1
	// RejectNone marks a response in which no draft was rejected.
	RejectNone = -1
	// DecidesNone marks the position that is a bonus prediction rather than a
	// judgement of a draft.
	DecidesNone = -1
)

// VerifyRequest asks the checker to score a batch of draft tokens.
//
// The checker keeps a KV cache per session. NPast is the caller's count of the
// tokens that cache holds. Committed starts with the newest committed token,
// which the cache never holds, followed by any newer committed tokens: the
// prompt on the first request, a new user turn later. Drafts are the candidates.
type VerifyRequest struct {
	Session   string  `json:"session"`
	NPast     int     `json:"n_past"`
	Committed []int32 `json:"committed"`
	Drafts    []int32 `json:"drafts"`
}

// Position is one distribution the checker produced: the one after the token at
// absolute position Pos. Decides is the index of the draft it judges, or
// DecidesNone for a bonus prediction.
type Position struct {
	Pos         int32   `json:"pos"`
	After       int32   `json:"after"`
	Decides     int     `json:"decides"`
	Top1        int32   `json:"top1"`
	Top1Logprob float32 `json:"top1_logprob"`
	Top2        int32   `json:"top2"`
	Top2Logprob float32 `json:"top2_logprob"`
}

// VerifyResponse is the checker's verdict. The accepted drafts are a prefix of
// the request's drafts. When a draft is rejected, RejectAt is its index and
// Correction the checker's token for that position; when every draft is
// accepted, Bonus is the checker's next token. NPast is the number of tokens the
// checker's cache holds afterwards.
type VerifyResponse struct {
	Session    string     `json:"session"`
	Accepted   int        `json:"accepted"`
	RejectAt   int        `json:"reject_at"`
	Correction int32      `json:"correction"`
	Bonus      int32      `json:"bonus"`
	NPast      int        `json:"n_past"`
	Positions  []Position `json:"positions"`
	CheckerMS  float64    `json:"checker_ms"`
}

// AgentRequest is what the draft client sends the orchestrator: the drafts and,
// when the session has nothing committed yet or new text arrived, the newly
// committed tokens. The orchestrator supplies the rest of the checker's request
// from what it remembers about the session.
type AgentRequest struct {
	Session   string  `json:"session"`
	Committed []int32 `json:"committed,omitempty"`
	Drafts    []int32 `json:"drafts"`
}

// RoundResponse is what the orchestrator returns: the checker's verdict plus what
// this round produced. Emitted is the accepted prefix of the drafts followed by
// the correction or bonus token.
type RoundResponse struct {
	VerifyResponse
	Round   int     `json:"round"`
	Emitted []int32 `json:"emitted"`
}

// Status is the orchestrator's view of one session, for polling.
type Status struct {
	Session       string        `json:"session"`
	NPast         int           `json:"n_past"`
	Pending       int32         `json:"pending"`
	Rounds        int           `json:"rounds"`
	TokensEmitted int           `json:"tokens_emitted"`
	LastRound     *RoundSummary `json:"last_round,omitempty"`
}

// RoundSummary is the outcome of the latest round of a session.
type RoundSummary struct {
	Round      int     `json:"round"`
	Drafts     int     `json:"drafts"`
	Accepted   int     `json:"accepted"`
	Correction int32   `json:"correction"`
	Bonus      int32   `json:"bonus"`
	Emitted    []int32 `json:"emitted"`
	CheckerMS  float64 `json:"checker_ms"`
}
