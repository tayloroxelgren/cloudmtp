// Package checker is the checker side of CloudMTP: it judges draft tokens with
// the target model, which stock llama-server cannot do since it only reports
// the distribution after generated tokens, not after every position of a batch.
package checker

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

var (
	ErrInvalid        = errors.New("invalid request")
	ErrUnknownSession = errors.New("unknown session")
	ErrContextFull    = errors.New("context full")
)

// Core is the model: one KV cache per sequence and a batched decode.
type Core interface {
	// CtxLen is the number of tokens a sequence can hold.
	CtxLen() int
	// Decode appends tokens to sequence seq at positions pos.. and returns the
	// most likely next token after each of tokens[from:].
	Decode(seq, pos int, tokens []int32, from int) ([]int32, error)
	// Truncate keeps the first n tokens of sequence seq.
	Truncate(seq, n int) error
}

// Service plays rounds on a Core under strict greedy acceptance: a draft is
// accepted while it equals the model's most likely token there.
type Service struct {
	core      Core
	maxDrafts int

	mu   sync.Mutex
	seqs []*session // indexed by KV cache sequence; nil when free
	tick int
}

type session struct {
	id      string
	n       int   // tokens in the cache
	pending int32 // the last emitted token, which the cache does not hold yet
	used    int   // tick of the latest round, for LRU eviction
}

// NewService keeps at most maxSessions sessions, evicting the least recently
// used, and accepts at most maxDrafts drafts per request.
func NewService(core Core, maxSessions, maxDrafts int) *Service {
	return &Service{core: core, maxDrafts: max(maxDrafts, 1), seqs: make([]*session, max(maxSessions, 1))}
}

// Verify plays one round, decoding the pending token, the committed tokens and
// the drafts in one batch. The cache keeps everything up to the accepted drafts;
// the token emitted after them becomes the pending one, so no position is ever
// decoded twice.
func (s *Service) Verify(req *protocol.Request) (*protocol.Verdict, error) {
	if req.Session == "" || len(req.Drafts) > s.maxDrafts {
		return nil, fmt.Errorf("%w: need a session and at most %d drafts", ErrInvalid, s.maxDrafts)
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	seq, n, tokens := s.find(req.Session), 0, []int32{}
	if seq >= 0 {
		n, tokens = s.seqs[seq].n, append(tokens, s.seqs[seq].pending)
	} else if len(req.Committed) == 0 {
		return nil, fmt.Errorf("%w %q (new or evicted): send its whole context in committed", ErrUnknownSession, req.Session)
	}
	tokens = append(tokens, req.Committed...)
	from := len(tokens) - 1 // the first prediction judges the first draft
	tokens = append(tokens, req.Drafts...)
	if n+len(tokens) > s.core.CtxLen() {
		return nil, fmt.Errorf("%w: %d held and %d new tokens exceed %d", ErrContextFull, n, len(tokens), s.core.CtxLen())
	}
	if seq < 0 {
		seq = s.claim(req.Session)
	}
	sess := s.seqs[seq]
	s.tick++
	sess.used = s.tick

	started := time.Now()
	tops, err := s.core.Decode(seq, n, tokens, from)
	if err == nil && len(tops) != len(req.Drafts)+1 {
		err = fmt.Errorf("%d predictions for %d drafts", len(tops), len(req.Drafts))
	}
	accepted := 0
	for err == nil && accepted < len(req.Drafts) && tops[accepted] == req.Drafts[accepted] {
		accepted++
	}
	if err == nil {
		err = s.core.Truncate(seq, n+from+1+accepted)
	}
	if err != nil { // the cache is in an unknown state: start the session over
		s.drop(seq)
		return nil, fmt.Errorf("session %q dropped: %w", req.Session, err)
	}
	sess.n, sess.pending = n+from+1+accepted, tops[accepted]
	return &protocol.Verdict{
		Session:   req.Session,
		Accepted:  accepted,
		Emitted:   append(req.Drafts[:accepted:accepted], tops[accepted]),
		NPast:     sess.n,
		CheckerMS: float64(time.Since(started).Microseconds()) / 1000,
	}, nil
}

func (s *Service) find(id string) int {
	for i, sess := range s.seqs {
		if sess != nil && sess.id == id {
			return i
		}
	}
	return -1
}

// claim gives id a free sequence, evicting the least recently used session if
// there is none.
func (s *Service) claim(id string) int {
	seq := 0
	for i, sess := range s.seqs {
		if sess == nil {
			seq = i
			break
		}
		if sess.used < s.seqs[seq].used {
			seq = i
		}
	}
	s.drop(seq)
	s.seqs[seq] = &session{id: id}
	return seq
}

func (s *Service) drop(seq int) {
	_ = s.core.Truncate(seq, 0) // removing a whole sequence never fails
	s.seqs[seq] = nil
}

// NewHandler serves the Service:
//
//	POST /verify  protocol.Request -> protocol.Verdict
//	GET  /health  {"ok":true,"ctx_len":65536}
//
// Errors are {"error":"..."}: 400 for a malformed request, 409 for a session
// that is not cached, 413 when the context is full and 500 when the model fails.
func NewHandler(svc *Service) http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /verify", func(w http.ResponseWriter, r *http.Request) {
		var req protocol.Request
		dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 1<<20))
		dec.DisallowUnknownFields()
		if err := dec.Decode(&req); err != nil {
			protocol.WriteError(w, http.StatusBadRequest, err.Error())
			return
		}
		v, err := svc.Verify(&req)
		switch {
		case err == nil:
			protocol.WriteJSON(w, http.StatusOK, v)
		case errors.Is(err, ErrInvalid):
			protocol.WriteError(w, http.StatusBadRequest, err.Error())
		case errors.Is(err, ErrUnknownSession):
			protocol.WriteError(w, http.StatusConflict, err.Error())
		case errors.Is(err, ErrContextFull):
			protocol.WriteError(w, http.StatusRequestEntityTooLarge, err.Error())
		default:
			protocol.WriteError(w, http.StatusInternalServerError, err.Error())
		}
	})
	mux.HandleFunc("GET /health", func(w http.ResponseWriter, r *http.Request) {
		protocol.WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "ctx_len": svc.core.CtxLen()})
	})
	return mux
}
