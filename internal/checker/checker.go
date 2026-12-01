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
	ErrInvalid     = errors.New("invalid request")
	ErrOutOfSync   = errors.New("out of sync")
	ErrContextFull = errors.New("context full")
)

// Core is the model: one KV cache shared by several sequences, and a batched
// decode.
type Core interface {
	// CtxLen is the number of tokens the cache holds, across all sequences.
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

	prev int               // n before the latest round, and
	key  string            // that round's tokens, to recognize a resent request
	last *protocol.Verdict // and answer it again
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
	if req.Session == "" || req.NPast == nil || *req.NPast < 0 || len(req.Drafts) > s.maxDrafts {
		return nil, fmt.Errorf("%w: need a session, n_past and at most %d drafts", ErrInvalid, s.maxDrafts)
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	nPast, seq, key := *req.NPast, s.find(req.Session), fmt.Sprint(req.Committed, req.Drafts)
	var sess *session
	if seq >= 0 {
		sess = s.seqs[seq]
	}
	restart := nPast == 0
	switch {
	case sess != nil && sess.last != nil && nPast == sess.prev && key == sess.key:
		return sess.last, nil // the answer to this request was lost: send it again
	case restart && len(req.Committed) == 0:
		return nil, fmt.Errorf("%w: n_past 0 starts the session, so its context goes in committed", ErrInvalid)
	case !restart && sess == nil:
		return nil, fmt.Errorf("%w: session %q is not cached (new or evicted); resend its whole context with n_past 0", ErrOutOfSync, req.Session)
	case !restart && nPast != sess.n:
		return nil, fmt.Errorf("%w: session %q holds %d tokens, n_past is %d", ErrOutOfSync, req.Session, sess.n, nPast)
	}

	tokens := []int32{}
	if !restart {
		tokens = append(tokens, sess.pending)
	}
	tokens = append(tokens, req.Committed...)
	from := len(tokens) - 1 // the first prediction judges the first draft
	tokens = append(tokens, req.Drafts...)
	if nPast+len(tokens) > s.core.CtxLen() {
		return nil, fmt.Errorf("%w: %d held and %d new tokens exceed %d", ErrContextFull, nPast, len(tokens), s.core.CtxLen())
	}

	// The request will be served: (re)start its session, and make room in the
	// shared cache by evicting other sessions, least recently used first.
	if restart {
		if seq < 0 {
			if seq = s.find(""); seq < 0 {
				seq = s.lru(-1)
			}
		}
		s.drop(seq)
		s.seqs[seq] = &session{id: req.Session}
	}
	sess = s.seqs[seq]
	for s.held()+len(tokens) > s.core.CtxLen() {
		s.drop(s.lru(seq))
	}
	s.tick++
	sess.used = s.tick

	started := time.Now()
	tops, err := s.core.Decode(seq, nPast, tokens, from)
	if err == nil && len(tops) != len(req.Drafts)+1 {
		err = fmt.Errorf("%d predictions for %d drafts", len(tops), len(req.Drafts))
	}
	accepted := 0
	for err == nil && accepted < len(req.Drafts) && tops[accepted] == req.Drafts[accepted] {
		accepted++
	}
	keep := nPast + from + 1 + accepted // up to the last accepted draft
	if err == nil {
		err = s.core.Truncate(seq, keep)
	}
	if err != nil { // the cache is in an unknown state: start the session over
		s.drop(seq)
		return nil, fmt.Errorf("session %q dropped: %w", req.Session, err)
	}
	v := &protocol.Verdict{
		Session:   req.Session,
		Accepted:  accepted,
		Emitted:   append(req.Drafts[:accepted:accepted], tops[accepted]),
		NPast:     keep,
		CheckerMS: float64(time.Since(started).Microseconds()) / 1000,
	}
	sess.n, sess.pending, sess.prev, sess.key, sess.last = keep, tops[accepted], nPast, key, v
	return v, nil
}

// find returns the sequence of session id, or of a free one when id is "".
func (s *Service) find(id string) int {
	for i, sess := range s.seqs {
		if (sess == nil && id == "") || (sess != nil && sess.id == id) {
			return i
		}
	}
	return -1
}

// lru returns the least recently used session's sequence, other than skip.
func (s *Service) lru(skip int) int {
	seq := -1
	for i, sess := range s.seqs {
		if sess != nil && i != skip && (seq < 0 || sess.used < s.seqs[seq].used) {
			seq = i
		}
	}
	return seq
}

// held is the number of tokens in the cache, across all sessions.
func (s *Service) held() int {
	n := 0
	for _, sess := range s.seqs {
		if sess != nil {
			n += sess.n
		}
	}
	return n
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
// Errors are {"error":"..."}: 400 for a malformed request, 409 when n_past does
// not match the session (resend the context with n_past 0), 413 when the
// context is full and 500 when the model fails.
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
		case errors.Is(err, ErrOutOfSync):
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
