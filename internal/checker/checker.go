// Package checker is the checker side of CloudMTP: it turns draft tokens into a
// verdict from the target model. It is the piece stock llama-server cannot
// provide, since that server only reports the distribution after generated
// tokens, not after every position of a batch.
package checker

import (
	"container/list"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

var (
	// ErrInvalid marks a request that does not follow the contract.
	ErrInvalid = errors.New("invalid request")
	// ErrOutOfSync marks a request whose n_past exceeds what the session's cache
	// holds, typically after the session was evicted.
	ErrOutOfSync = errors.New("session cache holds fewer tokens than n_past")
	// ErrContextFull marks a request that would overflow the context.
	ErrContextFull = errors.New("context full")
)

// Service answers VerifyRequests from a Core. The acceptance rule is strict
// greedy: a draft is accepted while it equals the most likely token of the
// distribution that judges it, and the first mismatch ends the round.
type Service struct {
	core        Core
	maxSessions int
	maxDrafts   int

	mu       sync.Mutex
	sessions map[string]*list.Element
	lru      *list.List // front = most recently used
}

type session struct {
	id   string
	seq  int
	used time.Time
}

// NewService wraps core. At most maxSessions are kept; when another arrives the
// least recently used one is evicted and its cache cleared. maxDrafts caps the
// number of drafts a request may carry.
func NewService(core Core, maxSessions, maxDrafts int) *Service {
	if maxSessions < 1 {
		maxSessions = 1
	}
	if maxDrafts < 1 {
		maxDrafts = 1
	}
	return &Service{
		core:        core,
		maxSessions: maxSessions,
		maxDrafts:   maxDrafts,
		sessions:    map[string]*list.Element{},
		lru:         list.New(),
	}
}

// CtxLen is the context size of the underlying model.
func (s *Service) CtxLen() int { return s.core.CtxLen() }

// Sessions is the number of sessions currently cached.
func (s *Service) Sessions() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.lru.Len()
}

// Verify plays one round. See protocol.VerifyRequest for the request contract and
// protocol.VerifyResponse for what comes back.
//
// The whole request is one batch: the committed tokens followed by the drafts,
// with the distribution read after every draft and after the last committed
// token. Afterwards the cache keeps the committed tokens and the accepted drafts.
// Since the last committed token (the correction or bonus) is never in a batch
// as an input, nothing is decoded twice.
func (s *Service) Verify(req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
	if req.Session == "" || req.NPast < 0 || len(req.Committed) == 0 {
		return nil, fmt.Errorf("%w: a session, a non-negative n_past and at least one committed token are required", ErrInvalid)
	}
	if len(req.Drafts) > s.maxDrafts {
		return nil, fmt.Errorf("%w: %d drafts, the limit is %d", ErrInvalid, len(req.Drafts), s.maxDrafts)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	// Refuse before touching any session, so a request that cannot be served
	// never evicts a live one. A stale n_past is the caller's problem, so it is
	// reported before the size of the request is looked at.
	if el, ok := s.sessions[req.Session]; ok {
		if held := s.core.Len(el.Value.(*session).seq); req.NPast > held {
			return nil, fmt.Errorf("%w: session %q holds %d, n_past is %d",
				ErrOutOfSync, req.Session, held, req.NPast)
		}
	} else if req.NPast > 0 {
		return nil, fmt.Errorf("%w: session %q is not cached but n_past is %d; it may have been evicted, resend its context",
			ErrOutOfSync, req.Session, req.NPast)
	}

	tokens := make([]int32, 0, len(req.Committed)+len(req.Drafts))
	tokens = append(tokens, req.Committed...)
	tokens = append(tokens, req.Drafts...)
	if req.NPast+len(tokens) > s.core.CtxLen() {
		return nil, fmt.Errorf("%w: %d held and %d new tokens exceed the %d token context",
			ErrContextFull, req.NPast, len(tokens), s.core.CtxLen())
	}

	seq, err := s.session(req.Session)
	if err != nil {
		return nil, err
	}
	if req.NPast < s.core.Len(seq) {
		if err := s.core.Truncate(seq, req.NPast); err != nil {
			return nil, fmt.Errorf("truncating session %q to %d: %w", req.Session, req.NPast, err)
		}
	}

	nDrafts := len(req.Drafts)
	started := time.Now()
	dists, err := s.core.Decode(seq, req.NPast, tokens, len(req.Committed)-1)
	if err != nil {
		return nil, fmt.Errorf("decoding for session %q: %w", req.Session, err)
	}
	if len(dists) != nDrafts+1 {
		return nil, fmt.Errorf("core returned %d distributions for %d committed and %d draft tokens, want %d",
			len(dists), len(req.Committed), nDrafts, nDrafts+1)
	}

	// Position j of the response is the distribution after the token at index
	// len(committed)-1+j of the batch: the first judges draft 1, the last is the
	// bonus prediction.
	resp := &protocol.VerifyResponse{
		Session:    req.Session,
		RejectAt:   protocol.RejectNone,
		Correction: protocol.NoToken,
		Bonus:      protocol.NoToken,
		CheckerMS:  float64(time.Since(started).Microseconds()) / 1000,
		Positions:  make([]protocol.Position, nDrafts+1),
	}
	first := len(req.Committed) - 1
	for j := range dists {
		decides := j
		if j == nDrafts {
			decides = protocol.DecidesNone
		}
		resp.Positions[j] = protocol.Position{
			Pos:         int32(req.NPast + first + j),
			After:       tokens[first+j],
			Decides:     decides,
			Top1:        dists[j].Top1,
			Top1Logprob: dists[j].Top1Logprob,
			Top2:        dists[j].Top2,
			Top2Logprob: dists[j].Top2Logprob,
		}
	}
	for j := 0; j < nDrafts; j++ {
		if resp.Positions[j].Top1 != req.Drafts[j] {
			resp.RejectAt = j
			resp.Correction = resp.Positions[j].Top1
			break
		}
		resp.Accepted++
	}
	if nDrafts > 0 && resp.RejectAt == protocol.RejectNone {
		resp.Bonus = resp.Positions[nDrafts].Top1
	}

	// Keep the committed tokens and the accepted drafts. With no drafts the last
	// committed token is dropped too, so the next request can lead with it.
	keep := req.NPast + len(req.Committed) + resp.Accepted
	if nDrafts == 0 {
		keep--
	}
	if err := s.core.Truncate(seq, keep); err != nil {
		return nil, fmt.Errorf("keeping %d tokens of session %q: %w", keep, req.Session, err)
	}
	resp.NPast = keep
	return resp, nil
}

// session returns the sequence for id, creating it and evicting the least
// recently used session if the cache is full.
func (s *Service) session(id string) (int, error) {
	if el, ok := s.sessions[id]; ok {
		s.lru.MoveToFront(el)
		el.Value.(*session).used = time.Now()
		return el.Value.(*session).seq, nil
	}
	seq := s.lru.Len()
	if seq >= s.maxSessions {
		oldest := s.lru.Back()
		old := oldest.Value.(*session)
		if err := s.core.Clear(old.seq); err != nil {
			return 0, fmt.Errorf("evicting session %q: %w", old.id, err)
		}
		delete(s.sessions, old.id)
		s.lru.Remove(oldest)
		seq = old.seq
	}
	el := s.lru.PushFront(&session{id: id, seq: seq, used: time.Now()})
	s.sessions[id] = el
	return seq, nil
}
