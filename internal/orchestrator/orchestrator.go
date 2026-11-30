// Package orchestrator is the mtp-server: the lock-step coordinator between a
// draft client and the checker. It performs no inference. It remembers, per
// session, what the checker's KV cache holds and which committed token is not in
// it yet, so the draft client only sends drafts and new text.
package orchestrator

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

var (
	// ErrInvalid marks a request from the draft client that does not follow the
	// contract.
	ErrInvalid = errors.New("invalid request")
	// ErrChecker marks a round that failed because the checker could not be
	// reached or answered inconsistently. The session is left as it was.
	ErrChecker = errors.New("checker error")
)

// Checker is the checker adapter.
type Checker interface {
	Verify(ctx context.Context, req *protocol.VerifyRequest) (*protocol.VerifyResponse, error)
}

// Pinger is implemented by a Checker that can be asked whether it is up.
type Pinger interface {
	Ping(ctx context.Context) error
}

// HTTPChecker talks to the checker adapter over HTTP.
type HTTPChecker struct {
	base   *url.URL
	client *http.Client
}

// NewHTTPChecker returns a Checker at rawURL, the checker's -listen address.
func NewHTTPChecker(rawURL string) (*HTTPChecker, error) {
	base, err := url.Parse(rawURL)
	if err != nil || base.Scheme == "" || base.Host == "" {
		return nil, fmt.Errorf("checker address %q: want http://host:port", rawURL)
	}
	base.Path = strings.TrimRight(base.Path, "/")
	return &HTTPChecker{base: base, client: &http.Client{Timeout: 5 * time.Minute}}, nil
}

func (c *HTTPChecker) Verify(ctx context.Context, req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
	body, err := json.Marshal(req)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrChecker, err)
	}
	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.base.String()+"/verify", bytes.NewReader(body))
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrChecker, err)
	}
	httpReq.Header.Set("Content-Type", "application/json")
	resp, err := c.client.Do(httpReq)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrChecker, err)
	}
	defer resp.Body.Close()
	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if resp.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%w: %s: %s", ErrChecker, resp.Status, errorText(raw))
	}
	var out protocol.VerifyResponse
	if err := json.Unmarshal(raw, &out); err != nil {
		return nil, fmt.Errorf("%w: malformed response: %v", ErrChecker, err)
	}
	return &out, nil
}

// Ping reports whether the checker answers /health.
func (c *HTTPChecker) Ping(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 2*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, c.base.String()+"/health", nil)
	if err != nil {
		return err
	}
	resp, err := c.client.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("%s", resp.Status)
	}
	return nil
}

func errorText(raw []byte) string {
	var body struct {
		Error string `json:"error"`
	}
	if json.Unmarshal(raw, &body) == nil && body.Error != "" {
		return body.Error
	}
	if len(raw) > 200 {
		raw = raw[:200]
	}
	return strings.TrimSpace(string(raw))
}

// Service plays rounds on a Checker. It is safe for concurrent use; rounds on
// the same session run one at a time.
type Service struct {
	checker   Checker
	maxDrafts int

	mu       sync.Mutex
	sessions map[string]*session
}

type session struct {
	nPast      int // tokens the checker's cache holds
	pending    int32
	hasPending bool // pending is meaningful once the session has committed anything
	rounds     int
	emitted    int
	last       *protocol.RoundSummary
}

// NewService creates a Service over checker that accepts at most maxDrafts
// drafts per round.
func NewService(checker Checker, maxDrafts int) *Service {
	if maxDrafts < 1 {
		maxDrafts = 1
	}
	return &Service{checker: checker, maxDrafts: maxDrafts, sessions: map[string]*session{}}
}

// Verify plays one round for the draft client and returns what it produced. See
// protocol.AgentRequest for what the client sends and protocol.RoundResponse
// for what comes back.
//
// The checker's request is built from what the orchestrator remembers: the
// committed tokens lead with the newest committed token, which the checker's
// cache never holds, followed by whatever new text the client committed.
func (s *Service) Verify(ctx context.Context, req *protocol.AgentRequest) (*protocol.RoundResponse, error) {
	if req.Session == "" || len(req.Drafts) > s.maxDrafts || (len(req.Drafts) == 0 && len(req.Committed) == 0) {
		return nil, fmt.Errorf("%w: a session and either drafts or newly committed tokens are required, with at most %d drafts",
			ErrInvalid, s.maxDrafts)
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	sess := s.sessions[req.Session]
	if sess == nil {
		sess = &session{}
		s.sessions[req.Session] = sess
	}
	committed := make([]int32, 0, 1+len(req.Committed))
	if sess.hasPending {
		committed = append(committed, sess.pending)
	}
	committed = append(committed, req.Committed...)
	if len(committed) == 0 {
		return nil, fmt.Errorf("%w: session %q has nothing committed yet; send its prompt in committed", ErrInvalid, req.Session)
	}

	creq := &protocol.VerifyRequest{Session: req.Session, NPast: sess.nPast, Committed: committed, Drafts: req.Drafts}
	cresp, err := s.checker.Verify(ctx, creq)
	if err != nil {
		if errors.Is(err, ErrInvalid) || errors.Is(err, ErrChecker) {
			return nil, err
		}
		return nil, fmt.Errorf("%w: %v", ErrChecker, err)
	}
	if err := validateVerdict(cresp, creq); err != nil {
		return nil, err
	}

	round := &protocol.RoundResponse{VerifyResponse: *cresp, Round: sess.rounds + 1}
	round.Emitted = make([]int32, 0, cresp.Accepted+1)
	round.Emitted = append(round.Emitted, req.Drafts[:cresp.Accepted]...)
	next := committed[len(committed)-1] // no drafts: the newest committed token is what waits
	if len(req.Drafts) > 0 {
		next = cresp.Bonus
		if cresp.RejectAt >= 0 {
			next = cresp.Correction
		}
		round.Emitted = append(round.Emitted, next)
	}

	sess.rounds++
	sess.nPast = cresp.NPast
	sess.pending = next
	sess.hasPending = true
	sess.emitted += len(round.Emitted)
	sess.last = &protocol.RoundSummary{
		Round:      round.Round,
		Drafts:     len(req.Drafts),
		Accepted:   cresp.Accepted,
		Correction: cresp.Correction,
		Bonus:      cresp.Bonus,
		Emitted:    round.Emitted,
		CheckerMS:  cresp.CheckerMS,
	}
	return round, nil
}

// validateVerdict checks that a verdict is internally consistent and matches
// the request it answers.
func validateVerdict(resp *protocol.VerifyResponse, req *protocol.VerifyRequest) error {
	n := len(req.Drafts)
	bad := resp.Accepted < 0 || resp.Accepted > n ||
		(resp.RejectAt == protocol.RejectNone) != (resp.Accepted == n) ||
		(resp.RejectAt >= 0 && resp.RejectAt != resp.Accepted) ||
		(resp.RejectAt >= 0 && resp.Correction < 0) ||
		(n > 0 && resp.RejectAt == protocol.RejectNone && resp.Bonus < 0)
	want := req.NPast + len(req.Committed) + resp.Accepted
	if n == 0 {
		want--
	}
	if resp.NPast != want {
		bad = true
	}
	if bad {
		return fmt.Errorf("%w: inconsistent verdict for session %q (n_past %d, %d committed, %d drafts): %+v",
			ErrChecker, req.Session, req.NPast, len(req.Committed), n, *resp)
	}
	return nil
}

// Status reports the orchestrator's view of its sessions, newest last round
// included, for polling. With session empty all sessions are reported.
func (s *Service) Status(session string) []protocol.Status {
	s.mu.Lock()
	defer s.mu.Unlock()

	ids := make([]string, 0, len(s.sessions))
	for id := range s.sessions {
		if session == "" || id == session {
			ids = append(ids, id)
		}
	}
	sort.Strings(ids)

	out := make([]protocol.Status, 0, len(ids))
	for _, id := range ids {
		sess := s.sessions[id]
		st := protocol.Status{
			Session:       id,
			NPast:         sess.nPast,
			Pending:       protocol.NoToken,
			Rounds:        sess.rounds,
			TokensEmitted: sess.emitted,
			LastRound:     sess.last,
		}
		if sess.hasPending {
			st.Pending = sess.pending
		}
		out = append(out, st)
	}
	return out
}

// CheckerUp reports whether the checker answers, when it can be asked.
func (s *Service) CheckerUp(ctx context.Context) error {
	p, ok := s.checker.(Pinger)
	if !ok {
		return nil
	}
	return p.Ping(ctx)
}
