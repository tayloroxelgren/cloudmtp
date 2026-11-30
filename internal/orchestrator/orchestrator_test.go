package orchestrator

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

var ctx = context.Background()

// fakeChecker records the requests it gets and answers from a script.
type fakeChecker struct {
	verify  func(*protocol.VerifyRequest) (*protocol.VerifyResponse, error)
	pingErr error
	calls   []*protocol.VerifyRequest
}

func (f *fakeChecker) Verify(_ context.Context, req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
	f.calls = append(f.calls, req)
	return f.verify(req)
}

func (f *fakeChecker) Ping(context.Context) error { return f.pingErr }

// agreeWith is a well-formed verdict that accepts the first n drafts. The first
// rejected draft gets `correction`; if every draft is accepted, `bonus` follows.
func agreeWith(req *protocol.VerifyRequest, n int, correction, bonus int32) *protocol.VerifyResponse {
	resp := &protocol.VerifyResponse{
		Session:    req.Session,
		Accepted:   n,
		RejectAt:   protocol.RejectNone,
		Correction: protocol.NoToken,
		Bonus:      protocol.NoToken,
		NPast:      req.NPast + len(req.Committed) + n,
	}
	switch {
	case n < len(req.Drafts):
		resp.RejectAt = n
		resp.Correction = correction
	case len(req.Drafts) > 0:
		resp.Bonus = bonus
	default:
		resp.NPast--
	}
	return resp
}

// acceptAll is a checker that accepts every draft and continues with bonus.
func acceptAll(bonus int32) func(*protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
	return func(req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
		return agreeWith(req, len(req.Drafts), 0, bonus), nil
	}
}

// prefers is a checker that wants `want` to follow the committed tokens of every
// request: it accepts the drafts while they match and corrects the first that
// does not. Beyond `want` it corrects with 1000.
func prefers(want ...int32) func(*protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
	return func(req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
		n := 0
		for n < len(req.Drafts) && n < len(want) && req.Drafts[n] == want[n] {
			n++
		}
		next := int32(1000 + n)
		if n < len(want) {
			next = want[n]
		}
		return agreeWith(req, n, next, next), nil
	}
}

func play(t *testing.T, svc *Service, req *protocol.AgentRequest) *protocol.RoundResponse {
	t.Helper()
	round, err := svc.Verify(ctx, req)
	if err != nil {
		t.Fatalf("session %q: %v", req.Session, err)
	}
	return round
}

// assertInts compares token lists, treating nil and empty as the same.
func assertInts(t *testing.T, name string, got []int32, want ...int32) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("%s = %v, want %v", name, got, want)
		return
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("%s = %v, want %v", name, got, want)
			return
		}
	}
}

func assertCheckerRequest(t *testing.T, got *protocol.VerifyRequest, session string, nPast int, committed, drafts []int32) {
	t.Helper()
	if got.Session != session || got.NPast != nPast {
		t.Errorf("checker asked about session %q at n_past %d, want %q at %d", got.Session, got.NPast, session, nPast)
	}
	assertInts(t, "committed sent to the checker", got.Committed, committed...)
	assertInts(t, "drafts sent to the checker", got.Drafts, drafts...)
}

func TestFirstRoundCarriesThePrompt(t *testing.T) {
	f := &fakeChecker{verify: acceptAll(99)}
	svc := NewService(f, 8)

	round := play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11, 12}, Drafts: []int32{13, 14}})

	assertCheckerRequest(t, f.calls[0], "s", 0, []int32{10, 11, 12}, []int32{13, 14})
	if round.Round != 1 || round.Accepted != 2 || round.Bonus != 99 || round.NPast != 5 {
		t.Errorf("round = %+v", round)
	}
	assertInts(t, "emitted", round.Emitted, 13, 14, 99)
}

func TestNextRoundLeadsWithTheBonusToken(t *testing.T) {
	f := &fakeChecker{verify: acceptAll(99)}
	svc := NewService(f, 8)
	play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11, 12}, Drafts: []int32{13, 14}})

	round := play(t, svc, &protocol.AgentRequest{Session: "s", Drafts: []int32{15}})

	// the client sent only the draft; the orchestrator supplied the bonus token
	// and the cache position
	assertCheckerRequest(t, f.calls[1], "s", 5, []int32{99}, []int32{15})
	if round.Round != 2 || round.Accepted != 1 || round.NPast != 7 {
		t.Errorf("second round = %+v", round)
	}
	assertInts(t, "emitted", round.Emitted, 15, 99)
}

func TestRejectionEmitsTheCorrection(t *testing.T) {
	// the "model" wants 13 then 77 after the prompt
	f := &fakeChecker{verify: prefers(13, 77)}
	svc := NewService(f, 8)

	// 13 is right, 14 is wrong and gets corrected to 77
	first := play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{13, 14}})
	if first.Accepted != 1 || first.RejectAt != 1 || first.Correction != 77 || first.Bonus != protocol.NoToken {
		t.Errorf("verdict = %+v", first)
	}
	assertInts(t, "emitted", first.Emitted, 13, 77)
	if first.NPast != 3 {
		t.Errorf("n_past = %d, want 3 (prompt and the accepted draft)", first.NPast)
	}

	// the correction is what the next round leads with
	play(t, svc, &protocol.AgentRequest{Session: "s", Drafts: []int32{15}})
	assertCheckerRequest(t, f.calls[1], "s", 3, []int32{77}, []int32{15})
}

func TestFirstDraftRejectedEmitsOnlyTheCorrection(t *testing.T) {
	f := &fakeChecker{verify: prefers(13)}
	svc := NewService(f, 8)

	round := play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{99}})
	if round.Accepted != 0 || round.RejectAt != 0 || round.Correction != 13 {
		t.Errorf("verdict = %+v", round)
	}
	assertInts(t, "emitted", round.Emitted, 13)
	if round.NPast != 2 {
		t.Errorf("n_past = %d, want 2 (the prompt)", round.NPast)
	}
}

func TestPrefillOnlyLeavesTheLastTokenPending(t *testing.T) {
	f := &fakeChecker{verify: acceptAll(99)}
	svc := NewService(f, 8)

	round := play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11, 12}})
	if round.NPast != 2 || len(round.Emitted) != 0 || round.Emitted == nil {
		t.Errorf("prefill round = %+v (n_past 2, emitted [])", round)
	}

	play(t, svc, &protocol.AgentRequest{Session: "s", Drafts: []int32{13}})
	assertCheckerRequest(t, f.calls[1], "s", 2, []int32{12}, []int32{13})
}

func TestNewTextIsAppendedAfterThePendingToken(t *testing.T) {
	f := &fakeChecker{verify: acceptAll(99)}
	svc := NewService(f, 8)
	play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{13}})

	// a new user turn: text only, nothing to verify yet
	round := play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{20, 21}})
	assertCheckerRequest(t, f.calls[1], "s", 3, []int32{99, 20, 21}, nil)
	if round.NPast != 5 {
		t.Errorf("n_past = %d, want 5", round.NPast)
	}

	play(t, svc, &protocol.AgentRequest{Session: "s", Drafts: []int32{22}})
	assertCheckerRequest(t, f.calls[2], "s", 5, []int32{21}, []int32{22})
}

func TestInvalidRequests(t *testing.T) {
	cases := map[string]*protocol.AgentRequest{
		"no session":               {Committed: []int32{1}, Drafts: []int32{2}},
		"nothing at all":           {Session: "s"},
		"new session, drafts only": {Session: "s", Drafts: []int32{2}},
		"too many drafts":          {Session: "s", Committed: []int32{1}, Drafts: []int32{1, 2, 3}},
	}
	for name, req := range cases {
		f := &fakeChecker{verify: acceptAll(99)}
		_, err := NewService(f, 2).Verify(ctx, req)
		if !errors.Is(err, ErrInvalid) {
			t.Errorf("%s: err = %v, want ErrInvalid", name, err)
		}
		if len(f.calls) != 0 {
			t.Errorf("%s: the checker was called: %+v", name, f.calls)
		}
	}
}

func TestInconsistentVerdictsAreRefused(t *testing.T) {
	// the sound verdict for this request accepts one draft and corrects the other
	cases := map[string]func(*protocol.VerifyResponse){
		"negative accepted":      func(r *protocol.VerifyResponse) { r.Accepted = -1; r.RejectAt = 0 },
		"accepted beyond drafts": func(r *protocol.VerifyResponse) { r.Accepted = 3; r.NPast++ },
		"rejection not marked":   func(r *protocol.VerifyResponse) { r.RejectAt = protocol.RejectNone },
		"reject_at off by one":   func(r *protocol.VerifyResponse) { r.RejectAt = 0 },
		"no correction":          func(r *protocol.VerifyResponse) { r.Correction = protocol.NoToken },
		"wrong cache position":   func(r *protocol.VerifyResponse) { r.NPast += 7 },
		"all accepted, no bonus": func(r *protocol.VerifyResponse) {
			r.Accepted, r.RejectAt, r.Bonus, r.NPast = 2, protocol.RejectNone, protocol.NoToken, r.NPast+1
		},
		"token id out of range": func(r *protocol.VerifyResponse) { r.Correction = -5 },
	}
	for name, breakIt := range cases {
		f := &fakeChecker{}
		n := 0
		f.verify = func(req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
			n++
			resp := agreeWith(req, 1, 77, 99)
			if n == 1 {
				breakIt(resp)
			}
			return resp, nil
		}
		svc := NewService(f, 8)

		_, err := svc.Verify(ctx, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{13, 14}})
		if !errors.Is(err, ErrChecker) {
			t.Errorf("%s: err = %v, want ErrChecker", name, err)
			continue
		}
		if st := svc.Status("s"); len(st) != 1 || st[0].Rounds != 0 || st[0].NPast != 0 {
			t.Errorf("%s: a refused verdict changed the session: %+v", name, st)
		}
		// the next round starts over and is numbered 1
		round := play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{13, 14}})
		if round.Round != 1 {
			t.Errorf("%s: round after a refused one = %d, want 1", name, round.Round)
		}
	}
}

func TestCheckerFailureLeavesTheSessionAlone(t *testing.T) {
	f := &fakeChecker{}
	n := 0
	f.verify = func(req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
		n++
		if n == 1 {
			return nil, errors.New("connection refused")
		}
		return agreeWith(req, 0, 13, 0), nil
	}
	svc := NewService(f, 8)

	_, err := svc.Verify(ctx, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{99}})
	if !errors.Is(err, ErrChecker) || !strings.Contains(err.Error(), "connection refused") {
		t.Fatalf("err = %v, want ErrChecker carrying the cause", err)
	}
	if st := svc.Status("s"); st[0].Rounds != 0 || st[0].NPast != 0 {
		t.Errorf("a failed round changed the session: %+v", st)
	}
	play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}, Drafts: []int32{99}})
	assertCheckerRequest(t, f.calls[1], "s", 0, []int32{10, 11}, []int32{99})
}

func TestSessionsAreIndependent(t *testing.T) {
	// each session's "model" continues with its own bonus
	f := &fakeChecker{verify: func(req *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
		bonus := int32(100)
		if req.Session == "b" {
			bonus = 200
		}
		return agreeWith(req, len(req.Drafts), 0, bonus), nil
	}}
	svc := NewService(f, 8)
	play(t, svc, &protocol.AgentRequest{Session: "a", Committed: []int32{10, 11}, Drafts: []int32{13}})
	play(t, svc, &protocol.AgentRequest{Session: "b", Committed: []int32{50, 51}, Drafts: []int32{53}})
	play(t, svc, &protocol.AgentRequest{Session: "b", Drafts: []int32{54}})

	assertCheckerRequest(t, f.calls[2], "b", 3, []int32{200}, []int32{54})
	play(t, svc, &protocol.AgentRequest{Session: "a", Drafts: []int32{14}})
	assertCheckerRequest(t, f.calls[3], "a", 3, []int32{100}, []int32{14})
}

func TestStatusReportsEachSession(t *testing.T) {
	// after the prompt the "model" wants 13, then 77
	f := &fakeChecker{verify: prefers(13, 77)}
	svc := NewService(f, 8)
	play(t, svc, &protocol.AgentRequest{Session: "b", Committed: []int32{10, 11}, Drafts: []int32{13}}) // accepted, bonus 77
	play(t, svc, &protocol.AgentRequest{Session: "a", Committed: []int32{10, 11}, Drafts: []int32{13}}) // accepted, bonus 77
	play(t, svc, &protocol.AgentRequest{Session: "a", Drafts: []int32{14}})                             // wrong: corrected to 13

	all := svc.Status("")
	if len(all) != 2 || all[0].Session != "a" || all[1].Session != "b" {
		t.Fatalf("sessions = %+v, want a then b", all)
	}
	a := all[0]
	if a.Rounds != 2 || a.NPast != 4 || a.Pending != 13 || a.TokensEmitted != 3 {
		t.Errorf("session a status = %+v", a)
	}
	if a.LastRound == nil || a.LastRound.Round != 2 || a.LastRound.Drafts != 1 || a.LastRound.Accepted != 0 || a.LastRound.Correction != 13 {
		t.Errorf("session a last round = %+v", a.LastRound)
	}
	assertInts(t, "last round emitted", a.LastRound.Emitted, 13)

	b := svc.Status("b")
	if len(b) != 1 || b[0].Rounds != 1 || b[0].Pending != 77 || b[0].NPast != 3 || b[0].TokensEmitted != 2 {
		t.Errorf("session b status = %+v", b)
	}
	if b[0].LastRound == nil || b[0].LastRound.Bonus != 77 {
		t.Errorf("session b last round = %+v", b[0].LastRound)
	}

	if got := svc.Status("nobody"); len(got) != 0 {
		t.Errorf("unknown session: %+v", got)
	}
}

func TestStatusBeforeAndAfterAPrefill(t *testing.T) {
	svc := NewService(&fakeChecker{verify: acceptAll(99)}, 8)
	if got := svc.Status(""); got == nil || len(got) != 0 {
		t.Errorf("empty status = %#v, want an empty slice", got)
	}
	play(t, svc, &protocol.AgentRequest{Session: "s", Committed: []int32{10, 11}})
	st := svc.Status("s")
	if len(st) != 1 || st[0].Pending != 11 || st[0].NPast != 1 || st[0].Rounds != 1 || st[0].TokensEmitted != 0 {
		t.Errorf("after a prefill: %+v", st)
	}
	if st[0].LastRound == nil || st[0].LastRound.Drafts != 0 || len(st[0].LastRound.Emitted) != 0 {
		t.Errorf("prefill round summary = %+v", st[0].LastRound)
	}
}

func TestCheckerUp(t *testing.T) {
	if err := NewService(&fakeChecker{}, 8).CheckerUp(ctx); err != nil {
		t.Errorf("checker up: %v", err)
	}
	if err := NewService(&fakeChecker{pingErr: errors.New("down")}, 8).CheckerUp(ctx); err == nil {
		t.Error("a checker that does not answer should be reported")
	}
	if err := NewService(&noPing{}, 8).CheckerUp(ctx); err != nil {
		t.Errorf("a checker that cannot be pinged is fine: %v", err)
	}
}

type noPing struct{}

func (*noPing) Verify(context.Context, *protocol.VerifyRequest) (*protocol.VerifyResponse, error) {
	return nil, errors.New("unused")
}
