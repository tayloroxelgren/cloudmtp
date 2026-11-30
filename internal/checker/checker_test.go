package checker

import (
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// fakeCore is a scripted Core. The distribution after a prefix comes from next,
// and every decode is logged, so tests can check what was decoded and where.
type fakeCore struct {
	ctxLen int
	next   func(prefix []int32) Distribution

	seqs   map[int][]int32
	logits int // positions for which a distribution was requested
	calls  []string
	closed bool
	err    error // if set, Decode fails
}

func newFakeCore(ctxLen int, next func([]int32) Distribution) *fakeCore {
	return &fakeCore{ctxLen: ctxLen, next: next, seqs: map[int][]int32{}}
}

func (f *fakeCore) CtxLen() int     { return f.ctxLen }
func (f *fakeCore) Len(seq int) int { return len(f.seqs[seq]) }
func (f *fakeCore) Truncate(seq, n int) error {
	f.calls = append(f.calls, fmt.Sprintf("truncate %d -> %d", seq, n))
	f.seqs[seq] = f.seqs[seq][:n]
	return nil
}
func (f *fakeCore) Clear(seq int) error {
	f.calls = append(f.calls, fmt.Sprintf("clear %d", seq))
	delete(f.seqs, seq)
	return nil
}
func (f *fakeCore) Close() { f.closed = true }

func (f *fakeCore) Decode(seq, pos int, tokens []int32, logitsFrom int) ([]Distribution, error) {
	if f.err != nil {
		return nil, f.err
	}
	held := f.seqs[seq]
	if pos != len(held) {
		return nil, fmt.Errorf("decode at position %d but sequence %d holds %d tokens", pos, seq, len(held))
	}
	f.calls = append(f.calls, fmt.Sprintf("decode %d @%d %v logits from %d", seq, pos, tokens, logitsFrom))
	held = append(held, tokens...)
	f.seqs[seq] = held
	out := make([]Distribution, 0, len(tokens)-logitsFrom)
	for i := logitsFrom; i < len(tokens); i++ {
		f.logits++
		out = append(out, f.next(held[:pos+i+1]))
	}
	return out, nil
}

// chain is a model whose most likely token after t is t+1, so the greedy
// continuation of any prompt is just counting up. Unknown tokens (a wrong draft)
// lead nowhere: the next token is 0.
func chain(prefix []int32) Distribution {
	next := prefix[len(prefix)-1] + 1
	if prefix[len(prefix)-1] >= 90 {
		next = 0
	}
	return Distribution{Top1: next, Top1Logprob: -0.5, Top2: next + 1000, Top2Logprob: -2}
}

func prefill(t *testing.T, svc *Service, session string, committed []int32) *protocol.VerifyResponse {
	t.Helper()
	resp, err := svc.Verify(&protocol.VerifyRequest{Session: session, Committed: committed})
	if err != nil {
		t.Fatalf("prefill %q: %v", session, err)
	}
	return resp
}

func ids(v []int32) string { return fmt.Sprint(v) }

func TestPrefillOnlyKeepsAllButTheLastToken(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)

	resp := prefill(t, svc, "s", []int32{10, 11, 12})

	if resp.Accepted != 0 || resp.RejectAt != protocol.RejectNone || resp.Correction != protocol.NoToken || resp.Bonus != protocol.NoToken {
		t.Errorf("no drafts should produce no verdict, got %+v", resp)
	}
	if resp.NPast != 2 {
		t.Errorf("cache should hold all but the last committed token, n_past = %d, want 2", resp.NPast)
	}
	if len(resp.Positions) != 1 {
		t.Fatalf("want the one distribution after the last committed token, got %d", len(resp.Positions))
	}
	p := resp.Positions[0]
	if p.Pos != 2 || p.After != 12 || p.Decides != protocol.DecidesNone || p.Top1 != 13 {
		t.Errorf("position = %+v, want {pos 2 after 12 decides -1 top1 13}", p)
	}
	if got := ids(core.seqs[0]); got != "[10 11]" {
		t.Errorf("cache holds %s, want [10 11]", got)
	}
	if core.logits != 1 {
		t.Errorf("asked for %d distributions during prefill, want 1", core.logits)
	}
}

func TestAllDraftsAcceptedGivesBonus(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11})

	resp, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 1, Committed: []int32{11}, Drafts: []int32{12, 13}})
	if err != nil {
		t.Fatal(err)
	}

	if resp.Accepted != 2 || resp.RejectAt != protocol.RejectNone || resp.Correction != protocol.NoToken || resp.Bonus != 14 {
		t.Errorf("verdict = %+v, want 2 accepted, no rejection, bonus 14", resp)
	}
	if resp.NPast != 4 {
		t.Errorf("n_past = %d, want 4 (10, 11 and both drafts)", resp.NPast)
	}
	want := []protocol.Position{
		{Pos: 1, After: 11, Decides: 0, Top1: 12, Top2: 1012},
		{Pos: 2, After: 12, Decides: 1, Top1: 13, Top2: 1013},
		{Pos: 3, After: 13, Decides: protocol.DecidesNone, Top1: 14, Top2: 1014},
	}
	if len(resp.Positions) != len(want) {
		t.Fatalf("got %d positions, want %d", len(resp.Positions), len(want))
	}
	for i := range want {
		got, w := resp.Positions[i], want[i]
		if got.Pos != w.Pos || got.After != w.After || got.Decides != w.Decides || got.Top1 != w.Top1 || got.Top2 != w.Top2 {
			t.Errorf("position %d = %+v, want %+v", i, got, w)
		}
	}
	if got := ids(core.seqs[0]); got != "[10 11 12 13]" {
		t.Errorf("cache holds %s, want [10 11 12 13]", got)
	}
}

func TestRejectedDraftKeepsOnlyTheAcceptedPrefix(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11})

	resp, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 1, Committed: []int32{11}, Drafts: []int32{12, 99, 13}})
	if err != nil {
		t.Fatal(err)
	}

	if resp.Accepted != 1 || resp.RejectAt != 1 || resp.Correction != 13 || resp.Bonus != protocol.NoToken {
		t.Errorf("verdict = %+v, want 1 accepted, rejected at 1, correction 13, no bonus", resp)
	}
	if resp.NPast != 3 {
		t.Errorf("n_past = %d, want 3 (10, 11 and the one accepted draft)", resp.NPast)
	}
	if got := ids(core.seqs[0]); got != "[10 11 12]" {
		t.Errorf("cache holds %s, want [10 11 12]: the rejected drafts must be dropped", got)
	}

	// The next round leads with the correction and continues exactly where a
	// clean run would.
	next, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: resp.NPast, Committed: []int32{resp.Correction}, Drafts: []int32{14, 15}})
	if err != nil {
		t.Fatal(err)
	}
	if next.Accepted != 2 || next.Bonus != 16 || next.NPast != 6 {
		t.Errorf("after the correction: %+v, want 2 accepted, bonus 16, n_past 6", next)
	}
}

func TestFirstDraftRejected(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11})

	resp, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 1, Committed: []int32{11}, Drafts: []int32{99}})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Accepted != 0 || resp.RejectAt != 0 || resp.Correction != 12 || resp.Bonus != protocol.NoToken {
		t.Errorf("verdict = %+v, want 0 accepted, rejected at 0, correction 12", resp)
	}
	if resp.NPast != 2 {
		t.Errorf("n_past = %d, want 2 (the prompt)", resp.NPast)
	}
}

func TestNothingIsDecodedTwice(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11})
	rounds := [][]int32{{12, 99, 13}, {14}, {16, 17}}
	nPast, correction := 1, int32(11)
	for _, drafts := range rounds {
		resp, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: nPast, Committed: []int32{correction}, Drafts: drafts})
		if err != nil {
			t.Fatal(err)
		}
		nPast = resp.NPast
		correction = resp.Bonus
		if resp.RejectAt >= 0 {
			correction = resp.Correction
		}
	}

	want := []string{
		"decode 0 @0 [10 11] logits from 1",
		"truncate 0 -> 1",
		"decode 0 @1 [11 12 99 13] logits from 0",
		"truncate 0 -> 3",
		"decode 0 @3 [13 14] logits from 0",
		"truncate 0 -> 5",
		"decode 0 @5 [15 16 17] logits from 0",
		"truncate 0 -> 8",
	}
	if !reflect.DeepEqual(core.calls, want) {
		t.Errorf("model calls:\n got %v\nwant %v", core.calls, want)
	}
	if got := ids(core.seqs[0]); got != "[10 11 12 13 14 15 16 17]" {
		t.Errorf("cache holds %s", got)
	}
	// distributions requested: 1 for the prefill, then one per draft plus a
	// bonus each round
	if core.logits != 1+4+2+3 {
		t.Errorf("requested %d distributions, want 10", core.logits)
	}
}

func TestCallerRollbackTruncatesTheCache(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11, 12})

	// the caller decides the third token was something else after all
	resp, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 1, Committed: []int32{11, 20}, Drafts: []int32{21}})
	if err != nil {
		t.Fatal(err)
	}
	if resp.Accepted != 1 || resp.Bonus != 22 || resp.NPast != 4 {
		t.Errorf("verdict = %+v, want 1 accepted, bonus 22, n_past 4", resp)
	}
	if got := ids(core.seqs[0]); got != "[10 11 20 21]" {
		t.Errorf("cache holds %s, want [10 11 20 21]", got)
	}
}

func TestNPastBeyondTheCacheIsOutOfSync(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11})
	before := ids(core.seqs[0])

	_, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 5, Committed: []int32{11}, Drafts: []int32{12}})
	if !isErr(err, ErrOutOfSync) {
		t.Fatalf("err = %v, want ErrOutOfSync", err)
	}
	if got := ids(core.seqs[0]); got != before {
		t.Errorf("a rejected request changed the cache: %s", got)
	}
	if core.calls[len(core.calls)-1] != "truncate 0 -> 1" {
		t.Errorf("a rejected request touched the model: %v", core.calls)
	}
}

func TestRefusedRequestDoesNotEvict(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "a", []int32{10, 11})
	prefill(t, svc, "b", []int32{20, 21})

	// an unknown session that claims a cache is refused without being created
	_, err := svc.Verify(&protocol.VerifyRequest{Session: "zzz", NPast: 3, Committed: []int32{1}})
	if !isErr(err, ErrOutOfSync) {
		t.Fatalf("unknown session with n_past: err = %v, want ErrOutOfSync", err)
	}
	// so is an evicted session coming back with a stale n_past
	prefill(t, svc, "c", []int32{30, 31}) // the cache is full: a, the least recently used, goes
	_, err = svc.Verify(&protocol.VerifyRequest{Session: "a", NPast: 1, Committed: []int32{11}})
	if !isErr(err, ErrOutOfSync) {
		t.Fatalf("evicted session: err = %v, want ErrOutOfSync", err)
	}

	// neither refusal cost a live session its cache
	if resp, err := svc.Verify(&protocol.VerifyRequest{Session: "b", NPast: 1, Committed: []int32{21}, Drafts: []int32{22}}); err != nil || resp.Bonus != 23 {
		t.Errorf("b lost its cache: %+v, %v", resp, err)
	}
	if resp, err := svc.Verify(&protocol.VerifyRequest{Session: "c", NPast: 1, Committed: []int32{31}}); err != nil || resp.NPast != 1 {
		t.Errorf("c lost its cache: %+v, %v", resp, err)
	}
	if svc.Sessions() != 2 {
		t.Errorf("%d sessions cached, want 2", svc.Sessions())
	}
}

func TestContextFull(t *testing.T) {
	core := newFakeCore(5, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11, 12, 13}) // holds 3

	// 3 held + 1 committed + 2 drafts = 6 > 5
	_, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 3, Committed: []int32{13}, Drafts: []int32{14, 15}})
	if !isErr(err, ErrContextFull) {
		t.Fatalf("err = %v, want ErrContextFull", err)
	}
	if got := ids(core.seqs[0]); got != "[10 11 12]" {
		t.Errorf("cache changed to %s", got)
	}

	// 3 held + 1 committed + 1 draft = 5 fits
	resp, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 3, Committed: []int32{13}, Drafts: []int32{14}})
	if err != nil {
		t.Fatalf("the largest fitting request failed: %v", err)
	}
	if resp.NPast != 5 {
		t.Errorf("n_past = %d, want 5", resp.NPast)
	}
}

func TestInvalidRequests(t *testing.T) {
	cases := map[string]*protocol.VerifyRequest{
		"no session":      {NPast: 0, Committed: []int32{1}},
		"no committed":    {Session: "s", Drafts: []int32{1}},
		"negative n_past": {Session: "s", NPast: -1, Committed: []int32{1}},
		"too many drafts": {Session: "s", Committed: []int32{1}, Drafts: make([]int32, 3)},
		"nothing at all":  {},
	}
	for name, req := range cases {
		core := newFakeCore(100, chain)
		svc := NewService(core, 2, 2)
		_, err := svc.Verify(req)
		if !isErr(err, ErrInvalid) {
			t.Errorf("%s: err = %v, want ErrInvalid", name, err)
		}
		if len(core.calls) != 0 {
			t.Errorf("%s: touched the model: %v", name, core.calls)
		}
	}
}

func TestSessionsAreEvictedLeastRecentlyUsedFirst(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "a", []int32{10, 11})
	prefill(t, svc, "b", []int32{20, 21})
	// touch a, so b is now the least recently used
	if _, err := svc.Verify(&protocol.VerifyRequest{Session: "a", NPast: 1, Committed: []int32{11}, Drafts: []int32{12}}); err != nil {
		t.Fatal(err)
	}
	prefill(t, svc, "c", []int32{30, 31})

	if svc.Sessions() != 2 {
		t.Errorf("%d sessions cached, want 2", svc.Sessions())
	}
	// a kept its state ...
	resp, err := svc.Verify(&protocol.VerifyRequest{Session: "a", NPast: 3, Committed: []int32{13}, Drafts: []int32{14}})
	if err != nil {
		t.Fatalf("a should have survived: %v", err)
	}
	if resp.Bonus != 15 {
		t.Errorf("a's bonus = %d, want 15", resp.Bonus)
	}
	// ... and b did not
	_, err = svc.Verify(&protocol.VerifyRequest{Session: "b", NPast: 1, Committed: []int32{21}})
	if !isErr(err, ErrOutOfSync) {
		t.Fatalf("b should have been evicted, err = %v", err)
	}
	resp, err = svc.Verify(&protocol.VerifyRequest{Session: "b", Committed: []int32{20, 21}})
	if err != nil || resp.NPast != 1 {
		t.Fatalf("b should restart empty: resp %+v, err %v", resp, err)
	}
	if !hasCall(core.calls, "clear 1") && !hasCall(core.calls, "clear 0") {
		t.Errorf("the evicted session's cache was not cleared: %v", core.calls)
	}
}

func TestEachSessionHasItsOwnCache(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "a", []int32{10, 11})
	prefill(t, svc, "b", []int32{50, 51})

	ra, _ := svc.Verify(&protocol.VerifyRequest{Session: "a", NPast: 1, Committed: []int32{11}, Drafts: []int32{12}})
	rb, _ := svc.Verify(&protocol.VerifyRequest{Session: "b", NPast: 1, Committed: []int32{51}, Drafts: []int32{52}})
	if ra.Bonus != 13 || rb.Bonus != 53 {
		t.Errorf("a bonus %d, b bonus %d; want 13 and 53", ra.Bonus, rb.Bonus)
	}
	if ids(core.seqs[0]) != "[10 11 12]" || ids(core.seqs[1]) != "[50 51 52]" {
		t.Errorf("caches: %s and %s", ids(core.seqs[0]), ids(core.seqs[1]))
	}
}

func TestDecodeErrorIsReported(t *testing.T) {
	core := newFakeCore(100, chain)
	svc := NewService(core, 2, 16)
	prefill(t, svc, "s", []int32{10, 11})

	core.err = errors.New("boom")
	_, err := svc.Verify(&protocol.VerifyRequest{Session: "s", NPast: 1, Committed: []int32{11}, Drafts: []int32{12}})
	if err == nil || !strings.Contains(err.Error(), "boom") || isErr(err, ErrInvalid) {
		t.Fatalf("err = %v, want the model's error wrapped", err)
	}
}

func hasCall(calls []string, want string) bool {
	for _, c := range calls {
		if c == want {
			return true
		}
	}
	return false
}

func isErr(err, target error) bool { return err != nil && errors.Is(err, target) }
