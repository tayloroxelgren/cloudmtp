package checker

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// fakeCore is a model whose most likely token after t is t+1 (0 after 90 and
// up, so a wrong draft leads nowhere). It logs every call.
type fakeCore struct {
	ctxLen int
	seqs   map[int][]int32
	calls  []string
	err    error // if set, Decode fails
}

func newFakeCore(ctxLen int) *fakeCore { return &fakeCore{ctxLen: ctxLen, seqs: map[int][]int32{}} }

func (f *fakeCore) CtxLen() int { return f.ctxLen }

func (f *fakeCore) Truncate(seq, n int) error {
	if n < len(f.seqs[seq]) {
		f.calls = append(f.calls, fmt.Sprintf("truncate %d->%d", seq, n))
		f.seqs[seq] = f.seqs[seq][:n]
	}
	return nil
}

func (f *fakeCore) Decode(seq, pos int, tokens []int32, from int) ([]int32, error) {
	f.calls = append(f.calls, fmt.Sprintf("decode %d@%d %v from %d", seq, pos, tokens, from))
	if f.err != nil {
		return nil, f.err
	}
	if pos != len(f.seqs[seq]) {
		return nil, fmt.Errorf("decode at %d, sequence %d holds %d", pos, seq, len(f.seqs[seq]))
	}
	f.seqs[seq] = append(f.seqs[seq], tokens...)
	var out []int32
	for _, t := range tokens[from:] {
		if t >= 90 {
			t = -1
		}
		out = append(out, t+1)
	}
	return out, nil
}

func verify(t *testing.T, svc *Service, session string, committed, drafts []int32) *protocol.Verdict {
	t.Helper()
	v, err := svc.Verify(&protocol.Request{Session: session, Committed: committed, Drafts: drafts})
	if err != nil {
		t.Fatalf("%s %v %v: %v", session, committed, drafts, err)
	}
	return v
}

func TestRounds(t *testing.T) {
	core := newFakeCore(100)
	svc := NewService(core, 2, 4)

	steps := []struct {
		committed, drafts []int32
		accepted          int
		emitted           string
		nPast             int
	}{
		{[]int32{10, 11, 12}, nil, 0, "[13]", 3},    // prompt only: the model's next token
		{nil, []int32{14, 15}, 2, "[14 15 16]", 6},  // all accepted, plus a bonus
		{nil, []int32{17, 99, 19}, 1, "[17 18]", 8}, // rejected at 1, corrected
		{nil, []int32{99}, 0, "[19]", 9},            // rejected at 0
		{[]int32{50, 51}, nil, 0, "[52]", 12},       // new text after the pending token
	}
	for i, st := range steps {
		v := verify(t, svc, "s", st.committed, st.drafts)
		if v.Accepted != st.accepted || fmt.Sprint(v.Emitted) != st.emitted || v.NPast != st.nPast {
			t.Errorf("step %d: %+v, want accepted %d, emitted %s, n_past %d", i, v, st.accepted, st.emitted, st.nPast)
		}
	}

	// every token went into the cache exactly once, and the rejected drafts left
	want := []string{
		"decode 0@0 [10 11 12] from 2",
		"decode 0@3 [13 14 15] from 0",
		"decode 0@6 [16 17 99 19] from 0",
		"truncate 0->8",
		"decode 0@8 [18 99] from 0",
		"truncate 0->9",
		"decode 0@9 [19 50 51] from 2",
	}
	if !reflect.DeepEqual(core.calls, want) {
		t.Errorf("model calls:\n got %q\nwant %q", core.calls, want)
	}
	if got := fmt.Sprint(core.seqs[0]); got != "[10 11 12 13 14 15 16 17 18 19 50 51]" {
		t.Errorf("cache holds %s", got)
	}
}

func TestRefusalsLeaveTheCacheAlone(t *testing.T) {
	core := newFakeCore(6)
	svc := NewService(core, 2, 2)
	verify(t, svc, "s", []int32{10, 11, 12}, nil) // holds 3, 13 pending
	core.calls = nil

	for name, tc := range map[string]struct {
		req  protocol.Request
		want error
	}{
		"no session":      {protocol.Request{Committed: []int32{1}}, ErrInvalid},
		"too many drafts": {protocol.Request{Session: "s", Drafts: []int32{1, 2, 3}}, ErrInvalid},
		"unknown session": {protocol.Request{Session: "new", Drafts: []int32{1}}, ErrUnknownSession},
		"context full":    {protocol.Request{Session: "s", Drafts: []int32{14, 15}, Committed: []int32{1}}, ErrContextFull},
	} {
		if _, err := svc.Verify(&tc.req); !errors.Is(err, tc.want) {
			t.Errorf("%s: err = %v, want %v", name, err, tc.want)
		}
	}
	if len(core.calls) != 0 || svc.find("new") >= 0 {
		t.Errorf("a refused request touched the model or created a session: %q", core.calls)
	}
	// the largest request that fits still works: 3 held + 13 + 2 drafts = 6
	if v := verify(t, svc, "s", nil, []int32{14, 15}); v.NPast != 6 {
		t.Errorf("%+v", v)
	}
}

func TestLeastRecentlyUsedSessionIsEvicted(t *testing.T) {
	core := newFakeCore(100)
	svc := NewService(core, 2, 4)
	verify(t, svc, "a", []int32{10, 11}, nil)
	verify(t, svc, "b", []int32{50, 51}, nil)
	verify(t, svc, "a", nil, []int32{13}) // b is now the least recently used
	verify(t, svc, "c", []int32{70}, nil) // and makes room for c

	if v := verify(t, svc, "a", nil, []int32{15}); fmt.Sprint(v.Emitted) != "[15 16]" {
		t.Errorf("a lost its cache: %+v", v)
	}
	if _, err := svc.Verify(&protocol.Request{Session: "b", Drafts: []int32{52}}); !errors.Is(err, ErrUnknownSession) {
		t.Errorf("b should be gone: %v", err)
	}
	if fmt.Sprint(core.seqs[1]) != "[70]" {
		t.Errorf("c should reuse b's emptied sequence: %v", core.seqs)
	}
	// resending its context brings b back
	if v := verify(t, svc, "b", []int32{50, 51}, []int32{52}); fmt.Sprint(v.Emitted) != "[52 53]" {
		t.Errorf("b after resync: %+v", v)
	}
}

func TestModelFailureDropsTheSession(t *testing.T) {
	core := newFakeCore(100)
	svc := NewService(core, 2, 4)
	verify(t, svc, "s", []int32{10, 11}, nil)
	core.err = errors.New("boom")
	if _, err := svc.Verify(&protocol.Request{Session: "s", Drafts: []int32{12}}); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("err = %v", err)
	}
	core.err = nil
	if _, err := svc.Verify(&protocol.Request{Session: "s", Drafts: []int32{12}}); !errors.Is(err, ErrUnknownSession) {
		t.Errorf("after a failed decode the session must start over: %v", err)
	}
}

func TestHTTP(t *testing.T) {
	srv := httptest.NewServer(NewHandler(NewService(newFakeCore(10), 2, 2)))
	defer srv.Close()

	for _, tc := range []struct{ body, want string }{
		{`{"session":"s","committed":[1,2]}`, `200 {"session":"s","accepted":0,"emitted":[3],"n_past":2,`},
		{`{"session":"s","drafts":[4,9]}`, `200 {"session":"s","accepted":1,"emitted":[4,5],"n_past":4,`},
		{`{`, `400 {"error":`},
		{`{"session":"s","bogus":1}`, `400 {"error":"json: unknown field \"bogus\""}`},
		{`{"session":"s","drafts":[1,2,3]}`, `400 {"error":"invalid request: need a session and at most 2 drafts"}`},
		{`{"session":"t","drafts":[1]}`, `409 {"error":"unknown session \"t\"`},
		{`{"session":"s","committed":[1,2,3,4,5,6]}`, `413 {"error":"context full`},
	} {
		res, err := http.Post(srv.URL+"/verify", "application/json", strings.NewReader(tc.body))
		if err != nil {
			t.Fatal(err)
		}
		raw, _ := io.ReadAll(res.Body)
		res.Body.Close()
		if got := fmt.Sprintf("%d %s", res.StatusCode, raw); !strings.HasPrefix(got, tc.want) {
			t.Errorf("%s:\n got %s\nwant %s...", tc.body, got, tc.want)
		}
	}

	res, err := http.Get(srv.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	raw, _ := io.ReadAll(res.Body)
	res.Body.Close()
	if string(raw) != `{"ctx_len":10,"ok":true}`+"\n" {
		t.Errorf("health: %s", raw)
	}
}
