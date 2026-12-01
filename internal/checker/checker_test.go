package checker

import (
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync"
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

func req(session string, nPast int, committed, drafts []int32) *protocol.Request {
	return &protocol.Request{Session: session, NPast: &nPast, Committed: committed, Drafts: drafts}
}

func verify(t *testing.T, svc *Service, session string, nPast int, committed, drafts []int32) *protocol.Verdict {
	t.Helper()
	v, err := svc.Verify(req(session, nPast, committed, drafts))
	if err != nil {
		t.Fatalf("%s %d %v %v: %v", session, nPast, committed, drafts, err)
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
	nPast := 0
	for i, st := range steps {
		v := verify(t, svc, "s", nPast, st.committed, st.drafts)
		if v.Accepted != st.accepted || fmt.Sprint(v.Emitted) != st.emitted || v.NPast != st.nPast {
			t.Errorf("step %d: %+v, want accepted %d, emitted %s, n_past %d", i, v, st.accepted, st.emitted, st.nPast)
		}
		nPast = v.NPast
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
	verify(t, svc, "s", 0, []int32{10, 11, 12}, nil) // holds 3, 13 pending
	core.calls = nil

	for name, tc := range map[string]struct {
		req  *protocol.Request
		want error
	}{
		"no session":         {req("", 0, []int32{1}, nil), ErrInvalid},
		"no n_past":          {&protocol.Request{Session: "s", Drafts: []int32{14}}, ErrInvalid},
		"too many drafts":    {req("s", 3, nil, []int32{1, 2, 3}), ErrInvalid},
		"start without text": {req("new", 0, nil, []int32{1}), ErrInvalid},
		"unknown session":    {req("new", 3, nil, []int32{1}), ErrOutOfSync},
		"n_past behind":      {req("s", 2, nil, []int32{14}), ErrOutOfSync},
		"n_past ahead":       {req("s", 5, nil, []int32{14}), ErrOutOfSync},
		"context full":       {req("s", 3, []int32{1}, []int32{14, 15}), ErrContextFull},
		"restart too long":   {req("s", 0, make([]int32, 7), nil), ErrContextFull},
	} {
		if _, err := svc.Verify(tc.req); !errors.Is(err, tc.want) {
			t.Errorf("%s: err = %v, want %v", name, err, tc.want)
		}
	}
	if len(core.calls) != 0 || svc.find("new") >= 0 {
		t.Errorf("a refused request touched the model or created a session: %q", core.calls)
	}
	// the largest request that fits still works: 3 held + 13 + 2 drafts = 6
	if v := verify(t, svc, "s", 3, nil, []int32{14, 15}); v.NPast != 6 {
		t.Errorf("%+v", v)
	}
}

func TestResentRequestIsAnsweredAgain(t *testing.T) {
	core := newFakeCore(100)
	svc := NewService(core, 2, 4)
	verify(t, svc, "s", 0, []int32{10, 11}, nil)
	first := verify(t, svc, "s", 2, nil, []int32{13, 99})
	calls := len(core.calls)

	// the client lost the answer and sends the same request again
	if again := verify(t, svc, "s", 2, nil, []int32{13, 99}); again != first || len(core.calls) != calls {
		t.Errorf("resent request: %+v (first %+v), %d new model calls", again, first, len(core.calls)-calls)
	}
	// a different request from the old position is out of sync
	if _, err := svc.Verify(req("s", 2, nil, []int32{13})); !errors.Is(err, ErrOutOfSync) {
		t.Errorf("err = %v", err)
	}
	// n_past 0 starts the session over
	if v := verify(t, svc, "s", 0, []int32{40}, []int32{41}); fmt.Sprint(v.Emitted) != "[41 42]" || fmt.Sprint(core.seqs[0]) != "[40 41]" {
		t.Errorf("restart: %+v, cache %v", v, core.seqs[0])
	}
}

func TestSessionsAreEvictedLeastRecentlyUsedFirst(t *testing.T) {
	core := newFakeCore(12) // one cache of 12 tokens shared by the sessions
	svc := NewService(core, 3, 4)
	verify(t, svc, "a", 0, []int32{10, 11}, nil) // holds 2
	verify(t, svc, "b", 0, []int32{50, 51}, nil) // holds 2
	verify(t, svc, "a", 2, nil, []int32{13})     // holds 4; b is now the least recently used
	verify(t, svc, "c", 0, []int32{70}, nil)     // holds 1: three sessions, the most allowed
	verify(t, svc, "d", 0, []int32{80}, nil)     // a fourth evicts b

	if _, err := svc.Verify(req("b", 2, nil, []int32{52})); !errors.Is(err, ErrOutOfSync) {
		t.Errorf("b should be gone: %v", err)
	}
	// a 4 + c 1 + d 6 held: d's next 6 tokens fit only once a and c are gone
	verify(t, svc, "d", 1, nil, []int32{82, 83, 84, 85})
	verify(t, svc, "d", 6, []int32{1, 2, 3, 4, 5}, nil)
	if svc.find("a") >= 0 || svc.find("c") >= 0 || svc.held() != 12 {
		t.Errorf("sessions a %d, c %d, %d tokens held", svc.find("a"), svc.find("c"), svc.held())
	}
}

func TestModelFailureDropsTheSession(t *testing.T) {
	core := newFakeCore(100)
	svc := NewService(core, 2, 4)
	verify(t, svc, "s", 0, []int32{10, 11}, nil)
	core.err = errors.New("boom")
	if _, err := svc.Verify(req("s", 2, nil, []int32{12})); err == nil || !strings.Contains(err.Error(), "boom") {
		t.Fatalf("err = %v", err)
	}
	core.err = nil
	if _, err := svc.Verify(req("s", 2, nil, []int32{12})); !errors.Is(err, ErrOutOfSync) {
		t.Errorf("after a failed decode the session must start over: %v", err)
	}
}

func TestConcurrentSessions(t *testing.T) {
	svc := NewService(newFakeCore(1000), 4, 4)
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(1)
		go func(id string, tok int32) {
			defer wg.Done()
			v, err := svc.Verify(req(id, 0, []int32{tok}, nil))
			for r := 0; r < 20 && err == nil; r++ {
				v, err = svc.Verify(req(id, v.NPast, nil, []int32{v.Emitted[len(v.Emitted)-1] + 1}))
			}
			if err != nil || v.NPast != 41 {
				t.Errorf("%s: %+v, %v", id, v, err)
			}
		}(fmt.Sprint("s", i), int32(i*10))
	}
	wg.Wait()
}

func TestHTTP(t *testing.T) {
	srv := httptest.NewServer(NewHandler(NewService(newFakeCore(10), 2, 2)))
	defer srv.Close()

	for _, tc := range []struct{ body, want string }{
		{`{"session":"s","n_past":0,"committed":[1,2]}`, `200 {"session":"s","accepted":0,"emitted":[3],"n_past":2,`},
		{`{"session":"s","n_past":2,"drafts":[4,9]}`, `200 {"session":"s","accepted":1,"emitted":[4,5],"n_past":4,`},
		{`{`, `400 {"error":`},
		{`{"session":"s","n_past":4,"bogus":1}`, `400 {"error":"json: unknown field \"bogus\""}`},
		{`{"session":"s","drafts":[1]}`, `400 {"error":"invalid request: need a session, n_past and at most 2 drafts"}`},
		{`{"session":"s","n_past":4,"drafts":[` + strings.Repeat("1,", 1<<19) + `1]}`, `400 {"error":"http: request body too large"}`},
		{`{"session":"t","n_past":3,"drafts":[1]}`, `409 {"error":"out of sync: session \"t\" is not cached`},
		{`{"session":"s","n_past":4,"committed":[1,2,3,4,5,6]}`, `413 {"error":"context full`},
	} {
		if got := post(t, srv.URL, tc.body); !strings.HasPrefix(got, tc.want) {
			t.Errorf("%.60s:\n got %s\nwant %s...", tc.body, got, tc.want)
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

	core := newFakeCore(10)
	core.err = errors.New("boom")
	failing := httptest.NewServer(NewHandler(NewService(core, 2, 2)))
	defer failing.Close()
	if got := post(t, failing.URL, `{"session":"s","n_past":0,"committed":[1]}`); !strings.HasPrefix(got, `500 {"error":"session \"s\" dropped: boom"}`) {
		t.Errorf("model failure: %s", got)
	}
}

func post(t *testing.T, url, body string) string {
	t.Helper()
	res, err := http.Post(url+"/verify", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(res.Body)
	return fmt.Sprintf("%d %s", res.StatusCode, raw)
}
