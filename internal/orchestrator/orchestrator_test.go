package orchestrator

import (
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/checker"
	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// countingCore is a model whose most likely token after t is t+1.
type countingCore map[int][]int32

func (c countingCore) CtxLen() int { return 100 }
func (c countingCore) Truncate(seq, n int) error {
	c[seq] = c[seq][:min(n, len(c[seq]))]
	return nil
}
func (c countingCore) Decode(seq, pos int, tokens []int32, from int) ([]int32, error) {
	c[seq] = append(c[seq], tokens...)
	out := make([]int32, 0, len(tokens)-from)
	for _, t := range tokens[from:] {
		out = append(out, t+1)
	}
	return out, nil
}

func call(t *testing.T, srv *httptest.Server, method, path, body string) string {
	t.Helper()
	req, _ := http.NewRequest(method, srv.URL+path, strings.NewReader(body))
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	raw, _ := io.ReadAll(res.Body)
	return fmt.Sprintf("%d %s", res.StatusCode, strings.TrimSpace(string(raw)))
}

func TestRoundsThroughTheCheckerCanBePolled(t *testing.T) {
	chk := httptest.NewServer(checker.NewHandler(checker.NewService(countingCore{}, 2, 4)))
	defer chk.Close()
	srv := httptest.NewServer(mustHandler(t, chk.URL+"/"))
	defer srv.Close()

	for _, tc := range []struct{ body, want string }{
		{`{"session":"s","n_past":0,"committed":[10,11]}`, `200 {"session":"s","accepted":0,"emitted":[12],"n_past":2,`},
		{`{"session":"s","n_past":2,"drafts":[13,14]}`, `200 {"session":"s","accepted":2,"emitted":[13,14,15],"n_past":5,`},
		{`{"session":"s","n_past":5,"drafts":[99]}`, `200 {"session":"s","accepted":0,"emitted":[16],"n_past":6,`},
		{`{"session":"s","n_past":5,"drafts":[99]}`, `200 {"session":"s","accepted":0,"emitted":[16],"n_past":6,`}, // resent: answered again
		{`{"session":"t","n_past":3,"drafts":[1]}`, `409 {"error":"out of sync: session \"t\"`},                    // the checker's errors pass through
		{`{"session":"s","n_past":6,"nope":1}`, `400 {"error":"json: unknown field \"nope\""}`},
	} {
		if got := call(t, srv, "POST", "/verify", tc.body); !strings.HasPrefix(got, tc.want) {
			t.Errorf("%s:\n got %s\nwant %s...", tc.body, got, tc.want)
		}
	}

	got := call(t, srv, "GET", "/status?session=s", "")
	want := `200 [{"session":"s","rounds":3,"tokens_emitted":5,"last":{"session":"s","accepted":0,"emitted":[16],"n_past":6,`
	if !strings.HasPrefix(got, want) {
		t.Errorf("status:\n got %s\nwant %s...", got, want)
	}
	if got := call(t, srv, "GET", "/status?session=t", ""); got != "200 []" {
		t.Errorf("status of a refused session: %s", got)
	}
	if got := call(t, srv, "GET", "/health", ""); got != `200 {"checker":"ok","ok":true}` {
		t.Errorf("health: %s", got)
	}
}

func TestCheckerDown(t *testing.T) {
	chk := httptest.NewServer(http.NotFoundHandler())
	chk.Close()
	srv := httptest.NewServer(mustHandler(t, chk.URL))
	defer srv.Close()

	if got := call(t, srv, "POST", "/verify", `{"session":"s","n_past":0,"committed":[1]}`); !strings.HasPrefix(got, `502 {"error":"checker: `) {
		t.Errorf("verify: %s", got)
	}
	if got := call(t, srv, "GET", "/health", ""); !strings.Contains(got, "connection refused") {
		t.Errorf("health: %s", got)
	}
}

func mustHandler(t *testing.T, checkerURL string) http.Handler {
	t.Helper()
	h, err := NewHandler(checkerURL)
	if err != nil {
		t.Fatal(err)
	}
	return h
}

func TestBadCheckerAddress(t *testing.T) {
	if _, err := NewHandler("localhost:8098"); err == nil {
		t.Error("an address without a scheme should be refused")
	}
}

func TestStatsAreBounded(t *testing.T) {
	s := &server{stats: map[string]*entry{}}
	for i := 0; i <= maxTracked; i++ {
		s.record(&protocol.Verdict{Session: fmt.Sprint(i), NPast: 1})
	}
	if _, ok := s.stats["0"]; len(s.stats) != maxTracked || ok {
		t.Errorf("%d sessions tracked, the oldest still there: %v", len(s.stats), ok)
	}
}
