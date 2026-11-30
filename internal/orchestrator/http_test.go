package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

func call(t *testing.T, srv *httptest.Server, method, path, body string) (int, string) {
	t.Helper()
	req, err := http.NewRequest(method, srv.URL+path, strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := srv.Client().Do(req)
	if err != nil {
		t.Fatal(err)
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		t.Fatal(err)
	}
	return res.StatusCode, string(raw)
}

func TestHTTPCheckerSpeaksTheProtocol(t *testing.T) {
	var got protocol.VerifyRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost || r.URL.Path != "/verify" {
			http.NotFound(w, r)
			return
		}
		if err := json.NewDecoder(r.Body).Decode(&got); err != nil {
			t.Errorf("request body: %v", err)
		}
		writeJSON(w, http.StatusOK, map[string]any{
			"session": "s", "accepted": 1, "reject_at": -1, "correction": -1, "bonus": 99,
			"n_past": 5, "positions": []any{}, "checker_ms": 1.5,
		})
	}))
	defer srv.Close()

	c, err := NewHTTPChecker(srv.URL + "/") // a trailing slash is fine
	if err != nil {
		t.Fatal(err)
	}
	want := &protocol.VerifyRequest{Session: "s", NPast: 3, Committed: []int32{13}, Drafts: []int32{14}}
	resp, err := c.Verify(context.Background(), want)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(&got, want) {
		t.Errorf("the checker received %+v, want %+v", got, want)
	}
	if resp.Bonus != 99 || resp.NPast != 5 || resp.CheckerMS != 1.5 {
		t.Errorf("response = %+v", resp)
	}
}

func TestHTTPCheckerErrors(t *testing.T) {
	statuses := map[string]struct {
		code int
		body string
		want []string
	}{
		"refusal":          {http.StatusConflict, `{"error":"session \"s\" holds 0, n_past is 3"}`, []string{"409", "holds 0"}},
		"malformed answer": {http.StatusOK, `<html>oops</html>`, []string{"malformed"}},
		"server error":     {http.StatusInternalServerError, `{"error":"decode failed"}`, []string{"500", "decode failed"}},
	}
	for name, tc := range statuses {
		srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.WriteHeader(tc.code)
			_, _ = io.WriteString(w, tc.body)
		}))
		c, err := NewHTTPChecker(srv.URL)
		if err != nil {
			t.Fatal(err)
		}
		_, err = c.Verify(context.Background(), &protocol.VerifyRequest{Session: "s", Committed: []int32{1}})
		srv.Close()
		if !errors.Is(err, ErrChecker) {
			t.Errorf("%s: err = %v, want ErrChecker", name, err)
			continue
		}
		for _, s := range tc.want {
			if !strings.Contains(err.Error(), s) {
				t.Errorf("%s: error %q does not mention %q", name, err, s)
			}
		}
	}

	closed := httptest.NewServer(http.NotFoundHandler())
	c, _ := NewHTTPChecker(closed.URL)
	closed.Close()
	if _, err := c.Verify(context.Background(), &protocol.VerifyRequest{Session: "s", Committed: []int32{1}}); !errors.Is(err, ErrChecker) {
		t.Errorf("unreachable checker: err = %v, want ErrChecker", err)
	}
	if _, err := NewHTTPChecker("not a url"); err == nil {
		t.Error("a bad checker address should be rejected")
	}
}

func TestHTTPCheckerPing(t *testing.T) {
	up := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/health" {
			http.NotFound(w, r)
			return
		}
		_, _ = io.WriteString(w, `{"ok":true}`)
	}))
	defer up.Close()
	c, _ := NewHTTPChecker(up.URL)
	if err := c.Ping(context.Background()); err != nil {
		t.Errorf("up: %v", err)
	}
	down := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		http.Error(w, "loading", http.StatusServiceUnavailable)
	}))
	defer down.Close()
	c, _ = NewHTTPChecker(down.URL)
	if err := c.Ping(context.Background()); err == nil || !strings.Contains(err.Error(), "503") {
		t.Errorf("down: err = %v, want the status", err)
	}
}

func TestHandlerPlaysRoundsAndCanBePolled(t *testing.T) {
	srv := httptest.NewServer(NewHandler(NewService(&fakeChecker{verify: acceptAll(99)}, 8)))
	defer srv.Close()

	code, raw := call(t, srv, "POST", "/verify", `{"session":"s","committed":[10,11],"drafts":[13]}`)
	if code != http.StatusOK || !strings.Contains(raw, `"round":1`) || !strings.Contains(raw, `"emitted":[13,99]`) || !strings.Contains(raw, `"n_past":3`) {
		t.Fatalf("first round: %d %s", code, raw)
	}

	// the second round only carries the draft
	code, raw = call(t, srv, "POST", "/verify", `{"session":"s","drafts":[14]}`)
	if code != http.StatusOK || !strings.Contains(raw, `"round":2`) || !strings.Contains(raw, `"n_past":5`) {
		t.Fatalf("second round: %d %s", code, raw)
	}

	code, raw = call(t, srv, "GET", "/status?session=s", "")
	want := `"session":"s","n_past":5,"pending":99,"rounds":2,"tokens_emitted":4`
	if code != http.StatusOK || !strings.Contains(raw, want) || !strings.Contains(raw, `"round":2`) {
		t.Errorf("status: %d %s, want it to contain %s", code, raw, want)
	}
	code, raw = call(t, srv, "GET", "/status", "")
	if code != http.StatusOK || !strings.HasPrefix(raw, `[{"session":"s"`) || !strings.HasSuffix(strings.TrimSpace(raw), `}]`) {
		t.Errorf("all sessions: %d %s", code, raw)
	}

	code, raw = call(t, srv, "GET", "/health", "")
	if code != http.StatusOK || !strings.Contains(raw, `"ok":true`) || !strings.Contains(raw, `"checker":"ok"`) || !strings.Contains(raw, `"sessions":1`) {
		t.Errorf("health: %d %s", code, raw)
	}
}

func TestHandlerErrorStatuses(t *testing.T) {
	srv := httptest.NewServer(NewHandler(NewService(&fakeChecker{verify: acceptAll(99)}, 2)))
	defer srv.Close()

	cases := []struct {
		name, body string
		want       int
		mentions   string
	}{
		{"malformed JSON", `{`, http.StatusBadRequest, ""},
		{"unknown field", `{"session":"s","drafts":[1],"nope":1}`, http.StatusBadRequest, "nope"},
		{"nothing committed", `{"session":"s","drafts":[1]}`, http.StatusBadRequest, "committed"},
		{"too many drafts", `{"session":"s","committed":[1],"drafts":[1,2,3]}`, http.StatusBadRequest, "at most 2"},
	}
	for _, tc := range cases {
		code, raw := call(t, srv, "POST", "/verify", tc.body)
		if code != tc.want {
			t.Errorf("%s: %d %s, want %d", tc.name, code, raw, tc.want)
		}
		if tc.mentions != "" && !strings.Contains(raw, tc.mentions) {
			t.Errorf("%s: %s does not mention %q", tc.name, raw, tc.mentions)
		}
	}
}

func TestHandlerReportsTheChecker(t *testing.T) {
	// a checker that refuses: the orchestrator passes the reason on as 502
	refusing := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusConflict)
		_, _ = io.WriteString(w, `{"error":"session \"s\" is not cached but n_past is 3"}`)
	}))
	defer refusing.Close()
	checker, _ := NewHTTPChecker(refusing.URL)
	srv := httptest.NewServer(NewHandler(NewService(checker, 8)))
	defer srv.Close()

	code, raw := call(t, srv, "POST", "/verify", `{"session":"s","drafts":[1],"committed":[1]}`)
	if code != http.StatusBadGateway || !strings.Contains(raw, "not cached") {
		t.Errorf("refused round: %d %s, want 502 with the checker's reason", code, raw)
	}
	code, raw = call(t, srv, "GET", "/health", "")
	if code != http.StatusOK || !strings.Contains(raw, `"ok":true`) || strings.Contains(raw, `"checker":"ok"`) {
		t.Errorf("health with the checker up but refusing rounds: %d %s", code, raw)
	}

	// a checker that is down
	srv2 := httptest.NewServer(NewHandler(NewService(&fakeChecker{verify: acceptAll(99), pingErr: errors.New("down")}, 8)))
	defer srv2.Close()
	if code, raw := call(t, srv2, "GET", "/health", ""); code != http.StatusOK || !strings.Contains(raw, `"checker":"down"`) {
		t.Errorf("health with the checker down: %d %s", code, raw)
	}
}
