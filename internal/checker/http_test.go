package checker

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

type client struct {
	t   *testing.T
	srv *httptest.Server
}

func newClient(t *testing.T, svc *Service) *client {
	t.Helper()
	c := &client{t: t, srv: httptest.NewServer(NewHandler(svc))}
	t.Cleanup(c.srv.Close)
	return c
}

func (c *client) do(method, path, body string) (int, string) {
	c.t.Helper()
	req, err := http.NewRequest(method, c.srv.URL+path, strings.NewReader(body))
	if err != nil {
		c.t.Fatal(err)
	}
	req.Header.Set("Content-Type", "application/json")
	res, err := c.srv.Client().Do(req)
	if err != nil {
		c.t.Fatal(err)
	}
	defer res.Body.Close()
	raw, err := io.ReadAll(res.Body)
	if err != nil {
		c.t.Fatal(err)
	}
	if got := res.Header.Get("Content-Type"); got != "application/json" {
		c.t.Errorf("%s %s: Content-Type %q, want application/json", method, path, got)
	}
	return res.StatusCode, string(raw)
}

func (c *client) post(t *testing.T, body string) (*protocol.VerifyResponse, int, string) {
	t.Helper()
	code, raw := c.do(http.MethodPost, "/verify", body)
	var resp protocol.VerifyResponse
	_ = json.Unmarshal([]byte(raw), &resp)
	return &resp, code, raw
}

func TestVerifyOverHTTP(t *testing.T) {
	c := newClient(t, NewService(newFakeCore(100, chain), 2, 16))

	resp, code, raw := c.post(t, `{"session":"s","n_past":0,"committed":[10,11]}`)
	if code != http.StatusOK {
		t.Fatalf("prefill: %d %s", code, raw)
	}
	if resp.NPast != 1 || len(resp.Positions) != 1 || resp.Positions[0].Top1 != 12 {
		t.Errorf("prefill response %s", raw)
	}

	resp, code, raw = c.post(t, `{"session":"s","n_past":1,"committed":[11],"drafts":[12,13]}`)
	if code != http.StatusOK {
		t.Fatalf("round: %d %s", code, raw)
	}
	if resp.Accepted != 2 || resp.RejectAt != protocol.RejectNone || resp.Bonus != 14 || resp.NPast != 4 {
		t.Errorf("round response %s", raw)
	}
	// the verdict carries the per-position detail and the timing
	if len(resp.Positions) != 3 || resp.Positions[2].Decides != protocol.DecidesNone {
		t.Errorf("positions in %s", raw)
	}

	resp, code, raw = c.post(t, `{"session":"s","n_past":4,"committed":[14],"drafts":[99]}`)
	if code != http.StatusOK || resp.Accepted != 0 || resp.RejectAt != 0 || resp.Correction != 15 {
		t.Errorf("rejection: %d %s", code, raw)
	}
}

func TestVerifyErrorStatuses(t *testing.T) {
	c := newClient(t, NewService(newFakeCore(3, chain), 2, 2))
	if _, code, raw := c.post(t, `{"session":"s","n_past":0,"committed":[10,11,12]}`); code != 200 {
		t.Fatalf("prefill: %d %s", code, raw)
	}

	cases := []struct {
		name, body string
		want       int
		mentions   string
	}{
		{"malformed JSON", `{`, http.StatusBadRequest, ""},
		{"unknown field", `{"session":"s","n_past":0,"committed":[1],"bogus":1}`, http.StatusBadRequest, "bogus"},
		{"missing committed", `{"session":"s","n_past":0,"drafts":[1]}`, http.StatusBadRequest, "committed"},
		{"too many drafts", `{"session":"s","n_past":2,"committed":[12],"drafts":[1,2,3]}`, http.StatusBadRequest, "limit"},
		{"n_past beyond the cache", `{"session":"s","n_past":9,"committed":[12],"drafts":[13]}`, http.StatusConflict, "holds 2"},
		{"context full", `{"session":"s","n_past":2,"committed":[12],"drafts":[13]}`, http.StatusRequestEntityTooLarge, "context"},
		{"wrong method", "", http.StatusMethodNotAllowed, ""},
	}
	for _, tc := range cases {
		if tc.name == "wrong method" {
			// the router's own method check answers this, in plain text
			res, err := http.Get(c.srv.URL + "/verify")
			if err != nil {
				t.Fatal(err)
			}
			res.Body.Close()
			if res.StatusCode != tc.want {
				t.Errorf("GET /verify: %d, want %d", res.StatusCode, tc.want)
			}
			continue
		}
		code, raw := c.do(http.MethodPost, "/verify", tc.body)
		if code != tc.want {
			t.Errorf("%s: status %d, want %d (%s)", tc.name, code, tc.want, raw)
		}
		var body struct {
			Error string `json:"error"`
		}
		if err := json.Unmarshal([]byte(raw), &body); err != nil || body.Error == "" {
			t.Errorf("%s: error body %q is not {\"error\":...}", tc.name, raw)
			continue
		}
		if tc.mentions != "" && !strings.Contains(body.Error, tc.mentions) {
			t.Errorf("%s: error %q does not mention %q", tc.name, body.Error, tc.mentions)
		}
	}
}

func TestHealth(t *testing.T) {
	c := newClient(t, NewService(newFakeCore(4096, chain), 4, 16))

	code, raw := c.do(http.MethodGet, "/health", "")
	if code != http.StatusOK || !strings.Contains(raw, `"ok":true`) || !strings.Contains(raw, `"ctx_len":4096`) {
		t.Fatalf("health: %d %s", code, raw)
	}

	if _, code, raw := c.post(t, `{"session":"s","n_past":0,"committed":[10,11]}`); code != 200 {
		t.Fatalf("prefill: %d %s", code, raw)
	}
	if _, raw := c.do(http.MethodGet, "/health", ""); !strings.Contains(raw, `"sessions":1`) {
		t.Errorf("health after one session: %s", raw)
	}
}
