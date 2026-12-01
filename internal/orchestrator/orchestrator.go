// Package orchestrator is mtp-server, the draft client's endpoint. It performs
// no inference: it forwards each round to the checker, which owns the session
// state, returns the verdict unchanged and keeps per-session stats for polling.
package orchestrator

import (
	"context"
	"encoding/json"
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

// maxTracked bounds the stats kept; the least recently seen session goes first.
const maxTracked = 1024

type server struct {
	checker string
	client  *http.Client

	mu    sync.Mutex
	stats map[string]*entry
	tick  int
}

type entry struct {
	protocol.Status
	seen int
}

// NewHandler serves the orchestrator in front of the checker at checkerURL:
//
//	POST /verify            protocol.Request -> protocol.Verdict, as the checker answers it
//	GET  /status?session=s  []protocol.Status, every session when s is empty
//	GET  /health            {"ok":true,"checker":"ok"}
//
// The checker's errors pass through with their status; 502 means it could not
// be reached or answered garbage. A round has no time limit, since a long prompt
// takes minutes to prefill; a client that gives up can resend the request.
func NewHandler(checkerURL string) (http.Handler, error) {
	if u, err := url.Parse(checkerURL); err != nil || u.Scheme == "" || u.Host == "" {
		return nil, fmt.Errorf("checker address %q: want http://host:port", checkerURL)
	}
	s := &server{checker: strings.TrimRight(checkerURL, "/"), client: &http.Client{}, stats: map[string]*entry{}}
	mux := http.NewServeMux()
	mux.HandleFunc("POST /verify", s.verify)
	mux.HandleFunc("GET /status", s.status)
	mux.HandleFunc("GET /health", s.health)
	return mux, nil
}

func (s *server) verify(w http.ResponseWriter, r *http.Request) {
	req, _ := http.NewRequestWithContext(r.Context(), http.MethodPost, s.checker+"/verify", r.Body)
	req.Header.Set("Content-Type", "application/json")
	resp, err := s.client.Do(req)
	if err != nil {
		protocol.WriteError(w, http.StatusBadGateway, "checker: "+err.Error())
		return
	}
	defer resp.Body.Close()
	raw, err := io.ReadAll(resp.Body)
	var v protocol.Verdict
	if err == nil && resp.StatusCode == http.StatusOK {
		err = json.Unmarshal(raw, &v)
	}
	if err != nil {
		protocol.WriteError(w, http.StatusBadGateway, "checker: "+err.Error())
		return
	}
	if resp.StatusCode == http.StatusOK {
		s.record(&v)
	}
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(resp.StatusCode)
	_, _ = w.Write(raw)
}

func (s *server) record(v *protocol.Verdict) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.tick++
	e := s.stats[v.Session]
	if e != nil && e.Last.NPast == v.NPast && e.Last.CheckerMS == v.CheckerMS {
		return // the checker answered a resent request again
	}
	if e == nil {
		if len(s.stats) >= maxTracked {
			var oldest *entry
			for _, o := range s.stats {
				if oldest == nil || o.seen < oldest.seen {
					oldest = o
				}
			}
			delete(s.stats, oldest.Session)
		}
		e = &entry{Status: protocol.Status{Session: v.Session}}
		s.stats[v.Session] = e
	}
	e.Rounds++
	e.TokensEmitted += len(v.Emitted)
	e.Last, e.seen = v, s.tick
}

func (s *server) status(w http.ResponseWriter, r *http.Request) {
	id := r.URL.Query().Get("session")
	out := []protocol.Status{}
	s.mu.Lock()
	for k, e := range s.stats {
		if id == "" || k == id {
			out = append(out, e.Status)
		}
	}
	s.mu.Unlock()
	sort.Slice(out, func(i, j int) bool { return out[i].Session < out[j].Session })
	protocol.WriteJSON(w, http.StatusOK, out)
}

func (s *server) health(w http.ResponseWriter, r *http.Request) {
	ctx, cancel := context.WithTimeout(r.Context(), 2*time.Second)
	defer cancel()
	checker := "ok"
	req, _ := http.NewRequestWithContext(ctx, http.MethodGet, s.checker+"/health", nil)
	if resp, err := s.client.Do(req); err != nil {
		checker = err.Error()
	} else {
		resp.Body.Close()
		if resp.StatusCode != http.StatusOK {
			checker = resp.Status
		}
	}
	protocol.WriteJSON(w, http.StatusOK, map[string]any{"ok": true, "checker": checker})
}
