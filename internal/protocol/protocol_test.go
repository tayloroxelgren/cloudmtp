package protocol

import (
	"encoding/json"
	"reflect"
	"testing"
)

func mustJSON(t *testing.T, v any) []byte {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	return raw
}

func TestRoundTrip(t *testing.T) {
	in := &VerifyRequest{
		Session:   "s1",
		NPast:     41,
		Committed: []int32{2, 818},
		Drafts:    []int32{5279, 529},
	}
	raw := mustJSON(t, in)
	var got VerifyRequest
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(in, &got) {
		t.Fatalf("round trip changed the request:\n got %+v\nwant %+v", got, *in)
	}

	want := `{"session":"s1","n_past":41,"committed":[2,818],"drafts":[5279,529]}`
	if string(raw) != want {
		t.Fatalf("request JSON\n got %s\nwant %s", raw, want)
	}
}

func TestResponseFieldsAlwaysPresent(t *testing.T) {
	// Whatever a checker fills in, the fields the orchestrator validates are
	// always in the JSON, so a checker built on fixtures needs no special care.
	raw := mustJSON(t, &VerifyResponse{Session: "s1"})
	var keys map[string]json.RawMessage
	if err := json.Unmarshal(raw, &keys); err != nil {
		t.Fatal(err)
	}
	for _, k := range []string{"session", "accepted", "reject_at", "correction", "bonus", "n_past", "positions", "checker_ms"} {
		if _, ok := keys[k]; !ok {
			t.Errorf("%q missing from %s", k, raw)
		}
	}
}

func TestRejectionJSON(t *testing.T) {
	in := &VerifyResponse{
		Session:    "s1",
		Accepted:   1,
		RejectAt:   1,
		Correction: 236761,
		Bonus:      NoToken,
		NPast:      7,
		Positions: []Position{{
			Pos: 6, After: 9079, Decides: 1,
			Top1: 236761, Top1Logprob: -0.003, Top2: 236764, Top2Logprob: -5.7,
		}},
	}
	want := `{"session":"s1","accepted":1,"reject_at":1,"correction":236761,"bonus":-1,"n_past":7,` +
		`"positions":[{"pos":6,"after":9079,"decides":1,"top1":236761,"top1_logprob":-0.003,` +
		`"top2":236764,"top2_logprob":-5.7}],"checker_ms":0}`
	if got := string(mustJSON(t, in)); got != want {
		t.Fatalf("response JSON\n got %s\nwant %s", got, want)
	}
}

func TestRoundResponseEmbedsVerdict(t *testing.T) {
	in := &RoundResponse{
		VerifyResponse: VerifyResponse{Session: "s1", Accepted: 2, RejectAt: RejectNone, Correction: NoToken, Bonus: 7, NPast: 12},
		Round:          3,
		Emitted:        []int32{1, 2, 7},
	}
	raw := mustJSON(t, in)
	// the verdict's fields sit at the top level, so the checker's response and
	// the orchestrator's are the same JSON with two additions
	want := `{"session":"s1","accepted":2,"reject_at":-1,"correction":-1,"bonus":7,` +
		`"n_past":12,"positions":null,"checker_ms":0,"round":3,"emitted":[1,2,7]}`
	if string(raw) != want {
		t.Fatalf("round JSON\n got %s\nwant %s", raw, want)
	}

	var back RoundResponse
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if back.Bonus != 7 || back.Round != 3 || len(back.Emitted) != 3 {
		t.Fatalf("decoded %+v", back)
	}
}
