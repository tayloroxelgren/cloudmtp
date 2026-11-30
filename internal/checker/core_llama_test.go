//go:build llama

package checker

import (
	"math"
	"os"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// These tests run against the real model. They need a .gguf in MTP_MODEL and,
// unless the backend libraries sit next to the test binary, the llama.cpp build
// directory in MTP_BACKEND_DIR. `make integration` sets both.
//
// The model is only asserted on steps it is sure about. Elsewhere its top
// candidates are within a fraction of a logprob of each other, and which one
// wins depends on the shape of the batch, so those steps are compared only
// between identical batches.

// "<bos>The capital of France is" and two continuations the model is sure of:
// " Paris" then "." (logprob about -0.003 each), the same as llama-server gives.
var (
	parisPrompt = []int32{2, 818, 5279, 529, 7001, 563}
	paris       = int32(9079)
	period      = int32(236761)
)

func newRealCore(t *testing.T) Core {
	t.Helper()
	model := os.Getenv("MTP_MODEL")
	if model == "" {
		t.Skip("set MTP_MODEL to a .gguf to run against the real model")
	}
	core, err := NewLlamaCore(model, 4096, 4, 4, "q8_0", os.Getenv("MTP_BACKEND_DIR"))
	if err != nil {
		t.Fatalf("cannot load the model: %v", err)
	}
	t.Cleanup(core.Close)
	return core
}

func verify(t *testing.T, svc *Service, req *protocol.VerifyRequest) *protocol.VerifyResponse {
	t.Helper()
	resp, err := svc.Verify(req)
	if err != nil {
		t.Fatalf("session %q (n_past %d): %v", req.Session, req.NPast, err)
	}
	return resp
}

func assertLogprobNear(t *testing.T, name string, got, want float32, tolerance float64) {
	t.Helper()
	if math.Abs(float64(got-want)) > tolerance {
		t.Errorf("%s logprob = %.4f, want about %.4f (within %g)", name, got, want, tolerance)
	}
}

func assertSureOfParis(t *testing.T, where string, r *protocol.VerifyResponse) {
	t.Helper()
	if r.Accepted != 1 || r.RejectAt != protocol.RejectNone || r.Bonus != period || r.NPast != 7 {
		t.Errorf("%s: %+v", where, r)
	}
	if len(r.Positions) != 2 || r.Positions[0].After != 563 || r.Positions[0].Top1 != paris || r.Positions[1].Decides != protocol.DecidesNone {
		t.Errorf("%s: positions %+v", where, r.Positions)
	}
	if r.Positions[0].Top1Logprob < -0.5 || r.Positions[1].Top1Logprob < -0.5 {
		t.Errorf("%s: the model should be sure here, logprobs are %.3f and %.3f", where,
			r.Positions[0].Top1Logprob, r.Positions[1].Top1Logprob)
	}
}

func TestLlamaRounds(t *testing.T) {
	svc := NewService(newRealCore(t), 4, 16)

	// Two sessions play the same opening, interleaved: the prompt and the first
	// draft go through in one batch.
	a1 := verify(t, svc, &protocol.VerifyRequest{Session: "a", Committed: parisPrompt, Drafts: []int32{paris}})
	b1 := verify(t, svc, &protocol.VerifyRequest{Session: "b", Committed: parisPrompt, Drafts: []int32{paris}})
	assertSureOfParis(t, "a, first round", a1)
	assertSureOfParis(t, "b, first round", b1)
	assertLogprobNear(t, `" Paris" (a vs b)`, a1.Positions[0].Top1Logprob, b1.Positions[0].Top1Logprob, 1e-3)

	// a drafts " Paris" again, which cannot follow " Paris.": rejected, and the
	// correction is whatever the model prefers there.
	a2 := verify(t, svc, &protocol.VerifyRequest{Session: "a", NPast: 7, Committed: []int32{period}, Drafts: []int32{paris}})
	if a2.Accepted != 0 || a2.RejectAt != 0 || a2.Bonus != protocol.NoToken || a2.NPast != 8 || a2.Correction != a2.Positions[0].Top1 {
		t.Errorf("wrong draft after \" Paris.\": %+v", a2)
	}

	// b proposes exactly that correction and gets it accepted.
	b2 := verify(t, svc, &protocol.VerifyRequest{Session: "b", NPast: 7, Committed: []int32{period}, Drafts: []int32{a2.Correction}})
	if b2.Accepted != 1 || b2.RejectAt != protocol.RejectNone || b2.NPast != 9 {
		t.Errorf("the correction proposed as a draft: %+v", b2)
	}

	// Both now decode the same batch over what should be the same cache: a
	// dropped its rejected draft, b rolls its accepted one back. The results must
	// match, which they would not if either truncation left the cache wrong.
	a3 := verify(t, svc, &protocol.VerifyRequest{Session: "a", NPast: 8, Committed: []int32{a2.Correction}, Drafts: []int32{paris}})
	b3 := verify(t, svc, &protocol.VerifyRequest{Session: "b", NPast: 8, Committed: []int32{a2.Correction}, Drafts: []int32{paris}})
	if len(a3.Positions) != 2 || len(b3.Positions) != 2 || a3.NPast != b3.NPast || a3.Accepted != b3.Accepted {
		t.Fatalf("same batch, different shape of answer:\n a: %+v\n b: %+v", a3, b3)
	}
	for i := range a3.Positions {
		if a3.Positions[i].Top1 != b3.Positions[i].Top1 || a3.Positions[i].Top2 != b3.Positions[i].Top2 {
			t.Errorf("position %d: a sees (%d, %d), b sees (%d, %d)", i,
				a3.Positions[i].Top1, a3.Positions[i].Top2, b3.Positions[i].Top1, b3.Positions[i].Top2)
		}
		assertLogprobNear(t, "rolled-back vs clean cache", a3.Positions[i].Top1Logprob, b3.Positions[i].Top1Logprob, 1e-3)
	}

	// The same sure steps as one longer draft.
	c := verify(t, svc, &protocol.VerifyRequest{Session: "c", Committed: parisPrompt, Drafts: []int32{paris, period}})
	if c.Accepted != 2 || c.RejectAt != protocol.RejectNone || c.NPast != 8 || c.Bonus == protocol.NoToken {
		t.Errorf("two drafts in one batch: %+v", c)
	}
	assertLogprobNear(t, `" Paris" (batch of 8 vs batch of 7)`, c.Positions[0].Top1Logprob, a1.Positions[0].Top1Logprob, 0.05)
	assertLogprobNear(t, `"." (batch of 8 vs batch of 7)`, c.Positions[1].Top1Logprob, a1.Positions[1].Top1Logprob, 0.05)
}

func TestLlamaLongPrefillIsChunked(t *testing.T) {
	svc := NewService(newRealCore(t), 4, 16)

	// 520 tokens: more than one ubatch (512) for the default context.
	pattern := []int32{818, 5279, 529, 7001, 563}
	long := []int32{2}
	for len(long) < 520 {
		long = append(long, pattern[len(long)%len(pattern)])
	}

	whole := verify(t, svc, &protocol.VerifyRequest{Session: "whole", Committed: long})
	if whole.NPast != len(long)-1 || len(whole.Positions) != 1 {
		t.Fatalf("prefill of %d tokens: n_past %d, %d positions", len(long), whole.NPast, len(whole.Positions))
	}

	// The same text fed in two pieces.
	pieces := verify(t, svc, &protocol.VerifyRequest{Session: "pieces", Committed: long[:100]})
	pieces = verify(t, svc, &protocol.VerifyRequest{Session: "pieces", NPast: pieces.NPast, Committed: long[99:]})
	if pieces.NPast != whole.NPast {
		t.Fatalf("two-piece prefill ends at n_past %d, want %d", pieces.NPast, whole.NPast)
	}
	if pieces.Positions[0].Top1 != whole.Positions[0].Top1 {
		t.Errorf("after the same %d tokens: top1 %d in one piece, %d in two", len(long), whole.Positions[0].Top1, pieces.Positions[0].Top1)
	}
	assertLogprobNear(t, "long prefill (one piece vs two)", pieces.Positions[0].Top1Logprob, whole.Positions[0].Top1Logprob, 0.05)
}

func TestLlamaSessionsAreIndependentAndEvicted(t *testing.T) {
	svc := NewService(newRealCore(t), 2, 16)

	a := verify(t, svc, &protocol.VerifyRequest{Session: "a", Committed: parisPrompt, Drafts: []int32{paris}})
	verify(t, svc, &protocol.VerifyRequest{Session: "b", Committed: parisPrompt, Drafts: []int32{paris}})
	// a third session evicts the least recently used one, which is a
	c := verify(t, svc, &protocol.VerifyRequest{Session: "c", Committed: parisPrompt, Drafts: []int32{paris}})
	assertSureOfParis(t, "c, first round", c)
	if svc.Sessions() != 2 {
		t.Fatalf("%d sessions cached, want 2", svc.Sessions())
	}
	if _, err := svc.Verify(&protocol.VerifyRequest{Session: "a", NPast: a.NPast, Committed: []int32{period}, Drafts: []int32{paris}}); !isErr(err, ErrOutOfSync) {
		t.Fatalf("session a should have been evicted, err = %v", err)
	}
	// b is still there and still consistent
	again := verify(t, svc, &protocol.VerifyRequest{Session: "b", NPast: 7, Committed: []int32{period}})
	if again.NPast != 7 || len(again.Positions) != 1 {
		t.Errorf("session b: %+v", again)
	}
	// a starts over from nothing and works
	fresh := verify(t, svc, &protocol.VerifyRequest{Session: "a", Committed: parisPrompt, Drafts: []int32{paris}})
	assertSureOfParis(t, "a after eviction", fresh)
}
