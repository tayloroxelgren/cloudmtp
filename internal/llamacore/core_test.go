//go:build llama

package llamacore

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"github.com/tayloroxelgren/cloudmtp/internal/checker"
	"github.com/tayloroxelgren/cloudmtp/internal/protocol"
)

// These run the checker on the real model in MTP_MODEL (`make integration`).
// They assert only on steps the model is sure of: elsewhere its top candidates
// are close enough that the winner depends on the shape of the batch.

var (
	prompt = []int32{2, 818, 5279, 529, 7001, 563} // "<bos>The capital of France is"
	paris  = int32(9079)                           // " Paris", then "."
	period = int32(236761)
)

func newService(t *testing.T, sessions int) *checker.Service {
	t.Helper()
	model := os.Getenv("MTP_MODEL")
	if model == "" {
		t.Skip("set MTP_MODEL to a .gguf")
	}
	core, err := New(model, 4096, sessions, 5, 4, "q8_0", os.Getenv("MTP_BACKEND_DIR"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(core.Close)
	return checker.NewService(core, sessions, 4)
}

func round(t *testing.T, svc *checker.Service, session string, committed, drafts []int32) *protocol.Verdict {
	t.Helper()
	v, err := svc.Verify(&protocol.Request{Session: session, Committed: committed, Drafts: drafts})
	if err != nil {
		t.Fatalf("%s: %v", session, err)
	}
	return v
}

func TestRoundsAndEviction(t *testing.T) {
	svc := newService(t, 2)

	if v := round(t, svc, "a", prompt, nil); fmt.Sprint(v.Emitted) != fmt.Sprint([]int32{paris}) || v.NPast != 6 {
		t.Errorf("prompt only: %+v, want \" Paris\"", v)
	}
	// "." is right, " Paris" again is not
	if v := round(t, svc, "a", nil, []int32{period, paris}); v.Accepted != 1 || v.Emitted[0] != period || v.NPast != 8 {
		t.Errorf("one right draft, one wrong: %+v", v)
	}
	// the same text as one batch
	if v := round(t, svc, "b", prompt, []int32{paris, period}); v.Accepted != 2 || v.NPast != 8 {
		t.Errorf("prompt and drafts in one batch: %+v", v)
	}
	// a third session evicts a and reuses its sequence from scratch
	if v := round(t, svc, "c", prompt, []int32{paris}); v.Accepted != 1 || v.Emitted[1] != period {
		t.Errorf("on a reused sequence: %+v", v)
	}
	if _, err := svc.Verify(&protocol.Request{Session: "a", Drafts: []int32{paris}}); !errors.Is(err, checker.ErrUnknownSession) {
		t.Errorf("a should be evicted: %v", err)
	}
}

func TestPiecesMatchOneBatch(t *testing.T) {
	svc := newService(t, 2)
	pattern := []int32{818, 5279, 529, 7001, 563}
	long := []int32{2}
	for len(long) < 600 { // more than one 512-token ubatch
		long = append(long, pattern[len(long)%len(pattern)])
	}

	// in pieces, with a rejected draft in between that must leave no trace
	first := round(t, svc, "pieces", long[:100], []int32{0})
	if first.Accepted != 0 {
		t.Fatalf("token 0 accepted as a draft: %+v", first)
	}
	pieces := round(t, svc, "pieces", long[100:], nil)
	// the same tokens in one batch
	whole := append(append(append([]int32{}, long[:100]...), first.Emitted[0]), long[100:]...)
	one := round(t, svc, "one", whole, nil)
	if fmt.Sprint(one.Emitted, one.NPast) != fmt.Sprint(pieces.Emitted, pieces.NPast) {
		t.Fatalf("one batch %+v, pieces %+v", one, pieces)
	}

	drafts := []int32{pattern[0], pattern[1], 99, pattern[3]}
	a, b := round(t, svc, "pieces", nil, drafts), round(t, svc, "one", nil, drafts)
	if fmt.Sprint(a.Accepted, a.Emitted, a.NPast) != fmt.Sprint(b.Accepted, b.Emitted, b.NPast) {
		t.Errorf("the same round over both caches: %+v vs %+v", a, b)
	}
}
