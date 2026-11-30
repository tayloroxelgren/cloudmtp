//go:build llama

package checker

import "github.com/tayloroxelgren/cloudmtp/internal/llamacore"

// llamaCore adapts llamacore.Core to the checker's Core interface.
type llamaCore struct {
	c *llamacore.Core
}

// NewLlamaCore loads the target model through the llama.cpp build the checker
// was compiled against. backendDir, when not empty, is where ggml loads its
// backend libraries from.
func NewLlamaCore(model string, ctxLen, maxSeq, threads int, kvType, backendDir string) (Core, error) {
	c, err := llamacore.New(model, ctxLen, maxSeq, threads, kvType, backendDir)
	if err != nil {
		return nil, err
	}
	return &llamaCore{c: c}, nil
}

func (l *llamaCore) CtxLen() int     { return l.c.CtxLen() }
func (l *llamaCore) Len(seq int) int { return l.c.Len(seq) }
func (l *llamaCore) Close()          { l.c.Close() }

func (l *llamaCore) Truncate(seq, n int) error { return l.c.Truncate(seq, n) }
func (l *llamaCore) Clear(seq int) error       { return l.c.Clear(seq) }

func (l *llamaCore) Decode(seq, pos int, tokens []int32, logitsFrom int) ([]Distribution, error) {
	pairs, err := l.c.Decode(seq, pos, tokens, logitsFrom)
	if err != nil {
		return nil, err
	}
	out := make([]Distribution, len(pairs))
	for i, p := range pairs {
		out[i] = Distribution{
			Top1:        p.Top1,
			Top1Logprob: p.Top1Logprob,
			Top2:        p.Top2,
			Top2Logprob: p.Top2Logprob,
		}
	}
	return out, nil
}
