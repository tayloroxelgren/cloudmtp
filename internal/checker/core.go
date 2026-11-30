package checker

// Distribution is the checker's next-token distribution at one position,
// reduced to its two most likely tokens with their log-probabilities.
type Distribution struct {
	Top1        int32
	Top1Logprob float32
	Top2        int32
	Top2Logprob float32
}

// Core is the model behind the checker: one KV cache per sequence and a batched
// decode. The Service serializes all calls, so a Core need not be safe for
// concurrent use.
type Core interface {
	// CtxLen is the number of tokens a sequence can hold.
	CtxLen() int
	// Len is the number of tokens the sequence holds.
	Len(seq int) int
	// Truncate keeps the first n tokens of the sequence and drops the rest.
	Truncate(seq, n int) error
	// Clear empties the sequence.
	Clear(seq int) error
	// Decode appends tokens to the sequence, the first at position pos, in one
	// batch, and leaves them in the cache. For every token from index logitsFrom
	// on it returns the distribution after that token. Earlier tokens are decoded
	// without that cost.
	Decode(seq, pos int, tokens []int32, logitsFrom int) ([]Distribution, error)
	// Close releases the model.
	Close()
}
