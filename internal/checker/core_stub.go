//go:build !llama

package checker

import "errors"

// NewLlamaCore is only available in a build with the `llama` tag, which `make`
// uses for the checker: it needs the llama.cpp headers and libllama.so.
func NewLlamaCore(model string, ctxLen, maxSeq, threads int, kvType, backendDir string) (Core, error) {
	return nil, errors.New("this binary was built without llama support; build it with `make bin/mtp-checker`")
}
