#!/usr/bin/env python3
"""Run the Phase 1 verify probe against the checker model and report what it shows.

Standard library only. Needs:
  * a llama.cpp build directory that provides libllama.so (see the Makefile)
  * the checker model (.gguf)
  * a llama-server serving that model, for /tokenize, /detokenize and the
    cross-check of the probe's logits against llama-server's own. With --kv other
    than f16, start it with the same KV cache types (-ctk TYPE -ctv TYPE).

Usage:
  run_probe.py --prompt-file prompts/medium.txt                    # verify + timing sweep + cross-check
  run_probe.py --prompt-file prompts/medium.txt --mode selfcheck    # losslessness self-check
  run_probe.py --prompt-file prompts/long.txt --kv q8_0             # same, with a q8_0 KV cache
  run_probe.py --prompt-file prompts/long.txt --mode export --raw results/long.greedy.json

With the cross-check on (the default) the candidate tokens are llama-server's own
greedy continuation of the prompt, so every position should be accepted and the
probe's distributions should agree with what the server reported for the same tokens.
"""

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PROBE = os.path.join(HERE, "mtp-verify-probe")
N_DRAFTS = 4  # cross-check: 4 drafts + 1 bonus prediction


def post(server, path, body, timeout=900):
    req = urllib.request.Request(server.rstrip("/") + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        sys.exit(f"{path}: HTTP {e.code}: {e.read()[:300].decode(errors='replace')}")
    except urllib.error.URLError as e:
        sys.exit(f"cannot reach llama-server at {server}: {e.reason}")


def tokenize(server, text, add_special=True):
    """Token ids as llama-server itself would tokenize `text` (with BOS by default)."""
    d = post(server, "/tokenize", {"content": text, "add_special": add_special, "parse_special": True})
    return d["tokens"]


def pieces(server, ids):
    """Detokenized text of each token id, special tokens rendered."""
    return post(server, "/detokenize", {"tokens": ids, "special": True})["content"]


def run_probe(model, ctx, cand, mode="", kv=None, n=None):
    cmd = [PROBE, model]
    if mode:
        cmd.append(mode)
    if kv:
        cmd += ["--kv", kv]
    if n:
        cmd += ["--n", str(n)]
    stdin = " ".join(map(str, ctx)) + "\n" + " ".join(map(str, cand)) + "\n"
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, timeout=3600)
    except FileNotFoundError:
        sys.exit(f"{PROBE} not found - run `make` first")
    if r.returncode != 0:
        sys.exit(f"probe failed (rc={r.returncode}): {r.stderr.strip()[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1]), time.perf_counter() - t0


def server_greedy(server, text, n):
    """llama-server's own greedy continuation of `text`: n entries with id and logprob."""
    d = post(server, "/v1/completions", {"prompt": text, "max_tokens": n, "temperature": 0,
                                         "logprobs": 1, "ignore_eos": True})
    content = d["choices"][0]["logprobs"]["content"]
    if len(content) != n:
        sys.exit(f"llama-server returned {len(content)} tokens, expected {n}")
    return content


def cross_check(server, model, text, n_drafts, kv):
    gen = server_greedy(server, text, n_drafts + 1)
    ids = [g["id"] for g in gen]
    lps = [g["logprob"] for g in gen]
    res, wall = run_probe(model, tokenize(server, text), ids[:n_drafts], kv=kv)  # verify + timing sweep
    tops = [p["top"][0] for p in res["positions"]]  # n_drafts + 1 distributions
    cc = {
        "server_ids": ids,
        "server_logprobs": lps,
        "probe_ids": [t["id"] for t in tops],
        "probe_logprobs": [t["lp"] for t in tops],
        "ids_equal": [t["id"] == i for t, i in zip(tops, ids)],
        "max_abs_logprob_diff": max(abs(t["lp"] - l) for t, l in zip(tops, lps)),
    }
    return res, cc, wall


def tok(server, tok_id):
    return f"{tok_id} {json.dumps(pieces(server, [tok_id]))}"


def print_verify_report(name, res, cc, wall, server):
    print(f"== {name}: {res['n_ctx_tokens']} context tokens, KV cache {res['kv_type']} ==")
    if cc:
        print(f"cross-check vs llama-server ({N_DRAFTS} drafts + bonus, greedy):")
        print(f"   {'decides':>7}  {'server id  token':<28} {'lp':>7}   {'probe id  token':<28} {'lp':>7}  {'|dlp|':>6}")
        for j in range(N_DRAFTS + 1):
            print(f"   {j:>7}  {tok(server, cc['server_ids'][j]):<28} {cc['server_logprobs'][j]:>7.3f}   "
                  f"{tok(server, cc['probe_ids'][j]):<28} {cc['probe_logprobs'][j]:>7.3f}  "
                  f"{abs(cc['probe_logprobs'][j] - cc['server_logprobs'][j]):>6.3f}")
        same = "yes" if all(cc["ids_equal"]) else "NO"
        print(f"   same token at every position: {same}   max |logprob diff|: {cc['max_abs_logprob_diff']:.3f}")
    g = res["greedy"]
    print(f"verification pass: {res['n_cand']} drafts in {res['verify_ms']:.0f} ms -> "
          f"accepted {g['accepted']}, reject_at {g['reject_at']}, correction {g['correction']}, bonus {g['bonus']}")
    print(f"prefill: {res['prefill_ms']:.0f} ms for {res['n_ctx_tokens']} tokens = "
          f"{res['n_ctx_tokens'] / res['prefill_ms'] * 1000:.1f} tok/s")
    print(f"timing (ms, mean of {res['reps']} runs after 1 warm-up):")
    print(f"   {'drafts K':>8}  {'one batch, K logits':>19}  {'one batch, last only':>21}  "
          f"{'K sequential steps':>19}  {'speedup':>7}")
    for k, t in res["timing_ms"].items():
        print(f"   {k:>8}  {t['batched']:>19.1f}  {t['batched_last_logit_only']:>21.1f}  "
              f"{t['sequential']:>19.1f}  {t['sequential'] / t['batched']:>6.2f}x")
    print(f"({wall:.0f} s)")


def print_selfcheck_report(name, res, wall, server):
    b, c = res["batch"], res["corrupt"]
    print(f"== {name} self-check: {res['n_ctx_tokens']} context tokens, KV cache {res['kv_type']} ==")
    print("greedy continuation (one token per decode):")
    print("   " + "".join(pieces(server, [t]) for t in res["greedy"]))
    print(f"same tokens fed back as one {b['of']}-draft batch: accepted {b['drafts_accepted']} of {b['of']}, "
          f"bonus {tok(server, b['bonus'])}, bonus equals the sequential token: "
          f"{'yes' if b['bonus_matches_sequential'] else 'NO'}")
    print(f"   max |logprob diff| batched vs sequential: {b['max_abs_logprob_diff_batched_vs_sequential']:.3f}"
          f"   first position deciding a different token: {b['first_mismatch_decides']}")
    print(f"corrupted draft #4 (replaced by {c['draft4']}): rejected {'yes' if c['rejected'] else 'NO'}, "
          f"correction is the true greedy token: {'yes' if c['correction_is_true_greedy'] else 'NO'}, "
          f"earlier drafts still accepted: {'yes' if c['prefix_still_accepted'] else 'NO'}")
    print(f"   {'decides':>7}  {'sequential token':<28} {'lp':>7} {'2nd lp':>7}   {'batched token':<28} {'lp':>7} {'2nd lp':>7}  match")
    for p in res["positions"]:
        print(f"   {p['decides']:>7}  {tok(server, p['seq_id']):<28} {p['seq_lp']:>7.3f} {p['seq_top2_lp']:>7.3f}   "
              f"{tok(server, p['bat_id']):<28} {p['bat_lp']:>7.3f} {p['bat_top2_lp']:>7.3f}  "
              f"{'yes' if p['match'] else 'NO'}")
    print(f"({wall:.0f} s)")


def print_export_report(name, res, wall, server):
    g = res["greedy"]
    print(f"== {name} export: {res['n_ctx_tokens']} context tokens, KV cache {res['kv_type']} ==")
    print(f"greedy continuation: {len(g)} tokens at {res['decode_tokens_per_second']:.1f} tok/s "
          f"({res['decode_ms'] / max(len(g) - 1, 1):.0f} ms per token)")
    print("   " + "".join(pieces(server, g[:48])) + " ...")
    print(f"({wall:.0f} s)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=os.path.expanduser("~/Desktop/gemma-4-E4B-it-Q4_K_M.gguf"))
    ap.add_argument("--server", default="http://127.0.0.1:8099", help="llama-server serving the model")
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--mode", choices=["verify", "selfcheck", "export"], default="verify")
    ap.add_argument("--kv", default="f16", help="KV cache type: f16 (default), q8_0, q4_0, ...")
    ap.add_argument("--n", type=int, default=256, help="number of tokens for --mode export")
    ap.add_argument("--no-cross-check", action="store_true",
                    help="use --candidates instead of the server's own continuation")
    ap.add_argument("--candidates", default="The main events", help="candidate text for --no-cross-check")
    ap.add_argument("--raw", help="write the JSON results to this file")
    a = ap.parse_args()

    model = os.path.expanduser(a.model)
    text = open(a.prompt_file, encoding="utf-8").read()  # exact text: nothing is stripped
    name = os.path.splitext(os.path.basename(a.prompt_file))[0]
    ctx = tokenize(a.server, text)

    if a.mode == "selfcheck":
        res, wall = run_probe(model, ctx, tokenize(a.server, "x", add_special=False), "selfcheck", kv=a.kv)
        print_selfcheck_report(name, res, wall, a.server)
        out = res
    elif a.mode == "export":
        res, wall = run_probe(model, ctx, [0], "export", kv=a.kv, n=a.n)
        print_export_report(name, res, wall, a.server)
        out = {"prompt_file": os.path.basename(a.prompt_file), "export": res}
    else:
        if a.no_cross_check:
            cand = tokenize(a.server, a.candidates, add_special=False)
            res, wall = run_probe(model, ctx, cand, kv=a.kv)
            cc = None
        else:
            res, cc, wall = cross_check(a.server, model, text, N_DRAFTS, a.kv)
        print_verify_report(name, res, cc, wall, a.server)
        out = {"prompt_file": os.path.basename(a.prompt_file), "cross_check": cc, "probe": res}

    if a.raw:
        os.makedirs(os.path.dirname(os.path.abspath(a.raw)), exist_ok=True)
        with open(a.raw, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
            f.write("\n")


if __name__ == "__main__":
    main()
