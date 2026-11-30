#!/bin/sh
# Start bin/mtp-checker and bin/mtp-server on the real model, play a few rounds
# with curl and poll in between. Fails on the first non-200 answer.
#
#   make smoke    or    scripts/smoke.sh model.gguf
set -eu
MODEL=${1:?usage: smoke.sh model.gguf}
LOG=$(mktemp)
bin/mtp-checker -model "$MODEL" -ctx 4096 >"$LOG" 2>&1 & PIDS=$!
bin/mtp-server >>"$LOG" 2>&1 & PIDS="$PIDS $!"
trap 'kill $PIDS; rm -f "$LOG"' EXIT
for i in $(seq 240); do curl -sf localhost:8080/health | grep -q '"checker":"ok"' && break; sleep 0.5; done

say() { printf '\n== %s\n' "$1"; }
post() { curl -sfS localhost:8080/verify -d "$1" || { cat "$LOG"; exit 1; }; }

say 'poll /health';                                  curl -sfS localhost:8080/health
say '"<bos>The capital of France is": expect " Paris" (9079)'
post '{"session":"smoke","committed":[2,818,5279,529,7001,563]}'
say 'drafts "." and " Paris": expect "." accepted, " Paris" corrected'
post '{"session":"smoke","drafts":[236761,9079]}'
say 'a second session, prompt and draft in one batch'
post '{"session":"other","committed":[2,818,5279,529,7001,563],"drafts":[9079]}'
say 'a session the checker does not hold: expect 409'
curl -s localhost:8080/verify -d '{"session":"nobody","drafts":[1]}'
say 'poll /status';                                  curl -sfS localhost:8080/status
echo
