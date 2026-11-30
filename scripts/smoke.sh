#!/bin/sh
# Start bin/mtp-checker and bin/mtp-server on the real model, play a few rounds
# with curl and poll in between. Fails on the first unexpected answer.
#
#   make smoke    or    scripts/smoke.sh model.gguf
set -eu
MODEL=${1:?usage: smoke.sh model.gguf}
LOG=$(mktemp)
if curl -s -o /dev/null localhost:8098 || curl -s -o /dev/null localhost:8080; then
	echo "port 8098 or 8080 is already in use" >&2
	exit 1
fi

bin/mtp-checker -model "$MODEL" -ctx 4096 >"$LOG" 2>&1 & PIDS=$!
bin/mtp-server >>"$LOG" 2>&1 & PIDS="$PIDS $!"
trap 'kill $PIDS 2>/dev/null; rm -f "$LOG"' EXIT
until curl -sf localhost:8080/health | grep -q '"checker":"ok"'; do
	kill -0 $PIDS 2>/dev/null || { cat "$LOG"; exit 1; }
	sleep 0.5
done

say() { printf '\n== %s\n' "$1"; }
post() { curl -sfS localhost:8080/verify -d "$1" || { cat "$LOG"; exit 1; }; }

say 'poll /health';                                  curl -sfS localhost:8080/health
say '"<bos>The capital of France is": expect " Paris" (9079)'
post '{"session":"smoke","n_past":0,"committed":[2,818,5279,529,7001,563]}'
say 'drafts "." and " Paris": expect "." accepted, " Paris" corrected'
post '{"session":"smoke","n_past":6,"drafts":[236761,9079]}'
say 'the same request again, as after a lost answer: expect the same verdict'
post '{"session":"smoke","n_past":6,"drafts":[236761,9079]}'
say 'a second session, prompt and draft in one batch'
post '{"session":"other","n_past":0,"committed":[2,818,5279,529,7001,563],"drafts":[9079]}'
say 'a stale n_past: expect 409'
curl -s localhost:8080/verify -d '{"session":"smoke","n_past":3,"drafts":[1]}'
say 'poll /status';                                  curl -sfS localhost:8080/status
echo
