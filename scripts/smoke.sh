#!/bin/sh
# Start the checker and the orchestrator on the real model, play a few rounds
# over HTTP with curl and poll the orchestrator in between. Exits non-zero if any
# step fails. Needs curl; uses jq to shorten the output when it is installed.
#
#   make smoke
#   scripts/smoke.sh [bin dir] [model.gguf] [llama.cpp build dir]
set -eu

BIN=${1:-bin}
MODEL=${2:-$HOME/Desktop/gemma-4-E4B-it-Q4_K_M.gguf}
BUILD=${3:-$HOME/Desktop/llama-cpu/llama-b12887}
CHECKER=127.0.0.1:8098
ORCH=127.0.0.1:8080

LOGDIR=$(mktemp -d)
CHECKER_PID=
ORCH_PID=
cleanup() {
	[ -n "$ORCH_PID" ] && kill "$ORCH_PID" 2>/dev/null
	[ -n "$CHECKER_PID" ] && kill "$CHECKER_PID" 2>/dev/null
	rm -rf "$LOGDIR"
}
trap cleanup EXIT INT TERM

# show [jq filter]: JSON from stdin, shortened with jq when it is available and
# the filter applies; otherwise printed as it came
show() {
	input=$(cat)
	if [ -n "$1" ] && command -v jq >/dev/null 2>&1; then
		out=$(printf '%s' "$input" | jq -c "$1" 2>/dev/null) && {
			printf '%s\n' "$out"
			return
		}
	fi
	printf '%s\n' "$input"
}

wait_for() { # wait_for <url> <name>
	i=0
	until curl -sf -o /dev/null "$1"; do
		i=$((i + 1))
		if [ "$i" -ge 240 ]; then
			echo "$2 did not come up; its log:" >&2
			cat "$LOGDIR/$2.log" >&2
			exit 1
		fi
		sleep 0.5
	done
}

post() { # post <json> [jq filter]
	out=$(curl -s -w '\n%{http_code}' -X POST "http://$ORCH/verify" -H 'Content-Type: application/json' -d "$1") || {
		echo "POST /verify failed for $1" >&2
		exit 1
	}
	code=$(printf '%s' "$out" | tail -n 1)
	[ "$code" = 200 ] || { echo "POST /verify returned HTTP $code for $1: $(printf '%s' "$out" | sed '$d')" >&2; exit 1; }
	out=$(printf '%s' "$out" | sed '$d')
	printf '%s\n' "$out" | show "$2"
}

get() { # get <path> [jq filter]
	out=$(curl -s -w '\n%{http_code}' "http://$ORCH$1") || { echo "GET $1 failed" >&2; exit 1; }
	code=$(printf '%s' "$out" | tail -n 1)
	[ "$code" = 200 ] || { echo "GET $1 returned HTTP $code" >&2; exit 1; }
	printf '%s' "$out" | sed '$d' | show "$2"
}

echo "starting the checker on $CHECKER ($MODEL)"
"$BIN/mtp-checker" -model "$MODEL" -backend-dir "$BUILD" -listen "$CHECKER" -ctx 4096 >"$LOGDIR/checker.log" 2>&1 &
CHECKER_PID=$!
wait_for "http://$CHECKER/health" checker

echo "starting the orchestrator on $ORCH"
"$BIN/mtp-server" -checker "http://$CHECKER" -listen "$ORCH" >"$LOGDIR/orchestrator.log" 2>&1 &
ORCH_PID=$!
wait_for "http://$ORCH/health" orchestrator

echo
echo "== poll: /health =="
get /health '{ok,sessions,checker}'

echo
echo '== round 1: "<bos>The capital of France is" plus one draft, " Paris" =='
post '{"session":"smoke","committed":[2,818,5279,529,7001,563],"drafts":[9079]}' '{round,accepted,bonus,n_past,emitted,checker_ms}'

echo
echo '== round 2: " Paris" again cannot follow ".": expect a rejection and a correction =='
post '{"session":"smoke","drafts":[9079]}' '{round,accepted,reject_at,correction,n_past,emitted}'

echo
echo '== round 3: two drafts, the first one still wrong =='
post '{"session":"smoke","drafts":[9079,818]}' '{round,accepted,reject_at,correction,n_past,emitted}'

echo
echo "== poll: /status?session=smoke =="
get '/status?session=smoke' '[.[]|{session,n_past,pending,rounds,tokens_emitted,last_round:{round:.last_round.round,drafts:.last_round.drafts,accepted:.last_round.accepted}}]'

echo
echo '== a second session: text only, nothing to verify yet =='
post '{"session":"smoke-2","committed":[2,818,5279]}' '{round,n_past,emitted}'

echo
echo "== poll: /status (every session) =="
get /status '[.[]|{session,n_past,rounds}]'

echo
echo "== poll: /health =="
get /health '{ok,sessions,checker}'
echo
echo "done"
