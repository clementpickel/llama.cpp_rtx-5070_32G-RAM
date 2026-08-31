#!/usr/bin/env bash
# kill-serve.sh — stop the managed llama-server (port 8080) and ALL its
# spawned slot workers. Targets the process group so child workers
# (the per-model llama-server instances forked by the router) don't
# survive as orphans bound to ephemeral ports.
#
# Leaves any unrelated llama-server (e.g. one-off dev runs on other
# ports) alone.

set -u

# Match against the RENDERED preset (the path llama-server was actually given),
# not model.ini — see serve.sh / restart-serve.sh for the rendering step.
PRESET="${XDG_CACHE_HOME:-$HOME/.cache}/llama-preset.ini"
PID_FILE="/home/clement/Work/llama-server.pid"

log() { printf '[kill-serve] %s\n' "$*"; }
warn() { printf '[kill-serve] WARN: %s\n' "$*" >&2; }

# Resolve target PIDs: prefer PID file; fall back to preset match.
# Crucially, include the leader PID AND every llama-server child in its
# process group (setsid + & gives the router its own pgid; we kill the
# whole negative-pgid for that leader).
TARGETS=()
if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE" 2>/dev/null || true)"
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        TARGETS+=("$pid")
    fi
fi

# Fallback / supplement: any llama-server whose argv matches the managed preset.
while IFS= read -r p; do TARGETS+=("$p"); done < <(
    pgrep -f -- "--models-preset[[:space:]]+${PRESET}" || true
)

if [[ ${#TARGETS[@]} -eq 0 ]]; then
    log "no managed llama-server found (preset=$PRESET); nothing to do"
    rm -f "$PID_FILE"
    exit 0
fi

# Dedupe.
uniq_targets() { printf '%s\n' "$@" | sort -u; }
mapfile -t TARGETS < <(uniq_targets "${TARGETS[@]}")

log "stopping llama-server pids=${TARGETS[*]}"

# For each leader PID, also collect every descendant llama-server process
# (router forks slot workers; their ppid chain leads back to the router).
PIDS_TO_KILL=()
for pid in "${TARGETS[@]}"; do
    PIDS_TO_KILL+=("$pid")
    # Descendants (children, grandchildren, ...).
    while IFS= read -r child; do
        [[ -n "$child" ]] && PIDS_TO_KILL+=("$child")
    done < <(pgrep -P "$pid" 2>/dev/null || true)
done
mapfile -t PIDS_TO_KILL < <(printf '%s\n' "${PIDS_TO_KILL[@]}" | sort -u | grep -v '^$')

# Polite TERM.
kill -TERM "${PIDS_TO_KILL[@]}" 2>/dev/null || true

# Wait up to 10s.
for _ in $(seq 1 40); do
    alive=0
    for pid in "${PIDS_TO_KILL[@]}"; do
        if kill -0 "$pid" 2>/dev/null; then alive=1; break; fi
    done
    [[ $alive -eq 0 ]] && break
    sleep 0.25
done

# Force KILL survivors.
survivors=()
for pid in "${PIDS_TO_KILL[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
        survivors+=("$pid")
    fi
done
if [[ ${#survivors[@]} -gt 0 ]]; then
    log "pids ${survivors[*]} ignored SIGTERM, sending SIGKILL"
    kill -KILL "${survivors[@]}" 2>/dev/null || true
    sleep 0.5
fi

# Confirm nothing is still bound to port 8080.
if ss -ltn 2>/dev/null | grep -q ':8080 '; then
    warn "port 8080 still LISTEN after kill — another process owns it"
    exit 1
fi

# Belt-and-braces: any stray llama-server argv still matching the preset
# (e.g. an orphan slot whose ppid chain broke) gets a final TERM sweep.
stray=$(pgrep -f -- "--models-preset[[:space:]]+${PRESET}" || true)
if [[ -n "$stray" ]]; then
    warn "stragglers after kill: $stray — sweeping with TERM"
    kill -TERM $stray 2>/dev/null || true
fi

rm -f "$PID_FILE"
log "done"