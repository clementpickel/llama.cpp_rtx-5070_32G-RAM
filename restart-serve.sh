#!/usr/bin/env bash
# restart-serve.sh — kill, then relaunch the managed llama-server.
# Flags mirror the unit manually started with --models-preset on port 8080.

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# model.ini uses ${MODELS_DIR} placeholders; render it exactly like serve.sh does.
MODELS_DIR="${MODELS_DIR:-$HOME/Work/llama-models}"
SOURCE_INI="$SCRIPT_DIR/model.ini"
RENDERED="${XDG_CACHE_HOME:-$HOME/.cache}/llama-preset.ini"
PRESET="$RENDERED"
LLAMA_SERVER_BIN="${LLAMA_SERVER_BIN:-/usr/bin/llama-server}"
LOG="/home/clement/Work/llama-server.log"
PID_FILE="/home/clement/Work/llama-server.pid"
HEALTH_URL="http://127.0.0.1:8080/health"
HEALTH_TIMEOUT=45
LOAD_TIMEOUT=120

log() { printf '[restart-serve] %s\n' "$*"; }
warn() { printf '[restart-serve] WARN: %s\n' "$*" >&2; }

HERE="$(cd "$(dirname "$0")" && pwd)"
KILL_SH="$HERE/kill-serve.sh"

# 0. Sanity: binary + preset must exist.
if [[ ! -x "$LLAMA_SERVER_BIN" ]]; then
    log "error: $LLAMA_SERVER_BIN missing or not executable" >&2
    exit 1
fi
if [[ ! -f "$SOURCE_INI" ]]; then
    log "error: preset not found at $SOURCE_INI" >&2
    exit 1
fi

# Render ${MODELS_DIR} placeholders (same logic as serve.sh).
mkdir -p "$(dirname "$RENDERED")"
esc="$(printf '%s' "$MODELS_DIR" | sed -e 's/[\/&|]/\\&/g')"
sed "s|\${MODELS_DIR}|${esc}|g" "$SOURCE_INI" > "${RENDERED}.tmp.$$" \
    && mv "${RENDERED}.tmp.$$" "$RENDERED"

# 1. Kill the old one (no-op if nothing running).
"$KILL_SH" || {
    warn "kill-serve.sh failed — refusing to start a new server while an old one may still own :8080"
    exit 1
}

# 2. Launch detached so this script can return immediately.
log "launching llama-server (log: $LOG)"
: > "$LOG"

# setsid → new session AND process group, so kill-serve.sh can later
# TERM/KILL the whole group (router + slot workers) with -$pgid.
# </dev/null → no stdin attached (no SIGHUP from terminal close).
# & → background; we capture the immediate child PID (the launcher bash
# process started by setsid — see note below).
setsid "$LLAMA_SERVER_BIN" \
    --host 127.0.0.1 \
    --port 8080 \
    --models-preset "$PRESET" \
    --sleep-idle-seconds 900 \
    --jinja \
    --models-max 1 \
    </dev/null >>"$LOG" 2>&1 &
LAUNCHER_PID=$!
echo "$LAUNCHER_PID" > "$PID_FILE"
log "started pid=$LAUNCHER_PID"

# 3. Wait for the router to answer /health (this happens almost instantly;
#    the router binds :8080 right away, before the first slot is loaded).
log "waiting up to ${HEALTH_TIMEOUT}s for router $HEALTH_URL ..."
deadline=$(( $(date +%s) + HEALTH_TIMEOUT ))
router_ready=0
while (( $(date +%s) < deadline )); do
    if curl -fsS -m 2 "$HEALTH_URL" >/dev/null 2>&1; then
        router_ready=1
        break
    fi
    if ! kill -0 "$LAUNCHER_PID" 2>/dev/null; then
        log "error: pid $LAUNCHER_PID exited before becoming healthy; see $LOG" >&2
        tail -n 30 "$LOG" >&2 || true
        exit 1
    fi
    sleep 1
done
if [[ $router_ready -ne 1 ]]; then
    log "error: timed out waiting for $HEALTH_URL" >&2
    tail -n 30 "$LOG" >&2 || true
    exit 1
fi
log "router healthy"

# 4. Wait for the configured model to be loaded AND able to complete.
#    The router runs in "models will be automatically loaded on-demand"
#    mode, so /v1/models reports status=unloaded until a real request
#    arrives — polling for status=loaded would time out forever.
#    The real readiness signal is a successful completion against the
#    primary preset alias.
models_url="http://127.0.0.1:8080/v1/models"
first_model="${1:-}"
if [[ -z "$first_model" ]]; then
    first_model="$(curl -fsS -m 5 "$models_url" 2>/dev/null \
        | sed -n 's/.*"id":"\([^"]*\)".*/\1/p' | grep -E '^(gemma-4-26B-A4B|gemma-4-E4B|qwen-3\.[568])' | head -n1)"
fi
if [[ -z "$first_model" ]]; then
    first_model="$(curl -fsS -m 5 "$models_url" 2>/dev/null \
        | sed -n 's/.*"id":"\([^"]*\)".*/\1/p' | head -n1)"
fi
if [[ -z "$first_model" ]]; then
    log "error: could not discover any model via $models_url" >&2
    exit 1
fi
log "primary preset model: $first_model"

log "warming model with 1-token completion (up to ${LOAD_TIMEOUT}s) — this triggers on-demand load"
deadline=$(( $(date +%s) + LOAD_TIMEOUT ))
warm_ok=0
last_err=""
while (( $(date +%s) < deadline )); do
    resp="$(curl -fsS -m 30 -H 'Content-Type: application/json' \
        -d "{\"model\":\"$first_model\",\"prompt\":\"ping\",\"max_tokens\":1,\"stream\":false}" \
        http://127.0.0.1:8080/v1/completions 2>&1)" || true
    if echo "$resp" | grep -q '"choices"'; then
        warm_ok=1
        break
    fi
    # Capture a short hint of why it failed (router returns JSON errors
    # with HTTP 200 in some cases — we accept either a real completion
    # or a non-200 with a recognisable "still loading" message).
    last_err="$(echo "$resp" | head -c 200)"
    if ! kill -0 "$LAUNCHER_PID" 2>/dev/null; then
        log "error: pid $LAUNCHER_PID died during model warm; see $LOG" >&2
        tail -n 30 "$LOG" >&2 || true
        exit 1
    fi
    sleep 3
done
if [[ $warm_ok -ne 1 ]]; then
    log "error: timed out warming model '$first_model'; last response: $last_err" >&2
    tail -n 30 "$LOG" >&2 || true
    exit 1
fi

log "ready (model '$first_model' loaded and responding)"
exit 0