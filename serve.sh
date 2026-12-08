#!/usr/bin/env bash
set -euo pipefail

MODEL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8080}"

# model.ini uses ${MODELS_DIR} placeholders for the directory holding the GGUF
# files. llama-server does NOT expand env vars in INI values, so we render the
# file before handing it to --models-preset. Override with:
#   MODELS_DIR=/path/to/models ./serve.sh
MODELS_DIR="${MODELS_DIR:-$HOME/Work/llama-models}"

RENDERED="${XDG_CACHE_HOME:-$HOME/.cache}/llama-preset.ini"

render_preset() {
    mkdir -p "$(dirname "$RENDERED")"
    # Escape sed metacharacters (/, &, |) in the path, then write to a temp file
    # and mv atomically so no reader ever sees a half-written preset.
    local esc
    esc="$(printf '%s' "$MODELS_DIR" | sed -e 's/[\/&|]/\\&/g')"
    sed "s|\${MODELS_DIR}|${esc}|g" "$MODEL_DIR/model.ini" > "${RENDERED}.tmp.$$"
    mv "${RENDERED}.tmp.$$" "$RENDERED"
}

render_preset

exec "${LLAMA_SERVER_BIN:-llama-server}" \
    --host 127.0.0.1 \
    --port "$PORT" \
    --models-preset "$RENDERED" \
    --models-max 1 \
    --sleep-idle-seconds 900 \
    --jinja \
    "$@"
