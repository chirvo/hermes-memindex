#!/bin/sh
# One-time (idempotent) setup: create the CLI venv and install its two dependencies.
# Deliberately separate from the plugin: nothing heavy ever lands in the host Hermes venv.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
HERMES_HOME=${HERMES_HOME:-$HOME/.hermes}
VENV=${MEMINDEX_VENV:-$HERMES_HOME/memindex/venv}
PY="$VENV/bin/python"
MARKER="$VENV/.memindex-deps"

warm=0
for arg in "$@"; do
    [ "$arg" = "--warm" ] && warm=1
done

if [ -x "$PY" ] && [ -f "$MARKER" ]; then
    echo "memindex: environment already ready ($VENV)"
else
    mkdir -p "$(dirname -- "$VENV")"
    UV=$(command -v uv 2>/dev/null || true)
    [ -n "$UV" ] || UV="$HERMES_HOME/bin/uv"
    [ -x "$UV" ] || UV=""

    if [ ! -x "$PY" ]; then
        echo "memindex: creating venv at $VENV"
        if [ -n "$UV" ]; then
            "$UV" venv --python 3.12 "$VENV" >/dev/null 2>&1 || "$UV" venv "$VENV"
        else
            python3 -m venv "$VENV"
        fi
    fi

    echo "memindex: installing sqlite-vec + fastembed (≈200 MB of wheels)"
    if [ -n "$UV" ]; then
        "$UV" pip install --python "$PY" --quiet "sqlite-vec>=0.1.6" "fastembed>=0.4"
    else
        "$PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
        "$PY" -m pip install --quiet --upgrade pip
        "$PY" -m pip install --quiet "sqlite-vec>=0.1.6" "fastembed>=0.4"
    fi
    : >"$MARKER"
    echo "memindex: dependencies installed"
fi

"$PY" - <<'PY'
import sqlite_vec, fastembed  # noqa: F401
print(f"memindex: sqlite-vec {sqlite_vec.__version__ if hasattr(sqlite_vec,'__version__') else 'ok'}, "
      f"fastembed {getattr(fastembed, '__version__', 'ok')}")
PY

if [ "$warm" = 1 ]; then
    echo "memindex: warming the embedding model (one-time ~120 MB download)"
    env -u PYTHONPATH -u PYTHONHOME "$PY" - <<'PY' 2>&1 | grep -v pthread_setaffinity_np || true
from fastembed import TextEmbedding
m = TextEmbedding("BAAI/bge-small-en-v1.5", threads=2, max_length=256)
list(m.passage_embed(["warm up"]))
print("memindex: model cached")
PY
fi

echo "memindex: ready. Next: $HERE/bin/memindex index"
