"""Agent tools for memindex.

Every handler shells out to ``bin/memindex`` (the venv wrapper) rather than importing
onnxruntime into the host process: the model costs ~250 MB of RSS and the host venv is
rebuilt by `hermes update`, so the two must stay separate.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

TOOLSET = "memindex"
ROOT = Path(__file__).resolve().parent
WRAPPER = ROOT / "bin" / "memindex"

NOT_SET_UP = (
    "memindex is not set up yet: the embedding environment is missing.\n"
    "Run once (≈200 MB of wheels, ~120 MB model on first use):\n"
    "  ~/.hermes/plugins/memindex/bin/memindex setup\n"
    "or set MEMINDEX_AUTO_SETUP=1 and call mem_stats again."
)


def _env() -> dict:
    """Strip the host interpreter's path vars — the wrapper supplies its own venv."""
    env = dict(os.environ)
    for key in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(key, None)
    return env


def _run(args: list[str], timeout: int = 180) -> tuple[int, str]:
    try:
        done = subprocess.run(
            [str(WRAPPER), *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=_env(),
        )
    except FileNotFoundError:
        return 127, NOT_SET_UP
    except subprocess.TimeoutExpired:
        return 124, f"memindex timed out after {timeout}s ({' '.join(args)})"
    out = (done.stdout or "").strip()
    err = (done.stderr or "").strip()
    if done.returncode != 0 and err:
        out = f"{out}\n{err}".strip()
    return done.returncode, out


def _ensure_setup() -> str | None:
    """None when ready; otherwise the text the tool should return."""
    if (ROOT / "bin" / "memindex").exists() and _venv_python().exists():
        return None
    if os.environ.get("MEMINDEX_AUTO_SETUP") == "1":
        rc, out = _run(["setup"], timeout=900)
        return None if rc == 0 else out
    return NOT_SET_UP


def _venv_python() -> Path:
    venv = os.environ.get("MEMINDEX_VENV") or str(Path(
        os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")) / "memindex" / "venv")
    return Path(venv) / "bin" / "python"


SEARCH_SCHEMA = {
    "name": "mem_search",
    "description": "Search every past Hermes session for something that was decided, built, priced or "
                   "diagnosed. Hybrid keyword + semantic recall; each hit carries a date, the role and "
                   "the session title so the answer can be cited. Use for history older than this chat, "
                   "before saying you don't know, or before redoing work that may already exist.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "What to look for, in natural language."},
            "k": {"type": "integer", "description": "Hits to return (default 6, max 20)."},
            "chars": {"type": "integer", "description": "Snippet width per hit (default 300; "
                                                        "use 160-200 to keep context lean)."},
            "role": {"type": "string", "enum": ["user", "assistant"],
                     "description": "Only hits authored by this role."},
            "days": {"type": "number", "description": "Only hits from the last N days."},
        },
        "required": ["query"],
    },
}

STATS_SCHEMA = {
    "name": "mem_stats",
    "description": "Report memindex coverage: chunks indexed, index size, newest indexed message, and "
                   "whether the embedding environment is set up. Use before trusting recall or when the "
                   "index may be stale.",
    "parameters": {"type": "object", "properties": {}},
}

INDEX_SCHEMA = {
    "name": "mem_index",
    "description": "Run one bounded, resumable indexing pass over new session messages. Cheap when "
                   "nothing is new (a second or two). A cron job normally keeps this current; call it "
                   "when recall misses recent work.",
    "parameters": {
        "type": "object",
        "properties": {
            "budget": {"type": "integer",
                       "description": "Messages to process in this pass (default 250). Each pass is "
                                      "resumable; run again for more."},
        },
    },
}


def mem_search(args: dict, **context) -> str:
    not_ready = _ensure_setup()
    if not_ready:
        return not_ready
    query = str(args.get("query") or "").strip()
    if not query:
        return "mem_search needs a non-empty 'query'."
    k = max(1, min(int(args.get("k") or 6), 20))
    chars = max(80, min(int(args.get("chars") or 300), 1200))
    cmd = ["search", query, "-k", str(k), "--chars", str(chars)]
    if args.get("role"):
        cmd += ["--role", str(args["role"])]
    if args.get("days"):
        cmd += ["--days", str(float(args["days"]))]
    rc, out = _run(cmd, timeout=120)
    if rc != 0:
        return out or f"mem_search failed (rc={rc})."
    return out or "no matches"


def mem_stats(args: dict, **context) -> str:
    not_ready = _ensure_setup()
    if not_ready:
        return not_ready
    rc, out = _run(["stats"], timeout=120)
    return out if rc == 0 else (out or f"mem_stats failed (rc={rc}).")


def mem_index(args: dict, **context) -> str:
    not_ready = _ensure_setup()
    if not_ready:
        return not_ready
    budget = max(1, min(int(args.get("budget") or 250), 2000))
    rc, out = _run(["index", "--budget", str(budget)], timeout=600)
    if rc != 0:
        return out or f"mem_index failed (rc={rc})."
    tail = "\n".join(out.splitlines()[-4:])
    return tail or "nothing new"


def register_tools(ctx) -> None:
    for schema, handler, emoji in (
        (SEARCH_SCHEMA, mem_search, "🧠"),
        (STATS_SCHEMA, mem_stats, "📊"),
        (INDEX_SCHEMA, mem_index, "📇"),
    ):
        ctx.register_tool(
            name=schema["name"],
            toolset=TOOLSET,
            schema=schema,
            handler=handler,
            description=schema["description"],
            emoji=emoji,
        )
