"""pre_llm_call auto-recall for memindex.

Opt-in since 2026-12-15 (Chirvo's call after a week of manual use). On each turn
the host asks this hook for context; it runs only when the prompt looks
historical, asks the CLI for the top 3 dated hits (similarity-floored), and
returns a <=600-char block that Hermes appends to the user message.

Everything is logged to ``$HERMES_HOME/memindex/autorecall.jsonl`` (one JSON line
per turn, fired or skipped) so the behaviour can be audited with
``bin/memindex autorecall-report``. Set ``MEMINDEX_AUTORECALL=0`` to turn the
injection off without uninstalling the plugin.

The search itself runs in the plugin's isolated venv via ``bin/memindex recall``;
nothing heavy is imported into the host process.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WRAPPER = ROOT / "bin" / "memindex"
HERMES_HOME = Path(os.environ.get("HERMES_HOME") or (Path.home() / ".hermes"))
LOG_PATH = HERMES_HOME / "memindex" / "autorecall.jsonl"

K = int(os.environ.get("MEMINDEX_AUTORECALL_K", "3"))
TOTAL_CHARS = int(os.environ.get("MEMINDEX_AUTORECALL_CHARS", "600"))
MIN_SIM = float(os.environ.get("MEMINDEX_AUTORECALL_MIN_SIM", "0.70"))
QUERY_CHARS = 500
SUBPROCESS_TIMEOUT = 20

HEADER = "memindex auto-recall · past sessions, dated, may be superseded — verify; ignore if unrelated:"

# --- gate -------------------------------------------------------------------

HISTORY_RE = re.compile(
    r"(?i)\b("
    r"last time|the other day|a while (?:ago|back)|months? ago|weeks? ago|years? ago|"
    r"back (?:when|then|in \d{4})|"
    r"earlier (?:today|this week|this month|this year|we)|"
    r"previously|formerly|originally|used to (?:be|work|live|run)|"
    r"we (?:decided|agreed|settled|chose|picked|said|did|tried|built|found|fixed|hit|had|used to|discussed|reviewed)|"
    r"(?:what|which|how|when|where|who|why) did we|"
    r"when we (?:did|built|fixed|talked|decided|ran|set up|broke)|"
    r"did we (?:ever|already|try|decide|agree|choose|pick|pay|build|run|fix|set up|use)|haven'?t we|have we (?:ever|already)|"
    r"remember (?:when|what|how|that)|remind me (?:what|when|how|which|where)|"
    r"recall|history|historical|old session|past session|previous session|"
    r"what happened (?:with|to)|superseded"
    r")\b"
)

ENTITY_RE = re.compile(
    r"(?i)\b("
    r"one\s?click\s?hermes|contabo|memindex|immich|forgejo|seafile|helixnotes|paperless|"
    r"proxmox|canterbury|skoda|futaba|denisa|aerith|marge|yuna|yomiko|edward|"
    r"hindsight|arcane|firecrawl|searxng|jellyfin|sonarr|radarr|prowlarr|lidarr|"
    r"himalaya|purelymail|ovh|cloudflare|tailscale|adguard|raidz|tdarr|"
    r"lab\.chirvo|photos\.lab|dav\.lab|chirvo\.com|webapp|ups|minimax|bonsai"
    r")\b"
)

QUESTION_RE = re.compile(
    r"(?i)(\?|^\s*(?:what|why|how|when|where|which|who|did|do|does|is|are|was|were|"
    r"can you|could you|tell me|remind me|find|show me)\b)"
)

SMALL_TALK_RE = re.compile(
    r"(?i)^(?:hi|hello|hey|yo|thanks|thank you|thx|ok|okay|k|kk|yes|no|yep|nope|sure|"
    r"nice|cool|done|ping|go|continue|carry on|proceed|got it)[\s!.?]*$"
)

_AUTORECALL_OFF = {"0", "off", "false", "no", "disabled"}

_SEEN: dict[str, set[int]] = {}


def prompt_text(user_message) -> str:
    """Flatten the user_message kwarg (str or content-block list) to plain text."""
    if isinstance(user_message, str):
        return user_message
    if isinstance(user_message, list):
        parts: list[str] = []
        for block in user_message:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return "\n".join(parts)
    return ""


def classify_skip(prompt: str, platform: str = "") -> str:
    """Short reason to skip this turn, or '' to continue to the trigger check."""
    p = prompt.strip()
    if not p:
        return "empty"
    if p.startswith("/"):
        return "command"
    if len(p) < 25:
        return "short"
    if SMALL_TALK_RE.match(p):
        return "smalltalk"
    if platform.lower().startswith("cron") or "[SILENT]" in p[:400] or "scheduled cron job" in p[:400]:
        return "cron"
    return ""


# Talking about the recall tooling itself is not a historical topic. Masked out before the
# entity+question check so a meta question ("can memindex be a skill?") does not fire on
# the word "memindex"; explicit history phrasing ("when did we enable auto-recall?") still does.
META_RE = re.compile(
    r"(?i)\b(auto[- ]?recall|autorecall|pre_llm_call|memindex|hermes-memindex|mem_search|"
    r"mem_stats|mem_index|session-recall|recall (?:hook|block|plugin|tooling|log))\b"
)
CONTACT_RE = re.compile(r"(?i)\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b|https?://\S+")


def trigger_reason(prompt: str) -> str:
    """'history' / 'entity+question' / '' — only historical prompts get recall."""
    if HISTORY_RE.search(prompt):
        return "history"
    # tooling talk and email/URL boilerplate are not topics worth recalling
    stmt = CONTACT_RE.sub(" ", META_RE.sub(" ", prompt))
    if ENTITY_RE.search(stmt) and QUESTION_RE.search(stmt):
        return "entity+question"
    return ""


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def _title(t: str, width: int = 30) -> str:
    t = _clean(t)
    if len(t) <= width:
        return t
    cut = t[: width - 1].rsplit(" ", 1)[0]
    return (cut or t[: width - 1]) + "…"


def build_context(hits: list[dict], budget: int = TOTAL_CHARS) -> str:
    """Compact dated block, hard-capped at *budget* characters, fair share per hit."""
    hits = hits[:K]
    if not hits:
        return ""
    footer = "More: mem_search."
    heads: list[str] = []
    for h in hits:
        day = h.get("day") or "????-??-??"
        role = h.get("role") or "?"
        title = _title(h.get("title", ""))
        heads.append(f"\n- [{day}] {role}" + (f" · {title}" if title else "") + ": ")
    room = budget - len(HEADER) - len(footer) - 1 - sum(len(x) for x in heads)
    per = max(60, room // len(hits))
    parts = [HEADER]
    for h, head in zip(hits, heads):
        snip = _clean(h.get("snippet", ""))
        if len(snip) > per:
            snip = snip[: per - 1].rstrip() + "…"
        parts.append(head + snip)
    if len("".join(parts)) + 1 + len(footer) <= budget:
        parts.append("\n" + footer)
    out = "".join(parts)
    return out if len(out) <= budget else out[: budget - 1].rstrip() + "…"


def _log(record: dict) -> None:
    try:
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except Exception:
        pass  # logging must never break a turn


def _query(prompt: str, session_id: str) -> dict:
    cmd = [str(WRAPPER), "recall", prompt[:QUERY_CHARS], "--k", str(K),
           "--chars", "220", "--min-sim", str(MIN_SIM)]
    if session_id:
        cmd += ["--exclude-session", str(session_id)]
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")}
    done = subprocess.run(cmd, capture_output=True, text=True, timeout=SUBPROCESS_TIMEOUT, env=env)
    out = (done.stdout or "").strip()
    if not out:
        raise RuntimeError(f"recall returned {done.returncode}: {(done.stderr or '').strip()[:200]}")
    return json.loads(out)


def on_pre_llm_call(user_message=None, session_id="", turn_id="", platform="", **_kwargs):
    """pre_llm_call hook: return {"context": ...} or None."""
    if os.environ.get("MEMINDEX_AUTORECALL", "1").strip().lower() in _AUTORECALL_OFF:
        return None
    t0 = time.time()
    prompt = prompt_text(user_message).strip()
    base = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "ts_epoch": time.time(),
        "session": str(session_id)[:12],
        "platform": platform or "",
        "turn": str(turn_id or "")[:12],
        "prompt": _clean(prompt)[:160],
    }
    try:
        skip = classify_skip(prompt, platform)
        if skip:
            _log({**base, "fired": False, "gate": f"skip:{skip}", "ms": int((time.time() - t0) * 1000)})
            return None
        gate = trigger_reason(prompt)
        if not gate:
            _log({**base, "fired": False, "gate": "skip:not_history", "ms": int((time.time() - t0) * 1000)})
            return None

        result = _query(prompt, session_id)
        hits = result.get("hits") or []
        if session_id:
            seen = _SEEN.setdefault(str(session_id), set())
            if len(_SEEN) > 200:
                _SEEN.pop(next(iter(_SEEN)))
            fresh = [h for h in hits if h.get("id") not in seen]
            hits = fresh
        block = build_context(hits) if hits else ""
        if block and session_id:
            seen.update(h.get("id") for h in hits)
        ms = int((time.time() - t0) * 1000)
        _log({**base, "fired": bool(block), "gate": gate, "ms": ms, "chars": len(block),
              "dropped_far": result.get("dropped_far", 0),
              "hits": [{"day": h.get("day"), "role": h.get("role"), "title": (h.get("title") or "")[:48],
                        "sim": h.get("sim"), "score": h.get("score"),
                        "snippet": _clean(h.get("snippet", ""))[:110]} for h in hits]})
        return {"context": block} if block else None
    except Exception as exc:  # never break the turn; leave a trace for the review
        _log({**base, "fired": False, "gate": "error", "err": f"{type(exc).__name__}: {str(exc)[:200]}",
              "ms": int((time.time() - t0) * 1000)})
        return None


def register_autorecall(ctx) -> None:
    ctx.register_hook("pre_llm_call", on_pre_llm_call)
