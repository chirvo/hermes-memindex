"""memindex — local semantic memory over past Hermes sessions.

Registers three agent tools and one skill. All work happens in the bundled CLI
(``cli/memindex.py``) running out of an isolated venv, so the host Hermes
environment never gains onnxruntime or numpy.
"""

from __future__ import annotations

from pathlib import Path

_SKILL = Path(__file__).resolve().parent / "skills" / "session-recall" / "SKILL.md"


def register(ctx):
    from .autorecall import register_autorecall
    from .tools import register_tools

    register_tools(ctx)
    register_autorecall(ctx)
    ctx.register_skill(
        "session-recall",
        _SKILL,
        description="Search every past Hermes session for decisions, prices, hostnames and commands "
                    "(local sqlite-vec index, no network). Use when a question needs history older "
                    "than this chat, before answering 'I don't have that', or before redoing work.",
    )
