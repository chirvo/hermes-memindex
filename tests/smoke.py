#!/usr/bin/env python3
"""Smoke test: the plugin registers its tools and skill, and the handlers behave.

Runs without the embedding environment (handlers must report the setup step instead of
exploding) and then, if a venv exists, exercises a real stats call.

    python3 tests/smoke.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))

PKG = "hermes_memindex"


def load_plugin():
    spec = importlib.util.spec_from_file_location(
        PKG, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[PKG] = module
    spec.loader.exec_module(module)
    return module


class FakeCtx:
    def __init__(self) -> None:
        self.tools: dict[str, dict] = {}
        self.skills: dict[str, Path] = {}
        self.hooks: dict[str, list] = {}

    def register_hook(self, name, callback, **_kw):
        self.hooks.setdefault(name, []).append(callback)

    def register_tool(self, **kwargs):
        self.tools[kwargs["name"]] = kwargs

    def register_skill(self, name, path, description=""):
        self.skills[name] = Path(path)


def main() -> int:
    plugin = load_plugin()
    ctx = FakeCtx()
    plugin.register(ctx)

    assert set(ctx.tools) == {"mem_search", "mem_stats", "mem_index"}, ctx.tools.keys()
    for name, tool in ctx.tools.items():
        assert tool["schema"]["name"] == name
        assert tool["description"], f"{name} has no description"
        assert callable(tool["handler"])
        assert tool["toolset"] == "memindex"

    assert "session-recall" in ctx.skills, ctx.skills
    assert ctx.skills["session-recall"].is_file(), ctx.skills["session-recall"]
    assert len(ctx.hooks.get("pre_llm_call", [])) == 1, ctx.hooks

    from hermes_memindex import autorecall as ar
    assert ar.classify_skip("hi") == "short"
    assert ar.classify_skip("what did we decide about the VPS pricing last month?") == ""
    assert ar.trigger_reason("what did we decide about the VPS pricing last month?") == "history"
    assert ar.trigger_reason("thanks, sounds good") == ""
    assert ar.trigger_reason("how much is the contabo plan now?") == "entity+question"
    # tooling talk must not fire on its own name; explicit history phrasing still does
    assert ar.trigger_reason("Question: Can this plugin be written as a Skill? hermes-memindex") == ""
    assert ar.trigger_reason("I did not paste anything related to memindex autorecall, just emails") == ""
    assert ar.trigger_reason("when did we enable auto-recall?") == "history"
    assert ar.trigger_reason("did we decide pricing for the contabo plan?") == "history"
    assert ar.trigger_reason("Question: Can this plugin be written as a Skill? I received this email in irving@chirvo.com: hermes-memindex") == ""
    fake_hits = [{"day": "2026-12-05", "role": "user", "title": "A very long session title that keeps going",
                  "snippet": "x" * 400, "sim": 0.8} for _ in range(3)]
    block = ar.build_context(fake_hits)
    assert 0 < len(block) <= ar.TOTAL_CHARS, len(block)
    assert block.count("\n- [") == 3, block

    from hermes_memindex.tools import mem_index, mem_search, mem_stats

    empty = mem_search({"query": "  "})
    assert "query" in empty.lower(), empty

    stats = mem_stats({})
    assert stats.strip(), "mem_stats returned nothing"
    print("--- mem_stats ---")
    print(stats)
    print("--- mem_index (dry, budget=1) ---")
    print(mem_index({"budget": 1}))
    print("\nsmoke: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
