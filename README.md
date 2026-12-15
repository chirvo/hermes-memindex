# hermes-memindex

Local semantic memory over every past Hermes session. **No daemon, no API key, no network
at query time** — SQLite (FTS5 + sqlite-vec) and a 30 MB ONNX embedding model, on the CPU.

Built to solve one specific problem: Hermes' built-in memory is a curated 2.8k-char store,
and full memory providers (Hindsight and friends) answer that by injecting tens of
thousands of characters into every turn. This does the opposite — it is *pull*, not push:
the agent asks a question when a question is historical, and gets a handful of dated hits
back.

## Install

```bash
# from a checkout
hermes plugins install /path/to/hermes-memindex --enable

# or straight from git
hermes plugins install https://github.com/chirvo/hermes-memindex --enable
```

Then create the isolated environment once (~200 MB of wheels, ~120 MB of model on first
use). Nothing heavy is installed into the host Hermes venv:

```bash
~/.hermes/plugins/memindex/bin/memindex setup --warm
~/.hermes/plugins/memindex/bin/memindex index        # first build, resumable
```

Optional: keep it fresh with a Hermes cron job running `bin/memindex index` hourly (a
no-agent, script-only job is enough; the indexer is quiet when there is nothing new).

## Use

From a chat, the agent has three tools:

| tool | what it does |
|---|---|
| `mem_search` | hybrid keyword + vector recall over past sessions, dated hits |
| `mem_stats` | chunks, size, newest indexed message |
| `mem_index` | one bounded, resumable indexing pass |

From a shell:

```bash
bin/memindex search "caddy drift check"          # 8 hits, 400-char snippets
bin/memindex search "solo pricing" -k 4 --chars 180
bin/memindex search "dav.lab" --role user --days 30
bin/memindex stats
bin/memindex sessions -n 20
bin/memindex index [--budget 700] [--full]
bin/memindex recall "why did we drop Hindsight"   # JSON, similarity-floored (hook path)
bin/memindex autorecall-report [--days 7] --list 5 # audit the auto-recall hook log
```

Each hit prints `[score] date · role · session title` plus a snippet. The score is a
reciprocal-rank fusion rank, not a probability — ~0.03 is strong. When hits disagree, the
newer date wins: superseded decisions are never deleted, only outranked.

## Auto-recall (opt-in, since 2026-12-15)

The plugin registers one `pre_llm_call` hook (`autorecall.py`): on a turn whose prompt
looks **historical** (past-tense "we decided/when did we/remember when…", or a known project
name inside a question) it runs `recall` for the top 3 hits, drops anything below cosine
similarity 0.70, and appends a ≤600-char dated block to the user message. Hits already
injected in the current session are not repeated, and the current session is excluded from
the search. Everything else — greetings, short replies, slash commands, cron prompts,
non-historical chat — is skipped before any embedding runs. Two mop-up rules keep the gate honest: talking about the
recall tooling itself (memindex, auto-recall, the plugin) never counts as a topic, and
email addresses / URLs are stripped before the entity check (a signature `irving@chirvo.com`
is not a project mention).

Every turn is logged to `$HERMES_HOME/memindex/autorecall.jsonl` with the gate reason, hit
dates/sims, latency and injected size, so the hook can be reviewed instead of trusted:

```bash
bin/memindex autorecall-report --days 7 --list 10
```

Knobs: `MEMINDEX_AUTORECALL=0` (off), `MEMINDEX_AUTORECALL_MIN_SIM` (default 0.70),
`MEMINDEX_AUTORECALL_K` (3), `MEMINDEX_AUTORECALL_CHARS` (600). Costs ~0.7 s per fired
turn; skipped turns cost nothing.

## How it works

- **Source**: `$HERMES_HOME/state.db`, opened read-only (`mode=ro`). Roles `user` and
  `assistant`, content ≥ 40 chars.
- **Index**: `$HERMES_HOME/memindex/index.db` — `docs` + `docs_fts` (FTS5, BM25) +
  `vec_chunks` (`sqlite-vec`, float[384]). Retrieval fuses both rankings.
- **Model**: `BAAI/bge-small-en-v1.5` via fastembed/onnxruntime, CPU. `query_embed` for
  searches, `passage_embed` for indexing.
- **Chunks**: 900 chars, paragraph-aware, hard-split on sentence boundaries.
- **Incremental**: `meta.last_msg_id` commits after every batch, so a kill costs one batch
  and any pass resumes where it stopped.

Measured on a 4 vCPU / 8 GB container: 12,858 messages → 19,765 chunks → 58 MB of index;
~22 chunks/s embedding alone, 8–10/s while the gateway is busy; a search costs ~1.8 s cold
(model load) and ~50 ms warm.

## Gotchas (learned the hard way, kept here on purpose)

1. **`PYTHONPATH` from the host shadows the venv.** Hermes exports its own site-packages;
   onnxruntime then dies with `No module named 'onnxruntime.capi.onnxruntime_pybind11_state'`.
   `bin/memindex` strips `PYTHONPATH`/`PYTHONHOME`/`VIRTUAL_ENV` — always go through it.
2. **Batch size is a memory cliff.** 256 chunks peaked over 2.3 GB and the OOM killer took
   the run; 128 → 1.2 GB; 32 → 0.46 GB. Defaults are 32 chunks / 2 threads / 256 tokens
   (`MEMINDEX_BATCH`, `MEMINDEX_THREADS`, `MEMINDEX_MAX_TOKENS`).
3. **The process arena creeps** over a long run, so `--budget N` bounds a pass and the
   caller re-execs. Cron does one bounded pass per tick.
4. **Some messages are huge** (160 KB assistant turns → ~180 chunks); a pass spends its
   time there, not in the model.
5. **Titles live in `state.db`, not the index** — join them by opening state.db read-only.

## Layout

```
plugin.yaml            Hermes plugin manifest (tools, tags, optional env)
__init__.py            register(ctx): tools + skill + pre_llm_call hook
autorecall.py          opt-in auto-recall hook: gate, inject, log
tools.py               mem_search / mem_stats / mem_index handlers
bin/memindex           wrapper: strips host interpreter vars, runs the venv
bin/setup.sh           idempotent venv + dependency install
cli/memindex.py        the indexer and search CLI (stdlib + sqlite-vec + fastembed)
skills/session-recall  the agent skill: when and how to search
tests/smoke.py         registration + handler smoke test
```

## License

MIT — see `LICENSE`.
