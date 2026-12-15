---
name: session-recall
description: "Recall decisions from past Hermes sessions with mem_search."
version: 1.0.0
author: Futaba (Hermes)
license: MIT
platforms: [linux, darwin]
metadata:
  hermes:
    tags: [memory, recall, sessions, sqlite, embeddings]
---

# Session recall with memindex

`mem_search` answers "what did we decide about X", "when did we talk about Y", "find the
command we used" across every past Hermes session — locally, with no API key, no network
call and no daemon. Hits come back dated, so the answer can be cited.

## When to use it

Reach for `mem_search` **without being asked** when:

- the question needs history older than this chat: decisions, prices, hostnames, ports,
  commands, "we tried this before";
- you are about to say "I don't have that" — the answer is often in some past session;
- you are about to redo work: check whether a spike, review or migration already happened.

Do **not** use it for facts that belong in MEMORY.md/USER.md (what is true now), or for
anything already in this conversation (what just happened).

## How to call it

```
mem_search(query="solo pricing decision", k=4, chars=180)     # cheapest useful call
mem_search(query="upsd unreachable", days=30, role="assistant")
mem_stats()                                                    # coverage and staleness
mem_index(budget=250)                                          # catch up recent sessions
```

Start at `k=4, chars=180`; widen only when the hits are off-topic. A normal lookup costs
~800 characters of context.

## Reading the results

```
[0.0325] 2026-12-05 21:45 · assistant · OneClickHermes.com launch TODO list
  Line is live, and it inherits: Solo shows it directly…
```

- `[score]` is a reciprocal-rank fusion score, **not** a probability: ~0.03 is a strong
  hit, ~0.01 is weak. A 0.028 that answers the question beats a 0.031 that merely
  mentions it.
- Cite the date of the hit you rely on.
- When two hits disagree, **the newer one is true**. The index never deletes a superseded
  decision — that is the point — so old prices and old plans stay visible forever.
- No hits usually means wording, not absence: retry with fewer, plainer words before
  concluding the thing never happened.

## Auto-recall block

Since 2026-12-15 a `pre_llm_call` hook may append a short block headed
`memindex auto-recall · past sessions...` to a historical prompt: up to 3 dated hits,
≤600 chars, current session excluded. Those are leads from the same index — cite the date,
and call `mem_search` when you need the full passage.

## Maintenance

An hourly cron job normally keeps the index current; `mem_index` is for catching up on
demand. `mem_stats` shows the newest indexed message — if it lags far behind now, run a
pass. The index is derived data: deleting the file under `$HERMES_HOME/memindex/` costs
nothing but a rebuild (`bin/memindex index --full`).
