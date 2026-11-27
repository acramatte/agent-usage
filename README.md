# agent-usage

Skills, tool calls and model usage across local coding agents, in one table and one page.

Using several agents and models across machines, but no overall view of which tools,
skills and models they actually use? This project tries to fix that.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/screenshots/dashboard-dark.png">
  <img alt="agent-usage dashboard: spend, model call, tool call, skill and session totals; weekly model calls stacked by harness; 7-day median cost per task with its p25–p75 band; per-model tokens, cache hits and spend; top tools with error rate and p50/p95 duration; skill loads and installed-but-unused skills" src="docs/screenshots/dashboard-light.png">
</picture>

<sub>Synthetic data from <code>scripts/demo-data</code>.</sub>

```sh
uv tool install git+https://github.com/acramatte/agent-usage   # or: uv tool install .
agent-usage agents      # which agents are on this machine, session files, ingested yes/no
agent-usage ingest      # transcripts -> events-<machine>.parquet (+ skills-<machine>.json)
agent-usage ingest --amp   # Amp threads from ampcode.com -> events-ampcode.parquet
agent-usage dashboard   # -> dashboard.html (self-contained) and open it
agent-usage sync --repo <user>/<dataset>   # optional, needs 'agent-usage[sync]'
agent-usage --help     # every command, examples, environment; <command> -h for its options
```

Data lives in `$AGENT_USAGE_DATA`, else `$XDG_DATA_HOME/agent-usage`
(`~/.local/share/agent-usage`); override per command with `--data-dir`.
**Coming from the `uv run ingest.py` scripts:** move `data/*` there first (or pass
`--data-dir ./data`), otherwise sessions Claude Code has already pruned are lost.

Agents are discovered from a vendored copy of
[deja-vu](https://github.com/vshulcz/deja-vu)'s registry
(`agent_usage/registry/`, MIT, commit in `SOURCE`; refresh with
`scripts/update-registry`). Its store paths drive the adapters too, so env
overrides (`CLAUDE_CONFIG_DIR`, `CODEX_HOME`, `HERMES_HOME`, ...) and profiles
(`~/.hermes/profiles/*`, `~/.omp/profiles/*`) are read. Only the six harnesses
below have usage adapters; `agents` lists the rest as found/not found. Amp is read
from its server instead (below).

## Sources

| Harness | Read from | Model usage | Cost | Tools | Skills |
|---|---|---|---|---|---|
| Claude Code | `~/.claude/{projects,transcripts}/**/*.jsonl` (incl. subagents) | per API call, plus per-session totals of background models (title generation, ...) from `cost-state` | session `cost-state`, split by price weight; estimated when absent | `tool_use` / `tool_result` | `Skill` tool, slash commands matching an installed skill |
| Codex | `~/.codex/{sessions,archived_sessions}/**/rollout-*.jsonl` | `token_count` deltas | none | `function_call`, `custom_tool_call` | reads of `…/skills/<name>/SKILL.md` |
| pi | `~/.pi/agent/sessions/**/*.jsonl` | per message | reported per message | `toolCall` / `toolResult` | reads of `SKILL.md` |
| OMP | `~/.omp/agent/sessions/**/*.jsonl`, `~/.omp/profiles/*/agent/sessions` | per message, plus side-model `model_usage` records (e.g. `find`) | reported per call | `toolCall` / `toolResult`, timed from `tool_execution_start` | `skill://<name>` or `SKILL.md` reads |
| Hermes | `~/.hermes/state.db`, `~/.hermes/profiles/*/state.db` (read-only) | `session_model_usage` (per session × model × task) | actual, else estimated | `messages.tool_calls` | `skill_view` |
| Antigravity (IDE and `agy` CLI) | `~/.gemini/antigravity*/brain/*/.system_generated/logs/transcript.jsonl`; project and subagents from `conversation_summaries.db` (read-only) and `subagents/<id>.json` | `PLANNER_RESPONSE` steps (no cache-write or reasoning counts) | none | planner `tool_calls`, answered in order by the steps after them; errors from status and exit code | reads of `SKILL.md` |

Hermes is read from its local database rather than Langfuse: same data, no API keys.

### Amp

Amp keeps threads on ampcode.com (orbs leave nothing on disk), so `agent-usage ingest --amp`
reads them with the `amp` CLI (`amp login` first): `amp threads list`, then for each thread
new or updated since the last run `amp threads export` (messages) and
`amp threads usage --details` (cost and per-model totals). It writes
`events-ampcode.parquet`, the same for every machine: run it on one, and `sync` shares it.

- Model calls: one per assistant message. Requests the export does not show (Task, finder,
  oracle, titles, compaction) are one `detail = 'subagent'` row per model, from the usage
  report minus the messages.
- Cost: per model, Amp's charge plus the list-price estimate for your own provider keys or
  subscriptions, split by price weight; `estimated` when any of it is list price. Orb
  runtime and web search credits are not model calls and are not counted.
- Tools: `tool_use` / `tool_result`, errors from the run status; duration is up to the
  message carrying the turn's results, an upper bound when tools ran in parallel.
- Skills: the `skill` tool.
- The usage report is limited to 60 threads an hour. New threads over the limit are ingested
  without cost and retried on the next run, so a first backfill takes one run per 60 threads.
  An updated thread over the limit keeps its earlier rows, with cost, until a later run reads it.
- Each thread's model calls are checked against the report's token totals; a mismatch, or a
  usage report or export in an unexpected shape, prints a warning with the thread ID to stderr.
  Unreadable threads are skipped and retried next run.
- `amp-threads.json` in the data dir records each thread's state: `complete`, or `no_report`
  (no cost yet, retried). Threads are re-read when they change, or all of them when a new
  version parses threads differently (`PARSER` in `amp.py`; bump it with any parser fix).

## Schema (`events-*.parquet`)

One row per event: `ts, machine, harness, session_id, project, event_type`
(`model_call | tool_call | skill | command`), `name` (model / tool / skill), `detail`,
`n` (call count; >1 only for Hermes aggregates; a Claude Code background-model total counts as 1), token columns, `cost_usd`, `cost_source`
(`reported | estimated`), `duration_ms`, `is_error` (null for a tool call whose transcript ended
before its result), `is_subagent`, `event_id` (the event within its session), `source` (the
file it was read from, `~`-relative, or `ampcode.com`).

Re-running `ingest` replaces the events it reads again and keeps the ones a harness has
since pruned (Claude Code deletes transcripts after ~30 days), file by file: a session whose
subagent file is gone keeps that file's events. Run it regularly.

## Multiple machines

Each machine writes its own `events-<hostname>.parquet`, and `dashboard` reads every
one in the data dir. To share them through a private
[Hugging Face dataset](https://huggingface.co/docs/hub/datasets):

```sh
uv tool install 'agent-usage[sync] @ git+https://github.com/acramatte/agent-usage'
hf auth login                              # once per machine, write token
export AGENT_USAGE_HF_REPO=<user>/<dataset>   # or pass --repo
agent-usage ingest && agent-usage sync && agent-usage dashboard   # on each machine
agent-usage ingest --amp   # before sync, on one machine only
```

`sync` uploads this machine's `events-`/`skills-` files (creating the dataset,
private, if missing) and downloads every other machine's. It never overwrites this
machine's local files with the pushed copies, which can only be older; if they are
missing (a reinstall under the same hostname) it restores them, so the next
`ingest` keeps the sessions pruned since.

One machine owns `events-ampcode.parquet`: it pushes it, with the `amp-threads.json` that
records what it holds, and never pulls it; the others pull it like any other machine's. The
first machine that runs `ingest --amp` and then `sync` becomes the owner, recorded in the
dataset's `owners.json`. Another machine that runs `ingest --amp` does not push its copy
(`sync` says so). `sync --take-over` makes any machine the owner: it adopts the previous
owner's events and `amp-threads.json`, so the next `ingest --amp` continues where that one
stopped. (When the previous owner never pushed `amp-threads.json`, every thread is read again;
each keeps its rows and cost until it is.)

`sync` refuses a dataset that is public; pass `--allow-public` to override.

## Development

```sh
uv run pytest                     # adapters against tests/fixtures/home (synthetic, redacted)
scripts/compare-events a.parquet b.parquet   # counts and sums per harness / event type
scripts/demo-data /tmp/demo && uv run agent-usage dashboard --data-dir /tmp/demo   # README screenshots
```

The screenshots are full-page captures at 1280px wide, 2x, with
`document.documentElement.dataset.theme` set to `light` / `dark`, quantized to 256 colours.
