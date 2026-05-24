# agent-run-stats

Accumulate per-run statistics for AI agent sessions.

Record tool calls and LLM turns as they happen, then pull a summary at any point. Zero dependencies.

## Install

```bash
pip install agent-run-stats
```

## Quick start

```python
from agent_run_stats import RunStats

stats = RunStats()

stats.record_turn(input_tokens=120, output_tokens=45, latency_ms=800)
stats.record_tool_call("web_search", latency_ms=320)
stats.record_tool_call("web_search", latency_ms=280)
stats.record_tool_call("read_file", latency_ms=50)
stats.record_error("web_search")

summary = stats.summarize()
print(summary.total_turns)           # 1
print(summary.total_tool_calls)      # 3
print(summary.total_errors)          # 1
print(summary.total_tokens)          # 165
print(summary.by_tool["web_search"].call_count)   # 2
print(summary.by_tool["web_search"].avg_latency_ms)  # 300.0
print(summary.summary_text())
```

## API

### `RunStats`

| Method | Description |
|---|---|
| `record_turn(*, input_tokens, output_tokens, latency_ms)` | Record one LLM turn |
| `record_tool_call(tool_name, *, latency_ms)` | Record one tool invocation |
| `record_error(tool_name)` | Record an error for a tool |
| `summarize()` | Return a `RunSummary` snapshot |
| `tool_stats(tool_name)` | Return `ToolStats` for a tool, or `None` |
| `reset()` | Clear all stats and restart the timer |

Properties: `turn_count`, `tool_call_count`, `error_count`

### `RunSummary`

| Attribute | Description |
|---|---|
| `total_turns` | Number of LLM turns recorded |
| `total_tool_calls` | Total tool invocations |
| `total_errors` | Total error events |
| `total_input_tokens` | Sum of input tokens |
| `total_output_tokens` | Sum of output tokens |
| `total_tokens` | `total_input_tokens + total_output_tokens` |
| `elapsed_ms` | Wall-clock time since run started |
| `avg_turn_latency_ms` | Average LLM turn latency (turns with latency only) |
| `by_tool` | `dict[str, ToolStats]` keyed by tool name |
| `turns` | List of individual `TurnStats` |
| `summary_text()` | Human-readable text report |
| `to_dict()` | JSON-serialisable representation |

### `ToolStats`

Per-tool summary: `call_count`, `error_count`, `total_latency_ms`, `avg_latency_ms`, `error_rate`.

### `TurnStats`

Per-turn record: `input_tokens`, `output_tokens`, `latency_ms`, `total_tokens`.

## License

MIT
