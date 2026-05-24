"""Per-run statistics for AI agent sessions.

Record tool calls and LLM turns as they happen, then pull a
:class:`RunSummary` at any point during or after the run.

Example::

    from agent_run_stats import RunStats

    stats = RunStats()

    stats.record_turn(input_tokens=120, output_tokens=45, latency_ms=800)
    stats.record_tool_call("web_search", latency_ms=320)
    stats.record_tool_call("web_search", latency_ms=280)
    stats.record_tool_call("read_file", latency_ms=50)
    stats.record_error("web_search")

    summary = stats.summarize()
    print(summary.total_turns)        # 1
    print(summary.total_tool_calls)   # 3
    print(summary.total_errors)       # 1
    print(summary.by_tool["web_search"].call_count)   # 2
    print(summary.total_input_tokens) # 120
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolStats:
    """Accumulated statistics for a single tool.

    Attributes:
        tool_name:       Name of the tool.
        call_count:      Number of times the tool was called.
        error_count:     Number of errors recorded for this tool.
        total_latency_ms: Sum of all recorded latencies in milliseconds.
    """

    tool_name: str
    call_count: int = 0
    error_count: int = 0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float | None:
        """Average latency in milliseconds, or ``None`` if no calls recorded."""
        if self.call_count == 0:
            return None
        return self.total_latency_ms / self.call_count

    @property
    def error_rate(self) -> float:
        """Error rate as a fraction 0.0–1.0 (0.0 when no calls)."""
        if self.call_count == 0:
            return 0.0
        return self.error_count / self.call_count

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return {
            "tool_name": self.tool_name,
            "call_count": self.call_count,
            "error_count": self.error_count,
            "total_latency_ms": self.total_latency_ms,
            "avg_latency_ms": self.avg_latency_ms,
            "error_rate": self.error_rate,
        }


@dataclass
class TurnStats:
    """Statistics for a single LLM turn.

    Attributes:
        input_tokens:  Tokens in the prompt.
        output_tokens: Tokens in the response.
        latency_ms:    Round-trip latency in milliseconds, or ``None``.
    """

    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float | None = None

    @property
    def total_tokens(self) -> int:
        """Sum of input and output tokens."""
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
            "total_tokens": self.total_tokens,
        }


@dataclass
class RunSummary:
    """Snapshot summary of a :class:`RunStats` instance.

    Attributes:
        total_turns:        Number of LLM turns recorded.
        total_tool_calls:   Total tool invocations across all tools.
        total_errors:       Total error events across all tools.
        total_input_tokens: Sum of input tokens across all turns.
        total_output_tokens: Sum of output tokens across all turns.
        elapsed_ms:         Wall-clock time since the run started, in ms.
        by_tool:            Per-tool stats keyed by tool name.
        turns:              Individual :class:`TurnStats` records.
    """

    total_turns: int
    total_tool_calls: int
    total_errors: int
    total_input_tokens: int
    total_output_tokens: int
    elapsed_ms: float
    by_tool: dict[str, ToolStats]
    turns: list[TurnStats]

    @property
    def total_tokens(self) -> int:
        """Sum of all input and output tokens."""
        return self.total_input_tokens + self.total_output_tokens

    @property
    def avg_turn_latency_ms(self) -> float | None:
        """Average LLM turn latency (only turns with recorded latency)."""
        latencies = [t.latency_ms for t in self.turns if t.latency_ms is not None]
        if not latencies:
            return None
        return sum(latencies) / len(latencies)

    def summary_text(self) -> str:
        """Return a compact human-readable summary."""
        lines = [
            f"turns={self.total_turns}",
            f"tool_calls={self.total_tool_calls}",
            f"errors={self.total_errors}",
            f"tokens={self.total_tokens}"
            f" (in={self.total_input_tokens} out={self.total_output_tokens})",
            f"elapsed_ms={self.elapsed_ms:.1f}",
        ]
        for name, ts in sorted(self.by_tool.items()):
            lines.append(
                f"  {name}: calls={ts.call_count}"
                f" errors={ts.error_count}"
                f" avg_ms={ts.avg_latency_ms}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serialisable dict."""
        return {
            "total_turns": self.total_turns,
            "total_tool_calls": self.total_tool_calls,
            "total_errors": self.total_errors,
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "elapsed_ms": self.elapsed_ms,
            "avg_turn_latency_ms": self.avg_turn_latency_ms,
            "by_tool": {k: v.to_dict() for k, v in self.by_tool.items()},
            "turns": [t.to_dict() for t in self.turns],
        }


class RunStats:
    """Accumulate statistics for a single agent run.

    Create one instance per run.  Call :meth:`record_tool_call`,
    :meth:`record_turn`, and :meth:`record_error` as events happen.
    Call :meth:`summarize` at any point to get a :class:`RunSummary`.

    Args:
        clock: Optional callable returning the current time in seconds
               (monotonic).  Defaults to :func:`time.monotonic`.
    """

    def __init__(self, *, clock: Any = None) -> None:
        self._clock = clock if clock is not None else time.monotonic
        self._start: float = self._clock()
        self._tool_stats: dict[str, ToolStats] = {}
        self._turns: list[TurnStats] = []
        self._total_tool_calls: int = 0
        self._total_errors: int = 0

    # ------------------------------------------------------------------
    # Recording methods
    # ------------------------------------------------------------------

    def record_turn(
        self,
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        latency_ms: float | None = None,
    ) -> TurnStats:
        """Record one LLM turn.

        Args:
            input_tokens:  Number of tokens in the prompt.
            output_tokens: Number of tokens in the response.
            latency_ms:    Round-trip latency in milliseconds.

        Returns:
            The :class:`TurnStats` that was appended.
        """
        turn = TurnStats(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
        )
        self._turns.append(turn)
        return turn

    def record_tool_call(
        self,
        tool_name: str,
        *,
        latency_ms: float = 0.0,
    ) -> ToolStats:
        """Record one tool invocation.

        Args:
            tool_name:  Name of the tool that was called.
            latency_ms: Execution latency in milliseconds.

        Returns:
            The :class:`ToolStats` for that tool (updated in place).
        """
        if tool_name not in self._tool_stats:
            self._tool_stats[tool_name] = ToolStats(tool_name=tool_name)
        ts = self._tool_stats[tool_name]
        ts.call_count += 1
        ts.total_latency_ms += latency_ms
        self._total_tool_calls += 1
        return ts

    def record_error(self, tool_name: str) -> ToolStats:
        """Record an error for *tool_name*.

        The tool does not have to have been called via :meth:`record_tool_call`
        first; a new :class:`ToolStats` entry will be created if needed.

        Args:
            tool_name: Name of the tool that errored.

        Returns:
            The updated :class:`ToolStats` for that tool.
        """
        if tool_name not in self._tool_stats:
            self._tool_stats[tool_name] = ToolStats(tool_name=tool_name)
        ts = self._tool_stats[tool_name]
        ts.error_count += 1
        self._total_errors += 1
        return ts

    def reset(self) -> None:
        """Reset all accumulated statistics and restart the timer."""
        self._start = self._clock()
        self._tool_stats.clear()
        self._turns.clear()
        self._total_tool_calls = 0
        self._total_errors = 0

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def summarize(self) -> RunSummary:
        """Return a :class:`RunSummary` snapshot of the current state."""
        now = self._clock()
        elapsed_ms = (now - self._start) * 1000.0
        total_input = sum(t.input_tokens for t in self._turns)
        total_output = sum(t.output_tokens for t in self._turns)
        return RunSummary(
            total_turns=len(self._turns),
            total_tool_calls=self._total_tool_calls,
            total_errors=self._total_errors,
            total_input_tokens=total_input,
            total_output_tokens=total_output,
            elapsed_ms=elapsed_ms,
            by_tool=dict(self._tool_stats),
            turns=list(self._turns),
        )

    def tool_stats(self, tool_name: str) -> ToolStats | None:
        """Return :class:`ToolStats` for *tool_name*, or ``None`` if not seen."""
        return self._tool_stats.get(tool_name)

    @property
    def turn_count(self) -> int:
        """Number of turns recorded so far."""
        return len(self._turns)

    @property
    def tool_call_count(self) -> int:
        """Total tool calls recorded so far."""
        return self._total_tool_calls

    @property
    def error_count(self) -> int:
        """Total errors recorded so far."""
        return self._total_errors
