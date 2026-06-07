"""Tests for agent-run-stats."""

from __future__ import annotations

import pytest

from agent_run_stats import RunStats, ToolStats, TurnStats

# ---------------------------------------------------------------------------
# ToolStats
# ---------------------------------------------------------------------------


def test_tool_stats_defaults():
    ts = ToolStats(tool_name="search")
    assert ts.call_count == 0
    assert ts.error_count == 0
    assert ts.total_latency_ms == 0.0


def test_tool_stats_avg_latency_no_calls():
    ts = ToolStats(tool_name="search")
    assert ts.avg_latency_ms is None


def test_tool_stats_avg_latency():
    ts = ToolStats(tool_name="search", call_count=2, total_latency_ms=300.0)
    assert ts.avg_latency_ms == 150.0


def test_tool_stats_error_rate_no_calls():
    ts = ToolStats(tool_name="search")
    assert ts.error_rate == 0.0


def test_tool_stats_error_rate():
    ts = ToolStats(tool_name="search", call_count=4, error_count=1)
    assert ts.error_rate == 0.25


def test_tool_stats_to_dict():
    ts = ToolStats(
        tool_name="read_file", call_count=3, error_count=0, total_latency_ms=90.0
    )
    d = ts.to_dict()
    assert d["tool_name"] == "read_file"
    assert d["call_count"] == 3
    assert d["avg_latency_ms"] == 30.0


# ---------------------------------------------------------------------------
# TurnStats
# ---------------------------------------------------------------------------


def test_turn_stats_defaults():
    t = TurnStats()
    assert t.input_tokens == 0
    assert t.output_tokens == 0
    assert t.latency_ms is None


def test_turn_stats_total_tokens():
    t = TurnStats(input_tokens=100, output_tokens=50)
    assert t.total_tokens == 150


def test_turn_stats_to_dict():
    t = TurnStats(input_tokens=80, output_tokens=40, latency_ms=500.0)
    d = t.to_dict()
    assert d["input_tokens"] == 80
    assert d["output_tokens"] == 40
    assert d["latency_ms"] == 500.0
    assert d["total_tokens"] == 120


def test_turn_stats_to_dict_no_latency():
    d = TurnStats(input_tokens=10, output_tokens=5).to_dict()
    assert d["latency_ms"] is None
    assert d["total_tokens"] == 15


# ---------------------------------------------------------------------------
# RunStats — basic recording
# ---------------------------------------------------------------------------


def test_initial_state():
    stats = RunStats()
    assert stats.turn_count == 0
    assert stats.tool_call_count == 0
    assert stats.error_count == 0


def test_record_turn_basic():
    stats = RunStats()
    turn = stats.record_turn(input_tokens=100, output_tokens=50, latency_ms=600.0)
    assert isinstance(turn, TurnStats)
    assert turn.input_tokens == 100
    assert turn.output_tokens == 50
    assert turn.latency_ms == 600.0
    assert stats.turn_count == 1


def test_record_turn_no_latency():
    stats = RunStats()
    turn = stats.record_turn(input_tokens=50, output_tokens=20)
    assert turn.latency_ms is None


def test_record_multiple_turns():
    stats = RunStats()
    stats.record_turn(input_tokens=100, output_tokens=50)
    stats.record_turn(input_tokens=200, output_tokens=80)
    assert stats.turn_count == 2


def test_record_tool_call_creates_entry():
    stats = RunStats()
    ts = stats.record_tool_call("web_search", latency_ms=300.0)
    assert ts.tool_name == "web_search"
    assert ts.call_count == 1
    assert ts.total_latency_ms == 300.0
    assert stats.tool_call_count == 1


def test_record_tool_call_accumulates():
    stats = RunStats()
    stats.record_tool_call("web_search", latency_ms=200.0)
    stats.record_tool_call("web_search", latency_ms=400.0)
    ts = stats.tool_stats("web_search")
    assert ts is not None
    assert ts.call_count == 2
    assert ts.total_latency_ms == 600.0


def test_record_multiple_tools():
    stats = RunStats()
    stats.record_tool_call("web_search")
    stats.record_tool_call("read_file")
    stats.record_tool_call("web_search")
    assert stats.tool_call_count == 3
    assert stats.tool_stats("web_search").call_count == 2
    assert stats.tool_stats("read_file").call_count == 1


def test_record_error_existing_tool():
    stats = RunStats()
    stats.record_tool_call("web_search")
    stats.record_error("web_search")
    ts = stats.tool_stats("web_search")
    assert ts.error_count == 1
    assert stats.error_count == 1


def test_record_error_creates_entry():
    stats = RunStats()
    stats.record_error("new_tool")
    ts = stats.tool_stats("new_tool")
    assert ts is not None
    assert ts.error_count == 1
    assert ts.call_count == 0


def test_error_rate_reflects_recorded_calls_and_errors():
    stats = RunStats()
    for _ in range(4):
        stats.record_tool_call("web_search")
    stats.record_error("web_search")
    ts = stats.tool_stats("web_search")
    assert ts is not None
    assert ts.error_rate == 0.25


def test_tool_stats_unknown_returns_none():
    stats = RunStats()
    assert stats.tool_stats("nonexistent") is None


# ---------------------------------------------------------------------------
# RunStats — summarize()
# ---------------------------------------------------------------------------


def test_summarize_empty():
    stats = RunStats()
    summary = stats.summarize()
    assert summary.total_turns == 0
    assert summary.total_tool_calls == 0
    assert summary.total_errors == 0
    assert summary.total_input_tokens == 0
    assert summary.total_output_tokens == 0
    assert summary.total_tokens == 0


def test_summarize_tokens():
    stats = RunStats()
    stats.record_turn(input_tokens=100, output_tokens=50)
    stats.record_turn(input_tokens=200, output_tokens=80)
    summary = stats.summarize()
    assert summary.total_input_tokens == 300
    assert summary.total_output_tokens == 130
    assert summary.total_tokens == 430


def test_summarize_tool_calls():
    stats = RunStats()
    stats.record_tool_call("a", latency_ms=100.0)
    stats.record_tool_call("b", latency_ms=200.0)
    stats.record_tool_call("a", latency_ms=300.0)
    summary = stats.summarize()
    assert summary.total_tool_calls == 3
    assert "a" in summary.by_tool
    assert "b" in summary.by_tool
    assert summary.by_tool["a"].call_count == 2
    assert summary.by_tool["b"].call_count == 1


def test_summarize_errors():
    stats = RunStats()
    stats.record_error("tool_x")
    stats.record_error("tool_x")
    summary = stats.summarize()
    assert summary.total_errors == 2


def test_summarize_elapsed_ms_positive():
    calls = [0.0, 1.5]  # start, summarize
    idx = 0

    def fake_clock():
        nonlocal idx
        v = calls[idx]
        idx += 1
        return v

    stats = RunStats(clock=fake_clock)
    summary = stats.summarize()
    assert summary.elapsed_ms == pytest.approx(1500.0, abs=1.0)


def test_summarize_avg_turn_latency():
    stats = RunStats()
    stats.record_turn(latency_ms=400.0)
    stats.record_turn(latency_ms=600.0)
    summary = stats.summarize()
    assert summary.avg_turn_latency_ms == 500.0


def test_summarize_avg_turn_latency_none_when_empty():
    stats = RunStats()
    assert stats.summarize().avg_turn_latency_ms is None


def test_summarize_avg_turn_latency_skips_none():
    stats = RunStats()
    stats.record_turn(latency_ms=None)
    stats.record_turn(latency_ms=400.0)
    summary = stats.summarize()
    assert summary.avg_turn_latency_ms == 400.0


def test_summarize_turns_list():
    stats = RunStats()
    stats.record_turn(input_tokens=10, output_tokens=5)
    summary = stats.summarize()
    assert len(summary.turns) == 1
    assert summary.turns[0].input_tokens == 10


def test_summarize_is_snapshot():
    stats = RunStats()
    summary1 = stats.summarize()
    stats.record_turn(input_tokens=50, output_tokens=20)
    summary2 = stats.summarize()
    assert summary1.total_turns == 0
    assert summary2.total_turns == 1


# ---------------------------------------------------------------------------
# RunSummary — text and dict
# ---------------------------------------------------------------------------


def test_summary_text_contains_key_fields():
    stats = RunStats()
    stats.record_turn(input_tokens=100, output_tokens=50)
    stats.record_tool_call("search", latency_ms=200.0)
    text = stats.summarize().summary_text()
    assert "turns=1" in text
    assert "tool_calls=1" in text
    assert "search" in text


def test_summary_to_dict_keys():
    stats = RunStats()
    d = stats.summarize().to_dict()
    assert "total_turns" in d
    assert "total_tool_calls" in d
    assert "total_errors" in d
    assert "total_tokens" in d
    assert "elapsed_ms" in d
    assert "by_tool" in d
    assert "turns" in d


def test_summary_to_dict_by_tool():
    stats = RunStats()
    stats.record_tool_call("x", latency_ms=50.0)
    d = stats.summarize().to_dict()
    assert "x" in d["by_tool"]
    assert d["by_tool"]["x"]["call_count"] == 1


def test_summary_to_dict_turns():
    stats = RunStats()
    stats.record_turn(input_tokens=10, output_tokens=5, latency_ms=120.0)
    d = stats.summarize().to_dict()
    assert d["turns"] == [
        {
            "input_tokens": 10,
            "output_tokens": 5,
            "latency_ms": 120.0,
            "total_tokens": 15,
        }
    ]


def test_summary_text_error_only_tool_shows_no_avg():
    stats = RunStats()
    stats.record_error("flaky")
    text = stats.summarize().summary_text()
    assert "flaky: calls=0 errors=1 avg_ms=None" in text


# ---------------------------------------------------------------------------
# RunStats — reset
# ---------------------------------------------------------------------------


def test_reset_clears_state():
    stats = RunStats()
    stats.record_turn(input_tokens=100, output_tokens=50)
    stats.record_tool_call("tool_a")
    stats.record_error("tool_a")
    stats.reset()
    assert stats.turn_count == 0
    assert stats.tool_call_count == 0
    assert stats.error_count == 0
    assert stats.tool_stats("tool_a") is None


def test_reset_resets_timer():
    calls = [0.0, 2.0, 3.0]  # start, reset, summarize
    idx = 0

    def fake_clock():
        nonlocal idx
        v = calls[idx]
        idx += 1
        return v

    stats = RunStats(clock=fake_clock)
    stats.reset()
    summary = stats.summarize()
    assert summary.elapsed_ms == pytest.approx(1000.0, abs=1.0)
