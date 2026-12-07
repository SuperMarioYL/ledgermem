"""Tests for the concrete adapters + LedgerMem trace JSONL round-trip.

Guards the claude-mem schema mapping (a previously caught drift): snake_case
ObservationRow with ``text``/``narrative`` fallback + JSON-encoded
``facts``/``concepts``; SessionSummaryRow content concatenated from
``request``/``investigated``/``learned``/``completed``/``next_steps``/``notes``;
``sessions[]`` skipped; mem0 ``{"results": [...]}`` -> ``memory``.
"""

from __future__ import annotations

from pathlib import Path

from ledgermem.adapters.jsonl import (
    ClaudeMemAdapter,
    Mem0Adapter,
    Trace,
    get_adapter,
    read_trace,
    write_trace,
)

FIXTURES = Path(__file__).parent / "fixtures"
CLAUDE_MEM_EXPORT = FIXTURES / "sample_claude_mem_export.json"
TRACE = FIXTURES / "sample_turn.jsonl"


# ---------------------------------------------------------------------------
# claude-mem export.json
# ---------------------------------------------------------------------------


def test_claude_mem_maps_observation_text() -> None:
    rows = ClaudeMemAdapter().load_rows(CLAUDE_MEM_EXPORT)
    obs = [r for r in rows if r["role"] == "observation"]
    # Two observations: id 101 has text; id 102 has empty text -> narrative fallback.
    by_id = {r["external_id"]: r for r in obs}
    assert by_id["101"]["content"].startswith("This project rate-limits")
    # id 102 has text="" so it must fall back to narrative, NOT be dropped/blank.
    assert by_id["102"]["content"].startswith("The /login endpoint lives")


def test_claude_mem_decodes_json_encoded_facts_concepts() -> None:
    rows = ClaudeMemAdapter().load_rows(CLAUDE_MEM_EXPORT)
    obs101 = next(r for r in rows if r["external_id"] == "101")
    # facts/concepts arrive as JSON-encoded strings; the adapter json.loads them.
    assert obs101["raw_json"]["facts"] == ["uses slowapi", "limiter in api/limits.py"]
    assert obs101["raw_json"]["concepts"] == ["rate-limiting", "middleware"]
    # Null facts/concepts (id 102) decode to None without raising.
    obs102 = next(r for r in rows if r["external_id"] == "102")
    assert obs102["raw_json"]["facts"] is None
    assert obs102["raw_json"]["concepts"] is None


def test_claude_mem_summary_concatenates_fields() -> None:
    rows = ClaudeMemAdapter().load_rows(CLAUDE_MEM_EXPORT)
    summaries = [r for r in rows if r["role"] == "summary"]
    assert len(summaries) == 1  # a text-only mapping would drop this entirely
    content = summaries[0]["content"]
    # Content is built from the SessionSummaryRow's fields, not text/narrative.
    assert "Request: Add a rate limiter" in content
    assert "Investigated:" in content
    assert "Learned:" in content
    assert "Next steps:" in content
    assert "Notes:" in content


def test_claude_mem_maps_prompt_row() -> None:
    rows = ClaudeMemAdapter().load_rows(CLAUDE_MEM_EXPORT)
    prompts = [r for r in rows if r["role"] == "prompt"]
    assert len(prompts) == 1
    assert prompts[0]["external_id"] == "401"
    assert "rate limiting and input validation" in prompts[0]["content"]


def test_claude_mem_skips_sessions_metadata() -> None:
    rows = ClaudeMemAdapter().load_rows(CLAUDE_MEM_EXPORT)
    # sessions[] is SDK metadata, never a memory row. 2 obs + 1 summary + 1 prompt.
    assert len(rows) == 4
    assert all(r["source"] == "claude-mem" for r in rows)
    # No row should carry the sessions[] sdk_version marker.
    assert all("sdk_version" not in r.get("raw_json", {}) for r in rows)


# ---------------------------------------------------------------------------
# mem0 get_all()
# ---------------------------------------------------------------------------


def test_mem0_maps_memory_field(tmp_path: Path) -> None:
    dump = tmp_path / "mem0.json"
    dump.write_text(
        '{"results": ['
        '{"id": "m1", "memory": "user likes pytest", "metadata": {}, '
        '"created_at": "2026-07-01"},'
        '{"id": "m2", "memory": "", "metadata": {}}'
        ']}',
        encoding="utf-8",
    )
    rows = Mem0Adapter().load_rows(dump)
    # The blank-memory row is skipped; the good one maps memory -> content.
    assert len(rows) == 1
    assert rows[0]["content"] == "user likes pytest"
    assert rows[0]["external_id"] == "m1"
    assert rows[0]["role"] == "observation"
    assert rows[0]["source"] == "mem0"


def test_get_adapter_registry() -> None:
    assert isinstance(get_adapter("claude-mem"), ClaudeMemAdapter)
    assert isinstance(get_adapter("mem0"), Mem0Adapter)


# ---------------------------------------------------------------------------
# LedgerMem trace JSONL round-trip
# ---------------------------------------------------------------------------


def test_read_sample_trace() -> None:
    trace = read_trace(TRACE)
    assert trace.prompt.startswith("In api/server.py")
    assert trace.turn_key == "sample-claude-code-turn-001"
    assert trace.endpoint["seed"] == 42
    assert len(trace.rows) == 7
    # messages() renders a system memory block + user prompt.
    messages = trace.messages()
    assert messages[0]["role"] == "system"
    assert messages[-1]["role"] == "user"
    # Ablating one row drops it from the system block.
    ablated = trace.messages(rows=trace.rows[1:])
    assert trace.rows[0]["content"] not in ablated[0]["content"]


def test_trace_write_read_round_trip(tmp_path: Path) -> None:
    trace = Trace(
        prompt="do the thing",
        rows=[
            {
                "source": "mem0",
                "role": "observation",
                "content": "a fact",
                "external_id": "x1",
                "raw_json": {"id": "x1"},
            }
        ],
        endpoint={"model": "gpt-4o-mini", "seed": 7, "temperature": 0.0},
        turn_key="t-9",
    )
    path = write_trace(trace, tmp_path / "out.jsonl")
    reloaded = read_trace(path)
    assert reloaded.prompt == "do the thing"
    assert reloaded.turn_key == "t-9"
    assert reloaded.endpoint["seed"] == 7
    assert len(reloaded.rows) == 1
    assert reloaded.rows[0]["content"] == "a fact"


def test_capture_from_claude_mem_export_persists_rows(tmp_path: Path) -> None:
    from ledgermem import capture
    from ledgermem.store import LedgerStore

    ledger_path = str(tmp_path / "cap.db")
    turn_id = capture.run_capture(
        trace=str(CLAUDE_MEM_EXPORT), ledger_path=ledger_path, source="claude-mem"
    )
    store = LedgerStore.open(ledger_path)
    try:
        rows = store.get_memory_rows(turn_id)
        # 2 obs + 1 summary + 1 prompt, sessions[] skipped.
        assert len(rows) == 4
        roles = sorted(r.role for r in rows)
        assert roles == ["observation", "observation", "prompt", "summary"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# v0.4.0 — ship-native-adapter-claude-mem-or-mem0
# ---------------------------------------------------------------------------


def test_claude_mem_adapter_is_a_canonical_native_module() -> None:
    """The native claude-mem adapter ships as its own module (v0.4.0).

    Regression for ship-native-adapter-claude-mem-or-mem0: v0.3.0 forced a
    hand-transform into the generic JSONL format; v0.4.0 ships a native adapter
    implementing ``adapters/base.MemoryAdapter`` so a user runs ``ledgermem
    capture ./export.json --source claude-mem`` directly against their store
    with no hand-transform. The canonical home is ``ledgermem.adapters.
    claude_mem`` (a real module, not a stub), and the adapter registry hands out
    THAT class — no shadow duplicate of the old in-jsonl definition.
    """
    import ledgermem.adapters.claude_mem as claude_mem_module

    from ledgermem.adapters.base import MemoryAdapter
    from ledgermem.adapters.claude_mem import ClaudeMemAdapter as CanonicalAdapter
    from ledgermem.adapters.jsonl import ClaudeMemAdapter as ReexportedAdapter
    from ledgermem.adapters.jsonl import get_adapter

    # The canonical module is a first-class importable path (not only via jsonl).
    assert hasattr(claude_mem_module, "ClaudeMemAdapter")
    # It is a real native adapter implementing the MemoryAdapter seam.
    assert issubclass(CanonicalAdapter, MemoryAdapter)
    assert CanonicalAdapter().source == "claude-mem"
    # The jsonl re-export is the SAME class object (no shadow duplicate).
    assert ReexportedAdapter is CanonicalAdapter
    # The registry hands out the canonical class.
    assert isinstance(get_adapter("claude-mem"), CanonicalAdapter)


# ---------------------------------------------------------------------------
# v0.9.0 — fix-trace-jsonl-non-object-line / fix-capture-sidecar-non-object-json
# ---------------------------------------------------------------------------


def test_read_trace_rejects_non_object_record_lines(tmp_path: Path) -> None:
    """A valid-JSON, non-object line is a ValueError, not an AttributeError.

    Regression for fix-trace-jsonl-non-object-line: read_trace called
    obj.get("kind") on every parsed line, so a line like "[1, 2, 3]" (valid
    JSON, wrong shape) raised AttributeError — outside run_replay's caught
    tuple — and escaped cli.main as a raw traceback instead of the documented
    malformed-trace ValueError.
    """
    import pytest

    for payload in ('[1, 2, 3]\n', '"just a string"\n', "42\n", "null\n"):
        path = tmp_path / "trace.jsonl"
        path.write_text(payload, encoding="utf-8")
        with pytest.raises(ValueError, match="must be a JSON object"):
            read_trace(path)


def test_read_trace_rejects_non_object_endpoint(tmp_path: Path) -> None:
    """A turn record whose endpoint is not an object is a clean ValueError.

    Regression for fix-trace-jsonl-non-object-line: a non-object endpoint
    later crashed warn_endpoint_credentials (endpoint.get) with an
    AttributeError. It must be rejected at load time.
    """
    import pytest

    path = tmp_path / "trace.jsonl"
    path.write_text(
        '{"kind": "turn", "prompt": "hi", "endpoint": [1, 2]}\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="'endpoint' must be a JSON object"):
        read_trace(path)


def test_capture_sidecar_non_object_json_is_valueerror(tmp_path: Path) -> None:
    """A non-object <trace>.turn.json sidecar is a ValueError, not AttributeError.

    Regression for fix-capture-sidecar-non-object-json: load_trace parsed the
    sidecar and called meta.get directly, so a sidecar like "[1, 2, 3]"
    crashed capture past run_capture's error guard as a raw AttributeError.
    """
    import pytest

    from ledgermem import capture

    export = tmp_path / "export.json"
    export.write_text(
        '{"observations": [{"id": 1, "text": "some observed fact"}]}',
        encoding="utf-8",
    )
    sidecar = tmp_path / "export.json.turn.json"
    sidecar.write_text("[1, 2, 3]\n", encoding="utf-8")

    with pytest.raises(ValueError, match="turn descriptor must be a JSON object"):
        capture.load_trace(str(export), "claude-mem")


# ---------------------------------------------------------------------------
# v0.10.0 — fix-trace-field-type-raw-traceback
# ---------------------------------------------------------------------------


def _one_line_trace(tmp_path: Path, turn: dict, row: dict | None = None) -> Path:
    import json

    lines = [json.dumps({"kind": "turn", **turn})]
    if row is not None:
        lines.append(json.dumps({"kind": "row", **row}))
    path = tmp_path / "trace.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_read_trace_rejects_non_string_prompt(tmp_path: Path) -> None:
    """A turn `prompt` that is an object is a line-numbered ValueError.

    Regression for fix-trace-field-type-raw-traceback: read_trace accepted any
    JSON value, and a dict prompt reached the SQLite NOT NULL/binder as a
    sqlite3 error after the trace was otherwise accepted — past capture's and
    replay's caught tuple, i.e. a raw traceback.
    """
    import pytest

    path = _one_line_trace(tmp_path, {"prompt": {"nested": "object"}})
    with pytest.raises(ValueError, match=r":1: turn record 'prompt' must be a string"):
        read_trace(path)


def test_read_trace_rejects_list_turn_key(tmp_path: Path) -> None:
    """A `turn_key` that is a list is a clean ValueError, not a bind error."""
    import pytest

    path = _one_line_trace(tmp_path, {"prompt": "p", "turn_key": ["list-key"]})
    with pytest.raises(
        ValueError, match=r"turn record 'turn_key' must be a string or null"
    ):
        read_trace(path)


def test_read_trace_rejects_non_string_baseline_output(tmp_path: Path) -> None:
    """A truthy non-string `baseline_output` is a clean ValueError."""
    import pytest

    path = _one_line_trace(tmp_path, {"prompt": "p", "baseline_output": {"a": 1}})
    with pytest.raises(
        ValueError, match=r"turn record 'baseline_output' must be a string"
    ):
        read_trace(path)


def test_read_trace_rejects_non_string_row_content(tmp_path: Path) -> None:
    """A row whose `content` is an object is a line-numbered ValueError."""
    import pytest

    path = _one_line_trace(
        tmp_path,
        {"prompt": "p"},
        {"source": "claude-mem", "role": "observation", "content": {"nested": 1}},
    )
    with pytest.raises(ValueError, match=r":2: row record 'content' must be a string"):
        read_trace(path)


def test_read_trace_rejects_list_external_id(tmp_path: Path) -> None:
    """A row `external_id` that cannot bind to SQLite is rejected at load."""
    import pytest

    path = _one_line_trace(
        tmp_path,
        {"prompt": "p"},
        {
            "source": "claude-mem",
            "role": "observation",
            "content": "c",
            "external_id": ["not", "scalar"],
        },
    )
    with pytest.raises(
        ValueError, match=r"row record 'external_id' must be a string, integer, or null"
    ):
        read_trace(path)


def test_read_trace_still_accepts_integer_external_id(tmp_path: Path) -> None:
    """An integer native id keeps working (adapters coerce ints to strings).

    Guards the new type check against over-strictness: a hand-written trace may
    carry the store's integer id directly, which SQLite binds fine.
    """
    path = _one_line_trace(
        tmp_path,
        {"prompt": "p"},
        {
            "source": "claude-mem",
            "role": "observation",
            "content": "c",
            "external_id": 101,
        },
    )
    trace = read_trace(path)
    assert trace.rows[0]["external_id"] == 101


# ---------------------------------------------------------------------------
# v0.11.0 — fix-native-adapter-malformed-export-traceback
# ---------------------------------------------------------------------------


def test_claude_mem_non_object_export_is_valueerror() -> None:
    """A JSON array / primitive export is a ValueError, not an AttributeError.

    Regression for fix-native-adapter-malformed-export-traceback: rows_from_export
    called data.get on the parsed export, so an export like ``[]`` reached
    ``'list' object has no attribute 'get'`` — an AttributeError outside
    capture.load_trace's ValueError guard, i.e. a raw CLI traceback.
    """
    import pytest

    adapter = ClaudeMemAdapter()
    for bad in ([], None, "oops", 3):
        with pytest.raises(ValueError, match="export must be a JSON object"):
            adapter.rows_from_export(bad)  # type: ignore[arg-type]


def test_claude_mem_non_list_section_is_valueerror() -> None:
    """A present but non-list section is a named ValueError, not iteration junk."""
    import pytest

    with pytest.raises(ValueError, match="'observations' must be a list"):
        ClaudeMemAdapter().rows_from_export({"observations": "oops"})
    with pytest.raises(ValueError, match="'summaries' must be a list"):
        ClaudeMemAdapter().rows_from_export({"summaries": {"request": "x"}})


def test_claude_mem_non_object_section_item_is_valueerror() -> None:
    """A null/string/array element is a named ValueError (field + index)."""
    import pytest

    with pytest.raises(
        ValueError, match=r"observations\[0\] must be a JSON object"
    ):
        ClaudeMemAdapter().rows_from_export({"observations": [None]})
    with pytest.raises(
        ValueError, match=r"prompts\[1\] must be a JSON object"
    ):
        ClaudeMemAdapter().rows_from_export(
            {"prompts": [{"text": "ok"}, ["not-a-row"]]}
        )


def test_claude_mem_non_string_text_field_is_coerced() -> None:
    """A numeric/object text field maps to str content instead of crashing."""
    rows = ClaudeMemAdapter().rows_from_export(
        {"observations": [{"id": 7, "text": 12345}]}
    )
    assert [r["content"] for r in rows] == ["12345"]
    rows = ClaudeMemAdapter().rows_from_export(
        {"observations": [{"id": 8, "narrative": {"body": "structured"}}]}
    )
    assert rows[0]["content"] == str({"body": "structured"})


def test_mem0_malformed_results_is_valueerror() -> None:
    """mem0 validates the dump shape: no AttributeError from .get/.strip."""
    import pytest

    adapter = Mem0Adapter()
    for bad in (None, "oops", 3):
        with pytest.raises(ValueError, match="must be a JSON object or list"):
            adapter.rows_from_get_all(bad)
    with pytest.raises(ValueError, match="'results' must be a list"):
        adapter.rows_from_get_all({"results": "oops"})
    with pytest.raises(ValueError, match=r"results\[0\] must be a JSON object"):
        adapter.rows_from_get_all({"results": [None]})
    # A non-string `memory` is coerced to str content, never dropped by a crash.
    rows = adapter.rows_from_get_all(
        {"results": [{"id": 1, "memory": {"nested": "x"}}]}
    )
    assert [r["content"] for r in rows] == [str({"nested": "x"})]


def test_capture_non_object_export_is_clickexception(tmp_path: Path) -> None:
    """`ledgermem capture bad.json --source claude-mem` fails one-line, no traceback."""
    from click.testing import CliRunner

    from ledgermem import capture
    from ledgermem.cli import cli
    import click
    import pytest

    export = tmp_path / "export.json"
    export.write_text("[]\n", encoding="utf-8")

    with pytest.raises(click.ClickException, match="export must be a JSON object"):
        capture.run_capture(
            trace=str(export),
            ledger_path=str(tmp_path / "ledger.db"),
            source="claude-mem",
        )

    result = CliRunner().invoke(
        cli,
        [
            "capture",
            str(export),
            "--source",
            "claude-mem",
            "--ledger",
            str(tmp_path / "ledger.db"),
        ],
    )
    assert result.exit_code != 0
    assert "Traceback" not in result.output
