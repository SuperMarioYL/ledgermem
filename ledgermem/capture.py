"""Milestone m1 — capture one real agent turn into the ledger.

``run_capture`` is the foundation of the falsifier spike: it takes one captured
turn (prompt + retrieved memory rows + endpoint config) and persists it, so the
m2 ablation (:mod:`ledgermem.ablation`) has something concrete and reproducible
to replay against.

Two input shapes are supported, both landing in LedgerMem's own per-row trace
format on the way in:

* **A LedgerMem trace JSONL** (``--source`` omitted) — read directly via
  :func:`ledgermem.adapters.jsonl.read_trace`.
* **A native store export** (``--source claude-mem`` / ``--source mem0``) — the
  file is a claude-mem ``export.json`` or a mem0 ``get_all()`` dump; the matching
  adapter hand-transforms its rows into LedgerMem memory rows. The prompt +
  endpoint config are read from a sibling ``<trace>.turn.json`` if present, else
  sensible defaults are used (the user fills in the prompt before replay).

Either way, the captured turn + its normalized memory rows are written to the
SQLite ledger and echoed to the terminal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import click

from ledgermem.adapters.jsonl import Trace, get_adapter, read_trace
from ledgermem.replay_client import ReplayConfig
from ledgermem.store import LedgerStore


def load_trace(trace_path: str, source: str | None) -> Trace:
    """Resolve *trace_path* + *source* into an in-memory :class:`Trace`.

    * ``source is None`` → *trace_path* is a LedgerMem trace JSONL.
    * ``source in {"claude-mem", "mem0"}`` → *trace_path* is that store's native
      export; its rows are normalized via the adapter, and the prompt/endpoint
      come from an optional sibling ``<trace_path>.turn.json``.
    """
    if source is None:
        return read_trace(trace_path)

    adapter = get_adapter(source)
    rows = adapter.load_rows(trace_path)

    # A native export carries memory rows but no prompt/endpoint. Look for a
    # sibling turn descriptor; fall back to a stub the user can edit.
    sidecar = Path(f"{trace_path}.turn.json")
    prompt = ""
    endpoint: dict[str, Any] = ReplayConfig().to_endpoint_dict()
    turn_key: str | None = None
    if sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        prompt = meta.get("prompt", "")
        endpoint = meta.get("endpoint") or endpoint
        turn_key = meta.get("turn_key")

    return Trace(prompt=prompt, rows=rows, endpoint=endpoint, turn_key=turn_key)


def persist_trace(trace: Trace, store: LedgerStore) -> int:
    """Persist a :class:`Trace` (turn + memory rows) into *store*.

    Returns the new turn id. Memory rows are bulk-inserted via the store's
    adapter-row helper, so they keep their ``source`` / ``role`` / ``external_id``.
    """
    turn_id = store.insert_turn(
        prompt=trace.prompt,
        output=trace.baseline_output,
        endpoint_config=trace.endpoint,
        turn_key=trace.turn_key,
    )
    if trace.rows:
        store.insert_memory_rows(turn_id, trace.rows)
    return turn_id


def run_capture(*, trace: str, ledger_path: str, source: str | None) -> int:
    """Capture one turn into the ledger (CLI entry point for ``ledgermem capture``).

    Returns the new turn id. Prints a short confirmation with the row count so
    the user can immediately run ``ledgermem replay``.
    """
    parsed = load_trace(trace, source)

    store = LedgerStore.open(ledger_path)
    try:
        turn_id = persist_trace(parsed, store)
    finally:
        store.close()

    n_rows = len(parsed.rows)
    origin = f" from {source} export" if source else ""
    click.echo(
        f"Captured turn #{turn_id}{origin}: "
        f"{n_rows} retrieved memory row{'s' if n_rows != 1 else ''} "
        f"-> {ledger_path}"
    )
    if not parsed.prompt.strip():
        click.echo(
            "  note: this turn has an empty prompt; edit the trace's prompt "
            "before `ledgermem replay` so the baseline is meaningful.",
            err=True,
        )
    click.echo(f"  next: ledgermem replay {trace} --ledger {ledger_path}")
    return turn_id
