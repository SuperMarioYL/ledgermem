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

#: Endpoint-config fields that look like credentials. They are never used for a
#: replay — :func:`ledgermem.ablation._default_client_factory` reads the key
#: from ``LEDGERMEM_API_KEY`` and never from the trace — and are stripped from
#: the persisted ledger at the :meth:`ledgermem.store.LedgerStore.insert_turn`
#: boundary (only the :data:`~ledgermem.store.ENDPOINT_CONFIG_KEYS` survive).
#: Their presence in a trace ``endpoint`` is almost always a copy-paste slip,
#: so the trace-load path warns (defense in depth on top of the silent strip).
_CREDENTIAL_FIELDS = ("api_key", "authorization")


def warn_endpoint_credentials(endpoint: dict[str, Any] | None) -> None:
    """Warn (stderr) when *endpoint* carries an unused credential-shaped field.

    Defense in depth on top of the silent store-boundary strip in
    :meth:`ledgermem.store.LedgerStore.insert_turn`: a user who copy-pasted a
    working config block into a trace ``endpoint`` is shipping a credential
    that is both unused for replay (auth comes from ``LEDGERMEM_API_KEY``,
    never from the trace) AND about to be silently dropped from the persisted
    ledger. This one-line stderr warning names the offending field and points
    the user at the env var so they understand why auth behaves the way it
    does. The store-boundary strip is the guarantee; this warning is the UX.
    """
    if not endpoint:
        return
    for field in _CREDENTIAL_FIELDS:
        if endpoint.get(field):
            click.echo(
                f"warning: trace endpoint carries {field!r}, which is unused "
                f"for replay (auth comes from $LEDGERMEM_API_KEY) and will be "
                f"stripped from the persisted ledger; remove it from the trace "
                f"endpoint.",
                err=True,
            )


def load_trace(trace_path: str, source: str | None) -> Trace:
    """Resolve *trace_path* + *source* into an in-memory :class:`Trace`.

    * ``source is None`` → *trace_path* is a LedgerMem trace JSONL.
    * ``source in {"claude-mem", "mem0"}`` → *trace_path* is that store's native
      export; its rows are normalized via the adapter, and the prompt/endpoint
      come from an optional sibling ``<trace_path>.turn.json`` (a JSON object;
      anything else raises ``ValueError``).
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
        # A sidecar can be valid JSON yet not an object ("[1, 2]"); without
        # this guard meta.get below raises AttributeError, which is not in
        # run_capture's caught tuple and escapes as a raw traceback.
        if not isinstance(meta, dict):
            raise ValueError(
                f"{sidecar}: turn descriptor must be a JSON object, "
                f"got {type(meta).__name__}"
            )
        prompt = meta.get("prompt", "")
        endpoint = meta.get("endpoint") or endpoint
        turn_key = meta.get("turn_key")

    return Trace(prompt=prompt, rows=rows, endpoint=endpoint, turn_key=turn_key)


def persist_trace(trace: Trace, store: LedgerStore) -> int:
    """Persist a :class:`Trace` (turn + memory rows) into *store*.

    Returns the new turn id. Memory rows are bulk-inserted via the store's
    adapter-row helper, so they keep their ``source`` / ``role`` / ``external_id``.

    Warns (stderr) when the trace ``endpoint`` carries an unused
    credential-shaped field; the store-boundary strip in :meth:`insert_turn`
    still guarantees no credential is persisted.
    """
    warn_endpoint_credentials(trace.endpoint)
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
    # Surface a missing/malformed trace (file-not-found, bad JSON, no turn
    # record, a row missing source/role/content) as a one-line ClickException,
    # not a raw traceback — the same guard run_replay applies around
    # read_trace. cli.main catches only ClickException/Abort.
    try:
        parsed = load_trace(trace, source)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise click.ClickException(str(exc)) from exc

    store = LedgerStore.open(ledger_path)
    try:
        turn_id = persist_trace(parsed, store)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        # Defense in depth: a malformed row reaching the bulk insert raised a
        # raw KeyError after the turn was already written. read_trace validates
        # row fields at load, but keep the guard so any residual persist-layer
        # error is a clean ClickException. The finally still closes the store.
        raise click.ClickException(str(exc)) from exc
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
    # The replay command must carry the same --source the capture used: replay
    # otherwise reads only LedgerMem trace JSONL and would fail on this native
    # export ("invalid JSON"). With --source it reuses load_trace, so the
    # printed next step is runnable as-is.
    source_flag = f" --source {source}" if source else ""
    click.echo(
        f"  next: ledgermem replay {trace}{source_flag} --ledger {ledger_path}"
    )
    return turn_id
