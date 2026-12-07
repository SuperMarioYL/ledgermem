"""Concrete adapters + LedgerMem's own per-row trace format.

This module holds the adapter registry + LedgerMem's own on-disk trace format,
all built on the :class:`ledgermem.adapters.base.MemoryAdapter` contract and the
``MemoryRowDict`` normalized shape:

1. :class:`ledgermem.adapters.claude_mem.ClaudeMemAdapter` — the **native**
   claude-mem adapter (shipped v0.4.0); reads claude-mem's pretty-printed
   ``export.json`` (``observations[]`` / ``summaries[]`` / ``prompts[]``;
   ``sessions[]`` is SDK metadata and is skipped). Its canonical home is
   :mod:`ledgermem.adapters.claude_mem`; it is re-exported here so the legacy
   ``from ledgermem.adapters.jsonl import ClaudeMemAdapter`` import path (and
   the :data:`ADAPTERS` registry) keep working.
2. :class:`Mem0Adapter` — reads a mem0 ``get_all()`` dump (``{"results": [...]}``).
3. The **LedgerMem trace JSONL** reader/writer (:func:`read_trace` /
   :func:`write_trace`) — LedgerMem's OWN normalized on-disk format for one
   captured turn, one JSON object per line. A user with a store that has no
   native adapter hand-transforms its export into a trace (or lets
   :mod:`ledgermem.capture` do it via a native adapter — claude-mem is native
   as of v0.4.0), and every downstream command (``replay`` / ``ledger`` /
   ``prune``) reads the trace.

Trace JSONL layout (one object per line, order-independent, ``kind``-tagged)::

    {"kind": "turn",     "prompt": "...", "endpoint": {...}, "turn_key": "...",
                          "baseline_output": ""}
    {"kind": "row",  "source": "claude-mem", "role": "observation",
                     "content": "...", "external_id": "obs-1", "raw_json": {...}}
    {"kind": "row",  ...}

Exactly one ``turn`` line is required; ``row`` lines are the retrieved memory
rows in retrieval order. ``endpoint`` mirrors
:meth:`ledgermem.replay_client.ReplayConfig.to_endpoint_dict` (base_url / model /
seed / temperature) and never carries an API key.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from ledgermem.adapters.base import (
    MemoryAdapter,
    MemoryRowDict,
    export_section,
    text_field,
)
from ledgermem.adapters.claude_mem import ClaudeMemAdapter
from ledgermem.store import MEMORY_ROLES, MEMORY_SOURCES

# ---------------------------------------------------------------------------
# mem0 get_all() adapter
# ---------------------------------------------------------------------------


class Mem0Adapter(MemoryAdapter):
    """Normalize a mem0 ``get_all()`` dump into LedgerMem memory rows.

    ``get_all()`` returns ``{"results": [...]}`` (NOT a bare list). Each item is
    ``{ id, memory, metadata, created_at }``; ``content`` = the item's ``memory``
    field, ``external_id`` = ``id``, role = ``observation``.
    """

    source = "mem0"

    def load_rows(self, source_path: str | Path) -> list[MemoryRowDict]:
        data = json.loads(Path(source_path).read_text(encoding="utf-8"))
        return self.rows_from_get_all(data)

    def rows_from_get_all(self, data: Any) -> list[MemoryRowDict]:
        # Accept both the documented {"results": [...]} shape and a bare list,
        # so a user who already unwrapped results[] still works. Anything else
        # (null, a string, a number) is a malformed dump: raise the documented
        # ValueError rather than iterating it into an AttributeError, and
        # validate every element is a JSON object for the same reason.
        if isinstance(data, dict):
            results = export_section(
                data.get("results"), store="mem0", field="results"
            )
        elif isinstance(data, list):
            results = export_section(data, store="mem0", field="<top-level>")
        else:
            raise ValueError(
                f"mem0 export must be a JSON object or list, "
                f"got {type(data).__name__}"
            )
        out: list[MemoryRowDict] = []
        for item in results:
            content = text_field(item.get("memory")).strip()
            if not content:
                continue
            out.append(
                MemoryRowDict(
                    source=self.source,
                    role="observation",
                    content=content,
                    external_id=_str_id(item.get("id")),
                    raw_json=dict(item),
                )
            )
        return out


def _str_id(value: Any) -> str | None:
    """Coerce a native id (which may be an int) to a string for ``external_id``."""
    if value is None:
        return None
    return str(value)


#: Adapter registry keyed by ``--source`` value (matches store.MEMORY_SOURCES).
#: The native claude-mem adapter is the canonical class from
#: :mod:`ledgermem.adapters.claude_mem` (shipped v0.4.0); it is merely imported
#: here so the registry + legacy import path keep working.
ADAPTERS: dict[str, type[MemoryAdapter]] = {
    "claude-mem": ClaudeMemAdapter,
    "mem0": Mem0Adapter,
}


def get_adapter(source: str) -> MemoryAdapter:
    """Return an adapter instance for a ``--source`` value."""
    try:
        return ADAPTERS[source]()
    except KeyError as exc:
        raise ValueError(
            f"unknown source {source!r}; expected one of {sorted(ADAPTERS)}"
        ) from exc


# ---------------------------------------------------------------------------
# LedgerMem's own trace JSONL (one turn per file)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Trace:
    """One captured turn: the prompt, its retrieved rows, and the replay config.

    This is the in-memory view of a LedgerMem trace JSONL file. ``endpoint``
    mirrors :meth:`ReplayConfig.to_endpoint_dict` (base_url / model / seed /
    temperature) and never carries an API key.
    """

    prompt: str
    rows: list[MemoryRowDict] = field(default_factory=list)
    endpoint: dict[str, Any] = field(default_factory=dict)
    turn_key: str | None = None
    baseline_output: str = ""

    def messages(self, *, rows: list[MemoryRowDict] | None = None) -> list[dict[str, str]]:
        """Render the OpenAI ``messages`` list for a (possibly ablated) row set.

        The retrieved memory rows are joined into a single ``system`` message
        (the injected memory block); the turn prompt is the ``user`` message.
        Pass a filtered *rows* list to render an ablation (one row held out).
        """
        use_rows = self.rows if rows is None else rows
        messages: list[dict[str, str]] = []
        if use_rows:
            block = "\n\n".join(
                f"[{r.get('role', 'memory')}] {r.get('content', '')}" for r in use_rows
            )
            messages.append(
                {
                    "role": "system",
                    "content": "Relevant memory:\n" + block,
                }
            )
        messages.append({"role": "user", "content": self.prompt})
        return messages


def write_trace(trace: Trace, path: str | Path) -> Path:
    """Write a :class:`Trace` to *path* as LedgerMem trace JSONL.

    Line 1 is the ``turn`` record; each subsequent line is one ``row`` record,
    in retrieval order.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    turn_obj: dict[str, Any] = {
        "kind": "turn",
        "prompt": trace.prompt,
        "endpoint": trace.endpoint,
        "turn_key": trace.turn_key,
        "baseline_output": trace.baseline_output,
    }
    lines.append(json.dumps(turn_obj, ensure_ascii=False))
    for row in trace.rows:
        row_obj: dict[str, Any] = {"kind": "row", **row}
        lines.append(json.dumps(row_obj, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _validate_row_fields(row: dict[str, Any], path: Path, lineno: int) -> None:
    """Fail fast on a hand-edited row missing/invalid source/role/content.

    Without this, a row missing ``source``/``role``/``content`` copied verbatim
    into the trace raises a late ``KeyError`` in the bulk
    :meth:`ledgermem.store.LedgerStore.insert_memory_rows` (which indexes
    ``row["source"]`` / ``row["role"]`` / ``row["content"]`` directly) AFTER the
    full N+1 ablation has already run — a raw traceback exactly when the
    ledger's result is most valuable. Validating at load time with a
    line-numbered message surfaces the error before any endpoint call. The
    vocabulary check (source in :data:`MEMORY_SOURCES`, role in
    :data:`MEMORY_ROLES`) keeps the bulk-insert path consistent with the
    single-row :meth:`LedgerStore.insert_memory_row` check, which the bulk path
    otherwise bypasses.

    Field *types* are validated too: ``content`` must be a string and
    ``external_id`` a string, integer or null. A dict/list in either slot is
    accepted by the JSON parser but rejected by the SQLite binder
    (``sqlite3.ProgrammingError``), which is not in capture's or replay's caught
    tuple and would escape as a raw traceback. ``read_trace``'s documented
    contract is a ``ValueError`` for a malformed trace.
    """
    for field in ("source", "role", "content"):
        if field not in row:
            raise ValueError(
                f"{path}:{lineno}: row record missing required field {field!r}"
            )
    if not isinstance(row["content"], str):
        raise ValueError(
            f"{path}:{lineno}: row record 'content' must be a string, "
            f"got {type(row['content']).__name__}"
        )
    external_id = row.get("external_id")
    if external_id is not None and not isinstance(external_id, (str, int)):
        raise ValueError(
            f"{path}:{lineno}: row record 'external_id' must be a string, "
            f"integer, or null, got {type(external_id).__name__}"
        )
    if row["source"] not in MEMORY_SOURCES:
        raise ValueError(
            f"{path}:{lineno}: unknown memory source {row['source']!r}; "
            f"expected one of {MEMORY_SOURCES}"
        )
    if row["role"] not in MEMORY_ROLES:
        raise ValueError(
            f"{path}:{lineno}: unknown memory role {row['role']!r}; "
            f"expected one of {MEMORY_ROLES}"
        )


def _validate_turn_fields(turn: dict[str, Any], path: Path, lineno: int) -> None:
    """Reject a turn record whose scalar fields are not the documented types.

    ``prompt`` and ``baseline_output`` are bound into ``turn.prompt`` (NOT NULL)
    and ``turn.output``, and ``turn_key`` into the UNIQUE identity column. A
    null prompt fails the NOT NULL constraint and a list/dict fails the SQLite
    binder — both raise ``sqlite3`` errors that are not in capture's or
    replay's caught tuple, so they escape as raw tracebacks after the trace was
    otherwise accepted. Type-checking here keeps the documented
    "``ValueError`` on a malformed trace" contract and the line number points
    at the offending record.
    """
    if not isinstance(turn.get("prompt", ""), str):
        raise ValueError(
            f"{path}:{lineno}: turn record 'prompt' must be a string, "
            f"got {type(turn.get('prompt')).__name__}"
        )
    if not isinstance(turn.get("baseline_output", "") or "", str):
        raise ValueError(
            f"{path}:{lineno}: turn record 'baseline_output' must be a string, "
            f"got {type(turn.get('baseline_output')).__name__}"
        )
    turn_key = turn.get("turn_key")
    if turn_key is not None and not isinstance(turn_key, str):
        raise ValueError(
            f"{path}:{lineno}: turn record 'turn_key' must be a string or null, "
            f"got {type(turn_key).__name__}"
        )


def read_trace(path: str | Path) -> Trace:
    """Read a LedgerMem trace JSONL file into a :class:`Trace`.

    Tolerates blank lines. Requires exactly one ``turn`` record; ``row`` records
    (if any) become the retrieved rows in file order. Raises ``ValueError`` on a
    malformed trace so the CLI can surface a clear message.
    """
    path = Path(path)
    if not path.exists():
        raise ValueError(f"trace file not found: {path}")

    turn_obj: dict[str, Any] | None = None
    rows: list[MemoryRowDict] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        # A line can be valid JSON yet not an object ("[1, 2]", '"str"', "3").
        # Without this check obj.get below raises AttributeError — not a
        # ValueError — so it escapes run_replay/run_capture's caught tuple as a
        # raw traceback instead of the documented malformed-trace error.
        if not isinstance(obj, dict):
            raise ValueError(
                f"{path}:{lineno}: record must be a JSON object, "
                f"got {type(obj).__name__}"
            )
        kind = obj.get("kind")
        if kind == "turn":
            if turn_obj is not None:
                raise ValueError(f"{path}: more than one 'turn' record")
            _validate_turn_fields(obj, path, lineno)
            turn_obj = obj
        elif kind == "row":
            row = {k: v for k, v in obj.items() if k != "kind"}
            _validate_row_fields(row, path, lineno)
            rows.append(row)  # type: ignore[arg-type]
        else:
            raise ValueError(
                f"{path}:{lineno}: unknown record kind {kind!r} "
                f"(expected 'turn' or 'row')"
            )

    if turn_obj is None:
        raise ValueError(f"{path}: no 'turn' record found")

    endpoint = turn_obj.get("endpoint") or {}
    if not isinstance(endpoint, dict):
        # Same malformed-shape contract as the per-line records: a non-object
        # endpoint would later crash warn_endpoint_credentials / the client
        # factory with an AttributeError instead of this documented error.
        raise ValueError(f"{path}: turn record 'endpoint' must be a JSON object")

    return Trace(
        prompt=turn_obj.get("prompt", ""),
        rows=rows,
        endpoint=endpoint,
        turn_key=turn_obj.get("turn_key"),
        baseline_output=turn_obj.get("baseline_output", "") or "",
    )
