"""Concrete adapters + LedgerMem's own per-row trace format.

This module holds three things, all built on the
:class:`ledgermem.adapters.base.MemoryAdapter` contract and the
``MemoryRowDict`` normalized shape:

1. :class:`ClaudeMemAdapter` — reads claude-mem's pretty-printed ``export.json``
   (``observations[]`` / ``summaries[]`` / ``prompts[]``; ``sessions[]`` is SDK
   metadata and is skipped).
2. :class:`Mem0Adapter` — reads a mem0 ``get_all()`` dump (``{"results": [...]}``).
3. The **LedgerMem trace JSONL** reader/writer (:func:`read_trace` /
   :func:`write_trace`) — LedgerMem's OWN normalized on-disk format for one
   captured turn, one JSON object per line. Neither claude-mem nor mem0 ships a
   native line-delimited JSONL, so the user hand-transforms their export into a
   trace (or lets :mod:`ledgermem.capture` do it via an adapter), and every
   downstream command (``replay`` / ``ledger`` / ``prune``) reads the trace.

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

from ledgermem.adapters.base import MemoryAdapter, MemoryRowDict


# ---------------------------------------------------------------------------
# claude-mem export.json adapter
# ---------------------------------------------------------------------------


def _loads_json_encoded(value: Any) -> Any:
    """Decode a JSON-*encoded string* field, guarding ``null`` / already-parsed.

    claude-mem stores ``facts`` / ``concepts`` as JSON-encoded *strings* in the
    DB export (e.g. ``"[\\"a\\", \\"b\\"]"``), not as native arrays. Decode when
    it is a string; pass through when it is already a list/None.
    """
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            return json.loads(stripped)
        except (ValueError, TypeError):
            # Not valid JSON — treat as a plain scalar string.
            return value
    return value


#: The SessionSummaryRow fields, in the order they are concatenated into
#: ``content`` (SessionSummaryRow has NO ``text``/``narrative`` — a text-only
#: mapping would silently drop every summary).
_SUMMARY_FIELDS = (
    ("request", "Request"),
    ("investigated", "Investigated"),
    ("learned", "Learned"),
    ("completed", "Completed"),
    ("next_steps", "Next steps"),
    ("notes", "Notes"),
)


def _summary_content(row: dict[str, Any]) -> str:
    """Select + concatenate a SessionSummaryRow into injected-prompt text."""
    parts: list[str] = []
    for key, label in _SUMMARY_FIELDS:
        value = row.get(key)
        if value is None:
            continue
        text = value.strip() if isinstance(value, str) else str(value).strip()
        if text:
            parts.append(f"{label}: {text}")
    return "\n".join(parts)


class ClaudeMemAdapter(MemoryAdapter):
    """Normalize claude-mem's ``export.json`` into LedgerMem memory rows.

    The export is a single top-level object::

        { exportedAt, exportedAtEpoch, query, project,
          totalObservations, totalSessions, totalSummaries, totalPrompts,
          observations[], sessions[], summaries[], prompts[] }

    ``observations[]`` (ObservationRow), ``summaries[]`` (SessionSummaryRow) and
    ``prompts[]`` are the retrieved memory rows; ``sessions[]`` is SDK-session
    metadata and is skipped. All three row types are snake_case DB rows.
    """

    source = "claude-mem"

    def load_rows(self, source_path: str | Path) -> list[MemoryRowDict]:
        data = json.loads(Path(source_path).read_text(encoding="utf-8"))
        return self.rows_from_export(data)

    def rows_from_export(self, data: dict[str, Any]) -> list[MemoryRowDict]:
        """Normalize an already-parsed ``export.json`` dict.

        Split out so :mod:`ledgermem.capture` (and tests) can feed a dict
        without a file round-trip.
        """
        rows: list[MemoryRowDict] = []
        rows.extend(self._observations(data.get("observations") or []))
        rows.extend(self._summaries(data.get("summaries") or []))
        rows.extend(self._prompts(data.get("prompts") or []))
        # sessions[] is intentionally NOT read — it is SDK-session metadata.
        return rows

    # -- per-type mappers ---------------------------------------------------

    def _observations(self, observations: Iterable[dict[str, Any]]) -> list[MemoryRowDict]:
        out: list[MemoryRowDict] = []
        for obs in observations:
            # content = text, falling back to narrative.
            content = (obs.get("text") or obs.get("narrative") or "").strip()
            if not content:
                continue
            raw = dict(obs)
            # facts / concepts are JSON-encoded strings, not arrays — decode,
            # guarding null, and keep the decoded form in raw_json for debugging.
            raw["facts"] = _loads_json_encoded(obs.get("facts"))
            raw["concepts"] = _loads_json_encoded(obs.get("concepts"))
            out.append(
                MemoryRowDict(
                    source=self.source,
                    role="observation",
                    content=content,
                    external_id=_str_id(obs.get("id")),
                    raw_json=raw,
                )
            )
        return out

    def _summaries(self, summaries: Iterable[dict[str, Any]]) -> list[MemoryRowDict]:
        out: list[MemoryRowDict] = []
        for summ in summaries:
            content = _summary_content(summ)
            if not content:
                continue
            out.append(
                MemoryRowDict(
                    source=self.source,
                    role="summary",
                    content=content,
                    external_id=_str_id(summ.get("id")),
                    raw_json=dict(summ),
                )
            )
        return out

    def _prompts(self, prompts: Iterable[dict[str, Any]]) -> list[MemoryRowDict]:
        out: list[MemoryRowDict] = []
        for prompt in prompts:
            # A prompt row's text field varies; try the common ones.
            content = (
                prompt.get("text")
                or prompt.get("prompt")
                or prompt.get("content")
                or ""
            )
            content = content.strip() if isinstance(content, str) else str(content)
            if not content:
                continue
            out.append(
                MemoryRowDict(
                    source=self.source,
                    role="prompt",
                    content=content,
                    external_id=_str_id(prompt.get("id")),
                    raw_json=dict(prompt),
                )
            )
        return out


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
        # so a user who already unwrapped results[] still works.
        if isinstance(data, dict):
            results = data.get("results") or []
        elif isinstance(data, list):
            results = data
        else:
            results = []
        out: list[MemoryRowDict] = []
        for item in results:
            content = (item.get("memory") or "").strip()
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
        kind = obj.get("kind")
        if kind == "turn":
            if turn_obj is not None:
                raise ValueError(f"{path}: more than one 'turn' record")
            turn_obj = obj
        elif kind == "row":
            row = {k: v for k, v in obj.items() if k != "kind"}
            rows.append(row)  # type: ignore[arg-type]
        else:
            raise ValueError(
                f"{path}:{lineno}: unknown record kind {kind!r} "
                f"(expected 'turn' or 'row')"
            )

    if turn_obj is None:
        raise ValueError(f"{path}: no 'turn' record found")

    return Trace(
        prompt=turn_obj.get("prompt", ""),
        rows=rows,
        endpoint=turn_obj.get("endpoint") or {},
        turn_key=turn_obj.get("turn_key"),
        baseline_output=turn_obj.get("baseline_output", "") or "",
    )
