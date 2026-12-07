"""Native claude-mem adapter (shipped v0.4.0).

Reads claude-mem's pretty-printed ``export.json`` (emitted by claude-mem's
``export`` command) and normalizes it into LedgerMem's own per-row shape, so a
user runs ``ledgermem capture ./export.json --source claude-mem`` directly
against their store with NO hand-transform into the generic JSONL trace format.
This supersedes the v0.1 out-of-scope deferral of native adapters; mem0 and
other-store native adapters remain deferred (the generic JSONL adapter still
ships for any unadapted store).

The export is a single top-level object::

    { exportedAt, exportedAtEpoch, query, project,
      totalObservations, totalSessions, totalSummaries, totalPrompts,
      observations[], sessions[], summaries[], prompts[] }

``observations[]`` (ObservationRow), ``summaries[]`` (SessionSummaryRow) and
``prompts[]`` are the retrieved memory rows; ``sessions[]`` is SDK-session
metadata and is skipped. All three row types are snake_case DB rows, and the two
memory row types map differently (see :class:`ClaudeMemAdapter`).

This module is the canonical home of the native claude-mem adapter; the generic
JSONL trace format + the adapter registry live in
:mod:`ledgermem.adapters.jsonl`, which re-exports :class:`ClaudeMemAdapter` for
backward compatibility so the legacy
``from ledgermem.adapters.jsonl import ClaudeMemAdapter`` import path keeps
working.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

from ledgermem.adapters.base import MemoryAdapter, MemoryRowDict, export_section, text_field


def _str_id(value: Any) -> str | None:
    """Coerce a native id (which may be an int) to a string for ``external_id``."""
    if value is None:
        return None
    return str(value)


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
        text = text_field(row.get(key)).strip()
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
        without a file round-trip. The shape is validated here (a non-object
        export, a non-list section, or a non-object element raises
        ``ValueError``) because this method owns the claude-mem format: without
        it, ``data.get`` / ``obs.get`` on a JSON array or string section is an
        ``AttributeError`` that escapes capture's ValueError guard as a raw
        traceback.
        """
        if not isinstance(data, dict):
            raise ValueError(
                f"claude-mem export must be a JSON object, "
                f"got {type(data).__name__}"
            )
        rows: list[MemoryRowDict] = []
        rows.extend(
            self._observations(
                export_section(
                    data.get("observations"), store="claude-mem", field="observations"
                )
            )
        )
        rows.extend(
            self._summaries(
                export_section(
                    data.get("summaries"), store="claude-mem", field="summaries"
                )
            )
        )
        rows.extend(
            self._prompts(
                export_section(
                    data.get("prompts"), store="claude-mem", field="prompts"
                )
            )
        )
        # sessions[] is intentionally NOT read — it is SDK-session metadata.
        return rows

    # -- per-type mappers ---------------------------------------------------

    def _observations(self, observations: Iterable[dict[str, Any]]) -> list[MemoryRowDict]:
        out: list[MemoryRowDict] = []
        for obs in observations:
            # content = text, falling back to narrative.
            content = (
                text_field(obs.get("text")) or text_field(obs.get("narrative"))
            ).strip()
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
                text_field(prompt.get("text"))
                or text_field(prompt.get("prompt"))
                or text_field(prompt.get("content"))
            ).strip()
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


__all__ = ["ClaudeMemAdapter"]
