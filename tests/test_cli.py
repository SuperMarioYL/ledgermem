"""Tests for the lazy milestone-module loader (``ledgermem.cli._load``).

Regression for the v0.3 ``_load`` ImportError-mislabel fix: a bare
``except ImportError`` always printed "the {module} module ships in a later
milestone", masking a real missing third-party sub-dependency (e.g. httpx in a
partial install). The fix inspects the ``ModuleNotFoundError``'s ``name`` and,
when the failure originates in a third-party sub-import, surfaces that
dependency by name; only when ``ledgermem.<module>`` itself is absent does it
fall back to the milestone message.

All cases are driven by a ``builtins.__import__`` monkeypatch so no real
package is installed/uninstalled and no sys.modules state leaks across tests.
"""

from __future__ import annotations

import builtins

import click
import pytest
from click.testing import CliRunner

from ledgermem import cli
from ledgermem.cli import main
from ledgermem.store import LedgerStore


def test_load_surfaces_missing_subdependency_not_milestone(monkeypatch) -> None:
    """A missing third-party sub-dependency is named, not masked as 'later milestone'.

    Simulates a partial install where ``import ledgermem.ablation`` fails inside
    ``import httpx``: the raised ``ModuleNotFoundError`` carries ``name='httpx'``.
    Before the fix, ``_load`` caught it and emitted the stale milestone message,
    hiding the real culprit. After the fix, the actual dependency name surfaces.
    """
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ledgermem.ablation":
            # The import chain failed inside `import httpx` (a real sub-dep).
            raise ModuleNotFoundError("No module named 'httpx'", name="httpx")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(click.ClickException) as exc_info:
        cli._load("ablation", "replay")
    msg = str(exc_info.value.message)
    assert "httpx" in msg
    # The stale milestone message must NOT fire when a real sub-dep is missing.
    assert "ships in a later milestone" not in msg


def test_load_missing_milestone_module_still_friendly(monkeypatch) -> None:
    """A genuinely absent ledgermem.<module> still gets the milestone message.

    Guards the other branch: when ``ledgermem.<module>`` itself is the missing
    name (the build genuinely hasn't shipped that milestone module), the friendly
    "ships in a later milestone" hint must still fire instead of a bare
    traceback or a bogus dependency name.
    """
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "ledgermem.ablation":
            raise ModuleNotFoundError(
                "No module named 'ledgermem.ablation'", name="ledgermem.ablation"
            )
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    with pytest.raises(click.ClickException) as exc_info:
        cli._load("ablation", "replay")
    msg = str(exc_info.value.message)
    assert "ships in a later milestone" in msg
    # No bogus third-party dependency name is invented.
    assert "needs the `" not in msg


# ---------------------------------------------------------------------------
# v0.10.0 — fix-ledger-exit-code-swallowed + fix-tui-prune-hint-missing-ledger
# ---------------------------------------------------------------------------


def _merged(result) -> str:
    """stdout + stderr, portable across click's mix_stderr/capture modes."""
    err = ""
    try:
        err = result.stderr
    except Exception:  # pragma: no cover - older/mixed-stderr CliRunner
        pass
    return result.output + err


def _seed_ledger(path: str) -> int:
    """One captured turn, one inert row, one influence record. No endpoint."""
    store = LedgerStore.open(path)
    try:
        turn_id = store.insert_turn(prompt="add a rate limiter to /login")
        row_ids = store.insert_memory_rows(
            turn_id,
            [
                {
                    "source": "claude-mem",
                    "role": "observation",
                    "content": "unrelated: tailwind palette",
                }
            ],
        )
        store.insert_influence(
            turn_id=turn_id,
            memory_row_id=row_ids[0],
            delta_kind="edit_distance",
            delta_score=0.0,
            confidence=0.0,
            verdict="unchanged",
            ablated_output="add a rate limiter to /login",
        )
        return turn_id
    finally:
        store.close()


def test_ledger_missing_ledger_exits_nonzero(tmp_path, capsys) -> None:
    """`ledgermem ledger` on a missing ledger exits 1, like prune does.

    Regression for fix-ledger-exit-code-swallowed: the ledger command discarded
    run_ledger's documented failure code, so a missing ledger printed an error
    and still exited 0 — a script checking status saw success.
    """
    # Drive the console entry point, not CliRunner: click's test runner reports
    # a callback's return value via Result.return_value, not the process status.
    assert main(["ledger", "--ledger", str(tmp_path / "absent.db")]) == 1
    assert "no ledger at" in capsys.readouterr().err


def test_ledger_unknown_turn_errors_and_exits_nonzero(tmp_path, capsys) -> None:
    """An explicit --turn that does not exist is an error, not an empty table.

    Regression for fix-ledger-exit-code-swallowed: the old path said "turn #999
    has no retrieved rows to show." (exit 0), conflating a nonexistent turn with
    an existing empty one — the same false-report class as v0.9.0's prune fix.
    """
    ledger_path = str(tmp_path / "run.db")
    _seed_ledger(ledger_path)
    assert main(["ledger", "--ledger", ledger_path, "--turn", "999"]) == 1
    assert "no turn #999 found" in capsys.readouterr().err


def test_ledger_piped_prune_hint_includes_ledger_path(tmp_path) -> None:
    """The piped ledger's prune hint names the real ledger file.

    Regression for fix-tui-prune-hint-missing-ledger: render_text printed
    `ledgermem prune --turn N --dry-run`, which falls back to ./ledger.db and
    inspects the wrong database whenever the ledger lives elsewhere.
    """
    ledger_path = str(tmp_path / "run.db")
    turn_id = _seed_ledger(ledger_path)

    result = CliRunner().invoke(cli.cli, ["ledger", "--ledger", ledger_path])

    assert result.exit_code == 0, _merged(result)
    output = _merged(result)
    assert "never mattered" in output
    assert (
        f"ledgermem prune --ledger {ledger_path} --turn {turn_id} --dry-run" in output
    ), output
