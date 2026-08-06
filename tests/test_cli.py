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

from ledgermem import cli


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
