"""Unit tests for kill-switch: HALT file + env var."""

import os
from pathlib import Path

import pytest

from risk import killswitch


@pytest.fixture
def temp_halt(monkeypatch, tmp_path):
    """Redirect HALT_FILE to a temp path; clear env."""
    monkeypatch.setattr(killswitch, "HALT_FILE", tmp_path / "HALT")
    monkeypatch.delenv("LIGHTER_TCT_HALT", raising=False)
    yield tmp_path


def test_not_halted_by_default(temp_halt):
    assert killswitch.is_halted() is False


def test_halt_file(temp_halt):
    killswitch.halt("test emergency")
    assert killswitch.is_halted() is True
    assert killswitch.check_and_log() is True
    # File contents preserved.
    assert "test emergency" in (temp_halt / "HALT").read_text()


def test_resume_clears_file(temp_halt):
    killswitch.halt("emergency")
    assert killswitch.is_halted() is True
    killswitch.resume()
    assert killswitch.is_halted() is False
    assert not (temp_halt / "HALT").exists()


def test_env_var_halt(monkeypatch, temp_halt):
    monkeypatch.setenv("LIGHTER_TCT_HALT", "1")
    assert killswitch.is_halted() is True

    monkeypatch.setenv("LIGHTER_TCT_HALT", "true")
    assert killswitch.is_halted() is True

    monkeypatch.setenv("LIGHTER_TCT_HALT", "0")
    assert killswitch.is_halted() is False


def test_resume_when_no_file(temp_halt):
    """resume() should be safe even when there's no HALT file."""
    killswitch.resume()  # should not raise
    assert killswitch.is_halted() is False
