"""Unit tests for the daemon_control.json atomic IPC."""
from __future__ import annotations

from signal_engine.control import (
    read_control,
    write_ack,
    write_command,
    write_state,
)


def test_read_control_returns_default_when_missing(tmp_path, monkeypatch):
    """read_control() returns safe defaults when the file doesn't exist."""
    from signal_engine import control as ctrl_module
    monkeypatch.setattr(ctrl_module, "_DAEMON_CONFIG_PATH", tmp_path / "daemon_control.json")
    result = read_control()
    assert result["command"]["action"] == "none"
    assert result["state"]["paused"] is False
    assert result["state"]["running"] is True


def test_read_control_returns_default_when_corrupt(tmp_path, monkeypatch):
    """read_control() returns safe defaults on corrupt JSON."""
    from signal_engine import control as ctrl_module
    monkeypatch.setattr(ctrl_module, "_DAEMON_CONFIG_PATH", tmp_path / "daemon_control.json")
    (tmp_path / "daemon_control.json").write_text("NOT JSON")
    result = read_control()
    assert result["command"]["action"] == "none"


def test_write_command_atomic(tmp_path, monkeypatch):
    """write_command() creates a valid command entry."""
    from signal_engine import control as ctrl_module
    monkeypatch.setattr(ctrl_module, "_DAEMON_CONFIG_PATH", tmp_path / "daemon_control.json")
    write_command("pause")
    result = read_control()
    assert result["command"]["action"] == "pause"
    assert result["command"]["id"] != ""
    assert result["command"]["requested_at"] != ""


def test_write_ack_atomic(tmp_path, monkeypatch):
    """write_ack() records acknowledgment."""
    from signal_engine import control as ctrl_module
    monkeypatch.setattr(ctrl_module, "_DAEMON_CONFIG_PATH", tmp_path / "daemon_control.json")
    write_command("pause")
    cmd = read_control()["command"]
    write_ack(cmd["id"], cmd["action"], "applied")
    result = read_control()
    assert result["ack"]["id"] == cmd["id"]
    assert result["ack"]["status"] == "applied"


def test_write_state_atomic(tmp_path, monkeypatch):
    """write_state() records daemon state."""
    from signal_engine import control as ctrl_module
    monkeypatch.setattr(ctrl_module, "_DAEMON_CONFIG_PATH", tmp_path / "daemon_control.json")
    write_state(
        paused=True,
        last_warmup_at="2025-01-01T00:00:00Z",
        last_applied_id="abc",
        equity=15000.0,
        running=True,
    )
    result = read_control()
    assert result["state"]["paused"] is True
    assert result["state"]["equity"] == 15000.0
    assert result["state"]["last_applied_id"] == "abc"


def test_control_roundtrip(tmp_path, monkeypatch):
    """Full command → ack → state roundtrip."""
    from signal_engine import control as ctrl_module
    monkeypatch.setattr(ctrl_module, "_DAEMON_CONFIG_PATH", tmp_path / "daemon_control.json")
    write_command("restart")
    cmd = read_control()["command"]
    assert cmd["action"] == "restart"
    write_ack(cmd["id"], cmd["action"], "applied")
    write_state(
        paused=False,
        last_warmup_at="2025-01-01T00:00:00Z",
        last_applied_id=cmd["id"],
        equity=14200.0,
        running=True,
    )
    result = read_control()
    assert result["ack"]["status"] == "applied"
    assert result["state"]["equity"] == 14200.0
    assert result["state"]["last_applied_id"] == cmd["id"]
