"""Atomic read/write of data_store/daemon_control.json.

Schema (docs/CONFIG_UI_SPEC.md § Phase 3):
{
  "command": {"action": "none|pause|resume|restart|reset", "id": "<uuid>", "requested_at": "..."},
  "ack":     {"id": "...", "action": "...", "status": "applied|failed", "at": "...", "error": ""},
  "state":   {"paused": false, "last_warmup_at": "...", "last_applied_id": "...",
              "equity": 0.0, "running": true}
}

All writes are atomic (temp file + os.replace). Reads never crash.
"""

from __future__ import annotations

import json
import os
import tempfile
import uuid
from datetime import UTC, datetime
from pathlib import Path

from signal_engine.config import _DAEMON_CONFIG_PATH


def read_control() -> dict:
    """Read daemon_control.json; return safe default dict on missing/corrupt."""
    if not _DAEMON_CONFIG_PATH.exists():
        return {
            "command": {"action": "none", "id": "", "requested_at": ""},
            "ack": {"id": "", "action": "", "status": "", "at": "", "error": ""},
            "state": {
                "paused": False,
                "last_warmup_at": "",
                "last_applied_id": "",
                "equity": 0.0,
                "running": True,
            },
        }
    try:
        with _DAEMON_CONFIG_PATH.open() as fh:
            data = json.load(fh)
        # Ensure all required keys exist
        if not isinstance(data, dict):
            data = {}
        command = data.get("command", {})
        ack = data.get("ack", {})
        state = data.get("state", {})
        return {
            "command": {
                "action": command.get("action", "none"),
                "id": command.get("id", ""),
                "requested_at": command.get("requested_at", ""),
            },
            "ack": {
                "id": ack.get("id", ""),
                "action": ack.get("action", ""),
                "status": ack.get("status", ""),
                "at": ack.get("at", ""),
                "error": ack.get("error", ""),
            },
            "state": {
                "paused": bool(state.get("paused", False)),
                "last_warmup_at": state.get("last_warmup_at", ""),
                "last_applied_id": state.get("last_applied_id", ""),
                "equity": float(state.get("equity", 0.0)),
                "running": bool(state.get("running", True)),
            },
        }
    except Exception:
        # Corrupt or unreadable — return safe defaults
        return {
            "command": {"action": "none", "id": "", "requested_at": ""},
            "ack": {"id": "", "action": "", "status": "", "at": "", "error": ""},
            "state": {
                "paused": False,
                "last_warmup_at": "",
                "last_applied_id": "",
                "equity": 0.0,
                "running": True,
            },
        }


def write_command(action: str) -> None:
    """Write a new command with fresh UUID and timestamp."""
    if action not in ("none", "pause", "resume", "restart", "reset"):
        raise ValueError(f"Invalid action: {action}")
    now = datetime.now(UTC).isoformat()
    command = {
        "action": action,
        "id": str(uuid.uuid4()),
        "requested_at": now,
    }
    data = read_control()
    data["command"] = command
    _atomic_write(data)


def write_ack(id: str, action: str, status: str, error: str = "") -> None:
    """Write an acknowledgment."""
    if status not in ("applied", "failed"):
        raise ValueError(f"Invalid status: {status}")
    now = datetime.now(UTC).isoformat()
    ack = {
        "id": id,
        "action": action,
        "status": status,
        "at": now,
        "error": error,
    }
    data = read_control()
    data["ack"] = ack
    _atomic_write(data)


def write_state(
    paused: bool,
    last_warmup_at: str,
    last_applied_id: str,
    equity: float,
    running: bool,
) -> None:
    """Write daemon state."""
    state = {
        "paused": paused,
        "last_warmup_at": last_warmup_at,
        "last_applied_id": last_applied_id,
        "equity": equity,
        "running": running,
    }
    data = read_control()
    data["state"] = state
    _atomic_write(data)


def _atomic_write(data: dict) -> None:
    """Write data to daemon_control.json atomically."""
    # Ensure parent directory exists
    _DAEMON_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Write to temp file in same directory (same filesystem)
    tmp_fd, tmp_path_str = tempfile.mkstemp(
        dir=str(_DAEMON_CONFIG_PATH.parent), suffix=".json"
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_path_str)
    try:
        tmp_path.write_text(json.dumps(data, indent=2))
        os.replace(str(tmp_path), str(_DAEMON_CONFIG_PATH))
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
