"""Unit tests for config.overrides.yaml plumbing."""
from __future__ import annotations

import yaml


def test_deep_merge_scalar_wins():
    """Override scalars should win over base."""
    from signal_engine.config import _deep_merge
    base = {"a": 1, "b": 2}
    overrides = {"a": 99}
    result = _deep_merge(base, overrides)
    assert result["a"] == 99
    assert result["b"] == 2


def test_deep_merge_nested_wins():
    """Nested dict from overrides should win."""
    from signal_engine.config import _deep_merge
    base = {"risk": {"caps": {"leverage": 1.0}, "vol_target": 0.10}}
    overrides = {"risk": {"caps": {"leverage": 2.0}}}
    result = _deep_merge(base, overrides)
    assert result["risk"]["caps"]["leverage"] == 2.0
    assert result["risk"]["vol_target"] == 0.10


def test_deep_merge_new_keys_added():
    """New keys not in base should be added."""
    from signal_engine.config import _deep_merge
    base = {"a": 1}
    overrides = {"b": 2}
    result = _deep_merge(base, overrides)
    assert result["a"] == 1
    assert result["b"] == 2


def test_write_override_valid_sticks(tmp_path, monkeypatch):
    """A valid override is atomically written to config.overrides.yaml."""
    from signal_engine import config as cfg_module
    # Redirect the overrides path to tmp
    monkeypatch.setattr(cfg_module, "_OVERRIDES_PATH", tmp_path / "config.overrides.yaml")
    monkeypatch.setattr(cfg_module, "_mtime_cache", None)
    monkeypatch.setattr(cfg_module, "_settings_cache", None)
    result = cfg_module.write_override({"risk": {"caps": {"leverage": 3.0}}})
    assert tmp_path.joinpath("config.overrides.yaml").exists()
    assert result.risk.caps.leverage == 3.0


def test_write_override_invalid_raises_nothing_persisted(tmp_path, monkeypatch):
    """An invalid override raises ValidationError and does NOT persist."""
    from pydantic import ValidationError

    from signal_engine import config as cfg_module
    monkeypatch.setattr(cfg_module, "_OVERRIDES_PATH", tmp_path / "config.overrides.yaml")
    monkeypatch.setattr(cfg_module, "_mtime_cache", None)
    monkeypatch.setattr(cfg_module, "_settings_cache", None)
    override_file = tmp_path / "config.overrides.yaml"
    override_file.write_text(yaml.safe_dump({"universe": {"instruments": ["ETH/USDT"]}}))
    # Copy the real config.yaml to tmp_path to have a valid base config
    import signal_engine.config as cfg_module_real
    with open(cfg_module_real._CONFIG_PATH) as f:
        config_content = f.read()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content)
    monkeypatch.setattr(cfg_module, "_CONFIG_PATH", config_path)
    # "leverage": "not_a_number" should fail validation
    try:
        cfg_module.write_override({"risk": {"caps": {"leverage": "not_a_number"}}})
        raise AssertionError("Should have raised ValidationError")
    except ValidationError:
        pass
    # File should be unchanged (not written)
    with override_file.open() as fh:
        data = yaml.safe_load(fh)
    assert data["universe"]["instruments"] == ["ETH/USDT"]


def test_mtime_cache_reload_on_edit(tmp_path, monkeypatch):
    """get_settings() should reload when overrides mtime changes."""
    from signal_engine import config as cfg_module
    monkeypatch.setattr(cfg_module, "_OVERRIDES_PATH", tmp_path / "config.overrides.yaml")
    monkeypatch.setattr(cfg_module, "_mtime_cache", None)
    monkeypatch.setattr(cfg_module, "_settings_cache", None)
    # Copy the real config.yaml to tmp_path
    import signal_engine.config as cfg_module_real
    with open(cfg_module_real._CONFIG_PATH) as f:
        config_content = f.read()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(config_content)
    monkeypatch.setattr(cfg_module, "_CONFIG_PATH", config_path)
    cfg_module._mtime_cache = None
    cfg_module._settings_cache = None
    s1 = cfg_module.get_settings()
    # Get current leverage value (should be whatever from config.yaml)
    leverage_before = s1.risk.caps.leverage
    # Write an override
    cfg_module.write_override({
        "risk": {"caps": {"leverage": leverage_before + 2.0}}
    })
    s2 = cfg_module.get_settings()
    assert s2.risk.caps.leverage == leverage_before + 2.0  # noqa: E501
