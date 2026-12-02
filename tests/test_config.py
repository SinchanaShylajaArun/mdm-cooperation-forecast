import copy

import pytest
import yaml

from cooplink.config import DEFAULT_CONFIG, load_config


def test_default_config_loads():
    cfg = load_config()
    assert cfg["data"]["event_code"] == "061"
    assert cfg["task"]["horizon_days"] == 30
    assert cfg["task"]["context_days"] == 90


def _write(tmp_path, cfg):
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_rejects_test_year_before_validation(tmp_path):
    cfg = copy.deepcopy(yaml.safe_load(DEFAULT_CONFIG.read_text()))
    cfg["splits"]["test_year"] = 2022
    with pytest.raises(ValueError, match="time order"):
        load_config(_write(tmp_path, cfg))


def test_rejects_overlapping_label_windows(tmp_path):
    cfg = copy.deepcopy(yaml.safe_load(DEFAULT_CONFIG.read_text()))
    cfg["task"]["origin_step_days"] = 7
    with pytest.raises(ValueError, match="overlap"):
        load_config(_write(tmp_path, cfg))
