import pandas as pd
import pytest

from cooplink.config import load_config
from cooplink.final2025 import CONFIG, MODELS, PRIMARY, RUNS, final_origins, score


def test_2025_is_the_only_test_year_and_2024_is_never_fitted():
    o = final_origins(load_config(CONFIG))
    assert sorted(o[o.role != "test"].year.unique()) == [2022, 2023]
    test = o[o.role == "test"]
    assert len(test) == 12
    assert test.origin.min() == pd.Timestamp("2024-12-31")
    assert test.label_end.max() < pd.Timestamp("2026-01-01")


def test_frozen_models_are_consistent():
    assert len(MODELS) == 6
    assert {r for r, *_ in MODELS.values() if r} == set(RUNS)
    assert all(a in MODELS and b in MODELS for a, b in PRIMARY)


def test_score_needs_final_flag():
    with pytest.raises(SystemExit):
        score(False)
