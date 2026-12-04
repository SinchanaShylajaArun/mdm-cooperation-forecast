import numpy as np
import pandas as pd
import pytest

from cooplink.models import classical


def test_constant_history_is_not_fitted():
    out, status = classical.forecast_one(("arima", np.zeros(90), 30, pd.Timestamp("2022-06-29")))
    assert status == "constant" and np.all(out["mean"] == 0) and out["q90"].shape == (30,)


def test_fit_errors_fall_back_to_history_mean(monkeypatch):
    def boom(y, h):
        raise RuntimeError("did not converge")

    monkeypatch.setattr(classical, "forecast_arima", boom)
    y = np.array([0.0, 2.0] * 45)
    out, status = classical.forecast_one(("arima", y, 30, pd.Timestamp("2022-06-29")))
    assert status == "fallback" and np.allclose(out["mean"], 1.0)


def test_outputs_are_clipped_at_zero(monkeypatch):
    monkeypatch.setattr(classical, "forecast_arima",
                        lambda y, h: {k: np.full(h, -1.0) for k in ("med", "q10", "q90", "mean")})
    out, status = classical.forecast_one(("arima", np.arange(90.0), 30, pd.Timestamp("2022-06-29")))
    assert status == "fitted" and all((v >= 0).all() for v in out.values())


@pytest.mark.slow
def test_arima_real_fit_tracks_level():
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    y = rng.poisson(5, 90).astype(float)
    out = classical.forecast_arima(y, 30)
    assert abs(out["mean"].mean() - 5) < 1.5
    assert (out["q10"] <= out["mean"]).all() and (out["mean"] <= out["q90"]).all()
