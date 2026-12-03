import numpy as np
import pandas as pd
import pytest

from cooplink.models.forecast_inputs import context_window, forecast_frame
from cooplink.models.timestral_forecast import build_inputs, forecast_origin, variant_context_days

DAYS = pd.date_range("2022-01-01", periods=200)
PANEL = pd.DataFrame({"A-B": np.arange(200, dtype=np.float32), "A-C": np.zeros(200, np.float32)}, index=DAYS)
GRAPH = {
    "jaccard": PANEL * 0 + 0.5,
    "preferential_attachment": PANEL * 0 + np.e - 1,  # log1p -> 1.0
}


def test_context_ends_at_origin_inclusive_and_never_looks_ahead():
    origin = DAYS[150]
    w = context_window(PANEL, origin, 90)
    assert w.index[-1] == origin and w.index[0] == DAYS[61] and len(w) == 90
    with pytest.raises(ValueError):
        context_window(PANEL, DAYS[10], 90)


def test_variant_inputs_shapes_and_values():
    origin = DAYS[150]
    ctx, cov = build_inputs(PANEL, None, origin, "count_only", 90, 30)
    assert ctx.shape == (2, 90) and cov is None and ctx[0, -1] == 150
    ctx, cov = build_inputs(PANEL, GRAPH, origin, "graph", 90, 30)
    assert ctx.shape == (2, 90) and cov.shape == (2, 2, 90)
    assert np.allclose(cov[:, 0], 0.5) and np.allclose(cov[:, 1], 1.0)
    assert variant_context_days("count_only_119", 90, 30) == 119
    ctx, _ = build_inputs(PANEL, None, origin, "count_only_119", 90, 30)
    assert ctx.shape == (2, 119) and ctx[0, 0] == 150 - 118


class _FakeForecast:
    def __init__(self, ctx, h):
        self.last = ctx[:, -1:]
        self.h = h

    def quantile(self, q):
        return np.repeat(self.last, self.h, axis=1) * q

    @property
    def quantiles(self):  # (B, 1, H, Q) with levels 0.25, 0.5, 1.5 -> mean factor 0.75
        return np.stack([self.quantile(q) for q in (0.25, 0.5, 1.5)], axis=-1)[:, None]


class _FakeModel:
    def __init__(self):
        self.calls = []

    def forecast(self, ctx, h, **kw):
        self.calls.append((ctx.shape, "past_covariates" in kw))
        return _FakeForecast(ctx, h)


def test_forecast_origin_batches_and_packs_quantiles():
    ctx = np.arange(10, dtype=np.float32).reshape(5, 2)
    m = _FakeModel()
    q = forecast_origin(m, ctx, None, horizon=3, batch=2)
    assert [c[0][0] for c in m.calls] == [2, 2, 1]
    assert q["med"].shape == (5, 3) and np.allclose(q["med"][:, 0], ctx[:, -1] * 0.5)
    assert np.allclose(q["mean"][:, 0], ctx[:, -1] * 0.75)
    df = forecast_frame(pd.Timestamp("2023-01-01"), list("abcde"), q)
    assert list(df.columns[:2]) == ["origin", "pair"] and "q90_2" in df.columns and len(df) == 5
