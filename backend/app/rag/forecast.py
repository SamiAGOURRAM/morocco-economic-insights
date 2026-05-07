"""
Statistical forecasting for World Bank indicator series.

Two backends:
  - "linear" : numpy.polyfit (deg=1) — fast, transparent, works on any length
  - "holt"   : statsmodels Holt linear-trend exponential smoothing
                (better for series with persistent drift)
  - "ets"    : statsmodels ExponentialSmoothing with damped trend (default)

Returned schema (one row per year, both historical & projected):
    year   : int
    value  : float
    kind   : "historical" | "projected"
    lower  : float | None  (95% CI lower for projected rows)
    upper  : float | None  (95% CI upper for projected rows)
"""

from __future__ import annotations

import logging
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

Method = Literal["linear", "holt", "ets", "arima", "auto"]


def _linear_forecast(
    years: np.ndarray,
    values: np.ndarray,
    horizon: int,
) -> pd.DataFrame:
    """OLS linear regression with bootstrap CI."""
    coeffs = np.polyfit(years, values, deg=1)
    poly = np.poly1d(coeffs)

    future_years = np.arange(years.max() + 1, years.max() + 1 + horizon)
    point = poly(future_years)

    # Residual std as crude CI band
    fitted = poly(years)
    resid = values - fitted
    sigma = float(np.std(resid, ddof=2)) if len(resid) > 2 else 0.0
    band = 1.96 * sigma

    return pd.DataFrame(
        {
            "year": future_years.astype(int),
            "value": point,
            "kind": "projected",
            "lower": point - band,
            "upper": point + band,
        }
    )


def _holt_forecast(
    years: np.ndarray,
    values: np.ndarray,
    horizon: int,
    damped: bool = True,
) -> pd.DataFrame:
    """Holt's linear-trend exponential smoothing (statsmodels)."""
    import warnings
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    # Use an annual PeriodIndex so statsmodels can extrapolate cleanly
    idx = pd.period_range(
        start=f"{int(years.min())}", periods=len(years), freq="Y"
    )
    series = pd.Series(values, index=idx)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ExponentialSmoothing(
            series,
            trend="add",
            damped_trend=damped,
            seasonal=None,
            initialization_method="estimated",
        )
        fit = model.fit(optimized=True)

    future_years = np.arange(years.max() + 1, years.max() + 1 + horizon)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        forecast = fit.forecast(horizon)

    # Crude CI from in-sample residual SE
    resid = series.values - fit.fittedvalues.values
    sigma = float(np.std(resid, ddof=1)) if len(resid) > 1 else 0.0
    # Widen band over horizon (sqrt(h) growth, simple heuristic)
    band = 1.96 * sigma * np.sqrt(np.arange(1, horizon + 1))

    point = forecast.values
    return pd.DataFrame(
        {
            "year": future_years.astype(int),
            "value": point,
            "kind": "projected",
            "lower": point - band,
            "upper": point + band,
        }
    )


def _arima_forecast(
    years: np.ndarray,
    values: np.ndarray,
    horizon: int,
) -> pd.DataFrame:
    """ARIMA(1,1,1) — a sensible default for short annual macro series."""
    import warnings
    from statsmodels.tsa.arima.model import ARIMA

    idx = pd.period_range(start=f"{int(years.min())}", periods=len(years), freq="Y")
    series = pd.Series(values, index=idx)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(series, order=(1, 1, 1))
        fit = model.fit()
        result = fit.get_forecast(steps=horizon)

    point = result.predicted_mean.values
    conf = result.conf_int(alpha=0.05).values  # 2 cols: lower, upper
    future_years = np.arange(years.max() + 1, years.max() + 1 + horizon)

    return pd.DataFrame(
        {
            "year": future_years.astype(int),
            "value": point,
            "kind": "projected",
            "lower": conf[:, 0],
            "upper": conf[:, 1],
        }
    )


def auto_select(years: np.ndarray, values: np.ndarray) -> Method:
    """Pick a reasonable model based on series characteristics.

    Heuristics:
      - Very short (<7 obs): linear (everything else overfits)
      - Strong monotonic trend, low noise: ets (damped, robust)
      - Otherwise: arima — captures autoregressive dynamics
    """
    n = len(values)
    if n < 7:
        return "linear"

    # Coefficient of variation of first differences
    diffs = np.diff(values)
    cv = float(np.std(diffs) / (abs(np.mean(diffs)) + 1e-9)) if len(diffs) > 1 else float("inf")

    # Monotonicity score (how often the series moves in the same direction)
    signs = np.sign(diffs)
    mono = float(np.mean(signs == signs[0])) if len(signs) > 0 else 0.0

    if mono > 0.75 and cv < 2.0:
        return "ets"  # smooth, persistently trending
    return "arima"  # noisier or non-monotone — let ARIMA handle it


def project(
    historical: pd.DataFrame,
    horizon: int = 3,
    method: Method = "auto",
) -> tuple[pd.DataFrame, str]:
    """Project `historical` (cols: year, value) `horizon` years forward.

    Returns the historical series concatenated with projected rows."""
    if "year" not in historical.columns or "value" not in historical.columns:
        raise ValueError("historical must have columns ['year', 'value']")
    if len(historical) < 4:
        raise ValueError(
            f"Need at least 4 historical observations to project; got {len(historical)}"
        )

    df = historical.dropna(subset=["year", "value"]).copy()
    df["year"] = df["year"].astype(int)
    df["value"] = df["value"].astype(float)
    df = df.sort_values("year").reset_index(drop=True)

    years = df["year"].to_numpy()
    values = df["value"].to_numpy()

    chosen: Method = method
    if chosen == "auto":
        chosen = auto_select(years, values)

    try:
        if chosen == "linear":
            proj = _linear_forecast(years, values, horizon)
        elif chosen == "arima":
            proj = _arima_forecast(years, values, horizon)
        else:  # "ets" or "holt"
            proj = _holt_forecast(years, values, horizon, damped=(chosen == "ets"))
    except Exception as exc:
        logger.warning("%s fit failed (%s) — falling back to linear", chosen, exc)
        proj = _linear_forecast(years, values, horizon)
        chosen = "linear"

    hist = df.assign(kind="historical", lower=np.nan, upper=np.nan)
    combined = pd.concat([hist, proj], ignore_index=True)
    return combined, chosen
