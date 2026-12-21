"""Monthly SARIMA models with time-ordered evaluation and seasonal-naive comparison."""
from __future__ import annotations
from dataclasses import dataclass
import warnings
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

MIN_TRAIN = 36
CANDIDATES = {
    "Seasonal AR": ((1, 0, 0), (1, 0, 0, 12)),
    "Seasonal MA": ((0, 0, 1), (0, 0, 1, 12)),
    "Mixed seasonal": ((1, 0, 1), (1, 0, 0, 12)),
    "Seasonally differenced": ((1, 0, 0), (0, 1, 1, 12)),
}
AUTO = "Automatic (AIC)"
OPTIONS = [AUTO, *CANDIDATES]


@dataclass
class Fitted:
    result: object
    center: float
    scale: float
    model: str
    aic: float
    diagnostics: pd.DataFrame


def trim_series(series):
    y = series.astype(float).replace([np.inf, -np.inf], np.nan).asfreq("MS")
    if y.first_valid_index() is None:
        raise ValueError("No observed months.")
    return y.loc[y.first_valid_index():y.last_valid_index()]


def fit_sarima(y, choice=AUTO):
    # Preserve internal missing months. The state-space likelihood handles them.
    y = trim_series(y)
    valid = y.dropna()
    if len(valid) < MIN_TRAIN:
        raise ValueError(f"At least {MIN_TRAIN} usable monthly training observations are required, ideally 60 or more.")
    if valid.std() <= 1e-12 * max(1, abs(valid.mean())):
        raise ValueError("Training values are essentially constant. SARIMA cannot be estimated reliably.")
    center, scale = float(valid.mean()), float(valid.std())
    z = (y-center)/scale
    names = list(CANDIDATES)[:3] if choice == AUTO else [choice]
    good, records = [], []
    for name in names:
        order, seasonal = CANDIDATES[name]
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                model = SARIMAX(z, order=order, seasonal_order=seasonal,
                                trend="c" if seasonal[1] == 0 else "n",
                                enforce_stationarity=True, enforce_invertibility=True)
                res = model.fit(disp=False, maxiter=150)
            aic = float(res.aic)
            converged = bool(res.mle_retvals.get("converged", False))
            if not np.isfinite(aic):
                converged = False
            notes = "; ".join(dict.fromkeys(str(w.message) for w in caught))[:400]
            records.append({"model": name, "order": str(order), "seasonal_order": str(seasonal),
                            "AIC_scaled": aic, "converged": converged, "notes": notes})
            if converged:
                good.append((aic, name, res))
        except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
            records.append({"model": name, "order": str(order), "seasonal_order": str(seasonal),
                            "AIC_scaled": np.nan, "converged": False, "notes": str(exc)[:400]})
    if not good:
        raise ValueError("No selected SARIMA model converged. Try another model, a longer date range or better data coverage.")
    aic, name, res = min(good, key=lambda item: item[0])
    return Fitted(res, center, scale, name, aic, pd.DataFrame(records))


def predict(fitted, steps, confidence=0.95, nonnegative=True):
    if steps < 1 or not 0 < confidence < 1:
        raise ValueError("Invalid forecast horizon or confidence level.")
    p = fitted.result.get_forecast(steps=steps)
    mean = p.predicted_mean * fitted.scale + fitted.center
    ci = p.conf_int(alpha=1-confidence) * fitted.scale + fitted.center
    forecast = pd.DataFrame({"forecast": mean, "lower": ci.iloc[:, 0], "upper": ci.iloc[:, 1]})
    if nonnegative:
        forecast = forecast.clip(lower=0)
    if not np.isfinite(forecast.to_numpy()).all():
        raise ValueError("Model generated non-finite predictions. Choose another model.")
    forecast.index.name = "month"
    return forecast


def seasonal_naive(train, future_index):
    """Repeat the last observed calendar-year cycle; no access to future truth."""
    values = {}
    for month in future_index:
        prior = month - pd.DateOffset(years=1)
        values[month] = train.get(prior, values.get(prior, np.nan))
    return pd.Series(values, dtype=float, name="seasonal_naive").reindex(future_index)


def errors(actual, predicted, lower=None, upper=None):
    observed, pred = np.asarray(actual, dtype=float), np.asarray(predicted, dtype=float)
    mask = np.isfinite(observed) & np.isfinite(pred)
    a, p = observed[mask], pred[mask]
    n = len(a)
    if not n:
        return {"n": 0, **{k: np.nan for k in ("MAE","RMSE","Bias","MAPE_pct","NSE","Interval_coverage_pct")}}
    err = p-a
    nonzero = a != 0
    denominator = np.sum((a-a.mean())**2)
    coverage = np.nan
    if lower is not None and upper is not None:
        lo, hi = np.asarray(lower, dtype=float)[mask], np.asarray(upper, dtype=float)[mask]
        available = np.isfinite(lo) & np.isfinite(hi)
        if available.any():
            coverage = 100*float(np.mean((a[available] >= lo[available]) & (a[available] <= hi[available])))
    return {"n": n, "MAE": float(np.mean(np.abs(err))), "RMSE": float(np.sqrt(np.mean(err**2))),
            "Bias": float(np.mean(err)),
            "MAPE_pct": float(100*np.mean(np.abs(err[nonzero]/a[nonzero]))) if nonzero.any() else np.nan,
            "NSE": float(1-np.sum(err**2)/denominator) if denominator > 0 else np.nan,
            "Interval_coverage_pct": coverage}


def compare_metrics(predictions):
    # Compare models on identical dates when baseline values exist.
    paired = predictions.dropna(subset=["actual", "forecast", "seasonal_naive"])
    if not len(paired):
        common = predictions
    else:
        common = paired
    return pd.DataFrame([
        {"model": "SARIMA (all observed)", **errors(predictions.actual, predictions.forecast, predictions.lower, predictions.upper)},
        {"model": "SARIMA (paired dates)", **errors(common.actual, common.forecast, common.lower, common.upper)}
        if len(paired) else {"model": "SARIMA (paired dates)", **errors([], [])},
        {"model": "Seasonal naive (paired dates)", **errors(paired.actual, paired.seasonal_naive)}
    ])


def holdout_test(y, months, choice, confidence, nonnegative):
    y = trim_series(y)
    if months < 1 or len(y)-months < MIN_TRAIN:
        raise ValueError("Insufficient history for the requested holdout.")
    train, test = y.iloc[:-months], y.iloc[-months:]
    # Fit may trim missing training tail; forecast through that gap as well.
    fit = fit_sarima(train, choice)
    fc = forecast_to_index(fit, test.index, confidence, nonnegative)
    fc["actual"] = test
    fc["seasonal_naive"] = seasonal_naive(train, test.index)
    return fc, compare_metrics(fc), fit


def forecast_to_index(fit, target, confidence, nonnegative):
    last = pd.Timestamp(fit.result.model.data.row_labels[-1])
    steps = (target[-1].year-last.year)*12 + target[-1].month-last.month
    result = predict(fit, steps, confidence, nonnegative).reindex(target)
    if result.forecast.isna().any():
        raise ValueError("Forecast dates did not align with the evaluation months.")
    return result


def rolling_validation(y, horizon, folds, choice, confidence, nonnegative, progress=None):
    """Expanding-window, non-overlapping forecast blocks, newest folds retained."""
    y = trim_series(y)
    if horizon < 1 or horizon > 12 or folds < 1:
        raise ValueError("Invalid rolling validation horizon or fold count.")
    starts = list(range(len(y)-horizon*folds, len(y), horizon))
    tables, status = [], []
    for i, start in enumerate(starts, start=1):
        if start < MIN_TRAIN:
            status.append({"fold": i, "status": "Skipped: insufficient training history"})
        else:
            train, test = y.iloc[:start], y.iloc[start:start+horizon]
            origin = train.index[-1]
            try:
                fit = fit_sarima(train, choice)
                fc = forecast_to_index(fit, test.index, confidence, nonnegative)
                fc["actual"] = test
                fc["seasonal_naive"] = seasonal_naive(train, test.index)
                fc["fold"] = i
                fc["origin"] = origin
                fc["lead_month"] = np.arange(1, len(fc)+1)
                fc["selected_model"] = fit.model
                tables.append(fc)
                status.append({"fold": i, "origin": origin, "status": "Completed", "selected_model": fit.model,
                               "observed_test_months": int(test.notna().sum())})
            except ValueError as exc:
                status.append({"fold": i, "origin": origin, "status": f"Skipped: {exc}"})
        if progress:
            progress(i/len(starts))
    if not tables:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(status)
    predictions = pd.concat(tables)
    return predictions, compare_metrics(predictions), pd.DataFrame(status)
