"""Metrics and result I/O shared by the model, XAI and statistics notebooks."""

import json

import numpy as np
import pandas as pd

from . import config as C


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    err = y - p
    return {
        "RMSE": float(np.sqrt(np.mean(err ** 2))),
        "MAE": float(np.mean(np.abs(err))),
        "MAPE": float(np.mean(np.abs(err / y)) * 100),
        "sMAPE": float(np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(p))) * 100),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
        "MaxError": float(np.max(np.abs(err))),
    }


def evaluate(name, ts, y, p, shedding, y_train=None, p_train=None, extra=None):
    """Test metrics, Overfitting Ratio, and results by year and by shedding regime."""
    ts = pd.to_datetime(ts)
    out = {"model": name, "n_test": int(len(y)), "test": metrics(y, p)}
    if y_train is not None:
        out["train"] = metrics(y_train, p_train)
        out["overfitting_ratio"] = out["test"]["RMSE"] / out["train"]["RMSE"]
    out["by_year"] = {int(yr): metrics(y[ts.year == yr], p[ts.year == yr])
                      for yr in np.unique(ts.year)}
    shed = np.asarray(shedding) > 0
    out["by_regime"] = {"shedding": metrics(y[shed], p[shed]),
                        "no_shedding": metrics(y[~shed], p[~shed])}
    if extra:
        out.update(extra)
    return out


def save_result(result, ts, y, p, tag=None):
    """Write metrics JSON and hourly test predictions (with timestamps)."""
    name = result["model"] if tag is None else f"{result['model']}_{tag}"
    with open(C.METRICS_DIR / f"{name}.json", "w") as f:
        json.dump(result, f, indent=2)
    pd.DataFrame({C.DATE_COL: pd.to_datetime(ts), "y_true": y, "y_pred": p}).to_csv(
        C.PRED_DIR / f"{name}.csv", index=False)


def save_params(name, params):
    with open(C.PARAMS_DIR / f"{name}.json", "w") as f:
        json.dump(params, f, indent=2)


def load_params(name):
    path = C.PARAMS_DIR / f"{name}.json"
    return json.load(open(path)) if path.exists() else None


def load_predictions(name):
    return pd.read_csv(C.PRED_DIR / f"{name}.csv", parse_dates=[C.DATE_COL])


def summary_row(result):
    t = result["test"]
    row = {"Model": result["model"], "RMSE": t["RMSE"], "MAE": t["MAE"], "MAPE (%)": t["MAPE"],
           "R2": t["R2"],
           "RMSE shedding": result["by_regime"]["shedding"]["RMSE"],
           "RMSE no shedding": result["by_regime"]["no_shedding"]["RMSE"]}
    if "overfitting_ratio" in result:
        row["Overfitting Ratio"] = result["overfitting_ratio"]
    return row
