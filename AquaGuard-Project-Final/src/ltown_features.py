"""Causal hourly features for L-TOWN telemetry (pressure m, flow m³/h, level m)."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "BattLeDIM-master"
OUTPUT = ROOT / "outputs" / "model_comparison"
PRESSURE = tuple("P_" + s for s in json.loads((ROOT / "outputs/network_geometry.json").read_text(encoding="utf-8"))["sensors"])
FLOW = ("Q_p227", "Q_p235", "Q_PUMP_1")
SENSORS = PRESSURE + FLOW + ("L_T1",)
RATE = "total_leak_rate_m3h"
HOUR = "1h"
WARMUP_HOURS = 12
MIN_RATE = 1.5


def hour_index(raw):
    times = pd.DatetimeIndex(pd.to_datetime(raw, errors="raise"))
    if times.hasnans or not times.is_monotonic_increasing or times.has_duplicates or times.tz is not None:
        raise ValueError("Use unique, ordered, timezone-naive L-TOWN timestamps.")
    if len(times) < 2 or (times != times.floor("5min")).any():
        raise ValueError("Provide readings on the L-TOWN five-minute grid.")
    return times


def sensor_frame(raw):
    times = hour_index(raw["timestamp"])
    values = raw.loc[:, list(SENSORS)].apply(pd.to_numeric, errors="raise")
    return values.set_axis(times).replace([np.inf, -np.inf], np.nan)


def features(sensors):
    group = sensors.resample(HOUR, closed="left", label="right")
    obs = group.median().where(group.count() >= 6)
    # Exclude the last hour until the stream has supplied its final 5-minute tick.
    obs = obs.loc[:sensors.index[-1] + pd.Timedelta(minutes=5)]
    filled = obs.ffill(limit=2)
    reference = filled.iloc[:WARMUP_HOURS].median()
    centered = (filled - reference).to_numpy(dtype="float32")
    smooth = filled.rolling(6, min_periods=3).mean()
    trend = (smooth - smooth.shift(6)).to_numpy(dtype="float32")
    day = (smooth - smooth.shift(24)).to_numpy(dtype="float32")
    p = len(PRESSURE)
    values = np.concatenate((centered, trend, day, filled.iloc[:, p:].to_numpy(dtype="float32")), axis=1)
    valid = ((obs.iloc[:, :p].count(axis=1) >= 25) & obs.loc[:, list(FLOW)].notna().all(axis=1)).to_numpy()
    valid[:WARMUP_HOURS - 1] = False
    return obs.index, values, valid


def read_battledim(year):
    frames = []
    for suffix, prefix in (("Pressures", "P_"), ("Flows", "Q_"), ("Levels", "L_")):
        frame = pd.read_csv(DATA / f"{year}_SCADA_{suffix}.csv", sep=";", decimal=",", index_col="Timestamp", parse_dates=True)
        frames.append(frame.add_prefix(prefix))
    raw = pd.concat(frames, axis=1).rename_axis("timestamp").reset_index()
    return sensor_frame(raw)


def predict(bundle, sensors):
    index, X, valid = features(sensors)
    p = np.full(len(X), np.nan)
    flow = p.copy()
    zones = np.full(len(X), "", dtype=object)
    if valid.any():
        p[valid] = bundle["detector"].predict_proba(X[valid])[:, 1]
        flow[valid] = np.maximum(bundle["rate"].predict(X[valid]), 0)
    flag = alarm_states(p, valid, bundle["threshold"])
    if flag.any() and "locator" in bundle:
        zones[flag] = bundle["locator"].predict(X[flag])
    return pd.DataFrame(
        {"timestamp": index, "valid": valid, "leak_score": p, "alarm": flag,
         "estimated_total_m3h": flow, "suspected_region": zones}
    )


def alarm_states(p, valid, threshold):
    above = valid & (p >= threshold)
    return above & np.r_[False, above[:-1]] if len(above) else above
