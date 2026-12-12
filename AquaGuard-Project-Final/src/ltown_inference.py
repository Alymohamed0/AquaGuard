"""Analyze an L-TOWN recording with the independent onset detector and estimates."""

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ltown_features import OUTPUT, features, predict, read_battledim, sensor_frame
from train_ltown_onset import OUT, alert_times, changes


def analyze(sensors):
    event = joblib.load(OUT / "model.joblib")
    continuous = joblib.load(OUTPUT / "ltown_shadow.joblib")
    index, X, valid = features(sensors)
    p = np.full(len(index), np.nan)
    if valid.any():
        p[valid] = event["detector"].predict_proba(changes(X)[valid])[:, 1]
    alerts = alert_times(index, p, event["threshold"], event["cooldown_h"])
    return predict(continuous, sensors).rename(columns={"alarm": "continuous_reference_alarm"}).assign(
        onset_score=p, new_event_alarm_start=index.isin(alerts),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--telemetry", type=Path)
    source.add_argument("--benchmark-2019", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = read_battledim(2019) if args.benchmark_2019 else sensor_frame(pd.read_csv(args.telemetry))
    rows = analyze(raw)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows.to_csv(args.output, index=False, mode="x")
