"""Fit a causal new-event detector for L-TOWN and freeze it before historical replay."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ltown_features import DATA, MIN_RATE, OUTPUT, PRESSURE, SENSORS, alarm_states, features, read_battledim, sensor_frame
from train_ltown import SOURCES, corpus_manifest

OUT = OUTPUT / "ltown_onset"
SEED = 98044


def changes(X):
    n = len(SENSORS)
    n_press = len(PRESSURE)
    recent = np.full((len(X), n), np.nan, dtype="float32")
    recent[3:] = X[3:, :n] - X[:-3, :n]
    delta = np.column_stack([recent, X[:, n:3*n]])
    for i in (0, n, n * 2):
        # Shift-invariant pressure shape plus absolute median as a separate channel.
        pressure = delta[:, i:i+n_press]
        med = np.ma.median(np.ma.masked_invalid(pressure), axis=1).filled(np.nan)
        pressure -= med[:, None]
        delta = np.column_stack([delta, med])
    return delta


def synthetic():
    split = corpus_manifest()
    for i, row in enumerate(split.itertuples(index=False)):
        root = SOURCES[row.source]
        file = row.scenario_id + ".parquet"
        x = pd.read_parquet(root / "timeseries" / file, columns=["timestamp", "step", *SENSORS])
        mask = pd.read_parquet(root / "masks" / file, columns=["timestamp", "step", *SENSORS])
        if not x[["timestamp", "step"]].equals(mask[["timestamp", "step"]]):
            raise ValueError(f"Unaligned sensor mask for {row.source}/{file}")
        x.loc[:, list(SENSORS)] = x.loc[:, list(SENSORS)].where(mask.loc[:, list(SENSORS)])
        index, X, valid = features(sensor_frame(x))
        labels = root / "leak_labels" / file
        events = []
        if labels.exists():
            events_data = pd.read_parquet(labels, columns=["timestamp", "leak_pipe_id", "leak_rate_m3h"])
            active = events_data[events_data.leak_rate_m3h >= MIN_RATE]
            for _, pair in active.groupby("leak_pipe_id"):
                events.append((pd.Timestamp(pair.timestamp.min()), pd.Timestamp(pair.timestamp.max()) + pd.Timedelta(minutes=5)))
        yield row.source, row.split, index, X, valid, events
        if (i + 1) % 150 == 0:
            print("L-TOWN scenarios read:", i + 1, flush=True)


def alert_times(index, probability, threshold, cooldown):
    last = None
    result = []
    signal = (probability >= threshold) & np.isfinite(probability)
    starts = signal & ~np.r_[False, signal[:-1]]
    for stamp in index[starts]:
        if last is None or stamp - last >= pd.Timedelta(hours=cooldown):
            result.append(stamp)
            last = stamp
    return result


def match(alarms, events):
    unmatched = list(alarms)
    waits = []
    for start, end in sorted(events):
        candidates = [a for a in unmatched if start <= a <= min(end, start + pd.Timedelta(hours=24))]
        if candidates:
            alarm = min(candidates)
            unmatched.remove(alarm)
            waits.append((alarm - start).total_seconds() / 3600)
    return waits, len(unmatched)


def summary(cache, threshold, cooldown, baseline=False):
    hits = false = total = hours = 0
    delays = []
    for index, p, events in cache:
        alert = list(index[p]) if baseline else alert_times(index, p, threshold, cooldown)
        matched, unmatched = match(alert, events)
        delays.extend(matched)
        hits += len(matched)
        total += len(events)
        false += unmatched
        hours += len(index)
    return {"events": total, "detected_within_24h": hits, "unmatched_alarms": false,
            "unmatched_per_30_days": float(false * 720 / hours),
            "event_f1": float(2 * hits / max(1, hits + total + false)),
            "median_delay_h": float(np.median(delays)) if delays else None}


def scored(detector, cases, old=False):
    result = []
    for _, _, times, X, valid, events in cases:
        score = np.full(len(times), np.nan)
        if valid.any():
            score[valid] = detector["detector"].predict_proba(X[valid] if old else changes(X)[valid])[:, 1]
        if old:
            flag = alarm_states(score, valid, detector["threshold"])
            score = flag & ~np.r_[False, flag[:-1]]
        result.append((times, score, events))
    return result


def run(output):
    data = list(synthetic())
    train = [r for r in data if r[1] == "train"]
    validation = [r for r in data if r[1] == "validation"]
    inputs, labels = [], []
    for _, _, times, X, valid, events in train:
        y = np.zeros(len(X), dtype=bool)
        for a, b in events:
            y |= (times >= a) & (times <= min(a + pd.Timedelta(hours=12), b))
        indices = np.flatnonzero(valid)[::2]
        inputs.append(changes(X)[indices]); labels.append(y[indices])
    X, y = np.concatenate(inputs), np.concatenate(labels)
    estimators = [
        ("logistic", make_pipeline(SimpleImputer(), StandardScaler(),
                                  LogisticRegression(solver="liblinear", C=.2, max_iter=180, class_weight="balanced"))),
        ("boosted", HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=12, min_samples_leaf=90,
                                                  l2_regularization=1., random_state=SEED)),
    ]
    candidates = []
    for name, estimator in estimators:
        print("Fitting L-TOWN onset", name, flush=True)
        if name == "boosted":
            estimator.fit(X, y, sample_weight=np.where(y, 4., 1.))
        else:
            estimator.fit(X, y)
        predictions = scored({"detector": estimator}, validation)
        for t in (.36, .5, .60, .72, .82, .90):
            for cooldown in (8, 16, 32, 48):
                state = {"family": name, "detector": estimator, "threshold": t, "cooldown_h": cooldown}
                score = summary(predictions, t, cooldown)
                candidates.append((score["event_f1"] - .012 * score["unmatched_per_30_days"], state, score))
    _, selected, validation_score = max(candidates, key=lambda entry: entry[0])
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(selected, output / "model.joblib", compress=3)
    setup = {k:v for k,v in selected.items() if k != "detector"}
    (output / "frozen_selection.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    print("Locked L-TOWN onset", setup, flush=True)
    original = joblib.load(OUTPUT / "ltown_shadow.joblib")
    cohorts = {}
    for source in SOURCES:
        cases = [r for r in data if r[0] == source and r[1] == "test"]
        cohorts[source] = {
            "onset": summary(scored(selected, cases), selected["threshold"], selected["cooldown_h"]),
            "previous": summary(scored(original, cases, old=True), 0, 0, baseline=True),
        }
    labels2019 = pd.read_csv(DATA / "leakages_info.yalm", header=None, skipinitialspace=True,
                             names=["pipe", "onset", "end", "size", "type", "peak"], parse_dates=["onset", "end"])
    catalog = [(r.onset, r.end) for r in labels2019[labels2019.onset.dt.year.eq(2019)].itertuples()]
    times, values, valid = features(read_battledim(2019))
    historical = [("historical", "separate", times, values, valid, catalog)]
    seq = scored(selected, historical)
    alerts = alert_times(times, seq[0][1], selected["threshold"], selected["cooldown_h"])
    pd.DataFrame({"timestamp": times, "valid": valid, "onset_score": seq[0][1], "alarm_start": times.isin(alerts)}).to_csv(
        output / "historical_2019_replay.csv", index=False)
    report = {"selection": setup, "validation": validation_score, "test_by_corpus": cohorts,
              "historical_2019": {"onset": summary(seq, selected["threshold"], selected["cooldown_h"]),
                                  "previous": summary(scored(original, historical, old=True), 0, 0, baseline=True)},
              "historical_2019_previously_seen": True}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
