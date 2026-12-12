"""Advisory L-TOWN replay using the two recovered, pre-V2 ST-GCN checkpoints."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from final_pipeline import parse_leakages_info
from unified_pipeline import DATA_DIR, OUT_DIR, extract_ensemble_alarms
from train_onset_detector import (
    DEVICE, SpatioTemporalLeakNet, build_network_info, predict_series as predict_onset,
)
from train_multiscale_localizer import MultiScaleSTGCN, predict_series as predict_location


def causal_residuals(pressures, nominal, offset):
    """Use the nominal value when observations have no past value."""
    reference = nominal[(np.arange(len(pressures)) + offset) % len(nominal)]
    readings = pressures.ffill(limit=12).to_numpy(dtype=np.float32)
    residuals = np.where(np.isfinite(readings), readings - reference, 0)
    return pd.DataFrame(residuals - np.median(residuals, axis=1, keepdims=True))


def causal_features(residuals, static_offset):
    smooth = (residuals - static_offset).rolling(6, min_periods=1).mean()
    day = smooth - smooth.shift(288)
    week = smooth - smooth.rolling(2016, min_periods=288).median().shift(72)
    return np.stack((day.fillna(0), week.fillna(0)), axis=-1).astype(np.float32)


def slow_drop(residuals):
    smooth = residuals.rolling(72, min_periods=1).mean()
    return smooth.rolling(2016, min_periods=288).median().shift(72) - smooth


def match(index, events):
    pending = list(index)
    hits = []
    for event in events.sort_values("startTime").itertuples():
        end = min(event.endTime, event.startTime + pd.Timedelta(hours=24))
        for position, alarm in enumerate(pending):
            if event.startTime <= alarm <= end:
                hits.append((event, pending.pop(position)))
                break
    return hits, pending


def predict_locations(model, features, block=4096):
    """Limit preprocessing to each inference block and the preceding 72 hours."""
    probabilities, locations = [], []
    for start in range(0, len(features), block):
        context_start = max(0, start - 863)
        discard = start - context_start
        score, xy = predict_location(model, features[context_start:start + block])
        probabilities.append(score[discard:])
        locations.append(xy[discard:])
    return np.concatenate(probabilities), np.concatenate(locations)


def read_pressures(year, columns):
    path = Path(DATA_DIR) / f"{year}_SCADA_Pressures.csv"
    frame = pd.read_csv(path, sep=";", decimal=",", parse_dates=["Timestamp"], index_col="Timestamp")
    return frame.loc[:, columns].replace([np.inf, -np.inf], np.nan).asfreq("5min")


def load_replay():
    torch.set_num_threads(4)
    models = Path(OUT_DIR)
    nominal = pd.read_pickle(models / "p_nom_week.pkl")
    coords, adjacency, _, origin, scale, _, _ = build_network_info(nominal.columns)
    normalized = ((coords - origin) / scale).astype(np.float32)
    onset = SpatioTemporalLeakNet(adjacency, normalized).to(DEVICE)
    location = MultiScaleSTGCN(adjacency, normalized).to(DEVICE)
    for model, filename in ((onset, "onset_detector_model.pt"), (location, "multiscale_localizer_model.pt")):
        model.load_state_dict(torch.load(models / filename, map_location=DEVICE, weights_only=True))

    calibration = read_pressures(2018, nominal.columns)
    residuals = causal_residuals(calibration, nominal.to_numpy(dtype=np.float32), 0)
    static_offset = residuals.iloc[:2016].median().to_numpy(dtype=np.float32)
    scale_slow = slow_drop(residuals.iloc[:2016]).std().clip(lower=.03)

    def run_year(pressures, residuals, allow_dropouts=False):
        features = causal_features(residuals, static_offset)
        prob_onset, _, _ = predict_onset(onset, features, np.zeros((len(features), 6), dtype=np.float32))
        prob_location, xy = predict_locations(location, features)
        slow = np.sort(slow_drop(residuals).div(scale_slow).clip(lower=0).to_numpy(), axis=1)[:, -3:].mean(axis=1)
        if allow_dropouts:
            # Synthetic SCADA includes burst loss. Mask inadequate samples after warm-up.
            valid = pressures.notna().sum(axis=1).ge(25)
            valid.iloc[:863] = False
        else:
            valid = pressures.notna().all(axis=1).rolling(864, min_periods=864).sum().eq(864)
        return pd.DataFrame({
            "valid": valid, "onset_score": np.where(valid, prob_onset, np.nan),
            "location_score": np.where(valid, prob_location, np.nan),
            "slow_score": np.where(valid, slow, np.nan),
            "x": xy[:, 0] * scale[0] + origin[0], "y": xy[:, 1] * scale[1] + origin[1],
        }, index=pressures.index)

    return nominal, run_year, calibration, residuals


def replay(destination):
    nominal, run_year, calibration, residuals = load_replay()
    print("Replaying 2018 SCADA for calibration", flush=True)
    validation = run_year(calibration, residuals).loc["2018-07-01":]
    events = parse_leakages_info(Path(DATA_DIR) / "leakages_info.yalm")
    validation_events = events[events.startTime.between("2018-07-01", "2019-01-01", inclusive="left")]
    def alarms(frame, config):
        threshold, threshold_slow, weight, cooldown = config
        return extract_ensemble_alarms(frame.onset_score, frame.location_score, frame.slow_score,
                                       threshold, threshold_slow, w_on=weight, consec=12,
                                       cooldown_days=cooldown)
    ranked = []
    for config in product((.80, .85, .90), (8.5, 10., float("inf")), (.5, .7, 1.), (1, 3, 5)):
        hits, unmatched = match(alarms(validation, config), validation_events)
        f1 = 2 * len(hits) / (len(hits) + len(validation_events) + len(unmatched))
        ranked.append((f1, -len(unmatched), config))
    f1, _, config = max(ranked, key=lambda item: item[:2])
    print(f"Frozen policy {config}, 2018 H2 F1={f1:.3f}; replaying 2019 SCADA", flush=True)
    evaluation = read_pressures(2019, nominal.columns)
    result = run_year(evaluation, causal_residuals(evaluation, nominal.to_numpy(dtype=np.float32), 288))
    result["alarm_start"] = result.index.isin(alarms(result, config))
    result["mode"] = "shadow"
    destination.mkdir(parents=True, exist_ok=True)
    result.to_csv(destination / "recovered_replay.csv", mode="x", index_label="timestamp")
    with (destination / "policy.json").open("x", encoding="utf-8") as handle:
        json.dump({"calibration": "2018 H2", "match_hours": 24, "calibration_f1": f1,
                   "threshold_nn": config[0], "threshold_slow": config[1] if np.isfinite(config[1]) else None,
                   "onset_weight": config[2], "cooldown_days": config[3], "consecutive_samples": 12},
                  handle, indent=2, allow_nan=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    replay(parser.parse_args().output)

