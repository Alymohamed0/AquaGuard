"""Generate EPANET telemetry and evaluate on entirely held-out GIS scenarios."""

import argparse
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier

from maquette_monitor import MonitorSettings, analyze, commission
from maquette_twin import MaquetteTwin, OUTPUT

STEP = 5
SPLIT = {
    "train": ("S00", "S02", "S03", "S04", "S06", "S10"),
    "validation": ("S01", "S05", "S13", "S15"),
    "test": ("S07", "S08", "S09", "S11", "S12", "S14"),
}


def noisy(frame, twin, rng, gain, bias, stress=False):
    data = frame.copy()
    for i, channel in enumerate(twin.sensors):
        size = len(data)
        smooth_drift = np.linspace(0, rng.normal(0, 0.025 if stress else 0.009), size)
        data[channel] = (data[channel] * gain[i] + bias[i] + smooth_drift
                         + rng.normal(0, 0.04 if stress else 0.02, size))
        if stress:
            data.loc[rng.choice(data.index, size=2, replace=False), channel] = np.nan
    return data


def generate(twin, repetitions):
    if repetitions < 1:
        raise ValueError("Use at least one independent simulated session per scenario.")
    scenarios = [scenario for ids in SPLIT.values() for scenario in ids]
    if sorted(scenarios) != sorted(twin.scenarios.scenario_id):
        raise ValueError("Every GIS scenario must be assigned to exactly one split.")
    nominal, _ = twin.simulate("S00", step=STEP)
    nominal = nominal.iloc[:24]
    for split, ids in SPLIT.items():
        for sid in ids:
            for repeat in range(repetitions):
                seed = np.random.SeedSequence([3027, int(sid[1:]), repeat])
                rng = np.random.default_rng(seed)
                stress = bool(repeat % 2)
                scale = float(rng.uniform(0.80, 1.17))
                speed = float(rng.uniform(0.94, 1.04))
                gain = rng.normal(1, 0.035 if stress else 0.015, len(twin.sensors))
                bias = rng.normal(0, 0.025, len(twin.sensors))
                calibration = noisy(nominal, twin, rng, gain, bias)
                flow, truth = twin.simulate(sid, scale, speed, STEP)
                # The GIS scenario defines [0, duration), so the terminal state is excluded.
                flow, truth = flow.iloc[:-1], truth.iloc[:-1]
                yield {
                    "split": split, "scenario_id": sid, "run_id": f"{sid}-{repeat:02}",
                    "repeat": repeat, "stress": stress,
                    "demand_scale": scale, "pump_speed": speed,
                    "flow": noisy(flow, twin, rng, gain, bias, stress),
                    "truth": truth,
                    "calibration": calibration,
                    "offsets": commission(calibration, twin),
                }


def predict(sessions, twin, settings):
    results = []
    for session in sessions:
        result = analyze(session["flow"], twin, session["offsets"], settings, STEP)
        truth = session["truth"]
        for zone in twin.zones.zone:
            key = zone.lower()
            mask = result.zone == zone
            result.loc[mask, "true_lpm"] = truth[f"leak_{key}_lpm"].to_numpy()
            result.loc[mask, "observable_lpm"] = truth[f"observable_{key}_lpm"].to_numpy()
        result["run_id"] = session["run_id"]
        results.append(result)
    return pd.concat(results, ignore_index=True)


def score(results):
    detections, false_alarms, eligible, matched_all = 0, 0, 0, 0
    delays, lead = [], []
    total_zone_events = 0
    for _, group in results.groupby(["run_id", "zone"]):
        alarm_starts = group.alarm & ~group.alarm.shift(fill_value=False)
        active = group.observable_lpm > 0
        all_active = group.true_lpm > 0
        hits = group[alarm_starts & active]
        # Ramp/pulse profiles from one physical operation form one zone event.
        if active.any():
            eligible += 1
            if not hits.empty:
                detections += 1
                alarm_time = hits.time_s.iloc[0]
                delays.append(float(alarm_time - group.loc[active, "time_s"].iloc[0]))
                watch = group[group.watch & active & (group.time_s < alarm_time)]
                if not watch.empty:
                    lead.append(float(alarm_time - watch.time_s.iloc[0]))
        if all_active.any():
            total_zone_events += 1
            matched_all += int((alarm_starts & all_active).any() and not hits.empty)
        false_alarms += int((alarm_starts & ~active).sum())
    time_rows = results[results.valid & (results.observable_lpm > 0)]
    errors = time_rows.estimated_lpm - time_rows.observable_lpm
    sessions_hours = results.groupby("run_id").time_s.nunique().sum() * STEP / 3600
    return {
        "runs": int(results.run_id.nunique()),
        "observable_zone_events": eligible,
        "all_zone_events_excluding_header": total_zone_events,
        "matched_all_zone_events": matched_all,
        "detected_correct_zone": detections,
        "missed_observable_zone_events": eligible - detections,
        "false_alarm_episodes": false_alarms,
        "false_alarms_per_run_hour": false_alarms / sessions_hours,
        "observable_event_recall": detections / eligible if eligible else None,
        "zone_event_f1": (2 * detections / (eligible + detections + false_alarms)
                          if eligible + detections + false_alarms else None),
        "valid_zone_samples_fraction": float(results.valid.mean()),
        "active_valid_estimation_samples": int(len(errors)),
        "active_flow_mae_lpm": float(errors.abs().mean()) if len(errors) else None,
        "active_flow_bias_lpm": float(errors.mean()) if len(errors) else None,
        "median_detection_delay_s": float(np.median(delays)) if delays else None,
        "watch_before_alarm_count": len(lead),
        "median_watch_lead_over_alarm_s": float(np.median(lead)) if lead else None,
    }


def ml_comparison(training, validation, test, output):
    """Fit only on training rows. Choose probability cutoffs using validation sessions."""
    cols = ["estimated_lpm", "residual_lpm"]
    train_valid = training[training.valid]
    for model in (LogisticRegression(class_weight="balanced", random_state=3027),
                  HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=7, random_state=3027)):
        model.fit(train_valid[cols], train_valid.observable_lpm > 0)

        def probabilities(frame):
            probs = pd.Series(0.0, index=frame.index)
            probs.loc[frame.valid] = model.predict_proba(frame.loc[frame.valid, cols])[:, 1]
            return probs

        def apply(frame, probs, threshold):
            result = frame.copy()
            signal = (probs >= threshold) & result.valid
            prev = signal.groupby([result.run_id, result.zone]).shift(fill_value=False)
            result["alarm"] = signal & prev
            result["watch"] = False
            return score(result)

        val_probs = probabilities(validation)
        candidates = [(threshold, apply(validation, val_probs, threshold))
                      for threshold in (0.3, 0.5, 0.65, 0.8, 0.9)]
        threshold, val = max(candidates, key=lambda item: ranking(item[1]))
        name = type(model).__name__
        artifact = f"{name}.joblib"
        joblib.dump({"classifier": model, "features": cols, "threshold": threshold}, output / artifact)
        yield name, {
            "artifact": artifact,
            "threshold": threshold, "validation": val,
            "test": apply(test, probabilities(test), threshold),
        }


def ranking(metrics):
    return (metrics["zone_event_f1"] or 0, -metrics["false_alarm_episodes"],
            -(metrics["median_detection_delay_s"] or 0))


def main(output, repetitions):
    output.mkdir(parents=True, exist_ok=True)
    twin = MaquetteTwin()
    twin.write_inp(output / "AquaGuard_Maquette.inp")
    sessions = list(generate(twin, repetitions))
    by_split = {split: [s for s in sessions if s["split"] == split] for split in SPLIT}
    candidates = []
    for threshold, alpha, persist in product((0.08, 0.12, 0.18), (0.25, 0.50), (2, 3)):
        settings = MonitorSettings(threshold, alpha, persist)
        candidates.append((settings, score(predict(by_split["validation"], twin, settings))))
    settings, val = max(candidates, key=lambda item: ranking(item[1]))
    train, validation, test = (predict(by_split[split], twin, settings) for split in SPLIT)
    report = {
        "source": "EPANET 2.2 synthetic prototype sessions; GIS scenario definitions",
        "sample_step_s": STEP, "scenario_split": SPLIT,
        "operational_detector": asdict(settings), "validation": val, "test": score(test),
        "blind_header_event_runs": int(sum(s["scenario_id"] == "S14" for s in by_split["test"])),
        "model_comparison": dict(ml_comparison(train, validation, test, output)),
    }
    for key in ("flow", "truth", "calibration"):
        pd.concat([s[key].assign(run_id=s["run_id"]) for s in sessions]).to_csv(
            output / f"{key}.csv", index=False
        )
    pd.DataFrame([{k: v for k, v in s.items() if k not in {"flow", "truth", "calibration", "offsets"}}
                  for s in sessions]).to_csv(output / "run_manifest.csv", index=False)
    test.to_csv(output / "test_zone_predictions.csv", index=False)
    for filename, item in (("evaluation.json", report), ("monitor_settings.json", asdict(settings))):
        (output / filename).write_text(json.dumps(item, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--repetitions", type=int, default=8)
    args = parser.parse_args()
    main(args.output, args.repetitions)
