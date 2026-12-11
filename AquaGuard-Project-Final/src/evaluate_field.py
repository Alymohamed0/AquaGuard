"""Compare frozen prototype models on new EPANET sessions with sensor gain and drift."""

import argparse
import hashlib
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from field_monitor import field_alarm, fit_commissioning, prepare
from ltown_features import OUTPUT
from maquette_monitor import analyze, commission, read_settings
from maquette_twin import MaquetteTwin
from train_prototype import metrics, shadow_predict

SEED = 591730
STUDY = OUTPUT / "field_review"
GRID = {
    "validation": (0.0, 0.075, 0.135, 0.19, 0.30, 0.47),
    "test": (0.0, 0.065, 0.145, 0.23, 0.36, 0.53),
}


def sessions(twin, grid=GRID, seed=SEED, disturbance_profile=None):
    stable = [twin.simulate("S00", demand_scale=1, speed=speed)[0].iloc[:16]
              for speed in (0.84, 0.98, 1.12)]
    clean = pd.concat(stable, ignore_index=True)
    clean["time_s"] = np.arange(len(clean)) * 5
    original_demands = twin.scenario_demands.copy()
    original_leaks = twin.scenario_leaks.copy()
    valves = original_leaks[original_leaks.leak_mode == "valve_drain"].groupby("zone").head(1).set_index("zone")
    blind = original_leaks[original_leaks.scenario_id.isin(("S12", "S13", "S14"))]
    twin.scenarios = pd.concat([twin.scenarios, twin.scenarios.iloc[:1].assign(scenario_id="FIELD")])
    for split_no, (split, rates) in enumerate(grid.items()):
        for zi, ri, rep in product(range(3), range(len(rates)), range(3 if split == "validation" else 4)):
            rng = np.random.default_rng(np.random.SeedSequence([seed, split_no, zi, ri, rep]))
            zone, rate = twin.zones.zone.iloc[zi], rates[ri]
            scenario = "S11" if rep in (0, 3) else "S00"
            start = int(rng.integers(15, 44)) * 5
            end = start + int(rng.integers(31, 69)) * 5
            profile = ("step", "ramp", "pulsed", "ramp")[rep]
            record = valves.loc[[zone]].assign(zone=zone, leak_flow_lpm=rate, start_s=start, end_s=end,
                                             profile=profile, ramp_s=85 if rep != 3 else 175,
                                             pulse_period_s=65, duty=0.62)
            if ri == 0:
                record = blind.iloc[[zi]].assign(start_s=start, end_s=end) if rep == 2 else record.iloc[:0]
            elif ri >= 3 and rep == 3:
                second = twin.zones.zone.iloc[(zi + 1) % 3]
                record = pd.concat([record, valves.loc[[second]].assign(zone=second, profile="step",
                                   leak_flow_lpm=round(rate * .55, 3), start_s=start + 45, end_s=end)])
            twin.scenario_demands = original_demands[original_demands.scenario_id == scenario].assign(scenario_id="FIELD")
            twin.scenario_leaks = record.assign(scenario_id="FIELD")
            flow, truth = twin.simulate("FIELD", demand_scale=float(rng.uniform(.84, 1.15)),
                                        speed=float(rng.uniform(.91, 1.11)))
            flow, truth = flow.iloc[:-1].copy(), truth.iloc[:-1].copy()
            calibration = clean.copy()
            sensitivity = 0.026 if rep < 2 else 0.050
            for key in twin.sensors:
                gain = rng.normal(1, 0.09)
                offset = rng.normal(0, 0.044)
                drift = np.linspace(0, rng.normal(0, 0.038 if rep < 2 else 0.072), len(flow))
                smooth_noise = pd.Series(rng.normal(0, sensitivity, len(flow))).ewm(alpha=.62).mean().to_numpy()
                calibration[key] = gain * calibration[key] + offset + rng.normal(0, .010, len(calibration))
                flow[key] = gain * flow[key] + offset + drift + smooth_noise
            if rep >= 2:
                for key in rng.choice(list(twin.sensors), 2, replace=False):
                    missing = int(rng.integers(11, 98))
                    flow.loc[missing:missing + rep + 1, key] = np.nan
            if disturbance_profile is not None:
                for key in rng.choice(list(twin.sensors), 2, replace=False):
                    j = int(rng.integers(15, 108))
                    flow.loc[j, key] += rng.choice((-1, 1)) * rng.uniform(.15, .39)
            if disturbance_profile == "drift":
                for key in rng.choice(list(twin.sensors), 2, replace=False):
                    k = int(rng.integers(25, 64))
                    flow.loc[k:, key] += np.linspace(0, rng.normal(0, .10), len(flow) - k)
            if disturbance_profile == "interruption":
                k = int(rng.integers(24, 96))
                keys = rng.choice(list(twin.sensors), 3, replace=False)
                flow.loc[k:k + 4, keys] = np.nan
                j = int(rng.integers(20, 100))
                key = keys[0]
                flow.loc[j:j + 6, key] = flow[key].shift(2).loc[j:j + 6]
            names = list(twin.zones.zone)
            truth_rows = pd.concat([
                pd.DataFrame({"time_s": flow.time_s, "zone": z, "true_lpm": truth[f"observable_{z.lower()}_lpm"]})
                for z in names
            ], ignore_index=True)
            yield {"split": split, "run": f"{split}-{zi}-{ri}-{rep}", "profile": profile, "rate": rate,
                   "flow": flow, "commissioning": calibration, "frame": truth_rows}
    twin.scenario_demands, twin.scenario_leaks = original_demands, original_leaks


def evaluate(output):
    twin = MaquetteTwin()
    existing = joblib.load(OUTPUT / "prototype_shadow.joblib")
    reference = read_settings()
    datasets = {"validation": [], "test": []}
    for item in sessions(twin):
        fitted = fit_commissioning(item["commissioning"], twin)
        item["field"] = prepare(item["flow"], twin, fitted)
        item["fitted"] = fitted
        datasets[item["split"]].append(item)
    # Rate error, delay and false-alarm penalty are fixed before reading the test results.
    def rank(m):
        return m["event_f1"] - .018 * m["false_alarm_starts_per_hour"] - .50 * m["flow_mae_lpm"] - .001 * (m["median_delay_s"] or 0)

    def candidate(items, threshold, persist):
        return [(item, field_alarm(item["field"], threshold, persist), item["field"].estimated_lpm.to_numpy())
                for item in items]

    choices = [(t, p, metrics(candidate(datasets["validation"], t, p)))
               for t, p in product((0.07, 0.10, 0.13, 0.17), (2, 4, 6))]
    t, p, validation = max(choices, key=lambda row: rank(row[2]))
    policy = {"threshold": t, "persist": p, "cadence_s": 5, "mode": "shadow",
              "method": "flow_aware_gis_residual", "selection": "validation"}
    output.mkdir(parents=True, exist_ok=True)
    (output / "field_policy.json").write_text(json.dumps(policy, indent=2) + "\n", encoding="utf-8")
    evaluations = {}
    for split, items in datasets.items():
        results = {"flow_aware": candidate(items, t, p), "prior_boosted": [], "current_dashboard": []}
        common_rate_error = {"flow_aware": [], "prior_boosted": [], "current_dashboard": []}
        negative_runs = {"flow_aware": 0, "prior_boosted": 0, "current_dashboard": 0}
        normal_runs = 0
        alerts = []
        for item, field_alarm_values, field_rate in results["flow_aware"]:
            values, base = item["flow"], item["commissioning"]
            prior = shadow_predict(values, base, twin, existing)
            current = analyze(values, twin, commission(base, twin), reference)
            result_per_method = {
                "flow_aware": (field_alarm_values, field_rate),
                "prior_boosted": (prior.alarm.to_numpy(), prior.estimated_lpm.to_numpy()),
                "current_dashboard": (current.alarm.to_numpy(), current.estimated_lpm.to_numpy()),
            }
            truth = item["frame"].true_lpm.to_numpy()
            common = (truth > 0) & np.logical_and.reduce([np.isfinite(rate) for _, rate in result_per_method.values()])
            normal_runs += int(not (truth > 0).any())
            for key, (flag, rate) in result_per_method.items():
                if key != "flow_aware":
                    results[key].append((item, flag, rate))
                common_rate_error[key].extend(np.abs(rate[common] - truth[common]))
                negative_runs[key] += int(not (truth > 0).any() and flag.any())
                if split == "test":
                    alerts.append(item["frame"].assign(run=item["run"], method=key, alarm=flag, estimated_lpm=rate))
        evaluations[split] = {key: metrics(entries) | {
            "flow_mae_common_active_samples_lpm": float(np.mean(common_rate_error[key])),
            "common_active_samples": len(common_rate_error[key]),
            "zero_observable_runs_with_alarm": negative_runs[key], "zero_observable_runs": normal_runs,
        } for key, entries in results.items()}
        if alerts:
            pd.concat(alerts, ignore_index=True).to_csv(output / "test_predictions.csv", index=False)
    report = {
        "seed": SEED, "policy": policy, "rate_grid_lpm": GRID,
        "prior_boosted_sha256": hashlib.sha256((OUTPUT / "prototype_shadow.joblib").read_bytes()).hexdigest(),
        "current_dashboard_settings": asdict(reference),
        "validation_selected_score": rank(validation),
        "flow_aware_commissioning_zone_count": {
            split: sum(x.varied_flow for item in items for x in item["fitted"].values()) for split, items in datasets.items()
        },
        "results": evaluations,
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key in ("flow", "commissioning"):
        pd.concat([item[key].assign(run=item["run"], split=split)
                   for split, items in datasets.items() for item in items], ignore_index=True).to_parquet(output / f"{key}.parquet", index=False)
    print(json.dumps({split: {key: {k:v for k,v in m.items() if k != "by_peak_rate_lpm"}
                              for key,m in methods.items()} for split,methods in evaluations.items()}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=STUDY)
    evaluate(parser.parse_args().output)
