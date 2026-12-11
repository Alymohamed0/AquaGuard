"""Train and stress-test a GIS/EPANET prototype shadow detector at five-second cadence."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from maquette_monitor import analyze, commission, read_settings, read_telemetry
from maquette_twin import MaquetteTwin
from ltown_features import OUTPUT

STEP = 5
SEED = 65391
RATE_VARIANTS = {
    "train": (0.06, 0.11, 0.18, 0.28, 0.50),
    "validation": (0.07, 0.10, 0.16, 0.31, 0.52),
    "test": (0.08, 0.12, 0.20, 0.36, 0.56),
}
FEATURES = ["residual_mean_15s", "residual_mean_40s", "residual_mean_75s",
            "residual_change_25s", "residual_std_40s", "common_residual_40s"]


def feature_frame(raw, twin, offsets):
    data = read_telemetry(raw, twin)
    result = []
    breaks = data.time_s.diff().sub(STEP).abs().gt(0.15 * STEP)
    channels = list(twin.sensors)
    for zone in twin.zones.zone:
        i, o = [key for key in channels if key[2] == zone.lower()]
        valid = data[i].between(twin.sensors[i].range_min_lpm, twin.sensors[i].range_max_lpm)
        valid &= data[o].between(twin.sensors[o].range_min_lpm, twin.sensors[o].range_max_lpm)
        residual = (data[i] - data[o] - offsets[zone]).where(valid)
        group = (breaks | ~valid).cumsum()
        r = residual.groupby(group)
        frame = pd.DataFrame({"time_s": data.time_s, "zone": zone, "sensor_valid": valid})
        frame[FEATURES[0]] = r.transform(lambda a: a.rolling(3, min_periods=3).mean())
        frame[FEATURES[1]] = r.transform(lambda a: a.rolling(8, min_periods=3).mean())
        frame[FEATURES[2]] = r.transform(lambda a: a.rolling(15, min_periods=3).median())
        frame[FEATURES[3]] = frame[FEATURES[0]] - frame[FEATURES[0]].groupby(group).shift(5).fillna(frame[FEATURES[0]])
        frame[FEATURES[4]] = r.transform(lambda a: a.rolling(8, min_periods=3).std())
        frame["group"] = group
        result.append(frame)
    features = pd.concat(result, ignore_index=True)
    features[FEATURES[-1]] = features.groupby("time_s")[FEATURES[1]].transform("median").fillna(0.0)
    features["valid"] = features.sensor_valid & features[FEATURES].notna().all(axis=1)
    return features


def confirm(rows, scores, threshold, persist, off_ratio=0.72):
    alarms = np.zeros(len(rows), dtype=bool)
    for indices in rows.groupby("zone", sort=False).indices.values():
        p = scores[indices]
        groups = rows.group.iloc[indices].to_numpy()
        count = below = 0
        active = False
        prev = None
        for i, (score, group) in enumerate(zip(p, groups)):
            if prev != group or not np.isfinite(score):
                count = below = 0
                active = False
            prev = group
            if not np.isfinite(score):
                continue
            count = count + 1 if score >= threshold else 0
            below = below + 1 if score < threshold * off_ratio else 0
            active = count >= persist or (active and below < 3)
            alarms[indices[i]] = active
    return alarms


def predict_candidate(model, features):
    good = features.valid.to_numpy()
    X = features.loc[good, FEATURES]
    score = np.full(len(features), np.nan)
    rate = score.copy()
    if good.any():
        score[good] = (X[FEATURES[2]] if model["family"] == "robust"
                       else model["detector"].predict_proba(X)[:, 1])
        rate[good] = np.maximum(X[FEATURES[1]] if model["family"] == "robust"
                                else model["regressor"].predict(X), 0)
    return score, rate


def shadow_predict(raw, baseline, twin, model):
    rows = feature_frame(raw, twin, commission(baseline, twin))
    p, q = predict_candidate(model, rows)
    alarm = confirm(rows, p, model["threshold"], model["persist"])
    return rows[["time_s", "zone", "valid"]].assign(
        score=p, alarm=alarm, estimated_lpm=q, mode="shadow"
    )


def scenario_sessions(twin):
    original_demands = twin.scenario_demands
    original_leaks = twin.scenario_leaks
    base, _ = twin.simulate("S00", step=STEP)
    template = original_leaks[original_leaks.leak_mode == "valve_drain"].groupby("zone").head(1).set_index("zone", drop=False)
    twin.scenarios = pd.concat([twin.scenarios, twin.scenarios.iloc[:1].assign(scenario_id="PROTOTYPE")])
    for split_no, (split, levels) in enumerate(RATE_VARIANTS.items()):
        for zone_no, z in enumerate(twin.zones.zone):
            for level_no, rate in enumerate((0.0, *levels)):
                for rep, profile in enumerate(("step", "ramp", "pulsed")):
                    seed = np.random.SeedSequence([SEED, split_no, zone_no, level_no, rep])
                    rng = np.random.default_rng(seed)
                    demand_case = "S11" if rng.random() < 0.4 else "S00"
                    twin.scenario_demands = original_demands[original_demands.scenario_id == demand_case].assign(scenario_id="PROTOTYPE")
                    start = int(rng.integers(19, 46)) * STEP
                    stop = start + int(rng.integers(25, 58)) * STEP
                    rec = template.loc[[z]].copy()
                    rec = rec.assign(scenario_id="PROTOTYPE", start_s=start, end_s=stop, leak_flow_lpm=rate,
                                     profile=profile, ramp_s=40 + 15 * split_no, pulse_period_s=45 + 10 * split_no, duty=0.65)
                    if rate == 0 and rep == 2:
                        blind = original_leaks[original_leaks.scenario_id.isin(("S12", "S13", "S14"))].iloc[[zone_no]]
                        rec = blind.assign(scenario_id="PROTOTYPE", start_s=start, end_s=stop)
                    elif rate == 0:
                        rec = rec.iloc[:0]
                    elif rep == 2 and level_no >= 4:
                        other = template.loc[[twin.zones.zone.iloc[(zone_no + 1) % 3]]]
                        rec = pd.concat([rec, other.assign(scenario_id="PROTOTYPE", start_s=start + 55, end_s=stop + 35,
                                                            leak_flow_lpm=rate / 2, profile="step")])
                    twin.scenario_leaks = rec
                    severity = ("mild", "moderate", "severe")[(rep + zone_no + level_no) % 3]
                    noise, drift, dropout = {"mild": (.022, .020, 0), "moderate": (.040, .048, 1),
                                             "severe": (.060, .086, 2)}[severity]
                    scale = float(rng.uniform(.76, 1.19))
                    speed = float(rng.uniform(.94, 1.06))
                    q, truth = twin.simulate("PROTOTYPE", scale, speed, step=STEP)
                    q, truth = q.iloc[:-1].copy(), truth.iloc[:-1].copy()
                    baseline = base.iloc[:24].copy()
                    for ch in twin.sensors:
                        gain = rng.normal(1, .025 + noise * .3)
                        bias = rng.normal(0, .024)
                        baseline[ch] = baseline[ch] * gain + bias + rng.normal(0, .016, len(baseline))
                        q[ch] = (q[ch] * gain + bias + rng.normal(0, noise, len(q))
                                 + np.linspace(0, rng.normal(0, drift), len(q)))
                        for n in rng.integers(6, len(q) - 5, size=dropout):
                            q.loc[n:n + 1, ch] = np.nan
                    run = f"{split}-{z}-{level_no}-{rep}"
                    commissioned = commission(baseline, twin)
                    frame = feature_frame(q, twin, commissioned)
                    for zone, sel in frame.groupby("zone", sort=False).groups.items():
                        frame.loc[sel, "true_lpm"] = truth[f"observable_{zone.lower()}_lpm"].to_numpy()
                    yield dict(run=run, split=split, designated_zone=z, scheduled_lpm=rate, profile=profile,
                               severity=severity, blind=bool(rate == 0 and rep == 2), demand_case=demand_case,
                               pump_speed=speed, demand_scale=scale, frame=frame, telemetry=q,
                               truth=truth, baseline=baseline, commissioned=commissioned)
    twin.scenario_demands, twin.scenario_leaks = original_demands, original_leaks


def metrics(raw):
    hits = total = false = 0
    delays, errors, rate_group = [], [], {}
    for item, flag, rates in raw:
        rows = item["frame"]
        for _, idx in rows.groupby("zone", sort=False).indices.items():
            true = rows.true_lpm.iloc[idx].to_numpy()
            active = true > 0
            alarm = flag[idx]
            starts = alarm & ~np.r_[False, alarm[:-1]]
            false += int((starts & ~active).sum())
            if active.any():
                total += 1
                hit = np.flatnonzero(starts & active)
                group = f"{true.max():.2f}"
                tally = rate_group.setdefault(group, {"hits": 0, "events": 0})
                tally["events"] += 1
                observed = active & np.isfinite(rates[idx])
                errors.extend(np.abs(rates[idx][observed] - true[observed]))
                if len(hit):
                    hits += 1
                    tally["hits"] += 1
                    delays.append(float((hit[0] - np.flatnonzero(active)[0]) * STEP))
    hours = len(raw) / 6
    return {"runs": len(raw), "events": total, "hits": hits, "false_alarm_starts": false,
            "false_alarm_starts_per_hour": false / hours, "recall": hits / total if total else None,
            "event_f1": 2 * hits / (hits + total + false) if hits + total + false else None,
            "flow_mae_lpm": float(np.mean(errors)) if errors else None,
            "median_delay_s": float(np.median(delays)) if delays else None, "by_peak_rate_lpm": rate_group}


def score(sessions, model):
    raw = []
    for item in sessions:
        rows = item["frame"]
        p, q = predict_candidate(model, rows)
        raw.append((item, confirm(rows, p, model["threshold"], model["persist"]), q))
    return raw


def rank(metrics):
    return ((metrics["event_f1"] or 0) - .025 * metrics["false_alarm_starts_per_hour"]
            - .25 * (metrics["flow_mae_lpm"] or 0) - .001 * (metrics["median_delay_s"] or 0))


def run(output):
    twin = MaquetteTwin()
    sessions = list(scenario_sessions(twin))
    splits = {name: [s for s in sessions if s["split"] == name] for name in RATE_VARIANTS}
    training = pd.concat([s["frame"] for s in splits["train"]], ignore_index=True).query("valid")
    X = training[FEATURES]
    y = training.true_lpm
    regression = HistGradientBoostingRegressor(max_iter=70, max_leaf_nodes=9, min_samples_leaf=90, random_state=SEED)
    regression.fit(X, y)
    logistic = make_pipeline(StandardScaler(), LogisticRegression(C=.2, max_iter=150))
    boosted = HistGradientBoostingClassifier(max_iter=70, max_leaf_nodes=9, min_samples_leaf=90, random_state=SEED)
    logistic.fit(X, y >= .04)
    boosted.fit(X, y >= .04)
    compare = []
    for family, detector in (("robust", None), ("logistic", logistic), ("boosted", boosted)):
        base = {"family": family, "detector": detector, "regressor": regression}
        levels = (.055, .08, .11, .14, .17) if family == "robust" else (.25, .40, .55, .70, .85)
        choices = []
        for threshold in levels:
            for persist in (2, 4, 6):
                model = base | {"threshold": threshold, "persist": persist}
                val = metrics(score(splits["validation"], model))
                choices.append((rank(val), model, val))
        _, model, val = max(choices, key=lambda entry: entry[0])
        compare.append((model, val))
    winner, winner_val = max(compare, key=lambda pair: rank(pair[1]))
    print(f"Frozen prototype selection {winner['family']} / {winner['threshold']} / {winner['persist']}", flush=True)
    comparison = [{"family": m["family"], "threshold": m["threshold"], "persist": m["persist"],
                   "validation": v, "test": metrics(score(splits["test"], m))}
                  for m, v in compare]
    old_settings = read_settings()
    old_raw = []
    for item in splits["test"]:
        baseline = analyze(item["telemetry"], twin, item["commissioned"], old_settings, STEP)
        old_raw.append((item, baseline.alarm.to_numpy(), baseline.estimated_lpm.to_numpy()))
    report = {"seed": SEED, "cadence_s": STEP, "rates": RATE_VARIANTS,
              "split_run_counts": {k: len(v) for k, v in splits.items()},
              "selected_on_validation": {k: winner[k] for k in ("family", "threshold", "persist")},
              "comparison": comparison, "legacy_settings": asdict(old_settings), "legacy_baseline_test": metrics(old_raw),
              "shadow_only": True}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(winner, output / "prototype_shadow.joblib", compress=3)
    pd.DataFrame([{k: v for k, v in s.items() if k not in {"frame", "telemetry", "truth", "baseline", "commissioned"}}
                  for s in sessions]).to_csv(output / "prototype_split_manifest.csv", index=False)
    for key in ("telemetry", "truth", "baseline"):
        pd.concat([s[key].assign(run=s["run"]) for s in sessions]).to_parquet(
            output / f"prototype_{key}.parquet", index=False)
    predictions = [s["frame"][["time_s", "zone", "valid", "true_lpm"]].assign(
        run=s["run"], alarm=flag, estimated_lpm=q)
        for s, flag, q in score(splits["test"], winner)]
    pd.concat(predictions).to_csv(output / "prototype_test_predictions.csv", index=False)
    (output / "prototype_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected": report["selected_on_validation"], "test": next(
        entry["test"] for entry in comparison if entry["family"] == winner["family"]),
        "legacy_baseline_test": report["legacy_baseline_test"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    run(parser.parse_args().output)
