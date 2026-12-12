"""Replay frozen L-TOWN detectors against newly generated EPANET scenarios."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import wntr

from compare_ltown_shadow import export_gis, geometry
from ltown_features import DATA, PRESSURE, sensor_frame
from ltown_inference import analyze

WEIGHTS = {
    "final": ("outputs/model_comparison/ltown_shadow.joblib", "outputs/model_comparison/ltown_onset/model.joblib"),
    "recovery": ("outputs/onset_detector_model.pt", "outputs/multiscale_localizer_model.pt",
                 "outputs/ltown_shadow_comparison/policy.json", "outputs/p_nom_week.pkl"),
}


def model_hashes(recovery_root):
    return {f"{name}/{path}": hashlib.sha256((root / path).read_bytes()).hexdigest()
            for name, root in (("final", FINAL), ("recovery", recovery_root))
            for path in WEIGHTS[name]}


FINAL = Path(__file__).resolve().parents[1]
MODES = ("final_continuous", "final_onset", "recovery")
WINDOW = pd.Timedelta(hours=24)


def truth(dataset, scenario):
    path = dataset / "leak_labels" / f"{scenario}.parquet"
    if not path.is_file():
        return []
    labels = pd.read_parquet(path)
    events = []
    for pipe, group in labels.groupby("leak_pipe_id"):
        detectable = group[group.leak_detectable]
        events.append({
            "scenario": scenario, "pipe": pipe, "leak_type": str(group.leak_type.iloc[0]),
            "physical_start": group.leak_onset_time.iloc[0],
            "start": detectable.timestamp.min(), "end": detectable.timestamp.max(),
            "peak_m3h": float(group.leak_rate_m3h.max()),
        })
    return sorted(events, key=lambda event: (pd.isna(event["start"]), str(event["start"]), event["pipe"]))


def match_events(alarms, events):
    """Consume at most one alarm per event and judge delay from observable onset."""
    remaining = set(alarms)
    matches = {}
    for event in events:
        start = event["start"]
        if pd.isna(start):
            continue
        end = min(start + WINDOW, event["end"])
        options = [alarm for alarm in remaining if start <= alarm <= end]
        if options:
            first = min(options)
            matches[event["pipe"]] = first
            remaining.remove(first)
    return matches, remaining


def build_summary(log, alarm_log, event_log, scenario_log):
    hits = int(event_log.matched.sum())
    eligible = int(event_log.start.notna().sum())
    false = int(alarm_log.matched_pipe.eq("").sum())
    delay = event_log.loc[event_log.matched, "delay_h"]
    controls = scenario_log.loc[scenario_log.category.eq("normal")]
    return {
        "samples": len(log), "valid_samples": int(log.valid.sum()),
        "events": eligible, "matched": hits, "unmatched_alarms": false,
        "precision": hits / len(alarm_log) if len(alarm_log) else None,
        "recall": hits / eligible if eligible else None,
        "event_f1": 2 * hits / (eligible + len(alarm_log)) if eligible + len(alarm_log) else None,
        "median_delay_hours": float(delay.median()) if hits else None,
        "no_leak_scenarios_with_candidate": int(controls.candidates.gt(0).sum()),
        "no_leak_scenarios": len(controls),
    }


def run(dataset, recovery_root, output, selection_path=None):
    selection = json.loads(selection_path.read_bytes()) if selection_path else None
    data_info = json.loads((dataset / "run_summary.json").read_bytes())
    meta = pd.read_csv(dataset / "scenario_metadata.csv")
    if (len(meta) != data_info["n_requested"] or meta.scenario_id.duplicated().any()
            or len(meta) != data_info["n_accepted"]):
        raise ValueError("Complete all requested EPANET scenarios before evaluation.")
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Choose an empty output folder: {output}")
    sys.path.insert(0, str(recovery_root / "src"))
    from ltown_shadow_replay import causal_residuals, extract_ensemble_alarms, load_replay

    policy = json.loads((recovery_root / "outputs/ltown_shadow_comparison/policy.json").read_bytes())
    nominal, recovery_predict, _, _ = load_replay()
    network = wntr.network.WaterNetworkModel(str(DATA / "L-TOWN.inp"))
    pipes = {pid: tuple((a + b) / 2 for a, b in zip(link.start_node.coordinates, link.end_node.coordinates))
             for pid, link in network.pipes()}
    alarms, events, logs, scenario_stats = [], [], [], []
    sensor_samples = []
    prior_registries = [
        FINAL / "augmentation/outputs/realistic_v2/leak_registry.csv",
        FINAL / "augmentation/outputs/realistic_v2_external/leak_registry.csv",
        recovery_root / "augmentation/outputs/realistic_v2/leak_registry.csv",
    ]
    prior_pipes = set()
    for registry in prior_registries:
        prior_pipes.update(pd.read_csv(registry).leak_pipe_id)

    if selection:
        if selection["weights"] != model_hashes(recovery_root):
            raise ValueError("Frozen replay models or policy changed.")
        holdout_pipes = set(pd.read_csv(dataset / "leak_registry.csv").leak_pipe_id)
        if holdout_pipes & (set(selection["development_pipes"]) | prior_pipes):
            raise ValueError("Holdout pipes overlap the development set or prior leak registries.")

    for scenario in meta.itertuples(index=False):
        telemetry = pd.read_parquet(dataset / "timeseries" / f"{scenario.scenario_id}.parquet")
        sensors = sensor_frame(telemetry)
        expected = pd.date_range(sensors.index[0], periods=336 * 12, freq="5min")
        if not sensors.index.equals(expected):
            raise ValueError(f"Incomplete telemetry in {scenario.scenario_id}")
        mask = pd.read_parquet(dataset / "masks" / f"{scenario.scenario_id}.parquet")
        sensor_columns = list(sensors)
        if (not telemetry[["timestamp", "step"]].equals(mask[["timestamp", "step"]])
                or not np.array_equal(sensors.notna().to_numpy(), mask[sensor_columns].to_numpy(dtype=bool))):
            raise ValueError(f"Invalid telemetry mask in {scenario.scenario_id}")
        sensor_samples.append(sensors.iloc[::12].assign(scenario=scenario.scenario_id))
        final = analyze(sensors)
        final = final.assign(continuous_start=final.continuous_reference_alarm
                             & ~final.continuous_reference_alarm.shift(fill_value=False))
        pressures = sensors[[f"P_{col}" for col in nominal.columns]].set_axis(nominal.columns, axis=1)
        t0 = pressures.index[0]
        offset = t0.weekday() * 288 + t0.hour * 12 + t0.minute // 5
        recovery = recovery_predict(pressures, causal_residuals(pressures, nominal.to_numpy(dtype=np.float32), offset),
                                    allow_dropouts=True)
        threshold_slow = policy["threshold_slow"] if policy["threshold_slow"] is not None else float("inf")
        starts = extract_ensemble_alarms(
            recovery.onset_score, recovery.location_score, recovery.slow_score,
            policy["threshold_nn"], threshold_slow, w_on=policy["onset_weight"],
            consec=policy["consecutive_samples"], cooldown_days=policy["cooldown_days"],
        )
        recovery["alarm_start"] = recovery.index.isin(starts)
        recovery = recovery.reset_index(names="timestamp")
        event_truth = truth(dataset, scenario.scenario_id)

        for model, rows, alarm_col in (
            ("final_continuous", final, "continuous_start"),
            ("final_onset", final, "new_event_alarm_start"),
            ("recovery", recovery, "alarm_start"),
        ):
            if (rows[alarm_col] & ~rows.valid).any():
                raise ValueError(f"Candidate on invalid sample: {scenario.scenario_id}/{model}")
            starts = rows.loc[rows[alarm_col], "timestamp"]
            matches, remaining = match_events(starts, event_truth)
            matching_pipe = {ts: pid for pid, ts in matches.items()}
            for event in event_truth:
                alarm_time = matches.get(event["pipe"], pd.NaT)
                events.append(event | {"model": model, "matched": pd.notna(alarm_time),
                                       "alarm_time": alarm_time,
                                       "delay_h": (alarm_time - event["start"]) / pd.Timedelta(hours=1),
                                       "seen_in_prior_leak_registry": event["pipe"] in prior_pipes})
            selected = rows.loc[rows[alarm_col]].copy()
            for row in selected.itertuples(index=False):
                alarms.append({"scenario": scenario.scenario_id, "model": model,
                               "timestamp": row.timestamp, "matched_pipe": matching_pipe.get(row.timestamp, ""),
                               "quadrant": getattr(row, "suspected_region", "") if model == "final_continuous" else "",
                               "x": getattr(row, "x", np.nan), "y": getattr(row, "y", np.nan)})
            scenario_stats.append({"scenario": scenario.scenario_id, "category": scenario.category, "model": model,
                                   "valid_samples": int(rows.valid.sum()), "candidates": len(starts),
                                   "matched": len(matches), "unmatched": len(remaining)})
            logs.append(rows.assign(scenario=scenario.scenario_id, model=model, mode="shadow"))
        print(f"Replayed {scenario.scenario_id} ({scenario.category})", flush=True)

    log = pd.concat(logs, ignore_index=True)
    alarm_log, event_log, scenario_log = map(pd.DataFrame, (alarms, events, scenario_stats))
    metrics = {}
    for model in MODES:
        rows = [frame.loc[frame.model.eq(model)] for frame in (log, alarm_log, event_log, scenario_log)]
        metrics[model] = build_summary(*rows)
    sample = pd.concat(sensor_samples)
    real_pressure = pd.read_csv(DATA / "2018_SCADA_Pressures.csv", sep=";", decimal=",").iloc[::12, 1:]
    real_flow = pd.read_csv(DATA / "2018_SCADA_Flows.csv", sep=";", decimal=",").iloc[::12, 1:]
    real_level = pd.read_csv(DATA / "2018_SCADA_Levels.csv", sep=";", decimal=",").iloc[::12, 1:]
    real = pd.concat([real_pressure.add_prefix("P_"), real_flow.add_prefix("Q_"), real_level.add_prefix("L_")], axis=1)
    distribution = []
    for name in sensors.columns:
        for q in (.05, .50, .95):
            distribution.append({"sensor": name, "quantile": q,
                                 "simulated": float(sample[name].quantile(q)), "battledim_2018": float(real[name].quantile(q))})
    reference = event_log.loc[event_log.model.eq("recovery")].copy()
    report = {
        "engine": "EPANET 2.2 via WNTR", "scenarios": len(meta),
        "scenario_categories": dict(Counter(meta.category)), "hours_per_scenario": 336, "report_step_seconds": 300,
        "rejected_attempts": data_info["n_rejected_attempts"], "physical_leaks": len(reference),
        "physical_leak_types": dict(Counter(reference.leak_type)),
        "observable_leaks": int(reference.start.notna().sum()), "match_hours": 24,
        "pipes_in_prior_leak_registries": len(set(reference["pipe"]) & prior_pipes),
        "distinct_evaluation_pipes": int(reference["pipe"].nunique()), "models": metrics,
        "frozen_selection": selection["selected"] if selection else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.to_parquet(output / "shadow_log.parquet", index=False)
    alarm_log.to_csv(output / "candidate_alarms.csv", index=False)
    event_log.to_csv(output / "event_results.csv", index=False)
    scenario_log.to_csv(output / "scenario_results.csv", index=False)
    pd.DataFrame(distribution).to_csv(output / "scada_quantiles.csv", index=False)
    write_gis(output / "ltown_epanet_shadow.gpkg", network, pipes, alarm_log, event_log, reference, metrics)
    print(json.dumps(report, indent=2), flush=True)


def write_gis(path, network, pipes, alarms, events, reference, metrics):
    empty_events = pd.DataFrame(columns=["pipe", "start"])
    export_gis(path, network, pipes, [name[2:] for name in PRESSURE], empty_events,
               pd.DataFrame(columns=["suspected_region"]), {}, False)
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE recorded_events ADD COLUMN scenario TEXT")
        db.execute("ALTER TABLE recorded_events ADD COLUMN leak_type TEXT")
        db.execute("ALTER TABLE recorded_events ADD COLUMN observable INTEGER")
        for model in metrics:
            db.execute(f"ALTER TABLE recorded_events ADD COLUMN {model} INTEGER")
        detected = {(r.scenario, r.pipe, r.model): int(r.matched) for r in events.itertuples(index=False)}
        db.executemany(
            "INSERT INTO recorded_events (geom,pipe_id,onset,detected,scenario,leak_type,observable,final_continuous,final_onset,recovery) VALUES (?,?,?,?,?,?,?,?,?,?)",
            [(geometry([pipes[r.pipe]]), r.pipe, r.physical_start.isoformat(), None, r.scenario, r.leak_type,
              int(pd.notna(r.start)), *(detected[(r.scenario, r.pipe, model)] for model in MODES))
             for r in reference.itertuples(index=False)],
        )
        db.execute("UPDATE gpkg_contents SET identifier='synthetic_leak_events' WHERE table_name='recorded_events'")
        db.execute("UPDATE pipes SET final_quadrant_candidates=NULL")
        for layer in ("recovery_candidates", "final_shadow_quadrants"):
            db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES (?,'features',?,-1)",
                       (layer, layer))
            db.execute("INSERT INTO gpkg_geometry_columns VALUES (?,'geom','POINT',-1,0,0)", (layer,))
        db.execute("CREATE TABLE recovery_candidates (fid INTEGER PRIMARY KEY, geom POINT, scenario TEXT, timestamp TEXT, matched_pipe TEXT)")
        db.executemany("INSERT INTO recovery_candidates (geom,scenario,timestamp,matched_pipe) VALUES (?,?,?,?)",
                       [(geometry([(r.x, r.y)]), r.scenario, r.timestamp.isoformat(), r.matched_pipe)
                        for r in alarms.loc[alarms.model.eq("recovery")].itertuples(index=False)])
        db.execute("CREATE TABLE final_shadow_quadrants (fid INTEGER PRIMARY KEY, geom POINT, scenario TEXT, timestamp TEXT, quadrant TEXT, matched_pipe TEXT)")
        mid = np.median(list(pipes.values()), axis=0)
        groups = {zone: [] for zone in ("NE","NW","SE","SW")}
        for x,y in pipes.values():
            groups[("N" if y >= mid[1] else "S") + ("E" if x >= mid[0] else "W")].append((x,y))
        centers = {zone: tuple(np.mean(points, axis=0)) for zone, points in groups.items()}
        db.executemany("INSERT INTO final_shadow_quadrants (geom,scenario,timestamp,quadrant,matched_pipe) VALUES (?,?,?,?,?)",
                       [(geometry([centers[r.quadrant]]), r.scenario, r.timestamp.isoformat(), r.quadrant, r.matched_pipe)
                        for r in alarms.loc[alarms.model.eq("final_continuous")].itertuples(index=False) if r.quadrant in centers])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--selection", type=Path, help="Frozen development selection for a pipe-disjoint test.")
    args = parser.parse_args()
    run(args.dataset, args.recovery_root, args.output, args.selection)

