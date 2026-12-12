"""Replay a package's frozen detector with a new output directory."""
import argparse
import json
from pathlib import Path
import shutil

import joblib
import pandas as pd

from map_results import export
from shadow import evaluate, features, summarize_controls
from verify import test_stress

ROOT = Path(__file__).resolve().parents[1]


def run(data, network_dir, frozen, output, stress=False):
    output.mkdir(parents=True, exist_ok=False)
    policy = json.loads((frozen / "frozen_policy.json").read_bytes())
    telemetry = pd.read_parquet(data / "telemetry.parquet")
    telemetry = telemetry.loc[telemetry.split.eq("test")]
    if stress:
        telemetry = test_stress(telemetry)
    events = pd.read_csv(data / "leaks.csv")
    events = events.loc[events.split.eq("test")]
    specs = [json.loads(line) for line in (data / "scenarios.jsonl").read_text().splitlines()]
    specs = [spec for spec in specs if spec["split"] == "test"]
    x = pd.concat([features(rows) for _, rows in telemetry.groupby("scenario", sort=True)], ignore_index=True)
    if policy["name"] == "Recovery":
        bundle = joblib.load(frozen / "detector.joblib")
        x["ml_score"] = bundle["model"].predict_proba(x[bundle["features"]])[:, 1]
    params = [policy[key] for key in ("threshold", "persistence_5min_samples", "release_5min_samples")]
    summary, alarms, matches = evaluate(x, events, policy["score"], params, details=True)
    summary["mode"] = "advisory_shadow"
    summary["stress"] = stress
    summary["controls"] = summarize_controls(alarms, specs)
    summary["physical_events"] = len(events)
    summary["scenarios"] = len(specs)
    report = (output / "evaluation.json")
    report.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    shutil.copy2(frozen / "frozen_policy.json", output / "frozen_policy.json")
    matched = {(scenario, pipe) for scenario, pipe, _ in matches}
    events = events.assign(detected=[(row.scenario, row.pipe) in matched for row in events.itertuples(index=False)])
    events.to_csv(output / "event_results.csv", index=False)
    alarms.assign(mode="advisory_shadow").to_csv(output / "alarm_candidates.csv", index=False)
    x[["scenario", "zone", "step", "valid", policy["score"]]].rename(columns={policy["score"]: "score"}).assign(
        mode="advisory_shadow").to_parquet(output / "shadow_log.parquet", index=False, compression="zstd")
    export(network_dir, output)
    print(policy["name"], json.dumps(summary), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--network", type=Path, default=ROOT / "network")
    parser.add_argument("--frozen", type=Path, default=ROOT / "models")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    run(args.data, args.network, args.frozen, args.output, args.stress)

