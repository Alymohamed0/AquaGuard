"""Replay telemetry into advisory-only CSV logs, with no live control or notifications."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ltown_features import OUTPUT, predict, read_battledim, sensor_frame
from field_monitor import field_alarm, fit_commissioning, prepare
from maquette_monitor import analyze, capture_to_flow, commission, read_settings
from maquette_twin import MaquetteTwin
from train_prototype import shadow_predict


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def prototype(model, args):
    if args.telemetry is None or args.commission is None:
        raise ValueError("Prototype replay requires --telemetry and a separate --commission CSV.")
    if args.telemetry.resolve() == args.commission.resolve() or file_hash(args.telemetry) == file_hash(args.commission):
        raise ValueError("Use an independent confirmed no-leak commissioning file.")
    twin = MaquetteTwin()
    raw, baseline = pd.read_csv(args.telemetry), pd.read_csv(args.commission)
    if args.pulse_factors:
        factors = json.loads(args.pulse_factors.read_text(encoding="utf-8"))
        raw, baseline = (capture_to_flow(frame, twin, factors) for frame in (raw, baseline))
    result = shadow_predict(raw, baseline, twin, model)
    reference = analyze(raw, twin, commission(baseline, twin), read_settings())
    result = result.merge(reference[["time_s", "zone", "alarm", "estimated_lpm"]].rename(
        columns={"alarm": "baseline_alarm", "estimated_lpm": "baseline_estimated_lpm"}),
        on=["time_s", "zone"], validate="one_to_one")
    if args.field_review:
        policy_path = OUTPUT / "field_review" / "field_policy.json"
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        field = prepare(raw, twin, fit_commissioning(baseline, twin))
        field["alarm"] = field_alarm(field, policy["threshold"], policy["persist"])
        field = field.drop(columns="group").rename(columns={
            "valid": "field_valid", "score": "field_score_lpm", "alarm": "field_alarm",
            "estimated_lpm": "field_estimated_lpm",
        })
        result = result.merge(field, on=["time_s", "zone"], validate="one_to_one")
        result["field_policy_sha256"] = file_hash(policy_path)
    return result


def main(args):
    model_path = OUTPUT / f"{args.network}_shadow.joblib"
    model = joblib.load(model_path)
    if args.network == "prototype":
        if args.benchmark_2019:
            raise ValueError("The 2019 benchmark uses the L-TOWN sensor layout only.")
        result = prototype(model, args)
    else:
        if args.commission or args.pulse_factors or args.field_review:
            raise ValueError("Commissioning, pulse factors, and field comparison are specific to the prototype.")
        if args.benchmark_2019 == (args.telemetry is not None):
            raise ValueError("Supply either --telemetry or --benchmark-2019.")
        values = read_battledim(2019) if args.benchmark_2019 else sensor_frame(pd.read_csv(args.telemetry))
        result = predict(model, values)
    result["network"] = args.network
    result["mode"] = "shadow"
    result["status"] = np.select([~result.valid, result.alarm], ["insufficient_data", "candidate_alarm"], default="normal")
    result["model_sha256"] = file_hash(model_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False, mode="x")
    print(f"{len(result)} shadow rows saved to {args.output}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", choices=["prototype", "ltown"], required=True)
    parser.add_argument("--telemetry", type=Path)
    parser.add_argument("--commission", type=Path)
    parser.add_argument("--pulse-factors", type=Path)
    parser.add_argument("--benchmark-2019", action="store_true")
    parser.add_argument("--field-review", action="store_true", help="Add flow-aware prototype results beside existing detectors.")
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
