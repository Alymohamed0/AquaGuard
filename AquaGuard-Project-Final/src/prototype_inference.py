"""Analyze one prototype recording with the integrated GIS leak and loss pipeline."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ltown_features import OUTPUT
from maquette_monitor import capture_to_flow
from maquette_twin import MaquetteTwin
from research_shadow import alarm_states, features, scores

MODEL_DIR = OUTPUT / "final_prototype"
WATCH_POLICY = {"threshold": .60, "persist": 2, "release": 2, "gap_hold": 0}


def load_model(folder=MODEL_DIR):
    path = folder / "monitor.joblib"
    metadata = json.loads((folder / "frozen_policy.json").read_text(encoding="utf-8"))
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    if fingerprint != metadata["model_sha256"]:
        raise ValueError("Prototype model checksum differs from the locked evaluation.")
    return joblib.load(path), fingerprint


def analyze_recording(capture, calibration, twin, model, fingerprint):
    frame, x, history, available = features(capture, calibration, twin)
    p = scores(model, frame, x, history, available)
    alarm, starts = alarm_states(frame, p, **model["policy"])
    watch, _ = alarm_states(frame, p, **WATCH_POLICY)
    loss_rate = frame.estimated_lpm.where(available)
    result = frame[["time_s", "zone", "outside_commissioning_range", "calibration_mode"]].assign(
        valid=available, alarm=alarm, alarm_start=starts, watch=watch & ~alarm & available,
        estimated_lpm=loss_rate, loss_pct_of_inlet=100 * loss_rate / frame.inlet_lpm,
        evidence_score=p, model_sha256=fingerprint,
    )
    return result


def main(args):
    if args.telemetry.resolve() == args.commission.resolve():
        raise ValueError("Provide a separate verified no-leak calibration recording.")
    twin = MaquetteTwin()
    recording, calibration = pd.read_csv(args.telemetry), pd.read_csv(args.commission)
    if args.pulse_factors:
        factors = json.loads(args.pulse_factors.read_text(encoding="utf-8"))
        recording, calibration = (capture_to_flow(frame, twin, factors) for frame in (recording, calibration))
    output = analyze_recording(recording, calibration, twin, *load_model())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False, mode="x")
    print(f"Analyzed {len(output)} zone samples; {int(output.alarm_start.sum())} new alerts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--telemetry", type=Path, required=True)
    parser.add_argument("--commission", type=Path, required=True)
    parser.add_argument("--pulse-factors", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
