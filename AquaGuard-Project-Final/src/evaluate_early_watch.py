"""Measure preview lead over confirmed alerts using the final archived simulations."""

import json

import numpy as np
import pandas as pd

from maquette_twin import MaquetteTwin
from prototype_inference import MODEL_DIR, WATCH_POLICY, analyze_recording, load_model


def main():
    truth = pd.read_csv(MODEL_DIR / "final_predictions.csv")
    twin, bundle = MaquetteTwin(), load_model()
    report = {"fixed_watch_rule": WATCH_POLICY, "reference": "simulated onset; compare preliminary watch with confirmed alert", "cases": {}}
    for regime in ("drift", "interruption"):
        flow = pd.read_parquet(MODEL_DIR / f"{regime}_flow.parquet").groupby("run")
        baseline = pd.read_parquet(MODEL_DIR / f"{regime}_commissioning.parquet").groupby("run")
        success, matched, false = [], 0, 0
        for key in flow.groups:
            prediction = analyze_recording(flow.get_group(key), baseline.get_group(key), twin, *bundle)
            expected = truth[truth.run.eq(key)]
            assert prediction.alarm_start.tolist() == expected.alarm_start.tolist()
            for zone, rows in prediction.groupby("zone"):
                labels = expected[expected.zone.eq(zone)].true_lpm.to_numpy() > 0
                start = rows.watch.to_numpy() & ~rows.watch.shift(fill_value=False).to_numpy()
                false += int((start & ~labels).sum())
                alarms = rows.time_s[rows.alarm_start & labels]
                if not alarms.empty:
                    matched += 1
                    exposure = rows.time_s[rows.watch & labels & (rows.time_s < alarms.iloc[0])]
                    if not exposure.empty:
                        success.append(float(alarms.iloc[0] - exposure.iloc[0]))
        report["cases"][regime] = {"confirmed_events": matched, "confirmed_events_with_preceding_watch": len(success),
                                   "median_watch_lead_s": float(np.median(success)) if success else None,
                                   "watch_starts_outside_active_leaks": false}
    (MODEL_DIR / "watch_evaluation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
