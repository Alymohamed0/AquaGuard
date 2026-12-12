"""Select a prototype flow estimator against independent simulated, measurable withdrawals."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from evaluate_field import STUDY
from maquette_twin import MaquetteTwin
from research_shadow import features
from train_research_shadow import scenarios

OUT = STUDY.parent / "final_rate"
RATE_TEST = (0, .044, .078, .129, .184, .318, .51)


def estimates(arrays, bundle):
    frame, x, _, valid = arrays
    result = frame.estimated_lpm.to_numpy().copy()
    if bundle["family"] == "tree_blend":
        result[valid] = .55 * result[valid] + .45 * bundle["tree"].predict(x[valid]).clip(0)
    elif bundle["family"] == "robust_mean":
        change = frame.mean_15s - frame.mean_60s
        result[valid] = np.maximum(.7 * frame.mean_15s[valid] + .3 * frame.mean_60s[valid] + .25 * change[valid], 0)
    return result


def measured(sessions, bundle):
    errors, inactive, n = [], [], 0
    for session in sessions:
        prediction = estimates(session["arrays"], bundle)
        truth = session["frame"].true_lpm.to_numpy()
        usable = np.isfinite(prediction)
        active = truth > 0
        n += int(active.sum())
        errors.extend((prediction - truth)[usable & active])
        inactive.extend(prediction[usable & ~active])
    return {"active_mae_lpm": float(np.mean(np.abs(errors))), "active_signed_bias_lpm": float(np.mean(errors)),
            "estimated_false_loss_p95_lpm": float(np.percentile(inactive, 95)),
            "valid_active_samples": len(errors), "all_active_samples": n}


def train():
    historic = pd.read_csv(STUDY / "test_predictions.csv")
    historic = historic[historic.method.eq("flow_aware")]
    sensor_inputs = {k: pd.read_parquet(STUDY / f"{k}.parquet").groupby("run") for k in ("flow", "commissioning")}
    twin = MaquetteTwin()
    stack, targets = [], []
    for run, y in historic.groupby("run"):
        frame, x, _, ok = features(sensor_inputs["flow"].get_group(run), sensor_inputs["commissioning"].get_group(run), twin)
        assert frame[["time_s", "zone"]].reset_index(drop=True).equals(y[["time_s", "zone"]].reset_index(drop=True))
        stack.append(x[ok])
        targets.append(y.true_lpm.to_numpy()[ok])
    y = np.concatenate(targets)
    model = HistGradientBoostingRegressor(loss="absolute_error", max_iter=80, min_samples_leaf=80,
                                          max_leaf_nodes=11, l2_regularization=1, random_state=16664)
    model.fit(np.concatenate(stack), y, sample_weight=np.where(y > 0, 2, 1))
    return model


def run(output):
    candidate_models = [{"family": "hydraulic_ema"}, {"family": "robust_mean"},
                        {"family": "tree_blend", "tree": train()}]
    validation = list(scenarios("validation", (0, .062, .11, .17, .23, .37, .56), 742708, "spikes"))
    comparisons = [(m, measured(validation, m)) for m in candidate_models]
    def utility(row):
        return row[1]["active_mae_lpm"] + .35 * row[1]["estimated_false_loss_p95_lpm"]
    winner, _ = min(comparisons, key=utility)
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "estimator.joblib"
    joblib.dump(winner, artifact, compress=3)
    locked = {"family": winner["family"], "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
              "selected_on": "validation", "selection_metric": "active MAE + 0.35 * inactive P95"}
    (output / "frozen_estimator.json").write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    print("Frozen rate selection", locked, flush=True)
    test = list(scenarios("rate_test", RATE_TEST, 910381, "drift"))
    replayable = joblib.load(artifact)
    score = measured(test, replayable)
    references = {m["family"]: measured(test, m) for m in candidate_models}
    predictions = [s["frame"].assign(run=s["run"], estimated_lpm=estimates(s["arrays"], replayable))
                   for s in test]
    pd.concat(predictions, ignore_index=True).to_csv(output / "locked_rate_predictions.csv", index=False)
    report = {"selection": locked, "runs": len(test),
              "validation": {m["family"]: row for m, row in comparisons}, "test": references, "selected_test": score}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
