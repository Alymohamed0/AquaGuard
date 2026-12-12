"""Lock a hybrid confirmation policy and compare it against the current field reference."""

from itertools import product
from pathlib import Path
import argparse
import hashlib
import json

import joblib
import pandas as pd

from evaluate_field import STUDY
from research_shadow import support_score
from train_research_shadow import OUT, VAL, evaluated, field_reference, rank, scenarios, score_cache, stats_diff, summary

FINAL = STUDY.parent / "final_prototype"
FINAL_TEST = {
    "drift": (263320, (0, .052, .092, .144, .214, .345, .49)),
    "interruption": (192013, (0, .068, .118, .152, .247, .37, .61)),
}


def validate(items, raw, base, reference):
    policies = []
    for prob, residual, persist in product((.30, .44, .53, .61), (.073, .09, .107, .124), (3, 4, 5)):
        policy = base["policy"] | {"persist": persist}
        support = {"probability": prob, "residual": residual}
        cache = [(run, support_score(run["arrays"][0], p, policy["threshold"], **support)) for run, p in raw]
        val = summary(evaluated(cache, policy)[0])
        policies.append((rank(val, reference), policy, support, val))
    return max(policies, key=lambda row: row[0])


def run(output):
    frozen = joblib.load(OUT / "model.joblib")
    old = json.loads((STUDY / "field_policy.json").read_text(encoding="utf-8"))
    items = list(scenarios("validation", VAL, 16429, "spikes"))
    reference = summary(field_reference(items, old))
    raw = score_cache(items, frozen)
    rating, policy, support, val = validate(items, raw, frozen, reference)
    model = frozen | {"policy": policy, "support": support}
    output.mkdir(parents=True, exist_ok=True)
    artifact = output / "monitor.joblib"
    joblib.dump(model, artifact, compress=3)
    locked = {"model_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(), "selected_on": "validation",
              "policy": policy, "hydraulic_support": support, "validation_pass": rating[0]}
    (output / "frozen_policy.json").write_text(json.dumps(locked, indent=2) + "\n", encoding="utf-8")
    print("Locked hybrid before final test generation:", locked, flush=True)
    model = joblib.load(artifact)
    all_tests, all_predictions = {}, []
    for regime, (seed, grid) in FINAL_TEST.items():
        cases = list(scenarios(regime, grid, seed, regime))
        reference_results = field_reference(cases, old)
        confirmed, predicted = evaluated(score_cache(cases, model), policy, log=True)
        neural, _ = evaluated(score_cache(cases, frozen), frozen["policy"])
        baseline = summary(reference_results)
        result = summary(confirmed)
        all_tests[regime] = {"current": baseline, "locked_hybrid": result, "neural_only": summary(neural),
                             "same_detection_fewer_false_with_delay_limit": rank(result, baseline)[0],
                             "paired_intervals": stats_diff(confirmed, reference_results)}
        all_predictions.extend(predicted)
        for key in ("flow", "commissioning"):
            pd.concat([c[key].assign(run=c["run"]) for c in cases], ignore_index=True).to_parquet(
                output / f"{regime}_{key}.parquet", index=False)
        print(regime, "field", baseline["hits"], baseline["false_alarm_starts"],
              "final", result["hits"], result["false_alarm_starts"], "neural",
              all_tests[regime]["neural_only"]["hits"], all_tests[regime]["neural_only"]["false_alarm_starts"], flush=True)
    pd.concat(all_predictions, ignore_index=True).to_csv(output / "final_predictions.csv", index=False)
    report = {"locked": locked, "validation": {"field": reference, "hybrid": val},
              "both_tests_passed": all(v["same_detection_fewer_false_with_delay_limit"] for v in all_tests.values()),
              "test_plan": FINAL_TEST, "tests": all_tests}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FINAL)
    run(parser.parse_args().output)
