"""Train physics, boosted and temporal neural candidates, then open two locked tests."""

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from evaluate_field import STUDY, sessions
from field_monitor import field_alarm
from maquette_twin import MaquetteTwin
from research_shadow import CHANNELS, alarm_states, features, forward_numpy, scores
from train_prototype import metrics, shadow_predict

OUT = STUDY.parent / "research_shadow"
SEED = 11051
TRAIN = (0, .047, .095, .135, .205, .33, .51)
VAL = (0, .055, .104, .165, .25, .38, .59)
TEST_PLAN = {
    "drift": (770041, (0, .045, .085, .125, .195, .31, .48)),
    "interruption": (891031, (0, .06, .113, .151, .225, .35, .55)),
}


def scenarios(split, rates, seed, disturbance):
    twin = MaquetteTwin()
    for obj in sessions(twin, {split: rates}, seed, disturbance_profile=disturbance):
        obj["arrays"] = features(obj["flow"], obj["commissioning"], twin)
        yield obj


def train_cnn(windows, y):
    import torch
    from torch import nn

    class TemporalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(len(CHANNELS), 12, 5)
            self.conv2 = nn.Conv1d(12, 12, 3)
            self.output = nn.Linear(24, 1)

        def forward(self, x):
            x = self.conv2(self.conv1(x).relu()).relu()
            return self.output(torch.cat([x[:, :, -1], x.mean(dim=2)], dim=1)).squeeze(-1)

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    model = TemporalNet()
    scaler = {"mean": windows.mean(axis=(0, 2)), "std": windows.std(axis=(0, 2)).clip(.025)}
    X = torch.from_numpy((windows - scaler["mean"][None, :, None]) / scaler["std"][None, :, None])
    targets = torch.from_numpy(y.astype("float32"))
    optim = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.003)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.0))
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, targets), batch_size=320,
                                         shuffle=True, generator=torch.Generator().manual_seed(SEED))
    for epoch in range(12):
        running = 0.0
        for data, labels in loader:
            optim.zero_grad()
            error = loss(model(data), labels)
            error.backward()
            optim.step()
            running += float(error.detach())
        if epoch in (0, 5, 11):
            print(f"CNN epoch {epoch + 1}/12 training loss {running / len(loader):.4f}", flush=True)
    params = {k: v.detach().cpu().numpy().copy() for k, v in model.state_dict().items()}
    with torch.no_grad():
        expected = torch.sigmoid(model(X[:300])).numpy()
    np.testing.assert_allclose(forward_numpy(windows[:300], params, scaler), expected, atol=1e-5, rtol=1e-5)
    return params, scaler


def train():
    inputs, histories, labels = [], [], []
    for tag, seed, disturbance in (("base", 72831, None), ("spikes", 87156, "spikes"),
                                    ("mix", 91625, "drift"), ("gaps", 16377, "interruption")):
        print("Training simulation group", tag, flush=True)
        for run in scenarios("train_" + tag, TRAIN, seed, disturbance):
            _, X, W, valid = run["arrays"]
            idx = np.flatnonzero(valid)[::2]
            inputs.append(X[idx])
            histories.append(W[idx])
            labels.append(run["frame"].true_lpm.iloc[idx].to_numpy() >= .035)
    X, y = np.concatenate(inputs), np.concatenate(labels)
    tree = HistGradientBoostingClassifier(max_iter=92, max_leaf_nodes=14, min_samples_leaf=75,
                                          l2_regularization=1.0, random_state=SEED)
    tree.fit(X, y, sample_weight=np.where(y, 2., 1.))
    cnn, scaler = train_cnn(np.concatenate(histories), y)
    return {"tree": tree, "cnn": cnn, "scaler": scaler, "training_rows": len(y)}


def score_cache(items, model):
    return [(run, scores(model, *run["arrays"])) for run in items]


def evaluated(cache, policy, log=False):
    results = []
    notes = []
    for run, score in cache:
        frame = run["arrays"][0]
        active, starts = alarm_states(frame, score, **policy)
        results.append((run, starts, frame.estimated_lpm.to_numpy()))
        if log:
            notes.append(run["frame"].assign(run=run["run"], alarm=active, alarm_start=starts,
                                              valid=np.isfinite(score), estimated_lpm=frame.estimated_lpm))
    return results, notes


def summary(results):
    measured = metrics(results)
    no_leak = [(item, alarm) for item, alarm, _ in results if not item["frame"].true_lpm.gt(0).any()]
    return measured | {
        "no_observable_runs": len(no_leak),
        "no_observable_runs_with_alarm": sum(int(alarm.any()) for _, alarm in no_leak),
    }


def field_reference(items, locked):
    return [(run, field_alarm(run["arrays"][0], locked["threshold"], locked["persist"]),
              run["arrays"][0].estimated_lpm.to_numpy()) for run in items]


def configs(family):
    limits = (.08, .10, .12, .145, .17) if family == "physics" else (.42, .55, .66, .74, .82, .9)
    for t, p, r, g in product(limits, (2, 3, 5), (3, 6), (0, 6)):
        yield {"threshold": t, "persist": p, "release": r, "gap_hold": g}


def rank(m, ref):
    qualifies = (m["hits"] >= ref["hits"] and m["false_alarm_starts"] < ref["false_alarm_starts"]
                 and m["median_delay_s"] is not None and m["median_delay_s"] <= ref["median_delay_s"] + 10)
    return (qualifies, m["event_f1"] - .025 * m["false_alarm_starts_per_hour"] - .001 * (m["median_delay_s"] or 0))


def stats_diff(new, old):
    groups = {}
    for (run, new_alarm, new_rate), (_, old_alarm, old_rate) in zip(new, old):
        group = run["run"].rsplit("-", 1)[0]
        n, o = metrics([(run, new_alarm, new_rate)]), metrics([(run, old_alarm, old_rate)])
        groups.setdefault(group, np.zeros(2))
        groups[group] += [n["hits"] - o["hits"], o["false_alarm_starts"] - n["false_alarm_starts"]]
    a = np.stack(list(groups.values()))
    sample = np.random.default_rng(771).integers(len(a), size=(5000, len(a)))
    ci = np.percentile(a[sample].sum(axis=1), [2.5, 97.5], axis=0)
    return dict(extra_hits_95_percent=ci[:, 0].tolist(), avoided_false_starts_95_percent=ci[:, 1].tolist(),
                groups=len(a))


def run(output):
    output.mkdir(parents=True, exist_ok=True)
    models = train()
    validation = list(scenarios("validation", VAL, 16429, "spikes"))
    old = json.loads((STUDY / "field_policy.json").read_text(encoding="utf-8"))
    ref = summary(field_reference(validation, old))
    results = []
    tried = 0
    for family in ("physics", "tree", "cnn", "ensemble"):
        model = {"family": family, **models}
        cache = score_cache(validation, model)
        trials = []
        for policy in configs(family):
            tried += 1
            measured = summary(evaluated(cache, policy)[0])
            trials.append((rank(measured, ref), policy, measured))
        rating, policy, val = max(trials, key=lambda row: row[0])
        results.append((rating, family, policy, val))
        print(f"Validation {family}: {val['hits']}/{val['events']}, {val['false_alarm_starts']} false starts", flush=True)
    rating, family, policy, val = max(results, key=lambda row: row[0])
    bundle = {"family": family, "policy": policy, "training_rows": models["training_rows"]}
    for name in (("tree",) if family == "tree" else ("cnn", "scaler") if family == "cnn"
                 else ("tree", "cnn", "scaler") if family == "ensemble" else ()):
        bundle[name] = models[name]
    artifact = output / "model.joblib"
    joblib.dump(bundle, artifact, compress=3)
    fingerprint = hashlib.sha256(artifact.read_bytes()).hexdigest()
    selection = {"family": family, "policy": policy, "model_sha256": fingerprint,
                 "selected_on": "validation", "training_rows": models["training_rows"],
                 "validation_pass": rating[0]}
    (output / "frozen_selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print("Frozen before the two tests:", selection, flush=True)
    results_out, outputs = {}, []
    passed = True
    prior = joblib.load(STUDY.parent / "prototype_shadow.joblib")
    twin = MaquetteTwin()
    for stress, (seed, levels) in TEST_PLAN.items():
        items = list(scenarios(stress, levels, seed, stress))
        field = field_reference(items, old)
        preds, rows = evaluated(score_cache(items, joblib.load(artifact)), policy, log=True)
        boost = []
        for item in items:
            old_boost = shadow_predict(item["flow"], item["commissioning"], twin, prior)
            boost.append((item, old_boost.alarm.to_numpy(), old_boost.estimated_lpm.to_numpy()))
        measured, benchmark = summary(preds), summary(field)
        stability = stats_diff(preds, field)
        passed &= rank(measured, benchmark)[0]
        results_out[stress] = {"candidate": measured, "previous_field_baseline": benchmark,
                               "original_boosted": summary(boost), "paired_uncertainty": stability}
        outputs.extend(rows)
        for k in ("flow", "commissioning"):
            pd.concat([item[k].assign(run=item["run"]) for item in items], ignore_index=True).to_parquet(
                output / f"{stress}_{k}.parquet", index=False)
        print(stress, measured["hits"], benchmark["hits"], measured["false_alarm_starts"], benchmark["false_alarm_starts"], flush=True)
    pd.concat(outputs, ignore_index=True).to_csv(output / "locked_test_predictions.csv", index=False)
    report = {"selection": selection, "allowed_use": "advisory shadow only",
              "validated_on_both_simulation_challenges": bool(passed and rating[0]),
              "validation_policy_count": tried, "challenge_plan": TEST_PLAN,
              "validation": {"previous_field_baseline": ref,
                             "per_family": {name: {"policy": p, "scores": m} for _, name, p, m in results}},
              "tests": results_out}
    (output / "evaluation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    run(parser.parse_args().output)
