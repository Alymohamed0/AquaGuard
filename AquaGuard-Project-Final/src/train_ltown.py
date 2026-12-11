"""Compare the two supplied L-TOWN corpora, plus pooled training, on one frozen split."""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ltown_features import (
    DATA, HOUR, MIN_RATE, OUTPUT, RATE, ROOT, SENSORS, alarm_states,
    features, predict, read_battledim, sensor_frame,
)

SOURCES = {
    "project": ROOT / "augmentation/outputs/realistic_v2",
    "external": ROOT / "augmentation/outputs/realistic_v2_external",
}
SEED = 73265


def corpus_manifest():
    rows = []
    for label, path in SOURCES.items():
        metadata = pd.read_csv(path / "scenario_metadata.csv")
        assert metadata.scenario_id.is_unique
        metadata["source"] = label
        rows.append(metadata[["source", "scenario_id", "master_seed", "noise_seed", "reference_start"]])
    manifest = pd.concat(rows, ignore_index=True)
    manifest["group"] = manifest.master_seed.astype(str) + "/" + manifest.scenario_id
    groups = np.random.default_rng(SEED).permutation(sorted(manifest.group.unique()))
    # Fixed 65% training, 17% validation, 18% testing on simulation ancestry.
    assigned = {name: split for i, name in enumerate(groups)
                for split in [("train" if i < 195 else "validation" if i < 246 else "test")]}
    manifest["split"] = manifest.group.map(assigned)
    if manifest.groupby("noise_seed").split.nunique().max() > 1:
        raise ValueError("A shared noise seed crosses splits; group those scenarios before fitting.")
    return manifest


def pipe_regions():
    geometry = json.loads((ROOT / "outputs/network_geometry.json").read_text(encoding="utf-8"))
    pipes = pd.DataFrame(geometry["pipes"])
    xm, ym = pipes[["xm", "ym"]].median()
    return {r.id: ("N" if r.ym >= ym else "S") + ("E" if r.xm >= xm else "W") for r in pipes.itertuples()}


def hour_rate(rate):
    return rate.resample(HOUR, closed="left", label="right").last()


def load_data(manifest):
    parts = []
    regions = pipe_regions()
    for i, row in enumerate(manifest.itertuples(index=False)):
        root = SOURCES[row.source]
        filename = f"{row.scenario_id}.parquet"
        raw = pd.read_parquet(root / "timeseries" / filename, columns=["timestamp", "step", RATE, *SENSORS])
        mask = pd.read_parquet(root / "masks" / filename, columns=["timestamp", "step", *SENSORS])
        if not raw[["timestamp", "step"]].equals(mask[["timestamp", "step"]]):
            raise ValueError(f"Misaligned mask for {row.source}/{row.scenario_id}")
        raw.loc[:, list(SENSORS)] = raw.loc[:, list(SENSORS)].where(mask.loc[:, list(SENSORS)])
        sensors = sensor_frame(raw)
        index, X, valid = features(sensors)
        y = hour_rate(raw.set_index(sensors.index)[RATE]).reindex(index).to_numpy(dtype="float32")
        labels_path = root / "leak_labels" / filename
        areas = np.full(len(index), "", dtype="U2")
        if labels_path.is_file():
            leaks = pd.read_parquet(labels_path, columns=["timestamp", "step", "leak_rate_m3h", "leak_pipe_id"])
            leaks = leaks[(leaks.step % 12 == 11) & (leaks.leak_rate_m3h >= MIN_RATE)]
            if not leaks.empty:
                top = leaks.loc[leaks.groupby("step").leak_rate_m3h.idxmax()]
                area = pd.Series(top.leak_pipe_id.map(regions).to_numpy(),
                                 index=pd.DatetimeIndex(top.timestamp).floor("h") + pd.Timedelta(hours=1))
                areas = area.reindex(index).fillna("").to_numpy(dtype="U2")
        parts.append((X, y, valid, areas))
        if (i + 1) % 100 == 0:
            print(f"Loaded {i + 1}/{len(manifest)} scenarios", flush=True)
    return parts


def candidates(family):
    if family == "linear":
        return (make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=0.2, solver="liblinear", max_iter=300)),
                make_pipeline(SimpleImputer(), StandardScaler(), Ridge(alpha=20)))
    return (HistGradientBoostingClassifier(max_iter=65, max_leaf_nodes=15, min_samples_leaf=90, random_state=SEED),
            HistGradientBoostingRegressor(max_iter=65, max_leaf_nodes=15, min_samples_leaf=90, random_state=SEED))


def arrays(parts, rows, stride=1):
    X, y, area = [], [], []
    for i in rows:
        a, b, valid, z = parts[i]
        take = np.flatnonzero(valid)[::stride]
        X.append(a[take])
        y.append(b[take])
        area.append(z[take])
    return np.concatenate(X), np.concatenate(y), np.concatenate(area)


def resolve_scores(parts, rows, detector, rate_model):
    pieces = []
    for i in rows:
        X, y, ok, _ = parts[i]
        scores = np.full(len(y), np.nan)
        estimates = scores.copy()
        if ok.any():
            scores[ok] = detector.predict_proba(X[ok])[:, 1]
            estimates[ok] = rate_model.predict(X[ok]).clip(0)
        pieces.append((y, ok, scores, estimates))
    return pieces


def metrics(pieces, threshold):
    truth, pred, probs, errors = [], [], [], []
    missed = hits = false = hours = 0
    for y, valid, p, q in pieces:
        active = y >= MIN_RATE
        alarm = alarm_states(p, valid, threshold)
        starts = np.flatnonzero(alarm & ~np.r_[False, alarm[:-1]])
        onsets = np.flatnonzero(active & ~np.r_[False, active[:-1]])
        for onset in onsets:
            stop = np.flatnonzero(~active[onset:])
            end = onset + (stop[0] if len(stop) else len(y) - onset)
            # Credit a new alarm raised during the detectable episode, within 24 hours.
            hit = ((starts >= onset) & (starts < end) & (starts <= onset + 24)).any()
            hits += int(hit)
            missed += int(not hit)
        false += int((~active[starts]).sum())
        hours += len(y)
        truth.extend(active[valid]); pred.extend(alarm[valid]); probs.extend(p[valid])
        errors.extend(np.abs(q[valid] - y[valid]))
    has_both_classes = any(truth) and not all(truth)
    return {
        "hourly_f1": float(f1_score(truth, pred, zero_division=0)) if has_both_classes else None,
        "average_precision": float(average_precision_score(truth, probs)) if has_both_classes else None,
        "scored_negative_hours": len(truth) - int(sum(truth)),
        "flow_mae_m3h": float(np.mean(errors)),
        "episode_hits_24h": hits, "episode_count": hits + missed, "false_alarm_starts": false,
        "valid_hour_fraction": len(truth) / hours,
        "false_starts_per_30_days": 720 * false / hours,
    }


def run(output, stride):
    if stride < 1:
        raise ValueError("Training stride must be positive.")
    manifest = corpus_manifest()
    parts = load_data(manifest)
    val = manifest.index[manifest.split == "validation"]
    test = manifest.index[manifest.split == "test"]
    rounds = []
    for source in ("project", "external", "pooled"):
        rows = manifest.index[(manifest.split == "train") & (True if source == "pooled" else manifest.source == source)]
        X, y, _ = arrays(parts, rows, stride)
        for family in ("linear", "boosted"):
            detector, rate = candidates(family)
            print(f"Fitting {source}/{family} on {len(X)} rows", flush=True)
            detector.fit(X, y >= MIN_RATE)
            rate.fit(X, y)
            pieces = resolve_scores(parts, val, detector, rate)
            choices = [(t, metrics(pieces, t)) for t in (0.30, 0.45, 0.60, 0.75, 0.90)]
            def rank(pair):
                m = pair[1]
                episode_recall = m["episode_hits_24h"] / max(m["episode_count"], 1)
                return (m["hourly_f1"] + 0.4 * episode_recall
                        - 0.10 * m["false_starts_per_30_days"] - 0.01 * m["flow_mae_m3h"])
            threshold, validation = max(choices, key=rank)
            rounds.append(({"source": source, "family": family, "train_scenarios": len(rows),
                            "threshold": threshold, "validation": validation,
                            "validation_selection_score": rank((threshold, validation))},
                           {"detector": detector, "rate": rate, "threshold": threshold}, rows))
    entry, model, winner_rows = max(rounds, key=lambda row: row[0]["validation_selection_score"])
    print(f"Frozen pick: {entry['source']}/{entry['family']}", flush=True)
    for result, competitor, _ in rounds:
        result["test"] = {label: metrics(resolve_scores(parts, test[manifest.loc[test].source.eq(label)],
                                                       competitor["detector"], competitor["rate"]), competitor["threshold"])
                          for label in SOURCES}
    X, _, z = arrays(parts, winner_rows, stride)
    model["locator"] = ExtraTreesClassifier(n_estimators=72, max_depth=14, min_samples_leaf=20,
                                            class_weight="balanced", n_jobs=3, random_state=SEED)
    model["locator"].fit(X[z != ""], z[z != ""])
    localization = {}
    for split, rows in (("validation", val), ("test", test)):
        X, _, z = arrays(parts, rows)
        known = z != ""
        guessed = model["locator"].predict(X[known])
        detected = model["detector"].predict_proba(X[known])[:, 1] >= model["threshold"]
        localization[split] = {
            "hours_with_labeled_dominant_region": int(known.sum()),
            "region_balanced_accuracy": float(balanced_accuracy_score(z[known], guessed)),
            "region_accuracy": float((guessed == z[known]).mean()),
            "score_above_threshold_and_region_correct_fraction": float((detected & (guessed == z[known])).mean()),
        }
    result = predict(model, read_battledim(2019))
    recorded = pd.read_csv(DATA / "2019_Leakages.csv", sep=";", decimal=",", index_col="Timestamp", parse_dates=True)
    y = hour_rate(recorded.sum(axis=1))
    result["benchmark_true_total_m3h"] = y.reindex(pd.DatetimeIndex(result.timestamp)).to_numpy()
    legacy = metrics([(result.benchmark_true_total_m3h.to_numpy(), result.valid.to_numpy(),
                       result.leak_score.to_numpy(), result.estimated_total_m3h.to_numpy())], model["threshold"])
    labels = pd.read_csv(DATA / "leakages_info.yalm", header=None, skipinitialspace=True,
                         names=["pipe", "onset", "end", "diameter", "type", "peak"])
    known_events = labels[pd.to_datetime(labels.onset).dt.year == 2019]
    alarm_times = list(result.timestamp[result.alarm & ~result.alarm.shift(fill_value=False)])
    unmatched = set(alarm_times)
    event_hits = 0
    for event in known_events.sort_values("onset").itertuples():
        start, end = pd.Timestamp(event.onset), pd.Timestamp(event.end)
        matching = [a for a in unmatched if start <= a <= min(end, start + pd.Timedelta(hours=24))]
        if matching:
            unmatched.remove(min(matching))
            event_hits += 1
    legacy["listed_2019_events_hit_24h"] = event_hits
    legacy["listed_2019_events"] = len(known_events)
    legacy["alarm_starts_unmatched_to_24h_listed_events"] = len(unmatched)
    if not legacy["scored_negative_hours"]:
        legacy["aggregate_detection_caveat"] = (
            "No scored hours below the aggregate 1.5 m3/h threshold. Aggregate F1 and AP are undefined for this report."
        )
    model["provenance"] = {**{k: entry[k] for k in ("source", "family", "threshold")},
                           "network": "L-TOWN", "units": "m3/h", "mode": "shadow", "regions": pipe_regions()}
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output / "ltown_shadow.joblib", compress=3)
    manifest.to_csv(output / "joint_split_manifest.csv", index=False)
    result.to_csv(output / "battledim2019_shadow_replay.csv", index=False)
    report = {"selected_on_validation": model["provenance"] | {"regions": "quadrants of pipe midpoints"},
              "split_counts": manifest.groupby(["source", "split"]).size().unstack().to_dict("index"),
              "seed": SEED, "training_stride_h": stride, "comparison": [row[0] for row in rounds],
              "dominant_region_evaluation": localization,
              "battledim2019_historical_benchmark": legacy}
    (output / "ltown_report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({"selected": report["selected_on_validation"], "benchmark": legacy, "localization": localization}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=type(OUTPUT), default=OUTPUT)
    parser.add_argument("--training-stride", type=int, default=3)
    args = parser.parse_args()
    run(args.output, args.training_stride)
