"""Freeze per-version alarm policies on two development sets, then evaluate a new set."""
import argparse
import hashlib
from itertools import product
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

FINAL = "final_onset"
RECOVERY = "recovery"
WINDOW_NS = 24 * 3600 * 10**9
FAMILIES = (FINAL, RECOVERY)


def load_cases(root, family):
    log = pd.read_parquet(root / "shadow_log.parquet")
    events = pd.read_csv(root / "event_results.csv", parse_dates=["start", "end"])
    events = events.loc[events.model.eq(family) & events.start.notna()]
    cases = []
    for scenario, rows in log.loc[log.model.eq(family)].groupby("scenario", sort=True):
        truth = events.loc[events.scenario.eq(scenario)].sort_values(["start", "pipe"])
        start = truth.start.to_numpy(dtype="datetime64[ns]").astype("int64")
        end = truth.end.to_numpy(dtype="datetime64[ns]").astype("int64")
        times = rows.timestamp.to_numpy(dtype="datetime64[ns]").astype("int64")
        if not len(times) or np.any(np.diff(times) <= 0):
            raise ValueError(f"Out-of-order replay for {scenario}")
        columns = ["onset_score"] if family == FINAL else ["onset_score", "location_score", "slow_score"]
        cases.append((scenario, times, rows[columns].to_numpy(), rows.valid.to_numpy(dtype=bool),
                      list(zip(truth["pipe"], start, np.minimum(end, start + WINDOW_NS)))))
    return cases


def confirm(signal, required):
    samples = np.r_[False, signal]
    cumulative = np.r_[0, np.cumsum(signal)]
    samples[1:] = False
    samples[required:] = cumulative[required:] - cumulative[:-required] == required
    return samples[1:]


def candidate_times(case, family, policy):
    _, times, scores, valid, _ = case
    if family == FINAL:
        signal = confirm(valid & (scores[:, 0] >= policy["threshold"]), policy["min_samples"])
        signal &= ~np.r_[False, signal[:-1]]
        inclusive = True
    else:
        mixed = scores[:, 0] * policy["onset_weight"] + scores[:, 1] * (1 - policy["onset_weight"])
        neural = confirm(valid & (mixed > policy["threshold"]), policy["min_samples"])
        slow = confirm(valid & (scores[:, 2] > policy["slow_threshold"]), policy["min_samples"])
        signal = neural | slow
        inclusive = False
    cooldown = int(policy["cooldown_hours"] * 3600 * 10**9)
    selected = []
    for stamp in times[signal]:
        if not selected or stamp - selected[-1] > cooldown or (inclusive and stamp - selected[-1] == cooldown):
            selected.append(int(stamp))
    return selected


def evaluate(cases, family, policy):
    totals = np.zeros(3, dtype=int)
    details = []
    for case in cases:
        scenario, _, _, _, truth = case
        candidates = candidate_times(case, family, policy)
        remaining = set(candidates)
        matches = {}
        for pipe, start, end in truth:
            eligible = [t for t in remaining if start <= t <= end]
            if eligible:
                t = min(eligible)
                remaining.remove(t)
                matches[t] = (pipe, (t - start) / (3600 * 10**9))
        totals += [len(truth), len(matches), len(remaining)]
        details.append((scenario, candidates, matches))
    return totals, details


def metrics(total):
    events, hits, false = map(int, total)
    return {"events": events, "detected": hits, "unmatched": false,
            "precision": hits / (hits + false) if hits + false else None,
            "recall": hits / events if events else None,
            "f1": 2 * hits / max(events + hits + false, 1)}


def policies(family, baseline):
    if family == FINAL:
        for threshold, confirm_count, cooldown in product((.30, .36, .45, .55), (1, 2), (16, 32, 48)):
            yield {"threshold": threshold, "min_samples": confirm_count, "cooldown_hours": cooldown}
    else:
        for threshold, slow, count, cooldown in product((.80, .85, .90), (7.5, 8.5, 10.), (6, 12, 24), (24, 72, 120)):
            yield baseline | {"threshold": threshold, "slow_threshold": slow, "min_samples": count,
                              "cooldown_hours": cooldown}


def baselines(recovery_root, final_root):
    final = json.loads((final_root / "outputs/model_comparison/ltown_onset/frozen_selection.json").read_bytes())
    recovery = json.loads((recovery_root / "outputs/ltown_shadow_comparison/policy.json").read_bytes())
    return {FINAL: {"threshold": final["threshold"], "min_samples": 1, "cooldown_hours": final["cooldown_h"]},
            RECOVERY: {"threshold": recovery["threshold_nn"], "slow_threshold": recovery["threshold_slow"],
                       "min_samples": recovery["consecutive_samples"], "cooldown_hours": recovery["cooldown_days"] * 24,
                       "onset_weight": recovery["onset_weight"]}}


def choose(roots, final_root, recovery_root, target):
    result = {"criteria": "Maximize worst development-set F1, then pooled F1, then fewer unmatched. Require at least one point of pooled F1 gain and no development-set F1 loss.",
              "development_data": {root.name: hashlib.sha256((root / "shadow_log.parquet").read_bytes()).hexdigest()
                                   for root in roots}, "versions": {}}
    for family, baseline in baselines(recovery_root, final_root).items():
        groups = [load_cases(root, family) for root in roots]
        original = [evaluate(group, family, baseline)[0] for group in groups]
        for root, counts in zip(roots, original):
            expected = json.loads((root / "evaluation.json").read_bytes())["models"][family]
            if tuple(counts) != (expected["events"], expected["matched"], expected["unmatched_alarms"]):
                raise ValueError(f"Development baseline mismatch: {family}/{root.name}")
        reference = [metrics(total)["f1"] for total in original]
        pooled = metrics(sum(original))["f1"]
        winner, outputs, best_key = baseline, original, (min(reference), pooled, -sum(original)[2])
        for policy in policies(family, baseline):
            candidate = [evaluate(group, family, policy)[0] for group in groups]
            f1 = [metrics(total)["f1"] for total in candidate]
            combined = metrics(sum(candidate))
            rank = (min(f1), combined["f1"], -combined["unmatched"])
            if combined["f1"] >= pooled + .01 and all(a >= b for a, b in zip(f1, reference)) and rank > best_key:
                winner, outputs, best_key = policy, candidate, rank
        result["versions"][family] = {"baseline": baseline, "selected": winner,
                                      "baseline_development": [metrics(x) for x in original],
                                      "selected_development": [metrics(x) for x in outputs]}
    with target.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(json.dumps(result["versions"], indent=2), flush=True)


def mark_gis(root, candidates):
    from compare_ltown_shadow import geometry

    log = pd.read_parquet(root / "shadow_log.parquet", columns=["model", "scenario", "timestamp", "x", "y"])
    chosen = candidates.loc[candidates.policy.eq("selected")].copy()
    chosen["timestamp"] = pd.to_datetime(chosen.timestamp)
    with sqlite3.connect(root / "ltown_epanet_shadow.gpkg") as db:
        for family in FAMILIES:
            column = family + "_selected"
            db.execute(f"ALTER TABLE recorded_events ADD COLUMN {column} INTEGER DEFAULT 0")
            matches = chosen.loc[chosen.version.eq(family) & chosen.matched_pipe.ne("")]
            db.executemany(f"UPDATE recorded_events SET {column}=1 WHERE scenario=? AND pipe_id=?",
                           list(matches[["scenario", "matched_pipe"]].itertuples(index=False, name=None)))
        db.execute("CREATE TABLE recovery_selected_candidates (fid INTEGER PRIMARY KEY, geom POINT, scenario TEXT, timestamp TEXT, matched_pipe TEXT)")
        db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES ('recovery_selected_candidates','features','recovery_selected_candidates',-1)")
        db.execute("INSERT INTO gpkg_geometry_columns VALUES ('recovery_selected_candidates','geom','POINT',-1,0,0)")
        r = chosen.loc[chosen.version.eq(RECOVERY)].merge(log.loc[log.model.eq(RECOVERY)],
                                                          on=["scenario", "timestamp"], validate="one_to_one")
        db.executemany("INSERT INTO recovery_selected_candidates (geom,scenario,timestamp,matched_pipe) VALUES (?,?,?,?)",
                       [(geometry([(row.x, row.y)]), row.scenario, row.timestamp.isoformat(), row.matched_pipe)
                        for row in r.itertuples(index=False)])


def report(root, selection):
    frozen = json.loads(selection.read_bytes())
    if hashlib.sha256((root / "shadow_log.parquet").read_bytes()).hexdigest() in frozen["development_data"].values():
        raise ValueError("A development log cannot serve as confirmation.")
    evidence = json.loads((root / "evaluation.json").read_bytes())
    if evidence["pipes_in_prior_leak_registries"] != 0 or evidence["frozen_selection"] is None:
        raise ValueError("Expected an independently generated pipe-disjoint replay.")
    assert set(frozen["versions"]) == set(FAMILIES)
    rows, result = [], {"selection_sha256": hashlib.sha256(selection.read_bytes()).hexdigest(), "versions": {}}
    for family in FAMILIES:
        cases = load_cases(root, family)
        policies_frozen = frozen["versions"][family]
        result["versions"][family] = {}
        for kind in ("baseline", "selected"):
            total, details = evaluate(cases, family, policies_frozen[kind])
            counts = metrics(total)
            for scenario, candidates, matches in details:
                for stamp in candidates:
                    pipe, delay = matches.get(stamp, ("", None))
                    rows.append({"version": family, "policy": kind, "scenario": scenario,
                                 "timestamp": pd.Timestamp(stamp).isoformat(), "matched_pipe": pipe, "delay_h": delay})
            delays = [delay for _, _, matches in details for _, delay in matches.values()]
            counts["median_delay_h"] = float(np.median(delays)) if delays else None
            result["versions"][family][kind] = counts
        expected = evidence["models"][family]
        actual = result["versions"][family]["baseline"]
        if (actual["detected"], actual["unmatched"]) != (expected["matched"], expected["unmatched_alarms"]):
            raise ValueError(f"Baseline replay mismatch for {family}")
    candidates = pd.DataFrame(rows)
    mark_gis(root, candidates)
    with (root / "policy_confirmation.json").open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    candidates.to_csv(root / "policy_candidates.csv", index=False, mode="x")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("freeze")
    fit.add_argument("--development", type=Path, nargs=2, required=True)
    fit.add_argument("--final-root", type=Path, required=True)
    fit.add_argument("--recovery-root", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    check = sub.add_parser("confirm")
    check.add_argument("--replay", type=Path, required=True)
    check.add_argument("--selection", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "freeze":
        choose(args.development, args.final_root, args.recovery_root, args.output)
    else:
        report(args.replay, args.selection)

