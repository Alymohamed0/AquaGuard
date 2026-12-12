"""Reproduction audit of the original maquette detector; inference is unchanged."""
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from src.maquette_engine import MaquetteEngine

ROOT = Path(__file__).resolve().parent


def zone_set(raw):
    return set(re.split(r"[,|]", str(raw))) - {"none", ""}


def confusion(cases):
    tp = fp = fn = tn = 0
    for truth, prediction in cases:
        for z in ("A", "B", "C"):
            tp += z in truth and z in prediction
            fp += z not in truth and z in prediction
            fn += z in truth and z not in prediction
            tn += z not in truth and z not in prediction
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)


def reproduce(engine, bias):
    # Same random seed, phase durations, and Gaussian noise as archived benchmark.
    rng = np.random.default_rng(42)
    adaptive, raw = [], []
    details = []
    for sid in engine.scenarios["scenario_id"]:
        sub = engine.scenario_results[engine.scenario_results.scenario_id == sid]
        base = sub[sub.phase == "baseline"].iloc[0]
        peak = sub[sub.phase == "event_peak"].iloc[0]
        truth = zone_set(peak.zones_showing_loss)
        data = {}
        for z in "abc":
            for side in ("in", "out"):
                k = f"f_{z}_{side}"
                values = np.concatenate([np.full(120, float(base[k])),
                                         np.full(180, float(peak[k]))])
                values = np.clip(values + rng.normal(0, .03, 300), 0, None)
                data[k] = values + (bias if side == "in" else 0)
        frame = pd.DataFrame(data)
        pred = {z for z, v in engine.detect_zone_stream(frame).items() if v["leak_detected"]}
        # Explicit uncalibrated comparator; not a recovered historical script.
        unc = set()
        for z in "abc":
            diff = frame[f"f_{z}_in"] - frame[f"f_{z}_out"]
            ewma = diff.ewm(alpha=engine.alpha, adjust=False).mean()
            if (ewma > engine.noise_margin_lpm).rolling(5, min_periods=1).sum().ge(5).any():
                unc.add(z.upper())
        adaptive.append((truth, pred))
        raw.append((truth, unc))
        details.append(dict(scenario=sid, bias_lpm=bias, expected="|".join(sorted(truth)),
                            adaptive="|".join(sorted(pred)), uncalibrated="|".join(sorted(unc))))
    return confusion(adaptive), confusion(raw), details


def main():
    eng = MaquetteEngine()
    archive_rows, p, r, f1, tp, fp, fn = eng.benchmark_all_scenarios()
    # Independent rescore of the original predictions using both GIS delimiters.
    normalized = confusion([(zone_set(a), zone_set(b))
                            for a, b in zip(archive_rows.true_zones, archive_rows.pred_zones)])
    results = {"source": "original archived maquette_engine.py; original GeoPackage",
               "scope": "fixed 16 GIS scenarios, 48 zone tests, simulation only",
               "archive_as_is": dict(tp=tp, fp=fp, fn=fn, precision=p, recall=r, f1=f1),
               "archive_predictions_rescored": normalized,
               "geometry": dict(nodes=len(eng.nodes), pipes=len(eng.pipes),
                                zones=len(eng.zones), devices=len(eng.equipment)),
               "reproduction": {},
               "limitations": "Constant bias reconstruction, not recovered historical drift script; no hardware validation."}
    rows = []
    for bias in (0.0, 0.18):
        adaptive, raw, details = reproduce(eng, bias)
        results["reproduction"][str(bias)] = dict(adaptive=adaptive, fixed_uncalibrated=raw)
        rows.extend(details)
    results["source_hashes"] = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (ROOT / "src/maquette_engine.py", ROOT / "gis_maquette/Smart_Water_Maket_v2_3.gpkg")}
    (ROOT / "verification_results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    with (ROOT / "scenario_predictions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
