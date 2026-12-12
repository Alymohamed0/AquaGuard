"""Transfer the frozen original maquette detectors to 24-home telemetry."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

FINAL_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(FINAL_ROOT / "src"))
from maquette_twin import MaquetteTwin
from prototype_inference import analyze_recording, load_model

DT = 300
COMMISSION_STEPS = 144
ZONES = "ABC"


def ewma_engine(recovery_root):
    module_path = recovery_root / "maquette_verified/src/maquette_engine.py"
    spec = importlib.util.spec_from_file_location("original_maquette_engine", module_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.MaquetteEngine(), hashlib.sha256(module_path.read_bytes()).hexdigest()


def channels(rows):
    """Translate zone inlet and summed home meters into the six original channels."""
    data = {}
    for zone in ZONES:
        prefix = f"f_{zone.lower()}"
        data[prefix + "_in"] = rows[f"Q_IN_{zone}"] * (1000 / 60)
        columns = [f"Q_SV_{zone}{i}" for i in range(8)]
        data[prefix + "_out"] = rows[columns].sum(axis=1, min_count=8) * (1000 / 60)
    return pd.DataFrame(data).reset_index(drop=True)


def final_replay(frame, steps, twin, bundle, fingerprint, sample_seconds):
    recorded = frame.assign(time_s=steps * sample_seconds)
    baseline = recorded.loc[steps < COMMISSION_STEPS].copy()
    post = recorded.loc[steps >= COMMISSION_STEPS].copy()
    try:
        result = analyze_recording(post, baseline, twin, bundle, fingerprint)
    except ValueError as exc:
        if "commissioning pairs" not in str(exc):
            raise
        result = pd.DataFrame({
            "time_s": np.tile(post.time_s, len(ZONES)),
            "zone": np.repeat(list(ZONES), len(post)),
            "valid": False, "alarm_start": False, "evidence_score": np.nan,
            "outside_commissioning_range": False,
        })
        result["commissioning_failed"] = True
    cols = ["time_s", "zone", "valid", "alarm_start", "evidence_score", "outside_commissioning_range"]
    out = result.loc[:, cols].copy()
    out["step"] = (out.pop("time_s") // sample_seconds).astype(int)
    out["time_s"] = out.step * DT
    out["commissioning_failed"] = bool("commissioning_failed" in result)
    return out


def ewma_zone(frame, zone, engine):
    """Expose per-sample state using the detector's original EWMA and threshold."""
    prefix = "f_" + zone.lower()
    residual = frame[prefix + "_in"] - frame[prefix + "_out"]
    ewma = residual.ewm(alpha=engine.alpha, adjust=False).mean()
    calibration = ewma.iloc[:30].where(residual.iloc[:30].notna()).dropna()
    if len(calibration) < 2:
        missing = pd.Series(False, index=frame.index)
        return ewma * np.nan, missing, missing, True
    center = float(calibration.mean())
    spread = max(float(calibration.std()), .02)
    threshold = max(center + 3. * spread, center + engine.noise_margin_lpm)
    valid = residual.notna() & ewma.notna()
    # Don't advance confirmation on an observation that is missing.
    alarm = ((ewma.gt(threshold) & valid).rolling(5, min_periods=1).sum() >= 5) & valid
    return ewma-center, alarm, valid, False


def recovery_replay(frame, steps, engine):
    result = []
    for zone in ZONES:
        score, active, valid, failed = ewma_zone(frame, zone, engine)
        # Commissioning is excluded from alarm matching, as in the new-network replay.
        active &= steps >= COMMISSION_STEPS
        starts = active & ~active.shift(fill_value=False)
        rows = pd.DataFrame({"step": steps, "time_s": steps*DT, "zone": zone,
                             "valid":valid, "alarm_start":starts, "evidence_score":score,
                             "commissioning_failed":failed})
        result.append(rows.loc[steps >= COMMISSION_STEPS])
    return pd.concat(result, ignore_index=True)


def summarize(log, truth, specs):
    known = truth.loc[truth.start_step.notna()].sort_values(["scenario", "zone", "start_step", "pipe"])
    candidates = log.loc[log.alarm_start, ["scenario", "zone", "step", "time_s", "evidence_score"]].copy()
    candidates["matched_pipe"] = ""
    candidates["delay_min"] = np.nan
    groups = {key:group.sort_values("step") for key,group in candidates.groupby(["scenario","zone"])}
    result = truth.copy()
    result["detected"] = False
    for idx, event in known.iterrows():
        key = event["scenario"], event["zone"]
        if key not in groups:
            continue
        possible = groups[key]
        allowed = possible.index[(possible.step >= event["start_step"])
                                 & (possible.step <= event["start_step"] + 288)
                                 & (possible.step < event["repair_step"])]
        for ix in allowed:
            if candidates.at[ix, "matched_pipe"] == "":
                candidates.at[ix, "matched_pipe"] = event["pipe"]
                candidates.at[ix, "delay_min"] = (candidates.at[ix, "step"] - event["start_step"]) * DT/60
                result.at[idx, "detected"] = True
                break
    hits = int(result.detected.sum())
    false = int(candidates.matched_pipe.eq("").sum())
    n = len(known)
    controls = {}
    for mode in ("normal", "flush"):
        names = {s["scenario"] for s in specs if s["mode"] == mode}
        controls[mode] = {"scenarios":len(names), "with_alarm":len(names & set(candidates.scenario))}
    group_sizes = log.groupby("scenario").valid.any()
    metadata = {
        "scenarios":len(specs), "eligible_events":n, "physical_events":len(truth), "detected":hits,
        "unmatched":false, "precision":hits/(hits+false) if hits+false else None,
        "recall":hits/n, "f1":2*hits/(n+hits+false),
        "median_delay_min":float(candidates.delay_min.median()) if hits else None,
        "valid_fraction_post_commission":float(log.valid.mean()),
        "scenarios_with_valid_prediction":int(group_sizes.sum()), "coverage_blocks_full_evaluation":not group_sizes.all(),
        "commissioning_failed_scenarios":int(log.groupby("scenario").commissioning_failed.any().sum()),
        "controls":controls,
    }
    return metadata, candidates, result


def save(output, log, events, specs, extra):
    output.mkdir(parents=True, exist_ok=False)
    report, candidates, result = summarize(log,events,specs)
    report.update(extra)
    (output / "evaluation.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    candidates.to_csv(output/"alarm_candidates.csv",index=False)
    result.to_csv(output/"event_results.csv",index=False)
    log.to_parquet(output/"shadow_log.parquet",index=False,compression="zstd")
    print(output.name,json.dumps(report),flush=True)


def main(args):
    readings = pd.read_parquet(args.data / "telemetry.parquet")
    readings = readings.loc[readings.split.eq("test")]
    truth = pd.read_csv(args.data / "leaks.csv")
    truth = truth.loc[truth.split.eq("test")].reset_index(drop=True)
    specs = [json.loads(line) for line in (args.data/"scenarios.jsonl").read_text().splitlines()]
    specs = [s for s in specs if s["split"] == "test"]
    assert readings.scenario.nunique() == len(specs) == 48 and truth.start_step.notna().sum() == 36
    twin = MaquetteTwin()
    bundle, fingerprint = load_model()
    engine, recovery_hash = ewma_engine(args.recovery_root)
    fixture = pd.DataFrame({f"f_{z.lower()}_{side}":np.full(60, 2.) for z in ZONES for side in ("in","out")})
    fixture.loc[32:43,"f_a_in"] += .5
    for zone in ZONES:
        _,active,_,_ = ewma_zone(fixture,zone,engine)
        expected = engine.detect_zone_stream(fixture)[zone]["first_alarm_step"]
        assert (int(np.flatnonzero(active)[0]) if active.any() else -1) == expected
    design = {"final_original_clock":[],"final_sample_index":[],"recovery_sample_index":[]}
    for scenario, rows in readings.groupby("scenario",sort=True):
        steps=rows.step.to_numpy()
        assert np.array_equal(steps, np.arange(len(rows)))
        frame=channels(rows)
        design["final_original_clock"].append(final_replay(frame,steps,twin,bundle,fingerprint,DT).assign(scenario=scenario))
        design["final_sample_index"].append(final_replay(frame,steps,twin,bundle,fingerprint,5).assign(scenario=scenario))
        design["recovery_sample_index"].append(recovery_replay(frame,steps,engine).assign(scenario=scenario))
    for name, logs in design.items():
        is_final=name.startswith("final")
        parent=args.final_output if is_final else args.recovery_output
        extras={"mode":"advisory_shadow","source_sha256":fingerprint if is_final else recovery_hash,
                "native_data_interval_seconds":DT,"no_retraining":True,"no_inserted_samples":True,
                "original_clock":name.endswith("original_clock")}
        save(parent/name,pd.concat(logs,ignore_index=True),truth,specs,extras)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=FINAL_ROOT/"neighborhood24/simulation")
    parser.add_argument("--recovery-root",type=Path,required=True)
    parser.add_argument("--final-output",type=Path,required=True)
    parser.add_argument("--recovery-output",type=Path,required=True)
    main(parser.parse_args())

