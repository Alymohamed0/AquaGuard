"""Audit saved results and stress frozen policies with meter outage and clock drift."""
import argparse
import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd

from shadow import FEATURES, evaluate, features, summarize_controls
from simulate import WARM, ZONES, design, simulate


def test_stress(telemetry):
    """Mimic failure after commissioning. Preserve truth and all other observations."""
    out=telemetry.copy()
    for i,(scenario,rows) in enumerate(out.groupby("scenario",sort=True)):
        zone=ZONES[i%len(ZONES)]
        selected=rows.index[rows.step.between(22*12,25*12,inclusive="left")]
        out.loc[selected,f"Q_SV_{zone}0"]=np.nan
        for z in ZONES:
            for service in (1,3):
                col=f"Q_SV_{z}{service}"
                lag=rows[col].shift(1)
                changed=rows.index[rows.step.ge(WARM)]
                out.loc[changed,col]=lag.loc[changed]
    return out


def verify(data,network_dir,final,recovery):
    raw=pd.read_parquet(data/"telemetry.parquet")
    events=pd.read_csv(data/"leaks.csv")
    test=raw.loc[raw.split.eq("test")].copy()
    specs=[json.loads(line) for line in (data/"scenarios.jsonl").read_text().splitlines()]
    test_specs=[s for s in specs if s["split"]=="test"]
    assert len(test_specs)==48
    assert test.scenario.nunique()==48 and raw.scenario.nunique()==192
    with sqlite3.connect(network_dir/"Neighborhood24.gpkg") as db:
        assert db.execute("pragma integrity_check").fetchone()==("ok",)
        assert not db.execute("pragma foreign_key_check").fetchall()
        assert db.execute("select count(*) from homes").fetchone()[0]==24
        assert db.execute("select count(*) from pipes").fetchone()[0]==52
        assert db.execute("select count(*) from pressure_sensors").fetchone()[0]==7
    with __import__("tempfile").TemporaryDirectory(prefix="neighborhood24_audit_") as tmp:
        reproduced,_,_,_=simulate(design("test",0),Path(tmp))
    saved=test.loc[test.scenario.eq("test-000")].reset_index(drop=True)
    pd.testing.assert_frame_equal(reproduced,saved)
    # Future changes cannot modify a previously computed feature or quality flag.
    sample=saved.copy()
    changed=sample.copy()
    changed.loc[changed.step.ge(300),"Q_IN_A"]+=10
    earlier=features(sample).loc[lambda x:x.step.lt(300)].reset_index(drop=True)
    later=features(changed).loc[lambda x:x.step.lt(300)].reset_index(drop=True)
    pd.testing.assert_frame_equal(earlier,later)
    test_events=events.loc[events.split.eq("test")]
    stressed=pd.concat([features(group) for _,group in test_stress(test).groupby("scenario",sort=True)],ignore_index=True)
    model=joblib.load(recovery/"models/detector.joblib")["model"]
    stressed["ml_score"]=model.predict_proba(stressed[FEATURES])[:,1]
    for name,path in (("Final",final),("Recovery",recovery)):
        policy=json.loads((path/"models/frozen_policy.json").read_bytes())
        saved=json.loads((path/"results/evaluation.json").read_bytes())
        alarms=pd.read_csv(path/"results/alarm_candidates.csv",keep_default_na=False)
        event_results=pd.read_csv(path/"results/event_results.csv")
        assert len(alarms)==saved["detected"]+saved["unmatched"]
        assert int(alarms.matched_pipe.ne("").sum())==int(event_results.detected.sum())==saved["detected"]
        assert abs(saved["f1"]-2*saved["detected"]/(saved["events"]+len(alarms)))<1e-12
        params=tuple(policy[key] for key in ("threshold","persistence_5min_samples","release_5min_samples"))
        m,alarms,_=evaluate(stressed,test_events,policy["score"],params,True)
        m["valid_zone_fraction_after_commissioning"]=float(stressed.loc[stressed.step.ge(WARM),"valid"].mean())
        m["conditions"]="Replay of same held-out simulations, with one three-hour meter outage per scenario and two five-minute delayed house meters per zone."
        m["controls"]=summarize_controls(alarms,test_specs)
        stress=path/"results/stress_evaluation.json"
        csv=path/"results/stress_alarm_candidates.csv"
        if stress.exists():
            assert m==json.loads(stress.read_bytes()), f"Stress replay mismatch: {name}"
            old=pd.read_csv(csv,keep_default_na=False)
            assert alarms.matched_pipe.tolist()==old.matched_pipe.tolist()
            assert alarms.step.tolist()==old.step.tolist()
        else:
            with stress.open("x",encoding="utf-8") as f:
                json.dump(m,f,indent=2,allow_nan=False)
            alarms.assign(mode="advisory_shadow").to_csv(csv,mode="x",index=False)
        print(name,json.dumps(m),flush=True)
    print("GIS integrity, EPANET exact reproduction, causal feature prefix, held-out score accounting passed.",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--network",type=Path,required=True)
    parser.add_argument("--final-output",type=Path,required=True)
    parser.add_argument("--recovery-output",type=Path,required=True)
    args=parser.parse_args()
    verify(args.data,args.network,args.final_output,args.recovery_output)

