"""Verify topology, deterministic simulation, test isolation and the saved shadow results."""
import argparse
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile

import joblib
import numpy as np
import pandas as pd
import wntr

from detector import evaluate, feature_rows, sha
from simulate import MODES, ROWS, SIZES, ZONES, simulate, scenario


def verify(root):
    audit={}
    with closing(sqlite3.connect(root/"gis/Neighborhood100.gpkg")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
        assert db.execute("SELECT zone_id,count(*) FROM homes GROUP BY zone_id ORDER BY zone_id").fetchall()==[(z,25) for z in ZONES]
        assert db.execute("SELECT count(distinct service_meter) FROM homes").fetchone()[0]==100
        pipe_count=db.execute("SELECT count(*) FROM pipes").fetchone()[0]
        assert pipe_count==233
    wn=wntr.network.WaterNetworkModel(str(root/"gis/Neighborhood100.inp"))
    assert len(wn.pipe_name_list)==pipe_count
    assert sum(name.startswith("SV_") for name in wn.pipe_name_list)==100
    audit["gis"]={"homes":100,"zones":4,"pipes":pipe_count}

    tables={}
    audits={}
    registry={}
    for name in ("development","shadow_test"):
        folder=root/"data"/name
        tables[name]=pd.read_parquet(folder/"telemetry.parquet")
        audits[name]=json.loads((folder/"audit.json").read_bytes())
        registry[name]=pd.read_csv(folder/"leaks.csv")
        counts=tables[name][["scenario","split"]].drop_duplicates().groupby("split").size().to_dict()
        assert counts==audits[name]["scenarios_by_split"]
        assert all(SIZES[split]==total for split,total in counts.items())
        assert tables[name].groupby("scenario").size().eq(ROWS).all()
        assert audits[name]["min_pressure_m"]>=12 and audits[name]["max_mass_balance_m3h"]<=.005
    test_pipes=set(registry["shadow_test"]["pipe"])
    for left,right in [("train","validation"),("train","test"),("validation","test")]:
        def pipes(split):
            return test_pipes if split=="test" else set(registry["development"].loc[registry["development"].split.eq(split),"pipe"])
        assert not pipes(left)&pipes(right)
    assert not set(tables["shadow_test"].scenario)&set(tables["development"].scenario)
    policy_path=root/"model/frozen_policy.json"
    policy=json.loads(policy_path.read_bytes())
    assert policy["development_sha256"]==sha(root/"data/development/telemetry.parquet")
    assert audits["shadow_test"]["frozen_policy_before_generation_sha256"]==sha(policy_path)
    assert policy["model_sha256"]==sha(root/"model/detector.joblib")
    audit["isolation"]={"development_scenarios":96,"test_scenarios":36,
                        "shared_scenarios":0,"shared_leak_pipes":0,"model_frozen_before_test":True}

    known=tables["shadow_test"].loc[lambda x:x.scenario.eq("test-001")].reset_index(drop=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        replayed,_,_=simulate((scenario("test",1),Path(tmp)))
    pd.testing.assert_frame_equal(known,replayed)
    changed=known.copy()
    changed.loc[changed.step>=350,"Q_IN_A"]+=5
    pd.testing.assert_frame_equal(feature_rows(known).query("step < 350"),feature_rows(changed).query("step < 350"))
    audit["reproduction"]={"scenario":"test-001","sensor_rows_reproduced":ROWS,"features_pass_causal_prefix":True}

    results=root/"results"
    x=pd.concat([feature_rows(rows) for _,rows in tables["shadow_test"].groupby("scenario",sort=True)],ignore_index=True)
    model=joblib.load(root/"model/detector.joblib")
    x["score"]=model.predict_proba(x[policy["feature_names"]])[:,1]
    x["score"]=x.score.where(x.valid)
    frozen=tuple(policy[k] for k in ("threshold","persistence_samples","release_samples"))
    scored,alarms,matched=evaluate(list(x.groupby(["scenario","zone"],sort=True)),registry["shadow_test"],frozen,True)
    saved=json.loads((results/"evaluation.json").read_bytes())
    assert all(saved[key]==value for key,value in scored.items())
    previous=pd.read_csv(results/"alarm_candidates.csv",keep_default_na=False)
    alarm_df=pd.DataFrame(alarms)
    assert previous[["scenario","zone","step","matched_pipe"]].equals(alarm_df[["scenario","zone","step","matched_pipe"]])
    truth=pd.read_csv(results/"event_results.csv")
    assert truth.detected.sum()==len(matched)==previous.matched_pipe.ne("").sum()
    assert saved["test_sha256"]==sha(root/"data/shadow_test/telemetry.parquet")
    with closing(sqlite3.connect(results/"Shadow_Result.gpkg")) as db:
        assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
        assert db.execute("SELECT count(*),sum(eligible),sum(detected) FROM test_events").fetchone()==(
            saved["physical_events"],saved["events"],saved["detected"])
    audit["shadow_replayed"]={"scenarios":saved["scenarios"],"events":saved["events"],"detected":saved["detected"],
                             "unmatched":saved["unmatched"],"f1":saved["f1"]}
    with (results/"verification.json").open("w",encoding="utf-8") as handle:
        json.dump(audit,handle,indent=2,allow_nan=False)
    print(json.dumps(audit),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    verify(parser.parse_args().root)

