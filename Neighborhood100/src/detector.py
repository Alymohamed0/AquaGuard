"""Train a detector from development data or evaluate a locked detector in Shadow Mode."""
import argparse
import hashlib
from itertools import product
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
import wntr

from simulate import ZONES, HOMES, ROWS, wkb

WARM = 144
FEATURES = ("residual","median_30m","median_1h","median_2h","noise","slope","zone_flow","consumption",
            "pressure_residual_1","pressure_residual_2","meters_online")


def sha(path):
    with path.open("rb") as fp:
        return hashlib.file_digest(fp,"sha256").hexdigest()


def feature_rows(frame):
    if not np.array_equal(frame.step,np.arange(ROWS)):
        raise ValueError("Expected the full ordered 5-minute sequence.")
    frames=[]
    for zone in ZONES:
        columns=[f"Q_SV_{zone}{i:02d}" for i in range(HOMES)]
        filled=frame[columns].ffill(limit=2)
        observed=frame[columns].notna().sum(axis=1)
        inlet=frame["Q_IN_"+zone]
        usable=inlet.notna() & observed.ge(22) & filled.notna().all(axis=1)
        house=filled.sum(axis=1).where(usable)
        residual=(inlet-house).where(usable)
        warm=residual.iloc[:WARM]
        if warm.notna().sum()<90:
            raise ValueError(f"Insufficient commissioning on {frame.scenario.iloc[0]}/{zone}")
        residual=residual-warm.median()
        ph1=frame.P_HUB-frame[f"P_{zone}_M06"]
        ph2=frame.P_HUB-frame[f"P_{zone}_M23"]
        m1=residual.rolling(12,min_periods=7).median()
        m2=residual.rolling(24,min_periods=12).median()
        features=pd.DataFrame({
            "scenario":frame.scenario,"split":frame.split,"step":frame.step,"zone":zone,
            "valid":usable & frame.step.ge(WARM),"residual":residual,
            "median_30m":residual.rolling(6,min_periods=4).median(),"median_1h":m1,
            "median_2h":m2,"noise":residual.rolling(12,min_periods=7).std(),"slope":m1-m1.shift(12),
            "zone_flow":inlet,"consumption":house,"pressure_residual_1":ph1-ph1.iloc[:WARM].median(),
            "pressure_residual_2":ph2-ph2.iloc[:WARM].median(),"meters_online":observed,
        })
        frames.append(features)
    return pd.concat(frames,ignore_index=True)


def features(data):
    return pd.concat([feature_rows(frame) for _,frame in data.groupby("scenario",sort=True)],ignore_index=True)


def training_labels(frame,truth):
    labels=np.zeros(len(frame),dtype=bool)
    for row in truth.loc[truth.start.notna()].itertuples(index=False):
        active=frame.scenario.eq(row.scenario)&frame.zone.eq(row.zone)&frame.step.ge(row.start)&frame.step.lt(row.repair)
        if row.type=="intermittent":
            active &= (frame.step-row.physical_start).mod(30).lt(18)
        labels|=active.to_numpy()
    return labels


def alarm_candidates(group,policy):
    armed=True
    high=low=gaps=0
    alarms=[]
    threshold,persist,release=policy
    for step,score,valid in zip(group.step,group.score,group.valid):
        if not valid or not np.isfinite(score):
            gaps+=1
            if gaps>2:
                high=low=0
            continue
        gaps=0
        if armed:
            high=high+1 if score>=threshold else 0
            if high>=persist:
                alarms.append((step,score))
                armed=False
                high=0
        else:
            low=low+1 if score<.70*threshold else 0
            if low>=release:
                armed=True
                low=0
    return alarms


def evaluate(prepared,truth,policy,full=False):
    qualified=truth.loc[truth.start.notna()]
    groups={key:group.sort_values(["start","pipe"]) for key,group in qualified.groupby(["scenario","zone"])}
    matched=[]
    candidates=[]
    false=hits=0
    for key,frame in prepared:
        alarms=alarm_candidates(frame,policy)
        pending=dict(alarms)
        by_alarm={}
        if key in groups:
            for e in groups[key].itertuples(index=False):
                choices=[time for time in pending if e.start<=time<=e.start+288 and time<e.repair]
                if choices:
                    first=min(choices)
                    by_alarm[first]=(e.pipe,(first-e.start)*5)
                    pending.pop(first)
                    matched.append((e.scenario,e.pipe))
                    hits+=1
        false+=len(pending)
        if full:
            for time,score in alarms:
                pipe,delay=by_alarm.get(time,("",None))
                candidates.append({"scenario":key[0],"zone":key[1],"step":time,"score":score,
                                  "matched_pipe":pipe,"delay_minutes":delay})
    n=len(qualified)
    return {"events":n,"detected":hits,"unmatched":false,"precision":hits/(hits+false) if hits+false else None,
            "recall":hits/n if n else None,"f1":2*hits/max(n+hits+false,1)}, candidates, matched


def read_data(root,name):
    data=root/"data"/name
    raw=pd.read_parquet(data/"telemetry.parquet")
    truth=pd.read_csv(data/"leaks.csv")
    specs=[json.loads(line) for line in (data/"scenarios.jsonl").read_text().splitlines()]
    assert len(specs)==raw.scenario.nunique() and raw.groupby("scenario").size().eq(ROWS).all()
    return data,raw,truth,specs


def fit(root):
    dataset,raw,labels,_=read_data(root,"development")
    if set(raw.split)!={"train","validation"}:
        raise ValueError("Development dataset cannot include test data.")
    if (root/"data/shadow_test").exists():
        raise ValueError("Generate the independent replay only after frozen model selection.")
    x=features(raw)
    train=x.loc[x.split.eq("train")&x.valid]
    labels_train=labels.loc[labels.split.eq("train")]
    y=training_labels(train,labels_train)
    model=HistGradientBoostingClassifier(max_iter=90,max_leaf_nodes=8,min_samples_leaf=90,
                                        l2_regularization=3.,early_stopping=False,random_state=100)
    model.fit(train[list(FEATURES)],y,sample_weight=np.where(y,1.6,1.0))
    valid=x.loc[x.split.eq("validation")].copy()
    valid["score"]=model.predict_proba(valid[list(FEATURES)])[:,1]
    expected=labels.loc[labels.split.eq("validation")]
    prepared=list(valid.groupby(["scenario","zone"],sort=True))
    trials=[]
    for p in product((.40,.55,.65,.75,.85,.92),(6,12,18),(18,30)):
        m,_,_=evaluate(prepared,expected,p)
        trials.append(((m["f1"],-m["unmatched"],m["detected"],p[1]),p,m))
    _,policy,metrics=max(trials,key=lambda record:record[0])
    path=root/"model"
    path.mkdir(exist_ok=False)
    joblib.dump(model,path/"detector.joblib",compress=3)
    policy_doc={"threshold":policy[0],"persistence_samples":policy[1],"release_samples":policy[2],
                "sample_interval_minutes":5,"commissioning_hours":12,"fit_split":"train","selection_split":"validation",
                "feature_names":list(FEATURES),"validation":metrics,"model_sha256":sha(path/"detector.joblib"),
                "development_sha256":sha(dataset/"telemetry.parquet"),
                "development_pipes":sorted(set(labels["pipe"]))}
    (path/"frozen_policy.json").write_text(json.dumps(policy_doc,indent=2)+"\n",encoding="utf-8")
    print("frozen",json.dumps(policy_doc),flush=True)


def export_events(root,results,truth):
    import shutil
    import sqlite3
    from contextlib import closing
    path=results/"Shadow_Result.gpkg"
    shutil.copy2(root/"gis/Neighborhood100.gpkg",path)
    model=wntr.network.WaterNetworkModel(str(root/"gis/Neighborhood100.inp"))
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("CREATE TABLE test_events (fid INTEGER PRIMARY KEY,geom POINT,scenario TEXT,pipe_id TEXT,zone_id TEXT,leak_type TEXT,eligible INTEGER,detected INTEGER)")
        db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES('test_events','features','test_events',-1)")
        db.execute("INSERT INTO gpkg_geometry_columns VALUES('test_events','geom','POINT',-1,0,0)")
        for e in truth.itertuples(index=False):
            link=model.get_link(e.pipe)
            xy=tuple((a+b)/2 for a,b in zip(link.start_node.coordinates,link.end_node.coordinates))
            db.execute("INSERT INTO test_events(geom,scenario,pipe_id,zone_id,leak_type,eligible,detected) VALUES(?,?,?,?,?,?,?)",
                (wkb([xy]),e.scenario,e.pipe,e.zone,e.type,int(pd.notna(e.start)),int(e.detected)))


def shadow(root):
    dataset,raw,truth,specs=read_data(root,"shadow_test")
    policy_path=root/"model/frozen_policy.json"
    policy=json.loads(policy_path.read_bytes())
    audit=json.loads((dataset/"audit.json").read_bytes())
    bundle=root/"model/detector.joblib"
    if (set(raw.split)!={"test"} or set(truth["pipe"]) & set(policy["development_pipes"])
            or sha(bundle)!=policy["model_sha256"]
            or audit["frozen_policy_before_generation_sha256"]!=sha(policy_path)):
        raise ValueError("Model or test dataset fails isolation checks.")
    x=features(raw)
    model=joblib.load(bundle)
    x["score"]=model.predict_proba(x[policy["feature_names"]])[:,1]
    x["score"]=x.score.where(x.valid)
    params=tuple(policy[k] for k in ("threshold","persistence_samples","release_samples"))
    metrics,alerts,matched=evaluate(list(x.groupby(["scenario","zone"],sort=True)),truth,params,True)
    alarm_log=pd.DataFrame(alerts,columns=["scenario","zone","step","score","matched_pipe","delay_minutes"])
    truth=truth.assign(detected=[(e.scenario,e.pipe) in set(matched) for e in truth.itertuples(index=False)])
    types=truth.loc[truth.start.notna()].groupby("type").detected.agg(["size","sum"])
    scenarios=pd.DataFrame(specs)[["scenario","mode"]]
    controls={}
    for mode in ("normal","flushing"):
        subset=set(scenarios.loc[scenarios["mode"].eq(mode),"scenario"])
        controls[mode]={"scenarios":len(subset),"with_alarm":len(subset&set(alarm_log.scenario)),
                        "unmatched_starts":int(alarm_log.scenario.isin(subset).sum())}
    monitored_hours=len(specs)*(ROWS-WARM)/12
    metrics.update({"mode":"advisory_shadow","scenarios":len(specs),"physical_events":len(truth),
                    "median_delay_min":float(alarm_log.delay_minutes.dropna().median()) if matched else None,
                    "unmatched_per_24h_whole_network":metrics["unmatched"]*24/monitored_hours,
                    "valid_after_commissioning":float(x.loc[x.step.ge(WARM),"valid"].mean()),
                    "by_type":types.to_dict("index"),"controls":controls,"test_sha256":sha(dataset/"telemetry.parquet"),
                    "frozen_model_sha256":sha(bundle),"frozen_policy_sha256":sha(policy_path)})
    result=root/"results"
    result.mkdir(exist_ok=False)
    (result/"evaluation.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    truth.to_csv(result/"event_results.csv",index=False)
    alarm_log.to_csv(result/"alarm_candidates.csv",index=False)
    x[["scenario","zone","step","valid","score"]].assign(mode="advisory_shadow").to_parquet(result/"shadow_log.parquet",index=False,compression="zstd")
    export_events(root,result,truth)
    print(json.dumps(metrics),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",choices=("fit","shadow"),required=True)
    args=parser.parse_args()
    (fit if args.stage=="fit" else shadow)(args.root)

