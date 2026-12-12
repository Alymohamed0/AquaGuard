"""Train/freeze two advisory policies for the 24-home EPANET network."""
import argparse
from itertools import product
import json
from pathlib import Path
import sqlite3

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from simulate import WARM, ZONES, ROWS


def features(frame):
    """Synchronized flow balance, pressure residuals, and past-only rolling summaries."""
    if not np.array_equal(frame.step, np.arange(ROWS)):
        raise ValueError("Each run must contain a complete, ordered five-minute grid.")
    output=[]
    for zone in ZONES:
        cols=[f"Q_SV_{zone}{i}" for i in range(8)]
        meters=frame[cols].ffill(limit=2)
        inlet=frame[f"Q_IN_{zone}"]
        available=inlet.notna() & meters.notna().all(axis=1)
        observed=frame[cols].notna().sum(axis=1)
        residual=(inlet-meters.sum(axis=1)).where(available)
        head=frame.P_HUB
        local=[frame[f"P_{zone}M{i}"] for i in (2,6)]
        if available.iloc[:WARM].mean()<.7:
            raise ValueError("Commissioning requires sufficient meter coverage.")
        zero=residual.iloc[:WARM].median()
        centered=residual-zero
        def summarize(values,hours):
            width=12*hours
            return values.rolling(width,min_periods=width//2).median()
        valid=(available & observed.ge(6) & (frame.step>=WARM)).to_numpy()
        scored=pd.DataFrame({"scenario":frame.scenario,"split":frame.split,"step":frame.step,"zone":zone,
             "valid":valid,"balance_m3h":centered,"balance_1h":summarize(centered,1),
             "balance_2h":summarize(centered,2),
             "delivery":meters.sum(axis=1).where(available),
             "jitter":centered.rolling(12,min_periods=6).std(),
             "growth":summarize(centered,1)-summarize(centered,1).shift(12),
             "inlet_m3h":inlet,"meter_count":observed,
             "pressure_loss_2":(head-local[0])-(head-local[0]).iloc[:WARM].median(),
             "pressure_loss_6":(head-local[1])-(head-local[1]).iloc[:WARM].median()})
        output.append(scored)
    return pd.concat(output,ignore_index=True)


FEATURES=["balance_m3h","balance_1h","balance_2h","delivery","jitter","growth","inlet_m3h",
          "meter_count","pressure_loss_2","pressure_loss_6"]


def active_labels(frames,events):
    y=np.zeros(len(frames),dtype=bool)
    for event in events.itertuples(index=False):
        if pd.notna(event.start_step):
            mask=(frames.scenario.eq(event.scenario)&frames.zone.eq(event.zone)
                  &frames.step.ge(event.start_step)&frames.step.lt(event.repair_step))
            if event.type=="intermittent":
                mask &= (frames.step-event.physical_onset_step).mod(30).lt(18)
            y|=mask.to_numpy()
    return y


def starts(rows,score,cut,persist,release):
    """One candidate per sustained episode; missing observations cannot clear it."""
    alarms=[]
    count=quiet=missing=0
    active=False
    for t,value,valid in zip(rows.step.to_numpy(),score,rows.valid.to_numpy()):
        if not valid or not np.isfinite(value):
            missing+=1
            if missing>2:
                count=quiet=0
            continue
        missing=0
        if active:
            quiet=quiet+1 if value < cut*.70 else 0
            if quiet>=release:
                active=False
                quiet=0
        else:
            count=count+1 if value>=cut else 0
            if count>=persist:
                alarms.append((int(t),float(value)))
                active=True
                count=0
    return alarms


def evaluate(frame,events, score_name, policy, details=False):
    cut,persist,release=policy
    candidates=[]
    matches=[]
    false=hits=0
    events=events.loc[events.start_step.notna()]
    grouped={key:group.sort_values("start_step") for key,group in events.groupby(["scenario","zone"])}
    for key,rows in frame.groupby(["scenario","zone"],sort=True):
        alarms=starts(rows,rows[score_name].to_numpy(),cut,persist,release)
        pending={t:s for t,s in alarms}
        matched={}
        if key in grouped:
            for event in grouped[key].itertuples(index=False):
                possible=[t for t in pending if event.start_step<=t<=event.start_step+288 and t<event.repair_step]
                if possible:
                    first=min(possible)
                    matched[first]=(event.pipe,(first-event.start_step)*5)
                    pending.pop(first)
                    hits+=1
                    if details:
                        matches.append((key[0],event.pipe,first))
        false+=len(pending)
        if details:
            for step,value in alarms:
                pipe,minutes=matched.get(step,("",None))
                candidates.append({"scenario":key[0],"zone":key[1],"step":step,"score":value,"matched_pipe":pipe,"delay_min":minutes})
    total=len(events)
    m={"events":total,"detected":hits,"unmatched":false,
       "precision":hits/(hits+false) if hits+false else None,"recall":hits/total if total else None,
       "f1":2*hits/max(total+hits+false,1)}
    if details:
        alarms=pd.DataFrame(candidates,columns=["scenario","zone","step","score","matched_pipe","delay_min"])
        m["median_delay_min"]=float(alarms.delay_min.dropna().median()) if hits else None
        return m,alarms,matches
    return m


def pick(frame,events,score_name,thresholds):
    best=None
    for values in product(thresholds,(6,12,18),(24,48)):
        m=evaluate(frame,events,score_name,values)
        digest=(m["f1"],-m["unmatched"],m["detected"],values[1])
        if best is None or digest>best[0]:
            best=digest,values,m
    return best[1],best[2]


def summarize_controls(alarms,specs):
    controls={s["scenario"]:s["mode"] for s in specs if s["mode"] in ("normal","flush")}
    counts={}
    for mode in ("normal","flush"):
        names={name for name,value in controls.items() if value==mode}
        counts[mode]={"scenarios":len(names),"with_any_alarm":len(names&set(alarms.scenario))}
    return counts


def run(data,final_output,recovery_output,resume_frozen=False):
    telemetry=pd.read_parquet(data/"telemetry.parquet")
    events=pd.read_csv(data/"leaks.csv")
    specs=[json.loads(line) for line in (data/"scenarios.jsonl").read_text().splitlines()]
    pipe_sets=events.groupby("split")["pipe"].agg(set)
    assert not any(pipe_sets[a]&pipe_sets[b] for a in pipe_sets.index for b in pipe_sets.index if a!=b)
    x=pd.concat([features(rows) for _,rows in telemetry.groupby("scenario",sort=True)],ignore_index=True)
    if resume_frozen:
        entries=[]
        for output in (final_output,recovery_output):
            saved=json.loads((output/"frozen_policy.json").read_bytes())
            policy=tuple(saved[k] for k in ("threshold","persistence_5min_samples","release_5min_samples"))
            entries.append((saved["name"],output,saved["score"],policy,saved["validation"]))
        model=joblib.load(recovery_output/"detector.joblib")["model"]
    else:
        valid=x.valid
        train=x.loc[x.split.eq("train")&valid]
        y=active_labels(train,events[events.split.eq("train")])
        model=HistGradientBoostingClassifier(max_iter=80,max_leaf_nodes=8,min_samples_leaf=80,
                              l2_regularization=3,early_stopping=False,random_state=24048)
        model.fit(train[FEATURES],y,sample_weight=np.where(y,2.,1.))
        validate=x.loc[x.split.eq("validation")].copy()
        validate["ml_score"]=model.predict_proba(validate[FEATURES])[:,1]
        validation_events=events.loc[events.split.eq("validation")]
        final_policy,final_val=pick(validate,validation_events,"balance_1h",(.055,.075,.095,.12,.15,.2))
        recovered_policy,recovered_val=pick(validate,validation_events,"ml_score",(.25,.40,.55,.65,.75,.85))
        entries=[("Final",final_output,"balance_1h",final_policy,final_val),
                 ("Recovery",recovery_output,"ml_score",recovered_policy,recovered_val)]
        for name,output,score,policy,validation in entries:
            output.mkdir(parents=True,exist_ok=False)
            if name=="Recovery":
                joblib.dump({"model":model,"features":FEATURES}, output/"detector.joblib",compress=3)
            (output/"frozen_policy.json").write_text(json.dumps({"name":name,"score":score,"threshold":policy[0],
                "persistence_5min_samples":policy[1],"release_5min_samples":policy[2],
                "validation":validation,"fit_split":"train" if name=="Recovery" else None,
                "selection_split":"validation","test_pipe_ids":sorted(pipe_sets["test"])},indent=2),encoding="utf-8")
            print("frozen",name,policy,validation,flush=True)
    # Test scoring happens after both policies and the trained model are written.
    test=x.loc[x.split.eq("test")].copy()
    test["ml_score"]=model.predict_proba(test[FEATURES])[:,1]
    test_events=events.loc[events.split.eq("test")]
    test_specs=[s for s in specs if s["split"]=="test"]
    for name,output,score,policy,validation in entries:
        m,alarms,matches=evaluate(test,test_events,score,policy,True)
        m["scenarios"]=len(test_specs)
        m["all_physical_leaks"]=len(test_events)
        m["unscored_below_0_10_m3h"]=len(test_events)-m["events"]
        m["valid_zone_sample_fraction"]=float(test.valid.mean())
        m["controls"]=summarize_controls(alarms,test_specs)
        m["by_type"]={}
        detected={(scenario,pipe) for scenario,pipe,_ in matches}
        for label,group in test_events.loc[test_events.start_step.notna()].groupby("type"):
            m["by_type"][label]={"events":len(group),"detected":len(detected & set(zip(group.scenario,group['pipe'])))}
        m["mode"]="advisory_shadow"
        (output/"evaluation.json").write_text(json.dumps(m,indent=2,allow_nan=False),encoding="utf-8")
        alarms.assign(mode="advisory_shadow").to_csv(output/"alarm_candidates.csv",index=False)
        results=test_events.copy()
        results["detected"]=[(s,p) in detected for s,p in zip(results.scenario,results['pipe'])]
        results.to_csv(output/"event_results.csv",index=False)
        test[["scenario","zone","step","valid",score]].rename(columns={score:"score"}).assign(
            mode="advisory_shadow").to_parquet(output/"shadow_log.parquet",index=False,compression="zstd")
        print(name,json.dumps(m),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--final-output",type=Path,required=True)
    parser.add_argument("--recovery-output",type=Path,required=True)
    parser.add_argument('--resume-frozen',action='store_true',help='Score with existing frozen policies and model.')
    args=parser.parse_args()
    run(args.data,args.final_output,args.recovery_output,args.resume_frozen)

