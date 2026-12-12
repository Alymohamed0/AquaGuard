"""Run the frozen Final maquette detector on native 5-second EPANET telemetry."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import wntr

from simulate import FLOW_LINKS, HOURS, SENSORS, build, emitter_coeff_cmh, run_hydraulics

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from maquette_twin import MaquetteTwin
from prototype_inference import analyze_recording, load_model

DT = 5
COMMISSION = 12 * 3600
HORIZON = HOURS * 3600
DEMAND_INTERVAL = 300
ZONES = "ABC"
LEAK_LIMIT = 0.10
MODEL_CACHE = None


def noise_config():
    ratio=DT/DEMAND_INTERVAL
    return {
        "enabled":True,"quantization":.001,
        "pressure":{"noise_std":.025,"noise_phi":.85**ratio,"dropout_rate":.005,
                    "dropout_min_steps":60,"dropout_max_steps":540,"quantization":.01},
        "flow":{"noise_std":.004,"noise_phi":.60**ratio,"multiplicative_std":.015,
                "dropout_rate":.0015,"dropout_min_steps":60,"dropout_max_steps":360},
    }


def simulate_5s(scenario, scratch):
    from ltown_aug.scada import apply_scada

    model, nodes = build(scenario)
    model.options.time.duration=HORIZON-DT
    model.options.time.report_timestep=DT
    model.options.time.hydraulic_timestep=DT
    if model.options.time.pattern_timestep != DEMAND_INTERVAL:
        raise ValueError("Expected original five-minute demand patterns.")
    leak_by_node = {"LK_"+leak["pipe"]:leak for leak in scenario["leaks"]}
    params = []
    for node in nodes:
        leak=leak_by_node[node]
        params.append((leak["onset"]*3600,leak["stop"]*3600,leak["growth_h"]*3600,leak["type"],
                       emitter_coeff_cmh(np.pi*(leak["diameter_mm"]/1000)**2/4,.70)))

    def coeff(seconds):
        values=[]
        for begin,end,growth,mode,full in params:
            elapsed=seconds-begin
            fraction=0.
            if -1e-7<=elapsed and seconds<end:
                fraction=min(1.,max(0.,elapsed)/growth)**2 if mode=="gradual" else 1.
                if mode=="intermittent" and elapsed%9000>=5400:
                    fraction=0.
            values.append(full*fraction)
        return values

    with tempfile.TemporaryDirectory(prefix="five_second_",dir=scratch) as work:
        path=Path(work)/"scenario.inp"
        wntr.network.write_inpfile(model,str(path),units="CMH",version=2.2)
        result=run_hydraulics(
            str(path),pressure_nodes=[c[2:] for c in SENSORS],flow_links=FLOW_LINKS,level_nodes=[],
            junction_names=list(model.junction_name_list),reservoir_links=["FEED"],tank_node=None,
            leak_nodes=nodes,leak_coeff_fn=coeff,report_step_s=DT,check_every_steps=60,
        )
    times=np.arange(0,HORIZON,DT)
    if not np.array_equal(result.times_s,times) or result.n_hyd_steps<len(times):
        raise ValueError(f"Invalid native five-second clock for {scenario['scenario']}")
    pressure_min=float(result.min_junction_pressure.min())
    balance=float(np.max(np.abs(result.mass_balance_err)))
    if pressure_min<12 or balance>.005 or result.warnings:
        raise RuntimeError(f"Hydraulic audit rejected {scenario['scenario']}: {pressure_min}, {balance}, {result.warnings}")
    data=pd.DataFrame(np.column_stack((result.pressure,result.flow)).astype("float32"),
                      columns=SENSORS+["Q_"+p for p in FLOW_LINKS])
    data.insert(0,"step",np.arange(len(data),dtype="int32"))
    data.insert(1,"time_s",times.astype("int32"))
    readings,_,_=apply_scada(data,noise_config(),scenario["seed"])
    rng=np.random.default_rng(scenario["seed"]+31)
    for col in ["Q_"+p for p in FLOW_LINKS]:
        readings[col]=(readings[col]*(1+rng.normal(0,.022))+rng.normal(0,.002)).astype("float32")
    if scenario["mode"] in ("normal","flush") and scenario["seed"]%2==0:
        zone=ZONES[scenario["seed"]%3]
        start=(18+scenario["seed"]%13)*3600
        readings.loc[readings.time_s.between(start,start+25*DEMAND_INTERVAL,inclusive="left"),"Q_IN_"+zone]+=.045

    events=[]
    for j,node in enumerate(nodes):
        leak=leak_by_node[node]
        enabled=np.fromiter((coeff(t)[j]>0 for t in times),dtype=bool,count=len(times))
        flow=np.where(enabled,result.leak_flow[:,j],0.)
        eligible=np.flatnonzero(flow>=LEAK_LIMIT)
        events.append({
            "scenario":scenario["scenario"],"pipe":leak["pipe"],"zone":leak["zone"],"type":leak["type"],
            "physical_onset_s":round(leak["onset"]*3600),"repair_s":round(leak["stop"]*3600,6),
            "eligible_onset_s":int(times[eligible[0]]) if len(eligible) else None,"peak_m3h":float(flow.max()),
        })
    return readings,events,{"min_pressure_m":pressure_min,"max_balance_error_m3h":balance,
                            "hydraulic_steps": result.n_hyd_steps, "recorded_rows":len(times)}


def run_model(readings):
    global MODEL_CACHE
    if MODEL_CACHE is None:
        MODEL_CACHE=MaquetteTwin(),load_model()
    twin,(bundle,fingerprint)=MODEL_CACHE
    raw=pd.DataFrame({"time_s":readings.time_s})
    for zone in ZONES:
        raw[f"f_{zone.lower()}_in"]=readings[f"Q_IN_{zone}"]*(1000/60)
        cols=[f"Q_SV_{zone}{k}" for k in range(8)]
        raw[f"f_{zone.lower()}_out"]=readings[cols].sum(axis=1,min_count=8)*(1000/60)
    baseline=raw.loc[raw.time_s<COMMISSION]
    test=raw.loc[raw.time_s>=COMMISSION]
    cols=["time_s","zone","alarm_start","valid","evidence_score","outside_commissioning_range","estimated_lpm"]
    try:
        log=analyze_recording(test,baseline,twin,bundle,fingerprint)[cols].copy()
        log["commissioning_failed"]=False
    except ValueError as error:
        if "commissioning pairs" not in str(error):
            raise
        log=pd.DataFrame({"time_s":np.tile(test.time_s,len(ZONES)),"zone":np.repeat(list(ZONES),len(test)),
                          "valid":False,"alarm_start":False,"evidence_score":np.nan,
                          "outside_commissioning_range":False,"estimated_lpm":np.nan,"commissioning_failed":True})
    assert len(log)==(HORIZON-COMMISSION)//DT*len(ZONES)
    assert (log.loc[log.alarm_start,"valid"]).all()
    return log,fingerprint


def task(spec, output, scratch):
    tempfile.tempdir=str(scratch)
    readings,events,audit=simulate_5s(spec,scratch)
    audit["scenario"]=spec["scenario"]
    log,fingerprint=run_model(readings)
    readings.to_parquet(output/"telemetry"/f"{spec['scenario']}.parquet",index=False,compression="zstd")
    log.to_parquet(output/"shadow"/f"{spec['scenario']}.parquet",index=False,compression="zstd")
    starts=log.loc[log.alarm_start,["zone","time_s","evidence_score"]].copy()
    starts.insert(0,"scenario",spec["scenario"])
    audit.update(valid=int(log.valid.sum()),post_rows=len(log),outside_commissioning=int(log.outside_commissioning_range.sum()),
                 commissioning_failed=bool(log.commissioning_failed.any()))
    return audit,events,starts.to_dict("records"),fingerprint


def match(events,alarms,specs):
    candidates=pd.DataFrame(alarms,columns=["scenario","zone","time_s","evidence_score"]).sort_values(
        ["scenario","zone","time_s"],ignore_index=True)
    candidates["matched_pipe"]=""
    candidates["delay_seconds"]=np.nan
    truth=pd.DataFrame(events).sort_values(["scenario","zone","eligible_onset_s","pipe"],ignore_index=True)
    truth["detected"]=False
    for idx,e in truth.loc[truth.eligible_onset_s.notna()].iterrows():
        t=e["eligible_onset_s"]
        matches=candidates.loc[candidates.scenario.eq(e["scenario"]) & candidates.zone.eq(e["zone"])
            & candidates.time_s.ge(t) & candidates.time_s.le(t+86400) & candidates.time_s.lt(e["repair_s"])
            & candidates.matched_pipe.eq("")]
        if not matches.empty:
            ix=matches.index[0]
            candidates.loc[ix,["matched_pipe","delay_seconds"]]=[e["pipe"],candidates.at[ix,"time_s"]-t]
            truth.at[idx,"detected"]=True
    n=int(truth.eligible_onset_s.notna().sum())
    tp=int(truth.detected.sum())
    fp=int(candidates.matched_pipe.eq("").sum())
    controls={}
    for label in ("normal","flush"):
        scenarios={s["scenario"] for s in specs if s["mode"]==label}
        controls[label]={"scenarios":len(scenarios),"with_alarm":len(scenarios&set(candidates.scenario))}
    report={"eligible_leaks":n,"all_physical_leaks":len(truth),"detected":tp,"unmatched_alarms":fp,
            "precision":tp/(tp+fp) if tp+fp else None,"recall":tp/n if n else None,"f1":2*tp/(n+tp+fp),
            "median_delay_seconds":float(candidates.delay_seconds.median()) if tp else None,"controls":controls}
    return report,truth,candidates


def main(args):
    source=args.scenarios.read_bytes()
    specs=[json.loads(line) for line in source.splitlines()]
    specs=[s for s in specs if s["split"]=="test"]
    assert len(specs)==48 and len({s["scenario"] for s in specs})==48
    args.output.mkdir(parents=True,exist_ok=False)
    for name in ("telemetry","shadow"):
        (args.output/name).mkdir()
    audits,events,alarms,hashes=[],[],[],set()
    with tempfile.TemporaryDirectory(prefix="epanet_5s_",dir=args.output) as scratch:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures=[pool.submit(task,s,args.output,Path(scratch)) for s in specs]
            for future in as_completed(futures):
                audit,rows,starts,sha=future.result()
                audits.append(audit)
                events.extend(rows)
                alarms.extend(starts)
                hashes.add(sha)
                print(f"{len(audits)}/{len(specs)} {audit['scenario']} completed",flush=True)
    assert len(hashes)==1 and len(events)==40
    metrics,truth,candidates=match(events,alarms,specs)
    metrics.update({
        "network":"Neighborhood24","engine":"EPANET 2.2","scenarios":len(specs),"duration_hours_per_scenario":HOURS,
        "hydraulic_step_seconds":DT,"report_interval_seconds":DT,"demand_pattern_interval_seconds":DEMAND_INTERVAL,
        "commissioning_hours":COMMISSION/3600,"linking_window_hours":24,"minimum_leak_m3h":LEAK_LIMIT,
        "native_sensor_rows":sum(a["recorded_rows"] for a in audits),
        "valid_fraction_post_commission":sum(a["valid"] for a in audits)/sum(a["post_rows"] for a in audits),
        "commissioning_failed_scenarios":sum(a["commissioning_failed"] for a in audits),
        "min_junction_pressure_m":min(a["min_pressure_m"] for a in audits),
        "max_mass_balance_error_m3h":max(a["max_balance_error_m3h"] for a in audits),
        "model_sha256":hashes.pop(),"thresholds_or_weights_changed":False,"retraining":False,
        "inserted_samples":False,"mode":"advisory_shadow",
    })
    truth.to_csv(args.output/"event_results.csv",index=False)
    candidates.to_csv(args.output/"alarm_candidates.csv",index=False)
    pd.DataFrame(audits).sort_values("scenario").to_csv(args.output/"hydraulic_audit.csv",index=False)
    (args.output/"scenarios_test.jsonl").write_text("".join(json.dumps(s)+"\n" for s in specs),encoding="utf-8")
    (args.output/"evaluation.json").write_text(json.dumps(metrics,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(metrics),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenarios",type=Path,default=ROOT/"neighborhood24/simulation/scenarios.jsonl")
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--workers",type=int,default=3)
    main(parser.parse_args())

