"""Build a 24-home network, simulate EPANET scenarios, and record realistic SCADA."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile

import numpy as np
import pandas as pd
import wntr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "augmentation/src"))
sys.path.insert(0, str(ROOT / "src"))
from ltown_aug.engine import emitter_coeff_cmh, run_hydraulics
from ltown_aug.scada import apply_scada
from compare_ltown_shadow import export_gis, geometry

DT = 300
HOURS = 48
ROWS = HOURS * 12
WARM = 12 * 12
ZONES = ("A", "B", "C")
DEMANDS = {"train": 96, "validation": 48, "test": 48}
SPLIT_PIPES = {"train": (0, 2, 4, 6), "validation": (1, 5), "test": (3, 7)}
SHAPES = ("normal", "abrupt", "gradual", "intermittent", "double", "flush")
SENSORS = ["P_HUB"] + [f"P_{z}M{k}" for z in ZONES for k in (2, 6)]
INLETS = [f"IN_{z}" for z in ZONES]
SERVICES = [f"SV_{z}{i}" for z in ZONES for i in range(8)]
FLOW_LINKS = INLETS + SERVICES


def daily_shape(hour):
    return .25 + 1.2 * np.exp(-((hour - 7.0) / 2.0)**2) + .92 * np.exp(-((hour - 19.) / 2.7)**2)


def build(scenario=None):
    model = wntr.network.WaterNetworkModel()
    model.options.time.duration = HOURS * 3600 - DT
    model.options.time.report_timestep = DT
    model.options.time.pattern_timestep = DT
    model.options.time.hydraulic_timestep = DT
    model.options.hydraulic.headloss = "D-W"
    model.options.hydraulic.accuracy = 1e-6
    time = np.arange(ROWS) / 12
    if scenario:
        rng = np.random.default_rng(scenario["seed"])
        pressure = scenario["head"]
        model.add_pattern("source_head", (1 + .015*np.sin(time*np.pi/12)
                                          + .009*np.sin(time*np.pi/2 + rng.uniform(0,6))).tolist())
        model.add_reservoir("SOURCE", pressure, "source_head", coordinates=(-65, 135))
    else:
        model.add_reservoir("SOURCE", 37., coordinates=(-65, 135))
    model.add_junction("HUB", elevation=2, coordinates=(0,135))
    model.add_pipe("FEED", "SOURCE", "HUB", length=65, diameter=.10, roughness=.00002)
    layout = [(0,0),(45,0),(90,0),(90,35),(90,70),(45,70),(0,70),(0,35)]
    leak_nodes = []
    for z_i,z in enumerate(ZONES):
        y_offset = 135 + 120*(z_i-1)
        for i,(dx,dy) in enumerate(layout):
            x,y=60+dx,y_offset+dy
            main=f"{z}M{i}"
            home=f"{z}H{i}"
            elevation=2+(.016*x+.009*y)
            main_pattern=None
            main_demand=0.
            if scenario and scenario["mode"]=="flush" and main==scenario["flush_node"]:
                flush = (time >= scenario["onset"]) & (time < scenario["onset"] + scenario["flush_hours"])
                model.add_pattern("flushing",flush.astype(float).tolist())
                main_pattern="flushing"
                main_demand=scenario["flush_rate"]/3600
            model.add_junction(main,base_demand=main_demand,demand_pattern=main_pattern,elevation=elevation,coordinates=(x,y))
            pat=None
            if scenario:
                offset=rng.normal(0,.65)
                demand=daily_shape((time+offset)%24)*rng.uniform(.55,1.45)
                demand*=rng.uniform(.76,1.25)*scenario["demand_scale"]
                demand*=1+.12*np.sin(time*np.pi/12+rng.uniform(0,6))
                demand=np.maximum(demand+rng.normal(0,.22,ROWS), .045)
                for _ in range(int(rng.integers(4,11))):
                    lo=int(rng.integers(0,ROWS-5))
                    demand[lo:lo+int(rng.integers(1,6))]+=rng.uniform(2,14)
                model.add_pattern("D_"+home,demand.tolist())
                pat="D_"+home
            sx,sy=(x-9,y) if dx==0 else ((x+9,y) if dx==90 else (x,y+(-9 if dy==0 else 9)))
            model.add_junction(home,base_demand=.031/3600,demand_pattern=pat,elevation=elevation+.6,coordinates=(sx,sy))
            model.add_pipe(f"SV_{z}{i}",main,home,length=9,diameter=.020,roughness=.000015)
        start=model.get_node(f"{z}M0").coordinates
        model.add_pipe(f"IN_{z}","HUB",f"{z}M0",length=float(np.hypot(start[0],start[1]-135)),
                       diameter=.065,roughness=.00002)
        for i in range(8):
            node1,node2=f"{z}M{i}",f"{z}M{(i+1)%8}"
            p1,p2=(model.get_node(n).coordinates for n in (node1,node2))
            length=float(np.linalg.norm(np.array(p1)-p2))
            pid=f"{z}R{i}"
            leaks = scenario["leaks"] if scenario else []
            diameter=.050 if i%2==0 else .045
            if pid in [leak["pipe"] for leak in leaks]:
                middle=tuple((np.array(p1)+p2)/2)
                name="LK_"+pid
                elev=np.mean([model.get_node(n).elevation for n in (node1,node2)])
                model.add_junction(name,elevation=float(elev),coordinates=middle)
                model.add_pipe(pid,node1,name,length=length/2,diameter=diameter,roughness=.00002)
                model.add_pipe(pid+"_2",name,node2,length=length/2,diameter=diameter,roughness=.00002)
                leak_nodes.append(name)
            else:
                model.add_pipe(pid,node1,node2,length=length,diameter=diameter,roughness=.00002)
    return model,leak_nodes


def design(split,i):
    rng=np.random.default_rng({"train":24101,"validation":24421,"test":24821}[split]+i)
    mode=SHAPES[i%len(SHAPES)]
    onset=float(rng.integers(18*12,31*12)/12)
    spec={"scenario":f"{split}-{i:03}","seed":int(rng.integers(10000,2**31)),"split":split,
          "mode":mode,"onset":onset,"head":float(rng.uniform(32,43)),
          "demand_scale":float(rng.uniform(.8,1.25)),"leaks":[]}
    choices=list(rng.permutation(ZONES))
    if mode=="flush":
        spec.update(flush_node=f"{choices[0]}M{int(rng.integers(1,8))}",
                    flush_hours=float(rng.integers(3,13)/12),flush_rate=float(rng.uniform(.25,.95)))
    elif mode!="normal":
        for j in range(2 if mode=="double" else 1):
            zone=choices[j]
            start=onset+float(j*rng.integers(1,15)/12)
            typ=mode if mode!="double" else ("abrupt" if j==0 else "gradual")
            stop=min(47.75,start+float(rng.uniform(5,22)))
            spec["leaks"].append({"pipe":zone+"R"+str(rng.choice(SPLIT_PIPES[split])),"zone":zone,"onset":start,
                "stop":stop,"type":typ,"diameter_mm":float(rng.uniform(1.25,5.0)),"growth_h":float(rng.uniform(1,6))})
    return spec


def simulate(spec, temp):
    model,nodes=build(spec)
    path=temp/"scenario.inp"
    wntr.network.write_inpfile(model,str(path),units="CMH",version=2.2)
    definition={"LK_"+l["pipe"]:l for l in spec["leaks"]}
    def coeff(seconds):
        t=seconds/3600
        result=[]
        for node in nodes:
            l=definition[node]
            elapsed=t-l["onset"]
            f=0.
            if 0<=elapsed and t<l["stop"]:
                f=min(1.,elapsed/l["growth_h"])**2 if l["type"]=="gradual" else 1.
                if l["type"]=="intermittent" and elapsed%2.5>=1.5:
                    f=0.
            result.append(emitter_coeff_cmh(np.pi*(l["diameter_mm"]/1000)**2/4*f,.70))
        return result
    result=run_hydraulics(str(path),pressure_nodes=[c[2:] for c in SENSORS],flow_links=FLOW_LINKS,
        level_nodes=[],junction_names=list(model.junction_name_list),reservoir_links=["FEED"],tank_node=None,
        leak_nodes=nodes,leak_coeff_fn=coeff,report_step_s=DT)
    if not np.array_equal(result.times_s,np.arange(ROWS)*DT):
        raise RuntimeError(f"EPANET timestamps incomplete: {spec['scenario']}")
    pressure_min=float(result.min_junction_pressure.min())
    balance=float(np.max(np.abs(result.mass_balance_err)))
    if pressure_min<12 or balance>.005 or result.warnings:
        raise RuntimeError(f"Hydraulic validation failed in {spec['scenario']}: {pressure_min}, {balance}, {result.warnings}")
    frame=pd.DataFrame(np.column_stack((result.pressure,result.flow)),columns=SENSORS+["Q_"+p for p in FLOW_LINKS])
    frame["step"]=np.arange(ROWS)
    cfg={"enabled":True,"quantization":.001,
         "pressure":{"noise_std":.025,"noise_phi":.85,"dropout_rate":.005,"dropout_max_steps":9,"quantization":.01},
         "flow":{"noise_std":.004,"noise_phi":.60,"multiplicative_std":.015,
                 "dropout_rate":.0015,"dropout_max_steps":6}}
    noisy,mask,_=apply_scada(frame,cfg,spec["seed"])
    rng=np.random.default_rng(spec["seed"]+31)
    for col in ["Q_"+p for p in FLOW_LINKS]:
        noisy[col]=noisy[col]*(1+rng.normal(0,.022))+rng.normal(0,.002)
    if spec["mode"] in ("normal","flush") and spec["seed"]%2==0:
        z=ZONES[spec["seed"]%3]
        step=int((18+spec["seed"]%13)*12)
        noisy.loc[step:step+24,"Q_IN_"+z]+=.045
    noisy.insert(0,"scenario",spec["scenario"])
    noisy.insert(1,"split",spec["split"])
    labels=[]
    for j,node in enumerate(nodes):
        l=definition[node]
        rate=np.where(np.fromiter((coeff(t)[j] for t in result.times_s),dtype=float)>0,result.leak_flow[:,j],0.)
        eligible=np.flatnonzero(rate>=.10)
        labels.append({"scenario":spec["scenario"],"split":spec["split"],"pipe":l["pipe"],"zone":l["zone"],"type":l["type"],
            "physical_onset_step":round(l["onset"]*12),"repair_step":int(np.ceil(l["stop"]*12)),
            "start_step":int(eligible[0]) if len(eligible) else None,"peak_m3h":float(rate.max())})
    return noisy,labels,pressure_min,balance


def gis(output,network):
    mids={i:tuple((a+b)/2 for a,b in zip(p.start_node.coordinates,p.end_node.coordinates)) for i,p in network.pipes()}
    path=output/"Neighborhood24.gpkg"
    export_gis(path,network,mids,[c[2:] for c in SENSORS],pd.DataFrame(columns=["pipe","start"]),
               pd.DataFrame(columns=["suspected_region"]),{},False)
    with sqlite3.connect(path) as db:
        db.execute("ALTER TABLE pipes ADD COLUMN zone_id TEXT")
        db.execute("ALTER TABLE pipes ADD COLUMN role TEXT")
        for name in mids:
            role="feed" if name=="FEED" else "inlet" if name.startswith("IN_") else "metered_service" if name.startswith("SV_") else "distribution"
            zone=name[3] if role in ("inlet","metered_service") else name[0] if role=="distribution" else None
            db.execute("UPDATE pipes SET zone_id=?,role=? WHERE pipe_id=?",(zone,role,name))
        db.execute("CREATE TABLE homes (fid INTEGER PRIMARY KEY, geom POINT, home_id TEXT, zone_id TEXT, metered_service TEXT)")
        db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES ('homes','features','homes',-1)")
        db.execute("INSERT INTO gpkg_geometry_columns VALUES ('homes','geom','POINT',-1,0,0)")
        db.executemany("INSERT INTO homes(geom,home_id,zone_id,metered_service) VALUES (?,?,?,?)",
            [(geometry([network.get_node(f"{z}H{i}").coordinates]),f"{z}H{i}",z,f"SV_{z}{i}") for z in ZONES for i in range(8)])


def main(output):
    output.mkdir(parents=True,exist_ok=False)
    network,_=build()
    wntr.network.write_inpfile(network,str(output/"Neighborhood24.inp"),units="CMH",version=2.2)
    gis(output,network)
    specs,labels,records,hydraulics=[],[],[],[]
    with tempfile.TemporaryDirectory(prefix="neighborhood24_") as tmp:
        for split,count in DEMANDS.items():
            for i in range(count):
                s=design(split,i)
                data,events,min_pressure,max_balance=simulate(s,Path(tmp))
                specs.append(s)
                records.append(data)
                labels.extend(events)
                hydraulics.append({"scenario":s["scenario"],"split":split,"minimum_pressure_m":min_pressure,
                                   "maximum_balance_error_m3h":max_balance})
            print(split,count,flush=True)
    pd.concat(records,ignore_index=True).to_parquet(output/"telemetry.parquet",index=False,compression="zstd")
    pd.DataFrame(labels).to_csv(output/"leaks.csv",index=False)
    pd.DataFrame(hydraulics).to_csv(output/"hydraulic_audit.csv",index=False)
    with (output/"scenarios.jsonl").open("x",encoding="utf-8") as handle:
        for s in specs:
            handle.write(json.dumps(s)+"\n")
    pipe_sets={split:{l["pipe"] for l in labels if l["split"]==split} for split in DEMANDS}
    assert all(not pipe_sets[a]&pipe_sets[b] for a in DEMANDS for b in DEMANDS if a!=b)
    audit={"engine":"EPANET 2.2", "homes":24,"zones":3,"pipes":len(network.pipe_name_list),
           "counts":DEMANDS,"scenario_modes":dict(Counter(s["mode"] for s in specs)),"rows":len(records)*ROWS,
           "sample_interval_seconds":DT,"min_pressure_m":min(r["minimum_pressure_m"] for r in hydraulics),
           "max_mass_balance_error_m3h":max(r["maximum_balance_error_m3h"] for r in hydraulics),
           "split_pipes":{split:sorted(pipes) for split,pipes in pipe_sets.items()}}
    (output/"simulation_audit.json").write_text(json.dumps(audit,indent=2)+"\n",encoding="utf-8")
    print(audit,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    main(parser.parse_args().output)

