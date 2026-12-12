"""Build a 100-home EPANET network and generate one reproducible dataset."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sqlite3
import struct
import tempfile

import numpy as np
import pandas as pd
import wntr

from hydraulic_engine import emitter_coeff_cmh, run_hydraulics
from sensor_noise import apply_scada

ZONES = ("A", "B", "C", "D")
HOMES = 25
STEP = 300
HOURS = 48
ROWS = HOURS * 3600 // STEP
MODES = ("normal", "abrupt", "gradual", "intermittent", "two_leaks", "flushing")
SIZES = {"train": 72, "validation": 24, "test": 36}
SEEDS = {"train": 226400, "validation": 379601, "test": 981741}
PRESSURES = ["HUB"] + [f"{z}_M{n:02d}" for z in ZONES for n in (6, 23)]
FLOW_LINKS = [f"IN_{z}" for z in ZONES] + [f"SV_{z}{n:02d}" for z in ZONES for n in range(25)]


def pipe_layout():
    edges = [(i, i+1) for i in range(HOMES) if i%5 < 4]
    edges.extend((i, i+5) for i in range(20) if i%5 in (0,2,4))
    return edges


def scenario(split, index):
    rng = np.random.default_rng(SEEDS[split]+index)
    mode = MODES[index%len(MODES)]
    zone_order = list(rng.permutation(ZONES))
    start = int(rng.integers(168, 362))
    sizes = dict(train=(.95,4.4), validation=(1.,4.6), test=(.9,4.7))
    spec = {"scenario":f"{split}-{index:03}", "split":split, "mode":mode,
            "seed":int(rng.integers(10000,2**31)), "source_head_m":float(rng.uniform(37,48)),
            "demand_scale":float(rng.uniform(.70,1.34)), "leaks":[]}
    if mode == "flushing":
        spec["flush"] = {"node":f"{zone_order[0]}_M{int(rng.integers(HOMES)):02d}",
                         "start":start,"length":int(rng.integers(6,22)),"flow_m3h":float(rng.uniform(.25,1.1))}
    if mode in ("abrupt","gradual","intermittent","two_leaks"):
        for j in range(2 if mode=="two_leaks" else 1):
            zone=zone_order[j]
            edge=int(rng.choice(np.arange(len(pipe_layout()))[np.arange(len(pipe_layout()))%3==("train","validation","test").index(split)]))
            begin=start+j*int(rng.integers(1,24))
            spec["leaks"].append({"zone":zone,"pipe":f"{zone}_P{edge:02d}","edge":edge,"start":begin,
                                  "stop":min(ROWS-1,begin+int(rng.integers(27,216))),
                                  "type":("abrupt","gradual")[j] if mode=="two_leaks" else mode,
                                  "diameter_mm":float(rng.uniform(*sizes[split])),"growth_steps":int(rng.integers(12,70))})
    return spec


def network(spec=None):
    model=wntr.network.WaterNetworkModel()
    model.options.time.duration=HOURS*3600-STEP
    model.options.time.hydraulic_timestep=STEP
    model.options.time.pattern_timestep=STEP
    model.options.time.report_timestep=STEP
    model.options.hydraulic.headloss="D-W"
    model.options.hydraulic.accuracy=1e-6
    links={}
    phases=np.arange(ROWS)/12
    if spec:
        rng=np.random.default_rng(spec["seed"])
        model.add_pattern("SUPPLY",(1+.025*np.sin(phases*np.pi/12)+.012*np.sin(phases*np.pi/4+rng.uniform(0,6))).tolist())
        model.add_reservoir("SOURCE",spec["source_head_m"],"SUPPLY",coordinates=(-100,170))
    else:
        model.add_reservoir("SOURCE",42.,coordinates=(-100,170))
    model.add_junction("HUB",elevation=3,coordinates=(0,170))
    model.add_pipe("FEED","SOURCE","HUB",length=100,diameter=.125,roughness=.000025)
    links["FEED"]=("","feed")
    holes={}
    origins=[(90,30),(90,355),(425,30),(425,355)]
    flush=(spec or {}).get("flush",{})
    leak_map={event["pipe"]:event for event in (spec or {}).get("leaks",[])}
    for zone,(x0,y0) in zip(ZONES,origins):
        for i in range(HOMES):
            x=x0+(i%5)*53
            y=y0+(i//5)*52
            height=3.5+x*.009+y*.006+.3*np.sin(i)
            main=f"{zone}_M{i:02d}"
            home=f"{zone}_H{i:02d}"
            p=None
            q=0.
            if main==flush.get("node"):
                active=np.arange(ROWS)
                model.add_pattern("FLUSH",((active>=flush["start"])&(active<flush["start"]+flush["length"])).astype(float).tolist())
                p="FLUSH"
                q=flush["flow_m3h"]/3600
            model.add_junction(main,base_demand=q,demand_pattern=p,elevation=height,coordinates=(x,y))
            pattern=None
            if spec:
                clock=(phases+rng.normal(0,.65))%24
                gain=(.25+1.1*np.exp(-((clock-7.2)/2)**2)+.95*np.exp(-((clock-19)/2.6)**2))
                gain*=spec["demand_scale"]*rng.uniform(.60,1.45)*(1+.10*np.sin(phases*np.pi/12+rng.uniform(0,6)))
                gain=np.maximum(gain+rng.normal(0,.22,ROWS),.045)
                for _ in range(int(rng.integers(5,12))):
                    j=int(rng.integers(ROWS-6))
                    gain[j:j+int(rng.integers(1,6))]+=rng.uniform(1.3,12.)
                pattern=f"D_{home}"
                model.add_pattern(pattern,gain.tolist())
            model.add_junction(home,base_demand=.029/3600,demand_pattern=pattern,elevation=height+.5,coordinates=(x+8,y+9))
            p=f"SV_{zone}{i:02d}"
            model.add_pipe(p,main,home,length=13.,diameter=.020,roughness=.000015)
            links[p]=(zone,"metered_service")
        inlet=f"IN_{zone}"
        entrance=f"{zone}_M00"
        length=float(np.linalg.norm(np.array(model.get_node(entrance).coordinates)-[0,170]))
        model.add_pipe(inlet,"HUB",entrance,length=length,diameter=.085,roughness=.000024)
        links[inlet]=(zone,"metered_inlet")
        for idx,(i,j) in enumerate(pipe_layout()):
            name=f"{zone}_P{idx:02d}"
            start=f"{zone}_M{i:02d}"
            end=f"{zone}_M{j:02d}"
            a,b=model.get_node(start),model.get_node(end)
            length=float(np.linalg.norm(np.array(a.coordinates)-b.coordinates))
            diameter=.055 if idx%4==0 else .047
            if name in leak_map:
                hole="LEAK_"+name
                model.add_junction(hole,elevation=(a.elevation+b.elevation)/2,
                                   coordinates=tuple((np.array(a.coordinates)+b.coordinates)/2))
                model.add_pipe(name,start,hole,length=length*.5,diameter=diameter,roughness=.000025)
                model.add_pipe(name+"_B",hole,end,length=length*.5,diameter=diameter,roughness=.000025)
                holes[hole]=leak_map[name]
            else:
                model.add_pipe(name,start,end,length=length,diameter=diameter,roughness=.000025)
            links[name]=(zone,"distribution")
    return model,links,holes


def simulate(task):
    spec, scratch = task
    tempfile.tempdir=str(scratch)
    model,_,holes=network(spec)
    def coefficients(seconds):
        step=seconds//STEP
        values=[]
        for event in holes.values():
            age=step-event["start"]
            f=0.
            if age>=0 and step<event["stop"]:
                f=min(1.,age/event["growth_steps"])**2 if event["type"]=="gradual" else 1.
                if event["type"]=="intermittent" and age%30>=18:
                    f=0.
            values.append(emitter_coeff_cmh(np.pi*(event["diameter_mm"]/1000)**2/4*f,.70))
        return values
    with tempfile.TemporaryDirectory(dir=scratch) as temp:
        path=Path(temp)/"scenario.inp"
        wntr.network.write_inpfile(model,str(path),units="CMH",version=2.2)
        res=run_hydraulics(str(path),pressure_nodes=PRESSURES,flow_links=FLOW_LINKS,level_nodes=[],
            junction_names=list(model.junction_name_list),reservoir_links=["FEED"],tank_node=None,
            leak_nodes=list(holes),leak_coeff_fn=coefficients,report_step_s=STEP,check_every_steps=12)
    assert np.array_equal(res.times_s,np.arange(ROWS)*STEP)
    pressure=float(res.min_junction_pressure.min())
    balance=float(np.abs(res.mass_balance_err).max())
    if pressure < 12 or balance > .005 or res.warnings:
        raise RuntimeError(f"Hydraulic check failed for {spec['scenario']}: {pressure}, {balance}, {res.warnings}")
    table=pd.DataFrame(np.column_stack([res.pressure,res.flow]).astype("float32"),
        columns=["P_"+p for p in PRESSURES]+["Q_"+p for p in FLOW_LINKS])
    table["step"]=np.arange(ROWS,dtype="int16")
    noise={"enabled":True,"quantization":.001,
        "flow":{"noise_std":.0035,"noise_phi":.60,"multiplicative_std":.018,"dropout_rate":.0025,
                "dropout_min_steps":1,"dropout_max_steps":8},
        "pressure":{"noise_std":.035,"noise_phi":.85,"dropout_rate":.006,"dropout_max_steps":10,"quantization":.01}}
    table,_,_=apply_scada(table,noise,spec["seed"])
    rng=np.random.default_rng(spec["seed"]+73)
    for name in FLOW_LINKS:
        col="Q_"+name
        table[col]=(table[col]*(1+rng.normal(0,.025))+rng.normal(0,.002)).astype("float32")
    for i,name in enumerate(PRESSURES):
        col="P_"+name
        table[col]=table[col].astype("float32")
    if spec["mode"] in ("normal","flushing") and spec["seed"]%3==0:
        z=ZONES[spec["seed"]%4]
        a=220+spec["seed"]%120
        table.loc[a:a+27,"Q_IN_"+z]+=.06
    table=table.copy()
    table.insert(0,"scenario",spec["scenario"])
    table.insert(1,"split",spec["split"])
    truth=[]
    for j,event in enumerate(holes.values()):
        enabled=np.fromiter((coefficients(t)[j]>0 for t in res.times_s),dtype=bool,count=ROWS)
        rates=np.where(enabled,res.leak_flow[:,j],0.)
        qualified=np.flatnonzero(rates>=.12)
        truth.append({"scenario":spec["scenario"],"split":spec["split"],"zone":event["zone"],"pipe":event["pipe"],
                      "type":event["type"],"physical_start":event["start"],"repair":event["stop"],
                      "start":int(qualified[0]) if len(qualified) else None,"peak_m3h":float(rates.max())})
    return table,truth,{"scenario":spec["scenario"],"min_pressure_m":pressure,"max_mass_balance_m3h":balance}


def wkb(xy,line=False):
    header=struct.pack("<2sBBiBI",b"GP",0,1,-1,1,2 if line else 1)
    if line:
        header+=struct.pack("<I",len(xy))
    return header+b"".join(struct.pack("<dd",*point) for point in xy)


def export_gis(model,links,path):
    with sqlite3.connect(path) as db:
        db.executescript("""
        PRAGMA application_id=1196444487;
        PRAGMA user_version=10300;
        CREATE TABLE gpkg_spatial_ref_sys(srs_name TEXT NOT NULL,srs_id INTEGER PRIMARY KEY,
          organization TEXT NOT NULL,organization_coordsys_id INTEGER NOT NULL,definition TEXT NOT NULL,description TEXT);
        INSERT INTO gpkg_spatial_ref_sys VALUES ('Undefined Cartesian',-1,'NONE',-1,'undefined','EPANET local metres'),
          ('Undefined geographic',0,'NONE',0,'undefined',NULL),
          ('WGS 84',4326,'EPSG',4326,'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433]]',NULL);
        CREATE TABLE gpkg_contents(table_name TEXT PRIMARY KEY,data_type TEXT NOT NULL,identifier TEXT UNIQUE,
          description TEXT DEFAULT '',last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
          min_x DOUBLE,min_y DOUBLE,max_x DOUBLE,max_y DOUBLE,srs_id INTEGER);
        CREATE TABLE gpkg_geometry_columns(table_name TEXT NOT NULL,column_name TEXT NOT NULL,geometry_type_name TEXT NOT NULL,
          srs_id INTEGER NOT NULL,z TINYINT NOT NULL,m TINYINT NOT NULL,PRIMARY KEY(table_name,column_name));
        """)
        def layer(name,kind,columns,rows):
            db.execute(f"CREATE TABLE {name}(fid INTEGER PRIMARY KEY, geom {kind}, {columns})")
            db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES(?,'features',?,-1)",(name,name))
            db.execute("INSERT INTO gpkg_geometry_columns VALUES(?,'geom',?,-1,0,0)",(name,kind))
            binds=",".join("?" for _ in rows[0])
            db.executemany(f"INSERT INTO {name} VALUES(NULL,{binds})",rows)
        layer("homes","POINT","home_id TEXT, zone_id TEXT, service_meter TEXT",
            [(wkb([model.get_node(f"{z}_H{i:02d}").coordinates]),f"{z}_H{i:02d}",z,f"SV_{z}{i:02d}")
             for z in ZONES for i in range(HOMES)])
        layer("pipes","LINESTRING","pipe_id TEXT,zone_id TEXT,role TEXT,length_m REAL,diameter_mm REAL",
              [(wkb([p.start_node.coordinates,p.end_node.coordinates],True),name,*links[name],p.length,p.diameter*1000)
               for name,p in model.pipes()])
        layer("pressure_sensors","POINT","sensor_id TEXT",
            [(wkb([model.get_node(n).coordinates]),n) for n in PRESSURES])
    db.close()


def generate(output, stage, workers):
    root=output.resolve()
    out=root/"data"/stage
    if out.exists():
        raise FileExistsError(out)
    if stage=="shadow_test" and not (root/"model/frozen_policy.json").is_file():
        raise ValueError("Freeze the development model and alarm policy before generating the test batch.")
    out.mkdir(parents=True)
    if stage=="development":
        spec,links,_=network()
        (root/"gis").mkdir(exist_ok=False)
        wntr.network.write_inpfile(spec,str(root/"gis/Neighborhood100.inp"),units="CMH",version=2.2)
        export_gis(spec,links,root/"gis/Neighborhood100.gpkg")
    splits=("train","validation") if stage=="development" else ("test",)
    specs=[scenario(s,i) for s in splits for i in range(SIZES[s])]
    runs,events,audits=[],[],[]
    with tempfile.TemporaryDirectory(prefix="epanet_",dir=root) as scratch:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i,(rows,truth,audit) in enumerate(pool.map(simulate,[(s,Path(scratch)) for s in specs]),1):
                runs.append(rows)
                events.extend(truth)
                audits.append(audit)
                if i%12==0:
                    print(stage,i,len(specs),flush=True)
    pd.concat(runs,ignore_index=True).to_parquet(out/"telemetry.parquet",index=False,compression="zstd")
    pd.DataFrame(events).to_csv(out/"leaks.csv",index=False)
    pd.DataFrame(audits).to_csv(out/"hydraulic_audit.csv",index=False)
    (out/"scenarios.jsonl").write_text("".join(json.dumps(s)+"\n" for s in specs),encoding="utf-8")
    report={"dataset":stage,"rows":len(specs)*ROWS,"scenarios_by_split":dict(Counter(s["split"] for s in specs)),
        "scenario_modes":dict(Counter(s["mode"] for s in specs)),"physical_leaks":len(events),"epanet":"2.2",
        "record_seconds":STEP,"hours_per_scenario":HOURS,
        "min_pressure_m":min(r["min_pressure_m"] for r in audits),
        "max_mass_balance_m3h":max(r["max_mass_balance_m3h"] for r in audits),
        "leak_pipes_by_split":{s:sorted({e["pipe"] for e in events if e["split"]==s}) for s in splits}}
    if stage=="shadow_test":
        report["frozen_policy_before_generation_sha256"]=hashlib.sha256((root/"model/frozen_policy.json").read_bytes()).hexdigest()
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--stage",choices=("development","shadow_test"),required=True)
    parser.add_argument("--workers",type=int,default=3)
    args=parser.parse_args()
    generate(args.root,args.stage,args.workers)

