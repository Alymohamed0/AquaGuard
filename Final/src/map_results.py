"""Add held-out EPANET test events to a copy of the local neighborhood GeoPackage."""
import argparse
from pathlib import Path
import shutil
import sqlite3
from contextlib import closing

import pandas as pd
import wntr

from network_gis import geometry


def export(data, results):
    target=results/"Neighborhood24_Shadow.gpkg"
    if target.exists():
        raise FileExistsError(target)
    shutil.copyfile(data/"Neighborhood24.gpkg",target)
    network=wntr.network.WaterNetworkModel(str(data/"Neighborhood24.inp"))
    events=pd.read_csv(results/"event_results.csv")
    with closing(sqlite3.connect(target)) as db, db:
        db.execute("ALTER TABLE recorded_events ADD COLUMN scenario TEXT")
        db.execute("ALTER TABLE recorded_events ADD COLUMN leak_type TEXT")
        db.execute("ALTER TABLE recorded_events ADD COLUMN eligible INTEGER")
        db.execute("ALTER TABLE recorded_events ADD COLUMN peak_m3h REAL")
        db.execute("ALTER TABLE recorded_events ADD COLUMN zone_id TEXT")
        db.execute("UPDATE gpkg_contents SET identifier='held_out_leak_events' WHERE table_name='recorded_events'")
        for e in events.itertuples(index=False):
            pipe=network.get_link(e.pipe)
            xy=tuple((a+b)*.5 for a,b in zip(pipe.start_node.coordinates,pipe.end_node.coordinates))
            db.execute("INSERT INTO recorded_events (geom,pipe_id,onset,detected,scenario,leak_type,eligible,peak_m3h,zone_id) VALUES (?,?,?,?,?,?,?,?,?)",
                       (geometry([xy]),e.pipe,f"{e.physical_onset_step*5} min",int(e.detected),
                        e.scenario,e.type,int(pd.notna(e.start_step)),e.peak_m3h,e.zone))
        assert db.execute("PRAGMA integrity_check").fetchone()==("ok",)
        assert db.execute("SELECT count(*) FROM recorded_events").fetchone()[0]==len(events)
        assert db.execute("SELECT sum(detected) FROM recorded_events").fetchone()[0]==int(events.detected.sum())
        assert db.execute("PRAGMA foreign_key_check").fetchall()==[]


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--results",type=Path,required=True)
    args=parser.parse_args()
    export(args.data,args.results)

