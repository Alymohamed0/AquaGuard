"""Score two advisory L-TOWN replay logs and export GeoPackages in local EPANET coordinates."""
import argparse
from collections import Counter
import json
import sqlite3
import struct
from pathlib import Path

import numpy as np
import pandas as pd
import wntr

WINDOW = pd.Timedelta(hours=24)
OUTPUT = Path("outputs/ltown_shadow_comparison")
DATA = Path("BattLeDIM-master")


def score(rows, events, recovered):
    if not rows.timestamp.is_monotonic_increasing or rows.timestamp.duplicated().any():
        raise ValueError("Replay timestamps must be unique and ascending.")
    if not rows["mode"].eq("shadow").all():
        raise ValueError("Expected an advisory shadow log.")
    flags = rows.alarm_start if recovered else rows.alarm & ~rows.alarm.shift(fill_value=False)
    if (flags & ~rows.valid).any():
        raise ValueError("A candidate appeared on an invalid sample.")
    alarms = rows.loc[flags].set_index("timestamp")
    matches = {}
    for event in events.itertuples(index=False):
        for stamp in alarms.loc[event.start:min(event.start + WINDOW, event.end)].index:
            if stamp not in matches:
                matches[stamp] = event
                break
    candidates = alarms.reset_index()
    candidates["matched_pipe"] = [matches[t].pipe if t in matches else "" for t in alarms.index]
    candidates["delay_h"] = [(t - matches[t].start) / pd.Timedelta(hours=1) if t in matches else np.nan
                             for t in alarms.index]
    hits = len(matches)
    predictions = len(alarms)
    summary = {
        "mode": "shadow", "year": 2019, "window_hours": 24,
        "samples": len(rows), "valid_samples": int(rows.valid.sum()),
        "events": len(events), "matched_events": hits, "candidate_starts": predictions,
        "unmatched_starts": predictions - hits,
        "event_precision": hits / predictions if predictions else None,
        "event_recall": hits / len(events),
        "event_f1": 2 * hits / (predictions + len(events)),
        "median_delay_hours": float(candidates.delay_h.median()) if hits else None,
    }
    return summary, candidates, matches


def geometry(points, line=False):
    header = struct.pack("<2sBBi", b"GP", 0, 1, -1)
    wkb = struct.pack("<BI", 1, 2 if line else 1)
    if line:
        wkb += struct.pack("<I", len(points))
    return header + wkb + b"".join(struct.pack("<dd", *xy) for xy in points)


def export_gis(path, network, pipes, sensors, events, candidates, matches, recovered):
    if path.exists():
        raise FileExistsError(path)
    with sqlite3.connect(path) as db:
        db.executescript("""
            PRAGMA application_id = 1196444487;
            PRAGMA user_version = 10300;
            CREATE TABLE gpkg_spatial_ref_sys (
                srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
                organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
                definition TEXT NOT NULL, description TEXT
            );
            INSERT INTO gpkg_spatial_ref_sys VALUES
                ('Undefined Cartesian', -1, 'NONE', -1, 'undefined', 'Local EPANET XY'),
                ('Undefined geographic', 0, 'NONE', 0, 'undefined', NULL),
                ('WGS 84', 4326, 'EPSG', 4326,
                 'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]', NULL);
            CREATE TABLE gpkg_contents (
                table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
                identifier TEXT UNIQUE, description TEXT DEFAULT '',
                last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
                FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id)
            );
            CREATE TABLE gpkg_geometry_columns (
                table_name TEXT NOT NULL, column_name TEXT NOT NULL,
                geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL,
                z TINYINT NOT NULL, m TINYINT NOT NULL,
                PRIMARY KEY (table_name, column_name),
                FOREIGN KEY (table_name) REFERENCES gpkg_contents (table_name),
                FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys (srs_id)
            );
        """)
        middle = np.median(list(pipes.values()), axis=0)
        def add_layer(name, kind, schema, features):
            db.execute(f"CREATE TABLE {name} (fid INTEGER PRIMARY KEY, geom {kind}, {schema})")
            db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES (?,'features',?,-1)",
                       (name, name))
            db.execute("INSERT INTO gpkg_geometry_columns VALUES (?,'geom',?,-1,0,0)", (name, kind))
            if features:
                placeholders = ",".join("?" for _ in range(len(features[0]) + 1))
                db.executemany(f"INSERT INTO {name} VALUES ({placeholders})",
                               [(None, *feature) for feature in features])

        region_counts = Counter(candidates.suspected_region.dropna()) if not recovered else Counter()
        lines = []
        for pipe, link in network.pipes():
            points = [link.start_node.coordinates, *link.vertices, link.end_node.coordinates]
            x, y = pipes[pipe]
            region = ("N" if y >= middle[1] else "S") + ("E" if x >= middle[0] else "W")
            lines.append((geometry(points, True), pipe, region, region_counts.get(region) if recovered else region_counts[region]))
        add_layer("pipes", "LINESTRING", "pipe_id TEXT, quadrant TEXT, final_quadrant_candidates INTEGER", lines)
        add_layer("pressure_sensors", "POINT", "sensor_id TEXT",
                  [(geometry([network.get_node(sensor).coordinates]), sensor) for sensor in sensors])
        matched = {(e.pipe, e.start) for e in matches.values()}
        add_layer("recorded_events", "POINT", "pipe_id TEXT, onset TEXT, detected INTEGER",
                  [(geometry([pipes[e.pipe]]), e.pipe, e.start.isoformat(), int((e.pipe, e.start) in matched))
                   for e in events.itertuples(index=False)])
        if recovered:
            candidate_features = [(geometry([(r.x, r.y)]), r.timestamp.isoformat(), r.matched_pipe)
                                  for r in candidates.itertuples(index=False) if np.isfinite([r.x, r.y]).all()]
            add_layer("candidate_locations", "POINT", "timestamp TEXT, matched_pipe TEXT", candidate_features)


def main(final_root, recovery_root, output_dir):
    labels = final_root / DATA / "leakages_info.yalm"
    events = pd.read_csv(labels, header=None, skipinitialspace=True, parse_dates=["start", "end"],
                         names=["pipe", "start", "end", "diameter", "type", "peak"])
    events = events.loc[events.start.dt.year.eq(2019)].sort_values("start")
    network = wntr.network.WaterNetworkModel(str(final_root / DATA / "L-TOWN.inp"))
    pipes = {p: tuple((a + b) / 2 for a, b in zip(link.start_node.coordinates, link.end_node.coordinates))
             for p, link in network.pipes()}
    sensors = list(pd.read_csv(final_root / DATA / "2019_SCADA_Pressures.csv", sep=";", nrows=0).columns[1:])
    for root, filename, recovered in ((final_root, "final_replay.csv", False),
                                      (recovery_root, "recovered_replay.csv", True)):
        output = root / output_dir
        rows = pd.read_csv(output / filename, parse_dates=["timestamp"], low_memory=False)
        summary, candidates, matches = score(rows, events, recovered)
        if recovered:
            errors = [float(np.linalg.norm([r.x - pipes[r.matched_pipe][0], r.y - pipes[r.matched_pipe][1]]))
                      for r in candidates[candidates.matched_pipe.ne("")].itertuples(index=False)
                      if np.isfinite([r.x, r.y]).all()]
            summary["matched_location_samples"] = len(errors)
            summary["matched_location_median_error_model_units"] = float(np.median(errors)) if errors else None
        else:
            hits_with_region = candidates.loc[candidates.matched_pipe.ne("") & candidates.suspected_region.notna()]
            middle = np.median(list(pipes.values()), axis=0)
            correct = 0
            for row in hits_with_region.itertuples(index=False):
                x, y = pipes[row.matched_pipe]
                correct += row.suspected_region == (("N" if y >= middle[1] else "S") + ("E" if x >= middle[0] else "W"))
            summary["matched_region_samples"] = len(hits_with_region)
            summary["matched_correct_regions"] = int(correct)
        export_gis(output / "ltown_shadow.gpkg", network, pipes, sensors, events, candidates, matches, recovered)
        candidates.to_csv(output / "candidate_alarms.csv", index=False, mode="x")
        with (output / "evaluation.json").open("x", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, allow_nan=False)
        print(root.name, summary, flush=True)
        onset_log = output / "final_onset_raw.csv"
        if not recovered and onset_log.is_file():
            onset = pd.read_csv(onset_log, parse_dates=["timestamp"], low_memory=False)
            onset = onset.rename(columns={"new_event_alarm_start": "alarm_start"}).assign(mode="shadow")
            onset_summary, onset_candidates, _ = score(onset, events, True)
            onset_candidates.to_csv(output / "final_onset_candidates.csv", index=False, mode="x")
            with (output / "final_onset_evaluation.json").open("x", encoding="utf-8") as handle:
                json.dump(onset_summary, handle, indent=2, allow_nan=False)
            print("Final onset shadow", onset_summary, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--final-root", type=Path, required=True)
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT, help="Replay folder relative to each version.")
    args = parser.parse_args()
    if args.output_dir.is_absolute():
        parser.error("--output-dir must be relative to the version roots.")
    main(args.final_root, args.recovery_root, args.output_dir)

