"""GeoPackage layers in the local EPANET coordinate system."""
import sqlite3
from contextlib import closing
import struct

def geometry(points, line=False):
    header = struct.pack("<2sBBi", b"GP", 0, 1, -1)
    wkb = struct.pack("<BI", 1, 2 if line else 1)
    if line:
        wkb += struct.pack("<I", len(points))
    return header + wkb + b"".join(struct.pack("<dd", *xy) for xy in points)


def create_base_map(path, network, sensors):
    if path.exists():
        raise FileExistsError(path)
    with closing(sqlite3.connect(path)) as db, db:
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
        def add_layer(name, kind, schema, features):
            db.execute(f"CREATE TABLE {name} (fid INTEGER PRIMARY KEY, geom {kind}, {schema})")
            db.execute("INSERT INTO gpkg_contents(table_name,data_type,identifier,srs_id) VALUES (?,'features',?,-1)",
                       (name, name))
            db.execute("INSERT INTO gpkg_geometry_columns VALUES (?,'geom',?,-1,0,0)", (name, kind))
            if features:
                placeholders = ",".join("?" for _ in range(len(features[0]) + 1))
                db.executemany(f"INSERT INTO {name} VALUES ({placeholders})",
                               [(None, *feature) for feature in features])

        lines = []
        for name, link in network.pipes():
            points = [link.start_node.coordinates, *link.vertices, link.end_node.coordinates]
            role = "feed" if name == "FEED" else "inlet" if name.startswith("IN_") else "metered_service" if name.startswith("SV_") else "distribution"
            zone = name[3] if role in ("inlet", "metered_service") else name[0] if role == "distribution" else None
            lines.append((geometry(points, True), name, zone, role))
        add_layer("pipes", "LINESTRING", "pipe_id TEXT, zone_id TEXT, role TEXT", lines)
        add_layer("pressure_sensors", "POINT", "sensor_id TEXT",
                  [(geometry([network.get_node(sensor).coordinates]), sensor) for sensor in sensors])
        add_layer("recorded_events", "POINT", "pipe_id TEXT, onset TEXT, detected INTEGER", [])
        homes = [(geometry([node.coordinates]), name, name[0], f"SV_{name[0]}{name[2:]}")
                 for name, node in network.junctions() if len(name) == 3 and name[1] == "H"]
        add_layer("homes", "POINT", "home_id TEXT, zone_id TEXT, metered_service TEXT", homes)
