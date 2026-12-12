"""Build the prototype EPANET model from the original GeoPackage."""

import argparse
import json
import sqlite3
from pathlib import Path
from tempfile import TemporaryDirectory
import warnings

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GPKG = ROOT / "gis_maquette" / "Smart_Water_Maket_v2_3.gpkg"
OUTPUT = ROOT / "outputs" / "maquette"
LPM_PER_CMS = 60_000


class MaquetteTwin:
    def __init__(self, gpkg=GPKG, pump_curve=((0, 11), (4, 8), (8, 0))):
        self.pump_curve = np.asarray(pump_curve, dtype=float)
        if (
            self.pump_curve.shape != (3, 2)
            or not np.isfinite(self.pump_curve).all()
            or self.pump_curve[0, 0] != 0
            or not (np.diff(self.pump_curve[:, 0]) > 0).all()
            or not (np.diff(self.pump_curve[:, 1]) < 0).all()
            or self.pump_curve[-1, 1] < 0
        ):
            raise ValueError("Supply three pump curve points (L/min, m), starting at zero flow.")
        connection = sqlite3.connect(Path(gpkg).resolve().as_uri() + "?mode=ro", uri=True)
        try:
            for table, order in (
                ("nodes", "node_id"), ("pipes", "pipe_id"), ("equipment", "device_id"),
                ("zones", "zone"), ("scenarios", "scenario_id"),
                ("scenario_demands", "scenario_id, node_id, start_s"),
                ("scenario_leaks", "leak_id"),
            ):
                setattr(self, table, pd.read_sql_query(f"SELECT * FROM {table} ORDER BY {order}", connection))
        finally:
            connection.close()
        nodes = self.nodes.set_index("node_id", verify_integrity=True)
        pipes = self.pipes.set_index("pipe_id", verify_integrity=True)
        equipment = self.equipment.set_index("device_id", verify_integrity=True)
        if not set(self.pipes.from_id).union(self.pipes.to_id) <= set(nodes.index):
            raise ValueError("A GIS pipe endpoint has no matching node.")
        sizes = self.pipes[["length_m", "inner_diameter_mm", "roughness_mm"]].to_numpy()
        if not np.isfinite(sizes).all() or (sizes <= 0).any():
            raise ValueError("Every GIS pipe requires positive length, inner diameter and roughness.")
        self.sensors = {}
        for zone in self.zones.itertuples():
            for side, device in (("in", zone.in_sensor), ("out", zone.out_sensor)):
                sensor = equipment.loc[device]
                upstream = pipes.loc[sensor.upstream_pipe]
                downstream = pipes.loc[sensor.downstream_pipe]
                if upstream.to_id != sensor.node_id or downstream.from_id != sensor.node_id or sensor.zone != zone.zone:
                    raise ValueError(f"GIS sensor {device} does not match the links at its node.")
                self.sensors[f"f_{zone.zone.lower()}_{side}"] = sensor

    def write_inp(self, destination, scenario_id=None, demand_scale=1.0, speed=1.0, step=5):
        """Use prescribed L/min withdrawals from the GIS scenario definitions."""
        if not np.isfinite([demand_scale, speed]).all() or min(demand_scale, speed) <= 0:
            raise ValueError("Demand scale and pump speed must be finite and positive.")
        if step <= 0 or int(step) != step:
            raise ValueError("EPANET step must be a positive whole number of seconds.")
        duration = 0
        times = np.array([0])
        if scenario_id is not None:
            scenario = self.scenarios.set_index("scenario_id").loc[scenario_id]
            duration = int(scenario.duration_s)
            if duration % step:
                raise ValueError("Scenario duration must be divisible by the simulation step.")
            times = np.arange(0, duration + step, step)
        sections = {
            key: [] for key in ("JUNCTIONS", "RESERVOIRS", "PIPES", "PUMPS", "CURVES",
                                "DEMANDS", "PATTERNS", "COORDINATES")
        }
        node_info = self.nodes.set_index("node_id")
        for node in self.nodes.itertuples():
            target = "RESERVOIRS" if node.kind in {"reservoir", "open_discharge"} else "JUNCTIONS"
            elevation = node.elevation_m + (0.1 if node.kind == "reservoir" else 0)
            sections[target].append(f"{node.node_id} {elevation:.8g}")
            sections["COORDINATES"].append(f"{node.node_id} {node.x_m} {node.y_m}")
        # P01 remains the suction line. The pump link is inserted before P02.
        sections["JUNCTIONS"].append(f"PUMP_DISCHARGE {node_info.loc['PUMP', 'elevation_m']}")
        sections["COORDINATES"].append("PUMP_DISCHARGE 0.32 0.54")
        sections["PUMPS"].append(f"PUMP_UNIT PUMP PUMP_DISCHARGE HEAD PUMP_CURVE SPEED {speed:.8g}")
        sections["CURVES"].extend(f"PUMP_CURVE {flow:g} {head:g}" for flow, head in self.pump_curve)
        leaks = self.scenario_leaks[self.scenario_leaks.scenario_id == scenario_id]
        leak_nodes = {}
        for pipe in self.pipes.itertuples():
            source = "PUMP_DISCHARGE" if pipe.pipe_id == "P02" else pipe.from_id
            target = pipe.to_id
            splits = []
            for leak in leaks[leaks.pipe_id == pipe.pipe_id].itertuples():
                if leak.leak_mode == "valve_drain":
                    leak_nodes[leak.leak_id] = source
                else:
                    fraction = float(leak.position_frac)
                    if not 0 < fraction < 1:
                        raise ValueError(f"Unsupported virtual leak fraction for {leak.leak_id}")
                    point = f"LEAK_{leak.leak_id}"
                    start, end = node_info.loc[pipe.from_id], node_info.loc[pipe.to_id]
                    x, y, elev = start[["x_m", "y_m", "elevation_m"]] + fraction * (
                        end[["x_m", "y_m", "elevation_m"]] - start[["x_m", "y_m", "elevation_m"]]
                    )
                    sections["JUNCTIONS"].append(f"{point} {elev:.8g}")
                    sections["COORDINATES"].append(f"{point} {x:.8g} {y:.8g}")
                    splits.append((fraction, point))
                    leak_nodes[leak.leak_id] = point
            left = 0.0
            for index, (right, end_node) in enumerate(sorted(splits) + [(1.0, target)]):
                if right <= left:
                    raise ValueError(f"Co-located virtual splits in {pipe.pipe_id}")
                link = pipe.pipe_id if index == 0 else f"{pipe.pipe_id}_SEG{index}"
                sections["PIPES"].append(
                    f"{link} {source} {end_node} {pipe.length_m * (right - left):.8g} "
                    f"{pipe.inner_diameter_mm:.8g} {pipe.roughness_mm:.8g} 0 {pipe.initial_status.upper()}"
                )
                source, left = end_node, right

        def withdrawal(node, name, values):
            sections["DEMANDS"].append(f"{node} 1 {name}")
            for offset in range(0, len(values), 8):
                chunk = " ".join(f"{val:.8g}" for val in values[offset:offset + 8])
                sections["PATTERNS"].append(f"{name} {chunk}")

        if scenario_id is None:
            for node in self.nodes[self.nodes.base_demand_lpm > 0].itertuples():
                withdrawal(node.node_id, f"D_{node.node_id}", [node.base_demand_lpm * demand_scale])
        else:
            demands = self.scenario_demands[self.scenario_demands.scenario_id == scenario_id]
            for node, rows in demands.groupby("node_id"):
                values = np.zeros(len(times))
                for row in rows.itertuples():
                    values[(times >= row.start_s) & (times < row.end_s)] = row.demand_lpm * demand_scale
                withdrawal(node, f"D_{node}", values)

        truth = pd.DataFrame({"time_s": times})
        for zone in self.zones.zone:
            truth[f"leak_{zone.lower()}_lpm"] = 0.0
            truth[f"observable_{zone.lower()}_lpm"] = 0.0
        truth["leak_hdr_lpm"] = 0.0
        for leak in leaks.itertuples():
            active = (times >= leak.start_s) & (times < leak.end_s)
            factors = np.ones(len(times))
            if leak.profile == "ramp":
                factors = np.clip((times - leak.start_s) / leak.ramp_s, 0, 1)
            elif leak.profile == "pulsed":
                factors = ((times - leak.start_s) % leak.pulse_period_s) < (leak.duty * leak.pulse_period_s)
            elif leak.profile != "step":
                raise ValueError(f"Unknown GIS leak profile {leak.profile}")
            flow = active * factors * leak.leak_flow_lpm
            withdrawal(leak_nodes[leak.leak_id], f"Q_{leak.leak_id}", flow)
            truth[f"leak_{leak.zone.lower()}_lpm"] += flow
            if leak.sensor_coverage == "detectable_in_zone":
                truth[f"observable_{leak.zone.lower()}_lpm"] += flow

        sections["OPTIONS"] = ["UNITS LPM", "HEADLOSS D-W", "ACCURACY 0.00001", "UNBALANCED STOP"]
        timestep = f"00:{step // 60:02}:{step % 60:02}"
        sections["TIMES"] = [
            f"DURATION {duration // 3600}:{(duration // 60) % 60:02}:{duration % 60:02}",
            f"HYDRAULIC TIMESTEP {timestep}", f"REPORT TIMESTEP {timestep}", f"PATTERN TIMESTEP {timestep}",
        ]
        sections["END"] = []
        Path(destination).write_text(
            "; AquaGuard GIS digital twin. Pump curve and tank head are uncalibrated assumptions.\n"
            + "\n".join(f"[{key}]\n" + "\n".join(rows) for key, rows in sections.items()) + "\n",
            encoding="ascii",
        )
        return truth

    def simulate(self, scenario_id, demand_scale=1.0, speed=1.0, step=5):
        import wntr

        with TemporaryDirectory() as directory:
            prefix = Path(directory) / "hydraulics"
            inp = prefix.with_suffix(".inp")
            truth = self.write_inp(inp, scenario_id, demand_scale, speed, step)
            with warnings.catch_warnings():
                # WNTR emits this on reading OPTIONS before it reads D-W pipe data.
                warnings.filterwarnings("ignore", message="Changing the headloss formula from H-W to D-W.*")
                model = wntr.network.WaterNetworkModel(str(inp))
                result = wntr.sim.EpanetSimulator(model).run_sim(
                    file_prefix=str(prefix), convergence_error=True
                )
        by_link = result.link["flowrate"]
        if not np.array_equal(by_link.index, truth.time_s):
            raise ValueError(f"EPANET returned an incomplete series for {scenario_id}")
        sensors = pd.DataFrame({"time_s": truth.time_s})
        for channel, sensor in self.sensors.items():
            # The first segment of the outgoing link starts at the sensor even
            # when a virtual leak subdivides it farther downstream.
            sensors[channel] = by_link[sensor.downstream_pipe].to_numpy() * LPM_PER_CMS
        pressure = result.node["pressure"].drop(columns=["TANK", "A_DRAIN", "B_DRAIN", "C_DRAIN"])
        # The illustrative suction line can operate below atmospheric pressure.
        min_pressure = pressure.drop(columns="PUMP").min().min()
        if not np.isfinite(sensors.to_numpy()).all() or not np.isfinite(min_pressure) or min_pressure < -0.01:
            raise ValueError(f"Invalid downstream hydraulic solution for {scenario_id}: {min_pressure:.3f} m")
        for zone in self.zones.itertuples():
            key = zone.zone.lower()
            sensors[f"head_{key}_leak_m"] = result.node["pressure"][zone.leak_node].to_numpy()
        return sensors, truth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--pump-curve", type=Path, help="JSON array of three measured [L/min, m] points.")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    twin = MaquetteTwin(**({"pump_curve": json.loads(args.pump_curve.read_text())} if args.pump_curve else {}))
    twin.write_inp(args.output / "AquaGuard_Maquette.inp")
    print(args.output / "AquaGuard_Maquette.inp")
