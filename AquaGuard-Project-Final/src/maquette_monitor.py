"""Causal mass-balance monitoring for simulated or measured prototype telemetry."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd

from maquette_twin import MaquetteTwin, OUTPUT


@dataclass(frozen=True)
class MonitorSettings:
    threshold_lpm: float = 0.12
    alpha: float = 0.4
    persist: int = 2

    def __post_init__(self):
        if not (
            np.isfinite(self.threshold_lpm) and self.threshold_lpm > 0
            and 0 < self.alpha <= 1 and type(self.persist) is int and self.persist >= 1
        ):
            raise ValueError("Threshold, EMA weight and persistence must be positive and valid.")


def read_telemetry(frame, twin):
    required = ["time_s", *twin.sensors]
    missing = set(required).difference(frame.columns)
    if missing or len(frame) < 2:
        raise ValueError(f"Need at least two rows and columns {required}. Missing: {sorted(missing)}")
    data = frame.loc[:, required].apply(pd.to_numeric, errors="raise")
    deltas = np.diff(data.time_s)
    if not np.isfinite(data.time_s).all() or (deltas <= 0).any():
        raise ValueError("time_s must be finite, unique and strictly increasing.")
    return data.reset_index(drop=True)


def _balance(data, twin, zone):
    inlet, outlet = f"f_{zone.lower()}_in", f"f_{zone.lower()}_out"
    valid = pd.Series(True, index=data.index)
    for channel in (inlet, outlet):
        sensor = twin.sensors[channel]
        valid &= data[channel].between(sensor.range_min_lpm, sensor.range_max_lpm)
    return (data[inlet] - data[outlet]).where(valid)


def commission(frame, twin):
    """Fit only the zone sensor offsets using a separately confirmed no-leak recording."""
    data = read_telemetry(frame, twin)
    offsets = {}
    for zone in twin.zones.zone:
        balance = _balance(data, twin, zone).dropna()
        if len(balance) < 10:
            raise ValueError(f"Zone {zone} needs at least ten in-range commissioning samples.")
        offsets[zone] = float(balance.median())
    return offsets


def analyze(frame, twin, offsets, settings=MonitorSettings(), step_s=5):
    """Missing data and cadence gaps reset persistence and filter history."""
    data = read_telemetry(frame, twin)
    if not np.isfinite(step_s) or step_s <= 0:
        raise ValueError("Expected sample cadence must be positive.")
    output = []
    for zone in twin.zones.zone:
        offset = float(offsets[zone])
        if not np.isfinite(offset):
            raise ValueError(f"Zone {zone} commissioning offset must be finite.")
        current = 0.0
        consecutive = 0
        previous = None
        for time, raw, inlet in zip(data.time_s, _balance(data, twin, zone), data[f"f_{zone.lower()}_in"]):
            valid = pd.notna(raw)
            gap = previous is not None and abs((time - previous) - step_s) > 0.15 * step_s
            if gap or not valid:
                current, consecutive = 0.0, 0
            previous = time
            if valid:
                current = settings.alpha * (raw - offset) + (1 - settings.alpha) * current
                consecutive = consecutive + 1 if current >= settings.threshold_lpm else 0
            alarm = consecutive >= settings.persist
            watch = valid and not alarm and current >= settings.threshold_lpm * 0.55
            estimated = max(0.0, current) if valid else np.nan
            output.append((time, zone, valid, alarm, watch, estimated,
                           raw - offset if valid else np.nan, 100 * estimated / inlet if valid else np.nan))
    return pd.DataFrame(
        output, columns=["time_s", "zone", "valid", "alarm", "watch", "estimated_lpm", "residual_lpm", "loss_pct_of_inlet"]
    )


def capture_to_flow(frame, twin, pulses_per_liter):
    """Convert pulse counts per interval using separately measured pulses/litre."""
    data = read_telemetry(frame, twin)
    if "interval_s" not in frame:
        raise ValueError("Pulse data requires an interval_s column.")
    interval = pd.to_numeric(frame.interval_s).reset_index(drop=True)
    if not np.isfinite(interval).all() or (interval <= 0).any():
        raise ValueError("Sensor counting intervals must be finite and positive.")
    for channel in twin.sensors:
        factor = float(pulses_per_liter[channel])
        counts = data[channel].dropna()
        if not np.isfinite(factor) or factor <= 0:
            raise ValueError(f"Provide measured pulses per litre for {channel}.")
        if not np.isfinite(counts).all() or (counts < 0).any() or (counts % 1 != 0).any():
            raise ValueError(f"Pulse counts for {channel} must be nonnegative integers or missing.")
        data[channel] = 60 * data[channel] / (factor * interval)
    return data


def read_settings(path=OUTPUT / "monitor_settings.json"):
    return MonitorSettings(**json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path, help="CSV with time_s and six sensor columns")
    parser.add_argument("--commission", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--step", type=float, default=5)
    parser.add_argument("--pulse-factors", type=Path, help="JSON mapping six channels to pulses/litre")
    parser.add_argument("--settings", type=Path, default=OUTPUT / "monitor_settings.json")
    args = parser.parse_args()
    twin = MaquetteTwin()
    capture, baseline = pd.read_csv(args.telemetry), pd.read_csv(args.commission)
    if args.pulse_factors:
        factors = json.loads(args.pulse_factors.read_text(encoding="utf-8"))
        capture, baseline = (capture_to_flow(frame, twin, factors) for frame in (capture, baseline))
    result = analyze(capture, twin, commission(baseline, twin), read_settings(args.settings), args.step)
    result.to_csv(args.output, index=False)
    print(f"{len(result)} zone readings written to {args.output}")
