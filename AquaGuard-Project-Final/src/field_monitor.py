"""Flow-aware, advisory-only residual monitoring for the GIS maquette."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.stats import theilslopes

from maquette_monitor import read_telemetry
from train_prototype import confirm


@dataclass(frozen=True)
class ZoneCalibration:
    offset: float
    slope: float
    center: float
    low_lpm: float
    high_lpm: float
    varied_flow: bool


def pair(data, twin, zone):
    inlet, outlet = f"f_{zone.lower()}_in", f"f_{zone.lower()}_out"
    columns = [inlet, outlet]
    valid = pd.Series(True, index=data.index)
    for col in columns:
        sensor = twin.sensors[col]
        valid &= data[col].between(sensor.range_min_lpm, sensor.range_max_lpm)
    return data[inlet].where(valid), data[outlet].where(valid)


def fit_commissioning(raw, twin):
    data = read_telemetry(raw, twin)
    result = {}
    for zone in twin.zones.zone:
        inlet, outlet = pair(data, twin, zone)
        y = (inlet - outlet).dropna().to_numpy()
        x = outlet.dropna().to_numpy()
        if len(x) < 10:
            raise ValueError(f"Zone {zone} needs at least ten in-range commissioning pairs.")
        mid = float(np.median(x))
        low, high = np.quantile(x, [0.10, 0.90])
        level_support = (x <= low).sum() >= 3 and (x >= high).sum() >= 3
        varied = bool(len(x) >= 24 and high - low >= 0.20 and level_support)
        slope = 0.0
        if varied and np.ptp(y) > 0:
            sample = np.linspace(0, len(x) - 1, min(len(x), 600), dtype=int)
            slope = float(np.clip(theilslopes(y[sample], x[sample]).slope, -0.25, 0.25))
        offset = float(np.median(y - slope * (x - mid)))
        result[zone] = ZoneCalibration(offset, slope, mid, float(low), float(high), varied)
    return result


def prepare(raw, twin, calibration):
    data = read_telemetry(raw, twin)
    time_breaks = data.time_s.diff().sub(5).abs().gt(0.75)
    pieces = []
    for zone, fitted in calibration.items():
        inlet, outlet = pair(data, twin, zone)
        to_fit = outlet.clip(fitted.low_lpm, fitted.high_lpm)
        predicted_bias = fitted.offset + fitted.slope * (to_fit - fitted.center)
        residual = (inlet - outlet) - predicted_bias
        groups = (time_breaks | residual.isna()).cumsum()
        by_segment = residual.groupby(groups)
        smooth = by_segment.transform(lambda x: x.ewm(alpha=0.35, adjust=False).mean())
        median = by_segment.transform(lambda x: x.rolling(7, min_periods=3).median())
        outside = (~outlet.between(fitted.low_lpm - 0.05, fitted.high_lpm + 0.05)) & outlet.notna()
        pieces.append(pd.DataFrame({"time_s": data.time_s, "zone": zone, "group": groups, "score": median,
                                    "residual_lpm": residual, "inlet_lpm": inlet, "outlet_lpm": outlet,
                                    "estimated_lpm": smooth.clip(lower=0),
                                    "valid": median.notna(), "outside_commissioning_range": outside,
                                    "calibration_mode": "flow_aware" if fitted.varied_flow else "offset_only"}))
    return pd.concat(pieces, ignore_index=True)


def field_alarm(rows, threshold, persist):
    return confirm(rows, rows.score.to_numpy(), threshold, persist)
