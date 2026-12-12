"""Causal model inputs and advisory alert state for six-sensor GIS telemetry."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from field_monitor import fit_commissioning, prepare

WINDOW = 16
CHANNELS = ("residual_lpm", "score", "mean_15s", "mean_60s", "spread_30s",
            "relative_inlet_change", "relative_outlet_change", "other_residual", "outside")


def features(raw, commissioning, twin):
    frame = prepare(raw, twin, fit_commissioning(commissioning, twin))
    by_segment = frame.groupby(["zone", "group"], sort=False)
    for name, window, method in (("mean_15s", 3, "mean"), ("mean_60s", 12, "mean"), ("spread_30s", 6, "std")):
        frame[name] = by_segment.residual_lpm.transform(
            lambda x: getattr(x.rolling(window, min_periods=3), method)())
    for name in ("inlet", "outlet"):
        change = frame[f"{name}_lpm"] - by_segment[f"{name}_lpm"].shift(4)
        common = change.groupby(frame.time_s).transform("median")
        frame[f"relative_{name}_change"] = (change - common).fillna(0.0)
    group = frame.groupby("time_s").score
    frame["other_residual"] = ((group.transform("sum") - frame.score)
                              / (group.transform("count") - 1).clip(lower=1)).fillna(0.0)
    frame["outside"] = frame.outside_commissioning_range.astype("float32")
    data = frame.loc[:, list(CHANNELS)].to_numpy(dtype="float32")
    valid = np.isfinite(data).all(axis=1)
    windows = np.zeros((len(data), len(CHANNELS), WINDOW), dtype="float32")
    for rows in by_segment.indices.values():
        observed = data[rows].T
        padded = np.pad(np.nan_to_num(observed), ((0, 0), (WINDOW - 1, 0)))
        windows[rows] = sliding_window_view(padded, WINDOW, axis=1).transpose(1, 0, 2)
    return frame, data, windows, valid


def forward_numpy(windows, params, scaler):
    x = (windows - scaler["mean"][None, :, None]) / scaler["std"][None, :, None]
    for i in ("conv1", "conv2"):
        kernel = params[i + ".weight"]
        slices = sliding_window_view(x, kernel.shape[-1], axis=2)
        x = np.maximum(np.einsum("nctk,ock->not", slices, kernel, optimize=True)
                       + params[i + ".bias"][None, :, None], 0)
    summary = np.concatenate([x[:, :, -1], x.mean(axis=2)], axis=1)
    logits = (summary @ params["output.weight"].T + params["output.bias"]).ravel()
    return 1 / (1 + np.exp(-logits.clip(-35, 35)))


def scores(bundle, frame, data, windows, valid):
    family = bundle["family"]
    p = np.full(len(data), np.nan)
    if family == "physics":
        p[valid] = frame.loc[valid, "score"]
    else:
        if family in ("tree", "ensemble") and valid.any():
            p[valid] = bundle["tree"].predict_proba(data[valid])[:, 1]
        if family in ("cnn", "ensemble") and valid.any():
            deep = forward_numpy(windows[valid], bundle["cnn"], bundle["scaler"])
            p[valid] = deep if family == "cnn" else (p[valid] + deep) / 2
    if "support" in bundle:
        p = support_score(frame, p, bundle["policy"]["threshold"], **bundle["support"])
    return p


def support_score(frame, p, threshold, probability, residual):
    """Temporarily raise evidence only when both learned and hydraulic cues agree."""
    balance = frame.score.to_numpy()
    agrees = (p >= probability) & (balance >= residual)
    evidence = np.minimum(1.4 * (p - probability), 4.0 * (balance - residual))
    return np.where(agrees, np.maximum(p, np.minimum(1.0, threshold + evidence)), p)


def alarm_states(frame, p, threshold, persist, release, gap_hold):
    """Report alert state and actual new starts separately across brief data outages."""
    active = np.zeros(len(frame), dtype=bool)
    starts = active.copy()
    half = .70 * threshold
    seconds = frame.time_s.to_numpy()
    for positions in frame.groupby("zone", sort=False).indices.values():
        running, high, low, gap = False, 0, 0, 0
        previous_time = None
        for i in positions:
            time = seconds[i]
            if previous_time is not None and time - previous_time > 5.75:
                gap = int(np.ceil((time - previous_time) / 5)) - 1
                if gap > gap_hold:
                    running = False
                high = low = 0
            previous_time = time
            score = p[i]
            if not np.isfinite(score):
                gap += 1
                high = low = 0
                if gap > gap_hold:
                    running = False
                continue
            gap = 0
            if running:
                low = low + 1 if score < half else 0
                if low >= release:
                    running, high, low = False, 0, 0
            else:
                high = high + 1 if score >= threshold else 0
                if high >= persist:
                    starts[i] = True
                    running, low = True, 0
            active[i] = running
    return active, starts


def replay(telemetry, commissioning, twin, bundle):
    frame, data, windows, valid = features(telemetry, commissioning, twin)
    p = scores(bundle, frame, data, windows, valid)
    state, start = alarm_states(frame, p, **bundle["policy"])
    return frame[["time_s", "zone"]].assign(
        research_valid=np.isfinite(p), research_alarm=state, research_alarm_start=start,
        research_score=p, research_estimated_lpm=frame.estimated_lpm,
    )
