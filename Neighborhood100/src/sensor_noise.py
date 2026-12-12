"""Repeatable SCADA quantization, noise, and burst dropout."""
from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_PREFIXES = ("P_", "Q_", "L_")
PREFIX_TO_GROUP = {"P_": "pressure", "Q_": "flow", "L_": "level"}


def sensor_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    """Return ``{prefix: [columns]}`` for the three SCADA sensor families."""
    return {p: [c for c in df.columns if c.startswith(p)] for p in SENSOR_PREFIXES}


def _ar1_noise(rng: np.random.Generator, n: int, k: int, std: float, phi: float) -> np.ndarray:
    """Independent AR(1) noise per column with stationary standard deviation ``std``.

    Real SCADA noise is temporally correlated; a white-noise-only model overstates the
    high-frequency content.  ``phi`` is the one-step autocorrelation (0 -> white noise).
    """
    if n <= 0 or k <= 0 or std <= 0.0:
        return np.zeros((max(n, 0), max(k, 0)))
    eps = rng.normal(0.0, std, size=(n, k))
    phi = float(np.clip(phi, 0.0, 0.9999))
    if phi <= 0.0:
        return eps
    x = np.empty((n, k), dtype=float)
    x[0] = eps[0]
    a = np.sqrt(max(0.0, 1.0 - phi * phi))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + a * eps[t]
    return x


def _dropout_mask(rng: np.random.Generator, n: int, rate: float, lo: int, hi: int) -> np.ndarray:
    """Boolean mask (True = observed) with contiguous missing episodes covering ~``rate`` of rows."""
    mask = np.ones(n, dtype=bool)
    if n <= 0 or rate <= 0.0:
        return mask
    lo = max(1, int(lo))
    hi = max(lo, int(hi))
    target = int(round(rate * n))
    got = 0
    guard = 0
    max_guard = target * 20 + 200
    while got < target and guard < max_guard:
        guard += 1
        start = int(rng.integers(0, n))
        length = int(rng.integers(lo, hi + 1))
        end = min(n, start + length)
        newly = int(mask[start:end].sum())
        if newly == 0:
            continue
        mask[start:end] = False
        got += newly
    return mask


def _episodes(mask: np.ndarray, sensor: str, steps: np.ndarray | None) -> list[dict]:
    """Contiguous ``False`` runs of a mask -> dropout records."""
    out: list[dict] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            i += 1
            continue
        j = i
        while j < n and not mask[j]:
            j += 1
        rec = dict(sensor=sensor, n_steps=int(j - i))
        if steps is not None and len(steps) > i:
            rec["start_step"] = int(steps[i])
        out.append(rec)
        i = j
    return out


def apply_scada(df: pd.DataFrame, cfg: dict, seed: int):
    """Add measurement noise, quantisation and sensor dropouts to a clean scenario table.

    Parameters
    ----------
    df : scenario DataFrame with ``P_*``, ``Q_*``, ``L_*`` columns.
    cfg : the ``scada`` config block (``enabled`` plus per-family settings).
    seed : deterministic seed for this scenario.

    Returns
    -------
    scada_df : copy of ``df`` with noisy/quantised values and ``NaN`` where dropped.
    mask_df  : one row per step with ``True`` where each sensor value is observed
               (``None`` when SCADA post-processing is disabled).
    records  : list of dropout episodes (``sensor``, ``start_step``, ``n_steps``).
    """
    if not cfg or not bool(cfg.get("enabled", False)):
        return df.copy(), None, []

    rng = np.random.default_rng([int(seed), 911])
    out = df.copy()
    cols_by_prefix = sensor_columns(df)
    all_sensor_cols = [c for cols in cols_by_prefix.values() for c in cols]

    key_cols = [c for c in ("scenario_id", "timestamp", "step") if c in df.columns]
    mask_df = pd.concat([df[key_cols], pd.DataFrame(True, index=df.index, columns=all_sensor_cols)], axis=1)

    records: list[dict] = []
    n = len(df)
    steps = df["step"].to_numpy() if "step" in df.columns else None
    global_q = float(cfg.get("quantization", 0.0) or 0.0)

    defaults = dict(
        noise_std=0.0,
        noise_phi=0.9,
        multiplicative_std=0.0,
        bias=0.0,
        quantization=global_q,
        dropout_rate=0.0,
        dropout_min_steps=1,
        dropout_max_steps=24,
    )

    for prefix, group in PREFIX_TO_GROUP.items():
        cols = cols_by_prefix[prefix]
        if not cols:
            continue
        g = dict(defaults)
        g.update(cfg.get(group, {}) or {})

        vals = out[cols].to_numpy(dtype=float)

        std = float(g.get("noise_std", 0.0) or 0.0)
        if std > 0.0:
            vals = vals + _ar1_noise(rng, n, len(cols), std, float(g.get("noise_phi", 0.9) or 0.0))

        mstd = float(g.get("multiplicative_std", 0.0) or 0.0)
        if mstd > 0.0:
            vals = vals * (1.0 + rng.normal(0.0, mstd, size=(n, len(cols))))

        bias = float(g.get("bias", 0.0) or 0.0)
        if bias != 0.0:
            vals = vals + bias

        q = float(g.get("quantization", 0.0) or 0.0)
        if q > 0.0:
            vals = np.round(vals / q) * q

        rate = float(g.get("dropout_rate", 0.0) or 0.0)
        if rate > 0.0:
            lo = int(g.get("dropout_min_steps", 1))
            hi = int(g.get("dropout_max_steps", 24))
            for j, c in enumerate(cols):
                m = _dropout_mask(rng, n, rate, lo, hi)
                if not m.all():
                    mask_df[c] = m
                    vals[~m, j] = np.nan
                    records.extend(_episodes(m, c, steps))

        out[cols] = vals

    return out, mask_df, records
