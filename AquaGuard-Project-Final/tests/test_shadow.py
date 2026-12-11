import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "augmentation" / "src"))
from ltown_aug.scada import apply_scada
from ltown_features import OUTPUT, SENSORS, features, predict, read_battledim
from maquette_twin import MaquetteTwin
from train_ltown import corpus_manifest
from train_prototype import shadow_predict


class ShadowTests(unittest.TestCase):
    def test_augmentation_dropout_has_real_missing_values_and_matching_mask(self):
        frame = pd.DataFrame({"step": np.arange(1000), "P_n1": np.full(1000, 30.0)})
        augmented, mask, episodes = apply_scada(
            frame, {"enabled": True, "pressure": {"dropout_rate": .1,
                                                   "dropout_min_steps": 4, "dropout_max_steps": 12}}, 19
        )
        missing = augmented.P_n1.isna()
        self.assertTrue(100 <= missing.sum() <= 111)
        pd.testing.assert_series_equal(missing, ~mask.P_n1)
        self.assertEqual(sum(ep["n_steps"] for ep in episodes), missing.sum())

    def test_joint_split_preserves_ancestry_and_noise_seed(self):
        split = corpus_manifest()
        self.assertEqual(len(split), 592)
        self.assertEqual(split.groupby("group").split.nunique().max(), 1)
        self.assertEqual(split.groupby("noise_seed").split.nunique().max(), 1)
        self.assertEqual(split.group.nunique(), 300)

    def test_ltown_hourly_features_do_not_see_later_telemetry(self):
        dates = pd.date_range("2018-01-01", periods=42 * 12, freq="5min")
        readings = pd.DataFrame(
            np.random.default_rng(18).normal(size=(len(dates), len(SENSORS))),
            columns=list(SENSORS), index=dates,
        )
        short = features(readings.iloc[: 30 * 12 + 4])
        full = features(readings)
        self.assertEqual(len(short[0]), 30)
        np.testing.assert_allclose(short[1][11:], full[1][11:30], equal_nan=True)
        self.assertFalse(short[2][:11].any())

    def test_saved_prototype_model_replays_test_run_and_remains_causal(self):
        loaded = joblib.load(OUTPUT / "prototype_shadow.joblib")
        data = pd.read_parquet(OUTPUT / "prototype_telemetry.parquet")
        base = pd.read_parquet(OUTPUT / "prototype_baseline.parquet")
        expected = pd.read_csv(OUTPUT / "prototype_test_predictions.csv")
        run = "test-A-5-0"
        raw, clean, saved = (frame[frame.run == run].reset_index(drop=True)
                             for frame in (data, base, expected))
        twin = MaquetteTwin()
        replay = shadow_predict(raw, clean, twin, loaded)
        self.assertTrue(replay.alarm.any())
        self.assertEqual(replay.alarm.tolist(), saved.alarm.tolist())
        np.testing.assert_allclose(replay.estimated_lpm, saved.estimated_lpm, equal_nan=True)
        prefix = shadow_predict(raw.iloc[:60], clean, twin, loaded)
        pd.testing.assert_frame_equal(replay[replay.time_s < 300].reset_index(drop=True), prefix)

    def test_saved_ltown_model_marks_warmup_and_preserves_hourly_cadence(self):
        loaded = joblib.load(OUTPUT / "ltown_shadow.joblib")
        result = predict(loaded, read_battledim(2019).iloc[:720])
        self.assertEqual(len(result), 60)
        self.assertFalse(result.valid.iloc[:11].any())
        self.assertTrue(result.valid.iloc[11:].any())
        self.assertTrue(result.leak_score[result.valid].between(0, 1).all())


if __name__ == "__main__":
    unittest.main()
