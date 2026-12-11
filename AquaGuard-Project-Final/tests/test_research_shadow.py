import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from maquette_twin import MaquetteTwin
from research_shadow import alarm_states, features


class ResearchShadowTests(unittest.TestCase):
    def test_research_features_do_not_use_future_or_cross_loss_of_telemetry(self):
        twin = MaquetteTwin()
        baseline = pd.DataFrame({"time_s": np.arange(36) * 5})
        for channel in twin.sensors:
            baseline[channel] = np.repeat([.65, .95, 1.25], 12)
        capture = baseline.copy()
        capture.loc[9:22, "f_a_in"] += .18
        capture.loc[16:18, "f_a_out"] = np.nan
        full, _, windows, valid = features(capture, baseline, twin)
        head, _, head_windows, head_valid = features(capture.iloc[:25], baseline, twin)
        selected = full.time_s < 125
        pd.testing.assert_frame_equal(full.loc[selected].reset_index(drop=True), head)
        np.testing.assert_allclose(windows[selected], head_windows)
        np.testing.assert_array_equal(valid[selected], head_valid)
        self.assertFalse(valid[16:21].any())

    def test_short_sensor_loss_does_not_emit_second_alarm_start(self):
        frame = pd.DataFrame({"time_s": np.arange(11) * 5, "zone": "A"})
        score = np.array([0, .9, .9, np.nan, np.nan, .9, .1, .1, .1, .9, .9])
        active, starts = alarm_states(frame, score, .7, 2, 3, 2)
        self.assertEqual(np.flatnonzero(starts).tolist(), [2, 10])
        self.assertFalse(active[3:5].any())
        self.assertTrue(active[5])

    def test_missing_timestamp_interrupts_confirmation(self):
        frame = pd.DataFrame({"time_s": [0, 5, 45, 50], "zone": "A"})
        active, starts = alarm_states(frame, np.array([.1, .9, .9, .9]), .7, 2, 3, 2)
        self.assertEqual(np.flatnonzero(starts).tolist(), [3])
        self.assertFalse(active[2])

if __name__ == "__main__":
    unittest.main()
