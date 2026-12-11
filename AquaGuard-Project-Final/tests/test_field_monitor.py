import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from maquette_twin import MaquetteTwin
from field_monitor import field_alarm, fit_commissioning, prepare


class FieldMonitorTests(unittest.TestCase):
    def setUp(self):
        self.twin = MaquetteTwin()

    def flow(self, output, loss=0.0):
        output = np.asarray(output, dtype=float)
        raw = {"time_s": np.arange(len(output)) * 5}
        for z in "abc":
            raw[f"f_{z}_out"] = output
            raw[f"f_{z}_in"] = 1.14 * output - 0.08 + (loss if z == "a" else 0)
        return pd.DataFrame(raw)

    def test_no_leak_bias_is_removed_across_calibrated_flow_levels(self):
        commissioning = self.flow(np.repeat([0.55, 0.90, 1.40], 16))
        model = fit_commissioning(commissioning, self.twin)
        self.assertTrue(model["A"].varied_flow)
        self.assertAlmostEqual(model["A"].slope, .14, places=6)
        clean = self.flow(np.repeat([.65, 1.25], 10))
        result = prepare(clean, self.twin, model).dropna(subset=["estimated_lpm"])
        np.testing.assert_allclose(result.estimated_lpm, 0, atol=1e-12)

    def test_constant_commissioning_falls_back_and_measurement_gap_resets_confirmation(self):
        model = fit_commissioning(self.flow(np.full(30, .9)), self.twin)
        self.assertFalse(model["A"].varied_flow)
        telemetry = self.flow(np.full(12, .9), .30)
        telemetry.loc[5, "f_a_in"] = np.nan
        result = prepare(telemetry, self.twin, model)
        a = result[result.zone == "A"]
        self.assertEqual(field_alarm(a, .1, 2).tolist(),
                         [False, False, False, True, True, False, False, False, False, True, True, True])
        self.assertFalse(a.iloc[5:8].valid.any())

    def test_field_scoring_is_causal(self):
        model = fit_commissioning(self.flow(np.repeat([.55, 1.4], 16)), self.twin)
        telemetry = self.flow(np.repeat([.6, .8, 1.2], 10), .13)
        replay = prepare(telemetry, self.twin, model)
        prefix = prepare(telemetry.iloc[:17], self.twin, model)
        pd.testing.assert_frame_equal(replay[replay.time_s < 85].reset_index(drop=True), prefix)


if __name__ == "__main__":
    unittest.main()
