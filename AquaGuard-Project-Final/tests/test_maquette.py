import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from evaluate_maquette import SPLIT, score
from maquette_monitor import MonitorSettings, analyze, capture_to_flow, commission
from maquette_twin import MaquetteTwin


class PrototypeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.twin = MaquetteTwin()

    def readings(self, times):
        return pd.DataFrame({"time_s": times, **{channel: 1.0 for channel in self.twin.sensors}})

    def test_gis_and_split(self):
        project = ROOT / "gis_maquette" / "Smart_Water_Maquette.qgs"
        layers = ElementTree.parse(project).findall(".//projectlayers/maplayer/datasource")
        self.assertEqual(len(layers), 9)
        self.assertTrue(all((project.parent / el.text.split("|")[0]).is_file() for el in layers))
        self.assertEqual(len(self.twin.sensors), 6)
        self.assertCountEqual(sum(SPLIT.values(), ()), self.twin.scenarios.scenario_id)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "twin.inp"
            self.twin.write_inp(path, "S05")
            self.assertIn("B_03_SEG1 LEAK_L05 B_OUT 0.135 4 0.0015", path.read_text())

    def test_epanet_conserves_flow_across_sensor_pairs(self):
        for scenario in ("S00", "S05", "S08", "S09", "S10", "S11", "S12", "S13", "S14"):
            with self.subTest(scenario=scenario):
                flow, truth = self.twin.simulate(scenario)
                for zone in ("a", "b", "c"):
                    np.testing.assert_allclose(
                        flow[f"f_{zone}_in"] - flow[f"f_{zone}_out"],
                        truth[f"observable_{zone}_lpm"], atol=0.002,
                    )

    def test_zone_alert_is_causal_and_missing_data_resets_filter(self):
        settings = MonitorSettings(0.1, 1.0, 2)
        baseline = self.readings(np.arange(0, 60, 5))
        offsets = commission(baseline, self.twin)
        run = self.readings([0, 5, 10, 15, 20, 35, 40])
        run.loc[1:, "f_a_in"] += 0.22
        run.loc[3, "f_a_out"] = np.nan
        full = analyze(run, self.twin, offsets, settings)
        prefix = analyze(run.iloc[:4], self.twin, offsets, settings)
        pd.testing.assert_frame_equal(full[full.time_s <= 15].reset_index(drop=True), prefix)
        a = full.query("zone == 'A'")
        self.assertEqual(a[a.alarm].time_s.tolist(), [10, 40])
        self.assertFalse(a.loc[a.time_s == 15, "valid"].item())
        self.assertAlmostEqual(a.loc[a.time_s == 10, "estimated_lpm"].item(), 0.22)
        self.assertFalse(full.query("zone != 'A'").alarm.any())

    def test_pulse_conversion_and_timestamp_validation(self):
        frame = self.readings([0, 5])
        frame["interval_s"] = 5
        factors = dict.fromkeys(self.twin.sensors, 600)
        result = capture_to_flow(frame, self.twin, factors)
        self.assertAlmostEqual(result.f_a_in.iloc[0], 0.02)
        with self.assertRaises(ValueError):
            commission(self.readings([5, 5]), self.twin)

    def test_alarm_before_onset_cannot_count_as_detected(self):
        data = pd.DataFrame({"run_id": ["test"] * 4, "zone": ["A"] * 4,
                             "time_s": [0, 5, 10, 15], "alarm": [False, True, True, True],
                             "valid": True, "watch": False, "estimated_lpm": [0, 0.2, 0.2, 0.2],
                             "true_lpm": [0, 0, 0.2, 0.2], "observable_lpm": [0, 0, 0.2, 0.2]})
        result = score(data)
        self.assertEqual(result["detected_correct_zone"], 0)
        self.assertEqual(result["false_alarm_episodes"], 1)


if __name__ == "__main__":
    unittest.main()
