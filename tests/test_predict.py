"""Tests for src/predict.py. Run after the pipeline:  python -m unittest discover tests"""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import predict  # noqa: E402
from config import RESULTS  # noqa: E402


class PredictTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.assets = predict.load_assets()

    def run_fc(self, station="M32006", date="2026-11-15", **kw):
        return predict.forecast(station, date, assets=self.assets, **kw)

    # ---- consistency: predict.py reproduces the evaluated test predictions
    def test_matches_pipeline_predictions(self):
        _, rows, _ = self.run_fc("M32006", "2026-11-10")
        saved = pd.read_parquet(RESULTS / "test_predictions.parquet")
        saved = saved[(saved["station_id"] == "M32006") &
                      (saved["hour"].dt.normalize() == pd.Timestamp("2026-11-10"))]
        np.testing.assert_allclose(rows["forecast"].to_numpy(),
                                   saved["lightgbm"].to_numpy(), rtol=1e-6, atol=1e-6)

    def test_output_shape_and_sign(self):
        _, rows, _ = self.run_fc()
        self.assertEqual(len(rows), 24)
        self.assertTrue((rows["forecast"] >= 0).all())

    def test_station_by_name(self):
        st, _, _ = self.run_fc(station="mass ave / amherst")
        self.assertEqual(st["station_id"], "M32006")

    def test_future_day_with_user_weather(self):
        _, rows, notes = self.run_fc(date="2026-12-01", temp=3, precip=0)
        self.assertTrue(rows["actual"].isna().all())
        self.assertIn("user-supplied", notes[0])

    def test_training_period_warning(self):
        _, _, notes = self.run_fc(date="2026-06-15")
        self.assertTrue(any("training data" in n for n in notes))

    # ---- bad inputs raise InputError with a helpful message
    def assertInputError(self, fragment, **kw):
        with self.assertRaises(predict.InputError) as cm:
            self.run_fc(**kw)
        self.assertIn(fragment, str(cm.exception))

    def test_unknown_station(self):
        self.assertInputError("Unknown station", station="Nowhere St")

    def test_empty_station(self):
        self.assertInputError("empty", station="   ")

    def test_ambiguous_station(self):
        self.assertInputError("matches", station="MIT")

    def test_bad_date_format(self):
        self.assertInputError("YYYY-MM-DD", date="11/15/2026")

    def test_impossible_date(self):
        self.assertInputError("YYYY-MM-DD", date="2026-02-30")

    def test_date_without_history(self):
        self.assertInputError("outside the supported range", date="2025-12-02")

    def test_date_too_far_ahead(self):
        self.assertInputError("outside the supported range", date="2027-01-01")

    def test_future_day_needs_weather(self):
        self.assertInputError("--temp", date="2026-12-01")

    def test_implausible_weather(self):
        self.assertInputError("plausible range", date="2026-12-01", temp=300, precip=0)
        self.assertInputError("plausible range", date="2026-12-01", temp=3, precip=-1)
        self.assertInputError("plausible range", date="2026-12-01", temp=float("nan"), precip=0)

    def test_cli_exit_code(self):
        self.assertEqual(predict.main(["--station", "Nowhere", "--date", "2026-11-15"]), 2)


if __name__ == "__main__":
    unittest.main()
