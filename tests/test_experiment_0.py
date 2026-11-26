"""Contractes de comparabilitat i conservació entre E0 i E1."""

from datetime import date, timedelta
from pathlib import Path
import tempfile
import unittest

import numpy as np

from ca2_forecast.experiment_0.run import Experiment0Config, prepare_output, verify_preservation, fingerprint
from ca2_forecast.experiment_0.original_features import CALENDAR_COLUMNS, OriginalEncoder, OriginalProductFeatures, calendar_rows
from ca2_forecast.product_features import ProductFeatures


def calendar(n):
    start = date(2011, 1, 29)
    rows = []
    for i in range(n):
        day = start + timedelta(days=i)
        rows.append({"date": day.isoformat(), "month": str(day.month), "year": str(day.year),
                     "wday": str((i % 7) + 1), "snap_CA": str(i % 2),
                     "event_name_1": "", "event_name_2": "", "event_type_1": "", "event_type_2": ""})
    return rows


class Experiment0Tests(unittest.TestCase):
    def test_sampling_and_targets_are_identical_to_experiment_1(self):
        sales = np.stack([np.arange(1000), 10000 + np.arange(1000)]).astype(np.float32)
        cal = calendar(1030)
        original = OriginalProductFeatures(sales, cal, ["A", "B"])
        engineered = ProductFeatures(sales, cal, ["A", "B"])
        for fold, cutoff in [(1, 800), (2, 828), (12, 990)]:
            raw, actual_targets = original.training_sample(cutoff, 32, 42 + fold)
            _, expected_targets = engineered.training_sample(cutoff, 32, 42 + fold)
            np.testing.assert_array_equal(actual_targets, expected_targets)
            # Les etiquetes sintetitzades identifiquen també el dia i producte mostrejats.
            expected_days = (expected_targets % 10000).astype(int)
            np.testing.assert_array_equal(raw[:, :len(CALENDAR_COLUMNS)], calendar_rows(cal, expected_days))
            self.assertTrue(np.all(expected_days < cutoff))

    def test_no_sales_value_can_affect_original_predictors(self):
        cal = calendar(930)
        first = OriginalProductFeatures(np.zeros((2, 900)), cal, ["A", "B"])
        second = OriginalProductFeatures(np.full((2, 900), 99999), cal, ["A", "B"])
        np.testing.assert_array_equal(first.forecast_matrix(800), second.forecast_matrix(800))
        raw_a, labels_a = first.training_sample(800, 32, 43)
        raw_b, labels_b = second.training_sample(800, 32, 43)
        np.testing.assert_array_equal(raw_a, raw_b)
        self.assertTrue(np.all(labels_a != labels_b))

    def test_only_allowed_original_columns_and_no_date_parsing(self):
        cal = calendar(800)
        expected = calendar_rows(cal, [500])
        cal[500]["date"] = "not-a-date"
        cal[500]["sell_price"] = "999"
        cal[500]["trend_years"] = "999"
        np.testing.assert_array_equal(calendar_rows(cal, [500]), expected)
        self.assertEqual(expected.shape[1], 8)
        self.assertEqual(expected[0, CALENDAR_COLUMNS.index("year")], cal[500]["year"])

    def test_encoder_does_not_learn_categories_from_future(self):
        cal = calendar(900)
        encoder = OriginalEncoder()
        x = encoder.fit_transform(calendar_rows(cal, range(371, 800)))
        names = list(encoder.names)
        cal[800]["event_name_1"] = "FUTURE_ONLY_EVENT"
        future = encoder.transform(calendar_rows(cal, [800]))
        self.assertEqual(names, encoder.names)
        self.assertFalse(any("FUTURE_ONLY_EVENT" in name for name in names))
        self.assertEqual(future.shape[1], x.shape[1])
        self.assertTrue(np.isfinite(future).all())

    def test_same_department_same_calendar_gives_same_input(self):
        builder = OriginalProductFeatures(np.zeros((3, 900)), calendar(930), ["A", "A", "B"])
        raw = builder.matrix([0, 1, 2], [800, 800, 800], 800)
        encoder = OriginalEncoder(products=True)
        x = encoder.fit_transform(raw)
        np.testing.assert_array_equal(x[0], x[1])
        self.assertFalse(np.array_equal(x[0], x[2]))

    def test_existing_and_reference_output_paths_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            reference = Path(temporary) / "outputs"
            reference.mkdir()
            protected = reference / "productes"
            protected.mkdir()
            sentinel = protected / "informe.md"
            sentinel.write_text("original")
            before = {sentinel: fingerprint(sentinel)}
            for output in [reference, reference.parent, protected, protected / "new_run"]:
                with self.assertRaises((ValueError, FileExistsError)):
                    prepare_output(output, reference)
            fresh = reference / "experiment_0"
            prepare_output(fresh, reference)
            with self.assertRaises(FileExistsError):
                prepare_output(fresh, reference)
            verify_preservation(before)

    def test_configuration_is_separate_and_matches_original_training(self):
        config = Experiment0Config.load(Path(__file__).resolve().parents[1] / "configs/experiment_0.json")
        self.assertEqual((config.folds, config.horizon, config.warmup, config.samples_per_product, config.seed),
                         (12, 28, 371, 32, 42))
        self.assertEqual(config.product_extra_columns, ("dept_id",))


if __name__ == "__main__":
    unittest.main()
