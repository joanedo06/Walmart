import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from ca2_forecast.experiment_2.boosting_setmanal import adjust_weekdays, round_product_weeks
from ca2_forecast.experiment_2.design import Design
from ca2_forecast.experiment_2.features import WeeklyPrices, block_origins, event_distances, sales_trend
from ca2_forecast.experiment_2.run import predictions


class Experiment2Tests(unittest.TestCase):
    def test_simplified_product_candidates_keep_total_variants(self):
        cutoff = 420
        sales = np.ones((2, cutoff + 28))
        matrices = SimpleNamespace(extras={"esdeveniments": None, "tendencia": None, "preus": None},
                                   matrix=Mock(return_value=np.zeros((56, 1))))
        design = SimpleNamespace(sales=sales, total=sales.sum(axis=0),
                                 product_sample=Mock(return_value=(matrices, np.ones(56))),
                                 product_future=Mock(return_value=matrices),
                                 total_rows=Mock(return_value=matrices))
        regressor = Mock()
        regressor.predict.return_value = np.ones(56)
        with patch("ca2_forecast.experiment_2.run.product_model", return_value=regressor), \
             patch("ca2_forecast.experiment_2.run.weekly_predictions", return_value=np.ones((2, 28))):
            per_product = dict(predictions(design, "productes", cutoff, 42))
            wanted = {("tendencia_preus", "boosting_setmanal"), ("esdeveniments", "boosting_setmanal")}
            total = dict(predictions(design, "total", cutoff, 42, wanted=wanted))
        self.assertEqual(len(per_product), 12)
        self.assertEqual({variant for variant, _ in per_product},
                         {"referencia", "tendencia", "preus", "conjunt", "tendencia_recent"})
        self.assertEqual(set(total), wanted)
        np.testing.assert_array_equal(total[("tendencia_preus", "boosting_setmanal")], np.full((1, 28), 2))

    def test_rounding_keeps_each_week_total_and_assigns_units_by_remainder(self):
        forecasts = np.array([[0.3, 0.8, 1.65, 0.25, 4.1, 0.45, 0.5], [0.0] * 7])
        forecasts = np.tile(forecasts, (1, 4))
        rounded = round_product_weeks(forecasts)
        np.testing.assert_array_equal(rounded[0, :7], [0, 1, 2, 0, 4, 0, 1])
        np.testing.assert_array_equal(rounded.reshape(-1, 7).sum(1),
                                      np.rint(forecasts.reshape(-1, 7).sum(1)))
        np.testing.assert_array_equal(rounded[1], np.zeros(28))

    def test_recent_signals_use_only_history_before_the_block(self):
        design = Design.__new__(Design)
        design.sales = np.zeros((1, 140), dtype=np.float32)
        design.sales[0, [84, 105, 111]] = [4, 2, 7]
        design.sales[:, 112:] = 999
        design.product_base = SimpleNamespace(
            sums=np.pad(design.sales.cumsum(axis=1), ((0, 0), (1, 0))),
            nonzero=np.pad((design.sales > 0).cumsum(axis=1), ((0, 0), (1, 0))),
        )
        values = design.recent_sales(np.array([0, 0]), np.array([112, 119]), np.array([112, 112]))
        expected = [9 / 7, 9 / 14, 13 / 28, 13 / 56, 2 / 14, 3 / 28, 3 / 56, 0, 2, 1.5]
        np.testing.assert_allclose(values, [expected, expected])

    def test_weekday_adjustment_respects_department_history_and_product_shares(self):
        departments = np.array(["A", "B", "A"])
        predictions = np.tile([[1.0], [0.0], [3.0]], (1, 28))
        predictions[0, 0] = 3  # Un pic previst conserva la mateixa correcció que els altres dilluns.
        history = np.full((3, 56), 1000.0)
        history[:, -28:] = np.array([[1], [7], [3]])
        history[0, -28::7] = 13   # A ven 16 unitats els dilluns i en preveu 4 de mediana.
        expected = predictions.copy()
        expected[:, ::7] *= 2
        np.testing.assert_allclose(adjust_weekdays(predictions, history, departments), expected)

    def test_events_include_today_both_columns_and_edges(self):
        calendar = [{}, {"event_name_2": "A"}, {}, {}, {"event_name_1": "B"}, {}]
        np.testing.assert_array_equal(event_distances(calendar),
                                      [[-1, 1], [0, 0], [1, 2], [2, 1], [0, 0], [1, -1]])
        np.testing.assert_array_equal(event_distances([{}]), [[-1, -1]])

    def test_training_and_forecast_use_complete_past_windows(self):
        days = np.array([83, 84, 111, 112, 139])
        origins = block_origins(days, cutoff=112)
        np.testing.assert_array_equal(origins, [56, 84, 84, 112, 112])
        sales = np.arange(140)
        sales[112:] = 1_000_000
        sums = np.pad(sales.cumsum()[None, :], ((0, 0), (1, 0)))
        np.testing.assert_allclose(sales_trend(sums, 0, origins), 28)

    def test_price_is_frozen_and_missing_history_is_identified(self):
        calendar = [{"wm_yr_wk": str(day // 7)} for day in range(70)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sell_prices.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["store_id", "item_id", "wm_yr_wk", "sell_price"])
                writer.writerows([["CA_2", "A", week, price] for week, price in
                                  [(0, 2), (1, 4), (3, 6), (4, 999), (5, 500)]])
                writer.writerow(["CA_2", "B", 4, 9])
            prices = WeeklyPrices(path, ["A", "B"], calendar)
            days = np.arange(28, 56)
            products = np.zeros(28, dtype=int)
            origins = np.full(28, 28)
            x = prices.features(products, days, origins)
            np.testing.assert_allclose(x[:, 0], 6)
            np.testing.assert_allclose(x[:, 1], 6 / 4)
            np.testing.assert_allclose(x[:, 2:], 0)
            missing = prices.features(products + 1, days, origins)
            np.testing.assert_array_equal(missing, np.tile([0, 1, 0, 1, 1], (28, 1)))
            # Primer dia de la setmana 3 ja observat. El canvi s'esvaeix al cap de set dies.
            change = prices.features(products, np.arange(22, 50), np.full(28, 22))
            np.testing.assert_allclose(change[:6, 2], 50)
            np.testing.assert_allclose(change[6:, 2], 0)
