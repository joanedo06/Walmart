import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ca2_forecast.experiment_2.features import WeeklyPrices, block_origins, event_distances, sales_trend


class Experiment2Tests(unittest.TestCase):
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
