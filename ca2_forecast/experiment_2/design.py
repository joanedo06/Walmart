"""Matrius d'E1 amb un grup nou per prova i una variant amb tots els grups."""

from dataclasses import dataclass

import numpy as np

from .. import HORIZON
from ..features import WARMUP, make_features
from ..product_features import ProductFeatures
from .features import WeeklyPrices, block_origins, event_distances, sales_trend


@dataclass
class Rows:
    base: np.ndarray
    extras: dict

    def matrix(self, variant):
        columns = self.extras.values() if variant == "conjunt" else [self.extras[variant]]
        return np.column_stack([self.base, *columns]).astype(self.base.dtype, copy=False)


class Design:
    def __init__(self, data, price_path):
        self.items = sorted(data.sales.items)
        self.total = data.sales.totals
        self.sales = np.stack([data.sales.items[item] for item in self.items]).astype(np.float32)
        departments = [data.sales.item_departments[item] for item in self.items]
        self.product_base = ProductFeatures(self.sales, data.calendar, departments)
        self.prices = WeeklyPrices(price_path, self.items, data.calendar)
        self.events = event_distances(data.calendar)
        self.total_base, _ = make_features(self.total, data.calendar, range(WARMUP, len(self.total) + HORIZON))
        self.total_sums = np.pad(self.total.cumsum()[None, :], ((0, 0), (1, 0)))

    def total_rows(self, days, cutoff):
        origins = block_origins(days, cutoff)
        trend = sales_trend(self.total_sums, 0, origins)
        return Rows(self.total_base[days - WARMUP], {"esdeveniments": self.events[days], "tendencia": trend})

    def product_rows(self, products, days, cutoff):
        origins = block_origins(days, cutoff)
        return Rows(self.product_base.matrix(products, days, cutoff), {
            "esdeveniments": self.events[days],
            "tendencia": sales_trend(self.product_base.sums, products, origins),
            "preus": self.prices.features(products, days, origins),
        })

    def product_sample(self, cutoff, seed):
        # Mateix ordre, nombre de dates i generador que ProductFeatures.training_sample d'E1.
        products = np.repeat(np.arange(len(self.items)), 32)
        days = np.random.default_rng(seed).integers(WARMUP, cutoff, size=len(products))
        return self.product_rows(products, days, cutoff), self.sales[products, days]

    def product_future(self, cutoff):
        products = np.repeat(np.arange(len(self.items)), HORIZON)
        days = np.tile(np.arange(cutoff, cutoff + HORIZON), len(self.items))
        return self.product_rows(products, days, cutoff)
