"""Matrius d'E1 amb un grup nou per prova i una variant amb tots els grups."""

from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .. import HORIZON
from ..features import WARMUP, make_features
from ..product_features import ProductFeatures
from .features import WeeklyPrices, block_origins, event_distances, sales_trend


RECENT_VARIANT = "tendencia_recent"
PRODUCT_DIRECT_VARIANTS = ("tendencia", "preus", "conjunt")
RECENT_MEAN_WINDOWS = (7, 14, 28, 56)
RECENT_FREQUENCY_WINDOWS = (14, 28, 56)
RECENT_NAMES = [
    *(f"mitjana_recent_{days}" for days in RECENT_MEAN_WINDOWS),
    *(f"frequencia_vendes_recent_{days}" for days in RECENT_FREQUENCY_WINDOWS),
    "dies_des_ultima_venda",
    "vendes_darrer_mateix_dia_setmana",
    "mitjana_4_darrers_mateix_dia_setmana",
]


def feature_groups(variant, available):
    if variant == "conjunt":
        return tuple(available)
    if variant == "tendencia_preus":
        return ("tendencia", "preus")
    if variant == RECENT_VARIANT:
        return ("tendencia", "recent")
    return (variant, )


@dataclass
class Rows:
    base: np.ndarray
    extras: dict

    def matrix(self, variant):
        columns = [self.extras[group] for group in feature_groups(variant, self.extras)]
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

    @cached_property
    def last_sale(self):
        days = np.arange(self.sales.shape[1], dtype=np.int32)
        return np.maximum.accumulate(np.where(self.sales > 0, days, -1), axis=1)

    def recent_sales(self, products, days, origins):
        """Resumeix l'històric disponible a l'origen de cada bloc de 28 dies."""
        past_weekdays = origins[:, None] + ((days - origins) % 7)[:, None] - np.array([7, 14, 21, 28])
        same_weekday = self.sales[products[:, None], past_weekdays]
        sums, nonzero = self.product_base.sums, self.product_base.nonzero
        means = [(sums[products, origins] - sums[products, origins - w]) / w for w in RECENT_MEAN_WINDOWS]
        rates = [(nonzero[products, origins] - nonzero[products, origins - w]) / w
                 for w in RECENT_FREQUENCY_WINDOWS]
        days_since_sale = np.minimum(origins - 1 - self.last_sale[products, origins - 1], 365)
        return np.column_stack([*means, *rates, days_since_sale, same_weekday[:, 0], same_weekday.mean(axis=1)])

    def product_rows(self, products, days, cutoff, *, recent=False):
        base = self.product_base.matrix(products, days, cutoff)
        origins = block_origins(days, cutoff)
        extras = {
            "esdeveniments": self.events[days],
            "tendencia": sales_trend(self.product_base.sums, products, origins),
            "preus": self.prices.features(products, days, origins),
        }
        if recent:
            extras["recent"] = self.recent_sales(products, days, origins)
        return Rows(base, extras)

    def product_sample(self, cutoff, seed, samples_per_product=32, *, recent=False):
        # Mateix ordre, nombre de dates i generador que ProductFeatures.training_sample d'E1.
        products = np.repeat(np.arange(len(self.items)), samples_per_product)
        days = np.random.default_rng(seed).integers(WARMUP, cutoff, size=len(products))
        return self.product_rows(products, days, cutoff, recent=recent), self.sales[products, days]

    def product_future(self, cutoff, *, recent=False):
        products = np.repeat(np.arange(len(self.items)), HORIZON)
        days = np.tile(np.arange(cutoff, cutoff + HORIZON), len(self.items))
        return self.product_rows(products, days, cutoff, recent=recent)
