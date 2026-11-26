"""Experiment 0: columnes originals, sense transformar l'històric de vendes.

El mostreig i l'ordre de les files s'hereten de l'experiment 1. Només es
substitueix la construcció de X; les vendes continuen essent les etiquetes y.
"""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from .. import HORIZON
from ..features import WARMUP
from ..product_features import ProductFeatures

CALENDAR_COLUMNS = (
    "wday", "month", "year", "event_name_1", "event_type_1",
    "event_name_2", "event_type_2", "snap_CA",
)
CATEGORICAL_COLUMNS = (
    "wday", "month", "event_name_1", "event_type_1", "event_name_2", "event_type_2",
)
NUMERIC_COLUMNS = ("year", "snap_CA")


def calendar_rows(calendar, days) -> np.ndarray:
    """Llegeix literalment columnes del CSV, sense derivar variables de date."""
    rows = [[calendar[int(day)][name] for name in CALENDAR_COLUMNS] for day in days]
    if not rows:
        raise ValueError("No hi ha files de calendari")
    return np.asarray(rows, dtype=object)


class OriginalEncoder:
    """Codificació ajustada només a les files d'entrenament de cada model."""

    def __init__(self, products: bool = False):
        self.columns = CALENDAR_COLUMNS + (("dept_id",) if products else ())
        categories = CATEGORICAL_COLUMNS + (("dept_id",) if products else ())
        self.transformer = ColumnTransformer([
            ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             [self.columns.index(name) for name in categories]),
            ("original", "passthrough", [self.columns.index(name) for name in NUMERIC_COLUMNS]),
        ])

    def fit_transform(self, rows, dtype=float):
        matrix = self.transformer.fit_transform(rows)
        self.names = list(self.transformer.get_feature_names_out(self.columns))
        return self._finite(matrix, dtype)

    def transform(self, rows, dtype=float):
        return self._finite(self.transformer.transform(rows), dtype)

    @staticmethod
    def _finite(matrix, dtype):
        values = np.asarray(matrix, dtype=dtype)
        if not np.isfinite(values).all():
            raise ValueError("Variables originals amb valors no finits")
        return values


class OriginalProductFeatures(ProductFeatures):
    """Mateixos training_sample/forecast_matrix que E1, sense construir retards."""

    def __init__(self, sales: np.ndarray, calendar, departments: list[str]):
        self.sales = np.asarray(sales, dtype=np.float32)
        self.calendar = calendar
        self.departments = np.asarray(departments)

    def matrix(self, products, days, observed_until: int) -> np.ndarray:
        products = np.asarray(products, dtype=int)
        days = np.asarray(days, dtype=int)
        if products.shape != days.shape or products.ndim != 1:
            raise ValueError("Cal una parella producte/dia per fila")
        if (np.any(days < WARMUP) or np.any(days >= len(self.calendar))
                or np.any(days >= observed_until + HORIZON)):
            raise ValueError("Dies fora del disseny de l'experiment 1")
        if (observed_until > self.sales.shape[1] or np.any(products < 0)
                or np.any(products >= self.sales.shape[0])):
            raise ValueError("Producte o origen fora de l'històric")
        return np.column_stack((calendar_rows(self.calendar, days), self.departments[products]))
