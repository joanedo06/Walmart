"""Variables afegides a E1. Els orígens són índexs del primer dia predit."""

import csv

import numpy as np

from .. import HORIZON, STORE


def event_distances(calendar):
    """Dies fins a l'esdeveniment més proper en cada sentit. El mateix dia val zero."""
    days = np.arange(len(calendar))
    events = np.array([i for i, row in enumerate(calendar)
                       if row.get("event_name_1") or row.get("event_name_2")], dtype=int)
    # El valor -1 identifica els extrems sense cap esdeveniment conegut.
    since = np.full(len(days), -1)
    until = since.copy()
    previous = events.searchsorted(days, side="right") - 1
    following = events.searchsorted(days)
    valid = previous >= 0
    since[valid] = days[valid] - events[previous[valid]]
    valid = following < len(events)
    until[valid] = events[following[valid]] - days[valid]
    return np.column_stack((since, until))


def block_origins(days, cutoff):
    """Simula en entrenament els mateixos blocs de 28 dies que en previsió."""
    return cutoff + ((days - cutoff) // HORIZON) * HORIZON


def sales_trend(sums, products, origins):
    """Mitjana dels darrers 28 dies menys la dels 28 anteriors, abans de l'origen."""
    return (sums[products, origins] - 2 * sums[products, origins - 28]
            + sums[products, origins - 56]) / 28


class WeeklyPrices:
    def __init__(self, path, items, calendar):
        weeks = list(dict.fromkeys(row["wm_yr_wk"] for row in calendar))
        week_index = {week: i for i, week in enumerate(weeks)}
        self.day_weeks = np.array([week_index[row["wm_yr_wk"]] for row in calendar])
        item_index = {item: i for i, item in enumerate(items)}
        prices = np.full((len(items), len(weeks)), np.nan)
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["store_id"] == STORE:
                    i, w = item_index[row["item_id"]], week_index[row["wm_yr_wk"]]
                    price = float(row["sell_price"])
                    if np.isfinite(prices[i, w]) or not np.isfinite(price) or price <= 0:
                        raise ValueError(f"Preu invàlid o duplicat: {items[i]}, {weeks[w]}")
                    prices[i, w] = price

        # Una observació per setmana. Cada columna només consulta el seu prefix.
        self.last = np.zeros_like(prices)
        self.median = np.zeros_like(prices)
        for w in range(len(weeks)):
            known = np.isfinite(prices[:, w])
            if w:
                self.last[:, w] = self.last[:, w - 1]
                self.median[:, w] = self.median[:, w - 1]
            self.last[known, w] = prices[known, w]
            if known.any():
                self.median[known, w] = np.nanmedian(prices[known, :w + 1], axis=1)

    def features(self, products, days, origins):
        """Manté el darrer preu conegut durant els 28 dies de cada bloc."""
        weeks = self.day_weeks[origins - 1]
        last = self.last[products, weeks]
        median = self.median[products, weeks]
        prior_weeks = self.day_weeks[np.minimum(days - 7, origins - 1)]
        previous = self.last[products, prior_weeks]
        relative = np.divide(last, median, out=np.ones_like(last), where=median > 0)
        weekly_change = np.divide(last - previous, previous, out=np.zeros_like(last), where=previous > 0)
        return np.column_stack((last, relative, 100 * weekly_change, last == 0, previous == 0))
