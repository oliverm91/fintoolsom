"""Point-in-time market reconstruction from dated closes and fixing vintages."""

from __future__ import annotations

from collections.abc import Mapping
from copy import copy, deepcopy
from dataclasses import dataclass
from datetime import date

from ..dates import last_known_uf_date
from .currencies import Currency, CurrencyPair, FX_RateData
from .curve_history import CurveHistory
from .index import Index
from .index_history import RateHistory
from .market import Market


@dataclass(frozen=True)
class DiscountCurveKey:
    """Discounting currency and the index under which the curve was built."""

    currency: Currency
    collateral: Index | None


class _Vintages:
    """Store a value once per revision, keyed by effective day and first observation."""

    def __init__(self):
        self.series = {}

    def add(self, key, day, observations):
        series = self.series.setdefault(key, {})
        for effective, value in observations.items():
            versions = series.setdefault(effective, [])
            if not versions or versions[-1][1] != value:
                versions.append((day, copy(value)))

    def read(self, key, cutoff):
        result = {}
        for effective, versions in self.series[key].items():
            for observed, value in reversed(versions):
                if observed <= cutoff:
                    result[effective] = copy(value)
                    break
        if not result:
            raise KeyError(f"No observations for {key} by {cutoff}")
        return dict(sorted(result.items()))


class QuoteHistory:
    def __init__(self, quotes=None):
        self.quotes = {}
        for day, items in sorted((quotes or {}).items()):
            items = tuple(items)
            if any(q.quote_date != day for q in items):
                raise ValueError(f"Quote date differs from {day}")
            self.quotes[day] = items

    def __getitem__(self, day):
        return self.quotes[day]

    @property
    def dates(self):
        return tuple(self.quotes)

    def between(self, start=date.min, end=date.max):
        return QuoteHistory(
            {day: items for day, items in self.quotes.items() if start <= day <= end}
        )


class VolatilitySurfaceHistory:
    def __init__(self, surfaces):
        self.surfaces = dict(sorted(surfaces.items()))

    def __getitem__(self, day):
        return self.surfaces[day]

    @property
    def dates(self):
        return tuple(self.surfaces)

    def between(self, start=date.min, end=date.max):
        return VolatilitySurfaceHistory(
            {day: s for day, s in self.surfaces.items() if start <= day <= end}
        )


class MarketHistory:
    """History indexed by information date. An input Market is a known-data snapshot.

    Include already published future levels in a snapshot only from their release
    date. Pass dated snapshots in any order. Revisions apply from the first close
    containing them.
    """

    @classmethod
    def from_markets(cls, markets: Mapping[date, Market], quotes=None):
        return cls(markets, quotes)

    def __init__(self, markets: Mapping[date, Market], quotes=None):
        self.quotes_history = QuoteHistory(quotes)
        self._indices = _Vintages()
        self._rates = _Vintages()
        self._fx = _Vintages()
        self._definitions = {}
        self._funding = {}
        self._keys = {}
        self._surfaces = {}
        self._cap_floor_surfaces = {}
        self._swaption_cubes = {}
        self._curves = {}
        for day, market in sorted(markets.items()):
            if market.t != day:
                raise ValueError(f"Market date differs from {day}")
            self._funding[day] = market.risk_free_index
            self._keys[day] = tuple(market.curves)
            for key, curve in market.curves.items():
                if curve.curve_date != day:
                    raise ValueError(f"Curve date differs from {day}")
                if isinstance(key, Currency):
                    key = DiscountCurveKey(key, market.risk_free_index)
                self._curves.setdefault(key, {})[day] = curve
            for pair, surface in market.volatility_surfaces.items():
                self._surfaces.setdefault(pair, {})[day] = surface
            for index, surface in market.cap_floor_vol_surfaces.items():
                self._cap_floor_surfaces.setdefault(index, {})[day] = surface
            for index, cube in market.swaption_vol_cubes.items():
                self._swaption_cubes.setdefault(index, {})[day] = cube
            for key, series in market.indexes_history.items():
                identity = (type(series), series.index)
                if self._definitions.setdefault(key, identity) != identity:
                    raise ValueError(f"Incompatible index histories for {key}")
                values = (
                    series.rates if isinstance(series, RateHistory) else series.values
                )
                filled = getattr(series, "_filled_dates", set())
                observed = {
                    d: v for d, v in values.items() if d <= day and d not in filled
                }
                self._indices.add(key, day, observed)
            for name, values in market.interest_rates.items():
                self._rates.add(
                    name, day, {d: v for d, v in values.items() if d <= day}
                )
            for pair, series in market.fx_history.items():
                currencies = {pair.base_currency, pair.quote_currency}
                limit = (
                    last_known_uf_date(day)
                    if currencies == {Currency.CLF, Currency.CLP}
                    else day
                )
                self._fx.add(
                    pair,
                    day,
                    {d: r for d, r in series.historic_data.items() if d <= limit},
                )

    @property
    def dates(self):
        return tuple(self._funding)

    def as_of(self, day: date) -> MarketHistoryView:
        return MarketHistoryView(self, day)

    def get_market(self, day: date) -> Market:
        return self.as_of(day).get_market()

    def get_curve_history(self, key, collateral=None):
        return self.as_of(date.max).get_curve_history(key, collateral)

    def get_index_history(self, name):
        return self.as_of(date.max).get_index_history(name)

    def get_rate_history(self, name):
        return self.as_of(date.max).get_rate_history(name)

    def get_fx_history(self, pair):
        return self.as_of(date.max).get_fx_history(pair)

    def get_volatility_surface_history(self, pair):
        return self.as_of(date.max).get_volatility_surface_history(pair)

    def get_cap_floor_vol_surface_history(self, index):
        return self.as_of(date.max).get_cap_floor_vol_surface_history(index)

    def get_swaption_vol_cube_history(self, index):
        return self.as_of(date.max).get_swaption_vol_cube_history(index)


@dataclass(frozen=True)
class MarketHistoryView:
    _history: MarketHistory
    t: date

    @property
    def dates(self):
        return tuple(d for d in self._history.dates if d <= self.t)

    @property
    def quotes_history(self):
        return self._history.quotes_history.between(end=self.t)

    def get_index_history(self, name: str | Index):
        key = (name if isinstance(name, str) else name.name).upper()
        cls, index = self._history._definitions[key]
        return cls(index, self._history._indices.read(key, self.t))

    def get_fx_history(self, pair: CurrencyPair):
        return FX_RateData(pair, self._history._fx.read(pair, self.t))

    def get_rate_history(self, name):
        return self._history._rates.read(name.upper(), self.t)

    def get_volatility_surface_history(self, pair):
        return VolatilitySurfaceHistory(
            {d: s for d, s in self._history._surfaces[pair].items() if d <= self.t}
        )

    def get_cap_floor_vol_surface_history(self, index):
        return VolatilitySurfaceHistory(
            {
                d: s
                for d, s in self._history._cap_floor_surfaces[index].items()
                if d <= self.t
            }
        )

    def get_swaption_vol_cube_history(self, index):
        return VolatilitySurfaceHistory(
            {
                d: s
                for d, s in self._history._swaption_cubes[index].items()
                if d <= self.t
            }
        )

    def get_curve_history(self, key, collateral=None):
        curves = self._history._curves
        if isinstance(key, DiscountCurveKey):
            collateral = key.collateral
            key = key.currency
        if isinstance(key, Currency):
            if collateral is None:
                candidates = {
                    k.collateral
                    for k, series in curves.items()
                    if isinstance(k, DiscountCurveKey)
                    and k.currency == key
                    and min(series) <= self.t
                }
                candidates.update(
                    idx
                    for d, idx in self._history._funding.items()
                    if d <= self.t and idx is not None and idx.currency == key
                )
                if len(candidates) > 1:
                    raise ValueError(f"Specify collateral for {key}")
                collateral = next(iter(candidates), None)
            if collateral is not None and collateral.currency == key:
                key = collateral
            else:
                key = DiscountCurveKey(key, collateral)
        elif collateral is not None:
            raise ValueError("Use a currency key for collateral-specific discounting")
        return CurveHistory({d: c for d, c in curves[key].items() if d <= self.t})

    def get_market(self) -> Market:
        h = self._history
        day = self.t
        funding = h._funding[day]
        curves = {}
        for key in h._keys[day]:
            role = DiscountCurveKey(key, funding) if isinstance(key, Currency) else key
            curves[key] = h._curves[role][day].copy()
        surfaces = {
            pair: deepcopy(s[day]) for pair, s in h._surfaces.items() if day in s
        }
        cap_surfaces = {
            idx: deepcopy(s[day])
            for idx, s in h._cap_floor_surfaces.items()
            if day in s
        }
        swaption_cubes = {
            idx: deepcopy(c[day])
            for idx, c in h._swaption_cubes.items()
            if day in c
        }
        return Market(
            day,
            risk_free_index=funding,
            curves=curves,
            volatility_surfaces=surfaces,
            cap_floor_vol_surfaces=cap_surfaces,
            swaption_vol_cubes=swaption_cubes,
            history=self,
        )

    def populate(self, market: Market):
        if market.t != self.t:
            raise ValueError("History cutoff differs from market date")
        h = self._history
        for source, output, read in (
            (h._indices, market.indexes_history, self.get_index_history),
            (h._fx, market.fx_history, self.get_fx_history),
            (h._rates, market.interest_rates, lambda key: h._rates.read(key, self.t)),
        ):
            for key in source.series:
                if key in output:
                    continue
                try:
                    output[key] = read(key)
                except KeyError:
                    continue
