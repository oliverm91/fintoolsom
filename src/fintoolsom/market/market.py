from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import TYPE_CHECKING

import numpy as np

from .currencies import Currency, CurrencyPair, FX_Rate, FX_RateData
from .index import Index
from .index_history import IndexHistory
from ..rates import Rate, Curve
from ..dates import Calendar, get_calendar
from ..dates.date_counts import date_ordinals

if TYPE_CHECKING:
    from .market_history import MarketHistoryView

    # Deferred: volatility_surface imports derivatives.calculator, which imports
    # Swap (derivatives.swaps -> market.currencies), so a runtime import here
    # would cycle back into this module before Market is defined.
    from .rate_vol_surface import CapFloorVolSurface, SwaptionVolCube
    from .volatility_surface import VolatilitySurface

_ONE_DAY = timedelta(days=1)


@dataclass(frozen=True, slots=True)
class CurveKey:
    """Named auxiliary discount curve, independent of funding/index roles."""

    name: str
    currency: Currency

    def __post_init__(self):
        if not self.name.strip() or not isinstance(self.currency, Currency):
            raise ValueError("A curve requires a name and a Currency")


@dataclass(slots=True)
class Market:
    t: date
    fx_history: dict[CurrencyPair, FX_RateData] = field(default_factory=dict)
    indexes_history: dict[str, IndexHistory] = field(default_factory=dict)
    interest_rates: dict[str, dict[date, Rate]] = field(default_factory=dict)

    # The market's funding index (Chile: ICP): the numeraire its discount curves are
    # built under. Uncollateralised flows in its currency discount on its curve.
    risk_free_index: Index | None = None

    # Every curve, under the key that gives it its role:
    #   Index    (ICP, SOFR, a term index): projects that index and discounts with it;
    #            the risk-free index's curve also discounts its currency.
    #   Currency (e.g. USD under ICP): discounts that currency under the risk-free
    #            index, implied from cross-currency products. Not the risk-free
    #            index's own currency, which discounts on the index's curve.
    # Collateralised discounting across currencies is not stored: get_dfs derives it.
    curves: dict[Index | Currency | CurveKey, Curve] = field(default_factory=dict)
    volatility_surfaces: dict[CurrencyPair, VolatilitySurface] = field(
        default_factory=dict
    )
    cap_floor_vol_surfaces: dict[Index, CapFloorVolSurface] = field(
        default_factory=dict
    )
    swaption_vol_cubes: dict[Index, SwaptionVolCube] = field(default_factory=dict)
    history: MarketHistoryView | None = field(
        default=None, kw_only=True, repr=False, compare=False
    )

    def __post_init__(self):
        if self.history is not None:
            self.history.populate(self)
        if self.risk_free_index is not None and self.risk_free_index.currency is None:
            raise ValueError(
                f"risk_free_index '{self.risk_free_index.name}' needs a currency: it funds that currency."
            )
        given = dict(self.curves)
        self.curves = {}
        for key, curve in given.items():
            self.set_curve(key, curve)
        fxs_to_add = {}
        for cp, fx_data in self.fx_history.items():
            # Check fx_history FX_RateData is correctly mapped to CurrencyPairs.
            if cp != fx_data.currency_pair:
                raise ValueError(
                    f"fx_history contained a key-value pair inconsistent in CurrencyPair. Key: {cp}, Value CurrencyPair: {fx_data.currency_pair}"
                )
            # Add inverted data
            if cp.invert() not in self.fx_history:
                fxs_to_add[cp.invert()] = fx_data.invert()
        for cp, fx_data in fxs_to_add.items():
            self.fx_history[cp] = fx_data

        for k in list(self.interest_rates.keys()):
            v = self.interest_rates.pop(k)
            self.interest_rates[k.upper()] = v

        for k in list(self.indexes_history.keys()):
            v = self.indexes_history.pop(k)
            self.indexes_history[k.upper()] = v

    def age(self, future_date: date) -> Market:
        """Return an independent market carried to a strictly later date.

        Rebase each curve by its discount factor at the new date. Generate
        missing index fixings from projection curves and spot quotes from
        settlement-date forwards. Previously loaded fixings and published UF
        levels take precedence. An FX pair missing a funding curve retains
        its history only, with a warning. Volatilities roll by forward total
        variance at each quoted delta.

        The date must precede every curve's horizon. No subsequent market
        observations, random shocks or recalibration of rate curves enter.
        The returned market is detached from any historical view.
        """
        from ._aging import age_market

        return age_market(self, future_date)

    # ── Curves ───────────────────────────────────────────────────────────────

    def set_curve(self, key: Index | Currency | CurveKey, curve: Curve) -> None:
        """Store `curve` under `key`, replacing any curve stored there.

        Under an ``Index`` the curve projects that index; under a ``Currency`` it
        discounts that currency under :attr:`risk_free_index`. Indexes are equal by
        name: keeping names unique is the caller's responsibility.

        Raises
        ------
        TypeError
            If `curve` is not a :class:`Curve`, or `key` is neither an ``Index`` nor
            a ``Currency`` nor a named ``CurveKey``.
        ValueError
            If the curve date differs from the market date, or if `key` is the
            currency of :attr:`risk_free_index`: that currency
            discounts on the index's own curve.
        """
        if not isinstance(curve, Curve):
            raise TypeError(
                f"Market curves must be Curve instances, got {type(curve).__name__}."
            )
        if not isinstance(key, (Index, Currency, CurveKey)):
            raise TypeError(
                f"Market curves are keyed by Index or Currency or CurveKey, got {type(key).__name__}."
            )
        rfi = self.risk_free_index
        if isinstance(key, Currency) and rfi is not None and key == rfi.currency:
            raise ValueError(
                f"{key} is the currency of the risk-free index '{rfi.name}': it "
                f"discounts on that index's curve; store the curve under the index."
            )
        if curve.curve_date != self.t:
            raise ValueError(
                f"Curve date {curve.curve_date} for {key} differs from market date {self.t}."
            )
        self.curves[key] = curve

    def get_index_curve(self, index: Index) -> Curve:
        """Curve of `index`: it projects the index and discounts with it.

        Raises
        ------
        KeyError
            If the market has no curve for `index`.
        """
        try:
            return self.curves[index]
        except KeyError:
            raise KeyError(f"No index curve for '{index.name}' in market.") from None

    def get_discount_curve(self, currency: Currency) -> Curve:
        """Uncollateralised discount curve of `currency` under :attr:`risk_free_index`.

        The risk-free index's own curve for its currency, else the curve stored under
        `currency`.

        Raises
        ------
        ValueError
            If the market has no risk-free index.
        KeyError
            If no curve was stored for `currency`.
        """
        rfi = self.risk_free_index
        if rfi is None:
            raise ValueError(
                "Market has no risk_free_index; cannot resolve discount curves."
            )
        if currency == rfi.currency:
            return self.get_index_curve(rfi)
        try:
            return self.curves[currency]
        except KeyError:
            raise KeyError(
                f"No discount curve for {currency} under '{rfi.name}' in market."
            ) from None

    def get_dfs(
        self,
        currency: Currency,
        dates: list[date],
        *,
        collateral: Index | None = None,
    ) -> np.ndarray:
        """Discount factors of `currency` flows paid on `dates`.

        Uncollateralised: one curve, :meth:`get_discount_curve`. Collateral in the
        flows' currency: the collateral index's curve. Collateral in another
        currency: ``disc(ccy) * curve(collateral) / disc(collateral.ccy)``.

        Parameters
        ----------
        currency : Currency
            Currency of the flows.
        dates : list of date
            Payment dates.
        collateral : Index, optional
            CSA collateral index; None means uncollateralised.

        Returns
        -------
        numpy.ndarray
        """
        return self._dfs_at_ordinals(
            currency, date_ordinals(dates), collateral=collateral
        )

    def _dfs_at_ordinals(
        self,
        currency: Currency,
        ordinals: np.ndarray,
        *,
        collateral: Index | None = None,
    ) -> np.ndarray:
        """:meth:`get_dfs` for dates already held as integer ordinals."""
        if collateral is None:
            return self.get_discount_curve(currency)._dfs_at_ordinals(ordinals)
        if collateral.currency == currency:
            return self.get_index_curve(collateral)._dfs_at_ordinals(ordinals)
        return (
            self.get_discount_curve(currency)._dfs_at_ordinals(ordinals)
            * self.get_index_curve(collateral)._dfs_at_ordinals(ordinals)
            / self.get_discount_curve(collateral.currency)._dfs_at_ordinals(ordinals)
        )

    def get_df(
        self,
        currency: Currency,
        t: date,
        *,
        collateral: Index | None = None,
    ) -> float:
        """Single-date :meth:`get_dfs`."""
        return float(self.get_dfs(currency, [t], collateral=collateral)[0])

    def get_accrual(
        self, index: Index, start: date | list[date], end: date | list[date]
    ) -> float | np.ndarray:
        """Projected interest of `index` per unit notional over ``[start, end]``.

        From the index's curve: its wealth factor - 1. One date pair, or aligned
        sequences of start and end dates.

        Raises
        ------
        KeyError
            If the market has no curve for `index`.
        """
        return self.get_index_curve(index).get_accrual(start, end)

    def _accrual_at_ordinals(
        self, index: Index, starts: np.ndarray, ends: np.ndarray
    ) -> np.ndarray:
        """:meth:`get_accrual` for aligned dates already held as integer ordinals."""
        return self.get_index_curve(index)._accrual_at_ordinals(starts, ends)

    def add_index(self, history: IndexHistory):
        """Register `history` under its index name (case-insensitive)."""
        self.indexes_history[history.name.upper()] = history

    def get_index(self, name: str) -> IndexHistory:
        """History of the index `name` (case-insensitive).

        Raises
        ------
        KeyError
            If no history is registered under `name`.
        """
        name = name.upper()
        if name in self.indexes_history:
            return self.indexes_history[name]
        raise KeyError(f"Index {name} not found in market.")

    def get_rate(self, t: date, name: str, use_closest_past_rate: bool = False) -> Rate:
        """Rate `name` fixed on `t`, from ``interest_rates``.

        Parameters
        ----------
        t : date
            Fixing date.
        name : str
            Rate series name.
        use_closest_past_rate : bool, default False
            Fall back to the latest fixing before `t` when there is none on `t`.

        Returns
        -------
        Rate

        Raises
        ------
        ValueError
            If the series is unknown, or no fixing is found.
        """
        if name not in self.interest_rates:
            raise ValueError(f"Rate {name} not found.")
        series = self.interest_rates[name]
        if t in series:
            return series[t]
        if not use_closest_past_rate:
            raise ValueError(f"Rate {name} not found for date {t}.")
        # The latest fixing before t: fixings are days apart, so step back a day at a
        # time and scan the whole series only after a month without one.
        d = t
        for _ in range(31):
            d -= _ONE_DAY
            if d in series:
                return series[d]
        past_dates = [d for d in series if d < t]
        if not past_dates:
            raise ValueError(
                f"Rate {name} not found for date {t} and there were no past dates."
            )
        return series[max(past_dates)]

    def accrue_rates_reset_business_days(
        self,
        notional: float,
        rate_name: str,
        start_date: date,
        end_date: date,
        fixing_lag: int = 0,
        calendar: Calendar = None,
        use_closest_past_rate_for_fixing: bool = False,
    ) -> float:
        if calendar is None:
            calendar = get_calendar()
        if fixing_lag < 0:
            raise ValueError(
                f"fixing_lag must be greater than or equal to 0. Got {fixing_lag}."
            )
        if start_date > end_date:
            raise ValueError(
                f"Start date must be earlier than end date. Start date: {start_date}, End date: {end_date}."
            )
        t = start_date
        acrrued_interest = 0
        while t < end_date:
            reset_date = calendar.add_business_days(t, -fixing_lag)
            rate = self.get_rate(
                reset_date,
                rate_name,
                use_closest_past_rate=use_closest_past_rate_for_fixing,
            )
            next_business_day = calendar.add_business_days(t, 1)
            acrrued_interest += rate.get_accrued_interest(
                notional + acrrued_interest, t, min(next_business_day, end_date)
            )
            t = calendar.add_business_days(t, 1)

        return acrrued_interest

    def accrue_rates_custom_reset_days(
        self,
        notional: float,
        rate_name: str,
        start_date: date,
        end_date: date,
        reset_dates: list[date],
        use_closest_past_rate_for_fixing: bool = False,
    ) -> float:
        reset_dates.sort()
        if reset_dates[0] > start_date:
            raise ValueError(
                f"First reset date must be on or before the start date. Got Start date: {start_date} and min reset date: {reset_dates[0]}."
            )
        if start_date > end_date:
            raise ValueError(
                f"Start date must be earlier than end date. Start date: {start_date}, End date: {end_date}."
            )
        t = start_date
        reset_counter = 0
        acrrued_interest = 0
        while t < end_date:
            reset_date = reset_dates[reset_counter]
            rate = self.get_rate(
                reset_date,
                rate_name,
                use_closest_past_rate=use_closest_past_rate_for_fixing,
            )

            # If we have reached the end of the reset dates, we need to accrue till the end date. Case when custom dates are within accrual period
            if reset_counter == len(reset_dates) - 1:
                next_t = end_date
            else:
                next_t = reset_dates[reset_counter + 1]

            # If we have not reach the end of reset dates AND next_t is after end_date, we need to accrue till the end date. Case when custom dates are after accrual period
            if next_t > end_date:
                next_t = end_date  # As t becomes next_t, loop will end.
            acrrued_interest += rate.get_accrued_interest(
                notional + acrrued_interest, t, next_t
            )
            reset_counter += 1
            t = next_t
        return acrrued_interest

    def accrue_rates_single_reset_day(
        self,
        notional: float,
        rate_name: str,
        start_date: date,
        end_date: date,
        reset_date: date,
        use_closest_past_rate_for_fixing: bool = False,
    ) -> float:
        if start_date > end_date:
            raise ValueError(
                f"Start date must be earlier than end date. Start date: {start_date}, End date: {end_date}."
            )
        if reset_date > start_date:
            raise ValueError(
                f"Reset date must be earlier than start date. Reset date: {reset_date}, Start date: {start_date}."
            )
        rate = self.get_rate(
            reset_date,
            rate_name,
            use_closest_past_rate=use_closest_past_rate_for_fixing,
        )
        return rate.get_accrued_interest(notional, start_date, end_date)

    def get_volatility_surface(self, currency_pair: CurrencyPair) -> VolatilitySurface:
        if currency_pair not in self.volatility_surfaces:
            raise KeyError(
                f"No volatility surface found for currency pair {currency_pair}."
            )
        return self.volatility_surfaces[currency_pair]

    def set_cap_floor_vol_surface(
        self, index: Index, surface: CapFloorVolSurface
    ) -> None:
        """Store a stripped cap/floor volatility surface under ``index``."""
        self.cap_floor_vol_surfaces[index] = surface

    def get_cap_floor_vol_surface(self, index: Index) -> CapFloorVolSurface:
        """Return the cap/floor volatility surface stored for ``index``."""
        if index not in self.cap_floor_vol_surfaces:
            raise KeyError(
                f"No cap/floor volatility surface found for index '{index.name}'."
            )
        return self.cap_floor_vol_surfaces[index]

    def set_swaption_vol_cube(self, index: Index, cube: SwaptionVolCube) -> None:
        """Store a swaption volatility cube under ``index``."""
        self.swaption_vol_cubes[index] = cube

    def get_swaption_vol_cube(self, index: Index) -> SwaptionVolCube:
        """Return the swaption volatility cube stored for ``index``."""
        if index not in self.swaption_vol_cubes:
            raise KeyError(
                f"No swaption volatility cube found for index '{index.name}'."
            )
        return self.swaption_vol_cubes[index]

    def get_fx_known_until(self, currency_pair: CurrencyPair) -> date:
        """Last date whose rate of `currency_pair` is known as of ``self.t``.

        The latest date loaded for the pair when it is on or after ``self.t``,
        else ``self.t``. A traded pair has nothing loaded after today, so this is
        today; the UF (CLF/CLP) is published ahead of time, so loading its
        published levels makes them known (see
        :func:`fintoolsom.dates.last_known_uf_date`). Rates after this date
        are projected on the curves; do not load assumed levels (e.g. from a
        forecast CPI) unless they are to be treated as fixed.

        Parameters
        ----------
        currency_pair : CurrencyPair
            Pair considered.

        Returns
        -------
        date
        """
        data = self.fx_history.get(currency_pair)
        latest = None if data is None else data.latest_date()
        return self.t if latest is None else max(self.t, latest)

    def add_fx_rate(self, t: date, fx_rate: FX_Rate):
        """Store `fx_rate` at `t`, together with its inverse.

        Parameters
        ----------
        t : date
            Fixing date.
        fx_rate : FX_Rate
            Rate to store.
        """
        for fxr in (fx_rate, fx_rate.invert()):
            data = self.fx_history.get(fxr.currency_pair)
            if data is None:
                self.fx_history[fxr.currency_pair] = FX_RateData(
                    fxr.currency_pair, {t: fxr}
                )
            else:
                data.add_date(t, fxr)

    def get_fx_rate(self, t: date, currency_pair: CurrencyPair) -> FX_Rate:
        """FX rate of `currency_pair` at `t` (1 for a currency against itself).

        Parameters
        ----------
        t : date
            Fixing date.
        currency_pair : CurrencyPair
            Pair to look up.

        Returns
        -------
        FX_Rate

        Raises
        ------
        KeyError
            If the pair or the date is not loaded.
        """
        if currency_pair.base_currency == currency_pair.quote_currency:
            return FX_Rate(currency_pair, 1.0)
        if currency_pair in self.fx_history:
            return self.fx_history[currency_pair].get_fx_rate(t)
        raise KeyError(f"No {currency_pair} data loaded in market.")

    def get_cash_fx_rate(self, currency_pair: CurrencyPair) -> FX_Rate:
        """Today's exchange rate for immediate delivery, implied by the spot quote.

        The spot quote settles on the pair's spot date. Both funding curves are
        required for a nonzero lag. Published UF levels already have same-day value.
        """
        spot = self.get_fx_rate(self.t, currency_pair)
        if currency_pair.base_currency == currency_pair.quote_currency:
            return spot
        settlement = currency_pair.get_spot_date(self.t)
        if settlement == self.t:
            return spot
        return FX_Rate(currency_pair, self._cash_fx_value(spot, settlement))

    def _cash_fx_value(self, spot: FX_Rate, settlement: date) -> float:
        """Convert a quote with a known settlement date, including in a compiled batch."""
        pair = spot.currency_pair
        base = self.get_discount_curve(pair.base_currency).get_df(settlement)
        quote = self.get_discount_curve(pair.quote_currency).get_df(settlement)
        return spot.value * quote / base

    def get_future_fx_rate(self, t: date, currency_pair: CurrencyPair) -> FX_Rate:
        """FX rate of `currency_pair` fixing at `t`: known, or projected on the curves.

        Let ``L = get_fx_known_until(currency_pair)``: :attr:`t` for a traded
        pair, the last published date for a pair priced by an index known ahead
        of time (the UF, up to the 9th of next month once CPI is out). A fixing
        on or before ``L`` is the loaded rate (:meth:`get_fx_rate`); a later one
        is projected from the rate at ``L``, settling at ``s = pair.get_spot_date(L)``,
        using the funding curves (:meth:`get_discount_curve`)::

            FX(t) = FX(L) * [df_base(t) / df_base(s)] / [df_quote(t) / df_quote(s)]

        For UF, s = L. For a traded pair, FX(s) is the quoted spot. Under a
        common CSA the collateral adjustment of both currencies cancels in this
        ratio, so the funding curves are used regardless of collateral.

        Parameters
        ----------
        t : date
            Fixing date, after :attr:`t`; use :meth:`get_fx_rate` for earlier ones.
        currency_pair : CurrencyPair
            Pair to project.

        Returns
        -------
        FX_Rate

        Raises
        ------
        ValueError
            If `t` is not after :attr:`t`.
        KeyError
            If a known fixing, the rate at ``L`` or a funding curve is not loaded.
        """
        if t <= self.t:
            raise ValueError(
                f"get_future_fx_rate needs a date after the market date {self.t}; "
                f"got {t}. Use get_fx_rate for known rates."
            )
        if t <= self.get_fx_known_until(currency_pair):
            return self.get_fx_rate(t, currency_pair)
        rate = self._future_fx_rates_at_ordinals(
            currency_pair, np.array([t.toordinal()])
        )[0]
        return FX_Rate(currency_pair, float(rate))

    def _future_fx_rates_at_ordinals(
        self,
        currency_pair: CurrencyPair,
        ordinals: np.ndarray,
        *,
        settlement: date | None = None,
    ) -> np.ndarray:
        """:meth:`get_future_fx_rate` values for dates held as integer ordinals.

        Unlike :meth:`get_future_fx_rate`, dates on or before :attr:`t` are allowed
        and read the history (a fixed but unpaid swap flow).
        """
        base, quote = currency_pair.base_currency, currency_pair.quote_currency
        if base == quote:
            return np.ones(len(ordinals))
        known_until = self.get_fx_known_until(currency_pair)
        last_known = known_until.toordinal()
        known = ordinals <= last_known
        fx = np.empty(len(ordinals))
        for i in np.where(known)[0]:
            fx[i] = self.get_fx_rate(
                date.fromordinal(int(ordinals[i])), currency_pair
            ).value
        if (~known).any():
            anchor = self.get_fx_rate(known_until, currency_pair).value
            settlement = settlement or currency_pair.get_spot_date(known_until)
            nodes = np.concatenate(([settlement.toordinal()], ordinals[~known]))
            df_base = self.get_discount_curve(base)._dfs_at_ordinals(nodes)
            df_quote = self.get_discount_curve(quote)._dfs_at_ordinals(nodes)
            fx[~known] = (
                anchor * (df_base[1:] / df_base[0]) / (df_quote[1:] / df_quote[0])
            )
        return fx

    def convert_value_currency(
        self, value: float, from_currency: Currency, to_currency: Currency
    ) -> float:
        """Convert a present value at the cash rate (:meth:`get_cash_fx_rate`).

        Raises
        ------
        KeyError
            If the spot rate or a required funding curve is missing.
        """
        if from_currency == to_currency:
            return value
        pair = CurrencyPair(from_currency, to_currency)
        return value * self.get_cash_fx_rate(pair).value

    def convert_future_value_currency(
        self, value: float, from_currency: Currency, to_currency: Currency, t: date
    ) -> float:
        """`value` in `from_currency` at `t` converted to `to_currency` at the FX
        fixing of `t` (:meth:`get_future_fx_rate`).

        Raises
        ------
        ValueError
            If `t` is not after :attr:`t`.
        KeyError
            As :meth:`get_future_fx_rate`.
        """
        pair = CurrencyPair(from_currency, to_currency)
        return value * self.get_future_fx_rate(t, pair).value
