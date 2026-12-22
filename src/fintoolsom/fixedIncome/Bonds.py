from abc import ABC, abstractmethod
from dataclasses import replace
from datetime import date
from enum import Enum
from typing import Self

import numpy as np
from scipy.optimize import brentq, newton

from .. import dates, rates
from ..dates.date_counts import date_ordinals
from ..market import Currency, CurrencyName, CurrencyPair, InterestIndex, Market
from ..rates import (
    PillarCurve,
    Rate,
    RateConvention,
)
from .Coupons import Coupon, Coupons, uniform
from .yield_convention import BondYieldConvention


class SwappedYieldMethod(Enum):
    """Methodology used by :meth:`Bond.get_swapped_yield`.

    Converts a fixed-rate bond's yield into a different ``target_currency`` as
    of ``market.t`` either by hedging each cash flow with FX forwards
    (``FX_FORWARD``) or by pairing the bond with a fixed-fixed cross-currency
    swap (``PAR_ASSET_SWAP``, ``PAR_COUPON_SWAP``).

    Attributes
    ----------
    FX_FORWARD : str
        No swap: hedges the bond cash flow by cash flow with individual FX
        forwards. The bond's dirty purchase price at ``irr`` is converted at
        cash FX, and each remaining cash flow is converted at its delivery FX
        forward. Solves numerically for the flat IRR in ``target_currency``
        that discounts those converted flows back to the converted purchase
        price.
    PAR_ASSET_SWAP : str
        Enters a fixed-fixed cross-currency swap with the same payment dates
        and amortization profile scaled by cash FX. The bond's actual remaining
        cash flows enter the source leg unchanged, while the target leg pays a
        fixed rate plus scaled amortization. Solves for the target leg's fixed
        rate so that the swap MTM equals ``(par - pv_mkt) * fx_cash``,
        offsetting the upfront difference between par and the bond's dirty
        market price.
    PAR_COUPON_SWAP : str
        First shifts every coupon rate of the bond equally in the source
        currency so that, at ``irr``, the adjusted bond trades at par (clean
        price 100). Then enters a fixed-fixed cross-currency swap where those
        par-adjusted flows enter the source leg and the target leg mirrors the
        payment dates and amortization profile scaled by cash FX. Solves for
        the target leg's fixed rate such that the swap has ``MTM = 0``.
    """

    FX_FORWARD = "fx_forward"
    PAR_ASSET_SWAP = "par_asset_swap"
    PAR_COUPON_SWAP = "par_coupon_swap"


def _delivery_pairs(source: Currency, target: Currency) -> tuple[CurrencyPair, ...]:
    """Route units of account through their settlement currency, e.g. UF via CLP."""
    path = (source, source.settlement_currency, target.settlement_currency, target)
    return tuple(CurrencyPair(a, b) for a, b in zip(path, path[1:]) if a != b)


def _convention_context(
    bond: "Bond",
    coupon: Coupon,
    convention: RateConvention,
) -> dates.AccrualContext | None:
    context = getattr(coupon, "context", None) or getattr(bond, "yield_context", None)
    if context is None and isinstance(
        convention.time_fraction, (dates.ActualActualICMA, dates.Actual365L)
    ):
        context = BondYieldConvention.from_rate_convention(convention).get_context(
            bond.start_date, bond.get_maturity_date()
        )
    return context


def _coupon_time_fraction(
    bond: "Bond",
    coupon: Coupon,
    start: date,
    end: date,
    convention: RateConvention,
) -> float:
    context = _convention_context(bond, coupon, convention)
    return float(convention.get_time_fraction(start, end, context=context))


def _solve_fixed_leg_rate(
    res: np.ndarray,
    amort: np.ndarray,
    alpha: np.ndarray,
    dfs: np.ndarray,
    target_pv: float,
    convention: RateConvention,
) -> Rate:
    """Solve for the fixed rate `r` in `convention` matching `target_pv`."""
    pv_amort = float((amort * dfs).sum())
    annuity = float((res * alpha * dfs).sum())
    if annuity <= 0:
        raise ValueError("Target leg annuity must be positive.")

    rule = convention.compounding
    linear_rate = (target_pv - pv_amort) / annuity
    if isinstance(rule, rates.Linear):
        return Rate(convention, float(linear_rate))

    def objective(r: float) -> float:
        wf = rule.get_wf_from_rate(r, alpha)
        return pv_amort + float((res * (wf - 1.0) * dfs).sum()) - target_pv

    lower = -rule.frequency if isinstance(rule, rates.Compounded) else -np.inf
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            r = newton(objective, x0=linear_rate, tol=1e-12, maxiter=100)
            if (
                r > lower
                and np.isfinite(r)
                and abs(objective(r)) <= 1e-10 * max(abs(target_pv), 1.0)
            ):
                return Rate(convention, float(r))
    except (ValueError, RuntimeError, FloatingPointError):
        pass

    sign = np.sign(objective(0.0))
    if not sign:
        return Rate(convention, 0.0)
    trial = -0.05 * sign
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        for _ in range(100):
            if trial <= lower:
                trial = np.nextafter(lower, 0.0)
            if sign * objective(trial) <= 0:
                return Rate(
                    convention,
                    brentq(objective, min(0.0, trial), max(0.0, trial), xtol=1e-14),
                )
            if trial == np.nextafter(lower, 0.0):
                break
            trial *= 2
    raise ValueError("Could not bracket a fixed swap rate for the supplied value.")


class Bond(ABC):
    """Cash flows and risk shared by bonds quoted on different market bases.

    Present values are per 100 of original principal. The settlement date
    excludes flows payable on that day.
    """

    def __init__(
        self,
        coupons: Coupons,
        currency: str,
        notional: float,
        irr_default_convention: RateConvention,
    ):
        if not isinstance(currency, str):
            raise TypeError(f"currency must be of type str. Got {type(currency)}")
        if (
            not isinstance(notional, (int, float))
            or not np.isfinite(notional)
            or notional <= 0
        ):
            raise ValueError(f"notional must be a positive number. Got {notional}")

        # Everything is calculated on base 100, then scaled to `notional`. The bond
        # rescales its own copy: the caller's coupons keep their base.
        self.currency = currency.lower()
        self.notional = float(notional)
        self._set_coupons(coupons)
        self.start_date = self.coupons.first_start_date
        self.end_dates = self.coupons.end_dates

        self.irr_default_convention = irr_default_convention
        self.yield_context: dates.AccrualContext | None = None

    def _set_coupons(self, coupons: Coupons) -> None:
        if not isinstance(coupons, Coupons):
            raise TypeError(f"coupons must be of type Coupons. Got {type(coupons)}")
        self.coupons = coupons.copy()
        self.coupons.adjust_to_notional(100)
        self.accrue_rate = self.coupons.get_accrue_rate()
        self.flows_amount = self.coupons.get_flows()

    @abstractmethod
    def copy(self) -> Self:
        """Copy the coupon table and preserve market-specific terms."""

    def __copy__(self) -> Self:
        return self.copy()

    @property
    def spreads(self) -> tuple[Rate | None, ...]:
        """One contractual spread per coupon, with None for fixed coupons."""
        return self.coupons.spreads

    @property
    def spread(self) -> Rate | None:
        """Uniform contractual spread. A step or mixed schedule raises ValueError."""
        return self.coupons.spread

    @property
    def indexes(self) -> tuple[InterestIndex | None, ...]:
        return tuple(getattr(c, "index", None) for c in self.coupons)

    @property
    def index(self) -> InterestIndex | None:
        return uniform(self.indexes, "indexes")

    @property
    def fixed_rates(self) -> tuple[Rate | None, ...]:
        """Fixed rates, implied from interest amounts for a cash coupon table."""
        return tuple(
            c.accrue_rate if isinstance(c, Coupon) else getattr(c, "rate", None)
            for c in self.coupons
        )

    @property
    def fixed_rate(self) -> Rate | None:
        return uniform(self.fixed_rates, "fixed_rates")

    def get_maturity_date(self) -> date:
        """
        Returns the maturity date of the bond.
        """
        return max(self.end_dates)

    def get_yield_time_fractions(
        self, date: date, convention: RateConvention
    ) -> np.ndarray:
        """Discount times for the remaining cash flows in the quote convention."""
        context = self.yield_context
        if context is None and isinstance(
            convention.time_fraction, (dates.ActualActualICMA, dates.Actual365L)
        ):
            # A CLBond can be quoted on an international yield basis too.
            context = BondYieldConvention.from_rate_convention(convention).get_context(
                self.start_date, self.get_maturity_date()
            )
        return convention.get_time_fraction(
            date, self.coupons.get_remaining_end_dates(date), context=context
        )

    def get_flow_discount_factors(self, date: date, irr: Rate) -> np.ndarray:
        tf = self.get_yield_time_fractions(date, irr.rate_convention)
        return irr.rate_convention.compounding.get_df_from_rate(irr.rate, tf)

    def get_flows_pv(self, date: date, irr: Rate) -> np.ndarray:
        return self.coupons.get_remaining_flows(date) * self.get_flow_discount_factors(
            date, irr
        )

    def get_present_value(self, date: date, irr: Rate) -> float:
        """PV of future cash flows per 100 of original principal."""
        return float(self.get_flows_pv(date, irr).sum())

    def _curve_value_date(self, settlement: date, curve: rates.Curve) -> date:
        """Preserve the historical curve-date convention for Chilean bonds."""
        return curve.curve_date

    def _curve_dfs(
        self, settlement: date, curve: rates.Curve, payments: list[date]
    ) -> np.ndarray:
        origin = self._curve_value_date(settlement, curve)
        dfs = curve.get_dfs(payments)
        return dfs if origin == curve.curve_date else dfs / curve.get_df(origin)

    def get_present_value_zc(self, date: date, zc_curve: rates.Curve) -> float:
        """Discount future payments to the market convention's value date."""
        payments = self.coupons.get_remaining_end_dates(date)
        dfs = self._curve_dfs(date, zc_curve, payments)
        return float((dfs * self.coupons.get_remaining_flows(date)).sum())

    def get_z_spread(
        self,
        date: date,
        irr: rates.Rate,
        zc_curve: rates.Curve,
        initial_guess: float = None,
        maxiter: int = 50,
    ) -> float:
        """
        Returns the z-spread given the internal rate of return (IRR) and a curve.
        This is, basis points of a parallel bump of the curve's continuously compounded
        Act/365 zero rates (:meth:`Curve.parallel_bump_bps`) so that IRR_value ==
        curve value.

        Args:
            date (date): date at which the z-spread is calculated.
            irr (Rate): internal rate of return to match.
            zc_curve (Curve): curve to discount bond flows.
            initial_guess (Optional, float): default is None.
            maxiter (Optional, int): Max iterations for solver. Default is 50.

        Returns:
            float: The z-spread in basis points.
        """
        irr_value = self.get_present_value(date, irr)
        remaining_end_dates = self.coupons.get_remaining_end_dates(date)
        remaining_flows = self.coupons.get_remaining_flows(date)
        origin = self._curve_value_date(date, zc_curve)
        base_dfs = self._curve_dfs(date, zc_curve, remaining_end_dates)
        base_pvs = base_dfs * remaining_flows
        if initial_guess is None:
            current_zc_value = float(base_pvs.sum())
            dv01 = self.get_dv01(date, irr)
            initial_guess = (
                (self.notional / 100) * (irr_value - current_zc_value) / dv01
            )

        # Fast exact path: parallel_bump_bps multiplies dfs by exp(-bp * 1e-4 * tau)
        # for all curves except HermiteCubicSpline (interpolates in df) or flows
        # strictly inside a non-continuous spot_rate stub.
        use_fast_path = not (
            isinstance(zc_curve, PillarCurve)
            and (
                zc_curve.interpolation_method
                is rates.InterpolationMethod.HermiteCubicSpline
                or (
                    zc_curve.spot_rate is not None
                    and (
                        (
                            origin != zc_curve.curve_date
                            and origin < zc_curve.knot_dates[0]
                        )
                        or any(d < zc_curve.knot_dates[0] for d in remaining_end_dates)
                    )
                )
            )
        )
        if use_fast_path:
            taus = (
                np.array(
                    [(d - origin).days for d in remaining_end_dates],
                    dtype=float,
                )
                / 365.0
            )
            scale = 1e-4

            def bp_val(bp_bump: float) -> float:
                return (
                    float((base_pvs * np.exp(-bp_bump * scale * taus)).sum())
                    - irr_value
                )

            def bp_deriv(bp_bump: float) -> float:
                return float(
                    -(scale * taus * base_pvs * np.exp(-bp_bump * scale * taus)).sum()
                )

            return newton(bp_val, initial_guess, fprime=bp_deriv, maxiter=maxiter)

        # Fallback: evaluate bumped copies directly without precalculating daily grids.
        if zc_curve.precalculate:
            zc_curve = replace(zc_curve, precalculate=False)

        def bp_bump_curve_value(bp_bump: float) -> float:
            bumped = zc_curve.parallel_bump_bps(float(bp_bump))
            return (
                float(
                    (
                        self._curve_dfs(date, bumped, remaining_end_dates)
                        * remaining_flows
                    ).sum()
                )
                - irr_value
            )

        result = newton(bp_bump_curve_value, initial_guess, maxiter=maxiter)
        return result

    def get_irr_from_present_value(
        self,
        date: date,
        present_value: float,
        irr_rate_convention: RateConvention | None = None,
        initial_guess: float = None,
    ) -> Rate:
        """
        Calculates the internal rate of return of a bond for a given present value.

        Args:
            date (date): The date for which the IRR is calculated.
            present_value (float): The present value of the bond.
            irr_rate_convention (RateConvention): The convention for the IRR.

        Returns:
            Rate: The internal rate of return of the bond.
        """
        convention = irr_rate_convention or self.irr_default_convention
        times = self.get_yield_time_fractions(date, convention)
        flows = self.coupons.get_remaining_flows(date)
        return self._solve_yield(flows, times, present_value, convention, initial_guess)

    def _solve_yield(
        self,
        flows: np.ndarray,
        times: np.ndarray,
        present_value: float,
        convention: RateConvention,
        initial_guess: float | None,
    ) -> Rate:
        """Invert the PV of a resolved vector, in any single currency."""
        if not len(flows) or not np.any(times > 0):
            raise ValueError("No future discounted flows for this settlement date.")
        if not np.isfinite(present_value) or present_value <= 0:
            raise ValueError("Present value must be positive and finite.")
        guess = initial_guess
        if guess is None:
            guess = self.accrue_rate.rate if self.accrue_rate is not None else 0.0
        rule = convention.compounding

        def objective(y):
            return (
                float((flows * rule.get_df_from_rate(y, times)).sum()) - present_value
            )

        # Keep the fast secant iteration for ordinary quotes. A large premium
        # can send a trial yield outside the domain of the discount function.
        lower = -np.inf
        if isinstance(rule, rates.Compounded):
            lower = -rule.frequency
        elif isinstance(rule, rates.Linear):
            lower = -1 / times.max()
        try:
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                y = newton(objective, x0=guess, tol=1e-12, maxiter=100)
                if (
                    y > lower
                    and np.isfinite(y)
                    and abs(objective(y)) <= 1e-10 * present_value
                ):
                    return Rate(convention, float(y))
        except (ValueError, RuntimeError, FloatingPointError):
            pass

        # Bracket a root from zero without crossing the lower bound.
        sign = np.sign(objective(0.0))
        if not sign:
            return Rate(convention, 0.0)
        trial = 0.05 * sign
        with np.errstate(over="ignore", under="ignore", divide="ignore"):
            for _ in range(100):
                if trial <= lower:
                    trial = np.nextafter(lower, 0.0)
                if sign * objective(trial) <= 0:
                    return Rate(
                        convention,
                        brentq(objective, min(0.0, trial), max(0.0, trial), xtol=1e-14),
                    )
                if trial == np.nextafter(lower, 0.0):
                    break
                trial *= 2
        raise ValueError("Could not bracket a yield for the supplied value.")

    def project(self, date: date, market: Market) -> Self:
        """Fixed payments already have known amounts. Floating schedules override this."""
        return self

    def get_swapped_yield(
        self,
        market: Market,
        irr: Rate,
        target_currency: Currency,
        yield_convention: RateConvention | None = None,
        method: SwappedYieldMethod = SwappedYieldMethod.PAR_COUPON_SWAP,
    ) -> Rate:
        """Convert a fixed-rate bond's yield into another currency as of ``market.t``.

        Only fixed-rate bonds (``CLBond`` or ``InternationalBond`` without
        floating coupons) are supported, and ``target_currency`` must differ
        from the bond's currency. The purchase or swap settles today
        (``market.t``), with no price or cash rounding.

        Parameters
        ----------
        market : Market
            Market providing the FX rates and discount curves required by
            ``method``.
        irr : Rate
            Bond yield to maturity in the source currency on ``market.t``.
        target_currency : Currency
            Currency in which the returned rate is expressed. Must differ from
            the bond's currency.
        yield_convention : RateConvention, optional
            Convention of the returned ``Rate``. Defaults to
            ``irr.rate_convention``.
        method : SwappedYieldMethod, default SwappedYieldMethod.PAR_COUPON_SWAP
            Conversion methodology:

            - ``SwappedYieldMethod.FX_FORWARD``: no swap; hedges the bond cash
              flow by cash flow with individual FX forwards. Converts the
              bond's dirty price at ``irr`` using cash FX and each remaining
              cash flow using its delivery FX forward, then solves numerically
              for the flat IRR in ``target_currency`` that discounts those
              converted flows back to the converted purchase price.
            - ``SwappedYieldMethod.PAR_ASSET_SWAP``: enters a fixed-fixed
              cross-currency swap mirroring the bond's payment dates and
              amortization profile scaled by cash FX. The bond's actual
              remaining cash flows enter the source leg unchanged, and the
              target leg pays a fixed rate plus scaled amortization; solves for
              the target leg's fixed rate so that the swap MTM equals
              ``(par - pv_mkt) * fx_cash`` (where ``par`` is residual plus
              accrued interest), offsetting the upfront difference from par.
            - ``SwappedYieldMethod.PAR_COUPON_SWAP``: first shifts every coupon
              rate of the bond equally in the source currency so that, at
              ``irr``, the adjusted bond trades at par (clean price 100). Then
              enters a fixed-fixed cross-currency swap with those par-adjusted
              flows on the source leg and the same payment dates and
              amortization profile scaled by cash FX on the target leg; solves
              for the target leg's fixed rate such that the swap has
              ``MTM = 0``.

        Returns
        -------
        Rate
            Equivalent yield (``FX_FORWARD``) or fixed cross-currency swap leg
            rate (``PAR_ASSET_SWAP``, ``PAR_COUPON_SWAP``) in
            ``target_currency`` under ``yield_convention`` (or
            ``irr.rate_convention`` if omitted).

        Raises
        ------
        TypeError
            If ``target_currency``, ``yield_convention`` or ``method`` has an
            invalid type.
        ValueError
            If the bond has floating coupons, ``target_currency`` equals the
            bond's currency, ``irr`` is not a finite ``Rate``, or ``market.t``
            is outside the bond's life.
        """
        if any(idx is not None for idx in self.indexes):
            raise ValueError("get_swapped_yield only supports fixed-rate bonds.")
        if not isinstance(target_currency, Currency):
            raise TypeError("target_currency must be a Currency.")
        if not isinstance(irr, Rate) or not np.isfinite(irr.rate):
            raise ValueError("irr must be a Rate with a finite value.")
        if yield_convention is not None and not isinstance(
            yield_convention, RateConvention
        ):
            raise TypeError("yield_convention must be a RateConvention.")
        if not isinstance(method, SwappedYieldMethod):
            raise TypeError("method must be a SwappedYieldMethod.")
        settlement = market.t
        if not self.start_date <= settlement < self.get_maturity_date():
            raise ValueError(
                "Market date must be on or after issue and before maturity."
            )

        source = (
            Currency.CLF
            if self.currency == "uf"
            else Currency(CurrencyName(self.currency.upper()))
        )
        if source == target_currency:
            raise ValueError("target_currency must differ from the bond's currency.")

        bond = self.project(settlement, market)
        convention = yield_convention or irr.rate_convention
        pv_mkt = bond.get_present_value(settlement, irr)
        flows = bond.coupons.get_remaining_flows(settlement)
        payments = bond.coupons.get_remaining_end_dates(settlement)

        if method is SwappedYieldMethod.FX_FORWARD:
            pv = pv_mkt
            for pair in _delivery_pairs(source, target_currency):
                pv *= market.get_cash_fx_rate(pair).value
                flows *= market._future_fx_rates_at_ordinals(
                    pair, date_ordinals(payments)
                )
            times = bond.get_yield_time_fractions(settlement, convention)
            return bond._solve_yield(flows, times, pv, convention, irr.rate)

        rem_coupons = list(bond.coupons)[-len(payments) :]
        current = rem_coupons[0]
        res = np.array([c.residual for c in rem_coupons], dtype=float)
        amort = np.array([c.amortization for c in rem_coupons], dtype=float)
        alpha_tgt = np.array(
            [
                _coupon_time_fraction(bond, c, c.start_date, c.end_date, convention)
                for c in rem_coupons
            ],
            dtype=float,
        )

        df_src = market.get_dfs(source, payments)
        df_tgt = market.get_dfs(target_currency, payments)

        current_conv = (
            getattr(current, "accrue_rate_convention", None)
            or getattr(getattr(current, "rate", None), "rate_convention", None)
            or irr.rate_convention
        )
        full_cur = _coupon_time_fraction(
            bond, current, current.start_date, current.end_date, current_conv
        )
        alpha_elapsed = (
            0.0
            if settlement == current.start_date
            else _coupon_time_fraction(
                bond, current, current.start_date, settlement, current_conv
            )
        )
        elapsed_frac = alpha_elapsed / full_cur if full_cur > 0 else 0.0
        current_interest = float(flows[0] - amort[0])
        accrued_base = current_interest * elapsed_frac

        if method is SwappedYieldMethod.PAR_ASSET_SWAP:
            par = res[0] + accrued_base
            pv_src = float((flows * df_src).sum())
            target_pv = pv_src + (par - pv_mkt)
        else:
            alpha_src = np.array(
                [
                    _coupon_time_fraction(
                        bond,
                        c,
                        c.start_date,
                        c.end_date,
                        getattr(c, "accrue_rate_convention", None)
                        or getattr(getattr(c, "rate", None), "rate_convention", None)
                        or irr.rate_convention,
                    )
                    for c in rem_coupons
                ],
                dtype=float,
            )
            times_irr = bond.get_yield_time_fractions(settlement, irr.rate_convention)
            df_irr = irr.rate_convention.compounding.get_df_from_rate(
                irr.rate, times_irr
            )
            denom = float((res * alpha_src * df_irr).sum()) - res[0] * alpha_elapsed
            if denom <= 0:
                raise ValueError("Could not adjust coupons to clean price 100.")
            delta_c = (res[0] + accrued_base - pv_mkt) / denom
            adj_flows = flows + delta_c * res * alpha_src
            target_pv = float((adj_flows * df_src).sum())

        return _solve_fixed_leg_rate(
            res, amort, alpha_tgt, df_tgt, target_pv, convention
        )

    def get_irr_with_zcc(
        self,
        date: date,
        zero_coupon_curve: rates.Curve,
        irr_rate_convention: RateConvention | None = None,
        initial_guess: float = None,
    ) -> Rate:
        """
        Calculates the internal rate of return of a bond for a given curve.

        Args:
            date (date): The date for which the IRR is calculated.
            zero_coupon_curve (Curve): A curve (e.g. a PillarCurve) that will be used to calculate the Present Value of the bond.
            irr_rate_convention (RateConvention): The convention for the IRR.

        Returns:
            Rate: The internal rate of return of the bond.
        """
        pv = self.get_present_value_zc(date, zero_coupon_curve)
        irr = self.get_irr_from_present_value(
            date, pv, irr_rate_convention, initial_guess=initial_guess
        )
        return irr

    def get_duration_from_rate(
        self,
        date: date,
        irr: rates.Rate,
        day_count_convention: dates.DayCountConventionBase = dates.ActualDayCountConvention,
        time_fraction_base: int = 365,
    ) -> float:
        """
        Calculates the bond's Macaulay duration at an IRR: Σ t · PV(flow) / PV, with
        each flow discounted at `irr`.

        Args:
            date (date): The date for which the duration is calculated.
            irr (Rate): The interest rate.
            day_count_convention (DayCountConvention): Optional. The day count convention of t. Default is Actual.
            time_fraction_base (int): The time fraction base of t. Default is 365.

        Returns:
            float: The bond duration, in years.
        """
        return self._macaulay_duration(
            date,
            self.get_flows_pv(date, irr),
            day_count_convention,
            time_fraction_base,
        )

    def get_duration_from_curve(
        self,
        date: date,
        curve: rates.Curve,
        day_count_convention: dates.DayCountConventionBase = dates.ActualDayCountConvention,
        time_fraction_base: int = 365,
    ) -> float:
        """
        Calculates the bond's duration on a discount curve: Σ t · flow · df / Σ flow · df,
        with each flow discounted on `curve` (Macaulay with the curve's dfs, the
        Fisher-Weil duration).

        The dfs may be measured from the curve's own date: dividing every df by
        df(date) cancels in the ratio, so `date` need not be the curve date.

        Args:
            date (date): The date for which the duration is calculated.
            curve (Curve): The curve that discounts the flows (e.g. a PillarCurve or a ModelCurve).
            day_count_convention (DayCountConvention): Optional. The day count convention of t. Default is Actual.
            time_fraction_base (int): The time fraction base of t. Default is 365.

        Returns:
            float: The bond duration, in years.
        """
        end_dates = self.coupons.get_remaining_end_dates(date)
        pvs = self.coupons.get_remaining_flows(date) * curve.get_dfs(end_dates)
        return self._macaulay_duration(
            date, pvs, day_count_convention, time_fraction_base
        )

    def _macaulay_duration(
        self,
        date: date,
        flows_pvs: np.ndarray,
        day_count_convention: dates.DayCountConventionBase,
        time_fraction_base: int,
    ) -> float:
        """Σ t · PV(flow) / Σ PV(flow) over the remaining flows."""
        end_dates = self.coupons.get_remaining_end_dates(date)
        tenors = day_count_convention.get_time_fraction(
            date, end_dates, time_fraction_base
        )
        # Python floats: a matured bond must raise ZeroDivisionError, not return nan.
        total_pv = float(flows_pvs.sum())
        return float((flows_pvs * tenors).sum()) / total_pv

    def get_dv01(self, date: date, irr: rates.Rate) -> float:
        """
        Value change of the bond for a 1 bp rise of `irr`: dPV/dy / 10,000, on the notional.

        The exact derivative in the IRR's own convention, with τ its year fractions:
        compounded ``-PV · D / (1 + y/m)`` (modified duration), exponential ``-PV · D``
        (Macaulay), linear ``-Σ τ · CF · DF²``.

        Args:
            date (date): The date for which the dv01 is calculated.
            irr (Rate): The interest rate.

        Returns:
            float: The dv01 of the bond (negative for a long position).
        """
        convention = irr.rate_convention
        tf = self.get_yield_time_fractions(date, convention)
        slope = convention.compounding.get_df_derivative(irr.rate, tf)
        return (
            float(self.coupons.get_remaining_flows(date) @ slope)
            * self.notional
            / 1_000_000
        )

    def get_convexity(self, date: date, irr: Rate) -> float:
        """Second derivative of PV with respect to yield, divided by PV."""
        convention = irr.rate_convention
        tf = self.get_yield_time_fractions(date, convention)
        curvature = convention.compounding.get_df_second_derivative(irr.rate, tf)
        return float(self.coupons.get_remaining_flows(date) @ curvature) / float(
            self.get_present_value(date, irr)
        )
