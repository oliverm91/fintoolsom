from abc import ABC, abstractmethod
from dataclasses import replace
from datetime import date
from typing import Self

import numpy as np
from scipy.optimize import newton

from .. import dates, rates
from ..rates import (
    PillarCurve,
    Rate,
    RateConvention,
)
from .Coupons import Coupons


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
        if not isinstance(coupons, Coupons):
            raise TypeError(f"coupons must be of type Coupons. Got {type(coupons)}")
        if not isinstance(currency, str):
            raise TypeError(f"currency must be of type str. Got {type(currency)}")
        if not isinstance(notional, (int, float)) or notional <= 0:
            raise ValueError(f"notional must be a positive number. Got {notional}")

        # Everything is calculated on base 100, then scaled to `notional`. The bond
        # rescales its own copy: the caller's coupons keep their base.
        self.coupons = coupons.copy()
        self.currency = currency.lower()
        self.notional = float(notional)
        self.coupons.adjust_to_notional(100)
        self.start_date = self.coupons.first_start_date
        self.end_dates = self.coupons.end_dates
        self.accrue_rate = self.coupons.get_accrue_rate()
        self.flows_amount = self.coupons.get_flows()

        self.irr_default_convention = irr_default_convention

    @abstractmethod
    def copy(self) -> Self:
        """Copy the coupon table and preserve market-specific terms."""

    def __copy__(self) -> Self:
        return self.copy()

    def get_maturity_date(self) -> date:
        """
        Returns the maturity date of the bond.
        """
        return max(self.end_dates)

    def get_accrued_interest(self, date: date, rate: Rate = None) -> float:
        accrued_interest = self.coupons.get_accrued_interest(date, rate)
        return accrued_interest

    def get_yield_time_fractions(
        self, date: date, convention: RateConvention
    ) -> np.ndarray:
        """Discount times for the remaining cash flows in the quote convention."""
        return convention.get_time_fraction(
            date, self.coupons.get_remaining_end_dates(date)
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

    def get_present_value_zc(self, date: date, zc_curve: rates.Curve) -> float:
        """
        Returns present value discounting the remaining flows on a curve.
        ----------
            date (date): date at which the present value is calculated.
            zc_curve (Curve): curve to discount bond flows (e.g. a PillarCurve), from
                its curve date.
        ----
        Returns:
        ----
            present_value (float): present value of the bond at the given date.
        """
        remaining_end_dates = self.coupons.get_remaining_end_dates(date)
        remaining_flows = self.coupons.get_remaining_flows(date)
        flows_pv = zc_curve.get_dfs(remaining_end_dates) * remaining_flows
        pv = flows_pv.sum()
        return pv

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
        ----------
            date (date): date at which the z-spread is calculated.
            irr (Rate): internal rate of return to match.
            zc_curve (Curve): curve to discount bond flows.
            initial_guess (Optional, float): default is None.
            maxiter (Optional, int): Max iterations for solver. Default is 50.
        ----
        Returns:
        ----
            z_spread (int): the z-spread in basis points.
        """
        irr_value = self.get_present_value(date, irr)
        remaining_end_dates = self.coupons.get_remaining_end_dates(date)
        remaining_flows = self.coupons.get_remaining_flows(date)
        base_dfs = zc_curve.get_dfs(remaining_end_dates)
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
                    and any(d < zc_curve.knot_dates[0] for d in remaining_end_dates)
                )
            )
        )
        if use_fast_path:
            taus = (
                np.array(
                    [(d - zc_curve.curve_date).days for d in remaining_end_dates],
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
                float((bumped.get_dfs(remaining_end_dates) * remaining_flows).sum())
                - irr_value
            )

        result = newton(bp_bump_curve_value, initial_guess, maxiter=maxiter)
        return result

    def get_irr_from_present_value(
        self,
        date: date,
        present_value: float,
        irr_rate_convention: RateConvention,
        initial_guess: float = None,
    ) -> Rate:
        """
        Calculates the internal rate of return of a bond for a given present value.
        --------
        Parameters:
        ----
            date (date): The date for which the IRR is calculated.
            present_value (float): The present value of the bond.
            irr_rate_convention (RateConvention): The convention for the IRR.
        ----
        Returns:
        ----
            irr (Rate): The internal rate of return of the bond.
        """
        irr_initial_guess = (
            self.accrue_rate.rate if initial_guess is None else initial_guess
        )

        def objective_function(irr_value: float) -> float:
            return (
                self.get_present_value(date, Rate(irr_rate_convention, irr_value))
                - present_value
            )

        irr_value = newton(
            objective_function, x0=irr_initial_guess, tol=1e-8, maxiter=100
        )
        irr = rates.Rate(irr_rate_convention, irr_value)
        return irr

    def get_irr_with_zcc(
        self,
        date: date,
        zero_coupon_curve: rates.Curve,
        irr_rate_convention: RateConvention,
        initial_guess: float = None,
    ) -> Rate:
        """
        Calculates the internal rate of return of a bond for a given curve.
        --------
        Parameters:
        ----
            date (date): The date for which the IRR is calculated.
            zero_coupon_curve (Curve): A curve (e.g. a PillarCurve) that will be used to calculate the Present Value of the bond.
            irr_rate_convention (RateConvention): The convention for the IRR.
        ----
        Returns:
        ----
            irr (Rate): The internal rate of return of the bond.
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
        ----------
        Parameters:
        ----
            date (date): The date for which the duration is calculated.
            irr (Rate): The interest rate.
            day_count_convention (DayCountConvention): Optional. The day count convention of t. Default is Actual.
            time_fraction_base (int): The time fraction base of t. Default is 365.
        ----
        Returns:
        ----
            duration (float): The bond duration, in years.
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
        ----------
        Parameters:
        ----
            date (date): The date for which the duration is calculated.
            curve (Curve): The curve that discounts the flows (e.g. a PillarCurve or a ModelCurve).
            day_count_convention (DayCountConvention): Optional. The day count convention of t. Default is Actual.
            time_fraction_base (int): The time fraction base of t. Default is 365.
        ----
        Returns:
        ----
            duration (float): The bond duration, in years.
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
        ----------
        Parameters:
        ----
            date (date): The date for which the dv01 is calculated.
            irr (Rate): The interest rate.
        ----
        Returns:
        ----
            dv01 (float): The dv01 of the bond (negative for a long position).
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
