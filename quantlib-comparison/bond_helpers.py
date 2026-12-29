"""Comparison helpers for day counts, rate compounding, accrued interest and international bonds."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Sequence

from dateutil.relativedelta import relativedelta
import pandas as pd
import QuantLib as ql

from fintoolsom.dates import (
    AccrualContext,
    Actual360,
    Actual365,
    Actual36525,
    ActualActualICMA,
    ActualActualISDA,
    NL365,
    Thirty360BondBasis,
    Thirty360US,
    ThirtyE360,
    ThirtyE360ISDA,
    TimeFraction,
)
from fintoolsom.fixedIncome import (
    BondYieldConvention,
    Coupon,
    Coupons,
    InternationalBond,
)
from fintoolsom.rates import Compounded, Continuous, Linear, Rate, RateConvention

import ql_compat as qc


# ── 1. Day Count & Time Fraction Comparison ─────────────────────────────────


def compare_day_counts(
    date_pairs: Sequence[tuple[str, date, date, date | None, date | None, int | None]],
) -> pd.DataFrame:
    """Compare year fractions across all shared day-count conventions.

    Each item in ``date_pairs`` is
    ``(label, start, end, ref_start, ref_end, frequency)``.
    ``ref_start``/``ref_end``/``frequency`` are used by Actual/Actual (ICMA);
    ``ref_end`` is also passed as ``termination_date`` for 30E/360 ISDA tests.
    """
    conventions: list[tuple[str, TimeFraction, bool]] = [
        ("Act/360", Actual360(), False),
        ("Act/365F", Actual365(), False),
        ("Act/365.25", Actual36525(), False),
        ("NL/365", NL365(), False),
        ("Act/Act ISDA", ActualActualISDA(), False),
        ("Act/Act ICMA", ActualActualICMA(), True),
        ("30/360 US (SIA)", Thirty360US(), False),
        ("30/360 BondBasis", Thirty360BondBasis(), False),
        ("30E/360 (Eurobond)", ThirtyE360(), False),
        ("30E/360 ISDA", ThirtyE360ISDA(), False),
    ]

    rows = []
    for label, d1, d2, ref_start, ref_end, freq in date_pairs:
        qd1, qd2 = qc.to_ql_date(d1), qc.to_ql_date(d2)
        for name, tf, needs_ref in conventions:
            if needs_ref:
                if ref_start is None or ref_end is None or freq is None:
                    continue
                ctx = AccrualContext(
                    frequency=freq,
                    reference_start=ref_start,
                    reference_end=ref_end,
                )
                ft_val = float(tf.get_time_fraction(d1, d2, context=ctx))
                ql_dc = ql.ActualActual(ql.ActualActual.ISMA)
                ql_val = float(
                    ql_dc.yearFraction(
                        qd1, qd2, qc.to_ql_date(ref_start), qc.to_ql_date(ref_end)
                    )
                )
            elif isinstance(tf, ThirtyE360ISDA):
                term = ref_end
                ctx = AccrualContext(termination_date=term) if term else None
                ft_val = float(tf.get_time_fraction(d1, d2, context=ctx))
                ql_dc = qc.to_ql_day_counter(tf, termination_date=term)
                ql_val = float(ql_dc.yearFraction(qd1, qd2))
            else:
                ft_val = float(tf.get_time_fraction(d1, d2))
                ql_dc = qc.to_ql_day_counter(tf)
                ql_val = float(ql_dc.yearFraction(qd1, qd2))

            rows.append(
                {
                    "period": label,
                    "start": d1,
                    "end": d2,
                    "convention": name,
                    "fintoolsom": ft_val,
                    "quantlib": ql_val,
                }
            )
    return qc.build_comparison_df(rows)


# ── 2. Rate Compounding / Discount Factor Comparison ────────────────────────


def compare_rate_compounding(
    start: date,
    end: date,
    rate_value: float = 0.0525,
) -> pd.DataFrame:
    """Compare wealth factors and discount factors across compounding rules."""
    specs: list[tuple[str, RateConvention]] = [
        ("Linear Act/360", RateConvention(Linear(), Actual360())),
        ("Linear Act/365F", RateConvention(Linear(), Actual365())),
        ("Compounded Annual Act/365F", RateConvention(Compounded(1), Actual365())),
        (
            "Compounded Semiannual 30/360 US",
            RateConvention(Compounded(2), Thirty360US()),
        ),
        ("Compounded Quarterly Act/360", RateConvention(Compounded(4), Actual360())),
        ("Compounded Monthly Act/365F", RateConvention(Compounded(12), Actual365())),
        ("Continuous Act/365F", RateConvention(Continuous(), Actual365())),
        ("Continuous Act/Act ISDA", RateConvention(Continuous(), ActualActualISDA())),
    ]
    qd1, qd2 = qc.to_ql_date(start), qc.to_ql_date(end)
    rows = []
    for name, conv in specs:
        ft_rate = Rate(conv, rate_value)
        ft_df = float(ft_rate.get_discount_factor(start, end))
        ft_wf = float(ft_rate.get_wealth_factor(start, end))

        ql_dc = qc.to_ql_day_counter(conv.time_fraction)
        ql_comp, ql_freq = qc.to_ql_compounding(conv)
        ql_ir = ql.InterestRate(rate_value, ql_dc, ql_comp, ql_freq)
        ql_df = float(ql_ir.discountFactor(qd1, qd2))
        ql_wf = float(ql_ir.compoundFactor(qd1, qd2))

        # Round-trip implied rate from DF
        ft_rt = float(Rate.from_discount_factor(conv, ft_df, start, end).rate)
        ql_rt = float(
            ql_ir.impliedRate(ql_wf, ql_dc, ql_comp, ql_freq, qd1, qd2).rate()
        )

        rows.append(
            {
                "convention": name,
                "ft_df": ft_df,
                "ql_df": ql_df,
                "df_diff": ft_df - ql_df,
                "ft_wf": ft_wf,
                "ql_wf": ql_wf,
                "wf_diff": ft_wf - ql_wf,
                "rt_rate_diff_bps": (ft_rt - ql_rt) * 1e4,
            }
        )
    return pd.DataFrame(rows)


# ── 3. International Bond Conventions & Pricing Comparison ──────────────────


@dataclass(frozen=True)
class BondConventionSpec:
    """Paired fintoolsom + QuantLib specification for a bullet fixed-rate bond."""

    name: str
    currency: str
    coupon_rate: float
    frequency: int
    accrual_tf: TimeFraction
    yield_conv: RateConvention
    issue_date: date
    maturity_date: date
    notional: float = 1_000_000.0


def build_paired_bullet_bond(
    spec: BondConventionSpec,
) -> tuple[InternationalBond, ql.FixedRateBond]:
    """Build identical bullet fixed-rate bonds in fintoolsom and QuantLib.

    Uses unadjusted calendar dates (NullCalendar / Unadjusted) so both engines
    share the exact same coupon accrual dates and payment dates.
    """
    months_step = 12 // spec.frequency
    dates: list[date] = [spec.issue_date]
    k = 1
    while True:
        nxt = spec.issue_date + relativedelta(months=months_step * k)
        dates.append(nxt)
        if nxt >= spec.maturity_date:
            break
        k += 1
    if dates[-1] != spec.maturity_date:
        raise ValueError(
            f"Schedule from {spec.issue_date} with freq={spec.frequency} "
            f"does not land on maturity {spec.maturity_date} (landed on {dates[-1]})."
        )

    accrual_rc = RateConvention(Linear(), spec.accrual_tf)
    ql_accrual_dc = qc.to_ql_day_counter(
        spec.accrual_tf, termination_date=spec.maturity_date
    )

    coupon_list: list[Coupon] = []
    for a, b in zip(dates[:-1], dates[1:]):
        ctx = (
            AccrualContext(
                frequency=spec.frequency,
                reference_start=a,
                reference_end=b,
                termination_date=spec.maturity_date,
            )
            if isinstance(spec.accrual_tf, (ActualActualICMA, ThirtyE360ISDA))
            else None
        )
        alpha = float(spec.accrual_tf.get_time_fraction(a, b, context=ctx))
        interest = 100.0 * spec.coupon_rate * alpha
        amort = 100.0 if b == dates[-1] else 0.0
        coupon_list.append(
            Coupon(amort, interest, 100.0, a, b, accrual_rc, context=ctx)
        )

    byc = BondYieldConvention(
        spec.yield_conv,
        frequency=spec.frequency,
        reference_dates=tuple(dates),
    )
    ft_bond = InternationalBond(
        Coupons(coupon_list),
        spec.currency,
        spec.notional,
        yield_convention=byc,
    )

    ql_schedule = ql.Schedule(
        qc.to_ql_date(spec.issue_date),
        qc.to_ql_date(spec.maturity_date),
        ql.Period(qc.to_ql_frequency(spec.frequency)),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    ql_bond = ql.FixedRateBond(
        0,
        100.0,
        ql_schedule,
        [spec.coupon_rate],
        ql_accrual_dc,
    )
    return ft_bond, ql_bond


def default_bond_specs() -> list[BondConventionSpec]:
    """Six standard international bond market conventions."""
    issue = date(2024, 2, 15)
    mat_5y = date(2029, 2, 15)
    mat_7y = date(2031, 2, 15)
    return [
        BondConventionSpec(
            name="US Treasury (Act/Act ICMA, SA)",
            currency="usd",
            coupon_rate=0.045,
            frequency=2,
            accrual_tf=ActualActualICMA(),
            yield_conv=RateConvention(Compounded(2), ActualActualICMA()),
            issue_date=issue,
            maturity_date=mat_5y,
        ),
        BondConventionSpec(
            name="US Corporate (30/360 US, SA)",
            currency="usd",
            coupon_rate=0.055,
            frequency=2,
            accrual_tf=Thirty360US(),
            yield_conv=RateConvention(Compounded(2), Thirty360US()),
            issue_date=issue,
            maturity_date=mat_5y,
        ),
        BondConventionSpec(
            name="Eurobond (Act/Act ICMA, Annual)",
            currency="eur",
            coupon_rate=0.0375,
            frequency=1,
            accrual_tf=ActualActualICMA(),
            yield_conv=RateConvention(Compounded(1), ActualActualICMA()),
            issue_date=issue,
            maturity_date=mat_7y,
        ),
        BondConventionSpec(
            name="Eurobond 30E/360 (Annual)",
            currency="eur",
            coupon_rate=0.040,
            frequency=1,
            accrual_tf=ThirtyE360(),
            yield_conv=RateConvention(Compounded(1), ThirtyE360()),
            issue_date=issue,
            maturity_date=mat_7y,
        ),
        BondConventionSpec(
            name="Act/365F Semiannual",
            currency="usd",
            coupon_rate=0.050,
            frequency=2,
            accrual_tf=Actual365(),
            yield_conv=RateConvention(Compounded(2), Actual365()),
            issue_date=issue,
            maturity_date=mat_5y,
        ),
        BondConventionSpec(
            name="Act/360 Quarterly",
            currency="usd",
            coupon_rate=0.048,
            frequency=4,
            accrual_tf=Actual360(),
            yield_conv=RateConvention(Compounded(4), Actual360()),
            issue_date=issue,
            maturity_date=mat_5y,
        ),
        BondConventionSpec(
            name="Continuous Yield (Act/365F, SA cpn)",
            currency="usd",
            coupon_rate=0.050,
            frequency=2,
            accrual_tf=Actual365(),
            yield_conv=RateConvention(Continuous(), Actual365()),
            issue_date=issue,
            maturity_date=mat_5y,
        ),
    ]


def compare_accrued_interest(
    specs: Sequence[BondConventionSpec],
    settlement_dates: Sequence[date],
) -> pd.DataFrame:
    """Compare accrued interest per 100 face across conventions and dates."""
    rows = []
    for spec in specs:
        ft_bond, ql_bond = build_paired_bullet_bond(spec)
        for s in settlement_dates:
            qc.set_eval_date(s)
            ft_acc = float(ft_bond.get_accrued_interest(s))
            ql_acc = float(ql_bond.accruedAmount(qc.to_ql_date(s)))
            rows.append(
                {
                    "bond": spec.name,
                    "settlement": s,
                    "fintoolsom": ft_acc,
                    "quantlib": ql_acc,
                }
            )
    return qc.build_comparison_df(rows)


def compare_clean_price_to_yield(
    specs: Sequence[BondConventionSpec],
    settlement: date,
    clean_prices: Sequence[float] = (88.0, 95.0, 100.0, 105.0, 114.0),
) -> pd.DataFrame:
    """Compare clean -> dirty -> yield -> modified duration -> DV01 across specs."""
    qc.set_eval_date(settlement)
    qs = qc.to_ql_date(settlement)
    rows = []
    for spec in specs:
        ft_bond, ql_bond = build_paired_bullet_bond(spec)
        ql_ydc = qc.to_ql_day_counter(
            spec.yield_conv.time_fraction, termination_date=spec.maturity_date
        )
        ql_comp, ql_freq = qc.to_ql_compounding(spec.yield_conv)

        for cp in clean_prices:
            val = ft_bond.valuate(settlement, clean_price=cp)
            ft_yield = float(val.irr.rate)
            ft_dirty = float(val.dirty_price)
            ft_acc = float(val.accrued_interest)
            ft_dv01 = float(ft_bond.get_dv01(settlement, val.irr))

            ql_acc = float(ql_bond.accruedAmount(qs))
            ql_dirty = cp + ql_acc
            ql_yield = float(
                ql_bond.bondYield(
                    ql.BondPrice(cp, ql.BondPrice.Clean),
                    ql_ydc,
                    ql_comp,
                    ql_freq,
                    qs,
                    1e-12,
                    200,
                )
            )
            # Round-trip clean price from yield
            ql_clean_rt = float(
                ql_bond.cleanPrice(ql_yield, ql_ydc, ql_comp, ql_freq, qs)
            )
            ft_clean_rt = float(ft_bond.valuate(settlement, irr=val.irr).clean_price)

            # Modified duration & DV01 (signed, on bond notional)
            ql_mod_dur = float(
                ql.BondFunctions.duration(
                    ql_bond,
                    ql_yield,
                    ql_ydc,
                    ql_comp,
                    ql_freq,
                    ql.Duration.Modified,
                    qs,
                )
            )
            # Analytic DV01 = -ModDur * DirtyPrice * (Notional / 100) * 1e-4
            # Also verify via central +/- 1bp bump in QL
            p_up = float(
                ql_bond.dirtyPrice(ql_yield + 1e-4, ql_ydc, ql_comp, ql_freq, qs)
            )
            p_dn = float(
                ql_bond.dirtyPrice(ql_yield - 1e-4, ql_ydc, ql_comp, ql_freq, qs)
            )
            ql_dv01_bump = (p_up - p_dn) / 2.0 * (spec.notional / 100.0)

            rows.append(
                {
                    "bond": spec.name,
                    "clean_price": cp,
                    "ft_accrued": ft_acc,
                    "ql_accrued": ql_acc,
                    "accrued_diff": ft_acc - ql_acc,
                    "ft_yield": ft_yield,
                    "ql_yield": ql_yield,
                    "yield_diff_bps": (ft_yield - ql_yield) * 1e4,
                    "ft_dirty": ft_dirty,
                    "ql_dirty": ql_dirty,
                    "ft_dv01": ft_dv01,
                    "ql_dv01": ql_dv01_bump,
                    "dv01_diff": ft_dv01 - ql_dv01_bump,
                    "ql_mod_dur": ql_mod_dur,
                    "clean_rt_diff": ft_clean_rt - ql_clean_rt,
                }
            )
    return pd.DataFrame(rows)


def compare_amortizing_bond(
    settlement: date, clean_price: float = 98.5
) -> pd.DataFrame:
    """Compare an amortizing fixed-rate bond (equal principal repayments) in FT vs QL."""
    issue = date(2024, 1, 15)
    dates = [issue + relativedelta(months=6 * i) for i in range(9)]  # 4Y semiannual
    n_cpns = len(dates) - 1
    coupon_rate = 0.052
    amort_per_period = 100.0 / n_cpns
    accrual_tf = Thirty360US()
    accrual_rc = RateConvention(Linear(), accrual_tf)
    yield_conv = RateConvention(Compounded(2), Thirty360US())

    coupons = []
    residual = 100.0
    for a, b in zip(dates[:-1], dates[1:]):
        alpha = float(accrual_tf.get_time_fraction(a, b))
        interest = residual * coupon_rate * alpha
        amort = residual if b == dates[-1] else amort_per_period
        coupons.append(Coupon(amort, interest, residual, a, b, accrual_rc))
        residual -= amort

    ft_bond = InternationalBond(
        Coupons(coupons),
        "usd",
        1_000_000.0,
        yield_convention=BondYieldConvention(
            yield_conv, frequency=2, reference_dates=tuple(dates)
        ),
    )

    # QuantLib AmortizingFixedRateBond takes outstanding notionals per period
    qc.set_eval_date(settlement)
    qs = qc.to_ql_date(settlement)
    ql_schedule = ql.Schedule(
        qc.to_ql_date(issue),
        qc.to_ql_date(dates[-1]),
        ql.Period(ql.Semiannual),
        ql.NullCalendar(),
        ql.Unadjusted,
        ql.Unadjusted,
        ql.DateGeneration.Backward,
        False,
    )
    notionals = [100.0 - i * amort_per_period for i in range(n_cpns)]
    ql_bond = ql.AmortizingFixedRateBond(
        0,
        notionals,
        ql_schedule,
        [coupon_rate],
        ql.Thirty360(ql.Thirty360.USA),
    )

    val = ft_bond.valuate(settlement, clean_price=clean_price)
    ql_dc = ql.Thirty360(ql.Thirty360.USA)
    # Note: QuantLib cleanPrice / accruedAmount are per 100 of *current* outstanding notional!
    ql_acc = float(ql_bond.accruedAmount(qs))
    ql_yield = float(
        ql_bond.bondYield(
            ql.BondPrice(clean_price, ql.BondPrice.Clean),
            ql_dc,
            ql.Compounded,
            ql.Semiannual,
            qs,
            1e-12,
            200,
        )
    )
    ql_dirty_per_outstanding = clean_price + ql_acc
    # Outstanding factor at settlement
    outstanding_factor = float(ql_bond.notional(qs)) / 100.0
    ql_pv_orig = ql_dirty_per_outstanding * outstanding_factor

    return pd.DataFrame(
        [
            {
                "metric": "Accrued Interest (per 100 outst.)",
                "fintoolsom": val.accrued_interest,
                "quantlib": ql_acc,
                "diff": val.accrued_interest - ql_acc,
            },
            {
                "metric": "Dirty Price (per 100 outst.)",
                "fintoolsom": val.dirty_price,
                "quantlib": ql_dirty_per_outstanding,
                "diff": val.dirty_price - ql_dirty_per_outstanding,
            },
            {
                "metric": "Present Value (per 100 orig.)",
                "fintoolsom": val.present_value,
                "quantlib": ql_pv_orig,
                "diff": val.present_value - ql_pv_orig,
            },
            {
                "metric": "Yield to Maturity (%)",
                "fintoolsom": val.irr.rate * 100.0,
                "quantlib": ql_yield * 100.0,
                "diff": (val.irr.rate - ql_yield) * 100.0,
            },
        ]
    )
