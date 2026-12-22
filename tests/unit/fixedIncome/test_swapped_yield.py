from datetime import date, timedelta

import pytest

from fintoolsom.fixedIncome import (
    InternationalBond,
    OvernightCoupon,
    SwappedYieldMethod,
)
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FX_Rate,
    Market,
    OvernightInterestPriceIndex,
    OvernightRateHistory,
    OvernightRateIndex,
)
from fintoolsom.rates import (
    CL_BOND_YIELD,
    CONTINUOUS,
    SOFR_CONVENTION,
    US_BOND_YIELD,
    Rate,
)
from tests.factories.clbond_factory import bullet_clbond, bullet_coupons
from tests.factories.curve_factory import flat_curve

T = date(2025, 1, 6)
USDCLP = CurrencyPair(Currency.USD, Currency.CLP)
ICP = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)


@pytest.fixture
def market():
    m = Market(
        T,
        risk_free_index=ICP,
        curves={
            ICP: flat_curve(T, 0.06),
            Currency.USD: flat_curve(T, 0.04),
            SOFR: flat_curve(T, 0.035),
        },
    )
    m.add_fx_rate(T, FX_Rate(USDCLP, 900))
    return m


@pytest.mark.parametrize("rate", [0.05, -0.01])
def test_flat_curves_change_continuous_yield_by_funding_differential(market, rate):
    # The USD funding curve is deliberately different from the SOFR projection curve.
    usd = InternationalBond(bullet_coupons(T, 10, 2.5), "usd", 1_000_000)
    clp = bullet_clbond(T, 10, 3.0)
    irr = Rate(CONTINUOUS, rate)
    for note, ccy, delta in [(usd, Currency.CLP, 0.02), (clp, Currency.USD, -0.02)]:
        old_flows = note.coupons.get_remaining_flows(T)
        result = note.get_swapped_yield(
            market, irr, ccy, method=SwappedYieldMethod.FX_FORWARD
        )
        assert result.rate_convention == CONTINUOUS
        assert result.rate == pytest.approx(rate + delta, abs=1e-12)
        assert note.coupons.get_remaining_flows(T) == pytest.approx(old_flows)


def test_clbond_to_icma_and_same_currency_raises(market):
    note = bullet_clbond(T, 10, 3)
    irr = Rate(CL_BOND_YIELD, 0.06)
    y = note.get_swapped_yield(
        market,
        irr,
        Currency.USD,
        US_BOND_YIELD,
        SwappedYieldMethod.FX_FORWARD,
    )
    assert y.rate_convention == US_BOND_YIELD
    converted = sum(
        c.flow
        * market.get_future_fx_rate(c.end_date, USDCLP.invert()).value
        / (1 + y.rate / 2) ** i
        for i, c in enumerate(note.coupons, 1)
    )
    assert converted * market.get_cash_fx_rate(USDCLP).value == pytest.approx(
        note.get_present_value(T, irr), abs=1e-10
    )
    no_curves = Market(T)
    for method in SwappedYieldMethod:
        with pytest.raises(ValueError, match="differ"):
            note.get_swapped_yield(no_curves, irr, Currency.CLP, method=method)


def test_floating_coupon_raises(market):
    start, mid, end = date(2025, 1, 3), date(2025, 4, 3), date(2025, 7, 3)
    spread = Rate(SOFR_CONVENTION, 0.01)
    note = InternationalBond(
        [
            OvernightCoupon(
                100, 40, start, mid, mid + timedelta(days=1), spread, index=SOFR
            ),
            OvernightCoupon(
                60, 60, mid, end, end + timedelta(days=4), spread, index=SOFR
            ),
        ],
        "USD",
        1000,
    )
    market.add_index(OvernightRateHistory(SOFR, {start: Rate(SOFR_CONVENTION, 0.031)}))
    irr = Rate(US_BOND_YIELD, 0.055)
    with pytest.raises(ValueError, match="fixed-rate"):
        note.get_swapped_yield(market, irr, Currency.CLP)


def test_uf_known_until_and_usd_via_clp(market):
    note = bullet_clbond(T, 2, 1, currency="clf")
    ufclp = CurrencyPair(Currency.CLF, Currency.CLP)
    market.set_curve(Currency.CLF, flat_curve(T, 0.01))
    market.add_fx_rate(T, FX_Rate(ufclp, 39000))
    market.add_fx_rate(T + timedelta(days=2), FX_Rate(ufclp, 39012))
    irr = Rate(CONTINUOUS, 0.02)
    clp = note.get_swapped_yield(
        market, irr, Currency.CLP, method=SwappedYieldMethod.FX_FORWARD
    )
    usd = note.get_swapped_yield(
        market, irr, Currency.USD, method=SwappedYieldMethod.FX_FORWARD
    )
    assert usd.rate == pytest.approx(clp.rate - 0.02, abs=1e-12)
    target = sum(
        c.flow
        * market.get_future_fx_rate(c.end_date, ufclp).value
        * clp.get_discount_factor(T, c.end_date)
        for c in note.coupons
    )
    assert target == pytest.approx(39000 * note.get_present_value(T, irr), rel=1e-12)


def test_bad_market_date_or_missing_fx():
    bond = bullet_clbond(T, 2, 1)
    irr = Rate(CL_BOND_YIELD, 0.04)
    for market_date in (T - timedelta(days=1), bond.get_maturity_date()):
        with pytest.raises(ValueError, match="Market date"):
            bond.get_swapped_yield(Market(market_date), irr, Currency.USD)
    with pytest.raises(KeyError, match="CLP/USD"):
        bond.get_swapped_yield(
            Market(T), irr, Currency.USD, method=SwappedYieldMethod.FX_FORWARD
        )
    with pytest.raises(ValueError, match="risk_free_index"):
        bond.get_swapped_yield(Market(T), irr, Currency.USD)
    with pytest.raises(TypeError, match="SwappedYieldMethod"):
        bond.get_swapped_yield(Market(T), irr, Currency.USD, method="fx_forward")


def test_par_asset_swap_and_par_coupon_swap_at_par(market):
    # 5% semiannual USD bullet bond (10 coupons of 2.5)
    bond = InternationalBond(bullet_coupons(T, 10, 2.5), "usd", 1_000_000)
    irr = Rate(US_BOND_YIELD, 0.05)
    asw = bond.get_swapped_yield(
        market, irr, Currency.CLP, method=SwappedYieldMethod.PAR_ASSET_SWAP
    )
    pcs = bond.get_swapped_yield(market, irr, Currency.CLP)
    assert pcs.rate == pytest.approx(
        bond.get_swapped_yield(
            market, irr, Currency.CLP, method=SwappedYieldMethod.PAR_COUPON_SWAP
        ).rate,
        abs=1e-15,
    )
    # At clean price == 100 (par) on issue date, both methods agree identically.
    assert asw.rate_convention == US_BOND_YIELD
    assert pcs.rate_convention == US_BOND_YIELD
    assert asw.rate == pytest.approx(pcs.rate, abs=1e-12)
    # Check swap MTM condition directly: PV_tgt(c_B) == PV_src(bond)
    payments = bond.coupons.get_remaining_end_dates(T)
    df_src = market.get_dfs(Currency.USD, payments)
    df_tgt = market.get_dfs(Currency.CLP, payments)
    pv_src = float((bond.coupons.get_remaining_flows(T) * df_src).sum())
    pv_tgt = sum(
        (100 * asw.rate * 0.5 + (100 if i == 9 else 0)) * df_tgt[i] for i in range(10)
    )
    assert pv_tgt == pytest.approx(pv_src, rel=1e-10)


def test_par_asset_swap_and_par_coupon_swap_discount_bond(market):
    # Bond trading below par (coupon 5%, yield 7%)
    bond = InternationalBond(bullet_coupons(T, 10, 2.5), "usd", 1_000_000)
    irr = Rate(US_BOND_YIELD, 0.07)
    asw = bond.get_swapped_yield(
        market, irr, Currency.CLP, method=SwappedYieldMethod.PAR_ASSET_SWAP
    )
    pcs = bond.get_swapped_yield(market, irr, Currency.CLP)
    assert pcs.rate == pytest.approx(
        bond.get_swapped_yield(
            market, irr, Currency.CLP, method=SwappedYieldMethod.PAR_COUPON_SWAP
        ).rate,
        abs=1e-15,
    )
    # Buying below par increases both equivalent fixed coupons above par swap rate.
    asw_par = bond.get_swapped_yield(
        market,
        Rate(US_BOND_YIELD, 0.05),
        Currency.CLP,
        method=SwappedYieldMethod.PAR_ASSET_SWAP,
    )
    assert asw.rate > asw_par.rate
    assert pcs.rate > asw_par.rate
    # Verify exact Par Asset Swap MTM condition: PV_tgt - PV_src == par - pv_mkt
    payments = bond.coupons.get_remaining_end_dates(T)
    df_src = market.get_dfs(Currency.USD, payments)
    df_tgt = market.get_dfs(Currency.CLP, payments)
    pv_src = float((bond.coupons.get_remaining_flows(T) * df_src).sum())
    pv_mkt = bond.get_present_value(T, irr)
    pv_tgt = sum(
        (100 * asw.rate * 0.5 + (100 if i == 9 else 0)) * df_tgt[i] for i in range(10)
    )
    assert pv_tgt - pv_src == pytest.approx(100.0 - pv_mkt, abs=1e-10)


def test_clbond_to_usd_icma_all_methods(market):
    bond = bullet_clbond(T, 10, 2.5)
    irr = Rate(CL_BOND_YIELD, 0.0567)
    results = {
        m: bond.get_swapped_yield(market, irr, Currency.USD, US_BOND_YIELD, m)
        for m in SwappedYieldMethod
    }
    for rate in results.values():
        assert rate.rate_convention == US_BOND_YIELD
        assert 0.02 < rate.rate < 0.05
    # On flat curves with modest discount, all three methods agree closely (~10 bp).
    vals = [r.rate for r in results.values()]
    assert max(vals) - min(vals) < 10e-4


def test_par_coupon_swap_mid_coupon_matches_clean_price_100():
    # Settlement mid-first coupon (+73 calendar days vs 30E/360 accrued).
    issue = date(2025, 1, 6)
    s = issue + timedelta(days=73)
    m = Market(
        s,
        risk_free_index=ICP,
        curves={
            ICP: flat_curve(s, 0.06),
            Currency.USD: flat_curve(s, 0.04),
            SOFR: flat_curve(s, 0.035),
        },
    )
    m.add_fx_rate(s, FX_Rate(USDCLP, 900))
    bond = InternationalBond(bullet_coupons(issue, 10, 2.5), "usd", 1_000_000)
    irr = Rate(US_BOND_YIELD, 0.075)
    # Verify exact match with PAR_ASSET_SWAP when bond is already at clean price 100.
    par_irr = bond.valuate(s, clean_price=100.0).irr
    pcs_at_par = bond.get_swapped_yield(m, par_irr, Currency.CLP)
    asw_at_par = bond.get_swapped_yield(
        m, par_irr, Currency.CLP, method=SwappedYieldMethod.PAR_ASSET_SWAP
    )
    assert pcs_at_par.rate == pytest.approx(asw_at_par.rate, abs=1e-12)
    # Away from par mid-coupon, PAR_COUPON_SWAP produces a finite, sensible rate.
    pcs_disc = bond.get_swapped_yield(m, irr, Currency.CLP)
    assert pcs_disc.rate > pcs_at_par.rate
