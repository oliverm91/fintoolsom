"""Synthetic market volatility data (2026-12-24) for SOFR, ICP, and USDCLP.

Provides realistic indicative volatility quotes when live vendor vol feeds are
unavailable:
- SOFR European swaption normal vol cube (1Y..5Y x 1Y..5Y with SABR smile)
- SOFR flat cap/floor normal vol quotes (1Y..5Y, stripped to caplet vols)
- ICP European swaption normal vol cube (1Y..5Y x 1Y..5Y with SABR smile)
- USDCLP FX delta volatility surface (1M..5Y x 25P/ATM/75P)
"""

from __future__ import annotations

from datetime import date

from fintoolsom.dates import ModifiedFollowingConvention, Term, TermUnit
from fintoolsom.market import (
    CapFloorVolQuote,
    Currency,
    CurrencyPair,
    Market,
    PaymentFrequency,
    SwaptionVolCube,
    SwaptionVolQuote,
    VolatilitySurface,
    VolatilitySurfaceInterpolationMethod,
    strip_caplet_vols,
)

# Indicative SOFR ATM swaption normal vols (bps) on 2026-12-24:
# mildly inverted term structure in expiry and tenor (typical post-hiking cycle).
SOFR_SWAPTION_ATM_BPS: dict[tuple[float, float], float] = {
    (1.0, 1.0): 102.0,
    (1.0, 2.0): 98.0,
    (1.0, 3.0): 94.0,
    (1.0, 5.0): 89.0,
    (2.0, 1.0): 97.0,
    (2.0, 2.0): 93.5,
    (2.0, 3.0): 90.0,
    (2.0, 5.0): 85.5,
    (3.0, 1.0): 92.0,
    (3.0, 2.0): 89.0,
    (3.0, 3.0): 86.0,
    (3.0, 5.0): 82.0,
    (4.0, 1.0): 88.0,
    (4.0, 2.0): 85.5,
    (4.0, 3.0): 83.0,
    (4.0, 5.0): 79.5,
    (5.0, 1.0): 85.0,
    (5.0, 2.0): 82.5,
    (5.0, 3.0): 80.5,
    (5.0, 5.0): 77.5,
}

# Indicative SOFR flat cap normal vols (bps) across maturities 1Y..5Y
SOFR_CAP_ATM_BPS: dict[int, float] = {
    1: 98.0,
    2: 101.0,
    3: 99.0,
    4: 96.0,
    5: 93.0,
}

# Indicative ICP (Chile nominal OIS) ATM swaption normal vols (bps) on 2026-12-24:
# higher vol than SOFR with clear mean-reversion decay across swap tenors.
ICP_SWAPTION_ATM_BPS: dict[tuple[float, float], float] = {
    (1.0, 1.0): 134.0,
    (1.0, 2.0): 126.0,
    (1.0, 3.0): 118.0,
    (1.0, 5.0): 108.0,
    (2.0, 1.0): 125.0,
    (2.0, 2.0): 118.0,
    (2.0, 3.0): 111.0,
    (2.0, 5.0): 103.0,
    (3.0, 1.0): 118.0,
    (3.0, 2.0): 112.0,
    (3.0, 3.0): 106.0,
    (3.0, 5.0): 99.0,
    (4.0, 1.0): 112.0,
    (4.0, 2.0): 107.0,
    (4.0, 3.0): 102.0,
    (4.0, 5.0): 96.0,
    (5.0, 1.0): 108.0,
    (5.0, 2.0): 103.0,
    (5.0, 3.0): 99.0,
    (5.0, 5.0): 94.0,
}

# Realistic smile offsets (bps) vs strike spread (decimal) for normal swaptions/caps
_SMILE_OFFSETS_BPS: tuple[tuple[float, float], ...] = (
    (-0.0100, 6.0),
    (-0.0050, 2.2),
    (0.0000, 0.0),
    (0.0050, 1.6),
    (0.0100, 4.8),
)

_CAP_SMILE_OFFSETS_BPS: tuple[tuple[float, float], ...] = (
    (-0.0050, 2.5),
    (0.0000, 0.0),
    (0.0050, 1.8),
)

# Synthetic USDCLP FX delta vol surface (put deltas: 25P = USD put, 75P = 25D USD call)
USDCLP_FX_DAYS = [30, 90, 180, 365, 730, 1095, 1825]
USDCLP_FX_DELTAS = [25, "atm", 75]
# Classic EM upside-USD skew (25D USD call / 75P trades above 25D USD put / 25P)
USDCLP_FX_VOLS = [
    [0.1220, 0.1260, 0.1360],  # 1M
    [0.1240, 0.1285, 0.1395],  # 3M
    [0.1265, 0.1310, 0.1430],  # 6M
    [0.1290, 0.1340, 0.1470],  # 1Y
    [0.1320, 0.1375, 0.1510],  # 2Y
    [0.1340, 0.1400, 0.1540],  # 3Y
    [0.1360, 0.1425, 0.1570],  # 5Y
]


def build_sofr_swaption_quotes(as_of: date, sofr) -> list[SwaptionVolQuote]:
    quotes = []
    for (exp, ten), atm_bps in SOFR_SWAPTION_ATM_BPS.items():
        for spread, smile_bps in _SMILE_OFFSETS_BPS:
            quotes.append(
                SwaptionVolQuote.from_bps(
                    as_of,
                    sofr,
                    exp,
                    ten,
                    atm_bps + smile_bps,
                    strike_spread=spread,
                    collateral_index=sofr,
                )
            )
    return quotes


def build_sofr_cap_quotes(as_of: date, sofr) -> list[CapFloorVolQuote]:
    adj = ModifiedFollowingConvention(sofr.calendar)
    quotes = []
    for yr, atm_bps in SOFR_CAP_ATM_BPS.items():
        term = Term(yr, TermUnit.Y, adj)
        for spread, smile_bps in _CAP_SMILE_OFFSETS_BPS:
            quotes.append(
                CapFloorVolQuote.from_bps(
                    as_of,
                    sofr,
                    term,
                    atm_bps + smile_bps,
                    strike_spread=spread,
                    frequency=PaymentFrequency.QUARTERLY,
                    collateral_index=sofr,
                )
            )
    return quotes


def build_icp_swaption_quotes(as_of: date, icp) -> list[SwaptionVolQuote]:
    quotes = []
    for (exp, ten), atm_bps in ICP_SWAPTION_ATM_BPS.items():
        for spread, smile_bps in _SMILE_OFFSETS_BPS:
            quotes.append(
                SwaptionVolQuote.from_bps(
                    as_of,
                    icp,
                    exp,
                    ten,
                    atm_bps + smile_bps,
                    strike_spread=spread,
                    collateral_index=icp,
                )
            )
    return quotes


def attach_synthetic_vols(
    market: Market,
    icp,
    sofr,
    usdclp: CurrencyPair,
    *,
    fx_surface: VolatilitySurface | None = None,
) -> dict[str, object]:
    """Attach synthetic rate vols and use the supplied FX surface when available."""
    as_of = market.t
    sofr_swaption_quotes = build_sofr_swaption_quotes(as_of, sofr)
    sofr_cap_quotes = build_sofr_cap_quotes(as_of, sofr)
    icp_swaption_quotes = build_icp_swaption_quotes(as_of, icp)

    sofr_cube = SwaptionVolCube.from_quotes(
        sofr_swaption_quotes, market, beta=0.0, anchor_atm=True
    )
    sofr_cap_surface = strip_caplet_vols(
        sofr_cap_quotes, market, beta=0.0, fit_sabr=True, anchor_atm=True
    )
    icp_cube = SwaptionVolCube.from_quotes(
        icp_swaption_quotes, market, beta=0.0, anchor_atm=True
    )
    usdclp_surface = fx_surface
    if usdclp_surface is None:
        usdclp_surface = VolatilitySurface(
            USDCLP_FX_DAYS,
            USDCLP_FX_DELTAS,
            USDCLP_FX_VOLS,
            market.get_discount_curve(Currency.USD),
            interpolation_method=VolatilitySurfaceInterpolationMethod.VannaVolga,
        )

    market.set_swaption_vol_cube(sofr, sofr_cube)
    market.set_cap_floor_vol_surface(sofr, sofr_cap_surface)
    market.set_swaption_vol_cube(icp, icp_cube)
    market.volatility_surfaces[usdclp] = usdclp_surface

    return {
        "sofr_swaption_quotes": sofr_swaption_quotes,
        "sofr_cap_quotes": sofr_cap_quotes,
        "icp_swaption_quotes": icp_swaption_quotes,
        "sofr_cube": sofr_cube,
        "sofr_cap_surface": sofr_cap_surface,
        "icp_cube": icp_cube,
        "usdclp_surface": usdclp_surface,
    }
