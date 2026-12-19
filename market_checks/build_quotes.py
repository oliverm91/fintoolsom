"""Load market quotes for the CLP/USD example and its regression tests."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import date
from pathlib import Path

from fintoolsom.dates import ModifiedFollowingConvention
from fintoolsom.dates.date_counts import ActualDayCountConvention
from fintoolsom.dates.term import Term, TermUnit
from fintoolsom.market import (
    Currency,
    CurrencyPair,
    FixedLegSpec,
    FloatingLegSpec,
    ForwardPointsQuote,
    InstrumentQuote,
    IRSQuote,
    CrossCurrencyFloatFloatQuote,
    PaymentFrequency,
    QuotedSide,
)
from fintoolsom.market.index import OvernightInterestPriceIndex, OvernightRateIndex
from fintoolsom.market.localities import Locality
from fintoolsom.rates import (
    Rate,
    RateConvention,
    LinearInterestConvention,
    CompoundedInterestConvention,
)


QUOTES_FILE = Path(__file__).resolve().with_name("quotes.json")
QUOTE_DATE = date(2026, 6, 29)
SOFR = OvernightRateIndex("SOFR", currency=Currency.USD)
ICP = OvernightInterestPriceIndex("ICP", currency=Currency.CLP)

_CURRENCY: dict[str, Currency] = {
    "USD": Currency.USD,
    "CLP": Currency.CLP,
    "EUR": Currency.EUR,
    "GBP": Currency.GBP,
}

_INDEX = {"SOFR": SOFR, "ICP": ICP}

_RATE_DC_BASE: dict[str, tuple] = {
    "TF_Actual360": (ActualDayCountConvention, 360),
}

_INTEREST_CONVENTION = {
    "Linear": LinearInterestConvention,
    "Compounded": CompoundedInterestConvention,
}


# ── Private helpers ──────────────────────────────────────────────────────────


def _build_adj_conv(conv_name: str, cal_name: str):
    if conv_name == "ModifiedFollowingConvention":
        return ModifiedFollowingConvention(cal_name)
    raise ValueError(f"Unknown adj_convention: {conv_name!r}")


def _deep_merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for k, v in override.items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = _deep_merge(result[k], v)
        else:
            result[k] = v
    return result


def _fixed_spec(leg: dict, adj_conv, dc_key: str) -> FixedLegSpec:
    dcc, base = _RATE_DC_BASE[dc_key]
    interest_conv = _INTEREST_CONVENTION[leg.get("interest_convention", "Linear")]
    rate_conv = RateConvention(interest_conv, dcc, base)
    return FixedLegSpec(
        currency=_CURRENCY[leg["currency"]],
        payment_frequency=PaymentFrequency[leg["payment_frequency"]],
        adj_convention=adj_conv,
        rate=Rate(rate_conv, leg["rate"]),
    )


def _float_spec(leg: dict, adj_conv) -> FloatingLegSpec:
    index = _INDEX[leg["index"]]
    currency_str = leg.get("currency")
    currency = _CURRENCY[currency_str] if currency_str else index.currency
    spread_value = float(leg.get("spread_bps", leg.get("spread", 0))) / 10_000

    spread = Rate(
        RateConvention(
            interest_convention=LinearInterestConvention, time_fraction_base=360
        ),
        spread_value,
    )
    return FloatingLegSpec(
        currency=currency,
        payment_frequency=PaymentFrequency[leg["payment_frequency"]],
        adj_convention=adj_conv,
        index=index,
        spread=spread,
    )


# ── Public API ───────────────────────────────────────────────────────────────


def build_quotes(
    quote_date: date = QUOTE_DATE,
    quotes_file_path: str | Path = QUOTES_FILE,
) -> list[InstrumentQuote]:
    """Build a fresh set of quotes, using the bundled snapshot by default."""
    path = Path(quotes_file_path)
    with path.open(encoding="utf-8") as f:
        groups: list[dict] = json.load(f)

    result: list[InstrumentQuote] = []

    for group in groups:
        quote_type: str = group["quoteType"]
        adj_conv = _build_adj_conv(group["term_adj_convention"], group["term_calendar"])

        dc_key: str | None = group.get("day_count_convention")

        spot_lag: int = group.get("spot_lag", 2)
        stub_first: bool = group.get("stub_first", True)
        long_stub: bool = group.get("long_stub", False)
        group_collateral_str: str | None = group.get("collateral_index")

        for q in group["quotes"]:
            term = Term(
                value=q["term"]["value"],
                unit=TermUnit[q["term"]["unit"]],
                adj_convention=adj_conv,
            )
            collateral_str = q.get("collateral_index", group_collateral_str)
            collateral = _INDEX[collateral_str] if collateral_str else None

            if quote_type == "IRSQuote":
                fixed_data = _deep_merge(
                    group.get("fixed_leg", {}), q.get("fixed_leg", {})
                )
                float_data = _deep_merge(
                    group.get("floating_leg", {}), q.get("floating_leg", {})
                )
                result.append(
                    IRSQuote(
                        quoted_side=QuotedSide[group["quoted_side"]],
                        term=term,
                        quote_date=quote_date,
                        adj_convention=adj_conv,
                        spot_lag=spot_lag,
                        stub_first=stub_first,
                        long_stub=long_stub,
                        collateral_index=collateral,
                        fixed_leg=_fixed_spec(fixed_data, adj_conv, dc_key),
                        floating_leg=_float_spec(float_data, adj_conv),
                    )
                )

            elif quote_type == "CrossCurrencyFloatFloatQuote":
                recv_data = _deep_merge(
                    group.get("receive_leg", {}), q.get("receive_leg", {})
                )
                pay_data = _deep_merge(group.get("pay_leg", {}), q.get("pay_leg", {}))
                result.append(
                    CrossCurrencyFloatFloatQuote(
                        quoted_side=QuotedSide[group["quoted_side"]],
                        term=term,
                        quote_date=quote_date,
                        adj_convention=adj_conv,
                        spot_lag=spot_lag,
                        stub_first=stub_first,
                        long_stub=long_stub,
                        collateral_index=collateral,
                        receive_leg=_float_spec(recv_data, adj_conv),
                        pay_leg=_float_spec(pay_data, adj_conv),
                    )
                )

            elif quote_type == "ForwardPointsQuote":
                cp_arr: list[str] = group["currency_pair"]
                cp = CurrencyPair(_CURRENCY[cp_arr[0]], _CURRENCY[cp_arr[1]])
                locality_str: str | None = group.get("locality")
                result.append(
                    ForwardPointsQuote(
                        currency_pair=cp,
                        value=q["value"],
                        is_buy=group["is_buy"],
                        points_divisor=group.get("points_divisor", 1),
                        term=term,
                        quote_date=quote_date,
                        spot_lag=spot_lag,
                        payment_lag=group.get("payment_lag", 1),
                        locality=Locality[locality_str] if locality_str else None,
                    )
                )
            else:
                raise ValueError(f"Unsupported quote type {quote_type!r}.")

    return result
