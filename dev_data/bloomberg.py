"""Map the downloaded Bloomberg closes into inputs for the dev-data examples."""

from __future__ import annotations

import csv
import json
from copy import deepcopy
from datetime import date, timedelta
from pathlib import Path

from dateutil.relativedelta import relativedelta

from fintoolsom.dates import (
    ModifiedFollowingConvention,
    Term,
    TermUnit,
    last_known_uf_date,
)
from fintoolsom.market import (
    CrossCurrencyFixedFloatQuote,
    Currency,
    FixedLegSpec,
    FloatingLegSpec,
    InstrumentQuote,
    Market,
    PaymentFrequency,
    QuotedSide,
    UFConvention,
    UFForward,
    VolatilitySurface,
    VolatilitySurfaceInterpolationMethod,
)
from fintoolsom.market.uf import extend_with_cpi
from fintoolsom.rates import ICP_CONVENTION, Rate
from market_checks.build_quotes import ICP, SOFR, build_quotes_from_groups

DATA = Path(__file__).parent
CL = ModifiedFollowingConvention("CL")

_ICP_TENORS = {
    "A": "1M",
    "B": "2M",
    "C": "3M",
    "F": "6M",
    "I": "9M",
    "1": "1Y",
    "1F": "18M",
    **{str(y): f"{y}Y" for y in (2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20)},
}
_SOFR_TENORS = {
    "1Z": "1W",
    "2Z": "2W",
    "A": "1M",
    "B": "2M",
    "C": "3M",
    "D": "4M",
    "E": "5M",
    "F": "6M",
    "I": "9M",
    "1": "12M",
    "1F": "18M",
    **{str(y): f"{y}Y" for y in range(2, 13)},
    "15": "15Y",
    "20": "20Y",
}
# Beyond 1Y the USD curve is fitted jointly with ICP using the basis quotes.
_FX_TENORS = {
    **{t: t for t in ("1W", "2W", "1M", "2M", "3M", "4M", "5M", "6M", "9M")},
    "12M": "1Y",
}
_FX_VOL_TENORS = ("2W", "1M", "2M", "3M", "4M", "6M", "9M", "1Y", "18M", "2Y")
_BASIS_TENORS = {k: t for k, t in _ICP_TENORS.items() if t.endswith("Y") or t == "18M"}
_REQUIRED_TICKERS = {
    "USDCLP Curncy",
    "CLICP Index",
    "SOFRRATE Index",
    "CHSWP5 Curncy",
    "USOSFR5 Curncy",
    "CHN1M Curncy",
    "CPXOSS5 Curncy",
    "CHSWC5 Curncy",
}


class BloombergHistory:
    """Market history loader with eligible dates and quote conventions.

    Defaults to ``dev_data/data-fake.csv`` (synthetic/perturbed quotes committed
    to the repository). Pass ``dev_data/data.csv`` to use a local Bloomberg export.
    """

    def __init__(self, path: str | Path = DATA / "data-fake.csv"):
        with Path(path).open(encoding="utf-8", newline="") as source:
            self.rows = {
                date.fromisoformat(row.pop("date")): {
                    ticker: float(value) for ticker, value in row.items() if value
                }
                for row in csv.DictReader(source)
            }
        with (DATA / "uf_spot.csv").open(encoding="utf-8", newline="") as source:
            self.uf = {
                date.fromisoformat(row["date"]): float(row["uf"])
                for row in csv.DictReader(source)
                if row["uf"]
            }
        with (DATA / "quote_conventions.json").open(encoding="utf-8") as source:
            self.specs = json.load(source)

        self.dates = tuple(
            day
            for day, row in sorted(self.rows.items())
            if day in self.uf
            and last_known_uf_date(day) - relativedelta(months=1) in self.uf
            and _REQUIRED_TICKERS <= row.keys()
        )

    def observations(self) -> dict[date, dict]:
        """Daily inputs to the history explorer and UF inflation calibration."""
        tickers = {
            "usdclp": ("USDCLP Curncy", 1.0),
            "tpm": ("CHOVCHOV Index", 0.01),
            "sofr": ("SOFRRATE Index", 0.01),
            "spc_clp_2y": ("CHSWP2 Curncy", 0.01),
            "spc_clp_5y": ("CHSWP5 Curncy", 0.01),
        }
        observations = {}
        for day in sorted(self.rows.keys() | self.uf.keys()):
            row = self.rows.get(day, {})
            values = {"uf": self.uf.get(day)}
            for field, (ticker, scale) in tickers.items():
                value = row.get(ticker)
                values[field] = value * scale if value is not None else None
            observations[day] = values
        return observations

    def known_uf(self, day: date) -> dict[date, float]:
        """Spot and the published UF schedule, estimating any missing tail."""
        known_until = last_known_uf_date(day)
        base = known_until - relativedelta(months=1)
        dates = (day + timedelta(days=n) for n in range((known_until - day).days + 1))
        levels = {d: self.uf[d] for d in dates if d in self.uf}
        if known_until not in levels:
            last = max(levels)
            cpi = UFConvention.implied_monthly_cpi_between(
                base, self.uf[base], last, levels[last]
            )
            levels = extend_with_cpi(
                {base: self.uf[base], **levels}, cpi, base_date=base
            )
        return {d: v for d, v in levels.items() if d >= day}

    def quotes(self, day: date) -> list[InstrumentQuote]:
        row = self.rows[day]
        groups = []
        for key, root, tenors, scale, default_tenor in (
            ("IRS_ICP", "CHSWP", _ICP_TENORS, 0.01, "3M"),
            ("IRS_SOFR", "USOSFR", _SOFR_TENORS, 0.01, "20Y"),
            ("FWD_USDCLP", "CHN", _FX_TENORS, 1.0, "1Y"),
            ("XCCY_ICP_SOFR", "CPXOSS", _BASIS_TENORS, 1.0, "1Y"),
        ):
            spec = self.specs[key]
            quotes = []
            for suffix, tenor in tenors.items():
                ticker = f"{root}{suffix} Curncy"
                if ticker not in row:
                    continue
                quote = deepcopy(
                    spec["by_tenor"].get(tenor, spec["by_tenor"][default_tenor])
                )
                quote["term"] = {"value": int(tenor[:-1]), "unit": tenor[-1]}
                target = quote
                for field in spec["value_path"][:-1]:
                    target = target[field]
                target[spec["value_path"][-1]] = row[ticker] * scale
                quotes.append(quote)
            groups.append({**spec["group_defaults"], "quotes": quotes})

        quotes = build_quotes_from_groups(day, groups)
        quotes.extend(
            UFForward(row[ticker], True, n, quote_date=day)
            for n in range(1, 25)
            if (ticker := f"CFNP{n} Curncy") in row
        )
        for suffix, tenor in _ICP_TENORS.items():
            ticker = f"CHSWC{suffix} Curncy"
            if ticker not in row:
                continue
            frequency = PaymentFrequency.SEMIANNUAL
            quotes.append(
                CrossCurrencyFixedFloatQuote(
                    QuotedSide.RECEIVE,
                    Term(int(tenor[:-1]), TermUnit[tenor[-1]], CL),
                    CL,
                    quote_date=day,
                    collateral_index=SOFR,
                    fixed_leg=FixedLegSpec(
                        Currency.CLF,
                        frequency,
                        CL,
                        Rate(ICP_CONVENTION, row[ticker] / 100),
                    ),
                    floating_leg=FloatingLegSpec(
                        Currency.CLP, frequency, CL, ICP, Rate(ICP_CONVENTION, 0.0)
                    ),
                    is_deliverable=False,
                    payment_currency=Currency.CLP,
                )
            )
        return quotes

    def fx_vol_surface(self, market: Market) -> VolatilitySurface:
        """Use the observed 25-delta smiles and the 3Y ATM-only quote if present."""
        day = market.t
        row = self.rows[day]
        days, vols = [], []
        for tenor in (*_FX_VOL_TENORS, "3Y"):
            atm, rr, bf = (
                row.get(f"USDCLP{field}{tenor} Curncy") for field in ("V", "25R", "25B")
            )
            if atm is None or (tenor != "3Y" and (rr is None or bf is None)):
                continue
            unit = {"W": "weeks", "M": "months", "Y": "years"}[tenor[-1]]
            expiry = day + relativedelta(**{unit: int(tenor[:-1])})
            days.append((expiry - day).days)
            rr, bf = rr or 0.0, bf or 0.0
            vols.append(
                [(atm + bf - rr / 2) / 100, atm / 100, (atm + bf + rr / 2) / 100]
            )
        return VolatilitySurface(
            days,
            [25, "atm", 75],
            vols,
            market.get_discount_curve(Currency.USD),
            interpolation_method=VolatilitySurfaceInterpolationMethod.VannaVolga,
        )
