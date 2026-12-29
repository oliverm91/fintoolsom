"""Contratos sintéticos pactados a valor par para el notebook de xVA."""

from dataclasses import dataclass
from datetime import date

import numpy as np

from fintoolsom.dates import (
    ModifiedFollowingConvention,
    Term,
    TermUnit,
    get_joint_calendar,
)
from fintoolsom.derivatives import Calculator, Forward, NDF
from fintoolsom.derivatives.swaps import (
    Swap,
    fixed_leg,
    overnight_leg,
    xccy_floating_leg,
)
from fintoolsom.market import Currency, CurrencyPair
from fintoolsom.rates import ICP_CONVENTION, SOFR_CONVENTION, Rate
from market_checks.build_quotes import ICP, SOFR

CLP, USD, UF = Currency.CLP, Currency.USD, Currency.CLF
JOINT = ModifiedFollowingConvention(get_joint_calendar("CL", "US"))
CL = ModifiedFollowingConvention("CL")
US = ModifiedFollowingConvention("US")

# Vencimientos en meses. Cada acuerdo tiene la misma mezcla de productos.
TENORS = {
    "Fwd USDCLP": tuple(range(1, 13)),
    "NDF UFCLP": (3, 6, 12),
    "OIS ICP": (24, 36, 48, 60),
    "OIS SOFR": (24, 48),
    "Basis USD–CLP": (36, 60),
    "UF–ICP": (24, 60),
}


@dataclass(frozen=True)
class Trade:
    trade_id: str
    client: str
    with_csa: bool
    product: str
    side: str
    notional: float
    unit: str
    reference_clp: float
    quote: float
    maturity: date
    contract: Forward | Swap

    @property
    def bucket(self):
        return self.trade_id.rsplit("-", 1)[0]


def _swap(product, start, months, receive, collateral, amount, clp, entry):
    """Resuelve el cupón fijo o el spread de la pata SOFR por linealidad del PV."""
    basis = product == "Basis USD–CLP"
    calendar = JOINT if basis else US if product == "OIS SOFR" else CL
    schedule = dict(
        start_date=start,
        term=Term(months, TermUnit.M, calendar),
        adj_convention=calendar,
        frequency="ANNUAL" if product == "OIS SOFR" else "SEMIANNUAL",
    )
    if basis or product == "UF–ICP":
        second = xccy_floating_leg(clp, index=ICP, **schedule)
    else:
        index = ICP if product == "OIS ICP" else SOFR
        second = overnight_leg(amount, index=index, **schedule)

    def contract(rate):
        if basis:
            first = xccy_floating_leg(
                amount, index=SOFR, spread=Rate(SOFR_CONVENTION, rate), **schedule
            )
        else:
            first = fixed_leg(
                amount,
                rate=Rate(
                    SOFR_CONVENTION if product == "OIS SOFR" else ICP_CONVENTION, rate
                ),
                currency={"OIS SOFR": USD, "UF–ICP": UF}.get(product, CLP),
                **schedule,
            )
        return Swap(
            receive_leg=first if receive else second,
            pay_leg=second if receive else first,
            is_deliverable=basis,
            initial_exchange=basis,
            payment_currency=CLP if product == "UF–ICP" else None,
            collateral_index=collateral,
        )

    pv0, pv1 = (Calculator.valuate(contract(r), entry, CLP) for r in (0.0, 0.01))
    par = -0.01 * pv0 / (pv1 - pv0)
    swap = contract(par)
    return swap, par, swap.receive_leg.end_dates[-1]


def make_trades(entry, today, clients, seed=501):
    """Genera 25 contratos por cliente y acuerdo, conservando la moneda original."""
    rng = np.random.default_rng(seed)
    start = Term(2, TermUnit.D, JOINT).advance(today)
    trades = []
    for client in clients:
        for with_csa in (True, False):
            group = "M" if with_csa else "S"
            collateral = ICP if with_csa else None
            number = 0
            for product, terms in TENORS.items():
                for months in terms:
                    number += 1
                    buy = bool(rng.integers(2))
                    unit = {"NDF UFCLP": UF, "UF–ICP": UF, "OIS ICP": CLP}.get(
                        product, USD
                    )
                    amount = (
                        int(rng.integers(500, 4001))
                        * {USD: 1000, UF: 25, CLP: 1_000_000}[unit]
                    )
                    clp = amount
                    if unit != CLP:
                        pair = CurrencyPair(unit, CLP)
                        clp = amount * entry.get_future_fx_rate(start, pair).value
                    if product in ("Fwd USDCLP", "NDF UFCLP"):
                        calendar = JOINT if unit == USD else CL
                        end = Term(months, TermUnit.M, calendar).advance(today)
                        par = entry.get_future_fx_rate(end, pair).value
                        args = dict(
                            notional=amount,
                            strike=par,
                            payment_date=end,
                            is_buy=buy,
                            currency_pair=pair,
                            collateral_index=collateral,
                        )
                        contract = (
                            Forward(**args)
                            if unit == USD
                            else NDF(fixing_date=end, **args)
                        )
                        side = "Compra" if buy else "Venta"
                    else:
                        contract, par, end = _swap(
                            product, start, months, buy, collateral, amount, clp, entry
                        )
                        side = "Recibe" if buy else "Paga"
                    trades.append(
                        Trade(
                            f"{client}-{group}-{number:02}",
                            client,
                            with_csa,
                            product,
                            side,
                            amount,
                            "UF" if unit == UF else unit.name.value,
                            clp,
                            par,
                            end,
                            contract,
                        )
                    )
    return trades
