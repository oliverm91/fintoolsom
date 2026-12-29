"""Union of reporting dates and events needed for pathwise cash flows."""

from dataclasses import dataclass
from datetime import date
from ..derivatives import Forward, NDF, Option, Caplet, CapFloorOption, Swaption, Collar
from ..derivatives.swaps import Swap
from ..dates import next_cpi_publication_date


def _leg_dates(leg):
    for attr in (
        "fixing_dates",
        "fx_fixing_dates",
        "start_dates",
        "end_dates",
        "payment_dates",
    ):
        values = getattr(leg, attr, None)
        if values is not None:
            yield from values


def contract_dates(position):
    from ..portfolio.positions import BondPosition

    if isinstance(position, BondPosition):
        yield from position.bond.end_dates
        for leg in getattr(position.bond.coupons, "legs", ()):
            yield from _leg_dates(leg)
        return
    trade = getattr(position, "instrument", position)
    if isinstance(trade, Swap):
        yield from _leg_dates(trade.receive_leg)
        yield from _leg_dates(trade.pay_leg)
    elif isinstance(trade, Forward):
        yield trade.payment_date
        if isinstance(trade, NDF):
            yield trade.fixing_date
    elif isinstance(trade, Option):
        yield trade.maturity
    elif isinstance(trade, Caplet):
        yield from (
            trade.fixing_date,
            trade.start_date,
            trade.end_date,
            trade.payment_date,
        )
    elif isinstance(trade, CapFloorOption):
        for cap in trade.caplets:
            yield from contract_dates(cap)
    elif isinstance(trade, Collar):
        yield from contract_dates(trade.cap)
        yield from contract_dates(trade.floor)
    elif isinstance(trade, Swaption):
        yield trade.expiry_date
        yield from contract_dates(trade.swap)
    else:
        from ..fixedIncome.Repo import _SecuredFinancing

        if isinstance(trade, _SecuredFinancing):
            yield trade.start_date
            if trade.end_date is not None:
                yield trade.end_date
        else:
            raise TypeError(f"Missing contract schedule for {type(trade).__name__}")


@dataclass(frozen=True)
class SimulationGrid:
    as_of: date
    dates: tuple[date, ...]
    reporting_dates: tuple[date, ...]

    def __len__(self):
        return len(self.dates)

    def __iter__(self):
        return iter(self.dates)

    @classmethod
    def from_portfolio(
        cls,
        portfolio,
        as_of,
        reporting_dates=None,
        *,
        agreements=(),
        ccps=(),
        include_cpi=False,
    ):
        events = {
            d for p in portfolio.positions for d in contract_dates(p) if d and d > as_of
        }
        report = sorted(
            events if reporting_dates is None else set(reporting_dates) - {as_of}
        )
        if not report or report[0] <= as_of:
            raise ValueError("Provide future reporting dates")
        end = report[-1]
        events.update(report)
        if include_cpi:
            pub = next_cpi_publication_date(as_of)
            while pub <= end:
                events.add(pub)
                pub = next_cpi_publication_date(pub)
        all_agreements = list(agreements)
        for ccp in ccps:
            all_agreements.extend(getattr(ccp, "agreements", ()))
        for csa in all_agreements:
            assets = getattr(csa, "eligible_collateral", ())
            if getattr(csa, "substitution_mode", None) == "NONE":
                assets = assets[:1]
            for asset in assets:
                if hasattr(asset, "position"):
                    events.update(contract_dates(asset.position))
                    events.add(asset.bond.start_date)
            for call, settle in csa.schedule(as_of, end):
                events.update([call, settle])
            events.update(csa.shift(d, -csa.mpor_days) for d in report)
        return cls(
            as_of, tuple(sorted(d for d in events if as_of < d <= end)), tuple(report)
        )
