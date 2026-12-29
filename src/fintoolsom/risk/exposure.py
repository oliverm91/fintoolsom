"""Replacement exposure excludes reinvested cash and keeps disjoint legal sets separate."""

from dataclasses import dataclass
import numpy as np
from ..credit import DefaultScenarios, SurvivalCurve, CreditRating
from ..market import Currency
from .collateral import CSA, CollateralSimulator, CollateralLedger


@dataclass(frozen=True)
class NettingSet:
    trade_ids: tuple[str, ...]
    close_out_netting: bool = False
    payment_netting: bool = False
    csa: CSA | None = None

    def __post_init__(self):
        object.__setattr__(self, "trade_ids", tuple(self.trade_ids))
        if not self.trade_ids or len(set(self.trade_ids)) != len(self.trade_ids):
            raise ValueError("Nonempty netting set with distinct trades required")
        if self.csa and not self.close_out_netting and len(self.trade_ids) > 1:
            raise ValueError("Specify separate CSAs when close-out netting is disabled")

    def settlements(self, flows):
        """Receipts and payments for a single date/currency bucket, trade axis last."""
        x = np.asarray(flows, float)
        if self.payment_netting:
            x = x.sum(axis=-1, keepdims=True)
        return np.maximum(x, 0).sum(axis=-1), np.minimum(x, 0).sum(axis=-1)


@dataclass(frozen=True)
class Counterparty:
    counterparty_id: str
    netting_sets: tuple[NettingSet, ...] = ()
    survival_curve: SurvivalCurve | DefaultScenarios | None = None
    rating: CreditRating | None = None

    def __post_init__(self):
        keys = [k for group in self.netting_sets for k in group.trade_ids]
        if not self.counterparty_id or len(keys) != len(set(keys)):
            raise ValueError("Invalid counterparty or overlapping netting sets")


@dataclass
class ExposureProfile:
    """Credit close-out and running funding balances, indexed by date and path."""

    dates: tuple
    positive: np.ndarray
    negative: np.ndarray
    discounts: np.ndarray
    measure: str
    collateral: tuple[CollateralLedger, ...] = ()
    funding_positive: np.ndarray | None = None
    funding_negative: np.ndarray | None = None
    currency: Currency | None = None

    def __post_init__(self):
        self.dates = tuple(self.dates)
        self.positive, self.negative, self.discounts = (
            np.asarray(x, float) for x in (self.positive, self.negative, self.discounts)
        )
        if (
            self.measure not in ("P", "Q")
            or self.positive.ndim != 2
            or self.negative.shape != self.positive.shape
            or self.discounts.shape != self.positive.shape
            or not self.positive.size
            or len(self.positive) != len(self.dates)
            or any(x >= y for x, y in zip(self.dates, self.dates[1:]))
            or not np.isfinite(self.positive).all()
            or not np.isfinite(self.negative).all()
            or not np.isfinite(self.discounts).all()
            or np.any(self.positive < 0)
            or np.any(self.negative > 0)
            or np.any(self.discounts <= 0)
        ):
            raise ValueError("Invalid exposure paths")
        if self.funding_positive is None and self.funding_negative is None:
            if not self.collateral:
                self.funding_positive = self.positive
                self.funding_negative = self.negative
            return
        self.funding_positive = np.asarray(self.funding_positive, float)
        self.funding_negative = np.asarray(self.funding_negative, float)
        if (
            self.funding_positive.shape != self.positive.shape
            or self.funding_negative.shape != self.negative.shape
            or not np.isfinite(self.funding_positive).all()
            or not np.isfinite(self.funding_negative).all()
            or np.any(self.funding_positive < 0)
            or np.any(self.funding_negative > 0)
        ):
            raise ValueError("Invalid funding paths")

    @property
    def ee(self):
        return self.positive.mean(axis=1)

    @property
    def nee(self):
        return self.negative.mean(axis=1)

    @property
    def discounted_ee(self):
        return (self.positive * self.discounts).mean(axis=1)

    @property
    def discounted_nee(self):
        return (self.negative * self.discounts).mean(axis=1)

    @property
    def effective_ee(self):
        return np.maximum.accumulate(self.ee)

    def _running(self, x):
        t = np.array([(d - self.dates[0]).days for d in self.dates])
        return np.r_[x[0], np.cumsum((x[:-1] + x[1:]) * np.diff(t) / 2) / t[1:]]

    @property
    def epe(self):
        return self._running(self.ee)

    @property
    def ene(self):
        return self._running(self.nee)

    @property
    def eepe(self):
        t = np.array([(d - self.dates[0]).days for d in self.dates])
        return np.r_[self.ee[0], np.cumsum(self.effective_ee[1:] * np.diff(t)) / t[1:]]

    def pfe(self, q=0.95):
        if not 0 < q < 1:
            raise ValueError("Quantile must be between 0 and 1")
        return np.quantile(self.positive, q, axis=1)


class ExposureCalculator:
    @staticmethod
    def calculate(valuation, sets=None, *, simulation=None):
        if isinstance(sets, Counterparty):
            sets = sets.netting_sets
        if isinstance(sets, NettingSet):
            sets = (sets,)
        if sets is None:
            sets = (NettingSet(valuation.ids),)
        sets = tuple(sets)
        positive = np.zeros_like(valuation.discounts, dtype=float)
        negative = np.zeros_like(positive)
        # Without a CSA the funding and close-out balances coincide.
        has_margin = any(group.csa for group in sets)
        funding_positive = np.zeros_like(positive) if has_margin else None
        funding_negative = np.zeros_like(negative) if has_margin else None

        def accumulate(credit, funded):
            positive[:] += np.maximum(credit, 0.0)
            negative[:] += np.minimum(credit, 0.0)
            if has_margin:
                funding_positive[:] += np.maximum(funded, 0.0)
                funding_negative[:] += np.minimum(funded, 0.0)

        used = set()
        ledgers = []
        id_to_col = {k: i for i, k in enumerate(valuation.ids)}
        for group in sets:
            if used.intersection(group.trade_ids):
                raise ValueError("Overlapping netting sets")
            used.update(group.trade_ids)
            cols = [id_to_col[k] for k in group.trade_ids]
            csa = group.csa
            if not group.close_out_netting and csa is None:
                # Accumulate directly column-by-column without copying a 3D slice.
                for col in cols:
                    m = valuation.mtm[:, :, col]
                    accumulate(m, m)
                continue

            # Netting set (or single-trade CSA): collapse into 2D (D, N) directly.
            net = np.zeros_like(positive)
            for col in cols:
                net += valuation.mtm[:, :, col]
            if csa:
                df = valuation.cash_discounts
                fx = 1.0
                ccy = csa.collateral_currency or valuation.currency
                if csa.collateral_index is not None or ccy != valuation.currency:
                    if (
                        simulation is None
                        or (simulation.initial_market.t, *simulation.dates)
                        != valuation.dates
                        or simulation.n_paths != net.shape[1]
                    ):
                        raise ValueError(
                            "Supply matching simulation for CSA currency/index"
                        )
                    from ..market import CurrencyPair

                    funding = simulation.initial_market.risk_free_index
                    key = csa.collateral_index or (
                        funding if funding.currency == ccy else ccy
                    )
                    if getattr(key, "currency", ccy) != ccy:
                        raise ValueError("CSA index currency mismatch")
                    df = np.vstack(
                        [np.ones(net.shape[1])]
                        + [simulation.discounts[key][d] for d in simulation.dates]
                    )

                    def spots(currency):
                        if currency == funding.currency:
                            return np.ones_like(df)
                        pair = CurrencyPair(currency, funding.currency)
                        initial = simulation.initial_market.get_cash_fx_rate(pair).value
                        return np.vstack(
                            [np.full(net.shape[1], initial)]
                            + [simulation.cash_fx[pair][d] for d in simulation.dates]
                        )

                    fx = spots(ccy) / spots(valuation.currency)
                ledger = CollateralSimulator.simulate(
                    csa, valuation.dates, net, df, fx=fx
                )
                ledgers.append(ledger)
                # Funding uses cash actually transferred, in reporting units.
                # The MPOR freeze and missed payments apply only at close-out.
                balance = ledger.balance
                if not csa.reuse_received:
                    balance = np.minimum(balance, 0.0)
                funded = net - balance * fx
                net = net - ledger.effective
                if csa.mpor_days:
                    # Include contractual payments missed between default and closeout.
                    cash = np.zeros_like(net)
                    for col in cols:
                        cash += valuation.flows[:, :, col]
                    cumulative = np.cumsum(cash * valuation.cash_discounts, axis=0)
                    for i, d in enumerate(valuation.dates):
                        cutoff = csa.shift(d, -csa.mpor_days)
                        j = max(
                            0,
                            np.searchsorted(valuation.dates, cutoff, side="right") - 1,
                        )
                        net[i] += (
                            cumulative[i] - cumulative[j]
                        ) / valuation.cash_discounts[i]
            else:
                funded = net
            accumulate(net, funded)
        if not used:
            raise ValueError("No trades assigned")
        return ExposureProfile(
            valuation.dates,
            positive,
            negative,
            valuation.discounts,
            valuation.measure,
            tuple(ledgers),
            funding_positive,
            funding_negative,
            valuation.currency,
        )
