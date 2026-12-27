"""Monthly CPI innovations and the diffusion of nominal minus real rates."""

from dataclasses import dataclass
from datetime import date
from dateutil.relativedelta import relativedelta
import numpy as np

from ..market.currencies import FX_RateData
from .short_rate import HullWhite1F


class GaussianSpreadModel(HullWhite1F):
    """One shifted Gaussian factor for a spread in continuous zero rates."""


@dataclass(frozen=True)
class InflationModel:
    """Annual log trend and log seasonality by CPI month, January first.

    The expectation factor is calibrated separately to the inflation spread.
    Surprise volatility is per release, independent of the rate innovations.
    """

    expectations: HullWhite1F = GaussianSpreadModel(sigma=0.0)
    surprise_sigma: float = 0.0
    annual_mean: float = 0.0
    seasonality: tuple[float, ...] = (0.0,) * 12

    def __post_init__(self):
        if not isinstance(self.expectations, HullWhite1F):
            raise TypeError("Expected one Gaussian inflation factor")
        if len(self.seasonality) != 12 or not np.isclose(sum(self.seasonality), 0):
            raise ValueError("Twelve centered seasonal log adjustments required")
        if (
            self.surprise_sigma < 0
            or not np.isfinite(
                [self.annual_mean, self.surprise_sigma, *self.seasonality]
            ).all()
        ):
            raise ValueError("Invalid CPI parameters")

    @classmethod
    def from_history(cls, levels, *, expectations=None, forecasts=None, as_of=date.max):
        """Estimate from UF levels. Forecasts are prior monthly CPI decimals by month start.

        Infer the slope within each reajuste period, including incomplete months
        when the ninth fell on a non-trading day. Without forecasts the residual
        includes predictable inflation risk, so this is a proxy for surprises.
        """
        if isinstance(levels, FX_RateData):
            levels = {d: r.value for d, r in levels.historic_data.items()}
        windows = {}
        for day, level in sorted(levels.items()):
            if day > as_of:
                continue
            if level <= 0:
                raise ValueError("UF must be positive")
            start = day.replace(day=9)
            if day.day < 9:
                start -= relativedelta(months=1)
            windows.setdefault(start, []).append((day, level))
            if day.day == 9:
                windows.setdefault(day - relativedelta(months=1), []).append(
                    (day, level)
                )
        changes = {}
        for start, rows in windows.items():
            if len(rows) < 2:
                continue
            (d, x), (e, y) = rows[0], rows[-1]
            month = start.replace(day=1) - relativedelta(months=1)
            days = (start + relativedelta(months=1) - start).days
            changes[month] = np.log(y / x) * days / (e - d).days
        if len(changes) < 3:
            raise ValueError("Need at least three monthly CPI observations")
        mean = np.mean(list(changes.values()))
        seasonal = np.zeros(12)
        if len(changes) >= 24:
            for i in range(12):
                sample = [v for m, v in changes.items() if m.month == i + 1]
                if sample:
                    seasonal[i] = np.mean(sample) - mean
            seasonal -= seasonal.mean()
        if forecasts is None:
            residuals = [v - mean - seasonal[m.month - 1] for m, v in changes.items()]
        else:
            residuals = [
                v - np.log1p(forecasts[m]) for m, v in changes.items() if m in forecasts
            ]
        if len(residuals) < 2:
            raise ValueError("Need at least two matching forecasts")
        return cls(
            expectations or GaussianSpreadModel(sigma=0.0),
            float(np.std(residuals, ddof=1)),
            float(mean * 12),
            tuple(seasonal),
        )
