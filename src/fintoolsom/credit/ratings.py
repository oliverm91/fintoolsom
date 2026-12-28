"""User-defined ordered rating scales and discrete Markov migration."""

from dataclasses import dataclass
from dateutil.relativedelta import relativedelta
import numpy as np
from .survival import SurvivalCurve


@dataclass(frozen=True)
class RatingScale:
    states: tuple[str, ...] = ("AAA", "AA", "A", "BBB", "BB", "B", "CCC/C", "D")
    investment_grade_floor: str | None = "BBB"

    def __post_init__(self):
        object.__setattr__(self, "states", tuple(self.states))
        if (
            len(self.states) < 2
            or len(set(self.states)) != len(self.states)
            or self.states[-1] != "D"
            or self.investment_grade_floor is not None
            and self.investment_grade_floor not in self.states[:-1]
        ):
            raise ValueError(
                "Use distinct states ending in D and a valid investment grade cutoff"
            )


@dataclass(frozen=True)
class CreditRating:
    label: str
    scale: RatingScale = RatingScale()

    def __post_init__(self):
        self.scale.states.index(self.label)

    @property
    def is_default(self):
        return self.label == "D"

    @property
    def is_investment_grade(self):
        floor = self.scale.investment_grade_floor
        if floor is None:
            raise ValueError("Missing investment grade cutoff")
        return self.scale.states.index(self.label) <= self.scale.states.index(floor)

    def __lt__(self, other):
        if self.scale != other.scale:
            raise ValueError("Different rating scales")
        return self.scale.states.index(self.label) > self.scale.states.index(
            other.label
        )


@dataclass(frozen=True)
class TransitionMatrix:
    scale: RatingScale
    matrix: np.ndarray
    horizon_years: int = 1
    source: str = "transition_matrix"

    def __post_init__(self):
        m = np.array(self.matrix, float, copy=True)
        n = len(self.scale.states)
        if (
            m.shape != (n, n)
            or (m < 0).any()
            or not np.allclose(m.sum(axis=1), 1, rtol=0, atol=1e-10)
            or not np.array_equal(m[-1], np.eye(n)[-1])
            or not isinstance(self.horizon_years, int)
            or self.horizon_years <= 0
        ):
            raise ValueError("Invalid transition matrix or nonabsorbing default")
        m.setflags(write=False)
        object.__setattr__(self, "matrix", m)

    @classmethod
    def from_raw_with_nr(cls, scale, raw, *, nr_column=-1, **kwargs):
        a = np.asarray(raw, float)
        if np.any(a < 0) or not np.isfinite(a).all():
            raise ValueError("Invalid frequencies")
        m = np.delete(a, nr_column, axis=1)
        if (m.sum(axis=1) <= 0).any():
            raise ValueError("Empty row after removing NR")
        return cls(scale, m / m.sum(axis=1, keepdims=True), **kwargs)

    def survival_curve(self, curve_date, rating, periods=30, recovery_rate=0.4):
        if isinstance(rating, CreditRating):
            if rating.scale != self.scale:
                raise ValueError("Mismatched scale")
            rating = rating.label
        weights = rating if isinstance(rating, dict) else {rating: 1.0}
        x = np.zeros(len(self.scale.states))
        for label, w in weights.items():
            x[self.scale.states.index(label)] = w
        if x[-1] or min(x) < 0 or not np.isclose(x.sum(), 1):
            raise ValueError("Need performing rating weights summing to one")
        dates, s = [], []
        for k in range(1, periods + 1):
            x = x @ self.matrix
            dates.append(curve_date + relativedelta(years=k * self.horizon_years))
            s.append(1 - x[-1])
        return SurvivalCurve.from_survivals(
            curve_date,
            dates,
            s,
            measure="P",
            recovery_rate=recovery_rate,
            source=self.source,
        )
