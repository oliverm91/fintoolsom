"""Model assignment is independent of the curve builder and the market."""

from dataclasses import dataclass
from graphlib import TopologicalSorter
import numpy as np
from ..market import Currency, CurrencyPair, Index
from ..models import GBM, G2PlusPlus, InflationModel
from ..models.processes import covariance_root
from ..models.short_rate import ShortRateModel
from ..risk_factors import AdditiveSpread, InflationSpread

UFCLP = CurrencyPair(Currency.CLF, Currency.CLP)


@dataclass(frozen=True)
class CurveSpec:
    model: ShortRateModel
    base_curve: Index | Currency | None = None
    transformation: AdditiveSpread | None = None


class ModelSet:
    """Register nodes in driver order. Dependencies may be declared in any order."""

    def __init__(self):
        self.curves = {}
        self.fx = {}
        self.inflation = None
        self._correlation = None

    def _add(self, key, spec):
        if self._correlation is not None:
            raise ValueError("Register all curves before setting correlations")
        if not isinstance(key, (Index, Currency)) or not isinstance(
            spec.model, ShortRateModel
        ):
            raise TypeError("Expected a market curve key and short rate model")
        if key in self.curves:
            raise ValueError(f"Duplicate curve model for {key}")
        self.curves[key] = spec
        return self

    def add_curve(self, key, model):
        return self._add(key, CurveSpec(model))

    def add_derived_curve(self, key, base_curve, transformation, model):
        if not isinstance(transformation, AdditiveSpread) or not isinstance(
            base_curve, (Index, Currency)
        ):
            raise TypeError("Expected a curve key and spread transformation")
        if isinstance(model, InflationModel):
            if key != Currency.CLF or not isinstance(transformation, InflationSpread):
                raise ValueError("CPI releases require the CLF inflation spread")
            self._add(key, CurveSpec(model.expectations, base_curve, transformation))
            self.inflation = model
            return self
        return self._add(key, CurveSpec(model, base_curve, transformation))

    def add_inflation(self, base_curve, model: InflationModel):
        if not isinstance(model, InflationModel):
            raise TypeError("Expected an InflationModel")
        return self.add_derived_curve(
            Currency.CLF, base_curve, InflationSpread(), model
        )

    def add_fx(self, pair, model):
        if not isinstance(pair, CurrencyPair) or not isinstance(model, GBM):
            raise TypeError("Expected a CurrencyPair and GBM")
        if pair in (UFCLP, UFCLP.invert()):
            raise ValueError("Use add_inflation for published UF levels")
        if (
            pair in self.fx
            or pair.invert() in self.fx
            or pair.base_currency == pair.quote_currency
        ):
            raise ValueError("Duplicate or invalid FX pair")
        if self._correlation is not None:
            raise ValueError("Register all pairs before setting correlations")
        self.fx[pair] = model
        return self

    @property
    def order(self):
        graph = {
            key: () if s.base_curve is None else (s.base_curve,)
            for key, s in self.curves.items()
        }
        order = tuple(TopologicalSorter(graph).static_order())
        if set(order) != self.curves.keys():
            raise ValueError("Register a model for each base curve")
        return order

    @property
    def drivers(self):
        """(curve or pair, zero-based index), curves first then FX, in insertion order."""
        return tuple(
            (k, i)
            for k, s in self.curves.items()
            for i in range(2 if isinstance(s.model, G2PlusPlus) else 1)
        ) + tuple((p, 0) for p in self.fx)

    @property
    def correlation(self):
        if self._correlation is not None:
            return self._correlation.copy()
        matrix = np.eye(len(self.drivers))
        for i, (k, j) in enumerate(self.drivers):
            if j:
                matrix[i, i - 1] = matrix[i - 1, i] = self.curves[k].model.rho
        return matrix

    def set_correlation(self, matrix):
        matrix = np.array(matrix, float, copy=True)
        if matrix.shape != (len(self.drivers),) * 2 or not np.allclose(
            np.diag(matrix), 1
        ):
            raise ValueError("Invalid correlation dimensions or diagonal")
        for i, (k, j) in enumerate(self.drivers):
            if j and not np.isclose(matrix[i, i - 1], self.curves[k].model.rho):
                raise ValueError("Correlation must preserve G2 rho")
        covariance_root(matrix)
        self._correlation = matrix
        return self

    def extract(self, market):
        factors = {}
        for key in self.order:
            spec = self.curves[key]
            curve = market.curves[key]
            factors[key] = (
                curve
                if spec.base_curve is None
                else spec.transformation.extract(curve, market.curves[spec.base_curve])
            )
        return factors

    def extract_history(self, history, collateral=None):
        """Return panels of principal curves and residuals plus quoted FX histories."""
        curves = {
            k: history.get_curve_history(
                k, collateral if isinstance(k, Currency) else None
            )
            for k in self.order
        }
        factors = {}
        for k, s in self.curves.items():
            factors[k] = (
                curves[k]
                if s.base_curve is None
                else s.transformation.extract_history(curves[k], curves[s.base_curve])
            )
        for pair in self.fx:
            factors[pair] = history.get_fx_history(pair)
        if self.inflation:
            factors[UFCLP] = history.get_fx_history(UFCLP)
        return factors

    def reconstruct(self, factors):
        curves = {}
        for key in self.order:
            spec = self.curves[key]
            curves[key] = (
                factors[key]
                if spec.base_curve is None
                else spec.transformation.reconstruct(
                    curves[spec.base_curve], factors[key]
                )
            )
        return curves
