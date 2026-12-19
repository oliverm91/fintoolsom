"""Reusable quote conventions, independent of instrument schedules."""

from ..dates import Actual30, Actual360, Actual365, ActualActualICMA, Thirty360BondBasis
from .Rates import Linear, Continuous, Compounded, RateConvention

CLP_DEPOSIT = RateConvention(Linear(), Actual30())
USD_DEPOSIT = RateConvention(Linear(), Actual360())
UF_DEPOSIT = RateConvention(Linear(), Actual360())
ICP_CONVENTION = RateConvention(Linear(), Actual360())
SOFR_CONVENTION = RateConvention(Linear(), Actual360())
CL_BOND_YIELD = RateConvention(Compounded(), Actual365())
US_BOND_YIELD = RateConvention(Compounded(2), ActualActualICMA())
USD_CORPORATE = RateConvention(Compounded(2), Thirty360BondBasis())
CONTINUOUS = RateConvention(Continuous(), Actual365())
