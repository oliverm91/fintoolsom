"""Compatibility imports for the shared cash-flow legs."""

from ...cashflows.legs import (
    SwapLeg as SwapLeg,
    FixedLeg as FixedLeg,
    FloatingLeg as FloatingLeg,
    TermRateLeg as TermRateLeg,
    OvernightLeg as OvernightLeg,
    XCCYFloatingLeg as XCCYFloatingLeg,
    _zero_spread as _zero_spread,
    _interest_from_window as _interest_from_window,
    _interest_from_window_slope as _interest_from_window_slope,
)
