"""Load the daily Bloomberg quotes used for calibration checks."""

from datetime import date

from dev_data.bloomberg import BloombergHistory
from fintoolsom.market import InstrumentQuote


def build_quotes() -> dict[date, list[InstrumentQuote]]:
    """Return fresh Bloomberg quotes for all eligible closes in chronological order."""
    bloomberg = BloombergHistory()
    return {day: bloomberg.quotes(day) for day in bloomberg.dates}
