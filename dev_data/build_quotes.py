"""Load the daily CLP/USD quotes used for calibration checks."""

import json
from datetime import date
from pathlib import Path
from zipfile import ZipFile

from fintoolsom.market import InstrumentQuote
from market_checks.build_quotes import build_quotes_from_groups

QUOTES_ARCHIVE = Path(__file__).with_name("quotes.zip")


def build_quotes() -> dict[date, list[InstrumentQuote]]:
    """Return fresh quotes in chronological order, using each JSON filename as its date."""
    history: dict[date, list[InstrumentQuote]] = {}
    with ZipFile(QUOTES_ARCHIVE) as archive:
        for name in sorted(archive.namelist()):
            if not name.endswith(".json"):
                continue
            quote_date = date.fromisoformat(Path(name).stem)
            if quote_date in history:
                raise ValueError(
                    f"Duplicate quote date in {QUOTES_ARCHIVE}: {quote_date}"
                )
            groups = json.loads(archive.read(name))
            history[quote_date] = build_quotes_from_groups(quote_date, groups)
    return history
