# Dates and rate conventions

A payment date tells you **when** money moves. An accrual period tells you **how much** interest has accumulated. Store both when the contract separates them.

## Build the schedule

Start with `datetime.date` objects. Use `get_calendar("CL")` or `get_calendar("US")` for local holidays. Adding calendars produces a joint calendar where both markets must be open. A business-day lag counts open days. A month tenor advances calendar months and then rolls the resulting date.

`ModifiedFollowingConvention` moves a holiday forward unless that would cross a month boundary, in which case it moves backward. Check the first and final dates, short periods and holidays. `ScheduleGenerator.generate_schedule` returns boundaries, so five dates describe four periods.

## Read a quote

`Rate(convention, value)` takes a `RateConvention` first and a decimal second. A convention combines an interest rule with a time fraction. An index identifies a fixing series. The same convention can serve several distinct indexes.

| Preset in `fintoolsom.rates` | Interest | Day count |
|---|---|---|
| `CLP_DEPOSIT` | Simple monthly | Act/30 |
| `UF_DEPOSIT`, `USD_DEPOSIT` | Simple annual | Act/360 |
| `ICP_CONVENTION`, `SOFR_CONVENTION` | Simple annual | Act/360 |
| `CL_BOND_YIELD` | Annual compounding | Act/365 |
| `US_BOND_YIELD` | Semiannual compounding | Actual/Actual ICMA |
| `USD_CORPORATE` | Semiannual compounding | 30/360 Bond Basis |
| `CONTINUOUS` | Continuous | Act/365 |

A simple overnight quote can feed a compounded overnight coupon. The coupon's observation rules determine how daily fixings accumulate.

## Select the right fraction

Actual/Actual ICMA needs reference periods and a coupon frequency. Supply the schedule context through `AccrualContext` or let the bond construct it. For an irregular first coupon, check the reference period against the security's terms. The 30/360 variants also differ near month ends.

To compare quotes, call `convert_to` with both dates. Reusing the same decimal under a different convention generally changes the discount factor. `bump_bps(1)` returns a new rate one basis point higher in the original convention.

[Try the calendar, rate and deposit examples →](../recipes/foundations.md)
