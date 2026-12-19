# fintoolsom.cashflows

Swap and bond coupons share the same schedules and projection rules.
`project_flows(leg, market, settlement=t)` returns a boolean payment mask
and the corresponding amounts in leg currency. Only payments strictly
after settlement are included. Known fixings are determined at `market.t`,
even if settlement is later.

Term coupons use the fixing and the index tenor. Overnight coupons compound
observed interest with projected accrual. Spreads accrue separately.
