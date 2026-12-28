# Credit Risk & XVA Roadmap (`fintoolsom.credit`)

Design roadmap for introducing counterparty credit risk (CCR), default probability curves, credit ratings, transition matrices, CDS bootstrapping, and XVA (`CVA`/`DVA`) into `fintoolsom`, consistent with the existing `market`, `rates`, `derivatives`, `fixedIncome`, and `simulation` architecture.

See also [bond_simulation_roadmap.md](bond_simulation_roadmap.md) for bond-specific simulation gaps (`CreditCurveKey`, `BondPosition`, and default jumps).

---

## 1. Default Probability / Survival Curve (`SurvivalCurve`)

A dedicated term structure for default and survival probabilities, parallel in design to `fintoolsom.rates.Curve`.

- **Core representation**:
  - `curve_date: date`, pillar dates, piecewise-constant hazard rates $\lambda_k \ge 0$ (equivalent to log-linear survival interpolation).
  - Explicit `measure: Literal["P", "Q"]` tag (physical vs risk-neutral) and `recovery_rate: float` (e.g., `0.40`, `LGD = 1 - recovery_rate`) so downstream CVA/DVA code never silently mixes measures or mismatched recoveries.
  - Strictly monotone survival $S(t) = \mathbb{P}(\tau > t) = \exp\!\left(-\int_0^t \lambda(s)\,ds\right)$ guaranteeing $PD(0, t) = 1 - S(t) \in [0, 1]$ and $\Delta PD(t_1, t_2) = S(t_1) - S(t_2) \ge 0$.
- **Core interface**:
  - `get_survival(dates)` / `get_pd(dates)` / `get_incremental_pd(starts, ends)`
  - `get_hazard_rate(start, end)` (average forward hazard intensity)
  - `get_aged_curve(future_date)` (conditional survival given no default by $u$: $S(u, T) = S(t, T) / S(t, u)$)
  - `parallel_bump_bps(bps)` (bumps hazard rates for `CS01` / credit delta)
- **Constructors**:
  - From flat hazard rate or flat credit spread (`from_flat_hazard`, `from_flat_spread(spread, recovery_rate)`)
  - From pillar survival/PD points (`from_pds`, `from_survivals`)
  - From `TransitionMatrix` (`P` measure)
  - Bootstrapped from `CDS` quotes (`Q` measure) or, as a fallback, from bond spreads (`Q` measure)

---

## 2. Credit Rating (`CreditRating` & `RatingScale`)

Structured representation of issuer and counterparty credit quality.

- **Data model**:
  - `RatingScale`: ordered tuple of states ending in absorbing default `"D"`, supporting standard agency scales (S&P/Fitch notched `AAA..C, D` and letter `AAA..CCC/C, D`; Moody's `Aaa..C`; or custom internal bank scales).
  - `CreditRating(label, scale)`: immutable, comparable/orderable, exposes `is_default`, `is_investment_grade`, coarse letter bucket (e.g. `AA- -> AA`), and notch offset (`+1`, `0`, `-1`).
  - Optional agency mapping tables (S&P ↔ Moody's ↔ Fitch ↔ internal master scale) and notched-to-coarse weight interpolation (e.g. `AA-` mapped to `2/3 AA + 1/3 A` when only a letter-level transition matrix is available).

---

## 3. Transition Matrices (`TransitionMatrix`)

Markov transition model across a `RatingScale`, primarily for deriving physical (`P`) default probability curves and stress/migration scenarios.

- **Data model & validation**:
  - `TransitionMatrix(scale, matrix, horizon_years=1.0, source=None)`: validates non-negative entries, row sums equal to `1.0`, and absorbing default row `[0, ..., 0, 1]`.
  - Built-in helper `from_raw_with_nr(...)` to strip `"NR"` (Not Rated / withdrawn) columns proportionally, following standard credit-risk practice.
  - Support loading published agency tables (e.g., S&P Global Corporate Average 1-Year Transition Matrix) from JSON/CSV data files.
- **Deriving `SurvivalCurve` (`measure="P"`)**:
  - **Discrete Markov powers + piecewise-constant hazard** (default, guaranteed arbitrage/monotone-safe): compute $P_1^k$ for integer years $k = 0, 1, \dots, N$ to obtain exact annual $S(k) = 1 - (P_1^k)_{r, D}$, then interpolate log-linearly within each year.
  - **Continuous-time generator $Q$** (optional): regularized matrix logarithm $\exp(Q) \approx P_1$ (`scipy.linalg.logm` with non-negative off-diagonals and zero row sums) for arbitrary fractional horizons $P(t) = \exp(Q t)$.
- **Caveat documented in API**: transition matrices yield **physical ($P$) probabilities**; for market-consistent CVA/DVA (`Q`), note the credit risk premium gap or combine with a market spread / Sharpe-ratio adjustment when CDS quotes are unavailable.

---

## 4. CDS Product & Simple Valuation (`CDS`, `CDSQuote`)

Single-name Credit Default Swap implemented primarily as the clean market instrument for bootstrapping **risk-neutral (`Q`)** default probability curves.

- **Instrument (`CDS`)**:
  - Parameters: `notional`, `running_spread` (annual decimal, typically Act/360), `start_date`, `maturity`, `payment_frequency` (quarterly standard / IMM dates), `buy_protection: bool`, `recovery_rate: float = 0.40`, `upfront: float = 0.0`, `pay_accrued_on_default: bool = True`, `currency: Currency`, `collateral_index: Index | None`.
- **Simple valuation (ISDA-style deterministic hazard approximation)**:
  - **Protection leg PV**: $\text{LGD} \sum_j D(0, \bar{t}_j)\,\Delta PD(t_{j-1}, t_j)$ over an integration grid (e.g. monthly or coupon midpoints).
  - **Premium leg PV**: $\text{spread} \sum_i \alpha_i D(0, T_i) S(T_i) + \text{accrued-on-default}$ ($\approx \text{spread} \sum_i \frac{\alpha_i}{2} D(0, \bar{T}_i)\,\Delta PD(T_{i-1}, T_i)$).
  - Outputs: `mtm`, `par_spread`, `risky_pv01` (RPV01), and `cs01` (via `survival_curve.parallel_bump_bps(1)`).
- **Bootstrapping `SurvivalCurve` (`measure="Q"`)**:
  - `build_survival_curve(cds_quotes, discount_curve, recovery_rate=0.40)`: sequential root-finding per tenor pillar (`1Y, 3Y, 5Y, 7Y, 10Y`) solving for piecewise-constant hazard rates $\lambda_k \ge 0$ so every quoted CDS prices at par (or quoted upfront), reusing the `curve_builder` pattern and raising explicit errors on negative implied hazard rates.

---

## 5. Risk-Neutral (`Q`) Default Probabilities from Bond Spreads *(Fallback / Discouraged)*

Utility to imply `SurvivalCurve` (`measure="Q"`) from risky bond market prices/yields (`CLBond`, `InternationalBond`) when no CDS market exists.

- **Methods**:
  - **Exact reduced-form bond bootstrap**: solve piecewise-constant hazard rates $\lambda_k$ so risky bond PVs match observed dirty prices using a recovery-of-face-value (RFV) or recovery-of-treasury (RT) convention against the risk-free discount curve.
  - **Quick z-spread proxy**: $\lambda^Q \approx \text{z-spread} / (1 - RR)$ from `Bond.get_z_spread(...)`.
- **Explicit discouragement & diagnostics**:
  - **Discouraged as primary PD source**: bond prices and z-spreads are typically **very dirty** due to liquidity premia, bid-ask width, small issue size, repo specialness, tax/regulatory effects, and coupon/option features. Implied PDs therefore **systematically overstate pure default risk** relative to CDS.
  - Emit a clear warning / diagnostic metadata (`source="bond_spreads_dirty_proxy"`) and optionally allow subtracting an explicit liquidity-spread haircut (`liquidity_spread_bps`) or comparing the implied curve against a `TransitionMatrix`-based `P` curve.

---

## 6. Counterparty, Netting & Collateral Model (`Counterparty`, `NettingSet`, `CSA`)

Domain objects representing who we trade with and how exposures aggregate and mitigate.

- **`Counterparty`**:
  - `counterparty_id: str`, `name: str`
  - `rating: CreditRating`
  - `recovery_rate: float = 0.40`
  - `survival_curve: SurvivalCurve | None` (explicit curve, or lazily resolved from `rating` + a `TransitionMatrix` or market CDS curve)
  - Optional metadata: `sector`, `country`, `is_sovereign`, `wrong_way_risk_factor`
  - Portfolio hierarchy: one `Counterparty` owns one or more `NettingSet`s (plus unnetted standalone trades).
- **`NettingSet` (Netting on Default vs Netting on Flows)**:
  - **`close_out_netting: bool = True`** (*netting on default*):
    - `True`: trades inside the set offset upon default, so exposure is $\max\!\left(\sum_i V_i(t) - C(t),\, 0\right)$.
    - `False`: no close-out netting; exposure sums trade-by-trade $\sum_i \max(V_i(t),\, 0)$.
  - **`payment_netting: bool = True`** (*netting on flows*):
    - Governs whether same-date, same-currency cash flows settle net or gross (critical for settlement / Herstatt risk and intraday/daily cash-flow liquidity projections).
  - `trades: list[Instrument]`
  - `csa: CollateralAgreement | None`
- **`CollateralAgreement` (`CSA`)**:
  - `csa_type`: `"NONE"`, `"UNILATERAL_POST"`, `"UNILATERAL_RECEIVE"`, `"BILATERAL"`
  - `threshold_own`, `threshold_cpty` (unsecured exposure before margin calls)
  - `mta_own`, `mta_cpty` (Minimum Transfer Amount)
  - `independent_amount` (Initial Margin / IA)
  - `mpor_days: int` (Margin Period of Risk, e.g. 10–20 business days)
  - `collateral_currency: Currency`, `collateral_index: Index` (CSA discounting curve)
  - `rounding` / eligible collateral haircut parameters
- **CCR & XVA Analytics Engine (`fintoolsom.credit.xva`)**:
  - Computes standard Basel III / Gregory profiles per trade, `NettingSet`, and `Counterparty` from a `Simulation`:
    - `EE(t)` $= \mathbb{E}[\max(E(t), 0)]$, `NEE(t)` $= \mathbb{E}[\min(E(t), 0)]$
    - `EPE(t)` / lifetime & 1Y `EPE`, `ENE(t)` / lifetime `ENE`
    - `Effective EE(t)` and `Effective EPE` (`EEPE`, Basel III IMM)
    - `PFE(t, q)` (e.g., 95%, 99%)
    - Discounted `EE*(t)` / `NEE*(t)` using path-level stochastic numeraire discounts
    - Unilateral & bilateral `CVA`, `DVA`, and `BCVA = DVA - CVA`, plus `CS01` / marginal CVA attribution per trade.

---

## 7. Suggested Package Layout & Implementation Phases

```text
src/fintoolsom/credit/
├── __init__.py
├── ratings.py            # RatingScale, CreditRating
├── transition.py         # TransitionMatrix -> physical SurvivalCurve (P)
├── survival_curve.py     # SurvivalCurve (piecewise-constant hazard, P/Q)
├── cds.py                # CDS, CDSQuote, valuation & Q-curve bootstrap
├── bond_pd.py            # Fallback Q-curve extraction from bond spreads (with warnings)
├── counterparty.py       # Counterparty, NettingSet (default & flow netting), CollateralAgreement
└── xva.py                # EE, NEE, EPE, ENE, EEE, EEPE, PFE, unilateral/bilateral CVA & DVA
```

### Implementation Checklist

1. [ ] **Foundations**: `SurvivalCurve`, `RatingScale`, `CreditRating`, and `TransitionMatrix` (with unit tests for monotonicity, `NR` renormalization, Markov powers, and `get_aged_curve`).
2. [ ] **Market `Q` curves via CDS**: `CDS`, `CDSQuote`, simple protection/premium valuation, `par_spread`/`RPV01`/`CS01`, and sequential hazard-rate bootstrapper.
3. [ ] **Fallback bond-implied PD**: `survival_curve_from_bonds` / `survival_curve_from_z_spread` with explicit liquidity-contamination warning and optional liquidity haircut.
4. [ ] **Counterparty & netting domain**: `Counterparty`, `NettingSet` (`close_out_netting`, `payment_netting`), and `CollateralAgreement` (threshold, MTA, IA, MPOR).
5. [ ] **XVA engine**: connect `NettingSet` + `Counterparty` + own entity (`Counterparty`) to `MarketSimulator` outputs to compute `EE`, `NEE`, `EPE`, `ENE`, `EEPE`, `PFE`, unilateral/bilateral `CVA` and `DVA`, and incremental trade CVA.
6. [ ] **Portfolio notebook & tests**: migrate the ad-hoc Section 9–10 code in `dev_data/portfolio_valuation.ipynb` to use `fintoolsom.credit` directly.
