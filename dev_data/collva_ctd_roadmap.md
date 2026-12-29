# CollVA & Cheapest-to-Deliver (CTD) Optionality Roadmap

Design roadmap for introducing **Collateral Valuation Adjustment (CollVA)** with **multi-currency / multi-asset Cheapest-to-Deliver (CTD) optionality** into `fintoolsom`, consistent with the existing `market`, `rates`, `models`, `risk_factors`, `simulation`, and `risk` (`CSA`, `ExposureCalculator`, `XVACosts`, `XVACalculator`) architecture.

---

## 1. Financial Definition & Sign Conventions

Let $r_d(t)$ be the domestic risk-free rate (`market.risk_free_index`, e.g. ICP). For each eligible collateral currency (or cash-equivalent asset) $k \in \mathcal{E}$:

- $c_k(t)$ is the **CSA collateral remuneration rate** earned/paid on posted collateral of type $k$, implied by `market.get_index_curve(index_k)` ($I_k(0,T) = \exp(-\int_0^T c_k(s)\,ds)$), plus any contractual remuneration spread or zero floor.
- $f_k(t)$ is the **secured / FX-swap implied funding rate** of currency $k$ against the domestic risk-free numeraire, implied by `market.get_discount_curve(ccy_k)` ($D_k(0,T) = \exp(-\int_0^T f_k(s)\,ds)$).
- Define the **collateral advantage spread** of currency $k$ relative to domestic risk-free funding:
  $$q_k(t) \equiv c_k(t) - f_k(t) = -\frac{\partial}{\partial t}\ln\!\left(\frac{I_k(0,t)}{D_k(0,t)}\right).$$
  - For the domestic currency under the domestic risk-free index ($k = d$), $c_d = f_d = r_d$, so $q_d(t) \equiv 0$.
  - When a foreign currency is expensive to borrow via FX swaps ($f_k > c_k$, e.g. positive USD/CLP basis pressure), $q_k(t) < 0$: **posting** currency $k$ costs $|q_k(t)|$ per year while **receiving** currency $k$ earns $|q_k(t)|$ per year.

Under a **single-currency CSA** with eligible currency $k$, the effective collateralized discount rate for domestic cash flows is

$$r_{\text{eff}, k}(t) = r_d(t) + c_k(t) - f_k(t) = r_d(t) + q_k(t).$$

Under a **multi-currency CSA with CTD optionality** ($\mathcal{E} = \{k_1, \dots, k_m\}$), the **collateral poster** selects whichever eligible collateral minimizes their net posting cost $f_k(t) - c_k(t)$ — equivalently **maximizing** $q_k(t)$:

$$q_{\text{CTD}}(t) = \max_{k \in \mathcal{E}} q_k(t), \qquad r_{\text{CTD}}(t) = r_d(t) + \max_{k \in \mathcal{E}} q_k(t).$$

- **When we post collateral ($C(t) < 0$):** we exercise the CTD option and reduce our funding cost (positive value to us).
- **When the counterparty posts collateral ($C(t) > 0$):** the counterparty exercises the CTD option against us, reducing the effective collateral value we receive (negative value to us).
- With **zero threshold, symmetric funding, and continuous frictionless substitution**, both regimes share the same effective discount rate $r_{\text{CTD}}(t) = r_d(t) + \max_k q_k(t)$.
- With **thresholds, MTAs, unilateral CSAs, haircuts, non-reusable collateral (`reuse_received=False`), or sticky substitution**, the effective collateral rate becomes **sign- and path-dependent** on the collateral ledger $C(t)$.

Following `fintoolsom.risk.xva` conventions (where `XVAResult.total` is a signed adjustment added to clean PV):

$$\text{total} = \underbrace{(\text{DVA} - \text{CVA})}_{\text{BCVA}} + \underbrace{(\text{FBA} - \text{FCA})}_{\text{FVA}} + \text{CollVA} - \text{MVA} - \text{KVA}.$$

A positive `collva` increases value to us; a negative `collva` is a charge.

---

## 2. Relation to Current `fintoolsom` Implementation (No Optionality)

`fintoolsom` already implements **exact deterministic single-currency CollVA (without optionality)** inside clean pricing:

- **`Market._dfs_at_ordinals` (`src/fintoolsom/market/market.py`)**:
  ```python
  D_ccy(T) * I_collateral(T) / D_collateral_ccy(T)
  ```
  For a domestic cash flow discounted under foreign collateral $k$, this multiplies $D_d(T)$ by $I_k(T)/D_k(T) = \exp(-\int_0^T q_k(s)\,ds)$, yielding the exact effective rate $r_d(t) + q_k(t)$ for a single fixed collateral index.
- **`Calculator.valuate` & `ScenarioValuation`**: every `Swap`, `Forward`, and `NDF` carries a single `collateral_index: Index | None` used directly in clean MTM.
- **`CSA` & `CollateralSimulator` (`src/fintoolsom/risk/collateral.py`)**: tracks a single `collateral_currency` and single `collateral_index`, converts calls at simulated `cash_fx`, and produces `ledger.balance` (for funding) and `ledger.effective` (with MPOR freeze for close-out exposure).

### Gaps relative to full CollVA with CTD optionality

1. **No multi-currency collateral schedule on `CSA`**: `CSA` accepts only one `collateral_currency` and one `collateral_index`, with no per-currency remuneration spread/floor, FX haircut, or substitution rule.
2. **No convexity / switching option value**: `Market.get_dfs` cannot price $\mathbb{E}^Q[\exp(-\int_0^T (r_d + \max_k q_k)\,ds)]$. By Jensen's inequality, even if $q_1(0) = q_2(0)$, volatility in $\Delta q(t) = q_1(t) - q_2(t)$ makes $\mathbb{E}^Q[\max(q_1(t), q_2(t))] > \max(\mathbb{E}^Q[q_1(t)], \mathbb{E}^Q[q_2(t)])$ — an embedded exchange/spread option that deterministic curves miss completely.
3. **No multi-bucket sticky ledger**: `CollateralSimulator` stores a single scalar `balance[date, path]` rather than per-currency balances `balance[date, path, asset]` needed when substitution is restricted (`INCREMENTAL_ONLY`) or has switching costs.
4. **No explicit `collva` breakdown in `XVAResult`**: any mismatch between the clean valuation curve and the actual CSA terms (remuneration floor, spread, multi-currency CTD, or non-reusable received collateral) is not separated out.

---

## 3. Relation with FVA (and Avoiding Double Counting)

Clean separation between **Clean PV**, **CollVA**, and **FVA** prevents double counting:

| Balance slice | Funding channel | Spread applied | XVA term |
|---|---|---|---|
| **Base collateralized benchmark** (if clean PV already discounts on `base_collateral_index`) | Reference collateral curve $r_{\text{eff, ref}}(t)$ | Included in clean PV | **Clean PV** (not repeated in CollVA) |
| **Settled VM balance $C(t)$** | Actual CSA collateral $k^*(t)$ vs. clean PV reference curve | $q_{\text{actual}}(t) - q_{\text{ref}}(t)$ (secured basis + remuneration spread/floor + CTD optionality) | **CollVA** |
| **Uncollateralized residual** $V(t) - C_{\text{reusable}}(t)$ (`funding_positive` / `funding_negative`) | Unsecured treasury borrowing / lending over risk-free account | `borrowing_spread` / `lending_spread` | **FVA** (`FBA - FCA`) |
| **Segregated initial margin** | Unsecured borrowing to fund posted IM | `margin_spread` | **MVA** |

### Non-double-counting invariants

1. **Incremental over clean discounting**:
   - Let $q_{\text{ref}}(t)$ be the collateral spread already embedded in the trade's clean valuation (`0` if clean PV was discounted on domestic `risk_free_index`; $q_{k_0}(t)$ if clean PV was discounted on `trade.collateral_index = k_0`).
   - CollVA integrates **only the incremental spread** $q_{\text{actual}}(t) - q_{\text{ref}}(t)$ over the settled collateral balance $C(t)$ up to first-to-default $\tau = \min(\tau_C, \tau_B)$:
     $$\text{CollVA} = \mathbb{E}^Q\!\left[\int_0^T D_d(0,t)\,\mathbf{1}_{\{\tau > t\}}\,(-C(t))\,\big(q_{\text{actual}}(t) - q_{\text{ref}}(t)\big)\,dt\right].$$
   - Check signs:
     - When **we post** ($C(t) < 0$, so $-C(t) > 0$) and switch to a currency with higher $q_{\text{actual}} > q_{\text{ref}}$, the integrand is **positive** (we gain from CTD optionality).
     - When **counterparty posts** ($C(t) > 0$, so $-C(t) < 0$) and they switch to a currency with higher $q_{\text{actual}} > q_{\text{ref}}$, the integrand is **negative** (CTD optionality works against us).
2. **Interaction with `reuse_received=False`**:
   - In `src/fintoolsom/risk/exposure.py`, when `csa.reuse_received=False`, `funding_positive` already excludes received collateral (so FVA charges `borrowing_spread` on the full clean MTM).
   - For that trapped received balance $C(t) > 0$, we still pay the counterparty the CSA remuneration $c_{k^*}(t)$ while investing the segregated cash at the secured rate $f_{k^*}(t)$ (or deposit rate), so CollVA applies strictly to the collateral remuneration vs. segregated-investment spread — never overlapping the unsecured `borrowing_spread` in FVA.
3. **Zero-optionality identity check (unit-test invariant)**:
   - For a zero-threshold, daily-settled, single-currency CSA in currency $k$ with no default ($\lambda_C = \lambda_B = 0$), pricing clean PV on `risk_free_index` ($q_{\text{ref}} = 0$) and adding `CollVA` must reconcile (to first-order linearization error) with pricing clean PV directly via `Market.get_dfs(..., collateral=index_k)`!

---

## 4. Required Inputs & Data Model

### 4.1 Eligible Collateral & CSA Extensions (`fintoolsom.risk.collateral`)

```python
@dataclass(frozen=True)
class EligibleCollateral:
    currency: Currency
    remuneration_index: Index              # e.g., ICP, SOFR, ESTR
    remuneration_spread: float = 0.0       # contractual spread over index (decimals, e.g. -0.0010)
    remuneration_floor: float | None = None  # e.g., 0.0 for zero-floor CSA
    haircut: float = 0.0                   # asset haircut in [0, 1)
    fx_haircut: float = 0.0                # extra FX mismatch haircut when ccy != base_ccy
    funding_curve_key: CurveKey | None = None  # optional repo/security funding curve if non-cash
```

Extend `CSA` (backward-compatible defaults so existing code is unaffected):

- `eligible_collateral: tuple[EligibleCollateral, ...] = ()` — when empty, falls back to the existing single `(collateral_currency, collateral_index)` behavior.
- `substitution_mode: Literal["FULL", "INCREMENTAL_ONLY", "NONE"] = "FULL"`:
  - `"FULL"`: poster may recall and substitute the entire collateral balance on any call/substitution date (subject to `substitution_cost_bps`).
  - `"INCREMENTAL_ONLY"`: existing posted balances remain sticky; only new margin deliveries/returns choose the current CTD currency.
  - `"NONE"`: static primary currency (no optionality; fast path).
- `substitution_cost_bps: float = 0.0`: operational / FX-swap friction hurdle (in annualized bps) that must be exceeded before switching an existing posted balance.
- `substitution_days: int | None = None`: frequency at which substitution is permitted (defaults to `call_days`).

### 4.2 Market Inputs (`fintoolsom.market.Market`)

- **Default funding curves under `risk_free_index`**: `market.get_discount_curve(ccy)` for every eligible `ccy` (e.g., `Currency.USD`, `Currency.EUR`, `Currency.CLF`).
- **Remuneration index curves**: `market.get_index_curve(remuneration_index)` for every eligible `Index` (e.g., `ICP`, `SOFR`, `ESTR`).
- **FX spot rates**: `market.get_cash_fx_rate` for all eligible currencies against domestic/reporting currency.
- **Optional repo / security curves**: `CurveKey` entries in `market.curves` if non-cash bonds are included in `eligible_collateral`.

### 4.3 Stochastic Model Inputs (`fintoolsom.simulation.ModelSet`)

Only needed when **optionality is active** (or stochastic basis is explicitly modeled):

- **Basis spread models**: For every non-domestic eligible currency $k$, a stochastic spread process for $f_k(t) - c_k(t)$ — already directly supported via `models.add_derived_curve(ccy_k, index_k, AdditiveSpread(), GaussianSpreadModel(...))`!
  - Note: in `fintoolsom`, `AdditiveSpread` on `(Currency.USD, SOFR)` models $s_{\text{USD}}(t) = f_{\text{USD}}(t) - c_{\text{SOFR}}(t) = -q_{\text{USD}}(t)$.
- **Basis volatility & mean reversion calibration**:
  - Historical calibration via `HistoricalCalibrator` on `CurveHistory.get_spread_history(index_k)` (already implemented!).
  - Future enhancement: implied calibration to cross-currency basis swaptions / collateral-choice quotes when observable.
- **Cross-asset correlation matrix (`models.set_correlation`)**:
  - Correlations between trade risk factors (domestic/foreign rates, FX spot) and basis spreads $s_k(t)$. This is crucial in markets like Chile (CLP/USD), where FX depreciation, ICP spikes, and USD/CLP basis widening are correlated (wrong-way collateral convexity).

### 4.4 Portfolio, Credit & Clean-Basis Metadata

- **`reference_collateral_index`** (per trade or netting set): tells `CollVACalculator` / `XVACalculator` which curve $q_{\text{ref}}(t)$ was already baked into `values.mtm`, preventing double counting with `Market.get_dfs`.
- **Survival curves**: counterparty and own `SurvivalCurve` (or `DefaultScenarios` for WWR) so CollVA integrates over joint survival $\mathbf{1}_{\{\tau > t\}}$ consistently with FVA.

---

## 5. Monte Carlo vs. Analytic Engine: When Is MC Needed?

**Short answer: No — do not always run Monte Carlo.** Use a **three-tier engine** that automatically picks the lightest exact method for the CSA terms:

| Tier | CSA & Modeling Regime | Engine | Why |
|---|---|---|---|
| **Tier 0: Static / No optionality** | Single eligible currency (`len(eligible_collateral) <= 1` or `substitution_mode == "NONE"`), no floor, basis deterministic | **No MC required** (exact curve ratio) | Already handled exactly by `Market.get_dfs(..., collateral=index)`. Static CollVA relative to uncollateralized PV is simply `PV(collateral=index) - PV(collateral=None)`. If running MC for CVA/FVA anyway, static spread mismatch (e.g. non-zero `remuneration_spread`) integrates cleanly over existing paths at ~0 cost. |
| **Tier 1: Analytic / Semi-Analytic CTD Curve** | 2+ eligible currencies, `FULL` frictionless substitution, zero threshold, symmetric funding, Gaussian basis spreads **independent** of trade MTM | **Closed-form Bachelier (2 ccys)** or **Gauss-Hermite / fast spread-only MC (3+ ccys)** — no portfolio MC needed | For 2 currencies with Gaussian spread difference $\Delta q(t) = q_1(t) - q_2(t) \sim \mathcal{N}(\mu(t), \sigma^2(t))$, $\mathbb{E}^Q[\max(q_1(t), q_2(t))] = q_2(t) + \mu(t)\Phi(d) + \sigma(t)\phi(d)$ where $d = \mu(t)/\sigma(t)$. Integrating gives a deterministic **CTD-adjusted discount curve** $D_{\text{CTD}}(0, T)$ (Fujii–Takahashi / Piterbarg) usable directly in `Market` for standalone linear trades and sanity checks. |
| **Tier 2: Full Portfolio Monte Carlo** | Any of: **(a)** correlation between trade MTM $V(t)$ and basis spreads $q_k(t)$ (wrong-way collateral convexity), **(b)** thresholds / MTAs / unilateral CSA / `reuse_received=False` / MPOR, **(c)** `INCREMENTAL_ONLY` sticky substitution or `substitution_cost_bps > 0`, **(d)** non-linear payoffs or joint CVA/DVA/FVA/CollVA on a netting set, **(e)** remuneration floors (`0%` floor with stochastic rates) | **Full joint MC** (`MarketSimulator` + multi-bucket `CollateralSimulator` + `XVACalculator`) | Path-dependence of collateral balances and correlation between $\operatorname{sign}(V(t))$ and $q_{\text{CTD}}(t)$ cannot be collapsed into a single deterministic discount curve. Reuses the exact `Simulation` paths already generated for CVA/DVA/FVA. |

### Practical rule for `fintoolsom`

- **Single trade, no optionality**: stays 100% deterministic in `Market.get_dfs` (zero breaking change, zero overhead).
- **Single linear trade, frictionless 2-currency CTD**: expose `ctd_discount_curve(market, models, eligible_collateral)` (Tier 1) for rapid pricing, curve inspection, and testing/benchmarking Tier 2.
- **Portfolio / xVA with optionality or real CSA frictions**: compute `CollVA` inside `XVACalculator` on the same `Simulation` + `ScenarioValuation` grid (Tier 2), reusing the already-simulated `AdditiveSpread` curves and FX paths.

---

## 6. Phased Implementation Plan

### Phase 1 — Data Model & Analytic 2-Currency CTD Curve (Tier 0 & Tier 1)
- Add `EligibleCollateral` to `src/fintoolsom/risk/collateral.py` and extend `CSA` with optional `eligible_collateral`, `substitution_mode`, `substitution_cost_bps`, `substitution_days`.
- Add `src/fintoolsom/risk/collva.py` with:
  - Deterministic static CollVA helper (`PV(collateral=c_1) - PV(collateral=c_0)`).
  - Closed-form Gaussian Bachelier **2-currency CTD effective discount curve** `ctd_discount_curve(market, models, eligible_collateral, horizon)` (and Gauss-Hermite quadrature for 3+ Gaussian spreads), returning a `Curve` compatible with `Market`.
- Unit tests verifying:
  - Zero-vol limit recovers $\min(D_{d|1}(T), D_{d|2}(T))$ pointwise on instantaneous forwards.
  - Positive basis volatility strictly increases effective CTD rate ($\mathbb{E}[\max(q_1, q_2)] > \max(\mathbb{E}[q_1], \mathbb{E}[q_2])$).
  - Exact agreement between closed-form 2-currency Bachelier CTD curve and spread-only Monte Carlo as `n_paths → ∞`.

### Phase 2 — Multi-Currency Collateral Simulator & Full-Substitution MC CollVA (Tier 2a)
- Extend `CollateralSimulator` (or add `MultiCurrencyCollateralSimulator`) to evaluate per-interval realized spreads $q_k(t_i)$ directly from `simulation.discounts[index_k]` and `simulation.discounts[ccy_k]` (incorporating `remuneration_spread`, `remuneration_floor`, and haircuts).
- Under `substitution_mode="FULL"`:
  - On each step $[t_i, t_{i+1}]$, select $k^*(t_i, \omega) = \arg\max_k q_k^{\text{net}}(t_i, \omega)$ (applying `substitution_cost_bps` hurdle vs. previous choice).
  - Compute pathwise incremental collateral spread $q_{\text{actual}}(t_i, \omega) - q_{\text{ref}}(t_i, \omega)$ and integrate against settled balance $-C(t_i, \omega)$ with `_time_weight` (exact same discount + joint survival weighting as `funding.py`).
- Add `collva_steps`, `collva` (and optional breakdown `collva_static` / `collva_ctd`) to `XVAResult`, updating `XVAResult.total` and `_combine` (`portfolio` and `incremental`).
- Integration tests:
  - Reconcile Tier 2 MC CollVA against Tier 1 analytic CTD curve on a zero-threshold, zero-default, uncorrelated swap.
  - Verify zero-double-counting identity between `FVA`, `CollVA`, and `Market.get_dfs`.
  - Verify `XVACalculator.incremental` captures marginal CollVA changes when a new trade flips netting-set MTM sign.

### Phase 3 — Sticky Substitution (`INCREMENTAL_ONLY`), Correlation & Non-Cash Haircuts (Tier 2b)
- Track per-currency posted/received balance buckets `balances[date, path, asset]` in `CollateralLedger` when `substitution_mode="INCREMENTAL_ONLY"`:
  - New margin calls post/return the currently optimal CTD currency.
  - Margin returns preferentially recall the most expensive posted currency first (greedy return policy).
  - Each bucket accrues at its own remuneration index and FX rate until recalled.
- Support correlated basis + rate + FX stress / wrong-way collateral convexity tests (e.g., CLP/USD XCCY swap with correlated `USD` basis spread and `USD/CLP` FX).
- Support `funding_curve_key` (`CurveKey`) for eligible sovereign bond collateral with repo spreads and haircuts.

### Phase 4 — Calibration, Sensitivities & Documentation
- Add basis-spread volatility calibration examples (`CurveHistory.get_spread_history` + `HistoricalCalibrator`) and sensitivity helpers (bump basis curve / basis vol for CollVA delta & vega).
- Add a CollVA + CTD section to `docs/methodology/simulation-xva.md`, API entries in `docs/api/risk.rst`, and a worked CLP/USD multi-currency CSA notebook example in `dev_data/xva_portfolio.ipynb`.

---

## 7. Key Modeling Caveats to Document in API

- **First-order vs. non-linear feedback**: matching `fintoolsom`'s current FVA design, Phase 2 treats CollVA as an additive running adjustment on clean marks (without recursively feeding CollVA back into clean MTM or margin calls). For long-dated swaps with large basis volatility, note that second-order clean-MTM discounting feedback can be approximated by valuing clean MTM on the Tier 1 `ctd_discount_curve` and computing only the residual path/correlation correction in Tier 2.
- **Measure consistency**: CollVA requires `measure="Q"` (risk-neutral basis dynamics calibrated to market cross-currency curves). Mixing `P` paths raises unless explicitly opted in, matching `XVACalculator`'s existing `allow_mixed` guard.
- **CLP/USD market relevance**: for bilateral CSAs permitting both `CLP (ICP)` and `USD (SOFR)` cash collateral, `ModelSet` already has every stochastic driver needed (`G2PlusPlus` on `ICP`, `HullWhite1F` on `SOFR`, `GaussianSpreadModel` via `AdditiveSpread` on `Currency.USD`, and `GBM`/`HestonFX` on `USD/CLP`), making CLP/USD the natural reference benchmark for validation.
