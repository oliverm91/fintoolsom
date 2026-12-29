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
| **Settled cash VM balance $C_{\text{cash}}(t)$** | Actual CSA cash $k^*(t)$ vs. clean PV reference curve | $q_{\text{actual}}(t) - q_{\text{ref}}(t)$ (secured basis + remuneration spread/floor + CTD optionality) | **CollVA** |
| **Settled bond VM balance $C_{\text{bond}}(t)$** | Repo / sec-lending rate $r_{\text{repo}, b}(t)$ vs. clean PV reference curve (when rehypothecatable) | $q_b^{\text{net}}(t) - q_{\text{ref}}(t)$ (repo/specialness spread + sec-lending fee + CTD optionality) | **CollVA** |
| **Uncollateralized residual & unfunded haircut gap** $V(t) - C_{\text{reusable}}(t)$ (`funding_positive` / `funding_negative`) | Unsecured treasury borrowing / lending over risk-free account | `borrowing_spread` / `lending_spread` | **FVA** (`FBA - FCA`) |
| **Segregated initial margin** | Unsecured borrowing to fund posted IM | `margin_spread` | **MVA** |

### Non-double-counting invariants

1. **Incremental over clean discounting**:
   - Let $q_{\text{ref}}(t)$ be the collateral spread already embedded in the trade's clean valuation (`0` if clean PV was discounted on domestic `risk_free_index`; $q_{k_0}(t)$ if clean PV was discounted on `trade.collateral_index = k_0`).
   - CollVA integrates **only the incremental spread** $q_{\text{actual}}(t) - q_{\text{ref}}(t)$ over the settled collateral balance $C(t)$ up to first-to-default $\tau = \min(\tau_C, \tau_B)$:
     $$\text{CollVA} = \mathbb{E}^Q\!\left[\int_0^T D_d(0,t)\,\mathbf{1}_{\{\tau > t\}}\,(-C(t))\,\big(q_{\text{actual}}(t) - q_{\text{ref}}(t)\big)\,dt\right].$$
   - Check signs:
     - When **we post** ($C(t) < 0$, so $-C(t) > 0$) and switch to a currency or bond with higher $q_{\text{actual}} > q_{\text{ref}}$, the integrand is **positive** (we gain from CTD optionality).
     - When **counterparty posts** ($C(t) > 0$, so $-C(t) < 0$) and they switch to a currency or bond with higher $q_{\text{actual}} > q_{\text{ref}}$, the integrand is **negative** (CTD optionality works against us).
2. **Interaction with `reuse_received=False` and bond haircuts**:
   - In `src/fintoolsom/risk/exposure.py`, when `csa.reuse_received=False`, `funding_positive` already excludes received collateral (so FVA charges `borrowing_spread` on the full clean MTM).
   - For trapped received **cash** $C(t) > 0$, we still pay the counterparty the CSA remuneration $c_{k^*}(t)$ while investing the segregated cash at the secured/deposit rate, so CollVA applies strictly to that remuneration-vs-segregated-investment spread — never overlapping the unsecured `borrowing_spread` in FVA.
   - For **bond collateral**, there is a potential **haircut mismatch** between the CSA haircut $h_{\text{CSA}}$ and the street repo haircut $h_{\text{repo}}$:
     - When posting a bond to cover $1$ unit of VM, we post market value $M_b = \frac{1}{1 - h_{\text{eff}}}$, which can be financed in repo up to $M_b(1 - h_{\text{repo}})$. The unfunded gap $M_b(h_{\text{eff}} - h_{\text{repo}})$ (or excess cash if $h_{\text{eff}} < h_{\text{repo}}$) is funded unsecured and belongs in **FVA** (via `funding_positive`/`funding_negative`), NOT charged a second time inside `CollVA`. Canonical rule: **FVA prices all unsecured residual/haircut cash; CollVA prices only the secured repo/basis/remuneration spread and CTD switching optionality** (while the CTD selector ranks assets by their combined marginal CollVA + FVA cost!).
   - When `reuse_received=False` on received bonds, the bonds sit segregated in custody: they provide **zero FVA cash relief** and **zero CollVA funding gain**, contributing only to close-out CVA protection (net of MPOR bond price volatility).
3. **Zero-optionality identity check (unit-test invariant)**:
   - For a zero-threshold, daily-settled, single-currency cash CSA in currency $k$ with no default ($\lambda_C = \lambda_B = 0$), pricing clean PV on `risk_free_index` ($q_{\text{ref}} = 0$) and adding `CollVA` must reconcile (to first-order linearization error) with pricing clean PV directly via `Market.get_dfs(..., collateral=index_k)`!

---

## 4. Bonds & Non-Cash Securities as Collateral

Real-world CSAs (including sovereign, institutional, and Chilean/LatAm CSAs permitting **US Treasuries, BTPs, BTUs**, or investment-grade corporate bonds alongside CLP/USD cash) allow posting **bonds as variation margin**. Bond collateral introduces five mechanics beyond multi-currency cash:

### 4.1 Economic spread of posting a bond (no CSA cash remuneration)
- Unlike cash collateral, the receiver does **not** pay an overnight rate $c_k$ on a posted bond. Under standard ISDA CSA rules, the poster retains the bond's coupons (passed back as **manufactured payments / distributions**).
- The funding/collateral economics come instead from the **repo and securities-lending market**:
  - **Repo rate $r_{\text{repo}, b}(t)$**: rate at which bond $b$ can be financed (or lent out in reverse repo). For on-the-run sovereigns (e.g. UST, BTP/BTU), $r_{\text{repo}, b}(t) = r_{\text{GC}, k}(t) - s_{\text{spec}, b}(t)$ trades **special** below General Collateral (GC). For lower-rated credit bonds, $r_{\text{repo}, b}(t) > r_{\text{GC}, k}(t)$ includes a **collateral-upgrade / credit repo spread**.
  - **Securities-lending fee $l_b(t)$**: if the poster does not own bond $b$ in unencumbered inventory (`inventory_limit`), sourcing it via securities lending adds an explicit borrow fee $l_b(t) \ge 0$.
  - **All-in collateral advantage per unit of VM covered** (in currency $k$, before unsecured haircut funding):
    $$q_b(t) = \frac{1}{1 - h_{\text{eff}, b}} \Big(r_{\text{repo}, b}(t) - f_k(t) - l_b(t)\Big) \quad\text{where } 1 - h_{\text{eff}, b} = (1 - h_{\text{CSA}, b})(1 - h_{\text{fx}, b}).$$
  - Notice why bond collateral is often **cheapest to deliver** for a bank holding high-repo-spread corporate or long-dated sovereign bonds (where $r_{\text{repo}, b} > c_{\text{cash}}$ — a *collateral-upgrade* trade), whereas a bank short of bonds prefers posting cash when $l_b$ or specialness $s_{\text{spec}, b}$ makes the bond expensive.

### 4.2 Haircuts, valuation percentages and haircut mismatch
- CSAs specify **valuation percentages** $v_b = 1 - h_{\text{CSA}, b}$ by **asset class, issuer rating, and residual maturity bucket** (e.g., Sovereign `0–1Y: 0.5%`, `1–5Y: 2%`, `5–10Y: 4%`, `10Y+: 6%`; Corporate `A-/AA`: `8–12%`), plus an `fx_haircut` (commonly `8%` under BCBS-IOSCO rules) when the bond's currency differs from the CSA base/termination currency.
- Required bond market value per unit of VM is $M_b = \frac{1}{1 - h_{\text{eff}, b}}$.
- Rehypothecating the bond in the street repo market faces the **market repo haircut** $h_{\text{repo}, b}$, creating an unfunded cash gap (or cash surplus) of $M_b(h_{\text{eff}, b} - h_{\text{repo}, b})$ that flows into FVA as noted in Section 3.

### 4.3 Market value volatility during MPOR & wrong-way risk (CVA impact)
- Cash in the termination currency has zero market-value drift during the MPOR. **A posted bond does not**: if yields spike or issuer credit spreads widen during the `mpor_days` freeze window, the dirty price of the posted bond drops right when the counterparty defaults.
- In `fintoolsom`, `BondPosition` and `CurveKey` already revalue `CLBond` and `InternationalBond` across simulated yield and spread curves (`ScenarioValuation`). During MPOR, the frozen bond face units $N_b(t_{\text{cutoff}})$ must be revalued at **close-out market curves** $P_b(t_{\text{closeout}}, \omega)$ rather than accrued at an overnight cash DF:
  $$\text{effective\_bond\_collateral}(t_i, \omega) = N_b(t_{\text{cutoff}}, \omega) \cdot P_b(t_i, \omega) \cdot \text{FX}_b(t_i, \omega) \cdot (1 - h_{\text{eff}, b}).$$
- This captures **collateral wrong-way risk** directly — for example, posting a 10Y Chilean `BTP`/`BTU` on a receive-fixed CLP swap where a rate spike reduces both the swap's collateral buffer and the bond's market value simultaneously.

### 4.4 Bond lifecycle events (coupons, amortization, maturity & credit triggers)
- **Coupons & amortization**: on ex-coupon/payment dates, a bond's dirty price drops by the coupon cash flow (passed back to the poster as a manufactured payment), creating a margin shortfall that triggers a top-up call in `CollateralSimulator`.
- **Residual maturity roll**: as time advances along the simulation grid, a bond crosses maturity buckets (changing its CSA haircut) and eventually matures (requiring substitution before maturity, e.g. `T - 1M` eligibility cutoff).
- **Credit / rating eligibility & default**: if an eligible bond's issuer defaults (`SurvivalCurve` / `DefaultScenarios`) or is downgraded below `min_rating`, its CSA valuation percentage drops to `0%` immediately, triggering an emergency substitution call (or leaving a close-out shortfall inside MPOR).

### 4.5 Inventory & concentration limits
- Unlike cash, a desk cannot post unlimited amounts of a single bond issue: CSAs cap issuer concentration (`concentration_limit`, e.g. max 20% of VM per issuer), and the poster has finite unencumbered inventory (`inventory_limit`) before switching from owned-bond repo opportunity cost to the higher borrowed-bond securities-lending fee $l_b$.
- When limits bind, the CTD selector becomes a **greedy allocation** across eligible assets sorted by marginal all-in cost (highest $q_k^{\text{net}}$ first until each asset's cap is reached).

---

## 5. Required Inputs & Data Model

### 5.1 Eligible Collateral & CSA Extensions (`fintoolsom.risk.collateral`)

```python
@dataclass(frozen=True)
class EligibleCollateral:
    currency: Currency
    asset_type: Literal["CASH", "BOND"] = "CASH"
    # Cash collateral terms
    remuneration_index: Index | None = None    # e.g., ICP, SOFR, ESTR (required for CASH)
    remuneration_spread: float = 0.0           # contractual spread over index (decimals, e.g. -0.0010)
    remuneration_floor: float | None = None    # e.g., 0.0 for zero-floor cash CSA
    # Haircuts & limits (cash and bonds)
    haircut: float = 0.0                       # CSA asset haircut in [0, 1)
    fx_haircut: float = 0.0                    # extra FX mismatch haircut when ccy != base_ccy
    concentration_limit: float | None = None   # optional max fraction/notional per asset/issuer
    # Bond / non-cash collateral terms (asset_type == "BOND")
    bond: CLBond | InternationalBond | None = None  # specific security or representative benchmark
    issuer_curve_key: CurveKey | None = None        # discount/credit curve for dynamic bond MTM
    repo_curve_key: CurveKey | None = None          # repo/GC funding curve (or repo_spread over GC)
    repo_spread: float = 0.0                        # static repo spread over funding curve (decimals)
    sec_lending_fee: float = 0.0                    # borrow fee if sourced outside own inventory
    market_repo_haircut: float = 0.0                # street repo haircut for rehypothecation mismatch
    inventory_limit: float | None = None            # max owned notional before paying sec_lending_fee
    min_rating: CreditRating | None = None          # eligibility rating floor
    issuer_survival: SurvivalCurve | None = None    # optional issuer default curve for bond WWR
```

Extend `CSA` (backward-compatible defaults so existing code is unaffected):

- `eligible_collateral: tuple[EligibleCollateral, ...] = ()` — when empty, falls back to the existing single `(collateral_currency, collateral_index)` behavior.
- `substitution_mode: Literal["FULL", "INCREMENTAL_ONLY", "NONE"] = "FULL"`:
  - `"FULL"`: poster may recall and substitute the entire collateral balance on any call/substitution date (subject to `substitution_cost_bps`).
  - `"INCREMENTAL_ONLY"`: existing posted balances remain sticky; only new margin deliveries/returns choose the current CTD asset.
  - `"NONE"`: static primary collateral (no optionality; fast path).
- `substitution_cost_bps: float = 0.0`: operational / FX-swap / repo friction hurdle (in annualized bps) that must be exceeded before switching an existing posted balance.
- `substitution_days: int | None = None`: frequency at which substitution is permitted (defaults to `call_days`).

### 5.2 Market Inputs (`fintoolsom.market.Market`)

- **Default funding curves under `risk_free_index`**: `market.get_discount_curve(ccy)` for every eligible `ccy` (e.g., `Currency.USD`, `Currency.EUR`, `Currency.CLF`).
- **Remuneration index curves**: `market.get_index_curve(remuneration_index)` for every eligible cash `Index` (e.g., `ICP`, `SOFR`, `ESTR`).
- **FX spot rates**: `market.get_cash_fx_rate` for all eligible currencies against domestic/reporting currency.
- **Bond valuation & repo curves**: `CurveKey` entries in `market.curves` for each eligible bond's `issuer_curve_key` (e.g. `CurveKey("BTP", Currency.CLP)`, `CurveKey("BTU", Currency.CLF)`, `CurveKey("UST", Currency.USD)`) and `repo_curve_key` (repo/GC rate curve).

### 5.3 Stochastic Model Inputs (`fintoolsom.simulation.ModelSet`)

Only needed when **optionality is active** (or stochastic basis / bond-collateral MPOR risk is modeled):

- **Cash basis spread models**: For every non-domestic eligible currency $k$, a stochastic spread process for $f_k(t) - c_k(t)$ — already directly supported via `models.add_derived_curve(ccy_k, index_k, AdditiveSpread(), GaussianSpreadModel(...))`!
  - Note: in `fintoolsom`, `AdditiveSpread` on `(Currency.USD, SOFR)` models $s_{\text{USD}}(t) = f_{\text{USD}}(t) - c_{\text{SOFR}}(t) = -q_{\text{USD}}(t)$.
- **Bond issuer & repo spread models** (when bond collateral is eligible):
  - Issuer yield/credit curve dynamics via `models.add_derived_curve(issuer_curve_key, base_curve, AdditiveSpread(), GaussianSpreadModel(...))` — already supported in `fintoolsom.simulation` and `BondPosition` — enabling pathwise revaluation of posted bonds across scenarios and across MPOR windows.
  - Optional stochastic repo/specialness spread via `models.add_derived_curve(repo_curve_key, base_curve, AdditiveSpread(), GaussianSpreadModel(...))`.
  - Optional issuer `DefaultScenarios` (independent or `wrong_way_risk`) for bond default/eligibility triggers.
- **Volatility & correlation calibration**:
  - Historical calibration via `HistoricalCalibrator` on `CurveHistory.get_spread_history(...)` (already implemented!).
  - Cross-asset correlation matrix (`models.set_correlation`) linking domestic/foreign rates, FX spot, cross-currency basis spreads, and bond issuer/repo spreads — capturing both **wrong-way collateral convexity** (e.g., CLP/USD basis widening when USD/CLP spikes) and **MPOR bond-collateral WWR** (e.g., BTP/BTU price drop when CLP rates rise).

### 5.4 Portfolio, Credit & Clean-Basis Metadata

- **`reference_collateral_index`** (per trade or netting set): tells `CollVACalculator` / `XVACalculator` which curve $q_{\text{ref}}(t)$ was already baked into `values.mtm`, preventing double counting with `Market.get_dfs`.
- **Survival curves**: counterparty and own `SurvivalCurve` (or `DefaultScenarios` for WWR) so CollVA integrates over joint survival $\mathbf{1}_{\{\tau > t\}}$ consistently with FVA.

---

## 6. Monte Carlo vs. Analytic Engine: When Is MC Needed?

**Short answer: No — do not always run Monte Carlo.** Use a **three-tier engine** that automatically picks the lightest exact method for the CSA terms:

| Tier | CSA & Modeling Regime | Engine | Why |
|---|---|---|---|
| **Tier 0: Static / No optionality** | Single eligible currency (`len(eligible_collateral) <= 1` or `substitution_mode == "NONE"`), no floor, basis deterministic | **No MC required** (exact curve ratio) | Already handled exactly by `Market.get_dfs(..., collateral=index)`. Static CollVA relative to uncollateralized PV is simply `PV(collateral=index) - PV(collateral=None)`. If running MC for CVA/FVA anyway, static spread mismatch (e.g. non-zero `remuneration_spread`) integrates cleanly over existing paths at ~0 cost. |
| **Tier 1: Analytic / Semi-Analytic CTD Curve** | 2+ eligible currencies, `FULL` frictionless substitution, zero threshold, symmetric funding, Gaussian basis spreads **independent** of trade MTM | **Closed-form Bachelier (2 ccys)** or **Gauss-Hermite / fast spread-only MC (3+ ccys)** — no portfolio MC needed | For 2 currencies with Gaussian spread difference $\Delta q(t) = q_1(t) - q_2(t) \sim \mathcal{N}(\mu(t), \sigma^2(t))$, $\mathbb{E}^Q[\max(q_1(t), q_2(t))] = q_2(t) + \mu(t)\Phi(d) + \sigma(t)\phi(d)$ where $d = \mu(t)/\sigma(t)$. Integrating gives a deterministic **CTD-adjusted discount curve** $D_{\text{CTD}}(0, T)$ (Fujii–Takahashi / Piterbarg) usable directly in `Market` for standalone linear trades and sanity checks. |
| **Tier 2: Full Portfolio Monte Carlo** | Any of: **(a)** correlation between trade MTM $V(t)$ and basis/repo spreads $q_k(t)$ (wrong-way collateral convexity), **(b)** thresholds / MTAs / unilateral CSA / `reuse_received=False` / MPOR, **(c)** `INCREMENTAL_ONLY` sticky substitution or `substitution_cost_bps > 0`, **(d)** non-linear payoffs or joint CVA/DVA/FVA/CollVA on a netting set, **(e)** cash remuneration floors (`0%` floor with stochastic rates), **(f)** **bond collateral** with dynamic dirty-price MPOR risk, coupon/maturity roll, haircut mismatch, inventory/concentration caps, or issuer credit WWR | **Full joint MC** (`MarketSimulator` + multi-bucket `CollateralSimulator` + `XVACalculator`) | Path-dependence of collateral balances, bond revaluation during MPOR, inventory/concentration caps, and correlation between $\operatorname{sign}(V(t))$ and $q_{\text{CTD}}(t)$ cannot be collapsed into a single deterministic discount curve. Reuses the exact `Simulation` paths already generated for CVA/DVA/FVA. |

### Practical rule for `fintoolsom`

- **Single trade, no optionality**: stays 100% deterministic in `Market.get_dfs` (zero breaking change, zero overhead).
- **Single linear trade, frictionless 2-currency CTD**: expose `ctd_discount_curve(market, models, eligible_collateral)` (Tier 1) for rapid pricing, curve inspection, and testing/benchmarking Tier 2.
- **Portfolio / xVA with optionality or real CSA frictions**: compute `CollVA` inside `XVACalculator` on the same `Simulation` + `ScenarioValuation` grid (Tier 2), reusing the already-simulated `AdditiveSpread` curves and FX paths.

---

## 7. Phased Implementation Plan

### Phase 1 — Data Model & Analytic 2-Currency CTD Curve (Tier 0 & Tier 1)
- Add `EligibleCollateral` (covering both `"CASH"` and `"BOND"` asset types) to `src/fintoolsom/risk/collateral.py` and extend `CSA` with optional `eligible_collateral`, `substitution_mode`, `substitution_cost_bps`, `substitution_days`.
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

### Phase 3 — Sticky Substitution (`INCREMENTAL_ONLY`), Bond Collateral & Haircut/MPOR Risk (Tier 2b)
- Track per-asset posted/received buckets `balances[date, path, asset]` in `CollateralLedger` (cash amounts for `CASH`, bond face units $N_b$ for `BOND`) when `substitution_mode="INCREMENTAL_ONLY"` or when bond collateral is active:
  - New margin calls allocate greedily across eligible cash and bond buckets sorted by marginal all-in spread $q_k^{\text{net}}$ subject to `concentration_limit` and `inventory_limit` (applying `sec_lending_fee` above `inventory_limit`).
  - Margin returns preferentially recall the most expensive posted asset first.
  - Cash buckets accrue at their remuneration index; bond buckets revalue dynamically via `CLBond`/`InternationalBond` on simulated `issuer_curve_key` paths, passing manufactured coupons back to the poster and revaluing frozen bond units at close-out prices across `mpor_days` to capture **MPOR bond-price WWR**.
  - Account for haircut mismatch $M_b(h_{\text{eff}, b} - h_{\text{repo}, b})$ cleanly in `funding_positive`/`funding_negative` (FVA) without double counting in CollVA.
  - Handle bond maturity roll / eligibility cutoff and optional issuer `DefaultScenarios` (`valuation_pct -> 0%`).
- Integration tests for correlated basis + rate + FX stress / wrong-way collateral convexity (CLP/USD XCCY swap with `CLP`, `USD`, `BTP`, and `BTU` eligible collateral).

### Phase 4 — Calibration, Sensitivities & Documentation
- Add basis-spread and repo-spread volatility calibration examples (`CurveHistory.get_spread_history` + `HistoricalCalibrator`) and sensitivity helpers (bump basis/repo curve and vol for CollVA delta & vega).
- Add a CollVA + CTD (cash & bonds) section to `docs/methodology/simulation-xva.md`, API entries in `docs/api/risk.rst`, and a worked CLP/USD + BTP/BTU multi-asset CSA notebook example in `dev_data/xva_portfolio.ipynb`.

---

## 8. Key Modeling Caveats to Document in API

- **First-order vs. non-linear feedback**: matching `fintoolsom`'s current FVA design, Phase 2 treats CollVA as an additive running adjustment on clean marks (without recursively feeding CollVA back into clean MTM or margin calls). For long-dated swaps with large basis volatility, note that second-order clean-MTM discounting feedback can be approximated by valuing clean MTM on the Tier 1 `ctd_discount_curve` and computing only the residual path/correlation correction in Tier 2.
- **Measure consistency**: CollVA requires `measure="Q"` (risk-neutral basis dynamics calibrated to market cross-currency curves). Mixing `P` paths raises unless explicitly opted in, matching `XVACalculator`'s existing `allow_mixed` guard.
- **CLP/USD market relevance**: for bilateral CSAs permitting both `CLP (ICP)` and `USD (SOFR)` cash collateral, `ModelSet` already has every stochastic driver needed (`G2PlusPlus` on `ICP`, `HullWhite1F` on `SOFR`, `GaussianSpreadModel` via `AdditiveSpread` on `Currency.USD`, and `GBM`/`HestonFX` on `USD/CLP`), making CLP/USD the natural reference benchmark for validation.
