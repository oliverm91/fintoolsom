# Novation Netting & Trade Compression Roadmap

Design roadmap for modeling **novation netting** (exact bilateral novation, swap/forward compression, cash tear-ups, and CCP novation) in `fintoolsom`, supporting both **explicitly triggered** novation events and an **automatic "always-trigger whenever possible"** simulation mode, consistent with `fintoolsom.portfolio`, `fintoolsom.simulation`, and `fintoolsom.risk`.

---

## 1. What Novation Netting Does (vs. Close-Out & Payment Netting)

`NettingSet` (`src/fintoolsom/risk/exposure.py`) already separates:

- **`payment_netting`**: offsets same-date, same-currency cash flows at settlement (`NettingSet.settlements`), without altering the contracts.
- **`close_out_netting`**: offsets MTMs **upon default** ($\max(\sum_i V_i, 0)$); while both parties are alive, every original contract remains on the book.

**Novation netting** (*netting by novation*) legally **extinguishes** two or more existing obligations and **immediately replaces them** with a single net contract (or zero contracts on a full tear-up) plus an optional cash balancing payment.

### Economic impact across xVA metrics

| Novation mode | Effect on CVA / DVA / FVA | Effect on KVA & MVA | Effect on simulation speed |
|---|---|---|---|
| **Exact `BLENDED_STRIKE` inside a `close_out_netting=True` set** | **Invariant** (exact algebraic sanity check: net MTM path is unchanged) | **Decreases** — eliminates offsetting gross notional (SA-CCR add-ons, leverage ratio, `InstrumentCapitalModel`) | **Faster** — fewer active positions in `valuate_scenarios` |
| **Exact `BLENDED_STRIKE` without close-out netting (`close_out_netting=False`)** | **Decreases** — opposing contracts collapse into a single net legal obligation | **Decreases** | **Faster** |
| **`CASH_TEARUP` (re-strike to market par + cash settlement)** | **Decreases** — crystallizes MTM into settled cash, reducing future open exposure and unsecured funding | **Decreases** | **Faster** |
| **CCP novation (bilateral → cleared)** | Transfers credit exposure to CCP `SurvivalCurve` & zero-threshold CSA | Adds segregated IM (**MVA**) and CCP default-fund capital (**KVA**) | Neutral |

---

## 2. Eligible Novation Mechanics by Instrument Class

### 2.1 FX Forwards & NDFs (Classic ISDA / IFEMA Novation)
Two or more `Forward` or `NDF` positions in the same novation-eligible bucket sharing `(currency_pair, delivery_date, fixing_date, is_deliverable, collateral_index)`:

Let signed base notional be $s_i = (+1 \text{ if buy else } -1) \cdot q_i \cdot N_i$, net notional $S = \sum_i s_i$, and total quote-currency strike obligation $Q = \sum_i s_i K_i$:

- **Full offset ($S = 0$):**
  - All original forwards/NDFs are extinguished.
  - Replaced by a single deterministic fixed cash-flow obligation paying $-Q$ units of quote currency on `delivery_date` (under `collateral_index`), **or** under `CASH_TEARUP`, settled immediately in cash for $-Q \cdot D_{\text{quote}|k}(t, T)$.
  - Result: **zero FX risk, zero FX notional, zero future exposure volatility**.
- **Partial offset ($S \ne 0$):**
  - Under `BLENDED_STRIKE`: replaced by a single net `Forward`/`NDF` with direction `is_buy = (S > 0)`, notional $|S|$, and blended strike $K_{\text{net}} = Q / S$ (exact PV identity, zero upfront cash).
  - Under `CASH_TEARUP`: replaced by a single net `Forward`/`NDF` of notional $|S|$ struck at current fair forward $F(t, T)$, plus immediate cash settlement $(S \cdot F(t, T) - Q) \cdot D_{\text{quote}|k}(t, T)$ in quote currency.

### 2.2 Interest Rate & Cross-Currency Swaps (Coupon Blending & Compression)
Swaps in the same novation-eligible bucket sharing `(receive/pay indexes, currencies, payment/fixing schedules, day counts, is_deliverable, collateral_index)`:

- **Opposing floating legs cancel:** if Swap A receives fixed $c_A$ vs. pays ICP on notional $N_A$, and Swap B pays fixed $c_B$ vs. receives ICP on notional $N_B$:
  - **Equal notional ($N_A = N_B$):** both floating legs cancel completely! Replaced by a deterministic fixed-coupon stream (net rate $c_A - c_B$ on notional $N_A$) — or extinguished completely for cash under `CASH_TEARUP`.
  - **Unequal notional ($N_A > N_B$):** replaced by one residual swap of notional $N_{\text{net}} = N_A - N_B$ with blended fixed rate $c_{\text{net}} = \frac{N_A c_A - N_B c_B}{N_A - N_B}$ (or at-market par rate + tear-up cash under `CASH_TEARUP`).
- **Same-direction consolidation:** multiple swaps on the same schedule and side merge into one swap of notional $\sum N_i$ and notional-weighted fixed rate $\frac{\sum N_i c_i}{\sum N_i}$, reducing trade count without changing risk.

### 2.3 Dynamic Mid-Simulation Novation (Physical Swaption Exercise & Scheduled Cycles)
Even if a book starts fully compressed at $t_0$, new novation opportunities can arise **during** a Monte Carlo simulation:

1. **Physical Swaption Exercise (`SwaptionSettlement.PHYSICAL`):** on exercise date $T_e$, on paths where the swaption exercises into an underlying `Swap`, that new swap can immediately novate against an existing opposing swap in the same netting set.
2. **Scheduled Compression / Tear-Up Cycles:** e.g. quarterly or semi-annual cycles (`schedule_days=90`) that re-strike offsetting exposures to current path market par (`CASH_TEARUP`) or novate newly eligible trades.
3. **Counterparty / CCP Novation Triggers:** transferring trades from a bilateral `Counterparty` to a clearing `Counterparty` (CCP) at a scheduled date or upon a credit/notional trigger.

---

## 3. Data Model & Configuration

### 3.1 `NovationPolicy` (`src/fintoolsom/risk/novation.py`)

```python
@dataclass(frozen=True)
class NovationPolicy:
    mode: Literal["MANUAL", "AUTO_ON_INIT", "AUTO_ON_SCHEDULE", "AUTO_ALWAYS"] = "MANUAL"
    settlement_mode: Literal["BLENDED_STRIKE", "CASH_TEARUP"] = "BLENDED_STRIKE"
    eligible_types: tuple[type, ...] = (Forward, NDF, Swap)
    allow_partial: bool = True
    consolidate_same_direction: bool = True
    schedule_days: int | None = None              # for AUTO_ON_SCHEDULE (e.g. 90)
    trigger_dates: tuple[date, ...] = ()          # explicit compression dates
    min_notional_reduction: float = 0.0           # minimum gross notional reduction to trigger
    pv_tolerance: float = 1e-10                   # exact PV invariance guard
    fee_bps: float = 0.0                          # optional compression fee on reduced notional
    target_counterparty_id: str | None = None     # optional CCP/third-party novation target
```

### 3.2 `NettingSet` Integration (`src/fintoolsom/risk/exposure.py`)

Extend `NettingSet` backward-compatibly alongside `close_out_netting` and `payment_netting`:

```python
@dataclass(frozen=True)
class NettingSet:
    trade_ids: tuple[str, ...]
    close_out_netting: bool = False
    payment_netting: bool = False
    novation_netting: bool = False
    novation_policy: NovationPolicy | None = None
    csa: CSA | None = None
```

- Setting **`novation_netting=True`** with `novation_policy=None` activates the default **"always trigger whenever possible"** policy: `NovationPolicy(mode="AUTO_ALWAYS", settlement_mode="BLENDED_STRIKE")` — exact, zero-PV-change automatic novation at $t_0$ and on any mid-simulation event (such as physical swaption exercise).
- Supplying an explicit `novation_policy=NovationPolicy(...)` overrides the defaults (e.g., `mode="MANUAL"`, `mode="AUTO_ON_SCHEDULE"`, `settlement_mode="CASH_TEARUP"`, or `target_counterparty_id`).
- Validation: if `novation_policy` is provided with `mode != "MANUAL"`, `novation_netting` is treated as enabled (or raises if `novation_netting=False` conflicts explicitly with an `AUTO_*` policy).

### 3.3 Explicit Trigger API & Audit Trail (`NovationEngine` & `NovationResult`)

```python
@dataclass(frozen=True)
class NovationEvent:
    event_date: date
    counterparty_id: str
    netting_set_index: int
    extinguished_ids: tuple[str, ...]
    replacement_ids: tuple[str, ...]
    gross_notional_before: float
    gross_notional_after: float
    cash_settlement: float      # 0.0 for BLENDED_STRIKE; realized MTM for CASH_TEARUP
    fee: float                  # fee_bps * notional_reduced
    pv_delta: float             # diagnostic check (<= pv_tolerance for exact novation)

@dataclass(frozen=True)
class NovationResult:
    portfolio: Portfolio
    counterparties: tuple[Counterparty, ...]
    events: tuple[NovationEvent, ...]

    @property
    def notional_reduced(self) -> float: ...
    @property
    def total_cash_settlement(self) -> float: ...
```

Entry points:
- **Explicit / manual trigger (at any valuation date `market.t`):**
  ```python
  res = NovationEngine.apply(book, counterparties, market, policy=policy)
  ```
- **Automatic trigger inside portfolio simulation & xVA:**
  - `SimulationGrid.from_portfolio(book, today, reporting, agreements=..., counterparties=...)` includes any `trigger_dates` / `schedule_days` from `AUTO_ON_SCHEDULE` policies.
  - `Portfolio.valuate_scenarios(paths, currency, counterparties=...)` (or `XVACalculator.calculate(book, counterparties, ...)`) respects each `NettingSet`'s `novation_policy`:
    - For **`AUTO_ON_INIT`** and for **`AUTO_ALWAYS`** on static books with no path-contingent trade creation: runs `NovationEngine.apply` **once at $t_0$** before simulating/valuing (zero per-path overhead and faster valuation!).
    - For **`AUTO_ALWAYS`** with physical swaptions or **`AUTO_ON_SCHEDULE`**: evaluates pathwise novation on trigger/exercise dates during `valuate_scenarios`.

---

## 4. Pathwise Mechanics Inside Monte Carlo Simulations

When novation triggers dynamically at simulation date $t_i$ on path $\omega$:

1. **Zero-out extinguished positions:** for every extinguished `col`, set `mtm[i:, path, col] = 0.0` and drop future contractual `flows` after $t_i$.
2. **Insert or adjust replacement cash flows / MTM:**
   - Under `BLENDED_STRIKE`: replacement position carries the net remaining cash flows from $t_i$ onward; `open_mtm` is continuous at $t_i$ (`open_mtm_after == open_mtm_before` within `pv_tolerance`).
   - Under `CASH_TEARUP`: the crystallized MTM difference (minus any `fee`) is added to `flows[i, path]` (reinvested into `values.cash` at the reporting funding account), while the replacement position resets to `mtm[i, path] = 0.0` (reducing future `open_mtm` and credit exposure).
3. **Track effective notional for KVA / MVA (`ScenarioValuation.active_notional`):**
   - Expose optional `(D, P, M)` (or `(D, M)` for deterministic $t_0$ novation) active notional array on `ScenarioValuation` and pass it in `InstrumentCapitalContext` / `CounterpartyCapitalContext` / `PortfolioCapitalContext`.
   - When two offsetting positions novate, their active notional immediately collapses from $N_1 + N_2$ to $|N_1 - N_2|$ (or $0$), allowing SA-CCR / leverage-ratio `CapitalModel` implementations to reflect the **exact KVA reduction**!
4. **Deterministic residual cash-flow instrument (`FixedCashFlow`):**
   - Full notional tear-up under `BLENDED_STRIKE` (e.g., buy 1M USD @ 940 + sell 1M USD @ 950 -> fixed receipt of 10M CLP on delivery date) needs a lightweight deterministic cash-flow instrument (or single-coupon `FixedLeg` / `Deposit`-like position with `collateral_index`) so `Calculator.valuate` and `valuate_scenarios` price the remaining fixed receivable cleanly with zero FX notional.

---

## 5. Phased Implementation Plan

### Phase 1 — Static Exact Novation (`MANUAL` & `AUTO_ON_INIT`) for Forwards, NDFs & Identical-Schedule Swaps
- Add `FixedCashFlow` (deterministic single-date or schedule cash flow with `currency` and `collateral_index`) for zero-notional `BLENDED_STRIKE` residuals.
- Implement `src/fintoolsom/risk/novation.py` with `NovationPolicy`, `NovationEvent`, `NovationResult`, and `NovationEngine.apply`:
  - Exact FX `Forward` and `NDF` novation (full and partial offset, both `BLENDED_STRIKE` and `CASH_TEARUP`).
  - Exact identical-schedule `Swap` compression (opposing floating-leg cancellation + same-direction notional consolidation).
  - Strict PV-invariance check (`abs(pv_after - pv_before) <= policy.pv_tolerance`).
- Add `novation_netting: bool = False` and `novation_policy: NovationPolicy | None = None` to `NettingSet`.
- Unit tests verifying:
  - Exact PV invariance for `BLENDED_STRIKE` across all curve & FX shocks (`Calculator.valuate` before vs. after = `0` to `1e-10`).
  - Exact `CVA` / `DVA` / `FVA` invariance inside a `close_out_netting=True` netting set, alongside strict gross-notional and `KVA` reduction.
  - Strict `CVA` / `DVA` reduction inside a `close_out_netting=False` netting set.

### Phase 2 — Automatic Always-Trigger Integration in `SimulationGrid`, `Portfolio` & `XVACalculator`
- Wire `AUTO_ON_INIT` and static `AUTO_ALWAYS` directly into `XVACalculator.calculate`, `XVACalculator.portfolio`, and `XVACalculator.incremental` (automatically compressing eligible netting sets at $t_0$ before scenario valuation, and tracking `cash_settlement` for `CASH_TEARUP`).
- Expose `active_notional` in `ScenarioValuation` and `CapitalContext` classes so `InstrumentCapitalModel` / `CounterpartyCapitalModel` / `PortfolioCapitalModel` immediately capture KVA savings from novated trades.
- Ensure `XVACalculator.incremental(book, bank, trade_id, ...)` evaluates novation **with and without** `trade_id`: adding an offsetting trade that triggers novation produces a **negative incremental KVA** (and negative incremental CVA for `CASH_TEARUP` or non-netted sets)!

### Phase 3 — Dynamic Mid-Simulation Novation (`AUTO_ALWAYS` with Physical Swaptions & `AUTO_ON_SCHEDULE`)
- Support pathwise novation on `Swaption` (`SwaptionSettlement.PHYSICAL`) exercise dates when the newly spawned `Swap` matches an existing swap bucket in the same `NettingSet`.
- Support `AUTO_ON_SCHEDULE` periodic tear-up cycles (`schedule_days` / `trigger_dates`) with pathwise `CASH_TEARUP` resetting MTM to par on each cycle date and booking realized cash into `values.flows` / `values.cash`.
- Support CCP / third-party novation (`target_counterparty_id`), migrating positions between `Counterparty` objects at $t_0$ or on a scheduled clearing date.

### Phase 4 — Approximate Portfolio Compression (Optional Multi-Tenor LP/QP) & Docs
- Add tolerance-bounded portfolio compression (`ApproximateCompressionPolicy`) using `scipy.optimize.linprog` to compress partially mismatched swap portfolios within caller-specified `dv01_bucket_tol` and `pv_tolerance` (TriOptima-style compression).
- Document novation netting in `docs/methodology/simulation-xva.md`, `docs/api/risk.rst`, and add a worked compression + KVA impact example to `dev_data/xva_portfolio.ipynb`.

---

## 6. Key Design Invariants & Caveats

- **Legal enforceability belongs to the caller:** just like `close_out_netting` and `payment_netting`, `novation_netting` is opt-in per `NettingSet`; `fintoolsom` never assumes trades across distinct counterparties or incompatible CSAs can be novated automatically unless explicitly configured (e.g., via `target_counterparty_id`).
- **Collateral consistency:** exact novation only merges trades sharing the **same `collateral_index`** (and settlement mode / delivery conventions). Merging trades discounted on different CSA curves would change clean PV and must be rejected unless the caller opts into cross-CSA re-striking.
- **No double-counting with `CASH_TEARUP`:** any upfront cash paid/received at novation must flow into `ScenarioValuation.cash` (funded at the reporting account) so total path wealth $\text{wealth} = \text{open\_mtm} + \text{cash}$ remains continuous, while `ExposureCalculator` sees the reduced `open_mtm`.
