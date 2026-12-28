# FX Parity Stochastic Models Roadmap

Design roadmap for extending FX modeling in `fintoolsom` beyond constant-volatility `GBM` to support **Heston stochastic volatility**, **jump-diffusion** (`Merton` / `Kou`), and their combination (`Bates`), integrated with `VolatilitySurface`, `ModelSet`, `MarketCalibrator`, `HybridCalibrator`, and `MarketSimulator`.

---

## What Already Exists

- **FX model**: `GBM(mu, sigma)` in `src/fintoolsom/models/processes.py`.
- **FX market vol**: `VolatilitySurface` (delta-based smiles with DoubleLinear, MonotoneCubic, Vanna-Volga, SVI, and eSSVI interpolation + forward-variance `get_aged_surface`) in `src/fintoolsom/market/volatility_surface.py`.
- **Calibration target**: `FXOption.from_market(market, pair, expiry, strike)` in `src/fintoolsom/calibration/options.py` (currently prices with Black using scalar `GBM.sigma`).
- **Simulation**: `ModelSet.add_fx` (currently restricted to `isinstance(model, GBM)`) and `MarketSimulator` (carries FX under domestic `Q` using integrated stochastic funding rates $r_d - r_f$).

---

## 1. Heston Stochastic Volatility Model (`HestonFX`)

Captures FX volatility clustering, smile skew/curvature, and term-structure dynamics across expiries.

### Dynamics (Domestic Measure $Q$)
$$\frac{dS_t}{S_t} = (r_d(t) - r_f(t))\,dt + \sqrt{v_t}\,dW_t^S$$
$$dv_t = \kappa(\theta - v_t)\,dt + \xi\sqrt{v_t}\,dW_t^v, \qquad \langle dW^S, dW^v \rangle_t = \rho\,dt$$

- **Parameters**: initial variance `v0`, mean-reversion speed `kappa`, long-run variance `theta`, vol-of-vol `xi`, spot–vol correlation `rho` (plus physical drift `mu` under `P`).
- **Semi-analytical pricing (for calibration)**:
  - Characteristic function of $\ln(S_T / F(0, T))$ using the numerically stable "little Heston trap" formulation (Albrecher et al.), evaluated via **COS method** (Fang & Oosterlee) or **Lewis / Gauss-Laguerre** integration for fast vectorized pricing across an entire strike grid at once.
- **Simulation (`MarketSimulator`)**:
  - **Andersen Quadratic-Exponential (QE)** scheme for $v_t$ and log-spot $X_t = \ln S_t$ (preserves $v_t \ge 0$ without Euler bias and handles Feller-condition violations $2\kappa\theta < \xi^2$ cleanly).
  - Register `HestonFX` as a **2-driver node** `(pair, 0)` (spot Brownian) and `(pair, 1)` (variance Brownian) in `ModelSet.drivers`, preserving internal `rho` in the joint correlation matrix (analogous to `G2PlusPlus`).
  - Handle cross-correlation between spot $W^S$ and domestic/foreign rate drivers (preserving exact foreign-rate quanto drift adjusted for $\sqrt{v_t}$ or integrated variance).
- **Calibration**:
  - Fit `(v0, kappa, theta, xi, rho)` to a multi-expiry, multi-delta FX smile grid extracted from `VolatilitySurface` (`10D, 25D, ATM, 75D, 90D` across `1M, 3M, 6M, 1Y, 2Y`).
  - Support vega-weighted / implied-vol residuals, Feller-condition diagnostics (`2*kappa*theta - xi**2`), and `HybridCalibrator` priors (e.g., regularizing `kappa` or `xi` toward realized-variance historical estimates).
  - *(Optional extension)* Time-dependent piecewise-constant `xi(t)` / `rho(t)` or Heston + local-vol (SLV) for exact smile calibration across all expiries.

---

## 2. Jump-Diffusion Model (`MertonJumpDiffusion` / `KouJumpDiffusion`)

Captures sudden macro/central-bank/geopolitical shocks, heavy tails, and steep short-dated FX smiles (particularly relevant for emerging-market pairs such as **USDCLP**, where pure stochastic volatility struggles to fit `1W–3M` wings without extreme vol-of-vol).

### Dynamics (Domestic Measure $Q$)
$$\frac{dS_t}{S_t} = (r_d(t) - r_f(t) - \lambda k)\,dt + \sigma\,dW_t^S + (J - 1)\,dN_t$$

- **Poisson jump process**: $N_t \sim \text{Poisson}(\lambda t)$ with jump intensity $\lambda \ge 0$ and martingale compensator $k = \mathbb{E}[J - 1]$.
- **Jump-size distributions**:
  - **Merton (log-normal jumps)**: $\ln J \sim \mathcal{N}(\mu_J, \sigma_J^2)$, $k = \exp(\mu_J + \tfrac{1}{2}\sigma_J^2) - 1$. Parameters: `(sigma, lam, mu_j, sigma_j)` (+ `mu` under `P`).
  - *(Optional)* **Kou (asymmetric double-exponential jumps)**: distinct upward/downward tail decay rates $(\eta_1, \eta_2)$ and up-jump probability $p$, useful for sharp one-sided depreciation skew.
- **Analytical pricing**:
  - **Merton**: exact Poisson-weighted series of Black-Scholes prices ($\sum_{n=0}^{N_{\max}} e^{-\lambda' T}\frac{(\lambda' T)^n}{n!}\,\text{BS}(F_n, K, \sigma_n, T)$), converging in ~15–20 terms to machine precision — ultra-fast for calibration.
  - **Shared Fourier / COS pricer**: supports Merton, Kou, Heston, and **Bates (`BatesFX` = Heston + Merton jumps)** through a single characteristic-function interface.
- **Simulation (`MarketSimulator`)**:
  - Exact compound Poisson jump sampling on each step `dt`: draw jump count $n \sim \text{Poisson}(\lambda\,\Delta t)$ per path, add $\sum_{j=1}^{n} \ln J_j$ (for Merton: $\mathcal{N}(n\mu_J, n\sigma_J^2)$ directly in one vectorized normal draw!) and subtract $\lambda k\,\Delta t$ from the log-spot drift.
  - Diffusive driver `W^S` remains fully correlated with rate drivers in `ModelSet.correlation`; jumps are independent (with future extension for co-jumps with credit/sovereign spreads).
- **Calibration**:
  - **Market (`Q`)**: fit `(sigma, lam, mu_j, sigma_j)` to short- and medium-dated FX option smiles from `VolatilitySurface` (`FXOption.smile_from_market`).
  - **Historical (`P`)**: MLE (Gaussian mixture / EM over daily log-returns) in `HistoricalCalibrator` to separate diffusive volatility $\sigma$ from empirical jump frequency and tail size (skewness & kurtosis).
  - **Hybrid**: estimate jump tail parameters or priors historically and refit diffusive `sigma` / `lam` / `mu_j` to market smile quotes.

---

## 3. Shared Architectural Extensions in `fintoolsom`

To integrate both models cleanly without breaking existing `GBM` workflows:

1. **`FXModel` base class / protocol** (`src/fintoolsom/models/fx.py`):
   - Common interface for `GBM`, `HestonFX`, `MertonJumpDiffusion`, `KouJumpDiffusion`, and `BatesFX`: `n_drivers`, `initial_state`, `option_price(expiry, forward, strike, df, is_call)`, `characteristic_function(u, t)`, and simulation step hooks.
2. **Generalize `ModelSet` and `MarketSimulator`**:
   - Relax `ModelSet.add_fx` (`src/fintoolsom/simulation/model_set.py`) from `isinstance(model, GBM)` to `isinstance(model, FXModel)`.
   - Support multi-driver FX models in `ModelSet.drivers`, `ModelSet.correlation` (preserving `HestonFX.rho`), and `estimate_correlation`.
   - Extend `_Dynamics.step` and `MarketSimulator.simulate` (`src/fintoolsom/simulation/simulator.py`) to dispatch QE variance stepping (Heston) and compound-Poisson jump increments (Merton/Kou/Bates), including proper rate-FX quanto handling.
3. **Smile calibration helpers**:
   - Add `FXOption.smile_from_market(market, pair, expiries, deltas=(10, 25, "atm", 75, 90))` with vega weighting and implied-vol error diagnostics.
   - Add shared COS / Lewis Fourier pricer in `src/fintoolsom/models/fourier.py` reused across Heston, jump-diffusion, and Bates.

---

## 4. Suggested Layout & Implementation Checklist

```text
src/fintoolsom/models/
├── fourier.py            # Shared COS / Lewis European option pricer from characteristic functions
├── fx.py                 # FXModel base, HestonFX, MertonJumpDiffusion, KouJumpDiffusion, BatesFX
└── processes.py          # Existing GBM, OU, SquareRoot (plus QE variance transition helper)
```

### Checklist
1. [ ] Define `FXModel` base interface and generalize `ModelSet.add_fx` / `drivers` / `correlation` to support 1- and 2-driver FX models.
2. [ ] Implement shared COS / Lewis Fourier pricer (`fourier.py`) and unit tests against exact Black-Scholes & Merton series.
3. [ ] Implement `MertonJumpDiffusion` (analytical series pricer, historical EM/MLE fit, `MarketCalibrator` smile fit, exact compound-Poisson stepping in `MarketSimulator`).
4. [ ] Implement `HestonFX` (characteristic-function pricer, Andersen QE stepping in `MarketSimulator`, market smile calibration with Feller diagnostics).
5. [ ] *(Optional)* Combine both into `BatesFX` (Heston + Merton jumps) for simultaneous short- and long-dated smile fitting.
6. [ ] Add `FXOption.smile_from_market` and integration tests verifying Monte Carlo repricing of `VolatilitySurface` smiles (including `USDCLP` with correlated `G2PlusPlus` / `HullWhite1F` rates).
