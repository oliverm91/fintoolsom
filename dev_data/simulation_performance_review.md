# Review de Performance y Memoria — Calibración y Simulación

Análisis empírico (`cProfile` + `tracemalloc`) sobre el código actual de `fintoolsom` en la rama `stochastic_models` (`c7a3ccd`), usando los datos reales de `dev_data` (1.244 cierres históricos de Chile/SOFR, portafolio multi-moneda y cubos sintéticos de volatilidad al `2026-12-24`).

---

## 1. Resumen Ejecutivo de Benchmarks

### 1.1 Calibración

| Etapa / Operación | Tiempo medido | Observación principal |
|---|---:|---|
| `history_with_uf_proxy()` (1.244 cierres, bootstrap de curvas) | **36.11 s** | Cuello #1 global; 100 % secuencial por fecha. |
| `MarketCalibrator` — `ICP G2++` 2 etapas (20 swaptions) | **14.51 s** | **96 %** en `_gaussian_put` (`311.240` llamadas escalares a `brentq`). |
| `HybridCalibrator(KALMAN)` — `ICP G2++` (1.244 días, 8 tenores) | **9.15 s** | Cholesky `8×8` + 2 `solve` por fecha dentro de loop Python. |
| `HybridCalibrator(MLE)` — `MertonJumpDiffusion` (1.244 días) | **0.33 s** | Vectorizado sobre `(T, n_jumps)`; rápido. |
| `MarketCalibrator` — `HestonFX` smile (12 opciones) | **0.15 s** | Inversión de Lewis vectorizada (192 nodos cacheados); rápido. |
| `MarketCalibrator` — `SOFR HW1F` *piecewise* (20 swaptions) | **0.14 s** | 1F sin cuadratura Gauss-Hermite; rápido. |
| `estimate_correlation` (matriz 6×6) | **0.09 s** | Muy rápido. |
| `MarketCalibrator.calibrate_fx_with_rates` (4 expiries *piecewise*) | **0.06 s** | Muy rápido. |
| `HybridCalibrator(COVARIANCE)` — `ICP` / `SOFR` / `USD` / `UF` / `GBM` | **0.02–0.05 s** | Cerrado/vectorizado; prácticamente instantáneo. |

### 1.2 Simulación de 10.000 escenarios (`MarketSimulator.simulate`)

| Configuración (10.000 paths bajo $Q$) | Fechas pedidas | Tiempo (`tracemalloc` ON / raw) | Memoria guardada (`Simulation` + `UFPaths`) | Pico RAM |
|---|---:|---:|---:|---:|
| Híbrido (vol constante, `GBM`) 5Y mensual | 60 | 0.51 s / ~0.29 s | 62.4 MB | 66.4 MB |
| Full-Market (*piecewise*, `GBM`) 5Y mensual | 60 | 1.23 s / ~0.48 s | 62.4 MB | 67.0 MB |
| `MertonJumpDiffusion` 5Y mensual | 60 | 0.53 s | 62.4 MB | 66.4 MB |
| `HestonFX` (auto `max_step_days=7` → 363 pasos) 5Y mensual | 60 | 1.68 s / 1.15 s | **86.6 MB** (`uf_off=29.0 MB`) | 92.4 MB |
| Híbrido (vol constante) 250 pasos (semanal) | 250 | 1.11 s | 228.6 MB | 232.8 MB |
| Full-Market (*piecewise*) 250 pasos (semanal) | 250 | **2.86 s** | 228.6 MB | 233.5 MB |
| Híbrido (vol constante) 600 pasos (10Y) | 600 | 2.46 s | 545.1 MB | 549.1 MB |
| Full-Market (*piecewise*) 600 pasos (10Y) | 600 | **8.01 s** / **3.85 s** | 545.1 MB | 550.5 MB |

### 1.3 Muchos pasos + Valorización de Portafolio y Riesgo (100 trades: 30 swaps ICP, 10 SOFR, 60 forwards USDCLP)

| Escenario | Fechas ($D$) | `simulate` | `valuate_scenarios` | `Exposure` + `CSA` | Cubos `mtm+flows` | Pico RAM |
|---|---:|---:|---:|---:|---:|---:|
| Híbrido, sin CSA, 1.000 paths | 48 | 0.39 s | 0.76 s (0.38 s raw) | 0.01 s | 78.4 MB | 125.0 MB |
| Full-Market (*piecewise*), sin CSA, 1.000 paths | 48 | 0.87 s | 1.42 s (0.70 s raw) | 0.01 s | 78.4 MB | 125.0 MB |
| Híbrido, con CSA (`call=5d, mpor=10d`), 1.000 paths | **746** | 1.40 s | **9.72 s** | 0.67 s | **1.195 MB** | **1.926 MB** |
| Full-Market (*piecewise*), con CSA, 1.000 paths | **746** | **6.09 s** | **20.15 s** | 0.45 s | **1.195 MB** | **1.926 MB** |
| Híbrido, sin CSA, 10.000 paths (`groups={"*": "ALL"}`) | 48 | 0.54 s | 1.17 s | < 0.01 s | 7.8 MB | 102.4 MB |
| **`Simulation.get_market` (fallback de opciones)** | 48 | — | **32.4 ms / path** | — | — | **~324 s** por fecha a 10.000 paths |

---

## 2. Qué consume tiempo en CALIBRAR

### 2.1 Bootstrap histórico de curvas (`36.1 s`)
- `dev_data/build_markets.py` y `dev_data/stochastic_check.py` ejecutan `build_curves` en un bucle secuencial para los 1.244 cierres diarios.
- Cada cierre es completamente independiente (solo depende de los quotes de ese día y el vector acumulado de niveles ICP).
- **Solución**: paralelizar por fecha (`ProcessPoolExecutor`) o persistir el `CurveHistory` pre-construido (e.g. Parquet/NPZ de factores de descuento en pilares) para desarrollo/re-calibraciones.

### 2.2 Calibración *full-market* de `G2++` a swaptions (`14.5 s` para 20 swaptions)
El perfil de `cProfile` muestra que el **96 % del tiempo (`13.93 s` de `14.51 s`)** se va en `Swaption._gaussian_put` ([src/fintoolsom/calibration/options.py:695-733](file:///home/omohr/dev/fintoolsom/src/fintoolsom/calibration/options.py#L695-L733)):
1. **311.240 llamadas escalares a `scipy.optimize.brentq`** y **3.241.280 evaluaciones de `excess(x)`** (`8.07 s` en `excess` + `1.98 s` en wrappers de `brentq` + `1.54 s` en el loop Python): para cada uno de los 40 nodos Gauss-Hermite, corre un `brentq` escalar en Python donde cada iteración construye un array NumPy pequeño `np.exp(-alpha * x - 0.5 * alpha**2)`.
2. **`roots_hermitenorm(40)` recalculado 7.780 veces (`0.64 s`)**: se computan los mismos 40 nodos y pesos constantes en cada evaluación de cada swaption (en contraste, `models/fourier.py` sí cachea `_nodes, _weights = roots_legendre(192)` a nivel de módulo).
3. **`curve_df` evaluado 31.120 veces (`0.65 s`)**: los factores de descuento iniciales `model.get_df(t)` y `model.get_df(ends)` son constantes durante toda la optimización sobre una curva inicial fija, pero se releen del objeto `Curve` en cada iteración del optimizador.

**Impacto esperado al corregir**:
- Cachear `_GH40 = roots_hermitenorm(40)` a nivel de módulo.
- Reemplazar los 40 `brentq` escalares por **Newton-Raphson vectorizado simultáneo sobre los 40 nodos** (la función $g(x) = \sum_i p_i e^{-\alpha_i x - \frac{1}{2}\alpha_i^2} - 1$ es estrictamente monótona y $C^\infty$ con derivada cerrada $g'(x) = -\sum_i \alpha_i p_i e^{-\alpha_i x - \frac{1}{2}\alpha_i^2}$; converge a $10^{-12}$ en 5–7 iteraciones matriciales `(40, n_coupons)`), con fallback a `brentq` solo si algún nodo no converge.
- Precomputar `df_t` y `df_ends` en el objeto `Swaption` o al inicio de `MarketCalibrator.calibrate`.
- **Speedup estimado: 20×–40×** (`14.5 s → ~0.3–0.6 s`).

### 2.3 Calibración histórica `KALMAN` (`9.15 s` vs `0.027 s` en `COVARIANCE`)
En `_kalman` ([src/fintoolsom/calibration/historical.py:278-315](file:///home/omohr/dev/fintoolsom/src/fintoolsom/calibration/historical.py#L278-L315)):
- En cada iteración de `L-BFGS-B`, recorre las 1.244 fechas en Python y forma la matriz de covarianza de innovación `variance` de tamaño `(m, m)` (`8×8` para 8 tenores), llamando a `np.linalg.cholesky` y dos `np.linalg.solve` en cada paso.
- Como el ruido de medición es escalar diagonal $R = \sigma_\varepsilon^2 I_m$ y el estado latente tiene dimensión $k \le 2$ (`G2++`), por la **identidad de Woodbury** toda la actualización se reduce a invertir una matriz $2\times 2$ en forma cerrada (sin Cholesky $8\times 8$).
- Además, durante la optimización construye las listas `states` e `innovations` (2.488 arrays por evaluación de la función objetivo) y luego los descarta tomando solo `filter_at(v)[0]`.
- **Speedup estimado: 8×–15×** (`9.15 s → ~0.6–1.0 s`).

---

## 3. Qué consume tiempo al GENERAR 10.000 ESCENARIOS

### 3.1 Motor base (volatilidad constante): ya es muy eficiente
Para 10.000 escenarios × 60 fechas mensuales con vol constante (`GBM` o `MertonJumpDiffusion`), el tiempo real sin `tracemalloc` es **`~0.3–0.5 s`**. El núcleo de `_Dynamics.step` ([src/fintoolsom/simulation/simulator.py:231-294](file:///home/omohr/dev/fintoolsom/src/fintoolsom/simulation/simulator.py#L231-L294)) hace exactamente lo que debe:
- Genera `rng.standard_normal((10_000, 12))` en C.
- Multiplica por la raíz de covarianza `(12, 12)` con BLAS.
- Actualiza `state`, `integral` y `cash[p]` con operaciones vectoriales contiguas sobre los 10.000 paths.

Con `HestonFX` (`1.15 s` raw / `1.68 s` con `tracemalloc`), el esquema Andersen `qe_step` ([src/fintoolsom/models/fx.py:169-208](file:///home/omohr/dev/fintoolsom/src/fintoolsom/models/fx.py#L169-L208)) está completamente vectorizado y solo consume `0.10 s` en los 363 subpasos semanales; el costo extra viene simplemente de multiplicar por 6× la cantidad de pasos (por `max_step_days=7`).

### 3.2 Cuello inesperado con `PiecewiseVol` (`3.85 s` raw / `8.01 s` `tracemalloc` en 600 pasos × 10k paths)
El `cProfile` de 600 pasos × 10.000 paths con `PiecewiseVol` reveló un hallazgo clave: **el costo extra NO viene de simular 10.000 paths, sino de overhead escalar en Python/NumPy que ni siquiera depende de `n_paths`**:

| Función en `cProfile` (`Full-Mkt piecewise`, 600 pasos × 10k) | Llamadas | `tottime` | `cumtime` | Causa |
|---|---:|---:|---:|---|
| `models/processes.py:B` | **301.526** | **1.024 s** | **1.738 s** | `np.broadcast_arrays` + `asarray` + `copy` llamados con floats escalares. |
| `simulation/simulator.py:step` | 696 | 0.885 s | 1.808 s | Trabajo real de MC (RNG + matmul `(10k, 12)`). |
| `models/processes.py:integral_covariance` | **75.303** | **0.427 s** | **1.571 s** | Doble loop Python `for i ... for j` sobre segmentos de `PiecewiseVol`. |
| `models/processes.py:integral_variance_interval` | **4.176** | 0.157 s | **1.694 s** | Llamado `2×` por curva y por paso en `shift_integral(t, end)`. |

**Por qué ocurre**:
1. En cada paso `[t, end]` y por cada curva, `_CurveDynamics.integral` llama a `model.shift_integral(t, end)` = `log(df(t)/df(end)) + 0.5 * (variance(end) - variance(t))`. Con `PiecewiseVol`, eso ejecuta `integral_variance_interval(0, end)` y `integral_variance_interval(0, t)` **desde cero** en cada paso, recalculando el mismo `variance(t)` del paso anterior y recorriendo todos los nodos previos de `PiecewiseVol` en loops Python anidados!
2. Cada llamada a `B(a, t)` ([src/fintoolsom/models/processes.py:132](file:///home/omohr/dev/fintoolsom/src/fintoolsom/models/processes.py#L132)) convierte floats escalares en arrays 0-D de NumPy, invoca `np.broadcast_arrays`, copia el array y evalúa `np.divide(..., where=...)` — **301.526 veces = 45 % del tiempo total**.
3. En `_Dynamics.step`, la caché `roots` usa `key = (round(t, 10), round(end, 10))` cuando `is_time_dependent=True`, logrando **0 % de aciertos de caché** en la grilla, aunque si `[t, end]` cae completamente dentro del mismo tramo de volatilidad (lo cual ocurre en >98 % de los pasos de una grilla de 600–746 fechas con 4 nodos!), `joint_covariance_interval` depende únicamente de `(segment_id, dt)`!

**Speedup estimado para `PiecewiseVol` en simulación**: **3×–4×** (llevando `3.85 s → ~1.0–1.2 s`, casi idéntico a volatilidad constante).

---

## 4. Qué consume tiempo al GENERAR MUCHOS PASOS (y valorizar portafolios)

Cuando se pasa de una grilla mensual simple (60 fechas) a una grilla de eventos contractuales + CSA (`call_days=5`, `settlement_days=1`, `mpor_days=10`), el número de fechas salta de `48` a **`746`** (15.5× más pasos), y el costo total pasa a estar dominado por **`Portfolio.valuate_scenarios`** (`9.7 s` híbrido / `20.2 s` *piecewise* a 1.000 paths para 100 trades):

### 4.1 Valorización de swaps y bonos (`_Slice.swap` / `_Slice.amount` / `_Slice.df`)
En `cProfile` de `valuate_scenarios` (100 trades × 1.000 paths × 48 fechas):
- **Con vol constante (`0.383 s`)**: el **60 % (`0.231 s`)** se consume en Python iterando `for trade` → `for leg` → `for j, d in enumerate(leg.payment_dates)` (`1.920` llamadas a `swap`, `27.616` a `amount`, `57.364` a `df`, `183.078` a `isinstance`, `71.707` a `Currency.__eq__`). Cada cupón suma un vector `(n_paths,)` a `pv` en Python en lugar de multiplicar una matriz de DFs `(n_paths, n_coupons)` por un vector de flujos fijos o accruals.
- **Con vol *piecewise* (`0.698 s`, casi 2× más lento; `20.15 s` en 746 fechas)**: `bond_price` salta de `0.097 s` a **`0.413 s` (59 % del total)** porque `GaussianModel.variance_between(t0, t1)` ([src/fintoolsom/models/short_rate.py:173-196](file:///home/omohr/dev/fintoolsom/src/fintoolsom/models/short_rate.py#L173-L196)) hace un **list comprehension escalar** `[integral_variance_interval(..., t0, float(u)) for u in t1_arr.reshape(-1)]` en lugar de evaluar vectorizadamente todos los vencimientos `t1` a la vez (o cachear las integrales acumuladas por nodo).

### 4.2 Alerta crítica: Opciones (`Option`, `Caplet`, `Cap`, `Floor`, `Swaption`) en `valuate_scenarios`
En `_Slice.trade` ([src/fintoolsom/portfolio/valuation.py:372-415](file:///home/omohr/dev/fintoolsom/src/fintoolsom/portfolio/valuation.py#L372-L415)):
- Para cualquier opción (FX `Option`, `Caplet`, `Cap`/`Floor`, `Collar`, `Swaption` antes de ejercicio), `valuate_scenarios` llama a `self.markets()`, que invoca **`Simulation.get_market(day, path)` en un bucle Python sobre todos los `n_paths`**.
- Medimos `Simulation.get_market` en **`32.4 ms` por path** (en la mitad de una grilla de 48 fechas; crece linealmente $O(D)$ con las fechas previas!).
  - Causas dentro de `get_market` ([src/fintoolsom/simulation/simulator.py:324-432](file:///home/omohr/dev/fintoolsom/src/fintoolsom/simulation/simulator.py#L324-L432)):
    1. `deepcopy(original.indexes_history)` y `deepcopy(original.interest_rates)` (clona 1.244+ días de historia en cada path!).
    2. Loop sobre todas las fechas previas `for d in self.dates: if d > day: break` recalculando `_curves(d, path)` y `add_rate` / `add_fx_rate` repetidamente.
    3. `dynamics.uf.populate(...)` reconstruye diariamente la UF con `extend_with_cpi` y crea un `PillarCurve` nuevo por path.
    4. `roll_surfaces(...)` clona y recalcula las superficies de volatilidad por path.
- **Proyección**: con 10.000 paths y 1 sola opción en el portafolio, `self.markets()` costaría **~324 segundos (~5.4 minutos) POR CADA FECHA de valuación** (y en 50 fechas, >4 horas!).

### 4.3 Colateral y Exposición (`CollateralSimulator` + `ExposureCalculator`)
- Con 746 fechas × 1.000 paths: **`0.45–0.67 s`**. Ya vectoriza la dimensión `n_paths` en cada fecha; el bucle sobre fechas es intrínsecamente secuencial por dependencia de ruta del saldo de colateral. No es cuello de CPU hoy (pero sí impacta memoria, ver §6).

---

## 5. Qué es Vectorizable vs qué vale la pena Paralelizar

### 5.1 Vectorización (Prioridad Alta — máximo retorno sin complejidad de IPC)

| Módulo / Función | Qué vectorizar | Esfuerzo | Impacto estimado |
|---|---|---|---|
| `processes.py` (`B`, `integral_variance_interval`) + `short_rate.py` (`variance_between`, `shift_integral`) | Fast-path escalar con `math.expm1` en `B`; versión vectorizada de `integral_variance_interval` sobre arrays `t1`; acumular `variance(t)` paso a paso en `simulate`; cachear `roots` por `(segment_id, dt)`. | Bajo | **3×–4×** en `simulate` *piecewise* y **2×** en `valuate_scenarios` *piecewise*. |
| `calibration/options.py` (`Swaption._gaussian_put`) | Cachear `roots_hermitenorm(40)`; Newton-Raphson vectorizado sobre `(40, n_coupons)`; precomputar `df(t)` y `df(ends)` de la curva congelada. | Medio | **20×–40×** en calibración *full-market* de `G2++` (`14.5 s → < 0.5 s`). |
| `portfolio/valuation.py` (`_Slice.trade` para opciones) | Pricers vectorizados directos sobre arrays `(n_paths,)` para FX `Option` (Black-Scholes), `Caplet`/`Cap`/`Floor` y `Swaption` (Bachelier / Shifted-Black), evitando `Simulation.get_market` en masa. | Medio | **500×–2.000×** cuando el portafolio contiene opciones (de minutos/horas a < 1 s). |
| `portfolio/valuation.py` (`_Slice.swap`, `_Slice.bond`) | Pre-compilar cada swap/bono antes del loop de fechas (estilo `ValuationBatch`): usar matrices `(n_paths, n_coupons)` para flujos fijos y proyecciones flotantes en una sola operación BLAS por leg/curva, evitando el loop por cupón en Python. | Medio-Alto | **3×–6×** en `valuate_scenarios` de carteras grandes en grillas CSA (`746` fechas). |
| `calibration/historical.py` (`_kalman`) | Reducción de Woodbury `2×2` (evitar Cholesky `8×8` por fecha) y `return_states=False` durante `minimize`. | Bajo-Medio | **8×–15×** en calibración Kalman. |
| `simulation/inflation.py` (`UFPaths._forward`) | Precomputar/vectorizar `_correction_between` sobre el vector `maturity` en lugar de list comprehension escalar. | Bajo | Elimina overhead de inflación con `PiecewiseVol`. |

### 5.2 Paralelización (Dónde SÍ paga y dónde NO)

**Sí vale la pena paralelizar:**
1. **`build_markets()` / `history_with_uf_proxy()` (1.244 cierres)**: tareas 100 % independientes por día (`~29 ms`/día). Con `ProcessPoolExecutor` en 4–8 núcleos baja de `36 s` a **`~5–9 s`** (y combinándolo con caché en disco a `< 0.2 s` en corridas repetidas).
2. **Bloques de escenarios (`simulate_blocks` + `valuate_scenarios` + `ExposureCalculator`) para cargas grandes (`N >= 10.000` × grillas CSA de 500–800 fechas)**:
   - `MarketSimulator.simulate_blocks` ya genera `SeedSequence.spawn` determinista e independiente por bloque.
   - Paralelizar bloques en procesos (`ProcessPoolExecutor`) donde cada worker simula un bloque (p. ej. 1.024–2.048 paths), valoriza el portafolio, simula el CSA y devuelve únicamente los perfiles agregados `(D, block_size)` (o métricas `EE`/`NEE` + muestras para `PFE`) escala casi linealmente con núcleos **y** mantiene la RAM acotada.
3. **Baterías de `stress_test` o múltiples contrapartes / curvas independientes** en calibración multi-moneda.

**NO vale la pena paralelizar:**
1. **`MarketSimulator.simulate` para `N <= 10.000` y `D <= 100` (`0.3–0.5 s`)**: el overhead de `fork`/`spawn` y serialización de `Market` + curvas supera el tiempo de simulación.
2. **El paso temporal interno de `simulate` o `CollateralSimulator.simulate`**: son recursiones Markovianas/path-dependent estrictamente secuenciales en el tiempo.
3. **Hilos Python (`ThreadPoolExecutor`) en `_Slice.swap`, `_gaussian_put` o `_kalman`**: están limitados por el GIL de Python; paralelizarlos con threads no acelera nada (primero hay que vectorizarlos en NumPy).

---

## 6. Revisión de Consumo de Memoria

### 6.1 Huella de memoria proyectada a 10.000 escenarios (`float64`)

| Estructura | Fórmula | 60 fechas × 10k paths | 600 fechas × 10k paths | 798 fechas × 10k paths × 380 trades |
|---|---|---:|---:|---:|
| `Simulation.states` (6 drivers) | $D \cdot N \cdot 6 \cdot 8$ B | 28.8 MB | 288.0 MB | 383.0 MB |
| `Simulation.discounts` (3 curvas) | $D \cdot N \cdot 3 \cdot 8$ B | 14.4 MB | 144.0 MB | 191.5 MB |
| `Simulation.cash_fx` (1 par) | $D \cdot N \cdot 8$ B | 4.8 MB | 48.0 MB | 63.8 MB |
| `UFPaths.offsets` + `levels` | $(D_{\text{grid}} + N_{\text{cpi}}) \cdot N \cdot 8$ B | 14.4 MB (**33.8 MB** con Heston!) | 65.1 MB | ~80 MB |
| `ScenarioValuation.mtm` (sin `groups`) | $(D+1) \cdot N \cdot P \cdot 8$ B | — | — | **24.26 GB** |
| `ScenarioValuation.flows` (sin `groups`) | $(D+1) \cdot N \cdot P \cdot 8$ B | — | — | **24.26 GB** |
| **Total `mtm + flows` sin bloques/grupos** | $2 \cdot (D+1) \cdot N \cdot P \cdot 8$ B | — | — | **48.5 GB** *(inviable en RAM)* |
| **Con `simulate_blocks(block_size=1024)` + `groups` (1 netting set)** | $2 \cdot (D+1) \cdot 1024 \cdot 1 \cdot 8$ B | — | — | **~13 MB** por bloque |

### 6.2 Consumos INNECESARIOS detectados (a corregir)

1. **`UFPaths.offsets` almacena TODOS los pasos internos de `grid`, no solo `requested`** ([src/fintoolsom/simulation/inflation.py:130](file:///home/omohr/dev/fintoolsom/src/fintoolsom/simulation/inflation.py#L130)):
   - En `HestonFX` (5Y mensual = 60 fechas pedidas, pero `max_step_days=7` genera 363 pasos internos), `UFPaths.offsets` guarda **363 arrays de 10.000 floats = `29.0 MB`** en vez de `4.8 MB` (**6× desperdicio**).
   - **Fix trivial (1 línea)**: pasar `store=(day in requested)` a `dynamics.uf.step(...)` y guardar `self.offsets[day] = self.offset` solo cuando `day in requested`!
2. **`ScenarioValuation.flows` almacenado como cubo denso 3D `(D, N, P)`** ([src/fintoolsom/portfolio/valuation.py:466](file:///home/omohr/dev/fintoolsom/src/fintoolsom/portfolio/valuation.py#L466)):
   - Duplica exactamente la memoria de `ScenarioValuation` (en nuestro benchmark de 100 trades × 746 fechas × 1.000 paths: `597.6 MB` para `mtm` + **`597.6 MB` para `flows`**, donde >95 % de las entradas son `0.0`!).
   - Además, `ExposureCalculator` con MPOR solo necesita el flujo agregado por netting set, y `cash` solo usa `flows.sum(axis=2)`!
   - **Fix**: almacenar `flows` en formato disperso por fecha de pago (solo `(date_idx, trade_idx) -> ndarray(N,)` para fechas con pagos no nulos), o acumular directamente el flujo agregado por `group`/netting set cuando no se pidan flujos por trade. Esto reduce la memoria de `ScenarioValuation` prácticamente a la **mitad (~50 % ahorro)**.
3. **Copias 3D temporales en `ExposureCalculator.calculate` y `ScenarioValuation.select`**:
   - En [src/fintoolsom/risk/exposure.py:118-120](file:///home/omohr/dev/fintoolsom/src/fintoolsom/risk/exposure.py#L118-L120): `v = valuation.values(group.trade_ids)` realiza indexación avanzada (`mtm[:, :, indices]`), que **copia el cubo 3D completo** (`+598 MB` en el benchmark de 100t × 746d × 1k paths, llevando el pico de `1.20 GB` a **`1.93 GB`**!) inmediatamente antes de colapsarlo con `v.sum(axis=2, keepdims=True)`.
   - **Fix**: cuando `group.close_out_netting=True` (caso estándar con CSA), sumar por trade en un acumulador 2D `(D, N)` sin materializar el cubo 3D copiado (`out = np.zeros((D, N))` + `out += mtm[:, :, idx]`), ahorrando **`~600 MB`** en el benchmark (y decenas de GB a gran escala)!
   - Similarmente, en [src/fintoolsom/portfolio/valuation.py:78](file:///home/omohr/dev/fintoolsom/src/fintoolsom/portfolio/valuation.py#L78), `select` crea `self.flows[:, :, columns] * self.cash_discounts[:, :, None]` (otro cubo 3D temporal) antes de `cumsum`.
4. **`CollateralSimulator.simulate` asigna siempre 5 arrays `(D, N)`** ([src/fintoolsom/risk/collateral.py:100](file:///home/omohr/dev/fintoolsom/src/fintoolsom/risk/collateral.py#L100)):
   - `calls`, `settled`, `balance`, `effective`, `pending` consumen `5 × D × N × 8 B` (~`300 MB` a 746 fechas × 10k paths). Para XVA solo se necesita `effective` (y opcionalmente un flag `keep_ledger=False` para no retener los otros 4 arrays cuando solo se requiere el perfil de exposición).
5. **Fragmentación en `Simulation` (`dict[date, ndarray]`)**:
   - Guardar `states`, `discounts` y `cash_fx` en diccionarios por fecha crea cientos/miles de objetos pequeños y obliga a `ExposureCalculator` a hacer `np.vstack(...)` (otra copia completa de `discounts` y `cash_fx`!). Almacenar un array contiguo 3D/2D `(D, N, ...)` indexado por un diccionario `date -> row_idx` mejora localidad de caché y elimina los `np.vstack`.

### 6.3 Consumos JUSTIFICADOS (no sacrificar precisión)
- **`float64` en simulación de estados, descuentos y calibración**: justificado para estabilidad numérica de `expm1`, `bond_price`, `shift_integral` y convergencia de `least_squares` (`1e-12`). Solo tendría sentido ofrecer `float32` como opción explícita en cubos de reporte final `ScenarioValuation` si se requiere almacenamiento masivo.
- **Patrón `simulate_blocks` + `groups`**: diseño arquitectónicamente correcto y ya implementado para mantener la memoria acotada $O(D \cdot B \cdot G)$ en lugar de $O(D \cdot N \cdot P)$.
- **`_Slice.cache` descartado por fecha**: mantiene la memoria de `prefetch` acotada a una sola fecha de valuación (`~5–30 MB`) y evita recalcular `bond_price` repetidamente entre trades que comparten fechas de pago.

---

## 7. Hoja de Ruta Priorizada de Optimizaciones

| Prioridad | Acción | Archivo(s) | Complejidad | Ganancia esperada |
|---:|---|---|---|---|
| **P0** | Fast-path escalar en `B()`, vectorizar `variance_between` / `integral_variance_interval`, acumular `variance(t)` en `shift_integral` y cachear `roots` por `(segment_id, dt)`. | `models/processes.py`, `models/short_rate.py`, `simulation/simulator.py` | Baja | **3×–4×** en simulación *piecewise*; **2×** en `valuate_scenarios` *piecewise*. |
| **P0** | Guardar `UFPaths.offsets[day]` solo en `requested` + eliminar copia 3D en `ExposureCalculator` cuando `close_out_netting=True`. | `simulation/inflation.py`, `risk/exposure.py` | Baja | **-80 %** RAM en `UFPaths` con Heston; **-35 %** pico RAM en `ExposureCalculator`. |
| **P1** | Cachear `roots_hermitenorm(40)` + Newton-Raphson vectorizado en `Swaption._gaussian_put` + pre-cómputo de DFs iniciales. | `calibration/options.py` | Media | **20×–40×** en calibración *full-market* de `G2++` (`14.5 s → < 0.5 s`). |
| **P1** | Pricers vectorizados de opciones (`Option`, `Caplet`/`Cap`/`Floor`, `Swaption`) en `_Slice.trade` sin llamar a `Simulation.get_market`. | `portfolio/valuation.py` | Media | **500×+** en portafolios que incluyan opciones. |
| **P2** | Pre-compilar cupones de `Swap` / `BondPosition` por fecha/curva (álgebra matricial `(N, n_coupons)`) y hacer `flows` disperso (o opcionalmente agregado) en `ScenarioValuation`. | `portfolio/valuation.py` | Media-Alta | **3×–6×** en `valuate_scenarios` y **-50 %** RAM en `ScenarioValuation`. |
| **P2** | Identidad de Woodbury `2×2` en `_kalman` + omitir listas `states`/`innovations` durante `L-BFGS-B`. | `calibration/historical.py` | Baja-Media | **8×–15×** en calibración Kalman. |
| **P3** | Paralelización por procesos de `build_markets()` / `history_with_uf_proxy()` y runner paralelo sobre `simulate_blocks` para corridas `N >= 10.000` con CSA. | `dev_data/build_markets.py`, `simulation/simulator.py` | Media | **4×–8×** en CPU multicore (escalado lineal en bootstrap y XVA por bloques). |
