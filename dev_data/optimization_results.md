# Resultados de Optimización — Calibración y Simulación

Mediciones tomadas ejecutando [`dev_data/portfolio_valuation.ipynb`](portfolio_valuation.ipynb) de punta a punta en un kernel limpio de Jupyter (muestreo de `VmRSS` cada `50 ms` sobre el árbol de procesos del kernel + `VmHWM` del proceso principal), verificando todas las aserciones numéricas y la suite completa de tests (`5.576 passed`).

| paso | trabajo realizado (leve descripción de lo optimizado) | dónde (archivos) | tiempo total de ejecución del notebook | memoria promedio del notebook | memoria máxima del notebook |
|---:|---|---|---:|---:|---:|
| **0** | Escenario base sin optimizaciones (referencia inicial sobre `c7a3ccd`). | — | **95.92 s** | **614.5 MB** | **1,081.2 MB** |
| **1** | Fast-path escalar (`math.expm1`) en `B()` e `integral_covariance()`, simetría `i <= j` en `integral_variance()`, pre-cómputo vectorizado de `shift_integral` en la grilla y caché de `roots` por `(segmento, dt)`. | `src/fintoolsom/models/processes.py`, `src/fintoolsom/simulation/simulator.py` | **82.72 s** | **565.3 MB** | **1,081.4 MB** |
| **2** | Pricers vectorizados de opciones (`Option`, `Caplet`/`Cap`/`Floor`/`Collar`, `Swaption`) directo desde `_Slice` sin llamar a `Simulation.get_market`, más `SABRModel` y superficies de tasa vectorizadas sobre arrays de forwards. | `src/fintoolsom/portfolio/valuation.py`, `src/fintoolsom/models/sabr.py`, `src/fintoolsom/market/rate_vol_surface.py` | **82.30 s** | **564.7 MB** | **1,086.8 MB** |
| **3** | Caché global de `roots_hermitenorm(40)`, Newton-Raphson vectorizado en espacio logarítmico sobre los 40 nodos en `Swaption._gaussian_put` y caché de DFs de la curva inicial congelada. | `src/fintoolsom/calibration/options.py` | **71.35 s** | **555.5 MB** | **1,083.8 MB** |
| **4** | Guardar `UFPaths.offsets` solo en fechas `requested`, eliminar copias 3D en `ExposureCalculator` y `ScenarioValuation.select`, acumular flujos 2D sin copias en `valuate_scenarios` y almacenar slices contiguos en `prefetch`. | `src/fintoolsom/simulation/inflation.py`, `src/fintoolsom/simulation/simulator.py`, `src/fintoolsom/risk/exposure.py`, `src/fintoolsom/portfolio/valuation.py` | **71.95 s** | **553.9 MB** | **1,065.9 MB** |
| **5** | Swaps pre-compilados en `valuate_scenarios` (BLAS `gemv` + telescopado OIS `O(1)` + skip `O(1)` de trades vencidos), `build_markets()` paralelo con `ProcessPoolExecutor` sin caché diario en curvas históricas ni copias $O(D^2)$ de ICP, y soporte `n_workers` en `simulate_blocks`. | `src/fintoolsom/portfolio/valuation.py`, `dev_data/build_markets.py`, `dev_data/stochastic_check.py`, `src/fintoolsom/simulation/simulator.py` | **39.61 s** | **608.7 MB** | **795.6 MB** (kernel) / **1,534.0 MB** (árbol 8 workers) |

## Notas sobre las métricas

- **Reducción total de tiempo**: **`95.92 s → 39.61 s`** (**-58.7 %**, **2.42× más rápido**):
  - `calibration`: **`48.81 s → 9.37 s`** (**5.2× más rápido**).
  - `mc-portfolio`: **`30.66 s → 14.75 s`** (**2.1× más rápido**).
  - `mc-simulation`: **`1.58 s → 1.15 s`** (**1.4× más rápido**).
- **Memoria en Paso 5**: la memoria pico del proceso principal del kernel (`VmHWM`) bajó de **`1,081.2 MB` → `795.6 MB`** (**-26.4 %**) al eliminar el caché diario de las 1.244 curvas históricas y las copias cuadráticas de `icp_levels`. El pico de `1,534.0 MB` corresponde a la suma instantánea del árbol de procesos durante los ~7 segundos en que los 8 workers de `ProcessPoolExecutor` corren en paralelo.
- **Impacto fuera del portafolio actual del notebook**:
  - **Paso 2**: `portfolio.csv` no incluye opciones (solo swaps, forwards y NDFs), pero en un portafolio con `Swaption` + `Collar` + `FX Call` a `10.000` escenarios, el tiempo pasó de `~648 s` (vía `get_market`) a **`0.020 s`** con acuerdo exacto (`rtol=1e-10`).
  - **Paso 4**: en simulaciones con `HestonFX` (subpasos 7d) reduce `UFPaths.offsets` en **-83 %** (`29.0 MB → 4.8 MB`) y en `ExposureCalculator` con CSA sin agrupar elimina una copia 3D completa (`~600 MB` en 100 trades × 746 fechas × 1.000 paths).
