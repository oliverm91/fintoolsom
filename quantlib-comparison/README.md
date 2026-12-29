# Comparación `fintoolsom` vs QuantLib

Suite autocontenida de validación cruzada entre **`fintoolsom`** y **[QuantLib](https://pypi.org/project/QuantLib/)** (`QuantLib 1.44.1`), organizada progresivamente desde los cálculos más atómicos (conteo de días y devengo) hasta simulación Monte Carlo multifactorial y perfiles de exposición / XVA.

> **Aviso sobre datos de mercado (`dev_data/data-fake.csv`):** Los notebooks leen por defecto [`dev_data/data-fake.csv`](../dev_data/data-fake.csv) (incluido en el repositorio, no ignorado por git), con la misma estructura y cantidad de datos que el histórico de cierre (`2026-12-24`), pero con cotizaciones de mercado **levemente alteradas** para evitar problemas de redistribución con Bloomberg. **El dólar (`USDCLP`), la UF (`dev_data/uf_spot.csv`) y el ICP (`CLICP`) no se alteran**, y las correlaciones entre series se preservan de forma casi idéntica (`|Δρ| < 0.007`). Si `data-fake.csv` no estuviera disponible, se usa [`market_checks/quotes.json`](../market_checks/quotes.json) como respaldo.

No modifica ningún archivo de `src/fintoolsom/`, `pyproject.toml` ni `uv.lock`.

## Estructura

| Archivo | Propósito |
|---|---|
| [`requirements.txt`](requirements.txt) | Dependencias adicionales (`QuantLib`, `open-source-risk-engine`, `pandas`, `matplotlib`, `nbformat`, `nbclient`) |
| [`ql_compat.py`](ql_compat.py) | Adaptadores de fechas, calendarios, conteos de días, capitalización y curvas `fintoolsom ↔ QuantLib` |
| [`market_snapshot.py`](market_snapshot.py) | Cargador determinista del cierre sintético (`dev_data/data-fake.csv`, fecha `2026-12-24`) y cubos de volatilidad de `dev_data/` |
| [`bond_helpers.py`](bond_helpers.py) | Constructores pareados de conteo de días, capitalización, devengo y bonos internacionales |
| [`curve_helpers.py`](curve_helpers.py) | Bootstrapping pareado SOFR, ICP (single y dual-curve CSA), USD\|ICP (FX + XCCY) y UF (CIP) |
| [`derivative_helpers.py`](derivative_helpers.py) | Valorización pareada de forwards/NDFs, swaps OIS/XCCY, opciones FX, caps/floors, swaptions y SABR |
| [`stochastic_helpers.py`](stochastic_helpers.py) | NS/NSS, modelos estocásticos analíticos (HW1F, G2++, Vasicek, CIR, Heston) y Monte Carlo / XVA |
| [`funding_helpers.py`](funding_helpers.py) | Referencia independiente de llamadas de margen, garantías liquidadas e integración de FCA, FBA y FVA para el notebook 06 |
| [`ore_helpers.py`](ore_helpers.py) | Adaptadores en memoria para ejecutar `ORE` (`NPV`, `SENSITIVITY`, `EXPOSURE`, `XVA`) en el notebook 07 |
| [`run_notebooks.py`](run_notebooks.py) | Ejecutor CLI para re-ejecutar todos o algunos notebooks con `nbclient` |

## Notebooks y Resumen de Resultados

| # | Notebook | Alcance | Resultado Principal (`fintoolsom` vs QuantLib) |
|---|---|---|---|
| 01 | [`01_atomic_daycount_accrued_bonds.ipynb`](01_atomic_daycount_accrued_bonds.ipynb) | 10 conteos de días, 8 capitalizaciones, devengo y yield desde valor limpio en 7 convenciones de bonos internacionales + bono amortizable | Exacto: conteos `≤ 5.6e-17`, devengo `≤ 1.1e-14`, yield `≤ 5e-12 bps` |
| 02 | [`02_discount_curves.ipynb`](02_discount_curves.ipynb) | `build_curves` sobre cierre `2026-12-24`: SOFR OIS, ICP OIS (single y dual-curve SOFR CSA), 3 interpolaciones, USD\|ICP multicurrency y UF CIP | SOFR `< 1e-8 bps`, ICP single/dual `< 4e-10 bps`, XCCY 18M–20Y `0.02–0.12 bps`, UF CIP exacto |
| 03 | [`03_forwards_swaps_options.ipynb`](03_forwards_swaps_options.ipynb) | Forwards FX / NDFs (`USDCLP`, `UFCLP`), swaps OIS y XCCY (CSA ICP y SOFR), opciones FX Garman-Kohlhagen, Caps/Floors, Swaptions y sonrisa SABR | Forwards/OIS/XCCY/FX Opt/Swaptions `≤ 1e-12` rel., Caps `≤ 0.01 bps` nocional, SABR exacto en `β=1` y ATM |
| 04 | [`04_nelson_siegel_svensson.ipynb`](04_nelson_siegel_svensson.ipynb) | Fórmula directa NS/NSS, ajuste a curvas cero reales (SOFR/ICP) y ajuste a 12 bonos cuponados (`duration_weighted=True/False`) | Fórmula `≤ 1e-11 bps`, ajuste curva cero NSS `0.007 bps`, ajuste 12 bonos `0.0000 bps` |
| 05 | [`05_stochastic_models.ipynb`](05_stochastic_models.ipynb) | `HullWhite1F`, calibración a swaptions, `G2PlusPlus`, `Vasicek`, `CIR` y `HestonFX` | ZCB/caplets `≤ 2.3e-16`, swaptions HW/G2 `≤ 2.5e-5 bps`, Heston `≤ 7.4e-12` rel., calibración `Δa = 5e-5` |
| 06 | [`06_montecarlo_valuation_scenarios.ipynb`](06_montecarlo_valuation_scenarios.ipynb) | Escenarios MC bajo $Q$ (HW1F, G2++, IR+FX correlacionado) y perfiles de exposición EE/EPE/PFE/NEE + CVA/DVA y FVA sobre swap SOFR 5Y, CollVA y CTD en un swap ICP 5Y | Martingalas `|z| < 1.6`, distribuciones y correlaciones equivalentes, EE/EPE/CVA dentro de ruido muestral MC (`~0.3%–2%`) |
| 07 | [`07_risk_sensitivities_ccp_ore.ipynb`](07_risk_sensitivities_ccp_ore.ipynb) | Sensibilidades de portafolio (`DV01`, `Key-Rate DV01`, `FX Delta/Gamma`, `Vega`, `CS01`, `JTD`, `Quote DV01`), `Repo`/`Pacto` (solo FX), VaR/ES con atribución exacta y CCP nativo (`MVA`, `DFVA`, `QCCP KVA`, `clearing_impact`) vs **ORE 1.8** | Vega FX `0.00%`, FX Gamma `0.03%`, FX Delta `0.04%–0.06%`, DV01 `< 0.9%`, CVA/DVA y EE(t) consistentes con ORE; neteo multilateral en CCP exacto |

La sección 5 del notebook 06 compara el cambio de valor de un swap ICP bajo cinco acuerdos de colateral en efectivo. QuantLib descuenta el swap con curvas construidas por separado. La diferencia de CollVA determinista fue inferior a CLP 0,01 en cada caso. La prueba estocástica contrasta el descuento simulado con la curva limpia de SOFR y muestra el efecto de los umbrales y la sustitución sobre el XVA. Los apartados 5.4 y 5.5 verifican el precio forward de un bono con cupón intermedio frente a `ql.BondForward` y comparan la sustitución total con la entrega de bonos o efectivo solo para incrementos. El apartado 5.6 reconstruye la curva USD en tres trayectorias de Monte Carlo y comprueba el precio sucio del bono con QuantLib a los 360 días.

La sección 6 compara FCA, FBA y FVA en USD para 12 escenarios del mismo swap SOFR. Incluye exposición sin CSA, frecuencia de llamadas, umbrales, MTA, condiciones asimétricas, desfase de liquidación, reutilización y haircuts de CSA y repo sobre un bono. Cada motor genera 4.000 trayectorias. La referencia usa precios y curvas de QuantLib con una implementación independiente del margen y la integración de costos. Con las mismas entradas se comprueba cada intervalo de FCA y FBA con tolerancia de USD `1e-8`. Con trayectorias independientes se contrasta cada diferencia con su error estándar.

## Convenciones Relevantes Documentadas

1. **Nelson-Siegel / Svensson ($\lambda, \mu$ vs $\kappa$):** `fintoolsom` parametriza por **años al pico de curvatura** ($x = \text{HUMP\_PEAK} \cdot t / \lambda$, con $\text{HUMP\_PEAK} \approx 1.7932821329$), mientras QuantLib usa decaimiento $\kappa = \text{HUMP\_PEAK} / \lambda$. Bajo ese mapeo ambos modelos son algebraicamente idénticos a `1e-16`.
2. **SABR ($\beta < 1$):** `fintoolsom` aplica la corrección exacta de **Obloj (2008)**, mientras `ql.sabrVolatility` usa **Hagan (2002)**. Coinciden exactamente en ATM y para $\beta = 1$, y divergen suavemente (`~0.3–2.5 bps`) en alas extremas (`±200 pb`) cuando $\beta < 1$.
3. **Colateral CSA en ICP `≥ 18M` y FX Spot (`T+0` vs `T+2`):** En el mercado chileno (`dev_data/quote_conventions.json`), los swaps ICP y basis XCCY desde 18M colateralizan en USD/SOFR; al suministrar la curva `CLP|SOFR` como curva de descuento en QuantLib, el bootstrap ICP coincide a `1e-10 bps`. En el tramo corto FX (1W–1Y), `fintoolsom` ancla el spot FX en `T+0` con NDF fixing `T-1`, mientras `ql.FxSwapRateHelper` ancla el spot en `T+2`.
4. **Carry estocástico en Monte Carlo IR + FX:** `fintoolsom` integra $\int (r_d - r_f)\,ds$ por trayectoria bajo medida doméstica $Q$, capturando la covarianza entre tasas y FX en horizontes largos (2Y–3Y), a diferencia del drift forward determinista de `ql.GarmanKohlagenProcess`.

## Cómo Ejecutar

Desde la raíz del repositorio:

```bash
# Instalar dependencias adicionales de comparación en .venv (sin tocar pyproject.toml ni uv.lock)
uv pip install --python .venv/bin/python -r quantlib-comparison/requirements.txt

# Re-ejecutar toda la suite (~15 segundos en total)
.venv/bin/python quantlib-comparison/run_notebooks.py

# O ejecutar un notebook puntual
.venv/bin/python quantlib-comparison/run_notebooks.py 03_forwards_swaps_options.ipynb
```
