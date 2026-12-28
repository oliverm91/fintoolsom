# Integración de bonos a simulaciones de portafolios

Notas de diseño y brechas pendientes para simular carteras mixtas (derivados + bonos `CLBond` e `InternationalBond`) sobre `Market`, `ModelSet`, `MarketSimulator` y `Calculator`.

---

## Arquitectura objetivo

Para valorizar bonos bajo escenarios de mercado sin explotar la dimensionalidad del simulador, el enfoque estándar es descomponer la curva de descuento del bono en tres capas:

1. **Curva base libre de riesgo / swap** (`ICP`, `SOFR`, `UF`, o curva soberana `BTP`/`BTU`/`UST`): modelada como curva principal (`G2PlusPlus`, `HullWhite1F`).
2. **Curva de spread de crédito / liquidez** por emisor, sector o rating (p. ej. `CORP_AA_UF`, `IG_USD`): modelada como curva derivada sobre la curva base mediante `AdditiveSpread` y un modelo de spread correlacionado con tasas y FX.
3. **Z-spread (o *discount margin*) idiosincrático fijo por bono**: calibrado en $t = 0$ contra el precio de mercado y mantenido constante como desplazamiento paralelo (`Curve.parallel_bump_bps`) sobre la curva de crédito simulada.

---

## Qué ya existe en la librería

- **Transformación de curvas derivadas**: `AdditiveSpread` y `_CombinedCurve` en `src/fintoolsom/risk_factors/curves.py`.
- **Dinámica conjunta con varianza cruzada**: `GaussianSpreadModel` (`src/fintoolsom/models/inflation.py`) y `_JointCurve` en `src/fintoolsom/simulation/simulator.py`.
- **Valorización sobre curvas**: `Bond.get_present_value_zc`, `Bond.get_z_spread`, `InternationalBond.valuate_from_market(..., discount_curve=...)`, `Curve.parallel_bump_bps` y calibración de curvas desde bonos (`NelsonSiegel`, `NelsonSiegelSvensson`).
- **Paso del tiempo y simulación**: `Market.age(u)`, `MarketHistory`, `ModelSet`, `HybridCalibrator`, `estimate_correlation` y `MarketSimulator`.

---

## Fase 1 — Escenarios de mercado (tasas + spreads, sin default)

Son las piezas mínimas necesarias para simular MtM, VaR, ALM y carry de portafolios con bonos:

### 1. Claves de curva de crédito / emisor en `Market`, `MarketHistory` y `ModelSet`
- **Estado actual**: `Market.set_curve` (`src/fintoolsom/market/market.py`) y `ModelSet._add` (`src/fintoolsom/simulation/model_set.py`) solo aceptan claves de tipo `Index | Currency`. No es posible registrar una curva soberana ni corporativa (p. ej. `BTP_CLP`, `CORP_AA_UF`).
- **Qué falta**:
  - Introducir un identificador ligero inmutable (p. ej. `CreditCurveKey(name: str, currency: Currency)` o `CurveKey`) aceptado en `Market.curves`, `MarketHistory.get_curve_history`, `Market.age`, `ModelSet.add_curve` / `add_derived_curve` y `MarketSimulator`.
  - Permitir extraer historias de spreads de crédito (`extract_history`) y estimar correlaciones en `estimate_correlation` contra tasas base y FX.

### 2. Conexión de bonos a `Calculator` y `ValuationBatch`
- **Estado actual**: `Calculator.valuate` y `Calculator.valuate_many` (`src/fintoolsom/derivatives/calculator/`) solo soportan derivados (`Swap`, `Forward`, `NDF`, opciones). Además, `CLBond` e `InternationalBond` guardan la moneda como `str` (ej. `"usd"`, `"clp"`) y no conocen su clave de curva de crédito ni su `z_spread_bps` residual.
- **Qué falta**:
  - Un contrato o posición de valoración (o atributos opcionales en el bono / `BondPosition(bond, discount_curve_key, z_spread_bps=0.0, discount_margin_bps=0.0)`) que mapee el bono a:
    - su `Currency` (`fintoolsom.market.Currency`),
    - la clave de curva de descuento en `Market`,
    - su spread idiosincrático fijo,
    - y la conversión a moneda de reporte mediante `market.convert_value_currency` (cash FX).
  - Soporte de bonos vencidos devolviendo `0.0` (hoy `CLBond.get_duration_from_curve` y métodos de precio lanzan error en o después del vencimiento).
  - Unificar origen de descuento en `CLBond.get_present_value_zc` vs `InternationalBond.get_present_value_zc` (en `CLBond` hoy mantiene la fecha de la curva en vez de descontar al *settlement*; en escenarios envejecidos `curve.curve_date == market.t`, pero conviene explicitar la convención).
  - Vectorización en `ValuationBatch` (bonos fijos tienen flujos deterministas y pueden valorizarse en lote sobre todos los escenarios igual que las patas fijas de swaps).

### 3. Contabilidad de flujos de caja de bonos en simulaciones multi-fecha
- **Estado actual**: para evolucionar riqueza total (`MTM abierto + caja`) como en `dev_data/portfolio_valuation.ipynb`, los cupones y amortizaciones pagados entre $t_0$ y $t$ deben extraerse por fecha de pago.
- **Qué falta**:
  - Helper uniforme (compartido entre derivados y bonos) que entregue los flujos pagados `(payment_date, amount, currency)` para `CLBond` e `InternationalBond` (tanto tasa fija como flotante `OvernightLeg`/`TermRateLeg`), integrándose con la caja devengada por trayectoria.
  - Verificar la cobertura de fixings en `Simulation.get_market` para bonos flotantes (`OvernightCoupon` / `TermRateCoupon`) cuando la grilla de simulación es dispersa o cae en feriado/fin de semana.

### 4. Calibración de curvas de spread de bonos
- **Estado actual**: `HistoricalCalibrator` calibra `GaussianSpreadModel` sobre un `CurveHistory` de spreads con múltiples tenors (`covariance`/`kalman`) o una serie escalar (`ols`/`mle`).
- **Qué falta**:
  - Flujo documentado y utilitario para construir `CurveHistory` de spreads corporativos/soberanos a partir de precios/TIR históricas de bonos (reutilizando `NelsonSiegel.calibrate_many_from_bonds`) o calibrar un spread escalar paralelo (*z-spread*) cuando solo haya un bono o un índice agregado.

---

## Fase 2 — Riesgo de crédito completo (spreads positivos + default)

Solo necesaria si se busca **CVA/riesgo de crédito de bonos corporativos**, **IRC**, o escenarios de **High Yield**:

### 5. Modelos de spread estrictamente positivos y correlacionados
- **Estado actual**: `GaussianSpreadModel` puede producir spreads de crédito negativos en colas; `CIR` / `CIRPlusPlus` garantiza positividad, pero en `src/fintoolsom/simulation/simulator.py` exige ser curva principal e independiente (sin correlación con tasas ni FX).
- **Qué falta**:
  - Soportar un proceso de spread no negativo correlacionado en `_Dynamics.step` (por ejemplo, spread log-normal / exponencial OU, o `CIR` correlacionado por discretización de paso fino / esquema QE de Andersen).

### 6. Eventos de default, recuperación y migración de rating
- **Estado actual**: no existen modelos de supervivencia, intensidad de default ni recuperación.
- **Qué falta**:
  - `HazardCurve` / intensidad de default $\lambda_t$ (acoplada al spread de crédito $s_t \approx (1 - R)\lambda_t$) y tasa de recuperación `recovery_rate`.
  - Muestreo de tiempos de default $\tau$ por trayectoria (vía $\int_0^\tau \lambda_s\,ds = E \sim \text{Exp}(1)$) y lógica de salto en valoración: para $t \ge \tau$, el bono deja de pagar cupones y liquida `Recovery × Residual` en la fecha de default.
  - *(Opcional)* Matriz de transición de ratings para riesgo de migración.

---

## Checklist sugerido de implementación

1. [ ] Agregar `CreditCurveKey` (o clave genérica de curva con moneda) en `market`, `MarketHistory`, `Market.age`, `ModelSet` y `MarketSimulator`.
2. [ ] Agregar `BondPosition` (o soporte directo de `CLBond`/`InternationalBond` con `discount_key` y `z_spread_bps`) en `Calculator.valuate` y `ValuationBatch`, manejando vencimientos limpiamente (`0.0`).
3. [ ] Exponer extracción de flujos de caja realizados de bonos para trazabilidad de caja / P&L por trayectoria.
4. [ ] Agregar test de integración de portafolio mixto (swaps + forwards + bonos CLP/UF/USD) con `Market.age` y `MarketSimulator`.
5. [ ] *(Fase 2)* Spread positivo correlacionado y capa `HazardModel` + `Recovery` para riesgo de default.
