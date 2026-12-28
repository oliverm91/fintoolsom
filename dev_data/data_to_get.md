# Guía de Descarga de Datos de Mercado (Bloomberg)

Documentación de soporte para [`dev_data/data_to_get.csv`](data_to_get.csv): lista maestra de tickers de Bloomberg, campos (`PX_LAST` / `PX_MID`), convenciones de unidades y pasos para verificar y mapear cada familia de datos a `fintoolsom`.

---

## Cómo descargar la data desde Bloomberg

- **Excel (`BDH` / `BDP`)**:
  - Historia diaria: `=BDH(ticker, "PX_LAST", "2021-01-01", "2026-12-31", "Days=A", "Fill=P")` (para curvas/mercados es preferible `"Days=T"` sin relleno artificial y manejar feriados explícitamente).
  - Para **bid/ask** si quieres calibrar spreads de liquidez: reemplazar `"PX_LAST"` por `{"PX_BID","PX_ASK"}` o `"PX_MID"`.
  - Campos estáticos útiles vía `BDP`: `FWD_SCALE` (para puntos forward FX), `CDS_RECOVERY_RATE` / `RECOVERY_RATE` (para CDS), `CRNCY`, `SECURITY_DES`.
- **Python (`xbbg` / `blpapi`)**:
  ```python
  import pandas as pd
  from xbbg import blp

  meta = pd.read_csv("dev_data/data_to_get.csv")
  hist = blp.bdh(
      tickers=meta["bbg_ticker"].tolist(),
      flds="PX_LAST",
      start_date="2021-01-01",
      end_date="2026-12-31",
  )
  ```
- **Fuente de precios (`BGN` vs `CMPN` vs `ICAP` / `TRAD` / `CBIN`)**: la tabla usa `BGN` (Bloomberg Generic) por defecto porque tiene mayor cobertura histórica. Si tu terminal tiene habilitado `CMPN` (Composite NY), `ICAP`, `TRAD` o `BVAL`, puedes sustituir la fuente verificándola antes en `ALLQ <GO>`.

---

## 1. FX (`category = FX`)

Incluye tipos de cambio spot, fixings oficiales y la unidad de fomento (UF):

- **`USDCLP BGN Curncy` (`PX_LAST`)**: spot interbancario USD/CLP (T+2). Se carga en `Market.add_fx_rate` como `FX_Rate(CurrencyPair(USD, CLP), valor)` para valorización y calibración de `GBM` / `HestonFX` / `MertonJumpDiffusion`.
- **`CLPOB Curncy` (`PX_LAST`)**: Dólar Observado del Banco Central de Chile. Es el **fixing oficial** con que liquidan los NDFs USDCLP locales; conviene descargarlo aparte del spot interbancario para liquidación exacta de NDFs vencidos o fijados.
- **`CHUFVAL Index` (`PX_LAST`)**: valor diario de la UF en CLP publicado por el BCCh (conocido hasta el día 9 del mes siguiente tras la publicación del IPC). Se mapea a `FX_Rate(CurrencyPair(CLF, CLP), valor)` respetando `last_known_uf_date(t)` para no introducir *look-ahead bias*.
- **Unidades**: CLP por unidad base (`to_fintoolsom_scale = 1`).

---

## 2. Índices, Fixings e Inflación (`category = INDICES`)

Series diarias/mensuales requeridas para devengo histórico de patas flotantes (`OvernightInterestPriceHistory`, `OvernightRateHistory`) y calibración de `InflationModel`:

- **`CHOVICP Index`**: nivel diario del Índice de Cámara Promedio (ICP). Se carga en `OvernightInterestPriceHistory(ICP, ...)`.
- **`CHOVIBR Index` y `CHLR12M Index`** (TIB y TPM): tasas overnight de Chile en `%` (`× 0.01` para decimal). Útiles como referencia/auditoría y respaldo cuando falta algún nivel de ICP. Verificar en `SECF <GO>` si tu terminal usa `CHOVTPM Index` en lugar de `CHLR12M Index`.
- **`SOFRRATE Index`**: fixing diario de SOFR publicado por la NY Fed (`%` → `× 0.01`, convención Act/360 lineal). Se carga en `OvernightRateHistory(SOFR, ...)`.
- **`SOFRINDX Index`**: índice compuesto oficial de SOFR (opcional, útil para reconciliar capitalización de cupones).
- **`CLCPIMOM Index` / `CLCPIYOY Index`**: inflación mensual (MoM) y anual (YoY) de Chile (INE). `CLCPIMOM` explica la estacionalidad y sorpresas mensuales de `InflationModel` (`× 0.01`).

---

## 3. Cotizaciones de Derivados (`category = DERIVATIVES`)

Corresponden uno a uno con los 73 pilares definidos en [`dev_data/quote_conventions.json`](quote_conventions.json), más la curva real en UF:

1. **USD SOFR OIS (`IRS_SOFR`, 29 pilares: `1W..30Y`)**:
   - Tickers `USOSFR<plazo> BGN Curncy` (`1Z..3Z` semanas, `A..J` = `1M..10M`, `1` = `12M`, `1F` = `18M`, `2..30` = años).
   - Verificación en Bloomberg: **`ICVS 490 <GO>`** (curva USD SOFR OIS).
   - Unidad: `%` Act/360 anual → multiplicar por **`0.01`** para `IRSQuote` en `fintoolsom`.
2. **CLP Cámara / ICP OIS (`IRS_ICP`, 17 pilares: `3M..20Y`)**:
   - Tickers `CHSWP<plazo> BGN Curncy` (`C=3M, F=6M, I=9M, 1=1Y, 1F=18M, 2..20=años`).
   - Verificación en Bloomberg: **`ICVS <GO>`** → buscar curva `CLP Camara` (típicamente `S397` / `YCSW0397`).
   - Unidad: `%` Act/360 lineal (bullet hasta `1Y`, semestral desde `18M`) → multiplicar por **`0.01`**.
3. **CLF (UF) Cámara Swaps (`IRS_UF_ICP`, 9 pilares: `1Y..20Y`)**:
   - Tickers `CLFSWP<plazo> BGN Curncy`. Reemplazan el proxy de SPC UF usado actualmente en `dev_data/stochastic_check.py` para bootstrap real de la curva `CLF`.
   - Verificación en Bloomberg: **`ICVS <GO>`** → moneda `CLF` (confirmar si tu proveedor usa `CLFSWP` o `CHSWUF`).
   - Unidad: `%` → multiplicar por **`0.01`**.
4. **USDCLP Forward Points (`FWD_USDCLP`, 9 pilares: `1W..1Y`)**:
   - Tickers `CLP<plazo> BGN Curncy` (`CLP1W..CLP12M`).
   - **Importante**: descargar una vez el campo estático `FWD_SCALE` vía `BDP`. En CLP suele ser `1` (puntos directos en pesos por dólar), pero si es `100` o `10000`, hay que dividir los puntos por `FWD_SCALE` o pasarlo en `ForwardPointsQuote(points_divisor=...)`.
   - Alternativa *outright* (NDF directo): `CLN1W..CLN12M Curncy` (`ForwardPriceQuote`).
   - Verificación en Bloomberg: **`FRD <GO>`** sobre `USDCLP Curncy`.
5. **USDCLP XCCY Basis ICP vs SOFR (`XCCY_ICP_SOFR`, 18 pilares: `1M..20Y`)**:
   - Tickers tentativos `CLXOS<plazo> BGN Curncy` (spread en **bps** sobre la pata SOFR).
   - **Nota importante de verificación**: tras la transición LIBOR → SOFR, las raíces de XCCY basis en Bloomberg varían según el contribuidor (`CLXOS`, `CLCS`, `CHBS` para legacy LIBOR). Abre **`ICVS <GO>` → CLP/USD SOFR Cross Currency** o **`SECF <GO>` → Swaps → Cross Currency → CLP/USD** para copiar los tickers exactos con mayor liquidez en tu licencia.
   - Unidad: **bps** (`to_fintoolsom_scale = 1`, entra directo a `pay_leg.spread_bps`).

---

## 4. Volatilidades de Swaptions y Caps SOFR (`VOL_SWAPTION_SOFR`, `VOL_CAP_SOFR`)

Para calibración *full-market* de `HullWhite1F` y `G2PlusPlus` en USD **solo necesitas el cierre del día de calibración** (`BDP` o un corte de `BDH`), aunque bajar historia diaria permite analizar estabilidad de parámetros y backtesting de XVA.

- **Matriz ATM Normal (Bachelier, en bps)**:
  - Patrón `USSN<expiry><tenor> BGN Curncy`, donde:
    - `<expiry>` usa 2 caracteres: `0C=3M`, `0F=6M`, `01=1Y`, `02=2Y`, `03=3Y`, `04=4Y`, `05=5Y`, `10=10Y`.
    - `<tenor>` usa dígitos: `1=1Y`, `2=2Y`, `3=3Y`, `5=5Y`, `10=10Y`.
    - Ejemplo: `USSN025 BGN Curncy` = swaption ATM `2Y × 5Y`.
  - Desde la transición de 2023 Bloomberg migró los tickers `USSN` a subyacente **SOFR**; de todas formas, verifica en **`DES <GO>`** o **`VCUB <GO>`** que el índice subyacente sea `SOFR` y la convención sea **Normal (Bachelier) en bps**.
  - Unidad: **bps normales** → multiplicar por **`0.0001`** (`SwaptionVolQuote.from_bps(...)` ya acepta bps directos).
- **Smile / Cubo completo (OTM ±25, ±50, ±100, ±200 bps para calibrar `SABRModel` / `SwaptionVolCube`)**:
  - En Bloomberg el cubo completo de strikes se obtiene más fácilmente desde **`VCUB <GO>`** → seleccionar `USD` / `SOFR` / `Normal Vol` → pestaña *Smile / Cube* → `Export to Excel` (o vía `BQL` / `FLDS` buscando `SWAPT_VOL_CUBE`).
  - Los tickers individuales de *strike spread* siguen el patrón broker-específico visible al hacer click derecho → *Copy Ticker* sobre cualquier celda OTM en `VCUB <GO>` (por ejemplo `USSN015 +50` / contribuidor `ICAP` o `TRAD`).
- **Caps / Floors SOFR (`VOL_CAP_SOFR`)**:
  - Tickers `USCFN1..USCFN10 BGN Curncy` (volatilidad flat normal ATM en bps; verificar en **`VCUB <GO>` → Cap/Floor**). Se pasan a `strip_caplet_vols(...)` para construir `CapFloorVolSurface`.

---

## 5. Superficie de Volatilidad FX USDCLP (`category = VOL_FX`)

Permite reemplazar la superficie sintética de USDCLP en `Market.volatility_surfaces` y calibrar `GBM` (ajustado por tasas), `HestonFX` y `MertonJumpDiffusion`:

- **Tickers por plazo (`1M, 3M, 6M, 1Y, 2Y, 3Y, 5Y`)**:
  - `USDCLPV<plazo> BGN Curncy`: volatilidad **ATM** (delta-neutral straddle).
  - `USDCLP25R<plazo> BGN Curncy`: **25-Delta Risk Reversal** ($\sigma_{25C} - \sigma_{25P}$, usualmente positivo en EM por sesgo alcista del USD).
  - `USDCLP25B<plazo> BGN Curncy`: **25-Delta Butterfly** ($\tfrac{1}{2}(\sigma_{25C} + \sigma_{25P}) - \sigma_{\text{ATM}}$).
  - *(Opcional para alas más precisas en Heston/SVI)*: agregar 10-Delta con `USDCLP10R<plazo>` y `USDCLP10B<plazo>`.
- **Conversión a pilares `[25, "atm", 75]` de `VolatilitySurface`**:
  $$\sigma_{25P} = \sigma_{\text{ATM}} + \text{BF}_{25} - \tfrac{1}{2}\text{RR}_{25}, \qquad \sigma_{25C} \approx \sigma_{75P} = \sigma_{\text{ATM}} + \text{BF}_{25} + \tfrac{1}{2}\text{RR}_{25}$$
- **Verificación en Bloomberg**: **`OVML <GO>`** (pestaña *Vol Surface*) sobre `USDCLP`.
- **Unidad**: `%` → multiplicar por **`0.01`**.

---

## 6. CDS (`category = CDS`) y cómo buscar cualquier emisor

Permite construir curvas de probabilidad de default bajo medida de mercado $Q$ (`fintoolsom.credit.build_survival_curve` + `CDSQuote`) para CVA/DVA y bonos riesgosos:

- **Tickers incluidos en el CSV**:
  - **Soberano Chile (curva completa `1Y, 3Y, 5Y, 7Y, 10Y`)**: `CHILE CDS USD SR <plazo> D14 Corp` (también disponibles con tickers cortos `CCHIL1U1`, `CCHIL1U3`, `CCHIL1U5`, `CCHIL1U7`, `CCHIL1U0 CBIN Curncy`).
  - **Soberano EE. UU. (`5Y`)**: `USGB CDS EUR SR 5Y D14 Corp` (el CDS soberano de EE. UU. cotiza líquido en EUR por riesgo *quanto*).
  - **Corporativo chileno benchmark (`5Y`)**: `CDEL CDS USD SR 5Y D14 Corp` (Codelco).
  - **Índices líquidos de crédito (`5Y`)**: `CDX IG CDSI GEN 5Y Corp`, `CDX HY CDSI GEN 5Y Corp`, `CDX EM CDSI GEN 5Y Corp` (útiles como proxies de spread por rating/región cuando una contraparte local no tiene CDS propio).
- **Campos**:
  - `PX_LAST` (par spread en **bps** → multiplicar por **`0.0001`** para `CDSQuote`).
  - Campo estático vía `BDP`: `CDS_RECOVERY_RATE` (típicamente `40%` en senior corporativo/IG y `25%` en soberanos EM; verificar en `CDSW <GO>`).
- **Cómo buscar cualquier CDS nuevo en Bloomberg**:
  1. **`CDSD <GO>`** (CDS Discovery): filtra por país (`Chile`), sector (`Banks`, `Energy`, etc.), moneda (`USD`), prelación (`Senior Unsecured`) y plazo (`5Y`). Ahí aparecen los tickers exactos de bancos/corporativos locales que tengan cotización (`CBIN`, `CMA`, `BVAL`).
  2. **`WCDS <GO>`** (World Sovereign CDS): tabla global de todos los CDS soberanos con tickers directos.
  3. **`CG <GO>`** sobre un emisor (ej. escribe el ticker del emisor + `<CORP> CG <GO>`): muestra la curva completa de CDS del emisor (`6M, 1Y, 2Y, 3Y, 4Y, 5Y, 7Y, 10Y`) y sus spreads par.
  4. **`SECF <GO>` → Fixed Income → CDS**: buscador general por nombre del emisor (`Banco de Chile`, `Santander Chile`, `Enel Americas`, etc.).
  5. **`CDSW <GO>`**: calculadora de CDS de Bloomberg; muestra la tasa de recuperación estándar (`RR`), convención ISDA (`D14` = 2014 definitions, `CR14` / `XR14`), cupón corriente (`100 bps` IG / `500 bps` HY) y el *upfront* equivalente para validar `fintoolsom.credit.CDS.valuate`.
  6. **Si la contraparte NO tiene CDS líquido** (caso habitual en clientes corporativos locales en Chile): usa `TransitionMatrix` (rating S&P/Moody's/Fitch) o `proxy_curve` combinando `CHILE CDS` + spread sectorial / `CDX EM` + `survival_curve_from_z_spread` con ajuste de liquidez (`liquidity_bps`).
