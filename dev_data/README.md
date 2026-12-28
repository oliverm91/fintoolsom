# Histórico para pruebas de calibración

## Cierres de Bloomberg

Descarga el histórico de Bloomberg por separado y guarda el archivo como
`dev_data/data.csv` antes de ejecutar el notebook o la prueba de calibración.
El CSV debe tener una columna `date` en formato `AAAA-MM-DD` y una columna por
ticker con el cierre diario, por ejemplo `USDCLP Curncy`. Puedes guardar los
mismos datos como `dev_data/data.parquet` para análisis por separado. Git ignora
ambos archivos. Consulta la [guía de descarga](data_to_get.md) y los
[tickers que espera el cargador](bloomberg.py).

La descarga usada en el ejemplo abarcó del 2 de enero de 2020 al 28 de diciembre
de 2026. Incluyó 1.166 cierres
aptos para el bootstrap conjunto, del 17 de febrero de 2022 al 24 de diciembre
de 2026. La fecha de valoración exige cotizaciones de las cuatro curvas,
fixings ICP y SOFR del día y UF spot. El 28 de diciembre carece de ambos
fixings y del nivel UF spot en los archivos disponibles. Las celdas vacías
de los demás pilares se omiten al construir las curvas de cada día.

| Descarga | Uso |
|---|---|
| `USDCLP`, `CLICP`, `SOFRRATE` | Spot USDCLP, nivel ICP y fixing SOFR. |
| `CHSWP*`, `USOSFR*`, `CHSWC*` | Swaps ICP, SOFR y UF–ICP. Las tasas porcentuales se convierten a decimales. |
| `CHN*`, `CPXOSS*` | Puntos NDF USDCLP en CLP por USD, hasta 12M. Los spreads `CPXOSS` se aplican en puntos base a la pata SOFR. El tramo largo se calibra con basis desde 18M. |
| `CFNP1` a `CFNP24` | UF forward en CLP por UF, con vencimientos ligados a las fechas de reajuste. |
| `USDCLPV*`, `USDCLP25R*`, `USDCLP25B*` | Volatilidades USDCLP ATM, *risk reversal* y *butterfly* de 25 delta. El pilar 3Y usa su ATM con sonrisa plana. |

Se aplican las convenciones locales de [quote_conventions.json](quote_conventions.json)
y del [ejemplo UF](../tests/integration/test_clf_curve_build.py). Para los NDF
`CHN` se aplica un divisor de 1 y se conserva el signo de la descarga.
[El Banco Central identifica la familia CHN como puntos NDF USDCLP.](https://repositoriodigital.bcentral.cl/xmlui/bitstream/handle/20.500.12580/3883/BCCh-sbc-v16-p283_368.pdf?isAllowed=y&sequence=1#page=79)

La UF spot y su histórico diario provienen de `observations.csv`. Se usa la UF
publicada hasta el próximo día 9 y se estima cualquier tramo faltante dentro de
ese período a partir de su variación observada. Los cubos de swaptions ICP y SOFR
y la superficie de caps/floors SOFR siguen siendo sintéticos. Para CVA/DVA se
conservan las curvas de default derivadas de la matriz ilustrativa de transición.

```python
from datetime import date
from dev_data.bloomberg import BloombergHistory
from dev_data.build_markets import build_markets

bloomberg = BloombergHistory()
close = date(2026, 12, 24)
quotes = bloomberg.quotes(close)
market = build_markets(bloomberg=bloomberg, dates=(close,))[close]
```

## Histórico de referencia

`quotes.zip` contiene 1.244 cierres hábiles de Chile entre el 27 de diciembre de 2021 y el 24 de diciembre de 2026. Cada archivo `AAAA-MM-DD.json` tiene las 73 cotizaciones y las convenciones de [la plantilla](../market_checks/quotes.json). Para cargar todo el histórico en orden cronológico desde la raíz del repositorio, usa [build_quotes](build_quotes.py).

```python
from datetime import date
from dev_data.build_quotes import build_quotes

history = build_quotes()
quotes = history[date(2024, 7, 8)]
```

[build_markets](build_markets.py) carga el histórico una vez con `build_quotes()` y ejecuta `build_curves()` por fecha para construir las curvas ICP, SOFR y USD bajo ICP. Cada mercado incluye los niveles ICP hasta su fecha, el fixing SOFR usado y las paridades USDCLP y UFCLP del día.

```python
from datetime import date
from dev_data.build_markets import build_markets

markets = build_markets()
market = markets[date(2024, 7, 8)]
```

`observations.csv` cubre los 1.826 días corridos del 27 de diciembre de 2021 al 26 de diciembre de 2026. Las filas con `usdclp` tienen JSON. Las tasas se expresan en decimales y las celdas vacías indican datos ausentes. Las fechas corresponden a la vigencia de las observaciones. Para un backtest con información disponible en tiempo real se requieren además las fechas de publicación.

## Valorización de cartera y paso del tiempo

[portfolio_valuation.ipynb](portfolio_valuation.ipynb) carga el histórico de Bloomberg
y usa los dos cierres de la cartera para construir las curvas ICP, SOFR, USD bajo ICP y UF
bajo ICP. Desde la raíz, ejecuta `uv sync --group docs` para instalar el
proyecto con `ipykernel` e `ipywidgets`. Abre el notebook en JupyterLab o
VS Code, elige el kernel de `.venv` y ejecuta **Run All**.

Los seis [paneles interactivos](portfolio_widgets.py) funcionan con el kernel
activo. Puedes explorar las series históricas, filtrar las posiciones y
revalorizar la cartera al mover ICP, SOFR, basis USD, inflación o USDCLP.
Los dos paneles de Monte Carlo permiten seleccionar fecha, trayectoria y
banda de percentiles para comparar calibraciones y examinar la cartera con
y sin caja. El panel de crédito recalcula CVA y DVA al cambiar ratings o
recuperaciones. Estos últimos tres paneles reutilizan las simulaciones.
Cada panel es independiente y **Reset** restaura sus valores iniciales.

[portfolio.csv](portfolio.csv) guarda 380 contratos sintéticos pactados a
valor par al 13 de noviembre de 2026 con las curvas originales.
El notebook conserva esos términos y recalcula el MTM de entrada con Bloomberg. La cartera incluye 30 swaps ICP, 10 SOFR,
5 de basis USD–CLP, 5 a tasa fija en ambas monedas, 5 UF–ICP, 300 forwards
USDCLP y 25 NDF UFCLP. Los vencimientos se miden al 24 de diciembre de 2026.
Las tasas y spreads se expresan en decimales anuales. El nocional de la
primera pata está en la unidad indicada en `unit`.

El notebook proyecta variables de mercado por devengo forward (`Market.age`,
tasas a 3Y en 1–5 años para ICP, SOFR y UF, y USDCLP mensual a 5 años),
valoriza en CLP al cierre del 24 de diciembre, calcula el efecto del devengo
hasta el 15 de enero de 2027, grafica la evolución determinista del MTM hasta
el último vencimiento de la cartera (tanto con caja devengada a la curva
forward TPM/ICP como solo flujos abiertos con saltos de cupones y
vencimientos), muestra la evolución individual de un swap con MTM positivo
hasta su vencimiento, define el `ModelSet` estocástico para las curvas
principales, derivadas y paridades, adjunta cubos SABR de swaptions SOFR e ICP y
una superficie de caps/floors SOFR [sintéticos](synthetic_vols.py) y una
superficie FX de Bloomberg, ejecuta la calibración a opciones (volatilidades
piecewise-constant para SOFR e ICP y volatilidad FX USDCLP ajustada por tasas
estocásticas) junto
con el benchmark **híbrido** (`HybridCalibrator`), simula Monte Carlo bajo $Q$
para comparar media, P5 y P95 contra mercado y contrasta directamente la
dispersión Monte Carlo entre calibración full-market e híbrida, además de
evaluar la valorización de la cartera (total con caja y abierta con saltos),
del swap individual, los perfiles EE, EPE, NEE y ENE (definiciones Basilea III
/ Gregory) de un swap ICP-fijo con MTM positivo hasta vencimiento y su CVA/DVA
(unilateral y bilateral) con RR = 40 % y curvas de default derivadas de la
matriz ilustrativa de transición (propio `AA-`, contraparte `BB`).
Las secciones 9 y 10 usan [el motor de cartera y riesgo](../src/fintoolsom/portfolio/README.md).
Para mantener acotada la memoria, el ejemplo conserva dos operaciones por
separado y agrega las otras 378 al valorizar. El cálculo de CVA/DVA es para
un único swap ICP. Combina exposiciones Q con probabilidades P de manera
explícita mediante `allow_mixed=True`.
El tramo corto de UF combina el calendario de niveles publicados con los forwards
de la descarga. Los valores abiertos excluyen flujos ya pagados.

## Prueba de calibración y simulación

Desde la raíz, `python -m dev_data.stochastic_check` calibra G2++ para ICP,
Hull-White para SOFR, factores gaussianos para el basis USD y la compensación
de inflación, y GBM para USDCLP. Estima correlaciones en fechas comunes y
simula 1.000 trayectorias a 12 meses con semilla 42. Imprime parámetros,
límites alcanzados y las paridades de la primera trayectoria. La función
`run()` devuelve todas las trayectorias.

Las curvas históricas de UF se obtienen con el mismo bootstrap del notebook.
La dispersión del IPC mensual desestacionalizado aproxima la volatilidad de
las sorpresas de inflación.

## Origen de los datos de referencia

| Columnas del CSV | Fuente y uso |
|---|---|
| `usdclp`, `uf` | CLP por USD y CLP por UF. Se usó el dólar observado como aproximación al spot. [Dólar observado](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TIPO_CAMBIO/MN_TIPO_CAMBIO4/DOLAR_OBS_ADO) · [UF](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_CAP_PRECIOS/UF_IVP_DIARIO) |
| `tpm`, `tib` | Política monetaria e interbancaria promedio a un día. [Banco Central de Chile](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_TASA_INTERES_09/EM_OMA_30) |
| `icp_proxy` | Índice reconstruido en base 100.000. Capitaliza la TIB del hábil anterior por días corridos sobre 360. En las 293 fechas con TIB ausente se utilizó la TPM para ese devengo. |
| `spc_clp_*`, `spc_uf_*` | Swaps promedio cámara en pesos y UF. Las tasas en UF quedan como referencia adicional. La serie UF 20Y tiene un dato ausente el 03-08-2026 y un cero de origen el 21-10-2026. [Banco Central de Chile](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_TASA_INTERES_09/TI__TPM4) |
| `sofr`, `dgs*` | SOFR efectiva y tasas del Tesoro de EE. UU. a plazos constantes. El sufijo `mo` indica meses y los demás plazos están en años. [SOFR](https://fred.stlouisfed.org/series/SOFR) · [Treasuries](https://fred.stlouisfed.org/series/DGS2) |
| `sofr_input_date`, `ust_input_date` | Fecha de la fila usada para cada cierre. Se tomó la última disponible hasta ese día en 43 cierres para SOFR y 44 para Treasuries. |

## Construcción de las cotizaciones de referencia

| Grupo del JSON | Construcción |
|---|---|
| CLP Fix-ICP | 2Y, 3Y, 4Y, 5Y y 10Y provienen de los SPC en pesos. Se multiplicaron por 360/365 para adaptar la base publicada a Act/360. Los otros 12 plazos son sintéticos, interpolados con PCHIP a partir de la TPM y los SPC, con variación persistente en 1Y y 20Y. |
| USD Fix-SOFR | Los 29 swaps son sintéticos. La SOFR efectiva ancla el tramo corto. La forma sigue los Treasuries con un diferencial por plazo y un factor común de reversión a la media. |
| USDCLP Forward Points | Los 9 valores son puntos en CLP por USD calculados por paridad con las curvas ICP y USD bajo ICP. Esta última parte de SOFR y añade un basis de dos factores. El factor corto incorpora innovaciones del dólar observado. |
| USDCLP XCCY Basis ICP/SOFR | Los 18 spreads de la pata pagadora se calcularon a la par con las curvas anteriores y se expresan en puntos base. |

Los factores sintéticos usan la semilla 20261227. El constructor emite `RedundantQuoteWarning` por cinco XCCY de hasta 1Y cuyos pilares ya cubren los forwards. `build_markets()` filtra ese aviso para evitar 1.244 repeticiones. Se verificó el valor presente de los 73 instrumentos de cada cierre, incluidos esos cinco.

## Cargar cotizaciones por instrumento y plazo

[quote_conventions.json](quote_conventions.json) contiene las 73 combinaciones de instrumento y plazo del histórico. Cada entrada tiene las convenciones comunes en `group_defaults` y los campos específicos de cada plazo en `by_tenor`. Usa la clave exacta del plazo, por ejemplo `12M` para SOFR y `1Y` para ICP.

| Instrumento | Plazos | Campo del valor (`value_path`) | Unidad de entrada (`value_unit`) |
|---|---:|---|---|
| `IRS_SOFR` | 29 | `fixed_leg.rate` | Tasa decimal Act/360, p. ej. 0.045 para 4,5 % |
| `FWD_USDCLP` | 9 | `value` | Puntos que se suman al spot, en CLP por USD |
| `XCCY_ICP_SOFR` | 18 | `pay_leg.spread_bps` | Puntos base sobre SOFR, p. ej. 9.5 para 9,5 pb |
| `IRS_ICP` | 17 | `fixed_leg.rate` | Tasa decimal Act/360 |

Para ICP y XCCY la frecuencia y el colateral cambian en 18M. Los XCCY hasta 1Y omiten `collateral_index`, que el cargador interpreta como `None`. Para construir los instrumentos FX y XCCY se necesita el spot USDCLP de la fecha en `Market`.

Ejemplo con cuatro valores ilustrativos de un mismo cierre. El cargador combina los campos de las patas de cada plazo con los del grupo.

```python
import json
from copy import deepcopy
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from market_checks.build_quotes import build_quotes

conventions = json.loads(Path("dev_data/quote_conventions.json").read_text())
levels = [
    ("IRS_SOFR", "12M", 0.045),
    ("FWD_USDCLP", "3M", 2.35),
    ("XCCY_ICP_SOFR", "5Y", 9.5),
    ("IRS_ICP", "2Y", 0.0512),
]
groups = {}
for instrument, tenor, value in levels:
    spec = conventions[instrument]
    group = groups.setdefault(instrument, {**spec["group_defaults"], "quotes": []})
    quote = deepcopy(spec["by_tenor"][tenor])
    target = quote
    for key in spec["value_path"][:-1]:
        target = target[key]
    target[spec["value_path"][-1]] = value
    group["quotes"].append(quote)

with TemporaryDirectory() as tmp:
    path = Path(tmp) / "quotes.json"
    path.write_text(json.dumps(list(groups.values())))
    quotes = build_quotes(date(2024, 7, 8), path)
```

## Cargar un cierre desde la raíz del repositorio

```python
import csv
from datetime import date
from tempfile import TemporaryDirectory
from zipfile import ZipFile

from market_checks.build_quotes import ICP, SOFR, build_quotes
from fintoolsom.curve_builder import build_curves
from fintoolsom.market import (
    Currency, CurrencyPair, FX_Rate, Market, OvernightInterestPriceHistory, OvernightRateHistory,
)
from fintoolsom.rates import Rate, SOFR_CONVENTION

with open("dev_data/observations.csv", encoding="utf-8") as source:
    rows = {date.fromisoformat(r["date"]): r for r in csv.DictReader(source)}

t = date(2024, 7, 8)
with ZipFile("dev_data/quotes.zip") as archive, TemporaryDirectory() as tmp:
    quotes = build_quotes(t, archive.extract(f"{t}.json", tmp))

row = rows[t]
sofr_date = date.fromisoformat(row["sofr_input_date"])
sofr = Rate(SOFR_CONVENTION, float(rows[sofr_date]["sofr"]))
levels = {d: float(r["icp_proxy"]) for d, r in rows.items() if d <= t and r["icp_proxy"]}
market = Market(t, risk_free_index=ICP)
market.add_index(OvernightInterestPriceHistory(ICP, levels))
market.add_index(OvernightRateHistory(SOFR, {t: sofr}))
market.add_fx_rate(t, FX_Rate(CurrencyPair(Currency.USD, Currency.CLP), float(row["usdclp"])))
market.add_fx_rate(t, FX_Rate(CurrencyPair(Currency.CLF, Currency.CLP), float(row["uf"])))
build_curves(quotes, market)
```
