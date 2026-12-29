# Histórico para pruebas de calibración

<a id="cierres-de-bloomberg"></a>

## Datos de mercado sintéticos (`data-fake.csv`) y cierres de Bloomberg

El repositorio incluye **`dev_data/data-fake.csv`** (versionado en git), que
contiene la misma estructura y cantidad de observaciones que la descarga de
Bloomberg, pero con todas las cotizaciones OTC de Bloomberg (swaps, NDFs,
basis, forwards UF y superficie de volatilidad FX) **levemente alteradas** de
forma suave por curva para evitar redistribuir datos propietarios de Bloomberg.
**No se alteran el dólar (`USDCLP`), la UF (`uf_spot.csv`) ni el índice ICP
(`CLICP`)**, y las perturbaciones están diseñadas para mantener las
correlaciones diarias entre factores prácticamente intactas (`|Δρ| < 0.007`).

Los notebooks de `dev_data/`, `quantlib-comparison/` y el cargador
[`BloombergHistory`](bloomberg.py) leen **`dev_data/data-fake.csv` por defecto**,
por lo que pueden ejecutarse directamente sin descarga previa.

Si tienes acceso a Bloomberg y quieres usar cierres reales, descarga el
histórico por separado y guárdalo como `dev_data/data.csv` (o
`dev_data/data.parquet`; git ignora ambos archivos) y pásalo explícitamente a
`BloombergHistory("dev_data/data.csv")`. El CSV debe tener una columna `date`
en formato `AAAA-MM-DD` y una columna por ticker con el cierre diario (`PX_LAST`),
por ejemplo `USDCLP Curncy`. [Cargador de Bloomberg](bloomberg.py)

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

La serie diaria de UF spot en CLP está en [uf_spot.csv](uf_spot.csv), con niveles
del 27 de diciembre de 2021 al 26 de diciembre de 2026. [Banco Central de Chile](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_CAP_PRECIOS/UF_IVP_DIARIO)

Se usa la UF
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

Para cargar todos los cierres, usa `build_quotes()` para obtener las
cotizaciones o `build_markets()` para construir las curvas.

## xVA de 500 derivados y 10 clientes

[xva_portfolio.ipynb](xva_portfolio.ipynb) incluye los resultados de una ejecución.
Para recalcularlos, usa `data-fake.csv` (incluido en el repositorio) o reemplázalo
por tu descarga local `data.csv` junto con `uf_spot.csv`, ejecuta `uv sync --group docs` en la raíz, elige el kernel de `.venv` y ejecuta
todas las celdas. El notebook usa los últimos 504 cierres disponibles y
1.024 trayectorias bajo Q con semilla 42.

El [generador de contratos](xva_trades.py) pacta a valor par 240 forwards
USDCLP, 60 NDF UFCLP, 80 OIS ICP, 40 OIS SOFR, 40 swaps de basis USD–CLP
y 40 UF–ICP. Cada cliente tiene un conjunto de neteo con CSA y otro sin CSA,
de 25 contratos cada uno. Cinco clientes tienen curvas CDS sintéticas y cinco
usan clasificaciones de la escala S&P. La matriz de transición y las primas
que aproximan las intensidades bajo Q son ilustrativas.

La sección 4 muestra los 500 valores limpios en [tablas desplegables](xva_tables.py).
La sección 6 desglosa CVA, DVA, FVA, MVA y KVA por acuerdo, cliente y cartera.
La sección 7 compara un swap ICP de un cliente BBB con y sin CSA y mide su
aporte incremental. Los perfiles de margen inicial y capital son supuestos
del ejercicio y se pueden modificar en `costs_for`.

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

## Cargar cotizaciones por instrumento y plazo

[quote_conventions.json](quote_conventions.json) contiene 73 combinaciones de instrumento y plazo de la plantilla de mercado. Cada entrada tiene las convenciones comunes en `group_defaults` y los campos específicos de cada plazo en `by_tenor`. Usa la clave exacta del plazo, por ejemplo `12M` para SOFR y `1Y` para ICP.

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
