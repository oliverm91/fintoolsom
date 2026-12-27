# Histórico para pruebas de calibración

`quotes.zip` contiene 1.244 cierres hábiles de Chile entre el 27 de diciembre de 2021 y el 24 de diciembre de 2026. Cada archivo `AAAA-MM-DD.json` tiene las 73 cotizaciones y las convenciones de [la plantilla](../market_checks/quotes.json). La fecha del nombre se pasa a `build_quotes`.

`observations.csv` cubre los 1.826 días corridos del 27 de diciembre de 2021 al 26 de diciembre de 2026. Las filas con `usdclp` tienen JSON. Las tasas se expresan en decimales y las celdas vacías indican datos ausentes. Las fechas corresponden a la vigencia de las observaciones. Para un backtest con información disponible en tiempo real se requieren además las fechas de publicación.

## Origen de los datos

| Columnas del CSV | Fuente y uso |
|---|---|
| `usdclp`, `uf` | CLP por USD y CLP por UF. Se usó el dólar observado como aproximación al spot. [Dólar observado](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TIPO_CAMBIO/MN_TIPO_CAMBIO4/DOLAR_OBS_ADO) · [UF](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_CAP_PRECIOS/UF_IVP_DIARIO) |
| `tpm`, `tib` | Política monetaria e interbancaria promedio a un día. [Banco Central de Chile](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_TASA_INTERES_09/EM_OMA_30) |
| `icp_proxy` | Índice reconstruido en base 100.000. Capitaliza la TIB del hábil anterior por días corridos sobre 360. En las 293 fechas con TIB ausente se utilizó la TPM para ese devengo. |
| `spc_clp_*`, `spc_uf_*` | Swaps promedio cámara en pesos y UF. Las tasas en UF quedan como referencia adicional. La serie UF 20Y tiene un dato ausente el 03-08-2026 y un cero de origen el 21-10-2026. [Banco Central de Chile](https://si3.bcentral.cl/Siete/ES/Siete/Cuadro/CAP_TASA_INTERES/MN_TASA_INTERES_09/TI__TPM4) |
| `sofr`, `dgs*` | SOFR efectiva y tasas del Tesoro de EE. UU. a plazos constantes. El sufijo `mo` indica meses y los demás plazos están en años. [SOFR](https://fred.stlouisfed.org/series/SOFR) · [Treasuries](https://fred.stlouisfed.org/series/DGS2) |
| `sofr_input_date`, `ust_input_date` | Fecha de la fila usada para cada cierre. Se tomó la última disponible hasta ese día en 43 cierres para SOFR y 44 para Treasuries. |

## Qué reemplazar al conseguir cotizaciones reales

| Grupo del JSON | Construcción |
|---|---|
| CLP Fix-ICP | 2Y, 3Y, 4Y, 5Y y 10Y provienen de los SPC en pesos. Se multiplicaron por 360/365 para adaptar la base publicada a Act/360. Los otros 12 plazos son sintéticos, interpolados con PCHIP a partir de la TPM y los SPC, con variación persistente en 1Y y 20Y. |
| USD Fix-SOFR | Los 29 swaps son sintéticos. La SOFR efectiva ancla el tramo corto. La forma sigue los Treasuries con un diferencial por plazo y un factor común de reversión a la media. |
| USDCLP Forward Points | Los 9 valores son puntos en CLP por USD calculados por paridad con las curvas ICP y USD bajo ICP. Esta última parte de SOFR y añade un basis de dos factores. El factor corto incorpora innovaciones del dólar observado. |
| USDCLP XCCY Basis ICP/SOFR | Los 18 spreads de la pata pagadora se calcularon a la par con las curvas anteriores y se expresan en puntos base. |

Los factores sintéticos usan la semilla 20261227. El constructor emite `RedundantQuoteWarning` por cinco XCCY de hasta 1Y cuyos pilares ya cubren los forwards. Se verificó el valor presente de los 73 instrumentos de cada cierre, incluidos esos cinco.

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
