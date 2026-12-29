"""In-memory ORE (Open Source Risk Engine) comparison helpers for notebook 07.

Runs ORE 1.8+ analytics (NPV, SENSITIVITY, EXPOSURE, XVA) completely in memory
using ``ORE.InputParameters`` and ``ORE.OREApp``, with helpers to align market
conventions (continuous Act/365 zero curves, FX cash spot, hazard curves, and
bilateral vs. CCP netting sets) with ``fintoolsom``.
"""

from __future__ import annotations

from datetime import date

import ORE
import pandas as pd


def report_to_df(report) -> pd.DataFrame:
    """Convert an ORE in-memory report object into a pandas DataFrame."""
    data = {}
    n_rows = report.rows()
    for col in range(report.columns()):
        hdr = report.header(col)
        ctype = report.columnType(col)
        if ctype == 2:  # string
            vals = list(report.dataAsString(col))
        elif ctype == 1:  # double
            vals = list(report.dataAsReal(col))
        elif ctype == 0:  # size
            vals = list(report.dataAsSize(col))
        elif ctype == 3:  # date
            vals = [str(report.dataAsDate(col)[i]) for i in range(n_rows)]
        else:
            vals = [None] * n_rows
        data[hdr] = vals
    return pd.DataFrame(data)


def _ore_date(d: date) -> str:
    return d.strftime("%Y-%m-%d")


def _ore_mkt_date(d: date) -> str:
    return d.strftime("%Y%m%d")


def _base_conventions_xml() -> str:
    return """<Conventions>
  <Zero>
    <Id>ZERO-CONT-A365</Id>
    <TenorBased>true</TenorBased>
    <DayCounter>A365</DayCounter>
    <Compounding>Continuous</Compounding>
    <CompoundingFrequency>Annual</CompoundingFrequency>
    <TenorCalendar>NullCalendar</TenorCalendar>
    <SpotLag>0</SpotLag>
    <SpotCalendar>NullCalendar</SpotCalendar>
    <RollConvention>Unadjusted</RollConvention>
    <EOM>false</EOM>
  </Zero>
  <FX>
    <Id>FX-USDCLP-T0</Id>
    <AdvanceDays>0</AdvanceDays>
    <SourceCurrency>USD</SourceCurrency>
    <TargetCurrency>CLP</TargetCurrency>
    <PointsFactor>1.0</PointsFactor>
    <AdvanceCalendar>NullCalendar</AdvanceCalendar>
    <SpotRelative>false</SpotRelative>
  </FX>
  <CDS>
    <Id>CDS-STD</Id>
    <SettlementDays>0</SettlementDays>
    <Calendar>NullCalendar</Calendar>
    <Frequency>Quarterly</Frequency>
    <PaymentConvention>Following</PaymentConvention>
    <Rule>TwentiethIMM</Rule>
    <DayCounter>A365</DayCounter>
    <SettlesAccrual>true</SettlesAccrual>
    <PaysAtDefaultTime>true</PaysAtDefaultTime>
  </CDS>
  <OIS>
    <Id>USD-OIS</Id>
    <SpotLag>0</SpotLag>
    <Index>USD-SOFR</Index>
    <FixedDayCounter>A360</FixedDayCounter>
    <PaymentLag>0</PaymentLag>
    <EOM>false</EOM>
    <FixedFrequency>Annual</FixedFrequency>
    <FixedConvention>MF</FixedConvention>
    <FixedPaymentConvention>MF</FixedPaymentConvention>
    <Rule>Backward</Rule>
  </OIS>
  <OIS>
    <Id>CLP-OIS</Id>
    <SpotLag>0</SpotLag>
    <Index>CLP-CAMARA</Index>
    <FixedDayCounter>A360</FixedDayCounter>
    <PaymentLag>0</PaymentLag>
    <EOM>false</EOM>
    <FixedFrequency>Semiannual</FixedFrequency>
    <FixedConvention>MF</FixedConvention>
    <FixedPaymentConvention>MF</FixedPaymentConvention>
    <Rule>Backward</Rule>
  </OIS>
  <SwapIndex><Id>USD-CMS-1Y</Id><Conventions>USD-OIS</Conventions></SwapIndex>
  <SwapIndex><Id>CLP-CMS-1Y</Id><Conventions>CLP-OIS</Conventions></SwapIndex>
</Conventions>"""


def _default_curve_xml(cid: str) -> str:
    return f"""    <DefaultCurve>
      <CurveId>{cid}</CurveId>
      <CurveDescription>{cid}</CurveDescription>
      <Currency>USD</Currency>
      <Configurations>
        <Configuration priority="0">
          <Type>HazardRate</Type>
          <DayCounter>A365</DayCounter>
          <Conventions>CDS-STD</Conventions>
          <RecoveryRate>RECOVERY_RATE/RATE/{cid}/SR/USD</RecoveryRate>
          <Quotes>
            <Quote>HAZARD_RATE/RATE/{cid}/SR/USD/1Y</Quote>
            <Quote>HAZARD_RATE/RATE/{cid}/SR/USD/5Y</Quote>
          </Quotes>
          <Extrapolation>true</Extrapolation>
        </Configuration>
      </Configurations>
    </DefaultCurve>"""


def _build_market_xml(
    as_of: date,
    r_clp: float,
    r_usd: float,
    fx_cash_usdclp: float,
    fx_vol: float,
    credit_curves: dict[str, tuple[float, float]],
) -> tuple[list[str], str, str]:
    d_str = _ore_mkt_date(as_of)
    tenors = ("6M", "1Y", "2Y", "5Y", "10Y")
    market_data = []
    for ten in tenors:
        market_data.append(f"{d_str} ZERO/RATE/USD/USD-SOFR/A365/{ten} {r_usd:.10f}")
        market_data.append(f"{d_str} ZERO/RATE/CLP/CLP-CAMARA/A365/{ten} {r_clp:.10f}")
    market_data.append(f"{d_str} FX/RATE/USD/CLP {fx_cash_usdclp:.10f}")
    market_data.append(f"{d_str} FX_OPTION/RATE_LNVOL/USD/CLP/1Y/ATM {fx_vol:.10f}")
    market_data.append(f"{d_str} SWAPTION/RATE_NVOL/USD/1Y/1Y/ATM 0.006")
    market_data.append(f"{d_str} SWAPTION/RATE_NVOL/CLP/1Y/1Y/ATM 0.008")
    for cid, (hz, rec) in credit_curves.items():
        market_data.append(f"{d_str} HAZARD_RATE/RATE/{cid}/SR/USD/1Y {hz:.10f}")
        market_data.append(f"{d_str} HAZARD_RATE/RATE/{cid}/SR/USD/5Y {hz:.10f}")
        market_data.append(f"{d_str} RECOVERY_RATE/RATE/{cid}/SR/USD {rec:.10f}")

    def_tm = "\n".join(
        f'    <DefaultCurve name="{cid}">Default/USD/{cid}</DefaultCurve>'
        for cid in credit_curves
    )
    todays_market = f"""<TodaysMarket>
  <Configuration id="default">
    <DiscountingCurvesId>default</DiscountingCurvesId>
    <IndexForwardingCurvesId>default</IndexForwardingCurvesId>
    <SwapIndexCurvesId>default</SwapIndexCurvesId>
    <SwaptionVolatilitiesId>default</SwaptionVolatilitiesId>
    <FxSpotsId>default</FxSpotsId>
    <FxVolatilitiesId>default</FxVolatilitiesId>
    <DefaultCurvesId>default</DefaultCurvesId>
  </Configuration>
  <DiscountingCurves id="default">
    <DiscountingCurve currency="USD">Yield/USD/USD-SOFR</DiscountingCurve>
    <DiscountingCurve currency="CLP">Yield/CLP/CLP-CAMARA</DiscountingCurve>
  </DiscountingCurves>
  <IndexForwardingCurves id="default">
    <Index name="USD-SOFR">Yield/USD/USD-SOFR</Index>
    <Index name="CLP-CAMARA">Yield/CLP/CLP-CAMARA</Index>
  </IndexForwardingCurves>
  <SwapIndexCurves id="default">
    <SwapIndex name="USD-CMS-1Y"><Discounting>USD-SOFR</Discounting></SwapIndex>
    <SwapIndex name="CLP-CMS-1Y"><Discounting>CLP-CAMARA</Discounting></SwapIndex>
  </SwapIndexCurves>
  <SwaptionVolatilities id="default">
    <SwaptionVolatility currency="USD">SwaptionVolatility/USD/USD_SW_V</SwaptionVolatility>
    <SwaptionVolatility currency="CLP">SwaptionVolatility/CLP/CLP_SW_V</SwaptionVolatility>
  </SwaptionVolatilities>
  <FxSpots id="default">
    <FxSpot pair="USDCLP">FX/USD/CLP</FxSpot>
  </FxSpots>
  <FxVolatilities id="default">
    <FxVolatility pair="USDCLP">FXVolatility/USD/CLP/USDCLP_V</FxVolatility>
  </FxVolatilities>
  <DefaultCurves id="default">
{def_tm}
  </DefaultCurves>
</TodaysMarket>"""

    usd_quotes = "\n".join(
        f"          <Quote>ZERO/RATE/USD/USD-SOFR/A365/{t}</Quote>" for t in tenors
    )
    clp_quotes = "\n".join(
        f"          <Quote>ZERO/RATE/CLP/CLP-CAMARA/A365/{t}</Quote>" for t in tenors
    )
    def_cfgs = "\n".join(_default_curve_xml(cid) for cid in credit_curves)
    curve_config = f"""<CurveConfiguration>
  <YieldCurves>
    <YieldCurve>
      <CurveId>USD-SOFR</CurveId>
      <CurveDescription>USD SOFR</CurveDescription>
      <Currency>USD</Currency>
      <DiscountCurve/>
      <Segments>
        <Direct>
          <Type>Zero</Type>
          <Quotes>
{usd_quotes}
          </Quotes>
          <Conventions>ZERO-CONT-A365</Conventions>
        </Direct>
      </Segments>
      <InterpolationVariable>Discount</InterpolationVariable>
      <InterpolationMethod>LogLinear</InterpolationMethod>
      <YieldCurveDayCounter>A365</YieldCurveDayCounter>
    </YieldCurve>
    <YieldCurve>
      <CurveId>CLP-CAMARA</CurveId>
      <CurveDescription>CLP ICP</CurveDescription>
      <Currency>CLP</Currency>
      <DiscountCurve/>
      <Segments>
        <Direct>
          <Type>Zero</Type>
          <Quotes>
{clp_quotes}
          </Quotes>
          <Conventions>ZERO-CONT-A365</Conventions>
        </Direct>
      </Segments>
      <InterpolationVariable>Discount</InterpolationVariable>
      <InterpolationMethod>LogLinear</InterpolationMethod>
      <YieldCurveDayCounter>A365</YieldCurveDayCounter>
    </YieldCurve>
  </YieldCurves>
  <SwaptionVolatilities>
    <SwaptionVolatility>
      <CurveId>USD_SW_V</CurveId><CurveDescription>USD SW</CurveDescription>
      <Dimension>ATM</Dimension><VolatilityType>Normal</VolatilityType>
      <Extrapolation>Flat</Extrapolation><DayCounter>A365</DayCounter>
      <Calendar>US</Calendar><BusinessDayConvention>Following</BusinessDayConvention>
      <OptionTenors>1Y</OptionTenors><SwapTenors>1Y</SwapTenors>
      <ShortSwapIndexBase>USD-CMS-1Y</ShortSwapIndexBase><SwapIndexBase>USD-CMS-1Y</SwapIndexBase>
    </SwaptionVolatility>
    <SwaptionVolatility>
      <CurveId>CLP_SW_V</CurveId><CurveDescription>CLP SW</CurveDescription>
      <Dimension>ATM</Dimension><VolatilityType>Normal</VolatilityType>
      <Extrapolation>Flat</Extrapolation><DayCounter>A365</DayCounter>
      <Calendar>NullCalendar</Calendar><BusinessDayConvention>Following</BusinessDayConvention>
      <OptionTenors>1Y</OptionTenors><SwapTenors>1Y</SwapTenors>
      <ShortSwapIndexBase>CLP-CMS-1Y</ShortSwapIndexBase><SwapIndexBase>CLP-CMS-1Y</SwapIndexBase>
    </SwaptionVolatility>
  </SwaptionVolatilities>
  <FXVolatilities>
    <FXVolatility>
      <CurveId>USDCLP_V</CurveId><CurveDescription>USDCLP Vol</CurveDescription>
      <Dimension>ATM</Dimension><Expiries>1Y</Expiries>
      <FXSpotID>FX/USD/CLP</FXSpotID>
      <FXForeignCurveID>Yield/USD/USD-SOFR</FXForeignCurveID>
      <FXDomesticCurveID>Yield/CLP/CLP-CAMARA</FXDomesticCurveID>
      <DayCounter>A365</DayCounter>
    </FXVolatility>
  </FXVolatilities>
  <DefaultCurves>
{def_cfgs}
  </DefaultCurves>
</CurveConfiguration>"""
    return market_data, todays_market, curve_config


def _pricing_engines_xml() -> str:
    return """<PricingEngines>
  <Product type="FxForward">
    <Model>DiscountedCashflows</Model><ModelParameters/>
    <Engine>DiscountingFxForwardEngine</Engine><EngineParameters/>
  </Product>
  <Product type="FxOption">
    <Model>GarmanKohlhagen</Model><ModelParameters/>
    <Engine>AnalyticEuropeanEngine</Engine><EngineParameters/>
  </Product>
</PricingEngines>"""


def fx_forward_trade_xml(
    trade_id: str,
    counterparty: str,
    netting_set_id: str,
    value_date: date,
    notional_usd: float,
    strike_clp: float,
    is_buy_usd: bool,
) -> str:
    if is_buy_usd:
        b_ccy, b_amt = "USD", notional_usd
        s_ccy, s_amt = "CLP", notional_usd * strike_clp
    else:
        b_ccy, b_amt = "CLP", notional_usd * strike_clp
        s_ccy, s_amt = "USD", notional_usd
    return f"""  <Trade id="{trade_id}">
    <TradeType>FxForward</TradeType>
    <Envelope>
      <CounterParty>{counterparty}</CounterParty>
      <NettingSetId>{netting_set_id}</NettingSetId>
    </Envelope>
    <FxForwardData>
      <ValueDate>{_ore_date(value_date)}</ValueDate>
      <BoughtCurrency>{b_ccy}</BoughtCurrency><BoughtAmount>{b_amt:.6f}</BoughtAmount>
      <SoldCurrency>{s_ccy}</SoldCurrency><SoldAmount>{s_amt:.6f}</SoldAmount>
    </FxForwardData>
  </Trade>"""


def fx_option_trade_xml(
    trade_id: str,
    counterparty: str,
    netting_set_id: str,
    expiry_date: date,
    notional_usd: float,
    strike_clp: float,
    is_call: bool = True,
    is_long: bool = True,
) -> str:
    return f"""  <Trade id="{trade_id}">
    <TradeType>FxOption</TradeType>
    <Envelope>
      <CounterParty>{counterparty}</CounterParty>
      <NettingSetId>{netting_set_id}</NettingSetId>
    </Envelope>
    <FxOptionData>
      <OptionData>
        <LongShort>{"Long" if is_long else "Short"}</LongShort>
        <OptionType>{"Call" if is_call else "Put"}</OptionType>
        <Style>European</Style>
        <Settlement>Cash</Settlement>
        <ExerciseDates><ExerciseDate>{_ore_date(expiry_date)}</ExerciseDate></ExerciseDates>
      </OptionData>
      <BoughtCurrency>USD</BoughtCurrency><BoughtAmount>{notional_usd:.6f}</BoughtAmount>
      <SoldCurrency>CLP</SoldCurrency><SoldAmount>{notional_usd * strike_clp:.6f}</SoldAmount>
    </FxOptionData>
  </Trade>"""


def run_ore_sensitivities(
    *,
    as_of: date,
    r_clp: float,
    r_usd: float,
    fx_cash_usdclp: float,
    fx_vol: float,
    trades_xml: list[str],
    shift_tenors: str = "6M,1Y,2Y,5Y",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run ORE NPV and SENSITIVITY analytics and return (npv_df, sensi_df)."""
    credit_curves = {"BANK_A": (0.02, 0.40), "OWN": (0.01, 0.40)}
    market_data, todays_market, curve_config = _build_market_xml(
        as_of, r_clp, r_usd, fx_cash_usdclp, fx_vol, credit_curves
    )
    sensi_sim_market = f"""<Simulation>
  <Market>
    <BaseCurrency>CLP</BaseCurrency>
    <Currencies><Currency>CLP</Currency><Currency>USD</Currency></Currencies>
    <YieldCurves>
      <Configuration>
        <Tenors>{shift_tenors}</Tenors>
        <Interpolation>LogLinear</Interpolation>
        <Extrapolation>Y</Extrapolation>
      </Configuration>
    </YieldCurves>
    <FxRates><CurrencyPairs><CurrencyPair>USDCLP</CurrencyPair></CurrencyPairs></FxRates>
    <FxVolatilities>
      <Simulate>true</Simulate>
      <ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay>
      <CurrencyPairs><CurrencyPair>USDCLP</CurrencyPair></CurrencyPairs>
      <Expiries>1Y</Expiries>
    </FxVolatilities>
  </Market>
</Simulation>"""

    sensi_config = f"""<SensitivityAnalysis>
  <DiscountCurves>
    <DiscountCurve ccy="CLP">
      <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
      <ShiftScheme>Central</ShiftScheme><ShiftTenors>{shift_tenors}</ShiftTenors>
    </DiscountCurve>
    <DiscountCurve ccy="USD">
      <ShiftType>Absolute</ShiftType><ShiftSize>0.0001</ShiftSize>
      <ShiftScheme>Central</ShiftScheme><ShiftTenors>{shift_tenors}</ShiftTenors>
    </DiscountCurve>
  </DiscountCurves>
  <FxSpots>
    <FxSpot ccypair="USDCLP">
      <ShiftType>Relative</ShiftType><ShiftSize>0.01</ShiftSize>
      <ShiftScheme>Central</ShiftScheme>
    </FxSpot>
  </FxSpots>
  <FxVolatilities>
    <FxVolatility ccypair="USDCLP">
      <ShiftType>Absolute</ShiftType><ShiftSize>0.01</ShiftSize>
      <ShiftScheme>Central</ShiftScheme><ShiftExpiries>1Y</ShiftExpiries>
      <ShiftStrikes/>
    </FxVolatility>
  </FxVolatilities>
</SensitivityAnalysis>"""

    portfolio_xml = "<Portfolio>\n" + "\n".join(trades_xml) + "\n</Portfolio>"
    ip = ORE.InputParameters()
    ip.setAsOfDate(_ore_date(as_of))
    ip.setBaseCurrency("CLP")
    ip.setAllFixings(True)
    ip.setEntireMarket(True)
    ip.setAnalytics("NPV,SENSITIVITY")
    ip.setConventions(_base_conventions_xml())
    ip.setTodaysMarketParams(todays_market)
    ip.setCurveConfigs(curve_config)
    ip.setPricingEngine(_pricing_engines_xml())
    ip.setPortfolio(portfolio_xml)
    ip.setSensiSimMarketParams(sensi_sim_market)
    ip.setSensiScenarioData(sensi_config)
    ip.setSensiPricingEngine(_pricing_engines_xml())
    ip.setSensiThreshold(0.0)

    app = ORE.OREApp(ip)
    app.run(market_data, [])
    errors = list(app.getErrors())
    if errors:
        raise RuntimeError(f"ORE SENSITIVITY failed: {errors[0]}")
    return report_to_df(app.getReport("npv")), report_to_df(
        app.getReport("sensitivity")
    )


def run_ore_xva_ccp(
    *,
    as_of: date,
    r_clp: float,
    r_usd: float,
    fx_cash_usdclp: float,
    fx_vol: float,
    sigma_ir_clp: float,
    a_ir_clp: float,
    sigma_ir_usd: float,
    a_ir_usd: float,
    sigma_fx: float,
    credit_curves: dict[str, tuple[float, float]],
    trades_xml: list[str],
    netting_xml: str,
    samples: int = 2048,
    grid: str = "12,1M",
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """Run ORE EXPOSURE + XVA (CVA/DVA/BaselEPE) across bilateral and CCP netting sets."""
    market_data, todays_market, curve_config = _build_market_xml(
        as_of, r_clp, r_usd, fx_cash_usdclp, fx_vol, credit_curves
    )
    names_xml = "".join(f"<Name>{cid}</Name>" for cid in credit_curves)
    xva_sim_xml = f"""<Simulation>
  <Parameters>
    <Discretization>Exact</Discretization>
    <Grid>{grid}</Grid>
    <Calendar>CLP,USD</Calendar>
    <Sequence>SobolBrownianBridge</Sequence>
    <Scenario>Simple</Scenario>
    <Seed>{seed}</Seed>
    <Samples>{samples}</Samples>
  </Parameters>
  <CrossAssetModel>
    <DomesticCcy>CLP</DomesticCcy>
    <Currencies><Currency>CLP</Currency><Currency>USD</Currency></Currencies>
    <BootstrapTolerance>0.0001</BootstrapTolerance>
    <InterestRateModels>
      <LGM ccy="CLP">
        <CalibrationType>None</CalibrationType>
        <Volatility><Calibrate>N</Calibrate><VolatilityType>Hagan</VolatilityType><ParamType>Constant</ParamType><TimeGrid/><InitialValue>{sigma_ir_clp}</InitialValue></Volatility>
        <Reversion><Calibrate>N</Calibrate><ReversionType>HullWhite</ReversionType><ParamType>Constant</ParamType><TimeGrid/><InitialValue>{a_ir_clp}</InitialValue></Reversion>
        <CalibrationSwaptions><Expiries/><Terms/><Strikes/></CalibrationSwaptions>
        <ParameterTransformation><ShiftHorizon>0.0</ShiftHorizon><Scaling>1.0</Scaling></ParameterTransformation>
      </LGM>
      <LGM ccy="USD">
        <CalibrationType>None</CalibrationType>
        <Volatility><Calibrate>N</Calibrate><VolatilityType>Hagan</VolatilityType><ParamType>Constant</ParamType><TimeGrid/><InitialValue>{sigma_ir_usd}</InitialValue></Volatility>
        <Reversion><Calibrate>N</Calibrate><ReversionType>HullWhite</ReversionType><ParamType>Constant</ParamType><TimeGrid/><InitialValue>{a_ir_usd}</InitialValue></Reversion>
        <CalibrationSwaptions><Expiries/><Terms/><Strikes/></CalibrationSwaptions>
        <ParameterTransformation><ShiftHorizon>0.0</ShiftHorizon><Scaling>1.0</Scaling></ParameterTransformation>
      </LGM>
    </InterestRateModels>
    <ForeignExchangeModels>
      <CrossCcyLGM foreignCcy="USD">
        <DomesticCcy>CLP</DomesticCcy>
        <CalibrationType>None</CalibrationType>
        <Sigma><Calibrate>N</Calibrate><ParamType>Constant</ParamType><TimeGrid/><InitialValue>{sigma_fx}</InitialValue></Sigma>
        <CalibrationOptions><Expiries/><Strikes/></CalibrationOptions>
      </CrossCcyLGM>
    </ForeignExchangeModels>
    <InstantaneousCorrelations/>
  </CrossAssetModel>
  <Market>
    <BaseCurrency>CLP</BaseCurrency>
    <Currencies><Currency>CLP</Currency><Currency>USD</Currency></Currencies>
    <YieldCurves>
      <Configuration><Tenors>6M,1Y,2Y,5Y</Tenors><Interpolation>LogLinear</Interpolation><Extrapolation>Y</Extrapolation></Configuration>
    </YieldCurves>
    <Indices><Index>USD-SOFR</Index><Index>CLP-CAMARA</Index></Indices>
    <SwapIndices>
      <SwapIndex><Name>USD-CMS-1Y</Name><DiscountingIndex>USD-SOFR</DiscountingIndex></SwapIndex>
      <SwapIndex><Name>CLP-CMS-1Y</Name><DiscountingIndex>CLP-CAMARA</DiscountingIndex></SwapIndex>
    </SwapIndices>
    <SwaptionVolatilities>
      <Simulate>false</Simulate>
      <ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay>
      <Currencies><Currency>CLP</Currency><Currency>USD</Currency></Currencies>
      <Expiries>1Y</Expiries><Terms>1Y</Terms>
    </SwaptionVolatilities>
    <FxRates><CurrencyPairs><CurrencyPair>USDCLP</CurrencyPair></CurrencyPairs></FxRates>
    <FxVolatilities>
      <Simulate>false</Simulate>
      <ReactionToTimeDecay>ConstantVariance</ReactionToTimeDecay>
      <CurrencyPairs><CurrencyPair>USDCLP</CurrencyPair></CurrencyPairs>
      <Expiries>1Y</Expiries>
    </FxVolatilities>
    <DefaultCurves>
      <Names>{names_xml}</Names>
      <Tenors>1Y,5Y</Tenors>
    </DefaultCurves>
    <AggregationScenarioDataCurrencies>
      <Currency>CLP</Currency><Currency>USD</Currency>
    </AggregationScenarioDataCurrencies>
    <AggregationScenarioDataIndices>
      <Index>CLP-CAMARA</Index><Index>USD-SOFR</Index>
    </AggregationScenarioDataIndices>
  </Market>
</Simulation>"""

    portfolio_xml = "<Portfolio>\n" + "\n".join(trades_xml) + "\n</Portfolio>"
    ip = ORE.InputParameters()
    ip.setAsOfDate(_ore_date(as_of))
    ip.setBaseCurrency("CLP")
    ip.setAllFixings(True)
    ip.setEntireMarket(True)
    ip.setAllowModelBuilderFallbacks(True)
    ip.setAnalytics("NPV,EXPOSURE,XVA")
    ip.setConventions(_base_conventions_xml())
    ip.setTodaysMarketParams(todays_market)
    ip.setCurveConfigs(curve_config)
    ip.setPricingEngine(_pricing_engines_xml())
    ip.setPortfolio(portfolio_xml)
    ip.setExposureSimMarketParams(xva_sim_xml)
    ip.setScenarioGeneratorData(xva_sim_xml)
    ip.setCrossAssetModelData(xva_sim_xml)
    ip.setSimulationPricingEngine(_pricing_engines_xml())
    ip.setNettingSetManager(netting_xml)
    ip.setCollateralCalculationType("Symmetric")
    ip.setXvaUseDoublePrecisionCubes(True)
    ip.setXvaBaseCurrency("CLP")
    ip.setCvaAnalytic(True)
    ip.setDvaAnalytic(True)
    ip.setDvaName("OWN")

    app = ORE.OREApp(ip)
    app.run(market_data, [])
    errors = list(app.getErrors())
    if errors:
        raise RuntimeError(f"ORE XVA failed: {errors[0]}")

    xva_df = report_to_df(app.getReport("xva"))
    exposures = {}
    for rname in list(app.getReportNames()):
        if rname.startswith("exposure_nettingset_"):
            ns_id = rname.removeprefix("exposure_nettingset_")
            exposures[ns_id] = report_to_df(app.getReport(rname))
    return xva_df, exposures


def ore_version() -> str:
    """Return installed ORE version string."""
    import importlib.metadata

    try:
        return importlib.metadata.version("open-source-risk-engine")
    except importlib.metadata.PackageNotFoundError:
        return str(ORE.OREApp(ORE.InputParameters()).version())
