Exposure, xVA and risk
======================

``fintoolsom.risk``

.. currentmodule:: fintoolsom.risk

Collateral and CSA
------------------

.. autoclass:: EligibleCollateral
   :members:

.. autoclass:: EligibleBondCollateral
   :members:

.. autoclass:: BondCollateralMethod
   :members:

.. autofunction:: bond_forward_price

.. autofunction:: static_collva

.. autofunction:: ctd_discount_curve

.. autoclass:: CSA
   :members:

.. autoclass:: CollateralAgreement
   :members:

.. autoclass:: CollateralLedger
   :members:

.. autoclass:: CollateralSimulator
   :members:

Counterparty exposure and CCPs
------------------------------

.. autoclass:: Counterparty
   :members:

.. autoclass:: NettingSet
   :members:

.. autoclass:: ClearingRole
   :members:

.. autoclass:: SegregationType
   :members:

.. autoclass:: SettlementStyle
   :members:

.. autoclass:: InitialMarginContext
   :members:

.. autoclass:: InitialMarginModel
   :members:

.. autoclass:: QuantileMPORMarginModel
   :members:

.. autoclass:: ScheduleMarginModel
   :members:

.. autoclass:: ClearingAccount
   :members:

.. autoclass:: CCP
   :members:

.. autoclass:: ClearingTopology
   :members:

.. autofunction:: resolve_clearing_topology

.. autoclass:: ClearingImpactResult
   :members:

.. autoclass:: ExposureProfile
   :members:

.. autoclass:: ExposureCalculator
   :members:

xVA and funding costs
---------------------

.. autoclass:: XVACosts
   :members:

.. autoclass:: XVAResult
   :members:

.. autoclass:: XVACalculator
   :members:

Pluggable capital models
------------------------

.. autoclass:: CapitalSurvival
   :members:

.. autoclass:: CapitalModel
   :members:

.. autoclass:: InstrumentCapitalContext
   :members:

.. autoclass:: InstrumentCapitalModel
   :members:

.. autoclass:: CounterpartyCapitalContext
   :members:

.. autoclass:: CounterpartyCapitalModel
   :members:

.. autoclass:: CCPCapitalContext
   :members:

.. autoclass:: CCPCapitalModel
   :members:

.. autoclass:: PortfolioCapitalContext
   :members:

.. autoclass:: PortfolioCapitalModel
   :members:

Market risk, sensitivities and stress testing
---------------------------------------------

.. autoclass:: TailRisk
   :members:

.. autoclass:: RiskAttribution
   :members:

.. autofunction:: tail_risk

.. autofunction:: portfolio_risk

.. autofunction:: portfolio_risk_attribution

.. autoclass:: StressScenario
   :members:

.. autofunction:: stress_test

.. autoclass:: CurveDV01Result
   :members:

.. autofunction:: portfolio_dv01

.. autoclass:: FXDeltaResult
   :members:

.. autofunction:: portfolio_fx_delta

.. autoclass:: KeyRateDV01Result
   :members:

.. autofunction:: portfolio_key_rate_dv01

.. autoclass:: CS01Result
   :members:

.. autofunction:: portfolio_cs01

.. autoclass:: JTDResult
   :members:

.. autofunction:: portfolio_jtd

.. autoclass:: VegaResult
   :members:

.. autofunction:: portfolio_vega

.. autoclass:: QuoteDV01Result
   :members:

.. autofunction:: portfolio_quote_dv01

.. autoclass:: XVASensitivityResult
   :members:

.. autofunction:: xva_cs01

.. autofunction:: xva_sensitivities

.. autoclass:: PortfolioRiskReport
   :members:

.. autofunction:: build_portfolio_risk_report
