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

Counterparty exposure
---------------------

.. autoclass:: Counterparty
   :members:

.. autoclass:: NettingSet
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

.. autoclass:: PortfolioCapitalContext
   :members:

.. autoclass:: PortfolioCapitalModel
   :members:

Market risk and stress testing
------------------------------

.. autoclass:: TailRisk
   :members:

.. autofunction:: tail_risk

.. autofunction:: portfolio_risk

.. autoclass:: StressScenario
   :members:

.. autofunction:: stress_test
