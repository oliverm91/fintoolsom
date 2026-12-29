Curve and stochastic models
===========================

``fintoolsom.models``

.. currentmodule:: fintoolsom.models

Parametric yield-curve models
-----------------------------

.. autoclass:: NelsonSiegel
   :members:
   :inherited-members:

.. autoclass:: NelsonSiegelSvensson
   :members:
   :inherited-members:

Base stochastic processes
-------------------------

.. autoclass:: PiecewiseVol
   :members:

.. autoclass:: OrnsteinUhlenbeck
   :members:

.. autoclass:: SquareRoot
   :members:

.. autoclass:: GBM
   :members:

Short-rate models
-----------------

.. autoclass:: Vasicek
   :members:

.. autoclass:: CIR
   :members:

.. autoclass:: CIRPlusPlus
   :members:

.. autoclass:: HullWhite1F
   :members:

.. autoclass:: G2PlusPlus
   :members:

FX and inflation models
-----------------------

.. autoclass:: MertonJumpDiffusion
   :members:

.. autoclass:: HestonFX
   :members:

.. autoclass:: GaussianSpreadModel
   :members:

.. autoclass:: InflationModel
   :members:

SABR and rate-option analytics
------------------------------

.. autoclass:: RateVolType
   :members:

.. autoclass:: SABRGreeks
   :members:

.. autoclass:: SABRModel
   :members:

.. autofunction:: bachelier_price

.. autofunction:: bachelier_greeks

.. autofunction:: bachelier_implied_vol

.. autofunction:: shifted_black_price

.. autofunction:: shifted_black_greeks

.. autofunction:: shifted_black_implied_vol
