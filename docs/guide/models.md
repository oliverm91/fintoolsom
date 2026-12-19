# Fitting a smooth curve

Use a `PillarCurve` for a set of market knots. A Nelson–Siegel–Svensson fit is useful when you want a small set of parameters to describe level, slope and curvature across maturities.

## Choose a fit

1. Check that the input curve uses the intended valuation date and funding basis. Fitting a USD curve under ICP and a SOFR curve answers different questions.
2. Pass the curve to `NelsonSiegelSvensson.calibrate_from_curve`. The targets are continuous zero rates. With fixed `humps` the remaining four coefficients enter linearly. Leaving the humps free adds a nonlinear search.
3. Supply maturities in **years**. The hump parameters locate the curvature peaks. A decay constant from a different NSS implementation may have a different definition.
4. Inspect `error_bps` by tenor before using `get_rate`. A small average can hide a large short-end residual. Compare the largest absolute error with your use case's tolerance.

## Check the shape

Plot model and input zeros together. Then look at implied forwards between adjacent maturities. A smooth curve can still imply a sharp change in forwards where observations are sparse. Reprice the original instruments if the model will be used for valuation.

[Fit six points with two fixed humps →](../recipes/foundations.md)
