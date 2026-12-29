"""Unit tests for Bachelier, Shifted-Black, and Shifted/Normal SABR models."""

from __future__ import annotations

import numpy as np
import pytest

from fintoolsom.models import (
    RateVolType,
    SABRModel,
    bachelier_greeks,
    bachelier_implied_vol,
    bachelier_price,
    shifted_black_greeks,
    shifted_black_implied_vol,
    shifted_black_price,
)


def test_bachelier_parity_greeks_and_implied_vol():
    f, k, t, sig = -0.0025, 0.0010, 2.5, 0.0085
    call = bachelier_price(f, k, t, sig, is_call=True)
    put = bachelier_price(f, k, t, sig, is_call=False)
    assert np.isclose(call - put, f - k, atol=1e-12)

    px, delta, gamma, vega, theta = bachelier_greeks(f, k, t, sig, is_call=True)
    assert np.isclose(px, call)
    eps = 1e-6
    fd_delta = (
        bachelier_price(f + eps, k, t, sig) - bachelier_price(f - eps, k, t, sig)
    ) / (2 * eps)
    fd_gamma = (
        bachelier_price(f + eps, k, t, sig)
        - 2 * call
        + bachelier_price(f - eps, k, t, sig)
    ) / (eps**2)
    fd_vega = (
        bachelier_price(f, k, t, sig + eps) - bachelier_price(f, k, t, sig - eps)
    ) / (2 * eps)
    fd_theta = -(
        bachelier_price(f, k, t + eps, sig) - bachelier_price(f, k, t - eps, sig)
    ) / (2 * eps)
    assert np.isclose(delta, fd_delta, rtol=1e-5)
    assert np.isclose(gamma, fd_gamma, rtol=1e-4)
    assert np.isclose(vega, fd_vega, rtol=1e-5)
    assert np.isclose(theta, fd_theta, rtol=1e-4)

    iv_call = bachelier_implied_vol(call, f, k, t, is_call=True)
    iv_put = bachelier_implied_vol(put, f, k, t, is_call=False)
    assert np.isclose(iv_call, sig, atol=1e-10)
    assert np.isclose(iv_put, sig, atol=1e-10)


def test_shifted_black_parity_greeks_and_implied_vol():
    f, k, t, sig, shift = -0.005, 0.002, 1.75, 0.22, 0.03
    call = shifted_black_price(f, k, t, sig, is_call=True, shift=shift)
    put = shifted_black_price(f, k, t, sig, is_call=False, shift=shift)
    assert np.isclose(call - put, f - k, atol=1e-12)

    px, delta, gamma, vega, theta = shifted_black_greeks(
        f, k, t, sig, is_call=True, shift=shift
    )
    assert np.isclose(px, call)
    eps = 1e-6
    fd_delta = (
        shifted_black_price(f + eps, k, t, sig, True, shift)
        - shifted_black_price(f - eps, k, t, sig, True, shift)
    ) / (2 * eps)
    fd_gamma = (
        shifted_black_price(f + eps, k, t, sig, True, shift)
        - 2 * call
        + shifted_black_price(f - eps, k, t, sig, True, shift)
    ) / (eps**2)
    fd_vega = (
        shifted_black_price(f, k, t, sig + eps, True, shift)
        - shifted_black_price(f, k, t, sig - eps, True, shift)
    ) / (2 * eps)
    assert np.isclose(delta, fd_delta, rtol=1e-5)
    assert np.isclose(gamma, fd_gamma, rtol=1e-4)
    assert np.isclose(vega, fd_vega, rtol=1e-5)

    iv = shifted_black_implied_vol(call, f, k, t, is_call=True, shift=shift)
    assert np.isclose(iv, sig, atol=1e-10)


@pytest.mark.parametrize(
    "vol_type,beta,shift",
    [
        (RateVolType.NORMAL, 0.0, 0.0),
        (RateVolType.NORMAL, 0.5, 0.02),
        (RateVolType.SHIFTED_BLACK, 0.5, 0.02),
        (RateVolType.SHIFTED_BLACK, 1.0, 0.01),
    ],
)
def test_sabr_calibration_atm_anchoring_and_arbitrage_free(vol_type, beta, shift):
    f, t = 0.042, 3.0
    true = SABRModel(
        alpha=0.009 if beta == 0.0 else 0.045,
        beta=beta,
        rho=-0.28,
        nu=0.35,
        shift=shift,
    )
    strikes = np.array([f - 0.015, f - 0.0075, f, f + 0.0075, f + 0.015])
    mkt_vols = np.array([true.implied_vol(f, k, t, vol_type) for k in strikes])

    fitted = SABRModel.calibrate(
        forward=f,
        expiry=t,
        strikes=strikes,
        vols=mkt_vols,
        vol_type=vol_type,
        beta=beta,
        shift=shift,
        anchor_atm=True,
        atm_vol=mkt_vols[2],
    )
    re_vols = np.array([fitted.implied_vol(f, k, t, vol_type) for k in strikes])
    assert np.allclose(re_vols, mkt_vols, atol=1e-6)
    assert np.isclose(fitted.implied_vol(f, f, t, vol_type), mkt_vols[2], atol=1e-10)
    assert fitted.is_arbitrage_free(f, strikes, t, vol_type)


def test_sabr_greeks_include_backbone_delta_vanna_volga():
    f, k, t = 0.04, 0.045, 2.0
    sabr = SABRModel(alpha=0.009, beta=0.5, rho=-0.3, nu=0.4, shift=0.02)
    g = sabr.greeks(f, k, t, is_call=True, vol_type=RateVolType.NORMAL)

    df = 1e-5
    p_up = sabr.price(f + df, k, t, is_call=True, vol_type=RateVolType.NORMAL)
    p_dn = sabr.price(f - df, k, t, is_call=True, vol_type=RateVolType.NORMAL)
    fd_sabr_delta = (p_up - p_dn) / (2 * df)
    assert np.isclose(g.delta, fd_sabr_delta, rtol=1e-3)
    # Backbone correction is non-zero when beta != 0 or rho != 0.
    assert abs(g.delta - g.black_delta) > 1e-6
    assert np.isclose(g.backbone_delta, g.delta - g.black_delta, atol=1e-12)
    assert np.isfinite(g.vanna)
    assert np.isfinite(g.volga)
