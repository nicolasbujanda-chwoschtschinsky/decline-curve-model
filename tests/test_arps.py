"""
Sanity tests for the Arps module.

The core idea of each test: if we GENERATE data from known parameters and then
FIT it, a correct fitter should recover roughly those same parameters. If it
can't recover parameters from clean data it made itself, it can't be trusted on
real data.

Run with:  python tests/test_arps.py
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import arps


def test_exponential_roundtrip():
    t = np.arange(0, 48)
    qi, Di = 10000.0, 0.08
    q = arps.q_exponential(t, qi, Di)
    fit = arps.fit_decline(t, q, "exponential")
    assert abs(fit.qi - qi) / qi < 0.02, fit.qi
    assert abs(fit.Di - Di) / Di < 0.02, fit.Di
    assert fit.r2 > 0.999
    print("exponential round-trip OK", fit)


def test_hyperbolic_roundtrip():
    t = np.arange(0, 60)
    qi, Di, b = 20000.0, 0.10, 0.8
    q = arps.q_hyperbolic(t, qi, Di, b)
    fit = arps.fit_decline(t, q, "hyperbolic")
    assert abs(fit.qi - qi) / qi < 0.03, fit.qi
    assert fit.r2 > 0.999
    print("hyperbolic round-trip OK", fit)


def test_cumulative_matches_numeric_integral():
    # Cumulative formula should match a brute-force month-by-month sum.
    qi, Di, b = 15000.0, 0.09, 0.7
    t = np.arange(0, 600)
    q = arps.q_hyperbolic(t, qi, Di, b)
    numeric = float(np.sum(q))                      # ~ area, monthly steps
    q_end = q[-1]
    formula = arps.Np_hyperbolic(qi, q_end, Di, b)
    # Within a few percent (numeric sum is a coarse rectangle approximation).
    assert abs(numeric - formula) / formula < 0.05, (numeric, formula)
    print("cumulative vs numeric OK", numeric, formula)


def test_best_fit_picks_good_model():
    t = np.arange(0, 54)
    q = arps.q_hyperbolic(t, 18000.0, 0.11, 0.9)
    fit = arps.best_fit(t, q)
    assert fit.r2 > 0.99
    print("best_fit OK", fit)


if __name__ == "__main__":
    test_exponential_roundtrip()
    test_hyperbolic_roundtrip()
    test_cumulative_matches_numeric_integral()
    test_best_fit_picks_good_model()
    print("\nAll tests passed.")
