"""
arps.py
=======

Arps decline-curve equations and curve fitting.

J.J. Arps (1945) described how an oil or gas well's production rate falls over
time with three equations. All three come from one general form, and the two
simple ones are just special cases of it. We build them up in that order.

The general (hyperbolic) rate-time equation is:

    q(t) = qi / (1 + b * Di * t) ** (1 / b)

where
    q(t) = production rate at time t        (bbl/month)
    qi   = initial production rate at t=0    (bbl/month)
    Di   = initial decline rate              (1/month, a positive fraction)
    b    = decline exponent (dimensionless)  (0 <= b <= ~2)
    t    = time since start                  (months)

Because b controls the *shape*, two values of b collapse the equation into
simpler forms:

  * b = 0  ->  EXPONENTIAL decline:   q(t) = qi * exp(-Di * t)
               (a straight line on a log plot; the fastest-dying case)
  * b = 1  ->  HARMONIC decline:      q(t) = qi / (1 + Di * t)
               (the slowest-dying case)
  * 0<b<1  ->  HYPERBOLIC decline (the general form above; most real wells)

So once we can evaluate the hyperbolic form, we have all three. We still give
the exponential and harmonic forms their own functions because they are
numerically cleaner (no division-by-near-zero when b is tiny).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


# ---------------------------------------------------------------------------
# Rate-time equations
# ---------------------------------------------------------------------------

def q_exponential(t, qi, Di):
    """Exponential decline (b = 0). Returns rate at time(s) t."""
    t = np.asarray(t, dtype=float)
    return qi * np.exp(-Di * t)


def q_harmonic(t, qi, Di):
    """Harmonic decline (b = 1). Returns rate at time(s) t."""
    t = np.asarray(t, dtype=float)
    return qi / (1.0 + Di * t)


def q_hyperbolic(t, qi, Di, b):
    """
    Hyperbolic decline (general form). Returns rate at time(s) t.

    This is the master equation. We guard the b -> 0 case so it smoothly
    falls back to exponential instead of dividing by zero.
    """
    t = np.asarray(t, dtype=float)
    if b < 1e-6:
        return q_exponential(t, qi, Di)
    return qi / np.power(1.0 + b * Di * t, 1.0 / b)


# ---------------------------------------------------------------------------
# Cumulative production (the area under the rate curve)
# ---------------------------------------------------------------------------
# These give total volume produced by the time rate has fallen from qi to q.
# They matter because reserves = how much more oil the well will make, which is
# just the cumulative between "now" and the economic-limit rate.

def Np_exponential(qi, q, Di):
    """Cumulative volume between rates qi and q, exponential case."""
    return (qi - q) / Di


def Np_harmonic(qi, q, Di):
    """Cumulative volume between rates qi and q, harmonic case."""
    return (qi / Di) * np.log(qi / q)


def Np_hyperbolic(qi, q, Di, b):
    """Cumulative volume between rates qi and q, hyperbolic case."""
    if b < 1e-6:
        return Np_exponential(qi, q, Di)
    if abs(b - 1.0) < 1e-6:
        return Np_harmonic(qi, q, Di)
    return (qi ** b) / ((1.0 - b) * Di) * (qi ** (1.0 - b) - q ** (1.0 - b))


# ---------------------------------------------------------------------------
# Fitting a curve to real data
# ---------------------------------------------------------------------------
# Given months (t) and measured rates (q), find the qi, Di, b that best match.
# We use scipy's curve_fit, which is least-squares: it searches for the
# parameters that make the predicted curve pass as close as possible to every
# data point (smallest total squared error).

class ArpsFit:
    """Holds the result of fitting one well."""

    def __init__(self, model, qi, Di, b, t, q, rmse, r2):
        self.model = model      # "exponential" | "harmonic" | "hyperbolic"
        self.qi = qi            # fitted initial rate
        self.Di = Di            # fitted initial decline (1/month)
        self.b = b              # fitted exponent (0 for exp, 1 for harmonic)
        self.t = t              # the time array used (months)
        self.q = q              # the observed rates used
        self.rmse = rmse        # root-mean-square error of the fit
        self.r2 = r2            # R^2 goodness-of-fit (1.0 is perfect)

    @property
    def Di_annual_pct(self):
        """Effective annual decline, as a percent, for reporting."""
        # Convert the nominal monthly decline into an effective annual drop.
        return (1.0 - np.exp(-self.Di * 12.0)) * 100.0

    def predict(self, t):
        """Predicted rate at any future month(s) t."""
        return q_hyperbolic(t, self.qi, self.Di, self.b)

    def __repr__(self):
        return (f"ArpsFit(model={self.model}, qi={self.qi:,.0f} bbl/mo, "
                f"Di={self.Di:.4f}/mo ({self.Di_annual_pct:.1f}%/yr), "
                f"b={self.b:.2f}, R2={self.r2:.3f})")


def _metrics(q_obs, q_pred):
    """Root-mean-square error and R^2 between observed and predicted rates."""
    q_obs = np.asarray(q_obs, dtype=float)
    q_pred = np.asarray(q_pred, dtype=float)
    resid = q_obs - q_pred
    rmse = float(np.sqrt(np.mean(resid ** 2)))
    ss_res = float(np.sum(resid ** 2))
    ss_tot = float(np.sum((q_obs - np.mean(q_obs)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return rmse, r2


def fit_decline(t, q, model="hyperbolic"):
    """
    Fit an Arps curve to one well's production.

    Parameters
    ----------
    t : array of months since first production (0, 1, 2, ...)
    q : array of production rates (bbl/month), same length as t
    model : "hyperbolic" (default), "exponential", or "harmonic"

    Returns
    -------
    ArpsFit

    We fit only to the DECLINE portion. Real wells ramp up for a few months
    before they peak, and Arps curves only describe the fall after the peak.
    So the first thing we do is trim everything up to and including the peak
    month, because fitting a *decline* equation to the *rising* part would
    pull the parameters toward nonsense.
    """
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)

    # Drop zero/negative months (shut-in or missing) so they don't distort fit.
    good = q > 0
    t, q = t[good], q[good]
    if len(q) < 3:
        raise ValueError("Need at least 3 valid production months to fit.")

    # Start the clock at the peak month, and re-zero time there.
    peak = int(np.argmax(q))
    t_fit = t[peak:] - t[peak]
    q_fit = q[peak:]
    if len(q_fit) < 3:
        # Peak is too close to the end; fall back to using all points.
        t_fit = t - t[0]
        q_fit = q

    qi_guess = float(q_fit[0])

    if model == "exponential":
        popt, _ = curve_fit(
            q_exponential, t_fit, q_fit,
            p0=[qi_guess, 0.05],
            bounds=([0, 0], [np.inf, 5]), maxfev=10000)
        qi, Di, b = popt[0], popt[1], 0.0
        q_pred = q_exponential(t_fit, qi, Di)

    elif model == "harmonic":
        popt, _ = curve_fit(
            q_harmonic, t_fit, q_fit,
            p0=[qi_guess, 0.05],
            bounds=([0, 0], [np.inf, 5]), maxfev=10000)
        qi, Di, b = popt[0], popt[1], 1.0
        q_pred = q_harmonic(t_fit, qi, Di)

    else:  # hyperbolic
        popt, _ = curve_fit(
            q_hyperbolic, t_fit, q_fit,
            p0=[qi_guess, 0.05, 0.8],
            bounds=([0, 0, 0], [np.inf, 5, 2]), maxfev=10000)
        qi, Di, b = popt
        q_pred = q_hyperbolic(t_fit, qi, Di, b)

    rmse, r2 = _metrics(q_fit, q_pred)
    return ArpsFit(model, qi, Di, b, t_fit, q_fit, rmse, r2)


def best_fit(t, q):
    """
    Try all three models and return the one with the highest R^2.

    This is handy because we usually don't know ahead of time which decline
    shape a given well follows. We fit all three and let the data pick the
    winner, since the best model is simply the one that explains the most of
    the observed variation.
    """
    results = []
    for model in ("exponential", "harmonic", "hyperbolic"):
        try:
            results.append(fit_decline(t, q, model))
        except Exception:
            continue
    if not results:
        raise ValueError("No Arps model could be fit to this well.")
    return max(results, key=lambda f: f.r2)
