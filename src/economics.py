"""
economics.py
============

Turn a forecast of barrels into dollars: cash flow, economic limit, and NPV.

The chain of reasoning is:

1. A fitted Arps curve tells us how many barrels the well makes each future
   month.
2. Each barrel is worth (oil price - what it costs to lift and handle it), but
   we only keep our *share* of the revenue, not the whole stream.
3. A well is worth producing only while a month's revenue beats that month's
   fixed operating cost. The month where that stops is the ECONOMIC LIMIT, and
   we stop the forecast there -- producing past it loses money.
4. A dollar next year is worth less than a dollar today, so we DISCOUNT each
   future month's cash flow back to today and add them up. That sum, minus the
   up-front cost to drill, is the NET PRESENT VALUE (NPV).

Because NPV depends on the oil price, and nobody knows the future oil price, we
compute NPV across a whole range of prices. That price sensitivity is the real
output -- it shows how the well's value swings with the market.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class EconParams:
    """All the economic assumptions, in one place so they're easy to change."""
    working_interest: float = 1.0        # fraction of the well we own
    net_revenue_interest: float = 0.75   # our share of revenue after royalties
    opex_variable: float = 8.0           # $/bbl to lift, treat, transport
    opex_fixed_monthly: float = 4000.0   # $/month fixed cost per well
    severance_tax: float = 0.046         # Texas oil production tax (4.6%)
    discount_rate_annual: float = 0.10   # yearly discount rate (10% std.)
    capex: float = 7_000_000.0           # up-front drill+complete cost ($)
    max_months: int = 480                # forecast horizon cap (40 years)

    @property
    def discount_rate_monthly(self):
        """Convert the annual discount rate to an equivalent monthly rate."""
        # (1+annual) = (1+monthly)^12, so monthly = (1+annual)^(1/12) - 1.
        return (1.0 + self.discount_rate_annual) ** (1.0 / 12.0) - 1.0


@dataclass
class WellEconomics:
    """The full economic result for one well at one oil price."""
    oil_price: float
    months: np.ndarray            # month index of the forecast
    gross_oil: np.ndarray         # gross bbl/month produced
    net_cash_flow: np.ndarray     # our net $ each month (undiscounted)
    npv: float                    # discounted value minus capex
    eur_bbl: float                # estimated ultimate recovery to econ limit
    econ_limit_month: int         # month the well stops paying
    payout_month: int | None = None   # month cumulative cash flow turns positive


def monthly_net_cash_flow(gross_oil, oil_price, p: EconParams):
    """
    Dollars we net in a single month for a given gross production and price.

    Build it up term by term:
      revenue   = barrels * price, but only our net-revenue share of it
      taxes     = severance tax on that revenue
      lifting   = variable cost per barrel we produce
      fixed     = flat monthly cost to keep the well running
    """
    our_oil = gross_oil * p.working_interest * p.net_revenue_interest
    revenue = our_oil * oil_price
    taxes = revenue * p.severance_tax
    lifting = gross_oil * p.working_interest * p.opex_variable
    fixed = p.opex_fixed_monthly * p.working_interest
    return revenue - taxes - lifting - fixed


def run_well_economics(fit, oil_price, p: EconParams):
    """
    Value one well full-cycle and compute its NPV at a single oil price.

    This is the standard single-well (drilling) economics: the drill-and-
    complete cost (capex) is spent up front at t=0, then the fitted Arps curve
    describes production over the well's whole life. We march month by month
    from first production (t=0, the peak of the fitted curve), convert each
    month's barrels to cash, discount it back to today, and stop at the first
    month the cash flow turns negative -- the economic limit, past which more
    production only loses money.

    Capex is treated as the up-front investment because break-even and NPV
    only mean something against the money put in to get the well. (To value the
    *remaining* reserves of a well that's already drilled, you'd set capex=0,
    since that money is already sunk.)
    """
    r_month = p.discount_rate_monthly

    months, gross, cash = [], [], []
    npv = -p.capex           # money spent up front to drill and complete
    cum_cash = -p.capex
    payout_month = None
    econ_limit_month = 0

    for t in range(p.max_months):
        q = float(fit.predict(t))          # predicted gross bbl this month
        cf = monthly_net_cash_flow(q, oil_price, p)

        # Economic limit: once a month loses money, producing more destroys
        # value, so we stop here. (t>0 guard so a zero-ramp start can't trip it.)
        if cf <= 0 and t > 0:
            break

        months.append(t)
        gross.append(q)
        cash.append(cf)

        # Discount this month's cash back to today (end-of-month convention).
        npv += cf / (1.0 + r_month) ** (t + 1)
        cum_cash += cf
        if payout_month is None and cum_cash >= 0:
            payout_month = t   # first month we've earned back the capex
        econ_limit_month = t

    months = np.array(months)
    gross = np.array(gross)
    cash = np.array(cash)

    # EUR = estimated ultimate recovery = all barrels over the full fitted life.
    eur = float(np.sum(gross))

    return WellEconomics(
        oil_price=oil_price,
        months=months,
        gross_oil=gross,
        net_cash_flow=cash,
        npv=npv,
        eur_bbl=eur,
        econ_limit_month=econ_limit_month,
        payout_month=payout_month,
    )


def npv_vs_price(fit, prices, p: EconParams):
    """
    Compute NPV at each oil price in `prices`.

    Returns a list of (price, npv) and the break-even price -- the oil price at
    which NPV crosses zero. The break-even is the single most useful number:
    below it the well loses money, above it the well makes money.
    """
    curve = []
    for price in prices:
        econ = run_well_economics(fit, price, p)
        curve.append((float(price), econ.npv))

    breakeven = _breakeven_price(curve)
    return curve, breakeven


def _breakeven_price(curve):
    """Find the price where NPV crosses from negative to positive."""
    for (p0, npv0), (p1, npv1) in zip(curve, curve[1:]):
        if npv0 < 0 <= npv1:
            # Linear interpolation between the two bracketing prices.
            frac = -npv0 / (npv1 - npv0)
            return p0 + frac * (p1 - p0)
    return None
