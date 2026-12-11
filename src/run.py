"""
run.py
======

Command-line entry point. Ties the whole model together:

    load data  ->  fit decline curve  ->  forecast  ->  price NPV  ->  report

Run it with the built-in sample wells:

    python src/run.py --sample

Run it on a real RRC-format export:

    python src/run.py --csv path/to/production.csv

Options let you set the oil-price range, discount rate, and costs without
touching the code (see --help).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                 # render to files, no display needed
import matplotlib.pyplot as plt

# Allow running as `python src/run.py` from the project root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import arps
import dataio
import economics as econ


def parse_args():
    ap = argparse.ArgumentParser(
        description="Decline-curve fit + well-economics / NPV model.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv", help="Path to an RRC-format production CSV.")
    src.add_argument("--sample", action="store_true",
                     help="Generate and use built-in sample wells.")
    ap.add_argument("--outdir", default="output", help="Where to write results.")
    ap.add_argument("--price-min", type=float, default=30.0)
    ap.add_argument("--price-max", type=float, default=100.0)
    ap.add_argument("--price-step", type=float, default=5.0)
    ap.add_argument("--base-price", type=float, default=70.0,
                    help="Oil price for the detailed per-well forecast.")
    ap.add_argument("--discount", type=float, default=0.10,
                    help="Annual discount rate (0.10 = 10%).")
    ap.add_argument("--capex", type=float, default=7_000_000.0,
                    help="Up-front drill+complete cost per well ($).")
    ap.add_argument("--opex-var", type=float, default=8.0,
                    help="Variable lifting cost ($/bbl).")
    ap.add_argument("--opex-fixed", type=float, default=4000.0,
                    help="Fixed operating cost ($/well/month).")
    ap.add_argument("--nri", type=float, default=0.75,
                    help="Net revenue interest (our revenue share).")
    return ap.parse_args()


def plot_well(well_id, name, g, fit, base_econ, outdir):
    """One figure per well: actual vs fitted rate, plus the forecast tail."""
    fig, ax = plt.subplots(figsize=(9, 5.2))

    # Actual monthly production (the dots).
    ax.scatter(g["t"], g["oil_bbl"], s=18, color="#1f3a5f",
               alpha=0.7, label="Actual production", zorder=3)

    # Fitted + forecast curve (the line). The fit's local time 0 sits at the
    # peak month, so shift it onto the well's global month axis for plotting.
    peak_global = int(g["t"].iloc[int(np.argmax(g["oil_bbl"].values))])
    econ_end_global = peak_global + int(base_econ.econ_limit_month)
    t_curve = np.arange(peak_global, econ_end_global + 1)
    ax.plot(t_curve, fit.predict(t_curve - peak_global), color="#c1440e",
            lw=2, label=f"Arps {fit.model} fit + forecast", zorder=2)

    ax.axvline(econ_end_global, ls="--", color="grey", lw=1)
    ax.text(econ_end_global, ax.get_ylim()[1] * 0.9,
            " econ limit", color="grey", fontsize=8)

    ax.set_title(f"{name}  ({well_id})", fontsize=11)
    ax.set_xlabel("Months since first production")
    ax.set_ylabel("Oil rate (bbl/month)")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)
    txt = (f"R² = {fit.r2:.3f}   b = {fit.b:.2f}   "
           f"Di = {fit.Di_annual_pct:.0f}%/yr\n"
           f"EUR ≈ {base_econ.eur_bbl/1000:,.0f} Mbbl   "
           f"NPV@${base_econ.oil_price:.0f} = ${base_econ.npv/1e6:,.2f}MM")
    ax.text(0.98, 0.78, txt, transform=ax.transAxes, ha="right",
            fontsize=8, bbox=dict(boxstyle="round", fc="#f5f1e8", ec="#ccc"))
    fig.tight_layout()
    path = os.path.join(outdir, f"well_{_safe(well_id)}.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def plot_price_sensitivity(curves, outdir):
    """One figure: NPV vs oil price for every well (the headline chart)."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for name, curve, be in curves:
        prices = [c[0] for c in curve]
        npvs = [c[1] / 1e6 for c in curve]
        line, = ax.plot(prices, npvs, lw=1.8, marker="o", ms=3, label=name)
        if be is not None:
            ax.scatter([be], [0], color=line.get_color(), zorder=5, s=35,
                       edgecolor="black", lw=0.5)

    ax.axhline(0, color="black", lw=1)
    ax.set_title("NPV vs. oil price  (dots = break-even)", fontsize=12)
    ax.set_xlabel("Oil price ($/bbl)")
    ax.set_ylabel("NPV ($ millions)")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path = os.path.join(outdir, "npv_vs_price.png")
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def _safe(s):
    return "".join(c if c.isalnum() else "_" for c in str(s))


def main():
    args = parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    # 1. Get data --------------------------------------------------------------
    if args.sample:
        csv_path = os.path.join(args.outdir, "sample_wells.csv")
        dataio.make_sample_csv(csv_path)
        print(f"Generated sample data -> {csv_path}")
    else:
        csv_path = args.csv
    df = dataio.load_production(csv_path)
    print(f"Loaded {df['well_id'].nunique()} wells, "
          f"{len(df):,} monthly records.\n")

    # Economic assumptions from the CLI.
    p = econ.EconParams(
        net_revenue_interest=args.nri,
        opex_variable=args.opex_var,
        opex_fixed_monthly=args.opex_fixed,
        discount_rate_annual=args.discount,
        capex=args.capex,
    )
    prices = np.arange(args.price_min, args.price_max + 1e-9, args.price_step)

    summary_rows = []
    price_curves = []

    # 2. Per-well: fit -> forecast -> NPV -------------------------------------
    for well_id, g in dataio.wells(df):
        name = str(g["well_name"].iloc[0])
        county = str(g["county"].iloc[0])
        try:
            fit = arps.best_fit(g["t"].values, g["oil_bbl"].values)
        except Exception as e:
            print(f"  [skip] {name}: {e}")
            continue

        base = econ.run_well_economics(fit, args.base_price, p)
        curve, breakeven = econ.npv_vs_price(fit, prices, p)

        plot_well(well_id, name, g, fit, base, args.outdir)
        price_curves.append((name, curve, breakeven))

        summary_rows.append({
            "well_id": well_id,
            "well_name": name,
            "county": county,
            "model": fit.model,
            "qi_bbl_mo": round(fit.qi),
            "Di_annual_pct": round(fit.Di_annual_pct, 1),
            "b": round(fit.b, 2),
            "R2": round(fit.r2, 3),
            "EUR_Mbbl": round(base.eur_bbl / 1000, 1),
            f"NPV_at_{int(args.base_price)}_MM": round(base.npv / 1e6, 2),
            "breakeven_oil": round(breakeven, 1) if breakeven else None,
            "payout_month": base.payout_month,
            "econ_life_months": base.econ_limit_month,
        })
        be_txt = f"BE=${breakeven:5.1f}/bbl" if breakeven else "BE=   n/a   "
        print(f"  {name:<22} {fit.model:<11} R²={fit.r2:.3f}  "
              f"EUR={base.eur_bbl/1000:6,.0f} Mbbl  "
              f"NPV@${args.base_price:.0f}=${base.npv/1e6:7,.2f}MM  {be_txt}")

    # 3. Portfolio chart + summary table --------------------------------------
    chart = plot_price_sensitivity(price_curves, args.outdir)
    summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(args.outdir, "summary.csv")
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 70)
    print("PORTFOLIO SUMMARY")
    print("=" * 70)
    print(summary.to_string(index=False))
    npv_col = f"NPV_at_{int(args.base_price)}_MM"
    print(f"\nTotal NPV @ ${args.base_price:.0f}/bbl: "
          f"${summary[npv_col].sum():,.2f}MM across {len(summary)} wells")
    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {chart}")
    print(f"Per-well charts in: {args.outdir}/well_*.png")


if __name__ == "__main__":
    main()
