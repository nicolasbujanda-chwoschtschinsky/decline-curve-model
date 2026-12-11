"""
dataio.py
=========

Load and clean monthly well production data.

The Texas Railroad Commission (RRC) is the state agency that regulates oil and
gas. It publishes monthly production for every well. Its exports and the common
third-party mirrors all boil down to the same handful of columns, so this
loader targets that shape:

    well_id, well_name, county, date, oil_bbl

Because every row is one well in one month, once we can read that table we can
group it by well and hand each well's monthly oil series to the Arps fitter.

Real RRC exports use many column names (API_NO, LEASE_NAME, MONTH, OIL_BBL,
etc.), so the loader maps a set of common aliases to our standard names. Drop a
real export in, adjust the alias map if needed, and nothing else changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# Map many possible source column names -> our standard internal names.
_ALIASES = {
    "well_id":   ["well_id", "api", "api_no", "api14", "api_number", "uwi"],
    "well_name": ["well_name", "lease_name", "lease", "name", "well"],
    "county":    ["county", "county_name"],
    "date":      ["date", "month", "prod_date", "production_date", "report_date"],
    "oil_bbl":   ["oil_bbl", "oil", "oil_production", "oil_prod_bbl", "bbl",
                  "monthly_oil"],
}


def _resolve_columns(df):
    """Rename whatever columns exist to our standard names."""
    lower = {c.lower().strip(): c for c in df.columns}
    rename = {}
    for std, options in _ALIASES.items():
        for opt in options:
            if opt in lower:
                rename[lower[opt]] = std
                break
    return df.rename(columns=rename)


def load_production(csv_path):
    """
    Read a production CSV and return a tidy DataFrame.

    Returns columns: well_id, well_name, county, date, oil_bbl, t
    where `t` is months since each well's first production (0, 1, 2, ...).
    """
    df = pd.read_csv(csv_path)
    df = _resolve_columns(df)

    required = {"well_id", "date", "oil_bbl"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required column(s): {missing}. "
            f"Found columns: {list(df.columns)}")

    # Fill optional columns if a lean export left them out.
    if "well_name" not in df:
        df["well_name"] = df["well_id"].astype(str)
    if "county" not in df:
        df["county"] = "Unknown"

    # Clean types. Dates to real datetimes; oil to numbers; drop junk rows.
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["oil_bbl"] = pd.to_numeric(df["oil_bbl"], errors="coerce")
    df = df.dropna(subset=["date", "oil_bbl"])
    df = df.sort_values(["well_id", "date"]).reset_index(drop=True)

    # Build the month index `t` per well: 0 at each well's first month.
    # Convert each date to an absolute month number, then subtract each well's
    # own first month (a vectorized transform, so no groupby.apply quirks).
    abs_month = df["date"].dt.year * 12 + df["date"].dt.month
    first_month = df.groupby("well_id")["date"].transform("min")
    first_abs = first_month.dt.year * 12 + first_month.dt.month
    df["t"] = (abs_month - first_abs).astype(int)
    return df


def wells(df):
    """Yield (well_id, well_df) for each well in a loaded DataFrame."""
    for wid, g in df.groupby("well_id"):
        yield wid, g.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Sample-data generator
# ---------------------------------------------------------------------------
# So the whole tool runs end-to-end without a real export, we synthesize a few
# wells that behave like real Permian Basin oil wells: a short ramp-up, a peak,
# then hyperbolic decline, plus a little month-to-month noise. Because the
# generator uses the same Arps equations the fitter uses, a good fitter should
# recover roughly the parameters we put in -- a built-in sanity check.

def make_sample_csv(path, n_wells=5, months=60, seed=42):
    """Write a realistic RRC-style sample production CSV."""
    rng = np.random.default_rng(seed)
    counties = ["Midland", "Martin", "Reeves", "Howard", "Loving"]
    rows = []

    for i in range(n_wells):
        well_id = f"42-{329 + i:03d}-{30000 + rng.integers(0, 9999):05d}"
        name = f"STATE UNIT {chr(65 + i)} #{rng.integers(1, 40)}H"
        county = counties[i % len(counties)]
        start = pd.Timestamp("2021-01-01") + pd.DateOffset(months=int(rng.integers(0, 12)))

        # "True" decline parameters for this well (what we hope to recover).
        qi = float(rng.uniform(12000, 28000))   # peak bbl/month
        Di = float(rng.uniform(0.06, 0.14))     # monthly decline
        b = float(rng.uniform(0.6, 1.1))        # hyperbolic exponent

        for m in range(months):
            date = start + pd.DateOffset(months=m)
            # 3-month ramp up to the peak, then Arps hyperbolic decline.
            if m < 3:
                base = qi * (m + 1) / 3.0
            else:
                td = m - 2  # months since peak
                base = qi / (1.0 + b * Di * td) ** (1.0 / b)
            noise = rng.normal(1.0, 0.07)        # +/-7% monthly scatter
            oil = max(0.0, base * noise)
            rows.append({
                "well_id": well_id,
                "well_name": name,
                "county": county,
                "date": date.strftime("%Y-%m-%d"),
                "oil_bbl": round(oil, 1),
            })

    out = pd.DataFrame(rows)
    out.to_csv(path, index=False)
    return path
