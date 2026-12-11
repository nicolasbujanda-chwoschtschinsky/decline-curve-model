#!/usr/bin/env python3
"""
rrc_convert.py
==============

Convert the Texas Railroad Commission "Production Data Query Dump" (PDQ dump)
into the small, clean CSV this decline-curve model reads.

WHY THIS SCRIPT EXISTS
----------------------
The PDQ dump is the only CSV-format production file the RRC publishes, and it
holds monthly oil-by-lease back to 1993 -- exactly what we need. But it is
STATEWIDE, so the unzipped file is enormous (gigabytes). You can't upload that.
So this script runs on YOUR computer, where the file already is, reads it in
small chunks (so it never loads the whole thing into memory), filters it down
to one district's leases with enough production history, and writes a tiny CSV
you can upload.

The dump's format, from the RRC's own PDQ Dump manual:
  * Each table is a separate ".dsv" file inside PDQ_DSV.zip
  * Fields are separated by the "}" character (a close brace), with a header row
  * The monthly-oil table is OG_LEASE_CYCLE, whose columns include:
        OIL_GAS_CODE        "O" for oil, "G" for gas
        DISTRICT_NO         RRC district (1-14)
        LEASE_NO            lease id (unique within a district)
        CYCLE_YEAR          production year (YYYY)
        CYCLE_MONTH         production month (MM)
        CYCLE_YEAR_MONTH    YYYYMM
        LEASE_OIL_PROD_VOL  oil produced that month, in barrels
        LEASE_NAME          lease name
        FIELD_NAME          field name
        OPERATOR_NAME       operator name

In Texas, oil production is reported by LEASE, not by individual well (a lease
can hold several wells). So one "well" in the model = one lease here. For modern
horizontal wells a lease is usually a single well, so this is a close match.

HOW TO USE IT
-------------
1. Download PDQ_DSV.zip from the RRC (link your assistant gave you).
2. Put this script in the same folder. You do NOT need to unzip -- the script
   can read the .dsv straight out of the zip.
3. Run one of these (District 8 is Midland/Permian Basin oil country):

       python rrc_convert.py PDQ_DSV.zip --district 8

   Narrow further if you want a specific operator or field:

       python rrc_convert.py PDQ_DSV.zip --district 8 --operator "PIONEER"
       python rrc_convert.py PDQ_DSV.zip --district 8 --min-months 36 --max-wells 20

4. It writes `production.csv`. Upload that file.

Only Python + pandas are needed:  pip install pandas
"""

from __future__ import annotations

import argparse
import io
import sys
import zipfile

import pandas as pd


# The column names we need from OG_LEASE_CYCLE (as the manual spells them).
NEEDED = {
    "code":     "OIL_GAS_CODE",
    "district": "DISTRICT_NO",
    "lease":    "LEASE_NO",
    "year":     "CYCLE_YEAR",
    "month":    "CYCLE_MONTH",
    "yearmon":  "CYCLE_YEAR_MONTH",
    "oil":      "LEASE_OIL_PROD_VOL",
    "name":     "LEASE_NAME",
    "field":    "FIELD_NAME",
    "operator": "OPERATOR_NAME",
}

# The manual's column ORDER, used as a fallback if the header names differ.
POSITIONAL = [
    "OIL_GAS_CODE", "DISTRICT_NO", "LEASE_NO", "CYCLE_YEAR", "CYCLE_MONTH",
    "CYCLE_YEAR_MONTH", "LEASE_NO_DISTRICT_NO", "OPERATOR_NO", "FIELD_NO",
    "FIELD_TYPE", "GAS_WELL_NO", "PROD_REPORT_FILED_FLAG", "LEASE_OIL_PROD_VOL",
]


def _find_member(zf):
    """Find the OG_LEASE_CYCLE .dsv inside the zip."""
    for n in zf.namelist():
        if "OG_LEASE_CYCLE" in n.upper() and n.upper().endswith(".DSV"):
            return n
    raise SystemExit(
        "Could not find OG_LEASE_CYCLE.dsv inside the zip. Files present:\n  "
        + "\n  ".join(zf.namelist()))


def _open_source(path):
    """
    Return (text_stream, description). Accepts the zip, the .dsv, or any .csv.
    Reading straight from the zip avoids needing gigabytes of free disk space.
    """
    if path.lower().endswith(".zip"):
        zf = zipfile.ZipFile(path)
        member = _find_member(zf)
        raw = zf.open(member)
        # Wrap bytes -> text; RRC files are latin-1 safe.
        return io.TextIOWrapper(raw, encoding="latin-1", errors="replace"), member
    return open(path, "r", encoding="latin-1", errors="replace"), path


def _resolve(colnames):
    """Map our needed fields to actual columns, by name or by position."""
    upper = {c.upper().strip(): c for c in colnames}
    resolved = {}
    for key, want in NEEDED.items():
        if want in upper:
            resolved[key] = upper[want]
    # Positional fallback for the essentials if the header was odd.
    if "oil" not in resolved and len(colnames) >= len(POSITIONAL):
        for key, want in NEEDED.items():
            if want in POSITIONAL:
                resolved[key] = colnames[POSITIONAL.index(want)]
    return resolved


def convert(path, district, operator, field, min_months, max_wells, out):
    stream, desc = _open_source(path)
    print(f"Reading {desc} ...")

    # Read in chunks so a multi-GB file never blows up memory.
    reader = pd.read_csv(
        stream, sep="}", dtype=str, chunksize=200_000,
        engine="c", on_bad_lines="skip")

    kept = []
    cols = None
    total_rows = 0

    for chunk in reader:
        total_rows += len(chunk)
        if cols is None:
            cols = _resolve(list(chunk.columns))
            missing = {"code", "district", "lease", "oil"} - set(cols)
            if missing:
                raise SystemExit(
                    f"Missing required columns {missing}. "
                    f"Found: {list(chunk.columns)[:15]}...")

        c = chunk
        # Keep only oil rows.
        c = c[c[cols["code"]].str.strip().str.upper() == "O"]
        # District filter. Normalize "08" vs "8" by stripping leading zeros.
        if district is not None:
            want_d = str(district).lstrip("0") or "0"
            c = c[c[cols["district"]].str.strip().str.lstrip("0").replace("", "0") == want_d]
        # Optional operator / field filters (substring, case-insensitive).
        if operator and "operator" in cols:
            c = c[c[cols["operator"]].str.upper().str.contains(
                operator.upper(), na=False)]
        if field and "field" in cols:
            c = c[c[cols["field"]].str.upper().str.contains(
                field.upper(), na=False)]
        if len(c):
            kept.append(c)

    if not kept:
        raise SystemExit("No matching oil rows found. Try a different district.")

    df = pd.concat(kept, ignore_index=True)
    print(f"Scanned {total_rows:,} rows; {len(df):,} matched the filters.")

    # Build the tool's standard columns ------------------------------------
    out_df = pd.DataFrame()
    out_df["well_id"] = (df[cols["district"]].str.strip() + "-"
                         + df[cols["lease"]].str.strip())
    out_df["well_name"] = df[cols["name"]].str.strip() if "name" in cols else out_df["well_id"]
    out_df["county"] = df[cols["field"]].str.strip() if "field" in cols else "Unknown"

    # Date: prefer YYYYMM, else build from year + month.
    if "yearmon" in cols:
        ym = df[cols["yearmon"]].str.strip()
        out_df["date"] = pd.to_datetime(ym + "01", format="%Y%m%d", errors="coerce")
    else:
        y = df[cols["year"]].str.strip()
        m = df[cols["month"]].str.strip().str.zfill(2)
        out_df["date"] = pd.to_datetime(y + m + "01", format="%Y%m%d", errors="coerce")

    out_df["oil_bbl"] = pd.to_numeric(df[cols["oil"]], errors="coerce")
    out_df = out_df.dropna(subset=["date", "oil_bbl"])

    # Keep only leases with a real producing history (so a decline curve can
    # actually be fit), and cap how many we export so the file stays small.
    counts = out_df.groupby("well_id")["oil_bbl"].apply(lambda s: (s > 0).sum())
    good_ids = counts[counts >= min_months].index
    out_df = out_df[out_df["well_id"].isin(good_ids)]
    if out_df.empty:
        raise SystemExit(
            f"No lease had >= {min_months} producing months. Lower --min-months.")

    if max_wells:
        # Keep the leases with the most producing months (richest histories).
        top = (counts[counts.index.isin(good_ids)]
               .sort_values(ascending=False).head(max_wells).index)
        out_df = out_df[out_df["well_id"].isin(top)]

    out_df = out_df.sort_values(["well_id", "date"])
    out_df.to_csv(out, index=False)
    n_wells = out_df["well_id"].nunique()
    print(f"\nWrote {out}: {n_wells} leases, {len(out_df):,} monthly rows.")
    print("Upload that file to your assistant.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", help="PDQ_DSV.zip, OG_LEASE_CYCLE.dsv, or a CSV.")
    ap.add_argument("--district", help="RRC district number, e.g. 8 (Permian).")
    ap.add_argument("--operator", help="Keep only this operator (substring).")
    ap.add_argument("--field", help="Keep only this field (substring).")
    ap.add_argument("--min-months", type=int, default=24,
                    help="Minimum producing months per lease (default 24).")
    ap.add_argument("--max-wells", type=int, default=25,
                    help="Cap on number of leases exported (default 25).")
    ap.add_argument("--out", default="production.csv", help="Output CSV path.")
    args = ap.parse_args()

    if not args.district and not args.operator and not args.field:
        print("TIP: with no filters this keeps the whole state (a big file). "
              "Add --district 8 for the Permian Basin.\n", file=sys.stderr)

    convert(args.path, args.district, args.operator, args.field,
            args.min_months, args.max_wells, args.out)


if __name__ == "__main__":
    main()
