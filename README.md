# Well Production Forecasting & Economics Model

A Python tool that fits **Arps decline curves** to monthly oil-production data,
forecasts a well's remaining life, and calculates **NPV and break-even oil
price** across a range of prices. Built to run on public **Texas Railroad
Commission (RRC)** production data.

![NPV vs oil price](output/npv_vs_price.png)

---

## What it does, in one line each

1. **Load** monthly production (RRC-format CSV, one row per well per month).
2. **Fit** an Arps decline curve (exponential / harmonic / hyperbolic) to each
   well and pick the best-fitting model automatically.
3. **Forecast** production forward to the economic limit.
4. **Value** the well: estimated ultimate recovery (EUR), NPV, payout month,
   and the break-even oil price.
5. **Plot** each well's fit and a portfolio NPV-vs-price chart, and write a
   `summary.csv`.

---

## The idea, built up step by step

**Step 1 — wells decline predictably.** After a well peaks, its production
falls along a smooth curve. J.J. Arps (1945) described that fall with one
equation:

```
q(t) = qi / (1 + b·Di·t)^(1/b)
```

`qi` is the peak rate, `Di` is how fast it declines, and `b` controls the
curve's shape. Because `b` sets the shape, two values collapse it into simpler
forms: `b = 0` gives **exponential** decline (the fastest-dying), `b = 1` gives
**harmonic** (the slowest). Everything in `src/arps.py` is these three forms
plus a least-squares fitter.

**Step 2 — because the curve is known, future barrels are known.** Once we've
fit `qi`, `Di`, `b`, we can evaluate `q(t)` at any future month. Summing those
monthly rates out to the economic limit gives **EUR** — the total the well will
ever make.

**Step 3 — because we know the barrels, we can price them.** Each barrel earns
`(oil price − lifting cost)`, but we keep only our revenue share (net revenue
interest) and pay severance tax. A month is worth producing only while its
revenue beats its fixed operating cost; the month that stops being true is the
**economic limit**, and we stop there.

**Step 4 — because a future dollar is worth less than a dollar today, we
discount.** Each future month's cash flow is divided back to present value and
summed. That sum minus the up-front drilling cost (capex) is the **NPV**.

**Step 5 — because nobody knows the future oil price, we sweep it.** We compute
NPV at every price from `$30` to `$100`. The price where NPV crosses zero is the
**break-even** — below it the well loses money, above it it makes money. That
sensitivity is the real output (the chart above).

---

## Quick start

```bash
pip install -r requirements.txt

# Run on built-in sample wells (no data needed):
python src/run.py --sample

# Run on a real RRC export:
python src/run.py --csv path/to/production.csv
```

Outputs land in `output/`: one PNG per well, the `npv_vs_price.png` chart, and
`summary.csv`.

Run the tests (they generate data from known parameters and check the fitter
recovers them):

```bash
python tests/test_arps.py
```

---

## Plugging in real Texas RRC data

The workspace this was built in can't reach the RRC site directly, so the tool
reads a **CSV you export**. Download production from the RRC's public query
([Production Data Query](https://www.rrc.texas.gov/resource-center/research/data-sets-available-for-download/))
or a mirror, save it as CSV, and point `--csv` at it.

Required columns (case-insensitive; common aliases are mapped automatically in
`src/dataio.py`):

| Standard name | Accepted aliases | Meaning |
|---------------|------------------|---------|
| `well_id`     | api, api_no, uwi | well identifier |
| `date`        | month, prod_date | production month |
| `oil_bbl`     | oil, oil_production | barrels that month |
| `well_name`   | lease_name, lease | *(optional)* label |
| `county`      | county_name       | *(optional)* |

If your export uses a column name that isn't listed, add it to the `_ALIASES`
map at the top of `src/dataio.py` — nothing else changes.

---

## Tuning the economics

Every assumption is a command-line flag (defaults in parentheses):

```
--base-price   oil price for the detailed forecast        (70)
--price-min/max/step   price-sweep range                  (30 / 100 / 5)
--discount     annual discount rate                       (0.10)
--capex        drill + complete cost per well, $          (7,000,000)
--opex-var     variable lifting cost, $/bbl               (8)
--opex-fixed   fixed cost, $/well/month                   (4,000)
--nri          net revenue interest (revenue share)       (0.75)
```

Example — a low-cost well at a 15% discount rate:

```bash
python src/run.py --sample --capex 5500000 --discount 0.15 --base-price 65
```

---

## Project layout

```
decline-model/
├── src/
│   ├── arps.py        Arps equations + curve fitting
│   ├── dataio.py      load RRC-format CSV + sample-data generator
│   ├── economics.py   cash flow, economic limit, NPV, break-even
│   └── run.py         CLI: load → fit → forecast → price → report
├── tests/test_arps.py round-trip sanity tests
├── sample_data/       (sample CSV is also written to output/ on --sample)
├── output/            charts + summary.csv (example run included)
├── requirements.txt
└── README.md
```

---

## Assumptions & limitations (worth knowing before you quote a number)

- **Single-phase oil.** Gas and water aren't valued. Real evaluations add gas
  revenue and water-handling cost.
- **Full-cycle NPV.** Capex is spent up front at t=0 and the whole fitted life
  is valued. To value only the *remaining* reserves of an existing well, set
  capex to 0 (that money is already sunk).
- **Flat oil price per scenario.** Each NPV uses one constant price, not a
  forward price curve.
- **Deterministic.** One fit per well, no probabilistic (P10/P50/P90) range.
  A natural next step is Monte Carlo on `qi`, `Di`, `b`, and price.
- **Arps only fits post-peak decline.** The first few ramp-up months are
  trimmed before fitting, which is standard practice.
```
