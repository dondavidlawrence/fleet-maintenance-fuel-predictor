# Fleet maintenance and fuel predictor

**[Try the demo](https://donalddlawrence.com/fleet-maintenance.html)** — Flags weekly inspection priorities and fuel overspend using simulated fleet records and real EIA diesel prices.

![Fleet maintenance demo screenshot: simulated truck breakdown risk ranking and selected truck MPG and fault-code traces.](docs/live-demo-screenshot-2026-12-22.jpg)

*Live demo screenshot: simulated fleet records and model estimates, not actual breakdown risk or savings.*

A working prototype that tells a fleet's shop which trucks to check this week, and tells operations which trucks are burning more fuel than they should.

> Demo data: the 60 trucks, drivers, miles and repairs in this repo are simulated. Diesel prices are real (EIA). See "Data" below.

## Why I built this

I ran the maintenance and fuel program at my own trucking company from 2016 to 2023. Most of our maintenance spend was reactive: a truck broke down on the road, and we paid for the tow, the emergency repair and the missed load. The warning signs (fault codes, a truck running hot, extra DPF regens, MPG slipping) were usually in the data a week or two before. This project turns those signs into a short weekly inspection list and a fuel over-spend report.

## What it does

1. **Breakdown risk, next 4 weeks.** Each week, every truck gets a probability of a roadside breakdown in the next four weeks, with the two signals pushing it up most ("fault codes, last 3 weeks", "MPG drop vs truck's norm").
2. **Expected fuel economy.** For each truck-week the model predicts the MPG that truck should get for its load, speed, idle time, age and season. Actual minus expected, priced at that week's diesel, is the fuel over-spend. Driver is left out of the model on purpose, so the gap points at driver habits or a mechanical problem.
3. **Dashboard.** One self-contained page (`dashboard/index.html`): ranked truck table with reasons, a 26-week history per truck, honest test results, an inspection-list calculator with adjustable assumptions, and fuel cost charts.

## Results (2026 test weeks the models never saw)

Trained on Jan 2024 to Dec 2025, tested on Jan 5 to Nov 9, 2026. In a typical test week, 8.1% of trucks had a breakdown within the next four weeks.

| Breakdown model | ROC AUC | PR AUC | Hit rate when flagging top 10% |
|---|---|---|---|
| Gradient boosting | 0.65 | 0.28 | 25% |
| Logistic regression | 0.65 | 0.20 | 24% |
| Rule: most miles since PM | 0.57 | 0.09 | 8% |

**Inspection list.** Checking the 3 highest-risk trucks each week (skipping any checked in the last 4 weeks) put 20 of the 52 test-period breakdowns on the list in time. Picking trucks at random caught 11 on average, and "most miles since PM" caught 11.

| Trucks checked per week | Inspections | Breakdowns on list in time: model | PM rule | Random (avg of 20) |
|---|---|---|---|---|
| 2 | 90 | 15 | 8 | 6.9 |
| 3 | 135 | 20 | 11 | 11.0 |
| 4 | 180 | 24 | 18 | 14.8 |
| 6 | 270 | 30 | 19 | 21.7 |

**Does it pay?** Only under assumptions, which the dashboard lets you change: $250 per inspection, 60% of real problems found, a planned repair costing 35% of a roadside breakdown, downtime not counted. On those settings, 2 trucks a week nets about $3,800 over the test period and 6 a week loses about $14,900. The lesson is the useful part: keep the list short, because the model is sharpest on its top few trucks. Adding a dollar value for downtime days makes every list size look better.

**Calibration.** The model ranks well but runs hot at the top: the highest-risk fifth of truck-weeks averaged a 23% predicted risk and 17% actual.

**Fuel.** The expected-MPG model is off by 0.16 MPG on average in 2026 (2.2%), against 0.26 MPG for the simple baseline of each truck's own 8-week average.

**What matters most.** Recent fault codes, miles since PM, and recent breakdown history carried most of the signal. Coolant, regen and MPG-drop signals helped less than expected, partly because in the simulation only some faults show them.

## Data

| Input | Source | Real or made up |
|---|---|---|
| Weekly diesel price | U.S. Energy Information Administration, weekly retail on-highway diesel, Midwest (PADD 2), Jan 1, 2024 to Dec 7, 2026 | Real |
| Cost targets | ATRI, "An Analysis of the Operational Costs of Trucking" (2025 data, reported Jul 2026): fuel $0.482/mi, repair and maintenance $0.22/mi nationally | Real, used only to check the simulation |
| Trucks, drivers, miles, loads, fault codes, PMs, repairs, breakdowns | `src/simulate_fleet.py` | Made up |

The simulated fleet lands near the ATRI benchmarks: repair and maintenance $0.21/mi over Jan 2024 to Dec 2026, and fuel $0.50/mi in 2025 (Midwest prices, 7.3 MPG fleet average).

The diesel series was transcribed from EIA's web tables. Spot-check it against eia.gov before publishing anything built on it.

## Limits

- Results on simulated data show the pipeline works end to end. They don't prove how it would do on a real fleet: the simulator decides how much warning a fault gives, so a real fleet could be better or worse.
- The value estimate rests on assumptions, not measured shop outcomes.
- Reason codes are a simple one-feature-at-a-time method, not SHAP.

## Next steps

1. Retrain the breakdown model on real public truck data: SCANIA Component X (operational readouts and repair records from Scania trucks, CC BY 4.0, researchdata.se, version 3 published Apr 9, 2025).
2. Add downtime cost and load revenue to the value calculator.
3. Schedule a weekly run and email the inspection list to the shop.
4. Swap in a fleet's own telematics export (format in the dashboard's "Use your own fleet's data" section).

## Run it

Python 3.11 or newer.

```
pip install -r requirements.txt
python src/simulate_fleet.py      # writes data/fleet_weekly.csv
python src/train_models.py        # trains, tests, writes output/results.json
python src/build_dashboard.py     # writes dashboard/index.html
```

Open `dashboard/index.html` in a browser. Everything is seeded, so the numbers above reproduce exactly.

## Files

```
data/eia_midwest_diesel_weekly.csv   real diesel prices
data/fleet_weekly.csv                simulated fleet, 9,240 truck-weeks
src/simulate_fleet.py                fleet simulator
src/train_models.py                  features, models, evaluation
src/build_dashboard.py               builds the dashboard page
dashboard/template.html              dashboard page template
dashboard/index.html                 built dashboard
output/results.json                  every metric and table the dashboard shows
```

## Ownership and permissions

Project by Donald Lawrence. © 2026 Donald Lawrence, to the extent protected by applicable law. All rights reserved except as expressly licensed or otherwise permitted by law. Publicly available for portfolio review and exploration; sharing a link is welcome. There is no general license to reproduce, redistribute or commercialize protectable original material. Existing licenses, third-party terms, GitHub's terms and lawful uses remain unaffected. For reuse permissions or a commercial pilot, see [portfolio ownership and permissions](https://donalddlawrence.com/permissions.html).
