"""Build a SYNTHETIC weekly dataset for a made-up 60-truck Class 8 fleet.

Nothing here comes from a real fleet. The only real inputs are:
  * EIA weekly Midwest (PADD 2) on-highway diesel prices, Jan 2024 - Dec 2026
    (data/eia_midwest_diesel_weekly.csv), used to price every gallon.
  * ATRI "An Analysis of the Operational Costs of Trucking" 2025 figures
    (fuel about $0.48/mi, repair and maintenance about $0.22/mi), used only
    to check that the simulated costs land in a believable range.

The simulator gives each truck a hidden "developing fault" process. Some
faults throw warning signs (fault codes, hotter coolant, extra DPF regens,
a dip in MPG) in the weeks before a roadside breakdown; others give no
warning at all. A preventive-maintenance (PM) visit can catch a developing
fault early. The model never sees the hidden state, only the signals a real
telematics feed and shop system would show.

Usage:  python src/simulate_fleet.py   (writes data/fleet_weekly.csv)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
N_TRUCKS = 60
PM_INTERVAL_MI = 25_000

# Component: (share of faults, weeks of warning, warns? probability,
#             planned repair cost range, breakdown repair cost range, downtime days)
COMPONENTS = {
    "Aftertreatment (DPF/DEF)": (0.30, (4, 10), 0.85, (900, 2500), (3500, 9000), (2, 5)),
    "Cooling system": (0.15, (3, 8), 0.80, (500, 1500), (2500, 7000), (2, 4)),
    "Air system / brakes": (0.18, (3, 7), 0.65, (400, 1200), (1500, 4500), (1, 3)),
    "Electrical / charging": (0.17, (2, 5), 0.55, (300, 900), (900, 2800), (1, 2)),
    "Tires / wheel end": (0.20, (2, 4), 0.45, (450, 1100), (1100, 3200), (1, 2)),
}


def load_diesel() -> pd.DataFrame:
    d = pd.read_csv(ROOT / "data" / "eia_midwest_diesel_weekly.csv", parse_dates=["week"])
    return d.sort_values("week").reset_index(drop=True)


def make_trucks(rng: np.random.Generator) -> pd.DataFrame:
    years = rng.choice(np.arange(2015, 2025), size=N_TRUCKS,
                       p=np.array([3, 4, 6, 9, 10, 11, 12, 15, 15, 15]) / 100)
    duty = rng.choice(["Long haul", "Regional"], size=N_TRUCKS, p=[0.6, 0.4])
    base_mpg = rng.normal(7.75, 0.30, N_TRUCKS) + 0.05 * (years - 2015)
    start_odo = np.clip((2024 - years) * rng.normal(105_000, 15_000, N_TRUCKS)
                        + rng.uniform(5_000, 40_000, N_TRUCKS), 8_000, None)
    # Some trucks get pushed past their PM interval more than others.
    pm_discipline = rng.beta(4, 2, N_TRUCKS)  # weekly chance of PM once due
    return pd.DataFrame({
        "truck_id": [f"T-{101 + i}" for i in range(N_TRUCKS)],
        "model_year": years,
        "duty": duty,
        "base_mpg": base_mpg,
        "odometer": start_odo.round(),
        "miles_since_pm": rng.uniform(0, PM_INTERVAL_MI, N_TRUCKS).round(),
        "pm_discipline": pm_discipline,
        "coolant_base": rng.normal(192, 3, N_TRUCKS),
        "regen_base": rng.uniform(1.0, 2.5, N_TRUCKS),
    })


def make_drivers(rng: np.random.Generator, n: int) -> pd.DataFrame:
    return pd.DataFrame({
        "driver_id": [f"D-{i + 1:03d}" for i in range(n)],
        "mpg_skill": rng.normal(1.0, 0.035, n),        # coasting, shifting, speed habits
        "idle_habit": rng.gamma(4.0, 3.0, n) + 4,       # baseline idle %
        "harsh_rate": rng.gamma(2.0, 0.6, n),          # harsh events per 1,000 mi
        "speed_habit": rng.normal(0, 2.0, n),          # mph above/below duty norm
    })


def season_factor(month: int) -> float:
    return {12: 0.935, 1: 0.925, 2: 0.94, 3: 0.97, 11: 0.965}.get(month, 1.0)


def simulate() -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    diesel = load_diesel()
    trucks = make_trucks(rng)
    drivers = make_drivers(rng, 85)
    comp_names = list(COMPONENTS)
    comp_share = np.array([COMPONENTS[c][0] for c in comp_names])

    # Initial driver assignment; next free driver used on turnover.
    assigned = list(range(N_TRUCKS))
    next_driver = N_TRUCKS

    state = [dict(fault=None, fault_weeks_left=0, fault_warns=False, fault_age=0,
                  shop_days=0, tire_low=False) for _ in range(N_TRUCKS)]
    rows = []

    for _, wk in diesel.iterrows():
        week, price = wk["week"], wk["diesel_usd_per_gal"]
        month = week.month
        holiday = (month == 12 and week.day >= 21) or (month == 11 and 22 <= week.day <= 28) \
            or (month == 7 and week.day <= 7)
        for i, t in trucks.iterrows():
            s = state[i]
            # Driver turnover (about 25% a year).
            if rng.random() < 0.005 and next_driver < len(drivers):
                assigned[i] = next_driver
                next_driver += 1
            drv = drivers.iloc[assigned[i]]
            age = week.year - t.model_year

            # ---- hidden fault process --------------------------------------
            if s["fault"] is None:
                overdue = max(0.0, t.miles_since_pm - PM_INTERVAL_MI) / 10_000
                hazard = 0.012 * (1 + 0.15 * age) * (1 + 1.5 * overdue) \
                    * (1 + 0.012 * max(0, drv.idle_habit - 12))
                if rng.random() < hazard:
                    c = rng.choice(comp_names, p=comp_share)
                    lo, hi = COMPONENTS[c][1]
                    s.update(fault=c, fault_weeks_left=int(rng.integers(lo, hi + 1)),
                             fault_warns=rng.random() < COMPONENTS[c][2], fault_age=0)

            # Slow leak / low tire pressure episodes (fuel only).
            if not s["tire_low"] and rng.random() < 0.015:
                s["tire_low"] = True
            elif s["tire_low"] and rng.random() < 0.45:
                s["tire_low"] = False

            # ---- operations this week --------------------------------------
            in_shop = min(7, s["shop_days"])
            s["shop_days"] = max(0, s["shop_days"] - 7)
            avail = (7 - in_shop) / 7
            if t.duty == "Long haul":
                miles = rng.normal(2300, 330)
                speed = rng.normal(59.5, 1.8) + drv.speed_habit
            else:
                miles = rng.normal(1650, 280)
                speed = rng.normal(50.0, 2.5) + 0.6 * drv.speed_habit
            miles = max(0.0, miles * avail * (0.72 if holiday else 1.0))
            load = float(np.clip(rng.normal(33_000, 7_500), 8_000, 45_000))
            winter = month in (12, 1, 2)
            idle = float(np.clip(drv.idle_habit + (6 if winter else 0) + rng.normal(0, 3), 3, 55))
            harsh = rng.poisson(drv.harsh_rate * miles / 1000)

            # Warning signals (only if the developing fault is a "noisy" one).
            warn = s["fault"] is not None and s["fault_warns"]
            sev = (s["fault_age"] + 1) / 4 if warn else 0.0
            codes = rng.poisson(0.30 + (2.5 * sev if warn else 0))
            coolant = t.coolant_base + rng.normal(0, 2.2)
            regens = rng.poisson(t.regen_base * (1 + 0.15 * max(0, idle - 15) / 10))
            mech_drag = 1.0
            if warn:
                if s["fault"] == "Cooling system":
                    coolant += 6.0 * sev
                if s["fault"] == "Aftertreatment (DPF/DEF)":
                    regens += rng.poisson(2.0 * sev)
                    mech_drag -= 0.03 * min(sev, 2)
                if s["fault"] in ("Air system / brakes", "Tires / wheel end"):
                    mech_drag -= 0.018 * min(sev, 2)

            # ---- fuel ------------------------------------------------------
            mpg = (t.base_mpg * (0.993 ** age) * season_factor(month)
                   * (1 - 0.028 * (load - 30_000) / 10_000)
                   * (1 - 0.017 * max(0.0, speed - 62))
                   * (1 - 0.0045 * (idle - 10))
                   * drv.mpg_skill * mech_drag * (0.975 if s["tire_low"] else 1.0)
                   * rng.normal(1, 0.022))
            mpg = float(np.clip(mpg, 4.5, 10.5))
            gallons = miles / mpg if miles > 0 else 0.0
            fuel_cost = gallons * price

            # ---- maintenance events ---------------------------------------
            pm_done = 0
            pm_cost = 0.0
            planned_repair = 0
            planned_cost = 0.0
            breakdown = 0
            breakdown_comp = ""
            breakdown_cost = 0.0
            downtime = 0
            due = t.miles_since_pm + miles >= PM_INTERVAL_MI
            if due and in_shop == 0 and rng.random() < t.pm_discipline:
                pm_done = 1
                pm_cost = rng.uniform(480, 720)
                trucks.at[i, "miles_since_pm"] = 0.0
                if s["fault"] is not None and rng.random() < 0.65:
                    lo, hi = COMPONENTS[s["fault"]][3]
                    planned_repair, planned_cost = 1, rng.uniform(lo, hi)
                    s.update(fault=None, fault_weeks_left=0, fault_age=0)
            else:
                trucks.at[i, "miles_since_pm"] = t.miles_since_pm + miles

            if s["fault"] is not None:
                s["fault_age"] += 1
                s["fault_weeks_left"] -= 1
                if s["fault_weeks_left"] <= 0:
                    c = s["fault"]
                    lo, hi = COMPONENTS[c][4]
                    dlo, dhi = COMPONENTS[c][5]
                    breakdown, breakdown_comp = 1, c
                    breakdown_cost = rng.uniform(lo, hi) + rng.uniform(350, 1400)  # repair + tow
                    downtime = int(rng.integers(dlo, dhi + 1))
                    s.update(fault=None, fault_weeks_left=0, fault_age=0, shop_days=downtime)

            # Small random sudden failures with no warning at all.
            if not breakdown and rng.random() < 0.0035:
                c = rng.choice(["Tires / wheel end", "Electrical / charging"])
                lo, hi = COMPONENTS[c][4]
                breakdown, breakdown_comp = 1, c
                breakdown_cost = rng.uniform(lo, hi) + rng.uniform(350, 1100)
                downtime = int(rng.integers(1, 3))
                s["shop_days"] = downtime

            # Routine wear items (tires, brakes, lights, fluids) between PMs.
            routine = rng.gamma(2.0, 0.072) * miles

            trucks.at[i, "odometer"] = t.odometer + miles
            rows.append({
                "week": week.date().isoformat(),
                "truck_id": t.truck_id,
                "driver_id": drv.driver_id,
                "model_year": int(t.model_year),
                "duty": t.duty,
                "odometer": round(t.odometer + miles),
                "miles": round(miles, 1),
                "avg_load_lbs": round(load),
                "avg_speed_mph": round(speed, 1),
                "idle_pct": round(idle, 1),
                "harsh_events": int(harsh),
                "fault_codes": int(codes),
                "coolant_temp_f": round(coolant, 1),
                "dpf_regens": int(regens),
                "miles_since_pm": round(trucks.at[i, "miles_since_pm"]),
                "pm_done": pm_done,
                "gallons": round(gallons, 1),
                "mpg": round(mpg, 2) if miles > 0 else np.nan,
                "diesel_usd_per_gal": price,
                "fuel_cost": round(fuel_cost, 2),
                "pm_cost": round(pm_cost, 2),
                "planned_repair": planned_repair,
                "planned_repair_cost": round(planned_cost, 2),
                "breakdown": breakdown,
                "breakdown_component": breakdown_comp,
                "breakdown_cost": round(breakdown_cost, 2),
                "downtime_days": downtime,
                "routine_maint_cost": round(routine, 2),
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = simulate()
    out = ROOT / "data" / "fleet_weekly.csv"
    df.to_csv(out, index=False)
    miles = df.miles.sum()
    rm = (df.pm_cost + df.planned_repair_cost + df.breakdown_cost + df.routine_maint_cost).sum()
    y25 = df[df.week.str.startswith("2025")]
    print(f"rows {len(df):,}  trucks {df.truck_id.nunique()}  weeks {df.week.nunique()}")
    print(f"fleet MPG {df.miles.sum() / df.gallons.sum():.2f}")
    print(f"2025 fuel $/mi {y25.fuel_cost.sum() / y25.miles.sum():.3f} (ATRI 2025 national: 0.482)")
    print(f"R&M $/mi {rm / miles:.3f} (ATRI 2025: 0.22)")
    print(f"breakdowns {df.breakdown.sum()}  per truck-year {df.breakdown.sum() / (len(df) / 52):.2f}")
    print(f"PMs {df.pm_done.sum()}  planned repairs {df.planned_repair.sum()}")
    print(df.groupby('breakdown_component').size())
