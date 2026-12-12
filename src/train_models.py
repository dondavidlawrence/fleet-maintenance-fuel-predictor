"""Train and evaluate the two models, then write everything the dashboard needs.

1. Breakdown risk: probability that a truck has an unplanned roadside
   breakdown in the next 4 weeks, from signals visible today.
2. Expected fuel economy: MPG a truck *should* get given its load, speed,
   idle time, season, age and duty. Actual vs expected gives fuel over-spend
   in dollars at that week's diesel price.

Evaluation is time-based: train on 2024-2025, test on 2026 weeks the models
never saw. Every number printed or written comes from this run.

Usage:  python src/train_models.py   (needs data/fleet_weekly.csv)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             mean_absolute_error, roc_auc_score)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
HORIZON = 4                       # weeks ahead for breakdown risk
TEST_START = "2026-01-01"
PM_INTERVAL_MI = 25_000
SEED = 7

RISK_FEATURES = {
    "truck_age_yrs": "Truck age",
    "odometer_k": "Odometer",
    "miles_since_pm_k": "Miles since last PM",
    "pm_overdue_k": "Miles past PM due",
    "fault_codes_1w": "Fault codes this week",
    "fault_codes_3w": "Fault codes, last 3 weeks",
    "fault_code_trend": "Fault codes rising",
    "coolant_vs_base": "Coolant temp above normal",
    "regens_vs_base": "Extra DPF regens",
    "mpg_vs_trailing": "MPG drop vs truck's norm",
    "idle_pct_4w": "Idle %, last 4 weeks",
    "harsh_per_k_4w": "Harsh events per 1,000 mi",
    "breakdowns_26w": "Breakdowns, last 26 weeks",
}
# Expected MPG for THIS truck under THIS week's conditions. Driver is left out
# on purpose, so the gap between actual and expected shows driver habits and
# mechanical problems.
FUEL_FEATURES = ["truck_code", "duty_long", "truck_age_yrs", "avg_load_lbs",
                 "avg_speed_mph", "idle_pct", "month"]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["truck_id", "week"]).copy()
    g = df.groupby("truck_id", group_keys=False)
    df["truck_age_yrs"] = pd.to_datetime(df.week).dt.year - df.model_year
    df["odometer_k"] = df.odometer / 1000
    df["miles_since_pm_k"] = df.miles_since_pm / 1000
    df["pm_overdue_k"] = (df.miles_since_pm - PM_INTERVAL_MI).clip(lower=0) / 1000
    df["fault_codes_1w"] = df.fault_codes
    df["fault_codes_3w"] = g.fault_codes.transform(lambda s: s.rolling(3, 1).sum())
    base_codes = g.fault_codes.transform(lambda s: s.shift(1).rolling(12, 4).mean())
    df["fault_code_trend"] = (df.fault_codes_3w / 3 - base_codes).fillna(0)
    base_cool = g.coolant_temp_f.transform(lambda s: s.shift(2).rolling(12, 4).median())
    df["coolant_vs_base"] = (g.coolant_temp_f.transform(lambda s: s.rolling(2, 1).mean())
                             - base_cool).fillna(0)
    base_reg = g.dpf_regens.transform(lambda s: s.shift(2).rolling(12, 4).mean())
    df["regens_vs_base"] = (g.dpf_regens.transform(lambda s: s.rolling(2, 1).mean())
                            - base_reg).fillna(0)
    base_mpg = g.mpg.transform(lambda s: s.shift(2).rolling(12, 4).median())
    df["mpg_vs_trailing"] = (g.mpg.transform(lambda s: s.rolling(2, 1).mean()) / base_mpg - 1).fillna(0)
    df["idle_pct_4w"] = g.idle_pct.transform(lambda s: s.rolling(4, 1).mean())
    h4 = g.harsh_events.transform(lambda s: s.rolling(4, 1).sum())
    m4 = g.miles.transform(lambda s: s.rolling(4, 1).sum())
    df["harsh_per_k_4w"] = (h4 / (m4 / 1000)).replace([np.inf], np.nan).fillna(0)
    df["breakdowns_26w"] = g.breakdown.transform(lambda s: s.rolling(26, 1).sum())
    # Label: any breakdown in the NEXT 4 weeks (not this week).
    fut = g.breakdown.transform(
        lambda s: s[::-1].rolling(HORIZON, 1).sum()[::-1].shift(-1))
    df["label_next4w"] = (fut > 0).astype(float)
    weeks_left = g.cumcount(ascending=False)
    df.loc[weeks_left < HORIZON, "label_next4w"] = np.nan   # label window incomplete
    df["duty_long"] = (df.duty == "Long haul").astype(int)
    df["month"] = pd.to_datetime(df.week).dt.month
    df["truck_code"] = df.truck_id.astype("category").cat.codes
    return df


def top_reasons(model, X: pd.DataFrame, baseline: pd.Series, k: int = 2) -> list[list[str]]:
    """Simple reason codes: which features, set to the fleet median one at a
    time, lower this truck's risk the most."""
    base_p = model.predict_proba(X)[:, 1]
    deltas = {}
    for col in X.columns:
        Xm = X.copy()
        Xm[col] = baseline[col]
        deltas[col] = base_p - model.predict_proba(Xm)[:, 1]
    d = pd.DataFrame(deltas, index=X.index)
    out = []
    for _, row in d.iterrows():
        cols = [c for c in row.sort_values(ascending=False).index[:k] if row[c] > 0.01]
        out.append([RISK_FEATURES[c] for c in cols])
    return out


def main() -> None:
    raw = pd.read_csv(ROOT / "data" / "fleet_weekly.csv")
    df = build_features(raw)
    feats = list(RISK_FEATURES)

    # ------------------------------------------------------------------ risk
    lab = df.dropna(subset=["label_next4w"])
    # Train rows must have their whole label window before the test period.
    train = lab[pd.to_datetime(lab.week) < pd.Timestamp(TEST_START) - pd.Timedelta(weeks=HORIZON)]
    test = lab[pd.to_datetime(lab.week) >= pd.Timestamp(TEST_START)]
    Xtr, ytr, Xte, yte = train[feats], train.label_next4w, test[feats], test.label_next4w

    gbm = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=3,
                                         min_samples_leaf=40, l2_regularization=1.0,
                                         random_state=SEED).fit(Xtr, ytr)
    logit = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(Xtr, ytr)
    p_gbm, p_log = gbm.predict_proba(Xte)[:, 1], logit.predict_proba(Xte)[:, 1]
    p_rule = test.miles_since_pm_k.values  # "most overdue for PM first" rule of thumb

    def top_k_stats(p, k_frac=0.10):
        """Flag the top k% riskiest truck-weeks each week; how many breakdowns caught?"""
        t = test.assign(p=p)
        flagged = t.groupby("week", group_keys=False).apply(
            lambda w: w.nlargest(max(1, int(round(len(w) * k_frac))), "p"), include_groups=False)
        caught = flagged.label_next4w.sum()
        return {"flagged_truck_weeks": int(len(flagged)),
                "precision": float(caught / len(flagged)),
                "recall": float(caught / t.label_next4w.sum())}

    risk_metrics = {
        "horizon_weeks": HORIZON,
        "train_rows": int(len(train)), "test_rows": int(len(test)),
        "train_weeks": f"{train.week.min()} to {train.week.max()}",
        "test_weeks": f"{test.week.min()} to {test.week.max()}",
        "test_base_rate": float(yte.mean()),
        "models": {
            "Gradient boosting": {"roc_auc": roc_auc_score(yte, p_gbm),
                                  "pr_auc": average_precision_score(yte, p_gbm),
                                  "brier": brier_score_loss(yte, p_gbm),
                                  "top10pct": top_k_stats(p_gbm)},
            "Logistic regression": {"roc_auc": roc_auc_score(yte, p_log),
                                    "pr_auc": average_precision_score(yte, p_log),
                                    "brier": brier_score_loss(yte, p_log),
                                    "top10pct": top_k_stats(p_log)},
            "Rule: most miles since PM": {"roc_auc": roc_auc_score(yte, p_rule),
                                          "pr_auc": average_precision_score(yte, p_rule),
                                          "brier": None,
                                          "top10pct": top_k_stats(p_rule)},
        },
    }
    pi = permutation_importance(gbm, Xte, yte, scoring="average_precision",
                                n_repeats=8, random_state=SEED)
    risk_metrics["importance"] = sorted(
        [{"feature": RISK_FEATURES[f], "pr_auc_drop": float(m)}
         for f, m in zip(feats, pi.importances_mean)],
        key=lambda r: -r["pr_auc_drop"])

    # Calibration table for the test set (deciles of predicted risk).
    cal = pd.DataFrame({"p": p_gbm, "y": yte.values})
    cal["bin"] = pd.qcut(cal.p, 5, labels=False, duplicates="drop")
    risk_metrics["calibration"] = [
        {"avg_predicted": float(b.p.mean()), "actual_rate": float(b.y.mean()), "n": int(len(b))}
        for _, b in cal.groupby("bin")]

    # What-if value, under stated assumptions (see README): flag top 10% each week.
    # Assumptions are knobs, not findings.
    ASSUME = {"inspection_cost": 250, "catch_rate": 0.60, "planned_vs_breakdown_cost": 0.35}
    t = test.assign(p=p_gbm)
    risk_metrics["assumptions"] = ASSUME

    # --------------------------------------------------------- current risk
    # Refit on every labeled week, then score the latest week for the dashboard.
    gbm_all = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.05, max_depth=3,
                                             min_samples_leaf=40, l2_regularization=1.0,
                                             random_state=SEED).fit(lab[feats], lab.label_next4w)
    latest_week = df.week.max()
    cur = df[df.week == latest_week].copy()
    cur["risk"] = gbm_all.predict_proba(cur[feats])[:, 1]
    cur["reasons"] = top_reasons(gbm_all, cur[feats], df[feats].median())

    # What-if: a weekly inspection list over the 2026 test period.
    # Each week, pick the 6 highest-risk trucks (10% of the fleet) that were
    # not already inspected in the last 4 weeks. A breakdown that happens
    # within 4 weeks after that truck's inspection counts as "on the list in
    # time". Each breakdown is counted once, however often its truck was listed.
    bd = raw[(raw.breakdown == 1) & (raw.week >= TEST_START)][
        ["truck_id", "week", "breakdown_cost", "downtime_days"]]
    avg_bd_cost = float(bd.breakdown_cost.mean())
    avg_downtime = float(bd.downtime_days.mean())
    test_weeks = sorted(t.week.unique())

    def run_policy(score_col: str, seed: int | None = None, k: int = 6) -> dict:
        tt = t.copy()
        if seed is not None:
            tt[score_col] = np.random.default_rng(seed).random(len(tt))
        last_insp: dict[str, int] = {}
        inspections = []
        for wi, w in enumerate(test_weeks):
            wk = tt[tt.week == w]
            wk = wk[[wi - last_insp.get(tr, -99) > HORIZON for tr in wk.truck_id]]
            for tr in wk.nlargest(k, score_col).truck_id:
                last_insp[tr] = wi
                inspections.append((tr, wi))
        wpos = {w: i for i, w in enumerate(test_weeks)}
        caught = 0
        for _, b in bd.iterrows():
            bi = wpos.get(b.week)
            if bi is None:
                continue
            if any(tr == b.truck_id and 1 <= bi - wi <= HORIZON for tr, wi in inspections):
                caught += 1
        n_bd = sum(1 for w in bd.week if w in wpos)
        return {"inspections": len(inspections), "breakdowns": n_bd, "listed_in_time": caught,
                "share_listed": caught / n_bd if n_bd else 0.0}

    t["rule"] = t.miles_since_pm_k
    value = {"avg_breakdown_cost": avg_bd_cost, "avg_downtime_days": avg_downtime,
             "list_sizes": []}
    for k in (2, 3, 4, 6):
        pm_ = run_policy("p", k=k)
        rule_ = run_policy("rule", k=k)
        rand = [run_policy("p", seed=s_, k=k)["listed_in_time"] for s_ in range(20)]
        caught = pm_["listed_in_time"]
        savings = caught * ASSUME["catch_rate"] * avg_bd_cost * (1 - ASSUME["planned_vs_breakdown_cost"])
        spend = pm_["inspections"] * ASSUME["inspection_cost"]
        value["test_breakdowns"] = pm_["breakdowns"]
        value["list_sizes"].append({
            "trucks_per_week": k, "inspections": pm_["inspections"],
            "listed_in_time_model": caught,
            "listed_in_time_pm_rule": rule_["listed_in_time"],
            "listed_in_time_random_avg": float(np.mean(rand)),
            "inspection_spend": float(spend),
            "est_breakdowns_avoided": caught * ASSUME["catch_rate"],
            "est_repair_savings": float(savings),
            "est_net": float(savings - spend),
        })
    risk_metrics["what_if"] = value

    # ------------------------------------------------------------------ fuel
    f = df[df.miles > 200].copy()
    ftr, fte = f[f.week < TEST_START], f[f.week >= TEST_START]
    fuel = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, max_depth=4,
                                         categorical_features=[0], random_state=SEED
                                         ).fit(ftr[FUEL_FEATURES], ftr.mpg)
    pred = fuel.predict(fte[FUEL_FEATURES])
    # Baseline: the truck's own average MPG over its previous 8 weeks.
    f["trail8"] = f.groupby("truck_id").mpg.transform(lambda s: s.shift(1).rolling(8, 4).mean())
    base = f.loc[fte.index, "trail8"]
    ok = base.notna()
    cost_actual = fte.diesel_usd_per_gal / fte.mpg
    cost_pred = fte.diesel_usd_per_gal / pred
    fuel_metrics = {
        "train_rows": int(len(ftr)), "test_rows": int(len(fte)),
        "mpg_mae": float(mean_absolute_error(fte.mpg, pred)),
        "mpg_mape": float(np.mean(np.abs(fte.mpg - pred) / fte.mpg)),
        "baseline_mpg_mae": float(mean_absolute_error(fte.mpg[ok], base[ok])),
        "cost_per_mile_mae": float(mean_absolute_error(cost_actual, cost_pred)),
        "fleet_mpg_test": float(fte.miles.sum() / fte.gallons.sum()),
    }

    # Over-spend: actual gallons minus expected gallons, priced at that week.
    f["expected_mpg"] = fuel.predict(f[FUEL_FEATURES])  # in-sample for 2024-25, fine for a demo view
    f["excess_gal"] = f.gallons - f.miles / f.expected_mpg
    f["excess_cost"] = f.excess_gal * f.diesel_usd_per_gal
    last4 = sorted(f.week.unique())[-4:]
    by_truck = (f[f.week.isin(last4)].groupby(["truck_id"])
                .agg(miles=("miles", "sum"), gallons=("gallons", "sum"),
                     excess_cost=("excess_cost", "sum"), expected_mpg=("expected_mpg", "mean"),
                     driver_id=("driver_id", "last"))
                .reset_index())
    by_truck["actual_mpg"] = by_truck.miles / by_truck.gallons
    by_truck["gap_pct"] = by_truck.actual_mpg / by_truck.expected_mpg - 1

    # ------------------------------------------------------------- outputs
    weekly = (raw.groupby("week")
              .agg(miles=("miles", "sum"), gallons=("gallons", "sum"), fuel_cost=("fuel_cost", "sum"),
                   diesel=("diesel_usd_per_gal", "first"), breakdowns=("breakdown", "sum"))
              .reset_index())
    weekly["fuel_cpm"] = weekly.fuel_cost / weekly.miles
    weekly["mpg"] = weekly.miles / weekly.gallons

    trucks_out = []
    hist = df.set_index("week")
    for _, r in cur.sort_values("risk", ascending=False).iterrows():
        bt = by_truck[by_truck.truck_id == r.truck_id].iloc[0]
        h = df[df.truck_id == r.truck_id].tail(26)
        trucks_out.append({
            "truck_id": r.truck_id, "duty": r.duty, "model_year": int(r.model_year),
            "driver_id": bt.driver_id, "risk": round(float(r.risk), 4), "reasons": r.reasons,
            "miles_since_pm": int(r.miles_since_pm), "odometer": int(r.odometer),
            "fault_codes_3w": int(r.fault_codes_3w),
            "actual_mpg_4w": round(float(bt.actual_mpg), 2),
            "expected_mpg_4w": round(float(bt.expected_mpg), 2),
            "excess_fuel_cost_4w": round(float(bt.excess_cost), 0),
            "history": {"week": h.week.tolist(), "mpg": h.mpg.round(2).fillna(0).tolist(),
                        "fault_codes": h.fault_codes.tolist(), "breakdown": h.breakdown.tolist(),
                        "pm": h.pm_done.tolist()},
        })

    totals = {
        "latest_week": latest_week,
        "fleet_size": int(df.truck_id.nunique()),
        "fuel_cpm_4w": float(weekly.tail(4).fuel_cost.sum() / weekly.tail(4).miles.sum()),
        "mpg_4w": float(weekly.tail(4).miles.sum() / weekly.tail(4).gallons.sum()),
        "diesel_latest": float(weekly.diesel.iloc[-1]),
        "excess_fuel_4w": float(by_truck.excess_cost.clip(lower=0).sum()),
        "rm_cpm_all": float((raw.pm_cost + raw.planned_repair_cost + raw.breakdown_cost
                             + raw.routine_maint_cost).sum() / raw.miles.sum()),
        "breakdowns_2026": int(raw[raw.week >= TEST_START].breakdown.sum()),
    }

    out = {"totals": totals, "risk_metrics": risk_metrics, "fuel_metrics": fuel_metrics,
           "weekly": weekly.round(4).to_dict(orient="list"), "trucks": trucks_out}
    (ROOT / "output").mkdir(exist_ok=True)
    (ROOT / "output" / "results.json").write_text(json.dumps(out, indent=1, default=float))

    print(json.dumps({"totals": totals, "risk": {k: v for k, v in risk_metrics.items()
                                                 if k not in ("calibration",)},
                      "fuel": fuel_metrics}, indent=1, default=float))


if __name__ == "__main__":
    main()
