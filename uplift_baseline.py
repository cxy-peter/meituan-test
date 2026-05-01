"""Uplift baseline for the Meituan subsidy project.

Outputs:
- outputs/tables/uplift_panel_scores.csv: user-month OOF T/X/DR learner scores
  plus AIPW pseudo-outcomes.
- outputs/tables/uplift_user_cate.csv: User_id-level CATE for GMV/orders.
- outputs/tables/uplift_decile_roi.csv: decile ROI proxy and cumulative gain.
- outputs/figures/fig7_qini.png
- outputs/figures/fig8_uplift_decile.png

The modeling feature set is intentionally restricted to
analysis_lib.get_feature_lists(include_post_treatment=False).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.model_selection import GroupKFold


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analysis_lib import get_feature_lists  # noqa: E402


PANEL_PATH = PROJECT_ROOT / "outputs" / "parquet" / "user_month_panel_base.pkl"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
FIG_DIR = PROJECT_ROOT / "outputs" / "figures"
OUTCOMES = {
    "gmv": "next_net_gmv",
    "orders": "next_orders",
}


def _prepare_features(df: pd.DataFrame, num: list[str], cat: list[str]) -> pd.DataFrame:
    x = df[num + cat].copy()
    for col in num:
        x[col] = pd.to_numeric(x[col], errors="coerce").astype("float32")
    for col in cat:
        if np.issubdtype(x[col].dtype, np.datetime64):
            x[col] = pd.to_datetime(x[col]).dt.strftime("%Y-%m")
        x[col] = x[col].astype("string").fillna("__missing__").astype("category")
    return x


def _reg(seed: int, n_estimators: int) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=120,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=seed,
        verbosity=-1,
    )


def _clf(seed: int, n_estimators: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=n_estimators,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=120,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        n_jobs=-1,
        random_state=seed,
        verbosity=-1,
    )


def _group_kfold(n_splits: int, seed: int):
    try:
        return GroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    except TypeError:
        return GroupKFold(n_splits=n_splits)


def fit_oof(
    df: pd.DataFrame,
    x: pd.DataFrame,
    treatment: str,
    outcomes: dict[str, str],
    n_splits: int,
    n_estimators: int,
    seed: int,
) -> pd.DataFrame:
    n = len(df)
    t_all = df[treatment].astype(int).to_numpy()
    groups = df["User_id"].to_numpy()
    out = df[["User_id", "month_start", treatment, "coupon_amt_sum"] + list(outcomes.values())].copy()
    out["month_start"] = pd.to_datetime(out["month_start"]).dt.strftime("%Y-%m-%d")

    for key in outcomes:
        out[f"mu1_{key}"] = np.nan
        out[f"mu0_{key}"] = np.nan
        out[f"cate_t_{key}"] = np.nan
        out[f"cate_x_{key}"] = np.nan
        out[f"cate_dr_{key}"] = np.nan
        out[f"aipw_pseudo_{key}"] = np.nan
    out["propensity"] = np.nan

    splitter = _group_kfold(n_splits, seed)
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, groups=groups), start=1):
        print(f"[fold {fold}/{n_splits}] train={len(train_idx):,} test={len(test_idx):,}", flush=True)
        x_train = x.iloc[train_idx]
        x_test = x.iloc[test_idx]
        t_train = t_all[train_idx]
        t_test = t_all[test_idx]

        prop = _clf(seed + fold, n_estimators)
        prop.fit(x_train, t_train)
        e_train = np.clip(prop.predict_proba(x_train)[:, 1], 0.02, 0.98)
        e_test = np.clip(prop.predict_proba(x_test)[:, 1], 0.02, 0.98)
        out.iloc[test_idx, out.columns.get_loc("propensity")] = e_test

        train_treated = t_train == 1
        train_control = ~train_treated
        if train_treated.sum() == 0 or train_control.sum() == 0:
            raise RuntimeError(f"Fold {fold} has an empty treatment arm.")

        for key, outcome in outcomes.items():
            y_train = df[outcome].astype(float).to_numpy()[train_idx]
            y_test = df[outcome].astype(float).to_numpy()[test_idx]

            mu1_model = _reg(seed + 100 + fold, n_estimators)
            mu0_model = _reg(seed + 200 + fold, n_estimators)
            mu1_model.fit(x_train.iloc[train_treated], y_train[train_treated])
            mu0_model.fit(x_train.iloc[train_control], y_train[train_control])

            mu1_train = mu1_model.predict(x_train)
            mu0_train = mu0_model.predict(x_train)
            mu1_test = mu1_model.predict(x_test)
            mu0_test = mu0_model.predict(x_test)
            cate_t_test = mu1_test - mu0_test

            d1 = y_train[train_treated] - mu0_train[train_treated]
            d0 = mu1_train[train_control] - y_train[train_control]
            tau1_model = _reg(seed + 300 + fold, n_estimators)
            tau0_model = _reg(seed + 400 + fold, n_estimators)
            tau1_model.fit(x_train.iloc[train_treated], d1)
            tau0_model.fit(x_train.iloc[train_control], d0)
            tau1_test = tau1_model.predict(x_test)
            tau0_test = tau0_model.predict(x_test)
            cate_x_test = e_test * tau0_test + (1.0 - e_test) * tau1_test

            pseudo_train = (
                mu1_train
                - mu0_train
                + t_train * (y_train - mu1_train) / e_train
                - (1 - t_train) * (y_train - mu0_train) / (1 - e_train)
            )
            pseudo_test = (
                mu1_test
                - mu0_test
                + t_test * (y_test - mu1_test) / e_test
                - (1 - t_test) * (y_test - mu0_test) / (1 - e_test)
            )
            dr_model = _reg(seed + 500 + fold, n_estimators)
            dr_model.fit(x_train, pseudo_train)
            cate_dr_test = dr_model.predict(x_test)

            out.iloc[test_idx, out.columns.get_loc(f"mu1_{key}")] = mu1_test
            out.iloc[test_idx, out.columns.get_loc(f"mu0_{key}")] = mu0_test
            out.iloc[test_idx, out.columns.get_loc(f"cate_t_{key}")] = cate_t_test
            out.iloc[test_idx, out.columns.get_loc(f"cate_x_{key}")] = cate_x_test
            out.iloc[test_idx, out.columns.get_loc(f"cate_dr_{key}")] = cate_dr_test
            out.iloc[test_idx, out.columns.get_loc(f"aipw_pseudo_{key}")] = pseudo_test

    if out.isna().any().any():
        missing = out.columns[out.isna().any()].tolist()
        raise RuntimeError(f"OOF output contains missing values in {missing}")
    return out


def make_user_cate(panel_scores: pd.DataFrame) -> pd.DataFrame:
    treated_cost = panel_scores["coupon_amt_sum"].where(panel_scores["treat_any_coupon"] == 1, np.nan)
    tmp = panel_scores.assign(treated_coupon_cost=treated_cost)
    user = tmp.groupby("User_id", as_index=False).agg(
        CATE_gmv=("cate_dr_gmv", "mean"),
        CATE_orders=("cate_dr_orders", "mean"),
        CATE_gmv_t_learner=("cate_t_gmv", "mean"),
        CATE_gmv_x_learner=("cate_x_gmv", "mean"),
        AIPW_pseudo_gmv=("aipw_pseudo_gmv", "mean"),
        AIPW_pseudo_orders=("aipw_pseudo_orders", "mean"),
        avg_treated_coupon_cost=("treated_coupon_cost", "mean"),
        total_coupon_cost=("coupon_amt_sum", "sum"),
        treated_months=("treat_any_coupon", "sum"),
        observed_months=("treat_any_coupon", "count"),
    )
    user["avg_treated_coupon_cost"] = user["avg_treated_coupon_cost"].fillna(0.0)
    user["treatment_rate"] = user["treated_months"] / user["observed_months"]
    return user.sort_values("CATE_gmv", ascending=False)


def make_decile_roi(user: pd.DataFrame) -> pd.DataFrame:
    work = user.copy()
    work["uplift_decile"] = pd.qcut(
        work["CATE_gmv"].rank(method="first"),
        10,
        labels=False,
        duplicates="drop",
    ) + 1
    dec = (
        work.groupby("uplift_decile", as_index=False)
        .agg(
            users=("User_id", "count"),
            avg_cate=("CATE_gmv", "mean"),
            avg_cate_orders=("CATE_orders", "mean"),
            avg_treated_coupon_cost=("avg_treated_coupon_cost", "mean"),
            total_coupon_cost=("total_coupon_cost", "sum"),
            treatment_rate=("treatment_rate", "mean"),
        )
        .sort_values("uplift_decile", ascending=False)
        .reset_index(drop=True)
    )
    dec["roi_proxy"] = np.where(
        dec["avg_treated_coupon_cost"] > 0,
        dec["avg_cate"] / dec["avg_treated_coupon_cost"],
        np.nan,
    )
    dec["decile_gain"] = dec["avg_cate"] * dec["users"]
    total_positive = dec["decile_gain"].clip(lower=0).sum()
    dec["cumulative_gain"] = dec["decile_gain"].cumsum()
    dec["cumulative_gain_share"] = np.where(total_positive > 0, dec["cumulative_gain"] / total_positive, np.nan)
    dec["budget_share"] = dec["total_coupon_cost"] / dec["total_coupon_cost"].sum()
    return dec


def plot_outputs(panel_scores: pd.DataFrame, user: pd.DataFrame, dec: pd.DataFrame) -> None:
    plt.rcParams["font.family"] = ["Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    # Qini-style curves: sort by T/X/DR CATE, compute gain with the same AIPW pseudo-outcome.
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    curve_specs = [
        ("CATE_gmv_t_learner", "T-learner ranking", "#F28C28"),
        ("CATE_gmv_x_learner", "X-learner ranking", "#2E8B57"),
        ("CATE_gmv", "DR-learner ranking", "#1F3A5F"),
    ]
    random_gain = None
    qini_scores: dict[str, float] = {}
    for col, label, color in curve_specs:
        q = user.sort_values(col, ascending=False).reset_index(drop=True)
        x_share = (np.arange(len(q)) + 1) / len(q)
        cum_gain = q["AIPW_pseudo_gmv"].cumsum()
        if random_gain is None:
            random_gain = x_share * q["AIPW_pseudo_gmv"].sum()
        qini_scores[col] = float((cum_gain - random_gain).max())
        ax.plot(x_share, cum_gain, color=color, lw=2.2, label=label)
    ax.plot(x_share, random_gain, color="#B0B0B0", lw=1.8, ls="--", label="Random targeting")
    ax.axhline(0, color="#2B2B2B", lw=0.7)
    ax.set_xlabel("Targeted user share")
    ax.set_ylabel("Cumulative AIPW pseudo gain")
    ax.set_title("Qini-style cumulative gain by T/X/DR CATE rankings", fontweight="bold")
    ax.grid(axis="both", ls=":", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False)
    fig.savefig(FIG_DIR / "fig7_qini.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    d = dec.sort_values("uplift_decile")
    fig, ax1 = plt.subplots(figsize=(8.8, 4.8))
    bars = ax1.bar(d["uplift_decile"].astype(str), d["avg_cate"], color="#FFD100", edgecolor="#2B2B2B", linewidth=0.8)
    ax1.set_xlabel("Uplift decile (10 = highest predicted CATE)")
    ax1.set_ylabel("Avg CATE GMV")
    ax1.axhline(0, color="#2B2B2B", lw=0.7)
    for bar, val in zip(bars, d["avg_cate"]):
        ax1.text(bar.get_x() + bar.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom" if val >= 0 else "top", fontsize=8)
    ax2 = ax1.twinx()
    ax2.plot(d["uplift_decile"].astype(str), d["roi_proxy"], color="#C8102E", marker="o", lw=2.0, label="ROI proxy")
    ax2.set_ylabel("ROI proxy")
    ax1.set_title("Uplift decile: predicted increment and ROI proxy", fontweight="bold")
    ax1.grid(axis="y", ls=":", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    fig.savefig(FIG_DIR / "fig8_uplift_decile.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_uplift_summary(user: pd.DataFrame, dec: pd.DataFrame) -> dict[str, float]:
    total_gain = dec["decile_gain"].clip(lower=0).sum()
    total_budget = dec["total_coupon_cost"].sum()
    top30 = dec[dec["uplift_decile"] >= 8]
    bottom40 = dec[dec["uplift_decile"] <= 4]

    summary = {
        "n_users": int(user["User_id"].nunique()),
        "n_deciles": int(dec["uplift_decile"].nunique()),
        "top30_gain_share": float(top30["decile_gain"].sum() / total_gain),
        "top30_budget_share": float(top30["total_coupon_cost"].sum() / total_budget),
        "bottom40_gain_share": float(bottom40["decile_gain"].sum() / total_gain),
        "bottom40_budget_share": float(bottom40["total_coupon_cost"].sum() / total_budget),
    }

    x_share = (np.arange(len(user)) + 1) / len(user)
    random_gain = x_share * user["AIPW_pseudo_gmv"].sum()
    for col, key in [
        ("CATE_gmv_t_learner", "qini_gain_t_learner"),
        ("CATE_gmv_x_learner", "qini_gain_x_learner"),
        ("CATE_gmv", "qini_gain_dr_learner"),
    ]:
        q = user.sort_values(col, ascending=False).reset_index(drop=True)
        cum_gain = q["AIPW_pseudo_gmv"].cumsum()
        summary[key] = float((cum_gain - random_gain).max())
        summary[key.replace("qini_gain", "auuc")] = float((np.trapezoid(cum_gain - random_gain, x_share) if hasattr(np, "trapezoid") else np.trapz(cum_gain - random_gain, x_share)))

    out_path = TABLE_DIR / "uplift_summary.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--n-estimators", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading panel: {PANEL_PATH}", flush=True)
    df = pd.read_pickle(PANEL_PATH)
    num, cat = get_feature_lists(include_post_treatment=False)
    missing = [c for c in num + cat + ["User_id", "treat_any_coupon", "coupon_amt_sum"] + list(OUTCOMES.values()) if c not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    print("Preparing safe features from analysis_lib.get_feature_lists()", flush=True)
    x = _prepare_features(df, num, cat)
    panel_scores = fit_oof(
        df=df,
        x=x,
        treatment="treat_any_coupon",
        outcomes=OUTCOMES,
        n_splits=args.n_splits,
        n_estimators=args.n_estimators,
        seed=args.seed,
    )
    user = make_user_cate(panel_scores)
    dec = make_decile_roi(user)
    plot_outputs(panel_scores, user, dec)
    summary = write_uplift_summary(user, dec)

    panel_path = TABLE_DIR / "uplift_panel_scores.csv"
    user_path = TABLE_DIR / "uplift_user_cate.csv"
    dec_path = TABLE_DIR / "uplift_decile_roi.csv"
    panel_scores.to_csv(panel_path, index=False, encoding="utf-8-sig")
    user.to_csv(user_path, index=False, encoding="utf-8-sig")
    dec.to_csv(dec_path, index=False, encoding="utf-8-sig")

    print(f"Wrote {panel_path}", flush=True)
    print(f"Wrote {user_path}", flush=True)
    print(f"Wrote {dec_path}", flush=True)
    print(f"Wrote {TABLE_DIR / 'uplift_summary.json'}", flush=True)
    print(f"Wrote {FIG_DIR / 'fig7_qini.png'}", flush=True)
    print(f"Wrote {FIG_DIR / 'fig8_uplift_decile.png'}", flush=True)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    print(dec.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()

