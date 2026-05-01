from __future__ import annotations

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data_raw"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
PARQUET_DIR = OUTPUT_DIR / "parquet"
TABLE_DIR = OUTPUT_DIR / "tables"
FIG_DIR = OUTPUT_DIR / "figures"
TEMP_DIR = OUTPUT_DIR / "temp"

for p in [OUTPUT_DIR, PARQUET_DIR, TABLE_DIR, FIG_DIR, TEMP_DIR]:
    p.mkdir(parents=True, exist_ok=True)


def get_paths() -> dict[str, Path]:
    return {
        "order": DATA_DIR / "order_info.csv",
        "visit": DATA_DIR / "visit_info.csv",
        "coupon": DATA_DIR / "coupon_info.csv",
        "profile": DATA_DIR / "user_profile.csv",
    }


def get_connection() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"SET temp_directory='{TEMP_DIR.as_posix()}'")
    return con


def build_views(con: duckdb.DuckDBPyConnection, paths: dict[str, Path]) -> None:
    con.execute(
        f"""
        CREATE OR REPLACE VIEW order_raw AS
        SELECT
            User_id,
            Shop_id,
            Order_id,
            Coupon_id,
            Coupon_batch_id,
            TRY_CAST(Coupon_type AS DOUBLE) AS Coupon_type,
            Coupon_category,
            BU_name,
            TRY_CAST(NULLIF(Pay_date, 'NULL') AS DATE) AS Pay_date,
            TRY_CAST(Actual_pay AS DOUBLE) AS Actual_pay,
            TRY_CAST(Reduce_amount AS DOUBLE) AS Reduce_amount
        FROM read_csv_auto('{paths["order"].as_posix()}', header=true, all_varchar=true);

        CREATE OR REPLACE VIEW visit_raw AS
        SELECT
            User_id,
            TRY_CAST(NULLIF(Visit_date, 'NULL') AS DATE) AS Visit_date
        FROM read_csv_auto('{paths["visit"].as_posix()}', header=true, all_varchar=true);

        CREATE OR REPLACE VIEW coupon_raw AS
        SELECT
            User_id,
            Coupon_id,
            Coupon_batch_id,
            TRY_CAST(Coupon_status AS DOUBLE) AS Coupon_status,
            Coupon_bu,
            TRY_CAST(Coupon_amt AS DOUBLE) AS Coupon_amt,
            TRY_CAST(NULLIF(Receive_date, 'NULL') AS DATE) AS Receive_date,
            TRY_CAST(NULLIF(Start_date, 'NULL') AS DATE) AS Start_date,
            TRY_CAST(NULLIF(End_date, 'NULL') AS DATE) AS End_date,
            TRY_CAST(Price_limit AS DOUBLE) AS Price_limit
        FROM read_csv_auto('{paths["coupon"].as_posix()}', header=true, all_varchar=true);

        CREATE OR REPLACE VIEW profile_raw AS
        SELECT
            User_id,
            TRY_CAST(gender_pred AS DOUBLE) AS gender_pred,
            TRY_CAST(age_pred AS DOUBLE) AS age_pred,
            city_rank,
            TRY_CAST(transacted_bu_count AS DOUBLE) AS transacted_bu_count,
            TRY_CAST(NULLIF(A_last_date, 'NULL') AS DATE) AS A_last_date,
            A_cnt_level,
            A_pay_level,
            TRY_CAST(NULLIF(B_last_date, 'NULL') AS DATE) AS B_last_date,
            B_cnt_level,
            B_pay_level,
            TRY_CAST(NULLIF(C_last_date, 'NULL') AS DATE) AS C_last_date,
            C_cnt_level,
            C_pay_level,
            TRY_CAST(NULLIF(D_last_date, 'NULL') AS DATE) AS D_last_date,
            D_cnt_level,
            D_pay_level,
            TRY_CAST(NULLIF(E_last_date, 'NULL') AS DATE) AS E_last_date,
            E_cnt_level,
            E_pay_level
        FROM read_csv_auto('{paths["profile"].as_posix()}', header=true, all_varchar=true);
        """
    )


def build_panel(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    con.execute(
        """
        CREATE OR REPLACE TEMP TABLE calendar_months AS
        SELECT month_start
        FROM generate_series(DATE '2023-01-01', DATE '2023-05-01', INTERVAL '1 month') AS t(month_start);

        CREATE OR REPLACE TEMP TABLE users AS
        SELECT User_id FROM profile_raw;

        CREATE OR REPLACE TEMP TABLE user_month_base AS
        SELECT
            u.User_id,
            c.month_start,
            c.month_start + INTERVAL '1 month' AS next_month_start,
            c.month_start - INTERVAL '30 day' AS pre30_start,
            c.month_start - INTERVAL '60 day' AS pre60_start
        FROM users u
        CROSS JOIN calendar_months c;

        CREATE OR REPLACE TEMP TABLE month_orders AS
        SELECT
            User_id,
            date_trunc('month', Pay_date)::DATE AS month_start,
            COUNT(*) AS orders,
            SUM(Actual_pay) AS actual_pay_sum,
            SUM(Reduce_amount) AS subsidy_sum,
            SUM(CASE WHEN COALESCE(Reduce_amount, 0) > 0 THEN 1 ELSE 0 END) AS subsidized_orders,
            SUM(CASE WHEN COALESCE(Reduce_amount, 0) = 0 THEN 1 ELSE 0 END) AS organic_orders
        FROM order_raw
        GROUP BY 1,2;

        CREATE OR REPLACE TEMP TABLE month_visits AS
        SELECT
            User_id,
            date_trunc('month', Visit_date)::DATE AS month_start,
            COUNT(*) AS visit_days
        FROM visit_raw
        GROUP BY 1,2;

        CREATE OR REPLACE TEMP TABLE month_coupons AS
        SELECT
            User_id,
            date_trunc('month', Receive_date)::DATE AS month_start,
            COUNT(*) AS coupons_received,
            AVG(Coupon_amt) AS avg_coupon_amt,
            SUM(Coupon_amt) AS coupon_amt_sum,
            AVG(Price_limit) AS avg_price_limit,
            SUM(CASE WHEN Coupon_status = 2 THEN 1 ELSE 0 END) AS coupons_used
        FROM coupon_raw
        GROUP BY 1,2;
        """
    )

    sql = """
        WITH lag_orders AS (
            SELECT
                b.User_id,
                b.month_start,
                SUM(CASE WHEN o.Pay_date >= b.pre30_start AND o.Pay_date < b.month_start THEN 1 ELSE 0 END) AS pre30_orders,
                SUM(CASE WHEN o.Pay_date >= b.pre30_start AND o.Pay_date < b.month_start THEN o.Actual_pay ELSE 0 END) AS pre30_actual_pay,
                SUM(CASE WHEN o.Pay_date >= b.pre30_start AND o.Pay_date < b.month_start THEN o.Reduce_amount ELSE 0 END) AS pre30_subsidy,
                SUM(CASE WHEN o.Pay_date >= b.pre60_start AND o.Pay_date < b.month_start THEN 1 ELSE 0 END) AS pre60_orders,
                SUM(CASE WHEN o.Pay_date >= b.pre60_start AND o.Pay_date < b.month_start THEN o.Actual_pay ELSE 0 END) AS pre60_actual_pay,
                SUM(CASE WHEN o.Pay_date >= b.pre60_start AND o.Pay_date < b.month_start THEN o.Reduce_amount ELSE 0 END) AS pre60_subsidy
            FROM user_month_base b
            LEFT JOIN order_raw o ON b.User_id = o.User_id
            GROUP BY 1,2
        ),
        lag_visits AS (
            SELECT
                b.User_id,
                b.month_start,
                COUNT(DISTINCT CASE WHEN v.Visit_date >= b.pre30_start AND v.Visit_date < b.month_start THEN v.Visit_date END) AS pre30_visit_days,
                COUNT(DISTINCT CASE WHEN v.Visit_date >= b.pre60_start AND v.Visit_date < b.month_start THEN v.Visit_date END) AS pre60_visit_days
            FROM user_month_base b
            LEFT JOIN visit_raw v ON b.User_id = v.User_id
            GROUP BY 1,2
        ),
        lag_coupons AS (
            SELECT
                b.User_id,
                b.month_start,
                SUM(CASE WHEN c.Receive_date >= b.pre30_start AND c.Receive_date < b.month_start THEN 1 ELSE 0 END) AS pre30_coupons_received,
                SUM(CASE WHEN c.Receive_date >= b.pre30_start AND c.Receive_date < b.month_start AND c.Coupon_status = 2 THEN 1 ELSE 0 END) AS pre30_coupons_used,
                SUM(CASE WHEN c.Receive_date >= b.pre60_start AND c.Receive_date < b.month_start THEN 1 ELSE 0 END) AS pre60_coupons_received
            FROM user_month_base b
            LEFT JOIN coupon_raw c ON b.User_id = c.User_id
            GROUP BY 1,2
        )
        SELECT
            b.User_id,
            b.month_start,
            p.gender_pred,
            p.age_pred,
            p.city_rank,
            p.transacted_bu_count,
            p.A_last_date,
            p.A_cnt_level, p.A_pay_level,
            p.B_last_date,
            p.B_cnt_level, p.B_pay_level,
            p.C_last_date,
            p.C_cnt_level, p.C_pay_level,
            p.D_last_date,
            p.D_cnt_level, p.D_pay_level,
            p.E_last_date,
            p.E_cnt_level, p.E_pay_level,
            COALESCE(om.orders, 0) AS month_orders,
            COALESCE(om.actual_pay_sum, 0) AS month_actual_pay,
            COALESCE(om.subsidy_sum, 0) AS month_subsidy,
            COALESCE(om.subsidized_orders, 0) AS month_subsidized_orders,
            COALESCE(om.organic_orders, 0) AS month_organic_orders,
            COALESCE(vm.visit_days, 0) AS month_visit_days,
            COALESCE(cm.coupons_received, 0) AS coupons_received,
            COALESCE(cm.coupons_used, 0) AS coupons_used,
            COALESCE(cm.avg_coupon_amt, 0) AS avg_coupon_amt,
            COALESCE(cm.coupon_amt_sum, 0) AS coupon_amt_sum,
            COALESCE(cm.avg_price_limit, 0) AS avg_price_limit,
            COALESCE(om_next.orders, 0) AS next_orders,
            COALESCE(om_next.actual_pay_sum, 0) AS next_actual_pay,
            COALESCE(om_next.subsidy_sum, 0) AS next_subsidy,
            COALESCE(om_next.subsidized_orders, 0) AS next_subsidized_orders,
            COALESCE(om_next.organic_orders, 0) AS next_organic_orders,
            COALESCE(vm_next.visit_days, 0) AS next_visit_days,
            COALESCE(lo.pre30_orders, 0) AS pre30_orders,
            COALESCE(lo.pre30_actual_pay, 0) AS pre30_actual_pay,
            COALESCE(lo.pre30_subsidy, 0) AS pre30_subsidy,
            COALESCE(lo.pre60_orders, 0) AS pre60_orders,
            COALESCE(lo.pre60_actual_pay, 0) AS pre60_actual_pay,
            COALESCE(lo.pre60_subsidy, 0) AS pre60_subsidy,
            COALESCE(lv.pre30_visit_days, 0) AS pre30_visit_days,
            COALESCE(lv.pre60_visit_days, 0) AS pre60_visit_days,
            COALESCE(lc.pre30_coupons_received, 0) AS pre30_coupons_received,
            COALESCE(lc.pre30_coupons_used, 0) AS pre30_coupons_used,
            COALESCE(lc.pre60_coupons_received, 0) AS pre60_coupons_received
        FROM user_month_base b
        LEFT JOIN profile_raw p ON b.User_id = p.User_id
        LEFT JOIN month_orders om ON b.User_id = om.User_id AND b.month_start = om.month_start
        LEFT JOIN month_visits vm ON b.User_id = vm.User_id AND b.month_start = vm.month_start
        LEFT JOIN month_coupons cm ON b.User_id = cm.User_id AND b.month_start = cm.month_start
        LEFT JOIN month_orders om_next ON b.User_id = om_next.User_id AND b.next_month_start = om_next.month_start
        LEFT JOIN month_visits vm_next ON b.User_id = vm_next.User_id AND b.next_month_start = vm_next.month_start
        LEFT JOIN lag_orders lo ON b.User_id = lo.User_id AND b.month_start = lo.month_start
        LEFT JOIN lag_visits lv ON b.User_id = lv.User_id AND b.month_start = lv.month_start
        LEFT JOIN lag_coupons lc ON b.User_id = lc.User_id AND b.month_start = lc.month_start
    """
    panel = con.execute(sql).df()
    panel["month_start"] = pd.to_datetime(panel["month_start"])
    return panel


def enrich_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    df = panel.copy()
    df["coupon_use_rate"] = np.where(df["coupons_received"] > 0, df["coupons_used"] / df["coupons_received"], 0.0)
    df["next_net_gmv"] = df["next_actual_pay"] + df["next_subsidy"]
    df["next_organic_share"] = np.where(df["next_orders"] > 0, df["next_organic_orders"] / df["next_orders"], 0.0)
    df["treat_any_coupon"] = (df["coupons_received"] > 0).astype(int)
    thresh = int(max(2, df.loc[df["coupons_received"] > 0, "coupons_received"].quantile(0.75)))
    df["treat_high_freq"] = (df["coupons_received"] >= thresh).astype(int)
    df["fatigue_ratio"] = np.where(df["pre30_coupons_received"] > 0, df["pre30_coupons_used"] / df["pre30_coupons_received"], 0.0)
    for bu in ["A", "B", "C", "D", "E"]:
        last_col = f"{bu}_last_date"
        recency_col = f"{bu}_recency_days"
        if last_col in df.columns:
            last_date = pd.to_datetime(df[last_col], errors="coerce")
            recency = (df["month_start"] - last_date).dt.days
            df[recency_col] = recency.where(recency >= 0, np.nan).fillna(9999)
    df = df.sort_values(["User_id", "month_start"]).reset_index(drop=True)
    df["prev_orders"] = df.groupby("User_id")["month_orders"].shift(1).fillna(0)
    df["prev_net_gmv"] = (df.groupby("User_id")["month_actual_pay"].shift(1).fillna(0) +
                          df.groupby("User_id")["month_subsidy"].shift(1).fillna(0))
    df["prev_organic_share"] = np.where(
        df.groupby("User_id")["month_orders"].shift(1).fillna(0) > 0,
        df.groupby("User_id")["month_organic_orders"].shift(1).fillna(0) / df.groupby("User_id")["month_orders"].shift(1).fillna(0),
        0.0,
    )
    return df, thresh


def get_feature_lists(include_post_treatment: bool = False) -> tuple[list[str], list[str]]:
    """Return model features.

    The default list is intentionally restricted to variables observable before
    the focal month's coupon exposure. This avoids post-treatment leakage in
    AIPW/uplift models. Set ``include_post_treatment=True`` only for descriptive
    prediction tasks, not causal effect estimation.
    """
    num = [
        "gender_pred", "age_pred", "transacted_bu_count",
        "pre30_orders", "pre30_actual_pay", "pre30_subsidy",
        "pre60_orders", "pre60_actual_pay", "pre60_subsidy",
        "pre30_visit_days", "pre60_visit_days",
        "pre30_coupons_received", "pre30_coupons_used", "pre60_coupons_received",
        "fatigue_ratio",
        "A_recency_days", "B_recency_days", "C_recency_days", "D_recency_days", "E_recency_days",
    ]
    if include_post_treatment:
        num.extend([
            "month_orders", "month_actual_pay", "month_subsidy",
            "month_subsidized_orders", "month_organic_orders", "month_visit_days",
            "coupons_used", "avg_coupon_amt", "coupon_amt_sum", "avg_price_limit",
        ])
    cat = ["city_rank", "A_cnt_level", "A_pay_level", "B_cnt_level", "B_pay_level", "C_cnt_level", "C_pay_level",
           "D_cnt_level", "D_pay_level", "E_cnt_level", "E_pay_level", "month_start"]
    return num, cat


def _preprocessor(num: list[str], cat: list[str]) -> ColumnTransformer:
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median"))]), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat),
    ])


def aipw_estimate(df: pd.DataFrame, treatment: str, outcome: str, num: list[str], cat: list[str]) -> tuple[float, pd.DataFrame]:
    """Deprecated in-sample AIPW helper kept for exploratory notebooks.

    Do not use this for the formal report: it fits propensity and outcome
    nuisance models on the same rows it scores. The production pipeline uses
    run_project_pipeline.crossfit_aipw_with_bootstrap instead, with out-of-fold
    nuisance predictions and User_id cluster bootstrap confidence intervals.
    """
    work = df.copy()
    work["month_start"] = work["month_start"].dt.strftime("%Y-%m")
    X = work[num + cat]
    t = work[treatment].astype(int)
    y = work[outcome].astype(float)

    prop = Pipeline([("prep", _preprocessor(num, cat)), ("clf", HistGradientBoostingClassifier(max_depth=6, max_iter=200, random_state=42))])
    prop.fit(X, t)
    e = np.clip(prop.predict_proba(X)[:, 1], 0.02, 0.98)

    mu1_model = Pipeline([("prep", _preprocessor(num, cat)), ("reg", HistGradientBoostingRegressor(max_depth=6, max_iter=200, random_state=42))])
    mu0_model = Pipeline([("prep", _preprocessor(num, cat)), ("reg", HistGradientBoostingRegressor(max_depth=6, max_iter=200, random_state=42))])
    mu1_model.fit(X.loc[t == 1], y.loc[t == 1])
    mu0_model.fit(X.loc[t == 0], y.loc[t == 0])
    mu1 = mu1_model.predict(X)
    mu0 = mu0_model.predict(X)
    cate = mu1 - mu0
    aipw = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e)

    work[f"cate_{outcome}"] = cate
    work[f"aipw_{outcome}"] = aipw
    return float(aipw.mean()), work


def twfe_effect(df: pd.DataFrame, outcome: str, treatment: str, controls: list[str]) -> pd.Series:
    work = df.copy()
    work["month_id"] = work["month_start"].dt.strftime("%Y-%m")
    cols = [outcome, treatment] + controls
    for col in cols:
        user_mean = work.groupby("User_id")[col].transform("mean")
        time_mean = work.groupby("month_id")[col].transform("mean")
        grand_mean = work[col].mean()
        work[col + "_dm"] = work[col] - user_mean - time_mean + grand_mean

    X = work[[treatment + "_dm"] + [c + "_dm" for c in controls]]
    X = sm.add_constant(X)
    y = work[outcome + "_dm"]
    result = sm.OLS(y, X).fit(cov_type="HC3")
    return pd.Series({
        "coef": result.params[treatment + "_dm"],
        "std_err": result.bse[treatment + "_dm"],
        "p_value": result.pvalues[treatment + "_dm"],
        "nobs": result.nobs,
    })


def uplift_table(df: pd.DataFrame, cate_col: str) -> pd.DataFrame:
    work = df.copy()
    work["uplift_decile"] = pd.qcut(work[cate_col], 10, labels=False, duplicates="drop") + 1
    out = work.groupby("uplift_decile").agg(
        rows=("User_id", "count"),
        treated_rate=("treat_any_coupon", "mean"),
        avg_predicted_uplift=(cate_col, "mean"),
        avg_realized_gmv=("next_net_gmv", "mean"),
        avg_coupon_cost=("coupon_amt_sum", "mean"),
    ).reset_index().sort_values("uplift_decile", ascending=False)
    out["predicted_roi"] = np.where(out["avg_coupon_cost"] > 0, out["avg_predicted_uplift"] / out["avg_coupon_cost"], np.nan)
    return out


def logistic_uplift(df: pd.DataFrame, treatment: str, outcome: str, num: list[str], cat: list[str]) -> pd.DataFrame:
    work = df.copy()
    work["month_start"] = work["month_start"].dt.strftime("%Y-%m")
    X = work[num + cat]
    t = work[treatment].astype(int)
    y = work[outcome].astype(int)

    # 逻辑回归对特征尺度更敏感，这里单独加标准化，
    # 并使用更适合高维稀疏特征的 saga 求解器来提升收敛稳定性。
    uplift_prep = ColumnTransformer([
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("oh", OneHotEncoder(handle_unknown="ignore")),
        ]), cat),
    ])

    treated_model = Pipeline([
        ("prep", uplift_prep),
        ("logit", LogisticRegression(max_iter=3000, C=0.5, solver="saga", penalty="l2", n_jobs=-1)),
    ])
    control_model = Pipeline([
        ("prep", uplift_prep),
        ("logit", LogisticRegression(max_iter=3000, C=0.5, solver="saga", penalty="l2", n_jobs=-1)),
    ])
    treated_model.fit(X.loc[t == 1], y.loc[t == 1])
    control_model.fit(X.loc[t == 0], y.loc[t == 0])
    work["uplift_prob"] = treated_model.predict_proba(X)[:, 1] - control_model.predict_proba(X)[:, 1]
    return work
