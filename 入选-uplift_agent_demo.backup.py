from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import webbrowser

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
PARQUET_DIR = OUTPUT_DIR / "parquet"
DEMO_DIR = OUTPUT_DIR / "demo"

FULL_SCORE_PATH = TABLE_DIR / "user_latest_policy_scores.csv"
TOP_SCORE_PATH = TABLE_DIR / "top_user_recommendations.csv"
MONTH_SCORE_CSV_PATH = TABLE_DIR / "user_month_policy_scores.csv"
OFFLINE_EVAL_PATH = TABLE_DIR / "policy_action_offline_eval.csv"
MONTH_SCORE_CACHE = PARQUET_DIR / "user_month_policy_scores.pkl"

DEMO_SUMMARY_PATH = DEMO_DIR / "policy_demo_summary.json"
DEMO_USERS_PATH = DEMO_DIR / "policy_demo_top_users.json"
DEMO_HTML_PATH = DEMO_DIR / "policy_demo.html"


@dataclass(frozen=True)
class SourceSpec:
    path: Path
    label: str


SOURCE_CANDIDATES = [
    SourceSpec(PARQUET_DIR / "user_month_panel_with_effects_v2.pkl", "with_effects_v2"),
    SourceSpec(PARQUET_DIR / "user_month_panel_with_effects.pkl", "with_effects_v1"),
]


def load_effect_panel() -> tuple[pd.DataFrame, str]:
    for spec in SOURCE_CANDIDATES:
        if spec.path.exists():
            df = pd.read_pickle(spec.path)
            return df.copy(), spec.label
    searched = ", ".join(str(spec.path) for spec in SOURCE_CANDIDATES)
    raise FileNotFoundError(f"No effect panel cache found. Checked: {searched}")


def safe_qcut(series: pd.Series, buckets: int, labels: list[int] | list[str]) -> pd.Series:
    ranked = series.rank(method="first")
    return pd.qcut(ranked, q=buckets, labels=labels, duplicates="drop")


def percentile_rank(series: pd.Series) -> pd.Series:
    filled = series.fillna(series.median() if not series.dropna().empty else 0.0)
    return filled.rank(method="average", pct=True)


def coupon_bucket(series: pd.Series) -> pd.Series:
    bins = [-0.1, 0, 5, 10, 20, 50, np.inf]
    labels = ["0", "1-5", "6-10", "11-20", "21-50", "50+"]
    return pd.cut(series.fillna(0), bins=bins, labels=labels)


def build_reason_tags(row: pd.Series) -> str:
    tags: list[str] = []
    if row["uplift_decile"] >= 8:
        tags.append("高增量")
    elif row["uplift_decile"] <= 3:
        tags.append("低增量")

    if row.get("profit_tier", "") == "high":
        tags.append("高利润代理")
    elif row.get("profit_tier", "") == "low":
        tags.append("利润承压")

    if row.get("coupon_pressure", "") in {"21-50", "50+"}:
        tags.append("高频领券")
    elif row.get("coupon_pressure", "") == "0":
        tags.append("低券暴露")

    if row.get("activity_tier", "") == "high":
        tags.append("高活跃")
    elif row.get("activity_tier", "") == "low":
        tags.append("低活跃")

    if row.get("city_rank") in {"S", "A"}:
        tags.append("高线城市")

    return " / ".join(tags) if tags else "中性"


def prepare_scores(df: pd.DataFrame, source_label: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = df.copy()
    work["month_start"] = pd.to_datetime(work["month_start"])
    max_month = work["month_start"].max()

    if "next_net_gmv" not in work.columns and {"next_actual_pay", "next_subsidy"}.issubset(work.columns):
        work["next_net_gmv"] = work["next_actual_pay"] + work["next_subsidy"]
    if "next_has_order" not in work.columns and "next_orders" in work.columns:
        work["next_has_order"] = (work["next_orders"] > 0).astype(int)
    if "treat_any_coupon" not in work.columns and "coupons_received" in work.columns:
        work["treat_any_coupon"] = (work["coupons_received"] > 0).astype(int)

    if "uplift_prob" not in work.columns:
        raise KeyError("Expected uplift_prob in effect panel cache.")
    if "cate_next_net_gmv" not in work.columns:
        raise KeyError("Expected cate_next_net_gmv in effect panel cache.")

    if "cate_incremental_profit_proxy" not in work.columns:
        coupon_cost = work["coupon_amt_sum"] if "coupon_amt_sum" in work.columns else 0.0
        work["cate_incremental_profit_proxy"] = work["cate_next_net_gmv"] - coupon_cost

    if "uplift_decile" not in work.columns:
        work["uplift_decile"] = safe_qcut(work["uplift_prob"], 10, list(range(1, 11))).astype(int)

    if "uplift_segment" not in work.columns:
        work["uplift_segment"] = safe_qcut(
            work["uplift_prob"],
            3,
            ["低潜补贴组", "中潜补贴组", "高潜补贴组"],
        ).astype(str)

    uplift_pct = percentile_rank(work["uplift_prob"])
    gmv_pct = percentile_rank(work["cate_next_net_gmv"])
    profit_pct = percentile_rank(work["cate_incremental_profit_proxy"].clip(lower=0))
    cost_pct = percentile_rank(work.get("coupon_amt_sum", pd.Series(0.0, index=work.index)))
    activity_pct = percentile_rank(work.get("pre30_orders", pd.Series(0.0, index=work.index)))
    coupon_pct = percentile_rank(work.get("pre30_coupons_received", pd.Series(0.0, index=work.index)))

    work["priority_score"] = (
        100.0
        * (0.55 * uplift_pct + 0.25 * gmv_pct + 0.20 * profit_pct)
    ).round(2)
    work["cost_tier"] = np.select(
        [cost_pct >= 0.8, cost_pct <= 0.2],
        ["high", "low"],
        default="mid",
    )
    work["profit_tier"] = np.select(
        [profit_pct >= 0.7, work["cate_incremental_profit_proxy"] <= 0],
        ["high", "low"],
        default="mid",
    )
    work["activity_tier"] = np.select(
        [activity_pct >= 0.7, activity_pct <= 0.3],
        ["high", "low"],
        default="mid",
    )
    work["coupon_pressure"] = coupon_bucket(work.get("pre30_coupons_received", pd.Series(0.0, index=work.index))).astype(str)

    conditions = [
        (work["uplift_prob"] <= 0) | (work["cate_next_net_gmv"] <= 0),
        (work["cate_incremental_profit_proxy"] > 0) & (work["uplift_decile"] >= 8),
        (work["uplift_decile"] >= 6) & (work["cate_next_net_gmv"] > 0),
    ]
    choices = [
        "暂停现金券",
        "重点发券",
        "控成本发券",
    ]
    work["recommended_action"] = np.select(conditions, choices, default="轻触达实验")

    work["action_reason"] = np.select(
        [
            work["recommended_action"] == "暂停现金券",
            work["recommended_action"] == "重点发券",
            work["recommended_action"] == "控成本发券",
        ],
        [
            "模型判断增量偏低或为负，优先停止通用现金券，改为自然触达。",
            "增量与利润代理均较优，可优先进入重点发券池。",
            "有增量但利润代理承压，建议降额或降频发券。",
        ],
        default="存在一定增量潜力，但更适合小流量实验与轻触达。",
    )
    work["target_persona"] = np.select(
        [
            (work["uplift_decile"] >= 8) & (work["cate_incremental_profit_proxy"] > 0),
            (work["uplift_decile"] >= 8) & (work["cate_incremental_profit_proxy"] <= 0),
            (work["uplift_decile"].between(4, 7)) & (work["cate_next_net_gmv"] > 0),
            (work["uplift_decile"] <= 3) | (work["uplift_prob"] <= 0),
        ],
        [
            "高潜高利",
            "高潜低利",
            "中潜可培育",
            "低潜低利",
        ],
        default="其他",
    )
    work["who_should_receive"] = np.select(
        [
            work["target_persona"] == "高潜高利",
            work["target_persona"] == "高潜低利",
            work["target_persona"] == "中潜可培育",
            work["target_persona"] == "低潜低利",
        ],
        [
            "高增量且利润代理为正的核心用户",
            "高增量但补贴成本过高的高价值用户",
            "有一定增量潜力、值得继续培育的中层用户",
            "增量弱或负增量、应先停止普发券的人群",
        ],
        default="需要进一步拆分验证的人群",
    )
    work["coupon_type"] = np.select(
        [
            work["target_persona"] == "高潜高利",
            work["target_persona"] == "高潜低利",
            work["target_persona"] == "中潜可培育",
            work["target_persona"] == "低潜低利",
        ],
        [
            "小额门槛券 / 交叉品类券",
            "降额券 / 窄门槛券 / 非通用券",
            "小额试验券 / 首单转化券",
            "非现金权益 / 内容召回 / 商家推荐",
        ],
        default="先做小流量试验券",
    )
    work["send_timing"] = np.select(
        [
            work["activity_tier"] == "high",
            work["activity_tier"] == "mid",
            work["activity_tier"] == "low",
        ],
        [
            "在用户原本高活跃时段前触发，做轻补精投",
            "在活跃回落或复购窗口触发",
            "只在关键节点或回流窗口触发，不做常规触达",
        ],
        default="根据近期活跃窗口触发",
    )
    work["send_frequency"] = np.select(
        [
            work["coupon_pressure"].isin(["21-50", "50+"]),
            work["coupon_pressure"].isin(["11-20", "6-10"]),
            work["coupon_pressure"].isin(["0", "1-5"]),
        ],
        [
            "降频，避免连续常规发券",
            "中频试投，保留但压缩频次",
            "可小流量测试，观察首次触达反应",
        ],
        default="按周度实验频控",
    )
    work["monitor_kpi"] = np.select(
        [
            work["target_persona"] == "高潜高利",
            work["target_persona"] == "高潜低利",
            work["target_persona"] == "中潜可培育",
            work["target_persona"] == "低潜低利",
        ],
        [
            "单位补贴利润 / 留存 / 交叉品类渗透",
            "单位补贴利润 / GMV保留率 / 券后自然单占比",
            "二单率 / 次月活跃 / 跨品类转化",
            "低成本召回率 / 内容点击率 / 自然恢复率",
        ],
        default="分层后的ROI与成本占比",
    )
    work["why_tags"] = work.apply(build_reason_tags, axis=1)
    work["why_summary"] = (
        "该用户属于"
        + work["target_persona"]
        + "，当前信号为："
        + work["why_tags"]
        + "。建议"
        + work["recommended_action"]
        + "，并采用"
        + work["coupon_type"]
        + "。"
    )
    work["estimated_coupon_cost"] = work.get("coupon_amt_sum", pd.Series(0, index=work.index)).round(2)
    work["estimated_incremental_gmv"] = work["cate_next_net_gmv"].round(2)
    work["estimated_incremental_profit_proxy"] = work["cate_incremental_profit_proxy"].round(2)
    work["uplift_prob"] = work["uplift_prob"].round(4)

    work["score_version"] = source_label
    work["score_month"] = work["month_start"].dt.strftime("%Y-%m")
    work["has_observed_outcome"] = (work["month_start"] < max_month).astype(int)
    for col in ["next_orders", "next_net_gmv", "next_has_order"]:
        if col in work.columns:
            work.loc[work["has_observed_outcome"] == 0, col] = np.nan
    work = work.sort_values(["User_id", "month_start"]).reset_index(drop=True)
    latest_user = work.groupby("User_id", as_index=False).tail(1).copy()
    latest_user = latest_user.sort_values(
        ["priority_score", "uplift_prob", "cate_next_net_gmv"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    latest_user["rank_all"] = np.arange(1, len(latest_user) + 1)
    latest_user["rank_within_action"] = latest_user.groupby("recommended_action").cumcount() + 1

    keep_cols = [
        "User_id",
        "score_month",
        "score_version",
        "recommended_action",
        "action_reason",
        "target_persona",
        "who_should_receive",
        "coupon_type",
        "send_timing",
        "send_frequency",
        "monitor_kpi",
        "why_tags",
        "why_summary",
        "priority_score",
        "uplift_segment",
        "uplift_decile",
        "uplift_prob",
        "estimated_incremental_gmv",
        "estimated_incremental_profit_proxy",
        "estimated_coupon_cost",
        "city_rank",
        "transacted_bu_count",
        "pre30_orders",
        "pre30_coupons_received",
        "next_orders",
        "next_net_gmv",
        "next_has_order",
        "treat_any_coupon",
    ]
    keep_cols = [col for col in keep_cols if col in latest_user.columns]
    latest_user = latest_user[keep_cols + ["rank_all", "rank_within_action"]]

    observed_snapshot = (
        work.loc[work["has_observed_outcome"] == 1]
        .groupby("User_id", as_index=False)
        .tail(1)
        .copy()
    )

    offline_eval = (
        observed_snapshot.groupby("recommended_action", dropna=False)
        .agg(
            users=("User_id", "count"),
            avg_priority_score=("priority_score", "mean"),
            avg_uplift_prob=("uplift_prob", "mean"),
            avg_est_incremental_gmv=("estimated_incremental_gmv", "mean"),
            avg_est_profit_proxy=("estimated_incremental_profit_proxy", "mean"),
            avg_coupon_cost=("estimated_coupon_cost", "mean"),
            obs_next_orders=("next_orders", "mean"),
            obs_next_net_gmv=("next_net_gmv", "mean"),
            obs_purchase_rate=("next_has_order", "mean"),
            hist_treated_rate=("treat_any_coupon", "mean"),
        )
        .reset_index()
        .sort_values("avg_priority_score", ascending=False)
    )
    offline_eval["est_roi_proxy"] = np.where(
        offline_eval["avg_coupon_cost"] > 0,
        offline_eval["avg_est_profit_proxy"] / offline_eval["avg_coupon_cost"],
        np.nan,
    )
    offline_eval = offline_eval.round(4)
    offline_eval.attrs["eval_month"] = observed_snapshot["score_month"].iloc[0] if not observed_snapshot.empty else None

    top_users = latest_user.head(5000).copy()
    return work, latest_user, offline_eval.merge(
        pd.DataFrame(
            {
                "source_panel": [source_label] * len(offline_eval),
                "score_month": [observed_snapshot["score_month"].iloc[0] if not observed_snapshot.empty else None] * len(offline_eval),
            }
        ),
        left_index=True,
        right_index=True,
    )


def write_demo_html(summary_payload: dict, demo_users: list[dict]) -> None:
    summary_json = json.dumps(summary_payload, ensure_ascii=False)
    users_json = json.dumps(demo_users, ensure_ascii=False)
    html = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Uplift Agent Demo</title>
  <style>
    :root {
      --bg: #f5f1e8;
      --paper: #fffaf2;
      --ink: #1f2a1f;
      --muted: #5d6b5d;
      --accent: #1c7c54;
      --accent-2: #d96941;
      --line: #d8cfbf;
      --card: #fffdf8;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: radial-gradient(circle at top left, #fff9ef 0, var(--bg) 45%, #efe5d4 100%);
      color: var(--ink);
    }
    .wrap {
      max-width: 1280px;
      margin: 0 auto;
      padding: 24px;
    }
    .hero {
      background: linear-gradient(135deg, rgba(28,124,84,0.95), rgba(217,105,65,0.90));
      color: #fff;
      border-radius: 24px;
      padding: 28px;
      box-shadow: 0 18px 50px rgba(0,0,0,0.12);
    }
    .hero h1 {
      margin: 0 0 8px;
      font-size: 32px;
    }
    .hero p {
      margin: 0;
      max-width: 760px;
      line-height: 1.6;
      opacity: 0.95;
    }
    .grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-top: 18px;
    }
    .card {
      background: var(--card);
      border: 1px solid rgba(255,255,255,0.25);
      border-radius: 18px;
      padding: 18px;
      color: #173222;
    }
    .card .label {
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
      opacity: 0.7;
    }
    .card .value {
      font-size: 28px;
      font-weight: 700;
      margin-top: 8px;
    }
    .section {
      margin-top: 24px;
      background: rgba(255,250,242,0.94);
      border: 1px solid var(--line);
      border-radius: 22px;
      padding: 20px;
      box-shadow: 0 10px 24px rgba(89,76,54,0.06);
    }
    .section h2 {
      margin: 0 0 14px;
      font-size: 22px;
    }
    .muted {
      color: var(--muted);
      line-height: 1.6;
    }
    .filters {
      display: flex;
      flex-wrap: wrap;
      gap: 12px;
      margin-bottom: 16px;
    }
    .filters input, .filters select {
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px 12px;
      min-width: 220px;
      background: #fff;
      color: var(--ink);
    }
    table {
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }
    th, td {
      padding: 10px 8px;
      border-bottom: 1px solid var(--line);
      text-align: left;
      vertical-align: top;
    }
    th {
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .pill {
      display: inline-block;
      padding: 4px 10px;
      border-radius: 999px;
      font-size: 12px;
      background: rgba(28,124,84,0.10);
      color: var(--accent);
      white-space: nowrap;
    }
    .tag-warn {
      background: rgba(217,105,65,0.12);
      color: var(--accent-2);
    }
    .small {
      font-size: 12px;
      color: var(--muted);
    }
    @media (max-width: 720px) {
      .wrap { padding: 14px; }
      .hero { padding: 20px; }
      .hero h1 { font-size: 26px; }
      .card .value { font-size: 22px; }
      table { display: block; overflow-x: auto; }
    }
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <h1>Uplift Agent Demo</h1>
      <p>这个 demo 把 uplift/CATE 模型输出推进到了可演示的用户级动作建议。页面会展示离线评估摘要，以及 Top 用户推荐池，便于答辩或演示“谁该发券、怎么发、为什么”。</p>
      <div id="hero-cards" class="grid"></div>
    </section>

    <section class="section">
      <h2>离线动作评估</h2>
      <p class="muted">这里按最近一期“有真实下月结果”的历史快照做离线评估，用来验证排序和动作逻辑。最新推荐月只负责给建议，不会伪装成已经看到未来结果。</p>
      <div id="offline-table"></div>
    </section>

    <section class="section">
      <h2>Top 用户推荐池</h2>
      <p class="muted">页面默认加载最新一期完整推荐池，因此评分月份会集中在最新月。历史 2023-01 到 2023-05 的全量用户月度结果会单独导出成 CSV，便于回溯分析。</p>
      <div class="filters">
        <select id="user-filter">
          <option value="">全部 User_id</option>
        </select>
        <select id="action-filter">
          <option value="">全部动作</option>
        </select>
        <select id="segment-filter">
          <option value="">全部分层</option>
        </select>
        <select id="decile-filter">
          <option value="">全部 uplift decile</option>
        </select>
        <select id="city-filter">
          <option value="">全部城市层级</option>
        </select>
        <select id="month-filter">
          <option value="">全部评分月份</option>
        </select>
        <select id="sort-field">
          <option value="priority_score">按优先级</option>
          <option value="uplift_prob">按 uplift</option>
          <option value="estimated_incremental_gmv">按预测增量GMV</option>
          <option value="estimated_incremental_profit_proxy">按利润代理</option>
          <option value="estimated_coupon_cost">按估计成本</option>
          <option value="rank_all">按原始排名</option>
        </select>
        <select id="sort-dir">
          <option value="desc">从大到小</option>
          <option value="asc">从小到大</option>
        </select>
        <button id="export-current" type="button">导出当前筛选</button>
      </div>
      <div id="user-count" class="small"></div>
      <div id="user-table"></div>
    </section>
  </div>
  <script>
    const heroCards = document.getElementById("hero-cards");
    const offlineTable = document.getElementById("offline-table");
    const userTable = document.getElementById("user-table");
    const userCount = document.getElementById("user-count");
    const userFilter = document.getElementById("user-filter");
    const actionFilter = document.getElementById("action-filter");
    const segmentFilter = document.getElementById("segment-filter");
    const decileFilter = document.getElementById("decile-filter");
    const cityFilter = document.getElementById("city-filter");
    const monthFilter = document.getElementById("month-filter");
    const sortField = document.getElementById("sort-field");
    const sortDir = document.getElementById("sort-dir");
    const exportCurrent = document.getElementById("export-current");

    const summary = __SUMMARY_JSON__;
    const users = __USERS_JSON__;
    let filteredRows = [];

    function fmt(value, digits = 2) {
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
      return Number(value).toFixed(digits);
    }

    function renderHero(summary) {
      const cards = [
        ["评分用户数", summary.user_count],
        ["最新推荐月", summary.score_month],
        ["离线评估月", summary.offline_eval_month],
        ["Top 动作", summary.top_action],
        ["Top 动作 ROI", fmt(summary.top_action_roi, 3)],
      ];
      heroCards.innerHTML = cards.map(([label, value]) => `
        <div class="card">
          <div class="label">${label}</div>
          <div class="value">${value}</div>
        </div>
      `).join("");
    }

    function renderOffline(rows) {
      const header = `
        <table>
          <thead>
            <tr>
              <th>推荐动作</th>
              <th>用户数</th>
              <th>平均优先级</th>
              <th>平均 uplift</th>
              <th>预测增量 GMV</th>
              <th>预测利润代理</th>
              <th>成本</th>
              <th>ROI 代理</th>
              <th>实际下月下单率</th>
              <th>实际下月 GMV</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map(row => `
              <tr>
                <td><span class="pill ${row.recommended_action === "暂停现金券" ? "tag-warn" : ""}">${row.recommended_action}</span></td>
                <td>${row.users}</td>
                <td>${fmt(row.avg_priority_score)}</td>
                <td>${fmt(row.avg_uplift_prob, 4)}</td>
                <td>${fmt(row.avg_est_incremental_gmv)}</td>
                <td>${fmt(row.avg_est_profit_proxy)}</td>
                <td>${fmt(row.avg_coupon_cost)}</td>
                <td>${fmt(row.est_roi_proxy, 3)}</td>
                <td>${fmt(row.obs_purchase_rate, 3)}</td>
                <td>${fmt(row.obs_next_net_gmv)}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
      offlineTable.innerHTML = header;
    }

    function renderUserTable(rows) {
      filteredRows = rows;
      userCount.textContent = `当前显示 ${rows.length} 条用户记录`;
      userTable.innerHTML = `
        <table>
          <thead>
            <tr>
              <th>排名</th>
              <th>User_id</th>
              <th>动作</th>
              <th>谁该发券</th>
              <th>怎么发</th>
              <th>为什么</th>
              <th>分层</th>
              <th>优先级</th>
              <th>uplift</th>
              <th>预测增量 GMV</th>
              <th>预测利润代理</th>
              <th>估计成本</th>
              <th>原因</th>
            </tr>
          </thead>
          <tbody>
            ${rows.map(row => `
              <tr>
                <td>${row.rank_all}</td>
                <td>${row.User_id}</td>
                <td><span class="pill ${row.recommended_action === "暂停现金券" ? "tag-warn" : ""}">${row.recommended_action}</span></td>
                <td>${row.who_should_receive}</td>
                <td>${row.coupon_type}<br><span class="small">${row.send_timing}；${row.send_frequency}</span></td>
                <td>${row.why_summary}<br><span class="small">监控：${row.monitor_kpi}</span></td>
                <td>${row.uplift_segment}</td>
                <td>${fmt(row.priority_score)}</td>
                <td>${fmt(row.uplift_prob, 4)}</td>
                <td>${fmt(row.estimated_incremental_gmv)}</td>
                <td>${fmt(row.estimated_incremental_profit_proxy)}</td>
                <td>${fmt(row.estimated_coupon_cost)}</td>
                <td>${row.action_reason}</td>
              </tr>
            `).join("")}
          </tbody>
        </table>
      `;
    }

    function refreshFilters() {
      const userOptions = [...new Set(users.map(row => row.User_id))];
      const actionOptions = [...new Set(users.map(row => row.recommended_action))];
      const segmentOptions = [...new Set(users.map(row => row.uplift_segment))];
      const decileOptions = [...new Set(users.map(row => row.uplift_decile))].sort((a, b) => Number(a) - Number(b));
      const cityOptions = [...new Set(users.map(row => row.city_rank || "-"))];
      const monthOptions = [...new Set(users.map(row => row.score_month || "-"))];
      userFilter.innerHTML = '<option value="">全部 User_id</option>' + userOptions.map(v => `<option value="${v}">${v}</option>`).join("");
      actionFilter.innerHTML = '<option value="">全部动作</option>' + actionOptions.map(v => `<option value="${v}">${v}</option>`).join("");
      segmentFilter.innerHTML = '<option value="">全部分层</option>' + segmentOptions.map(v => `<option value="${v}">${v}</option>`).join("");
      decileFilter.innerHTML = '<option value="">全部 uplift decile</option>' + decileOptions.map(v => `<option value="${v}">${v}</option>`).join("");
      cityFilter.innerHTML = '<option value="">全部城市层级</option>' + cityOptions.map(v => `<option value="${v}">${v}</option>`).join("");
      monthFilter.innerHTML = '<option value="">全部评分月份</option>' + monthOptions.map(v => `<option value="${v}">${v}</option>`).join("");
    }

    function applyFilters() {
      const userId = userFilter.value;
      const action = actionFilter.value;
      const segment = segmentFilter.value;
      const decile = decileFilter.value;
      const city = cityFilter.value;
      const month = monthFilter.value;
      const filtered = users.filter(row => {
        const okUser = !userId || row.User_id === userId;
        const okAction = !action || row.recommended_action === action;
        const okSegment = !segment || row.uplift_segment === segment;
        const okDecile = !decile || String(row.uplift_decile) === decile;
        const okCity = !city || String(row.city_rank || "-") === city;
        const okMonth = !month || String(row.score_month || "-") === month;
        return okUser && okAction && okSegment && okDecile && okCity && okMonth;
      });
      const field = sortField.value;
      const dir = sortDir.value;
      filtered.sort((a, b) => {
        const av = a[field] ?? "";
        const bv = b[field] ?? "";
        const an = Number(av);
        const bn = Number(bv);
        const bothNum = !Number.isNaN(an) && !Number.isNaN(bn);
        let comp = 0;
        if (bothNum) {
          comp = an - bn;
        } else {
          comp = String(av).localeCompare(String(bv), "zh-CN");
        }
        return dir === "asc" ? comp : -comp;
      });
      renderUserTable(filtered.slice(0, 500));
    }

    function exportRows(rows) {
      if (!rows.length) return;
      const cols = Object.keys(rows[0]);
      const escapeCell = value => {
        const text = value === null || value === undefined ? "" : String(value);
        return `"${text.replaceAll('"', '""')}"`;
      };
      const lines = [cols.join(",")].concat(
        rows.map(row => cols.map(col => escapeCell(row[col])).join(","))
      );
      const blob = new Blob(["\\ufeff" + lines.join("\\n")], { type: "text/csv;charset=utf-8;" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = "filtered_user_recommendations.csv";
      a.click();
      URL.revokeObjectURL(url);
    }

    renderHero(summary);
    renderOffline(summary.offline_eval);
    refreshFilters();
    applyFilters();

    userFilter.addEventListener("change", applyFilters);
    actionFilter.addEventListener("change", applyFilters);
    segmentFilter.addEventListener("change", applyFilters);
    decileFilter.addEventListener("change", applyFilters);
    cityFilter.addEventListener("change", applyFilters);
    monthFilter.addEventListener("change", applyFilters);
    sortField.addEventListener("change", applyFilters);
    sortDir.addEventListener("change", applyFilters);
    exportCurrent.addEventListener("click", () => exportRows(filteredRows));
  </script>
</body>
</html>
"""
    html = html.replace("__SUMMARY_JSON__", summary_json)
    html = html.replace("__USERS_JSON__", users_json)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_HTML_PATH.write_text(html, encoding="utf-8")


def build_artifacts() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_DIR.mkdir(parents=True, exist_ok=True)

    panel, source_label = load_effect_panel()
    month_scores, latest_scores, offline_eval = prepare_scores(panel, source_label)

    month_scores.to_pickle(MONTH_SCORE_CACHE)
    month_scores.to_csv(MONTH_SCORE_CSV_PATH, index=False, encoding="utf-8-sig")
    latest_scores.to_csv(FULL_SCORE_PATH, index=False, encoding="utf-8-sig")
    latest_scores.head(500).to_csv(TOP_SCORE_PATH, index=False, encoding="utf-8-sig")
    offline_eval.to_csv(OFFLINE_EVAL_PATH, index=False, encoding="utf-8-sig")

    top_action_row = offline_eval.sort_values("est_roi_proxy", ascending=False).iloc[0]
    summary_payload = {
        "source_panel": source_label,
        "score_month": str(latest_scores["score_month"].iloc[0]),
        "offline_eval_month": str(offline_eval["score_month"].iloc[0]) if len(offline_eval) else None,
        "user_count": int(len(latest_scores)),
        "history_months": sorted(month_scores["score_month"].unique().tolist()),
        "top_action": str(top_action_row["recommended_action"]),
        "top_action_roi": float(top_action_row["est_roi_proxy"]),
        "offline_eval": offline_eval.to_dict(orient="records"),
    }
    DEMO_SUMMARY_PATH.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    DEMO_USERS_PATH.write_text(
        json.dumps(latest_scores.to_dict(orient="records"), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_demo_html(summary_payload, latest_scores.to_dict(orient="records"))

    print(f"Built user scores: {FULL_SCORE_PATH}")
    print(f"Built month scores: {MONTH_SCORE_CSV_PATH}")
    print(f"Built offline eval: {OFFLINE_EVAL_PATH}")
    print(f"Built demo page:   {DEMO_HTML_PATH}")


def serve_demo(port: int) -> None:
    build_artifacts()
    handler = partial(SimpleHTTPRequestHandler, directory=str(DEMO_DIR))
    url = f"http://127.0.0.1:{port}/policy_demo.html"
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as httpd:
        print(f"Serving demo at {url}")
        try:
            webbrowser.open(url)
        except Exception:
            pass
        httpd.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or serve the uplift agent demo.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("build", help="Generate user scores, offline evaluation, and the static demo page.")

    serve_parser = subparsers.add_parser("serve", help="Generate artifacts and serve the static demo page locally.")
    serve_parser.add_argument("--port", type=int, default=int(os.environ.get("UPLIFT_DEMO_PORT", "8765")))

    args = parser.parse_args()
    if args.command == "build":
        build_artifacts()
    else:
        serve_demo(args.port)


if __name__ == "__main__":
    main()
