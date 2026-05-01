from __future__ import annotations

import argparse
import json
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import html
import webbrowser

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
TABLE_DIR = OUTPUT_DIR / "tables"
DEMO_DIR = OUTPUT_DIR / "demo"

OFFLINE_EVAL_PATH = TABLE_DIR / "policy_action_offline_eval.csv"
LATEST_SCORE_PATH = TABLE_DIR / "user_latest_policy_scores.csv"
TOP_SCORE_PATH = TABLE_DIR / "top_user_recommendations.csv"
STRATEGY_PLAYBOOK_PATH = TABLE_DIR / "strategy_playbook.csv"
FRONTIER_GMV_PATH = TABLE_DIR / "policy_frontier_gmv.csv"
FRONTIER_PROFIT_PATH = TABLE_DIR / "policy_frontier_profit.csv"
BUDGET_GMV_PATH = TABLE_DIR / "budget_alloc_gmv_summary.csv"
BUDGET_PROFIT_PATH = TABLE_DIR / "budget_alloc_profit_summary.csv"
AIPW_PATH = TABLE_DIR / "aipw_safe_feature_results.csv"
PLACEBO_PATH = TABLE_DIR / "placebo_aipw_hgb_vs_lgbm.csv"
SENSITIVITY_PATH = TABLE_DIR / "aipw_trimmed_hgb_vs_lgbm_summary.csv"

DEMO_HTML_PATH = DEMO_DIR / "policy_benchmark_demo_v2.html"
DEMO_SUMMARY_PATH = DEMO_DIR / "policy_benchmark_demo_v2_summary.json"
DEMO_USERS_PATH = DEMO_DIR / "policy_benchmark_demo_v2_top_users.json"


def read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")
    return pd.read_csv(path, encoding="utf-8-sig")


def fmt_num(value: float | int | None, digits: int = 1) -> str:
    if pd.isna(value):
        return "-"
    if digits == 0:
        return f"{float(value):,.0f}"
    return f"{float(value):,.{digits}f}"


def fmt_pct(value: float | int | None, digits: int = 1) -> str:
    if pd.isna(value):
        return "-"
    return f"{100 * float(value):,.{digits}f}%"


def svg_line_chart(df: pd.DataFrame, x_col: str, y_col: str, title: str, y_label: str, color: str) -> str:
    if df.empty:
        return f"<div class='empty-chart'>暂无 {html.escape(title)} 数据</div>"

    width = 520
    height = 250
    pad_left = 54
    pad_right = 16
    pad_top = 20
    pad_bottom = 40
    inner_w = width - pad_left - pad_right
    inner_h = height - pad_top - pad_bottom

    xs = df[x_col].astype(float).tolist()
    ys = df[y_col].astype(float).tolist()
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    if x_min == x_max:
        x_max = x_min + 1.0
    if y_min == y_max:
        y_max = y_min + 1.0

    def scale_x(x: float) -> float:
        return pad_left + (x - x_min) / (x_max - x_min) * inner_w

    def scale_y(y: float) -> float:
        return pad_top + inner_h - (y - y_min) / (y_max - y_min) * inner_h

    points = " ".join(f"{scale_x(x):.1f},{scale_y(y):.1f}" for x, y in zip(xs, ys))
    circles = "\n".join(
        (
            f"<circle cx='{scale_x(x):.1f}' cy='{scale_y(y):.1f}' r='4' fill='{color}'></circle>"
            f"<title>{title}: share={x:.0%}, value={y:.3f}</title>"
        )
        for x, y in zip(xs, ys)
    )
    zero_y = scale_y(0) if y_min <= 0 <= y_max else None
    xticks = "\n".join(
        (
            f"<text x='{scale_x(x):.1f}' y='{height - 12}' class='axis-text'>{x:.0%}</text>"
        )
        for x in xs
    )
    y_ticks = [y_min, (y_min + y_max) / 2, y_max]
    ytick_labels = "\n".join(
        (
            f"<text x='10' y='{scale_y(y):.1f}' class='axis-text'>{y:.2f}</text>"
        )
        for y in y_ticks
    )
    grid_lines = "\n".join(
        f"<line x1='{pad_left}' x2='{width - pad_right}' y1='{scale_y(y):.1f}' y2='{scale_y(y):.1f}' class='grid-line'></line>"
        for y in y_ticks
    )
    zero_line = ""
    if zero_y is not None:
        zero_line = (
            f"<line x1='{pad_left}' x2='{width - pad_right}' y1='{zero_y:.1f}' y2='{zero_y:.1f}' "
            "class='zero-line'></line>"
        )
    return f"""
    <div class="chart-card">
      <div class="chart-title">{html.escape(title)}</div>
      <svg viewBox="0 0 {width} {height}" class="chart-svg" role="img" aria-label="{html.escape(title)}">
        {grid_lines}
        {zero_line}
        <polyline fill="none" stroke="{color}" stroke-width="3" points="{points}"></polyline>
        {circles}
        {xticks}
        {ytick_labels}
        <text x="{width / 2:.1f}" y="{height - 2}" class="axis-label">预算覆盖比例</text>
        <text x="18" y="{height / 2:.1f}" class="axis-label vertical">{html.escape(y_label)}</text>
      </svg>
    </div>
    """


def build_summary_payload(
    offline_eval: pd.DataFrame,
    latest_scores: pd.DataFrame,
    aipw_results: pd.DataFrame,
    placebo_results: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> dict:
    trimmed = aipw_results.loc[aipw_results["sample"] == "trimmed"].copy()
    treat_gmv = trimmed.loc[
        (trimmed["treatment"] == "treat_any_coupon") & (trimmed["outcome"] == "next_net_gmv")
    ]
    treat_orders = trimmed.loc[
        (trimmed["treatment"] == "treat_any_coupon") & (trimmed["outcome"] == "next_orders")
    ]
    top_action_row = offline_eval.sort_values("est_roi_proxy", ascending=False).head(1)
    top_action = top_action_row.iloc[0]["recommended_action"] if not top_action_row.empty else "-"
    top_action_roi = float(top_action_row.iloc[0]["est_roi_proxy"]) if not top_action_row.empty else None

    trimmed_placebo = placebo_results.loc[
        (placebo_results["sample"] == "trimmed") & (placebo_results["treatment"] == "treat_any_coupon")
    ].copy()
    placebo_ok = bool(trimmed_placebo["ci_contains_zero"].all()) if not trimmed_placebo.empty else False

    payload = {
        "score_month": str(latest_scores["score_month"].mode().iloc[0]) if "score_month" in latest_scores else "-",
        "score_version": str(latest_scores["score_version"].mode().iloc[0]) if "score_version" in latest_scores else "-",
        "user_count": int(len(latest_scores)),
        "actions": sorted(latest_scores["recommended_action"].dropna().unique().tolist()),
        "top_action": top_action,
        "top_action_roi": top_action_roi,
        "trimmed_any_coupon_next_gmv": None if treat_gmv.empty else {
            "ate": float(treat_gmv.iloc[0]["ate"]),
            "ci_low_95": float(treat_gmv.iloc[0]["ci_low_95"]),
            "ci_high_95": float(treat_gmv.iloc[0]["ci_high_95"]),
        },
        "trimmed_any_coupon_next_orders": None if treat_orders.empty else {
            "ate": float(treat_orders.iloc[0]["ate"]),
            "ci_low_95": float(treat_orders.iloc[0]["ci_low_95"]),
            "ci_high_95": float(treat_orders.iloc[0]["ci_high_95"]),
        },
        "trimmed_placebo_ci_contains_zero": placebo_ok,
        "lightgbm_sensitivity_ready": bool(not sensitivity.empty),
    }
    return payload


def build_top_users(top_scores: pd.DataFrame, limit: int = 200) -> list[dict]:
    cols = [
        "User_id",
        "recommended_action",
        "target_persona",
        "priority_score",
        "uplift_prob",
        "estimated_incremental_gmv",
        "estimated_incremental_profit_proxy",
        "estimated_coupon_cost",
        "city_rank",
        "transacted_bu_count",
        "pre30_orders",
        "pre30_coupons_received",
        "why_summary",
        "coupon_type",
        "send_timing",
        "send_frequency",
        "monitor_kpi",
    ]
    available = [c for c in cols if c in top_scores.columns]
    export_df = top_scores[available].copy().head(limit)
    return export_df.to_dict(orient="records")


def action_card_html(offline_eval: pd.DataFrame) -> str:
    cards: list[str] = []
    ordered = offline_eval.sort_values("avg_priority_score", ascending=False)
    for _, row in ordered.iterrows():
        roi_class = "positive" if row["est_roi_proxy"] > 0 else "negative"
        cards.append(
            f"""
            <div class="action-card">
              <div class="action-head">
                <h3>{html.escape(str(row['recommended_action']))}</h3>
                <span class="roi-pill {roi_class}">ROI proxy {fmt_num(row['est_roi_proxy'], 3)}</span>
              </div>
              <div class="metric-grid small">
                <div><span>用户数</span><strong>{fmt_num(row['users'], 0)}</strong></div>
                <div><span>平均优先级</span><strong>{fmt_num(row['avg_priority_score'], 1)}</strong></div>
                <div><span>平均 uplift</span><strong>{fmt_num(row['avg_uplift_prob'], 3)}</strong></div>
                <div><span>估计增量 GMV</span><strong>{fmt_num(row['avg_est_incremental_gmv'], 1)}</strong></div>
                <div><span>利润代理</span><strong>{fmt_num(row['avg_est_profit_proxy'], 1)}</strong></div>
                <div><span>平均券成本</span><strong>{fmt_num(row['avg_coupon_cost'], 1)}</strong></div>
              </div>
            </div>
            """
        )
    return "\n".join(cards)


def strategy_html(strategy_playbook: pd.DataFrame) -> str:
    blocks: list[str] = []
    for _, row in strategy_playbook.iterrows():
        blocks.append(
            f"""
            <div class="playbook-card">
              <div class="eyebrow">{html.escape(str(row['persona']))}</div>
              <h3>{html.escape(str(row['推荐动作']))}</h3>
              <p>{html.escape(str(row['核心问题']))}</p>
              <div class="playbook-meta"><span>投放原则</span>{html.escape(str(row['投放原则']))}</div>
              <div class="playbook-meta"><span>KPI</span>{html.escape(str(row['优先观察KPI']))}</div>
            </div>
            """
        )
    return "\n".join(blocks)


def benchmark_table_html(aipw_results: pd.DataFrame, placebo_results: pd.DataFrame, sensitivity: pd.DataFrame) -> str:
    trimmed = aipw_results.loc[aipw_results["sample"] == "trimmed"].copy()
    rows: list[str] = []
    for _, row in trimmed.iterrows():
        rows.append(
            f"""
            <tr>
              <td>{html.escape(str(row['treatment']))}</td>
              <td>{html.escape(str(row['outcome']))}</td>
              <td>{fmt_num(row['ate'], 3)}</td>
              <td>[{fmt_num(row['ci_low_95'], 3)}, {fmt_num(row['ci_high_95'], 3)}]</td>
              <td>{fmt_num(row['rows'], 0)}</td>
            </tr>
            """
        )
    placebo_trim = placebo_results.loc[placebo_results["sample"] == "trimmed"].copy()
    placebo_rows = []
    for _, row in placebo_trim.iterrows():
        placebo_rows.append(
            f"<li>{html.escape(str(row['outcome']))}: ATE={fmt_num(row['ate'], 3)}, CI contains 0 = {'是' if bool(row['ci_contains_zero']) else '否'}</li>"
        )
    sensitivity_note = "LightGBM sensitivity 已就绪" if not sensitivity.empty else "LightGBM sensitivity 暂未汇总完成"
    return f"""
    <div class="bench-wrap">
      <div class="bench-card">
        <div class="section-kicker">Causal Benchmark</div>
        <h3>Trimmed AIPW 主结果</h3>
        <table class="data-table">
          <thead>
            <tr><th>Treatment</th><th>Outcome</th><th>ATE</th><th>95% CI</th><th>Rows</th></tr>
          </thead>
          <tbody>
            {''.join(rows)}
          </tbody>
        </table>
      </div>
      <div class="bench-card">
        <div class="section-kicker">Bias Check</div>
        <h3>Trimmed placebo</h3>
        <ul class="bullet-list">
          {''.join(placebo_rows) if placebo_rows else '<li>暂无 placebo 结果</li>'}
        </ul>
        <div class="status-note">{html.escape(sensitivity_note)}</div>
      </div>
    </div>
    """


def build_html(
    summary_payload: dict,
    offline_eval: pd.DataFrame,
    latest_scores: pd.DataFrame,
    top_users: list[dict],
    strategy_playbook: pd.DataFrame,
    frontier_gmv: pd.DataFrame,
    frontier_profit: pd.DataFrame,
    budget_gmv: pd.DataFrame,
    budget_profit: pd.DataFrame,
    aipw_results: pd.DataFrame,
    placebo_results: pd.DataFrame,
    sensitivity: pd.DataFrame,
) -> str:
    top_users_json = json.dumps(top_users, ensure_ascii=False)
    action_dist = (
        latest_scores["recommended_action"].value_counts(dropna=False).rename_axis("recommended_action").reset_index(name="users")
    )
    action_dist["share"] = action_dist["users"] / max(len(latest_scores), 1)
    dist_rows = "".join(
        f"<tr><td>{html.escape(str(r['recommended_action']))}</td><td>{fmt_num(r['users'], 0)}</td><td>{fmt_pct(r['share'], 1)}</td></tr>"
        for _, r in action_dist.iterrows()
    )
    budget_summary_rows = []
    for label, df in [("GMV", budget_gmv), ("利润代理", budget_profit)]:
        best = df.sort_values("portfolio_value_per_cost", ascending=False).head(1)
        if best.empty:
            continue
        row = best.iloc[0]
        budget_summary_rows.append(
            f"<tr><td>{label}</td><td>{fmt_pct(row['budget_share'], 0)}</td><td>{fmt_num(row['selected_rows'], 0)}</td><td>{fmt_num(row['portfolio_value_per_cost'], 3)}</td></tr>"
        )

    headline = summary_payload["trimmed_any_coupon_next_gmv"]
    headline_orders = summary_payload["trimmed_any_coupon_next_orders"]
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Benchmark ML Policy Demo v2</title>
  <style>
    :root {{
      --bg: #f3efe7;
      --panel: #fffdf8;
      --ink: #1f2a28;
      --muted: #6c756f;
      --line: #d9d0c2;
      --accent: #d95d39;
      --accent-soft: #f7d7c9;
      --green: #2f6b3b;
      --red: #9f3f32;
      --sand: #eadfce;
      --teal: #1e6f78;
      --shadow: 0 14px 35px rgba(43, 35, 23, 0.08);
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      color: var(--ink);
      background:
        radial-gradient(circle at top right, rgba(217,93,57,0.12), transparent 28%),
        radial-gradient(circle at left 20%, rgba(30,111,120,0.08), transparent 25%),
        linear-gradient(180deg, #f7f3ea 0%, var(--bg) 100%);
      font-family: "Avenir Next", "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    }}
    .shell {{
      width: min(1380px, calc(100% - 40px));
      margin: 24px auto 48px;
    }}
    .hero {{
      background: linear-gradient(135deg, rgba(255,253,248,0.98), rgba(247,238,222,0.96));
      border: 1px solid rgba(217,208,194,0.9);
      border-radius: 28px;
      box-shadow: var(--shadow);
      padding: 28px 30px;
      display: grid;
      grid-template-columns: 1.2fr 0.8fr;
      gap: 24px;
    }}
    .hero h1 {{
      margin: 0 0 10px;
      font-size: 38px;
      line-height: 1.02;
      letter-spacing: -0.03em;
      font-family: Georgia, "Times New Roman", serif;
    }}
    .hero p {{
      margin: 0;
      color: var(--muted);
      font-size: 16px;
      line-height: 1.7;
    }}
    .hero-note {{
      margin-top: 18px;
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 8px 12px;
      border-radius: 999px;
      background: var(--accent-soft);
      color: #7a2d18;
      font-size: 13px;
      font-weight: 700;
    }}
    .metric-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    .metric-grid.small {{
      grid-template-columns: repeat(3, minmax(0, 1fr));
    }}
    .metric-card {{
      background: rgba(255,255,255,0.82);
      border: 1px solid rgba(217,208,194,0.9);
      border-radius: 18px;
      padding: 16px 18px;
    }}
    .metric-card span, .metric-grid div span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      margin-bottom: 8px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .metric-card strong, .metric-grid div strong {{
      font-size: 28px;
      font-weight: 800;
      line-height: 1.05;
    }}
    .section {{
      margin-top: 24px;
      background: rgba(255,253,248,0.94);
      border: 1px solid rgba(217,208,194,0.85);
      border-radius: 24px;
      box-shadow: var(--shadow);
      padding: 24px;
    }}
    .section-head {{
      display: flex;
      justify-content: space-between;
      align-items: flex-end;
      gap: 18px;
      margin-bottom: 18px;
    }}
    .section-head h2 {{
      margin: 0;
      font-size: 26px;
      font-family: Georgia, "Times New Roman", serif;
    }}
    .section-kicker {{
      color: var(--teal);
      text-transform: uppercase;
      letter-spacing: 0.12em;
      font-size: 12px;
      font-weight: 800;
      margin-bottom: 6px;
    }}
    .muted {{
      color: var(--muted);
      font-size: 14px;
    }}
    .bench-wrap, .chart-grid, .playbook-grid, .action-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 18px;
    }}
    .bench-card, .chart-card, .playbook-card, .action-card {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 20px;
      padding: 18px;
    }}
    .data-table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 14px;
    }}
    .data-table th, .data-table td {{
      text-align: left;
      padding: 10px 8px;
      border-bottom: 1px solid rgba(217,208,194,0.75);
      vertical-align: top;
    }}
    .data-table th {{
      color: var(--muted);
      font-size: 12px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }}
    .bullet-list {{
      margin: 0;
      padding-left: 18px;
      color: var(--ink);
      line-height: 1.6;
    }}
    .status-note {{
      margin-top: 14px;
      padding: 10px 12px;
      border-radius: 14px;
      background: var(--sand);
      font-size: 13px;
      color: #5b5147;
      font-weight: 700;
    }}
    .chart-title {{
      font-size: 16px;
      font-weight: 800;
      margin-bottom: 6px;
    }}
    .chart-svg {{
      width: 100%;
      height: auto;
      display: block;
      overflow: visible;
    }}
    .grid-line {{
      stroke: rgba(217,208,194,0.7);
      stroke-width: 1;
    }}
    .zero-line {{
      stroke: rgba(159,63,50,0.7);
      stroke-width: 1.5;
      stroke-dasharray: 4 4;
    }}
    .axis-text {{
      fill: var(--muted);
      font-size: 11px;
    }}
    .axis-label {{
      fill: var(--muted);
      font-size: 12px;
      text-anchor: middle;
    }}
    .axis-label.vertical {{
      writing-mode: vertical-rl;
      glyph-orientation-vertical: 0;
    }}
    .action-head {{
      display: flex;
      justify-content: space-between;
      gap: 10px;
      align-items: center;
      margin-bottom: 14px;
    }}
    .action-head h3, .playbook-card h3, .bench-card h3 {{
      margin: 0;
      font-size: 18px;
    }}
    .roi-pill {{
      border-radius: 999px;
      padding: 6px 10px;
      font-size: 12px;
      font-weight: 800;
      white-space: nowrap;
    }}
    .roi-pill.positive {{
      background: rgba(47,107,59,0.12);
      color: var(--green);
    }}
    .roi-pill.negative {{
      background: rgba(159,63,50,0.12);
      color: var(--red);
    }}
    .playbook-card p {{
      margin: 0 0 12px;
      color: var(--muted);
      line-height: 1.6;
    }}
    .playbook-meta {{
      margin-top: 10px;
      font-size: 14px;
      line-height: 1.5;
    }}
    .playbook-meta span {{
      display: block;
      color: var(--muted);
      font-size: 12px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
      margin-bottom: 4px;
    }}
    .eyebrow {{
      color: var(--accent);
      font-size: 12px;
      font-weight: 800;
      letter-spacing: 0.1em;
      text-transform: uppercase;
      margin-bottom: 8px;
    }}
    .toolbar {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-bottom: 18px;
    }}
    .toolbar input, .toolbar select {{
      padding: 12px 14px;
      border-radius: 14px;
      border: 1px solid var(--line);
      background: #fff;
      min-width: 220px;
      font-size: 14px;
      color: var(--ink);
    }}
    .user-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 16px;
    }}
    .user-card {{
      border: 1px solid var(--line);
      border-radius: 18px;
      background: #fff;
      padding: 16px;
    }}
    .user-card h4 {{
      margin: 0 0 6px;
      font-size: 18px;
    }}
    .user-meta {{
      color: var(--muted);
      font-size: 13px;
      margin-bottom: 12px;
    }}
    .user-kpis {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 10px;
      margin-bottom: 12px;
    }}
    .user-kpis div {{
      background: #faf6ee;
      border-radius: 14px;
      padding: 10px;
    }}
    .user-kpis span {{
      display: block;
      color: var(--muted);
      font-size: 11px;
      margin-bottom: 4px;
      text-transform: uppercase;
      letter-spacing: 0.08em;
    }}
    .user-kpis strong {{
      font-size: 16px;
    }}
    .user-why {{
      color: var(--ink);
      line-height: 1.65;
      font-size: 14px;
      margin-bottom: 10px;
    }}
    .user-advice {{
      display: grid;
      gap: 8px;
      color: var(--muted);
      font-size: 13px;
    }}
    .empty-state {{
      text-align: center;
      padding: 28px;
      color: var(--muted);
      border: 1px dashed var(--line);
      border-radius: 18px;
      background: rgba(255,255,255,0.55);
    }}
    @media (max-width: 980px) {{
      .hero, .bench-wrap, .chart-grid, .playbook-grid, .action-grid, .user-grid {{
        grid-template-columns: 1fr;
      }}
      .metric-grid.small, .metric-grid {{
        grid-template-columns: repeat(2, minmax(0, 1fr));
      }}
    }}
    @media (max-width: 640px) {{
      .shell {{
        width: calc(100% - 22px);
      }}
      .hero {{
        padding: 20px;
      }}
      .metric-grid.small, .metric-grid, .user-kpis {{
        grid-template-columns: 1fr;
      }}
    }}
  </style>
</head>
<body>
  <div class="shell">
    <section class="hero">
      <div>
        <div class="section-kicker">Benchmark ML Policy</div>
        <h1>从“补贴有效吗”走到“谁该发券、怎么发、发多少”</h1>
        <p>
          这版 demo 直接读取当前 benchmark policy 结果、AIPW 主结果和预算 frontier，
          把因果识别、策略分层和用户级动作建议放进一张页面里。它更接近答辩展示，也更接近后续做 agent 的产品底座。
        </p>
        <div class="hero-note">当前主口径：HGB trimmed AIPW + benchmark policy offline evaluation</div>
      </div>
      <div class="metric-grid">
        <div class="metric-card"><span>评分月份</span><strong>{html.escape(str(summary_payload['score_month']))}</strong></div>
        <div class="metric-card"><span>用户池</span><strong>{fmt_num(summary_payload['user_count'], 0)}</strong></div>
        <div class="metric-card"><span>最佳动作</span><strong>{html.escape(str(summary_payload['top_action']))}</strong></div>
        <div class="metric-card"><span>最佳动作 ROI</span><strong>{fmt_num(summary_payload['top_action_roi'], 3)}</strong></div>
        <div class="metric-card"><span>Trimmed ATE: GMV</span><strong>{fmt_num(headline['ate'] if headline else None, 2)}</strong></div>
        <div class="metric-card"><span>Trimmed ATE: Orders</span><strong>{fmt_num(headline_orders['ate'] if headline_orders else None, 2)}</strong></div>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <div>
          <div class="section-kicker">Readout</div>
          <h2>一句话解读</h2>
        </div>
      </div>
      <p class="muted">
        当前结果更支持“缩窄补贴覆盖、只保留顶部重点发券池”的策略，而不是继续做普发。因果结果显示发券对次月 GMV 和订单有正向增量，
        但 trimmed 后量级显著收缩；离线 policy 评估里也只有 <strong>重点发券</strong> 这档还保留正 ROI proxy。
      </p>
    </section>

    <section class="section">
      <div class="section-head">
        <div>
          <div class="section-kicker">Benchmark</div>
          <h2>因果基准与偏差检查</h2>
        </div>
        <div class="muted">先证明“补贴并非完全无效”，再讨论“补给谁更值”。</div>
      </div>
      {benchmark_table_html(aipw_results, placebo_results, sensitivity)}
    </section>

    <section class="section">
      <div class="section-head">
        <div>
          <div class="section-kicker">Policy Actions</div>
          <h2>动作分层离线评估</h2>
        </div>
        <div class="muted">重点观察 ROI proxy、估计增量 GMV 和平均成本是否能同时成立。</div>
      </div>
      <div class="action-grid">
        {action_card_html(offline_eval)}
      </div>
      <div style="margin-top: 18px;">
        <table class="data-table">
          <thead>
            <tr><th>推荐动作</th><th>用户数</th><th>覆盖占比</th></tr>
          </thead>
          <tbody>
            {dist_rows}
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <div>
          <div class="section-kicker">Budget Frontier</div>
          <h2>预算扩量边界</h2>
        </div>
        <div class="muted">GMV 目标还能扩，利润目标只适合保留很小一段顶部池。</div>
      </div>
      <div class="chart-grid">
        {svg_line_chart(frontier_gmv, "target_share", "effect_per_cost", "GMV frontier", "单位成本效应", "#d95d39")}
        {svg_line_chart(frontier_profit, "target_share", "effect_per_cost", "Profit frontier", "单位成本利润代理", "#1e6f78")}
      </div>
      <div style="margin-top: 18px;">
        <table class="data-table">
          <thead>
            <tr><th>目标</th><th>最佳预算占比</th><th>入选用户数</th><th>组合单位成本回报</th></tr>
          </thead>
          <tbody>
            {''.join(budget_summary_rows) if budget_summary_rows else '<tr><td colspan="4">暂无预算结果</td></tr>'}
          </tbody>
        </table>
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <div>
          <div class="section-kicker">Playbook</div>
          <h2>策略手册</h2>
        </div>
        <div class="muted">把模型分数翻译成运营动作，而不是停留在“高分用户名单”。</div>
      </div>
      <div class="playbook-grid">
        {strategy_html(strategy_playbook)}
      </div>
    </section>

    <section class="section">
      <div class="section-head">
        <div>
          <div class="section-kicker">User Recommendations</div>
          <h2>Top 用户建议池</h2>
        </div>
        <div class="muted">支持按动作筛选，适合直接做 demo 演示“系统为什么给这个人这个建议”。</div>
      </div>
      <div class="toolbar">
        <input id="searchInput" type="search" placeholder="搜索 User_id / 人群 / 建议">
        <select id="actionFilter">
          <option value="">全部动作</option>
          {''.join(f"<option value='{html.escape(a)}'>{html.escape(a)}</option>" for a in summary_payload['actions'])}
        </select>
      </div>
      <div id="userGrid" class="user-grid"></div>
      <div id="emptyState" class="empty-state" style="display:none;">没有匹配到用户，换个筛选条件试试。</div>
    </section>
  </div>

  <script>
    const users = {top_users_json};

    function fmt(value, digits = 1) {{
      if (value === null || value === undefined || Number.isNaN(Number(value))) return "-";
      return Number(value).toLocaleString("zh-CN", {{
        minimumFractionDigits: digits,
        maximumFractionDigits: digits
      }});
    }}

    function renderUsers() {{
      const query = document.getElementById("searchInput").value.trim().toLowerCase();
      const action = document.getElementById("actionFilter").value;
      const filtered = users.filter((row) => {{
        const haystack = [
          row.User_id,
          row.recommended_action,
          row.target_persona,
          row.why_summary,
          row.coupon_type
        ].join(" ").toLowerCase();
        const matchQuery = !query || haystack.includes(query);
        const matchAction = !action || row.recommended_action === action;
        return matchQuery && matchAction;
      }});

      const grid = document.getElementById("userGrid");
      const empty = document.getElementById("emptyState");
      if (!filtered.length) {{
        grid.innerHTML = "";
        empty.style.display = "block";
        return;
      }}
      empty.style.display = "none";
      grid.innerHTML = filtered.map((row) => `
        <article class="user-card">
          <h4>${{row.recommended_action}} · ${{row.target_persona}}</h4>
          <div class="user-meta">User_id: ${{row.User_id}} | 城市: ${{row.city_rank ?? "-"}} | BU 数: ${{fmt(row.transacted_bu_count, 0)}}</div>
          <div class="user-kpis">
            <div><span>优先级</span><strong>${{fmt(row.priority_score, 2)}}</strong></div>
            <div><span>估计增量 GMV</span><strong>${{fmt(row.estimated_incremental_gmv, 1)}}</strong></div>
            <div><span>利润代理</span><strong>${{fmt(row.estimated_incremental_profit_proxy, 1)}}</strong></div>
          </div>
          <div class="user-why">${{row.why_summary ?? "-"}}</div>
          <div class="user-advice">
            <div><strong>券型：</strong>${{row.coupon_type ?? "-"}}</div>
            <div><strong>触发时机：</strong>${{row.send_timing ?? "-"}}</div>
            <div><strong>频率：</strong>${{row.send_frequency ?? "-"}}</div>
            <div><strong>监控 KPI：</strong>${{row.monitor_kpi ?? "-"}}</div>
          </div>
        </article>
      `).join("");
    }}

    document.getElementById("searchInput").addEventListener("input", renderUsers);
    document.getElementById("actionFilter").addEventListener("change", renderUsers);
    renderUsers();
  </script>
</body>
</html>
"""


def build_demo() -> None:
    offline_eval = read_csv(OFFLINE_EVAL_PATH)
    latest_scores = read_csv(LATEST_SCORE_PATH)
    top_scores = read_csv(TOP_SCORE_PATH)
    strategy_playbook = read_csv(STRATEGY_PLAYBOOK_PATH)
    frontier_gmv = read_csv(FRONTIER_GMV_PATH)
    frontier_profit = read_csv(FRONTIER_PROFIT_PATH)
    budget_gmv = read_csv(BUDGET_GMV_PATH)
    budget_profit = read_csv(BUDGET_PROFIT_PATH)
    aipw_results = read_csv(AIPW_PATH)
    placebo_results = read_csv(PLACEBO_PATH)
    sensitivity = read_csv(SENSITIVITY_PATH) if SENSITIVITY_PATH.exists() else pd.DataFrame()

    summary_payload = build_summary_payload(
        offline_eval=offline_eval,
        latest_scores=latest_scores,
        aipw_results=aipw_results,
        placebo_results=placebo_results,
        sensitivity=sensitivity,
    )
    top_users = build_top_users(top_scores)
    html_text = build_html(
        summary_payload=summary_payload,
        offline_eval=offline_eval,
        latest_scores=latest_scores,
        top_users=top_users,
        strategy_playbook=strategy_playbook,
        frontier_gmv=frontier_gmv,
        frontier_profit=frontier_profit,
        budget_gmv=budget_gmv,
        budget_profit=budget_profit,
        aipw_results=aipw_results,
        placebo_results=placebo_results,
        sensitivity=sensitivity,
    )

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    DEMO_HTML_PATH.write_text(html_text, encoding="utf-8")
    DEMO_SUMMARY_PATH.write_text(json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    DEMO_USERS_PATH.write_text(json.dumps(top_users, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Built demo html:    {DEMO_HTML_PATH}")
    print(f"Built summary json: {DEMO_SUMMARY_PATH}")
    print(f"Built top users:    {DEMO_USERS_PATH}")


def serve_demo(port: int) -> None:
    build_demo()
    handler = partial(SimpleHTTPRequestHandler, directory=str(DEMO_DIR))
    url = f"http://127.0.0.1:{port}/{DEMO_HTML_PATH.name}"
    print(f"Serving demo at {url}")
    webbrowser.open(url)
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        server.serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or serve benchmark ML policy demo v2.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("build", help="Generate the static benchmark policy HTML demo.")
    serve_parser = subparsers.add_parser("serve", help="Generate and serve the HTML demo locally.")
    serve_parser.add_argument("--port", type=int, default=8766)
    args = parser.parse_args()

    if args.command == "build":
        build_demo()
    else:
        serve_demo(args.port)


if __name__ == "__main__":
    main()
