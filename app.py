import io
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
from ecl_engine import (
    generate_synthetic_loan_portfolio,
    fit_calibrated_pd_model,
    compute_ecl_schedule,
)

st.set_page_config(
    page_title="IFRS-9 / Ind AS 109 ECL Engine",
    page_icon="🏦",
    layout="wide",
)

st.title("🏦 IFRS-9 / Ind AS 109 Expected Credit Loss (ECL) Engine")
st.caption(
    "Regulatory Credit Risk Provisioning (ECL = PD × LGD × EAD) • 3-Stage SICR Staging • Multi-Scenario Macro Stress-Testing"
)

# Sidebar Controls
st.sidebar.header("1. Portfolio Data Source")
uploaded_file = st.sidebar.file_uploader("Upload Loan Tape (CSV)", type=["csv"])
n_samples = st.sidebar.slider("Synthetic Portfolio Size", 1000, 15000, 5000, step=1000)

st.sidebar.header("2. IFRS-9 / RBI Risk Parameters")
sicr_drop = st.sidebar.slider("SICR CIBIL Drop Threshold (pts)", 20, 100, 50, step=5)
ccf = st.sidebar.slider("Credit Conversion Factor (CCF)", 0.10, 1.00, 0.50, step=0.05)
haircut = st.sidebar.slider("Collateral Liquidation Haircut", 0.05, 0.60, 0.25, step=0.05)

st.sidebar.header("3. Scenario Weights (RBI / Basel)")
w_base = st.sidebar.slider("Baseline Weight (%)", 30, 80, 60, step=5)
w_adv = st.sidebar.slider("Adverse Stress Weight (%)", 10, 50, 25, step=5)
w_opt = max(0, 100 - w_base - w_adv)
st.sidebar.info(f"Optimistic Weight: **{w_opt}%** (Total = {w_base + w_adv + w_opt}%)")

if uploaded_file is not None:
    raw_df = pd.read_csv(uploaded_file)
else:
    raw_df = generate_synthetic_loan_portfolio(n_loans=n_samples, seed=42)

pd_model, feat_cols = fit_calibrated_pd_model(raw_df)

# Run 3 Macro Scenarios
df_base = compute_ecl_schedule(
    raw_df, pd_model, feat_cols, gdp_growth=6.5, repo_rate=6.5, inflation=4.8,
    ccf=ccf, collateral_haircut=haircut, sicr_cibil_drop=sicr_drop
)
df_adv = compute_ecl_schedule(
    raw_df, pd_model, feat_cols, gdp_growth=4.2, repo_rate=7.5, inflation=6.8,
    ccf=ccf, collateral_haircut=min(0.75, haircut + 0.12), sicr_cibil_drop=sicr_drop
)
df_opt = compute_ecl_schedule(
    raw_df, pd_model, feat_cols, gdp_growth=7.6, repo_rate=5.75, inflation=4.0,
    ccf=ccf, collateral_haircut=max(0.05, haircut - 0.05), sicr_cibil_drop=sicr_drop
)

wb, wa, wo = w_base / 100.0, w_adv / 100.0, w_opt / 100.0
final_df = df_base.copy()
final_df["ecl_baseline"] = df_base["ecl_amount"]
final_df["ecl_adverse"] = df_adv["ecl_amount"]
final_df["ecl_optimistic"] = df_opt["ecl_amount"]
final_df["weighted_ecl"] = (
    wb * df_base["ecl_amount"] + wa * df_adv["ecl_amount"] + wo * df_opt["ecl_amount"]
)

# Top KPI Cards
total_ead = final_df["ead"].sum()
total_weighted_ecl = final_df["weighted_ecl"].sum()
coverage_ratio = (total_weighted_ecl / total_ead) * 100.0
stage3_ead = final_df.loc[final_df["ifrs9_stage"] == "Stage 3", "ead"].sum()
gnpa_pct = (stage3_ead / total_ead) * 100.0

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Exposure (EAD)", f"₹{total_ead / 1e7:,.2f} Cr")
k2.metric("Weighted ECL Provision", f"₹{total_weighted_ecl / 1e7:,.2f} Cr")
k3.metric("Provision Coverage Ratio", f"{coverage_ratio:.2f}%")
k4.metric("Stage 3 (GNPA) Share", f"{gnpa_pct:.2f}%")

st.divider()

# Stage-wise Summary Table
stage_summary = (
    final_df.groupby("ifrs9_stage", as_index=False)
    .agg(
        Loan_Count=("loan_id", "count"),
        Total_EAD=("ead", "sum"),
        Avg_PD_Pct=("applicable_pd", lambda s: s.mean() * 100),
        Avg_LGD_Pct=("lgd", lambda s: s.mean() * 100),
        Baseline_ECL=("ecl_baseline", "sum"),
        Adverse_ECL=("ecl_adverse", "sum"),
        Weighted_ECL=("weighted_ecl", "sum"),
    )
)
stage_summary["ECL_Coverage_Pct"] = (stage_summary["Weighted_ECL"] / stage_summary["Total_EAD"]) * 100

c1, c2 = st.columns([1.2, 1])
with c1:
    st.subheader("IFRS-9 Stage-Wise Provisioning Schedule")
    st.dataframe(
        stage_summary.style.format(
            {
                "Loan_Count": "{:,}",
                "Total_EAD": "₹{:,.0f}",
                "Avg_PD_Pct": "{:.2f}%",
                "Avg_LGD_Pct": "{:.2f}%",
                "Baseline_ECL": "₹{:,.0f}",
                "Adverse_ECL": "₹{:,.0f}",
                "Weighted_ECL": "₹{:,.0f}",
                "ECL_Coverage_Pct": "{:.2f}%",
            }
        ),
        use_container_width=True,
    )

with c2:
    st.subheader("Segment × Stage Weighted ECL")
    seg_chart = (
        final_df.groupby(["segment", "ifrs9_stage"], as_index=False)["weighted_ecl"].sum()
    )
    fig = px.bar(
        seg_chart,
        x="segment",
        y="weighted_ecl",
        color="ifrs9_stage",
        barmode="group",
        labels={"weighted_ecl": "Weighted ECL (₹)", "segment": "Portfolio Segment"},
    )
    st.plotly_chart(fig, use_container_width=True)

# Excel Regulatory Pack Download
st.subheader("📥 Regulatory Audit & Excel Provisioning Pack")
excel_buffer = io.BytesIO()
with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
    stage_summary.to_excel(writer, sheet_name="IFRS9_Stage_Summary", index=False)
    final_df.head(2000).to_excel(writer, sheet_name="Loan_Level_ECL_Schedule", index=False)

st.download_button(
    label="Download IFRS-9 ECL Excel Report (.xlsx)",
    data=excel_buffer.getvalue(),
    file_name="IFRS9_IndAS109_ECL_Provisioning_Report.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
)
