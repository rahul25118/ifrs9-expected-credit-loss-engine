# IFRS-9 / Ind AS 109 Expected Credit Loss (ECL) Modeling Engine

Production-grade **Expected Credit Loss ($\text{ECL} = \text{PD} \times \text{LGD} \times \text{EAD}$)** credit risk provisioning and macroeconomic stress-testing engine aligned with **IFRS 9 / Ind AS 109** and **RBI Master Directions**.

## Core Architecture
1. **3-Stage Impairment Staging Engine:**
   - **Stage 1 (12-Month ECL):** Performing assets (`DPD <= 30`, no SICR trigger).
   - **Stage 2 (Lifetime ECL):** Underperforming assets (`31 <= DPD <= 89` or significant credit deterioration / CIBIL drop >= 50 pts).
   - **Stage 3 (Lifetime ECL — Credit Impaired):** Defaulted / NPA assets (`DPD >= 90`).
2. **Calibrated Component Models (`PD`, `LGD`, `EAD`):**
   - **PD Model:** Calibrated LightGBM + Logistic Regression point-in-time (PiT) PD adjusted via Merton-Vasicek single-factor macroeconomic scalar (GDP Growth, RBI Repo Rate, CPI Inflation).
   - **LGD Model:** Collateral-aware Loss Given Default incorporating secured haircut, recovery lag discounting (EIR), and downturn LGD stress.
   - **EAD Model:** Amortization-adjusted Exposure at Default with Credit Conversion Factor (CCF) for undrawn limits.
3. **Probability-Weighted Multi-Scenario Provisioning:**
   - Computes weighted ECL across **Baseline**, **Adverse (Stress)**, and **Optimistic** macro regimes.
4. **Regulatory Excel Export:**
   - One-click multi-sheet `.xlsx` audit pack (Executive Summary, Stage-wise Provisioning, Loan-Level ECL Schedule).
