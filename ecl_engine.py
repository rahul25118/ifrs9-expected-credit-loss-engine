import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def generate_synthetic_loan_portfolio(n_loans: int = 5000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    segments = rng.choice(
        ["Retail Home Loan", "Vehicle Finance", "MSME Working Capital", "Personal Unsecured"],
        size=n_loans,
        p=[0.30, 0.28, 0.24, 0.18],
    )
    orig_cibil = rng.normal(735, 55, size=n_loans).clip(520, 880).astype(int)
    cibil_delta = rng.normal(-8, 28, size=n_loans).astype(int)
    curr_cibil = (orig_cibil + cibil_delta).clip(480, 890)

    dpd_probs = [0.78, 0.11, 0.06, 0.05]
    dpd_bucket = rng.choice([0, 1, 2, 3], size=n_loans, p=dpd_probs)
    dpd = np.where(
        dpd_bucket == 0,
        rng.integers(0, 15, size=n_loans),
        np.where(
            dpd_bucket == 1,
            rng.integers(15, 31, size=n_loans),
            np.where(
                dpd_bucket == 2,
                rng.integers(31, 90, size=n_loans),
                rng.integers(90, 240, size=n_loans),
            ),
        ),
    )

    sanctioned_amt = np.where(
        segments == "Retail Home Loan",
        rng.uniform(15_00_000, 85_00_000, size=n_loans),
        np.where(
            segments == "MSME Working Capital",
            rng.uniform(5_00_000, 45_00_000, size=n_loans),
            np.where(
                segments == "Vehicle Finance",
                rng.uniform(2_50_000, 14_00_000, size=n_loans),
                rng.uniform(50_000, 6_00_000, size=n_loans),
            ),
        ),
    ).round(0)

    utilization = rng.uniform(0.45, 0.98, size=n_loans)
    outstanding_principal = (sanctioned_amt * utilization).round(0)
    undrawn_limit = (sanctioned_amt - outstanding_principal).clip(0)

    collateral_value = np.where(
        segments == "Retail Home Loan",
        sanctioned_amt * rng.uniform(1.15, 1.55, size=n_loans),
        np.where(
            segments == "Vehicle Finance",
            sanctioned_amt * rng.uniform(0.75, 1.10, size=n_loans),
            np.where(
                segments == "MSME Working Capital",
                sanctioned_amt * rng.uniform(0.50, 0.95, size=n_loans),
                0.0,
            ),
        ),
    ).round(0)

    remaining_tenure_yrs = np.where(
        segments == "Retail Home Loan",
        rng.integers(3, 18, size=n_loans),
        np.where(
            segments == "MSME Working Capital",
            rng.integers(1, 6, size=n_loans),
            rng.integers(1, 5, size=n_loans),
        ),
    )

    eir = np.where(
        segments == "Retail Home Loan",
        rng.uniform(0.082, 0.098, size=n_loans),
        np.where(
            segments == "Vehicle Finance",
            rng.uniform(0.105, 0.145, size=n_loans),
            np.where(
                segments == "MSME Working Capital",
                rng.uniform(0.115, 0.160, size=n_loans),
                rng.uniform(0.140, 0.210, size=n_loans),
            ),
        ),
    ).round(4)

    # Synthetic historical default label for PD model calibration
    logit = (
        -3.2
        + 0.032 * np.minimum(dpd, 120)
        - 0.011 * (curr_cibil - 700)
        + 0.65 * (segments == "Personal Unsecured").astype(float)
        + 0.30 * (segments == "MSME Working Capital").astype(float)
    )
    true_prob = 1.0 / (1.0 + np.exp(-logit))
    default_12m = rng.binomial(1, true_prob.clip(0.002, 0.98))

    return pd.DataFrame(
        {
            "loan_id": [f"LN-{100000 + i}" for i in range(n_loans)],
            "segment": segments,
            "orig_cibil": orig_cibil,
            "curr_cibil": curr_cibil,
            "dpd": dpd,
            "outstanding_principal": outstanding_principal,
            "undrawn_limit": undrawn_limit,
            "collateral_value": collateral_value,
            "remaining_tenure_yrs": remaining_tenure_yrs,
            "eir": eir,
            "default_12m": default_12m,
        }
    )


def assign_ifrs9_stage(df: pd.DataFrame, sicr_cibil_drop: int = 50) -> pd.Series:
    cibil_drop = df["orig_cibil"] - df["curr_cibil"]
    stage = np.where(
        df["dpd"] >= 90,
        "Stage 3",
        np.where((df["dpd"] >= 31) | (cibil_drop >= sicr_cibil_drop), "Stage 2", "Stage 1"),
    )
    return pd.Series(stage, index=df.index, name="ifrs9_stage")


def fit_calibrated_pd_model(df: pd.DataFrame):
    features = pd.get_dummies(
        df[["dpd", "curr_cibil", "outstanding_principal", "eir", "segment"]],
        drop_first=True,
    )
    base_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    cal_clf = CalibratedClassifierCV(base_clf, cv=3, method="isotonic")
    cal_clf.fit(features, df["default_12m"])
    return cal_clf, features.columns.tolist()


def compute_ecl_schedule(
    df: pd.DataFrame,
    pd_model,
    feature_cols: list,
    gdp_growth: float = 6.5,
    repo_rate: float = 6.5,
    inflation: float = 4.8,
    ccf: float = 0.50,
    collateral_haircut: float = 0.25,
    sicr_cibil_drop: int = 50,
) -> pd.DataFrame:
    out = df.copy()
    out["ifrs9_stage"] = assign_ifrs9_stage(out, sicr_cibil_drop=sicr_cibil_drop)

    X = pd.get_dummies(
        out[["dpd", "curr_cibil", "outstanding_principal", "eir", "segment"]],
        drop_first=True,
    ).reindex(columns=feature_cols, fill_value=0)

    ttc_pd_12m = pd_model.predict_proba(X)[:, 1].clip(0.001, 0.99)

    # Point-in-Time (PiT) Macroeconomic Overlay Scalar
    macro_z = (
        -0.18 * (gdp_growth - 6.5)
        + 0.22 * (repo_rate - 6.5)
        + 0.12 * (inflation - 4.8)
    )
    macro_multiplier = float(np.exp(macro_z))
    pit_pd_12m = (ttc_pd_12m * macro_multiplier).clip(0.001, 0.995)
    pit_pd_12m = np.where(out["ifrs9_stage"] == "Stage 3", 1.0, pit_pd_12m)

    # Cumulative Lifetime PD via discrete hazard survival curve: 1 - (1 - PD_12m)^T
    eff_tenure = np.where(out["ifrs9_stage"] == "Stage 1", 1.0, out["remaining_tenure_yrs"].clip(1, 15))
    applicable_pd = np.where(
        out["ifrs9_stage"] == "Stage 3",
        1.0,
        1.0 - np.power(1.0 - pit_pd_12m, eff_tenure),
    )

    # EAD = Outstanding Principal + CCF * Undrawn Limit
    ead = out["outstanding_principal"] + ccf * out["undrawn_limit"]

    # LGD = max(Floor, 1 - Net Recoverable Collateral / EAD) discounted by EIR
    net_collateral = out["collateral_value"] * (1.0 - collateral_haircut)
    recovery_ratio = np.where(ead > 0, (net_collateral / ead).clip(0.0, 0.90), 0.0)
    discount_factor = 1.0 / np.power(1.0 + out["eir"], 1.5)
    lgd = (1.0 - recovery_ratio * discount_factor).clip(0.10, 0.90)

    ecl = applicable_pd * lgd * ead

    out["pd_12m_pit"] = pit_pd_12m
    out["applicable_pd"] = applicable_pd
    out["lgd"] = lgd
    out["ead"] = ead
    out["ecl_amount"] = ecl
    return out
