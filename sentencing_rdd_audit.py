"""
Algorithmic Risk Assessment & Sentencing Due Process: Local-Linear RDD & Parity Audit
Author: Travis Hogner, J.D., Ph.D.

1. Estimates the local Average Treatment Effect (LATE) at a discrete algorithmic risk-classification
   cutoff (c = 60.0) on custodial sentence length using triangular-kernel Weighted Least Squares (WLS)
   local-linear Regression Discontinuity Design (RDD) with HC1 robust standard errors.
2. Conducts a pre-cutoff vs. post-cutoff running-variable bunching/manipulation binomial test.
3. Audits Equalized Odds (False Positive Rate & False Negative Rate parity) and calibration accuracy
   relevant to Fifth/Fourteenth Amendment procedural due process scrutiny.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import binomtest
import statsmodels.formula.api as smf


def generate_sentencing_cohort(n: int = 3000, cutoff: float = 60.0, seed: int = 2018) -> pd.DataFrame:
    """Simulates sentencing docket records around an algorithmic 'High-Risk' custody recommendation cutoff."""
    rng = np.random.default_rng(seed)
    group = rng.choice(["Group_A", "Group_B"], size=n, p=[0.55, 0.45])

    # Continuous composite risk score on [20, 100] without administrative manipulation at c = 60
    raw_score = np.clip(rng.normal(58.0, 13.5, size=n), 20.0, 99.5)
    high_risk_flag = (raw_score >= cutoff).astype(int)

    # Underlying 2-year recidivism outcome correlated with risk score, plus noisy score error for Group_B
    true_latent_propensity = -2.35 + 0.038 * raw_score - 0.18 * (group == "Group_B").astype(float)
    recid_prob = 1.0 / (1.0 + np.exp(-true_latent_propensity))
    actual_recidivism = (rng.random(n) < recid_prob).astype(int)

    # Custodial sentence months: smooth baseline slope + discrete +7.4 month jump at the High-Risk label threshold
    centered = raw_score - cutoff
    sentence_months = np.maximum(
        0.0,
        18.0
        + 0.42 * centered
        + 0.002 * (centered ** 2)
        + 7.40 * high_risk_flag
        + rng.normal(0.0, 3.8, size=n),
    )

    return pd.DataFrame(
        {
            "case_id": [f"SENT-{i:04d}" for i in range(n)],
            "demographic_stratum": group,
            "risk_score": np.round(raw_score, 3),
            "centered_score": np.round(centered, 3),
            "high_risk_recommendation": high_risk_flag,
            "sentence_months": np.round(sentence_months, 2),
            "observed_recidivism_2yr": actual_recidivism,
        }
    )


def estimate_local_linear_rdd(df: pd.DataFrame, bandwidth: float = 10.0) -> dict:
    """Estimates triangular-kernel local-linear Sharp RDD within [c - h, c + h] with HC1 robust SEs."""
    sub = df[df["centered_score"].abs() <= bandwidth].copy()
    sub["tri_weight"] = 1.0 - (sub["centered_score"].abs() / bandwidth)

    wls_fit = smf.wls(
        "sentence_months ~ high_risk_recommendation * centered_score",
        data=sub,
        weights=sub["tri_weight"],
    ).fit(cov_type="HC1")

    # Local density continuity check in a narrow +/- 1.5 point bin around cutoff (McCrary intuition)
    just_below = int(((df["centered_score"] >= -1.5) & (df["centered_score"] < 0.0)).sum())
    just_above = int(((df["centered_score"] >= 0.0) & (df["centered_score"] <= 1.5)).sum())
    density_pval = float(binomtest(just_above, just_below + just_above, p=0.5).pvalue)

    return {
        "Bandwidth_Points": bandwidth,
        "Effective_Window_N": len(sub),
        "LATE_Custody_Jump_Months": round(float(wls_fit.params["high_risk_recommendation"]), 4),
        "Robust_HC1_SE": round(float(wls_fit.bse["high_risk_recommendation"]), 4),
        "t_Statistic": round(float(wls_fit.tvalues["high_risk_recommendation"]), 2),
        "p_Value": float(wls_fit.pvalues["high_risk_recommendation"]),
        "Cutoff_Density_Binomial_pValue": round(density_pval, 4),
        "No_Score_Manipulation_Pass": bool(density_pval > 0.05),
    }


def audit_subgroup_error_parity(df: pd.DataFrame) -> pd.DataFrame:
    """Computes False Positive Rate (FPR), False Negative Rate (FNR), and Positive Predictive Value by stratum."""
    records = []
    for g, sub in df.groupby("demographic_stratum"):
        non_recid = sub[sub["observed_recidivism_2yr"] == 0]
        recid = sub[sub["observed_recidivism_2yr"] == 1]
        flagged = sub[sub["high_risk_recommendation"] == 1]

        fpr = float(non_recid["high_risk_recommendation"].mean()) if len(non_recid) else 0.0
        fnr = float(1.0 - recid["high_risk_recommendation"].mean()) if len(recid) else 0.0
        ppv = float(flagged["observed_recidivism_2yr"].mean()) if len(flagged) else 0.0

        records.append(
            {
                "Stratum": g,
                "N_Defendants": len(sub),
                "HighRisk_Flag_Rate": round(float(sub["high_risk_recommendation"].mean()), 4),
                "False_Positive_Rate_FPR": round(fpr, 4),
                "False_Negative_Rate_FNR": round(fnr, 4),
                "Predictive_Calibration_PPV": round(ppv, 4),
            }
        )
    return pd.DataFrame(records)


def main() -> None:
    out_dir = Path("output")
    out_dir.mkdir(exist_ok=True)

    cohort = generate_sentencing_cohort()
    rdd_summary = estimate_local_linear_rdd(cohort, bandwidth=10.0)
    parity_df = audit_subgroup_error_parity(cohort)

    pd.DataFrame([rdd_summary]).to_csv(out_dir / "rdd_cutoff_treatment_effect.csv", index=False)
    parity_df.to_csv(out_dir / "due_process_fairness_parity.csv", index=False)

    print("=== Local-Linear Sharp RDD Estimate at High-Risk Threshold (c = 60) ===")
    print(rdd_summary)
    print("\n=== Subgroup Error-Rate & Calibration Parity Audit ===")
    print(parity_df.to_string(index=False))


if __name__ == "__main__":
    main()
