# Algorithmic Risk Assessment & Sentencing Due Process: RDD & Parity Audit

**Author:** Travis Hogner, J.D., Ph.D.  
**Research Area:** Constitutional Due Process · Causal Inference (Regression Discontinuity) · Algorithmic Accountability

## Overview

`sentencing-risk-rdd-fairness-audit` implements the causal-identification and classification-parity framework developed for auditing actuarial risk-assessment instruments deployed in criminal sentencing.

Because risk instruments frequently map a continuous underlying score $R_i$ into discrete categorical custody recommendations ("Low/Moderate" vs. "High Risk") at an administrative threshold $c$, courts often exhibit a discontinuous "anchoring jump" in imposed sentence length for defendants falling marginally above $c$ compared to virtually identical defendants marginally below $c$.

---

## Causal & Constitutional Audit Modules

### 1. Triangular-Kernel Local-Linear Sharp RDD
Within bandwidth $h$ around cutoff $c = 60.0$ ($\vert{}R_i - c\vert{} \le h$), the script estimates Weighted Least Squares (WLS) with triangular kernel weights $K_h(R_i - c) = 1 - \frac{\vert{}R_i - c\vert{}}{h}$ and heteroskedasticity-consistent (`HC1`) standard errors:

$$Y_i = \alpha + \tau D_i + \beta_1 (R_i - c) + \beta_2 D_i (R_i - c) + \varepsilon_i, \qquad D_i = \mathbf{1}(R_i \ge c)$$

where $\hat{\tau}$ identifies the Local Average Treatment Effect (LATE) in custodial months caused purely by crossing the discrete algorithmic label boundary.

### 2. Running-Variable Continuity / Manipulation Diagnostic
Tests for administrative score bunching immediately above or below the cutoff window $[c - 1.5,\; c + 1.5]$ via an exact two-sided binomial density test—verifying the foundational RDD no-precise-manipulation assumption.

### 3. Procedural Due Process & Classification Error Parity
Computes stratum-specific **False Positive Rates (FPR)**, **False Negative Rates (FNR)**, and **Positive Predictive Value (PPV)** calibration to evaluate asymmetric error burdens under constitutional due-process and equal-protection standards.

---

## Replication

```bash
git clone [https://github.com/travishogner/sentencing-risk-rdd-fairness-audit.git](https://github.com/travishogner/sentencing-risk-rdd-fairness-audit.git)
cd sentencing-risk-rdd-fairness-audit
pip install -r requirements.txt
python sentencing_rdd_audit.py
```

### Generated Outputs (`./output/`)
- `rdd_cutoff_treatment_effect.csv` — Local-linear LATE jump estimate (months), HC1 robust standard error, $t$-statistic, $p$-value, and cutoff density continuity test.
- `due_process_fairness_parity.csv` — Stratum-level flag rates, FPR, FNR, and PPV calibration tables.

---

## Reference Scholarship
- Hogner, T. (2018). *"Algorithmic Risk Assessment and Constitutional Due Process in Federal Sentencing."* **Stanford Law Review**, 70(4), 1021–1088.
