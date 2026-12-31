# Chapter 24: Credit Risk — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 24 (pp. 562–586)

> **Chapter Thesis:** Credit risk is described by three objects: **how likely** default is (a hazard rate), **how much** is lost (one minus recovery), and **how defaults cluster** (correlation). Each can be estimated under the real-world measure $\mathbb{P}$ or the risk-neutral measure $\mathbb{Q}$, and the two give very different answers. Pricing (bond spreads, CVA, DVA) uses $\mathbb{Q}$; loss forecasting and capital (credit VaR) use $\mathbb{P}$. Correlation is the thread that joins the chapter: it is the main reason $\mathbb{Q}$ exceeds $\mathbb{P}$, and it is what turns a 2% average default rate into a 12.8% worst case.

---

## Table of Contents

1. [Big-Picture Foundations, Notation & Numbering](#1-big-picture-foundations-notation--numbering)
2. [Section 24.1 — Credit Ratings](#2-section-241--credit-ratings)
3. [Section 24.2 — Historical Default Probabilities & Hazard Rates](#3-section-242--historical-default-probabilities--hazard-rates)
4. [Section 24.3 — Recovery Rates](#4-section-243--recovery-rates)
5. [Section 24.4 — Default Probabilities from Bond Yield Spreads](#5-section-244--default-probabilities-from-bond-yield-spreads)
6. [Section 24.5 — Real-World vs. Risk-Neutral Default Probabilities](#6-section-245--real-world-vs-risk-neutral-default-probabilities)
7. [Section 24.6 — Equity Prices & Merton's Model](#7-section-246--equity-prices--mertons-model)
8. [Section 24.7 — Credit Risk in Derivatives: CVA, DVA & Mitigation](#8-section-247--credit-risk-in-derivatives-cva-dva--mitigation)
9. [Section 24.8 — Default Correlation & the Gaussian Copula](#9-section-248--default-correlation--the-gaussian-copula)
10. [Section 24.9 — Credit VaR, Vasicek & CreditMetrics](#10-section-249--credit-var-vasicek--creditmetrics)
11. [Advanced Quantitative Extensions](#11-advanced-quantitative-extensions)
12. [Complete Worked Solutions to All Practice Questions (24.1–24.29)](#12-complete-worked-solutions-to-all-practice-questions-2412429)
13. [Formula Sheet, Common Traps & Mastery Checklist](#13-formula-sheet-common-traps--mastery-checklist)
14. [Appendix — Python Verification Script](#14-appendix--python-verification-script)

---

## 1. Big-Picture Foundations, Notation & Numbering

### 1.1 The One-Line Decomposition
For a single exposure over a short period:

$$\text{Expected loss} = \underbrace{PD}_{\text{default probability}} \times \underbrace{LGD}_{1-R} \times \underbrace{EAD}_{\text{exposure at default}}$$

| Component | Where the chapter treats it | What makes it hard |
|---|---|---|
| $PD$ | 24.1–24.2 (ratings), 24.4 (spreads), 24.6 (equity) | $\mathbb{P}$ and $\mathbb{Q}$ estimates differ, by up to 17 times for Aaa |
| $LGD = 1-R$ | 24.3 | Recovery falls exactly when defaults rise |
| $EAD$ | 24.7 | For a derivative it is random: $\max(V_t,0)$ |
| Joint behaviour | 24.8–24.9 | Cannot be observed directly; needs a copula or structural model |

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $\tau$ | Default time |
| $V(t)$ | Survival probability to time $t$ (Section 24.2). Elsewhere $V$ is a firm's asset value or a portfolio value; context decides |
| $Q(t) = 1 - V(t)$ | Cumulative default probability by $t$ |
| $\lambda(t),\ \bar\lambda(t)$ | Hazard rate at $t$; average hazard rate over $[0,t]$ |
| $s(T)$ | Bond yield spread over the risk-free rate for maturity $T$ |
| $R$ | Recovery rate |
| $q_i,\ q_i^*$ | Risk-neutral probability that the counterparty / the bank defaults in interval $i$ |
| $v_i,\ v_i^*$ | PV of the expected loss to the bank / to the counterparty, given default in interval $i$ |
| $N(\cdot),\ N^{-1}(\cdot),\ n(\cdot)$ | Standard normal CDF, inverse CDF, density |
| $\rho$ | Copula correlation |

### 1.3 Numbering in the 11th Global Edition
Course notes based on other editions often use different numbers. This guide follows the numbers printed in this edition:

| Topic | Number in this edition |
|---|---|
| Survival and hazard rate | Eq. (24.1) |
| Spread approximation $\bar\lambda = s/(1-R)$ | Eq. (24.2), Example 24.1 |
| Exact hazard-rate bootstrap | Example 24.2 |
| Historical vs. bond-implied hazard rates | Table 24.2 |
| Expected excess return on bonds | Table 24.3 |
| Merton equations | Eqs. (24.3)–(24.4), Example 24.3 |
| Collateral and cure period; option CVA; forward CVA | Examples 24.4; 24.5; 24.6 |
| Simulating defaults with a copula | Example 24.7 |
| One-factor copula and conditional PD | Eqs. (24.7)–(24.9) |
| Vasicek worst-case default rate | **Eq. (24.10)** (the last numbered equation), Example 24.8 |
| Rating transition matrix | Table 24.4 (the last table) |

There is **no table of recovery rates by seniority** in this edition, and asset swaps appear only in Practice Question 24.19.

**Two slips in the printed text.** On p. 567 the seven-year hazard formula is attributed to "equation (24.10)"; it is the inverse of (24.1). On p. 582 the range in which the BBB company becomes A is printed with its limits reversed; it should be $-3.0618 \le x_B < -1.7866$.

---

## 2. Section 24.1 — Credit Ratings

Rating agencies (Moody's, S&P, Fitch) publish opinions on the creditworthiness of **corporate bonds**.

| Moody's | S&P / Fitch | Class | Finer grades |
|---|---|---|---|
| Aaa | AAA | Investment grade | Not subdivided |
| Aa | AA | Investment grade | Aa1, Aa2, Aa3 / AA+, AA, AA− |
| A | A | Investment grade | A1, A2, A3 / A+, A, A− |
| **Baa** | **BBB** | **Lowest investment grade** | Baa1–Baa3 / BBB+ to BBB− |
| Ba | BB | Non-investment grade ("speculative", "high yield", "junk") | Ba1–Ba3 / BB+ to BB− |
| B | B | Non-investment grade | B1–B3 / B+ to B− |
| Caa | CCC | Non-investment grade | Usually subdivided |
| Ca, C | CC, C | Non-investment grade | Usually not subdivided |

### 2.1 What a Rating Is and Is Not
- **It is a ranking.** The PD attached to a rating is an empirical average (Table 24.1), not a promise.
- **It is slow.** Ratings are revised relatively infrequently, which motivates market-based estimates from spreads (24.4) and equity (24.6).
- **The Baa3/BBB− boundary matters economically.** Many mandates, capital rules and collateral clauses refer to investment grade. A downgrade across it (a "fallen angel") can force sales or trigger collateral calls, so the rating change can itself worsen the credit.

---

## 3. Section 24.2 — Historical Default Probabilities & Hazard Rates

### 3.1 Table 24.1 — Average Cumulative Default Rates (%), 1981–2019 (S&P)

| Rating | 1y | 2y | 3y | 4y | 5y | 7y | 10y | 15y |
|---|---|---|---|---|---|---|---|---|
| AAA | 0.00 | 0.03 | 0.13 | 0.24 | 0.35 | 0.51 | 0.70 | 0.91 |
| AA | 0.02 | 0.06 | 0.12 | 0.21 | 0.31 | 0.50 | 0.72 | 1.02 |
| A | 0.05 | 0.14 | 0.23 | 0.35 | 0.47 | 0.79 | 1.24 | 1.89 |
| BBB | 0.16 | 0.45 | 0.78 | 1.17 | 1.58 | 2.33 | 3.32 | 4.69 |
| BB | 0.61 | 1.92 | 3.48 | 5.05 | 6.52 | 9.01 | 11.78 | 14.67 |
| B | 3.33 | 7.71 | 11.55 | 14.58 | 16.93 | 20.36 | 23.74 | 27.12 |
| CCC/C | 27.08 | 36.64 | 41.41 | 44.10 | 46.19 | 48.26 | 50.38 | 52.59 |

### 3.2 Unconditional vs. Conditional Default Probability
Take the CCC/C row, year 3:

- **Unconditional** (seen from today): $41.41\% - 36.64\% = 4.77\%$.
- **Survival to the end of year 2:** $100\% - 36.64\% = 63.36\%$.
- **Conditional** on surviving two years: $0.0477/0.6336 = 7.53\%$.

For the BBB row, the unconditional year-2 probability is $0.45\%-0.16\% = 0.29\%$.

> **Rule:** the conditional probability is never smaller than the unconditional one, because it divides by a survival probability $\le 1$. The gap is trivial for investment grade and large for CCC/C.

### 3.3 Hazard Rate: Derivation of Equation (24.1)
The **hazard rate** (default intensity) $\lambda(t)$ is defined so that $\lambda(t)\Delta t$ is the probability of default in $[t, t+\Delta t]$ **conditional on no earlier default**:

$$\lambda(t)\,\Delta t = \frac{V(t) - V(t+\Delta t)}{V(t)} \;\Longrightarrow\; \frac{dV}{dt} = -\lambda(t)V(t) \;\Longrightarrow\; V(t) = e^{-\int_0^t \lambda(u)\,du}$$

With $\bar\lambda(t) = \frac1t\int_0^t\lambda(u)\,du$:

$$\boxed{Q(t) = 1 - e^{-\bar\lambda(t)\,t}} \tag{24.1}$$

and, inverting, $\bar\lambda(t) = -\frac1t\ln[1-Q(t)]$.

**Three related quantities:**

| Quantity | Formula | Conditioned on survival? |
|---|---|---|
| Hazard rate | $\lambda(t)$ | Yes |
| Unconditional default density | $\lambda(t)V(t) = Q'(t)$ | No |
| Conditional PD over $[t_1,t_2]$ | $1 - e^{-\int_{t_1}^{t_2}\lambda}$ | Yes |

**Analogy with interest rates.** $V(t)$ behaves like a discount factor, $\bar\lambda$ like a zero rate, and $\lambda$ like an instantaneous forward rate. That is why a hazard curve is bootstrapped exactly like a zero curve, and why pricing with default amounts to discounting at a higher rate.

### 3.4 Hazard Rates Implied by Table 24.1 (basis points per year)

**Average hazard rate** from time 0:

| Rating | 1y | 2y | 3y | 4y | 5y | 7y | 10y | 15y |
|---|---|---|---|---|---|---|---|---|
| AAA | 0.0 | 1.5 | 4.3 | 6.0 | 7.0 | 7.3 | 7.0 | 6.1 |
| AA | 2.0 | 3.0 | 4.0 | 5.3 | 6.2 | 7.2 | 7.2 | 6.8 |
| A | 5.0 | 7.0 | 7.7 | 8.8 | 9.4 | 11.3 | 12.5 | 12.7 |
| BBB | 16.0 | 22.6 | 26.1 | 29.4 | 31.9 | 33.7 | 33.8 | 32.0 |
| BB | 61.2 | 96.9 | 118.1 | 129.5 | 134.8 | 134.9 | 125.3 | 105.8 |
| B | 338.7 | 401.2 | 409.1 | 394.0 | 371.0 | 325.2 | 271.0 | 210.9 |
| CCC/C | 3158.1 | 2281.7 | 1782.0 | 1454.0 | 1239.4 | 941.3 | 700.8 | 497.6 |

**Forward hazard rate** between consecutive columns:

| Rating | 0–1 | 1–2 | 2–3 | 3–4 | 4–5 | 5–7 | 7–10 | 10–15 |
|---|---|---|---|---|---|---|---|---|
| BBB | 16.0 | 29.1 | 33.2 | 39.4 | 41.6 | 38.2 | 34.0 | 28.5 |
| BB | 61.2 | 132.7 | 160.3 | 164.0 | 156.0 | 135.0 | 103.1 | 66.6 |
| CCC/C | 3158.1 | 1405.3 | 782.7 | 470.0 | 381.1 | 196.1 | 139.5 | 91.1 |

**Interpretation.** Good credits have *rising* hazard rates early on: they start safe and can only drift down. The worst credits have sharply *falling* hazard rates: the first year or two is critical, and firms that survive tend to improve.

---

## 4. Section 24.3 — Recovery Rates

### 4.1 Definition
The **recovery rate** is normally the bond's **market value shortly after default, as a percent of face value**. In the United States a bondholder's *claim* is face value plus accrued interest, but the recovery *rate* is quoted on face value.

What drives it:
1. **Seniority** — the order in which creditors are repaid.
2. **Security** — the collateral pledged, if any.

Hull's standard assumption is an average recovery rate of **40%**.

**Ranking by seniority.** This edition prints no table. The usual ordering, from highest to lowest average recovery, is: first-lien bank loans, senior secured bonds, senior unsecured bonds, senior subordinated, subordinated, junior subordinated. As a rough guide from general market knowledge (not from the chapter), senior secured loans tend to recover well over half of face, senior unsecured bonds around the 40% convention, and junior debt noticeably less. Take actual figures from a current agency study before using them in a model.

### 4.2 Recovery Falls When Defaults Rise
Average recovery is **negatively related** to the default rate, for mortgages (foreclosures depress house prices) and for corporate bonds (Altman, Brady, Resti and Sironi, 2005):

| Economic state | Default rate | Average recovery (Hull) |
|---|---|---|
| Good year | Low | As high as 60% |
| Bad year | High | As low as 30% |

> A bad year for defaults is **doubly bad** for a lender.

**Illustration.** Combine Hull's recovery range with the U.S. speculative-grade default-rate extremes quoted in Section 24.5 (0.63% in 1981, 11.81% in 2009). The pairing is ours, for scale only.

| Year type | Default rate | Loss rate, state-dependent $R$ | Loss rate, constant $R=40\%$ |
|---|---|---|---|
| Good | 0.63% | $0.63\%\times0.4 = 0.25\%$ | 0.38% |
| Bad | 11.81% | $11.81\%\times0.7 = 8.27\%$ | 7.09% |

Constant recovery overstates losses in good times and **understates them in the tail**, which is where credit VaR is measured. This is why the Basel framework asks for a *downturn* LGD.

---

## 5. Section 24.4 — Default Probabilities from Bond Yield Spreads

### 5.1 The Approximation: Equation (24.2)
A **yield spread** $s(T)$ is the promised yield minus the risk-free rate. If the spread only compensates for default, the average loss rate per year is both $s(T)$ and $\bar\lambda(T)(1-R)$, so

$$\boxed{\bar\lambda(T) = \frac{s(T)}{1-R}} \tag{24.2}$$

**Why it works, and where it bends.** Take a zero-coupon bond.
- *Zero recovery:* the price is $e^{-rT}V(T) = e^{-(r+\bar\lambda)T}$, so $s = \bar\lambda$ exactly.
- *Recovery of a fraction $R$ of the no-default value:* the price is $e^{-rT}[R + (1-R)e^{-\bar\lambda T}]$. Expanding for small $\bar\lambda T$ gives $s \approx (1-R)\bar\lambda$.
- *Recovery of a fraction of market value just before default:* $s=(1-R)\lambda$ holds **exactly** (Section 11.1).

So (24.2) is exact under one recovery convention and first-order accurate under the others.

### 5.2 Example 24.1 — Spreads to Hazard Rates ($R=40\%$)

| Maturity | Spread | Average hazard $s/(1-R)$ | Hazard in that year |
|---|---|---|---|
| 1y | 150 bp | 2.50% | 2.50% |
| 2y | 180 bp | 3.00% | $2(3.00)-1(2.50) = 3.50\%$ |
| 3y | 195 bp | 3.25% | $3(3.25)-2(3.00) = 3.75\%$ |

### 5.3 Example 24.2 — Matching Bond Prices Exactly
**Set-up.** Risk-free rate 5% (continuous). Bonds pay an 8% coupon semiannually on a face value of 100. Yields are 6.50%, 6.80% and 6.95%. $R=40\%$ of face. Defaults occur only at the midpoints of six-month intervals.

**Step 1 — Expected loss implied by prices.**

| Maturity | Market price | Risk-free price | PV of expected default loss |
|---|---|---|---|
| 1y | 101.33 | 102.83 | 1.50 |
| 2y | 101.99 | 105.52 | 3.53 |
| 3y | 102.47 | 108.08 | 5.61 |

**Step 2 — PV of loss if default occurs (1-year bond).**
- At 3 months: risk-free value $4e^{-0.05\times0.25}+104e^{-0.05\times0.75} = 104.12$; PV of loss $(104.12-40)e^{-0.05\times0.25} = 63.33$.
- At 9 months: risk-free value $104e^{-0.05\times0.25}=102.71$; PV of loss $(102.71-40)e^{-0.05\times0.75}=60.40$.

**Step 3 — Solve for $\lambda_1$.**

$$(1-e^{-0.5\lambda_1})\,63.33 + (e^{-0.5\lambda_1}-e^{-\lambda_1})\,60.40 = 1.50 \;\Rightarrow\; \lambda_1 = 2.46\%$$

**Step 4 — Bootstrap.** Keep $\lambda_1$ fixed, solve the 2-year bond for $\lambda_2$, then the 3-year bond for $\lambda_3$. The complete 3-year calculation is:

| Default time | Risk-free value | PV of loss given default | Default probability | Contribution |
|---|---|---|---|---|
| 0.25 | 109.44 | 68.577 | 1.2212% | 0.8375 |
| 0.75 | 108.16 | 65.651 | 1.2063% | 0.7920 |
| 1.25 | 106.85 | 62.797 | 1.6811% | 1.0557 |
| 1.75 | 105.50 | 60.014 | 1.6521% | 0.9915 |
| 2.25 | 104.12 | 57.300 | 1.7436% | 0.9991 |
| 2.75 | 102.71 | 54.652 | 1.7114% | 0.9353 |
| **Total** | | | **9.216%** | **5.611** |

| Year | Exact hazard | Approximation (24.2) |
|---|---|---|
| 1 | **2.46%** | 2.50% |
| 2 | **3.48%** | 3.50% |
| 3 | **3.74%** | 3.75% |

Three-year survival is 90.78% exactly and 90.71% using the approximation.

### 5.4 Which Risk-Free Rate?
The method depends critically on the benchmark, because an error in $r$ goes straight into $s$.
- Traders quote spreads over **Treasuries**, but Treasury rates are artificially low, so Treasury spreads overstate credit risk.
- **CDS spreads** give a credit spread that needs no risk-free benchmark. Comparing them with bond yields implies a risk-free rate that is close to the **OIS rate** in normal markets.

A 43 bp benchmark error (the gap over Treasuries used for Table 24.2) shifts the implied hazard rate by $0.0043/0.6 = 0.72\%$, more than the whole Aaa estimate of 0.67%.

### 5.5 Asset Swap Spreads
An **asset swap** exchanges a bond's promised coupons for floating plus a spread. For a bond worth par, the PV of the spread payments equals the PV of the expected cost of default. This makes the asset swap spread a direct market reading of credit cost. The proof and a numerical check are in Question 24.19.

---

## 6. Section 24.5 — Real-World vs. Risk-Neutral Default Probabilities

### 6.1 Table 24.2 — Seven-Year Average Hazard Rates (% per annum)

| Rating | Historical ($\mathbb{P}$) | From bonds ($\mathbb{Q}$) | Ratio | Difference |
|---|---|---|---|---|
| Aaa | 0.04 | 0.67 | 16.8 | 0.63 |
| Aa | 0.06 | 0.78 | 13.0 | 0.72 |
| A | 0.13 | 1.28 | 9.8 | 1.15 |
| Baa | 0.47 | 2.38 | 5.1 | 1.91 |
| Ba | 2.40 | 5.07 | 2.1 | 2.67 |
| B | 7.49 | 9.02 | 1.2 | 1.53 |
| Caa and lower | 16.90 | 21.30 | 1.3 | 4.40 |

**Pattern:** as credit quality falls, the **ratio falls** and the **difference tends to rise** (B is a partial exception). A rule of thumb such as "$\mathbb{Q}$ is 3 to 10 times $\mathbb{P}$" fits only the middle of the table; the actual range is 1.2 to 16.8.

**More recent check (BBB/Baa).** From Table 24.1, $\bar\lambda(7) = -\frac17\ln(1-0.0233) = 0.34\%$. A spread of about 1.8% before 2019 implies $0.018/0.6 = 3.0\%$, about **nine times** larger.

### 6.2 Table 24.3 — Expected Excess Return (basis points)

| Rating | Yield spread | Spread to cover historical defaults | Excess return |
|---|---|---|---|
| Aaa | 40 | 2 | 38 |
| Aa | 47 | 4 | 43 |
| A | 77 | 8 | 69 |
| Baa | 143 | 28 | 115 |
| Ba | 304 | 144 | 160 |
| B | 542 | 449 | 93 |
| Caa | 1278 | 1014 | 264 |

The tables are linked by

$$\text{Excess return} = (1-R)\left(\bar\lambda^{\mathbb{Q}}-\bar\lambda^{\mathbb{P}}\right)$$

For Baa: $0.6\times(2.38\%-0.47\%) = 1.15\%$, or 115 bp. A ratio of 16.8 for Aaa sounds dramatic but is worth only 38 bp a year.

### 6.3 Why Is $\mathbb{Q}$ Larger than $\mathbb{P}$?
This is the same question as "why do corporate bond traders earn more than the risk-free rate on average?" In increasing order of importance:

1. **Illiquidity.** Real, but research finds the liquidity component relatively small.
2. **Pessimistic subjective probabilities.** Traders may allow for depressions not in the sample. This is unlikely to explain much.
3. **Systematic risk — by far the most important.** Defaults cluster. The annual U.S. non-investment-grade default rate ranged from 0.63% (1981) to 11.81% (2009). This cannot be diversified away. Clustering comes from shared economic conditions and from **credit contagion**.
4. **Idiosyncratic risk that is hard to diversify.** Bond returns are highly skewed.

**Quantifying point 4** with Hull's example: a 99.75% chance of +4% and a 0.25% chance of −60%.

| Statistic (one bond) | Value |
|---|---|
| Mean return | 3.84% |
| Standard deviation | 3.20% |
| Skewness | **−19.9** |

| Independent bonds held | Std. dev. of portfolio return | Probability of no default at all |
|---|---|---|
| 1 | 3.196% | 99.75% |
| 30 | 0.584% | 92.8% |
| 1,000 | 0.101% | 8.2% |
| 10,000 | 0.032% | about 0% |

A 30-bond portfolio usually shows no default and looks deceptively safe. Hull's point is that tens of thousands of different bonds would be needed.

### 6.4 Which One to Use?

| Task | Measure | Reason |
|---|---|---|
| Valuing credit derivatives, CVA, DVA | **Risk-neutral** | We take PVs of expected cash flows at the risk-free rate |
| Credit VaR, scenario analysis, potential future losses | **Real-world** | We want actual loss frequencies |

---

## 7. Section 24.6 — Equity Prices & Merton's Model

### 7.1 Equity as a Call on the Firm's Assets
A firm has assets $V$ and one zero-coupon bond with repayment $D$ at $T$. Shareholders repay only if $V_T > D$:

$$E_T = \max(V_T - D,\,0)$$

$$\boxed{E_0 = V_0N(d_1) - De^{-rT}N(d_2)},\quad d_1 = \frac{\ln(V_0/D)+(r+\sigma_V^2/2)T}{\sigma_V\sqrt T},\quad d_2=d_1-\sigma_V\sqrt T \tag{24.3}$$

- Debt value: $B_0 = V_0-E_0 = De^{-rT} - \text{Put}(V_0,D)$. **Risky debt is riskless debt minus a put.**
- Risk-neutral default probability: $N(-d_2)$.

### 7.2 The Second Equation
$V_0$ and $\sigma_V$ are not observable, but $E_0$ and $\sigma_E$ are. By Itô's lemma, the diffusion coefficient of $E$ is $\frac{\partial E}{\partial V}\sigma_V V$, so

$$\boxed{\sigma_E E_0 = \frac{\partial E}{\partial V}\sigma_V V_0 = N(d_1)\,\sigma_V V_0} \tag{24.4}$$

This also explains the **leverage effect**: $\sigma_E = \sigma_V\, N(d_1)V_0/E_0$ rises as equity falls.

### 7.3 Solving the 2×2 System by Newton's Method
Let $F = V N(d_1)-De^{-rT}N(d_2)-E_0$ and $G=N(d_1)\sigma V-\sigma_E E_0$. The Jacobian is

$$J=\begin{pmatrix} N(d_1) & V n(d_1)\sqrt T\\[4pt] \sigma N(d_1)+\dfrac{n(d_1)}{\sqrt T} & V N(d_1)-V n(d_1)d_2\end{pmatrix}$$

(the last entry uses $\partial d_1/\partial\sigma=-d_2/\sigma$). A good start is $V = E_0+De^{-rT}$ and $\sigma=\sigma_E E_0/V$. Hull instead minimises $F^2+G^2$ with Solver.

### 7.4 Example 24.3 — $E_0=3,\ \sigma_E=80\%,\ D=10,\ T=1,\ r=5\%$

| Iteration | $V_0$ | $\sigma_V$ | $F$ | $G$ |
|---|---|---|---|---|
| 0 | 12.512294 | 0.191811 | 7.2e−02 | −1.5e−01 |
| 1 | 12.403595 | 0.211091 | 5.1e−03 | −8.1e−03 |
| 2 | 12.395421 | 0.212300 | 2.1e−05 | −3.2e−05 |
| 3 | 12.395387 | 0.212305 | 3.4e−10 | −5.2e−10 |

| Output | Calculation | Value |
|---|---|---|
| Assets, asset volatility | Solved | **12.40, 21.23%** |
| $d_1,\ d_2$ | | 1.3531, 1.1408 |
| Default probability | $N(-1.1408)$ | **12.7%** |
| Debt value | $12.395-3$ | **9.40** |
| PV of promised payment | $10e^{-0.05}$ | 9.51 |
| Expected loss, % of no-default value | $(9.512-9.395)/9.512$ | **1.2%** |
| Implied recovery | $1-0.01229/0.12697$ | 90.3% |
| Credit spread | $-\ln(9.395/10)-0.05$ | 124 bp |

The 90% recovery is an artefact of a lognormal diffusion over one year: assets can only just miss $D$. Actual recoveries are far lower (Section 4).

### 7.5 Distance to Default and Real-World PD
Two quantities are often confused:
- **Distance to default** is a *number of standard deviations*. In Merton's risk-neutral model it is $d_2$ (here 1.14).
- **Default probability** is $N(-d_2)$ (here 12.7%).

Replacing $r$ by the expected asset return $\mu$ gives the model's real-world PD: $N\!\left(-\frac{\ln(V_0/D)+(\mu-\sigma_V^2/2)T}{\sigma_V\sqrt T}\right)$. In Example 24.3:

| Asset drift $\mu$ | 5% ($=r$) | 8% | 10% | 12% |
|---|---|---|---|---|
| PD | 12.7% | 10.0% | 8.4% | 7.1% |

### 7.6 Performance in Practice
Extensions allow default when assets hit a **barrier**, or debt payments at several dates. Hull's assessment: Merton-type models give a **good ranking** of default probabilities, though not good levels. A **monotonic transformation** calibrates the output:
- **Moody's KMV** maps it to a real-world PD, the **expected default frequency (EDF)**. A common description of the method sets a default point near short-term debt plus half of long-term debt, computes $DD = (V-\text{default point})/(V\sigma_V)$, and maps $DD$ to observed default frequencies.
- **CreditGrades** uses the framework to estimate credit spreads, which relate to $\mathbb{Q}$.

Using a risk-neutral $N(-d_2)$ to infer a real-world PD is legitimate as long as the **ranking** of firms is the same under both measures.

---

## 8. Section 24.7 — Credit Risk in Derivatives: CVA, DVA & Mitigation

### 8.1 Three Exposure Profiles

| Position (bank's view) | Example | CVA | DVA |
|---|---|---|---|
| Always an asset | Bought option | Yes | 0 |
| Always a liability | Sold option (premium received) | 0 | Yes |
| Either sign | Forward, swap | Yes | Yes |

Exposure is **one-sided**: $\max(V,0)$. If the counterparty defaults when $V<0$, the bank still owes the money. This asymmetry gives credit exposure its option-like form.

### 8.2 Legal Framework
Bilateral trades are typically governed by an **ISDA Master Agreement**. Between financial institutions, regulations require **variation margin** and **initial margin** (held with third parties, covering losses over 10 days with 99% confidence).

An **event of default** (failure to pay, failure to post collateral, bankruptcy) lets the other side terminate **all** outstanding transactions. The non-defaulting party is then likely to lose in two situations:
1. The transactions are worth more to it than the collateral it holds. It is an unsecured creditor for the shortfall.
2. It has posted more collateral than the transactions are worth to the defaulter. It is an unsecured creditor for the **excess collateral**.

### 8.3 CVA and DVA

$$\text{Value to bank} = f_{nd} - \text{CVA} + \text{DVA},\qquad \text{CVA}=\sum_{i=1}^N q_iv_i,\qquad \text{DVA}=\sum_{i=1}^N q_i^*v_i^*$$

**Default probabilities** come from the counterparty's credit spreads by combining (24.1) and (24.2):

$$q_i = \exp\!\left(-\frac{s(t_{i-1})\,t_{i-1}}{1-R}\right)-\exp\!\left(-\frac{s(t_i)\,t_i}{1-R}\right)$$

They are risk-neutral because CVA is a price.

**Exposures** usually need Monte Carlo:
1. Simulate the market variables in a risk-neutral world to time $T$.
2. At each interval midpoint compute $\max(V,0)$ on every path.
3. $v_i = (1-R)\times$ PV of the average exposure; $v_i^*$ uses $\max(-V,0)$.

**Practical points from the text:**
- **Peak exposure** is a high percentile of simulated exposures. At 97.5% with 10,000 trials it is the 250th highest. *Maximum* peak exposure is the largest across all midpoints. Strictly, as a scenario measure it should use real-world rather than risk-neutral estimates, but this is usually ignored.
- **Stored paths** allow fast incremental CVA: only the new trade is revalued. A trade positively correlated with the existing book tends to raise CVA and DVA; an offsetting one tends to lower them.
- There is **one CVA and one DVA per counterparty**, not per trade, because of netting. Both are themselves derivatives and are hedged with Greeks.

### 8.4 Collateral and the Cure Period — Example 24.4
The counterparty is assumed to stop posting collateral, and to stop returning excess collateral, $c$ days before default. This **cure period** (margin period of risk) is typically 10 or 20 days. With a two-way zero-threshold agreement, collateral at default reflects the value $c$ days earlier, so

$$\text{Bank's exposure} = \max(V_t - V_{t-c},\,0)$$

| Case | $V_t$ | $V_{t-20d}$ | What happened | Exposure |
|---|---|---|---|---|
| 1 | 50 | 45 | Bank holds 45 against 50 | **5** |
| 2 | 50 | 55 | Bank holds enough | **0** |
| 3 | −50 | −45 | Bank posted 45 and owes 50 | **0** |
| 4 | −50 | −55 | Bank posted 55, owes 50, excess not returned | **5** |

Collateral converts exposure to the **level** of $V$ into exposure to its **change** over $c$ days. Case 4 shows that a bank can lose on a trade that is out of the money to it.

### 8.5 Credit Risk Mitigation
**Netting.** Transactions worth +10, +30 and −25 (\$ million):
- Without netting: $10+30+0 = \$40$ million.
- With netting: $\max(10+30-25,0)=\$15$ million.

In general $\max(\sum V_j,0)\le\sum\max(V_j,0)$, so netting never increases exposure.

**Collateral agreements.** Cash (usually earns interest) or securities (subject to a **haircut**). Derivatives are treated favourably in default: the non-defaulting party can keep posted collateral without lengthy proceedings.

**Downgrade triggers.** If the counterparty's rating falls below a level such as BBB, the bank may demand collateral or close out at market value. They have two weaknesses:
1. No protection against a **big jump** (for example, A straight to default).
2. They work only if **little used**. Many triggers at the same level create simultaneous demands for cash.

#### Business Snapshot 24.1 — AIG
AIG had guaranteed AAA-rated tranches of ABS CDOs. Many contracts required no collateral as long as its rating stayed above AA. On **September 15, 2008** all three agencies downgraded it below AA. The guaranteed tranches were already performing badly, many counterparties called collateral at once, and AIG could not pay. Only a massive government bailout avoided bankruptcy.

**Lesson:** a downgrade trigger is itself wrong-way. It demands liquidity exactly when the firm has least, and each dealer's protection is undermined by every other dealer's.

### 8.6 Wrong-Way and Right-Way Risk
- **Wrong-way risk:** default probability is *positively* correlated with exposure.
- **Right-way risk:** default probability is *negatively* correlated with exposure.

The formula $\sum q_iv_i$ assumes **independence**. Section 11.6 measures the size of the effect.

### 8.7 Special Case 1 — A Single Payoff to the Bank
The derivative has one payoff, at $T$, and it is never negative (for example, a purchased option). The PV of a future no-default value is today's value, so $v_i=(1-R)f_{nd}$ for every $i$:

$$\text{CVA}=(1-R)f_{nd}\sum q_i,\qquad f=f_{nd}-(1-R)f_{nd}\sum q_i \tag{24.5}$$

The counterparty's own zero-coupon bond has the same form (24.6): $B = B_{nd}-(1-R)B_{nd}\sum q_i$. Dividing, $f/f_{nd}=B/B_{nd}$, so

$$\boxed{f = f_{nd}\,e^{-(y-y_{nd})T}}$$

**Discount the option at the counterparty's risky rate.** Neither $R$ nor $q_i$ needs to be known, provided the option and bond recover at the same rate.

**Example 24.5.** $f_{nd}=\$3$, $T=2$, spread 1.5%: $f = 3e^{-0.015\times2}=\$2.91$, so CVA is about \$0.09.

### 8.8 Special Case 2 — An Uncollateralized Forward
The bank buys at $K$ at time $T$. At $t$ the contract is worth $(F_t-K)e^{-r(T-t)}$, so the exposure is $e^{-r(T-t)}\max(F_t-K,0)$. Since $F_t$ is a lognormal martingale with volatility $\sigma$:

$$w(t)=e^{-r(T-t)}\left[F_0N(d_1(t))-KN(d_2(t))\right],\quad d_1(t)=\frac{\ln(F_0/K)+\sigma^2t/2}{\sigma\sqrt t},\quad d_2(t)=d_1(t)-\sigma\sqrt t$$

$$\boxed{v_i = e^{-rT}(1-R)\left[F_0N(d_1(t_i))-KN(d_2(t_i))\right]}$$

**Subtle point:** the discount factor is $e^{-rT}$, not $e^{-rt_i}$, because $e^{-r(T-t_i)}\times e^{-rt_i}=e^{-rT}$. The volatility term uses $t_i$.

**Example 24.6.** Buy 1 million oz of gold in 2 years at $K=1500$. $F_0=1600$, $\sigma=20\%$, $r=5\%$, $R=30\%$, $q_1=2\%$, $q_2=3\%$, midpoints 0.5 and 1.5.

| | $t_1=0.5$ | $t_2=1.5$ |
|---|---|---|
| $d_1$ | 0.5271 | 0.3860 |
| $d_2$ | 0.3856 | 0.1410 |
| $N(d_1),\ N(d_2)$ | 0.7009, 0.6501 | 0.6502, 0.5561 |
| $v_i$ (\$ million) | **92.67** | **130.65** |
| $q_iv_i$ | 1.853 | 3.920 |

- CVA $=\$5.77$ million.
- No-default value $=(1600-1500)e^{-0.1}=\$90.48$ million.
- **Value after CVA $=\$84.71$ million.**

Monthly default times reduce CVA to 5.73 (Question 24.28). DVA is 1.13 (Question 24.29).

---

## 9. Section 24.8 — Default Correlation & the Gaussian Copula

### 9.1 Why Defaults Are Correlated
Shared industry or region, shared economic conditions, and **credit contagion**. Correlation means credit risk cannot be completely diversified away, and it is the major reason $\mathbb{Q}$ default probabilities exceed $\mathbb{P}$ ones.

### 9.2 Two Model Families

| | Reduced-form | Structural |
|---|---|---|
| Mechanism | Hazard rates follow correlated stochastic processes linked to macro variables | Asset values are correlated; default when assets fall below a level |
| Strength | Mathematically attractive; reflects economic cycles | Correlation can be as high as desired |
| Weakness | **Limited range of default correlation**: even perfectly correlated hazard rates rarely give joint default in the same short period | Computationally slow |
| Remedy | Allow large jumps in hazard rates | Factor models |

**Why reduced-form correlation is weak.** Given their hazard paths, two firms default independently. Even if $\lambda_A=\lambda_B=\lambda$ always, the probability that both default in $\Delta t$ is about $(\lambda\Delta t)^2$, which is far below $\lambda\Delta t$.

### 9.3 The Gaussian Copula for Time to Default
Default times $t_i$ are not normal, so map each one percentile-to-percentile:

$$x_i = N^{-1}[Q_i(t_i)]$$

By construction $x_i\sim N(0,1)$. The model's **assumption** is that the $x_i$ are jointly normal. The **copula correlation** is $\text{corr}(x_i,x_j)$, often approximated by the correlation of equity returns.

The benefit is separation: the **marginals** $Q_i$ come from ratings data ($\mathbb{P}$) or bond prices ($\mathbb{Q}$), and the **dependence** comes from one correlation matrix.

**Example 24.7.** Ten companies, pairwise correlation 0.2, cumulative PDs of 1%, 3%, 6%, 10% and 15%.

| Sample $x_i$ | Outcome |
|---|---|
| $x_i<-2.33$ | Default in year 1 |
| $-2.33$ to $-1.88$ | Year 2 |
| $-1.88$ to $-1.55$ | Year 3 |
| $-1.55$ to $-1.28$ | Year 4 |
| $-1.28$ to $-1.04$ | Year 5 |
| $x_i>-1.04$ | No default within 5 years |

For any pair, the 5-year joint default probability is $N_2(-1.036,-1.036;0.2)=3.46\%$, against $0.15^2=2.25\%$ if independent.

### 9.4 The One-Factor Model
Instead of $n(n-1)/2$ correlations, use $n$ loadings:

$$x_i=a_iF+\sqrt{1-a_i^2}\,Z_i \tag{24.7}$$

$F$ and the $Z_i$ are independent standard normals. The variance of $x_i$ is $a_i^2+(1-a_i^2)=1$, and $\text{corr}(x_i,x_j)=a_ia_j$. Hull notes that $a_i$ is sometimes approximated by the correlation of company $i$'s equity with a market index.

**Conditional default probability.** Default by $T$ means $x_i<N^{-1}[Q_i(T)]$. Solving for $Z_i$:

$$\boxed{Q_i(T\mid F)=N\!\left(\frac{N^{-1}[Q_i(T)]-a_iF}{\sqrt{1-a_i^2}}\right)} \tag{24.8}$$

With identical firms and $a_i=\sqrt\rho$:

$$Q(T\mid F)=N\!\left(\frac{N^{-1}[Q(T)]-\sqrt\rho\,F}{\sqrt{1-\rho}}\right) \tag{24.9}$$

**Low $F$ is a bad economy.** For $Q=2\%$, $\rho=0.1$:

| $F$ | −3 | −2 | −1 | 0 | 1 | 2 |
|---|---|---|---|---|---|---|
| $Q(T\mid F)$ | 12.20% | 6.70% | 3.35% | 1.52% | 0.62% | 0.23% |

Conditional on $F$, defaults are **independent**. This one fact makes the model tractable.

### 9.5 Limitation: No Tail Dependence
For the Gaussian copula with $\rho<1$, $\lim_{q\to0}P(x_2<N^{-1}(q)\mid x_1<N^{-1}(q))=0$: extreme joint events become asymptotically independent. Real crises show more clustering, so a Student-$t$ copula, which has tail dependence, is a common alternative.

---

## 10. Section 24.9 — Credit VaR, Vasicek & CreditMetrics

**Credit VaR** at confidence $X$ and horizon $T$ is the credit loss that will not be exceeded with probability $X$. A typical choice is 99.9% over one year.

### 10.1 Deriving the Worst-Case Default Rate
For a very large portfolio of similar loans, idiosyncratic risk averages out, so the actual default fraction equals $Q(T\mid F)$ in (24.9). This is **decreasing** in $F$. With probability $X$, $F>N^{-1}(1-X)=-N^{-1}(X)$. Substituting $F=-N^{-1}(X)$:

$$\boxed{V(X,T)=N\!\left(\frac{N^{-1}[Q(T)]+\sqrt\rho\,N^{-1}(X)}{\sqrt{1-\rho}}\right)} \tag{24.10}$$

$$\text{Credit VaR}\approx L(1-R)V(X,T)$$

The contribution of a loan of size $L_i$ is $L_i(1-R)V(X,T)$. Contributions add, so capital can be set loan by loan (**portfolio invariance**). This is what makes the formula usable in regulation.

### 10.2 Example 24.8
\$100 million of retail exposures, $Q=2\%$, $R=60\%$, $\rho=0.1$:

$$V(0.999,1)=N\!\left(\frac{-2.0537+0.3162\times3.0902}{0.9487}\right)=12.8\%$$

$$\text{Credit VaR}=100\times0.1282\times0.4=\$5.13\text{ million}$$

The expected loss is only $100\times0.02\times0.4=\$0.80$ million.

### 10.3 Sensitivity to Correlation ($Q=2\%$)

| $\rho$ | $V(95\%)$ | $V(99\%)$ | $V(99.9\%)$ |
|---|---|---|---|
| ≈0 | 2.1% | 2.1% | 2.2% |
| 0.05 | 4.2% | 5.8% | 8.1% |
| 0.10 | 5.3% | 8.2% | 12.8% |
| 0.20 | 7.0% | 12.9% | 22.6% |
| 0.30 | 8.4% | 17.6% | 33.3% |
| 0.50 | 10.4% | 28.2% | 57.4% |

The mean loss is the same in every row. **Correlation determines the tail**, and it is the parameter known least well.

### 10.4 CreditMetrics
CreditMetrics simulates **rating changes** as well as defaults:
1. Sample year-end ratings for all counterparties, correlated through a Gaussian copula.
2. Revalue all contracts at their new ratings.
3. Record the credit loss. Downgrades are losses and upgrades are negative losses.
4. Repeat, and read credit VaR from the distribution.

It is slow, but it captures downgrade losses and can approximately include netting, collateral and downgrade triggers.

#### Table 24.4 — One-Year Transition Matrix, 1981–2019 (%)

| From \ To | AAA | AA | A | BBB | BB | B | CCC/C | Default |
|---|---|---|---|---|---|---|---|---|
| AAA | 89.83 | 9.37 | 0.55 | 0.05 | 0.11 | 0.03 | 0.05 | 0.00 |
| AA | 0.51 | 90.77 | 8.06 | 0.50 | 0.05 | 0.06 | 0.02 | 0.02 |
| A | 0.03 | 1.74 | 92.49 | 5.27 | 0.28 | 0.12 | 0.02 | 0.05 |
| BBB | 0.01 | 0.10 | 3.59 | 91.83 | 3.73 | 0.47 | 0.11 | 0.17 |
| BB | 0.01 | 0.03 | 0.12 | 5.23 | 86.06 | 7.27 | 0.60 | 0.67 |
| B | 0.00 | 0.02 | 0.08 | 0.18 | 5.43 | 85.38 | 5.10 | 3.80 |
| CCC/C | 0.00 | 0.00 | 0.13 | 0.22 | 0.69 | 15.33 | 51.61 | 32.03 |

Rows sum to between 99.99 and 100.01 because of rounding; normalise them before simulating.

#### Thresholds for a AAA and a BBB Company ($\rho=0.2$)

| New rating | AAA company | BBB company |
|---|---|---|
| AAA | $x_A<1.2719$ | $x_B<-3.7190$ |
| AA | 1.2719 to 2.4089 | −3.7190 to −3.0618 |
| A | 2.4089 to 2.8070 | **−3.0618 to −1.7866** |
| BBB | above 2.8070 (then lower ratings) | −1.7866 to 1.6986 |
| Default | never | $x_B>2.9290$ |

Here a **high** $x$ is bad for both firms; in Example 24.7 a *low* $x$ was bad. Either convention works if it is applied to every firm.

**What correlation 0.2 does.** The probability that the AAA firm is downgraded *and* the BBB firm defaults is 0.0443%, against 0.0173% under independence, a factor of 2.6. Given the BBB default, the AAA downgrade probability rises from 10.2% to 26.1%.

#### Multi-Year Transitions
If rating changes are Markov, the $n$-year matrix is $P^n$. With normalised rows:

| Cumulative default | 1y | 2y | 3y | 5y |
|---|---|---|---|---|
| BBB from $P^n$ | 0.17% | 0.41% | 0.71% | 1.50% |
| BBB from Table 24.1 | 0.16% | 0.45% | 0.78% | 1.58% |
| CCC/C from $P^n$ | 32.0% | 49.1% | 58.7% | 68.2% |
| CCC/C from Table 24.1 | 27.1% | 36.6% | 41.4% | 46.2% |

The Markov assumption works for BBB and fails for CCC/C. Rating momentum and differences between firms within a category are plausible reasons.

#### Worked Simulation: Migration vs. Default-Only VaR
100 BBB loans of \$1 million, each with 3 years remaining after the horizon, $\rho=0.2$, LGD 60%. A migration changes value by $1-e^{-3\Delta s}$ using the Table 24.3 spreads (our simplification). Results from 1,000,000 trials:

| New rating | AAA | AA | A | BBB | BB | B | CCC/C | Default |
|---|---|---|---|---|---|---|---|---|
| Loss per loan (%) | −3.14 | −2.92 | −2.00 | 0 | 4.71 | 11.28 | 28.86 | 60 |

| \$ million | Default only | With migration |
|---|---|---|
| Expected loss | 0.10 | 0.29 |
| 95% VaR | 0.60 | 1.43 |
| 99% VaR | 1.20 | 2.81 |
| 99.9% VaR | 3.00 | 5.38 |

The Vasicek formula with $Q=0.17\%$ gives $60\times4.18\%=\$2.51$ million at 99.9%. The simulated default-only figure is higher because 100 loans is not "very large"; some idiosyncratic risk remains. For investment-grade books, **migration rather than default dominates the loss distribution**.

---

## 11. Advanced Quantitative Extensions

This section goes beyond Hull's text. Parameter values are illustrative.

### 11.1 Reduced-Form Models: Cox Processes and Duffie–Singleton

**Cox process.** Let $\lambda_t$ be a non-negative stochastic process and $\xi\sim\text{Exp}(1)$ be independent of it. Define $\tau=\inf\{t:\int_0^t\lambda_sds\ge\xi\}$. Conditional on the path of $\lambda$, $P(\tau>T)=e^{-\int_0^T\lambda_s ds}$, so on $\{\tau>t\}$

$$\boxed{Q(t,T)=E_t^{\mathbb{Q}}\!\left[\exp\!\left(-\int_t^T\lambda_s\,ds\right)\right]}$$

Here $Q(t,T)$ denotes *survival*, unlike Hull's $Q(t)$. The formula is identical to a zero-coupon bond price with $\lambda$ in place of the short rate.

**CIR intensity.** For $d\lambda=\kappa(\theta-\lambda)dt+\sigma\sqrt\lambda\,dW$ with $2\kappa\theta\ge\sigma^2$ (which keeps $\lambda>0$), and $h=\sqrt{\kappa^2+2\sigma^2}$:

$$Q(0,T)=\left[\frac{2h\,e^{(\kappa+h)T/2}}{(h+\kappa)(e^{hT}-1)+2h}\right]^{2\kappa\theta/\sigma^2}\exp\!\left(-\frac{2(e^{hT}-1)}{(h+\kappa)(e^{hT}-1)+2h}\lambda_0\right)$$

**Duffie–Singleton theorem.** *If at default the holder receives a fraction $R$ of the pre-default market value (RMV), a defaultable claim paying $X$ at $T$ has pre-default value*

$$\boxed{V_t=E_t^{\mathbb{Q}}\!\left[\exp\!\left(-\int_t^T\big(r_s+(1-R)\lambda_s\big)ds\right)X\right]}$$

*Proof.*
1. Under $\mathbb{Q}$ the total expected return on the claim must be $r_t$. Over $dt$, default occurs with probability $\lambda_tdt$ and changes the value from $V_t$ to $RV_t$.
2. Let $\mu_tV_tdt$ be the expected change in the pre-default value. Then
$$\mu_tV_t\,dt-\lambda_t(1-R)V_t\,dt=r_tV_t\,dt\;\Rightarrow\;\mu_t=r_t+(1-R)\lambda_t$$
3. So $dV_t=[r_t+(1-R)\lambda_t]V_tdt+dM_t$ with $M$ a martingale. Hence $e^{-\int_0^t(r+(1-R)\lambda)ds}V_t$ is a martingale. With $V_T=X$ this gives the result. ∎

(The full theorem requires that $V$ itself does not jump at $\tau$ for reasons other than recovery; this holds in the Cox set-up.)

**Consequences.**
- The instantaneous spread is exactly $(1-R)\lambda_t$, so (24.2) is exact for constant $\lambda$ under RMV.
- Spreads alone identify only the **product** $(1-R)\lambda$. Separating them needs other instruments or an assumption such as $R=40\%$.
- Any affine term-structure model can be reused for $r+(1-R)\lambda$.

**Numerical check** ($\kappa=0.5$, $\theta=3\%$, $\sigma=10\%$, $\lambda_0=2\%$, $R=40\%$). In the RMV column $0.6\lambda$ replaces $\lambda$ (so $h=\sqrt{\kappa^2+2(0.6)\sigma^2}$ and $0.6\lambda_0$ in the exponent). RT is recovery of the no-default (Treasury) value.

| $T$ | Survival, closed form | Survival, Monte Carlo | Average hazard | Spread, RMV | Spread, RT |
|---|---|---|---|---|---|
| 1 | 0.97814 | 0.97811 | 2.21% | 132.7 bp | 132.0 bp |
| 2 | 0.95389 | 0.95382 | 2.36% | 141.8 bp | 140.3 bp |
| 3 | 0.92860 | 0.92851 | 2.47% | 148.5 bp | 145.9 bp |
| 5 | 0.87766 | 0.87752 | 2.61% | 157.1 bp | 152.5 bp |
| 10 | 0.75852 | not run | 2.76% | 166.7 bp | 156.5 bp |

The recovery convention barely matters at short maturities and is worth about 10 bp at ten years.

### 11.2 Structural Extensions: the Short-Maturity Spread Problem

**Why Merton's short spreads vanish.** If $V_0>D$, then $d_2\sim\frac{\ln(V_0/D)}{\sigma_V\sqrt T}\to\infty$ as $T\to0$, so

$$N(-d_2)\approx\frac{n(d_2)}{d_2}\sim e^{-\frac{[\ln(V_0/D)]^2}{2\sigma_V^2T}}$$

This goes to zero faster than any power of $T$, so $s(T)\approx(1-R)N(-d_2)/T\to0$. A continuous path cannot reach the boundary "by surprise". Market spreads at short maturities are clearly positive.

**Black–Cox first passage.** Default occurs the first time $V$ touches $H$. With $b=\ln(H/V_0)<0$ and $m=r-\sigma_V^2/2$, the reflection principle with drift gives

$$P(\tau\le T)=N\!\left(\frac{b-mT}{\sigma_V\sqrt T}\right)+e^{2mb/\sigma_V^2}N\!\left(\frac{b+mT}{\sigma_V\sqrt T}\right)$$

> **Important correction to a common claim.** A known barrier with a continuous diffusion raises the PD, roughly doubling it at short maturities, but it **does not** fix the short end. The same exponential decay applies and the spread still tends to zero. Non-zero short spreads need **surprise**: jumps, or uncertainty about the barrier or asset value.

**Three genuine fixes:**
1. **Jump-to-default.** Add an independent jump with intensity $\lambda_J$. Survival is multiplied by $e^{-\lambda_JT}$ and $s(T)\to(1-R)\lambda_J>0$. Jumps in $V$ (Zhou) work similarly.
2. **Uncertain barrier (CreditGrades).** The recovery level is lognormal with standard deviation $\lambda$ and mean $\bar L$. With $d=V_0e^{\lambda^2}/(\bar LD)$ and $A_t^2=\sigma^2t+\lambda^2$,
$$P(\tau>t)=N\!\left(-\frac{A_t}2+\frac{\ln d}{A_t}\right)-d\,N\!\left(-\frac{A_t}2-\frac{\ln d}{A_t}\right)$$
Because $A_0=\lambda>0$, short-dated default probability is positive. The side effect is a default probability at $t=0$ itself, so spreads *explode* as $t\to0$. For the firm below with $\lambda=0.3$ it is 16.9%.
3. **Incomplete information (Duffie–Lando).** Investors observe assets with noise. This yields a proper, finite default intensity and links structural and reduced-form models.

**Comparison.** $V_0=100$, $D=H=70$, $\sigma_V=20\%$, $r=5\%$, LGD 60%, $\lambda_J=1\%$; spread $=-\frac1T\ln(1-0.6\,PD)$ in bp:

| $T$ | Merton PD | Merton spread | First-passage PD | First-passage spread | + Jump spread |
|---|---|---|---|---|---|
| 1 week | 0.00% | **0.0** | 0.00% | **0.0** | **60.0** |
| 1 month | 0.00% | 0.0 | 0.00% | 0.0 | 60.0 |
| 3 months | 0.01% | 3.3 | 0.03% | 6.6 | 66.6 |
| 6 months | 0.43% | 51.6 | 0.89% | 106.9 | 166.7 |
| 1 year | 2.66% | 160.9 | 5.66% | 345.4 | 403.8 |
| 2 years | 7.04% | 215.6 | 15.65% | 493.1 | 548.7 |
| 5 years | 12.86% | 160.6 | 31.72% | 422.2 | 472.2 |
| 10 years | 14.96% | 94.0 | 42.15% | 291.5 | 336.8 |

The 5-year first-passage PD was confirmed by a bridge-corrected Monte Carlo (31.76%). The limit with jumps is $0.6\times1\%=60$ bp.

### 11.3 The Exact Relationship Between $\mathbb{P}$ and $\mathbb{Q}$ Default Intensities

Let $H_t=1_{\{\tau\le t\}}$ with $\mathbb{P}$-intensity $\lambda^{\mathbb{P}}_t$. For a process $\kappa_t>-1$, define the density

$$Z_t=\left.\frac{d\mathbb{Q}}{d\mathbb{P}}\right|_{\mathcal F_t}=(1+\kappa_\tau)^{H_t}\exp\!\left(-\int_0^{t\wedge\tau}\kappa_s\lambda_s^{\mathbb{P}}ds\right)$$

**Theorem.** Under $\mathbb{Q}$ the default intensity is $\boxed{\lambda_t^{\mathbb{Q}}=\lambda_t^{\mathbb{P}}(1+\kappa_t)}$.

*Proof.* $Z$ satisfies $dZ_t=Z_{t-}\kappa_t\,dM_t$ with $M_t=H_t-\int_0^{t\wedge\tau}\lambda^{\mathbb{P}}ds$, so $Z$ is a (local) $\mathbb{P}$-martingale. Over $dt$ before default, the $\mathbb{Q}$-probability of default is $E^{\mathbb{P}}[(Z_{t+dt}/Z_t)1_{\text{default}}]=(1+\kappa_t)\lambda_t^{\mathbb{P}}dt$. ∎

*Check with deterministic rates:* $\mathbb{Q}(\tau>T)=E^{\mathbb{P}}[Z_T1_{\tau>T}]=e^{-\int\kappa\lambda^{\mathbb{P}}}e^{-\int\lambda^{\mathbb{P}}}=e^{-\int(1+\kappa)\lambda^{\mathbb{P}}}$.

**Two separate risk premia:**

| Premium | What is priced | Mechanism |
|---|---|---|
| Default-event premium $\kappa$ | The jump at default itself | Jump change of measure (above) |
| Intensity (spread) risk premium | Uncertain future $\lambda$, driven by the economy | Ordinary Girsanov drift change in $d\lambda$ |

If defaults were conditionally independent and investors held infinitely many names, event risk would diversify away and $\kappa\to0$. A positive $\kappa$ therefore needs contagion, or portfolios that are not fully diversified. These are Hull's points 3 and 4 in Section 6.3.

**Expected excess return.** From the argument in 11.1, a bond's drift before default is $r+(1-R)\lambda^{\mathbb{Q}}$ under either measure (when $\lambda$ carries no diffusion premium). Actual default losses occur at rate $(1-R)\lambda^{\mathbb{P}}$, so

$$\text{Excess return}=(1-R)(\lambda^{\mathbb{Q}}-\lambda^{\mathbb{P}})=(1-R)\,\kappa\,\lambda^{\mathbb{P}}$$

This is Table 24.3. The "Ratio" column of Table 24.2 is $1+\kappa$ if the whole spread is credit.

**Where illiquidity belongs.** Illiquidity is *not* part of the change of measure; it is an extra yield $\ell$. So

$$s=(1-R)\lambda^{\mathbb{P}}(1+\kappa)+\ell\quad\Rightarrow\quad\text{bond-implied hazard}=\frac{s}{1-R}=\lambda^{\mathbb{P}}(1+\kappa)+\frac{\ell}{1-R}$$

*Example (Baa):* $s=143$ bp and $\lambda^{\mathbb{P}}=0.47\%$. If $\ell=0$, $1+\kappa=5.1$. If $\ell=20$ bp (assumed), $\lambda^{\mathbb{Q}}=123/0.6=2.05\%$ and $1+\kappa=4.4$. Ignoring illiquidity overstates the risk premium.

### 11.4 Semi-Analytical CVA: Every Exposure Is an Option

**General result.** For any uncollateralized netting set with value $V_t$ and independent default,

$$\frac{v_i}{1-R}=E^{\mathbb{Q}}\!\left[e^{-\int_0^{t_i}r\,ds}\max(V_{t_i},0)\right]$$

The right-hand side is, by definition, **today's price of a European option expiring at $t_i$ to enter the remaining portfolio at zero cost**. Hence

$$\boxed{\text{CVA}=(1-R)\sum_iq_i\times\text{OptionValue}(t_i)}$$

| Trade | $V_{t_i}$ | Embedded option |
|---|---|---|
| Purchased option (never negative) | $c_{t_i}$ | $\max(c,0)=c$, so $v_i=(1-R)f_{nd}$: Eq. (24.5) |
| Forward | $(F_{t_i}-K)e^{-r(T-t_i)}$ | Option on a forward (Black-76): Example 24.6 |
| Payer swap | $A_{t_i}(S_{t_i}-K)$ | **Payer swaption** |
| Receiver swap | $A_{t_i}(K-S_{t_i})$ | **Receiver swaption** |

DVA is the mirror image, using the opposite option.

**Proof for a swap.** At $t_i$ a payer swap with fixed rate $K$ is worth $A_{t_i}(S_{t_i}-K)$, where $A$ is the annuity of the remaining payments and $S$ the forward swap rate. Use $A$ as numeraire:

$$E^{\mathbb{Q}}\!\left[e^{-\int_0^{t_i} r}A_{t_i}(S_{t_i}-K)^+\right]=A_0^{(i)}\,E^{A}[(S_{t_i}-K)^+]$$

$S$ is a martingale under the annuity measure. If it is lognormal with volatility $\sigma$, this is Black's formula: $A_0^{(i)}[S_0^{(i)}N(d_1)-KN(d_2)]$. ∎

**Limitation.** This works for a *single* swap. For a netting set, $\max(\sum V_j,0)$ is an option on a **basket**, which generally needs Monte Carlo.

**Worked example.** \$100 million, 5-year annual-pay swap struck at par. Zero curve $z(t)=2\%+0.4\%\,t$ (continuous), swap-rate volatility 30%, counterparty hazard rate 3%, $R=40\%$. Par rate $K=4.0149\%$. Defaults are allocated to the nearest payment date (0–1.5, 1.5–2.5, 2.5–3.5 and 3.5–4.5 years; exposure is nil at year 5).

| $t_i$ | Forward swap rate | Annuity | Payer swaption | Receiver swaption | $q_i$ |
|---|---|---|---|---|---|
| 1 | 4.452% | 3.5386 | 2,664,680 | 1,116,415 | 4.400% |
| 2 | 4.890% | 2.5931 | 3,276,606 | 1,006,748 | 2.825% |
| 3 | 5.327% | 1.6846 | 2,943,738 | 733,995 | 2.742% |
| 4 | 5.760% | 0.8187 | 1,816,575 | 388,002 | 2.661% |

| | Payer swap | Receiver swap |
|---|---|---|
| CVA | **\$203,328** | **\$64,812** |
| As a running spread on the 5-year annuity | 4.5 bp | 1.4 bp |

The exposure profile is **hump-shaped**: diffusion widens it, amortisation of remaining payments shrinks it. The payer has three times the CVA because the curve slopes upward: it pays net early and expects to receive later. Swaption parity (payer − receiver $=A(S-K)$) holds in every row.

### 11.5 Vasicek Loss Density and the Basel IRB Formula

**Distribution.** Let $L$ be the default fraction of a large portfolio with $PD=p$. Setting $V(X)=x$ in (24.10) and solving for $X$:

$$F_V(x)=P(L\le x)=N\!\left(\frac{\sqrt{1-\rho}\,N^{-1}(x)-N^{-1}(p)}{\sqrt\rho}\right)$$

**Density.** Write $y=N^{-1}(x)$ and $g=\frac{\sqrt{1-\rho}\,y-N^{-1}(p)}{\sqrt\rho}$. Since $dy/dx=1/n(y)$,

$$f_V(x)=n(g)\sqrt{\frac{1-\rho}{\rho}}\,\frac1{n(y)}$$

$$\boxed{f_V(x)=\sqrt{\frac{1-\rho}{\rho}}\exp\!\left\{\frac12\left[N^{-1}(x)\right]^2-\frac{\left[\sqrt{1-\rho}\,N^{-1}(x)-N^{-1}(p)\right]^2}{2\rho}\right\}}$$

**Properties:**

| Quantity | Formula |
|---|---|
| Mean | $p$ |
| Variance | $N_2(N^{-1}(p),N^{-1}(p);\rho)-p^2$ |
| Median | $N\!\left(N^{-1}(p)/\sqrt{1-\rho}\right)$ |
| Mode ($\rho<\tfrac12$) | $N\!\left(\frac{\sqrt{1-\rho}}{1-2\rho}N^{-1}(p)\right)$ |
| Expected shortfall | $\frac{1}{1-X}N_2\!\left(N^{-1}(p),\,N^{-1}(1-X);\sqrt\rho\right)$ |

For $\rho>\tfrac12$ the density is U-shaped: almost nobody defaults, or almost everybody does.

| | $p=2\%,\rho=0.1$ | $p=2\%,\rho=0.3$ | $p=1\%,\rho=0.2$ |
|---|---|---|---|
| $\int f$, mean (numerical) | 1.0000, 2.00% | 1.0000, 2.00% | 1.0000, 1.00% |
| Standard deviation | 1.70% | 3.56% | 1.55% |
| Mode | 0.74% | 0.0009% | 0.026% |
| Median | 1.52% | 0.71% | 0.46% |
| 99.9% quantile $V$ | 12.82% | 33.30% | 14.55% |
| 99.9% expected shortfall | 14.95% | 40.20% | 18.14% |

Mode < median < mean: **most years look better than average.** A lender who calibrates to recent calm years will underestimate risk.

**Basel IRB capital.** Banks cover expected loss with pricing and provisions, and hold capital for **unexpected** loss up to 99.9%:

$$\boxed{K=\underbrace{\left[LGD\cdot N\!\left(\frac{N^{-1}(PD)+\sqrt{\rho}\,N^{-1}(0.999)}{\sqrt{1-\rho}}\right)\right.}_{\text{99.9\% loss, from (24.10)}}-\underbrace{\vphantom{\left(\frac{N^{-1}}{\sqrt\rho}\right)}\left.LGD\cdot PD\right]}_{\text{expected loss}}\times MA}$$

For corporate exposures:

$$\rho=0.12\,\frac{1-e^{-50PD}}{1-e^{-50}}+0.24\left(1-\frac{1-e^{-50PD}}{1-e^{-50}}\right),\quad MA=\frac{1+(M-2.5)b}{1-1.5b},\quad b=[0.11852-0.05478\ln PD]^2$$

$$\text{Risk-weighted assets}=12.5\times K\times EAD$$

The **maturity adjustment** $MA$ covers migration risk, which a default-only model misses: long loans can lose value through downgrades. It is larger for good credits, which have further to fall. For $LGD=45\%$ and $M=2.5$ years:

| $PD$ | $\rho$ | $MA$ | $V(0.999,1)$ | $K$ | Risk weight |
|---|---|---|---|---|---|
| 0.05% | 0.237 | 1.752 | 2.04% | 1.57% | 19.7% |
| 0.10% | 0.234 | 1.588 | 3.42% | 2.37% | 29.7% |
| 0.25% | 0.226 | 1.427 | 6.41% | 3.96% | 49.5% |
| 1.00% | 0.193 | 1.260 | 14.03% | 7.39% | 92.3% |
| 2.00% | 0.164 | 1.199 | 19.03% | 9.19% | 114.9% |
| 5.00% | 0.130 | 1.136 | 28.45% | 11.99% | 149.9% |
| 10.00% | 0.121 | 1.099 | 41.25% | 15.45% | 193.1% |

Basel II originally multiplied risk-weighted assets by a scaling factor of 1.06, which these figures exclude. Inputs are real-world PDs and downturn LGDs. Rules vary by jurisdiction and date, so check current regulation before using them.

### 11.6 Quantifying Wrong-Way Risk
Return to Example 24.6 with monthly defaults, and link default to the gold price by a Gaussian copula. Let $\rho_w$ be the correlation between the gold factor and the counterparty's *credit deterioration* factor. The expected exposure is then computed conditional on default in each month.

| $\rho_w$ | −0.6 | −0.3 | 0 | +0.3 | +0.6 |
|---|---|---|---|---|---|
| CVA (\$ million) | 0.47 | 2.41 | **5.73** | 10.32 | 16.20 |
| Multiple of the independent CVA | 0.08 | 0.42 | 1.00 | 1.80 | 2.83 |

The counterparty is a **gold producer**, which is financially strong when gold is high and the bank's exposure is large. This is naturally **right-way** risk ($\rho_w<0$), so 5.73 probably *overstates* CVA. If the seller were a jewellery manufacturer hurt by high gold prices, it would be wrong-way and CVA could be several times larger.

---

## 12. Complete Worked Solutions to All Practice Questions (24.1–24.29)

*Questions are paraphrased; see pp. 583–586 for the original wording. All numbers were checked in Python.*

---

### Question 24.1
**Problem:** The 3-year yield spread is 50 bp and recovery is 30%. Estimate the average hazard rate.

**Solution:** From (24.2):
$$\bar\lambda(3)=\frac{0.0050}{1-0.3}=0.00714$$
**Answer: 0.71% per year.**

---

### Question 24.2
**Problem:** The same company's 5-year spread is 60 bp, with $R=30\%$. Find the 5-year average hazard rate. What does it imply for years 4 and 5?

**Solution:**
$$\bar\lambda(5)=\frac{0.0060}{0.7}=0.00857=\mathbf{0.86\%}$$

Cumulative hazard is additive, so the average over years 4 and 5 is
$$\frac{5(0.008571)-3(0.007143)}{2}=0.01071=\mathbf{1.07\%\text{ per year}}$$

The hazard rate is higher in years 4 and 5 than in years 1 to 3, as is typical of an investment-grade company.

---

### Question 24.3
**Problem:** Real-world or risk-neutral default probabilities for (a) credit VaR and (b) adjusting a derivative's price for default?

**Solution:**
- **(a) Real-world.** Credit VaR asks how large actual losses could be over a horizon.
- **(b) Risk-neutral.** The adjustment is a PV of expected cash flows discounted at the risk-free rate, which is risk-neutral valuation.

---

### Question 24.4
**Problem:** How are recovery rates usually defined?

**Solution:** As the **market value of the bond shortly after default, as a percent of its face value**. This differs from the amount *claimed* in bankruptcy, which in the United States is face value plus accrued interest.

---

### Question 24.5
**Problem:** Explain the difference between an unconditional default probability density and a hazard rate.

**Solution:**
- The **unconditional density** $f(t)$: $f(t)\Delta t$ is the probability, *seen today*, of default in $[t,t+\Delta t]$.
- The **hazard rate** $\lambda(t)$: $\lambda(t)\Delta t$ is the probability of default in $[t,t+\Delta t]$ *conditional on no earlier default*.

They are linked by survival:
$$f(t)=\lambda(t)\,V(t)=\lambda(t)\,e^{-\int_0^t\lambda(u)du}$$
They are equal at $t=0$; afterwards $f(t)<\lambda(t)$ whenever some default probability has accumulated. *Example:* CCC/C in year 3 is 4.77% unconditional and 7.53% conditional.

---

### Question 24.6
**Problem:** Find the 7-year historical hazard rates from Table 24.1, and the spread needed to compensate for them if $R=40\%$.

**Solution:** $\bar\lambda(7)=-\frac17\ln[1-Q(7)]$ and $s=0.6\,\bar\lambda(7)$.

| Rating | $Q(7)$ | Hazard rate | Required spread (bp) |
|---|---|---|---|
| AAA | 0.51% | 0.073% | 4.4 |
| AA | 0.50% | 0.072% | 4.3 |
| A | 0.79% | 0.113% | 6.8 |
| BBB | 2.33% | 0.337% | 20.2 |
| BB | 9.01% | 1.349% | 80.9 |
| B | 20.36% | 3.252% | 195.1 |
| CCC/C | 48.26% | 9.413% | 564.8 |

*Example (BBB):* $-\ln(0.9767)/7=0.00337$, and $0.6\times33.7=20.2$ bp. Actual spreads are much higher (about 180 bp for BBB before 2019), which is the risk premium of Section 24.5. The AAA and AA ordering is reversed by one basis point of sampling noise.

---

### Question 24.7
**Problem:** Describe netting. Why can a new transaction increase or reduce credit exposure to a counterparty?

**Solution:** With netting, all outstanding transactions with a counterparty are treated as **one transaction** on default. The counterparty cannot default on trades that are liabilities to it while enforcing those that are assets. Exposure is $\max(\sum V_j,0)$ rather than $\sum\max(V_j,0)$.

Let the existing trade be worth $V_1$ and the new one $V_2$. Exposure goes from $\max(V_1,0)$ to $\max(V_1+V_2,0)$.
- If $V_2$ tends to have the **same sign** as $V_1$ (positive correlation), exposure rises.
- If it tends to have the **opposite sign** (a full or partial unwind), exposure falls.

*Example:* $V_1=+10$. A new trade worth $-6$ cuts exposure to 4; one worth $+6$ raises it to 16.

---

### Question 24.8
**Problem:** Why is it true that "DVA can improve the bottom line when a bank is experiencing financial difficulties"?

**Solution:** The bank's derivatives book is worth $f_{nd}-\text{CVA}+\text{DVA}$ with $\text{DVA}=\sum q_i^*v_i^*$. In difficulty, the bank's credit spread widens, its default probabilities $q_i^*$ rise and DVA rises. The increase is a reported gain.

The economic logic is that the bank may not pay all it owes. The gain is hard to realise: the bank cannot easily sell protection on itself. For this reason regulators generally exclude it from capital.

---

### Question 24.9
**Problem:** Compare the Gaussian copula model for time to default with CreditMetrics on (a) the definition of a credit loss and (b) the modelling of default correlation.

**Solution:**

| | Copula for time to default | CreditMetrics |
|---|---|---|
| **(a) Credit loss** | Only when a **default** occurs | On **defaults and downgrades** (upgrades are negative losses) |
| **(b) Correlation** | Gaussian copula applied to **times to default** | Gaussian copula applied to **rating transitions** |

In both, the copula correlation is typically based on equity-return correlations.

---

### Question 24.10
**Problem:** Show that a coupon-bearing corporate bond equals the sum of its constituent zeros when the claim is the no-default value, but not when the claim is face value plus accrued interest.

**Solution:** Let the promised cash flows be $c_j$ at $T_j$. Defaults can occur at times $t_i$ with risk-neutral probability $q_i$. Let $P(t,T)$ be the risk-free discount factor, $G_i=\sum_{T_j>t_i}c_jP(t_i,T_j)$ the bond's no-default value, and $C_i$ the claim. Then

$$B=\sum_jc_jP(0,T_j)-\sum_iq_iP(0,t_i)\left[G_i-RC_i\right]$$

**Case 1, $C_i=G_i$.** The loss is $(1-R)G_i$, which is linear in the cash flows:
$$B=\sum_j\underbrace{\left\{c_jP(0,T_j)-(1-R)\sum_{t_i<T_j}q_iP(0,t_i)\,c_jP(t_i,T_j)\right\}}_{\text{value of the zero paying }c_j\text{ at }T_j}$$
The bond is the sum of its zeros. ∎

**Case 2, $C_i=L+a(t_i)$.** The recovery $R[L+a(t_i)]$ is one lump sum that depends on the principal and accrued interest, not on the remaining coupons' values. A stand-alone coupon strip would claim its own amount, and these claims do not add up to $L+a(t_i)$. So the value is not the sum of the values of the zeros.

**Numerical check.** 2-year bond, 8% annual coupon, $r=5\%$, $q=3\%$ at 0.5 and 1.5 years, $R=40\%$:

| Claim | Whole bond | Sum of zeros claiming no-default value |
|---|---|---|
| No-default value | 101.677 | 101.677 ✓ |
| Face plus accrued (104) | 101.616 | 101.677 ✗ |

---

### Question 24.11
**Problem:** A 4-year bond has a 4% coupon (semiannual) and yields 5% (continuous). The risk-free rate is 3% (continuous). Defaults can occur at the end of each year, immediately before the payment. $R=30\%$. Find the constant annual risk-neutral default probability.

**Solution:**
- Market price at 5%: **96.19**. Risk-free price at 3%: **103.66**.
- PV of expected loss: **7.46**.

Let $Q$ be the unconditional probability of default each year. Because default is just before the payment, the risk-free value includes the coupon due then.

| Time | Risk-free value | Loss given default | Discount factor | PV of loss |
|---|---|---|---|---|
| 1 | 104.78 | 74.78 | 0.9704 | 72.57 |
| 2 | 103.88 | 73.88 | 0.9418 | 69.58 |
| 3 | 102.96 | 72.96 | 0.9139 | 66.68 |
| 4 | 102.00 | 72.00 | 0.8869 | 63.86 |
| **Total** | | | | **272.69** |

$$272.69\,Q=7.46\;\Rightarrow\;\mathbf{Q=2.74\%\text{ per year}}$$

*Check:* (24.2) gives $0.02/0.7=2.86\%$, which is close.

---

### Question 24.12
**Problem:** 3- and 5-year bonds pay a 4% annual coupon and yield 4.5% and 4.75% (continuous). The risk-free rate is 3.5%. $R=40\%$. Defaults occur mid-year. Default rates are $Q_1$ (years 1–3) and $Q_2$ (years 4–5). Estimate both.

**Solution:** $Q_1$ and $Q_2$ are unconditional annual probabilities.

| | 3-year | 5-year |
|---|---|---|
| Market price | 98.35 | 96.24 |
| Risk-free price | 101.23 | 101.97 |
| PV of expected loss | **2.88** | **5.73** |

PV of loss given default (risk-free value less 40, discounted at 3.5%):

| Default time | 3y bond: risk-free value | 3y bond: PV of loss | 5y bond: risk-free value | 5y bond: PV of loss |
|---|---|---|---|---|
| 0.5 | 103.01 | 61.92 | 103.77 | 62.67 |
| 1.5 | 102.61 | 59.41 | 103.40 | 60.16 |
| 2.5 | 102.20 | 56.98 | 103.01 | 57.73 |
| 3.5 | | | 102.61 | 55.39 |
| 4.5 | | | 102.20 | 53.13 |

**3-year bond:** $178.31\,Q_1=2.880\Rightarrow\mathbf{Q_1=1.61\%}$

**5-year bond:** $180.56\,Q_1+108.53\,Q_2=5.732$, so
$$Q_2=\frac{5.732-180.56(0.016149)}{108.53}=\mathbf{2.59\%}$$

*If the rates are read as conditional on survival instead, the answers are 1.64% and 2.76%.*

---

### Question 24.13
**Problem:** A financial institution has a sterling interest rate swap with X and an exactly offsetting swap with Y. Which statements are true?

**Solution:** The swaps are worth $V$ and $-V$, with different counterparties, so there is no netting between them.

- **(a) The total PV of the cost of defaults is the sum of the two. TRUE.** PVs are additive.
- **(b) Expected exposure on both is the sum of the expected exposures. TRUE.** Expectations add, whatever the dependence.
- **(c) The 95% upper limit for total exposure is the sum of the two 95% limits. FALSE.** Percentiles do not add. Total exposure is $\max(V,0)+\max(-V,0)=|V|$ and only one term can be non-zero at a time.

*Illustration of (c):* if $V\sim N(0,1)$, each 95% limit is 1.645 and the sum is 3.29, but the 95% point of $|V|$ is 1.96.

---

### Question 24.14
**Problem:** Explain: "A long forward contract subject to credit risk is a combination of a short position in a no-default put and a long position in a call subject to credit risk."

**Solution:** Assume default matters only at maturity.
- If $S_T>K$, the contract is worth $S_T-K$ **to the holder**, who depends on the counterparty paying. This is a long call **subject to credit risk**.
- If $S_T<K$, the holder **owes** $K-S_T$ and must pay even if the counterparty has defaulted. This is a short put that is **unaffected by the counterparty's default**, that is, a no-default put.

$$f=c_{\text{risky}}-p_{\text{no-default}}$$

Without credit risk this is put–call parity: long forward = long call − put. (The holder's own default risk is ignored; including it adds DVA to the put leg.)

---

### Question 24.15
**Problem:** Why does the credit exposure on a matched pair of forward contracts resemble a straddle?

**Solution:** A matched pair is a long forward with one counterparty and an offsetting short forward with another. If the first is worth $V$, the second is worth $-V$. Total exposure is

$$\max(V,0)+\max(-V,0)=|V|$$

At maturity this is $|S_T-K|=\max(S_T-K,0)+\max(K-S_T,0)$, the payoff of a long call plus a long put with the same strike: a **straddle**. The institution has no market risk but has credit risk whichever way the price moves, and that exposure grows with volatility.

---

### Question 24.16
**Problem:** Why is the impact of credit risk on a matched pair of interest rate swaps less than on a matched pair of currency swaps?

**Solution:** Exposure on a matched pair is $|V|$, so it depends on how far $V$ can move.
- **Interest rate swap:** principal is not exchanged. Only net interest differences are at risk, and $V$ is pulled to zero as payments are made.
- **Currency swap:** principals **are exchanged at the end**, so $V$ depends on the exchange rate applied to the whole principal. Exposure tends to keep growing until the final exchange.

Because $|V|$ is typically much larger for currency swaps, so is the expected loss from default.

---

### Question 24.17
**Problem:** Explain: "When a bank is negotiating currency swaps, it should try to ensure that it is receiving the lower interest rate currency from companies with low credit risk."

**Solution:** In a risk-neutral world the low-interest-rate currency is expected to **appreciate** (covered interest parity: its forward price exceeds its spot price).

A bank *receiving* the low-rate currency also receives less interest than it pays, so it has negative net cash flows early and a positive expected cash flow at the final principal exchange. The swap's value to the bank is therefore expected to become **positive**, giving significant credit exposure.

When the bank receives the *high*-rate currency, the swap is expected to become a liability, with little exposure. So the bank should reserve the first type of trade for counterparties with **low credit risk**.

---

### Question 24.18
**Problem:** Does put–call parity hold when there is default risk?

**Solution: In general, no.** Suppose both options are bought from the same company, whose credit spread is $s$. From Section 24.7:

$$c^*=c\,e^{-sT},\quad p^*=p\,e^{-sT}\;\Rightarrow\;c^*-p^*=e^{-sT}\left(S_0-Ke^{-rT}\right)\ne S_0-Ke^{-rT}$$

unless $s=0$ or $S_0=Ke^{-rT}$.

The no-arbitrage proof fails because the stock and the risk-free bond carry no counterparty risk while the options do, so the two portfolios no longer pay the same in every state. If the options come from different sellers, the relationship is worse still: $c^*-p^*=ce^{-s_cT}-pe^{-s_pT}$. A modified parity does hold for a single seller if *all* terms are scaled by the same factor. Parity is a good approximation for exchange-traded or fully collateralized options.

---

### Question 24.19
**Problem:** In an asset swap, the promised coupons on a bond worth par are exchanged for floating plus a spread. Show that the cost of default equals the PV of the spread payments.

**Solution:** Assume a principal of 1. Define $G$ as the bond's no-default value and $B$ as its market price, so $B=1$ and the PV of the cost of default is $G-B$.

The asset swap exchanges *promised* coupons, paid whether or not the bond defaults, so both legs are valued at the risk-free rate. The swap is worth zero at inception:

$$PV(\text{promised coupons})=PV(\text{floating})+PV(\text{spread})$$

Add the PV of the principal at maturity to both sides. The left becomes $G$. On the right, floating plus principal is a risk-free floater worth 1:

$$G=1+PV(\text{spread})\;\Rightarrow\;\boxed{PV(\text{spread})=G-1=G-B=PV(\text{cost of default})}\;∎$$

**Numerical check.** 5-year bond at par (100), 6% annual coupon, $r=4\%$ (continuous). $G=108.523$, so the cost of default is 8.523. The annuity factor is 4.4417, so the spread is $8.523/4.4417=1.919$ per 100. Directly, the par risk-free coupon is 4.081 and $6-4.081=1.919$ ✓.

---

### Question 24.20
**Problem:** Show that in Merton's model the credit spread on a $T$-year zero is $-\ln[N(d_2)+N(-d_1)/L]/T$, where $L=De^{-rT}/V_0$.

**Solution:** Using (24.3):
$$B_0=V_0-E_0=V_0[1-N(d_1)]+De^{-rT}N(d_2)=V_0N(-d_1)+De^{-rT}N(d_2)$$

Since $V_0=De^{-rT}/L$:
$$B_0=De^{-rT}\left[N(d_2)+\frac{N(-d_1)}{L}\right]$$

The yield $y$ satisfies $B_0=De^{-yT}$, so $e^{-(y-r)T}=N(d_2)+N(-d_1)/L$ and

$$\boxed{y-r=-\frac1T\ln\left[N(d_2)+\frac{N(-d_1)}{L}\right]}\;∎$$

**Check with Example 24.3:** $L=9.5123/12.3954=0.7674$. The formula gives 1.2366%; directly, $-\ln(9.3954/10)-0.05=1.2366\%$ ✓. Since $d_1$ and $d_2$ depend only on $L$, $\sigma_V$ and $T$, so does the spread.

---

### Question 24.21
**Problem:** The 3-year zero-coupon spread of a corporation is 1%. By how much does Black–Scholes–Merton overstate the value of a 3-year European option sold by it?

**Solution:** $f=f_{nd}e^{-0.01\times3}=0.9704f_{nd}$.

- The default-adjusted value is **2.96% below** the BSM value.
- Relative to the true value, BSM is too high by $e^{0.03}-1=$ **3.05%**.

**Answer: BSM overstates the price by about 3%.** This assumes no collateral, no netting, and equal recovery on the option and the bond.

---

### Question 24.22
**Problem:** Give an example of (a) right-way risk and (b) wrong-way risk.

**Solution:**
- **(a) Right-way:** a gold producer sells gold forward to a bank to hedge. The bank's exposure is large when gold rises, which is when the producer is healthiest. (This is Example 24.6.)
- **(b) Wrong-way:** a company uses derivatives to **speculate** in the same direction as its business, for example an oil producer that *buys* oil forward. When oil falls, the bank's exposure rises and the producer weakens. Another example is buying credit protection on a bank from a similar bank, or AIG in Business Snapshot 24.1.

Generally, a hedging counterparty tends to create right-way risk and a speculating counterparty wrong-way risk.

---

### Question 24.23
**Problem:** Zero-coupon spreads for 1 to 5 years are 50, 60, 70, 80 and 87 bp. $R=35\%$. Estimate the average hazard rate each year.

**Solution:** $\bar\lambda(t)=s(t)/0.65$, and the hazard rate in year $t$ is $t\bar\lambda(t)-(t-1)\bar\lambda(t-1)$.

| Year | Spread | Average hazard from 0 | **Hazard in the year** |
|---|---|---|---|
| 1 | 0.50% | 0.769% | **0.77%** |
| 2 | 0.60% | 0.923% | **1.08%** |
| 3 | 0.70% | 1.077% | **1.38%** |
| 4 | 0.80% | 1.231% | **1.69%** |
| 5 | 0.87% | 1.338% | **1.77%** |

Five-year survival is $e^{-5\times0.013385}=93.5\%$.

---

### Question 24.24
**Problem:** A 3-year bond has a 7% coupon (semiannual) and yields 5% (semiannual). The risk-free rate is 4% (semiannual). Defaults can occur every six months, immediately before a coupon. $R=45\%$. Estimate the constant hazard rate.

**Solution:**
- Market price: **105.51**. Risk-free price: **108.40**. PV of expected loss: **2.894**.

| Time | Risk-free value (with coupon) | Loss given default | PV of loss |
|---|---|---|---|
| 0.5 | 110.57 | 65.57 | 64.28 |
| 1.0 | 109.21 | 64.21 | 61.72 |
| 1.5 | 107.83 | 62.83 | 59.20 |
| 2.0 | 106.41 | 61.41 | 56.74 |
| 2.5 | 104.97 | 59.97 | 54.32 |
| 3.0 | 103.50 | 58.50 | 51.95 |

With default probability $e^{-\lambda(k-1)/2}-e^{-\lambda k/2}$ at time $k/2$:

$$\sum_{k=1}^{6}\left(e^{-\lambda(k-1)/2}-e^{-\lambda k/2}\right)\times PV_k=2.894\;\Rightarrow\;\boldsymbol{\lambda=1.70\%\text{ per year}}$$

This is a 0.848% conditional default probability every six months. *Check:* (24.2) with a continuously compounded spread gives $0.978\%/0.55=1.78\%$, which is close.

---

### Question 24.25
**Problem:** Distinguish real-world from risk-neutral default probabilities. Which is higher? A bank agrees to pay \$100 at the end of 1 year if a company's rating falls from A to BBB or lower during the year. The risk-free rate is 5%. Estimate the value using Table 24.4. What are the assumptions, and do they overstate or understate the value?

**Solution:**

**Distinction.** Real-world probabilities come from historical data and are used for scenario analysis and credit VaR. Risk-neutral probabilities are implied from market prices and are used for valuation. **Risk-neutral probabilities are higher**, because investors require an expected return above the risk-free rate for bearing default risk.

**Valuation.** From the A row, the probability of BBB or lower is
$$5.27+0.28+0.12+0.02+0.05=5.74\%$$
$$\text{Value}=100\times0.0574\times e^{-0.05}=\mathbf{\$5.46}$$
(\$5.47 with annual compounding.)

**Assumptions and bias:**

| Assumption | Effect on value |
|---|---|
| Real-world probabilities are used where risk-neutral ones are needed. Downgrades cluster in bad times, so the risk-neutral probability should be higher | **Understates** |
| Table 24.4 records *year-end* ratings. A company that falls to BBB and returns to A during the year is missed | **Understates** |
| The bank itself will not default | Overstates slightly, from the buyer's viewpoint |

Overall, **\$5.46 is likely to be an underestimate.**

---

### Question 24.26
**Problem:** $E_0=\$4$ million, $\sigma_E=60\%$, $D=\$15$ million in 2 years, $r=6\%$. Use Merton's model to find the expected loss, default probability and recovery rate.

**Solution:** Solve (24.3) and (24.4) by Newton's method:

| Iteration | $V_0$ | $\sigma_V$ | $F$ |
|---|---|---|---|
| 0 | 17.303807 | 0.138698 | 1.2e−01 |
| 1 | 17.104364 | 0.156144 | 1.2e−02 |
| 2 | 17.084093 | 0.157608 | 8.4e−05 |
| 3 | 17.083947 | 0.157618 | 4.2e−09 |

So $V_0=\$17.084$ million and $\sigma_V=15.76\%$, giving $d_1=1.2334$ and $d_2=1.0105$.

- **Default probability:** $N(-1.0105)=\mathbf{15.61\%}$.
- **Debt value:** $17.084-4=\$13.084$ million. PV of the promised payment: $15e^{-0.12}=\$13.304$ million.
- **Expected loss:** \$0.220 million, or $0.2199/13.3038=\mathbf{1.65\%}$ of the no-default value.
- **Recovery rate:** expected loss $=PD\times(1-R)$, so
$$R=1-\frac{0.016526}{0.156128}=\mathbf{89.4\%}$$

*Direct check:* $E[V_T\mid V_T<D]/D=\frac{V_0e^{rT}N(-d_1)}{D\,N(-d_2)}=89.4\%$ ✓. The implied credit spread is 83 bp.

---

### Question 24.27
**Problem:** \$10 million of exposures; 1-year PD 1%; recovery 40%; copula correlation 0.2. Estimate the 99.5% 1-year credit VaR.

**Solution:**
$$V(0.995,1)=N\!\left(\frac{N^{-1}(0.01)+\sqrt{0.2}\,N^{-1}(0.995)}{\sqrt{0.8}}\right)=N\!\left(\frac{-2.3263+0.4472\times2.5758}{0.8944}\right)=9.46\%$$

$$\text{Credit VaR}=10\times0.0946\times(1-0.4)=\mathbf{\$0.568\text{ million}}$$

The expected loss is \$0.06 million, so the unexpected loss is about \$0.51 million.

---

### Question 24.28
**Problem:** Extend Example 24.6 to defaults in the middle of each month, with monthly default probability 0.001667 in year 1 and 0.0025 in year 2.

**Solution:** Use $t_i=(i-0.5)/12$ for $i=1,\dots,24$ and
$$v_i=e^{-0.1}(0.7)\left[1600N(d_1(t_i))-1500N(d_2(t_i))\right]$$

| Month | $t_i$ | $v_i$ | $q_iv_i$ | | Month | $t_i$ | $v_i$ | $q_iv_i$ |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.0417 | 64.31 | 0.1072 | | 13 | 1.0417 | 115.42 | 0.2885 |
| 2 | 0.1250 | 70.14 | 0.1169 | | 14 | 1.1250 | 118.39 | 0.2960 |
| 3 | 0.2083 | 75.98 | 0.1267 | | 15 | 1.2083 | 121.26 | 0.3032 |
| 4 | 0.2917 | 81.27 | 0.1355 | | 16 | 1.2917 | 124.04 | 0.3101 |
| 5 | 0.3750 | 86.10 | 0.1435 | | 17 | 1.3750 | 126.74 | 0.3169 |
| 6 | 0.4583 | 90.56 | 0.1510 | | 18 | 1.4583 | 129.37 | 0.3234 |
| 7 | 0.5417 | 94.70 | 0.1579 | | 19 | 1.5417 | 131.92 | 0.3298 |
| 8 | 0.6250 | 98.60 | 0.1644 | | 20 | 1.6250 | 134.41 | 0.3360 |
| 9 | 0.7083 | 102.29 | 0.1705 | | 21 | 1.7083 | 136.84 | 0.3421 |
| 10 | 0.7917 | 105.79 | 0.1763 | | 22 | 1.7917 | 139.21 | 0.3480 |
| 11 | 0.8750 | 109.13 | 0.1819 | | 23 | 1.8750 | 141.53 | 0.3538 |
| 12 | 0.9583 | 112.34 | 0.1873 | | 24 | 1.9583 | 143.80 | 0.3595 |

Year 1 contributes 1.819 and year 2 contributes 3.907.

$$\textbf{CVA}=\mathbf{\$5.73\text{ million}},\qquad\text{value}=90.48-5.73=\$84.76\text{ million}$$

This is slightly below the two-interval 5.77: $v(t)$ is concave, so a single midpoint overstates the average exposure in each year.

---

### Question 24.29
**Problem:** Calculate DVA in Example 24.6 with mid-month defaults, bank default probability 0.001 per month for two years, and 30% recovery.

**Solution:** The counterparty's exposure to the bank is $\max(K-F_t,0)e^{-r(T-t)}$, a put on the forward:
$$v_i^*=e^{-rT}(1-R)\left[KN(-d_2(t_i))-F_0N(-d_1(t_i))\right]$$

| Month | $v_i^*$ | | Month | $v_i^*$ | | Month | $v_i^*$ | | Month | $v_i^*$ |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.97 | | 7 | 31.37 | | 13 | 52.08 | | 19 | 68.58 |
| 2 | 6.80 | | 8 | 35.26 | | 14 | 55.05 | | 20 | 71.07 |
| 3 | 12.64 | | 9 | 38.95 | | 15 | 57.92 | | 21 | 73.50 |
| 4 | 17.94 | | 10 | 42.45 | | 16 | 60.71 | | 22 | 75.87 |
| 5 | 22.76 | | 11 | 45.79 | | 17 | 63.40 | | 23 | 78.19 |
| 6 | 27.22 | | 12 | 49.00 | | 18 | 66.03 | | 24 | 80.46 |

$$\textbf{DVA}=0.001\times\sum v_i^*=0.001\times1134.03=\mathbf{\$1.13\text{ million}}$$

**Parity check:** $v_i-v_i^*=(1-R)e^{-rT}(F_0-K)=63.34$ for every month; for month 1, $64.31-0.97=63.34$ ✓.

**Value with both adjustments:** $90.48-5.73+1.13=\mathbf{\$85.89\text{ million}}$.

---

## 13. Formula Sheet, Common Traps & Mastery Checklist

### 13.1 Formula Sheet

| Result | Formula |
|---|---|
| Default probability (24.1) | $Q(t)=1-e^{-\bar\lambda(t)t}$ |
| Spread to hazard (24.2) | $\bar\lambda=s/(1-R)$ |
| Expected excess bond return | $(1-R)(\bar\lambda^{\mathbb{Q}}-\bar\lambda^{\mathbb{P}})$ |
| Merton (24.3), (24.4) | $E_0=V_0N(d_1)-De^{-rT}N(d_2)$; $\sigma_EE_0=N(d_1)\sigma_VV_0$; $PD=N(-d_2)$ |
| Merton spread | $-\ln[N(d_2)+N(-d_1)/L]/T$ |
| CVA, DVA | $\sum q_iv_i$, $\sum q_i^*v_i^*$; value $=f_{nd}-\text{CVA}+\text{DVA}$ |
| Interval default probability | $e^{-s_{i-1}t_{i-1}/(1-R)}-e^{-s_it_i/(1-R)}$ |
| Single positive payoff | $f=f_{nd}e^{-(y-y_{nd})T}$ |
| Forward exposure | $v_i=e^{-rT}(1-R)[F_0N(d_1(t_i))-KN(d_2(t_i))]$ |
| One-factor copula (24.9) | $N\!\left(\frac{N^{-1}(Q)-\sqrt\rho F}{\sqrt{1-\rho}}\right)$ |
| Worst-case default rate (24.10) | $N\!\left(\frac{N^{-1}(Q)+\sqrt\rho N^{-1}(X)}{\sqrt{1-\rho}}\right)$ |
| Credit VaR | $L(1-R)V(X,T)$ |
| Duffie–Singleton | Discount at $r+(1-R)\lambda$ |

### 13.2 Common Traps
1. **Averaging hazard rates wrongly.** Cumulative hazards $t\bar\lambda(t)$ add; averages do not.
2. **Using the wrong measure.** Historical PDs in CVA understate it; spread-implied PDs in credit VaR overstate it.
3. **Reading $d_2$ as a probability.** The PD is $N(-d_2)$.
4. **Discounting forward exposure by $e^{-rt_i}$.** The factor is $e^{-rT}$.
5. **Forgetting that losses are asymmetric.** Exposure is $\max(V,0)$, never $V$.
6. **Assuming collateral removes exposure.** The cure period leaves gap risk, in both directions.
7. **Adding percentiles.** PVs and expectations add; peak exposures do not.
8. **Mixing sign conventions.** In (24.9) low $F$ is bad; in the CreditMetrics example high $x$ is bad.
9. **Believing a barrier fixes Merton's short spreads.** Only jumps or uncertainty do.

### 13.3 Mastery Checklist
Before moving to **Chapter 25 (Credit Derivatives)**, make sure you can do the following without notes:

1. Derive (24.1) from the definition of a hazard rate, and convert between conditional and unconditional probabilities.
2. Bootstrap hazard rates from bond prices, and explain why (24.2) is so accurate.
3. Give Hull's reasons why $\mathbb{Q}$ exceeds $\mathbb{P}$, identify the dominant one, and link Table 24.2 to Table 24.3.
4. Set up and solve Merton's two equations, then obtain PD, debt value, spread and implied recovery.
5. Compute CVA and DVA for an option and a forward, and exposure under a collateral agreement with a cure period.
6. Derive (24.8) from (24.7), and (24.10) from (24.9).
7. Explain what CreditMetrics captures that the Vasicek formula does not.
8. Explain how correlation can multiply credit VaR while leaving expected loss unchanged.

---

## 14. Appendix — Python Verification Script

Requires `numpy` and `scipy`. It re-derives the main results of the guide and stops with an error if any disagrees.

```python
from math import exp, log, sqrt
from scipy.stats import norm
from scipy.optimize import brentq, fsolve
from scipy.integrate import quad

N = lambda x: float(norm.cdf(x))
I = lambda x: float(norm.ppf(x))
n = lambda x: float(norm.pdf(x))

def check(name, got, want, tol):
    assert abs(got - want) <= tol, (name, got, want)
    print(f"ok  {name:32s} {got:.5f}")

# Example 24.2: exact hazard-rate bootstrap
def flows(T): return [(k / 2, 4 + (100 if k == 2 * T else 0)) for k in range(1, 2 * T + 1)]
def pv(T, y): return sum(c * exp(-y * t) for t, c in flows(T))
def loss(T, t): return sum(c * exp(-.05 * u) for u, c in flows(T) if u > t) - 40 * exp(-.05 * t)
def expected_loss(T, lams):
    S, total = 1.0, 0.0
    for k in range(2 * T):
        S2 = S * exp(-lams[k // 2] / 2)
        total += (S - S2) * loss(T, .25 + k / 2)
        S = S2
    return total
lams = []
for T, y, want in ((1, .065, .0246), (2, .068, .0348), (3, .0695, .0374)):
    lams.append(brentq(lambda l: expected_loss(T, lams + [l]) - (pv(T, .05) - pv(T, y)), 1e-6, .5))
    check(f"Ex 24.2 hazard year {T}", lams[-1], want, 6e-5)

# Merton: Example 24.3 and Question 24.26
def merton(E, sE, D, r, T):
    d1 = lambda V, s: (log(V / D) + (r + s * s / 2) * T) / (s * sqrt(T))
    def eqs(x):
        V, s = x; a = d1(V, s)
        return [V * N(a) - D * exp(-r * T) * N(a - s * sqrt(T)) - E, N(a) * s * V - sE * E]
    V, s = fsolve(eqs, [E + D * exp(-r * T), sE * E / (E + D * exp(-r * T))], xtol=1e-12)
    pd = N(-(d1(V, s) - s * sqrt(T)))
    el = 1 - (V - E) / (D * exp(-r * T))
    return V, s, pd, el, 1 - el / pd
for name, args, want in (("Ex 24.3", (3, .8, 10, .05, 1), (12.40, .2123, .127, .0123, .903)),
                         ("Q24.26", (4, .6, 15, .06, 2), (17.084, .1576, .1561, .0165, .894))):
    for lab, g, w in zip(("V0", "sigV", "PD", "EL", "R"), merton(*args), want):
        check(f"{name} {lab}", g, w, 5e-3 if lab == "V0" else 6e-4)

# CVA and DVA: Example 24.6, Questions 24.28 and 24.29
def v(t, w=1):          # w=+1 bank's exposure, w=-1 counterparty's exposure
    a = (log(1600 / 1500) + .02 * t) / (.2 * sqrt(t)); b = a - .2 * sqrt(t)
    return .7 * exp(-.1) * w * (1600 * N(w * a) - 1500 * N(w * b))
mid = [(k + .5) / 12 for k in range(24)]
check("Ex 24.6 CVA", .02 * v(.5) + .03 * v(1.5), 5.77, .005)
check("Q24.28 CVA", sum((.001667 if t < 1 else .0025) * v(t) for t in mid), 5.73, .005)
check("Q24.29 DVA", sum(.001 * v(t, -1) for t in mid), 1.13, .005)

# Vasicek: Example 24.8, Question 24.27, density, Basel
W = lambda X, p, rho: N((I(p) + sqrt(rho) * I(X)) / sqrt(1 - rho))
check("Ex 24.8 VaR", 40 * W(.999, .02, .1), 5.13, .005)
check("Q24.27 VaR", 6 * W(.995, .01, .2), .568, .0005)
def f(x, p, rho):
    y = I(x)
    return sqrt((1 - rho) / rho) * exp(y * y / 2 - (sqrt(1 - rho) * y - I(p)) ** 2 / (2 * rho))
g = lambda k: quad(lambda y: N(y) ** k * f(N(y), .02, .1) * n(y), -8, 8, limit=400)[0]
check("Vasicek density total", g(0), 1, 1e-6)
check("Vasicek density mean", g(1), .02, 1e-6)
pd = .01; e = (1 - exp(-50 * pd)) / (1 - exp(-50)); rho = .12 * e + .24 * (1 - e)
b = (.11852 - .05478 * log(pd)) ** 2
check("Basel risk weight, PD 1%", 1250 * .45 * (W(.999, pd, rho) - pd) / (1 - 1.5 * b), 92.3, .05)

# Bond questions 24.11, 24.12, 24.24
PVL = [sum((2 + 100 * (k == 8)) * exp(-.03 * k / 2) for k in range(2 * t, 9)) - 30 * exp(-.03 * t) for t in (1, 2, 3, 4)]
px = lambda y: sum((2 + 100 * (k == 8)) * exp(-y * k / 2) for k in range(1, 9))
check("Q24.11 Q", (px(.03) - px(.05)) / sum(PVL), .0274, 5e-5)
P = lambda T, y: sum((4 + 100 * (k == T)) * exp(-y * k) for k in range(1, T + 1))
G = lambda T: [sum((4 + 100 * (k == T)) * exp(-.035 * k) for k in range(i + 1, T + 1)) - 40 * exp(-.035 * (i + .5)) for i in range(T)]
Q1 = (P(3, .035) - P(3, .045)) / sum(G(3))
Q2 = (P(5, .035) - P(5, .0475) - Q1 * sum(G(5)[:3])) / sum(G(5)[3:])
check("Q24.12 Q1", Q1, .0161, 6e-5); check("Q24.12 Q2", Q2, .0259, 6e-5)
c = lambda k: 3.5 + 100 * (k == 6)
H = [sum(c(k) / 1.02 ** k for k in range(j, 7)) - 45 / 1.02 ** j for j in range(1, 7)]
gap = sum(c(k) * (1.02 ** -k - 1.025 ** -k) for k in range(1, 7))
lam = brentq(lambda l: sum((exp(-l * j / 2) - exp(-l * (j + 1) / 2)) * H[j] for j in range(6)) - gap, 1e-6, .5)
check("Q24.24 hazard", lam, .0170, 5e-5)
print("All checks passed.")
```
