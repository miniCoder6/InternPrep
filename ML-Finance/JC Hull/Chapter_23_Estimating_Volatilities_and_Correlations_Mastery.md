# Chapter 23: Estimating Volatilities and Correlations — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 23 (pp. 542–561)

> **Chapter Thesis:** Volatility and correlation are not constants. They are unobserved, time-varying quantities that must be *filtered* from returns. Every model in the chapter is a weighted average of squared returns (or cross-products): **equal weights** → **EWMA** (exponential weights) → **GARCH(1,1)** (exponential weights plus a pull toward a long-run variance). Maximum likelihood chooses the weights, the Ljung–Box test checks them, and $\alpha+\beta$ controls every forecast.

**How the numbers were checked.** All arithmetic was recomputed in Python. The S&P 500 results (Tables 23.1–23.4) and Questions 23.15, 23.16, 23.19 and 23.20 were recomputed from Hull's own spreadsheets. His site paths returned 404 when this guide was written, so archived copies were used. Results that come from those files rather than from the printed page are labelled **[Hull data]**.

**Numbering in the 11th Global Edition.** There are three worked examples: 23.1 (EWMA), 23.2 (GARCH) and 23.3 (correlation). Table 23.1 is the MLE spreadsheet, 23.2 the autocorrelations, 23.3 the volatility term structure, and 23.4 the impact of a volatility change. The MLE illustrations in Section 23.5 are unnumbered.

---

## Table of Contents

1. [Big Picture & Notation](#1-big-picture--notation)
2. [Section 23.1 — Estimating Volatility](#2-section-231--estimating-volatility)
3. [Section 23.2 — The EWMA Model](#3-section-232--the-ewma-model)
4. [Section 23.3 — The GARCH(1,1) Model](#4-section-233--the-garch11-model)
5. [Section 23.4 — Choosing Between the Models](#5-section-234--choosing-between-the-models)
6. [Section 23.5 — Maximum Likelihood Methods](#6-section-235--maximum-likelihood-methods)
7. [Section 23.6 — Forecasting Future Volatility](#7-section-236--forecasting-future-volatility)
8. [Section 23.7 — Correlations](#8-section-237--correlations)
9. [Advanced Extensions](#9-advanced-extensions)
10. [Complete Worked Solutions (23.1–23.20)](#10-complete-worked-solutions-2312320)
11. [Formula Sheet, Pitfalls & Mastery Checklist](#11-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture & Notation

### 1.1 Two Different Questions

| Use | What is needed | Horizon | Section |
|---|---|---|---|
| **VaR / ES** (model-building approach, Ch. 22) | *Current* volatilities and correlations | 1–10 days | 23.1–23.5, 23.7 |
| **Derivative valuation** | *Average* variance over the option's life | Weeks to years | 23.6 |

EWMA and GARCH can give almost the same answer to the first question and very different answers to the second.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $S_i$ | Value of the market variable at the end of day $i$ |
| $u_i$ | Return during day $i$ (between the end of day $i-1$ and the end of day $i$) |
| $\sigma_n$ | Volatility **for day $n$**, estimated **at the end of day $n-1$** |
| $\sigma_n^2$ (or $v_n$) | The **variance rate** for day $n$ |
| $V_L$ | Long-run average variance rate |
| $\lambda$ | EWMA decay parameter |
| $\omega,\alpha,\beta,\gamma$ | GARCH(1,1) parameters, with $\omega=\gamma V_L$ and $\gamma=1-\alpha-\beta$ |

**Timing.** $\sigma_n$ depends only on information up to the end of day $n-1$. It is a *forecast* for day $n$, so $\sigma_n^2$ uses $u_{n-1}$, never $u_n$. Most implementation errors are off-by-one errors here.

**Subscripts.** In Chapter 22 the subscript on $\sigma$ identified the market variable. In this chapter it identifies the *day* (Hull, footnote 4).

---

## 2. Section 23.1 — Estimating Volatility

### 2.1 The Standard Estimator

With continuously compounded returns $u_i=\ln(S_i/S_{i-1})$, the unbiased estimate from the most recent $m$ observations is

$$\sigma_n^2=\frac{1}{m-1}\sum_{i=1}^{m}(u_{n-i}-\bar u)^2,\qquad \bar u=\frac1m\sum_{i=1}^m u_{n-i}\tag{23.1}$$

### 2.2 Three Simplifications

1. **Use percentage changes:** $$u_i=\frac{S_i-S_{i-1}}{S_{i-1}}\tag{23.2}$$
2. **Set $\bar u=0$.**
3. **Replace $m-1$ by $m$.** This moves from the unbiased estimator to the maximum likelihood estimator.

The result is

$$\boxed{\sigma_n^2=\frac1m\sum_{i=1}^m u_{n-i}^2}\tag{23.3}$$

**Why each one is harmless for daily data:**

- **Log vs. simple returns.** $\ln(1+u)=u-\tfrac12u^2+\cdots$. For $u=1\%$ the difference is about $0.005\%$.
- **Zero mean.** Exactly, $\frac1m\sum u^2=\frac1m\sum(u-\bar u)^2+\bar u^2$, so the error is $\bar u^2$. With a 10% annual drift, the daily mean is $0.10/252\approx0.04\%$. With 1% daily volatility, $\bar u^2/\sigma^2\approx0.0016$: a 0.16% relative error in variance.
- **The mean is also badly estimated.** Its standard error is $\sigma/\sqrt m$. For $m=100$ and $\sigma=1\%$ that is $0.10\%$, larger than the mean itself. Setting it to zero typically *reduces* noise.
- **$m$ vs. $m-1$.** The ratio is $(m-1)/m$, or 0.998 for $m=500$.

**[Hull data]** For the S&P 500 data in Table 23.1, equation (23.1) gives $0.00014904$ and equation (23.3) gives $0.00014908$.

> **When this breaks:** At monthly or longer horizons the mean grows like $T$ while the standard deviation grows like $\sqrt T$, so $\bar u=0$ is no longer innocuous.

### 2.3 Weighting Schemes

Equation (23.3) weights a return from yesterday and one from six months ago equally. To track the *current* level, weight recent data more:

$$\sigma_n^2=\sum_{i=1}^m\alpha_iu_{n-i}^2,\qquad \sum_{i=1}^m\alpha_i=1,\qquad \alpha_i<\alpha_j\ \text{when } i>j\tag{23.4}$$

**The ghost effect.** With equal weights, a crash raises volatility on the day it enters the window, and volatility falls abruptly $m$ days later when it *leaves*, although nothing happened in the market that day. Smoothly declining weights remove this artefact.

### 2.4 The ARCH($m$) Model

Now give some weight $\gamma$ to a long-run variance $V_L$ (Engle, 1982):

$$\sigma_n^2=\gamma V_L+\sum_{i=1}^m\alpha_iu_{n-i}^2,\qquad \gamma+\sum_{i=1}^m\alpha_i=1\tag{23.5}$$

With $\omega=\gamma V_L$:

$$\sigma_n^2=\omega+\sum_{i=1}^m\alpha_iu_{n-i}^2\tag{23.6}$$

**The name explained.** *AutoRegressive*: today's variance depends on past squared returns. *Conditional*: it is the variance given the past. *Heteroscedasticity*: the variance changes. ARCH often needs many lags; GARCH achieves the same effect with one extra parameter.

---

## 3. Section 23.2 — The EWMA Model

### 3.1 The Recursion

Take equation (23.4) with weights that decline by a constant factor: $\alpha_{i+1}=\lambda\alpha_i$, $0<\lambda<1$. The result is

$$\boxed{\sigma_n^2=\lambda\sigma_{n-1}^2+(1-\lambda)u_{n-1}^2}\tag{23.7}$$

**An equivalent error-correction form:**

$$\sigma_n^2=\sigma_{n-1}^2+(1-\lambda)\left(u_{n-1}^2-\sigma_{n-1}^2\right)$$

The new estimate is the old one plus a fraction $1-\lambda$ of the "surprise". Since $\mathbb E[u_{n-1}^2]=\sigma_{n-1}^2$, the estimate rises when the realized squared return exceeds expectations and falls otherwise.

### 3.2 Derivation of the Weights

Substitute for $\sigma_{n-1}^2$:

$$\sigma_n^2=(1-\lambda)\left(u_{n-1}^2+\lambda u_{n-2}^2\right)+\lambda^2\sigma_{n-2}^2$$

and again:

$$\sigma_n^2=(1-\lambda)\left(u_{n-1}^2+\lambda u_{n-2}^2+\lambda^2u_{n-3}^2\right)+\lambda^3\sigma_{n-3}^2$$

After $m$ substitutions:

$$\sigma_n^2=(1-\lambda)\sum_{i=1}^m\lambda^{i-1}u_{n-i}^2+\lambda^m\sigma_{n-m}^2$$

As $m\to\infty$ the last term vanishes, so **the weight on lag $i$ is $(1-\lambda)\lambda^{i-1}$**. The weights sum to one:

$$(1-\lambda)\sum_{i=1}^\infty\lambda^{i-1}=\frac{1-\lambda}{1-\lambda}=1$$

### 3.3 Example 23.1

$\lambda=0.90$, $\sigma_{n-1}=1\%$, and the market variable rises by 2% on day $n-1$:

$$\sigma_n^2=0.9(0.0001)+0.1(0.0004)=0.00013,\qquad \sigma_n=\sqrt{0.00013}=\mathbf{1.14\%}$$

The expected $u_{n-1}^2$ was $0.0001$ and the realized value was $0.0004$, so the estimate rises.

### 3.4 What $\lambda$ Means

| Quantity | Formula | $\lambda=0.94$ | $\lambda=0.97$ |
|---|---|---|---|
| Weight on yesterday | $1-\lambda$ | 6% | 3% |
| Half-life of a weight (days) | $\ln 0.5/\ln\lambda$ | 11.2 | 22.8 |
| Mean lag (days) | $1/(1-\lambda)$ | 16.7 | 33.3 |
| Equivalent equal-weight sample | $(1+\lambda)/(1-\lambda)$ | 32.3 | 65.7 |

The last row comes from matching the sum of squared weights, $\sum_i(1-\lambda)^2\lambda^{2(i-1)}=\frac{1-\lambda}{1+\lambda}$, to $1/m$.

**The bias–noise trade-off.** If true volatility were constant and returns normal, the relative standard error of the EWMA variance would be $\sqrt{2(1-\lambda)/(1+\lambda)}$. For $\lambda=0.94$ this is 25%, or about 12% in volatility terms. A low $\lambda$ reacts fast but is noisy; a high $\lambda$ is smooth but stale.

### 3.5 RiskMetrics and Practical Appeal

- J.P. Morgan's RiskMetrics (public from 1994) used $\boldsymbol{\lambda=0.94}$ for daily data. Across many variables this value gave variance forecasts closest to the realized variance over the subsequent 25 days (see Question 23.19).
- **Minimal storage:** only the current variance and the latest price are needed.
- **One parameter** is easy to apply consistently to a whole covariance matrix, which matters greatly in Section 23.7.

---

## 4. Section 23.3 — The GARCH(1,1) Model

### 4.1 Definition

Bollerslev (1986) adds the long-run variance:

$$\boxed{\sigma_n^2=\gamma V_L+\alpha u_{n-1}^2+\beta\sigma_{n-1}^2},\qquad \gamma+\alpha+\beta=1\tag{23.8}$$

With $\omega=\gamma V_L$:

$$\boxed{\sigma_n^2=\omega+\alpha u_{n-1}^2+\beta\sigma_{n-1}^2}\tag{23.9}$$

After estimating $\omega,\alpha,\beta$:

$$\gamma=1-\alpha-\beta,\qquad V_L=\frac{\omega}{1-\alpha-\beta}$$

The "(1,1)" means one lag of $u^2$ and one lag of the variance rate. GARCH($p,q$) uses $p$ lags of $u^2$ and $q$ lags of the variance.

### 4.2 Why $V_L=\omega/(1-\alpha-\beta)$, and Why $\alpha+\beta<1$

Take unconditional expectations of (23.9). In a stationary process $\mathbb E[\sigma_n^2]=\mathbb E[\sigma_{n-1}^2]=\mathbb E[u_{n-1}^2]=V$:

$$V=\omega+(\alpha+\beta)V\ \Rightarrow\ V=\frac{\omega}{1-\alpha-\beta}$$

With $\omega>0$ this is positive and finite only if $\boldsymbol{\alpha+\beta<1}$. Otherwise $\gamma<0$ and the process is "mean fleeing". The usual sufficient conditions for a positive variance are $\omega>0$, $\alpha\ge0$, $\beta\ge0$.

### 4.3 Example 23.2

$$\sigma_n^2=0.000002+0.13u_{n-1}^2+0.86\sigma_{n-1}^2$$

- $\gamma=1-0.13-0.86=0.01$
- $V_L=0.000002/0.01=0.0002$, so the long-run volatility is $\sqrt{0.0002}=1.4\%$ per day.

If $\sigma_{n-1}=1.6\%$ and the variable falls by 1% on day $n-1$:

$$\sigma_n^2=0.000002+0.13(0.0001)+0.86(0.000256)=0.00023516,\qquad\sigma_n=\mathbf{1.53\%}$$

The *sign* of the 1% move is irrelevant because only $u^2$ enters. Section 9.1 removes that restriction.

### 4.4 The Weights

Repeated substitution gives

$$\sigma_n^2=\omega\left(1+\beta+\beta^2+\cdots\right)+\alpha\sum_{i=1}^\infty\beta^{i-1}u_{n-i}^2=\frac{\omega}{1-\beta}+\alpha\sum_{i=1}^\infty\beta^{i-1}u_{n-i}^2$$

The weight on $u_{n-i}^2$ is $\alpha\beta^{i-1}$. So:

- $\beta$ is the **decay rate** of the weights, playing the role of $\lambda$.
- GARCH(1,1) is an ARCH($\infty$) with only three parameters.
- The total weight on past data is $\alpha/(1-\beta)$. The remainder, $(1-\alpha-\beta)/(1-\beta)$, goes to $V_L$.

> **Do not confuse two decay rates.** $\beta$ governs how fast *old observations* lose influence on today's estimate. $\alpha+\beta$ governs how fast *forecasts* revert to $V_L$.

### 4.5 EWMA as a Special Case (IGARCH)

Set $\omega=0$ (that is, $\gamma=0$), $\alpha=1-\lambda$, $\beta=\lambda$. Then (23.9) becomes (23.7). Since $\alpha+\beta=1$, EWMA is an **integrated** GARCH (IGARCH) model with no intercept. The variance has a unit root: shocks to its forecast never decay, and no finite long-run variance exists.

**A subtlety (Nelson, 1990).** Write $u_{n-1}=\sigma_{n-1}z_{n-1}$, so that $\sigma_n^2=\sigma_{n-1}^2(\lambda+(1-\lambda)z_{n-1}^2)$. By Jensen's inequality $\mathbb E[\ln(\lambda+(1-\lambda)z^2)]<\ln 1=0$; for $\lambda=0.94$ simulation gives $-0.0032$. If EWMA were literally the data-generating process, variance would drift to zero almost surely. EWMA is therefore best viewed as a **filter** for estimating volatility, not as a description of how volatility evolves.

### 4.6 Mean Reversion

GARCH(1,1) is equivalent to

$$dV=a(V_L-V)\,dt+\xi V\,dz,\qquad a=1-\alpha-\beta,\quad \xi=\alpha\sqrt2$$

with time in days (derived in Question 23.14). The drift is negative when $V>V_L$ and positive when $V<V_L$. The volatility of variance is governed by $\alpha$, the reaction to news.

---

## 5. Section 23.4 — Choosing Between the Models

| Feature | EWMA | GARCH(1,1) |
|---|---|---|
| Free parameters | 1 ($\lambda$) | 3 ($\omega,\alpha,\beta$); 2 with variance targeting |
| Mean reversion | No | Yes, at rate $1-\alpha-\beta$ |
| Forecast variance at horizon $t$ | Flat: $\sigma_n^2$ | $V_L+(\alpha+\beta)^t(\sigma_n^2-V_L)$ |
| Volatility term structure | Flat | Slopes toward $\sqrt{V_L}$ |
| Estimation risk | Low | Higher; needs long samples |
| Large covariance matrices | Simple; PSD with a common $\lambda$ | Needs special structure (Section 9.2) |

**Hull's guidance:**

1. Variance rates do tend to be mean reverting in practice, so GARCH(1,1) is **theoretically more appealing**.
2. If the best-fit $\omega$ is zero, GARCH reduces to EWMA.
3. If the best-fit $\omega$ is **negative**, GARCH is not stable and it makes sense to **switch to EWMA**.

**Practitioner rule.** For a one-day VaR the two are often close, and EWMA's robustness is valuable. For pricing or hedging an option lasting months, the lack of mean reversion in EWMA is a real defect.

**How strong is the evidence?** It depends on the asset. In Hull's S&P 500 data GARCH beats EWMA decisively (objective 10,837.42 vs. 10,692.62). In his euro/USD data the gain is tiny (11,811.20 vs. 11,806.48, Question 23.20), because fitted persistence is 0.998 and mean reversion is hardly detectable.

---

## 6. Section 23.5 — Maximum Likelihood Methods

### 6.1 The Idea

Choose the parameters that maximize the chance of the observed data occurring.

**Warm-up.** Of 10 randomly chosen stocks, one declines. The likelihood is $p(1-p)^9$. Taking logs and differentiating:

$$\frac1p-\frac9{1-p}=0\ \Rightarrow\ p=\mathbf{0.1}$$

### 6.2 Estimating a Constant Variance

Suppose $u_i\sim N(0,v)$ independently. The likelihood is

$$\prod_{i=1}^m\frac{1}{\sqrt{2\pi v}}\exp\left(\frac{-u_i^2}{2v}\right)\tag{23.10}$$

Its logarithm is

$$\ell(v)=-\frac m2\ln(2\pi)+\frac12\sum_{i=1}^m\left[-\ln v-\frac{u_i^2}{v}\right]$$

The first term and the factor $\tfrac12$ do not affect the maximizer, so maximize

$$\sum_{i=1}^m\left[-\ln v-\frac{u_i^2}{v}\right]=-m\ln v-\frac1v\sum_{i=1}^mu_i^2\tag{23.11}$$

First-order condition:

$$-\frac mv+\frac{1}{v^2}\sum u_i^2=0\ \Rightarrow\ \boxed{\hat v=\frac1m\sum_{i=1}^mu_i^2}$$

The second derivative at $\hat v$ is $\frac{m}{\hat v^2}-\frac{2m\hat v}{\hat v^3}=-\frac{m}{\hat v^2}<0$, so this is a maximum. This confirms that dividing by $m$ is the MLE when the mean is zero.

### 6.3 Estimating EWMA or GARCH(1,1)

Let $v_i=\sigma_i^2$ be the variance estimated for day $i$. The joint density factors into conditional densities, $f(u_1,\dots,u_m)=\prod_i f(u_i\mid u_{i-1},u_{i-2},\dots)$, and each is assumed to be $N(0,v_i)$. The same algebra gives

$$\boxed{L=\sum_{i=1}^m\left[-\ln(v_i)-\frac{u_i^2}{v_i}\right]}\tag{23.12}$$

**Reading the objective.** $-\ln v_i$ rewards low variance forecasts; $-u_i^2/v_i$ penalizes forecasts that are too low for the return that occurred. Each term is maximized at $v_i=u_i^2$, but the model can only choose three numbers, not a separate $v_i$ each day.

There is no closed-form solution because $v_i$ depends recursively on the parameters. An iterative search is needed.

> **Scaling for tests.** The true log-likelihood is $\ell=\frac12L-\frac m2\ln2\pi$. The usual likelihood-ratio statistic $2(\ell_1-\ell_0)$ therefore equals the plain difference $L_1-L_0$ in Hull's objective.

### 6.4 Table 23.1: The S&P 500 Example

Data: July 10, 2015 to July 9, 2020 (1,259 index levels, 1,258 returns, 1,257 likelihood terms).

| Day $i$ | $S_i$ | $u_i$ | $v_i=\sigma_i^2$ | $-\ln v_i-u_i^2/v_i$ |
|---|---|---|---|---|
| 1 | 2076.62 | | | |
| 2 | 2099.60 | 0.011066 | | |
| 3 | 2108.95 | 0.004453 | 0.00012246 | 8.8458 |
| 4 | 2107.40 | −0.000735 | 0.00009997 | 9.2053 |
| 5 | 2124.29 | 0.008015 | 0.00007884 | 8.6333 |
| 6 | 2126.64 | 0.001106 | 0.00007729 | 9.4521 |
| ⋮ | ⋮ | ⋮ | ⋮ | ⋮ |
| 1259 | 3152.05 | −0.005644 | 0.00014276 | 8.6313 |

**Mechanics:**

- Start with $v_3=u_2^2=0.011066^2=0.00012246$.
- Day 3 term: $-\ln(0.00012246)-0.004453^2/0.00012246=9.0077-0.1619=8.8458$ ✓
- Day 4 variance: $0.0000039818+0.223793(0.004453^2)+0.747577(0.00012246)=0.00009997$ ✓

**Results [Hull data], recomputed with an independent optimizer:**

| Model | $\omega$ | $\alpha$ | $\beta$ | Objective $L$ |
|---|---|---|---|---|
| GARCH(1,1) | 0.0000039818 | 0.223793 | 0.747577 | **10,837.4227** |
| Variance targeting | $V_L(1-\alpha-\beta)$ | 0.22636 | 0.74704 | 10,837.4047 |
| EWMA ($\lambda=0.9182$) | 0 | 0.0818 | 0.9182 | 10,692.6213 |

$$V_L=\frac{0.0000039818}{1-0.223793-0.747577}=\frac{0.0000039818}{0.02863}=0.0001391$$

so the long-run volatility is $1.179\%$ per day, or $18.7\%$ per annum. The filtered volatility was usually below 2% per day but peaked near 8% in March 2020 (8.15% in the recomputation).

### 6.5 Variance Targeting

Engle and Mezrich (1996): fix $V_L$ at the sample variance $\bar v$ and set

$$\omega=\bar v(1-\alpha-\beta)$$

- The search falls from **three parameters to two**.
- It removes the awkward direction of the optimization. $\omega$ is tiny, and it trades off against $\alpha+\beta$ along a nearly flat ridge.
- It guarantees that long-horizon forecasts converge to a sensible number.

In the example $\bar v=0.0001490$ (1.2208% per day). The objective falls by only $10{,}837.4227-10{,}837.4047=0.018$, a negligible loss.

**Cost:** if the sample is unrepresentative (say, it contains one crisis), the sample variance is a poor estimate of $V_L$. Hull notes that another value believed to be reasonable can be used instead.

### 6.6 Practical Optimization

- **Scale the parameters.** Solver works best when the search variables have similar magnitudes. Hull suggests searching over $\omega\times10^5$, $10\alpha$ and $\beta$.
- **Try several starting values.** Solver occasionally stops at a local maximum.
- **Check the seed.** Hull starts with $v=u^2$ from the first return. If that return is close to zero, the first few $u_i^2/v_i$ become enormous and can distort the entire fit. In the simulated test under Question 23.20, a first return of $-0.05\%$ produced a second-day ratio of about 292. Seeding with the average $u^2$ is safer.

### 6.7 How Good Is the Model?

If volatility clusters, $u_i^2$ is autocorrelated. If the model has captured the clustering, the standardized series $u_i^2/\sigma_i^2$ should **not** be autocorrelated. Table 23.2:

| Lag | $u_i^2$ | $u_i^2/\sigma_i^2$ | | Lag | $u_i^2$ | $u_i^2/\sigma_i^2$ |
|---|---|---|---|---|---|---|
| 1 | 0.537 | 0.022 | | 9 | 0.295 | 0.000 |
| 2 | 0.556 | −0.014 | | 10 | 0.259 | 0.064 |
| 3 | 0.352 | −0.001 | | 11 | 0.233 | −0.012 |
| 4 | 0.351 | 0.046 | | 12 | 0.168 | −0.024 |
| 5 | 0.334 | −0.025 | | 13 | 0.169 | −0.009 |
| 6 | 0.413 | −0.005 | | 14 | 0.168 | 0.010 |
| 7 | 0.326 | −0.035 | | 15 | 0.200 | −0.005 |
| 8 | 0.353 | −0.023 | | | | |

**The Ljung–Box statistic:**

$$Q=m\sum_{k=1}^Kw_k\eta_k^2,\qquad w_k=\frac{m+2}{m-k}$$

where $\eta_k$ is the lag-$k$ autocorrelation. Under zero autocorrelation $Q$ is approximately $\chi^2_K$. For $K=15$ the 95% critical value is $24.996\approx25$.

| Series | Hull's $Q$ | Conclusion |
|---|---|---|
| $u_i^2$ | about 2,170 | Autocorrelation overwhelmingly present |
| $u_i^2/\sigma_i^2$ | 13.2 | Below 25: zero autocorrelation is not rejected ($p\approx0.59$) |

> **A small discrepancy in the book's figures.** Applying Hull's formula with $m=1{,}257$ to the full-precision autocorrelations in his spreadsheet gives **2,136** and **13.0**, not 2,170 and 13.2. The weighted sum of squared autocorrelations in his sheet is 1.69957, and $2{,}170.35/1.69957=1{,}277$, so the multiplier appears to be 1,277 instead of 1,257. The conclusions are unaffected.

**What the test does not check.** Passing means the *dynamics of variance* are captured. It says nothing about normality. **[Hull data]** The standardized S&P 500 returns still have kurtosis of about 6.5 (raw returns: about 22.8), so conditional normality fails. The Gaussian estimates remain usable as *quasi*-maximum likelihood estimates, but standard errors should be robust and tail measures should not rely on the normal distribution.

---

## 7. Section 23.6 — Forecasting Future Volatility

### 7.1 Derivation of the Forecast

Substitute $\omega=(1-\alpha-\beta)V_L$ into (23.9) and subtract $V_L$:

$$\sigma_n^2-V_L=\alpha(u_{n-1}^2-V_L)+\beta(\sigma_{n-1}^2-V_L)$$

On future day $n+t$:

$$\sigma_{n+t}^2-V_L=\alpha(u_{n+t-1}^2-V_L)+\beta(\sigma_{n+t-1}^2-V_L)$$

By iterated expectations, $\mathbb E[u_{n+t-1}^2]=\mathbb E[\sigma_{n+t-1}^2]$. Therefore

$$\mathbb E[\sigma_{n+t}^2-V_L]=(\alpha+\beta)\,\mathbb E[\sigma_{n+t-1}^2-V_L]$$

Applying this $t$ times:

$$\boxed{\mathbb E[\sigma_{n+t}^2]=V_L+(\alpha+\beta)^t(\sigma_n^2-V_L)}\tag{23.13}$$

- $\alpha+\beta<1$: the forecast converges to $V_L$ (Figure 23.3: from above in panel (a), from below in panel (b)).
- $\alpha+\beta=1$ (EWMA): the forecast is flat at $\sigma_n^2$.
- $\alpha+\beta>1$: mean fleeing.
- **Half-life** of a variance shock: $\ln0.5/\ln(\alpha+\beta)$. For the S&P 500 fit, $\ln0.5/\ln0.97137=23.9$ days.

### 7.2 Hull's S&P 500 Forecasts

$\alpha+\beta=0.9714$, $V_L=0.0001391$, current variance rate $0.0003$ (1.732% per day):

$$\text{10 days: }0.0001391+0.9714^{10}(0.0003-0.0001391)=0.0002594\ \Rightarrow\ 1.61\%$$

$$\text{100 days: }0.0001391+0.9714^{100}(0.0003-0.0001391)=0.0001479\ \Rightarrow\ 1.22\%$$

A simulation of one million GARCH paths gave a 10-day mean variance of $0.00025943$, against $0.00025943$ from the unrounded formula.

> **Convexity warning.** The formula forecasts *variance*. By Jensen's inequality $\mathbb E[\sigma]\le\sqrt{\mathbb E[\sigma^2]}$, so 1.61% is the square root of expected variance, slightly above expected volatility.

### 7.3 Volatility Term Structure

Define $V(t)=\mathbb E[\sigma_{n+t}^2]$ and

$$a=\ln\frac1{\alpha+\beta}$$

so that $V(t)=V_L+e^{-at}[V(0)-V_L]$. The average variance rate to time $T$ is

$$\frac1T\int_0^TV(t)\,dt=V_L+\frac{1-e^{-aT}}{aT}\left[V(0)-V_L\right]$$

using $\int_0^Te^{-at}dt=(1-e^{-aT})/a$. Annualizing with 252 days:

$$\boxed{\sigma(T)^2=252\left(V_L+\frac{1-e^{-aT}}{aT}\left[V(0)-V_L\right]\right)}\tag{23.14}$$

**Why the average?** If volatility is a deterministic function of time, Black–Scholes–Merton applies with the average variance rate. If volatility is stochastic but uncorrelated with the asset, the price is BSM averaged over the distribution of realized variance (Hull–White, 1987). Using the expected average variance is then a good approximation for near-the-money options.

**Two meanings of $a$.** Here $a=\ln[1/(\alpha+\beta)]=0.02905$; in the diffusion of Section 4.6, $a=1-\alpha-\beta=0.02863$. They agree to first order.

**Table 23.3** for the S&P 500 ($a=0.02905$, $V_L=0.0001391$, $V(0)=0.0003$), adding the exact discrete-sum version, which replaces the decay factor with $\frac{1-(\alpha+\beta)^T}{T(1-\alpha-\beta)}$:

| Option life $T$ (days) | 10 | 30 | 50 | 100 | 500 |
|---|---|---|---|---|---|
| Decay factor $G(T)=\frac{1-e^{-aT}}{aT}$ | 0.868 | 0.667 | 0.527 | 0.325 | 0.069 |
| $\sigma(T)$ from (23.14), % p.a. | 26.5 | 24.9 | 23.8 | 22.0 | 19.5 |
| $\sigma(T)$ from discrete sum, % p.a. | 26.6 | 25.0 | 23.8 | 22.0 | 19.5 |

- Current volatility **above** long-run → **downward-sloping** term structure.
- Current volatility **below** long-run → **upward-sloping** term structure.

The GARCH term structure is usually not equal to the implied one (GARCH describes real-world dynamics; implied volatility includes a risk premium). It is often used to predict how the implied term structure will *respond* to a volatility change.

### 7.4 Impact of Volatility Changes

Write $G(T)=\frac{1-e^{-aT}}{aT}$ and note that $\sigma(0)^2=252V(0)$. Equation (23.14) becomes

$$\sigma(T)^2=252V_L\left[1-G(T)\right]+G(T)\,\sigma(0)^2$$

Differentiate with respect to $\sigma(0)$: $2\sigma(T)\,d\sigma(T)=2G(T)\sigma(0)\,d\sigma(0)$, so

$$\boxed{\Delta\sigma(T)\approx\frac{1-e^{-aT}}{aT}\,\frac{\sigma(0)}{\sigma(T)}\,\Delta\sigma(0)}\tag{23.15}$$

**Extension: sensitivity to the long-run level.** With $\sigma_L=\sqrt{252V_L}$, the same step gives

$$\Delta\sigma(T)\approx\left[1-G(T)\right]\frac{\sigma_L}{\sigma(T)}\,\Delta\sigma_L$$

Short options are exposed to *today's* volatility; long options are exposed to the *long-run level*.

**Table 23.4**, extended. $\sigma(0)=\sqrt{252}\sqrt{0.0003}=27.50\%$, $\Delta\sigma(0)=1\%$:

| Option life (days) | 10 | 30 | 50 | 100 | 500 |
|---|---|---|---|---|---|
| $\Delta\sigma(T)$ from (23.15), % | 0.90 | 0.74 | 0.61 | 0.41 | 0.10 |
| Exact repricing of (23.14), % | 0.90 | 0.74 | 0.61 | 0.41 | 0.10 |
| Per 1% change in $\sigma_L$, % | 0.09 | 0.25 | 0.37 | 0.58 | 0.90 |

**Desk use.** A traditional vega assumes a parallel 1% shift in all implied volatilities. Using this table, the bank shifts 10-day volatility by 0.90%, 30-day by 0.74%, 50-day by 0.61%, and so on. The book's exposure to a volatility shock is then $\sum_j\text{Vega}_j\,\Delta\sigma(T_j)$. A calendar position that is flat in parallel vega can still have substantial exposure to a realistic, front-loaded shock.

---

## 8. Section 23.7 — Correlations

### 8.1 Definitions

$$\rho=\frac{\text{cov}(X,Y)}{\sigma_X\sigma_Y},\qquad\text{cov}(X,Y)=\mathbb E[(X-\mu_X)(Y-\mu_Y)]$$

**Model covariances, not correlations.** Covariances are the fundamental variables, just as variance rates (not volatilities) were earlier. They average linearly; correlations do not.

With $x_i$ and $y_i$ the daily percentage changes, zero means, and equal weights:

$$\text{cov}_n=\frac1m\sum_{i=1}^mx_{n-i}y_{n-i}\tag{23.16}$$

### 8.2 Updating Schemes

**EWMA:**
$$\text{cov}_n=\lambda\,\text{cov}_{n-1}+(1-\lambda)x_{n-1}y_{n-1}$$

**GARCH(1,1):**
$$\text{cov}_n=\omega+\alpha x_{n-1}y_{n-1}+\beta\,\text{cov}_{n-1},\qquad\text{long-run covariance}=\frac{\omega}{1-\alpha-\beta}$$

Forecasts of the form (23.13)–(23.14) apply to covariances too. Unlike in the variance equation, $\omega$ in a covariance equation may legitimately be negative.

### 8.3 Example 23.3

$\lambda=0.95$, $\rho_{n-1}=0.6$, $\sigma_x=1\%$, $\sigma_y=2\%$; returns on day $n-1$ are $x=0.5\%$ and $y=2.5\%$.

$$\text{cov}_{n-1}=0.6(0.01)(0.02)=0.00012$$

$$\sigma_{x,n}^2=0.95(0.01^2)+0.05(0.005^2)=0.00009625\ \Rightarrow\ \sigma_{x,n}=0.981\%$$

$$\sigma_{y,n}^2=0.95(0.02^2)+0.05(0.025^2)=0.00041125\ \Rightarrow\ \sigma_{y,n}=2.028\%$$

$$\text{cov}_n=0.95(0.00012)+0.05(0.005)(0.025)=0.00012025$$

$$\rho_n=\frac{0.00012025}{0.00981\times0.02028}=\mathbf{0.6044}$$

The volatility of $X$ fell (a small move), that of $Y$ rose (a large move), and the correlation rose slightly because both moved in the same direction.

### 8.4 The Consistency (PSD) Condition

A variance–covariance matrix $\Sigma$ is internally consistent only if

$$\boxed{\mathbf w^\top\Sigma\,\mathbf w\ge0\quad\text{for all }\mathbf w}\tag{23.17}$$

that is, $\Sigma$ is **positive-semidefinite (PSD)**. The reason: $\mathbf w^\top\Sigma\mathbf w$ is the variance of $w_1x_1+\cdots+w_Nx_N$, and no portfolio can have negative variance.

**Hull's counterexample:**

$$\Sigma=\begin{pmatrix}1&0&0.9\\0&1&0.9\\0.9&0.9&1\end{pmatrix}$$

With $\mathbf w=(1,1,-1)^\top$:

$$\mathbf w^\top\Sigma\mathbf w=3+2(0)-2(0.9)-2(0.9)=\mathbf{-0.6}<0$$

The eigenvalues are $1-0.9\sqrt2=-0.273$, $1$ and $2.273$: one is negative. If variables 1 and 2 are both highly correlated with 3, they cannot be uncorrelated with each other.

**The $3\times3$ test (footnote 17):**

$$\rho_{12}^2+\rho_{13}^2+\rho_{23}^2-2\rho_{12}\rho_{13}\rho_{23}\le1$$

Here the left side is $0+0.81+0.81-0=1.62>1$, so the test fails. The condition is simply $\det(\Sigma)\ge0$ for a correlation matrix.

### 8.5 Why Consistent Calculation Guarantees PSD

**EWMA with a common $\lambda$.** In matrix form:

$$\Sigma_n=\lambda\Sigma_{n-1}+(1-\lambda)\mathbf u_{n-1}\mathbf u_{n-1}^\top$$

For any $\mathbf w$,

$$\mathbf w^\top\Sigma_n\mathbf w=\lambda\,\mathbf w^\top\Sigma_{n-1}\mathbf w+(1-\lambda)(\mathbf w^\top\mathbf u_{n-1})^2\ge0$$

so if $\Sigma_{n-1}$ is PSD, so is $\Sigma_n$.

**Different parameters for each pair.** Write the general element-by-element GARCH update using the Hadamard product $\circ$:

$$\Sigma_n=\Omega+A\circ(\mathbf u_{n-1}\mathbf u_{n-1}^\top)+B\circ\Sigma_{n-1}$$

By the **Schur product theorem**, $\Sigma_n$ is PSD if $\Omega$, $A$ and $B$ are themselves PSD matrices. A common $\alpha$ and $\beta$ satisfies this for $A$ and $B$, because $A=\alpha\mathbf 1\mathbf 1^\top$. Separately estimated pairwise parameters carry no such guarantee.

**A numerical failure.** Start with three variables of unit variance and all correlations equal to 0.9. A standardized shock $\mathbf u=(2.5,-2.5,2.5)^\top$ arrives.

| Update rule | $\rho_{12}$ | $\rho_{13}$ | $\rho_{23}$ | Smallest eigenvalue |
|---|---|---|---|---|
| $\lambda=0.94$ everywhere | 0.358 | 0.929 | 0.358 | **+0.071** (valid) |
| $\lambda=0.94$, except $\lambda=0.70$ for $\text{cov}_{12}$ | −0.947 | 0.929 | 0.358 | **−0.517** (invalid) |

One mismatched decay parameter is enough to break the matrix.

**Consequences of a non-PSD matrix:** Cholesky decomposition fails in Monte Carlo, portfolio variance can come out negative (so VaR is undefined), and an optimizer will exploit the spurious "free" variance reduction.

**Practical rule:** compute every entry with the **same** window, weights and parameters. Section 9.2 covers methods that relax this safely.

---

## 9. Advanced Extensions

### 9.1 Asymmetric (Leverage) GARCH: GJR, TGARCH, EGARCH

**The empirical fact.** In (23.9) only $u_{n-1}^2$ matters, so $+3\%$ and $-3\%$ have the same effect. For equities, a negative return raises future volatility more than an equal positive one. Hull flags this in footnote 8. Two explanations were met in Chapter 20: the **leverage effect** (a falling equity value raises the debt/equity ratio) and **volatility feedback** (higher expected volatility raises required returns and lowers prices).

**GJR-GARCH** (Glosten, Jagannathan and Runkle, 1993):

$$\sigma_n^2=\omega+\left(\alpha+\gamma\,\mathbf 1_{\{u_{n-1}<0\}}\right)u_{n-1}^2+\beta\sigma_{n-1}^2$$

Here $\gamma$ is the asymmetry coefficient, not Hull's weight on $V_L$. With symmetric innovations half the shocks are negative, so persistence is $\alpha+\beta+\tfrac12\gamma$ and

$$V_L=\frac{\omega}{1-\alpha-\beta-\gamma/2}$$

**TGARCH** (Zakoian, 1994) applies the same threshold idea to volatility rather than variance:

$$\sigma_n=\omega+\alpha^+u_{n-1}^+ +\alpha^-u_{n-1}^-+\beta\sigma_{n-1},\qquad u^+=\max(u,0),\ u^-=\max(-u,0)$$

**EGARCH** (Nelson, 1991) models the logarithm. With $z_{n-1}=u_{n-1}/\sigma_{n-1}$:

$$\ln\sigma_n^2=\omega+\beta\ln\sigma_{n-1}^2+\alpha\left(|z_{n-1}|-\mathbb E|z|\right)+\theta z_{n-1}$$

The variance is positive for any parameter values, and $\theta<0$ gives the leverage effect. For normal $z$, $\mathbb E|z|=\sqrt{2/\pi}$. The drawback is that multi-step variance forecasts are less convenient than (23.13).

**[Hull data] Fit to the Table 23.1 returns:**

| Model | $\omega$ | $\alpha$ | $\gamma$ | $\beta$ | Persistence | $L$ |
|---|---|---|---|---|---|---|
| GARCH(1,1) | $3.98\times10^{-6}$ | 0.2238 | — | 0.7476 | 0.9714 | 10,837.42 |
| GJR-GARCH | $4.04\times10^{-6}$ | 0.0839 | 0.3493 | 0.7363 | 0.9949 | 10,896.10 |

The likelihood-ratio statistic is $10{,}896.10-10{,}837.42=58.7$ for one extra parameter, against a 95% $\chi^2_1$ value of 3.84. Down days carry a coefficient of $0.0839+0.3493=0.433$; up days only $0.084$.

**News impact.** Holding $\sigma_{n-1}^2$ at the fitted GJR long-run level (2.83% per day, inflated by the 2020 crisis and persistence near 1):

- $u_{n-1}=-3\%\Rightarrow\sigma_n=3.13\%$
- $u_{n-1}=+3\%\Rightarrow\sigma_n=2.58\%$

**Connection to the Chapter 20 skew.** Negative correlation between returns and subsequent variance makes the multi-day return distribution *negatively skewed*: falling markets become more volatile and fall further, rising markets calm down. The left tail is heavier and the right tail thinner than lognormal, which is exactly the downward-sloping equity skew. A symmetric GARCH model generates a *smile* (fat tails on both sides), which better resembles foreign currency options.

### 9.2 Large Covariance Matrices: DCC-GARCH and Shrinkage

**The problem.** $N$ assets have $N(N+1)/2$ distinct entries: 5,050 for $N=100$. Estimating each separately is noisy and, from Section 8.5, may not give a PSD matrix.

**DCC (Engle, 2002).** Decompose

$$\Sigma_n=D_nR_nD_n,\qquad D_n=\text{diag}(\sigma_{1,n},\dots,\sigma_{N,n})$$

**Stage 1.** Fit a univariate GARCH to each asset and form $z_{i,n}=u_{i,n}/\sigma_{i,n}$. Each asset keeps its own parameters.

**Stage 2.** Update a pseudo-correlation matrix with *common scalars* $a,b$:

$$Q_n=(1-a-b)\bar Q+a\,\mathbf z_{n-1}\mathbf z_{n-1}^\top+bQ_{n-1}$$

and rescale it to have a unit diagonal:

$$R_n=\text{diag}(Q_n)^{-1/2}\,Q_n\,\text{diag}(Q_n)^{-1/2}$$

**Why it is always valid.** With $a,b\ge0$, $a+b<1$ and $\bar Q$ positive definite, $Q_n$ is a positive combination of a positive definite matrix and PSD matrices, so it is positive definite. For any $\mathbf w\ne0$, $\mathbf w^\top\Sigma_n\mathbf w=(D_n\mathbf w)^\top R_n(D_n\mathbf w)>0$. Rescaling by diagonal matrices cannot change this.

**[Hull data] Four-index example.** The stage-2 fit gives $a=0.047$, $b=0.908$. The correlation objective rises from 329.3 (constant correlation) to 387.5. The one-step-ahead correlation matrix has a smallest eigenvalue of $0.424$, and the implied one-day 99% VaR is \$228,000. Compare this with the EWMA figures in Questions 23.15 and 23.16: the model choice matters.

**Shrinkage (Ledoit and Wolf, 2004).** If $N$ is large relative to the sample length $T$, the sample matrix $S$ has distorted eigenvalues: the largest are too large, the smallest too small, and if $N>T$ some are exactly zero. Shrink toward a well-behaved target $F$:

$$\hat\Sigma=(1-\delta)S+\delta F,\qquad0\le\delta\le1$$

With $F=\bar\mu I$ ($\bar\mu$ = average variance), every eigenvalue $\ell_j$ becomes $(1-\delta)\ell_j+\delta\bar\mu$, which is strictly positive when $\delta>0$. The optimal $\delta$ minimizes expected squared error and has a closed-form estimate.

*Verification by simulation:* $N=60$ assets, $T=40$ days, true correlation 0.3.

| | Sample $S$ | Shrunk ($\delta=0.20$) |
|---|---|---|
| Rank | 40 of 60 (singular) | 60 |
| Smallest / largest eigenvalue | 0 / 21.1 | 0.200 / 17.1 |
| Frobenius error vs. truth | 8.72 | 7.24 |

**In practice the two are combined:** univariate GARCH volatilities, a shrunk $\bar Q$, and DCC dynamics. Factor models ($\Sigma=B\Sigma_fB^\top+D$ with $D$ diagonal and positive) are the other common route to a guaranteed positive definite matrix.

### 9.3 Realized Volatility, Bipower Variation and Microstructure Noise

GARCH uses one return per day. A squared daily return is an unbiased but extremely noisy measure: for normal returns, the standard deviation of $u^2$ is $\sqrt2\,\sigma^2$, or 141% of what it estimates. Intraday data does far better.

**Realized variance.** With $n$ intraday returns $r_j$ in a day:

$$RV=\sum_{j=1}^nr_j^2\ \xrightarrow{n\to\infty}\ \underbrace{\int_0^1\sigma_s^2\,ds}_{\text{integrated variance}}+\underbrace{\sum_jJ_j^2}_{\text{jumps}}$$

With no jumps and constant volatility, the relative standard error is $\sqrt{2/n}$. For 78 five-minute returns (a 6.5-hour session) it is **16%**, not 141%.

**Bipower variation** (Barndorff-Nielsen and Shephard, 2004):

$$BV=\frac\pi2\,\frac{n}{n-1}\sum_{j=2}^n|r_j||r_{j-1}|\ \to\ \int_0^1\sigma_s^2\,ds$$

*Why it is robust to jumps:* a jump appears in one return and is multiplied by a neighbour of size $O(n^{-1/2})$, so its effect vanishes. The factor $\pi/2$ arises because $\mathbb E|z|=\sqrt{2/\pi}$, giving $\mathbb E[|z_1||z_2|]=2/\pi$. The jump component is therefore

$$\widehat{JV}=\max(RV-BV,\,0)$$

*Simulation* (40,000 days, daily volatility 1%, $n=78$, one 1.5% jump with $J^2=2.25\times10^{-4}$):

| | True diffusive variance | Mean $RV$ | Mean $BV$ |
|---|---|---|---|
| No jump | $1.00\times10^{-4}$ | $1.00\times10^{-4}$ | $1.00\times10^{-4}$ |
| One jump | $1.00\times10^{-4}$ | $3.25\times10^{-4}$ | $1.40\times10^{-4}$ |

$BV$ removes most of the jump, but not all of it at a finite sampling frequency.

**Microstructure noise.** Observed log prices equal true prices plus noise (bid–ask bounce, discreteness) with standard deviation $\eta$. Each return contains two noise terms, so

$$\mathbb E[RV]=\int\sigma_s^2\,ds+2n\eta^2$$

The bias **grows** with sampling frequency. With 1% true volatility and $\eta=0.03\%$:

| Interval | $n$ | Apparent daily volatility |
|---|---|---|
| 30 min | 13 | 1.01% |
| 5 min | 78 | 1.07% |
| 1 min | 390 | 1.30% |
| 1 sec | 23,400 | 6.57% |

Plotting $RV$ against frequency is a **volatility signature plot**. Five minutes is a popular compromise between noise bias and sampling error. Realized kernels, pre-averaging and two-scale estimators use all the data while correcting the bias.

**Link to this chapter.** Replacing $u_{n-1}^2$ in (23.9) with $RV_{n-1}$ gives the GARCH-X and realized-GARCH families. The HAR-RV model instead regresses $RV$ on its own daily, weekly and monthly averages. In both cases overnight returns must be handled separately.

### 9.4 The Continuous-Time Limit (Nelson, 1990)

**One step.** From Question 23.14, with $z_{n-1}\sim N(0,1)$:

$$\sigma_n^2-\sigma_{n-1}^2=(1-\alpha-\beta)(V_L-\sigma_{n-1}^2)+\alpha\sigma_{n-1}^2(z_{n-1}^2-1)$$

**Refining the step.** For step length $h$, let the parameters scale as

$$1-\alpha_h-\beta_h=\theta h,\qquad\alpha_h=\xi\sqrt{h/2},\qquad\omega_h=\theta V_Lh$$

As $h\to0$ the process converges to the bivariate diffusion

$$\frac{dS}{S}=\mu\,dt+\sqrt V\,dz_1,\qquad dV=\theta(V_L-V)\,dt+\xi V\,dz_2$$

with $\text{corr}(dz_1,dz_2)=0$. The zero correlation follows because $\text{cov}(z,z^2-1)=\mathbb E[z^3]=0$ for a normal (indeed any symmetric) variable. An asymmetric GARCH gives a nonzero correlation, hence skew.

Notice that $\alpha_h+\beta_h=1-\theta h\to1$. **Persistence near 1 in daily data is what a mean-reverting diffusion looks like when sampled frequently.** It is not by itself evidence of a unit root.

**This limit is not the Heston model:**

| Model | Variance diffusion term | Notes |
|---|---|---|
| GARCH diffusion | $\xi V\,dz_2$ | Limit of GARCH(1,1); no closed-form option price in general |
| Heston (1993) | $\xi\sqrt V\,dz_2$ | Semi-closed-form prices via the characteristic function |
| Heston–Nandi GARCH (2000) | $\xi\sqrt V\,dz_2$ in the limit | A discrete GARCH designed to converge to Heston |

**A consistency check on fat tails.** For the GARCH diffusion, the stationary second moment follows from Itô's lemma applied to $V^2$. Setting $\frac{d}{dt}\mathbb E[V^2]=2\theta V_L^2-(2\theta-\xi^2)\mathbb E[V^2]=0$:

$$\frac{\mathbb E[V^2]}{V_L^2}=\frac{2\theta}{2\theta-\xi^2}$$

which is finite only if $\xi^2<2\theta$. Substituting $\xi^2=2\alpha^2$ and $\theta=1-\alpha-\beta$ gives $\alpha^2<1-\alpha-\beta$: the near-unit-persistence version of the discrete condition in Section 9.5.

**What persistence means for option prices:**

- **Term structure.** The half-life $\ln0.5/\ln(\alpha+\beta)$ sets how fast at-the-money implied volatility decays to its long-run level.
- **Smile flattening.** With fast mean reversion, variance averages out over the option's life and long-dated smiles flatten quickly. As $\alpha+\beta\to1$ smiles persist to longer maturities, as observed in markets.
- **The $\mathbb P$/$\mathbb Q$ distinction.** GARCH is estimated under the real-world measure. Pricing needs risk-neutral dynamics. In Duan's (1995) GARCH option model with a unit risk premium $\lambda_r$, risk-neutral persistence rises from $\alpha+\beta$ to $\beta+\alpha(1+\lambda_r^2)$, so the risk-neutral long-run variance is higher than the historical one. This is one reason implied volatility typically exceeds realized volatility.

### 9.5 Kurtosis and Autocorrelation of GARCH(1,1)

**Claim.** With Gaussian innovations,

$$\boxed{\kappa=\frac{\mathbb E[u^4]}{(\mathbb E[u^2])^2}=3\,\frac{1-(\alpha+\beta)^2}{1-(\alpha+\beta)^2-2\alpha^2}>3}$$

provided $(\alpha+\beta)^2+2\alpha^2=3\alpha^2+2\alpha\beta+\beta^2<1$.

**Proof.** Let $u_n=\sigma_nz_n$ with $z_n\sim N(0,1)$ independent of $\sigma_n$, so $\mathbb E[z^2]=1$ and $\mathbb E[z^4]=3$. Write $p=\alpha+\beta$ and $M=\mathbb E[\sigma^4]$.

*Step 1.* $\mathbb E[u^4]=3M$, $\ \mathbb E[u^2]=V_L=\omega/(1-p)$.

*Step 2.* Square the recursion $\sigma_n^2=\omega+\sigma_{n-1}^2(\alpha z_{n-1}^2+\beta)$ and take expectations:

$$M=\omega^2+2\omega pV_L+M\,\mathbb E[(\alpha z^2+\beta)^2]$$

*Step 3.* $\mathbb E[(\alpha z^2+\beta)^2]=3\alpha^2+2\alpha\beta+\beta^2=p^2+2\alpha^2$.

*Step 4.* Substitute $\omega=V_L(1-p)$:

$$\omega^2+2\omega pV_L=V_L^2\left[(1-p)^2+2p(1-p)\right]=V_L^2(1-p)(1+p)=V_L^2(1-p^2)$$

*Step 5.* A finite positive solution requires $p^2+2\alpha^2<1$, and then

$$M=\frac{V_L^2(1-p^2)}{1-p^2-2\alpha^2}\ \Rightarrow\ \kappa=\frac{3M}{V_L^2}=\frac{3(1-p^2)}{1-p^2-2\alpha^2}\qquad\blacksquare$$

**Excess kurtosis:**

$$\kappa-3=\frac{6\alpha^2}{1-(\alpha+\beta)^2-2\alpha^2}$$

It is positive whenever $\alpha>0$, and zero when $\alpha=0$.

**Intuition.** $\kappa=3\,\mathbb E[\sigma^4]/(\mathbb E[\sigma^2])^2\ge3$ by Jensen's inequality. A mixture of normals with different variances always has fatter tails than a single normal. Fat tails come from *randomness of variance*, not from the innovations.

**Numerical illustrations:**

| $\alpha$ | $\beta$ | $3\alpha^2+2\alpha\beta+\beta^2$ | Kurtosis |
|---|---|---|---|
| 0.05 | 0.92 (Q23.10) | 0.9459 | 3.28 |
| 0.04 | 0.94 (Q23.17) | 0.9636 | 3.26 |
| 0.10 | 0.80 | 0.8300 | 3.35 (simulation: 3.35) |
| 0.06 | 0.92 (Q23.8) | 0.9676 | 3.67 |
| 0.09 | 0.90 | 0.9963 | 16.1 |
| 0.13 | 0.86 (Example 23.2) | **1.0139** | **infinite** |
| 0.2238 | 0.7476 (S&P 500) | **1.0437** | **infinite** |

> **Trap.** For the last two rows the formula returns a meaningless *negative* number. The variance is finite ($\alpha+\beta<1$) but the fourth moment is not. This also weakens the Ljung–Box test on raw $u_i^2$, whose usual theory assumes finite fourth moments of $u_i$ and more.

**Autocorrelation of $u^2$.** Define the variance surprise $\nu_n=u_n^2-\sigma_n^2$. Substituting $\sigma_n^2=u_n^2-\nu_n$ into (23.9):

$$u_n^2=\omega+(\alpha+\beta)u_{n-1}^2+\nu_n-\beta\nu_{n-1}$$

So **GARCH(1,1) is an ARMA(1,1) in squared returns**. When the fourth moment exists:

$$\rho_1=\frac{\alpha(1-\alpha\beta-\beta^2)}{1-2\alpha\beta-\beta^2},\qquad\rho_k=(\alpha+\beta)^{k-1}\rho_1$$

This explains the slowly declining positive autocorrelations in Table 23.2. If the model is right, $u_n^2/\sigma_n^2=z_n^2$ is i.i.d., which is exactly the hypothesis the Ljung–Box test examines.

**Degrees of freedom.** For squared standardized residuals from a fitted GARCH, the $\chi^2_K$ distribution is only approximate because parameters were estimated. The Li–Mak (1994) test makes the correction.

**When GARCH's own fat tails are not enough.** S&P 500 standardized returns have kurtosis of about 6.5, not 3. Common remedies are Student-$t$ innovations or **filtered historical simulation**: divide returns by GARCH volatility, resample the standardized returns, and rescale by today's volatility.

---

## 10. Complete Worked Solutions (23.1–23.20)

Problem statements are paraphrased. All results are Python-verified.

---

### Question 23.1
**Problem:** Explain the EWMA model for estimating volatility from historical data.

**Solution:**
Define $u_i=(S_i-S_{i-1})/S_{i-1}$. EWMA estimates today's variance rate as a weighted average of past $u_i^2$, with weights that decline exponentially going back in time:

$$\sigma_n^2=(1-\lambda)\sum_{i=1}^\infty\lambda^{i-1}u_{n-i}^2$$

Each weight is $\lambda$ times the one for the following day ($0<\lambda<1$). This is equivalent to the simple update

$$\sigma_n^2=\lambda\sigma_{n-1}^2+(1-\lambda)u_{n-1}^2$$

Its attractions are that only the latest variance and price need be stored, it tracks changes in volatility, and it has a single parameter.

---

### Question 23.2
**Problem:** What is the difference between EWMA and GARCH(1,1) for updating volatilities?

**Solution:**
- **EWMA:** $\sigma_n^2=\lambda\sigma_{n-1}^2+(1-\lambda)u_{n-1}^2$. Weight goes to the previous variance estimate and the latest squared return.
- **GARCH(1,1):** $\sigma_n^2=\gamma V_L+\alpha u_{n-1}^2+\beta\sigma_{n-1}^2$. Weight also goes to a **long-run average variance** $V_L$.

EWMA is the special case $\gamma=0$, $\alpha=1-\lambda$, $\beta=\lambda$. GARCH(1,1) therefore incorporates **mean reversion**; EWMA does not, and its volatility forecast is the same for every horizon.

---

### Question 23.3
**Problem:** Daily volatility estimate 1.5%, price yesterday \$30.00, price today \$30.50, $\lambda=0.94$. Update the volatility.

**Solution:**
$$u=\frac{0.50}{30.00}=0.016667,\qquad u^2=0.00027778$$

$$\sigma_n^2=0.94(0.015^2)+0.06(0.00027778)=0.00022817$$

$$\sigma_n=\sqrt{0.00022817}=\mathbf{1.51\%}\text{ per day}$$

The move (1.67%) was slightly larger than the volatility (1.5%), so the estimate rises slightly.

---

### Question 23.4
**Problem:** A company changes $\lambda$ from 0.95 to 0.85. What is the likely impact on forecasts?

**Solution:**
The weight on the latest $u^2$ triples from 5% to 15%, and older data is discounted faster:

| | $\lambda=0.95$ | $\lambda=0.85$ |
|---|---|---|
| Half-life of weights (days) | 13.5 | 4.3 |
| Equivalent equal-weight sample (days) | 39 | 12.3 |

Forecasts will **respond much more quickly to new information** but will also be **much more volatile from day to day**, since more of the noise in daily returns passes through.

---

### Question 23.5
**Problem:** Volatility is 30% per annum. Give a 99% confidence interval for the daily percentage change.

**Solution:**
$$\sigma_{\text{day}}=\frac{30\%}{\sqrt{252}}=1.890\%$$

A two-sided 99% interval leaves 0.5% in each tail, so $N^{-1}(0.995)=2.576$. Assuming normality and a zero mean:

$$\pm2.576\times1.890\%=\mathbf{\pm4.87\%}$$

*(Do not use 2.326, which is the one-tailed 99% value used for VaR.)*

---

### Question 23.6
**Problem:** Describe the impact of a small increase in each of $\omega$, $\alpha$, $\beta$ in GARCH(1,1), holding the others fixed.

**Solution:**
Use $V_L=\omega/(1-\alpha-\beta)$ and $\gamma=1-\alpha-\beta$.

- **Increase $\omega$:** $\gamma$ is unchanged, so $V_L$ rises proportionally. All variance estimates shift up; dynamics do not change.
- **Increase $\alpha$:** more weight on the latest $u^2$. Estimates become more responsive and more volatile. The weight on $V_L$ falls, $V_L$ rises, and mean reversion slows.
- **Increase $\beta$:** more weight on the previous variance. The weights on past $u^2$ decline more slowly, so shocks last longer. Again $\gamma$ falls, $V_L$ rises, and mean reversion slows.

$V_L$ is very sensitive when $\alpha+\beta$ is near 1: moving from 0.97 to 0.98 raises $V_L$ by 50%.

---

### Question 23.7
**Problem:** USD/GBP daily volatility 0.6%, rate yesterday 1.5000, today 1.4950, $\lambda=0.9$. Update.

**Solution:**
$$u=\frac{-0.0050}{1.5000}=-0.003333,\qquad u^2=0.000011111$$

$$\sigma_n^2=0.9(0.006^2)+0.1(0.000011111)=0.000033511$$

$$\sigma_n=\mathbf{0.579\%}\text{ per day}$$

The move was smaller than one standard deviation, so the estimate falls.

---

### Question 23.8
**Problem:** S&P 500 at 3,040 yesterday with daily volatility 1%; now 3,060. GARCH(1,1): $\omega=0.000002$, $\alpha=0.06$, $\beta=0.92$.

**Solution:**
$$u=\frac{20}{3{,}040}=0.0065789,\qquad u^2=0.000043283$$

$$\sigma_n^2=0.000002+0.06(0.000043283)+0.92(0.0001)=0.000096597$$

$$\sigma_n=\mathbf{0.983\%}\text{ per day}$$

*Check:* $V_L=0.000002/0.02=0.0001$, a long-run volatility of exactly 1%. The index began at its long-run level, so the below-average move is the only reason volatility fell.

---

### Question 23.9
**Problem:** Volatilities of A and B are 1.6% and 2.5%; prices \$20 and \$40; correlation 0.25; $\lambda=0.95$. (a) Current covariance? (b) Prices move to \$20.5 and \$40.5: update the correlation.

**Solution:**
**(a)** $\text{cov}=0.25\times0.016\times0.025=\mathbf{0.0001}$

**(b)** Returns: $x=0.5/20=0.025$, $y=0.5/40=0.0125$.

$$\sigma_A^2=0.95(0.016^2)+0.05(0.025^2)=0.00027445\ \Rightarrow\ 1.6567\%$$

$$\sigma_B^2=0.95(0.025^2)+0.05(0.0125^2)=0.00060156\ \Rightarrow\ 2.4527\%$$

$$\text{cov}=0.95(0.0001)+0.05(0.025)(0.0125)=0.000110625$$

$$\rho=\frac{0.000110625}{0.016567\times0.024527}=\mathbf{0.272}$$

---

### Question 23.10
**Problem:** GARCH(1,1) with $\omega=0.000004$, $\alpha=0.05$, $\beta=0.92$. Find the long-run volatility and the equation for mean reversion. If current volatility is 20% per year, what is expected in 20 days?

**Solution:**
$$V_L=\frac{0.000004}{1-0.97}=0.00013333\ \Rightarrow\ \sqrt{V_L}=\mathbf{1.155\%\text{ per day}}\quad(18.33\%\text{ per annum})$$

**Mean reversion:**
$$\mathbb E[\sigma_{n+t}^2]=0.00013333+0.97^t(\sigma_n^2-0.00013333)$$

3% of the gap closes each day; the half-life is $\ln0.5/\ln0.97=22.8$ days.

**Forecast:** the current daily variance is $0.20^2/252=0.00015873$ (1.26% per day). With $0.97^{20}=0.54379$:

$$\mathbb E[\sigma_{n+20}^2]=0.00013333+0.54379(0.00015873-0.00013333)=0.00014714$$

$$\sqrt{0.00014714}=\mathbf{1.213\%\text{ per day}}\quad\Rightarrow\quad1.213\%\times\sqrt{252}=\mathbf{19.26\%\text{ per annum}}$$

---

### Question 23.11
**Problem:** Volatilities of X and Y are 1.0% and 1.2%; prices \$30 and \$50; correlation 0.50. GARCH(1,1) with $\alpha=0.04$, $\beta=0.94$; $\omega=0.000001$ for the covariance and $0.000003$ for the variances. Prices become \$31 and \$51. Update the correlation.

**Solution:**
Returns: $x=1/30=0.033333$, $y=1/50=0.02$. Initial covariance: $0.5(0.01)(0.012)=0.00006$.

$$\sigma_X^2=0.000003+0.04(0.033333^2)+0.94(0.01^2)=0.00014144\ \Rightarrow\ 1.189\%$$

$$\sigma_Y^2=0.000003+0.04(0.02^2)+0.94(0.012^2)=0.00015436\ \Rightarrow\ 1.242\%$$

$$\text{cov}=0.000001+0.04(0.033333)(0.02)+0.94(0.00006)=0.00008407$$

$$\rho=\frac{0.00008407}{0.01189\times0.01242}=\mathbf{0.569}$$

*Remark:* the long-run correlation implied by these parameters is $\frac{0.000001/0.02}{0.000003/0.02}=0.333$, so the correlation is expected to drift back down.

---

### Question 23.12
**Problem:** FTSE 100 daily volatility (in GBP) 1.8%; USD/GBP daily volatility 0.9%; correlation 0.4. What is the volatility of the FTSE 100 in USD?

**Solution:**
The dollar value is $Z=XY$, so the percentage change in $Z$ is approximately the sum of the two percentage changes (the omitted cross term is of order $0.018\times0.009=0.016\%$).

$$\sigma_Z^2=0.018^2+0.009^2+2(0.4)(0.018)(0.009)=0.0005346$$

$$\sigma_Z=\mathbf{2.31\%}\text{ per day}$$

Positive correlation makes the index riskier for a U.S. investor than for a U.K. one.

---

### Question 23.13
**Problem:** In addition, corr(S&P, FTSE in GBP) = 0.7, corr(S&P, USD/GBP) = 0.3, S&P 500 daily volatility 1.6%. Find the correlation between the S&P 500 and the FTSE 100 in USD.

**Solution:**
With $X$ = FTSE (GBP), $Y$ = exchange rate, $Z$ = S&P 500, $\text{cov}(X+Y,Z)=\text{cov}(X,Z)+\text{cov}(Y,Z)$:

$$=0.7(0.018)(0.016)+0.3(0.009)(0.016)=0.0002016+0.0000432=0.0002448$$

$$\rho=\frac{0.0002448}{0.016\times0.023121}=\mathbf{0.662}$$

*Checks:* the S&P 500 volatility cancels out, so 1.6% is not actually needed. The input correlations $(0.7,0.3,0.4)$ form a valid matrix (smallest eigenvalue $0.291$).

---

### Question 23.14
**Problem:** Show that GARCH(1,1) is equivalent to $dV=a(V_L-V)dt+\xi V\,dz$ with time in days, $a=1-\alpha-\beta$, $V_L=\omega/(1-\alpha-\beta)$, $\xi=\alpha\sqrt2$. What is the model when time is in years?

**Solution:**
**Step 1 — change in variance.** Subtract $\sigma_{n-1}^2$ from (23.9) and use $\omega=(1-\alpha-\beta)V_L$:

$$\sigma_n^2-\sigma_{n-1}^2=(1-\alpha-\beta)V_L+\alpha u_{n-1}^2+(\beta-1)\sigma_{n-1}^2$$

Add and subtract $\alpha\sigma_{n-1}^2$:

$$\sigma_n^2-\sigma_{n-1}^2=(1-\alpha-\beta)(V_L-\sigma_{n-1}^2)+\alpha(u_{n-1}^2-\sigma_{n-1}^2)$$

**Step 2 — moments of the shock.** For $u_{n-1}\sim N(0,\sigma_{n-1}^2)$, $\mathbb E[u^2]=\sigma^2$ and $\mathbb E[u^4]=3\sigma^4$, so $\text{var}(u^2)=2\sigma^4$. The last term therefore has mean zero and standard deviation $\alpha\sqrt2\,\sigma_{n-1}^2$.

**Step 3 — match to the diffusion.** With $V=\sigma_{n-1}^2$ and $\Delta t=1$ day:

$$\Delta V=a(V_L-V)\Delta t+\xi V\epsilon\sqrt{\Delta t},\qquad a=1-\alpha-\beta,\quad\xi=\alpha\sqrt2$$

where $\epsilon$ has mean 0 and variance 1. This is the discrete version of $dV=a(V_L-V)dt+\xi V\,dz$. (The shock $\epsilon=(z^2-1)/\sqrt2$ is not normal over one day, but sums over many short steps are, by the central limit theorem.) $\blacksquare$

**Step 4 — time in years.** Let $V$ now be the variance *per year*, so that both $V$ and $V_L$ are multiplied by 252. One day is $1/252$ year. The drift per unit time is multiplied by 252, and the volatility per unit time by $\sqrt{252}$:

$$\boxed{dV=a(V_L-V)\,dt+\xi V\,dz,\quad a=252(1-\alpha-\beta),\quad V_L=\frac{252\,\omega}{1-\alpha-\beta},\quad\xi=\alpha\sqrt2\sqrt{252}=\alpha\sqrt{504}}$$

*Example (Question 23.10 parameters):* $a=7.56$, $\sqrt{V_L}=18.33\%$, $\xi=0.05\sqrt{504}=1.12$.

---

### Question 23.15
**Problem:** Use the model-building approach with EWMA, $\lambda=0.94$, to calculate VaR and ES for the four-index example in Chapter 22.

**Solution [Hull data]:**
**Setup.** The portfolio (\$000s) is $\boldsymbol\alpha=(4{,}000,\,3{,}000,\,1{,}000,\,2{,}000)$ in the S&P 500, FTSE 100, CAC 40 and Nikkei 225, all in USD, with 500 daily returns ending July 8, 2020.

**Procedure.** Initialize every variance and covariance at its equally weighted sample value, then apply this for each of the 500 days:

$$\Sigma_n=0.94\,\Sigma_{n-1}+0.06\,\mathbf u_{n-1}\mathbf u_{n-1}^\top$$

With 500 updates the initial value has weight $0.94^{500}\approx4\times10^{-14}$, so the seed is irrelevant.

**EWMA covariance matrix** ($\times10^{-4}$):

$$\Sigma=\begin{pmatrix}3.0890&0.6811&2.1599&0.6782\\0.6811&2.7292&1.8780&1.5863\\2.1599&1.8780&3.5835&1.4643\\0.6782&1.5863&1.4643&2.7073\end{pmatrix}$$

Daily volatilities: 1.758%, 1.652%, 1.893%, 1.645%.

**Portfolio:**

$$\sigma_P^2=\boldsymbol\alpha^\top\Sigma\boldsymbol\alpha=16{,}903.75,\qquad\sigma_P=130.014$$

$$\text{1-day 99\% VaR}=2.3263\times130.014=302.459\ \Rightarrow\ \mathbf{\$302{,}459}$$

$$\text{1-day 99\% ES}=\sigma_P\,\frac{e^{-2.3263^2/2}}{\sqrt{2\pi}\,(0.01)}=2.6652\times130.014=346.516\ \Rightarrow\ \mathbf{\$346{,}516}$$

These agree exactly with Hull's posted solution workbook. The equally weighted figures from Chapter 22 are \$279,222 and \$319,894. EWMA is higher because recent volatility was above the 500-day average.

---

### Question 23.16
**Problem:** What is the effect of changing $\lambda$ from 0.94 to 0.97 in Problem 23.15?

**Solution [Hull data]:**

| | Equal weights | $\lambda=0.94$ | $\lambda=0.97$ |
|---|---|---|---|
| Portfolio SD (\$000s) | 120.026 | 130.014 | **169.063** |
| 1-day 99% VaR | \$279,222 | \$302,459 | **\$393,300** |
| 1-day 99% ES | \$319,894 | \$346,516 | **\$450,590** |
| Daily volatilities (%) | 1.66, 1.37, 1.54, 1.31 | 1.76, 1.65, 1.89, 1.65 | 2.32, 1.98, 2.25, 1.87 |

**Why does a *higher* $\lambda$ give a *higher* VaR here?** The key is March 2020. The worst scenario (number 427) lies 73 trading days before the valuation date. Its weight is $(1-\lambda)\lambda^{73}$:

- $\lambda=0.94$: $0.06\times0.0109=0.066\%$
- $\lambda=0.97$: $0.03\times0.1082=0.325\%$
- Equal weights: $1/500=0.2\%$

With $\lambda=0.94$ the crash has largely been forgotten; with $\lambda=0.97$ it still has five times the influence. **This is not a general rule.** Had markets been calm until very recently, the ranking would have been reversed.

---

### Question 23.17
**Problem:** Gold at \$600 yesterday with volatility 1.3% per day; now \$596. Update using (a) EWMA, $\lambda=0.94$; (b) GARCH(1,1), $\omega=0.000002$, $\alpha=0.04$, $\beta=0.94$.

**Solution:**
$$u=\frac{-4}{600}=-0.0066667,\qquad u^2=0.000044444$$

**(a)** $\sigma_n^2=0.94(0.013^2)+0.06(0.000044444)=0.00016153\ \Rightarrow\ \mathbf{1.271\%}$

**(b)** $\sigma_n^2=0.000002+0.04(0.000044444)+0.94(0.013^2)=0.00016264\ \Rightarrow\ \mathbf{1.275\%}$

---

### Question 23.18
**Problem:** Silver at \$16 yesterday with volatility 1.5% and correlation 0.8 with gold; today still \$16. Update silver's volatility and the correlation using both models. Is $\omega$ likely to be the same for gold and silver?

**Solution:**
Silver's return is zero, so $y=0$ and $xy=0$. Initial covariance: $0.8(0.013)(0.015)=0.000156$.

**(a) EWMA:**
$$\sigma_S^2=0.94(0.015^2)=0.0002115\ \Rightarrow\ \mathbf{1.454\%}$$

$$\text{cov}=0.94(0.000156)=0.00014664,\qquad\rho=\frac{0.00014664}{0.012709\times0.014543}=\mathbf{0.793}$$

**(b) GARCH(1,1):**
$$\sigma_S^2=0.000002+0.94(0.015^2)=0.0002135\ \Rightarrow\ \mathbf{1.461\%}$$

$$\text{cov}=0.000002+0.94(0.000156)=0.00014864,\qquad\rho=\frac{0.00014864}{0.012753\times0.014612}=\mathbf{0.798}$$

**Is $\omega$ the same?** Unlikely. Since $\omega=V_L(1-\alpha-\beta)$, equal $\omega$ (with common $\alpha,\beta$) would mean equal long-run volatilities. Silver is generally more volatile than gold, so its $\omega$ should be **higher**. Using the same $\omega$ for the *covariance* is even less realistic: it implies a long-run correlation of $\omega/\sqrt{\omega\cdot\omega}=1$.

---

### Question 23.19
**Problem:** Using one exchange rate and one index from Hull's data, find the $\lambda$ that minimizes $\sum_i(v_i-\beta_i)^2$, where $v_i$ is the variance forecast made at the end of day $i-1$ and $\beta_i$ is the variance calculated from data between day $i$ and day $i+25$.

**Solution:**
**Procedure:**
1. Compute $u_i=(S_i-S_{i-1})/S_{i-1}$.
2. Start with $v$ equal to the square of the first day's return, then use $v_{i+1}=\lambda v_i+(1-\lambda)u_i^2$.
3. Compute $\beta_i$ from the 25 returns that begin on day $i$.
4. Drop days near the end for which 25 future returns are unavailable.
5. Minimize over $\lambda$ (Solver, or a bounded one-dimensional search).

**A definitional choice.** Hull's solution workbook uses the 25-day *sample* variance for $\beta_i$ (mean removed, divisor 24). Section 23.2 describes an equally weighted average of $u_i^2$. Both are shown.

**Results [Hull data]** (1,000 observations per series, 2006–2010):

| Series | $\lambda$, sample variance | $\lambda$ in Hull's workbook | $\lambda$, mean of $u^2$ |
|---|---|---|---|
| **USD/EUR** | **0.947** | 0.947 | 0.946 |
| CAD | 0.898 | 0.898 | 0.898 |
| GBP | 0.950 | 0.950 | 0.951 |
| JPY | 0.984 | 0.984 | 0.984 |
| **S&P 500** | **0.874** | 0.874 | 0.875 |
| NASDAQ | 0.901 | 0.901 | 0.902 |
| FTSE 100 | 0.904 | 0.904 | 0.907 |
| Nikkei 225 | 0.953 | 0.953 | 0.978 |

**Interpretation:**
- Estimates scatter around the RiskMetrics value of 0.94, which was a compromise across many series.
- The optimum can be poorly determined. For the Nikkei, a seemingly minor change in $\beta_i$ moves $\lambda$ from 0.953 to 0.978.
- Successive $\beta_i$ overlap by 24 days and the sample includes 2008, so a few extreme weeks dominate the sum of squares.
- This criterion differs from maximum likelihood. For the S&P 500 series here, MLE gives $\lambda=0.937$ instead of 0.874.

---

### Question 23.20
**Problem:** Estimate parameters for EWMA and GARCH(1,1) from the euro/USD data on Hull's website.

**Solution:**

**Step 1 — returns.** $u_i=(S_i-S_{i-1})/S_{i-1}$ from $m+1$ exchange rates.

**Step 2 — variance recursion.** Seed with $v_2=u_1^2$, then
$$\text{GARCH: }v_{i+1}=\omega+\alpha u_i^2+\beta v_i\qquad\qquad\text{EWMA: }v_{i+1}=(1-\lambda)u_i^2+\lambda v_i$$

**Step 3 — maximize** $L=\sum_{i\ge2}\left[-\ln v_i-u_i^2/v_i\right]$ subject to $\omega>0$, $\alpha,\beta\ge0$, $\alpha+\beta<1$, using scaled variables and several starting points.

**Step 4 — optional variance targeting:** $\omega=\bar v(1-\alpha-\beta)$.

**Step 5 — diagnose** with the Ljung–Box statistic on $u_i^2/v_i$.

**Results [Hull data]** (1,279 rates, July 27, 2005 to July 27, 2010):

| Model | $\omega$ | $\alpha$ | $\beta$ | $L$ | $Q(15)$ on $u^2/v$ |
|---|---|---|---|---|---|
| **GARCH(1,1)** | $1.330\times10^{-7}$ | 0.04446 | 0.95343 | 11,811.1955 | 9.73 |
| Variance targeting | $1.481\times10^{-7}$ | 0.04331 | 0.95342 | 11,811.0567 | 9.77 |
| **EWMA** | 0 | 0.04162 | $\lambda=\mathbf{0.95838}$ | 11,806.4767 | 9.63 |

These match Hull's solution workbook.

**Interpretation:**
- $V_L=6.33\times10^{-5}$: 0.795% per day, or 12.6% per annum.
- Persistence is $\alpha+\beta=0.9979$, a half-life of roughly 330 days. Mean reversion is barely detectable in five years of data.
- The *sample* volatility is only 0.673% per day. The gap between that and 0.795% shows how imprecisely $V_L$ is estimated when $\alpha+\beta\approx1$; variance targeting is attractive here.
- Raw $u_i^2$ has $Q(15)=457$. Both models reduce it to about 10, well below 25.
- GARCH beats EWMA by only $11{,}811.20-11{,}806.48=4.7$. As a rough guide, that is below the 5% $\chi^2_2$ value of 5.99 (the restriction lies on a boundary, so the standard distribution is only indicative). **EWMA with $\lambda\approx0.96$ is a perfectly reasonable choice for this series.**

**Python MLE template (self-contained):**

```python
import numpy as np
from scipy.optimize import minimize, minimize_scalar

SEED = "hull"      # "hull": v_2 = u_1^2 (matches the book); "mean": average u^2

def variance_path(u, omega, alpha, beta):
    """v[j] forecasts u[j+1], using eq. (23.9) after the seed."""
    v = np.empty(len(u) - 1)
    v[0] = u[0] ** 2 if SEED == "hull" else np.mean(u ** 2)
    for j in range(1, len(v)):
        v[j] = omega + alpha * u[j] ** 2 + beta * v[j - 1]
    return v

def objective(u, omega, alpha, beta):
    """Equation (23.12): sum of -ln(v_i) - u_i^2 / v_i."""
    v = variance_path(u, omega, alpha, beta)
    return float(np.sum(-np.log(v) - u[1:] ** 2 / v))

def fit_garch(u):
    """Scale to (1e5*omega, 10*alpha, beta) as Hull advises; use several starts."""
    def loss(x):
        w, a, b = x[0] * 1e-5, x[1] / 10, x[2]
        if min(w, a, b) < 0 or a + b >= 1:
            return 1e10
        return -objective(u, w, a, b)
    s2, best = np.mean(u ** 2), None
    for a0, b0 in [(0.05, 0.90), (0.10, 0.80), (0.20, 0.75), (0.03, 0.96)]:
        x0 = [s2 * (1 - a0 - b0) * 1e5, 10 * a0, b0]
        r = minimize(loss, x0, method="Nelder-Mead",
                     options=dict(xatol=1e-7, fatol=1e-8, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    w, a, b = best.x[0] * 1e-5, best.x[1] / 10, best.x[2]
    return w, a, b, -best.fun

def fit_garch_vt(u):
    """Variance targeting: omega = VL * (1 - alpha - beta), VL = sample variance."""
    VL = np.var(u, ddof=1)
    def loss(x):
        a, b = x[0] / 10, x[1]
        if min(a, b) < 0 or a + b >= 1:
            return 1e10
        return -objective(u, VL * (1 - a - b), a, b)
    r = minimize(loss, [1.0, 0.85], method="Nelder-Mead",
                 options=dict(xatol=1e-7, fatol=1e-8))
    a, b = r.x[0] / 10, r.x[1]
    return VL * (1 - a - b), a, b, -r.fun

def fit_ewma(u):
    r = minimize_scalar(lambda lam: -objective(u, 0.0, 1 - lam, lam),
                        bounds=(0.70, 0.9999), method="bounded",
                        options=dict(xatol=1e-9))
    return r.x, -r.fun

def ljung_box(x, K=15):
    m = len(x)
    eta = [np.corrcoef(x[:-k], x[k:])[0, 1] for k in range(1, K + 1)]
    return m * sum((m + 2) / (m - k) * e ** 2 for k, e in enumerate(eta, 1))

# ---- self-contained check on simulated data with KNOWN parameters ----
rng = np.random.default_rng(2320)
w0, a0, b0 = 1.0e-6, 0.06, 0.92           # VL = 5.0e-5, i.e. 0.707% per day
n, v = 5000, w0 / (1 - a0 - b0)
u = np.empty(n)
for t in range(n):
    u[t] = np.sqrt(v) * rng.standard_normal()
    v = w0 + a0 * u[t] ** 2 + b0 * v

# For the real problem use  u = S[1:] / S[:-1] - 1  and keep SEED = "hull"
SEED = "mean"      # here u_1 happens to be almost zero, so Hull's seed is unsafe
w, a, b, L = fit_garch(u)
lam, Le = fit_ewma(u)
wt, at, bt, Lt = fit_garch_vt(u)
vhat = variance_path(u, w, a, b)
print(f"GARCH  omega={w:.4e} alpha={a:.5f} beta={b:.5f}  L={L:.4f}")
print(f"       VL={w/(1-a-b):.4e}  daily vol={np.sqrt(w/(1-a-b)):.4%}")
print(f"VT     omega={wt:.4e} alpha={at:.5f} beta={bt:.5f}  L={Lt:.4f}")
print(f"EWMA   lambda={lam:.5f}  L={Le:.4f}")
print(f"LB(15) u^2: {ljung_box(u[1:]**2):.1f}   u^2/v: {ljung_box(u[1:]**2/vhat):.1f}")
```

**Output when run as shown:**

```text
GARCH  omega=1.1015e-06 alpha=0.05419 beta=0.92398  L=44745.4104
       VL=5.0458e-05  daily vol=0.7103%
VT     omega=1.1055e-06 alpha=0.05378 beta=0.92402  L=44745.3785
EWMA   lambda=0.95130  L=44700.1609
LB(15) u^2: 383.1   u^2/v: 20.7
```

**Reading the verification.** The true parameters are $\omega=1.0\times10^{-6}$, $\alpha=0.06$, $\beta=0.92$, $V_L=5.0\times10^{-5}$. The estimates are close; GARCH beats EWMA by about 45; and the standardized series passes the Ljung–Box test (20.7 < 25).

**The seed matters.** Rerunning this simulated example with `SEED = "hull"` gives $\alpha=0.070$, $\beta=0.898$ and $Q(15)=295$ on $u^2/v$, an apparent failure of a correctly specified model. The cause is a first return of only $-0.05\%$, which makes the first forecast variance absurdly small. Hull's own data sets do not suffer from this because their first returns are of normal size.

---

## 11. Formula Sheet, Pitfalls & Mastery Checklist

### 11.1 Formula Sheet

| Concept | Formula |
|---|---|
| Equal weights | $\sigma_n^2=\frac1m\sum u_{n-i}^2$ |
| ARCH($m$) | $\sigma_n^2=\omega+\sum\alpha_iu_{n-i}^2$ |
| EWMA | $\sigma_n^2=\lambda\sigma_{n-1}^2+(1-\lambda)u_{n-1}^2$ |
| GARCH(1,1) | $\sigma_n^2=\omega+\alpha u_{n-1}^2+\beta\sigma_{n-1}^2$ |
| Long-run variance | $V_L=\omega/(1-\alpha-\beta)$ |
| Weight on lag $i$ | EWMA: $(1-\lambda)\lambda^{i-1}$; GARCH: $\alpha\beta^{i-1}$ |
| MLE objective | $\sum[-\ln v_i-u_i^2/v_i]$ |
| Variance targeting | $\omega=\bar v(1-\alpha-\beta)$ |
| Ljung–Box | $m\sum_{k=1}^K\frac{m+2}{m-k}\eta_k^2$; critical value 25 for $K=15$ |
| Forecast | $\mathbb E[\sigma_{n+t}^2]=V_L+(\alpha+\beta)^t(\sigma_n^2-V_L)$ |
| Term structure | $\sigma(T)^2=252\left(V_L+\frac{1-e^{-aT}}{aT}[V(0)-V_L]\right)$, $a=\ln\frac{1}{\alpha+\beta}$ |
| Volatility impact | $\Delta\sigma(T)\approx\frac{1-e^{-aT}}{aT}\frac{\sigma(0)}{\sigma(T)}\Delta\sigma(0)$ |
| EWMA covariance | $\text{cov}_n=\lambda\,\text{cov}_{n-1}+(1-\lambda)x_{n-1}y_{n-1}$ |
| Consistency | $\mathbf w^\top\Sigma\mathbf w\ge0$ for all $\mathbf w$ |
| Diffusion (days) | $dV=(1-\alpha-\beta)(V_L-V)dt+\alpha\sqrt2\,V\,dz$ |
| Kurtosis | $3\frac{1-(\alpha+\beta)^2}{1-(\alpha+\beta)^2-2\alpha^2}$, if $3\alpha^2+2\alpha\beta+\beta^2<1$ |

### 11.2 Common Pitfalls

1. **Off-by-one timing.** $\sigma_n$ uses $u_{n-1}$, not $u_n$.
2. **Averaging volatilities instead of variances.** Models and forecasts work on variance; take the square root last.
3. **Updating a correlation directly.** Update the covariance and both variances, then divide.
4. **Confusing $\beta$ with $\alpha+\beta$.** The first governs weight decay, the second forecast decay.
5. **Mixing units.** $V_L$ from daily data is per *day*. Multiply by 252 for annual variance.
6. **Using EWMA to build a volatility term structure.** It is flat by construction.
7. **Mixing decay parameters across a covariance matrix.** The result may not be PSD.
8. **Applying the kurtosis formula when the fourth moment is infinite.**
9. **Trusting a single optimizer run.** Rescale, vary the starting values, and check the seed.
10. **Equating GARCH forecasts with implied volatility.** The first is real-world; the second includes a risk premium.

### 11.3 Mastery Checklist

Before moving to **Chapter 24 (Credit Risk)**, make sure you can do the following without notes:

1. Derive the EWMA weights and explain why they sum to one.
2. Derive $V_L$ and explain what fails when $\alpha+\beta\ge1$.
3. Show that EWMA is GARCH(1,1) with $\omega=0$, and say what is lost.
4. Derive the MLE of a constant variance and write the GARCH objective from memory.
5. Explain variance targeting and why it costs so little likelihood.
6. State the Ljung–Box hypothesis and why it is applied to $u_i^2/\sigma_i^2$.
7. Derive the forecast (23.13) and the term structure (23.14).
8. Explain why a 1% shock to short-term volatility should be 0.90% at 10 days but 0.10% at 500 days for the S&P 500 example.
9. Update a correlation using EWMA and using GARCH.
10. Prove that EWMA with a common $\lambda$ preserves positive-semidefiniteness, and construct a case where mixed parameters break it.
11. Derive the kurtosis of GARCH(1,1) and state when it is infinite.
12. Explain why symmetric GARCH yields a smile but asymmetric GARCH yields a skew.
