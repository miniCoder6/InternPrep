# Chapter 22: Value at Risk and Expected Shortfall — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 22 (pp. 514–541)

> **Chapter Thesis:** The Greeks of Chapter 19 describe risk one market variable at a time. Value at risk (VaR) and expected shortfall (ES) compress everything into one number. VaR is a **quantile** of the loss distribution ("how bad can things get?"); ES is the **average beyond that quantile** ("if things do get bad, how much do we expect to lose?"). Two families of method produce the distribution: **historical simulation** (let past data speak) and **model-building** (assume a distribution and do algebra or Monte Carlo). Everything else in the chapter is about where each of these breaks down, and how to notice.

**Numbering note.** Table, figure and equation numbers below follow the printed 11th Global Edition: Tables 22.1–22.4 are historical simulation, 22.5–22.8 are correlation/covariance matrices, 22.9–22.11 are principal components. The chapter has one numbered example (22.1).

**Data note.** Results for the four-index example were recomputed from the author's own 11th-edition workbook (retrieved from the Internet Archive, since the original link no longer works). They reproduce the printed portfolio variance of 14,406.193, the 1-day 99% VaR of 422.291 and the ES of 669.391.

---

## Table of Contents

1. [Big Picture: One Number for Total Risk](#1-big-picture-one-number-for-total-risk)
2. [Section 22.1 — The VaR and ES Measures](#2-section-221--the-var-and-es-measures)
3. [Section 22.2 — Historical Simulation](#3-section-222--historical-simulation)
4. [Section 22.3 — Model-Building Approach](#4-section-223--model-building-approach)
5. [Section 22.4 — The Linear Model](#5-section-224--the-linear-model)
6. [Section 22.5 — The Quadratic Model](#6-section-225--the-quadratic-model)
7. [Section 22.6 — Monte Carlo Simulation](#7-section-226--monte-carlo-simulation)
8. [Section 22.7 — Comparison of Approaches](#8-section-227--comparison-of-approaches)
9. [Section 22.8 — Back Testing](#9-section-228--back-testing)
10. [Section 22.9 — Principal Components Analysis](#10-section-229--principal-components-analysis)
11. [Advanced Quantitative Extensions & Practitioner Topics](#11-advanced-quantitative-extensions--practitioner-topics)
12. [Complete Worked Solutions to All Practice Questions (22.1–22.20)](#12-complete-worked-solutions-to-all-practice-questions-2212220)
13. [Python Toolkit](#13-python-toolkit)
14. [Formula Sheet, Pitfalls & Mastery Checklist](#14-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture: One Number for Total Risk

### 1.1 Why the Greeks Are Not Enough
A delta–gamma–vega report gives several numbers per market variable, and a bank faces hundreds or thousands of variables. That is what a trader needs to hedge, but it does not answer the question senior management and regulators ask: *how much could we lose in total?*

| | Greeks (Ch. 19) | VaR / ES (Ch. 22) |
|---|---|---|
| **Question** | How does value react to one variable? | How bad is the whole loss distribution? |
| **Output** | Thousands of sensitivities | One currency amount |
| **Needs probabilities?** | No | Yes: volatilities, correlations or history |
| **User** | Trader | Management, treasurer, regulator |

The two are linked: in the model-building approach the Greeks are **inputs** to VaR (Sections 22.4 and 22.5).

### 1.2 Notation Used in This Guide

| Symbol | Meaning |
|---|---|
| $P,\ \Delta P$ | Portfolio value, and its change over the horizon |
| $L = -\Delta P$ | Loss (a gain is a negative loss) |
| $X$ | Confidence level, written as a decimal in formulas ($0.99$) |
| $N$ | Horizon in **trading days** |
| $z_X = N^{-1}(X)$ | Standard normal percentile; Hull writes $Y$ for this in eq. (22.1) |
| $\Delta x_i$ | One-day **return** on market variable $i$ |
| $\alpha_i$ | Dollar amount invested in asset $i$ |
| $\sigma_i,\ \rho_{ij}$ | Daily volatility and correlation |
| $\delta,\ \gamma$ | Portfolio delta and gamma (Hull uses lower case in this chapter so that $\Delta$ can mean "change") |

### 1.3 Roadmap of Methods

```
                         Need: distribution of dP
                                   |
             +---------------------+----------------------+
             |                                            |
     HISTORICAL SIMULATION                          MODEL-BUILDING
     (replay past moves, 22.2)               (assume distribution of dx, 22.3)
             |                                            |
   equal / age-weighted /              +------------------+------------------+
   volatility-scaled / stressed        |                  |                  |
                                  Linear (22.4)    Quadratic (22.5)   Monte Carlo (22.6)
                                  dP is normal     delta + gamma,     full or partial
                                  closed form      Cornish-Fisher     revaluation
             |                                            |
             +---------------------+----------------------+
                                   |
                           BACK TEST (22.8)
```

---

## 2. Section 22.1 — The VaR and ES Measures

### 2.1 Exact Definitions
VaR completes the sentence:

> "I am $X$ percent certain there will not be a loss of more than $V$ dollars in the next $N$ days."

The $V$ is the VaR. For a loss $L$ over $N$ days with distribution function $F_L$:
$$\text{VaR}_X(L) = \inf\{\ell : F_L(\ell) \ge X\}$$
For a continuous distribution this is simply the solution of $\Pr(L > V) = 1 - X$.

**Expected shortfall** (also called conditional VaR, C-VaR, or expected tail loss) is the expected loss given that the loss is worse than VaR:
$$\text{ES}_X(L) = \mathbb{E}\left[L \mid L > \text{VaR}_X(L)\right]\qquad\text{(continuous } L\text{)}$$

> **Precision point.** If $L$ has jumps (discrete scenarios, default losses) this conditional expectation needs care and can fail to be coherent. The robust definition is the average of quantiles in Section 11.1, which agrees with the formula above whenever $L$ is continuous.

**Hull's example.** With $N = 10$, $X = 99\%$ and VaR $= \$20$ million, there is a 1% chance of losing more than $\$20$ million over 10 days. The same number is the 99th percentile of the **loss** distribution, or minus the 1st percentile of the **gain** distribution. Getting that sign right is half the battle in VaR problems.

### 2.2 Figures 22.1 and 22.2: Same VaR, Different Risk

```
Figure 22.1 (thin tail)                 Figure 22.2 (fat or lumpy tail)

            __                                      __
          /    \                                  /    \
         /      \                                /      \
        /        \                       _      /        \
  __.--/          \--.__              __/ \__.-/          \--.__
 ------|-------------------          --------|-------------------
    -VaR        gain ->                   -VaR        gain ->
   (100-X)% to the left               (100-X)% to the left, but much further out
```

Both portfolios have the same VaR. The second is far riskier, and VaR cannot tell them apart because it never looks past the quantile. Hull's point is about **incentives**: a trader with a VaR limit may *choose* the portfolio in Figure 22.2. Selling deep out-of-the-money options, for example, collects premium while pushing the loss just beyond the 99th percentile. ES reacts to such a position; VaR may not.

### 2.3 The Time Horizon
Analysts usually set $N = 1$ first, because there is rarely enough data to study longer horizons directly, and then scale:
$$N\text{-day VaR} = 1\text{-day VaR} \times \sqrt{N}, \qquad N\text{-day ES} = 1\text{-day ES} \times \sqrt{N}$$

**When is this exact?** When daily portfolio changes are **independent, identically distributed, normal, with mean zero**. Each condition matters:

| Condition fails | Effect on the $\sqrt{N}$ rule |
|---|---|
| Positive autocorrelation | Rule **understates** risk (see 4.6) |
| Volatility clustering | Overstates after a spike, understates after a calm spell, because volatility mean-reverts |
| Non-zero mean $\mu$ | The mean scales with $N$, not $\sqrt{N}$ |
| Fat-tailed i.i.d. losses | Extreme quantiles scale differently: for tail index $1/\xi > 2$, very far tails grow like $N^{\xi}$ with $\xi < 1/2$, so $\sqrt{N}$ overstates them |
| Options | Gamma P&L scales with $N$, delta P&L with $\sqrt{N}$ |

### 2.4 Coherent Risk Measures (Artzner, Delbaen, Eber & Heath 1999)
Hull's footnote 1 cites the paper that listed the properties a good risk measure should have. Let $\varrho(L)$ be the capital required against loss $L$.

| Axiom | Statement | Meaning |
|---|---|---|
| **Monotonicity** | $L_1 \le L_2$ in every state $\Rightarrow \varrho(L_1) \le \varrho(L_2)$ | Always losing less needs less capital |
| **Translation invariance** | $\varrho(L - c) = \varrho(L) - c$ | Adding cash $c$ lowers required capital by $c$ |
| **Homogeneity** | $\varrho(\lambda L) = \lambda \varrho(L),\ \lambda > 0$ | Doubling the position doubles the risk |
| **Subadditivity** | $\varrho(L_1 + L_2) \le \varrho(L_1) + \varrho(L_2)$ | Merging portfolios does not create risk |

- **VaR** satisfies the first three but **not subadditivity** in general.
- **ES** satisfies all four, so it is **coherent**.

**Why subadditivity matters in practice.** If it fails, (i) a bank can reduce reported risk by splitting itself into legal entities, (ii) desk limits that add up to the firm limit do not guarantee the firm limit holds, and (iii) optimizers fed with VaR may prefer concentrated portfolios.

**When is VaR safe?** For normal and other elliptical distributions with $X > 50\%$, VaR is a multiple of standard deviation (plus the mean) and *is* subadditive. The failures come from skewed, lumpy or extremely heavy-tailed losses: credit, short options, catastrophe risk. A numerical counterexample and a full proof for ES are in Section 11.1.

### 2.5 Business Snapshot 22.1 — How Bank Regulators Use VaR

| Regime | What changed | Risk measure |
|---|---|---|
| **Basel I (1988)** | Capital for credit risk | None (fixed risk weights) |
| **1996 Amendment (in force 1998)** | Capital for market risk; separates **trading book** (revalued daily) from **banking book** (mostly loans) | $k \times$ 10-day 99% VaR, with $k \ge 3.0$ |
| **Basel II (about 2007)** | Credit and operational risk capital | 1-year **99.9%** VaR |
| **Basel II.5 (2012)** | Response to the crisis | Adds **stressed VaR** |
| **Basel III** | More capital, and more of it equity | — |
| **Basel IV / FRTB** | Market risk rebuilt; limits on internal models | **97.5% ES** replaces 99% VaR |

Points worth remembering:
1. The multiplier $k$ is set bank by bank; its minimum of 3.0 is reserved for banks with well-tested VaR procedures. Back testing (Section 22.8) is what moves it.
2. In 1996-style capital, the 10-day figure was normally obtained as $\sqrt{10}$ times the 1-day figure.
3. The move from 99% VaR to 97.5% ES barely changes capital **if losses are normal** (Question 22.20) and raises it when tails are fat. That was the design intent; see Section 11.4.

> **Market capital under Basel II.5 (detail beyond the snapshot):**
> $$\max(\text{VaR}_{t-1},\ m_c\,\overline{\text{VaR}}_{60}) + \max(\text{SVaR}_{t-1},\ m_s\,\overline{\text{SVaR}}_{60})$$
> where the bars are 60-day averages and $m_c, m_s \ge 3$.

---

## 3. Section 22.2 — Historical Simulation

### 3.1 The Recipe
Goal: 1-day 99% VaR from **501 days of data**, giving **500 scenarios**.

1. Identify the market variables (rates, equity prices, FX, commodities), measured in the domestic currency.
2. Collect 501 daily values, Day 0 to Day 500 (today is Day $n = 500$).
3. Scenario $i$ assumes tomorrow's percentage change equals the one between Day $i-1$ and Day $i$:
$$\text{Value under scenario } i = v_n\,\frac{v_i}{v_{i-1}}$$
4. Revalue the portfolio under each scenario and compute its loss.
5. Rank the losses. The 99% VaR is the **fifth-highest** loss ($1\% \times 500 = 5$).

> **Percentile convention (Hull's footnote 2).** You can defend the 5th-highest loss, the 6th-highest, or their average. Excel's `PERCENTILE` treats the $k/(n-1)$ percentile as observation $k+1$ and interpolates. State your convention; the 5th and 6th losses below differ by 14%.

**Why percentage changes and not absolute changes?** A 100-point move meant more when the index was at 5,293 than at 6,496. For interest rates the choice is less clear, and absolute (basis point) changes are often used, as in Section 22.9.

### 3.2 The Four-Index Example (Tables 22.1–22.4)
A U.S. investor holds \$10 million on **July 8, 2020**:

| Index | S&P 500 | FTSE 100 | CAC 40 | Nikkei 225 | Total |
|---|---|---|---|---|---|
| **Value (\$000s)** | 4,000 | 3,000 | 1,000 | 2,000 | 10,000 |

Foreign indices are converted to dollars first: on May 9, 2018 the FTSE total return index was $6{,}515.12$ at $1.3553$ USD/GBP, i.e. $6{,}515.12 \times 1.3553 \approx 8{,}830.23$. This matters: the exchange rate is a risk factor, and using dollar values builds it in automatically.

**Table 22.2 (extract), U.S. dollar equivalents:**

| Day | Date | S&P 500 | FTSE 100 | CAC 40 | Nikkei 225 |
|---|---|---|---|---|---|
| 0 | May 9, 2018 | 5,292.90 | 8,830.23 | 16,910.33 | 322.40 |
| 1 | May 10, 2018 | 5,343.70 | 8,926.56 | 16,915.41 | 321.24 |
| 2 | May 11, 2018 | 5,354.69 | 8,982.76 | 17,065.64 | 326.20 |
| … | … | … | … | … | … |
| 499 | July 7, 2020 | 6,445.59 | 7,269.36 | 15,784.97 | 345.40 |
| 500 | July 8, 2020 | 6,496.14 | 7,255.04 | 15,540.44 | 342.01 |

**Scenario 1 by hand.**
$$\text{S\&P 500} = 6{,}496.14 \times \frac{5{,}343.70}{5{,}292.90} = 6{,}558.49$$
and similarly $7{,}334.19$, $15{,}545.12$ and $340.79$ for the others. The portfolio (\$000s) becomes
$$4{,}000\,\frac{6{,}558.49}{6{,}496.14} + 3{,}000\,\frac{7{,}334.19}{7{,}255.04} + 1{,}000\,\frac{15{,}545.12}{15{,}540.44} + 2{,}000\,\frac{340.79}{342.01} = 10{,}064.257$$
a **gain** of \$64,257, so the loss is $-64.257$.

**Table 22.4 (top of the ranking), losses in \$000s:**

| Rank | Scenario | Loss | | Rank | Scenario | Loss |
|---|---|---|---|---|---|---|
| 1 | 427 | 922.484 | | 9 | 417 | 323.505 |
| 2 | 429 | 858.423 | | 10 | 433 | 305.216 |
| 3 | 424 | 653.541 | | 11 | 452 | 245.151 |
| 4 | 415 | 490.215 | | 12 | 418 | 241.561 |
| **5** | **482** | **422.291** | | 13 | 140 | 231.269 |
| 6 | 440 | 362.733 | | 14 | 289 | 230.626 |
| 7 | 426 | 360.532 | | 15 | 152 | 229.683 |
| 8 | 431 | 353.788 | | | | |

Scenario 427 replays March 17–18, 2020. The largest losses mostly come from the COVID-19 sell-off.

$$\text{1-day 99\% VaR} = \mathbf{\$422{,}291}, \qquad \text{10-day 99\% VaR} = \sqrt{10} \times 422{,}291 = \mathbf{\$1{,}335{,}401}$$

**Expected shortfall** is the average of the five worst losses:
$$\text{ES} = \frac{922.484 + 858.423 + 653.541 + 490.215 + 422.291}{5} = 669.391 \;\Rightarrow\; \mathbf{\$669{,}391}$$

> **Convention.** Hull includes the fifth loss (the VaR itself) in the average, so the tail holds exactly 1% of the probability. Averaging only the four losses *worse* than VaR would give \$731,166. The first convention matches the coherent definition.

**Rolling forward.** The next day, Day 501 enters and Day 0 leaves. VaR always assumes the portfolio is held **unchanged** over the horizon.

**Real banks** have tens of thousands of positions and need several zero curves (perhaps ten points each). The logic is identical; only the revaluation step becomes expensive.

### 3.3 How Accurate Is the Estimate?
A sample quantile has approximate standard error
$$\text{s.e.}(\hat{q}) \approx \frac{1}{f(q)}\sqrt{\frac{X(1-X)}{n}}$$
where $f$ is the loss density at the quantile. With $n = 500$, $X = 0.99$ and normal losses, $f(q) = 0.02665/\sigma$ and the standard error is $0.167\sigma$, about **7% of VaR**. With fat tails $f(q)$ is smaller and the error larger. Never quote a historical-simulation VaR to six significant figures and believe it.

### 3.4 Weighting Observations by Age
Give scenario $i$ (out of $n$; $i = n$ is the most recent) the weight
$$w_i = \frac{\lambda^{\,n-i}(1-\lambda)}{1-\lambda^n}, \qquad 0 < \lambda < 1$$
The weights sum to one and decline by a factor $\lambda$ per day into the past. This is the approach of Boudoukh, Richardson & Whitelaw (BRW). VaR is the loss at which the cumulative weight, counted from the worst loss down, first exceeds $1 - X$.

**Hull's example, $\lambda = 0.995$:**

| Scenario | Loss (\$000s) | Weight | Cumulative |
|---|---|---|---|
| 427 | 922.484 | 0.003776 | 0.003776 |
| 429 | 858.423 | 0.003814 | 0.007590 |
| **424** | **653.541** | 0.003719 | **0.011309** |
| 415 | 490.215 | 0.003555 | 0.014864 |

Cumulative weight passes $0.01$ at the third scenario, so **VaR $= \$653{,}541$**. For ES, use only as much of the third weight as is needed to reach $0.01$:
$$\text{ES} = \frac{0.003776(922.484) + 0.003814(858.423) + 0.002410(653.541)}{0.01} = 833.2 \;\Rightarrow\; \mathbf{\$833{,}200}$$

> **Text correction.** The printed list of cumulative weights starts with $0.004833$. The first cumulative weight must equal the first weight, $0.003776$. The remaining printed values, and the VaR and ES, are correct.

**Why VaR rises here:** the March 2020 losses are recent, so they carry more than the $1/500 = 0.002$ each had under equal weighting. The cost is a smaller effective sample.

### 3.5 Volatility Scaling Is a Different Idea (Hull–White 1998)
Age weighting changes the **probability** of each scenario. Volatility scaling changes its **size**. Footnote 15 of the chapter refers to Hull & White, who replace $v_n v_i/v_{i-1}$ by
$$v_n\,\frac{v_{i-1} + (v_i - v_{i-1})\,\sigma_{n+1}/\sigma_i}{v_{i-1}}$$
where $\sigma_i$ is the volatility estimated for day $i$ *before* seeing it, and $\sigma_{n+1}$ is today's estimate. If volatility is now twice what it was on day $i$, the day-$i$ move is doubled.

| Method (four-index portfolio, 1-day 99%, \$000s) | VaR | ES |
|---|---|---|
| Equal weights | 422.3 | 669.4 |
| Age-weighted, $\lambda = 0.995$ | 653.5 | 833.2 |
| Volatility-scaled, EWMA $0.94$ per index | 566.5 | 679.5 |

*(The volatility-scaled row is this guide's calculation, with EWMA variances seeded from the first 25 returns. A different seed or decay changes it.)* Unlike the plain methods, volatility scaling can produce losses larger than any in the sample.

### 3.6 Stressed VaR and Stressed ES
Ordinary VaR is low after quiet periods, exactly when risk may be building. For **stressed** measures the institution searches for a **251-day period** (250 scenarios) of extreme stress **for its current portfolio** and uses that window instead.

With 250 scenarios, 1% is $2.5$ observations. Let $c_1 > c_2 > c_3$ be the three worst losses:
$$\text{Stressed VaR}_{99\%} = \frac{c_2 + c_3}{2}, \qquad \text{Stressed ES}_{99\%} = 0.4c_1 + 0.4c_2 + 0.2c_3$$
The ES weights are $1/2.5 = 0.4$, $0.4$ and $0.5/2.5 = 0.2$. Some practitioners instead average only the losses worse than VaR, giving $(c_1 + c_2)/2$ (footnote 4).

---

## 4. Section 22.3 — Model-Building Approach

Also called the **variance–covariance** or parametric approach: assume a distribution, estimate volatilities and correlations, and compute.

### 4.1 Daily Volatilities
Option pricing measures time in years; VaR measures it in days. With 252 trading days,
$$\sigma_{\text{year}} = \sigma_{\text{day}}\sqrt{252} \quad\Longleftrightarrow\quad \sigma_{\text{day}} = \frac{\sigma_{\text{year}}}{\sqrt{252}} \approx 6.3\%\ \text{of}\ \sigma_{\text{year}}$$
For VaR, $\sigma_{\text{day}}$ is **defined** as the standard deviation of the one-day percentage change.

### 4.2 Why the Mean Is Set to Zero
With a 20% expected annual return and 2% daily volatility:

| Horizon | Mean | Standard deviation | Ratio |
|---|---|---|---|
| 1 day | $0.20/252 \approx 0.08\%$ | $2\%$ | $0.04$ |
| 10 days | $0.8\%$ | $2\%\sqrt{10} \approx 6.3\%$ | $0.13$ |

Mean grows with $N$, volatility with $\sqrt{N}$, so the approximation weakens with horizon. At one year (credit or economic capital) you should not ignore the mean.

### 4.3 Single-Asset Case
**Microsoft, \$10 million, daily volatility 2%:** $\sigma_{\Delta P} = 0.02 \times 10{,}000{,}000 = \$200{,}000$.
$$\text{1-day 99\% VaR} = 2.326 \times 200{,}000 = \$465{,}300, \qquad \text{10-day} = 465{,}300\sqrt{10} = \$1{,}471{,}300$$

**AT&T, \$5 million, daily volatility 1%:** $\sigma_{\Delta P} = \$50{,}000$, 1-day VaR $= \$116{,}300$, 10-day VaR $= \$367{,}800$.

### 4.4 Two-Asset Case and Diversification
With correlation $\rho = 0.3$:
$$\sigma_{X+Y} = \sqrt{\sigma_X^2 + \sigma_Y^2 + 2\rho\sigma_X\sigma_Y} = \sqrt{200{,}000^2 + 50{,}000^2 + 2(0.3)(200{,}000)(50{,}000)} = \$220{,}200$$
$$\text{1-day 99\% VaR} = \$512{,}300, \qquad \text{10-day 99\% VaR} = \$1{,}620{,}100$$

**Benefit of diversification:** $(1{,}471{,}300 + 367{,}800) - 1{,}620{,}100 = \mathbf{\$219{,}000}$. It vanishes when $\rho = 1$. In a crisis correlations tend to rise, so part of this benefit can disappear exactly when it is needed.

### 4.5 The Normal ES Formula (Equation 22.1)
If the loss is normal with mean $\mu$ and standard deviation $\sigma$,
$$\boxed{\text{ES} = \mu + \sigma\,\frac{e^{-Y^2/2}}{\sqrt{2\pi}\,(1-X)}} \qquad Y = N^{-1}(X)$$

**Derivation.** Write $L = \mu + \sigma Z$. Then $L > \text{VaR}$ exactly when $Z > Y$, and
$$\mathbb{E}[Z \mid Z > Y] = \frac{1}{1-X}\int_Y^\infty z\,\frac{e^{-z^2/2}}{\sqrt{2\pi}}\,dz = \frac{1}{1-X}\left[-\frac{e^{-z^2/2}}{\sqrt{2\pi}}\right]_Y^\infty = \frac{e^{-Y^2/2}}{\sqrt{2\pi}\,(1-X)} \qquad\blacksquare$$

**Multipliers to memorize (zero mean, in units of $\sigma$):**

| $X$ | VaR multiple $z_X$ | ES multiple | ES / VaR |
|---|---|---|---|
| 90% | 1.2816 | 1.7550 | 1.369 |
| 95% | 1.6449 | 2.0627 | 1.254 |
| 97% | 1.8808 | 2.2681 | 1.206 |
| **97.5%** | 1.9600 | **2.3378** | 1.193 |
| **99%** | **2.3263** | 2.6652 | 1.146 |
| 99.9% | 3.0902 | 3.3671 | 1.090 |

Under normality ES/VaR falls towards 1 as $X \to 1$. For a Pareto-type tail with shape $\xi$ it tends to $1/(1-\xi) > 1$, so the ratio is a quick **fat-tail diagnostic**. In the four-index example ES/VaR is $669.4/422.3 = 1.59$, against $1.146$ for a normal.

**Hull's 10-day 99% ES figures:** Microsoft $\$1{,}687{,}000$; AT&T $\$421{,}400$; combined $\$1{,}856{,}100$. *(With an unrounded $Y$, Microsoft is \$1,685,600; the printed value uses rounded inputs.)*

### 4.6 Horizon Scaling with Autocorrelation
If daily changes have common variance $\sigma^2$ and first-order autocorrelation $\rho$ (so lag-$j$ correlation is $\rho^j$), the $N$-day variance is
$$\sigma^2\left[N + 2(N-1)\rho + 2(N-2)\rho^2 + \cdots + 2\rho^{N-1}\right]$$

| $\rho$ | 10-day multiplier | Understatement by $\sqrt{10} = 3.162$ |
|---|---|---|
| 0 | 3.162 | — |
| 0.05 | 3.308 | 4.6% |
| 0.10 | 3.461 | 9.4% |
| 0.20 | 3.791 | 19.9% |

Positively autocorrelated P&L is typical of illiquid positions marked with stale prices, which is precisely where $\sqrt{N}$ flatters risk.

---

## 5. Section 22.4 — The Linear Model

### 5.1 Setup
With $\alpha_i$ dollars in asset $i$ and one-day returns $\Delta x_i$:
$$\Delta P = \sum_{i=1}^n \alpha_i\,\Delta x_i \tag{22.2}$$
If the $\Delta x_i$ are multivariate normal with zero means, $\Delta P$ is normal with zero mean, so only its standard deviation is needed:
$$\sigma_P^2 = \sum_{i=1}^n\sum_{j=1}^n \rho_{ij}\alpha_i\alpha_j\sigma_i\sigma_j = \sum_i \alpha_i^2\sigma_i^2 + 2\sum_i\sum_{j<i}\rho_{ij}\alpha_i\alpha_j\sigma_i\sigma_j \tag{22.3}$$
In covariance form, with $\text{cov}_{ij} = \sigma_i\sigma_j\rho_{ij}$:
$$\sigma_P^2 = \sum_i\sum_j \text{cov}_{ij}\,\alpha_i\alpha_j = \boldsymbol{\alpha}^\top C\,\boldsymbol{\alpha} \tag{22.4}$$
$$N\text{-day 99\% VaR} = 2.326\,\sigma_P\sqrt{N}$$
Portfolio managers divide by $P^2$ and use weights $w_i = \alpha_i/P$, giving the variance of the portfolio **return**.

**Check on the two-stock case (\$ millions):** $\sigma_P^2 = 10^2(0.02)^2 + 5^2(0.01)^2 + 2(10)(5)(0.3)(0.02)(0.01) = 0.0485$, so $\sigma_P = 0.2202$ and the 10-day VaR is $2.326 \times 0.2202 \times \sqrt{10} = \$1.62$ million, as before.

> **The matrix must be positive semidefinite**, meaning $\mathbf{w}^\top C\,\mathbf{w} \ge 0$ for every $\mathbf{w}$; otherwise some portfolio would have negative variance. Estimating entries over different windows, or overwriting a single correlation in a stress test, can break this. Chapter 23 returns to it.

### 5.2 Four-Index Example (Tables 22.7 and 22.8)

**Correlation matrix:**

| | S&P 500 | FTSE 100 | CAC 40 | Nikkei 225 |
|---|---|---|---|---|
| **S&P 500** | 1 | 0.415 | 0.694 | 0.368 |
| **FTSE 100** | 0.415 | 1 | 0.656 | 0.566 |
| **CAC 40** | 0.694 | 0.656 | 1 | 0.482 |
| **Nikkei 225** | 0.368 | 0.566 | 0.482 | 1 |

**Covariance matrix ($\times 10^{-3}$):**

| | S&P 500 | FTSE 100 | CAC 40 | Nikkei 225 |
|---|---|---|---|---|
| **S&P 500** | 0.275 | 0.094 | 0.177 | 0.080 |
| **FTSE 100** | 0.094 | 0.187 | 0.138 | 0.102 |
| **CAC 40** | 0.177 | 0.138 | 0.237 | 0.097 |
| **Nikkei 225** | 0.080 | 0.102 | 0.097 | 0.173 |

$$\sigma_P^2 = 14{,}406.193 \;\Rightarrow\; \sigma_P = 120.03 \quad (\$000\text{s})$$

| 1-day 99% (\$000s) | Model-building | Historical simulation |
|---|---|---|
| **VaR** | 279.222 | 422.291 |
| **ES** | 319.894 | 669.391 |

**Why so different?** The model reduces 500 days to a variance and imposes a normal tail. The actual scenario losses have skewness $1.79$ and kurtosis $19.2$ (a normal has $0$ and $3$). The worst loss of $922$ is $7.7$ standard deviations, which a normal distribution says essentially never happens.

### 5.3 Handling Interest Rates
You cannot give every bond price its own market variable. Three options, in increasing order of realism:

**(a) Parallel shift with duration.** One market variable, $\Delta y$:
$$\Delta P = -D P\,\Delta y$$
with $D$ the modified duration. Simple, but blind to twists and butterflies.

**(b) Cash-flow mapping.** Take as market variables the **prices of zero-coupon bonds** with standard maturities (1 month, 3 months, 6 months, 1, 2, 5, 7, 10 and 30 years) and map each cash flow to its neighbours.

*Hull's example:* \$1 million Treasury bond, 1.2 years, 6% semiannual coupon.

| Time (years) | Cash flow | Mapped to |
|---|---|---|
| 0.2 | \$30,000 | 1-month and 3-month zeros |
| 0.7 | \$30,000 | 6-month and 1-year zeros |
| 1.2 | \$1,030,000 | 1-year and 2-year zeros |

One mapping (Technical Note 25) preserves **present value** and **variance**: interpolate the zero rate and volatility at the cash-flow date to get PV and $\sigma$, then find the fraction $\theta$ in the shorter bond from
$$\sigma^2 = \theta^2\sigma_1^2 + (1-\theta)^2\sigma_2^2 + 2\rho\,\theta(1-\theta)\sigma_1\sigma_2$$

**(c) Principal components.** A few factors in place of many correlated rates; see Section 22.9.

Historical simulation needs none of this: the full curve can be bootstrapped (Chapter 4) in every scenario.

### 5.4 What the Linear Model Handles Exactly or Nearly So

| Instrument | Decomposition |
|---|---|
| Stocks | $\alpha_i$ directly |
| Bonds | Cash-flow mapping into zeros |
| **FX forward (buy foreign)** | Long foreign zero $+$ short domestic zero, both maturing at $T$ |
| **OIS** | Fixed-rate bond versus floating-rate bond; the floating side is worth its accrued notional at reset, the fixed side is cash-flow mapped |

### 5.5 Options in the Linear Model
Approximate the option portfolio by its delta:
$$\Delta P \approx \delta\,\Delta S, \qquad \Delta x = \frac{\Delta S}{S} \;\Rightarrow\; \Delta P \approx S\delta\,\Delta x \tag{22.5}$$
and with several underlyings
$$\Delta P = \sum_{i=1}^n S_i\delta_i\,\Delta x_i \tag{22.6}$$
So an option position is treated as a stock position worth $\alpha_i = S_i\delta_i$ (its "delta dollars").

**Example 22.1.** Options on Microsoft ($S = \$120$, $\delta = 1{,}000$) and AT&T ($S = \$30$, $\delta = 20{,}000$):
$$\Delta P = 120{,}000\,\Delta x_1 + 600{,}000\,\Delta x_2$$
With volatilities 2% and 1% and $\rho = 0.3$, in thousands of dollars:
$$\sigma_P = \sqrt{(120 \times 0.02)^2 + (600 \times 0.01)^2 + 2(120)(0.02)(600)(0.01)(0.3)} = \mathbf{7.099}$$
The corresponding 1-day 95% VaR is $1.645 \times 7{,}099 = \$11{,}677$.

> **Trap.** A delta-neutral option book has $\alpha_i = 0$ and therefore a *linear VaR of zero*, however large its gamma. That is the motivation for the next section.

---

## 6. Section 22.5 — The Quadratic Model

### 6.1 Why Gamma Bends the Distribution
Gamma measures the curvature of value against the underlying. A symmetric input passed through a curved function gives a **skewed** output (Figures 22.3–22.5):

| Position | Gamma | Shape of $\Delta P$ | Left tail vs. normal | Linear (normal) VaR is… |
|---|---|---|---|---|
| Long call or put | $+$ | Positively skewed | Thinner | **Too high** |
| Short call or put | $-$ | Negatively skewed | Heavier | **Too low** |

```
Figure 22.4 (long call, gamma > 0)       Figure 22.5 (short call, gamma < 0)

 value                    /               value ------.
   |                     /                  |          `.
   |                   /                    |            `.
   |               _.-'                     |              \
   |  _____....--''                         |               \
   +-------------------- S                  +-------------------- S
 equal moves in S: gains exceed losses    equal moves in S: losses exceed gains
```

The errors are not symmetric in consequence: the linear model is **dangerously optimistic** for option sellers.

### 6.2 The Delta–Gamma Approximation
From the Taylor expansion (Appendix to Chapter 19), ignoring the $\Theta\,\Delta t$ term, which is normally small beside worst-case moves:
$$\Delta P = \delta\,\Delta S + \tfrac{1}{2}\gamma(\Delta S)^2$$
Substituting $\Delta S = S\,\Delta x$:
$$\Delta P = S\delta\,\Delta x + \tfrac{1}{2}S^2\gamma(\Delta x)^2 \tag{22.7}$$
For $n$ variables with each instrument depending on only one of them:
$$\Delta P = \sum_{i=1}^n S_i\delta_i\,\Delta x_i + \sum_{i=1}^n \tfrac{1}{2}S_i^2\gamma_i(\Delta x_i)^2$$
and in general, with **cross gammas**,
$$\Delta P = \sum_{i=1}^n S_i\delta_i\,\Delta x_i + \sum_{i=1}^n\sum_{j=1}^n \tfrac{1}{2}S_iS_j\gamma_{ij}\,\Delta x_i\,\Delta x_j, \qquad \gamma_{ij} = \frac{\partial^2 P}{\partial S_i\,\partial S_j} \tag{22.8}$$

> **Two common slips:** the gamma term carries $S^2$, not $S$; and the $\tfrac12$ stays.

### 6.3 Exact Moments (Hull's Footnote 10)
Let $\Delta x \sim N(0, \sigma^2)$, $a = S\delta$ and $b = \tfrac12 S^2\gamma$, so $\Delta P = a\,\Delta x + b\,\Delta x^2$. Normal moments are $\mathbb{E}[\Delta x^2] = \sigma^2$, $\mathbb{E}[\Delta x^4] = 3\sigma^4$, $\mathbb{E}[\Delta x^6] = 15\sigma^6$, and odd moments vanish. Expanding powers:
$$\mathbb{E}[\Delta P] = b\sigma^2 = \tfrac12 S^2\gamma\sigma^2$$
$$\mathbb{E}[(\Delta P)^2] = a^2\sigma^2 + 3b^2\sigma^4 = S^2\delta^2\sigma^2 + \tfrac34 S^4\gamma^2\sigma^4$$
$$\mathbb{E}[(\Delta P)^3] = 9a^2b\,\sigma^4 + 15b^3\sigma^6 = \tfrac92 S^4\delta^2\gamma\sigma^4 + \tfrac{15}{8}S^6\gamma^3\sigma^6$$
The last line uses $3a^2b \cdot 3\sigma^4 + b^3 \cdot 15\sigma^6$. These are Hull's coefficients $0.5$, $0.75$, $4.5$ and $1.875$.

**Multivariate version.** With $\Delta P = \mathbf{a}^\top\Delta\mathbf{x} + \Delta\mathbf{x}^\top B\,\Delta\mathbf{x}$, $\Delta\mathbf{x} \sim N(\mathbf{0}, C)$ and symmetric $B$, the cumulants are
$$\kappa_1 = \text{tr}(BC), \qquad \kappa_2 = \mathbf{a}^\top C\mathbf{a} + 2\,\text{tr}\big((BC)^2\big), \qquad \kappa_3 = 6\,\mathbf{a}^\top CBC\mathbf{a} + 8\,\text{tr}\big((BC)^3\big)$$

### 6.4 The Cornish–Fisher Expansion
Convert the moments into mean, standard deviation and skewness:
$$\mu_P = \mathbb{E}[\Delta P], \qquad \sigma_P^2 = \mathbb{E}[(\Delta P)^2] - \mu_P^2, \qquad \xi_P = \frac{\mathbb{E}[(\Delta P)^3] - 3\,\mathbb{E}[(\Delta P)^2]\mu_P + 2\mu_P^3}{\sigma_P^3}$$
The $q$-quantile of $\Delta P$ is approximately
$$\mu_P + w_q\,\sigma_P, \qquad w_q = z_q + \tfrac16(z_q^2 - 1)\,\xi_P$$
with $z_q = N^{-1}(q)$. For VaR use $q = 1 - X$, so $z_q$ is **negative**, and take minus the result. Adding excess kurtosis $\kappa$ gives the fourth-order version:
$$w_q = z_q + \tfrac16(z_q^2-1)\xi_P + \tfrac1{24}(z_q^3 - 3z_q)\kappa - \tfrac1{36}(2z_q^3 - 5z_q)\xi_P^2$$

**Reading the sign.** At 99%, $z^2 - 1 = 4.41 > 0$. Negative skewness makes $w_q$ more negative, so VaR rises.

**Worked case (Question 22.12's portfolio):** $\delta = -30$, $\gamma = -5$, $S = 20$, $\sigma = 1\%$.

| Quantity | Value |
|---|---|
| $\mu_P$ | $-0.1000$ |
| $\mathbb{E}[(\Delta P)^2]$ | $36.0300$ |
| $\mathbb{E}[(\Delta P)^3]$ | $-32.4150$ |
| $\sigma_P$ | $6.0017$ |
| $\xi_P$ | $-0.09995$ |
| $w_{0.01}$ | $-2.3998$ |

| 1-day VaR | Linear | Cornish–Fisher | Exact quadratic |
|---|---|---|---|
| 95% | 9.869 | 10.142 | 10.140 |
| 99% | 13.958 | 14.503 | 14.499 |

"Exact" solves $\Pr(a\,\Delta x + b\,\Delta x^2 < -V) = 1 - X$ using the roots of the quadratic. Three-moment Cornish–Fisher is excellent here because skewness is small.

**Where it fails.** If delta is near zero, $\Delta P$ is close to a scaled $\chi^2$ with $|\xi_P|$ approaching $2\sqrt2 = 2.83$, and the expansion can even stop being monotonic in $q$. For delta-hedged books use the exact method or simulation.

---

## 7. Section 22.6 — Monte Carlo Simulation

### 7.1 The Algorithm
1. Value the portfolio today.
2. Sample once from the multivariate normal distribution of the $\Delta x_i$.
3. Convert to end-of-day values of the market variables.
4. **Revalue** the portfolio.
5. Subtract Step 1 from Step 4 to get one sample of $\Delta P$.
6. Repeat many times to build the distribution.

With 5,000 trials, the 1-day 99% VaR is the **50th worst** outcome and the 95% VaR the **250th worst**. ES is the average of those worst outcomes.

### 7.2 Correlated Normals by Cholesky (Section 21.6)
Factor $C = AA^\top$ with $A$ lower triangular. If $\boldsymbol\varepsilon$ is a vector of independent standard normals, $\Delta\mathbf{x} = A\boldsymbol\varepsilon$ has covariance $A\,\mathbb{E}[\boldsymbol\varepsilon\boldsymbol\varepsilon^\top]A^\top = C$. For two variables:
$$\Delta x_1 = \sigma_1\varepsilon_1, \qquad \Delta x_2 = \sigma_2\left(\rho\,\varepsilon_1 + \sqrt{1-\rho^2}\,\varepsilon_2\right)$$

### 7.3 Full Revaluation versus Partial Simulation

| | Full | Partial (delta–gamma) |
|---|---|---|
| Step 4 | Reprice every instrument | Plug $\Delta x_i$ into eq. (22.8) |
| Cost | Very high (hundreds of thousands of instruments) | Tiny |
| Weakness | Speed | Wrong for large moves, barriers, near-expiry options |

**Question 22.19 shows the gap.** For a short call plus a short put, 1-day 99% VaR is 1.210 (full) against 1.212 (partial): no meaningful difference. With direct 10-day shocks it is 4.25 against 4.32, because gamma itself changes over large moves. Delta-only gives 3.61.

### 7.4 Sampling Error
Applying the quantile standard error from Section 3.3 to 5,000 normal trials gives $0.053\sigma$, or about **2.3% of the 99% VaR**. Error falls like $1/\sqrt{\text{trials}}$. Useful variance reduction: antithetic and stratified sampling, or importance sampling driven by the delta–gamma approximation (Glasserman, Heidelberger & Shahabuddin).

Monte Carlo is not tied to the normal distribution. Steps 2–3 can use Student-$t$ shocks, copulas or stochastic volatility. The normal is a convenience, not a requirement.

---

## 8. Section 22.7 — Comparison of Approaches

| | Historical simulation | Linear model-building | Monte Carlo |
|---|---|---|---|
| **Distribution** | Whatever happened | Multivariate normal | Any you can simulate |
| **Options** | Yes, full revaluation | Poor | Yes |
| **Speed** | Slow | Very fast | Slowest |
| **Cash-flow mapping** | Not needed | Needed | Not with full revaluation |
| **Volatility updating** | Awkward (but see Hull–White 1998) | Natural (Chapter 23) | Natural |
| **Correlation** | Captured implicitly, including in the tail | One matrix | One matrix or copula |
| **Main blind spot** | Anything absent from the window | Fat tails, gamma | Model specification |
| **Best for** | Large mixed trading books | Long/short portfolios without options | Option-heavy books |

**Practical judgment.** Historical simulation dominates at large banks because it is easy to explain and needs no joint distribution. Its hidden assumption is that the last two years contain a fair sample of tomorrow. In this example a window ending in January 2020 would have contained no March 2020.

---

## 9. Section 22.8 — Back Testing

### 9.1 The Idea
Compare each day's loss with the VaR that *would have been* forecast for that day. Losses beyond VaR are **exceptions**. For a 99% VaR you expect about 1% of days. Hull's rule of thumb: around 1% is reassuring; 7% means the methodology is suspect.

Two versions of "loss" are used: **hypothetical** P&L (portfolio frozen) tests the model; **actual** P&L (including intraday trading) tests the whole process.

Hull notes that **ES is harder to back test than VaR**. An exception is a yes/no event; ES concerns the *size* of a handful of rare losses. See Section 11.5.

### 9.2 The Binomial Test
If the model is right and exceptions are independent, the number $m$ in $n$ days is binomial with $p = 1 - X$:
$$\Pr(m \ge k) = \sum_{j=k}^n \binom{n}{j}p^j(1-p)^{n-j}$$
For $n = 250$, $p = 0.01$ (expected $2.5$):

| $k$ | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|
| $\Pr(m \ge k)$ | 45.7% | 24.2% | 10.8% | 4.1% | 1.4% | 0.40% | 0.03% |

Six or more exceptions reject the model at the 5% level (one-tailed).

### 9.3 Kupiec's Proportion-of-Failures (POF) Test
A two-sided likelihood ratio test:
$$LR_{\text{POF}} = -2\ln\left[(1-p)^{n-m}p^m\right] + 2\ln\left[(1-m/n)^{n-m}(m/n)^m\right] \;\sim\; \chi^2_1$$
Reject at 5% if $LR > 3.84$. For $n = 250$, $p = 0.01$:

| $m$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| $LR$ | **5.03** | 1.18 | 0.11 | 0.09 | 0.77 | 1.96 | 3.56 | **5.50** | **7.73** | **12.96** |

Accept for $1 \le m \le 6$. Zero exceptions also rejects: a VaR that is never breached is too conservative and wastes capital.

### 9.4 Basel Traffic Lights
Based on 250 days of 1-day 99% VaR:

| Zone | Exceptions | 1996-framework multiplier $k$ | Cumulative probability if model is correct |
|---|---|---|---|
| **Green** | 0–4 | 3.00 | 89.2% |
| **Yellow** | 5 / 6 / 7 / 8 / 9 | 3.40 / 3.50 / 3.65 / 3.75 / 3.85 | 95.9% up to 99.97% |
| **Red** | 10 or more | 4.00 | above 99.97% |

**Low power is the real problem.** If true coverage is only 98% (twice the intended exception rate), the bank still lands in green 43.9% of the time and reaches red only 3.0% of the time. One year of data cannot reliably separate a good 99% model from a mediocre one.

### 9.5 Bunching: Christoffersen's Independence Test
A model may have the right *number* of exceptions but all in one week, meaning it reacts too slowly to volatility. Let $n_{ij}$ count days in state $j$ following state $i$ (1 = exception), and define
$$\pi_{01} = \frac{n_{01}}{n_{00}+n_{01}}, \qquad \pi_{11} = \frac{n_{11}}{n_{10}+n_{11}}, \qquad \pi = \frac{n_{01}+n_{11}}{n_{00}+n_{01}+n_{10}+n_{11}}$$
$$LR_{\text{ind}} = -2\ln\left[(1-\pi)^{n_{00}+n_{10}}\pi^{n_{01}+n_{11}}\right] + 2\ln\left[(1-\pi_{01})^{n_{00}}\pi_{01}^{n_{01}}(1-\pi_{11})^{n_{10}}\pi_{11}^{n_{11}}\right] \sim \chi^2_1$$
**Conditional coverage** combines both: $LR_{\text{cc}} = LR_{\text{POF}} + LR_{\text{ind}} \sim \chi^2_2$, with 5% critical value $5.99$.

### 9.6 A Real Back Test on the Four-Index Portfolio
Using Hull's data: each day from 251 to 500 is forecast from information up to the previous day (250-day windows, or EWMA with $\lambda = 0.94$ applied to portfolio P&L). The portfolio is held at its July 2020 weights throughout.

| 99% VaR model | Exceptions in 250 days | $LR_{\text{POF}}$ | Basel zone | $LR_{\text{ind}}$ |
|---|---|---|---|---|
| Historical simulation | 6 | 3.56 (not rejected) | Yellow | 0.30 |
| Normal, rolling | 16 | 33.15 (rejected) | Red | 3.04 |
| Normal, EWMA | 10 | 12.96 (rejected) | Red | 0.71 |

**The lesson is in the dates.** Five of the six historical-simulation exceptions fall on days 415, 417, 424, 427 and 429, within a 15-day stretch around March 2020. Yet Christoffersen's test sees nothing, because it only looks at *consecutive* days. Always plot the exceptions; tests that use the durations between exceptions detect this kind of clustering better.

---

## 10. Section 22.9 — Principal Components Analysis

### 10.1 The Idea
Eight Treasury rates are highly correlated, so they do not represent eight separate risks. PCA finds uncorrelated factors, ordered by importance.

**Mathematically:** let $C$ be the covariance matrix of daily rate changes. Solve $C\mathbf{v}_k = \lambda_k\mathbf{v}_k$. Then:
- the **factor loadings** are the eigenvectors $\mathbf{v}_k$, scaled so their squares sum to 1;
- the **factor scores** are the projections $f_k = \mathbf{v}_k^\top\Delta\mathbf{y}$;
- the standard deviation of score $k$ is $\sqrt{\lambda_k}$, and scores are uncorrelated;
- $\sum_k\lambda_k = \text{tr}(C)$, so the factor variances add up to total variance;
- signs are arbitrary: flipping a whole column changes nothing.

### 10.2 Hull's Results (2,631 Daily Observations, 2010–2020)

**Table 22.9 — Factor loadings:**

| Maturity | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 |
|---|---|---|---|---|---|---|---|---|
| 1yr | 0.083 | −0.242 | 0.685 | −0.682 | −0.006 | −0.025 | −0.021 | −0.004 |
| 2yr | 0.210 | −0.465 | 0.376 | 0.574 | −0.517 | −0.031 | 0.011 | −0.008 |
| 3yr | 0.286 | −0.467 | 0.006 | 0.185 | 0.728 | 0.347 | 0.106 | −0.074 |
| 5yr | 0.386 | −0.315 | −0.332 | −0.145 | 0.061 | −0.604 | −0.348 | 0.361 |
| 7yr | 0.430 | −0.099 | −0.349 | −0.265 | −0.266 | −0.008 | 0.263 | −0.688 |
| 10yr | 0.428 | 0.119 | −0.153 | −0.172 | −0.269 | 0.515 | 0.254 | 0.589 |
| 20yr | 0.426 | 0.394 | 0.172 | 0.099 | 0.027 | 0.244 | −0.722 | −0.205 |
| 30yr | 0.411 | 0.478 | 0.323 | 0.204 | 0.234 | −0.434 | 0.461 | 0.036 |

**Table 22.10 — Standard deviation of factor scores (basis points), with variance shares:**

| | PC1 | PC2 | PC3 | PC4 | PC5 | PC6 | PC7 | PC8 |
|---|---|---|---|---|---|---|---|---|
| **Std. dev.** | 11.54 | 3.55 | 1.78 | 1.25 | 0.91 | 0.69 | 0.62 | 0.57 |
| **Share** | 87.3% | 8.3% | 2.1% | 1.0% | 0.5% | 0.3% | 0.3% | 0.2% |
| **Cumulative** | 87.3% | 95.6% | 97.7% | 98.7% | 99.2% | 99.5% | 99.8% | 100% |

Total variance: $11.54^2 + 3.55^2 + \cdots + 0.57^2 = 152.5$.

### 10.3 Interpreting the Factors (Figure 22.6)

| Factor | Pattern | Market name |
|---|---|---|
| **PC1** | All loadings positive | **Level** (roughly parallel shift, though the 1-year moves far less) |
| **PC2** | Negative to 7 years, positive from 10 | **Slope** or twist |
| **PC3** | Positive at both ends, negative in the middle | **Curvature**, bowing or butterfly |

A one-standard-deviation move in PC1 raises the 1-year rate by $0.083 \times 11.54 = 0.96$ bp and the 2-year by $0.210 \times 11.54 = 2.42$ bp. The weak 1-year response reflects short rates pinned near zero for much of 2010–2020.

### 10.4 VaR with Principal Components
**Table 22.11** (\$ millions per 1 bp rise):

| 2yr | 3yr | 5yr | 7yr | 10yr |
|---|---|---|---|---|
| +10 | +4 | −8 | −7 | +2 |

Exposure to a factor $=$ sum over maturities of (rate exposure) $\times$ (loading):
$$\text{PC1: } 10(0.210) + 4(0.286) - 8(0.386) - 7(0.430) + 2(0.428) = -1.99$$
$$\text{PC2: } 10(-0.465) + 4(-0.467) - 8(-0.315) - 7(-0.099) + 2(0.119) = -3.06$$
$$\Delta P \approx -1.99f_1 - 3.06f_2$$
Because scores are uncorrelated, there are no cross terms:
$$\sigma_P = \sqrt{1.99^2(11.54)^2 + 3.06^2(3.55)^2} = 25.45, \qquad \text{1-day 99\% VaR} = 25.45 \times 2.326 = \mathbf{\$59.2\text{ million}}$$

> **Rounding.** The three-decimal loadings give $-2.00$ and $-3.07$; Hull's $-1.99$ and $-3.06$ come from the unrounded eigenvectors in his PCA workbook ($-1.9940$ and $-3.0631$).

### 10.5 How Many Factors Are Enough?

| Factors used | Share of rate variance | $\sigma_P$ | 1-day 99% VaR (\$ millions) |
|---|---|---|---|
| 1 | 87.3% | 23.02 | 53.5 |
| 2 | 95.6% | 25.45 | 59.2 |
| 3 | 97.7% | 29.67 | **69.0** |
| All 8 | 100% | 32.23 | 75.0 |

**Key insight:** PC3 explains 2.1% of the variance *of rates* but raises *this portfolio's* VaR by 17%. The portfolio is long the front and short the belly, so it is a curve trade with a PC3 exposure of $+8.58$. Variance explained in the market is not variance explained in your book. A pure parallel-shift model is worse still: the exposures sum to just $+1$, making the portfolio look almost hedged.

### 10.6 Hedging with Principal Components
To neutralize PC1 and PC2, add rate exposures $x$ (2-year) and $y$ (10-year) solving
$$0.210x + 0.428y = 1.994, \qquad -0.465x + 0.119y = 3.063$$
giving $x = -4.79$ and $y = +7.01$ (\$ millions per bp). The PC3 exposure falls from $8.58$ to $5.71$, and the three-factor standard deviation drops from \$29.7 million to $5.71 \times 1.78 = \$10.2$ million. A third instrument would remove PC3 as well.

### 10.7 Practical Notes
- PCA works for any group of **closely correlated** variables: equity indices, volatility surfaces, commodity curves. The higher the correlation, the fewer factors needed.
- For VaR it may be more appropriate to run PCA on **percentage** changes, since VaR models usually express $\Delta P$ in returns.
- PCA on correlations and PCA on covariances give different factors. Covariance PCA lets the most volatile maturities dominate.
- Loadings drift. Re-estimate them, and keep signs consistent from one run to the next.

---

## 11. Advanced Quantitative Extensions & Practitioner Topics

### 11.1 VaR Fails Subadditivity; Expected Shortfall Is Coherent

#### (a) Explicit counterexample
Two **independent** bonds, each losing 100 with probability 4% and 0 otherwise. Use $X = 95\%$.

- **Each bond alone:** $\Pr(L_i = 0) = 0.96 \ge 0.95$, so $\text{VaR}(L_i) = 0$.
- **Together:** $\Pr(L_1 + L_2 = 0) = 0.96^2 = 0.9216 < 0.95$, so $\text{VaR}(L_1 + L_2) = 100$.

$$\text{VaR}(L_1 + L_2) = 100 \;>\; 0 = \text{VaR}(L_1) + \text{VaR}(L_2)$$

VaR says diversifying *created* risk, and that a bank could hide it by holding the bonds in two subsidiaries.

**ES on the same bonds.** The worst 5% of outcomes for one bond is 4% at 100 and 1% at 0:
$$\text{ES}(L_i) = \frac{0.04(100) + 0.01(0)}{0.05} = 80$$
For the pair, $\Pr(200) = 0.0016$ and $\Pr(100) = 0.0768$, so the worst 5% is $0.0016$ at 200 and $0.0484$ at 100:
$$\text{ES}(L_1 + L_2) = \frac{0.0016(200) + 0.0484(100)}{0.05} = 103.2 \;\le\; 160$$
ES correctly reports a diversification benefit. Short, deep out-of-the-money digital options on independent underlyings behave in exactly the same way.

#### (b) The Acerbi–Tasche representation
$$\boxed{\text{ES}_\alpha(L) = \frac{1}{1-\alpha}\int_\alpha^1 \text{VaR}_u(L)\,du}$$
This is the general definition of ES. To see that it matches the conditional expectation when $L$ is continuous, write $L = F_L^{-1}(U)$ with $U$ uniform. Then $L > \text{VaR}_\alpha$ is the event $U > \alpha$, and $\mathbb{E}[F_L^{-1}(U)\mid U > \alpha]$ is the right-hand side.

#### (c) Proof that ES is coherent
**Monotonicity, translation invariance, homogeneity.** Each quantile $\text{VaR}_u$ has these three properties, and integrating over $u$ with positive weights preserves them.

**Subadditivity.** First show that
$$\text{ES}_\alpha(L) = \max_{Z \in \mathcal{Z}}\ \mathbb{E}[ZL], \qquad \mathcal{Z} = \left\{Z : 0 \le Z \le \tfrac{1}{1-\alpha},\ \mathbb{E}[Z] = 1\right\}$$

*Step 1 (a maximizer).* Let $v = \text{VaR}_\alpha(L)$ and define
$$Z^* = \frac{1}{1-\alpha}\left(\mathbf{1}_{\{L > v\}} + \theta\,\mathbf{1}_{\{L = v\}}\right)$$
choosing $\theta \in [0,1]$ so that $\mathbb{E}[Z^*] = 1$ (set $\theta = 0$ if $\Pr(L = v) = 0$). Such a $\theta$ exists because $\Pr(L > v) \le 1 - \alpha \le \Pr(L \ge v)$. $Z^*$ puts weight on exactly the worst $1-\alpha$ of probability, splitting an atom at $v$ if necessary, so $\mathbb{E}[Z^*L] = \text{ES}_\alpha(L)$.

*Step 2 (nothing beats it).* For any $Z \in \mathcal{Z}$, since $\mathbb{E}[Z^* - Z] = 0$,
$$\mathbb{E}[Z^*L] - \mathbb{E}[ZL] = \mathbb{E}\left[(Z^* - Z)(L - v)\right] \ge 0$$
because when $L > v$, $Z^*$ is at its upper bound so $Z^* - Z \ge 0$; when $L < v$, $Z^* = 0$ so $Z^* - Z \le 0$; and when $L = v$ the product is zero.

*Step 3 (conclude).*
$$\text{ES}_\alpha(L_1 + L_2) = \max_{Z\in\mathcal{Z}}\left(\mathbb{E}[ZL_1] + \mathbb{E}[ZL_2]\right) \le \max_{Z\in\mathcal{Z}}\mathbb{E}[ZL_1] + \max_{Z\in\mathcal{Z}}\mathbb{E}[ZL_2] = \text{ES}_\alpha(L_1) + \text{ES}_\alpha(L_2) \qquad\blacksquare$$

**Intuition.** ES is the worst expected loss over a set of stressed probability measures. One stress scenario for the whole portfolio cannot hurt more than letting each part choose its own worst scenario. VaR has no such representation.

#### (d) Rockafellar–Uryasev: ES as an optimization
$$\text{ES}_\alpha(L) = \min_{c}\left\{c + \frac{1}{1-\alpha}\mathbb{E}\left[(L-c)^+\right]\right\}$$
and the minimizer is $c = \text{VaR}_\alpha(L)$. The objective is convex in $c$ and, for linear portfolios, in the weights. Minimizing ES over historical scenarios is therefore a **linear program**, while minimizing VaR is non-convex with many local minima.

### 11.2 Marginal, Incremental and Component Risk (Euler Allocation)

#### (a) Euler's theorem
Let $L = \sum_i w_iL_i$. Both VaR and ES satisfy $\varrho(\lambda\mathbf{w}) = \lambda\varrho(\mathbf{w})$. Differentiating with respect to $\lambda$ and setting $\lambda = 1$:
$$\boxed{\sum_i w_i\frac{\partial\varrho}{\partial w_i} = \varrho(\mathbf{w})}$$

| Measure | Definition | Question answered |
|---|---|---|
| **Marginal** | $\partial\varrho/\partial w_i$ | Effect of a tiny increase in position $i$ |
| **Component** | $w_i\,\partial\varrho/\partial w_i$ | Share of total risk; **adds up exactly** |
| **Incremental** | $\varrho(\text{with } i) - \varrho(\text{without } i)$ | Effect of removing position $i$ entirely; does not add up |

#### (b) The derivatives
For continuous losses with suitable regularity:
$$\frac{\partial\text{VaR}_\alpha}{\partial w_i} = \mathbb{E}\left[L_i \mid L = \text{VaR}_\alpha(L)\right], \qquad \frac{\partial\text{ES}_\alpha}{\partial w_i} = \mathbb{E}\left[L_i \mid L \ge \text{VaR}_\alpha(L)\right]$$

**Proof for ES.** By Rockafellar–Uryasev, $\text{ES} = \min_c G(c, \mathbf{w})$ with $G = c + \frac{1}{1-\alpha}\mathbb{E}[(\sum_j w_jL_j - c)^+]$. By the envelope theorem, differentiate only the explicit dependence on $w_i$, at $c = \text{VaR}_\alpha$:
$$\frac{\partial\text{ES}}{\partial w_i} = \frac{1}{1-\alpha}\mathbb{E}\left[L_i\,\mathbf{1}_{\{L \ge \text{VaR}_\alpha\}}\right] = \mathbb{E}\left[L_i \mid L \ge \text{VaR}_\alpha\right] \qquad\blacksquare$$

**Proof for VaR.** From $\text{ES}_\alpha = \frac{1}{1-\alpha}\int_\alpha^1\text{VaR}_u\,du$ we get $\text{VaR}_\alpha = -\frac{d}{d\alpha}\left[(1-\alpha)\text{ES}_\alpha\right]$. Apply the same operation to $(1-\alpha)\,\partial\text{ES}_\alpha/\partial w_i = \mathbb{E}[L_i\mathbf{1}_{\{L \ge \text{VaR}_\alpha\}}]$. Moving $\alpha$ slightly removes the slice of outcomes at $L = \text{VaR}_\alpha$, which leaves $\mathbb{E}[L_i\mid L = \text{VaR}_\alpha]$. $\blacksquare$

**In the linear model** $\text{VaR} = z_X\sqrt{\boldsymbol\alpha^\top C\boldsymbol\alpha}$, so
$$\text{Component VaR}_i = z_X\,\frac{\alpha_i(C\boldsymbol\alpha)_i}{\sigma_P} = \text{VaR}_i^{\text{standalone}} \times \text{corr}(\Delta x_i, \Delta P) \quad (\alpha_i > 0)$$

#### (c) Worked example 1: Microsoft and AT&T (10-day 99%)

| | Standalone | Component | Share |
|---|---|---|---|
| Microsoft | \$1,471,312 | \$1,436,389 | 88.7% |
| AT&T | \$367,828 | \$183,724 | 11.3% |
| **Total** | \$1,839,139 | **\$1,620,114** | 100% |

AT&T is one third of the money but 11% of the risk.

#### (d) Worked example 2: the four-index portfolio (1-day 99%, \$000s)

| | Standalone VaR | Component VaR (model) | Incremental VaR (model) | Component ES (historical) |
|---|---|---|---|---|
| S&P 500 | 154.3 | 133.3 | 114.0 | 329.6 |
| FTSE 100 | 95.4 | 74.4 | 65.8 | 205.8 |
| CAC 40 | 35.8 | 30.1 | 29.4 | 70.9 |
| Nikkei 225 | 61.2 | 41.4 | 37.2 | 63.0 |
| **Sum** | 346.7 | **279.2** | 246.3 | **669.4** |

Component columns add to the portfolio total; the others do not. Historical component ES is each index's average loss **over the same five worst scenarios**. Historical component VaR relies on a single scenario (number 482) and is very noisy, a practical reason to allocate capital with ES.

### 11.3 Extreme Value Theory: Peaks Over Threshold

**Problem.** With 500 scenarios you cannot read off a 99.9% VaR: it would be "half" of the worst observation. EVT supplies a *theoretically justified* shape for the tail.

**Theorem (Pickands–Balkema–de Haan).** For a wide class of distributions, as the threshold $u$ rises, the excess $L - u$ given $L > u$ converges to the **generalized Pareto distribution (GPD)**:
$$\Pr(L - u \le y \mid L > u) \approx 1 - \left(1 + \xi\,\frac{y}{\beta}\right)^{-1/\xi}$$

| Shape $\xi$ | Tail | Examples |
|---|---|---|
| $\xi > 0$ | Power law; moments of order $1/\xi$ and above are infinite | Student-$t$ ($\xi = 1/\nu$), most financial data |
| $\xi = 0$ | Exponential | Normal, lognormal |
| $\xi < 0$ | Finite endpoint | Uniform |

**Estimation.** Choose $u$ near the 95th percentile, take the $n_u$ excesses $y_i$, and maximize
$$\ln\mathcal{L}(\xi,\beta) = -n_u\ln\beta - \left(\frac1\xi + 1\right)\sum_{i=1}^{n_u}\ln\left(1 + \frac{\xi y_i}{\beta}\right)$$

**Tail formulas.** Since $\Pr(L > x) = \frac{n_u}{n}\left(1 + \xi\frac{x-u}{\beta}\right)^{-1/\xi}$, inverting gives
$$\boxed{\text{VaR}_X = u + \frac\beta\xi\left\{\left[\frac{n}{n_u}(1-X)\right]^{-\xi} - 1\right\}, \qquad \text{ES}_X = \frac{\text{VaR}_X + \beta - \xi u}{1-\xi}\quad(\xi < 1)}$$

**Applied to the four-index losses (\$000s).** Threshold $u = 156.458$ (the 26th largest loss), $n_u = 25$, $\hat\xi = 0.299$, $\hat\beta = 120.36$:
$$\text{VaR}_{99\%} = 156.458 + \frac{120.36}{0.299}\left[(20 \times 0.01)^{-0.299} - 1\right] = 405.2$$

| | 99% VaR | 99% ES | 99.9% VaR | 99.9% ES |
|---|---|---|---|---|
| Normal model | 279.2 | 319.9 | 370.9 | 404.1 |
| Historical simulation | 422.3 | 669.4 | not available | not available |
| **EVT, $n_u = 25$** | 405.2 | 683.1 | **1,050.5** | **1,603.6** |

**Sensitivity to the threshold is the honest error bar:**

| $n_u$ | $u$ | $\hat\xi$ | 99% VaR | 99.9% VaR | 99.9% ES |
|---|---|---|---|---|---|
| 25 | 156.5 | 0.299 | 405.2 | 1,050.5 | 1,603.6 |
| 30 | 142.8 | 0.384 | 396.8 | 1,123.0 | 1,894.8 |
| 40 | 116.1 | 0.361 | 398.0 | 1,089.5 | 1,781.0 |
| 50 | 106.3 | 0.509 | 390.8 | 1,309.3 | 2,688.8 |

The 99% VaR is stable; the 99.9% ES is not. EVT disciplines extrapolation but cannot create information. It also assumes independent observations, which clustered March 2020 losses violate; McNeil & Frey fit the GPD to GARCH-standardized residuals instead.

### 11.4 FRTB: The Expected Shortfall Architecture

#### (a) Why 97.5% ES replaced 99% VaR
1. **Tail sensitivity:** ES sees the losses in Figure 22.2; VaR does not.
2. **Coherence:** diversification is treated consistently.
3. **Calibration:** 97.5% was picked so that capital is almost unchanged under normality.

$$\text{VaR}_{99\%} = 2.3263\sigma \qquad\text{vs.}\qquad \text{ES}_{97.5\%} = 2.3378\sigma \qquad (\text{ratio } 1.0049)$$

For fatter tails ES is larger. Student-$t$ losses scaled to **unit variance**:

| Distribution | 99% VaR | 97.5% ES | Ratio |
|---|---|---|---|
| Normal | 2.326 | 2.338 | 1.005 |
| $t_{10}$ | 2.472 | 2.521 | 1.020 |
| $t_5$ | 2.606 | 2.728 | 1.047 |
| $t_4$ | 2.649 | 2.824 | 1.066 |
| $t_3$ | 2.622 | 2.910 | 1.110 |

#### (b) Liquidity horizons
A 10-day horizon is unrealistic for exotic credit. Each risk factor gets a horizon reflecting the time needed to exit or hedge in stressed markets:

| $j$ | $LH_j$ (days) | Typical risk factors |
|---|---|---|
| 1 | 10 | Major-currency rates, large-cap equity prices, major FX pairs |
| 2 | 20 | Other rates, small-cap equity prices, large-cap equity volatility |
| 3 | 40 | Investment-grade corporate credit spreads, FX volatility |
| 4 | 60 | High-yield credit spreads, small-cap equity volatility, other commodities |
| 5 | 120 | Credit spread volatility, structured credit |

#### (c) The waterfall
Let $\text{ES}_1$ be the 10-day 97.5% ES with **all** factors shocked, and $\text{ES}_j$ the 10-day ES with only factors of horizon $LH_j$ **or longer** shocked:
$$\boxed{\text{ES} = \sqrt{\text{ES}_1^2 + \sum_{j=2}^5\left(\text{ES}_j\sqrt{\frac{LH_j - LH_{j-1}}{10}}\right)^2}}$$
This is the shorthand $\sqrt{\sum_j (LH_j - LH_{j-1})\,\text{ES}_j^2}$ (with $LH_0 = 0$) when each $\text{ES}_j$ is a **one-day** figure. With 10-day figures you must divide by the 10-day base as shown.

**Why it works.** For days 1–10 everything is at risk. By day 10 the liquid factors have been hedged, so days 11–20 carry only the rest, and so on. If the periods are independent, variances add.

**Example.** $\text{ES}_1,\dots,\text{ES}_5 = 50, 30, 20, 10, 5$:

| $j$ | $\text{ES}_j$ | $(LH_j - LH_{j-1})/10$ | Contribution $\text{ES}_j^2 \times$ factor |
|---|---|---|---|
| 1 | 50 | 1 | 2,500 |
| 2 | 30 | 1 | 900 |
| 3 | 20 | 2 | 800 |
| 4 | 10 | 2 | 200 |
| 5 | 5 | 6 | 150 |
| | | **Sum** | **4,550** |

$\text{ES} = \sqrt{4{,}550} = \mathbf{67.5}$, against 50 with no liquidity adjustment and $50\sqrt{12} = 173.2$ if everything had a 120-day horizon.

#### (d) The rest of the machine
- **Stress calibration.** ES must reflect a stressed period. Since many factors lack long histories, a *reduced set* $R$ is used and scaled: $\text{ES} = \text{ES}_{R,S} \times \text{ES}_{F,C}/\text{ES}_{R,C}$ ($F$ = full set, $S$ = stressed period, $C$ = current period).
- **Limited diversification.** Modellable capital averages the all-in ES and the sum of standalone ES by risk class, with weight 0.5 each. Even with a coherent measure, regulators do not fully trust cross-asset correlations.
- **Non-modellable risk factors** (too few real price observations) and **default risk** are capitalized separately; default risk uses 1-year 99.9% VaR.
- **Desk-level approval.** Desks must pass P&L attribution and back tests: more than 12 exceptions at 99%, or more than 30 at 97.5%, in 12 months sends a desk to the standardized approach.
- **The irony:** back testing is still done on **VaR**, for the reason in the next section. Implementation dates and details vary by jurisdiction, so check the local rule.

### 11.5 Back Testing Expected Shortfall: The Elicitability Debate

#### (a) Elicitability
A statistic is **elicitable** if it is the unique minimizer of an expected scoring function, so rival forecasts can be ranked by average score. The mean is elicited by squared error. VaR is elicited by the quantile ("pinball") loss:
$$S(v, L) = \left(\mathbf{1}_{\{L \le v\}} - \alpha\right)(v - L)$$

**ES is not elicitable (Weber 2006; Gneiting 2011).** A necessary condition is **convex level sets**: if two distributions share the same value $c$, any mixture must also give $c$. ES violates this. Take $\alpha = 50\%$:

| Distribution | Outcomes | $\text{ES}_{50\%}$ |
|---|---|---|
| $F_1$ | 1 with certainty | 1 |
| $F_2$ | 0 with probability 0.75; 2 with probability 0.25 | $0.25(2)/0.5 = 1$ |
| $\frac12F_1 + \frac12F_2$ | 0 (0.375), 1 (0.5), 2 (0.125) | $[0.125(2) + 0.375(1)]/0.5 = \mathbf{1.25}$ |

The mixture's ES is $1.25$, not $1$. $\blacksquare$

#### (b) Fissler–Ziegel (2016): the pair is jointly elicitable
VaR and ES *together* can be scored. One member of the family, for positive ES, is
$$S(v, e, L) = \frac{\mathbf{1}_{\{L > v\}}(L - v)}{(1-\alpha)\,e} + \frac{v}{e} + \ln e - 1$$
Its expectation is minimized at $v = \text{VaR}_\alpha$, $e = \text{ES}_\alpha$. Simulation check with one million standard normal losses at 97.5% (truth: $v = 1.960$, $e = 2.338$):

| Forecast error $(v, e)$ | $(0, 0)$ | $(+0.1, 0)$ | $(-0.1, 0)$ | $(0, +0.1)$ | $(0, -0.1)$ |
|---|---|---|---|---|---|
| Average score | **0.85006** | 0.85466 | 0.85538 | 0.85089 | 0.85106 |

#### (c) Acerbi–Szekely (2014): testing without elicitability
Elicitability is needed to **rank** models, not to **test** one. Because $\mathbb{E}[L\,\mathbf{1}_{\{L > \text{VaR}\}}] = (1-\alpha)\,\text{ES}$, define
$$Z_2 = 1 - \frac{1}{T(1-\alpha)}\sum_{t=1}^T\frac{L_t\,\mathbf{1}_{\{L_t > \text{VaR}_t\}}}{\text{ES}_t}$$
If the model is right, $\mathbb{E}[Z_2] = 0$; **negative** values mean risk is understated. $Z_2$ responds to both the number and the size of exceptions. Critical values come from simulation, but are remarkably stable across distributions: about $-0.70$ at 5% for $T = 250$ and $\alpha = 97.5\%$.

**Simulated power when the bank assumes $N(0,1)$ (5% test, $T = 250$):**

| True losses | Mean $Z_2$ | Rejection rate |
|---|---|---|
| $N(0,1)$ | 0.00 | 5% |
| Normal with $\sigma = 1.2$ | −1.15 | 77% |
| $t_5$, unscaled | −1.60 | 89% |
| $t_5$, scaled to unit variance | −0.20 | 16% |
| $t_3$, scaled to unit variance | −0.13 | 14% |

Getting volatility wrong is detected easily. Getting only the *tail shape* wrong is almost invisible in one year of data.

#### (d) Where the debate ended up

| Claim | Verdict |
|---|---|
| "ES cannot be back tested because it is not elicitable" | False: absolute tests exist |
| "ES forecasts cannot be compared" | True for ES alone; false for the pair (VaR, ES) |
| "VaR back tests are enough" | They check frequency, not severity |
| "ES needs more data than VaR for the same precision" | True, especially with fat tails |

---

## 12. Complete Worked Solutions to All Practice Questions (22.1–22.20)

All numerical answers were computed in Python with unrounded normal percentiles ($z_{0.99} = 2.326348$, $z_{0.95} = 1.644854$, $z_{0.90} = 1.281552$). Hand calculations with rounded values may differ in the last digit.

---

### Question 22.1
**Problem:** \$100,000 in asset A and \$100,000 in asset B; daily volatilities 1%; correlation 0.3. Find the 5-day 99% VaR and ES.

**Solution:**
Each position has a daily standard deviation of $0.01 \times 100{,}000 = \$1{,}000$.
$$\sigma_P = \sqrt{1{,}000^2 + 1{,}000^2 + 2(0.3)(1{,}000)(1{,}000)} = \$1{,}612.45$$
$$\text{5-day: } 1{,}612.45\sqrt5 = \$3{,}605.55$$
$$\text{VaR} = 2.3263 \times 3{,}605.55 = \mathbf{\$8{,}388}$$
$$\text{ES} = 3{,}605.55 \times \frac{e^{-2.3263^2/2}}{\sqrt{2\pi}(0.01)} = 3{,}605.55 \times 2.6652 = \mathbf{\$9{,}610}$$

---

### Question 22.2
**Problem:** Describe three ways of handling interest-rate-dependent instruments in the model-building approach. How are they handled in historical simulation?

**Solution:**
1. **Duration / parallel shift.** One variable $\Delta y$, with $\Delta P = -DP\,\Delta y$. Simple but assumes the curve moves in parallel.
2. **Cash-flow mapping.** Zero-coupon bond prices at standard maturities are the variables; each cash flow is replaced by a position in the two neighbouring zeros. Captures non-parallel moves.
3. **Principal components analysis.** The first two or three uncorrelated factors (level, slope, curvature) replace the individual rates.

**Historical simulation:** none of these is needed. Each scenario applies one day's actual changes to all the rates that define the zero curve; the curve is then rebuilt (bootstrapped) and every instrument is revalued from it.

---

### Question 22.3
**Problem:** Option portfolio on USD/GBP with delta 56.0; exchange rate 1.5000; daily volatility 0.7%. Give the linear relationship and the 10-day 99% VaR.

**Solution:**
$$\Delta P \approx S\delta\,\Delta x = 1.5 \times 56\,\Delta x = \mathbf{84\,\Delta x}$$
Daily standard deviation: $84 \times 0.007 = 0.588$. Then
$$\text{10-day 99\% VaR} = 2.3263 \times 0.588 \times \sqrt{10} = \mathbf{4.33}$$

---

### Question 22.4
**Problem:** The same portfolio has gamma 16.2. How does the relationship change?

**Solution:**
$$\Delta P = S\delta\,\Delta x + \tfrac12S^2\gamma(\Delta x)^2 = 84\,\Delta x + \tfrac12(1.5)^2(16.2)(\Delta x)^2 = \mathbf{84\,\Delta x + 18.225(\Delta x)^2}$$

**Effect on VaR (extra).** Positive gamma thins the left tail, so VaR falls. Applying the quadratic directly to a 10-day move ($\sigma\sqrt{10} = 2.214\%$), Cornish–Fisher gives $4.277$, equal to the exact quadratic result to three decimals, against $4.326$ from delta alone. The change is small because the delta term dominates.

---

### Question 22.5
**Problem:** Two uncorrelated PCA factors: deltas 6 and −4; standard deviations 20 and 8. Find the 5-day 90% VaR.

**Solution:**
$$\sigma_P = \sqrt{6^2(20)^2 + (-4)^2(8)^2} = \sqrt{14{,}400 + 1{,}024} = 124.19$$
$$\text{VaR} = 1.2816 \times 124.19 \times \sqrt5 = \mathbf{355.9}$$
No cross term appears because factor scores are uncorrelated. Note the **90%** level, not 99%.

---

### Question 22.6
**Problem:** For a portfolio of stocks and bonds with no derivatives, explain the assumptions behind (a) the linear model and (b) historical simulation.

**Solution:**
**(a) Linear model.**
- $\Delta P$ is linear in the returns on the market variables (stock returns and the returns on standard-maturity zeros used in mapping the bonds).
- Those returns are **multivariate normal**, usually with zero mean, so $\Delta P$ is normal.
- The estimated volatilities and correlations are appropriate for the coming day.

**(b) Historical simulation.**
- The joint distribution of tomorrow's percentage changes is well represented by the **sampled history**: each past day is an equally likely (or explicitly weighted) scenario.
- No assumption about normality or correlation is made; dependence is inherited from the data.
- Events absent from the window are implicitly given zero probability.

Both assume the portfolio stays unchanged over the horizon, and both typically use $\sqrt N$ scaling beyond one day.

---

### Question 22.7
**Problem:** How is a forward contract to sell foreign currency mapped into standard-maturity zero-coupon bonds?

**Solution:**
Selling foreign currency forward means paying foreign currency and receiving domestic currency at $T$. The contract is equivalent to:
- a **short** position in a foreign zero-coupon bond maturing at $T$, and
- a **long** position in a domestic zero-coupon bond maturing at $T$.

If $T$ is not a standard maturity, each bond is mapped into the two adjacent standard maturities. For example, a 5-month contract becomes positions in 3-month and 6-month zeros in each currency: four positions in total, two short foreign and two long domestic. The foreign bonds' prices are measured in domestic currency, so exchange-rate risk is included in their volatility.

---

### Question 22.8
**Problem:** Explain the difference between VaR and ES.

**Solution:**
- **VaR** is the loss level that will not be exceeded with probability $X$: a point on the distribution.
- **ES** is the expected loss *given* that the loss is worse than VaR: an average over the tail.

ES always equals or exceeds VaR at the same confidence level. Two portfolios can share a VaR and have very different ES (Figures 22.1 and 22.2). ES is subadditive and hence coherent; VaR is not. VaR is easier to estimate and to back test.

---

### Question 22.9
**Problem:** Why can the linear model give only approximate VaR for a portfolio containing options?

**Solution:**
Option values are **nonlinear** functions of the underlying. The linear model uses $\Delta P \approx S\delta\,\Delta x$, treating delta as constant, when delta itself changes as the price moves (gamma). Consequently:
- the distribution of $\Delta P$ is skewed, not normal;
- VaR is **overstated** for positive gamma and **understated** for negative gamma;
- the error grows with the size of the move, so it is worst in the tail, where VaR is measured.

The linear model also ignores changes in implied volatility (vega) and the passage of time (theta).

---

### Question 22.10
**Problem:** Forward to buy £1 million for \$1.5 million, 6 months remaining. Daily volatility: 6-month sterling zero (in dollars) 0.06%, dollar zero 0.05%; correlation 0.8. Spot 1.53; both rates 5% continuous. Find the 1-day standard deviation and the 10-day 99% VaR.

**Solution:**
The contract is long a sterling zero and short a dollar zero. In \$ millions:
$$\text{Long: } 1.53e^{-0.05 \times 0.5} = 1.49222, \qquad \text{Short: } 1.50e^{-0.05 \times 0.5} = 1.46296$$
Standard deviations: $1.49222 \times 0.0006 = 0.00089533$ and $1.46296 \times 0.0005 = 0.00073148$. Because one leg is short, the cross term is **negative**:
$$\sigma = \sqrt{0.00089533^2 + 0.00073148^2 - 2(0.8)(0.00089533)(0.00073148)} = 0.00053742$$
$$\sigma_{1\text{-day}} = \mathbf{\$537.4}, \qquad \text{10-day 99\% VaR} = 2.3263 \times 537.4 \times \sqrt{10} = \mathbf{\$3{,}954}$$
The forward itself is worth $1.49222 - 1.46296 = \$0.0293$ million today. VaR depends on the two large offsetting legs, not on this small net value.

---

### Question 22.11
**Problem:** How does the Table 22.11 VaR change with (a) one factor and (b) three factors?

**Solution:**
Third factor exposure:
$$10(0.376) + 4(0.006) - 8(-0.332) - 7(-0.349) + 2(-0.153) = +8.58$$

| Factors | $\sigma_P$ (\$ millions) | 1-day 99% VaR |
|---|---|---|
| **(a) One** | $1.99 \times 11.54 = 23.0$ | **\$53.5 million** |
| Two (text) | 25.45 | \$59.2 million |
| **(b) Three** | $\sqrt{25.45^2 + (8.58 \times 1.78)^2} = 29.7$ | **\$69.0 million** |

One factor understates and three factors raise the estimate by 17% relative to two, since this portfolio is unusually exposed to curvature. *(Table loadings rounded to three decimals give 53.6, 59.3 and 69.1.)*

---

### Question 22.12
**Problem:** Options on an asset have delta −30 and gamma −5. Interpret these. The asset price is 20 and volatility 1% per day. Calculate VaR (Sample Application E in DerivaGem).

**Solution:**
**Interpretation.** Delta: for a small \$1 rise in the asset price, the portfolio loses about \$30. Gamma: for a small \$1 rise, delta falls by about 5 (from −30 to −35). Negative gamma means large moves in *either* direction hurt relative to the delta estimate.

**Model.**
$$\Delta P = 20(-30)\Delta x + \tfrac12(20)^2(-5)(\Delta x)^2 = -600\,\Delta x - 1{,}000(\Delta x)^2$$

**Moments** ($\sigma = 0.01$):
$$\mathbb{E}[\Delta P] = -0.1, \qquad \mathbb{E}[(\Delta P)^2] = 36 + 0.03 = 36.03, \qquad \mathbb{E}[(\Delta P)^3] = -32.4 - 0.015 = -32.415$$
Hence $\sigma_P = 6.0017$ and $\xi_P = -0.09995$.

**Cornish–Fisher, 99%:** $w = -2.3263 + \tfrac16(2.3263^2 - 1)(-0.09995) = -2.3998$, so
$$\text{VaR}_{99\%} = -(-0.1 - 2.3998 \times 6.0017) = \mathbf{14.50}$$

| 1-day VaR | Delta only | Cornish–Fisher | Exact quadratic |
|---|---|---|---|
| 95% | 9.87 | 10.14 | 10.14 |
| 99% | 13.96 | **14.50** | 14.50 |

*This replaces DerivaGem with the same method, implemented in Section 13; DerivaGem itself was not run.*

---

### Question 22.13
**Problem:** The portfolio also has vega −2 per 1% change in annual volatility. Derive a model in delta, gamma and vega, and explain how to use it for VaR.

**Solution:**
Let $\Delta\sigma$ be the one-day change in annual volatility **measured in percentage points**. Then
$$\Delta P = \delta\,\Delta S + \tfrac12\gamma(\Delta S)^2 + \mathcal{V}\,\Delta\sigma = \mathbf{-600\,\Delta x - 1{,}000(\Delta x)^2 - 2\,\Delta\sigma}$$
(If volatility is measured as a decimal, the last coefficient is $-200$.)

**Using it:**
1. Choose a joint distribution for $\Delta x$ and $\Delta\sigma$: standard deviations plus a correlation (typically **negative** for equities).
2. Monte Carlo: draw correlated pairs, evaluate the formula, and take the required percentile of $\Delta P$. Alternatively compute the first three moments and apply Cornish–Fisher.
3. Or use historical simulation with past pairs of asset returns and implied volatility changes.

**Direction of the effect:** with negative correlation, a falling asset price raises volatility. The short-delta position gains on the fall but loses on vega, so the two partly offset. In a rally the position loses on delta and gamma, with some relief as volatility falls. A theta term $\Theta\,\Delta t$ can be added but is usually small.

---

### Question 22.14
**Problem:** For the four-index example, find by historical simulation (a) 1-day 95% VaR, (b) 95% ES, (c) 97% VaR, (d) 97% ES. Repeat with the model-building approach.

**Solution:**
With 500 scenarios, 5% is **25** observations and 3% is **15**. So the 95% VaR is the 25th worst loss, the 97% VaR is the 15th worst, and ES averages the worst 25 or 15. The model-building figures use $\sigma_P = 120.026$ (\$000s).

| 1-day | Historical simulation | Model-building |
|---|---|---|
| **(a) 95% VaR** | **\$163,620** | $1.6449\sigma_P =$ **\$197,425** |
| **(b) 95% ES** | **\$323,690** | $2.0627\sigma_P =$ **\$247,579** |
| **(c) 97% VaR** | **\$229,683** | $1.8808\sigma_P =$ **\$225,744** |
| **(d) 97% ES** | **\$415,401** | $2.2681\sigma_P =$ **\$272,226** |
| 99% VaR (text) | \$422,291 | \$279,222 |
| 99% ES (text) | \$669,391 | \$319,894 |

**What this teaches.** At 95% the normal model gives a *higher* VaR than history; at 97% they agree; at 99% it is far too low. That crossing is the signature of **fat tails**: more mass in the centre and the extremes, less in between. ES exposes the problem at every level.

---

### Question 22.15
**Problem:** Repeat the 1-day 99% VaR and ES if the \$10 million is divided equally between the four indices (\$2.5 million each).

**Solution:**
**Historical simulation.** The worst scenarios (\$000s) are now:

| Rank | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| **Scenario** | 427 | 429 | 424 | 415 | 431 | 482 |
| **Loss** | 934.489 | 751.823 | 623.803 | 464.031 | **394.437** | 393.983 |

$$\text{VaR} = \mathbf{\$394{,}437}, \qquad \text{ES} = \frac{934.489 + 751.823 + 623.803 + 464.031 + 394.437}{5} = 633.716 \Rightarrow \mathbf{\$633{,}716}$$

**Model-building.** $\sigma_P = 118.537$ (\$000s), so
$$\text{VaR} = 2.3263 \times 118.537 = 275.757 \Rightarrow \mathbf{\$275{,}757}, \qquad \text{ES} = 2.6652 \times 118.537 = 315.926 \Rightarrow \mathbf{\$315{,}926}$$

All four measures are slightly lower than for the original portfolio: \$1.5 million moves from the S&P 500, the most volatile index in this sample, to the CAC 40, and \$0.5 million from the FTSE to the Nikkei, the least volatile. Note also that scenario 431 replaces 482 as the fifth worst: the ranking depends on the portfolio.

---

### Question 22.16
**Problem:** \$6 million bond position, modified duration 5.2 years, parallel shifts only, daily yield change standard deviation 0.09 (yield in percent). Find the 20-day 90% VaR. Explain the weaknesses and two better alternatives.

**Solution:**
A standard deviation of 0.09 in percent is $0.0009$ as a decimal. From $\Delta P = -DP\,\Delta y$:
$$\sigma_{1\text{-day}} = 5.2 \times 6{,}000{,}000 \times 0.0009 = \$28{,}080$$
$$\text{20-day 90\% VaR} = 1.2816 \times 28{,}080 \times \sqrt{20} = \mathbf{\$160{,}934}$$

**Weaknesses:**
- assumes only parallel shifts, so a barbell and a bullet with equal duration look identical;
- ignores **convexity**;
- assumes normal, independent daily changes, with $\sqrt{20}$ stretching that assumption;
- treats all yields as equally volatile and ignores spread changes.

**Better alternatives:** (1) **cash-flow mapping** to standard zero-coupon maturities with a full covariance matrix; (2) **principal components analysis** with two or three factors. Historical simulation with full revaluation is a further option.

---

### Question 22.17
**Problem:** Option portfolio on one asset: delta 12, asset value \$10, daily volatility 2%. Find the 1-day 95% VaR from delta. With gamma −2.6, derive the quadratic relationship and explain its use in Monte Carlo.

**Solution:**
**Delta only.** $\Delta P = 120\,\Delta x$, with standard deviation $120 \times 0.02 = 2.40$:
$$\text{VaR}_{95\%} = 1.6449 \times 2.40 = \mathbf{\$3.95}$$

**With gamma.**
$$\Delta P = 120\,\Delta x + \tfrac12(10)^2(-2.6)(\Delta x)^2 = \mathbf{120\,\Delta x - 130(\Delta x)^2}$$

**Monte Carlo.** Draw $\Delta x \sim N(0, 0.02^2)$ many times, evaluate the quadratic for each draw, sort, and read the 5th percentile (with 5,000 trials, the 250th worst). This is the *partial simulation* approach; no option repricing is needed.

**Result.** Four million trials give **\$4.09**; the exact quadratic solution is 4.088 and Cornish–Fisher 4.090. Negative gamma raises VaR by about 3.6%.

---

### Question 22.18
**Problem:** Long a 2-year and a 3-year bond, short a 5-year bond; each has principal \$100 and a 5% annual coupon. Find exposures to the 1- to 5-year rates and the 20-day 95% VaR using (a) one, (b) two and (c) three factors. Zero curve flat at 5%.

**Solution:**
**Step 1: net cash flows and exposures.** Taking 5% as continuously compounded, a 1 bp rise in the $t$-year rate changes value by $-t \times \text{PV} \times 0.0001$.

| Year | Net cash flow | PV | Exposure (\$ per 1 bp) |
|---|---|---|---|
| 1 | $5 + 5 - 5 = 5$ | 4.7561 | −0.000476 |
| 2 | $105 + 5 - 5 = 105$ | 95.0079 | −0.019002 |
| 3 | $105 - 5 = 100$ | 86.0708 | −0.025821 |
| 4 | −5 | −4.0937 | +0.001637 |
| 5 | −105 | −81.7741 | +0.040887 |

**Step 2: loadings.** Table 22.9 has no 4-year rate, so interpolate between 3 and 5 years: $0.336$, $-0.391$, $-0.163$ for PC1–PC3.

**Step 3: factor exposures (\$ per bp of factor score).**

| | PC1 | PC2 | PC3 |
|---|---|---|---|
| **Exposure** | 0.004918 | 0.007490 | −0.021467 |
| **Factor std. dev. (bp)** | 11.54 | 3.55 | 1.78 |
| **Product** | 0.05675 | 0.02659 | −0.03821 |

**Step 4: VaR** $= 1.6449 \times \sqrt{20} \times \sigma_P$.

| Factors | $\sigma_P$ (1-day) | 20-day 95% VaR |
|---|---|---|
| **(a) One** | 0.05675 | **\$0.417** |
| **(b) Two** | 0.06267 | **\$0.461** |
| **(c) Three** | 0.07340 | **\$0.540** |

*With 5% annually compounded instead, the answers are \$0.403, \$0.443 and \$0.519.* The position is roughly duration-hedged (long the 2- and 3-year, short the 5-year), so slope and curvature matter: three factors give a VaR 29% above one factor.

---

### Question 22.19
**Problem:** A bank has written a call ($S = 50$, $K = 51$, $\sigma = 28\%$, $T = 9$ months) and a put ($S = 20$, $K = 19$, $\sigma = 25\%$, $T = 1$ year) on two non-dividend stocks. $r = 6\%$, $\rho = 0.4$. Find the 10-day 99% VaR using (a) deltas only, (b) partial simulation, (c) full simulation.

**Solution:**
**Step 1: Black–Scholes–Merton inputs (per share).**

| | Value | $d_1$ | Position delta | Position gamma | Daily volatility |
|---|---|---|---|---|---|
| **Short call** | 5.4127 | 0.2252 | −0.5891 | −0.03208 | $0.28/\sqrt{252} = 1.7638\%$ |
| **Short put** | 1.0141 | 0.5702 | +0.2843 | −0.06782 | $0.25/\sqrt{252} = 1.5749\%$ |

A short put has **positive** delta. The portfolio is worth $-6.4268$.

**(a) Deltas only.**
$$\Delta P = 50(-0.5891)\Delta x_1 + 20(0.2843)\Delta x_2 = -29.454\,\Delta x_1 + 5.686\,\Delta x_2$$
$$\sigma_P = \sqrt{(29.454 \times 0.017638)^2 + (5.686 \times 0.015749)^2 - 2(0.4)(29.454 \times 0.017638)(5.686 \times 0.015749)} = 0.4906$$
$$\text{10-day 99\% VaR} = 2.3263 \times 0.4906 \times \sqrt{10} = \mathbf{3.61}$$

**(b) Partial simulation.**
$$\Delta P = -29.454\,\Delta x_1 + 5.686\,\Delta x_2 - 40.101(\Delta x_1)^2 - 13.564(\Delta x_2)^2$$
Sample correlated normal returns (Cholesky), evaluate, and take the 1st percentile.

**(c) Full simulation.** Use the same samples but reprice both options with Black–Scholes–Merton.

**Results (six runs of two million trials; standard errors about 0.002):**

| 10-day 99% VaR | 10-day shocks applied directly | 1-day VaR $\times\sqrt{10}$ |
|---|---|---|
| (a) Delta only | **3.61** | 3.61 |
| (b) Partial | **4.32** | 3.83 |
| (c) Full | **4.25** | 3.83 |
| (c) Full, also ageing the options 10 days | 4.04 | 3.76 |

**Interpretation.**
- Both options are short, so gamma is negative and delta-only VaR is too low by about 15% (3.61 against 4.25).
- The $\sqrt{10}$ rule largely misses gamma, whose effect grows with $N$ rather than $\sqrt N$. This is footnote 13 in action, so **state which horizon method you used**.
- Partial slightly exceeds full because it holds gamma fixed, whereas actual gamma fades as options move away from the strike.
- Letting 10 days pass lowers VaR, since an option seller earns time decay.

---

### Question 22.20
**Problem:** Use equation (22.1) to show that for normal losses, 99% VaR is almost the same as 97.5% ES.

**Solution:**
For a loss with mean $\mu$ and standard deviation $\sigma$:

**99% VaR:** $\text{VaR} = \mu + N^{-1}(0.99)\,\sigma = \mu + \mathbf{2.3263}\,\sigma$

**97.5% ES:** $Y = N^{-1}(0.975) = 1.95996$, so
$$\text{ES} = \mu + \sigma\,\frac{e^{-1.95996^2/2}}{\sqrt{2\pi}(0.025)} = \mu + \sigma\,\frac{0.058445}{0.025} = \mu + \mathbf{2.3378}\,\sigma$$

The multipliers differ by $0.0115$, i.e. **0.49%**, for any $\mu$ and $\sigma$. That is why regulators could switch measures without changing capital for a well-behaved portfolio, while raising it for fat-tailed ones. $\blacksquare$

---

## 13. Python Toolkit

```python
import numpy as np
from scipy.stats import norm
from scipy.optimize import minimize


# ---------- Closed forms ----------
def normal_var_es(sigma, X, N=1, mu=0.0):
    """VaR and ES for normal losses; eq. (22.1). mu is the 1-day mean loss."""
    y = norm.ppf(X)
    s, m = sigma * np.sqrt(N), mu * N
    return m + y * s, m + s * norm.pdf(y) / (1 - X)


def linear_model(alpha, cov, X, N=1):
    """Portfolio sd, VaR, ES and component VaRs; eq. (22.4)."""
    alpha = np.asarray(alpha, float)
    sd = np.sqrt(alpha @ cov @ alpha)
    var, es = normal_var_es(sd, X, N)
    return sd, var, es, var * alpha * (cov @ alpha) / sd**2


def cornish_fisher_var(S, delta, gamma, sigma, X):
    """Delta-gamma VaR from three moments (footnote 10)."""
    m1 = 0.5 * S**2 * gamma * sigma**2
    m2 = (S * delta * sigma) ** 2 + 0.75 * S**4 * gamma**2 * sigma**4
    m3 = (4.5 * S**4 * delta**2 * gamma * sigma**4
          + 1.875 * S**6 * gamma**3 * sigma**6)
    sd = np.sqrt(m2 - m1**2)
    skew = (m3 - 3 * m2 * m1 + 2 * m1**3) / sd**3
    z = norm.ppf(1 - X)
    return -(m1 + (z + (z**2 - 1) * skew / 6) * sd)


# ---------- Simulation ----------
def tail_var_es(losses, X, weights=None):
    """Weighted historical VaR/ES. weights must match losses and sum to 1."""
    L = np.asarray(losses, float)
    w = np.full(len(L), 1 / len(L)) if weights is None else np.asarray(weights, float)
    order = np.argsort(-L)
    L, w = L[order], w[order]
    p = 1 - X
    cum = np.cumsum(w)
    k = np.searchsorted(cum, p - 1e-12)          # first cum weight >= p
    used = np.clip(p - (cum - w), 0, w)          # split the boundary scenario
    return L[k], (used @ L) / p


def mc_losses(alpha, B, cov, n, rng):
    """Partial simulation: dP = a'x + x'Bx with x ~ N(0, cov)."""
    x = rng.standard_normal((n, len(alpha))) @ np.linalg.cholesky(cov).T
    return -(x @ alpha + np.einsum("ij,jk,ik->i", x, B, x))


def gpd_tail(losses, n_u, X):
    """Peaks-over-threshold VaR and ES."""
    L = np.sort(np.asarray(losses, float))[::-1]
    u, y = L[n_u], L[:n_u] - L[n_u]

    def nll(p):
        xi, beta = p
        if beta <= 0 or abs(xi) < 1e-8 or np.any(1 + xi * y / beta <= 0):
            return 1e10
        return n_u * np.log(beta) + (1 / xi + 1) * np.log1p(xi * y / beta).sum()

    xi, beta = minimize(nll, [0.2, y.mean()], method="Nelder-Mead").x
    var = u + beta / xi * ((len(L) / n_u * (1 - X)) ** -xi - 1)
    return var, (var + beta - xi * u) / (1 - xi), xi, beta


# ---------- Back testing and FRTB ----------
def kupiec(m, n, p):
    """LR statistic; compare with 3.84 (chi-square, 1 df, 5%)."""
    def ll(q):
        return (n - m) * np.log(1 - q) + (m * np.log(q) if m else 0.0)
    return -2 * (ll(p) - (ll(m / n) if m else 0.0))


def frtb_es(es, lh=(10, 20, 40, 60, 120)):
    """Liquidity-horizon waterfall; es are 10-day figures."""
    steps = np.diff((0,) + tuple(lh)) / 10
    return np.sqrt(np.sum(steps * np.asarray(es, float) ** 2))


if __name__ == "__main__":
    close = lambda a, b, tol: abs(a - b) <= tol or (_ for _ in ()).throw(
        AssertionError((a, b)))

    # Q22.1
    v, e = normal_var_es(np.sqrt(2e6 + 0.6e6), 0.99, 5)
    close(v, 8388, 1); close(e, 9610, 1)

    # Microsoft / AT&T: VaR and component VaR (10-day)
    cov = np.array([[4e-4, 0.6e-4], [0.6e-4, 1e-4]])
    sd, v, e, comp = linear_model([10e6, 5e6], cov, 0.99, 10)
    close(sd, 220227, 1); close(v, 1620114, 1); close(e, 1856107, 1)
    close(comp[0], 1436389, 5); close(comp.sum(), v, 1e-6)

    # Q22.12 and Q22.17 (Cornish-Fisher)
    close(cornish_fisher_var(20, -30, -5, 0.01, 0.99), 14.503, 0.001)
    close(cornish_fisher_var(10, 12, -2.6, 0.02, 0.95), 4.090, 0.001)

    # Historical simulation: Table 22.4, equal and age-weighted.
    # Only the ten worst losses matter; the other 490 are filled with zeros.
    top = {427: 922.484, 429: 858.423, 424: 653.541, 415: 490.215, 482: 422.291,
           440: 362.733, 426: 360.532, 431: 353.788, 417: 323.505, 433: 305.216}
    L = np.zeros(500)
    for i, loss in top.items():
        L[i - 1] = loss
    v, e = tail_var_es(L, 0.99)
    close(v, 422.291, 1e-6); close(e, 669.391, 0.001)
    lam, i = 0.995, np.arange(1, 501)
    w = lam ** (500 - i) * (1 - lam) / (1 - lam**500)
    v, e = tail_var_es(L, 0.99, w)
    close(v, 653.541, 1e-6); close(e, 833.2, 0.1)

    # Subadditivity counterexample: ES of one bond and of two bonds
    close(tail_var_es([100, 0], 0.95, [0.04, 0.96])[1], 80, 1e-9)
    v, e = tail_var_es([200, 100, 0], 0.95, [0.0016, 0.0768, 0.9216])
    close(v, 100, 1e-9); close(e, 103.2, 1e-9)

    # PCA VaR and PC1/PC2 hedge (Table 22.11)
    load = np.array([[0.210, -0.465, 0.376], [0.286, -0.467, 0.006],
                     [0.386, -0.315, -0.332], [0.430, -0.099, -0.349],
                     [0.428, 0.119, -0.153]])
    sds = np.array([11.54, 3.55, 1.78])
    f = np.array([10, 4, -8, -7, 2]) @ load
    for m, target in ((1, 53.64), (2, 59.32), (3, 69.14)):
        close(norm.ppf(0.99) * np.sqrt(((f * sds)[:m] ** 2).sum()), target, 0.01)
    x, y = np.linalg.solve([[0.210, 0.428], [-0.465, 0.119]], [1.994, 3.063])
    close(x, -4.79, 0.01); close(y, 7.01, 0.01)

    # Q22.19(b): partial simulation, direct 10-day shocks
    v1, v2 = 0.28 / np.sqrt(252), 0.25 / np.sqrt(252)
    c = 10 * np.array([[v1**2, 0.4 * v1 * v2], [0.4 * v1 * v2, v2**2]])
    sim = mc_losses(np.array([-29.4535, 5.6856]), np.diag([-40.1008, -13.5636]),
                    c, 1_000_000, np.random.default_rng(22))
    close(np.quantile(sim, 0.99), 4.32, 0.03)

    # EVT recovers a known tail: Student-t(4) has xi = 1/4
    from scipy.stats import t
    sample = t.rvs(4, size=200_000, random_state=np.random.default_rng(1))
    v, e, xi, beta = gpd_tail(sample, 2000, 0.999)
    close(v, t.ppf(0.999, 4), 0.35)

    # Back testing, FRTB, Q22.20
    close(kupiec(6, 250, 0.01), 3.555, 0.001); close(kupiec(0, 250, 0.01), 5.025, 0.001)
    close(frtb_es([50, 30, 20, 10, 5]), 67.454, 0.001)
    close(normal_var_es(1, 0.99)[0], 2.3263, 1e-4)
    close(normal_var_es(1, 0.975)[1], 2.3378, 1e-4)
    print("All checks passed.")
```

**Expected output:** `All checks passed.` The script needs only NumPy and SciPy and checks itself against the numbers in this guide.

---

## 14. Formula Sheet, Pitfalls & Mastery Checklist

### 14.1 Formula Sheet

| Topic | Formula |
|---|---|
| Horizon scaling | $\text{VaR}_N = \text{VaR}_1\sqrt N$ (i.i.d. normal, zero mean) |
| Volatility conversion | $\sigma_{\text{day}} = \sigma_{\text{year}}/\sqrt{252}$ |
| Normal VaR | $\mu + \sigma N^{-1}(X)$ |
| Normal ES (22.1) | $\mu + \sigma e^{-Y^2/2}/[\sqrt{2\pi}(1-X)]$ |
| Historical scenario | $v_n\,v_i/v_{i-1}$ |
| Age weights | $\lambda^{n-i}(1-\lambda)/(1-\lambda^n)$ |
| Stressed ES (250 scenarios, 99%) | $0.4c_1 + 0.4c_2 + 0.2c_3$ |
| Linear model (22.2)–(22.4) | $\Delta P = \sum\alpha_i\Delta x_i$, $\ \sigma_P^2 = \boldsymbol\alpha^\top C\boldsymbol\alpha$ |
| Options, linear (22.6) | $\alpha_i = S_i\delta_i$ |
| Quadratic (22.7) | $\Delta P = S\delta\,\Delta x + \frac12S^2\gamma(\Delta x)^2$ |
| Cornish–Fisher | $w_q = z_q + \frac16(z_q^2-1)\xi_P$ |
| PCA VaR | $z_X\sqrt{\sum_k e_k^2 s_k^2}$ (exposure $e_k$, score std. dev. $s_k$) |
| ES (general) | $\frac{1}{1-\alpha}\int_\alpha^1\text{VaR}_u\,du$ |
| Component ES | $w_i\,\mathbb{E}[L_i\mid L \ge \text{VaR}_\alpha]$ |
| EVT VaR | $u + \frac\beta\xi\{[\frac n{n_u}(1-X)]^{-\xi} - 1\}$ |
| FRTB waterfall | $\sqrt{\sum_j\text{ES}_j^2(LH_j - LH_{j-1})/10}$ |

### 14.2 Common Mistakes

| Mistake | Correction |
|---|---|
| "VaR is the worst possible loss" | It is the *minimum* loss in the worst $1-X$ of cases |
| Mixing annual and daily volatility | Convert with $\sqrt{252}$ first |
| Reading 0.09 "in percent" as 9% | It is 0.0009 as a decimal (Question 22.16) |
| Using $+2\rho$ for a short leg | Signed exposures make the cross term negative (Question 22.10) |
| Adding VaRs across desks | Only valid if perfectly correlated; use component VaR |
| Linear VaR on a delta-neutral option book | Gives zero; use gamma or full revaluation |
| Writing the gamma term with $S$ | It is $\frac12S^2\gamma$ |
| Treating "97.7% of rate variance" as "97.7% of my risk" | Check the exposures of *your* portfolio (Section 10.5) |
| Accepting a model with zero exceptions | Kupiec rejects that too at $n = 250$ |
| "ES cannot be back tested" | It can be tested; it cannot be *ranked* without VaR |

### 14.3 Mastery Checklist
Before moving to **Chapter 23 (Estimating Volatilities and Correlations)**, make sure you can do the following without notes:

1. **Definitions:** State VaR and ES precisely, and draw two distributions with equal VaR and different ES.
2. **Coherence:** Give the two-bond counterexample from memory and outline the three-step proof that ES is subadditive.
3. **Historical simulation:** Build a scenario by hand, rank losses, and compute equal-weighted, age-weighted and stressed VaR and ES.
4. **Model-building:** Derive equation (22.1), and compute VaR for two assets including a short position.
5. **Fixed income:** Explain duration, cash-flow mapping and PCA, and say when each fails.
6. **Options:** Derive the three moments of the delta–gamma model, apply Cornish–Fisher, and predict the sign of the correction.
7. **Monte Carlo:** Describe full and partial simulation, and explain why they agree at 1 day but not at 10.
8. **Back testing:** Run Kupiec's test, name the Basel zones, and explain why neither detects bunching.
9. **PCA:** Turn rate exposures into factor exposures and VaR, and judge how many factors a given portfolio needs.
10. **Regulation:** Explain why 97.5% ES replaced 99% VaR, and apply the liquidity-horizon formula.

**Link forward.** Every model-building number here took volatilities and correlations as given. The March 2020 back test shows what happens when they are stale. Chapter 23 (EWMA, GARCH) is about keeping them current.
