# Chapter 15: The Black–Scholes–Merton Model — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 15 (pp. 338–370, including the Appendix)

> **Chapter Thesis:** If a stock follows geometric Brownian motion, an option and its stock are driven by the *same* Wiener process. A continuously rebalanced position in the two is therefore instantaneously riskless and must earn $r$. That single argument produces a partial differential equation from which the stock's expected return $\mu$ has vanished. Because $\mu$ is absent, any derivative can be valued **as if** the world were risk neutral: set $\mu = r$, take the expected payoff, and discount at $r$. For European calls and puts the result is the Black–Scholes–Merton (BSM) formula, whose only unobservable input is **volatility**.

---

## Table of Contents

1. [Big Picture, Notation & Roadmap](#1-big-picture-notation--roadmap)
2. [Section 15.1 — Lognormal Property of Stock Prices](#2-section-151--lognormal-property-of-stock-prices)
3. [Section 15.2 — The Distribution of the Rate of Return](#3-section-152--the-distribution-of-the-rate-of-return)
4. [Section 15.3 — The Expected Return](#4-section-153--the-expected-return)
5. [Section 15.4 — Volatility](#5-section-154--volatility)
6. [Section 15.5 — The Idea Underlying the BSM Differential Equation](#6-section-155--the-idea-underlying-the-bsm-differential-equation)
7. [Section 15.6 — Derivation of the BSM Differential Equation](#7-section-156--derivation-of-the-bsm-differential-equation)
8. [Section 15.7 — Risk-Neutral Valuation](#8-section-157--risk-neutral-valuation)
9. [Section 15.8 — BSM Pricing Formulas](#9-section-158--bsm-pricing-formulas)
10. [Section 15.9 — Cumulative Normal Distribution Function](#10-section-159--cumulative-normal-distribution-function)
11. [Section 15.10 — Warrants and Employee Stock Options](#11-section-1510--warrants-and-employee-stock-options)
12. [Section 15.11 — Implied Volatilities](#12-section-1511--implied-volatilities)
13. [Section 15.12 — Dividends](#13-section-1512--dividends)
14. [Appendix — Proof of the BSM Formula Using Risk-Neutral Valuation](#14-appendix--proof-of-the-bsm-formula-using-risk-neutral-valuation)
15. [Advanced Quantitative & Practitioner Extensions](#15-advanced-quantitative--practitioner-extensions)
16. [Complete Worked Solutions to All Practice Questions (15.1–15.27)](#16-complete-worked-solutions-to-all-practice-questions-1511527)
17. [Python Toolkit](#17-python-toolkit)
18. [Mastery Checklist & Self-Test Synthesis](#18-mastery-checklist--self-test-synthesis)

---

## 1. Big Picture, Notation & Roadmap

### 1.1 What Black, Scholes, and Merton Solved
Earlier researchers already knew how to compute the *expected payoff* of a European option under lognormal prices. What they lacked was the **discount rate**: an option's risk changes every time the stock moves, so no single risk-adjusted rate applies (Section 13.2 makes the same point in the binomial tree).

| Approach | Key idea | Comment |
|---|---|---|
| **Black–Scholes (1973)** | Used the CAPM to link the option's required return to the stock's | Relies on CAPM assumptions |
| **Merton (1973)** | Riskless portfolio of option + stock must earn $r$ | More general; needs no CAPM. This is the route Chapter 15 follows |

Merton and Scholes received the 1997 Nobel Prize in Economics. Black had died in 1995.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $S_0,\ S_t,\ S_T$ | Stock price now, at $t$, at maturity |
| $K,\ T$ | Strike price; time to maturity (years) |
| $r$ | Continuously compounded risk-free rate |
| $\mu$ | Expected return per annum, in the sense of a very short period |
| $\sigma$ | Volatility per annum |
| $z$ | Wiener process under the real-world measure $\mathbb{P}$ |
| $\mathbb{Q}$, $\hat{E}$ | Risk-neutral measure, and Hull's risk-neutral expectation |
| $N(x)$, $N'(x)$ | Standard normal CDF and density |
| $\phi(m, v)$ | Hull's normal distribution with mean $m$ and **variance** $v$; written $\mathcal{N}(m,v)$ below |

> **Convention trap:** Hull's $\phi(m,v)$ takes the *variance* as its second argument. Many software routines (e.g. `scipy.stats.norm(loc, scale)`) take the *standard deviation*.

### 1.3 Logical Flow of the Chapter

```
GBM: dS = mu S dt + sigma S dz        (Ch. 14)
        |
        +--> ln S_T is normal  ------------> S_T lognormal (15.1), returns (15.2), mu vs mu - s^2/2 (15.3)
        |                                         |
        |                                         +--> estimate sigma from data (15.4)
        |
        +--> Ito's lemma for f(S,t)
                 |
                 +--> short 1 f + long df/dS shares: dz cancels (15.5, 15.6)
                          |
                          +--> BSM PDE (no mu!) --> risk-neutral valuation (15.7)
                                                         |
                                                         +--> c and p formulas (15.8, 15.9, Appendix)
                                                                   |
                    warrants (15.10) <-- implied vol (15.11) <-----+----> dividends (15.12)
```

### 1.4 Example Numbering in This Edition
Hull's in-text examples are numbered as follows. This guide uses the book's numbers.

| Example | Topic | Example | Topic |
|---|---|---|---|
| 15.1 | 95% range for $S_T$ | 15.6 | BSM call and put prices |
| 15.2 | Mean and variance of $S_T$ | 15.7 | Cost of a warrant issue |
| 15.3 | Distribution of the average return | 15.8 | VIX futures gain |
| 15.4 | Historical volatility (Table 15.1) | 15.9 | European call with two dividends |
| 15.5 | Forward contract satisfies the PDE | | |

---

## 2. Section 15.1 — Lognormal Property of Stock Prices

### 2.1 From GBM to a Normal Log Price
Over a short interval,
$$\frac{\Delta S}{S} \sim \mathcal{N}(\mu\,\Delta t,\ \sigma^2 \Delta t) \tag{15.1}$$
In the limit this is $dS = \mu S\,dt + \sigma S\,dz$.

**Full derivation.** Apply Itô's lemma to $G = \ln S$:
$$\frac{\partial G}{\partial S} = \frac{1}{S}, \qquad \frac{\partial^2 G}{\partial S^2} = -\frac{1}{S^2}, \qquad \frac{\partial G}{\partial t} = 0$$
$$dG = \left(\frac{1}{S}\mu S + 0 + \frac{1}{2}\left(-\frac{1}{S^2}\right)\sigma^2 S^2\right)dt + \frac{1}{S}\sigma S\,dz = \left(\mu - \tfrac{1}{2}\sigma^2\right)dt + \sigma\,dz$$

The coefficients are constants, so integrating from $0$ to $T$ is exact:
$$\ln S_T - \ln S_0 = \left(\mu - \tfrac{1}{2}\sigma^2\right)T + \sigma z_T, \qquad z_T \sim \mathcal{N}(0,T)$$
Therefore
$$\ln\frac{S_T}{S_0} \sim \mathcal{N}\!\left[\left(\mu - \tfrac{\sigma^2}{2}\right)T,\ \sigma^2 T\right] \tag{15.2}$$
$$\ln S_T \sim \mathcal{N}\!\left[\ln S_0 + \left(\mu - \tfrac{\sigma^2}{2}\right)T,\ \sigma^2 T\right] \tag{15.3}$$

- Equation (15.1) is an *approximation* for small $\Delta t$; equations (15.2) and (15.3) are **exact** for any $T$.
- The standard deviation of $\ln S_T$ is $\sigma\sqrt{T}$: uncertainty grows with the **square root** of the horizon.
- Since $S_T = e^{\text{normal}}$, the price can never go negative.

### 2.2 Density, Mean, Variance, Median, Mode
Let $m = \ln S_0 + (\mu - \sigma^2/2)T$ and $w = \sigma\sqrt{T}$. A change of variables from $\ln S_T$ gives
$$g(S_T) = \frac{1}{S_T\, w\sqrt{2\pi}}\exp\!\left(-\frac{(\ln S_T - m)^2}{2w^2}\right), \qquad S_T > 0$$

**Moments by completing the square.** Write $S_T = e^{m + wQ}$ with $Q \sim \mathcal{N}(0,1)$. For any real $n$,
$$E[S_T^n] = \int_{-\infty}^{\infty} e^{nm + nwQ}\frac{e^{-Q^2/2}}{\sqrt{2\pi}}\,dQ
= e^{nm + \frac{1}{2}n^2w^2}\int_{-\infty}^{\infty}\frac{e^{-(Q-nw)^2/2}}{\sqrt{2\pi}}\,dQ = e^{nm + \frac{1}{2}n^2w^2}$$
because $nwQ - \tfrac12Q^2 = -\tfrac12(Q-nw)^2 + \tfrac12n^2w^2$ and the remaining integral equals 1.

**Mean** ($n=1$):
$$E(S_T) = e^{\ln S_0 + (\mu - \sigma^2/2)T + \sigma^2T/2} = S_0e^{\mu T} \tag{15.4}$$
The $+\tfrac12\sigma^2T$ from convexity exactly cancels the $-\tfrac12\sigma^2T$ from Itô's lemma.

**Variance** ($n=2$):
$$E(S_T^2) = e^{2m + 2w^2} = S_0^2e^{2\mu T + \sigma^2 T}$$
$$\text{var}(S_T) = E(S_T^2) - [E(S_T)]^2 = S_0^2e^{2\mu T}\left(e^{\sigma^2T} - 1\right) \tag{15.5}$$

**The three "centers" differ because the distribution is skewed right (Figure 15.1):**

| Statistic | Formula | Ordering |
|---|---|---|
| Mode | $S_0e^{(\mu - 3\sigma^2/2)T}$ | smallest |
| Median | $S_0e^{(\mu - \sigma^2/2)T}$ | middle |
| Mean | $S_0e^{\mu T}$ | largest |

*(Mode: setting $\frac{d}{dS}\ln g = 0$ gives $-\frac{1}{S} - \frac{\ln S - m}{w^2S} = 0$, so $\ln S = m - w^2$.)*

```
 density
   |      _
   |     / \
   |    /   \
   |   /  |  \_
   |  /   |  | \__
   | /    |  | |  \____
   |/     |  | |       \___________
   +------+--+-+----------------------> S_T
   0    mode | mean
           median
```

### 2.3 Example 15.1 — 95% Range for the Stock Price
**Data:** $S_0 = 40$, $\mu = 16\%$, $\sigma = 20\%$, $T = 0.5$.

$$\ln S_T \sim \mathcal{N}\!\left[\ln 40 + \left(0.16 - \tfrac{0.2^2}{2}\right)(0.5),\ 0.2^2(0.5)\right] = \mathcal{N}(3.759,\ 0.02)$$
The standard deviation is $\sqrt{0.02} = 0.141$. A normal variable lies within $1.96$ standard deviations of its mean with 95% probability, so
$$e^{3.759 - 1.96(0.141)} < S_T < e^{3.759 + 1.96(0.141)} \implies \mathbf{32.55 < S_T < 56.56}$$

> **Rounding note:** Hull rounds the mean to 3.759 and the standard deviation to 0.141. With unrounded inputs (3.758879 and 0.141421) the interval is $32.51$ to $56.60$. Both are fine; know which one you are quoting.

The interval is **asymmetric** around $40$: $-7.45$ on the downside, $+16.56$ on the upside. It is symmetric only in logs.

### 2.4 Example 15.2 — Mean and Variance
**Data:** $S_0 = 20$, $\mu = 20\%$, $\sigma = 40\%$, $T = 1$.
$$E(S_T) = 20e^{0.2} = \mathbf{24.43}$$
$$\text{var}(S_T) = 400e^{0.4}\left(e^{0.16} - 1\right) = \mathbf{103.54}, \qquad \text{SD} = \sqrt{103.54} = \mathbf{10.18}$$
For comparison, the median is $20e^{0.12} = 22.55$ and the mode is $20e^{-0.04} = 19.22$. The most likely price is *below* today's price even though the expected return is 20%.

---

## 3. Section 15.2 — The Distribution of the Rate of Return

### 3.1 Derivation
Let $x$ be the continuously compounded return per annum realized between $0$ and $T$:
$$S_T = S_0e^{xT} \iff x = \frac{1}{T}\ln\frac{S_T}{S_0} \tag{15.6}$$
Dividing a normal variable by $T$ divides its mean by $T$ and its variance by $T^2$. From (15.2):
$$x \sim \mathcal{N}\!\left(\mu - \frac{\sigma^2}{2},\ \frac{\sigma^2}{T}\right) \tag{15.7}$$

- **Mean** $\mu - \sigma^2/2$ does not depend on $T$.
- **Standard deviation** $\sigma/\sqrt{T}$ falls as $T$ grows. We are more certain about the *average annual* return over 20 years than about the return in any one year.

> **Do not confuse two statements:** The SD of the *average return* shrinks like $1/\sqrt{T}$, but the SD of the *cumulative log return* $xT$ grows like $\sigma\sqrt{T}$. "Stocks are safer in the long run" does not follow from the first statement alone, since terminal wealth becomes *more* dispersed.

### 3.2 Example 15.3 — Average Return Over 3 Years
**Data:** $\mu = 17\%$, $\sigma = 20\%$, $T = 3$.
$$\text{Mean} = 0.17 - \tfrac{0.2^2}{2} = 0.15, \qquad \text{SD} = \frac{0.2}{\sqrt{3}} = 0.1155$$
95% confidence interval:
$$15\% \pm 1.96(11.55\%) \implies \mathbf{-7.6\% \text{ to } +37.6\%}\text{ per annum}$$

**Lesson:** Even three years of data barely pins down the average return. To estimate a mean with a standard error of 2% when $\sigma = 20\%$ takes $T = (0.20/0.02)^2 = 100$ years. Volatility, in contrast, can be estimated from a few months of daily data (Section 15.4). This is why it is so useful that BSM needs $\sigma$ but not $\mu$.

---

## 4. Section 15.3 — The Expected Return

### 4.1 Two Meanings of "Expected Return"
The return investors require, $\mu$, rises with the stock's risk and with the level of interest rates. Hull does not dwell on its determinants because $\mu$ does not affect a derivative's price when expressed in terms of the stock price.

The term is ambiguous:

| Quantity | Meaning | Averaging |
|---|---|---|
| $\mu$ | Expected return over a very short period; also $\frac{1}{T}\ln E(S_T/S_0)$ | Arithmetic |
| $\mu - \sigma^2/2$ | Expected continuously compounded return, $E\!\left[\frac1T\ln(S_T/S_0)\right]$ | Geometric / log |

Unless stated otherwise, Hull uses "expected return" for $\mu$.

### 4.2 Why They Differ — Jensen's Inequality
From (15.4), $\ln[E(S_T)] = \ln S_0 + \mu T$. It is tempting to swap $\ln$ and $E$ and conclude $E(x) = \mu$. That is wrong: $\ln$ is strictly **concave**, so
$$\ln[E(S_T)] > E[\ln(S_T)] \implies E\!\left[\ln\tfrac{S_T}{S_0}\right] < \mu T \implies E(x) < \mu$$
For the lognormal case the gap is exactly
$$\ln E(S_T) - E[\ln S_T] = \tfrac12\sigma^2T$$
This is the **volatility drag**.

### 4.3 Discrete View of the Drag
Let $R_i = \Delta S_i/S_i$. The average log growth per period is
$$\frac1n\sum\ln(1+R_i) \approx \frac1n\sum\left(R_i - \tfrac12R_i^2\right) \approx \bar R - \tfrac12\,\text{var}(R)$$
Over an interval $\Delta t$ this reads $\mu\Delta t - \tfrac12\sigma^2\Delta t$, the same as Itô's lemma.

**Simplest illustration:** $+50\%$ followed by $-50\%$ has an arithmetic mean of $0\%$, yet $1.5\times0.5 = 0.75$: a 25% loss.

### 4.4 Business Snapshot 15.1 — Mutual Fund Returns Can Be Misleading
Reported annual returns: $15\%,\ 20\%,\ 30\%,\ -20\%,\ 25\%$.

| Calculation | Result |
|---|---|
| Arithmetic mean | $(15+20+30-20+25)/5 = \mathbf{14\%}$ |
| Actual value of $\$100$ | $100\times1.15\times1.20\times1.30\times0.80\times1.25 = \mathbf{\$179.40}$ |
| Value *if* 14% had been earned each year | $100\times1.14^5 = \mathbf{\$192.54}$ |
| Geometric mean | $1.7940^{1/5} - 1 = \mathbf{12.4\%}$ |

- Saying "the average of the returns per year was 14%" is true but misleading. Saying "an investor who stayed with us for 5 years earned 12.4% per year" is much less so.
- Some jurisdictions require managers to report returns the second way.
- **Mathematical fact:** the geometric mean is always less than the arithmetic mean unless all numbers are equal.

**Check with the drag formula:** the population variance of the five returns is $0.0314$. The approximation gives a log growth of $0.14 - 0.0314/2 = 0.1243$, while the exact log growth is $\ln(1.12400) = 0.1169$. The approximation points in the right direction but is not precise here, because annual moves of $20$–$30\%$ are not "small."

---

## 5. Section 15.4 — Volatility

### 5.1 Definition and Scaling
Volatility $\sigma$ is the standard deviation of the stock's continuously compounded return in **1 year**. Typical stocks lie between 15% and 60%.

For small $\Delta t$, $\sigma\sqrt{\Delta t}$ approximates the SD of the percentage price change. **Hull's illustration:** $\sigma = 30\%$, $S = \$50$:
$$\text{1-week SD} = 30\%\times\sqrt{1/52} = 4.16\% \implies \text{1-SD move} = 50\times0.0416 = \mathbf{\$2.08}$$
The 4-week SD is about *twice* (not four times) the 1-week SD.

### 5.2 Estimating Volatility from Historical Data
**Step 1.** Observe $n+1$ prices $S_0, S_1, \ldots, S_n$ at intervals of $\tau$ years.

**Step 2.** Compute $n$ log returns: $u_i = \ln(S_i/S_{i-1})$.

**Step 3.** Compute the sample standard deviation (two equivalent forms):
$$s = \sqrt{\frac{1}{n-1}\sum_{i=1}^n(u_i - \bar u)^2} = \sqrt{\frac{1}{n-1}\sum u_i^2 - \frac{1}{n(n-1)}\left(\sum u_i\right)^2}$$

**Step 4.** From (15.2) the SD of $u_i$ is $\sigma\sqrt\tau$, so annualize:
$$\hat\sigma = \frac{s}{\sqrt\tau}$$

**Step 5.** Standard error:
$$\text{SE}(\hat\sigma) \approx \frac{\hat\sigma}{\sqrt{2n}}$$

*(Why $\sqrt{2n}$? For normal data $(n-1)s^2/(\sigma^2\tau) \sim \chi^2_{n-1}$ has variance $2(n-1)$, so $\text{SD}(s^2)\approx\sigma^2\tau\sqrt{2/n}$. The delta method for the square root then halves the relative error: $\sqrt{2/n}/2 = 1/\sqrt{2n}$.)*

**How many observations?** More data improves accuracy, but $\sigma$ changes over time and old data may be irrelevant. Common compromises are daily closes over the last 90 to 180 days, or matching the estimation window to the horizon of use. EWMA and GARCH (Chapter 23) handle time variation explicitly.

**Practical notes from Hull:**
- Risk managers usually set $\tau$ to one day, and $\bar u$ is often assumed to be zero.
- Estimates of volatility tend to *rise* as $\tau$ gets shorter; hourly data usually gives a higher number than daily data.
- Traders do not usually price actively traded options off historical volatility. They use implied volatility (Section 15.11).

### 5.3 Example 15.4 / Table 15.1 — Full Worked Calculation

| Day $i$ | $S_i$ | $S_i/S_{i-1}$ | $u_i$ | $u_i^2$ |
|---:|---:|---:|---:|---:|
| 0 | 20.00 | | | |
| 1 | 20.10 | 1.00500 | 0.00499 | 0.00002488 |
| 2 | 19.90 | 0.99005 | −0.01000 | 0.00010000 |
| 3 | 20.00 | 1.00503 | 0.00501 | 0.00002513 |
| 4 | 20.50 | 1.02500 | 0.02469 | 0.00060973 |
| 5 | 20.25 | 0.98780 | −0.01227 | 0.00015056 |
| 6 | 20.90 | 1.03210 | 0.03159 | 0.00099820 |
| 7 | 20.90 | 1.00000 | 0.00000 | 0.00000000 |
| 8 | 20.90 | 1.00000 | 0.00000 | 0.00000000 |
| 9 | 20.75 | 0.99282 | −0.00720 | 0.00005188 |
| 10 | 20.75 | 1.00000 | 0.00000 | 0.00000000 |
| 11 | 21.00 | 1.01205 | 0.01198 | 0.00014343 |
| 12 | 21.10 | 1.00476 | 0.00475 | 0.00002257 |
| 13 | 20.90 | 0.99052 | −0.00952 | 0.00009070 |
| 14 | 20.90 | 1.00000 | 0.00000 | 0.00000000 |
| 15 | 21.25 | 1.01675 | 0.01661 | 0.00027582 |
| 16 | 21.40 | 1.00706 | 0.00703 | 0.00004948 |
| 17 | 21.40 | 1.00000 | 0.00000 | 0.00000000 |
| 18 | 21.25 | 0.99299 | −0.00703 | 0.00004948 |
| 19 | 21.75 | 1.02353 | 0.02326 | 0.00054088 |
| 20 | 22.00 | 1.01149 | 0.01143 | 0.00013062 |
| **Sum** | | | **0.09531** | **0.00326334** |

*(This is the only table in Chapter 15; there is no Table 15.2 in this edition.)*

$$s = \sqrt{\frac{0.00326}{19} - \frac{0.09531^2}{20\times19}} = \mathbf{0.01216} \quad (1.216\%\text{ per day})$$
$$\hat\sigma = 0.01216\sqrt{252} = \mathbf{0.193} \quad (19.3\%\text{ per annum})$$
$$\text{SE} = \frac{0.193}{\sqrt{2\times20}} = \mathbf{0.031} \quad (3.1\%\text{ per annum})$$

**Observations:**
- The sum of the $u_i$ telescopes: $\sum u_i = \ln(22/20) = 0.09531$. The estimated mean uses only the first and last price, which is why it is so imprecise.
- An approximate 95% interval is $19.3\% \pm 1.96(3.1\%)$, or about $13\%$ to $25\%$. One month of data is not much.
- Setting $\bar u = 0$ gives $\sqrt{0.00326334/20}\times\sqrt{252} = 20.3\%$. The gap is noticeable here only because the stock happened to rise 10% in the month.
- Wrongly annualizing with 365 would give $23.2\%$, an overstatement of 20% in relative terms ($\sqrt{365/252} = 1.20$).

```python
import numpy as np
S = np.array([20,20.1,19.9,20,20.5,20.25,20.9,20.9,20.9,20.75,20.75,
              21,21.1,20.9,20.9,21.25,21.4,21.4,21.25,21.75,22])
u = np.diff(np.log(S)); n = len(u)
s = u.std(ddof=1)                       # 0.012159
sigma = s*np.sqrt(252)                  # 0.19302
se = sigma/np.sqrt(2*n)                 # 0.03052
```

### 5.4 Dividends in the Data
During an interval containing an ex-dividend day,
$$u_i = \ln\frac{S_i + D}{S_{i-1}}$$
Because tax effects distort returns around ex-dividend dates, it is probably best to discard those intervals altogether.

### 5.5 Trading Days vs. Calendar Days
Volatility is much higher when the exchange is open than when it is closed. Practitioners therefore count **trading days**, both in estimating volatility and in measuring option life:
$$\sigma_{\text{annual}} = \sigma_{\text{per trading day}}\times\sqrt{252}, \qquad T = \frac{\text{trading days until maturity}}{252}$$

> **Consistency rule:** Only the total variance $\sigma^2T$ enters the option's volatility terms. The *same* clock must be used for both $\sigma$ and $T$. Interest, by contrast, accrues on calendar days, so production systems often hold two different time measures.

### 5.6 Business Snapshot 15.2 — What Causes Volatility?
The natural hypothesis is that volatility is caused by **new information**. If news arrives evenly in calendar time, the Friday-close-to-Monday-close variance (3 days) should be **3 times** the variance between consecutive trading-day closes (1 day).

| Study | Friday→Monday variance vs. 1-day variance | Ratio | Implied variance per *closed* day |
|---|---|---:|---:|
| News hypothesis | +200% | 3.00 | 100% of a trading day |
| Fama (1965) | +22% | 1.22 | 11.0% |
| French (1980) | +19% | 1.19 | 9.5% |
| French & Roll (1986) | +10.7% | 1.107 | 5.4% |
| Roll (1984), orange juice futures | +54% | 1.54 | 27% |

*(Last column: excess variance spread over the two closed days.)*

**Could it simply be that more company news arrives while markets are open?** Roll's orange juice study tests this. The dominant news for orange juice is the **weather**, which is equally likely to arrive at any time. Yet the ratio is still only 1.54, not 3.

**Conclusion:** Volatility is to a large extent **caused by trading itself**. Economists have suggested private information being incorporated through trades, and traders reacting to one another, as mechanisms.

---

## 6. Section 15.5 — The Idea Underlying the BSM Differential Equation

### 6.1 The Core Argument
The stock and the derivative share **one source of uncertainty**. Over a short time their price changes are perfectly correlated, so a suitable combination has a certain value at the end of that time. With no arbitrage it must earn $r$.

**Hull's example (Figure 15.2).** Suppose $\Delta c = 0.4\,\Delta S$ at the current stock price. The riskless portfolio is:
1. Long **40 shares**
2. Short **100 call options** (options on 100 shares in total)

| Stock moves $+\$0.10$ | |
|---|---:|
| Gain on shares: $40\times0.10$ | $+\$4$ |
| Loss on short calls: $100\times0.4\times0.10$ | $-\$4$ |
| **Net** | $\mathbf{\$0}$ |

### 6.2 The Difference from the Binomial Model
In Chapter 13 the hedge is riskless over a whole tree step. In BSM it is riskless only for an **instant**. If tomorrow $\Delta c = 0.5\,\Delta S$, an extra **10 shares** must be bought per 100 calls sold. This is **dynamic delta hedging** (Chapter 19).

### 6.3 The Seven Assumptions

| # | Assumption | What happens if it fails |
|---|---|---|
| 1 | $S$ follows $dS = \mu S\,dt + \sigma S\,dz$ with $\mu,\sigma$ constant | Volatility smiles; stochastic volatility and jump models (Ch. 20, 27) |
| 2 | Short selling with full use of proceeds | Borrow fees act like a dividend yield |
| 3 | No transaction costs or taxes; perfectly divisible securities | Continuous rebalancing becomes infinitely costly; no-arbitrage *bands* replace a price |
| 4 | No dividends during the derivative's life | Section 15.12; Chapter 17 |
| 5 | No riskless arbitrage opportunities | The foundation; nothing can be priced without it |
| 6 | Continuous trading | Residual hedging error (see [§15.2](#152-self-financing-replication-harrisonpliska)) |
| 7 | $r$ constant and equal for all maturities | Use the zero rate for maturity $T$ |

**Which can be relaxed?** $\sigma$ and $r$ can be known functions of time. Interest rates can even be stochastic, provided the stock price at maturity is still lognormal. Note that $\mu$ need not really be constant for the *price*, since it drops out.

---

## 7. Section 15.6 — Derivation of the BSM Differential Equation

*Notation change: here $f$ is the derivative's price at a general time $t$, and time to maturity is $T - t$.*

### 7.1 Step-by-Step Derivation

**Step 1 — Stock process:**
$$dS = \mu S\,dt + \sigma S\,dz \tag{15.8}$$

**Step 2 — Itô's lemma for $f(S,t)$:**
$$df = \left(\frac{\partial f}{\partial S}\mu S + \frac{\partial f}{\partial t} + \frac12\frac{\partial^2f}{\partial S^2}\sigma^2S^2\right)dt + \frac{\partial f}{\partial S}\sigma S\,dz \tag{15.9}$$

**Step 3 — Discrete versions over $\Delta t$ (same $\Delta z = \epsilon\sqrt{\Delta t}$ in both):**
$$\Delta S = \mu S\,\Delta t + \sigma S\,\Delta z \tag{15.10}$$
$$\Delta f = \left(\frac{\partial f}{\partial S}\mu S + \frac{\partial f}{\partial t} + \frac12\frac{\partial^2f}{\partial S^2}\sigma^2S^2\right)\Delta t + \frac{\partial f}{\partial S}\sigma S\,\Delta z \tag{15.11}$$

**Step 4 — Portfolio: short 1 derivative, long $\partial f/\partial S$ shares:**
$$\Pi = -f + \frac{\partial f}{\partial S}S \tag{15.12}$$
$$\Delta\Pi = -\Delta f + \frac{\partial f}{\partial S}\Delta S \tag{15.13}$$

**Step 5 — Substitute and watch $\Delta z$ and $\mu$ cancel together:**
$$\Delta\Pi = \underbrace{\left(-\frac{\partial f}{\partial S}\mu S + \frac{\partial f}{\partial S}\mu S\right)}_{=0}\Delta t - \left(\frac{\partial f}{\partial t} + \frac12\frac{\partial^2f}{\partial S^2}\sigma^2S^2\right)\Delta t + \underbrace{\left(-\frac{\partial f}{\partial S}\sigma S + \frac{\partial f}{\partial S}\sigma S\right)}_{=0}\Delta z$$
$$\Delta\Pi = \left(-\frac{\partial f}{\partial t} - \frac12\frac{\partial^2f}{\partial S^2}\sigma^2S^2\right)\Delta t \tag{15.14}$$

**Step 6 — No arbitrage: a riskless portfolio earns $r$:**
$$\Delta\Pi = r\,\Pi\,\Delta t \tag{15.15}$$
If it earned more, borrow at $r$ and buy it. If it earned less, short it and lend at $r$.

**Step 7 — Combine (15.12), (15.14), (15.15):**
$$\left(\frac{\partial f}{\partial t} + \frac12\frac{\partial^2f}{\partial S^2}\sigma^2S^2\right)\Delta t = r\left(f - \frac{\partial f}{\partial S}S\right)\Delta t$$
$$\boxed{\frac{\partial f}{\partial t} + rS\frac{\partial f}{\partial S} + \frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2} = rf} \tag{15.16}$$

> **Footnote 7 (rigor):** Hull notes that (15.13) ignores changes in $\partial f/\partial S$ during $\Delta t$, so the derivation is not completely rigorous. The proper argument uses a **self-financing** portfolio; see [§15.2](#152-self-financing-replication-harrisonpliska).

### 7.2 Why $\mu$ Disappears
$\mu$ enters $df$ and $dS$ only through the *same* combination $\mu S\,dt + \sigma S\,dz = dS$. Hedging away $dS$ removes the risk and its reward together. Equivalently, the stock and the option must have the same **market price of risk**:
$$\frac{\mu - r}{\sigma} = \frac{\mu_f - r}{\sigma_f}, \qquad \mu_f f= \frac{\partial f}{\partial t} + \mu S\frac{\partial f}{\partial S} + \frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}, \quad \sigma_f f = \sigma S\frac{\partial f}{\partial S}$$
Substituting and multiplying out reproduces (15.16), with the $\mu$ terms cancelling.

The effect of $\mu$ is not denied; it is already **contained in $S$**.

### 7.3 Reading the PDE as a P&L Equation
In the language of the Greeks (Chapter 19), with $\Theta = \partial f/\partial t$, $\Delta = \partial f/\partial S$, $\Gamma = \partial^2f/\partial S^2$:
$$\Theta + rS\Delta + \tfrac12\sigma^2S^2\Gamma = rf$$

**Numerical check with Example 15.6** ($S=42,\ K=40,\ r=10\%,\ \sigma=20\%,\ T=0.5$, call worth $4.7594$):

| Term | Value |
|---|---:|
| $\Theta$ | $-4.5591$ |
| $rS\Delta$ | $+3.2724$ |
| $\tfrac12\sigma^2S^2\Gamma$ (with $\Gamma = 0.04996$) | $+1.7627$ |
| **Sum** | $\mathbf{0.4759}$ |
| $rf = 0.10\times4.7594$ | $\mathbf{0.4759}$ ✓ |

A delta-hedged long option pays time decay $\Theta$ and collects gamma. They balance (after financing) only if realized volatility equals $\sigma$.

### 7.4 Boundary Conditions Select the Derivative
The PDE is the *same for every derivative* on the stock. What differs is the boundary condition:

| Derivative | Condition at $t = T$ |
|---|---|
| European call | $f = \max(S - K, 0)$ |
| European put | $f = \max(K - S, 0)$ |
| Forward | $f = S - K$ |
| Power contract | $f = S^n$ |
| Log contract | $f = \ln S$ |
| Cash-or-nothing call | $f = Q\cdot\mathbf 1_{\{S>K\}}$ |

### 7.5 Example 15.5 — The Forward Contract Satisfies the PDE
$$f = S - Ke^{-r(T-t)}: \qquad \frac{\partial f}{\partial t} = -rKe^{-r(T-t)}, \quad \frac{\partial f}{\partial S} = 1, \quad \frac{\partial^2f}{\partial S^2} = 0$$
$$\text{LHS} = -rKe^{-r(T-t)} + rS = r\left(S - Ke^{-r(T-t)}\right) = rf \ ✓$$

### 7.6 A Perpetual Derivative
A claim pays a fixed amount $Q$ when the stock price **first equals $H$**. Its value has no time dependence, so the PDE becomes an ODE:
$$rS\frac{df}{dS} + \frac12\sigma^2S^2\frac{d^2f}{dS^2} = rf$$

**General solution.** Try $f = S^m$:
$$\tfrac12\sigma^2m(m-1) + rm - r = 0 \iff (m-1)\left(\tfrac12\sigma^2m + r\right) = 0 \implies m = 1 \text{ or } m = -\frac{2r}{\sigma^2}$$
So $f = AS + BS^{-2r/\sigma^2}$, and the boundary conditions choose $A$ and $B$.

| Case | Boundary conditions | Value |
|---|---|---|
| $S < H$ | $f(0)=0,\ f(H)=Q$ → $B = 0$ | $f = Q\,\dfrac SH$ |
| $S > H$ | $f(\infty)=0,\ f(H)=Q$ → $A = 0$ | $f = Q\left(\dfrac SH\right)^{-2r/\sigma^2}$ (15.17) |

**Intuition for $S<H$:** Buy $Q/H$ shares and hold. When $S$ hits $H$ they are worth exactly $Q$. The replicating cost is $QS/H$, independent of $r$ and $\sigma$. Question 15.21 uses (15.17) to price a perpetual American put.

### 7.7 The Prices of Tradeable Derivatives
- Any $f(S,t)$ that **satisfies** (15.16) is the theoretical price of a derivative that could be traded without creating arbitrage.
- Any $f(S,t)$ that does **not** satisfy it cannot be a derivative's price without creating arbitrage.

| Function | Satisfies PDE? | Interpretation |
|---|---|---|
| $e^S$ | **No.** LHS $= (rS + \tfrac12\sigma^2S^2)e^S \neq re^S$ | Cannot be a traded price |
| $\dfrac{e^{(\sigma^2-2r)(T-t)}}S$ | **Yes** | Price of a claim paying $1/S_T$ at $T$ |

*(The second is the $n = -1$ case of Question 15.10: $\tfrac12\sigma^2(-1)(-2) + r(-2) = \sigma^2 - 2r$.)*

---

## 8. Section 15.7 — Risk-Neutral Valuation

### 8.1 The Argument
Hull calls this "without doubt the single most important tool for the analysis of derivatives."

1. The PDE (15.16) contains only $S,\ t,\ \sigma,\ r$. None depends on risk preferences. ($\mu$ would, but it dropped out.)
2. If risk preferences do not enter the equation, they cannot affect its solution.
3. So **any** set of preferences may be assumed when computing $f$, including the simplest: everyone is risk neutral.
4. In a risk-neutral world every asset earns $r$, and every expected cash flow is discounted at $r$.

### 8.2 The Three-Step Recipe
1. Assume the underlying's expected return is $r$ (set $\mu = r$).
2. Calculate the expected payoff.
3. Discount it at $r$.

$$f_0 = e^{-rT}\,\hat E[f_T]$$

> **What it does not say:** It does not claim investors *are* risk neutral. The result is valid in **all** worlds. Moving from a risk-neutral to a risk-averse world changes the expected payoff *and* the discount rate, and the two changes **offset exactly**.

### 8.3 Formal Link: Feynman–Kac
Let $f$ solve (15.16), and suppose $S$ follows $dS = rS\,dt + \sigma S\,d\hat z$ under $\mathbb Q$. Apply Itô's lemma to $e^{-rt}f(S_t,t)$:
$$d\left(e^{-rt}f\right) = e^{-rt}\underbrace{\left(\frac{\partial f}{\partial t} + rS\frac{\partial f}{\partial S} + \frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2} - rf\right)}_{=0\text{ by the BSM PDE}}dt + e^{-rt}\sigma S\frac{\partial f}{\partial S}\,d\hat z$$
With no drift (and mild integrability conditions), the discounted price is a **martingale**, so
$$f(S_t,t) = e^{-r(T-t)}\,\mathbb E^{\mathbb Q}\left[f_T \mid S_t\right]$$
**The PDE and the expectation are the same statement in two languages.** The measures are linked by Girsanov's theorem, $d\hat z = dz + \frac{\mu-r}\sigma dt$, which changes the drift but not $\sigma$.

### 8.4 Application: Forward Contract on a Stock
Payoff $S_T - K$. By risk-neutral valuation:
$$f = e^{-rT}\hat E(S_T - K) = e^{-rT}\hat E(S_T) - Ke^{-rT} \tag{15.18}$$
Setting $\mu = r$ in (15.4):
$$\hat E(S_T) = S_0e^{rT} \tag{15.19}$$
$$\implies f = S_0 - Ke^{-rT}$$
This agrees with equation (5.5) and, by Example 15.5, satisfies the PDE.

---

## 9. Section 15.8 — BSM Pricing Formulas

### 9.1 The Formulas
$$\boxed{c = S_0N(d_1) - Ke^{-rT}N(d_2)} \tag{15.20}$$
$$\boxed{p = Ke^{-rT}N(-d_2) - S_0N(-d_1)} \tag{15.21}$$
$$d_1 = \frac{\ln(S_0/K) + (r + \sigma^2/2)T}{\sigma\sqrt T}, \qquad d_2 = \frac{\ln(S_0/K) + (r - \sigma^2/2)T}{\sigma\sqrt T} = d_1 - \sigma\sqrt T$$

At a general time $t$, replace $S_0$ with $S$ and $T$ with $T - t$ (Hull's footnote 8).

**Two routes to the result:** solve the PDE with the payoff as boundary condition ([§15.1](#151-reducing-the-bsm-pde-to-the-heat-equation)), or evaluate
$$c = e^{-rT}\hat E[\max(S_T - K, 0)] \tag{15.22}$$
directly ([Appendix proof](#14-appendix--proof-of-the-bsm-formula-using-risk-neutral-valuation)).

### 9.2 Scope and Practical Inputs
- **American call, no dividends:** early exercise is never optimal (Section 11.5), so (15.20) also prices the American call.
- **American put:** *no exact analytic formula exists*, even without dividends. Use numerical methods (Chapter 21).
- **Interest rate:** use the zero-coupon risk-free rate for maturity $T$. This is exactly right when $r$ is a known function of time.
- **Time:** trading days remaining divided by trading days per year.

### 9.3 Understanding $N(d_1)$ and $N(d_2)$

**$N(d_2)$ is the risk-neutral probability of exercise.** Under $\mathbb Q$, $\ln S_T \sim \mathcal N[\ln S_0 + (r-\sigma^2/2)T,\ \sigma^2T]$, so
$$\mathbb Q(S_T > K) = 1 - N\!\left(\frac{\ln K - \ln S_0 - (r-\sigma^2/2)T}{\sigma\sqrt T}\right) = N(d_2)$$

**$S_0N(d_1)e^{rT}$ is the risk-neutral expected stock price when prices below $K$ are counted as zero:**
$$S_0N(d_1) = e^{-rT}\,\mathbb E^{\mathbb Q}\!\left[S_T\mathbf 1_{\{S_T>K\}}\right]$$

The strike is paid only when $S_T > K$, so the expected payoff is $S_0N(d_1)e^{rT} - KN(d_2)$. Discounting gives (15.20).

**Hull's factored form:**
$$c = \underbrace{e^{-rT}}_{\text{PV factor}}\ \underbrace{N(d_2)}_{\substack{\text{prob. of}\\\text{exercise}}}\Big[\underbrace{\frac{S_0e^{rT}N(d_1)}{N(d_2)}}_{\substack{\text{expected stock price}\\\text{given exercise}}} - \underbrace{K}_{\text{strike paid}}\Big]$$

**With the numbers of Example 15.6:** the probability of exercise is $73.49\%$. The expected stock price given exercise is $42e^{0.05}(0.77913)/0.73495 = 46.81$, and $e^{-0.05}(0.73495)(46.81 - 40) = 4.76$ ✓

> **Three common errors**
> 1. $N(d_2)$ is **not** the real-world probability of exercise. For that, replace $r$ with $\mu$ (Question 15.6).
> 2. $N(d_1)$ is **not** the $\mathbb Q$-probability of exercise. It is the option's **delta**, and also the exercise probability under a *different* measure ([§15.3](#153-nd_1-vs-nd_2-through-a-change-of-numeraire)).
> 3. $\partial c/\partial S = N(d_1)$ is true, but not "because $S$ multiplies $N(d_1)$." $d_1$ and $d_2$ depend on $S$ too; those extra terms cancel through the identity $SN'(d_1) = Ke^{-r(T-t)}N'(d_2)$ (Question 15.15).

### 9.4 The Replicating-Portfolio Reading
Equation (15.20) *is* a portfolio: long $N(d_1)$ shares financed partly by borrowing $Ke^{-rT}N(d_2)$. For Example 15.6: hold $0.7791$ shares ($\$32.72$) and borrow $\$27.96$, for a net cost of $\$4.76$.

### 9.5 Limiting Behavior

| Limit | $d_1, d_2$ | Call | Put |
|---|---|---|---|
| $S_0\to\infty$ | $\to+\infty$ | $S_0 - Ke^{-rT}$ (a forward) | $0$ |
| $S_0\to0$ | $\to-\infty$ | $0$ | $Ke^{-rT} - S_0$ |
| $\sigma\to0$, $S_0 > Ke^{-rT}$ | $\to+\infty$ | $S_0 - Ke^{-rT}$ | $0$ |
| $\sigma\to0$, $S_0 < Ke^{-rT}$ | $\to-\infty$ | $0$ | $Ke^{-rT} - S_0$ |
| $\sigma\to\infty$ | $d_1\to+\infty,\ d_2\to-\infty$ | $S_0$ | $Ke^{-rT}$ |

For $\sigma\to0$, the stock is virtually riskless and grows to $S_0e^{rT}$. The payoff is $\max(S_0e^{rT}-K,0)$, whose present value is $\max(S_0 - Ke^{-rT}, 0)$, consistent with the table. These limits are exactly the no-arbitrage bounds of Chapter 11.

---

## 10. Section 15.9 — Cumulative Normal Distribution Function

### 10.1 Tools
$N(x)$ has no closed form in elementary functions. Hull points to the tables at the end of the book and Excel's `NORMSDIST` (now also `NORM.S.DIST(x, TRUE)`). In Python use `scipy.stats.norm.cdf`, or the standard library:
$$N(x) = \tfrac12\left[1 + \text{erf}\!\left(\frac x{\sqrt2}\right)\right]$$

### 10.2 Polynomial Approximation
The 11th edition relies on Excel, but the classic approximation (Abramowitz & Stegun 26.2.17) remains useful in code without a math library:
$$N(x) \approx 1 - N'(x)\left(a_1k + a_2k^2 + a_3k^3 + a_4k^4 + a_5k^5\right), \quad x\ge0, \qquad N(x) = 1 - N(-x), \quad x<0$$
$$k = \frac1{1 + 0.2316419x}, \qquad N'(x) = \frac{e^{-x^2/2}}{\sqrt{2\pi}}$$

| $a_1$ | $a_2$ | $a_3$ | $a_4$ | $a_5$ |
|---:|---:|---:|---:|---:|
| 0.319381530 | −0.356563782 | 1.781477937 | −1.821255978 | 1.330274429 |

The maximum error, checked on a fine grid over $[-8, 8]$, is $7.5\times10^{-8}$.

| $x$ | $k$ | $N'(x)$ | Approximation | Exact |
|---:|---:|---:|---:|---:|
| 0.7693 | 0.848751 | 0.296755 | 0.7791425 | 0.7791424 |
| 0.6278 | 0.873039 | 0.327586 | 0.7349326 | 0.7349325 |

### 10.3 Example 15.6 — Complete BSM Calculation
**Data:** $S_0 = 42$, $K = 40$, $r = 10\%$, $\sigma = 20\%$, $T = 0.5$.

$$d_1 = \frac{\ln(42/40) + (0.1 + 0.2^2/2)(0.5)}{0.2\sqrt{0.5}} = \mathbf{0.7693}, \qquad d_2 = 0.7693 - 0.1414 = \mathbf{0.6278}$$
$$Ke^{-rT} = 40e^{-0.05} = 38.049$$

| $N(0.7693)$ | $N(0.6278)$ | $N(-0.7693)$ | $N(-0.6278)$ |
|---:|---:|---:|---:|
| 0.7791 | 0.7349 | 0.2209 | 0.2651 |

$$c = 42(0.7791) - 38.049(0.7349) = \mathbf{4.76}$$
$$p = 38.049(0.2651) - 42(0.2209) = \mathbf{0.81}$$

**Put–call parity check:** $c - p = 4.7594 - 0.8086 = 3.9508$ and $S_0 - Ke^{-rT} = 42 - 38.0492 = 3.9508$ ✓

**Break-even (ignoring the time value of money):**
- Call buyer: the stock must rise by $\$2.76$, to $\$44.76 = 40 + 4.76$.
- Put buyer: the stock must fall by $\$2.81$, to $\$39.19 = 40 - 0.81$.

---

## 11. Section 15.10 — Warrants and Employee Stock Options

### 11.1 What Makes Them Different
Exercise of a **regular call** has no effect on the number of shares: the writer delivers existing shares. Exercise of a **warrant** or **employee stock option (ESO)** makes the company **issue new shares** at the strike. Since the strike is below the market price, existing shareholders are diluted.

### 11.2 Business Snapshot 15.3 — Do Not Adjust *Outstanding* Warrants for Dilution
A company has 100,000 shares worth $\$50$ each. It surprises the market by granting 100,000 options with a $\$50$ strike.

- **On announcement**, if the market sees little offsetting benefit, the price falls immediately, say to $\$45$. The dilution cost is $\$5$ per share, or $\$500{,}000$ in total.
- **Three years later** the price is $\$100$ and all options are exercised.
  - *Flawed argument:* the 100,000 shares worth $\$100$ merge with 100,000 shares bought at $\$50$, so the price drops to $\$75$ and employees gain only $\$25$.
  - *Correct argument:* the market has been **anticipating** the exercise. It is already in the $\$100$ price. The payoff is $\mathbf{\$50}$ per option.

> **Principle:** In an efficient market, dilution is reflected in the stock price as soon as the warrants are announced. It must not be taken into account a second time in valuation.

### 11.3 Cost of a *Contemplated* Issue — Derivation
Now the stock price does **not** yet reflect the issue. Let there be $N$ shares worth $S_0$ each, and let the company consider issuing $M$ options with strike $K$, with no compensating benefits.

1. Company value today: $NS_0$, unchanged by the issue. At $T$, equity plus warrants are worth $NS_T$, where $S_T$ is the share price *had there been no issue*.
2. On exercise, cash $MK$ comes in, for a total of $NS_T + MK$ spread over $N + M$ shares:
$$\text{Share price after exercise} = \frac{NS_T + MK}{N + M}$$
3. Payoff per option:
$$\frac{NS_T + MK}{N+M} - K = \frac{N}{N+M}(S_T - K)$$

So each option is worth $\frac N{N+M}$ regular calls:
$$\boxed{W = \frac N{N+M}\,c_{\text{BSM}}(S_0,K,r,\sigma,T)}$$
$$\text{Total cost} = MW, \qquad \text{Fall in stock price} = \frac{MW}N = \frac M{N+M}\,c_{\text{BSM}}$$

**Exercise is optimal exactly when $S_T > K$**, since the payoff is a positive multiple of $S_T - K$.

### 11.4 Example 15.7
**Data:** $N = 1{,}000{,}000$ shares at $\$40$; $M = 200{,}000$ warrants; $K = \$60$; $T = 5$; $r = 3\%$; $\sigma = 30\%$.

$$d_1 = -0.0454, \quad d_2 = -0.7162, \quad N(d_1) = 0.4819, \quad N(d_2) = 0.2369$$
$$c = 40(0.4819) - 60e^{-0.15}(0.2369) = \$7.04$$
$$W = \frac{1{,}000{,}000}{1{,}200{,}000}\times7.04 = \mathbf{\$5.87}$$
$$\text{Total cost} = 200{,}000\times5.87 = \mathbf{\$1.17\text{ million}}$$
The price should fall by $\$1.17$ to $\mathbf{\$38.83}$ on announcement.

### 11.5 Which Formula, When?

| Situation | Stock price you observe | Value per warrant |
|---|---|---|
| **Contemplated issue**, not yet known to the market | Pre-announcement $S_0$ | $\dfrac N{N+M}\,c(S_0)$ |
| **Outstanding warrants**, Hull's recommendation | Post-announcement $S$ | $c(S)$, no dilution factor |
| **Outstanding warrants**, equity-plus-warrants modeled as lognormal (footnote 9) | Post-announcement $S$ | Solve $W = \dfrac N{N+M}\,c\!\left(S + \dfrac MNW\right)$ |

> **Trap:** The $\frac MNW$ term belongs **only** in the third row. Adding it to a *pre-announcement* price double-counts the warrants. For Example 15.7 that mistake gives $\$6.39$ instead of $\$5.87$. Full analysis in [§15.6](#156-galaischneller-warrant-valuation-fixed-point).

---

## 12. Section 15.11 — Implied Volatilities

### 12.1 Definition
Volatility is the one BSM input that cannot be observed directly. The **implied volatility** is the $\sigma$ that makes the BSM price equal the **market price**. The formula cannot be inverted algebraically, but
$$\text{Vega} = \frac{\partial c}{\partial\sigma} = S_0\sqrt T\,N'(d_1) > 0$$
so $c$ is strictly increasing in $\sigma$. It rises from $\max(S_0 - Ke^{-rT},0)$ to $S_0$, so any market price strictly between these bounds has **exactly one** implied volatility.

### 12.2 Hull's Example by Bisection
**Data:** $c_{\text{mkt}} = 1.875$, $S_0 = 21$, $K = 20$, $r = 10\%$, $T = 0.25$.

| Trial $\sigma$ | BSM price | Verdict | New bracket |
|---:|---:|---|---|
| 0.2000 | 1.7647 | too low | $\sigma > 0.20$ |
| 0.3000 | 2.1010 | too high | $[0.20, 0.30]$ |
| 0.2500 | 1.9268 | too high | $[0.20, 0.25]$ |
| 0.2250 | 1.8438 | too low | $[0.225, 0.25]$ |
| 0.2375 | 1.8849 | too high | $[0.225, 0.2375]$ |
| 0.23125 | 1.8642 | too low | $[0.23125, 0.2375]$ |
| 0.234375 | 1.8745 | too low | $[0.234375, 0.2375]$ |

The solution is $\sigma_{\text{imp}} = 0.2345$, i.e. $\mathbf{23.5\%}$ per annum. Bisection halves the bracket at each step: a width of $0.1$ needs about 17 steps to reach $10^{-6}$. Newton–Raphson needs 3 or 4 ([§15.4](#154-implied-volatility-newtonraphson-and-closed-form-seeds)).

### 12.3 How Traders Use Implied Volatility
- Historical volatility is **backward looking**; implied volatility is **forward looking**.
- Traders often *quote* implied volatility rather than price, because it is less variable than the option price.
- Implied volatilities of actively traded options are used to price other options on the same asset (interpolating the volatility surface, Chapter 20).
- For American options, the same search is run on a binomial tree.

### 12.4 The VIX Index
The CBOE's **SPX VIX** is an index of the implied volatility of **30-day** options on the S&P 500, computed from a wide range of calls and puts. It is known as the "fear factor." A value of 15 means a 30-day implied volatility of about 15%.

- Futures on the VIX began trading in 2004 and options in 2006. One futures contract is on $\$1{,}000$ times the index.
- An option on the S&P 500 is a bet on the index level *and* on volatility. A VIX contract is a bet **only on volatility**.

**Example 15.8:** Buy an April VIX futures at $18.5$ and close out at $19.3$:
$$\text{Gain} = (19.3 - 18.5)\times1{,}000 = \mathbf{\$800}$$

**History (Figure 15.4, January 2004 – June 2020):**

| Period | VIX behavior |
|---|---|
| 2004 – mid-2007 | Mostly 10–20 |
| Second half of 2007 | Reached 30 |
| October–November 2008 | Record **80** after Lehman's bankruptcy |
| Early 2010 | Back to more normal levels |
| After 2010 | Several spikes from market stress |
| 2020 | Another big increase from COVID-19 |

The CBOE also publishes volatility indices on other stock indices, commodities, interest rates, currencies and some single stocks, and even the **VVIX** (the volatility of the VIX).

**How it is calculated (Section 26.16).** The VIX does not invert BSM. It is a **model-free variance swap rate** built from out-of-the-money options:
$$\hat E(\bar V)\,T = 2\sum_i\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i) - \left(\frac{F_0}{K^*} - 1\right)^2$$
where $Q(K_i)$ is the price of the out-of-the-money option with strike $K_i$ and $K^*$ is the first strike below $F_0$. The $1/K^2$ weights come from replicating the log contract of Question 15.9.

---

## 13. Section 15.12 — Dividends

### 13.1 Setup
The amounts and timing of dividends during the option's life are assumed known with certainty, which is reasonable for short-lived options. For long-lived options a known dividend **yield** is more usual (Chapter 17).
- The relevant date is the **ex-dividend date**.
- "Dividend" means the **reduction in the stock price** on that date. If the price usually falls by 80% of a $\$1$ dividend for tax reasons, use $D = \$0.80$.

### 13.2 European Options
Split the stock price into two components:
$$S_0 = \underbrace{PV(D)}_{\text{riskless: dividends during the option's life}} + \underbrace{S_0^*}_{\text{risky}}$$
By maturity the dividends have been paid and the riskless part is gone, so the option is really an option on the risky part. Hence use BSM with
$$\boxed{S_0^* = S_0 - \sum_iD_ie^{-rt_i}}$$
and with $\sigma$ equal to the volatility of the **risky component** $S^*$. Count only dividends whose *ex-dividend dates* fall within the option's life.

**Footnote 13 (volatility adjustment).** $S$ and $S^*$ cannot both follow GBM. At time zero, approximately,
$$\sigma_{S^*} \approx \sigma_S\,\frac{S_0}{S_0 - PV(D)}$$

### 13.3 Example 15.9 — European Call with Two Dividends
**Data:** $S_0 = K = 40$, $\sigma = 30\%$, $r = 9\%$, $T = 0.5$; $\$0.50$ dividends at 2 and 5 months.

$$PV(D) = 0.5e^{-0.09\times2/12} + 0.5e^{-0.09\times5/12} = 0.9742$$
$$S_0^* = 40 - 0.9742 = 39.0258$$
$$d_1 = \frac{\ln(39.0258/40) + (0.09 + 0.3^2/2)(0.5)}{0.3\sqrt{0.5}} = 0.2020, \qquad d_2 = -0.0102$$
$$N(d_1) = 0.5800, \qquad N(d_2) = 0.4959$$
$$c = 39.0258(0.5800) - 40e^{-0.045}(0.4959) = \mathbf{\$3.67}$$

**The debate.** Critics argue that volatility should apply to $S$ itself, not to $S$ less the PV of dividends. Hull's response:
- It matters if volatility comes from *historical data*. In practice it is *implied* from other options. If the same model is used to imply and to apply volatility, prices are not highly model dependent.
- Practitioners usually value European options off the **forward price** (Black's model, Chapter 18), which avoids estimating the income explicitly. The volatility of the forward price equals the volatility of $S$ minus the PV of dividends.

### 13.4 American Calls: When Can Early Exercise Be Optimal?
With dividends $D_1,\ldots,D_n$ at $t_1<\cdots<t_n$, exercise can only be optimal **immediately before** an ex-dividend date.

**At the final date $t_n$:**
- Exercise: receive $S(t_n) - K$.
- Hold: the price drops to $S(t_n) - D_n$ and, by (11.4), the option is worth more than $S(t_n) - D_n - Ke^{-r(T-t_n)}$.

So holding is better whenever
$$D_n \le K\left[1 - e^{-r(T-t_n)}\right] \tag{15.23}$$
Conversely, if
$$D_n > K\left[1 - e^{-r(T-t_n)}\right] \tag{15.24}$$
exercise is optimal for a sufficiently high $S(t_n)$. This tends to happen when $t_n$ is close to $T$ and the dividend is large.

**At earlier dates $t_i$, $i<n$:** exercise is not optimal if
$$D_i \le K\left[1 - e^{-r(t_{i+1}-t_i)}\right] \approx Kr(t_{i+1} - t_i) \tag{15.25}$$

**Intuition:** compare the **dividend captured** by exercising with the **interest lost** by paying $K$ early. With $K$ close to the stock price, (15.25) holds when the dividend yield is below the risk-free rate. *In low-interest environments this often fails.*

**Conclusions:**
1. The most likely early-exercise time is just before the **final** ex-dividend date.
2. If (15.23) holds *and* (15.25) holds for all $i<n$, early exercise is never optimal, and the American call can be valued as European.

### 13.5 Black's Approximation
Compute two European prices and take the larger:
$$C \approx \max\big(\underbrace{c_T}_{\text{matures at }T},\ \underbrace{c_{t_n}}_{\text{matures just before }t_n}\big)$$
- $c_T$: subtract the PV of **all** dividends.
- $c_{t_n}$: maturity $t_n$; subtract the PV of dividends **before** $t_n$ only.

It is an approximation because it in effect makes the holder decide *at time zero* whether to exercise at $t_n$ or $T$.

**Worked example — the American version of Example 15.9:**

*Early-exercise test:*

| Date | Threshold | Dividend | Early exercise possible? |
|---|---:|---:|---|
| $t_1 = 2$ months | $40(1 - e^{-0.09\times3/12}) = 0.8900$ | 0.50 | **No** |
| $t_2 = 5$ months | $40(1 - e^{-0.09\times1/12}) = 0.2989$ | 0.50 | **Yes** |

*Two European prices:*
- $c_T = \$3.67$ (from above).
- $c_{t_2}$: $S_0^* = 40 - 0.5e^{-0.015} = 39.5074$, $T = 5/12$, giving $\$3.52$.

$$C \approx \max(3.67, 3.52) = \mathbf{\$3.67}$$
A 6,000-step binomial tree on the risky component gives $\$3.72$. The $\$0.05$ gap is the value of being able to decide *later*.

---

## 14. Appendix — Proof of the BSM Formula Using Risk-Neutral Valuation

### 14.1 Key Result
If $V$ is lognormally distributed and the standard deviation of $\ln V$ is $w$, then
$$\boxed{E[\max(V-K,0)] = E(V)N(d_1) - KN(d_2)} \tag{15A.1}$$
$$d_1 = \frac{\ln[E(V)/K] + w^2/2}w, \qquad d_2 = \frac{\ln[E(V)/K] - w^2/2}w$$

### 14.2 Proof
**Step 1 — Write the expectation.** With $g(V)$ the density of $V$:
$$E[\max(V-K,0)] = \int_K^\infty(V-K)\,g(V)\,dV \tag{15A.2}$$

**Step 2 — Standardize.** $\ln V$ is normal with SD $w$ and, from $E(V) = e^{m+w^2/2}$, mean
$$m = \ln[E(V)] - \frac{w^2}2 \tag{15A.3}$$
Let
$$Q = \frac{\ln V - m}w \sim \mathcal N(0,1), \qquad h(Q) = \frac1{\sqrt{2\pi}}e^{-Q^2/2} \tag{15A.4}$$
Then $V = e^{Qw+m}$, $g(V)dV = h(Q)dQ$, and $V = K$ corresponds to $Q = (\ln K - m)/w$.

**Step 3 — Split:**
$$E[\max(V-K,0)] = \int_{(\ln K-m)/w}^\infty e^{Qw+m}h(Q)\,dQ - K\int_{(\ln K-m)/w}^\infty h(Q)\,dQ \tag{15A.5}$$

**Step 4 — Complete the square:**
$$e^{Qw+m}h(Q) = \frac1{\sqrt{2\pi}}e^{(-Q^2+2Qw+2m)/2} = \frac1{\sqrt{2\pi}}e^{[-(Q-w)^2+2m+w^2]/2} = e^{m+w^2/2}\,h(Q-w)$$
So
$$E[\max(V-K,0)] = e^{m+w^2/2}\int_{(\ln K-m)/w}^\infty h(Q-w)\,dQ - K\int_{(\ln K-m)/w}^\infty h(Q)\,dQ \tag{15A.6}$$

**Step 5 — First integral.** Substituting $y = Q - w$:
$$1 - N\!\left(\frac{\ln K-m}w - w\right) = N\!\left(\frac{-\ln K+m}w + w\right) = N\!\left(\frac{\ln[E(V)/K] + w^2/2}w\right) = N(d_1)$$
after inserting $m$ from (15A.3).

**Step 6 — Second integral:**
$$1 - N\!\left(\frac{\ln K-m}w\right) = N\!\left(\frac{m-\ln K}w\right) = N\!\left(\frac{\ln[E(V)/K] - w^2/2}w\right) = N(d_2)$$

**Step 7 — Combine**, using $e^{m+w^2/2} = E(V)$:
$$E[\max(V-K,0)] = E(V)N(d_1) - KN(d_2) \qquad\blacksquare$$

### 14.3 From the Key Result to BSM
$$c = e^{-rT}\hat E[\max(S_T-K,0)] \tag{15A.7}$$
In a risk-neutral world $S_T$ is lognormal with $\hat E(S_T) = S_0e^{rT}$ and $w = \sigma\sqrt T$. Applying the key result:
$$c = e^{-rT}\left[S_0e^{rT}N(d_1) - KN(d_2)\right] = S_0N(d_1) - Ke^{-rT}N(d_2)$$
$$d_1 = \frac{\ln[S_0e^{rT}/K] + \sigma^2T/2}{\sigma\sqrt T} = \frac{\ln(S_0/K) + (r+\sigma^2/2)T}{\sigma\sqrt T}, \qquad d_2 = d_1 - \sigma\sqrt T \qquad\blacksquare$$

> **Why the key result matters beyond this chapter:** It needs only that $V$ is lognormal, with *any* mean $E(V)$. The same three lines give Black's model for futures options (Ch. 18), currency and index options (Ch. 17), bond options, caps and swaptions (Ch. 29).

---

## 15. Advanced Quantitative & Practitioner Extensions

### 15.1 Reducing the BSM PDE to the Heat Equation

**Goal.** Turn $\dfrac{\partial V}{\partial t} + rS\dfrac{\partial V}{\partial S} + \dfrac12\sigma^2S^2\dfrac{\partial^2V}{\partial S^2} - rV = 0$ into $u_\tau = u_{xx}$.

**Step 1 — Change variables:**
$$x = \ln\frac SK, \qquad \tau = \tfrac12\sigma^2(T-t), \qquad V(S,t) = K\,v(x,\tau), \qquad k = \frac{2r}{\sigma^2}$$
Then
$$V_t = -\tfrac12\sigma^2Kv_\tau, \qquad SV_S = Kv_x, \qquad S^2V_{SS} = K(v_{xx} - v_x)$$
Substituting and dividing by $\tfrac12\sigma^2K$:
$$v_\tau = v_{xx} + (k-1)v_x - kv$$
The logarithm made the coefficients **constant**; reversing time made it a **forward** parabolic equation with an *initial* condition.

**Step 2 — Remove the $v_x$ and $v$ terms.** Set $v = e^{\alpha x+\beta\tau}u(x,\tau)$:
$$\beta u + u_\tau = \alpha^2u + 2\alpha u_x + u_{xx} + (k-1)(\alpha u + u_x) - ku$$
The $u_x$ term vanishes if $2\alpha + (k-1) = 0$. The $u$ term vanishes if $\beta = \alpha^2 + (k-1)\alpha - k$. Hence
$$\alpha = -\tfrac12(k-1), \qquad \beta = -\tfrac14(k+1)^2$$
$$\boxed{\frac{\partial u}{\partial\tau} = \frac{\partial^2u}{\partial x^2}}, \qquad -\infty<x<\infty,\ \tau>0$$

**Step 3 — Initial condition for a call.** From $v(x,0) = \max(e^x-1,0)$:
$$u_0(x) = \max\!\left(e^{\frac12(k+1)x} - e^{\frac12(k-1)x},\ 0\right)$$

**Step 4 — Green's function.** The fundamental solution is a Gaussian with variance $2\tau$:
$$u(x,\tau) = \frac1{2\sqrt{\pi\tau}}\int_{-\infty}^\infty u_0(y)\,e^{-(x-y)^2/4\tau}\,dy$$
Substitute $y = x + \sqrt{2\tau}\,q$. The payoff is non-zero for $q > -x/\sqrt{2\tau}$:
$$u = I_+ - I_-, \qquad I_\pm = \frac1{\sqrt{2\pi}}\int_{-x/\sqrt{2\tau}}^\infty e^{\frac12(k\pm1)(x+\sqrt{2\tau}q)}e^{-q^2/2}\,dq$$
Completing the square:
$$I_\pm = e^{\frac12(k\pm1)x + \frac14(k\pm1)^2\tau}\,N(d_\pm), \qquad d_\pm = \frac x{\sqrt{2\tau}} + \tfrac12(k\pm1)\sqrt{2\tau}$$

**Step 5 — Undo the transformations.** Since $\sqrt{2\tau} = \sigma\sqrt{T-t}$,
$$d_\pm = \frac{\ln(S/K) + (r\pm\frac12\sigma^2)(T-t)}{\sigma\sqrt{T-t}} \implies d_+ = d_1,\ d_- = d_2$$
In $V = Ke^{\alpha x+\beta\tau}(I_+-I_-)$:
- $I_+$ term: the exponent of $x$ is $-\tfrac12(k-1)+\tfrac12(k+1) = 1$ and that of $\tau$ is $0$, giving $Ke^x = S$.
- $I_-$ term: the exponent of $x$ is $0$ and that of $\tau$ is $\tfrac14[(k-1)^2-(k+1)^2] = -k$, with $k\tau = r(T-t)$.

$$V = SN(d_1) - Ke^{-r(T-t)}N(d_2) \qquad\blacksquare$$

**Numerical check (Example 15.6):** $k = 5$, $x = 0.048790$, $\tau = 0.01$. Numerical integration of the Green's function gives $u = 0.143536$ and $V = Ke^{\alpha x+\beta\tau}u = 4.7594$ ✓

**Physical reading:** "heat" is transformed option value, and it diffuses in log-price space. Diffusion smooths, so the kink at $K$ becomes a smooth price for any $\tau>0$. It also explains why running time the wrong way (recovering a payoff from smooth prices) is ill-posed and numerically unstable.

---

### 15.2 Self-Financing Replication (Harrison–Pliska)

#### (a) The definition
Hold $\phi_t$ shares and $\psi_t$ units of the money market account, $dB = rB\,dt$:
$$\Pi_t = \phi_tS_t + \psi_tB_t$$
The strategy is **self-financing** if
$$d\Pi_t = \phi_t\,dS_t + \psi_t\,dB_t$$
All changes in value come from price moves; no cash enters or leaves.

**This is a restriction, not an identity.** Itô's product rule gives
$$d\Pi = \phi\,dS + \psi\,dB + \underbrace{S\,d\phi + d\langle\phi,S\rangle + B\,d\psi}_{\text{must equal }0}$$
The discrete origin is transparent. At $t+\Delta t$ you rebalance at the *new* prices, and the trade must cost nothing:
$$S_{t+\Delta t}\,\Delta\phi + B_{t+\Delta t}\,\Delta\psi = 0 \iff S_t\,\Delta\phi + \Delta S\,\Delta\phi + B_{t+\Delta t}\,\Delta\psi = 0$$
The $\Delta S\,\Delta\phi$ term is the source of $d\langle\phi,S\rangle$.

#### (b) Rigorous derivation of the PDE
Require $\Pi_t = f(S_t,t)$ for all $t$. Compare
$$df = \left(f_t + \tfrac12\sigma^2S^2f_{SS}\right)dt + f_S\,dS \quad\text{with}\quad d\Pi = \phi\,dS + r\psi B\,dt$$
- Match $dS$: $\phi = f_S$.
- Then $\psi B = f - Sf_S$.
- Match $dt$: $f_t + \tfrac12\sigma^2S^2f_{SS} = r(f - Sf_S)$, which is (15.16).

If $f_T$ is the payoff, the strategy **replicates** it at cost $f_0$, and no-arbitrage makes $f_0$ the price. No step ignored $d\phi$.

#### (c) What exactly is right and wrong in Hull's §15.6?
Hull's portfolio $\Pi = -f + f_SS$ contains no cash account. Taken literally as a value process with a continuously updated $f_S$,
$$d(f_SS) = f_S\,dS + S\,df_S + d\langle f_S,S\rangle$$
so $d\Pi\ne-df+f_S\,dS$. That portfolio is *not* self-financing: rebalancing needs cash of $S\,df_S + d\langle f_S,S\rangle$.

The argument is repaired by **freezing** the hedge ratio at its time-$t$ value over $[t,t+\Delta t]$. Then no trade occurs *inside* the interval and
$$\Delta\Pi = -\Delta f + f_S(S_t,t)\,\Delta S$$
is an exact statement about the **gain**. Rebalancing happens at $t+\Delta t$ at market prices, a zero-NPV trade funded from cash.

> **A subtlety.** With the ratio frozen, equation (15.13) is exact, but the portfolio is still not *perfectly* riskless for finite $\Delta t$. A second-order expansion leaves the residual
> $$\Delta\Pi - r\Pi\Delta t \approx -\tfrac12\Gamma\sigma^2S^2\left(\epsilon^2-1\right)\Delta t, \qquad E(\epsilon^2-1) = 0$$
> Each term has mean zero and is of order $\Delta t$. Over $M = T/\Delta t$ roughly uncorrelated steps the total variance is of order $M(\Delta t)^2 = T\Delta t\to0$. So the derivation becomes exact in the **limit**, in mean square, and not at any finite $\Delta t$.

**Verified by simulation** (short one call of Example 15.6, $\mu = 15\%$, 40,000 paths, start with the BSM premium):

| Rebalancings over 6 months | Mean P&L | SD of P&L | $\sqrt{\pi/4}\cdot\text{Vega}\cdot\sigma/\sqrt M$ |
|---:|---:|---:|---:|
| 12 | −0.002 | 0.466 | 0.451 |
| 63 | 0.000 | 0.207 | 0.197 |
| 252 | 0.000 | 0.104 | 0.098 |
| 1,008 | 0.000 | 0.053 | 0.049 |

The mean is zero to within sampling error **although the stock drifts at 15%, not $r$**: the hedging cost does not depend on $\mu$. The SD halves when $M$ quadruples. The last column is the standard approximation for an at-the-money option, which is close even though this call is slightly in the money.

#### (d) Why Itô and not Stratonovich
The Itô integral evaluates the holding at the **start** of each interval: $\sum\phi_{t_i}(S_{t_{i+1}}-S_{t_i})$. You choose the position, *then* the price moves. The Stratonovich integral uses the average of start and end holdings, which needs knowledge of the future price:
$$\int\phi\circ dS = \int\phi\,dS + \tfrac12\langle\phi,S\rangle_T$$

**Consequence.** Stratonovich calculus obeys the ordinary chain rule, $df = f_t\,dt + f_S\circ dS$. Hedging with it would give $f_t + rSf_S = rf$: the $\frac12\sigma^2S^2f_{SS}$ term disappears, and an option would be worth only $\max(S_0-Ke^{-rT},0)$. The gamma term *is* the price of not being able to see ahead.

#### (e) The two fundamental theorems
- **First:** no arbitrage $\iff$ an equivalent martingale measure $\mathbb Q$ exists (with technical conditions in continuous time).
- **Second:** the market is **complete** $\iff$ $\mathbb Q$ is unique. In BSM there is one Brownian motion and one risky asset, so $\frac{\mu-r}\sigma$ is uniquely determined, and every suitably integrable claim is attainable.
- **Admissibility:** wealth must be bounded below (or an equivalent condition) to rule out doubling strategies, which are self-financing yet create "free" money.
- With stochastic volatility or jumps, completeness fails: many $\mathbb Q$ are consistent with the stock price, and option prices are needed to pin one down.

---

### 15.3 $N(d_1)$ vs. $N(d_2)$ Through a Change of Numeraire
Any positive traded asset $U$ (paying no income) can serve as a **numeraire**, with a measure under which all prices divided by $U$ are martingales:
$$f_0 = U_0\,\mathbb E^{U}\!\left[\frac{f_T}{U_T}\right]$$

| Measure | Numeraire | Drift of $S$ | Drift of $\ln S$ | $P(S_T>K)$ |
|---|---|---|---|---|
| $\mathbb P$ | none | $\mu$ | $\mu-\frac12\sigma^2$ | $N(d_2)$ with $r\to\mu$ |
| $\mathbb Q$ | Money market $e^{rt}$ | $r$ | $r-\frac12\sigma^2$ | $N(d_2)$ |
| $\mathbb Q^S$ | Stock $S_t$ | $r+\sigma^2$ | $r+\frac12\sigma^2$ | $N(d_1)$ |

**Derivation of the stock measure.** Define
$$\frac{d\mathbb Q^S}{d\mathbb Q} = \frac{S_T/S_0}{e^{rT}} = \exp\!\left(\sigma\hat z_T - \tfrac12\sigma^2T\right)$$
By Girsanov, $z^S_t = \hat z_t - \sigma t$ is a Wiener process under $\mathbb Q^S$. So $d\ln S = (r-\frac12\sigma^2)dt + \sigma(dz^S+\sigma\,dt) = (r+\frac12\sigma^2)dt + \sigma\,dz^S$, and
$$\mathbb Q^S(S_T>K) = N\!\left(\frac{\ln(S_0/K)+(r+\frac12\sigma^2)T}{\sigma\sqrt T}\right) = N(d_1)$$

**BSM in two lines, with no integration.** Split the payoff and use the natural numeraire for each piece:
$$c = \underbrace{e^{-rT}\mathbb E^{\mathbb Q}[S_T\mathbf 1_{\{S_T>K\}}]}_{\text{asset-or-nothing}} - \underbrace{Ke^{-rT}\mathbb E^{\mathbb Q}[\mathbf 1_{\{S_T>K\}}]}_{K\,\times\,\text{cash-or-nothing}} = S_0\,\mathbb Q^S(S_T>K) - Ke^{-rT}\,\mathbb Q(S_T>K)$$

**Intuition.** $\mathbb Q^S$ weights each outcome in proportion to $S_T$, so high-price states get more weight and $N(d_1)>N(d_2)$. In Example 15.6: $77.9\%$ against $73.5\%$. The gap in $d$, $\sigma\sqrt T$, is the convexity adjustment.

**Connections:**
- **Chapter 13 (Appendix):** in the binomial tree, $N(d_2)$ is the limit of the binomial probability with $p$, and $N(d_1)$ the limit with $p^* = pu\,e^{-r\Delta t}$. That $p^*$ is the up-probability under the stock numeraire.
- **Chapter 28:** the same technique with a zero-coupon bond or annuity as numeraire gives bond options, caplets and swaptions, and handles stochastic interest rates.

---

### 15.4 Implied Volatility: Newton–Raphson and Closed-Form Seeds

#### (a) The iteration
$$\sigma_{n+1} = \sigma_n - \frac{c_{\text{BSM}}(\sigma_n) - c_{\text{mkt}}}{\text{Vega}(\sigma_n)}, \qquad \text{Vega} = S_0\sqrt T\,N'(d_1)$$

**Hull's example** ($c = 1.875,\ S_0 = 21,\ K = 20,\ r = 10\%,\ T = 0.25$), starting at $\sigma_0 = 20\%$:

| $n$ | $\sigma_n$ | $c(\sigma_n)$ | Error | Vega |
|---:|---:|---:|---:|---:|
| 0 | 0.200000000 | 1.764674040 | $-1.1\times10^{-1}$ | 3.0711 |
| 1 | 0.235923692 | 1.879669844 | $+4.7\times10^{-3}$ | 3.3140 |
| 2 | 0.234514559 | 1.875005437 | $+5.4\times10^{-6}$ | 3.3062 |
| 3 | 0.234512914 | 1.875000000 | $+7.5\times10^{-12}$ | 3.3062 |

The number of correct digits roughly doubles at each step (**quadratic convergence**).

#### (b) A starting value that cannot fail
Using $\partial^2c/\partial\sigma^2 = \text{Vega}\cdot\dfrac{d_1d_2}\sigma$, the price is convex in $\sigma$ below the inflection point and concave above it. The inflection point is where $d_1d_2 = 0$:
$$\sigma^* = \sqrt{\frac2T\left|\ln\frac{S_0}K + rT\right|}$$
Starting at $\sigma^*$ (Manaster–Koehler) guarantees **monotone** convergence for any arbitrage-free price. Here $\sigma^* = 0.7683$ and Newton reaches 12-digit accuracy in 4 steps: $0.7683\to0.2510\to0.23471\to0.234512946\to0.234512914$.

From a poor seed, deep in- or out-of-the-money options have vega near zero and Newton can jump to a negative $\sigma$. Production code therefore keeps a **bracket** and falls back to bisection (as in the [toolkit](#17-python-toolkit)), and works with the out-of-the-money option.

#### (c) Brenner–Subrahmanyam ATM approximation
Let the option be struck **at the forward**, $K = S_0e^{rT}$. Then $d_1 = \frac12\sigma\sqrt T = -d_2$ and
$$c = S_0\left[2N\!\left(\tfrac12\sigma\sqrt T\right) - 1\right]$$
Since $N(x) = \frac12 + \frac x{\sqrt{2\pi}} + O(x^3)$,
$$\boxed{c = p \approx \frac{S_0\sigma\sqrt T}{\sqrt{2\pi}} \approx 0.4\,S_0\sigma\sqrt T} \qquad\Longrightarrow\qquad \sigma \approx \frac c{S_0}\sqrt{\frac{2\pi}T}$$

*Check:* $S_0 = 50$, $\sigma = 30\%$, $T = 0.25$, struck at the forward: approximation $2.992$; exact $2.989$.

**When struck at the spot** with $r\neq0$, add half the parity difference: $c \approx \frac{S_0\sigma\sqrt T}{\sqrt{2\pi}} + \frac{S_0-Ke^{-rT}}2$. For the option in Question 15.3 this gives $2.992 + 0.617 = 3.609$ against an exact call price of $3.610$.

**Trader's uses:** (i) at-the-money options are nearly **linear in volatility**; (ii) at-the-money vega $\approx0.4S_0\sqrt T$; (iii) an ATM-forward straddle costs about $0.8S_0\sigma\sqrt T$, which is the expected absolute move of the stock.

#### (d) Corrado–Miller: away from the money
With $X = Ke^{-rT}$:
$$\sigma\sqrt T \approx \frac{\sqrt{2\pi}}{S_0+X}\left[c - \frac{S_0-X}2 + \sqrt{\left(c-\frac{S_0-X}2\right)^2 - \frac{(S_0-X)^2}\pi}\,\right]$$
For Hull's example it gives $23.24\%$ (true value $23.45\%$). The simple Brenner–Subrahmanyam formula gives $44.8\%$, because the option is well in the money relative to the forward and the formula mistakes intrinsic value for volatility value.

---

### 15.5 Discrete Dividends: Roll–Geske–Whaley, Black, and Model Choice

#### (a) The RGW exact formula (one known dividend)
One dividend $D$ at $t_1<T$. If $D\le K[1-e^{-r(T-t_1)}]$ early exercise is never optimal, so use the European formula. Otherwise let $S^* = S_0 - De^{-rt_1}$, with $\sigma$ the volatility of the risky component:
$$C = S^*N(b_1) + S^*M\!\left(a_1,-b_1;-\sqrt{\tfrac{t_1}T}\right) - Ke^{-rT}M\!\left(a_2,-b_2;-\sqrt{\tfrac{t_1}T}\right) - (K-D)e^{-rt_1}N(b_2)$$
$$a_1 = \frac{\ln(S^*/K)+(r+\sigma^2/2)T}{\sigma\sqrt T},\quad a_2 = a_1-\sigma\sqrt T, \qquad b_1 = \frac{\ln(S^*/\bar S)+(r+\sigma^2/2)t_1}{\sigma\sqrt{t_1}},\quad b_2 = b_1-\sigma\sqrt{t_1}$$
where $M(a,b;\rho)$ is the bivariate standard normal CDF, and $\bar S$ is the **critical ex-dividend price** solving
$$c(\bar S,\ K,\ T-t_1) = \bar S + D - K$$

**Reading the terms.** $b_2$ relates to early exercise ($S^*_{t_1}>\bar S$): you pay $K$ but collect the dividend, for a net $K-D$ at $t_1$. The $M$ terms are the joint event "not exercised at $t_1$ *and* in the money at $T$." The correlation between the log prices at $t_1$ and $T$ is $\sqrt{t_1/T}$; the minus sign reflects the reversed first event. It is a **compound option** structure.

#### (b) Worked example and a surprise about Black's approximation
**Data:** $S_0 = K = 50$, $r = 5\%$, $\sigma = 30\%$, $T = 6$ months, $D = \$2$ at $t_1 = 5$ months.

Early-exercise threshold: $50(1-e^{-0.05/12}) = 0.2079 < 2$, so early exercise is possible.

| Quantity | Value | Quantity | Value |
|---|---:|---|---:|
| $S^*$ | 48.0412 | $\bar S$ | 49.6443 |
| $a_1$ | 0.03553 | $b_1$ | 0.03490 |
| $a_2$ | −0.17660 | $b_2$ | −0.15875 |
| $N(b_1)$ | 0.51392 | $N(b_2)$ | 0.43693 |
| $M(a_1,-b_1;\rho)$ | 0.06701 | $M(a_2,-b_2;\rho)$ | 0.06253 |

with $\rho = -\sqrt{5/6} = -0.91287$.

| Method | Price |
|---|---:|
| European, matures at $T$ (on $S^* = 48.0412$) | 3.7366 |
| Short leg as usually computed: BSM on $S_0 = 50$, $K = 50$, $T = 5/12$ | 4.3544 |
| Short leg consistent with the $S^*$ model: BSM on $S^* = 48.0412$, strike $K-D = 48$ | 4.2042 |
| **RGW exact** | **4.3191** |
| Binomial tree on $S^*$, 6,000 steps | 4.3191 |

- **In the consistent model**, Black's value is $\max(3.7366, 4.2042) = 4.2042 < 4.3191$. It *understates*, as theory requires: committing at time 0 is one admissible policy, and the American holder can do at least as well.
- **As usually computed**, Black's value is $\max(3.7366, 4.3544) = 4.3544 > 4.3191$. It *overstates* RGW. The reason is that the short leg applies $\sigma$ to the **whole** price $S_0$, while the RGW model applies it to the smaller $S^*$. The same number $\sigma$ then means a larger dollar volatility.

> **Lesson:** "Black's approximation is a lower bound" is a theorem *within a single model*. Mixing volatility conventions between the two legs can break it.

#### (c) Escrowed vs. piecewise lognormal dividend models

| | Escrowed (Hull's model) | Piecewise lognormal (spot) |
|---|---|---|
| What is lognormal | $S^* = S - PV(\text{future }D)$ | $S$ itself between ex-dates; $S\to S-D$ at each |
| Volatility before the ex-date | Applies to the smaller $S^*$ | Applies to all of $S$ |
| European price | Closed form: BSM on $S^*$ | No closed form; numerical methods |
| Trees | Recombine | Do not recombine after a cash dividend |
| Weakness | Options of different maturities on one stock imply different processes for $S$ | $S-D$ can go negative unless a floor is imposed |

**Same inputs, $\sigma = 30\%$ in both models:**

| Model | European | American |
|---|---:|---:|
| Escrowed | 3.7366 | 4.3191 |
| Piecewise lognormal | 3.8749 | 4.4649 |
| Escrowed with footnote 13 volatility $0.30\times50/48.04 = 31.22\%$ | 3.9023 | |

The escrowed model gives the lower price for the same $\sigma$. The footnote 13 adjustment closes the gap but overshoots here, because it keeps the higher volatility even *after* the dividend has been paid. The closer the ex-date is to maturity, the smaller the overshoot.

**In practice** (Hull's point): if $\sigma$ is implied and re-used within the same model, the choice hardly matters for European options. It does matter when moving a volatility *between* models, for American exercise, and for large dividends with late ex-dates.

---

### 15.6 Galai–Schneller Warrant Valuation Fixed Point

#### (a) Setup
Warrants are **already outstanding**, and the observed share price $S$ reflects them. Let $q = M/N$. The value of the firm's equity plus warrants, *per existing share*, is
$$v = S + qW$$
Assume $v$ (not $S$) is lognormal with volatility $\sigma_v$. At $T$ the payoff per warrant is $\frac1{1+q}\max(v_T-K,0)$, by the algebra of §11.3. Hence
$$\boxed{W = \frac N{N+M}\;c_{\text{BSM}}\!\left(S+\frac MNW,\ K,\ r,\ \sigma_v,\ T\right)}$$
$W$ is on **both sides**: the warrant's value is part of the asset it is written on.

#### (b) Why it must be solved, and why that is easy
Let $g(W) = \frac1{1+q}c(S+qW)$. Then
$$0 < g'(W) = \frac q{1+q}N(d_1) < 1$$
$g$ is a **contraction**, so there is exactly one solution, and simple iteration from any starting value converges to it. Stopping after one pass (using $S$ in place of $S+qW$) understates the asset value and hence $W$.

#### (c) Reconciling with Hull's formula
**Post-issue price, $S = 38.8266$** (Example 15.7 after the announcement, $q = 0.2$):

| Iteration | $W$ |
|---:|---:|
| 1 | 5.40427 |
| 2 | 5.82977 |
| 3 | 5.86389 |
| 4 | 5.86663 |
| limit | **5.86687** |

This is *exactly* Hull's $\$5.87$, and not by coincidence. After the issue, $S = S_0 - qW$, so $S+qW = S_0$, and the fixed-point equation collapses to $W = \frac N{N+M}c(S_0)$. **The two formulas are the same model viewed before and after the announcement.**

**Pre-issue price, $S = 40$, fed into the same equation:** the iteration converges to $6.3901$. This double-counts: $40$ is already the whole of $v$.

#### (d) And the plain BSM value of Snapshot 15.3?
BSM on the post-issue price, $c(38.8266)$ with $\sigma = 30\%$, gives $\$6.49$. Why not $\$5.87$? Because of **which volatility is 30%**. If $v$ has 30% volatility, the observed share price is less volatile, since the warrants absorb part of the risk:
$$\frac{\partial S}{\partial v} = 1 - \frac q{1+q}N(d_1) = 1 - \frac{0.2}{1.2}(0.4819) = 0.9197$$
$$\sigma_S = 0.30\times0.9197\times\frac{40}{38.8266} = 28.4\%$$
With $\sigma_S = 28.4\%$, plain BSM gives $\$5.94$, close to $\$5.87$. The small remainder is there because $S$ is not exactly lognormal when $v$ is.

**Practical conclusion:** If $\sigma$ is measured from the **traded share price** (historical or implied), dilution is already in both $S$ and $\sigma_S$, and Hull's advice to use plain BSM is sensible. Use the fixed point when you start from the volatility of the *firm's total equity value*.

---

## 16. Complete Worked Solutions to All Practice Questions (15.1–15.27)

Every numerical answer below was computed in Python at full precision and then rounded. Where rounded normal probabilities would shift the last digit, the full-precision answer is given.

---

### Question 15.1
**Problem:** What does the BSM model assume about the probability distribution of the stock price in one year? And of the continuously compounded rate of return during the year?

**Solution:**
- **Stock price in one year:** *lognormal*, $\ln S_1 \sim \mathcal N[\ln S_0 + (\mu-\sigma^2/2),\ \sigma^2]$.
- **Continuously compounded return during the year:** *normal*, $x \sim \mathcal N(\mu-\sigma^2/2,\ \sigma^2)$.

The two statements are equivalent, since $S_1 = S_0e^x$.

---

### Question 15.2
**Problem:** The volatility of a stock price is 30% per annum. What is the standard deviation of the percentage price change in one trading day?

**Solution:** With 252 trading days per year,
$$\sigma\sqrt{\Delta t} = 30\%\times\sqrt{\frac1{252}} = \frac{30\%}{15.875} = \mathbf{1.89\%}$$
*(Trader's shortcut: divide annual volatility by 16.)*

---

### Question 15.3
**Problem:** Price a 3-month European put on a non-dividend-paying stock: $K = 50$, $S_0 = 50$, $r = 10\%$, $\sigma = 30\%$.

**Solution:**
$$d_1 = \frac{\ln(50/50) + (0.1+0.09/2)(0.25)}{0.3\sqrt{0.25}} = 0.2417, \qquad d_2 = 0.2417-0.15 = 0.0917$$
$$N(-d_1) = 0.4045, \qquad N(-d_2) = 0.4635, \qquad Ke^{-rT} = 50e^{-0.025} = 48.7655$$
$$p = 48.7655(0.4635) - 50(0.4045) = \mathbf{\$2.38}$$
*(Full precision: 2.3759. Using probabilities rounded to four digits gives 2.37 or 2.38.)*

---

### Question 15.4
**Problem:** What difference does it make to Question 15.3 if a dividend of $\$1.50$ is expected in 2 months?

**Solution:** Subtract the present value of the dividend from the stock price:
$$S_0^* = 50 - 1.50e^{-0.1\times2/12} = 50 - 1.4752 = 48.5248$$
$$d_1 = \frac{\ln(48.5248/50) + 0.145(0.25)}{0.15} = 0.0420, \qquad d_2 = -0.1080$$
$$N(-d_1) = 0.4832, \qquad N(-d_2) = 0.5430$$
$$p = 48.7655(0.5430) - 48.5248(0.4832) = \mathbf{\$3.03}$$
The put is worth $\$0.65$ **more**, since the dividend lowers the stock price at maturity.

---

### Question 15.5
**Problem:** $S_0 = 40$, expected return 15%, volatility 25%. What is the distribution of the continuously compounded rate of return earned over 2 years?

**Solution:** From (15.7):
$$x \sim \mathcal N\!\left(0.15-\frac{0.25^2}2,\ \frac{0.25^2}2\right) = \mathcal N(0.11875,\ 0.03125)$$
The return per annum is normal with mean $\mathbf{11.875\%}$ and standard deviation $0.25/\sqrt2 = \mathbf{17.68\%}$. The stock price of $\$40$ is irrelevant.

---

### Question 15.6
**Problem:** GBM with expected return 16%, volatility 35%, $S_0 = 38$. Probability that (a) a European call and (b) a European put, each with $K = 40$ and 6 months to maturity, will be exercised?

**Solution:** This asks for the **real-world** probability, so use $\mu = 16\%$, not $r$.
$$\ln S_T \sim \mathcal N\!\left[\ln38 + \left(0.16-\tfrac{0.35^2}2\right)(0.5),\ 0.35^2(0.5)\right] = \mathcal N(3.6870,\ 0.2475^2)$$
**(a)** With $\ln40 = 3.6889$:
$$P(S_T>40) = 1 - N\!\left(\frac{3.6889-3.6870}{0.2475}\right) = 1 - N(0.0078) = \mathbf{0.497}$$
**(b)** The put is exercised when $S_T<40$:
$$P(S_T<40) = 1 - 0.497 = \mathbf{0.503}$$

---

### Question 15.7
**Problem:** Prove that a 95% confidence interval for $S_T$ is between $S_0e^{(\mu-\sigma^2/2)T-1.96\sigma\sqrt T}$ and $S_0e^{(\mu-\sigma^2/2)T+1.96\sigma\sqrt T}$.

**Solution:** From (15.3), $\ln S_T$ is normal with mean $\ln S_0+(\mu-\sigma^2/2)T$ and SD $\sigma\sqrt T$. A normal variable is within 1.96 SDs of its mean with probability 95%:
$$P\!\left[\ln S_0+\left(\mu-\tfrac{\sigma^2}2\right)T-1.96\sigma\sqrt T < \ln S_T < \ln S_0+\left(\mu-\tfrac{\sigma^2}2\right)T+1.96\sigma\sqrt T\right] = 0.95$$
The exponential function is strictly increasing, so applying it to all three parts preserves the inequalities and the probability. Using $e^{\ln S_0} = S_0$:
$$S_0e^{(\mu-\sigma^2/2)T-1.96\sigma\sqrt T} < S_T < S_0e^{(\mu-\sigma^2/2)T+1.96\sigma\sqrt T} \qquad\blacksquare$$

---

### Question 15.8
**Problem:** A portfolio manager announces that the average of the returns realized in each of the last 10 years is 20% per annum. In what respect is this misleading?

**Solution:** The statement gives the **arithmetic mean** of annual returns. An investor who held the fund for 10 years earned the **geometric mean**, which is always lower unless all the returns were equal:
$$\left[\prod_{i=1}^{10}(1+R_i)\right]^{1/10} - 1 \ <\ 20\%$$
A listener would naturally assume that $\$100$ became $100(1.2)^{10} = \$619$; the true figure is lower. In terms of the model, the manager is reporting something close to $\mu$, while the investor's realized compound return is close to $\mu-\sigma^2/2$.

---

### Question 15.9
**Problem:** A security pays $\ln S_T$ at time $T$. (a) Use risk-neutral valuation to price it at time $t$. (b) Confirm that the price satisfies (15.16).

**Solution:**

**(a)** In a risk-neutral world, given the price $S$ at time $t$:
$$\ln S_T \sim \mathcal N\!\left[\ln S+\left(r-\tfrac{\sigma^2}2\right)(T-t),\ \sigma^2(T-t)\right]$$
$$\boxed{f = e^{-r(T-t)}\left[\ln S+\left(r-\tfrac{\sigma^2}2\right)(T-t)\right]}$$

**(b)** Let $L = \ln S+(r-\sigma^2/2)(T-t)$, so $f = e^{-r(T-t)}L$. Then
$$\frac{\partial f}{\partial t} = e^{-r(T-t)}\left[rL-\left(r-\tfrac{\sigma^2}2\right)\right], \qquad \frac{\partial f}{\partial S} = \frac{e^{-r(T-t)}}S, \qquad \frac{\partial^2f}{\partial S^2} = -\frac{e^{-r(T-t)}}{S^2}$$
$$\text{LHS} = e^{-r(T-t)}\left[rL-r+\tfrac{\sigma^2}2+r-\tfrac{\sigma^2}2\right] = re^{-r(T-t)}L = rf \ ✓$$

**Insight:** the $-\sigma^2/2$ term makes the log contract a pure bet on variance once delta-hedged. That is the basis of variance swaps and the VIX.

---

### Question 15.10
**Problem:** A derivative pays $S_T^n$ at time $T$. Its price at $t$ has the form $h(t,T)S^n$. (a) Derive an ODE for $h$. (b) What is the boundary condition? (c) Show that $h(t,T) = e^{[0.5\sigma^2n(n-1)+r(n-1)](T-t)}$.

**Solution:**

**(a)** With $f = hS^n$: $\ f_t = h_tS^n$, $\ f_S = hnS^{n-1}$, $\ f_{SS} = hn(n-1)S^{n-2}$. Substituting into (15.16):
$$h_tS^n + rhnS^n + \tfrac12\sigma^2hn(n-1)S^n = rhS^n$$
Dividing by $S^n$:
$$\boxed{\frac{\partial h}{\partial t} = -\left[r(n-1)+\tfrac12\sigma^2n(n-1)\right]h}$$

**(b)** At $t = T$ the value is $S_T^n$, so $\mathbf{h(T,T) = 1}$.

**(c)** The ODE is $\frac{d\ln h}{dt} = -A$, with constant $A = r(n-1)+\frac12\sigma^2n(n-1)$. Integrating from $t$ to $T$ with $\ln h(T,T) = 0$ gives $\ln h(t,T) = A(T-t)$:
$$h(t,T) = e^{[0.5\sigma^2n(n-1)+r(n-1)](T-t)} \qquad\blacksquare$$

**Checks:** $n=0$ gives $e^{-r(T-t)}$ (a bond). $n=1$ gives $h=1$ (the stock). $n=-1$ gives $e^{(\sigma^2-2r)(T-t)}/S$, the claim on $1/S_T$ in Section 15.6.

---

### Question 15.11
**Problem:** European call: $S_0 = 52$, $K = 50$, $r = 12\%$, $\sigma = 30\%$, $T = 3$ months.

**Solution:**
$$d_1 = \frac{\ln(52/50)+(0.12+0.045)(0.25)}{0.3\sqrt{0.25}} = 0.5365, \qquad d_2 = 0.3865$$
$$N(d_1) = 0.7042, \qquad N(d_2) = 0.6504, \qquad Ke^{-rT} = 50e^{-0.03} = 48.5223$$
$$c = 52(0.7042) - 48.5223(0.6504) = \mathbf{\$5.06}$$

---

### Question 15.12
**Problem:** European put: $S_0 = 69$, $K = 70$, $r = 5\%$, $\sigma = 35\%$, $T = 6$ months.

**Solution:**
$$d_1 = \frac{\ln(69/70)+(0.05+0.06125)(0.5)}{0.35\sqrt{0.5}} = 0.1666, \qquad d_2 = -0.0809$$
$$N(-d_1) = 0.4338, \qquad N(-d_2) = 0.5322, \qquad Ke^{-rT} = 70e^{-0.025} = 68.2717$$
$$p = 68.2717(0.5322) - 69(0.4338) = \mathbf{\$6.40}$$

---

### Question 15.13
**Problem:** American call: $S_0 = 70$, $T = 8$ months, $r = 10\%$, $K = 65$, $\sigma = 32\%$. Dividends of $\$1$ after 3 and 6 months. Show that early exercise is never optimal, and price the option.

**Solution:**

**Early-exercise test:**

| Date | Condition | Threshold | Dividend | Exercise? |
|---|---|---:|---:|---|
| $t_1 = 3$ months | (15.25), next date in 3 months | $65(1-e^{-0.1\times3/12}) = 1.605$ | 1.00 | Never |
| $t_2 = 6$ months | (15.23), 2 months to maturity | $65(1-e^{-0.1\times2/12}) = 1.074$ | 1.00 | Never |

Both dividends are below their thresholds, so the American call can be valued as a European call.

**Price:**
$$PV(D) = e^{-0.1\times0.25}+e^{-0.1\times0.5} = 1.9265, \qquad S_0^* = 68.0735$$
$$d_1 = \frac{\ln(68.0735/65)+(0.1+0.0512)(0.6667)}{0.32\sqrt{0.6667}} = 0.5626, \qquad d_2 = 0.3013$$
$$N(d_1) = 0.7131, \qquad N(d_2) = 0.6184, \qquad Ke^{-rT} = 60.8080$$
$$C = 68.0735(0.7131) - 60.8080(0.6184) = \mathbf{\$10.94}$$
*(I used Python rather than DerivaGem. A 4,000-step American binomial tree also gives $\$10.94$, confirming that the early-exercise premium is zero.)*

---

### Question 15.14
**Problem:** A call on a non-dividend-paying stock has a market price of $\$2\tfrac12$. $S_0 = 15$, $K = 13$, $T = 3$ months, $r = 5\%$. What is the implied volatility?

**Solution:** The lower bound is $15-13e^{-0.0125} = 2.161 < 2.50$, so a solution exists.

| $\sigma$ | BSM call price |
|---:|---:|
| 0.20 | 2.197 |
| 0.30 | 2.323 |
| 0.40 | 2.507 |
| 0.39 | 2.487 |
| 0.396 | 2.499 |
| 0.397 | 2.501 |

Newton–Raphson from $\sigma_0 = 0.30$: $0.3000\to0.4100\to0.39657\to0.396436$.
$$\sigma_{\text{imp}} = \mathbf{39.6\%}$$

---

### Question 15.15
**Problem:** (a) What is $N'(x)$? (b) Show $SN'(d_1) = Ke^{-r(T-t)}N'(d_2)$. (c) Calculate $\partial d_1/\partial S$ and $\partial d_2/\partial S$. (d) Show $\frac{\partial c}{\partial t} = -rKe^{-r(T-t)}N(d_2)-SN'(d_1)\frac\sigma{2\sqrt{T-t}}$. (e) Show $\partial c/\partial S = N(d_1)$. (f) Show that $c$ satisfies the PDE. (g) Show that $c$ satisfies the boundary condition.

*(The primes and partial-derivative signs are lost in some extracted versions of the text; part (b) concerns the **densities** $N'$, not $N$.)*

**Solution:** Let $\theta = T-t$, so $d_2 = d_1-\sigma\sqrt\theta$.

**(a)** $N$ is the integral of the standard normal density, so
$$N'(x) = \frac1{\sqrt{2\pi}}e^{-x^2/2}$$

**(b)** Using $d_2 = d_1-\sigma\sqrt\theta$:
$$N'(d_2) = \frac1{\sqrt{2\pi}}e^{-d_1^2/2+d_1\sigma\sqrt\theta-\sigma^2\theta/2} = N'(d_1)\,e^{d_1\sigma\sqrt\theta-\sigma^2\theta/2}$$
By the definition of $d_1$, $\ d_1\sigma\sqrt\theta-\frac12\sigma^2\theta = \ln(S/K)+r\theta$. Hence
$$N'(d_2) = N'(d_1)\,\frac SKe^{r\theta} \implies SN'(d_1) = Ke^{-r\theta}N'(d_2) \qquad\blacksquare$$

**(c)** $S$ enters only through $\ln S$, whose derivative is $1/S$:
$$\frac{\partial d_1}{\partial S} = \frac{\partial d_2}{\partial S} = \frac1{S\sigma\sqrt{T-t}}$$

**(d)** Differentiate $c = SN(d_1)-Ke^{-r(T-t)}N(d_2)$ with respect to $t$:
$$\frac{\partial c}{\partial t} = SN'(d_1)\frac{\partial d_1}{\partial t} - rKe^{-r(T-t)}N(d_2) - Ke^{-r(T-t)}N'(d_2)\frac{\partial d_2}{\partial t}$$
Apply (b) to the last term:
$$\frac{\partial c}{\partial t} = -rKe^{-r(T-t)}N(d_2) + SN'(d_1)\left(\frac{\partial d_1}{\partial t}-\frac{\partial d_2}{\partial t}\right)$$
Since $d_1-d_2 = \sigma\sqrt{T-t}$, its derivative with respect to $t$ is $-\frac\sigma{2\sqrt{T-t}}$. So
$$\frac{\partial c}{\partial t} = -rKe^{-r(T-t)}N(d_2) - SN'(d_1)\frac\sigma{2\sqrt{T-t}} \qquad\blacksquare$$

**(e)**
$$\frac{\partial c}{\partial S} = N(d_1) + SN'(d_1)\frac{\partial d_1}{\partial S} - Ke^{-r(T-t)}N'(d_2)\frac{\partial d_2}{\partial S}$$
By (c) the two derivatives are equal, and by (b) their coefficients are equal. The last two terms cancel, leaving $\partial c/\partial S = N(d_1)$. $\blacksquare$

**(f)** From (e) and (c): $\ \dfrac{\partial^2c}{\partial S^2} = N'(d_1)\dfrac{\partial d_1}{\partial S} = \dfrac{N'(d_1)}{S\sigma\sqrt{T-t}}$. Substitute into the left side of (15.16):
$$\underbrace{-rKe^{-r(T-t)}N(d_2)-SN'(d_1)\tfrac\sigma{2\sqrt{T-t}}}_{\partial c/\partial t} + rSN(d_1) + \underbrace{\tfrac12\sigma^2S^2\tfrac{N'(d_1)}{S\sigma\sqrt{T-t}}}_{=\,SN'(d_1)\frac\sigma{2\sqrt{T-t}}}$$
$$= r\left[SN(d_1)-Ke^{-r(T-t)}N(d_2)\right] = rc \qquad\blacksquare$$

**(g)** As $t\to T$:
- If $S>K$: $\ln(S/K)>0$, so $d_1,d_2\to+\infty$, $N(d_1),N(d_2)\to1$, and $c\to S-K$.
- If $S<K$: $\ln(S/K)<0$, so $d_1,d_2\to-\infty$, $N(d_1),N(d_2)\to0$, and $c\to0$.
- If $S=K$: $d_1,d_2\to0$, and $c\to\frac12(S-K) = 0$.

In every case $c\to\max(S-K,0)$. $\blacksquare$

---

### Question 15.16
**Problem:** Show that the BSM formulas for calls and puts satisfy put–call parity.

**Solution:** Use $N(-x) = 1-N(x)$ in (15.21):
$$p = Ke^{-rT}[1-N(d_2)] - S_0[1-N(d_1)] = Ke^{-rT} - S_0 + \underbrace{S_0N(d_1)-Ke^{-rT}N(d_2)}_{=\,c}$$
$$\implies \boxed{c+Ke^{-rT} = p+S_0} \qquad\blacksquare$$
**Consequence:** a European call and put with the same $K$ and $T$ must have the same implied volatility.

---

### Question 15.17
**Problem:** $S_0 = 50$, $r = 5\%$, no dividends. Convert the table of European call prices to implied volatilities. Are the prices consistent with BSM?

**Solution:** Invert BSM for each price (Python root-finding, in place of DerivaGem):

| Strike | 3 months: price → vol | 6 months: price → vol | 12 months: price → vol |
|---:|---:|---:|---:|
| **45** | 7.0 → **37.78%** | 8.3 → **34.99%** | 10.5 → **34.02%** |
| **50** | 3.7 → **34.15%** | 5.2 → **32.78%** | 7.5 → **32.03%** |
| **55** | 1.6 → **31.98%** | 2.9 → **30.77%** | 5.1 → **30.45%** |

**Not consistent.** BSM assumes a single constant $\sigma$, so all nine numbers should be equal. Instead:
- **Volatility skew:** implied volatility *falls* as the strike rises, for every maturity. Relative to BSM, the market puts more probability on large falls and less on large rises (a heavier left tail). This is typical of equities (Chapter 20).
- **Term structure:** implied volatility *falls* as maturity rises, for every strike. The market seems to expect currently high volatility to decline.

---

### Question 15.18
**Problem:** Why may Black's approach give an approximate answer even with only one dividend? Does it understate or overstate the true value?

**Solution:**
- **Why approximate:** taking $\max(c_T,c_{t_n})$ assumes the holder decides **today** whether the option will be exercised at $t_n$ or at $T$. In reality the holder decides **at $t_n$**, after seeing $S(t_n)$: exercise if the price is high, hold if it is not.
- **Direction:** Black's approach **understates** the true value. "Always exercise at $t_n$ if in the money" and "always hold to $T$" are both strategies available to the American holder, whose best strategy is worth at least as much as either:
$$C_{\text{true}} \ge \max(c_T, c_{t_n})$$

> **Refinement:** this argument requires both European prices to come from the *same* stock price process as the American price. With the usual computation, the short option applies $\sigma$ to the whole stock price rather than to the price net of dividends, and the result can exceed the RGW value. The example in [§15.5](#155-discrete-dividends-rollgeskewhaley-black-and-model-choice) gives $4.354$ against RGW $4.319$; the consistent short leg gives $4.204$.

---

### Question 15.19
**Problem:** American call: $S_0 = 50$, $T = 15$ months, $r = 8\%$, $K = 55$, $\sigma = 25\%$. Dividends of $\$1.50$ in 4 and 10 months. Show that early exercise is never optimal, and calculate the price.

**Solution:**

**Early-exercise test:**

| Date | Threshold | Dividend | Exercise? |
|---|---:|---:|---|
| $t_1 = 4$ months (next date in 6 months) | $55(1-e^{-0.08\times6/12}) = 2.157$ | 1.50 | Never |
| $t_2 = 10$ months (5 months to maturity) | $55(1-e^{-0.08\times5/12}) = 1.803$ | 1.50 | Never |

**Price as a European call:**
$$PV(D) = 1.5e^{-0.08\times4/12}+1.5e^{-0.08\times10/12} = 2.8638, \qquad S_0^* = 47.1362$$
$$d_1 = \frac{\ln(47.1362/55)+(0.08+0.03125)(1.25)}{0.25\sqrt{1.25}} = -0.0545, \qquad d_2 = -0.3340$$
$$N(d_1) = 0.4783, \qquad N(d_2) = 0.3692, \qquad Ke^{-rT} = 55e^{-0.1} = 49.7661$$
$$C = 47.1362(0.4783) - 49.7661(0.3692) = \mathbf{\$4.17}$$
*(An American binomial tree with 4,000 steps also gives $\$4.17$.)*

---

### Question 15.20
**Problem:** Show that the risk-neutral probability that a European call is exercised is $N(d_2)$. What is the value of a derivative paying $\$100$ if the stock price at $T$ is greater than $K$?

**Solution:** The call is exercised when $S_T>K$. In a risk-neutral world,
$$\ln S_T \sim \mathcal N\!\left[\ln S_0+\left(r-\tfrac{\sigma^2}2\right)T,\ \sigma^2T\right]$$
$$P(S_T>K) = 1-N\!\left[\frac{\ln K-\ln S_0-(r-\sigma^2/2)T}{\sigma\sqrt T}\right] = N\!\left[\frac{\ln(S_0/K)+(r-\sigma^2/2)T}{\sigma\sqrt T}\right] = N(d_2) \qquad\blacksquare$$
The derivative's expected payoff is $100N(d_2)$, so its value is
$$\boxed{100\,e^{-rT}N(d_2)}$$
This is a **cash-or-nothing (digital) call** (Chapter 26).

---

### Question 15.21
**Problem:** Use (15.17) to value a perpetual American put with strike $K$, exercised when the stock price equals $H<K$ (current $S>H$). Which $H$ maximizes the value? Deduce the value of a perpetual American put.

**Solution:** Exercising at $S = H$ delivers a payoff of $K-H$. So this is the perpetual derivative of (15.17) with $Q = K-H$:
$$V(H) = (K-H)\left(\frac SH\right)^{-\gamma}, \qquad \gamma = \frac{2r}{\sigma^2}$$

**Maximize over $H$.** Write $V = (K-H)H^\gamma S^{-\gamma}$:
$$\frac{dV}{dH} = S^{-\gamma}H^{\gamma-1}\left[\gamma(K-H)-H\right] = 0 \implies \boxed{H^* = \frac{\gamma K}{1+\gamma} = \frac{2rK}{2r+\sigma^2}}$$
$dV/dH>0$ for $H<H^*$ and $<0$ for $H>H^*$, so this is a maximum.

**Value of the perpetual put,** with $K-H^* = \dfrac K{1+\gamma}$:
$$\boxed{V = \frac K{1+\gamma}\left[\frac{(1+\gamma)S}{\gamma K}\right]^{-\gamma}} \qquad\text{for } S>H^*; \quad V = K-S \text{ for } S\le H^*$$

**Numerical check:** $S = K = 100$, $r = 5\%$, $\sigma = 20\%$ gives $\gamma = 2.5$ and $H^* = 71.43$.

| $H$ | 60 | 65 | 70 | **71.43** | 75 | 80 |
|---|---:|---:|---:|---:|---:|---:|
| $V(H)$ | 11.154 | 11.922 | 12.299 | **12.320** | 12.178 | 11.449 |

**Smooth pasting:** at $S = H^*$, $\ \partial V/\partial S = -\gamma\frac{K-H^*}{H^*} = -1$, matching the slope of $K-S$. This is the usual optimality condition for American options.

---

### Question 15.22
**Problem:** A company has an issue of executive stock options outstanding. Should dilution be taken into account when the options are valued?

**Solution:** **No.** If markets are efficient, the stock price already reflects the potential dilution from options that are outstanding and publicly known. The observed price fell when the market learned of the issue. Using that price in BSM already includes the effect, and applying a dilution factor would count it twice.

**Contrast:** dilution *is* taken into account when a company estimates the cost of a **new** issue not yet anticipated by the market, because the current price does not reflect it (Question 15.23). See also Business Snapshot 15.3.

---

### Question 15.23
**Problem:** Stock price $\$50$; 10 million shares outstanding. The company considers granting 3 million at-the-money 5-year calls, settled by issuing new shares. $\sigma = 25\%$, $r = 5\%$, no dividends. Estimate the cost.

**Solution:** Value a regular 5-year call:
$$d_1 = \frac{0+(0.05+0.03125)(5)}{0.25\sqrt5} = 0.7267, \qquad d_2 = 0.1677$$
$$N(d_1) = 0.7663, \qquad N(d_2) = 0.5666, \qquad Ke^{-rT} = 50e^{-0.25} = 38.9400$$
$$c = 50(0.7663) - 38.9400(0.5666) = \$16.252$$
Adjust for dilution, with $N = 10$ million and $M = 3$ million:
$$W = \frac{10}{10+3}\times16.252 = \mathbf{\$12.50}\text{ per option}$$
$$\text{Total cost} = 3\text{ million}\times12.5015 = \mathbf{\$37.5\text{ million}}$$
If the market perceives no benefits, the stock price falls by $37.5/10 = \$3.75$, to about $\$46.25$.

*(In practice employees often exercise early and options may be forfeited, so the expected life is usually shorter than 5 years and the cost lower; see Chapter 16.)*

---

### Question 15.24
**Problem:** Volatility is 18% per annum. Estimate the standard deviation of the percentage price change in (a) 1 day, (b) 1 week, (c) 1 month.

**Solution:**

| Period | Calculation | Result |
|---|---|---:|
| (a) 1 day | $18\%/\sqrt{252}$ | $\mathbf{1.13\%}$ |
| (b) 1 week | $18\%/\sqrt{52}$ | $\mathbf{2.50\%}$ |
| (c) 1 month | $18\%/\sqrt{12}$ | $\mathbf{5.20\%}$ |

---

### Question 15.25
**Problem:** $S_0 = 50$, expected return 18%, volatility 30%. What is the distribution of the stock price in 2 years? Calculate its mean, standard deviation and 95% confidence interval.

**Solution:**

**Distribution:**
$$\ln S_T \sim \mathcal N\!\left[\ln50+\left(0.18-\tfrac{0.09}2\right)(2),\ 0.09(2)\right] = \mathcal N(4.182,\ 0.18)$$
The price is **lognormal**; $\ln S_T$ has mean $4.182$ and standard deviation $\sqrt{0.18} = 0.4243$.

**Mean:** $\ E(S_T) = 50e^{0.18\times2} = 50e^{0.36} = \mathbf{\$71.67}$

**Standard deviation:**
$$\text{SD}(S_T) = 50e^{0.36}\sqrt{e^{0.18}-1} = 71.67\times0.4441 = \mathbf{\$31.83}$$

**95% confidence interval:**
$$e^{4.182\pm1.96(0.4243)} \implies \mathbf{\$28.52 < S_T < \$150.44}$$

> **Trap:** do not use $71.67\pm1.96(31.83)$, which gives $9.28$ to $134.05$. The price itself is not normal.

---

### Question 15.26
**Problem:** Stock prices at the end of 15 consecutive weeks: 30.2, 32.0, 31.1, 30.1, 30.2, 30.3, 30.6, 33.0, 32.9, 33.0, 33.5, 33.5, 33.7, 33.5, 33.2. Estimate the volatility and its standard error.

**Solution:** 15 prices give $n = 14$ weekly returns.

| Week | $S_i$ | $S_i/S_{i-1}$ | $u_i$ |
|---:|---:|---:|---:|
| 1 | 30.2 | | |
| 2 | 32.0 | 1.05960 | 0.05789 |
| 3 | 31.1 | 0.97188 | −0.02853 |
| 4 | 30.1 | 0.96785 | −0.03268 |
| 5 | 30.2 | 1.00332 | 0.00332 |
| 6 | 30.3 | 1.00331 | 0.00331 |
| 7 | 30.6 | 1.00990 | 0.00985 |
| 8 | 33.0 | 1.07843 | 0.07551 |
| 9 | 32.9 | 0.99697 | −0.00303 |
| 10 | 33.0 | 1.00304 | 0.00303 |
| 11 | 33.5 | 1.01515 | 0.01504 |
| 12 | 33.5 | 1.00000 | 0.00000 |
| 13 | 33.7 | 1.00597 | 0.00595 |
| 14 | 33.5 | 0.99407 | −0.00595 |
| 15 | 33.2 | 0.99104 | −0.00900 |

$$\sum u_i = 0.09471, \qquad \sum u_i^2 = 0.01145$$
$$s = \sqrt{\frac{0.01145}{13}-\frac{0.09471^2}{14\times13}} = 0.02884$$
$$\hat\sigma = 0.02884\times\sqrt{52} = \mathbf{20.8\%}\text{ per annum}$$
$$\text{SE} = \frac{0.2079}{\sqrt{2\times14}} = \mathbf{3.9\%}\text{ per annum}$$

---

### Question 15.27
**Problem:** The Appendix derives $E[\max(V-K,0)] = E(V)N(d_1)-KN(d_2)$. Show that $E[\max(K-V,0)] = KN(-d_2)-E(V)N(-d_1)$, and use it to derive the BSM put formula.

*(The original request listed Questions 15.1–15.26. The text contains this 27th question, included here for completeness.)*

**Solution:**

**Short proof.** For every $V$, $\ \max(K-V,0) = \max(V-K,0)-(V-K)$. Taking expectations:
$$E[\max(K-V,0)] = E(V)N(d_1)-KN(d_2)-E(V)+K = K[1-N(d_2)]-E(V)[1-N(d_1)]$$
$$\boxed{E[\max(K-V,0)] = KN(-d_2)-E(V)N(-d_1)} \qquad\blacksquare$$

**Direct proof (parallel to the Appendix).** With $Q = (\ln V-m)/w$ and $m = \ln E(V)-w^2/2$:
$$E[\max(K-V,0)] = K\int_{-\infty}^{(\ln K-m)/w}h(Q)\,dQ - e^{m+w^2/2}\int_{-\infty}^{(\ln K-m)/w}h(Q-w)\,dQ$$
The first integral is $N\!\left(\frac{\ln K-m}w\right) = N(-d_2)$. The second is $N\!\left(\frac{\ln K-m}w-w\right) = N(-d_1)$. This is the same result.

**BSM put.** In a risk-neutral world $S_T$ is lognormal with $\hat E(S_T) = S_0e^{rT}$ and $w = \sigma\sqrt T$:
$$p = e^{-rT}\hat E[\max(K-S_T,0)] = e^{-rT}\left[KN(-d_2)-S_0e^{rT}N(-d_1)\right] = Ke^{-rT}N(-d_2)-S_0N(-d_1) \qquad\blacksquare$$

---

## 17. Python Toolkit

Self-contained; needs only `numpy` and `scipy`. The assertions at the end reproduce the chapter's main results.

```python
import numpy as np
from math import log, sqrt, exp, pi
from scipy.stats import norm, multivariate_normal
from scipy.optimize import brentq

N, n = norm.cdf, norm.pdf

def d1d2(S, K, r, sig, T):
    d1 = (log(S/K) + (r + 0.5*sig**2)*T) / (sig*sqrt(T))
    return d1, d1 - sig*sqrt(T)

def bsm(S, K, r, sig, T, kind="call", divs=()):
    """European option; divs = [(time, amount), ...] with ex-dates before T."""
    S = S - sum(D*exp(-r*t) for t, D in divs if t < T)
    d1, d2 = d1d2(S, K, r, sig, T)
    if kind == "call":
        return S*N(d1) - K*exp(-r*T)*N(d2)
    return K*exp(-r*T)*N(-d2) - S*N(-d1)

def implied_vol(price, S, K, r, T, tol=1e-12):
    """Newton-Raphson for a call, safeguarded by a bisection bracket."""
    if not max(S - K*exp(-r*T), 0) < price < S:
        raise ValueError("price violates no-arbitrage bounds")
    lo, hi = 1e-6, 10.0
    sig = sqrt(2*abs(log(S/K) + r*T)/T) or 0.2      # Manaster-Koehler seed
    for _ in range(200):
        diff = bsm(S, K, r, sig, T) - price
        if abs(diff) < tol:
            break
        lo, hi = (lo, sig) if diff > 0 else (sig, hi)
        vega = S*sqrt(T)*n(d1d2(S, K, r, sig, T)[0])
        new = sig - diff/vega if vega > 1e-10 else lo
        sig = new if lo < new < hi else 0.5*(lo + hi)
    return sig

def new_warrant(S0, K, r, sig, T, N_sh, M_wt):
    """Cost per warrant of a contemplated issue (pre-announcement price)."""
    return N_sh/(N_sh + M_wt) * bsm(S0, K, r, sig, T)

def outstanding_warrant(S, K, r, sig_v, T, N_sh, M_wt):
    """Galai-Schneller fixed point (post-announcement price)."""
    W = 0.0
    for _ in range(500):
        W_new = N_sh/(N_sh + M_wt) * bsm(S + M_wt/N_sh*W, K, r, sig_v, T)
        if abs(W_new - W) < 1e-13:
            break
        W = W_new
    return W_new

def rgw(S, K, r, sig, T, t1, D):
    """Roll-Geske-Whaley American call, one known dividend."""
    if D <= K*(1 - exp(-r*(T - t1))):
        return bsm(S, K, r, sig, T, divs=[(t1, D)])
    M = lambda a, b, rho: multivariate_normal.cdf([a, b], [0, 0], [[1, rho], [rho, 1]])
    Ss = S - D*exp(-r*t1)
    Sbar = brentq(lambda x: bsm(x, K, r, sig, T - t1) - (x + D - K), 1e-3*K, 1e3*K)
    a1, a2 = d1d2(Ss, K, r, sig, T)
    b1, b2 = d1d2(Ss, Sbar, r, sig, t1)
    rho = -sqrt(t1/T)
    return (Ss*N(b1) + Ss*M(a1, -b1, rho) - K*exp(-r*T)*M(a2, -b2, rho)
            - (K - D)*exp(-r*t1)*N(b2))

def hist_vol(prices, periods_per_year):
    u = np.diff(np.log(prices))
    vol = u.std(ddof=1)*sqrt(periods_per_year)
    return vol, vol/sqrt(2*len(u))

if __name__ == "__main__":
    ok = lambda x, y, tol: abs(x - y) <= tol
    assert ok(bsm(42, 40, .10, .20, .5), 4.76, .005)                      # Ex 15.6
    assert ok(bsm(42, 40, .10, .20, .5, "put"), 0.81, .005)
    assert ok(new_warrant(40, 60, .03, .30, 5, 1e6, 2e5), 5.87, .005)     # Ex 15.7
    W = new_warrant(40, 60, .03, .30, 5, 1e6, 2e5)
    assert ok(outstanding_warrant(40 - .2*W, 60, .03, .30, 5, 1e6, 2e5), W, 1e-9)
    assert ok(implied_vol(1.875, 21, 20, .10, .25), 0.2345, 5e-5)         # Sec 15.11
    assert ok(bsm(40, 40, .09, .30, .5, divs=[(2/12, .5), (5/12, .5)]), 3.67, .005)
    assert ok(rgw(50, 50, .05, .30, .5, 5/12, 2.0), 4.3191, 1e-3)
    print("all checks passed")
```

---

## 18. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 16 (Employee Stock Options)**, make sure you can answer all of these from first principles without looking at notes:

1. **Lognormality:** Derive $\ln S_T\sim\mathcal N[\ln S_0+(\mu-\sigma^2/2)T,\ \sigma^2T]$ from GBM, then derive $E(S_T) = S_0e^{\mu T}$ and $\text{var}(S_T)$ by completing the square.
2. **Two expected returns:** Explain why $E(x) = \mu-\sigma^2/2$ using both Jensen's inequality and arithmetic vs. geometric means. Reproduce the 14% vs. 12.4% fund example.
3. **Volatility estimation:** Go from raw prices to $\hat\sigma$ and its standard error $\hat\sigma/\sqrt{2n}$. Defend 252 days using the Friday-to-Monday evidence, and explain why orange juice matters.
4. **The PDE:** Derive (15.16) in seven steps, state all seven assumptions, and explain exactly where $\mu$ vanishes.
5. **Risk-neutral valuation:** Say what it does and does not claim. Recover $f = S_0-Ke^{-rT}$ in two lines.
6. **BSM formulas:** Write $c$, $p$, $d_1$, $d_2$ from memory. Interpret $N(d_2)$, $S_0N(d_1)$ and delta without mixing them up. Verify the limits $S_0\to\infty$ and $\sigma\to0$.
7. **Appendix proof:** Prove $E[\max(V-K,0)] = E(V)N(d_1)-KN(d_2)$ on a blank page.
8. **Warrants:** Explain why outstanding warrants need *no* dilution adjustment while a contemplated issue needs $\frac N{N+M}$. Show why the fixed point and Hull's formula agree.
9. **Implied volatility:** Prove uniqueness from vega $>0$, run one Newton step by hand, and quote $c\approx0.4S_0\sigma\sqrt T$ with its conditions.
10. **Dividends:** Price a European option using $S_0-PV(D)$. Test for early exercise with $D_n\le K[1-e^{-r(T-t_n)}]$. Apply Black's approximation and state precisely when it is a lower bound.
11. **Rigor:** State the self-financing condition, say what is missing from Hull's derivation and how a frozen hedge ratio repairs it, and explain why hedging error shrinks like $1/\sqrt M$.

### One-Page Formula Sheet

| Topic | Formula |
|---|---|
| Log price | $\ln S_T\sim\mathcal N[\ln S_0+(\mu-\sigma^2/2)T,\ \sigma^2T]$ |
| Mean, variance | $S_0e^{\mu T}$, $\quad S_0^2e^{2\mu T}(e^{\sigma^2T}-1)$ |
| Average return | $x\sim\mathcal N(\mu-\sigma^2/2,\ \sigma^2/T)$ |
| Historical volatility | $\hat\sigma = s/\sqrt\tau$, $\quad\text{SE}\approx\hat\sigma/\sqrt{2n}$ |
| BSM PDE | $f_t+rSf_S+\frac12\sigma^2S^2f_{SS} = rf$ |
| Call, put | $S_0N(d_1)-Ke^{-rT}N(d_2)$, $\quad Ke^{-rT}N(-d_2)-S_0N(-d_1)$ |
| $d_1,\ d_2$ | $\dfrac{\ln(S_0/K)+(r\pm\sigma^2/2)T}{\sigma\sqrt T}$ |
| Key identity | $S_0N'(d_1) = Ke^{-rT}N'(d_2)$ |
| Vega | $S_0\sqrt T\,N'(d_1)$ |
| ATM-forward option | $c = p\approx0.4\,S_0\sigma\sqrt T$ |
| New warrants | $\frac N{N+M}\,c_{\text{BSM}}(S_0)$; stock falls by $\frac M{N+M}\,c_{\text{BSM}}$ |
| Dividends (European) | Replace $S_0$ with $S_0-\sum D_ie^{-rt_i}$ |
| No early exercise at $t_n$ | $D_n\le K[1-e^{-r(T-t_n)}]$ |
| Perpetual American put | $H^* = \dfrac{\gamma K}{1+\gamma}$, $\quad\gamma = \dfrac{2r}{\sigma^2}$ |
