# Chapter 36: Real Options — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 36 (pp. 802–814)

> **Chapter Thesis:** Traditional NPV needs a risk-adjusted discount rate, and no single rate is right once managers can abandon, expand or wait. The real options approach moves the risk adjustment from the *discount rate* to the *growth rate* of each underlying variable: reduce the growth rate by $\lambda\sigma$, then discount everything at the risk-free rate. One adjustment then values the base project and every option embedded in it.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 36.1 — Capital Investment Appraisal](#2-section-361--capital-investment-appraisal)
3. [Section 36.2 — Extension of the Risk-Neutral Valuation Framework](#3-section-362--extension-of-the-risk-neutral-valuation-framework)
4. [Section 36.3 — Estimating the Market Price of Risk](#4-section-363--estimating-the-market-price-of-risk)
5. [Section 36.4 — Application to the Valuation of a Business](#5-section-364--application-to-the-valuation-of-a-business)
6. [Section 36.5 — Evaluating Options in an Investment Opportunity](#6-section-365--evaluating-options-in-an-investment-opportunity)
7. [Advanced Extensions & Practitioner Topics](#7-advanced-extensions--practitioner-topics)
8. [Complete Worked Solutions to All Practice Questions (36.1–36.7)](#8-complete-worked-solutions-to-all-practice-questions-361367)
9. [Python Toolkit](#9-python-toolkit)
10. [Formula Sheet, Pitfalls & Mastery Checklist](#10-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 Two Ways to Adjust for Risk

| | Traditional NPV | Real options (risk-neutral) |
|---|---|---|
| Growth rates of variables | Real world, $m$ | Reduced, $m-\lambda s$ |
| Discount rate | Risk-adjusted, project-specific | Risk-free, $r$ |
| What must be estimated | One rate *per cash flow type* | One $\lambda$ *per variable* |
| Embedded options | Each needs its own, unknown rate | Same procedure as the base project |

The two agree when each is done correctly. The practical difference is that $\lambda$ belongs to the **variable**, so it is the same for the project, a call on it and a put on it. A discount rate belongs to the **cash flow**, so it is different for all three.

### 1.2 The Workflow

```
 1. List the variables that drive cash flow (price, sales, cost, rent ...)
                              |
 2. Find each variable's RISK-NEUTRAL process
      |                       |                          |
   Investment asset      Futures prices exist      Neither
   growth = r - q        growth from F(t)          growth = m - lambda*s
      |                       |                          |  (lambda from eq. 36.2)
      +-----------------------+--------------------------+
                              |
 3. Value the BASE project: expected cash flows discounted at r
                              |
 4. Add the options
      One or two variables     -> tree, roll back
      Several variables        -> Monte Carlo + least squares (Section 27.8)
      Several options at once  -> track states jointly; do not add values
```

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $\theta$ | Underlying variable; it need not be a traded price |
| $m,\ s$ | Real-world growth rate and volatility of $\theta$ |
| $\mu,\ \sigma$ | Expected return and volatility of a traded security dependent on $\theta$ |
| $\lambda$ | Market price of risk of $\theta$ |
| $\hat E$ | Expectation in the (traditional) risk-neutral world |
| $\rho$ | Correlation of changes in $\theta$ with the market index return |
| $\mu_m,\ \sigma_m$ | Expected return and volatility of the market index |
| $r$ | Risk-free rate, continuously compounded |
| $S,\ F(t)$ | Commodity spot price; futures price for maturity $t$ |
| $a$ | Mean reversion rate of $\ln S$ |
| $V,\ I$ | Project value (excluding investment); investment cost |

> **Notation warning.** In Section 36.2 Hull writes $\mu_i,\sigma_i$ for the growth rate and volatility of the *variable* $\theta_i$. In (36.1), $\mu$ and $\sigma$ belong to a *traded security*. This guide uses $m,s$ for the variable whenever the two could be confused.

### 1.4 Concordance

| Hull reference | Content | In this guide |
|---|---|---|
| Section 36.1 | NPV example; discount rates of options | [2](#2-section-361--capital-investment-appraisal) |
| Eq. (36.1), Example 36.1 | Market price of risk; rental option | [3](#3-section-362--extension-of-the-risk-neutral-valuation-framework) |
| Eq. (36.2), Example 36.2 | CAPM estimate of $\lambda$ | [4](#4-section-363--estimating-the-market-price-of-risk) |
| Business Snapshot 36.1 | Schwartz–Moon model of Amazon.com | [5](#5-section-364--application-to-the-valuation-of-a-business) |
| Eq. (36.3), Figures 36.1–36.4 | Commodity project; abandon; expand | [6.2](#62-the-commodity-project)–[6.6](#66-option-to-expand-figure-364) |
| Multiple options, footnote 3 | Four-state roll-back | [6.7](#67-multiple-options-the-four-state-roll-back) |
| Several stochastic variables | Longstaff–Schwartz | [6.8](#68-several-stochastic-variables) |

> **Precision note.** Every number was recomputed at full precision in Python, then rounded. Items marked *(beyond Hull)* are additions to the textbook. One statement in the text, footnote 3 on p. 812, does not hold at the initial node; see [Section 6.7](#67-multiple-options-the-four-state-roll-back).

---

## 2. Section 36.1 — Capital Investment Appraisal

### 2.1 The Traditional NPV Rule
NPV is the present value of the expected future **incremental** cash flows, discounted at a rate reflecting the project's risk. Accept if positive.

**Hull's example (\$ millions).** Cost 100; expected inflow 25 a year for 5 years; risk-adjusted rate 12%, continuously compounded:
$$-100+\sum_{i=1}^{5}25e^{-0.12i}=\mathbf{-11.53}\quad\Rightarrow\quad\text{reject}$$

### 2.2 Choosing the Discount Rate with the CAPM
1. Take a sample of companies whose main business matches the project.
2. Average their betas to get a **proxy beta**.
3. Required return $=r+\beta_{\text{proxy}}(\mu_m-r)$.

### 2.3 Two Problems
**Problem 1: options have different risk from the project.** Return to Chapter 13: a \$20 stock moves to \$22 or \$18 in 3 months, the strike is 21, $r=4\%$ and the stock's real-world expected return is 10%.

$$p_{\text{RN}}=\frac{e^{0.04\times0.25}-0.9}{0.2}=0.5503,\qquad p_{\text{real}}=\frac{e^{0.10\times0.25}-0.9}{0.2}=0.6266$$

| | Call | Put |
|---|---:|---:|
| Payoff (up, down) | 1, 0 | 0, 3 |
| Risk-neutral value | $e^{-0.01}(0.5503)=0.545$ | $e^{-0.01}(0.4497)(3)=1.336$ |
| Real-world expected payoff | $0.6266$ | $0.3734\times3=1.120$ |
| Implied discount rate | $4\ln\dfrac{0.6266}{0.5448}=\mathbf{55.96\%}$ | $4\ln\dfrac{1.1203}{1.3358}=\mathbf{-70.4\%}$ |

The stock deserves 10%, the call 55.96% and the put $-70.4\%$. We know the option rates only because we already know the option values. An expansion option resembles the call and an abandonment option resembles the put, so there is no direct way to choose rates for them either.

> **Why is the put's rate negative?** The put pays off in bad states. It is insurance, so investors accept an expected loss to hold it. Discounting an abandonment option at the project's rate therefore **undervalues** it.

**Problem 2: the proxy betas are contaminated.** The comparison companies own expansion and abandonment options of their own. Their betas reflect assets *plus* options and may not suit a base project without options.

### 2.4 Even the Base Project Has No Single Rate *(beyond Hull)*
Let $\theta$ have growth $m$, volatility $s$ and price of risk $\lambda$. A claim paying $\theta_T$ is worth
$$\theta_0e^{(m-\lambda s)T}e^{-rT}=E[\theta_T]\,e^{-(r+\lambda s)T}$$
So $r+\lambda s$ is the correct risk-adjusted rate, but **only for a claim proportional to $\theta$**. Subtract a fixed cost and the rate changes. Take $\theta_0=30$, $m=12\%$, $s=20\%$, $\lambda=0.3$, $r=5\%$ and $T=2$ (the inputs of Example 36.1), and a claim paying $\theta_T-C$:

| Fixed cost $C$ | Real-world expected cash flow | Correct value | Implied discount rate |
|---:|---:|---:|---:|
| 0 | 38.14 | 30.61 | 11.0% |
| 10 | 28.14 | 21.56 | 13.3% |
| 20 | 18.14 | 12.51 | 18.6% |
| 25 | 13.14 | 7.99 | 24.9% |
| 30 | 8.14 | 3.46 | 42.7% |

This is **operating leverage**. All five projects have the same underlying risk and the same $\lambda$, yet they need five different discount rates.

---

## 3. Section 36.2 — Extension of the Risk-Neutral Valuation Framework

### 3.1 The Market Price of Risk
From Section 28.1, for any traded security that depends only on $\theta$:
$$\boxed{\lambda=\frac{\mu-r}{\sigma}}\tag{36.1}$$
$\lambda$ is the same for *every* such security. It is a property of $\theta$.

### 3.2 The Rule
A real asset depends on $\theta_1,\theta_2,\dots$, where $d\theta_i/\theta_i=m_i\,dt+s_i\,dz_i$. To value it:

1. **Reduce** the expected growth rate of each $\theta_i$ from $m_i$ to $m_i-\lambda_is_i$.
2. **Discount** expected cash flows at the risk-free rate.

$$\boxed{f_0=e^{-rT}\hat E[f_T],\qquad\frac{d\theta_i}{\theta_i}=(m_i-\lambda_is_i)\,dt+s_i\,d\hat z_i}$$

### 3.3 Proof for One Variable
Hull refers to Technical Note 20. The argument is short.

**Step 1.** For a security $f(\theta,t)$, Itô's lemma gives
$$\mu f=\frac{\partial f}{\partial t}+m\theta\frac{\partial f}{\partial\theta}+\frac12s^2\theta^2\frac{\partial^2f}{\partial\theta^2},\qquad\sigma f=s\theta\frac{\partial f}{\partial\theta}$$
**Step 2.** Write (36.1) as $\mu f-rf=\lambda\sigma f$ and substitute:
$$\frac{\partial f}{\partial t}+(m-\lambda s)\,\theta\frac{\partial f}{\partial\theta}+\frac12s^2\theta^2\frac{\partial^2f}{\partial\theta^2}=rf$$
**Step 3.** By the Feynman–Kac theorem, the solution is the expected payoff discounted at $r$, computed as if $\theta$ grew at $m-\lambda s$. $\blacksquare$

The volatility is unchanged. Only the drift moves.

**Check with a stock (footnote 1).** For a non-dividend-paying stock, $m=\mu$ and $s=\sigma$, so $m-\lambda s=\mu-(\mu-r)=r$, as expected.

> **What is being assumed?** Step 2 needs a market that prices $\theta$'s risk consistently. If no traded security depends on $\theta$, $\lambda$ cannot be observed, and it becomes a modelling input. See [Section 7.6](#76-how-far-can-you-trust-the-answer).

### 3.4 Example 36.1: an Option to Rent Office Space

| Input | Value |
|---|---:|
| Current rent quote | \$30 per sq ft per year |
| Growth $m$; volatility $s$; price of risk $\lambda$ | 12%; 20%; 0.3 |
| Option | Rent 100,000 sq ft at \$35 for 5 years, starting in 2 years |
| Risk-free rate | 5% |
| Price of the option | \$1 million |

**Step 1, annuity.** Rent is paid annually *in advance*, so the first payment is not discounted:
$$A=1+e^{-0.05}+e^{-0.10}+e^{-0.15}+e^{-0.20}=4.5355$$
**Step 2, payoff at year 2.** $\;100{,}000\,A\max(V-35,0)=453{,}550\max(V-35,0)$

**Step 3, risk-neutral growth.** $\;0.12-0.3\times0.2=0.06$, so $\hat E(V)=30e^{0.06\times2}=33.82$

**Step 4, lognormal expectation (15A.1).**
$$d_1=\frac{\ln(33.82/35)+0.2^2\times2/2}{0.2\sqrt2}=0.0207,\qquad d_2=d_1-0.2\sqrt2=-0.2622$$
$$453{,}550\,[33.82\times0.5082-35\times0.3966]=\$1.5015\text{ million}$$
**Step 5, discount.** $\;1.5015\,e^{-0.05\times2}=\mathbf{\$1.3586\text{ million}}$. This exceeds \$1 million, so buy the option.

### 3.5 Reading the Answer *(beyond Hull)*

**How sensitive is it to $\lambda$?** This is the least certain input:

| $\lambda$ | 0 | 0.1 | 0.2 | **0.3** | 0.4 | 0.5 | 0.6 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Value (\$ millions) | 2.408 | 2.012 | 1.663 | **1.359** | 1.097 | 0.875 | 0.689 |

The purchase breaks even at $\lambda=0.442$. A useful way to present the decision is: "buy unless you believe $\lambda$ exceeds 0.44."

**What discount rate would NPV have needed?** With the real-world growth rate of 12%, the expected payoff is \$2.661 million, so
$$\tfrac12\ln(2.661/1.3586)=33.6\%\text{ per year}$$
A claim proportional to rent needs only 11%. Discounting the option at 11% would give \$2.14 million, an overvaluation of 57%.

---

## 4. Section 36.3 — Estimating the Market Price of Risk

### 4.1 The CAPM Formula
Consider an investment asset that depends only on $\theta$. Its return has the same correlation $\rho$ with the market as $\theta$ does.

**Step 1, continuous-time CAPM.** Beta is $\rho\sigma/\sigma_m$ (footnote 2), so $\mu-r=\dfrac{\rho\sigma}{\sigma_m}(\mu_m-r)$.

**Step 2, equation (36.1).** $\mu-r=\lambda\sigma$.

**Step 3, equate and cancel $\sigma$.**
$$\boxed{\lambda=\frac{\rho}{\sigma_m}(\mu_m-r)}\tag{36.2}$$
In words: **$\lambda$ is the correlation with the market times the market's Sharpe ratio.** The volatility of $\theta$ does not appear in $\lambda$. It enters later, through the drift adjustment $\lambda s$. (If the asset falls when $\theta$ rises, both $\sigma$ in (36.1) and the correlation change sign, and (36.2) still holds.)

### 4.2 Example 36.2
Quarterly percentage changes in sales have correlation 0.3 with the S&P 500. Index volatility is 20% and the excess return is 5%:
$$\lambda=\frac{0.3}{0.2}\times0.05=\mathbf{0.075}$$

### 4.3 When You Do Not Need (36.2)

| Variable | Risk-neutral process comes from | $\lambda$ needed? |
|---|---|---|
| Price of an investment asset | Total return equals $r$ | No |
| Short-term interest rate | Initial term structure (Chapters 31–32) | No |
| Commodity price | Futures prices (Chapter 35) | No |
| New product's sales or price | Proxy: similar products' $\rho$ | Yes, by proxy |
| Variable unrelated to the market | $\lambda=0$; real-world drift | Zero |

Example 35.2 (cattle breeding) is the simplest real options calculation in the book: the project's revenue is valued directly from the futures price.

### 4.4 Estimation Error *(beyond Hull)*
The standard error of a sample correlation is about $(1-\rho^2)/\sqrt n$. With ten years of quarterly data ($n=40$) in Example 36.2:
$$\text{s.e.}(\hat\rho)\approx\frac{0.91}{\sqrt{40}}=0.144\quad\Rightarrow\quad\text{s.e.}(\hat\lambda)\approx0.144\times0.25=0.036$$
So $\lambda=0.075\pm0.036$, *before* allowing for uncertainty in the market risk premium itself. Always report a sensitivity table like the one in Section 3.5.

**Smoothed data.** Appraisal-based series, such as property values, lag the market. Their measured volatility and correlation are too low, so $\lambda s$ is understated and the project is overvalued. Use longer return intervals or de-smooth the data.

---

## 5. Section 36.4 — Application to the Valuation of a Business

### 5.1 Why Multiples Fail for Young Companies
A price/earnings multiplier needs meaningful earnings, and young companies often have losses. The real options procedure is:

1. Relate cash flows to drivers: sales growth, variable cost percentage, fixed costs.
2. Estimate a risk-neutral process for each key driver.
3. Simulate net cash flows with Monte Carlo.
4. Include a **rule for bankruptcy**.
5. Discount the expected cash flows at the risk-free rate.

### 5.2 Business Snapshot 36.1: Schwartz and Moon (2000) on Amazon.com

$$\frac{dR}R=\mu\,dt+\sigma(t)\,dz_1,\qquad d\mu=\kappa(\bar\mu-\mu)\,dt+\eta(t)\,dz_2$$
$R$ is revenue and $\mu$ is its growth rate; $dz_1$ and $dz_2$ are uncorrelated.

| Assumption | Value |
|---|---|
| Cost of goods sold; other variable costs | 75%; 19% of sales |
| Fixed expenses | \$75 million per quarter |
| Initial sales; initial cash | \$356 million (quarterly); \$906 million |
| Tax loss carryforward; tax rate | \$559 million; 35% |
| Horizon; terminal value | 25 years; 10 × pretax operating profit |
| Bankruptcy | When cash becomes negative |
| $\lambda$ for $R$; $\lambda$ for $\mu$ | Estimated from data; zero |
| **Estimated share value (end 1999)** | **\$12.42** |
| Market price | \$76.125, before the sharp fall in 2000 |

The valuation also allowed for exercise of convertible bonds and employee stock options.

**The key finding:** the value is very sensitive to $\eta(t)$, the volatility of the *growth rate*.

### 5.3 Why Growth-Rate Volatility Matters So Much *(beyond Hull)*
Two effects combine.

- **Compounding.** Revenue is the exponential of accumulated growth. If $G=\int_0^T\mu\,dt$ is normal, then $E[e^G]=e^{E[G]+\frac12\operatorname{Var}(G)}$. Growth shocks persist, so $\operatorname{Var}(G)$ builds up quickly.
- **Limited liability.** Bankruptcy cuts off the bad paths, so extra dispersion mainly adds upside.

**Illustration.** The simulation below keeps Hull's cost, tax, cash, horizon and terminal assumptions. The remaining inputs are **my own round numbers, not the paper's**, and there are no convertibles or employee options. The point is the pattern, not the price of Amazon.

*Extra inputs (quarterly): $\mu_0=0.11$, $\bar\mu=0.015$, $\kappa=0.07$; $\sigma$ falls from 0.10 to 0.05 and $\eta$ from $\eta_0$ to 0, both at rate 0.07; $\lambda_R=0.10$; $r=1.25\%$; terminal multiple applied to annualized profit.*

| Initial $\eta_0$ | 0 | 0.01 | 0.02 | 0.03 | 0.04 |
|---|---:|---:|---:|---:|---:|
| Mean value (\$ billions) | 3.51 | 4.00 | 5.67 | 9.26 | 16.88 |
| Median path (\$ billions) | 2.92 | 2.90 | 2.87 | 2.80 | 2.70 |
| Probability of bankruptcy | 22% | 27% | 34% | 38% | 41% |

Raising $\eta_0$ makes the typical path *worse* and bankruptcy *more* likely, yet the value rises almost fivefold. All of the gain comes from a few extreme winners. That is what Hull means by optionality, and it is also why such valuations are fragile.

---

## 6. Section 36.5 — Evaluating Options in an Investment Opportunity

### 6.1 The Catalogue

| Real option | Financial equivalent | Underlying | Strike |
|---|---|---|---|
| **Abandon** | American put | Project value | Liquidation value less closing costs (can be negative) |
| **Expand** | American call | Value of additional capacity | Cost of creating the capacity |
| **Contract** | American put | Value of lost capacity | PV of future expenditures saved |
| **Defer** | American call | Project value | Investment cost |
| **Extend life** | European call | Asset's future value | Fixed payment for the extension |

Building spare capacity at the start lowers the strike of a later expansion option. The extra initial spending is effectively an option premium.

### 6.2 The Commodity Project

| Item | Value |
|---|---|
| Investment | \$15 million now |
| Output | 2 million units a year for 3 years |
| Costs | \$6 million a year fixed, plus \$17 per unit |
| Risk-free rate | 10% |
| Spot; 1-, 2-, 3-year futures | \$20; \$22, \$23, \$24 |

**Base value.** The futures price is the risk-neutral expected spot price. Cash flow in year $i$ is $2F(i)-2\times17-6=2F(i)-40$ (millions):

| Year | $F$ | Expected cash flow | Present value |
|---:|---:|---:|---:|
| 1 | 22 | 4.0 | 3.619 |
| 2 | 23 | 6.0 | 4.912 |
| 3 | 24 | 8.0 | 5.927 |
| | | **Total** | **14.458** |
| | | **Less investment of 15** | $\mathbf{-0.54}$ |

Without options, reject. No volatility, tree or $\lambda$ was needed, because the cash flows are *linear* in the price.

### 6.3 The Tree (Figure 36.1)
Options are nonlinear, so we now need the full distribution:
$$d\ln S=[\theta(t)-a\ln S]\,dt+\sigma\,dz,\qquad a=0.1,\ \sigma=0.2\tag{36.3}$$

**Construction (Sections 32.5 and 35.4).**
1. Build a trinomial tree for $X$, where $dX=-aX\,dt+\sigma\,dz$ and $X_0=0$, with spacing $\Delta X=\sigma\sqrt{3\Delta t}=0.3464$.
2. At level $j$, use the normal-branching probabilities
$$p_u=\tfrac16+\tfrac12(a^2j^2\Delta t^2-aj\Delta t),\quad p_m=\tfrac23-a^2j^2\Delta t^2,\quad p_d=\tfrac16+\tfrac12(a^2j^2\Delta t^2+aj\Delta t)$$
3. Switch branching at $j_{\max}$, the smallest integer greater than $0.184/(a\Delta t)=1.84$, that is $j_{\max}=2$.
4. Shift each date by $\alpha_i$ so that $\hat E[S(t_i)]=F(t_i)$. This gives $\alpha_1=3.071$ and $\alpha_2=3.099$.

```
 Year 0        Year 1        Year 2        Year 3

                             E 44.35       J 45.68
               B 30.49       F 31.37       K 32.30
 A 20.00       C 21.56       G 22.18       L 22.85
               D 15.25       H 15.69       M 16.16
                             I 11.10       N 11.43
```

| Node | A | B | C | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $p_u$ | .1667 | .1217 | .1667 | .2217 | .8867 | .1217 | .1667 | .2217 | .0867 |
| $p_m$ | .6666 | .6566 | .6666 | .6566 | .0266 | .6566 | .6666 | .6566 | .0266 |
| $p_d$ | .1667 | .2217 | .1667 | .1217 | .0867 | .2217 | .1667 | .1217 | .8867 |

*(E branches down only: to J, K, L. I branches up only: to L, M, N.)*

### 6.4 Rolling Back the Base Project (Figure 36.2)
**Convention.** The value at a node *excludes* the cash flow received at that node and includes everything later. So
$$V_{\text{node}}=e^{-r\Delta t}\sum_kp_k\,(V_k+\text{cash flow at }k)$$

```
 Year 0        Year 1        Year 2        Year 3

                             E  42.24      J 0
               B 38.32       F  21.42      K 0
 A 14.46       C 10.80       G   5.99      L 0
               D -9.65       H  -5.31      M 0
                             I -13.49      N 0
```

**Node H.** Year-3 cash flows at L, M and N are 5.70, $-7.68$ and $-17.14$:
$$[0.2217(5.70)+0.6566(-7.68)+0.1217(-17.14)]e^{-0.1}=-5.31$$
**Node C.** Year-2 cash flow at F is $2(31.37)-40=22.74$, giving $21.42+22.74=44.16$. Similarly 10.35 at G and $-13.93$ at H:
$$[0.1667(44.16)+0.6666(10.35)+0.1667(-13.93)]e^{-0.1}=10.80$$
**Node A.** 14.46, and $14.46-15=-0.54$ ✓, matching Section 6.2.

### 6.5 Option to Abandon (Figure 36.3)
No salvage value and no further payments after abandonment: an American put on the project with **strike zero**. Payoff $=\max(-V,0)$.

```
 Year 0        Year 1        Year 2
                             E  0
               B 0           F  0
 A 1.94        C 0.80        G  0
               D 9.65*       H  5.31*
                             I 13.49*          * = exercise
```

| Node | Value if held | Value if exercised | Decision |
|---|---|---:|---|
| D | $[0.1217(13.49)+0.6566(5.31)+0.2217(0)]e^{-0.1}=4.64$ | 9.65 | **Abandon** |
| C | $[0.1667(5.31)]e^{-0.1}=0.80$ | $-10.80$ | Hold |
| A | $[0.6666(0.80)+0.1667(9.65)]e^{-0.1}=\mathbf{1.94}$ | $-14.46$ | Hold |

$$\text{Project with option}=-0.54+1.94=\mathbf{+1.40}\quad\Rightarrow\quad\text{accept}$$

> **Why abandon at D rather than wait?** Waiting means paying the year-2 loss first. At D the expected later cash flows are negative, and the chance of a recovery is not worth that cost. This is a difference from a put on a stock: keeping the option alive means continuing to operate the project.

### 6.6 Option to Expand (Figure 36.4)
At any time the scale can be raised by 20% for \$2 million: output becomes 2.4 million units and fixed costs \$7.2 million. Everything scales, so this is an American call on **20% of the base project** with strike 2. Payoff $=\max(0.2V-2,0)$.

```
 Year 0        Year 1        Year 2
                             E 6.45*
               B 5.66*       F 2.28*
 A 1.06        C 0.34        G 0
               D 0           H 0
                             I 0              * = exercise
```

| Node | Value if held | Value if exercised | Decision |
|---|---:|---:|---|
| E | 0 | $0.2(42.24)-2=6.45$ | **Expand** |
| F | 0 | $0.2(21.42)-2=2.28$ | **Expand** |
| B | $[0.1217(6.45)+0.6566(2.28)]e^{-0.1}=2.07$ | $0.2(38.32)-2=5.66$ | **Expand** |
| C | $[0.1667(2.28)]e^{-0.1}=0.34$ | $0.2(10.80)-2=0.16$ | Hold |
| A | $[0.1667(5.66)+0.6666(0.34)]e^{-0.1}=\mathbf{1.06}$ | $0.2(14.46)-2=0.89$ | Hold |

$$\text{Project with option}=-0.54+1.06=\mathbf{+0.52}\quad\Rightarrow\quad\text{accept}$$

**If fixed costs do not rise by the full 20%.** The payoff is no longer a fraction of $V$. Record two values at each node: the PV of subsequent fixed costs, and the PV of subsequent revenue net of variable costs, $V^{\text{var}}$.

*Extension (beyond Hull): fixed costs stay at \$6 million.* The payoff is $0.2V^{\text{var}}-2$. At A, $V^{\text{var}}=29.24$, so exercising pays $0.2(29.24)-2=3.85$ and holding is worth less. The company should expand **immediately**, and the option is worth 3.85 instead of 1.06.

### 6.7 Multiple Options: the Four-State Roll-Back
Options on the same project interact, so values generally do not add. Hull's method is to keep four states at each node: (not abandoned / abandoned) × (not expanded / expanded). Abandoned states are worth zero here, which leaves two to compute. With $CF=2S-40$:
$$W^{X}=\max\left(0,\ e^{-r\Delta t}\hat E[W^X+1.2\,CF]\right)\qquad\text{(expanded)}$$
$$W^{N}=\max\left(0,\ e^{-r\Delta t}\hat E[W^N+CF],\ W^X-2\right)\qquad\text{(not expanded)}$$

| Node | $W^X$ | Continue, not expanded | Expand now ($W^X-2$) | Best |
|---|---:|---:|---:|---|
| B | 45.98 | 40.39 | 43.98 | Expand |
| C | 13.92 | 11.95 | 11.92 | Continue |
| D | 0 | $-5.01$ | $-2.00$ | Abandon |
| **A** | 19.68 | 17.46 | **17.68** | **Expand** |

$$\text{Project value}=17.68-15=\mathbf{+2.68},\qquad\text{options}=\mathbf{3.22}$$

> **Precision note on footnote 3.** Hull says the two options "do not interact in Figures 36.3 and 36.4". If so, the combined value would be $1.94+1.06=3.00$. That is right at every node *except A*. Without abandonment, expanding at A pays $0.2(14.46)-2=0.89$, less than the 1.06 from waiting. With abandonment, the project at A is worth $14.46+1.94=16.40$, so expanding pays $0.2(16.40)-2=1.28$, more than 1.06. The gain from interaction is $1.28-1.06=0.22$, and $3.00+0.22=3.22$. If expansion is not allowed at time 0, the total is 3.00 and the footnote is exact.

Here the options are **complements**: being able to abandon makes extra capacity less risky to buy. Other pairs are substitutes. For example, an option to contract is worth less when you can also abandon.

### 6.8 Several Stochastic Variables
With several variables, the base project is usually valued by Monte Carlo. Options are harder, because simulation runs forward and does not reveal the value of continuing.

**Longstaff–Schwartz (Section 27.8)** solves this. Working backward, regress realized discounted future cash flows on functions of the current state variables, use the fitted value as the continuation value, and exercise when that is better. Schwartz and Moon explain how to do this for Amazon.com with revenue, growth rate, volatilities, cash and loss carryforwards as regressors. The point is that bankruptcy when cash reaches zero is not necessarily optimal: shareholders should abandon when the value of continuing is negative (footnote 4). Section 7.2 tests the method on the commodity project.

---

## 7. Advanced Extensions & Practitioner Topics

*Everything in this section is beyond Hull, although Sections 7.1–7.4 use his commodity project.*

### 7.1 The Other Three Options on Hull's Tree

**Option to contract.** At any time the company can cut scale by 25% and receive \$1 million of net savings. The payoff is $1-0.25V$. Exercise at D (3.41), H (2.33) and I (4.37); the option is worth **0.73**.

**Option to defer.** Suppose the right to extract ends in year 3, so that waiting loses production, and the investment remains \$15 million. This is an American call with payoff $V-15$:

| Node | Hold | Invest | Decision |
|---|---:|---:|---|
| E, F | 0 | 27.24, 6.42 | Invest |
| B | 6.81 | 23.32 | Invest |
| C | 0.97 | $-4.20$ | Wait |
| A | **4.10** | $-0.54$ | **Wait** |

**Option to extend.** Assume a 4-year futures price of \$25. In year 3 the company can pay \$4 million to operate for a fourth year. At nodes J, K, L, M and N, year-4 cash flow is worth 44.66, 23.19, 7.29, $-4.36$ and $-12.80$. This European call is worth **5.73**. A commitment to extend, with no choice, would be worth only 3.74.

**Ranking the strategies:**

| Strategy | Value (\$ millions) |
|---|---:|
| Invest now, no options | $-0.54$ |
| Invest now, expansion option | 0.52 |
| Invest now, abandonment option | 1.40 |
| Invest now, both | 2.68 |
| **Wait**, no other options | **4.10** |
| **Wait**, with both options | **5.16** |

> **A positive value is not enough.** The abandonment option turns the project from "reject" into "accept", but if waiting is possible, investing now destroys value: $1.40<4.10$. The right test is not "is it positive?" but "is it greater than the best alternative, including waiting?"

### 7.2 Is a Three-Step Tree Accurate Enough?
Hull uses annual steps for clarity. Refining the tree, with futures prices interpolated log-linearly, gives:

| | Abandon | Expand | Both |
|---|---:|---:|---:|
| Hull's tree, 1 step a year | 1.94 | 1.06 | 3.22 |
| 12 steps a year, decisions **annual** | 1.38 | 1.18 | 2.57 |
| 52 steps a year, decisions **annual** | 1.39 | 1.19 | 2.59 |
| 52 steps a year, decisions at **any** step | 3.58 | 2.41 | 6.04 |

- **Discretization.** With annual decisions, the exact abandonment value (by numerical integration) is **1.389**, so Hull's coarse tree is about 40% too high. A one-million-path Longstaff–Schwartz run gives 1.387 with a standard error of 0.006 ✓.
- **Critical prices.** The exact policy is to abandon if the price is below \$17.54 at year 1 or \$18.75 at year 2.
- **Decision frequency.** The last row more than doubles the values, but be careful. The model books a whole year's cash flow on one day, so a manager deciding weekly can abandon just before a loss is recorded. With frequent decisions, cash flows must accrue continuously too.

### 7.3 What Volatility Does

| $\sigma$ | Base NPV | Abandon | Expand | Project with both |
|---:|---:|---:|---:|---:|
| 5% | $-0.54$ | 0.00 | 0.89 | 0.35 |
| 10% | $-0.54$ | 0.08 | 0.89 | 0.44 |
| 15% | $-0.54$ | 0.92 | 0.89 | 1.46 |
| **20%** | $-0.54$ | **1.94** | **1.06** | **2.68** |
| 25% | $-0.54$ | 2.90 | 1.35 | 3.83 |
| 30% | $-0.54$ | 3.80 | 1.64 | 4.91 |
| 40% | $-0.54$ | 5.43 | 2.25 | 7.14 |

*(Hull's annual tree, futures prices held fixed.)* The base NPV never moves. All value from uncertainty comes from flexibility. At low volatility the expansion option equals its immediate exercise value, 0.89, which is a floor.

**A common confusion:** higher volatility raises value here because the futures prices are *held fixed*. If instead you start from a real-world growth rate and a positive $\lambda$, a higher $s$ also lowers the drift $m-\lambda s$, which can reduce the value.

### 7.4 Hedging the Project
Sensitivity of value to each futures price (\$ millions per \$1), found by revaluing the tree:

| | $F(1)$ | $F(2)$ | $F(3)$ |
|---|---:|---:|---:|
| Base project ($2e^{-0.1i}$) | 1.810 | 1.637 | 1.482 |
| With abandonment | 1.810 | 1.441 | 1.180 |
| With both (expanded at once) | 2.172 | 1.729 | 1.417 |

A futures contract settles without discounting, so the base project is hedged by shorting about 2 million units for each year (fewer today, if the hedge is tailed). With the abandonment option the company should sell **fewer** units, and fewer still for later years, because it may never produce them. A full output hedge would leave it over-hedged exactly when prices fall and it abandons.

### 7.5 The Perpetual Option to Invest (McDonald–Siegel, Dixit–Pindyck)
How far above cost should project value be before you invest? Let $V$ follow, in the risk-neutral world,
$$dV=(r-q)V\,dt+\sigma V\,d\hat z$$
The right to invest $I$ never expires. The yield $q$ is the **cost of waiting**: cash flows missed, or value lost to competitors. If $V$ really grows at $m$ and its required return is $\mu=r+\lambda\sigma$, then $q=\mu-m$.

**Step 1, ODE.** With no expiry, time drops out of the differential equation:
$$\tfrac12\sigma^2V^2F''+(r-q)VF'-rF=0$$
**Step 2, solution.** Try $F=BV^\beta$ and use $F(0)=0$, which keeps only the root above 1:
$$\beta=\frac12-\frac{r-q}{\sigma^2}+\sqrt{\left(\frac{r-q}{\sigma^2}-\frac12\right)^2+\frac{2r}{\sigma^2}}$$
**Step 3, boundary conditions at the trigger $V^*$.** Value matching, $F(V^*)=V^*-I$; smooth pasting, $F'(V^*)=1$. Dividing one by the other gives $V^*/\beta=V^*-I$, so
$$\boxed{V^*=\frac{\beta}{\beta-1}I,\qquad F(V)=(V^*-I)\left(\frac V{V^*}\right)^\beta\quad(V\le V^*)}$$
Since $\beta>1$, the trigger is always **above** cost.

**Numbers** for $V=I=100$ and $r=5\%$, so the simple NPV is zero:

| | $\beta$ | Trigger $V^*/I$ | Value of the option |
|---|---:|---:|---:|
| $q=4\%$, $\sigma=10\%$ | 2.70 | 1.59 | 16.86 |
| $q=4\%$, $\sigma=20\%$ | 1.85 | **2.18** | 27.89 |
| $q=4\%$, $\sigma=30\%$ | 1.51 | 2.95 | 37.97 |
| $q=4\%$, $\sigma=40\%$ | 1.34 | 3.93 | 46.75 |
| $q=2\%$, $\sigma=20\%$ | 1.35 | 3.85 | 46.13 |
| $q=8\%$, $\sigma=20\%$ | 3.27 | 1.44 | 13.38 |

With 20% volatility and a 4% cost of waiting, a project should be worth more than **twice** its cost before you invest. This helps explain why companies use hurdle rates well above their cost of capital. As $q\to0$ the trigger goes to infinity: with no cost of waiting, never invest early, just as an American call on a non-dividend-paying stock is never exercised early.

**Finite lives** ($q=4\%$, $\sigma=20\%$, binomial tree):

| Years to decide | 1 | 3 | 5 | 10 | 30 | Perpetual |
|---|---:|---:|---:|---:|---:|---:|
| Option value | 8.12 | 13.59 | 16.84 | 21.49 | 26.77 | 27.89 |

### 7.5A Dixit–Pindyck Hysteresis, Multi-Factor LSMC, Option Games & Formal Proof of Why WACC Fails *(beyond Hull)*

1. **Dixit–Pindyck Hysteresis (Entry/Exit Switching with Costs $K_{\text{open}}, K_{\text{close}}$):**
   Suppose an active mine earns flow $P - c$ and can be mothballed by paying $K_{\text{close}}$, while an idle mine can be reopened by paying $K_{\text{open}}$. Solving the coupled ODEs for $V_{\text{active}}(P)$ and $V_{\text{idle}}(P)$ with value-matching and smooth-pasting at thresholds $P_L < P_H$ produces **hysteresis (a zone of inaction $[P_L, P_H]$)**: an idle plant waits until $P \ge P_H$ (above break-even $c + r K_{\text{open}}$) to open, yet once open stays operating down to $P \le P_L$ (even below $c$!) to avoid losing the option to remain open without paying $K_{\text{open}}$ again.

2. **Multi-Factor LSMC vs. Dynamic Programming Trees:**
   With $d \ge 3$ stochastic state variables (e.g., commodity price, stochastic convenience yield, capex/reserve uncertainty), recombining trees require $\mathcal{O}(3^{dn})$ nodes and become intractable (**curse of dimensionality**). **Longstaff–Schwartz Monte Carlo (LSMC)** regresses future continuation values on polynomial basis functions $\psi_k(X_1, \dots, X_d)$ across simulated risk-neutral paths, pricing complex multi-factor abandonment/expansion options cleanly in $\mathcal{O}(M \cdot N)$ time.

3. **Game-Theoretic Real Options (Option Games):**
   When two symmetric rivals hold the same investment option, monopoly deferral ($V_M^*$) breaks down: if waiting allows a competitor to preempt and seize first-mover market share, each firm accelerates investment down to the **preemption trigger** $V_P^* < V_M^*$ where leader payoff equals follower payoff ($L(V_P^*) = F(V_P^*)$)—eroding option time value.

4. **Formal Continuous-Time Proof of Why Constant WACC Fails for Real Options:**
   Let $V_t$ be the project's underlying traded-twin value with constant CAPM beta $\beta_V$ and expected return $\mu_V = r + \beta_V(\mu_m - r)$. By Itô's lemma, an option $F(V,t)$ satisfies:
   $$\frac{dF}{F} = \mu_F\,dt + \frac{F_V V}{F}\sigma_V\,dZ \implies \beta_F(V,t) = \Omega(V,t)\,\beta_V, \qquad \Omega(V,t) = \frac{V\,\partial F/\partial V}{F}$$
   For a call (expansion/deferral) option, elasticity $\Omega > 1$ (e.g., at $V=K=100, r=5\%, q=4\%, \sigma=20\%, T=1$, $C = 8.1026$, $\Delta = 0.5377 \implies \Omega = \mathbf{6.64\times \beta_V}$!) and shrinks toward $1$ as $V \to \infty$; for a put (abandonment) option, $\Omega < 0$ ($\beta_F < 0$, so required return $< r$!). Because $\Omega(V,t)$ varies dramatically across states and time, **no single constant WACC can ever match the option's true risk-adjusted discount rate**—whereas risk-neutral valuation ($m^* = m - \lambda s$, discounting at $r$) prices every node consistently.

### 7.6 How Far Can You Trust the Answer?

| Issue | Why it matters | Practical response |
|---|---|---|
| Underlying not traded | $\lambda$ cannot be observed or hedged | Use (36.2), proxies and sensitivity tables |
| Private (technical) risk | Will the drill find oil? Will the drug work? | If unrelated to the market, use $\lambda=0$ and real probabilities |
| Competition | Rivals also hold the option, and waiting may forfeit it | Raise $q$, or use option-game models |
| Suboptimal exercise | Managers resist closing their own projects | Set triggers in advance; value a realistic policy |
| Volatility input | Project volatility is not the commodity's volatility | Model the driver, as Hull does, not $V$ directly |
| Double counting | A premium discount rate *and* reduced growth | Adjust once only |
| Advocacy | "Strategic value" can justify anything | State what decision changes, when, and on what evidence |

**Mixing the two kinds of risk.** Suppose a well succeeds with probability 30%, independent of the market, and then produces a cash flow linear in the oil price. Use 30% as it is, use the oil *futures* price for the revenue, and discount at $r$. Do not add a premium to the discount rate for the chance of a dry well: that risk is diversifiable, and the 30% already accounts for it.

**Decision trees versus real options.** A decision-analysis tree models flexibility but normally uses real-world probabilities with one constant discount rate. Section 2.3 shows the flaw: each option needs a different rate at each node. Risk-neutral probabilities fix it while keeping the same tree.

---

## 8. Complete Worked Solutions to All Practice Questions (36.1–36.7)

*Hull's questions are paraphrased below.*

### Question 36.1
**Problem:** Explain the difference between the NPV approach and the risk-neutral valuation approach for a new capital investment. What are the advantages of the latter for real options?

**Solution:**

**NPV approach.** Estimate expected cash flows in the **real world** and discount them at a **risk-adjusted rate** that reflects the project's risk.

**Risk-neutral approach.** Reduce the growth rate of each underlying variable by $\lambda s$, estimate expected cash flows in the **risk-neutral world**, and discount at the **risk-free rate**.

**Advantages for real options:**
1. No risk-adjusted discount rate is needed. The right rate for an embedded option is very hard to find and changes with the value of the underlying (Section 2.3: 55.96% for a call and $-70.4\%$ for a put on the *same* stock).
2. The same $\lambda$ values the base project and all of its options, so the results are consistent.
3. When futures prices or traded assets exist, the risk-neutral process can be read from the market and $\lambda$ is not needed at all.

---

### Question 36.2
**Problem:** Copper has a market price of risk of 0.5 and volatility of 20% per annum. The spot price is 80 cents per pound and the 6-month futures price is 75 cents. What is the expected percentage growth rate of the price over the next 6 months?

**Solution:**

**Step 1, risk-neutral growth.** The futures price is the risk-neutral expected spot price:
$$\frac{1}{0.5}\ln\frac{75}{80}=-0.1291\quad\text{per annum}$$
**Step 2, real-world growth.** Add back $\lambda s=0.5\times0.2=0.10$:
$$m=-0.1291+0.10=-0.0291$$
The expected growth rate is $\mathbf{-2.9\%}$ **per annum** (continuously compounded), or about $-1.45\%$ over the 6 months. The expected spot price is $80e^{-0.0291\times0.5}=78.85$ cents.

*Note:* $78.85>75$. With $\lambda>0$ the futures price is below the expected future spot price, so a long futures position earns a risk premium.

---

### Question 36.3
**Problem:** Show that a commodity with convenience yield $y$ and storage cost $u$ grows at $r-y+u$ in the traditional risk-neutral world. Deduce the relationship between its market price of risk, real-world growth rate, volatility, $y$ and $u$.

**Solution:**

**Step 1.** Holding the commodity has three effects per unit of value per unit of time: price growth, a benefit $y$, and a cost $u$. The convenience yield acts like a dividend yield and the storage cost like a negative dividend yield.

**Step 2.** In the risk-neutral world the total return is $r$:
$$\text{growth}+y-u=r\quad\Longrightarrow\quad\boxed{\text{growth}=r-y+u}$$
*Check:* this gives $\hat E(S_T)=S_0e^{(r-y+u)T}$, which is the futures price $F_0=S_0e^{(r+u-y)T}$ from Chapter 5 ✓.

**Step 3.** The risk-neutral growth rate is also $m-\lambda s$, so
$$m-\lambda s=r-y+u\quad\Longrightarrow\quad\boxed{\lambda=\frac{m+y-u-r}{s}}$$
The numerator is the total expected return on holding the commodity, $m+y-u$, less the risk-free rate. This is just (36.1) again.

---

### Question 36.4
**Problem:** A company's gross revenue has correlation 0.2 with the market index. The market excess return is 6% and its volatility is 18%. Find the market price of risk of revenue.

**Solution:** From (36.2):
$$\lambda=\frac{\rho}{\sigma_m}(\mu_m-r)=\frac{0.2}{0.18}\times0.06=\mathbf{0.0667}$$

---

### Question 36.5
**Problem:** An option gives delivery of 1 million units of a commodity in 3 years at \$25 per unit. The 3-year futures price is \$24, $r=5\%$ and the futures volatility is 20%. Value the option.

**Solution:** The futures contract matures with the option, so use Black's model with $F_0=24$, $K=25$, $T=3$:
$$d_1=\frac{\ln(24/25)+0.2^2\times3/2}{0.2\sqrt3}=0.0554,\qquad d_2=d_1-0.2\sqrt3=-0.2910$$
$$c=e^{-0.05\times3}\,[24\times0.5221-25\times0.3855]=\$2.489\text{ per unit}$$
For 1 million units: $\mathbf{\$2.489\text{ million}}$.

---

### Question 36.6
**Problem:** A lease gives the right to buy a car in 4 years for \$10,000. The car is worth \$30,000 today and follows $dS=\mu S\,dt+\sigma S\,dz$ with $\mu=-0.25$ and $\sigma=0.15$. The market price of risk is $-0.1$ and $r=6\%$. Value the option.

**Solution:**

**Step 1, risk-neutral growth.** Watch the double negative:
$$\mu-\lambda\sigma=-0.25-(-0.1)(0.15)=-0.235$$
**Step 2, expected price.** $\;\hat E(S_T)=30{,}000\,e^{-0.235\times4}=\$11{,}718.84$

**Step 3, Black-type formula.**
$$d_1=\frac{\ln(11{,}718.84/10{,}000)+0.15^2\times4/2}{0.15\sqrt4}=0.6787,\qquad d_2=0.6787-0.30=0.3787$$
$$c=e^{-0.06\times4}\,[11{,}718.84\times0.7513-10{,}000\times0.6475]=\mathbf{\$1{,}832}$$

**The sign matters.** Ignoring $\lambda$ gives \$1,447, and using the wrong sign (growth of $-0.265$) gives \$1,119.

*Note:* the car's value cannot be hedged by shorting \$30,000 of cars at the risk-free rate. A used car is a consumption asset and depreciates quickly, so plain Black–Scholes–Merton with $S_0=30{,}000$ and drift $r$ would be badly wrong.

---

### Question 36.7
**Problem:** Wheat spot, 6-month and 12-month futures prices are 250, 260 and 270 cents per bushel. The price follows (36.3) with $a=0.05$ and $\sigma=0.15$. Construct a two-step tree. A farmer's project costs \$10,000 now and \$90,000 in 6 months, and adds 40,000 bushels for sale in 1 year. Value the project, and the option to abandon in 6 months and avoid the \$90,000. $r=5\%$.

**Solution:**

**Step 1, geometry.** $\Delta t=0.5$, so $\Delta X=0.15\sqrt{3\times0.5}=0.1837$. Branching changes only at $j_{\max}=\lceil0.184/0.025\rceil=8$, so all branching here is normal.

**Step 2, probabilities.** $a\Delta t=0.025$:

| Node | $p_u$ | $p_m$ | $p_d$ |
|---|---:|---:|---:|
| A, C ($j=0$) | 0.1667 | 0.6667 | 0.1667 |
| B ($j=1$) | 0.1545 | 0.6660 | 0.1795 |
| D ($j=-1$) | 0.1795 | 0.6660 | 0.1545 |

**Step 3, match the futures prices.** At 6 months:
$$e^{\alpha_1}(0.1667e^{0.1837}+0.6667+0.1667e^{-0.1837})=260\ \Rightarrow\ e^{\alpha_1}=258.54$$
At 1 year the same calculation, with the five node probabilities, gives $e^{\alpha_2}=267.05$.

```
 Today         6 months      1 year
                             E 385.63
               B 310.68      F 320.91
 A 250.00      C 258.54      G 267.05       (cents per bushel)
               D 215.15      H 222.24
                             I 184.94
```

**Step 4, project without the option.** The expected price is the futures price, 270 cents, so expected revenue is $40{,}000\times\$2.70=\$108{,}000$:
$$-10{,}000-90{,}000e^{-0.05\times0.5}+108{,}000e^{-0.05\times1}=\mathbf{\$4{,}955}$$

**Step 5, abandonment option.** At 6 months, compare the \$90,000 cost with the present value of revenue:

| Node | $\hat E$(price in 6 months), cents | PV of revenue | Less 90,000 | Put payoff |
|---|---:|---:|---:|---:|
| B | 321.24 | 125,324 | 35,324 | 0 |
| C | 268.56 | 104,772 | 14,772 | 0 |
| D | 224.52 | 87,590 | $-2{,}410$ | **2,410** |

$$\text{Option value}=0.1667\times2{,}410.16\times e^{-0.05\times0.5}=\mathbf{\$392}$$
**With the option the project is worth** $4{,}954.89+391.78=\mathbf{\$5{,}347}$.

*Notes:* the \$10,000 is sunk by the 6-month date and plays no part in the decision. The \$90,000 has not yet been paid, so it is the put's effective strike.

---

### Answer Key at a Glance

| Question | Answer |
|---|---|
| 36.1 | Real-world flows at a risk-adjusted rate vs. adjusted growth at the risk-free rate |
| 36.2 | $-2.9\%$ per annum (about $-1.45\%$ over 6 months) |
| 36.3 | $\lambda=(m+y-u-r)/s$ |
| 36.4 | $0.0667$ |
| 36.5 | \$2.489 million |
| 36.6 | \$1,832 |
| 36.7 | Project \$4,955; abandonment option \$392; total \$5,347 |

---

## 9. Python Toolkit

The block is self-contained (NumPy and SciPy). Running it re-checks the examples, Figures 36.1–36.4, the practice answers and the main extension results.

```python
import numpy as np
from math import ceil, exp, log, sqrt
from scipy.stats import norm
N = norm.cdf

# ---------- closed forms ----------
def black(F, K, vol, T, df, cp=1):
    d1 = (log(F / K) + vol**2 * T / 2) / (vol * sqrt(T)); d2 = d1 - vol * sqrt(T)
    return cp * df * (F * N(cp * d1) - K * N(cp * d2))

def lam_capm(rho, excess, vol_m):                         # eq. (36.2)
    return rho * excess / vol_m

def perpetual_invest(V, I, r, q, vol):                    # Section 7.5
    k = (r - q) / vol**2 - 0.5
    b = -k + sqrt(k * k + 2 * r / vol**2); trig = b / (b - 1) * I
    return trig, (trig - I) * (V / trig) ** b if V < trig else V - I

# ---------- trinomial tree for eq. (36.3), fitted to futures ----------
def commodity_tree(S0, fut, a, vol, dt):
    """Prices S[i] (low to high) and transition matrices P[i]."""
    dx = vol * sqrt(3 * dt); jm = ceil(0.184 / (a * dt))
    S, P, Q = [np.array([float(S0)])], [], np.array([1.0])
    for i, F in enumerate(fut):
        h, h2 = min(i, jm), min(i + 1, jm)
        M = np.zeros((2 * h + 1, 2 * h2 + 1))
        for j in range(-h, h + 1):
            e = a * j * dt; k = j
            pu, pm, pd = 1/6 + (e*e - e) / 2, 2/3 - e*e, 1/6 + (e*e + e) / 2
            if j == jm:                                   # branches level, down 1, down 2
                k = j - 1
                pu, pm, pd = 7/6 + (e*e - 3*e) / 2, -1/3 - e*e + 2*e, 1/6 + (e*e - e) / 2
            elif j == -jm:                                # branches up 2, up 1, level
                k = j + 1
                pu, pm, pd = 1/6 + (e*e + e) / 2, -1/3 - e*e - 2*e, 7/6 + (e*e + 3*e) / 2
            M[j + h, k + h2 - 1:k + h2 + 2] += (pd, pm, pu)
        Q = Q @ M; x = np.exp(np.arange(-h2, h2 + 1) * dx)
        S.append(x * F / (Q @ x)); P.append(M)            # shift so that E[S] = F
    return S, P

# ---------- roll-back ----------
def base_project(S, P, D, qty=2, vc=17, fc=6):
    """Value at each node, excluding the cash flow received at that node."""
    V = [None] * len(S); V[-1] = np.zeros(len(S[-1]))
    for i in reversed(range(len(P))):
        V[i] = D * P[i] @ (V[i + 1] + qty * (S[i + 1] - vc) - fc)
    return V

def american(P, D, payoff):
    O = [None] * (len(P) + 1); O[-1] = np.zeros(len(payoff[-1]))
    for i in reversed(range(len(P))):
        O[i] = np.maximum(D * P[i] @ O[i + 1], payoff[i])
    return O

def joint(S, P, D, scale=1.2, cost=2.0, start=0):
    """Abandon + expand, by state. Returns W for 'not expanded'. Exercise from step `start`."""
    WN = WX = np.zeros(len(S[-1])); out = [WN]
    for i in reversed(range(len(P))):
        cf = 2 * (S[i + 1] - 17) - 6
        WX = np.maximum(D * P[i] @ (WX + scale * cf), 0)
        WN = D * P[i] @ (WN + cf)
        if i >= start:
            WN = np.maximum(np.maximum(WN, WX - cost), 0)
        out.append(WN)
    return out[::-1]

# ---------- Longstaff-Schwartz for the abandonment option, annual decisions ----------
def lsm_abandon(n=1_000_000, a=.1, vol=.2, r=.1, fut=(22, 23, 24), seed=1):
    rng = np.random.default_rng(seed); sd = vol * sqrt((1 - exp(-2 * a)) / (2 * a))
    X = [np.zeros(n)]; CF = [None]
    for t, F in enumerate(fut, 1):
        z = rng.standard_normal(n // 2); X.append(X[-1] * exp(-a) + sd * np.r_[z, -z])
        var = vol**2 * (1 - exp(-2 * a * t)) / (2 * a)
        CF.append(2 * F * np.exp(X[-1] - var / 2) - 40)
    val = exp(-r) * CF[3]
    for t in (2, 1):
        cont = np.polyval(np.polyfit(X[t], val, 3), X[t])
        val = exp(-r) * (np.where(cont > 0, val, 0) + CF[t])
    gain = val - sum(exp(-r * t) * CF[t] for t in (1, 2, 3))
    return gain.mean(), gain.std() / sqrt(n)

# ---------- Schwartz-Moon style simulation (illustrative inputs, Section 5.3) ----------
def growth_company(eta0, n=200_000, quarters=100, seed=3, lam=.10):
    rng = np.random.default_rng(seed); k, r = .07, .0125
    R, mu = np.full(n, 356.), np.full(n, .11)
    loss, cash, alive = np.full(n, 559.), np.full(n, 906.), np.ones(n, bool)
    sig, eta, step = .10, eta0, sqrt((1 - exp(-2 * k)) / (2 * k))
    for _ in range(quarters):
        op = .06 * R - 75
        tax = .35 * np.maximum(op - loss, 0); loss = np.maximum(loss - op, 0)
        cash = cash * exp(r) + op - tax; alive &= cash >= 0
        z = rng.standard_normal(n // 2); w = rng.standard_normal(n // 2)
        R = R * np.exp(mu - lam * sig - sig**2 / 2 + sig * np.r_[z, -z])
        mu = .015 + (mu - .015) * exp(-k) + eta * step * np.r_[w, -w]
        sig = .05 + (sig - .05) * exp(-k); eta *= exp(-k)
    pv = alive * exp(-r * quarters) * (cash + 40 * np.maximum(.06 * R - 75, 0))
    return pv.mean() / 1000, np.median(pv) / 1000, 1 - alive.mean()

if __name__ == "__main__":
    def check(name, x, target, tol=.005):
        assert abs(x - target) <= tol, (name, x, target)
        print(f"{name:<36}{x:>14.4f}")

    # Sections 2-4
    check("NPV example", -100 + sum(25 * exp(-.12 * i) for i in range(1, 6)), -11.53)
    p, pr = (exp(.01) - .9) / .2, (exp(.025) - .9) / .2
    check("Call discount rate", 4 * log(pr / (exp(-.01) * p)), .5596, 5e-5)
    check("Put discount rate", 4 * log((1 - pr) / (exp(-.01) * (1 - p))), -.704, 5e-4)
    A = sum(exp(-.05 * i) for i in range(5))
    rent = lambda lam: .1 * A * black(30 * exp((.12 - lam * .2) * 2), 35, .2, 2, exp(-.1))
    check("Ex 36.1 ($m)", rent(.3), 1.3586, 5e-5); check("Break-even lambda", rent(.4417), 1, 1e-3)
    check("Ex 36.2", lam_capm(.3, .05, .2), .075, 1e-12)

    # Section 6: Hull's project
    D = exp(-.1); S, P = commodity_tree(20, [22, 23, 24], .1, .2, 1.0)
    for got, want in zip(S[1:], ([15.25, 21.56, 30.49], [11.10, 15.69, 22.18, 31.37, 44.35],
                                 [11.43, 16.16, 22.85, 32.30, 45.68])):
        assert np.allclose(got, want, atol=.0051)
    V = base_project(S, P, D)
    assert np.allclose(V[1], [-9.65, 10.80, 38.32], atol=.0051)
    assert np.allclose(V[2], [-13.49, -5.31, 5.99, 21.42, 42.24], atol=.0051)
    check("Base NPV", V[0][0] - 15, -.54)
    check("Abandonment option", american(P, D, [-v for v in V])[0][0], 1.94)
    check("Expansion option", american(P, D, [.2 * v - 2 for v in V])[0][0], 1.06)
    Vv = base_project(S, P, D, fc=0)
    check("Expansion, fixed costs constant", american(P, D, [.2 * v - 2 for v in Vv])[0][0], 3.85)
    W = joint(S, P, D)
    check("Both options, project value", W[0][0] - 15, 2.68)
    check("Both, no exercise at time 0", joint(S, P, D, start=1)[0][0] - 15, -.5417 + 3.0005, 1e-3)

    # Section 7
    check("Contraction option", american(P, D, [1 - .25 * v for v in V])[0][0], .73)
    check("Deferral option", american(P, D, [v - 15 for v in V])[0][0], 4.10)
    check("Deferral, then both", american(P, D, [w - 15 for w in W])[0][0], 5.16)
    S4, P4 = commodity_tree(20, [22, 23, 24, 25], .1, .2, 1.0)
    O = np.maximum(D * P4[3] @ (2 * S4[4] - 40) - 4, 0)
    for i in (2, 1, 0): O = D * P4[i] @ O
    check("Extension option", O[0], 5.73)
    m, se = lsm_abandon(); check("Abandonment by LSM", m, 1.389, 4 * se)
    trig, val = perpetual_invest(100, 100, .05, .04, .2)
    check("Investment trigger", trig, 217.54); check("Perpetual option", val, 27.89)
    lo, hi = growth_company(0), growth_company(.03)
    check("Growth company, eta0 = 0 ($bn)", lo[0], 3.51, .02)
    check("Growth company, eta0 = 0.03 ($bn)", hi[0], 9.26, .2)
    assert hi[1] < lo[1] and hi[2] > lo[2]                # worse median, more bankruptcies

    # Section 8
    check("Q36.2", 2 * log(75 / 80) + .5 * .2, -.0291, 5e-5)
    check("Q36.4", lam_capm(.2, .06, .18), .0667, 5e-5)
    check("Q36.5 ($m)", black(24, 25, .2, 3, exp(-.15)), 2.489, 5e-4)
    check("Q36.6", black(30000 * exp(-.235 * 4), 10000, .15, 4, exp(-.24)), 1832, .5)
    S, P = commodity_tree(250, [260, 270], .05, .15, .5); d = exp(-.025)
    rev = d * P[1] @ (400 * S[2])                         # 40,000 bushels, cents to dollars
    check("Q36.7 project", -10000 + d * P[0][0] @ (rev - 90000), 4955, .5)
    check("Q36.7 abandonment option", d * P[0][0] @ np.maximum(90000 - rev, 0), 392, .5)
    print("All checks passed.")
```

---

## 10. Formula Sheet, Pitfalls & Mastery Checklist

### 10.1 Formula Sheet

| Topic | Formula |
|---|---|
| Traditional NPV | $-I+\sum E[CF_i]e^{-kt_i}$, $k$ risk-adjusted |
| Market price of risk (36.1) | $\lambda=(\mu-r)/\sigma$ |
| Risk-neutral growth of a variable | $m-\lambda s$ |
| CAPM estimate (36.2) | $\lambda=\rho(\mu_m-r)/\sigma_m$ |
| Discount rate for a claim proportional to $\theta$ | $r+\lambda s$ |
| Commodity growth, risk-neutral | $r-y+u=m-\lambda s$ |
| Growth from futures | $\ln[F(t_2)/F(t_1)]/(t_2-t_1)$ |
| Commodity process (36.3) | $d\ln S=[\theta(t)-a\ln S]dt+\sigma\,dz$ |
| Tree fitting | $\Delta X=\sigma\sqrt{3\Delta t}$; shift so that $\hat E[S(t)]=F(t)$ |
| Abandon | $\max(K-V,\ \text{hold})$, $K=$ net salvage value |
| Expand by fraction $x$ | $\max(xV-\text{cost},\ \text{hold})$ |
| Contract by fraction $x$ | $\max(\text{savings}-xV,\ \text{hold})$ |
| Defer | $\max(V-I,\ \text{hold})$ |
| Perpetual investment trigger | $V^*=\beta I/(\beta-1)$ |

### 10.2 Common Pitfalls
1. **Adjusting for risk twice.** Use reduced growth *or* a risk-adjusted rate, never both.
2. **Discounting an option at the project's rate.** This overvalues calls and undervalues puts.
3. **Forgetting to multiply $\lambda$ by the volatility.** The adjustment is $\lambda s$, not $\lambda$.
4. **Mishandling a negative $\lambda$.** The growth rate then goes *up* (Question 36.6).
5. **Using a real-world price forecast when futures prices exist.** Futures already include the risk adjustment.
6. **Including the current node's cash flow in the abandonment decision.** It has already been received.
7. **Including sunk costs.** The initial \$15 million is irrelevant to abandoning later.
8. **Adding option values.** Roll back all of the options together.
9. **Investing because the value is positive.** Compare with the value of waiting.
10. **Scaling the project value when fixed costs do not scale.** Track fixed and variable parts separately.
11. **Reading too much into a coarse tree.** Hull's 1.94 falls to 1.39 as the price grid is refined.
12. **Believing volatility always adds value.** It does so only through options, and with the risk-neutral drift held fixed.

### 10.3 Mastery Checklist
Before moving to **Chapter 37 (Derivatives Mishaps and What We Can Learn from Them)**, make sure you can do each of these without notes:

- [ ] Explain why a call and a put on the same asset need such different discount rates.
- [ ] Explain why proxy betas can mislead even for a base project without options.
- [ ] State the two-step valuation rule and derive it from (36.1).
- [ ] Reproduce Example 36.1, including the annuity paid in advance.
- [ ] Derive (36.2) and say why the variable's own volatility is absent.
- [ ] Name three kinds of variable for which $\lambda$ need not be estimated.
- [ ] Describe the Schwartz–Moon model and explain why $\eta(t)$ matters so much.
- [ ] Match each of the five real options with its financial equivalent, underlying and strike.
- [ ] Value the commodity project at $-0.54$ from futures prices alone.
- [ ] Roll back Figures 36.2, 36.3 and 36.4 by hand.
- [ ] Set up the four-state roll-back and explain why expanding at A becomes optimal.
- [ ] Explain why Monte Carlo needs a regression step to handle abandonment.
- [ ] Derive the trigger $V^*=\beta I/(\beta-1)$ and explain what happens as $q\to0$.
- [ ] Solve Question 36.7 from the tree construction to the option value.
