# Chapter 30: Convexity, Timing, and Quanto Adjustments — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 30 (pp. 708–718)

> **Chapter Thesis:** "Set every variable equal to its forward value, then discount" is correct only when the variable is a **martingale under the measure that matches the payoff**. If a payoff uses a nonlinear function of a traded price, is paid at an unnatural time, or is paid in an unnatural currency, the forward value must be adjusted first. All three adjustments are covariances: how the variable moves with the thing that should have been the numeraire.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 30.1 — Convexity Adjustments](#2-section-301--convexity-adjustments)
3. [Section 30.2 — Timing Adjustments](#3-section-302--timing-adjustments)
4. [Section 30.3 — Quantos](#4-section-303--quantos)
5. [One Formula for All Three Adjustments](#5-one-formula-for-all-three-adjustments)
6. [Advanced Quantitative Extensions & Practitioner Topics](#6-advanced-quantitative-extensions--practitioner-topics)
7. [Complete Worked Solutions to All Practice Questions (30.1–30.12)](#7-complete-worked-solutions-to-all-practice-questions-3013012)
8. [Python Toolkit](#8-python-toolkit)
9. [Formula Sheet, Pitfalls & Mastery Checklist](#9-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 The Two-Step Procedure and When It Fails
The popular recipe for a European-style derivative is:
1. Calculate the expected payoff, assuming the expected value of each variable equals its **forward value**.
2. **Discount** at the risk-free rate from the payoff date to today.

It works for FRAs, plain swaps, Black's model, bond options, caps and European swaptions. The reason is equation (28.20), where $E_T$ is the expectation when the numeraire is the zero-coupon bond $P(t,T)$:
$$f_0=P(0,T)\,E_T(f_T)$$
This formula is **always** true for a payoff at $T$. The weak point is step 1: is $E_T(V_T)$ really the forward value of $V$?

| Variable $V$ | Payoff time and currency | Martingale there? | Fix |
|---|---|---|---|
| Traded asset price observed at $T$ | $T$, own currency | Yes | None |
| Simple rate for $[T,T^*]$ | $T^*$, own currency | Yes | None |
| Swap rate | Paid along the whole swap annuity | Yes | None |
| **Bond yield or swap rate** | Once, at $T$ | **No** | Convexity |
| **Any variable observed at $T$** | Later, at $T^*$ | **No** | Timing |
| **Any variable in currency $Y$** | In currency $X$ | **No** | Quanto |

### 1.2 Decision Tree

```
              Payoff depends on V. What is V's natural payment?
                                   |
       +---------------------------+---------------------------+
       |                           |                           |
  Is V a yield or swap        Is it paid later than       Is it paid in a currency
  rate paid as a single       the date on which V is      other than the one in
  amount?                     observed?                   which V is measured?
       |                           |                           |
   CONVEXITY                    TIMING                      QUANTO
   eq. (30.1)                   eq. (30.3)                  eq. (30.5)
       |                           |                           |
       +------------- apply every one that is "yes" -----------+
                                   |
              Discount at P(0, payment date) in the PAYMENT currency
```
**Exception to the timing branch:** a simple interest rate for the period $[T,T^*]$ is *naturally* paid at $T^*$, so a payment at $T^*$ needs no adjustment.

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $B_T=G(y_T)$ | Bond price at time $T$ as a function of its yield |
| $B_F,\ y_F$ | Forward bond price and forward bond yield, with $B_F=G(y_F)$ |
| $\sigma_y$ | Volatility of the forward yield (or forward swap rate) |
| $P(t,T)$ | Price at $t$ of a zero-coupon bond paying 1 at $T$ |
| $E_T,\ E_{T^*}$ | Expectations with numeraires $P(t,T)$ and $P(t,T^*)$ |
| $W$ | **Numeraire ratio**: new numeraire divided by old numeraire |
| $R_F,\ m$ | Forward rate between $T$ and $T^*$, and its compounding frequency |
| $\sigma_V,\sigma_W,\sigma_R$ | Volatilities of $V$, $W$ and $R_F$ |
| $\rho_{VW},\ \rho_{VR}$ | Correlations; $\rho_{VR}=-\rho_{VW}$ in the timing case |
| $X,\ Y$ | Payment currency, and currency in which $V$ is measured |
| $S$ | Spot exchange rate, in **units of $Y$ per unit of $X$** (in Section 30.3) |

### 1.4 The One Tool Behind the Chapter: Equation (28.35)
Changing from numeraire $g$ to numeraire $h$ raises the growth rate of $V$ by
$$\boxed{\alpha_V=\rho_{VW}\,\sigma_V\,\sigma_W,\qquad W=\frac hg}$$

**Why.** Under numeraire $g$, the market price of risk equals the volatility of $g$. Moving to $h$ changes it from $\sigma_g$ to $\sigma_h$, so the drift of $V$ changes by $\sigma_V(\sigma_h-\sigma_g)$. By Itô, $\sigma_h-\sigma_g$ is the volatility of $h/g=W$. With several factors, the dot product becomes $\rho_{VW}\sigma_V\sigma_W$.

**Intuition.** The measure for numeraire $h$ gives more weight to states where $h$ is high relative to $g$. If $V$ is also high in those states, its expected value rises.

### 1.5 Concordance

| Hull reference | Content | In this guide |
|---|---|---|
| Figure 30.1, eq. (30.1), Appendix | Convexity adjustment for a yield | [2.1](#21-forward-yield-versus-expected-yield-figure-301)–[2.3](#23-proof-hulls-appendix) |
| Example 30.1 | 3-year swap rate paid once in 3 years | [2.4](#24-example-301-a-swap-rate-paid-once) |
| Eqs. (30.2), (30.3), Example 30.2 | Timing adjustment | [3](#3-section-302--timing-adjustments) |
| Eqs. (30.4)–(30.6), Example 30.3 | Quanto adjustment, forward measures | [4.2](#42-the-quanto-adjustment)–[4.3](#43-example-303-a-dollar-settled-nikkei-forward) |
| Eq. (30.7), Example 30.4 | Quanto adjustment, traditional risk-neutral measures | [4.4](#44-using-traditional-risk-neutral-measures)–[4.5](#45-example-304-an-american-quanto-option) |
| Business Snapshot 30.1 | Siegel's paradox | [4.6](#46-business-snapshot-301--siegels-paradox) |

> **Precision note.** Every number was recomputed at full precision in Python, then rounded. Sections marked *(beyond Hull)* are additions to the textbook.

---

## 2. Section 30.1 — Convexity Adjustments

### 2.1 Forward Yield versus Expected Yield (Figure 30.1)
A forward contract on a traded asset has zero value at the forward price, so $E_T(B_T)=B_F$. A **forward bond yield** is defined differently: it is simply the yield *implied by* the forward bond price, $B_F=G(y_F)$. No contract makes $y_F$ an expected value.

Because $G$ is nonlinear, $E_T(B_T)=G(y_F)$ does **not** give $E_T(y_T)=y_F$.

```
 Bond price
   |
 B3|*                     Prices equally spaced and equally likely
   |  *
 B2|- - -*                y2 = forward yield (it matches B2 = E[B])
   |     |   *
 B1|- - -|- - - - *       Yields NOT equally spaced:
   |     |        |   *       y1 - y2  >  y2 - y3
   +--y3-y2-------y1------> Yield
                          so the average yield is greater than y2
```

**Numerical version.** Take a 3-year 6% annual-pay bond. Let the price at $T$ be 110, 100 or 90 with equal probability:

| Price | 110 | 100 | 90 | Average |
|---|---:|---:|---:|---:|
| Yield | 2.50% | 6.00% | 10.02% | **6.17%** |

The average price, 100, implies a yield of 6.00%. The average yield is 17 bp higher.

> **Jensen's inequality in one line:** price is a convex, decreasing function of yield, so yield is a convex function of price, and $E[y(B)]>y(E[B])$.

### 2.2 The Formula
$$\boxed{E_T(y_T)=y_F-\frac12\,y_F^2\,\sigma_y^2\,T\,\frac{G''(y_F)}{G'(y_F)}}\tag{30.1}$$
The second term is the **convexity adjustment**. It is *positive*, because $G'<0$ and $G''>0$.

| Driver | Effect | Reason |
|---|---|---|
| Rate level $y_F$ | Quadratic | $y_F\sigma_y$ is the absolute volatility |
| Volatility $\sigma_y$ | Quadratic | Variance drives Jensen's gap |
| Time to observation $T$ | Linear | Variance accumulates with time |
| Underlying bond life | Increasing | $-G''/G'$ grows with maturity |

The last ratio, for 6% annual-pay par bonds at $y=6\%$:

| Bond life (years) | 1 | 2 | 3 | 5 | 10 | 30 |
|---|---:|---:|---:|---:|---:|---:|
| $-G''/G'$ | 1.89 | 2.80 | 3.70 | 5.44 | 9.48 | 21.40 |

**To value the derivative:** replace $y_F$ by the adjusted yield in step 1, then discount with $P(0,T)$ as usual.

### 2.3 Proof (Hull's Appendix)
**Step 1.** Expand $G(y_T)$ to second order around $y_F$:
$$B_T\approx G(y_F)+(y_T-y_F)G'(y_F)+\tfrac12(y_T-y_F)^2G''(y_F)$$
**Step 2.** Take expectations under the $P(t,T)$ numeraire:
$$E_T(B_T)\approx G(y_F)+E_T(y_T-y_F)\,G'(y_F)+\tfrac12E_T\left[(y_T-y_F)^2\right]G''(y_F)$$
**Step 3.** In this world $E_T(B_T)=B_F=G(y_F)$, so the first terms cancel:
$$E_T(y_T-y_F)\,G'(y_F)+\tfrac12E_T\left[(y_T-y_F)^2\right]G''(y_F)=0$$
**Step 4.** Use $E_T[(y_T-y_F)^2]\approx\sigma_y^2y_F^2T$ and solve for $E_T(y_T)$. This is (30.1). $\blacksquare$

**Two approximations** are used: the Taylor series stops at second order, and the variance is measured around $y_F$ at leading order in $\sigma_y^2T$. Section [2.5](#25-how-accurate-is-equation-301-beyond-hull) measures the resulting error. Question 30.6 gives an alternative proof with Itô's lemma.

### 2.4 Example 30.1: a Swap Rate Paid Once
**Swap rates.** Equation (30.1) also handles swap rates, using one more approximation: *the $N$-year swap rate at $T$ equals the yield at $T$ on an $N$-year bond whose coupon is today's forward swap rate.*

**Instrument.** In 3 years it pays $\$100\times$ (the 3-year swap rate at that time). Annual payments; swap rate 6% for all maturities; forward swap rate volatility 22%; 3-year zero rate 5% (annual compounding).

**Step 1: the function $G$ and its derivatives.**
$$G(y)=\frac{0.06}{1+y}+\frac{0.06}{(1+y)^2}+\frac{1.06}{(1+y)^3}$$
$$G'(y)=-\frac{0.06}{(1+y)^2}-\frac{0.12}{(1+y)^3}-\frac{3.18}{(1+y)^4},\qquad G''(y)=\frac{0.12}{(1+y)^3}+\frac{0.36}{(1+y)^4}+\frac{12.72}{(1+y)^5}$$
At $y_F=0.06$: $G'=-2.6730$ and $G''=9.8910$.

**Step 2: adjust the rate.**
$$E_T(y_T)=0.06+\frac12\times0.06^2\times0.22^2\times3\times\frac{9.8910}{2.6730}=\mathbf{0.06097}$$

**Step 3: discount.**
$$\frac{100\times0.06097}{1.05^3}=\mathbf{\$5.27}\qquad\text{(unadjusted: }\$5.18)$$
The adjustment is $9.7$ bp in the rate and about $1.6\%$ of the value.

> **Why does a plain swap need no adjustment?** There the swap rate is paid at *every* date of the swap, which is its natural payoff. Here it is paid once, as a single lump at $T$. That structure is called a **constant maturity swap (CMS)** payment.

### 2.5 How Accurate Is Equation (30.1)? *(beyond Hull)*
Assume the yield is exactly lognormal and find numerically the mean that makes $E_T[G(y_T)]=G(y_F)$. Adjustments in basis points, 6% par bonds:

| $\sigma_y$ | $T$ | Bond life | Eq. (30.1) | Lognormal solution |
|---:|---:|---:|---:|---:|
| 22% | 3 | 3 | 9.7 | 10.3 |
| 22% | 3 | 10 | 24.8 | 26.3 |
| 22% | 10 | 10 | 82.6 | 99.3 |
| 22% | 20 | 30 | 372.9 | 501.8 |
| 40% | 10 | 10 | 272.9 | 460.4 |

The formula is good when $\sigma_y^2T$ is small and **understates** the adjustment when it is large. As a rough guide, be careful once $\sigma_y^2T$ exceeds about $0.3$.

---

## 3. Section 30.2 — Timing Adjustments

### 3.1 The Situation
$V$ is **observed at $T$** but the payoff it determines is **made at $T^*>T$**.

```
   0 ------------------------ T ------------------------ T*
 today                   V observed                payoff made
                         E_T(V_T)                  need E_T*(V_T)
```
The payoff date is $T^*$, so we must use the numeraire $P(t,T^*)$. We know $E_T(V_T)$ (for an asset, its forward price). We need $E_{T^*}(V_T)$.

### 3.2 Derivation
**Step 1: numeraire ratio.** $W=P(t,T^*)/P(t,T)$, the forward price of a zero-coupon bond lasting from $T$ to $T^*$. From (28.35):
$$\alpha_V=\rho_{VW}\sigma_V\sigma_W\tag{30.2}$$
**Step 2: write $W$ in terms of a forward rate.**
$$W=\frac{1}{(1+R_F/m)^{m(T^*-T)}}$$
**Step 3: Itô's lemma for the volatility of $W$.**
$$\sigma_WW=\sigma_RR_F\frac{\partial W}{\partial R_F}=-\frac{\sigma_RR_F(T^*-T)}{(1+R_F/m)^{m(T^*-T)+1}}\quad\Longrightarrow\quad\sigma_W=-\frac{\sigma_RR_F(T^*-T)}{1+R_F/m}$$
**Step 4: substitute.**
$$\alpha_V=-\frac{\rho_{VR}\,\sigma_V\sigma_RR_F(T^*-T)}{1+R_F/m}$$
**Step 5: freeze $R_F$, the volatilities and the correlation at today's values** and let the drift act for time $T$:
$$\boxed{E_{T^*}(V_T)=E_T(V_T)\exp\left[-\frac{\rho_{VR}\,\sigma_V\sigma_RR_F(T^*-T)}{1+R_F/m}\,T\right]}\tag{30.3}$$

**Handling the sign (Hull's footnote 1).** $R_F$ and $W$ move in opposite directions. Either treat $\sigma_W$ as negative with $\rho_{VW}=\rho_{VR}$, or treat $\sigma_W$ as positive with $\rho_{VW}=-\rho_{VR}$. Do one or the other, not both.

**Notice the two different times.** The exponent uses $T^*-T$ (the length of the delay) *and* $T$ (how long the drift acts). The drift stops at $T$, because $V$ is fixed then. With continuous compounding, $m\to\infty$ and the denominator becomes 1.

### 3.3 Example 30.2: an Index Observed in 5 Years, Paid in 6

| Input | Value |
|---|---:|
| Forward index value for year 5, $E_T(V_T)$ | 1,200 |
| Index volatility $\sigma_V$ | 20% |
| Volatility of the year 5–6 forward rate $\sigma_R$ | 18% |
| Correlation $\rho_{VR}$ | $-0.4$ |
| Zero curve (annual compounding, $m=1$) | flat 8% |

$$E_{T^*}(V_T)=1{,}200\exp\left[-\frac{-0.4\times0.20\times0.18\times0.08\times1}{1.08}\times5\right]=1{,}200\times1.00535=\mathbf{1{,}206.42}$$
$$P(0,6)=\frac1{1.08^6}=0.6302\quad\Longrightarrow\quad f_0=1{,}206.42\times0.6302=\mathbf{760.25}$$
Without the adjustment the value would be $756.20$.

### 3.4 Interpretation: Reinvestment
A payment of $V_T$ at $T^*$ is the same as a payment of $V_T\,P(T,T^*)$ at $T$. The delay costs you interest.

- **$\rho_{VR}<0$:** when $V$ is high, rates tend to be low, so the delay costs *least* exactly when the payoff is largest. Value goes **up**.
- **$\rho_{VR}>0$:** the delay costs most when the payoff is largest. Value goes **down**.

Example 30.2 with other correlations:

| $\rho_{VR}$ | $-1$ | $-0.4$ | 0 | $+0.4$ | $+1$ |
|---|---:|---:|---:|---:|---:|
| $E_{T^*}(V_T)$ | 1,216.11 | 1,206.42 | 1,200.00 | 1,193.62 | 1,184.11 |
| Value | 766.35 | 760.25 | 756.20 | 752.18 | 746.19 |

---

## 4. Section 30.3 — Quantos

### 4.1 What a Quanto Is
A **quanto** (cross-currency derivative) depends on a variable measured in one currency but pays in another. The *number* is carried over with no exchange rate applied. The CME Nikkei 225 futures contract settled in dollars is the classic case: the index is in yen, and each index point is worth a fixed number of dollars.

Three contracts that sound similar are different:

| Contract | Dollar payoff | FX exposure |
|---|---|---|
| Buy the Nikkei directly | $S_T/Q_T$ ($Q$ = yen per dollar) | Full |
| Composite ("compo") option | $\max(S_T/Q_T-K_\$,0)$ | In the underlying |
| **Quanto** | $S_T$ dollars, or $\max(S_T-K,0)$ dollars | None in the payoff, but the *hedge* has it |

### 4.2 The Quanto Adjustment
$V$ is measured in currency $Y$. The payoff is at $T$ in currency $X$.

**Known:** $E_Y(V_T)$, with numeraire $P_Y(t,T)$. **Needed:** $E_X(V_T)$, with numeraire $P_X(t,T)$.

**Numeraire ratio.** Both numeraires must be in the same currency, so $P_X$ is converted to $Y$ using $S$ (units of $Y$ per unit of $X$):
$$W(t)=\frac{P_X(t,T)\,S(t)}{P_Y(t,T)}$$
This is the **forward exchange rate** for maturity $T$, in units of $Y$ per unit of $X$. Then:
$$\alpha_V=\rho_{VW}\sigma_V\sigma_W\tag{30.4}$$
$$\boxed{E_X(V_T)=E_Y(V_T)\,e^{\rho_{VW}\sigma_V\sigma_WT}}\tag{30.5}$$
$$E_X(V_T)\approx E_Y(V_T)\,(1+\rho_{VW}\sigma_V\sigma_WT)\tag{30.6}$$

> **The sign trap.** $W$ must be quoted as **measurement currency per unit of payment currency** ($Y$ per $X$). If your data give the correlation with the inverse quote ($X$ per $Y$), change the sign of $\rho$. The volatility is unchanged.

**Intuition.** Suppose $V$ is high when $Y$ is weak ($W$ high, $\rho>0$). Owning the foreign asset directly, you would lose on the currency whenever you gain on $V$. The quanto removes that loss, so its forward value is **higher**.

### 4.3 Example 30.3: a Dollar-Settled Nikkei Forward

| Input | Value |
|---|---:|
| Nikkei | 15,000 |
| Dollar rate; yen rate; dividend yield (1 year) | 5%; 2%; 1% |
| $\sigma_V$; $\sigma_W$ (yen per dollar); $\rho$ | 20%; 12%; 0.3 |

**Step 1, yen forward price:** $\;E_Y(V_T)=15{,}000e^{(0.02-0.01)\times1}=\mathbf{15{,}150.75}$

**Step 2, quanto adjustment:** $\;E_X(V_T)=15{,}150.75\,e^{0.3\times0.2\times0.12\times1}=\mathbf{15{,}260.23}$

This is the forward price for a contract settled in dollars, and approximately the futures price. **The dollar interest rate does not enter the forward price.** It matters only when a payoff is discounted.

### 4.4 Using Traditional Risk-Neutral Measures
Forward measures are convenient when payoffs occur at one time only. For American options or several payment dates, it is often better to use the money market account as numeraire.

Moving from the currency-$Y$ to the currency-$X$ money market account, the numeraire ratio is $g_XS/g_Y$. The accounts $g_X$ and $g_Y$ have stochastic drift but **zero volatility**, so the ratio's volatility is just $\sigma_S$. The expected growth rate of $V$ rises by
$$\boxed{\rho\,\sigma_V\,\sigma_S}\tag{30.7}$$
where $\rho$ is the correlation between $V$ and $S$ ($Y$ per $X$). The market price of risk changes from zero to $\rho\sigma_S$.

| | Forward measures, (30.5) | Money market measures, (30.7) |
|---|---|---|
| FX volatility used | **Forward** exchange rate for $T$ | **Spot** exchange rate |
| Best for | Single payoff date | American features, many dates, trees |
| When they agree | Deterministic interest rates | Deterministic interest rates |

**Synthetic dividend yield.** For an asset with yield $q$ in currency $Y$, the growth rate in the $X$ world is $r_Y-q+\rho\sigma_V\sigma_S$. A standard option pricer that discounts at $r_X$ needs a yield $q^*$ with $r_X-q^*$ equal to that growth rate:
$$\boxed{q^*=r_X-r_Y+q-\rho\,\sigma_V\sigma_S}$$

### 4.5 Example 30.4: an American Quanto Option
A 2-year American option pays $S-K$ in **pounds**, where $S$ is the S&P 500. $S_0=K=1{,}200$; $r_£=5\%$; $r_\$=3\%$; $q=1.5\%$; $\sigma_V=25\%$; exchange rate volatility $12\%$; correlation between the dollar/sterling rate and the index $0.2$.

Here $Y$ = dollars, $X$ = pounds, and the rate is quoted as dollars per pound. ✓

| Step | Calculation | Result |
|---|---|---:|
| Growth rate, dollar world | $3\%-1.5\%$ | 1.5% |
| Quanto adjustment | $0.2\times0.25\times0.12$ | 0.6% |
| Growth rate, sterling world | $1.5\%+0.6\%$ | 2.1% |
| Synthetic dividend yield | $5\%-2.1\%$ | 2.9% |
| Value, 100-step binomial tree | $r=5\%,\ q^*=2.9\%$ | **£179.83** |

*Checks:* a 3,000-step tree gives £180.21, and the European value is £180.00. Early exercise is therefore worth only about £0.21.

### 4.6 Business Snapshot 30.1 — Siegel's Paradox
Let $S$ be units of $Y$ per unit of $X$, with constant interest rates. In the $Y$ risk-neutral world:
$$dS=(r_Y-r_X)S\,dt+\sigma_SS\,dz$$
Itô's lemma applied to $1/S$ gives:
$$d(1/S)=(r_X-r_Y+\sigma_S^2)(1/S)\,dt-\sigma_S(1/S)\,dz$$
**The paradox:** by symmetry, $1/S$ should grow at $r_X-r_Y$. Where does $\sigma_S^2$ come from?

**The resolution:** *both* processes above use currency $Y$'s money market account as numeraire. The symmetrical view of $1/S$ uses currency $X$'s. Apply (30.7) with $V=1/S$, so that $\rho=-1$ and $\sigma_V=\sigma_S$. The growth rate changes by $-\sigma_S^2$, which removes the extra term:
$$d(1/S)=(r_X-r_Y)(1/S)\,dt-\sigma_S(1/S)\,dz$$
**Lesson:** a drift has no meaning until you name the numeraire.

> **Formal measure-change resolution** *(beyond Hull)*. Read $Y$ as domestic and $X$ as foreign, and let $F_0=S_0e^{(r_Y-r_X)T}$. The two money market accounts, both expressed in $Y$, are $e^{r_Yt}$ and $S_te^{r_Xt}$. The Radon–Nikodym derivative is the ratio of the normalized numeraires:
> $$\boxed{\frac{dQ^X}{dQ^Y}=\frac{S_Te^{r_XT}}{S_0e^{r_YT}}=\frac{S_T}{F_0}=e^{\sigma_Sz_T-\frac12\sigma_S^2T}}$$
> **Domestic side.** $S_te^{r_Xt}/e^{r_Yt}$ is a $Q^Y$-martingale, so $E^{Q^Y}[S_T]=F_0$. The derivative above therefore has mean 1, as it must.
>
> **Foreign side.** The $S_T$ in the derivative cancels the $1/S_T$, whatever the distribution of $S_T$:
> $$E^{Q^X}\left[\frac1{S_T}\right]=E^{Q^Y}\left[\frac1{S_T}\cdot\frac{S_T}{F_0}\right]=\frac1{F_0}$$
> **Lognormal view.** By Girsanov, $z^X_t=z_t-\sigma_St$ is a Brownian motion under $Q^X$. Only the mean of $\ln S_T$ moves, by $\sigma_S^2T$:
>
> | Measure | $\ln S_T$ | $E[S_T]$ | $E[1/S_T]=e^{-\text{mean}+\frac12\text{variance}}$ |
> |---|---|---:|---:|
> | $Q^Y$ | $N\left(\ln F_0-\frac12\sigma_S^2T,\ \sigma_S^2T\right)$ | $F_0$ | $\frac1{F_0}e^{\sigma_S^2T}$ |
> | $Q^X$ | $N\left(\ln F_0+\frac12\sigma_S^2T,\ \sigma_S^2T\right)$ | $F_0e^{\sigma_S^2T}$ | $\frac1{F_0}$ |
>
> Jensen's factor $e^{\sigma_S^2T}$ has not vanished: it sits on $1/S_T$ under $Q^Y$ and on $S_T$ under $Q^X$. Each currency's forward is unbiased only in its own measure.

---

## 5. One Formula for All Three Adjustments

### 5.1 The General Rule
Let $M$ be the natural numeraire of $V$ (the one that makes $V$ a martingale) and let $N$ be the numeraire of the actual payment. Then exactly:
$$\boxed{E_N(V_T)=V_0+\operatorname{Cov}_M\left(V_T,\ \frac{N_T/M_T}{N_0/M_0}\right)}$$

**Proof.** Changing measure gives $E_N(V_T)=E_M\left[V_T\dfrac{N_T/M_T}{N_0/M_0}\right]$. The ratio has mean 1 under $M$ because $N/M$ is a martingale there, and $E_M(V_T)=V_0$. The definition of covariance finishes the proof. $\blacksquare$

| Adjustment | Natural numeraire $M$ | Payment numeraire $N$ | What $V$ must covary with |
|---|---|---|---|
| Convexity (swap rate) | Annuity $A(t)$ | $P(t,T)$ | $1/A$: rates up, annuity down, so **positive** |
| Timing | $P(t,T)$ | $P(t,T^*)$ | Forward bond price $P(T,T^*)$ |
| Quanto | $P_Y(t,T)$ | $P_X(t,T)S(t)$ | Forward exchange rate, $Y$ per $X$ |

**The same rule as a drift.** Let $W=N/M$ (payment over natural). Under $M$, both $V$ and $W$ are martingales, and $\left.\dfrac{dQ^N}{dQ^M}\right|_t=\dfrac{W_t}{W_0}$. Girsanov's theorem then gives the instantaneous form, which is (28.35):
$$\boxed{\Delta_{\text{drift}}(V)\,dt=\operatorname{Cov}\left(\frac{dV}V,\ \frac{d(N/M)}{N/M}\right)=\rho_{VW}\sigma_V\sigma_W\,dt}$$
With constant coefficients, $E_N(V_T)=V_0e^{\rho_{VW}\sigma_V\sigma_WT}$ and $\operatorname{Cov}_M(V_T,W_T/W_0)=V_0\left(e^{\rho_{VW}\sigma_V\sigma_WT}-1\right)$, so the two boxes agree exactly.

| Equation | $W=N/M$ | Volatility of $W$ | $\Delta_{\text{drift}}(V)$ | Sign |
|---|---|---|---|---|
| (30.1), swap rate $y$ | $P(t,T)/A(t)$ | $-\dfrac{A'}Ay_F\sigma_y$, moves with $y$ | $y_F\sigma_y^2\left(-\dfrac{A'}A\right)=-\dfrac12y_F\sigma_y^2\dfrac{G''}{G'}$ | Always $+$, since $A'<0$ |
| (30.3) | $P(t,T^*)/P(t,T)$ | $-\dfrac{\sigma_RR_F(T^*-T)}{1+R_F/m}$, moves against $R_F$ | $-\dfrac{\rho_{VR}\sigma_V\sigma_RR_F(T^*-T)}{1+R_F/m}$ | $-$ if $\rho_{VR}>0$ |
| (30.5) | $P_X(t,T)S(t)/P_Y(t,T)$ | $\sigma_W$ | $+\rho_{VW}\sigma_V\sigma_W$ | Sign of $\rho_{VW}$ ($Y$ per $X$) |

The first two rows freeze coefficients at today's values; multiplying the (30.1) drift by $y_FT$ gives its adjustment (Section [6.1](#61-hulls-formula-is-the-cms-annuity-adjustment-in-disguise) proves $-\frac12G''/G'=-A'/A$).

> **Ratio direction.** The ratio must be payment over natural. With the inverse, $M/N$ (natural over payment), the covariance changes sign: $\Delta_{\text{drift}}(V)\,dt=-\operatorname{Cov}\left(\dfrac{dV}V,\dfrac{d(M/N)}{M/N}\right)$.

### 5.2 Combining Them
A foreign swap rate observed at $T$, paid once at $T^*$ in another currency, needs all three. To leading order the adjustments multiply:
$$E(V)\approx\Big(y_F+\text{convexity}\Big)\times\exp\left[-\frac{\rho_{VR}\sigma_V\sigma_RR_F(T^*-T)T}{1+R_F/m}\right]\times\exp\left[\rho_{VW}\sigma_V\sigma_WT\right]$$
Then discount with $P_X(0,T^*)$. Question 30.5 combines convexity with timing, and Question 30.12 combines convexity with a quanto.

---

## 6. Advanced Quantitative Extensions & Practitioner Topics

*Everything in this section goes beyond Hull's chapter.*

### 6.1 Hull's Formula Is the CMS Annuity Adjustment in Disguise
Let $A(y)=\sum_{i=1}^n(1+y)^{-i}$ be the annuity valued at yield $y$, and take a bond with coupon $c$. Since a bond with coupon $y$ is worth par:
$$G(y)=1+(c-y)A(y)$$
Differentiate twice and set $y=c=y_F$:
$$G'(y_F)=-A(y_F),\qquad G''(y_F)=-2A'(y_F)\quad\Longrightarrow\quad\boxed{-\frac12\frac{G''(y_F)}{G'(y_F)}=-\frac{A'(y_F)}{A(y_F)}}$$
So for a swap rate, (30.1) is *identical* to
$$E_T(y_T)=y_F+y_F^2\sigma_y^2T\left(-\frac{A'(y_F)}{A(y_F)}\right)$$
which is the covariance rule of Section 5.1, linearized: the variance of the rate times the sensitivity of $\ln(1/A)$. **The CMS convexity adjustment is the modified duration of the annuity times the variance of the rate.** Check with Example 30.1: $G'=-2.6730=-A(6\%)$ ✓ and $-A'/A=1.8502=\frac12\times3.7003$ ✓.

### 6.2 CMS Pricing by Swaption Replication
In practice the adjustment is not computed from one volatility. A single payment $S_T$ at time $T$ is rewritten under the annuity measure:
$$E_T(S_T)=\frac{E_A\left[S_T/A(S_T)\right]}{E_A\left[1/A(S_T)\right]}$$
This uses the approximation that the annuity depends on the swap rate alone, $A(S)=\sum(1+S)^{-i}$. Any twice-differentiable $h$ can be replicated with swaptions (Carr–Madan):
$$E_A[h(S_T)]=h(F)+\int_0^Fh''(K)\,\text{Rec}(K)\,dK+\int_F^\infty h''(K)\,\text{Pay}(K)\,dK$$
where $\text{Rec}$ and $\text{Pay}$ are swaption prices divided by today's annuity. **The CMS rate therefore depends on the whole swaption smile**, not just the at-the-money volatility.

**The bridge: the linear swap-rate model.** Hagan (2003, "Convexity Conundrums") writes the numeraire ratio as a function of the swap rate and expands it to first order. Making it exactly linear gives the linear swap-rate model. For payment at $T_p\ge T$:
$$\boxed{\frac{P(t,T_p)}{A(t)}\approx a+b\,S_t}\qquad a+bS_0=\frac{P(0,T_p)}{A(0)}$$
where $S_0=F$ is the forward swap rate. (The reciprocal $A/P$ is then linear only to first order, with slope of the *opposite* sign, so $P/A$ is the ratio to model.) Since $S_t$ is a martingale under the annuity measure:
$$\text{CMS}=E_{T_p}(S_T)=\frac{E_A[S_T(a+bS_T)]}{a+bS_0}=S_0+\frac{b}{a+bS_0}\operatorname{Var}_A(S_T)$$
Apply Carr–Madan to $h(S)=(S-S_0)^2$, for which $h''=2$:
$$\boxed{\text{CMS}=S_0+\underbrace{\frac{2b}{a+bS_0}\left[\int_0^{S_0}\text{Rec}(K)\,dK+\int_{S_0}^\infty\text{Pay}(K)\,dK\right]}_{\text{convexity: an equally weighted swaption strip}}}$$

**Three levels of approximation**, for $T_p=T$ with $b$ set to the slope of $1/A(S)$ at $S_0$, so that $b/(a+bS_0)=-A'/A$:

| Level | $P/A$ as a function of $S$ | $\operatorname{Var}_A(S_T)$ | 10y/10y, flat 22% | 10y/10y, smile |
|---|---|---|---:|---:|
| Hull (30.1) | Slope at the single point $S_0$ | $S_0^2\sigma_y^2T$, one volatility | 82.6 bp | 82.6 bp |
| Linear swap-rate model | Linear, $a+bS$ | Swaption strip, equal weights | 106.2 bp | 147.7 bp |
| Full replication | $1/A(S)$, curved | Swaption strip, weights $h''(K)$ | 116.9 bp | 174.5 bp |

The first step up adds the exact variance and the smile. The second adds the curvature of $1/A(S)$, which puts extra weight on high strikes.

**Experiment.** $F=6\%$ and at-the-money volatility 22% in every column. The smile comes from an equal mixture of two lognormals, which is arbitrage-free by construction. At $T=3$ it gives implied volatilities of 25.6% at $K=3\%$ and 25.6% at $K=12\%$. Adjustments in basis points:

| Observed in / swap life | Hull (30.1) | Replication, flat 22% | Replication, with smile |
|---|---:|---:|---:|
| 3y / 3y | 9.7 | 10.5 | 12.6 |
| 3y / 10y | 24.8 | 27.4 | 33.4 |
| 10y / 10y | 82.6 | 116.9 | 174.5 |

**The wings matter.** For the 10y/10y case, the share of the adjustment captured when payer strikes stop at a cut-off:

| Highest strike used | 10% | 15% | 20% | 30% |
|---|---:|---:|---:|---:|
| Flat 22% | 58% | 79% | 89% | 96% |
| With smile | 40% | 57% | 68% | 81% |

A large part of the value sits at strikes where few swaptions trade. That is why the way a desk extrapolates its smile is a real source of CMS model risk, and why CMS quotes are used in turn to calibrate the high-strike wing.

### 6.3 In-Arrears Payments: an Exact Result
A simple rate $R$ for $[T,T+\tau]$ is naturally paid at $T+\tau$. Suppose it is paid at $T$ instead. Receiving $R$ at $T$ is the same as receiving $R(1+\tau R)$ at $T+\tau$, so with $R$ lognormal with mean $F$ in the $P(t,T+\tau)$ world:
$$\boxed{E_T(R)=\frac{F\left(1+\tau Fe^{\sigma^2T}\right)}{1+\tau F}}$$
With $L_0=F$ and $R=L(T,T+\tau)$, separating the forward from the adjustment gives the same result as
$$\boxed{E_T[L(T,T+\tau)]=L_0+\frac{\tau L_0^2\left(e^{\sigma^2T}-1\right)}{1+\tau L_0}}$$
The numerator is $\tau\operatorname{Var}_{T+\tau}(L)$, because $L_0^2(e^{\sigma^2T}-1)$ is the lognormal variance. Replicating that variance with options (Carr–Madan again) gives the caplet/floorlet decomposition, which holds for *any* smile:
$$E_T[L(T,T+\tau)]=L_0+\frac{2\tau}{1+\tau L_0}\left[\int_0^{L_0}\text{Flt}(K)\,dK+\int_{L_0}^\infty\text{Cpl}(K)\,dK\right]$$
where $\text{Flt}(K)=E_{T+\tau}[(K-L)^+]$ and $\text{Cpl}(K)=E_{T+\tau}[(L-K)^+]$ are undiscounted prices per unit of accrual. Unlike the CMS strip, this is exact, because $P(T,T)/P(T,T+\tau)=1+\tau L$ really is linear in the rate.

Expanding, $E_T(R)\approx F+\dfrac{\tau F^2\sigma^2T}{1+\tau F}$. Equation (30.1) with $G(y)=1/(1+\tau y)$ gives exactly this first-order term, and so does the timing formula with $\rho=1$ and the payment moved *earlier*. **Convexity and timing are two descriptions of the same effect here, so apply only one of them.**

Annual rate, $F=5\%$, $\sigma=20\%$, $\tau=1$:

| $T$ (years) | 1 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|
| First-order adjustment (bp) | 0.95 | 4.76 | 9.52 | 19.05 |
| Exact adjustment (bp) | 0.97 | 5.27 | 11.71 | 29.18 |

> **Terminology warning.** "In arrears" has two meanings. A *LIBOR-in-arrears* swap pays a term rate as soon as it is observed, which needs an adjustment. *SOFR compounded in arrears* is compounded over the accrual period and paid at its end, which is the natural payment and needs none.

### 6.4 The Link to the Futures Convexity Adjustment
Futures prices are martingales under the money market numeraire. Forward rates are martingales under a bond numeraire. Changing between them is the same calculation again. In the Ho–Lee model with absolute volatility $\sigma$, the continuously compounded forward rate for $[T_1,T_2]$ has the following drift in the traditional risk-neutral world:
$$\frac{\sigma^2\left[(T_2-t)^2-(T_1-t)^2\right]}{2(T_2-T_1)}=\frac{\sigma^2(T_1+T_2-2t)}2$$
Integrating from 0 to $T_1$:
$$\text{Futures rate}-\text{Forward rate}=\frac{\sigma^2}2\left[T_1(T_1+T_2)-T_1^2\right]=\boxed{\tfrac12\sigma^2T_1T_2}$$
This is the adjustment used in Chapter 6. For $\sigma=1.2\%$ and a 3-month rate:

| $T_1$ (years) | 1 | 2 | 5 | 10 |
|---|---:|---:|---:|---:|
| Adjustment (bp) | 0.90 | 3.24 | 18.90 | 73.80 |

### 6.5 The Four Foreign Equity Options
Let $E$ be the exchange rate in **domestic per foreign** currency, the inverse of Hull's quote. Let $\rho_E$ be its correlation with the foreign stock $S$, so $\rho_E=-\rho$. Let $r$ and $r_f$ be the domestic and foreign rates. In every case $d_2=d_1$ minus the total volatility.

| Type | Domestic payoff | Value |
|---|---|---|
| **I.** Foreign strike, converted at spot | $E_T\max(S_T-K_f,0)$ | $E_0\times$ ordinary foreign call |
| **II.** Domestic strike (compo) | $\max(E_TS_T-K_d,0)$ | Black with forward $E_0S_0e^{(r-q)T}$ and $\sigma^2=\sigma_S^2+\sigma_E^2+2\rho_E\sigma_S\sigma_E$ |
| **III.** Fixed exchange rate (quanto) | $\bar E\max(S_T-K_f,0)$ | $\bar Ee^{-rT}[F^*N(d_1)-K_fN(d_2)]$, $\;F^*=S_0e^{(r_f-q-\rho_E\sigma_S\sigma_E)T}$, volatility $\sigma_S$ |
| **IV.** Equity-linked FX option | $S_T\max(E_T-K,0)$ | $S_0\left[E_0e^{-qT}N(d_1)-Ke^{(r_f-r-q-\rho_E\sigma_S\sigma_E)T}N(d_2)\right]$, volatility $\sigma_E$ |

For type IV, $d_1=\dfrac{\ln(E_0/K)+(r-r_f+\rho_E\sigma_S\sigma_E+\sigma_E^2/2)T}{\sigma_E\sqrt T}$.

**Worked values** with Example 30.3's data, a yen strike of 15,000, spot of 100 yen per dollar, and $\bar E=0.01$:

| Type | Strike | Value |
|---|---|---:|
| I | ¥15,000 | $\$12.52$ |
| II | $\$150$ | $\$14.74$ |
| III | ¥15,000 | $\$12.74$ |

With $\bar E=1$ the quanto call is worth $\$1{,}274.41$. If the quanto adjustment were left out it would be $\$1{,}215.40$, an error of about 5%:

| $\rho$ (index vs. yen per dollar) | $-0.6$ | $-0.3$ | 0 | 0.3 | 0.6 |
|---|---:|---:|---:|---:|---:|
| Quanto forward | 14,934 | 15,043 | 15,151 | 15,260 | 15,371 |
| Quanto call, $K=15{,}000$ | 1,103.0 | 1,158.3 | 1,215.4 | 1,274.4 | 1,335.3 |

**Quanto put–call parity:** $c-p=e^{-r_XT}(F^*-K)$. Here $1{,}274.41-1{,}026.87=247.54=e^{-0.05}\times260.23$ ✓

### 6.6 Hedging a Quanto: Where the Adjustment Comes From
Take Question 30.10: the instrument pays $S_T$ dollars, where $S$ is the Nikkei. The hedge holds Nikkei stocks financed by **borrowing yen**. Its net yen value is about zero, so it has no first-order FX exposure. As $S$ and $Q$ (yen per dollar) move, the yen gain $Q\,\Delta S$ is converted at the *new* rate:
$$\frac{Q\,\Delta S}{Q+\Delta Q}\approx\Delta S-\frac{\Delta S\,\Delta Q}{Q}$$
The last term is a cross-gamma. Its average over $dt$ is $-\rho\sigma_S\sigma_QS\,dt$. **The quanto adjustment is exactly the price of this rebalancing leakage.**

**Simulation.** Sell the instrument for its model value of $\$19{,}108$ and run the hedge for 2 years (20,000 paths):

| Rebalancings | 8 | 24 | 104 | 504 |
|---|---:|---:|---:|---:|
| Standard deviation of hedging error | $\$398$ | $\$227$ | $\$111$ | $\$50$ |

The error shrinks like $1/\sqrt{\text{number of rebalancings}}$ and the average stays close to zero. The model price is therefore the cost of replication, *given that the volatilities and correlation are right*. Correlation itself is hard to hedge, because few liquid instruments depend on it.

### 6.7 Diff Swaps
A **diff swap** exchanges floating interest in two currencies, both applied to a principal in *one* of them. A coupon set at $t_i$ from the currency-$Y$ rate and paid at $t_{i+1}$ in currency $X$ has value
$$L\,\tau\,P_X(0,t_{i+1})\,F_i\,e^{\rho_i\sigma_{F_i}\sigma_{W_i}t_i}$$
No timing adjustment is needed, because the rate is paid at its natural date. Only the quanto term appears, and it acts up to the **fixing** date $t_i$.

**Example.** 5 years, annual payments, dollar principal. Forward euro rates are 2.5% and forward dollar rates 4%, both flat. Euro rate volatility is 25%, FX volatility (euros per dollar) is 10%, and $\rho=0.3$.

| Fixing time | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| Quanto-adjusted euro rate | 2.500% | 2.519% | 2.538% | 2.557% | 2.576% |

The weighted average is $2.536\%$, so the euro-rate receiver should also receive a spread of $4\%-2.536\%=\mathbf{146.4}$ **bp**, not the naive $150$ bp.

### 6.8 Practical Warnings
1. **Volatility type.** Hull's formulas use *lognormal* volatility. If the market quotes a normal volatility $\sigma_N$, replace $y_F\sigma_y$ by $\sigma_N$. This also works for negative rates, where the lognormal version fails. The convexity adjustment becomes $-\frac12\sigma_N^2T\,G''/G'$.
2. **Correlation stability.** Equity–FX correlation can change sign in a crisis, and so does the quanto adjustment.
3. **Smile.** For quanto options, using at-the-money volatilities in $\rho\sigma_V\sigma_W$ ignores both smiles. Dealers use local or stochastic volatility models, or copulas, when the smile is steep.
4. **Consistency.** Timing correlations must be compatible with the convexity adjustment. Question 30.5 contains a simple test.

---

## 7. Complete Worked Solutions to All Practice Questions (30.1–30.12)

> **Conventions.** Questions are paraphrased. Hull's approximate formulas are used for the main answers, and more exact values are given as checks.

### Question 30.1
**Problem:** The payoff from a forward contract is delayed by two years. How does the correlation between the underlying asset price and interest rates affect the impact of the delay on value?

**Solution:**
The delay has two effects:
1. **More discounting.** The payoff is discounted for two extra years. This moves the value toward zero whatever the correlation.
2. **A timing adjustment.** The expected asset price is multiplied by $\exp\left[-\dfrac{\rho\,\sigma_V\sigma_RR_F\times2}{1+R_F/m}T\right]$.

For a **long** forward:

| Correlation (asset, rates) | Expected asset price | Effect on value of a long position |
|---|---|---|
| Positive | Adjusted **down** | Delay hurts more than discounting alone |
| Zero | Unchanged | Discounting only |
| Negative | Adjusted **up** | Partly offsets the discounting, or more than offsets it |

*Intuition:* with positive correlation, large payoffs are delayed just when interest rates, and so the cost of waiting, are high. For a short position the second effect reverses.

---

### Question 30.2
**Problem:** Are convexity or timing adjustments needed for (a) a quarterly spread option on the excess of the 5-year swap rate over 3-month compounded SOFR, and (b) a derivative paying 3-month compounded SOFR minus the 3-month Treasury bill rate? In both cases the payoff is 90 days after the rates are observed.

**Solution:**

**(a) Yes, for the swap rate.**
- *5-year swap rate:* its natural payoff is a stream over 5 years, but here it is paid once. It needs a **convexity adjustment**. The payment is also 90 days after observation, so it needs a **timing adjustment**.
- *3-month rate:* it applies to a 90-day period and is paid at the end of that period. This is its natural payment, so **no adjustment** is needed.

The two adjusted forward rates then go into a spread option formula.

**(b) No.** Both are 3-month rates paid 90 days after observation, which is the natural timing for each. The expected SOFR rate equals its forward rate in the world defined by a bond maturing on the payment date. The same holds for the Treasury bill rate, *provided the spread between Treasury and risk-free discounting is treated as deterministic*. With a stochastic spread, a very small correction would remain.

---

### Question 30.3
**Problem:** In Example 29.3 (a caplet), suppose the payoff occurs after 1 year, when the rate is observed, instead of after 15 months. How do the inputs to Black's model change?

**Solution:**
**Original inputs:** $F_k=7\%$, $R_K=8\%$, $\sigma_k=20\%$, $t_k=1$, $\delta_k=0.25$, $L=\$10$ million, discount factor $P(0,1.25)=e^{-0.065\times1.25}=0.9220$.

**Two changes:**
1. **Discount factor:** $P(0,1)=e^{-0.065}=\mathbf{0.9371}$.
2. **Forward rate:** the rate is no longer paid at its natural time. Use (30.1) with $G(y)=1/(1+0.25y)$, for which $G''/G'=-0.5/(1+0.25y)$:
$$0.07+\frac12\times0.07^2\times0.2^2\times1\times\frac{0.5}{1.0175}=\mathbf{0.070048}$$

The strike, volatility and option life do not change. Then $d_1=-0.5642$, $d_2=-0.7642$, and:

| | Discount factor | Forward | Caplet value |
|---|---:|---:|---:|
| Paid at 15 months (Hull) | 0.9220 | 7.0000% | $\$5{,}190$ |
| Paid at 12 months | 0.9371 | 7.0048% | $\$5{,}307$ |

The earlier payment raises the value by about $2.3\%$. Most of that comes from the discount factor.

---

### Question 30.4
**Problem:** The OIS zero curve is flat at 10% (annual compounding). In 5 years an instrument pays the 2-year swap rate minus 10%, on a notional of $\$100$. The forward swap rate volatility is 20%. Find its value and explain why it is not zero.

**Solution:**
The 2-year bond with a 10% coupon has $G(y)=\dfrac{0.1}{1+y}+\dfrac{1.1}{(1+y)^2}$, so at $y_F=0.10$:
$$G'=-\frac{0.1}{1.1^2}-\frac{2.2}{1.1^3}=-1.7355,\qquad G''=\frac{0.2}{1.1^3}+\frac{6.6}{1.1^4}=4.6582$$
$$E_T(y_T)=0.10+\frac12\times0.1^2\times0.2^2\times5\times\frac{4.6582}{1.7355}=\mathbf{0.10268}$$
$$\text{Value}=\frac{100\times(0.10268-0.10)}{1.1^5}=\mathbf{\$0.167}$$

**Why not zero?** The forward swap rate is 10%, so an ordinary forward swap, which exchanges payments at years 6 *and* 7, is worth zero. This instrument makes a **single** payment at year 5. If rates rise, the swap's gain is discounted more heavily; if they fall, its loss is discounted less. The single payment avoids that disadvantage, so receiving the swap rate is worth more than zero. *(The lognormal solution of Section 2.5 gives 10.291%, or $\$0.181$.)*

---

### Question 30.5
**Problem:** What if the swap rate in 30.4 is observed in 5 years but paid in (a) 6 years and (b) 7 years? All forward rate volatilities are 20%. The swap rate's correlation is 0.8 with the year 5–6 forward rate and 0.95 with the year 5–7 forward rate.

**Solution:**
Start from the convexity-adjusted $0.10268$ and add a timing adjustment.

**(a) Paid at year 6** ($T^*-T=1$):
$$\exp\left[-\frac{0.8\times0.2\times0.2\times0.1\times1}{1.1}\times5\right]=0.98556\quad\Longrightarrow\quad0.10268\times0.98556=0.10120$$
$$\text{Value}=\frac{100\times(0.10120-0.10)}{1.1^6}=\mathbf{\$0.068}$$

**(b) Paid at year 7** ($T^*-T=2$):
$$\exp\left[-\frac{0.95\times0.2\times0.2\times0.1\times2}{1.1}\times5\right]=0.96604\quad\Longrightarrow\quad0.10268\times0.96604=0.09920$$
$$\text{Value}=\frac{100\times(0.09920-0.10)}{1.1^7}=\mathbf{-\$0.041}$$

The value falls as the payment moves later, because the swap rate is positively correlated with the rates that govern the delay.

> **A consistency test (beyond Hull).** Holding both (a) and (b) is the same as holding the ordinary forward swap, which must be worth **zero**. Here the sum is $0.068-0.041=+\$0.027$. With both correlations equal to 1, the values are $0.047$ and $-0.050$, which sum to $-\$0.003$, almost zero. The bond-yield approximation in (30.1) treats the curve as moving with a single yield, so correlations below 1 are not fully consistent with it.

---

### Question 30.6
**Problem:** The bond price is $G(y_T)$, and the forward yield $y$ follows geometric Brownian motion with growth rate $\alpha$ and volatility $\sigma_y$ in the $P(t,T)$ world. (a) Find the process for the forward bond price. (b) Use the martingale property to find $\alpha$. (c) Show this is consistent with (30.1).

**Solution:**
**(a)** With $dy=\alpha y\,dt+\sigma_yy\,dz$, Itô's lemma gives
$$dG=\left[\alpha y\,G'(y)+\tfrac12\sigma_y^2y^2G''(y)\right]dt+\sigma_yy\,G'(y)\,dz$$
**(b)** A martingale has zero drift:
$$\alpha y\,G'(y)+\tfrac12\sigma_y^2y^2G''(y)=0\quad\Longrightarrow\quad\boxed{\alpha=-\frac12\sigma_y^2\,y\,\frac{G''(y)}{G'(y)}}$$
**(c)** Freeze $\alpha$ at its initial value, with $y=y_F$. Then
$$E_T(y_T)=y_Fe^{\alpha T}\approx y_F(1+\alpha T)=y_F-\frac12y_F^2\sigma_y^2T\frac{G''(y_F)}{G'(y_F)}$$
which is (30.1). *Check with Example 30.1:* $\alpha=0.537\%$ per year. The exponential form gives $6.0975\%$ and the linear form gives $6.0967\%$.

---

### Question 30.7
**Problem:** $S$ is an investment asset with income yield $q$, measured in currency $A$, following $dS=\mu_SS\,dt+\sigma_SS\,dz$ in the real world. Give its process and the market price of risk in four worlds: the traditional risk-neutral worlds for (a) currency $A$ and (b) currency $B$, and the worlds with numeraire a zero-coupon bond maturing at $T$ in (c) currency $A$ and (d) currency $B$.

**Solution:**
**New variables:**
- $r_A$: risk-free rate in currency $A$
- $Q$: exchange rate, units of $A$ per unit of $B$, with volatility $\sigma_Q$ and correlation $\rho_{SQ}$ with $S$
- $\sigma_{P}$: volatility of the currency-$A$ bond $P_A(t,T)$, with correlation $\rho_{SP}$ with $S$
- $\sigma_{W}$: volatility of the forward exchange rate $W=P_BQ/P_A$ (units of $A$ per unit of $B$), with correlation $\rho_{SW}$ with $S$

In each world the process is $dS=(\text{growth rate})\,S\,dt+\sigma_SS\,dz$, with:

| World | Growth rate of $S$ | Market price of risk |
|---|---|---|
| Real world | $\mu_S$ | $(\mu_S+q-r_A)/\sigma_S$ |
| **(a)** Traditional risk-neutral, $A$ | $r_A-q$ | $0$ |
| **(b)** Traditional risk-neutral, $B$ | $r_A-q+\rho_{SQ}\sigma_S\sigma_Q$ | $\rho_{SQ}\sigma_Q$ |
| **(c)** Bond numeraire, $A$ | $r_A-q+\rho_{SP}\sigma_S\sigma_{P}$ | $\rho_{SP}\sigma_{P}$ |
| **(d)** Bond numeraire, $B$ | $r_A-q+\rho_{SP}\sigma_S\sigma_{P}+\rho_{SW}\sigma_S\sigma_{W}$ | $\rho_{SP}\sigma_{P}+\rho_{SW}\sigma_{W}$ |

**Pattern:** growth rate $=r_A-q+\sigma_S\times$ (market price of risk). The volatility never changes. Row (d) is reached in two steps: (a) to (c) with ratio $P_A/g_A$, whose volatility is $\sigma_P$, and then (c) to (d) with ratio $W$.

---

### Question 30.8
**Problem:** A call pays $\max(S_T-K,0)$ **yen** at $T$, where $S_T$ is the *dollar* price of gold. Storage costs are zero. Value it.

**Solution:**
The measurement currency is $Y$ = dollars. The payment currency is $X$ = yen. Define:
- $F_0=S_0/P_\$(0,T)$: the forward dollar price of gold (equal to $S_0e^{r_\$T}$ with a constant rate)
- $\sigma_S$: volatility of the forward gold price
- $\sigma_W,\ \rho$: volatility of the forward exchange rate in **dollars per yen**, and its correlation with gold
- $P_¥(0,T)$: price of a yen zero-coupon bond

**Quanto-adjusted forward,** from (30.5): $\;F^*=F_0\,e^{\rho\sigma_S\sigma_WT}$

**Black's model in the yen forward measure:**
$$\boxed{c=P_¥(0,T)\left[F^*N(d_1)-KN(d_2)\right]\text{ yen}},\qquad d_1=\frac{\ln(F^*/K)+\sigma_S^2T/2}{\sigma_S\sqrt T},\quad d_2=d_1-\sigma_S\sqrt T$$
If the correlation is quoted against *yen per dollar*, use $F^*=F_0e^{-\rho\sigma_S\sigma_WT}$.

---

### Question 30.9
**Problem:** A Canadian index is 400. One Canadian dollar is worth 0.70 U.S. dollars. Rates are 6% (Canada) and 4% (U.S.), and the dividend yield is 3%. $Q$ is Canadian dollars per U.S. dollar. $\sigma_S=20\%$, $\sigma_Q=6\%$, and the correlation is 0.4. Value a 2-year American call with strike 400 that pays in (a) Canadian dollars and (b) U.S. dollars.

**Solution:**
**(a) Ordinary option:** $r=6\%$, $q=3\%$, $\sigma=20\%$, $T=2$. A 100-step tree gives $\mathbf{C\$52.92}$ (converged value $53.02$).

**(b) Quanto:** $Y$ = CAD and $X$ = USD, and $Q$ is already quoted as $Y$ per $X$, so $\rho$ keeps its sign.

| Step | Calculation | Result |
|---|---|---:|
| Growth rate, CAD world | $6\%-3\%$ | 3.00% |
| Quanto adjustment | $0.4\times0.20\times0.06$ | 0.48% |
| Growth rate, USD world | | 3.48% |
| Synthetic yield $q^*$ | $4\%-3.48\%$ | 0.52% |

With $r=4\%$ and $q^*=0.52\%$, a 100-step tree gives $\mathbf{US\$57.51}$ (converged value $57.61$).

*Notes:* the spot rate of 0.70 is **not used**, because a quanto payoff involves no conversion. Early exercise is worth almost nothing here: the European values are $53.02$ and $57.62$, where the last-digit difference in (b) is tree error.

---

### Question 30.10
**Problem:** An instrument pays $S$ dollars in 2 years, where $S$ is the Nikkei, now 20,000. The exchange rate is 100 yen per dollar, its correlation with the index is 0.3, and the dividend yield is 1%. Index volatility is 20% and exchange rate volatility 12%. Rates are 4% (U.S.) and 2% (Japan). (a) Value it. (b) Show that investing $S$ dollars in the Nikkei and shorting $SQ$ yen gains about $\Delta S$ dollars when the index rises by $\Delta S$ yen. (c) Confirm for a move from 20,000 to 20,050 with the exchange rate moving from 100 to 99.7. (d) How would you delta hedge?

**Solution:**
**(a)** $Y$ = yen and $X$ = dollars, with the rate quoted as yen per dollar ✓.

| Step | Calculation | Result |
|---|---|---:|
| Yen forward | $20{,}000e^{(0.02-0.01)\times2}$ | 20,404.03 |
| Quanto adjustment | $e^{0.3\times0.2\times0.12\times2}$ | 1.01450 |
| Dollar-settled forward | | 20,699.97 |
| Value | $20{,}699.97\,e^{-0.04\times2}$ | $\mathbf{\$19{,}108.48}$ |

**(b)** $S$ dollars is $SQ$ yen, which buys $Q$ units of the index. The short position is $SQ$ yen of cash. When the index moves to $S+\Delta S$ and the exchange rate to $Q+\Delta Q$:
$$\text{Yen value}=Q(S+\Delta S)-SQ=Q\,\Delta S,\qquad\text{Dollar value}=\frac{Q\,\Delta S}{Q+\Delta Q}\approx\Delta S$$
The error is second order, $-\Delta S\,\Delta Q/Q$.

**(c)** Invest $\$20{,}000=¥2{,}000{,}000$, or 100 index units, and short $¥2{,}000{,}000$.

| | Yen |
|---|---:|
| Index holding: $100\times20{,}050$ | 2,005,000 |
| Short yen | $-2{,}000{,}000$ |
| Net | 5,000 |

In dollars: $5{,}000/99.7=\mathbf{\$50.15}$, close to $\Delta S=50$ ✓

**(d)** By the argument in (a), when the index is $S$ and the remaining life is $\tau$, the value is
$$V=S\,e^{(0.02-0.01+0.0072-0.04)\tau}=S\,e^{-0.0228\tau}$$
Today $\partial V/\partial S=e^{-0.0456}=\mathbf{0.9554}$ and $\partial V/\partial Q=0$. The portfolio in (b) has a delta of 1 with respect to the index and none with respect to the exchange rate. So:
- **If you are short the instrument:** invest $0.9554\times20{,}000=\$19{,}108$ in the Nikkei and short the same amount in yen, $¥1{,}910{,}848$.
- **If you are long the instrument:** take the opposite position, short $\$19{,}108$ of Nikkei and long $¥1{,}910{,}848$.

Rebalance as $S$, $Q$ and $\tau$ change. Section [6.6](#66-hedging-a-quanto-where-the-adjustment-comes-from) shows the hedging error in a simulation.

---

### Question 30.11
**Problem:** The yield curve is flat at 8% (continuous compounding). In 4 years a derivative pays the 5-year rate minus the 2-year rate, both continuously compounded, on $\$100$. All volatilities are 25% and all rates are perfectly correlated. Find its value. What if it is paid in 5 years?

**Solution:**
**Bond functions.** An $n$-year zero-coupon bond has $G(y)=e^{-ny}$, so $G''/G'=-n$. The convexity adjustment is $\frac12y_F^2\sigma_y^2T\,n$.

| Rate | Adjustment | Expected rate at $T=4$ |
|---|---:|---:|
| 5-year | $\frac12\times0.08^2\times0.25^2\times4\times5=0.0040$ | 8.40% |
| 2-year | $\frac12\times0.08^2\times0.25^2\times4\times2=0.0016$ | 8.16% |

**Paid in 4 years:**
$$100\times(0.0840-0.0816)\times e^{-0.08\times4}=0.24\times0.72615=\mathbf{\$0.174}$$

**Paid in 5 years:** both rates need the same timing adjustment. With continuous compounding the denominator in (30.3) is 1:
$$\exp\left[-1\times0.25\times0.25\times0.08\times1\times4\right]=e^{-0.02}=0.98020$$
$$100\times0.0024\times0.98020\times e^{-0.08\times5}=\mathbf{\$0.158}$$

Forward rates alone would give zero in both cases. The whole value comes from the longer rate's greater convexity. *(Solving for exactly lognormal rates gives $\$0.196$ for the 4-year payment, so the approximation is about 11% low.)*

---

### Question 30.12
**Problem:** In 10 years a derivative pays the 3-year U.S. dollar swap rate (semiannual pay) on a principal. Swap curves are flat at 8% in dollars and 3% in yen (semiannual). The forward swap rate volatility is 18%, the volatility of the 10-year yen-per-dollar forward rate is 12%, and the correlation of that rate with dollar interest rates is 0.25. Risk-free rates are 6% in dollars and 2% in yen (semiannual). Value it for (a) $\$100$ million paid in dollars and (b) 100 million yen paid in yen.

**Solution:**
**Convexity adjustment (needed in both).** For a 3-year 8% semiannual bond:
$$G(y)=\sum_{i=1}^{6}\frac{4}{100}\left(1+\frac y2\right)^{-i}+\left(1+\frac y2\right)^{-6},\qquad G'(0.08)=-2.6211,\quad G''(0.08)=8.5329$$
$$0.08+\frac12\times0.08^2\times0.18^2\times10\times\frac{8.5329}{2.6211}=\mathbf{0.083375}$$

**(a) Dollar payoff.** No quanto adjustment. Discount at 6% semiannual:
$$\$100\text{m}\times0.083375\times1.03^{-20}=\$100\text{m}\times0.083375\times0.55368=\mathbf{\$4.616\text{ million}}$$

**(b) Yen payoff.** $Y$ = dollars and $X$ = yen, so $W$ must be in **dollars per yen**. The given correlation is with yen per dollar, so its sign changes to $-0.25$:
$$0.083375\times e^{-0.25\times0.18\times0.12\times10}=0.083375\times0.94743=0.078992$$
Discount at the **yen** rate, 2% semiannual:
$$¥100\text{m}\times0.078992\times1.01^{-20}=¥100\text{m}\times0.078992\times0.81954=\mathbf{¥6.474\text{ million}}$$

*Notes:* the yen swap rate of 3% is not needed. The swap rate is applied as a rate per annum to the whole principal, as the question states. If it covered only one half-year accrual period, both answers would be halved.

---

### Answer Key at a Glance

| Question | Answer |
|---|---|
| 30.1 | Positive correlation lowers the expected price; negative raises it |
| 30.2 | (a) Convexity and timing for the swap rate only; (b) none |
| 30.3 | Discount factor $0.9371$; forward rate $7.0048\%$ |
| 30.4 | $\$0.167$ |
| 30.5 | (a) $\$0.068$; (b) $-\$0.041$ |
| 30.6 | $\alpha=-\frac12\sigma_y^2y\,G''/G'$ |
| 30.7 | Growth $=r_A-q+\sigma_S\times$ market price of risk |
| 30.8 | Black's model with $F^*=F_0e^{\rho\sigma_S\sigma_WT}$ and the yen discount factor |
| 30.9 | (a) C$\$52.92$; (b) US$\$57.51$ |
| 30.10 | (a) $\$19{,}108.48$; (c) $\$50.15$; (d) delta $0.9554$ |
| 30.11 | $\$0.174$; $\$0.158$ |
| 30.12 | (a) $\$4.616$ million; (b) ¥6.474 million |

---

## 8. Python Toolkit

The block below is self-contained (NumPy and SciPy). Running it re-checks the examples, the numerical practice answers and the main extension results.

```python
import numpy as np
from math import exp, log, sqrt
from scipy.stats import norm
from scipy.optimize import brentq
N = norm.cdf

# ---------- the three adjustments ----------
def bond_derivs(c, n, m, y):
    """G' and G'' for an n-year bond, coupon c, m payments a year, at yield y."""
    i = np.arange(1, n * m + 1); cf = np.full(n * m, c / m); cf[-1] += 1
    return ((-cf * i / m * (1 + y / m) ** (-i - 1)).sum(),
            (cf * i * (i + 1) / m**2 * (1 + y / m) ** (-i - 2)).sum())

def convexity(yF, vol, T, G1, G2):                       # eq. (30.1)
    return yF - 0.5 * yF**2 * vol**2 * T * G2 / G1

def timing(rho, sV, sR, RF, delay, T, m=None):           # eq. (30.3); m=None: continuous
    return exp(-rho * sV * sR * RF * delay / (1 + (RF / m if m else 0)) * T)

def quanto(rho, sV, sW, T):                              # eq. (30.5); W = Y per X
    return exp(rho * sV * sW * T)

# ---------- option pricers ----------
def black(F, K, vol, T, df, cp=1):
    d1 = (log(F / K) + vol**2 * T / 2) / (vol * sqrt(T)); d2 = d1 - vol * sqrt(T)
    return cp * df * (F * N(cp * d1) - K * N(cp * d2))

def american_call(S, K, r, q, vol, T, n=100):
    dt = T / n; u = exp(vol * sqrt(dt)); p = (exp((r - q) * dt) - 1 / u) / (u - 1 / u)
    price = lambda k: S * u ** (2.0 * np.arange(k + 1) - k)
    V = np.maximum(price(n) - K, 0)
    for k in range(n - 1, -1, -1):
        V = np.maximum(exp(-r * dt) * (p * V[1:] + (1 - p) * V[:-1]), price(k) - K)
    return V[0]

def quanto_yield(rX, rY, q, rho, sV, sS):                # Section 4.4
    return rX - rY + q - rho * sV * sS

# ---------- lognormal benchmarks (Sections 2.5 and 6.2) ----------
z, w = np.polynomial.hermite_e.hermegauss(80); w = w / w.sum()

def lognormal_yield_mean(yF, vol, T, G):
    f = lambda M: w @ G(M * np.exp(vol * sqrt(T) * z - vol**2 * T / 2)) - G(yF)
    return brentq(f, 0.8 * yF, 50 * yF)

def cms_rate(F, T, n, vols, wts=(1.0,)):
    """E_T[S] = E_A[S/A(S)] / E_A[1/A(S)] for a mixture of lognormals."""
    A = lambda y: (1 - (1 + y) ** -n) / y
    num = den = 0.0
    for v, p in zip(vols, wts):
        y = F * np.exp(v * sqrt(T) * z - v**2 * T / 2)
        num += p * (w @ (y / A(y))); den += p * (w @ (1 / A(y)))
    return num / den

if __name__ == "__main__":
    def check(name, x, target, tol):
        assert abs(x - target) <= tol, (name, x, target)
        print(f"{name:<34}{x:>14.5f}")

    y = convexity(.06, .22, 3, *bond_derivs(.06, 3, 1, .06))
    check("Ex 30.1 adjusted rate", y, .06097, 5e-6)
    check("Ex 30.1 value", 100 * y / 1.05**3, 5.27, .005)
    V = 1200 * timing(-.4, .2, .18, .08, 1, 5, 1)
    check("Ex 30.2 expected index", V, 1206.42, .005)
    check("Ex 30.2 value", V / 1.08**6, 760.25, .005)
    F = 15000 * exp(.01) * quanto(.3, .2, .12, 1)
    check("Ex 30.3 quanto forward", F, 15260.23, .005)
    check("Ex 30.4 American quanto",
          american_call(1200, 1200, .05, quanto_yield(.05, .03, .015, .2, .25, .12), .25, 2),
          179.83, .005)

    f = convexity(.07, .2, 1, -.25 / 1.0175**2, 2 * .0625 / 1.0175**3)
    check("Q30.3 forward rate", f, .070048, 1e-6)
    check("Q30.3 caplet", 1e7 * .25 * black(f, .08, .2, 1, exp(-.065)), 5307, .5)
    y = convexity(.1, .2, 5, *bond_derivs(.1, 2, 1, .1))
    check("Q30.4", 100 * (y - .1) / 1.1**5, .167, .0005)
    pay = lambda rho, d: 100 * (y * timing(rho, .2, .2, .1, d, 5, 1) - .1) / 1.1 ** (5 + d)
    check("Q30.5a", pay(.8, 1), .068, .0005); check("Q30.5b", pay(.95, 2), -.041, .0005)
    check("Q30.9a", american_call(400, 400, .06, .03, .2, 2), 52.92, .005)
    check("Q30.9b", american_call(400, 400, .04, quanto_yield(.04, .06, .03, .4, .2, .06), .2, 2),
          57.51, .005)
    check("Q30.10a", 20000 * exp(.02) * quanto(.3, .2, .12, 2) * exp(-.08), 19108.48, .005)
    zero = lambda n: convexity(.08, .25, 4, -n * exp(-.08 * n), n * n * exp(-.08 * n))
    gap = 100 * (zero(5) - zero(2))
    check("Q30.11, 4 years", gap * exp(-.32), .174, .0005)
    check("Q30.11, 5 years", gap * timing(1, .25, .25, .08, 1, 4) * exp(-.40), .158, .0005)
    y = convexity(.08, .18, 10, *bond_derivs(.08, 3, 2, .08))
    check("Q30.12a (millions)", 100 * y / 1.03**20, 4.616, .0005)
    check("Q30.12b (millions)", 100 * y * quanto(-.25, .18, .12, 10) / 1.01**20, 6.474, .0005)

    par10 = lambda y: 1 + (.06 - y) * (1 - (1 + y) ** -10.0) / y
    check("2.5: lognormal 10y/10y (bp)",
          1e4 * (lognormal_yield_mean(.06, .22, 10, par10) - .06), 99.3, .05)
    check("6.2: CMS 10y/10y flat (bp)", 1e4 * (cms_rate(.06, 10, 10, [.22]) - .06), 116.9, .06)
    check("6.2: CMS 10y/10y smile (bp)",
          1e4 * (cms_rate(.06, 10, 10, [.14, .3036988], [.5, .5]) - .06), 174.5, .06)
    check("6.5: quanto call", black(F, 15000, .2, 1, exp(-.05)), 1274.41, .005)

    # Monte Carlo: simulate in the YEN world, convert to dollars, and recover the quanto price
    rng = np.random.default_rng(1); a, b = rng.standard_normal((2, 2_000_000))
    S = 15000 * np.exp(.02 - .01 - .02 + .2 * a)
    Q = np.exp(.02 - .05 - .0072 + .12 * (.3 * a + sqrt(.91) * b))    # yen per dollar / today's
    pv = exp(-.02) * S * Q
    se = pv.std() / sqrt(len(pv))
    check("Monte Carlo: S paid in dollars", pv.mean(), F * exp(-.05), 4 * se)
    print("All checks passed.")
```

---

## 9. Formula Sheet, Pitfalls & Mastery Checklist

### 9.1 Formula Sheet

| Topic | Formula |
|---|---|
| General valuation | $f_0=P(0,T)E_T(f_T)$ |
| Change of numeraire | $\alpha_V=\rho_{VW}\sigma_V\sigma_W$, $\;W=$ new/old numeraire |
| Convexity adjustment | $-\frac12y_F^2\sigma_y^2T\,G''(y_F)/G'(y_F)$ |
| Same, for a swap rate | $y_F^2\sigma_y^2T\times(-A'/A)$ |
| Same, $n$-year zero rate (continuous) | $\frac12y_F^2\sigma_y^2T\,n$ |
| Same, normal volatility | $-\frac12\sigma_N^2T\,G''/G'$ |
| Timing adjustment factor | $\exp\left[-\dfrac{\rho_{VR}\sigma_V\sigma_RR_F(T^*-T)}{1+R_F/m}T\right]$ |
| Quanto adjustment factor | $\exp[\rho_{VW}\sigma_V\sigma_WT]$, $\;W$ in $Y$ per $X$ |
| Quanto drift, money market numeraires | $+\rho\,\sigma_V\sigma_S$ |
| Synthetic yield for a quanto option | $q^*=r_X-r_Y+q-\rho\sigma_V\sigma_S$ |
| Exact in-arrears rate | $F(1+\tau Fe^{\sigma^2T})/(1+\tau F)$ |
| Futures minus forward (Ho–Lee) | $\frac12\sigma^2T_1T_2$ |
| Unified rule | $E_N(V_T)=V_0+\operatorname{Cov}_M\left(V_T,\frac{N_T/M_T}{N_0/M_0}\right)$ |

### 9.2 Common Pitfalls
1. **Quoting the exchange rate the wrong way round.** Use measurement currency per unit of payment currency, or flip the sign of $\rho$.
2. **Discounting a quanto in the wrong currency.** Always discount in the *payment* currency.
3. **Converting a quanto payoff at the spot rate.** The spot exchange rate does not enter the formula.
4. **Confusing $T$ and $T^*-T$** in the timing formula. Both appear, and the drift stops at the observation date.
5. **Double counting.** A simple rate paid in arrears needs *one* adjustment, described either as convexity or as timing.
6. **Adjusting a rate that is paid naturally.** Plain FRAs, caplets, swaps and swaptions need nothing.
7. **Getting the sign of the convexity adjustment wrong.** For a yield it is always positive, since $G'<0<G''$.
8. **Forgetting to square both $y_F$ and $\sigma_y$.** The product $y_F\sigma_y$ is the absolute volatility.
9. **Using (30.1) for long expiries and high volatility.** It understates the adjustment.
10. **Ignoring the smile** when pricing CMS products.

### 9.3 Mastery Checklist
Before moving to **Chapter 31 (Equilibrium Models of the Short Rate)**, make sure you can do each of these without notes:

- [ ] State the two-step procedure and explain precisely when its first step fails.
- [ ] Draw Figure 30.1 and explain why the expected yield exceeds the forward yield.
- [ ] Derive (30.1) both by Taylor expansion and by Itô's lemma.
- [ ] Reproduce Example 30.1, including $G'$ and $G''$.
- [ ] Derive $\sigma_W$ for the timing adjustment and explain its negative sign.
- [ ] Explain, without formulas, why negative correlation with rates makes a delayed payoff more valuable.
- [ ] Derive the quanto adjustment from the ratio $P_XS/P_Y$.
- [ ] Convert a quanto option into a standard option with a synthetic dividend yield.
- [ ] Resolve Siegel's paradox in three sentences.
- [ ] Show that $-\frac12G''/G'=-A'/A$ for a par bond, and explain what it means.
- [ ] Explain why CMS rates depend on the whole swaption smile.
- [ ] Describe the delta hedge of a dollar-settled Nikkei payoff and say where the quanto adjustment comes from.
- [ ] Use the consistency test in Question 30.5 to check a set of timing correlations.
