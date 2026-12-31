# Chapter 26: Exotic Options — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 26 (pp. 614–639)

> **Chapter Thesis:** An exotic option is a vanilla option with one rule changed: the strike, the exercise right, the path dependence, or the number of underlyings. Under geometric Brownian motion (GBM) most exotics can still be priced in closed form, or nearly so, by four tools: **decomposition into vanillas**, the **reflection principle**, **change of numeraire**, and **lognormal moment matching**. The formulas are the easy part. The hard part is hedging: discontinuous payoffs, barrier gamma, and dependence on the *dynamics* of the volatility smile, none of which a single Black–Scholes–Merton (BSM) volatility captures.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 26.1 — Packages](#2-section-261--packages)
3. [Section 26.2 — Perpetual American Call and Put Options](#3-section-262--perpetual-american-call-and-put-options)
4. [Section 26.3 — Nonstandard American Options](#4-section-263--nonstandard-american-options)
5. [Section 26.4 — Gap Options](#5-section-264--gap-options)
6. [Section 26.5 — Forward Start Options](#6-section-265--forward-start-options)
7. [Section 26.6 — Cliquet Options](#7-section-266--cliquet-options)
8. [Section 26.7 — Compound Options](#8-section-267--compound-options)
9. [Section 26.8 — Chooser Options](#9-section-268--chooser-options)
10. [Section 26.9 — Barrier Options](#10-section-269--barrier-options)
11. [Section 26.10 — Binary Options](#11-section-2610--binary-options)
12. [Section 26.11 — Lookback Options](#12-section-2611--lookback-options)
13. [Section 26.12 — Shout Options](#13-section-2612--shout-options)
14. [Section 26.13 — Asian Options](#14-section-2613--asian-options)
15. [Section 26.14 — Options to Exchange One Asset for Another](#15-section-2614--options-to-exchange-one-asset-for-another)
16. [Section 26.15 — Options Involving Several Assets](#16-section-2615--options-involving-several-assets)
17. [Section 26.16 — Volatility and Variance Swaps](#17-section-2616--volatility-and-variance-swaps)
18. [Section 26.17 — Static Options Replication](#18-section-2617--static-options-replication)
19. [Advanced Extensions](#19-advanced-extensions)
20. [Complete Worked Solutions to All Practice Questions (26.1–26.35)](#20-complete-worked-solutions-to-all-practice-questions-2612635)
21. [Mastery Checklist & Self-Test Synthesis](#21-mastery-checklist--self-test-synthesis)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 Why exotics exist
Hull gives four reasons (p. 614):
1. They meet a **genuine hedging need** (for example, an Asian put on an average exchange rate).
2. There are **tax, accounting, legal or regulatory** motives.
3. They express a **precise market view** (for example, "the index rises but never above 120").
4. Occasionally, a dealer designs one to look better than it is to an **unwary** client.

They are a small part of a dealer's book but generally far more profitable than vanillas.

### 1.2 Notation
| Symbol | Meaning |
|---|---|
| $S_0, S_T$ | Asset price today / at maturity |
| $K$; $H$ | Strike; barrier |
| $r$; $q$ | Risk-free rate; asset yield (both continuously compounded) |
| $\sigma$ | Volatility |
| $N(\cdot)$, $n(\cdot)$ | Standard normal CDF and density |
| $M(a,b;\rho)$ | Bivariate standard normal CDF, correlation $\rho$ |
| $c(S,K,T)$, $p(S,K,T)$ | European vanilla prices |

**Choice of $q$:** stock index $\to$ dividend yield; currency $\to$ foreign risk-free rate $r_f$; futures $\to$ $q=r$.

The two formulas everything else is built on:
$$c = S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2),\qquad p=Ke^{-rT}N(-d_2)-S_0e^{-qT}N(-d_1)$$
$$d_1=\frac{\ln(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

### 1.3 Equation map (numbers as printed in the 11th Global Edition)
Hull numbers only ten equations in this chapter. Many key formulas (compound, barrier, lookback) are unnumbered in the text.

| Eq. | Content |
|---|---|
| (26.1), (26.2) | Gap call, gap put |
| (26.3), (26.4) | $F_0=M_1$ and $\sigma^2=\frac1T\ln(M_2/M_1^2)$ for Asian and basket options |
| (26.5) | Margrabe exchange option |
| (26.6), (26.7) | Expected variance; value of a variance swap |
| (26.8) | Discretized strike integral |
| (26.9) | Convexity-adjusted expected volatility |
| (26.10) | VIX cumulative variance |

### 1.4 Which tool prices which exotic?
| Tool | Products |
|---|---|
| Algebraic decomposition | Packages, gap, binary, chooser, simple cliquet |
| Homogeneity in $(S,K)$ | Forward start, cliquet |
| Reflection principle | Barriers, lookbacks |
| Bivariate normal | Compound, options on the min/max of two assets |
| Change of numeraire | Exchange options, average strike |
| Lognormal moment matching | Average price, baskets |
| Free-boundary ODE or tree | Perpetual American, Bermudan, shout |
| Strike-continuum replication | Variance swaps |

---

## 2. Section 26.1 — Packages

A **package** is a portfolio of European calls, European puts, forwards, cash and the underlying itself. Chapter 12's spreads, straddles and strangles are all packages. Because pricing is linear, a package's price is simply the sum of its parts, and so are its Greeks.

### 2.1 Range forwards (zero-cost collars)
Hull's aliases: *zero-cost collar, flexible forward, cylinder option, option fence, min–max, forward band*.

- **Long range forward** (hedges a future purchase): long call at $K_2$, short put at $K_1$, with $K_1<K_2$.
- **Short range forward** (hedges a future sale): long put at $K_1$, short call at $K_2$.
- **Zero-cost condition:** $c(K_2)=p(K_1)$.

A holder who will *buy* the asset at $T$ ends up paying
$$S_T-\max(S_T-K_2,0)+\max(K_1-S_T,0)=\min\big(\max(S_T,K_1),K_2\big)$$
so the cost is confined to $[K_1,K_2]$. As $K_1,K_2\to F_0$ the range forward becomes an ordinary forward.

**Worked example.** $S_0=100$, $r=5\%$, $q=2\%$, $\sigma=20\%$, $T=1$. The 95-strike put is worth 4.2855. Solving $c(K_2)=4.2855$ gives $K_2=113.06$. The forward price is 103.05, so the zero-cost band $[95,\,113.06]$ straddles it.

> **Practitioner note:** "Zero cost" means zero *premium*. It does not mean zero credit exposure, zero vega or zero dealer margin. With an equity skew the 95 put carries a higher volatility than the 113 call, so the true zero-cost call strike is lower than the flat-vol answer.

### 2.2 Deferred payment: any derivative can be made zero cost
If an option costs $c$ today, pay $A=ce^{rT}$ at maturity instead. The payoff becomes
$$\max(S_T-K,0)-A=\max(S_T-K-A,\,-A)$$
When $K=F_0$ this is called a **break forward**, **Boston option**, **forward with optional exit** or **cancelable forward**.

**Interpretation.** The holder has a forward at delivery price $F_0+A$ plus the right to cancel at $T$ for a fee of $A$:
$$\max(S_T-F_0,0)-A=(S_T-F_0-A)+\max(F_0-S_T,0)$$

**Numbers (same inputs).** With $K=F_0=103.05$, $c=7.8078$, so $A=7.8078e^{0.05}=8.2082$. The worst outcome is a loss of 8.21, and breakeven is $S_T=111.25$.

### 2.3 Other packages in this chapter
- **Standard chooser** (Section 26.8): a call plus scaled puts.
- **Outperformance certificate** (Question 26.32): a bond, two call positions and a short put.
- **European vanilla** = asset-or-nothing minus $K$ cash-or-nothing (Section 26.10). Binaries are not themselves packages, but they are limits of call spreads.

---

## 3. Section 26.2 — Perpetual American Call and Put Options

With no maturity there is no time dependence, so the BSM partial differential equation collapses to an ordinary differential equation (ODE).

### 3.1 Building block: pay $Q$ on first touching $H$
Equation (17.6) is
$$\frac{\partial f}{\partial t}+(r-q)S\frac{\partial f}{\partial S}+\tfrac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}=rf$$
Setting $\partial f/\partial t=0$ and trying $f=Q(S/H)^{\alpha}$ gives the characteristic quadratic
$$(r-q)\alpha+\tfrac12\alpha(\alpha-1)\sigma^2=r$$

Let $w=r-q-\sigma^2/2$. The two relevant exponents are
$$\alpha_1=\frac{-w+\sqrt{w^2+2\sigma^2r}}{\sigma^2}>0,\qquad \alpha_2=\frac{w+\sqrt{w^2+2\sigma^2r}}{\sigma^2}>0$$

| Case | Boundary condition | Value |
|---|---|---|
| $S<H$ (barrier hit from below) | $f(0)=0$ | $Q(S/H)^{\alpha_1}$ |
| $S>H$ (barrier hit from above) | $f(\infty)=0$ | $Q(S/H)^{-\alpha_2}$ |

**Probabilistic meaning:** $\hat{\mathbb E}[e^{-r\tau_H}]=(S/H)^{\alpha_1}$ or $(S/H)^{-\alpha_2}$. The building block is a discounted hitting probability.

### 3.2 Perpetual call
Exercise at $H$ is worth $(H-K)(S/H)^{\alpha_1}$. Maximizing over $H$:
$$\frac{d}{dH}\Big[(H-K)H^{-\alpha_1}\Big]=0\;\Rightarrow\;\boxed{H_1=K\frac{\alpha_1}{\alpha_1-1}}$$
$$\boxed{C=\frac{K}{\alpha_1-1}\left(\frac{\alpha_1-1}{\alpha_1}\frac{S}{K}\right)^{\alpha_1}}\quad(S<H_1);\qquad C=S-K\quad(S\ge H_1)$$

(With $h_1\equiv\alpha_1$ and $H_c\equiv H_1$ this is the form often quoted elsewhere.)

**When is it ever exercised?** Put $\alpha=1$ into the quadratic $\tfrac12\sigma^2\alpha(\alpha-1)+(r-q)\alpha-r$: the result is $-q$. So $\alpha_1>1$ if and only if $q>0$. When $q=0$, $\alpha_1=1$, $H_1=\infty$, the call is never exercised and $C=S$. This is the perpetual version of "never exercise a call early on a non-dividend-paying stock."

### 3.3 Perpetual put
$$\boxed{H_2=K\frac{\alpha_2}{\alpha_2+1}},\qquad\boxed{P=\frac{K}{\alpha_2+1}\left(\frac{\alpha_2+1}{\alpha_2}\frac{S}{K}\right)^{-\alpha_2}}\quad(S>H_2);\qquad P=K-S\quad(S\le H_2)$$

With $q=0$, $\alpha_2=2r/\sigma^2$, so $H_2=\dfrac{2rK}{2r+\sigma^2}$. If $r=0$ as well, $H_2=0$: with no interest to earn on the strike, waiting costs nothing.

### 3.4 Worked example
$S=K=100$, $r=5\%$, $q=3\%$, $\sigma=25\%$.

| Quantity | Call | Put |
|---|---|---|
| Exponent | $\alpha_1=1.4577$ | $\alpha_2=1.0977$ |
| Exercise threshold | $H_1=318.51$ | $H_2=52.33$ |
| Value | **40.37** | **23.42** |

**Check:** a 4,000-step CRR tree with a 150-year maturity gives 40.36 and 23.40.

The formal ODE and smooth-pasting proof is in [Section 19.2](#192-perpetual-american-ode-and-the-smooth-pasting-proof).

---

## 4. Section 26.3 — Nonstandard American Options

| Feature | Name | Tree modification |
|---|---|---|
| Exercise only on set dates | **Bermudan** (between Europe and America!) | Test for early exercise only at nodes on those dates |
| No exercise during an initial period | **Lockout** | Skip the test before the lockout ends |
| Strike varies over time | **Step-up / step-down strike** | Use $K(t)$ in the test |

At each node the value is
$$V=\begin{cases}\max\big(\text{continuation},\ S-K(t)\big)&\text{if exercise is allowed at }t\\ \text{continuation}&\text{otherwise}\end{cases}$$

**Ordering (same strikes):** European $\le$ Bermudan $\le$ American with lockout $\le$ American.

### Hull's 7-year warrant
Exercise is possible on particular dates in years 3–7, with strike \$30 in years 3 and 4, \$32 in the next two years and \$33 in the final year. Hull gives no market data. As an illustration take $S_0=30$, $r=5\%$, $q=4\%$, $\sigma=30\%$, a weekly tree, strike \$30 for $t\le4$, \$32 for $4<t\le6$ and \$33 after that:

| Version | Value |
|---|---|
| European (strike \$33 at year 7) | 6.80 |
| Bermudan (annual dates from year 3) | 7.64 |
| American from year 3 | 7.68 |
| American from day 1 (\$30 strike) | 7.74 |

Most of the early-exercise premium comes from being able to exercise *just before a strike step-up*. Annual Bermudan dates already capture most of it.

> **Mastery point — growing strikes.** If the strike of a call on a non-dividend-paying stock grows at $g<r$, early exercise is never optimal (Question 26.8).

---

## 5. Section 26.4 — Gap Options

### 5.1 Two strikes, two jobs
- $K_2$ is the **trigger**: it decides *whether* there is a payoff.
- $K_1$ is the **payment strike**: it decides *how much*.

**Gap call:** pays $S_T-K_1$ when $S_T>K_2$:
$$\boxed{c_{gap}=S_0e^{-qT}N(d_1)-K_1e^{-rT}N(d_2)}\tag{26.1}$$
**Gap put:** pays $K_1-S_T$ when $S_T<K_2$:
$$\boxed{p_{gap}=K_1e^{-rT}N(-d_2)-S_0e^{-qT}N(-d_1)}\tag{26.2}$$
In both formulas $d_1$ and $d_2$ use the **trigger** $K_2$:
$$d_1=\frac{\ln(S_0/K_2)+(r-q+\sigma^2/2)T}{\sigma\sqrt T}$$

**Proof.** $\mathbf 1_{\{S_T>K_2\}}(S_T-K_1)$ is an asset-or-nothing call struck at $K_2$ minus $K_1$ cash-or-nothing calls struck at $K_2$. ∎

**Relation to the regular call:**
$$c_{gap}=c(K_2)+(K_2-K_1)e^{-rT}N(d_2)$$

### 5.2 Properties worth remembering
- **The payoff can be negative.** If $K_1>K_2$, a gap call pays $S_T-K_1<0$ for $K_2<S_T<K_1$. "Exercise" is automatic, not a choice.
- Because of this, the gap price is **maximized at $K_2=K_1$** for fixed $K_1$. Any other trigger forces a suboptimal exercise rule.
- The payoff jumps by $K_2-K_1$ at the trigger, so a gap option carries **digital pin risk**.

### 5.3 Example 26.1 — insurance with a claim cost
Asset value \$500,000, $\sigma=20\%$, $r=5\%$, $q=0$, $T=1$.

1. **Regular put, $K=400{,}000$:** \$3,436.
2. **Policyholder bears a \$50,000 transfer cost,** so claims are made only if $S_T<350{,}000$. This is a gap put with $K_1=400{,}000$ and $K_2=350{,}000$:
   - $d_1=\dfrac{\ln(500/350)+0.07}{0.2}=2.1334$, $\quad d_2=1.9334$
   - Value $=400{,}000e^{-0.05}N(-1.9334)-500{,}000N(-2.1334)=$ **\$1,896**

The reduction is $1-1{,}896/3{,}436=44.8\%$, Hull's "about 45%." **Lesson:** friction in claiming has a large option value to the writer.

---

## 6. Section 26.5 — Forward Start Options

An option whose strike is set at a future date $T_1$, usually at the money, and which matures at $T_2$. Employee stock option programs (Chapter 16) are an implicit example.

### 6.1 Valuation by homogeneity
BSM prices are homogeneous of degree 1: $c(\lambda S,\lambda K)=\lambda c(S,K)$. If the strike is $\alpha S_{T_1}$, the value at $T_1$ is proportional to $S_{T_1}$:
$$V_{T_1}=\frac{S_{T_1}}{S_0}\,c(S_0,\alpha S_0,T_2-T_1)$$
Since $\hat{\mathbb E}[S_{T_1}]=S_0e^{(r-q)T_1}$,
$$V_0=e^{-rT_1}\,\frac{S_0e^{(r-q)T_1}}{S_0}\,c=\boxed{e^{-qT_1}\,c(S_0,\alpha S_0,T_2-T_1)}$$

Hull treats $\alpha=1$. With $q=0$, the forward start option is worth **exactly the same** as a regular option with the same life starting today.

### 6.2 Worked example
$S_0=100$, $r=5\%$, $q=2\%$, $\sigma=20\%$, $T_1=0.5$, $T_2=1.5$:
- At the money: $e^{-0.01}\times c(100,100,1)=$ **9.1352**
- $\alpha=1.05$: $e^{-0.01}\times c(100,105,1)=$ **6.9174** (Monte Carlo: 6.9155, standard error 0.006)

### 6.3 Risk profile
- **Before $T_1$:** delta is constant at $V_0/S_0$ and **gamma is zero**. All the risk is **forward volatility** and, for $\alpha\neq1$, forward skew.
- **At $T_1$:** full at-the-money gamma appears instantly.
- With a term structure of volatility, the correct input is the forward volatility
$$\sigma_{12}=\sqrt{\frac{\sigma_2^2T_2-\sigma_1^2T_1}{T_2-T_1}}$$

---

## 7. Section 26.6 — Cliquet Options

A **cliquet** (ratchet, strike reset option) is a series of options whose strikes reset on dates $t_1,\dots,t_{n-1}$, with the last option ending at $t_n$.

### 7.1 Simple cliquet
One regular at-the-money option plus $n-1$ forward start options. With equal periods $\tau$ and constant parameters:
$$V=\sum_{i=1}^{n}e^{-q(i-1)\tau}\,c(S_0,S_0,\tau)$$

### 7.2 Capped and floored structures
| Structure | Payoff on notional 1, $R_i=S_{t_i}/S_{t_{i-1}}-1$ |
|---|---|
| Local floor $f$ and cap $c$ | $\sum_i\min(\max(R_i,f),c)$ |
| Global floor $F$ and cap $C$ | $\min\big(\max(\sum_i\min(\max(R_i,f),c),F),C\big)$ |
| Early termination | Cliquet ends if the price finishes a period inside a given range |

With only *local* limits each period is a package of forward-start options:
$$\min(\max(R,f),c)=f+\max\big(R-f,0\big)-\max\big(R-c,0\big)$$
that is, a bond plus a **forward-start call spread**. *Global* limits couple the periods, so Monte Carlo is usually needed.

### 7.3 Why cliquets are smile products
Take a quarterly leg with local floor $-3\%$ and cap $+5\%$, $r=5\%$, $q=2\%$, valued at the start of its own period:

| Vol at 97% strike | Vol at 105% strike | Leg value |
|---|---|---|
| 20% | 20% | 0.00767 |
| 25% | 25% | 0.00740 |
| 22% | 18% | 0.01499 |
| 24% | 16% | **0.02227** |
| 18% | 22% | 0.00033 |

- Raising *flat* volatility from 20% to 25% changes the value by only 3.5%. The product looks almost vega-neutral.
- Introducing a skew of 8 points between the strikes nearly **triples** it. Over twelve quarters the sum goes from 0.0860 to 0.2497 (each leg paid at its own period end).

The value depends on the **forward skew**: the 3-month skew that will prevail in one, two or three years. Today's vanilla surface does not pin this down. See [Section 19.4](#194-smile-sensitivity-vannavolga-forward-skew-and-model-risk).

A similar masking occurs with a **global floor of zero** on the twelve-quarter sum, paid at the end: the value is 0.0941, 0.0938, 0.0925 and 0.0905 at flat vols of 15%, 20%, 25% and 30%. By contrast, an uncapped cliquet goes from 0.351 to 0.659 over the same range.

---

## 8. Section 26.7 — Compound Options

An option on an option, with two strikes and two dates: pay or receive $K_1$ at $T_1$ for an option with strike $K_2$ maturing at $T_2$.

### 8.1 The critical price $S^*$
$S^*$ is the asset price at $T_1$ at which the inner option is worth exactly $K_1$:
$$c(S^*,K_2,T_2-T_1)=K_1\qquad\text{(or }p(S^*,K_2,T_2-T_1)=K_1\text{ for options on puts)}$$
Solve numerically. The inner value is monotonic in $S$, so the root is unique. For an option on a put, a root exists only if $K_1<K_2e^{-r(T_2-T_1)}$.

### 8.2 The four Geske formulas
$$a_1=\frac{\ln(S_0/S^*)+(r-q+\sigma^2/2)T_1}{\sigma\sqrt{T_1}},\quad a_2=a_1-\sigma\sqrt{T_1}$$
$$b_1=\frac{\ln(S_0/K_2)+(r-q+\sigma^2/2)T_2}{\sigma\sqrt{T_2}},\quad b_2=b_1-\sigma\sqrt{T_2}$$
With $\rho=\sqrt{T_1/T_2}$:

| Type | Value |
|---|---|
| **Call on call** | $S_0e^{-qT_2}M(a_1,b_1;\rho)-K_2e^{-rT_2}M(a_2,b_2;\rho)-e^{-rT_1}K_1N(a_2)$ |
| **Put on call** | $K_2e^{-rT_2}M(-a_2,b_2;-\rho)-S_0e^{-qT_2}M(-a_1,b_1;-\rho)+e^{-rT_1}K_1N(-a_2)$ |
| **Call on put** | $K_2e^{-rT_2}M(-a_2,-b_2;\rho)-S_0e^{-qT_2}M(-a_1,-b_1;\rho)-e^{-rT_1}K_1N(-a_2)$ |
| **Put on put** | $S_0e^{-qT_2}M(a_1,-b_1;-\rho)-K_2e^{-rT_2}M(a_2,-b_2;-\rho)+e^{-rT_1}K_1N(a_2)$ |

### 8.3 How to read (and never forget) them
- **Correlation $\sqrt{T_1/T_2}$** is the correlation of $W_{T_1}$ and $W_{T_2}$: $\dfrac{T_1}{\sqrt{T_1T_2}}$.
- **First argument** = "compound option is exercised at $T_1$." This needs $S_{T_1}>S^*$ (sign $+$) for a call on a call or a put on a put, and $S_{T_1}<S^*$ (sign $-$) otherwise.
- **Second argument** = "inner option finishes in the money at $T_2$": $+b$ for an inner call, $-b$ for an inner put.
- **Sign of $\rho$** = product of the two signs.

### 8.4 Worked example
$S_0=100$, $K_1=6$, $K_2=100$, $T_1=0.5$, $T_2=1$, $r=5\%$, $q=2\%$, $\sigma=25\%$, $\rho=0.7071$, $b_1=0.2450$, $b_2=-0.0050$.

| Type | $S^*$ | $a_1$ | $a_2$ | Value |
|---|---|---|---|---|
| Call on call | 96.808 | 0.3567 | 0.1800 | **6.7337** |
| Put on call | 96.808 | 0.3567 | 0.1800 | **1.4618** |
| Call on put | 100.496 | 0.1453 | −0.0315 | **4.0240** |
| Put on put | 100.496 | 0.1453 | −0.0315 | **1.6490** |

**Checks.** Direct numerical integration over $S_{T_1}$ reproduces all four values. Parity also holds:
- Calls: $6.7337-1.4618=5.2719=c-K_1e^{-rT_1}=11.1238-5.8519$
- Puts: $4.0240-1.6490=2.3750=p-K_1e^{-rT_1}=8.2268-5.8519$

### 8.5 Uses
- **Contingent hedging:** a firm bidding for a foreign contract buys a call on a currency option.
- **Installment options** generalize compound options to many payments.
- **Corporate finance:** equity is a call on firm assets, so a stock option is a compound option. This was Geske's original insight.

---

## 9. Section 26.8 — Chooser Options

At $T_1$ the holder of an **as-you-like-it** option picks a call or a put: value $\max(c,p)$.

### 9.1 Standard chooser (same $K$, same $T_2$)
Put–call parity at $T_1$: $p=c+Ke^{-r(T_2-T_1)}-S_1e^{-q(T_2-T_1)}$. Hence
$$\max(c,p)=c+e^{-q(T_2-T_1)}\max\!\big(0,\;Ke^{-(r-q)(T_2-T_1)}-S_1\big)$$
$$\boxed{V=c(S_0,K,T_2)+e^{-q(T_2-T_1)}\,p\big(S_0,\,Ke^{-(r-q)(T_2-T_1)},\,T_1\big)}$$
So the package is:
1. One call with strike $K$ and maturity $T_2$.
2. $e^{-q(T_2-T_1)}$ puts with strike $Ke^{-(r-q)(T_2-T_1)}$ and maturity $T_1$.

**Decision rule at $T_1$:** choose the call if $S_1>Ke^{-(r-q)(T_2-T_1)}$, that is, if the forward price for $T_2$ exceeds $K$.

### 9.2 Worked example
$S_0=K=100$, $T_1=0.5$, $T_2=1$, $r=5\%$, $q=2\%$, $\sigma=25\%$:
- Call: 11.1238
- Put strike $100e^{-0.015}=98.511$; 6-month put 5.5055; quantity $e^{-0.01}=0.99005$
- **Chooser = 11.1238 + 0.99005 × 5.5055 = 16.5745** (numerical integration agrees)

### 9.3 Bounds
| $T_1$ | Chooser becomes |
|---|---|
| $T_1\to0$ | $\max(c,p)=11.12$ |
| $T_1\to T_2$ | Straddle: $c+p=19.35$ |

The chooser is a cheaper straddle for someone who expects uncertainty to resolve by $T_1$.

**Complex choosers** (different strikes or maturities for the call and put) are not packages. Rubinstein (1991) values them with bivariate normals, as with compound options.

---
## 10. Section 26.9 — Barrier Options

### 10.1 Taxonomy
**Knock-out:** ceases to exist when $H$ is reached. **Knock-in:** comes into existence only when $H$ is reached. "Down" means $H<S_0$; "up" means $H>S_0$.

| | Knock-out | Knock-in | Special case |
|---|---|---|---|
| **Down call** | $c_{do}$ | $c_{di}$ | |
| **Up call** | $c_{uo}$ | $c_{ui}$ | $H\le K$: $c_{uo}=0$, $c_{ui}=c$ |
| **Down put** | $p_{do}$ | $p_{di}$ | $H\ge K$: $p_{do}=0$, $p_{di}=p$ |
| **Up put** | $p_{uo}$ | $p_{ui}$ | |

**In–out parity** (European, no rebate): exactly one of the pair is alive at $T$, so
$$\boxed{c_{in}+c_{out}=c,\qquad p_{in}+p_{out}=p}$$

### 10.2 Common definitions
$$\lambda=\frac{r-q+\sigma^2/2}{\sigma^2},\qquad y=\frac{\ln[H^2/(S_0K)]}{\sigma\sqrt T}+\lambda\sigma\sqrt T$$
$$x_1=\frac{\ln(S_0/H)}{\sigma\sqrt T}+\lambda\sigma\sqrt T,\qquad y_1=\frac{\ln(H/S_0)}{\sigma\sqrt T}+\lambda\sigma\sqrt T$$

### 10.3 All eight formulas

**Down calls, $H\le K$:**
$$c_{di}=S_0e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}N(y)-Ke^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}N(y-\sigma\sqrt T),\qquad c_{do}=c-c_{di}$$

**Down calls, $H\ge K$:**
$$c_{do}=S_0N(x_1)e^{-qT}-Ke^{-rT}N(x_1-\sigma\sqrt T)-S_0e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}N(y_1)+Ke^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}N(y_1-\sigma\sqrt T)$$
with $c_{di}=c-c_{do}$.

**Up calls, $H>K$:**
$$\begin{aligned}c_{ui}={}&S_0N(x_1)e^{-qT}-Ke^{-rT}N(x_1-\sigma\sqrt T)-S_0e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}[N(-y)-N(-y_1)]\\&+Ke^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}[N(-y+\sigma\sqrt T)-N(-y_1+\sigma\sqrt T)],\qquad c_{uo}=c-c_{ui}\end{aligned}$$

**Up puts, $H\ge K$:**
$$p_{ui}=-S_0e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}N(-y)+Ke^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}N(-y+\sigma\sqrt T),\qquad p_{uo}=p-p_{ui}$$

**Up puts, $H\le K$:**
$$p_{uo}=-S_0N(-x_1)e^{-qT}+Ke^{-rT}N(-x_1+\sigma\sqrt T)+S_0e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}N(-y_1)-Ke^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}N(-y_1+\sigma\sqrt T)$$
with $p_{ui}=p-p_{uo}$.

**Down puts, $H<K$:**
$$\begin{aligned}p_{di}={}&-S_0N(-x_1)e^{-qT}+Ke^{-rT}N(-x_1+\sigma\sqrt T)+S_0e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}[N(y)-N(y_1)]\\&-Ke^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}[N(y-\sigma\sqrt T)-N(y_1-\sigma\sqrt T)],\qquad p_{do}=p-p_{di}\end{aligned}$$

**Verification:** each branch above was compared with direct integration of the payoff against the absorbed (reflection-principle) density, for barriers of 90, 95, 120 and 130 and strikes of 85, 100 and 125. All agree to better than $10^{-7}$.

### 10.4 Worked example: the whole family
$S_0=K=100$, $T=0.5$, $r=5\%$, $q=2\%$, $\sigma=25\%$ ($\lambda=0.98$). Down barrier 90, up barrier 120.

| | Out | In | Sum = vanilla |
|---|---|---|---|
| Down call | 6.6236 | 1.0594 | 7.6830 |
| Down put | 0.2254 | 5.9836 | 6.2090 |
| Up call | 1.4427 | 6.2404 | 7.6830 |
| Up put | 6.0922 | 0.1169 | 6.2090 |

**Reading the table.** Knocking out *in the money* (up-and-out call, down-and-out put) destroys most of the value. These are called **reverse** barriers and are the hard ones to hedge. Knocking out *out of the money* (down-and-out call, up-and-out put) costs little.

### 10.5 Discrete monitoring: Broadie–Glasserman–Kou
If the price is observed $m$ times (interval $\Delta t=T/m$), use the continuous formula with a shifted barrier:
$$\boxed{H\to He^{+0.5826\,\sigma\sqrt{T/m}}\ \text{(up)},\qquad H\to He^{-0.5826\,\sigma\sqrt{T/m}}\ \text{(down)}}$$
The barrier always moves **away** from $S_0$, because discrete observation misses some crossings. The constant is $-\zeta(1/2)/\sqrt{2\pi}=0.5826$, the expected overshoot of a normal random walk.

Accuracy on the example above, against an exact recursive integration:

| Observations | Down-out call: exact | Adjusted | Up-out call: exact | Adjusted |
|---|---|---|---|---|
| 6 (monthly) | 7.3106 | 7.3192 | 2.3055 | 2.5146 |
| 26 (weekly) | 7.0345 | 7.0353 | 1.8862 | 1.9334 |
| 126 (daily) | 6.8316 | 6.8317 | 1.6492 | 1.6588 |
| Continuous formula, unadjusted | 6.6236 | | 1.4427 | |

- Even with **daily** monitoring, the unadjusted up-and-out call is 12.5% too low.
- The correction is excellent for the down-and-out call. For the reverse barrier it needs frequent observations.

### 10.6 Rebates
A **rebate** $R$ compensates the holder when the barrier event goes against them.
- **Knock-out rebate paid at the hit:** a finite-life version of the $Q(S/H)^{\alpha}$ derivative of Section 26.2. With $b=\ln(H/S_0)$, $\nu=r-q-\sigma^2/2$ and $\mu'=\sqrt{\nu^2+2r\sigma^2}$, the value for a down barrier is
$$R\left[\Big(\tfrac{H}{S_0}\Big)^{\frac{\nu-\mu'}{\sigma^2}}N\!\left(\tfrac{b-\mu'T}{\sigma\sqrt T}\right)+\Big(\tfrac{H}{S_0}\Big)^{\frac{\nu+\mu'}{\sigma^2}}N\!\left(\tfrac{b+\mu'T}{\sigma\sqrt T}\right)\right]$$
  For an up barrier replace the two normal arguments by $\tfrac{-b+\mu'T}{\sigma\sqrt T}$ and $\tfrac{-b-\mu'T}{\sigma\sqrt T}$. As $T\to\infty$ these reduce to the $\alpha_2$ and $\alpha_1$ results of Section 26.2.
- **Knock-in rebate paid at $T$** if the barrier is never hit: $Re^{-rT}[1-P(\text{hit})]$, where for a down barrier
$$P(\text{hit})=N\!\left(\tfrac{b-\nu T}{\sigma\sqrt T}\right)+\Big(\tfrac{H}{S_0}\Big)^{2\nu/\sigma^2}N\!\left(\tfrac{b+\nu T}{\sigma\sqrt T}\right)$$
  In the example above (down barrier 90) $P(\text{hit})=55.2\%$.
- With rebates, in–out parity holds only for the option parts.

### 10.7 Unusual Greeks
**Vega can be negative.** Take the up-and-out call ($K=100$, $H=120$, $T=0.5$) with the asset at 115:

| $\sigma$ | 10% | 15% | 20% | 25% | 30% |
|---|---|---|---|---|---|
| Value | 3.882 | 1.817 | 0.938 | 0.532 | 0.326 |

More volatility makes a knock-out more likely, and that dominates. An implied volatility may therefore be non-unique for a reverse barrier, so quoting these products by implied volatility is unsafe.

### 10.8 Parisian options
A one-tick spike can knock an ordinary barrier in or out. A **Parisian** option requires the price to stay beyond the barrier for a period. Hull's example is a down-and-out put with strike at 90% and barrier at 75% of the initial price, knocked out after 50 days below. The confirmation must state which definition applies:
- "a continuous period of 50 days" (the clock resets), or
- "any 50 days during the option's life" (cumulative; often called *ParAsian*).

They are valued by Monte Carlo or by trees with the enhancements of Sections 27.5 and 27.6.

---

## 11. Section 26.10 — Binary Options

### 11.1 The four building blocks
| Option | Payoff | Value |
|---|---|---|
| Cash-or-nothing call | $Q$ if $S_T>K$ | $Qe^{-rT}N(d_2)$ |
| Cash-or-nothing put | $Q$ if $S_T<K$ | $Qe^{-rT}N(-d_2)$ |
| Asset-or-nothing call | $S_T$ if $S_T>K$ | $S_0e^{-qT}N(d_1)$ |
| Asset-or-nothing put | $S_T$ if $S_T<K$ | $S_0e^{-qT}N(-d_1)$ |

**Decomposition** (each cash payoff set to $K$):
$$c=\text{AoN call}-K\times\text{CoN call}_{Q=1},\qquad p=K\times\text{CoN put}_{Q=1}-\text{AoN put}$$

**Parities:**
$$\text{CoN call}+\text{CoN put}=Qe^{-rT},\qquad\text{AoN call}+\text{AoN put}=S_0e^{-qT}$$

**Numbers** ($S_0=K=100$, $T=0.5$, $r=5\%$, $q=2\%$, $\sigma=25\%$; $d_1=0.1732$, $d_2=-0.0035$, $Q=1$): CoN call 0.48628, CoN put 0.48903, AoN call 56.3110, AoN put 42.6940. Check: $56.3110-48.6279=7.6830=c$ ✓.

### 11.2 Two probabilities
$N(d_2)$ is the exercise probability under the usual risk-neutral measure. $N(d_1)$ is the exercise probability under the measure that uses the asset (with yield reinvested) as numeraire.

### 11.3 A digital is minus the strike derivative of a call
$$\text{CoN}_{Q=1}=-\frac{\partial c}{\partial K}=\lim_{h\to0}\frac{c(K-h)-c(K+h)}{2h}$$
This is model-free. It is the basis both of the smile correction ([Section 19.4](#194-smile-sensitivity-vannavolga-forward-skew-and-model-risk)) and of the overhedge ([Section 19.5](#195-overhedging-digitals-and-barriers)).

### 11.4 Manipulation risk
Hull's example is a \$1 million cash-or-nothing call struck at \$20. At \$19.99 it pays nothing; at \$20 it pays \$1 million. With one day left and the price just under \$20, the holder is tempted to buy the asset. In a thinly traded asset this may tip the price. The same incentive exists near a barrier, for whichever side gains from the event. Desks reduce the problem with averaging or fixing windows, limits on digital size relative to daily volume, and surveillance.

---

## 12. Section 26.11 — Lookback Options

### 12.1 Payoffs
| Type | Payoff | Holder effectively |
|---|---|---|
| Floating call | $S_T-S_{\min}$ | Buys at the low |
| Floating put | $S_{\max}-S_T$ | Sells at the high |
| Fixed call | $\max(S_{\max}-K,0)$ | Regular call on the maximum |
| Fixed put | $\max(K-S_{\min},0)$ | Regular put on the minimum |

### 12.2 Floating lookback call (Goldman–Sosin–Gatto)
$$c_{fl}=S_0e^{-qT}N(a_1)-S_0e^{-qT}\frac{\sigma^2}{2(r-q)}N(-a_1)-S_{\min}e^{-rT}\left[N(a_2)-\frac{\sigma^2}{2(r-q)}e^{Y_1}N(-a_3)\right]$$
$$a_1=\frac{\ln(S_0/S_{\min})+(r-q+\sigma^2/2)T}{\sigma\sqrt T},\quad a_2=a_1-\sigma\sqrt T,\quad a_3=\frac{\ln(S_0/S_{\min})+(-r+q+\sigma^2/2)T}{\sigma\sqrt T}$$
$$Y_1=-\frac{2(r-q-\sigma^2/2)\ln(S_0/S_{\min})}{\sigma^2}$$

### 12.3 Floating lookback put
$$p_{fl}=S_{\max}e^{-rT}\left[N(b_1)-\frac{\sigma^2}{2(r-q)}e^{Y_2}N(-b_3)\right]+S_0e^{-qT}\frac{\sigma^2}{2(r-q)}N(-b_2)-S_0e^{-qT}N(b_2)$$
$$b_1=\frac{\ln(S_{\max}/S_0)+(-r+q+\sigma^2/2)T}{\sigma\sqrt T},\quad b_2=b_1-\sigma\sqrt T,\quad b_3=\frac{\ln(S_{\max}/S_0)+(r-q-\sigma^2/2)T}{\sigma\sqrt T}$$
$$Y_2=\frac{2(r-q-\sigma^2/2)\ln(S_{\max}/S_0)}{\sigma^2}$$

For a new lookback, $S_{\min}=S_{\max}=S_0$, so $Y_1=Y_2=0$. The $r=q$ case needs a limit: see Question 26.23.

### 12.4 Example 26.2
$S_0=S_{\max}=50$, $r=10\%$, $q=0$, $\sigma=40\%$, $T=0.25$: $b_1=-0.025$, $b_2=-0.225$, $b_3=0.025$, $Y_2=0$.
- **Lookback put = 7.79**
- **Lookback call = 8.04**

The at-the-money vanillas are worth 4.58 (call) and 3.35 (put), so the lookbacks cost 1.75 and 2.33 times as much.

### 12.5 Fixed lookbacks by a parity argument (Wong–Kwok)
Let $S^*_{\max}=\max(S_{\max},K)$ and $S^*_{\min}=\min(S_{\min},K)$. Then
$$\boxed{c_{fix}=p^*_{fl}+S_0e^{-qT}-Ke^{-rT}},\qquad\boxed{p_{fix}=c^*_{fl}+Ke^{-rT}-S_0e^{-qT}}$$
where $p^*_{fl}$ and $c^*_{fl}$ use $S^*_{\max}$ and $S^*_{\min}$.

**Proof (call).** $\max(M_T,K)-K=\big[\max(M_T,K)-S_T\big]+(S_T-K)$. The bracket is a floating lookback put with starting maximum $S^*_{\max}$; the rest is a forward contract. ∎

**Numbers (Example 26.2 data):** fixed call with $K=50$: $7.7902+50-50e^{-0.025}=9.0247$. With $K=55$: 5.0503. Fixed put with $K=50$: 6.8026.

### 12.6 Discrete monitoring bias
Discrete observation misses the true extremes, so the discrete maximum is lower and the discrete minimum higher. **All four lookbacks are worth less than the continuous formulas say.** With $\beta=0.5826$ and $\delta=\beta\sigma\sqrt{T/m}$, treating $M_{disc}\approx M_{cont}e^{-\delta}$ gives, for the put,
$$p_{fl}^{disc}\approx e^{-\delta}\big[p_{fl}(S_{\max}\to S_{\max}e^{\delta})+S_0e^{-qT}\big]-S_0e^{-qT}$$
and for the call $c_{fl}^{disc}\approx S_0e^{-qT}-e^{\delta}\big[S_0e^{-qT}-c_{fl}(S_{\min}\to S_{\min}e^{-\delta})\big]$.

For Example 26.2 with 63 daily observations:

| | Continuous | Corrected | Monte Carlo (s.e. ≈ 0.012 for the put) |
|---|---|---|---|
| Put | 7.790 | 6.968 | 6.976 |
| Call | 8.037 | 7.438 | 7.412 |

Daily monitoring lowers the put value by over 10%. This is a contract term, not a detail.

---

## 13. Section 26.12 — Shout Options

A European option whose holder may "shout" **once**. At maturity the holder receives the greater of the usual payoff and the intrinsic value at the shout.

### 13.1 Payoff decomposition
For a call shouted at time $\tau$ with $S_\tau\ge K$:
$$\max(S_T-K,\;S_\tau-K)=\underbrace{\max(S_T-S_\tau,0)}_{\text{new at-the-money call}}+\underbrace{(S_\tau-K)}_{\text{locked in}}$$

> **Precision point.** This identity requires $S_\tau\ge K$. It is tempting to write the locked-in amount as $\max(S_\tau-K,0)$ and use the formula everywhere, but this fails when $S_\tau<K$: the left side is $\max(S_T-K,0)$ while the right side would be $\max(S_T-S_\tau,0)$, which is larger. A rational holder never shouts out of the money, because it locks in nothing and wastes the right.

**Hull's example:** $K=50$, shout at $S_\tau=60$. If $S_T<60$ the payoff is 10. If $S_T>60$ it is $S_T-50$.

### 13.2 Value when shouting
$$V_{shout}(\tau)=(S_\tau-K)e^{-r(T-\tau)}+c(S_\tau,S_\tau,T-\tau)$$
Work backward through a tree and take, at each node, $\max(V_{shout},V_{\text{no shout}})$. This is the American-option algorithm with a different exercise payoff.

**Illustration.** At $S=60$, $K=50$, $T-\tau=0.1$, $r=10\%$, $\sigma=40\%$: $10e^{-0.01}+3.3186=13.2191$, against 10.6900 for the plain call without the right.

### 13.3 Where it sits in the price ranking
Example 26.2 data with $K=50$ (2,000-step tree):

| European call | **Shout call** | Fixed lookback call |
|---|---|---|
| 4.58 | **5.84** | 9.02 |

A shout option is a lookback in which the holder must *guess* the maximum, so it must cost less than the lookback.

---

## 14. Section 26.13 — Asian Options

### 14.1 Payoffs
| | Call | Put |
|---|---|---|
| **Average price** | $\max(S_{ave}-K,0)$ | $\max(K-S_{ave},0)$ |
| **Average strike** | $\max(S_T-S_{ave},0)$ | $\max(S_{ave}-S_T,0)$ |

- **Why corporates like them:** Hull's treasurer receives A\$100 million spread evenly over a year. An average price put guarantees the *average* realized rate and is cheaper than a strip of regular puts.
- **Average strike** options guarantee that the average price *paid* is not above the final price (call), or that the average price *received* is not below it (put).

### 14.2 Exact benchmark: the geometric average
The geometric average of a GBM is exactly lognormal. For continuous averaging over $[0,T]$ the option is a regular option with
$$\boxed{\sigma_A=\frac{\sigma}{\sqrt3},\qquad b_A=\frac12\left(r-q-\frac{\sigma^2}{6}\right)}$$
where $b_A$ replaces $r-q$ as the growth rate (use yield $q_A=r-b_A$).

**Proof.** $\ln G=\ln S_0+\frac1T\int_0^T(\nu t+\sigma W_t)\,dt$ with $\nu=r-q-\sigma^2/2$. The mean of the integral term is $\nu T/2$. Since $\int_0^TW_t\,dt\sim N(0,T^3/3)$, the variance is $\sigma^2T/3=\sigma_A^2T$. Then
$$\hat{\mathbb E}[G]=S_0\exp\!\left(\frac{\nu T}2+\frac{\sigma^2T}6\right)=S_0\exp\!\left(\frac T2\Big(r-q-\frac{\sigma^2}6\Big)\right)\quad∎$$

The $1/\sqrt3$ is the central intuition: averaging removes two-thirds of the *variance*, about 42% of the volatility.

### 14.3 Arithmetic average: moment matching (Turnbull–Wakeman)
Fit a lognormal to the first two moments and use Black's model with
$$F_0=M_1\tag{26.3}$$
$$\sigma_{B}^2=\frac1T\ln\!\left(\frac{M_2}{M_1^2}\right)\tag{26.4}$$

**Continuous averaging:**
$$M_1=\frac{e^{(r-q)T}-1}{(r-q)T}S_0$$
$$M_2=\frac{2e^{[2(r-q)+\sigma^2]T}S_0^2}{(r-q+\sigma^2)(2r-2q+\sigma^2)T^2}+\frac{2S_0^2}{(r-q)T^2}\left(\frac1{2(r-q)+\sigma^2}-\frac{e^{(r-q)T}}{r-q+\sigma^2}\right)$$

**Discrete observations at $T_1<\dots<T_m$:**
$$M_1=\frac1m\sum_{i=1}^mF_i,\qquad M_2=\frac1{m^2}\left(\sum_{i=1}^mF_i^2e^{\sigma_i^2T_i}+2\sum_{j=1}^m\sum_{i=1}^{j-1}F_iF_je^{\sigma_i^2T_i}\right)$$
The cross term uses the *earlier* time because $\text{Cov}(W_{T_i},W_{T_j})=\min(T_i,T_j)$.

### 14.4 Example 26.3
$S_0=K=50$, $r=10\%$, $q=0$, $\sigma=40\%$, $T=1$:
- $M_1=52.59$, $M_2=2{,}922.76$, so $\sigma_B=23.54\%$ (compare $0.4/\sqrt3=23.09\%$)
- **Average price call = 5.62** (a regular call is worth 10.16)

| Observations | 12 | 52 | 250 | Continuous |
|---|---|---|---|---|
| Value | 6.00 | 5.70 | 5.63 | 5.62 |

**How good is the approximation?** A 400,000-path Monte Carlo with a geometric control variate gives 5.579 (standard error 0.0007) for 250 observations, against 5.635 from moment matching. The approximation is about 1% high at 40% volatility. The exact continuous geometric call is 5.1345, a lower bound for the arithmetic call.

### 14.5 Seasoned Asian options
With time $t_1$ elapsed at average $\bar S$ and $t_2$ remaining:
$$\text{payoff}=\frac{t_2}{t_1+t_2}\max(S_{ave}-K^*,0),\qquad K^*=\frac{t_1+t_2}{t_2}K-\frac{t_1}{t_2}\bar S$$
- **$K^*>0$:** value a new option with strike $K^*$ and multiply by $t_2/(t_1+t_2)$.
- **$K^*<0$:** exercise is certain. It is a forward: $\dfrac{t_2}{t_1+t_2}\big[M_1e^{-rt_2}-K^*e^{-rt_2}\big]$.

**Example.** The Example 26.3 option after 3 months with $\bar S=55$ and $S=50$: $K^*=\frac{50-0.25\times55}{0.75}=48.33$. A new 9-month option is worth 5.6536, so the value is $0.75\times5.6536=$ **4.2402**.

### 14.6 Average strike options
Treat $S_{ave}$ as lognormal and use the Margrabe formula (26.5). For continuous averaging the extra input is
$$\hat{\mathbb E}[S_TS_{ave}]=F_TS_0\,\frac{e^{(r-q+\sigma^2)T}-1}{(r-q+\sigma^2)T}$$
giving a log-covariance $\ln\frac{\hat{\mathbb E}[S_TS_{ave}]}{F_TM_1}$. For Example 26.3 data the correlation is 0.875, the spread volatility is 22.50%, the average strike **call is worth 5.68** and the **put 3.27**. Monte Carlo with 250 observations gives 5.71 for the call (s.e. 0.015).

---
## 15. Section 26.14 — Options to Exchange One Asset for Another

Give up asset $U$ and receive asset $V$: payoff $\max(V_T-U_T,0)$.

### 15.1 Margrabe's formula
$$\boxed{V_0e^{-q_VT}N(d_1)-U_0e^{-q_UT}N(d_2)}\tag{26.5}$$
$$d_1=\frac{\ln(V_0/U_0)+(q_U-q_V+\hat\sigma^2/2)T}{\hat\sigma\sqrt T},\quad d_2=d_1-\hat\sigma\sqrt T,\quad\hat\sigma=\sqrt{\sigma_U^2+\sigma_V^2-2\rho\sigma_U\sigma_V}$$

### 15.2 Why $r$ disappears
Use $U$ (with its yield reinvested) as numeraire. The payoff in units of $U$ is $\max(V_T/U_T-1,0)$, and $V/U$ has volatility $\hat\sigma$. The option is therefore
> $U_0$ call options on an asset worth $V/U$, with strike 1, "risk-free rate" $q_U$ and "dividend yield" $q_V$.

Hull's intuition: raising $r$ raises both risk-neutral growth rates, and the higher discount rate offsets this exactly. Chapter 28 gives the proof.

**Symmetry.** With $V$ as numeraire, the same option is $V_0$ puts on $U/V$ with strike 1.

**American version (Rubinstein):** $U_0$ American calls on $V/U$ with the same substitutions, valued on a one-dimensional binomial tree.

### 15.3 Worked example
$V_0=100$, $U_0=95$, $\sigma_V=30\%$, $\sigma_U=20\%$, $\rho=0.5$, $q_V=2\%$, $q_U=1\%$, $T=1$: $\hat\sigma=26.46\%$ and the value is **12.2120**.

| $\rho$ | −0.5 | 0 | 0.5 | 0.9 |
|---|---|---|---|---|
| $\hat\sigma$ | 43.59% | 36.06% | 26.46% | 14.83% |
| Value | 18.62 | 15.81 | 12.21 | 7.88 |

An exchange option is **short correlation**.

### 15.4 Better-of and worse-of
$$\max(U_T,V_T)=U_T+\max(V_T-U_T,0),\qquad\min(U_T,V_T)=V_T-\max(V_T-U_T,0)$$
In the example: better-of $=95e^{-0.01}+12.2120=106.27$; worse-of $=100e^{-0.02}-12.2120=85.81$.

---

## 16. Section 26.15 — Options Involving Several Assets

Options on two or more risky assets are often called **rainbow options**. Hull's exchange-traded example is the CBOT bond futures contract, where the short's *cheapest-to-deliver* choice is an option on many bonds.

### 16.1 Basket options
Payoff on a portfolio value $B_T=\sum_iS_{i,T}$, with weights absorbed into the $S_i$.

**Method 1:** Monte Carlo with correlated GBMs (Cholesky factorization).
**Method 2:** moment matching with (26.3), (26.4) and
$$M_1=\sum_{i=1}^nF_i,\qquad M_2=\sum_{i=1}^n\sum_{j=1}^nF_iF_je^{\rho_{ij}\sigma_i\sigma_jT}$$

**Worked example.** Three equally weighted non-dividend stocks at 100, volatilities 20%, 30%, 40%, $r=5\%$, $T=1$, $K=100$:

| $\rho$ | Basket vol $\sigma_B$ | Moment matching | Monte Carlo (s.e.) | Best-of call | Worst-of call |
|---|---|---|---|---|---|
| 0.0 | 18.36% | 9.836 | 9.717 (0.014) | 32.89 | 1.30 |
| 0.5 | 24.88% | 12.290 | 12.210 (0.019) | 27.52 | 4.01 |
| 0.9 | 29.13% | 13.900 | 13.812 (0.022) | 21.34 | 8.05 |

- The average of the three individual calls is 14.23. A basket call never costs more than the matching basket of calls, because $\max$ is convex.
- Moment matching is about 1% high here.

### 16.2 The sign of correlation exposure
| Option (long) | Correlation exposure |
|---|---|
| Basket call or put | **Long** (basket variance rises with $\rho$) |
| Exchange / spread | **Short** |
| Best-of call | **Short** (dispersion helps) |
| Worst-of call | **Long** |
| Worst-of put | **Short** |

The seller of retail autocallable notes linked to the worst of several stocks is long a worst-of put, so the desk accumulates a large *short* correlation position. It loses when correlations jump toward 1, as they tend to in a crisis.

### 16.3 Two-asset min/max options (Stulz 1982)
A call on the minimum with strike $K$, writing $\sigma^2=\sigma_1^2+\sigma_2^2-2\rho\sigma_1\sigma_2$ and $\gamma_i=\frac{\ln(S_i/K)+(r-q_i-\sigma_i^2/2)T}{\sigma_i\sqrt T}$:
$$\begin{aligned}c_{\min}={}&S_1e^{-q_1T}M\!\Big(\gamma_1+\sigma_1\sqrt T,\tfrac{\ln(S_2/S_1)+(q_1-q_2-\sigma^2/2)T}{\sigma\sqrt T};\tfrac{\rho\sigma_2-\sigma_1}{\sigma}\Big)\\&+S_2e^{-q_2T}M\!\Big(\gamma_2+\sigma_2\sqrt T,\tfrac{\ln(S_1/S_2)+(q_2-q_1-\sigma^2/2)T}{\sigma\sqrt T};\tfrac{\rho\sigma_1-\sigma_2}{\sigma}\Big)-Ke^{-rT}M(\gamma_1,\gamma_2;\rho)\end{aligned}$$
Then $c_{\max}=c(S_1)+c(S_2)-c_{\min}$, since $\{\max,\min\}$ is just a relabeling of the two assets.

**Check** on the assets of Section 15.3 with $K=100$, $r=5\%$: $c_{\min}=4.1406$ (Monte Carlo 4.1406) and $c_{\max}=13.0203+7.0124-4.1406=15.8921$ (Monte Carlo 15.896).

---

## 17. Section 26.16 — Volatility and Variance Swaps

### 17.1 Contracts
**Realized volatility** from $n$ daily observations, with the mean return assumed to be zero:
$$\bar\sigma=\sqrt{\frac{252}{n-2}\sum_{i=1}^{n-1}\left[\ln\frac{S_{i+1}}{S_i}\right]^2}$$
(sometimes $n-1$ replaces $n-2$).

| | Volatility swap | Variance swap |
|---|---|---|
| Payoff to payer of fixed | $L_{vol}(\bar\sigma-\sigma_K)$ | $L_{var}(\bar V-V_K)$, $\bar V=\bar\sigma^2$ |
| Replication | Needs a model for the variance of $\bar V$ | **Static options portfolio** + dynamic delta hedge |
| Profile in $\bar\sigma$ | Linear | Convex |

**Notional convention:** $L_{var}=\dfrac{L_{vol}}{2\sigma_K}$, so the two have equal sensitivity to volatility at $\bar\sigma=\sigma_K$.

### 17.2 Model-free expected variance
For any $S^*$,
$$\boxed{\hat{\mathbb E}(\bar V)=\frac2T\ln\frac{F_0}{S^*}-\frac2T\left[\frac{F_0}{S^*}-1\right]+\frac2T\left[\int_0^{S^*}\frac{e^{rT}p(K)}{K^2}dK+\int_{S^*}^\infty\frac{e^{rT}c(K)}{K^2}dK\right]}\tag{26.6}$$

**Derivation.**
1. Assume $dS=(r-q)S\,dt+\sigma_tS\,dW$ with *any* volatility process, but no jumps. By Itô's lemma
$$\frac{dS}{S}-d\ln S=\tfrac12\sigma_t^2\,dt$$
2. Integrate: $\bar V=\frac1T\int_0^T\sigma_t^2dt=\frac2T\left[\int_0^T\frac{dS}{S}-\ln\frac{S_T}{S_0}\right]$. This holds path by path. The integral is a trading strategy that always holds $1/S_t$ units of the asset (a constant dollar amount). The second part is a short **log contract**.
3. Take expectations: $\hat{\mathbb E}\int dS/S=(r-q)T=\ln(F_0/S_0)$, so
$$\hat{\mathbb E}(\bar V)=\frac2T\left[\ln\frac{F_0}{S^*}-\hat{\mathbb E}\ln\frac{S_T}{S^*}\right]$$
4. Decompose the log payoff exactly:
$$-\ln\frac{S_T}{S^*}=-\frac{S_T-S^*}{S^*}+\int_0^{S^*}\frac{\max(K-S_T,0)}{K^2}dK+\int_{S^*}^\infty\frac{\max(S_T-K,0)}{K^2}dK$$
5. Take expectations and substitute: this is (26.6). ∎

**Why $1/K^2$?** An option's dollar gamma peaks at a level proportional to its strike. Weighting by $1/K^2$ makes the strip's **dollar gamma independent of $S$**, so its P&L depends on realized variance and not on where the asset goes.

**Swap value:**
$$L_{var}\big[\hat{\mathbb E}(\bar V)-V_K\big]e^{-rT}\tag{26.7}$$

### 17.3 Discretization
Set $S^*$ to the first strike below $F_0$ and approximate the integrals:
$$\sum_{i=1}^n\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i)\tag{26.8}$$
- $\Delta K_i=\tfrac12(K_{i+1}-K_{i-1})$ in the interior; $\Delta K_1=K_2-K_1$; $\Delta K_n=K_n-K_{n-1}$.
- $Q(K_i)$ is the put price if $K_i<S^*$, the call price if $K_i>S^*$, and the average of the two at $S^*$.

### 17.4 Example 26.4 — a variance swap
3 months; $S_0=1{,}020$, $r=4\%$, $q=1\%$, $V_K=0.045$, $L_{var}=\$100$ million. $F_0=1{,}020e^{0.0075}=1{,}027.68$, $S^*=1{,}000$, $\Delta K_i=50$.

| $K$ | 800 | 850 | 900 | 950 | 1,000 | 1,050 | 1,100 | 1,150 | 1,200 |
|---|---|---|---|---|---|---|---|---|---|
| Vol | 29% | 28% | 27% | 26% | 25% | 24% | 23% | 22% | 21% |
| $Q$ | 2.22 | 5.22 | 11.05 | 21.27 | 51.21 | 38.94 | 20.69 | 9.44 | 3.57 |

- $\sum\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i)=0.008139$
- $\hat{\mathbb E}(\bar V)=8\ln(1.02768)-8(0.02768)+8(0.008139)=$ **0.0621**
- Value $=100\,(0.0621-0.045)e^{-0.01}=$ **\$1.69 million**

**Discretization check.** The answer uses only nine strikes. With a 5-point grid from 400 to 1,800 (flat volatility beyond the quoted strikes), $\hat{\mathbb E}(\bar V)=0.0615$. With a 5-point grid over the quoted range only, it is 0.0595. The coarse grid *overstates* the integrals and the truncation *understates* them; here the errors largely cancel.

### 17.5 Valuing a volatility swap
Expand $\sqrt{\bar V}$ to second order around $\hat{\mathbb E}(\bar V)$ and take expectations:
$$\hat{\mathbb E}(\bar\sigma)\approx\sqrt{\hat{\mathbb E}(\bar V)}\left\{1-\frac18\frac{\text{var}(\bar V)}{\hat{\mathbb E}(\bar V)^2}\right\}\tag{26.9}$$
which is the same as $\sqrt{\hat{\mathbb E}(\bar V)}-\dfrac{\text{var}(\bar V)}{8\,\hat{\mathbb E}(\bar V)^{3/2}}$. By Jensen's inequality the fair volatility strike lies **below** the square root of the fair variance strike.

**Value:** $L_{vol}\big[\hat{\mathbb E}(\bar\sigma)-\sigma_K\big]e^{-rT}$.

**Example 26.5.** Standard deviation of $\bar V$ is 0.01, so $\text{var}(\bar V)=0.0001$:
$$\hat{\mathbb E}(\bar\sigma)=\sqrt{0.0621}\left(1-\tfrac18\times\tfrac{0.0001}{0.0621^2}\right)=0.2484$$
$$\text{Value}=100\,(0.2484-0.23)e^{-0.01}=\$1.82\text{ million}$$

### 17.6 The VIX index
Approximate $\ln\frac{F_0}{S^*}\approx\left(\frac{F_0}{S^*}-1\right)-\frac12\left(\frac{F_0}{S^*}-1\right)^2$ in (26.6). The linear terms cancel:
$$\boxed{\hat{\mathbb E}(\bar V)T=-\left(\frac{F_0}{S^*}-1\right)^2+2\sum_{i=1}^n\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i)}\tag{26.10}$$

**Procedure (since 2004):**
1. Compute $\hat{\mathbb E}(\bar V)T$ for traded maturities just below and just above 30 days.
2. Interpolate to 30 days.
3. Multiply by $365/30$ and take the square root (quoted in percentage points).

On Example 26.4's data, (26.10) gives a volatility of 24.91% against 24.92% from (26.6), so the log approximation is harmless.

> **VIX is a variance-swap rate, not an at-the-money volatility.** Here it is 24.9% while the 1,050-strike volatility is 24%. The skew is what puts it higher.

---

## 18. Section 26.17 — Static Options Replication

### 18.1 Business Snapshot 26.1 — is delta hedging easier or harder for exotics?
| | Average price option | Barrier option |
|---|---|---|
| Uncertainty over time | Falls: more of the average is known | Stays until expiry or a hit |
| Delta near the end | Approaches **zero** | **Discontinuous** at the barrier |
| Verdict | **Easier** than vanilla | **Harder** than vanilla |

Hull's barrier example is a down-and-out currency call when the exchange rate is 0.0005 above the barrier. The option may soon be worthless or may prove quite valuable.

**The Asian claim in numbers** (Example 26.3 option, at the money, average to date also 50):

| Time elapsed | Asian delta | Asian gamma | Vanilla gamma |
|---|---|---|---|
| 0% | 0.600 | 0.0305 | 0.0180 |
| 50% | 0.289 | 0.0230 | 0.0268 |
| 90% | 0.054 | 0.0108 | 0.0624 |
| 99% | 0.005 | 0.0034 | 0.1993 |

The Asian option starts with *more* gamma than the vanilla (its effective volatility is lower) but its gamma dies away. The vanilla's explodes.

### 18.2 The principle
> If two portfolios are worth the same on a boundary in $(S,t)$ space, they are worth the same at every interior point.

This is uniqueness of the solution to the BSM equation. So find traded options that match the exotic on a convenient boundary, and **short** that portfolio to hedge.

### 18.3 Hull's example: a 9-month up-and-out call
$S_0=50$, $K=50$, $H=60$, $r=10\%$, $\sigma=30\%$, $q=0$. The boundary values are
$$f(S,0.75)=\max(S-50,0)\ \text{for }S<60,\qquad f(60,t)=0\ \text{for }0\le t\le0.75$$

```
  S
 60 |----o--------o--------o--------+   f(60,t) = 0, matched at o
    |  t=0      t=0.25   t=0.50     |
    |   (D)       (C)      (B)      |   f(S,0.75) = max(S-50,0)
 50 | S0                            |   matched by option A
    |                               |
    +--------+--------+--------+----+--> t
    0       0.25     0.50     0.75
```

**Algorithm (work backward):**
1. **Option A** (strike 50, 9 months) matches the terminal boundary below 60.
2. **Option B** (strike 60, 9 months) is worthless at $T$ for $S<60$, so it does not disturb step 1. At $(60,\,0.5)$, A is worth 11.54 and B is worth 4.33. Position: $-11.54/4.33=-2.66$.
3. **Option C** (strike 60, 6 months) at $(60,\,0.25)$: A and B are worth $13.22-2.66\times6.54=-4.21$. Position: $4.21/4.33=0.97$.
4. **Option D** (strike 60, 3 months) at $(60,\,0)$: position 0.28.

**Table 26.1 (recomputed):**

| Option | Strike | Maturity | Position | Initial value |
|---|---|---|---|---|
| A | 50 | 0.75 | 1.00 | +6.99 |
| B | 60 | 0.75 | −2.66 | −8.22 |
| C | 60 | 0.50 | 0.97 | +1.78 |
| D | 60 | 0.25 | 0.28 | +0.17 |
| **Total** | | | | **0.73** |

(Hull prints −8.21 for option B; the unrounded value is −8.218. The total is the same.)

**Convergence to the analytic value of 0.31:**

| Points matched on $S=60$ | 3 | 18 | 100 | 1,000 | Exact |
|---|---|---|---|---|---|
| Portfolio value | 0.73 | 0.38 | 0.32 | 0.315 | 0.314 |

Convergence is slow because the target is *discontinuous* at the corner $(60,\,0.75)$: the payoff is nearly 10 just below the barrier and 0 on it.

### 18.4 Using the hedge
- **Shorting** the replicating portfolio hedges a long position in the exotic. A desk that has *sold* the exotic buys the portfolio.
- Hold it until maturity or until the barrier is reached, **whichever comes first**. When the barrier is hit, unwind immediately and set up a new hedge if one is needed.
- **Advantages:** no frequent rebalancing; wide applicability; free choice of boundary and instruments.

### 18.5 What it does *not* protect against
- **Between matching points the hedge leaks.** In the three-point hedge the portfolio at $S=60$ is worth 0.57 at $t=0.375$, 2.26 at $t=0.6$ and 5.58 at $t=0.7$, instead of zero.
- **The hedge is static in $S$ and $t$, not in volatility.** The positions were computed at $\sigma=30\%$. The barrier option's vega at $S=50$ is $-2.7$ but the static portfolio's is about $-14.6$, whether 3 or 300 points are matched. Refining the grid does not fix this: it is a change in the model's parameters, and the weights are wrong for any other volatility.
- **Unwind risk.** Zero value at the barrier assumes the options can be sold at model prices, at the skew prevailing on that day, with no gap through the barrier.

---
## 19. Advanced Extensions

### 19.1 Barrier Prices from Girsanov and the Reflection Principle

**Goal:** prove Hull's $c_{di}$ formula ($H\le K$) from first principles.

Let $X_t=\ln(S_t/S_0)=\nu t+\sigma W_t$ with $\nu=r-q-\sigma^2/2$, let $m_T=\min_{0\le t\le T}X_t$ and $b=\ln(H/S_0)<0$.

**Step 1 — reflection with zero drift.** Let $Y_t=\sigma B_t$ with $B$ a Brownian motion. Reflect the path about $b$ after its first hitting time $\tau_b$. By the strong Markov property the reflected path is equally likely. For $x\ge b$, a path that hits $b$ and ends at $x$ corresponds one-to-one with a path ending at $2b-x\le b$. Such a path has necessarily hit $b$, so
$$P(Y_T\in dx,\ m_T\le b)=P(Y_T\in 2b-dx)=\frac{1}{\sigma\sqrt T}\,n\!\left(\frac{x-2b}{\sigma\sqrt T}\right)dx$$

**Step 2 — restore the drift with Girsanov.** The density of the drifted law relative to the driftless one, on paths ending at $x$, is
$$\exp\!\left(\frac{\nu x}{\sigma^2}-\frac{\nu^2T}{2\sigma^2}\right)$$
It depends only on the *endpoint*. Multiply and complete the square:
$$\boxed{P(X_T\in dx,\ m_T\le b)=e^{2\nu b/\sigma^2}\,\frac1{\sigma\sqrt T}\,n\!\left(\frac{x-2b-\nu T}{\sigma\sqrt T}\right)dx,\qquad x\ge b}$$
In words: the density of a process with the same drift **started at $2b$**, times $e^{2\nu b/\sigma^2}=(H/S_0)^{2\nu/\sigma^2}$.

**Step 3 — price.** If $H\le K$, the payoff is nonzero only for $x>\ln(K/S_0)\ge b$, so Step 2 applies on the whole region of integration. Starting at $X=2b$ means starting at an asset price of $S_0e^{2b}=H^2/S_0$. Therefore
$$\boxed{c_{di}(S_0)=\left(\frac H{S_0}\right)^{2\nu/\sigma^2}c_{BS}\!\left(\frac{H^2}{S_0},K,T\right)}$$

**Step 4 — match Hull.** Since $2\nu/\sigma^2=2\lambda-2$, the first BSM term is
$$\left(\tfrac{H}{S_0}\right)^{2\lambda-2}\frac{H^2}{S_0}e^{-qT}N(y)=S_0e^{-qT}\left(\tfrac{H}{S_0}\right)^{2\lambda}N(y),\qquad y=\frac{\ln[H^2/(S_0K)]}{\sigma\sqrt T}+\lambda\sigma\sqrt T$$
and the second is $Ke^{-rT}(H/S_0)^{2\lambda-2}N(y-\sigma\sqrt T)$. This is Hull's formula exactly. ∎

**Remarks**
- **Numerical check:** with $S_0=K=100$, $H=90$ and the Section 10.4 data, both forms give 1.0594.
- **Other cases.** For $H>K$ split the payoff region at $H$: below the barrier every path has hit it, so the ordinary density applies there, and the reflected density applies above. This produces the $x_1$ and $y_1$ terms.
- **Hitting probability.** Integrate Step 2 over $x\ge b$ and add $P(X_T<b)$ to get $P(\text{hit})$ in Section 10.6.
- **Static hedge.** When $r=q$, $2\nu/\sigma^2=-1$ and $c_{di}(S)=\frac SHc_{BS}(H^2/S,K)$. By put–call symmetry this equals $\frac KH$ puts with strike $H^2/K$. A down-and-in call is then hedged by holding those puts and swapping them for a call at the barrier, at zero cost. This is the Carr–Ellis–Gupta result.

### 19.2 Perpetual American ODE and the Smooth-Pasting Proof

**Problem.** Find $V(S)$ and $H$ such that
$$\tfrac12\sigma^2S^2V''+(r-q)SV'-rV=0\ (0<S<H),\quad V(0)=0,\quad V(H)=H-K,\quad V'(H)=1$$

**Solution.** This is a Cauchy–Euler equation, so try $V=AS^h$:
$$\tfrac12\sigma^2h(h-1)+(r-q)h-r=0\ \Rightarrow\ h_{1,2}=\frac{-(r-q-\sigma^2/2)\pm\sqrt{(r-q-\sigma^2/2)^2+2\sigma^2r}}{\sigma^2}$$
1. The product of the roots is $-2r/\sigma^2<0$, so one is positive ($h_1$) and one negative ($h_2$). $V(0)=0$ rules out $h_2$.
2. Value matching: $AH^{h_1}=H-K$.
3. Smooth pasting: $Ah_1H^{h_1-1}=1$.
4. Divide step 2 by step 3: $\dfrac{H}{h_1}=H-K$, so $H_c=\dfrac{h_1}{h_1-1}K$.
5. Then $H_c-K=\dfrac{K}{h_1-1}$ and $V=\dfrac K{h_1-1}\left(\dfrac{h_1-1}{h_1}\dfrac SK\right)^{h_1}$. ∎

(In Hull's notation $h_1=\alpha_1$ and $h_2=-\alpha_2$.)

**Why smooth pasting is the same as optimality.** For an arbitrary $H$ let $g(H)=(H-K)H^{-h_1}$, so that $V=g(H)S^{h_1}$. Then
$$g'(H)=H^{-h_1}\left[1-\frac{h_1(H-K)}{H}\right]=H^{-h_1}\big[1-V'(H^-)\big]$$
So $g'(H)=0$ if and only if $V'(H)=1$. Hull's "maximize over $H$" and the smooth-pasting condition are the same equation.

**Verification that it is optimal among all stopping rules** ($q>0$):
1. **$V\ge S-K$.** $V$ is convex and tangent to the line $S-K$ at $H_c$, so it lies above it.
2. **$e^{-rt}V(S_t)$ is a supermartingale.** Its drift is zero for $S<H_c$. For $S>H_c$, $V=S-K$ and the drift is $(r-q)S-r(S-K)=rK-qS$, which is negative because $H_c\ge rK/q$.
3. Hence $V(S)\ge\hat{\mathbb E}[e^{-r\tau}(S_\tau-K)^+]$ for every stopping time $\tau$, with equality for "stop at $H_c$." ∎

Point 2 also gives a useful bound: a holder never exercises a call unless the dividend income $qS$ exceeds the interest $rK$. In the Section 3.4 example, $rK/q=166.7$ and $H_1=318.5$.

### 19.3 Variance Swap Replication and the Jump Error

**Continuous paths.** From Section 17.2 with $F_t$ the forward price (a martingale), $d\ln F=\frac{dF}F-\frac12\sigma_t^2dt$. Since $\hat{\mathbb E}\int dF/F=0$ and $\hat{\mathbb E}[S_T-F_0]=0$,
$$\boxed{\frac2T\,\hat{\mathbb E}\!\left[\frac{S_T-F_0}{F_0}-\ln\frac{S_T}{F_0}\right]=\frac1T\,\hat{\mathbb E}\!\left[\int_0^T\sigma_t^2dt\right]}$$
The first term has zero expectation. It is included because it makes the payoff non-negative and equal to the strip of out-of-the-money options with $S^*=F_0$. ∎

**With jumps.** Suppose $F$ jumps by a simple return $J$, so the log return is $x=\ln(1+J)$. The replicating portfolio (a log contract plus the $1/F$ delta hedge) earns $2(J-x)=2(e^x-1-x)$. The swap pays $x^2$ if realized variance uses log returns, or $J^2$ if it uses simple returns:

$$\text{log definition: }2(e^x-1-x)-x^2=\frac{x^3}{3}+\frac{x^4}{12}+\cdots$$
$$\text{simple definition: }2\big(J-\ln(1+J)\big)-J^2=-\frac{2J^3}{3}+\frac{J^4}{2}-\cdots$$

The error is **cubic** in the jump. The quadratic terms cancel, which is why the replication is so robust.

| Jump $J$ | Hedge earns | Swap owes, log ($x^2$) | Error (log) | Error (simple) |
|---|---|---|---|---|
| −20% | 0.046287 | 0.049793 | −0.003506 | +0.006287 |
| −10% | 0.010721 | 0.011101 | −0.000380 | +0.000721 |
| −5% | 0.002587 | 0.002631 | −0.000044 | +0.000087 |
| +5% | 0.002420 | 0.002380 | +0.000039 | −0.000080 |
| +10% | 0.009380 | 0.009084 | +0.000296 | −0.000620 |

(Entries are not annualized; divide by $T$ for the effect on $\bar V$.)

**Conclusion.** The *sign* depends on the return definition. With the standard log definition, a dealer who is short variance and long the strip **loses** on down jumps.

**Expected effect in a Merton model.** With diffusion volatility 20%, jump intensity $\lambda_J=0.5$, mean log jump $-15\%$ and standard deviation 10%, the true expected variance is $0.04+0.5(0.15^2+0.1^2)=0.05625$ (23.72%). The option strip gives 0.05502 (23.46%), a shortfall of 0.00123. The cubic term alone predicts 0.00131.

**Other practical errors:** strike truncation (Section 17.4), discrete strikes, and daily rather than continuous sampling. Single-stock variance swaps have typically carried a cap on realized variance, because the seller's loss is otherwise unbounded.

### 19.4 Smile Sensitivity: Vanna–Volga, Forward Skew and Model Risk

**The problem.** A vanilla has one strike and so one implied volatility. An exotic depends on many strikes and dates, and there is no single "right" volatility for the BSM exotic formula.

**(a) Digitals: a pure skew effect.** Differentiating $c(K,\sigma(K))$:
$$\text{CoN}_{Q=1}=-\frac{dc}{dK}=e^{-rT}N(d_2)-\underbrace{\frac{\partial c}{\partial\sigma}}_{\text{vega}}\frac{\partial\sigma}{\partial K}$$
A downward-sloping skew makes a digital call worth *more* than its flat-volatility value.

**(b) A controlled experiment.** Generate a market from the Heston model ($v_0=\theta=0.04$, $\kappa=2$, vol of vol 0.5, $\rho=-0.7$, $S_0=100$, $r=5\%$, $q=2\%$, $T=0.5$). The implied volatilities are 23.7% at 85, 18.9% at 100 and 14.5% at 120. Then compare true model prices with BSM formulas:

| Product ($K=100$) | True (Heston) | BSM at $\sigma(K)$ | BSM at $\sigma(H)$ |
|---|---|---|---|
| Digital call, $Q=1$ | 0.594 | 0.505 | — |
| Digital call with skew correction (a) | 0.594 | **0.593** | — |
| Up-and-out call, $H=120$ | **4.28** | 2.30 | 3.02 |
| Down-and-out call, $H=85$ | **5.82** | 5.96 | 7.14 |
| Down-and-out put, $H=85$ | **0.73** | 1.51 | 1.05 |

(Monte Carlo with 150,000 paths and a Brownian-bridge barrier correction; standard errors at most 0.02.)

- The digital is fixed by the *static* skew, because it depends only on the distribution of $S_T$.
- For the reverse barriers **neither** volatility comes close. The true value is not even between the two BSM values.
- The down-and-out call has little value near its barrier, so BSM at $\sigma(K)$ is only 2% off.

**(c) Vanna–volga.** A quick correction popular in FX. Hedge the exotic's vega, vanna ($\partial^2V/\partial S\partial\sigma$) and volga ($\partial^2V/\partial\sigma^2$) with three liquid vanillas (at the money, 25-delta call, 25-delta put), and add the smile cost of that hedge:
$$V^{VV}=V^{BS}(\sigma_{ATM})+p\sum_{i=1}^3x_i\left[C_i^{mkt}-C_i^{BS}(\sigma_{ATM})\right]$$
The $x_i$ match the three Greeks. For barriers, the adjustment is scaled by a factor $p$ linked to the survival probability, because the hedge is needed only while the option is alive. It is an interpolation rule, not an arbitrage-free model.

**(d) Matching vanillas is not enough.** Vanilla prices at all strikes and maturities fix every *marginal* distribution of $S_t$, but not the *joint* distribution across dates.

| Model (Chapter 27) | Fits today's surface? | Forward skew | Consequence |
|---|---|---|---|
| **Local volatility** (IVF) | Exactly | **Flattens** with time | Tends to underprice forward-skew products such as cliquets |
| **Stochastic volatility** (Heston) | Approximately | Roughly stationary | More realistic cliquet prices |
| **Local–stochastic mix** | Exactly | Tunable | Common desk standard; calibrated to one-touch or barrier quotes |

**Cliquet illustration in the same Heston market.** For the $[-3\%,+5\%]$ leg covering months 3 to 6, the forward-start implied volatilities are 19.3% (97% strike), 17.9% (100%) and 16.5% (105%). The true value today is 0.01272. BSM at the flat forward at-the-money volatility gives 0.00767, which is **40% too low**.

**(e) Compound options** depend on the implied volatility that will prevail at $T_1$ for the inner option. This is a forward-volatility and vol-of-vol exposure that constant-volatility Geske formulas ignore.

### 19.5 Overhedging Digitals and Barriers

**(a) The digital problem.** The delta of a cash-or-nothing call is
$$\Delta=Qe^{-rT}\frac{n(d_2)}{S\sigma\sqrt T}\ \xrightarrow{T\to0}\ \infty\ \text{at }S=K$$
For Hull's \$1 million digital struck at \$20 ($\sigma=30\%$, $r=5\%$):

| Time to expiry | Peak delta (shares) | Peak absolute gamma (shares per \$1) |
|---|---|---|
| 30 days | 0.23 million | 0.09 million |
| 5 days | 0.57 million | 0.51 million |
| 1 day | 1.27 million | 2.49 million |
| 6 hours | 2.54 million | 9.89 million |

At 6 hours the hedge is \$51 million of stock for a \$1 million payoff, and it reverses if the price moves by a few cents.

**(b) The fix: a call spread.** A desk that sells the digital books and hedges it as
$$\frac Qw\big[c(K-w)-c(K)\big]\ \ge\ \text{digital payoff for every }S_T$$
This is a **super-replication**, so the desk can never lose at expiry on the smoothed position. The delta can never exceed $Q/w$. The extra premium is the cost of the overhedge:

| Width $w$ | Call spread price, 30 days | Extra over fair value (\$499,848) | Delta cap $Q/w$ |
|---|---|---|---|
| \$0.05 | \$505,626 | 1.2% | 20 million |
| \$0.10 | \$511,411 | 2.3% | 10 million |
| \$0.25 | \$528,782 | 5.8% | 4 million |
| \$0.50 | \$557,635 | 11.6% | **2 million** |

The cap only helps if it binds. With a cap of 4 million shares the peak delta at 6 hours is still 2.31 million. The desk chooses $w$ so that $Q/w$ is a tradable fraction of daily volume.

**(c) Reverse barriers: shift the barrier.** Near the barrier an up-and-out call falls from nearly $H-K$ to zero over a tiny price range. Take Hull's option ($K=50$, $H=60$, $\sigma=30\%$, $r=10\%$):

| Two days to expiry, $S$ | Value, $H=60$ | Delta | Value, booked at $H=61$ | Delta |
|---|---|---|---|---|
| 58 | 6.73 | −0.94 | 7.77 | +0.48 |
| 59 | 4.48 | −3.56 | 7.53 | −1.18 |
| 59.9 | 0.49 | **−4.92** | 5.33 | −3.70 |

A desk short this option must hold a delta of −4.92 per option just below 60, meaning it is short stock. When the barrier trades, the option disappears and the desk must **buy the stock back into a rising market**. Booking the barrier at 61:
- still leaves positive book value at 60, which pays for the unwind;
- moves the worst of the delta to beyond the contractual barrier;
- costs the client more: at inception the value rises from 0.314 to 0.424 (or 0.366 with a shift to 60.5).

**(d) Sizing the shift.** Common considerations are:
- expected slippage: about |delta at the barrier| × position ÷ market depth;
- gap risk overnight, scaled by $\sigma\sqrt{\Delta t}$;
- the discrete-monitoring shift $0.5826\,\sigma\sqrt{\Delta t}$, which has the **same direction** for a reverse knock-out. Do not count it twice.

**(e) Direction rule.** Always shift so that the booked product is worth **more** than the contract to the party the desk has sold to. For a short knock-out, move the barrier further away. For a short knock-in, move it closer.

---
## 20. Complete Worked Solutions to All Practice Questions (26.1–26.35)

*Problem statements are paraphrased. All numbers were computed in Python from the formulas in this guide. Where Hull asks for DerivaGem, the same formulas were coded directly; notes flag anything that depends on the workbook itself.*

---

### Question 26.1
**Problem:** Explain the difference between a forward start option and a chooser option.

**Solution:**
- **Forward start:** paid for now, starts at $T_1$. The *type* (call or put) is fixed today. The *strike* is unknown and is set at $T_1$, usually at the money.
- **Chooser:** the *strike* is fixed today. The *type* is unknown, and the holder decides at $T_1$ whether it is a call or a put.

A forward start holder makes no decision at $T_1$; a chooser holder does.

---

### Question 26.2
**Problem:** Describe the payoff from a floating lookback call plus a floating lookback put with the same maturity.

**Solution:**
$$(S_T-S_{\min})+(S_{\max}-S_T)=\boxed{S_{\max}-S_{\min}}$$
The portfolio pays the **range** of the asset price over the life. $S_T$ cancels, so it is a pure bet on how far the price travels. For Example 26.2 it costs $8.04+7.79=15.83$.

---

### Question 26.3
**Problem:** The holder can choose between a European call and put (same strike and maturity whenever the choice is made) at any time in a 2-year period. Is it ever optimal to choose before the end of the 2 years?

**Solution:** **No.** The options are European with fixed terms, so choosing early does not bring any cash flow forward. It only discards the right to pick the other option later. At any time $t<2$ the uncommitted position is worth
$$e^{-r(2-t)}\hat{\mathbb E}[\max(c_2,p_2)]\ge\max\!\big(e^{-r(2-t)}\hat{\mathbb E}[c_2],\,e^{-r(2-t)}\hat{\mathbb E}[p_2]\big)=\max(c_t,p_t)$$
Waiting is always at least as good, and strictly better if either choice could still turn out to be right.

---

### Question 26.4
**Problem:** $c_1,p_1$ are average price options, $c_2,p_2$ average strike options, and $c_3,p_3$ regular options (strike $K$, maturity $T$). Show $c_1+c_2-c_3=p_1+p_2-p_3$.

**Solution:** Use $\max(x,0)-\max(-x,0)=x$ for each pair:

| Pair | Payoff of call minus put |
|---|---|
| Average price | $S_{ave}-K$ |
| Average strike | $S_T-S_{ave}$ |
| Regular | $S_T-K$ |

The first two rows sum to the third in every state:
$$(S_{ave}-K)+(S_T-S_{ave})=S_T-K$$
So by no-arbitrage $(c_1-p_1)+(c_2-p_2)=c_3-p_3$, which rearranges to $c_1+c_2-c_3=p_1+p_2-p_3$. ∎

**Check on Example 26.3 data:** $5.6168+5.6842-10.1592=1.1418$ and $3.2774+3.2655-5.4011=1.1418$ ✓

---

### Question 26.5
**Problem:** Derive an alternative chooser decomposition into a call maturing at $T_1$ and a put maturing at $T_2$.

**Solution:** Eliminate the call instead of the put. By put–call parity at $T_1$, $c=p+S_1e^{-q(T_2-T_1)}-Ke^{-r(T_2-T_1)}$, so
$$\max(c,p)=p+e^{-q(T_2-T_1)}\max\big(S_1-Ke^{-(r-q)(T_2-T_1)},\,0\big)$$
The chooser is therefore:
1. One **put** with strike $K$ and maturity $T_2$, plus
2. $e^{-q(T_2-T_1)}$ **calls** with strike $Ke^{-(r-q)(T_2-T_1)}$ and maturity $T_1$.

**Check** (Section 9.2 data): this also gives 16.5745, identical to the call-based decomposition.

---

### Question 26.6
**Problem:** Show that the two down-and-out call formulas agree when $H=K$.

**Solution:** Set $H=K$ in the definitions:
$$x_1=\frac{\ln(S_0/K)}{\sigma\sqrt T}+\lambda\sigma\sqrt T=d_1,\qquad\text{since }\lambda\sigma\sqrt T=\frac{(r-q+\sigma^2/2)T}{\sigma\sqrt T}$$
$$y=\frac{\ln(K/S_0)}{\sigma\sqrt T}+\lambda\sigma\sqrt T=y_1$$
The $H\ge K$ formula becomes
$$c_{do}=\underbrace{S_0N(d_1)e^{-qT}-Ke^{-rT}N(d_2)}_{c}-\underbrace{\Big[S_0e^{-qT}(H/S_0)^{2\lambda}N(y)-Ke^{-rT}(H/S_0)^{2\lambda-2}N(y-\sigma\sqrt T)\Big]}_{c_{di}\ \text{from the }H\le K\text{ formula}}$$
which is exactly $c-c_{di}$. ∎ Numerically, with $S_0=100$, $H=K=90$ and the Section 10.4 data, both give 10.7643.

---

### Question 26.7
**Problem:** Why is a down-and-out put worth zero when the barrier is above the strike?

**Solution:** The put pays only if $S_T<K$. With $S_0>H>K$ and a continuous price path, the asset must pass through $H$ before it can reach any level below $K$. So whenever the put would be in the money it has already been knocked out. The payoff is zero in every state, and so is the value. (By in–out parity, $p_{di}=p$.)

**Caveat:** with discrete monitoring or jumps, the price can move past $H$ unobserved, and the option then has a small positive value.

---

### Question 26.8
**Problem:** The strike of an American call on a non-dividend-paying stock grows at rate $g$. Show that if $g<r$ it is never optimal to exercise early.

**Solution:** The strike at time $t$ is $K_t=Ke^{gt}$. Compare two portfolios at any time $\tau<T$ when exercise is considered:
- **A:** the option, plus cash of $K_\tau=Ke^{g\tau}$ invested at $r$.
- **B:** one share.

At time $T$ the cash is worth $Ke^{g\tau}e^{r(T-\tau)}>Ke^{g\tau}e^{g(T-\tau)}=K_T$ (taking $K>0$). So A is worth at least
$$\max(S_T-K_T,0)+K_T=\max(S_T,K_T)\ge S_T$$
plus a strictly positive surplus. A therefore always beats B at $T$, so at time $\tau$
$$C_\tau+K_\tau>S_\tau\quad\Rightarrow\quad C_\tau>S_\tau-K_\tau$$
The option is worth more alive than exercised, so early exercise is never optimal. ∎

**Intuition:** delaying payment earns interest at $r$ while the cost grows at only $g<r$.

---

### Question 26.9
**Problem:** Value a forward start put on a non-dividend-paying stock when the strike will be 10% above the stock price at the start.

**Solution:** At $T_1$ the option is a put with strike $1.1S_{T_1}$ and life $T_2-T_1$. By homogeneity its value is proportional to $S_{T_1}$:
$$V_{T_1}=\frac{S_{T_1}}{S_0}\,p(S_0,1.1S_0,T_2-T_1)$$
With $q=0$, $e^{-rT_1}\hat{\mathbb E}[S_{T_1}]=S_0$, so
$$\boxed{V_0=p(S_0,\,1.1S_0,\,T_2-T_1)}$$
It equals a **regular put starting today** with strike $1.1S_0$ and life $T_2-T_1$, independent of $T_1$. Example: $S_0=100$, $r=5\%$, $\sigma=30\%$, $T_2-T_1=1$ gives 14.655.

---

### Question 26.10
**Problem:** The stock price follows GBM. What process does the running arithmetic average $A(t)$ follow?

**Solution:**
$$A(t)=\frac1t\int_0^tS(u)\,du\quad\Rightarrow\quad dA=-\frac1{t^2}\left(\int_0^tS\,du\right)dt+\frac1tS\,dt$$
$$\boxed{dA(t)=\frac{S(t)-A(t)}t\,dt}$$
- There is **no $dW$ term**: $A$ is locally riskless. It moves smoothly toward the current price.
- $A$ alone is not Markov, but the pair $(S,A)$ is. Adding $A$ as a state variable gives the Asian PDE an extra term $\dfrac{S-A}t\dfrac{\partial f}{\partial A}$.

---

### Question 26.11
**Problem:** Why is delta hedging easier for Asian options than for regular options?

**Solution:** The payoff depends on an average, and more of that average becomes known each day. The uncertainty about the payoff falls steadily, and the influence of the current price on it shrinks. Delta therefore tends to zero, and gamma dies away instead of exploding. For a regular at-the-money option, delta can swing between 0 and 1 up to the last moment. (See the table in Section 18.1.)

---

### Question 26.12
**Problem:** Price a 1-year European option to give up 100 oz of silver for 1 oz of gold. Gold \$1,520, silver \$16, $r=10\%$, both volatilities 20%, correlation 0.7, no storage costs.

**Solution:** Margrabe with $V_0=1{,}520$, $U_0=1{,}600$, $q_U=q_V=0$:
$$\hat\sigma=\sqrt{0.04+0.04-2(0.7)(0.2)(0.2)}=\sqrt{0.024}=0.1549$$
$$d_1=\frac{\ln(1520/1600)+0.024/2}{0.1549}=-0.2536,\qquad d_2=-0.4086$$
$$V=1520\,N(-0.2536)-1600\,N(-0.4086)=\boxed{\$61.54}$$
The 10% interest rate is irrelevant.

---

### Question 26.13
**Problem:** Is a European down-and-out option on an asset worth the same as one on the asset's futures price, for a futures contract maturing at the same time as the option?

**Solution:** **Not in general.** At $T$ the futures price equals the spot price, so without the barrier the two would be worth the same. Before $T$,
$$F_t=S_te^{(r-q)(T-t)}$$
so the two prices touch a given level $H$ at different times and on different paths.
- If $r>q$: $F_t>S_t$, so the futures price is less likely to fall to $H$. The option on the *futures* is worth more.
- If $r<q$: the reverse.
- If $r=q$: $F_t=S_t$ and the two are identical.

They would also match if the futures barrier were time-dependent, $He^{(r-q)(T-t)}$.

---

### Question 26.14
**Problem:** (a) What parity links a European call on a call and a put on a call? Show the text's formulas satisfy it. (b) The same for a call on a put and a put on a put.

**Solution:**

**(a)** At $T_1$, (call on call) − (put on call) pays $\max(c_{T_1}-K_1,0)-\max(K_1-c_{T_1},0)=c_{T_1}-K_1$. Hence
$$\boxed{\text{CoC}-\text{PoC}=c-K_1e^{-rT_1}}$$
where $c$ is today's price of the inner call. For the formulas, use the identities
$$M(a,b;\rho)+M(-a,b;-\rho)=N(b),\qquad N(a)+N(-a)=1$$
(the first says that $X<a$ and $X>a$ together cover all cases of $Y<b$). Subtracting:
$$S_0e^{-qT_2}[M(a_1,b_1;\rho)+M(-a_1,b_1;-\rho)]-K_2e^{-rT_2}[M(a_2,b_2;\rho)+M(-a_2,b_2;-\rho)]-K_1e^{-rT_1}[N(a_2)+N(-a_2)]$$
$$=S_0e^{-qT_2}N(b_1)-K_2e^{-rT_2}N(b_2)-K_1e^{-rT_1}=c-K_1e^{-rT_1}\quad∎$$

**(b)** Similarly
$$\boxed{\text{CoP}-\text{PoP}=p-K_1e^{-rT_1}}$$
Subtracting the formulas and using $M(-a,-b;\rho)+M(a,-b;-\rho)=N(-b)$:
$$K_2e^{-rT_2}N(-b_2)-S_0e^{-qT_2}N(-b_1)-K_1e^{-rT_1}=p-K_1e^{-rT_1}\quad∎$$

**Numbers (Section 8.4):** (a) $6.7337-1.4618=5.2719$; (b) $4.0240-1.6490=2.3750$. Both match.

---

### Question 26.15
**Problem:** Does a floating lookback call become more or less valuable as the asset price is observed more frequently?

**Solution:** **More valuable.** Adding observations can only lower the observed minimum (or leave it unchanged), and the payoff $S_T-S_{\min}$ rises as the minimum falls. In Example 26.2 the call is worth about 7.41 with daily observations and 8.04 with continuous observation.

---

### Question 26.16
**Problem:** Does a down-and-out call become more or less valuable as the barrier is observed more frequently? What about a down-and-in call?

**Solution:**
- **Down-and-out call: less valuable.** More observations make it more likely that a crossing is detected and the option is knocked out.
- **Down-and-in call: more valuable.** The same detection now brings the option to life. This also follows from $c_{di}=c-c_{do}$, since $c$ does not depend on the observation frequency.

Section 10.5: the down-and-out call falls from 7.31 (monthly) to 7.03 (weekly), 6.83 (daily) and 6.62 (continuous).

---

### Question 26.17
**Problem:** Why is a regular European call the sum of a down-and-out and a down-and-in European call? Is the same true for American calls?

**Solution:**
**European:** hold one of each. If the barrier is never hit, the down-and-out call survives and the down-and-in never starts. If it is hit, the down-and-out dies and the down-and-in becomes a regular call. In both cases you have exactly one regular call at $T$.

**American: no.** The decomposition assumes that only one option is ever usable. With American options the holder could exercise the down-and-out call *before* the barrier is hit, and still own the down-and-in call, which may come to life later. The pair therefore gives at least as much as one American call, and in general is worth **more**.

---

### Question 26.18
**Problem:** Value a derivative paying \$100 in 6 months if an index exceeds 1,000. $S_0=960$, $r=8\%$, $q=3\%$, $\sigma=20\%$.

**Solution:** A cash-or-nothing call:
$$d_2=\frac{\ln(960/1000)+(0.08-0.03-0.02)(0.5)}{0.2\sqrt{0.5}}=-0.1826,\qquad N(d_2)=0.4276$$
$$V=100e^{-0.08\times0.5}\times0.4276=\boxed{\$41.08}$$

---

### Question 26.19
**Problem:** A 3-month down-and-out call on silver futures: strike \$20, barrier \$18, futures price \$19, $r=5\%$, $\sigma=40\%$. Explain it and value it. Also value the regular call and the down-and-in call.

**Solution:**
**How it works:** a regular call on silver futures that ceases to exist if the futures price touches \$18 at any time in the 3 months.

**Regular call:** Black's model ($q=r$): $d_1=-0.1565$, $d_2=-0.3565$, giving $c=\$1.0902$.

**Down-and-in call** ($H\le K$):
$$\lambda=\frac{\sigma^2/2}{\sigma^2}=0.5,\qquad y=\frac{\ln[18^2/(19\times20)]}{0.4\sqrt{0.25}}+0.5(0.2)=-0.6971,\qquad y-\sigma\sqrt T=-0.8971$$
$$c_{di}=e^{-0.0125}\left[19\left(\tfrac{18}{19}\right)^{1}N(-0.6971)-20\left(\tfrac{18}{19}\right)^{-1}N(-0.8971)\right]=\$0.4638$$

| Option | Value |
|---|---|
| Regular call | **\$1.09** |
| Down-and-in | **\$0.46** |
| Down-and-out $=1.0902-0.4638$ | **\$0.63** |

---

### Question 26.20
**Problem:** Value a new 9-month floating lookback call on an index at 400 with $r=6\%$, $q=4\%$, $\sigma=20\%$.

**Solution:** $S_{\min}=S_0=400$, $\sigma\sqrt T=0.1732$:
- $a_1=0.1732$, $a_2=0$, $a_3=0$, $Y_1=0$
- $\dfrac{\sigma^2}{2(r-q)}=\dfrac{0.04}{0.04}=1$

$$c_{fl}=400e^{-0.03}\big[N(0.1732)-N(-0.1732)\big]-400e^{-0.045}\big[0.5-0.5\big]=388.18\times0.13751=\boxed{53.38}$$

A curiosity: because $r-q-\sigma^2/2=0$ here, the lookback put is also worth 53.38.

---

### Question 26.21
**Problem:** Estimate the value of a new 6-month average price call: $S_0=K=30$, $r=5\%$, $\sigma=30\%$, no dividends.

**Solution:** Continuous averaging:
- $M_1=\dfrac{e^{0.025}-1}{0.025}\times30=30.378$, $\quad M_2=936.92$
- $\sigma_B=\sqrt{\dfrac1{0.5}\ln\dfrac{936.92}{30.378^2}}=17.41\%$
- Black's model with $F_0=30.378$, $K=30$: $\boxed{\$1.64}$

For comparison, the regular call is \$2.89 and the geometric average call is \$1.57.

---

### Question 26.22
**Problem:** $S_0=K=50$, $r=5\%$, $\sigma=30\%$, $T=1$, no dividends. Value (a) the regular call, (b) the down-and-out call and (c) the down-and-in call with barrier 45. Show (a) = (b) + (c).

**Solution:** $\lambda=\dfrac{0.05+0.045}{0.09}=1.0556$, $\quad y=\dfrac{\ln(45^2/2500)}{0.3}+0.3167=-0.3857$, $\quad y-0.3=-0.6857$.
$$c_{di}=50(0.9)^{2.1111}N(-0.3857)-50e^{-0.05}(0.9)^{0.1111}N(-0.6857)=2.4192$$

| | Value |
|---|---|
| (a) Regular call | **7.1156** |
| (b) Down-and-out | **4.6964** |
| (c) Down-and-in | **2.4192** |
| (b) + (c) | 7.1156 ✓ |

---

### Question 26.23
**Problem:** What adjustments are needed when $r=q$ for (a) the floating lookback call formula and (b) $M_1$ and $M_2$?

**Solution:** Both formulas contain terms divided by $r-q$, so they become $0/0$. Take limits with l'Hôpital's rule.

**(a)** Let $\epsilon=r-q$. The singular terms are
$$-\frac{\sigma^2}{2\epsilon}\Big[S_0e^{-qT}N(-a_1)-S_{\min}e^{-rT}e^{Y_1}N(-a_3)\Big]$$
At $\epsilon=0$: $a_1=a_3$ and $e^{Y_1}=S_0/S_{\min}$, so the bracket vanishes. Differentiating numerator and denominator with respect to $\epsilon$ gives
$$\boxed{c_{fl}=e^{-rT}\Big\{S_0N(a_1)-S_{\min}N(a_2)+S_0\sigma\sqrt T\,\big[n(a_1)-a_1N(-a_1)\big]\Big\}}$$
$$a_1=\frac{\ln(S_0/S_{\min})+\sigma^2T/2}{\sigma\sqrt T},\qquad a_2=a_1-\sigma\sqrt T$$
*Check:* $S_0=50$, $S_{\min}=45$, $r=q=10\%$, $\sigma=40\%$, $T=0.25$ gives 8.20135; the general formula with $q=0.099999$ gives 8.20135.

*(The put, similarly: $p_{fl}=e^{-rT}\{S_{\max}N(b_1)-S_0N(b_2)+S_0\sigma\sqrt T[n(b_2)-b_2N(-b_2)]\}$.)*

In software, a simple alternative is to set $q=r-10^{-6}$ and use the general formula.

**(b)** Taking the limits:
$$\boxed{M_1=S_0},\qquad\boxed{M_2=\frac{2S_0^2\left[e^{\sigma^2T}-1-\sigma^2T\right]}{\sigma^4T^2}}$$
*Check of $M_2$:* directly, $M_2=\frac{2S_0^2}{T^2}\int_0^T\!\int_0^te^{\sigma^2u}\,du\,dt$, which integrates to this. As $\sigma\to0$ it tends to $S_0^2$. This is the case for average options on **futures**.

---

### Question 26.24
**Problem:** Value the variance swap of Example 26.4 when the implied volatilities for strikes 800 to 1,200 are 20%, 20.5%, 21%, 21.5%, 22%, 22.5%, 23%, 23.5%, 24%.

**Solution:** $F_0=1{,}027.68$ and $S^*=1{,}000$ as before.

| $K$ | 800 | 850 | 900 | 950 | 1,000 | 1,050 | 1,100 | 1,150 | 1,200 |
|---|---|---|---|---|---|---|---|---|---|
| Vol | 20.0% | 20.5% | 21.0% | 21.5% | 22.0% | 22.5% | 23.0% | 23.5% | 24.0% |
| $Q$ | 0.18 | 1.19 | 4.91 | 14.24 | 45.37 | 35.92 | 20.69 | 11.41 | 6.10 |

- $\sum\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i)=0.006650$
- $\hat{\mathbb E}(\bar V)=8\ln(1.02768)-8(0.02768)+8(0.006650)=0.0502$ (a volatility of 22.4%)
- Value $=100\,(0.0502-0.045)e^{-0.01}=\boxed{\$0.51\text{ million}}$

The skew now slopes upward and out-of-the-money puts, which carry the largest $1/K^2$ weights, are much cheaper. The value falls from \$1.69 million.

---

### Question 26.25
**Problem:** Verify that Section 26.2's results for a derivative paying $Q$ when $S=H$ are consistent with Section 15.6.

**Solution:** Section 15.6 covers $q=0$: the value is $Q\,S/H$ for $S<H$ and $Q(S/H)^{-2r/\sigma^2}$ for $S>H$. Set $q=0$, so $w=r-\sigma^2/2$ and
$$w^2+2\sigma^2r=r^2-r\sigma^2+\tfrac{\sigma^4}4+2\sigma^2r=\left(r+\tfrac{\sigma^2}2\right)^2$$
Then
$$\alpha_1=\frac{-(r-\sigma^2/2)+(r+\sigma^2/2)}{\sigma^2}=1,\qquad\alpha_2=\frac{(r-\sigma^2/2)+(r+\sigma^2/2)}{\sigma^2}=\frac{2r}{\sigma^2}$$
So the values are $Q(S/H)^{1}$ and $Q(S/H)^{-2r/\sigma^2}$, as required. ∎

---

### Question 26.26
**Problem:** Up-and-out call: $S_0=K=50$, $\sigma=30\%$, $r=5\%$, $T=1$, $H=80$, no dividends. Value it, graph (a) price and (b) delta against the stock price, (c) price against maturity and (d) price against volatility, explain the results, and show that delta, gamma, theta and vega can each have either sign.

**Solution:** **Value = \$3.528** (the regular call is \$7.116).

**(a), (b) and the other Greeks against stock price** (these are the plotting points; theta is per year, vega per 1.00 change in volatility):

| $S$ | Price | Delta | Gamma | Theta | Vega |
|---|---|---|---|---|---|
| 20 | 0.005 | 0.003 | 0.0015 | −0.03 | 0.18 |
| 30 | 0.270 | 0.070 | 0.0127 | −0.61 | 3.42 |
| 40 | 1.640 | 0.194 | 0.0068 | −0.79 | 3.12 |
| 45 | 2.648 | 0.199 | −0.0052 | 0.16 | −3.49 |
| **50** | **3.528** | **0.144** | **−0.0160** | **1.62** | **−12.81** |
| 55 | 4.019 | 0.047 | −0.0217 | 3.02 | −21.13 |
| 60 | 3.981 | −0.062 | −0.0213 | 3.83 | −25.31 |
| 65 | 3.420 | −0.158 | −0.0163 | 3.79 | −24.09 |
| 70 | 2.455 | −0.222 | −0.0093 | 2.95 | −18.15 |
| 75 | 1.257 | −0.251 | −0.0023 | 1.57 | −9.40 |
| 79 | 0.249 | −0.250 | 0.0024 | 0.32 | −1.84 |

- **(a) Price** is hump-shaped, peaking near $S=57$. A higher price helps the payoff but raises the chance of a knock-out, and at 80 the value is zero.
- **(b) Delta** is positive below about 57 and negative above it.

**(c) Price against maturity** ($S=50$):

| $T$ | 0.05 | 0.1 | 0.25 | 0.5 | 0.75 | 1 | 1.5 | 2 | 3 | 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Price | 1.40 | 2.01 | 3.24 | 4.00 | 3.90 | 3.53 | 2.75 | 2.15 | 1.39 | 0.71 |

It rises at first, as for a regular option, peaks near $T=0.56$, and then falls as a knock-out becomes likely.

**(d) Price against volatility** ($S=50$, $T=1$):

| $\sigma$ | 5% | 10% | 15% | 20% | 25% | 30% | 40% | 50% |
|---|---|---|---|---|---|---|---|---|
| Price | 2.64 | 3.40 | 4.19 | 4.45 | 4.12 | 3.53 | 2.34 | 1.51 |

It peaks near $\sigma=19.4\%$: volatility first adds option value, then mainly adds knock-out risk.

**Signs:** the first table shows each Greek with both signs.

| Greek | Positive at | Negative at |
|---|---|---|
| Delta | $S=50$ | $S=65$ |
| Gamma | $S=30$ | $S=50$ |
| Theta | $S=50$ | $S=30$ |
| Vega | $S=30$ | $S=50$ |

---
### Question 26.27
**Problem:** DerivaGem Sample Application F examines the static replication example of Section 26.17, with one four-option hedge and two 16-option hedges. (a) Explain the difference between the two 16-option hedges and why the second works better. (b) Improve the four-option hedge by changing $T_{mat}$ for the third and fourth options. (c) Check how well the 16-option portfolios match the barrier option's delta, gamma and vega.

> **Scope note.** The workbook is not reproduced in Hull's chapter and was not available here. The two 16-option hedges below are my own constructions on the same option: equally spaced maturities, and maturities concentrated near expiry. The workbook's exact cells and maturities may differ, so check your answer to (a) against it.

**Solution:**

**(a)** Both hedges use option A plus 15 calls with strike 60. The difference is where the boundary $S=60$ is matched.
- **Hedge 1 — equal spacing:** maturities every 0.05 years.
- **Hedge 2 — clustered:** time to maturity at the matching points is $0.75(1-i/15)^2$, so points bunch up near $t=0.75$.

| | Value at $S=50$ | RMS error on $S=60$, $0\le t\le0.745$ |
|---|---|---|
| 4 options | 0.730 | 2.31 |
| 16, equal spacing | 0.391 | 0.93 |
| 16, clustered | **0.345** | **0.19** |
| Exact | 0.314 | 0 |

**Why clustering works better:** the boundary is hard to match only near maturity. There, option A is worth nearly 10 at $S=60$ and the strike-60 calls change value fastest (at the money, value falls like $\sqrt{\text{time left}}$). Far from maturity, everything moves smoothly and few points are needed.

**(b)** Move the third and fourth maturities later than 0.50 and 0.25:

| $T_{mat}$ of 3rd, 4th options | Positions in B, C, D | Value | RMS boundary error |
|---|---|---|---|
| 0.50, 0.25 (Hull) | −2.66, 0.97, 0.28 | 0.730 | 2.31 |
| **0.65, 0.40** | −4.10, 2.18, 0.51 | **0.654** | 1.54 |
| 0.725, 0.575 | −8.37, 5.72, 1.18 | 0.736 | **1.17** |

On a 0.025-year grid, 0.65 and 0.40 give the initial value closest to 0.314, while 0.725 and 0.575 give the smallest boundary error. The first is the better practical choice: it improves *both* measures and needs smaller positions.

**(c)** Greeks at $S=50$, $t=0$:

| | Value | Delta | Gamma | Vega |
|---|---|---|---|---|
| Barrier option (exact) | 0.314 | −0.0221 | −0.0036 | **−2.67** |
| 16, equal spacing | 0.391 | −0.0262 | −0.0045 | −14.70 |
| 16, clustered | 0.345 | −0.0223 | −0.0038 | −14.58 |

- **Delta and gamma** match well, especially for the clustered hedge. This is expected: two portfolios with the same value throughout $(S,t)$ space have the same $S$-derivatives.
- **Vega does not match.** The portfolio replicates only for the volatility used to build it. At any other volatility its value on $S=60$ is not zero. Using 300 options leaves the vega at $-14.6$. A static hedge needs a separate vega hedge.

---

### Question 26.28
**Problem:** Down-and-out currency call: $S_0=0.90$, $T=2$, $K=1.00$, $H=0.80$, $r=5\%$, $r_f=6\%$, $\sigma=25\%$. Develop a static replication using five options.

**Solution:** The boundary is $f(S,2)=\max(S-1,0)$ for $S>0.80$ and $f(0.80,t)=0$.
- **Option A:** a 2-year call with strike 1.00 matches the terminal boundary.
- **Options B–E:** the correcting options must be worthless at maturity for $S>0.80$, so use **puts with strike 0.80**, maturing at 2, 1.5, 1 and 0.5 years. They match zero at $t=1.5$, 1, 0.5 and 0.

**First step.** At $(0.80,\,1.5)$, A is worth 0.007126 and a 6-month at-the-money put is worth 0.056785. Position in B: $-0.007126/0.056785=-0.1255$. Continue backward:

| Option | Type | Strike | Maturity | Position | Unit price | Initial value |
|---|---|---|---|---|---|---|
| A | Call | 1.00 | 2.0 | +1.0000 | 0.07352 | +0.07352 |
| B | Put | 0.80 | 2.0 | −0.1255 | 0.07362 | −0.00924 |
| C | Put | 0.80 | 1.5 | −0.1758 | 0.06029 | −0.01060 |
| D | Put | 0.80 | 1.0 | −0.0956 | 0.04398 | −0.00420 |
| E | Put | 0.80 | 0.5 | −0.0547 | 0.02308 | −0.00126 |
| **Total** | | | | | | **0.0482** |

**Compare:** the analytic value is **0.0488**, so the error is about 1%. This is far better than the up-and-out example, because the payoff has no jump at the barrier corner ($H<K$). Between matching dates the portfolio at $S=0.80$ is never worse than about $-0.0035$ at the midpoints. With 40 puts the value is 0.04877.

**To hedge** a long position in the barrier option, short this portfolio. Unwind it if the exchange rate reaches 0.80.

---

### Question 26.29
**Problem:** Index at 900, $q=2\%$, $r=5\%$, $\sigma=40\%$. Value a 1-year average price call with strike 900 and quarterly observations, compare with continuous observation, and explain the difference.

**Solution:**
**Forward prices:** $F_{0.25}=906.78$, $F_{0.5}=913.60$, $F_{0.75}=920.48$, $F_1=927.41$.

| | Quarterly | Continuous |
|---|---|---|
| $M_1$ | 917.07 | 913.64 |
| $M_2$ | 907,487 | 881,446 |
| $\sigma_B$ | 27.58% | 23.34% |
| **Call value** | **103.13** | **86.77** |

(The regular call is worth 151.19.)

**Explanation.** The quarterly average uses observations at 0.25, 0.5, 0.75 and 1 year, an average time of 0.625 years. The continuous average has an average time of 0.5 years. The quarterly version therefore has:
1. **More variance,** because its observations are later on average and there are fewer to diversify over. This is the main effect.
2. **A higher expected average,** because the index grows at $r-q=3\%$ in the risk-neutral world.

With observations at the *end* of each period, the discrete price always falls toward the continuous price as frequency increases, as in Example 26.3.

---

### Question 26.30
**Problem:** Compare the effectiveness of daily delta hedging for (a) the option in Tables 19.2 and 19.3 and (b) an average price call with the same parameters. Use 20 simulation runs, recording cost, total trading volume and volume in weeks 11–20.

**Solution:** The option of Tables 19.2–19.3 is on 100,000 shares with $S_0=49$, $K=50$, $r=5\%$, $\sigma=20\%$, $T=20$ weeks and an expected return of 13%. I simulated Sample Application C's procedure in Python, with 140 daily rebalances. The average option uses the seasoned formulas of Section 14.5 for price and delta at each step.

**BSM price:** \$240,053. **Average price call:** \$115,502.

| | Regular, 20 runs | Regular, 20,000 runs | Average, 20 runs | Average, 20,000 runs |
|---|---|---|---|---|
| Mean cost of writing and hedging | \$237,140 | \$240,340 | \$115,187 | \$115,318 |
| Standard deviation of cost | \$18,657 | **\$18,101** | \$11,712 | **\$12,342** |
| Std. dev. ÷ option price | 7.8% | 7.5% | 10.1% | 10.7% |
| Total shares traded | 362,830 | 373,679 | 230,490 | 237,614 |
| Shares traded, weeks 11–20 | 180,585 | 188,308 | 49,460 | **47,523** |
| Final absolute delta | 0.62 | 0.58 | 0.004 | **0.004** |

(Volume excludes the initial purchase and the final liquidation. Your 20 runs will differ.)

**Comments**
1. In **dollar** terms the average option is easier to hedge: the standard deviation is about one-third lower.
2. As a **percentage of its own (much smaller) price** the average option is slightly worse. Hedging error should be judged in dollars for risk limits, but relative to premium when setting the bid–offer spread.
3. The clearest difference is **when** trading occurs. The regular option trades about half its volume in weeks 11–20. The average option trades only 20% then, because its delta moves smoothly toward zero.
4. There is no pin risk at the end for the average option: the final delta is essentially zero.

---

### Question 26.31
**Problem:** Modify Sample Application D to test delta and gamma hedging of a call on a call on 100,000 units of a currency. $S_0=0.67$, $r=5\%$, $r_f=6\%$, $\sigma=12\%$; first option: 20 weeks, strike 0.015; second option: matures in 40 weeks, strike 0.68. Explain the changes and comment on effectiveness.

**Solution:**

**Price.** $S^*=0.67226$, $a_1=-0.0597$, $a_2=-0.1341$, $b_1=-0.1612$, $b_2=-0.2665$, $\rho=\sqrt{0.5}$:
$$\text{call on call}=0.010944\text{ per unit}\Rightarrow\$1{,}094\text{ per }100{,}000$$
(the underlying 40-week call is worth 0.020492, or \$2,049).

**Changes needed in the spreadsheet** (in general terms; cell references depend on the workbook version):
1. Replace the option price cell with the compound option price.
2. Replace the delta and gamma columns with the compound option's delta and gamma at each date, with $T_1-t$ and $T_2-t$ as remaining lives.
3. Set the horizon to 20 weeks and the terminal payoff to $\max(c(S_{T_1},0.68,20\text{ weeks})-0.015,\,0)$.
4. Choose the gamma hedging instrument. I used the 40-week vanilla call with strike 0.68. Its position is $\Gamma_{compound}/\Gamma_{vanilla}$, and the currency position then neutralizes the remaining delta.
5. Let currency holdings earn $r_f$.

**Results of my Python simulation** (140 daily rebalances, risk-neutral drift, per 100,000 units):

| Strategy | Std. dev., 20 runs | Std. dev., 10,000 runs | As % of premium |
|---|---|---|---|
| No hedge | \$1,338 | \$1,985 | 181% |
| Delta only | \$108 | \$103 | 9.4% |
| **Delta and gamma** | **\$11** | **\$9** | **0.8%** |

**Comments**
- Delta hedging alone works reasonably. The relative error (9.4%) is somewhat larger than for the vanilla in Question 26.30 (7.5%), because an option on an option has more gamma per dollar of premium.
- Adding gamma hedging cuts the error by a factor of more than ten. The underlying vanilla is an ideal instrument, since at $T_1$ the compound option turns into exactly that call or expires.
- **The real-world catch:** this assumes that the vanilla trades daily at a constant 12% volatility with no bid–offer spread. In practice the compound option is mainly a bet on the implied volatility prevailing at $T_1$, and near $T_1$ with $S\approx S^*$ the required option position changes quickly.

---

### Question 26.32
**Problem:** An outperformance certificate costs $S_0$. If the stock rises, the investor gains $k$ times the increase, with the stock price capped at $M$. If it falls, the investor bears the decrease. No dividends are received. (a) Show it is a package. (b) Value it for $S_0=50$, $k=1.5$, $M=70$, $r=5\%$, $\sigma=25\%$, $T=1$, with dividends of €0.5 expected in 2, 5, 8 and 11 months.

**Solution:**

**(a)** The terminal payoff is
$$\boxed{S_0+k\max(S_T-S_0,0)-k\max(S_T-M,0)-\max(S_0-S_T,0)}$$

| Range | Payoff |
|---|---|
| $S_T<S_0$ | $S_0-(S_0-S_T)=S_T$ ✓ |
| $S_0\le S_T\le M$ | $S_0+k(S_T-S_0)$ ✓ |
| $S_T>M$ | $S_0+k(M-S_0)$ ✓ |

So it is a package of a **zero-coupon bond** paying $S_0$, **long $k$ calls** struck at $S_0$, **short $k$ calls** struck at $M$, and a **short put** struck at $S_0$.

**(b)** Present value of dividends: $0.4959+0.4897+0.4836+0.4776=1.9468$. Use the adjusted stock price $50-1.9468=48.0532$ in BSM:

| Component | Unit value | Quantity | Contribution |
|---|---|---|---|
| Bond paying 50 | 47.5615 | 1 | +47.5615 |
| Call, $K=50$ | 5.0056 | +1.5 | +7.5084 |
| Call, $K=70$ | 0.6339 | −1.5 | −0.9509 |
| Put, $K=50$ | 4.5138 | −1 | −4.5138 |
| **Total** | | | **€49.61** |

The certificate is sold for €50, so the issuer's margin before costs is about €0.39, or 0.8%. The investor pays for the outperformance mainly by **giving up the dividends** (€1.95) and the upside above 70. The investor also bears the issuer's credit risk, which this value ignores.

---

### Question 26.33
**Problem:** Repeat Example 26.4 with a 1-month life instead of 3 months.

**Solution:** $F_0=1{,}020e^{0.03/12}=1{,}022.55$, and $S^*=1{,}000$. Using the same implied volatilities:

| $K$ | 800 | 850 | 900 | 950 | 1,000 | 1,050 | 1,100 | 1,150 | 1,200 |
|---|---|---|---|---|---|---|---|---|---|
| $Q$ | 0.04 | 0.29 | 1.58 | 6.37 | 30.39 | 16.92 | 4.82 | 0.86 | 0.09 |

- $\sum\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i)=0.003005$
- $\hat{\mathbb E}(\bar V)=24\ln(1.02255)-24(0.02255)+24(0.003005)=0.0661$ (a volatility of 25.7%)
- Value $=100\,(0.0661-0.045)e^{-0.04/12}=\boxed{\$2.10\text{ million}}$

**Caution on accuracy.** The strike spacing of 50 is coarse relative to one month's price range (about 74 points, one standard deviation). With a 5-point grid and interpolated volatilities, $\hat{\mathbb E}(\bar V)$ is 0.0609, so the nine-strike answer is about 8% too high. The same spacing causes an error of only about 1% for 3 months.

---

### Question 26.34
**Problem:** What is the relationship between a regular call, a binary call and a gap call?

**Solution:** With trigger $K_2$ and payment strike $K_1$,
$$(S_T-K_1)\mathbf 1_{\{S_T>K_2\}}=\max(S_T-K_2,0)+(K_2-K_1)\mathbf 1_{\{S_T>K_2\}}$$
$$\boxed{\text{Gap call}(K_1,K_2)=\text{Regular call}(K_2)+\text{Cash-or-nothing call}(K_2)\ \text{paying }Q=K_2-K_1}$$
If $K_1>K_2$ the binary position is short. If $K_1=K_2$ the gap call is a regular call. Hence $c_{gap}=c(K_2)+(K_2-K_1)e^{-rT}N(d_2)$, as in Section 26.4.

---

### Question 26.35
**Problem:** An amount $Q$ is invested to produce a payoff after $n$ periods. The return earned in each period is the greater of the index return (excluding dividends) and zero. Find a valuation formula.

**Solution:** Let each period have length $\tau$. The payoff compounds the floored returns:
$$Q\prod_{i=1}^n\max\!\left(\frac{S_i}{S_{i-1}},1\right)=Q\prod_{i=1}^n\left[1+\max\!\left(\frac{S_i}{S_{i-1}}-1,\,0\right)\right]$$
Under GBM with constant $r$, $q$ and $\sigma$, the ratios $S_i/S_{i-1}$ are independent and identically distributed, so the expected product is the product of expectations. For one period,
$$e^{-r\tau}\hat{\mathbb E}\left[1+\max\!\left(\tfrac{S_i}{S_{i-1}}-1,0\right)\right]=e^{-r\tau}+c_1$$
where $c_1$ is the value of an at-the-money call of life $\tau$ on an asset worth 1:
$$c_1=e^{-q\tau}N(d_1)-e^{-r\tau}N(d_2),\qquad d_1=\frac{(r-q+\sigma^2/2)\sqrt\tau}\sigma,\quad d_2=d_1-\sigma\sqrt\tau$$
Hence
$$\boxed{V=Q\left(e^{-r\tau}+c_1\right)^n=Q\left[e^{-q\tau}N(d_1)+e^{-r\tau}N(-d_2)\right]^n}$$

By put–call parity this is also $Q(e^{-q\tau}+p_1)^n$, where $p_1$ is the matching put.

**Example:** $Q=100$, $\tau=0.25$, $n=12$, $r=5\%$, $q=2\%$, $\sigma=20\%$: $c_1=0.04336$, the bracket is 1.03094, and $V=144.14$ (Monte Carlo: 144.12). Since $V>Q$, a provider cannot offer this for an investment of $Q$ without a cap, a participation rate below 100%, or a fee.

**Alternative reading.** If the payoff *adds* the returns instead of compounding them, $Q\big[1+\sum_i\max(R_i,0)\big]$, then $V=Q\left[e^{-rn\tau}+n\,c_1e^{-r(n-1)\tau}\right]$.

---

## 21. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 27 (More on Models and Numerical Procedures)**, make sure you can do the following without notes.

1. **Decompose.** Write a gap call, a standard chooser, a break forward, a range forward and an outperformance certificate as portfolios of simpler options.
2. **Derive.** Obtain $\alpha_1$, $\alpha_2$, $H_1$ and $H_2$ for perpetual options from the ODE, and explain why the call is never exercised when $q=0$.
3. **Reflect.** Derive $c_{di}=(H/S_0)^{2\nu/\sigma^2}c_{BS}(H^2/S_0,K)$ in four steps, and use in–out parity to get the rest.
4. **Know the traps.**
   - Gap options: $d_1,d_2$ use the **trigger** $K_2$.
   - Discrete monitoring: the barrier moves **away** from the spot.
   - The shout decomposition needs $S_\tau\ge K$.
   - Average strike and average price options satisfy $c_1+c_2-c_3=p_1+p_2-p_3$.
   - American in–out parity **fails**.
5. **Average.** Recall $\sigma/\sqrt3$ and $\frac12(r-q-\sigma^2/6)$, and explain what moment matching approximates.
6. **Change numeraire.** Explain why $r$ is absent from Margrabe's formula.
7. **Replicate variance.** Go from Itô's lemma to the log contract to the $1/K^2$ strip to the VIX. State why the jump error is cubic, and which way it goes for a down jump.
8. **Hedge.** Build a four-option static hedge for a barrier option by backward recursion, and name three risks it leaves open.
9. **Doubt the model.** Say which exotics can be priced from today's vanilla surface alone (digitals and anything depending only on $S_T$), and which need a view on smile dynamics (barriers, cliquets, compounds).

### One-page formula summary
| Product | Value |
|---|---|
| Perpetual call | $\frac K{\alpha_1-1}\left(\frac{\alpha_1-1}{\alpha_1}\frac SK\right)^{\alpha_1}$ |
| Perpetual put | $\frac K{\alpha_2+1}\left(\frac{\alpha_2+1}{\alpha_2}\frac SK\right)^{-\alpha_2}$ |
| Gap call | $S_0e^{-qT}N(d_1)-K_1e^{-rT}N(d_2)$, with $d_i$ at $K_2$ |
| Forward start | $e^{-qT_1}c(S_0,\alpha S_0,T_2-T_1)$ |
| Chooser | $c(K,T_2)+e^{-q(T_2-T_1)}p\big(Ke^{-(r-q)(T_2-T_1)},T_1\big)$ |
| Down-and-in call, $H\le K$ | $(H/S_0)^{2\lambda-2}\,c(H^2/S_0,K,T)$ |
| Cash / asset-or-nothing call | $Qe^{-rT}N(d_2)$ / $S_0e^{-qT}N(d_1)$ |
| Fixed lookback call | $p^*_{fl}+S_0e^{-qT}-Ke^{-rT}$ |
| Average price call | Black with $F_0=M_1$, $\sigma^2=\frac1T\ln\frac{M_2}{M_1^2}$ |
| Exchange option | $V_0e^{-q_VT}N(d_1)-U_0e^{-q_UT}N(d_2)$, with $\hat\sigma$ |
| Expected variance | Equation (26.6): log terms plus $\frac2T\int\frac{e^{rT}Q(K)}{K^2}dK$ |
| Expected volatility | $\sqrt{\hat{\mathbb E}(\bar V)}\left[1-\frac{\text{var}(\bar V)}{8\hat{\mathbb E}(\bar V)^2}\right]$ |
