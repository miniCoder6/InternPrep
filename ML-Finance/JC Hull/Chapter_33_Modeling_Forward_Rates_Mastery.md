# Chapter 33: Modeling Forward Rates — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 33 (pp. 755–772)

> **Chapter Thesis:** Model the whole forward curve instead of the short rate, and you may choose **any** volatility structure and **any** number of factors. The price is that no-arbitrage then dictates every drift: once volatilities are chosen, nothing is left to choose. HJM states this for instantaneous forward rates. BGM (the LIBOR market model) states it for the discrete forward rates that caps actually depend on. Both generally need Monte Carlo simulation, which also makes them natural tools for path-dependent products such as mortgage-backed securities.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 33.1 — The Heath, Jarrow, and Morton Model](#2-section-331--the-heath-jarrow-and-morton-model)
3. [Section 33.2 — The BGM Model](#3-section-332--the-bgm-model)
4. [Section 33.2 — Nonstandard Caps, Swaptions and Calibration](#4-section-332--nonstandard-caps-swaptions-and-calibration)
5. [Section 33.3 — Agency Mortgage-Backed Securities](#5-section-333--agency-mortgage-backed-securities)
6. [Advanced Quantitative Extensions & Practitioner Topics](#6-advanced-quantitative-extensions--practitioner-topics)
7. [Complete Worked Solutions to All Practice Questions (33.1–33.14)](#7-complete-worked-solutions-to-all-practice-questions-3313314)
8. [Python Toolkit](#8-python-toolkit)
9. [Formula Sheet, Pitfalls & Mastery Checklist](#9-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 Why Another Family of Models?
The short-rate models of Chapter 32 are easy to use and fit today's curve, but they have two limitations:

1. Most have only **one factor**, so all rates move together.
2. The user **cannot freely choose the volatility structure**. Making $a$ and $\sigma$ functions of time fits today's volatilities, but the volatility structure then becomes *nonstationary*: the model implies a future volatility structure that may look quite different from today's.

| | Short-rate models (Ch. 32) | HJM | BGM / market model |
|---|---|---|---|
| What is modeled | $r(t)$ | Instantaneous forwards $F(t,T)$ | Discrete forwards $F_k(t)$ |
| Observable in the market? | No | No | **Yes** |
| Volatility structure | Restricted | Free | Free |
| Calibration to caps | Numerical or via bond options | Difficult | **Almost immediate** |
| Numerical method | Recombining tree | Usually Monte Carlo | Monte Carlo |
| Early exercise | Easy | Hard | Hard (needs Section 27.8 methods) |

### 1.2 The Logic in One Picture

```
     CHOOSE                         NO-ARBITRAGE GIVES            COMPUTE
 +------------------+          +-------------------------+     +-------------+
 | Today's curve    |          | Drift of every forward  |     | Monte Carlo |
 | Volatilities     |--------->| rate, as a function of  |---->| simulation  |
 | Number of factors|          | volatilities only       |     | of the curve|
 +------------------+          +-------------------------+     +-------------+
   HJM: s(t,T)                   m = s * integral of s           non-Markov r
   BGM: Lambda_i, lambda_iq      sum of dF.zeta.zeta/(1+dF)      rolling CD
```

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $P(t,T)$ | Price at $t$ of a risk-free zero-coupon bond paying 1 at $T$ |
| $\Omega_t$ | Past and present rates and bond prices that determine volatilities at $t$ |
| $v(t,T,\Omega_t)$ | Volatility of $P(t,T)$ |
| $f(t,T_1,T_2)$ | Forward rate at $t$ for $[T_1,T_2]$, continuously compounded |
| $F(t,T)$ | Instantaneous forward rate at $t$ for maturity $T$ |
| $m(t,T),\ s(t,T)$ | Drift and standard deviation of $F(t,T)$ (HJM) |
| $t_k,\ \delta_k$ | Reset dates, $t_0=0$, and accrual periods $\delta_k=t_{k+1}-t_k$ |
| $F_k(t)$ | Forward rate at $t$ for $[t_k,t_{k+1}]$, compounding period $\delta_k$ |
| $m(t)$ | Index of the next reset date: smallest integer with $t\le t_{m(t)}$ |
| $\zeta_k(t),\ v_k(t)$ | Volatilities of $F_k(t)$ and of $P(t,t_k)$; $v_k$ is **negative** in Section 33.2 |
| $\Lambda_i$ | Value of $\zeta_k(t)$ when $i$ whole accrual periods lie between the next reset and $t_k$ |
| $\lambda_{i,q}$ | Component of $\Lambda_i$ due to factor $q$, so $\Lambda_i^2=\sum_q\lambda_{i,q}^2$ |
| $\sigma_k$ | Black (spot) volatility of the caplet on $F_k$ |
| $G_j(t),\ \tau_j,\ \beta_{j,q}$ | Forward rates, accrual periods and volatility components in a swap |

> **Two meanings of $m$.** $m(t,T)$ is a drift in Section 33.1. $m(t)$ is an index in Section 33.2.

### 1.4 Concordance

| Hull reference | Content | In this guide |
|---|---|---|
| Eqs. (33.1)–(33.5) | HJM drift result | [2.1](#21-from-bond-prices-to-forward-rates)–[2.3](#23-the-hjm-result) |
| Figure 33.1 | Nonrecombining tree | [2.5](#25-non-markov-short-rates-and-the-bushy-tree-figure-331) |
| Eq. (33.6) | Several factors | [2.6](#26-several-factors) |
| Eqs. (33.7)–(33.10) | BGM drift | [3.2](#32-deriving-the-drift) |
| Eq. (33.11), Examples 33.1–33.2, Table 33.1 | Caplet volatilities to $\Lambda$ | [3.3](#33-forward-rate-volatilities-and-the-bootstrap) |
| Eqs. (33.12)–(33.16) | Simulation | [3.4](#34-implementation-by-monte-carlo)–[3.5](#35-several-factors) |
| Tables 33.2–33.5 | Ratchet, sticky and flexi caps | [4.1](#41-ratchet-sticky-and-flexi-caps) |
| Eqs. (33.17)–(33.19) | European swaptions | [4.2](#42-european-swaptions-an-analytic-approximation)–[4.3](#43-swaps-with-longer-accrual-periods-than-caps) |
| Eq. (33.20) | Factor split and calibration | [4.4](#44-calibration) |
| Eq. (33.21) | Volatility skews (CEV) | [4.5](#45-volatility-skews) |
| Business Snapshot 33.1 | IOs and POs | [5.4](#54-business-snapshot-331--ios-and-pos) |

> **Precision note.** Numbers marked as simulated were produced in Python for this guide and carry Monte Carlo error. Sections marked *(beyond Hull)* are additions. Hull's (33.17) and (33.19) appear to contain two misprinted limits, explained in [4.2](#42-european-swaptions-an-analytic-approximation) and [4.3](#43-swaps-with-longer-accrual-periods-than-caps).

---

## 2. Section 33.1 — The Heath, Jarrow, and Morton Model

### 2.1 From Bond Prices to Forward Rates
Begin with one factor in the traditional risk-neutral world. A zero-coupon bond pays no income, so its expected return is $r$:
$$dP(t,T)=r(t)P(t,T)\,dt+v(t,T,\Omega_t)P(t,T)\,dz(t)\tag{33.1}$$
The volatility $v$ may be any well-behaved function of past and present rates. One condition is needed: a bond's price is certain at maturity, so
$$v(t,t,\Omega_t)=0$$

The forward rate for $[T_1,T_2]$ is
$$f(t,T_1,T_2)=\frac{\ln P(t,T_1)-\ln P(t,T_2)}{T_2-T_1}\tag{33.2}$$

**Itô's lemma** for each log price gives
$$d\ln P(t,T_i)=\left[r(t)-\tfrac12v(t,T_i,\Omega_t)^2\right]dt+v(t,T_i,\Omega_t)\,dz(t)$$
Subtracting, **$r(t)$ cancels**:
$$df(t,T_1,T_2)=\frac{v(t,T_2,\Omega_t)^2-v(t,T_1,\Omega_t)^2}{2(T_2-T_1)}\,dt+\frac{v(t,T_1,\Omega_t)-v(t,T_2,\Omega_t)}{T_2-T_1}\,dz(t)\tag{33.3}$$

> **This is the core insight.** The risk-neutral process for forward rates depends only on the $v$'s. The short rate and bond prices matter only if the $v$'s themselves depend on them.

### 2.2 The Instantaneous Limit
Set $T_1=T$, $T_2=T+\Delta T$ and let $\Delta T\to0$. The drift becomes $\frac12\,\partial(v^2)/\partial T=v\,v_T$ and the $dz$ coefficient becomes $-v_T$:
$$\boxed{dF(t,T)=v(t,T,\Omega_t)\,v_T(t,T,\Omega_t)\,dt-v_T(t,T,\Omega_t)\,dz(t)}\tag{33.4}$$

### 2.3 The HJM Result
Because $v(t,t,\Omega_t)=0$, integrating $v_\tau$ from $t$ to $T$ recovers $v$ itself:
$$v(t,T,\Omega_t)=\int_t^Tv_\tau(t,\tau,\Omega_t)\,d\tau$$
Write $dF(t,T)=m(t,T,\Omega_t)\,dt+s(t,T,\Omega_t)\,dz$. Then $s=\mp v_T$, where the sign is just the direction of $dz$, and $m=v\,v_T$ is the same either way:
$$\boxed{m(t,T,\Omega_t)=s(t,T,\Omega_t)\int_t^Ts(t,\tau,\Omega_t)\,d\tau}\tag{33.5}$$

**Intuition.** A bond is a convex function of forward rates, $P=e^{-\int F}$. If forward rates were martingales, Jensen's inequality would make long bonds earn *more* than $r$. The positive drift in $F$ removes exactly that excess. It is a convexity correction, so it grows with **variance** ($s^2$) and with **maturity** (the integral).

**What happens if you forget the drift?** *(beyond Hull)* Start with a flat 5% curve and simulate to year 5 with $s=1\%$ constant. Value a 10-year zero-coupon bond, and a 5-year at-the-money-forward call on it with $K=e^{-0.25}$:

| | 10-year zero (true: 60.653) | Call (true: 2.704) |
|---|---:|---:|
| Correct drift (33.5) | 60.646 (s.e. 0.006) | 2.693 (s.e. 0.013) |
| Drift omitted | 61.531 | 3.112 |

A model without the drift misprices the bond that it was *given* as an input, by 88 cents per 100.

### 2.4 Two Familiar Special Cases

| Choice of $s(t,T)$ | Drift $m(t,T)$ | Model |
|---|---|---|
| $\sigma$ (constant) | $\sigma^2(T-t)$ | Ho–Lee ([Question 33.3](#question-333)) |
| $\sigma e^{-a(T-t)}$ | $\dfrac{\sigma^2}a\left[e^{-a(T-t)}-e^{-2a(T-t)}\right]$ | Hull–White ([Question 33.4](#question-334)) |

**Size of the drift** for $\sigma=1\%$, in basis points per year:

| Maturity $T-t$ (years) | 1 | 5 | 10 | 30 |
|---|---:|---:|---:|---:|
| Ho–Lee | 1.00 | 5.00 | 10.00 | 30.00 |
| Hull–White, $a=0.1$ | 0.86 | 2.39 | 2.33 | 0.47 |

Mean reversion makes distant forward rates quiet, so their drift dies away. In Ho–Lee it grows without limit.

In these cases the *same* recombining tree represents $r$ and all forward rates.

### 2.5 Non-Markov Short Rates and the Bushy Tree (Figure 33.1)
In general HJM, $r$ is **non-Markov**: its future behaviour depends on the path taken to reach time $t$, not just on $r(t)$. Setting $T=t$ in the integrated forward-rate process shows why:
$$r(t)=F(0,t)+\int_0^tm(\tau,t)\,d\tau+\int_0^ts(\tau,t)\,dz(\tau)$$
As $t$ increases, the upper limit *and* the integrands $m(\tau,t)$, $s(\tau,t)$ all change. The drift of $r$ therefore contains $\int_0^ts_2(\tau,t)\,dz(\tau)$ (subscript 2: derivative with respect to the second argument), a weighted history of past shocks. In general this is not a function of $r(t)$.

```
   RECOMBINING (Markov r)              NONRECOMBINING (general HJM)
                                                      o
            o                                      o <
          o   o                                  /    o
        o   o   o                              o      o
          o   o                                  \ o <
            o                                         o
   up-then-down = down-then-up         up-then-down is NOT down-then-up
   n + 1 nodes after n steps           2^n nodes: n = 30 gives about 1 billion
```

**A concrete path dependence** *(beyond Hull)*. Take a humped volatility $s(t,T)=c\,(T-t)e^{-\kappa(T-t)}$ with $c=1.2\%$, $\kappa=0.5$, and ignore drifts. Two scenarios bring the same short rate at $t=2$:

| Forward-rate change at $t=2$ (bp), by maturity $T$ | $T=2$ (this is $r$) | $T=3$ | $T=5$ | $T=10$ |
|---|---:|---:|---:|---:|
| Path A: one shock of $+1$ at $t=0$ | 88.3 | 80.3 | 49.3 | 8.1 |
| Path B: one shock of $+1.213$ at $t=1$ | 88.3 | 107.1 | 78.8 | 14.6 |

Same $r$, different curves. No tree in $r$ alone can represent this. With $s=\sigma e^{-a(T-t)}$ the two curves would coincide, because the ratio of any two maturities' shocks does not depend on *when* the shock occurred.

> **Do not overstate it.** A *particular* forward rate $F(t,T)$ is Markov in most applications and can have its own recombining tree. The problem is that the same tree cannot be used for all forward rates.

### 2.6 Several Factors
With independent factors,
$$dF(t,T)=m(t,T,\Omega_t)\,dt+\sum_ks_k(t,T,\Omega_t)\,dz_k$$
$$\boxed{m(t,T,\Omega_t)=\sum_ks_k(t,T,\Omega_t)\int_t^Ts_k(t,\tau,\Omega_t)\,d\tau}\tag{33.6}$$
The one-factor drifts simply **add up**. The proof is [Question 33.2](#question-332).

---

## 3. Section 33.2 — The BGM Model

### 3.1 Why Move to Discrete Forward Rates?
HJM has two practical drawbacks:
1. Instantaneous forward rates are **not directly observable**.
2. It is **difficult to calibrate** to actively traded instruments.

Brace, Gatarek and Musiela (BGM), Jamshidian, and Miltersen, Sandmann and Sondermann proposed modeling the forward rates that traders actually use. It was called the **LIBOR market model** because LIBOR then served for both discounting and payoffs. The same approach works for risk-free rates from overnight indexed swaps.

### 3.2 Deriving the Drift
**Step 1: the natural world.** With numeraire $P(t,t_{k+1})$, $F_k(t)$ is a martingale (Section 28.4):
$$dF_k(t)=\zeta_k(t)F_k(t)\,dz\tag{33.7}$$
Each forward rate has its *own* natural world. To simulate them together we need **one** world for all.

**Step 2: the rolling risk-neutral world.** At time $t$ the numeraire is the bond maturing at the **next reset date**, $P(t,t_{m(t)})$. This is the same as a *rolling CD*: invest $\$1$ to $t_1$, reinvest to $t_2$, and so on. Its advantage is that we can discount from $t_{k+1}$ to $t_k$ with the rate observed at $t_k$, and ignore what rates do in between.

**Step 3: change numeraire.** Changing from $P(t,t_{k+1})$ to $P(t,t_{m(t)})$ raises the drift by $\zeta_k$ times the difference in numeraire volatilities (Section 28.8):
$$dF_k(t)=\zeta_k(t)\left[v_{m(t)}(t)-v_{k+1}(t)\right]F_k(t)\,dt+\zeta_k(t)F_k(t)\,dz\tag{33.8}$$

**Step 4: eliminate the bond volatilities.** Forward rates and bond prices are linked by
$$\ln P(t,t_i)-\ln P(t,t_{i+1})=\ln\left[1+\delta_iF_i(t)\right]$$
Apply Itô to both sides and equate the $dz$ terms:
$$v_i(t)-v_{i+1}(t)=\frac{\delta_iF_i(t)\,\zeta_i(t)}{1+\delta_iF_i(t)}\tag{33.9}$$

**Step 5: telescope.** Since $v_{m(t)}-v_{k+1}=\sum_{i=m(t)}^k(v_i-v_{i+1})$,
$$\boxed{\frac{dF_k(t)}{F_k(t)}=\sum_{i=m(t)}^k\frac{\delta_iF_i(t)\,\zeta_i(t)\,\zeta_k(t)}{1+\delta_iF_i(t)}\,dt+\zeta_k(t)\,dz}\tag{33.10}$$

**Reading (33.10).**
- The drift is positive when all $\zeta$'s have the same sign, and larger for more distant rates, because the sum has more terms.
- It is **state dependent**: every $F_i$ from the next reset up to $k$ appears. That is why $F_k$ is lognormal only in its own natural world, and why simulation is needed.
- As $\delta_i\to0$ it becomes the HJM drift ([Question 33.7](#question-337)).

With Hull's data at time 0, the growth rates are small but not negligible: $0.12\%$ a year for $F_1$, $0.64\%$ for $F_5$ and $1.00\%$ for $F_{10}$.

### 3.3 Forward Rate Volatilities and the Bootstrap
**Simplifying assumption.** $\zeta_k(t)$ depends only on the number of whole accrual periods between the next reset date and $t_k$:
$$\zeta_k(t)=\Lambda_{k-m(t)}$$
This is a step function of time, and it makes the volatility structure **stationary**: in 3 years, a rate that is then 5 periods away has the volatility that a 5-periods-away rate has now.

As time passes, $F_k$ "rides down" the $\Lambda$ curve:

```
 Volatility of F_3 over its life (annual resets)

     0 ------- t1 ------- t2 ------- t3  (rate fixed)
     | Lambda_2 | Lambda_1 | Lambda_0 |
```

Total variance to the reset date must equal Black's variance:
$$\boxed{\sigma_k^2t_k=\sum_{i=1}^k\Lambda_{k-i}^2\,\delta_{i-1}}\tag{33.11}$$

**Example 33.1.** With equal accrual periods and caplet volatilities 24%, 22%, 20%:
- $\Lambda_0=24\%$
- $\Lambda_0^2+\Lambda_1^2=2\times0.22^2\ \Rightarrow\ \Lambda_1=\mathbf{19.80\%}$
- $\Lambda_0^2+\Lambda_1^2+\Lambda_2^2=3\times0.20^2\ \Rightarrow\ \Lambda_2=\mathbf{15.23\%}$

**Example 33.2 (Table 33.1).** Annual accrual periods:

| Year, $k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $\sigma_k$ (%) | 15.50 | 18.25 | 17.91 | 17.74 | 17.27 | 16.79 | 16.30 | 16.01 | 15.76 | 15.54 |
| $\Lambda_{k-1}$ (%) | 15.50 | 20.64 | 17.21 | 17.22 | 15.25 | 14.15 | 12.98 | 13.81 | 13.60 | 13.40 |

Check one entry: $\Lambda_1=\sqrt{2(0.1825)^2-0.1550^2}=20.64\%$ ✓

The hump is more pronounced in the $\Lambda$'s than in the $\sigma$'s. That is the usual marginal-versus-average effect: $\sigma_k^2$ is an *average* of the $\Lambda^2$'s.

> **OIS rates.** A rate compounded from overnight rates stays uncertain *during* its accrual period. Equation (33.11) can be modified for this, along the lines of Section 29.2. See [6.4](#64-from-libor-to-sofr-backward-looking-rates).

### 3.4 Implementation by Monte Carlo
In terms of the $\Lambda$'s, (33.10) becomes
$$\frac{dF_k(t)}{F_k(t)}=\sum_{i=m(t)}^k\frac{\delta_iF_i(t)\Lambda_{i-m(t)}\Lambda_{k-m(t)}}{1+\delta_iF_i(t)}\,dt+\Lambda_{k-m(t)}\,dz\tag{33.12}$$
and by Itô's lemma
$$d\ln F_k(t)=\left[\sum_{i=m(t)}^k\frac{\delta_iF_i(t)\Lambda_{i-m(t)}\Lambda_{k-m(t)}}{1+\delta_iF_i(t)}-\frac{\Lambda_{k-m(t)}^2}2\right]dt+\Lambda_{k-m(t)}\,dz\tag{33.13}$$
**The one approximation:** in the drift, hold $F_i(t)=F_i(t_j)$ for $t_j<t<t_{j+1}$. Then we can jump from reset date to reset date:
$$\boxed{F_k(t_{j+1})=F_k(t_j)\exp\left[\left(\sum_{i=j+1}^k\frac{\delta_iF_i(t_j)\Lambda_{i-j-1}\Lambda_{k-j-1}}{1+\delta_iF_i(t_j)}-\frac{\Lambda_{k-j-1}^2}2\right)\delta_j+\Lambda_{k-j-1}\,\epsilon\sqrt{\delta_j}\right]}\tag{33.14}$$

**One step by hand** *(beyond Hull)*. Annual periods, all forwards $5.127\%$, Table 33.1 volatilities. Find $F_2(t_1)$ for $\epsilon=1$:
- $x=\dfrac{0.05127}{1.05127}=0.04877$
- Drift: $0.04877\times(\Lambda_0\Lambda_1+\Lambda_1^2)=0.04877\times(0.03199+0.04260)=0.003638$
- $F_2(t_1)=0.05127\exp\left[0.003638-0.02130+0.2064\right]=\mathbf{6.192\%}$

**The simulation loop.**
1. Compute $F_0(0),\dots,F_{N-1}(0)$ from today's curve.
2. Use (33.14) to get $F_1(t_1),\dots,F_{N-1}(t_1)$, then $F_2(t_2),\dots,F_{N-1}(t_2)$, and so on to $F_{N-1}(t_{N-1})$. The curve gets **shorter** at each step.
3. $F_k(t_k)$ is the realized rate for $[t_k,t_{k+1}]$. Compute payoffs.
4. Discount one period at a time: divide by $1+\delta_iF_i(t_i)$ for each period.
5. Average over trials.

*Example:* with 3-month periods and $N=40$, we start with a 10-year curve. At the 6-year point ($t_{24}$), each trial still holds a 4-year curve.

**Testing the drift approximation.** Value caplets by simulation and compare with Black's model. At-the-money caplets on $\$100$, one factor, 500,000 antithetic paths:

| Caplet start (years) | 1 | 2 | 5 | 8 | 10 |
|---|---:|---:|---:|---:|---:|
| Black | 0.2866 | 0.4531 | 0.5815 | 0.5856 | 0.5741 |
| BGM simulation (s.e. $\le$ 0.0012) | 0.2857 | 0.4528 | 0.5811 | 0.5848 | 0.5724 |
| Drift omitted | 0.2829 | 0.4409 | 0.5326 | 0.5003 | 0.4645 |

The *approximation* is harmless even with one-year steps, as Hull reports (the exception is very high volatility). Leaving the drift *out* is not: the 10-year caplet loses 19% of its value.

### 3.5 Several Factors
With $p$ independent factors and $\zeta_{k,q}$ the component of volatility from factor $q$:
$$\frac{dF_k(t)}{F_k(t)}=\sum_{i=m(t)}^k\frac{\delta_iF_i(t)\sum_{q=1}^p\zeta_{i,q}(t)\zeta_{k,q}(t)}{1+\delta_iF_i(t)}\,dt+\sum_{q=1}^p\zeta_{k,q}(t)\,dz_q\tag{33.15}$$
Replace the products $\Lambda_{i-j-1}\Lambda_{k-j-1}$ by dot products of $\lambda$'s to get the simulation equation:
$$F_k(t_{j+1})=F_k(t_j)\exp\left[\left(\sum_{i=j+1}^k\frac{\delta_iF_i(t_j)\sum_q\lambda_{i-j-1,q}\lambda_{k-j-1,q}}{1+\delta_iF_i(t_j)}-\frac{\sum_q\lambda_{k-j-1,q}^2}2\right)\delta_j+\sum_q\lambda_{k-j-1,q}\,\epsilon_q\sqrt{\delta_j}\right]\tag{33.16}$$

**What factors add is correlation.** The dot product is a covariance, so the instantaneous correlation between two forward rates is
$$\rho_{ik}=\frac{\sum_q\lambda_{i,q}\lambda_{k,q}}{\Lambda_i\Lambda_k}$$
With one factor it is always $\pm1$.

---

## 4. Section 33.2 — Nonstandard Caps, Swaptions and Calibration

### 4.1 Ratchet, Sticky and Flexi Caps
Let $R_j$ be the rate and $K_j$ the cap rate at $t_j$, and $s$ a spread.

| Product | Rule | Path dependence |
|---|---|---|
| **Ratchet cap** | $K_{j+1}=R_j+s$ | Depends on the last rate only |
| **Sticky cap** | $K_{j+1}=\min(R_j,K_j)+s$ | Depends on the whole path |
| **Flexi cap** | Ordinary cap, but only a limited number of caplets can be exercised | Depends on how many were used |

**Hull's setting:** $\$100$ principal, flat curve at 5% continuous (5.127% annual), Table 33.1 volatilities, annual resets, spread 25 bp.

**Volatility components (Tables 33.4 and 33.5), in %:**

| Year, $k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Two factors:* $\lambda_{k-1,1}$ | 14.10 | 19.52 | 16.78 | 17.11 | 15.25 | 14.06 | 12.65 | 13.06 | 12.36 | 11.63 |
| $\lambda_{k-1,2}$ | −6.45 | −6.70 | −3.84 | −1.96 | 0.00 | 1.61 | 2.89 | 4.48 | 5.65 | 6.65 |
| *Three factors:* $\lambda_{k-1,1}$ | 13.65 | 19.28 | 16.72 | 16.98 | 14.85 | 13.95 | 12.61 | 12.90 | 11.97 | 10.97 |
| $\lambda_{k-1,2}$ | −6.62 | −7.02 | −4.06 | −2.06 | 0.00 | 1.69 | 3.06 | 4.70 | 5.81 | 6.66 |
| $\lambda_{k-1,3}$ | 3.19 | 2.25 | 0.00 | −1.98 | −3.47 | −1.63 | 0.00 | 1.51 | 2.80 | 3.84 |
| **Total $\Lambda_{k-1}$** | 15.50 | 20.64 | 17.21 | 17.22 | 15.25 | 14.15 | 12.98 | 13.81 | 13.60 | 13.40 |

The columns are the familiar **level** (all one sign), **slope** (changes sign once) and **curvature** (changes sign twice) movements. The total volatility is the same in every model.

*Implied correlation with the nearest forward rate (computed from the table):* the 5th rate has 0.91 with two factors and 0.81 with three. The 10th has 0.58 and 0.57.

**Hull's results (Tables 33.2 and 33.3):**

| Caplet start | Ratchet 1F | 2F | 3F | Sticky 1F | 2F | 3F |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.196 | 0.194 | 0.195 | 0.196 | 0.194 | 0.195 |
| 2 | 0.207 | 0.207 | 0.209 | 0.336 | 0.334 | 0.336 |
| 3 | 0.201 | 0.205 | 0.210 | 0.412 | 0.413 | 0.418 |
| 4 | 0.194 | 0.198 | 0.205 | 0.458 | 0.462 | 0.472 |
| 5 | 0.187 | 0.193 | 0.201 | 0.484 | 0.492 | 0.506 |
| 6 | 0.180 | 0.189 | 0.193 | 0.498 | 0.512 | 0.524 |
| 7 | 0.172 | 0.180 | 0.188 | 0.502 | 0.520 | 0.533 |
| 8 | 0.167 | 0.174 | 0.182 | 0.501 | 0.523 | 0.537 |
| 9 | 0.160 | 0.168 | 0.175 | 0.497 | 0.523 | 0.537 |
| 10 | 0.153 | 0.162 | 0.169 | 0.488 | 0.519 | 0.534 |

**Independent replication** (500,000 antithetic paths):

| | 1F | 2F | 3F |
|---|---:|---:|---:|
| Ratchet caplet, year 10: Hull / here | 0.153 / 0.152 | 0.162 / 0.161 | 0.169 / 0.169 |
| Sticky caplet, year 10: Hull / here | 0.488 / 0.484 | 0.519 / 0.516 | 0.534 / 0.533 |
| Flexi cap, 5 exercises: Hull / here | 3.43 / 3.43 | 3.58 / 3.56 | 3.61 / 3.60 |

Hull does not state the flexi cap's strike. A strike of **5% (annually compounded)** reproduces his prices; 5.127% would give 3.23, 3.36 and 3.40. The corresponding *full* 10-caplet cap is worth about 5.72, so the limit of five exercises costs about 40% of the value.

*Exact check:* the first ratchet caplet is an ordinary caplet with strike 5.377%, worth $0.1942$ by Black's model. The differences in the first row of Hull's table are sampling noise.

**Three lessons.**
1. **Plain caplets do not depend on the number of factors.** Each depends on one forward rate, so only its total volatility matters.
2. **Ratchet, sticky and flexi caps do.** They depend on the *joint* distribution of several rates, and so on correlation.
3. **Sticky is worth at least as much as ratchet**, because its cap rate can never be higher ([Question 33.8](#question-338)).

### 4.2 European Swaptions: an Analytic Approximation
The option matures at $T_0$. The swap has payment dates $T_1,\dots,T_N$ and $\tau_i=T_{i+1}-T_i$. The forward swap rate is
$$s(t)=\frac{P(t,T_0)-P(t,T_N)}{\sum_{i=0}^{N-1}\tau_iP(t,T_{i+1})},\qquad\frac{P(t,T_i)}{P(t,T_0)}=\prod_{j=0}^{i-1}\frac1{1+\tau_jG_j(t)}$$
So $s$ is a function of the $G$'s, and Itô's lemma gives its variance rate:
$$\boxed{V(t)=\sum_{q=1}^p\left[\sum_{k=0}^{N-1}\frac{\tau_k\,\beta_{k,q}(t)\,G_k(t)\,\gamma_k(t)}{1+\tau_kG_k(t)}\right]^2}\tag{33.17}$$
$$\gamma_k(t)=\frac{\prod_{j=0}^{N-1}[1+\tau_jG_j]}{\prod_{j=0}^{N-1}[1+\tau_jG_j]-1}-\frac{\sum_{i=0}^{k-1}\tau_i\prod_{j=i+1}^{N-1}[1+\tau_jG_j]}{\sum_{i=0}^{N-1}\tau_i\prod_{j=i+1}^{N-1}[1+\tau_jG_j]}$$

> **Apparent misprint.** The book prints the product in the last denominator with upper limit $N$. There is no $G_N$ in this swap, and the derivation in [Question 33.12](#question-3312) gives $N-1$. A numerical derivative of $\ln s$ on an uneven test curve matches the $N-1$ version to 9 digits, and does not match a version with an extra factor.

**Freezing** $G_j(t)=G_j(0)$ gives the volatility to use in the standard swaption model (Section 29.3):
$$\boxed{\sigma_{\text{swap}}=\sqrt{\frac1{T_0}\int_0^{T_0}\sum_{q=1}^p\left[\sum_{k=0}^{N-1}\frac{\tau_k\beta_{k,q}(t)G_k(0)\gamma_k(0)}{1+\tau_kG_k(0)}\right]^2dt}}\tag{33.18}$$
If swap and cap accrual periods match, $\beta_{k,q}(t)$ is the cap forward-rate component for time to maturity $T_k-t$, read from a table such as Table 33.5. The integral is then just a sum over annual steps.

**What the formula says.** Define $w_k=\tau_kG_k\gamma_k/(1+\tau_kG_k)$. The swap rate's volatility is a weighted sum of forward rate volatilities, added **factor by factor** and only then squared. For a 5-year swap starting in 5 years on the flat 5% curve, the weights are $0.220,\ 0.210,\ 0.200,\ 0.190,\ 0.181$. They sum to 1, with slightly more weight on early rates.

**Accuracy.** At-the-money payer swaptions on $\$100$ with Hull's data. Simulation: 500,000 antithetic paths, standard error 0.002–0.004.

| Option × swap (years) | Factors | $\sigma_{\text{swap}}$ from (33.18) | Approximate price | Simulated price |
|---|---:|---:|---:|---:|
| 1 × 9 | 1 | 15.81% | 2.172 | 2.159 |
| 1 × 9 | 2 | 15.23% | 2.092 | 2.077 |
| 1 × 9 | 3 | 15.01% | 2.062 | 2.045 |
| 3 × 3 | 1 | 17.60% | 1.453 | 1.448 |
| 3 × 3 | 3 | 17.46% | 1.441 | 1.436 |
| 5 × 5 | 1 | 15.75% | 2.408 | 2.401 |
| 5 × 5 | 2 | 15.56% | 2.380 | 2.372 |
| 5 × 5 | 3 | 15.41% | 2.357 | 2.347 |

The approximation is within 1% throughout, though slightly high.

> **Factors move swaptions and ratchets in opposite directions.** More factors mean lower correlation. A swap rate is an *average* of forward rates, so lower correlation reduces its volatility. A ratchet pays on a *difference* between rates, so lower correlation raises its value.

### 4.3 Swaps with Longer Accrual Periods than Caps
Caps often reset quarterly while swaps pay semiannually or annually. Split each swap accrual period $j$ into $M$ subperiods $\tau_{j,m}$, with forward rates $G_{j,m}$:
$$\tau_j=\sum_{m=1}^M\tau_{j,m},\qquad1+\tau_jG_j(t)=\prod_{m=1}^M\left[1+\tau_{j,m}G_{j,m}(t)\right]$$
$$\sigma_{\text{swap}}=\sqrt{\frac1{T_0}\int_0^{T_0}\sum_{q=1}^p\left[\sum_{k=0}^{N-1}\sum_{m=1}^M\frac{\tau_{k,m}\beta_{k,m,q}(t)G_{k,m}(0)\gamma_k(0)}{1+\tau_{k,m}G_{k,m}(0)}\right]^2dt}\tag{33.19}$$

> **Apparent misprint.** The book's outer sum starts at "$k=n$". It should be $k=0$, as in (33.18). The derivation is [Question 33.13](#question-3313).

**A small consequence.** Volatilities are not portable between tenors. On a flat 5% curve, perfectly correlated quarterly rates with 20% volatility imply a volatility of 20.38% for the *annual* rate, because compounding makes the annual rate slightly convex in the quarterly rates.

### 4.4 Calibration
Two sets of numbers are needed, and they come from different places:

| Parameter | Economic content | Usual source |
|---|---|---|
| $\Lambda_j$ | Total volatility by time to maturity | **Current market prices** |
| Split into $\lambda_{j,q}$ | Correlation between rates | **Historical data** (principal components) |

**From $\Lambda$ to $\lambda$.** Principal components analysis (Section 22.9) of forward rate changes gives
$$\Delta F_j=\sum_{q=1}^M\alpha_{j,q}x_q$$
where $\alpha_{j,q}$ is a factor loading, $x_q$ a factor score and $s_q$ its standard deviation. If all $M$ factors are kept, $\lambda_{j,q}=\alpha_{j,q}s_q$. With $p<M$ factors, rescale so that $\Lambda_j=\sqrt{\sum_q\lambda_{j,q}^2}$ still holds:
$$\boxed{\lambda_{j,q}=\frac{\Lambda_j\,s_q\,\alpha_{j,q}}{\sqrt{\sum_{q=1}^ps_q^2\alpha_{j,q}^2}}}\tag{33.20}$$

*Example (illustrative inputs).* $s_1=12$, $s_2=5$:

| Rate | $\alpha_{j,1}$ | $\alpha_{j,2}$ | $\Lambda_j$ | $\lambda_{j,1}$ | $\lambda_{j,2}$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.30 | −0.50 | 18% | 14.78% | −10.27% |
| 2 | 0.35 | −0.10 | 17% | 16.88% | −2.01% |
| 3 | 0.36 | 0.35 | 15% | 13.90% | 5.63% |

**Finding the $\Lambda$'s.** Equation (33.11) would fit caplets exactly, but Hull warns that it often leads to wild swings, and sometimes no solution exists. For example, caplet volatilities of 25% and 17% require $\Lambda_1^2=2(0.17)^2-(0.25)^2=-0.0047$.

The usual method is a penalized least-squares fit, as in Section 32.6:
$$\min_\Lambda\ \sum_i(U_i-V_i)^2+\mathcal P,\qquad\mathcal P=\sum_iw_{1,i}(\Lambda_{i+1}-\Lambda_i)^2+\sum_iw_{2,i}(\Lambda_{i+1}+\Lambda_{i-1}-2\Lambda_i)^2$$
$U_i$ is the market price and $V_i$ the model price of calibrating instrument $i$, typically a cap or European swaption. The first penalty discourages **slope**, the second **curvature**. Because (33.18) and (33.19) are fast, the Levenberg–Marquardt procedure is feasible for swaptions.

**Why the penalty matters** *(beyond Hull)*. Move the Table 33.1 volatilities from year 2 onward alternately by $+0.4$ and $-0.4$ points, a small amount of quote noise:

| Year $k$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Noisy $\sigma_k$ (%) | 15.50 | 18.65 | 17.51 | 18.14 | 16.87 | 17.19 | 15.90 | 16.41 | 15.36 | 15.94 |
| Exact $\Lambda_{k-1}$ (%) | 15.50 | 21.34 | 14.97 | 19.91 | 10.33 | 18.71 | **none** | 19.61 | **none** | 20.43 |
| Penalized $\Lambda_{k-1}$ (%) | 15.92 | 19.62 | 18.23 | 16.92 | 15.19 | 14.24 | 13.54 | 13.63 | 13.87 | 14.56 |

The penalized fit (on volatilities, $w_1=w_2=0.02$) misses the noisy quotes by 0.46 points on average, about the size of the noise, and stays close to the true hump.

### 4.5 Volatility Skews
Broker quotes often show a **skew**: implied Black volatility declines as the strike rises. The CEV version of the model captures it:
$$dF_i(t)=\cdots+\sum_{q=1}^p\zeta_{i,q}(t)\,F_i(t)^\alpha\,dz_q,\qquad0<\alpha<1\tag{33.21}$$
Caps and floors then have analytic values based on the noncentral $\chi^2$ distribution, and there are approximations for swaptions like those above.

**Implied volatilities** *(beyond Hull)*: 5-year caplet, $F=5\%$, each model scaled to 20% at the money:

| Strike | 3% | 4% | 5% | 6% | 7% | 8% |
|---|---:|---:|---:|---:|---:|---:|
| $\alpha\to1$ (lognormal) | 20.0% | 20.0% | 20.0% | 20.0% | 20.0% | 20.0% |
| $\alpha=0.75$ | 21.3% | 20.6% | 20.0% | 19.6% | 19.2% | 18.9% |
| $\alpha=0.50$ | 22.7% | 21.1% | 20.0% | 19.1% | 18.4% | 17.7% |
| $\alpha=0.25$ | 24.1% | 21.7% | 20.0% | 18.7% | 17.6% | 16.7% |

CEV gives a **skew but not a smile**. A smile needs stochastic volatility, such as SABR (Section 27.2).

### 4.6 Bermudan Swaptions
A Bermudan swaption can be exercised on some or all of the swap's payment dates. It is hard for BGM, because simulation runs forward while early exercise is decided backward. Hull mentions two solutions from Section 27.8:

| Method | Idea |
|---|---|
| Longstaff–Schwartz (least squares) | The value of continuing is a polynomial in the values of the factors, fitted by regression |
| Andersen (parameterized boundary) | Optimize an exercise boundary. Good results when the decision depends only on the option's intrinsic value |

In practice, Hull reports that most traders use one-factor no-arbitrage models. Whether one factor is accurate enough has been **controversial**: compare Andersen and Andreasen, "Fact or Fiction", with Longstaff, Santa-Clara and Schwartz, "Throwing Away a Billion Dollars".

**Illustration** *(beyond Hull)*. The right to enter a payer swap at 5.127% ending in year 10, exercisable at years 1 to 9, valued by least squares (a lower bound; s.e. 0.005):

| Factors | Best European (year 3) | Bermudan | Premium |
|---:|---:|---:|---:|
| 1 | 2.76 | 3.94 | 1.17 |
| 2 | 2.69 | 3.88 | 1.19 |
| 3 | 2.67 | 3.85 | 1.19 |

The premium for early exercise barely moves here. What moves is the European part, because these three models were matched to **caps**, not swaptions. If each had been recalibrated to European swaptions, the comparison would look different, and this is at the heart of the controversy.

---

## 5. Section 33.3 — Agency Mortgage-Backed Securities

### 5.1 What Makes an Agency MBS Special
An agency MBS is like the ABS of Chapter 8, but payments are **guaranteed** by a government-related agency such as GNMA or FNMA. Investors are protected against default, so the main risk is something else: **prepayment**.

U.S. mortgages typically last 30 years and can be prepaid at any time. The householder therefore has a 30-year **American-style option to put the mortgage back to the lender at face value**. Investors have *sold* this option, and they require a higher yield to compensate.

| Reason to prepay | Depends on rates? |
|---|---|
| Refinancing at a lower rate | Strongly |
| Selling the house | Weakly |

A **prepayment function** gives expected prepayments at time $t$ in terms of the yield curve at $t$ and other variables. It is very unreliable for one mortgage. For a large pool of similar mortgages, a law of large numbers makes it much more useful.

> **Exercise is not optimal in the Black–Scholes sense.** People move when rates are high and forget to refinance when rates are low. That is why prepayments are modeled *statistically* rather than by solving for an optimal exercise boundary.

### 5.2 Pass-Throughs and CMOs
In a **pass-through**, all investors receive the same return and bear the same prepayment risk.

In a **collateralized mortgage obligation (CMO)**, principal goes to classes in order:

```
   All principal (scheduled + prepaid)
                 |
                 v
        +-----------------+   first dollar of principal
        |     Class A     |   shortest life, MOST prepayment risk
        +-----------------+
                 | after A is fully repaid
                 v
        +-----------------+
        |     Class B     |
        +-----------------+
                 | after B is fully repaid
                 v
        +-----------------+
        |     Class C     |   longest life, protected by A and B
        +-----------------+
```

A CMO distributes **prepayment** risk in the way the ABS of Chapter 8 distributes **credit** risk. The aim is to create securities that suit institutional investors better.

**The sizes matter.** Hull's example: class C bears very little prepayment risk with par values 400/300/100, and rather more with 100/200/500. Average lives in years, by constant annual prepayment rate (CPR), for a new 30-year 6% pool *(beyond Hull)*:

| CPR | A (400) | B (300) | C (100) | A (100) | B (200) | C (500) |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 12.7 | 24.9 | 29.1 | 4.4 | 13.4 | 24.6 |
| 6% | 4.0 | 14.4 | 25.5 | 0.9 | 3.9 | 15.2 |
| 15% | 1.8 | 6.9 | 16.1 | 0.4 | 1.7 | 8.1 |
| 30% | 0.9 | 3.4 | 8.3 | 0.2 | 0.8 | 4.0 |

Moving from 0% to 6% CPR shortens class C by 3.6 years in the first structure and by 9.4 years in the second. At high speeds even a well-protected class C shortens sharply. Subordination reduces prepayment risk; it does not remove it.

### 5.3 Valuation
Monte Carlo simulation of Treasury rates is the usual method, and HJM or BGM can supply the rates. On each trial, for each month:
1. Compute expected prepayments from the current yield curve **and the history of the curve**.
2. Work out the cash flows to the holder.
3. Discount them to time zero at the Treasury rate **plus a spread**.

The value is the average across trials.

**Why simulation rather than a tree?** The cash flow depends on the remaining balance, which depends on every past rate. A pool that has already lived through a refinancing wave behaves differently, a pattern called *burnout*.

**Worked model** *(beyond Hull; illustrative parameters)*. A 30-year pool; borrowers pay 6% and investors receive 5.5%. The Treasury curve is flat at $y$. Rates follow the HJM model with $s=1\%\times e^{-0.05(T-t)}$. The mortgage rate is the 10-year rate plus 150 bp. The CPR rises from 6% to 50% as the refinancing gain grows, with a 30-month ramp-up. No extra spread is used.

| Treasury curve $y$ | IO | PO | Pass-through |
|---:|---:|---:|---:|
| 2.5% | 16.49 | 91.19 | 107.68 |
| 3.5% | 21.84 | 83.41 | 105.25 |
| 4.5% | 29.86 | 72.22 | 102.09 |
| 5.5% | 35.27 | 62.15 | 97.42 |
| 6.5% | 36.83 | 55.00 | 91.83 |

**Negative convexity.** From 4.5%, a 2-point *rise* costs 10.3 points, but a 2-point *fall* gains only 5.6.

| At $y=4.5\%$ | Effective duration | Effective convexity |
|---|---:|---:|
| Prepayments respond to rates | 3.85 | **−163** |
| Prepayment speeds frozen | 5.28 | +49 |

Freezing the speeds turns the MBS into an ordinary amortizing bond. The difference is the option that investors have sold.

### 5.4 Business Snapshot 33.1 — IOs and POs
A **stripped MBS** sends all principal to the **PO** (principal only) class and all interest to the **IO** (interest only) class.

| | PO | IO |
|---|---|---|
| Total cash received | Fixed | **Uncertain** |
| Timing | Uncertain | Uncertain |
| Prepayments rise | Gains: principal arrives sooner | Loses: interest stops |
| Prepayments fall | Loses | Gains |

Per $\$100$ of principal, constant CPR, discounting at 4.5%:

| CPR | IO total cash | IO value | PO total cash | PO value |
|---:|---:|---:|---:|---:|
| 0% | 106.2 | 67.15 | 100.0 | 44.95 |
| 6% | 58.3 | 41.68 | 100.0 | 65.84 |
| 15% | 30.3 | 24.53 | 100.0 | 79.89 |
| 30% | 15.0 | 13.40 | 100.0 | 89.02 |

In the model above, the IO has an effective duration of about $-25$: it is a rare fixed-income security that *rises* when rates rise. The PO's is about $+16$. This makes IOs useful as hedges, and dangerous when prepayment models are wrong.

### 5.5 Option-Adjusted Spread
The **OAS** is the spread over Treasury yields that the instrument provides *after all options have been taken into account*.

**Procedure.** Price the instrument by simulation, discounting at Treasury rates plus a trial spread. Compare with the market price. Iterate until they agree. That spread is the OAS.

**Example** (same model, $y=4.5\%$, market price 100):

| Measure | Value | Rates assumed |
|---|---:|---|
| Zero-volatility spread | 98.7 bp | One path: forwards are realized |
| **OAS** | **39.4 bp** | All simulated paths |
| Difference: cost of the prepayment option | 59.3 bp | |

More than half of the apparent extra yield is payment for the option sold.

> **OAS is model dependent.** Two dealers with different prepayment functions will quote different OASs for the same bond at the same price. A high OAS can mean a cheap bond, or a prepayment model that is wrong.

### 5.6 PSA Benchmark, PAC vs. Companion Tranches & Effective Duration/Convexity *(beyond Hull)*

- **Public Securities Association (PSA) Prepayment Benchmark:** Defines a standard seasoning ramp ($100\%\text{ PSA}$): Conditional Prepayment Rate starts at $0.2\%$ in month 1, rises by $0.2\%$ per month through month 30, and stays flat at $6.0\%$ thereafter:
  $$\text{CPR}_t^{(100\%\text{ PSA})} = \min(0.06,\; 0.002\,t), \qquad \text{SMM}_t = 1 - (1 - \text{CPR}_t)^{1/12}$$
  A $k\%\text{ PSA}$ speed scales $\text{CPR}_t$ linearly: $\text{CPR}_t = \frac{k}{100}\min(0.06, 0.002\,t)$ (e.g., $150\%\text{ PSA} \implies 9\%$ terminal CPR).
- **Planned Amortization Class (PAC) & Companion (Support) Tranches:** A PAC tranche receives a fixed scheduled principal amortization as long as realized prepayment speeds remain inside a specified **PAC collar** (e.g., $100\%\text{--}250\%\text{ PSA}$). Excess or shortfall principal prepayments are absorbed by **Companion (Support) tranches**, giving PAC investors low prepayment/extension risk at lower yield while concentrating negative convexity in Companion tranches (until the collar breaks and the PAC becomes an ordinary sequential tranche).
- **Effective Duration and Effective Convexity (OAS-Consistent Numerical Derivatives):** Because cash flows $CF_t(y)$ change when rates shift, closed-form Macaulay duration fails and numerical parallel curve bumps $\pm\Delta y$ holding OAS fixed are required:
  $$D_{\text{eff}} = \frac{P_- - P_+}{2 P_0 \Delta y}, \qquad C_{\text{eff}} = \frac{P_+ + P_- - 2 P_0}{P_0 (\Delta y)^2}$$

---

## 6. Advanced Quantitative Extensions & Practitioner Topics

*These topics go beyond Hull.*

### 6.1 Why Not Lognormal Instantaneous Forward Rates?
It is tempting to set $s(t,T)=\sigma F(t,T)$ in HJM. The drift is then
$$m(t,T)=\sigma^2F(t,T)\int_t^TF(t,\tau)\,d\tau$$
This is roughly **quadratic** in the level of rates. Such rates can become infinite in finite time with positive probability, and the model breaks down. HJM's authors knew this, and it was a real obstacle to a theory consistent with Black's caplet formula.

BGM avoids it. In (33.10) the level enters only through
$$0<\frac{\delta_iF_i}{1+\delta_iF_i}<1$$
so the growth rate of $F_k$ is **bounded**. Simple compounding over a finite period is what makes lognormal rates, and therefore Black's formula for caplets, arbitrage-free.

### 6.2 Choosing the Measure: Rolling or Terminal
Only the drift depends on the numeraire. By the same telescoping argument, with $\rho$-weighted volatilities $\zeta_i\cdot\zeta_k=\sum_q\zeta_{i,q}\zeta_{k,q}$:

| Numeraire | Growth rate of $F_k$ |
|---|---|
| $P(t,t_{k+1})$ (natural) | $0$ |
| Rolling CD | $+\displaystyle\sum_{i=m(t)}^k\frac{\delta_iF_i}{1+\delta_iF_i}\,\zeta_i\cdot\zeta_k$ |
| $P(t,t_N)$ (terminal) | $-\displaystyle\sum_{i=k+1}^{N-1}\frac{\delta_iF_i}{1+\delta_iF_i}\,\zeta_i\cdot\zeta_k$ |

Prices cannot depend on this choice. At-the-money caplets, three factors, simulated in the terminal measure with $t_N=11$ years (200,000 paths):

| Caplet start | 1 | 5 | 10 |
|---|---:|---:|---:|
| Terminal measure (s.e.) | 0.2887 (0.0009) | 0.5803 (0.0024) | 0.5718 (0.0022) |
| Black | 0.2866 | 0.5815 | 0.5741 |

The rolling measure spreads the drift approximation's error more evenly across rates. The terminal measure concentrates it on the *early* rates, which have the most terms in the sum. The first column is consistent with this, although a gap of 2.3 standard errors is only weak evidence.

**Better drift: predictor–corrector.** Compute the drift at $t_j$, take a trial step, recompute the drift with the trial rates, and repeat the step with the average drift and the *same* random numbers. This removes most of the bias for almost no extra programming.

### 6.3 Between HJM and a Tree: Markov Representations
HJM is not doomed to $2^n$ nodes. If volatility is **separable**,
$$s(t,T)=\sigma_r(t)\,e^{-\int_t^T\kappa(u)du}$$
where $\sigma_r(t)$ may even be random, the entire curve depends on just **two** state variables (Cheyette; Ritchken and Sankarasubramanian):
$$dx=(y-\kappa x)\,dt+\sigma_r\,dz,\qquad dy=(\sigma_r^2-2\kappa y)\,dt,\qquad r(t)=F(0,t)+x(t)$$
$$P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\left[-B(t,T)\,x-\tfrac12B(t,T)^2\,y\right],\qquad B(t,T)=\int_t^Te^{-\int_t^u\kappa}\,du$$
The variable $y$ is accumulated variance. If $\sigma_r$ is deterministic, so is $y$, and we return to Hull–White: [Question 33.4](#question-334) confirms $y(t)=\frac{\sigma^2}{2a}(1-e^{-2at})$. If $\sigma_r$ depends on $x$, we get a skew while keeping a low-dimensional model. This is a popular compromise for Bermudan swaptions.

### 6.4 From LIBOR to SOFR: Backward-Looking Rates
A SOFR or SONIA rate compounded in arrears is not fixed at $t_k$. Its uncertainty shrinks gradually during $[t_k,t_{k+1}]$. The **generalized forward market model** of Lyashenko and Mercurio (2019, in Hull's reading list) adds one ingredient to BGM: the volatility of $F_k$ is multiplied by a decay function
$$g_k(t)=\min\left(1,\ \frac{(t_{k+1}-t)^+}{\delta_k}\right)$$

| | LIBOR market model | Forward market model |
|---|---|---|
| $F_k$ stops moving at | $t_k$ | $t_{k+1}$ |
| Rate at $t_{k+1}$ | Set in advance | Compounded in arrears |
| Natural single measure | Rolling CD | Money market account (classic risk-neutral) |
| Caplet variance, constant $\zeta$ | $\zeta^2t_k$ | $\zeta^2\left(t_k+\frac{\delta_k}3\right)$ for linear decay |

Under the money market numeraire the drift has the form of (33.15), but the current, partly fixed period is included in the sum with its decayed volatility. The model gives both forward-looking and backward-looking rates consistently. The $\delta/3$ result was derived in Section 7.5 of the Chapter 29 guide, where it is compared with Hull's midpoint rule.

### 6.5 Caps versus Swaptions: Not Quite Compatible
If forward rates are lognormal, swap rates (roughly weighted sums of them) are not exactly lognormal. Black's formula for caps and Black's formula for swaptions therefore **cannot both be exactly right** in one model. Jamshidian's *swap market model* makes swap rates lognormal instead, and then caplets lose their exact formula.

The conflict is small in practice, as the table in [4.2](#42-european-swaptions-an-analytic-approximation) shows. The important consequence is economic: with cap volatilities fixed, a swaption price is a statement about **correlation**, so relative value trades between caps and swaptions are correlation trades.

### 6.6 Practical Guide to Model Choice

| Product | Main risk | Reasonable model |
|---|---|---|
| Caps, European swaptions | Volatility level and smile | Black, Bachelier or SABR (Ch. 29) |
| Bermudan swaptions | Joint behaviour of swap rates over time | One-factor Hull–White or Cheyette, calibrated to European swaptions; BGM as a check |
| Ratchet, sticky, flexi caps | Forward volatility and correlation | BGM with 2–3 factors |
| Spread options on long and short rates | Decorrelation | Multi-factor BGM |
| Agency MBS, IO, PO | Prepayment model, then rates | HJM, BGM or Hull–White with simulation |

**Warnings from practice.**
1. **Forward volatility is a model output.** Two models can match all caps today and disagree about next year's volatilities. The stationary $\Lambda_{k-m(t)}$ assumption is a choice, not a fact.
2. **Few factors flatter correlation.** With 2 or 3 factors, neighbouring rates stay almost perfectly correlated, so spread options on nearby rates may be underpriced.
3. **Greeks from simulation are noisy.** Reuse the same random numbers for bumped runs, or use pathwise methods.
4. **Negative rates.** Lognormal BGM fails. Use a shifted version ($F_k+\text{shift}$ lognormal) or a normal version.

### 6.7 Formal Proofs: HJM Leibniz Derivation, Terminal/Spot LMM Measures, Rebonato Weight-Freezing, FMM SDEs & Predictor–Corrector Equations *(beyond Hull)*

1. **HJM Drift Directly from $P(t,T) = \exp\!\big(-\int_t^T F(t,\tau)\,d\tau\big)$:**
   Let $dF(t,T) = m(t,T)\,dt + \sum_k s_k(t,T)\,dz_k(t)$ and $Y(t,T) = -\int_t^T F(t,\tau)\,d\tau$. Applying the stochastic Leibniz rule gives:
   $$dY(t,T) = \left[F(t,t) - \int_t^T m(t,\tau)\,d\tau\right]dt - \sum_k\left(\int_t^T s_k(t,\tau)\,d\tau\right)dz_k(t)$$
   With $r(t) = F(t,t)$ and $P = e^Y$, Itô's lemma yields $\frac{dP}{P} = dY + \frac{1}{2}(dY)^2$. Setting the risk-neutral drift of $P(t,T)/B(t)$ to zero requires:
   $$r(t) - \int_t^T m(t,\tau)\,d\tau + \frac{1}{2}\sum_k\left(\int_t^T s_k(t,\tau)\,d\tau\right)^2 = r(t) \implies \int_t^T m(t,\tau)\,d\tau = \frac{1}{2}\sum_k\left(\int_t^T s_k(t,\tau)\,d\tau\right)^2$$
   Differentiating with respect to $T$ directly produces $m(t,T) = \sum_k s_k(t,T)\int_t^T s_k(t,\tau)\,d\tau$. $\blacksquare$

2. **Radon–Nikodym Proof of Terminal ($\mathbb{Q}^{T_N}$) and Spot ($\mathbb{Q}^{\text{spot}}$) LMM Drifts:**
   Under its natural measure $\mathbb{Q}^{t_{k+1}}$, $F_k(t)$ is a martingale: $dF_k/F_k = \boldsymbol{\zeta}_k(t)\cdot d\mathbf{z}^{(k+1)}$. To switch to the terminal numeraire $P(t, t_N)$, observe the exact numeraire ratio:
   $$\frac{P(t, t_{k+1})}{P(t, t_N)} = \prod_{j=k+1}^{N-1} \big(1 + \delta_j F_j(t)\big) \implies d\ln\!\left(\frac{P(t, t_{k+1})}{P(t, t_N)}\right) = (\cdots)\,dt + \sum_{j=k+1}^{N-1} \frac{\delta_j F_j(t)}{1 + \delta_j F_j(t)}\boldsymbol{\zeta}_j(t)\cdot d\mathbf{z}$$
   By Girsanov's change-of-numeraire theorem (Ch. 28), shifting from $\mathbb{Q}^{t_{k+1}}$ to $\mathbb{Q}^{T_N}$ shifts the drift of $F_k$ by $-\operatorname{Cov}\big(\frac{dF_k}{F_k}, d\ln\frac{P(t,t_{k+1})}{P(t,t_N)}\big) = -\sum_{j=k+1}^{N-1}\frac{\delta_j F_j}{1+\delta_j F_j}\boldsymbol{\zeta}_j\cdot\boldsymbol{\zeta}_k\,dt$. Analogously, switching from $\mathbb{Q}^{t_{k+1}}$ to the rolling spot numeraire $B^*(t)$ uses $\frac{P(t,t_{m(t)})}{P(t,t_{k+1})} = \prod_{i=m(t)}^{k}(1 + \delta_i F_i(t))$, reversing the sign to $+\sum_{i=m(t)}^{k}\frac{\delta_i F_i}{1+\delta_i F_i}\boldsymbol{\zeta}_i\cdot\boldsymbol{\zeta}_k\,dt$.

3. **Rebonato's (1998) Weight-Freezing Swaption Formula:**
   Write the forward swap rate $S(t) = \sum_{k=a}^{b-1} w_k(t) F_k(t)$ with annuity weights $w_k(t) = \frac{\delta_k P(t,t_{k+1})}{\sum_{j=a}^{b-1}\delta_j P(t,t_{j+1})}$. Freezing $w_k(t) \approx w_k(0)$ (since weights vary much less than $F_k$), $\frac{dS(t)}{S(t)} \approx \sum_{k=a}^{b-1} \frac{w_k(0) F_k(0)}{S(0)}\frac{dF_k(t)}{F_k(t)}$. Integrating instantaneous variance over $[0, T_0]$ yields:
   $$\sigma_{\text{swap}}^2 \approx \sum_{i=a}^{b-1}\sum_{j=a}^{b-1} \frac{w_i(0) w_j(0) F_i(0) F_j(0)}{S(0)^2\,T_0}\int_0^{T_0} \boldsymbol{\zeta}_i(t)\cdot\boldsymbol{\zeta}_j(t)\,dt$$

4. **Lyashenko–Mercurio (2019) Forward Market Model (FMM) SDEs:**
   Let $R_k(t)$ be the forward backward-looking compounded RFR over $[t_k, t_{k+1}]$ and $B(t)$ the continuous bank-account numeraire. Under $\mathbb{Q}^B$, $R_k(t)$ remains stochastic inside $[t_k, t_{k+1}]$ with decayed volatility $\tilde{\boldsymbol{\zeta}}_k(t) = g_k(t)\boldsymbol{\zeta}_k(t)$ where $g_k(t) = \min\big(1, \frac{(t_{k+1}-t)^+}{\delta_k}\big)$:
   $$\frac{dR_k(t)}{R_k(t)} = \left(\sum_{j=\eta(t)}^{k} \frac{\delta_j R_j(t)}{1 + \delta_j R_j(t)}\,\tilde{\boldsymbol{\zeta}}_j(t)\cdot\tilde{\boldsymbol{\zeta}}_k(t)\right)dt + \tilde{\boldsymbol{\zeta}}_k(t)\cdot d\mathbf{W}_t^{\mathbb{Q}^B}$$
   where $\eta(t)$ is the index of the *currently accruing* period ($t_{\eta(t)} \le t < t_{\eta(t)+1}$).

5. **Predictor–Corrector (Glasserman–Zhao) Log-Euler Discretization:**
   Let $X_k = \ln F_k$ and $\mu_k(\mathbf{F}(t_j))$ be the exact state-dependent drift of $F_k/F_k$. Over $[t_j, t_{j+1}]$ with $\Delta W_j \sim \mathcal{N}(0, \Delta t)$:
   - *Predictor:* $\hat{X}_k = X_k(t_j) + \big[\mu_k(\mathbf{F}(t_j)) - \tfrac{1}{2}\|\boldsymbol{\zeta}_k\|^2\big]\Delta t + \boldsymbol{\zeta}_k\cdot\Delta\mathbf{W}_j$, $\hat{F}_k = e^{\hat{X}_k}$.
   - *Corrector:* $X_k(t_{j+1}) = X_k(t_j) + \big[\tfrac{1}{2}\big(\mu_k(\mathbf{F}(t_j)) + \mu_k(\hat{\mathbf{F}})\big) - \tfrac{1}{2}\|\boldsymbol{\zeta}_k\|^2\big]\Delta t + \boldsymbol{\zeta}_k\cdot\Delta\mathbf{W}_j$.
   This cuts discretization drift bias from $\mathcal{O}(\Delta t)$ to $\mathcal{O}(\Delta t^2)$ without drawing extra random variates, keeping multi-year LMM steps accurate even at $\Delta t = 0.25\text{--}0.50\text{ yr}$.

---

## 7. Complete Worked Solutions to All Practice Questions (33.1–33.14)

> **Conventions.** Questions are paraphrased. Proofs give every step that Hull leaves to the reader.

### Question 33.1
**Problem:** Explain the difference between a Markov and a non-Markov model of the short rate.

**Solution:**
- **Markov:** the probability distribution of the future short rate depends only on its value *now*. How it got there is irrelevant. Vasicek, CIR, Ho–Lee and Hull–White one-factor are examples.
- **Non-Markov:** the distribution also depends on the **path** followed by the rate. The general HJM model is an example.

**Practical consequence.** A Markov short rate can be represented by a *recombining* tree: an up move followed by a down move ends at the same node as down followed by up. With a non-Markov rate the two paths have different futures, so they need different nodes. The tree has $2^n$ nodes after $n$ steps and simulation is usually needed instead.

---

### Question 33.2
**Problem:** Prove the drift–volatility relationship (33.6) for the multifactor HJM model.

**Solution:**
**Step 1.** In the traditional risk-neutral world with independent $dz_k$:
$$\frac{dP(t,T)}{P(t,T)}=r(t)\,dt+\sum_kv_k(t,T,\Omega_t)\,dz_k$$
**Step 2.** By Itô's lemma, since the factors are independent the variances add:
$$d\ln P(t,T)=\left[r(t)-\tfrac12\sum_kv_k(t,T,\Omega_t)^2\right]dt+\sum_kv_k(t,T,\Omega_t)\,dz_k$$
**Step 3.** From (33.2),
$$df(t,T_1,T_2)=\frac{\sum_k\left[v_k(t,T_2,\Omega_t)^2-v_k(t,T_1,\Omega_t)^2\right]}{2(T_2-T_1)}dt+\sum_k\frac{v_k(t,T_1,\Omega_t)-v_k(t,T_2,\Omega_t)}{T_2-T_1}\,dz_k$$
**Step 4.** Put $T_1=T$, $T_2=T+\Delta T$ and let $\Delta T\to0$:
$$dF(t,T)=\sum_kv_k\frac{\partial v_k}{\partial T}\,dt-\sum_k\frac{\partial v_k}{\partial T}\,dz_k$$
**Step 5.** The coefficient of $dz_k$ is $s_k=-\partial v_k/\partial T$. Since $v_k(t,t,\Omega_t)=0$,
$$v_k(t,T,\Omega_t)=-\int_t^Ts_k(t,\tau,\Omega_t)\,d\tau$$
**Step 6.** The two minus signs cancel in the drift:
$$m(t,T,\Omega_t)=\sum_kv_k\frac{\partial v_k}{\partial T}=\sum_ks_k(t,T,\Omega_t)\int_t^Ts_k(t,\tau,\Omega_t)\,d\tau\qquad\blacksquare$$

---

### Question 33.3
**Problem:** Show that a constant forward rate volatility $s(t,T)=\sigma$ in HJM gives a process for bond prices consistent with the Ho–Lee model of Chapter 32.

**Solution:**
**Bond price process.** With $s=\sigma$, $|v(t,T)|=\int_t^T\sigma\,d\tau=\sigma(T-t)$. Hence
$$dP(t,T)=r\,P(t,T)\,dt-\sigma(T-t)P(t,T)\,dz$$
In Ho–Lee, $P(t,T)=A(t,T)e^{-r(T-t)}$ and $dr=\theta(t)\,dt+\sigma\,dz$. Itô's lemma gives a $dz$ coefficient of $-(T-t)\sigma P$, and the risk-neutral return is $r$. **The two processes are the same.**

**Going further: recover $\theta(t)$ and $A(t,T)$.** The HJM drift is $m(t,T)=\sigma^2(T-t)$. Integrate from 0 to $t$:
$$F(t,T)=F(0,T)+\sigma^2t\left(T-\frac t2\right)+\sigma z(t)$$
Setting $T=t$:
$$r(t)=F(0,t)+\tfrac12\sigma^2t^2+\sigma z(t)\ \Rightarrow\ dr=\left[F_t(0,t)+\sigma^2t\right]dt+\sigma\,dz$$
This is $\theta(t)=F_t(0,t)+\sigma^2t$, equation (32.2) ✓

Eliminate $z(t)$: $F(t,T)=F(0,T)-F(0,t)+r(t)+\sigma^2t(T-t)$. Then
$$\ln P(t,T)=-\int_t^TF(t,u)\,du=\ln\frac{P(0,T)}{P(0,t)}+(T-t)F(0,t)-\tfrac12\sigma^2t(T-t)^2-r(t)(T-t)$$
This is equation (32.3) ✓ $\blacksquare$

---

### Question 33.4
**Problem:** Show that $s(t,T)=\sigma e^{-a(T-t)}$ in HJM gives a process for bond prices consistent with the Hull–White model of Chapter 32.

**Solution:**
**Bond price process.**
$$|v(t,T)|=\int_t^T\sigma e^{-a(\tau-t)}\,d\tau=\sigma\,\frac{1-e^{-a(T-t)}}a=\sigma B(t,T)$$
$$dP(t,T)=r\,P(t,T)\,dt-\sigma B(t,T)P(t,T)\,dz$$
In Hull–White, $P=A(t,T)e^{-B(t,T)r}$ and $r$ has standard deviation $\sigma$, so Itô's lemma gives the same $dz$ coefficient, and the return is $r$. **The two processes are the same.**

**Going further: recover $\theta(t)$.** The drift is $m(t,T)=\frac{\sigma^2}a\left[e^{-a(T-t)}-e^{-2a(T-t)}\right]$. Setting $T=t$ in the integrated process:
$$r(t)=F(0,t)+\underbrace{\frac{\sigma^2}{2a^2}\left(1-e^{-at}\right)^2}_{\phi(t)}+\underbrace{\sigma\int_0^te^{-a(t-\tau)}\,dz(\tau)}_{x(t)}$$
Here $dx=-ax\,dt+\sigma\,dz$ and $x=r-F(0,t)-\phi(t)$, so $dr=[\theta(t)-ar]\,dt+\sigma\,dz$ with
$$\theta(t)=F_t(0,t)+aF(0,t)+\phi'(t)+a\phi(t)$$
$$\phi'+a\phi=\frac{\sigma^2}{2a}\left(1-e^{-at}\right)\left[2e^{-at}+1-e^{-at}\right]=\frac{\sigma^2}{2a}\left(1-e^{-2at}\right)$$
This is equation (32.5) ✓

**Recover $A(t,T)$.** Let $E=e^{-a(T-t)}$. Eliminating $x(t)$,
$$F(t,T)-F(0,T)=E\left[r(t)-F(0,t)\right]+\frac{\sigma^2}{2a^2}\left(1-e^{-2at}\right)E(1-E)$$
Integrate over maturities from $t$ to $T$, using $\int E(1-E)=\frac{(1-E)^2}{2a}=\frac a2B(t,T)^2$:
$$\ln P(t,T)=\ln\frac{P(0,T)}{P(0,t)}+B(t,T)F(0,t)-\frac{\sigma^2}{4a}\left(1-e^{-2at}\right)B(t,T)^2-B(t,T)\,r(t)$$
The volatility term equals $\frac{1}{4a^3}\sigma^2(e^{-aT}-e^{-at})^2(e^{2at}-1)$, as in (32.8) ✓ $\blacksquare$

---

### Question 33.5
**Problem:** What is the advantage of BGM over HJM?

**Solution:**
BGM is written in terms of forward rates that are **directly relevant to traded instruments**, not instantaneous forward rates that nobody can observe. Two benefits follow:
1. **Inputs are intuitive.** Volatilities refer to the same rates as the Black volatilities quoted for caplets.
2. **Calibration is much easier.** Caplets are matched through (33.11) and European swaptions through the approximation (33.18).

A further theoretical benefit is that lognormal rates are possible ([6.1](#61-why-not-lognormal-instantaneous-forward-rates)). BGM does **not** solve the other problem: like HJM, it cannot be represented by a recombining tree.

---

### Question 33.6
**Problem:** Explain intuitively why a ratchet cap becomes more valuable as the number of factors increases.

**Solution:**
A ratchet caplet pays $\max(R_{j+1}-R_j-s,\,0)$. It is an option on the **difference between two successive rates**.

- With **one factor**, all forward rates are perfectly correlated instantaneously. Rates tend to move together, which limits the dispersion of the difference.
- With **more factors**, the correlation falls. The rates are freer to move apart. The dispersion of the difference rises, and so does the option's value.

Standard deviation of $R_k-R_{k-1}$ in simulation (basis points):

| $k$ | 1 factor | 2 factors | 3 factors |
|---:|---:|---:|---:|
| 2 | 86.8 | 87.0 | 87.4 |
| 5 | 94.0 | 96.3 | 99.3 |
| 10 | 103.9 | 108.1 | 112.5 |

The total volatility of each individual rate is the same in all three models. For $k=1$ there is no effect, because $R_0$ is already known.

---

### Question 33.7
**Problem:** Show that (33.10) reduces to the HJM equation (33.4) as the $\delta_i$ tend to zero.

**Solution:**
Multiply (33.10) by $F_k(t)$:
$$dF_k(t)=\zeta_k(t)F_k(t)\sum_{i=m(t)}^k\frac{\delta_iF_i(t)\,\zeta_i(t)}{1+\delta_iF_i(t)}\,dt+\zeta_k(t)F_k(t)\,dz$$
As $\delta_i\to0$:
- $F_k(t)\to F(t,T)$ with $T=t_k$, the instantaneous forward rate.
- $\zeta_k(t)F_k(t)\to s(t,T)$, the *absolute* standard deviation.
- $1+\delta_iF_i\to1$, and $t_{m(t)}\to t$.
- The sum becomes a Riemann integral: $\sum_i\delta_iF_i\zeta_i\to\int_t^Ts(t,\tau)\,d\tau$.

Therefore
$$dF(t,T)=\left[s(t,T)\int_t^Ts(t,\tau)\,d\tau\right]dt+s(t,T)\,dz$$
which is (33.5). Substituting $s=v_T$ and $\int_t^Ts\,d\tau=v$ gives a drift of $v\,v_T$, which is (33.4) up to the arbitrary sign of $dz$.

The measures also agree: as the periods shrink, the rolling CD becomes the money market account, so the rolling risk-neutral world becomes the traditional one. $\blacksquare$

---

### Question 33.8
**Problem:** Explain why a sticky cap is more expensive than a similar ratchet cap.

**Solution:**
Compare the cap rates:
$$\text{Ratchet: }K_{j+1}=R_j+s\qquad\text{Sticky: }K_{j+1}=\min(R_j,K_j)+s$$
On **every path** and at **every date**, $\min(R_j,K_j)+s\le R_j+s$. The sticky cap rate is never higher, so each sticky caplet pays at least as much. By no-arbitrage the sticky cap must be worth at least as much, whatever the model.

The first caplets are identical. After that the gap widens (Tables 33.2 and 33.3): in year 10, 0.488 against 0.153 with one factor. When rates rise steadily, the ratchet cap rate follows them up, while the sticky cap rate can rise by only $s$ per period.

---

### Question 33.9
**Problem:** Explain why IOs and POs have opposite sensitivities to the rate of prepayments.

**Solution:**
Suppose prepayments accelerate.
- **PO:** the holder receives a fixed total of principal. It now arrives **earlier**, so its present value rises.
- **IO:** interest is paid only on principal still outstanding. Principal disappears faster, so **less interest is ever paid**, and the value falls.

If prepayments slow down, both effects reverse.

*Interest rates:* a fall in rates raises prepayments. It helps the PO twice (earlier cash and lower discounting). For the IO, the loss of cash flow usually outweighs the lower discounting, which is why IOs tend to have negative duration.

---

### Question 33.10
**Problem:** "An option-adjusted spread is analogous to the yield on a bond." Explain.

**Solution:**
| | Bond yield | OAS |
|---|---|---|
| Definition | The discount rate that makes the PV of the cash flows equal the market price | The spread over Treasury rates that makes the *model* price equal the market price |
| Cash flows | Promised, fixed | Depend on the simulated path of rates |
| Found by | Iteration | Iteration, with a simulation at each step |
| Use | Compare bonds | Compare bonds **with embedded options** |

Both turn a price into a single return-like number that is solved for by trial and error. The yield is one constant rate; the OAS is a constant *spread* added to every Treasury rate. The OAS also allows for the options, so instruments with different embedded options can be compared.

*The same caution applies to both:* neither is the return you will certainly earn. The OAS also depends on the prepayment and interest rate models.

---

### Question 33.11
**Problem:** Prove equation (33.15), the multifactor BGM process.

**Solution:**
**Step 1.** With numeraire $P(t,t_{k+1})$, $F_k$ is a martingale:
$$\frac{dF_k(t)}{F_k(t)}=\sum_{q=1}^p\zeta_{k,q}(t)\,dz_q$$
**Step 2.** Let $v_{k,q}$ be the $q$th volatility component of $P(t,t_k)$. Moving to the numeraire $P(t,t_{m(t)})$ changes the market price of risk for factor $q$ from $v_{k+1,q}$ to $v_{m(t),q}$. The growth rate of $F_k$ rises by
$$\sum_{q=1}^p\zeta_{k,q}(t)\left[v_{m(t),q}(t)-v_{k+1,q}(t)\right]$$
**Step 3.** Apply Itô's lemma to $\ln P(t,t_i)-\ln P(t,t_{i+1})=\ln[1+\delta_iF_i(t)]$ and equate coefficients of **each** $dz_q$:
$$v_{i,q}(t)-v_{i+1,q}(t)=\frac{\delta_iF_i(t)\,\zeta_{i,q}(t)}{1+\delta_iF_i(t)}$$
**Step 4.** Sum from $i=m(t)$ to $k$ and substitute:
$$\frac{dF_k(t)}{F_k(t)}=\sum_{i=m(t)}^k\frac{\delta_iF_i(t)\sum_{q=1}^p\zeta_{i,q}(t)\zeta_{k,q}(t)}{1+\delta_iF_i(t)}\,dt+\sum_{q=1}^p\zeta_{k,q}(t)\,dz_q\qquad\blacksquare$$

---

### Question 33.12
**Problem:** Prove formula (33.17) for the variance $V(t)$ of the swap rate.

**Solution:**
**Step 1: write $s$ in terms of the $G$'s.** Divide the numerator and denominator of the swap rate by $P(t,T_N)$. Since $P(t,T_i)/P(t,T_N)=\prod_{j=i}^{N-1}(1+\tau_jG_j)$,
$$s(t)=\frac{\prod_{j=0}^{N-1}[1+\tau_jG_j(t)]-1}{\sum_{i=0}^{N-1}\tau_i\prod_{j=i+1}^{N-1}[1+\tau_jG_j(t)]}$$
**Step 2: take logs.** Write $\Pi=\prod_{j=0}^{N-1}(1+\tau_jG_j)$ and $Q_i=\tau_i\prod_{j=i+1}^{N-1}(1+\tau_jG_j)$. Then $\ln s=\ln(\Pi-1)-\ln\sum_iQ_i$.

**Step 3: differentiate with respect to $G_k$.**
- $\dfrac{\partial\Pi}{\partial G_k}=\dfrac{\tau_k\Pi}{1+\tau_kG_k}$
- $Q_i$ contains $G_k$ only if $i+1\le k$, so $\dfrac{\partial Q_i}{\partial G_k}=\dfrac{\tau_kQ_i}{1+\tau_kG_k}$ for $i\le k-1$, and 0 otherwise.

$$\frac1{s}\frac{\partial s}{\partial G_k}=\frac{\tau_k}{1+\tau_kG_k}\left[\frac{\Pi}{\Pi-1}-\frac{\sum_{i=0}^{k-1}Q_i}{\sum_{i=0}^{N-1}Q_i}\right]=\frac{\tau_k\gamma_k(t)}{1+\tau_kG_k}$$
**Step 4: apply Itô's lemma.** The $dz_q$ term of $dG_k$ is $\beta_{k,q}G_k\,dz_q$, so
$$\frac{ds}{s}=\cdots dt+\sum_{q=1}^p\left[\sum_{k=0}^{N-1}\frac{\tau_k\beta_{k,q}(t)G_k(t)\gamma_k(t)}{1+\tau_kG_k(t)}\right]dz_q$$
**Step 5.** The factors are independent, so the variance rate is the sum of the squared coefficients, which is (33.17). $\blacksquare$

*All products end at $N-1$, which is the basis for the misprint note in [4.2](#42-european-swaptions-an-analytic-approximation).*

---

### Question 33.13
**Problem:** Show that the swap volatility expression (33.19) is correct.

**Solution:**
**Step 1.** Take logs of the subperiod identity:
$$\ln[1+\tau_jG_j(t)]=\sum_{m=1}^M\ln[1+\tau_{j,m}G_{j,m}(t)]$$
**Step 2.** Equate the coefficients of $dz_q$ on both sides, using Itô's lemma:
$$\frac{\tau_j\,\beta_{j,q}(t)\,G_j(t)}{1+\tau_jG_j(t)}=\sum_{m=1}^M\frac{\tau_{j,m}\,\beta_{j,m,q}(t)\,G_{j,m}(t)}{1+\tau_{j,m}G_{j,m}(t)}$$
**Step 3.** The left side is exactly the quantity multiplying $\gamma_j$ in (33.17). Substitute:
$$V(t)=\sum_{q=1}^p\left[\sum_{k=0}^{N-1}\sum_{m=1}^M\frac{\tau_{k,m}\beta_{k,m,q}(t)G_{k,m}(t)\gamma_k(t)}{1+\tau_{k,m}G_{k,m}(t)}\right]^2$$
**Step 4.** Freeze $G_{k,m}(t)=G_{k,m}(0)$, average the variance over $[0,T_0]$ and take the square root. This is (33.19). $\blacksquare$

Note that $\gamma_k$ still uses the *swap's* accrual periods.

---

### Question 33.14
**Problem:** In Section 33.2 the holder of a flexi cap must exercise the first $N$ in-the-money caplets. Two alternatives are: (a) the holder chooses which caplets to exercise, up to $N$; (b) once the holder chooses to exercise one, all subsequent in-the-money caplets must be exercised, up to $N$. Discuss the valuation problems. Which type is most expensive, and which least?

**Solution:**
**Valuation.**

| Type | Decision | Method |
|---|---|---|
| Obligatory (Section 33.2) | None. Payoffs follow from the path | Plain Monte Carlo |
| (b) | *When to start*: one decision, like a single American option | Simulation with least squares or an exercise boundary |
| (a) | At each in-the-money caplet: *use one right now, or save it?* | As (b), but the number of rights left is an extra state variable, so one continuation value is needed for each number |

Both alternatives have the early-exercise problem that makes simulation difficult, so the methods of Section 27.8 are needed. In (a), exercise caplet $i$ with $n$ rights left if
$$\text{caplet value}+W_{n-1}>W_n$$
where $W_n$ is the value of continuing with $n$ rights.

**Ranking.** Each type gives the holder every strategy available in the next one:
- In (b), the holder can start at the first in-the-money caplet, which copies the obligatory type. So (b) $\ge$ obligatory.
- In (a), the holder can copy any (b) strategy. So (a) $\ge$ (b).

$$\boxed{\text{(a) most expensive}\ \ge\ \text{(b)}\ \ge\ \text{obligatory, least expensive}}$$

**Size of the difference** *(beyond Hull)*. Ten annual caplets, $N=5$, strike 5%, Hull's data. Least-squares values are lower bounds (separate simulation runs, s.e. about 0.006):

| Factors | Obligatory | (b) | (a) | Full cap (all ten) |
|---:|---:|---:|---:|---:|
| 1 | 3.42 | 3.77 | 3.87 | 5.72 |
| 2 | 3.56 | 3.96 | 4.07 | 5.73 |
| 3 | 3.60 | 4.01 | 4.15 | 5.71 |

Most of the extra value comes from being able to *wait* at all. Full freedom of choice adds only a little more.

---

### Answer Key at a Glance

| Question | Answer |
|---|---|
| 33.1 | Markov: only today's $r$ matters. Non-Markov: the path matters too |
| 33.2 | $m=\sum_ks_k\int_t^Ts_k\,d\tau$ |
| 33.3 | Bond volatility $\sigma(T-t)$: Ho–Lee |
| 33.4 | Bond volatility $\sigma(1-e^{-a(T-t)})/a$: Hull–White |
| 33.5 | Uses market-relevant rates, so it is easier to calibrate |
| 33.6 | Lower correlation makes the difference between successive rates more variable |
| 33.7 | $\zeta_kF_k\to s$ and the sum becomes an integral |
| 33.8 | $\min(R_j,K_j)+s\le R_j+s$ on every path |
| 33.9 | Faster prepayment: PO is paid sooner, IO is paid less |
| 33.10 | Both are solved for so that a calculated price equals the market price |
| 33.11 | Change numeraire factor by factor, then telescope |
| 33.12 | Differentiate $\ln s$ with respect to each $G_k$ |
| 33.13 | Replace the $G_k$ term by the sum over subperiods |
| 33.14 | (a) $\ge$ (b) $\ge$ obligatory |

---

## 8. Python Toolkit

The block below is self-contained (NumPy and SciPy) and runs in about 20 seconds. It checks the replication of Hull's tables, the HJM drift, the swaption approximation and the CEV formula, and prints the mortgage results. It uses fewer paths than some tables above, so the last digit can differ.

```python
import numpy as np
from math import exp, log, sqrt
from scipy.stats import norm, ncx2
from scipy.optimize import brentq
N = norm.cdf

# ---------- Hull's data: Tables 33.1, 33.4, 33.5 (flat 5% curve, annual accruals) ----------
F0 = exp(0.05) - 1
SIG = np.array([15.50, 18.25, 17.91, 17.74, 17.27, 16.79, 16.30, 16.01, 15.76, 15.54]) / 100
L1 = np.array([[15.50, 20.64, 17.21, 17.22, 15.25, 14.15, 12.98, 13.81, 13.60, 13.40]]).T / 100
L2 = np.array([[14.10, 19.52, 16.78, 17.11, 15.25, 14.06, 12.65, 13.06, 12.36, 11.63],
               [-6.45, -6.70, -3.84, -1.96, 0, 1.61, 2.89, 4.48, 5.65, 6.65]]).T / 100
L3 = np.array([[13.65, 19.28, 16.72, 16.98, 14.85, 13.95, 12.61, 12.90, 11.97, 10.97],
               [-6.62, -7.02, -4.06, -2.06, 0, 1.69, 3.06, 4.70, 5.81, 6.66],
               [3.19, 2.25, 0, -1.98, -3.47, -1.63, 0, 1.51, 2.80, 3.84]]).T / 100

def black(F, K, vol, T, df, cp=1):
    s = vol * sqrt(T); d1 = log(F / K) / s + s / 2
    return cp * df * (F * N(cp * d1) - K * N(cp * (d1 - s)))

def bootstrap(sig):                                      # eq. (33.11), equal accruals
    v = np.diff(np.r_[0, sig**2 * np.arange(1, len(sig) + 1)])
    if (v < 0).any(): raise ValueError("no real Lambda fits these caplet volatilities")
    return np.sqrt(v)

def bgm(lam, n=11, M=100_000, seed=1, drift=True):
    """Eq. (33.16), delta = 1. F[j][:, k] = F_k(t_j); B[j] = rolling CD at t_j."""
    rng = np.random.default_rng(seed)
    F = np.full((2 * M, n), F0); path, B = [F], [np.ones(2 * M)]
    for j in range(n - 1):
        B.append(B[-1] * (1 + F[:, j]))
        z = rng.standard_normal((M, lam.shape[1])); z = np.r_[z, -z]     # antithetic
        l = lam[:n - 1 - j]; x = F[:, j+1:] / (1 + F[:, j+1:])
        mu = (np.cumsum(x[:, :, None] * l, axis=1) * l).sum(2) if drift else 0
        F = F.copy(); F[:, j+1:] *= np.exp(mu - (l**2).sum(1) / 2 + z @ l.T); path.append(F)
    B.append(B[-1] * (1 + F[:, -1]))
    return path, B

def nonstandard(lam, spread=0.0025, flexi_K=0.05, flexi_n=5, **kw):
    """Ratchet caplets, sticky caplets, flexi cap (first n in-the-money caplets), per 100."""
    F, B = bgm(lam, **kw); K = np.full(len(B[0]), F0 + spread)
    rat, sti, flexi, used = [], [], 0.0, np.zeros(len(K))
    for i in range(1, 11):
        R, prev = F[i][:, i], F[i-1][:, i-1]
        if i > 1: K = np.minimum(prev, K) + spread
        rat.append(100 * (np.maximum(R - prev - spread, 0) / B[i+1]).mean())
        sti.append(100 * (np.maximum(R - K, 0) / B[i+1]).mean())
        go = (R > flexi_K) & (used < flexi_n); used += go
        flexi += 100 * (go * (R - flexi_K) / B[i+1]).mean()
    return np.array(rat), np.array(sti), flexi

def gamma(G, tau):                                       # eq. (33.17), products end at N-1
    x = 1 + tau * G; n = len(G)
    q = tau * np.array([x[i+1:].prod() for i in range(n)])
    return x.prod() / (x.prod() - 1) - (np.cumsum(q) - q) / q.sum()

def swaption_vol(lam, n, m):                             # eq. (33.18): n-year into m-year
    G = np.full(m, F0); w = G * gamma(G, np.ones(m)) / (1 + G)
    return sqrt(sum(((w @ lam[n-1-j:n-1-j+m])**2).sum() for j in range(n)) / n)

def hjm_bond(sig, a, T=5, Tb=10, dt=0.05, M=20_000, drift=True):
    """Price a Tb-year zero by simulating HJM to T, flat 5% curve, s = sig*exp(-a(T-t))."""
    rng = np.random.default_rng(0); n, m = round(Tb / dt), round(T / dt)
    f = np.full((2 * M, n), 0.05); I = 0.0
    for j in range(m):
        I = I + f[:, j] * dt
        s = sig * np.exp(-a * dt * np.arange(1, n - j))
        mu = np.diff(np.r_[0, (np.cumsum(s) * dt)**2 / 2]) / dt if drift else 0  # eq. (33.5)
        z = rng.standard_normal(M); f[:, j+1:] += mu * dt + np.outer(np.r_[z, -z], s * sqrt(dt))
    return 100 * np.exp(-I - f[:, m:].sum(1) * dt).mean()

def cev_call(F, K, s, T, b):                             # eq. (33.21), undiscounted
    v = s * s * T * (1 - b)**2; e = 2 * (1 - b); nu = 1 / (1 - b)
    return F * (1 - ncx2.cdf(K**e / v, nu + 2, F**e / v)) - K * ncx2.cdf(F**e / v, nu, K**e / v)

# ---------- agency MBS: 30-year pool, borrowers pay 6%, investors receive 5.5% ----------
dt, n, a, s, WAC, CPN = 1/12, 360, 0.05, 0.01, 0.06, 0.055
t = np.arange(n) * dt
z = np.random.default_rng(11).standard_normal((n, 4000)); Z = np.c_[z, -z]

def rates(y):
    """Hull-White (an HJM model) on a flat curve y: short rate and 10-year zero rate."""
    e = exp(-a * dt); sd = s * sqrt((1 - e * e) / (2 * a)); x = np.zeros((n, Z.shape[1]))
    for j in range(1, n): x[j] = e * x[j-1] + sd * Z[j-1]
    logD = -np.cumsum(x, 0) * dt                         # fit today's curve exactly
    shift = np.diff(np.r_[0, np.log(np.exp(logD).mean(1)) + y * (t + dt)]) / dt
    r = x + shift[:, None]; B = (1 - exp(-10 * a)) / a
    lnA = -10 * y + B * y - s * s / (4 * a) * (1 - np.exp(-2 * a * t)) * B * B
    return r, (B * r - lnA[:, None]) / 10

def cpr(y10):                                            # illustrative prepayment function
    gain = WAC - (y10 + 0.015); season = np.minimum(np.arange(1, n + 1) / 30, 1)[:, None]
    return season * (0.06 + 0.44 / (1 + np.exp(-(gain - 0.0075) / 0.0025)))

def cashflows(c):
    b, I, P = np.ones(c.shape[1]), [], []
    for j in range(n):
        m = WAC / 12; sched = b * m / ((1 + m)**(n - j) - 1)
        prin = sched + (b - sched) * (1 - (1 - c[j])**dt)
        I.append(b * CPN / 12); P.append(prin); b = b - prin
    return np.array(I), np.array(P)

def mbs(y, oas=0.0, speeds=None):                        # returns IO, PO values per 100
    r, y10 = rates(y); I, P = cashflows(cpr(y10) if speeds is None else speeds)
    D = np.exp(-np.cumsum(r + oas, 0) * dt)
    return np.array([100 * (I * D).sum(0).mean(), 100 * (P * D).sum(0).mean()])

def cmo_lives(c, par):                                   # sequential-pay average lives, CPR = c
    paid = np.cumsum(cashflows(np.full((n, 1), c))[1][:, 0]) * sum(par); lo, out = 0, []
    for q in par:
        x = np.diff(np.r_[0, np.clip(paid - lo, 0, q)]); out.append((x * (t + dt)).sum() / x.sum()); lo += q
    return out

if __name__ == "__main__":
    def check(name, x, target, tol):
        assert abs(x - target) <= tol, (name, x, target)
        print(f"{name:<44}{x:>11.4f}")

    check("Ex 33.1 Lambda_2 (%)", 100 * bootstrap(np.array([.24, .22, .20]))[2], 15.23, .005)
    check("Table 33.1 largest gap (%)", 100 * abs(bootstrap(SIG) - L1[:, 0]).max(), 0, .01)
    for tag, lam, rk, sk, fl in (("1F", L1, .153, .488, 3.43), ("2F", L2, .162, .519, 3.58),
                                 ("3F", L3, .169, .534, 3.61)):
        rat, sti, flexi = nonstandard(lam)
        check(f"{tag} ratchet caplet 10 (Table 33.2)", rat[9], rk, .004)
        check(f"{tag} sticky caplet 10 (Table 33.3)", sti[9], sk, .008)
        check(f"{tag} flexi cap", flexi, fl, .035)
    F, B = bgm(L3)
    for k in (1, 5, 10):
        check(f"3F caplet {k} vs Black", 100 * (np.maximum(F[k][:, k] - F0, 0) / B[k+1]).mean(),
              100 * black(F0, F0, SIG[k-1], k, exp(-.05 * (k + 1))), .009)
    P = np.cumprod(1 / (1 + F[5][:, 5:10]), 1); ann = sum(exp(-.05 * i) for i in range(6, 11))
    approx = 100 * ann * black(F0, F0, swaption_vol(L3, 5, 5), 5, 1)
    check("5x5 swaption, eq. (33.18)", approx, 2.357, .001)
    check("5x5 swaption, simulation",
          100 * (np.maximum(1 - P[:, -1] - F0 * P.sum(1), 0) / B[5]).mean(), approx, .03)
    true = 100 * exp(-.5)
    check("HJM 10-year zero, correct drift", hjm_bond(.01, 0), true, .03)
    print(f"{'HJM 10-year zero, drift omitted':<44}{hjm_bond(.01, 0, drift=False):>11.4f}")
    check("CEV near beta = 1 vs Black", cev_call(.05, .06, .2 * .05**.001, 5, .999),
          black(.05, .06, .2, 5, 1), 1e-5)

    y, h = .045, .0025; base = mbs(y); up, dn = mbs(y + h), mbs(y - h)
    frozen = cpr(rates(y)[1]); fu, fd = mbs(y + h, speeds=frozen), mbs(y - h, speeds=frozen)
    pt = base.sum()
    print("IO, PO, pass-through:", base.round(2), round(pt, 2))
    print("Durations IO, PO:", ((dn - up) / (2 * h * base)).round(1))
    for tag, u, d in (("prepayments respond", up, dn), ("speeds frozen", fu, fd)):
        print(f"{tag}: duration {(d-u).sum()/(2*h*pt):.2f}, convexity {(u+d-2*base).sum()/(h*h*pt):.0f}")
    oas = brentq(lambda x: mbs(y, x).sum() - 100, 0, .05, xtol=1e-7)
    I, P0 = cashflows(cpr(np.full((n, 1), y))); cf = (I + P0)[:, 0]
    zs = brentq(lambda x: 100 * (cf * np.exp(-(y + x) * (t + dt))).sum() - 100, 0, .05)
    print(f"OAS {1e4*oas:.1f} bp, zero-volatility spread {1e4*zs:.1f} bp")
    print("CMO average lives, 15% CPR:", np.round(cmo_lives(.15, (400, 300, 100)), 1))
    print("All checks passed.")
```

---

## 9. Formula Sheet, Pitfalls & Mastery Checklist

### 9.1 Formula Sheet

| Topic | Formula |
|---|---|
| Bond price process | $dP=rP\,dt+vP\,dz$, $\;v(t,t)=0$ |
| HJM process | $dF=v\,v_T\,dt-v_T\,dz$ |
| **HJM drift** | $m(t,T)=\sum_ks_k(t,T)\int_t^Ts_k(t,\tau)\,d\tau$ |
| Ho–Lee case | $s=\sigma$, $\;m=\sigma^2(T-t)$ |
| Hull–White case | $s=\sigma e^{-a(T-t)}$, $\;m=\frac{\sigma^2}a[e^{-a(T-t)}-e^{-2a(T-t)}]$ |
| Bond volatility differences | $v_i-v_{i+1}=\dfrac{\delta_iF_i\zeta_i}{1+\delta_iF_i}$ |
| **BGM growth rate, rolling CD** | $\displaystyle\sum_{i=m(t)}^k\frac{\delta_iF_i\sum_q\zeta_{i,q}\zeta_{k,q}}{1+\delta_iF_i}$ |
| BGM growth rate, terminal bond | $-\displaystyle\sum_{i=k+1}^{N-1}\frac{\delta_iF_i\sum_q\zeta_{i,q}\zeta_{k,q}}{1+\delta_iF_i}$ |
| Caplet volatility | $\sigma_k^2t_k=\sum_{i=1}^k\Lambda_{k-i}^2\delta_{i-1}$ |
| Correlation of two rates | $\rho_{ik}=\sum_q\lambda_{i,q}\lambda_{k,q}/(\Lambda_i\Lambda_k)$ |
| Factor split | $\lambda_{j,q}=\Lambda_js_q\alpha_{j,q}\big/\sqrt{\sum_qs_q^2\alpha_{j,q}^2}$ |
| Swap rate variance | $V=\sum_q\left[\sum_k\dfrac{\tau_k\beta_{k,q}G_k\gamma_k}{1+\tau_kG_k}\right]^2$ |
| Swaption volatility | $\sqrt{\frac1{T_0}\int_0^{T_0}V(t)\,dt}$ with the $G$'s frozen at time 0 |
| Ratchet / sticky cap rate | $R_j+s$ / $\min(R_j,K_j)+s$ |
| CEV skew | $F_i^\alpha$ in place of $F_i$, $\;0<\alpha<1$ |
| OAS | Spread that makes the simulated price equal the market price |

### 9.2 Common Pitfalls
1. **Choosing the drift freely.** In HJM and BGM the drift is an *output* of the volatilities.
2. **Using the BGM drift of one measure with the discounting of another.** The rolling drift goes with period-by-period discounting.
3. **Confusing absolute and proportional volatility.** HJM's $s$ is absolute. BGM's $\zeta$ is proportional. The link is $s=\zeta F$.
4. **Saying that $F_k$ is lognormal in the rolling world.** It is lognormal only with its own numeraire $P(t,t_{k+1})$.
5. **Mixing up $\sigma_k$ and $\Lambda_i$.** $\sigma_k$ is an average over the life of one caplet. $\Lambda_i$ applies when a rate is $i$ periods from the next reset.
6. **Off-by-one errors.** Over $(t_j,t_{j+1})$ the volatility of $F_k$ is $\Lambda_{k-j-1}$, not $\Lambda_{k-j}$.
7. **Expecting plain caps to depend on the number of factors.** They do not.
8. **Adding factor volatilities instead of squares**, or squaring before summing across rates in (33.17).
9. **Bootstrapping noisy caplet volatilities exactly.** Use a penalty function.
10. **Treating an MBS as a bond with fixed cash flows.** Its cash flows depend on rates, which is where negative convexity comes from.
11. **Comparing OASs from different models** as if they were market data.

### 9.3 Mastery Checklist
Before moving to **Chapter 34 (Swaps Revisited)**, make sure you can do each of these without notes:

- [ ] Name the two limitations of short-rate models that motivate this chapter.
- [ ] Derive (33.3) and explain why $r$ cancels.
- [ ] Derive the HJM drift and explain it as a convexity correction.
- [ ] Obtain Ho–Lee and Hull–White from HJM, including $\theta(t)$.
- [ ] Explain why $r$ is non-Markov in general HJM and why that produces $2^n$ nodes.
- [ ] Define the rolling risk-neutral world and say why it is convenient.
- [ ] Derive (33.10) in five steps from (33.7).
- [ ] Bootstrap the $\Lambda$'s in Example 33.1.
- [ ] Carry out one simulation step of (33.14) by hand.
- [ ] Explain which cap products depend on the number of factors, and in which direction.
- [ ] Prove the swap rate variance formula (33.17).
- [ ] Explain why more factors lower swaption values but raise ratchet values.
- [ ] Describe how the $\Lambda$'s and the $\lambda$'s are obtained in practice, and the role of the penalty function.
- [ ] Rank the three types of flexi cap and justify the ranking.
- [ ] Explain how a CMO redistributes prepayment risk, and why IOs and POs react in opposite ways.
- [ ] Define the OAS and describe how it is computed.
