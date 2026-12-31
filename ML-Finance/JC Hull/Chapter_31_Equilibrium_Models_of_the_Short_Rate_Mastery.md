# Chapter 31: Equilibrium Models of the Short Rate — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 31 (pp. 719–731)

> **Chapter Thesis:** Specify a Markov process for the instantaneous short rate $r$ in the risk-neutral world and you have specified *everything*: every bond price, the whole zero curve, and how that curve moves. Vasicek and Cox–Ingersoll–Ross (CIR) are the two classic choices for which the answer is a formula, $P=Ae^{-Br}$. The price of this elegance is that today's yield curve is an **output** of a few constants, so it is matched only approximately. That is acceptable for long-horizon scenario analysis and unacceptable for pricing options, which is why Chapter 32 exists.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 31.1 — Background: From the Short Rate to the Whole Curve](#2-section-311--background-from-the-short-rate-to-the-whole-curve)
3. [Section 31.2 — One-Factor Models: Rendleman–Bartter](#3-section-312--one-factor-models-rendlemanbartter)
4. [Section 31.2 — The Vasicek Model](#4-section-312--the-vasicek-model)
5. [Section 31.2 — The Cox–Ingersoll–Ross Model](#5-section-312--the-coxingersollross-model)
6. [Section 31.2 — Properties: Curve Shapes, Duration, Bond Dynamics](#6-section-312--properties-curve-shapes-duration-bond-dynamics)
7. [Section 31.3 — Real-World vs. Risk-Neutral Processes](#7-section-313--real-world-vs-risk-neutral-processes)
8. [Section 31.4 — Estimating Parameters](#8-section-314--estimating-parameters)
9. [Section 31.5 — More Sophisticated Models](#9-section-315--more-sophisticated-models)
10. [Advanced Quantitative Extensions & Deep Theory](#10-advanced-quantitative-extensions--deep-theory)
11. [Reference Python Implementation](#11-reference-python-implementation)
12. [Complete Worked Solutions to All Practice Questions (31.1–31.16)](#12-complete-worked-solutions-to-all-practice-questions-3113116)
13. [Mastery Checklist & Self-Test Synthesis](#13-mastery-checklist--self-test-synthesis)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 Equilibrium vs. no-arbitrage models

| | **Equilibrium (Ch. 31)** | **No-arbitrage (Ch. 32)** |
|---|---|---|
| Starting point | Assumptions about economic variables, leading to a process for $r$ | Today's observed zero curve |
| Today's curve is… | an **output** of $(a,b,\sigma,r_0)$ | an **input**, fitted exactly |
| Drift of $r$ | usually time-independent | contains a function $\theta(t)$ |
| Main use | long-horizon scenarios (pension funds, insurers), economic insight | pricing and hedging interest rate derivatives |
| Main failure | misprices today's bonds | parameters are refitted daily; future curves can look odd |

"Equilibrium" does not mean "arbitrage-free is violated". *Within* the model there is no arbitrage: every bond satisfies one PDE with one market price of risk. The mismatch is between the model and the *market*.

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $r(t)$ | Instantaneous risk-free short rate |
| $\bar r$ | Average of $r$ between $t$ and $T$, so $\bar r(T-t)=\int_t^T r(u)\,du$ |
| $P(t,T)$ | Price at $t$ of a risk-free zero paying \$1 at $T$; $\tau=T-t$ |
| $R(t,T)$ | Continuously compounded zero rate for term $T-t$ |
| $\hat{\mathbb E}$ | Expectation in the **traditional** risk-neutral world $\mathbb Q$ (money-market numeraire) |
| $a,\;b,\;\sigma$ | Reversion rate, reversion level, volatility parameter, **risk-neutral** |
| $a^*,\;b^*$ | The same quantities in the **real world** $\mathbb P$ (Hull's convention) |
| $\lambda$ | Market price of risk of $r$: **negative** |
| $\hat D,\;\hat C$ | Duration and convexity measured with respect to $r$ rather than yield |

### 1.3 Equation map (numbers as printed in the 11th Global Edition)

| Eq. | Content |
|---|---|
| (31.1) | Derivative value $\hat{\mathbb E}[e^{-\bar r(T-t)}f_T]$ |
| (31.2) | Bond price $P(t,T)=\hat{\mathbb E}[e^{-\bar r(T-t)}]$ |
| (31.3), (31.4) | $R(t,T)=-\frac{1}{T-t}\ln P(t,T)$, and the same with (31.2) substituted |
| (31.5) | Term-structure PDE for $P(t,T)$ |
| (31.6)–(31.8) | Vasicek $P=Ae^{-Br}$, $B$, $A$ |
| (31.9) | $\partial P/\partial r=-BP$ |
| (31.10) | $R(t,T)$ is linear in $r(t)$ |
| (31.11), (31.12) | Risk-neutral bond price processes, Vasicek and CIR |
| (31.13) | Real-world Vasicek process with $b^*=b+\lambda\sigma/a$ |
| (31.14) | $C(t,T)$ in the two-factor Vasicek extension |

The CIR $A$ and $B$ formulas are **not numbered** in the book. Mean reversion is Figure 31.1; the curve shapes are Figure 31.2.

### 1.4 Two traps to clear up first

**Trap 1: which world has the star?** Hull puts the star on the **real-world** parameters. Many papers put it on the risk-neutral ones. With $\lambda<0$ and $k<0$:

| Model | Hull: from $\mathbb Q$ $(a,b)$ to $\mathbb P$ $(a^*,b^*)$ | Inverse: from $\mathbb P$ to $\mathbb Q$ |
|---|---|---|
| Vasicek, $\lambda$ constant | $a^*=a,\quad b^*=b+\lambda\sigma/a$ | $a=a^*,\quad b=b^*-\lambda\sigma/a$ |
| CIR, $\lambda=k\sqrt r$ | $a^*=a-k\sigma,\quad b^*=ab/a^*$ | $a=a^*+k\sigma,\quad b=a^*b^*/a$ |

If you see "$a^*=a+k\sigma$, $b^*=b-\lambda\sigma/a$", the star there denotes the risk-neutral world. The two statements agree; only the label moved.

**Trap 2: a misprint on p. 727.** The text gives the risk-neutral reversion level as $b=0.168-0.0119\lambda/a$. The real-world level just estimated is $1.68\%$, so it must be $b=\mathbf{0.0168}-0.0119\lambda/a$. With $\lambda=-0.175$ the correct version gives $b\approx3.2\%$, which reproduces Table 31.1. The misprint would give 18.3%.

---

## 2. Section 31.1 — Background: From the Short Rate to the Whole Curve

### 2.1 Valuation by discounting along the path
In the traditional risk-neutral world investors earn $r(t)\Delta t$ over each short interval. The value at $t$ of a derivative paying $f_T$ at $T$ is

$$f_t=\hat{\mathbb E}\!\left[e^{-\bar r(T-t)}f_T\right]\tag{31.1}$$

$\bar r$ is **random**, and it is correlated with $f_T$. That is why the discount factor cannot be pulled out of the expectation, unlike in Black–Scholes–Merton with constant $r$.

Set $f_T=1$:

$$P(t,T)=\hat{\mathbb E}\!\left[e^{-\bar r(T-t)}\right]=\hat{\mathbb E}_t\!\left[\exp\!\Big(-\!\int_t^T r_u\,du\Big)\right]\tag{31.2}$$

Since $P(t,T)=e^{-R(t,T)(T-t)}$,

$$R(t,T)=-\frac{1}{T-t}\ln P(t,T)=-\frac1{T-t}\ln\hat{\mathbb E}\!\left[e^{-\bar r(T-t)}\right]\tag{31.3, 31.4}$$

**This is the central message.** The right-hand side contains nothing except the risk-neutral process for $r$. Choose the process and the initial curve *and its whole future evolution* follow. In an equilibrium model there is no free slot into which the market's curve could be inserted.

**The yield is not the expected average rate.** $e^{-x}$ is convex, so Jensen's inequality gives $R(t,T)\le\hat{\mathbb E}[\bar r]$. The gap is a **convexity effect** that grows with volatility and maturity. In Vasicek it is what makes $R(\infty)=b-\sigma^2/2a^2$ instead of $b$.

### 2.2 Deriving the term-structure PDE
Let the **risk-neutral** process be $dr=m(r,t)\,dt+s(r,t)\,dz$. By Itô's lemma,

$$df=\left(\frac{\partial f}{\partial t}+m\frac{\partial f}{\partial r}+\frac12s^2\frac{\partial^2f}{\partial r^2}\right)dt+s\frac{\partial f}{\partial r}\,dz$$

In the risk-neutral world a derivative that provides no income must have drift $rf$. Equating drifts:

$$\boxed{\frac{\partial f}{\partial t}+m\frac{\partial f}{\partial r}+\frac12s^2\frac{\partial^2f}{\partial r^2}=rf}$$

Zero-coupon bonds satisfy it too, which is equation (31.5), with boundary condition $P(T,T)=1$.

**The same PDE with a real-world drift.** If $m^{\mathbb P}$ is the real-world drift, then $m=m^{\mathbb P}-\lambda s$ and

$$\frac{\partial f}{\partial t}+(m^{\mathbb P}-\lambda s)\frac{\partial f}{\partial r}+\frac12s^2\frac{\partial^2f}{\partial r^2}=rf$$

This is the form in many papers. It is not a different equation; Hull's $m$ already has the market price of risk inside.

**Where $\lambda$ comes from (Vasicek's hedging argument).** The short rate is not a traded asset, so it cannot be used as the hedge. Hedge one bond with another instead.

1. Write each bond in the real world as $dP_i/P_i=\mu_i\,dt+v_i\,dz$ with $v_i=\dfrac{s}{P_i}\dfrac{\partial P_i}{\partial r}<0$.
2. Hold $v_2P_2$ units of bond 1 and $-v_1P_1$ units of bond 2. The $dz$ terms, $v_2P_2\cdot v_1P_1-v_1P_1\cdot v_2P_2$, cancel. The portfolio is riskless and must earn $r$.
3. This forces $\dfrac{\mu_1-r}{v_1}=\dfrac{\mu_2-r}{v_2}$. The ratio is the same for all maturities, so it depends only on $(r,t)$. Call it $\lambda(r,t)$.
4. Substituting Itô's expression for $\mu_i$ gives the PDE above.

No-arbitrage tells us that a single $\lambda$ exists. It does **not** say what $\lambda$ is. That must come from economics (CIR's general equilibrium) or from data (Section 31.4).

### 2.3 Why a flat, randomly shifting curve is impossible
Suppose all zero rates always equal $r(t)$, so $P=e^{-r(T-t)}$. With $\tau=T-t$:

$$\frac{\partial P}{\partial t}=rP,\qquad\frac{\partial P}{\partial r}=-\tau P,\qquad\frac{\partial^2P}{\partial r^2}=\tau^2P$$

Equation (31.5) becomes $rP-m\tau P+\tfrac12s^2\tau^2P=rP$, so $m=\tfrac12s^2\tau$ for **every** $\tau$. The left side does not depend on $\tau$; hence $s=0$ and $m=0$.

**Economic reading.** With parallel shifts of a flat curve, a duration-matched barbell has more convexity than a bullet at the same yield, so it gains whichever way rates move: a free lunch. Real curves must therefore pay for convexity through their shape. This matters for risk systems that assume parallel shifts: they are fine as *sensitivities*, not as a *dynamic model*.

---

## 3. Section 31.2 — One-Factor Models: Rendleman–Bartter

A **one-factor** model has one source of uncertainty. With stationary parameters,

$$dr=m(r)\,dt+s(r)\,dz$$

One factor implies that all rates move in the **same direction** over a short interval. It does **not** imply that they move by the same amount, so the shape of the curve can still change.

| Model | $m(r)$ | $s(r)$ | Mean reverting? | Negative rates? | Closed-form bonds? |
|---|---|---|:---:|:---:|:---:|
| Rendleman–Bartter (1980) | $\mu r$ | $\sigma r$ | No | No | Not in simple form |
| Vasicek (1977) | $a(b-r)$ | $\sigma$ | Yes | **Yes** | Yes |
| CIR (1985) | $a(b-r)$ | $\sigma\sqrt r$ | Yes | No | Yes |

### 3.1 The model
$$dr=\mu r\,dt+\sigma r\,dz$$

This is geometric Brownian motion, as for a stock. Hence $\ln r_T\sim\phi\big[\ln r_0+(\mu-\tfrac12\sigma^2)T,\;\sigma^2T\big]$ and $\hat{\mathbb E}[r_T]=r_0e^{\mu T}$. It can be put on the binomial tree of Chapter 13.

### 3.2 Why it is unsatisfactory
- **No mean reversion.** Interest rates appear to be pulled back to a long-run level (Figure 31.1). When rates are high the economy slows, demand for funds falls, and rates decline. When rates are low, demand for funds is high and rates tend to rise. A stock price has no such anchor.
- **Unbounded dispersion.** The variance of $\ln r_T$ grows without limit, so distant distributions include absurd rates. A mean-reverting process has a stationary distribution.
- **Too much parallel movement.** Without mean reversion, long rates are too volatile relative to short rates.
- **Exploding money-market account.** For lognormal rates the expected value of a continuously compounded account over *any* finite period is infinite (Hogan–Weintraub). Trees hide the problem by discretizing time.

---

## 4. Section 31.2 — The Vasicek Model

$$\boxed{dr=a(b-r)\,dt+\sigma\,dz}\qquad a,b,\sigma\ge0$$

The short rate is pulled towards the **reversion level** $b$ at **reversion rate** $a$, with normally distributed noise on top. Mathematically this is an Ornstein–Uhlenbeck process.

### 4.1 Exact solution for $r$
Apply Itô's lemma to $e^{at}r$: the $r$ terms in the drift cancel and $d(e^{at}r)=abe^{at}dt+\sigma e^{at}dz$. Integrating,

$$r_T=r_te^{-a\tau}+b\,(1-e^{-a\tau})+\sigma\int_t^Te^{-a(T-u)}\,dz_u$$

The integrand is deterministic, so $r_T$ is exactly normal:

$$r_T\sim\phi\!\left(b+(r_t-b)e^{-a\tau},\;\;\frac{\sigma^2}{2a}\big(1-e^{-2a\tau}\big)\right)$$

- **Half-life** of a deviation from $b$: $\ln2/a$. For $a=0.1$, about 6.9 years.
- **Stationary distribution:** $\phi(b,\sigma^2/2a)$.

**How often is $r$ negative?** Using Problem 31.4's parameters ($r_0=2\%$, $a=0.1$, $b=3\%$, $\sigma=1\%$):

| Horizon | Mean | Std. dev. | $\mathbb Q(r_T<0)$ |
|---:|---:|---:|---:|
| 1 yr | 2.095% | 0.952% | 1.4% |
| 5 yr | 2.393% | 1.778% | 8.9% |
| 10 yr | 2.632% | 2.079% | 10.3% |
| 100 yr | 3.000% | 2.236% | 9.0% |

Negative rates were once the standard objection to Vasicek. After the negative policy rates of the euro area, Switzerland and Japan in the 2010s, many practitioners regard the feature as useful. What remains unrealistic is that there is *no lower limit*.

### 4.2 The bond price formula

$$P(t,T)=A(t,T)\,e^{-B(t,T)r(t)}\tag{31.6}$$

$$B(t,T)=\frac{1-e^{-a(T-t)}}{a}\tag{31.7}$$

$$A(t,T)=\exp\!\left[\frac{\big(B(t,T)-T+t\big)\big(a^2b-\sigma^2/2\big)}{a^2}-\frac{\sigma^2B(t,T)^2}{4a}\right]\tag{31.8}$$

When $a=0$: $B=T-t$ and $A=\exp[\sigma^2(T-t)^3/6]$.

### 4.3 Derivation 1: substitute into the PDE (Hull's route)
Put $P=Ae^{-Br}$ in (31.5) with $m=a(b-r)$, $s=\sigma$. Dividing by $e^{-Br}$:

$$A_t-AB_tr-a(b-r)AB+\tfrac12\sigma^2AB^2=rA$$

This holds for all $r$, so the coefficient of $r$ and the constant term must vanish separately:

$$B_t-aB+1=0,\qquad A_t-abAB+\tfrac12\sigma^2AB^2=0$$

with $B(T,T)=0$ and $A(T,T)=1$. The first gives (31.7); integrating the second gives (31.8).

### 4.4 Derivation 2: a Gaussian expectation (more insight)
Let $I=\int_t^Tr_u\,du$. Being a sum of normals, $I$ is normal. Interchanging the order of integration shows that a shock at time $u$ contributes $\sigma B(u,T)\,dz_u$ to $I$. So

$$\hat{\mathbb E}[I]=b\tau+(r_t-b)B,\qquad \text{var}(I)=\sigma^2\!\int_t^T\!B(u,T)^2du=\frac{\sigma^2}{a^2}\Big(\tau-B-\frac{aB^2}2\Big)$$

For a normal variable $\hat{\mathbb E}[e^{-I}]=e^{-\text{mean}+\frac12\text{var}}$, hence

$$\ln P=\underbrace{-\big[b\tau+(r_t-b)B\big]}_{\text{expected path}}+\underbrace{\frac{\sigma^2}{2a^2}\Big(\tau-B-\frac{aB^2}{2}\Big)}_{\text{convexity, always}\,\ge0}$$

Rearranging gives (31.8). Note the interpretation of $B$: it is the **total response of $\int r$ to a unit shock in $r$ today**. Mean reversion makes the shock fade, so $B<\tau$ and $B\to1/a$.

---

## 5. Section 31.2 — The Cox–Ingersoll–Ross Model

$$\boxed{dr=a(b-r)\,dt+\sigma\sqrt r\,dz}$$

The drift is the same as Vasicek's. The standard deviation of the change over a short period is proportional to $\sqrt r$, so volatility rises with the level of rates and dies away near zero.

### 5.1 Bond prices
$P(t,T)=A(t,T)e^{-B(t,T)r(t)}$ again, now with $\gamma=\sqrt{a^2+2\sigma^2}$ and

$$\boxed{B(t,T)=\frac{2\big(e^{\gamma(T-t)}-1\big)}{(\gamma+a)\big(e^{\gamma(T-t)}-1\big)+2\gamma}}$$

$$\boxed{A(t,T)=\left[\frac{2\gamma\,e^{(a+\gamma)(T-t)/2}}{(\gamma+a)\big(e^{\gamma(T-t)}-1\big)+2\gamma}\right]^{2ab/\sigma^2}}$$

**Where they come from.** Substituting in (31.5) with $s^2=\sigma^2r$ moves the second-derivative term from the constant equation to the $r$ equation:

$$B_t-aB-\tfrac12\sigma^2B^2+1=0,\qquad A_t-abAB=0$$

The $B$ equation is a **Riccati equation** (quadratic in $B$); it is solved in Section 10.1.

**Numerical tip.** For long maturities $e^{\gamma\tau}$ overflows. Multiply top and bottom by $e^{-\gamma\tau}$, as in the code of Section 11.

### 5.2 Can the rate reach zero?
At $r=0$ the noise vanishes and the drift is $ab>0$, so the rate is pushed back up. It never becomes negative.

- **Feller condition** $2ab\ge\sigma^2$: $r$ is never zero.
- Otherwise $r$ occasionally touches zero and is reflected immediately.

*Intuition:* near zero the upward drift $ab$ must beat the noise. Apply Itô's lemma to $\ln r$: its drift is $\dfrac{ab-\sigma^2/2}{r}-a$. As $r\to0$ the first term dominates and pushes $\ln r$ up precisely when $ab>\sigma^2/2$.

### 5.3 Distribution of the short rate
$r_T$ given $r_t$ is a scaled **noncentral chi-square**:

$$r_T=c\,\chi'^2_{d}(\eta),\qquad c=\frac{\sigma^2(1-e^{-a\tau})}{4a},\quad d=\frac{4ab}{\sigma^2},\quad\eta=\frac{r_te^{-a\tau}}{c}$$

$$\hat{\mathbb E}[r_T]=b+(r_t-b)e^{-a\tau},\qquad\text{var}(r_T)=r_t\frac{\sigma^2}{a}\big(e^{-a\tau}-e^{-2a\tau}\big)+\frac{b\sigma^2}{2a}\big(1-e^{-a\tau}\big)^2$$

The mean is identical to Vasicek's. The stationary distribution is gamma with mean $b$ and variance $b\sigma^2/2a$. In terms of $d$, Feller's condition is simply $d\ge2$.

---

## 6. Section 31.2 — Properties: Curve Shapes, Duration, Bond Dynamics

### 6.1 The whole curve from one number

$$R(t,T)=-\frac{\ln A(t,T)}{T-t}+\frac{B(t,T)}{T-t}\,r(t)\tag{31.10}$$

$R$ is **linear in $r(t)$**. The value of $r(t)$ sets the level of the curve; $A$ and $B$ fix how each maturity responds. Two consequences:

- Changes in all zero rates are **perfectly instantaneously correlated**.
- The volatility of $R(t,T)$ in Vasicek is $\sigma B/(T-t)$, which *declines* with maturity.

### 6.2 Shapes (Figure 31.2)
The curve can be upward sloping, downward sloping or slightly humped. The boundaries can be made exact.

| | Vasicek | CIR |
|---|---|---|
| Long yield $R(\infty)$ | $b-\dfrac{\sigma^2}{2a^2}$ | $\dfrac{2ab}{a+\gamma}$ |
| Upward sloping if $r\le$ | $b-\dfrac{3\sigma^2}{4a^2}$ | $\dfrac{ab(\gamma+a)}{\sigma^2}\ln\dfrac{2\gamma}{\gamma+a}$ |
| Humped if $r$ is | between the two | between the two |
| Downward sloping if $r\ge$ | $b$ | $b$ |

*Where the lower limits come from:* for large $\tau$, $R(\tau)\approx R(\infty)+\dfrac{B_\infty r-c}{\tau}$, where $-\ln A\approx R(\infty)\tau-c$. The curve approaches $R(\infty)$ from below only if $B_\infty r<c$. The upper limit comes from the short end, where the slope at $\tau=0$ is $\tfrac12a(b-r)$.

*A subtlety:* the 1985 CIR paper says the curve rises when $r$ is below $R(\infty)$. That is not quite right. The exact threshold (Keller-Ressel and Steiner, 2008) is the one in the table. With the parameters below, $R(\infty)=3.828\%$ but the threshold is $3.439\%$; at $r=3.81\%$ the CIR curve is humped, with its peak at about 9.2 years.

**Computed example:** $a=0.1$, $b=5\%$, Vasicek $\sigma=2\%$, CIR $\sigma=0.02/\sqrt{0.05}=0.0894$. Zero rates in %:

| Maturity | Vas $r{=}1\%$ | CIR $r{=}1\%$ | Vas $r{=}3.5\%$ | CIR $r{=}3.5\%$ | Vas $r{=}6\%$ | CIR $r{=}6\%$ |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.187 | 1.192 | 3.566 | 3.568 | 5.945 | 5.944 |
| 2 | 1.352 | 1.369 | 3.617 | 3.624 | 5.883 | 5.879 |
| 5 | 1.736 | 1.819 | 3.703 | 3.736 | 5.670 | 5.654 |
| 7 | 1.924 | 2.060 | 3.722 | 3.779 | 5.520 | 5.499 |
| 10 | 2.135 | 2.352 | 3.716 | 3.816 | 5.296 | 5.279 |
| 20 | 2.509 | 2.934 | 3.590 | 3.844 | 4.671 | 4.754 |
| 30 | 2.667 | 3.211 | 3.459 | 3.842 | 4.251 | 4.474 |
| **Shape** | up | up | hump at 7.9 yr | hump at 22 yr | down | down |

Vasicek thresholds here are 2% and 5%. Its long yield is 3%, well below $b=5\%$, purely because of convexity. CIR long yields sit higher because its volatility shrinks when rates fall.

### 6.3 A duration for short-rate models
Ordinary duration measures sensitivity to the bond's own yield $y$: $D=-\frac1Q\frac{\partial Q}{\partial y}$. The alternative measures sensitivity to the **short rate**:

$$\hat D=-\frac1Q\frac{\partial Q}{\partial r},\qquad\frac{\Delta Q}{Q}\approx-\hat D\,\Delta r$$

From $\partial P/\partial r=-BP$ (31.9), a zero-coupon bond has $\hat D=B(t,T)$. For a coupon bond with cash flows $c_i$ at $T_i$,

$$\hat D=\sum_i\frac{c_iP(t,T_i)}{Q}\,\hat D_i,\qquad\hat D_i=B(t,T_i)$$

**Example 31.1.** A 4-year zero has $D=4$, so a 10 bp rise in its yield costs about 0.4%. In Vasicek with $a=0.1$,

$$\hat D=B(0,4)=\frac{1-e^{-0.4}}{0.1}=3.30$$

so a 10 bp rise in the **short rate** costs only about 0.33%. Mean reversion absorbs part of the shock before it reaches the 4-year yield.

> **Desk warning.** $\hat D$ hedges are valid only for shocks that follow the model's one factor. A 30-year bond with $a=0.1$ has $\hat D=9.5$, and matching that with a 2-year note leaves you fully exposed to curve steepening.

### 6.4 The bond price process
The bond is a traded asset with no income, so its risk-neutral drift is $r$. Itô's lemma gives the volatility:

$$\text{Vasicek:}\quad dP(t,T)=r(t)P\,dt-\sigma B_{\text{vas}}(t,T)P\,dz(t)\tag{31.11}$$

$$\text{CIR:}\quad dP(t,T)=r(t)P\,dt-\sigma\sqrt{r(t)}\,B_{\text{cir}}(t,T)P\,dz(t)\tag{31.12}$$

- The **minus sign** says bonds fall when rates rise.
- Volatility goes to zero as $t\to T$ (pull to par).
- In Vasicek the bond's volatility is **deterministic**, so bond prices are lognormal. That is the key to the option formula in Section 10.2.

### 6.5 Comparing the two models fairly
Use the same $a$ and $b$, and match the *initial* absolute volatility: $\sigma_{\text{vas}}\approx\sigma_{\text{cir}}\sqrt{r(t)}$. If $r=4\%$ and $\sigma_{\text{vas}}=0.01$, use $\sigma_{\text{cir}}=0.01/\sqrt{0.04}=0.05$.

---

## 7. Section 31.3 — Real-World vs. Risk-Neutral Processes

### 7.1 Signs
Investors want extra return for holding bonds, so bonds have a **positive** market price of risk. Rates move opposite to bond prices, so rates have a **negative** one. If the risk-neutral process is $dr=m\,dt+s\,dz$, the real-world process is

$$dr=\big[m(r)+\lambda s(r)\big]dt+s(r)\,dz$$

With $\lambda<0$ the real-world drift is **lower**. Equivalently, forward-looking rates in the risk-neutral world exceed real-world expectations. Volatility is the same in both worlds (Girsanov).

### 7.2 Vasicek with constant $\lambda$
$$dr=[a(b-r)+\lambda\sigma]dt+\sigma\,dz=a(b^*-r)\,dt+\sigma\,dz,\qquad b^*=b+\frac{\lambda\sigma}{a}\tag{31.13}$$

Same reversion rate, **lower reversion level**.

### 7.3 CIR with $\lambda=k\sqrt r$, $k<0$
The choice is one of convenience: $\lambda s=k\sqrt r\cdot\sigma\sqrt r=k\sigma r$ is linear, so the process keeps its form:

$$dr=a^*(b^*-r)\,dt+\sigma\sqrt r\,dz,\qquad a^*=a-k\sigma,\quad b^*=\frac{ab}{a^*}$$

**Higher reversion rate, lower reversion level.** The product $ab=a^*b^*$ is unchanged, so the Feller condition holds in both worlds or in neither. That is required: equivalent measures must agree on whether zero can be reached.

### 7.4 Bonds in the real world
$$\text{Vasicek:}\quad dP=\big[r-\lambda\sigma B_{\text{vas}}\big]P\,dt-\sigma B_{\text{vas}}P\,dz$$
$$\text{CIR:}\quad dP=\big[r-k\sigma B_{\text{cir}}\,r\big]P\,dt-\sigma\sqrt r\,B_{\text{cir}}P\,dz$$

Since $\lambda,k<0$, expected returns exceed $r$. The excess is (price of risk) × (volatility) and rises with maturity through $B$. In Vasicek the **term premium** is constant through time. In CIR it is proportional to $r$ and can never change sign. Both are at odds with evidence that term premia vary and sometimes turn negative, which motivated the richer specifications in Problems 31.6 and 31.13.

### 7.5 Which world for which job?

| Task | World |
|---|---|
| Pricing or hedging a bond or derivative | Risk-neutral |
| VaR, ES, ALM scenarios, pension projections | Real world for the *paths* |
| Revaluing the portfolio at a future node of a scenario | Risk-neutral, starting from the simulated $r$ |
| Parameters estimated from historical rate changes | Real world |
| Parameters implied from today's curve | Risk-neutral |

The third row is the classic error: simulate $r$ with $b^*$, but compute the curve at each node with $b$.

---

## 8. Section 31.4 — Estimating Parameters

### 8.1 The plan
1. **History gives $\mathbb P$:** regress rate changes on rate levels to get $a$, $b^*$, $\sigma$.
2. **Today's curve gives $\lambda$:** choose the $\lambda$ that best fits market zero rates.

### 8.2 Step 1: regression
Discretize (31.13): $\Delta r=a(b^*-r)\Delta t+\sigma\epsilon\sqrt{\Delta t}$. So in $r_{i+1}-r_i=\alpha+\beta r_i+e_i$:

$$a=-\frac{\beta}{\Delta t},\qquad b^*=-\frac{\alpha}{\beta},\qquad\sigma=\frac{\text{s.e.}(e)}{\sqrt{\Delta t}}$$

Hull uses daily 3-month Treasury rates, January 4, 1982 to August 23, 2016. I reran this on his own worksheet (8,664 rates, 8,663 changes; $\Delta t=1/250$):

| Quantity | Hull (text) | Recomputed |
|---|---:|---:|
| Intercept $\alpha$ | 0.00000915 | 0.000009147 |
| Slope $\beta$ | −0.000545 | −0.00054461 |
| Standard error | 0.000754 | 0.00075403 |
| $a$ | 0.136 | 0.13615 |
| $b^*$ | 1.68% | 1.6795% |
| $\sigma$ | 1.19% | 1.1922% |

### 8.3 Step 2: the market price of risk
For a trial $\lambda$ set $b=b^*-\lambda\sigma/a$, compute zero rates from (31.7), (31.8) and (31.10) with $r_0=0.30\%$ (the last observation), and minimize the sum of squared errors. The result is

$$\lambda=-0.1746,\qquad b=3.209\%$$

matching Hull's $-0.175$. **Table 31.1 reproduced:**

| Maturity | Model (%) | Market (%) | Error (bp) |
|---:|---:|---:|---:|
| 0.5 | 0.396 | 0.45 | −5.4 |
| 1 | 0.487 | 0.58 | −9.3 |
| 2 | 0.655 | 0.74 | −8.5 |
| 3 | 0.805 | 0.86 | −5.5 |
| 5 | 1.062 | 1.15 | −8.8 |
| 7 | 1.273 | 1.40 | −12.7 |
| 10 | 1.524 | 1.55 | −2.6 |
| 20 | 2.020 | 1.88 | +14.0 |
| 30 | 2.263 | 2.24 | +2.3 |

Root-mean-square error: 8.6 bp.

### 8.4 Why it cannot fit exactly
Nine market rates, but only one free number once $a$, $\sigma$ and $r_0$ are fixed. Even with every parameter free, a smooth three-parameter family cannot pass through an arbitrary curve.

**How much does it matter?** The 14 bp error at 20 years is a **2.8% error in the bond price**. A 20-year pension projection can tolerate that. An option on the bond cannot: Hull notes at the start of Chapter 32 that a 1% error in the bond price may cause a 25% error in the option price.

### 8.5 How reliable are the estimates?
- **$\sigma$ is estimated well.** Precision improves with the *number* of observations.
- **$a$ is estimated badly.** Precision improves only with the *length of the sample in years*. The slope has $t=-2.13$. That looks significant, but under the no-mean-reversion null the statistic follows the Dickey–Fuller distribution, whose 5% critical value is about $-2.86$. **34.7 years of daily data do not reject "no mean reversion".**
- **$a$ is biased upwards.** I simulated 4,000 samples of the same length and starting rate from the fitted model with true $a=0.136$. The average estimate was 0.189, with a 5%–95% range of 0.08 to 0.34.
- **The sample matters.** Rates fell from about 12% to 0.3% over the period, which is one long downward trend rather than many reversion cycles.
- **$\lambda$ from the short end is dangerous.** Hull, Sokol and White find that estimating $\lambda$ from the average slope at the *short end* tends to give values of $-1.0$ or lower, much too negative. Fitting the whole curve, as here, is more moderate.

More sophisticated approaches fit the time series and the whole cross-section *jointly*, for example with a Kalman filter that treats $r$ as latent and lets each yield have a measurement error.

---

## 9. Section 31.5 — More Sophisticated Models

### 9.1 Why more factors?
Principal component analysis (Chapter 22) finds three main curve movements: level, slope and curvature. One-factor models only produce something like the first. They are inadequate when the payoff depends on **two rates at once** (spread options) or on the decorrelation of rates (swaptions versus caps).

### 9.2 Two-factor Vasicek (Hull–White, 1994)
$$dr=(u-ar)\,dt+\sigma_1\,dz_1,\qquad du=-bu\,dt+\sigma_2\,dz_2,\qquad dz_1dz_2=\rho\,dt$$

The reversion level $u/a$ is itself stochastic: $r$ chases a moving target. ($b$ is now a reversion *rate*, not a level.) Bond prices stay analytic:

$$P(t,T)=A(t,T)\,e^{-B(t,T)r-C(t,T)u}$$

with $B$ as in Vasicek and

$$C(t,T)=\frac{1}{a(a-b)}e^{-a(T-t)}-\frac{1}{b(a-b)}e^{-b(T-t)}+\frac1{ab}\tag{31.14}$$

The derivation, including a formula for $A$, is in Problem 31.14. As printed, $u$ reverts to zero, so $r$ is pulled towards zero in the long run. In Chapter 32 a function $\theta(t)$ is added to the drift of $r$, which removes this restriction and fits the initial curve.

### 9.3 Longstaff–Schwartz (1992)
A general equilibrium model with two independent square-root factors:

$$r=\alpha x+\beta y,\qquad V=\alpha^2x+\beta^2y$$

Here $V$ is the instantaneous variance of changes in $r$. Because $(x,y)$ can be exchanged for $(r,V)$, the second factor is **stochastic volatility** of the short rate. Bond prices are products of CIR-type terms.

### 9.4 Brennan–Schwartz (1979, 1982)
The two factors are the short rate and a long (consol) rate, with the short rate reverting towards the long one. It is intuitive, but the consol rate is a traded yield that must be *consistent* with the short-rate process, so its drift cannot be chosen freely. Bonds generally need numerical solution, and the joint process can be unstable.

### 9.5 Bridge to Chapter 32
Make the drift time-dependent and the model fits today's curve exactly:

$$\underbrace{dr=a(b-r)dt+\sigma dz}_{\text{Vasicek}}\;\longrightarrow\;\underbrace{dr=[\theta(t)-ar]dt+\sigma dz}_{\text{Hull–White}}$$

$B(t,T)$ and the bond volatilities do not change; only $A(t,T)$ does. So everything learnt here about Vasicek carries over, including the option formula below.

---
## 10. Advanced Quantitative Extensions & Deep Theory

### 10.1 Affine term-structure models (Duffie–Kan 1996): one derivation for Vasicek and CIR

**Setup.** Let the risk-neutral process have drift and *variance* linear in $r$:

$$dr=(\kappa_0+\kappa_1r)\,dt+\sqrt{\sigma_0+\sigma_1r}\;dz$$

Try $P=\exp[\alpha(\tau)-\beta(\tau)r]$ with $\alpha(0)=\beta(0)=0$. (In Hull's notation $\beta=B$, $\alpha=\ln A$.)

**Step 1: derivatives.** Since $\partial/\partial t=-\partial/\partial\tau$,

$$P_t=(-\alpha'+\beta'r)P,\qquad P_r=-\beta P,\qquad P_{rr}=\beta^2P$$

**Step 2: substitute in (31.5) and divide by $P$.**

$$-\alpha'+\beta'r-(\kappa_0+\kappa_1r)\beta+\tfrac12(\sigma_0+\sigma_1r)\beta^2=r$$

**Step 3: match powers of $r$.**

$$\boxed{\beta'=1+\kappa_1\beta-\tfrac12\sigma_1\beta^2}\qquad\boxed{\alpha'=-\kappa_0\beta+\tfrac12\sigma_0\beta^2}$$

The first is a scalar **Riccati ODE**; the second is then a plain integral. Under regularity conditions Duffie and Kan prove the converse: yields are affine in the state **only if** the drift and variance are affine. This is why $\sigma r$ volatility (Rendleman–Bartter) has no such formula.

**Special case 1: Vasicek** ($\kappa_0=ab,\ \kappa_1=-a,\ \sigma_0=\sigma^2,\ \sigma_1=0$).

$\beta'=1-a\beta$ is linear, so $\beta=(1-e^{-a\tau})/a$. Then, using $\int_0^\tau\beta=\dfrac{\tau-\beta}{a}$ and $\int_0^\tau\beta^2=\dfrac{1}{a^2}\Big(\tau-\beta-\dfrac{a\beta^2}{2}\Big)$,

$$\alpha=-b(\tau-\beta)+\frac{\sigma^2}{2a^2}\Big(\tau-\beta-\frac{a\beta^2}2\Big)=\frac{(\beta-\tau)(a^2b-\sigma^2/2)}{a^2}-\frac{\sigma^2\beta^2}{4a}$$

which is $\ln A$ in (31.8).

**Special case 2: CIR** ($\kappa_0=ab,\ \kappa_1=-a,\ \sigma_0=0,\ \sigma_1=\sigma^2$).

$\beta'=1-a\beta-\tfrac12\sigma^2\beta^2$. Linearize with $\beta=\dfrac{2}{\sigma^2}\dfrac{w'}{w}$:

$$w''+aw'-\tfrac12\sigma^2w=0,\qquad\text{roots }\frac{-a\pm\gamma}{2},\quad\gamma=\sqrt{a^2+2\sigma^2}$$

$\beta(0)=0$ requires $w'(0)=0$. Normalizing $w(0)=1$:

$$w(\tau)=\frac{(\gamma+a)e^{(\gamma-a)\tau/2}+(\gamma-a)e^{-(\gamma+a)\tau/2}}{2\gamma}=\frac{(\gamma+a)(e^{\gamma\tau}-1)+2\gamma}{2\gamma\,e^{(a+\gamma)\tau/2}}$$

Then $\beta=\frac2{\sigma^2}\frac{w'}w$ gives CIR's $B$. And

$$\alpha=-ab\int_0^\tau\beta\,ds=-\frac{2ab}{\sigma^2}\ln w(\tau)\;\Rightarrow\;A=w^{-2ab/\sigma^2}$$

which is exactly CIR's $A$. The strange exponent $2ab/\sigma^2$ is just the integral of a logarithmic derivative.

**Numerical check.** Integrating the Riccati system numerically to $\tau=10$ with $a=0.1$, $b=0.03$:

| | $\alpha(10)$ ODE | $\ln A$ formula | $\beta(10)$ ODE | $B$ formula |
|---|---:|---:|---:|---:|
| Vasicek, $\sigma=0.01$ | −0.101959 | −0.101959 | 6.321206 | 6.321206 |
| CIR, $\sigma=0.07$ | −0.107604 | −0.107604 | 6.024824 | 6.024824 |

**Several factors.** With $\mathbf x\in\mathbb R^n$ and $r=\delta_0+\boldsymbol\delta_1^\top\mathbf x$, the same argument gives a system of $n$ Riccati equations plus one integral. The class $A_m(n)$ (Dai–Singleton) has $m$ factors that drive volatility. There is a real trade-off: factors that drive volatility must stay positive, which restricts their correlations and the behaviour of their risk premia.

---

### 10.2 Jamshidian (1989): exact bond options under Vasicek

**Contract.** European option with maturity $T$ and strike $K$ on a zero-coupon bond of principal $L$ maturing at $s>T$.

**Step 1: change numeraire.** Use $P(t,T)$. In the $T$-forward world $\mathbb Q_T$ (Chapter 28) the call is worth

$$c=P(0,T)\,\mathbb E_T[\max(L\,P(T,s)-K,0)]$$

and the forward bond price $F_t=P(t,s)/P(t,T)$ is a martingale with $F_T=P(T,s)$.

**Step 2: volatility of $F$.** From (31.11) the two bonds have volatilities $-\sigma B(t,s)$ and $-\sigma B(t,T)$. The volatility of the ratio is their difference:

$$\sigma\,[B(t,s)-B(t,T)]=\frac\sigma a\big(1-e^{-a(s-T)}\big)e^{-a(T-t)}$$

It is **deterministic**, so $F_T$ is lognormal.

**Step 3: total standard deviation.**

$$\sigma_P^2=\int_0^T\frac{\sigma^2}{a^2}\big(1-e^{-a(s-T)}\big)^2e^{-2a(T-t)}dt\;\Rightarrow\;\boxed{\sigma_P=\frac\sigma a\big(1-e^{-a(s-T)}\big)\sqrt{\frac{1-e^{-2aT}}{2a}}}$$

In words: $\sigma_P=B(T,s)\times\text{s.d.}(r_T)$, i.e. duration times rate uncertainty.

**Step 4: lognormal expectation.**

$$\boxed{c=L\,P(0,s)N(h)-K\,P(0,T)N(h-\sigma_P)},\qquad\boxed{p=K\,P(0,T)N(-h+\sigma_P)-L\,P(0,s)N(-h)}$$

$$h=\frac1{\sigma_P}\ln\frac{L\,P(0,s)}{P(0,T)K}+\frac{\sigma_P}2$$

For $a=0$, $\sigma_P=\sigma(s-T)\sqrt T$. Chapter 32 uses the same formula for Hull–White, with market bond prices as inputs.

**Worked example A.** $r_0=4\%$, $a=0.1$, $b=5\%$, $\sigma=1.5\%$; $T=2$, $s=7$, $L=1$, $K=0.80$.

| Quantity | Value |
|---|---:|
| $P(0,2)$, $P(0,7)$ | 0.921627, 0.746919 |
| Forward bond price | 0.810435 |
| $\sigma_P$ | 0.075776 |
| $h$ | 0.208915 |
| **Call** | **0.027565** |
| **Put** | **0.017947** |
| Parity: $c-p$ and $P(0,7)-KP(0,2)$ | 0.009617 = 0.009617 |
| Direct numerical integration over $r_T$ | 0.027565 |

#### Coupon bonds: the $r^*$ trick
A coupon bond is a *portfolio* of zeros. An option on a portfolio is normally not a portfolio of options. But in a one-factor model **every** zero is a decreasing function of the same variable $r$, so all the options are in the money in exactly the same states.

1. Find $r^*$, the short rate at $T$ for which the bond is worth the strike: $\sum_ic_iP(T,s_i;r^*)=K$.
2. Set $K_i=P(T,s_i;r^*)$. By construction $\sum c_iK_i=K$.
3. For $r<r^*$ every term $P(T,s_i;r)-K_i$ is positive; for $r>r^*$ every term is negative. Therefore
$$\max\Big(\sum_ic_iP(T,s_i)-K,\,0\Big)=\sum_ic_i\max\big(P(T,s_i)-K_i,\,0\big)$$
4. Price each option on a zero and add.

It fails with two or more factors, because then a set of equations no longer pins down one critical state. It also needs every $c_i$ after $T$ to be positive.

**Worked example B.** Same model. Two-year option on a bond with principal 100 and a 5% semiannual coupon that has 5 years left at option expiry. Strike 98 (cash price).

- $r^*=5.56735\%$. The strikes $K_i$ run from 0.972619 (6 months) to 0.764107 (5 years).
- Nine coupon options contribute 0.659296 in total; the option on the final 102.5 contributes 5.081453.

$$c=\mathbf{5.7407},\qquad p=\mathbf{0.7996}$$

Put–call parity: $c-p=4.9411=P(0,2)(F_B-98)$ with forward price $F_B=103.3613$. Direct integration gives 5.7407.

#### Comparison with Black's model
Black's model for bond options (Chapter 29) assumes that the forward bond price is lognormal with volatility $\sigma_B$:

$$c=P(0,T)[F_BN(d_1)-KN(d_2)],\qquad d_{1,2}=\frac{\ln(F_B/K)\pm\sigma_B^2T/2}{\sigma_B\sqrt T}$$

| | Black | Vasicek/Jamshidian |
|---|---|---|
| Option on a **zero** | — | **Identical** to Black with $\sigma_B=\sigma_P/\sqrt T$ |
| Option on a **coupon bond** | lognormal by assumption | sum of lognormals: nearly, not exactly, lognormal |
| Volatility input | a separate number for each option | all generated by $a$ and $\sigma$ |
| Pull to par | you must lower $\sigma_B$ by hand | automatic |

For example B the Black volatility implied by the exact price is almost flat across strikes: 4.845% ($K=90$), 4.858% ($K=98$), 4.869% ($K=106$). Freezing the weights gives the approximation $\sigma_B\approx\hat D_F\,\text{s.d.}(r_T)/\sqrt T=4.866\%$, where $\hat D_F=3.573$, and a price of 5.7438 against the exact 5.7407.

The real difference is *across expiries*. For options on the same 7-year zero:

| Option expiry (yr) | 0.25 | 1 | 2 | 4 | 6 | 6.75 |
|---|---:|---:|---:|---:|---:|---:|
| Implied Black volatility | 7.27% | 6.44% | 5.36% | 3.23% | 1.09% | 0.27% |

Taking the 2-year volatility of 5.36% and using it for a 5-year at-the-money-forward option on this bond gives 0.0357. The model price is 0.0144. The mistake more than doubles the premium.

#### Bond options under CIR
A closed form exists there too, with noncentral chi-square probabilities replacing $N(\cdot)$. With $\bar r=\ln[A(T,s)/K]/B(T,s)$, $\phi=\dfrac{2\gamma}{\sigma^2(e^{\gamma T}-1)}$, $\psi=\dfrac{a+\gamma}{\sigma^2}$, $d=\dfrac{4ab}{\sigma^2}$ and $B=B(T,s)$:

$$c=P(0,s)\,\chi^2\!\Big(2\bar r[\phi+\psi+B];\,d,\,\tfrac{2\phi^2r_0e^{\gamma T}}{\phi+\psi+B}\Big)-K\,P(0,T)\,\chi^2\!\Big(2\bar r[\phi+\psi];\,d,\,\tfrac{2\phi^2r_0e^{\gamma T}}{\phi+\psi}\Big)$$

With example A's inputs and the volatility-matched $\sigma_{\text{cir}}=0.015/\sqrt{0.04}=0.075$, this gives 0.027286 (confirmed by integration), close to Vasicek's 0.027565.

---

### 10.3 Exact transition densities and simulation schemes

#### Vasicek: always simulate exactly
$$r_{t+h}=b+(r_t-b)e^{-ah}+\sigma\sqrt{\frac{1-e^{-2ah}}{2a}}\;\epsilon$$

There is no discretization error for any $h$. The Euler scheme uses $1-ah$ and $\sigma\sqrt h$ instead. For $a=0.1$:

| Step $h$ | Exact decay | Euler decay | Exact s.d. $/\sigma$ | Euler s.d. $/\sigma$ |
|---:|---:|---:|---:|---:|
| 1/12 | 0.99170 | 0.99167 | 0.2875 | 0.2887 |
| 1 | 0.9048 | 0.9000 | 0.9520 | 1.0000 |
| 5 | 0.6065 | 0.5000 | 1.7778 | 2.2361 |

(The *integral* $\int r\,dt$ still needs either small steps or the joint normal distribution of $r$ and its integral.)

#### CIR: why naive Euler fails
Euler gives $r_{t+h}=r_t+a(b-r_t)h+\sigma\sqrt{r_th}\,\epsilon$. Since $\epsilon$ is unbounded, $r_{t+h}$ can be **negative**, and then $\sqrt{r}$ is undefined at the next step. For $a=0.2$, $b=4\%$, $\sigma=0.2$ and monthly steps, the chance that a *single* step goes negative is 0.03% from $r=4\%$, 3.4% from $r=1\%$ and 15.4% from $r=0.2\%$. The exact process has probability zero.

This holds even when the Feller condition is satisfied. With Problem 31.5's parameters ($2ab=0.006>\sigma^2=0.0049$, $r_0=3\%$), about 1.1% of 5-year monthly Euler paths go negative at least once.

**Remedies:**

| Scheme | Idea | Comment |
|---|---|---|
| **Exact** | Sample $c\,\chi'^2_d(\eta)$ from Section 5.3 | No bias at the grid points; slower |
| **Full truncation** (Lord et al.) | Let the state go negative, but use $r^+=\max(r,0)$ in the drift and volatility | Simple; smallest bias of the simple fixes |
| **Reflection/absorption** | Replace $r$ with $\lvert r\rvert$ or $r^+$ | Biased upwards |
| **QE** (Andersen 2008) | Match the exact conditional mean $m$ and variance $v$ | Fast and accurate with large steps |

**QE algorithm.** Compute $\Psi=v/m^2$.
- If $\Psi\le1.5$: set $r=\frac{m}{1+q^2}(q+\epsilon)^2$ with $q^2=\frac2\Psi-1+\sqrt{\frac2\Psi}\sqrt{\frac2\Psi-1}$.
- If $\Psi>1.5$: put mass $p=\frac{\Psi-1}{\Psi+1}$ at zero and an exponential tail with rate $\frac{1-p}{m}$ above it.

**Stress test.** $a=0.2$, $b=r_0=4\%$, $\sigma=0.2$, so Feller is badly violated ($0.016<0.04$). $T=5$, 200,000 paths, $\int r$ by the trapezoidal rule. Exact values: mean 4.000%, s.d. 5.881%, $P(0,5)=0.83108$. The standard error of the bond price is about 0.0003.

| Scheme | Mean, $h=\frac12$ | s.d., $h=\frac12$ | $P$, $h=\frac12$ | Mean, $h=\frac1{12}$ | $P$, $h=\frac1{12}$ |
|---|---:|---:|---:|---:|---:|
| Exact | 3.997% | 5.894% | 0.83114 | 4.025% | 0.83064 |
| QE | 3.983% | 5.851% | 0.83116 | 4.017% | 0.83077 |
| Full truncation | 3.887% | 6.229% | 0.82719 | 4.005% | 0.83061 |
| Reflection | **5.164%** | 6.071% | **0.80174** | **4.418%** | **0.82223** |

Reflection still misprices the bond by about 1.1% with *monthly* steps. QE is accurate with half-yearly ones.

---

### 10.4 Two-factor Vasicek as G2++

**Model** (Brigo–Mercurio):

$$r=x+y+\varphi(t),\quad dx=-ax\,dt+\sigma_1dz_1,\quad dy=-by\,dt+\sigma_2dz_2,\quad dz_1dz_2=\rho\,dt$$

With constant $\varphi$ it is a two-factor equilibrium model; with $\varphi(t)$ chosen to match the curve it is the two-factor Hull–White model.

**Equivalence with Section 9.2.** Set $y=\dfrac{u}{a-b}$ and $x=r-y$. Then $dx=[(a-b)y-a(x+y)+by]dt+\cdots=-ax\,dt+\cdots$, as required. The volatilities and correlation change, the model does not.

**Bond price.** $\int(x+y)$ is normal, so with $B_k(\tau)=(1-e^{-k\tau})/k$ and constant $\varphi$:

$$P=\exp\!\Big[-\varphi\tau-B_a(\tau)x-B_b(\tau)y+\tfrac12V(\tau)\Big]$$

$$V(\tau)=\int_0^\tau\!\big[\sigma_1^2B_a^2+\sigma_2^2B_b^2+2\rho\sigma_1\sigma_2B_aB_b\big]du$$

**What the second factor buys.** Take $a=0.5$, $b=0.05$, $\sigma_1=1\%$, $\sigma_2=0.8\%$, $\rho=-0.7$. Instantaneous correlations between changes in zero rates:

| Pair | One factor | G2++ |
|---|---:|---:|
| 2y–10y | 1 | 0.781 |
| 5y–30y | 1 | 0.922 |
| 1y–30y | 1 | 0.494 |
| 3m–30y | 1 | 0.324 |

So the curve can twist, which is essential for CMS spread options. A strongly **negative** $\rho$ between the factors is typical in calibration: the fast factor offsets part of the slow one at the short end.

---

### 10.5 Shadow-rate models and the lower bound

**The problem.** With policy rates stuck at the floor, observed short rates are pinned near zero and have almost no volatility. A Gaussian model ignores the floor; CIR respects it but forces rates to leave zero at once, whereas real rates stayed there for years.

**Black's idea (1995).** Cash is an option. Let a **shadow rate** $s_t$ follow a Gaussian model and set

$$r_t=\max(s_t,\;r_{LB})=s_t+\underbrace{\max(r_{LB}-s_t,0)}_{\text{option to hold currency}}$$

The rate can sit at the bound for a long time, and how negative $s_t$ is measures how far policy is from lift-off. The cost is that $r$ is no longer affine, so there is no exact bond formula.

**Tractable approximation (Krippner; Wu–Xia).** Work with forward rates. Let $f^s$ be the shadow instantaneous forward rate and $\omega$ the risk-neutral standard deviation of $s_T$. Then

$$f(\tau)\approx r_{LB}+\omega\,g\!\left(\frac{f^s-r_{LB}}{\omega}\right),\qquad g(z)=zN(z)+N'(z)$$

This is the value of a floored normal variable (Bachelier, Chapter 18). Krippner reaches it by valuing an option on shadow bonds in continuous time; Wu and Xia derive the discrete-time version and estimate a three-factor model with an extended Kalman filter.

**Example.** Vasicek shadow rate with $s_0=-2\%$, $a=0.15$, $b=3\%$, $\sigma=1.2\%$, $r_{LB}=0$. Zero yields:

| Maturity | Plain Vasicek | Approximation | Monte Carlo of $\max(s,0)$ |
|---:|---:|---:|---:|
| 1 | −1.645% | 0.016% | 0.017% |
| 2 | −1.327% | 0.095% | 0.097% |
| 5 | −0.553% | 0.454% | 0.462% |
| 10 | 0.321% | 1.007% | 1.032% |

The approximation is within 1 bp out to 5 years and 2.4 bp too low at 10 years, because $f^s$ contains the full Gaussian convexity adjustment, whereas the floor reduces the variability of $r$ and so the true adjustment.

**Caution.** The *level* of the shadow rate depends heavily on the number of factors, the assumed bound and the sample. Published series for the same date differ by percentage points. Use it as an indicator, not as an observable. A lower bound that itself moves (as in the euro area, where it went below zero) must be modelled too.

---

### 10.6 Practitioner pitfalls

1. **Mixing worlds.** Simulating with $b$ instead of $b^*$ overstates future rates. In the fitted model the two are 3.21% and 1.68%.
2. **Fitting $a$ to history, then pricing options with it.** Option desks imply $a$ and $\sigma$ from caps and swaptions instead.
3. **Comparing Vasicek and CIR with the same $\sigma$.** The units differ. Match $\sigma_{\text{cir}}\sqrt r$ to $\sigma_{\text{vas}}$.
4. **Using a 3-month yield as if it were $r$.** Fine for small $a$, but the fitted "short rate" then carries a little bond-pricing error. It also contains special Treasury demand effects.
5. **Believing the long end.** Every one-factor stationary model forces very long forward rates to be constant.

---

## 11. Reference Python Implementation

The script below reproduces the chapter's key numbers. Hull's worksheet used to be at `www-2.rotman.utoronto.ca/~hull/VasicekCIR`. That address returned a "not found" error when this guide was written (December 2026), so I used the Internet Archive copy: `https://web.archive.org/web/2022id_/https://www-2.rotman.utoronto.ca/~hull/VasicekCIR/VasicekCIR.xls`. Reading the `.xls` file requires `pip install xlrd`.

```python
import sys
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import norm

def vasicek(a, b, s, tau):                      # equations (31.7), (31.8)
    tau = np.asarray(tau, float)
    B = -np.expm1(-a*tau)/a
    A = np.exp((B - tau)*(a*a*b - s*s/2)/a**2 - s*s*B*B/(4*a))
    return A, B

def cir(a, b, s, tau):                          # rescaled by exp(-g*tau): no overflow
    tau = np.asarray(tau, float)
    g = np.sqrt(a*a + 2*s*s); e = np.exp(-g*tau)
    den = (g + a)*(1 - e) + 2*g*e
    return (2*g*np.exp((a - g)*tau/2)/den)**(2*a*b/s**2), 2*(1 - e)/den

def price(model, a, b, s, r, tau):
    A, B = model(a, b, s, tau)
    return A*np.exp(-B*r)

def zero_rate(model, a, b, s, r, tau):          # equation (31.10)
    return -np.log(price(model, a, b, s, r, tau))/np.asarray(tau, float)

def vasicek_zbo(a, b, s, r, K, T, S):           # Jamshidian: (call, put) on a zero
    PT, PS = price(vasicek, a, b, s, r, T), price(vasicek, a, b, s, r, S)
    sp = s*vasicek(a, b, s, S - T)[1]*np.sqrt(-np.expm1(-2*a*T)/(2*a))
    h = np.log(PS/(PT*K))/sp + sp/2
    return (PS*norm.cdf(h) - K*PT*norm.cdf(h - sp),
            K*PT*norm.cdf(sp - h) - PS*norm.cdf(-h))

print("Q31.4 ", price(vasicek, .1, .03, .01, .02, 5))
print("Q31.9 ", price(vasicek, .1, .1, .02, .1, 10), price(cir, .1, .1, .02/.1**.5, .1, 10))
print("ZBO   ", vasicek_zbo(.1, .05, .015, .04, .80, 2, 7))

if len(sys.argv) > 1:                           # path to VasicekCIR.xls
    import xlrd
    sh = xlrd.open_workbook(sys.argv[1]).sheet_by_name("Data (See Section 31.4)")
    r = np.array([sh.cell_value(i, 1) for i in range(1, sh.nrows)])/100
    dt, x, dr = 1/250, r[:-1], np.diff(r)
    m = len(dr)

    # Q31.15 Vasicek: regression, then direct maximization of the likelihood
    slope, icpt = np.polyfit(x, dr, 1)
    res = dr - icpt - slope*x
    a, bs, sig = -slope/dt, -icpt/slope, np.sqrt(res@res/(m - 2)/dt)
    print("OLS   ", a, bs, sig)
    def neg_v(q):
        a_, b_, v = q[0], q[1]/100, (q[2]/100)**2*dt
        return np.sum(np.log(v) + (dr - a_*(b_ - x)*dt)**2/v)
    tol = dict(xatol=1e-9, fatol=1e-8, maxiter=20000)
    v = minimize(neg_v, [.1, 2, 1], method="Nelder-Mead", options=tol)
    print("MLE   ", v.x[0], v.x[1]/100, v.x[2]/100, "objective", -v.fun)

    # market price of risk, Table 31.1
    mat = np.array([.5, 1, 2, 3, 5, 7, 10, 20, 30])
    mkt = np.array([.45, .58, .74, .86, 1.15, 1.40, 1.55, 1.88, 2.24])/100
    r0 = r[-1]
    fit = lambda l: zero_rate(vasicek, a, bs - l*sig/a, sig, r0, mat)
    o = minimize_scalar(lambda l: np.sum((fit(l) - mkt)**2), bounds=(-1, .5), method="bounded")
    print("lambda", o.x, "SSE", o.fun, "\n", 100*fit(o.x))

    # Q31.16 CIR: normal equations of the regression weighted by 1/r
    M = np.array([[np.sum(1/x), m], [m, np.sum(x)]])
    al, be = np.linalg.solve(M, [np.sum(dr/x), np.sum(dr)])
    ac, bc = -be/dt, -al/be
    sc = np.sqrt(np.mean((dr - al - be*x)**2/x)/dt)
    obj = np.sum(-np.log(sc**2*x*dt) - (dr - ac*(bc - x)*dt)**2/(sc**2*x*dt))
    print("CIR   ", ac, bc, sc, "objective", obj)
    fitk = lambda k: zero_rate(cir, ac + k*sc, ac*bc/(ac + k*sc), sc, r0, mat)
    o = minimize_scalar(lambda k: np.sum((fitk(k) - mkt)**2), bounds=(-2, 2), method="bounded")
    k = o.x
    print("k     ", k, "SSE", o.fun, "a", ac + k*sc, "b", ac*bc/(ac + k*sc), "\n", 100*fitk(k))
```

---
## 12. Complete Worked Solutions to All Practice Questions (31.1–31.16)

*Problem statements are paraphrased. All numbers were computed in Python. Questions 31.15 and 31.16 use the 3-month Treasury data in Hull's own worksheet.*

---

### Question 31.1
**Problem:** The short rate is 4% and the standard deviation of its change over a short period $\Delta t$ is $0.01\sqrt{\Delta t}$. What does this become when the short rate rises to 8% in (a) Vasicek, (b) Rendleman–Bartter, (c) CIR?

**Solution:** Look at how $s(r)$ scales with $r$.

| Model | $s(r)$ | Scaling | New standard deviation |
|---|---|---:|---:|
| (a) Vasicek | $\sigma$ | 1 | $\mathbf{0.01\sqrt{\Delta t}}$ |
| (b) Rendleman–Bartter | $\sigma r$ | $8/4=2$ | $\mathbf{0.02\sqrt{\Delta t}}$ |
| (c) CIR | $\sigma\sqrt r$ | $\sqrt{8/4}=1.4142$ | $\mathbf{0.01414\sqrt{\Delta t}}$ |

The implied parameters are $\sigma=0.01$, $0.25$ and $0.05$ respectively.

---

### Question 31.2
**Problem:** A mean-reverting or path-dependent stock price would mean market inefficiency. Why is the same not true of the short rate?

**Solution:** Because **the short-term interest rate is not the price of a traded security.**

If a stock price were predictably mean reverting, you could buy when it was low and sell when it was high, and earn excess returns. Competition would remove the pattern. You cannot buy "the short rate" and hold it. When $r$ is 1% and expected to rise, nothing can be purchased at 1% and sold later at the higher level.

What *can* be traded are bonds, and their prices **already include** the expected mean reversion through $A(t,T)$ and $B(t,T)$. In the model, bond prices have expected return $r$ in the risk-neutral world (31.11), with no predictable excess profit. So mean-reverting rates are fully consistent with efficient bond markets.

---

### Question 31.3
**Problem:** Explain the difference between a one-factor and a two-factor model.

**Solution:**
- **One-factor:** one source of uncertainty (one Wiener process). All rates move in the same direction in a short interval, though by different amounts. Changes in all rates are instantaneously perfectly correlated.
- **Two-factor:** two sources of uncertainty, possibly correlated. Short and long rates can move in opposite directions, so a richer set of twists and volatility patterns is possible.

"One factor" does not mean one *parameter*, nor that the curve shifts in parallel.

---

### Question 31.4
**Problem:** Vasicek, risk-neutral $a=0.1$, $b=0.03$, $\sigma=0.01$. Price a 5-year zero with principal \$1 when $r=2\%$.

**Solution:**

$$B(0,5)=\frac{1-e^{-0.5}}{0.1}=3.934693$$

$$\ln A=\frac{(3.934693-5)(0.1^2\times0.03-0.01^2/2)}{0.1^2}-\frac{0.01^2\times3.934693^2}{4\times0.1}=-0.026633-0.003870=-0.030503$$

$$A(0,5)=0.969957,\qquad P(0,5)=0.969957\,e^{-3.934693\times0.02}=\boxed{0.89655}$$

The price is about **\$0.897**, a 5-year zero rate of 2.184%. This lies between $r=2\%$ and $b=3\%$, as it should.

---

### Question 31.5
**Problem:** CIR, risk-neutral $a=0.1$, $b=0.03$, $\sigma=0.07$. The market price of interest rate risk is $-1$ times $\sqrt r$. Give the risk-neutral and real-world processes for (a) the short rate and (b) a zero-coupon bond with a current maturity of 4 years.

**Solution:** $k=-1$.

**(a) Short rate**
- Risk-neutral: $dr=0.1(0.03-r)\,dt+0.07\sqrt r\,dz$
- Real world: $a^*=a-k\sigma=0.1+0.07=0.17$ and $b^*=ab/a^*=0.003/0.17=0.01765$, so

$$\boxed{dr=0.17(0.01765-r)\,dt+0.07\sqrt r\,dz}$$

Reversion is faster and to a lower level. The Feller condition holds in both worlds: $2ab=0.006>\sigma^2=0.0049$.

**(b) Four-year zero**

$$\gamma=\sqrt{0.1^2+2\times0.07^2}=0.140712,\qquad B(0,4)=\frac{2(e^{0.562850}-1)}{0.240712\,(e^{0.562850}-1)+0.281425}=3.2619$$

$\sigma B=0.07\times3.2619=0.2283$. So, **at the current time** (when the maturity is 4 years):

- Risk-neutral: $\boxed{dP=rP\,dt-0.2283\sqrt r\,P\,dz}$
- Real world: $\boxed{dP=(r+0.2283\,r)P\,dt-0.2283\sqrt r\,P\,dz=1.2283\,rP\,dt-0.2283\sqrt r\,P\,dz}$

The coefficient shrinks as the bond ages. It is 0.1803 with 3 years left, 0.1265 with 2 and 0.0666 with 1. In general replace 0.2283 by $0.07\,B(t,4)$.

*Illustration:* the question does not give $r$. If $r=3\%$, the volatility is $0.2283\sqrt{0.03}=3.95\%$ and the real-world expected return is 3.69%, a 0.69% premium.

---

### Question 31.6
**Problem:** The market price of risk is $\lambda_1+\lambda_2r$ with both constants negative. If the real-world process is Vasicek's, show that the risk-neutral process has the same form, and relate the parameters.

**Solution:** Real world: $dr=a^*(b^*-r)\,dt+\sigma\,dz$. Moving to the risk-neutral world subtracts $\lambda\sigma$ from the drift:

$$a^*(b^*-r)-(\lambda_1+\lambda_2r)\sigma=(a^*b^*-\lambda_1\sigma)-(a^*+\lambda_2\sigma)\,r$$

This is again $a(b-r)$ with constant $\sigma$, so the process is Vasicek with

$$\boxed{\text{(a)}\;\;a=a^*+\lambda_2\sigma}\qquad\boxed{\text{(b)}\;\;b=\frac{a^*b^*-\lambda_1\sigma}{a^*+\lambda_2\sigma}}$$

**Interpretation:** since $\lambda_2<0$, reversion is **slower** in the risk-neutral world. Since $\lambda_1<0$ as well, the numerator is larger and the denominator smaller, so the reversion level is **higher** (for $b^*>0$). We need $a^*+\lambda_2\sigma>0$ for the risk-neutral process to be mean reverting. Setting $\lambda_2=0$ recovers Section 31.3.

*Extension:* this is a one-factor version of Duffee's (2002) "essentially affine" specification. It lets the term premium vary with $r$.

---

### Question 31.7
**Problem:** The short rate is observed at intervals $\Delta t$: $r_0,\dots,r_m$. Show that the maximum likelihood estimates of $a$, $b^*$, $\sigma$ in Vasicek's model maximize
$$\sum_{i=1}^m\left(-\ln(\sigma^2\Delta t)-\frac{[r_i-r_{i-1}-a(b^*-r_{i-1})\Delta t]^2}{\sigma^2\Delta t}\right)$$

**Solution:** In discrete form $r_i-r_{i-1}=a(b^*-r_{i-1})\Delta t+\sigma\epsilon_i\sqrt{\Delta t}$. So, conditional on $r_{i-1}$, the change is normal with mean $a(b^*-r_{i-1})\Delta t$ and variance $\sigma^2\Delta t$. Its density is

$$\frac{1}{\sqrt{2\pi\sigma^2\Delta t}}\exp\!\left(-\frac{[r_i-r_{i-1}-a(b^*-r_{i-1})\Delta t]^2}{2\sigma^2\Delta t}\right)$$

The process is Markov, so the likelihood of the sample is the product of these terms. Its logarithm is

$$\ln\mathcal L=\sum_{i=1}^m\left(-\tfrac12\ln(2\pi)-\tfrac12\ln(\sigma^2\Delta t)-\frac{[\cdots]^2}{2\sigma^2\Delta t}\right)$$

The first term is a constant, and multiplying by 2 does not move the maximum. Dropping both gives the stated expression. $\blacksquare$

**Consequence.** For *any* $\sigma$, maximizing over $a$ and $b^*$ means minimizing $\sum[\cdots]^2$, which is ordinary least squares. Differentiating with respect to $\sigma^2$ gives $\hat\sigma^2\Delta t=\frac1m\sum[\cdots]^2$.

---

### Question 31.8
**Problem:** Calculate $\hat D$ for a 2-year bond with principal \$100 paying semiannual coupons at \$3 per year. Vasicek with $a=0.13$, $b=0.012$, $\sigma=0.01$, $r=1\%$. Show that it correctly predicts the effect of $r$ rising to 1.05%.

**Solution:** Coupons are \$1.50 every six months.

| $T_i$ | $c_i$ | $A$ | $B=\hat D_i$ | $P$ at $r=1\%$ | $c_iP$ | $P$ at $r=1.05\%$ | $c_iP$ |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 1.5 | 0.999811 | 0.484096 | 0.994983 | 1.49247 | 0.994742 | 1.49211 |
| 1.0 | 1.5 | 0.999268 | 0.937727 | 0.989942 | 1.48491 | 0.989477 | 1.48422 |
| 1.5 | 1.5 | 0.998404 | 1.362810 | 0.984890 | 1.47733 | 0.984219 | 1.47633 |
| 2.0 | 101.5 | 0.997248 | 1.761142 | 0.979839 | 99.45361 | 0.978976 | 99.36607 |
| **Sum** | | | | | **103.90833** | | **103.81873** |

$$\hat D=\frac{\sum c_iP_iB_i}{Q}=\boxed{1.7254}$$

**Test.** With $\Delta r=0.0005$:
- Predicted: $-Q\hat D\,\Delta r=-103.90833\times1.72537\times0.0005=-0.08964$
- Actual: $103.81873-103.90833=-0.08960$

They agree to 0.00004. That residual is the convexity term $\frac12\hat CQ(\Delta r)^2=\frac12\times3.011\times103.908\times0.0005^2=0.00004$.

For comparison, the ordinary duration is 1.957. $\hat D$ is smaller because of mean reversion.

---

### Question 31.9
**Problem:** $a=b=0.1$ in both Vasicek and CIR. The initial short rate is 10% and the initial standard deviation of the change in a short time $\Delta t$ is $0.02\sqrt{\Delta t}$. Compare the prices of a 10-year zero.

**Solution:**

**Vasicek:** $\sigma=0.02$.
$$B=\frac{1-e^{-1}}{0.1}=6.32121,\qquad A=0.715867,\qquad P=0.715867\,e^{-0.632121}=\boxed{0.38046}$$

**CIR:** $\sigma\sqrt{0.1}=0.02$ gives $\sigma=0.063246$ and $\sigma^2=0.004$. Then $\gamma=\sqrt{0.01+0.008}=0.134164$, $2ab/\sigma^2=5$, and

$$B=6.07650,\qquad A=0.697458,\qquad P=0.697458\,e^{-0.607650}=\boxed{0.37986}$$

| | Price | 10-year zero rate |
|---|---:|---:|
| Vasicek | 0.38046 | 9.664% |
| CIR | 0.37986 | 9.680% |

The prices differ by only 0.16%. Once initial volatilities are matched, the choice of model hardly matters for *bond prices*. Vasicek is slightly dearer: low-rate paths add the most value to $e^{-\int r}$, and on those paths CIR's volatility shrinks. The difference is much larger for out-of-the-money options.

---

### Question 31.10
**Problem:** $r=4\%$. Real world: $dr=0.1(0.05-r)dt+0.01\,dz$. Risk-neutral: $dr=0.1(0.11-r)dt+0.01\,dz$. (a) Market price of interest rate risk? (b), (c) Expected return and volatility of a 5-year zero in the risk-neutral and real worlds?

**Solution:**

**(a)** Real drift = risk-neutral drift $+\lambda\sigma$:
$$0.1(0.05-r)=0.1(0.11-r)+0.01\lambda\;\Rightarrow\;0.01\lambda=-0.006\;\Rightarrow\;\boxed{\lambda=-0.6}$$

**(b)** $B(0,5)=(1-e^{-0.5})/0.1=3.9347$.
- Expected return: $r=\boxed{4\%}$
- Volatility: $\sigma B=0.01\times3.9347=\boxed{3.93\%}$

**(c)**
- Expected return: $r-\lambda\sigma B=0.04+0.6\times0.039347=\boxed{6.36\%}$
- Volatility: $\boxed{3.93\%}$, unchanged

These are instantaneous values. The extra 2.36% is the bond's volatility times the bond's own market price of risk, $+0.6$. (That is a very high Sharpe ratio, so the numbers are for teaching only.)

---

### Question 31.11
**Problem:** (a) Find $\partial^2P/\partial r^2$ in Vasicek and CIR. (b) What is the convexity analogue $\hat C$ of $\hat D$? (c) What is $\hat C$ for $P(t,T)$ and for a coupon bond? (d) Expand $\Delta P$ in $\Delta r$ and $(\Delta r)^2$.

**Solution:**

**(a)** $P=Ae^{-Br}$ in both, so $\boxed{\dfrac{\partial^2P}{\partial r^2}=B(t,T)^2P(t,T)}$, with the $B$ of the relevant model.

**(b)** By analogy with $C=\frac1Q\frac{\partial^2Q}{\partial y^2}$: $\boxed{\hat C=\dfrac1Q\dfrac{\partial^2Q}{\partial r^2}}$

**(c)** For a zero, $\hat C=B(t,T)^2$. For a coupon bond take the price-weighted average:
$$\hat C=\sum_i\frac{c_iP(t,T_i)}{Q}\,B(t,T_i)^2$$
For the bond in Question 31.8, $\hat C=3.011$. Averaging $\hat D_i^2$ is not the same as squaring the average: $\hat D^2=2.977$.

**(d)**
$$\boxed{\Delta P=-B(t,T)P\,\Delta r+\tfrac12B(t,T)^2P\,(\Delta r)^2+\cdots}\qquad\text{or}\qquad\frac{\Delta P}{P}=-\hat D\,\Delta r+\tfrac12\hat C(\Delta r)^2+\cdots$$

**Check** with the Question 31.4 bond ($P=0.896554$):

| $\Delta r$ | Exact new price | First order | Second order |
|---:|---:|---:|---:|
| +1% | 0.861962 | 0.861277 | 0.861971 |
| +2% | 0.828705 | 0.826001 | 0.828777 |

---

### Question 31.12
**Problem:** Risk-neutral Vasicek with $a=0.15$, $b=0.025$, $\sigma=0.012$; market price of interest rate risk $-0.2$. Give the risk-neutral and real-world processes for (a) the short rate and (b) a zero with a current maturity of 3 years.

**Solution:**

**(a)** $b^*=b+\lambda\sigma/a=0.025-\dfrac{0.2\times0.012}{0.15}=0.025-0.016=0.009$

- Risk-neutral: $\boxed{dr=0.15(0.025-r)\,dt+0.012\,dz}$
- Real world: $\boxed{dr=0.15(0.009-r)\,dt+0.012\,dz}$

**(b)** $B(0,3)=\dfrac{1-e^{-0.45}}{0.15}=2.41581$, so $\sigma B=0.02899$ and $-\lambda\sigma B=0.00580$. At the current time:

- Risk-neutral: $\boxed{dP=rP\,dt-0.0290\,P\,dz}$
- Real world: $\boxed{dP=(r+0.0058)P\,dt-0.0290\,P\,dz}$

The bond earns a 58 bp risk premium. Later, replace $B(0,3)$ by $B(t,3)$: both the volatility and the premium shrink to zero at maturity.

---

### Question 31.13
**Problem:** The market price of risk is $\lambda_1/\sqrt r+\lambda_2\sqrt r$. If the real-world process is CIR, show that the risk-neutral process has the same form, and relate the parameters.

**Solution:** Real world: $dr=a^*(b^*-r)\,dt+\sigma\sqrt r\,dz$. The drift adjustment is

$$\lambda s=\Big(\frac{\lambda_1}{\sqrt r}+\lambda_2\sqrt r\Big)\sigma\sqrt r=\lambda_1\sigma+\lambda_2\sigma r$$

which is linear in $r$. The risk-neutral drift is therefore

$$a^*(b^*-r)-\lambda_1\sigma-\lambda_2\sigma r=(a^*b^*-\lambda_1\sigma)-(a^*+\lambda_2\sigma)\,r$$

This is $a(b-r)$ with the volatility $\sigma\sqrt r$ unchanged, so it is CIR with

$$\boxed{\text{(a)}\;\;a=a^*+\lambda_2\sigma}\qquad\boxed{\text{(b)}\;\;b=\frac{a^*b^*-\lambda_1\sigma}{a^*+\lambda_2\sigma}}$$

The relationships are the same as in Question 31.6. With $\lambda_1=0$, $\lambda_2=k$ we recover Section 31.3.

**Technical caution.** Now $ab\ne a^*b^*$, so the Feller condition may differ between the two worlds, and $\lambda_1/\sqrt r$ explodes at $r=0$. The change of measure is valid only if zero is unattainable in **both** worlds: $2a^*b^*\ge\sigma^2$ and $2ab\ge\sigma^2$ (Cheridito, Filipović and Kimmel, 2007).

---

### Question 31.14
**Problem:** For the two-factor extension of Vasicek, derive the PDE for $P(t,T)$ and the equations for $A$, $B$ and $C$ in $P=Ae^{-Br-Cu}$. Show that (31.7) and (31.14) satisfy them.

**Solution:** The processes are $dr=(u-ar)dt+\sigma_1dz_1$ and $du=-bu\,dt+\sigma_2dz_2$, with correlation $\rho$.

**Step 1: PDE.** By the multivariate Itô's lemma (14A.10) the drift of $P$ is the left side below. In the risk-neutral world it equals $rP$:

$$\boxed{\frac{\partial P}{\partial t}+(u-ar)\frac{\partial P}{\partial r}-bu\frac{\partial P}{\partial u}+\frac12\sigma_1^2\frac{\partial^2P}{\partial r^2}+\frac12\sigma_2^2\frac{\partial^2P}{\partial u^2}+\rho\sigma_1\sigma_2\frac{\partial^2P}{\partial r\partial u}=rP}$$

**Step 2: substitute.** With $P=Ae^{-Br-Cu}$, dividing by $P$:

$$\frac{A_t}{A}-B_tr-C_tu-(u-ar)B+buC+\tfrac12\sigma_1^2B^2+\tfrac12\sigma_2^2C^2+\rho\sigma_1\sigma_2BC=r$$

**Step 3: match terms** in $r$, $u$ and the constant:

$$\boxed{B_t-aB+1=0}\qquad\boxed{C_t-bC+B=0}$$
$$\boxed{A_t+\tfrac12\sigma_1^2AB^2+\tfrac12\sigma_2^2AC^2+\rho\sigma_1\sigma_2ABC=0}$$

with $B(T,T)=C(T,T)=0$ and $A(T,T)=1$.

**Step 4: check $B$.** From $B=(1-e^{-a\tau})/a$ we get $B_t=-e^{-a\tau}$. Then $B_t-aB+1=-e^{-a\tau}-(1-e^{-a\tau})+1=0$ ✓

**Step 5: check $C$.** From (31.14), using $\partial\tau/\partial t=-1$:

$$C_t=\frac{e^{-a\tau}}{a-b}-\frac{e^{-b\tau}}{a-b},\qquad -bC=-\frac{b\,e^{-a\tau}}{a(a-b)}+\frac{e^{-b\tau}}{a-b}-\frac1a$$

Adding them:
$$C_t-bC=\frac{e^{-a\tau}}{a-b}\Big(1-\frac ba\Big)-\frac1a=\frac{e^{-a\tau}}a-\frac1a=-B\;\checkmark$$

Boundary: $C(T,T)=\dfrac{b-a+(a-b)}{ab(a-b)}=0$ ✓

**Step 6: $A$ in integral form.**
$$\ln A(t,T)=\int_0^{T-t}\Big[\tfrac12\sigma_1^2B^2+\tfrac12\sigma_2^2C^2+\rho\sigma_1\sigma_2BC\Big]ds$$

**Numerical check.** $a=0.3$, $b=0.1$, $\sigma_1=1\%$, $\sigma_2=0.725\%$, $\rho=0.4$, $r=3\%$, $u=0.012$, $\tau=8$. The ODEs and the formulas both give $B=3.03094$ and $C=12.37885$; $\ln A=0.014125$. The bond price is 0.79824. A Monte Carlo simulation gives 0.79768 with standard error 0.00043 ✓

---

### Question 31.15
**Problem:** Use the result of Question 31.7 to fit Vasicek's model to the Section 31.4 data. Verify that regression and maximum likelihood agree.

**Solution:** I maximized the Question 31.7 objective numerically over the 8,663 daily changes.

| | $a$ | $b^*$ | $\sigma$ |
|---|---:|---:|---:|
| Regression | 0.13615 | 1.6795% | 1.1922% |
| Maximum likelihood | 0.13615 | 1.6795% | 1.1921% |

The maximized objective is 115,914.2. **The two approaches agree**, and Question 31.7 shows why: the likelihood is maximized over $a$ and $b^*$ by least squares. The tiny gap in $\sigma$ is a degrees-of-freedom matter. Regression divides the sum of squares by $m-2=8661$, maximum likelihood by $m=8663$.

*Is the discretization a problem?* Using the exact transition instead, $e^{-a\Delta t}=1+\beta$, gives $a=-\ln(1-0.00054461)\times250=0.13619$ rather than 0.13615. With daily data it makes no difference.

---

### Question 31.16
**Problem:** What is the CIR counterpart of the Question 31.7 result? Estimate $a$, $b$, $\sigma$ for CIR by maximum likelihood with the same data. With market price of risk $k\sqrt r$, use Table 31.1's market data to find the best-fit $k$.

**Solution:**

**Step 1: the likelihood.** In discrete form $r_i-r_{i-1}=a^*(b^*-r_{i-1})\Delta t+\sigma\sqrt{r_{i-1}}\,\epsilon_i\sqrt{\Delta t}$. The conditional variance is now $\sigma^2r_{i-1}\Delta t$. Repeating the argument of Question 31.7, maximize

$$\boxed{\sum_{i=1}^m\left(-\ln(\sigma^2r_{i-1}\Delta t)-\frac{[r_i-r_{i-1}-a^*(b^*-r_{i-1})\Delta t]^2}{\sigma^2r_{i-1}\Delta t}\right)}$$

**Step 2: closed form.** For given $\sigma$ this is least squares with **weights $1/r_{i-1}$**. Put $\alpha=a^*b^*\Delta t$, $\beta=-a^*\Delta t$, $\Delta_i=r_i-r_{i-1}$. The normal equations are

$$\alpha\sum\frac1{r_{i-1}}+\beta m=\sum\frac{\Delta_i}{r_{i-1}},\qquad\alpha m+\beta\sum r_{i-1}=r_m-r_0,\qquad\hat\sigma^2=\frac1{m\Delta t}\sum\frac{(\Delta_i-\alpha-\beta r_{i-1})^2}{r_{i-1}}$$

**Step 3: estimates.** All rates in the sample are positive (the minimum is 0.01%), so every observation can be used. A direct numerical maximization confirms the closed form.

| Real-world parameter | CIR | Vasicek (for comparison) |
|---|---:|---:|
| $a^*$ | **0.2007** | 0.1362 |
| $b^*$ | **2.468%** | 1.680% |
| $\sigma$ | **0.0772** | 0.0119 |
| Maximized objective | 118,585.7 | 115,914.2 |

The Feller condition holds: $2a^*b^*=0.00990>\sigma^2=0.00596$.

**Step 4: fit $k$.** For each trial $k$ set $a=a^*+k\sigma$ and $b=a^*b^*/a$, compute CIR zero rates with $r_0=0.30\%$, and minimize the squared errors:

$$\boxed{k=-0.262}\qquad a=0.1804,\quad b=2.744\%$$

| Maturity | Market (%) | CIR (%) | Vasicek (%) |
|---:|---:|---:|---:|
| 0.5 | 0.45 | 0.407 | 0.396 |
| 1 | 0.58 | 0.508 | 0.487 |
| 2 | 0.74 | 0.691 | 0.655 |
| 3 | 0.86 | 0.853 | 0.805 |
| 5 | 1.15 | 1.123 | 1.062 |
| 7 | 1.40 | 1.336 | 1.273 |
| 10 | 1.55 | 1.575 | 1.524 |
| 20 | 1.88 | 1.993 | 2.020 |
| 30 | 2.24 | 2.167 | 2.263 |
| **RMSE** | | **6.1 bp** | **8.6 bp** |

$k<0$, as expected.

**Step 5: should you trust it?** Hull remarks (footnote 5) that the CIR results on this data are "not as reasonable". The headline numbers look sensible, but closer inspection supports his doubt:

1. **The weights $1/r$ hand control to the near-zero years.** An observation at 0.01% gets 1,000 times the weight of one at 10%. Dropping the 661 changes that start from a rate below 0.05% changes the estimates to $a^*=0.078$ and $b^*=-0.6\%$. A negative reversion level is meaningless in CIR.
2. **A few days dominate.** Ten of the 8,663 observations account for 34% of $\hat\sigma^2$. The largest is a jump of 0.76 percentage points from a rate of 0.23%.
3. **The $\sqrt r$ rule misses the data in the middle.** Annualized volatility of daily changes, by level of the rate:

| Rate level | Observations | Actual volatility | CIR-implied $\sigma\sqrt r$ |
|---|---:|---:|---:|
| below 0.2% | 1,718 | 0.21% | 0.21% |
| 0.2%–2% | 1,155 | 0.98% | 0.82% |
| 2%–4% | 1,092 | 0.97% | 1.38% |
| 4%–6% | 2,599 | 0.95% | 1.75% |
| 6%–8% | 1,008 | 1.29% | 2.04% |
| above 8% | 1,091 | 2.36% | 2.38% |

Volatility is roughly **constant** at about 1% between 0.2% and 6% (which favours Vasicek), collapses near zero (which favours CIR), and is high in the early 1980s. Neither model is right everywhere. CIR's higher likelihood comes largely from the near-zero period, when rates hardly moved.

4. **$a^*$ is poorly determined.** Its standard error is 0.066, so a two-standard-error range is about 0.07 to 0.33.

*Robustness:* sampling every 21 days and using the **exact** noncentral chi-square likelihood gives $a^*=0.151$, $b^*=1.92\%$, $\sigma=0.079$. The volatility is stable; the drift parameters are not.

---

## 13. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 32 (No-Arbitrage Models of the Short Rate)**, make sure you can do the following without notes.

1. **Explain the logic.** Why does a risk-neutral process for $r$ determine the whole curve? Why is today's curve an output here and an input in Chapter 32?
2. **Derive.** Go from Itô's lemma to the PDE (31.5), then to the ODEs for $A$ and $B$ in both models.
3. **Refute.** Show in three lines that a flat, randomly moving curve is impossible.
4. **Compute.** Price a zero in Vasicek and in CIR with a calculator.
5. **Classify.** State when the curve is normal, humped or inverted. Know why $R(\infty)<b$.
6. **Change worlds.** Move between $(a,b)$ and $(a^*,b^*)$ in both directions, with the right signs, and explain why volatility is unchanged.
7. **Estimate.** Turn regression output into $a$, $b^*$, $\sigma$, then fit $\lambda$. Say which estimate you trust least, and why.
8. **Price options.** Derive $\sigma_P$ and explain the $r^*$ trick and why it needs a single factor.
9. **Simulate.** Write the exact Vasicek step. Explain why Euler breaks for CIR and name two remedies.
10. **Know the limits.** Name one feature of real curves missed by each of: one factor, constant $\lambda$, $\sqrt r$ volatility, no lower bound.

### One-page formula summary

| Item | Vasicek | CIR |
|---|---|---|
| Risk-neutral process | $a(b-r)dt+\sigma dz$ | $a(b-r)dt+\sigma\sqrt r\,dz$ |
| $B(\tau)$ | $\frac{1-e^{-a\tau}}a$ | $\frac{2(e^{\gamma\tau}-1)}{(\gamma+a)(e^{\gamma\tau}-1)+2\gamma}$ |
| $\ln A(\tau)$ | $\frac{(B-\tau)(a^2b-\sigma^2/2)}{a^2}-\frac{\sigma^2B^2}{4a}$ | $\frac{2ab}{\sigma^2}\ln\frac{2\gamma e^{(a+\gamma)\tau/2}}{(\gamma+a)(e^{\gamma\tau}-1)+2\gamma}$ |
| Distribution of $r_T$ | normal | scaled noncentral $\chi^2$ |
| Long yield | $b-\frac{\sigma^2}{2a^2}$ | $\frac{2ab}{a+\gamma}$ |
| Bond volatility | $\sigma B$ | $\sigma\sqrt r\,B$ |
| Real-world parameters | $a^*=a,\ b^*=b+\frac{\lambda\sigma}a$ | $a^*=a-k\sigma,\ b^*=\frac{ab}{a^*}$ |
| Real-world bond drift | $r-\lambda\sigma B$ | $r-k\sigma Br$ |
| Estimation | least squares | least squares weighted by $1/r$ |
| Fit to Hull's data | $\lambda=-0.175$ | $k=-0.262$ |
| Option on a zero | Black with $\sigma_B=\sigma_P/\sqrt T$ | noncentral $\chi^2$ |
