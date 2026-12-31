# Chapter 32: No-Arbitrage Models of the Short Rate — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 32 (pp. 732–754)

> **Chapter Thesis:** An equilibrium model *outputs* a yield curve. A no-arbitrage model takes today's yield curve as an *input*, by putting a function of time $\theta(t)$ in the drift of the short rate. Once $\theta(t)$ has absorbed the curve, only the volatility parameters ($a$ and $\sigma$) are left to choose, and they are calibrated to option prices. The normal models (Ho–Lee, Hull–White) have closed-form bond and option prices. Every model of the form $df(r)=[\theta(t)-af(r)]dt+\sigma\,dz$ can be put on a trinomial tree with the same two-stage procedure.

**Conventions used throughout**

- All processes are in the traditional risk-neutral world (money market account as numeraire). Rates are continuously compounded unless stated otherwise.
- $r$ is the *instantaneous* short rate. $R$ is the $\Delta t$-period rate that appears on a tree. They are not interchangeable (Section 6.7).
- Every number was recomputed in Python at full precision and rounded only for display. The code in Section 11 re-checks the book examples, the numerical practice answers and the main extension results.
- "Section 32.x" means a section of Hull's chapter. Other section numbers refer to this guide. Material beyond the book is in Section 9 or marked *(beyond Hull)*.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 32.1 — Extensions of Equilibrium Models](#2-section-321--extensions-of-equilibrium-models)
3. [Section 32.2 — Options on Bonds](#3-section-322--options-on-bonds)
4. [Section 32.3 — Volatility Structures](#4-section-323--volatility-structures)
5. [Section 32.4 — Interest Rate Trees](#5-section-324--interest-rate-trees)
6. [Section 32.5 — A General Tree-Building Procedure](#6-section-325--a-general-tree-building-procedure)
7. [Section 32.6 — Calibration](#7-section-326--calibration)
8. [Section 32.7 — Hedging Using a One-Factor Model](#8-section-327--hedging-using-a-one-factor-model)
9. [Advanced Extensions](#9-advanced-extensions)
10. [Complete Worked Solutions to All Practice Questions (32.1–32.17)](#10-complete-worked-solutions-to-all-practice-questions-3213217)
11. [Python Toolkit](#11-python-toolkit)
12. [Formula Sheet, Pitfalls & Mastery Checklist](#12-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 Equilibrium versus No-Arbitrage

| | Equilibrium model (Chapter 31) | No-arbitrage model (Chapter 32) |
|---|---|---|
| Today's term structure | **Output** | **Input** |
| Fit to today's curve | Approximate | Exact |
| Drift of $r$ | Usually not a function of time | Generally a function of time |
| Examples | Vasicek, CIR, Rendleman–Bartter | Ho–Lee, Hull–White, BDT, Black–Karasinski |
| Natural use | Long-horizon scenario analysis | Valuing interest rate derivatives |

**Why the drift must depend on time.** The shape of the initial zero curve governs the average path of $r$. Where the curve is steeply upward sloping, $r$ has a positive drift. Where it is steeply downward sloping, $r$ has a negative drift.

### 1.2 Why Traders Insist on an Exact Fit

Hull notes that a 1% error in the price of the underlying bond may lead to a 25% error in an option price. The effect can be larger still.

**Illustration** *(beyond Hull)*. A 1-year at-the-money-forward call on a 5-year zero-coupon bond, with a flat 5% curve and Hull–White parameters $a=0.1$, $\sigma=0.01$:

| Error in the 5-year bond price | Call price (per 100 face) | Error in the call |
|---:|---:|---:|
| $-1\%$ | 0.630 | $-35\%$ |
| None | 0.975 | — |
| $+1\%$ | 1.418 | $+45\%$ |

The bond price has a standard deviation of only 3.1% over the option's life, so a 1% pricing error is a third of a standard deviation.

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $r$, $R$ | Instantaneous short rate; $\Delta t$-period rate |
| $F(0,t)$, $F_t(0,t)$ | Instantaneous forward rate at time 0 for maturity $t$; its partial derivative with respect to $t$ |
| $P(t,T)$ | Price at $t$ of a risk-free zero-coupon bond paying \$1 at $T$ |
| $\theta(t)$ | Time function in the drift that fits the initial curve |
| $a$, $\sigma$ | Mean reversion rate; volatility parameter |
| $B(t,T)$ | $(1-e^{-a(T-t)})/a$, or $T-t$ when $a=0$ |
| $\sigma_P$ | Standard deviation of the log of the bond price at option maturity |
| $R^*$ | Zero-mean version of $R$, with $\theta=0$ and starting value 0 |
| $(i,j)$ | Tree node at time $i\Delta t$ with $R^*=j\Delta R$ |
| $\alpha_i$ | Shift applied to every node at time $i\Delta t$ to fit the curve |
| $Q_{i,j}$ | Value today of \$1 paid only if node $(i,j)$ is reached (Arrow–Debreu price) |

### 1.4 Equation Map

| Equation | Content | Here |
|---|---|---|
| (32.1)–(32.3) | Ho–Lee: process, $\theta(t)$, bond price | 2.1 |
| (32.4)–(32.8) | Hull–White: process, $\theta(t)$, bond price | 2.2 |
| (32.9) | Black–Karasinski process | 2.4 |
| (32.10) | Option on a zero-coupon bond | 3.1 |
| (32.11)–(32.12) | Tree value of a zero-coupon bond, normal model | 6.4 |
| (32.13)–(32.14) | General $f(r)$ model and its bond price condition | 6.5 |
| (32.15)–(32.17) | Bond price in terms of the tree rate $R$ | 6.7 |

> **Four cross-references in the book to read with care.** (i) Page 736 says the two-factor equilibrium model is in Section 31.4; Problem 31.14 places it in Section 31.5. (ii) Footnote 10 cites equation (32.7) for $\theta(t)$; it needs (32.5). (iii) Page 748 sends you to Problem 32.15 for the proof of (32.15)–(32.17); the proof is Problem 32.14. (iv) Problem 32.15(e) refers to the node notation of Section 32.4; the $(i,j)$ notation is defined in Section 32.5.

### 1.5 Figure and Table Map

Each printed figure and table was checked against the chapter text.

| Item | Page | Content | Here | Check |
|---|---:|---|---|---|
| Figure 32.1 | 733 | Ho–Lee: short rate against the initial forward curve | 2.1 | Schematic |
| Figure 32.2 | 734 | Hull–White: the same, with mean reversion | 2.2 | Schematic |
| Figure 32.3 | 738 | Volatility of the 3-month forward rate, three models | 4 | Shapes reproduced numerically |
| Figure 32.4 | 739 | Rollback on a two-step trinomial tree | 5.2 | Recomputed |
| Figure 32.5 | 740 | Three branching patterns | 5.3 | Schematic |
| Figure 32.6 | 741 | Tree for $R^*$ (first stage) | 6.3 | Recomputed |
| Table 32.1 | 743 | Zero rates for Figures 32.6–32.8 | 6.4 | Input |
| Figure 32.7 | 744 | Tree for $R$ (second stage) | 6.4 | Recomputed |
| Figure 32.8 | 746 | Black–Karasinski tree | 6.5 | Recomputed |
| Table 32.2 | 748 | 15-point zero curve | 6.7 | Input |
| Table 32.3 | 749 | Convergence of the tree in Example 32.1 | 6.7 | Compared column by column |
| Figure 32.9 | 750 | DerivaGem tree for an American bond option | 6.8 | Rolled back from its printed bond prices, rates and probabilities: 0.6719 at the root, against 0.671933 |

Hull also refers to these Technical Notes on his website: **14** (two-factor model), **15** (coupon-bond options), **16** (non-constant time steps and parameters), **23** (building the BDT tree) and **31** (Ho–Lee and Hull–White formulas).

---

## 2. Section 32.1 — Extensions of Equilibrium Models

### 2.1 The Ho–Lee Model (1986)

$$\boxed{dr=\theta(t)\,dt+\sigma\,dz}\tag{32.1}$$

$$\theta(t)=F_t(0,t)+\sigma^2t\tag{32.2}$$

- $\sigma$ is the constant instantaneous standard deviation of the short rate.
- The drift does not depend on the level of $r$, so there is **no mean reversion**.
- To a good approximation $\theta(t)\approx F_t(0,t)$: on average, $r$ moves along the slope of the initial forward curve.
- **Figure 32.1** (page 733) shows this. The initial forward curve is drawn against time, and from several points the short rate moves in the direction of the curve's slope. The arrows depend on *when* they start and not on *how high* the rate is. A normally distributed shock is superimposed on this average movement.
- Ho and Lee's original version was a binomial tree of *bond prices*. The market price of risk was a parameter, but it is irrelevant for pricing derivatives.

**Bond prices.**

$$P(t,T)=A(t,T)e^{-r(t)(T-t)}\tag{32.3}$$

$$\ln A(t,T)=\ln\frac{P(0,T)}{P(0,t)}+(T-t)F(0,t)-\tfrac12\sigma^2t(T-t)^2$$

### 2.2 The Hull–White One-Factor Model (1990)

$$\boxed{dr=[\theta(t)-ar]\,dt+\sigma\,dz=a\left[\frac{\theta(t)}a-r\right]dt+\sigma\,dz}\tag{32.4}$$

Three equivalent descriptions:

1. Ho–Lee **with mean reversion** at rate $a$.
2. Vasicek **with a time-dependent reversion level** $\theta(t)/a$.
3. Setting $a=0$ recovers Ho–Lee.

$$\boxed{\theta(t)=F_t(0,t)+aF(0,t)+\frac{\sigma^2}{2a}\left(1-e^{-2at}\right)}\tag{32.5}$$

The last term is usually small. Dropping it, the drift is approximately $F_t(0,t)+a[F(0,t)-r]$: $r$ follows the slope of the forward curve, and when it strays from the curve it is pulled back at rate $a$.

**Figure 32.2** (page 734) is the same picture for Hull–White. Compare it with Figure 32.1:

| | Figure 32.1, Ho–Lee | Figure 32.2, Hull–White |
|---|---|---|
| Rate *on* the forward curve | Follows the slope | Follows the slope |
| Rate *above* the curve | Moves parallel to the curve | Bends down, back toward it |
| Rate *below* the curve | Moves parallel to the curve | Bends up, back toward it |
| Approximate drift | $F_t(0,t)$ | $F_t(0,t)+a[F(0,t)-r]$ |

**Bond prices.**

$$P(t,T)=A(t,T)e^{-B(t,T)r(t)}\tag{32.6}$$

$$B(t,T)=\frac{1-e^{-a(T-t)}}a\tag{32.7}$$

$$\ln A(t,T)=\ln\frac{P(0,T)}{P(0,t)}+B(t,T)F(0,t)-\frac1{4a^3}\sigma^2\left(e^{-aT}-e^{-at}\right)^2\left(e^{2at}-1\right)\tag{32.8}$$

**A form that is easier to remember** *(beyond Hull)*. Let $V(t)=\operatorname{Var}[r(t)]=\sigma^2(1-e^{-2at})/2a$. The last term of (32.8) is exactly $-\frac12V(t)B(t,T)^2$, so

$$\boxed{P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\left\{-B(t,T)\,[r(t)-F(0,t)]-\tfrac12V(t)B(t,T)^2\right\}}$$

Read it as: *forward bond price × effect of the short rate surprise × convexity correction*. Ho–Lee is the case $B=T-t$, $V=\sigma^2t$.

**Worked example.** Flat 5% curve, $\sigma=0.01$. One year from now $r(1)=6\%$. What is the price of a bond maturing in year 5?

| | $B(1,5)$ | $V(1)$ | Exponent | $P(1,5)$ | 4-year zero rate |
|---|---:|---:|---|---:|---:|
| Ho–Lee | 4.0000 | 0.00010000 | $-0.2-0.04000-0.00080$ | **0.7860** | 6.02% |
| Hull–White, $a=0.1$ | 3.2968 | 0.00009063 | $-0.2-0.03297-0.00049$ | **0.7918** | 5.84% |

With mean reversion, a 1% rise in $r$ moves the 4-year rate by only about 0.82%, because the market expects part of the rise to be undone.

### 2.3 Where $\theta(t)$ Comes From *(derivation)*

Write $r(t)=\alpha(t)+x(t)$, with $dx=-ax\,dt+\sigma\,dz$ and $x(0)=0$. Then $x(t)$ is normal with mean 0 and variance $V(t)$, and $\alpha$ is deterministic with $\theta(t)=\alpha'(t)+a\alpha(t)$.

**Step 1.** The integral $\int_0^Tx\,dt=\int_0^T\sigma B(t,T)\,dz(t)$ is normal with mean 0 and variance $\int_0^T\sigma^2B(t,T)^2dt$.

**Step 2.** Match today's bond price:

$$P(0,T)=\hat E\left[e^{-\int_0^Tr\,dt}\right]=\exp\left\{-\int_0^T\alpha\,dt+\tfrac12\int_0^T\sigma^2B(t,T)^2dt\right\}$$

**Step 3.** Take $-\partial\ln/\partial T$ of both sides:

$$\boxed{\alpha(t)=F(0,t)+\frac{\sigma^2}{2a^2}\left(1-e^{-at}\right)^2}$$

This is the result in Hull's footnote 10.

**Step 4.** Substitute into $\theta=\alpha'+a\alpha$. The volatility terms are $\frac{\sigma^2}{a}(1-e^{-at})e^{-at}+\frac{\sigma^2}{2a}(1-e^{-at})^2=\frac{\sigma^2}{2a}(1-e^{-2at})$, which gives (32.5). ∎

**The full derivation** is in Section 9.6. It solves the SDE explicitly, then obtains $\theta$, $A$ and $B$ twice: from the bond pricing PDE and from forward-rate integrals.

**Interpretation.** $\alpha(t)$ is the risk-neutral mean of $r(t)$. It is *above* the forward rate because bond prices are convex in rates. With $\sigma=0.01$ the gap is:

| Horizon | Ho–Lee, $\sigma^2t^2/2$ | Hull–White, $a=0.1$ |
|---:|---:|---:|
| 10 years | 50 bp | 20 bp |
| 30 years | 450 bp | 45 bp |

### 2.4 The Lognormal Models

**Black–Derman–Toy (1990).** Built as a binomial tree. The corresponding continuous process is

$$d\ln r=[\theta(t)-a(t)\ln r]\,dt+\sigma(t)\,dz,\qquad a(t)=-\frac{\sigma'(t)}{\sigma(t)}$$

- **Advantage:** $r$ is always positive.
- **Disadvantage:** no analytic properties.
- **More serious disadvantage:** the way the tree is built ties mean reversion to volatility. Reversion is positive only if $\sigma(t)$ is *decreasing*. With constant $\sigma$, $a=0$ and the model becomes $d\ln r=\theta(t)dt+\sigma\,dz$, a lognormal Ho–Lee.

**Black–Karasinski (1991).** The same equation with $a(t)$ and $\sigma(t)$ chosen **independently**. In practice both are often constant:

$$\boxed{d\ln r=[\theta(t)-a\ln r]\,dt+\sigma\,dz}\tag{32.9}$$

There is still no analytic tractability, so $\theta(t)$ is found while the trinomial tree is being built.

> **Units trap.** In Ho–Lee and Hull–White, $\sigma=0.01$ means **1 percentage point** a year. In BDT and Black–Karasinski, $\sigma=0.20$ means **20% of the rate** a year. At $r=5\%$ these two are about the same size: $0.20\times5\%=1\%$.

### 2.5 The Hull–White Two-Factor Model

Take the two-factor equilibrium model of Chapter 31 and add $\theta(t)$ to the drift of $r$:

$$dr=[\theta(t)+u-ar]\,dt+\sigma_1dz_1,\qquad du=-bu\,dt+\sigma_2dz_2,\qquad dz_1dz_2=\rho\,dt$$

The extra factor $u$ gives a richer pattern of both term structure movements and volatilities (Section 4). Hull refers to Technical Note 14 for its analytic properties. Section 9.9 gives closed-form bond prices, the equivalent G2++ form and the correlation between forward rates.

### 2.6 Comparison

| Model | Distribution of $r$ | Mean reversion | Negative rates | Closed-form bonds and options |
|---|---|---|---|---|
| Ho–Lee | Normal | No | Yes | Yes |
| Hull–White one-factor | Normal | Yes | Yes | Yes |
| Black–Derman–Toy | Lognormal | Only if $\sigma(t)$ falls | No | No |
| Black–Karasinski | Lognormal | Yes, independent of $\sigma$ | No | No |
| Hull–White two-factor | Normal | Yes, two speeds | Yes | Yes |

---

## 3. Section 32.2 — Options on Bonds

### 3.1 Zero-Coupon Bonds

For Vasicek, Ho–Lee and Hull–White, a European call maturing at $T$ on a zero-coupon bond maturing at $s$ is worth

$$\boxed{c=LP(0,s)N(h)-KP(0,T)N(h-\sigma_P)}\tag{32.10}$$

$$p=KP(0,T)N(-h+\sigma_P)-LP(0,s)N(-h),\qquad h=\frac1{\sigma_P}\ln\frac{LP(0,s)}{P(0,T)K}+\frac{\sigma_P}2$$

| Model | $\sigma_P$ |
|---|---|
| Vasicek, Hull–White | $\dfrac\sigma a\left[1-e^{-a(s-T)}\right]\sqrt{\dfrac{1-e^{-2aT}}{2a}}$ |
| Ho–Lee | $\sigma(s-T)\sqrt T$ |

**Decoding $\sigma_P$.** It is $B(T,s)\times\sqrt{V(T)}$: the *sensitivity* of the log bond price to $r$, times the *standard deviation* of $r$ at the option's maturity.

**Why it works.** $r(T)$ is normal and $\ln P(T,s)$ is linear in $r(T)$, so the bond price is lognormal. Equation (32.10) is therefore Black's model (Section 29.1) with forward bond price volatility $\sigma_P/\sqrt T$.

**Caps and floors.** A caplet is a put on a zero-coupon bond and a floorlet is a call (Section 29.2). Caps and floors can therefore be valued analytically too. The caplet for $[t_k,t_{k+1}]$ with cap rate $R_K$ is a put with maturity $t_k$, strike $L$, on a bond with face value $L(1+R_K\delta_k)$.

CIR also has formulas for options on zero-coupon bonds. They use the noncentral chi-square distribution.

### 3.2 Coupon-Bearing Bonds: The Decomposition

This is **Jamshidian's (1989) decomposition**. Hull presents the method without the name and refers to Technical Note 15 for a numerical example.

In a one-factor model *every* zero-coupon bond price falls when $r$ rises. That makes a European option on a coupon bond a portfolio of options on zero-coupon bonds:

1. Find $r^*$, the short rate at which the coupon bond is worth exactly the strike $K$ at time $T$.
2. Price an option on each zero-coupon bond in the coupon bond. Its strike is that bond's value at time $T$ when $r=r^*$.
3. Add up the prices.

**Proof.** Let cash flows $c_i$ arrive at $s_i>T$ and set $K_i=c_iP(T,s_i;r^*)$, so $\sum K_i=K$. Every bond price is decreasing in $r$, so all the differences $c_iP(T,s_i;r)-K_i$ have the **same sign**: positive if $r<r^*$, negative if $r>r^*$. Therefore

$$\max\left[\sum_i c_iP(T,s_i;r)-K,\,0\right]=\sum_i\max\left[c_iP(T,s_i;r)-K_i,\,0\right]\qquad∎$$

In general an option on a portfolio is worth *no more* than the portfolio of options. One-factor monotonicity turns the inequality into an equality.

The argument holds for **any** one-factor Markov model in which bond prices are strictly decreasing in $r$, provided every $c_i>0$. Section 9.7 gives the formal theorem, proves that it fails in two-factor models and measures the error.

**Swaptions.** A European swaption is an option on a coupon bond with strike equal to the principal (Business Snapshot 29.2). The payer swaption is the put, the receiver the call. Full numerical examples are Questions 32.5 and 32.8.

> **Use only the cash flows after $T$.** Coupons paid before the option matures are not part of the bond delivered.

---

## 4. Section 32.3 — Volatility Structures

Figure 32.3 plots the volatility of the 3-month forward rate against maturity.

```
   (a) Ho-Lee              (b) Hull-White 1F        (c) Hull-White 2F
  vol |                   vol |*                   vol |    . * .
      |* * * * * * *          |  *                     |  *       *
      |                       |     *                  |*            *
      |                       |         *              |                *
      |                       |              *         |
      +-------------- mat     +-------------- mat      +-------------- mat
        flat                    declining                humped
```

**The formula behind the picture** *(beyond Hull)*. In Hull–White the instantaneous forward rate for maturity $T$ has standard deviation $\sigma e^{-a(T-t)}$. In the two-factor model there are two components, $\sigma_1e^{-a\tau}$ and $\sigma_2(e^{-b\tau}-e^{-a\tau})/(a-b)$. The second starts at zero, rises and then falls, which is the source of the hump.

Volatility of the 3-month forward rate in bp per year. The one-factor models use $\sigma=0.01$. The two-factor model uses $a=1$, $b=0.1$, $\sigma_1=0.01$, $\sigma_2=0.0165$, $\rho=0.6$:

| Maturity (years) | 0 | 0.5 | 1 | 2 | 3 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ho–Lee | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| Hull–White, $a=0.1$ | 98.8 | 93.9 | 89.4 | 80.9 | 73.2 | 59.9 | 36.3 |
| Two-factor | 100.9 | 114.4 | 126.4 | **133.8** | 128.7 | 109.1 | 66.6 |

The hump matches the empirical evidence and the implied cap volatilities of Section 29.2. A one-factor model with constant $a>0$ and $\sigma$ cannot produce it.

---

## 5. Section 32.4 — Interest Rate Trees

### 5.1 How They Differ from Stock Trees

| | Stock price tree | Interest rate tree |
|---|---|---|
| Variable at each node | Stock price | $\Delta t$-period rate $R$, continuously compounded |
| Discount rate | Same at all nodes, or a function of time | **Different at every node** |
| Usual branching | Binomial | Trinomial |

The third branch gives an extra degree of freedom, which makes it easier to represent mean reversion. A trinomial tree is equivalent to the explicit finite difference method (Section 21.8).

### 5.2 Rollback Illustration (Figure 32.4)

Two 1-year steps. Probabilities are 0.25, 0.50 and 0.25 at every node. The payoff at the end of year 2 is $\max[100(R-0.11),0]$.

```
  t = 0               t = 1               t = 2
                                          E  14%   3
                      B  12%  1.11        F  12%   1
  A  10%  0.35        C  10%  0.23        G  10%   0
                      D   8%  0           H   8%   0
                                          I   6%   0
```

$$B:\ (0.25\times3+0.5\times1+0.25\times0)e^{-0.12}=1.11$$
$$C:\ (0.25\times1+0.5\times0+0.25\times0)e^{-0.10}=0.23$$
$$A:\ (0.25\times1.11+0.5\times0.23+0.25\times0)e^{-0.10}=0.35$$

> **Each node discounts at its own rate.** Node B uses 12%, not the 10% at node A.

### 5.3 Nonstandard Branching (Figure 32.5)

| Type | Moves | Used when |
|---|---|---|
| (a) | Up one / straight along / down one | Normally |
| (b) | Up two / up one / straight along | Rates are **very low**: mean reversion pulls up |
| (c) | Straight along / down one / down two | Rates are **very high**: mean reversion pulls down |

---

## 6. Section 32.5 — A General Tree-Building Procedure

### 6.1 The Two-Stage Idea

| Stage | What is built | What it captures |
|---|---|---|
| **1** | Tree for $R^*$, where $dR^*=-aR^*dt+\sigma\,dz$ and $R^*(0)=0$ | Volatility and mean reversion |
| **2** | Shift all nodes at time $i\Delta t$ by the same $\alpha_i$ | Today's term structure |

This works because $R-R^*=\alpha(t)$ is deterministic. Stage 1 never looks at the yield curve, and Stage 2 never changes a probability.

### 6.2 First Stage

**Spacing.** $\Delta R=\sigma\sqrt{3\Delta t}$, a good choice for minimizing errors.

**When to switch branching.** Set $j_{\max}$ to the smallest integer *greater than* $0.184/(a\Delta t)$, and $j_{\min}=-j_{\max}$. Use branching (c) at $j_{\max}$, (b) at $j_{\min}$ and (a) everywhere else.

**Probabilities.** Match the mean $-aj\Delta R\Delta t$ and variance $\sigma^2\Delta t$ of the change, with probabilities summing to 1. For branching (a):

$$p_u\Delta R-p_d\Delta R=-aj\Delta R\Delta t,\qquad p_u\Delta R^2+p_d\Delta R^2=\sigma^2\Delta t+a^2j^2\Delta R^2\Delta t^2,\qquad p_u+p_m+p_d=1$$

With $\beta=aj\Delta t$ as shorthand:

| | (a) normal | (b) at $j_{\min}$ | (c) at $j_{\max}$ |
|---|---|---|---|
| $p_u$ | $\frac16+\frac12(\beta^2-\beta)$ | $\frac16+\frac12(\beta^2+\beta)$ | $\frac76+\frac12(\beta^2-3\beta)$ |
| $p_m$ | $\frac23-\beta^2$ | $-\frac13-\beta^2-2\beta$ | $-\frac13-\beta^2+2\beta$ |
| $p_d$ | $\frac16+\frac12(\beta^2+\beta)$ | $\frac76+\frac12(\beta^2+3\beta)$ | $\frac16+\frac12(\beta^2-\beta)$ |

**One formula for all three** *(beyond Hull)*. Let $k$ be the level of the *middle* branch and $e=j(1-a\Delta t)-k$, the distance in units of $\Delta R$ from the middle branch to the expected value. Then

$$\boxed{p_u=\tfrac16+\tfrac12(e^2+e),\qquad p_m=\tfrac23-e^2,\qquad p_d=\tfrac16+\tfrac12(e^2-e)}$$

Branching (a) has $k=j$, (b) has $k=j+1$ and (c) has $k=j-1$. This is all the code needs.

**Where 0.184 comes from.** $p_u$ and $p_d$ are always positive, because $e^2\pm e+\frac13$ has a negative discriminant. So the only condition is $p_m>0$, that is, $|e|<\sqrt{2/3}=0.816$.

- Branching (a) has $|e|=a|j|\Delta t$, so it is valid while $a|j|\Delta t<0.816$.
- Branching (c) has $e=1-aj\Delta t$, so it is valid once $aj\Delta t>1-0.816=0.184$.

Any switch point between $0.184/(a\Delta t)$ and $0.816/(a\Delta t)$ works. The earliest gives the smallest tree, and is computationally the most efficient.

**Conclusion.** With $j_{\max}$ chosen this way, $p_u,p_m,p_d>0$ at every normal, top and bottom node. The complete proof, and the extension to variable time steps, are in Section 9.8.

| $a$ | $\Delta t$ | $0.184/(a\Delta t)$ | $j_{\max}$ |
|---:|---:|---:|---:|
| 0.10 | 1 | 1.84 | 2 |
| 0.22 | 0.5 | 1.67 | 2 |
| 0.05 | 1 | 3.68 | 4 |
| 0.10 | 0.25 | 7.36 | 8 |

### 6.3 Figure 32.6: Stage 1 with $\sigma=0.01$, $a=0.1$, $\Delta t=1$

$\Delta R=0.01\sqrt3=0.01732$ and $j_{\max}=2$.

```
 R* (%)     t = 0        t = 1        t = 2       branching from t = 2
 +3.464                               E  (j=+2)   (c): 0, -1, -2
 +1.732                  B            F  (j=+1)   (a): +1, 0, -1
  0.000     A            C            G  (j= 0)   (a)
 -1.732                  D            H  (j=-1)   (a)
 -3.464                               I  (j=-2)   (b): +2, +1, 0
```

| Node | A | B | C | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $R^*$ (%) | 0.000 | 1.732 | 0.000 | −1.732 | 3.464 | 1.732 | 0.000 | −1.732 | −3.464 |
| $p_u$ | 0.1667 | 0.1217 | 0.1667 | 0.2217 | 0.8867 | 0.1217 | 0.1667 | 0.2217 | 0.0867 |
| $p_m$ | 0.6666 | 0.6566 | 0.6666 | 0.6566 | 0.0266 | 0.6566 | 0.6666 | 0.6566 | 0.0266 |
| $p_d$ | 0.1667 | 0.2217 | 0.1667 | 0.1217 | 0.0867 | 0.2217 | 0.1667 | 0.1217 | 0.8867 |

- Probabilities depend only on $j$, so B and F are identical.
- The tree is symmetrical: D is the mirror image of B.
- **Check node B:** $\beta=0.1$, so $p_u=\frac16+\frac12(0.01-0.1)=0.1217$. ✓
- **Check node E:** $\beta=0.2$, so $p_u=\frac76+\frac12(0.04-0.6)=0.8867$. ✓ The rate is so high that the "straight along" branch is the *highest* one available.

### 6.4 Second Stage: Forward Induction (Figure 32.7)

Zero rates (Table 32.1), continuously compounded:

| Maturity (years) | 0.5 | 1.0 | 1.5 | 2.0 | 2.5 | 3.0 |
|---|---:|---:|---:|---:|---:|---:|
| Rate (%) | 3.430 | 3.824 | 4.183 | 4.512 | 4.812 | 5.086 |

**The loop.** Start with $Q_{0,0}=1$. For $m=0,1,2,\dots$:

$$P_{m+1}=\sum_{j=-n_m}^{n_m}Q_{m,j}\exp[-(\alpha_m+j\Delta R)\Delta t]\tag{32.12}$$

$$\boxed{\alpha_m=\frac{\ln\sum_jQ_{m,j}e^{-j\Delta R\Delta t}-\ln P_{m+1}}{\Delta t}}$$

$$\boxed{Q_{m+1,j}=\sum_kQ_{m,k}\,q(k,j)\exp[-(\alpha_m+k\Delta R)\Delta t]}$$

Here $q(k,j)$ is the probability of moving from $(m,k)$ to $(m+1,j)$, and $n_m$ is the number of nodes on each side of the center at time $m\Delta t$.

**Step 1.** $\alpha_0$ is the initial 1-year rate, 3.824%. Then

$$Q_{1,1}=0.1667e^{-0.03824}=0.1604,\qquad Q_{1,0}=0.6417,\qquad Q_{1,-1}=0.1604$$

**Step 2.** The 2-year bond is worth $e^{-0.04512\times2}=0.9137$. The bond condition (32.11) is

$$Q_{1,1}e^{-(\alpha_1+0.01732)}+Q_{1,0}e^{-\alpha_1}+Q_{1,-1}e^{-(\alpha_1-0.01732)}=0.9137$$

$$\alpha_1=\ln\left[\frac{0.1604e^{-0.01732}+0.6417+0.1604e^{0.01732}}{0.9137}\right]=0.05205$$

**Step 3.** Node F can be reached only from B and C:

$$Q_{2,1}=0.6566e^{-0.06937}\times0.1604+0.1667e^{-0.05205}\times0.6417=0.1998$$

Similarly $Q_{2,2}=0.0182$, $Q_{2,0}=0.4736$, $Q_{2,-1}=0.2033$ and $Q_{2,-2}=0.0189$.

**Step 4.** The 3-year bond is worth $e^{-0.05086\times3}$, which gives $\alpha_2=0.06252$.

| Node | A | B | C | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $R$ (%) | 3.824 | 6.937 | 5.205 | 3.473 | 9.716 | 7.984 | 6.252 | 4.520 | 2.788 |

> **Built-in check:** at each date $\sum_jQ_{i,j}=P(0,i\Delta t)$. Here $0.0182+0.1998+0.4736+0.2033+0.0189=0.9137$. ✓

**Why not use the analytic $\alpha(t)$?** The formula in Section 2.3 is exact only as $\Delta t\to0$. Iterating makes the tree match the curve *exactly* for a finite $\Delta t$.

**Variable time steps.** Hull's footnote 8 notes that the step need not be constant. Section 9.8 writes out the full $Q_{i,j}$ algorithm for steps $\Delta t_i$, with $\Delta R_i=\sigma\sqrt{3\Delta t_i}$, and proves that the fit remains exact.

### 6.5 Extension to Other Models

The procedure covers every model of the form

$$df(r)=[\theta(t)-af(r)]\,dt+\sigma\,dz\tag{32.13}$$

where $f$ is monotonic. These models can fit **any** term structure. Set $x=f(R)$ and build the tree for $x^*$ exactly as before. Only the rate at each node changes: with $g=f^{-1}$, it is $g(\alpha_m+j\Delta x)$.

$$P_{m+1}=\sum_jQ_{m,j}\exp[-g(\alpha_m+j\Delta x)\Delta t]\tag{32.14}$$

| $f(r)$ | Model | Solving for $\alpha_m$ |
|---|---|---|
| $r$ | Hull–White | Closed form |
| $\ln r$ | Black–Karasinski | Newton–Raphson or another root finder |

The starting value is $\alpha_0=f(R_0)$.

> **Not every no-arbitrage model can fit every curve.** Extended CIR, $dr=[\theta(t)-ar]dt+\sigma\sqrt r\,dz$, fails when the forward curve falls sharply. The process is not well defined when $\theta(t)$ is negative.

**Figure 32.8: Black–Karasinski** with $a=0.22$, $\sigma=0.25$, $\Delta t=0.5$ and the rates in Table 32.1. Here $\Delta x=0.25\sqrt{1.5}=0.3062$ and $j_{\max}=2$.

| Node | A | B | C | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $x$ | −3.373 | −2.875 | −3.181 | −3.487 | −2.430 | −2.736 | −3.042 | −3.349 | −3.655 |
| $R$ (%) | 3.430 | 5.642 | 4.154 | 3.058 | 8.803 | 6.481 | 4.772 | 3.513 | 2.587 |
| $p_u$ | 0.1667 | 0.1177 | 0.1667 | 0.2277 | 0.8609 | 0.1177 | 0.1667 | 0.2277 | 0.0809 |
| $p_m$ | 0.6666 | 0.6546 | 0.6666 | 0.6546 | 0.0582 | 0.6546 | 0.6666 | 0.6546 | 0.0582 |
| $p_d$ | 0.1667 | 0.2277 | 0.1667 | 0.1177 | 0.0809 | 0.2277 | 0.1667 | 0.1177 | 0.8609 |

Nodes are equally spaced in $\ln R$, not in $R$. Moving up one node multiplies the rate by $e^{0.3062}=1.358$.

### 6.6 Negative Rates and Multiple Curves

**Negative rates.** Hull–White allows them, which used to be regarded as its main disadvantage. Attitudes have shifted since negative rates appeared in some markets. Options:

- Use Ho–Lee or Hull–White, which are similar in spirit to the Bachelier model of Section 29.2. The small difference is that these models make the *continuously compounded* rate normal, whereas Bachelier uses the rate's own compounding frequency.
- Use a **shifted Black–Karasinski** model, $d\ln(r+s)=[\theta(t)-a\ln(r+s)]dt+\sigma\,dz$. The rate can fall almost to $-s$. (Hull writes the shift as $\alpha$; $s$ is used here to avoid a clash with $\alpha_i$.)

**How likely are negative rates in Hull–White?** *(beyond Hull)* The risk-neutral probability is $P[r(t)<0]=N(-\alpha(t)/\sqrt{V(t)})$. With $a=0.1$, $\sigma=0.01$ and a flat curve:

| Curve level | 1 year | 5 years | 10 years |
|---:|---:|---:|---:|
| 5% | 0.0% | 0.2% | 0.6% |
| 3% | 0.1% | 4.2% | 6.2% |
| 1% | 14.6% | 27.2% | 28.2% |

Section 9.10 explains why this feature made Hull–White indispensable in EUR, CHF and JPY, why Black–Karasinski has *no solution* when forward rates are negative, and what goes wrong with the shift $s$.

**Multiple yield curves.** Discounting uses the OIS curve, but payoffs may depend on another curve, such as the Treasury curve.

- *Simple:* model the OIS short rate and set future spreads equal to the spreads between today's *forward* rates.
- *More sophisticated:* a three-dimensional tree in which two short rates are modeled.

### 6.7 Combining Analytic Results with Trees

The tree gives $R$, the $\Delta t$-period rate, not $r$. Equation (32.6) needs $r$, so it cannot be used directly with the tree rate. Instead use:

$$\boxed{P(t,T)=\hat A(t,T)e^{-\hat B(t,T)R}}\tag{32.15}$$

$$\ln\hat A(t,T)=\ln\frac{P(0,T)}{P(0,t)}-\frac{B(t,T)}{B(t,t+\Delta t)}\ln\frac{P(0,t+\Delta t)}{P(0,t)}-\frac{\sigma^2}{4a}\left(1-e^{-2at}\right)B(t,T)\left[B(t,T)-B(t,t+\Delta t)\right]\tag{32.16}$$

$$\hat B(t,T)=\frac{B(t,T)}{B(t,t+\Delta t)}\Delta t\tag{32.17}$$

The proof is Question 32.14. For Ho–Lee, $\hat B=T-t$ and $\frac{\sigma^2}{4a}(1-e^{-2at})\to\frac12\sigma^2t$. A pleasant feature of (32.16) is that $F(0,t)$ has disappeared, so no curve differentiation is needed.

**The big practical gain:** to value a 3-year option on a 9-year bond, the tree only has to cover 3 years.

**Example 32.1.** A 3-year European put with strike 63 on a zero-coupon bond paying 100 in 9 years, $a=0.1$, $\sigma=0.01$, zero curve from Table 32.2. The analytic price is **1.8093**.

Table 32.2 (continuously compounded, actual/365, linear interpolation between maturities):

| Days | 3 | 31 | 62 | 94 | 185 | 367 | 731 | 1,096 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rate (%) | 5.01772 | 4.98284 | 4.97234 | 4.96157 | 4.99058 | 5.09389 | 5.79733 | 6.30595 |

| Days | 1,461 | 1,826 | 2,194 | 2,558 | 2,922 | 3,287 | 3,653 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rate (%) | 6.73464 | 6.94816 | 7.08807 | 7.27527 | 7.30852 | 7.39790 | 7.49015 |

Results from the tree (Table 32.3):

| Steps | Hull's Table 32.3 | This guide's tree | Same tree, using $R$ as if it were $r$ in (32.6) |
|---:|---:|---:|---:|
| 10 | 1.8468 | 1.8658 | 1.6858 |
| 30 | 1.8172 | 1.8234 | 1.5753 |
| 50 | 1.8057 | 1.8093 | 1.5571 |
| 100 | 1.8128 | 1.8144 | 1.5511 |
| 200 | 1.8090 | 1.8097 | 1.5664 |
| 500 | 1.8091 | 1.8093 | 1.6443 |

- The third column implements the equations in the text exactly. It differs a little from the printed DerivaGem values when steps are few, and both converge to 1.8093. Replacing the first-order moments $-a\Delta t$ and $\sigma^2\Delta t$ with the exact one-step moments moves the 10-step value to 1.8491, so implementation details of this kind matter at that level.
- The last column shows the cost of confusing $R$ with $r$: errors of 7–14%, and still 9% at 500 steps. The effect is large here because the forward curve jumps at the 3-year point of the interpolated zero curve, so the average rate over $\Delta t$ and the instantaneous rate differ.
- This is a demanding test because the zero curve's gradient changes sharply just after the option expires.

### 6.8 Tree for American Bond Options (Figure 32.9)

A 1.5-year **American call** on a 10-year bond with a 5% semiannual coupon, principal 100, yield curve flat at 5%, *quoted* strike 105. The model is Black–Karasinski with $a=5\%$, $\sigma=20\%$ and four steps of 0.375 years.

**Handling accrued interest:**

$$\text{Payoff}=\text{cash bond price}-(\text{quoted strike}+\text{accrued})=\text{quoted bond price}-\text{quoted strike}$$

| Node time | 0 | 0.375 | 0.75 | 1.125 | 1.5 |
|---|---:|---:|---:|---:|---:|
| Accrued interest | 0 | 1.875 | 1.25 | 0.625 | 0 |

**Check two nodes from the figure:**

- *Exercise, time 0.75, bottom node:* cash price 112.3922. Exercising pays $112.3922-105-1.25=6.1422$. ✓ (shaded in the figure)
- *Hold, time 1.125, node with rate 3.9625%:* exercising pays $106.3087-105.625=0.6837$. Continuing is worth $(0.176217\times0+0.666315\times0.605443+0.157467\times5.662307)e^{-0.039625\times0.375}=1.2759$. ✓ Hold.

The tree gives **0.672**. With 100 steps DerivaGem gives **0.703**. (This guide's independent implementation gives 0.699 with 99 steps.)

For a lognormal model the 10-year bond has no analytic price, so it is found by rolling back through a much larger tree. The option tree alone cannot provide it.

---

## 7. Section 32.6 — Calibration

### 7.1 The Procedure

$a$ and $\sigma$ are not observed. They are implied from actively traded options, the **calibrating instruments**:

$$\min\sum_{i=1}^n(U_i-V_i)^2$$

where $U_i$ is the market price and $V_i$ the model price of instrument $i$. The usual algorithm is **Levenberg–Marquardt**.

> **Two rules.** (1) The number of volatility parameters should not exceed the number of calibrating instruments. (2) The instruments should be as similar as possible to the product being valued.

**Example.** For a 10-year Bermudan swaption exercisable between years 5 and 9, use the $5\times5$, $6\times4$, $7\times3$, $8\times2$ and $9\times1$ European swaptions. ($n\times m$ is an $n$-year option on an $m$-year swap.) These are exactly the Europeans embedded in the Bermudan.

### 7.2 Time-Dependent Parameters

With $a$ constant and $\sigma(t)$ a step function changing at $t_1,\dots,t_n$, there are $n+2$ parameters: $a,\sigma_0,\dots,\sigma_n$. A **penalty function** keeps $\sigma(t)$ well behaved:

$$\sum_{i=1}^n(U_i-V_i)^2+\sum_{i=1}^nw_{1,i}(\sigma_i-\sigma_{i-1})^2+\sum_{i=1}^{n-1}w_{2,i}(\sigma_{i-1}+\sigma_{i+1}-2\sigma_i)^2$$

The second term penalizes large *changes* and the third penalizes high *curvature*. The weights are found by experimentation.

| | Constant $a$, $\sigma$ | Time-dependent |
|---|---|---|
| Fit to traded options | Approximate | Close or exact |
| Volatility structure | Stationary | **Nonstationary**: the future structure may look nothing like today's |

### 7.3 The Global-Best-Fit Alternative

1. Fit constant $a$ and $\sigma$ to *all* available instruments.
2. Hold $a$ at its best-fit value.
3. Use $\sigma$ as traders use volatility in Black–Scholes–Merton. There is a one-to-one relationship between option price and $\sigma$, so each price has an **implied $\sigma$**. Use these to judge the right $\sigma$ for the product in hand.

> An implied $\sigma$ in a term structure model is **not** a Black implied volatility. To go from one to the other: Black volatility → price via Black's model → solve for the model's $\sigma$.

### 7.4 Worked Calibration *(beyond Hull; hypothetical quotes)*

Curve flat at 4%. Annual-pay, at-the-money swaptions on swaps ending in year 10. The quotes are normal volatilities. Levenberg–Marquardt with constant parameters gives $a=0.200$, $\sigma=0.0183$:

| Swaption | $5\times5$ | $6\times4$ | $7\times3$ | $8\times2$ | $9\times1$ |
|---|---:|---:|---:|---:|---:|
| Quoted volatility (bp) | 80.0 | 82.0 | 84.0 | 86.0 | 88.0 |
| Market price (bp of principal) | 259.5 | 228.4 | 185.7 | 132.8 | 70.6 |
| Fitted volatility (bp) | 80.4 | 81.5 | 83.4 | 86.2 | 89.8 |

Two parameters cannot fit five quotes exactly, but the errors are under 2 bp of volatility.

**The lesson that matters.** Now fix $a$ and let $\sigma(t)$ be a step function that reprices **all five Europeans exactly**. Then value the Bermudan payer swaption:

| Fixed $a$ | 0 | 0.03 | 0.05 | 0.10 |
|---|---:|---:|---:|---:|
| Bermudan value (bp) | 297.9 | 302.9 | 306.3 | 314.8 |

Every column agrees with every calibrating price, yet the Bermudans differ by 17 bp. The European swaptions pin down the *distribution* of rates at each exercise date. Mean reversion controls the *correlation between* exercise dates. Higher $a$ with the same European prices means less correlation, so being able to choose the date is worth more.

---

## 8. Section 32.7 — Hedging Using a One-Factor Model

Deltas, gammas and vegas are found by making small changes to the zero curve or the volatility environment and revaluing (Section 29.4).

> **Price with one factor if you like, but never hedge with one factor.** Deltas should allow for many different movements in the yield curve, not just those that are possible in the model.

**Outside-model hedging** means hedging against changes that cannot happen in the model. It is standard practice. The familiar example: Black–Scholes–Merton assumes constant volatility, yet traders calculate vega and hedge it.

**Illustration** *(beyond Hull)*. Long an at-the-money $5\times5$ payer swaption on \$100 million (flat 4% curve, $a=0.05$, $\sigma=0.01$, value \$2.66 million). Hedge the *model's* delta by buying one zero-coupon bond. The table shows profit in dollars when rates move by up to 1 bp:

| Curve move | Unhedged | + \$65.4m of 2-year zeros | + \$21.8m of 10-year zeros |
|---|---:|---:|---:|
| Model's own factor | 11,486 | **0** | **0** |
| Parallel +1 bp | 16,981 | 4,911 | 2,387 |
| 0 to 5 years flat, rising to +1 bp at 10 years | 36,107 | 36,107 | 21,513 |
| +1 bp to 5 years, falling to 0 at 10 years | −18,962 | −31,032 | −18,962 |

Both hedges are "perfect" according to the model. Against the first steepening move the 2-year hedge does nothing at all. A real hedge needs instruments near both 5 and 10 years.

---

## 9. Advanced Extensions

*(All of this section is beyond Hull.)*

| Section | Topic |
|---|---|
| 9.1–9.5 | HJM link, LGM engine, smile, lognormal explosion, model selection |
| 9.6 | Complete derivation of $\theta(t)$, $A(t,T)$ and $B(t,T)$ |
| 9.7 | Jamshidian's theorem, and its failure in two factors |
| 9.8 | Forward induction with variable time steps; positivity proof |
| 9.9 | Two-factor Hull–White as G2++; imperfect correlation |
| 9.10 | Negative rates: Hull–White against Black–Karasinski |

### 9.1 Hull–White Is an HJM Model

From (31.11), bond prices in the model have volatility $\sigma B(t,T)$. Differentiating with respect to $T$, the instantaneous forward rate has standard deviation $\sigma e^{-a(T-t)}$. That single function, plus today's curve, defines the model completely. Chapter 33 shows that no-arbitrage then forces the drift of each forward rate to be

$$\sigma e^{-a(T-t)}\int_t^T\sigma e^{-a(u-t)}du=\sigma^2e^{-a(T-t)}B(t,T)$$

Hull–White is therefore the HJM model with exponentially decaying volatility. Exponential decay is what makes $r$ Markov, and so what lets the tree recombine.

### 9.2 A Faster Engine: One Martingale Drives Everything

Pick a final date $T^*$ and use $P(t,T^*)$ as numeraire. In Hull–White with time-dependent $\sigma(t)$:

$$\boxed{\frac{P(t,T)}{P(t,T^*)}=\frac{P(0,T)}{P(0,T^*)}\exp\left[H(T)M_t-\tfrac12H(T)^2\zeta(t)\right]}$$

$$H(T)=\frac{e^{-aT}-e^{-aT^*}}a,\qquad\zeta(t)=\int_0^t\sigma(u)^2e^{2au}du,\qquad M_t\sim N(0,\zeta(t))$$

**Why.** The volatility of the ratio is $\sigma(t)[B(t,T^*)-B(t,T)]=\sigma(t)e^{at}H(T)$, and the ratio is a martingale.

This is often called the **LGM** (linear Gauss–Markov) form. Each European swaption depends on $\sigma(\cdot)$ through a single number, $\zeta$ at its expiry. Calibration therefore becomes a sequence of one-dimensional root searches. That is how the Bermudan table in Section 7.4 was produced.

**Cross-check** ($a=0.05$, $\sigma=0.01$, Bermudan payer, exercise in years 5–9):

| Method | Value (bp) |
|---|---:|
| Trinomial tree, $\Delta t=0.25$ | 308.3 |
| Trinomial tree, $\Delta t=0.05$ | 304.9 |
| Trinomial tree, $\Delta t=0.025$ | 304.5 |
| LGM numerical integration | 304.2 |
| Best single European ($5\times5$) | 266.0 |

The right to choose among exercise dates is worth about 38 bp.

### 9.3 What Smile Does Hull–White Imply?

A 5-year caplet on a 3-month rate, flat 5% curve, $a=0.1$, $\sigma=0.01$. Convert model prices to implied volatilities:

| Strike | 2% | 3% | 4% | 5.03% (ATM) | 6% | 7% | 8% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Black volatility | 24.4% | 20.4% | 17.8% | 15.9% | 14.5% | 13.4% | 12.5% |
| Normal volatility (bp) | 79.2 | 79.3 | 79.4 | 79.5 | 79.6 | 79.7 | 79.8 |

In normal terms the smile is almost flat. In Black terms it is a steep downward skew. Black–Karasinski leans the other way, toward a flat Black volatility. Neither model has a parameter that controls the smile, so *choosing the model is choosing the skew*. If the calibrating options have the same strikes as the product, this matters less.

### 9.4 A Hidden Problem with Lognormal Short Rates

If the instantaneous rate is lognormal, the expected value of the money market account over any finite period is **infinite**: the exponential of a lognormal variable has no finite mean. Expected rollover values, and hence futures prices of the Eurodollar type, blow up in the continuous-time model. Trees hide this because they have a finite top node. Bond prices, $\hat E[e^{-\int r\,dt}]$, remain finite.

### 9.5 Model Selection

| Situation | Reasonable choice | Reason |
|---|---|---|
| European caps, swaptions, bond options | Standard market models (Chapter 29) | No need for a full curve model |
| American bond options, Bermudan swaptions | Hull–White one-factor | Fast; needs early exercise but few correlations |
| Rates near or below zero | Hull–White or shifted Black–Karasinski | Lognormal models break down; the shift needs care (Section 9.10) |
| Payoff on the *spread* between two rates | Two or more factors | One factor makes all rates locally perfectly correlated (Section 9.9) |
| Path-dependent products on many forward rates | HJM or BGM models (Chapter 33) | Recombining trees do not suit them |

### 9.6 Complete Derivation of $\theta(t)$, $B(t,T)$ and $A(t,T)$, Two Ways

Section 2.3 gave the short version. This is the full one. Notation: $B(u,T)=(1-e^{-a(T-u)})/a$, so $B(T,T)=0$, $\;\partial_uB=aB-1$ and $\partial_TB=e^{-a(T-u)}=1-aB$.

#### Step 0. Solve the SDE

Multiply $dr=[\theta(t)-ar]dt+\sigma\,dz$ by the integrating factor $e^{at}$. The $-ar$ term cancels:

$$d\left(e^{at}r\right)=e^{at}\theta(t)\,dt+\sigma e^{at}dz(t)$$

Integrate from 0 to $t$ and multiply by $e^{-at}$:

$$\boxed{r(t)=e^{-at}r(0)+\int_0^te^{-a(t-s)}\theta(s)\,ds+\sigma\int_0^te^{-a(t-s)}\,dz_s}$$

The first two terms are the mean, $\alpha(t)$. The last is $x(t)$, normal with variance $V(t)=\sigma^2(1-e^{-2at})/2a$. Differentiating the mean gives $\alpha'=\theta-a\alpha$, so $\theta=\alpha'+a\alpha$.

#### Route (a). The bond pricing PDE

$$\frac{\partial P}{\partial t}+[\theta(t)-ar]\frac{\partial P}{\partial r}+\tfrac12\sigma^2\frac{\partial^2P}{\partial r^2}-rP=0,\qquad P(T,T)=1$$

**a1. Separate.** Substitute $P=A(t,T)e^{-B(t,T)r}$ and divide by $P$:

$$\underbrace{\left[\frac{A_t}A-\theta(t)B+\tfrac12\sigma^2B^2\right]}_{\text{no }r}-r\underbrace{\left[B_t-aB+1\right]}_{\text{coefficient of }r}=0$$

This must hold for every $r$, so both brackets are zero.

**a2. Solve for $B$.** $B_t=aB-1$ with $B(T,T)=0$ gives $B(t,T)=(1-e^{-a(T-t)})/a$, which is (32.7). It does not depend on $\theta$ or $\sigma$.

**a3. Integrate for $A$.** With $A(T,T)=1$,

$$\ln A(t,T)=-\int_t^T\theta(u)B(u,T)\,du+\tfrac12\sigma^2\int_t^TB(u,T)^2du\tag{A}$$

**a4. Find $\theta$ from today's curve.** Put $t=0$ in $\ln P=\ln A-Br$ and apply $-\partial/\partial T$:

$$F(0,T)=\underbrace{e^{-aT}r(0)+\int_0^T\theta(u)e^{-a(T-u)}du}_{\alpha(T)}-\underbrace{\sigma^2\int_0^TB(u,T)e^{-a(T-u)}du}_{\frac12\sigma^2B(0,T)^2}$$

The last integral uses $\frac{d}{d\tau}\frac12B^2=Be^{-a\tau}$. Hence $\alpha(T)=F(0,T)+\frac12\sigma^2B(0,T)^2$. Then

$$\theta=\alpha'+a\alpha=F_t(0,t)+aF(0,t)+\sigma^2B(0,t)\left[e^{-at}+\tfrac12\left(1-e^{-at}\right)\right]=F_t(0,t)+aF(0,t)+\frac{\sigma^2}{2a}\left(1-e^{-2at}\right)$$

This is (32.5).

**a5. Eliminate $\theta$ from (A).** Replace $\theta$ by $\alpha'+a\alpha$ and integrate $\alpha'B$ by parts, using $B_u=aB-1$:

$$\int_t^T\theta B\,du=-\alpha(t)B(t,T)+\int_t^T\alpha(u)\,du$$

Also $\int_t^T\alpha\,du=-\ln\frac{P(0,T)}{P(0,t)}+\frac12\sigma^2\int_t^TB(0,u)^2du$. So

$$\ln A=\ln\frac{P(0,T)}{P(0,t)}+B(t,T)F(0,t)+\tfrac12\sigma^2\underbrace{\left\{B(0,t)^2B(t,T)+\int_t^TB(u,T)^2du-\int_t^TB(0,u)^2du\right\}}_{D}$$

**a6. Simplify $D$.** Write $q=e^{-at}$, $b_0=B(0,t)=(1-q)/a$, $\tau=T-t$, $B=B(t,T)$, and let $b(s)=(1-e^{-as})/a$. Three facts:

- $B(0,t+s)=b_0+q\,b(s)$
- $\int_0^\tau b\,ds=(\tau-B)/a$
- $\int_0^\tau b^2ds=(\tau-B)/a^2-B^2/2a$

Therefore

$$D=(\tau-B)\underbrace{\left[-b_0^2-\frac{2qb_0}a+\frac{1-q^2}{a^2}\right]}_{=\,0}-\frac{1-q^2}{2a}B^2=-\frac{1-e^{-2at}}{2a}B(t,T)^2$$

The bracket vanishes because $-(1-q)^2-2q(1-q)+(1-q^2)=0$. All terms linear in $\tau$ cancel, which leaves

$$\boxed{P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\left(B(t,T)F(0,t)-\frac{\sigma^2}{4a}\left(1-e^{-2at}\right)B(t,T)^2-B(t,T)r(t)\right)}\qquad∎$$

To recover Hull's (32.8), use $(e^{-aT}-e^{-at})^2(e^{2at}-1)=a^2B^2(1-e^{-2at})$.

#### Route (b). Expectations and forward-rate integrals

**b1. Expectation.** From Step 0 applied on $[t,T]$, $\int_t^Tr\,du$ is normal given $r(t)$, with

$$\text{mean }\int_t^T\alpha\,du+B(t,T)[r(t)-\alpha(t)],\qquad\text{variance }\sigma^2\int_t^TB(u,T)^2du$$

The variance comes from swapping the order of integration: $\int_t^T\int_t^ue^{-a(u-s)}dz_s\,du=\int_t^TB(s,T)\,dz_s$. Then $P(t,T)=\hat E[e^{-\int r}]=\exp(-\text{mean}+\frac12\text{variance})$. At $t=0$ this gives $\alpha$ and $\theta$ as in Section 2.3. For general $t$ it is the expression in a5, so the same algebra finishes the proof.

**b2. Forward rates (a shorter path to the same formula).** By Section 9.1 the forward rate for maturity $u$ satisfies $df(t,u)=\sigma^2e^{-a(u-t)}B(t,u)dt+\sigma e^{-a(u-t)}dz$. Integrate from 0 to $t$:

$$f(t,u)=F(0,u)+\tfrac12\sigma^2\left[B(0,u)^2-B(t,u)^2\right]+e^{-a(u-t)}x(t)$$

Set $u=t$: $\;r(t)=F(0,t)+\frac12\sigma^2B(0,t)^2+x(t)$. Eliminate $x(t)$, using $e^{-a(u-t)}=1-aB(t,u)$ and $B(0,u)=b_0+qB(t,u)$:

$$\boxed{f(t,u)=F(0,u)+e^{-a(u-t)}\left[r(t)-F(0,t)+V(t)B(t,u)\right]}$$

Now $P(t,T)=\exp[-\int_t^Tf(t,u)du]$. The three integrals are:

| Term | Integral from $t$ to $T$ | Role in $P(t,T)$ |
|---|---|---|
| $F(0,u)$ | $-\ln[P(0,T)/P(0,t)]$ | Forward bond price |
| $e^{-a(u-t)}[r-F(0,t)]$ | $B(t,T)[r-F(0,t)]$ | Effect of the rate surprise |
| $V(t)\,e^{-a(u-t)}B(t,u)$ | $\frac12V(t)B(t,T)^2$ | Convexity correction |

Since $\frac12V(t)=\frac{\sigma^2}{4a}(1-e^{-2at})$, this is the boxed bond price again. ∎

**Why $\theta$ disappears from the final formula.** $\theta$ affects $P(t,T)$ only through quantities that today's curve already fixes. That is the point of a no-arbitrage model: nobody needs to compute $\theta(t)$, or differentiate the curve twice, to price a bond.

### 9.7 Jamshidian's Theorem: Proof, and Where It Breaks

The decomposition in Section 3.2 is due to **Jamshidian (1989)**, "An Exact Bond Option Formula," *Journal of Finance*, 44: 205–209. Here strikes are per \$1 of face value, so $c_kK_k$ is the $K_i$ of Section 3.2.

#### The theorem

**Assumptions.** (i) One-factor Markov model: every $P(T,T_k)$ is a function $P_k(r)$ of the single number $r=r(T)$. (ii) Each $P_k$ is continuous and strictly decreasing in $r$. (iii) Every $c_k>0$. (iv) $K$ lies in the range of $\Pi(r)=\sum_kc_kP_k(r)$.

**Claim.** There is a unique $r^*$ with $\Pi(r^*)=K$, and with $K_k=P_k(r^*)$,

$$\boxed{\max\left(\sum_kc_kP(T,T_k)-K,\,0\right)=\sum_kc_k\max\left(P(T,T_k)-K_k,\,0\right)\quad\text{in every state}}$$

**Proof.** $\Pi$ is a positive combination of continuous, strictly decreasing functions, so it is one too. By (iv) and the intermediate value theorem $r^*$ exists, and strict monotonicity makes it unique. By construction $\sum_kc_kK_k=K$, so $\Pi(r)-K=\sum_kc_k[P_k(r)-K_k]$.

- If $r<r^*$, every bracket is positive. Both sides equal $\Pi(r)-K$.
- If $r\ge r^*$, every bracket is zero or negative. Both sides equal zero.

The payoffs agree state by state, so the prices agree under any pricing measure. ∎

**What the proof does and does not use.** It never uses normality. It covers Vasicek, CIR, Ho–Lee, Hull–White and Black–Karasinski; the last simply lacks closed-form component prices. It does need all three of the other conditions:

| If this fails | What goes wrong |
|---|---|
| One factor | No single $r^*$ (see below) |
| Monotonicity | $\Pi(r)=K$ can have several roots |
| $c_k>0$ | Long one bond and short another is not monotonic, *even in a one-factor model* |

If $K$ is outside the range of $\Pi$, the option is always or never exercised and is trivial to price.

#### Why two factors break it

In the two-factor model of Section 9.9, with $a\ne b$,

$$P(T,T_k)=g_k\exp\left[-B_a(T,T_k)\,x(T)-B_b(T,T_k)\,y(T)\right]$$

Every bond still falls when $x$ rises and when $y$ rises. The trouble is what happens when $x$ rises and $y$ falls. The ratio $B_a/B_b$ changes with maturity, so short bonds respond relatively more to the fast factor and long bonds to the slow one. They can move in opposite directions: the prices are **not co-monotonic** on the $(x(T),y(T))$ plane.

**Proposition.** Suppose at least two different maturities have $c_k>0$, and $T>0$. For *any* strikes with $\sum c_kK_k=K$:

$$\max\left(\sum_kc_kP_k-K,0\right)\le\sum_kc_k\max(P_k-K_k,0)\ \text{ always, with strict inequality on a set of positive probability.}$$

**Proof.**

1. *Weak inequality.* $\max(\cdot,0)$ is subadditive: $\max(\sum u_k,0)\le\sum\max(u_k,0)$. Take $u_k=c_k(P_k-K_k)$.
2. *When it is strict.* Exactly when some $u_k$ are positive and others negative.
3. *The critical set is a curve.* $\Gamma=\{(x,y):\sum c_kP_k=K\}$ is a continuous curve, since for each $x$ there is exactly one $y$.
4. *Two bonds cannot both stay at their strikes along $\Gamma$.* $\{P_1=K_1\}$ and $\{P_2=K_2\}$ are straight lines with slopes $-B_a/B_b$ evaluated at two maturities. The slopes differ, so the lines meet in at most one point.
5. *So signs must differ on $\Gamma$.* Away from that point some $u_k\ne0$, yet $\sum u_k=0$ on $\Gamma$. Hence at least one is positive and one negative.
6. *Positive probability.* The $u_k$ are continuous, so the mixed signs persist in an open neighborhood. $(x(T),y(T))$ has a strictly positive density on the whole plane, so that neighborhood has positive probability.

Taking expectations, the portfolio of options is worth **strictly more** than the option on the portfolio. ∎

> **Read "strict" correctly.** The inequality is strict in *price*, and in *some* states. Where all the bonds finish on the same side of their strikes, the two payoffs are still equal.

Step 6 holds even when $\rho=\pm1$. With $a\ne b$ the two factors weight past shocks differently, so $x(T)$ and $y(T)$ are not perfectly correlated.

#### Numerical example

G2++ with $a=0.5$, $b=0.05$, $\sigma_x=\sigma_y=0.012$, $\rho=-0.7$ and a flat 5% curve. The option matures in 1 year.

**One state.** The bond pays 0.8 at 1.5 years and 0.2 at 11 years, and $K$ is its forward price. The strikes on the two pieces are chosen as explained below. Let $x(1)$ and $y(1)$ be measured from their forward-measure means. Take $x=+1.50\%$ and $y=-0.68\%$, a flattening twist on the critical curve:

| | 1.5-year piece | 11-year piece | Total |
|---|---:|---:|---:|
| Value minus strike (bp) | −26.4 | +26.4 | 0 |
| Option payoff (bp) | 0 | 26.4 | **26.4** |

The option on the bond pays nothing. The "decomposed" portfolio pays 26.4 bp.

**Prices.** The exact price conditions on $x$. Given $x$, the bond is monotonic in $y$ alone, so Jamshidian's theorem applies *inside* a one-dimensional integral. Strikes are at the money forward and values are in bp of face value:

| Option maturity and bond | Exact two-factor price | Sum of zero-bond options | Overpricing |
|---|---:|---:|---:|
| 5 years; 5-year 5% annual coupon (the shape of a $5\times5$ receiver swaption) | 263.34 | 263.47 | 0.05% |
| 1 year; 10-year 5% annual coupon | 244.45 | 245.15 | 0.29% |
| 1 year; 30-year 5% annual coupon | 382.45 | 383.79 | 0.35% |
| 1 year; 0.8 at 1.5 years and 0.2 at 11 years | 47.31 | 49.21 | **4.01%** |

**Which strikes?** In two factors there is no natural choice. The table uses the set that makes the sum *as small as possible*, putting each piece at the same quantile of its own distribution. Any other set does worse. This gives the gap an exact meaning: the smallest sum is the price in a world where every zero-coupon bond keeps its own volatility but all are perfectly co-monotonic. **The gap is the value of imperfect correlation.**

**Practical lesson.** For ordinary coupon bonds the principal dominates and the error is tiny. It grows when value is spread over distant maturities. For products that depend on the *difference* between rates it is not a small correction at all (Section 9.9).

### 9.8 Forward Induction: Exact Algorithm, Variable Time Steps and Positivity

Hull assumes a constant $\Delta t$; his footnote 8 refers to Technical Note 16 for the general case. Real trees need dates that land exactly on coupon, exercise and expiry dates. Let the dates be $0=t_0<t_1<\dots<t_n$ with $\Delta t_i=t_{i+1}-t_i$.

#### Stage 1 on a general grid

**Spacing.** The step $\Delta t_i$ leads to the column at $t_{i+1}$, whose nodes are spaced

$$\boxed{\Delta R_i=\sigma\sqrt{3\Delta t_i}}$$

Node $(i,j)$ is therefore at $R^*_{i,j}=j\,\Delta R_{i-1}$, with the single node $R^*_{0,0}=0$. The spacing now differs from column to column.

**Branching.** The expected value from node $(i,j)$ is $R^*_{i,j}(1-a\Delta t_i)$. Aim the middle branch at the nearest node of the next column:

$$k(i,j)=\operatorname{round}\left[\frac{R^*_{i,j}(1-a\Delta t_i)}{\Delta R_i}\right],\qquad e=\frac{R^*_{i,j}(1-a\Delta t_i)}{\Delta R_i}-k(i,j)\in\left[-\tfrac12,\tfrac12\right]$$

The branches go to $k+1$, $k$ and $k-1$ with the probabilities of Section 6.2.

> **Do not carry $j_{\max}$ over to a non-uniform grid.** $0.184/(a\Delta t)$ assumes that spacing and time step are the same in adjacent columns. The nearest-node rule replaces it, and limits the width of the tree by itself.

#### Stage 2 on a general grid

Start with $Q_{0,0}=1$. For $i=0,1,\dots,n-1$:

**Step 1. Fit the shift**, so that the bond maturing at $t_{i+1}$ is priced correctly:

$$\boxed{\alpha_i=\frac1{\Delta t_i}\left[\ln\sum_jQ_{i,j}e^{-R^*_{i,j}\Delta t_i}-\ln P(0,t_{i+1})\right]}$$

**Step 2. Set the rates:** $R_{i,j}=\alpha_i+R^*_{i,j}$. This is the $\Delta t_i$-period rate.

**Step 3. Push the state prices forward:**

$$\boxed{Q_{i+1,l}=\sum_jQ_{i,j}\,q_i(j,l)\,e^{-R_{i,j}\Delta t_i}},\qquad q_i(j,l)=\begin{cases}p_u(i,j)&l=k(i,j)+1\\p_m(i,j)&l=k(i,j)\\p_d(i,j)&l=k(i,j)-1\\0&\text{otherwise}\end{cases}$$

With constant $\Delta t$ and normal branching, an interior node receives exactly three contributions:

$$Q_{i+1,j}=Q_{i,j-1}\,p_u(j-1)\,e^{-R_{i,j-1}\Delta t}+Q_{i,j}\,p_m(j)\,e^{-R_{i,j}\Delta t}+Q_{i,j+1}\,p_d(j+1)\,e^{-R_{i,j+1}\Delta t}$$

Near the edges, nodes at $\pm j_{\max}$ also feed nodes two levels inward. For $j_{\max}\ge3$ and a full-width column:

| Target at $i+1$ | Sources at $i$ |
|---|---|
| $j_{\max}$ | $j_{\max}$ ($p_u$), $\;j_{\max}-1$ ($p_u$) |
| $j_{\max}-1$ | $j_{\max}$ ($p_m$), $\;j_{\max}-1$ ($p_m$), $\;j_{\max}-2$ ($p_u$) |
| $j_{\max}-2$ | $j_{\max}$ ($p_d$), $\;j_{\max}-1$ ($p_d$), $\;j_{\max}-2$ ($p_m$), $\;j_{\max}-3$ ($p_u$) |

The bottom edge is the mirror image. In code, *scatter* forward from each source node and these cases take care of themselves.

**Why the fit is exact.** Sum Step 3 over $l$. The probabilities add to 1, so

$$\sum_lQ_{i+1,l}=\sum_jQ_{i,j}e^{-R_{i,j}\Delta t_i}=P(0,t_{i+1})$$

by the choice of $\alpha_i$. This holds for *any* step sizes, with no discretization error. ∎

**Cost.** Each node is visited once, so all the $\alpha$'s cost about the same as one rollback. Pricing each bond by a separate rollback would cost on the order of $n$ times as much.

#### The probabilities, derived

Let $X$ be the move in units of $\Delta R$ relative to the middle branch, so $X\in\{1,0,-1\}$. Match the mean $e$ and the variance $\sigma^2\Delta t/\Delta R^2=\frac13$:

$$p_u-p_d=e,\qquad p_u+p_d=\tfrac13+e^2,\qquad p_u+p_m+p_d=1$$

$$p_u=\tfrac16+\tfrac12(e^2+e),\qquad p_m=\tfrac23-e^2,\qquad p_d=\tfrac16+\tfrac12(e^2-e)$$

#### Positivity proof

**Outer branches: unconditional.** $p_u=\frac12\left(e^2+e+\frac13\right)$ and $p_d=\frac12\left(e^2-e+\frac13\right)$. Both quadratics have discriminant

$$\Delta=1-\tfrac43=-\tfrac13<0$$

and a positive leading coefficient, so both are positive for **every** $e\in\mathbb R$. Completing the square gives a sharper bound:

$$p_u=\tfrac12\left(e+\tfrac12\right)^2+\tfrac1{24}\ge\tfrac1{24},\qquad p_d=\tfrac12\left(e-\tfrac12\right)^2+\tfrac1{24}\ge\tfrac1{24}$$

**Middle branch: one condition.**

$$p_m=\tfrac23-e^2>0\iff|e|<\sqrt{2/3}\approx0.8165$$

**Constant $\Delta t$ with Hull's $j_{\max}$.** Let $h=a\Delta t$ and $j_{\max}=\lceil0.184/h\rceil$, $j_{\min}=-j_{\max}$. (If $0.184/h$ happens to be an integer, Hull's wording takes the next one up. Both choices are valid.) Then $0.184\le hj_{\max}<0.184+h$.

| Nodes | $e$ | Bound | Conclusion |
|---|---|---|---|
| Normal, $\lvert j\rvert\le j_{\max}-1$ | $-hj$ | $\lvert e\rvert\le h(j_{\max}-1)<0.184$ | $p_m>\frac23-0.184^2=0.633$ |
| Top, $j=j_{\max}$, branching (c) | $1-hj_{\max}$ | $0.816-h<e\le0.816$ | $p_m>0$ if $h<1.632$ |
| Bottom, $j=j_{\min}$, branching (b) | $-(1-hj_{\max})$ | Mirror image | Same |

So $p_u,p_m,p_d>0$ at **every** normal, top and bottom node, provided $a\Delta t<1.632$. That proviso is harmless: with $a=0.1$ it allows steps of up to 16 years. ∎

**Why 0.184 and not something smaller.** The exact threshold is $1-\sqrt{2/3}=0.18350$. Rounding it *up* to 0.184 keeps $p_m$ just positive in the worst case: $\frac23-0.816^2=0.0008$.

**Variable $\Delta t_i$ with nearest-node branching.** Now $|e|\le\frac12$ always, so

$$p_u,\,p_d\ge\tfrac1{24},\qquad p_m\ge\tfrac23-\tfrac14=\tfrac5{12}$$

Positivity holds with **no condition** on $a$, $\sigma$ or the step sizes. ∎

**What if the spacing is not $\sigma\sqrt{3\Delta t}$?** For a general spacing let $v=\sigma^2\Delta t_i/\Delta R_i^2$. Then $p_u,p_d=\frac12(v+e^2\pm e)$ and $p_m=1-v-e^2$. With $|e|\le\frac12$, all three are positive in every case exactly when $\frac14<v<\frac34$, that is

$$\tfrac2{\sqrt3}\,\sigma\sqrt{\Delta t_i}<\Delta R_i<2\sigma\sqrt{\Delta t_i}$$

The standard choice $v=\frac13$ is inside this range. It also matches the fourth moment of the normal distribution when $e=0$, since $E[X^4]=\frac13=3v^2$. This is why it is "good for error minimization."

**Test.** Example 32.1 on deliberately irregular grids, with the longest step more than five times the shortest:

| Steps to expiry | Put price | Smallest probability | Largest curve error |
|---:|---:|---:|---:|
| 20 | 1.8454 | 0.0420 | $<10^{-15}$ |
| 60 | 1.8164 | 0.0417 | $<10^{-15}$ |
| 200 | 1.8100 | 0.0417 | $<10^{-15}$ |
| Analytic | 1.8093 | | |

The curve is matched to machine precision at every size. Only the option price has discretization error. The smallest probability sits at the theoretical floor $\frac1{24}=0.0417$.

### 9.9 Two-Factor Hull–White as G2++, and Imperfect Correlation

Hull gives the two-factor model in one paragraph and refers to Technical Note 14. The equivalent **G2++** form (Brigo and Mercurio, in Hull's reading list) is easier to use.

#### The model

$$\boxed{r(t)=x(t)+y(t)+\varphi(t)},\qquad dx=-ax\,dt+\sigma_x\,dW_1,\quad dy=-by\,dt+\sigma_y\,dW_2,\quad dW_1dW_2=\rho\,dt$$

with $x(0)=y(0)=0$. Two correlated zero-mean factors move the curve, and the deterministic $\varphi$ fits it.

#### Equivalence with Hull's form

$$dr=[\theta(t)+u-ar]dt+\sigma_1dz_1,\qquad du=-bu\,dt+\sigma_2dz_2,\qquad dz_1dz_2=\bar\rho\,dt$$

**Proof.** Assume $a\ne b$. Define

$$y=\frac u{a-b},\qquad\varphi'+a\varphi=\theta,\ \varphi(0)=r(0),\qquad x=r-\varphi-y$$

Then $dy=-by\,dt+\frac{\sigma_2}{a-b}dz_2$, and

$$dx=\left[\theta+u-ar-\varphi'+by\right]dt+\sigma_1dz_1-\frac{\sigma_2}{a-b}dz_2$$

Substitute $r=x+y+\varphi$. The $\varphi$ terms cancel by definition, and $u-ay+by=u-(a-b)y=0$. So $dx=-ax\,dt+\sigma_1dz_1-\frac{\sigma_2}{a-b}dz_2$. ∎

**Dictionary** (for $a>b$):

| Hull → G2++ | G2++ → Hull |
|---|---|
| $\sigma_x^2=\sigma_1^2+\dfrac{\sigma_2^2}{(a-b)^2}-\dfrac{2\bar\rho\sigma_1\sigma_2}{a-b}$ | $\sigma_1^2=\sigma_x^2+\sigma_y^2+2\rho\sigma_x\sigma_y$ |
| $\sigma_y=\dfrac{\sigma_2}{a-b}$ | $\sigma_2=(a-b)\,\sigma_y$ |
| $\rho=\dfrac{\bar\rho\sigma_1-\sigma_2/(a-b)}{\sigma_x}$ | $\bar\rho=\dfrac{\rho\sigma_x+\sigma_y}{\sigma_1}$ |

If $a<b$, $\sigma_y=\sigma_2/|a-b|$ and $\rho$ changes sign. The case $a=b$ has no G2++ counterpart, although Hull's form is still well defined there.

**Example.** The parameters behind the hump in Section 4 ($a=1$, $b=0.1$, $\sigma_1=0.01$, $\sigma_2=0.0165$, $\bar\rho=0.6$) become $\sigma_x=0.0147$, $\sigma_y=0.0183$, $\rho=-0.839$. A *positive* correlation in Hull's form can be a strongly *negative* one in G2++. Always ask which form a quoted $\rho$ belongs to.

#### Bond prices

Let $\tau=T-t$, $B_a=(1-e^{-a\tau})/a$ and $B_b=(1-e^{-b\tau})/b$. The variance of $\int_t^T(x+y)\,du$ is

$$W(\tau)=\frac{\sigma_x^2}{a^2}\left[\tau-B_a-\frac a2B_a^2\right]+\frac{\sigma_y^2}{b^2}\left[\tau-B_b-\frac b2B_b^2\right]+\frac{2\rho\sigma_x\sigma_y}{ab}\left[\tau-B_a-B_b+\frac{1-e^{-(a+b)\tau}}{a+b}\right]$$

$$\boxed{P(t,T)=\frac{P(0,T)}{P(0,t)}\exp\left\{\tfrac12\left[W(T-t)-W(T)+W(t)\right]-B_a\,x(t)-B_b\,y(t)\right\}}$$

**Derivation.** Given $x(t)$ and $y(t)$, the integral of $x+y$ has mean $B_ax+B_by$ and variance $W(\tau)$, so $P(t,T)=\exp\{-\int_t^T\varphi\,du-B_ax-B_by+\frac12W(T-t)\}$. Fitting $P(0,T)$ requires $\int_0^T\varphi\,du=-\ln P(0,T)+\frac12W(T)$. Subtract the same expression at $t$. ∎

Differentiating the fit condition gives the counterpart of $\alpha(t)$, with $B$'s evaluated on $[0,t]$:

$$\varphi(t)=F(0,t)+\tfrac12\sigma_x^2B_a^2+\tfrac12\sigma_y^2B_b^2+\rho\sigma_x\sigma_yB_aB_b$$

**In Hull's variables**, $B_ax+B_by=B_a(r-\varphi)+Cu$ with $C=(B_b-B_a)/(a-b)$. This is exactly the $C(t,T)$ of (31.14).

**Options on zero-coupon bonds.** $\ln P(T,s)$ is still normal, so (32.10) holds with

$$\sigma_P^2=B_a^2\operatorname{Var}[x]+B_b^2\operatorname{Var}[y]+2B_aB_b\operatorname{Cov}[x,y]$$

where the $B$'s are over $[T,s]$, the moments are at time $T$, and $\operatorname{Cov}[x,y]=\rho\sigma_x\sigma_y\dfrac{1-e^{-(a+b)T}}{a+b}$.

#### Forward-rate volatility and correlation

The random part of $dF(t,T)$ is $\sigma_xe^{-a\tau}dW_1+\sigma_ye^{-b\tau}dW_2$. With $\tau_i=T_i-t$:

$$\frac{\operatorname{Cov}[dF(t,T_1),dF(t,T_2)]}{dt}=\sigma_x^2e^{-a(\tau_1+\tau_2)}+\sigma_y^2e^{-b(\tau_1+\tau_2)}+\rho\sigma_x\sigma_y\left[e^{-a\tau_1-b\tau_2}+e^{-b\tau_1-a\tau_2}\right]$$

Write $v(\tau)^2=\sigma_x^2e^{-2a\tau}+\sigma_y^2e^{-2b\tau}+2\rho\sigma_x\sigma_ye^{-(a+b)\tau}$ for the variance rate. Then

$$\boxed{\operatorname{Corr}(dF(t,T_1),dF(t,T_2))=\frac{\operatorname{Cov}[dF(t,T_1),dF(t,T_2)]/dt}{v(\tau_1)\,v(\tau_2)}}$$

$$1-\operatorname{Corr}^2=\frac{(1-\rho^2)\,\sigma_x^2\sigma_y^2\left(e^{-a\tau_1-b\tau_2}-e^{-b\tau_1-a\tau_2}\right)^2}{v(\tau_1)^2\,v(\tau_2)^2}$$

The second line shows exactly what is needed for the correlation to be imperfect: two live factors, $|\rho|<1$, $a\ne b$ and $\tau_1\ne\tau_2$.

**The hump.** With $\rho\ge0$, every term of $v(\tau)^2$ decreases in $\tau$, so there is no hump. **A humped volatility needs $\rho<0$**: at short maturities the factors offset each other, and as the fast one dies away the slow one is exposed.

**Example** ($a=0.5$, $b=0.05$, $\sigma_x=\sigma_y=0.012$, $\rho=-0.7$; in Hull's form $\sigma_1=0.0093$, $\sigma_2=0.0054$, $\bar\rho=0.387$).

| Maturity (years) | 0 | 1 | 2 | 3 | 4 | 5 | 10 | 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Forward-rate volatility (bp) | 93.0 | 81.8 | 83.8 | 86.7 | **87.7** | 86.8 | 72.2 | 44.1 |

| Correlation | 0.25y | 2y | 5y | 10y | 30y |
|---|---:|---:|---:|---:|---:|
| **0.25y** | 1 | 0.793 | 0.574 | 0.513 | 0.506 |
| **2y** | 0.793 | 1 | 0.954 | 0.930 | 0.927 |
| **5y** | 0.574 | 0.954 | 1 | 0.997 | 0.997 |
| **10y** | 0.513 | 0.930 | 0.997 | 1 | 1.000 |

**Limits of two factors.** Once the fast factor has died out, only one factor is left, so long forwards are again almost perfectly correlated (0.997 between 5 and 10 years). Decorrelating the long end needs more factors or a forward-rate model (Chapter 33).

#### Why one factor means correlation $+1$

In Hull–White one-factor, $dF(t,T)=(\cdots)dt+\sigma e^{-a(T-t)}dz$. The *same* $dz$ drives every maturity with a positive coefficient, so

$$\operatorname{Corr}(dF(t,T_1),dF(t,T_2))=\frac{\sigma^2e^{-a(\tau_1+\tau_2)}}{\sigma e^{-a\tau_1}\,\sigma e^{-a\tau_2}}=+1\quad\text{for all }T_1,T_2$$

Making $a$ or $\sigma$ time-dependent does not help. The curve can only move along one fixed shape. Mean reversion controls *how much more* the short end moves, not *whether* the two ends can part company.

**What this does to a spread option.** A curve option pays on $R_{10}-R_2$, the difference between the 10-year and 2-year zero rates at expiry $T$. For normal rates with standard deviations $s_2$ and $s_{10}$, an at-the-money-forward option is worth $P(0,T)\,s/\sqrt{2\pi}$, where

$$s=\sqrt{s_2^2+s_{10}^2-2\rho_{2,10}s_2s_{10}}\quad\text{(two factors)},\qquad s=|s_{10}-s_2|\quad\text{(one factor)}$$

For each expiry, choose $(a,\sigma)$ of the one-factor model to match *both* $s_2$ and $s_{10}$ from the G2++ example exactly. Only correlation is then left to differ:

| Expiry | Correlation $\rho_{2,10}$ in G2++ | G2++ value (bp) | One-factor value (bp) | G2++ ÷ one-factor |
|---:|---:|---:|---:|---:|
| 1 year | 0.926 | 11.85 | 0.70 | 17.0 |
| 5 years | 0.977 | 13.09 | 5.19 | 2.5 |

Even a correlation of 0.93 makes the one-factor price almost worthless as an estimate.

#### Which products care

| Product | Effect of assuming correlation $+1$ |
|---|---|
| CMS spread options, steepeners, flatteners | First-order. Spread volatility is badly understated when the two rates have similar volatilities. Use at least two factors |
| Range accruals on a spread | First-order, for the same reason |
| European swaptions | Small. A swap rate averages many forwards, and $\sigma$ is calibrated to the swaption itself |
| Bermudan swaptions, cancellable swaps | Mixed; see below |
| Caps and floors | None directly. Each caplet depends on one forward rate |

**Bermudans need care.** The holder compares the current swap with the option to enter shorter swaps later. That depends on how swap rates of *different* tenors move, so curve twists matter in principle. But a one-factor model recalibrated to the co-terminal European swaptions already matches the main volatilities, and mean reversion then sets the correlation *between exercise dates* (Section 7.4). In practice many desks use a carefully calibrated one-factor model for plain Bermudans; the size of the remaining error has been debated in the literature. The case for two factors is strongest when the underlying is itself twist-sensitive, such as a callable CMS spread note. For **hedging**, one factor is inadequate in every case (Section 8).

### 9.10 Negative Rates: Why Hull–White Survived and Black–Karasinski Did Not

#### What happened

| Currency | Negative policy rates | Low point |
|---|---|---|
| EUR | [June 2014](https://www.ecb.europa.eu/press/pr/date/2014/html/pr140605_3.en.html) to July 2022 (deposit facility) | −0.50% |
| CHF | [January 2015](https://www.snb.ch/en/publications/communication/press-releases/2015/pre_20150115) to [September 2022](https://www.cnbc.com/2022/09/22/swiss-central-bank-hikes-interest-rate-as-inflation-pressures-hit-hard.html) | −0.75% |
| JPY | 2016 to [March 2024](https://fortune.com/asia/2024/03/19/japan-central-bank-hiked-benchmark-interest-rate-first-time-17-years-scrapping-world-last-negative/) | −0.10% |

For more than two decades the possibility of negative rates was listed as the main *defect* of Hull–White. It turned into the reason the model kept working. Banks had to [rework option models](https://bankunderground.co.uk/2016/05/25/life-below-zero-the-impact-of-negative-rates-on-derivatives-activity/) that assumed rates could not go below zero.

#### Why Black–Karasinski fails completely

It is not that the fit is poor. **There is no solution.** In Black–Karasinski every node has $R=e^{x}>0$, so every one-period discount factor is below 1. Then

$$P_{m+1}=\sum_jQ_{m,j}e^{-R_{m,j}\Delta t}<\sum_jQ_{m,j}=P_m\qquad\text{for every value of }\alpha_m$$

If today's curve has a negative forward rate between $t_m$ and $t_{m+1}$, then $P_{m+1}>P_m$, and equation (32.14) has **no root**. The root finder fails before any option is priced. One negative forward anywhere on the curve is enough.

In Hull–White, (32.12) has the closed-form solution $\alpha_m$ for *any* positive discount factors. The state space is all of $\mathbb R$, so a negative $\alpha_m$ is just a number. Formulas (32.5)–(32.10) contain no $\ln r$ and no $\sqrt r$, and need no change.

#### Black volatilities break first

The trouble begins well before zero. Hold the normal volatility at 60 bp a year and let the forward rate fall. This is the Black volatility of a 5-year at-the-money option with the same price:

| Forward rate | 5% | 3% | 2% | 1% | 0.75% | 0.60% | 0.50% | Zero or less |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Black volatility | 12% | 20% | 31% | 65% | 95% | 144% | **none** | undefined |

At 0.50% the option is worth more than the forward rate itself. In Black's model a call can never be worth more than the forward, so no volatility works. Nothing unusual has happened to the market: only the unit of measurement has failed.

This is why quoting moved to **Bachelier (normal) implied volatilities**, in basis points a year:

$$c=P(0,T)\left[(F-K)N(d)+\sigma_N\sqrt T\,N'(d)\right],\qquad d=\frac{F-K}{\sigma_N\sqrt T}$$

$F$ and $K$ enter only through $F-K$, so the sign of the rate is irrelevant. (Discount to the payment date and multiply by the accrual for a caplet; use the annuity for a swaption.) The Hull–White smile is almost flat in these units (Section 9.3), so the model and the market quotes speak the same language. Some brokers and vendors also quoted shifted-lognormal volatilities, which mean nothing unless the shift is quoted too.

#### Why shifted Black–Karasinski is only a partial fix

With $d\ln(r+s)=[\theta-a\ln(r+s)]dt+\sigma\,dz$ the curve can be fitted as long as all forwards exceed $-s$. But $s$ is not observed. It is a modeling choice, and three things depend on it.

**1. The shift sets a hard ceiling on ATM option value.** Because $R>-s$, a floor payoff $\max(F-R,0)$ is strictly bounded by $F+s$, so its price is always below $P(0,T)(F+s)$ (here $25.63\text{ bp}$ when $s=0.75\%$). In a shifted-lognormal forward or swap model (where ATM call and put prices are equal), *both* are bounded by $P(0,T)(F+s)$; on a short-rate tree at any realistic $\sigma$, the convexity difference between call and put is small, so the call cannot reach $48.7\text{ bp}$ either.

**2. $\sigma$ has no meaning without $s$.** The absolute volatility is $\sigma(r+s)$, so changing the shift rescales $\sigma$.

**3. The shift sets the skew.** Take a flat curve at $-0.5\%$, $a=0.05$ and a 5-year option on the short rate. Calibrate each model to the *same* at-the-money price, 48.7 bp, produced by Hull–White with $\sigma=60$ bp:

| Model | Calibrated $\sigma$ | Floor $-1.5\%$ | Floor $-1\%$ | ATM ($-0.5\%$) | Cap $+1\%$ | Cap $+2\%$ |
|---|---:|---:|---:|---:|---:|---:|
| Shifted BK, $s=0.75\%$ | **none** | | | | | |
| Shifted BK, $s=1.5\%$ | 65% | 0.0 | 15.4 | 48.7 | 25.1 | 18.0 |
| Shifted BK, $s=2\%$ | 42% | 2.9 | 19.6 | 48.7 | 18.6 | 10.8 |
| Shifted BK, $s=3\%$ | 24% | 6.9 | 22.7 | 48.7 | 13.3 | 5.7 |
| Shifted BK, $s=5\%$ | 13% | 9.9 | 24.8 | 48.7 | 10.0 | 3.0 |
| Shifted BK, $s=10\%$ | 6.3% | 11.9 | 26.1 | 48.7 | 7.9 | 1.7 |
| **Hull–White** | 60 bp | 13.7 | 27.3 | 48.7 | 6.1 | 0.8 |

*(Values in bp of principal, for a payoff on the short rate itself.)*

- Every row fits the curve and the at-the-money option exactly. The $+2\%$ cap ranges from 0.8 to 18 bp.
- A floor struck at or below $-s$ is worth **exactly zero** in the model. The desk is giving it away.
- As $s$ grows, shifted Black–Karasinski **converges to Hull–White**, since $\ln(r+s)\approx\ln s+r/s$. Hull–White is the limit in which the arbitrary floor has been removed.

**The operational problem.** If rates fall toward $-s$, the shift must be increased. On that day $\sigma$, the skew, all the Greeks and the value of every out-of-the-money position jump, though the market has not moved. $s$ behaves like a free parameter that the at-the-money calibration cannot see. It can be fitted to the skew, but then it should be treated as a skew parameter and not as a prediction of the lowest possible rate.

#### Balance sheet

| | Hull–White | Black–Karasinski | Shifted Black–Karasinski |
|---|---|---|---|
| Support of $r$ | $\mathbb R$ | $(0,\infty)$ | $(-s,\infty)$ |
| Fits curves with negative forwards | Always | Never | Only if all forwards exceed $-s$ |
| Closed-form bonds and options | Yes | No | No |
| Natural quoting unit | Normal (bp) volatility | Black volatility | Shifted Black volatility, plus $s$ |
| Main weakness | No lower bound at all | Unusable below zero | Depends on an arbitrary $s$ |

Hull–White is not free of faults here. It has *no* floor, so it can give weight to rates far below any level seen in practice: in the example $r$ has a 5-year standard deviation of 1.19%. Its absolute volatility also does not shrink when rates are pinned near a policy floor. And it has no parameter for the smile. It was indispensable because it was robust, tractable and consistent with how the market quoted, not because its distribution was right in the tails.

---

## 10. Complete Worked Solutions to All Practice Questions (32.1–32.17)

*Questions are paraphrased; see pp. 752–754 for the exact wording. Questions 32.15–32.17 ask for DerivaGem. They are solved here with the independent code in Section 11, so the last digit may differ from DerivaGem's.*

### Question 32.1
*What is the difference between an equilibrium model and a no-arbitrage model?*

An equilibrium model starts from assumptions about economic variables and derives the behavior of interest rates. The initial term structure is an **output**, so it generally does not match the market exactly. A no-arbitrage model takes the initial term structure as an **input** and is designed to be exactly consistent with it. In an equilibrium model the drift of $r$ is not usually a function of time; in a no-arbitrage model it generally is.

---

### Question 32.2
*Can the coupon-bond decomposition of Section 32.2 be used with a two-factor model?*

**No.** The approach needs all zero-coupon bond prices to move in the same direction, so that there is a single critical rate $r^*$ at which every component option is exactly at the money. In a two-factor model, bond prices depend on two variables. Some can rise while others fall, and "coupon bond = strike" is a curve in $(r,u)$ space rather than a point. The component options are then not all in the money together, so the sum of the options is worth more than the option on the sum. Section 9.7 proves this and gives numerical examples.

---

### Question 32.3
*Vasicek: $a=0.1$, $b=0.08$, $\sigma=0.015$, $r=5\%$. Price a 1-year European call, strike \$87, on a zero-coupon bond paying \$100 in 3 years.*

**Bond prices** from (31.6)–(31.8): $P(0,1)=0.94988$, $P(0,3)=0.85092$.

$$\sigma_P=\frac{0.015}{0.1}\left(1-e^{-0.2}\right)\sqrt{\frac{1-e^{-0.2}}{0.2}}=0.025886$$

$$h=\frac1{0.025886}\ln\frac{100\times0.85092}{0.94988\times87}+\frac{0.025886}2=1.1428$$

$$c=85.092\,N(1.1428)-87\times0.94988\,N(1.1169)=\mathbf{\$2.59}$$

---

### Question 32.4
*Price the corresponding put, state put–call parity and verify it.*

$$p=87\times0.94988\,N(-1.1169)-85.092\,N(-1.1428)=\mathbf{\$0.14}$$

**Parity:** $c+KP(0,T)=p+LP(0,s)$.

- Left side: $2.5930+87\times0.94988=85.2328$
- Right side: $0.1404+85.0924=85.2328$ ✓

---

### Question 32.5
*Vasicek: $a=0.05$, $b=0.08$, $\sigma=0.015$, $r=6\%$. A 2.1-year European call on a 3-year bond with a 5% semiannual coupon, principal 100, cash strike 99.*

**Cash flows after the option matures:** 2.5 at 2.5 years and 102.5 at 3 years.

**Step 1 — bond prices at 2.1 years** as functions of $r$:

$$P(2.1,2.5)=0.99968e^{-0.39603r},\qquad P(2.1,3)=0.99843e^{-0.88005r}$$

**Step 2 — critical rate.** Solve $2.5P(2.1,2.5)+102.5P(2.1,3)=99$, giving $r^*=6.599\%$.

**Step 3 — component options.** $P(0,2.1)=0.88002$, $P(0,2.5)=0.85859$, $P(0,3)=0.83245$.

| Cash flow | Strike $K_i$ | $\sigma_P$ | Call value |
|---|---:|---:|---:|
| 2.5 at 2.5 years | 2.4347 | 0.008176 | 0.0091 |
| 102.5 at 3 years | 96.5653 | 0.018168 | 0.8062 |
| **Total** | **99.0000** | | $\mathbf{\$0.815}$ |

---

### Question 32.6
*Use put–call parity to price the corresponding put.*

Only cash flows after the option maturity count as the "underlying":

$$I=2.5\times0.85859+102.5\times0.83245=87.4730$$

$$p=c+KP(0,2.1)-I=0.8152+99\times0.88002-87.4730=\mathbf{\$0.464}$$

Pricing the two component puts directly with the same strikes also gives 0.464. ✓

---

### Question 32.7
*Hull–White: $a=0.08$, $\sigma=0.01$, flat 10% curve. A 1-year European call, strike \$68, on a zero-coupon bond paying \$100 in 5 years.*

$P(0,1)=0.90484$ and $P(0,5)=0.60653$.

$$\sigma_P=\frac{0.01}{0.08}\left(1-e^{-0.32}\right)\sqrt{\frac{1-e^{-0.16}}{0.16}}=0.032907$$

$$h=\frac1{0.032907}\ln\frac{60.653}{0.90484\times68}+\frac{0.032907}2=-0.4192$$

$$c=60.653\,N(-0.4192)-61.529\,N(-0.4522)=\mathbf{\$0.439}$$

---

### Question 32.8
*Hull–White: $a=0.05$, $\sigma=0.015$, flat 6% curve with semiannual compounding. Same option and bond as Question 32.5.*

**Convert the rate:** $2\ln1.03=5.9118\%$ continuous. $P(0,2.1)=0.88325$, $P(0,2.5)=0.86261$, $P(0,3)=0.83748$.

**Critical rate:** $r^*=6.624\%$. The curve is flat, so $F(0,2.1)=5.9118\%$.

| Cash flow | Strike $K_i$ | $\sigma_P$ | Call value |
|---|---:|---:|---:|
| 2.5 at 2.5 years | 2.4346 | 0.008176 | 0.0105 |
| 102.5 at 3 years | 96.5654 | 0.018168 | 0.9341 |
| **Total** | **99.0000** | | $\mathbf{\$0.945}$ |

$\sigma_P$ is the same as in Question 32.5: it depends on $a$ and $\sigma$ but not on the yield curve.

---

### Question 32.9
*Construct a two-step Hull–White tree with 1-year steps: $a=0.05$, $\sigma=0.015$, flat 10%.*

$\Delta R=0.015\sqrt3=2.598\%$. $0.184/0.05=3.68$, so $j_{\max}=4$ and only normal branching is needed. The shifts are $\alpha_0=10.000\%$, $\alpha_1=10.011\%$ and $\alpha_2=10.043\%$.

| Node | A | B | C | D | E | F | G | H | I |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $R$ (%) | 10.000 | 12.609 | 10.011 | 7.413 | 15.239 | 12.641 | 10.043 | 7.445 | 4.847 |
| $p_u$ | 0.1667 | 0.1429 | 0.1667 | 0.1929 | 0.1217 | 0.1429 | 0.1667 | 0.1929 | 0.2217 |
| $p_m$ | 0.6667 | 0.6642 | 0.6667 | 0.6642 | 0.6567 | 0.6642 | 0.6667 | 0.6642 | 0.6567 |
| $p_d$ | 0.1667 | 0.1929 | 0.1667 | 0.1429 | 0.2217 | 0.1929 | 0.1667 | 0.1429 | 0.1217 |

$Q_{1,j}=0.1508,\ 0.6032,\ 0.1508$. The 3-year bond price $e^{-0.3}$ is needed to find $\alpha_2$.

**Sanity check:** the limiting formula $F+\sigma^2(1-e^{-at})^2/2a^2$ gives 10.011% and 10.041%. The central rates drift above 10% even though the curve is flat. That is the convexity effect of Section 2.3.

---

### Question 32.10
*Price a 2-year zero-coupon bond from the tree in Figure 32.4.*

At 1 year the bond (paying 1) is worth $e^{-0.12}=0.8869$ at B, $e^{-0.10}=0.9048$ at C and $e^{-0.08}=0.9231$ at D.

$$(0.25\times0.8869+0.5\times0.9048+0.25\times0.9231)e^{-0.10}=0.8188$$

The bond price is **\$81.88** per \$100 of principal, a zero rate of 9.995%. The rates at the 2-year nodes are not used.

---

### Question 32.11
*Do the same for Figure 32.7 and verify that it agrees with the initial term structure.*

| Node | B | C | D |
|---|---:|---:|---:|
| Value of \$1 due at 2 years | $e^{-0.06937}=0.9330$ | $e^{-0.05205}=0.9493$ | $e^{-0.03473}=0.9659$ |

$$(0.1667\times0.9330+0.6666\times0.9493+0.1667\times0.9659)e^{-0.03824}=0.9137$$

The price is **\$91.37**. The initial term structure gives $100e^{-0.04512\times2}=91.37$. ✓

---

### Question 32.12
*Price an 18-month zero-coupon bond from Figure 32.8 and verify it.*

**At 1 year**, discounting \$1 for half a year:

| E | F | G | H | I |
|---:|---:|---:|---:|---:|
| 0.95694 | 0.96811 | 0.97642 | 0.98259 | 0.98715 |

**At 6 months:**

- $B=(0.1177\times0.95694+0.6546\times0.96811+0.2277\times0.97642)e^{-0.05642\times0.5}=0.94174$
- $C=(0.1667\times0.96811+0.6666\times0.97642+0.1667\times0.98259)e^{-0.04154\times0.5}=0.95600$
- $D=(0.2277\times0.97642+0.6546\times0.98259+0.1177\times0.98715)e^{-0.03058\times0.5}=0.96682$

**Today:** $(0.1667\times0.94174+0.6666\times0.95600+0.1667\times0.96682)e^{-0.03430\times0.5}=0.93918$.

The price is **\$93.92**. The initial term structure gives $100e^{-0.04183\times1.5}=93.92$. ✓

---

### Question 32.13
*What does the calibration of a one-factor term structure model involve?*

Choosing the volatility parameters $a$ and $\sigma$ so that the model's prices match the market prices of actively traded options (such as caps and European swaptions) as closely as possible. Usually the sum of squared pricing errors is minimized. If $a$ or $\sigma$ is a function of time, a penalty function is often added to keep the functions well behaved. The calibrating instruments should be as similar as possible to the product being valued. The term structure itself is not part of this step, because $\theta(t)$ already fits it exactly.

---

### Question 32.14
*Prove equations (32.15), (32.16) and (32.17).*

Write $B=B(t,T)$, $B_1=B(t,t+\Delta t)$ and $v=\frac{\sigma^2}{4a}(1-e^{-2at})$, which is $\frac12V(t)$. From Section 2.2, (32.6)–(32.8) are equivalent to

$$\ln P(t,T)=\ln\frac{P(0,T)}{P(0,t)}-B\,[r-F(0,t)]-vB^2\tag{i}$$

**Step 1.** Apply (i) to the bond maturing at $t+\Delta t$. By definition of the tree rate, its log price is $-R\Delta t$:

$$-R\Delta t=\ln\frac{P(0,t+\Delta t)}{P(0,t)}-B_1[r-F(0,t)]-vB_1^2$$

**Step 2.** Solve for the short rate surprise:

$$r-F(0,t)=\frac1{B_1}\left[R\Delta t+\ln\frac{P(0,t+\Delta t)}{P(0,t)}\right]-vB_1$$

**Step 3.** Substitute into (i):

$$\ln P(t,T)=\underbrace{\ln\frac{P(0,T)}{P(0,t)}-\frac B{B_1}\ln\frac{P(0,t+\Delta t)}{P(0,t)}-vB(B-B_1)}_{\ln\hat A(t,T)}-\underbrace{\frac B{B_1}\Delta t}_{\hat B(t,T)}R\qquad∎$$

**Check:** when $T=t+\Delta t$, $B=B_1$. Then $\ln\hat A=0$ and $\hat B=\Delta t$, so $P=e^{-R\Delta t}$ as required.

---

### Question 32.15
*A 1-year American call on a 5-year bond: 6% semiannual coupon, face value 100, quoted strike 100. Zero rates for 0.5, 1, 2, 3, 4, 5 years: 4.5%, 5%, 5.5%, 5.8%, 6.1%, 6.3%. $a=5\%$. The European version trades at \$0.50. Use 10 steps.*

The bond's price today is 98.60. Rates between the given maturities are interpolated linearly.

| | Normal model | Lognormal model |
|---|---:|---:|
| **(a), (c)** Implied $\sigma$ | **1.12%** | **18.4%** (18.45%) |
| European price (calibrated) | 0.500 | 0.500 |
| **(b), (c)** American price | **\$0.595** | **\$0.595** |

**(c)** The two models have very different rate distributions, but once each is calibrated to the same European option they agree on the American price to within a tenth of a cent. For products close to the calibrating instrument, calibration matters more than the choice of model.

*(With the analytic formula instead of 10 steps, the normal model's implied $\sigma$ is 1.127%. The tree figure contains a small discretization error.)*

**(d)** $\Delta R=0.0112\sqrt{0.3}=0.613\%$. The lowest rates after 10 steps are 0.65% at $j=-8$, 0.04% at $j=-9$ and $-0.57\%$ at $j=-10$. Only the very bottom node is negative, so the rate must take **10 successive down moves**. ($j_{\max}=37$, so branching is always normal.) From $j$, $p_d=\frac16+\frac12(\beta^2+\beta)$ with $\beta=0.005j$:

$$0.16667\times0.16418\times0.16172\times\cdots\times0.14518=\mathbf{8.3\times10^{-9}}$$

The continuous-time (risk-neutral) probability of a negative $r$ at 1 year is also tiny, about $2\times10^{-7}$.

**(e)** At node $(9,-1)$, $R=5.259\%$ and $p_u=0.16918$, $p_m=0.66664$, $p_d=0.16418$. The three successor values are 0, 0 and 1.7075, where the last corresponds to the lowest rate:

$$0.16418\times1.7075\times e^{-0.05259\times0.1}=\mathbf{0.2789}$$

Early exercise would give $102.241-100-2.4=-0.159$, so the option is held. ✓ (Accrued interest at 0.9 years is $3\times0.4/0.5=2.4$.)

---

### Question 32.16
*Verify Figure 32.9. Then price the American option for strikes 95, 100 and 105 with the lognormal ($a=5\%$, $\sigma=20\%$) and normal ($a=5\%$, $\sigma=1\%$) models, and discuss heavy tails.*

**Figure 32.9.** The independent code reproduces the initial bond price (99.5102), the first-step rates (6.1362%, 4.9633%, 4.0146%) and the branching probabilities. Its 4-step price is 0.68–0.69 against 0.672 in the figure. The gap comes from how the 10-year bond is valued at each node: its first-step bond prices are within 0.05 of DerivaGem's.

**American prices with 99 steps:**

| Strike | Lognormal | Normal | Higher |
|---:|---:|---:|---|
| 95 | **5.58** | 5.51 | Lognormal |
| 100 | 2.44 | **2.52** | Normal |
| 105 | 0.70 | **0.89** | Normal |

**Discussion.** At a 5% rate both models have about the same volatility, $0.20\times5\%=1\%$. The difference is in the tails.

| | Lognormal relative to normal |
|---|---|
| Tail of *high* rates | Heavier |
| Tail of *low* rates | Thinner |
| Tail of *low* bond prices | Heavier |
| Tail of *high* bond prices | Thinner |

A call with a **high** strike (105) pays off only in the tail of high bond prices, which is thinner under the lognormal model, so the normal model gives the higher price. For a **low** strike (95), put–call parity ties the call to an out-of-the-money put. That put depends on the tail of low bond prices, which is heavier under the lognormal model, so the lognormal model gives the higher price. This is the argument of Chapter 20: compare the tails to see which options a distribution favors.

---

### Question 32.17
*Test convergence for a 2-year call on a 5-year bond with a 7% semiannual coupon, face value 100, quoted strike 100, zero curve from Table 32.2.*

| Steps | (a) European, normal | (b) European, lognormal | (c) American, normal | (d) American, lognormal |
|---:|---:|---:|---:|---:|
| 4 | 0.5125 | 0.6188 | 0.9651 | 1.0415 |
| 8 | 0.4565 | 0.5604 | 0.9717 | 1.0372 |
| 12 | 0.4814 | 0.5374 | 0.9845 | 1.0258 |
| 20 | 0.4782 | 0.5605 | 0.9669 | 1.0195 |
| 40 | 0.4738 | 0.5518 | 0.9852 | 1.0426 |
| 100 | 0.4698 | 0.5502 | 0.9864 | 1.0435 |
| 200 | 0.4696 | 0.5522 | 0.9873 | 1.0447 |
| Analytic | **0.4686** | none | none | none |

**Observations**

1. **(a)** converges to the analytic price from the coupon-bond decomposition. The error is below 0.002 at 100 steps.
2. Convergence is **not monotonic**. The error depends on where the strike falls between nodes at maturity.
3. The American options are worth about **twice** the European ones. The bond's price today is 100.15, but its 2-year forward price is only 97.76, because the 7% coupon exceeds the short-term rates. Early exercise captures value that the European holder gives up.
4. The lognormal prices are higher here partly because $\sigma=0.15$ is applied to rates that rise with the steep curve, giving a larger absolute volatility than at today's 5% rate. The two parameter sets are *not* calibrated to each other. Compare Question 32.15, where they are, and the prices agree.

---

### Answer Key at a Glance

| Question | Answer |
|---|---|
| 32.1 | Term structure: output versus input |
| 32.2 | No |
| 32.3, 32.4 | Call \$2.59, put \$0.14 |
| 32.5, 32.6 | Call \$0.815, put \$0.464 |
| 32.7 | \$0.439 |
| 32.8 | \$0.945 |
| 32.9 | $\alpha=10.000\%,\ 10.011\%,\ 10.043\%$ |
| 32.10 | \$81.88 |
| 32.11 | \$91.37 |
| 32.12 | \$93.92 |
| 32.13 | Fit $a$, $\sigma$ to option prices |
| 32.14 | Proof |
| 32.15 | 1.12%, \$0.595; 18.4%, \$0.595; $8.3\times10^{-9}$; 0.2789 |
| 32.16 | Lognormal 5.58, 2.44, 0.70; normal 5.51, 2.52, 0.89 |
| 32.17 | 0.470, 0.552, 0.987, 1.045 (200 steps) |

---

## 11. Python Toolkit

The block below is self-contained (NumPy and SciPy). Running it re-checks Hull's figures, the numerical practice answers and the main extension results, including Sections 9.6–9.10, in well under a minute.

```python
import numpy as np
from math import exp, log, sqrt, floor, ceil
from scipy.integrate import quad
from scipy.stats import norm
from scipy.optimize import brentq, least_squares
N = norm.cdf

# ---------- curves and analytics (a = 0 gives Ho-Lee) ----------
def curve(ts, rs):                      # linear interpolation of continuously compounded zeros
    return lambda t: np.exp(-np.interp(t, ts, rs) * t)
def flat(r):
    return lambda t: np.exp(-r * np.asarray(t, float))
def B(a, tau):
    return tau if a == 0 else (1 - np.exp(-a * tau)) / a
def V(a, s, t):                         # variance of r(t)
    return s * s * (t if a == 0 else (1 - exp(-2 * a * t)) / (2 * a))
def vasicek(a, b, s, r):                # equations (31.6)-(31.8)
    return lambda T: np.exp((B(a, T) - T) * (a*a*b - s*s/2) / a**2
                            - s*s * B(a, T)**2 / (4*a) - B(a, T) * r)
def bond_x(P, a, s, t, T, x):           # P(t,T) given x = r(t) - F(0,t)
    b = B(a, T - t)
    return P(T) / P(t) * np.exp(-b * x - V(a, s, t) * b * b / 2)
def zero_option(P, a, s, T, S, K, L=1.0, cp=1):               # equation (32.10)
    sp = B(a, S - T) * sqrt(V(a, s, T))
    h = log(L * P(S) / (P(T) * K)) / sp + sp / 2
    return cp * (L * P(S) * N(cp * h) - K * P(T) * N(cp * (h - sp)))
def coupon_option(P, a, s, T, times, cfs, K, cp=1):           # Section 3.2
    bonds = lambda x: [c * bond_x(P, a, s, T, u, x) for u, c in zip(times, cfs)]
    x = brentq(lambda x: sum(bonds(x)) - K, -2, 2)
    return sum(zero_option(P, a, s, T, u, k, c, cp) for u, c, k in zip(times, cfs, bonds(x)))

# ---------- two-stage trinomial tree (Section 6) ----------
class Tree:
    def __init__(self, P, a, s, T, n, model="normal", shift=0.0):
        self.P, self.a, self.s, self.n = P, a, s, n
        self.dt = dt = T / n; self.dx = dx = s * sqrt(3 * dt)
        self.g = (lambda x: x) if model == "normal" else (lambda x: np.exp(x) - shift)
        self.jmax = n + 1 if a == 0 else floor(0.184 / (a * dt)) + 1
        self.alpha, self.R, self.Q = [], [], [np.array([1.0])]
        for i in range(n):
            j, q, target = self.j(i), self.Q[i], float(P((i + 1) * dt))
            if model == "normal":
                al = (log(q @ np.exp(-j * dx * dt)) - log(target)) / dt
            else:                                             # equation (32.14)
                g0 = self.alpha[-1] if i else log(-log(target) / dt + shift)
                al = brentq(lambda al: q @ np.exp(-self.g(al + j * dx) * dt) - target,
                            g0 - 3, g0 + 3, xtol=1e-13)
            self.alpha.append(al); self.R.append(self.g(al + j * dx))
            self.Q.append(self.forward(q * np.exp(-self.R[i] * dt), i))
    def j(self, i):
        m = min(i, self.jmax); return np.arange(-m, m + 1)
    def branch(self, i):                                      # middle level k and probabilities
        j = self.j(i); k = np.clip(j, 1 - self.jmax, self.jmax - 1)
        e = j * (1 - self.a * self.dt) - k
        return k, {1: 1/6 + (e*e + e)/2, 0: 2/3 - e*e, -1: 1/6 + (e*e - e)/2}
    def forward(self, w, i):
        k, pr = self.branch(i); c = min(i + 1, self.jmax); out = np.zeros(2 * c + 1)
        for d in pr: np.add.at(out, k + d + c, w * pr[d])
        return out
    def back(self, v, i):                                     # values at step i+1 -> step i
        k, pr = self.branch(i); c = len(v) // 2
        return np.exp(-self.R[i] * self.dt) * sum(pr[d] * v[k + d + c] for d in pr)
    def bond(self, i, T):                                     # equations (32.15)-(32.17)
        t, dt, P = i * self.dt, self.dt, self.P
        b, b1 = B(self.a, T - t), B(self.a, dt)
        lnA = (log(P(T) / P(t)) - b / b1 * log(P(t + dt) / P(t))
               - V(self.a, self.s, t) / 2 * b * (b - b1))
        return np.exp(lnA - b / b1 * dt * self.R[i])

def bond_option(P, a, s, model, n, T, Tb, cpn, K, american, sub=1):
    """Call, quoted strike K, on a semiannual bond maturing at Tb. Returns tree and values.
    sub = steps of the fine bond tree per option step (lognormal model only)."""
    ct = np.arange(.5, Tb + 1e-9, .5); cf = np.full(len(ct), cpn / 2); cf[-1] += 100
    dt = T / n; t = Tree(P, a, s, dt * (n + 1), n + 1, model); bp = [None] * (n + 1)
    if model == "normal":
        bp = [sum(c * t.bond(i, u) for u, c in zip(ct, cf) if u > i * dt + 1e-9)
              for i in range(n + 1)]
    else:                                                     # roll the bond back numerically
        f = Tree(P, a, s, Tb, round(Tb / dt * sub), model)
        cs = {round(u / f.dt): c for u, c in zip(ct, cf)}
        assert all(abs(k * f.dt - u) < 1e-9 for k, u in zip(cs, ct)), "align coupon dates"
        v = np.full(len(f.Q[-1]), cf[-1])
        for i in range(f.n - 1, -1, -1):
            v = f.back(v, i)
            if i <= n * sub and i % sub == 0:
                o = np.ones(len(f.Q[i + sub]))
                for q in range(i + sub - 1, i - 1, -1): o = f.back(o, q)
                k = i // sub                                  # match nodes on the dt-period rate
                bp[k] = np.exp(np.interp(np.log(t.R[k]), np.log(-np.log(o) / dt), np.log(v)))
            if i in cs: v = v + cs[i]
    acc = [cpn * ((i * dt + 1e-9) % .5) for i in range(n + 1)]
    vals = [np.maximum(bp[n] - K - acc[n], 0)]
    for i in range(n - 1, -1, -1):
        v = t.back(vals[0], i)
        vals.insert(0, np.maximum(v, bp[i] - K - acc[i]) if american else v)
    return t, vals

# ---------- LGM engine for payer swaptions into a swap ending at year E (Section 9.2) ----------
class LGM:
    def __init__(self, P, a, K, E): self.P, self.a, self.K, self.E = P, a, K, E
    def H(self, T): return self.E - T if self.a == 0 else (exp(-self.a*T) - exp(-self.a*self.E)) / self.a
    def legs(self, Te):
        return [(Te, 1.0)] + [(u, -self.K - (u == self.E)) for u in range(Te + 1, self.E + 1)]
    def swap(self, Te, z, m):                                 # value / P(t,E)
        return sum(c * self.P(u) / self.P(self.E) * np.exp(self.H(u)*m - self.H(u)**2 * z/2)
                   for u, c in self.legs(Te))
    def euro(self, Te, z):
        y = brentq(lambda y: self.swap(Te, z, y * sqrt(z)), -9, 9)
        return sum(c * self.P(u) * N(self.H(u) * sqrt(z) - y) for u, c in self.legs(Te))
    def bermudan(self, zs):                                   # zs = {exercise year: zeta}
        g = np.linspace(-9, 9, 1201); W = None
        for Te, z in sorted(zs.items(), reverse=True):
            m = g * sqrt(z); ex = np.maximum(self.swap(Te, z, m), 0)
            if W is not None:
                dv = sqrt(z1 - z); h = (m1[1] - m1[0]) / dv
                ex = np.maximum(ex, [W @ norm.pdf((m1 - x) / dv) * h for x in m])
            W, m1, z1 = ex, m, z
        return self.P(self.E) * (W @ norm.pdf(g)) * (g[1] - g[0])
def zeta(a, s, t): return s * s * (t if a == 0 else (exp(2 * a * t) - 1) / (2 * a))

# ---------- two-factor model and irregular-grid tree (Sections 9.7-9.9) ----------
class G2:                                   # r = x + y + phi (Sections 9.7 and 9.9)
    def __init__(self, P, a, b, sx, sy, rho): self.P, self.k, self.s, self.rho = P, (a, b), (sx, sy), rho
    @classmethod
    def from_hw2(cls, P, a, b, s1, s2, rho):                  # Hull's (r, u) parameters, a != b
        q = s2 / (a - b); sx = sqrt(s1*s1 + q*q - 2 * rho * s1 * q)
        return cls(P, a, b, sx, abs(q), (rho * s1 - q) * np.sign(q) / sx)
    def cov(self, T):                                         # Var x(T), Var y(T), Cov(x(T), y(T))
        (a, b), (p, q) = self.k, self.s
        return V(a, p, T), V(b, q, T), self.rho * p * q * B(a + b, T)
    def W(self, tau):                                         # variance of the integral of x + y
        (a, b), (p, q) = self.k, self.s; A, C = B(a, tau), B(b, tau)
        own = lambda k, s, D: s*s / k**2 * (tau - D - k * D*D / 2)
        return (own(a, p, A) + own(b, q, C)
                + 2 * self.rho * p * q / (a * b) * (tau - A - C + B(a + b, tau)))
    def bond(self, t, T, x, y):
        (a, b), P, W = self.k, self.P, self.W
        return P(T) / P(t) * np.exp((W(T - t) - W(T) + W(t)) / 2 - B(a, T - t) * x - B(b, T - t) * y)
    def fwd_corr(self, u, v):                                 # local correlation of dF(t,t+u), dF(t,t+v)
        L = np.array([[s * exp(-k * m) for k, s in zip(self.k, self.s)] for m in (u, v)])
        C = L @ np.array([[1, self.rho], [self.rho, 1]]) @ L.T
        return C[0, 1] / sqrt(C[0, 0] * C[1, 1])
    def sigP(self, T, S):                                     # sd of ln P(T,S)
        A, C = (B(k, S - T) for k in self.k); vx, vy, c = self.cov(T)
        return np.sqrt(A*A*vx + C*C*vy + 2*A*C*c)
    def coupon_call(self, T, S, c, K, n=400):                 # exact: Jamshidian in y, given x
        S, c = np.asarray(S, float), np.asarray(c, float)
        vx, vy, cxy = self.cov(T); A, C = (B(k, S - T) for k in self.k)
        f = c * self.P(S) / self.P(T) * np.exp(-self.sigP(T, S)**2 / 2); s = sqrt(vy - cxy**2 / vx)
        z, w = np.polynomial.legendre.leggauss(n); z, w = 8 * z, 8 * w * norm.pdf(8 * z); tot = 0
        for zi, wi in zip(z, w):
            x = zi * sqrt(vx); m = cxy / vx * x; g = f * np.exp(-A * x)
            d = (brentq(lambda y: g @ np.exp(-C * y) - K, -3, 3) - m) / s
            tot += wi * (g * np.exp(-C * m + (C * s)**2 / 2) @ N(d + C * s) - K * N(d))
        return self.P(T) * tot
    def zero_calls(self, T, S, c, Ks):                        # sum of options on the pieces
        sp = self.sigP(T, np.asarray(S, float)); F = np.asarray(c) * self.P(np.asarray(S, float))
        h = np.log(F / (self.P(T) * Ks)) / sp + sp / 2
        return np.sum(F * N(h) - Ks * self.P(T) * N(h - sp))
    def split(self, T, S, c, K):                              # strikes giving the smallest such sum
        S = np.asarray(S, float); sp = self.sigP(T, S); f = np.asarray(c) * self.P(S) / self.P(T)
        ks = lambda z: f * np.exp(-sp * sp / 2 + sp * z)
        return ks(brentq(lambda z: ks(z).sum() - K, -30, 30))

def var_tree(P, a, s, ts):
    """Stage 1 + Stage 2 on arbitrary dates ts (ts[0] = 0). Returns per-step (R, Q) and min probability."""
    dt = np.diff(ts); h = s * np.sqrt(3 * dt); j, q, h0 = np.array([0]), np.array([1.0]), 0.0
    out, pmin = [], 1.0
    for i, d in enumerate(dt):
        x = j * h0; al = (log(q @ np.exp(-x * d)) - log(P(ts[i + 1]))) / d; R = al + x
        out.append((R, q)); M = x * (1 - a * d) / h[i]; k = np.rint(M).astype(int); e = M - k
        pr = {1: 1/6 + (e*e + e)/2, 0: 2/3 - e*e, -1: 1/6 + (e*e - e)/2}
        pmin = min(pmin, *(p.min() for p in pr.values()))
        lo = k.min() - 1; j = np.arange(lo, k.max() + 2); nq = np.zeros(len(j))
        for m, p in pr.items(): np.add.at(nq, k + m - lo, q * p * np.exp(-R * d))
        q, h0 = nq, h[i]
    return out, q, pmin

if __name__ == "__main__":
    def check(name, x, target, tol):
        assert np.all(np.abs(np.asarray(x) - np.asarray(target)) <= tol), (name, x, target)
        print("ok ", name)

    P = flat(.05)
    check("2.2 bond prices", [bond_x(P, a, .01, 1, 5, .01) for a in (0, .1)], [.7860, .7918], 5e-5)
    z1 = curve([.5, 1, 1.5, 2, 2.5, 3], [.0343, .03824, .04183, .04512, .04812, .05086])
    t = Tree(z1, .1, .01, 3, 3)
    check("Fig 32.7 rates", 100 * t.R[2][::-1], [9.716, 7.984, 6.252, 4.520, 2.788], 6e-4)
    check("Fig 32.7 Q", t.Q[2][::-1], [.0182, .1998, .4736, .2033, .0189], 5e-5)
    check("Q32.11", 100 * t.Q[2].sum(), 91.37, .005)
    b = Tree(z1, .22, .25, 1.5, 3, "lognormal")
    check("Fig 32.8 rates", 100 * b.R[2][::-1], [8.803, 6.481, 4.772, 3.513, 2.587], 6e-4)
    check("Q32.12", 100 * b.Q[3].sum(), 93.92, .005)

    days = np.array([3, 31, 62, 94, 185, 367, 731, 1096, 1461, 1826, 2194, 2558, 2922, 3287, 3653])
    z2 = curve(days / 365, np.array([5.01772, 4.98284, 4.97234, 4.96157, 4.99058, 5.09389, 5.79733,
               6.30595, 6.73464, 6.94816, 7.08807, 7.27527, 7.30852, 7.39790, 7.49015]) / 100)
    check("Ex 32.1 analytic", zero_option(z2, .1, .01, 3, 9, 63, 100, -1), 1.8093, 5e-5)
    for n, v in ((10, 1.8658), (100, 1.8144), (500, 1.8093)):
        t = Tree(z2, .1, .01, 3 * (n + 1) / n, n + 1)
        check(f"Ex 32.1 tree, {n} steps", t.Q[n] @ np.maximum(63 - 100 * t.bond(n, 9), 0), v, 6e-5)

    P = vasicek(.1, .08, .015, .05)
    check("Q32.3-4", [zero_option(P, .1, .015, 1, 3, 87, 100, k) for k in (1, -1)], [2.59, .14], .005)
    P = vasicek(.05, .08, .015, .06); bond = ([2.5, 3], [2.5, 102.5], 99)
    check("Q32.5-6", [coupon_option(P, .05, .015, 2.1, *bond, k) for k in (1, -1)], [.815, .464], 5e-4)
    check("Q32.7", zero_option(flat(.1), .08, .01, 1, 5, 68, 100), .439, 5e-4)
    check("Q32.8", coupon_option(flat(2 * log(1.03)), .05, .015, 2.1, *bond), .945, 5e-4)
    check("Q32.9", Tree(flat(.1), .05, .015, 3, 3).alpha, [.1, .10011, .10043], 5e-6)

    P = curve([.5, 1, 2, 3, 4, 5], [.045, .05, .055, .058, .061, .063])
    for model, lo, hi, vol in (("normal", .005, .03, .0112), ("lognormal", .05, .4, .1845)):
        f = lambda s, am: bond_option(P, .05, s, model, 10, 1, 5, 6, 100, am)
        s = brentq(lambda s: f(s, False)[1][0][0] - .5, lo, hi); t, v = f(s, True)
        check(f"Q32.15 {model}", [s / vol, v[0][0]], [1, .595], [.002, 5e-4])
        if model == "normal":
            q = np.array([1.0])
            for i in range(10): q = t.forward(q, i)
            check("Q32.15d (x 1e9)", 1e9 * q[t.R[10] < 0].sum(), 8.3, .05)
        else:
            check("Q32.15e", v[9][8], .2789, 5e-5)
    for K, l, m in ((95, 5.58, 5.51), (100, 2.44, 2.52), (105, .70, .89)):
        check(f"Q32.16 K={K}", [bond_option(flat(.05), .05, s, md, 99, 1.5, 10, 5, K, True)[1][0][0]
              for md, s in (("lognormal", .2), ("normal", .01))], [l, m], .0055)
    check("Q32.17, 100 steps", [bond_option(z2, .05, s, md, 100, 2, 5, 7, 100, am)[1][0][0]
          for am in (False, True) for md, s in (("normal", .01), ("lognormal", .15))],
          [.4698, .5502, .9864, 1.0435], 6e-5)
    check("Q32.17 analytic", coupon_option(z2, .05, .01, 2, np.arange(2.5, 5.1, .5),
          [3.5] * 5 + [103.5], 100), .4686, 5e-5)

    # Section 7.4: calibration to hypothetical normal volatilities; Section 9.2 cross-check
    P, K = flat(.04), exp(.04) - 1
    mkt = {T: sum(P(u) for u in range(T + 1, 11)) * (.0070 + .0002 * T) * sqrt(T / (2 * np.pi))
           for T in range(5, 10)}
    err = lambda p: [1e4 * (LGM(P, p[0], K, 10).euro(T, zeta(p[0], p[1], T)) - mkt[T]) for T in mkt]
    check("7.4 LM fit", least_squares(err, [.03, .01], method="lm", x_scale=[.01, .001]).x,
          [.200, .0183], [5e-4, 5e-5])
    for a, v in ((0, 297.9), (.03, 302.9), (.05, 306.3), (.1, 314.8)):
        g = LGM(P, a, K, 10)
        zs = {T: brentq(lambda z: g.euro(T, z) - mkt[T], 1e-7, 1) for T in mkt}
        check(f"7.4 Bermudan, a={a}", 1e4 * g.bermudan(zs), v, .06)
    g = LGM(P, .05, K, 10)
    check("Two European pricers", g.euro(5, zeta(.05, .01, 5)),
          coupon_option(P, .05, .01, 5, range(6, 11), [K] * 4 + [1 + K], 1, -1), 1e-10)
    check("9.2 Bermudan", 1e4 * g.bermudan({T: zeta(.05, .01, T) for T in mkt}), 304.2, .06)

    # ---- Section 9.6: theta, A and B on a sloped curve, by quadrature ----
    a, s, t, T, r = .1, .015, 3.0, 11.0, .07                  # F(0,t) = 6% - 3% exp(-0.4t)
    F = lambda t: .06 - .03 * exp(-.4 * t)
    P = lambda t: np.exp(-(.06 * t - .03 * B(.4, t)))
    theta = lambda t: .012 * exp(-.4 * t) + a * F(t) + s*s / (2*a) * (1 - exp(-2*a*t))
    lnA = (-quad(lambda u: theta(u) * B(a, T - u), t, T, epsabs=1e-13)[0]
           + s*s / 2 * quad(lambda u: B(a, T - u)**2, t, T, epsabs=1e-13)[0])
    fwd = lambda u: F(u) + exp(-a * (u - t)) * (r - F(t) + V(a, s, t) * B(a, u - t))
    closed = bond_x(P, a, s, t, T, r - F(t))
    check("9.6 route (a), PDE", exp(lnA - B(a, T - t) * r), closed, 1e-11)
    check("9.6 route (b), forward rates", exp(-quad(fwd, t, T, epsabs=1e-13)[0]), closed, 1e-11)
    check("9.6 mean of r solves the SDE", exp(-a*t) * F(0) + quad(lambda u: exp(-a*(t-u)) * theta(u), 0, t)[0],
          F(t) + s*s / 2 * B(a, t)**2, 1e-11)

    # ---- Section 9.8: positivity, and an irregular time grid ----
    low = 1.0
    for h in np.linspace(.0005, 1.63, 3000):                  # h = a * dt
        J = ceil(.184 / h); j = np.arange(-J, J + 1); e = j * (1 - h) - np.clip(j, 1 - J, J - 1)
        low = min(low, (2/3 - e*e).min(), (1/6 + (e*e - np.abs(e)) / 2).min())
    assert low > 0; print("ok  9.8 constant step: smallest probability", round(low, 5))
    for n, v in ((20, 1.8454), (60, 1.8164), (200, 1.8100)):
        w = np.where(np.arange(n) % 2, 1., 2.) * np.linspace(.5, 1.5, n)
        ts = np.concatenate([[0], 3 * np.cumsum(w) / w.sum()]); d = 1.3 * (ts[-1] - ts[-2])
        cols, q, low = var_tree(z2, .1, .01, np.append(ts, 3 + d)); R, Q = cols[n]
        b, b1 = B(.1, 6), B(.1, d)
        bond9 = np.exp(log(z2(9) / z2(3)) - b / b1 * log(z2(3 + d) / z2(3))
                       - V(.1, .01, 3) / 2 * b * (b - b1) - b / b1 * d * R)
        check(f"9.8 irregular grid, {n} steps", Q @ np.maximum(63 - 100 * bond9, 0), v, 6e-5)
        check("    curve fit", [c[1].sum() for c in cols] + [q.sum()], z2(np.append(ts, 3 + d)), 1e-13)
        assert low >= 1/24 - 1e-12

    # ---- Section 9.9: G2++ ----
    P = flat(.05); g = G2.from_hw2(P, 1, .1, .01, .0165, .6)
    check("9.9 Hull -> G2++", [*g.s, g.rho], [.0147, .0183, -.839], 5e-5 * np.array([1, 1, 10]))
    k2 = lambda m: .0165 * (exp(-.1 * m) - exp(-m)) / .9      # Section 4 loadings, Hull's form
    for m in (0, 2, 7):
        v2 = lambda p, q, rho, x, y: (p*x)**2 + (q*y)**2 + 2 * rho * p*x * q*y
        check(f"    forward variance, {m}y", v2(*g.s, g.rho, exp(-m), exp(-.1 * m)),
              (.01 * exp(-m))**2 + k2(m)**2 + 1.2 * .01 * exp(-m) * k2(m), 1e-15)
    check("9.9 one-factor limit", G2(P, .1, .5, .01, 1e-10, 0).bond(1, 5, .01, 0),
          bond_x(P, .1, .01, 1, 5, .01 + .5 * (.01 * B(.1, 1))**2), 1e-10)
    g = G2(P, .5, .05, .012, .012, -.7); (a, b), (p, q) = g.k, g.s
    t, T, x, y, h = 2., 9., .01, -.02, 1e-3; f = lambda i=0, j=0, k=0: g.bond(t + i*h, T, x + j*h, y + k*h)
    phi = .05 + .5 * ((p * B(a, t))**2 + (q * B(b, t))**2) + g.rho * p * q * B(a, t) * B(b, t)
    pde = ((f(1) - f(-1)) - a*x * (f(0, 1) - f(0, -1)) - b*y * (f(0, 0, 1) - f(0, 0, -1))) / (2*h) \
        + (p*p * (f(0, 1) - 2*f() + f(0, -1)) + q*q * (f(0, 0, 1) - 2*f() + f(0, 0, -1))) / (2*h*h) \
        + g.rho * p*q * (f(0, 1, 1) - f(0, 1, -1) - f(0, -1, 1) + f(0, -1, -1)) / (4*h*h) - (x + y + phi) * f()
    check("9.9 bond price solves the PDE", pde, 0, 1e-6)
    check("9.9 correlations", [g.fwd_corr(*m) for m in ((.25, 2), (.25, 10), (2, 5), (2, 10), (5, 10))],
          [.793, .513, .954, .930, .997], 5e-4)
    for T, two, one in ((1, 11.85, .70), (5, 13.09, 5.19)):   # option on R(10y) - R(2y)
        vx, vy, c = g.cov(T); L = np.array([[B(k, m) / m for k in g.k] for m in (2, 10)])
        M = L @ np.array([[vx, c], [c, vy]]) @ L.T; s2, s10 = np.sqrt(np.diag(M))
        a1 = brentq(lambda a: B(a, 10) / 10 / (B(a, 2) / 2) - s10 / s2, 1e-6, 3)
        sg = s2 / (B(a1, 2) / 2) / sqrt(V(a1, 1, T))          # one-factor fit to both rate volatilities
        sd1 = abs(B(a1, 10) / 10 - B(a1, 2) / 2) * sqrt(V(a1, sg, T))
        sd2 = sqrt(s2**2 + s10**2 - 2 * M[0, 1]); u = 1e4 * P(T) / sqrt(2 * np.pi)
        check(f"9.9 spread option, {T}y", [u * sd2, u * sd1], [two, one], 6e-3)

    # ---- Section 9.7: exact two-factor coupon-bond option against the decomposition ----
    for T, S, c, ex, up in ((5, range(6, 11), [.05]*4 + [1.05], 263.34, 263.47),
                            (1, range(2, 12), [.05]*9 + [1.05], 244.45, 245.15),
                            (1, range(2, 32), [.05]*29 + [1.05], 382.45, 383.79),
                            (1, [1.5, 11], [.8, .2], 47.31, 49.21)):
        S = np.array(list(S), float); K = np.array(c) @ P(S) / P(T); ks = g.split(T, S, c, K)
        e, sm = 1e4 * g.coupon_call(T, S, c, K), 1e4 * g.zero_calls(T, S, c, ks)
        check(f"9.7 {len(S)} cash flows, T={T}", [e, sm], [ex, up], 6e-3); assert sm > e
        assert g.zero_calls(T, S, c, ks * (1 + .002 * (S - S.mean()) / S)
                            / ((ks * (1 + .002 * (S - S.mean()) / S)).sum() / K)) * 1e4 > sm
    w = np.linspace(-8, 8, 801); X, Y = np.meshgrid(w, w); vx, vy, cxy = g.cov(1); rh = cxy / sqrt(vx * vy)
    pc = [ci * P(u) / P(1) * np.exp(-g.sigP(1, u)**2 / 2 - B(a, u - 1) * sqrt(vx) * X
          - B(b, u - 1) * sqrt(vy) * (rh * X + sqrt(1 - rh**2) * Y)) for u, ci in zip(S, c)]
    wt = norm.pdf(X) * norm.pdf(Y) * .02**2
    check("9.7 brute-force grid", [1e4 * P(1) * (np.maximum(z, 0) * wt).sum() for z in
          (sum(pc) - K, pc[0] - ks[0])], [e, 1e4 * g.zero_calls(1, S[:1], c[:1], ks[:1])], .01)
    x = .015; f0 = np.array(c) * P(S) / P(1) * np.exp(-g.sigP(1, S)**2 / 2 - B(a, S - 1) * x)
    y = brentq(lambda y: f0 @ np.exp(-B(b, S - 1) * y) - K, -1, 1)
    check("9.7 one state", [100 * y, *(1e4 * (f0 * np.exp(-B(b, S - 1) * y) - ks))], [-.68, -26.4, 26.4], .05)

    # ---- Section 9.10: negative rates ----
    P = flat(-.005); hw = Tree(P, .05, .006, 5 + 1/24, 121)
    check("9.10 Hull-White fits a negative curve", hw.Q[120].sum(), P(5), 1e-12)
    try: Tree(P, .05, .2, 5, 20, "lognormal"); failed = False
    except ValueError: failed = True
    assert failed; print("ok  9.10 Black-Karasinski has no solution on a negative curve")
    opt = lambda t, K, w: 1e4 * (t.Q[120] @ np.maximum(w * (t.R[120] - K), 0)); atm = opt(hw, -.005, 1)
    bk = lambda s, sh: Tree(P, .05, s, 5 + 1/24, 121, "lognormal", sh)
    check("9.10 Hull-White options", [atm, opt(hw, -.01, -1), opt(hw, .02, 1)], [48.7, 27.3, .8], .11)
    for sh, sg, fl, cp in ((.02, .4155, 19.6, 10.8), (.1, .0633, 26.1, 1.7)):
        s = brentq(lambda s: opt(bk(s, sh), -.005, 1) - atm, .9 * sg, 1.1 * sg, xtol=1e-5); t = bk(s, sh)
        check(f"9.10 shifted BK, s={sh}", [100 * s, opt(t, -.01, -1), opt(t, .02, 1)], [100 * sg, fl, cp], .11)
    assert opt(bk(6, .0075), -.005, -1) < 1e4 * P(5) * .0025 < atm and opt(bk(2, .0075), -.005, 1) < 1e4 * P(5) * .0025 < atm
    check("9.10 Black volatilities", [2 * norm.ppf((1 + .006 * sqrt(5 / (2*np.pi)) / F) / 2) / sqrt(5)
          for F in (.05, .03, .02, .01, .0075, .006)], [.12, .20, .31, .65, .95, 1.44], .0055)
    print("All checks passed.")
```

---

## 12. Formula Sheet, Pitfalls & Mastery Checklist

### 12.1 Formula Sheet

| Topic | Formula |
|---|---|
| Ho–Lee | $dr=\theta dt+\sigma dz$, $\;\theta=F_t(0,t)+\sigma^2t$ |
| Hull–White | $dr=(\theta-ar)dt+\sigma dz$, $\;\theta=F_t+aF+\frac{\sigma^2}{2a}(1-e^{-2at})$ |
| Black–Karasinski | $d\ln r=(\theta-a\ln r)dt+\sigma dz$ |
| BDT reversion rate | $a(t)=-\sigma'(t)/\sigma(t)$ |
| Mean of $r(t)$ | $\alpha(t)=F(0,t)+\frac{\sigma^2}{2a^2}(1-e^{-at})^2$ |
| Variance of $r(t)$ | $V(t)=\sigma^2(1-e^{-2at})/2a$ |
| Bond price | $\frac{P(0,T)}{P(0,t)}\exp\{-B[r-F(0,t)]-\frac12VB^2\}$, $\;B=(1-e^{-a(T-t)})/a$ |
| Option on a zero | $LP(0,s)N(h)-KP(0,T)N(h-\sigma_P)$, $\;\sigma_P=B(T,s)\sqrt{V(T)}$ |
| Coupon bond option | Find $r^*$; sum options with strikes $c_iP(T,s_i;r^*)$ |
| Forward rate volatility | $\sigma e^{-a(T-t)}$ |
| Tree spacing | $\Delta R=\sigma\sqrt{3\Delta t}$ |
| Switch level | $j_{\max}$ = smallest integer $>0.184/(a\Delta t)$ |
| Probabilities, all branchings | $\frac16+\frac12(e^2+e)$, $\;\frac23-e^2$, $\;\frac16+\frac12(e^2-e)$, $\;e=j(1-a\Delta t)-k$ |
| Shift (normal) | $\alpha_m=[\ln\sum_jQ_{m,j}e^{-j\Delta R\Delta t}-\ln P_{m+1}]/\Delta t$ |
| Bond from tree rate | $\hat Ae^{-\hat BR}$, $\;\hat B=B(t,T)\Delta t/B(t,t+\Delta t)$ |
| Calibration | $\min\sum(U_i-V_i)^2$ + penalties |
| Forward rate given $r(t)$ | $f(t,u)=F(0,u)+e^{-a(u-t)}[r-F(0,t)+V(t)B(t,u)]$ |
| Variable steps | $\Delta R_i=\sigma\sqrt{3\Delta t_i}$, middle branch to the nearest node; then $p_u,p_d\ge\frac1{24}$, $\;p_m\ge\frac5{12}$ |
| G2++ | $r=x+y+\varphi$; $\;\sigma_y=\sigma_2/(a-b)$, $\;\sigma_x^2=\sigma_1^2+\sigma_y^2-2\bar\rho\sigma_1\sigma_y$ $(a>b)$ |
| G2++ bond price | $\frac{P(0,T)}{P(0,t)}\exp\{\frac12[W(T-t)-W(T)+W(t)]-B_ax-B_by\}$ |
| Bachelier call | $P(0,T)[(F-K)N(d)+\sigma_N\sqrt T\,N'(d)]$, $\;d=(F-K)/(\sigma_N\sqrt T)$ |

### 12.2 Common Pitfalls

1. **Using the tree rate $R$ as $r$** in (32.6). Use (32.15). The error in Example 32.1 is around 10%.
2. **Confusing the two meanings of $\sigma$:** absolute in normal models, proportional in lognormal models.
3. **Discounting at the initial rate** throughout a tree. Every node has its own rate.
4. **Rounding $0.184/(a\Delta t)$ to the nearest integer.** Take the smallest integer *above* it.
5. **Stopping the yield curve at the tree's last date.** The rates at the final nodes need $P(0,T+\Delta t)$.
6. **Including coupons paid before the option matures** in the decomposition or in parity.
7. **Forgetting accrued interest** when the strike is a quoted price.
8. **Using the coupon-bond decomposition** with a two-factor model or an American option.
9. **Assuming $\alpha(t)=F(0,t)$.** The mean of $r$ is above the forward rate.
10. **Comparing models with uncalibrated parameters.**
11. **Overfitting with $\sigma(t)$.** A perfect fit today can imply an implausible volatility structure tomorrow.
12. **Hedging only the model's one factor.**
13. **Pricing a curve spread option with one factor.** It forces the correlation between rates to $+1$.
14. **Mixing up the two $\rho$'s** of the two-factor model. Hull's $\bar\rho$ and the G2++ $\rho$ can have opposite signs.
15. **Using a constant $j_{\max}$ on a non-uniform time grid.** Send the middle branch to the nearest node instead.
16. **Quoting a shifted-lognormal $\sigma$ without its shift.** The number means nothing alone.

### 12.3 Mastery Checklist

Before moving to **Chapter 33 (Modeling Forward Rates)**, make sure you can do each of these without notes:

- [ ] Explain "input versus output" and why it forces a time-dependent drift.
- [ ] Write the Ho–Lee, Hull–White, BDT and Black–Karasinski processes, and give one strength and one weakness of each.
- [ ] Derive $\alpha(t)$ and $\theta(t)$ for Hull–White by matching $P(0,T)$.
- [ ] Interpret $\sigma_P$ as sensitivity times standard deviation.
- [ ] Prove the coupon-bond decomposition and say why it fails with two factors.
- [ ] Sketch Figure 32.3 for all three models.
- [ ] Derive the branching probabilities and the constants 0.184 and 0.816.
- [ ] Build Figures 32.6 and 32.7 by hand, including $\alpha_1$ and $Q_{2,1}$.
- [ ] Say what changes when $f(r)=\ln r$.
- [ ] Prove (32.15)–(32.17) and explain why they are needed.
- [ ] Check early exercise at a node of Figure 32.9 with accrued interest.
- [ ] Choose calibrating instruments for a Bermudan swaption.
- [ ] Explain how two models can match every European swaption and still disagree on a Bermudan.
- [ ] Explain outside-model hedging with an example.
- [ ] Derive $A(t,T)$ from the PDE and again from forward rates.
- [ ] State Jamshidian's theorem with its assumptions, and exhibit a two-factor state in which it fails.
- [ ] Prove that all three branching probabilities are positive, for constant and variable steps.
- [ ] Convert Hull's two-factor parameters to G2++ and explain why a hump needs $\rho<0$.
- [ ] Show that Black–Karasinski cannot fit a curve with a negative forward rate.
