# Chapter 21: Basic Numerical Procedures — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 21 (pp. 470–513)

> **Chapter Thesis:** When no formula exists, a derivative is still a discounted risk-neutral expectation, or equivalently the solution of a differential equation. **Trees** and **finite differences** work *backward* from maturity, so they handle early exercise but struggle with path dependence and many variables. **Monte Carlo** works *forward*, so it handles path dependence and many variables but struggles with early exercise. Most of the craft lies in controlling the error: control variates, variance reduction and stable grids.

---

## Table of Contents

1. [Big Picture: Three Methods, One Principle](#1-big-picture-three-methods-one-principle)
2. [Section 21.1 — Binomial Trees](#2-section-211--binomial-trees)
3. [Section 21.2 — Indices, Currencies, and Futures](#3-section-212--indices-currencies-and-futures)
4. [Section 21.3 — Dividend-Paying Stocks and the Control Variate](#4-section-213--dividend-paying-stocks-and-the-control-variate)
5. [Section 21.4 — Alternative Trees](#5-section-214--alternative-trees)
6. [Section 21.5 — Time-Dependent Parameters](#6-section-215--time-dependent-parameters)
7. [Section 21.6 — Monte Carlo Simulation](#7-section-216--monte-carlo-simulation)
8. [Section 21.7 — Variance Reduction](#8-section-217--variance-reduction)
9. [Section 21.8 — Finite Difference Methods](#9-section-218--finite-difference-methods)
10. [Advanced Quantitative Extensions & Practitioner Topics](#10-advanced-quantitative-extensions--practitioner-topics)
    - 10.1 Longstaff–Schwartz · 10.2 Optimal control variate · 10.3 Discretisation bias
    - 10.4 Von Neumann and CFL stability, Crank–Nicolson, Rannacher
    - 10.5 Monte Carlo Greeks: bumping, pathwise, likelihood ratio
    - 10.6 American options as an LCP: PSOR and Brennan–Schwartz
    - 10.7 Choosing a method
    - 10.8 Quasi-Monte Carlo, Brownian bridge and PCA
    - 10.9 Discrete dividends: escrowed tree against Vellekoop–Nieuwenhuis
11. [Complete Worked Solutions to All Practice Questions (21.1–21.30)](#11-complete-worked-solutions-to-all-practice-questions-2112130)
12. [Python Toolkit](#12-python-toolkit)
13. [Formula Sheet, Pitfalls & Mastery Checklist](#13-formula-sheet-pitfalls--mastery-checklist)

**Conventions.** Rates are continuously compounded. $q$ is the yield on the underlying, $\Delta t$ the time step, $f$ an option value, $N(\cdot)$ the standard normal CDF and $\epsilon$ a standard normal draw. *Converged* values average CRR trees with 4,000 and 4,001 steps. Equation tags (21.x) are Hull's own numbers; tags (10.x) are local to Section 10. DerivaGem was not run for this guide; "DerivaGem" figures are Hull's, and all other figures come from the Python toolkit in Section 12.

**The running example** (Example 21.1): American put, $S_0=K=50$, $r=10\%$, $q=0$, $\sigma=40\%$, $T=5$ months. Its converged value is $\mathbf{4.284}$, and the European version is worth $\mathbf{4.076}$ (BSM).

---

## 1. Big Picture: Three Methods, One Principle

```
                 Risk-neutral valuation
                /                      \
   f = e^{-rT} E[payoff]        f_t + (r-q)S f_S + ½σ²S² f_SS = rf
        |            \                      |
   Monte Carlo       Trees  <---------> Finite differences
   (forward)       (backward)           (backward)
                        explicit method = trinomial tree
```

| | Tree | Monte Carlo | Finite differences |
|---|---|---|---|
| Direction | Backward | Forward | Backward |
| Early exercise | Natural | Hard (Section 10.1) | Natural |
| Path-dependent payoff | Hard | Natural | Hard |
| Cost as variables are added | Exponential | About linear | Exponential |
| Main error | $\Delta t$ too large | Sampling noise, $1/\sqrt M$ | $\Delta t$, $\Delta S$, instability |
| Error estimate supplied? | No | **Yes** (standard error) | No |
| Best for | American options, one variable | Three or more variables, exotic payoffs | American options, many strikes or spots at once |

**The rule of thumb.** *Does the holder decide something?* Work backward. *Does the payoff remember the path, or are there three or more variables?* Work forward. *Both?* You need the extensions in Hull's Chapter 27.

### 1.1 Map of Hull's Figures, Tables and Equations

| Hull section | Figures and tables | Equations | Examples | Here |
|---|---|---|---|---|
| 21.1 Binomial trees | Fig. 21.1 (one step), 21.2 (four-step tree), 21.3 (American put), 21.4 (convergence) | 21.1–21.10 | 21.1, 21.2 | Section 2 |
| 21.2 Indices, currencies, futures | Fig. 21.5 (futures call), 21.6 (currency put) | 21.7 with new $q$ | 21.3, 21.4 | Section 3 |
| 21.3 Dividends; control variate | Fig. 21.7 (known yield), 21.8 (dollar dividend), 21.9 ($S^*$ tree), 21.10 (European version of Fig. 21.3) | – | 21.5 | Section 4 |
| 21.4 Alternative trees | Fig. 21.11 (equal probabilities), 21.12 (trinomial) | – | 21.6 | Section 5 |
| 21.5 Time-dependent parameters | – | 21.11, 21.12 | – | Section 6 |
| 21.6 Monte Carlo | Fig. 21.13 (darts); Tables 21.1, 21.2, 21.3 | 21.13–21.19 | 21.7, 21.8, 21.9 | Section 7 |
| 21.7 Variance reduction | Fig. 21.14 (Sobol' points) | 21.20 | – | Section 8 |
| 21.8 Finite differences | Fig. 21.15 (grid), 21.16 (implicit and explicit), 21.17 (trinomial view), 21.18 (hopscotch); Tables 21.4, 21.5 | 21.21–21.39 | 21.10, 21.11 | Section 9 |

Three numbers that are easy to misquote: **Cholesky sampling is (21.19)**, the **implicit scheme is (21.27)** and the **explicit scheme is (21.34)**.

---

## 2. Section 21.1 — Binomial Trees

### 2.1 Choosing $p$, $u$ and $d$

Figure 21.1 shows one step: $S$ moves to $Su$ with probability $p$ or to $Sd$ with probability $1-p$. Three unknowns need three conditions.

**Mean.** The asset pays a yield $q$, so its price must grow at $r-q$:

$$e^{(r-q)\Delta t}=pu+(1-p)d\tag{21.1}$$

**Variance.** The variance of the return over $\Delta t$ is $\sigma^2\Delta t$:

$$pu^2+(1-p)d^2-e^{2(r-q)\Delta t}=\sigma^2\Delta t\tag{21.2}$$

**Symmetry** (Cox, Ross and Rubinstein, 1979):

$$u=1/d\tag{21.3}$$

Multiplying (21.1) by $(u+d)$ gives $e^{(r-q)\Delta t}(u+d)=pu^2+(1-p)d^2+ud$, so (21.2) becomes

$$e^{(r-q)\Delta t}(u+d)-ud-e^{2(r-q)\Delta t}=\sigma^2\Delta t$$

Ignoring terms of higher order than $\Delta t$, the solution is

$$\boxed{p=\frac{a-d}{u-d},\qquad u=e^{\sigma\sqrt{\Delta t}},\qquad d=e^{-\sigma\sqrt{\Delta t}},\qquad a=e^{(r-q)\Delta t}}\tag{21.4–21.7}$$

**Check (footnote 4).** To order $\Delta t$, $u+d=2+\sigma^2\Delta t$, $a=1+(r-q)\Delta t$ and $a^2=1+2(r-q)\Delta t$. The left side is

$$\left[1+(r-q)\Delta t\right]\left(2+\sigma^2\Delta t\right)-1-1-2(r-q)\Delta t=\sigma^2\Delta t\quad\checkmark$$

The mean is matched *exactly*. The variance is matched only to order $\Delta t$.

### 2.2 The Algorithm

Figure 21.2 shows the full tree for four steps. Node $(i,j)$ is reached after $i$ steps, $j$ of them up. Its price is $S_0u^jd^{i-j}$. Because $ud=1$ the tree recombines, so step $i$ has $i+1$ nodes rather than $2^i$.

**Terminal values:** $f_{N,j}=\max(K-S_0u^jd^{N-j},0)$ for a put.

**Backward step:**

$$\boxed{f_{i,j}=\max\left\{K-S_0u^jd^{i-j},\;e^{-r\Delta t}\left[p\,f_{i+1,j+1}+(1-p)f_{i+1,j}\right]\right\}}$$

For a call, replace the first term by $S_0u^jd^{i-j}-K$. For a European option, drop it.

> **Why one comparison per node is enough.** The value stored at a later node already includes the best exercise decision there. So $f_{i,j}$ reflects exercise at time $i\Delta t$ *and at every later time*.

### 2.3 Example 21.1 — American Put, Five Steps

$\Delta t=1/12$, $u=1.1224$, $d=0.8909$, $a=1.0084$, $p=0.5073$, $1-p=0.4927$, discount factor $0.9917$.

This is **Figure 21.3**. Each cell shows *stock price / option value*. An asterisk marks early exercise.

| Ups minus downs | 0 | 1 month | 2 months | 3 months | 4 months | 5 months |
|---:|---:|---:|---:|---:|---:|---:|
| +5 | | | | | | 89.07 / 0 |
| +4 | | | | | 79.35 / 0 | |
| +3 | | | | 70.70 / 0 | | 70.70 / 0 |
| +2 | | | 62.99 / 0.64 | | 62.99 / 0 | |
| +1 | | 56.12 / 2.16 | | 56.12 / 1.30 | | 56.12 / 0 |
| 0 | **50.00 / 4.49** | | 50.00 / 3.77 | | 50.00 / 2.66 | |
| −1 | | 44.55 / 6.96 | | 44.55 / 6.38 | | 44.55 / 5.45 |
| −2 | | | 39.69 / 10.36 | | 39.69 / 10.31* | |
| −3 | | | | 35.36 / 14.64* | | 35.36 / 14.64 |
| −4 | | | | | 31.50 / 18.50* | |
| −5 | | | | | | 28.07 / 21.93 |

**Three nodes explain everything.**

| Node | Price | Continuation | Exercise | Decision |
|---|---:|---|---:|---|
| E (4 months) | 50.00 | $(0.5073\times0+0.4927\times5.45)e^{-0.10\times0.0833}=2.66$ | 0 | Hold |
| A (4 months) | 39.69 | $(0.5073\times5.45+0.4927\times14.64)e^{-0.10\times0.0833}=9.90$ | 10.31 | **Exercise** |
| B (2 months) | 39.69 | $(0.5073\times6.38+0.4927\times14.64)e^{-0.10\times0.0833}=10.36$ | 10.31 | Hold |

Nodes A and B have the *same* stock price but different decisions. With more time left, the option to wait is worth more, so the critical price for a put rises toward $K$ as maturity approaches.

### 2.4 Convergence

| Steps | 5 | 30 | 50 | 100 | 500 | Converged |
|---|---:|---:|---:|---:|---:|---:|
| Value | 4.488 | 4.263 | 4.272 | 4.278 | 4.283 | **4.284** |

Figure 21.4 shows a sawtooth, not a smooth approach. For this at-the-money option, odd step counts are too high and even ones too low:

| Steps | 2 | 3 | 4 | 5 | 10 | 11 | 20 | 21 | 50 | 51 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Error | −0.295 | +0.360 | −0.146 | +0.204 | −0.064 | +0.099 | −0.032 | +0.052 | −0.012 | +0.022 |

*Practical trick:* average the prices from $N$ and $N+1$ steps. For 50 and 51 steps the average error is only $+0.005$.

### 2.5 Greeks From the Tree

$$\Delta=\frac{f_{1,1}-f_{1,0}}{S_0u-S_0d}\tag{21.8}$$

$$\Gamma=\frac{\dfrac{f_{2,2}-f_{2,1}}{S_0u^2-S_0}-\dfrac{f_{2,1}-f_{2,0}}{S_0-S_0d^2}}{h},\qquad h=\tfrac12\left(S_0u^2-S_0d^2\right)\tag{21.9}$$

$$\Theta=\frac{f_{2,1}-f_{0,0}}{2\Delta t}\tag{21.10}$$

$$\mathcal V=\frac{f^*-f}{\Delta\sigma}\quad\text{(rebuild the tree with volatility }\sigma+\Delta\sigma\text{, keeping the same number of steps)}$$

- Delta is really measured at time $\Delta t$ and gamma at time $2\Delta t$. In practice both are used as time-zero estimates.
- Theta uses step 2 because that is the first time the stock price is back at $S_0$.
- **Footnote 5's refinement:** start the tree at $-2\Delta t$. Time zero then has three nodes, and delta and gamma are measured at the right date.

**Example 21.2** (five steps):

$$\Delta=\frac{2.16-6.96}{56.12-44.55}=\mathbf{-0.41}$$

$$\Gamma=\frac{\dfrac{0.64-3.77}{62.99-50.00}-\dfrac{3.77-10.36}{50.00-39.69}}{11.65}=\mathbf{0.03}$$

$$\Theta=\frac{3.77-4.49}{0.1667}=\mathbf{-4.3}\text{ per year}=-0.012\text{ per calendar day}$$

| | Delta | Gamma | Theta (per day) | Vega (per 1%) | Rho (per 1%) |
|---|---:|---:|---:|---:|---:|
| 5 steps | −0.415 | 0.034 | −0.0118 | – | – |
| 50 steps | −0.415 | 0.034 | −0.0117 | 0.123 | −0.072 |

> **Why keep the same number of steps for vega?** The sawtooth error is nearly the same in both trees, so it cancels in $f^*-f$. If you change $N$ as well, you are mostly measuring the sawtooth.

---

## 3. Section 21.2 — Indices, Currencies, and Futures

One tree serves every asset. Only the yield $q$ in $a=e^{(r-q)\Delta t}$ changes.

| Underlying | Set $q$ equal to | Growth factor $a$ |
|---|---|---|
| Non-dividend-paying stock | 0 | $e^{r\Delta t}$ |
| Stock index | Dividend yield $q$ | $e^{(r-q)\Delta t}$ |
| Currency | Foreign rate $r_f$ | $e^{(r-r_f)\Delta t}$ |
| Futures contract | Domestic rate $r$ | $1$ |

Discounting always uses $r$, even for futures.

Example 21.6 (Figure 21.11) is a second currency option. Hull places it in Section 21.4 because it uses the equal-probability tree; see Section 5.1.

### 3.1 Example 21.3 — American Call on Index Futures (Figure 21.5)

$F_0=K=300$, $r=8\%$, $\sigma=30\%$, $T=4$ months, four steps: $u=1.0905$, $d=0.9170$, $a=1$, $p=0.4784$, discount factor 0.9934.

| Step | Futures price / option value, highest node first |
|---|---|
| 4 | 424.19 / 124.19; 356.73 / 56.73; 300 / 0; 252.29 / 0; 212.17 / 0 |
| 3 | 389.00 / **89.00***; 327.14 / **27.14***; 275.11 / 0; 231.36 / 0 |
| 2 | 356.73 / **56.73***; 300 / 12.90; 252.29 / 0 |
| 1 | 327.14 / 33.64; 275.11 / 6.13 |
| 0 | 300 / **19.16** |

At 389.00, holding is worth only 88.41 against 89.00 from exercise. Exercising delivers cash now, while a deep in-the-money futures position has no carry to lose. With 50 and 100 steps the value is 20.18 and 20.22.

### 3.2 Example 21.4 — American Put on a Currency (Figure 21.6)

$S_0=1.61$, $K=1.60$, $r=8\%$, $r_f=9\%$, $\sigma=12\%$, $T=1$, four steps: $a=e^{(0.08-0.09)\times0.25}=0.9975$, $u=1.0618$, $d=0.9418$, $p=0.4642$.

| Step | Exchange rate / option value, highest node first |
|---|---|
| 4 | 2.0467 / 0; 1.8153 / 0; 1.6100 / 0; 1.4279 / 0.1721; 1.2665 / 0.3335 |
| 3 | 1.9275 / 0; 1.7096 / 0; 1.5162 / 0.0904; 1.3448 / **0.2552*** |
| 2 | 1.8153 / 0; 1.6100 / 0.0475; 1.4279 / 0.1752 |
| 1 | 1.7096 / 0.0249; 1.5162 / 0.1136 |
| 0 | 1.6100 / **0.0710** |

With 50 or 100 steps the value is 0.0738. Early exercise adds little here (the European option is worth 0.0733), because the currency given up earns *more* than the dollars received.

---

## 4. Section 21.3 — Dividend-Paying Stocks and the Control Variate

"Dividend" means the fall in the stock price on the ex-dividend date.

### 4.1 Three Ways to Model Dividends

| Assumption | Node prices | Recombines? |
|---|---|---|
| Continuous yield $q$ | $S_0u^jd^{i-j}$, with $q$ in $a$ | Yes |
| Known **percentage** $\delta$ on a date (Figure 21.7) | $S_0u^jd^{i-j}$ before, $S_0(1-\delta)u^jd^{i-j}$ after | **Yes** |
| Known **dollar** amount $D$, constant volatility of $S$ (Figure 21.8) | $S_0u^jd^{i-j}-D$, then each splits | **No** |

With several percentage dividends, use $S_0(1-\delta_i)u^jd^{i-j}$, where $\delta_i$ is the total yield for all ex-dividend dates up to $i\Delta t$.

**Why a dollar dividend breaks the tree (Figure 21.8).** A percentage cut multiplies every node by the same factor, so ratios between nodes survive. Subtracting $D$ does not preserve ratios. After the dividend, up-then-down from different nodes no longer meets:

$$(S_0u-D)d=S_0-Dd\quad\ne\quad(S_0d-D)u=S_0-Du$$

If the ex-date falls between $k\Delta t$ and $(k+1)\Delta t$, step $k+m$ has $m(k+2)$ nodes instead of $k+m+1$. With $k=10$ and $m=20$ that is 240 rather than 31, and further dividends multiply the problem.

### 4.2 The Fix: Model $S^*$

Split the stock into a risky part $S^*$ and the riskless present value of its dividends (Section 15.12):

$$S^*=\begin{cases}S-De^{-r(\tau-i\Delta t)}&i\Delta t\le\tau\\S&i\Delta t>\tau\end{cases}$$

1. Compute $S_0^*=S_0-De^{-r\tau}$.
2. Build an ordinary CRR tree for $S^*$ using its volatility $\sigma^*$. It recombines.
3. Add back the present value of remaining dividends at each node to get $S$:

$$S=S_0^*u^jd^{i-j}+De^{-r(\tau-i\Delta t)}\;(i\Delta t<\tau),\qquad S=S_0^*u^jd^{i-j}\;(i\Delta t>\tau)$$

4. Value the option as usual, testing exercise against $S$, **not** $S^*$.

The approach also keeps American and European prices consistent, since European options are valued the same way in Section 15.12. In practice volatilities are implied using this same model, so they already are $\sigma^*$ (footnote 6).

### 4.3 Example 21.5

$S_0=52$, $K=50$, $r=10\%$, $\sigma=40\%$, $T=5$ months, dividend $\$2.06$ in 3½ months.

$$\text{PV}(D)=2.06e^{-0.10\times0.2917}=2.00,\qquad S_0^*=50.00$$

So the tree for $S^*$ is exactly the tree of Example 21.1. Adding back the dividend gives **Figure 21.9**:

| Step | PV of dividend | Stock price / option value, highest node first |
|---|---:|---|
| 0 | 2.00 | 52.00 / **4.44** |
| 1 | 2.02 | 58.14 / 2.16; 46.56 / 6.86 |
| 2 | 2.03 | 65.02 / 0.64; 52.03 / 3.77; 41.72 / 10.16 |
| 3 | 2.05 | 72.75 / 0; 58.17 / 1.30; 46.60 / 6.38; 37.41 / **14.22** |
| 4 | – | 79.35 / 0; 62.99 / 0; 50.00 / 2.66; 39.69 / 10.31*; 31.50 / 18.50* |

Compare with Example 21.1. At the lowest step-3 node, immediate exercise is now worth only $50-37.41=12.59$, so it pays to **wait for the stock to go ex-dividend**. In Example 21.1 the same node was exercised for 14.64. Dividends delay put exercise.

> **A detail that matters in code.** With 50 or 100 steps, one node date falls exactly on the ex-date. If the holder may exercise at the ex-dividend price there, the tree gives 4.208 and 4.214, Hull's DerivaGem figures. If that node uses the cum-dividend price, it gives 4.202 and 4.212. A put is best exercised just *after* the ex-date, a call just *before*.

The $S^*$ model is convenient, but it has real flaws. Section 10.9 sets them out and compares it with the Vellekoop–Nieuwenhuis tree on this example.

### 4.4 The Control Variate Technique

Use the *same tree* for the American option ($f_A$) and the matching European option ($f_E$). The European error is known, because BSM gives its true price. Assume the American error is the same:

$$\boxed{f_A+(f_{\text{BSM}}-f_E)}$$

**Applied to Example 21.1:** $f_A=4.49$, $f_E=4.32$ (Figure 21.10), $f_{\text{BSM}}=4.08$.

$$4.49+(4.08-4.32)=\mathbf{4.25}$$

The error falls from $+0.20$ to $-0.04$.

**Figure 21.10** is the European tree behind $f_E$. It has the same prices and probabilities as Figure 21.3, but no exercise test:

| Step | European option value, highest node first | Where Figure 21.3 differs |
|---|---|---|
| 5 | 0; 0; 0; 5.45; 14.64; 21.93 | – |
| 4 | 0; 0; 2.66; 9.90; 18.08 | 10.31; 18.50 (exercised) |
| 3 | 0; 1.30; 6.18; 13.81 | 6.38; 14.64 (exercised) |
| 2 | 0.64; 3.67; 9.86 | 3.77; 10.36 |
| 1 | 2.11; 6.66 | 2.16; 6.96 |
| 0 | **4.32** | **4.49** |

In symbols, $f_A^{\text{CV}}=f_A^{\text{tree}}+\left(f_E^{\text{BSM}}-f_E^{\text{tree}}\right)$.

**Another way to read it:** the tree is trusted only for the early-exercise premium, $4.49-4.32=0.17$, which is added to the exact European price.

> **How reliable is it?** The technique assumes *equal* errors, and that is not always true. For the running example:
>
> | Steps | American error | European error | Error after control variate |
> |---:|---:|---:|---:|
> | 5 | +0.204 | +0.243 | **−0.039** |
> | 10 | −0.064 | −0.126 | +0.061 |
> | 21 | +0.052 | +0.057 | **−0.005** |
> | 50 | −0.012 | −0.025 | +0.013 |
> | 51 | +0.022 | +0.023 | **−0.002** |
>
> For *odd* step counts the errors nearly match and the improvement is dramatic. For *even* counts the European error is about twice the American one, so the correction overshoots and nothing is gained. In Question 21.13 the control variate actually makes the estimate worse.

---

## 5. Section 21.4 — Alternative Trees

### 5.1 Equal-Probability (Jarrow–Rudd) Binomial Tree

Match the mean $(r-q-\sigma^2/2)\Delta t$ and standard deviation $\sigma\sqrt{\Delta t}$ of the change in $\ln S$ with $p=0.5$:

$$u=e^{(r-q-\sigma^2/2)\Delta t+\sigma\sqrt{\Delta t}},\qquad d=e^{(r-q-\sigma^2/2)\Delta t-\sigma\sqrt{\Delta t}}$$

| | CRR | Equal probability |
|---|---|---|
| Probabilities | Can be negative if $\sigma<\lvert(r-q)\sqrt{\Delta t}\rvert$ (footnote 8) | Always 0.5 |
| Centre of the tree | Stays at $S_0$ | Drifts |
| Delta, gamma, theta | Direct | Less straightforward |

**Example 21.6.** American call on a currency: $S_0=0.79$, $K=0.795$, $r=6\%$, $r_f=10\%$, $\sigma=4\%$, $T=0.75$, three steps.

$$u=e^{(0.06-0.10-0.0016/2)0.25+0.04\sqrt{0.25}}=1.0098,\qquad d=0.9703$$

**Figure 21.11:**

| Step | Exchange rate / option value |
|---|---|
| 3 | 0.8136 / 0.0186; 0.7817 / 0; 0.7510 / 0; 0.7216 / 0 |
| 2 | 0.8056 / **0.0106***; 0.7740 / 0; 0.7437 / 0 |
| 1 | 0.7978 / 0.0052; 0.7665 / 0 |
| 0 | 0.7900 / **0.0026** |

At 0.8056, holding is worth 0.0091, less than 0.0106. With 500 steps the value is 0.0033, so three steps is far from converged.

### 5.2 Trinomial Trees (Figure 21.12)

From each node the price moves to $Su$, $S$ or $Sd$. Step $i$ has $2i+1$ nodes, against $i+1$ in a binomial tree.

$$u=e^{\sigma\sqrt{3\Delta t}},\qquad d=1/u,\qquad m=1$$

$$\boxed{p_u=\sqrt{\frac{\Delta t}{12\sigma^2}}\left(r-q-\frac{\sigma^2}2\right)+\frac16,\qquad p_m=\frac23,\qquad p_d=-\sqrt{\frac{\Delta t}{12\sigma^2}}\left(r-q-\frac{\sigma^2}2\right)+\frac16}$$

The continuation value is $e^{-r\Delta t}(p_uf_u+p_mf_m+p_df_d)$. Question 21.27 proves that the moments match.

| Steps | 5 | 10 | 50 | 100 | 500 |
|---|---:|---:|---:|---:|---:|
| Running example, trinomial | 4.009 | 4.159 | 4.260 | 4.272 | 4.282 |

Here the trinomial values approach 4.284 steadily from below. The method is equivalent to the explicit finite difference method (Figure 21.17; Sections 9.4 and 9.5).

**Adaptive mesh** (Figlewski and Gao, 1999). Graft a fine tree onto a coarse one only where it matters. For a regular American option that is near the strike at maturity, where the payoff has a kink.

---

## 6. Section 21.5 — Time-Dependent Parameters

### 6.1 Interest Rates and Yields: Easy

Between $t$ and $t+\Delta t$ use the forward rate $f(t)$ and the forward yield $g(t)$:

$$a=e^{[f(t)-g(t)]\Delta t}\tag{21.11}$$

$$p=\frac{e^{[f(t)-g(t)]\Delta t}-d}{u-d},\qquad1-p=\frac{u-e^{[f(t)-g(t)]\Delta t}}{u-d}\tag{21.12}$$

Since $u$ and $d$ do not contain $a$, **the geometry is unchanged**. Only the probabilities vary from step to step. Discount each step at $f(t)$. Question 21.19 is an example.

### 6.2 Volatility: Vary the Step Length

A changing $\sigma$ would change $u$ and $d$, and the tree would not recombine. Instead, stretch time so that every step carries the *same variance*. With $\sigma(t)$ the volatility for maturity $t$ and $V=\sigma(T)^2T$, choose the end $t_i$ of step $i$ so that

$$\boxed{\sigma(t_i)^2\,t_i=\frac{iV}N,\qquad u=e^{\sqrt{V/N}},\qquad d=1/u}$$

**Illustrative example.** Implied volatility is 20% for 6 months and 25% for 1 year. Assume total variance is linear between 0, 6 months and 1 year, and take $N=4$.

- Total variance: $0.20^2\times0.5=0.0200$ at 6 months, $V=0.25^2=0.0625$ at 1 year. Each step carries $0.015625$.
- Variance accrues at 0.040 a year in the first half and $(0.0625-0.0200)/0.5=0.085$ in the second.

| Step $i$ | Target $iV/N$ | $t_i$ | Length |
|---:|---:|---:|---:|
| 1 | 0.015625 | $0.015625/0.040=0.391$ | 0.391 |
| 2 | 0.031250 | $0.5+0.01125/0.085=0.632$ | 0.242 |
| 3 | 0.046875 | $0.5+0.026875/0.085=0.816$ | 0.184 |
| 4 | 0.062500 | $1.000$ | 0.184 |

$u=e^{0.125}=1.1331$ everywhere. Steps are **short when volatility is high**. Each $p$ and discount factor uses its own step length:

$$a_i=e^{[f(t)-g(t)]\Delta t_i},\qquad p_i=\frac{a_i-d}{u-d},\qquad\text{discount factor}=e^{-f(t)\Delta t_i}$$

### 6.3 Trinomial Trees: Keep the Grid, Vary the Probabilities

*(Extension.)* A trinomial tree has a spare degree of freedom, so it can absorb a changing volatility **without changing the time step**. Fix the spacing in $Z=\ln S$ once, using the highest volatility:

$$\Delta Z=\sigma_{\max}\sqrt{3\Delta t}$$

In step $i$, with forward rate $r_i$, forward yield $q_i$ and forward volatility $\sigma_i$, write $\nu_i=r_i-q_i-\sigma_i^2/2$. Matching the mean and the second moment gives

$$(p_u-p_d)\Delta Z=\nu_i\Delta t,\qquad(p_u+p_d)\Delta Z^2=\sigma_i^2\Delta t+\nu_i^2\Delta t^2$$

$$\boxed{p_{u,d}^{(i)}=\frac12\left[\frac{\sigma_i^2\Delta t+\nu_i^2\Delta t^2}{\Delta Z^2}\pm\frac{\nu_i\Delta t}{\Delta Z}\right],\qquad p_m^{(i)}=1-\frac{\sigma_i^2\Delta t+\nu_i^2\Delta t^2}{\Delta Z^2}}$$

The geometry never changes. A quiet period simply has a larger middle probability. Because $\sigma_i\le\sigma_{\max}$, the middle probability stays near $\tfrac23$ or above. Dropping $\nu_i^2\Delta t^2$ and setting $\sigma_i=\sigma_{\max}$ gives Hull's constant-parameter formulas.

**Numbers.** Use the volatility term structure of Section 6.2: forward volatility 20% in the first half-year and $\sqrt{0.085}=29.15\%$ in the second. Let the forward rate be 3%, then 5%. Take $S_0=K=50$, $q=0$, $T=1$. With 100 steps:

| Period | $p_u$ | $p_m$ | $p_d$ |
|---|---:|---:|---:|
| First half (20%) | 0.0794 | 0.8431 | 0.0774 |
| Second half (29.15%) | 0.1674 | 0.6667 | 0.1659 |

| Put | 10 steps | 100 steps | 1,000 steps | Check |
|---|---:|---:|---:|---|
| European | 3.774 | 3.940 | 3.956 | **3.958**: BSM with average rate 4% and volatility 25% |
| American | 3.946 | 4.117 | 4.133 | **4.135**: binomial tree with the variable steps of Section 6.2 |

| | Variable $\Delta t_i$ (Section 6.2) | Variable probabilities (Section 6.3) |
|---|---|---|
| Time grid | Uneven | Even, so cash flow and exercise dates are easy to place |
| Middle branch needed | No | Yes |
| Risk | Dates fall between steps | A negative $p_m$ if $\Delta Z$ is set too small |

---

## 7. Section 21.6 — Monte Carlo Simulation

### 7.1 The Idea: Business Snapshot 21.1

Throw darts at the unit square of **Figure 21.13**, which contains a circle of radius 0.5. The circle's area is $\pi/4$, so four times the proportion of hits estimates $\pi$. In Excel, score 4 if

$$(\texttt{RAND()}-0.5)^2+(\texttt{RAND()}-0.5)^2<0.5^2$$

and 0 otherwise, then average. Hull's 100 darts give a mean of 3.04 and a standard deviation of 1.69.

*(Theory: the score has mean $\pi$ and standard deviation $\sqrt{\pi(4-\pi)}=1.64$.)*

**Table 21.1** — sample spreadsheet for Business Snapshot 21.1:

| Row | A: `=RAND()` | B: `=RAND()` | C: score | Distance² from centre |
|---:|---:|---:|---:|---:|
| 1 | 0.207 | 0.690 | 4 | 0.122 |
| 2 | 0.271 | 0.520 | 4 | 0.053 |
| 3 | 0.007 | 0.221 | 0 | 0.321 |
| ⋮ | ⋮ | ⋮ | ⋮ | |
| 100 | 0.198 | 0.403 | 4 | 0.101 |
| 102 | | Mean | **3.04** | |
| 103 | | SD | **1.69** | |

The last column is added here. The score is 4 when it is below 0.25.

### 7.2 The Valuation Recipe

1. Sample a random path for $S$ in a **risk-neutral** world.
2. Calculate the payoff.
3. Repeat many times.
4. Average the payoffs.
5. Discount at the risk-free rate.

Step 5 assumes constant interest rates. If rates are random, each payoff must be discounted along its own path *before* averaging.

### 7.3 Simulating the Path

Risk-neutral process, with $\hat\mu=r-q$ for an asset yielding $q$:

$$dS=\hat\mu S\,dt+\sigma S\,dz\tag{21.13}$$

**Euler version:**

$$S(t+\Delta t)-S(t)=\hat\mu S(t)\Delta t+\sigma S(t)\epsilon\sqrt{\Delta t}\tag{21.14}$$

**Log version**, from Itô's lemma:

$$d\ln S=\left(\hat\mu-\frac{\sigma^2}2\right)dt+\sigma\,dz\tag{21.15}$$

$$\boxed{S(t+\Delta t)=S(t)\exp\left[\left(\hat\mu-\frac{\sigma^2}2\right)\Delta t+\sigma\epsilon\sqrt{\Delta t}\right]}\tag{21.16}$$

With constant parameters this is exact for *any* step length, so a payoff that depends only on $S_T$ needs a single draw:

$$S(T)=S(0)\exp\left[\left(\hat\mu-\frac{\sigma^2}2\right)T+\sigma\epsilon\sqrt T\right]\tag{21.17}$$

Equation (21.14) is exact only as $\Delta t\to0$. Section 10.3 measures its bias.

### 7.4 Business Snapshot 21.2 — Checking BSM

$S_0=K=50$, $r=5\%$, $\sigma=30\%$, $T=0.5$. The BSM call price is $4.817$. Each spreadsheet row samples (21.17) with `NORMSINV(RAND())` and records $e^{-rT}\max(S_T-K,0)$. Hull's 1,000 trials give a mean of 4.98 and a standard deviation of 7.68. (The true standard deviation of the discounted payoff is 7.42.)

**Table 21.2** — Monte Carlo check of Black–Scholes–Merton:

| Row | A: $S_T$ | B: discounted payoff | Check: $e^{-0.025}\max(A-50,0)$ |
|---:|---:|---:|---:|
| 1 | 45.95 | 0 | 0 |
| 2 | 54.49 | 4.38 | 4.38 |
| 3 | 50.09 | 0.09 | 0.09 |
| 4 | 47.46 | 0 | 0 |
| 5 | 44.93 | 0 | 0 |
| ⋮ | ⋮ | ⋮ | |
| 1000 | 68.27 | 17.82 | 17.82 |
| 1002 | Mean | **4.98** | |
| 1003 | SD | **7.68** | |

The same sheet holds $d_1=0.2239$, $d_2=0.0118$ and the BSM price 4.817.

### 7.5 Strengths and Weaknesses

| Strengths | Weaknesses |
|---|---|
| Path-dependent payoffs | Slow: error falls only as $1/\sqrt M$ |
| Payoffs at several dates | Early exercise is hard |
| Any stochastic process | Greeks need care |
| Several correlated variables | |
| Gives its own standard error | |

### 7.6 Several Variables and Correlated Samples

$$\theta_i(t+\Delta t)-\theta_i(t)=\hat m_i\theta_i(t)\Delta t+s_i\theta_i(t)\epsilon_i\sqrt{\Delta t}\tag{21.18}$$

where $\epsilon_i$ and $\epsilon_k$ have correlation $\rho_{ik}$.

**Two variables.** From independent $x_1,x_2$:

$$\epsilon_1=x_1,\qquad\epsilon_2=\rho x_1+x_2\sqrt{1-\rho^2}$$

*Check:* $\text{var}(\epsilon_2)=\rho^2+(1-\rho^2)=1$ and $\text{cov}(\epsilon_1,\epsilon_2)=\rho$. ✓

**$n$ variables: Cholesky decomposition.** Set

$$\epsilon_1=\alpha_{11}x_1,\quad\epsilon_2=\alpha_{21}x_1+\alpha_{22}x_2,\quad\epsilon_3=\alpha_{31}x_1+\alpha_{32}x_2+\alpha_{33}x_3,\;\ldots\tag{21.19}$$

Solve row by row so that each row has unit length and its product with row $j$ equals $\rho_{ij}$:

$$\alpha_{11}=1;\quad\alpha_{21}\alpha_{11}=\rho_{21};\quad\alpha_{21}^2+\alpha_{22}^2=1;\quad\alpha_{31}\alpha_{11}=\rho_{31};\quad\alpha_{31}\alpha_{21}+\alpha_{32}\alpha_{22}=\rho_{32};\;\ldots$$

In matrix form $AA^{\mathsf T}=R$ with $A$ lower triangular. If a square root of a negative number appears, the correlation matrix is **internally inconsistent** (footnote 16).

**Illustrative numbers:** $\rho_{12}=0.5$, $\rho_{13}=0.3$, $\rho_{23}=0.6$.

$$\epsilon_1=x_1,\quad\epsilon_2=0.5x_1+0.866x_2,\quad\epsilon_3=0.3x_1+0.520x_2+0.800x_3$$

### 7.7 Number of Trials

With sample mean $\mu$ and standard deviation $\omega$ of the $M$ discounted payoffs:

$$\boxed{\text{standard error}=\frac\omega{\sqrt M},\qquad\mu-\frac{1.96\,\omega}{\sqrt M}<f<\mu+\frac{1.96\,\omega}{\sqrt M}}$$

Double the accuracy: 4 times the trials. Ten times the accuracy: 100 times the trials.

| | Mean | $\omega$ | $M$ | Standard error | 95% interval | Truth |
|---|---:|---:|---:|---:|---|---:|
| Example 21.7 ($\pi$) | 3.04 | 1.69 | 100 | 0.169 | 2.71 to 3.37 | 3.142 ✓ |
| Example 21.8 (call) | 4.98 | 7.68 | 1,000 | 0.24 | 4.51 to 5.45 | 4.817 ✓ |

**Planning.** For a one-cent standard error on the call you need $M=(7.42/0.01)^2\approx551{,}000$ trials.

### 7.8 Sampling Through a Tree

Instead of sampling the process, sample paths through a binomial tree. At each node draw a uniform random number. If the up probability is 0.6, a draw below 0.4 means down and above 0.4 means up.

**Example 21.9.** An Asian option pays $\max(S_{\text{ave}}-50,0)$ on the tree of Figure 21.3, where the average includes the first and last prices. **Table 21.3** shows ten trials:

| Trial | Path | Average | Payoff |
|---:|---|---:|---:|
| 1 | UUUUD | 64.98 | 14.98 |
| 2 | UUUDD | 59.82 | 9.82 |
| 3 | DDDUU | 42.31 | 0 |
| 4 | UUUUU | 68.04 | 18.04 |
| 5 | UUDDU | 55.22 | 5.22 |
| 6 | UDUUD | 55.22 | 5.22 |
| 7 | DDUDD | 42.31 | 0 |
| 8 | UUDDU | 55.22 | 5.22 |
| 9 | UUUDU | 62.25 | 12.25 |
| 10 | DDUUD | 45.56 | 0 |
| | | **Mean** | **7.08** |

Value $=7.08e^{-0.1\times5/12}=\mathbf{6.79}$.

**How far off is it?** This tree has only $2^5=32$ paths, so the exact answer can be enumerated: $\mathbf{3.39}$. Ten trials gave twice that. The standard error is 1.96, so the 95% interval (2.94 to 10.64) does contain 3.39. Never quote a simulation without its standard error.

### 7.9 Greeks

Bump the parameter and revalue:

$$\frac{\hat f^*-\hat f}{\Delta x}$$

Use the **same random numbers, time steps and number of trials** for both. The two errors are then highly correlated and cancel. For the call of Section 7.4 (true delta 0.5886), with 100,000 trials and $\Delta S=0.5$:

| Method | Estimate | Standard error |
|---|---:|---:|
| Different random numbers | 0.563 | 0.067 |
| Same random numbers | 0.598 | 0.0019 |
| Same, central bump ($S\pm0.5$) | 0.5885 | 0.0019 |

Common random numbers cut the error 36-fold, equivalent to about 1,300 times as many trials. The remaining error in row 2 is *bias*: a one-sided bump measures delta at $S+0.25$.

---

## 8. Section 21.7 — Variance Reduction

The standard error is $\omega/\sqrt M$. Raising $M$ is expensive, so lower $\omega$ instead.

### 8.1 The Techniques

**(1) Antithetic variables.** For each set of draws $\epsilon$, also use $-\epsilon$, and average the pair:

$$\bar f=\frac{f_1+f_2}2,\qquad\text{standard error}=\frac{\bar\omega}{\sqrt M}\quad(M=\text{number of pairs})$$

*Why it works.* If the two values have correlation $\rho$, then $\bar\omega=\omega\sqrt{(1+\rho)/2}$. It beats $2M$ independent trials whenever $\rho<0$, which holds for payoffs that are monotonic in $\epsilon$. For the call $\rho=-0.42$, so $\bar\omega=7.42\sqrt{0.29}=4.00$. For a payoff symmetric in $\epsilon$, $\rho=+1$ and the second value is wasted.

> **Do not** compute the standard error from the $2M$ individual values. They are not independent. Use the $M$ pair averages.

**(2) Control variate.** Simulate $A$ (wanted) and a similar $B$ (known price $f_B$) with the same random numbers:

$$\boxed{f_A=f_A^*-f_B^*+f_B}\tag{21.20}$$

Hull and White (1987) used it for a stochastic volatility option, with the constant volatility option as $B$. Section 10.2 derives the optimal weight.

**(3) Importance sampling.** Sample only where the payoff is positive. If $q$ is the known probability that $S_T>K$, sample from $G=F/q$ (the distribution conditional on $S_T>K$) and multiply the average discounted payoff by $q$.

*Example (illustrative):* a call with $K=80$ on the asset of Section 7.4 is worth 0.0858, and only $q=1.38\%$ of paths pay off. Implementation: draw $U$ uniform and set $\epsilon=N^{-1}(1-qU)$. The standard deviation per trial falls from 1.017 to 0.083, a **variance reduction of about 148 times**.

**(4) Stratified sampling.** Split the distribution into $n$ equally likely intervals and take one representative value from each:

$$N^{-1}\left(\frac{i-0.5}n\right),\quad i=1,\ldots,n$$

For $n=4$: $N^{-1}(0.125)$, $N^{-1}(0.375)$, $N^{-1}(0.625)$, $N^{-1}(0.875)$, or $\mp1.150$ and $\mp0.319$.

**(5) Moment matching** (quadratic resampling). Rescale the draws to have exactly mean 0 and standard deviation 1:

$$\epsilon_i^*=\frac{\epsilon_i-m}s$$

All samples must be stored. Antithetic sampling already matches every odd moment, so combine the two and match the second (and perhaps fourth) moment. The adjusted draws are no longer independent, so the usual standard error formula does not apply.

**(6) Quasi-random (low-discrepancy) sequences.** Each new point fills a gap left by earlier ones, as **Figure 21.14** shows for the first 1,024 points of a two-dimensional Sobol' sequence. The error can fall like $1/M$ instead of $1/\sqrt M$. The name is a misnomer: the sequence is **deterministic** (footnote 19). Unlike stratified sampling, the number of points need not be fixed in advance.

All three classical constructions start from the **van der Corput radical inverse**. Write $n$ in base $b$ and reflect the digits about the decimal point:

$$n=\sum_{k\ge0}a_kb^k\quad\Longrightarrow\quad\phi_b(n)=\sum_{k\ge0}a_kb^{-k-1}$$

In base 2, $n=1,\ldots,8$ gives $\tfrac12,\tfrac14,\tfrac34,\tfrac18,\tfrac58,\tfrac38,\tfrac78,\tfrac1{16}$. For example $6=110_2$ becomes $0.011_2=\tfrac38$. Each point lands in a gap.

*Halton.* Use a different prime base in each dimension:

$$x_n=\left(\phi_2(n),\phi_3(n),\phi_5(n),\ldots,\phi_{b_d}(n)\right)$$

The first four points in two dimensions are $(\tfrac12,\tfrac13)$, $(\tfrac14,\tfrac23)$, $(\tfrac34,\tfrac19)$, $(\tfrac18,\tfrac49)$. It is very easy to code. The weakness is that dimension 40 uses base 173, which needs 173 points for one pass through the interval, so high dimensions show strong correlation patterns.

*Sobol'.* Use base 2 in **every** dimension and make dimensions differ by scrambling the bits. Each dimension has a primitive polynomial over the integers modulo 2,

$$x^s+c_1x^{s-1}+\cdots+c_{s-1}x+1$$

and odd starting integers $m_1,\ldots,m_s$ with $m_k<2^k$. Later ones follow from ($\oplus$ is bitwise exclusive-or)

$$m_k=2c_1m_{k-1}\oplus2^2c_2m_{k-2}\oplus\cdots\oplus2^{s-1}c_{s-1}m_{k-s+1}\oplus2^sm_{k-s}\oplus m_{k-s}$$

The **direction numbers** are $v_k=m_k/2^k$. With the bits $g_1,g_2,\ldots$ (lowest first) of the Gray code $n\oplus\lfloor n/2\rfloor$, the point is $x_n=g_1v_1\oplus g_2v_2\oplus\cdots$ Successive points differ by a single exclusive-or, so generation is extremely fast.

| Dimension | Polynomial | $m_1,m_2,m_3,m_4,m_5$ | Points $n=1,\ldots,7$ |
|---:|---|---|---|
| 1 | – | 1, 1, 1, 1, 1 | 0.5, 0.75, 0.25, 0.375, 0.875, 0.625, 0.125 |
| 2 | $x+1$ | 1, 3, 5, 15, 17 | 0.5, 0.25, 0.75, 0.375, 0.875, 0.125, 0.625 |
| 3 | $x^2+x+1$ | 1, 3, 3, 9, 29 | 0.5, 0.25, 0.75, 0.625, 0.125, 0.875, 0.375 |

These were coded from the recursion and agree with SciPy's generator. Use $2^m$ points, because the sequence is balanced in blocks of that size.

*Faure.* Use **one** prime base $p\ge d$ (the smallest such) for all $d$ dimensions. Dimension 1 is $\phi_p(n)$. Dimension $i$ first multiplies the digit vector by the $(i-1)$th power of the Pascal matrix, modulo $p$:

$$a_j^{(i)}=\sum_{k\ge j}\binom kj(i-1)^{k-j}a_k\pmod p,\qquad x_n^{(i)}=\sum_{j\ge0}a_j^{(i)}p^{-j-1}$$

With $d=p=3$, the points $n=3,4,5$ are $\tfrac19(1,4,7)$, $\tfrac19(4,7,1)$ and $\tfrac19(7,1,4)$: the dimensions are permutations of each other. The base is much smaller than Halton's largest prime (41 against 173 in 40 dimensions).

| | Halton | Sobol' | Faure |
|---|---|---|---|
| Base | $i$th prime in dimension $i$ | 2 everywhere | Smallest prime $\ge d$ |
| What separates dimensions | The base | Primitive polynomial and direction numbers | Power of the Pascal matrix |
| Natural sample size | None | $2^m$ | $p^m$ |
| Speed | Moderate | Fastest | Slower |
| High dimensions | Poor unless scrambled | Best in practice with good direction numbers | Uniform theory, slow start |

**Using them.** (i) Convert to normals with $N^{-1}(x)$, **not** Box–Muller pairs or rejection, which disturb the structure. (ii) Skip or scramble the point $(0,\ldots,0)$, since $N^{-1}(0)=-\infty$. (iii) The points are not independent, so $\omega/\sqrt M$ is **not** a valid standard error. Repeat with several independent random scramblings and use the spread. Section 10.8 explains the theory and how to keep the gain for long paths.

### 8.2 A Measured Comparison

The call of Section 7.4 (true value 4.817), 1,000 payoff evaluations per run, 4,000 runs:

| Method | Typical error (RMSE) | Crude trials needed for the same error |
|---|---:|---:|
| Crude | 0.236 | 1,000 |
| Antithetic (500 pairs) | 0.179 | about 1,700 |
| Control variate ($S_T$, estimated weight) | 0.097 | about 5,900 |
| Moment matching | 0.036 | about 42,000 |
| Stratified, random point per interval | 0.0062 | about 1.4 million |
| Stratified, midpoint (deterministic) | 0.0020 | – |

**Do not over-read the last rows.** This is a *one-dimensional* problem. Stratifying every dimension of a 50-step path needs $n^{50}$ cells. For paths, control variates and quasi-random sequences are the practical tools.

**Quasi-random test in five dimensions.** The Asian option of Example 21.9, with monthly lognormal steps rather than the tree:

| Points | Crude standard error | Scrambled Sobol' standard error | Ratio |
|---:|---:|---:|---:|
| 1,024 | 0.153 | 0.0091 | 17 |
| 4,096 | 0.076 | 0.0033 | 23 |
| 16,384 | 0.038 | 0.0010 | 39 |

(Sobol' figures are the standard deviation over 50 random scramblings.) Each quadrupling halves the crude error but divides the Sobol' error by about 3.

---

## 9. Section 21.8 — Finite Difference Methods

### 9.1 Setting Up

The option satisfies

$$\frac{\partial f}{\partial t}+(r-q)S\frac{\partial f}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}=rf\tag{21.21}$$

Build the grid of **Figure 21.15**, with $N+1$ times ($\Delta t=T/N$) and $M+1$ prices ($\Delta S=S_{\max}/M$), with $f_{i,j}$ the value at time $i\Delta t$ and price $j\Delta S$. $S_{\max}$ must be high enough that the put is almost worthless there, and one grid price should equal the current stock price.

```
 S_max  o---o---o---o   <- known: f = 0 (put)
        |   |   |   |
        o---o---o---o
        |   |   |   |   <- unknown interior, solved right to left
        o---o---o---o
        |   |   |   |
   0    o---o---o---o   <- known: f = K (American put)
        0           T   <- right edge known: payoff
```

**Derivative approximations**

| Derivative | Approximation | Equation |
|---|---|---|
| $\partial f/\partial S$, forward | $(f_{i,j+1}-f_{i,j})/\Delta S$ | (21.22) |
| $\partial f/\partial S$, backward | $(f_{i,j}-f_{i,j-1})/\Delta S$ | (21.23) |
| $\partial f/\partial S$, **central** | $(f_{i,j+1}-f_{i,j-1})/(2\Delta S)$ | (21.24) |
| $\partial f/\partial t$, forward | $(f_{i+1,j}-f_{i,j})/\Delta t$ | (21.25) |
| $\partial^2f/\partial S^2$ | $(f_{i,j+1}+f_{i,j-1}-2f_{i,j})/\Delta S^2$ | (21.26) |

The central difference has error $O(\Delta S^2)$. The one-sided versions have error $O(\Delta S)$.

### 9.2 The Implicit Method

Evaluate the $S$-derivatives at time $i$ (unknown). With $S=j\Delta S$, every $\Delta S$ cancels:

$$\boxed{a_jf_{i,j-1}+b_jf_{i,j}+c_jf_{i,j+1}=f_{i+1,j}}\tag{21.27}$$

$$a_j=\tfrac12(r-q)j\Delta t-\tfrac12\sigma^2j^2\Delta t,\qquad b_j=1+\sigma^2j^2\Delta t+r\Delta t,\qquad c_j=-\tfrac12(r-q)j\Delta t-\tfrac12\sigma^2j^2\Delta t$$

**Boundary conditions (American put)**

$$f_{N,j}=\max(K-j\Delta S,0),\qquad f_{i,0}=K,\qquad f_{i,M}=0\tag{21.28–21.30}$$

**Procedure.** At $i=N-1$ the system is

$$a_jf_{N-1,j-1}+b_jf_{N-1,j}+c_jf_{N-1,j+1}=f_{N,j},\quad j=1,\ldots,M-1\tag{21.31}$$

$$f_{N-1,0}=K,\qquad f_{N-1,M}=0\tag{21.32–21.33}$$

In matrix form it is **tridiagonal**:

$$\begin{pmatrix}b_1&c_1\\a_2&b_2&c_2\\&\ddots&\ddots&\ddots\\&&a_{M-1}&b_{M-1}\end{pmatrix}\begin{pmatrix}f_{N-1,1}\\f_{N-1,2}\\\vdots\\f_{N-1,M-1}\end{pmatrix}=\begin{pmatrix}f_{N,1}-a_1K\\f_{N,2}\\\vdots\\f_{N,M-1}-c_{M-1}\times0\end{pmatrix}$$

Solve these $M-1$ simultaneous equations for $f_{N-1,1},\ldots,f_{N-1,M-1}$. Replace any value below $K-j\Delta S$ by $K-j\Delta S$ (early exercise). Repeat for $i=N-2$, and so on back to $i=0$.

**Example 21.10.** $M=20$, $N=10$, $\Delta S=5$ for the running example.

**Table 21.4** — implicit method, American put (columns: months to maturity):

| $S$ | 5 | 4.5 | 4 | 3.5 | 3 | 2.5 | 2 | 1.5 | 1 | 0.5 | 0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 95 | 0.02 | 0.02 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 90 | 0.05 | 0.04 | 0.03 | 0.02 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 85 | 0.09 | 0.07 | 0.05 | 0.03 | 0.02 | 0.01 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| 80 | 0.16 | 0.12 | 0.09 | 0.07 | 0.04 | 0.03 | 0.02 | 0.01 | 0.00 | 0.00 | 0.00 |
| 75 | 0.27 | 0.22 | 0.17 | 0.13 | 0.09 | 0.06 | 0.03 | 0.02 | 0.01 | 0.00 | 0.00 |
| 70 | 0.47 | 0.39 | 0.32 | 0.25 | 0.18 | 0.13 | 0.08 | 0.04 | 0.02 | 0.00 | 0.00 |
| 65 | 0.82 | 0.71 | 0.60 | 0.49 | 0.38 | 0.28 | 0.19 | 0.11 | 0.05 | 0.02 | 0.00 |
| 60 | 1.42 | 1.27 | 1.11 | 0.95 | 0.78 | 0.62 | 0.45 | 0.30 | 0.16 | 0.05 | 0.00 |
| 55 | 2.43 | 2.24 | 2.05 | 1.83 | 1.61 | 1.36 | 1.09 | 0.81 | 0.51 | 0.22 | 0.00 |
| **50** | **4.07** | 3.88 | 3.67 | 3.45 | 3.19 | 2.91 | 2.57 | 2.17 | 1.66 | 0.99 | 0.00 |
| 45 | 6.58 | 6.44 | 6.29 | 6.13 | 5.96 | 5.77 | 5.57 | 5.36 | 5.17 | 5.02 | 5.00 |
| 40 | 10.15 | 10.10 | 10.05 | 10.01 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 |

Hull's table also has rows that need no work: 0.00 at $S=100$, and $50-S$ at every date for $S\le35$, where the put is exercised.

**One cell worked.** With half a month left, take $S=50$ ($j=10$, $\Delta t=1/24$):

$$a_{10}=0.0208-0.3333=-0.3125,\qquad b_{10}=1+0.6667+0.0042=1.6708,\qquad c_{10}=-0.0208-0.3333=-0.3542$$

The three unknowns must satisfy (21.27) with right-hand side $f_{N,10}=0$:

$$-0.3125(5.0218)+1.6708(0.9859)-0.3542(0.2200)=0.0000\quad\checkmark$$

One equation cannot be solved alone. All 19 are solved together.

**Control variate.** The same grid values the European put at 3.91 against the BSM price of 4.08, so the estimate is $4.07+(4.08-3.91)=\mathbf{4.24}$.

**Greeks from the grid:** $\Delta=(2.43-6.58)/10=-0.416$ and $\Gamma=(2.43-2\times4.07+6.58)/25=0.035$, close to the tree's $-0.415$ and $0.034$. Vega needs a second run with a changed volatility on the same grid.

> **Solve the equations properly.** Footnote 22 notes that no matrix inversion is needed: express $f_{N-1,2}$, $f_{N-1,3}$, … in terms of $f_{N-1,1}$. That is correct algebra, but in floating-point arithmetic it is violently unstable. For one half-month step of the running example, the largest error was 0.0001 with $M=10$, about 64 with $M=20$, and over 6 million with $M=40$. The standard **tridiagonal (Thomas) algorithm** solves the same equations in $O(M)$ operations with errors near $10^{-14}$.

### 9.3 The Explicit Method

Assume the $S$-derivatives at $(i,j)$ equal those at $(i+1,j)$. Then each value comes directly from three known ones:

$$\boxed{f_{i,j}=a_j^*f_{i+1,j-1}+b_j^*f_{i+1,j}+c_j^*f_{i+1,j+1}}\tag{21.34}$$

$$a_j^*=\frac{-\frac12(r-q)j\Delta t+\frac12\sigma^2j^2\Delta t}{1+r\Delta t},\quad b_j^*=\frac{1-\sigma^2j^2\Delta t}{1+r\Delta t},\quad c_j^*=\frac{\frac12(r-q)j\Delta t+\frac12\sigma^2j^2\Delta t}{1+r\Delta t}$$

**Figure 21.16**, redrawn:

```
   Implicit                         Explicit
   f(i,j+1) \                                 / f(i+1,j+1)
   f(i,j)   --- f(i+1,j)            f(i,j) --- f(i+1,j)
   f(i,j-1) /                                 \ f(i+1,j-1)
   three unknowns, one known        one unknown, three known
```

**Example 21.11.** The same grid gives $\mathbf{4.26}$.

**Table 21.5** — explicit method, American put (columns: months to maturity):

| $S$ | 5 | 4.5 | 4 | 3.5 | 3 | 2.5 | 2 | 1.5 | 1 | 0.5 | 0 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 95 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 90 | −0.11 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 85 | 0.28 | −0.05 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 80 | −0.13 | 0.20 | 0.00 | 0.05 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 75 | 0.46 | 0.06 | 0.20 | 0.04 | 0.06 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 70 | 0.32 | 0.46 | 0.23 | 0.25 | 0.10 | 0.09 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 65 | 0.91 | 0.68 | 0.63 | 0.44 | 0.37 | 0.21 | 0.14 | 0.00 | 0.00 | 0.00 | 0.00 |
| 60 | 1.48 | 1.37 | 1.17 | 1.02 | 0.81 | 0.65 | 0.42 | 0.27 | 0.00 | 0.00 | 0.00 |
| 55 | 2.59 | 2.39 | 2.21 | 1.99 | 1.77 | 1.50 | 1.24 | 0.90 | 0.59 | 0.00 | 0.00 |
| **50** | **4.26** | 4.08 | 3.89 | 3.68 | 3.44 | 3.18 | 2.87 | 2.53 | 2.07 | 1.56 | 0.00 |
| 45 | 6.76 | 6.61 | 6.47 | 6.31 | 6.15 | 5.96 | 5.75 | 5.50 | 5.24 | 5.00 | 5.00 |
| 40 | 10.28 | 10.20 | 10.13 | 10.06 | 10.01 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 | 10.00 |

As before, the rows $S=100$ and $S\le35$ are 0.00 and $50-S$. (Two of Hull's entries sit on a rounding boundary: 0.46 at $S=75$ and 1.17 at $S=60$. The toolkit gives 0.45496 and 1.16495.)

**One cell worked.** Half a month left, $S=50$: $a_{10}^*=0.3112$, $b_{10}^*=0.3320$, $c_{10}^*=0.3527$, so

$$0.3112\times5+0.3320\times0+0.3527\times0=1.56\quad\checkmark$$

The top left is nonsense: **negative** prices at $S=80$, 85 and 90, and values that rise and fall with $S$.

### 9.4 Why the Explicit Method Fails

The coefficients (before discounting) are probabilities. This is **Figure 21.17**, the explicit method read as a trinomial tree:

| Move in $\Delta t$ | "Probability" |
|---|---|
| Down to $(j-1)\Delta S$ | $-\tfrac12(r-q)j\Delta t+\tfrac12\sigma^2j^2\Delta t$ |
| Stay at $j\Delta S$ | $1-\sigma^2j^2\Delta t$ |
| Up to $(j+1)\Delta S$ | $\tfrac12(r-q)j\Delta t+\tfrac12\sigma^2j^2\Delta t$ |

They sum to 1, give the correct mean $(r-q)S\Delta t$, and give the correct variance $\sigma^2S^2\Delta t$ for small $\Delta t$. All three must be positive. In Example 21.11 the middle one is

$$1-0.16\times\frac{j^2}{24}=+0.04\text{ at }j=12,\qquad-0.13\text{ at }j=13$$

so it is negative for $S\ge65$. A negative probability amplifies errors at every step.

**Refining the wrong way makes it explode:**

| $M$ | $N$ | Implicit | Crank–Nicolson | Explicit | $1-\sigma^2(M-1)^2\Delta t$ |
|---:|---:|---:|---:|---:|---:|
| 20 | 10 | 4.067 | 4.161 | 4.257 | −1.4 |
| 40 | 40 | 4.227 | 4.253 | 4.451 | −1.5 |
| 80 | 160 | 4.269 | 4.276 | $6\times10^{25}$ | −1.6 |
| 80 | 450 | 4.274 | 4.277 | **4.279** | +0.08 |
| 160 | 1,800 | 4.282 | 4.282 | **4.283** | +0.06 |

The implicit method always converges. The explicit method needs roughly $N\ge\sigma^2(M-1)^2T$. Halving $\Delta S$ therefore requires four times as many time steps, consistent with footnote 23: keep $\Delta S$ proportional to $\sqrt{\Delta t}$.

### 9.5 Change of Variable: $Z=\ln S$

$$\frac{\partial f}{\partial t}+\left(r-q-\frac{\sigma^2}2\right)\frac{\partial f}{\partial Z}+\frac12\sigma^2\frac{\partial^2f}{\partial Z^2}=rf$$

$S$ has disappeared from the coefficients, so they no longer depend on $j$.

**Implicit:** $\alpha_jf_{i,j-1}+\beta_jf_{i,j}+\gamma_jf_{i,j+1}=f_{i+1,j}\quad(21.35)$, with

$$\alpha_j=\frac{\Delta t}{2\Delta Z}\left(r-q-\tfrac{\sigma^2}2\right)-\frac{\Delta t}{2\Delta Z^2}\sigma^2,\quad\beta_j=1+\frac{\Delta t}{\Delta Z^2}\sigma^2+r\Delta t,\quad\gamma_j=-\frac{\Delta t}{2\Delta Z}\left(r-q-\tfrac{\sigma^2}2\right)-\frac{\Delta t}{2\Delta Z^2}\sigma^2$$

**Explicit:** $\alpha_j^*f_{i+1,j-1}+\beta_j^*f_{i+1,j}+\gamma_j^*f_{i+1,j+1}=f_{i,j}\quad(21.36)$, with (21.37)–(21.39)

$$\alpha_j^*,\gamma_j^*=\frac1{1+r\Delta t}\left[\mp\frac{\Delta t}{2\Delta Z}\left(r-q-\tfrac{\sigma^2}2\right)+\frac{\Delta t}{2\Delta Z^2}\sigma^2\right],\qquad\beta_j^*=\frac1{1+r\Delta t}\left(1-\frac{\Delta t}{\Delta Z^2}\sigma^2\right)$$

**The key choice:** $\Delta Z=\sigma\sqrt{3\Delta t}$. The middle probability becomes $1-\tfrac13=\tfrac23$ and the others become

$$\frac16\pm\sqrt{\frac{\Delta t}{12\sigma^2}}\left(r-q-\frac{\sigma^2}2\right)$$

**exactly the trinomial tree of Section 5.2.** The only difference is the discount factor, $1/(1+r\Delta t)$ against $e^{-r\Delta t}$. With 100 steps the two give 4.27227 and 4.27225.

### 9.6 Other Methods

| Method | Idea | Comment |
|---|---|---|
| **Hopscotch** (Figure 21.18) | Alternate explicit and implicit nodes; do explicit nodes first | The implicit nodes' neighbours are then known, so no equations to solve |
| **Crank–Nicolson** | Average the explicit and implicit schemes | Error $O(\Delta t^2)$ instead of $O(\Delta t)$; see the warning in Section 10.4 |

**Applications.** Finite differences suit the same problems as trees: American and European options, but not payoffs that depend on history. Several state variables are possible, at a steep cost in computer time. Delta, gamma and theta are read from the grid.

---

## 10. Advanced Quantitative Extensions & Practitioner Topics

### 10.1 American Options by Simulation: Longstaff–Schwartz

Hull says Monte Carlo "cannot easily handle" early exercise. The problem is the continuation value: at a simulated point you know only *one* future path, not the expected value. **Least squares Monte Carlo** estimates it by regression across paths:

1. Simulate all paths and set each path's cash flow to its terminal payoff.
2. Step back one date. Among in-the-money paths, regress the discounted future cash flow on functions of $S$ (for example $1,S,S^2,S^3$).
3. Exercise where intrinsic value exceeds the *fitted* continuation value, and replace that path's cash flow by the payoff.
4. Repeat to time zero, then average the discounted cash flows.

> **Common error.** Use the regression only for the *decision*. Carry forward the path's **realised** cash flow, not the fitted value. Otherwise the maximum of a noisy estimate creates upward bias.

Running example, 50,000 antithetic pairs, cubic regression:

| Exercise dates | LSM (standard error) | Binomial value with the same dates |
|---:|---:|---:|
| 10 | 4.245 (0.009) | 4.259 |
| 50 | 4.281 (0.009) | 4.279 |

Two biases compete: an imperfect exercise rule pushes the price down, and using the same paths to fit and to value pushes it up. Valuing with a *fresh* set of paths removes the second and gives a clean lower bound. Hull covers the method in Chapter 27.

### 10.2 The Optimal Control Variate

Generalise (21.20) to $f_A=f_A^*-\beta(f_B^*-f_B)$. It is unbiased for any fixed $\beta$. Its variance

$$\text{var}(f_A^*)-2\beta\,\text{cov}(f_A^*,f_B^*)+\beta^2\text{var}(f_B^*)$$

is minimised at

$$\boxed{\beta^*=\frac{\text{cov}(f_A^*,f_B^*)}{\text{var}(f_B^*)},\qquad\text{variance}\to(1-\rho^2)\,\text{var}(f_A^*)}$$

This is the minimum variance hedge of Chapter 3: the control is a hedge for the simulation error. Hull's version sets $\beta=1$, which helps only if $\text{cov}(f_A^*,f_B^*)>\tfrac12\text{var}(f_B^*)$.

**Example: arithmetic Asian with a geometric control.** The geometric average of lognormal prices is lognormal, so its option has a closed form. For the Asian call of Example 21.9 with monthly lognormal steps, 100,000 trials and geometric value 3.1087:

| Estimator | Value | Standard error |
|---|---:|---:|
| Crude | 3.281 | 0.0155 |
| Control, $\beta=1$ | 3.3022 | 0.0011 |
| Control, $\beta^*=1.063$ | 3.3035 | 0.0006 |

The correlation is 0.9993, so the variance falls about **670 times**.

### 10.3 Discretisation Bias

Monte Carlo has *two* errors, and more trials cure only one:

$$\text{total error}\approx\underbrace{O(\Delta t)}_{\text{bias from Euler steps}}+\underbrace{O(1/\sqrt M)}_{\text{sampling noise}}$$

For the call of Section 7.4, the Euler scheme (21.14) was compared with the exact solution on the same Brownian paths:

| Steps | Bias in option price (standard error) | Average path error $\lvert S_T^{\text{Euler}}-S_T\rvert$ |
|---:|---:|---:|
| 1 | −0.054 (0.002) | 1.11 |
| 5 | +0.004 (0.001) | 0.56 |
| 20 | +0.001 (0.0005) | 0.29 |
| 100 | +0.0002 (0.0002) | 0.13 |

Individual paths converge slowly (order $\sqrt{\Delta t}$: four times the steps halves the error). Prices converge much faster (order $\Delta t$). Simulating $\ln S$ has no bias at all for geometric Brownian motion. Bias returns with local or stochastic volatility, and with **barriers**, where a discretely sampled path can miss a crossing between dates.

**Budgeting.** With an $O(\Delta t)$ bias, balance the two errors by raising the number of steps like $\sqrt M$.

### 10.4 Von Neumann Stability, CFL, and the Crank–Nicolson Trap

**Step 1: insert a Fourier mode.** On the log grid of Section 9.5 the coefficients do not depend on $j$. Any error is then a sum of waves, and each wave can be followed separately:

$$f_{i,j}=\xi^{\,N-i}\,e^{\sqrt{-1}\,kj\Delta Z},\qquad\theta=k\Delta Z\in[0,\pi]\tag{10.1}$$

One backward step multiplies the wave by the **amplification factor** $\xi(\theta)$. Errors stay bounded if $|\xi(\theta)|\le1$ for every $\theta$. Define

$$\lambda=\frac{\sigma^2\Delta t}{\Delta Z^2},\qquad\nu=\left(r-q-\frac{\sigma^2}2\right)\frac{\Delta t}{\Delta Z}$$

**Step 2: act on the mode.** The neighbours are $f_{j\pm1}=e^{\pm\sqrt{-1}\,\theta}f_j$. So the two differences become

$$\frac\lambda2(f_{j+1}-2f_j+f_{j-1})\to-\lambda(1-\cos\theta)f_j,\qquad\frac\nu2(f_{j+1}-f_{j-1})\to\sqrt{-1}\,\nu\sin\theta\,f_j$$

Collect the whole spatial operator, including discounting, in one complex number:

$$z(\theta)=r\Delta t+\lambda(1-\cos\theta)-\sqrt{-1}\,\nu\sin\theta,\qquad\text{Re}\,z\ge0\text{ when }r\ge0\tag{10.2}$$

**Step 3: read off the three factors.**

| Scheme | Equation on the mode | $\xi(\theta)$ |
|---|---|---|
| Explicit (21.36) | $(1+r\Delta t)\xi=1+r\Delta t-z$ | $\dfrac{1-\lambda(1-\cos\theta)+\sqrt{-1}\,\nu\sin\theta}{1+r\Delta t}$ |
| Implicit (21.35) | $(1+z)\xi=1$ | $\dfrac1{1+r\Delta t+\lambda(1-\cos\theta)-\sqrt{-1}\,\nu\sin\theta}$ |
| Crank–Nicolson | $(1+\tfrac12z)\xi=1-\tfrac12z$ | $\dfrac{1-\frac12z(\theta)}{1+\frac12z(\theta)}$ |

(This Crank–Nicolson averages the $rf$ term too. The formulas were checked by applying each scheme to 64 waves on a periodic grid; they agree to $10^{-13}$.)

**Step 4: the explicit condition.** Drop the harmless factor $1/(1+r\Delta t)$ and set $y=1-\cos\theta\in[0,2]$, so $\sin^2\theta=y(2-y)$. Then

$$|1-\lambda y+\sqrt{-1}\,\nu\sin\theta|^2-1=y\left[2(\nu^2-\lambda)+(\lambda^2-\nu^2)y\right]$$

The bracket is linear in $y$, so it is non-positive on $[0,2]$ exactly when it is non-positive at both ends. At $y=0$ this needs $\nu^2\le\lambda$. At $y=2$ it equals $2\lambda(\lambda-1)$, which needs $\lambda\le1$. Hence

$$\boxed{\text{Explicit is stable}\iff\nu^2\le\lambda\le1,\quad\text{and in practice}\quad\frac{\sigma^2\Delta t}{\Delta Z^2}\le1}\tag{10.3}$$

The first condition is $\Delta t\le\sigma^2/(r-q-\sigma^2/2)^2$, which is almost never binding. The second is the same as a **non-negative middle probability**, $1-\sigma^2\Delta t/\Delta Z^2\ge0$. Hull's choice $\Delta Z=\sigma\sqrt{3\Delta t}$ gives $\lambda=\tfrac13$, comfortably safe.

**Step 5: implicit and Crank–Nicolson.** Both follow from $\text{Re}\,z\ge0$, for *any* $\Delta t$ and $\Delta Z$:

- Implicit: $|1+z|\ge1+\text{Re}\,z\ge1$, so $|\xi|\le1$.
- Crank–Nicolson: $|1+\tfrac12z|^2-|1-\tfrac12z|^2=2\,\text{Re}\,z\ge0$, so $|\xi|\le1$. ∎

**On the $S$ grid.** The coefficients vary with $j$, so *freeze* them at one node. This replaces $\lambda$ by $\lambda_j=\sigma^2j^2\Delta t$, which is largest at the top of the grid. With $S_{\max}=M\Delta S$ the condition is

$$\boxed{\frac{\sigma^2S_{\max}^2\,\Delta t}{(\Delta S)^2}=\sigma^2M^2\Delta t\le1}\tag{10.4}$$

(Interior nodes stop at $j=M-1$, so the strict requirement has $M-1$ in place of $M$, as in Section 9.4.) Freezing coefficients is a heuristic, but the conclusion has a direct proof. If all three coefficients in (21.34) are non-negative, they sum to $1/(1+r\Delta t)$, so each new value is a discounted weighted average and $\max_j|f_{i,j}|\le\max_j|f_{i+1,j}|$. The outer two are non-negative when $j\ge|r-q|/\sigma^2$; for the running example that is $0.625$, so every interior node qualifies.

> **Unstable does not mean useless after ten steps.** Example 21.11 has $\sigma^2M^2\Delta t=2.67$, far above 1, yet gives a sensible 4.26. There were too few steps for the errors at the top of the grid to grow and travel to $S=50$. With $M=80$, $N=160$ they do, and the answer is $6\times10^{25}$.

**The Courant–Friedrichs–Lewy (CFL) view.** An explicit value depends only on a cone of nodes, one wider on each side per step (Question 21.21). The true solution depends on *all* prices. The numerical cone must therefore spread to cover everything as the grid is refined:

- For pure drift (a hyperbolic equation) information travels at finite speed, and the CFL condition is $|\nu|\le1$: $\Delta t=O(\Delta Z)$.
- For diffusion the speed is infinite. The cone's half-width $N\Delta Z=T\Delta Z/\Delta t$ must tend to infinity, so $\Delta t$ must shrink faster than $\Delta Z$. Condition (10.3), $\Delta t=O(\Delta Z^2)$, ensures this.

An implicit step couples every node, so its cone is the whole grid at once.

**Accuracy: why Crank–Nicolson is second order.** Let $\tau=T-t$ and write the PDE as $f_\tau=\mathcal Af$, where $\mathcal A f=\mu f_Z+\tfrac12\sigma^2f_{ZZ}-rf$ and $\mu=r-q-\sigma^2/2$. Expand about the **midpoint** $t+\Delta t/2$. All odd powers cancel by symmetry:

$$\frac{f(\tau+\frac{\Delta t}2)-f(\tau-\frac{\Delta t}2)}{\Delta t}=f_\tau+\frac{\Delta t^2}{24}f_{\tau\tau\tau}+O(\Delta t^4)$$

$$\frac{\mathcal Af(\tau+\frac{\Delta t}2)+\mathcal Af(\tau-\frac{\Delta t}2)}2=\mathcal Af+\frac{\Delta t^2}8\mathcal Af_{\tau\tau}+O(\Delta t^4)$$

Central differences in $Z$ add $\Delta Z^2\left(\frac\mu6f_{ZZZ}+\frac{\sigma^2}{24}f_{ZZZZ}\right)$. Subtract, using $f_\tau=\mathcal Af$ and $\mathcal Af_{\tau\tau}=f_{\tau\tau\tau}$:

$$\boxed{\text{truncation error}=-\frac{\Delta t^2}{12}f_{\tau\tau\tau}-\Delta Z^2\left(\frac\mu6f_{ZZZ}+\frac{\sigma^2}{24}f_{ZZZZ}\right)+\cdots=O(\Delta t^2+\Delta Z^2)}\tag{10.5}$$

The explicit and implicit schemes are centred at one end of the step instead. Their leading time errors are $\pm\tfrac12\Delta t\,f_{\tau\tau}$, which cancel when averaged.

**The trap.** Look at the shortest wave the grid can hold, $\theta=\pi$, which flips sign at every node. Ignoring $r$:

| | $\xi(\pi)$ | As $\lambda\to\infty$ |
|---|---|---|
| Explicit | $1-2\lambda$ | $-\infty$: explodes |
| Implicit | $1/(1+2\lambda)$ | $0$: wiped out |
| Crank–Nicolson | $(1-\lambda)/(1+\lambda)$ | $-1$: **flips sign for ever** |

The payoff's kink contains waves of every length. Crank–Nicolson is stable, so the short ones do not grow, but they barely decay, and they alternate in sign from step to step. Gamma divides them by $\Delta S^2$, so it is destroyed first. The second-order claim (10.5) also needs smooth derivatives, which a kink does not have.

European version of the running example, $\Delta S=0.25$, $S_{\max}=200$, only 10 time steps. At $S=50$, $\lambda=267$ and $\xi(\pi)=-0.9925$, so 93% of the shortest wave survives all ten steps:

| Scheme | Price | Gamma at 50 |
|---|---:|---:|
| Exact (BSM) | 4.076 | 0.0296 |
| Implicit | 4.012 | 0.0309 |
| Crank–Nicolson | 3.958 | **2.82** |
| Crank–Nicolson with Rannacher start | 4.071 | 0.0297 |

**Rannacher time-stepping.** Replace the first two Crank–Nicolson steps after maturity by **four fully implicit half-steps**, then continue with Crank–Nicolson. Each half-step has $\lambda=133$ and multiplies the shortest wave by about $1/268$, so four of them shrink it by a factor of about $5\times10^9$. Only a fixed number of first-order steps is used, so the overall order stays at two.

*Measured convergence:* price error at the money on the log grid, with $\Delta t$ and $\Delta Z$ halved together:

| Time steps | Implicit | Crank–Nicolson | Rannacher |
|---:|---:|---:|---:|
| 10 | −0.0653 | −0.0802 | −0.00625 |
| 20 | −0.0324 | −0.0402 | −0.00156 |
| 40 | −0.0161 | −0.0201 | −0.00039 |
| 80 | −0.0080 | −0.0101 | −0.00010 |
| Ratio per halving | 2 | **2** | **4** |

Undamped Crank–Nicolson loses its second order at the strike. Restart the damping after every new kink or jump: discrete dividends, barrier dates and Bermudan exercise dates.

### 10.5 Greeks by Simulation: Bumping, Pathwise and Likelihood Ratio

**Three estimators.** Write the discounted payoff as $e^{-rT}h(S_T)$, with $S_T$ from (21.17).

*Bump and revalue* (common random numbers, central difference):

$$\hat\Delta_{\text{FD}}=e^{-rT}\frac{h(S_T(S_0+\Delta S))-h(S_T(S_0-\Delta S))}{2\Delta S}$$

*Pathwise*, or infinitesimal perturbation analysis (IPA). Move the derivative inside the expectation and differentiate the **payoff**. Since $\partial S_T/\partial S_0=S_T/S_0$,

$$\hat\Delta_{\text{PW}}=e^{-rT}h'(S_T)\frac{S_T}{S_0},\qquad\text{for a call: }e^{-rT}\mathbf 1_{S_T>K}\frac{S_T}{S_0}$$

*Likelihood ratio method* (LRM). Write the price as $\int e^{-rT}h(s)\,g(s;S_0)\,ds$ and differentiate the **density**, using $\partial g/\partial S_0=g\,\partial\ln g/\partial S_0$:

$$\hat\Delta_{\text{LR}}=e^{-rT}h(S_T)\frac{\epsilon}{S_0\sigma\sqrt T},\qquad\hat\Gamma_{\text{LR}}=e^{-rT}h(S_T)\left[\frac{\epsilon^2-1}{S_0^2\sigma^2T}-\frac\epsilon{S_0^2\sigma\sqrt T}\right]$$

The weight (the *score*) does not depend on the payoff, so one set of weights serves a whole book.

**Smooth case.** Call of Section 7.4, 100,000 trials:

| | Estimate | Standard error | True |
|---|---:|---:|---:|
| Delta, pathwise | 0.5886 | 0.0019 | 0.5886 |
| Delta, likelihood ratio | 0.586 | 0.0045 | 0.5886 |
| Gamma, likelihood ratio | 0.0364 | 0.0008 | 0.0367 |

**Why bumping breaks down for discontinuous payoffs.** Take a digital call paying 1 if $S_T>K$. With common random numbers the two payoffs are *identical* unless the bump carries $S_T$ across $K$. That happens with a small probability, about $2\,\Delta S\times c$, but the estimator is then $e^{-rT}/(2\Delta S)$, which is huge. So

$$E\left[\hat\Delta_{\text{FD}}^2\right]\approx2c\,\Delta S\times\frac{e^{-2rT}}{4\Delta S^2}\quad\Longrightarrow\quad\boxed{\text{var}\approx\frac{e^{-rT}\Delta_{\text{true}}}{2\Delta S}=O(1/\Delta S)}\tag{10.6}$$

For a call the payoff changes by an amount proportional to $\Delta S$, so its variance stays bounded. With *independent* draws the digital is worse still, $O(1/\Delta S^2)$. Barrier options behave like digitals: an infinitesimal bump can knock a path in or out.

**Why pathwise fails.** The digital's payoff has $h'=0$ wherever it is defined. The estimator is **exactly zero on every path**, with zero variance and complete confidence in the wrong answer. All of the delta comes from the jump, which $h'$ misses. The interchange of derivative and expectation needs $h$ to be continuous (Lipschitz) in the parameter. For the same reason pathwise gives zero for a *call's gamma*, because the call's delta payoff is itself a digital.

**Measured.** Digital call paying 1, with $S_0=K=50$, $r=5\%$, $\sigma=30\%$, $T=0.5$ and 100,000 trials. The exact value is $e^{-rT}N(d_2)=0.4922$ and the exact delta is $e^{-rT}n(d_2)/(S_0\sigma\sqrt T)=\mathbf{0.03668}$, where $n(\cdot)$ is the normal density.

| Method | $\Delta S$ | Estimate | Standard error | Exact bias |
|---|---:|---:|---:|---:|
| Bump, common draws | 5 | 0.03558 | 0.00015 | −0.00120 |
| | 2 | 0.03600 | 0.00027 | −0.00020 |
| | 1 | 0.03662 | 0.00041 | −0.00005 |
| | 0.1 | 0.03672 | 0.00133 | ≈ 0 |
| | 0.01 | 0.03462 | **0.00411** | ≈ 0 |
| Bump, independent draws | 0.1 | 0.03672 | 0.01090 | ≈ 0 |
| | 0.01 | −0.08583 | **0.10873** | ≈ 0 |
| Pathwise | – | **0** | 0 | **−0.03668** |
| Likelihood ratio | – | 0.03682 | **0.00017** | 0 |

Cutting $\Delta S$ by 100 (from 1 to 0.01) raises the common-draw standard error by $\sqrt{100}=10$ and the independent-draw error by 100, as predicted. For comparison, a *call's* delta has standard error 0.0019 at $\Delta S=1$, 0.1 and 0.01 alike.

Even the best bump loses here. The bias is about $-4.9\times10^{-5}\Delta S^2$, and minimising bias² plus variance gives $\Delta S\approx1.8$ with a root mean square error of 0.00035, twice that of LRM. In general the optimum shrinks like $M^{-1/5}$ and the error falls only like $M^{-2/5}$.

**Comparison**

| | Bump and revalue | Pathwise (IPA) | Likelihood ratio |
|---|---|---|---|
| Differentiates | Nothing | Payoff | Density |
| Payoff must be | Continuous, for bounded variance | Continuous; differentiable almost everywhere | **Anything** integrable |
| Must know | Nothing: a black box will do | $h'$ and $\partial S_T/\partial S_0$ | The transition density |
| Bias | $O(\Delta S^2)$ if central | None when valid; **wrong** for jumps | None |
| Variance | Bounded for smooth payoffs; $O(1/\Delta S)$ for jumps | Usually lowest | Higher; grows like $1/\Delta t$ when the path is sampled finely |
| Revaluations | Two per parameter | None | None |
| Second-order Greeks | Noisy | Fails for a call | Works |

> **LRM's own trap.** For a path-dependent payoff, $S_0$ enters only the *first* transition density, so the score is $\epsilon_1/(S_0\sigma\sqrt{\Delta t})$. Its variance grows like $1/\Delta t$. Daily monitoring makes LRM delta very noisy.

**Practical remedies.** (1) *Smooth the payoff*: replace the digital by a tight call spread, then use pathwise. Desks often book the spread itself, as an over-hedge. (2) *Condition*: replace the last step's payoff by its analytic expectation, which is smooth. (3) *Mix*: use pathwise up to the last step before the discontinuity and LRM across it.

### 10.6 Early Exercise as a Complementarity Problem: PSOR and Brennan–Schwartz

**Continuous problem.** The American option value satisfies

$$f\ge\text{payoff},\qquad\mathcal Lf\equiv f_t+(r-q)Sf_S+\tfrac12\sigma^2S^2f_{SS}-rf\le0,\qquad(f-\text{payoff})\,\mathcal Lf=0$$

In the hold region the differential equation applies. In the exercise region $f$ equals the payoff, and the option earns *less* than the risk-free rate if held.

**Discrete problem.** At each time step let $f_i$ be the vector of interior values, $g$ the payoff vector, $\mathbf M$ the tridiagonal matrix of Section 9.2 (not to be confused with $M$, the number of price steps) and $b$ the known right-hand side, including boundary terms. The **linear complementarity problem** (LCP) is

$$\boxed{\mathbf Mf_i\ge b,\qquad f_i\ge g,\qquad(f_i-g)^{\mathsf T}(\mathbf Mf_i-b)=0}\tag{10.7}$$

Both factors are non-negative componentwise, so a zero inner product means that at *every* node either $f_{i,j}=g_j$ (exercise) or $(\mathbf Mf_i)_j=b_j$ (hold).

| Scheme | $\mathbf M$ | $b$ |
|---|---|---|
| Implicit | rows $(a_j,\,b_j,\,c_j)$ of (21.27) | $f_{i+1}$ |
| Crank–Nicolson | $I+\tfrac12\mathbf A$ | $(I-\tfrac12\mathbf A)f_{i+1}$, where the implicit matrix is $I+\mathbf A$ |

Hull's procedure solves $\mathbf Mx=b$ and *then* sets $f_i=\max(x,g)$. That is simple and converges as $\Delta t\to0$, but it does not solve (10.7): nodes in the hold region were computed as if their exercised neighbours had not been raised to $g$.

**Method 1: Projected Successive Over-Relaxation (PSOR).** Call the sub-, main and super-diagonal entries $A_j,B_j,C_j$. Start from $f^{(0)}=\max(f_{i+1},g)$. In sweep $n+1$, for $j=1,2,\ldots,M-1$:

$$y_j=\frac{b_j-A_jf_{j-1}^{(n+1)}-C_jf_{j+1}^{(n)}}{B_j}\qquad\text{(Gauss–Seidel value)}$$

$$\boxed{f_j^{(n+1)}=\max\left\{g_j,\;f_j^{(n)}+\omega\left(y_j-f_j^{(n)}\right)\right\}}\tag{10.8}$$

$$\text{stop when}\quad\max_j\left|f_j^{(n+1)}-f_j^{(n)}\right|<\varepsilon\quad(\text{here }10^{-10})$$

- $\omega=1$ is projected Gauss–Seidel. $\omega\in(1,2)$ over-relaxes, which speeds up fine grids.
- The projection happens *inside* the sweep, so each node sees neighbours that already respect early exercise.
- Convergence for $0<\omega<2$ is due to Cryer (1971) for symmetric positive definite matrices. A tridiagonal $\mathbf M$ with $A_{j+1}C_j>0$ can be rescaled to a symmetric one, so the result carries over.

Average sweeps per time step, implicit scheme, running example:

| $\omega$ | 1.0 | 1.1 | 1.2 | 1.3 | 1.4 | 1.5 | 1.8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| $M=20$, $N=10$ | 19 | **13** | 17 | 22 | 26 | 32 | 94 |
| $M=100$, $N=50$ | 68 | 55 | 44 | 34 | **27** | 33 | 88 |

The best $\omega$ rises as the grid is refined.

**Method 2: Brennan–Schwartz (1977).** For an American put the exercise region is a *single block at low prices*, $S\le S^*$. A direct solver can use this. Order the elimination so that substitution **starts inside the exercise region** and projects as it goes.

*Forward sweep, from $S_{\max}$ down to 0* (remove the super-diagonal):

$$\hat B_{M-1}=B_{M-1},\quad\hat b_{M-1}=b_{M-1};\qquad\hat B_j=B_j-\frac{C_jA_{j+1}}{\hat B_{j+1}},\quad\hat b_j=b_j-\frac{C_j\hat b_{j+1}}{\hat B_{j+1}},\quad j=M-2,\ldots,1$$

*Backward projected sweep, from 0 up to $S_{\max}$:*

$$\boxed{f_1=\max\left\{\frac{\hat b_1}{\hat B_1},g_1\right\},\qquad f_j=\max\left\{\frac{\hat b_j-A_jf_{j-1}}{\hat B_j},\,g_j\right\},\quad j=2,\ldots,M-1}\tag{10.9}$$

It costs the same as one Thomas solve: **$O(M)$ operations, no iteration, no tolerance, no $\omega$**.

*For a call, reverse everything:* the exercise region is at *high* prices, so eliminate from 0 up to $S_{\max}$ and substitute from $S_{\max}$ down. Using the put's direction for a call is a classic bug.

**When is it exact?** It solves (10.7) exactly when

1. the off-diagonal entries are non-positive and $\mathbf M$ is an M-matrix (true when $j\ge|r-q|/\sigma^2$, as in Section 10.4); and
2. the exercise set is one connected block touching the end where substitution starts.

*Reason.* Below the boundary the sweep returns $g_j$, which is correct. Just above it, the eliminated equation expresses $f_j$ in terms of $f_{j-1}$ alone, which is already the true value, so the rest is ordinary exact substitution. Standard puts and calls satisfy condition 2 (Jaillet, Lamberton and Lapeyre, 1990, give the rigorous argument). **It can fail** when there are two exercise boundaries or a detached region, for example a straddle or a butterfly payoff, or some cases with negative rates. Use PSOR or a penalty method there.

**Do they agree?** American put of the running example, value at $S=50$ (converged: 4.284):

| Grid | Solve, then max (Hull) | PSOR | Brennan–Schwartz | Largest PSOR–BS gap on the grid |
|---|---:|---:|---:|---:|
| Implicit, $M=20$, $N=10$ (Table 21.4) | 4.0672 | 4.0944 | 4.0944 | $3\times10^{-12}$ |
| Implicit, $M=40$, $N=40$ | 4.2274 | 4.2362 | 4.2362 | $3\times10^{-11}$ |
| Implicit, $M=100$, $N=50$ | 4.2545 | 4.2620 | 4.2620 | $4\times10^{-11}$ |
| Crank–Nicolson, $M=100$, $N=50$ | 4.2754 | 4.2794 | 4.2794 | $2\times10^{-11}$ |
| Crank–Nicolson, $M=200$, $N=100$ | 4.2808 | 4.2829 | 4.2829 | $3\times10^{-11}$ |

The gap is just the PSOR tolerance. In plain Python Brennan–Schwartz was about 30 times faster on the last two grids. For an American *call* with $S_0=K=50$, $r=5\%$, $q=8\%$, $\sigma=30\%$, $T=1$ ($M=200$, $N=50$), both give 5.1126, again equal to $10^{-10}$ (2,000-step tree: 5.1367).

> **How much does the shortcut cost?** On Hull's coarse grid, solving the LCP properly raises the price from 4.067 to 4.094, one-eighth of the grid's total error of 0.217. "Solve, then max" is always the lower of the two, because it ignores the lift from exercised neighbours. The gap shrinks with $\Delta t$.

### 10.7 Choosing a Method in Practice

| Product | First choice | Reason |
|---|---|---|
| American equity option | Tree, or finite differences in $\ln S$ | One factor, early exercise |
| Whole ladder of spot prices | Finite differences | One solve gives values for every $S$ |
| Barrier option | Finite differences with a grid line on the barrier | Avoids missed crossings |
| Arithmetic Asian | Monte Carlo with a geometric control | Path-dependent, superb control |
| Basket of 10 stocks | Monte Carlo, Sobol' points | Dimension |
| Bermudan swaption in a multifactor model | Longstaff–Schwartz | Dimension *and* exercise |

**Validation habits.** (1) Reproduce a closed form first. (2) Check put–call parity for the European version. (3) Refine the grid and confirm the expected rate of convergence. (4) Compare two unrelated methods. (5) Examine Greeks, not only prices: they reveal instability first.

### 10.8 Quasi-Monte Carlo, Brownian Bridge and PCA

**The error bound.** For $d$-dimensional points with *star discrepancy* $D_M^*$ (the largest gap between the fraction of points in a box anchored at the origin and the volume of that box), the **Koksma–Hlawka inequality** says

$$\boxed{|I-\hat I_M|\le V_{\text{HK}}(f)\,D_M^*}\tag{10.10}$$

$V_{\text{HK}}(f)$ is the Hardy–Krause variation of the integrand: how rough it is. The bound separates the *problem* from the *points*. Low-discrepancy sequences have

$$D_M^*=O\!\left(\frac{(\ln M)^d}M\right)\qquad\text{against }O(M^{-1/2})\text{ (in probability) for random points}$$

Three cautions:

1. The bound is a **worst case and deterministic**. Monte Carlo's $\omega/\sqrt M$ is a typical error.
2. Option payoffs mapped to the unit cube are unbounded and kinked, so $V_{\text{HK}}$ is usually infinite. The inequality guides rather than guarantees.
3. $(\ln M)^d/M$ *increases* until $M=e^d$. For $d=50$ that is $5\times10^{21}$ points. Taken literally, the theory says QMC is hopeless in 50 dimensions. In practice it often works, and the reason is effective dimension.

**Effective dimension.** Decompose the variance of the integrand over groups of coordinates (the ANOVA decomposition).

- **Truncation sense:** the smallest $d_T$ such that the *first* $d_T$ coordinates explain 99% of the variance.
- **Superposition sense:** the smallest $d_S$ such that interactions among at most $d_S$ coordinates *at a time* explain 99%.

QMC does well if either is small. The first few Sobol' coordinates, and low-dimensional projections, are the best distributed. So **the art is to load the variance onto the first coordinates**.

**The problem with sequential construction.**

$$W(t_k)=W(t_{k-1})+\sqrt{\Delta t}\,Z_k$$

Every $Z_k$ contributes the same $\Delta t$ to $W(T)$. With 64 steps the first coordinate explains $1/64=1.6\%$ of the final price's variance, and all 64 matter equally. The high coordinates of Sobol' points, which are poorly distributed at practical $M$, then do as much work as the good ones.

**Brownian bridge.** Fix the big features first. Suppose $W(t_l)=a$ and $W(t_h)=b$ are known and $t_l<t<t_h$. The increments $X=W(t)-a$ and $Y=b-a$ are jointly normal with $\text{var}(X)=\text{cov}(X,Y)=t-t_l$ and $\text{var}(Y)=t_h-t_l$. Regressing $X$ on $Y$:

$$\boxed{E[W(t)\mid a,b]=\frac{(t_h-t)a+(t-t_l)b}{t_h-t_l},\qquad\text{var}[W(t)\mid a,b]=\frac{(t_h-t)(t-t_l)}{t_h-t_l}}\tag{10.11}$$

At a midpoint the mean is $(a+b)/2$ and the variance is $(t_h-t_l)/4$. So assign the Sobol' coordinates in this order:

$$W(T)=\sqrt T\,Z_1$$

$$W\!\left(\tfrac T2\right)=\tfrac12W(T)+\sqrt{\tfrac T4}\,Z_2$$

$$W\!\left(\tfrac T4\right)=\tfrac12W\!\left(\tfrac T2\right)+\sqrt{\tfrac T8}\,Z_3,\qquad W\!\left(\tfrac{3T}4\right)=\tfrac12\left[W\!\left(\tfrac T2\right)+W(T)\right]+\sqrt{\tfrac T8}\,Z_4$$

and then the eighths with standard deviation $\sqrt{T/16}$, and so on. Each path costs $O(d)$, the same as the sequential method. The joint distribution is **identical**: only the allocation of coordinates changes, so ordinary Monte Carlo gains nothing.

**Principal component analysis.** Any matrix $B$ with $BB^{\mathsf T}=\Sigma$, where $\Sigma_{jk}=\min(t_j,t_k)$, gives a valid path $W=BZ$. The sequential method is the Cholesky factor. PCA uses the eigenvectors:

$$\Sigma=V\Lambda V^{\mathsf T},\qquad\boxed{W=\sum_{i=1}^d\sqrt{\lambda_i}\,v_iZ_i},\qquad\lambda_1\ge\lambda_2\ge\cdots\tag{10.12}$$

For equal steps the eigenvalues are known, $\lambda_i=\dfrac{\Delta t}{4\sin^2\left(\frac{(2i-1)\pi}{2(2d+1)}\right)}$. No other construction explains more of the total variance with its first $k$ coordinates. The cost is $O(d^2)$ per path for the matrix product.

**Share of variance explained, 64 steps:**

| First $k$ coordinates | Path variance $\sum_j\text{var}\,W(t_j)$: sequential | Bridge | PCA | Average of $W$: sequential | Bridge | PCA |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.1% | 67.2% | 81.1% | 4.6% | 75.6% | 98.6% |
| 2 | 6.1% | 83.6% | 90.1% | 9.0% | 93.9% | 99.8% |
| 4 | 12.0% | 91.8% | 95.0% | 17.5% | 98.5% | ≈ 100% |
| 8 | 23.3% | 96.0% | 97.5% | 32.8% | 99.6% | ≈ 100% |
| Needed for 99% | 59 | 29 | 19 | **51** | **6** | **2** |

The right half is what matters for an Asian option. The nominal dimension is 64 throughout, but the effective (truncation) dimension falls from 51 to 6 to 2.

**Measured comparison.** Arithmetic Asian call, $S_0=K=50$, $r=10\%$, $\sigma=40\%$, $T=1$, average of 64 equally spaced prices (excluding $S_0$). Reference value **5.6335**. Sobol' errors are the standard deviation over 50 random scramblings:

| Points | Monte Carlo standard error | Sobol', sequential | Sobol', Brownian bridge | Sobol', PCA | Sequential ÷ bridge |
|---:|---:|---:|---:|---:|---:|
| 256 | 0.533 | 0.155 | 0.0396 | 0.0372 | 3.9 |
| 1,024 | 0.267 | 0.048 | 0.0104 | 0.0075 | 4.6 |
| 4,096 | 0.133 | 0.0177 | 0.0036 | 0.0020 | 4.9 |
| 16,384 | 0.067 | 0.0109 | 0.0011 | 0.0004 | 10 |

(Each Sobol' error is itself uncertain by about 10%.) At 16,384 points the bridge error is 61 times smaller than Monte Carlo's, equivalent to about 3,800 times as many random paths. From 256 to 16,384 points, a factor of 64, the bridge error falls 37-fold: a rate of about $M^{-0.87}$, close to $1/M$.

> **Not a free lunch.** The bridge and PCA help when the payoff depends mainly on the broad shape of the path. For payoffs driven by individual increments (a cliquet, for example) sequential construction can be *better*. For many assets apply PCA to the asset correlation matrix as well.

### 10.9 Discrete Dividends: Escrowed Tree Against Vellekoop–Nieuwenhuis

**What is wrong with $S^*=S-\text{PV}(D)$?** Hull's method (Section 4.2), often called the *escrowed dividend* model, recombines and is easy to use. But it is a different model of the stock, not just a numerical device.

1. **The stock's volatility becomes inconsistent.** Only $S^*$ has constant volatility $\sigma^*$. Before the ex-date the stock itself has volatility

$$\sigma_S=\sigma^*\,\frac{S^*}S=\sigma^*\left(1-\frac{\text{PV}(D)}S\right)$$

In Example 21.5 that is 38.0% at $S=40$ and 38.7% at $S=60$, jumping to 40% on the ex-date. Worse, $S^*$ subtracts only dividends paid *during the option's life*. Two options on the same stock with different maturities therefore assume different stock processes at the same moment.

2. **It allows arbitrage across maturities.** Use the data of Question 21.12 (dividend \$2 at 1.5 months), 25% volatility for both models:

| American call maturing | Escrowed | Vellekoop–Nieuwenhuis |
|---|---:|---:|
| Just **before** the ex-date | 0.742 | 0.742 |
| Just **after** the ex-date | **0.672** | 0.742 |
| At 3 months | **0.689** | 0.757 |

The longer option can always be exercised when the shorter one matures, so it can never be worth less. The escrowed model breaks this rule: $S_0^*$ jumps from 20 to 18.01 as the maturity crosses the ex-date.

3. **$S^*$ can be negative.** If the present value of dividends exceeds $S_0$ (long-dated options, distressed stocks), then $S_0^*<0$ and no lognormal tree exists. Even when $S_0^*>0$, the model says $S$ can never fall below the present value of the dividends, however bad the news.

4. **The exercise boundary is distorted.** Exercise decisions around the ex-date compare $S$ with a continuation value computed under the wrong volatility. The effect is largest for calls just before the ex-date and puts just after it, where American value is concentrated.

**The Vellekoop–Nieuwenhuis (2006) method.** Give the *stock itself* a constant volatility $\sigma$ between dividends and let it drop by $D$ on the ex-date (Hull's Figure 21.8 process). Avoid the node explosion by never moving the nodes:

1. Build one ordinary recombining tree for the cum-dividend price, $S_0u^jd^{i-j}$, **ignoring dividends**.
2. Work backward as usual between dividend dates.
3. At each ex-date $t_k$, the option value cannot jump along a path, although the stock does. So

$$\boxed{V(t_k^-,S)=V(t_k^+,\,S-D)}\tag{10.13}$$

$S-D$ is generally not a node. Read $V(t_k^+,\cdot)$ by **interpolation** between neighbouring nodes.

4. Check early exercise on the correct side:

| | Best moment to exercise | Test |
|---|---|---|
| **Call** | Just *before* the ex-date, to receive the dividend | $V(t_k^-,S)=\max\{V(t_k^+,S-D),\,S-K\}$ |
| **Put** | Just *after*, when the stock has dropped | $V(t_k^+,S)=\max\{\text{continuation},\,K-S\}$, *before* applying (10.13) |

5. Continue to time zero. Several dividends need only several interpolations: the tree always has $i+1$ nodes at step $i$.

*Details.* Where $S<D$ the full dividend cannot be paid, so a rule is needed. The code pays $\min(S,D)$. If the ex-date falls between node dates, the code applies the dividend at the previous one, discounted to that date. Choosing $n$ so that the ex-date *is* a node date is better.

**Worked by hand: Question 21.12 with four steps.** Now the ex-date is exactly step 2. $\Delta t=1/16$, $u=1.0645$, $d=0.9394$, $p=0.4994$, discount factor 0.9981.

| Step 2, cum-dividend $S$ | $V(t^+,S)$ on the nodes | $S-D$ | $V(t^+,S-D)$, interpolated | Exercise, $S-20$ | $V(t^-,S)$ |
|---:|---:|---:|---:|---:|---:|
| 22.663 | 2.738 | 20.663 | $0.662+\frac{0.663}{2.663}(2.738-0.662)=1.179$ | 2.663 | **2.663*** |
| 20.000 | 0.662 | 18.000 | $\frac{0.350}{2.350}(0.662)=0.099$ | 0 | 0.099 |
| 17.650 | 0 | 15.650 | 0 | – | 0 |

Rolling back two more steps gives 1.377 and 0.049 at step 1 and **0.711** today.

**Comparison, both methods with the quoted volatility.**

*Example 21.5: American put, $S_0=52$, $K=50$, $\sigma=40\%$, $D=2.06$ at 3.5 months, $T=5$ months*

| Steps | Escrowed: American | European | V–N: American | European |
|---:|---:|---:|---:|---:|
| 5 | 4.440 | 4.319 | 4.878 | 4.647 |
| 10 | 4.163 | 3.951 | 4.590 | 4.444 |
| 50 | 4.208 | 4.051 | 4.442 | 4.289 |
| 100 | 4.214 | 4.064 | 4.393 | 4.239 |
| 1,000 | 4.220 | 4.075 | 4.371 | 4.221 |
| Independent check | – | **4.076** | **4.368** | **4.218** |

*Question 21.12: American call, $S_0=K=20$, $\sigma=25\%$, $D=2$ at 1.5 months, $T=3$ months*

| Steps | Escrowed: American | European | V–N: American | European |
|---:|---:|---:|---:|---:|
| 3 | 0.674 | 0.292 | 0.911 | 0.592 |
| 4 | 0.648 | 0.293 | 0.711 | 0.342 |
| 10 | 0.714 | 0.301 | 0.787 | 0.336 |
| 50 | 0.692 | 0.291 | 0.762 | 0.333 |
| 100 | 0.690 | 0.294 | 0.759 | 0.333 |
| 1,000 | 0.689 | 0.294 | 0.758 | 0.333 |
| Independent check | – | **0.294** | **0.757** | **0.333** |

(Checks: BSM on $S_0^*$ for the escrowed European; numerical integration over the ex-date price for the V–N European; an implicit finite difference grid with the same jump condition for the V–N American.)

**Read the tables carefully.**

- **The two columns converge to different numbers because they are different models.** V–N applies $\sigma$ to all of $S_0$; the escrowed model applies it only to $S_0^*$. Same quoted volatility, less total risk, lower price. This is not discretisation error.
- **V–N needs more steps.** Linear interpolation of a convex function is biased upward, and a misaligned ex-date hurts: with 3 steps Question 21.12 gives 0.911 against 0.757. In Example 21.5, $n$ should be a multiple of 10.
- **Hull's answers of \$4.44 and \$0.67 remain the right answers to his questions**, which specify his method.

**Recalibrate before blaming the model.** Hull's footnote 6 notes that quoted volatilities are normally implied from the same model. Choose $\sigma^*$ so that the escrowed model matches the V–N *European* price, then compare the *American* prices:

| | $\sigma$ (V–N) | Matching $\sigma^*$ | Rule of thumb $\sigma S_0/S_0^*$ | V–N American | Escrowed American at $\sigma^*$ | Gap left |
|---|---:|---:|---:|---:|---:|---:|
| Example 21.5 (put) | 40% | 41.15% | 41.60% | 4.368 | 4.363 | 0.005 |
| Question 21.12 (call) | 25% | 26.38% | 27.77% | 0.757 | 0.728 | **0.030** |

Recalibration removes nearly all of the difference for the put but leaves 4% for the call, whose value rests on exercise just before a large dividend. That remaining gap is the genuine model error.

| Use | When |
|---|---|
| Escrowed ($S^*$) | Small dividends, one maturity, volatility implied from the same model |
| Vellekoop–Nieuwenhuis | Large or several dividends, American calls near an ex-date, one volatility surface across maturities |

---

## 11. Complete Worked Solutions to All Practice Questions (21.1–21.30)

*Problem statements are condensed, with all parameters preserved. Tree nodes are listed from highest to lowest price, and \* marks early exercise. "Converged" values are given so that you can see how rough a small tree is.*

---

### Question 21.1
**Problem:** Which of delta, gamma, vega, theta and rho can be estimated for an American option from a single binomial tree?

**Solution:** **Delta, gamma and theta.** They are changes with respect to $S$ and $t$, which vary *within* the tree. **Vega and rho** are changes with respect to $\sigma$ and $r$, which are constant throughout a tree, so each needs a second tree with the parameter bumped and the same number of steps.

---

### Question 21.2
**Problem:** American put, non-dividend-paying stock: $S_0=K=60$, $r=10\%$, $\sigma=45\%$, $T=3$ months, monthly steps.

**Solution:** $u=e^{0.45\sqrt{1/12}}=1.1387$, $d=0.8782$, $a=1.0084$, $p=0.4997$, discount factor 0.9917.

| Step | Stock price / option value |
|---|---|
| 3 | 88.59 / 0; 68.32 / 0; 52.69 / 7.31; 40.64 / 19.36 |
| 2 | 77.80 / 0; 60.00 / 3.63; 46.27 / **13.73*** (hold: 13.23) |
| 1 | 68.32 / 1.80; 52.69 / 8.61 |
| 0 | 60.00 / **5.16** |

**Answer: \$5.16** (converged: 4.74).

---

### Question 21.3
**Problem:** Explain how the control variate technique is implemented when a tree is used to value American options.

**Solution:**

1. Value the American option with the tree: $f_A$.
2. Value the matching **European** option with the *same* tree: $f_E$.
3. Compute the European price analytically: $f_{\text{BSM}}$.
4. Report $f_A+(f_{\text{BSM}}-f_E)$.

It assumes that the tree makes the same error on both options. Section 4.4 shows when that is and is not accurate.

---

### Question 21.4
**Problem:** 9-month American call on corn futures: $F_0=198$, $K=200$, $r=8\%$, $\sigma=30\%$, 3-month steps.

**Solution:** For futures $a=1$. $u=e^{0.3\sqrt{0.25}}=1.1618$, $d=0.8607$, $p=(1-0.8607)/(1.1618-0.8607)=0.4626$, discount factor 0.9802.

| Step | Futures price / option value |
|---|---|
| 3 | 310.53 / 110.53; 230.04 / 30.04; 170.42 / 0; 126.25 / 0 |
| 2 | 267.27 / **67.27*** (hold: 65.94); 198.00 / 13.62; 146.68 / 0 |
| 1 | 230.04 / 37.68; 170.42 / 6.18 |
| 0 | 198.00 / **20.34** |

**Answer: 20.3 cents** (converged: 18.70).

---

### Question 21.5
**Problem:** An option pays the excess of the final stock price over the average price during its life. Can the binomial tree approach value it?

**Solution:** **No, not in its basic form.** The payoff depends on the *path*, not just the final node. Many paths lead to the same node with different averages, so there is no single option value to store there and backward induction fails.

Monte Carlo simulation is the natural method. (A tree can be extended by storing values for a range of averages at each node, as Hull describes in Chapter 27.)

---

### Question 21.6
**Problem:** Explain: "For a dividend-paying stock, the tree for the stock price does not recombine; but the tree for the stock price less the present value of future dividends does recombine."

**Solution:** Suppose a dollar dividend $D$ is paid. Just after it, neighbouring nodes are at $S_0u-D$ and $S_0d-D$. A down move from the first gives $(S_0u-D)d=S_0-Dd$. An up move from the second gives $(S_0d-D)u=S_0-Du$. These differ, so **the tree for $S$ does not recombine**.

$S^*$, the price less the present value of future dividends, does not jump on the ex-dividend date: the price falls by $D$ and the present value being subtracted falls by $D$ as well. $S^*$ follows an ordinary multiplicative process with constant $u$ and $d$, so up-down equals down-up and **its tree recombines**.

---

### Question 21.7
**Problem:** Show that CRR probabilities are negative when the condition in footnote 8 holds, $\sigma<\lvert(r-q)\sqrt{\Delta t}\rvert$.

**Solution:**

$$p=\frac{e^{(r-q)\Delta t}-e^{-\sigma\sqrt{\Delta t}}}{e^{\sigma\sqrt{\Delta t}}-e^{-\sigma\sqrt{\Delta t}}},\qquad1-p=\frac{e^{\sigma\sqrt{\Delta t}}-e^{(r-q)\Delta t}}{e^{\sigma\sqrt{\Delta t}}-e^{-\sigma\sqrt{\Delta t}}}$$

The denominators are positive.

- **Case $r>q$.** The condition says $(r-q)\sqrt{\Delta t}>\sigma$, so $(r-q)\Delta t>\sigma\sqrt{\Delta t}$. The numerator of $1-p$ is negative, so $1-p<0$.
- **Case $r<q$.** The condition says $-(r-q)\sqrt{\Delta t}>\sigma$, so $(r-q)\Delta t<-\sigma\sqrt{\Delta t}$. The numerator of $p$ is negative, so $p<0$. ∎

**Meaning:** the forward price lies outside $[Sd,Su]$. The cure is a smaller step: $\Delta t<\sigma^2/(r-q)^2$. In Example 21.6 that limit is $0.04^2/0.04^2=1$ year.

---

### Question 21.8
**Problem:** Use stratified sampling with 100 trials to improve the estimate of $\pi$ in Business Snapshot 21.1.

**Solution:** Divide the unit square into a $10\times10$ grid and place one dart at the centre of each cell, at coordinates $0.05,0.15,\ldots,0.95$.

A centre lies in the circle if $(x-0.5)^2+(y-0.5)^2<0.25$. In one quadrant the distances from the centre are $0.05,0.15,0.25,0.35,0.45$. Of the 25 combinations, 5 fail: $(0.45,0.25)$, $(0.45,0.35)$, their mirror images, and $(0.45,0.45)$. So 20 of 25 are inside, or **80 of 100**.

$$\hat\pi=4\times0.80=\mathbf{3.20}$$

The error is 0.06, against a standard error of 0.164 for 100 random darts. With a *random* point in each cell instead, the standard error is 0.085, about half. A $100\times100$ grid gives 3.144.

---

### Question 21.9
**Problem:** Why can't Monte Carlo simulation easily be used for American-style derivatives?

**Solution:** At each possible exercise date the holder compares the exercise value with the **expected value of continuing**. Simulation runs *forward*, so when a path reaches a given time and price, the continuation value there is unknown. A tree or grid works *backward*, so it is already known.

Estimating it by brute force needs a new simulation at every point of every path, which grows exponentially with the number of exercise dates. The practical answer is regression (Section 10.1).

---

### Question 21.10
**Problem:** 9-month American put, non-dividend-paying stock: $S_0=50$, $K=49$, $r=5\%$, $\sigma=30\%$, three steps.

**Solution:** $u=1.1618$, $d=0.8607$, $a=e^{0.0125}=1.0126$, $p=0.5043$, discount factor 0.9876.

| Step | Stock price / option value |
|---|---|
| 3 | 78.42 / 0; 58.09 / 0; 43.04 / 5.96; 31.88 / 17.12 |
| 2 | 67.49 / 0; 50.00 / 2.92; 37.04 / **11.96*** (hold: 11.35) |
| 1 | 58.09 / 1.43; 43.04 / 7.31 |
| 0 | 50.00 / **4.29** |

**Answer: \$4.29** (converged: 3.90).

---

### Question 21.11
**Problem:** 9-month American call on wheat futures: $F_0=400$, $K=420$, $r=6\%$, $\sigma=35\%$, three steps. Estimate delta.

**Solution:** $a=1$, $u=e^{0.35\times0.5}=1.1912$, $d=0.8395$, $p=0.4564$, discount factor 0.9851.

| Step | Futures price / option value |
|---|---|
| 3 | 676.18 / 256.18; 476.50 / 56.50; 335.78 / 0; 236.62 / 0 |
| 2 | 567.63 / **147.63*** (hold: 145.43); 400.00 / 25.40; 281.88 / 0 |
| 1 | 476.50 / 79.97; 335.78 / 11.42 |
| 0 | 400.00 / **42.07** |

$$\Delta=\frac{79.971-11.419}{476.498-335.783}=\mathbf{0.487}$$

**Answer: 42.07 cents, delta 0.487** (converged price: 38.60).

---

### Question 21.12
**Problem:** 3-month American call: $S_0=K=20$, $r=3\%$, $\sigma=25\%$, dividend \$2 in 1.5 months, three steps.

**Solution:** PV of dividend: $2e^{-0.03\times0.125}=1.9925$, so $S_0^*=18.0075$. At 1 month the PV is $2e^{-0.03\times0.04167}=1.9975$.

$u=1.0748$, $d=0.9304$, $a=1.0025$, $p=0.4993$, discount factor 0.9975.

| Step | $S^*$ | $S$ | Option value |
|---|---|---|---|
| 3 | 22.36; 19.36; 16.75; 14.50 | Same | 2.36; 0; 0; 0 |
| 2 | 20.80; 18.01; 15.59 | Same | 1.18; 0; 0 |
| 1 | 19.36; 16.75 | 21.35; 18.75 | **1.35*** (hold: 0.59); 0 |
| 0 | 18.01 | 20.00 | **0.674** |

At the upper 1-month node, exercising captures $21.35-20=1.35$ *before* the \$2 dividend is lost. The value today is $0.9975\times0.4993\times1.3526=0.674$.

**Answer: \$0.67** (1,000 steps: 0.689). Under the constant-volatility model for $S$ itself the value is 0.757; Section 10.9 explains the difference.

---

### Question 21.13
**Problem:** 1-year American put, non-dividend-paying stock: $S_0=20$, $K=18$, $r=15\%$, $\sigma=40\%$, four 3-month steps. Verify the final and penultimate nodes, value the European option, and apply the control variate.

**Solution:** $u=1.2214$, $d=0.8187$, $a=1.0382$, $p=0.5451$, discount factor 0.9632.

| Step | Stock price | American | European |
|---|---|---|---|
| 4 | 44.51; 29.84; 20.00; 13.41; 8.99 | 0; 0; 0; 4.59; 9.01 | Same |
| 3 | 36.44; 24.43; 16.37; 10.98 | 0; 0; 2.01; **7.02*** | 0; 0; 2.01; 6.36 |
| 2 | 29.84; 20.00; 13.41 | 0; 0.88; **4.59*** | 0; 0.88; 3.84 |
| 1 | 24.43; 16.37 | 0.39; 2.48 | 0.39; 2.15 |
| 0 | 20.00 | **1.288** | **1.144** |

**Verification.** Final: $18-13.41=4.59$ and $18-8.99=9.01$. ✓ Penultimate, at 16.37: hold is $0.9632(0.5451\times0+0.4549\times4.594)=2.01$, above the exercise value of 1.63. At 10.98: hold is $0.9632(0.5451\times4.594+0.4549\times9.013)=6.36$, below the exercise value of 7.02, so exercise. ✓

**Control variate.** BSM gives 1.103:

$$1.288+(1.103-1.144)=\mathbf{1.247}$$

> **Reality check.** The converged value is **1.292**. The raw tree happened to be almost exact (error −0.004), while the European tree was off by +0.041, so here the control variate makes the estimate *worse* (error −0.045). The question asks for the technique and 1.247 is the requested answer, but the "improvement" is not guaranteed.

---

### Question 21.14
**Problem:** 2-month American put on an index: $S_0=484$, $K=480$, $r=10\%$, $q=3\%$, $\sigma=25\%$, four half-month steps.

**Solution:** $\Delta t=1/24$, $u=1.0524$, $d=0.9502$, $a=e^{0.07/24}=1.0029$, $p=0.5159$, discount factor 0.9958.

| Step | Index / option value |
|---|---|
| 4 | 593.60 / 0; 536.01 / 0; 484.00 / 0; 437.04 / 42.96; 394.63 / 85.37 |
| 3 | 564.07 / 0; 509.34 / 0; 459.92 / 20.71; 415.30 / **64.70*** |
| 2 | 536.01 / 0; 484.00 / 9.99; 437.04 / **42.96*** |
| 1 | 509.34 / 4.81; 459.92 / 25.84 |
| 0 | 484.00 / **14.93** |

**Answer: 14.93 index points** (converged: 15.45).

---

### Question 21.15
**Problem:** How can the control variate approach improve the estimate of an American option's delta when a tree is used?

**Solution:** Apply the same idea to delta itself. From one tree estimate the American delta $\Delta_A$ and the European delta $\Delta_E$. The true European delta $\Delta_{\text{BSM}}$ is known, so

$$\Delta_A+(\Delta_{\text{BSM}}-\Delta_E)$$

**Numbers for the running example, five steps:** $\Delta_A=-0.4145$, $\Delta_E=-0.3931$, $\Delta_{\text{BSM}}=N(d_1)-1=-0.3857$. The estimate is $-0.4145+(-0.3857+0.3931)=\mathbf{-0.407}$.

The accurate value is $-0.414$, so in this case the raw delta was already excellent and nothing was gained. As with prices, the method helps when the American and European errors are similar.

---

### Question 21.16
**Problem:** A European call is valued by Monte Carlo with stochastic volatility. How could the control variate and antithetic techniques be used? Why are six values needed per trial when both are used?

**Solution:** Two random series are needed: $\epsilon_1$ for the stock price and $\epsilon_2$ for the volatility.

**Control variate.** Use the same option with *constant* volatility as $B$. Its exact price is BSM. With the same $\epsilon_1$, estimate $f_A=f_A^*-f_B^*+f_B$.

**Antithetic.** Reverse the signs of each series:

| Value | Volatility | Stock draws | Volatility draws |
|---:|---|---|---|
| 1 | Stochastic | $+\epsilon_1$ | $+\epsilon_2$ |
| 2 | Stochastic | $-\epsilon_1$ | $+\epsilon_2$ |
| 3 | Stochastic | $+\epsilon_1$ | $-\epsilon_2$ |
| 4 | Stochastic | $-\epsilon_1$ | $-\epsilon_2$ |
| 5 | Constant | $+\epsilon_1$ | Not used |
| 6 | Constant | $-\epsilon_1$ | Not used |

The stochastic volatility option needs **four** values (two signs for each of two series). The constant volatility option uses only $\epsilon_1$, so it needs **two**. The total is **six**. Each trial contributes

$$\tfrac14(V_1+V_2+V_3+V_4)-\tfrac12(V_5+V_6)+f_{\text{BSM}}$$

If the two series are correlated, build the pair for each sign combination so that the assumed correlation is preserved.

---

### Question 21.17
**Problem:** How do equations (21.27) to (21.30) change for an American *call* on a *currency* with the implicit method?

**Solution:** Set $q=r_f$ and change the boundaries.

$$a_jf_{i,j-1}+b_jf_{i,j}+c_jf_{i,j+1}=f_{i+1,j}$$

$$a_j=\tfrac12(r-r_f)j\Delta t-\tfrac12\sigma^2j^2\Delta t,\quad b_j=1+\sigma^2j^2\Delta t+r\Delta t,\quad c_j=-\tfrac12(r-r_f)j\Delta t-\tfrac12\sigma^2j^2\Delta t$$

| Equation | Put on a stock | Call on a currency |
|---|---|---|
| (21.28) maturity | $\max(K-j\Delta S,0)$ | $f_{N,j}=\max(j\Delta S-K,0)$ |
| (21.29) $S=0$ | $K$ | $f_{i,0}=0$ |
| (21.30) $S=S_{\max}$ | 0 | $f_{i,M}=M\Delta S-K$ |

The early exercise test becomes $f_{i,j}\ge j\Delta S-K$.

---

### Question 21.18
**Problem:** American put: $S_0=20$, $K=21$, $r=10\%$, $\sigma=30\%$, $T=4$ months. Use the explicit method with $\Delta S=4$ and $\Delta t=1$ month.

**Solution:** Take $S_{\max}=40$, so $M=10$, $N=4$ and $S_0$ is at $j=5$. With $1+r\Delta t=1.00833$:

| $j$ | $S$ | $a_j^*$ | $b_j^*$ | $c_j^*$ |
|---:|---:|---:|---:|---:|
| 3 | 12 | 0.0211 | 0.9248 | 0.0459 |
| 4 | 16 | 0.0430 | 0.8727 | 0.0760 |
| **5** | **20** | **0.0723** | **0.8058** | **0.1136** |
| 6 | 24 | 0.1091 | 0.7240 | 0.1587 |
| 7 | 28 | 0.1533 | 0.6273 | 0.2112 |
| 8 | 32 | 0.2050 | 0.5157 | 0.2711 |
| 9 | 36 | 0.2640 | 0.3893 | 0.3384 |

All are positive for $j\ge2$. (At $j=1$, $a_1^*=-0.0004$, which is harmless because those nodes are exercised.)

| Stock price | 4 months left | 3 | 2 | 1 | 0 |
|---:|---:|---:|---:|---:|---:|
| 36 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 32 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 |
| 28 | 0.07 | 0.04 | 0.02 | 0.00 | 0.00 |
| 24 | 0.38 | 0.30 | 0.21 | 0.11 | 0.00 |
| **20** | **1.56** | 1.44 | 1.31 | 1.17 | 1.00 |
| 16 | 5.00 | 5.00 | 5.00 | 5.00 | 5.00 |
| 12 | 9.00 | 9.00 | 9.00 | 9.00 | 9.00 |
| 8, 4, 0 | 13, 17, 21 | Same | Same | Same | Same |

*Sample calculation* (1 month left, $S=20$): $0.0723\times5+0.8058\times1+0.1136\times0=1.17$, above the exercise value of 1.

**Answer: \$1.56** (converged: 1.66).

---

### Question 21.19
**Problem:** Copper spot is \$0.60. Futures: 0.59 (3 months), 0.57 (6), 0.54 (9), 0.50 (12). $\sigma=40\%$, $r=6\%$. Value a 1-year American call with $K=0.60$ using four 3-month steps.

**Solution:** The futures price is the risk-neutral expected spot price. So the growth factor in each step is the ratio of successive futures prices:

| Step | Growth factor $a$ | $p=(a-d)/(u-d)$ |
|---|---:|---:|
| 1 | $0.59/0.60=0.9833$ | 0.4088 |
| 2 | $0.57/0.59=0.9661$ | 0.3660 |
| 3 | $0.54/0.57=0.9474$ | 0.3195 |
| 4 | $0.50/0.54=0.9259$ | 0.2662 |

$u=e^{0.4\times0.5}=1.2214$, $d=0.8187$, discount factor $e^{-0.015}=0.9851$. This is the time-dependent tree of Section 6.1: same geometry, changing probabilities.

| Step | Spot price / option value |
|---|---|
| 4 | 1.335 / 0.735; 0.895 / 0.295; 0.600 / 0; 0.402 / 0; 0.270 / 0 |
| 3 | 1.093 / **0.493***; 0.733 / **0.133*** (hold: 0.077); 0.491 / 0; 0.329 / 0 |
| 2 | 0.895 / **0.295*** (hold: 0.244); 0.600 / 0.042; 0.402 / 0 |
| 1 | 0.733 / **0.1328*** (hold: 0.1325); 0.491 / 0.015 |
| 0 | 0.600 / **0.062** |

**Answer: \$0.062 per pound.** Exercise happens early almost everywhere in the money, because the falling futures curve acts like a large yield on copper.

---

### Question 21.20
**Problem:** Use the tree of 21.19 to value a security paying $x^2$ in 1 year, where $x$ is the copper price.

**Solution:** European, with the same probabilities. Final payoffs are $x^2$:

| Step | Value, highest node first |
|---|---|
| 4 | 1.7831; 0.8012; 0.3600; 0.1618; 0.0727 |
| 3 | 1.0468; 0.4703; 0.2113; 0.0950 |
| 2 | 0.6447; 0.2897; 0.1302 |
| 1 | 0.4134; 0.1857 |
| 0 | **0.275** |

**Answer: \$0.275.**

*Analytic check.* If $x$ is lognormal with mean 0.50, then $E(x^2)=0.50^2e^{\sigma^2T}=0.25e^{0.16}$ and the value is $0.25e^{0.16-0.06}=0.276$. ✓

---

### Question 21.21
**Problem:** When do the boundary conditions at $S=0$ and $S\to\infty$ affect the derivative price in the explicit finite difference method?

**Solution:** In the explicit method $f_{0,j}$ depends on nodes $j-1,j,j+1$ at step 1, on $j-2,\ldots,j+2$ at step 2, and so on: a **cone** that widens by one node on each side per step.

- The $S=0$ boundary matters only if the cone reaches it before maturity, $j_0\le N-1$, where $j_0=S_0/\Delta S$.
- The $S_{\max}$ boundary matters only if $M-j_0\le N-1$.

If the current price is at least $N$ grid steps from both edges, the cone meets them only at maturity, where the payoff applies anyway, so **the boundary conditions have no effect**. In Example 21.11, $j_0=M-j_0=N=10$, so they do not affect the 4.26. This is why a trinomial tree needs no boundary conditions.

---

### Question 21.22
**Problem:** How would you use the antithetic variable method to improve the estimate in Business Snapshot 21.2 and Table 21.2?

**Solution:** In each row use the same draw with both signs.

- Put `=NORMSINV(RAND())` in its own cell, giving $\epsilon$.
- Compute two stock prices, one with $+\epsilon$ and one with $-\epsilon$:

$$S_T^{\pm}=S_0\exp\left[\left(r-\frac{\sigma^2}2\right)T\pm\sigma\epsilon\sqrt T\right]$$

- Compute both discounted payoffs and record their **average**.
- The estimate is the mean of the 1,000 averages. The standard error is *their* standard deviation divided by $\sqrt{1000}$.

**Gain.** The standard deviation of the pair average is 4.00, so the standard error with 1,000 pairs is 0.126. With 2,000 independent draws it would be $7.42/\sqrt{2000}=0.166$.

---

### Question 21.23
**Problem:** A 3-year convertible bond with face value \$25 can be exchanged for two shares at any time. The company can call it, forcing conversion, when the share price is at least \$18, and will do so at the earliest opportunity. Interest rates are constant and there is no default risk. Give the boundary conditions and describe a finite difference valuation.

**Solution:** The hint is that the call puts a *ceiling* on the grid: conversion is forced as soon as $S=18$, so set $S_{\max}=18$.

| Edge | Value | Reason |
|---|---|---|
| $S=18$, any time | $2\times18=\mathbf{36}$ | Forced conversion |
| $t=T$, $S<18$ | $\max(25,\,2S)$ | Redeem or convert |
| $S=0$ | $25e^{-r(T-t)}$ | Conversion is worthless; riskless face value remains |

**Method.** Choose $\Delta S$ so that 18 and the current price are grid points (for example $\Delta S=1$). Starting from $T$, solve (21.27) at each time with these edges. At each node apply the holder's conversion right:

$$f_{i,j}=\max(f_{i,j},\;2j\Delta S)$$

The implicit method is safest, and the grid also gives delta and gamma. (The bond is treated as paying no coupons, since none are mentioned.)

**Illustrative values** ($r=5\%$, $\sigma=30\%$, no dividends):

| Share price | 8 | 10 | 12 | 15 |
|---|---:|---:|---:|---:|
| Convertible value | 23.15 | 24.93 | 27.25 | 31.39 |
| Same bond without the issuer's call | 23.19 | 25.06 | 27.52 | 32.05 |

The second row is $25e^{-0.15}$ plus two calls with strike 12.50. The issuer's call costs holders more as $S$ nears 18.

---

### Question 21.24
**Problem:** Give formulas for three random samples from standard normal distributions when the correlation between samples $i$ and $j$ is $\rho_{i,j}$.

**Solution:** Let $x_1,x_2,x_3$ be independent standard normal samples. By Cholesky decomposition:

$$\epsilon_1=x_1$$

$$\epsilon_2=\rho_{1,2}\,x_1+\sqrt{1-\rho_{1,2}^2}\;x_2$$

$$\epsilon_3=\alpha_1x_1+\alpha_2x_2+\alpha_3x_3$$

$$\alpha_1=\rho_{1,3},\qquad\alpha_2=\frac{\rho_{2,3}-\rho_{1,2}\rho_{1,3}}{\sqrt{1-\rho_{1,2}^2}},\qquad\alpha_3=\sqrt{1-\alpha_1^2-\alpha_2^2}$$

**Check:** $\text{cov}(\epsilon_2,\epsilon_3)=\rho_{1,2}\rho_{1,3}+\sqrt{1-\rho_{1,2}^2}\,\alpha_2=\rho_{2,3}$. ✓ If $\alpha_1^2+\alpha_2^2>1$, the three correlations are inconsistent.

---

### Question 21.25
**Problem:** American put on the Swiss franc: $S_0=0.81$, $K=0.80$, $r=6\%$, $r_f=3\%$, $\sigma=10\%$, $T=1$, three steps. Estimate delta.

**Solution:** $\Delta t=1/3$, $u=1.0594$, $d=0.9439$, $a=e^{0.03/3}=1.0101$, $p=0.5726$, discount factor 0.9802.

| Step | Exchange rate / option value |
|---|---|
| 3 | 0.9632 / 0; 0.8581 / 0; 0.7646 / 0.0354; 0.6812 / 0.1188 |
| 2 | 0.9091 / 0; 0.8100 / 0.0148; 0.7217 / **0.0783*** (hold: 0.0697) |
| 1 | 0.8581 / 0.0062; 0.7646 / 0.0412 |
| 0 | 0.8100 / **0.0207** |

$$\Delta=\frac{0.0062-0.0412}{0.8581-0.7646}=\mathbf{-0.373}$$

*(Unrounded inputs; the rounded ones shown give −0.374.)*

**Answer: \$0.0207, delta −0.373** (converged price: 0.0192).

---

### Question 21.26
**Problem:** 1-year American call on silver futures: $F_0=8.50$, $K=9.00$, $r=12\%$, $\sigma=25\%$, four 3-month steps. Verify the final and penultimate nodes, value the European option, and apply the control variate.

**Solution:** $a=1$, $u=e^{0.125}=1.1331$, $d=0.8825$, $p=0.4688$, discount factor 0.9704.

| Step | Futures price | American | European |
|---|---|---|---|
| 4 | 14.01; 10.91; 8.50; 6.62; 5.16 | 5.01; 1.91; 0; 0; 0 | Same |
| 3 | 12.37; 9.63; 7.50; 5.84 | **3.37***; 0.87; 0; 0 | 3.27; 0.87; 0; 0 |
| 2 | 10.91; 8.50; 6.62 | 1.98; 0.40; 0 | 1.94; 0.40; 0 |
| 1 | 9.63; 7.50 | 1.11; 0.18 | 1.08; 0.18 |
| 0 | 8.50 | **0.596** | **0.586** |

**Verification.** Final: $14.01-9=5.01$ and $10.91-9=1.91$. ✓ Penultimate, at 12.37: hold is $0.9704(0.4688\times5.014+0.5312\times1.914)=3.27$, below $12.37-9=3.37$, so exercise. At 9.63: hold is $0.9704(0.4688\times1.914)=0.87$, above 0.63. ✓

**Control variate.** Black's model gives 0.570:

$$0.596+(0.570-0.586)=\mathbf{0.580}$$

The converged value is 0.586. The error moves from $+0.009$ to $-0.007$: a small improvement.

---

### Question 21.27
**Problem:** For the alternative trees of Section 21.4: (a) show that the binomial model exactly matches the mean and variance of the change in $\ln S$; (b) show that the trinomial model matches them when terms of order $(\Delta t)^2$ and higher are ignored; (c) construct a trinomial tree with probabilities 1/6, 2/3, 1/6 and $m^2=ud$ that matches exactly.

**Solution:** Write $\nu=r-q-\sigma^2/2$. The targets are mean $\nu\Delta t$ and variance $\sigma^2\Delta t$.

**(a)** $\ln S$ changes by $\nu\Delta t\pm\sigma\sqrt{\Delta t}$, each with probability 0.5.

- Mean: $\nu\Delta t$. ✓
- Variance: the deviation from the mean is always $\pm\sigma\sqrt{\Delta t}$, so the variance is $\sigma^2\Delta t$. ✓ Both are exact.

**(b)** $\ln S$ changes by $\pm\sigma\sqrt{3\Delta t}$ or 0.

- Mean: $(p_u-p_d)\,\sigma\sqrt{3\Delta t}=2\sqrt{\dfrac{\Delta t}{12\sigma^2}}\,\nu\,\sigma\sqrt{3\Delta t}=\nu\Delta t$. ✓ Exact.
- Second moment: $(p_u+p_d)\,3\sigma^2\Delta t=\tfrac13\times3\sigma^2\Delta t=\sigma^2\Delta t$.
- Variance: $\sigma^2\Delta t-\nu^2(\Delta t)^2$, which equals $\sigma^2\Delta t$ when terms in $(\Delta t)^2$ are ignored. ✓

**(c)** The condition $m^2=ud$ makes $\ln m$ the midpoint of $\ln u$ and $\ln d$. Write $\ln u=\ln m+h$ and $\ln d=\ln m-h$.

- Mean: with symmetric probabilities it is $\ln m$, so $\ln m=\nu\Delta t$.
- Variance: $\tfrac16h^2+\tfrac16h^2=\tfrac13h^2=\sigma^2\Delta t$, so $h=\sigma\sqrt{3\Delta t}$.

$$\boxed{m=e^{(r-q-\sigma^2/2)\Delta t},\qquad u=e^{(r-q-\sigma^2/2)\Delta t+\sigma\sqrt{3\Delta t}},\qquad d=e^{(r-q-\sigma^2/2)\Delta t-\sigma\sqrt{3\Delta t}}}$$

Both moments match exactly and probabilities can never be negative. The price is that the tree is no longer centred on $S_0$. (These weights, with nodes at $0,\pm\sqrt3$ standard deviations, are the three-point Gauss–Hermite rule: the fourth moment is matched too.)

---

### Question 21.28
**Problem:** Put on an index: $S_0=K=900$, $r=5\%$, $q=2\%$, $T=2$ years. Study convergence for (a) European and (b) American options with $\sigma=20\%$, (c) the American price with a control variate, and (d) the implied volatility if the American price is 85.0.

**Solution:** BSM gives **71.339** for the European option. The converged American value is **78.21**. The question asks for charts from DerivaGem; the table gives the same data from the Python tree, and the code below draws the charts.

| Steps | (a) European | (b) American | (c) American, control variate | (d) Implied volatility (%) |
|---:|---:|---:|---:|---:|
| 1 | 92.764 | 92.764 | 71.339 | 18.67 |
| 2 | 60.372 | 73.590 | 84.557 | 22.66 |
| 3 | 78.713 | 83.203 | 75.830 | 20.35 |
| 4 | 65.554 | 75.514 | 81.299 | 22.10 |
| 5 | 75.751 | 81.606 | 77.195 | 20.70 |
| 10 | 68.963 | 77.101 | 79.477 | 21.72 |
| 11 | 73.332 | 79.725 | 77.733 | 21.11 |
| 20 | 70.142 | 77.641 | 78.838 | 21.59 |
| 21 | 72.379 | 78.989 | 77.950 | 21.27 |
| 50 | 70.859 | 77.991 | 78.472 | 21.51 |
| 51 | 71.766 | 78.547 | 78.120 | 21.38 |
| 100 | 71.099 | 78.102 | 78.343 | 21.48 |
| 500 | 71.291 | 78.187 | 78.235 | 21.46 |
| Limit | **71.339** | **78.21** | **78.21** | **21.46** |

**(a), (b)** Both zigzag: too high for odd steps, too low for even steps. The American errors are smaller, about half the European ones for even counts.

**(c)** The zigzag **reverses**, because the control variate over-corrects. It helps for odd counts (51 steps: error $+0.34$ becomes $-0.09$). For even counts it does not (50 steps: $-0.22$ becomes $+0.26$).

**(d)** The implied volatility zigzags in the *opposite* direction to the price: when the tree overprices, a lower volatility is enough to reach 85. It settles near 21.46%, and is within 0.1 points of that from about 50 steps.

```python
import matplotlib.pyplot as plt          # uses tree() and bsm() from Section 12
a = (900, 900, 2, .05, .02, .20); steps = range(1, 51)
iv = lambda n: brentq(lambda s: tree(*a[:5], s, n, -1)[0] - 85, .05, .6)
eu = [tree(*a, n, -1, False)[0] for n in steps]
am = [tree(*a, n, -1)[0] for n in steps]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(steps, eu, label="European"); ax[0].plot(steps, am, label="American")
ax[0].plot(steps, [x + bsm(*a, -1) - y for x, y in zip(am, eu)],
           label="American, control variate")
ax[0].set(xlabel="Steps", ylabel="Price"); ax[0].legend()
ax[1].plot(steps, [100*iv(n) for n in steps])
ax[1].set(xlabel="Steps", ylabel="Implied volatility (%)")
plt.tight_layout(); plt.show()
```

---

### Question 21.29
**Problem:** Estimate delta, gamma and theta from the tree in Example 21.3 and interpret them.

**Solution:** $\Delta t=1/12$.

$$\Delta=\frac{33.64-6.13}{327.14-275.11}=\mathbf{0.529}$$

$$\Gamma=\frac{\dfrac{56.73-12.90}{356.73-300}-\dfrac{12.90-0}{300-252.29}}{\frac12(356.73-252.29)}=\frac{0.7727-0.2703}{52.22}=\mathbf{0.0096}$$

$$\Theta=\frac{12.90-19.16}{2/12}=\mathbf{-37.6}\text{ per year}=-0.103\text{ per calendar day}$$

| Greek | Interpretation |
|---|---|
| Delta | If the futures price rises by 1, the option gains about 0.529. Hedge a short call with 0.529 long futures per option |
| Gamma | If the futures price rises by 1, delta rises by about 0.0096 |
| Theta | If a day passes and the futures price does not move, the option loses about 0.103 |

These are rough: with 50 steps the estimates are 0.525, 0.0077 and −29.6 per year.

---

### Question 21.30
**Problem:** How much is gained from exercising early at the lowest node at the 9-month point in Example 21.4?

**Solution:** The node has $S=1.3448$.

- Exercise: $1.6000-1.3448=0.2552$.
- Hold: $e^{-0.08\times0.25}(0.4642\times0.1721+0.5358\times0.3335)=0.2535$.

**Gain: $0.2552-0.2535=\mathbf{\$0.0018}$ per unit of foreign currency** (unrounded inputs).

*Cross-check.* Both later nodes are in the money, so holding is the same as a forward sale: it is worth $Ke^{-r\Delta t}-Se^{-r_f\Delta t}=1.5683-1.3149=0.2535$. The gain is the interest on the strike, $1.6(1-e^{-0.02})=0.0317$, less the foreign interest given up, $1.3448(1-e^{-0.0225})=0.0299$.

---

## 12. Python Toolkit

Self-contained; needs only `numpy` and `scipy`. The assertions reproduce the chapter's main results, including the extensions of Sections 6.3 and 10.4–10.9.

```python
import numpy as np
from math import log, sqrt, exp
from scipy.stats import norm, qmc
from scipy.linalg import solve_banded
from scipy.optimize import brentq

def bsm(S, K, T, r, q, sig, cp=1):
    """European option value; cp = +1 for a call, -1 for a put."""
    d1 = (log(S/K) + (r - q + sig**2/2)*T) / (sig*sqrt(T))
    d2 = d1 - sig*sqrt(T)
    return cp*(S*exp(-q*T)*norm.cdf(cp*d1) - K*exp(-r*T)*norm.cdf(cp*d2))

def tree(S, K, T, r, q, sig, n, cp=1, american=True, equal_p=False,
         div=None, growth=None, payoff=None):
    """Binomial tree. div = (amount, time) uses the S* method of Section 21.3;
    growth = list of one-step growth factors a (Section 21.5).
    Returns (price, asset levels, option levels, continuation levels)."""
    dt = T/n
    if equal_p:
        m = (r - q - sig**2/2)*dt
        u, d = exp(m + sig*sqrt(dt)), exp(m - sig*sqrt(dt))
    else:
        u = exp(sig*sqrt(dt)); d = 1/u
    a = growth or [exp((r - q)*dt)]*n
    pv = lambda t: div[0]*exp(-r*(div[1] - t)) if div and t <= div[1] else 0.0
    pay = payoff or (lambda s: np.maximum(cp*(s - K), 0))
    s0 = S - pv(0)
    A = [s0*u**np.arange(i+1)*d**(i - np.arange(i+1)) + pv(i*dt) for i in range(n+1)]
    V = [None]*n + [pay(A[n])]; C = [None]*(n+1)
    for i in range(n-1, -1, -1):
        p = 0.5 if equal_p else (a[i] - d)/(u - d)
        C[i] = exp(-r*dt)*(p*V[i+1][1:] + (1 - p)*V[i+1][:-1])
        V[i] = np.maximum(C[i], pay(A[i])) if american else C[i]
    return V[0][0], A, V, C

def tree_greeks(A, V, dt):
    """Equations (21.8) to (21.10)."""
    delta = (V[1][1] - V[1][0])/(A[1][1] - A[1][0])
    up = (V[2][2] - V[2][1])/(A[2][2] - A[2][1])
    dn = (V[2][1] - V[2][0])/(A[2][1] - A[2][0])
    return delta, (up - dn)/(0.5*(A[2][2] - A[2][0])), (V[2][1] - V[0][0])/(2*dt)

def trinomial(S, K, T, r, q, sig, n, cp=1, american=True):
    dt = T/n; h = sig*sqrt(3*dt)
    k = sqrt(dt/(12*sig**2))*(r - q - sig**2/2)
    pu, pm, pd = 1/6 + k, 2/3, 1/6 - k
    pay = lambda i: np.maximum(cp*(S*np.exp(h*np.arange(-i, i+1)) - K), 0)
    f = pay(n)
    for i in range(n-1, -1, -1):
        f = exp(-r*dt)*(pu*f[2:] + pm*f[1:-1] + pd*f[:-2])
        if american: f = np.maximum(f, pay(i))
    return f[0]

def fd(K, T, r, q, sig, Smax, M, N, cp=-1, american=True, theta=1.0):
    """Finite differences in S. theta = 1 implicit, 0.5 Crank-Nicolson.
    theta = 0 is Hull's explicit method (21.34). Returns grid f[i, j]."""
    dt = T/N; j = np.arange(1, M); S = np.linspace(0, Smax, M+1)
    drift, var = 0.5*(r - q)*j*dt, 0.5*sig**2*j**2*dt
    pay = np.maximum(cp*(S - K), 0)
    f = np.zeros((N+1, M+1)); f[N] = pay
    for i in range(N-1, -1, -1):
        tau = (N - i)*dt; g = f[i+1]
        if american: lo, hi = pay[0], pay[-1]
        else:
            lo = max(cp*(0 - K*exp(-r*tau)), 0)
            hi = max(cp*(Smax*exp(-q*tau) - K*exp(-r*tau)), 0)
        if theta == 0:
            x = ((var-drift)*g[:-2] + (1-2*var)*g[1:-1] + (var+drift)*g[2:])/(1 + r*dt)
        else:
            a, b, c = drift - var, 2*var + r*dt, -drift - var
            w = 1 - theta
            rhs = g[1:-1] - w*(a*g[:-2] + b*g[1:-1] + c*g[2:])
            rhs[0] -= theta*a[0]*lo; rhs[-1] -= theta*c[-1]*hi
            band = np.zeros((3, M-1))
            band[0, 1:] = theta*c[:-1]; band[1] = 1 + theta*b; band[2, :-1] = theta*a[1:]
            x = solve_banded((1, 1), band, rhs)
        f[i, 0], f[i, -1], f[i, 1:-1] = lo, hi, x
        if american: f[i] = np.maximum(f[i], cp*(S - K))  # unfloored, as Hull does
    return f

def mc_summary(x):
    """Mean, standard error and 95% interval of discounted payoffs."""
    m, se = x.mean(), x.std(ddof=1)/sqrt(len(x))
    return m, se, (m - 1.96*se, m + 1.96*se)

def lsm_put(S, K, T, r, sig, steps, pairs, seed=0):
    """Longstaff-Schwartz American put with antithetic paths."""
    z = np.random.default_rng(seed).standard_normal((pairs, steps))
    z = np.vstack([z, -z]); dt = T/steps
    paths = S*np.exp(np.cumsum((r - sig**2/2)*dt + sig*sqrt(dt)*z, axis=1))
    cash = np.maximum(K - paths[:, -1], 0)
    for i in range(steps-2, -1, -1):
        cash *= exp(-r*dt); x = paths[:, i]; itm = x < K
        beta = np.polyfit(x[itm]/K, cash[itm], 3)
        stop = itm.copy(); stop[itm] = (K - x[itm]) > np.polyval(beta, x[itm]/K)
        cash[stop] = K - x[stop]
    cash *= exp(-r*dt)
    return mc_summary((cash[:pairs] + cash[pairs:])/2)

def trinomial_td(S, K, T, rates, vols, n, cp=1, american=True):
    """Trinomial tree on a FIXED ln S grid; rates/vols are step-by-step forward values."""
    dt = T/n; dz = max(vols)*sqrt(3*dt)
    pay = lambda i: np.maximum(cp*(S*np.exp(dz*np.arange(-i, i+1)) - K), 0)
    f = pay(n)
    for i in range(n-1, -1, -1):
        nu = (rates[i] - vols[i]**2/2)*dt
        v = (vols[i]**2*dt + nu**2)/dz**2          # p_u + p_d
        pu, pd = (v + nu/dz)/2, (v - nu/dz)/2
        assert min(pu, pd, 1 - v) >= 0
        f = exp(-rates[i]*dt)*(pu*f[2:] + (1 - v)*f[1:-1] + pd*f[:-2])
        if american: f = np.maximum(f, pay(i))
    return f[0]

def american_lcp(K, T, r, q, sig, Smax, M, N, cp=-1, theta=1.0,
                 method="bs", omega=1.2, tol=1e-10):
    """Solve the LCP at every step by Brennan-Schwartz ("bs") or PSOR ("psor").
    Returns (time-zero values on the grid, average PSOR sweeps per step)."""
    dt = T/N; j = np.arange(1, M); S = np.linspace(0, Smax, M+1)
    drift, var = 0.5*(r - q)*j*dt, 0.5*sig**2*j**2*dt
    a, b, c = drift - var, 2*var + r*dt, -drift - var
    A, B, C = theta*a, 1 + theta*b, theta*c        # sub, main, super diagonal
    g = np.maximum(cp*(S - K), 0); f = g.copy(); sweeps = 0
    for _ in range(N):
        w = 1 - theta
        rhs = f[1:-1] - w*(a*f[:-2] + b*f[1:-1] + c*f[2:])
        rhs[0] -= A[0]*g[0]; rhs[-1] -= C[-1]*g[-1]  # boundary values = payoff
        G = g[1:-1]
        if method == "bs":
            # put: eliminate from S_max down, substitute from S = 0 up. Call: mirror image
            lo, up, y, gg, B1 = (A, C, rhs, G, B) if cp < 0 else \
                                (C[::-1], A[::-1], rhs[::-1], G[::-1], B[::-1])
            D, y = B1.copy(), y.copy(); m = len(D)
            for k in range(m-2, -1, -1):
                h = up[k]/D[k+1]; D[k] -= h*lo[k+1]; y[k] -= h*y[k+1]
            x = np.empty(m); x[0] = max(y[0]/D[0], gg[0])
            for k in range(1, m):
                x[k] = max((y[k] - lo[k]*x[k-1])/D[k], gg[k])
            if cp > 0: x = x[::-1]
        else:
            x = np.maximum(f[1:-1], G); m = len(x)
            while True:
                err = 0.0; sweeps += 1
                for k in range(m):
                    s = rhs[k] - (A[k]*x[k-1] if k else 0) - (C[k]*x[k+1] if k < m-1 else 0)
                    new = max(G[k], x[k] + omega*(s/B[k] - x[k]))
                    err = max(err, abs(new - x[k])); x[k] = new
                if err < tol: break
        f = np.concatenate([[g[0]], x, [g[-1]]])
    return f, sweeps/N

def tree_vn(S, K, T, r, q, sig, n, div, cp=1, american=True):
    """Vellekoop-Nieuwenhuis: one recombining tree for S with constant sigma.
    div = [(amount, time), ...]. Each dividend is applied at the last node date
    on or before its ex-date, discounted to that date."""
    dt = T/n; u = exp(sig*sqrt(dt)); d = 1/u; p = (exp((r - q)*dt) - d)/(u - d)
    level = lambda i: S*u**(2.0*np.arange(i+1) - i)
    pay = lambda s: np.maximum(cp*(s - K), 0)
    jumps = {}
    for D, t in div:
        k = int(t/dt + 1e-9); jumps[k] = jumps.get(k, 0) + D*exp(-r*(t - k*dt))
    f = pay(level(n))
    for i in range(n-1, -1, -1):
        f = exp(-r*dt)*(p*f[1:] + (1 - p)*f[:-1]); s = level(i)
        if american: f = np.maximum(f, pay(s))         # ex-dividend exercise (puts)
        if i in jumps:
            f0 = 0.0 if cp > 0 else K*(1 if american else exp(-r*(T - i*dt)))
            f = np.interp(np.maximum(s - jumps[i], 0), np.r_[0, s], np.r_[f0, f])
            if american: f = np.maximum(f, pay(s))     # cum-dividend exercise (calls)
    return f[0]

def bridge_matrix(d, T=1.0):
    """W = Z @ B.T with W at T/d, 2T/d, ..., T; d a power of 2. Z_1 sets W(T)."""
    t = np.linspace(0, T, d+1); B = np.zeros((d+1, d)); B[d, 0] = sqrt(T)
    k, step = 1, d
    while step > 1:
        for l in range(0, d, step):
            m, h = l + step//2, l + step               # midpoint of [l, h]
            B[m] = (B[l] + B[h])/2; B[m, k] = sqrt((t[h] - t[l])/4); k += 1
        step //= 2
    return B[1:]

def pca_matrix(d, T=1.0):
    t = np.arange(1, d+1)*T/d
    lam, V = np.linalg.eigh(np.minimum.outer(t, t))
    return (V*np.sqrt(lam))[:, ::-1]                   # largest eigenvalue first

def asian_call(W, S, K, T, r, sig):
    t = np.arange(1, W.shape[1]+1)*T/W.shape[1]
    paths = S*np.exp((r - sig**2/2)*t + sig*W)
    return exp(-r*T)*np.maximum(paths.mean(axis=1) - K, 0)

if __name__ == "__main__":
    ok = lambda x, y, tol: abs(x - y) <= tol
    put = (50, 50, 5/12, .10, 0, .40)
    # Examples 21.1, 21.2 and the control variate
    f, A, V, C = tree(*put, 5, -1)
    fE = tree(*put, 5, -1, False)[0]
    assert ok(f, 4.49, .005) and ok(fE, 4.32, .005) and ok(bsm(*put, -1), 4.08, .005)
    assert ok(f + bsm(*put, -1) - fE, 4.25, .005)
    assert np.allclose(tree_greeks(A, V, 1/12), [-.4145, .0341, -4.304], atol=1e-3)
    # Examples 21.3 to 21.6
    assert ok(tree(300, 300, 1/3, .08, .08, .30, 4)[0], 19.16, .005)
    assert ok(tree(1.61, 1.60, 1, .08, .09, .12, 4, -1)[0], .0710, 5e-5)
    assert ok(tree(52, 50, 5/12, .10, 0, .40, 5, -1, div=(2.06, 3.5/12))[0], 4.44, .005)
    assert ok(tree(.79, .795, .75, .06, .10, .04, 3, equal_p=True)[0], .0026, 5e-5)
    # Questions 21.2, 21.12, 21.14, 21.19, 21.20
    assert ok(tree(60, 60, .25, .10, 0, .45, 3, -1)[0], 5.16, .005)
    assert ok(tree(20, 20, .25, .03, 0, .25, 3, div=(2, .125))[0], .674, 5e-4)
    assert ok(tree(484, 480, 1/6, .10, .03, .25, 4, -1)[0], 14.93, .005)
    F = [.60, .59, .57, .54, .50]; g = [y/x for x, y in zip(F, F[1:])]
    assert ok(tree(.6, .6, 1, .06, 0, .4, 4, growth=g)[0], .062, 5e-4)
    assert ok(tree(.6, 0, 1, .06, 0, .4, 4, american=False, growth=g,
                   payoff=np.square)[0], .275, 5e-4)
    # Examples 21.10 and 21.11, Question 21.18
    grid = lambda th, am=True: fd(50, 5/12, .10, 0, .40, 100, 20, 10, american=am, theta=th)
    assert ok(grid(1)[0, 10], 4.07, .005) and ok(grid(1, False)[0, 10], 3.91, .005)
    assert ok(grid(0)[0, 10], 4.26, .005) and ok(grid(0)[0, 18], -.11, .005)
    assert ok(fd(21, 1/3, .10, 0, .30, 40, 10, 4, theta=0)[0, 5], 1.56, .005)
    # Independent methods agree on the converged value 4.284
    assert ok(trinomial(*put, 1000, -1), 4.284, .003)
    assert ok(fd(50, 5/12, .10, 0, .40, 100, 400, 400, theta=.5)[0, 200], 4.284, .003)
    m, se, ci = lsm_put(50, 50, 5/12, .10, .40, 50, 20000)
    assert ok(m, 4.279, 4*se)
    # Business Snapshot 21.2 with stratified sampling
    z = norm.ppf((np.arange(1000) + .5)/1000)
    ST = 50*np.exp((.05 - .045)*.5 + .3*sqrt(.5)*z)
    assert ok(exp(-.025)*np.maximum(ST - 50, 0).mean(), bsm(50, 50, .5, .05, 0, .3), .003)
    # Section 6.3: time-dependent trinomial against BSM with average parameters
    r_t, v_t = [.03]*500 + [.05]*500, [.2]*500 + [sqrt(.085)]*500
    assert ok(trinomial_td(50, 50, 1, r_t, v_t, 1000, -1, False),
              bsm(50, 50, 1, .04, 0, .25, -1), .003)
    # Section 10.4: amplification factors, explicit limit and Crank-Nicolson at theta = pi
    th = np.linspace(0, np.pi, 1001)
    z_ = lambda lam, nu: lam*(1 - np.cos(th)) - 1j*nu*np.sin(th)
    big = lambda x: np.abs(x).max()
    assert big(1 - z_(1, .1)) <= 1 + 1e-12 < big(1 - z_(1.01, .1))
    for lam in (.3, 3, 300):
        x = z_(lam, .1)
        assert big(1/(1 + x)) <= 1 + 1e-12 and big((1 - x/2)/(1 + x/2)) <= 1 + 1e-12
    assert ok(((1 - x/2)/(1 + x/2))[-1].real, (1 - 300)/(1 + 300), 1e-9)
    # Section 10.5: digital call delta
    D, sq = exp(-.025), .3*sqrt(.5); d2 = (.05 - .045)*.5/sq
    true = D*norm.pdf(d2)/(50*sq)
    e = np.random.default_rng(7).standard_normal(100000)
    hit = lambda s: D*(s*np.exp(.0025 + sq*e) > 50)
    m, se_lr, _ = mc_summary(hit(50)*e/(50*sq)); assert ok(m, true, 4*se_lr)
    bump = [mc_summary((hit(50 + h) - hit(50 - h))/(2*h))[1] for h in (1, .01)]
    assert 7 < bump[1]/bump[0] < 14                    # about sqrt(100)
    # Section 10.6: PSOR and Brennan-Schwartz agree, put and call
    for args, cp in (((50, 5/12, .10, 0, .40, 100, 20, 10), -1),
                     ((50, 1, .05, .08, .30, 200, 100, 20), 1)):
        bs, ps = (american_lcp(*args, cp=cp, method=w)[0] for w in ("bs", "psor"))
        assert np.abs(bs - ps).max() < 1e-8
    assert ok(american_lcp(50, 5/12, .10, 0, .40, 100, 20, 10)[0][10], 4.0944, 1e-4)
    # Section 10.8: three path constructions share one covariance; the bridge wins
    t = np.arange(1, 65)/64; cov = np.minimum.outer(t, t)
    seq, bb, pca = np.linalg.cholesky(cov), bridge_matrix(64), pca_matrix(64)
    assert all(np.allclose(B@B.T, cov) for B in (seq, bb, pca))
    def qmc_sd(B, m=10, runs=30):
        est = [asian_call(norm.ppf(qmc.Sobol(64, seed=i).random_base2(m))@B.T,
                          50, 50, 1, .10, .40).mean() for i in range(runs)]
        assert ok(np.mean(est), 5.6335, .04); return np.std(est, ddof=1)
    e_seq, e_bb, e_pca = map(qmc_sd, (seq, bb, pca))
    assert e_bb < e_seq/2 and e_pca < e_seq/2
    # Section 10.9: Vellekoop-Nieuwenhuis against integration and finite differences
    put5, call12 = (52, 50, 5/12, .10, 0, .40), (20, 20, .25, .03, 0, .25)
    assert ok(tree_vn(*put5, 1000, [(2.06, 3.5/12)], -1), 4.368, .006)
    assert ok(tree_vn(*put5, 1000, [(2.06, 3.5/12)], -1, False), 4.2185, .006)
    assert ok(tree_vn(*call12, 4, [(2, .125)]), .711, 5e-4)
    assert ok(tree_vn(*call12, 1000, [(2, .125)]), .7575, .002)
    assert ok(tree_vn(*put5, 500, [], -1), tree(*put5, 500, -1)[0], 1e-9)
    print("all checks passed")
```

---

## 13. Formula Sheet, Pitfalls & Mastery Checklist

### 13.1 Formula Sheet

| Result | Formula |
|---|---|
| CRR tree | $u=e^{\sigma\sqrt{\Delta t}}$, $d=1/u$, $a=e^{(r-q)\Delta t}$, $p=\dfrac{a-d}{u-d}$ |
| Backward step | $f_{i,j}=\max\{\text{exercise},\,e^{-r\Delta t}[pf_{i+1,j+1}+(1-p)f_{i+1,j}]\}$ |
| Equal-probability tree | $p=0.5$, $u,d=e^{(r-q-\sigma^2/2)\Delta t\pm\sigma\sqrt{\Delta t}}$ |
| Trinomial tree | $u=e^{\sigma\sqrt{3\Delta t}}$, $p_m=\frac23$, $p_{u,d}=\frac16\pm\sqrt{\frac{\Delta t}{12\sigma^2}}\left(r-q-\frac{\sigma^2}2\right)$ |
| Dollar dividend | $S_0^*=S_0-De^{-r\tau}$; add the PV back at each node |
| Time-dependent volatility | $\sigma(t_i)^2t_i=iV/N$, $u=e^{\sqrt{V/N}}$ |
| Control variate, tree | $f_A+(f_{\text{BSM}}-f_E)$ |
| Path simulation | $S(t+\Delta t)=S(t)e^{(\hat\mu-\sigma^2/2)\Delta t+\sigma\epsilon\sqrt{\Delta t}}$ |
| Standard error | $\omega/\sqrt M$ |
| Correlated pair | $\epsilon_2=\rho x_1+\sqrt{1-\rho^2}\,x_2$ |
| Control variate, simulation | $f_A^*-\beta(f_B^*-f_B)$, $\beta^*=\text{cov}/\text{var}(f_B^*)$ |
| Stratified normal draws | $N^{-1}\left(\frac{i-0.5}n\right)$ |
| Implicit method | $a_jf_{i,j-1}+b_jf_{i,j}+c_jf_{i,j+1}=f_{i+1,j}$ |
| Explicit method | $f_{i,j}=a_j^*f_{i+1,j-1}+b_j^*f_{i+1,j}+c_j^*f_{i+1,j+1}$ |
| Explicit positivity | $\sigma^2j^2\Delta t\le1$ for all $j$ used |
| Log grid | $\Delta Z=\sigma\sqrt{3\Delta t}$ gives the trinomial tree |
| Trinomial, varying $r_i,\sigma_i$ | $p_{u,d}=\frac12\left[\frac{\sigma_i^2\Delta t+\nu_i^2\Delta t^2}{\Delta Z^2}\pm\frac{\nu_i\Delta t}{\Delta Z}\right]$, fixed $\Delta Z=\sigma_{\max}\sqrt{3\Delta t}$ |
| Radical inverse | $\phi_b(n)=\sum_ka_kb^{-k-1}$ where $n=\sum_ka_kb^k$ |
| Amplification factors | $\frac{1+r\Delta t-z}{1+r\Delta t}$, $\frac1{1+z}$, $\frac{1-z/2}{1+z/2}$ with $z=r\Delta t+\lambda(1-\cos\theta)-\sqrt{-1}\,\nu\sin\theta$ |
| Explicit stability | $\sigma^2\Delta t/\Delta Z^2\le1$, or $\sigma^2S_{\max}^2\Delta t/\Delta S^2\le1$ |
| American LCP | $\mathbf Mf\ge b$, $f\ge g$, $(f-g)^{\mathsf T}(\mathbf Mf-b)=0$ |
| PSOR | $f_j\leftarrow\max\{g_j,\,f_j+\omega(y_j-f_j)\}$ |
| Pathwise, likelihood ratio delta | $e^{-rT}h'(S_T)S_T/S_0$; $\;e^{-rT}h(S_T)\,\epsilon/(S_0\sigma\sqrt T)$ |
| Koksma–Hlawka | $\lvert I-\hat I_M\rvert\le V_{\text{HK}}(f)D_M^*$ |
| Brownian bridge | mean $\frac{(t_h-t)a+(t-t_l)b}{t_h-t_l}$, variance $\frac{(t_h-t)(t-t_l)}{t_h-t_l}$ |
| Dividend jump condition | $V(t_k^-,S)=V(t_k^+,S-D)$ |

### 13.2 Common Mistakes

1. **Discounting futures options at zero.** $a=1$ sets the *growth* of the futures price. Payoffs are still discounted at $r$.
2. **Forgetting the exercise test at intermediate nodes**, or applying it to $S^*$ instead of $S$.
3. **Changing the number of steps when bumping** for vega or rho.
4. **Trusting an isolated good answer.** Errors zigzag, so check two consecutive step counts.
5. **Treating the control variate as infallible.** It helps only when both errors are similar.
6. **Simulating with the real-world drift.** Valuation needs the risk-neutral drift $r-q$.
7. **Dropping $-\sigma^2/2$** when simulating $\ln S$.
8. **Quoting a simulation without a standard error**, or computing it from antithetic values as if they were independent.
9. **Using fresh random numbers for the bumped price** when estimating Greeks.
10. **Refining $\Delta S$ without refining $\Delta t$** in the explicit method.
11. **Believing that more trials remove discretisation bias.**
12. **Taking Crank–Nicolson Greeks near the strike** without damping the first steps.
13. **Using pathwise Greeks for a digital or barrier option.** The answer is wrong with a zero or small standard error.
14. **Shrinking the bump to "improve" a digital's delta.** The variance grows like $1/\Delta S$.
15. **Running Brennan–Schwartz in the put's direction for a call**, or on a payoff with two exercise boundaries.
16. **Feeding Sobol' points into long paths sequentially**, or quoting $\omega/\sqrt M$ as their standard error.
17. **Comparing dividend models at the same quoted volatility** and calling the difference numerical error.

### 13.3 Mastery Checklist

Before moving to **Chapter 22 (Value at Risk and Expected Shortfall)**, make sure you can do each of these without notes:

1. **Choice:** Given any product, name the right method and defend the choice in one sentence.
2. **CRR:** Derive (21.4)–(21.7) and state which moment is only approximate.
3. **By hand:** Rebuild Figure 21.3, explain why node A is exercised and node B is not, and extract delta, gamma and theta.
4. **Assets:** Give $a$ for a stock, index, currency and futures contract.
5. **Dividends:** Show why a dollar dividend breaks the tree and how $S^*$ repairs it.
6. **Control variate:** Compute 4.25, and explain when the technique fails.
7. **Simulation:** Write the recipe, the 95% interval and the three-variable Cholesky formulas.
8. **Variance reduction:** Explain all six techniques and why each lowers the error. Generate the first few Halton, Sobol' and Faure points.
9. **Finite differences:** Derive (21.27) and (21.34) from the differential equation and state the boundary conditions for a put and a call.
10. **Stability:** Find where a negative probability appears in Example 21.11, and show that $\Delta Z=\sigma\sqrt{3\Delta t}$ gives the trinomial tree.
11. **Simulation extensions:** Describe Longstaff–Schwartz and derive $\beta^*$.
12. **Von Neumann:** Derive $\xi(\theta)$ for all three schemes, prove (10.3), and explain why $\xi(\pi)\to-1$ calls for Rannacher steps.
13. **American grids:** State the LCP, write the PSOR update, and say in which direction Brennan–Schwartz runs for a put and for a call, and when it is exact.
14. **Monte Carlo Greeks:** Explain the $O(1/\Delta S)$ variance of a bumped digital and choose between pathwise and likelihood ratio.
15. **Quasi-Monte Carlo:** State Koksma–Hlawka, define effective dimension, and build a Brownian bridge for $T$, $T/2$, $T/4$, $3T/4$.
16. **Discrete dividends:** Give the arbitrage in the escrowed model and work one ex-date by the Vellekoop–Nieuwenhuis method.
