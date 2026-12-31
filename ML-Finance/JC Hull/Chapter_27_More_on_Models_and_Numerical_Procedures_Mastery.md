# Chapter 27: More on Models and Numerical Procedures — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 27 (pp. 640–669)

> **Chapter Thesis:** Black–Scholes–Merton with a volatility surface prices vanillas by construction, but says little about exotics. This chapter supplies the two missing pieces. First, **richer processes** (CEV, jumps, variance-gamma, stochastic, rough and local volatility) that explain *why* the smile exists. Second, **richer numerical methods** (default branches, path-function trees, barrier-aligned trees, correlated trees, least-squares Monte Carlo) that value contracts the basic methods of Chapter 21 cannot handle.

---

## Table of Contents

1. [Big Picture: Two Problems, Two Toolkits](#1-big-picture-two-problems-two-toolkits)
2. [Section 27.1 — Alternatives to Black–Scholes–Merton](#2-section-271--alternatives-to-blackscholesmerton)
3. [Section 27.2 — Stochastic Volatility Models](#3-section-272--stochastic-volatility-models)
4. [Section 27.3 — The IVF (Local Volatility) Model](#4-section-273--the-ivf-local-volatility-model)
5. [Section 27.4 — Convertible Bonds](#5-section-274--convertible-bonds)
6. [Section 27.5 — Path-Dependent Derivatives](#6-section-275--path-dependent-derivatives)
7. [Section 27.6 — Barrier Options](#7-section-276--barrier-options)
8. [Section 27.7 — Options on Two Correlated Assets](#8-section-277--options-on-two-correlated-assets)
9. [Section 27.8 — Monte Carlo Simulation and American Options](#9-section-278--monte-carlo-simulation-and-american-options)
10. [Advanced Quantitative Extensions & Practitioner Topics](#10-advanced-quantitative-extensions--practitioner-topics)
11. [Complete Worked Solutions to All Practice Questions (27.1–27.25)](#11-complete-worked-solutions-to-all-practice-questions-2712725)
12. [Python Toolkit](#12-python-toolkit)
13. [Formula Sheet, Pitfalls & Mastery Checklist](#13-formula-sheet-pitfalls--mastery-checklist)

**Numbering in the 11th Global Edition.** The chapter has only four numbered equations: (27.1) time-dependent volatility, (27.2)–(27.3) stochastic volatility, and (27.4) the local volatility formula. The CEV and jump–diffusion formulas are unnumbered. There are five figures (27.1–27.5), seven tables (27.1–27.7) and one numbered example (27.1, the convertible). The least-squares example is unnumbered. Hull writes the CEV exponent as $\beta$, not $\alpha$. This guide follows the book.

**How to read the numbers.** Results marked *illustrative* use parameters chosen for this guide. Everything else comes from the text. All values were computed in Python.

---

## 1. Big Picture: Two Problems, Two Toolkits

### 1.1 Why a Volatility Surface Is Not Enough

A volatility surface answers one question: *which volatility makes BSM return the market price of this vanilla option?* Hull's warning (p. 640) is that the answer does not transfer. If the 1-year, \$40-strike vanilla trades at 27%, then 27% may be "totally inappropriate" for a 1-year barrier option with a \$40 strike.

- The vanilla depends only on the distribution of $S_T$.
- The barrier option depends on the *joint* distribution of the price at all times up to $T$.
- Many processes share the same distribution at $T$ but differ along the way.

Question 27.21 shows that the problem is worse than it sounds. Even a **bull spread**, a plain portfolio of two vanillas, has a single "correct" volatility of 11.4%, *outside* the 13.4%–14.3% range of its two components.

### 1.2 Map of the Models

| Model | What it changes | Path of $S$ | Typical smile | Main use |
|---|---|---|---|---|
| **CEV** | Volatility depends on $S$ through a power | Continuous | Skew: down if $\beta<1$, up if $\beta>1$ | Equity exotics |
| **Merton jump–diffusion** | Adds Poisson jumps | Diffusion + jumps | U-shaped, steep at short maturity | Currencies |
| **Variance-gamma** | Random business time | Pure jump | U-shaped, dies away with maturity | Equity, FX |
| **Stochastic volatility** | Volatility has its own noise | Continuous | Skew from $\rho$, curvature from vol of vol | Broad |
| **SABR** | Stochastic volatility + CEV backbone | Continuous | Flexible, closed-form approximation | Interest rates |
| **Rough volatility** | Fractional noise in volatility | Continuous | Very steep short-dated skew | Index options |
| **IVF / local volatility** | $\sigma(S,t)$ fitted to all vanillas | Continuous | Exact by construction | Exotics consistent with vanillas |

### 1.3 Map of the Numerical Methods

| Difficulty | Fix | Section |
|---|---|---|
| Issuer may default | Extra tree branch to $S=0$ | 27.4 |
| Payoff depends on the path | Carry a grid of path-function values at each node | 27.5 |
| Barrier falls between nodes | Move nodes onto the barrier, interpolate, or refine the mesh | 27.6 |
| Two correlated assets | Transform variables, skew the lattice, or adjust probabilities | 27.7 |
| Early exercise *and* many state variables | Regression or parameterized boundary inside Monte Carlo | 27.8 |

---

## 2. Section 27.1 — Alternatives to Black–Scholes–Merton

There are three ways to leave geometric Brownian motion: keep continuity but change the diffusion (CEV), add jumps to a diffusion (Merton), or use only jumps (variance-gamma).

> **A precision on terminology.** Hull says these processes are "known collectively as Lévy processes" and defines a Lévy process (footnote 1) by stationary independent increments. The logs of Merton's and the variance-gamma price satisfy that definition. The CEV process with $\beta\ne1$ does **not**, because its volatility depends on the current price.

### 2.1 The Constant Elasticity of Variance Model

$$\boxed{dS=(r-q)S\,dt+\sigma S^{\beta}\,dz}$$

The instantaneous lognormal volatility is $\sigma S^{\beta-1}$. To compare with a BSM volatility $\sigma_{\text{BSM}}$, set $\sigma=\sigma_{\text{BSM}}S_0^{1-\beta}$.

| $\beta$ | Volatility when $S$ falls | Tails | Implied volatility against $K$ |
|---|---|---|---|
| $<1$ | Rises | Heavy left, thin right | Decreasing (equities) |
| $=1$ | Constant | Lognormal | Flat |
| $>1$ | Falls | Thin left, heavy right | Increasing (some futures options) |

**The mechanism (footnote 3).** With $\beta<1$, a fall in price raises volatility, which makes even lower prices more likely. A rise lowers volatility, which makes much higher prices less likely. One economic story is **leverage**: as equity value falls, the firm's debt-to-equity ratio rises and the equity becomes riskier.

**European prices.** For $0<\beta<1$:

$$\boxed{\begin{aligned}c&=S_0e^{-qT}\left[1-\chi^2(a,b+2,c)\right]-Ke^{-rT}\chi^2(c,b,a)\\p&=Ke^{-rT}\left[1-\chi^2(c,b,a)\right]-S_0e^{-qT}\chi^2(a,b+2,c)\end{aligned}}$$

For $\beta>1$:

$$\boxed{\begin{aligned}c&=S_0e^{-qT}\left[1-\chi^2(c,-b,a)\right]-Ke^{-rT}\chi^2(a,2-b,c)\\p&=Ke^{-rT}\left[1-\chi^2(a,2-b,c)\right]-S_0e^{-qT}\chi^2(c,-b,a)\end{aligned}}$$

with

$$a=\frac{[Ke^{-(r-q)T}]^{2(1-\beta)}}{(1-\beta)^2v},\quad b=\frac1{1-\beta},\quad c=\frac{S_0^{2(1-\beta)}}{(1-\beta)^2v},\quad v=\frac{\sigma^2}{2(r-q)(\beta-1)}\left[e^{2(r-q)(\beta-1)T}-1\right]$$

Here $\chi^2(z,k,v)$ is the probability that a noncentral chi-square variable with $k$ degrees of freedom and noncentrality $v$ is below $z$. (The letter $c$ is used for both the call price and a parameter, and $v$ for both a variance scale and an argument. That is Hull's notation.) When $r=q$, take the limit $v=\sigma^2T$. In Python, $\chi^2(z,k,v)$ is `scipy.stats.ncx2.cdf(z, k, v)`.

**Why chi-square?** Let $X=S^{2(1-\beta)}$. Itô's lemma gives $dX=(\text{linear drift})\,dt+2(1-\beta)\sigma\sqrt X\,dz$. This is a square-root process, the same family as the CIR short rate and the Heston variance. Its transition law is noncentral chi-square.

*Check (illustrative).* $S_0=100$, $K=95$, $r=5\%$, $q=2\%$, $T=1$, volatility scaled to 25%:

| $\beta$ | Call | Put (formula) | Put (Crank–Nicolson) |
|---:|---:|---:|---:|
| 0.5 | 13.8043 | 6.1512 | 6.1511 |
| 1.5 | 13.5773 | 5.9242 | 5.9241 |

*Implied volatility (%, illustrative):* $S_0=100$, $T=0.5$, $r=q=0$, 25% at the money.

| $\beta$ | $K=70$ | 80 | 90 | 100 | 110 | 120 | 130 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 29.8 | 27.9 | 26.4 | 25.0 | 23.9 | 22.8 | 21.9 |
| 0.5 | 27.3 | 26.4 | 25.7 | 25.0 | 24.4 | 23.9 | 23.4 |
| 1 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 | 25.0 |
| 1.5 | 22.8 | 23.6 | 24.4 | 25.0 | 25.6 | 26.2 | 26.7 |
| 2 | 20.8 | 22.3 | 23.7 | 25.0 | 26.3 | 27.4 | 28.5 |

**Rule of thumb.** The implied skew is about half the local skew, so near the money $\partial\sigma_{\text{imp}}/\partial\ln K\approx\frac12(\beta-1)\sigma_{\text{ATM}}$. For $\beta=0.5$ this gives $-0.0625$. The table gives $(0.2442-0.2567)/\ln(110/90)=-0.062$. ✓

**Two boundary facts the formulas hide**

- **$\beta<1$: the stock can hit zero and stay there.** For $r=q$ and $\beta=0.5$ the probability is $\exp[-2S_0/(\sigma^2T)]$. In the example above it is negligible at one year, 0.17% at five years and 20% at twenty years. CEV therefore contains a crude default model.
- **$\beta>1$: the discounted price is a strict local martingale.** Volatility explodes as $S$ rises, so the true risk-neutral expectation of $S_T$ is *below* the forward price. For $\beta=2$, $r=q=0$: $\hat E(S_T)=S_0\left[2N\!\left(\frac1{\sigma S_0\sqrt T}\right)-1\right]$. With $\sigma S_0=0.8$, $T=1$, $S_0=1$ this is 0.789 (Monte Carlo 0.789), not 1. Hull's call formula is the one that respects put–call parity. A Monte Carlo average of $\max(S_T-K,0)$ gives a lower number. At ordinary volatilities the gap is negligible.

**Calibration.** Choose $\sigma$ and $\beta$ to minimize the sum of squared differences between model and market prices of vanillas. Two parameters can fit a level and a slope, but not a slope *and* independent curvature.

### 2.2 Merton's Mixed Jump–Diffusion Model

Let $\lambda$ be the average number of jumps per year and $k$ the average jump size as a percentage of the price.

$$\boxed{\frac{dS}{S}=(r-q-\lambda k)\,dt+\sigma\,dz+dp}$$

$dz$ and the Poisson process $dp$ are independent. **The $-\lambda k$ matters:** jumps contribute expected growth $\lambda k$, so the diffusion drift must be reduced to keep the total expected return at $r-q$.

**Lognormal jumps.** Suppose that $\ln(1+\text{jump})$ is normal with standard deviation $s$. Then

$$\boxed{f=\sum_{n=0}^{\infty}\frac{e^{-\lambda'T}(\lambda'T)^n}{n!}\,f_n,\qquad\lambda'=\lambda(1+k)}$$

where $f_n$ is the BSM price with dividend yield $q$ and

$$\text{variance rate }=\sigma^2+\frac{ns^2}T,\qquad\text{risk-free rate }=r-\lambda k+\frac{n\gamma}T,\qquad\gamma=\ln(1+k)$$

**Derivation in three steps**

1. *Condition on $n$ jumps.* Each jump multiplies $S$ by a lognormal factor with mean $1+k$. So $S_T$ is lognormal, with variance $\sigma^2T+ns^2$ and mean $S_0e^{(r-q-\lambda k)T}(1+k)^n=S_0e^{(r_n-q)T}$, where $r_n=r-\lambda k+n\gamma/T$.
2. *Value.* The conditional price discounted at $r$ is $e^{(r_n-r)T}f_n$, because $f_n$ discounts at $r_n$.
3. *Absorb the factor.* $e^{(r_n-r)T}=e^{-\lambda kT}(1+k)^n$. Multiplying by the true Poisson weight $e^{-\lambda T}(\lambda T)^n/n!$ gives $e^{-\lambda'T}(\lambda'T)^n/n!$. ∎

So the weights in the sum are **not** the probabilities of $n$ jumps. Those use $\lambda$. The weights use $\lambda'$.

> **Common error.** $s$ is the standard deviation of the *log* jump, and $k$ is the mean of the *percentage* jump. The mean of the log jump is $\gamma-\frac12s^2$, not $\gamma$.

**Smile shape (illustrative).** $\sigma=15\%$, $\lambda=1$, $k=-5\%$, $s=10\%$, $r=q=0$:

| Maturity | $K/S_0=0.8$ | 0.9 | 1.0 | 1.1 | 1.2 |
|---|---:|---:|---:|---:|---:|
| 1 month | 32.0% | 23.6% | 17.2% | 17.8% | 22.9% |
| 6 months | 20.8% | 19.2% | 18.2% | 17.7% | 17.6% |
| 2 years | 19.1% | 18.8% | 18.5% | 18.4% | 18.2% |
| 5 years | 18.8% | 18.7% | 18.6% | 18.5% | 18.5% |

Jumps produce a dramatic smile at short maturities. It fades because, by the central limit theorem, the sum of many jumps looks normal.

### 2.3 Simulating Jumps

The probability of exactly $m$ jumps in time $t$ is $e^{-\lambda t}(\lambda t)^m/m!$. For $\lambda=0.5$ and $t=2$ (Table 27.1):

| $m$ | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Exactly $m$ | 0.3679 | 0.3679 | 0.1839 | 0.0613 | 0.0153 | 0.0031 | 0.0005 | 0.0001 | 0.0000 |
| $m$ or fewer | 0.3679 | 0.7358 | 0.9197 | 0.9810 | 0.9963 | 0.9994 | 0.9999 | 1.0000 | 1.0000 |

On each trial:

1. Draw $U\sim U(0,1)$ and read the number of jumps from the cumulative row. For example, $U=0.80$ lies between 0.7358 and 0.9197, so two jumps occur.
2. Draw one jump size per jump.
3. Sample the diffusion part separately and combine: $S_T=S_0e^{(r-q-\lambda k-\sigma^2/2)T+\sigma\sqrt T\epsilon}\prod(1+J_i)$.

For European payoffs a single step to $T$ is exact. For path-dependent payoffs, sample jumps step by step.

> **Check your drift.** When derivatives are valued, the *total* expected return, from diffusion and jumps together, must be the risk-free rate (net of $q$). A quick test is to simulate $e^{-(r-q)T}S_T$ and confirm that its mean is $S_0$.

### 2.4 The Variance-Gamma Model

The variance-gamma (VG) model of Madan, Carr and Chang (1998) is a **pure jump** model. Let $g$ be the change over time $T$ in a gamma process with mean rate 1 and variance rate $v$. Many small jumps and a few large ones occur. The density of $g$ is

$$\frac{g^{T/v-1}e^{-g/v}}{v^{T/v}\,\Gamma(T/v)}$$

Conditional on $g$, $\ln S_T$ is normal with

$$\boxed{\text{mean}=\ln S_0+(r-q)T+\omega+\theta g,\qquad\text{SD}=\sigma\sqrt g,\qquad\omega=\frac Tv\ln\left(1-\theta v-\frac{\sigma^2v}2\right)}$$

| Parameter | Meaning |
|---|---|
| $v$ | Variance rate of the gamma process: controls kurtosis |
| $\sigma$ | Volatility |
| $\theta$ | Skewness: negative for equities, zero for symmetry of $\ln S_T$, positive for right skew |

**Where $\omega$ comes from.** It is the martingale correction. Conditional on $g$, $\hat E[e^{\theta g+\sigma\sqrt g\,\epsilon}]=e^{(\theta+\sigma^2/2)g}$. The gamma moment generating function is $E[e^{ag}]=(1-av)^{-T/v}$. So the expectation is $(1-\theta v-\sigma^2v/2)^{-T/v}=e^{-\omega}$, and adding $\omega$ restores $\hat E(S_T)=S_0e^{(r-q)T}$. The model needs $\theta v+\sigma^2v/2<1$.

**Economic time.** $T$ is calendar time. $g$ is time adjusted for the flow of information. Large $g$ means a busy period with large mean and variance; small $g$ means a quiet one. So VG is Brownian motion with drift $\theta$ and volatility $\sigma$ run on a **random clock**.

**Simulation in Excel (p. 645).** With $T,v,\theta,\sigma,r,q,S_0,\omega$ in E1–E8:

| Cell | Formula | Role |
|---|---|---|
| E8 | `=$E$1*LN(1-$E$3*$E$2-$E$4*$E$4*$E$2/2)/$E$2` | $\omega$ |
| A1 | `=GAMMAINV(RAND(),$E$1/$E$2,$E$2)` | $g$ |
| B1 | `=A1*$E$3+SQRT(A1)*$E$4*NORMSINV(RAND())` | $\theta g+\sigma\sqrt g\,\epsilon$ |
| C1 | `=$E$7*EXP(($E$5-$E$6)*$E$1+B1+$E$8)` | $S_T$ |

**Figure 27.1 in numbers.** For $S_0=100$, $T=0.5$, $v=0.5$, $\theta=0.1$, $\sigma=0.2$, $r=q=0$:

| | $\omega$ | SD of $\ln S_T$ | Skewness | Excess kurtosis |
|---|---:|---:|---:|---:|
| Variance-gamma | −0.0619 | 0.150 | 0.96 | 3.63 |
| GBM, 20% | $-\frac12\sigma^2T=-0.0100$ | 0.141 | 0 | 0 |

The general moments are $\text{var}=(\sigma^2+v\theta^2)T$, third central moment $(2\theta^3v^2+3\sigma^2\theta v)T$, and fourth cumulant $(3\sigma^4v+12\sigma^2\theta^2v^2+6\theta^4v^3)T$. Skewness therefore decays like $1/\sqrt T$ and excess kurtosis like $1/T$, as for any Lévy process.

**The smile dies away (illustrative).** Same $\sigma$ and $v$, $r=q=0$:

| Maturity | $\theta$ | $K/S_0=0.85$ | 0.90 | 1.00 | 1.10 | 1.15 |
|---|---:|---:|---:|---:|---:|---:|
| 1 month | 0 | 30.0% | 24.8% | 12.1% | 25.0% | 29.5% |
| 1 month | −0.1 | 33.8% | 28.0% | 13.0% | 21.9% | 25.9% |
| 6 months | 0 | 20.2% | 19.0% | 17.8% | 19.7% | 20.7% |
| 6 months | −0.1 | 23.0% | 21.4% | 18.4% | 17.9% | 18.5% |
| 2 years | 0 | 19.5% | 19.4% | 19.5% | 19.7% | 19.8% |
| 2 years | −0.1 | 20.9% | 20.6% | 20.0% | 19.6% | 19.4% |

---

## 3. Section 27.2 — Stochastic Volatility Models

### 3.1 Known, Time-Varying Volatility

$$dS=(r-q)S\,dt+\sigma(t)S\,dz\tag{27.1}$$

BSM remains exact if the variance rate is replaced by its **average over the option's life**. Hull's example is 20% for six months and then 30% for six months:

$$\bar V=0.5(0.20^2)+0.5(0.30^2)=0.065,\qquad\sqrt{0.065}=25.5\%$$

> **Common error.** Average *variances*, not volatilities. Averaging volatilities gives 25.0%.

### 3.2 The General Model

$$\frac{dS}S=(r-q)\,dt+\sqrt V\,dz_S\tag{27.2}$$

$$dV=a(V_L-V)\,dt+\xi V^{\alpha}\,dz_V\tag{27.3}$$

$V$ is the *variance* rate. It is pulled back to $V_L$ at rate $a$, and $\xi$ is the volatility of the variance.

### 3.3 Hull–White (1987): Zero Correlation

If volatility is stochastic but uncorrelated with the price, then

$$\boxed{c=\int_0^\infty c_{\text{BSM}}(\bar V)\,g(\bar V)\,d\bar V=\hat E\left[c_{\text{BSM}}(\bar V)\right]}$$

where $\bar V$ is the average variance rate over the option's life. *Proof.* Fix the whole volatility path. Because it is independent of $dz_S$, equation (27.1) applies, and the conditional price is $c_{\text{BSM}}(\bar V)$. Then average over paths. The result does not depend on the process for $V$. ∎

**Who is overpriced?** Differentiate BSM with respect to the variance rate:

$$\frac{\partial^2c}{\partial V^2}=\frac{\partial c}{\partial V}\cdot\frac{d_1d_2-1}{2V}$$

- Near the money $d_1d_2<1$. The price is *concave* in $V$. By Jensen's inequality the true price is **below** $c_{\text{BSM}}(E\bar V)$, so BSM overprices.
- Deep in or out of the money $d_1d_2>1$. The price is *convex*, so BSM underprices.

The result is a symmetric smile, as seen for currencies. Question 27.16 works a numerical case.

### 3.4 Correlated Volatility and Heston (1993)

When $\rho\ne0$ no simple mixing formula holds. Setting $\alpha=0.5$ gives the Heston model, usually written with $\kappa=a$, $\theta=V_L$ and $v=V$:

$$\boxed{dS=(r-q)S\,dt+\sqrt v\,S\,dz_S,\qquad dv=\kappa(\theta-v)\,dt+\xi\sqrt v\,dz_v,\qquad dz_S\,dz_v=\rho\,dt}$$

(Use drift $\mu$ in the real world and $r-q$ for pricing. The variance drift also changes with the market price of volatility risk.)

| Parameter | Controls |
|---|---|
| $v_0$, $\theta$, $\kappa$ | Short-dated level, long-dated level, speed between them |
| $\rho$ | **Slope.** Negative for equities: prices fall when volatility rises |
| $\xi$ | **Curvature** and, with $\rho$, slope |

**Feller condition.** $2\kappa\theta\ge\xi^2$ guarantees that $v$ never reaches zero. Calibrated equity parameters usually violate it. The model still works, but simple simulation schemes then need care because $v$ spends time near zero.

*Illustrative parameters used throughout this guide:* $v_0=\theta=0.04$, $\kappa=1.5$, $\xi=0.6$, $\rho=-0.7$. Feller fails ($0.12<0.36$).

| Implied volatility | $\ln(K/F_0)=-0.1$ | 0 | +0.1 |
|---|---:|---:|---:|
| 1 month | 24.1% | 19.4% | 15.3% |
| 6 months | 21.5% | 17.5% | 14.2% |
| 1 year | 19.9% | 16.9% | 14.3% |
| 5 years | 18.4% | 17.4% | 16.4% |

With $\rho=0$ the 6-month smile at $K/F_0=0.8,0.9,1,1.1,1.2$ is 21.9%, 19.4%, 18.2%, 19.2%, 21.0%: symmetric, as Hull–White predicts. Section 10.1 derives the pricing formula.

**GARCH link.** Duan shows how GARCH(1,1) can support an internally consistent option model. Question 23.14 establishes the link between GARCH(1,1) and stochastic volatility.

### 3.5 The SABR Model

$$\boxed{dF=\sigma F^{\beta}\,dz,\qquad\frac{d\sigma}\sigma=v\,dw,\qquad\text{corr}(dz,dw)=\rho}$$

$F$ is a forward price or forward rate. Hull writes $\sigma$ for Hagan et al.'s $\alpha$. Note that there is **no mean reversion**: SABR is designed for a single maturity at a time.

**Hagan's formula.** Define

$$x=(F_0K)^{(1-\beta)/2},\qquad y=(1-\beta)\ln\frac{F_0}K$$

$$A=\frac{\sigma_0}{x\left(1+\frac{y^2}{24}+\frac{y^4}{1920}\right)},\qquad B=1+\left(\frac{(1-\beta)^2\sigma_0^2}{24x^2}+\frac{\rho\beta v\sigma_0}{4x}+\frac{2-3\rho^2}{24}v^2\right)T$$

$$\phi=\frac{vx}{\sigma_0}\ln\frac{F_0}K,\qquad\chi=\ln\left(\frac{\sqrt{1-2\rho\phi+\phi^2}+\phi-\rho}{1-\rho}\right)$$

$$\boxed{\sigma_{\text{imp}}=\frac{AB\phi}\chi,\qquad\text{and }\frac{\sigma_0B}{F_0^{1-\beta}}\text{ when }F_0=K}$$

Use $\sigma_{\text{imp}}$ in Black's model (Chapter 18).

| Parameter | Effect |
|---|---|
| $\sigma_0$ | Level, roughly $\sigma_{\text{lognormal}}\times F_0^{1-\beta}$ |
| $\rho$ | Tilt |
| $v$ | Curvature |
| $\beta$ | Backbone: how ATM volatility moves as $F$ moves. Often fixed at 0.5 for rates |

*Check.* Let $v\to0$. SABR becomes CEV. With $F_0=5$, $\beta=0.5$, $\sigma_0=0.447$, $T=1$:

| $K$ | SABR formula | Exact CEV |
|---:|---:|---:|
| 4 | 21.136% | 21.136% |
| 5 | 19.999% | 19.999% |
| 6 | 19.100% | 19.100% |

**Where it breaks.** The formula is an expansion in $T$. For long maturities and low strikes it can imply a *negative density*. *Illustrative:* $F_0=3\%$, $\beta=0.5$, $\sigma_0=0.035$, $\rho=-0.3$, $v=0.5$, $T=10$. The density $\partial^2c/\partial K^2$ is $+32.9$ at $K=3\%$, $+4.1$ at 1.5%, and **$-2.3$ at 1%**. This is a real arbitrage in the model, and it matters for CMS products that integrate across strikes.

### 3.6 Rough Volatility Models (New in the 11th Edition)

Fractional Brownian motion (Section 14.8) has a **Hurst exponent** $H$:

$$E\left[(W^H_{t+\Delta}-W^H_t)^2\right]=\Delta^{2H}$$

$H=0.5$ is ordinary Brownian motion. $H<0.5$ gives negatively correlated increments and much rougher paths. Gatheral, Jaisson and Rosenbaum (2018) use high-frequency data and find $H$ **between 0.06 and 0.20** for a range of stock indices.

**Rough Heston.** Write the Heston model as

$$\frac{dS_t}{S_t}=(r-q)\,dt+\sqrt{V_t}\left(\rho\,dz_t+\sqrt{1-\rho^2}\,dw_t\right),\qquad dV_t=a(V_L-V_t)\,dt+\xi\sqrt{V_t}\,dz_t$$

with $dz$ and $dw$ uncorrelated. Rough Heston drives the variance with fractional rather than regular Brownian motion. It stays analytically tractable.

**Rough Bergomi** (Bayer, Friz and Gatheral 2016; not in Hull) makes log-variance fractional:

$$V_t=\xi_0(t)\exp\left(\eta\widetilde W^H_t-\tfrac12\eta^2t^{2H}\right)$$

**Why practitioners care.** The at-the-money skew of index options rises steeply as maturity shortens, roughly like $T^{-0.4}$ over a wide range of maturities.

| Model | ATM skew as $T\to0$ |
|---|---|
| Classical stochastic volatility | Tends to a **constant** |
| Rough volatility | Explodes like $T^{H-1/2}$. With $H\approx0.1$ this is $T^{-0.4}$ |
| Limiting case $H\to0$ | $T^{-1/2}$, the steepest rate |

So a rough model fits the short end without adding jumps. Section 10.4 derives the exponent.

**The cost.** The process is not Markovian. Each new increment must have the right correlation with *all* earlier ones, so simulation is slow. Jaber's (2019) **lifted Heston** model imitates rough Heston using only regular Brownian motions.

---

## 4. Section 27.3 — The IVF (Local Volatility) Model

### 4.1 The Model and Its Formula

The models above fit vanillas approximately. A bank often needs an **exact** fit; otherwise its own traders may "arbitrage the bank's internal models" (footnote 16). Derman and Kani, Dupire, and Rubinstein (1994) supplied it:

$$dS=[r(t)-q(t)]S\,dt+\sigma(S,t)S\,dz$$

$$\boxed{[\sigma(K,T)]^2=2\,\frac{\partial c_{\text{mkt}}/\partial T+q(T)c_{\text{mkt}}+K[r(T)-q(T)]\,\partial c_{\text{mkt}}/\partial K}{K^2\,\partial^2c_{\text{mkt}}/\partial K^2}}\tag{27.4}$$

### 4.2 Derivation

Let $h(S,T)$ be the risk-neutral density and $c=e^{-\int r}\int_K^\infty(S-K)h\,dS$. Three facts are needed.

1. $\partial c/\partial K=-e^{-\int r}\,\hat P(S_T>K)$ and $\partial^2c/\partial K^2=e^{-\int r}h(K,T)$.
2. The density obeys the forward (Fokker–Planck) equation $\partial_Th=-\partial_S[(r-q)Sh]+\frac12\partial_{SS}[\sigma^2S^2h]$.
3. $e^{-\int r}\int_K^\infty S\,h\,dS=c-K\,\partial c/\partial K$.

Differentiate $c$ in $T$ and integrate by parts:

$$\frac{\partial c}{\partial T}=-rc+(r-q)\left(c-K\frac{\partial c}{\partial K}\right)+\frac12\sigma^2(K,T)K^2\frac{\partial^2c}{\partial K^2}$$

Collect terms and solve for $\sigma^2$ to obtain (27.4). ∎

**Reading the formula.** With zero rates it is

$$\sigma^2(K,T)=\frac{2\,\partial_Tc}{K^2\,\partial_{KK}c}=\frac{\text{calendar spread}}{\text{butterfly}}$$

Both must be positive to exclude arbitrage. If the input surface contains arbitrage, local variance comes out negative. This is why footnote 19 says that the surface needs smoothing first.

### 4.3 Implementation

| Method | Idea |
|---|---|
| Andersen and Brotherton-Ratcliffe | Equation (27.4) with an implicit finite difference grid |
| Derman–Kani, Rubinstein | **Implied tree**: build a tree consistent with option prices |

The model is recalibrated daily to vanilla prices.

### 4.4 What It Gets Right and Wrong

| Payoff depends on | Priced correctly? | Reason |
|---|---|---|
| Price at **one** time (digitals, spreads) | **Yes** | All marginal distributions match the market |
| Price at **two or more** times (compounds, barriers, cliquets) | **Not necessarily** | The *joint* distribution is assumed, not observed |

Hull and Suo (2002) assume a stochastic volatility world and test the IVF model in it. It works reasonably well for compound options but "sometimes gives serious errors for barrier options." Section 10.2 shows numerically how the model distorts forward smiles.

---

## 5. Section 27.4 — Convertible Bonds

### 5.1 The Contract

A convertible bond bundles several positions:

| Component | Held by | Effect on bond value |
|---|---|---|
| Straight corporate bond | Holder | Floor, exposed to default |
| Option to convert into shares (**conversion ratio** = shares per bond) | Holder | + |
| Call at a set price | **Issuer** | − |
| Put back to the issuer (some bonds) | Holder | + |

**Order of rights.** The holder can always convert after a call. The call is therefore mainly a way of **forcing conversion** earlier than the holder would choose:

$$\boxed{\text{node value}=\min\left[\max(\text{roll-back value},\ \text{conversion value}),\ \max(\text{call price},\ \text{conversion value})\right]}$$

For a bond with a holder put at price $P$, also take the maximum with $P$.

### 5.2 Why Credit Risk Cannot Be Ignored

Ignoring default overvalues the coupons and principal. Two approaches exist:

- **Structural (Ingersoll 1977):** model the firm's total assets, as in Merton (1974). Equity, convertible and other debt are claims on them.
- **Reduced form (used in practice):** model the *stock price* and add a hazard rate $\lambda$. On default the stock falls to zero and the bond pays a recovery amount.

### 5.3 The Tree With a Default Branch

$$\boxed{p_u=\frac{a-de^{-\lambda\Delta t}}{u-d},\quad p_d=\frac{ue^{-\lambda\Delta t}-a}{u-d},\quad p_{\text{def}}=1-e^{-\lambda\Delta t},\quad u=e^{\sigma\sqrt{\Delta t}},\ d=\frac1u}$$

with $a=e^{(r-q)\Delta t}$.

**Derivation.** Two conditions determine the two probabilities:

- *Survival:* $p_u+p_d=e^{-\lambda\Delta t}$
- *Expected return:* $p_uu+p_dd+p_{\text{def}}\times0=a$

Solve the pair. **Conditional on survival** the stock therefore grows at $r-q+\lambda$. The extra $\lambda$ compensates holders for the risk of losing everything.

**Validity.** $p_d>0$ requires $ue^{-\lambda\Delta t}>a$, which is approximately $\lambda+r-q<\sigma/\sqrt{\Delta t}$. Small time steps guarantee it.

### 5.4 Example 27.1 in Full

*Data:* 9-month zero-coupon bond, face \$100, convertible into 2 shares at any time, callable at \$113 at any time. $S_0=50$, $\sigma=30\%$, $q=0$, $\lambda=1\%$, $r=5\%$, recovery \$40, three steps.

**Parameters:** $u=1.1618$, $d=0.8607$, $a=1.0126$, $p_u=0.5115$, $p_d=0.4860$, $p_{\text{def}}=0.0025$.

**Figure 27.2** (stock price above, bond value below; every node also has a branch to default, worth 40):

```
                                       G  78.42
                         D  67.49         156.83
            B  58.09        134.99     H  58.09
A  50.00       116.18    E  50.00         116.18
   107.44   C  43.04        106.78     I  43.04
               101.37    F  37.04         100.00
                             98.61     J  31.88
                                          100.00
```

| Node | Roll-back | Convert ($2S$) | Issuer | Value |
|---|---:|---:|---|---:|
| D | 135.08 | 134.99 | Calls at 113, holder converts | **134.99** |
| E | 106.78 | 100.00 | No call (106.78 < 113) | **106.78** |
| F | 98.61 | 74.08 | No call | **98.61** |
| B | 119.54 | 116.18 | Calls, holder converts | **116.18** |
| C | 101.37 | 86.07 | No call | **101.37** |
| A | 107.44 | 100.00 | No call | **107.44** |

Node E in detail: $(0.5115\times116.18+0.4860\times100+0.0025\times40)e^{-0.05\times0.25}=106.78$.

**Decomposition**

| Quantity | Value |
|---|---:|
| Straight bond (same tree, no conversion) | 95.89 |
| Convertible with no call | 109.16 |
| Convertible with call | 107.44 |
| Conversion option, gross | 13.27 |
| Cost of the issuer's call | −1.72 |

**Convergence.** Three steps are for teaching. With 30, 300 and 1,500 steps the value is 106.73, 106.33 and **106.30**.

### 5.5 Extensions

- **Coupons.** Add the present value of any coupon paid in the next step to the unconverted value.
- **Time-dependent $\lambda,\sigma,r$.** Use a trinomial tree.
- **Hazard rate that depends on $S$.** The constant-$\lambda$ model makes default independent of the stock price, which is unrealistic. Andersen and Buffum (2003/04) take $\lambda\propto1/S^{\alpha}$ and use an implicit finite difference method. See Section 10.5.

---

## 6. Section 27.5 — Path-Dependent Derivatives

### 6.1 When a Tree Can Work

Monte Carlo handles path dependence but is slow and awkward with early exercise. Hull and White (1993) extend the binomial tree. Two conditions must hold:

1. The payoff depends on a **single function $F$** of the path.
2. $F$ at time $t+\Delta t$ can be computed from **$F$ at time $t$ and $S$ at time $t+\Delta t$** alone.

| Payoff | $F$ | Update | Works? |
|---|---|---|---|
| Arithmetic average | Average of $n$ observations | $(nF+S)/(n+1)$ | Yes |
| Geometric average | Geometric mean | $F^{n/(n+1)}S^{1/(n+1)}$ | Yes |
| Lookback | Running minimum or maximum | $\min(F,S)$ or $\max(F,S)$ | Yes |
| Moving average over a sliding window | — | Needs prices leaving the window | **No** (Question 27.13) |

### 6.2 The Algorithm

1. **Build** the tree for $S$.
2. **Forward pass:** find the minimum and maximum of $F$ at each node.
3. **Choose** representative values: minimum, maximum and equally spaced points between.
4. **Backward pass:** at each node and for each representative $F$, compute the new $F$ on each branch, **interpolate** the option value there, and discount.
5. **American:** compare with immediate exercise for each value of $F$.

### 6.3 Figure 27.3 Step by Step

Average price call: $S_0=K=50$, $r=10\%$, $\sigma=40\%$, $T=1$, 20 steps, four averages per node. $u=1.0936$, $d=0.9144$, $p=0.5056$.

| Node | $S$ | Averages | Option values |
|---|---:|---|---|
| X (0.20 yr) | 50.00 | 46.65, 49.04, 51.44, 53.83 | 5.642, 5.923, 6.206, 6.492 |
| Y (0.25 yr, up) | 54.68 | 47.99, 51.12, 54.26, 57.39 | 7.575, 8.101, 8.635, 9.178 |
| Z (0.25 yr, down) | 45.72 | 43.88, 46.75, 49.61, 52.48 | 3.430, 3.750, 4.079, 4.416 |

At X, five prices (times 0 to 4) are in the average. Take the average 51.44:

- **Up:** $(5\times51.44+54.68)/6=51.98$. Interpolate between 51.12 and 54.26:
  $$\frac{(51.98-51.12)\times8.635+(54.26-51.98)\times8.101}{54.26-51.12}=8.247$$
- **Down:** $(5\times51.44+45.72)/6=50.49$, giving 4.182.
- **Value at X:** $(0.5056\times8.247+0.4944\times4.182)e^{-0.1\times0.05}=\mathbf{6.206}$ ✓

### 6.4 Convergence

| Steps | Averages per node | European | American |
|---:|---:|---:|---:|
| 20 | 4 | 7.17 | 7.77 |
| 60 | 100 | 5.58 | 6.17 |
| Analytic approximation (Example 26.3) | | 5.62 | — |

All four tree values were reproduced independently.

**Why 7.17 is so far off.** Option value is convex in $F$, and linear interpolation of a convex function is always too **high**. The error is of order $(\Delta F)^2$ per step and is repeated at every step. Adding time steps *without* adding averages does not fix it. Refine both together. Quadratic interpolation helps.

---

## 7. Section 27.6 — Barrier Options

### 7.1 Why Standard Trees Struggle

A tree knocks the option out at the first **node** at or beyond the barrier, not at the barrier. Define (Figure 27.4):

- **Inner barrier:** nodes just inside the true barrier.
- **Outer barrier:** nodes just outside it. *The standard tree treats this as the true barrier.*

Node spacing is of order $\sqrt{\Delta t}$, so the price error is too. As the number of steps changes, the barrier slides between node levels and the error follows a **sawtooth**.

### 7.2 Three Repairs

**(1) Interpolate.** Value the option with the inner barrier, then the outer, and interpolate linearly on the position of the true barrier.

**(2) Put nodes on the barrier.** Choose $u$ so that $H=S_0u^N$:

$$\boxed{\ln u=\frac{\ln H-\ln S_0}N,\qquad N=\text{int}\left[\frac{\ln H-\ln S_0}{\sigma\sqrt{3\Delta t}}+0.5\right]}$$

This keeps $\ln u$ as close as possible to the usual $\sigma\sqrt{3\Delta t}$. The probabilities match two moments (Figure 27.5):

$$p_u=\frac{(r-q-\sigma^2/2)\Delta t}{2\ln u}+\frac{\sigma^2\Delta t}{2(\ln u)^2},\quad p_m=1-\frac{\sigma^2\Delta t}{(\ln u)^2},\quad p_d=-\frac{(r-q-\sigma^2/2)\Delta t}{2\ln u}+\frac{\sigma^2\Delta t}{2(\ln u)^2}$$

*(For a down barrier, $\ln H-\ln S_0<0$ and $N$ is negative. Round its absolute value to the nearest integer, because int with $+0.5$ is written for a positive ratio.)*

**(3) Adaptive mesh** (Figlewski and Gao 1999). Graft a fine tree onto the coarse one near the barrier. This is the method of choice when $S_0$ is *close* to the barrier.

With binomial trees, Boyle and Lau (1994) choose the number of steps so that a node layer lies just beyond the barrier. This is the binomial version of repair (2).

### 7.3 The Three Methods Compared

*Illustrative:* up-and-out call, $S_0=K=50$, $H=60$, $T=0.5$, $r=5\%$, $q=0$, $\sigma=30\%$. **Exact value 0.5040** (Chapter 26 formula).

| Steps | Outer barrier level | Standard tree | Inner barrier | Interpolated | Nodes on barrier |
|---:|---:|---:|---:|---:|---:|
| 25 | 62.33 | 0.805 | 0.185 | 0.478 | 0.391 |
| 50 | 61.55 | 0.712 | 0.268 | 0.491 | 0.472 |
| 100 | 60.08 | 0.497 | 0.230 | 0.486 | 0.485 |
| **102** | **62.20** | **0.852** | 0.481 | 0.485 | 0.485 |
| 200 | 61.55 | 0.746 | 0.490 | 0.495 | 0.494 |
| 400 | 60.08 | 0.511 | 0.362 | 0.500 | 0.499 |
| 1,600 | 60.08 | 0.515 | 0.436 | 0.503 | 0.503 |

- Moving from 100 to 102 steps *increases* the standard tree's error from 1.5% to 69%. More steps does not mean more accuracy.
- Both repairs converge smoothly. At 100 steps they are within 4%.

**Close to the barrier.** With $S_0=59.5$ the exact value is 0.0323. A 100-step standard tree gives 0.207 and a 400-step tree gives 0.082. To place even *one* node layer between $S_0$ and $H$ at the usual spacing needs $3\sigma^2T/[\ln(H/S_0)]^2\approx1{,}930$ steps. This is why the adaptive mesh exists.

> **Discrete monitoring is a different contract.** If the barrier is checked only daily, the continuous formula is wrong. Broadie, Glasserman and Kou shift the barrier *away* from the asset price by a factor $e^{0.5826\sigma\sqrt{\Delta t}}$ (Chapter 26).

---

## 8. Section 27.7 — Options on Two Correlated Assets

$$dS_i=(r-q_i)S_i\,dt+\sigma_iS_i\,dz_i\ (i=1,2),\qquad dz_1\,dz_2=\rho\,dt$$

If $\rho=0$, build two separate trees and multiply probabilities: $p_1p_2$, $p_1(1-p_2)$, $(1-p_1)p_2$, $(1-p_1)(1-p_2)$. Correlation can enter through the **variables**, the **node positions** or the **probabilities**.

### 8.1 Method 1: Transform the Variables

$$x_1=\sigma_2\ln S_1+\sigma_1\ln S_2,\qquad x_2=\sigma_2\ln S_1-\sigma_1\ln S_2$$

$$\begin{aligned}dx_1&=\left[\sigma_2(r-q_1-\tfrac12\sigma_1^2)+\sigma_1(r-q_2-\tfrac12\sigma_2^2)\right]dt+\sigma_1\sigma_2\sqrt{2(1+\rho)}\,dz_A\\dx_2&=\left[\sigma_2(r-q_1-\tfrac12\sigma_1^2)-\sigma_1(r-q_2-\tfrac12\sigma_2^2)\right]dt+\sigma_1\sigma_2\sqrt{2(1-\rho)}\,dz_B\end{aligned}$$

**Why they are uncorrelated.** The noise terms are $\sigma_1\sigma_2(dz_1+dz_2)$ and $\sigma_1\sigma_2(dz_1-dz_2)$. Their covariance is proportional to $\text{var}(dz_1)-\text{var}(dz_2)=0$, and their variances are $2(1\pm\rho)\sigma_1^2\sigma_2^2\,dt$. Both logs are scaled to the same volatility, and then sum and difference are taken.

Build separate trees for $x_1$ and $x_2$, multiply probabilities, and recover prices with

$$S_1=\exp\left[\frac{x_1+x_2}{2\sigma_2}\right],\qquad S_2=\exp\left[\frac{x_1-x_2}{2\sigma_1}\right]$$

### 8.2 Method 2: A Nonrectangular Tree (Rubinstein 1994)

All four branches have probability 0.25: $(S_1u_1,S_2A)$, $(S_1u_1,S_2B)$, $(S_1d_1,S_2C)$, $(S_1d_1,S_2D)$. With $m_i=(r-q_i-\frac12\sigma_i^2)\Delta t$:

$$u_1=e^{m_1+\sigma_1\sqrt{\Delta t}},\qquad d_1=e^{m_1-\sigma_1\sqrt{\Delta t}}$$

$$\begin{aligned}A&=e^{m_2+\sigma_2\sqrt{\Delta t}\left(\rho+\sqrt{1-\rho^2}\right)},&B&=e^{m_2+\sigma_2\sqrt{\Delta t}\left(\rho-\sqrt{1-\rho^2}\right)}\\C&=e^{m_2-\sigma_2\sqrt{\Delta t}\left(\rho-\sqrt{1-\rho^2}\right)},&D&=e^{m_2-\sigma_2\sqrt{\Delta t}\left(\rho+\sqrt{1-\rho^2}\right)}\end{aligned}$$

This is a **Cholesky decomposition** drawn as a lattice. With $\epsilon_1,\epsilon_2=\pm1$ independent, the move in $\ln S_2$ is $\sigma_2\sqrt{\Delta t}\,(\rho\epsilon_1+\sqrt{1-\rho^2}\,\epsilon_2)$. The four sign combinations give A, B, C, D.

### 8.3 Method 3: Adjust the Probabilities (Hull–White 1994)

Use the equal-probability tree of Section 21.4 for each asset and change only the joint probabilities (Tables 27.2 and 27.3):

| $S_2$ move | $S_1$ down | $S_1$ up |
|---|---:|---:|
| **Up** | $0.25(1-\rho)$ | $0.25(1+\rho)$ |
| **Down** | $0.25(1+\rho)$ | $0.25(1-\rho)$ |

*Check.* The marginal probabilities remain 0.5. The correlation is $E(\epsilon_1\epsilon_2)=0.5(1+\rho)-0.5(1-\rho)=\rho$. ✓

### 8.4 Comparison

*Illustrative:* $S_1=100$, $S_2=95$, $T=1$, $r=5\%$, $q_1=3\%$, $q_2=2\%$, $\sigma_1=30\%$, $\sigma_2=20\%$, $\rho=0.5$. The exchange option pays $\max(S_1-S_2,0)$; Margrabe's formula gives **12.0904**. The rainbow call pays $\max[\max(S_1,S_2)-100,0]$.

| Method | Exchange, 3 steps | 25 | 100 | 200 | American rainbow, 200 steps |
|---|---:|---:|---:|---:|---:|
| Transform | 12.387 | 12.121 | 12.096 | 12.094 | 15.158 |
| Nonrectangular | 11.909 | 12.101 | 12.093 | 12.092 | 15.162 |
| Probabilities | 12.000 | 12.073 | 12.088 | 12.089 | 15.164 |

All three converge to the same answer. Method 3 is the simplest to code because the nodes do not depend on $\rho$. That also makes correlation sensitivities smooth. The cost is $O(n^3)$ for two assets, and it grows by a factor of $n$ per extra asset. Beyond three assets, use Monte Carlo.

---

## 9. Section 27.8 — Monte Carlo Simulation and American Options

### 9.1 The Problem

| | Path-dependent or many variables | American exercise |
|---|---|---|
| Monte Carlo | Natural | Hard: the continuation value is unknown |
| Trees and grids | Hard | Natural |

Tilley (1993) published the first solution. Hull presents two.

**The example.** 3-year American put exercisable at the end of years 1, 2 and 3. $S_0=1.00$, $K=1.10$, $r=6\%$, no dividends. Eight paths (Table 27.4):

| Path | $t=0$ | $t=1$ | $t=2$ | $t=3$ | Payoff at $t=3$ |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.00 | 1.09 | 1.08 | 1.34 | 0.00 |
| 2 | 1.00 | 1.16 | 1.26 | 1.54 | 0.00 |
| 3 | 1.00 | 1.22 | 1.07 | 1.03 | 0.07 |
| 4 | 1.00 | 0.93 | 0.97 | 0.92 | 0.18 |
| 5 | 1.00 | 1.11 | 1.56 | 1.52 | 0.00 |
| 6 | 1.00 | 0.76 | 0.77 | 0.90 | 0.20 |
| 7 | 1.00 | 0.92 | 0.84 | 1.01 | 0.09 |
| 8 | 1.00 | 0.88 | 1.22 | 1.34 | 0.00 |

### 9.2 The Least-Squares Approach (Longstaff and Schwartz 2001)

**Year 2.** Paths 1, 3, 4, 6, 7 are in the money. Regress the discounted later cash flow $V$ on $1,S,S^2$:

| Path | $S$ | $V$ | Fitted continuation | Exercise value | Decision |
|---:|---:|---:|---:|---:|---|
| 1 | 1.08 | $0$ | 0.0369 | 0.02 | Hold |
| 3 | 1.07 | $0.07e^{-0.06}=0.0659$ | 0.0461 | 0.03 | Hold |
| 4 | 0.97 | $0.18e^{-0.06}=0.1695$ | 0.1176 | 0.13 | **Exercise** |
| 6 | 0.77 | $0.20e^{-0.06}=0.1884$ | 0.1520 | 0.33 | **Exercise** |
| 7 | 0.84 | $0.09e^{-0.06}=0.0848$ | 0.1565 | 0.26 | **Exercise** |

$$V=-1.070+2.983S-1.813S^2$$

**Year 1.** Paths 1, 4, 6, 7, 8 are in the money. $V$ is the *realized* cash flow from the year-2 rule, discounted one year:

| Path | $S$ | $V$ | Fitted continuation | Exercise value | Decision |
|---:|---:|---:|---:|---:|---|
| 1 | 1.09 | $0$ | 0.0139 | 0.01 | Hold |
| 4 | 0.93 | $0.13e^{-0.06}=0.1224$ | 0.1092 | 0.17 | **Exercise** |
| 6 | 0.76 | $0.33e^{-0.06}=0.3108$ | 0.2866 | 0.34 | **Exercise** |
| 7 | 0.92 | $0.26e^{-0.06}=0.2449$ | 0.1175 | 0.18 | **Exercise** |
| 8 | 0.88 | $0$ | 0.1533 | 0.22 | **Exercise** |

$$V=2.038-3.335S+1.356S^2$$

*(Fitted values are Hull's. They use the rounded coefficients; full precision changes them by less than 0.001, for example 0.0367 instead of 0.0369, and changes no decision.)*

**Value.** Path 3 pays 0.07 at year 3. Paths 4, 6, 7, 8 pay at year 1:

$$\frac18\left[0.07e^{-0.18}+(0.17+0.34+0.18+0.22)e^{-0.06}\right]=\mathbf{0.1144}$$

This exceeds the 0.10 from immediate exercise, so do not exercise at time zero.

> **Three rules that prevent most coding errors**
> 1. Regress only on **in-the-money** paths. The fit then concentrates where the decision matters.
> 2. Use the fitted value for the **decision** only. Carry forward the *realized* cash flow.
> 3. A path has **at most one** cash flow. When you exercise early, delete the later one.

**Extensions.** Use many exercise dates to approximate continuous exercise, use higher-order or multi-variable basis functions, and include every relevant state variable.

### 9.3 The Exercise Boundary Parameterization Approach (Andersen 2000)

Assume that the put is exercised at time $t$ when $S\le S^*(t)$. Work backward, choosing $S^*(t)$ to **maximize the average value** across paths. $S^*(3)=1.10$.

**Year 2:**

| $S^*(2)$ | below 0.77 | 0.77 | **0.84** | 0.97 | 1.07 | 1.08 |
|---|---:|---:|---:|---:|---:|---:|
| Average value at year 2 | 0.0636 | 0.0813 | **0.1032** | 0.0982 | 0.0938 | 0.0963 |

**Year 1**, given $S^*(2)=0.84$:

| $S^*(1)$ | below 0.76 | 0.76 | **0.88** | 0.92 | 0.93 | 1.09 |
|---|---:|---:|---:|---:|---:|---:|
| Average value at year 1 | 0.0972 | 0.1008 | **0.1283** | 0.1202 | 0.1215 | 0.1228 |

The optimum is $0.84\le S^*(2)<0.97$ and $0.88\le S^*(1)<0.92$. The value at time zero is $0.1283e^{-0.06}=\mathbf{0.1208}$, again above 0.10.

**In practice** tens of thousands of paths determine the boundary. Those paths are then **discarded**, and a fresh simulation values the option.

### 9.4 The Two Approaches Compared

| | Least squares | Boundary parameterization |
|---|---|---|
| Approximates | Continuation value | Exercise rule |
| Needs | Basis functions | The *shape* of the exercise region |
| Work per date | One linear regression | One optimization, often non-smooth |
| Many state variables | Add basis functions | Hard: the boundary becomes a surface |
| Value on the 8 paths | 0.1144 | 0.1208 |

### 9.5 Upper Bounds

Both methods use an estimated exercise rule. Any such rule is at best optimal, so they tend to **underprice**. Andersen and Broadie (2004) compute an **upper bound** from any lower-bound algorithm. The true price is trapped between the two. Section 10.3 proves the result and shows it working.

> **A precision.** "Lower bound" is guaranteed only when the rule is applied to paths that were **not** used to estimate it. On the same paths, the rule has seen the future. With few paths this foresight bias can dominate and the estimate can be too high. Section 10.3 measures it.

---

## 10. Advanced Quantitative Extensions & Practitioner Topics

### 10.1 Fourier Pricing: Heston and Variance-Gamma

**The idea.** Many models have no closed-form density but do have a closed-form **characteristic function**. Let $F_0=S_0e^{(r-q)T}$ and $x=\ln(S_T/F_0)$. Define $\varphi(u)=\hat E[e^{iux}]$. Option prices follow from one numerical integral.

#### (a) Heston's characteristic function

Try $\hat E[e^{iux_T}\mid x_t,v_t]=\exp[iux_t+C(\tau)+D(\tau)v_t]$ with $\tau=T-t$. The backward equation for the forward-measured log price is

$$-\frac{\partial f}{\partial\tau}-\frac v2f_x+\frac v2f_{xx}+\rho\xi v f_{xv}+\frac{\xi^2v}2f_{vv}+\kappa(\theta-v)f_v=0$$

Substitute and collect terms in $v$ and in the constant:

$$D'=\tfrac12\xi^2D^2-bD-\tfrac12(u^2+iu),\qquad C'=\kappa\theta D,\qquad b=\kappa-\rho\xi iu$$

The first is a Riccati equation with constant coefficients. Its fixed points are $(b\pm d)/\xi^2$, where $d=\sqrt{b^2+\xi^2(u^2+iu)}$. With $C(0)=D(0)=0$:

$$\boxed{\begin{aligned}\varphi(u)&=\exp\left[C(T)+D(T)v_0\right],\qquad g=\frac{b-d}{b+d}\\D(T)&=\frac{b-d}{\xi^2}\cdot\frac{1-e^{-dT}}{1-ge^{-dT}},\qquad C(T)=\frac{\kappa\theta}{\xi^2}\left[(b-d)T-2\ln\frac{1-ge^{-dT}}{1-g}\right]\end{aligned}}$$

*Checks:* $\varphi(0)=1$, and $\varphi(-i)=1$, which says that $\hat E(S_T)=F_0$. Both hold numerically.

#### (b) The Little Heston Trap

Heston's original paper uses the other root, $1/g$ and $e^{+dT}$. The two forms are *algebraically identical*. The complex logarithm is not: software returns the principal branch. In the original form the argument of the log winds around the origin as $u$ grows, the branch jumps, and $\varphi$ becomes discontinuous. Albrecher, Mayer, Schoutens and Tistaert (2007) showed that the form above avoids this.

*Illustrative* (Section 3.4 parameters, ATM call, $S_0=100$, $r=q=0$):

| $T$ | First $u$ where the forms disagree | Stable form | Original form | Implied volatility, stable / original |
|---:|---:|---:|---:|---:|
| 1 | none up to $u=30$ | 6.75 | 6.75 | 16.9% / 16.9% |
| 5 | 1.71 | 15.43 | **27.76** | 17.4% / 31.8% |
| 10 | 0.79 | 22.25 | **50.43** | 17.9% / 43.1% |

The error is silent at short maturities and catastrophic at long ones. This is why it is a *trap*.

#### (c) Variance-gamma characteristic function

From the moment generating function in Section 2.4:

$$\boxed{\varphi(u)=e^{iu\omega}\left(1-iu\theta v+\tfrac12\sigma^2vu^2\right)^{-T/v}}$$

#### (d) The Lewis single-integral formula

Write the call as $c=S_0e^{-qT}-e^{-rT}\hat E[\min(S_T,K)]$. Use the identity

$$\int_{-\infty}^\infty\frac{e^{iuy}}{u^2+\frac14}\,du=2\pi e^{-\lvert y\rvert/2}\quad\Longrightarrow\quad\min(e^y,1)=\frac{e^{y/2}}{2\pi}\int_{-\infty}^\infty\frac{e^{iuy}}{u^2+\frac14}\,du$$

Set $y=\ln(S_T/K)=x+k$ with $k=\ln(S_0/K)+(r-q)T$. Take expectations inside the integral, using $\hat E[e^{(iu+1/2)x}]=\varphi(u-\frac i2)$:

$$\boxed{c=S_0e^{-qT}-\frac{\sqrt{S_0K}\,e^{-(r+q)T/2}}\pi\int_0^\infty\text{Re}\left[e^{iuk}\varphi\left(u-\tfrac i2\right)\right]\frac{du}{u^2+\frac14}}\qquad\blacksquare$$

There is no damping parameter to choose, and the integrand decays quickly.

#### (e) The Carr–Madan FFT

The call price does not tend to zero as $\ln K\to-\infty$, so it has no Fourier transform. Carr and Madan (1999) damp it with $e^{\alpha k}$, $k=\ln K$:

$$c(k)=\frac{e^{-\alpha k}}\pi\int_0^\infty\text{Re}\left[e^{-ivk}\psi(v)\right]dv,\qquad\psi(v)=\frac{e^{-rT}\,\varphi_{\ln S_T}\left(v-(\alpha+1)i\right)}{\alpha^2+\alpha-v^2+i(2\alpha+1)v}$$

Discretize with spacing $\eta$ in $v$ and $\lambda$ in $k$. One FFT returns prices at $N$ strikes in $O(N\ln N)$ operations, subject to

$$\lambda\eta=\frac{2\pi}N$$

A fine integration grid therefore means a coarse strike grid. Two warnings: $\alpha$ requires $\hat E(S_T^{\alpha+1})<\infty$, and strikes between grid points must be interpolated carefully.

*Cross-check, Heston* ($S_0=100$, $T=1$, $r=3\%$, $q=1\%$; Monte Carlo with 200,000 paths, 200 steps):

| $K$ | Lewis | Carr–Madan | Monte Carlo (standard error) |
|---:|---:|---:|---:|
| 80 | 23.0480 | 23.0480 | 23.043 (0.032) |
| 100 | 7.8770 | 7.8770 | 7.883 (0.020) |
| 120 | 0.7964 | 0.7968 | 0.794 (0.007) |

The small gap at $K=120$ is *linear interpolation* between FFT strikes, not integration error.

*Cross-check, VG* (Figure 27.1 parameters, $K=100$): Lewis 5.6294, integration over the gamma density 5.6294.

**Which to use?** For calibration to a few dozen strikes, the Lewis integral or the COS method is usually simpler and more accurate than the FFT. The FFT pays off when a dense strike grid is needed.

### 10.2 Local, Stochastic and Local-Stochastic Volatility

#### (a) Gyöngy's theorem connects them

Suppose that the true dynamics are $dS/S=(r-q)dt+\sqrt{v_t}\,dz$ with any random $v_t$. Gyöngy (1986) shows that the diffusion

$$\frac{dS}S=(r-q)\,dt+\sigma_{\text{loc}}(S,t)\,dz,\qquad\boxed{\sigma_{\text{loc}}^2(K,T)=\hat E\left[v_T\mid S_T=K\right]}$$

has the **same distribution of $S_T$ at every date**, hence the same European prices. Dupire's local variance is the market's expected variance given that the price arrives at $K$. Local volatility is therefore a *projection*: it keeps the conditional mean of $v$ and discards its randomness.

#### (b) Why local volatility flattens the forward smile

Consider the smile that will be seen at a future date $T_1$ for options expiring at $T_2$.

- **Local volatility.** The future smile is determined by the surface $\sigma_{\text{loc}}(S,t)$ for $t\in[T_1,T_2]$. A 6-month smile starting in one year uses local volatilities from year 1 to 1.5. The market skew flattens with maturity, so the local skew at those dates is flatter as well. The model is *inhomogeneous in time*: the steep skew is used up early.
- **Stochastic volatility.** With constant parameters the future smile has the same functional form as today's. It depends only on $v_{T_1}$ and time to maturity, so it stays steep.

#### (c) Local-stochastic volatility (LSV)

$$\frac{dS}S=(r-q)\,dt+L(S,t)\sqrt{v_t}\,dz_S,\qquad dv=\kappa(\theta-v)\,dt+\xi\sqrt v\,dz_v$$

The effective variance is $L^2v$. By Gyöngy's theorem vanillas are matched exactly if $\hat E[L^2v\mid S]=\sigma_{\text{Dup}}^2$:

$$\boxed{L^2(S,t)=\frac{\sigma_{\text{Dup}}^2(S,t)}{\hat E[v_t\mid S_t=S]}}$$

$L$ appears inside the process whose conditional expectation defines it, so this is a **McKean–Vlasov** equation. It is solved forward in time, by a Fokker–Planck grid or by the **particle method** of Guyon and Henry-Labordère: at each step sort the paths by $S$, estimate $\hat E[v\mid S]$ in bins, and update $L$.

#### (d) Numerical experiment

*Illustrative.* The "market" is the Heston model of Section 3.4 with $r=q=0$. Its Dupire surface is computed from (27.4). Four models are then simulated with 200,000 paths and 300 steps. LSV with *mixing* $m$ uses vol of vol $m\xi$.

**Vanilla smile, $T=1.5$: all models agree**

| $K/S_0$ | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 |
|---|---:|---:|---:|---:|---:|
| Heston, exact | 22.1% | 19.4% | 16.9% | 14.8% | 13.5% |
| Heston, simulated | 22.2% | 19.5% | 17.0% | 14.8% | 13.6% |
| Local volatility | 22.1% | 19.4% | 17.0% | 14.8% | 13.5% |
| LSV, $m=0.5$ | 22.1% | 19.5% | 17.0% | 14.8% | 13.5% |
| LSV, $m=1$ | 22.1% | 19.5% | 17.0% | 14.8% | 13.6% |

**Forward smile, options on $S_{1.5}/S_1$: they do not**

| $K$ | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 | 0.9 minus 1.1 |
|---|---:|---:|---:|---:|---:|---:|
| Heston | 25.7% | 20.8% | 15.8% | 15.2% | 17.5% | **5.7** |
| Local volatility | 23.7% | 20.2% | 17.9% | 17.3% | 18.1% | **3.0** |
| LSV, $m=0.5$ | 24.7% | 20.6% | 17.2% | 16.0% | 17.1% | **4.6** |
| LSV, $m=1$ | 25.6% | 20.8% | 15.8% | 15.1% | 17.4% | **5.6** |

- Local volatility halves the forward skew even though its vanilla fit is perfect.
- LSV with $m=1$ recovers Heston, as it must, since then $L\approx1$. Intermediate $m$ interpolates, and desks calibrate it to traded barriers or cliquets.

> **"Local volatility underprices cliquets": true or false?** It depends on the payoff. Here local volatility underprices forward-start options in the *left wing* (23.7% against 25.7%) but **overprices them at the money** (17.9% against 15.8%). A capped and floored period paying $\min[\max(R,0),10\%]$ is worth 3.45% under local volatility and 3.28% under Heston. The usual slogan describes structures that are long forward skew or long volatility of volatility. Check the exposure before applying it.

| | Vanilla fit | Forward smile | Cost |
|---|---|---|---|
| Local volatility | Exact | Flattens | Low |
| Stochastic volatility | Approximate | Realistic | Low |
| LSV | Exact | Tunable | High: needs a forward calibration |
| Rough volatility | Very good with few parameters | Realistic, steep | High: non-Markovian |

### 10.3 American Monte Carlo: Lower and Upper Bounds

Let $h_t$ be the *discounted* exercise value and $V_0=\sup_\tau\hat E[h_\tau]$, where $\tau$ ranges over stopping times.

#### (a) The lower bound

Any rule $\hat\tau$ that uses only information available at the time is a stopping time. Hence

$$\hat E[h_{\hat\tau}]\le\sup_\tau\hat E[h_\tau]=V_0$$

A regression error can only make $\hat\tau$ suboptimal. On **fresh** paths the LSMC estimator is therefore biased low. On the *fitting* paths $\hat\tau$ depends on future values of those same paths. It is then not a stopping time, and the argument fails.

#### (b) The upper bound (Rogers 2002; Haugh and Kogan 2004)

Take any martingale $M$ with $M_0=0$. By optional stopping $\hat E[M_\tau]=0$, so

$$V_0=\sup_\tau\hat E[h_\tau-M_\tau]\le\hat E\left[\max_t(h_t-M_t)\right]$$

**The bound is tight.** The discounted price process $V_t$ is a supermartingale. Its Doob–Meyer decomposition is $V_t=V_0+M_t^*-A_t^*$ with $A^*$ increasing and $A_0^*=0$. Since $h_t\le V_t$,

$$h_t-M_t^*\le V_t-M_t^*=V_0-A_t^*\le V_0$$

for every $t$ on *every path*. So $\hat E[\max_t(h_t-M_t^*)]\le V_0$. Combining both inequalities:

$$\boxed{\sup_\tau\hat E[h_\tau]=V_0=\inf_M\hat E\left[\max_t(h_t-M_t)\right]}\qquad\blacksquare$$

**Interpretation.** With $M=0$ the holder has perfect foresight and picks the best date in hindsight. That is worth far too much. The martingale is a **fair fee for foresight**. The optimal $M^*$ is the gain on the perfect hedge, and charging it removes the entire benefit of seeing the future.

#### (c) Andersen–Broadie in practice

1. Take the LSMC exercise rule and its approximate value function $\hat V$.
2. Build $M$ from its martingale increments: $M_{i}-M_{i-1}=\hat V_{i}-\hat E_{i-1}[\hat V_{i}]$, all discounted.
3. The conditional expectation normally needs **nested simulation**. Inner paths are noisy, and because the maximum is convex, noise pushes the bound *up*. The upper bound stays valid.
4. Report the lower bound, the upper bound and their gap.

*Illustrative:* the American put of Chapter 21 with 10 exercise dates, $S_0=K=50$, $r=10\%$, $\sigma=40\%$, $T=5/12$. The exact Bermudan value by quadrature is **4.2590**; the European value is 4.0760. The rule was fitted on 100,000 paths, the lower bound used 400,000 fresh paths, and the upper bound used 100,000. One-dimensional quadrature replaced nested simulation.

| Regression | Lower bound (s.e.) | Upper bound (s.e.) |
|---|---:|---:|
| Linear | 4.228 (0.008) | 4.2699 (0.0008) |
| Quadratic | 4.254 (0.008) | 4.2625 (0.0004) |
| Cubic | 4.257 (0.008) | 4.2611 (0.0004) |

| Martingale used in the dual | Upper bound |
|---|---:|
| None (perfect foresight) | 6.70 |
| Discounted European put | 4.282 |
| Andersen–Broadie, cubic | 4.261 |

Three lessons. The bounds trap the true value. A poor rule still gives a good upper bound. And the dual estimator has **20 times** smaller standard error, because the martingale works as a control variate.

**Foresight bias measured** (fifth-degree regression, same option):

| Paths | Value on fitting paths | Same rule, fresh paths |
|---:|---:|---:|
| 100 | **4.83** | 4.00 |
| 400 | 4.46 | 4.18 |
| 2,000 | 4.31 | 4.23 |
| 20,000 | 4.26 | 4.26 |

With 100 paths the "lower bound" is 13% *too high*.

*Back to the eight paths.* The perfect-foresight value of the put in Section 9 is 0.1243. The two estimates, 0.1144 and 0.1208, lie below it, as they must.

### 10.4 The Mathematics of Rough Volatility

#### (a) Volterra representation

Fractional Brownian motion can be built from ordinary Brownian motion with a power-law kernel. The Riemann–Liouville version is

$$\boxed{\widetilde W^H_t=\sqrt{2H}\int_0^t(t-s)^{H-1/2}\,dW_s},\qquad\text{var}(\widetilde W^H_t)=t^{2H}$$

- $H=\frac12$: the kernel is 1 and $\widetilde W=W$.
- $H<\frac12$: the kernel is **singular** at $s=t$. The latest shock has an unbounded immediate effect that then decays slowly, as a power law rather than exponentially.
- The whole history of $W$ enters, so $\widetilde W^H$ is neither Markovian nor, for $H\ne\frac12$, a semimartingale. Volatility may be rough because it is not itself a traded price.

**Rough Heston** puts the same kernel in the variance equation, with $\alpha=H+\frac12$:

$$V_t=V_0+\frac1{\Gamma(\alpha)}\int_0^t(t-s)^{\alpha-1}\left[a(V_L-V_s)\,ds+\xi\sqrt{V_s}\,dW_s\right]$$

Its characteristic function has the Heston structure, but the Riccati equation becomes *fractional*: $D^{\alpha}\psi=\frac12\xi^2\psi^2-(a-\rho\xi iu)\psi-\frac12(u^2+iu)$. The lifted model writes the kernel as a sum of exponentials, $(t-s)^{\alpha-1}\approx\sum_jw_je^{-x_j(t-s)}$. Each term is an ordinary Markov factor.

#### (b) Why the ATM skew scales as $T^{H-1/2}$

To first order in volatility of volatility (Bergomi and Guyon), the ATM skew is

$$\psi(T)=\frac{\partial\sigma_{\text{imp}}}{\partial\ln K}\bigg|_{K=F_0}\approx\frac{1}{2\,\sigma^3T^2}\int_0^Tdt\int_t^Tdu\,\frac{d\langle\ln S,\,\xi^u\rangle_t}{dt}$$

where $\xi^u_t=\hat E_t[V_u]$ is the forward variance. In words, the skew is the accumulated covariance between today's return and *future* variance.

For rough Bergomi with flat $\xi_0=\sigma^2$, a shock $dW_t$ moves $\xi^u$ by $\xi_0\eta\sqrt{2H}(u-t)^{H-1/2}dW_t$. The covariance rate is $\rho\eta\sqrt{2H}\,\sigma^3(u-t)^{H-1/2}$. Integrate twice:

$$\int_0^T\!\!\int_t^T(u-t)^{H-1/2}\,du\,dt=\frac{T^{H+3/2}}{(H+\frac12)(H+\frac32)}$$

$$\boxed{\psi(T)\approx\frac{\rho\,\eta\sqrt{2H}}{2\left(H+\frac12\right)\left(H+\frac32\right)}\,T^{H-1/2}}$$

- **$H=\frac12$:** $\psi\to\rho\eta/4$, a constant. In Heston terms, $\psi(0)=\rho\xi/(4\sqrt{v_0})$. Classical models cannot do better than $O(1)$.
- **$H=0.1$:** $\psi\propto T^{-0.4}$.

*Check 1: Heston.* $\rho\xi/(4\sqrt{v_0})=-0.7\times0.6/0.8=-0.525$. Fourier prices give:

| $T$ | 1 week | 1 month | 3 months | 6 months | 1 year | 2 years | 5 years |
|---|---:|---:|---:|---:|---:|---:|---:|
| ATM skew | −0.527 | −0.531 | −0.499 | −0.414 | −0.300 | −0.196 | −0.100 |

It flattens out at the short end, exactly where market skews keep steepening.

*Check 2: rough Bergomi by simulation.* $\eta=1.9$, $\rho=-0.7$, $\xi_0=0.04$, 100,000 paths, 200 steps, exact covariance:

| $T$ | $H=0.1$: skew | Formula | $H=0.5$: skew | Formula |
|---|---:|---:|---:|---:|
| 1 day | −2.63 | −2.82 | −0.330 | −0.333 |
| 1 week | −1.37 | −1.50 | −0.329 | −0.333 |
| 1 month | −0.74 | −0.84 | −0.325 | −0.333 |
| 3 months | −0.46 | −0.54 | −0.314 | −0.333 |
| 1 year | −0.25 | −0.31 | −0.271 | −0.333 |

A log-log fit over the first four maturities has slope $-0.42$ for $H=0.1$, close to the theoretical $-0.40$, and $-0.01$ for $H=0.5$. The formula is first order in $\eta$, so its *level* is 7%–25% too steep here while its *exponent* is accurate.

> **Do not overclaim.** Jumps can also produce an exploding short-dated skew. A steep skew is evidence *against* classical diffusive volatility, not proof *for* roughness. Whether a single power law holds down to the very shortest maturities is still debated.

### 10.5 Convertible Bonds: Tsiveriotis–Fernandes Against Hazard-Rate PDEs

#### (a) The hazard-rate PDE

Hedge a convertible $V$ with $\partial V/\partial S$ shares. Over $dt$ the bond defaults with probability $\lambda\,dt$, jumping to recovery $R$ while the stock jumps to zero. Setting the expected return to $r$:

$$\boxed{\frac{\partial V}{\partial t}+(r-q+\lambda)S\frac{\partial V}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2V}{\partial S^2}-(r+\lambda)V+\lambda R=0}$$

subject to $V\ge$ conversion value and the call constraint of Section 5.1. This is the continuous-time limit of Hull's tree. Setting $\lambda=\lambda(S,t)$ gives **Andersen–Buffum**. In the tree one simply uses $\lambda(S)$ at each node.

Setting $R=0$ leaves BSM with $r$ replaced by $r+\lambda$, which is Question 27.25.

#### (b) Tsiveriotis–Fernandes (1998)

Split $V$ into a **cash-only** part $B$ (coupons, principal, call and put payments in cash) and an equity part $V-B$. The issuer can always deliver its own shares, so discount equity at $r$ and cash at $r+r_c$, where $r_c$ is the credit spread:

$$\frac{\partial V}{\partial t}+(r-q)S\frac{\partial V}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2V}{\partial S^2}-r(V-B)-(r+r_c)B=0$$

$$\frac{\partial B}{\partial t}+(r-q)S\frac{\partial B}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2B}{\partial S^2}-(r+r_c)B=0$$

On conversion $B=0$. On a cash call or put, $B$ equals the cash paid.

**What is missing.** The stock drifts at $r-q$ with no jump. So the model charges the bond for default but never tells the stock about it. Ayache, Forsyth and Vetzal (2003) stress this inconsistency.

#### (c) How much does it matter?

*Example 27.1* (short, low credit risk, $r_c=\lambda(1-R)=0.6\%$): TF gives 107.42 against 107.44 with three steps, and 106.20 against 106.30 with 1,500. The choice hardly matters.

*Illustrative:* 5-year zero-coupon convertible, face 100, one share, not callable, $r=4\%$, $\sigma=30\%$, $\lambda=5\%$, $R=40$, $r_c=3\%$, 1,000 steps:

| $S$ | Hazard, constant $\lambda$ | TF | Hazard, $\lambda(S)\propto1/S$ | Delta, constant $\lambda$ | Delta, $\lambda(S)$ |
|---:|---:|---:|---:|---:|---:|
| 20 | 72.2 | 70.7 | 59.3 | 0.08 | **0.64** |
| 40 | 76.5 | 74.1 | 71.0 | 0.36 | **0.59** |
| 60 | 86.3 | 82.4 | 83.6 | 0.60 | 0.68 |
| 80 | 99.8 | 94.8 | 98.0 | 0.75 | 0.76 |
| 100 | 115.8 | 110.1 | 114.0 | 0.84 | 0.83 |
| 140 | 151.7 | 144.6 | 149.1 | 0.93 | 0.91 |

*($\lambda(S)=5.19\%\times80/S$, scaled so that the 5-year survival probability from $S=80$ matches the constant-$\lambda$ case.)*

- **TF is lower at every price shown**, by about 5% at $S=80$. It omits the $+\lambda$ in the stock drift, so it undervalues the conversion option.
- **Constant $\lambda$ gives a false floor.** At $S=20$ it values the bond at 72 with almost no delta. With $\lambda(S)$, a falling stock signals rising default risk, the bond floor collapses, and delta stays near 0.6.

#### (d) Convertible arbitrage

The classic trade is **long the convertible, short delta shares**.

| Source of P&L | Exposure |
|---|---|
| Gamma and vega | Long cheap optionality: gains if realized volatility exceeds implied |
| Carry | Coupon plus short rebate, less stock borrow cost, dividends and financing |
| Credit | Long spread risk: hedge with CDS or extra short stock |
| Liquidity | Long an illiquid bond with leverage: the main source of large losses |

The table in (c) is the practitioner's lesson. For a **busted convertible** (low $S$), the constant-hazard delta says short 8 shares per 100 bonds, while the equity-linked model says 64. The first position is really an unhedged credit bet. In 2008 falling prices, widening spreads, forced deleveraging and restrictions on short selling hit the trade together.

---

## 11. Complete Worked Solutions to All Practice Questions (27.1–27.25)

Every number below was computed in Python. Where a question leaves a convention open, the assumption is stated.

---

### Question 27.1
**Problem:** Confirm that the CEV model formulas satisfy put–call parity.

**Solution:** Parity requires $c-p=S_0e^{-qT}-Ke^{-rT}$.

**Case $0<\beta<1$.** Write $X=\chi^2(a,b+2,c)$ and $Y=\chi^2(c,b,a)$.

$$c-p=\left\{S_0e^{-qT}(1-X)-Ke^{-rT}Y\right\}-\left\{Ke^{-rT}(1-Y)-S_0e^{-qT}X\right\}=S_0e^{-qT}-Ke^{-rT}\ \checkmark$$

**Case $\beta>1$.** Write $X=\chi^2(c,-b,a)$ and $Y=\chi^2(a,2-b,c)$. The algebra is identical. ✓

*Numerical check* ($S_0=100$, $K=95$, $r=5\%$, $q=2\%$, $T=1$): for $\beta=0.5$, $13.8043-6.1512=7.6531$; for $\beta=1.5$, $13.5773-5.9242=7.6531$; and $100e^{-0.02}-95e^{-0.05}=7.6531$.

---

### Question 27.2
**Problem:** Merton's jump–diffusion price of a European call with $r=5\%$, $q=0$, $\lambda=0.3$, $k=50\%$, $\sigma=25\%$, $S_0=30$, $K=30$, $s=50\%$, $T=1$.

**Solution:** $\lambda'=0.3\times1.5=0.45$, $\gamma=\ln1.5=0.4055$, $\lambda k=0.15$. For each $n$:

$$r_n=0.05-0.15+0.4055n,\qquad\sigma_n=\sqrt{0.0625+0.25n}$$

| $n$ | Weight $e^{-0.45}0.45^n/n!$ | $r_n$ | $\sigma_n$ | $f_n$ | Weight × $f_n$ |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.637628 | −10.00% | 25.00% | 1.8101 | 1.1542 |
| 1 | 0.286933 | 30.55% | 55.90% | 10.4896 | 3.0098 |
| 2 | 0.064560 | 71.09% | 75.00% | 16.6518 | 1.0750 |
| 3 | 0.009684 | 111.64% | 90.14% | 20.9246 | 0.2026 |
| 4 | 0.001089 | 152.19% | 103.08% | 23.8570 | 0.0260 |
| 5 | 0.000098 | 192.73% | 114.56% | 25.8554 | 0.0025 |
| 6 | 0.000007 | 233.28% | 125.00% | 27.2105 | 0.0002 |

$$c=\mathbf{\$5.47}\quad(5.4704)$$

*Checks:* Monte Carlo with 4 million trials gives 5.481 (standard error 0.008). With no jumps BSM gives 3.70, so jump risk adds almost 50%. The jump price corresponds to an implied volatility of 40.6%. DerivaGem was not available here, so the Monte Carlo simulation replaces that check.

---

### Question 27.3
**Problem:** Confirm that Merton's model satisfies put–call parity when one plus the jump size is lognormal.

**Solution:** Let $w_n=e^{-\lambda'T}(\lambda'T)^n/n!$. Each term $f_n$ is a BSM price with rate $r_n$, so it satisfies parity:

$$c-p=\sum_nw_n\left(S_0e^{-qT}-Ke^{-r_nT}\right)$$

*First part.* The Poisson weights sum to 1, giving $S_0e^{-qT}$.

*Second part.* Since $e^{-r_nT}=e^{-rT}e^{\lambda kT}(1+k)^{-n}$ and $\lambda'=\lambda(1+k)$,

$$\sum_nw_ne^{-r_nT}=e^{-rT}e^{\lambda kT-\lambda'T}\sum_n\frac{(\lambda T)^n}{n!}=e^{-rT}e^{\lambda kT-\lambda(1+k)T+\lambda T}=e^{-rT}$$

Hence $c-p=S_0e^{-qT}-Ke^{-rT}$. ∎

*Check with Question 27.2:* $c-p=5.4704-4.0073=1.4631=30-30e^{-0.05}$. ✓

---

### Question 27.4
**Problem:** Volatility will be 20% for months 0–6, 22% for months 6–12 and 24% for months 12–24. What volatility should be used in BSM for a 2-year option?

**Solution:** Average the variance rate over time:

$$\bar V=\frac{0.5(0.20^2)+0.5(0.22^2)+1.0(0.24^2)}2=\frac{0.0200+0.0242+0.0576}2=0.0509$$

$$\sigma=\sqrt{0.0509}=\mathbf{22.56\%}$$

---

### Question 27.5
**Problem:** Jumps always reduce the asset price to zero, with $\lambda$ jumps per year on average. Show that the European call price is the same as in a world with no jumps but with risk-free rate $r+\lambda$. Do jumps raise or lower the call value?

**Solution:** Here $k=-1$, so the diffusion drift between jumps is $r-q-\lambda k=r-q+\lambda$.

- *One or more jumps* (probability $1-e^{-\lambda T}$): $S_T=0$ and the call pays nothing.
- *No jumps* (probability $e^{-\lambda T}$): $S_T$ is lognormal with expected growth $r-q+\lambda$ and volatility $\sigma$. The expected payoff is
  $$S_0e^{(r-q+\lambda)T}N(d_1)-KN(d_2),\qquad d_1=\frac{\ln(S_0/K)+(r+\lambda-q+\sigma^2/2)T}{\sigma\sqrt T},\quad d_2=d_1-\sigma\sqrt T$$

Multiply by the probability and discount at $r$:

$$c=e^{-rT}e^{-\lambda T}\left[S_0e^{(r-q+\lambda)T}N(d_1)-KN(d_2)\right]=\boxed{S_0e^{-qT}N(d_1)-Ke^{-(r+\lambda)T}N(d_2)}$$

This is BSM with $r$ replaced by $r+\lambda$. ∎

**Direction.** Call values increase with the risk-free rate, so the possibility of jumps **increases** the call price. The holder loses at most the option value in a crash, while the stock must grow faster in the other states to compensate.

*Illustrative:* $S_0=K=100$, $r=5\%$, $\sigma=20\%$, $T=1$, $\lambda=10\%$. The call rises from 10.45 to **16.36**. By parity the put rises from 5.57 to 11.48.

---

### Question 27.6
**Problem:** Rates and volatilities are $(r_1,\sigma_1)$ for time $t_1$ and $(r_2,\sigma_2)$ for time $t_2$, with $T=t_1+t_2$, in a risk-neutral world and with no dividends. Find the distribution of $S_T$ (a) in terms of these, (b) in terms of averages, (c) for three subintervals, and (d) for continuous functions of time.

**Solution:** Let $\phi(m,V)$ denote a normal distribution with mean $m$ and variance $V$.

**(a)** From Chapter 15, the log return over each interval is normal, and the two are independent:

$$\ln S_{t_1}-\ln S_0\sim\phi\left[(r_1-\tfrac12\sigma_1^2)t_1,\ \sigma_1^2t_1\right],\qquad\ln S_T-\ln S_{t_1}\sim\phi\left[(r_2-\tfrac12\sigma_2^2)t_2,\ \sigma_2^2t_2\right]$$

Means and variances add:

$$\ln S_T\sim\phi\left[\ln S_0+(r_1-\tfrac12\sigma_1^2)t_1+(r_2-\tfrac12\sigma_2^2)t_2,\ \ \sigma_1^2t_1+\sigma_2^2t_2\right]$$

**(b)** Define $\bar r=(r_1t_1+r_2t_2)/T$ and $\bar V=(\sigma_1^2t_1+\sigma_2^2t_2)/T$. Then

$$\ln S_T\sim\phi\left[\ln S_0+(\bar r-\tfrac12\bar V)T,\ \bar VT\right]$$

**(c)** With three subintervals:

$$\ln S_T\sim\phi\left[\ln S_0+\sum_{i=1}^3(r_i-\tfrac12\sigma_i^2)t_i,\ \sum_{i=1}^3\sigma_i^2t_i\right]$$

With $\bar r=\sum r_it_i/T$ and $\bar V=\sum\sigma_i^2t_i/T$, the result in (b) is unchanged.

**(d)** Divide $[0,T]$ into $n$ short intervals over which $r$ and $\sigma$ are approximately constant. By (c), $\ln S_T$ is normal with mean $\ln S_0+\sum(r_i-\frac12\sigma_i^2)\Delta t$ and variance $\sum\sigma_i^2\Delta t$. As $n\to\infty$ the sums become integrals:

$$\bar r=\frac1T\int_0^Tr(t)\,dt,\qquad\bar V=\frac1T\int_0^T\sigma^2(t)\,dt$$

$$\ln S_T\sim\phi\left[\ln S_0+(\bar r-\tfrac12\bar V)T,\ \bar VT\right]\qquad\blacksquare$$

This proves the claim used in Section 3.1.

---

### Question 27.7
**Problem:** Write down the equations for simulating the asset price in the model of equations (27.2) and (27.3).

**Solution:** Let $\rho$ be the correlation between $dz_S$ and $dz_V$. Draw independent standard normals $\epsilon_1$ and $\epsilon_2$ at each step, and set

$$\epsilon_S=\epsilon_1,\qquad\epsilon_V=\rho\epsilon_1+\sqrt{1-\rho^2}\,\epsilon_2$$

Then update, using $V_t$ at the *start* of the step in both equations:

$$\boxed{\begin{aligned}\ln S_{t+\Delta t}&=\ln S_t+\left(r-q-\frac{V_t}2\right)\Delta t+\epsilon_S\sqrt{V_t\Delta t}\\V_{t+\Delta t}&=V_t+a(V_L-V_t)\Delta t+\xi V_t^{\alpha}\,\epsilon_V\sqrt{\Delta t}\end{aligned}}$$

Equivalently $S_{t+\Delta t}=S_t\exp[(r-q-V_t/2)\Delta t+\epsilon_S\sqrt{V_t\Delta t}]$.

**Practical point.** The discretized $V$ can become negative even when the continuous process cannot. The usual fix is *full truncation*: use $\max(V_t,0)$ wherever $V_t$ appears on the right-hand side, apart from the leading $V_t$ term. In the Heston simulation of Section 10.1, 11% of paths had $V\le0$ at the final step, so this is not a rare event.

---

### Question 27.8
**Problem:** "The IVF model does not necessarily get the evolution of the volatility surface correct." Explain.

**Solution:** The IVF model is fitted to **today's** surface. It therefore gets the risk-neutral distribution of $S_t$ at each future time right, *as seen from today*.

It does not get the **joint** distribution of prices at different times right. The future volatility surface depends on the distribution of $S_{T_2}$ *conditional* on $S_{T_1}$, and this is a statement about joint behaviour. In the model that conditional distribution follows mechanically from $\sigma(S,t)$. In reality volatility has its own randomness.

So if the model is used today to predict the surface one year from now, the prediction can be wrong. Section 10.2 gives a measured example: with a perfect vanilla fit, the forward 6-month skew was 3.0 points instead of 5.7. This is why the model must be recalibrated daily and why products that depend on the future surface can be mispriced.

---

### Question 27.9
**Problem:** "The IVF model correctly values any derivative whose payoff depends on the value of the underlying asset at only one time." Explain why.

**Solution:** Suppose that the payoff is $f(S_T)$.

1. The model matches market prices of European calls with maturity $T$ at *all* strikes.
2. By the Breeden–Litzenberger result (Chapter 20), $g(K)=e^{rT}\,\partial^2c/\partial K^2$. Matching all call prices is the same as matching the entire risk-neutral density of $S_T$.
3. The value is $e^{-rT}\int f(S_T)g(S_T)\,dS_T$. It depends on nothing but that density.

Equivalently, any payoff $f(S_T)$ can be replicated statically by a portfolio of bonds, forwards and European options maturing at $T$. The model prices every piece correctly, so it prices the package correctly.

---

### Question 27.10
**Problem:** Three-step tree for an American floating lookback call on a currency: $S_0=1.6$, $r=5\%$, $r_f=8\%$, $\sigma=15\%$, $T=18$ months. Use the approach of Section 27.5.

**Solution:** $\Delta t=0.5$ and

$$u=e^{0.15\sqrt{0.5}}=1.1119,\quad d=0.8994,\quad a=e^{(0.05-0.08)0.5}=0.9851,\quad p=\frac{0.9851-0.8994}{1.1119-0.8994}=0.4035$$

The path function is the minimum rate so far (including today). Exercise pays $S-S_{\min}$. The discount factor is $e^{-0.025}=0.9753$.

| Time | $S$ | $S_{\min}$ | Continuation | Exercise | Value |
|---|---:|---:|---:|---:|---:|
| 18 months | 2.1994 | 1.6000 | — | 0.5994 | 0.5994 |
| | 1.7790 | 1.6000 | — | 0.1790 | 0.1790 |
| | 1.7790 | 1.4390 | — | 0.3400 | 0.3400 |
| | 1.4390 | 1.4390 | — | 0 | 0 |
| | 1.4390 | 1.2942 | — | 0.1448 | 0.1448 |
| | 1.1639 | 1.1639 | — | 0 | 0 |
| 12 months | 1.9781 | 1.6000 | 0.3400 | **0.3781** | 0.3781 |
| | 1.6000 | 1.6000 | 0.0704 | 0 | 0.0704 |
| | 1.6000 | 1.4390 | 0.1338 | **0.1610** | 0.1610 |
| | 1.2942 | 1.2942 | 0.0570 | 0 | 0.0570 |
| 6 months | 1.7790 | 1.6000 | **0.1898** | 0.1790 | 0.1898 |
| | 1.4390 | 1.4390 | 0.0965 | 0 | 0.0965 |
| Today | 1.6000 | 1.6000 | 0.1308 | 0 | **0.1308** |

$$\text{Value}=e^{-0.025}(0.4035\times0.1898+0.5965\times0.0965)=\mathbf{0.131}$$

Early exercise is optimal at two of the 12-month states, because $r_f>r$ makes waiting expensive. The European version is worth 0.1187 on the same tree. The ratio method of Question 27.20, with early exercise added, gives the same 0.1308.

---

### Question 27.11
**Problem:** What happens to the variance-gamma model as $v$ tends to zero?

**Solution:** The gamma variable $g$ has mean $T$ and variance $vT$. As $v\to0$ the variance vanishes and $g\to T$: economic time becomes calendar time.

For the drift correction, expand the logarithm:

$$\omega=\frac Tv\ln\left(1-\theta v-\frac{\sigma^2v}2\right)\to-\left(\theta+\frac{\sigma^2}2\right)T$$

So $\ln S_T$ is normal with mean

$$\ln S_0+(r-q)T-\theta T-\tfrac12\sigma^2T+\theta T=\ln S_0+\left(r-q-\tfrac12\sigma^2\right)T$$

and standard deviation $\sigma\sqrt T$. The parameter $\theta$ cancels. The model becomes **geometric Brownian motion**, and option prices tend to BSM.

*Check* (Figure 27.1 parameters, ATM call, BSM = 5.6372): $v=0.5,\ 0.1,\ 0.01,\ 0.001$ gives 5.6294, 5.6184, 5.6349, 5.6370. ✓

---

### Question 27.12
**Problem:** Three-step tree for an American put on the geometric average of a non-dividend-paying stock: $S_0=K=40$, $r=10\%$, $\sigma=35\%$, $T=3$ months. The average is measured from today to maturity.

**Solution:** $\Delta t=1/12$, $u=e^{0.35\sqrt{1/12}}=1.1063$, $d=0.9039$, $a=1.0084$, $p=0.5161$, discount factor $0.9917$. The average includes today's price, and early exercise pays $\max(40-G,0)$ with $G$ the average to date. If $G$ is the average after $m$ observations, the next is $G^{m/(m+1)}S^{1/(m+1)}$.

| Time | $S$ | $G$ | Continuation | Exercise | Value |
|---|---:|---:|---:|---:|---:|
| 3 months | 54.16 | 46.55 | — | 0 | 0 |
| | 44.25 | 44.25, 42.07, 40.00 | — | 0, 0, 0 | 0, 0, 0 |
| | 36.16 | 40.00 | — | 0 | 0 |
| | 36.16 | 38.03 | — | 1.970 | 1.970 |
| | 36.16 | 36.16 | — | 3.844 | 3.844 |
| | 29.54 | 34.37 | — | 5.625 | 5.625 |
| 2 months | 48.96 | 44.25 | 0 | 0 | 0 |
| | 40.00 | 41.37 (up first) | 0 | 0 | 0 |
| | 40.00 | 38.68 (down first) | 0.946 | **1.325** | 1.325 |
| | 32.68 | 36.16 | 4.667 | 3.844 | 4.667 |
| 1 month | 44.25 | 42.07 | 0 | 0 | 0 |
| | 36.16 | 38.03 | 2.917 | 1.970 | 2.917 |
| Today | 40.00 | 40.00 | 1.400 | 0 | **1.400** |

$$\text{Value}=e^{-0.1/12}(0.5161\times0+0.4839\times2.9175)=\mathbf{\$1.40}$$

*Detail for the exercised state* ($S=40$, $G=38.68$): the up branch leads to $G=40.00$ (payoff 0) and the down branch to $G=38.03$ (payoff 1.970). Continuation is $0.9917\times0.4839\times1.970=0.946<1.325$. Without early exercise the value is 1.307.

---

### Question 27.13
**Problem:** Can the approach of Section 27.5 value a 2-year American option paying $\max(S_{\text{ave}}-K,0)$, where $S_{\text{ave}}$ is the average price over the three months preceding exercise?

**Solution:** **No.** Condition 2 of Section 27.5 fails. The method requires that the path function at $t+\Delta t$ can be calculated from its value at $t$ and the asset price at $t+\Delta t$.

Here the average is taken over a **moving window**. When time moves forward, a new price enters and the *oldest price leaves*. With $m$ observations in the window,

$$F_{t+\Delta t}=F_t+\frac{S_{t+\Delta t}-S_{t+\Delta t-m\Delta t}}m$$

This needs the price from three months ago, which is not known from $F_t$ and $S_{t+\Delta t}$. Two paths with the same $F_t$ and $S_t$ can have different future averages.

**What would work?** Carrying the last $m$ prices as state variables is exact but the number of states grows exponentially in $m$. The practical answer is **least-squares Monte Carlo** (Section 27.8), with $S$, the current average and perhaps some lagged prices as regressors. If the option were *European*, the window would be fixed (months 21–24) and the tree method would work.

---

### Question 27.14
**Problem:** Verify that the 6.492 number in Figure 27.3 is correct.

**Solution:** This is the value at node X ($S=50$) for an average of 53.83. Five prices are in the average.

**Up to Y** ($S=54.68$):

$$\frac{5\times53.83+54.68}6=53.97$$

This lies between 51.12 (value 8.101) and 54.26 (value 8.635):

$$\frac{(53.97-51.12)\times8.635+(54.26-53.97)\times8.101}{54.26-51.12}=8.586$$

**Down to Z** ($S=45.72$):

$$\frac{5\times53.83+45.72}6=52.48$$

This is the largest average at Z, with value 4.416.

**Roll back:**

$$(0.5056\times8.586+0.4944\times4.416)\,e^{-0.1\times0.05}=\mathbf{6.492}\ \checkmark$$

*(An independent 20-step tree at full precision gives 6.4924.)*

---

### Question 27.15
**Problem:** Examine the early exercise policy for the eight paths of Section 27.8. What is the difference between the two approaches? Which gives the higher option price for the paths sampled?

**Solution:**

| Path | Least squares | Boundary parameterization |
|---:|---|---|
| 1, 2, 5 | Never exercised | Never exercised |
| 3 | Year 3 (0.07) | Year 3 (0.07) |
| 4 | **Year 1 (0.17)** | **Year 3 (0.18)** |
| 6 | Year 1 (0.34) | Year 1 (0.34) |
| 7 | **Year 1 (0.18)** | **Year 2 (0.26)** |
| 8 | Year 1 (0.22) | Year 1 (0.22) |
| **Value** | **0.1144** | **0.1208** |

**Difference.** At year 1 least squares exercises for paths with prices 0.76, 0.88, 0.92 and 0.93. The boundary approach exercises only at or below 0.88. It therefore waits on path 7 (price 0.92, then 0.84) and path 4 (price 0.93, held to year 3).

**Which is higher?** The boundary approach, 0.1208 against 0.1144. This is not surprising: it chooses the boundary to *maximize the average value on these very paths*, whereas least squares minimizes a regression error. The comparison does not show that boundary parameterization is better in general. With only eight paths it benefits from hindsight. A fair test applies both rules to new paths.

---

### Question 27.16
**Problem:** European put, $S_0=100$, $K=110$, $r=5\%$, $T=1$, no dividends. The average variance rate is 0.06, 0.09 or 0.12 with probabilities 0.2, 0.5 and 0.3. Volatility is uncorrelated with the stock price. Estimate the value.

**Solution:** With zero correlation, average BSM prices over the distribution of $\bar V$ (Hull–White):

| $\bar V$ | Volatility | BSM put | Probability | Product |
|---:|---:|---:|---:|---:|
| 0.06 | 24.49% | 12.460 | 0.2 | 2.492 |
| 0.09 | 30.00% | 14.655 | 0.5 | 7.328 |
| 0.12 | 34.64% | 16.506 | 0.3 | 4.952 |

$$p=\mathbf{\$14.77}$$

*Comparison.* BSM at the expected variance rate $0.093$ (volatility 30.50%) gives 14.85. Stochastic volatility lowers the price because this strike is close enough to the money for the price to be concave in $V$.

**The implied smile:**

| $K$ | 70 | 80 | 90 | 100 | 110 | 120 | 140 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Implied volatility | 30.58% | 30.40% | 30.31% | 30.29% | 30.31% | 30.37% | 30.55% |

Values below 30.50% mean that BSM at the mean variance *overprices*; values above (here at 70 and 140) mean it *underprices*. This is Hull's statement on p. 647 in miniature.

---

### Question 27.17
**Problem:** When there are two barriers, how can a tree be designed so that nodes lie on both?

**Solution:** Let the barriers be $H_1<H_2$. One node spacing cannot generally make both $\ln(H_1/S_0)$ and $\ln(H_2/S_0)$ whole multiples, so do not force $S_0$ onto the grid.

1. **Spacing from the barriers.** Choose
   $$h=\ln u=\frac{\ln H_2-\ln H_1}N,\qquad N=\text{int}\left[\frac{\ln H_2-\ln H_1}{\sigma\sqrt{3\Delta t}}+0.5\right]$$
   and place nodes at $\ln H_1+jh$, $j=0,\ldots,N$. Both barriers are then node levels.
2. **Irregular first step.** $S_0$ is generally between nodes. Branch from it to the three nodes nearest to it, with probabilities that match the mean and variance. If the central node $k$ is a distance $\delta=\ln S_0-(\ln H_1+kh)$ away, with $\mu=(r-q-\frac12\sigma^2)\Delta t+\delta$ and $w=\mu^2+\sigma^2\Delta t$:
   $$p_u=\frac w{2h^2}+\frac\mu{2h},\qquad p_m=1-\frac w{h^2},\qquad p_d=\frac w{2h^2}-\frac\mu{2h}$$
3. **Afterwards** use the ordinary trinomial tree, setting the value to zero (or the rebate) on both barrier rows.

*Illustrative:* double knock-out call, $S_0=K=50$, barriers 40 and 60, $r=5\%$, $\sigma=30\%$, $T=0.5$. With 100 steps, $\sigma\sqrt{3\Delta t}=0.03674$ and $\ln1.5/0.03674=11.04$. So $N=11$, $h=0.03686$, central node $k=6$, and first-step probabilities 0.194, 0.666, 0.140.

| Steps | 100 | 400 | 1,600 | Exact (Fourier series) |
|---|---:|---:|---:|---:|
| Value | 0.4474 | 0.4597 | 0.4625 | 0.4632 |

Convergence is smooth, which is the purpose of the design. An adaptive mesh or a finite difference grid with rows on both barriers also works.

---

### Question 27.18
**Problem:** 18-month zero-coupon bond, face \$100, convertible into five shares at any time. $S_0=20$, no dividends, $r=6\%$, $\sigma=25\%$, $\lambda=3\%$, recovery 35%, callable at \$110. Use a three-step tree. Find the bond value and the value of the conversion option net of the issuer's call.

**Solution:** $\Delta t=0.5$:

$$u=e^{0.25\sqrt{0.5}}=1.1934,\quad d=0.8380,\quad a=e^{0.03}=1.0305,\quad e^{-\lambda\Delta t}=0.9851$$

$$p_u=0.5767,\qquad p_d=0.4084,\qquad p_{\text{def}}=0.0149$$

Each node also has a default branch worth 35.

| Time | $S$ | Roll-back | Convert ($5S$) | Action | Value |
|---|---:|---:|---:|---|---:|
| 18 months | 33.99 | — | 169.95 | Convert | 169.95 |
| | 23.87 | — | 119.34 | Convert | 119.34 |
| | 16.76 | — | 83.80 | Hold | 100.00 |
| | 11.77 | — | 58.84 | Hold | 100.00 |
| 12 months | 28.48 | 142.92 | 142.41 | Called, convert | 142.41 |
| | 20.00 | 106.93 | 100.00 | Hold | 106.93 |
| | 14.04 | 96.11 | 70.22 | Hold | 96.11 |
| 6 months | 23.87 | 122.59 | 119.34 | Called, convert | 119.34 |
| | 16.76 | 98.44 | 83.80 | Hold | 98.44 |
| Today | 20.00 | 106.31 | 100.00 | Hold | **106.31** |

$$\text{Bond value}=e^{-0.03}(0.5767\times119.34+0.4084\times98.44+0.0149\times35)=\mathbf{\$106.31}$$

**Conversion option.** Without conversion the same tree gives a straight bond value of 96.11 at 12 months, 92.38 at 6 months and **88.82** today.

| | Value |
|---|---:|
| Convertible | 106.31 |
| Straight bond | 88.82 |
| **Conversion option net of the call** | **\$17.49** |
| *Memo:* convertible without the call feature | 108.29 |
| *Memo:* cost of the call to the holder | 1.98 |

*(With no conversion right the issuer would never call at 110, since the straight bond is always worth less.)* Convergence note: with 1,500 steps the convertible is worth 103.97.

---

### Question 27.19
**Problem:** New European floating lookback call on a stock index: $T=9$ months, $S_0=400$, $r=6\%$, $q=4\%$, $\sigma=20\%$. Use the approach of Section 27.5 and compare with the analytic value.

**Solution:** The question does not set the number of steps. With three, $\Delta t=0.25$, $u=e^{0.1}=1.1052$, $d=0.9048$, $a=e^{0.005}=1.0050$, $p=0.5000$, discount factor $e^{-0.015}=0.9851$.

| Time | $S$ | $S_{\min}$ | Value |
|---|---:|---:|---:|
| 9 months | 539.94 | 400.00 | 139.94 |
| | 442.07 | 400.00 | 42.07 |
| | 442.07 | 361.93 | 80.13 |
| | 361.93 | 361.93 | 0 |
| | 361.93 | 327.49 | 34.44 |
| | 296.33 | 296.33 | 0 |
| 6 months | 488.56 | 400.00 | 89.66 |
| | 400.00 | 400.00 | 20.72 |
| | 400.00 | 361.93 | 39.47 |
| | 327.49 | 327.49 | 16.97 |
| 3 months | 442.07 | 400.00 | 54.37 |
| | 361.93 | 361.93 | 27.80 |
| Today | 400.00 | 400.00 | **40.47** |

**Analytic value** (Section 26.11), with $S_0=S_{\min}=400$: $a_1=(r-q+\sigma^2/2)\sqrt T/\sigma=0.1732$, $a_2=0$, $a_3=(-r+q+\sigma^2/2)\sqrt T/\sigma=0$, $Y_1=0$:

$$c=S_0e^{-qT}\left[N(a_1)-\frac{\sigma^2}{2(r-q)}N(-a_1)\right]-S_0e^{-rT}\left[N(a_2)-\frac{\sigma^2}{2(r-q)}N(-a_3)\right]=\mathbf{53.38}$$

Here $\sigma^2/[2(r-q)]=1$, so the second bracket is $0.5-0.5=0$ and $c=400e^{-0.03}[N(0.1732)-N(-0.1732)]=53.38$.

**Comparison:**

| Steps | 3 | 10 | 50 | 200 | 1,000 | 4,000 | Analytic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Value | 40.47 | 45.25 | 49.49 | 51.38 | 52.47 | 52.92 | 53.38 |

The tree is far too low because it observes the minimum only at nodes, while the analytic formula assumes **continuous** observation. The true minimum is always lower. The error shrinks like $1/\sqrt n$: it is close to $28.8/\sqrt n$ for large $n$. Quadrupling the steps halves the error.

---

### Question 27.20
**Problem:** Value the lookback of Question 27.19 by the approach in Technical Note 13 and show that it agrees.

**Solution:** The technical note was not available here. The method below is the standard one for this problem: reduce the state to a single ratio by measuring value in units of the asset.

**Setup.** Let $Y=S_{\min}/S$. The payoff $S-S_{\min}$ is worth $1-Y$ units of the index. At a new lookback, $Y=1$. Let node $k$ mean $Y=u^{-k}$.

- *Index moves up:* the minimum is unchanged, so $k\to k+1$.
- *Index moves down:* $k\to k-1$, or stay at $k=0$ if the index is already at its minimum.

**Roll-back.** If $w$ is value per unit of index, then $S\,w_k=e^{-r\Delta t}[p\,Su\,w_{k+1}+(1-p)Sd\,w_{k-1}]$, so

$$w_k=e^{-r\Delta t}\left[p\,u\,w_{k+1}+(1-p)\,d\,w_{\max(k-1,0)}\right]$$

With $pu=0.5526$, $(1-p)d=0.4524$ and $e^{-r\Delta t}=0.9851$:

| Node $k$ | $Y$ | 9 months ($1-Y$) | 6 months | 3 months | Today |
|---:|---:|---:|---:|---:|---:|
| 0 | 1.0000 | 0 | 0.05181 | 0.07681 | **0.10119** |
| 1 | 0.9048 | 0.09516 | 0.09868 | 0.12299 | |
| 2 | 0.8187 | 0.18127 | 0.18351 | | |
| 3 | 0.7408 | 0.25918 | | | |

$$\text{Value}=400\times0.10119=\mathbf{40.47}$$

This matches Question 27.19 to all computed digits (40.47480156).

**Why they agree.** Both use the same $u,d,p$ and the same payoffs. The option value is homogeneous of degree one in $(S,S_{\min})$, so knowing the ratio is enough. For example, at 6 months $S=400$, $S_{\min}=361.93$ has $k=1$ and $0.09868\times400=39.47$ ✓.

**Why it is better.** One number per node replaces a list of minima, so the work is $O(n^2)$ with no interpolation. That is how the 4,000-step value above was obtained.

---

### Question 27.21
**Problem:** Volatilities for a 6-month currency option are as in Table 20.2, both rates are 5% and the exchange rate is 1.00. A bull spread is long a 1.05 call and short a 1.10 call. (a) Value? (b) What single volatility gives this value? (c) Does this support the claim that the right volatility for exotics can be counterintuitive? (d) Does the IVF model price the spread correctly?

**Solution:** From the 6-month row of Table 20.2, the volatilities are **13.4%** for $K/S_0=1.05$ and **14.3%** for 1.10.

**(a)**

| Option | Volatility | Value |
|---|---:|---:|
| Long call, $K=1.05$ | 13.4% | 0.018287 |
| Short call, $K=1.10$ | 14.3% | 0.009594 |
| **Spread** | | **0.008693** |

About **0.0087** per unit of foreign currency.

**(b)** Solve $c(1.05,\sigma)-c(1.10,\sigma)=0.008693$: $\sigma=\mathbf{11.42\%}$.

**(c)** **Yes.** The answer is well *below both* 13.4% and 14.3%. Intuition suggests something in between, or an average, but using 13.4% for both gives 0.0103 and 14.3% for both gives 0.0109, both too high. The upward-sloping smile raises the value of the *short* option more, which cheapens the spread. A single volatility can reproduce this only by being low. If this happens for a portfolio of two vanillas, there is no reason to trust a vanilla volatility for a genuine exotic.

*A further oddity:* a call spread is not monotonic in volatility. Its value peaks at 0.0172 near $\sigma=54\%$ and then declines, so there is a **second** solution near 249%. Solvers must be given a sensible starting point.

**(d)** **Yes.** The payoff depends on the exchange rate at only one time, so the IVF model prices it correctly (Question 27.9): it reproduces both vanilla prices and therefore 0.0087.

---

### Question 27.22
**Problem:** Repeat the analysis of Section 27.8 with a strike price of 1.13, using both approaches.

**Solution:** Payoffs at year 3: 0, 0, 0.10, 0.21, 0, 0.23, 0.12, 0.

**Least squares, year 2.** In-the-money paths 1, 3, 4, 6, 7:

$$V=-1.394+3.795S-2.276S^2$$

| Path | $S$ | $V$ | Fitted continuation | Exercise | Decision |
|---:|---:|---:|---:|---:|---|
| 1 | 1.08 | 0 | 0.0495 | 0.05 | **Exercise** (just) |
| 3 | 1.07 | 0.0942 | 0.0605 | 0.06 | Hold (just) |
| 4 | 0.97 | 0.1978 | 0.1454 | 0.16 | **Exercise** |
| 6 | 0.77 | 0.2166 | 0.1785 | 0.36 | **Exercise** |
| 7 | 0.84 | 0.1130 | 0.1876 | 0.29 | **Exercise** |

**Least squares, year 1.** In-the-money paths 1, 4, 5, 6, 7, 8 (path 5 is now included, since $1.11<1.13$):

$$V=2.055-3.317S+1.341S^2$$

| Path | $S$ | $V$ | Fitted continuation | Exercise | Decision |
|---:|---:|---:|---:|---:|---|
| 1 | 1.09 | 0.0471 | 0.0327 | 0.04 | **Exercise** |
| 4 | 0.93 | 0.1507 | 0.1301 | 0.20 | **Exercise** |
| 5 | 1.11 | 0 | 0.0253 | 0.02 | Hold |
| 6 | 0.76 | 0.3390 | 0.3088 | 0.37 | **Exercise** |
| 7 | 0.92 | 0.2731 | 0.1385 | 0.21 | **Exercise** |
| 8 | 0.88 | 0 | 0.1746 | 0.25 | **Exercise** |

$$\frac18\left[0.10e^{-0.18}+(0.04+0.20+0.37+0.21+0.25)e^{-0.06}\right]=\mathbf{0.1364}$$

**Boundary parameterization, year 2:**

| $S^*(2)$ | below 0.77 | 0.77 | **0.84** | 0.97 | 1.07 | 1.08 |
|---|---:|---:|---:|---:|---:|---:|
| Average | 0.0777 | 0.0956 | **0.1177** | 0.1130 | 0.1087 | 0.1150 |

**Year 1**, given $S^*(2)=0.84$:

| $S^*(1)$ | below 0.76 | 0.76 | 0.88 | 0.92 | 0.93 | 1.09 | **1.11** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Average | 0.1109 | 0.1148 | 0.1460 | 0.1381 | 0.1398 | 0.1448 | **0.1473** |

$$\text{Value}=0.1473e^{-0.06}=\mathbf{0.1388}$$

The optimal boundary at year 1 is $1.11\le S^*(1)<1.13$: exercise whenever the option is in the money.

**Conclusions.** Immediate exercise is worth 0.13, so both methods say **wait**, though narrowly. As in the text, the boundary approach gives the higher in-sample value. The jump of $S^*(1)$ from 0.88 to 1.11 for a small change in strike shows how unstable an eight-path estimate is.

---

### Question 27.23
**Problem:** SABR with $F_0=5$, $\beta=0.5$, $\sigma_0=0.447$, $T=1$. Show how the smile varies with $\rho$ for (a) $v=0.6$ and (b) $v=1.2$.

**Solution:** Apply the formula of Section 3.5. *Sample, $K=4$, $\rho=0.4$, $v=0.6$:* $x=20^{0.25}=2.1147$, $y=0.5\ln1.25=0.1116$, $A=0.2113$, $\phi=0.6334$, $\chi$ and $B$ follow, and $\sigma_{\text{imp}}=20.39\%$.

**(a) $v=0.6$: Black implied volatility (%)**

| $\rho$ | $K=4.0$ | 4.5 | 5.0 | 5.5 | 6.0 | Shape |
|---:|---:|---:|---:|---:|---:|---|
| 0.4 | 20.39 | 20.12 | 20.57 | 21.45 | 22.48 | Mostly upward |
| 0.2 | 21.85 | 20.85 | 20.62 | 20.97 | 21.65 | Near-symmetric U |
| 0 | 23.09 | 21.47 | 20.60 | 20.39 | 20.66 | Downward, flattening |
| −0.2 | 24.12 | 21.98 | 20.50 | 19.72 | 19.52 | Downward |
| −0.4 | 24.96 | 22.37 | 20.33 | 18.94 | 18.21 | Steeply downward |

**(b) $v=1.2$: Black implied volatility (%)**

| $\rho$ | $K=4.0$ | 4.5 | 5.0 | 5.5 | 6.0 | Shape |
|---:|---:|---:|---:|---:|---:|---|
| 0.4 | 23.34 | 21.23 | 22.06 | 24.73 | 27.72 | Pronounced U, tilted up |
| 0.2 | 26.16 | 22.99 | 22.37 | 24.07 | 26.61 | Pronounced symmetric U |
| 0 | 28.34 | 24.32 | 22.40 | 23.02 | 24.99 | U, tilted down |
| −0.2 | 29.91 | 25.20 | 22.13 | 21.57 | 22.87 | Tilted down |
| −0.4 | 30.86 | 25.63 | 21.58 | 19.75 | 20.25 | Steeply down, then up |

**Reading the tables**

1. $\rho$ sets the **tilt**. Raising it lowers the left side and raises the right.
2. $v$ sets the **curvature**. Doubling it makes every smile more accentuated, as Hull states on p. 648.
3. $\rho=0$ is **not** symmetric. The $\beta=0.5$ backbone contributes its own downward skew, so a slightly positive $\rho$ is needed to cancel it.
4. The ATM volatility is not exactly 20%. The correction factor $B$ exceeds 1 and grows with $v^2T$.

---

### Question 27.24
**Problem:** 3-year convertible, face \$100, \$5 annual coupon. Convertible into 3.6 shares at the end of year 1 or 3.5 shares at the end of year 2, in each case immediately after the coupon. $S_0=25$, $\sigma=25\%$, no dividends, $r=5\%$, ABC bond yield 7%, recovery 30%. (a) Bond value with a three-step tree. (b) Value of the conversion option. (c) Effect of a call at \$115 immediately before the coupons at the end of years 1 and 2. (d) Effect of \$1 dividends at 6, 18 and 30 months.

**Solution:** From equation (24.2) the hazard rate is

$$\lambda=\frac{0.07-0.05}{1-0.30}=2.857\%$$

With $\Delta t=1$: $u=e^{0.25}=1.2840$, $d=0.7788$, $a=e^{0.05}=1.0513$, $p_u=0.5827$, $p_d=0.3891$, $p_{\text{def}}=0.0282$. Default pays 30.

**(a)** Values below include the coupon due at that date.

| Year | $S$ | Hold (ex-coupon) | Convert | Decision | Value with coupon |
|---|---:|---:|---:|---|---:|
| 3 | all | 100.00 | — | — | 105.00 |
| 2 | 41.22 | 97.87 | $3.5S=144.26$ | **Convert** | 149.26 |
| | 25.00 | 97.87 | 87.50 | Hold | 102.87 |
| | 15.16 | 97.87 | 53.07 | Hold | 102.87 |
| 1 | 32.10 | 121.62 | $3.6S=115.56$ | Hold | 126.62 |
| | 19.47 | 95.90 | 70.09 | Hold | 100.90 |
| 0 | 25.00 | **108.33** | — | — | **108.33** |

Year 2 hold value: $e^{-0.05}[(0.5827+0.3891)\times105+0.0282\times30]=97.87$.

$$\text{Bond value}=e^{-0.05}(0.5827\times126.62+0.3891\times100.90+0.0282\times30)=\mathbf{\$108.33}$$

**(b)** The same tree without conversion gives 102.87 at year 2, 100.90 at year 1 and **94.08** today. The conversion option is worth $108.33-94.08=\mathbf{\$14.25}$.

*(Discounting the promised payments at 7% gives $5e^{-0.07}+5e^{-0.14}+105e^{-0.21}=94.12$. The 0.04 difference reflects the approximation in equation (24.2). The tree value is the consistent benchmark.)*

**(c)** *Assumption:* a called holder may take \$115 or convert, and in either case does not receive the coupon. The issuer chooses the cheaper outcome.

| Year | $S$ | Not called | Called: max(115, shares) | Issuer | Value |
|---|---:|---:|---:|---|---:|
| 2 | 41.22 | 149.26 | 144.26 | Calls, holder converts | 144.26 |
| 2 | 25.00, 15.16 | 102.87 | 115.00 | Does not call | 102.87 |
| 1 | 32.10 | 123.84 | 115.56 | Calls, holder converts | **115.56** |
| 1 | 19.47 | 100.90 | 115.00 | Does not call | 100.90 |
| 0 | 25.00 | | | | **102.21** |

*(123.84 is the year-1 hold value 118.84 plus the coupon.)* The call lowers the bond's value by $108.33-102.21=\mathbf{\$6.13}$, and the conversion option net of the call falls to \$8.13.

The wording leaves room for other readings. The result is not very sensitive between the first two:

| Rights of a called holder | Bond value | Reduction |
|---|---:|---:|
| \$115 or shares, no coupon (used above) | 102.21 | 6.13 |
| \$115 only | 101.90 | 6.44 |
| \$115, or shares *plus* the coupon | 104.98 | 3.36 |

**(d)** With known dividends, use the approach of Section 21.3:

1. Subtract the present value of future dividends from the stock price: $S_0^*=S_0-PV(D)$.
2. Build the tree for $S^*$ (with the default branch).
3. At each node add back the present value of the dividends still to come, and use the resulting $S$ in the conversion test.

Dividends are paid only if the company survives, so the consistent discount rate is $r+\lambda=7.857\%$:

$$PV(D)=e^{-0.0786(0.5)}+e^{-0.0786(1.5)}+e^{-0.0786(2.5)}=2.67,\qquad S_0^*=22.33$$

*(Discounting at the risk-free rate instead gives 2.79 and 22.21.)* At the end of year 1, dividends worth 1.85 remain; at the end of year 2, 0.96 remains.

**Effect.** Bondholders do not receive dividends before converting, so the conversion option and the bond are worth **less**. Dividends also make early conversion more attractive.

---

### Question 27.25
**Problem:** Show that, with no recovery on default, a convertible bond can be valued by assuming that (a) the expected return and the discount rate are both $r+\lambda$ and (b) there is no chance of default.

**Solution:** Take one step of the tree with no recovery, where $V_u$ and $V_d$ are the values after up and down moves:

$$V=e^{-r\Delta t}\left(p_uV_u+p_dV_d+p_{\text{def}}\times0\right)$$

Factor $e^{-\lambda\Delta t}$ out of the probabilities (with $q=0$):

$$p_u=\frac{e^{r\Delta t}-de^{-\lambda\Delta t}}{u-d}=e^{-\lambda\Delta t}\,\underbrace{\frac{e^{(r+\lambda)\Delta t}-d}{u-d}}_{p},\qquad p_d=\frac{ue^{-\lambda\Delta t}-e^{r\Delta t}}{u-d}=e^{-\lambda\Delta t}\,\underbrace{\frac{u-e^{(r+\lambda)\Delta t}}{u-d}}_{1-p}$$

Therefore

$$\boxed{V=e^{-(r+\lambda)\Delta t}\left[p\,V_u+(1-p)V_d\right],\qquad p=\frac{e^{(r+\lambda)\Delta t}-d}{u-d}}$$

This is an ordinary binomial step in a world with **no default**, where the stock's expected return and the discount rate are both $r+\lambda$. The conversion and call tests at each node involve only $S$ and $V$, so they are unchanged. Applying the argument at every node proves the result. With a dividend yield, the expected return is $r+\lambda-q$. ∎

*Check* (Example 27.1 with zero recovery): the default tree gives 107.2492 with three steps and 106.1681 with 300. An ordinary binomial tree at 6% gives the same two numbers. ✓

**Connection.** Question 27.5 is the same result for a call option: a jump to zero with no payoff is equivalent to adding $\lambda$ to the interest rate.

---

## 12. Python Toolkit

Self-contained; needs only `numpy` and `scipy` and runs in a few seconds. The assertions reproduce the chapter's main results and most numerical questions.

```python
import numpy as np
from math import log, sqrt, exp, factorial
from scipy.stats import norm, ncx2, gamma as gamma_dist
from scipy.optimize import brentq

N = norm.cdf

# ---------- 27.1 Alternatives to Black-Scholes-Merton ----------
def bsm(S, K, T, r, q, sig, cp=1):
    """European option value; cp = +1 for a call, -1 for a put."""
    d1 = (log(S/K) + (r - q + sig**2/2)*T)/(sig*sqrt(T))
    d2 = d1 - sig*sqrt(T)
    return cp*(S*exp(-q*T)*N(cp*d1) - K*exp(-r*T)*N(cp*d2))

def implied_vol(price, S, K, T, r, q, cp=1):
    return brentq(lambda s: bsm(S, K, T, r, q, s, cp) - price, 1e-4, 5, xtol=1e-12)

def cev(S, K, T, r, q, sig, beta, cp=1):
    """CEV value; Hull's chi2(z, k, v) is ncx2.cdf(z, k, v)."""
    m = r - q
    v = (sig**2*T if abs(m) < 1e-12 else
         sig**2/(2*m*(beta - 1))*(exp(2*m*(beta - 1)*T) - 1))
    a = (K*exp(-m*T))**(2*(1 - beta))/((1 - beta)**2*v)
    b = 1/(1 - beta)
    c = S**(2*(1 - beta))/((1 - beta)**2*v)
    if beta < 1:
        p1, p2 = 1 - ncx2.cdf(a, b + 2, c), ncx2.cdf(c, b, a)
    else:
        p1, p2 = 1 - ncx2.cdf(c, -b, a), ncx2.cdf(a, 2 - b, c)
    call = S*exp(-q*T)*p1 - K*exp(-r*T)*p2
    return call if cp == 1 else call - S*exp(-q*T) + K*exp(-r*T)

def merton_jump(S, K, T, r, q, sig, lam, k, s, cp=1, nmax=60):
    """k = mean percentage jump, s = standard deviation of ln(1 + jump)."""
    lp, g, total = lam*(1 + k), log(1 + k), 0.0
    for n in range(nmax):
        rn = r - lam*k + n*g/T
        w = exp(-lp*T)*(lp*T)**n/factorial(n)
        total += w*bsm(S, K, T, rn, q, sqrt(sig**2 + n*s**2/T), cp)
    return total

def variance_gamma(S, K, T, r, q, sig, nu, theta, cp=1):
    """Integrate the conditional BSM value over the gamma clock g."""
    w = T/nu*log(1 - theta*nu - sig**2*nu/2)
    G = gamma_dist(T/nu, scale=nu)
    def f(y):                                   # p = y^2(3-2y) smooths the ends
        g = max(G.ppf(y*y*(3 - 2*y)), 1e-300)
        F = S*exp((r - q)*T + w + theta*g + sig**2*g/2)     # conditional forward
        sd = sig*sqrt(g)
        d1 = log(F/K)/sd + sd/2
        return 6*y*(1 - y)*cp*(F*N(cp*d1) - K*N(cp*(d1 - sd)))
    x, wt = np.polynomial.legendre.leggauss(200)
    return exp(-r*T)*0.5*sum(wi*f((xi + 1)/2) for xi, wi in zip(x, wt))

# ---------- 27.2 Stochastic volatility ----------
def sabr_vol(F, K, T, s0, beta, rho, nu):
    """Hagan et al. (2002) implied volatility in Hull's notation."""
    x = (F*K)**((1 - beta)/2)
    y = (1 - beta)*log(F/K)
    A = s0/(x*(1 + y**2/24 + y**4/1920))
    B = 1 + ((1 - beta)**2*s0**2/(24*x**2) + rho*beta*nu*s0/(4*x)
             + (2 - 3*rho**2)/24*nu**2)*T
    phi = nu*x/s0*log(F/K)
    if abs(phi) < 1e-8:
        return A*B
    chi = log((sqrt(1 - 2*rho*phi + phi**2) + phi - rho)/(1 - rho))
    return A*B*phi/chi

def heston_cf(u, T, v0, kappa, theta, xi, rho, trap=True):
    """E[exp(iu ln(S_T/F))]; trap=True is the stable (Little Trap) form."""
    u = np.asarray(u, complex)
    b = kappa - rho*xi*1j*u
    d = np.sqrt(b*b + xi**2*(1j*u + u*u))
    if trap:
        g = (b - d)/(b + d); e = np.exp(-d*T)
        C = kappa*theta/xi**2*((b - d)*T - 2*np.log((1 - g*e)/(1 - g)))
        D = (b - d)/xi**2*(1 - e)/(1 - g*e)
    else:
        g = (b + d)/(b - d); e = np.exp(d*T)
        C = kappa*theta/xi**2*((b + d)*T - 2*np.log((1 - g*e)/(1 - g)))
        D = (b + d)/xi**2*(1 - e)/(1 - g*e)
    return np.exp(C + D*v0)

def vg_cf(u, T, sig, nu, theta):
    u = np.asarray(u, complex)
    w = log(1 - theta*nu - sig**2*nu/2)/nu
    return np.exp(1j*u*w*T)*(1 - 1j*u*theta*nu + sig**2*nu*u*u/2)**(-T/nu)

def lewis_call(S, K, T, r, q, cf, umax=200.0, n=20001):
    """Call by the single-integral Lewis (2001) formula; cf as in heston_cf."""
    u = np.linspace(0, umax, n)
    k = log(S/K) + (r - q)*T
    f = np.real(np.exp(1j*u*k)*cf(u - 0.5j))/(u*u + 0.25)
    h = u[1] - u[0]
    integral = h/3*(f[0] + f[-1] + 4*f[1:-1:2].sum() + 2*f[2:-1:2].sum())
    return S*exp(-q*T) - sqrt(S*K)*exp(-(r + q)*T/2)/np.pi*integral

def carr_madan(S, T, r, q, cf, alpha=1.5, n=4096, eta=0.25):
    """Carr-Madan (1999) FFT; returns strikes and call values."""
    lam = 2*np.pi/(n*eta)
    v = eta*np.arange(n)
    kmin = log(S) - n*lam/2
    F = S*exp((r - q)*T)
    u = v - (alpha + 1)*1j
    phi = np.exp(1j*u*log(F))*cf(u)                  # cf of ln S_T
    psi = exp(-r*T)*phi/(alpha**2 + alpha - v**2 + 1j*(2*alpha + 1)*v)
    w = (3 + (-1.0)**(np.arange(n) + 1))/3; w[0] = 1/3
    y = np.fft.fft(np.exp(-1j*v*kmin)*psi*eta*w)
    k = kmin + lam*np.arange(n)
    return np.exp(k), np.exp(-alpha*k)/np.pi*y.real

# ---------- 27.4 Convertible bonds ----------
def convertible(S, T, n, r, q, sig, lam, face, recovery, ratio, call=None,
                coupon=None):
    """Tree with a default branch.  ratio(i), call(i), coupon(i): step -> number
    (ratio 0 = no conversion; call None = not callable).  Conversion is just
    after the coupon; a call is just before it.  Returns value, node values."""
    call = call or (lambda i: None); coupon = coupon or (lambda i: 0.0)
    dt = T/n; u = exp(sig*sqrt(dt)); d = 1/u; a = exp((r - q)*dt)
    s = exp(-lam*dt); pu = (a - d*s)/(u - d); pd = (u*s - a)/(u - d)
    def node(i, j, hold):
        conv = ratio(i)*S*u**j*d**(i - j)
        value = max(hold, conv) + coupon(i)          # cum-coupon value
        if call(i) is not None:                      # issuer minimizes
            value = min(value, max(call(i), conv))   # called: cash or shares
        return value
    V = [node(n, j, face) for j in range(n + 1)]
    tree = [V]
    for i in range(n - 1, -1, -1):
        V = [node(i, j, exp(-r*dt)*(pu*V[j + 1] + pd*V[j] + (1 - s)*recovery))
             for j in range(i + 1)]
        tree.append(V)
    return V[0], tree[::-1], (u, d, pu, pd, 1 - s)

# ---------- 27.5 Path-dependent derivatives ----------
def path_tree(S, T, n, r, q, sig, update, payoff, american=False, m=None, F0=None):
    """Hull-White tree.  update(F, S_new, i) gives the path function at step i;
    m=None keeps every attainable value, otherwise m equally spaced ones."""
    dt = T/n; u = exp(sig*sqrt(dt)); d = 1/u
    p = (exp((r - q)*dt) - d)/(u - d); disc = exp(-r*dt)
    s = lambda i, j: S*u**(2*j - i)
    grid = [[np.array([S if F0 is None else F0], float)]]
    for i in range(1, n + 1):
        row = []
        for j in range(i + 1):
            prev = [grid[i-1][k] for k in (j - 1, j) if 0 <= k <= i - 1]
            f = np.unique(np.round(np.concatenate(
                [update(x, s(i, j), i) for x in prev]), 12))
            if m and len(f) > m:
                f = np.linspace(f[0], f[-1], m)
            row.append(f)
        grid.append(row)
    V = [payoff(grid[n][j], s(n, j)) for j in range(n + 1)]
    values = [V]
    for i in range(n - 1, -1, -1):
        new = []
        for j in range(i + 1):
            f = grid[i][j]
            up = np.interp(update(f, s(i+1, j+1), i+1), grid[i+1][j+1], V[j+1])
            dn = np.interp(update(f, s(i+1, j), i+1), grid[i+1][j], V[j])
            v = disc*(p*up + (1 - p)*dn)
            new.append(np.maximum(v, payoff(f, s(i, j))) if american else v)
        V = new; values.append(V)
    return float(V[0][0]), grid, values[::-1], (u, d, p)

def average(F, S_new, i):            # arithmetic mean of i+1 observations
    return (F*i + S_new)/(i + 1)

def geometric(F, S_new, i):
    return np.exp((np.log(F)*i + log(S_new))/(i + 1))

def running_min(F, S_new, i):
    return np.minimum(F, S_new)

def lookback_ratio_tree(T, n, r, q, sig, american=False):
    """Technical Note 13 idea: Y = S/S_min, prices in units of the asset."""
    dt = T/n; u = exp(sig*sqrt(dt)); d = 1/u
    p = (exp((r - q)*dt) - d)/(u - d)
    pu, pd, disc = p*u, (1 - p)*d, exp(-r*dt)
    V = np.array([1 - u**-k for k in range(n + 1)])
    for i in range(n - 1, -1, -1):
        W = np.array([disc*(pu*V[k + 1] + pd*V[max(k - 1, 0)]) for k in range(i + 1)])
        V = np.maximum(W, [1 - u**-k for k in range(i + 1)]) if american else W
    return V[0]

# ---------- 27.6 Barrier options ----------
def trinomial_barrier(S, K, H, T, n, r, q, sig, dlnS, cp=1, effective=None):
    """Up-and-out option on a trinomial tree with log spacing dlnS.  The option is
    knocked out at nodes at or above `effective` (default: the true barrier H)."""
    dt = T/n; m = r - q - sig**2/2
    A, B = m*dt/(2*dlnS), sig**2*dt/(2*dlnS**2)
    pu, pm, pd = A + B, 1 - 2*B, -A + B
    x = S*np.exp(dlnS*np.arange(-n, n + 1))
    alive = x < (effective or H)*(1 - 1e-10)
    V = np.maximum(cp*(x - K), 0)*alive
    for i in range(n):
        V = exp(-r*dt)*(pu*V[2:] + pm*V[1:-1] + pd*V[:-2])
        V = V*alive[i + 1:-(i + 1)]
    return V[0], (pu, pm, pd)

def spacing_on_barrier(S, H, T, n, sig):
    base = sig*sqrt(3*T/n)
    k = int(log(H/S)/base + 0.5)
    return log(H/S)/k, k

# ---------- 27.7 Two correlated assets ----------
def two_asset(S1, S2, T, n, r, q1, q2, s1, s2, rho, payoff, method, american=False):
    """method = 'transform', 'rubinstein' or 'probability'."""
    dt = T/n; m1, m2 = r - q1 - s1**2/2, r - q2 - s2**2/2; h = sqrt(dt)
    disc = exp(-r*dt)
    def nodes(i):
        a = 2*np.arange(i + 1)[:, None] - i          # net up moves, tree 1
        b = 2*np.arange(i + 1)[None, :] - i          # net up moves, tree 2
        t = i*dt
        if method == 'transform':
            y1 = s2*log(S1) + s1*log(S2) + (s2*m1 + s1*m2)*t + s1*s2*sqrt(2*(1+rho))*h*a
            y2 = s2*log(S1) - s1*log(S2) + (s2*m1 - s1*m2)*t + s1*s2*sqrt(2*(1-rho))*h*b
            return np.exp((y1 + y2)/(2*s2)), np.exp((y1 - y2)/(2*s1))
        x1 = S1*np.exp(m1*t + s1*h*a)
        if method == 'rubinstein':
            return (x1 + 0*b, S2*np.exp(m2*t + s2*h*(rho*a + sqrt(1 - rho**2)*b)))
        return x1 + 0*b, S2*np.exp(m2*t + s2*h*b) + 0*a
    e = rho if method == 'probability' else 0.0
    same, diff = 0.25*(1 + e), 0.25*(1 - e)
    V = payoff(*nodes(n))
    for i in range(n - 1, -1, -1):
        V = disc*(same*(V[1:, 1:] + V[:-1, :-1]) + diff*(V[1:, :-1] + V[:-1, 1:]))
        if american:
            V = np.maximum(V, payoff(*nodes(i)))
    return float(V[0, 0])

# ---------- 27.8 Monte Carlo and American options ----------
PATHS = np.array([[1.00, 1.09, 1.08, 1.34], [1.00, 1.16, 1.26, 1.54],
                  [1.00, 1.22, 1.07, 1.03], [1.00, 0.93, 0.97, 0.92],
                  [1.00, 1.11, 1.56, 1.52], [1.00, 0.76, 0.77, 0.90],
                  [1.00, 0.92, 0.84, 1.01], [1.00, 0.88, 1.22, 1.34]])

def lsmc_put(paths, K, r, dt, degree=2, verbose=False):
    """Longstaff-Schwartz; returns the value and the exercise step per path."""
    n = paths.shape[1] - 1; disc = exp(-r*dt)
    cash = np.maximum(K - paths[:, n], 0); when = np.where(cash > 0, n, -1)
    for i in range(n - 1, 0, -1):
        cash = cash*disc
        S = paths[:, i]; itm = K - S > 1e-12
        coef = np.polyfit(S[itm], cash[itm], degree)
        cont = np.polyval(coef, S)
        ex = itm & (K - S > cont)
        if verbose:
            print('t', i, 'coef(a,b,c)', coef[::-1].round(4), 'paths', np.where(itm)[0]+1,
                  'cont', cont[itm].round(4), 'ex', (K-S)[itm].round(2), 'V', cash[itm].round(4))
        cash = np.where(ex, K - S, cash); when = np.where(ex, i, when)
    return disc*cash.mean(), when

def boundary_put(paths, K, r, dt, verbose=False):
    """Exercise boundary parameterization with a critical price per date."""
    n = paths.shape[1] - 1; disc = exp(-r*dt)
    cash = np.maximum(K - paths[:, n], 0); when = np.where(cash > 0, n, -1)
    crit = {n: K}
    for i in range(n - 1, 0, -1):
        cash = cash*disc; S = paths[:, i]
        best = (cash.mean(), None)
        if verbose: print('t', i, 'none', round(cash.mean(), 4))
        for x in np.unique(S[S < K]):
            v = np.where(S <= x, K - S, cash).mean()
            if verbose: print('   S*', x, round(v, 4))
            if v > best[0] + 1e-12:
                best = (v, x)
        crit[i] = best[1]
        if best[1] is not None:
            ex = S <= best[1]
            cash = np.where(ex, K - S, cash); when = np.where(ex, i, when)
    return disc*cash.mean(), when, crit

if __name__ == "__main__":
    ok = lambda x, y, tol=1e-6: abs(x - y) <= tol
    # 27.1 models: parity, limits, two methods for variance-gamma
    for beta in (0.5, 1.5):
        s = 0.25*100**(1 - beta)
        assert ok(cev(100, 95, 1, .05, .02, s, beta, 1) - cev(100, 95, 1, .05, .02, s, beta, -1),
                  100*exp(-.02) - 95*exp(-.05))
    c, p = (merton_jump(30, 30, 1, .05, 0, .25, .3, .5, .5, cp) for cp in (1, -1))
    assert ok(c, 5.4704, 5e-5) and ok(p, 4.0073, 5e-5) and ok(c - p, 30 - 30*exp(-.05))
    cf = lambda u: vg_cf(u, .5, .2, .5, .1)
    vg = variance_gamma(100, 100, .5, 0, 0, .2, .5, .1)
    assert ok(vg, 5.6294, 5e-5) and ok(vg, lewis_call(100, 100, .5, 0, 0, cf, 2000, 200001), 1e-4)
    # 27.2 Heston: Lewis = FFT; SABR
    h = lambda u: heston_cf(u, 1, .04, 1.5, .04, .6, -.7)
    x, y = carr_madan(100, 1, .03, .01, h, n=2**14, eta=.1)
    j = np.argmin(abs(x - 100))
    assert ok(y[j], lewis_call(100, x[j], 1, .03, .01, h), 1e-6)
    assert ok(sabr_vol(5, 5, 1, .447, .5, 0, .6), .2060, 5e-5)
    # 27.4 convertibles: Example 27.1, Questions 27.18, 27.24, 27.25
    v = convertible(50, .75, 3, .05, 0, .3, .01, 100, 40, lambda i: 2, lambda i: 113)[0]
    assert ok(v, 107.44, .005)
    v = convertible(20, 1.5, 3, .06, 0, .25, .03, 100, 35, lambda i: 5, lambda i: 110)[0]
    b = convertible(20, 1.5, 3, .06, 0, .25, .03, 100, 35, lambda i: 0)[0]
    assert ok(v, 106.31, .005) and ok(b, 88.82, .005)
    args = (25, 3, 3, .05, 0, .25, .02/.7, 100, 30)
    ratio = lambda i: {1: 3.6, 2: 3.5}.get(i, 0)
    cpn = lambda i: 5 if i else 0
    assert ok(convertible(*args, ratio, None, cpn)[0], 108.33, .005)
    assert ok(convertible(*args, lambda i: 0, None, cpn)[0], 94.08, .005)
    assert ok(convertible(*args, ratio, lambda i: 115 if i in (1, 2) else None, cpn)[0], 102.21, .005)
    # 27.5 path dependence: Figure 27.3, Questions 27.10, 27.12, 27.19, 27.20
    pay = lambda F, S: np.maximum(F - 50, 0)
    v, g, V, _ = path_tree(50, 1, 20, .1, 0, .4, average, pay, m=4)
    assert ok(v, 7.17, .005) and np.allclose(V[4][2], [5.642, 5.923, 6.206, 6.492], atol=6e-4)
    assert ok(path_tree(50, 1, 20, .1, 0, .4, average, pay, True, m=4)[0], 7.77, .005)
    look = lambda F, S: S - F
    assert ok(path_tree(1.6, 1.5, 3, .05, .08, .15, running_min, look, True)[0], .1308, 5e-5)
    put = lambda F, S: np.maximum(40 - F, 0)
    assert ok(path_tree(40, .25, 3, .1, 0, .35, geometric, put, True)[0], 1.4001, 5e-5)
    v = path_tree(400, .75, 3, .06, .04, .2, running_min, look)[0]
    assert ok(v, 40.47, .006) and ok(v, 400*lookback_ratio_tree(.75, 3, .06, .04, .2))
    # 27.6 barrier: nodes on the barrier; exact value 0.5040
    dl, k = spacing_on_barrier(50, 60, .5, 800, .3)
    assert ok(trinomial_barrier(50, 50, 60, .5, 800, .05, 0, .3, dl)[0], .5015, 5e-5)
    # 27.7 two assets: exchange option against Margrabe
    exch = lambda a, b: np.maximum(a - b, 0)
    exact = bsm(100, 95, 1, .02, .03, sqrt(.09 + .04 - .06))
    for meth in ('transform', 'rubinstein', 'probability'):
        assert ok(two_asset(100, 95, 1, 100, .05, .03, .02, .3, .2, .5, exch, meth), exact, .01)
    # 27.8 American Monte Carlo: text example and Question 27.22
    assert ok(lsmc_put(PATHS, 1.10, .06, 1)[0], .1144, 5e-5)
    assert ok(boundary_put(PATHS, 1.10, .06, 1)[0], .1208, 6e-5)
    assert ok(lsmc_put(PATHS, 1.13, .06, 1)[0], .1364, 5e-5)
    assert ok(boundary_put(PATHS, 1.13, .06, 1)[0], .1388, 5e-5)
    print("all checks passed")
```

---

## 13. Formula Sheet, Pitfalls & Mastery Checklist

### 13.1 Formula Sheet

| Result | Formula |
|---|---|
| CEV process | $dS=(r-q)S\,dt+\sigma S^\beta dz$ |
| Merton jump–diffusion | $\sum_n\frac{e^{-\lambda'T}(\lambda'T)^n}{n!}f_n$, with $\lambda'=\lambda(1+k)$, $\sigma_n^2=\sigma^2+\frac{ns^2}T$, $r_n=r-\lambda k+\frac{n\ln(1+k)}T$ |
| Variance-gamma | $\ln S_T\mid g\sim\phi[\ln S_0+(r-q)T+\omega+\theta g,\ \sigma^2g]$, $\omega=\frac Tv\ln(1-\theta v-\frac{\sigma^2v}2)$ |
| Uncorrelated stochastic volatility | $c=\hat E[c_{\text{BSM}}(\bar V)]$ |
| Feller condition | $2\kappa\theta\ge\xi^2$ |
| SABR | $\sigma_{\text{imp}}=AB\phi/\chi$; ATM $\sigma_0B/F_0^{1-\beta}$ |
| Local volatility (27.4) | $\sigma^2=\dfrac{2[c_T+qc+(r-q)Kc_K]}{K^2c_{KK}}$ |
| Gyöngy projection | $\sigma_{\text{loc}}^2(K,T)=\hat E[v_T\mid S_T=K]$ |
| LSV leverage | $L^2=\sigma_{\text{Dup}}^2/\hat E[v_t\mid S_t]$ |
| Rough ATM skew | $\psi(T)\propto T^{H-1/2}$ |
| Convertible tree | $p_u=\frac{a-de^{-\lambda\Delta t}}{u-d}$, $p_d=\frac{ue^{-\lambda\Delta t}-a}{u-d}$, $p_{\text{def}}=1-e^{-\lambda\Delta t}$ |
| Convertible node | $\min[\max(\text{hold},\text{convert}),\max(\text{call},\text{convert})]$ |
| Barrier-aligned spacing | $\ln u=\frac{\ln(H/S_0)}N$, $N=\text{int}\left[\frac{\ln(H/S_0)}{\sigma\sqrt{3\Delta t}}+0.5\right]$ |
| Correlated probabilities | $0.25(1+\rho)$ same direction, $0.25(1-\rho)$ opposite |
| American duality | $\sup_\tau\hat E[h_\tau]=\inf_M\hat E[\max_t(h_t-M_t)]$ |

### 13.2 Common Mistakes

1. **Averaging volatilities** instead of variances for time-varying volatility.
2. **Forgetting $-\lambda k$** in the drift of a jump model, so the simulated asset does not earn $r$.
3. **Using $\lambda$ instead of $\lambda'$** in Merton's weights.
4. **Comparing CEV $\sigma$ values across $\beta$** without the scaling $\sigma=\sigma_{\text{BSM}}S_0^{1-\beta}$.
5. **Believing that a perfect vanilla fit validates a model** for barriers or cliquets.
6. **Using Heston's original characteristic function** at long maturities (the Little Trap).
7. **Applying a dividend-style drift to a defaultable stock.** Conditional on survival it grows at $r-q+\lambda$.
8. **Testing the issuer's call before the holder's right to convert.** The holder converts *after* the call.
9. **Increasing time steps but not averages** in a path-dependent tree.
10. **Expecting more steps to improve a barrier price.** The error is a sawtooth unless nodes lie on the barrier.
11. **Carrying fitted values forward** in least-squares Monte Carlo.
12. **Calling an in-sample LSMC value a lower bound.** It is one only on fresh paths.

### 13.3 Mastery Checklist

Before moving to **Chapter 28 (Martingales and Measures)**, make sure you can do each of these without notes:

1. **Smile shapes:** for each model in Section 1.2, state which parameter controls slope, which controls curvature, and how the smile changes with maturity.
2. **Merton:** derive $\lambda'$ and $r_n$ by conditioning on the number of jumps, and prove put–call parity.
3. **Variance-gamma:** explain economic time, derive $\omega$, and write the four-line simulation.
4. **Stochastic volatility:** prove $c=\hat E[c_{\text{BSM}}(\bar V)]$ and explain with $d_1d_2-1$ who is overpriced.
5. **Rough volatility:** explain why classical models have a bounded short-dated skew and where $T^{H-1/2}$ comes from.
6. **IVF:** derive (27.4), and say exactly which payoffs it must price correctly and which it may not.
7. **Convertibles:** rebuild Figure 27.2 by hand, including the forced conversions at B and D.
8. **Path dependence:** state the two conditions, reproduce 6.206 and 6.492, and explain why a sliding window fails.
9. **Barriers:** explain the sawtooth and design a tree for one barrier and for two.
10. **Correlated assets:** show that all three methods give correlation $\rho$.
11. **American Monte Carlo:** reproduce 0.1144 and 0.1208 on the eight paths and explain why they differ.
12. **Duality:** prove both bounds and explain the martingale as a fair fee for foresight.

**One-sentence synthesis:** *Vanilla prices pin down each marginal distribution but not the dynamics between dates, so pricing an exotic means choosing a model for the dynamics and then a numerical method whose grid, state variables or regression respects the contract's own features.*
