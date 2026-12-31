# Chapter 28: Martingales and Measures — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 28 (pp. 670–687)

> **Chapter Thesis:** There is not one risk-neutral world but many. Each strictly positive traded price $g$ (a **numeraire**) defines a world in which the market price of risk equals the volatility of $g$, and in that world **every** relative price $f/g$ is a martingale: $f_0 = g_0\,E_g[f_T/g_T]$. All these worlds give the same price today. The skill is to choose the numeraire that makes the expectation easy, and that is what justifies Black's model with stochastic interest rates, Margrabe's formula, and the standard market models for caps and swaptions.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 28.1 — The Market Price of Risk](#2-section-281--the-market-price-of-risk)
3. [Section 28.2 — Several State Variables](#3-section-282--several-state-variables)
4. [Section 28.3 — Martingales](#4-section-283--martingales)
5. [Section 28.4 — Alternative Choices for the Numeraire](#5-section-284--alternative-choices-for-the-numeraire)
6. [Section 28.5 — Extension to Several Factors](#6-section-285--extension-to-several-factors)
7. [Section 28.6 — Black's Model Revisited](#7-section-286--blacks-model-revisited)
8. [Section 28.7 — Option to Exchange One Asset for Another](#8-section-287--option-to-exchange-one-asset-for-another)
9. [Section 28.8 — Change of Numeraire](#9-section-288--change-of-numeraire)
10. [Advanced Extensions](#10-advanced-extensions)
11. [Complete Worked Solutions to All Practice Questions (28.1–28.16)](#11-complete-worked-solutions-to-all-practice-questions-2812816)
12. [Python Toolkit](#12-python-toolkit)
13. [Formula Sheet, Pitfalls & Mastery Checklist](#13-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 The Question the Chapter Answers

Risk-neutral valuation says: assume the underlying earns the risk-free rate, then discount the expected payoff at the risk-free rate. With constant rates this is unambiguous. With stochastic rates Hull asks what it even means. Does the underlying earn (a) the one-day rate each day, (b) the 1-year rate each year, or (c) the 5-year rate over five years? And may a year-5 payoff be discounted at today's 5-year rate?

The chapter's answer is that **each reading is a legitimate world, provided the discounting matches it**:

| Reading | Numeraire | Valuation rule |
|---|---|---|
| (a) earn the instantaneous rate every instant | Money market account | $f_0=\hat E\big[e^{-\int_0^T r\,dt}f_T\big]$ |
| (b) earn the 1-year rate each year | A rolled-over sequence of 1-year zero-coupon bonds | Discount each path at its realized 1-year rates |
| (c) earn today's $T$-year rate over $[0,T]$ | Zero-coupon bond $P(t,T)$ | $f_0=P(0,T)\,E_T[f_T]$ |

So yes, you *can* discount a year-5 payoff at today's 5-year rate, but only if the expectation is taken in world (c).

### 1.2 Notation

| Symbol | Meaning |
|---|---|
| $\theta$ | The underlying **variable** (Hull's notation). It need not be a traded price. |
| $m,\ s$ | Expected growth rate and volatility of $\theta$ |
| $\mu,\ \sigma$ | Expected return of a security $f$, and the coefficient of $dz$ in $df/f$ (may be negative) |
| $\lambda$ | Market price of risk |
| $f,\ g,\ h$ | Prices of traded securities; $g$ and $h$ usually serve as numeraires |
| $\phi=f/g$ | Relative price of $f$ |
| $\hat E,\ E_T,\ E_A,\ E_g$ | Expectations in the worlds defined by the money market account, $P(t,T)$, $A(t)$ and $g$ |
| $\mathbb Q,\ \mathbb Q^T,\ \mathbb Q^A,\ \mathbb Q^g$ | The corresponding probability measures (standard notation, not Hull's) |
| $\sigma_{f,i}$ | $i$-th component of the volatility of $f$ |
| $\boldsymbol\sigma_f$ | The vector $(\sigma_{f,1},\dots,\sigma_{f,n})$ |

> **Symbol warning.** Many texts write $\theta$ for the market price of risk. In Hull, $\theta$ is the state variable and $\lambda$ is the market price of risk. This guide follows Hull.

### 1.3 Concordance of Hull's Equation Numbers

| Equation | Content |
|---|---|
| 28.1 | $d\theta/\theta=m\,dt+s\,dz$ |
| 28.2–28.5 | Discrete processes for $f_1,f_2$; riskless portfolio $\Pi$; $\Delta\Pi$ |
| 28.6, 28.8, 28.9 | $(\mu_1-r)/\sigma_1=(\mu_2-r)/\sigma_2$; $(\mu-r)/\sigma=\lambda$; $\mu-r=\lambda\sigma$ |
| 28.7, 28.10 | $df/f=\mu\,dt+\sigma\,dz$; $df=(r+\lambda\sigma)f\,dt+\sigma f\,dz$ |
| 28.11–28.13 | Several variables; $\mu-r=\sum\lambda_i\sigma_i$ |
| 28.14, 28.15 | $d(f/g)=(\sigma_f-\sigma_g)(f/g)\,dz$; $f_0=g_0E_g[f_T/g_T]$ |
| 28.16–28.19 | Money market account |
| 28.20, 28.21 | $f_0=P(0,T)E_T[f_T]$; $F=E_T[\theta_T]$ |
| 28.22 | $F(t)=E_{T^*}[R]$ for a forward interest rate |
| 28.23–28.25 | Swap rate and annuity numeraire |
| 28.26–28.29 | Black's model |
| 28.30–28.32 | Exchange option |
| 28.33–28.35 | Change of numeraire: $\alpha_v=\rho\sigma_v\sigma_w$ |

The pricing PDE (Section 2.5) and the Radon–Nikodym derivative (Section 10.1) are **not** numbered equations in Hull's Chapter 28. They are added here and labelled as extensions.

---

## 2. Section 28.1 — The Market Price of Risk

### 2.1 Setup
One variable $\theta$ drives everything:

$$\frac{d\theta}{\theta}=m\,dt+s\,dz \tag{28.1}$$

$m$ and $s$ depend only on $\theta$ and $t$. The variable may be a stock price, an interest rate, or something as remote from finance as *the temperature in the center of New Orleans*.

Let $f_1,f_2$ be two derivatives dependent only on $\theta$ and $t$, paying no income:

$$\frac{df_1}{f_1}=\mu_1\,dt+\sigma_1\,dz,\qquad \frac{df_2}{f_2}=\mu_2\,dt+\sigma_2\,dz$$

Both contain the **same** $dz$ as equation (28.1), because it is the only source of uncertainty. That one fact is what makes a riskless portfolio possible.

### 2.2 The Riskless Portfolio

In discrete form:

$$\Delta f_1=\mu_1f_1\Delta t+\sigma_1f_1\Delta z \tag{28.2}$$
$$\Delta f_2=\mu_2f_2\Delta t+\sigma_2f_2\Delta z \tag{28.3}$$

Hold $\sigma_2f_2$ units of the first derivative and $-\sigma_1f_1$ units of the second:

$$\Pi=(\sigma_2f_2)f_1-(\sigma_1f_1)f_2 \tag{28.4}$$

The $\Delta z$ terms are $\sigma_2f_2\cdot\sigma_1f_1-\sigma_1f_1\cdot\sigma_2f_2=0$, leaving

$$\Delta\Pi=(\mu_1\sigma_2f_1f_2-\mu_2\sigma_1f_1f_2)\Delta t \tag{28.5}$$

A riskless portfolio must earn $r$, so $\Delta\Pi=r\Pi\Delta t$. Dividing by $f_1f_2\Delta t$:

$$\mu_1\sigma_2-\mu_2\sigma_1=r\sigma_2-r\sigma_1\quad\Longrightarrow\quad\boxed{\frac{\mu_1-r}{\sigma_1}=\frac{\mu_2-r}{\sigma_2}} \tag{28.6}$$

**Numerical check.** Take $r=5\%$, $\lambda=0.4$, $f_1=10$, $\sigma_1=0.2$, $f_2=20$, $\sigma_2=0.3$. Then $\mu_1=13\%$, $\mu_2=17\%$, and $\Pi=0.3(20)(10)-0.2(10)(20)=20$. The riskless drift is $(0.13\times0.3-0.17\times0.2)\times200=1.00$ per year, exactly $r\Pi=0.05\times20=1.00$.

### 2.3 Definition of $\lambda$

The left side of (28.6) depends only on $f_1$ and the right side only on $f_2$. Both must therefore equal a quantity $\lambda$ that depends on **neither** derivative:

$$\frac{\mu-r}{\sigma}=\lambda \tag{28.8}$$
$$\mu-r=\lambda\sigma \tag{28.9}$$

- $\lambda$ is the **market price of risk of $\theta$**. In portfolio performance measurement the same ratio is called the Sharpe ratio.
- $\lambda$ may depend on $\theta$ and $t$, but not on which derivative $f$ is used.
- Reading (28.9): $\sigma$ is the *quantity* of $\theta$-risk in $f$, $\lambda$ is its *price*, and the left side is the reward. This is analogous to the CAPM.

**Sign of $\sigma$.** In $df/f=\mu\,dt+\sigma\,dz$, $\sigma$ is negative when $f$ falls as $\theta$ rises ($\partial f/\partial\theta<0$). The volatility in the usual sense is $\lvert\sigma\rvert$. Replacing $dz$ by $-dz$ leaves the statistical properties of $f$ unchanged. Always keep the *signed* $\sigma$ in (28.9).

**Investment versus consumption assets.** Equation (28.8) holds for every investment asset that pays no income and depends only on $\theta$. If $\theta$ itself is such an asset then $(m-r)/s=\lambda$. If $\theta$ is a consumption asset, an interest rate or a temperature, this need not hold, because the riskless-portfolio argument requires *holding $\theta$ purely as an investment*.

### 2.4 Hull's Examples

**Example 28.1 (oil).** A derivative positively related to the oil price, and to no other stochastic variable, has $\mu=12\%$, $\sigma=20\%$, with $r=8\%$:

$$\lambda=\frac{0.12-0.08}{0.2}=0.2$$

Oil is a consumption asset, so you may not obtain $\lambda$ by inserting the expected return and volatility of *oil itself*. You must use a traded derivative on oil.

**Example 28.2 (interest rate).** Two securities depend positively on the 90-day rate. The first has $\mu_1=3\%$, $\sigma_1=20\%$; the second has $\sigma_2=30\%$; $r=6\%$:

$$\lambda=\frac{0.03-0.06}{0.2}=-0.15,\qquad \mu_2=0.06-0.15\times0.3=0.015=1.5\%$$

The market price of interest rate risk is **negative**. A security that gains when rates rise acts as a hedge against falling bond and stock prices, so investors accept less than $r$ on it.

### 2.5 The General Pricing PDE (extension)

Hull stops at (28.9). One more step with Itô's lemma gives the differential equation for *any* derivative on $\theta$. Itô applied to $f(\theta,t)$ under (28.1):

$$\mu f=\frac{\partial f}{\partial t}+m\theta\frac{\partial f}{\partial\theta}+\tfrac12s^2\theta^2\frac{\partial^2f}{\partial\theta^2},\qquad \sigma f=s\theta\frac{\partial f}{\partial\theta}$$

Substitute into $\mu f-rf=\lambda\sigma f$:

$$\boxed{\frac{\partial f}{\partial t}+(m-\lambda s)\,\theta\frac{\partial f}{\partial\theta}+\tfrac12s^2\theta^2\frac{\partial^2f}{\partial\theta^2}=rf}$$

If instead the process is written with an absolute drift and standard deviation, $d\theta=\mu_\theta\,dt+\sigma_\theta\,dz$, the same equation reads

$$\frac{\partial f}{\partial t}+(\mu_\theta-\lambda\sigma_\theta)\frac{\partial f}{\partial\theta}+\tfrac12\sigma_\theta^2\frac{\partial^2f}{\partial\theta^2}=rf$$

Three consequences:

1. **The real-world drift appears only through $m-\lambda s$**, which is the drift of $\theta$ in the traditional risk-neutral world. By the Feynman–Kac theorem the PDE solution is $f=\hat E\big[e^{-\int r}f_T\big]$ with $\theta$ growing at $m-\lambda s$.
2. **If $\theta$ is a non-dividend-paying investment asset**, $m-\lambda s=r$. Both $m$ and $\lambda$ disappear, and the PDE becomes Black–Scholes–Merton.
3. **If $\theta$ is not an investment asset**, $\lambda$ stays in the equation. It must be estimated or calibrated to traded prices. This is exactly what happens for interest rates (Chapters 31–32), commodities (Chapter 35) and real options (Chapter 36).

### 2.6 Alternative Worlds

Inserting $\mu=r+\lambda\sigma$ into $df=\mu f\,dt+\sigma f\,dz$:

$$df=(r+\lambda\sigma)f\,dt+\sigma f\,dz \tag{28.10}$$

- **$\lambda=0$: the traditional risk-neutral world.** Then $\mu=r$, so $df=rf\,dt+\sigma f\,dz$ for every security. Investors in that world demand no reward for bearing risk, which is the literal meaning of risk neutrality.
- **$\lambda$ = the real-world value:** gives the growth rates observed in practice.
- **Any other $\lambda$:** another internally consistent world. Section 28.3 singles out $\lambda=\sigma_g$.

**Girsanov's theorem in Hull's words:** as we move from one market price of risk to another, the expected growth rates of security prices change but **their volatilities remain the same**. Choosing a market price of risk is also called *defining the probability measure*.

> **A subtle point.** In the PDE, $\lambda$ is the *real-world* market price of risk and $m$ the *real-world* drift. Moving to the traditional risk-neutral world changes the drift to $m-\lambda s$ *and* sets the market price of risk to zero. Do not subtract $\lambda s$ twice.

---

## 3. Section 28.2 — Several State Variables

### 3.1 The Result

Let $\theta_1,\dots,\theta_n$ follow

$$\frac{d\theta_i}{\theta_i}=m_i\,dt+s_i\,dz_i,\qquad i=1,\dots,n \tag{28.11}$$

By the multivariate Itô lemma, the price of a security dependent on the $\theta_i$ has $n$ stochastic components:

$$\frac{df}{f}=\mu\,dt+\sum_{i=1}^n\sigma_i\,dz_i \tag{28.12}$$

and no-arbitrage requires

$$\boxed{\mu-r=\sum_{i=1}^n\lambda_i\sigma_i} \tag{28.13}$$

where $\lambda_i$ is the market price of risk of $\theta_i$. Hull refers to Technical Note 30 for the proof.

### 3.2 Proof by Replication

Take $n+1$ securities $f_j$ with expected returns $\mu_j$ and exposures $\sigma_{ij}$. Hold $k_j$ units of security $j$, choosing the $k_j$ to remove every source of risk:

$$\sum_{j}k_jf_j\sigma_{ij}=0\quad (i=1,\dots,n)$$

There are $n+1$ unknowns and $n$ equations, so a non-zero solution always exists. Such a portfolio is riskless and must earn $r$:

$$\sum_jk_jf_j(\mu_j-r)=0$$

So every vector orthogonal to the $n$ exposure vectors $(\sigma_{i1},\dots,\sigma_{i,n+1})$ is also orthogonal to the excess-return vector. By linear algebra, the excess-return vector is then a linear combination of the exposure vectors: there exist $\lambda_i$ with $\mu_j-r=\sum_i\lambda_i\sigma_{ij}$ for all $j$. $\blacksquare$

### 3.3 Interpretation of Each Term

| Sign of $\lambda_i\sigma_i$ | Effect on required return |
|---|---|
| $=0$ | None: dependence on $\theta_i$ is not priced |
| $>0$ | Investors require a higher return |
| $<0$ | Investors accept a lower return, because $\theta_i$ *reduces* the risk of a typical portfolio |

### 3.4 Example 28.3

A stock depends on oil, gold and a stock index, with market prices of risk $0.2,\ -0.1,\ 0.4$ and exposures $0.05,\ 0.1,\ 0.15$:

$$\mu-r=0.2(0.05)-0.1(0.1)+0.4(0.15)=0.010-0.010+0.060=6.0\%$$

Other variables may affect the stock without changing this answer, provided their market prices of risk are zero.

### 3.5 Links to APT and the CAPM

Equation (28.13) is closely related to **Ross's (1976) arbitrage pricing theory**. The continuous-time **CAPM** is a special case in which $\lambda_i$ is proportional to the correlation between changes in $\theta_i$ and the market return. If $\theta_i$ is uncorrelated with the market (nonsystematic risk), $\lambda_i=0$.

### 3.6 The Multi-Factor PDE (extension)

With $\rho_{ij}$ the correlation between $dz_i$ and $dz_j$, Itô gives $\sigma_if=s_i\theta_i\,\partial f/\partial\theta_i$, and (28.13) becomes

$$\boxed{\frac{\partial f}{\partial t}+\sum_i(m_i-\lambda_is_i)\theta_i\frac{\partial f}{\partial\theta_i}+\tfrac12\sum_{i,j}\rho_{ij}s_is_j\theta_i\theta_j\frac{\partial^2f}{\partial\theta_i\partial\theta_j}=rf}$$

If instead each variable loads on several **independent** factors, $d\theta_i=\mu_i\,dt+\sum_k\sigma_{ik}\,dz_k$ (absolute coefficients), the equivalent form is

$$\frac{\partial f}{\partial t}+\sum_i\Big(\mu_i-\sum_k\lambda_k\sigma_{ik}\Big)\frac{\partial f}{\partial\theta_i}+\tfrac12\sum_{i,j}\Big(\sum_k\sigma_{ik}\sigma_{jk}\Big)\frac{\partial^2f}{\partial\theta_i\partial\theta_j}=rf$$

Risk-neutral valuation thus extends directly: reduce each drift by $\sum_k\lambda_k\sigma_{ik}$, then discount the expected payoff along each path at $r$.

---

## 4. Section 28.3 — Martingales

### 4.1 Definition

A **martingale** is a zero-drift stochastic process, $d\theta=\sigma\,dz$, where $\sigma$ may itself be stochastic. Its key property is

$$E(\theta_T)=\theta_0$$

and more generally $E_t[\theta_T]=\theta_t$. **Hull's reasoning:** over each tiny interval the change is normal with mean zero. The total change is a sum of such changes, so its expected value is zero.

The formal discrete definition (Hull's footnote 3) is $E(X_i\mid X_{i-1},\dots,X_0)=X_{i-1}$ for all $i>0$.

> **Rigor note.** Zero drift strictly guarantees only a *local* martingale. A sufficient condition for a true martingale is $E\int_0^T\sigma^2dt<\infty$; for the exponential processes used in this chapter, Novikov's condition $E\exp(\tfrac12\int_0^T\lVert\boldsymbol\sigma\rVert^2dt)<\infty$ suffices. Bounded volatilities always satisfy it. The distinction matters in some "bubble" models, such as CEV with an elasticity above one.

### 4.2 The Equivalent Martingale Measure Result

Let $f$ and $g$ be traded securities with no income, and define the relative price $\phi=f/g$: the price of $f$ measured in units of $g$ rather than dollars. $g$ is the **numeraire**.

> **Theorem.** When there are no arbitrage opportunities, setting the market price of risk equal to the volatility of $g$ makes $f/g$ a martingale for **all** security prices $f$.

The dimensions agree: the market price of risk and volatility are both "per square root of time."

**Proof.** Put $\lambda=\sigma_g$ in (28.10):

$$df=(r+\sigma_g\sigma_f)f\,dt+\sigma_ff\,dz,\qquad dg=(r+\sigma_g^2)g\,dt+\sigma_gg\,dz$$

Itô's lemma for logarithms gives

$$d\ln f=\big(r+\sigma_g\sigma_f-\tfrac12\sigma_f^2\big)dt+\sigma_f\,dz,\qquad d\ln g=\big(r+\tfrac12\sigma_g^2\big)dt+\sigma_g\,dz$$

Subtract. The $r$ terms cancel, *even if $r$ is stochastic*:

$$d\ln\frac fg=\big(\sigma_g\sigma_f-\tfrac12\sigma_f^2-\tfrac12\sigma_g^2\big)dt+(\sigma_f-\sigma_g)dz=-\tfrac12(\sigma_f-\sigma_g)^2dt+(\sigma_f-\sigma_g)\,dz$$

Now go back from $\ln\phi$ to $\phi$. Itô adds $+\tfrac12(\sigma_f-\sigma_g)^2$ to the drift, which cancels it exactly:

$$\boxed{d\Big(\frac fg\Big)=(\sigma_f-\sigma_g)\frac fg\,dz} \tag{28.14}$$

Zero drift, so $f/g$ is a martingale. $\blacksquare$

### 4.3 The Master Valuation Equation

A world where $\lambda=\sigma_g$ is called the **world defined by numeraire $g$**. The martingale property gives

$$\boxed{f_0=g_0\,E_g\!\left(\frac{f_T}{g_T}\right)} \tag{28.15}$$

Everything else in the chapter is this equation with a particular $g$.

**What qualifies as a numeraire?** It must be (i) the price of a traded security or self-financing portfolio, (ii) strictly positive, and (iii) free of income, or else with its income reinvested. A forward interest rate, a swap rate, a futures price and a non-traded index all fail (i).

---

## 5. Section 28.4 — Alternative Choices for the Numeraire

### 5.1 Overview

| Numeraire $g$ | World | $g_T$ | What becomes a martingale | Best for |
|---|---|---|---|---|
| Money market account | Traditional risk-neutral, $\mathbb Q$ | $e^{\int_0^Tr\,dt}$ | Discounted prices; **futures** prices | Simulation, short-rate models |
| Zero-coupon bond $P(t,T)$ | $T$-forward, $\mathbb Q^T$ | $1$ | **Forward** prices for delivery at $T$ | Single payoff at $T$; bond options |
| Zero-coupon bond $P(t,T^*)$ | $T^*$-forward | $1$ at $T^*$ | Forward **rate** for $[T,T^*]$ | Caplets |
| Annuity $A(t)$ | Swap (annuity) measure, $\mathbb Q^A$ | $A(T)$ | Forward **swap rate** | European swaptions |
| Stock $S$ (no dividends) | Stock measure, $\mathbb Q^S$ | $S_T$ | Prices measured in shares | $N(d_1)$; exchange options |

Hull presents the money market account, zero-coupon bond and annuity in this section. The asset numeraire appears in Section 28.7.

### 5.2 Money Market Account

The account is worth $\$1$ at time zero and earns the instantaneous rate $r$ (possibly stochastic):

$$dg=rg\,dt \tag{28.16}$$

Its *drift* is stochastic but its **volatility is zero**. Hence $\lambda=\sigma_g=0$, which is precisely the traditional risk-neutral world. Equation (28.15) becomes

$$f_0=g_0\hat E\!\left(\frac{f_T}{g_T}\right) \tag{28.17}$$

With $g_0=1$ and $g_T=e^{\int_0^Tr\,dt}$:

$$f_0=\hat E\Big(e^{-\int_0^Tr\,dt}f_T\Big) \tag{28.18}$$
$$f_0=\hat E\big(e^{-\bar rT}f_T\big) \tag{28.19}$$

where $\bar r$ is the average of $r$ over $[0,T]$ **on that path**.

**Monte Carlo recipe:** simulate $r$ in the traditional risk-neutral world, compute the payoff on each path, discount it at that path's own average short rate, then average. If $r$ is constant this collapses to $f_0=e^{-rT}\hat E(f_T)$, the formula of earlier chapters.

*(Footnote 5: the account is the limit, as $\Delta t\to0$, of investing at the $\Delta t$-period rate and rolling over every $\Delta t$.)*

### 5.3 Zero-Coupon Bond

$P(t,T)$ is the price at $t$ of a risk-free bond paying $\$1$ at $T$. Because $g_T=P(T,T)=1$ and $g_0=P(0,T)$:

$$\boxed{f_0=P(0,T)\,E_T(f_T)} \tag{28.20}$$

In (28.19) the discounting is **inside** the expectation and is correlated with the payoff. In (28.20) it is **outside**, observable today.

**Why the two agree.** From (28.18),

$$f_0=\hat E[Df_T]=\underbrace{\hat E[D]}_{P(0,T)}\hat E[f_T]+\text{Cov}(D,f_T),\qquad D=e^{-\int_0^Tr\,dt}$$

so $E_T[f_T]=\hat E[f_T]+\text{Cov}(D,f_T)/P(0,T)$. Switching to $P(t,T)$ folds the covariance between discounting and payoff into the probabilities.

**Forward prices.** For any variable $\theta$ that is **not an interest rate**, a forward contract pays $\theta_T-K$ at $T$, so

$$f_0=P(0,T)\big[E_T(\theta_T)-K\big]$$

The forward price $F$ is the $K$ that makes $f_0=0$:

$$\boxed{F=E_T(\theta_T)} \tag{28.21}$$

| | Expectation of $\theta_T$ in which world? |
|---|---|
| **Forward price** | World defined by $P(t,T)$ |
| **Futures price** | Traditional risk-neutral world (Section 18.6) |

If rates are deterministic the two worlds coincide, and forward and futures prices are equal.

### 5.4 Forward Interest Rates

Interest rates need separate treatment because the payment date is **later** than the start of the accrual period. Let $F(t)$ be the forward rate seen at $t$ for $[T,T^*]$, compounded with period $T^*-T$, and $R$ the rate realized for that period. A forward rate agreement paying $F(t)-R$ at time **$T^*$** is worth zero at $t$, so with the bond maturing at $T^*$:

$$P(t,T^*)\,E_{T^*}[F(t)-R]=0\quad\Longrightarrow\quad\boxed{F(t)=E_{T^*}(R)} \tag{28.22}$$

(Hull prints the discount factor as $P(0,T^*)$. It cancels, so the conclusion is unaffected.)

- **The numeraire is the bond maturing at the payment date $T^*$, not at $T$.** Using $P(t,T)$ would require a convexity (timing) adjustment; see Section 10.7.
- (28.22) holds for any yield curve. For the risk-free curve built from overnight rates, $R$ is not known until $T^*$. For other curves $R$ is known at $T$. The result covers both.

**Direct check for a risk-free term rate.** With $\tau=T^*-T$,

$$F(t)=\frac1\tau\left[\frac{P(t,T)}{P(t,T^*)}-1\right]=\frac{[P(t,T)-P(t,T^*)]/\tau}{P(t,T^*)}$$

The numerator is a traded portfolio and the denominator is the numeraire. The forward rate is a **relative price**, hence a martingale.

### 5.5 Annuity Factor

Consider a swap starting at $T=T_0$ with payment dates $T_1,\dots,T_N$ and principal $\$1$. The fixed side is worth $s(t)A(t)$, where

$$A(t)=\sum_{i=0}^{N-1}(T_{i+1}-T_i)P(t,T_{i+1})$$

$A(t)$ is a portfolio of zero-coupon bonds: traded and positive, so a valid numeraire. Let $V(t)$ be the value of the floating side. The forward swap rate $s(t)$ equates the two:

$$s(t)=\frac{V(t)}{A(t)} \tag{28.23}$$

Again a relative price. Setting $f=V$, $g=A$:

$$\boxed{s(t)=E_A[s(T)]} \tag{28.24}$$

and for any security, here written with $V$ playing the role of a general claim,

$$V(0)=A(0)\,E_A\!\left[\frac{V(T)}{A(T)}\right] \tag{28.25}$$

**Two curves.** $V(t)$ can come from any yield curve, while $A(t)$ is calculated from the risk-free zero curve. For example, a LIBOR-for-fixed swap can be discounted with OIS. In the single-curve case $V(t)=P(t,T_0)-P(t,T_N)$.

**Numerical example.** With a flat $4\%$ continuously compounded curve, take a 3-year annual swap starting in 1 year. Then $A(0)=e^{-0.08}+e^{-0.12}+e^{-0.16}=2.662181$ and

$$s(0)=\frac{e^{-0.04}-e^{-0.16}}{2.662181}=4.0811\%=e^{0.04}-1$$

### 5.6 A Traded Asset as Numeraire (used in Section 28.7)

With $g=S$, a non-dividend-paying asset, the market price of risk equals $\sigma_S$, so in this world

$$\frac{dS}{S}=(r+\sigma_S^2)\,dt+\sigma_S\,dz,\qquad f_0=S_0\,E_S\!\left(\frac{f_T}{S_T}\right)$$

The money market account measured in shares, $e^{\int r}/S$, is a martingale here. If $S$ pays a yield $q$, use the reinvested position $S_te^{qt}$ as the numeraire (Question 28.8).

---

## 6. Section 28.5 — Extension to Several Factors

With $n$ independent factors, the traditional risk-neutral processes are

$$df=rf\,dt+\sum_{i=1}^n\sigma_{f,i}f\,dz_i,\qquad dg=rg\,dt+\sum_{i=1}^n\sigma_{g,i}g\,dz_i$$

Other internally consistent worlds are defined by

$$df=\Big[r+\sum_i\lambda_i\sigma_{f,i}\Big]f\,dt+\sum_i\sigma_{f,i}f\,dz_i,\qquad dg=\Big[r+\sum_i\lambda_i\sigma_{g,i}\Big]g\,dt+\sum_i\sigma_{g,i}g\,dz_i$$

where the $\lambda_i$ are the $n$ market prices of risk. One of these worlds is the real world.

> **Extended definition.** The world defined by numeraire $g$ is the world where $\lambda_i=\sigma_{g,i}$ **for all $i$**.

In that world,

$$d\Big(\frac fg\Big)=\frac fg\sum_{i=1}^n(\sigma_{f,i}-\sigma_{g,i})\,dz_i$$

which has zero drift (full proof in Question 28.12). All results from (28.15) onward therefore still hold. For any two traded prices $U$ and $V$,

$$E_V\!\left[\frac{U_T}{V_T}\right]=\frac{U_0}{V_0}$$

**Correlated factors.** Independence is not critical (footnote 7). If $d\mathbf z$ has correlation matrix $\mathbf R=\mathbf L\mathbf L^\top$ (Cholesky), write $d\mathbf z=\mathbf L\,d\mathbf W$ with $\mathbf W$ independent. In vector notation, covariances such as $\rho\sigma_U\sigma_V$ are simply dot products $\boldsymbol\sigma_U\cdot\boldsymbol\sigma_V$.

---

## 7. Section 28.6 — Black's Model Revisited

### 7.1 Derivation with Stochastic Interest Rates

A European call with strike $K$ expires at $T$.

**Step 1: choose $g=P(t,T)$.** From (28.20),

$$c=P(0,T)\,E_T[\max(S_T-K,0)] \tag{28.26}$$

**Step 2: replace spot with forward.** A forward maturing immediately has price $F_T=S_T$, so $c=P(0,T)E_T[\max(F_T-K,0)]$.

**Step 3: assume $F_T$ is lognormal in this world** with the standard deviation of $\ln F_T$ equal to $\sigma_F\sqrt T$. Equation (15A.1) gives

$$E_T[\max(F_T-K,0)]=E_T(F_T)N(d_1)-KN(d_2) \tag{28.27}$$

**Step 4: use the martingale property** (28.21): $E_T(F_T)=E_T(S_T)=F_0$. Hence

$$\boxed{c=P(0,T)\,[F_0N(d_1)-KN(d_2)]} \tag{28.28}$$
$$\boxed{p=P(0,T)\,[KN(-d_2)-F_0N(-d_1)]} \tag{28.29}$$
$$d_1=\frac{\ln(F_0/K)+\sigma_F^2T/2}{\sigma_F\sqrt T},\qquad d_2=d_1-\sigma_F\sqrt T$$

### 7.2 What Exactly Has Been Proved

- **No assumption of constant rates was used.** $r$ appears nowhere except in the observable $P(0,T)$.
- It applies to investment **and** consumption assets, because no cost-of-carry argument is needed.
- $F_0$ must be the **forward** price for the **same maturity as the option**, not a futures price.
- $\sigma_F$ is the volatility of the **forward** price, not the spot price.
- "Exact" is conditional on the lognormality of $F_T$ under $\mathbb Q^T$. A deterministic $\sigma_F(t)$ is sufficient, with $\sigma_F^2T$ read as $\int_0^T\sigma_F(t)^2dt$. With a volatility smile, Black's formula becomes a quoting convention.

### 7.3 Numerical Illustration: Stock Option with Vasicek Rates

For a non-dividend-paying stock, $F_t=S_t/P(t,T)$, so $\boldsymbol\sigma_F=\boldsymbol\sigma_S-\boldsymbol\sigma_P$. In the Vasicek model $dr=a(b-r)dt+\sigma_r\,dz_r$, the bond's exposure to $dz_r$ is $-\sigma_rB$, with $B(u)=(1-e^{-au})/a$ and $u=T-t$. Therefore

$$\sigma_F^2T=\int_0^T\big[\sigma_S^2+2\rho\sigma_S\sigma_rB(u)+\sigma_r^2B(u)^2\big]du$$

This is Merton's (1973) stochastic-rate result. Inputs: $S_0=100$, $K=130$, $T=5$, $\sigma_S=20\%$, $r_0=b=5\%$, $a=0.1$, $\sigma_r=1.5\%$, $\rho=0.3$.

| Quantity | Value |
|---|---:|
| $P(0,5)$ | $0.781356$ |
| $F_0=100/0.781356$ | $127.9826$ |
| $\sigma_F$ (average) | $21.2475\%$ |
| $d_1,\ d_2$ | $0.204634,\ -0.270474$ |
| **Call, equation (28.28)** | $\mathbf{18.1472}$ |
| **Put, equation (28.29)** | $\mathbf{19.7235}$ |
| Call by Monte Carlo, discounting path by path in $\mathbb Q$ | $18.174$ (s.e. $\le0.050$) |
| Call if $\sigma_S=20\%$ is wrongly used for $\sigma_F$ | $17.0557$ |

The $\mathbb Q$ simulation discounts inside the expectation and still reproduces the $\mathbb Q^T$ formula. Put–call parity also holds: $18.1472-19.7235=-1.5763=0.781356\,(127.9826-130)$. The last row shows that at five years, ignoring interest rate volatility costs about $6\%$ of the option value.

### 7.4 Preview: Bond Options, Caplets, Swaptions

All three standard market models of Chapter 29 are Black's model with a matched numeraire:

| Product | Numeraire | Martingale (lognormal by assumption) | Value |
|---|---|---|---|
| Bond option, expiry $T$ | $P(t,T)$ | Forward bond price $F_B$ | $P(0,T)[F_BN(d_1)-KN(d_2)]$ |
| Caplet on $[T,T^*]$ | $P(t,T^*)$ | Forward rate $F$ | $L\tau P(0,T^*)[F_0N(d_1)-R_KN(d_2)]$ |
| Payer swaption, expiry $T$ | $A(t)$ | Forward swap rate $s$ | $LA(0)[s_0N(d_1)-s_KN(d_2)]$ |

---

## 8. Section 28.7 — Option to Exchange One Asset for Another

### 8.1 Hull's Derivation: Numeraire $U$

The option gives up an asset worth $U$ to receive one worth $V$. The payoff is $\max(V_T-U_T,0)$, with volatilities $\sigma_U,\sigma_V$ and correlation $\rho$.

With no income and numeraire $U$, set $f=V$ in (28.15):

$$V_0=U_0E_U\!\left(\frac{V_T}{U_T}\right) \tag{28.30}$$

Then set $f$ equal to the option:

$$f_0=U_0E_U\!\left[\max\!\left(\frac{V_T}{U_T}-1,\,0\right)\right] \tag{28.31}$$

So the exchange option is $U_0$ **ordinary calls on the ratio $V/U$ with strike 1**. The volatility of $V/U$ is $\hat\sigma$, where

$$\hat\sigma^2=\sigma_U^2+\sigma_V^2-2\rho\sigma_U\sigma_V$$

(In vectors, $\hat\sigma=\lVert\boldsymbol\sigma_V-\boldsymbol\sigma_U\rVert$; see Question 28.13.) Equation (15A.1) gives $f_0=U_0\big[E_U(V_T/U_T)N(d_1)-N(d_2)\big]$, and substituting (28.30):

$$\boxed{f_0=V_0N(d_1)-U_0N(d_2)} \tag{28.32}$$
$$d_1=\frac{\ln(V_0/U_0)+\hat\sigma^2T/2}{\hat\sigma\sqrt T},\qquad d_2=d_1-\hat\sigma\sqrt T$$

This is **Margrabe's (1978) formula**.

### 8.2 The Mirror Image: Numeraire $V$

Using $V$ as numeraire, the *same* option is a **put** on $U/V$ with strike 1:

$$f_0=V_0E_V\!\left[\max\!\left(1-\frac{U_T}{V_T},0\right)\right]$$

$U/V$ is a $\mathbb Q^V$-martingale with the same volatility $\hat\sigma$. The put formula with forward $U_0/V_0$ and strike 1 has $d_1'=-d_2$ and $d_2'=-d_1$, so

$$f_0=V_0\Big[N(-d_2')-\frac{U_0}{V_0}N(-d_1')\Big]=V_0N(d_1)-U_0N(d_2)$$

The answer is identical, as it must be. The *opposite* option, paying $\max(U_T-V_T,0)$, is a **call** on $U/V$ in the $V$-world, worth $U_0N(\delta_1)-V_0N(\delta_2)$ with $\delta_{1}=[\ln(U_0/V_0)+\hat\sigma^2T/2]/(\hat\sigma\sqrt T)$ and $\delta_2=\delta_1-\hat\sigma\sqrt T$.

**Probabilities:** $N(d_2)=\mathbb Q^U(V_T>U_T)$ and $N(d_1)=\mathbb Q^V(V_T>U_T)$.

### 8.3 Why There Is No $r$ in the Formula

Measured in units of $U$, the strike is a constant 1 and "cash" is asset $U$ itself, which earns zero interest in its own units. The interest rate affects both assets equally and cancels. The formula is therefore also valid when **interest rates are stochastic**.

### 8.4 Assets That Provide Income

If $f$ and $g$ provide income at rates $q_f$ and $q_g$ (Question 28.8),

$$f_0=g_0e^{(q_f-q_g)T}E_g\!\left(\frac{f_T}{g_T}\right)$$

The option itself pays no income ($q_f=0$), so (28.30) and (28.31) become

$$E_U\!\left(\frac{V_T}{U_T}\right)=e^{(q_U-q_V)T}\frac{V_0}{U_0},\qquad f_0=e^{-q_UT}U_0E_U\!\left[\max\!\left(\frac{V_T}{U_T}-1,0\right)\right]$$

and

$$\boxed{f_0=e^{-q_VT}V_0N(d_1)-e^{-q_UT}U_0N(d_2)},\qquad d_1=\frac{\ln(V_0/U_0)+(q_U-q_V+\hat\sigma^2/2)T}{\hat\sigma\sqrt T}$$

This is equation (26.5).

### 8.5 Worked Numbers

$U_0=95$, $V_0=100$, $\sigma_U=20\%$, $\sigma_V=30\%$, $\rho=0.5$, $T=1$. Then $\hat\sigma=\sqrt{0.04+0.09-0.06}=26.4575\%$.

| Case | $d_1$ | $d_2$ | Value | Monte Carlo ($\pm$ s.e.) |
|---|---:|---:|---:|---:|
| No income | $0.326158$ | $0.061583$ | $\mathbf{12.9523}$ | $12.939\pm0.010$ |
| $q_U=1\%,\ q_V=2\%$ | $0.288362$ | $0.023786$ | $\mathbf{12.2120}$ | $12.220\pm0.009$ |

The simulation gives the same value with $r=0\%$ and $r=8\%$, which confirms Section 8.3.

### 8.6 Related Payoffs

$$\min(U_T,V_T)=V_T-\max(V_T-U_T,0),\qquad\max(U_T,V_T)=U_T+\max(V_T-U_T,0)$$

**Black–Scholes–Merton is a special case.** Take $U_t=KP(t,T)$, a bond position that is worth $K$ at $T$. Margrabe then gives $c=S_0N(d_1)-KP(0,T)N(d_2)$ with $\hat\sigma=\sigma_F$, which is Black's model again. Every European call is an option to exchange bonds for stock.

---

## 9. Section 28.8 — Change of Numeraire

### 9.1 Traded Securities

When the market price of $dz_i$ risk moves from $\lambda_i$ to $\lambda_i^*$, the process for a traded $f$ changes from

$$df=\Big[r+\sum_i\lambda_i\sigma_{f,i}\Big]f\,dt+\sum_i\sigma_{f,i}f\,dz_i\quad\text{to}\quad df=\Big[r+\sum_i\lambda^*_i\sigma_{f,i}\Big]f\,dt+\sum_i\sigma_{f,i}f\,dz_i$$

so its expected growth rate increases by $\sum_i(\lambda_i^*-\lambda_i)\sigma_{f,i}$.

### 9.2 Any Variable

For a variable $v$ that is **not** a traded price, the response is the same (Technical Note 20; it also follows from Girsanov, Section 10.1):

$$\alpha_v=\sum_{i=1}^n(\lambda_i^*-\lambda_i)\sigma_{v,i} \tag{28.33}$$

Moving from numeraire $g$ to numeraire $h$ means $\lambda_i=\sigma_{g,i}$ and $\lambda_i^*=\sigma_{h,i}$. Define the **numeraire ratio** $w=h/g$. By Itô (Question 28.13) $\sigma_{w,i}=\sigma_{h,i}-\sigma_{g,i}$, so

$$\alpha_v=\sum_{i=1}^n\sigma_{w,i}\sigma_{v,i} \tag{28.34}$$
$$\boxed{\alpha_v=\rho\,\sigma_v\sigma_w} \tag{28.35}$$

where $\rho$ is the instantaneous correlation between $v$ and $w$.

> **In words:** when we change from numeraire $g$ to numeraire $h$, the expected growth rate of any variable $v$ increases by the instantaneous covariance between the percentage change in $v$ and the percentage change in $w=\dfrac{\text{new numeraire}}{\text{old numeraire}}$.

**Footnote 8, unpacked.** With independent $\epsilon_i$, $\Delta v=\cdots+\sum\sigma_{v,i}v\epsilon_i\sqrt{\Delta t}$ and $\Delta w=\cdots+\sum\sigma_{w,i}w\epsilon_i\sqrt{\Delta t}$. Because $E(\epsilon_i\epsilon_j)=0$ for $i\ne j$, the covariance is $vw\sum\sigma_{v,i}\sigma_{w,i}\Delta t$ to order $\Delta t$. By definition it is also $\rho\sigma_v\sigma_wvw\Delta t$.

### 9.3 Special Case: Real World to Traditional Risk-Neutral World

Here $\lambda_i^*=0$, so the growth rate of $v$ changes by $-\sum_i\lambda_i\sigma_{v,i}$. This matches (28.13) when $v$ is a traded price, and it holds for non-traded $v$ too.

### 9.4 A Final Point: Drifts versus Growth Rates

Write $df=\mu^*dt+\sigma^*dz$ with $\mu^*=\mu f$ and $\sigma^*=\sigma f$. Moving from market price of risk $\lambda_1$ to $\lambda_2$ gives

$$df=(\mu+\lambda_2\sigma-\lambda_1\sigma)f\,dt+\sigma f\,dz=(\mu^*+\lambda_2\sigma^*-\lambda_1\sigma^*)\,dt+\sigma^*dz$$

The rule is the same with absolute coefficients. This is useful for variables such as interest rates or spreads that may be negative or are modelled as normal.

### 9.5 The Four-Step Recipe

1. Find a world in which you **already know** the drift of $v$, and its numeraire $g$.
2. Identify the numeraire $h$ of the world you **want**.
3. Form $w=h/g$ and find its volatility vector, using $\boldsymbol\sigma_w=\boldsymbol\sigma_h-\boldsymbol\sigma_g$.
4. Add $\rho\sigma_v\sigma_w=\boldsymbol\sigma_v\cdot\boldsymbol\sigma_w$ to the growth rate. Leave volatilities unchanged.

| Example | $w$ | Drift change |
|---|---|---|
| Money market $\to P(t,T)$ | $P(t,T)/B_t$ | $\boldsymbol\sigma_v\cdot\boldsymbol\sigma_P$ |
| Money market $\to S$ | $S_t/B_t$ | $\boldsymbol\sigma_v\cdot\boldsymbol\sigma_S$ |
| $P(t,T_2)\to P(t,T_1)$ | $P(t,T_1)/P(t,T_2)$ | Timing adjustment (Section 10.7) |
| Foreign $\to$ domestic money market | Section 10.5 | Quanto adjustment |

---

## 10. Advanced Extensions

These topics go beyond Hull's text. $\mathcal F_t$ denotes the information available at time $t$, and $\mathcal E(X)_t=\exp(X_t-\tfrac12\langle X\rangle_t)$ is the stochastic exponential.

### 10.1 Radon–Nikodym Derivative and Girsanov's Theorem

**Change of numeraire as change of measure.** Let $g$ and $h$ be numeraires. For any payoff $f_T$, both worlds must give the same price:

$$g_0E^{\mathbb Q^g}\!\left[\frac{f_T}{g_T}\right]=h_0E^{\mathbb Q^h}\!\left[\frac{f_T}{h_T}\right]$$

Let $X_T=f_T/h_T$ be arbitrary. Then $E^{\mathbb Q^h}[X_T]=E^{\mathbb Q^g}\!\left[X_T\dfrac{h_T/h_0}{g_T/g_0}\right]$, which identifies the density:

$$\boxed{\frac{d\mathbb Q^h}{d\mathbb Q^g}\Big|_{\mathcal F_t}=L_t=\frac{h_t/h_0}{g_t/g_0}}$$

$L$ is the numeraire ratio $w=h/g$ normalized to start at 1. It is positive, and it is a $\mathbb Q^g$-martingale because $h$ is a traded price (true martingale property assumed; see Section 4.1), so $E^{\mathbb Q^g}[L_T]=1$.

**Exponential form.** Equation (28.14), with $h$ in the role of $f$, gives $dL_t=L_t(\boldsymbol\sigma_h-\boldsymbol\sigma_g)\cdot d\mathbf W^{\mathbb Q^g}_t$, whose solution is

$$L_t=\mathcal E\!\left(\int_0^{\cdot}(\boldsymbol\sigma_h-\boldsymbol\sigma_g)\cdot d\mathbf W^{\mathbb Q^g}_s\right)_{\!t}=\exp\!\left(\int_0^t(\boldsymbol\sigma_h-\boldsymbol\sigma_g)\cdot d\mathbf W_s^{\mathbb Q^g}-\tfrac12\int_0^t\lVert\boldsymbol\sigma_h-\boldsymbol\sigma_g\rVert^2ds\right)$$

**Girsanov's theorem.** If $dL=L\,\boldsymbol\gamma\cdot d\mathbf W^{\mathbb Q^g}$ and $L$ is a true martingale (Novikov suffices), then

$$d\mathbf W^{\mathbb Q^h}_t=d\mathbf W^{\mathbb Q^g}_t-\boldsymbol\gamma_t\,dt,\qquad\boldsymbol\gamma=\boldsymbol\sigma_h-\boldsymbol\sigma_g$$

is a Brownian motion under $\mathbb Q^h$.

*Proof (via Lévy's characterization).* $\mathbf W^{\mathbb Q^h}$ is continuous with the same quadratic variation as $\mathbf W^{\mathbb Q^g}$. It remains to show that it is a local martingale under $\mathbb Q^h$, which by Bayes' rule (Section 10.2) is equivalent to $L\,W_i^{\mathbb Q^h}$ being a local martingale under $\mathbb Q^g$. By the product rule,

$$d\big(LW_i^{\mathbb Q^h}\big)=L\big(dW_i^{\mathbb Q^g}-\gamma_idt\big)+W_i^{\mathbb Q^h}dL+L\gamma_i\,dt=L\,dW_i^{\mathbb Q^g}+W_i^{\mathbb Q^h}dL$$

There is no $dt$ term. $\blacksquare$

**Recovering Hull's (28.33)–(28.35).** For any variable $v$, traded or not,

$$\frac{dv}{v}=\alpha^g\,dt+\boldsymbol\sigma_v\cdot d\mathbf W^{\mathbb Q^g}=\big[\alpha^g+\boldsymbol\sigma_v\cdot(\boldsymbol\sigma_h-\boldsymbol\sigma_g)\big]dt+\boldsymbol\sigma_v\cdot d\mathbf W^{\mathbb Q^h}$$

This proves Technical Note 20's claim: nothing in the argument required $v$ to be traded.

**Discrete intuition.** Take a one-step tree with $S_0=20$, $u=1.1$, $d=0.9$, $r=4\%$, $T=0.25$, and a call with $K=21$.

| | Money market numeraire | Stock numeraire |
|---|---:|---:|
| Up probability | $p=0.550251$ | $p^*=p\,u\,e^{-rT}=0.599253$ |
| Density in up/down state | — | $1.089055\ /\ 0.891045$ |
| Call value | $e^{-rT}p\times1=0.544776$ | $20\times p^*\times\frac{1}{22}=0.544776$ |

The stock measure shifts probability towards states where the numeraire is worth more. The payoffs do not change, and neither does the price.

### 10.2 Bayes' Rule for Conditional Expectations

> **Proposition.** For $X_T$ integrable under $\mathbb Q^h$,
> $$E^{\mathbb Q^h}[X_T\mid\mathcal F_t]=\frac{E^{\mathbb Q^g}[X_TL_T\mid\mathcal F_t]}{L_t}=\frac{E^{\mathbb Q^g}\big[X_T\,h_T/g_T\mid\mathcal F_t\big]}{h_t/g_t}$$

**Proof.** Let $Y_t=E^{\mathbb Q^g}[X_TL_T\mid\mathcal F_t]/L_t$, which is $\mathcal F_t$-measurable. We check the defining property of conditional expectation. For any event $A\in\mathcal F_t$:

$$\begin{aligned}
E^{\mathbb Q^h}[\mathbf 1_AY_t]&=E^{\mathbb Q^g}[\mathbf 1_AY_tL_t]&&(Y_t\mathbf 1_A\text{ is }\mathcal F_t\text{-measurable})\\
&=E^{\mathbb Q^g}\big[\mathbf 1_AE^{\mathbb Q^g}[X_TL_T\mid\mathcal F_t]\big]&&\text{(definition of }Y_t)\\
&=E^{\mathbb Q^g}[\mathbf 1_AX_TL_T]&&\text{(tower property)}\\
&=E^{\mathbb Q^h}[\mathbf 1_AX_T]&&\text{(definition of }\mathbb Q^h)
\end{aligned}$$

So $Y_t=E^{\mathbb Q^h}[X_T\mid\mathcal F_t]$. The constants $h_0,g_0$ cancel in the ratio. $\blacksquare$

**Corollary (price invariance at all times).** With $X_T=f_T/h_T$, $\;h_tE^{\mathbb Q^h}_t[f_T/h_T]=g_tE^{\mathbb Q^g}_t[f_T/g_T]=f_t$. All numeraires agree at every date, not only today.

### 10.3 The Fundamental Theorems of Asset Pricing

> **FTAP I.** For locally bounded price processes, the market satisfies **No Free Lunch with Vanishing Risk (NFLVR)** if and only if there exists a measure $\mathbb Q\sim\mathbb P$ under which discounted prices are **local** martingales.
>
> **FTAP II.** In an arbitrage-free market, the market is **complete** (every bounded claim can be replicated) if and only if the equivalent martingale measure is **unique**, for a given numeraire.

| Authors | Contribution |
|---|---|
| Harrison–Kreps (1979) | EMM for simple trading strategies; the link between no arbitrage and martingales |
| Harrison–Pliska (1981) | Finite discrete case; stochastic-integral framework; completeness and uniqueness |
| Delbaen–Schachermayer (1994, 1998) | General semimartingales; NFLVR; $\sigma$-martingales when jumps are unbounded |

**Precision points.** In continuous time plain "no arbitrage" is not enough, which is why NFLVR is needed. And the theorem delivers *local* (in general, $\sigma$-) martingales; true martingales require extra integrability.

**Easy direction of FTAP I (EMM $\Rightarrow$ no arbitrage).** Let $V$ be a self-financing portfolio with $V_0=0$ and $V/g$ bounded below. Under $\mathbb Q^g$, $V/g$ is a local martingale bounded below, hence a supermartingale, so $E^{\mathbb Q^g}[V_T/g_T]\le0$. If $V_T\ge0$ then $V_T=0$ almost surely under $\mathbb Q^g$, and also under $\mathbb P$, because the measures are equivalent. No arbitrage. $\blacksquare$

**The linear-algebra picture.** With $d$ risky assets, $n$ Brownian motions and exposure matrix $\boldsymbol\Sigma$ ($d\times n$), a market price of risk solves

$$\boldsymbol\Sigma\boldsymbol\lambda=\boldsymbol\mu-r\mathbf 1$$

| Situation | Meaning |
|---|---|
| No solution | Arbitrage exists |
| Unique solution (rank $n$) | Complete market, one EMM per numeraire |
| Many solutions (rank $<n$) | Incomplete market: a range of arbitrage-free prices; $\lambda$ is chosen by calibration |

This is Section 28.2 restated. Stochastic volatility with only the stock traded is the standard incomplete example: two Brownian motions, one risky asset. Trading one option restores completeness.

> **Do not confuse two kinds of "many measures."** Different *numeraires* give different measures but the *same* prices. Different EMMs for the *same* numeraire, in an incomplete market, give *different* prices for non-replicable claims.

### 10.4 $N(d_1)$ and $N(d_2)$ in Four Lines

$$\begin{aligned}
c_0&=\text{value of }S_T\mathbf 1_{\{S_T>K\}}\;-\;K\times\text{value of }\mathbf 1_{\{S_T>K\}}\\
\text{first term, numeraire }S:&\quad S_0E^{\mathbb Q^S}\!\left[\tfrac{S_T\mathbf 1_{\{S_T>K\}}}{S_T}\right]=S_0\,\mathbb Q^S(S_T>K)\\
\text{second term, numeraire }P:&\quad KP(0,T)E^{\mathbb Q^T}[\mathbf 1_{\{S_T>K\}}]=KP(0,T)\,\mathbb Q^T(S_T>K)\\
\Longrightarrow\quad c_0&=\boxed{S_0\,\mathbb Q^S(S_T>K)-KP(0,T)\,\mathbb Q^T(S_T>K)}
\end{aligned}$$

This **model-free** formula holds with stochastic volatility, jumps and stochastic rates. It is due to Geman, El Karoui and Rochet (1995) and underlies the "two probabilities" in the Heston model.

**Evaluating the probabilities in the lognormal case.** Let $F_t=S_t/P(t,T)$ have volatility $\sigma_F$.

- Under $\mathbb Q^T$, $F$ is a martingale: $\ln F_T\sim\phi\big(\ln F_0-\tfrac12\sigma_F^2T,\ \sigma_F^2T\big)$, so $\mathbb Q^T(F_T>K)=N(d_2)$.
- Moving $P\to S$, the numeraire ratio is $S/P=F$ itself. By (28.35) $F$'s growth rate rises by $\sigma_F^2$, so $\ln F_T\sim\phi\big(\ln F_0+\tfrac12\sigma_F^2T,\ \sigma_F^2T\big)$ and $\mathbb Q^S(F_T>K)=N(d_1)$.

**Check** ($S_0=K=100$, $r=5\%$, $\sigma=20\%$, $T=1$): $N(d_1)=0.636831$, $N(d_2)=0.559618$, and $c=63.6831-53.2325=\mathbf{10.4506}$. Simulating separately in the two worlds gives exercise frequencies of $0.6370$ and $0.5600$, and option values of $10.4531$ and $10.4516$.

> $N(d_2)$ is the risk-neutral probability of exercise. $N(d_1)$ is also a probability of exercise, but in the *stock* world. It coincides with delta here because the formula is homogeneous of degree one in $(S,K)$.

### 10.5 Quantos and Cross-Currency Measure Change

Let $X$ be the exchange rate in **USD per EUR**, and $S$ a EUR-denominated stock with yield $q$. A quanto pays a function of $S_T$ in USD at a fixed conversion rate.

**Step 1: known world.** Under $\mathbb Q^{\text{EUR}}$, $S$ grows at $r_{\text{EUR}}-q$.

**Step 2: express both numeraires in the same currency (EUR).**
- Old numeraire: $g=B_{\text{EUR}}$, with zero volatility.
- New numeraire: the USD money market account in EUR, $h=B_{\text{USD}}/X$.

**Step 3: numeraire ratio.** $w=\dfrac{B_{\text{USD}}}{X\,B_{\text{EUR}}}$, with volatility vector $-\boldsymbol\sigma_X$.

**Step 4: apply (28.35).** $\alpha_S=\boldsymbol\sigma_S\cdot(-\boldsymbol\sigma_X)$:

$$\boxed{\frac{dS}{S}=\big(r_{\text{EUR}}-q-\rho_{SX}\sigma_S\sigma_X\big)dt+\sigma_S\,dW^{\mathbb Q^{\text{USD}}}}$$

**Sign convention: this is where most errors occur.** The minus sign is correct for $X$ in *domestic per foreign* (USD per EUR). If the rate is quoted as EUR per USD, the correlation changes sign and the adjustment becomes $+\rho\sigma_S\sigma_{1/X}$. Always compute $w$ rather than memorizing a sign.

**Consistency check.** The USD price of the stock, $SX$, is a USD-traded asset. Under $\mathbb Q^{\text{USD}}$, $X$ grows at $r_{\text{USD}}-r_{\text{EUR}}$, so $SX$ grows at

$$(r_{\text{EUR}}-q-\rho\sigma_S\sigma_X)+(r_{\text{USD}}-r_{\text{EUR}})+\rho\sigma_S\sigma_X=r_{\text{USD}}-q\quad\checkmark$$

**Quanto forward:** $F^{\text{quanto}}=S_0e^{(r_{\text{EUR}}-q-\rho\sigma_S\sigma_X)T}$. A quanto call on one unit is $e^{-r_{\text{USD}}T}[F^{\text{quanto}}N(d_1)-KN(d_2)]$ with volatility $\sigma_S$.

**Numbers.** $S_0=100$, $r_{\text{EUR}}=2\%$, $r_{\text{USD}}=5\%$, $q=1\%$, $\sigma_S=25\%$, $\sigma_X=10\%$, $\rho=0.3$, $T=1$. The ordinary EUR forward is $101.0050$ and the quanto forward is $\mathbf{100.2503}$. Reweighting $\mathbb Q^{\text{EUR}}$ paths with the density $h_T g_0/(g_T h_0)$ gives $100.253\pm0.012$.

**Siegel's paradox resolved.** Under $\mathbb Q^{\text{USD}}$, $X$ grows at $r_{\text{USD}}-r_{\text{EUR}}$. Under $\mathbb Q^{\text{EUR}}$ it grows at $r_{\text{USD}}-r_{\text{EUR}}+\sigma_X^2$. The extra $\sigma_X^2$ is a change of numeraire, not an arbitrage. Chapter 30 develops these results.

### 10.6 Futures versus Forwards: Closing the Loop on Chapter 5

Chapter 5 showed that forward and futures prices are equal when interest rates are constant. We can now quantify the gap when they are not. Let $D=e^{-\int_0^Tr_s\,ds}$.

- Forward: $F_{\text{fwd}}(0,T)=E^{\mathbb Q^T}[S_T]=E^{\mathbb Q}\!\left[S_T\dfrac{D}{P(0,T)}\right]$, using $\dfrac{d\mathbb Q^T}{d\mathbb Q}=\dfrac{D}{P(0,T)}$
- Futures: $F_{\text{fut}}(0,T)=E^{\mathbb Q}[S_T]$ (with continuous marking to market)

Because $E^{\mathbb Q}[D/P(0,T)]=1$, the covariance identity $E[XY]=E[X]E[Y]+\text{Cov}(X,Y)$ gives

$$\boxed{F_{\text{fut}}(0,T)-F_{\text{fwd}}(0,T)=-\,\text{Cov}^{\mathbb Q}\!\left(S_T,\ \frac{e^{-\int_0^Tr_s\,ds}}{P(0,T)}\right)}$$

| Case | Covariance with the discount factor | Result |
|---|---|---|
| $S$ positively correlated with rates | Negative | Futures $>$ forward |
| $S$ negatively correlated with rates | Positive | Futures $<$ forward |
| Deterministic rates | Zero ($D$ is a constant) | Equal |

This is the Section 5.8 intuition: a long futures position earns gains when rates are high (reinvested well) and suffers losses when rates are low (financed cheaply).

**Continuous-time version.** Under $\mathbb Q$ the forward price grows at $-\boldsymbol\sigma_F\cdot\boldsymbol\sigma_P$ (Question 28.16). If that quantity is deterministic,

$$F_{\text{fut}}=F_{\text{fwd}}\exp\!\left(-\int_0^T\boldsymbol\sigma_F\cdot\boldsymbol\sigma_P\,dt\right)$$

**Numbers (Vasicek example of Section 7.3).** Forward $127.9826$; exponent $\int_0^5[\rho\sigma_S\sigma_rB+\sigma_r^2B^2]du=0.016140$; futures $\mathbf{130.0650}$; gap $\mathbf{+2.0824}$. The simulated value of $-\text{Cov}$ is $2.078$, which agrees within sampling error.

**A non-obvious point.** Even with $\rho=0$ the gap is positive because of the $\sigma_r^2B^2$ term. A stock's risk-neutral growth rate *is* $r$, so $S_T$ is positively related to the path of rates even when its instantaneous shocks are independent of them.

### 10.7 Caplets, Swaptions and the Road to the LIBOR Market Model

**Caplet under $\mathbb Q^{T_{k+1}}$.** The payoff $\tau_k\max(F_k(T_k)-R_K,0)$ is paid at $T_{k+1}$. $F_k$ is a martingale under $\mathbb Q^{T_{k+1}}$ by (28.22), so if it is lognormal,

$$\text{Caplet}=L\tau_kP(0,T_{k+1})\big[F_k(0)N(d_1)-R_KN(d_2)\big]$$

*Example.* Flat $4\%$ curve, $T_k=1$, $T_{k+1}=1.5$, $\sigma=20\%$, $R_K=4\%$, $L=\$1$ million. $F=4.0403\%$, $P(0,1.5)=0.941765$, $d_1=0.150083$, $d_2=-0.049917$, value $\approx\mathbf{\$1{,}605}$.

**Payer swaption under $\mathbb Q^A$.** At expiry the value is $L\,A(T)\max(s(T)-s_K,0)$. The random $A(T)$ cancels when we divide by the numeraire:

$$\text{Swaption}=LA(0)E_A\!\left[\frac{A(T)\max(s(T)-s_K,0)}{A(T)}\right]=LA(0)\big[s_0N(d_1)-s_KN(d_2)\big]$$

*Example.* The swap of Section 5.5, at the money, $\sigma=20\%$, $L=\$1$ million: $10^6\times2.662181\times0.040811\times[N(0.1)-N(-0.1)]\approx\mathbf{\$8{,}654}$.

**Moving a forward rate to a different forward measure.** $F_k$ is driftless only under $\mathbb Q^{T_{k+1}}$. Under $\mathbb Q^{T_k}$ the numeraire ratio is

$$w=\frac{P(t,T_k)}{P(t,T_{k+1})}=1+\tau_kF_k,\qquad\sigma_w=\frac{\tau_kF_k\sigma_k}{1+\tau_kF_k}$$

so by (28.35) $F_k$ grows at $\dfrac{\tau_kF_k\sigma_k^2}{1+\tau_kF_k}$. Chaining these ratios from $T_j$ to $T_{k+1}$ gives, for $j\le k$, the **LIBOR market model (BGM) drift** of Chapter 33:

$$\frac{dF_k}{F_k}=\sum_{i=j}^{k}\frac{\tau_iF_i\rho_{ik}\sigma_i\sigma_k}{1+\tau_iF_i}\,dt+\sigma_k\,dW_k^{\mathbb Q^{T_j}}$$

**Convexity check (rate paid in arrears, at $T_k$).** $F=5\%$, $\tau=0.5$, $\sigma=20\%$, $T_k=2$. Freezing $F$ in the drift gives growth of $0.0976\%$ per year and an adjusted rate of $5.0098\%$ ($+0.98$ bp). The exact value follows from the density $\frac{1+\tau F_T}{1+\tau F_0}$:

$$E^{\mathbb Q^{T_k}}[F_T]=\frac{F_0+\tau F_0^2e^{\sigma^2T}}{1+\tau F_0}=5.0102\%\quad(+1.02\text{ bp})$$

**A structural limitation.** Forward rates and swap rates cannot both be exactly lognormal, because a swap rate is approximately a weighted average of forward rates and a sum of lognormals is not lognormal. The Black caplet and Black swaption models are therefore mutually inconsistent in theory, though the discrepancy is small in practice.

### 10.8 Choosing the Numeraire: a Practitioner's Guide

1. **Payoff at one date $T$:** use $P(t,T)$.
2. **Payoff proportional to an annuity:** use $A(t)$.
3. **Payoff homogeneous of degree one in two assets:** use one of them.
4. **Path-dependent or American payoff in a short-rate model:** use the money market account.
5. **Simulating many forward rates:** use a discretely rebalanced bond account (the spot measure), which spreads the drift terms more evenly across maturities.
6. **Rare-event Monte Carlo:** a change of measure *is* importance sampling. Simulate under $\mathbb Q^h$ and weight by $d\mathbb Q^g/d\mathbb Q^h$. This changes the variance, never the mean.

---

## 11. Complete Worked Solutions to All Practice Questions (28.1–28.16)

Questions are paraphrased where the original wording is long. Numerical answers were verified in Python (Section 12).

### Question 28.1
**How is the market price of risk defined for a variable that is not the price of an investment asset?**

Take any traded security $f$ whose price depends only on the variable $\theta$ and $t$, with $df/f=\mu\,dt+\sigma\,dz$ and no income. Then

$$\lambda=\frac{\mu-r}{\sigma}$$

Section 28.1 shows that $\lambda$ is the same for every such security, so the definition does not depend on which $f$ is used. You may *not* use the growth rate and volatility of $\theta$ itself: $\theta$ is not held for investment, so no arbitrage argument forces its growth rate to equal $r+\lambda s$.

---

### Question 28.2
**The market price of risk for gold is zero. Storage costs are 1% per annum and $r=6\%$. What is the expected growth rate of the gold price?**

Gold is an investment asset. With a zero market price of risk, an investor holding gold must earn an expected **net** return of $r=6\%$. Storage consumes $1\%$ per year, so the price must grow at

$$6\%+1\%=\mathbf{7\%\ \text{per annum}}$$

*Formally:* storage cost is negative income, $q=-1\%$. Question 28.7 gives $\mu+q-r=\lambda\sigma=0$, so $\mu=r-q=7\%$.

---

### Question 28.3
**Two securities depend on the same market variable. Expected returns are 8% and 12%, the first has volatility 15%, and $r=4\%$. Find the volatility of the second.**

$$\lambda=\frac{0.08-0.04}{0.15}=0.26667,\qquad\sigma_2=\frac{0.12-0.04}{0.26667}=0.30$$

The second security has a volatility of **30% per annum**. Its excess return is twice as large, so its risk is twice as large.

---

### Question 28.4
**An oil exploration company depends on the oil price and the quantity of proven reserves in a small area of Texas. Is the market price of risk of the second variable positive, negative or zero?**

It is likely to be **zero**, or very close to it. Whether oil is found in one small area is a geological outcome that is almost uncorrelated with the return on the stock market. It is nonsystematic risk, which a well-diversified investor can remove, so no extra return is required (Section 28.2: $\lambda_i=0$ when $\theta_i$ is uncorrelated with the market).

The first variable, the price of oil, is different. Oil prices are linked to economic activity, so their market price of risk may well be non-zero.

---

### Question 28.5
**Deduce the differential equation for a derivative dependent on two non-dividend-paying traded securities, using a riskless portfolio.**

Let $dS_i=\mu_iS_i\,dt+\sigma_iS_i\,dz_i$ for $i=1,2$, with $dz_1dz_2=\rho\,dt$. Itô's lemma gives

$$df=\left[\frac{\partial f}{\partial t}+\sum_i\mu_iS_i\frac{\partial f}{\partial S_i}+\tfrac12\sigma_1^2S_1^2\frac{\partial^2f}{\partial S_1^2}+\tfrac12\sigma_2^2S_2^2\frac{\partial^2f}{\partial S_2^2}+\rho\sigma_1\sigma_2S_1S_2\frac{\partial^2f}{\partial S_1\partial S_2}\right]dt+\sum_i\sigma_iS_i\frac{\partial f}{\partial S_i}dz_i$$

**Portfolio:** short one derivative, long $\partial f/\partial S_1$ of security 1 and $\partial f/\partial S_2$ of security 2:

$$\Pi=-f+\frac{\partial f}{\partial S_1}S_1+\frac{\partial f}{\partial S_2}S_2$$

Holding the position over $\Delta t$, both the $\Delta z_i$ terms and the $\mu_i$ terms cancel:

$$\Delta\Pi=\left[-\frac{\partial f}{\partial t}-\tfrac12\sigma_1^2S_1^2\frac{\partial^2f}{\partial S_1^2}-\tfrac12\sigma_2^2S_2^2\frac{\partial^2f}{\partial S_2^2}-\rho\sigma_1\sigma_2S_1S_2\frac{\partial^2f}{\partial S_1\partial S_2}\right]\Delta t$$

The portfolio is riskless, so $\Delta\Pi=r\Pi\Delta t$. Rearranging:

$$\boxed{\frac{\partial f}{\partial t}+rS_1\frac{\partial f}{\partial S_1}+rS_2\frac{\partial f}{\partial S_2}+\tfrac12\sigma_1^2S_1^2\frac{\partial^2f}{\partial S_1^2}+\tfrac12\sigma_2^2S_2^2\frac{\partial^2f}{\partial S_2^2}+\rho\sigma_1\sigma_2S_1S_2\frac{\partial^2f}{\partial S_1\partial S_2}=rf}$$

*Check:* $f=S_1$ and $f=S_2$ satisfy the equation, and the toolkit confirms symbolically that Margrabe's formula does too. This is the PDE of Section 3.6 with $m_i-\lambda_is_i=r$.

---

### Question 28.6
**An interest rate follows $dx=a(x_0-x)\,dt+c\sqrt x\,dz$ with market price of risk $\lambda$. What is the process in the traditional risk-neutral world?**

The proportional volatility of $x$ is $c\sqrt x/x=c/\sqrt x$. Moving from the real world to the traditional risk-neutral world reduces the *growth rate* by $\lambda c/\sqrt x$, which reduces the *drift* by $x\cdot\lambda c/\sqrt x=\lambda c\sqrt x$. The volatility is unchanged:

$$\boxed{dx=\big[a(x_0-x)-\lambda c\sqrt x\big]dt+c\sqrt x\,dz}$$

**Comments.**
- For interest rates $\lambda$ is usually negative, so the risk-neutral drift is *higher* than the real-world drift (Question 28.9).
- In the Cox–Ingersoll–Ross model the market price of risk is specified as $\lambda=\ell\sqrt x$. The drift then becomes $ax_0-(a+c\ell)x$, which keeps the mean-reverting square-root form.

*Numerical check* ($a=0.3$, $x_0=5\%$, $c=0.1$, $\lambda=-0.4$, initial $x=4\%$, 2 years, 400 time steps): reweighting real-world paths by the Girsanov density gives a mean of $5.770\%\pm0.011\%$, while direct simulation of the process above gives $5.775\%\pm0.004\%$. The real-world mean is $4.451\%$.

---

### Question 28.7
**Prove that when $f$ provides income at rate $q$, equation (28.9) becomes $\mu+q-r=\lambda\sigma$.**

Let $f^*$ be the value of a position that starts with one unit of $f$ and reinvests all income in $f$. The number of units grows at rate $q$, so $f^*=fe^{qt}$ for constant $q$ (or $fe^{\int_0^tq\,ds}$ in general). By Itô's lemma,

$$df^*=e^{qt}df+qe^{qt}f\,dt=(\mu+q)f^*\,dt+\sigma f^*\,dz$$

$f^*$ provides no income, has expected return $\mu+q$ and has the same $\sigma$. Equation (28.9) applies to $f^*$:

$$(\mu+q)-r=\lambda\sigma\qquad\blacksquare$$

$\mu$ is only the capital-gains part of the return. The *total* expected return $\mu+q$ is what compensates for risk.

---

### Question 28.8
**Show that when $f$ and $g$ provide income at rates $q_f$ and $q_g$, equation (28.15) becomes $f_0=g_0e^{(q_f-q_g)T}E_g(f_T/g_T)$.**

Define the reinvested securities $f^*=fe^{q_ft}$ and $g^*=ge^{q_gt}$. Both are traded and provide no income, so (28.15) applies to them:

$$f_0^*=g_0^*\,E_g\!\left(\frac{f_T^*}{g_T^*}\right)$$

The volatility of $g^*$ equals that of $g$, so "the world defined by $g^*$" and "the world defined by $g$" (market price of risk $\sigma_g$) are the same. Substitute $f_0^*=f_0$, $g_0^*=g_0$, $f_T^*=f_Te^{q_fT}$ and $g_T^*=g_Te^{q_gT}$:

$$f_0=g_0E_g\!\left(\frac{f_Te^{q_fT}}{g_Te^{q_gT}}\right)=g_0e^{(q_f-q_g)T}E_g\!\left(\frac{f_T}{g_T}\right)\qquad\blacksquare$$

---

### Question 28.9
**"The expected future value of an interest rate in a risk-neutral world is greater than it is in the real world." What does this imply about the market price of risk for (a) an interest rate and (b) a bond price? Is the statement likely to be true?**

Moving from the real world to the traditional risk-neutral world changes the growth rate of a variable by $-\lambda s$, where $s>0$ is its volatility.

**(a) Interest rate.** The growth rate *rises*, so $-\lambda s>0$ and $\lambda$ is **negative**.

**(b) Bond price.** Bond prices move inversely to rates. If the rate's shock is $dz$, the bond's shock is $-dz$, so the market price of risk of the bond price is the negative of that of the rate: **positive**. Equivalently, bonds have a real-world expected return above $r$.

**Is it likely to be true? Yes.**
- When interest rates rise, stock prices tend to fall, so rates are negatively correlated with the market. By the CAPM argument of Section 28.2 their market price of risk is negative.
- Empirically, long-term bonds have on average earned a premium over short-term rates (the term premium), which is consistent with (b).

The premium is not guaranteed to be positive at all times. When bonds act as a strong hedge for equities, it can shrink or turn negative.

---

### Question 28.10
**$S$ is an investment asset providing income at rate $q$, measured in currency A, with real-world process $dS=\mu_SS\,dt+\sigma_SS\,dz$. Give the process and the market price of risk in four worlds.**

**Definitions**
- $r_A$, $r_B$: instantaneous risk-free rates in currencies A and B
- $X$: value of one unit of B measured in A; volatility $\sigma_X$, correlation with $S$ of $\rho_{SX}$
- $P_A(t,T)$: zero-coupon currency A bond; volatility $\sigma_{P_A}$, correlation with $S$ of $\rho_{SA}$
- $P_B(t,T)$: zero-coupon currency B bond, in currency B; volatility $\sigma_{P_B}$, correlation with $S$ of $\rho_{SB}$

For reference, Question 28.7 gives the real-world market price of risk as $\lambda=(\mu_S+q-r_A)/\sigma_S$. In any world, the growth rate is $r_A-q+\lambda\sigma_S$, where $\lambda$ is that world's market price of $dz$ risk. When the numeraire is driven by other Wiener processes too, that $\lambda$ is the component of the numeraire's volatility along $dz$, namely $\rho\sigma_{\text{numeraire}}$.

**(a) Traditional risk-neutral world for A.** The numeraire is A's money market account, with zero volatility:

$$dS=(r_A-q)S\,dt+\sigma_SS\,dz,\qquad\lambda=0$$

**(b) Traditional risk-neutral world for B.** The numeraire, measured in A, is $X\times B_B$, with volatility $\sigma_X$:

$$dS=(r_A-q+\rho_{SX}\sigma_S\sigma_X)S\,dt+\sigma_SS\,dz,\qquad\lambda=\rho_{SX}\sigma_X$$

**(c) Numeraire $P_A(t,T)$.**

$$dS=(r_A-q+\rho_{SA}\sigma_S\sigma_{P_A})S\,dt+\sigma_SS\,dz,\qquad\lambda=\rho_{SA}\sigma_{P_A}$$

**(d) Numeraire $P_B(t,T)$.** Measured in A the numeraire is $h=X\,P_B(t,T)$. Volatility vectors of a product add, so its covariance with $S$ is the sum of two terms:

$$dS=(r_A-q+\rho_{SX}\sigma_S\sigma_X+\rho_{SB}\sigma_S\sigma_{P_B})S\,dt+\sigma_SS\,dz,\qquad\lambda=\rho_{SX}\sigma_X+\rho_{SB}\sigma_{P_B}$$

Equivalently, $\lambda=\rho_{Sh}\sigma_h$, with $\sigma_h$ the volatility of $XP_B$.

**Sign convention.** If the exchange rate is instead defined as units of B per unit of A, $\rho_{SX}$ changes sign. That is why the quanto adjustment of Section 10.5 carries a minus sign: there $S$ is a *foreign* asset viewed from the *domestic* world, with $X$ in domestic per foreign.

---

### Question 28.11
**Explain the difference between the way a forward interest rate is defined and the way forward values of stock prices, commodity prices and exchange rates are defined.**

| | Stock, commodity, exchange rate | Interest rate |
|---|---|---|
| Contract | Pays $\theta_T-K$ | FRA pays $R-K$ (times principal and accrual) |
| Variable applies to | Time $T$ | Period $[T,T^*]$ |
| Payment date | $T$, **the same date** | $T^*$, **the end of the period** |
| Forward value | $K$ that makes the contract worth zero | $K$ that makes the FRA worth zero |
| Martingale world | Numeraire $P(t,T)$: $F=E_T(\theta_T)$ | Numeraire $P(t,T^*)$: $F=E_{T^*}(R)$ |

Both are rates that make a contract worth zero today. The difference is **timing**: the forward value of an ordinary variable refers to a contract settled when the variable is observed, whereas a forward interest rate refers to a payment made one accrual period *after* the start of the period to which the rate applies. If a contract paid $R-K$ at time $T$ instead, the break-even $K$ would differ from the forward rate by a convexity adjustment (Section 10.7).

---

### Question 28.12
**Prove that $f/g$ is a martingale for $\lambda_i=\sigma_{g,i}$ in the $n$-factor case with uncorrelated $dz_i$.**

By the multi-factor Itô lemma (14A.11), with the $dz_i$ uncorrelated,

$$d\ln f=\Big[r+\sum_i\Big(\lambda_i\sigma_{f,i}-\tfrac12\sigma_{f,i}^2\Big)\Big]dt+\sum_i\sigma_{f,i}\,dz_i$$
$$d\ln g=\Big[r+\sum_i\Big(\lambda_i\sigma_{g,i}-\tfrac12\sigma_{g,i}^2\Big)\Big]dt+\sum_i\sigma_{g,i}\,dz_i$$

Subtract and set $\lambda_i=\sigma_{g,i}$:

$$d\ln\frac fg=\sum_i\Big(\sigma_{g,i}\sigma_{f,i}-\tfrac12\sigma_{f,i}^2-\tfrac12\sigma_{g,i}^2\Big)dt+\sum_i(\sigma_{f,i}-\sigma_{g,i})dz_i=-\tfrac12\sum_i(\sigma_{f,i}-\sigma_{g,i})^2dt+\sum_i(\sigma_{f,i}-\sigma_{g,i})dz_i$$

Let $Y=\ln(f/g)$, so $f/g=e^Y$. Itô gives $d(e^Y)=e^Y\big[dY+\tfrac12(dY)^2\big]$, where $(dY)^2=\sum_i(\sigma_{f,i}-\sigma_{g,i})^2dt$ because the $dz_i$ are uncorrelated. The drift terms cancel:

$$d\Big(\frac fg\Big)=\frac fg\sum_{i=1}^n(\sigma_{f,i}-\sigma_{g,i})\,dz_i$$

Zero drift, so $f/g$ is a martingale. $\blacksquare$

---

### Question 28.13
**Show that when $w=h/g$, the $i$-th component of the volatility of $w$ is $\sigma_{h,i}-\sigma_{g,i}$.**

Let $\mu_h,\mu_g$ be the growth rates of $h$ and $g$ in whatever world we are in. With independent $dz_i$, Itô gives

$$d\ln h=\Big(\mu_h-\tfrac12\sum_i\sigma_{h,i}^2\Big)dt+\sum_i\sigma_{h,i}\,dz_i,\qquad d\ln g=\Big(\mu_g-\tfrac12\sum_i\sigma_{g,i}^2\Big)dt+\sum_i\sigma_{g,i}\,dz_i$$

Since $\ln w=\ln h-\ln g$,

$$d\ln w=(\cdots)\,dt+\sum_i(\sigma_{h,i}-\sigma_{g,i})\,dz_i$$

Going from $\ln w$ to $w$ changes only the drift, so

$$\frac{dw}w=(\cdots)\,dt+\sum_i(\sigma_{h,i}-\sigma_{g,i})\,dz_i\quad\Longrightarrow\quad\sigma_{w,i}=\sigma_{h,i}-\sigma_{g,i}\qquad\blacksquare$$

**Corollary (used in Section 28.7).** The total volatility satisfies

$$\sigma_w^2=\sum_i(\sigma_{h,i}-\sigma_{g,i})^2=\sigma_h^2+\sigma_g^2-2\sum_i\sigma_{h,i}\sigma_{g,i}=\sigma_h^2+\sigma_g^2-2\rho\sigma_h\sigma_g$$

---

### Question 28.14
**"If $X$ is the expected value of a variable, $X$ follows a martingale." Explain.**

Let $X_t=E_t[Y]$ be the expectation, formed at time $t$, of a variable $Y$ that will be observed at a fixed future time. For $u>t$, the law of iterated expectations gives

$$E_t[X_u]=E_t\big[E_u[Y]\big]=E_t[Y]=X_t$$

so $X$ has zero drift. In words: your current forecast already contains everything you know. If you *expected* tomorrow's forecast to be higher, you should raise today's forecast now. Forecasts change only because of news, and news is by definition unpredictable.

**Two qualifications.** The expectations must all be taken under the *same* measure, and $Y$ must be a *fixed* target. A rolling forecast such as "the expected stock price one year from now" changes its target each day and is not generally a martingale.

**Connection to the chapter.** Futures prices are the expected values of $S_T$ under $\mathbb Q$, and forward prices the expected values under $\mathbb Q^T$. That is why each is a martingale in its own world.

---

### Question 28.15
**The bond follows $dP(t,T)=\mu_PP\,dt+\sigma_PP\,dz$ and the derivative $df=\mu_ff\,dt+\sigma_ff\,dz$. There is one source of uncertainty, and $f$ provides no income.**

**(a) Forward price of $f$ for maturity $T$.** Buying $f$ now and financing it with bonds maturing at $T$ replicates the forward contract, so

$$F=\frac{f}{P(t,T)}$$

**(b) Process for $F$ in the world defined by $P(t,T)$.** $F$ is a relative price with the numeraire in its denominator, so it is a martingale by (28.14):

$$\boxed{dF=(\sigma_f-\sigma_P)F\,dz}$$

**(c) Process for $F$ in the traditional risk-neutral world.** Move from $g=P(t,T)$ to $h=B$, the money market account. The volatility of $w=B/P$ is $0-\sigma_P=-\sigma_P$. The growth rate of $F$ rises by $(\sigma_f-\sigma_P)(-\sigma_P)$:

$$\boxed{dF=\sigma_P(\sigma_P-\sigma_f)F\,dt+(\sigma_f-\sigma_P)F\,dz}$$

*Direct check with Itô:* in this world $f$ and $P$ both grow at $r$, so $d(f/P)$ has growth rate $r-r+\sigma_P^2-\sigma_f\sigma_P=\sigma_P(\sigma_P-\sigma_f)$. ✓

**(d) Process for $f$ in the world defined by $P(t,T^*)$, with volatility $\sigma_P^*$.** The market price of risk is $\sigma_P^*$, so by (28.10)

$$\boxed{df=(r+\sigma_P^*\sigma_f)f\,dt+\sigma_ff\,dz}$$

*Extension: the forward price $F$ in this same world.* Moving from $P(t,T)$ to $P(t,T^*)$, the numeraire ratio has volatility $\sigma_P^*-\sigma_P$, so

$$dF=(\sigma_P^*-\sigma_P)(\sigma_f-\sigma_P)F\,dt+(\sigma_f-\sigma_P)F\,dz$$

This is zero-drift when $T^*=T$, as it should be. It is the timing adjustment of Chapter 30.

**Illustration** ($r=3\%$, $\sigma_f=0.25$, $\sigma_P=-0.04$, $\sigma_P^*=-0.07$, with $dz$ the shock to interest rates so that bond exposures are negative):

| Part | Growth rate | Coefficient of $dz$ |
|---|---:|---:|
| (b) $F$ in the $P(t,T)$ world | $0$ | $0.29$ |
| (c) $F$ in the traditional risk-neutral world | $+0.0116$ | $0.29$ |
| (d) $f$ in the $P(t,T^*)$ world | $0.0125$ | $0.25$ |
| (d, extension) $F$ in the $P(t,T^*)$ world | $-0.0087$ | $0.29$ |

---

### Question 28.16
**Consider a variable that is not an interest rate.**

**(a) In what world is the futures price a martingale?** The **traditional risk-neutral world** (money market account numeraire). A futures contract costs nothing to enter and is settled continuously, so its expected gain must be zero in the world where the market price of risk is zero.

**(b) In what world is the forward price a martingale?** The world defined by the numeraire **$P(t,T)$**, where $T$ is the maturity of the forward contract.

**(c) Difference between the drifts in the traditional risk-neutral world.** Let $G$ be the futures price and $F$ the forward price. Let $\sigma_F$ be the volatility of $F$, $\sigma_P$ the volatility of $P(t,T)$, and $\rho$ the instantaneous correlation between $F$ and $P(t,T)$.

- The futures price has zero drift.
- $F$ has zero drift in the $P(t,T)$ world. Moving to the money market numeraire, $w=B/P(t,T)$ has volatility $\sigma_P$ and correlation $-\rho$ with $F$. The growth rate of $F$ becomes $-\rho\sigma_F\sigma_P$.

$$\boxed{\text{growth rate of futures}-\text{growth rate of forward}=0-(-\rho\sigma_F\sigma_P)=\rho\,\sigma_F\sigma_P}$$

In terms of absolute drift the difference is $\rho\sigma_F\sigma_PF$.

**(d) Consistency with Section 5.8.** Section 5.8 says that when the asset price is strongly positively correlated with interest rates, the futures price tends to exceed the forward price.

1. Bond prices fall when rates rise. If the variable is positively correlated with rates, then $\rho<0$.
2. By (c), the forward price then has a **positive** drift, $-\rho\sigma_F\sigma_P>0$, in the traditional risk-neutral world, while the futures price has none.
3. Both prices must equal the spot price at $T$. So in that world the futures price today equals $\hat E(S_T)$, while the forward price must *climb* on average to reach the same expected value.
4. Hence the forward price starts lower: **futures $>$ forward**. ✓

With negative correlation, $\rho>0$, every inequality reverses and futures $<$ forward. If rates are deterministic, $\sigma_P$ and rate covariances vanish and the two prices are equal.

*Numerical confirmation* from Section 10.6: the five-year forward is $127.98$, the futures price is $130.06$, and the correlation between the stock and rates is $+0.3$.

---

## 12. Python Toolkit

Self-contained script (NumPy, SciPy, SymPy) that reproduces the numbers in this guide and checks the symbolic identities.

```python
import numpy as np, sympy as sp
from scipy.stats import norm
from scipy.integrate import quad
N = norm.cdf

def black(F, K, sd):
    """Undiscounted Black call; sd = sigma * sqrt(T)."""
    d1 = np.log(F / K) / sd + sd / 2
    return F * N(d1) - K * N(d1 - sd)

def margrabe(U, V, sU, sV, rho, T, qU=0., qV=0.):
    """Option to give up U and receive V: payoff max(V_T - U_T, 0)."""
    sh = np.sqrt(sU**2 + sV**2 - 2 * rho * sU * sV)
    return black(V * np.exp(-qV * T), U * np.exp(-qU * T), sh * np.sqrt(T))

def vasicek_stock(S, K, T, sS, r0, a, b, sr, rho):
    """P(0,T), forward, futures, average forward vol, call."""
    B = lambda u: (1 - np.exp(-a * u)) / a
    I = lambda h: quad(h, 0, T)[0]
    P = np.exp(-(b * T + (r0 - b) * B(T)) + .5 * I(lambda u: (sr * B(u))**2))
    F = S / P
    var = I(lambda u: sS**2 + 2 * rho * sS * sr * B(u) + (sr * B(u))**2)
    fut = F * np.exp(I(lambda u: rho * sS * sr * B(u) + (sr * B(u))**2))
    return P, F, fut, np.sqrt(var / T), P * black(F, K, np.sqrt(var))

def near(x, y, tol): assert abs(x - y) <= tol, (x, y)

def numeric_checks():
    near((.12 - .08) / .2, .2, 1e-12)                        # Example 28.1
    near(.06 + (.03 - .06) / .2 * .3, .015, 1e-12)           # Example 28.2
    near(.2*.05 - .1*.1 + .4*.15, .06, 1e-12)                # Example 28.3
    near(.08 / (.04 / .15), .30, 1e-12)                      # Question 28.3
    near(np.exp(-.05) * black(100 * np.exp(.05), 100, .2), 10.4506, 1e-4)
    near(margrabe(95, 100, .2, .3, .5, 1), 12.9523, 1e-4)
    near(margrabe(95, 100, .2, .3, .5, 1, .01, .02), 12.2120, 1e-4)
    out = vasicek_stock(100, 130, 5, .2, .05, .1, .05, .015, .3)
    for x, y in zip(out, [.781356, 127.9826, 130.0650, .212475, 18.1472]): near(x, y, 1e-4)
    # one-step tree: money market versus stock numeraire
    u, d, D = 1.1, .9, np.exp(-.04 * .25)
    p = (1 / D - d) / (u - d); ps = p * u * D
    near(D * p, 20 * ps / 22, 1e-12); near(D * p, .544776, 1e-6)
    # caplet, swaption, in-arrears convexity
    z = lambda t: np.exp(-.04 * t)
    F = (z(1) / z(1.5) - 1) / .5
    near(1e6 * .5 * z(1.5) * black(F, .04, .2), 1604.58, .01)
    A = z(2) + z(3) + z(4); s0 = (z(1) - z(4)) / A
    near(s0, np.exp(.04) - 1, 1e-12); near(1e6 * A * black(s0, s0, .2), 8654.24, .01)
    near((.05 + .5 * .05**2 * np.exp(.08)) / 1.025, .050102, 1e-6)
    near(100 * np.exp(.02 - .01 - .3 * .25 * .1), 100.2503, 1e-4)     # quanto

def monte_carlo_checks(n=1_000_000, seed=28):
    rng = np.random.default_rng(seed)
    z1, e = rng.standard_normal((2, n))
    def ok(x, target): assert abs(x.mean() - target) < 4 * x.std() / np.sqrt(n), (x.mean(), target)
    # BSM call and exercise probabilities in the two worlds
    SQ, SS = 100 * np.exp(.03 + .2 * z1), 100 * np.exp(.07 + .2 * z1)
    ok(np.exp(-.05) * np.maximum(SQ - 100, 0), 10.4506)
    ok(100 * np.maximum(SS - 100, 0) / SS, 10.4506)
    ok((SQ > 100) * 1., N(.15)); ok((SS > 100) * 1., N(.35))
    ok((SQ > 100) * SQ * np.exp(-.05) / 100, N(.35))         # Radon-Nikodym reweighting
    # Margrabe: the answer does not depend on r
    z2 = .5 * z1 + np.sqrt(.75) * e
    for r in (0., .08):
        U = 95 * np.exp(r - .02 + .2 * z1); V = 100 * np.exp(r - .045 + .3 * z2)
        ok(np.exp(-r) * np.maximum(V - U, 0), 12.9523)
    # Quanto: simulate in the EUR world, reweight to the USD world
    z2 = .3 * z1 + np.sqrt(1 - .09) * e
    S = 100 * np.exp(.02 - .01 - .25**2 / 2 + .25 * z1)
    X_ratio = np.exp(.05 - .02 + .1**2 / 2 + .1 * z2)        # X_T / X_0 under Q^EUR
    L = np.exp(.05 - .02) / X_ratio
    ok(L, 1.); ok(L * S, 100.2503)

def symbolic_checks():
    t, th, r, m, s, lam = sp.symbols('t theta r m s lambda')
    f = sp.Function('f')(th, t)
    mu_f = f.diff(t) + m*th*f.diff(th) + s**2*th**2*f.diff(th, 2)/2
    pde = f.diff(t) + (m - lam*s)*th*f.diff(th) + s**2*th**2*f.diff(th, 2)/2 - r*f
    assert sp.simplify(mu_f - r*f - lam*s*th*f.diff(th) - pde) == 0      # Section 2.5

    # growth rate of f/g in a world with market prices of risk l1, l2 (two factors)
    F, G = sp.symbols('F G', positive=True)
    f1, f2, g1, g2, l1, l2 = sp.symbols('f1 f2 g1 g2 l1 l2')
    R = F / G
    drift = (R.diff(F)*F*(r + l1*f1 + l2*f2) + R.diff(G)*G*(r + l1*g1 + l2*g2)
             + R.diff(F, F)*F**2*(f1**2 + f2**2)/2 + R.diff(G, G)*G**2*(g1**2 + g2**2)/2
             + R.diff(F, G)*F*G*(f1*g1 + f2*g2)) / R
    assert sp.simplify(drift.subs({l1: g1, l2: g2})) == 0                # Question 28.12
    assert sp.simplify(drift.subs({l1: 0, l2: 0, f2: 0, g2: 0}) - g1*(g1 - f1)) == 0   # 28.15(c)
    h1 = sp.Symbol('h1')
    assert sp.simplify(drift.subs({l1: h1, l2: 0, f2: 0, g2: 0}) - (h1 - g1)*(f1 - g1)) == 0

    # Margrabe satisfies the two-asset PDE of Question 28.5
    U, V, tau, a, b = sp.symbols('U V tau a b', positive=True); rho = sp.Symbol('rho')
    sh = sp.sqrt(a**2 + b**2 - 2*rho*a*b)
    Phi = lambda x: (1 + sp.erf(x / sp.sqrt(2))) / 2
    d1 = sp.log(V/U)/(sh*sp.sqrt(tau)) + sh*sp.sqrt(tau)/2
    c = V*Phi(d1) - U*Phi(d1 - sh*sp.sqrt(tau))
    lhs = (-c.diff(tau) + r*U*c.diff(U) + r*V*c.diff(V) + a**2*U**2*c.diff(U, 2)/2
           + b**2*V**2*c.diff(V, 2)/2 + rho*a*b*U*V*c.diff(U, V) - r*c)
    val = lhs.subs({U: 95, V: 100, tau: 1, a: .2, b: .3, rho: .5, r: .05})
    assert abs(float(val)) < 1e-10

if __name__ == "__main__":
    numeric_checks(); monte_carlo_checks(); symbolic_checks()
    print("All checks passed")
```

---

## 13. Formula Sheet, Pitfalls & Mastery Checklist

### 13.1 Formula Sheet

| Topic | Formula |
|---|---|
| Market price of risk | $\lambda=(\mu-r)/\sigma$; with income, $(\mu+q-r)/\sigma$ |
| Several factors | $\mu-r=\sum_i\lambda_i\sigma_i$ |
| Pricing PDE | $f_t+(m-\lambda s)\theta f_\theta+\tfrac12s^2\theta^2f_{\theta\theta}=rf$ |
| World of numeraire $g$ | $\lambda_i=\sigma_{g,i}$ |
| Relative price process | $d(f/g)=(f/g)\sum_i(\sigma_{f,i}-\sigma_{g,i})dz_i$ |
| Master valuation | $f_0=g_0E_g[f_T/g_T]$ |
| With income | $f_0=g_0e^{(q_f-q_g)T}E_g[f_T/g_T]$ |
| Money market | $f_0=\hat E[e^{-\bar rT}f_T]$ |
| Zero-coupon bond | $f_0=P(0,T)E_T[f_T]$, $\;F=E_T[\theta_T]$ |
| Forward rate | $F(t)=E_{T^*}[R]$ |
| Annuity | $s(t)=E_A[s(T)]$ |
| Black | $c=P(0,T)[F_0N(d_1)-KN(d_2)]$ |
| Margrabe | $e^{-q_VT}V_0N(d_1)-e^{-q_UT}U_0N(d_2)$ |
| Change of numeraire | $\alpha_v=\rho\sigma_v\sigma_w$, $\;w=h/g$ |
| Radon–Nikodym | $d\mathbb Q^h/d\mathbb Q^g=(h_T/h_0)/(g_T/g_0)$ |
| Two-measure call | $S_0\mathbb Q^S(S_T>K)-KP(0,T)\mathbb Q^T(S_T>K)$ |
| Quanto drift ($X$ = domestic per foreign) | $r_f-q-\rho\sigma_S\sigma_X$ |
| Futures minus forward | $-\text{Cov}^{\mathbb Q}\big(S_T,D/P(0,T)\big)$ |

### 13.2 Common Pitfalls
1. **Applying $(m-r)/s=\lambda$ to a non-investment variable** such as oil, an interest rate or temperature.
2. **Dropping the sign of $\sigma$.** A bond's exposure to rate shocks is negative.
3. **Discounting at $P(0,T)$ while taking expectations in the traditional risk-neutral world.** The two do not match when rates are stochastic.
4. **Using a numeraire that is not a traded price**, such as a swap rate or a futures price, or one that pays income without reinvesting it.
5. **Using $P(t,T)$ rather than $P(t,T^*)$** for a forward rate on $[T,T^*]$.
6. **Putting the futures price or the spot volatility into Black's model.** It needs the forward price and forward volatility.
7. **Inverting the numeraire ratio.** It is new over old.
8. **Memorizing the quanto sign** without checking the quote convention.
9. **Thinking a change of numeraire changes the price.** It changes probabilities and drifts, never the value today.
10. **Changing volatilities in a measure change.** Only drifts move.

### 13.3 Mastery Checklist
Before moving to **Chapter 29 (Interest Rate Derivatives: The Standard Market Models)**, make sure you can do each of these without notes:

- [ ] Build the riskless portfolio of two derivatives and derive $\lambda$.
- [ ] Derive the pricing PDE, and say when $\lambda$ drops out of it.
- [ ] Explain why a negative $\lambda_i\sigma_i$ lowers the required return.
- [ ] Prove the equivalent martingale measure result in one factor and in $n$ factors.
- [ ] State the three requirements for a valid numeraire.
- [ ] Explain why discounting is inside the expectation for one numeraire and outside for another.
- [ ] Say in which world forward prices, futures prices, forward rates and swap rates are martingales.
- [ ] Derive Black's model with stochastic rates and state exactly what it assumes.
- [ ] Derive Margrabe's formula with either asset as numeraire, and explain why $r$ is absent.
- [ ] Apply $\alpha_v=\rho\sigma_v\sigma_w$ to a quanto and to a change of bond maturity.
- [ ] Write down a Radon–Nikodym derivative from two numeraires and prove Bayes' rule.
- [ ] State both fundamental theorems, and distinguish many numeraires from many EMMs.
- [ ] Interpret $N(d_1)$ and $N(d_2)$ as exercise probabilities in two worlds.
- [ ] Explain, with drifts, why futures exceed forwards when the asset is positively correlated with rates.
