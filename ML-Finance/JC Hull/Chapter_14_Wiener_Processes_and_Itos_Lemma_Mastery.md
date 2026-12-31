# Chapter 14: Wiener Processes and Itô's Lemma — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 14 (pp. 316–337)

> **Chapter Thesis:** Stock prices are modeled as **geometric Brownian motion**, $dS = \mu S\,dt + \sigma S\,dz$, where $dz$ is a Wiener process whose moves have size $\sqrt{dt}$, not $dt$. Because $(dz)^2 = dt$ does not vanish, ordinary calculus fails and must be replaced by **Itô's lemma**, which adds a term $\tfrac12 b^2\,\partial^2G/\partial x^2$ to the drift. Two consequences drive the rest of the book: $S_T$ is **lognormal**, and a derivative and its underlying are driven by the **same $dz$**, so the risk can be hedged away.

---

## Table of Contents

1. [Big-Picture Foundations & Chapter Roadmap](#1-big-picture-foundations--chapter-roadmap)
2. [Section 14.1 — The Markov Property](#2-section-141--the-markov-property)
3. [Section 14.2 — Continuous-Time Stochastic Processes](#3-section-142--continuous-time-stochastic-processes)
4. [Section 14.3 — The Process for a Stock Price](#4-section-143--the-process-for-a-stock-price)
5. [Section 14.4 — The Parameters](#5-section-144--the-parameters)
6. [Section 14.5 — Correlated Processes](#6-section-145--correlated-processes)
7. [Section 14.6 — Itô's Lemma](#7-section-146--itôs-lemma)
8. [Section 14.7 — The Lognormal Property](#8-section-147--the-lognormal-property)
9. [Section 14.8 — Fractional Brownian Motion](#9-section-148--fractional-brownian-motion)
10. [Appendix — Deriving Itô's Lemma](#10-appendix--deriving-itôs-lemma)
11. [Advanced Quantitative Extensions](#11-advanced-quantitative-extensions)
12. [Complete Worked Solutions to All Practice Questions (14.1–14.15)](#12-complete-worked-solutions-to-all-practice-questions-1411415)
13. [Python Verification Toolkit](#13-python-verification-toolkit)
14. [Mastery Checklist & Common Mistakes](#14-mastery-checklist--common-mistakes)

---

## 1. Big-Picture Foundations & Chapter Roadmap

### 1.1 Classifying Stochastic Processes
A variable whose value changes over time in an uncertain way follows a **stochastic process**. There are two independent classifications:

| | Discrete variable (only certain values) | Continuous variable (any value in a range) |
|---|---|---|
| **Discrete time** (changes at fixed dates) | Binomial tree (Chapter 13) | Monthly simulation with normal shocks |
| **Continuous time** (changes at any time) | Poisson jump counts | **Wiener and Itô processes (this chapter)** |

Real stock prices are observed in multiples of a cent and only while the exchange is open. The continuous-variable, continuous-time process is therefore an approximation, but a very useful one.

### 1.2 The Ladder of Processes
Each process generalizes the one above it.

| Process | Equation | Drift rate | Variance rate | Distribution of the change over $T$ |
|---|---|---|---|---|
| Wiener | $dz$ | $0$ | $1$ | $\phi(0, T)$ |
| Generalized Wiener | $dx = a\,dt + b\,dz$ | $a$ | $b^2$ | $\phi(aT, b^2T)$ |
| Itô | $dx = a(x,t)\,dt + b(x,t)\,dz$ | $a(x,t)$ | $b(x,t)^2$ | Generally **not** normal |
| Geometric Brownian motion (GBM) | $dS = \mu S\,dt + \sigma S\,dz$ | $\mu S$ | $\sigma^2S^2$ | $S_T$ is **lognormal** |

**Notation:** Hull's $\phi(m, v)$ is a normal distribution with mean $m$ and **variance** $v$, not standard deviation.

### 1.3 The Chapter on One Page

| Result | Formula |
|---|---|
| Wiener increment | $\Delta z = \epsilon\sqrt{\Delta t}$, with $\epsilon \sim \phi(0,1)$ |
| Stock price model | $dS/S = \mu\,dt + \sigma\,dz$ |
| Correlated samples | $\epsilon_1 = u,\;\; \epsilon_2 = \rho u + \sqrt{1-\rho^2}\,v$ |
| Itô's lemma | $dG = \left(\dfrac{\partial G}{\partial x}a + \dfrac{\partial G}{\partial t} + \dfrac12\dfrac{\partial^2G}{\partial x^2}b^2\right)dt + \dfrac{\partial G}{\partial x}b\,dz$ |
| Forward price | $dF = (\mu - r)F\,dt + \sigma F\,dz$ |
| Log price | $d\ln S = (\mu - \sigma^2/2)\,dt + \sigma\,dz$ |
| Lognormality | $\ln S_T \sim \phi\left(\ln S_0 + (\mu - \sigma^2/2)T,\; \sigma^2T\right)$ |
| Fractional Brownian motion | $E[(X(t)-X(s))^2] = \sigma^2(t-s)^{2H}$ |

---

## 2. Section 14.1 — The Markov Property

### 2.1 Definition
In a **Markov process**, only the current value of the variable is relevant for predicting the future. The past history, and the way the present emerged from the past, are irrelevant.

If a stock is at $\$100$ now, the distribution of its price at any future date does not depend on where it was a week, a month or a year ago.

### 2.2 What It Does *Not* Say
- **It does not say history is useless for estimation.** Past data may help estimate parameters such as volatility (Hull's footnote 1). Only the *particular path* is irrelevant once the process is known.
- **It does not say the future is unpredictable.** A Markov process can have a strong drift.
- **It does not say changes have zero mean.** That is the *martingale* property, which is different:

| Process | Markov? | Martingale? |
|---|:---:|:---:|
| $dz$ | Yes | Yes |
| $dx = a\,dt + b\,dz$, $a \ne 0$ | Yes | No |
| $dr = a(b - r)\,dt + \sigma\,dz$ (mean reverting) | Yes | No |
| $dx = b(\text{past values})\,dz$, suitably integrable | No | Yes |

### 2.3 Link to Weak-Form Market Efficiency
The Markov property is consistent with the **weak form of market efficiency**: the present price impounds all the information in the record of past prices. If this failed, technical analysts could earn above-average returns from charts. Hull notes there is very little evidence that they can.

**The mechanism is competition.** Suppose a pattern gave a 65% chance of a subsequent steep price rise. Investors would buy as soon as the pattern appeared, demand would push the price up immediately, and the effect would be eliminated along with the profit opportunity.

### 2.4 The Transition Probability Density *(beyond Hull)*
Hull says that predictions "must be expressed in terms of probability distributions." The formal object is the **transition probability density** $p(y, T \mid x, t)$: the density of the variable at time $T$, at the point $y$, given that it equals $x$ at time $t$. The Markov property says that adding earlier history changes nothing:
$$p(y, T \mid x_t = x,\ x_s = w,\ \dots) = p(y, T \mid x, t), \qquad s < t < T$$

A Markov process is therefore fully described by its starting value and its transition density. To go from $t$ to $T$ it must pass through *some* value $m$ at any intermediate time $u$, which gives the **Chapman–Kolmogorov equation**:
$$p(y, T \mid x, t) = \int_{-\infty}^{\infty}p(y, T \mid m, u)\,p(m, u \mid x, t)\,dm$$

For the Wiener process of the next section,
$$p(y, T \mid x, t) = \frac{1}{\sqrt{2\pi(T-t)}}\exp\left[-\frac{(y-x)^2}{2(T-t)}\right]$$
Here Chapman–Kolmogorov says that adding independent $\phi(0, u - t)$ and $\phi(0, T - u)$ changes gives a $\phi(0, T - t)$ change. That is exactly Hull's "variances are additive" argument. Section 11.5 derives the differential equations that $p$ satisfies.

---

## 3. Section 14.2 — Continuous-Time Stochastic Processes

### 3.1 Why Uncertainty Grows with $\sqrt{T}$
Take a Markov variable, currently 10, whose change over one year is $\phi(0, 1)$.

- **Two years:** the sum of two *independent* $\phi(0,1)$ variables. Means add and variances add, giving $\phi(0, 2)$ with standard deviation $\sqrt2$.
- **Six months:** two equal, independent halves must have variances summing to 1, so each is $\phi(0, 0.5)$, with standard deviation $\sqrt{0.5}$.
- **Three months:** $\phi(0, 0.25)$.
- **Any $T$:** $\phi(0, T)$.

> **Key rule:** for a Markov process, **variances of successive changes are additive; standard deviations are not.** Uncertainty, measured by standard deviation, is therefore proportional to the *square root* of time.

### 3.2 The Wiener Process (Brownian Motion)
A variable $z$ follows a **Wiener process** if it has two properties.

**Property 1.** The change over a small period $\Delta t$ is
$$\Delta z = \epsilon\sqrt{\Delta t}, \qquad \epsilon \sim \phi(0, 1) \tag{14.1}$$

**Property 2.** The values of $\Delta z$ for any two different short intervals are **independent**.

| Quantity | Value for $\Delta z$ |
|---|---|
| Mean | $0$ |
| Standard deviation | $\sqrt{\Delta t}$ |
| Variance | $\Delta t$ |

Property 1 gives normality. Property 2 makes the process Markov.

**Over a long period $T$**, split into $N = T/\Delta t$ intervals:
$$z(T) - z(0) = \sum_{i=1}^{N}\epsilon_i\sqrt{\Delta t} \tag{14.2}$$
The $\epsilon_i$ are independent, so the variance is $N\Delta t = T$ and
$$z(T) - z(0) \sim \phi(0, T)$$

**Example 14.1.** $z$ is initially 25, with time in years.

| Horizon | Mean | Standard deviation |
|---|---|---|
| 1 year | 25 | $1.0$ |
| 5 years | 25 | $\sqrt5 = 2.236$ |

### 3.3 Why the Path Is So Jagged (Figure 14.1)
Figure 14.1 draws a Wiener path with a relatively large $\Delta t$, then a smaller $\Delta t$, then the limit $\Delta t \to 0$. The path does not smooth out as we zoom in. It becomes more jagged.

When $\Delta t$ is small, $\sqrt{\Delta t}$ is much bigger than $\Delta t$:

| $\Delta t$ | $\Delta t$ in years | $\sqrt{\Delta t}$ | Ratio $\sqrt{\Delta t}/\Delta t$ |
|---|---|---|---|
| 1 month | 0.0833 | 0.2887 | 3.5 |
| 1 week | 0.0192 | 0.1387 | 7.2 |
| 1 trading day | 0.00397 | 0.0630 | 15.9 |
| 1 trading minute | 0.0000102 | 0.00319 | 313 |

Two remarkable properties follow:
1. **The expected length of the path in any time interval is infinite.** Since $E|\Delta z| = \sqrt{2/\pi}\,\sqrt{\Delta t}$, the total absolute movement over $T$ is
$$\frac{T}{\Delta t}\sqrt{\frac{2}{\pi}}\sqrt{\Delta t} = \sqrt{\frac{2}{\pi}}\,\frac{T}{\sqrt{\Delta t}} \to \infty$$
For $T = 1$ it is 5.8 with weekly steps, 12.7 with daily steps and 250 with one-minute steps.
2. **The expected number of times $z$ equals any particular value in any time interval is infinite.** There is a nonzero probability of hitting any value $v$, and having hit it, the path recrosses it infinitely often in the immediate vicinity.

**Nondifferentiability** *(beyond Hull).* The slope over a short interval is $\Delta z/\Delta t = \epsilon/\sqrt{\Delta t}$, which is $\phi(0, 1/\Delta t)$. Its standard deviation blows up, and for any fixed bound $K$
$$P\left(\left|\frac{\Delta z}{\Delta t}\right| > K\right) = 2N\left(-K\sqrt{\Delta t}\right) \to 1$$

| $\Delta t$ | Standard deviation of slope | $P(\lvert\text{slope}\rvert > 10)$ |
|---|---|---|
| 1 month | 3.5 | 0.4% |
| 1 trading day | 15.9 | 52.9% |
| 1 trading minute | 313 | 97.5% |

So "$dz/dt$" does not exist as an ordinary derivative. (The full theorem, due to Paley, Wiener and Zygmund, is that with probability 1 the path is differentiable *nowhere*.) This is why we write $dx = a\,dt + b\,dz$ and never divide by $dt$.

**Infinite length, finite quadratic variation** *(beyond Hull).* Absolute changes sum to infinity, but *squared* changes settle down:
$$\sum_i|\Delta z_i| \to \infty, \qquad \sum_i(\Delta z_i)^2 \to T$$

| | Smooth function | Wiener path |
|---|---|---|
| Sum of absolute changes | Finite | $\infty$ |
| Sum of squared changes | $0$ | $T$ |

The nonzero entry in the bottom right is the source of the extra term in Itô's lemma. Section 11.1 gives the proof.

### 3.4 Generalized Wiener Process

$$\boxed{\,dx = a\,dt + b\,dz\,} \tag{14.3}$$

with $a$ and $b$ constant. The two parts are:
- **$a\,dt$:** the expected drift. Alone, it gives $x = x_0 + at$, a straight line.
- **$b\,dz$:** noise, equal to $b$ times a Wiener process, with variance rate $b^2$.

| | Small interval $\Delta t$ | Any interval $T$ |
|---|---|---|
| Change | $a\,\Delta t + b\epsilon\sqrt{\Delta t}$ | $aT + b\,[z(T) - z(0)]$ |
| Mean | $a\,\Delta t$ | $aT$ |
| Standard deviation | $b\sqrt{\Delta t}$ | $b\sqrt T$ |
| Variance | $b^2\Delta t$ | $b^2T$ |

Figure 14.2 uses $a = 0.3$ and $b = 1.5$: the path wanders around the line $0.3t$ but, unlike a mean-reverting process, is never pulled back to it.

**Example 14.2.** A company's cash position (in thousands of dollars) starts at 50, with drift 20 per year and variance rate 900 per year, so $b = 30$.

| Horizon | Mean | Standard deviation | Probability of a negative position *(added)* |
|---|---|---|---|
| 6 months | $50 + 10 = 60$ | $30\sqrt{0.5} = 21.21$ | $N(-60/21.21) = 0.23\%$ |
| 1 year | $50 + 20 = 70$ | $\sqrt{900} = 30$ | $N(-70/30) = 0.98\%$ |

A negative cash position is allowed; it means the company is borrowing. A *stock* price cannot be negative, which is one reason this process is wrong for stocks.

> **Units trap:** "variance rate 900 per year" means $b^2 = 900$. Use $b = 30$, not $900$, when multiplying by $\sqrt T$.

### 3.5 Itô Process

$$dx = a(x, t)\,dt + b(x, t)\,dz \tag{14.4}$$

Drift and variance rates now depend on the current $x$ and $t$. In a small interval,
$$\Delta x = a(x, t)\,\Delta t + b(x, t)\,\epsilon\sqrt{\Delta t}$$
This involves a small approximation: $a$ and $b$ are held at their time-$t$ values over the interval.

- **It is still Markov**, because the change depends only on the value of $x$ at time $t$. If $a$ or $b$ depended on earlier values of $x$, the process would be non-Markov.
- **Over a short interval** the change is approximately normal. **Over a long interval** it generally is not, because $a$ and $b$ move with $x$.

---

## 4. Section 14.3 — The Process for a Stock Price

*Hull's setting: a non-dividend-paying stock.*

### 4.1 Building the Model in Three Steps

**Step 1. Reject the generalized Wiener process.** A constant drift in *dollars* is wrong. If investors require 14% per annum when the price is $\$10$, then, ceteris paribus, they also require 14% when it is $\$50$. It is the expected **return** that is constant, so the drift must be $\mu S$.

**Step 2. No uncertainty.** $dS = \mu S\,dt$, so $dS/S = \mu\,dt$ and integration gives
$$S_T = S_0e^{\mu T} \tag{14.5}$$
The stock grows at the continuously compounded rate $\mu$.

**Step 3. Add uncertainty.** An investor is just as uncertain about the *percentage return* at $\$50$ as at $\$10$. The standard deviation of the change must therefore also be proportional to $S$:

$$\boxed{\,dS = \mu S\,dt + \sigma S\,dz \qquad\text{or}\qquad \frac{dS}{S} = \mu\,dt + \sigma\,dz\,} \tag{14.6}$$

This is **geometric Brownian motion**, the most widely used model of stock price behavior.

| Symbol | Name |
|---|---|
| $\mu$ | Expected rate of return (per year) |
| $\sigma$ | Volatility of the stock price |
| $\sigma^2$ | Variance rate (of the return) |

**Real world vs. risk-neutral world.** Equation (14.6) describes the real world. In a risk-neutral world, $\mu = r$ and $\sigma$ is unchanged.

### 4.2 Discrete-Time Version

$$\frac{\Delta S}{S} = \mu\,\Delta t + \sigma\epsilon\sqrt{\Delta t} \tag{14.7}$$
$$\Delta S = \mu S\,\Delta t + \sigma S\epsilon\sqrt{\Delta t} \tag{14.8}$$
$$\frac{\Delta S}{S} \sim \phi(\mu\,\Delta t,\; \sigma^2\Delta t) \tag{14.9}$$

The term $\mu\,\Delta t$ is the expected return over the interval; $\sigma\epsilon\sqrt{\Delta t}$ is the stochastic component. The normality in (14.9) is *approximate* and is good only for small $\Delta t$. Over long periods the exact distribution is lognormal (Section 8).

**Example 14.3** (the basis for Table 14.1)**.** $\mu = 15\%$, $\sigma = 30\%$, $\Delta t = 1$ week $= 0.0192$ year:
$$\frac{\Delta S}{S} = 0.15 \times 0.0192 + 0.30\sqrt{0.0192}\,\epsilon$$
$$\Delta S = 0.00288S + 0.0416S\epsilon \tag{14.10}$$

**Signal vs. noise.** The weekly standard deviation (4.16%) is over 14 times the weekly expected return (0.288%). At short horizons risk dominates return:

| Horizon ($\mu = 15\%$, $\sigma = 30\%$) | $\mu T$ | $\sigma\sqrt T$ | Ratio $\mu T/\sigma\sqrt T$ |
|---|---|---|---|
| 1 day (1/252) | 0.06% | 1.89% | 0.03 |
| 1 week | 0.29% | 4.16% | 0.07 |
| 1 month | 1.25% | 8.66% | 0.14 |
| 1 year | 15% | 30% | 0.50 |

### 4.3 Monte Carlo Simulation (Table 14.1)
A **Monte Carlo simulation** samples random outcomes of the process. In Excel, a standard normal sample is `=NORMSINV(RAND())`. Start at $\$100$ and apply (14.10) repeatedly:

| Week | Price at start | $\epsilon$ | $\Delta S$ |
|---|---|---|---|
| 1 | 100.00 | 0.52 | 2.45 |
| 2 | 102.45 | 1.44 | 6.43 |
| 3 | 108.88 | $-0.86$ | $-3.58$ |
| 4 | 105.30 | 1.46 | 6.70 |
| 5 | 112.00 | $-0.69$ | $-2.89$ |
| 6 | 109.11 | $-0.74$ | $-3.04$ |
| 7 | 106.06 | 0.21 | 1.23 |
| 8 | 107.30 | $-1.10$ | $-4.60$ |
| 9 | 102.69 | 0.73 | 3.41 |
| 10 | 106.11 | 1.16 | 5.43 |
| 11 | 111.54 | 2.56 | 12.20 |

*First row:* $0.00288(100) + 0.0416(100)(0.52) = 2.45$. *Second row:* $0.00288(102.45) + 0.0416(102.45)(1.44) = 6.43$.

(Displayed prices are rounded to the nearest cent, so adding a displayed change to a displayed price can be off by a cent, as in week 6.)

- The price after 10 weeks, **\$111.54**, is *one* random draw from the distribution of $S$ at 10 weeks. Repeating the simulation many times builds the whole distribution.
- The $\epsilon$'s must be **independent** of each other, because the process is Markov.
- In practice it is more efficient to sample $\ln S$ than $S$ (footnote 4). Section 11.10 quantifies why.

---

## 5. Section 14.4 — The Parameters

| | Expected return $\mu$ | Volatility $\sigma$ |
|---|---|---|
| Meaning | Annualized expected return earned over a short period | Standard deviation of the return, annualized |
| Depends on | **Non-diversifiable** risk (footnote 5) and the level of interest rates | Nature of the business, leverage, market conditions |
| Needed to price a derivative on the stock? | **No**, in general | **Yes**, critically important |
| Typical values | The risk-free rate plus a risk premium | 15% to 60% for a stock |

**Interpreting $\sigma$.** The standard deviation of the proportional change over a small $\Delta t$ is $\sigma\sqrt{\Delta t}$. Over a longer $T$ it is only *roughly* $\sigma\sqrt T$. The exact statement, shown in Chapter 15, is that $\sigma$ is the standard deviation of the **continuously compounded** return in one year.

**Why $\mu$ drops out.** The option and the stock share the same $dz$, so a hedged position has no risk and must earn $r$, whatever $\mu$ is. The value of $\mu$ is already reflected in the stock price itself. Section 11.6 gives the derivation. This is fortunate, since $\mu$ is nearly impossible to estimate (Section 11.11).

---

## 6. Section 14.5 — Correlated Processes

### 6.1 Two Variables
$$dx_1 = a_1\,dt + b_1\,dz_1, \qquad dx_2 = a_2\,dt + b_2\,dz_2$$
Discretized:
$$\Delta x_1 = a_1\Delta t + b_1\epsilon_1\sqrt{\Delta t}, \qquad \Delta x_2 = a_2\Delta t + b_2\epsilon_2\sqrt{\Delta t}$$

If the variables are uncorrelated, $\epsilon_1$ and $\epsilon_2$ are sampled independently. If they have a nonzero correlation $\rho$, the pair is sampled from a **bivariate normal** distribution: each is standard normal and their correlation is $\rho$. We then say $dz_1$ and $dz_2$ have correlation $\rho$, written in shorthand as
$$dz_1\,dz_2 = \rho\,dt$$
*Why:* $E[\Delta z_1\Delta z_2] = E[\epsilon_1\epsilon_2]\,\Delta t = \rho\,\Delta t$, while the variance of the product is only of order $\Delta t^2$ (Section 11.1).

### 6.2 The Sampling Recipe

$$\boxed{\,\epsilon_1 = u, \qquad \epsilon_2 = \rho u + \sqrt{1-\rho^2}\,v\,}$$

where $u$ and $v$ are *independent* standard normals (often written $u_1$ and $u_2$).

*Proof.* $\epsilon_2$ is normal with mean zero. Its variance is $\rho^2 + (1 - \rho^2) = 1$. The correlation is $E[\epsilon_1\epsilon_2] = \rho E[u^2] + \sqrt{1-\rho^2}\,E[uv] = \rho$. $\blacksquare$

- The parameters $a_1, a_2, b_1, b_2$ may each be functions of $x_1$, $x_2$ and $t$.
- With $n$ variables, sample from a multivariate normal. The recipe above is the $2\times2$ case of the **Cholesky decomposition** $\Sigma = LL^\top$, $\epsilon = Lu$ (Chapter 21).

> **Common trap:** the coefficient is $\sqrt{1-\rho^2}$, not $1-\rho$. With $1 - \rho$ the variance of $\epsilon_2$ would not be 1.

---

## 7. Section 14.6 — Itô's Lemma

### 7.1 Statement
Let $x$ follow the Itô process
$$dx = a(x,t)\,dt + b(x,t)\,dz \tag{14.11}$$
Then a (sufficiently smooth) function $G(x, t)$ follows

$$\boxed{\,dG = \left(\frac{\partial G}{\partial x}a + \frac{\partial G}{\partial t} + \frac12\frac{\partial^2G}{\partial x^2}b^2\right)dt + \frac{\partial G}{\partial x}b\,dz\,} \tag{14.12}$$

where $dz$ is the **same** Wiener process as in (14.11). So $G$ is also an Itô process.

| | Drift rate of $G$ | Variance rate of $G$ |
|---|---|---|
| Expression | $\dfrac{\partial G}{\partial x}a + \dfrac{\partial G}{\partial t} + \dfrac12\dfrac{\partial^2G}{\partial x^2}b^2$ | $\left(\dfrac{\partial G}{\partial x}\right)^2b^2$ |

Term by term:

| Term | Interpretation | In ordinary calculus? |
|---|---|:---:|
| $G_x\,a\,dt$ | Drift of $x$ passed through the slope | Yes |
| $G_t\,dt$ | Pure passage of time | Yes |
| $\tfrac12G_{xx}b^2\,dt$ | **Convexity (Itô) term**: noise passed through curvature | **No** |
| $G_x\,b\,dz$ | Noise of $x$ passed through the slope | Yes |

**Intuition for the extra term.** If $G$ is convex, an up-move in $x$ raises $G$ by more than an equal down-move lowers it. Random movement alone therefore produces upward drift in $G$. This is Jensen's inequality acting at every instant.

### 7.2 Application to a Stock
With $dS = \mu S\,dt + \sigma S\,dz$ (14.13), set $a = \mu S$ and $b = \sigma S$:

$$dG = \left(\frac{\partial G}{\partial S}\mu S + \frac{\partial G}{\partial t} + \frac12\frac{\partial^2G}{\partial S^2}\sigma^2S^2\right)dt + \frac{\partial G}{\partial S}\sigma S\,dz \tag{14.14}$$

> **The most important sentence in the chapter:** both $S$ and $G$ are affected by the *same* underlying source of uncertainty, $dz$. That is what makes the Black–Scholes–Merton hedge possible.

### 7.3 The Quick Method: Box Calculus
Expand $G$ to second order and use this multiplication table:

| $\times$ | $dt$ | $dz$ |
|---|---|---|
| $dt$ | $0$ | $0$ |
| $dz$ | $0$ | $dt$ |

For correlated processes, $dz_1\,dz_2 = \rho\,dt$. Then
$$dG = G_t\,dt + G_x\,dx + \tfrac12G_{xx}(dx)^2, \qquad (dx)^2 = b^2\,dt$$

### 7.4 A Four-Step Routine
1. Identify $a$ and $b$ from the process for $x$. **Include any factor of $x$ or $S$.**
2. Compute $G_x$, $G_{xx}$ and $G_t$, treating $x$ and $t$ as independent variables.
3. Substitute into (14.12).
4. **Re-express in terms of $G$** where possible, and see whether the result is a recognizable process.

### 7.5 Hull's Application: Forward Contracts
For a non-dividend-paying stock with constant $r$, $F_0 = S_0e^{rT}$. At a general time $t < T$:
$$F = Se^{r(T-t)} \tag{14.15}$$

| Derivative | Value |
|---|---|
| $\partial F/\partial S$ | $e^{r(T-t)}$ |
| $\partial^2F/\partial S^2$ | $0$ |
| $\partial F/\partial t$ | $-rSe^{r(T-t)}$ |

Substitute into (14.14):
$$dF = \left[e^{r(T-t)}\mu S - rSe^{r(T-t)}\right]dt + e^{r(T-t)}\sigma S\,dz$$

$$\boxed{\,dF = (\mu - r)F\,dt + \sigma F\,dz\,} \tag{14.16}$$

- $F$ also follows GBM, with the **same volatility** as $S$.
- Its growth rate is $\mu - r$, not $\mu$. A forward requires no investment, so its price grows only at the *risk premium*.
- In a risk-neutral world $\mu = r$ and $F$ has **zero drift**: it is a martingale. This is the seed of Black's model.
- The convexity term is zero because $F$ is *linear* in $S$.

### 7.6 A Gallery of Transformations of GBM
Every row uses $dS = \mu S\,dt + \sigma S\,dz$.

| $G$ | $dG$ | Note |
|---|---|---|
| $\ln S$ | $(\mu - \sigma^2/2)\,dt + \sigma\,dz$ | Generalized Wiener |
| $Se^{r(T-t)}$ | $(\mu - r)G\,dt + \sigma G\,dz$ | GBM |
| $Se^{-rt}$ | $(\mu - r)G\,dt + \sigma G\,dz$ | Discounted price; martingale if $\mu = r$ |
| $S^2$ | $(2\mu + \sigma^2)G\,dt + 2\sigma G\,dz$ | GBM, volatility doubles |
| $1/S$ | $(\sigma^2 - \mu)G\,dt - \sigma G\,dz$ | GBM; see Section 11.4 |
| $\sqrt S$ | $(\mu/2 - \sigma^2/8)G\,dt + \tfrac12\sigma G\,dz$ | GBM, volatility halves |
| $S^n$ | $[n\mu + \tfrac12n(n-1)\sigma^2]G\,dt + n\sigma G\,dz$ | Question 14.9 |

---

## 8. Section 14.7 — The Lognormal Property

### 8.1 Derivation
Let $G = \ln S$. Then
$$\frac{\partial G}{\partial S} = \frac1S, \qquad \frac{\partial^2G}{\partial S^2} = -\frac1{S^2}, \qquad \frac{\partial G}{\partial t} = 0$$
From (14.14), the drift is $\frac1S\mu S - \frac12\frac1{S^2}\sigma^2S^2 = \mu - \frac{\sigma^2}{2}$, so

$$\boxed{\,d\ln S = \left(\mu - \frac{\sigma^2}2\right)dt + \sigma\,dz\,} \tag{14.17}$$

Both coefficients are **constant**, so $\ln S$ is a generalized Wiener process and its change over $[0, T]$ is exactly normal:
$$\ln S_T - \ln S_0 \sim \phi\left[\left(\mu - \frac{\sigma^2}2\right)T,\; \sigma^2T\right] \tag{14.18}$$
$$\ln S_T \sim \phi\left[\ln S_0 + \left(\mu - \frac{\sigma^2}2\right)T,\; \sigma^2T\right] \tag{14.19}$$

A variable whose logarithm is normal is **lognormal**. The standard deviation of $\ln S_T$ is $\sigma\sqrt T$. Equivalently, the explicit solution is
$$S_T = S_0\exp\left[\left(\mu - \frac{\sigma^2}2\right)T + \sigma\epsilon\sqrt T\right]$$
which is *exact for any $T$* and is never negative.

### 8.2 Where Did $-\sigma^2/2$ Come From?
$\ln S$ is concave, so noise pulls its drift down. A two-period example makes it concrete: gain 30%, then lose 30%.
- Arithmetic average return: $0\%$.
- Actual result: $1.3 \times 0.7 = 0.91$, a loss of 9%.
- Average log return: $\tfrac12\ln0.91 = -4.7\%$, close to $-\sigma^2/2 = -4.5\%$.

| Quantity | Growth rate |
|---|---|
| Expected price, $E(S_T) = S_0e^{\mu T}$ | $\mu$ |
| Median price; typical compound growth of one path | $\mu - \sigma^2/2$ |

### 8.3 Mean, Median and Mode ($S_0 = 100$, $\mu = 15\%$, $\sigma = 30\%$)

| | Formula | 1 year | 5 years | 10 years |
|---|---|---|---|---|
| Mode | $S_0e^{(\mu - 3\sigma^2/2)T}$ | 101.51 | 107.79 | 116.18 |
| Median | $S_0e^{(\mu - \sigma^2/2)T}$ | 111.07 | 169.05 | 285.77 |
| Mean | $S_0e^{\mu T}$ | 116.18 | 211.70 | 448.17 |
| Standard deviation | $S_0e^{\mu T}\sqrt{e^{\sigma^2T} - 1}$ | 35.65 | 159.59 | 541.45 |
| 95% interval, lower | $e^{\text{mean} - 1.96\sigma\sqrt T}$ | 61.69 | 45.39 | 44.51 |
| 95% interval, upper | $e^{\text{mean} + 1.96\sigma\sqrt T}$ | 199.97 | 629.53 | 1,834.61 |
| $P(S_T < S_0)$ | $N\left(-\frac{(\mu-\sigma^2/2)\sqrt T}{\sigma}\right)$ | 36.3% | 21.7% | 13.4% |
| $P(S_T < E[S_T])$ | $N(\sigma\sqrt T/2)$ | 56.0% | 63.1% | 68.2% |

(In the interval rows, "mean" is the mean of $\ln S_T$.) The distribution is right-skewed, so mode < median < mean. At ten years, more than two-thirds of outcomes fall *below* the expected value, which is carried by a few very large outcomes.

---

## 9. Section 14.8 — Fractional Brownian Motion

### 9.1 From Ordinary to Fractional
Let $X = \sigma z$ with $X(0) = 0$ and $t > s > 0$.

| | Brownian motion | Fractional Brownian motion (fBm) |
|---|---|---|
| $E[(X(t) - X(s))^2]$ | $\sigma^2(t-s)$ | $\sigma^2(t-s)^{2H}$ |
| $E[X(s)X(t)]$ | $\sigma^2s$ | $\tfrac12\sigma^2\left[t^{2H} + s^{2H} - (t-s)^{2H}\right]$ |
| Successive changes | Uncorrelated | Correlated unless $H = 0.5$ |
| Markov? | Yes | **No**, unless $H = 0.5$ |

$H$, with $0 < H < 1$, is the **Hurst exponent**. At $H = 0.5$ fBm is regular Brownian motion.

### 9.2 Covariance and Correlation
Expand the square: $E[(X(t)-X(s))^2] = E[X(t)^2] + E[X(s)^2] - 2E[X(t)X(s)]$. Solving,
$$E[X(t)X(s)] = \tfrac12\sigma^2\left[t^{2H} + s^{2H} - (t-s)^{2H}\right]$$
Dividing by the standard deviations $\sigma t^H$ and $\sigma s^H$ gives the correlation:
$$\frac{0.5\left[t^{2H} + s^{2H} - (t-s)^{2H}\right]}{s^Ht^H} \tag{14.20}$$
*Check:* $H = 0.5$ gives $E[X(t)X(s)] = \sigma^2s$, as before.

For any order of $s$ and $t$, and with $\sigma = 1$, this is the **standard fBm covariance**
$$\text{Cov}(X(t), X(s)) = \tfrac12\left(t^{2H} + s^{2H} - |t-s|^{2H}\right)$$
Together with zero mean and normality, this one formula defines the process. It also implies **self-similarity**: $X(ct)$ has the same distribution as $c^HX(t)$, so uncertainty grows like $T^H$ rather than $\sqrt T$.

### 9.3 Memory in the Increments
For $t > s > u$:
$$E[(X(t)-X(s))(X(s)-X(u))] = \tfrac12\sigma^2\left[(t-u)^{2H} - (t-s)^{2H} - (s-u)^{2H}\right]$$

For equal, adjacent steps, the correlation simplifies to $2^{2H-1} - 1$:

| $H$ | Correlation of successive changes | Behavior |
|---|---|---|
| 0.1 | $-0.426$ | Strong reversal; very rough path |
| 0.3 | $-0.242$ | Reversal |
| **0.5** | **0** | Independent increments (Brownian motion) |
| 0.7 | $+0.320$ | Trending |
| 0.9 | $+0.741$ | Strongly trending; smooth path |

**Memory at longer lags** (correlation of two one-step changes $k$ steps apart):

| $H$ | $k=1$ | $k=2$ | $k=5$ | $k=10$ |
|---|---|---|---|---|
| 0.1 | $-0.426$ | $-0.026$ | $-0.005$ | $-0.001$ |
| 0.9 | 0.741 | 0.630 | 0.522 | 0.454 |

For large $k$ the correlation behaves like $H(2H-1)k^{2H-2}$. The sum over all lags therefore diverges when $H > 0.5$ (**long memory**) and converges when $H < 0.5$. For $k = 10$ and $H = 0.9$ the approximation gives 0.454, matching the exact value.

Do not confuse the two regimes. $H < 0.5$ describes **rough paths**, dominated by short-lag reversal. $H > 0.5$ describes **smooth, persistent paths**.

### 9.4 Why Low $H$ Looks Noisier (Figure 14.3)
The standard deviation of a change over $\Delta t$ is $\sigma(\Delta t)^H$. For $\Delta t = 0.01$ and $\sigma = 1$:

| $H$ | Standard deviation of one step | Standard deviation over 1 year |
|---|---|---|
| 0.9 | 0.016 | 1 |
| 0.5 | 0.100 | 1 |
| 0.1 | 0.631 | 1 |

All three have the same one-year variance, but at $H = 0.1$ a single step (one-hundredth of a year) already has 63% of the standard deviation of the whole year. As Hull notes, the effect becomes more marked with shorter time steps.

### 9.5 Simulation
The $\epsilon$'s can no longer be independent. The sample for step 2 must give $X(2\Delta t)$ the right correlation with $X(\Delta t)$; the sample for step 3 must respect both earlier values; and so on. In matrix form:
1. Build the covariance matrix $\Sigma_{ij} = \tfrac12\sigma^2\left[t_i^{2H} + t_j^{2H} - |t_i - t_j|^{2H}\right]$.
2. Compute the Cholesky factor $L$, with $LL^\top = \Sigma$.
3. Set $X = L\epsilon$, with $\epsilon$ a vector of independent standard normals.

**Use in finance:** **rough volatility** models, in which *volatility* (not the stock price) is driven by a process with $H < 0.5$. See Section 11.13. Section 11.12 explains why fBm is unsuitable for the stock price itself.

---

## 10. Appendix — Deriving Itô's Lemma

### 10.1 Ordinary Calculus
For a smooth $G(x)$, $\Delta G \approx \frac{dG}{dx}\Delta x$ (14A.1), with an error of order $\Delta x^2$. More precision comes from the Taylor series
$$\Delta G = \frac{dG}{dx}\Delta x + \frac12\frac{d^2G}{dx^2}\Delta x^2 + \frac16\frac{d^3G}{dx^3}\Delta x^3 + \cdots$$
For two variables, the first-order result is
$$\Delta G \approx \frac{\partial G}{\partial x}\Delta x + \frac{\partial G}{\partial y}\Delta y \tag{14A.2}$$
and the Taylor series is
$$\Delta G = \frac{\partial G}{\partial x}\Delta x + \frac{\partial G}{\partial y}\Delta y + \frac12\frac{\partial^2G}{\partial x^2}\Delta x^2 + \frac{\partial^2G}{\partial x\partial y}\Delta x\Delta y + \frac12\frac{\partial^2G}{\partial y^2}\Delta y^2 + \cdots \tag{14A.3}$$
In the limit the second-order terms vanish:
$$dG = \frac{\partial G}{\partial x}dx + \frac{\partial G}{\partial y}dy \tag{14A.4}$$

### 10.2 What Changes for an Itô Process
Set $y = t$ and discretize the process for $x$:
$$\Delta x = a\,\Delta t + b\epsilon\sqrt{\Delta t} \tag{14A.7}$$
Square it:
$$\Delta x^2 = b^2\epsilon^2\Delta t + \underbrace{2ab\,\epsilon\,\Delta t^{3/2} + a^2\Delta t^2}_{\text{higher order in }\Delta t} \tag{14A.8}$$

**The leading term is of order $\Delta t$, so it cannot be ignored.** Orders of magnitude:

| Term | Order | Keep? |
|---|---|:---:|
| $\Delta x$ | $\Delta t^{1/2}$ | Yes |
| $\Delta t$ | $\Delta t$ | Yes |
| $\Delta x^2$ | $\Delta t$ | **Yes** |
| $\Delta x\,\Delta t$ | $\Delta t^{3/2}$ | No |
| $\Delta t^2$ | $\Delta t^2$ | No |
| $\Delta x^3$ | $\Delta t^{3/2}$ | No |

### 10.3 Why $\epsilon^2\Delta t$ Becomes Nonrandom
1. **Mean.** $\text{Var}(\epsilon) = E(\epsilon^2) - [E(\epsilon)]^2 = 1$ and $E(\epsilon) = 0$, so $E(\epsilon^2) = 1$ and $E(\epsilon^2\Delta t) = \Delta t$.
2. **Variance.** $E(\epsilon^4) = 3$, so $\text{Var}(\epsilon^2) = 3 - 1 = 2$ and $\text{Var}(\epsilon^2\Delta t) = 2\Delta t^2$.
3. **Comparison.** A genuine stochastic component needs variance proportional to $\Delta t$. This one is proportional to $\Delta t^2$, which is too small.

So as $\Delta t \to 0$, $\epsilon^2\Delta t$ can be treated as equal to its expected value, and $\Delta x^2 \to b^2dt$.

**The same argument in mean square ($L^2$)** *(beyond Hull).* One increment is never exactly nonrandom: $\epsilon^2\Delta t$ always has a standard deviation of $\sqrt2\,\Delta t$, as large as its mean. The precise claim is about the *sum* over $[0, T]$. For non-anticipating $b$ and equal steps,
$$E\left[\left(\sum_ib_i^2\left(\epsilon_i^2\Delta t - \Delta t\right)\right)^2\right] = 2\sum_iE[b_i^4]\,\Delta t^2 \to 0$$
Cross terms vanish because $\epsilon_j^2 - 1$ has mean zero and is independent of everything known at time $t_j$. The number of terms grows like $1/\Delta t$, but each contributes only order $\Delta t^2$, so the total is of order $\Delta t$. Hence $\sum b_i^2\epsilon_i^2\Delta t \to \int_0^Tb^2\,dt$ in mean square. With $b = 1$ this is the quadratic variation theorem of Section 11.1.

### 10.4 Finish
$$dG = \frac{\partial G}{\partial x}dx + \frac{\partial G}{\partial t}dt + \frac12\frac{\partial^2G}{\partial x^2}b^2\,dt \tag{14A.9}$$
Substituting $dx = a\,dt + b\,dz$ gives Itô's lemma (14.12). $\blacksquare$

### 10.5 Multivariate Extensions
**Several variables**, $dx_i = a_i\,dt + b_i\,dz_i$:
$$dG = \left(\sum_{i=1}^n\frac{\partial G}{\partial x_i}a_i + \frac{\partial G}{\partial t} + \frac12\sum_{i=1}^n\sum_{j=1}^n\frac{\partial^2G}{\partial x_i\partial x_j}b_ib_j\rho_{ij}\right)dt + \sum_{i=1}^n\frac{\partial G}{\partial x_i}b_i\,dz_i \tag{14A.10}$$

**One variable, several sources of uncertainty**, $dx = a\,dt + \sum_{i=1}^mb_i\,dz_i$:
$$dG = \left(\frac{\partial G}{\partial x}a + \frac{\partial G}{\partial t} + \frac12\frac{\partial^2G}{\partial x^2}\sum_{i=1}^m\sum_{j=1}^mb_ib_j\rho_{ij}\right)dt + \frac{\partial G}{\partial x}\sum_{i=1}^mb_i\,dz_i \tag{14A.11}$$

Here $\rho_{ij}$ is the correlation between $dz_i$ and $dz_j$, with $\rho_{ii} = 1$. Both follow from the box rule $dz_i\,dz_j = \rho_{ij}\,dt$.

---

## 11. Advanced Quantitative Extensions

*This section goes beyond Hull's chapter. Where a result is quoted rather than proved, the text says so. Simulated numbers come from fixed-seed runs and carry small sampling error.*

### 11.1 Quadratic Variation: Rigorous Proof and Box Calculus

**Theorem.** Let $0 = t_0 < t_1 < \dots < t_n = T$ be any partition fixed in advance, with $\Delta t_i = t_{i+1} - t_i$ and $\Delta W_i = W(t_{i+1}) - W(t_i)$. Then
$$\boxed{\,\mathbb{E}\left[\left(\sum_i(\Delta W_i)^2 - T\right)^2\right] = 2\sum_i(\Delta t_i)^2 \;\le\; 2T\max_i\Delta t_i \;\to\; 0\,}$$

*Proof.*
1. Since $T = \sum_i\Delta t_i$, the error is $D = \sum_iY_i$ with $Y_i = (\Delta W_i)^2 - \Delta t_i$.
2. $\mathbb{E}[Y_i] = 0$, because $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$.
3. The $Y_i$ are independent (Property 2), so every cross term $\mathbb{E}[Y_iY_j] = \mathbb{E}[Y_i]\,\mathbb{E}[Y_j]$ is zero and $\mathbb{E}[D^2] = \sum_i\mathbb{E}[Y_i^2]$.
4. Write $\Delta W_i = \epsilon_i\sqrt{\Delta t_i}$. With $\mathbb{E}[\epsilon^4] = 3$,
$$\mathbb{E}[Y_i^2] = (\Delta t_i)^2\,\mathbb{E}[(\epsilon_i^2 - 1)^2] = (\Delta t_i)^2(3 - 2 + 1) = 2(\Delta t_i)^2$$
5. Finally, $\sum_i(\Delta t_i)^2 \le \max_i\Delta t_i\sum_i\Delta t_i = T\max_i\Delta t_i \to 0$. $\blacksquare$

*Second proof, by the Itô isometry (Section 11.2).* Itô's lemma on each interval gives $(\Delta W_i)^2 - \Delta t_i = 2\int_{t_i}^{t_{i+1}}(W_s - W_{t_i})\,dW_s$. The isometry then gives $\mathbb{E}[D^2] = 4\sum_i\int_{t_i}^{t_{i+1}}(s - t_i)\,ds = 2\sum_i(\Delta t_i)^2$.

**Simulation check** ($T = 1$, $n$ equal steps, so the theoretical standard deviation is $\sqrt{2/n}$):

| Steps $n$ | Mean of $\sum(\Delta W)^2$ | Standard deviation | Theory $\sqrt{2/n}$ | Mean of $\sum\lvert\Delta W\rvert$ |
|---|---|---|---|---|
| 10 | 1.000 | 0.449 | 0.447 | 2.5 |
| 100 | 1.000 | 0.145 | 0.141 | 8.0 |
| 1,000 | 0.999 | 0.045 | 0.045 | 25.2 |
| 10,000 | 1.000 | 0.014 | 0.014 | 79.8 |

The formula also holds for unequal steps. With $t_i = (i/100)^2$, theory gives $2\sum(\Delta t_i)^2 = 0.02667$ and simulation gives $0.0265$.

**Infinite first variation follows.** For any partition,
$$\sum_i|\Delta W_i| \;\ge\; \frac{\sum_i(\Delta W_i)^2}{\max_i|\Delta W_i|}$$
The path is continuous, so the denominator tends to zero, while the numerator tends to $T > 0$. The sum therefore diverges.

**Box calculus, justified.** Each rule is a statement about *sums over a partition*, in mean square:

| Rule | Mean of the sum | Variance of the sum |
|---|---|---|
| $(dt)^2 = 0$ | $\sum(\Delta t_i)^2 \to 0$ | $0$ |
| $dt\,dW = 0$ | $0$ | $\sum(\Delta t_i)^3 \to 0$ |
| $(dW)^2 = dt$ | $T$ | $2\sum(\Delta t_i)^2 \to 0$ |
| $dW_i\,dW_j = \rho_{ij}\,dt$ | $\rho_{ij}T$ | $(1 + \rho_{ij}^2)\sum(\Delta t_k)^2 \to 0$ |

*Last row:* with $\epsilon_2 = \rho\epsilon_1 + \sqrt{1-\rho^2}\,v$, $\mathbb{E}[\epsilon_1^2\epsilon_2^2] = 3\rho^2 + (1 - \rho^2) = 1 + 2\rho^2$. Subtracting $\rho^2$ gives variance $1 + \rho^2$ per unit of $(\Delta t)^2$. Setting $\rho = 1$ recovers the factor 2.

**Practical meaning.** For $d\ln S = (\mu - \sigma^2/2)\,dt + \sigma\,dW$, the drift contributes nothing and $\sum(\Delta\ln S)^2 \to \sigma^2T$. This is why **realized variance** from high-frequency data estimates $\sigma^2T$. In practice, microstructure noise such as bid–ask bounce limits how finely one can sample.

### 11.2 The Itô Integral and the Isometry
The **Itô integral** evaluates the integrand at the **left** end of each interval:
$$\int_0^Tf_t\,dW_t = \lim\sum_if(t_i)\,[W(t_{i+1}) - W(t_i)]$$
For $f$ non-anticipating (known at time $t$) and square-integrable, two properties hold:

| Property | Statement |
|---|---|
| Martingale | $\mathbb{E}\left[\int_0^Tf\,dW\right] = 0$ |
| Isometry | $\mathbb{E}\left[\left(\int_0^Tf\,dW\right)^2\right] = \mathbb{E}\left[\int_0^Tf^2\,dt\right]$ |

*Why the isometry holds.* Square the discrete sum. For $i < j$, the cross term $\mathbb{E}[f_if_j\,\Delta W_i\,\Delta W_j]$ is zero, because $\Delta W_j$ has mean zero and is independent of everything known at $t_j$. The diagonal terms give $\sum\mathbb{E}[f_i^2]\Delta t_i$. $\blacksquare$

**The classic example.** Apply Itô's lemma to $G = W^2$ with $a = 0$, $b = 1$: $d(W^2) = dt + 2W\,dW$. Hence, with $W_0 = 0$,
$$\int_0^TW\,dW = \tfrac12W_T^2 - \tfrac12T$$
Ordinary calculus would miss $-\tfrac12T$. Check the mean: $\tfrac12(T - T) = 0$. Check the isometry: $\text{Var} = \tfrac14(2T^2) = \tfrac12T^2$, and $\int_0^T\mathbb{E}[W_t^2]\,dt = \int_0^Tt\,dt = \tfrac12T^2$.

### 11.3 Itô vs. Stratonovich, and Why Finance Must Use Itô

| | Itô, $\int f\,dW$ | Stratonovich, $\int f\circ dW$ |
|---|---|---|
| Integrand evaluated at | Left endpoint | Average of the endpoints (midpoint rule) |
| Non-anticipating? | Yes | No: uses the later value |
| Zero mean (martingale)? | Yes | Not in general |
| Chain rule | Itô's lemma, with the $\tfrac12$ term | Ordinary calculus |
| $\int_0^TW\,dW$ | $\tfrac12W_T^2 - \tfrac12T$ | $\tfrac12W_T^2$ |

**Conversion.** The two differ by half the covariation of integrand and integrator:
$$b(x)\circ dW = b(x)\,dW + \tfrac12b(x)b'(x)\,dt$$
For $b = \sigma S$ the correction is $\tfrac12\sigma^2S\,dt$, so the Stratonovich equation $dS = \mu S\,dt + \sigma S\circ dW$ is the Itô equation with drift $\mu + \tfrac12\sigma^2$. Always ask which convention an equation uses.

**The self-financing argument.** A trader chooses a holding $\phi_{t_i}$ at time $t_i$, *then* the price moves. With zero interest, the gain is an accounting identity:
$$V_T - V_0 = \sum_i\phi_{t_i}\,(S_{t_{i+1}} - S_{t_i}) \;\to\; \int_0^T\phi_t\,dS_t \quad\text{(Itô)}$$
The midpoint sum adds $\tfrac12\sum_i\Delta\phi_i\,\Delta S_i$, as though half of each rebalancing had been done *before* the price move that prompted it. That profit does not exist.

*Example.* Let $S = W$ (a driftless price, $T = 1$) and hold $\phi = W$. A fair game must have zero expected gain. With 100,000 paths of 252 steps:

| Evaluation point | Simulated mean gain | Theory |
|---|---|---|
| Left (Itô) | $-0.001$ | $0$ |
| Average (Stratonovich) | $0.499$ | $T/2$ |
| Right (full look-ahead) | $0.999$ | $T$ |

A backtest that fills orders at the price that generated the signal makes the same error. Physics often prefers Stratonovich, because real noise is smooth at short scales and the ordinary chain rule is convenient.

### 11.4 Multidimensional Itô, the Product Rule and Siegel's Paradox
**Vector form.** For $dx_i = a_i\,dt + b_i\,dW_i$ with $dW_i\,dW_j = \rho_{ij}\,dt$, keep every second-order term and apply the box rules:
$$dG = G_t\,dt + \sum_iG_{x_i}\,dx_i + \tfrac12\sum_{i,j}G_{x_ix_j}\,dx_i\,dx_j, \qquad dx_i\,dx_j = \rho_{ij}b_ib_j\,dt$$
This is (14A.10). In matrix form, with covariance matrix $C_{ij} = \rho_{ij}b_ib_j$, the drift is $G_t + a^\top\nabla G + \tfrac12\operatorname{tr}(C\,\nabla^2G)$.

**Product rule.** Set $G = XY$. Only the cross derivative survives at second order:
$$\boxed{\,d(XY) = X\,dY + Y\,dX + dX\,dY\,}$$
If $dX/X = \mu_X\,dt + \sigma_X\,dz_X$ and $dY/Y = \mu_Y\,dt + \sigma_Y\,dz_Y$ with correlation $\rho$:

| $G$ | Drift of $dG/G$ | Variance rate of $dG/G$ |
|---|---|---|
| $XY$ | $\mu_X + \mu_Y + \rho\sigma_X\sigma_Y$ | $\sigma_X^2 + \sigma_Y^2 + 2\rho\sigma_X\sigma_Y$ |
| $X/Y$ | $\mu_X - \mu_Y + \sigma_Y^2 - \rho\sigma_X\sigma_Y$ | $\sigma_X^2 + \sigma_Y^2 - 2\rho\sigma_X\sigma_Y$ |

The product covers a foreign asset converted at an exchange rate (quantos). The ratio covers exchange options and changes of numeraire.

**Siegel's paradox.** Let $S$ be the dollar price of a euro. Then $1/S$ has drift $\sigma^2 - \mu$, not $-\mu$. With $\mu = 0$, the euro has zero expected growth in dollars, yet the dollar has expected growth $\sigma^2 > 0$ in euros. Both are true, because $1/S$ is convex. "Expected growth" depends on the unit of account.

### 11.5 Kolmogorov Backward and Forward (Fokker–Planck) Equations
Let $dx = a(x,t)\,dt + b(x,t)\,dW$, with transition density $p(y, T \mid x, t)$. Define the **generator**
$$\mathcal{L}u = a\,\frac{\partial u}{\partial x} + \frac12b^2\,\frac{\partial^2u}{\partial x^2}$$
Itô's lemma says exactly that the drift of $u(x_t, t)$ is $u_t + \mathcal{L}u$.

**Backward equation (start point varies).** Let $u(x, t) = \mathbb{E}[g(x_T) \mid x_t = x]$.
1. By iterated expectations, $u(x_t, t)$ is a martingale: today's forecast of tomorrow's forecast is today's forecast.
2. A martingale has zero drift, so by Itô's lemma
$$\boxed{\,\frac{\partial u}{\partial t} + a\frac{\partial u}{\partial x} + \frac12b^2\frac{\partial^2u}{\partial x^2} = 0, \qquad u(x, T) = g(x)\,}$$
3. This holds for every $g$, so $p(y, T \mid x, t)$ itself satisfies it in the variables $(x, t)$.

**Forward equation (end point varies).** Take a smooth test function $h$ that vanishes outside a bounded region.
1. Itô's lemma and the zero mean of the $dW$ term give
$$\frac{d}{dT}\int h(y)\,p\,dy = \int\left[a\,h'(y) + \tfrac12b^2h''(y)\right]p\,dy$$
2. Integrate by parts, once on the first term and twice on the second. The boundary terms vanish:
$$\int h\,\frac{\partial p}{\partial T}\,dy = \int h\left[-\frac{\partial(ap)}{\partial y} + \frac12\frac{\partial^2(b^2p)}{\partial y^2}\right]dy$$
3. Since $h$ is arbitrary,
$$\boxed{\,\frac{\partial p}{\partial T} = -\frac{\partial}{\partial y}\left[a(y,T)\,p\right] + \frac12\frac{\partial^2}{\partial y^2}\left[b(y,T)^2\,p\right]\,}$$

In the forward equation the coefficients sit *inside* the derivatives; in the backward equation they sit outside.

| | Backward | Forward |
|---|---|---|
| Variables | Today's state $(x, t)$ | Future state $(y, T)$ |
| Data given | Payoff at $T$ | Point mass at today's $x$ |
| One solve gives | One payoff, all starting points | All payoffs, one starting point |
| Finance use | Option pricing PDEs | Calibration, e.g. local volatility (Dupire) |

**Three examples.**

| Process | Forward equation | Solution |
|---|---|---|
| Wiener | $p_T = \tfrac12p_{yy}$ (heat equation) | $\phi(x, T - t)$ density |
| GBM | $p_T = -\mu(yp)_y + \tfrac12\sigma^2(y^2p)_{yy}$ | Lognormal density of Section 8 |
| Vasicek, $dr = a(b-r)\,dt + \sigma\,dW$ | $p_T = -[a(b-y)p]_y + \tfrac12\sigma^2p_{yy}$ | Normal; as $T \to \infty$, $\phi(b,\ \sigma^2/2a)$ |

*Vasicek's long-run density:* set $p_T = 0$ and integrate once, giving $a(b - y)p = \tfrac12\sigma^2p'$. Then $p \propto \exp[-a(y-b)^2/\sigma^2]$, a normal density with variance $\sigma^2/2a$.

The lognormal density was substituted into both GBM equations with a computer algebra system. The residuals were zero to rounding error.

### 11.6 Feynman–Kac and the Bridge to Black–Scholes–Merton
**Theorem.** Under regularity conditions, the solution of
$$f_t + a f_x + \tfrac12b^2f_{xx} = rf, \qquad f(x, T) = g(x)$$
is
$$\boxed{\,f(x, t) = \mathbb{E}\left[e^{-\int_t^Tr\,ds}\,g(x_T) \,\Big|\, x_t = x\right]\,}, \qquad dx = a\,dt + b\,dW$$

*Proof* (constant $r$). Apply Itô's lemma to $M_s = e^{-rs}f(x_s, s)$:
$$dM = e^{-rs}\underbrace{\left[f_s + af_x + \tfrac12b^2f_{xx} - rf\right]}_{=\,0}ds + e^{-rs}bf_x\,dW$$
So $M$ is a martingale (given integrability), $M_t = \mathbb{E}_t[M_T]$, and dividing by $e^{-rt}$ gives the result. $\blacksquare$ With $r = 0$ this is the backward equation.

**Where the pricing PDE comes from.** Let $f(S, t)$ be a derivative's price. Form the portfolio $\Pi = -f + f_SS$ (short one derivative, long $f_S$ shares). Itô's lemma gives
$$d\Pi = -df + f_S\,dS = \left(-f_t - \tfrac12f_{SS}\sigma^2S^2\right)dt$$
**Both $dz$ and $\mu$ have cancelled.** The portfolio is instantaneously riskless, so it must earn $r$: $d\Pi = r\Pi\,dt$. Therefore
$$\boxed{\,\frac{\partial f}{\partial t} + rS\frac{\partial f}{\partial S} + \frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2} = rf\,}$$

Match this to Feynman–Kac: $a = rS$ and $b = \sigma S$. The PDE contains $r$ where the real-world drift would have $\mu$. The option value is therefore an expectation for a stock that grows at $r$: $f = e^{-r(T-t)}\,\mathbb{E}^*[\text{payoff}]$.

*Check:* for a European call with $S_0 = K = 100$, $r = 5\%$, $\sigma = 30\%$, $T = 1$, the Black–Scholes–Merton formula gives 14.23. Taking the expectation with $\mu = 15\%$ and discounting at 5% would give 21.44, which is wrong.

### 11.7 Girsanov's Theorem: Change the Drift, Keep the Volatility
**Statement.** Let $W$ be a Wiener process under $P$ and let $\theta$ be non-anticipating and satisfy an integrability condition (Novikov's is sufficient). Define
$$\tilde W_t = W_t + \int_0^t\theta_s\,ds, \qquad \frac{dQ}{dP} = \exp\left(-\int_0^T\theta_s\,dW_s - \tfrac12\int_0^T\theta_s^2\,ds\right)$$
Then $\tilde W$ is a Wiener process under $Q$.

*Check for constant $\theta$.* For any $u$,
$$\mathbb{E}^Q[e^{u\tilde W_T}] = \mathbb{E}^P\left[e^{-\theta W_T - \frac12\theta^2T + uW_T + u\theta T}\right] = e^{\frac12(u-\theta)^2T - \frac12\theta^2T + u\theta T} = e^{\frac12u^2T}$$
This is the moment generating function of $\phi(0, T)$, as required.

**Application.** Substitute $dW = d\tilde W - \theta\,dt$ into $dS/S = \mu\,dt + \sigma\,dW$:
$$\frac{dS}{S} = (\mu - \sigma\theta)\,dt + \sigma\,d\tilde W$$
Choosing $\theta = (\mu - r)/\sigma$, the **market price of risk**, makes the drift $r$. This is the link to $\lambda$ in Question 14.5.

**Why $\sigma$ cannot change.** Since $\int\theta\,ds$ is smooth, $(d\tilde W)^2 = (dW + \theta\,dt)^2 = dt$. More deeply, $\sigma^2$ is the quadratic variation of $\ln S$ per unit time, which can be read off *a single path*. Reweighting the probabilities of paths cannot change what is visible on each one. Two models with different constant $\sigma$ put their probability on disjoint sets of paths, so no density $dQ/dP$ connects them.

**Numerical check** ($S_0 = K = 100$, $\mu = 15\%$, $r = 5\%$, $\sigma = 30\%$, $T = 1$, so $\theta = 0.333$). Two million paths are simulated with the *real-world* drift and then reweighted by $dQ/dP$:

| Quantity | Reweighted simulation | Theory under $Q$ |
|---|---|---|
| $\mathbb{E}[dQ/dP]$ | 1.0004 | 1 |
| $\mathbb{E}^Q[S_T]$ | 105.13 | $100e^{0.05} = 105.13$ |
| $Q(S_T > 100)$ | 0.5065 | $N(d_2) = 0.5066$ |
| Call price | 14.21 | 14.23 |

Under $P$ the exercise probability is 63.7%. The payoffs on each path are the same; only the weights differ.

### 11.8 Mean-Reverting Processes: OU/Vasicek, CIR and Log-OU
GBM is solved by a transformation ($\ln S$) that makes the coefficients constant. Mean-reverting processes yield to the **integrating factor** $e^{at}$.

**Ornstein–Uhlenbeck / Vasicek.** $dr = a(b - r)\,dt + \sigma\,dz$. Let $G = e^{at}r$:
$$dG = ae^{at}r\,dt + e^{at}\left[a(b-r)\,dt + \sigma\,dz\right] = abe^{at}\,dt + \sigma e^{at}\,dz$$
The $r$ terms cancel. Integrating,
$$r_T = b + (r_0 - b)e^{-aT} + \sigma\int_0^Te^{-a(T-u)}\,dz(u)$$
By the isometry, $r_T$ is normal with
$$\text{mean} = b + (r_0 - b)e^{-aT}, \qquad \text{variance} = \frac{\sigma^2}{2a}\left(1 - e^{-2aT}\right)$$
Deviations from $b$ have a half-life of $\ln2/a$.

**Cox–Ingersoll–Ross (CIR).** $dr = a(b - r)\,dt + \sigma\sqrt r\,dz$. The mean is the same as Vasicek's, because the noise has zero mean. For the variance, apply Itô's lemma to $r^2$:
$$d(r^2) = \left[2ar(b - r) + \sigma^2r\right]dt + 2\sigma r^{3/2}\,dz$$
Take expectations and solve the linear equation for $\mathbb{E}[r^2]$, which leads to
$$\text{Var}(r_T) = \frac{r_0\sigma^2}{a}\left(e^{-aT} - e^{-2aT}\right) + \frac{b\sigma^2}{2a}\left(1 - e^{-aT}\right)^2$$
If the **Feller condition** $2ab \ge \sigma^2$ holds and $r_0 > 0$, the process never reaches zero.

*Example:* $a = 0.3$, $b = 5\%$, $r_0 = 2\%$ (half-life 2.31 years), with $\sigma = 1\%$ for Vasicek and $\sigma = 5\%$ for CIR. The Feller condition holds: $0.03 \ge 0.0025$.

| $T$ | Mean (both) | SD, Vasicek | SD, CIR | *Vasicek if $\sqrt T$ rule held* |
|---|---|---|---|---|
| 1 | 2.78% | 0.87% | 0.68% | *1.00%* |
| 5 | 4.33% | 1.26% | 1.24% | *2.24%* |
| 30 | 5.00% | 1.29% | 1.44% | *5.48%* |

Uncertainty **levels off** instead of growing like $\sqrt T$. That rule needs independent, identically distributed increments, and mean reversion breaks it.

**Log-OU (exponential OU; Schwartz's one-factor commodity model).** Let $x = \ln S$ with $dx = a(\theta - x)\,dt + \sigma\,dz$. Itô's lemma on $S = e^x$ gives
$$\frac{dS}{S} = \left[a(\theta - \ln S) + \tfrac12\sigma^2\right]dt + \sigma\,dz$$
The price is lognormal and positive, but it mean-reverts. With $S_0 = 40$, $e^\theta = 60$, $a = 1$ and $\sigma = 35\%$:

| $T$ | Median | Mean | SD of $\ln S_T$ | *GBM: $\sigma\sqrt T$* |
|---|---|---|---|---|
| 0.25 | 43.75 | 44.28 | 0.155 | *0.175* |
| 1 | 51.69 | 53.07 | 0.230 | *0.350* |
| 5 | 59.84 | 61.70 | 0.247 | *0.783* |

This explains why long-dated commodity futures are usually less volatile than short-dated ones.

**Comparison:**

| Model | Noise term | Can the variable go negative? | Distribution | Typical use |
|---|---|:---:|---|---|
| OU / Vasicek | $\sigma\,dz$ | Yes | Normal | Interest rates, spreads |
| CIR | $\sigma\sqrt r\,dz$ | No | Scaled non-central chi-squared | Rates, variance (Heston) |
| Log-OU | $\sigma S\,dz$ | No | Lognormal | Commodities, volatility |
| Question 14.8 | $rc\,dz$ | No | No simple form | Short rate |

### 11.9 First-Passage Probabilities: Question 14.2 Done as a Risk Manager Would
Question 14.2 asks for the probability of negative cash *at the end* of the year. A treasurer cares whether it goes negative *at any time during* the year.

For $dx = \mu\,dt + b\,dz$ starting at $x_0 > 0$, the reflection principle (plus a drift adjustment) gives
$$P\left(\min_{0\le t\le T}x_t \le 0\right) = N\left(\frac{-x_0 - \mu T}{b\sqrt T}\right) + e^{-2\mu x_0/b^2}N\left(\frac{-x_0 + \mu T}{b\sqrt T}\right)$$
With $\mu = 0$ this is $2N(-x_0/b\sqrt T)$: exactly **twice** the end-of-period probability. The reason is that after hitting zero, a driftless path is equally likely to finish above or below it.

With $\mu = 0.5$, $b^2 = 4$, $T = 4$ quarters:

| Initial cash | $P$(negative at year-end) | $P$(negative at some point) |
|---|---|---|
| $\$4.58$m (answer to 14.2) | 5.0% | **13.3%** |
| **\$6.24m** | 1.97% | 5.0% |

Monitoring continuously raises the requirement by over a third. The same mathematics prices **barrier options** (Chapter 26) and drives first-passage credit models.

### 11.10 Discretization Error: Three Ways to Simulate GBM
| Scheme | One step |
|---|---|
| **Euler** (equation 14.8) | $S \leftarrow S(1 + \mu\Delta t + \sigma\epsilon\sqrt{\Delta t})$ |
| **Milstein** | Euler $+\; \tfrac12\sigma^2S(\epsilon^2 - 1)\Delta t$ |
| **Exact log** | $S \leftarrow S\exp[(\mu - \sigma^2/2)\Delta t + \sigma\epsilon\sqrt{\Delta t}]$ |

The Milstein term is the difference between the actual $\epsilon^2\Delta t$ and its mean, the very quantity Itô's lemma discards in the limit. Average pathwise error $E|S_T^{\text{scheme}} - S_T^{\text{exact}}|$, with $S_0 = 100$, $\mu = 15\%$, $\sigma = 30\%$, $T = 1$ and 200,000 paths:

| Steps | Euler | Milstein | Exact log | Euler's bias in $E(S_T)$ |
|---|---|---|---|---|
| 4 | 2.825 | 1.035 | 0 | $-0.318$ |
| 16 | 1.464 | 0.272 | 0 | $-0.081$ |
| 64 | 0.734 | 0.069 | 0 | $-0.020$ |
| 256 | 0.368 | 0.017 | 0 | $-0.005$ |

Quadrupling the steps halves Euler's pathwise error (order $\sqrt{\Delta t}$) and quarters Milstein's (order $\Delta t$). Euler's bias in the *mean* also shrinks at order $\Delta t$. For GBM, simulate $\ln S$ and there is no error at all. Euler can also produce a negative price when $\epsilon$ is extremely negative; the log scheme cannot.

### 11.11 Why $\mu$ Is Nearly Unobservable and $\sigma$ Is Not
| Parameter | Approximate standard error | Improves with | Example ($\sigma = 30\%$) |
|---|---|---|---|
| Mean log return $\mu - \sigma^2/2$ | $\sigma/\sqrt T$ | **Length** of history only | 10 years: 9.5%. 100 years: 3.0% |
| $\sigma$ | $\sigma/\sqrt{2n}$ | **Number** of observations | 252 daily returns: 1.3% |

The estimate of mean log return is $(\ln S_T - \ln S_0)/T$. It uses only the two endpoints, so sampling more often adds nothing. To estimate it to within $\pm5\%$ with 95% confidence takes $(1.96 \times 0.30/0.05)^2 \approx 138$ years of data. Derivatives pricing needs only the parameter that *can* be measured.

### 11.12 Why Fractional Brownian Motion Allows Arbitrage in a Traded Price
**Quadratic variation of fBm.** Over $[0, T]$ with $n$ steps, $\mathbb{E}\sum(\Delta X)^2 = \sigma^2n(T/n)^{2H}$. As $n \to \infty$:

| $H$ | Quadratic variation | Consequence |
|---|---|---|
| $H < 0.5$ | $\infty$ | Itô's lemma does not apply |
| $H = 0.5$ | $\sigma^2T$ | Standard Itô calculus |
| $H > 0.5$ | $0$ | Ordinary calculus applies, with no $\tfrac12$ term |

For $H \ne 0.5$, fBm is **not a semimartingale**. No-arbitrage theory requires a traded price to be one (Delbaen and Schachermayer), so trouble is guaranteed. For $H > 0.5$ the arbitrage can be written down.

**An explicit strategy.** Take zero interest and hold $\phi_t = 2(S_t - S_0)$ shares, financed by borrowing. The discrete gain is an exact algebraic identity:
$$\sum_i2(S_{t_i} - S_0)\,\Delta S_i = (S_T - S_0)^2 - \sum_i(\Delta S_i)^2$$
- **$H > 0.5$:** the last sum tends to 0, so the gain tends to $(S_T - S_0)^2 \ge 0$. The strategy costs nothing, never loses in the limit, and almost surely wins.
- **$H = 0.5$:** the last sum tends to the quadratic variation, which exactly offsets the expected gain. This is the Itô term at work.

*Simulation.* Let $S = 100 + 30X$, where $X$ is fBm with $\sigma = T = 1$. The expected gain is $900(1 - n^{1-2H})$.

| $H$ | $n$ | Theoretical mean gain | Simulated mean gain | Simulated $P(\text{loss})$ |
|---|---|---|---|---|
| 0.9 | 250 | 889 | 906 | 7.0% |
| 0.9 | 1,000 | 896 | 900 | 4.4% |
| 0.7 | 250 | 801 | 809 | 25.5% |
| 0.7 | 1,000 | 843 | 842 | 19.9% |
| 0.5 | 250 | 0 | $-3$ | 68.5% |
| 0.5 | 1,000 | 0 | 4 | 68.1% |

For $H > 0.5$ the probability of a loss shrinks as trading becomes more frequent. For $H = 0.5$ it does not: a loss occurs roughly when $\epsilon^2 < 1$, which has probability 68.3%.

**The literature.** Rogers (1997) showed that fBm models of a stock price admit arbitrage. Cheridito (2003) constructed arbitrage strategies for fBm models, and showed that requiring a minimum time between trades, however small, rules arbitrage out. Proportional transaction costs can also remove it (Guasoni, 2006). The arbitrage therefore depends on frictionless, arbitrarily fast trading. Statistical predictability would remain.

### 11.13 Rough Volatility and the Rough Bergomi Model
**Why volatility is different.** Spot volatility is not a traded asset, so nobody can hold $\phi$ units of it and run the strategy above. The stock price remains a semimartingale driven by an ordinary Wiener process, and no-arbitrage pricing survives.

**Evidence.** Gatheral, Jaisson and Rosenbaum ("Volatility Is Rough," *Quantitative Finance*, 2018) found that increments of log realized volatility scale like fBm with $H$ of about 0.1. The size of the effect is debated: Cont and Das argue that estimation error in realized volatility can itself make volatility look rough.

**Rough Bergomi** (Bayer, Friz and Gatheral, 2016). With zero rates,
$$\frac{dS_t}{S_t} = \sqrt{v_t}\,dZ_t, \qquad v_t = \xi_0(t)\exp\left(\eta\tilde W^H_t - \tfrac12\eta^2t^{2H}\right), \qquad \tilde W^H_t = \sqrt{2H}\int_0^t(t-s)^{H-1/2}\,dW_s$$
with $dZ\,dW = \rho\,dt$.

- **Variance.** By the isometry, $\text{Var}(\tilde W^H_t) = 2H\int_0^t(t-s)^{2H-1}\,ds = t^{2H}$, the same as fBm.
- **Not exactly fBm.** $\tilde W^H$ is a *Riemann–Liouville* (Volterra) process. It has the roughness and variance of fBm, but its increments are not stationary.
- **Fits the forward variance curve.** $\mathbb{E}[v_t] = \xi_0(t)$, because the exponential has mean 1.
- **Non-Markov.** The kernel $(t-s)^{H-1/2}$ remembers the whole path. There is no low-dimensional pricing PDE, so Monte Carlo is the standard method.

**What roughness buys.** Rough models produce an at-the-money skew that behaves like $T^{H-1/2}$ for short maturities, whereas a one-factor diffusive volatility model gives a skew that tends to a constant. The middle column shows the power law relative to its one-year value. The last two show the standard deviation of $\ln v_T$, equal to $\eta T^H$, for an illustrative $\eta = 1.9$:

| Maturity $T$ | Skew factor $T^{-0.4}$ ($H = 0.1$) | $\eta T^{0.1}$ ($H = 0.1$) | $\eta T^{0.5}$ ($H = 0.5$) |
|---|---|---|---|
| 1 day (1/252) | 9.13 | 1.09 | 0.12 |
| 1 week (1/52) | 4.86 | 1.28 | 0.26 |
| 1 month | 2.70 | 1.48 | 0.55 |
| 3 months | 1.74 | 1.65 | 0.95 |
| 1 year | 1.00 | 1.90 | 1.90 |

With $H = 0.1$, volatility is already highly uncertain after one day. That is what steepens the short-dated smile. Hull adds rough volatility models to **Chapter 27** in this edition.

---

## 12. Complete Worked Solutions to All Practice Questions (14.1–14.15)

*Problem statements follow Hull's wording (pp. 333–335), with mathematical symbols restored. Numerical answers were checked in Python.*

---

### Question 14.1
**Problem:** Can a trading rule based on the past history of a stock's price ever produce returns that are consistently above average? Discuss.

**Solution:**
Not if the weak form of market efficiency holds. The current price then already reflects everything in past prices, and the price process is Markov.

If a rule did work, traders would adopt it, and their buying and selling would move prices until the profit disappeared. Three qualifications matter:
1. **Risk.** A rule may earn high average returns simply by taking more non-diversifiable risk. The fair comparison is *risk-adjusted* and after costs.
2. **Luck.** Among many rules tested, some will look good by chance. The word "consistently" is essential.
3. **Temporary inefficiency.** An undiscovered pattern could pay for a while. Competition is what erodes it.

---

### Question 14.2
**Problem:** A company's cash position, measured in millions of dollars, follows a generalized Wiener process with a drift rate of 0.5 per quarter and a variance rate of 4.0 per quarter. How high does the company's initial cash position have to be for the company to have a less than 5% chance of a negative cash position by the end of 1 year?

**Solution:**
Work in quarters: $T = 4$. With initial position $x$, the year-end position is
$$\phi(x + 0.5 \times 4,\; 4.0 \times 4) = \phi(x + 2.0,\; 16)$$
The standard deviation is 4. We need
$$N\left(-\frac{x + 2.0}{4}\right) < 0.05 \implies \frac{x + 2.0}{4} > 1.645 \implies x > 4.58$$
The initial cash position must exceed **\$4.58 million**.

*Extension:* to keep the probability of going negative *at any time* in the year under 5%, about \$6.24 million is needed (Section 11.9).

---

### Question 14.3
**Problem:** Variables $X_1$ and $X_2$ follow generalized Wiener processes, with drift rates $\mu_1$ and $\mu_2$ and variances $\sigma_1^2$ and $\sigma_2^2$. What process does $X_1 + X_2$ follow if:
- (a) The changes in $X_1$ and $X_2$ in any short interval of time are uncorrelated?
- (b) There is a correlation $\rho$ between the changes in $X_1$ and $X_2$ in any short time interval?

**Solution:**
Over a short interval, the change in the sum is
$$(\mu_1 + \mu_2)\Delta t + (\sigma_1\epsilon_1 + \sigma_2\epsilon_2)\sqrt{\Delta t}$$
A sum of jointly normal variables is normal, and the parameters are constant, so in both cases $X_1 + X_2$ is a **generalized Wiener process** with drift $\mu_1 + \mu_2$.

| Case | Variance rate |
|---|---|
| (a) Uncorrelated | $\sigma_1^2 + \sigma_2^2$ |
| (b) Correlation $\rho$ | $\sigma_1^2 + \sigma_2^2 + 2\rho\sigma_1\sigma_2$ |

In case (a), changes over any longer period $T$ are $\phi\left((\mu_1+\mu_2)T, (\sigma_1^2+\sigma_2^2)T\right)$; case (b) replaces the variance accordingly.

---

### Question 14.4
**Problem:** Consider a variable $S$ that follows the process
$$dS = \mu\,dt + \sigma\,dz$$
For the first three years, $\mu = 2$ and $\sigma = 3$; for the next three years, $\mu = 3$ and $\sigma = 4$. If the initial value of the variable is 5, what is the probability distribution of the value of the variable at the end of year 6?

**Solution:**

| Period | Mean change | Variance of change |
|---|---|---|
| Years 1–3 | $2 \times 3 = 6$ | $3^2 \times 3 = 27$ |
| Years 4–6 | $3 \times 3 = 9$ | $4^2 \times 3 = 48$ |
| **Total** | **15** | **75** |

The two changes are independent normals, so means and variances add:
$$S_6 \sim \phi(5 + 15,\; 75) = \mathbf{\phi(20,\, 75)}$$
The standard deviation is $\sqrt{75} = 8.66$. Do not add the standard deviations ($5.20 + 6.93$).

---

### Question 14.5
**Problem:** Suppose that $G$ is a function of a stock price $S$ and time. Suppose that $\sigma_S$ and $\sigma_G$ are the volatilities of $S$ and $G$. Show that, when the expected return of $S$ increases by $\lambda\sigma_S$, the growth rate of $G$ increases by $\lambda\sigma_G$, where $\lambda$ is a constant.

**Solution:**
From Itô's lemma, matching the $dz$ terms, the volatility of $G$ satisfies
$$\sigma_GG = \frac{\partial G}{\partial S}\sigma_SS$$
The expected drift of $G$ is
$$\frac{\partial G}{\partial S}\mu S + \frac{\partial G}{\partial t} + \frac12\frac{\partial^2G}{\partial S^2}\sigma_S^2S^2$$
Only the first term contains $\mu$. When $\mu$ rises by $\lambda\sigma_S$, the drift of $G$ rises by
$$\frac{\partial G}{\partial S}\lambda\sigma_SS = \lambda\sigma_GG$$
Dividing by $G$, the **growth rate** of $G$ rises by $\lambda\sigma_G$. $\blacksquare$

*Why it matters:* $\lambda$ is a change in the *market price of risk*. All assets driven by the same $dz$ earn the same extra return per unit of volatility. This is the basis of risk-neutral valuation. (If $\partial G/\partial S < 0$, as for a put, $\sigma_G$ here is signed and negative.)

---

### Question 14.6
**Problem:** Stock A and stock B both follow geometric Brownian motion. Changes in any short interval of time are uncorrelated with each other. Does the value of a portfolio consisting of one of stock A and one of stock B follow geometric Brownian motion? Explain your answer.

**Solution:**
**No.** With
$$dS_A = \mu_AS_A\,dt + \sigma_AS_A\,dz_A, \qquad dS_B = \mu_BS_B\,dt + \sigma_BS_B\,dz_B$$
the portfolio value $\Pi = S_A + S_B$ satisfies
$$d\Pi = (\mu_AS_A + \mu_BS_B)\,dt + \sigma_AS_A\,dz_A + \sigma_BS_B\,dz_B$$
For GBM, the drift must be a constant times $\Pi$ and the variance rate a constant times $\Pi^2$. Neither holds:
- $\mu_AS_A + \mu_BS_B$ is proportional to $S_A + S_B$ only if $\mu_A = \mu_B$.
- The variance rate is $\sigma_A^2S_A^2 + \sigma_B^2S_B^2$, which is not proportional to $(S_A + S_B)^2$, *even if the two stocks have identical parameters*.

The portfolio's volatility changes as its weights drift. With $\sigma_A = 20\%$ and $\sigma_B = 40\%$:

| Weight in A | 20% | 50% | 80% |
|---|---|---|---|
| Portfolio volatility | 32.2% | 22.4% | 17.9% |

*Practical consequence:* if stocks are lognormal, an index of them is not exactly lognormal. Treating both as GBM is an approximation. A portfolio *continuously rebalanced* to constant weights would follow GBM.

---

### Question 14.7
**Problem:** The process for the stock price in equation (14.8) is
$$\Delta S = \mu S\,\Delta t + \sigma S\epsilon\sqrt{\Delta t}$$
where $\mu$ and $\sigma$ are constant. Explain carefully the difference between this model and each of the following:
$$\Delta S = \mu\,\Delta t + \sigma\epsilon\sqrt{\Delta t}$$
$$\Delta S = \mu S\,\Delta t + \sigma\epsilon\sqrt{\Delta t}$$
$$\Delta S = \mu\,\Delta t + \sigma S\epsilon\sqrt{\Delta t}$$
Why is the model in equation (14.8) a more appropriate model of stock price behavior than any of these three alternatives?

**Solution:**

| Model | Expected change | Variability | Problem |
|---|---|---|---|
| **(14.8)** $\mu S\Delta t + \sigma S\epsilon\sqrt{\Delta t}$ | Constant in **percent** | Constant in **percent** | None of those below |
| (i) $\mu\Delta t + \sigma\epsilon\sqrt{\Delta t}$ | Constant in **dollars** | Constant in **dollars** | Expected return and risk both fall as the price rises; the price can go negative |
| (ii) $\mu S\Delta t + \sigma\epsilon\sqrt{\Delta t}$ | Constant in percent | Constant in dollars | Percentage risk explodes at low prices; the price can go negative |
| (iii) $\mu\Delta t + \sigma S\epsilon\sqrt{\Delta t}$ | Constant in dollars | Constant in percent | Expected percentage return shrinks as the price rises |

Model (14.8) is the most appropriate because investors care about percentage returns. The expected return they require, and their uncertainty about it, should not depend on whether the share price happens to be $\$10$ or $\$50$. A stock split, for example, should not change either one.

---

### Question 14.8
**Problem:** It has been suggested that the short-term interest rate $r$ follows the stochastic process
$$dr = a(b - r)\,dt + rc\,dz$$
where $a$, $b$, $c$ are positive constants and $dz$ is a Wiener process. Describe the nature of this process.

**Solution:**
- **Drift $a(b-r)$: mean reversion.** When $r > b$ the drift is negative; when $r < b$ it is positive. The rate is pulled toward the long-run level $b$ at speed $a$.
- **Noise $rc\,dz$:** the standard deviation of a change is proportional to $r$. Equivalently, the *percentage* volatility of $r$ is the constant $c$, as for a stock.
- **Positivity:** as $r \to 0$ the noise vanishes and the drift tends to $ab > 0$, pushing the rate back up. The rate stays positive.

So the short rate has constant proportional volatility and reverts to $b$. Taking expectations, $E(r_T) = b + (r_0 - b)e^{-aT}$, whatever the value of $c$.

---

### Question 14.9
**Problem:** Suppose that a stock price $S$ follows geometric Brownian motion with expected return $\mu$ and volatility $\sigma$:
$$dS = \mu S\,dt + \sigma S\,dz$$
What is the process followed by the variable $S^n$? Show that $S^n$ also follows geometric Brownian motion.

**Solution:**
Let $G = S^n$:
$$\frac{\partial G}{\partial t} = 0, \qquad \frac{\partial G}{\partial S} = nS^{n-1}, \qquad \frac{\partial^2G}{\partial S^2} = n(n-1)S^{n-2}$$
Itô's lemma gives
$$dG = \left[\mu nS^n + \tfrac12n(n-1)\sigma^2S^n\right]dt + n\sigma S^n\,dz$$
$$\boxed{\,dG = \left[n\mu + \tfrac12n(n-1)\sigma^2\right]G\,dt + n\sigma G\,dz\,}$$
Both coefficients are constants times $G$, so $S^n$ follows **GBM** with expected return $n\mu + \tfrac12n(n-1)\sigma^2$ and volatility $n\sigma$ ($|n|\sigma$ if $n < 0$).

*Consequence:* $E(S_T^n) = S_0^n\exp\left\{\left[n\mu + \tfrac12n(n-1)\sigma^2\right]T\right\}$. With $n = 2$ this gives the variance of $S_T$ used in Section 8.3.

---

### Question 14.10
**Problem:** Suppose that $x$ is the yield to maturity with continuous compounding on a zero-coupon bond that pays off $\$1$ at time $T$. Assume that $x$ follows the process
$$dx = a(x_0 - x)\,dt + \sigma x\,dz$$
where $a$, $x_0$, and $\sigma$ are positive constants and $dz$ is a Wiener process. What is the process followed by the bond price?

**Solution:**
The price is $B = e^{-x(T-t)}$, so
$$\frac{\partial B}{\partial t} = xB, \qquad \frac{\partial B}{\partial x} = -(T-t)B, \qquad \frac{\partial^2B}{\partial x^2} = (T-t)^2B$$
By Itô's lemma, with drift $a(x_0 - x)$ and noise coefficient $\sigma x$:
$$\boxed{\,dB = \left[-a(x_0 - x)(T-t) + x + \tfrac12\sigma^2x^2(T-t)^2\right]B\,dt - \sigma x(T-t)B\,dz\,}$$

**Reading the terms:**

| Term | Meaning |
|---|---|
| $-a(x_0 - x)(T-t)$ | Expected yield change times duration |
| $x$ | Carry: the bond accretes at its yield |
| $\tfrac12\sigma^2x^2(T-t)^2$ | Convexity gain |
| $-\sigma x(T-t)$ | Price volatility = duration × yield volatility; negative because price falls when yield rises |

The volatility goes to zero as $t \to T$, as it must: the bond pays exactly $\$1$ at maturity ("pull to par").

---

### Question 14.11
**Problem:** A stock whose price is $\$30$ has an expected return of 9% and a volatility of 20%. In Excel, simulate the stock price path over 5 years using monthly time steps and random samples from a normal distribution. Chart the simulated stock price path. By hitting F9, observe how the path changes as the random samples change.

**Solution:**
With $\Delta t = 1/12$, equation (14.8) becomes
$$\Delta S = \frac{0.09}{12}S + 0.20\sqrt{\tfrac1{12}}\,S\epsilon = 0.0075S + 0.0577S\epsilon$$

**Spreadsheet layout:**

| Cell | Content |
|---|---|
| A2, A3, … A62 | `0`, `=A2+1/12`, … (61 rows, 60 steps) |
| B2 | `30` |
| B3 (Euler, copy down) | `=B2*(1+0.09/12+0.2*SQRT(1/12)*NORM.S.INV(RAND()))` |
| or B3 (exact, copy down) | `=B2*EXP((0.09-0.2^2/2)/12+0.2*SQRT(1/12)*NORM.S.INV(RAND()))` |

Chart column B against column A as a line, and press F9 to resample. Paths should be consistent with the theoretical distribution at year 5:

| Mean | Median | Standard deviation | 95% interval |
|---|---|---|---|
| $30e^{0.45} = \$47.05$ | $30e^{0.35} = \$42.57$ | $\$22.14$ | $\$17.72$ to $\$102.28$ |

The width of that interval is the lesson of the exercise: individual paths look nothing like a smooth 9% growth curve.

---

### Question 14.12
**Problem:** Suppose that a stock price has an expected return of 16% per annum and a volatility of 30% per annum. When the stock price at the end of a certain day is $\$50$, calculate the following:
- (a) The expected stock price at the end of the next day
- (b) The standard deviation of the stock price at the end of the next day
- (c) The 95% confidence limits for the stock price at the end of the next day.

**Solution:**
The question does not fix the day count. Using **252 trading days**, the convention for volatility in Chapter 15, $\Delta t = 1/252$ and
$$\frac{\Delta S}{S} \sim \phi\left(\frac{0.16}{252},\; \frac{0.09}{252}\right)$$

| | 252 trading days | 365 calendar days |
|---|---|---|
| (a) Expected price | $50(1 + 0.16/252) = \mathbf{50.032}$ | 50.022 |
| (b) Standard deviation | $50 \times 0.30/\sqrt{252} = \mathbf{0.945}$ | 0.785 |
| (c) 95% limits | $50.032 \pm 1.96 \times 0.945 = \mathbf{48.18}$ **to** $\mathbf{51.88}$ | 48.48 to 51.56 |

The 365-day column is shown because some answer sources use calendar days. State your convention.

*Accuracy check:* the exact lognormal limits with 252 days are 48.20 and 51.91. Over one day the normal approximation is accurate to within a few cents.

---

### Question 14.13
**Problem:** Suppose that $x$ is the yield on a perpetual government bond that pays interest at the rate of $\$1$ per annum. Assume that $x$ is expressed with continuous compounding, that interest is paid continuously on the bond, and that $x$ follows the process
$$dx = a(x_0 - x)\,dt + \sigma x\,dz$$
where $a$, $x_0$, and $\sigma$ are positive constants, and $dz$ is a Wiener process. What is the process followed by the bond price? What is the expected instantaneous return (including interest and capital gains) to the holder of the bond?

**Solution:**
The price is the value of a perpetuity:
$$B = \int_0^\infty e^{-xt}\,dt = \frac1x, \qquad \frac{\partial B}{\partial x} = -\frac1{x^2}, \qquad \frac{\partial^2B}{\partial x^2} = \frac2{x^3}, \qquad \frac{\partial B}{\partial t} = 0$$
Itô's lemma gives
$$dB = \left[-\frac{a(x_0-x)}{x^2} + \frac12\cdot\frac2{x^3}\sigma^2x^2\right]dt - \frac{\sigma x}{x^2}\,dz$$
$$\boxed{\,dB = \left[-\frac{a(x_0-x)}{x^2} + \frac{\sigma^2}x\right]dt - \frac \sigma x\,dz\,}$$

**Expected return.** Divide the drift by $B = 1/x$ (multiply by $x$) to get the expected capital gain rate, and add the interest yield $1/B = x$:
$$\boxed{\,\text{Expected instantaneous return} = x - \frac{a(x_0-x)}x + \sigma^2\,}$$

*Illustration* ($x = 5\%$, $x_0 = 6\%$, $a = 0.5$, $\sigma = 20\%$): the return is $0.05 - 0.10 + 0.04 = -1\%$ per annum. The expected rise in yield costs 10%, which outweighs carry of 5% and convexity of 4%.

---

### Question 14.14
**Problem:** Stock A, whose price is $\$30$, has an expected return of 11% and a volatility of 25%. Stock B, whose price is $\$40$, has an expected return of 15% and a volatility of 30%. The processes driving the returns are correlated with correlation parameter $\rho$. In Excel, simulate the two stock price paths over 3 months using daily time steps and random samples from normal distributions. Chart the results and by hitting F9 observe how the paths change as the random samples change. Consider values for $\rho$ equal to 0.25, 0.75, and 0.95.

**Solution:**
Take 63 trading days, so $\Delta t = 1/252$. Sample independent $u, v$ each day:
$$\epsilon_A = u, \qquad \epsilon_B = \rho u + \sqrt{1-\rho^2}\,v$$
$$\Delta S_A = 0.000437S_A + 0.01575S_A\epsilon_A, \qquad \Delta S_B = 0.000595S_B + 0.01890S_B\epsilon_B$$

**Spreadsheet layout** (with $\rho$ in `$H$1`):

| Column | Formula in row 3 (copy down 63 rows) |
|---|---|
| B ($u$) | `=NORM.S.INV(RAND())` |
| C ($v$) | `=NORM.S.INV(RAND())` |
| D ($S_A$; D2 = 30) | `=D2*(1+0.11/252+0.25*SQRT(1/252)*B3)` |
| E ($S_B$; E2 = 40) | `=E2*(1+0.15/252+0.3*SQRT(1/252)*($H$1*B3+SQRT(1-$H$1^2)*C3))` |

**Check with 40,000 simulated pairs:**

| $\rho$ | Mean $S_A$ | Mean $S_B$ | Correlation of 3-month log returns | Volatility of A + B at the start |
|---|---|---|---|---|
| 0.25 | 30.83 | 41.52 | 0.256 | 22.4% |
| 0.75 | 30.84 | 41.52 | 0.752 | 26.2% |
| 0.95 | 30.87 | 41.58 | 0.949 | 27.5% |
| *Exact mean* | *30.84* | *41.53* | | |

Correlation leaves each stock's own distribution unchanged and alters only how they move together. At $\rho = 0.25$ the paths look almost unrelated. At $0.95$ they turn at nearly the same times, though B's moves are larger.

---

### Question 14.15
**Problem:** Consider whether markets are efficient in each of the following two cases: (a) a stock price follows fractional Brownian motion and (b) a stock price volatility follows fractional Brownian motion.

**Solution:**
**(a) No** (unless $H = 0.5$). Fractional Brownian motion is non-Markov: past changes help predict future changes. With $H > 0.5$ a trader would buy after rises and sell after falls; with $H < 0.5$, the reverse. Profiting from the price history violates **weak-form efficiency**. Section 11.12 gives an explicit strategy for $H > 0.5$. In practice, transaction costs may absorb some or all of the profit.

**(b) Yes, they can be.** Volatility is not the price of a traded asset. If it is partly predictable from its own past, that does not by itself make the *direction* of the stock price predictable. The price of an option on the stock can already reflect the forecast of volatility. Predictable volatility is well documented (volatility clustering, Chapter 23) and is consistent with efficiency. An inefficiency would arise only if option prices *failed* to incorporate that predictability.

---

## 13. Python Verification Toolkit

This script reproduces the main numbers in the guide. It needs `numpy` and runs in a few seconds.

```python
import numpy as np
from math import log, sqrt, exp, erfc, pi

N = lambda x: 0.5 * erfc(-x / sqrt(2))
rng = np.random.default_rng(14)

# --- Example 14.2 and Q14.2: generalized Wiener process
print("Ex 14.2 P(neg) ", N(-60 / (30 * sqrt(0.5))), N(-70 / 30))      # 0.0023, 0.0098
x0 = 1.644854 * 4 - 2
print("Q14.2 cash     ", x0)                                          # 4.58

def hit_zero(x, mu=0.5, var=4.0, T=4.0):
    """P(process touches zero before T)."""
    sd = sqrt(var * T)
    return N((-x - mu * T) / sd) + exp(-2 * mu * x / var) * N((-x + mu * T) / sd)
print("First passage  ", hit_zero(x0), hit_zero(6.2425))              # 0.133, 0.050

# --- Table 14.1 (unrounded prices)
S = 100.0
for e in [0.52, 1.44, -0.86, 1.46, -0.69, -0.74, 0.21, -1.10, 0.73, 1.16]:
    S += 0.00288 * S + 0.0416 * S * e
print("Table 14.1     ", round(S, 2))                                 # 111.54

# --- Section 8.3: lognormal distribution
for T in (1, 5, 10):
    mu, sig = 0.15, 0.30
    m, v = (mu - sig**2 / 2) * T, sig**2 * T
    print("Lognormal", T, [round(q, 2) for q in (
        100 * exp(m - v), 100 * exp(m), 100 * exp(mu * T),
        100 * exp(mu * T) * sqrt(exp(v) - 1),
        100 * exp(m - 1.96 * sqrt(v)), 100 * exp(m + 1.96 * sqrt(v)))],
        round(N(-m / sqrt(v)), 3), round(N(sqrt(v) / 2), 3))

# --- Q14.12
for days in (252, 365):
    mean, sd = 50 * (1 + 0.16 / days), 50 * 0.30 / sqrt(days)
    print("Q14.12", days, mean, sd, mean - 1.96 * sd, mean + 1.96 * sd)

# --- Quadratic variation: sum of squares -> T, sum of |dz| -> infinity
for n in (10, 100, 1000):
    dz = rng.standard_normal((2000, n)) * sqrt(1 / n)
    print("QV", n, (dz**2).sum(1).mean(), (dz**2).sum(1).std(),
          abs(dz).sum(1).mean(), sqrt(2 * n / pi))

# --- Ito's lemma check: drift of S^2 is 2*mu + sigma^2 (Q14.9)
z = rng.standard_normal(1_000_000)
ST = np.exp(0.105 + 0.30 * z)
print("E[S^2] growth  ", log((ST**2).mean()), 2 * 0.15 + 0.09)        # both about 0.39

# --- Euler vs Milstein against the exact solution
for n in (4, 16, 64):
    dt, M = 1 / n, 100_000
    eul, mil, w = np.full(M, 100.0), np.full(M, 100.0), np.zeros(M)
    for _ in range(n):
        e = rng.standard_normal(M)
        g = 1 + 0.15 * dt + 0.30 * sqrt(dt) * e
        eul *= g
        mil *= g + 0.045 * dt * (e**2 - 1)
        w += sqrt(dt) * e
    exact = 100 * np.exp(0.105 + 0.30 * w)
    print("Pathwise error", n, abs(eul - exact).mean(), abs(mil - exact).mean())

# --- Q14.14: correlated stocks
for rho in (0.25, 0.75, 0.95):
    u, v = rng.standard_normal((2, 20_000, 63))
    eB, h = rho * u + sqrt(1 - rho**2) * v, sqrt(1 / 252)
    A = 30 * np.prod(1 + 0.11 / 252 + 0.25 * h * u, axis=1)
    B = 40 * np.prod(1 + 0.15 / 252 + 0.30 * h * eB, axis=1)
    print("Q14.14", rho, A.mean(), B.mean(), np.corrcoef(np.log(A), np.log(B))[0, 1])

# --- Fractional Brownian motion by Cholesky decomposition
def fbm(H, n=100, paths=20_000, sigma=1.0):
    t = np.arange(1, n + 1) / n
    s, u = np.meshgrid(t, t)
    cov = 0.5 * sigma**2 * (s**(2 * H) + u**(2 * H) - abs(s - u)**(2 * H))
    return rng.standard_normal((paths, n)) @ np.linalg.cholesky(cov).T

for H in (0.1, 0.5, 0.9):
    d = np.diff(fbm(H), axis=1)
    print("fBm", H, "lag-1 corr", np.corrcoef(d[:, 49], d[:, 50])[0, 1],
          "theory", 2**(2 * H - 1) - 1, "step sd", d.std(), 0.01**H)

# --- Section 11.1: E[(QV - T)^2] = 2*sum(dt^2) on an UNEQUAL partition
dt = np.diff((np.arange(101) / 100)**2)
qv = (rng.standard_normal((50_000, 100))**2 * dt).sum(1)
print("QV theorem     ", ((qv - 1)**2).mean(), 2 * (dt**2).sum())     # both about 0.0267

# --- Section 11.3: trading gain from holding phi = W, by evaluation point
W = np.cumsum(rng.standard_normal((40_000, 252)) / sqrt(252), axis=1)
W = np.c_[np.zeros(len(W)), W]
dW = np.diff(W, axis=1)
print("Ito/Strat/right", (W[:, :-1] * dW).sum(1).mean(),
      ((W[:, 1:] + W[:, :-1]) / 2 * dW).sum(1).mean(), (W[:, 1:] * dW).sum(1).mean())

# --- Section 11.7: Girsanov reweighting of real-world paths
w, theta = rng.standard_normal(1_000_000), (0.15 - 0.05) / 0.30
Z = np.exp(-theta * w - theta**2 / 2)
ST = 100 * np.exp(0.105 + 0.30 * w)
d1 = (0.05 + 0.045) / 0.30
print("Girsanov       ", Z.mean(), (Z * ST).mean(), 100 * exp(0.05))
print("  call price   ", exp(-0.05) * (Z * np.maximum(ST - 100, 0)).mean(),
      100 * N(d1) - 100 * exp(-0.05) * N(d1 - 0.30))                  # 14.23

# --- Section 11.8: Vasicek, CIR and log-OU moments
a, b, r0 = 0.3, 0.05, 0.02
for T in (1, 5, 30):
    k = exp(-a * T)
    print("Mean reversion ", T, b + (r0 - b) * k, sqrt(0.01**2 / (2 * a) * (1 - k**2)),
          sqrt(r0 * 0.05**2 / a * (k - k**2) + b * 0.05**2 / (2 * a) * (1 - k)**2))
for T in (0.25, 1, 5):
    m = log(60) + log(40 / 60) * exp(-T)
    v = 0.35**2 / 2 * (1 - exp(-2 * T))
    print("Log-OU         ", T, exp(m), exp(m + v / 2), sqrt(v))

# --- Section 11.12: the fBm arbitrage, S = 100 + 30X, holding 2(S - S0)
for H in (0.5, 0.7, 0.9):
    d = 30 * np.c_[np.zeros(20_000), fbm(H, n=250)]
    gain = (2 * d[:, :-1] * np.diff(d, axis=1)).sum(1)
    print("fBm arbitrage  ", H, gain.mean(), 900 * (1 - 250**(1 - 2 * H)), (gain < 0).mean())
```

---

## 14. Mastery Checklist & Common Mistakes

Before moving to **Chapter 15 (The Black–Scholes–Merton Model)**, make sure you can do all of these without notes:

1. **Markov property:** define it, link it to weak-form efficiency, and explain how it differs from a martingale.
2. **Square-root rule:** derive $\sqrt T$ from the additivity of variances, and name a process where it fails (mean reversion, fBm).
3. **Wiener process:** state both defining properties, and explain why the path has infinite length.
4. **GBM:** justify $\mu S$ and $\sigma S$ economically, and reject each alternative in Question 14.7.
5. **Correlation:** write the sampling recipe and prove it gives unit variance and correlation $\rho$.
6. **Itô's lemma:** state it, derive it from a Taylor series, and explain exactly why $\Delta x^2$ survives while $\Delta x\,\Delta t$ does not.
7. **Apply it cold** to $\ln S$, $Se^{r(T-t)}$, $S^n$, $1/S$, $e^{-x(T-t)}$ and $1/x$.
8. **Lognormality:** go from $d\ln S$ to the distribution of $S_T$, and explain why the median grows at $\mu - \sigma^2/2$ but the mean at $\mu$.
9. **Fractional Brownian motion:** derive (14.20), give the sign of the increment correlation for $H$ above and below 0.5, and explain why fBm suits volatility but not a traded price.
10. **The bridge to Chapter 15:** explain why sharing one $dz$ lets a hedge eliminate both risk and $\mu$.
11. **Quadratic variation (advanced):** prove $\mathbb{E}[(\sum(\Delta W_i)^2 - T)^2] = 2\sum(\Delta t_i)^2$ in five lines.
12. **PDEs and measures (advanced):** derive the backward and forward equations, state Feynman–Kac, and explain why Girsanov's theorem changes the drift but never $\sigma$.
13. **Itô vs. Stratonovich (advanced):** show why left-endpoint evaluation is the only one that matches a real trading account.

### Most Common Mistakes

| Mistake | Correction |
|---|---|
| Adding standard deviations across periods | Add **variances**, then take the square root |
| Reading $\phi(m, v)$ as (mean, standard deviation) | In Hull, $v$ is the **variance** |
| Using the variance rate as $b$ | $b$ is its square root |
| Mixing time units (quarterly drift with $T$ in years) | Convert everything to one unit first |
| Using $b = \sigma$ in Itô's lemma for a stock | $b = \sigma S$, so $b^2 = \sigma^2S^2$ |
| Forgetting $\partial G/\partial t$ when $G$ depends on $T - t$ | Differentiate the explicit time dependence, with its sign |
| Writing $d\ln S = \mu\,dt + \sigma\,dz$ | The drift is $\mu - \sigma^2/2$ |
| Writing $E(S_T) = S_0e^{(\mu - \sigma^2/2)T}$ | That is the **median**; the mean is $S_0e^{\mu T}$ |
| "$S_T$ is normally distributed" | $\ln S_T$ is normal; $S_T$ is lognormal |
| Giving a forward price the drift $\mu$ | It is $\mu - r$ |
| "A sum of GBMs is a GBM" | It is not, in general (Question 14.6) |
| "Markov means unpredictable" | The *distribution* depends only on the present; there can still be drift |
