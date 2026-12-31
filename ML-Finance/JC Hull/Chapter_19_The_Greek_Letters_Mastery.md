# Chapter 19: The Greek Letters — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 19 (pp. 417–450)

> **Chapter Thesis:** Selling an option is easy; living with it until expiry is the real business. The Greek letters break an option position's risk into separate exposures: to the asset price ($\Delta$), to curvature ($\Gamma$), to time ($\Theta$), to volatility ($\mathcal V$) and to interest rates ($\rho$). The Black–Scholes–Merton equation ties the first three together, $\Theta+rS\Delta+\frac12\sigma^2S^2\Gamma=r\Pi$, so nobody can own curvature without paying for it in time decay. Delta hedging manufactures the option by trading the underlying. The same recipe creates portfolio insurance, and its dependence on continuous, cheap trading is what failed in October 1987.

**Conventions used throughout**

- Rates are continuously compounded. $\Theta$ is per year unless stated, and $\mathcal V$ and $\rho$ are per unit change (1.00 = 100 percentage points). Divide by 100 for "per 1%".
- $\Pi$ is the value of a portfolio, $N(\cdot)$ is the standard normal distribution function and $N'(x)=\frac{1}{\sqrt{2\pi}}e^{-x^2/2}$ is its density.
- $\Delta$ alone is the Greek letter. $\Delta S$, $\Delta t$, $\Delta\sigma$ and $\Delta\Pi$ are small changes.
- The **base option** is Hull's running example: $S_0=49$, $K=50$, $r=5\%$, $\sigma=20\%$, $T=20/52=0.3846$, no dividends.
- Every number was recomputed in Python at full precision and rounded only for display. Simulation results are marked as such and carry sampling error.
- "Section 19.x" always means a section of Hull's chapter. Other section numbers refer to this guide. Material beyond the book is in Section 17 or marked *(beyond Hull)*.
- Numbering follows the 11th Global Edition: Examples 19.1–19.10, Figures 19.1–19.11, Tables 19.1–19.6, equations (19.1)–(19.8) and (19A.1).

> **Two points where secondary summaries often go wrong**
> 1. **Table 19.1 does *not* show that stop-loss hedging costs the BSM price on every path.** It shows the *standard deviation* of the cost as a fraction of the BSM price, and that ratio never falls much below 0.75. What is true is that the *average* cost equals the BSM price in a zero-rate, risk-neutral world. Section 3.4 proves and simulates this.
> 2. In this edition the simultaneous gamma/vega hedge is **Example 19.5** (Example 19.3 is a gamma P&L calculation), and the table of Greeks for yield-paying assets is **Table 19.6** (Table 19.5 is the scenario grid).

---

## Table of Contents

1. [Big-Picture Foundations](#1-big-picture-foundations)
2. [Section 19.1 — Illustration](#2-section-191--illustration)
3. [Section 19.2 — Naked and Covered Positions; Stop-Loss](#3-section-192--naked-and-covered-positions-stop-loss)
4. [Section 19.3 — Greek Letter Calculation](#4-section-193--greek-letter-calculation)
5. [Section 19.4 — Delta Hedging](#5-section-194--delta-hedging)
6. [Section 19.5 — Theta](#6-section-195--theta)
7. [Section 19.6 — Gamma](#7-section-196--gamma)
8. [Section 19.7 — Relationship Between Delta, Theta, and Gamma](#8-section-197--relationship-between-delta-theta-and-gamma)
9. [Section 19.8 — Vega](#9-section-198--vega)
10. [Section 19.9 — Rho](#10-section-199--rho)
11. [Section 19.10 — The Realities of Hedging](#11-section-1910--the-realities-of-hedging)
12. [Section 19.11 — Scenario Analysis](#12-section-1911--scenario-analysis)
13. [Section 19.12 — Extension of Formulas](#13-section-1912--extension-of-formulas)
14. [Section 19.13 — Portfolio Insurance](#14-section-1913--portfolio-insurance)
15. [Section 19.14 — Application of Machine Learning to Hedging](#15-section-1914--application-of-machine-learning-to-hedging)
16. [Appendix — Taylor Series Expansions and Greek Letters](#16-appendix--taylor-series-expansions-and-greek-letters)
17. [Advanced Extensions](#17-advanced-extensions)
18. [Complete Worked Solutions to All Practice Questions (19.1–19.24)](#18-complete-worked-solutions-to-all-practice-questions-1911924)
19. [Formula Sheet & Mastery Checklist](#19-formula-sheet--mastery-checklist)

---

## 1. Big-Picture Foundations

### 1.1 The Dealer's Problem

A dealer sells an option to a client. If an identical option trades actively, the dealer can buy it back and be flat. If the option was tailored to the client, no such trade exists, so the dealer must *manage* the risk.

**Hedging and synthetic creation are the same activity seen from opposite sides.** Creating a long call synthetically is the same task as hedging a short call. Keep this in mind: it links Section 19.4 (hedging) to Section 19.13 (portfolio insurance).

### 1.2 The Five Greeks on One Page

| Greek | Definition | Question it answers | Hedged with | Long vanilla option |
|---|---|---|---|---|
| Delta $\Delta$ | $\partial\Pi/\partial S$ | How much do I make if $S$ rises by \$1? | Underlying, forward, futures | Call $+$, put $-$ |
| Gamma $\Gamma$ | $\partial^2\Pi/\partial S^2$ | How fast does my delta drift? | Options only | $+$ |
| Theta $\Theta$ | $\partial\Pi/\partial t$ | What do I lose by waiting? | Not hedged: time is certain | Usually $-$ |
| Vega $\mathcal V$ | $\partial\Pi/\partial\sigma$ | What if implied volatility moves? | Options only | $+$ |
| Rho $\rho$ | $\partial\Pi/\partial r$ | What if interest rates move? | Rate instruments | Call $+$, put $-$ |

### 1.3 The Base Option's Full Risk Report

| | Call | Put | Hull's figure (call) |
|---|---:|---:|---|
| Price | 2.4005 | 2.4482 | 2.40 |
| $d_1,\ d_2$ | 0.0542, −0.0699 | same | 0.0542 |
| Delta | 0.5216 | −0.4784 | 0.522 (Ex. 19.1) |
| Theta (per year) | −4.3053 | −1.8529 | −4.31 (Ex. 19.2) |
| Gamma | 0.0655 | 0.0655 | 0.066 (Ex. 19.4) |
| Vega | 12.105 | 12.105 | 12.1 (Ex. 19.6) |
| Rho | 8.907 | −9.958 | 8.91 (Ex. 19.7) |

---

## 2. Section 19.1 — Illustration

A financial institution sells, for **\$300,000**, a European call on **100,000 shares** of a non-dividend-paying stock:

$$S_0=49,\quad K=50,\quad r=0.05,\quad \sigma=0.20,\quad T=0.3846,\quad \mu=0.13$$

**BSM value.**

$$d_1=\frac{\ln(49/50)+(0.05+0.2^2/2)\times0.3846}{0.2\sqrt{0.3846}}=0.0542,\qquad d_2=d_1-0.2\sqrt{0.3846}=-0.0699$$

$$c=49\,N(0.0542)-50\,e^{-0.05\times0.3846}N(-0.0699)=2.4005$$

For 100,000 shares this is about **\$240,000**. The institution has sold the option for **\$60,000 more than its theoretical value**.

> **What the \$60,000 is.** It is *not* yet a profit. It becomes one only if the institution can convert the option's uncertain cost into something close to \$240,000. That conversion is what hedging does. The expected return $\mu=13\%$ is irrelevant to the price (Chapters 13 and 15), but it can affect how a hedging procedure performs on simulated real-world paths.

---

## 3. Section 19.2 — Naked and Covered Positions; Stop-Loss

### 3.1 Two Crude Strategies

**Naked position:** do nothing. **Covered position:** buy 100,000 shares at \$49 immediately.

| Stock price at expiry | Naked: cost of the option | Covered: loss on the shares |
|---:|---|---|
| \$60 | $100{,}000\times(60-50)=\$1{,}000{,}000$ | None: deliver shares bought at 49 for 50 |
| \$50 or less | \$0; keep the \$300,000 | Depends on the fall |
| \$40 | \$0; keep the \$300,000 | $100{,}000\times(49-40)=\$900{,}000$ |

(Figures ignore the \$300,000 premium except where stated.)

- By put–call parity, a **covered call has the same exposure as a naked put**. Covering moves the risk from the upside to the downside; it does not remove it.
- If the BSM assumptions hold, both strategies cost \$240,000 *on average* (more precisely, that is the present value of the expected cost at the appropriate risk-adjusted discount rate). On any one occasion the cost can range from zero to over \$1,000,000.
- **A good hedge makes the cost close to \$240,000 every time.** The goal is low variance, not low mean.

### 3.2 The Stop-Loss Strategy (Figure 19.1)

Write a call on one unit. Buy the stock as soon as $S$ rises above $K$; sell it as soon as $S$ falls below $K$. You are covered when the option is in the money and naked when it is out of the money.

```
 S(t)
   |            Buy t1     Sell t2   Buy t3  Sell t4   Buy t5   Deliver T
   |              /‾‾‾‾‾‾‾\           /‾‾‾\           /‾‾‾‾‾‾‾‾‾‾
 K |-------------/---------\---------/-----\---------/------------------
   |  __________/           \_______/       \_______/
   | /   naked      covered   naked   covered  naked      covered
   +-----------------------------------------------------------------> t
```

Every purchase and sale after time 0 seems to occur at $K$, so the total cost *appears* to be

$$Q=\max(S_0-K,\,0)\tag{19.1}$$

This is the option's initial intrinsic value, always less than the BSM price. If it were right, a trader could write options, hedge them, and earn riskless profits.

### 3.3 Why Equation (19.1) Is Wrong

1. **Timing.** The cash flows occur at different times and must be discounted.
2. **You cannot trade at exactly $K$ (the critical flaw).** At the instant $S=K$ the hedger cannot know whether the price will go up or down. Purchases must be made at $K+\varepsilon$ and sales at $K-\varepsilon$, so each buy–sell round trip costs $2\varepsilon$.

Watching the price more closely makes $\varepsilon$ smaller but the trades more frequent. As $\varepsilon\to0$ the expected number of trades tends to infinity, because a Wiener process that hits a level is expected to hit it infinitely often in any interval. The cost does not vanish.

### 3.4 Table 19.1 and What It Actually Shows

Performance measure $=\dfrac{\text{standard deviation of the cost of writing and hedging the option}}{\text{BSM price}}$. A perfect hedge scores 0.

| $\Delta t$ (weeks) | 5 | 4 | 2 | 1 | 0.5 | 0.25 |
|---|---:|---:|---:|---:|---:|---:|
| **Hull, Table 19.1 (1,000,000 paths)** | 0.98 | 0.93 | 0.83 | 0.79 | 0.77 | 0.76 |
| Our replication (400,000 paths) | 0.980 | 0.927 | 0.835 | 0.793 | 0.773 | 0.766 |

Rule used: check the price at the end of each interval of length $\Delta t$; trade then if $K$ was crossed. Costs exclude interest and discounting. Going as fine as 0.05 weeks only gets our simulation to 0.753. **The strategy stays above 0.7 however small $\Delta t$ is.** Compare Table 19.4, where delta hedging falls steadily toward zero.

**The mean is right; the variance is not.** *(beyond Hull)* For continuous paths, the Tanaka–Meyer formula gives

$$\underbrace{(S_T-K)^+}_{\text{payoff owed}}=\underbrace{(S_0-K)^+}_{\text{eq. (19.1)}}+\underbrace{\int_0^T\mathbf 1_{\{S_t>K\}}\,dS_t}_{\text{gains from the stop-loss trades}}+\underbrace{\tfrac12L_T^K}_{\text{the missing cost}}$$

$L_T^K$ is the *local time* of $S$ at $K$. It measures how much the path oscillates around the strike, and it is the exact limit of "$2\varepsilon$ per round trip times the number of round trips." So:

$$\text{stop-loss cost}=(S_0-K)^++\tfrac12L_T^K$$

Take risk-neutral expectations with $r=0$. The stochastic integral has mean zero, so

$$(S_0-K)^++\tfrac12\hat E[L_T^K]=\hat E[(S_T-K)^+]=c_{\text{BSM}}$$

**The naive formula omits exactly the option's time value.** The *average* cost is the BSM price, but on any path the cost is a random local time. Simulation with $r=\mu=0$ and weekly checks: mean 1.979 (BSM 1.980), standard deviation 1.94.

> **Intuition.** Stop-loss is all-or-nothing: 0 or 1 share, switching exactly where the uncertainty is greatest. Delta hedging replaces the jump at $K$ with a smooth curve $N(d_1)$.

---

## 4. Section 19.3 — Greek Letter Calculation

- To calculate a Greek you must first **assume a pricing model**: normally BSM (or its Chapter 17–18 extensions) for European options and the binomial tree for American options.
- Traders set the volatility equal to the **current implied volatility**. This is the **practitioner Black–Scholes model**.

**Why this is appealing.** With $\sigma=\sigma_{\text{imp}}$, the option price is an *exact* function of $S$, $\sigma_{\text{imp}}$, $r$, $t$ and dividends. If the price changes, one of these variables must have changed. Hedge them all and nothing is left.

**The logical tension.** BSM assumes that $\sigma$ is constant, yet the trader hedges changes in it. The model is used as a coordinate system for quoting and explaining prices rather than as a literal description of the world.

---

## 5. Section 19.4 — Delta Hedging

### 5.1 Definition

$$\Delta=\frac{\partial c}{\partial S}$$

This is the slope of the option-price curve at the current stock price (Figure 19.2).

**Hull's illustration.** $S=\$100$, $c=\$10$, $\Delta=0.6$. An investor has sold calls on 2,000 shares and buys $0.6\times2{,}000=1{,}200$ shares.

| Stock move | Shares (1,200) | Short calls (2,000) | Net |
|---:|---:|---:|---:|
| $+\$1$ | $+\$1{,}200$ | $-2{,}000\times0.60=-\$1{,}200$ | 0 |
| $-\$1$ | $-\$1{,}200$ | $+\$1{,}200$ | 0 |

The delta of the short options is $0.6\times(-2{,}000)=-1{,}200$. The shares contribute $+1{,}200$, because one share has delta 1.0. The total is zero: the position is **delta neutral**.

**It does not last.** If the stock goes to \$110 and delta rises from 0.60 to 0.65, an extra $0.05\times2{,}000=100$ shares are needed. Regular adjustment is **rebalancing**, and the approach is **dynamic hedging**. Setting a hedge once and leaving it is **static hedging**, or "hedge-and-forget."

**Link to Chapter 15.** The BSM riskless portfolio is $-1$ option $+\,\Delta$ shares. In the new vocabulary, BSM values options by building a delta-neutral position and requiring it to earn the risk-free rate instantaneously.

### 5.2 Delta of European Options on a Non-Dividend-Paying Stock

$$\boxed{\Delta(\text{call})=N(d_1),\qquad\Delta(\text{put})=N(d_1)-1=-N(-d_1)}$$

**Proof.** Differentiate $c=SN(d_1)-Ke^{-rT}N(d_2)$, noting $\partial d_1/\partial S=\partial d_2/\partial S=\frac{1}{S\sigma\sqrt T}$:

$$\frac{\partial c}{\partial S}=N(d_1)+\frac{SN'(d_1)-Ke^{-rT}N'(d_2)}{S\sigma\sqrt T}$$

The numerator is zero because of the **key identity**

$$\boxed{SN'(d_1)=Ke^{-rT}N'(d_2)}$$

To prove it, use $d_2=d_1-\sigma\sqrt T$, so $\frac{N'(d_2)}{N'(d_1)}=e^{d_1\sigma\sqrt T-\sigma^2T/2}=e^{\ln(S/K)+rT}=\frac{S}{K}e^{rT}$. The put result follows from parity: $\Delta_p=\Delta_c-1$. $\blacksquare$

| Position | Delta per option | Hedge |
|---|---|---|
| Long call | $N(d_1)>0$ | Short $N(d_1)$ shares |
| Short call | $-N(d_1)$ | Long $N(d_1)$ shares |
| Long put | $N(d_1)-1<0$ | **Long** $1-N(d_1)$ shares |
| Short put | $1-N(d_1)>0$ | **Short** $1-N(d_1)$ shares |

**Example 19.1.** For the base option $d_1=0.0542$, so $\Delta=N(0.0542)=\mathbf{0.522}$. If $S$ changes by $\Delta S$, the option price changes by about $0.522\,\Delta S$.

### 5.3 The Shape of Delta (Figures 19.3 and 19.4)

**Against the stock price** ($K=50$, $r=0$, $\sigma=25\%$, $T=2$):

| $S$ | 20 | 30 | 40 | 50 | 60 | 80 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Call delta | 0.008 | 0.102 | 0.325 | 0.570 | 0.756 | 0.934 | 0.984 |
| Put delta | −0.992 | −0.898 | −0.675 | −0.430 | −0.244 | −0.066 | −0.016 |

Both curves are the same S-shape; the put's is shifted down by 1.

**Against time to maturity** ($S_0=50$, $r=0$, $\sigma=25\%$, calls):

| $T$ (years) | 0.05 | 0.25 | 1 | 2 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| In the money ($K=40$) | 1.000 | 0.968 | 0.846 | 0.790 | 0.751 | 0.751 |
| At the money ($K=50$) | 0.511 | 0.525 | 0.550 | 0.570 | 0.610 | 0.654 |
| Out of the money ($K=60$) | 0.001 | 0.081 | 0.273 | 0.367 | 0.481 | 0.565 |

As $T\to0$, delta tends to 1 in the money and 0 out of the money, because the outcome becomes certain. At the money it tends to 0.5. That is where the trouble lies: the decision between 0 and 1 is still open.

### 5.4 Dynamic Delta Hedging: Table 19.2 (Option Closes in the Money)

100,000 calls sold, weekly rebalancing, $\sigma=20\%$, no transaction costs. Week 0: delta $=0.522$, so buy 52,200 shares at \$49 by borrowing \$2,557,800. Interest for a week is about $2{,}557.8\times0.05/52\approx\$2.5$ thousand.

**Rule for each row:** cumulative cost$_i$ = cumulative cost$_{i-1}$ + interest$_{i-1}$ + cost of shares bought$_i$.

| Week | Stock price | Delta | Shares purchased | Cost of shares (\$000) | Cumulative cost incl. interest (\$000) | Interest (\$000) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 49.00 | 0.522 | 52,200 | 2,557.8 | 2,557.8 | 2.5 |
| 1 | 48.12 | 0.458 | (6,400) | (308.0) | 2,252.3 | 2.2 |
| 2 | 47.37 | 0.400 | (5,800) | (274.7) | 1,979.8 | 1.9 |
| 3 | 50.25 | 0.596 | 19,600 | 984.9 | 2,966.6 | 2.9 |
| 4 | 51.75 | 0.693 | 9,700 | 502.0 | 3,471.5 | 3.3 |
| 5 | 53.12 | 0.774 | 8,100 | 430.3 | 3,905.1 | 3.8 |
| 6 | 53.00 | 0.771 | (300) | (15.9) | 3,893.0 | 3.7 |
| 7 | 51.87 | 0.706 | (6,500) | (337.2) | 3,559.5 | 3.4 |
| 8 | 51.38 | 0.674 | (3,200) | (164.4) | 3,398.5 | 3.3 |
| 9 | 53.00 | 0.787 | 11,300 | 598.9 | 4,000.7 | 3.8 |
| 10 | 49.88 | 0.550 | (23,700) | (1,182.2) | 2,822.3 | 2.7 |
| 11 | 48.50 | 0.413 | (13,700) | (664.4) | 2,160.6 | 2.1 |
| 12 | 49.88 | 0.542 | 12,900 | 643.5 | 2,806.2 | 2.7 |
| 13 | 50.37 | 0.591 | 4,900 | 246.8 | 3,055.7 | 2.9 |
| 14 | 52.13 | 0.768 | 17,700 | 922.7 | 3,981.3 | 3.8 |
| 15 | 51.88 | 0.759 | (900) | (46.7) | 3,938.4 | 3.8 |
| 16 | 52.87 | 0.865 | 10,600 | 560.4 | 4,502.6 | 4.3 |
| 17 | 54.87 | 0.978 | 11,300 | 620.0 | 5,126.9 | 4.9 |
| 18 | 54.62 | 0.990 | 1,200 | 65.5 | 5,197.3 | 5.0 |
| 19 | 55.87 | 1.000 | 1,000 | 55.9 | 5,258.2 | 5.1 |
| 20 | 57.25 | 1.000 | 0 | 0.0 | **5,263.3** | |

At expiry the hedger owns 100,000 shares and delivers them for \$5,000,000:

$$5{,}263{,}300-5{,}000{,}000=\mathbf{\$263{,}300}$$

*Verification:* all 21 deltas were recomputed from $N(d_1)$ and match to three decimals. The cumulative column rebuilds to within \$100 (rounding).

### 5.5 Table 19.3 (Option Closes out of the Money)

| Week | Stock price | Delta | Shares purchased | Cost of shares (\$000) | Cumulative cost incl. interest (\$000) | Interest (\$000) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 49.00 | 0.522 | 52,200 | 2,557.8 | 2,557.8 | 2.5 |
| 1 | 49.75 | 0.568 | 4,600 | 228.9 | 2,789.2 | 2.7 |
| 2 | 52.00 | 0.705 | 13,700 | 712.4 | 3,504.3 | 3.4 |
| 3 | 50.00 | 0.579 | (12,600) | (630.0) | 2,877.7 | 2.8 |
| 4 | 48.38 | 0.459 | (12,000) | (580.6) | 2,299.9 | 2.2 |
| 5 | 48.25 | 0.443 | (1,600) | (77.2) | 2,224.9 | 2.1 |
| 6 | 48.75 | 0.475 | 3,200 | 156.0 | 2,383.0 | 2.3 |
| 7 | 49.63 | 0.540 | 6,500 | 322.6 | 2,707.9 | 2.6 |
| 8 | 48.25 | 0.420 | (12,000) | (579.0) | 2,131.5 | 2.1 |
| 9 | 48.25 | 0.410 | (1,000) | (48.2) | 2,085.4 | 2.0 |
| 10 | 51.12 | 0.658 | 24,800 | 1,267.8 | 3,355.2 | 3.2 |
| 11 | 51.50 | 0.692 | 3,400 | 175.1 | 3,533.5 | 3.4 |
| 12 | 49.88 | 0.542 | (15,000) | (748.2) | 2,788.7 | 2.7 |
| 13 | 49.88 | 0.538 | (400) | (20.0) | 2,771.4 | 2.7 |
| 14 | 48.75 | 0.400 | (13,800) | (672.7) | 2,101.4 | 2.0 |
| 15 | 47.50 | 0.236 | (16,400) | (779.0) | 1,324.4 | 1.3 |
| 16 | 48.00 | 0.261 | 2,500 | 120.0 | 1,445.7 | 1.4 |
| 17 | 46.25 | 0.062 | (19,900) | (920.4) | 526.7 | 0.5 |
| 18 | 48.13 | 0.183 | 12,100 | 582.4 | 1,109.6 | 1.1 |
| 19 | 46.63 | 0.007 | (17,600) | (820.7) | 290.0 | 0.3 |
| 20 | 48.12 | 0.000 | (700) | (33.7) | **256.6** | |

The option expires worthless and the hedger ends with no shares. The cost is $\mathbf{\$256{,}600}$.

**Compare with the BSM value of about \$240,000**

| | In the money | Out of the money |
|---|---:|---:|
| Cost at week 20 | \$263,300 | \$256,600 |
| Present value ($\times e^{-0.05\times0.3846}=0.98095$) | \$258,300 | \$251,700 |
| Locked-in profit after the \$300,000 premium | \$41,700 | \$48,300 |

Two completely different paths, nearly the same cost. That is the achievement of delta hedging. The remaining gap exists because the hedge is adjusted only once a week. *(beyond Hull: annualized realized volatility on both paths, measured as root mean square, was about 20.8%, slightly above the 20% used in the deltas. Section 17.1 shows why that makes a short-option hedger's cost higher than expected.)*

### 5.6 Table 19.4: How Good Is It?

| Time between rebalancing (weeks) | 5 | 4 | 2 | 1 | 0.5 | 0.25 |
|---|---:|---:|---:|---:|---:|---:|
| Stop-loss (Table 19.1) | 0.98 | 0.93 | 0.83 | 0.79 | 0.77 | 0.76 |
| **Delta hedging (Table 19.4)** | **0.42** | **0.38** | **0.28** | **0.21** | **0.16** | **0.13** |
| Our replication (400,000 paths) | 0.421 | 0.380 | 0.280 | 0.211 | 0.165 | 0.134 |
| Our replication *with* interest and discounting | 0.416 | 0.374 | 0.269 | 0.193 | 0.137 | 0.098 |
| Rule of thumb below | 0.447 | 0.400 | 0.283 | 0.200 | 0.141 | 0.100 |

**Rule of thumb** *(beyond Hull; Derman and Kamal)*. For a near-the-money option hedged $n$ times,

$$\text{sd}(\text{hedging error})\approx\sqrt{\frac\pi4}\;\frac{\sigma\mathcal V}{\sqrt n}$$

For weekly hedging: $0.886\times0.2\times12.105/\sqrt{20}=0.480$ per share, or $0.480/2.40=0.200$ of the price. **To halve the hedging error, trade four times as often.** (Hull's measure leaves out interest payments, which adds a little path-dependent noise. That is why the printed row flattens slightly at high frequency while the version with interest keeps falling like $1/\sqrt n$.)

### 5.7 The Position Really Is Flat: Weeks 0 to 9 of Table 19.2

At week 9, $S=\$53$ and 11 weeks remain. BSM gives an option value of \$414,500.

| Component | Week 0 | Week 9 | Change (\$) |
|---|---:|---:|---:|
| Short option | −240,000 | −414,500 | −174,500 |
| Shares held ($52{,}200\times49$; $78{,}700\times53$) | 2,557,800 | 4,171,100 | +1,613,300 |
| Borrowing (cumulative cost) | −2,557,800 | −4,000,700 | −1,442,900 |
| **Net** | | | **−4,100** |

A \$174,500 loss on the option has become a net change of only \$4,100.

### 5.8 Where the Cost Comes From

Delta hedging a short call means **buying after the price has risen and selling after it has fallen**: a "buy high, sell low" strategy. The \$240,000 is the expected present value of all those small losses. The hedger is manufacturing a long call, and its production cost is the BSM price.

### 5.9 Delta of a Portfolio

For $w_i$ units of option $i$ on the same asset:

$$\Delta_{\text{portfolio}}=\frac{\partial\Pi}{\partial S}=\sum_{i=1}^nw_i\Delta_i$$

| Position | Quantity | Delta each | Contribution |
|---|---:|---:|---:|
| Long calls, $K=\$55$, 3 months | +100,000 | 0.533 | +53,300 |
| Short calls, $K=\$56$, 5 months | −200,000 | 0.468 | −93,600 |
| Short puts, $K=\$56$, 2 months | −50,000 | −0.508 | +25,400 |
| **Total** | | | **−14,900** |

Buy **14,900 shares** to become delta neutral. One trade hedges options with three strikes and three maturities.

### 5.10 Transaction Costs

Dealers usually rebalance to delta neutrality **once a day**. For a handful of options, bid–ask spreads make this prohibitively expensive. For a large book it works: a single trade in the underlying zeroes the delta of the whole portfolio, longs and shorts partly cancel, and the spread is absorbed by the profit on many trades. (Section 17.3 of this guide makes the trade-off quantitative.)

### 5.11 Delta of Forwards and Futures

Hull places this in Section 19.12; the full treatment is in Section 13.3 below. In brief: a forward on a non-dividend stock has delta **1**; a futures contract has delta $e^{rT}$ because of daily settlement.

---

## 6. Section 19.5 — Theta

### 6.1 Formulas

$$\boxed{\Theta(\text{call})=-\frac{S_0N'(d_1)\sigma}{2\sqrt T}-rKe^{-rT}N(d_2)}$$

$$\boxed{\Theta(\text{put})=-\frac{S_0N'(d_1)\sigma}{2\sqrt T}+rKe^{-rT}N(-d_2)}$$

$$N'(x)=\frac1{\sqrt{2\pi}}e^{-x^2/2}\tag{19.2}$$

Since $N(-d_2)=1-N(d_2)$:

$$\Theta(\text{put})=\Theta(\text{call})+rKe^{-rT}$$

**Derivation.** Write $c=SN(d_1)-Ke^{-r\tau}N(d_2)$ with $\tau=T-t$. Differentiating with respect to $\tau$ and applying the key identity to combine the density terms gives $SN'(d_1)\,\partial(d_1-d_2)/\partial\tau+rKe^{-r\tau}N(d_2)$. Because $d_1-d_2=\sigma\sqrt\tau$, the first term is $SN'(d_1)\sigma/(2\sqrt\tau)$. Finally, $\Theta=-\partial c/\partial\tau$. $\blacksquare$

**Reading the two pieces**

| Term | Meaning | Sign for long call | Sign for long put |
|---|---|---|---|
| $-\frac{S_0N'(d_1)\sigma}{2\sqrt T}$ | Loss of optionality (the price of gamma) | $-$ | $-$ |
| $\mp rKe^{-rT}N(\pm d_2)$ | Interest on the strike: paying $K$ gets nearer (call), receiving $K$ gets nearer (put) | $-$ | $+$ |

### 6.2 Units and Example 19.2

Divide by 365 for theta **per calendar day** (the DerivaGem convention) or by 252 for theta **per trading day**. For the base option:

$$\Theta=-4.31\text{ per year}=-0.0118\text{ per calendar day}=-0.0171\text{ per trading day}$$

### 6.3 The Shape of Theta (Figures 19.5 and 19.6)

**Against $S$** ($K=50$, $r=0$, $\sigma=25\%$, $T=2$):

| $S$ | 20 | 30 | 40 | 50 | 55 | 60 | 80 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Call theta | −0.04 | −0.47 | −1.27 | −1.74 | −1.76 | −1.66 | −0.91 | −0.13 |

- Near zero for very low $S$; most negative close to the money.
- Tends to $-rKe^{-rT}$ as $S\to\infty$. A deep in-the-money call is a forward, and the only thing time does is bring the strike payment nearer. Here $r=0$, so the limit is 0.

**Against time to maturity** ($S_0=50$, $r=0$, $\sigma=25\%$):

| $T$ (years) | 0.05 | 0.1 | 0.25 | 0.5 | 1 | 2 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| In the money ($K=40$) | −0.00 | −0.13 | −0.90 | −1.42 | −1.49 | −1.27 | −0.89 | −0.63 |
| At the money ($K=50$) | −11.15 | −7.88 | −4.98 | −3.51 | −2.47 | −1.74 | −1.07 | −0.73 |
| Out of the money ($K=60$) | −0.06 | −0.60 | −1.88 | −2.26 | −2.08 | −1.66 | −1.11 | −0.78 |

At-the-money theta explodes like $1/\sqrt T$ as expiry approaches. In- and out-of-the-money theta peaks earlier and then dies away, because there is no time value left to lose.

### 6.4 When Theta Is Positive (Hull's Footnote 7)

Theta is usually negative for a long option. The exceptions are European options where *waiting to receive money* outweighs optionality.

**(a) Deep in-the-money European put on a non-dividend-paying stock.** Such a put is nearly a certain receipt of $K$ minus the stock. The holder cannot exercise and is waiting for the cash, which gets closer every day. Theta is positive when

$$rKe^{-rT}N(-d_2)>\frac{S_0N'(d_1)\sigma}{2\sqrt T}$$

For $K=50$, $r=5\%$, $\sigma=20\%$, $T=0.3846$, the switch occurs at $S=43.98$. At $S=30$ the put is worth 19.05 (below its intrinsic value of 20) and $\Theta=+2.451$ per year, essentially the limit $rKe^{-rT}=2.452$.

**(b) Deep in-the-money European call on an asset with a high yield $q$** (for example a currency with a very high interest rate). The holder is missing the yield on the asset; each day of waiting less is a gain. From Table 19.6 the extra term is $+qS_0N(d_1)e^{-qT}$. With $S=80$, $K=50$, $r=2\%$, $q=12\%$, $\sigma=20\%$, $T=0.5$, the call is worth 25.84 (intrinsic 30) and $\Theta=+8.00$ per year. Theta turns positive above $S=52.94$.

> **Rule:** positive theta on a long European option is a sign that an American version would be a candidate for early exercise.

### 6.5 Theta Is Not a Hedge Parameter

There is uncertainty about the future stock price but none about the passage of time, so hedging against time makes no sense. Traders still watch theta because **in a delta-neutral portfolio theta is a proxy for gamma** (Section 8).

---

## 7. Section 19.6 — Gamma

### 7.1 Definition and Meaning

$$\Gamma=\frac{\partial^2\Pi}{\partial S^2}=\frac{\partial\Delta}{\partial S}$$

- Small $|\Gamma|$: delta moves slowly and rebalancing can be infrequent.
- Large $|\Gamma|$: delta is very sensitive, and leaving a delta-neutral book alone is risky.

**Figure 19.7.** When $S$ moves to $S'$, delta hedging assumes the option goes from $C$ to $C'$ along the tangent. It actually goes to $C''$ on the curve. The gap $C''-C'$ is the **hedging error**, and its size depends on curvature, which gamma measures.

### 7.2 The P&L of a Delta-Neutral Portfolio

$$\boxed{\Delta\Pi=\Theta\,\Delta t+\tfrac12\Gamma\,\Delta S^2}\tag{19.3}$$

(Proof in Section 16.) Figure 19.8 plots this parabola:

| Panel | Gamma | Theta tends to be | If $S$ does not move | If $S$ moves a lot either way |
|---|---|---|---|---|
| (a), (b) | Positive (slight, large) | Negative | Lose | **Gain** |
| (c), (d) | Negative (slight, large) | Positive | Gain | **Lose** |

**Example 19.3.** A delta-neutral portfolio has $\Gamma=-10{,}000$. If the asset moves by $+2$ or $-2$ over a short period, the unexpected change in value is

$$\tfrac12\times(-10{,}000)\times2^2=\mathbf{-\$20{,}000}$$

The *direction* does not matter. A move twice as large hurts four times as much.

### 7.3 Making a Portfolio Gamma Neutral

The underlying, forwards and futures are linear in $S$ (or very nearly so) and have **zero gamma**. You need an instrument with curvature, such as a traded option.

If the portfolio has gamma $\Gamma$ and the traded option has gamma $\Gamma_T$, adding $w_T$ options gives $w_T\Gamma_T+\Gamma$. Therefore

$$\boxed{w_T=-\frac{\Gamma}{\Gamma_T}}$$

Adding options disturbs delta, so **always fix gamma first with options, then delta with the underlying** (which leaves gamma untouched).

**Hull's illustration.** Delta neutral, $\Gamma=-3{,}000$. Traded call: $\Delta=0.62$, $\Gamma_T=1.50$.

1. Buy $3{,}000/1.5=\mathbf{2{,}000}$ calls. Gamma is now zero.
2. New delta: $2{,}000\times0.62=1{,}240$.
3. **Sell 1,240 units** of the underlying. Delta is zero and gamma stays at zero.

| Neutrality | Protects against |
|---|---|
| Delta | Small moves between rebalancings |
| Delta + gamma | Larger moves between rebalancings |

Like delta neutrality, gamma neutrality is temporary: the ratio $-\Gamma/\Gamma_T$ changes with time and price.

### 7.4 Calculation of Gamma

$$\boxed{\Gamma=\frac{N'(d_1)}{S_0\sigma\sqrt T}}\qquad\text{(same for calls and puts)}$$

It follows directly from $\partial N(d_1)/\partial S=N'(d_1)\,\partial d_1/\partial S$. Calls and puts share it because parity says they differ by a position that is linear in $S$.

**Example 19.4.** $\Gamma=\dfrac{N'(0.0542)}{49\times0.2\times\sqrt{0.3846}}=\mathbf{0.066}$. If $S$ changes by $\Delta S$, delta changes by about $0.066\,\Delta S$. (Check in Table 19.2: a move from 49.00 to 48.12 took delta from 0.522 to 0.458. Gamma predicts a fall of $0.88\times0.0655=0.058$, and the passage of a week accounts for most of the rest.)

### 7.5 The Shape of Gamma (Figures 19.9 and 19.10)

**Against $S$** ($K=50$, $r=0$, $\sigma=25\%$, $T=2$):

| $S$ | 20 | 30 | 40 | 45 | 50 | 60 | 80 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Gamma | 0.0031 | 0.0168 | 0.0254 | 0.0249 | 0.0222 | 0.0148 | 0.0045 | 0.0011 |

The peak (0.0256) is *below* the strike, at $S=Ke^{-(r+\frac32\sigma^2)T}=41.45$. *(beyond Hull)*

**Against time to maturity** ($S_0=50$, $r=0$, $\sigma=25\%$):

| $T$ (years) | 0.05 | 0.25 | 0.5 | 1 | 2 | 5 | 10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Out of the money ($K=60$) | 0.0008 | 0.0241 | 0.0289 | 0.0266 | 0.0213 | 0.0143 | 0.0100 |
| At the money ($K=50$) | 0.1427 | 0.0637 | 0.0450 | 0.0317 | 0.0222 | 0.0137 | 0.0093 |
| In the money ($K=40$) | 0.0000 | 0.0116 | 0.0181 | 0.0190 | 0.0163 | 0.0113 | 0.0080 |

**Pin risk.** At-the-money gamma grows like $1/\sqrt T$. For $S=K=50$, $r=5\%$, $\sigma=20\%$:

| Time left | 20 weeks | 4 weeks | 1 week | 1 trading day |
|---|---:|---:|---:|---:|
| Gamma | 0.063 | 0.143 | 0.287 | 0.633 |
| Theta per calendar day | −0.012 | −0.023 | −0.043 | −0.090 |

With one day to go, a \$1 move changes delta so much that the hedge can swing from almost nothing to almost fully covered. This is Hull's "nightmare scenario" (Business Snapshot 19.1).

---

## 8. Section 19.7 — Relationship Between Delta, Theta, and Gamma

### 8.1 The Equation

The value $\Pi$ of any portfolio of derivatives on a non-dividend-paying stock satisfies the BSM differential equation

$$\frac{\partial\Pi}{\partial t}+rS\frac{\partial\Pi}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2\Pi}{\partial S^2}=r\Pi$$

Rename the derivatives:

$$\boxed{\Theta+rS\Delta+\tfrac12\sigma^2S^2\Gamma=r\Pi}\tag{19.4}$$

It holds for portfolios as well as single options because every term is linear in $\Pi$.

### 8.2 Delta-Neutral Version

$$\boxed{\Theta+\tfrac12\sigma^2S^2\Gamma=r\Pi}$$

When $\Theta$ is large and positive, $\Gamma$ tends to be large and negative, and vice versa. This is why theta can be regarded as a proxy for gamma in a delta-neutral portfolio, and why Figure 19.8 is drawn as it is.

### 8.3 Numerical Check on the Base Option

| | $\Theta$ | $rS\Delta$ | $\frac12\sigma^2S^2\Gamma$ | Sum | $r\times$ price |
|---|---:|---:|---:|---:|---:|
| Call | −4.3053 | 1.2779 | 3.1474 | **0.1200** | **0.1200** |
| Put | −1.8529 | −1.1721 | 3.1474 | **0.1224** | **0.1224** |

### 8.4 The Economic Content: Rent for Curvature

Combine (19.3) with the delta-neutral equation. Ignoring the small $r\Pi$ financing term, $\Theta\approx-\frac12\sigma^2S^2\Gamma$, so

$$\Delta\Pi\approx\tfrac12\Gamma\left(\Delta S^2-\sigma^2S^2\Delta t\right)$$

- The **break-even move** is $|\Delta S|=\sigma S\sqrt{\Delta t}$: one standard deviation. For $S=100$ and $\sigma=20\%$ it is $100\times0.2/\sqrt{252}=\$1.26$ per day.
- A long-gamma trader wins when the market moves more than that and loses when it moves less.
- For the base position (short 100,000 calls), the hedged theta income is $\frac12\sigma^2S^2\Gamma/252\times100{,}000\approx\mathbf{\$1{,}249}$ per trading day.

> **Mental model.** Theta is the rent paid for gamma, and implied volatility sets the rent. Section 17.1 turns this into the central P&L identity of options trading.

---

## 9. Section 19.8 — Vega

### 9.1 Definition

$$\mathcal V=\frac{\partial f}{\partial\sigma}$$

where $\sigma$ is normally the option's **implied volatility**. Vega is not a letter of the Greek alphabet.

- BSM assumes constant volatility, so in theory all options on an asset share one implied volatility. In practice volatility changes, and option values change with it.
- The underlying has **zero vega**. As with gamma, only options can change it.
- If all implied volatilities move by the same amount, a position of $-\mathcal V/\mathcal V_T$ in one traded option makes the book vega neutral.
- A gamma-neutral portfolio is generally *not* vega neutral, and vice versa. **To neutralize both you need at least two traded options.**

### 9.2 Example 19.5: Gamma *and* Vega Neutrality

| | Delta | Gamma | Vega |
|---|---:|---:|---:|
| Portfolio | 0 | −5,000 | −8,000 |
| Option 1 | 0.6 | 0.5 | 2.0 |
| Option 2 | 0.5 | 0.8 | 1.2 |

**Vega only, using Option 1.** Buy $8{,}000/2.0=4{,}000$ of Option 1. Delta rises by $4{,}000\times0.6=2{,}400$, so sell 2,400 units of the asset. Gamma improves only from $-5{,}000$ to $-5{,}000+4{,}000\times0.5=-3{,}000$.

**Both, using two options.** Solve

$$\begin{aligned}-5{,}000+0.5w_1+0.8w_2&=0\\-8{,}000+2.0w_1+1.2w_2&=0\end{aligned}$$

Multiply the first equation by 4: $2.0w_1+3.2w_2=20{,}000$. Subtract the second ($2.0w_1+1.2w_2=8{,}000$): $2.0w_2=12{,}000$.

$$\boxed{w_2=6{,}000,\qquad w_1=400}$$

New delta: $400\times0.6+6{,}000\times0.5=3{,}240$. **Sell 3,240 units** of the asset.

**General recipe** ($m$ Greeks, $m$ options):

1. Solve $\begin{pmatrix}\Gamma_1&\Gamma_2\\\mathcal V_1&\mathcal V_2\end{pmatrix}\begin{pmatrix}w_1\\w_2\end{pmatrix}=-\begin{pmatrix}\Gamma\\\mathcal V\end{pmatrix}$.
2. Compute the new delta and trade the underlying to remove it.

> **When it fails** *(beyond Hull)*. For options priced with the same $\sigma$, $\mathcal V=\Gamma S^2\sigma T$ (when $q=0$, and also with a yield $q$). Two options with the **same maturity** have the same vega/gamma ratio, so the matrix is singular. Use options with *different maturities*. This is also the answer to Question 19.11.

**The parallel-shift assumption.** The hedge assumes that every implied volatility moves by the same amount. In reality traders face a **volatility surface** (Chapter 20) that can tilt and bend. Short-dated implied volatilities tend to move more than long-dated ones, so vega is often calculated with smaller shifts for longer maturities (Section 23.6 of Hull).

### 9.3 Formula and Shape

$$\boxed{\mathcal V=S_0\sqrt T\,N'(d_1)}\qquad\text{(same for calls and puts)}$$

**Derivation.** $\dfrac{\partial c}{\partial\sigma}=SN'(d_1)\dfrac{\partial d_1}{\partial\sigma}-Ke^{-rT}N'(d_2)\dfrac{\partial d_2}{\partial\sigma}=SN'(d_1)\dfrac{\partial(d_1-d_2)}{\partial\sigma}=SN'(d_1)\sqrt T$. $\blacksquare$

**Figure 19.11** ($K=50$, $r=0$, $\sigma=25\%$, $T=2$):

| $S$ | 20 | 30 | 40 | 50 | 55 | 60 | 80 | 100 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vega | 0.61 | 7.58 | 20.35 | 27.77 | 28.09 | 26.64 | 14.52 | 5.75 | 2.01 |

Vega is always positive for a long European or American option. It peaks at 28.2 near $S=Ke^{(\frac12\sigma^2-r)T}=53.22$ *(beyond Hull)*.

**Example 19.6.** $\mathcal V=49\times\sqrt{0.3846}\times N'(0.0542)=\mathbf{12.1}$. A rise in implied volatility from 20% to 21% adds about $0.01\times12.1=\$0.121$ per share, or \$12,100 on the 100,000-share position.

### 9.4 Gamma or Vega?

| | Gamma | Vega |
|---|---|---|
| Risk | Large moves in $S$ between rebalancings (*realized* volatility) | Changes in *implied* volatility |
| Largest for | Short-dated at-the-money options | Long-dated at-the-money options |
| Growth with $T$ (at the money) | $\propto1/\sqrt T$ | $\propto\sqrt T$ |

Which one to hedge with the one available option depends on the time between rebalancings and on the volatility of volatility (Hull and White, 1987).

**Is BSM vega legitimate?** The model assumes constant volatility, so differentiating with respect to it looks odd. A stochastic-volatility model would be more correct in theory. Traders prefer the simpler approach of measuring exposure to moves in BSM implied volatility.

---

## 10. Section 19.9 — Rho

$$\rho=\frac{\partial f}{\partial r}$$

$$\boxed{\rho(\text{call})=KTe^{-rT}N(d_2),\qquad\rho(\text{put})=-KTe^{-rT}N(-d_2)}$$

**Derivation.** $r$ appears in $e^{-rT}$ and in $d_1,d_2$. The density terms cancel through the key identity because $\partial d_1/\partial r=\partial d_2/\partial r$. What remains is the derivative of $-Ke^{-rT}$ times $N(d_2)$. $\blacksquare$

**Why the signs?** A call holder pays $K$ later; a higher rate makes that payment cheaper today. A put holder receives $K$ later; a higher rate makes it worth less.

**Example 19.7.** $\rho=50\times0.3846\times e^{-0.0192}\times N(-0.0699)=\mathbf{8.91}$. A rise in the rate from 5% to 6% adds about $0.01\times8.91=\$0.0891$ per share.

**Which rate?** In practice $r$ is the risk-free rate for the option's maturity. A book with many maturities is therefore exposed to the whole term structure, not to one number.

**Variants**

| Underlying | Call rho | Put rho |
|---|---|---|
| Stock index (yield $q$) | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |
| Currency, domestic rate $r$ | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |
| Currency, foreign rate $r_f$ | $-Te^{-r_fT}S_0N(d_1)$ | $+Te^{-r_fT}S_0N(-d_1)$ |
| Futures option (holding $F_0$ fixed) | $-cT$ | $-pT$ |

Index options use $d_1,d_2$ with $q$; currency options use $q=r_f$. The futures case is negative for calls too, because $r$ enters only through the discount factor when $F_0$ is held fixed (proof in Question 19.23).

**How big is it?** For the base call a 1% rate move is worth \$0.09, while a 1% (0.49) stock move is worth \$0.26 and a 1-point volatility move \$0.12. Rho is minor for short-dated options but grows roughly in proportion to $T$, so it matters for multi-year options.

---

## 11. Section 19.10 — The Realities of Hedging

### 11.1 Ideal vs. Real

In an ideal world every Greek would be kept at zero by continuous trading. In practice:

| Greek | How it is managed | Why |
|---|---|---|
| Delta | Zeroed at least daily | One cheap trade in the underlying |
| Gamma, vega | Monitored against limits; reduced opportunistically | Options are hard to find in size at competitive prices |
| Theta | Watched, not hedged | It is certain, and it mirrors gamma |
| Rho | Managed with the desk's rate exposure | Usually small |

**Economies of scale.** Hedging a few options daily is uneconomic because each trade crosses the bid–ask spread. Hedging a large portfolio is reasonable because the cost *per option* is low. This is one reason why derivatives dealing is concentrated in large institutions.

### 11.2 Business Snapshot 19.1 — Dynamic Hedging in Practice

- **Organization.** One trader or group is responsible for all derivatives on a given underlying. Hull's example is one trader at Goldman Sachs responsible for everything that depends on the Australian dollar. A system computes the portfolio value and its Greeks.
- **Limits.** There is a limit for each Greek, and special permission is needed to exceed one at the end of a trading day.
  - *Delta limit:* expressed as the equivalent position in the underlying. A \$1 million limit with a \$50 stock means $|\Delta|\le1{,}000{,}000/50=20{,}000$.
  - *Vega limit:* maximum dollar exposure per 1% change in implied volatilities.
- **Daily routine.** Delta is brought to (or near) zero at the end of each day. Gamma and vega are monitored but not usually managed daily.
- **Structural bias.** Clients mostly *buy* options, so dealers accumulate **negative gamma and negative vega**. They are always looking for chances to buy options at competitive prices.
- **A natural mitigant.** Options are often sold close to the money, when gamma and vega are high. As time passes the asset usually moves away, and the option becomes deep in or out of the money with little gamma or vega.
- **The nightmare.** Written options that stay *very close to the money as maturity approaches*.

### 11.3 The Rebalancing Trade-Off

| Rebalance more often | Rebalance less often |
|---|---|
| Hedging error falls like $1/\sqrt n$ | Hedging error rises |
| Cost of trading rises like $\sqrt n$ | Cost of trading falls |

The best frequency depends on costs, gamma and risk appetite. Low-gamma books can be rebalanced slowly; high-gamma books cannot. Section 17.3 derives optimal rules, and Section 15 describes how machine learning attacks the same problem.

---

## 12. Section 19.11 — Scenario Analysis

### 12.1 The Idea

Greeks are *local*: they describe small changes. Traders therefore also revalue the whole portfolio under a set of specified moves over a chosen horizon. The horizon depends on how liquid the instruments are. Scenarios can be chosen by management or generated by a model.

### 12.2 Table 19.5

Portfolio of options on USD/EUR. Profit or loss over **2 weeks**, \$ million:

| Implied volatility change | −0.06 | −0.04 | −0.02 | 0.00 | +0.02 | +0.04 | +0.06 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **−2%** | +102 | +55 | +25 | +6 | −10 | −34 | −80 |
| **0%** | +80 | +40 | +17 | +2 | −14 | −38 | −85 |
| **+2%** | +60 | +25 | +9 | −2 | −18 | −42 | **−90** |

"+2%" means a change from 10% to 12%, not from 10% to 10.2%. All implied volatilities are assumed to change equally.

**Reading the grid as Greeks** *(beyond Hull)*

- **Delta:** values fall from left to right, so the book is short euros. Between $-0.02$ and $+0.02$ with volatility unchanged: $(-14-17)/0.04=-\$775$ million per 1.00 move.
- **Vega:** values fall from top to bottom, so vega is negative. At an unchanged exchange rate, about $(-2-6)/4=-\$2$ million per volatility point.
- **Gamma:** with volatility unchanged, the second difference at the centre is $17-2\times2+(-14)=-1$ (slightly negative). Further out it is $80-2\times2-85=-9$ over $\pm0.06$.
- **Theta:** the centre cell is $+2$. Time decay earns money, as it should for negative gamma.

The book has the typical dealer profile: short gamma, short vega, long theta. It also has a large unhedged delta.

### 12.3 The Worst Case Need Not Be in a Corner

In Table 19.5 the largest loss is in the lower right corner ($-90$). Usually it is at a corner, but not always. **A short butterfly spread loses most if the exchange rate stays where it is.**

**Our own grid** *(beyond Hull)*: spot 1.10, strikes 1.05/1.10/1.15, 3 months, $r=3\%$, $r_f=2\%$, $\sigma=10\%$. P&L over 2 weeks in cents per unit:

| Volatility change | −0.06 | −0.04 | −0.02 | 0.00 | +0.02 | +0.04 | +0.06 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **−2%** | +0.76 | +0.16 | −0.33 | **−0.49** | −0.26 | +0.24 | +0.78 |
| **0%** | +0.69 | +0.28 | −0.03 | −0.13 | +0.01 | +0.32 | +0.69 |
| **+2%** | +0.69 | +0.41 | +0.21 | +0.14 | +0.22 | +0.42 | +0.68 |

The worst cell is in the *middle* column. A risk manager who tested only extreme moves would miss it completely.

> **Lesson:** use a full grid with interior points, and extend it well beyond the range where the Greeks are reliable.

---

## 13. Section 19.12 — Extension of Formulas

### 13.1 Table 19.6: European Options on an Asset Paying a Yield $q$

$$d_1=\frac{\ln(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

| Greek | Call | Put |
|---|---|---|
| Delta | $e^{-qT}N(d_1)$ | $e^{-qT}[N(d_1)-1]$ |
| Gamma | $\dfrac{N'(d_1)e^{-qT}}{S_0\sigma\sqrt T}$ | same as call |
| Theta | $-\dfrac{S_0N'(d_1)\sigma e^{-qT}}{2\sqrt T}+qS_0N(d_1)e^{-qT}-rKe^{-rT}N(d_2)$ | $-\dfrac{S_0N'(d_1)\sigma e^{-qT}}{2\sqrt T}-qS_0N(-d_1)e^{-qT}+rKe^{-rT}N(-d_2)$ |
| Vega | $S_0\sqrt T\,N'(d_1)e^{-qT}$ | same as call |
| Rho | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |

All ten formulas were checked against central finite differences of the pricing formula; the largest relative discrepancy was below $10^{-6}$.

### 13.2 Which $q$ to Use

| Underlying | Set $S_0$ to | Set $q$ to | Note |
|---|---|---|---|
| Non-dividend stock | $S_0$ | 0 | |
| Stock index | Index level | Average dividend yield | |
| Currency | Spot rate | $r_f$ | A second rho for $r_f$ |
| Futures | $F_0$ | $r$ | Delta, gamma, theta, vega only; **rho is $-cT$ or $-pT$** |

**Written out for currencies and futures**

| Greek (call) | Currency | Futures option |
|---|---|---|
| Delta | $e^{-r_fT}N(d_1)$ | $e^{-rT}N(d_1)$, with respect to $F_0$ |
| Gamma | $\dfrac{N'(d_1)e^{-r_fT}}{S_0\sigma\sqrt T}$ | $\dfrac{N'(d_1)e^{-rT}}{F_0\sigma\sqrt T}$ |
| Theta | $-\dfrac{S_0N'(d_1)\sigma e^{-r_fT}}{2\sqrt T}+r_fS_0N(d_1)e^{-r_fT}-rKe^{-rT}N(d_2)$ | $-\dfrac{F_0N'(d_1)\sigma e^{-rT}}{2\sqrt T}+rc$ |
| Vega | $S_0\sqrt T\,N'(d_1)e^{-r_fT}$ | $F_0\sqrt T\,N'(d_1)e^{-rT}$ |
| Rho | $KTe^{-rT}N(d_2)$ and $-Te^{-r_fT}S_0N(d_1)$ | $-cT$ |

(In the futures theta, $rF_0N(d_1)e^{-rT}-rKe^{-rT}N(d_2)=rc$.)

### 13.3 Delta of Forward and Futures Contracts

| Contract | Value or price | Delta, no income | Delta, yield $q$ |
|---|---|---|---|
| Forward | $f=S_0e^{-qT}-Ke^{-rT}$ | $1$ | $e^{-qT}$ |
| Futures | $F_0=S_0e^{(r-q)T}$ | $e^{rT}$ | $e^{(r-q)T}$ |

**Why do they differ, even with constant rates and equal forward and futures prices?** When $S$ rises by $\Delta S$, both prices rise by $e^{(r-q)T}\Delta S$. The futures holder receives this gain almost at once through daily settlement. The forward holder receives it at maturity, so it is worth $e^{-rT}e^{(r-q)T}\Delta S=e^{-qT}\Delta S$ today.

Hedging a forward on a non-dividend stock is **hedge-and-forget**: delta is always 1 and no adjustment is needed.

**Using futures to hedge delta.** Let $T$ be the futures maturity, $H_A$ the required position in the asset and $H_F$ the equivalent position in futures. Because one unit of futures has the delta of $e^{(r-q)T}$ units of the asset:

$$H_F=e^{-rT}H_A\tag{19.5}$$

$$H_F=e^{-(r-q)T}H_A\tag{19.6}$$

$$H_F=e^{-(r-r_f)T}H_A\tag{19.7}$$

**Example 19.8.** A U.S. bank's currency options need a short position of £458,000. U.S. rate 4%, U.K. rate 7%, 9-month futures:

$$H_F=e^{-(0.04-0.07)\times9/12}\times458{,}000=\text{£}468{,}422$$

At £62,500 per contract: $468{,}422/62{,}500=7.49$, so **short 7 contracts**. (The printed figure is £468,442; full precision gives £468,422. The answer is unaffected.)

---

## 14. Section 19.13 — Portfolio Insurance

### 14.1 The Idea

A fund manager wants a put on the portfolio: protection against a fall with the upside kept. The manager can *buy* index puts (Chapter 17) or *create* the put synthetically.

**Creating an option synthetically** means holding a position in the underlying (or futures on it) whose delta equals the delta of the option wanted. It is the exact reverse of hedging that option.

**Why create it rather than buy it?**

1. Option markets may lack the liquidity to absorb a large fund's trades.
2. Fund managers often need strikes and expiry dates that exchanges do not list.

### 14.2 Method 1: Trade the Portfolio

$$\Delta_{\text{put}}=e^{-qT}[N(d_1)-1]\tag{19.8}$$

Here $S_0$ is the portfolio value, $K$ the insured level and $q$ the portfolio's dividend yield. The portfolio's $\sigma$ is usually taken as its beta times the volatility of a well-diversified index.

> **Rule:** at any time, the proportion of the original portfolio that should have been sold and placed in riskless assets is
> $$e^{-qT}[1-N(d_1)]$$

- Portfolio falls → put delta more negative → **sell more stock**.
- Portfolio rises → put delta less negative → **buy stock back**.

The cost of the insurance comes from always selling after a decline and buying after a rise.

**Example 19.9.** Portfolio \$90 million, $K=\$87$ million, $r=9\%$, $q=3\%$, $\sigma=25\%$, $T=0.5$. Index at 900. (Alternative: buy 1,000 index put contracts with strike 870.)

$$d_1=\frac{\ln(90/87)+(0.09-0.03+0.25^2/2)\times0.5}{0.25\sqrt{0.5}}=0.4499$$

$$\Delta=e^{-0.03\times0.5}[N(0.4499)-1]=\mathbf{-0.3215}$$

Sell **32.15%** of the portfolio (about \$28.9 million) and invest the proceeds at the risk-free rate.

| Value after 1 day | Required delta | Action |
|---:|---:|---|
| \$88 million | −0.3679 | Sell a further **4.64%** of the original portfolio |
| \$90 million | −0.3215 | None |
| \$92 million | −0.2787 | Repurchase **4.28%** |

(The minus sign on 0.3679 is missing in the printed text. Hull holds $T$ at 0.5 in these figures; allowing for the day changes the deltas only in the fourth decimal: −0.3682 and −0.2787.)

### 14.3 Method 2: Trade Index Futures

Futures usually have lower transaction costs than the underlying stocks. Combine (19.6) and (19.8), with $T^*$ the futures maturity. The dollar amount of futures to short, as a proportion of the portfolio, is

$$e^{-qT}e^{-(r-q)T^*}[1-N(d_1)]=e^{q(T^*-T)}e^{-rT^*}[1-N(d_1)]$$

If the portfolio is worth $A_1$ times the index and each contract is on $A_2$ times the index, the number of contracts to short is

$$\boxed{e^{q(T^*-T)}e^{-rT^*}[1-N(d_1)]\frac{A_1}{A_2}}$$

**Example 19.10.** 9-month futures, $T=0.5$, $T^*=0.75$, $A_1=90{,}000{,}000/900=100{,}000$, $A_2=250$:

$$e^{0.03\times0.25}\,e^{-0.09\times0.75}\,[1-N(0.4499)]\times\frac{100{,}000}{250}=122.96\approx\mathbf{123\text{ contracts short}}$$

The stock portfolio stays intact and only the overlay is adjusted.

### 14.4 When the Portfolio's Beta Is Not 1

1. Calculate beta.
2. Find the index options that would give the protection. The strike is the index level expected (through CAPM) when the portfolio reaches its insured value, and the number is **beta times** the number for $\beta=1$.
3. Create those options synthetically with index futures.

Question 19.13 works this through completely.

### 14.5 Impact on Volatility

Portfolio insurers sell when the market falls and buy when it rises. Both actions can **amplify** moves:

- Selling stock pushes the index down directly.
- Selling index futures pushes futures prices down; index arbitrage (Chapter 5) then transmits the pressure to stocks.
- Informal versions of the same behaviour, such as investors who cut losses in a falling market, add to the effect.

Whether this matters depends on size. If insurance trades are a very small share of all trades there is probably no effect. If the strategy becomes popular, it is liable to destabilize the market, as it did in 1987.

> **In Greek terms** *(beyond Hull)*: portfolio insurers behave like traders who are *short gamma*, even though the finished product is long gamma. They supply no stabilizing trades. If the market as a whole is short gamma, every fall generates selling, which generates a further fall.

### 14.6 Business Snapshot 19.2 — Was Portfolio Insurance to Blame for the 1987 Crash?

| Date or item | Fact |
|---|---|
| Equity assets under portfolio insurance rules | \$60–90 billion |
| Wed. Oct. 14 – Fri. Oct. 16, 1987 | Market down about 10%, much of it on Friday afternoon |
| Sales the rules should have generated | At least \$12 billion of equity or index futures |
| Sales actually completed | Only \$4 billion |
| **Mon. Oct. 19, 1987** | **Dow falls more than 20%** |
| Three portfolio insurers' sell programs | Almost 10% of New York Stock Exchange sales |
| Portfolio insurance share of index futures sales | 21.3% |

- Insurers began Monday with a huge backlog of selling already dictated by their models.
- Other investors probably sold heavily because they **anticipated** those trades, which made the fall worse.
- The market fell so fast, and exchange systems were so overloaded, that many insurers could not execute and did not get their protection. The popularity of the schemes has declined significantly since.

> **Moral:** it is dangerous to follow a trading strategy, *even a hedging strategy*, when many other market participants are doing the same thing.

### 14.7 A Real Put vs. a Synthetic Put in a Gap *(beyond Hull)*

Take Example 19.9 with its initial 32.15% sale. Suppose the market gaps down in one day before any rebalancing (dividends and one day's interest ignored):

| Instant fall | Uninsured | Synthetic put (no time to trade) | With a purchased put, net of its \$3.70 million premium |
|---:|---:|---:|---:|
| 5% | 85.5 | 86.9 | 87.2 |
| 10% | 81.0 | 83.9 | 84.9 |
| 20% | 72.0 | **77.8** | **81.9** |

(\$ million; mark-to-market with volatility held at 25%.) The purchased put also guarantees the \$87 million floor at expiry, before its premium. The synthetic version is already far below the floor and is about to lock the loss in by selling. **Buying a put transfers gap risk and volatility risk to the seller. Replicating it means keeping both.**

---

## 15. Section 19.14 — Application of Machine Learning to Hedging

### 15.1 Why Greeks Are Not Enough

Hedging is a **sequence of decisions**. With no trading frictions, setting the Greeks to zero is optimal. With significant trading costs it is not, because today's trade affects tomorrow's costs. The hedger should take this into account.

### 15.2 Reinforcement Learning

Reinforcement learning is the machine learning tool for sequential decision problems. It has produced programs that play chess and Go better than any human. Applied to hedging, it needs:

| Ingredient | In the hedging problem |
|---|---|
| State | Asset price, time to maturity, current hedge position (possibly volatility) |
| Action | New hedge position |
| Reward | Change in value of the hedged book minus trading costs |
| Data | Many possible futures, generated by **Monte Carlo simulation** of an assumed process |
| Method | Systematic trial and error |

### 15.3 The Objective

$$\boxed{\min\;X+cY}$$

$X$ is the expected cost of hedging, $Y$ is the standard deviation of the profit or loss, and $c$ sets the trade-off. Risk can be reduced only by paying more in trading costs. The algorithm uses the simulated paths to learn the strategy that optimizes this objective.

**Papers Hull cites:** Cao, Chen, Hull and Poulos, "Deep Hedging of Derivatives Using Reinforcement Learning" (2019 working paper; *Journal of Financial Data Science*, 2021); Buehler, Gonon, Teichmann and Wood, "Deep Hedging" (*Quantitative Finance*, 2019); Kolm and Ritter, "Dynamic Replication and Hedging: A Reinforcement Learning Approach" (*Journal of Financial Data Science*, 2019).

### 15.4 BSM Delta vs. a Learned Hedge

| | BSM delta hedging | Machine-learned hedging |
|---|---|---|
| Depends on | $S$, $t$, $\sigma$ | $S$, $t$, $\sigma$ **and the current position** |
| Trading costs | Ignored | Built into the objective |
| Risk measure | None: aims for zero variance in continuous time | Any: standard deviation, tail risk, and so on |
| Market model | Geometric Brownian motion | Whatever can be simulated |
| Main weakness | Over-trades when costs are high | Only as good as the simulator; harder to explain and validate |

The current position matters because the best response to costs is to *tolerate* small mismatches. If you are already close to delta, do nothing. Section 17.4 states the full mathematical problem and reports a small neural-network experiment that we ran.

---

## 16. Appendix — Taylor Series Expansions and Greek Letters

### 16.1 The Expansion with Constant Volatility

$\Pi$ is a function of $S$ and $t$ only:

$$\Delta\Pi=\frac{\partial\Pi}{\partial S}\Delta S+\frac{\partial\Pi}{\partial t}\Delta t+\frac12\frac{\partial^2\Pi}{\partial S^2}\Delta S^2+\frac12\frac{\partial^2\Pi}{\partial t^2}\Delta t^2+\frac{\partial^2\Pi}{\partial S\,\partial t}\Delta S\,\Delta t+\cdots\tag{19A.1}$$

### 16.2 Why the Gamma Term Survives

In ordinary calculus a squared small change is negligible. Here it is not, because of the Wiener process:

$$\Delta S=\mu S\,\Delta t+\sigma S\,\epsilon\sqrt{\Delta t},\qquad\epsilon\sim\phi(0,1)$$

So $\Delta S$ has order $\sqrt{\Delta t}$. Squaring:

$$\Delta S^2=\sigma^2S^2\epsilon^2\,\Delta t+2\mu\sigma S^2\epsilon\,\Delta t^{3/2}+\mu^2S^2\Delta t^2$$

The leading term has order $\Delta t$, **the same as the theta term**. It is also random ($\epsilon^2$), with mean $\sigma^2S^2\Delta t$.

| Term | Order | Random? | Base call, one day, one-$\sigma$ move ($\Delta S=0.617$) |
|---|---|---|---:|
| $\Delta\cdot\Delta S$ | $\Delta t^{1/2}$ | Yes | 0.3220 |
| $\Theta\,\Delta t$ | $\Delta t$ | No | −0.0171 |
| $\frac12\Gamma\,\Delta S^2$ | $\Delta t$ | Yes | 0.0125 |
| $\frac{\partial^2\Pi}{\partial S\partial t}\Delta S\,\Delta t$ | $\Delta t^{3/2}$ | Yes | −0.0005 |
| $\frac16\frac{\partial^3\Pi}{\partial S^3}\Delta S^3$ | $\Delta t^{3/2}$ | Yes | −0.0001 |
| $\frac12\frac{\partial^2\Pi}{\partial t^2}\Delta t^2$ | $\Delta t^2$ | No | Smaller still |

The numbers show the hierarchy. Theta and gamma are the same size, and everything below them is negligible.

### 16.3 Consequences

- **Delta hedging** eliminates the first term. The second is not random.
- **Gamma neutrality** eliminates the third.
- Drop everything of higher order than $\Delta t$ and, for a delta-neutral portfolio,

$$\Delta\Pi=\Theta\,\Delta t+\tfrac12\Gamma\,\Delta S^2$$

which is equation (19.3). This is Itô's lemma in discrete form. As $\Delta t\to0$, $\sum\Delta S^2\to\int\sigma^2S^2dt$ and the randomness of the gamma term averages out.

### 16.4 The Practitioner Black–Scholes Expansion

When $f$ depends on $S$ and $\sigma_{\text{imp}}$ (ignoring rates and dividends), Hull writes, for a short period:

$$\Delta f=\frac{\partial f}{\partial S}\Delta S+\frac{\partial f}{\partial\sigma_{\text{imp}}}\Delta\sigma_{\text{imp}}+\frac12\frac{\partial^2f}{\partial S^2}(\Delta S)^2+\frac12\frac{\partial^2f}{\partial\sigma_{\text{imp}}^2}(\Delta\sigma_{\text{imp}})^2+\frac{\partial^2f}{\partial S\,\partial\sigma_{\text{imp}}}\Delta S\,\Delta\sigma_{\text{imp}}+\cdots$$

Delta, vega and gamma hedging deal with the first three terms, the most important ones. Some traders also track $\partial^2f/\partial\sigma_{\text{imp}}^2$ (**volga**) and $\partial^2f/\partial S\,\partial\sigma_{\text{imp}}$ (**vanna**).

**With time and rates included**, to the order that matters:

$$\boxed{\Delta\Pi\approx\Theta\,\Delta t+\Delta\,\Delta S+\tfrac12\Gamma(\Delta S)^2+\mathcal V\,\Delta\sigma+\rho\,\Delta r}$$

Implied volatility and rates are also diffusion-like, so $\Delta\sigma$ and $\Delta r$ have order $\sqrt{\Delta t}$. Their squares and cross-products therefore have order $\Delta t$ too. Strictly, vanna and volga belong at the same order as gamma. They are often omitted because they are small near the money, and Section 17.2 shows when that is a mistake.

### 16.5 A P&L Explain *(beyond Hull)*

Base call. Over one week the stock rises by \$1.50 and implied volatility by 2 points. The true price change is **1.0011**.

| Term | Contribution | Running total |
|---|---:|---:|
| Delta: $0.5216\times1.5$ | +0.7824 | 0.7824 |
| Theta: $-4.3053/52$ | −0.0828 | 0.6996 |
| Gamma: $\frac12\times0.0655\times1.5^2$ | +0.0737 | 0.7734 |
| Vega: $12.105\times0.02$ | +0.2421 | 1.0155 |
| Vanna: $0.1391\times1.5\times0.02$ | +0.0042 | 1.0196 |
| Volga | −0.0000 | 1.0196 |
| Charm: $-0.1968\times1.5/52$ | −0.0057 | 1.0139 |
| Veta: $-15.413\times0.02/52$ | −0.0059 | 1.0080 |
| Speed | −0.0011 | 1.0069 |
| **Actual** | | **1.0011** |

Four Greeks explain the move to within 1.5 cents on a \$1 change. Trading desks run this decomposition every day; a large "unexplained" line is a sign of a model, data or booking problem.

### 16.6 Portfolios

Different strikes and maturities have different implied volatilities, so a book is exposed to the many ways the **volatility surface** can change. That is the subject of Chapter 20.

---

## 17. Advanced Extensions

*Everything in this section goes beyond Hull's Chapter 19.*

### 17.1 The Fundamental Theorem of Derivatives Trading

#### (a) One-step identity

Buy an option at implied volatility $\sigma_i$, delta hedge it at that same volatility, and finance the position at $r$. Over $[t,t+\Delta t]$ the P&L is

$$\Delta\text{P\&L}=\underbrace{\Delta V}_{\text{option}}-\underbrace{\Delta\cdot\Delta S}_{\text{hedge}}-\underbrace{r(V-S\Delta)\Delta t}_{\text{financing}}$$

*Step 1: Taylor expansion with $\sigma_i$ held constant.*

$$\Delta V=\Theta\,\Delta t+\Delta\cdot\Delta S+\tfrac12\Gamma\,\Delta S^2+O(\Delta t^{3/2})$$

*Step 2: substitute.* The delta terms cancel:

$$\Delta\text{P\&L}=\left[\Theta-r(V-S\Delta)\right]\Delta t+\tfrac12\Gamma\,\Delta S^2+O(\Delta t^{3/2})$$

*Step 3: apply (19.4) at volatility $\sigma_i$.* The bracket equals $-\frac12\sigma_i^2S^2\Gamma$. Hence

$$\boxed{\Delta\text{P\&L}=\tfrac12S^2\Gamma\left[\left(\frac{\Delta S}{S}\right)^2-\sigma_i^2\Delta t\right]+O(\Delta t^{3/2})=\tfrac12S^2\Gamma\left(\sigma_{\text{realized}}^2-\sigma_{\text{implied}}^2\right)\Delta t+O(\Delta t^{3/2})}$$

with $\sigma_{\text{realized}}^2\equiv(\Delta S/S)^2/\Delta t$ for that step. $\blacksquare$

$S^2\Gamma$ is the **dollar gamma** (some desks use $S^2\Gamma/100$, the change in dollar delta for a 1% move). Drift does not appear anywhere: a delta hedger trades volatility, not direction.

**Numerical test.** $S=K=100$, $r=0$, $\sigma_i=20\%$, $T=0.25$, one trading day. $\Gamma=0.03984$.

| Move | Exact hedged P&L | Formula |
|---:|---:|---:|
| 0.5% | −0.0268 | −0.0266 |
| 1.26% (break-even) | −0.0003 | 0.0000 |
| 2% | +0.0472 | +0.0481 |
| 4% | +0.2786 | +0.2871 |

#### (b) The full-life result

Let the true process be $dS=\mu_tS\,dt+\sigma_tS\,dz$ with *any* volatility process $\sigma_t$, while the hedger uses constant $\sigma_i$. Compounding the instantaneous P&L to $T$:

$$\boxed{\text{P\&L}_T=\frac12\int_0^Te^{r(T-t)}S_t^2\,\Gamma_i(S_t,t)\left(\sigma_t^2-\sigma_i^2\right)dt}$$

where $\Gamma_i$ is BSM gamma at $\sigma_i$. This is a pathwise identity for continuous paths. **It holds without assuming that BSM is true.** A corollary (El Karoui, Jeanblanc-Picqué and Shreve, 1998): if $\Gamma_i\ge0$ and $\sigma_i\ge\sigma_t$ always, a *seller* who hedges at $\sigma_i$ never loses. This is why BSM hedging is robust as long as volatility is not underestimated.

#### (c) Hedge at implied or at realized volatility?

| Hedge with | Final P&L | Path to the final P&L |
|---|---|---|
| Implied $\sigma_i$ | Random: $\frac12\int e^{r(T-t)}S^2\Gamma_i(\sigma_t^2-\sigma_i^2)dt$. Its *sign* is certain if $\sigma_t>\sigma_i$ throughout | Smooth: no $dz$ term |
| Realized $\sigma_a$ (constant and known) | Certain: $[V(\sigma_a)-V(\sigma_i)]e^{rT}$ | Noisy marks along the way |

The second row holds because hedging at the true volatility replicates an option worth $V(\sigma_a)$ that was bought for $V(\sigma_i)$.

#### (d) Path dependence: gamma-weighted realized variance

Define weights $w_t=\frac12e^{r(T-t)}S_t^2\Gamma_i(S_t,t)$. Then

$$\text{P\&L}_T=\left(\sigma_{\Gamma}^2-\sigma_i^2\right)\int_0^Tw_t\,dt,\qquad\boxed{\sigma_\Gamma^2=\frac{\int_0^Tw_t\sigma_t^2\,dt}{\int_0^Tw_t\,dt}}$$

**You are not paid on realized variance. You are paid on realized variance *weighted by dollar gamma*.** Volatility that arrives when the option is deep in or out of the money earns nothing.

*Three deterministic paths, all with exactly 24% realized volatility* (long call, $S_0=K=100$, 63 daily steps, bought at 20%):

| Path | P&L per option |
|---|---:|
| Alternating up and down, pinned near the strike | **+1.573** |
| The same daily move, always up | +0.135 |
| The same daily move, always down | +0.133 |

The same realized volatility gives P&L that differs by a factor of twelve.

*Simulation (40,000 paths, bought and hedged at 20%, 63 daily steps):*

| True volatility | Mean P&L | $V(\sigma)-V(20\%)$ | Standard deviation | Probability of loss |
|---|---:|---:|---:|---:|
| 25% throughout | +0.999 | +0.996 | 0.685 | 2% |
| 20% throughout | −0.005 | 0 | 0.433 | 51% |
| 15% throughout | −0.997 | −0.996 | 0.455 | 99.8% |
| 10% then about 26% (average variance $0.2^2$) | 0.000 | 0 | 0.682 | 59% |
| About 26% then 10% (average variance $0.2^2$) | +0.005 | 0 | 0.707 | 44% |

The last two rows show that being right about average variance fixes the *mean* only. The timing of volatility adds about 60% to the risk.

> **How to get a pure variance exposure.** Hold options with weights proportional to $1/K^2$ across all strikes. Each contributes dollar gamma near its own strike, and the total is independent of $S$. That is the replicating portfolio of a **variance swap** (Chapter 26).

### 17.2 Second-Order Cross-Greeks

#### (a) Exact formulas (yield $q$, time to maturity $T$)

Time derivatives are with respect to *calendar time* $t$, so $\partial/\partial t=-\partial/\partial T$. Some sources use the opposite sign.

| Greek | Definition | BSM formula | Call = put? |
|---|---|---|---|
| **Vanna** | $\dfrac{\partial^2V}{\partial S\,\partial\sigma}=\dfrac{\partial\Delta}{\partial\sigma}=\dfrac{\partial\mathcal V}{\partial S}$ | $-e^{-qT}N'(d_1)\dfrac{d_2}{\sigma}=\dfrac{\mathcal V}{S}\left(1-\dfrac{d_1}{\sigma\sqrt T}\right)$ | Yes |
| **Volga (vomma)** | $\dfrac{\partial^2V}{\partial\sigma^2}=\dfrac{\partial\mathcal V}{\partial\sigma}$ | $\mathcal V\,\dfrac{d_1d_2}{\sigma}$ | Yes |
| **Charm** | $\dfrac{\partial\Delta}{\partial t}$ | $\pm qe^{-qT}N(\pm d_1)-e^{-qT}N'(d_1)\dfrac{2(r-q)T-d_2\sigma\sqrt T}{2T\sigma\sqrt T}$ | Only if $q=0$ |
| **Veta** | $\dfrac{\partial\mathcal V}{\partial t}$ | $\mathcal V\left[q+\dfrac{(r-q)d_1}{\sigma\sqrt T}-\dfrac{1+d_1d_2}{2T}\right]$ | Yes |
| **Vera** | $\dfrac{\partial^2V}{\partial\sigma\,\partial r}=\dfrac{\partial\rho}{\partial\sigma}$ | $-KTe^{-rT}N'(d_2)\dfrac{d_1}{\sigma}$ | Yes |
| **Speed** | $\dfrac{\partial\Gamma}{\partial S}$ | $-\dfrac\Gamma S\left(\dfrac{d_1}{\sigma\sqrt T}+1\right)$ | Yes |
| **Color** | $\dfrac{\partial\Gamma}{\partial t}$ | $\Gamma\left[q+\dfrac{(r-q)d_1}{\sigma\sqrt T}+\dfrac{1-d_1d_2}{2T}\right]$ | Yes |
| **Zomma** | $\dfrac{\partial\Gamma}{\partial\sigma}$ | $\Gamma\,\dfrac{d_1d_2-1}{\sigma}$ | Yes |

(Upper signs for calls, lower for puts.) Every formula was verified by central finite differences with $q=3\%$, for both calls and puts.

**Proof of vanna.** $\Delta=e^{-qT}N(d_1)$ and $\dfrac{\partial d_1}{\partial\sigma}=\sqrt T-\dfrac{d_1}\sigma=-\dfrac{d_2}\sigma$. Multiply. **Proof of volga.** $\ln\mathcal V=\text{const}-\frac12d_1^2$, so $\dfrac{\partial\mathcal V}{\partial\sigma}=-\mathcal Vd_1\dfrac{\partial d_1}{\partial\sigma}=\mathcal V\dfrac{d_1d_2}\sigma$. $\blacksquare$

#### (b) Values across strikes ($S=49$, $r=5\%$, $\sigma=20\%$, $T=20/52$, $q=0$)

| $K$ | Gamma | Vega | Vanna | Volga | Charm | Veta | Speed | Color |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.0226 | 4.18 | −0.918 | 40.7 | +0.183 | −13.6 | −0.0059 | −0.015 |
| 46 | 0.0504 | 9.31 | −0.923 | 20.4 | +0.116 | −14.7 | −0.0071 | +0.052 |
| 49 | 0.0641 | 11.84 | −0.181 | 1.2 | −0.110 | −14.7 | −0.0036 | +0.087 |
| 50 | 0.0655 | 12.11 | +0.139 | −0.2 | −0.197 | −15.4 | −0.0019 | +0.087 |
| 52 | 0.0634 | 11.71 | +0.744 | 5.9 | −0.349 | −18.0 | +0.0014 | +0.067 |
| 56 | 0.0454 | 8.38 | +1.356 | 35.4 | −0.464 | −23.0 | +0.0055 | −0.007 |
| 60 | 0.0241 | 4.45 | +1.128 | 48.5 | −0.352 | −20.9 | +0.0051 | −0.051 |

- **Vega** is concentrated at the money.
- **Volga** is almost zero at the money and large in both wings: it is the Greek of the **butterfly** (smile curvature).
- **Vanna** changes sign near the money: it is the Greek of the **risk reversal** (smile skew).

#### (c) What each one is used for

| Greek | Practical use |
|---|---|
| Vanna | Predicts how delta moves when volatility moves. A delta-neutral book with vanna is not delta neutral after a volatility shock |
| Volga | Convexity in volatility. Positive volga gains from volatility *of* volatility |
| Charm | Delta drift overnight and over weekends. It explains hedging flows as options near expiry |
| Veta | How fast a vega hedge decays |
| Vera | Interaction of rate and volatility risk; relevant for long-dated options |
| Speed, color, zomma | How a gamma hedge decays as price, time and volatility change |

#### (d) How vanna and volga generate the smile

Let implied volatility move as $d\sigma_i=\alpha\,dt+\nu\,dw$ with $\text{corr}(dz,dw)=\varrho$ and instantaneous volatility $\sigma_t$. A delta-hedged long option earns

$$d\text{P\&L}=\underbrace{\tfrac12S^2\Gamma(\sigma_t^2-\sigma_i^2)dt}_{\text{gamma carry}}+\mathcal V\,d\sigma_i+\underbrace{\text{Vanna}\cdot\varrho\,\sigma_tS\nu\,dt}_{\text{skew carry}}+\underbrace{\tfrac12\text{Volga}\cdot\nu^2dt}_{\text{convexity carry}}$$

Under the risk-neutral measure the expected value must be zero:

$$\boxed{\tfrac12S^2\Gamma\left(\sigma_i^2-\sigma_t^2\right)=\mathcal V\alpha+\varrho\,\sigma_tS\nu\cdot\text{Vanna}+\tfrac12\nu^2\cdot\text{Volga}}$$

An option with favourable vanna or volga must have a **higher implied volatility**, so that it pays more theta.

- **Equity skew.** Spot and volatility are negatively correlated ($\varrho<0$). A low-strike option has negative vanna, so $\varrho\times\text{Vanna}>0$ and its implied volatility is higher. High strikes have positive vanna and lower implied volatility. The result is a downward-sloping skew.
- **FX smile.** With $\varrho\approx0$ the volga term dominates. Volga is positive in both wings, so both wings are lifted. The result is a symmetric smile.

#### (e) Hedging exotics: the vanna–volga method

An exotic such as a barrier option can have large vanna and volga even when its vega is small. FX desks hedge all three with the three liquid quotes: a 25-delta put ($K_1$), an at-the-money option ($K_2$) and a 25-delta call ($K_3$).

1. With flat volatility $\sigma_{\text{ATM}}$, find weights $x_1,x_2,x_3$ that match the exotic's vega, vanna and volga.
2. Correct the flat price by the extra cost of the hedge at market prices:

$$V^{VV}=V^{BS}(\sigma_{\text{ATM}})+\sum_{i=1}^3x_i\left[C^{\text{mkt}}(K_i)-C^{BS}(K_i;\sigma_{\text{ATM}})\right]$$

For a European option with strike $K$ the weights are explicit (Castagna and Mercurio, 2007). The first is

$$x_1=\frac{\mathcal V(K)}{\mathcal V(K_1)}\,\frac{\ln(K_2/K)\ln(K_3/K)}{\ln(K_2/K_1)\ln(K_3/K_1)}$$

with $x_2$ and $x_3$ following the same pattern.

*Example.* $S=1.10$, $r=4\%$, $r_f=2.5\%$, $T=0.5$, at-the-money volatility 8%, 25-delta risk reversal $-1.0\%$, butterfly $+0.25\%$. The pillar volatilities are $8+0.25\pm0.5$: 8.75% at $K_1=1.0657$, 8.00% at $K_2=1.1101$ and 7.75% at $K_3=1.1511$.

| Strike | $x_1$ | $x_2$ | $x_3$ | Flat price | Vanna–volga price | Implied volatility |
|---:|---:|---:|---:|---:|---:|---:|
| 1.00 | 1.103 | −1.099 | 0.530 | 0.10693 | 0.10860 | 10.09% |
| 1.05 | 1.300 | −0.567 | 0.223 | 0.06255 | 0.06476 | 9.11% |
| 1.12 | −0.099 | 0.908 | 0.192 | 0.01932 | 0.01902 | 7.90% |
| 1.20 | 0.517 | −1.290 | 1.572 | 0.00232 | 0.00228 | 7.97% |

Solving the $3\times3$ system numerically gives the same weights as the explicit formula. For path-dependent exotics the correction is usually scaled by a survival probability, and the method is a market heuristic rather than an arbitrage-free model.

### 17.3 Transaction Costs: Leland, Boyle–Vorst, Whalley–Wilmott

#### (a) Leland (1985)

Let $k$ be the **round-trip** proportional cost (so one trade costs $\frac k2$ of its value) and $\Delta t$ the rebalancing interval.

*Step 1.* Shares traded at each step: $|\Delta\delta|\approx\Gamma|\Delta S|$.

*Step 2.* $E|\Delta S|=\sigma S\sqrt{\Delta t}\;E|\epsilon|=\sigma S\sqrt{\dfrac{2\Delta t}\pi}$.

*Step 3.* Expected cost per unit time:

$$\frac1{\Delta t}\cdot\frac k2S\cdot\Gamma\,\sigma S\sqrt{\frac{2\Delta t}{\pi}}=\frac12\sigma^2S^2\Gamma\cdot\sqrt{\frac2\pi}\frac k{\sigma\sqrt{\Delta t}}$$

*Step 4.* It has the same form as the gamma term in the BSM equation. A **seller** (who needs $\Gamma>0$ replicated) charges for it by using a higher volatility:

$$\boxed{\hat\sigma^2=\sigma^2\left(1+\sqrt{\frac2\pi}\,\frac k{\sigma\sqrt{\Delta t}}\right)}$$

A **buyer** uses a minus sign, so transaction costs create a bid–offer spread in volatility. The minus version requires the Leland number $\sqrt{2/\pi}\,k/(\sigma\sqrt{\Delta t})$ to be below 1. For books with gamma of mixed sign the equation becomes nonlinear (Hoggard, Whalley and Wilmott, 1994).

*Base option, one-way cost 0.25% ($k=0.5\%$):*

| Rebalance | Leland number | $\hat\sigma$ seller | $\hat\sigma$ buyer | Seller's price | Buyer's price |
|---|---:|---:|---:|---:|---:|
| Every 4 weeks | 0.072 | 20.71% | 19.27% | 2.486 | 2.312 |
| Weekly | 0.144 | 21.39% | 18.51% | 2.569 | 2.220 |
| Five times a week | 0.322 | 22.99% | 16.47% | 2.763 | 1.973 |

The cost-free price is 2.401.

**Simulation check (20,000 paths).** Leland's price does not include the cost of setting up the initial hedge, about $0.0025\times49\times0.52=0.064$.

| Rebalance | Leland price + set-up | Simulated mean cost (Leland delta) | Standard deviation |
|---|---:|---:|---:|
| Every 4 weeks | 2.55 | 2.545 | 0.897 |
| Weekly | 2.63 | 2.635 | 0.478 |
| Five times a week | 2.83 | 2.828 | 0.227 |

> **Caveats.** (1) Costs grow like $1/\sqrt{\Delta t}$, so **continuous hedging would be infinitely expensive**. (2) With $k$ fixed, Leland's hedge does not converge exactly to the payoff as $\Delta t\to0$ (Kabanov and Safarian, 1997). Treat it as a very good engineering rule for realistic frequencies.

#### (b) Boyle–Vorst (1992)

Exact replication with costs in a binomial tree. In a tree every step moves by a full $\sigma\sqrt{\Delta t}$, so $E|\epsilon|=\sqrt{2/\pi}\approx0.798$ is replaced by 1:

$$\hat\sigma^2\approx\sigma^2\left(1+\frac k{\sigma\sqrt{\Delta t}}\right)$$

For weekly hedging this gives 21.73%, slightly above Leland's 21.39%.

#### (c) Whalley–Wilmott: the optimal no-transaction band

Leland trades at fixed *times*. It is better to trade when the *mismatch* is large. Maximizing expected exponential utility with proportional cost $\lambda$ per trade and risk aversion $\gamma$, and expanding for small costs, gives a band around the BSM delta:

$$\boxed{\left|\delta_t-\Delta_{BS}\right|\le B_t=\left(\frac32\,\frac{e^{-r(T-t)}\lambda S_t\Gamma_t^2}{\gamma}\right)^{1/3}}$$

**Rule:** inside the band, do nothing. If you leave it, trade only back to the *nearest edge*, not to the centre.

- $B\propto\lambda^{1/3}$: even tiny costs justify a visible band.
- $B\propto\Gamma^{2/3}$: a wider band where delta moves fastest, because chasing it is expensive.
- For the base option with $\lambda=0.25\%$ and $\gamma=1$: $B_0=0.092$, that is, hold anywhere between 0.43 and 0.61 shares.

*Comparison on the same paths (cost 0.25% one way, checked 400 times over the option's life):*

| Strategy | Mean total cost | Standard deviation | Trading cost |
|---|---:|---:|---:|
| BSM delta, weekly | 2.640 | 0.482 | 0.233 |
| Whalley–Wilmott, $\gamma=1$ | **2.585** | **0.391** | 0.180 |
| BSM delta, five times a week | 2.852 | 0.268 | 0.450 |
| Whalley–Wilmott, $\gamma=10$ | **2.665** | **0.248** | 0.263 |

The band is better on *both* cost and risk in each pair.

### 17.4 Deep Hedging

#### (a) Formulation (Buehler, Gonon, Teichmann and Wood, 2019)

A dealer has liability $Z$ at $T$, can trade hedging instruments $S$ at dates $t_0<\cdots<t_n=T$, and pays trading costs. Terminal wealth from strategy $\delta$ is

$$-Z+\sum_{k=0}^{n-1}\delta_{t_k}\cdot(S_{t_{k+1}}-S_{t_k})-C_T(\delta),\qquad C_T(\delta)=\sum_{k=0}^{n}\lambda S_{t_k}\left|\delta_{t_k}-\delta_{t_{k-1}}\right|$$

(with $\delta_{t_{-1}}=0$; setting $\delta_{t_n}=0$ includes the cost of liquidation). The dealer minimizes a **convex risk measure** $\varrho$:

$$\boxed{\pi(-Z)=\inf_{\theta}\;\varrho\left(-Z+\sum_k\delta_{t_k}^{\theta}\cdot\Delta S_{t_k}-C_T(\delta^\theta)\right)}$$

A convex risk measure satisfies:

1. **Monotonicity:** $X_1\ge X_2\Rightarrow\varrho(X_1)\le\varrho(X_2)$.
2. **Convexity:** diversification never increases risk.
3. **Cash invariance:** $\varrho(X+c)=\varrho(X)-c$, so $\varrho$ is a capital amount.

| Risk measure | Formula |
|---|---|
| Entropic (exponential utility) | $\frac1a\ln E[e^{-aX}]$ |
| Expected shortfall (CVaR) | $\inf_w\left\{w+\frac1{1-\alpha}E[(-X-w)^+]\right\}$ |
| Hull's $X+cY$ (mean plus $c$ standard deviations) | Convex and cash invariant, but *not* monotone, so not a convex risk measure in the strict sense |

**Indifference price.** The dealer should charge the $p$ that makes selling and not selling equally attractive:

$$p(Z)=\pi(-Z)-\pi(0)$$

With no frictions in a complete market this is the BSM price.

#### (b) The network

The strategy is a sequence of neural networks

$$\delta_{t_k}^\theta=F^{\theta_k}\left(I_{t_k},\,\delta_{t_{k-1}}^\theta\right)$$

where $I_{t_k}$ is any market information (price, time, implied volatility, signals). Feeding back the **previous position** makes the architecture (semi-)recurrent and lets it learn no-trade regions. Training:

1. Simulate a batch of paths from any market model.
2. Run the strategy along each path and compute terminal wealth.
3. Estimate $\varrho$ and differentiate through the entire trading history.
4. Update $\theta$ by stochastic gradient descent.

By universal approximation, the network value converges to the true optimum as the network grows. **No Greeks and no pricing equation are needed**, and the method accepts jumps, stochastic volatility, many instruments and trading limits.

**Relation to reinforcement learning.** Buehler et al. optimize the policy directly through a known simulator. Cao, Chen, Hull and Poulos (2021) use reinforcement learning with value functions that track both the expected cost and the expected *squared* cost, which allows the mean-plus-standard-deviation objective.

#### (c) A small experiment

We trained a network (two hidden layers of 32 units, about 300 gradient steps of 4,096 paths, under 30 seconds on a laptop) to hedge a short at-the-money call: $S_0=K=100$, $\sigma=20\%$, 20 daily steps, $r=\mu=0$. Objective: Hull's $X+1.5Y$. The network outputs the edges of a no-trade region. Results on 100,000 fresh paths (BSM price 2.247):

*Trading cost 0.5% one way*

| Strategy | Mean cost $X$ | St. dev. $Y$ | $X+1.5Y$ | Trading cost | Expected shortfall 95% |
|---|---:|---:|---:|---:|---:|
| No hedge | 2.230 | 3.398 | 7.327 | 0 | 12.21 |
| BSM delta every 5 days | 2.759 | 0.965 | 4.207 | 0.510 | 5.09 |
| BSM delta daily | 3.196 | 0.535 | 3.998 | 0.947 | 4.57 |
| Leland delta daily | 3.115 | 0.488 | 3.847 | 0.866 | 4.18 |
| Whalley–Wilmott, best of five $\gamma$ values tried† | 2.850 | 0.594 | 3.741 | – | – |
| **Learned strategy** | **2.873** | **0.555** | **3.705** | 0.624 | **4.09** |

† 60,000 separate paths, $\gamma=15$.

*Zero trading cost:* the network scored 2.893 against 2.891 for BSM delta. It **rediscovered delta hedging** from data.

**Conclusions.** The learned strategy cuts trading costs by about a third relative to daily delta hedging at nearly the same standard deviation, and it beats every rule we tried. Its lead over a well-tuned Whalley–Wilmott band is small (about 1%). In a one-asset GBM world, good asymptotic theory already captures most of the benefit. The case for machine learning is strongest where no such formula exists. This is one run with one random seed, so treat small differences as indicative.

#### (d) Risks

- **Simulator risk:** the network is optimal for the world it was trained in.
- **Statistical arbitrage:** if the simulator has drift, the network will speculate on it. Remove the drift first.
- **Validation:** there is no formula to audit. Compare with delta, stress the inputs and monitor live P&L.

### 17.5 Gamma–Theta Symmetry, and What Jumps Do to Delta Neutrality

#### (a) The mirror image

Long and short positions in the same delta-hedged option have equal and opposite P&L at every instant:

$$d\text{P\&L}_{\text{long}}=\tfrac12S^2\Gamma(\sigma_t^2-\sigma_i^2)dt=-\,d\text{P\&L}_{\text{short}}$$

| | Long option, delta hedged | Short option, delta hedged |
|---|---|---|
| Gamma / theta / vega | $+/-/+$ | $-/+/-$ |
| Rebalancing | Buy low, sell high ("gamma scalping") | Buy high, sell low |
| Most days | Small loss (theta) | Small gain (theta) |
| Occasionally | Large gain | **Large loss** |
| Wins when | Realized $>$ implied | Realized $<$ implied |

Calls and puts are also equivalent once delta hedged: they have the same gamma and vega, so "long hedged call" and "long hedged put" are the same trade.

The *P&L* is symmetric between the two sides, but its *distribution* is not. For a normal move $\epsilon$, one-step P&L is proportional to $\epsilon^2-1$. The long side wins only when $|\epsilon|>1$, about 32% of the time, but its gain is unlimited while its loss is capped at one day's theta. The short side is the reverse.

#### (b) Jumps

Under **Merton's jump–diffusion**, $\dfrac{dS}S=(r-\lambda\kappa)dt+\sigma_d\,dz+(Y-1)\,dN$, with jump intensity $\lambda$ and $\kappa=E[Y-1]$. When a jump occurs there is no chance to rebalance, and a delta-hedged *short* position loses

$$\boxed{L(Y)=V(SY)-V(S)-\Delta\cdot S(Y-1)\ \ge0}$$

By convexity, the option curve lies above its tangent. **Any jump, up or down, costs the short-gamma hedger money.** To second order $L\approx\frac12\Gamma S^2(Y-1)^2$. This is the "gamma bleed," and it does not shrink with more frequent trading.

*Short 100,000 base calls, delta hedged. Daily theta income \$1,249:*

| Jump | Loss (exact) | Gamma approximation | Days of theta wiped out |
|---:|---:|---:|---:|
| ±2% (down shown) | \$3,171 | \$3,147 | 2.5 |
| −5% | \$19,875 | \$19,671 | 16 |
| −10% | \$78,074 | \$78,686 | 63 |
| +10% | \$71,637 | \$78,686 | 57 |
| −20% | \$278,739 | \$314,742 | 223 |
| +20% | \$245,252 | \$314,742 | 196 |

A 20% jump costs more than the whole option premium of \$240,000. For large jumps the gamma approximation *overstates* the loss, because gamma falls away from the strike.

#### (c) More frequent hedging does not help

We compare pure diffusion with a jump–diffusion that has the *same total variance* (20% volatility): $\lambda=1$ jump per year, log-jump mean $-10\%$ and standard deviation 10%, and $\sigma_d=14.14\%$. The option is sold at the BSM price of 2.4005 and hedged with BSM delta at 20% (40,000 paths, P&L per share):

| Rebalancings | Diffusion: standard deviation | Jumps: standard deviation | Jumps: median | Jumps: 1% worst-case average |
|---:|---:|---:|---:|---:|
| 20 | 0.462 | 1.325 | +0.51 | −6.75 |
| 100 | 0.211 | 1.289 | +0.56 | −6.67 |
| 400 | 0.107 | 1.280 | +0.58 | −6.71 |

- Diffusion error roughly halves each time the frequency is multiplied by four or five. **Jump error hits a floor.**
- The hedger makes money about 80% of the time and looks skilful until a jump arrives.
- The mean P&L of about $+0.17$ is just the difference between the BSM price (2.4005) and the Merton price (2.2374).

**Pricing.** With $\lambda'=\lambda(1+\kappa)$, $r_n=r-\lambda\kappa+\frac{n\ln(1+\kappa)}T$ and $\sigma_n^2=\sigma_d^2+\frac{n\,s_J^2}T$ (where $s_J$ is the standard deviation of the log jump), Merton's price is

$$c=\sum_{n=0}^\infty\frac{e^{-\lambda'T}(\lambda'T)^n}{n!}\,c_{BSM}(r_n,\sigma_n)$$

It produces a steep short-dated skew. Implied volatilities here:

| Strike | 40 | 45 | 50 | 55 |
|---|---:|---:|---:|---:|
| Implied volatility | 23.8% | 21.0% | 18.7% | 17.3% |

**What to do about it**

1. **Accept incompleteness.** With random jump sizes the underlying alone cannot remove the risk.
2. **Use a minimum-variance hedge ratio:**
$$h^*=\frac{\sigma_d^2S\,\partial_SV+\lambda E\left[(Y-1)\left(V(SY)-V(S)\right)\right]}{S\left(\sigma_d^2+\lambda E[(Y-1)^2]\right)}$$
Here $h^*=0.437$, compared with 0.522 for BSM delta and 0.564 for Merton delta. (Expectations under the pricing measure.)
3. **Hedge options with options.** Buying wings reduces $L(Y)$ directly. This is the real argument for gamma hedging.
4. **Run scenario analysis** with large gaps (Section 12), because Greeks cannot see them.

> **The link to 1987.** Portfolio insurance assumed that the market would always trade at every price on the way down. A synthetic put is a hedge against diffusion. It is not a hedge against jumps.

---

## 18. Complete Worked Solutions to All Practice Questions (19.1–19.24)

*Every numerical answer below was checked in Python with assertion tests. Problems are paraphrased; see pp. 446–449 for Hull's wording.*

### Question 19.1
**Problem:** How can a short position in 1,000 options be made delta neutral when each option has a delta of 0.7?

**Solution:** The position's delta is $-1{,}000\times0.7=-700$. The underlying has delta 1, so **buy 700 shares**. The hedge holds only for small moves over a short time and must then be rebalanced.

---

### Question 19.2
**Problem:** Find the delta of an at-the-money six-month European call on a non-dividend-paying stock with $r=10\%$ and $\sigma=25\%$.

**Solution:** With $S_0=K$, $\ln(S_0/K)=0$:

$$d_1=\frac{(0.10+0.25^2/2)\times0.5}{0.25\sqrt{0.5}}=\frac{0.065625}{0.176777}=0.3712$$

$$\Delta=N(0.3712)=\mathbf{0.6448}$$

An at-the-money *spot* call has delta above 0.5 because the forward price is above the strike.

---

### Question 19.3
**Problem:** Explain: "The procedure for creating an option position synthetically is the reverse of the procedure for hedging the option position."

**Solution:** To **create** a long option synthetically, hold a position in the underlying whose delta *equals* the option's delta. For a call, hold $+N(d_1)$ shares.

To **hedge** a long option, hold a position whose delta is *minus* the option's delta. For a call, hold $-N(d_1)$ shares.

The two positions are equal and opposite at every moment. Equivalently, hedging a long option means creating a *short* option synthetically, and hedging a short option means creating a *long* one.

---

### Question 19.4
**Problem:** An out-of-the-money call with strike \$40 has a BSM price of \$4. The writer uses a stop-loss strategy, buying at \$40.10 and selling at \$39.90. Estimate the expected number of times the stock will be bought or sold.

**Solution:**

1. The option is out of the money, so there is no initial purchase. The present value of the expected cost of writing and hedging should equal the BSM price of \$4 (Section 3.4).
2. Each buy–sell round trip loses $40.10-39.90=\$0.20$, or \$0.10 per trade relative to the strike.
3. Expected number of trades $\approx4/0.10=\mathbf{40}$: about **20 purchases and 20 sales**.

*Approximations:* interest and the timing of cash flows are ignored. If the option finishes in the money, there is one more purchase than sale, because the final share is delivered.

---

### Question 19.5
**Problem:** The stock is at \$20. A call with strike \$25 is created synthetically by trading the stock. Which makes it more expensive: (a) the stock rises steadily from \$20 to \$35, or (b) it oscillates wildly and ends at \$35?

**Solution:** **Scenario (b).**

Creating a long call means holding $N(d_1)$ shares, so you buy after rises and sell after falls.

- **(a)** Delta climbs steadily toward 1. You buy at progressively higher prices but hardly ever sell, so few round-trip losses occur.
- **(b)** Delta swings up and down. Every swing makes you buy high and sell low, and the losses accumulate.

The payoff is \$10 per share in both cases; only the cost of producing it differs. In the language of Section 17.1, gamma-weighted realized variance is much higher in (b). (A purchased option costs the same in both cases, because its price is fixed at the start.)

---

### Question 19.6
**Problem:** Find the delta of a short position in 1,000 European calls on silver futures. The options mature in 8 months, the futures in 9 months; $F_0=\$8$, $K=\$8$, $r=12\%$, $\sigma=18\%$.

**Solution:** For a futures option set $q=r$, so delta with respect to the futures price is $e^{-rT}N(d_1)$, with $T=8/12$ (the *option's* life).

$$d_1=\frac{\ln(8/8)+(0.18^2/2)\times0.6667}{0.18\sqrt{0.6667}}=0.0735,\qquad N(d_1)=0.5293$$

$$e^{-0.12\times0.6667}\times0.5293=0.9231\times0.5293=0.4886$$

The short position in 1,000 options has delta $\mathbf{-488.6}$. If the futures price rises by \$0.01, the position loses about \$4.89.

---

### Question 19.7
**Problem:** In Question 19.6, what initial position is needed for delta hedging using (i) 9-month silver futures, (ii) silver itself, (iii) 1-year silver futures? Assume no storage costs.

**Solution:**

**(i) 9-month futures.** The delta above is with respect to this contract, so go **long futures on 488.6 ounces**.

**(ii) Silver.** With no storage costs, $F_0=S_0e^{0.12\times0.75}$. A \$1 rise in spot raises the 9-month futures by $e^{0.09}=\$1.0942$. The position's spot delta is $-488.6\times1.0942=-534.6$. **Buy 534.6 ounces** of silver.

**(iii) 1-year futures.** One unit has spot delta $e^{0.12\times1}$, so by (19.5):

$$H_F=e^{-0.12}\times534.6=\mathbf{474.2\text{ ounces, long}}$$

*Check:* directly from (i), $488.6\times e^{0.09-0.12}=474.2$. ✓

---

### Question 19.8
**Problem:** A company delta hedges a portfolio of *long* puts and calls on a currency. Is the best outcome (a) a virtually constant spot rate or (b) wild movements?

**Solution:** **(b) Wild movements.**

Long puts and calls both have positive gamma. For a delta-neutral portfolio

$$\Delta\Pi=\Theta\,\Delta t+\tfrac12\Gamma\,\Delta S^2$$

With $\Gamma>0$ and (normally) $\Theta<0$, the portfolio gains from a large move in either direction and loses time value if the rate stands still. More precisely, the company gains when realized volatility exceeds the implied volatility it paid.

---

### Question 19.9
**Problem:** Repeat Question 19.8 for a financial institution with *short* positions in puts and calls.

**Solution:** **(a) A virtually constant spot rate.**

The signs reverse: $\Gamma<0$ and (normally) $\Theta>0$. The institution collects time decay if nothing happens, and loses $\frac12|\Gamma|\Delta S^2$ on any large move, up or down.

---

### Question 19.10
**Problem:** An institution has sold 1,000 seven-month European calls on the yen. Spot 0.80 cents, strike 0.81 cents, U.S. rate 8%, Japanese rate 5%, volatility 15%. Calculate and interpret delta, gamma, vega, theta and rho of the position.

**Solution:** $T=7/12=0.5833$, $\sigma\sqrt T=0.11456$, $q=r_f=0.05$.

$$d_1=\frac{\ln(0.80/0.81)+(0.08-0.05+0.15^2/2)\times0.5833}{0.11456}=0.1016,\qquad d_2=-0.0130$$

$N(d_1)=0.5405$, $N(d_2)=0.4948$, $N'(d_1)=0.3969$, $e^{-r_fT}=0.9713$, $e^{-rT}=0.9544$.

| Greek | One call | Calculation |
|---|---:|---|
| Delta | 0.5249 | $0.9713\times0.5405$ |
| Gamma | 4.206 | $0.3969\times0.9713/(0.80\times0.11456)$ |
| Vega | 0.2355 | $0.80\times\sqrt{0.5833}\times0.3969\times0.9713$ |
| Theta | −0.0399 per year | Table 19.6 with $q=r_f$ |
| Rho (domestic) | 0.2231 | $0.81\times0.5833\times0.9544\times0.4948$ |
| Rho (foreign) | −0.2450 | $-0.5833\times0.9713\times0.80\times0.5405$ |

**The institution's position (−1,000 calls, each on one yen; money in cents)**

| Greek | Position | Interpretation |
|---|---:|---|
| Delta | **−524.9** | If the yen rises by 0.01 cent, the position loses about 5.25 cents. Hedge: buy ¥525 |
| Gamma | **−4,206** | If the yen rises by 0.01 cent, delta falls by about 42.1, to about −567 |
| Vega | **−235.5** | If volatility rises by 1 percentage point, the position loses about 2.36 cents |
| Theta | **+39.9 per year** | The position gains $39.89/365=0.109$ cent per calendar day |
| Rho (U.S. rate) | **−223.1** | If the U.S. rate rises by 1 point, the position loses about 2.23 cents |
| Rho (Japanese rate) | +245.0 | If the Japanese rate rises by 1 point, the position gains about 2.45 cents |

**Check by full revaluation:** a 0.01-cent rise in the yen costs 5.458 cents. Delta alone predicts 5.249; delta plus gamma predicts $5.249+\frac12\times4{,}206\times0.01^2=5.459$. ✓ This is a typical dealer position: short gamma, short vega, long theta.

---

### Question 19.11
**Problem:** When can a European option on a stock index be made both gamma neutral and vega neutral by adding a position in *one* other European option?

**Solution:** **When the two options have the same time to maturity** (and are valued with the same volatility).

From Table 19.6:

$$\Gamma=\frac{N'(d_1)e^{-qT}}{S_0\sigma\sqrt T},\qquad\mathcal V=S_0\sqrt T\,N'(d_1)e^{-qT}\quad\Longrightarrow\quad\frac{\mathcal V}\Gamma=S_0^2\sigma T$$

The strike has dropped out. Adding $w$ of the second option requires $w=-\Gamma_1/\Gamma_2$ *and* $w=-\mathcal V_1/\mathcal V_2$. Both hold only if the ratios $\mathcal V/\Gamma$ are equal, that is, $\sigma_1T_1=\sigma_2T_2$. With a common volatility, this means $T_1=T_2$. (With different implied volatilities the condition is $\sigma_1T_1=\sigma_2T_2$, although a uniform shift in volatility is then a less natural assumption.)

*Check:* $S=100$, $\sigma=20\%$, $T=0.25$ gives $\mathcal V/\Gamma=500$ for $K=90$, 100 and 120 alike.

---

### Question 19.12
**Problem:** A well-diversified portfolio worth \$360 million mirrors an index at 1,200. The manager wants insurance against a fall of more than 5% over six months. $r=6\%$, dividend yield 3% on both, index volatility 30%. (a) Cost with European puts? (b) Strategies using calls, with proof of equivalence. (c) Initial position using risk-free securities. (d) Initial position using 9-month index futures.

**Solution:** The portfolio is $360{,}000{,}000/1{,}200=300{,}000$ times the index. The insured level is \$342 million, so $K=0.95\times1{,}200=1{,}140$.

$$d_1=\frac{\ln(1{,}200/1{,}140)+(0.06-0.03+0.3^2/2)\times0.5}{0.3\sqrt{0.5}}=0.4186,\qquad d_2=0.2064$$

**(a) Puts.** $N(-d_1)=0.3378$, $N(-d_2)=0.4182$:

$$p=1{,}140e^{-0.03}\times0.4182-1{,}200e^{-0.015}\times0.3378=63.40$$

$$\text{Cost}=300{,}000\times63.40=\mathbf{\$19.02\text{ million}}$$

(That is 3,000 contracts on 100 times the index.)

**(b) Calls.** Put–call parity with a yield is

$$S_0e^{-qT}+p=c+Ke^{-rT}$$

So "stocks plus puts" can be replaced by "calls plus riskless assets." The manager **sells the stock portfolio, buys 300,000 index calls with $K=1{,}140$, and invests the remaining money at the risk-free rate.**

| | \$ million |
|---|---:|
| Calls: $c=139.23$ each, $\times300{,}000$ | 41.77 |
| Riskless investment: $300{,}000\times1{,}140\,e^{-0.03}$ | 331.89 |
| **Total outlay** | **373.66** |

*Same result at maturity:*

| Index at $T$ | Portfolio + puts (excluding dividends) | \$342m cash + calls |
|---:|---:|---:|
| 900 | $270+72=342$ | $342+0=342$ |
| 1,140 | 342 | 342 |
| 1,200 | 360 | $342+18=360$ |
| 1,500 | 450 | $342+108=450$ |

*Same cost:* stocks plus puts cost $360+19.02=379.02$, but the stockholder also receives dividends with present value $360(1-e^{-0.015})=5.36$. Net: $379.02-5.36=373.66$. ✓

**(c) Risk-free securities.** The delta of the required put is

$$e^{-0.015}[N(0.4186)-1]=-0.3327$$

Sell **33.27% of the portfolio, \$119.8 million**, and invest it in risk-free securities. Adjust as delta changes.

**(d) Nine-month futures.** With $T=0.5$, $T^*=0.75$, the proportion is

$$e^{q(T^*-T)}e^{-rT^*}[1-N(d_1)]=e^{0.0075}e^{-0.045}\times0.3378=0.3253$$

**Short futures on 32.53% of the portfolio, i.e. $0.3253\times360=\$117.1$ million at the spot index level.** With contracts on 250 times the index:

$$0.3253\times\frac{300{,}000}{250}=390.4\approx\mathbf{390\text{ contracts short}}$$

---

### Question 19.13
**Problem:** Repeat Question 19.12 for a portfolio with beta 1.5 and a dividend yield of 4%.

**Solution:**

**Step 1: the strike (CAPM, per six months).**

| Step | Value |
|---|---:|
| Portfolio capital loss at the insured level | −5.0% |
| Plus portfolio dividends ($4\%/2$) | +2.0% |
| **Total portfolio return** | **−3.0%** |
| Less risk-free return ($6\%/2$) | −3.0% |
| Excess portfolio return | −6.0% |
| Excess index return ($\div1.5$) | −4.0% |
| Total index return ($+3\%$) | −1.0% |
| Less index dividends ($3\%/2$) | −1.5% |
| **Index capital change** | **−2.5%** |

$$K=1{,}200\times0.975=\mathbf{1{,}170}$$

**Step 2: the number.** $1.5\times300{,}000=450{,}000$ options on one unit (4,500 contracts).

**(a) Cost.**

$$d_1=\frac{\ln(1{,}200/1{,}170)+0.0375}{0.21213}=0.2961,\qquad d_2=0.0840,\qquad p=76.28$$

$$450{,}000\times76.28=\mathbf{\$34.33\text{ million}}$$

*The floor works* (\$ million):

| Index | Portfolio | Put payoff | Total |
|---:|---:|---:|---:|
| 1,000 | 265.5 | 76.5 | **342.0** |
| 1,100 | 310.5 | 31.5 | **342.0** |
| 1,170 | 342.0 | 0 | **342.0** |
| 1,200 | 355.5 | 0 | 355.5 |
| 1,300 | 400.5 | 0 | 400.5 |

**(b) Calls.** Parity for each of the 450,000 options gives $p=c-S_0e^{-qT}+Ke^{-rT}$. The puts can therefore be replaced by buying 450,000 calls with $K=1{,}170$ ($c=122.99$, cost \$55.35 million), shorting $450{,}000e^{-qT}$ units of the index (\$531.96 million) and investing $450{,}000\times1{,}170e^{-0.03}=\$510.94$ million at the risk-free rate.

$$55.35-531.96+510.94=\$34.33\text{ million}$$

The short index position exactly cancels the portfolio's market risk ($1.5\times\$360\text{m}=\$540$ million of index exposure, with the dividend adjustment), leaving calls plus riskless assets. As in 19.12, it is equivalent to **selling the portfolio, buying calls and holding riskless securities**. The equivalence for this portfolio relies on CAPM holding exactly, that is, on negligible idiosyncratic risk.

**(c) Risk-free securities.** The delta of one put is $e^{-0.015}[N(0.2961)-1]=-0.3779$. The puts have the same exposure as a short index position of

$$450{,}000\times0.3779\times1{,}200=\$204.0\text{ million}$$

Each \$1 of the portfolio carries \$1.50 of index exposure, so sell $204.0/1.5=\mathbf{\$136.0\text{ million, or }37.79\%}$ of the portfolio, and put the money in risk-free securities.

**(d) Nine-month futures.**

$$e^{0.0075}e^{-0.045}[1-N(0.2961)]\times\frac{450{,}000}{250}=0.36945\times1{,}800=\mathbf{665\text{ contracts short}}$$

> **Do not scale twice.** Beta enters the futures calculation through the 450,000. In part (c) it cancels, because selling the portfolio itself removes beta-weighted exposure.
>
> *Alternative for (c):* treat the insurance as a put directly on the portfolio with $\sigma=1.5\times30\%=45\%$, $q=4\%$, $K=342$. Its delta is $-0.3553$, so the answer would be 35.5%. The gap arises because linear CAPM over six months and a lognormal portfolio with 45% volatility are slightly different models.

---

### Question 19.14
**Problem:** Show by substitution that $\Theta+rS\Delta+\frac12\sigma^2S^2\Gamma=r\Pi$ holds for (a) a European call, (b) a European put, (c) any portfolio of European puts and calls on a non-dividend-paying stock.

**Solution:**

**(a) Call.**

$$\begin{aligned}\Theta+rS\Delta+\tfrac12\sigma^2S^2\Gamma&=-\frac{SN'(d_1)\sigma}{2\sqrt T}-rKe^{-rT}N(d_2)+rSN(d_1)+\frac12\sigma^2S^2\frac{N'(d_1)}{S\sigma\sqrt T}\\&=-\frac{SN'(d_1)\sigma}{2\sqrt T}+\frac{SN'(d_1)\sigma}{2\sqrt T}+r\left[SN(d_1)-Ke^{-rT}N(d_2)\right]\\&=rc\qquad\blacksquare\end{aligned}$$

**(b) Put.** The first theta term again cancels the gamma term:

$$rKe^{-rT}N(-d_2)+rS[N(d_1)-1]=r\left[Ke^{-rT}N(-d_2)-SN(-d_1)\right]=rp\qquad\blacksquare$$

**(c) Portfolio.** Let $\Pi=\sum_iw_if_i$. Differentiation is linear, so $\Theta_\Pi=\sum w_i\Theta_i$, and likewise for delta and gamma. Each option satisfies the equation, so

$$\Theta_\Pi+rS\Delta_\Pi+\tfrac12\sigma^2S^2\Gamma_\Pi=\sum_iw_i\left(\Theta_i+rS\Delta_i+\tfrac12\sigma^2S^2\Gamma_i\right)=\sum_iw_i\,rf_i=r\Pi\qquad\blacksquare$$

This requires the same $\sigma$ for every option, as BSM assumes.

---

### Question 19.15
**Problem:** What corresponds to equation (19.4) for (a) derivatives on a currency and (b) derivatives on a futures price?

**Solution:** For an asset with yield $q$, the differential equation (Chapter 17) is $\dfrac{\partial\Pi}{\partial t}+(r-q)S\dfrac{\partial\Pi}{\partial S}+\frac12\sigma^2S^2\dfrac{\partial^2\Pi}{\partial S^2}=r\Pi$.

**(a) Currency**, $q=r_f$:

$$\boxed{\Theta+(r-r_f)S\Delta+\tfrac12\sigma^2S^2\Gamma=r\Pi}$$

**(b) Futures**, $q=r$. The delta term disappears because a futures price has zero risk-neutral drift:

$$\boxed{\Theta+\tfrac12\sigma^2F^2\Gamma=r\Pi}$$

Here delta and gamma are with respect to $F$.

*Checks:* the option in 19.10 gives 0.0029925 on both sides of (a). The option in 19.6 gives 0.0519127 on both sides of (b). ✓

---

### Question 19.16
**Problem:** \$70 billion of equity is covered by portfolio insurance designed to protect against a fall of more than 5% within one year. Estimate the value of stock or futures that administrators will try to sell if the market falls 23% in one day.

**Solution:** The question asks for estimates, so state the assumptions: $r=6\%$, $q=3\%$, $\sigma=25\%$, $T=1$. The portfolio is $S_0=70$ and the strike is $K=0.95\times70=66.5$ (\$ billion).

**Before the fall:**

$$d_1=\frac{\ln(70/66.5)+(0.03+0.03125)}{0.25}=0.4502,\qquad\Delta=e^{-0.03}[N(0.4502)-1]=-0.3166$$

So 31.66% of the original portfolio should already have been sold.

**After the fall:** $S=0.77\times70=53.9$, with one trading day gone.

$$d_1=-0.5974,\qquad\Delta=-0.7036$$

Now 70.36% should have been sold. The insurers must sell a further $70.36-31.66=\mathbf{38.69\%}$ of the *original* portfolio.

**Value of the sales:** at post-fall prices

$$0.3869\times53.9\approx\mathbf{\$20.9\text{ billion}}$$

(The same shares were worth \$27.1 billion before the fall.)

**Sensitivity to the assumptions**

| $r$ | $q$ | $\sigma$ | Extra fraction sold | Value at post-fall prices |
|---:|---:|---:|---:|---:|
| 6% | 3% | 20% | 46.9% | \$25.3 billion |
| **6%** | **3%** | **25%** | **38.7%** | **\$20.9 billion** |
| 6% | 3% | 30% | 32.8% | \$17.7 billion |
| 3% | 2% | 25% | 38.7% | \$20.9 billion |

Under any reasonable assumptions, insurers would try to sell roughly \$18–25 billion in one day. That is the arithmetic behind Business Snapshot 19.2: the orders arrive all at once, in the same direction, when buyers are scarcest.

---

### Question 19.17
**Problem:** Does a forward contract on a stock index have the same delta as the corresponding futures contract?

**Solution:** **No.**

- Forward: value $f=S_0e^{-qT}-Ke^{-rT}$, so $\Delta=e^{-qT}$.
- Futures: price $F_0=S_0e^{(r-q)T}$, and the gain is settled daily, so $\Delta=e^{(r-q)T}$.

The futures delta is larger by the factor $e^{rT}$ (when $r>0$). A given index move changes both prices equally, but the futures gain is received now while the forward gain is received at maturity and must be discounted.

*Example:* $r=6\%$, $q=3\%$, $T=0.5$: forward 0.985, futures 1.015.

---

### Question 19.18
**Problem:** A bank's options on the dollar/CAD rate have delta 30,000 and gamma −80,000. The rate (dollars per CAD) is 0.90. Interpret these numbers. What position makes it delta neutral? The rate moves to 0.93. Estimate the new delta and the extra trade. Has the bank gained or lost, if it was delta neutral originally?

**Solution:**

**Interpretation.** Delta: if the CAD strengthens by \$0.01, the options gain about $30{,}000\times0.01=\$300$. Gamma: the same move *reduces* delta by $80{,}000\times0.01=800$.

**Initial hedge.** **Short 30,000 CAD.**

**After the move to 0.93:**

$$\text{Option delta}\approx30{,}000-80{,}000\times0.03=\mathbf{27{,}600}$$

The hedge is still short 30,000, so net delta is $-2{,}400$. **Buy 2,400 CAD**, reducing the short position to 27,600.

**Gain or loss.** The position was delta neutral with negative gamma, so a large move loses money:

$$\Delta\Pi\approx\tfrac12\Gamma\,\Delta S^2=\tfrac12\times(-80{,}000)\times0.03^2=\mathbf{-\$36}$$

*Check:* the options gain about $30{,}000\times0.03-36=\$864$ and the short CAD loses $30{,}000\times0.03=\$900$. Net: $-\$36$. (Time decay over the short period, which usually helps a negative-gamma position, is ignored.)

---

### Question 19.19
**Problem:** Use put–call parity to relate the (a) deltas, (b) gammas, (c) vegas and (d) thetas of European calls and puts on a non-dividend-paying stock.

**Solution:** Parity at time $t$:

$$c+Ke^{-r(T-t)}=p+S$$

| Differentiate | Result |
|---|---|
| **(a)** with respect to $S$ | $\Delta_c=\Delta_p+1$ |
| **(b)** with respect to $S$ twice | $\Gamma_c=\Gamma_p$ |
| **(c)** with respect to $\sigma$ | $\mathcal V_c=\mathcal V_p$ |
| **(d)** with respect to $t$ | $\Theta_c+rKe^{-r(T-t)}=\Theta_p$ |

The result does not depend on BSM: parity is a no-arbitrage relationship, so any consistent model must satisfy it.

*Check on the base option:* $0.5216=-0.4784+1$ and $-4.3053+2.4524=-1.8529$. ✓

---

### Question 19.20
**Problem:** An institution holds these OTC sterling options:

| Type | Position | Delta | Gamma | Vega |
|---|---:|---:|---:|---:|
| Call | −1,000 | 0.50 | 2.2 | 1.8 |
| Call | −500 | 0.80 | 0.6 | 0.2 |
| Put | −2,000 | −0.40 | 1.3 | 0.7 |
| Call | −500 | 0.70 | 1.8 | 1.4 |

A traded option has delta 0.6, gamma 1.5 and vega 0.8. What positions in it and in sterling give (a) gamma and delta neutrality, (b) vega and delta neutrality?

**Solution:** Portfolio totals:

$$\begin{aligned}\Delta&=-500-400+800-350=\mathbf{-450}\\\Gamma&=-2{,}200-300-2{,}600-900=\mathbf{-6{,}000}\\\mathcal V&=-1{,}800-100-1{,}400-700=\mathbf{-4{,}000}\end{aligned}$$

**(a) Gamma, then delta.** Buy $6{,}000/1.5=\mathbf{4{,}000}$ traded options. New delta: $4{,}000\times0.6-450=1{,}950$. **Short £1,950.** (Vega becomes $-4{,}000+3{,}200=-800$: not neutral.)

**(b) Vega, then delta.** Buy $4{,}000/0.8=\mathbf{5{,}000}$ traded options. New delta: $5{,}000\times0.6-450=2{,}550$. **Short £2,550.** (Gamma becomes $-6{,}000+7{,}500=+1{,}500$: not neutral.)

---

### Question 19.21
**Problem:** In Question 19.20, a second traded option has delta 0.1, gamma 0.5 and vega 0.6. Make the portfolio delta, gamma and vega neutral.

**Solution:** With $w_1,w_2$ the positions in the two traded options:

$$\begin{aligned}1.5w_1+0.5w_2&=6{,}000\quad(\text{gamma})\\0.8w_1+0.6w_2&=4{,}000\quad(\text{vega})\end{aligned}$$

The determinant is $1.5\times0.6-0.5\times0.8=0.5$. By Cramer's rule:

$$w_1=\frac{6{,}000\times0.6-0.5\times4{,}000}{0.5}=\mathbf{3{,}200},\qquad w_2=\frac{1.5\times4{,}000-0.8\times6{,}000}{0.5}=\mathbf{2{,}400}$$

Delta: $3{,}200\times0.6+2{,}400\times0.1-450=1{,}710$.

**Buy 3,200 of the first option, buy 2,400 of the second, and short £1,710.**

*Check:* gamma $4{,}800+1{,}200-6{,}000=0$; vega $2{,}560+1{,}440-4{,}000=0$. ✓

---

### Question 19.22
**Problem:** A six-month deposit pays the greater of zero and 40% of the return on a market index. An investor puts in \$100,000. Describe the payoff as an option. With $r=8\%$, $q=3\%$, $\sigma=25\%$, is it a good deal?

**Solution:**

**Payoff.** Let $S_0$ be the initial index. Taking the index return to be the price change (excluding dividends), the investor receives

$$100{,}000+100{,}000\max\left(0,\;0.4\,\frac{S_T-S_0}{S_0}\right)=100{,}000+\frac{40{,}000}{S_0}\max(S_T-S_0,0)$$

This is a **riskless \$100,000 at maturity plus $40{,}000/S_0$ at-the-money European calls** on the index.

**Value of the calls.** Per \$1 of index ($S_0=K=1$, $T=0.5$): $d_1=0.2298$, $d_2=0.0530$,

$$c=e^{-0.015}N(0.2298)-e^{-0.04}N(0.0530)=0.08137$$

| Component | Present value |
|---|---:|
| Riskless repayment: $100{,}000e^{-0.04}$ | \$96,078.94 |
| Calls: $40{,}000\times0.08137$ | \$3,254.82 |
| **Total** | **\$99,333.76** |

**Verdict: not a good deal.** The investor pays \$100,000 for something worth \$99,334, a shortfall of about \$666, or 0.67%. Put differently, the investor gives up $\$3{,}921$ of interest (in present value) for calls worth \$3,255.

**The break-even participation rate** is $(1-e^{-0.04})/0.08137=\mathbf{48.2\%}$, not 40%. The gap covers the bank's costs and profit. An investor who cannot easily buy options may still value the convenience.

---

### Question 19.23
**Problem:** For the European call futures option $c=e^{-rT}[F_0N(d_1)-KN(d_2)]$ with $d_1=\dfrac{\ln(F_0/K)+\sigma^2T/2}{\sigma\sqrt T}$ and $d_2=d_1-\sigma\sqrt T$: (a) prove $F_0N'(d_1)=KN'(d_2)$; (b) prove delta with respect to $F_0$ is $e^{-rT}N(d_1)$; (c) prove vega is $F_0\sqrt T\,N'(d_1)e^{-rT}$; (d) prove the rho formula of Section 19.12. Why does the substitution $q=r$, $S_0=F_0$ not work for rho?

*(Part (a) concerns the **densities** $N'$; the primes are lost in the extracted text.)*

**Solution:**

**(a)**

$$N'(d_2)=\frac1{\sqrt{2\pi}}e^{-(d_1-\sigma\sqrt T)^2/2}=N'(d_1)\,e^{d_1\sigma\sqrt T-\sigma^2T/2}$$

From the definition of $d_1$, $d_1\sigma\sqrt T-\frac12\sigma^2T=\ln(F_0/K)$. Hence $N'(d_2)=N'(d_1)F_0/K$, that is

$$F_0N'(d_1)=KN'(d_2)\qquad\blacksquare$$

**(b)** Since $\partial d_1/\partial F_0=\partial d_2/\partial F_0$:

$$\frac{\partial c}{\partial F_0}=e^{-rT}N(d_1)+e^{-rT}\underbrace{\left[F_0N'(d_1)-KN'(d_2)\right]}_{=\,0\text{ by (a)}}\frac{\partial d_1}{\partial F_0}=e^{-rT}N(d_1)\qquad\blacksquare$$

**(c)** Use (a) to replace $KN'(d_2)$:

$$\frac{\partial c}{\partial\sigma}=e^{-rT}\left[F_0N'(d_1)\frac{\partial d_1}{\partial\sigma}-KN'(d_2)\frac{\partial d_2}{\partial\sigma}\right]=e^{-rT}F_0N'(d_1)\frac{\partial(d_1-d_2)}{\partial\sigma}=F_0\sqrt T\,N'(d_1)e^{-rT}\qquad\blacksquare$$

**(d)** Neither $d_1$ nor $d_2$ contains $r$. The rate appears only in the discount factor:

$$\rho=\frac{\partial c}{\partial r}=-Te^{-rT}\left[F_0N(d_1)-KN(d_2)\right]=-cT\qquad\blacksquare$$

**Why rho is different.** Delta, gamma, theta and vega are derivatives in which $r$ and $q$ are held fixed, so one can differentiate first and set $q=r$ afterwards. Rho is a derivative with respect to $r$ itself. For a stock option, $q$ stays fixed when $r$ changes. For a futures option, $q=r$, so **$q$ moves with $r$** and both effects must be added:

$$\rho_{\text{futures}}=\underbrace{KTe^{-rT}N(d_2)}_{\partial c/\partial r}+\underbrace{\left[-Te^{-rT}F_0N(d_1)\right]}_{\partial c/\partial q}=-cT$$

*Check with the option in 19.6:* $2.3174-2.6058=-0.2884$ and $-0.4326\times\frac8{12}=-0.2884$. ✓

---

### Question 19.24
**Problem:** Check that equation (19.4) is satisfied for the option of Section 19.1. (DerivaGem reports theta per calendar day; (19.4) uses theta per year.)

**Solution:** For the base option, $c=2.40053$, $\Delta=0.52160$, $\Gamma=0.065545$ and theta per calendar day is $-0.011795$. Per year:

$$\Theta=-0.011795\times365=-4.3053$$

| Term | Value |
|---|---:|
| $\Theta$ | −4.3053 |
| $rS\Delta=0.05\times49\times0.52160$ | +1.2779 |
| $\frac12\sigma^2S^2\Gamma=\frac12\times0.04\times2{,}401\times0.065545$ | +3.1474 |
| **Left side** | **0.1200** |
| **Right side:** $rc=0.05\times2.40053$ | **0.1200** |

At full precision both sides equal 0.120026. ✓ Forgetting to convert theta is the usual mistake: with $-0.0118$ the left side would be 4.41.

---

### Answer Key at a Glance

| Q | Answer | Q | Answer |
|---|---|---|---|
| 19.1 | Buy 700 shares | 19.13 | $K=1{,}170$; \$34.33m; sell 37.79% (\$136.0m); short 665 |
| 19.2 | 0.6448 | 19.14 | Proof |
| 19.3 | Equal and opposite deltas | 19.15 | $(r-r_f)S\Delta$ term; no delta term |
| 19.4 | About 40 trades (20 + 20) | 19.16 | About \$20.9 billion |
| 19.5 | (b) oscillating | 19.17 | No: $e^{-qT}$ vs. $e^{(r-q)T}$ |
| 19.6 | −488.6 | 19.18 | Short 30,000; new delta 27,600; buy 2,400; lost \$36 |
| 19.7 | Long 488.6; 534.6; 474.2 oz | 19.19 | $\Delta_c=\Delta_p+1$; equal; equal; $\Theta_c+rKe^{-rT}=\Theta_p$ |
| 19.8 | (b) wild movements | 19.20 | (a) +4,000, −£1,950; (b) +5,000, −£2,550 |
| 19.9 | (a) constant rate | 19.21 | +3,200, +2,400, −£1,710 |
| 19.10 | −524.9; −4,206; −235.5; +39.9; −223.1 | 19.22 | Worth \$99,334; not a good deal |
| 19.11 | Same maturity | 19.23 | Proofs; $\rho=-cT$ |
| 19.12 | \$19.02m; sell 33.27% (\$119.8m); short 390 | 19.24 | $0.1200=0.1200$ |

---

## 19. Formula Sheet & Mastery Checklist

### 19.1 Formula Sheet

**Set-up:** $d_1=\dfrac{\ln(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt T}$, $\;d_2=d_1-\sigma\sqrt T$, $\;N'(x)=\dfrac{e^{-x^2/2}}{\sqrt{2\pi}}$

**Key identity:** $S_0e^{-qT}N'(d_1)=Ke^{-rT}N'(d_2)$

| Greek | Call | Put |
|---|---|---|
| $\Delta$ | $e^{-qT}N(d_1)$ | $e^{-qT}[N(d_1)-1]$ |
| $\Gamma$ | $\dfrac{N'(d_1)e^{-qT}}{S_0\sigma\sqrt T}$ | same |
| $\Theta$ | $-\dfrac{S_0N'(d_1)\sigma e^{-qT}}{2\sqrt T}+qS_0N(d_1)e^{-qT}-rKe^{-rT}N(d_2)$ | $-\dfrac{S_0N'(d_1)\sigma e^{-qT}}{2\sqrt T}-qS_0N(-d_1)e^{-qT}+rKe^{-rT}N(-d_2)$ |
| $\mathcal V$ | $S_0\sqrt T\,N'(d_1)e^{-qT}$ | same |
| $\rho$ | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |

| Result | Formula |
|---|---|
| Delta–theta–gamma | $\Theta+(r-q)S\Delta+\frac12\sigma^2S^2\Gamma=r\Pi$ |
| Delta-neutral P&L (19.3) | $\Delta\Pi=\Theta\,\Delta t+\frac12\Gamma\,\Delta S^2$ |
| Hedged P&L identity | $\frac12S^2\Gamma(\sigma_{\text{realized}}^2-\sigma_{\text{implied}}^2)\Delta t$ |
| Break-even move | $\sigma S\sqrt{\Delta t}$ |
| Hedging error | $\approx\sqrt{\pi/4}\;\sigma\mathcal V/\sqrt n$ |
| Gamma-neutral position | $w_T=-\Gamma/\Gamma_T$ |
| Vega/gamma ratio | $\mathcal V=\Gamma S^2\sigma T$ |
| Forward and futures delta | $e^{-qT}$ and $e^{(r-q)T}$ |
| Futures hedge (19.6) | $H_F=e^{-(r-q)T}H_A$ |
| Insurance: fraction sold | $e^{-qT}[1-N(d_1)]$ |
| Insurance: futures shorted | $e^{q(T^*-T)}e^{-rT^*}[1-N(d_1)]A_1/A_2$ |
| Leland volatility (seller) | $\hat\sigma^2=\sigma^2\left(1+\sqrt{\frac2\pi}\frac k{\sigma\sqrt{\Delta t}}\right)$ |
| Vanna, volga | $-e^{-qT}N'(d_1)d_2/\sigma$, $\;\mathcal Vd_1d_2/\sigma$ |

### 19.2 Common Mistakes

| Trap | Correct statement |
|---|---|
| "Stop-loss costs only the intrinsic value." | It omits the time value; the average cost is the option price and the variance is high. |
| "Hedge a long put by shorting stock." | A long put has negative delta: hedge by **buying** stock. |
| "Fix delta, then gamma." | Fix gamma and vega with options first; use the underlying last. |
| "One option can fix gamma and vega." | Two are needed, with different maturities. |
| "Theta is always negative." | Deep in-the-money European puts, and calls on high-yield assets, can have positive theta. |
| "Futures and forwards have the same delta." | They differ by the factor $e^{rT}$ because of daily settlement. |
| "Futures option rho comes from setting $q=r$." | It is $-cT$ or $-pT$. |
| "Use theta per day in (19.4)." | Convert to per year. |
| "Realized volatility above implied guarantees a profit." | What counts is realized variance *weighted by dollar gamma*. |
| "Hedge more often and all risk disappears." | True for diffusion, false for jumps; costs also rise. |
| "A synthetic put is as good as a real one." | It fails in gaps and in crowded markets. |

### 19.3 Mastery Checklist

Before moving to **Chapter 20 (Volatility Smiles and Volatility Surfaces)**, make sure you can do each of these without notes:

1. **Naked, covered, stop-loss:** Explain what is wrong with each and what Table 19.1 measures.
2. **Delta hedging:** Rebuild any row of Tables 19.2 and 19.3 and explain why the cost is close to \$240,000 either way.
3. **Derivations:** Prove the key identity, then derive all five Greeks from it.
4. **Theta and gamma:** Prove (19.3) and (19.4), state the break-even move, and explain why theta is the rent on gamma.
5. **Neutrality:** Solve a two-option gamma–vega system and finish with the delta trade.
6. **Extensions:** Write Table 19.6 from memory and adapt it to indices, currencies and futures.
7. **Portfolio insurance:** Compute the fraction to sell and the number of futures, for beta equal to 1 and different from 1.
8. **1987:** Explain in Greek terms why widespread portfolio insurance destabilizes markets.
9. **Taylor series:** Rank each term by its order in $\Delta t$ and say which hedge removes it.
10. **Advanced:** Prove the hedged P&L identity; link vanna to skew and volga to curvature; derive Leland's volatility; state the deep hedging problem; explain why jumps defeat delta hedging.

**Five-question self-test**

| Question | Answer |
|---|---|
| A delta-neutral book has $\Gamma=-2{,}000$ and $S$ jumps by 3. P&L? | $-\frac12\times2{,}000\times9=-9{,}000$ |
| $S=200$, $\sigma=32\%$. Daily break-even move? | $200\times0.32/\sqrt{252}\approx4.03$ |
| To cut hedging error to one third, trade how much more often? | Nine times |
| A call and a put have the same $K$ and $T$. Which has the higher vega? | Neither: they are equal |
| $\Pi$ is delta neutral with $\Theta>0$ large. Sign of gamma? | Negative (when $r\Pi$ is small) |
