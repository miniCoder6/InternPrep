# Chapter 12: Trading Strategies Involving Options — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 12 (pp. 268–287)

> **Chapter Thesis:** Options are payoff building blocks. Combined with a bond, with the underlying, or with each other, they reshape the distribution of outcomes, and with enough strikes they can reproduce *any* function of $S_T$. No combination is a free lunch: each strategy is a priced exchange of one set of states for another, and it makes money on average only if your view of direction, volatility or tail risk differs from the market's **and is right**.

---

## Table of Contents

1. [Big-Picture Foundations, Notation & Strategy Map](#1-big-picture-foundations-notation--strategy-map)
2. [Section 12.1 — Principal-Protected Notes](#2-section-121--principal-protected-notes)
3. [Section 12.2 — Trading an Option and the Underlying Asset](#3-section-122--trading-an-option-and-the-underlying-asset)
4. [Section 12.3 — Spreads I: Bull, Bear & Box](#4-section-123--spreads-i-bull-bear--box)
5. [Section 12.3 — Spreads II: Butterflies, Iron Butterflies & Iron Condors](#5-section-123--spreads-ii-butterflies-iron-butterflies--iron-condors)
6. [Section 12.3 — Spreads III: Calendar & Diagonal](#6-section-123--spreads-iii-calendar--diagonal)
7. [Section 12.4 — Combinations: Straddles, Strips, Straps & Strangles](#7-section-124--combinations-straddles-strips-straps--strangles)
8. [Section 12.5 — Other Payoffs: Spanning with Butterflies](#8-section-125--other-payoffs-spanning-with-butterflies)
9. [Master Strategy Reference Table](#9-master-strategy-reference-table)
10. [Advanced Quantitative Extensions & Practitioner Theory](#10-advanced-quantitative-extensions--practitioner-theory)
11. [Complete Worked Solutions to All Practice Questions (12.1–12.21)](#11-complete-worked-solutions-to-all-practice-questions-1211221)
12. [Mastery Checklist & Self-Test Synthesis](#12-mastery-checklist--self-test-synthesis)

---

## 1. Big-Picture Foundations, Notation & Strategy Map

### 1.1 What the Chapter Does
Chapter 10 studied single options. Chapter 12 studies portfolios made of:

- **(a)** an option + a zero-coupon bond → principal-protected notes (§12.1);
- **(b)** an option + the underlying → covered calls, protective puts and their reverses (§12.2);
- **(c)** two or more options on the same asset → spreads (all calls or all puts, §12.3) and combinations (calls *and* puts, §12.4).

### 1.2 Conventions
| Symbol | Meaning |
|---|---|
| $S_0,\ S_T$ | Stock price today / at option expiration |
| $K_1<K_2<K_3$ | Strikes, always in increasing order |
| $c(K),\ p(K)$ | European call / put prices ($C,P$ for American) |
| $r,\ q,\ \sigma,\ T$ | Continuously compounded rate, dividend yield, volatility, maturity |
| $D$ | Present value of dividends paid during the option's life |
| $(x)^+$ | $\max(x,0)$ |

> **Profit convention (Hull, p. 270):** profit = final payoff − initial cost, **with no discounting**. A "profit" of zero is therefore a small economic loss when $r>0$, because the premium could have earned interest.

**Payoff vs. profit.** Payoff is the terminal cash flow. Profit shifts the payoff graph vertically by the initial cost (down for a debit, up for a credit). Strategies with different premiums can therefore have different payoffs but identical profit in the European, zero-rate case.

> **Reading the diagrams:** solid `*` lines show the *whole portfolio*. Each is plotted from the exact payoff function over a window of prices, so the top and bottom axis labels are the extremes **within that window**, not necessarily the strategy's overall maximum gain or loss.

### 1.3 The Slope Method (Read Any Strategy in Seconds)
Moving from left to right, a long call adds $+1$ to the slope above its strike. A long put contributes slope $-1$ below its strike and $0$ above, so its slope also *rises* by $1$ at the strike.

$$\text{Change in slope at } K = (\text{net number of options, calls + puts, held at } K)$$

- **Long options bend the graph upward (convex kink); short options bend it downward (concave kink).**
- The right-hand slope is (net calls + shares). If it is negative, the potential loss is **unlimited**.
- A butterfly is $+1,-2,+1$: the slopes run $0,+1,-1,0$, which gives a tent.

### 1.4 Reference Market Used Where Hull Gives No Numbers
Hull's own examples are used wherever they exist. Other illustrations use one internally consistent Black–Scholes–Merton (BSM) market: $S_0=60$, $r=5\%$, $q=0$, $\sigma=25\%$, $T=0.5$.

| Strike | Call | Put |
|---:|---:|---:|
| 50 | 11.80 | 0.57 |
| 55 | 7.96 | 1.60 |
| 60 | 4.96 | 3.47 |
| 65 | 2.86 | 6.25 |
| 70 | 1.53 | 9.80 |

### 1.5 Strategy Map: Which View Fits Which Trade?

```mermaid
flowchart TD
    A["What is your view?"] --> B["Direction"]
    A --> C["Size of move"]
    A --> D["Timing or term structure"]
    A --> E["No view: financing or arbitrage"]
    B --> B1["Up: bull spread, protective put, PPN with call"]
    B --> B2["Down: bear spread, PPN with put"]
    C --> C1["Large move: straddle, strangle, strip, strap, reverse butterfly"]
    C --> C2["Small move: butterfly, iron condor, short straddle, short strangle"]
    D --> D1["Near strike at T1: calendar spread"]
    D --> D2["Away from strike at T1: reverse calendar spread"]
    E --> E1["Box spread, European options only"]
```

**Hull's risk ladder.** For a directional view: PPN (least risk) → bull/bear spread → outright option (most). For a "big move, unknown direction" view: reverse butterfly (small gain/small loss) → straddle or strangle (larger gains and losses).

---

## 2. Section 12.1 — Principal-Protected Notes

### 2.1 Structure
A **principal-protected note (PPN)** lets a conservative investor take a view on a risky asset without risking the principal (subject to the issuer surviving).

$$\boxed{\text{PPN} = \underbrace{\text{zero-coupon bond with face } N}_{\text{returns the principal}} + \underbrace{\text{at-the-money call on } N \text{ of the asset}}_{\text{provides the upside}}}$$

With the portfolio worth $S_0=N$ today and strike $K=N$, the payoff is $N+(S_T-N)^+=\max(N,S_T)$.

```mermaid
flowchart LR
    I["Investor pays 1000"] --> B["Bank"]
    B --> Z["Zero-coupon bond: cost 835.27"]
    B --> O["At-the-money call: cost must be below 164.73"]
    Z --> P["At year 3: returns 1000"]
    O --> Q["At year 3: pays max of S minus 1000 and 0"]
```

```text
Payoff of the Example 12.1 note at year 3

 1500.00 |                                                        *****
         |                                                ********
         |                                        ********
         |                               *********
         |*******************************
         |
         |
         |
         |
         |
         |
         |
       0 |-------------------------------------------------------------
          ^                          ^                                ^
          600                      1000                             1500   (stock price)
```

### 2.2 Hull Example 12.1, Step by Step
**Data:** 3-year rate $6\%$ (continuous), portfolio worth $\$1{,}000$, dividend yield $1.5\%$.

1. **Bond cost:** $1{,}000e^{-0.06\times3}=\$835.27$.
2. **Option budget:** $1{,}000-835.27=\$164.73$.
3. **Feasibility:** a 3-year ATM European call must cost less than $\$164.73$. Hull says this requires volatility below about $15\%$. The exact BSM break-even is **$14.94\%$** (at exactly $15\%$ the call costs $\$165.07$, a hair too much).

| Portfolio value at year 3 | Bond | Call | Investor receives |
|---|---:|---:|---:|
| $S_T\le1{,}000$ | 1,000 | 0 | 1,000 |
| $S_T>1{,}000$ | 1,000 | $S_T-1{,}000$ | $S_T$ |

- **Max payoff:** unlimited. **Min payoff:** $\$1{,}000$. **Nominal loss:** zero.
- **Economic worst case:** forgone interest. The $\$1{,}000$ would have become $1{,}000e^{0.18}=\$1{,}197.22$ in a risk-free deposit.
- $S_T$ excludes dividends: the investor receives price appreciation, not total return.

**Bearish version:** zero-coupon bond **plus a put**, paying $\$1{,}000+(1{,}000-S_T)^+$.

### 2.3 When Is a PPN Feasible? The Exact Condition
The issuer's gross margin before costs is $\Pi_{\text{bank}}=N(1-e^{-rT})-c$. Put–call parity with a dividend yield and $S_0=K=N$ gives $c=p+Ne^{-qT}-Ne^{-rT}$. Substituting:

$$\boxed{\Pi_{\text{bank}}=N\left(1-e^{-qT}\right)-p}$$

**The note is feasible if and only if the present value of the dividends the investor gives up exceeds the value of an ATM European put.** The investor swaps dividends for downside protection; the bank keeps the difference.

> ⚠️ **Common error — the sign of the dividend effect.** It is sometimes claimed that *high* dividend yields make PPNs impossible. The reverse is true. Hull (p. 270): the **higher** the dividend yield, "the more profitable the product is for the bank." Dividends lower the call price. High dividends are bad for the *investor* (more income forgone) and good for *feasibility*. The infeasible case is a **zero** dividend yield.

**BSM feasibility table** (per $\$1{,}000$):

| $r$ | $q$ | $\sigma$ | $T$ (yrs) | Call cost | Budget | Bank margin | Feasible? |
|---:|---:|---:|---:|---:|---:|---:|---|
| 6% | 1.5% | 15% | 3 | 165.07 | 164.73 | −0.34 | Borderline |
| 6% | 1.5% | 25% | 3 | 221.15 | 164.73 | −56.42 | No — volatility too high |
| 3% | 1.5% | 15% | 3 | 119.11 | 86.07 | −33.04 | No — rate too low |
| 3% | 1.5% | 15% | 10 | 217.36 | 259.18 | +41.82 | **Yes** — longer life |
| 3% | 1.5% | 15% | 20 | 281.28 | 451.19 | +169.91 | **Yes** |
| 6% | 0% | 15% | 3 | 198.91 | 164.73 | −34.18 | No — no dividends |
| 6% | 3% | 15% | 3 | 135.06 | 164.73 | +29.67 | **Yes** — higher dividends |
| 3% | 0% | 15% | 20 | 499.91 | 451.19 | −48.72 | No — *never* if $q=0$ |

These reproduce Hull's quoted values ($\approx\$221$, $\$119$, $\$217$, $\$281$). With $r=3\%$, $q=1.5\%$, $\sigma=15\%$, the shortest profitable life is about **6.5 years**.

| Driver rises | Effect on feasibility | Reason |
|---|---|---|
| Interest rate $r$ | Easier | Cheaper bond; the budget grows faster than the call price |
| Dividend yield $q$ | **Easier** | Cheaper call |
| Volatility $\sigma$ | Harder | Dearer option |
| Maturity $T$ | Easier when $q>0$ and $T$ is long enough | $N(1-e^{-qT})\to N$ while $p\to0$ (for $r,q>0$) |

**Zero dividends:** $\Pi_{\text{bank}}=-p<0$ for every $T$. This is Q12.15.

### 2.4 Repairing an Infeasible Structure
Take $r=3\%$, $q=1.5\%$, $\sigma=15\%$, $T=3$: budget $\$86.07$ against a call costing $\$119.11$.

| Design change | Calculation | Investor's sacrifice |
|---|---|---|
| **Lower participation** | $86.07/119.11=72.3\%$ of the upside (zero bank margin) | Part of every gain |
| **Raise the strike 15%** | Call at $K=1{,}150$ costs $\$62.99<86.07$ | The first 15% of gains |
| **Cap the upside** | Sell a call at $K\approx1{,}287$: the bull spread costs $\$86.07$ | Gains above about 28.7% |
| **Lengthen the life** | About 6.5 years or more | Liquidity; longer issuer exposure |
| **Average-price (Asian) payoff** | Averaging lowers effective volatility | Final-price exposure |
| **Knock-out barrier** | Option can disappear | Path risk |

The **participation rate** consistent with a bank margin $m$ is $\alpha=\dfrac{N(1-e^{-rT})-m}{c}$. Capping turns the embedded option into a **bull spread** (§4.1).

### 2.5 Is a PPN a Good Deal for the Investor?
**Costs and risks**
1. **Embedded margin:** bond + option always cost the bank less than the issue price.
2. **Issuer credit risk:** "principal-protected" means *promised by the issuer*. Some retail holders of Lehman-issued PPNs lost money in 2008. The holder is an unsecured creditor, so the bond should be valued with the issuer's credit spread $s$: roughly $Ne^{-(r+s)T}$.
3. **Forgone interest and dividends.**
4. **Liquidity:** protection applies **at maturity only**. Before then the note can trade below par: just after issue, a rise in rates or a fall in the asset reduces its value, and resale is usually at the issuer's bid.
5. **Possible tax drag:** some jurisdictions tax accrued interest on such notes before it is received.

**Possible benefits**
- A retail buyer replicating the note faces wider option bid–ask spreads and earns lower deposit rates than the bank. The bank can therefore earn a margin *and* still add value.

> **Decision rule:** price the replication *at your own* rates and spreads. Buy the note only if it is cheaper than your do-it-yourself version after adjusting for the issuer's credit risk.

---

## 3. Section 12.2 — Trading an Option and the Underlying Asset

All four figures follow from put–call parity with dividends (Hull's equation 12.1):

$$p+S_0=c+Ke^{-rT}+D$$

Illustration: reference market with $S_0=K=60$, $c=4.96$, $p=3.47$, no dividends.

### 3.1 Figure 12.1(a) — Covered Call (Long Stock + Short Call)
| $S_T$ | Stock | Short call | Total payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K$ | $S_T$ | $0$ | $S_T$ | $S_T-S_0+c$ |
| $S_T>K$ | $S_T$ | $-(S_T-K)$ | $K$ | $K-S_0+c$ |

```text
Covered call profit (S0 = K = 60, c = 4.96)

    4.96 |                             ********************************
         |                           **
         |                        ***
       0 |----------------------**-------------------------------------
         |                   ***
         |                 **
         |              ***
         |            **
         |         ***
         |       **
         |    ***
         |  **
  -15.04 |**
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

- **Initial cost:** $S_0-c=55.04$ (debit). **Max profit:** $K-S_0+c=4.96$. **Max loss:** $S_0-c=55.04$ (at $S_T=0$). **Breakeven:** $S_T=S_0-c=55.04$.
- **Shape:** short put. The stock "covers" the short call against a price *rise*. It does **not** protect against a fall: only the premium cushions the downside.

### 3.2 Figure 12.1(b) — Reverse Covered Call (Short Stock + Long Call)
| $S_T$ | Short stock | Long call | Total payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K$ | $-S_T$ | $0$ | $-S_T$ | $S_0-c-S_T$ |
| $S_T>K$ | $-S_T$ | $S_T-K$ | $-K$ | $S_0-c-K$ |

```text
Reverse covered call profit

   15.04 |**
         |  **
         |    ***
         |       **
         |         ***
         |            **
         |              ***
         |                 **
         |                   ***
       0 |----------------------**-------------------------------------
         |                        ***
         |                           **
   -4.96 |                             ********************************
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

- **Initial cash flow:** $+(S_0-c)=+55.04$ (short-sale proceeds, normally held as collateral). **Max profit:** $55.04$ (at $S_T=0$). **Max loss:** $K-S_0+c=4.96$. **Breakeven:** $55.04$. **Shape:** long put.

### 3.3 Figure 12.1(c) — Protective Put (Long Stock + Long Put)
| $S_T$ | Stock | Long put | Total payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K$ | $S_T$ | $K-S_T$ | $K$ | $K-S_0-p$ |
| $S_T>K$ | $S_T$ | $0$ | $S_T$ | $S_T-S_0-p$ |

```text
Protective put profit (p = 3.47)

   16.53 |                                                           **
         |                                                         **
         |                                                      ***
         |                                                    **
         |                                                 ***
         |                                               **
         |                                            ***
         |                                          **
         |                                       ***
         |                                     **
       0 |----------------------------------***------------------------
         |                                **
   -3.47 |********************************
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

- **Initial cost:** $S_0+p=63.47$. **Max profit:** unlimited. **Max loss:** $S_0+p-K=3.47$. **Breakeven:** $S_0+p=63.47$. **Shape:** long call.

### 3.4 Figure 12.1(d) — Reverse Protective Put (Short Stock + Short Put)
| $S_T$ | Short stock | Short put | Total payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K$ | $-S_T$ | $-(K-S_T)$ | $-K$ | $S_0+p-K$ |
| $S_T>K$ | $-S_T$ | $0$ | $-S_T$ | $S_0+p-S_T$ |

```text
Reverse protective put profit

    3.47 |********************************
         |                                **
       0 |----------------------------------***------------------------
         |                                     **
         |                                       ***
         |                                          **
         |                                            ***
         |                                               **
         |                                                 ***
         |                                                    **
         |                                                      ***
         |                                                         **
  -16.53 |                                                           **
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

- **Initial cash flow:** $+(S_0+p)=+63.47$. **Max profit:** $3.47$. **Max loss:** unlimited. **Breakeven:** $63.47$. **Shape:** short call.

### 3.5 Put–Call Parity Equivalences
| Position | Rearranged parity | Equivalent to |
|---|---|---|
| Protective put | $S_0+p=c+(Ke^{-rT}+D)$ | Long call + cash |
| Reverse protective put | $-S_0-p=-c-(Ke^{-rT}+D)$ | Short call − cash |
| Covered call | $S_0-c=(Ke^{-rT}+D)-p$ | Short put + cash |
| Reverse covered call | $c-S_0=p-(Ke^{-rT}+D)$ | Long put − cash |

**Numerical check:** $60+3.4746=63.4746$ and $4.9560+60e^{-0.025}=63.4746$ ✓.

**Role of the dividend term.** The stockholder receives dividends and the option holder does not. The cash leg therefore holds $Ke^{-rT}$ to fund the strike **plus** $D$ to reproduce the dividends. For a continuous yield, replace $S_0-D$ with $S_0e^{-qT}$.

> **Practitioner insight.** "Covered calls are safe income" and "selling naked puts is reckless" cannot both be right: at the same strike and expiry they are the *same* position, up to financing. The premium is payment for bearing downside and giving up upside.

---

## 4. Section 12.3 — Spreads I: Bull, Bear & Box

A **spread** uses two or more options **of the same type** (all calls or all puts).

> **Note on Hull's prices.** Example 12.2 (calls: $K=30$ at $\$3$, $K=35$ at $\$1$) and Example 12.3 (puts: $K=35$ at $\$3$, $K=30$ at $\$1$) are **separate** illustrations. If all four prices held at once, the box would cost $2+2=\$4$ and pay $\$5$: an arbitrage at any ordinary short-term rate.

### 4.1 Bull Call Spread — Long $c(K_1)$, Short $c(K_2)$
| $S_T$ | Long call $K_1$ | Short call $K_2$ | Total payoff | Profit (Example 12.2) |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $0$ | $0$ | $-2$ |
| $K_1<S_T<K_2$ | $S_T-K_1$ | $0$ | $S_T-K_1$ | $S_T-32$ |
| $S_T\ge K_2$ | $S_T-K_1$ | $-(S_T-K_2)$ | $K_2-K_1$ | $+3$ |

```text
Bull call spread profit (Example 12.2)

    3.00 |                                    *************************
         |                                   *
         |                                  *
         |                                **
         |                               *
         |                              *
         |                            **
       0 |---------------------------*---------------------------------
         |                         **
         |                        *
         |                       *
         |                     **
   -2.00 |*********************
          ^                   ^                ^                      ^
          24                 30               35                     42   (stock price)
```

- **Net cost:** $c(K_1)-c(K_2)=3-1=\$2$ **debit**, because calls get cheaper as the strike rises.
- **Max profit:** $(K_2-K_1)-\text{debit}=\$3$. **Max loss:** debit $=\$2$. **Breakeven:** $K_1+\text{debit}=\$32$.

**Hull's three types**

| Type | Initial moneyness | Character |
|---|---|---|
| 1 | Both calls OTM | **Most aggressive**: very cheap, small probability of a high payoff |
| 2 | One ITM, one OTM | Intermediate |
| 3 | Both ITM | **Most conservative** |

### 4.2 Bull Put Spread — Long $p(K_1)$, Short $p(K_2)$
Using Example 12.3's put prices ($p(30)=1$, $p(35)=3$):

| $S_T$ | Long put $K_1$ | Short put $K_2$ | Total payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $K_1-S_T$ | $-(K_2-S_T)$ | $-(K_2-K_1)$ | $-3$ |
| $K_1<S_T<K_2$ | $0$ | $-(K_2-S_T)$ | $-(K_2-S_T)$ | $S_T-33$ |
| $S_T\ge K_2$ | $0$ | $0$ | $0$ | $+2$ |

```text
Bull put spread profit

    2.00 |                                    *************************
         |                                   *
         |                                  *
         |                                **
         |                               *
       0 |------------------------------*------------------------------
         |                            **
         |                           *
         |                         **
         |                        *
         |                       *
         |                     **
   -3.00 |*********************
          ^                   ^                ^                      ^
          24                 30               35                     42   (stock price)
```

- **Net credit:** $p(K_2)-p(K_1)=\$2$. **Max profit:** credit $=\$2$. **Max loss:** $(K_2-K_1)-\text{credit}=\$3$. **Breakeven:** $K_2-\text{credit}=\$33$.
- Positive up-front cash, but margin is required and the payoff is zero or negative.

### 4.3 Bear Put Spread — Long $p(K_2)$, Short $p(K_1)$
| $S_T$ | Long put $K_2$ | Short put $K_1$ | Total payoff | Profit (Example 12.3) |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $K_2-S_T$ | $-(K_1-S_T)$ | $K_2-K_1$ | $+3$ |
| $K_1<S_T<K_2$ | $K_2-S_T$ | $0$ | $K_2-S_T$ | $33-S_T$ |
| $S_T\ge K_2$ | $0$ | $0$ | $0$ | $-2$ |

```text
Bear put spread profit (Example 12.3)

    3.00 |*********************
         |                     **
         |                       *
         |                        *
         |                         **
         |                           *
         |                            **
       0 |------------------------------*------------------------------
         |                               *
         |                                **
         |                                  *
         |                                   *
   -2.00 |                                    *************************
          ^                   ^                ^                      ^
          24                 30               35                     42   (stock price)
```

- **Net cost:** $p(K_2)-p(K_1)=\$2$ **debit**. **Max profit:** $\$3$. **Max loss:** $\$2$. **Breakeven:** $K_2-\text{debit}=\$33$.

### 4.4 Bear Call Spread — Short $c(K_1)$, Long $c(K_2)$
Using Example 12.2's call prices ($c(30)=3$, $c(35)=1$):

| $S_T$ | Short call $K_1$ | Long call $K_2$ | Total payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $0$ | $0$ | $+2$ |
| $K_1<S_T<K_2$ | $-(S_T-K_1)$ | $0$ | $-(S_T-K_1)$ | $32-S_T$ |
| $S_T\ge K_2$ | $-(S_T-K_1)$ | $S_T-K_2$ | $-(K_2-K_1)$ | $-3$ |

```text
Bear call spread profit

    2.00 |*********************
         |                     **
         |                       *
         |                        *
         |                         **
       0 |---------------------------*---------------------------------
         |                            **
         |                              *
         |                               *
         |                                **
         |                                  *
         |                                   *
   -3.00 |                                    *************************
          ^                   ^                ^                      ^
          24                 30               35                     42   (stock price)
```

- **Net credit:** $c(K_1)-c(K_2)=\$2$. **Max profit:** $\$2$. **Max loss:** $\$3$. **Breakeven:** $K_1+\text{credit}=\$32$. Margin required.

### 4.5 Debit vs. Credit: The Same Trade, Financed Differently
| | Long the **lower** strike (bull) | Long the **higher** strike (bear) |
|---|---|---|
| **Calls** | Debit | Credit |
| **Puts** | Credit | Debit |

Subtracting put–call parity at the two strikes:

$$[c(K_1)-c(K_2)]-[p(K_1)-p(K_2)]=(K_2-K_1)e^{-rT}$$

The call version costs exactly $\text{PV}(K_2-K_1)$ more than the put version and always pays exactly $K_2-K_1$ more. So for European options at fair prices neither is better: **a credit is not income, it is a loan.** Choose by liquidity, bid–ask spread and (for American options) early-exercise risk.

### 4.6 Box Spreads
**Long box = bull call spread + bear put spread** on the same strikes: long $c(K_1)$, short $c(K_2)$, long $p(K_2)$, short $p(K_1)$.

| $S_T$ | Bull call spread | Bear put spread | Total payoff |
|---|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $K_2-K_1$ | $K_2-K_1$ |
| $K_1<S_T<K_2$ | $S_T-K_1$ | $K_2-S_T$ | $K_2-K_1$ |
| $S_T\ge K_2$ | $K_2-K_1$ | $0$ | $K_2-K_1$ |

```text
Long box payoff, K1 = 55 and K2 = 60: flat at 5

    5.00 |*************************************************************
         |
         |
         |
         |
         |
         |
         |
         |
         |
         |
         |
       0 |-------------------------------------------------------------
          ^                       ^           ^                       ^
          45                     55          60                      70   (stock price)
```

$$\boxed{V_{\text{box}}=(K_2-K_1)e^{-rT}}\qquad\Longrightarrow\qquad r_{\text{implied}}=\frac1T\ln\frac{K_2-K_1}{V_{\text{box}}}$$

- **Net cost of a long box:** $V_{\text{box}}$ (debit). **Max profit = min profit** $=(K_2-K_1)-V_{\text{box}}$ (pure interest). **Max loss:** none if fairly priced and European. **Breakeven:** none — profit does not depend on $S_T$.
- **A long box lends; a short box borrows.**
- **Market price too low** → *buy* the box: buy $c(K_1)$, buy $p(K_2)$, sell $c(K_2)$, sell $p(K_1)$.
- **Market price too high** → *sell* the box: buy $c(K_2)$, buy $p(K_1)$, sell $c(K_1)$, sell $p(K_2)$.
- **This arbitrage works only with European options.**

### 4.7 Business Snapshot 12.1 — Losing Money with Box Spreads
**Offer:** sell a 2-month box ($K_1=55$, $K_2=60$) on the CBOE for $\$5.10$. Stock $\$50$, $\sigma=30\%$, $r=8\%$, no dividends.

**Naïve reasoning:** the payoff is $\$5$ in 2 months, worth $5e^{-0.08\times2/12}=\$4.93$ today, so selling at $\$5.10$ "locks in" $\$0.17$.

**The snag:** CBOE stock options are **American**.

| Option | Strike | European | American |
|---|---:|---:|---:|
| Call | 60 | 0.26 | 0.26 |
| Call | 55 | 0.96 | 0.96 |
| Put | 60 | 9.46 | **10.00** |
| Put | 55 | 5.23 | **5.44** |

*(Verified with BSM and a 4,000-step binomial tree.)*

| Component | European | American |
|---|---:|---:|
| Bull call spread | $0.96-0.26=0.70$ | $0.70$ |
| Bear put spread | $9.46-5.23=4.23$ | $10.00-5.44=4.56$ |
| **Box value** | **4.93** | **5.26** |

Selling something worth $\$5.26$ for $\$5.10$ **loses $\$0.16$ of value**. The American 60 put is worth exactly its intrinsic value ($60-50=\$10$), so its holder should exercise at once — "almost as soon as you sold it."

**Execution slippage makes it worse.** A box has four legs. With an illustrative $\$0.05$ half-spread per leg, crossing the market costs $4\times0.05=\$0.20$ per share, more than the entire apparent $\$0.17$ edge, before commissions, assignment fees and margin. Legging in adds the risk that the stock moves between fills.

> **Lesson:** if a "riskless" retail quote looks generous, check exercise style first, then dividends, then costs. The formal analysis is in §10.3.

---

## 5. Section 12.3 — Spreads II: Butterflies, Iron Butterflies & Iron Condors

### 5.1 Butterfly with Calls — Long $c(K_1)$, Short $2c(K_2)$, Long $c(K_3)$
With $K_2=\tfrac12(K_1+K_3)$, usually near the current stock price:

| $S_T$ | Long $c(K_1)$ | Long $c(K_3)$ | Short $2c(K_2)$ | Total payoff |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $0$ | $0$ | $0$ |
| $K_1<S_T\le K_2$ | $S_T-K_1$ | $0$ | $0$ | $S_T-K_1$ |
| $K_2<S_T<K_3$ | $S_T-K_1$ | $0$ | $-2(S_T-K_2)$ | $K_3-S_T$ |
| $S_T\ge K_3$ | $S_T-K_1$ | $S_T-K_3$ | $-2(S_T-K_2)$ | $0$ |

*Third row:* $S_T-K_1-2S_T+2K_2=2K_2-K_1-S_T=K_3-S_T$, since $2K_2=K_1+K_3$.

**Hull's example:** stock at $\$61$; 6-month calls at $K=55,60,65$ cost $10,7,5$.

$$\text{Cost}=10+5-2(7)=\$1$$

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $\le55$ | $0$ | $-1$ |
| $55$ to $60$ | $S_T-55$ | $S_T-56$ |
| $60$ to $65$ | $65-S_T$ | $64-S_T$ |
| $\ge65$ | $0$ | $-1$ |

```text
Long butterfly profit (Hull's 55/60/65 example)

    4.00 |                              *
         |                             * *
         |                            *   *
         |                           *     *
         |                          *       *
         |                         *         *
         |                        *           *
         |                       *             *
         |                      *               *
         |                     *                 *
       0 |--------------------*-------------------*--------------------
         |                   *                     *
   -1.00 |*******************                       *******************
          ^                 ^           ^           ^                 ^
          48               55          60          65                72   (stock price)
```

- **Net cost:** $\$1$ debit. **Max profit:** $(K_2-K_1)-\text{cost}=\$4$ at $S_T=60$. **Max loss:** $\$1$. **Breakevens:** $K_1+\text{cost}=\$56$ and $K_3-\text{cost}=\$64$.
- **No-arbitrage:** a butterfly payoff is never negative, so its price cannot be negative: $c(K_2)\le\tfrac12[c(K_1)+c(K_3)]$. This is convexity of option prices in strike (Problem 11.25).

### 5.2 Butterfly with Puts — Long $p(K_1)$, Short $2p(K_2)$, Long $p(K_3)$
| $S_T$ | Long $p(K_1)$ | Long $p(K_3)$ | Short $2p(K_2)$ | Total payoff |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $K_1-S_T$ | $K_3-S_T$ | $-2(K_2-S_T)$ | $0$ |
| $K_1<S_T\le K_2$ | $0$ | $K_3-S_T$ | $-2(K_2-S_T)$ | $S_T-K_1$ |
| $K_2<S_T<K_3$ | $0$ | $K_3-S_T$ | $0$ | $K_3-S_T$ |
| $S_T\ge K_3$ | $0$ | $0$ | $0$ | $0$ |

The payoff matches the call version in every state, so the diagram, cost, max profit, max loss and breakevens are the same as §5.1. Q12.6 proves the cost equality from parity. For American options the payoffs at expiry match, but costs can differ because early-exercise premiums differ.

### 5.3 Reverse (Short) Butterfly
Sell $K_1$ and $K_3$, buy two at $K_2$. With Hull's prices:

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $\le55$ or $\ge65$ | $0$ | $+1$ |
| $55$ to $60$ | $-(S_T-55)$ | $56-S_T$ |
| $60$ to $65$ | $-(65-S_T)$ | $S_T-64$ |

```text
Reverse butterfly profit

    1.00 |*******************                       *******************
         |                   *                     *
       0 |--------------------*-------------------*--------------------
         |                     *                 *
         |                      *               *
         |                       *             *
         |                        *           *
         |                         *         *
         |                          *       *
         |                           *     *
         |                            *   *
         |                             * *
   -4.00 |                              *
          ^                 ^           ^           ^                 ^
          48               55          60          65                72   (stock price)
```

- **Net credit:** $\$1$. **Max profit:** $\$1$. **Max loss:** $\$4$ at $S_T=60$. **Breakevens:** $56$, $64$. Suits a mild "big move" view.

### 5.4 Iron Butterfly (Extension: Not in Hull's Text)
**Short iron butterfly** = short straddle at $K_2$ + long strangle at $K_1,K_3$ = bull put spread $(K_1,K_2)$ + bear call spread $(K_2,K_3)$.

| $S_T$ | Long $p(K_1)$ | Short $p(K_2)$ | Short $c(K_2)$ | Long $c(K_3)$ | Payoff |
|---|---:|---:|---:|---:|---:|
| $S_T\le K_1$ | $K_1-S_T$ | $-(K_2-S_T)$ | $0$ | $0$ | $-(K_2-K_1)$ |
| $K_1<S_T\le K_2$ | $0$ | $-(K_2-S_T)$ | $0$ | $0$ | $-(K_2-S_T)$ |
| $K_2<S_T<K_3$ | $0$ | $0$ | $-(S_T-K_2)$ | $0$ | $-(S_T-K_2)$ |
| $S_T\ge K_3$ | $0$ | $0$ | $-(S_T-K_2)$ | $S_T-K_3$ | $-(K_3-K_2)$ |

**Reference market, 55/60/65:** credit $=4.96+3.47-1.60-2.86=\$3.97$.

```text
Short iron butterfly profit (credit 3.97)

    3.97 |                              *
         |                             * *
         |                            *   *
         |                           *     *
         |                          *       *
         |                         *         *
         |                        *           *
         |                       *             *
         |                      *               *
         |                     *                 *
       0 |--------------------*-------------------*--------------------
         |                   *                     *
   -1.03 |*******************                       *******************
          ^                 ^           ^           ^                 ^
          48               55          60          65                72   (stock price)
```

- **Max profit:** credit $=3.97$ at $S_T=60$. **Max loss:** $5-3.97=1.03$. **Breakevens:** $60\mp3.97=56.03$ and $63.97$.

**Credit vs. debit.** With wing width $w=K_2-K_1$, state by state:

$$\text{iron butterfly payoff}=\text{long butterfly payoff}-w\quad\Longrightarrow\quad \text{butterfly debit}=we^{-rT}-\text{iron credit}$$

Check: $5e^{-0.025}-3.97=4.88-3.97=0.91$, matching the directly computed butterfly cost of $0.90$–$0.91$ (rounded premiums). The two trades have the **same risk**; they differ by a zero-coupon bond.

> ⚠️ **Naming:** a "long butterfly" (debit) and a "short iron butterfly" (credit) are the *same* view: small move expected. Broker platforms differ on "long/short iron" labels, so check the legs.

### 5.5 Iron Condor (Extension)
**Short iron condor** = bull put spread $(K_1,K_2)$ + bear call spread $(K_3,K_4)$: the iron butterfly with its body split into a plateau. Reference market 50/55/65/70: credit $=(1.60-0.57)+(2.86-1.53)=1.03+1.33=\$2.36$.

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $\le50$ | $-5$ | $-2.64$ |
| $50$ to $55$ | $-(55-S_T)$ | $S_T-52.64$ |
| $55$ to $65$ | $0$ | $+2.36$ |
| $65$ to $70$ | $-(S_T-65)$ | $67.36-S_T$ |
| $\ge70$ | $-5$ | $-2.64$ |

```text
Short iron condor profit (credit 2.36)

    2.36 |                      *****************
         |                     *                 *
         |                    *                   *
         |                    *                    *
         |                   *                     *
         |                  *                       *
       0 |------------------*------------------------*-----------------
         |                 *                         *
         |                *                           *
         |                *                            *
         |               *                             *
         |              *                               *
   -2.64 |**************                                 **************
          ^            ^        ^               ^        ^            ^
          42          50       55              65       70           78   (stock price)
```

- **Net credit:** $2.36$. **Max profit:** $2.36$ for $55\le S_T\le65$. **Max loss:** $w-\text{credit}=2.64$. **Breakevens:** $K_2-\text{credit}=52.64$ and $K_3+\text{credit}=67.36$.
- Only one side can finish in the money, so the maximum loss is **one** wing width less the credit (equal wings).

| | Long butterfly | Short iron butterfly | Short iron condor |
|---|---|---|---|
| Up-front cash | Debit | Credit | Credit |
| Profit zone | Tent, narrow | Tent, narrow | Plateau, wider |
| Reward vs. risk | High reward, lower probability | Same as butterfly | Lower reward, higher probability |

---

## 6. Section 12.3 — Spreads III: Calendar & Diagonal

### 6.1 Calendar Spread — Short Maturity $T_1$, Long Maturity $T_2$, Same Strike
Profit is measured at $T_1$, **assuming the long option is sold then**. The graph is therefore curved: it depends on the *remaining value* of the $T_2$ option and hence on implied volatility at $T_1$.

| Stock price at $T_1$ | Short $T_1$ call | Long $T_2$ call | Net profit |
|---|---|---|---|
| Very low | $0$ | $\approx0$ | $\approx-\text{cost}$ |
| $=K$ | $0$ | Full remaining time value | **Maximum** |
| Very high | $-(S_{T_1}-K)$ | $\approx S_{T_1}-Ke^{-r(T_2-T_1)}$ | $\approx-\text{cost}+K\big(1-e^{-r(T_2-T_1)}\big)$ |

Hull describes both tail losses as "close to the cost." The table adds the interest term that slightly reduces the loss at high prices when there are no dividends.

**Numerical example** (reference market, $K=60$, $T_1=0.25$, $T_2=0.5$): sell at $3.359$, buy at $4.956$, **cost $1.597$**.

| $S_{T_1}$ | 40 | 50 | 55 | 60 | 65 | 70 | 80 | 120 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Profit | −1.60 | −1.32 | −0.39 | **+1.76** | +0.18 | −0.51 | −0.83 | −0.85 |

```text
Neutral call calendar profit at T1

    1.76 |                              *
         |                             * *
         |                            *   *
         |                           *     **
         |                          *        **
         |                         *           *
       0 |------------------------*-------------***--------------------
         |                      **                 ***
         |                     *                      ******
         |                   **                             ***********
         |                ***
         |           *****
   -1.59 |***********
          ^                             ^                             ^
          42                           60                            78   (stock price)
```

- **Net cost:** $1.60$ debit. **Max profit:** $\approx1.76$ at $S_{T_1}=K$. **Max loss:** $\approx1.60$ (the debit). **Breakevens:** $\approx56.18$ and $65.93$ — found numerically, no closed form.

### 6.2 Neutral, Bullish and Bearish Calendars
| Type | Strike vs. $S_0=60$ | Cost | Max profit (at $S_{T_1}=K$) | Breakevens |
|---|---|---:|---:|---|
| **Neutral** | $K=60$ | 1.60 | 1.76 | 56.18, 65.93 |
| **Bullish** | Higher: $K=65$ | 1.42 | 2.22 | 59.93, 73.48 |
| **Bearish** | Lower: $K=55$ | 1.41 | 1.67 | 51.35, 60.75 |

Max loss is again about the debit in each case. The strike is simply where you want the stock to be at $T_1$.

```text
Bullish call calendar profit at T1 (K = 65)

    2.22 |                                      *
         |                                     * **
         |                                    *    *
         |                                   *      **
         |                                  *         *
         |                                 *           ***
         |                                *               **
       0 |------------------------------**------------------****-------
         |                            **                        ******
         |                          **                                *
         |                       ***
         |                  *****
   -1.42 |******************
          ^                                     ^                     ^
          42                                   65                    78   (stock price)
```

```text
Bearish call calendar profit at T1 (K = 55)

    1.67 |                      *
         |                     * *
         |                    *   *
         |                   *     *
         |                  *       **
         |                 *          *
         |                *            ***
       0 |---------------*----------------**---------------------------
         |             **                   *****
         |            *                          **********************
         |         ***
         |     ****
   -1.37 |*****
          ^                     ^                                     ^
          42                   55                                    78   (stock price)
```

### 6.3 Calendar with Puts
Buy the $T_2$ put, sell the $T_1$ put. Reference market: buy at $3.475$, sell at $2.614$, cost $\$0.861$; max profit $\approx1.75$ at $60$; breakevens $\approx56.21$, $65.88$.

| Stock price at $T_1$ | Short $T_1$ put | Long $T_2$ put | Net profit |
|---|---|---|---|
| Very low | $-(K-S_{T_1})$ | $\approx Ke^{-r(T_2-T_1)}-S_{T_1}$ | $\approx-\text{cost}-0.745=-1.606$ |
| $=K$ | $0$ | Full remaining time value | $+1.75$ |
| Very high | $0$ | $\approx0$ | $\approx-0.861$ |

```text
Neutral put calendar profit at T1

    1.75 |                              *
         |                             * *
         |                            *   *
         |                           *     **
         |                          *        **
         |                         *           *
       0 |------------------------*-------------***--------------------
         |                      **                 ***
         |                     *                      ******
         |                   **                             ***********
         |                ***
         |           *****
   -1.60 |***********
          ^                             ^                             ^
          42                           60                            78   (stock price)
```

> **Subtle trap:** a European put calendar can lose **more than its debit**. Deep in the money, the long European put is worth less than intrinsic value by $K(1-e^{-r(T_2-T_1)})=0.745$. So the maximum loss here is $1.606$, against a debit of $0.861$. Parity explains the match with the call version's downside ($-1.597$).

### 6.4 Reverse Calendar
Buy $T_1$, sell $T_2$ (example: $K=60$ calls, **credit $1.597$**).

| Stock price at $T_1$ | Profit |
|---|---:|
| Very low | $\approx+1.60$ (max) |
| $=60$ | $-1.76$ (max loss at $T_1$) |
| Very high | $\approx+0.85$ |

```text
Reverse call calendar profit at T1

    1.59 |***********
         |           *****
         |                ***
         |                   **                             ***********
         |                     *                      ******
         |                      **                 ***
       0 |------------------------*-------------***--------------------
         |                         *           *
         |                          *        **
         |                           *     **
         |                            *   *
         |                             * *
   -1.76 |                              *
          ^                             ^                             ^
          42                           60                            78   (stock price)
```

- **Breakevens:** $56.18$, $65.93$. If the short $T_2$ call is **not** closed at $T_1$, the position becomes a naked short call with unlimited risk, which is why margin is significant.

### 6.5 Diagonal Spreads
A diagonal has **different strikes and different expirations**. It widens the range of profit patterns by blending a directional spread with a calendar.

**Example (bullish):** buy the 6-month $K_2=55$ call at $7.956$, sell the 3-month $K_1=60$ call at $3.359$; cost $\$4.596$.

| Stock price at $T_1$ | Short call $K_1=60$ | Long call $K_2=55$, 3 months left | Net profit |
|---|---:|---|---:|
| $\ll55$ | $0$ | $\approx0$ | $\approx-4.60$ |
| $=60$ | $0$ | $6.55$ | $+1.95$ (max) |
| $\gg60$ | $-(S-60)$ | $\approx S-55e^{-0.0125}$ | $\approx+1.09$ |

```text
Diagonal profit at T1: long 6m 55 call, short 3m 60 call

    1.95 |                           **
         |                          *  *************
         |                         *                *******************
         |                        *
       0 |-----------------------*-------------------------------------
         |                      *
         |                    **
         |                   *
         |                 **
         |               **
         |             **
         |         ****
   -4.58 |*********
          ^                   ^      ^                                ^
          40                 55     60                               85   (stock price)
```

- **Net cost:** $4.60$ debit. **Max profit:** $\approx1.95$ at $S=60$. **Max loss:** $\approx4.60$. **Breakeven:** $\approx57.4$. The opposite strike ordering is analysed in Q12.19.

---

## 7. Section 12.4 — Combinations: Straddles, Strips, Straps & Strangles

A **combination** uses **both calls and puts** on the same stock.

### 7.1 Long (Bottom) Straddle — Long $c(K)$ + Long $p(K)$
**Hull's example:** stock at $\$69$, $K=70$, call $\$4$, put $\$3$, 3 months.

| $S_T$ | Call | Put | Payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K$ | $0$ | $K-S_T$ | $K-S_T$ | $63-S_T$ |
| $S_T>K$ | $S_T-K$ | $0$ | $S_T-K$ | $S_T-77$ |

```text
Long straddle profit (Hull's example)

   13.00 |                                                           **
         |*                                                        **
         | ***                                                  ***
         |    ***                                            ***
         |       **                                        **
         |         ***                                  ***
         |            **                             ***
         |              ***                        **
       0 |-----------------***------------------***--------------------
         |                    **              **
         |                      ***        ***
         |                         ***  ***
   -7.00 |                            **
          ^                           ^                               ^
          52                         70                              90   (stock price)
```

- **Net cost:** $\$7$. **Max profit:** unlimited above; $K-7=\$63$ at $S_T=0$. **Max loss:** $\$7$ at $S_T=70$. **Breakevens:** $K\pm\text{cost}=\$63,\ \$77$.
- **Hull's scenarios:** $S_T=69\to-\$6$; $70\to-\$7$; $90\to+\$13$; $55\to+\$8$ ✓.

### 7.2 Short (Top) Straddle
| $S_T$ | Short call | Short put | Payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K$ | $0$ | $-(K-S_T)$ | $-(K-S_T)$ | $S_T-63$ |
| $S_T>K$ | $-(S_T-K)$ | $0$ | $-(S_T-K)$ | $77-S_T$ |

```text
Short straddle profit

    7.00 |                            **
         |                         ***  ***
         |                      ***        ***
         |                    **              **
       0 |-----------------***------------------***--------------------
         |              ***                        **
         |            **                             ***
         |         ***                                  ***
         |       **                                        **
         |    ***                                            ***
         | ***                                                  ***
         |*                                                        **
  -13.00 |                                                           **
          ^                           ^                               ^
          52                         70                              90   (stock price)
```

- **Net credit:** $\$7$. **Max profit:** $\$7$ at $S_T=70$. **Max loss:** unlimited above ($\$63$ at $S_T=0$). **Breakevens:** $\$63$, $\$77$. Hull calls it "a highly risky strategy." Adding long wings turns it into an iron butterfly.

### 7.3 Strips and Straps
Same illustrative prices ($K=70$, $c=4$, $p=3$).

**Strip = 1 call + 2 puts** (big move, *down* more likely). Cost $4+6=\$10$.

| $S_T$ | 1 call | 2 puts | Payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le70$ | $0$ | $2(70-S_T)$ | $2(70-S_T)$ | $130-2S_T$ |
| $S_T>70$ | $S_T-70$ | $0$ | $S_T-70$ | $S_T-80$ |

```text
Strip profit

   20.00 |**
         |  **
         |    **
         |      **
         |        **                                                ***
         |          **                                          ****
         |            **                                    ****
         |              ***                             ****
       0 |-----------------**----------------------*****---------------
         |                   **                ****
         |                     **          ****
         |                       **   *****
  -10.00 |                         ***
          ^                         ^                                 ^
          55                       70                                90   (stock price)
```

- **Net cost:** $\$10$. **Max profit:** unlimited above ($\$130$ at $S_T=0$). **Max loss:** $\$10$ at $70$. **Breakevens:** $70-10/2=\$65$ and $70+10=\$80$.

**Strap = 2 calls + 1 put** (big move, *up* more likely). Cost $8+3=\$11$.

| $S_T$ | 2 calls | 1 put | Payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le70$ | $0$ | $70-S_T$ | $70-S_T$ | $59-S_T$ |
| $S_T>70$ | $2(S_T-70)$ | $0$ | $2(S_T-70)$ | $2S_T-151$ |

```text
Strap profit

   21.00 |                                                           **
         |                                                         **
         |                                                       **
         |                                                    ***
         |                                                  **
         |**                                              **
         |  ****                                       ***
         |      *****                                **
       0 |-----------*****-------------------------**------------------
         |                *****                 ***
         |                     ****           **
         |                         *****   ***
  -11.00 |                              ***
          ^                               ^                           ^
          52                             70                          86   (stock price)
```

- **Net cost:** $\$11$. **Max profit:** unlimited above ($\$59$ at $S_T=0$). **Max loss:** $\$11$ at $70$. **Breakevens:** $70-11=\$59$ and $70+11/2=\$75.50$.

### 7.4 Long Strangle (Bottom Vertical Combination) — Long $p(K_1)$ + Long $c(K_2)$, $K_1<K_2$
Prices from Q12.2: $p(45)=3$, $c(50)=2$.

| $S_T$ | Call $K_2$ | Put $K_1$ | Payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $K_1-S_T$ | $K_1-S_T$ | $40-S_T$ |
| $K_1<S_T<K_2$ | $0$ | $0$ | $0$ | $-5$ |
| $S_T\ge K_2$ | $S_T-K_2$ | $0$ | $S_T-K_2$ | $S_T-55$ |

```text
Long strangle profit

    9.00 |                                                           **
         |**                                                       **
         |  **                                                   **
         |    **                                               **
         |      **                                           **
         |        ***                                     ***
         |           **                                 **
         |             **                             **
       0 |---------------**-------------------------**-----------------
         |                 **                     **
         |                   ***                **
         |                      **           ***
   -5.00 |                        ***********
          ^                       ^         ^                         ^
          32                     45        50                        64   (stock price)
```

- **Net cost:** $\$5$. **Max profit:** unlimited above ($\$40$ at $S_T=0$). **Max loss:** $\$5$ for all $45\le S_T\le50$. **Breakevens:** $K_1-5=\$40$ and $K_2+5=\$55$.
- **Versus a straddle:** the stock must move further, but the loss at central prices is smaller. The wider the strikes, the smaller the premium at risk and the larger the required move.

### 7.5 Short Strangle (Top Vertical Combination)
| $S_T$ | Short call $K_2$ | Short put $K_1$ | Payoff | Profit |
|---|---:|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $-(K_1-S_T)$ | $-(K_1-S_T)$ | $S_T-40$ |
| $K_1<S_T<K_2$ | $0$ | $0$ | $0$ | $+5$ |
| $S_T\ge K_2$ | $-(S_T-K_2)$ | $0$ | $-(S_T-K_2)$ | $55-S_T$ |

```text
Short strangle profit

    5.00 |                        ***********
         |                      **           ***
         |                   ***                **
         |                 **                     **
       0 |---------------**-------------------------**-----------------
         |             **                             **
         |           **                                 **
         |        ***                                     ***
         |      **                                           **
         |    **                                               **
         |  **                                                   **
         |**                                                       **
   -9.00 |                                                           **
          ^                       ^         ^                         ^
          32                     45        50                        64   (stock price)
```

- **Net credit:** $\$5$. **Max profit:** $\$5$. **Max loss:** unlimited. **Breakevens:** $\$40$, $\$55$. Adding further-out long wings gives an iron condor.

### 7.6 Business Snapshot 12.2 — How to Make Money from Trading Straddles
**Hull's argument.** A takeover bid or lawsuit verdict is pending. Should you buy a straddle? If the market shares your view, options are **already expensive**: the V-shaped profit graph has shifted down, and a bigger move is needed to profit. You need a view that is **different from most other participants' — and right**.

**Extension: turning the lesson into volatility terms** (not in the Snapshot itself)

| Approach | What you are exposed to | You profit if |
|---|---|---|
| **Buy and hold** | Terminal distance $\lvert S_T-K\rvert$ | $\lvert S_T-K\rvert>$ premium |
| **Delta-hedged** | Realized variance along the path, weighted by gamma | Realized volatility exceeds implied volatility (gamma-weighted) |

- The same stock path can make one version win and the other lose. If the stock swings violently but finishes at $K$, buy-and-hold loses the whole premium while the hedged version can profit.
- **Implied move:** for an ATM-forward straddle, $c+p\approx\sqrt{2/\pi}\;S_0\sigma\sqrt T\approx0.8\,S_0\sigma\sqrt T$, which is the market's discounted expected *absolute* move. In Hull's example, $7/69\approx10\%$ over 3 months.
- **Variance risk premium:** index implied variance has on average exceeded subsequent realized variance, so systematic straddle *buyers* have tended to pay a premium, and *sellers* to earn it as compensation for occasional crash losses. It is an average, not an arbitrage.
- **Volatility crush:** after the announcement implied volatility falls, so a straddle can lose value even when the stock moves.

---

## 8. Section 12.5 — Other Payoffs: Spanning with Butterflies

Hull's claim: if European options expiring at $T$ were available at **every** strike, **any** payoff function of $S_T$ could in theory be obtained.

```text
Figure 12.13: the spike payoff of a butterfly

    5.00 |                              *
         |                             * *
         |                            *   *
         |                           *     *
         |                          *       *
         |                         *         *
         |                        *           *
         |                       *             *
         |                      *               *
         |                     *                 *
         |                    *                   *
         |                   *                     *
       0 |*******************-----------------------*******************
          ^                 ^           ^           ^                 ^
          48               55          60          65                72   (stock price)
```

### 8.1 The Construction
On an evenly spaced grid $K_i$ with gap $\Delta K$, let $\Lambda_i(S_T)$ be the butterfly centred on $K_i$. It peaks at $\Delta K$, so $\Lambda_i/\Delta K$ equals $1$ at $K_i$ and $0$ at every other grid strike. Then

$$\boxed{g(S_T)\approx\sum_i g(K_i)\,\frac{\Lambda_i(S_T)}{\Delta K}}$$

- This is the **piecewise-linear interpolation** of $g$: exact at every grid strike, and exact everywhere between the outermost strikes if $g$ is itself piecewise linear with kinks on the grid.
- For smooth $g$, the error between strikes is at most $\frac{(\Delta K)^2}{8}\max\lvert g''\rvert$. For $g(S)=(S-60)^2$ the worst error is $6.25$ when $\Delta K=5$ and $0.25$ when $\Delta K=1$.
- Beyond the last strikes the approximation needs extra bonds, stock or outright options to match the tails.

### 8.2 Practical Shortcut: Slope Changes
Any continuous piecewise-linear payoff with kinks at $K_1<\dots<K_n$ can be written directly:

$$g(S_T)=g(0)+m_0S_T+\sum_{i=1}^n(m_i-m_{i-1})(S_T-K_i)^+$$

where $m_i$ is the slope after $K_i$. Hold $g(0)$ in bonds, $m_0$ shares and $(m_i-m_{i-1})$ calls at each kink. This is the slope method of §1.3 in reverse.

This previews **static options replication** (Chapter 26). §10.1–10.2 make the limit exact.

---

## 9. Master Strategy Reference Table

European options; $w$ = strike gap; **Dr** = net debit; **Cr** = net credit; profit undiscounted.

| Strategy | Legs | Cash | Max profit | Max loss | Breakeven(s) |
|---|---|---|---|---|---|
| Covered call | +stock, −c(K) | $S_0-c$ Dr | $K-S_0+c$ | $S_0-c$ | $S_0-c$ |
| Reverse covered call | −stock, +c(K) | $S_0-c$ Cr | $S_0-c$ | $K-S_0+c$ | $S_0-c$ |
| Protective put | +stock, +p(K) | $S_0+p$ Dr | Unlimited | $S_0+p-K$ | $S_0+p$ |
| Reverse protective put | −stock, −p(K) | $S_0+p$ Cr | $S_0+p-K$ | Unlimited | $S_0+p$ |
| Bull call | +c(K₁), −c(K₂) | Dr | $w-\text{Dr}$ | Dr | $K_1+\text{Dr}$ |
| Bull put | +p(K₁), −p(K₂) | Cr | Cr | $w-\text{Cr}$ | $K_2-\text{Cr}$ |
| Bear put | +p(K₂), −p(K₁) | Dr | $w-\text{Dr}$ | Dr | $K_2-\text{Dr}$ |
| Bear call | −c(K₁), +c(K₂) | Cr | Cr | $w-\text{Cr}$ | $K_1+\text{Cr}$ |
| Long box | Bull call + bear put | Dr | $w-\text{Dr}$ | Same (riskless) | None |
| Long butterfly | +1, −2, +1 | Dr | $w-\text{Dr}$ | Dr | $K_1+\text{Dr},\ K_3-\text{Dr}$ |
| Short iron butterfly | +p(K₁), −p(K₂), −c(K₂), +c(K₃) | Cr | Cr | $w-\text{Cr}$ | $K_2\pm\text{Cr}$ |
| Short iron condor | +p(K₁), −p(K₂), −c(K₃), +c(K₄) | Cr | Cr | $w-\text{Cr}$ | $K_2-\text{Cr},\ K_3+\text{Cr}$ |
| Call calendar (at $T_1$) | −c(K,T₁), +c(K,T₂) | Dr | At $S=K$ | ≈ Dr | Numerical |
| Long straddle | +c(K), +p(K) | Dr | Unlimited | Dr | $K\pm\text{Dr}$ |
| Strip | +c(K), +2p(K) | Dr | Unlimited | Dr | $K-\text{Dr}/2,\ K+\text{Dr}$ |
| Strap | +2c(K), +p(K) | Dr | Unlimited | Dr | $K-\text{Dr},\ K+\text{Dr}/2$ |
| Long strangle | +p(K₁), +c(K₂) | Dr | Unlimited | Dr | $K_1-\text{Dr},\ K_2+\text{Dr}$ |

Short versions swap max profit with max loss; the breakevens are unchanged.

---

## 10. Advanced Quantitative Extensions & Practitioner Theory

*This section goes beyond Chapter 12. It uses tools developed formally in Chapters 14–15 (Itô, BSM), 19 (Greeks), 20 (smiles) and 26 (static replication, variance swaps).*

### 10.1 Exact Spanning & Breeden–Litzenberger Density Extraction

#### The limit theorem
Define the **normalized butterfly**, i.e. $1/(\Delta K)^2$ butterflies centred at $K$:

$$B(K,\Delta K)=\frac{c(K-\Delta K)-2c(K)+c(K+\Delta K)}{(\Delta K)^2}$$

> **Theorem (Breeden–Litzenberger, 1978).** If $S_T$ has a continuous risk-neutral density $f_{\mathbb Q}$, then
> $$\lim_{\Delta K\to0}B(K,\Delta K)=\frac{\partial^2c}{\partial K^2}=e^{-rT}f_{\mathbb Q}(K)$$

**Proof, step 1 — differentiate the pricing integral.** Risk-neutral valuation gives

$$c(K)=e^{-rT}\int_K^\infty(s-K)f_{\mathbb Q}(s)\,ds$$

By Leibniz's rule the boundary term is $(K-K)f_{\mathbb Q}(K)=0$, so

$$\frac{\partial c}{\partial K}=-e^{-rT}\int_K^\infty f_{\mathbb Q}(s)\,ds=-e^{-rT}\,\mathbb Q(S_T>K),\qquad \frac{\partial^2c}{\partial K^2}=e^{-rT}f_{\mathbb Q}(K)$$

**Step 2 — the finite difference converges.** Taylor's theorem to second order at $K\pm\Delta K$:

$$c(K\pm\Delta K)=c(K)\pm c'(K)\Delta K+\tfrac12c''(K)(\Delta K)^2+o\big((\Delta K)^2\big)$$

Adding the two expansions cancels the first-order terms. Subtract $2c(K)$ and divide by $(\Delta K)^2$ to get $B\to c''(K)$. If $c$ has four continuous derivatives, the error is $\frac{(\Delta K)^2}{12}c''''(K)+\dots$, i.e. second order. $\blacksquare$

**Step 3 — why the limit is an Arrow–Debreu security.** The butterfly payoff is a triangle with base $2\Delta K$ and height $\Delta K$, so its area is $(\Delta K)^2$. After normalization the area is always $1$ while the base shrinks to zero: the payoff converges to the Dirac delta $\delta(S_T-K)$. The **state price density** $e^{-rT}f_{\mathbb Q}(K)$ is the price of receiving $\$1$ per unit of $S_T$ at $S_T=K$; a claim paying $\$1$ if $S_T\in[K,K+dK]$ costs $e^{-rT}f_{\mathbb Q}(K)\,dK$.

*(Terminology: a cash-or-nothing **digital** call is the **first** derivative, $-\partial c/\partial K$, the limit of a tight bull spread. The butterfly is the difference of two adjacent digitals.)*

**Numerical verification** (reference market, $T=0.5$):

| $K$ | $\Delta K=10$ | $\Delta K=5$ | $\Delta K=2.5$ | $\Delta K=1$ | Exact $e^{-rT}f_{\mathbb Q}(K)$ |
|---:|---:|---:|---:|---:|---:|
| 50 | 0.023642 | 0.024237 | 0.024397 | 0.024443 | **0.024452** |
| 60 | 0.034191 | 0.035990 | 0.036470 | 0.036606 | **0.036632** |
| 70 | 0.022589 | 0.022529 | 0.022497 | 0.022487 | **0.022485** |

Summing unit-gap butterflies over all strikes gives $0.97531=e^{-0.025}$: together they are a zero-coupon bond.

#### Pricing any payoff
Letting $\Delta K\to0$ in §8.1:

$$V_0=\int_0^\infty g(K)\,\frac{\partial^2c}{\partial K^2}\,dK=e^{-rT}\,\mathbb E^{\mathbb Q}[g(S_T)]$$

**European options at all strikes determine every European payoff's price, with no model.** They do *not* determine path-dependent prices.

**Practical caveats:** quotes are discrete and noisy, and a second difference magnifies noise by $1/(\Delta K)^2$. Desks fit an arbitrage-free implied-volatility curve first, then differentiate. No-arbitrage requires $c''\ge0$ (no negative butterflies).

#### Why iron butterflies and condors trade higher moments
A single butterfly is a bet on probability mass near its body. A condor compares mass in the **body**, **shoulders** and **wings**, i.e. the *shape* of the distribution. To see this, write $f_{\mathbb Q}$ for the standardized variable $z$ using a Gram–Charlier expansion with skewness $s$ and excess kurtosis $\kappa$:

$$f(z)\approx\phi(z)\left[1+\frac s6(z^3-3z)+\frac\kappa{24}(z^4-6z^2+3)\right]$$

Integrating option payoffs against each term gives the effect on an OTM option struck at $\pm a$ standard deviations (undiscounted, in units of one standard deviation):

$$\Delta V_{\text{call at }+a}=\frac s6a\phi(a)+\frac\kappa{24}(a^2-1)\phi(a),\qquad \Delta V_{\text{put at }-a}=-\frac s6a\phi(a)+\frac\kappa{24}(a^2-1)\phi(a)$$

For a symmetric **short iron condor** (short strikes at $\pm b$, long wings at $\pm w$):

$$\boxed{\Delta V=\frac{\kappa}{12}\left[h(w)-h(b)\right],\qquad h(x)=(x^2-1)\phi(x)}$$

- **Skewness cancels** in a symmetric structure. Unequal wings or an off-centre body ("broken-wing" structures) create a net skewness position, as does each vertical side on its own.
- **Kurtosis does not cancel**, and its *sign depends on the strikes*, because $h$ rises until $x=\sqrt3\approx1.73$ and falls after:
  - *Iron butterfly* ($b=0$): $h(w)-h(0)>0$. At fixed variance, more kurtosis means more mass at the centre, so the position **gains**.
  - *Condor at $b=1,\ w=2$:* $h(2)-h(1)=0.162>0$ → gains slightly.
  - *Condor at $b=1.5,\ w=2.5$:* $0.092-0.162=-0.070<0$ → **loses**: this is the classic "short tails" position.
- **Variance dominates.** All the short versions are mainly short variance near the body. They become a clean higher-moment trade only when the variance exposure is hedged, for example with a straddle. The long wings truncate the tail loss, which is why an iron condor's kurtosis exposure is bounded and a naked short strangle's is not.

---

### 10.2 Carr–Madan Static Replication

> **Theorem.** If $g$ is twice continuously differentiable on $(0,\infty)$, then for any $F>0$ and $S_T>0$
> $$g(S_T)=g(F)+g'(F)(S_T-F)+\int_0^Fg''(K)(K-S_T)^+dK+\int_F^\infty g''(K)(S_T-K)^+dK$$

**Proof.** *Case $S_T>F$.* By the fundamental theorem of calculus, applied twice:

$$g(S_T)=g(F)+\int_F^{S_T}g'(u)\,du=g(F)+\int_F^{S_T}\left[g'(F)+\int_F^ug''(K)\,dK\right]du$$

The inner region is $F\le K\le u\le S_T$. Exchanging the order of integration (Fubini):

$$\int_F^{S_T}\!\!\int_F^ug''(K)\,dK\,du=\int_F^{S_T}g''(K)\left[\int_K^{S_T}du\right]dK=\int_F^{S_T}g''(K)(S_T-K)\,dK=\int_F^\infty g''(K)(S_T-K)^+dK$$

This is Taylor's theorem with integral remainder. The put integral is zero because $(K-S_T)^+=0$ for $K\le F<S_T$.

*Case $S_T<F$.* The remainder is $\int_F^{S_T}g''(K)(S_T-K)\,dK=\int_{S_T}^Fg''(K)(K-S_T)\,dK=\int_0^Fg''(K)(K-S_T)^+dK$, and the call integral is zero. *Case $S_T=F$:* trivial. $\blacksquare$

**Reading the formula as a portfolio**

| Term | Instrument | Quantity |
|---|---|---|
| $g(F)$ | Zero-coupon bonds | $g(F)$ |
| $g'(F)(S_T-F)$ | Forward contracts at $F$ | $g'(F)$ |
| $\int_0^F$ | **OTM puts** at strikes below $F$ | $g''(K)\,dK$ each |
| $\int_F^\infty$ | **OTM calls** at strikes above $F$ | $g''(K)\,dK$ each |

With $F=F_0$, the forward costs nothing, so
$$V_0=e^{-rT}g(F_0)+\int_0^{F_0}g''(K)p(K)\,dK+\int_{F_0}^\infty g''(K)c(K)\,dK$$
**Convexity is what you buy with options:** $g''(K)$ is the number of options needed at strike $K$. The replication is static and model-free.

#### Application: the log contract, variance swaps and the VIX
Let $g(S_T)=\ln(S_T/F)$. Then $g(F)=0$, $g'(F)=1/F$, $g''(K)=-1/K^2$, so

$$\boxed{-\ln\frac{S_T}F=-\frac{S_T-F}F+\int_0^F\frac{(K-S_T)^+}{K^2}dK+\int_F^\infty\frac{(S_T-K)^+}{K^2}dK}$$

*Python check* ($F=61.519$): at $S_T=40,60,90$ both sides of the $\ln$ identity equal $-0.430465,\ -0.025000,\ +0.380465$ ✓.

**Why the log contract is variance.** Suppose $S$ moves continuously, $dS/S=(r-q)dt+\sigma_t\,dW$. Itô's lemma gives $d\ln S=\frac{dS}S-\frac12\sigma_t^2dt$, so

$$\frac1T\int_0^T\sigma_t^2dt=\frac2T\left[\int_0^T\frac{dS_t}{S_t}-\ln\frac{S_T}{S_0}\right]$$

Realized variance = (dynamic position holding $1/S_t$ shares, i.e. constant dollar exposure) + (static short log contract). Taking risk-neutral expectations, with $\mathbb E^{\mathbb Q}\int dS/S=(r-q)T=\ln(F_0/S_0)$ and $F=F_0$:

$$K_{\text{var}}=-\frac2T\mathbb E^{\mathbb Q}\!\left[\ln\frac{S_T}{F_0}\right]=\frac{2e^{rT}}T\left[\int_0^{F_0}\frac{p(K)}{K^2}dK+\int_{F_0}^\infty\frac{c(K)}{K^2}dK\right]$$

**Check:** with flat $25\%$ volatility, numerical integration gives $K_{\text{var}}=0.0625=0.25^2$ ✓.

**The VIX** is a discrete version on S&P 500 options, interpolated to 30 days. For each expiry:

$$\sigma^2=\frac2T\sum_i\frac{\Delta K_i}{K_i^2}e^{rT}Q(K_i)-\frac1T\left(\frac F{K_0}-1\right)^2$$

$Q(K_i)$ is the OTM option mid-price, $K_0$ the first strike at or below $F$ (where $Q$ averages put and call). The last term corrects for $K_0\ne F$. On the flat-$25\%$ reference market the formula returns $25.48$, $25.12$ and $25.02$ for strike gaps of $5$, $2.5$ and $1$, showing the discretization error vanish.

**Why $1/K^2$?** A delta-hedged vanilla has dollar gamma $\Gamma S^2$ concentrated near its strike and roughly proportional to $K$ at its peak. Weighting by $1/K^2$ across a continuum of strikes makes total dollar gamma **independent of $S$**, so the hedged strip earns variance wherever the stock goes. A single straddle does not (§10.4).

**Limits:** jumps break the exact link (the leading error is cubic in the jump return), and unavailable far strikes truncate the integrals.

---

### 10.3 Why American Box Spreads Fail (Deep Dive on Snapshot 12.1)

A **short box** is short $C(K_1)$, long $C(K_2)$, short $P(K_2)$, long $P(K_1)$: a synthetic loan with a promised repayment of $K_2-K_1$ at $T$. The trader **owns** the $K_2$ call and $K_1$ put but has **sold** the $K_1$ call and $K_2$ put. The sold options are always the deeper-in-the-money pair, so the counterparty holds the more valuable early-exercise rights.

#### Trap A — early assignment on the short put $P(K_2)$: the *interest* trap
At time $\tau$ the trader pays $K_2$ and receives a share. Suppose they keep the share and the other three legs to $T$ (no further early exercise), financing $K_2$ at $r$. Terminal wealth from these positions is

$$S_T+(K_1-S_T)^+-(S_T-K_1)^++(S_T-K_2)^+-K_2e^{r(T-\tau)}=K_1+(S_T-K_2)^+-K_2e^{r(T-\tau)}$$

because $S_T+(K_1-S_T)^+-(S_T-K_1)^+=K_1$. Relative to the planned $-(K_2-K_1)$:

$$\boxed{\text{Extra loss}_A=\underbrace{K_2\left(e^{r(T-\tau)}-1\right)}_{\text{interest on the strike paid early}}-\underbrace{(S_T-K_2)^+}_{\text{leftover call}}-\text{FV(dividends received)}}$$

*Snapshot numbers, assigned immediately:* interest is $60(e^{0.08\times2/12}-1)=\$0.805$. With the $\$5.10$ premium reinvested, terminal wealth is $55-60.805+5.168=-\$0.637$ whenever $S_T\le60$. The "locked-in" gain of $\$0.17$ has become a loss of about $\$0.64$ in the most likely states.

*(The fair-value loss at inception is only $\$0.16$, because the remaining American legs — the 55 put worth 5.44 and the 60 call worth 0.26 — still carry optionality. Marked to market straight after assignment: $5.10-60+50+5.44+0.26-0.96=-\$0.16$ ✓.)*

#### Trap B — early assignment on the short call $C(K_1)$: the *dividend* trap
The holder may exercise just before an ex-dividend date. The trader receives $K_1$ and is **short a share**, so owes the share lender the dividend (future value $D_T$). At $T$, using $-S_T+(S_T-K_2)^+-(K_2-S_T)^+=-K_2$:

$$\text{Wealth}=K_1e^{r(T-\tau)}-K_2+(K_1-S_T)^+-D_T$$

$$\boxed{\text{Extra loss}_B=D_T-K_1\left(e^{r(T-\tau)}-1\right)-(K_1-S_T)^+}$$

Exercise is rational for the holder only when the dividend outweighs the interest on $K_1$ and the remaining put value — exactly when this expression hurts the trader. Exercising the long $C(K_2)$ in response is not a clean fix: assignment notices typically arrive **after** the exercise decision, when the stock may already be ex-dividend.

#### Trap C — the panic trade: losing on both sides
If the trader liquidates the share immediately and closes only the put side at about $K_2-K_1$, a **short call spread remains**. If the stock then rallies above $K_2$, that costs another $K_2-K_1$:

$$\text{Worst-case payout}=2(K_2-K_1),\text{ not }K_2-K_1$$

For the Snapshot: $10-5.10=\$4.90$ loss per share, or $\$490$ per box, on a trade believed riskless.

#### Asymmetric costs and the correct conclusion
| Friction | Effect on the short box |
|---|---|
| Assignment and exercise fees | Paid when the *counterparty* chooses |
| Financing spread | Borrow at $r+\text{spread}$ to fund $K_2$ |
| Stock borrow | Fee and recall risk after call assignment |
| Margin | One 100-share assignment needs $100K_2=\$6{,}000$ against $\$510$ collected |
| Four bid–ask spreads | Can exceed the whole edge |

$$V^{\text{Amer}}_{\text{box}}\ \text{is not pinned to}\ (K_2-K_1)e^{-rT}:\qquad\text{here } 5.26>4.93$$

> **Desk rule:** use European-style, cash-settled index options for box financing. With American options, "the box looks rich" is usually just the early-exercise premium.

---

### 10.4 Gamma vs. Theta: Straddles and Calendar Spreads

#### Deriving the delta-hedged P&L
Buy a straddle at implied volatility $\sigma_i$ for $V(S,t)$, where $V$ satisfies the BSM equation **at $\sigma_i$**. Hedge by shorting $\Delta=\partial V/\partial S$ shares and finance at $r$ (no dividends). The stock actually follows $dS=\mu S\,dt+\sigma_rS\,dW$.

1. **Itô's lemma** (using the *realized* volatility): $dV=\Theta\,dt+\Delta\,dS+\tfrac12\Gamma S^2\sigma_r^2\,dt$.
2. **Hedged P&L net of financing:** $d\Pi=dV-\Delta\,dS-r(V-\Delta S)\,dt=\left[\Theta+\tfrac12\Gamma S^2\sigma_r^2-r(V-\Delta S)\right]dt$. The drift $\mu$ and $dW$ have vanished.
3. **BSM equation at $\sigma_i$:** $\Theta+\tfrac12\sigma_i^2S^2\Gamma+rS\Delta-rV=0\;\Rightarrow\;\Theta-r(V-\Delta S)=-\tfrac12\sigma_i^2S^2\Gamma$.
4. **Substitute:**

$$\boxed{d\Pi=\tfrac12\,\Gamma S^2\left(\sigma_{\text{realized}}^2-\sigma_{\text{implied}}^2\right)dt}$$

Accumulated to maturity: $\Pi_T=\int_0^Te^{r(T-t)}\tfrac12\Gamma_tS_t^2(\sigma_r^2-\sigma_i^2)\,dt$, with $\Gamma_t$ evaluated at $\sigma_i$.

**Interpretation**
- **Gamma is what you receive; theta is the rent.** Over a short interval, P&L $\approx\tfrac12\Gamma[(\Delta S)^2-\sigma_i^2S^2\Delta t]$. The break-even move is one implied standard deviation: for $S=60$, $\sigma_i=25\%$, about $60\times0.25/\sqrt{252}=\$0.94$ a day.
- **Path matters.** The variance gap is weighted by $\Gamma S^2$, which is large near the strike and small away from it. You can be right on volatility and earn little if the stock drifts away from $K$. The sign is guaranteed only if realized volatility stays on one side of implied throughout.

**Monte Carlo check** (reference straddle, premium $\$8.43$, 40,000 paths, 252 hedges over 6 months):

| Realized vol | Mean hedged P&L | Mean of the formula | Std. dev. of P&L |
|---:|---:|---:|---:|
| 20% | −1.69 | −1.69 | 0.68 |
| 25% | 0.00 | 0.00 | 0.47 |
| 30% | +1.70 | +1.70 | 0.89 |

At $\sigma_r=\sigma_i$ the mean is zero; the remaining dispersion comes from discrete hedging.

**Buy-and-hold vs. hedged**

| | Unhedged straddle | Delta-hedged straddle |
|---|---|---|
| Needs | $\lvert S_T-K\rvert>$ premium | $\sigma_r>\sigma_i$, gamma-weighted |
| Sensitive to | One number, $S_T$ | The entire path |
| Expected P&L in BSM, $\sigma_r=\sigma_i$ | Depends on drift $\mu$ | Zero, any $\mu$ |
| Main costs | Two option spreads | Plus continuous stock trading |

This is Hull's Snapshot in quantitative form: the market's belief is $\sigma_i$. You make money by being right that $\sigma_r$ differs from it.

#### Calendar spreads: term-structure trades
Greeks of the neutral call calendar (reference market, $K=60$; vega per 1.00 change in volatility, theta per year):

| | Short 3-month call | Long 6-month call | **Net** |
|---|---:|---:|---:|
| Delta | −0.565 | +0.591 | **+0.026** |
| Gamma | −0.0525 | +0.0366 | **−0.0159** |
| Vega | −11.81 | +16.48 | **+4.67** |
| Theta | +7.43 | −5.65 | **+1.79** |

- Near the strike, $\Gamma\propto1/\sqrt T$ and $\text{vega}\propto\sqrt T$. The front option dominates gamma and theta; the back option dominates vega.
- The position is therefore **short gamma, long theta, long vega**. It wants *quiet spot now, higher implied volatility later*. A long straddle is long both gamma and vega, so a calendar separates the two.

**Forward variance.** Total variance adds over time, so the two implied volatilities define

$$\sigma_{\text{fwd}}^2=\frac{\sigma_2^2T_2-\sigma_1^2T_1}{T_2-T_1}$$

A calendar buys variance over $[0,T_2]$ and sells it over $[0,T_1]$, leaving a position in $[T_1,T_2]$.

*Example:* an earnings date inflates 3-month volatility to $40\%$ while 6-month trades at $30\%$. Then $\sigma_{\text{fwd}}^2=(0.09\times0.5-0.16\times0.25)/0.25=0.02$, so $\sigma_{\text{fwd}}=14.1\%$. If you think post-event volatility will be $25\%$, the calendar is attractive even though the 6-month option "looks expensive" in isolation.

> **How "pure" is it?** Calling a calendar a *pure* vega or forward-variance trade is a useful first approximation, not an identity. (i) Net vega of $+4.67$ assumes a *parallel* shift; if front volatility rises by much more than back volatility, the spread **loses**. (ii) Exposure is local to $K$: once $S$ leaves the strike, all the Greeks fade. (iii) It retains short gamma until $T_1$. A clean forward-variance trade uses variance swaps at two maturities. No-arbitrage requires total variance not to fall with maturity (at fixed forward moneyness), i.e. $\sigma_{\text{fwd}}^2\ge0$.

---

### 10.5 Risk Reversals, Collars & Skew Trading

**Definitions** (25$\Delta$ options, same expiry):

$$\text{RR}_{25}=\sigma_{25C}-\sigma_{25P},\qquad \text{BF}_{25}=\tfrac12(\sigma_{25C}+\sigma_{25P})-\sigma_{\text{ATM}}$$

$$\sigma_{25C}=\sigma_{\text{ATM}}+\text{BF}_{25}+\tfrac12\text{RR}_{25},\qquad\sigma_{25P}=\sigma_{\text{ATM}}+\text{BF}_{25}-\tfrac12\text{RR}_{25}$$

- **ATM = level, RR = slope (skewness), BF = curvature (kurtosis).**
- **Risk reversal trade:** long the OTM call, short the OTM put (or the reverse).
- **Collar:** long stock + long put $K_1$ + short call $K_2$: stock plus a *short* risk reversal. Payoff $\min(\max(S_T,K_1),K_2)$, i.e. a bull spread plus a bond.

| $S_T$ | Stock | Long put $K_1$ | Short call $K_2$ | Collar |
|---|---:|---:|---:|---:|
| $\le K_1$ | $S_T$ | $K_1-S_T$ | $0$ | $K_1$ |
| $K_1$ to $K_2$ | $S_T$ | $0$ | $0$ | $S_T$ |
| $\ge K_2$ | $S_T$ | $0$ | $-(S_T-K_2)$ | $K_2$ |

```text
Collar payoff with 25-delta strikes 93.02 and 106.49

  106.49 |                                  ***************************
         |                     *************
         |*********************
         |
         |
         |
         |
         |
         |
         |
         |
         |
       0 |-------------------------------------------------------------
          ^                   ^                   ^                   ^
          80                93.02              106.49                120   (stock price)
```

**Illustrative quotes** (hypothetical; $S=100$, 3 months, $r=q=0$):

| | ATM | $\text{RR}_{25}$ | $\text{BF}_{25}$ | $\sigma_{25C}$ | $\sigma_{25P}$ |
|---|---:|---:|---:|---:|---:|
| Equity index | 20% | −6% | 0.5% | 17.5% | 23.5% |
| FX pair | 10% | −0.5% | 0.25% | 10.0% | 10.5% |

For the index, the 25$\Delta$ strikes are $106.49$ (call) and $93.02$ (put).

| | With skew | Flat 20% volatility |
|---|---:|---:|
| Put bought at 93.02 | 1.86 | 1.32 |
| Call sold at 106.49 | 1.25 | 1.66 |
| **Net collar cost** | **+0.61** | **−0.34** |

Skew turns a collar that would *pay* $\$0.34$ into one that *costs* $\$0.61$. Collar buyers are paying for crash protection and selling cheap upside.

| | Equity index skew | FX smile |
|---|---|---|
| Shape | Downward-sloping; $\text{RR}<0$ persistently | More symmetric; both wings above ATM |
| Causes | Crash fear, put demand from hedgers, leverage effect | Jumps and stochastic volatility in *either* direction |
| RR behaviour | Almost always negative | Sign varies by pair and over time |

**Trading the shape**
- **RR trade (skewness):** a delta-hedged long risk reversal has roughly zero vega and gamma at inception, but its gamma and vega change sign as spot moves: long them near the call strike, short near the put strike. It profits if skew becomes less negative or if spot and volatility are less negatively correlated than implied.
- **25$\Delta$ butterfly (kurtosis):** long the 25$\Delta$ strangle, short the ATM straddle, usually **vega-weighted**. It is long *volatility of volatility*. **Beware the name:** this *volatility* butterfly is **long the wings**, the opposite of the long butterfly in §5.1, which is long the body.

---

## 11. Complete Worked Solutions to All Practice Questions (12.1–12.21)

*All numbers were checked in Python. Profits ignore discounting, per Hull's convention.*

---

### Question 12.1
**Problem:** 3-month calls with strikes $\$15$, $\$17.50$, $\$20$ cost $\$4$, $\$2$, $\$0.50$. Create a butterfly spread and tabulate its profit.

**Solution:**
Buy one $15$ call, buy one $20$ call, sell two $17.50$ calls. Cost $=4+0.50-2(2)=\mathbf{\$0.50}$.

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $S_T\le15$ | $0$ | $-0.50$ |
| $15<S_T\le17.5$ | $S_T-15$ | $S_T-15.50$ |
| $17.5<S_T<20$ | $20-S_T$ | $19.50-S_T$ |
| $S_T\ge20$ | $0$ | $-0.50$ |

**Max profit $\$2.00$** at $S_T=17.50$; **max loss $\$0.50$**; **breakevens $\$15.50$ and $\$19.50$**.

---

### Question 12.2
**Problem:** A $50$-strike call costs $\$2$; a $45$-strike put costs $\$3$. Create a strangle and describe the profit pattern.

**Solution:** Buy both. Cost $=\mathbf{\$5}$.

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $S_T\le45$ | $45-S_T$ | $40-S_T$ |
| $45<S_T<50$ | $0$ | $-5$ |
| $S_T\ge50$ | $S_T-50$ | $S_T-55$ |

Profit if $S_T<\$40$ or $S_T>\$55$; maximum loss $\$5$ anywhere between the strikes. Diagram: §7.4.

---

### Question 12.3
**Problem:** Use put–call parity to relate the initial investment for a bull spread using calls to one using puts.

**Solution:** With $D$ the PV of dividends:

$$c_1+K_1e^{-rT}+D=p_1+S_0,\qquad c_2+K_2e^{-rT}+D=p_2+S_0$$

Subtract the second from the first ($S_0$ and $D$ cancel):

$$\boxed{c_1-c_2=(p_1-p_2)+(K_2-K_1)e^{-rT}}$$

The call spread's initial investment exceeds the put spread's by $(K_2-K_1)e^{-rT}$. Since $p_1-p_2<0$, the put version is a net *receipt*. The call version's payoff is also higher by $K_2-K_1$ in every state, so the two are economically equivalent. Under Hull's no-discounting convention the put version's profit is lower by $(K_2-K_1)(1-e^{-rT})$ in every state, which is simply the interest earned on the call version's larger outlay.

---

### Question 12.4
**Problem:** How can an aggressive bear spread be created using puts?

**Solution:** Use two puts that are both well **out of the money**: buy the higher strike $K_2$, sell the lower strike $K_1$, with $K_1<K_2<S_0$. Both are cheap, so the net cost is small. The spread most likely expires worthless, but if the stock falls below $K_1$ it pays $K_2-K_1$, a large multiple of the cost. It mirrors the "type 1" bull spread.

*Example (reference market, $S_0=60$):* the 55/50 put spread costs $1.60-0.57=\$1.03$ to make up to $\$5$. The ITM 70/65 put spread costs $9.80-6.25=\$3.55$ for the same maximum payoff: conservative.

---

### Question 12.5
**Problem:** Puts with strikes $\$30$ and $\$35$ cost $\$4$ and $\$7$. Create (a) a bull spread and (b) a bear spread; tabulate payoff and profit.

**Solution:**
- **(a) Bull:** buy the $30$ put, sell the $35$ put. **Credit $=7-4=\$3$.**
- **(b) Bear:** sell the $30$ put, buy the $35$ put. **Cost $=\$3$.**

| $S_T$ | Bull payoff | Bull profit | Bear payoff | Bear profit |
|---|---:|---:|---:|---:|
| $S_T\ge35$ | $0$ | $+3$ | $0$ | $-3$ |
| $30<S_T<35$ | $S_T-35$ | $S_T-32$ | $35-S_T$ | $32-S_T$ |
| $S_T\le30$ | $-5$ | $-2$ | $5$ | $+2$ |

Both break even at $\$32$. The profits sum to zero: they are opposite sides of one trade.

---

### Question 12.6
**Problem:** Use put–call parity to show that a European put butterfly and call butterfly cost the same.

**Solution:** For $i=1,2,3$: $c_i=p_i+S_0-D-K_ie^{-rT}$. Then

$$c_1-2c_2+c_3=(p_1-2p_2+p_3)+(S_0-D)(1-2+1)-(K_1-2K_2+K_3)e^{-rT}$$

The stock term vanishes. The strike term vanishes because $K_2=\tfrac12(K_1+K_3)$. Hence

$$\boxed{c_1-2c_2+c_3=p_1-2p_2+p_3}$$

*Edge case:* for a **broken-wing** butterfly, $K_1-2K_2+K_3\ne0$, and the costs differ by that amount's present value.

---

### Question 12.7
**Problem:** A $\$60$ call costs $\$6$ and the $\$60$ put costs $\$4$. Tabulate the straddle profit. For what prices is there a loss?

**Solution:** Cost $=\mathbf{\$10}$.

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $S_T\le60$ | $60-S_T$ | $50-S_T$ |
| $S_T>60$ | $S_T-60$ | $S_T-70$ |

**Loss when $\$50<S_T<\$70$**, with maximum loss $\$10$ at $S_T=60$.

---

### Question 12.8
**Problem:** Tabulate the payoff from a bull spread created with puts at strikes $K_1<K_2$.

**Solution:** Long $p(K_1)$, short $p(K_2)$:

| $S_T$ | Long put $K_1$ | Short put $K_2$ | Total payoff |
|---|---:|---:|---:|
| $S_T\ge K_2$ | $0$ | $0$ | $0$ |
| $K_1<S_T<K_2$ | $0$ | $-(K_2-S_T)$ | $-(K_2-S_T)$ |
| $S_T\le K_1$ | $K_1-S_T$ | $-(K_2-S_T)$ | $-(K_2-K_1)$ |

The payoff is never positive; the gain comes from the up-front credit $p(K_2)-p(K_1)$.

---

### Question 12.9
**Problem:** An investor expects a big jump but does not know the direction. Identify six strategies and explain the differences.

**Solution:**

| Strategy | Position | Gain if there is a big move | Loss if there is not | Distinguishing feature |
|---|---|---|---|---|
| **Long straddle** | +c(K), +p(K) | Large, unlimited up | Full premium | Symmetric; profits from the smallest move of the long-premium trades |
| **Long strangle** | +p(K₁), +c(K₂) | Large, unlimited up | Smaller premium | Cheaper; needs a larger move |
| **Strip** | +c, +2p | Large; double on the downside | Larger premium | Leans bearish |
| **Strap** | +2c, +p | Large; double on the upside | Larger premium | Leans bullish |
| **Reverse calendar** | +option T₁, −option T₂ | Small, limited | Moderate at T₁ | Needs the move *before* $T_1$; exposed if held open later |
| **Reverse butterfly** | −1, +2, −1 | Small, limited (the credit) | Limited | Bounded on both sides |

The first four have limited losses and large potential gains. The last two have limited gains. **None works on average if the jump is already priced in** (Snapshot 12.2).

---

### Question 12.10
**Problem:** How can a forward contract with a given delivery price and date be created from options?

**Solution:** Take delivery price $K$ and delivery date $T$. **Long forward = long European call + short European put**, both with strike $K$ and maturity $T$:

$$(S_T-K)^+-(K-S_T)^+=S_T-K\quad\text{for every }S_T$$

A **short forward** is the reverse: long put + short call. The cost is $c-p=S_0-D-Ke^{-rT}=(F_0-K)e^{-rT}$, which is zero exactly when $K=F_0$.

---

### Question 12.11
**Problem:** "A box spread comprises four options. Two can be combined to create a long forward position and two to create a short forward position." Explain.

**Solution:** Regroup the long box by strike instead of by type:

- Long $c(K_1)$ + short $p(K_1)$ = **long forward** at $K_1$: pays $S_T-K_1$.
- Short $c(K_2)$ + long $p(K_2)$ = **short forward** at $K_2$: pays $K_2-S_T$.

$$(S_T-K_1)+(K_2-S_T)=K_2-K_1$$

You are committed to buy at $K_1$ and sell at $K_2$, so stock risk cancels. Values confirm it: $(F_0-K_1)e^{-rT}+(K_2-F_0)e^{-rT}=(K_2-K_1)e^{-rT}$.

---

### Question 12.12
**Problem:** What is the result if the put strike is higher than the call strike in a strangle?

**Solution:** Let the call strike be $K_1$ and the put strike $K_2>K_1$ (a "guts" strangle, both options ITM between the strikes):

| $S_T$ | Call $K_1$ | Put $K_2$ | Payoff |
|---|---:|---:|---:|
| $S_T\le K_1$ | $0$ | $K_2-S_T$ | $K_2-S_T$ |
| $K_1<S_T<K_2$ | $S_T-K_1$ | $K_2-S_T$ | $K_2-K_1$ |
| $S_T\ge K_2$ | $S_T-K_1$ | $0$ | $S_T-K_1$ |

The payoff is an ordinary strangle's **plus a constant $K_2-K_1$**. By parity it also costs $(K_2-K_1)e^{-rT}$ more. The **profit pattern has the same shape**; ignoring discounting it differs only by the interest on the extra outlay.

*Check (reference market, 55/65):* guts cost $c(55)+p(65)=7.96+6.25=14.21$; ordinary strangle $p(55)+c(65)=1.60+2.86=4.46$. Difference $9.75=10e^{-0.025}$ ✓.

---

### Question 12.13
**Problem:** Currency at $\$0.64$; 1-year butterfly with strikes $0.60,0.65,0.70$; US rate $5\%$, foreign rate $4\%$, volatility $15\%$. Find the cost with calls; show it is the same with puts.

**Solution:** Use the Garman–Kohlhagen formula (BSM with $q=r_f=4\%$):

$$c=S_0e^{-r_fT}N(d_1)-Ke^{-rT}N(d_2),\qquad d_{1,2}=\frac{\ln(S_0/K)+(r-r_f\pm\sigma^2/2)T}{\sigma\sqrt T}$$

| Strike | Position | Call price | Put price |
|---:|---:|---:|---:|
| 0.60 | +1 | 0.0618 | 0.0176 |
| 0.65 | −2 | 0.0352 | 0.0386 |
| 0.70 | +1 | 0.0181 | 0.0690 |
| **Cost** | | **0.0095** | **0.0095** |

Unrounded, both equal $\mathbf{\$0.009484}$ per unit of foreign currency (they agree to 15 decimals). Maximum payoff is $\$0.05$ at $S_T=0.65$. *(Computed from the exact formula in Python in place of DerivaGem.)*

---

### Question 12.14
**Problem:** Index with $q=1\%$, $\sigma=20\%$, $r=4\%$. How long must a PPN like Example 12.1 last to be profitable for the bank?

**Solution:** Per $\$1{,}000$, find the smallest $T$ with $c(T)<1{,}000(1-e^{-0.04T})$, where $c$ is an ATM call.

| $T$ (years) | Call cost | Funds available | Margin |
|---:|---:|---:|---:|
| 5 | 231.40 | 181.27 | −50.13 |
| 10 | 333.39 | 329.68 | −3.71 |
| **10.35** | 339.08 | 339.08 | **0** |
| 11 | 349.09 | 355.96 | +6.87 |
| 15 | 400.89 | 451.19 | +50.30 |
| 20 | 446.43 | 550.67 | +104.24 |

**The note must last more than about 10.4 years** (root: $T=10.35$). Equivalently, this is when $1{,}000(1-e^{-0.01T})$ first exceeds the ATM put price. A real bank also needs to cover costs and a margin, so it would go longer.

---

### Question 12.15
**Problem:** Explain why, with zero dividends, the PPN cannot be profitable for the bank however long it lasts.

**Solution:** The bank needs $c<S_0-S_0e^{-rT}$ for an ATM call ($K=S_0$). But the no-arbitrage lower bound (equation 11.4) for a non-dividend-paying asset is

$$c\ge S_0-Ke^{-rT}=S_0-S_0e^{-rT}$$

So the option always costs at least the available funds. By parity the shortfall is exactly the ATM put price, $c-S_0(1-e^{-rT})=p>0$. The note gives the investor the full asset return *plus* a free floor, and the bank would be giving away the put. It approaches break-even as $T\to\infty$ (with $r>0$) but never gets there.

---

### Question 12.16
**Problem:** Sell a 6-month $25$ put for $\$2.15$; buy a 6-month $29$ put for $\$4.75$. Find the initial investment and the payoff at $S_T=23,28,33$.

**Solution:** Initial investment $=4.75-2.15=\mathbf{\$2.60}$.

| $S_T$ | Long 29 put | Short 25 put | **Total payoff** | Profit |
|---:|---:|---:|---:|---:|
| (a) 23 | 6 | −2 | **\$4** | +1.40 |
| (b) 28 | 1 | 0 | **\$1** | −1.60 |
| (c) 33 | 0 | 0 | **\$0** | −2.60 |

Breakeven: $29-2.60=\$26.40$.

---

### Question 12.17
**Problem:** Sell a $50$ call for $\$3$ and a $40$ put for $\$4$. For what prices does the trader profit?

**Solution:** Credit $=\mathbf{\$7}$.

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $S_T\le40$ | $-(40-S_T)$ | $S_T-33$ |
| $40<S_T<50$ | $0$ | $+7$ |
| $S_T\ge50$ | $-(S_T-50)$ | $57-S_T$ |

**Profit when $\$33<S_T<\$57$.** The loss above $\$57$ is unlimited.

---

### Question 12.18
**Problem:** Puts with strikes $55,60,65$ cost $3,5,8$. Create a butterfly, tabulate the profit, and find the loss range.

**Solution:** Buy the $55$ and $65$ puts, sell two $60$ puts. Cost $=3+8-2(5)=\mathbf{\$1}$.

| $S_T$ | Payoff | Profit |
|---|---:|---:|
| $S_T\le55$ | $0$ | $-1$ |
| $55<S_T\le60$ | $S_T-55$ | $S_T-56$ |
| $60<S_T<65$ | $65-S_T$ | $64-S_T$ |
| $S_T\ge65$ | $0$ | $-1$ |

**Loss when $S_T<\$56$ or $S_T>\$64$.** Maximum profit $\$4$ at $S_T=60$.

---

### Question 12.19
**Problem:** Diagonal spread: long a call $(K_2,T_2)$, short a call $(K_1,T_1)$, $T_2>T_1$. Draw the profit at $T_1$ for (a) $K_2>K_1$ and (b) $K_2<K_1$.

**Solution:** Profit at $T_1$ is $c(S;K_2,T_2-T_1)-(S-K_1)^+-\text{cost}$. The tails (no dividends) are:

- $S\to0$: both options are worthless → profit $\to-\text{cost}$.
- $S\to\infty$: long call $\approx S-K_2e^{-r(T_2-T_1)}$ → profit $\to K_1-K_2e^{-r(T_2-T_1)}-\text{cost}$.

In both cases the peak is at $S=K_1$, where the short call just expires worthless.

**(a) $K_2>K_1$** (reference market: short 3-month $60$ call at $3.359$, long 6-month $65$ call at $2.856$; **credit $0.503$**):

```text
Case (a): K1 = 60, K2 = 65

    1.94 |                          **
         |                        **  *
         |                   *****     *
         |*******************           *
       0 |-------------------------------*-----------------------------
         |                                *
         |                                 **
         |                                   *
         |                                    **
         |                                      ***
         |                                         ***
         |                                            ******
   -3.65 |                                                  ***********
          ^                          ^     ^                          ^
          40                        60    65                         85   (stock price)
```

Small gain ($+0.50$) at low prices, peak $+1.94$ at $60$, breakeven near $63.2$, and a loss approaching $-3.69$ at high prices. It resembles a **bear call spread** with a calendar bump. (With other parameters the initial cash flow can be a debit, making the left tail a loss.)

**(b) $K_2<K_1$** (short 3-month $60$ call, long 6-month $55$ call at $7.956$; **debit $4.596$**):

```text
Case (b): K1 = 60, K2 = 55

    1.95 |                           **
         |                          *  *************
         |                         *                *******************
         |                        *
       0 |-----------------------*-------------------------------------
         |                      *
         |                    **
         |                   *
         |                 **
         |               **
         |             **
         |         ****
   -4.58 |*********
          ^                   ^      ^                                ^
          40                 55     60                               85   (stock price)
```

Loss of $-4.60$ at low prices, peak $+1.95$ at $60$, breakeven near $57.4$, and $+1.09$ at high prices. It resembles a **bull call spread** with a calendar bump.

---

### Question 12.20
**Problem:** Draw profit vs. $S_T$ for (a) 1 share, short 1 call; (b) 2 shares, short 1 call; (c) 1 share, short 2 calls; (d) 1 share, short 4 calls. The strike equals the current price.

**Solution:** With $S_0=K$, $n$ shares and $m$ short calls at price $c$:

$$\text{Profit}=n(S_T-K)-m(S_T-K)^++mc$$

The slope is $n$ below $K$ and $n-m$ above it, and the profit at $K$ is $mc$. Plots use $K=60$, $c=4.96$.

| Portfolio | Slope below $K$ | Slope above $K$ | Profit at $K$ | Breakeven(s) | Max profit | Upside risk |
|---|---:|---:|---:|---|---|---|
| (a) $n=1,m=1$ | 1 | 0 | $c$ | $K-c=55.04$ | $c$ | None |
| (b) $n=2,m=1$ | 2 | 1 | $c$ | $K-c/2=57.52$ | Unlimited | None |
| (c) $n=1,m=2$ | 1 | −1 | $2c$ | $K\pm2c=50.08,\ 69.92$ | $2c$ | **Unlimited loss** |
| (d) $n=1,m=4$ | 1 | −3 | $4c$ | $K-4c=40.16$; $K+\tfrac43c=66.61$ | $4c$ | **Unlimited, 3× speed** |

```text
(a) One share, short one call: a short put

    4.96 |                             ********************************
         |                           **
         |                        ***
       0 |----------------------**-------------------------------------
         |                   ***
         |                 **
         |              ***
         |            **
         |         ***
         |       **
         |    ***
         |  **
  -15.04 |**
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

```text
(b) Two shares, short one call

   24.96 |                                                         ****
         |                                                 ********
         |                                          *******
         |                                  ********
         |                             *****
       0 |-------------------------****--------------------------------
         |                     ****
         |                 ****
         |              ***
         |          ****
         |      ****
         |  ****
  -35.04 |**
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

```text
(c) One share, short two calls: a short straddle

    9.92 |                             ***
         |                           **   **
         |                        ***       ***
         |                      **             **
         |                   ***                 ***
         |                 **                       **
       0 |--------------***---------------------------***--------------
         |            **                                 **
         |         ***                                     ***
         |       **                                           **
         |    ***                                               ***
         |  **                                                     **
  -10.08 |**                                                         **
          ^                             ^                             ^
          40                           60                            80   (stock price)
```

```text
(d) One share, short four calls

   19.84 |                              ****
         |                       *******    ***
         |                *******              **
         |         *******                       **
       0 |---******--------------------------------**------------------
         |***                                        ***
         |                                              **
         |                                                **
         |                                                  ***
         |                                                     **
         |                                                       **
         |                                                         **
  -40.16 |                                                           **
          ^                                ^                          ^
          36                              60                         80   (stock price)
```

**Insight:** (a) = short put; (b) = long share + short put; (c) = short straddle (by parity, 1 share − 2 calls = −1 call − 1 put + cash); (d) = short straddle + 2 extra short calls. Extra premium income is bought with accelerating upside risk.

---

### Question 12.21
**Problem:** $S_0=\$32$, no dividends, $\sigma=30\%$, $r=5\%$. Use DerivaGem to cost six positions, and tabulate profit against final stock price, ignoring discounting.

> **Method note:** DerivaGem was not used. The calculation is replicated with the **exact Black–Scholes–Merton formulas in Python**, which DerivaGem's European analytic model also implements.

$$c=S_0N(d_1)-Ke^{-rT}N(d_2),\quad p=Ke^{-rT}N(-d_2)-S_0N(-d_1),\quad d_1=\frac{\ln(S_0/K)+(r+\sigma^2/2)T}{\sigma\sqrt T},\quad d_2=d_1-\sigma\sqrt T$$

| Strike | Call, 6m | Put, 6m | Call, 1y | Put, 1y |
|---:|---:|---:|---:|---:|
| 25 | 7.8967 | 0.2794 | 8.9176 | 0.6984 |
| 30 | 4.1837 | 1.4430 | 5.5982 | 2.1351 |
| 35 | 1.8534 | 3.9892 | 3.2797 | 4.5728 |

**(a) Bull call spread 25/30, 6 months.** Cost $=7.8967-4.1837=\mathbf{\$3.71}$.

| $S_T$ | Profit |
|---|---:|
| $S_T\le25$ | $-3.71$ |
| $25<S_T<30$ | $S_T-28.71$ |
| $S_T\ge30$ | $+1.29$ |

**(b) Bear put spread 25/30, 6 months.** Cost $=1.4430-0.2794=\mathbf{\$1.16}$.

| $S_T$ | Profit |
|---|---:|
| $S_T\le25$ | $+3.84$ |
| $25<S_T<30$ | $28.84-S_T$ |
| $S_T\ge30$ | $-1.16$ |

*Consistency:* (a) + (b) is a box: $3.7130+1.1636=4.8765=5e^{-0.05\times0.5}$ ✓.

**(c) Butterfly with calls 25/30/35, 1 year.** Cost $=8.9176-2(5.5982)+3.2797=\mathbf{\$1.00}$.

| $S_T$ | Profit |
|---|---:|
| $S_T\le25$ | $-1.00$ |
| $25<S_T\le30$ | $S_T-26.00$ |
| $30<S_T<35$ | $34.00-S_T$ |
| $S_T\ge35$ | $-1.00$ |

**(d) Butterfly with puts 25/30/35, 1 year.** Cost $=0.6984-2(2.1351)+4.5728=\mathbf{\$1.00}$. Unrounded, both are $1.00091$: identical, as Q12.6 proves. **The profit table is the same as in (c).**

**(e) Straddle, $K=30$, 6 months.** Cost $=4.1837+1.4430=\mathbf{\$5.63}$.

| $S_T$ | Profit |
|---|---:|
| $S_T\le30$ | $24.37-S_T$ |
| $S_T>30$ | $S_T-35.63$ |

Breakevens $\$24.37$, $\$35.63$; maximum loss $\$5.63$ at $S_T=30$.

**(f) Strangle, put 25 and call 35, 6 months.** Cost $=0.2794+1.8534=\mathbf{\$2.13}$.

| $S_T$ | Profit |
|---|---:|
| $S_T\le25$ | $22.87-S_T$ |
| $25<S_T<35$ | $-2.13$ |
| $S_T\ge35$ | $S_T-37.13$ |

**Profit at selected prices**

| $S_T$ | (a) Bull | (b) Bear | (c),(d) Butterfly | (e) Straddle | (f) Strangle |
|---:|---:|---:|---:|---:|---:|
| 15 | −3.71 | +3.84 | −1.00 | +9.37 | +7.87 |
| 20 | −3.71 | +3.84 | −1.00 | +4.37 | +2.87 |
| 25 | −3.71 | +3.84 | −1.00 | −0.63 | −2.13 |
| 28 | −0.71 | +0.84 | +2.00 | −3.63 | −2.13 |
| 30 | +1.29 | −1.16 | +4.00 | −5.63 | −2.13 |
| 32 | +1.29 | −1.16 | +2.00 | −3.63 | −2.13 |
| 35 | +1.29 | −1.16 | −1.00 | −0.63 | −2.13 |
| 40 | +1.29 | −1.16 | −1.00 | +4.37 | +2.87 |
| 45 | +1.29 | −1.16 | −1.00 | +9.37 | +7.87 |

**Reading the results:** the bull spread is ITM at $S_0=32$, so it is a conservative "type 3" spread: it risks $\$3.71$ to make $\$1.29$ and profits if the stock merely stays above $\$28.71$. The strangle risks far less than the straddle but needs a move beyond $\$22.87$ or $\$37.13$.

---

## 12. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 13 (Binomial Trees)**, make sure you can do all of these without notes:

1. **PPNs:** derive $\Pi_{\text{bank}}=N(1-e^{-qT})-p$; explain why *higher* dividends help the issuer, why zero dividends rule the product out, and four ways to repair an infeasible note.
2. **Stock + option:** match each part of Figure 12.1 to its single-option equivalent using $p+S_0=c+Ke^{-rT}+D$.
3. **Slope method:** sketch any strategy from its kinks and read off max gain, max loss and breakevens.
4. **Bull/bear spreads:** explain why the debit and credit versions differ only by a loan of $(K_2-K_1)e^{-rT}$.
5. **Boxes:** compute the implied rate; explain with formulas why early assignment breaks the American box (interest on $K_2$; dividends on the short stock) and why the worst-case payout is $2(K_2-K_1)$.
6. **Butterflies and iron structures:** prove that call and put costs are equal; convert a debit butterfly into a credit iron butterfly.
7. **Calendars and diagonals:** derive both tail values at $T_1$; explain short gamma / long theta / long vega; compute a forward volatility.
8. **Straddles and strangles:** state Hull's lesson (*different from the market, and right*) and derive $\tfrac12\Gamma S^2(\sigma_r^2-\sigma_i^2)\,dt$.
9. **Spanning:** prove Breeden–Litzenberger and Carr–Madan; obtain the $1/K^2$ variance-swap strip.
10. **Skew:** reconstruct $\sigma_{25C},\sigma_{25P}$ from ATM, RR and BF; explain why skew makes equity collars costly.

> **One-sentence synthesis:** every strategy in this chapter is a choice of $g(S_T)$; the options market prices it as $e^{-rT}\mathbb E^{\mathbb Q}[g(S_T)]$, and your expected profit depends on how your distribution differs from $\mathbb Q$.
