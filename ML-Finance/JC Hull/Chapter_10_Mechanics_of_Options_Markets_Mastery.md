# Chapter 10: Mechanics of Options Markets — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 10 (pp. 227–246)

> **Chapter Thesis:** An option is a *right without an obligation* for the holder and an *obligation without a right* for the writer. That asymmetry drives everything in this chapter: the holder pays up front and owes nothing more, so only writers post margin; contract terms must be adjusted when a split would shift value between the two sides; a clearing corporation must stand behind the writers; and tax rules have to decide when a contingent gain becomes real.

**Conventions used here**
- As in Hull, profit $=$ final payoff $-$ initial cost, **ignoring the time value of money**.
- $S_0$ = current price, $S_T$ = price at expiration, $K$ = strike, $T$ = maturity, $c, p$ = European call and put prices, $C, P$ = American.
- **"Practice note"** boxes flag where market rules have changed since the book, or where the book simplifies. For exam questions, use Hull's version.

---

## Table of Contents

1. [Big Picture: Options vs. Forwards and Futures](#1-big-picture-options-vs-forwards-and-futures)
2. [Section 10.1 — Types of Options](#2-section-101--types-of-options)
3. [Section 10.2 — Option Positions](#3-section-102--option-positions)
4. [Section 10.3 — Underlying Assets](#4-section-103--underlying-assets)
5. [Section 10.4 — Specification of Stock Options](#5-section-104--specification-of-stock-options)
6. [Section 10.5 — Trading](#6-section-105--trading)
7. [Section 10.6 — Trading Costs](#7-section-106--trading-costs)
8. [Section 10.7 — Margin Requirements](#8-section-107--margin-requirements)
9. [Section 10.8 — The Options Clearing Corporation](#9-section-108--the-options-clearing-corporation)
10. [Section 10.9 — Regulation](#10-section-109--regulation)
11. [Section 10.10 — Taxation](#11-section-1010--taxation)
12. [Section 10.11 — Warrants, Employee Stock Options, and Convertibles](#12-section-1011--warrants-employee-stock-options-and-convertibles)
13. [Section 10.12 — Over-the-Counter Options Markets](#13-section-1012--over-the-counter-options-markets)
14. [Advanced Extensions](#14-advanced-extensions)
15. [Complete Worked Solutions to All Practice Questions (10.1–10.22)](#15-complete-worked-solutions-to-all-practice-questions-1011022)
16. [Python Verification Script](#16-python-verification-script)
17. [Mastery Checklist & Common Traps](#17-mastery-checklist--common-traps)
18. [Sources for the Practice Notes](#18-sources-for-the-practice-notes)

---

## 1. Big Picture: Options vs. Forwards and Futures

| Feature | Forward / Futures | Option (holder) | Option (writer) |
|---|---|---|---|
| Commitment | Both sides obligated | Right, no obligation | Obligation if exercised |
| Up-front cash | None, apart from margin/collateral | **Pays the premium** | **Receives the premium** |
| Margin | Both sides | None if paid in full | Required |
| Payoff shape | Linear | Convex (kinked) | Concave |
| Worst case | Large loss on either side | Premium lost | Unlimited (call); $K - p$ (put) |

This chapter is mainly about stock options. Currency and index options return in Chapter 17, futures options in Chapter 18.

---

## 2. Section 10.1 — Types of Options

### 2.1 Core Definitions
- **Call option:** the right to **buy** an asset by a certain date for a certain price.
- **Put option:** the right to **sell** an asset by a certain date for a certain price.
- **Expiration date (maturity):** the date specified in the contract.
- **Strike price (exercise price), $K$:** the price specified in the contract.
- **American option:** can be exercised at any time up to expiration.
- **European option:** can be exercised only on the expiration date.

The American/European label has nothing to do with geography. Most exchange-traded options are American. European options are easier to analyze, and properties of American options are often deduced from their European counterparts.

### 2.2 Long Call Example (Figure 10.1)
An investor buys a European call on 100 shares: $K = \$100$, $S_0 = \$98$, $T = 4$ months, price $\$5$ per share. Initial investment: $100 \times \$5 = \$500$.

```
Figure 10.1: long call, K = 100, premium = 5 (profit per share)
Profit ($)
    25 |                                                           **
  22.5 |                                                         **
    20 |                                                      ***
  17.5 |                                                    **
    15 |                                                 ***
  12.5 |                                               **
    10 |                                            ***
   7.5 |                                          **
     5 |                                       ***
   2.5 |                                     **
     0 |----------------------------------***------------------------  S_T
  -2.5 |                                **
    -5 |********************************
       ++--------------+--------------+--------------+--------------+
        70             85             100            115            130
```

| $S_T$ | Exercise? | Payoff/share | Profit/share | Profit/contract |
|---:|:---:|---:|---:|---:|
| 90 | No | 0 | −5 | −\$500 |
| 100 | Indifferent | 0 | −5 | −\$500 |
| **102** | **Yes** | 2 | **−3** | −\$300 |
| 105 | Yes | 5 | 0 | \$0 |
| 115 | Yes | 15 | +10 | **+\$1,000** |
| 120 | Yes | 20 | +15 | +\$1,500 |

**The $S_T = \$102$ lesson.** Exercising still produces an overall loss of $\$3$, but *not* exercising loses $\$5$. The premium is a **sunk cost** and has no place in the exercise decision:

$$\text{Exercise a call at expiration} \iff S_T > K \qquad\text{(not } S_T > K + c)$$

The two thresholds answer different questions: $K$ is the *exercise* threshold, $K + c$ the *break-even* threshold.

### 2.3 Long Put Example (Figure 10.2)
An investor buys a European put on 100 shares: $K = \$70$, $S_0 = \$65$, $T = 3$ months, price $\$7$. Initial investment: $\$700$.

```
Figure 10.2: long put, K = 70, premium = 7 (profit per share)
Profit ($)
    13 |*
    12 | **
    11 |   *
    10 |    **
     9 |      *
     8 |       **
     7 |         *
     6 |          **
     5 |            *
     4 |             **
     3 |               *
     2 |                **
     1 |                  *
     0 |-------------------**----------------------------------------  S_T
    -1 |                     *
    -2 |                      **
    -3 |                        *
    -4 |                         **
    -5 |                           *
    -6 |                            **
    -7 |                              *******************************
       ++--------------+--------------+--------------+--------------+
        50             60             70             80             90
```

- **$S_T = \$55$:** buy 100 shares at $\$55$, sell them at $\$70$ under the put. Gain $\$15$ per share $= \$1{,}500$; net profit $\$1{,}500 - \$700 = \mathbf{\$800}$.
- **$S_T > \$70$:** the put expires worthless and the investor loses $\$700$.
- **Break-even:** $K - p = 70 - 7 = \$63$.
- **Maximum profit:** at $S_T = 0$, $\$63$ per share. Unlike a call's, a put's upside is bounded.

### 2.4 Early Exercise
Because exchange-traded stock options are usually American, these investors would not have to wait until expiration. Chapter 11 shows when exercising early is optimal: never for a call on a non-dividend-paying stock, sometimes for puts and for calls just before an ex-dividend date (see Section 14.3 below).

### 2.5 Intrinsic Value, Time Value and Moneyness
*(Hull introduces these terms in Section 10.4 under "Terminology"; they are collected here because they apply to every option.)*

| | Call | Put |
|---|:---:|:---:|
| **In the money (ITM)** | $S > K$ | $S < K$ |
| **At the money (ATM)** | $S = K$ | $S = K$ |
| **Out of the money (OTM)** | $S < K$ | $S > K$ |
| **Intrinsic value** | $\max(S-K, 0)$ | $\max(K-S, 0)$ |

$$\boxed{\text{Option value} = \text{Intrinsic value} + \text{Time value}}$$

- **Intrinsic value** is what the option would be worth if there were no time to maturity, so the exercise decision had to be made now.
- **Time value** is the excess over intrinsic value.
- An ITM American option must be worth **at least** its intrinsic value, because it can be exercised immediately. So an American option's time value is never negative. A deep ITM *European* put can trade below $K - S$, because the holder must wait to receive $K$.
- Time value is normally largest near the money, where the exercise decision is most uncertain. Question 10.19 shows this in Apple option data.

---

## 3. Section 10.2 — Option Positions

Every contract has two sides. The **long** has bought the option. The **short** has sold, or **written**, it: the writer receives cash up front but has potential liabilities later.

### 3.1 The Four Positions

| Position | Payoff at $T$ | Profit at $T$ | Max gain | Max loss | Break-even |
|---|---|---|---|---|---|
| **Long call** | $\max(S_T-K,0)$ | $\max(S_T-K,0)-c$ | Unlimited | $c$ | $K+c$ |
| **Short call** | $-\max(S_T-K,0)=\min(K-S_T,0)$ | $c-\max(S_T-K,0)$ | $c$ | **Unlimited** | $K+c$ |
| **Long put** | $\max(K-S_T,0)$ | $\max(K-S_T,0)-p$ | $K-p$ | $p$ | $K-p$ |
| **Short put** | $-\max(K-S_T,0)=\min(S_T-K,0)$ | $p-\max(K-S_T,0)$ | $p$ | $K-p$ | $K-p$ |

**Payoff vs. profit.** Payoff excludes the initial cost, so it is never negative for a holder. Profit includes it.

### 3.2 Writers' Profit (Figures 10.3 and 10.4)

```
Figure 10.3: short call, K = 100, premium = 5 (profit per share)
Profit ($)
     5 |********************************
   2.5 |                                **
     0 |----------------------------------***------------------------  S_T
  -2.5 |                                     **
    -5 |                                       ***
  -7.5 |                                          **
   -10 |                                            ***
 -12.5 |                                               **
   -15 |                                                 ***
 -17.5 |                                                    **
   -20 |                                                      ***
 -22.5 |                                                         **
   -25 |                                                           **
       ++--------------+--------------+--------------+--------------+
        70             85             100            115            130
```

```
Figure 10.4: short put, K = 70, premium = 7 (profit per share)
Profit ($)
     7 |                              *******************************
     6 |                            **
     5 |                           *
     4 |                         **
     3 |                        *
     2 |                      **
     1 |                     *
     0 |-------------------**----------------------------------------  S_T
    -1 |                  *
    -2 |                **
    -3 |               *
    -4 |             **
    -5 |            *
    -6 |          **
    -7 |         *
    -8 |       **
    -9 |      *
   -10 |    **
   -11 |   *
   -12 | **
   -13 |*
       ++--------------+--------------+--------------+--------------+
        50             60             70             80             90
```

### 3.3 Payoff Shapes (Figure 10.5)

```
 (a) Long call     (b) Short call    (c) Long put      (d) Short put
          /        ______             \                       ______
         /               \             \                     /
 _______/                 \             \_______            /
        K               K                K                 K
```

### 3.4 Zero-Sum Property
For each contract, before transaction costs:

$$\text{Profit}_{\text{long}} + \text{Profit}_{\text{short}} = 0 \quad\text{for every } S_T$$

| $S_T$ (Figure 10.1 call) | Long profit | Short profit | Sum |
|---:|---:|---:|---:|
| 90 | −5 | +5 | 0 |
| 105 | 0 | 0 | 0 |
| 120 | +15 | −15 | 0 |

Two caveats:
1. Commissions and spreads make trading slightly negative-sum for investors as a group.
2. Zero-sum in dollars does not mean zero-sum in *welfare*. A hedger may gladly pay for insurance that has a negative expected profit.

### 3.5 Two Identities Worth Memorizing
- **Long call $-$ long put $=$ long forward:** $\max(S_T-K,0)-\max(K-S_T,0)=S_T-K$. This underlies Questions 10.3 and 10.8, and put–call parity in Chapter 11.
- **A short put is not the opposite of a call.** The opposite of a long call is a *short call*. Long calls and short puts are both bullish, which is why position limits put them on the same side of the market.

---

## 4. Section 10.3 — Underlying Assets

| Type | Where / how traded | One contract | Exercise style | Settlement |
|---|---|---|---|---|
| **Stock options** | CBOE, NYSE Euronext, ISE, Boston Options Exchange; several thousand stocks | 100 shares | American | Shares |
| **ETP options** | CBOE; ETFs such as the SPDR S&P 500 ETF, and other exchange-traded products | 100 shares | Normally American | ETP shares |
| **Currency options** | Mostly OTC; some on NASDAQ OMX | 10,000 units of foreign currency (**1,000,000 for yen**) | European (NASDAQ OMX) | U.S. dollars |
| **Index options** | CBOE: SPX, OEX, NDX, DJX; also OTC | Usually $100\times$ index | Mostly European; **OEX is American** | **Always cash** |
| **Futures options** | Exchange that trades the futures | One futures contract | Usually American | Futures position plus cash |

### 4.1 Reading a Quote
Quotes are **per unit of the underlying**, so multiply by the contract size:
- Stock option quoted at $\$5.00$ costs $100 \times 5 = \$500$.
- Index option quoted at $30$ costs $100 \times 30 = \$3{,}000$.

### 4.2 ETPs
Exchange-traded products are listed and traded like a company's shares and designed to replicate a market's performance, often by tracking a benchmark index. They are sometimes called exchange-traded vehicles (ETVs). The most common type is the exchange-traded fund (ETF). Others track commodities or currencies.

### 4.3 Index Option Settlement — Worked Example
One index call contract, $K = 980$, exercised when the index is $992$. The writer pays the holder

$$(992 - 980) \times 100 = \mathbf{\$1{,}200}$$

No portfolio of 500 stocks changes hands.

### 4.4 Futures Options
A futures option normally expires shortly before trading ends in the underlying futures. On exercise, with futures price $F$:
- Call holder's gain: $F - K$
- Put holder's gain: $K - F$

---

## 5. Section 10.4 — Specification of Stock Options

The exchange specifies the expiration date, the strike price, what happens when dividends are declared, and how large a position investors can hold.

### 5.1 Expiration Dates
- A stock option is described by its expiration **month**. A "January call on IBM" expires in January.
- The precise date is the **third Friday** of the expiration month.
- Trading takes place every business day, 8:30 a.m. to 3:00 p.m. Chicago time, until expiration.

**The three cycles**

| Cycle | Months |
|---|---|
| January | Jan, Apr, Jul, Oct |
| February | Feb, May, Aug, Nov |
| March | Mar, Jun, Sep, Dec |

**The rule for which months trade**
1. *Before* this month's expiration: the **current month, the following month, and the next two months in the cycle**.
2. *After* this month's expiration: the **next month, the next-but-one month, and the next two months of the cycle**.

Months already counted are not counted twice. For the January cycle:

| Date | Expirations trading |
|---|---|
| Beginning of January | Jan, Feb, **Apr, Jul** |
| End of January | Feb, Mar, **Apr, Jul** |
| Beginning of May | May, Jun, **Jul, Oct** |

- **Weeklys** expire on Fridays other than the third Friday.
- **LEAPS** (long-term equity anticipation securities) have expirations up to 39 months ahead, always the third Friday of a **January**.

### 5.2 Strike Prices

| Stock price | Typical spacing |
|---|---|
| \$5 to \$25 | \$2.50 |
| \$25 to \$200 | \$5 |
| Above \$200 | \$10 |

Splits and stock dividends can create nonstandard strikes. *Practice note: actively traded names now often have much finer spacing, such as \$1.*

### 5.3 Option Class vs. Option Series
- **Option class:** all options of the same type on a stock. IBM calls are one class; IBM puts are another.
- **Option series:** all options of a class with the same expiration *and* strike, for example IBM 160 October 2021 calls.
- With 4 expirations and 5 strikes, calls and puts give $4 \times 5 \times 2 = \mathbf{40}$ contracts, in 2 classes.

### 5.4 FLEX Options
FLEX options, on equities and equity indices, let traders agree on **nonstandard terms**: a different strike, a different expiration, or European instead of American exercise (or vice versa). They are the exchanges' attempt to win business back from the OTC market while keeping OCC clearing. A minimum size applies (e.g., 100 contracts).

### 5.5 Dividends and Stock Splits
**Principle:** adjustments aim to leave the positions of *both* writer and holder unchanged by a corporate event that creates no value.

#### (a) Cash dividends
- Early OTC options were **dividend protected**: the strike was cut by the dividend on the ex-dividend day.
- Exchange-traded options are **not usually adjusted** for cash dividends. An unadjusted dividend therefore hurts call holders and helps put holders.
- **Exception (Hull):** when a dividend **greater than 10%** of the stock price is declared, an OCC committee can decide to adjust, typically by **reducing the strike by the dividend**.

> **Practice note — the 10% rule has been replaced.** OCC now asks whether the dividend is *ordinary* (paid under a policy or practice of paying on a quarterly or other regular basis) rather than how large it is. Non-ordinary cash dividends are generally adjusted for if worth at least **\$12.50 per contract** (\$0.125 per share on 100 shares). Under Hull's rule a \$1 special dividend on a \$100 stock leaves options untouched; under the current rule it generally triggers an adjustment.

#### (b) Stock splits
An $n$-for-$m$ split replaces every $m$ shares with $n$. All else equal:

$$S \to \frac{m}{n}S, \qquad K \to \frac{m}{n}K, \qquad \text{shares per contract} \to \frac{n}{m}\times\text{shares}$$

**Why both changes are needed.** With $Q$ shares per contract, the payoff is unchanged:
$$\frac{n}{m}Q\,\max\!\left(\frac{m}{n}S_T-\frac{m}{n}K,\,0\right)=Q\max(S_T-K,0)$$
The **aggregate exercise price** $Q \times K$ is invariant, which gives a quick check.

**Example 10.1.** Call on 100 shares at $\$30$; 2-for-1 split. New terms: **200 shares at \$15**. Check: $100 \times 30 = 200 \times 15 = \$3{,}000$. ✓

#### (c) Stock dividends
A stock dividend is a split in disguise. A dividend of fraction $d$ means shares multiply by $1+d$:

$$K \to \frac{K}{1+d}, \qquad Q \to Q(1+d)$$

- A 20% stock dividend is a 6-for-5 split; the price should fall to $5/6$ of its previous value.
- **Example 10.2.** Put on 100 shares at $\$15$; 25% stock dividend $=$ 5-for-4 split. New terms: **125 shares at \$12**. Check: $100 \times 15 = 125 \times 12 = \$1{,}500$. ✓

#### (d) Rights issues
Calculate the theoretical price of the rights and reduce the strike by that amount.

#### Summary

| Event | New strike | New shares per contract |
|---|---|---|
| $n$-for-$m$ split | $Km/n$ | $Qn/m$ |
| Stock dividend $d$ | $K/(1+d)$ | $Q(1+d)$ |
| Ordinary cash dividend | $K$ | $Q$ |
| Large/special cash dividend (if adjusted) | $K-D$ | $Q$ |
| Rights issue | $K-$ theoretical rights value | $Q$ |

> **Practice note — whole-number splits.** For a 2-for-1 split, OCC normally doubles the *number of contracts* and keeps 100 shares each: one 100-share \$30 call becomes two 100-share \$15 calls. This is economically identical to Hull's description. For splits such as 3-for-2, the shares per contract change (to 150).

#### Case study: Microsoft's \$3 dividend, 2004
On July 20, 2004, Microsoft announced a special $\$3$ dividend with its stock at about $\$28$. That is $3/28 = 10.7\%$ of the price, above the 10% threshold, and an OCC panel decided the same day to adjust. Two different fixes were used for one event:

| | Exchange-traded options | Microsoft employee options (Question 10.22) |
|---|---|---|
| Strike | $K-3$ | $K\times\dfrac{P-3}{P}$ |
| Number of shares | Unchanged | $\times\dfrac{P}{P-3}$ |
| At $P=28$, $K=28$ | $K=25$, 100 shares | $K=25$, 112 shares per 100 |

They are **not** equivalent. Using Black–Scholes–Merton with illustrative inputs of $\sigma = 30\%$, $r = 3\%$, $T = 1$:

| Original strike | Value before (100 shares, $S=28$) | Employee method (112 shares, $S=25$) | Strike-minus-\$3 (100 shares, $S=25$) | No adjustment (100 shares, $S=25$) |
|---:|---:|---:|---:|---:|
| 28 | \$371.93 | **\$371.93** | \$332.08 | \$214.24 |

The ratio method preserves value exactly. Cutting only the strike preserves *intrinsic* value but leaves the option on a smaller-dollar asset, so some time value is lost. The proof is in Question 10.22.

*(Date check: Hull gives November 17, 2004 as the ex-dividend date. Contemporary exchange circulars show November 17 as the **record** date and **November 15** as the ex-date. The analysis is unaffected.)*

### 5.6 Position Limits and Exercise Limits
- **Position limit:** the maximum number of contracts an investor can hold **on one side of the market**.
  - *Bullish side:* long calls $+$ short puts
  - *Bearish side:* short calls $+$ long puts
- **Exercise limit:** usually equals the position limit; the maximum number of contracts an individual (or group acting together) can exercise in any **five consecutive business days**.
- **Levels:** 250,000 contracts for the largest, most frequently traded stocks; 200,000, 75,000, 50,000 or 25,000 for smaller capitalizations.

**Worked example.** Limit 250,000. A fund holds 150,000 long calls and 120,000 short puts. These are on the *same* side, so the total is 270,000 and the fund is **20,000 over**. If instead it held 150,000 long calls and 120,000 *long* puts, those are opposite sides, neither exceeds the limit, and it complies.

The aim is to stop any one investor unduly influencing the market. Hull notes that whether the limits are really necessary is controversial.

---

## 6. Section 10.5 — Trading

Trading has moved from pits to electronic systems. The ISE launched the first all-electronic U.S. equity options market in May 2000. Over 95% of CBOE orders are handled electronically; the rest are mostly large or complex institutional orders needing traders' skills.

### 6.1 Market Makers
A market maker quotes both a **bid** (the price at which they will buy) and an **ask** or offer (the price at which they will sell), without knowing which side the inquirer wants.
- They **add liquidity**: orders can always be executed at some price without delay.
- They profit from the **bid–ask spread** and hedge their risk using the methods of Chapter 19.

The exchange caps the spread. Hull's illustrative limits:

| Option price | Maximum spread | Spread as % of price |
|---|---:|---|
| Below \$0.50 | \$0.25 | At least 50% |
| \$0.50 to \$10 | \$0.50 | 5% to 100% |
| \$10 to \$20 | \$0.75 | 3.75% to 7.5% |
| Above \$20 | \$1.00 | Below 5% |

The percentage cost can be severe for cheap options.

### 6.2 Order Types
Hull refers back to Section 2.8 for these. Applied to options:

| Order | Instruction | Use and hazard in options |
|---|---|---|
| **Market** | Execute immediately at the best available price | Certain fill, uncertain price; dangerous when spreads are wide |
| **Limit** | Execute only at this price or better | Price protected, fill uncertain; the sensible default for options |
| **Stop (stop-loss)** | Becomes a market order once the price touches the stop | Can be triggered by a stray quote in a thin series and filled badly |
| **Stop-limit** | Becomes a *limit* order once triggered | Avoids a bad fill but may not fill at all |
| **Fill-or-kill (FOK)** | Execute the whole order immediately or cancel it | *Immediate* and *complete* |
| **All-or-none (AON)** | Execute the whole order or nothing | *Complete* but not necessarily immediate |
| **Good-till-canceled (GTC)** | Stay open until filled or canceled | Easy to forget; day orders expire at the close |

**FOK vs. AON:** both refuse partial fills, but only FOK demands immediacy.

### 6.3 Offsetting Orders and Open Interest
A holder closes a position by issuing an offsetting order to **sell** the same options; a writer closes by **buying** the same options. **Open interest** is the number of contracts outstanding.

| Buyer is… | Seller is… | Change in open interest |
|---|---|:---:|
| Opening | Opening | **+1** |
| Opening | Closing | 0 |
| Closing | Opening | 0 |
| Closing | Closing | **−1** |

*Volume* counts trades and always rises. *Open interest* counts surviving contracts. Exercise also lowers open interest by one.

---

## 7. Section 10.6 — Trading Costs

### 7.1 Explicit Costs
Online brokers typically charge a **fixed fee plus a per-contract fee**. With Hull's example of $\$2.50$ plus $\$0.50$ per contract:

$$\text{Commission}(n) = 2.50 + 0.50n$$

| Contracts $n$ | Commission | Per contract |
|---:|---:|---:|
| 1 | \$3.00 | \$3.00 |
| 5 | \$5.00 | \$1.00 |
| 10 | \$7.50 | \$0.75 |
| 50 | \$27.50 | \$0.55 |

There is typically also an **exercise fee**, and an **assignment fee** for a short who is assigned.

### 7.2 The Hidden Cost: the Bid–Ask Spread
Bid $\$4.00$, ask $\$4.50$. A reasonable "fair" price is the midpoint, $\$4.25$. Buyer and seller each pay

$$\frac{4.50-4.00}{2} = \$0.25 \text{ per option} = \mathbf{\$25 \text{ per contract}}$$

### 7.3 Full Round-Trip Example
Buy and later sell 10 contracts with that quote unchanged:

| Item | Amount |
|---|---:|
| Buy at ask: $1{,}000 \times 4.50$ | −\$4,500.00 |
| Sell at bid: $1{,}000 \times 4.00$ | +\$4,000.00 |
| Commissions: $2 \times 7.50$ | −\$15.00 |
| **Net cost** | **−\$515.00** |

The spread costs $\$500$ and commissions only $\$15$. The visible fee is about 3% of the total. The midpoint must rise by $515/1{,}000 = \$0.515$, or 12.1% of $\$4.25$, just to break even.

### 7.4 Sell or Exercise?
Hull notes that it is sometimes cheaper to sell an option than to pay to exercise it. Suppose a call has intrinsic value $\$3.00$ at expiration, the option bid is $\$2.95$, and exercise plus selling the shares costs $\$20$ in fees:
- **Sell the option:** $295 - 3 = \$292$
- **Exercise and sell the shares:** $300 - 20 = \$280$

Selling wins by $\$12$ per contract.

---

## 8. Section 10.7 — Margin Requirements

Margin guarantees that a party will live up to its obligations. **No future obligation means no margin.**

| Trade | Margin needed? | Why |
|---|:---:|---|
| Buy stock or option for cash | No | No further obligation |
| Short a stock | Yes | Must buy the stock back |
| Write an option | Yes | Must perform if assigned |

### 8.1 Buying on Margin
- **Shares:** U.S. investors can borrow **up to 50%** of the price. If the loan becomes substantially more than 50% of the stock's value there is a margin call; if it is not met, the broker sells the stock.
- **Options with maturity under 9 months:** must be **paid in full**. Options already contain substantial leverage.
- **Options with maturity over 9 months:** can be bought on margin, borrowing **up to 25%** of the option value.

*Example.* A 12-month option costing $\$2{,}000$: borrow up to $\$500$, fund at least $\$1{,}500$. A 6-month option costing $\$2{,}000$: pay the full $\$2{,}000$.

### 8.2 Writing Naked Options
A **naked option** is not combined with an offsetting position in the underlying stock. With $n$ shares under option, option price $V$, and
$$\text{OTM}_{\text{call}}=\max(K-S,0), \qquad \text{OTM}_{\text{put}}=\max(S-K,0),$$

$$\boxed{M_{\text{call}} = n\Big[V + \max\big(\alpha S - \text{OTM}_{\text{call}},\; 0.10\,S\big)\Big]}$$

$$\boxed{M_{\text{put}} = n\Big[V + \max\big(\alpha S - \text{OTM}_{\text{put}},\; 0.10\,K\big)\Big]}$$

- $\alpha = \mathbf{20\%}$ for options on individual stocks
- $\alpha = \mathbf{15\%}$ for options on a **broadly based stock index**, which is usually less volatile
- The floor uses **$S$ for calls but $K$ for puts**. A put writer's exposure is capped by $K$, and a floor based on $S$ would vanish just as a falling stock made the put more dangerous.

The first test treats the writer as though the stock might move about 20% against them, with credit for the distance the option is out of the money. The second is a floor for far-OTM options.

**Example 10.3.** Four naked call contracts ($n=400$): $V=\$5$, $K=\$40$, $S=\$38$. The call is $\$2$ OTM.
1. $400 \times (5 + 0.2\times38 - 2) = 400 \times 10.6 = \$4{,}240$
2. $400 \times (5 + 0.1\times38) = 400 \times 8.8 = \$3{,}520$

**Initial margin: \$4,240.**

**If it had been a put,** it would be $\$2$ *in* the money, so nothing is deducted (no extra charge is added for being ITM either, since that is already in the price):
1. $400 \times (5 + 0.2\times38) = 400 \times 12.6 = \$5{,}040$
2. $400 \times (5 + 0.1\times40) = 400 \times 9 = \$3{,}600$

**Initial margin: \$5,040.**

The sale proceeds of $400 \times 5 = \$2{,}000$ can form part of the margin, so the call writer's own cash is $4{,}240 - 2{,}000 = \$2{,}240$.

**Index example.** One naked index call: $V = 60$, $K = 4{,}100$, index $=4{,}000$, multiplier 100.
1. $100 \times (60 + 0.15 \times 4{,}000 - 100) = 100 \times 560 = \$56{,}000$
2. $100 \times (60 + 0.10 \times 4{,}000) = 100 \times 460 = \$46{,}000$

**Margin: \$56,000.**

### 8.3 Maintenance Margin: the Daily Recalculation
Each day the calculation is repeated with the **current market price** of the option replacing the sale proceeds. Funds can be withdrawn if the requirement is below the balance; otherwise there is a margin call.

Continue Example 10.3, starting with $\$4{,}240$ in the account:

| Scenario | Test 1 | Test 2 | Requirement | Action |
|---|---:|---:|---:|---|
| $S=44$, $V=9$ (ITM) | $400(9+8.8)=7{,}120$ | $400(9+4.4)=5{,}360$ | **\$7,120** | Margin call: \$2,880 |
| $S=33$, $V=2$ (\$7 OTM) | $400(2+6.6-7)=640$ | $400(2+3.3)=2{,}120$ | **\$2,120** | May withdraw \$2,120 |

In the first row, a $\$6$ stock move turns the writer's own $\$2{,}240$ into a $\$5{,}120$ commitment. In the second, the 10% floor binds.

### 8.4 Other Strategies
The CBOE has special rules for combinations, set out in its Margin Manual.

**Covered call** (written call, shares already owned). The worst outcome is having to sell shares already owned at below market value.
- **No margin on the written option.**
- The investor can borrow $\mathbf{0.5\min(S,K)}$ on the stock, rather than $0.5S$.

*Example.* Own 100 shares at $S=\$63$ and write a $K=\$60$ call for $\$5$:
- Maximum loan: $0.5 \times 60 \times 100 = \$3{,}000$ (not $\$3{,}150$)
- Own funds: $6{,}300 - 3{,}000 - 500 = \$2{,}800$

**Other combinations** *(beyond Hull's text, from the Cboe Margin Manual)*

| Strategy | Requirement |
|---|---|
| **Debit spread** | Pay the net debit in full; no further margin |
| **Credit spread** | Lesser of the naked requirement and the spread's maximum loss |
| **Short straddle/strangle** | Greater of the short-call and short-put requirements, **plus** the option value of the other side |
| **Protective collar** (maintenance) | Lower of (10% of put strike $+$ put OTM amount) and 25% of call strike |

*Credit spread example.* $S=\$100$. Sell a $\$95$ put at $\$2.50$ and buy a $\$90$ put at $\$1.00$.
- Naked requirement on the short put: $100\times[2.50 + \max(20-5,\ 9.5)] = \$1{,}750$
- Maximum spread loss: $100\times(95-90) = \$500$
- **Requirement: \$500**, less the net credit of $\$150$, so $\$350$ of own funds. That is also the most the position can lose.

---

## 9. Section 10.8 — The Options Clearing Corporation

### 9.1 Role
The **OCC** does for options what a clearing house does for futures. It guarantees that writers will fulfill their obligations and keeps a record of all long and short positions. Through **novation**, it becomes the counterparty to both sides.

```
   Holder  <---->  Broker  <---->  OCC member  <---->  +-------+
                                                       |  OCC  |
   Writer  <---->  Broker  <---->  OCC member  <---->  +-------+
          margin          margin             margin
```

- All trades must be cleared through a **member**. A non-member broker must arrange for one to clear its trades.
- Members must hold minimum capital and contribute to a **special fund** usable if any member defaults on an option obligation.
- The option buyer's funds must be deposited with the OCC by the morning of the **next business day**.
- The margin rules above are *minimums*: a broker may require more but not less. Some do not allow retail clients to write uncovered options at all.

**Contrast with futures:** futures clearing collects margin from *both* sides, options clearing only from *writers*.

### 9.2 Exercise and Assignment

```
Holder -> Broker -> OCC member -> OCC
                                   |  RANDOM selection of a member
                                   v  with a short position in the series
                            Short's OCC member
                                   |  procedure set in advance
                                   v  (e.g., random or first-in-first-out)
                            Writer is ASSIGNED
```

| | Assigned writer must… |
|---|---|
| **Call** | **Sell** stock at $K$ |
| **Put** | **Buy** stock at $K$ |

- Two stages matter: OCC to member is **random**; member to client uses a **pre-established procedure**, commonly random or FIFO.
- Hull states that the stock transaction takes place on the third business day after the exercise order. *Practice note: U.S. equity settlement moved to two business days in September 2017 and to **one** in May 2024.*
- When an option is exercised, **open interest falls by one**.

### 9.3 At Expiration
All ITM options should be exercised unless transaction costs would wipe out the payoff. Some brokers exercise automatically when it is in the client's interest, and many exchanges have their own rules for ITM options. *Practice note: under OCC's "exercise by exception" procedure, options at least \$0.01 in the money are exercised unless contrary instructions are given.*

---

## 10. Section 10.9 — Regulation

| Body | Responsibility |
|---|---|
| **Exchanges and the OCC** | Self-regulation: rules governing traders' behavior |
| **SEC** | Options on **stocks, stock indices, currencies and bonds** (federal) |
| **CFTC** | **Options on futures** (federal) |
| **States** (notably Illinois and New York) | Actively enforce their own laws on unacceptable trading practices |

Hull's assessment is positive: options markets have shown a willingness to regulate themselves, with no major scandals or defaults by OCC members.

**Memory hook:** ask what the option delivers. If exercise leads to a *futures contract*, it is the CFTC; if to a *security or an index cash amount*, the SEC. Options on S&P 500 *futures* are therefore CFTC products, while SPX *index* options are SEC products.

---

## 11. Section 10.10 — Taxation

> Educational summary of U.S. rules, not tax advice. Hull's own recommendation is to consult a specialist.

### 11.1 General Rule
Unless the taxpayer is a professional trader, gains and losses on stock options are **capital** gains and losses. For both holder and writer, they are recognized when:
- (a) the option **expires unexercised**, or
- (b) the position is **closed out**.

If the option is **exercised**, the gain or loss is **rolled into the stock position** and recognized when that is closed.

| Exercised option | Party | Deemed transaction |
|---|---|---|
| **Call** | Long | Bought stock at $K + c$ |
| **Call** | Short | Sold stock at $K + c$ |
| **Put** | Long | Sold stock at $K - p$ |
| **Put** | Short | Bought stock at $K - p$ |

*Example.* A call with $K=\$50$ is bought for $\$4$, exercised, and the shares are later sold for $\$61$. Basis is $\$54$, so the taxable gain is $\$7$ per share, recognized **only when the shares are sold**. The stock's holding period starts at exercise, not at purchase of the option.

### 11.2 Character: Long-Term or Short-Term
- **Holder:** long-term if the option was held more than one year, otherwise short-term.
- **Writer** (Section 1234(b)): gain or loss on lapse or on a closing transaction is **short-term, however long the position was open**.
- **Section 1256 contracts:** see 11.5.

### 11.3 Wash Sale Rule
An investor buys at $\$60$, the price falls to $\$40$, and they want to sell for the tax loss and immediately repurchase. The rule stops this: a loss is **not deductible** if the stock is repurchased within **30 days before or 30 days after** the sale, a **61-day window**.

```
   |<------ 30 days ------>| SALE |<------ 30 days ------>|
   |<---------------- 61-day window --------------------->|
```

- It also applies if, in the window, the taxpayer enters into an **option or similar contract to acquire the stock**. Selling at a loss and buying a **call** triggers it.
- The rule disallows *losses* only; gains are always taxed.
- The loss is normally **deferred, not destroyed**: it is added to the replacement's basis. Buy at $\$60$, sell at $\$40$, rebuy at $\$41$ inside the window: the $\$20$ loss is disallowed and the new basis is $41+20=\$61$.

### 11.4 Constructive Sales
Before 1997, an investor could **short against the box**: short a security already owned, lock in the gain, and pay no tax until the short was closed. Since the **1997 Act**, an appreciated property is treated as *constructively sold* when the owner:
1. enters into a **short sale** of the same or substantially identical property;
2. enters into a **futures or forward** contract to deliver it; or
3. enters into positions that eliminate **substantially all of the loss *and* opportunity for gain**.

Transactions that reduce *only* the risk of loss, or *only* the opportunity for gain, should not trigger a constructive sale. So an investor who owns the stock can buy an in-the-money put without one.

| Hedge on appreciated stock | Removes downside? | Removes upside? | Constructive sale? |
|---|:---:|:---:|:---:|
| Short against the box | Yes | Yes | **Yes** |
| Forward sale | Yes | Yes | **Yes** |
| Long put | Yes | No | No |
| Covered call | Slightly | Yes | No |
| Long put $+$ short call, **same strike** | Yes | Yes | **Yes** (a synthetic forward sale) |
| Wide collar | Partly | Partly | Generally no; narrow collars are a gray area |

### 11.5 Section 1256 and the 60/40 Rule *(beyond Hull)*
**Nonequity options**, i.e. listed options that are not equity options, including broad-based index options such as SPX, are Section 1256 contracts. Two features follow:
1. **Marked to market at year-end**, so unrealized gains and losses are recognized.
2. Gains and losses are **60% long-term and 40% short-term, regardless of holding period**.

*Example.* A trader in the top bracket (37% short-term, 20% long-term; surtaxes ignored) makes $\$50{,}000$ in two weeks:

| | Stock option | Broad-based index option |
|---|---:|---:|
| Effective rate | 37% | $0.6(20\%)+0.4(37\%)=\mathbf{26.8\%}$ |
| Tax | \$18,500 | \$13,400 |
| **Saving** | | **\$5,100** |

The cost is that you cannot defer an unrealized year-end gain.

### 11.6 Business Snapshot 10.1 — Tax Planning Using Options
- **Country A:** low tax on interest and dividends, **high** tax on capital gains.
- **Country B:** high tax on interest and dividends, **low** tax on capital gains.

**Goal:** income in A, capital *gains* in B, capital *losses* in A, where they offset other gains.

**Structure:** the subsidiary in A legally owns the security. The subsidiary in B buys a call on it from A, with the strike equal to the current value.

With a current value and strike of 100 (premium ignored):

| Outcome | Option | A recognizes | B recognizes |
|---|---|---|---|
| Income paid | — | All income (low tax) ✓ | — |
| Price rises to 140 | Exercised | Sells at 100: gain 0 | **Gain of 40 (low tax)** ✓ |
| Price falls to 70 | Not exercised | **Loss of 30 (valuable)** ✓ | 0 |

The option splits one asset's return into pieces and places each where it is taxed best.

**Hull's warning:** authorities in many jurisdictions have proposed legislation to combat this use of derivatives. Before any tax-motivated trade, work out how it could be unwound after a legislative change, and at what cost. Transfer-pricing and economic-substance rules would also apply today.

---

## 12. Section 10.11 — Warrants, Employee Stock Options, and Convertibles

- **Warrants:** options issued by a financial institution or a nonfinancial corporation. For example, an institution might issue 1 million put warrants on gold, each to sell 10 ounces at $\$1{,}000$ per ounce. Corporations commonly attach call warrants on their own stock to a bond issue to make the bonds more attractive.
- **Employee stock options:** call options issued to employees to align their interests with shareholders'. Usually **at the money at issue**, and now **expensed at fair value** on the income statement (Chapter 16).
- **Convertible bonds:** bonds that can be converted into equity at certain times using a predetermined exchange ratio, i.e. a bond with an **embedded call** on the company's stock.

### 12.1 Two Differences from Exchange-Traded Options

| | Exchange-traded option | Warrant / ESO / convertible on own stock |
|---|---|---|
| Number outstanding | Varies as positions open and close | **Predetermined** by the issue |
| Who delivers shares | The short, buying **existing** shares | The **company issues new shares** |
| Strike paid to | The short | The company (convertible holders surrender the bond instead) |
| Shares outstanding | Unchanged | **Increase** |
| Company involved? | No | Yes |

**A distinction to watch.** A warrant issued by a *bank* on another company's stock or on gold creates no new shares, so there is no dilution. Only instruments issued by a company **on its own stock** dilute.

### 12.2 Dilution at Exercise
A company has $N$ shares, and $M$ warrants with strike $K$. Let $V_T$ be the value of equity plus warrants just before exercise. Exercise brings in $MK$, shared among $N+M$ shares:

$$S_{\text{post}}=\frac{V_T+MK}{N+M}$$

*Example.* $N=1$ million, $M=200{,}000$, $K=\$60$, $V_T=\$80$ million:

$$S_{\text{post}}=\frac{80{,}000{,}000+12{,}000{,}000}{1{,}200{,}000}=\$76.67$$

The warrant pays $\$16.67$, not $80-60=\$20$. How this affects *pricing*, including when no dilution adjustment should be made, is worked out in Section 14.1.

---

## 13. Section 10.12 — Over-the-Counter Options Markets

The OTC options market has grown in importance since the early 1980s and is now **larger than the exchange-traded market**. The main participants are financial institutions, corporate treasurers and fund managers. Options on **foreign exchange and interest rates** are particularly popular.

| Feature | Exchange-traded | OTC |
|---|---|---|
| Strike, maturity, size | Standardized | **Tailored** |
| Payoff | Standard calls and puts | Also **exotics** (Chapter 26) |
| Credit risk | OCC guarantee | **Writer may default**; reduced by collateral |
| Liquidity | Offset at any time | Negotiate with the dealer |
| Price transparency | Public quotes | Limited |

**Credit risk is one-sided.** Once the premium is paid, the buyer owes nothing, so only the *buyer* is exposed to default. To address this, market participants and regulators often require **collateral** (Section 2.5).

**Why tailor?** A treasurer who will receive €7.3 million on March 11 can buy a put for exactly that amount and date. Exchange contracts would leave a mismatch in size, date and strike.

---

## 14. Advanced Extensions

*Beyond Hull's Chapter 10. Statutes and exchange rules change, so treat parameters as a guide to structure and check current sources before trading.*

### 14.1 Exact Dilution Mathematics for Warrants and Convertibles

#### (a) The Galai–Schneller warrant formula
Setup: $N$ shares at price $S$; $M$ European warrants, each for one new share at $K$; no debt or dividends. Let
$$V_t = N S_t + M W_t \quad\text{(total value of equity plus warrants)}$$

**Step 1 — Exercise payoff.** From Section 12.2, the payoff per warrant is
$$S_{\text{post}}-K=\frac{V_T+MK}{N+M}-K=\frac{V_T-NK}{N+M}=\frac{N}{N+M}\left(\frac{V_T}{N}-K\right)$$

**Step 2 — Exercise condition.** This is positive exactly when $V_T/N > K$, so
$$W_T=\frac{N}{N+M}\max\!\left(\frac{V_T}{N}-K,\,0\right)$$

**Step 3 — Price.** If $V_t$ is lognormal with volatility $\sigma_V$, a warrant is $\frac{N}{N+M}$ Black–Scholes–Merton (BSM) calls on an asset worth $V_0/N$:

$$\boxed{W=\frac{N}{N+M}\;c_{\text{BSM}}\!\left(\frac{V_0}{N}=S+\frac{M}{N}W,\;K,\;r,\;\sigma_V,\;T\right)}$$

$W$ appears on both sides, so when the observable input is $S$ the equation is solved by iteration.

#### (b) Numerical example (Hull's Example 15.7)
$N=1{,}000{,}000$, stock at $\$40$ *before* the announcement, $M=200{,}000$, $K=\$60$, $T=5$, $r=3\%$, $\sigma_V=30\%$. The warrants are given away with no compensating benefit.

- Total value is unchanged by the announcement, so $V_0/N=\$40$ and $c_{\text{BSM}}(40)=\$7.04$.
- $W=\dfrac{1}{1.2}\times7.04=\mathbf{\$5.87}$; total cost $200{,}000 \times 5.87=\$1.17$ million.
- The stock falls by $\$1.17$ to $\mathbf{\$38.83}$.

**Now start from the observed price.** Suppose only $S=\$38.83$ is visible. Iterate from $W=0$:

| Iteration | $W$ |
|---:|---:|
| 1 | 5.4043 |
| 2 | 5.8298 |
| 3 | 5.8639 |
| 4 | 5.8666 |
| Limit | **5.8669** |

The fixed point recovers the same value.

#### (c) Does standard BSM overprice warrants? It depends on the inputs

| Method | Value | Error |
|---|---:|---:|
| **Correct: Galai–Schneller** | **5.867** | — |
| ① BSM on the *pre*-announcement price \$40, no dilution factor | 7.040 | **+20.0%** |
| ② BSM on the *post*-announcement price \$38.83, using $\sigma_V=30\%$ | 6.485 | +10.5% |
| ③ BSM on \$38.83, using the stock's *own* volatility (28.4%) | 5.943 | +1.3% |
| ④ BSM on \$38.83 *and* the $N/(N+M)$ factor | 5.404 | **−7.9%** |

- **Error ①** ignores dilution altogether, and overprices by exactly $M/N$.
- **Error ②** uses the wrong volatility. The warrants absorb some of the firm's risk, so the stock is *less* volatile than $V$:
$$\sigma_S=\sigma_V\,\frac{V/N}{S}\left(1-\frac{M}{N+M}\Delta\right)=0.30\times\frac{40}{38.83}\times\left(1-\frac{0.4819}{6}\right)=28.4\%$$
- **Row ③ is nearly right.** The small error remains because $\sigma_S$ is not constant.
- **Error ④ double-counts dilution.** The observed price *already* reflects it.

**Hull's position** (Business Snapshot 15.3): once the market knows about the warrants, the stock price reflects the dilution and no further adjustment is needed. That is consistent with Galai–Schneller. At maturity, the stock's price just before exercise already anticipates it, so the payoff is simply $\max(S_T-K,0)$ in terms of the *observed* stock price, with no dilution factor.

> **Rule of thumb**
> - *Contemplating* a new issue, with a price that does not reflect it → apply $N/(N+M)$.
> - Warrants *already outstanding and known* → ordinary BSM with the observed price **and the stock's own volatility**.
> - Never combine an already-diluted price with the dilution factor.

*If warrants are sold rather than given away,* the cash received joins $V$. Sold at fair value, the stock stays at $\$40$, and solving the equation with $S=40$ gives $W=\$6.39$.

#### (d) Convertible bonds
Suppose a firm's only claims are $N$ shares and zero-coupon convertibles with total face value $F$, convertible at maturity into $M$ new shares. On conversion, bondholders own the fraction
$$\lambda=\frac{M}{N+M}$$

They convert when $\lambda V_T>F$, so the payoff is $\max[\min(V_T,F),\,\lambda V_T]$, and

$$\boxed{CB_0=\underbrace{Fe^{-rT}-p(V_0,F)}_{\text{risky straight debt}}+\underbrace{\lambda\,c\!\left(V_0,\frac{F}{\lambda}\right)}_{\text{conversion option}}}$$

*Example.* $N=10$ million, $F=\$50$ million, $M=1$ million, so $\lambda=1/11$ and conversion occurs when $V_T>\$550$ million.

| $V_T$ (\$m) | Straight claim | Conversion value $\lambda V_T$ | Holders receive |
|---:|---:|---:|---|
| 40 | 40 | 3.64 | 40.00 (default) |
| 300 | 50 | 27.27 | 50.00 (redeem) |
| 550 | 50 | 50.00 | 50.00 (indifferent) |
| 700 | 50 | 63.64 | **63.64 (convert)** |

With $V_0=\$400$ million, $\sigma_V=25\%$, $r=3\%$, $T=5$: straight debt is $\$43.04$ million (the default put is worth almost nothing), the conversion option is $\frac{1}{11}\times63.65=\$5.79$ million, and the convertible is worth **\$48.82 million**.

Unlike warrants, no strike cash arrives; debt is extinguished instead. Real convertibles add issuer calls, holder puts, coupons and credit-spread dynamics, and are valued on trees or with PDEs (Chapter 27).

---

### 14.2 Portfolio Margining vs. Strategy-Based Margin

#### (a) Two philosophies

| | Strategy-based ("Reg T") | Portfolio margin (TIMS) |
|---|---|---|
| Method | Fixed formula per recognized strategy | Reprice the **whole portfolio** under stress |
| Offsets | Only those on the rulebook's list | All positions on the same underlying |
| Individual equities | 20% / 10% rule | Price moves of about **±15%** |
| Large-cap broad indices | 15% / 10% rule | About **−8% / +6%** |
| Other broad indices | 15% / 10% rule | About ±10% |
| Eligibility | Any margin account | Approved accounts with substantial minimum equity |

- "Reg T" is shorthand: the option formulas in Section 8 are actually *exchange* rules, while Regulation T governs initial credit on securities.
- **TIMS** (Theoretical Intermarket Margin System) values each position at ten equally spaced price points across the range. The requirement is the **largest loss**, subject to a per-contract minimum (commonly $\$0.375 \times$ multiplier).
- The index range is asymmetric because equity indices fall faster than they rise.
- **Do not confuse two layers.** TIMS is used for *customer* portfolio margin. For *clearing members*, the OCC uses STANS, a Monte Carlo system built on expected-shortfall-type measures.

#### (b) Worked comparison
$S=\$100$, $\sigma=25\%$, $r=3\%$, $T=3$ months, 1,000 shares or 10 contracts each. BSM prices: 95-put $=\$2.511$, 105-call $=\$3.256$. Volatility is held constant across shocks.

**Portfolio P&L by shock (\$)**

| Shock | Stock only | Covered call | **Collar** | Short strangle |
|---:|---:|---:|---:|---:|
| −15% | −15,000 | −11,998 | **−3,945** | −5,052 |
| −9% | −9,000 | −6,604 | −2,668 | −1,540 |
| −3% | −3,000 | −1,953 | −931 | +25 |
| +3% | +3,000 | +1,677 | +904 | −549 |
| +9% | +9,000 | +4,212 | +2,471 | −3,047 |
| +15% | +15,000 | +5,792 | +3,591 | **−7,007** |

*Collar: long 1,000 shares, long 95-puts, short 105-calls. Strangle: short 95-puts and 105-calls.*

**1. Collar**
- Strategy-based initial: 50% of the stock, $\$50{,}000$, plus the put paid in full.
- Strategy-based maintenance: lower of $1{,}000(9.5+5)=\$14{,}500$ and $1{,}000(26.25)=\$26{,}250$, so $\$14{,}500$.
- Portfolio margin: worst loss, **\$3,945**.

**2. Short strangle**
- Call side: $1{,}000\,[3.256+\max(20-5,\,10)]=\$18{,}256$
- Put side: $1{,}000\,[2.511+\max(20-5,\,9.5)]=\$17{,}511$
- Strategy-based: greater side plus the other premium $=18{,}256+2{,}511=\mathbf{\$20{,}767}$.
- Portfolio margin: worst loss $\$7{,}007$ on top of the $\$5{,}767$ needed to buy the options back $=\mathbf{\$12{,}774}$.

**3. Conversion** (long stock, long 100-put, short 100-call): the stress loss is **zero** at every shock, so only the minimum applies: $20\times\$37.50=\$750$.

#### (c) Why it matters
- **For:** margin tracks actual risk, and hedges are rewarded.
- **Against:**
  - *Leverage and procyclicality.* Lower margin allows larger positions, and requirements jump when markets move.
  - *Model gaps.* Price-only shocks miss volatility spikes. A short strangle loses more when implied volatility jumps along with the price.
  - *Jumps.* A single stock can gap well beyond 15% on earnings or a takeover.
  - *Concentration.* Brokers therefore add "house" charges for illiquid or oversized positions.

---

### 14.3 Pin Risk, Early Exercise and Assignment

#### (a) Pin risk
**Pin risk** is a writer's uncertainty, when the stock closes at or very near the strike, about whether and how much they will be assigned.

**Why a writer cannot simply look at the close**
- Automatic exercise is only a default. Holders can submit *contrary* instructions either way.
- The holder's decision deadline is generally **5:30 p.m. ET** on expiration day, after the 4:00 p.m. stock close. Many brokers set an earlier cutoff.
- In that gap, after-hours news can make a slightly OTM option worth exercising.
- The writer learns of the assignment only later, too late to hedge before the next session.

**How likely is it?** With $\sigma=30\%$ and the stock exactly at a $\$100$ strike one hour before the close:
$$\text{SD}\approx100\times0.30\times\sqrt{\tfrac{1}{252\times6.5}}=\$0.74, \qquad \Pr(|S_T-K|<\$0.25)\approx26\%$$

**What it costs.** A dealer is short 10 contracts of the 100-call and the stock closes at $\$100.02$. They hold 1,000 shares as a hedge, expecting full assignment. If only 4 contracts are assigned, they are left long 600 unwanted shares. A 5% weekend gap down costs about $600\times\$5=\$3{,}000$, far more than the few cents of time value they were trying to earn.

**Remedy:** buy back near-the-money shorts before the close, even at $\$0.05$. That is $\$5$ per contract to remove the risk.

*A related effect is* **pinning**: stocks with heavy open interest tend to close near a strike more often than chance suggests. One explanation is that dealers who are net *long* gamma sell as the stock rises above the strike and buy as it falls below.

#### (b) Early exercise of calls before an ex-dividend date
Exercising a call just before the stock goes ex captures the dividend. Let $K$ be the strike, $D$ the dividend, $\tau$ the time left after the ex-date, and $S$ the price just before it. Assume no further dividends and that the stock drops by $D$.

- **Exercise now:** $S-K$
- **Hold:** a call on the ex-dividend price. By put–call parity, $c=(S-D)-Ke^{-r\tau}+p$

Exercise is optimal when $S-K>(S-D)-Ke^{-r\tau}+p$, i.e.

$$\boxed{D>\underbrace{K\left(1-e^{-r\tau}\right)}_{\text{interest on the strike}}+\underbrace{p(S-D,\,K,\,\tau)}_{\text{value of the same-strike put}}}$$

In words: you gain the dividend, but give up interest on the strike and the downside protection. The common shortcut "**dividend greater than the put's value**" drops the interest term, which is small for short maturities.

**Worked example.** $S=\$50$, $r=5\%$, $\sigma=25\%$, 30 days left after the ex-date.

| | Deep ITM: $K=45$, $D=1.00$ | Near the money: $K=49$, $D=0.30$ |
|---|---:|---:|
| Interest on strike | 0.185 | 0.201 |
| Put value | 0.171 | 1.003 |
| **Threshold** | **0.356** | **1.204** |
| Exercise value $S-K$ | 5.000 | 1.000 |
| Value if held | 4.356 | 1.904 |
| **Decision** | **Exercise** | **Hold** |

#### (c) What this means for call writers
- **When assignment comes:** the day *before* the ex-date is the danger point. A quick check: if the same-strike put trades for less than the dividend, expect assignment.
- **Covered writers** lose the dividend they were counting on.
- **Spread writers and naked writers** become short the stock and **owe the dividend**, $\$100$ per contract in the first column. A spread holder can avoid this by exercising the long leg in time or closing the spread.
- **Holders who forget** hand value to writers: $5.000-4.356=\$0.644$ per share, or $\$64$ per contract, in the first example.
- **Dividend-capture trades** exploited this. Traders bought and sold large offsetting quantities of deep ITM calls just before the ex-date and exercised all their longs. Because assignment is random, they were left short some calls that other holders had failed to exercise, and kept the forgone value.

---

### 14.4 Tax Arbitrage, Straddles and Option Tax Rules

#### (a) Which section does what?

| IRC section | Subject | Key effect |
|---|---|---|
| **1091** | Wash sales | Loss disallowed and added to replacement basis |
| **1092** | Straddles | **Loss deferred** to the extent of unrecognized gain in offsetting positions |
| **1233** | Short sales | Buying a put on stock held one year or less can reset the holding period |
| **1234** | Options generally | Holder: character follows the underlying. Writer: short-term on lapse or closing |
| **1256** | Futures, nonequity options | Annual marking to market; 60/40 |
| **1259** | Constructive sales | Gain recognized immediately |

#### (b) Section 1256 vs. Section 1234

| | Section 1234 (e.g., single-stock options) | Section 1256 (e.g., SPX options) |
|---|---|---|
| When recognized | On closing or lapse; exercise rolls into the stock | On closing **and at year-end** |
| Holder's character | By holding period | 60/40 |
| Writer's character | Short-term | 60/40 |
| Best when… | Holding a long option over one year, or deferring | Trading short-term at a profit |

A long option held over a year is taxed at the full long-term rate of 20%, better than 26.8%. So 60/40 is not always preferable.

#### (c) The straddle rule
**The abuse it stops.** Buy a call and a put on the same stock. Whichever way it moves, one leg gains and the other loses. Sell the loser in December for a deduction, and let the gain run into next year.

**The rule.** A *straddle*, for tax purposes, means **offsetting positions** in actively traded personal property, a much wider category than the option strategy of the same name. A realized loss is allowed only to the extent it exceeds the **unrecognized gain** in the offsetting positions; the rest is carried forward.

$$\text{Loss allowed now}=\max(\text{Realized loss}-\text{Unrecognized gain},\,0)$$

**Worked example.** Buy one 100-strike call and one 100-strike put at $\$5$ each. By December the stock is at $\$120$, the call is worth $\$20$ and the put $\$0.10$. Sell the put:
- Realized loss: $100\times(5.00-0.10)=\$490$
- Unrecognized gain on the call: $100\times(20-5)=\$1{,}500$
- Loss allowed this year: $\max(490-1{,}500,\,0)=\mathbf{\$0}$. All $\$490$ is deferred.

If the put loss were $\$490$ but the call's unrecognized gain only $\$200$, then $\$290$ would be allowed and $\$200$ deferred.

**Related consequences**
- Holding periods can be suspended while the straddle is open.
- Interest and carrying costs may have to be capitalized rather than deducted.
- **Qualified covered calls** (generally more than 30 days to expiration and not deep in the money) are exempt. The exemption is lost if the position is part of a larger straddle, for example after adding a put.
- Straddles made up *entirely* of Section 1256 contracts are exempt: marking to market already removes the deferral.

#### (d) Constructive sales: the escape route and its limits
A constructive sale is disregarded if **all** of these hold:
1. the hedge is closed on or before the **30th day after year-end**;
2. the taxpayer then holds the appreciated position for **60 days** after closing; and
3. the risk of loss is **not reduced** at any time during those 60 days.

*Example.* Stock bought at $\$20$ is now $\$100$. Shorting an equal number of shares triggers a constructive sale and an $\$80$ gain now. Buying a $\$95$ put does not, because the upside remains. Buying the 100-put and selling the 100-call does: the payoff is locked at $\$100$, which is a synthetic short forward plus stock.

#### (e) How the rules fit together
Each closes a gap that put–call parity would otherwise leave open. Options can replicate a short sale, a forward or a repurchase, so a tax code that looks only at legal *form* can be arbitraged by synthetic positions. Sections 1091, 1092 and 1259 all extend the treatment to **economically equivalent** ones.

---

## 15. Complete Worked Solutions to All Practice Questions (10.1–10.22)

*Numerical answers are checked by the script in Section 16. Question statements are condensed.*

---

### Question 10.1
**Problem:** An investor buys a European put for $\$3$; $S_0=\$42$, $K=\$40$. When is there a profit? When is it exercised? Draw the profit diagram.

**Solution:**
- **Exercised** if $S_T<\$40$.
- **Profit** if $40-S_T-3>0$, i.e. $\mathbf{S_T<\$37}$.
- Between $\$37$ and $\$40$ the option is exercised but the investor still makes a net loss, smaller than the $\$3$ premium.
- Maximum gain $\$37$ (at $S_T=0$); maximum loss $\$3$.

```
Q10.1: long put, K = 40, premium = 3
Profit ($)
    12 |**
    11 |  **
    10 |    **
     9 |      **
     8 |        **
     7 |          **
     6 |            **
     5 |              **
     4 |                **
     3 |                  **
     2 |                    **
     1 |                      **
     0 |------------------------*------------------------------------  S_T
    -1 |                         **
    -2 |                           **
    -3 |                             ********************************
       ++--------------+--------------+--------------+--------------+
        25             32.5           40             47.5           55
```

---

### Question 10.2
**Problem:** An investor sells a European call for $\$4$; $S_0=\$47$, $K=\$50$. When is there a profit? When is it exercised? Draw the profit diagram.

**Solution:**
- **Exercised** (by the holder) if $S_T>\$50$.
- **Profit** if $4-\max(S_T-50,0)>0$, i.e. $\mathbf{S_T<\$54}$.
- Between $\$50$ and $\$54$ the option is exercised against the investor, who still makes a net profit.
- Maximum gain $\$4$; loss unlimited.

```
Q10.2: short call, K = 50, premium = 4
Profit ($)
     4 |********************************
     2 |                                ***
     0 |-----------------------------------***-----------------------  S_T
    -2 |                                      ***
    -4 |                                         ***
    -6 |                                            ***
    -8 |                                               ***
   -10 |                                                  ***
   -12 |                                                     ***
   -14 |                                                        ***
   -16 |                                                           **
       ++--------------+--------------+--------------+--------------+
        30             40             50             60             70
```

---

### Question 10.3
**Problem:** An investor sells a European call with strike $K$ and maturity $T$, and buys a put with the same strike and maturity. Describe the position.

**Solution:**
$$-\max(S_T-K,0)+\max(K-S_T,0)=K-S_T$$

| | Short call | Long put | Total |
|---|---:|---:|---:|
| $S_T>K$ | $K-S_T$ | $0$ | $K-S_T$ |
| $S_T\le K$ | $0$ | $K-S_T$ | $K-S_T$ |

This is a **short forward contract with delivery price $K$**. The investor sells the asset for $K$ in every state: by assignment if the price is high, by exercise if it is low. If $K$ equals the current forward price, the call and put are worth the same and the position costs nothing (Question 10.8).

---

### Question 10.4
**Problem:** A 2-for-1 split is declared. How do terms change for a call with strike $\$60$?

**Solution:**
- Strike: $60\times\tfrac12=\mathbf{\$30}$
- Shares per contract: $100\times2=\mathbf{200}$
- Check: $100\times60=200\times30=\$6{,}000$ ✓

The holder now has the right to buy 200 shares at $\$30$.

---

### Question 10.5
**Problem:** "Employee stock options are different from regular exchange-traded call options because they can affect the capital structure of the company." Explain.

**Solution:**
- **Employee options:** on exercise, the company **issues new shares** and receives the strike price. Shares outstanding and equity both increase, so the capital structure changes, and existing shareholders are diluted because the shares are sold below market value.
- **Exchange-traded calls:** the short buys *existing* shares in the market and delivers them. The company is not involved, and its capital structure does not change.

---

### Question 10.6
**Problem:** A European call with strike $\$100$ costs $\$5$. When does the holder profit? When is it exercised? Draw the diagram.

**Solution:**
- **Exercised** if $S_T>\$100$.
- **Profit** if $S_T-100-5>0$, i.e. $\mathbf{S_T>\$105}$.
- For $100<S_T<105$ the holder exercises but makes a net loss, recovering part of the premium.

```
Q10.6: long call, K = 100, premium = 5
Profit ($)
    15 |                                                           **
  12.5 |                                                       ****
    10 |                                                   ****
   7.5 |                                               ****
     5 |                                            ***
   2.5 |                                        ****
     0 |------------------------------------****---------------------  S_T
  -2.5 |                                ****
    -5 |********************************
       ++--------------+--------------+--------------+--------------+
        80             90             100            110            120
```

---

### Question 10.7
**Problem:** A European put with strike $\$60$ costs $\$8$. When does the **seller** profit? When is it exercised? Draw the diagram.

**Solution:**
- **Exercised** (by the holder) if $S_T<\$60$.
- **Seller profits** if $8-\max(60-S_T,0)>0$, i.e. $\mathbf{S_T>\$52}$.
- For $52<S_T<60$ the option is exercised but the seller still makes a net profit.
- Maximum gain $\$8$; maximum loss $\$52$ (at $S_T=0$).

```
Q10.7: short put, K = 60, premium = 8
Profit ($)
     8 |                             ********************************
     6 |                          ***
     4 |                       ***
     2 |                    ***
     0 |-----------------***-----------------------------------------  S_T
    -2 |              ***
    -4 |           ***
    -6 |        ***
    -8 |     ***
   -10 |  ***
   -12 |**
       ++--------------+--------------+--------------+--------------+
        40             50             60             70             80
```

---

### Question 10.8
**Problem:** Show that a new long forward plus a long European put, with strike equal to the forward price $F_0$ and the same maturity, is worth the same as a European call with that strike and maturity. Deduce that the put and call have equal value.

**Solution:**

**Step 1 — Payoffs at $T$.**

| | Long forward | Long put ($K=F_0$) | Portfolio | Long call ($K=F_0$) |
|---|---:|---:|---:|---:|
| $S_T>F_0$ | $S_T-F_0$ | $0$ | $S_T-F_0$ | $S_T-F_0$ |
| $S_T\le F_0$ | $S_T-F_0$ | $F_0-S_T$ | $0$ | $0$ |

The portfolio pays $\max(S_T-F_0,0)$ in every state, exactly the call's payoff.

**Step 2 — No arbitrage.** Equal payoffs in every state, with no intermediate cash flows (both options are European), mean equal values today:
$$f_{\text{forward}}+p=c$$

**Step 3 — Deduction.** A newly entered forward is worth zero, so
$$\boxed{p=c\quad\text{when }K=F_0}$$

This is the special case of put–call parity $c-p=(F_0-K)e^{-rT}$ with $K=F_0$.

---

### Question 10.9
**Problem:** A trader buys a call with $K=\$45$ for $\$3$ and a put with $K=\$40$ for $\$4$, same maturity. Draw the profit diagram.

**Solution:** Total cost $\$7$. This is a **long strangle** (Chapter 12).

| Range | Payoff | Profit |
|---|---:|---:|
| $S_T<40$ | $40-S_T$ | $33-S_T$ |
| $40\le S_T\le45$ | $0$ | $-7$ |
| $S_T>45$ | $S_T-45$ | $S_T-52$ |

- **Break-evens:** $\mathbf{\$33}$ and $\mathbf{\$52}$. The trader profits outside this range.
- **Maximum loss:** $\$7$, anywhere between the strikes.

```
Q10.9: long strangle, strikes 40 and 45, cost = 7
Profit ($)
    16 |                                                            *
    15 |                                                           *
    14 |                                                         **
    13 |*                                                       *
    12 | *                                                     *
    11 |  **                                                  *
    10 |    *                                               **
     9 |     *                                             *
     8 |      *                                           *
     7 |       **                                        *
     6 |         *                                     **
     5 |          *                                   *
     4 |           *                                 *
     3 |            **                              *
     2 |              *                           **
     1 |               *                         *
     0 |----------------*-----------------------*--------------------  S_T
    -1 |                 **                    *
    -2 |                   *                 **
    -3 |                    *               *
    -4 |                     *             *
    -5 |                      **          *
    -6 |                        *       **
    -7 |                         *******
       ++--------------+--------------+--------------+--------------+
        20             32             44             56             68
```

---

### Question 10.10
**Problem:** Why is an American option always worth at least as much as a European option with the same terms?

**Solution:** The American holder has **every right the European holder has, plus** the right to exercise early. They can ignore the extra right and hold to maturity, which reproduces the European option exactly. An extra right cannot have negative value.

**Arbitrage argument:** if the American option were cheaper, buy it, sell the European, keep the difference, and never exercise early. The final payoffs cancel, leaving a riskless profit. Hence $C\ge c$ and $P\ge p$.

---

### Question 10.11
**Problem:** Why is an American option always worth at least its intrinsic value?

**Solution:** It can be exercised immediately to realize its intrinsic value. If it traded for less, an arbitrageur would buy and exercise at once.

*Example.* $S=\$50$, $K=\$45$, call priced at $\$4$. Buy for $\$4$, exercise, sell the stock: $50-45-4=\$1$ riskless profit. When intrinsic value is zero, the bound holds because an option can never have negative value.

---

### Question 10.12
**Problem:** Discuss the advantages and disadvantages of options and forwards for hedging a corporation's foreign exchange risk.

**Solution:**

| | Forward | Option |
|---|---|---|
| Up-front cost | None | **Premium** |
| Outcome | **Certain** rate | Worst case is capped; favorable moves are kept |
| If rates move favorably | No benefit; opportunity loss | Let it lapse and use the spot rate |
| If the exposure disappears | Obligation remains, so it becomes a speculative position | Option can lapse or be sold; loss limited to the premium |
| Budgeting | Exact | Only a floor or ceiling is known |

- **Forward:** suits an exposure that is *certain*, where the aim is to eliminate uncertainty at no initial cost.
- **Option:** suits an *uncertain* exposure (such as a contract bid), or a treasurer who wants insurance while keeping the upside.
- **Hindsight:** a forward always beats an option when the rate moves adversely, because no premium was paid. An option beats a forward only when the favorable move exceeds the premium.
- A **collar** (range forward) sits in between, reducing the premium by giving up part of the upside.

---

### Question 10.13
**Problem:** An exchange-traded call contract is on 500 shares with $K=\$40$, 4 months to maturity. How do terms change for (a) a 10% stock dividend; (b) a 10% cash dividend; (c) a 4-for-1 split?

**Solution:** Aggregate exercise price: $500\times40=\$20{,}000$.

| Event | Shares | Strike | Check |
|---|---:|---:|---:|
| **(a)** 10% stock dividend (11-for-10) | $500\times1.1=\mathbf{550}$ | $40/1.1=\mathbf{\$36.36}$ | \$20,000 ✓ |
| **(b)** 10% cash dividend | **500** | **\$40** | **No change** |
| **(c)** 4-for-1 split | $500\times4=\mathbf{2{,}000}$ | $40/4=\mathbf{\$10}$ | \$20,000 ✓ |

**On (b):** options are not normally adjusted for cash dividends. The exception in Hull requires a dividend *greater than* 10%, and exactly 10% does not qualify. *(Under OCC's current rules, a 10% dividend that was a special, non-ordinary payment would generally lead to an adjustment.)*

---

### Question 10.14
**Problem:** "If most of the call options on a stock are in the money, it is likely that the stock price has risen rapidly in the last few months." Discuss.

**Solution:** The statement is **broadly correct**. When strikes are introduced, they are set **close to the current stock price**, above and below.
- If the price then **rises rapidly**, it passes most existing strikes, and most calls are in the money.
- If it **falls rapidly**, most calls are out of the money.
- If it is **stable**, the calls are roughly evenly split.

**Qualification:** exchanges add new, higher strikes as the price rises, so a *slow* rise tends to restore the balance. That is why the statement says "rapidly". It is also an inference about likelihood, not a certainty: a few strikes listed long ago (LEAPS, for example) could produce the same pattern.

---

### Question 10.15
**Problem:** What is the effect of an unexpected cash dividend on (a) a call price and (b) a put price?

**Solution:** The stock price falls by about the dividend on the ex-dividend date, and option terms are not normally adjusted.
- **(a) The call price falls.**
- **(b) The put price rises.**

Note the word **unexpected**. An *anticipated* dividend is already in option prices, so only the surprise moves them, and it does so when *announced* rather than on the ex-date. A dividend large enough to cause a strike adjustment would have a much smaller effect.

---

### Question 10.16
**Problem:** Options are on a March, June, September, December cycle. What options trade on (a) March 1, (b) June 30, (c) August 5?

**Solution:** First ask whether this month's third Friday has passed. It always falls between the 15th and the 21st.

| Date | This month expired? | Near two months | Next two in cycle | **Trading** |
|---|:---:|---|---|---|
| (a) March 1 | No | Mar, Apr | Jun, Sep | **March, April, June, September** |
| (b) June 30 | Yes | Jul, Aug | Sep, Dec | **July, August, September, December** |
| (c) August 5 | No | Aug, Sep | Dec, Mar | **August, September, December, March** |

In (c), September is already counted as the "following month", so the next two cycle months are December and March. Longer-dated LEAPS may also trade.

---

### Question 10.17
**Problem:** Why does the market maker's bid–ask spread represent a real cost to options investors?

**Solution:** A fair price is reasonably taken as the midpoint. The investor **buys at the ask, above it**, and **sells at the bid, below it**, losing half the spread each time:
$$\text{Cost per trade}=\tfrac12(\text{Ask}-\text{Bid})$$

With a $\$4.00$–$\$4.50$ quote this is $\$0.25$ per option, or $\$25$ per contract each way and $\$50$ for a round trip. It appears on no invoice but is as real as a commission, and often much larger. It is saved only if the option is held to expiration, where there is no second trade, though exercise fees may then apply.

---

### Question 10.18
**Problem:** A U.S. investor writes five naked call contracts. Option price $\$3.50$, $K=\$60$, $S=\$57$. What is the initial margin?

**Solution:** $n=500$; the call is OTM by $60-57=\$3$.
1. $500\times(3.50+0.2\times57-3)=500\times11.90=\$5{,}950$
2. $500\times(3.50+0.1\times57)=500\times9.20=\$4{,}600$

**Initial margin: \$5,950.** The $\$1{,}750$ sale proceeds can be used toward it, so $\$4{,}200$ of additional funds is needed.

---

### Question 10.19
**Problem:** Calculate intrinsic and time values from mid-market prices for the September calls in Table 1.2 and September puts in Table 1.3 (Apple, May 21, 2020). The mid-market stock price is $\$316.00$.

**Solution:** Mid $=(\text{bid}+\text{ask})/2$; time value $=$ mid $-$ intrinsic value.

**September calls** (intrinsic value $=\max(316-K,0)$)

| $K$ | Bid | Ask | Mid | Intrinsic | **Time value** |
|---:|---:|---:|---:|---:|---:|
| 290 | 39.35 | 40.40 | 39.875 | 26.00 | **13.875** |
| 300 | 32.50 | 33.90 | 33.200 | 16.00 | **17.200** |
| 310 | 26.35 | 27.25 | 26.800 | 6.00 | **20.800** |
| 320 | 20.45 | 21.70 | 21.075 | 0.00 | **21.075** |
| 330 | 15.85 | 16.25 | 16.050 | 0.00 | **16.050** |
| 340 | 11.35 | 12.00 | 11.675 | 0.00 | **11.675** |

**September puts** (intrinsic value $=\max(K-316,0)$)

| $K$ | Bid | Ask | Mid | Intrinsic | **Time value** |
|---:|---:|---:|---:|---:|---:|
| 290 | 12.70 | 13.65 | 13.175 | 0.00 | **13.175** |
| 300 | 15.85 | 16.85 | 16.350 | 0.00 | **16.350** |
| 310 | 19.75 | 20.50 | 20.125 | 0.00 | **20.125** |
| 320 | 24.05 | 24.80 | 24.425 | 4.00 | **20.425** |
| 330 | 28.75 | 29.85 | 29.300 | 14.00 | **15.300** |
| 340 | 34.45 | 35.65 | 35.050 | 24.00 | **11.050** |

**What to notice**
- Time value **peaks near the money** (strike 320 here) and declines in both directions.
- At each strike, the call and put time values are close (13.875 vs. 13.175 at 290). This is put–call parity at work.
- The quotes in Table 1.2 imply a stock mid of $\$316.365$; the question specifies $\$316.00$.

---

### Question 10.20
**Problem:** A trader writes 5 naked put contracts on 100 shares each. Option price $\$10$, 6 months to maturity, $K=\$64$. (a) Margin if $S=\$58$? (b) If index-option rules applied? (c) If $S=\$70$? (d) If the trader is buying instead?

**Solution:** $n=500$.

**(a) $S=58$.** The put is ITM by $\$6$, so there is no OTM deduction.
1. $500\times(10+0.2\times58)=500\times21.60=\$10{,}800$
2. $500\times(10+0.1\times64)=500\times16.40=\$8{,}200$

**Margin: \$10,800.**

**(b) Index rules: 15% replaces 20%.**
1. $500\times(10+0.15\times58)=500\times18.70=\$9{,}350$
2. Unchanged at $\$8{,}200$

**Margin: \$9,350.**

**(c) $S=70$.** The put is OTM by $70-64=\$6$.
1. $500\times(10+0.2\times70-6)=500\times18=\$9{,}000$
2. $500\times(10+0.1\times64)=\$8{,}200$

**Margin: \$9,000.**

**(d) Buying.** There is **no margin requirement**: the trader has no future obligation. Because maturity is under 9 months, the full cost of $500\times10=\mathbf{\$5{,}000}$ must be **paid in cash**, with no borrowing.

---

### Question 10.21
**Problem:** "If a company does not do better than its competitors but the stock market goes up, executives do very well from their stock options. This makes no sense." Discuss, and suggest alternatives.

**Solution:**

**The criticism has merit.** A standard option pays $\max(S_T-K,0)$ with fixed $K$. A rising market lifts most stocks, so executives of a mediocre company can be richly rewarded. Equally, strong executives in a falling market may get nothing even if they beat every competitor. The option rewards **market luck** as well as **performance**.

**Alternatives**
1. **Indexed strike price.** Let the strike move with a market or industry index $I$:
$$\text{Payoff}=\max\!\left(S_T-K\frac{I_T}{I_0},\,0\right)$$
   *Example:* $K=\$50$ and the index rises 20%, so the strike becomes $\$60$. A stock reaching $\$58$ pays $\$8$ under a standard plan and **nothing** under this one. If instead the index falls 20%, the strike becomes $\$40$, and a stock at $\$45$ pays $\$5$ for outperformance.
2. **Performance vesting.** Options vest only if the company beats a peer group.
3. **Relative-performance shares.** The number of shares depends on ranking against peers.

**Arguments on the other side**
- Standard options are simple and align executives with shareholders' *absolute* wealth.
- Indexed options are worth less and are harder to value and explain. For the same cost, more must be granted.
- Accounting historically favored fixed-strike, at-the-money plans, which required no expense. Now that all options are expensed at fair value, that advantage has gone.
- Any option rewards volatility, so indexing does not remove the incentive to take risk.

---

### Question 10.22
**Problem:** On July 20, 2004, Microsoft announced a $\$3$ dividend; its stock price was about $\$28$. Employee options were adjusted, with $P$ = closing price before the ex-dividend date:
$$K^*=K\times\frac{P-3}{P},\qquad N^*=N\times\frac{P}{P-3}$$
Evaluate this adjustment.

**Solution:**

**1. The numbers.** With $P=\$28$:
$$\frac{P-3}{P}=\frac{25}{28}=0.8929,\qquad\frac{P}{P-3}=\frac{28}{25}=1.12$$
100 options at $\$28$ become 112 options at $\$25$. Aggregate exercise price: $100\times28=112\times25=\$2{,}800$ ✓

**2. Intuition.** The dividend should reduce the stock price from $P$ to $P-3$, i.e. by the factor $(P-3)/P$. The adjustment treats this **as if it were a stock split** of $P$-for-$(P-3)$, here 28-for-25. It is the same rule used for splits, and leaves holders in the same position as before.

**3. Proof that value is preserved.** Under Black–Scholes–Merton (and any model where returns do not depend on the price level), option value is *homogeneous of degree one* in $(S,K)$: $c(\lambda S,\lambda K)=\lambda\,c(S,K)$. With $\lambda=(P-3)/P$:
$$N^*\,c(P-3,\,K^*)=\frac{N}{\lambda}\,c(\lambda P,\,\lambda K)=\frac{N}{\lambda}\,\lambda\,c(P,K)=N\,c(P,K)\;\checkmark$$

This holds for **every** strike, not just at the money. With illustrative $\sigma=30\%$, $r=3\%$, $T=1$:

| $K$ | Value before | After Microsoft's adjustment | After cutting strike by \$3 only |
|---:|---:|---:|---:|
| 20 | 8.964 | **8.964** | 8.731 |
| 28 | 3.719 | **3.719** | 3.321 |
| 35 | 1.443 | **1.443** | 1.141 |

*(Values per original option.)*

**4. Evaluation.** The adjustment is **fair and theoretically sound**.
- Without it, employees would have lost value to shareholders, who received $\$3$ in cash while option holders received nothing.
- It is *better* than the usual strike-minus-dividend adjustment, which leaves holders slightly undercompensated.
- **Caveats:** it assumes the stock falls by the full $\$3$. If taxes make the drop smaller, employees gain slightly. It also assumes volatility is unchanged, although paying out cash could make the remaining business slightly more volatile.

---

## 16. Python Verification Script

Standard library only. Every assertion must pass.

```python
from math import log, sqrt, exp, erfc

Phi = lambda x: 0.5 * erfc(-x / sqrt(2))

def bsm(S, K, r, s, T, kind="c"):
    d1 = (log(S / K) + (r + s * s / 2) * T) / (s * sqrt(T))
    c = S * Phi(d1) - K * exp(-r * T) * Phi(d1 - s * sqrt(T))
    return c if kind == "c" else c - S + K * exp(-r * T)

def margin(kind, n, V, K, S, a=0.20):
    """Hull 10.7 naked-option margin: (test 1, test 2)."""
    otm, floor = (max(K - S, 0), 0.1 * S) if kind == "c" else (max(S - K, 0), 0.1 * K)
    return n * (V + a * S - otm), n * (V + floor)

def near(x, y, tol=0.006):
    assert abs(x - y) <= tol, (x, y)

def pair(x, y):
    near(x[0], y[0]); near(x[1], y[1])

# --- Example 10.3 and extensions (Sections 8.2-8.4)
pair(margin("c", 400, 5, 40, 38), (4240, 3520))
pair(margin("p", 400, 5, 40, 38), (5040, 3600))
pair(margin("c", 100, 60, 4100, 4000, 0.15), (56000, 46000))
pair(margin("c", 400, 9, 40, 44), (7120, 5360))
pair(margin("c", 400, 2, 40, 33), (640, 2120))
near(max(margin("p", 100, 2.5, 95, 100)), 1750)

# --- Splits and dividends: aggregate exercise price is invariant
for Q, K, n, m, Q2, K2 in [(100, 30, 2, 1, 200, 15), (100, 15, 5, 4, 125, 12),
                           (100, 60, 2, 1, 200, 30), (500, 40, 11, 10, 550, 36.3636),
                           (500, 40, 4, 1, 2000, 10)]:
    near(Q * n / m, Q2); near(K * m / n, K2); near(Q * K, (Q * n / m) * (K * m / n))

# --- Q10.3 / Q10.8 identities; break-evens for Q10.1, 10.2, 10.6, 10.7, 10.9
call, put = (lambda s, k: max(s - k, 0)), (lambda s, k: max(k - s, 0))
for s in range(0, 201):
    assert -call(s, 100) + put(s, 100) == 100 - s
    assert (s - 100) + put(s, 100) == call(s, 100)
assert put(37, 40) - 3 == 0 and 4 - call(54, 50) == 0 and call(105, 100) - 5 == 0
assert 8 - put(52, 60) == 0
assert all(call(s, 45) + put(s, 40) - 7 == 0 for s in (33, 52))

# --- Q10.18 and Q10.20
pair(margin("c", 500, 3.5, 60, 57), (5950, 4600))
pair(margin("p", 500, 10, 64, 58), (10800, 8200))
pair(margin("p", 500, 10, 64, 58, 0.15), (9350, 8200))
pair(margin("p", 500, 10, 64, 70), (9000, 8200))

# --- Q10.19: time values at S = 316
calls = {290: (39.35, 40.40, 13.875), 300: (32.50, 33.90, 17.200), 310: (26.35, 27.25, 20.800),
         320: (20.45, 21.70, 21.075), 330: (15.85, 16.25, 16.050), 340: (11.35, 12.00, 11.675)}
puts = {290: (12.70, 13.65, 13.175), 300: (15.85, 16.85, 16.350), 310: (19.75, 20.50, 20.125),
        320: (24.05, 24.80, 20.425), 330: (28.75, 29.85, 15.300), 340: (34.45, 35.65, 11.050)}
for table, intrinsic in ((calls, call), (puts, put)):
    for K, (b, a, tv) in table.items():
        near((b + a) / 2 - intrinsic(316, K), tv, 1e-9)

# --- Q10.22: Microsoft
for K, before, cut in ((20, 8.964, 8.731), (28, 3.719, 3.321), (35, 1.443, 1.141)):
    near(bsm(28, K, .03, .3, 1), before, 6e-4)
    near(28 / 25 * bsm(25, K * 25 / 28, .03, .3, 1), before, 6e-4)
    near(bsm(25, K - 3, .03, .3, 1), cut, 6e-4)
near(100 * bsm(25, 28, .03, .3, 1), 214.24)

# --- 14.1: warrants and convertible
W = bsm(40, 60, .03, .3, 5) / 1.2
S = 40 - 0.2 * W
near(W, 5.867, 6e-4); near(S, 38.83)
delta = Phi((log(40 / 60) + (.03 + .045) * 5) / (.3 * sqrt(5)))
sigma_s = .3 * 40 / S * (1 - delta / 6)
near(sigma_s, 0.284, 6e-4)
for value, target in ((bsm(40, 60, .03, .3, 5), 7.040), (bsm(S, 60, .03, .3, 5), 6.485),
                      (bsm(S, 60, .03, sigma_s, 5), 5.943), (bsm(S, 60, .03, .3, 5) / 1.2, 5.404)):
    near(value, target, 6e-4)
w = sold = 0
for _ in range(100):
    w = bsm(S + .2 * w, 60, .03, .3, 5) / 1.2
    sold = bsm(40 + .2 * sold, 60, .03, .3, 5) / 1.2
near(w, W, 1e-9); near(sold, 6.39)
debt = 50 * exp(-.15) - bsm(400, 50, .03, .25, 5, "p")
near(debt, 43.04); near(debt + bsm(400, 550, .03, .25, 5) / 11, 48.82)

# --- 14.2: stress P&L (x1,000 shares)
def pnl(position, shock):
    s, total = 100 * (1 + shock), 0
    for kind, K, sign in position:
        total += sign * (s - 100 if kind == "s" else
                         bsm(s, K, .03, .25, .25, kind) - bsm(100, K, .03, .25, .25, kind))
    return 1000 * total
stock, lp, sc, sp = ("s", 0, 1), ("p", 95, 1), ("c", 105, -1), ("p", 95, -1)
grid = (-.15, -.09, -.03, .03, .09, .15)
for pos, row in (((stock, sc), (-11998, -6604, -1953, 1677, 4212, 5792)),
                 ((stock, lp, sc), (-3945, -2668, -931, 904, 2471, 3591)),
                 ((sp, sc), (-5052, -1540, 25, -549, -3047, -7007))):
    for x, target in zip(grid, row):
        near(pnl(pos, x), target, 0.51)
P95, C105 = bsm(100, 95, .03, .25, .25, "p"), bsm(100, 105, .03, .25, .25)
near(1000 * P95 + max(margin("c", 1000, C105, 105, 100)), 20767, 0.51)
near(7007 + 1000 * (P95 + C105), 12774, 0.51)

# --- 14.3: early exercise and pin risk
tau = 30 / 365
for K, D, threshold, hold in ((45, 1.0, .356, 4.356), (49, .3, 1.204, 1.904)):
    p = bsm(50 - D, K, .05, .25, tau, "p")
    near(p + K * (1 - exp(-.05 * tau)), threshold, 6e-4)
    near(bsm(50 - D, K, .05, .25, tau), hold, 6e-4)
sd = 100 * .3 * sqrt(1 / (252 * 6.5))
near(sd, .74); near(2 * Phi(.25 / sd) - 1, .264, 6e-4)

# --- 11.5: 60/40 blended rate
near(50000 * (.37 - (.6 * .20 + .4 * .37)), 5100)
print("All Chapter 10 checks passed.")
```

---

## 17. Mastery Checklist & Common Traps

**You should be able to do each of these without notes:**
1. **Positions.** Draw and write payoffs and profits for all four positions, with break-evens and extremes.
2. **Exercise vs. break-even.** Explain why a call with $K=100$ and $c=5$ is exercised at $S_T=102$.
3. **Expirations.** List the months trading on any date, for any cycle.
4. **Adjustments.** Convert any split or stock dividend into new terms, and check that $Q\times K$ is unchanged.
5. **Margin.** Compute naked call and put margin for stocks and indices, and say which test binds.
6. **Clearing.** Trace an exercise from holder to assigned writer.
7. **Tax.** Tell a wash sale, a constructive sale and a tax straddle apart.
8. **Dilution.** Say when to use $N/(N+M)$ and when doing so double-counts.

**Common traps**

| Trap | Correct |
|---|---|
| Using $0.1S$ in the put floor | Puts use $\mathbf{0.1K}$; calls use $0.1S$ |
| *Adding* the ITM amount to margin | Only OTM amounts are deducted; ITM means zero adjustment |
| Forgetting the option price in margin | Both tests include 100% of the proceeds |
| Forgetting ×100 per contract | 5 contracts $=$ 500 options |
| Adjusting for an ordinary cash dividend | No adjustment |
| Treating a 20% stock dividend as $K\times0.8$ | $K/1.2$ |
| Putting long calls and long puts on the same side | Long calls go with **short puts** |
| Thinking option buyers post margin | They pay in full; only writers post margin |
| Thinking warrants issued by a bank dilute | Only a company's issue on its *own* stock does |

---

## 18. Sources for the Practice Notes

The chapter content follows Hull, 11th Global Edition, pp. 227–246, plus Tables 1.2–1.3 and Example 15.7. For points beyond the text, the Cboe Margin Manual and the Cornell copies of §1234, §1256 and §1259 were consulted directly. The other sources below were checked only through search excerpts, not read in full:

- **Margin (Sections 8.4, 14.2):** [Cboe Margin Manual](https://cdn.cboe.com/resources/membership/Margin_Manual.pdf); [Cboe margin examples](https://cdn.cboe.com/resources/membership/Margin_Requirement_Examples.pdf); [Portfolio margin overview](https://en.wikipedia.org/wiki/Portfolio_margin) for the stress ranges
- **OCC dividend adjustments (5.5):** [2008 rule change replacing the 10% test](https://www.govinfo.gov/content/pkg/FR-2008-09-25/html/E8-22488.htm); [2025 OCC interpretative guidance](https://www.sec.gov/files/rules/sro/occ/2025/34-104389-ex5.pdf)
- **Microsoft 2004 (5.5):** [SEC Release 34-50585](https://www.sec.gov/files/rules/sro/occ/34-50585.pdf); [ISE circular, November 2004](https://iseoptions.com/marketplace/files/adjustments/2004/2004-85-Microsoft_Corporation_(MSFT)_Special_Cash_Dividend-20041111.pdf)
- **Exercise procedures (9.3, 14.3):** [FINRA information notice, February 2021](https://www.finra.org/rules-guidance/notices/information-notice-020321)
- **Tax (11, 14.4):** 26 U.S.C. [§1092](https://uscode.house.gov/us/usc/119-120/t26/s1092/), [§1234](https://www.law.cornell.edu/uscode/text/26/1234), [§1256](https://www.law.cornell.edu/uscode/text/26/1256), [§1259](https://www.law.cornell.edu/uscode/text/26/1259)

**Stated from general knowledge, not confirmed against a primary source:** the \$0.375 portfolio-margin minimum, OCC's handling of whole-number splits, the use of STANS for clearing members, settlement-cycle dates, and the §1091 and §1233 summaries. Verify these before relying on them.
