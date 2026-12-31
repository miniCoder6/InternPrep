# Chapter 2: Futures Markets and Central Counterparties — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 2 (pp. 46–69)

> **Chapter Thesis:** A futures contract is a forward contract that has been **standardized** (so it can trade anonymously on an exchange), **novated** to a clearing house (so nobody bears the credit risk of an unknown counterparty), and **settled daily** (so losses can never build up beyond about one day's price move). Three things make it work: **(1)** a precise contract specification, **(2)** the *possibility* of physical delivery, which ties the futures price to the spot price through convergence arbitrage, and **(3)** the margin system (initial margin + daily variation margin + a guaranty fund). After 2008, regulators moved the same machinery into the OTC market through **central counterparties (CCPs)** and mandatory bilateral **initial and variation margin**. That removes most counterparty credit risk, but it creates **liquidity risk** (as LTCM found out) and **concentration risk** in CCPs.

---

## Table of Contents

1. [Big Picture: The Life Cycle of a Futures Trade](#1-big-picture-the-life-cycle-of-a-futures-trade)
2. [Section 2.1 — Background & Closing Out Positions](#2-section-21--background--closing-out-positions)
3. [Section 2.2 — Specification of a Futures Contract](#3-section-22--specification-of-a-futures-contract)
4. [Section 2.3 — Convergence of Futures Price to Spot Price](#4-section-23--convergence-of-futures-price-to-spot-price)
5. [Section 2.4 — The Operation of Margin Accounts](#5-section-24--the-operation-of-margin-accounts)
6. [Section 2.5 — OTC Markets, CCPs & Bilateral Clearing](#6-section-25--otc-markets-ccps--bilateral-clearing)
7. [Section 2.6 — Market Quotes (Table 2.2)](#7-section-26--market-quotes-table-22)
8. [Section 2.7 — Delivery](#8-section-27--delivery)
9. [Section 2.8 — Types of Traders and Types of Orders](#9-section-28--types-of-traders-and-types-of-orders)
10. [Section 2.9 — Regulation](#10-section-29--regulation)
11. [Section 2.10 — Accounting and Tax](#11-section-210--accounting-and-tax)
12. [Section 2.11 — Forward vs. Futures Contracts](#12-section-211--forward-vs-futures-contracts)
13. [Advanced Quantitative & Practitioner Extensions](#13-advanced-quantitative--practitioner-extensions)
14. [Complete Worked Solutions to All Practice Questions (2.1–2.27)](#14-complete-worked-solutions-to-all-practice-questions-21227)
15. [Formula Sheet, Common Pitfalls & Mastery Checklist](#15-formula-sheet-common-pitfalls--mastery-checklist)

> **Verification note:** Every number in this guide was recomputed in Python: all of Table 2.1, every "Change" entry in Table 2.2, the corn accounting example, the GBP and CAD examples, and all numerical practice questions. Where the pdftotext extraction garbled Pearson's math font (e.g., `+1,800 1= 200 * +92` means $\$1{,}800\ (=200\times\$9)$, and `5,000 * 13.70 - 3.502` means $5{,}000\times(3.70-3.50)$), the intended expression was rebuilt and checked.

---

## 1. Big Picture: The Life Cycle of a Futures Trade

```mermaid
flowchart LR
    A[Client A<br/>wants long] -->|order| BA[Broker / FCM A]
    B[Client B<br/>wants short] -->|order| BB[Broker / FCM B]
    BA -->|routes| EX[(Exchange<br/>matching engine)]
    BB -->|routes| EX
    EX -->|matched trade| CH{{Clearing House<br/>novation}}
    CH -->|long vs CH| CMA[Clearing Member A]
    CH -->|short vs CH| CMB[Clearing Member B]
    CMA -.->|IM + daily VM| CH
    CMB -.->|IM + daily VM| CH
    BA -.->|margin| CMA
    BB -.->|margin| CMB
    A -.->|margin| BA
    B -.->|margin| BB
```

Every futures position ends in exactly one of three ways:

| Ending | How | Frequency | Ch. 2 section |
|---|---|---|---|
| **Close-out (offset)** | Enter the opposite trade in the same contract month | The vast majority | 2.1 |
| **Physical delivery** | Short files a notice of intention to deliver; clearing house assigns a long | Rare (a few % or less) | 2.7 |
| **Cash settlement** | All open positions are marked to a final settlement price on a set day | Index futures and some others | 2.7 |

**Core idea of the chapter:** delivery is rare, yet the *threat* of delivery is what pins the futures price to the spot price (Section 2.3). If you take delivery away and give no cash-settlement anchor, the futures contract is just a bet on a number with nothing holding it in place.

---

## 2. Section 2.1 — Background & Closing Out Positions

### 2.1.1 Major Exchanges
Hull lists: **CME Group** (`cmegroup.com`), **Intercontinental Exchange** (ICE, `theice.com`), **Eurex** (`eurexchange.com`), **B3, Brazil** (`b3.com.br`), **National Stock Exchange of India** (`nse-india.com`), **China Financial Futures Exchange** (`cffex.com.cn`), and **Tokyo Financial Exchange** (`tfx.co.jp`). By contract count, NSE has recently been the largest derivatives exchange in the world, driven by index options.

### 2.1.2 How a Contract Comes Into Existence (Hull's Corn Example)
- **June 5:** A trader in New York tells a broker to **buy 5,000 bushels of September corn**. The broker buys **one** September corn contract (each CME corn contract is exactly **5,000 bushels**).
- At about the same time, a trader in Kansas tells a broker to **sell 5,000 bushels of September corn**, so one contract is shorted.
- A price is agreed: say **600 cents per bushel** (\$6.00/bu, so \$30,000 notional per contract).
- **Open outcry** (floor traders meeting physically) vs. **electronic trading** (a computer matches orders; CME Globex). Today almost all volume is electronic.

**Price formation:** The futures price is set purely by supply and demand for *contracts*. If more traders want to sell than buy, the price falls until new buyers come in, and vice versa. Note that the *number* of contracts is not fixed: futures are in **zero net supply**, and open interest grows or shrinks with trading (see Q2.17 and Q2.23).

### 2.1.3 Closing Out Positions
**Closing out = entering the opposite trade to the original one.**

| Trader | Opens (June 5) | Closes | P&L determined by |
|---|---|---|---|
| New York (long) | Buys 1 Sep corn | **Sells** 1 Sep corn on, say, July 20 | $F_{\text{Jul 20}} - F_{\text{Jun 5}}$ |
| Kansas (short) | Sells 1 Sep corn | **Buys** 1 Sep corn on, say, August 25 | $F_{\text{Jun 5}} - F_{\text{Aug 25}}$ |

The two traders close out on *different days* with *different counterparties*. That works only because each faces the **clearing house** rather than each other. Without novation, the New York trader would need the Kansas trader's permission to exit. With novation, the new opposite position simply nets against the old one in the clearing house's books.

Formally, for a long position of $N$ contracts, each on $Q$ units, opened at $F_0$ and closed at $F_t$ (ignoring the interest on daily settlement flows):
$$\Pi_{\text{long}} = N Q\,(F_t - F_0) = N Q\sum_{i=1}^{t}(F_i - F_{i-1})$$
The telescoping sum is the bridge to daily settlement (Section 2.4): the total P&L is the same, but it is *paid* in daily installments.

### 2.1.4 Business Snapshot 2.1 — The Unanticipated Delivery of a Futures Contract
**The story (Hull says it "may well be apocryphal"):**
1. A client was regularly long **CME live cattle futures** (40,000 lb per contract) for hedging and always told the institution to close out on the **last trading day**.
2. A new employee saw the client was long one contract and told the floor trader to **buy** (not sell) one contract. The firm was now long **two** contracts.
3. The mistake was found **after trading had ceased**, so offsetting was no longer possible.
4. The institution (not the client) was responsible and had to accept delivery. As a **long**, it could only **wait** for a short to file a notice of intention to deliver and for the exchange to assign it.
5. It was assigned cattle at a location **2,000 miles away** the next **Tuesday**. The short simply bought cattle at that location's Tuesday auction and delivered them right away. The cattle could not be resold until the following Tuesday's auction, so the employee had to arrange **housing and feed for a week**.

**Lessons for mastery:**
- **The short has the options.** The short chooses *when* (within the delivery period), *where* (among approved locations), and often *what grade*. The long gets whatever is delivered. This asymmetry comes up again in Q2.5 and in the CTD discussion (Section 13.2).
- **Operational risk is real.** A simple buy/sell confusion turned a financial position into a physical logistics problem. Modern controls (position reconciliation, pre-trade limit checks, four-eyes sign-off) exist because of events like this.
- **Physical delivery anchors prices.** The short could make money from local auction logistics only because delivery is a genuine economic obligation.
- **Footnote 2 exception:** In 1995 the CME gave the *buyer* some delivery options in live cattle (Newsome et al., 2004). This is a rare departure from the "short chooses" rule.

---

## 3. Section 2.2 — Specification of a Futures Contract

The exchange must specify **what** (asset and grade), **how much** (contract size), **where** (delivery location), and **when** (delivery months and period), plus price-quote conventions, tick sizes, price limits, and position limits. **General rule: when alternatives exist, the party with the short position chooses** and states its choices in the **notice of intention to deliver**.

### 3.1 The Asset
**Commodities, where quality varies:**
- **ICE Frozen Concentrated Orange Juice (FCOJ):** U.S. Grade A, **Brix value of not less than 62.5 degrees** (Brix measures dissolved sugar content).
- **CME Corn:** the standard grade is **No. 2 Yellow**. Substitutions are allowed with exchange-set price adjustments:

| Grade delivered | Price received relative to No. 2 Yellow |
|---|---|
| No. 1 Yellow (better) | **+1.5 cents/bu** (premium) |
| No. 2 Yellow (par) | 0 |
| No. 3 Yellow (worse) | **−2 to −4 cents/bu** (discount, depending on quality indicators) |

**Financial assets are usually unambiguous** (a Japanese yen is a yen), with an important exception:
- **CBOT Treasury bond futures:** any U.S. Treasury bond with maturity **between 15 and 25 years** can be delivered.
- **10-year Treasury note futures:** any Treasury note with maturity **between 6.5 and 10 years**.
- The exchange adjusts the price received with a **conversion factor** that depends on coupon and maturity (Chapter 6). The adjustment is imperfect, so one bond is **cheapest-to-deliver (CTD)**. See Section 13.2.

**Design trade-off:** Allowing several grades makes it harder for anyone to **corner** a single grade, because deliverable supply is larger. But it gives the short a valuable **quality option**, and the futures price tracks the *cheapest* deliverable grade, not the par grade.

### 3.2 The Contract Size
| Too large | Too small |
|---|---|
| Small hedgers and speculators are shut out | Per-contract costs (commissions, exchange and clearing fees) become too high relative to notional |

- Agricultural contracts: about **\$10,000 to \$20,000** of value delivered.
- **CME Treasury bond futures:** **\$100,000 face value**.
- **Mini contracts:** CME **Mini Nasdaq 100 = 20 × index**, vs. the regular contract at **100 × index** (1/5 size). Exchanges have since added **micro** contracts (e.g., Micro E-mini = 1/10 of the E-mini) for retail traders.

### 3.3 Delivery Arrangements
- **ICE FCOJ:** delivery to exchange-licensed warehouses in **Florida, New Jersey, or Delaware**.
- When several locations are allowed, the price received by the short may be adjusted by location. **The price tends to be higher for locations far from the main sources of the commodity**, which compensates for transport costs: the futures price ≈ spot price at the cheapest point of delivery.

### 3.4 Delivery Months
- A futures contract is named by its **delivery month** (e.g., "September corn"). The exchange sets the **delivery period** within the month, often the **whole month**.
- **CME corn delivery months: March, May, July, September, December** (ticker month codes H, K, N, U, Z).
- The exchange sets **when trading begins** and the **last trading day**, which is generally a few days **before** the last possible delivery day.

### 3.5 Price Quotes
- **Crude oil:** dollars and cents per barrel.
- **Treasury bond and note futures:** **dollars and thirty-seconds of a dollar** per \$100 face. For example, a quote of `117-16` means $117 + 16/32 = 117.50$.
- The **tick size** (minimum price increment) times the contract size gives the **tick value**. For example, corn ticks at ¼ cent × 5,000 bu = **\$12.50**.

### 3.6 Price Limits and Position Limits
**Daily price limits:**
- A move down by the full limit from the previous day's close is **limit down**; up by the limit is **limit up**. Either is a **limit move**.
- Normally **trading stops for the day** once a contract is limit up or down, though the exchange can step in and change the limits (and many exchanges now use expanding limits or temporary halts rather than a full stop).
- **Purpose:** to stop large price moves caused by **speculative excesses**.
- **Cost:** limits can become an **artificial barrier** when fundamentals really are moving fast. The true price is hidden, traders are locked into positions, and margin calls cannot be met by closing out. **Whether limits help on balance is controversial.**

> **Quant insight:** A price limit truncates the *observed* daily change but not the *economic* one. If fair value has moved 3× the limit, the market will show three consecutive limit days. For margin purposes, the clearing house's risk is the full gap, not the limit. Margin models should therefore use the unconstrained distribution of price changes.

**Position limits:** the maximum number of contracts a **speculator** may hold. They are meant to stop speculators from having **undue influence** on the market (e.g., cornering). Bona fide hedgers can apply for exemptions. The CFTC sets federal limits for a list of core physical commodity contracts, and exchanges set their own limits and **accountability levels**.

### 3.7 Summary Table: Anatomy of a Contract Specification
| Element | Example (from Ch. 2) | Who chooses among alternatives? | Economic purpose |
|---|---|---|---|
| Asset & grade | Corn No. 2 Yellow; FCOJ Brix ≥ 62.5 | Short | Fungibility; resistance to corners |
| Contract size | Corn 5,000 bu; gold 100 oz; live cattle 40,000 lb; T-bond \$100k face | Exchange | Access vs. cost |
| Delivery location | FCOJ: FL, NJ, DE warehouses | Short | Ties futures to physical market |
| Delivery months | Corn: Mar, May, Jul, Sep, Dec | Exchange | Match hedger needs (crop cycle) |
| Delivery timing within month | Often whole month | Short | Flexibility (timing option) |
| Price quote | Crude \$/bbl; T-bonds in 32nds | Exchange | Convention |
| Price limits | Limit up / limit down | Exchange | Limit speculative excess |
| Position limits | Max contracts per speculator | Exchange / CFTC | Prevent manipulation |

---

## 4. Section 2.3 — Convergence of Futures Price to Spot Price

**Statement:** As the delivery period approaches, the futures price $F_t$ converges to the spot price $S_t$. During the delivery period, $F_T = S_T$, or very nearly so.

### 4.1 No-Arbitrage Proof

Assume we are **inside the delivery period**, the asset can be delivered right away, and transaction costs are ignored for now.

**Case 1: $F_T > S_T$ (futures rich). This is a pure arbitrage.**

| Step | Action | Cash flow |
|---|---|---|
| 1 | **Sell (short)** one futures contract at $F_T$ | 0 |
| 2 | **Buy** the asset in the spot market | $-S_T$ |
| 3 | **Deliver** the asset against the short futures | $+F_T$ |
| | **Net** | $F_T - S_T > 0$, riskless and immediate |

Because the short controls the timing of delivery, the arbitrageur can do all three steps right away. As arbitrageurs short futures and buy spot, $F$ falls and $S$ rises until $F_T \le S_T$.

**Case 2: $F_T < S_T$ (futures cheap). Not a clean arbitrage, but an economic pressure.**

The obvious reverse trade ("buy futures, take delivery, sell spot") is **not** guaranteed, because **the long cannot force delivery on its own timing.** The short chooses when, within the delivery period, delivery happens. Hull's argument is instead:

> Companies that want to **acquire** the asset will find it attractive to enter a **long futures** contract and wait for delivery, because they get the asset for $F_T < S_T$. As they do so, $F_T$ rises.

A holder of the asset can also make this tighter: sell the asset spot at $S_T$ and buy futures at $F_T$, ending up holding the asset again when delivery comes. Strictly this is a **quasi-arbitrage**: there is timing uncertainty, and the delivered grade and location are the short's choice.

**Conclusion:** both forces push $F_T \to S_T$ during the delivery period.

### 4.2 Formalization with Frictions
With round-trip transaction cost $c$ (fees, bid-ask, transport to the delivery point), Case 1 needs $F_T - S_T > c_1$ to be profitable, and Case 2 pressure works only once $S_T - F_T > c_2$. So the precise statement is a **no-arbitrage band**:
$$S_T - c_2 \;\le\; F_T \;\le\; S_T + c_1$$
In addition, $S_T$ must be read as the spot price of the **cheapest-to-deliver** grade at the **cheapest delivery location**, net of the exchange's grade and location adjustments.

### 4.3 Figure 2.1 — Two Convergence Patterns

```
(a) Futures above spot (contango-like)       (b) Futures below spot (backwardation-like)

Price                                       Price
  |  F  ‾‾‾‾‾‾‾‾‾‾‾‾‾‾---___                  |  S  ‾‾‾‾‾‾‾‾‾‾‾‾‾‾---___
  |                        ‾‾‾-->●            |                        ‾‾‾-->●
  |  S  _____________---‾‾‾                   |  F  _____________---‾‾‾
  |                                           |
  +------------------------------> Time       +------------------------------> Time
                          delivery period                             delivery period
```

- **(a)** $F_t > S_t$ before delivery: typical for **investment assets** with positive net carry, where $F_0 = S_0 e^{(r+u-q)T}$ (Chapter 5).
- **(b)** $F_t < S_t$ before delivery: typical for **consumption commodities** with a high **convenience yield** $y$ (e.g., tight inventories), where $F_0 = S_0 e^{(r+u-y)T}$.
- The **basis** $b_t = S_t - F_t$ goes to zero at delivery. This drives **basis risk** in hedging (Chapter 3).

> **Why convergence matters for everything that follows:** the hedging (Ch. 3), pricing (Ch. 5), and hedge-effectiveness results all assume $F_T = S_T$. When convergence fails, e.g., the "non-convergence" problem in CBOT wheat in 2006–2010 (driven by storage-rate economics), hedges stop working and the contract design has to be changed. CME responded with **Variable Storage Rates**.

---

## 5. Section 2.4 — The Operation of Margin Accounts

**The problem:** If two traders agree directly to trade in the future, (i) one may **regret** the deal and walk away, or (ii) one may simply **lack the resources** to honor it. A key job of the exchange is to organize trading so that **contract defaults are avoided**. The tool for this is the margin account.

### 5.1 Daily Settlement (Marking to Market)

**Hull's setup:**
- A trader **buys 2 December gold futures** at $F_0 = \$1{,}750$/oz. Contract size = **100 oz**, so exposure = **200 oz**, and notional = $200 \times 1{,}750 = \$350{,}000$.
- **Initial margin (IM):** \$6,000 per contract, **\$12,000** in total (3.43% of notional, implied leverage ≈ 29×).
- **Maintenance margin (MM):** \$4,500 per contract, **\$9,000** in total (MM/IM = 75%, matching Hull's "usually about 75%" rule of thumb).

**Daily gain on a long position of $N$ contracts of size $Q$:**
$$G_t = N Q\,(F_t - F_{t-1}), \qquad \text{Short: } G_t^{\text{short}} = -G_t$$

**Day 1 example:** $F$ drops \$9, from \$1,750 to \$1,741:
$$G_1 = 200 \times (1{,}741 - 1{,}750) = 200 \times (-9) = -\$1{,}800 \;\Rightarrow\; \text{balance} = 12{,}000 - 1{,}800 = \$10{,}200$$
If instead $F$ rose to \$1,759, the balance would be $12{,}000 + 1{,}800 = \$13{,}800$.

**Settlement timing:** A trade is first settled at the **close of the day it is made** (against the *trade* price), then at the close of every later day (settlement price to settlement price).

**Variation margin (VM):** The daily flow of funds between longs and shorts.
- $F\uparrow$: funds flow **from shorts to longs**.
- $F\downarrow$: funds flow **from longs to shorts**.

> ⚠️ **Erratum alert:** The extracted Hull text says "If the futures price decreases ... funds flow in the opposite direction, from traders with short positions to traders with long positions." That is a typo: when the price **falls**, funds flow **from longs to shorts**. The clearing house's VM flows always net to zero across all positions.

**The "rewriting" interpretation (key concept):** After each day's settlement, the contract's value is reset to zero. **A futures contract is in effect closed out and rewritten at a new price each day.** Formally, a futures position opened at $F_0$ is equivalent to a sequence of one-day forward contracts with delivery prices $F_0, F_1, F_2, \ldots$, each settled in cash at the end of its day.

### 5.2 Maintenance Margin & Margin Calls
- Individuals trading through brokers are subject to a **maintenance margin**, which is lower than IM.
- If the balance **falls below** MM, a **margin call** requires topping up **back to the initial margin** (not just to MM) within a short time. The extra funds are themselves called **variation margin**.
- If the call is not met, the broker **closes out** the position. In the gold example that means selling 2 December contracts (200 oz).
- Any balance **above IM may be withdrawn**.

**Margin-call trigger price (long), with no withdrawals and no top-ups so far:**
$$\text{IM} + NQ(F^* - F_0) = \text{MM} \;\Longrightarrow\; F^*_{\text{long}} = F_0 - \frac{\text{IM}-\text{MM}}{NQ}$$
$$F^*_{\text{short}} = F_0 + \frac{\text{IM}-\text{MM}}{NQ}$$
For gold: $F^* = 1{,}750 - 3{,}000/200 = \$1{,}735$/oz. (Strictly, a call is issued when the balance goes *below* \$9,000, so at any settlement price under \$1,735.)

**Withdrawal threshold** (to withdraw $W$ dollars, long): $F_0 + W/(NQ)$.

### 5.3 Table 2.1 — Reconstructed and Verified Step by Step

*Long 2 gold contracts (200 oz). IM = \$12,000, MM = \$9,000. Entered Day 1 at \$1,750.00; closed out Day 16 at \$1,726.90.*

| Day | Trade price (\$) | Settlement price (\$) | Daily gain (\$) | Cumulative gain (\$) | Margin balance (\$) | Margin call (\$) |
|---|---|---|---|---|---|---|
| 1 | 1,750.00 | | | | 12,000 | |
| 1 | | 1,741.00 | −1,800 | −1,800 | 10,200 | |
| 2 | | 1,738.30 | −540 | −2,340 | 9,660 | |
| 3 | | 1,744.60 | +1,260 | −1,080 | 10,920 | |
| 4 | | 1,741.30 | −660 | −1,740 | 10,260 | |
| 5 | | 1,740.10 | −240 | −1,980 | 10,020 | |
| 6 | | 1,736.20 | −780 | −2,760 | 9,240 | |
| 7 | | 1,729.90 | −1,260 | −4,020 | **7,980** | **4,020** |
| 8 | | 1,730.80 | +180 | −3,840 | 12,180 | |
| 9 | | 1,725.40 | −1,080 | −4,920 | 11,100 | |
| 10 | | 1,728.10 | +540 | −4,380 | 11,640 | |
| 11 | | 1,711.00 | −3,420 | −7,800 | **8,220** | **3,780** |
| 12 | | 1,711.00 | 0 | −7,800 | 12,000 | |
| 13 | | 1,714.30 | +660 | −7,140 | 12,660 | |
| 14 | | 1,716.10 | +360 | −6,780 | 13,020 | |
| 15 | | 1,723.00 | +1,380 | −5,400 | 14,400 | |
| 16 | 1,726.90 | | +780 | −4,620 | 15,180 | |

**Walking through the key rows:**
- **Day 1:** $200 \times (1{,}741.00 - 1{,}750.00) = -1{,}800$, balance $12{,}000 - 1{,}800 = 10{,}200$.
- **Day 2:** $200 \times (1{,}738.30 - 1{,}741.00) = 200\times(-2.70) = -540$, balance 9,660 (still ≥ 9,000).
- **Day 6:** $200\times(-3.90) = -780$, balance 9,240.
- **Day 7:** $200\times(1{,}729.90 - 1{,}736.20) = 200\times(-6.30) = -1{,}260$, balance **7,980**, which is $9{,}000 - 7{,}980 = \mathbf{\$1{,}020}$ **below MM**. Margin call $= 12{,}000 - 7{,}980 = \mathbf{\$4{,}020}$ (back to IM, *not* just the \$1,020 shortfall).
- **Day 8:** The trader deposits \$4,020 by the close. Balance $= 7{,}980 + 4{,}020 + 180 = 12{,}180$.
- **Day 11:** $200\times(1{,}711.00 - 1{,}728.10) = 200\times(-17.10) = -3{,}420$, balance $11{,}640 - 3{,}420 = \mathbf{8{,}220} < 9{,}000$, so a call for $12{,}000 - 8{,}220 = \mathbf{\$3{,}780}$.
- **Day 12:** Deposit \$3,780; gain 0, so the balance is exactly 12,000.
- **Day 16:** Close out at the **trade price** \$1,726.90: $200\times(1{,}726.90 - 1{,}723.00) = +780$, final balance **15,180**.

**Accounting identity check (verified):**
$$\underbrace{12{,}000}_{\text{IM}} + \underbrace{4{,}020 + 3{,}780}_{\text{top-ups}} + \underbrace{(-4{,}620)}_{\text{cumulative P\&L}} = 15{,}180 \;\checkmark$$
$$\text{Cumulative P\&L} = 200 \times (1{,}726.90 - 1{,}750.00) = 200\times(-23.10) = -\$4{,}620 \;\checkmark$$

Total P&L depends **only on the entry and exit prices**: the path changes *when* cash moves, not *how much*. The trader had **excess margin** (balance > IM) on Days 8, 13, 14, and 15 and did not withdraw it.

### 5.4 Interest, Collateral & Haircuts at the Broker Level
- **Most brokers pay interest on margin balances.** If that rate is competitive, the margin balance is **not a true cost**. It is a *liquidity* cost, not an *economic* cost.
- **Securities in lieu of cash** are allowed for **initial margin only**, *not* for later margin calls (VM must be cash):
  - **Treasury bills** ≈ **90%** of market value (10% haircut): \$100,000 of T-bills counts as \$90,000.
  - **Shares** ≈ **50%** of market value (50% haircut): \$100,000 of stock counts as \$50,000.

**Haircut formula:** Collateral value $= (1-h)\times \text{Market value}$. The haircut $h$ covers the risk that the collateral's value falls during the time needed to liquidate it. In practice it is calibrated like a VaR: $h \approx z_{\alpha}\,\sigma_{\text{collateral}}\sqrt{\text{liquidation horizon}}$, plus add-ons for wrong-way risk and FX mismatch.

### 5.5 Who Sets Margin Levels?
- **Minimum** IM and MM are set by the **exchange clearing house**. Brokers may require **more** from clients, never less.
- Margins depend on the **volatility** of the underlying and are revised when needed: higher volatility means higher margin. (CME uses **SPAN**, a scenario-based portfolio margining system, and is moving to the VaR-based **SPAN 2**.)
- **MM ≈ 75% of IM** as a rule of thumb.
- **Long and short margins are the same.** The spot market lacks this symmetry: shorting spot means borrowing the asset (locate, borrow fee, recall risk; see Ch. 5). Futures make going short as easy as going long.

### 5.6 The Clearing House and Its Members

```mermaid
flowchart TB
    CH[["Exchange Clearing House<br/>(guarantees performance)"]]
    CM1["Clearing Member 1<br/>posts clearing margin (IM=MM)<br/>+ daily & intraday VM<br/>+ guaranty fund contribution"]
    CM2["Clearing Member 2"]
    BR["Non-member Broker<br/>posts margin with a member"]
    C1["Client (individual)<br/>IM / MM with broker"]
    C2["Client"]
    CH --- CM1
    CH --- CM2
    CM1 --- BR
    CM1 --- C2
    BR --- C1
```

- The clearing house **guarantees the performance** of both sides of every trade. Its main operational job is to **track every transaction during the day** and compute **each member's net position**.
- Brokers that are not members must clear through a member and post margin with it.
- **Clearing margin:** each member posts IM to the clearing house reflecting the contracts it clears. **At the member level, maintenance margin = initial margin**, so any loss must be topped up in full every day.
- **Daily settlement:** a member with net losses **pays VM** equal to the loss; a member with net gains **receives VM**.
- **Intraday VM** may be called in volatile markets. **A member that fails to meet margin is closed out.**

### 5.7 Net vs. Gross Margining
**Net basis (Hull's description of the usual practice):** a member's client longs and shorts are offset before computing IM.

> Member has Client X **long 20** and Client Y **short 15**. Net = $|20 - 15| = 5$ contracts, so IM is computed on **5** contracts. Gross would be computed on **35**.

| | Net margining | Gross margining |
|---|---|---|
| Contracts margined in Hull's example | 5 | 35 (20 + 15) |
| Collateral at CCP | Lower | Higher (7× here) |
| Risk if member defaults | Clients' margins are mingled; CCP holds less | CCP holds margin covering each client individually, which makes **porting** client positions to a healthy member easier |
| Where it is used | Proprietary (house) accounts; traditional practice | U.S. CFTC rules (post-MF Global, 2011) require DCOs to collect **customer** IM on a **gross** basis; EMIR also offers individually segregated accounts |

**Coverage standard:** margins are set so the clearing house is **about 99% certain** that margin covers losses if a member defaults and must be closed out. The **guaranty fund** (default fund), contributed by all members, absorbs losses beyond a defaulter's margin (see the full waterfall in Section 13.3).

### 5.8 Credit Risk — The October 19, 1987 Test
- The S&P 500 **fell by more than 20% in one day**. Longs in S&P 500 futures had **negative margin balances** with their brokers.
- Traders who did not meet calls were closed out **but still owed money**. Some **did not pay**, and **some brokers went bankrupt** because they could not meet calls on contracts they had entered for clients.
- **But the clearing houses had enough funds**: every holder of a short S&P 500 futures position **got paid**.
- **Lesson:** the margin chain spreads losses *upward* (client → broker → member). Losses are absorbed at the weakest link, and the clearing house at the top survived. Credit risk in futures is not *eliminated*; it is *pushed down* onto brokers and FCMs.

---

## 6. Section 2.5 — OTC Markets, CCPs & Bilateral Clearing

**Traditional OTC credit risk:** If companies A and B have many trades and **A defaults when the net value to B is positive**, B probably takes a loss, and vice versa. The OTC market has borrowed exchange ideas (margin, central clearing) to reduce this risk.

### 6.1 Central Counterparties (CCPs)
A **CCP** is a clearing house for **standard OTC transactions** (e.g., interest rate swaps at LCH SwapClear or CME, CDS indices at ICE Clear Credit). It works much like an exchange clearing house:
- Members post **initial margin** and **daily variation margin**, and contribute to a **guaranty (default) fund**.
- Once A and B agree a trade and the CCP **accepts** it, the CCP **becomes the counterparty to both** (novation).

**Hull's forward example:** A agrees to buy an asset from B in one year at price $K$. After clearing, the CCP agrees to:
1. **Buy** the asset from **B** in one year at $K$, and
2. **Sell** the asset to **A** in one year at $K$.

```
Before clearing:        A ===== forward @K ===== B
After CCP acceptance:   A ==== @K ==== [CCP] ==== @K ==== B
                        (CCP long vs B, short vs A: market-neutral, bears credit risk of both)
```

- The CCP **takes on the credit risk of both A and B** but has **no market risk** while both perform.
- Trades are **valued daily**, with daily VM to and from members.
- Non-members clear through a **CCP member** and post margin with it, just like a broker with a futures clearing member.
- **Post-2007 regulation** (systemic risk concerns, Business Snapshot 1.2): legislation (U.S. **Dodd–Frank**, EU **EMIR**) requires that **most standard OTC transactions between financial institutions be cleared through CCPs**.

### 6.2 Bilateral Clearing: ISDA Master Agreement & CSA
OTC trades not cleared through CCPs are **cleared bilaterally**:
- **Master agreement** covering all trades between two parties. The most common is the **ISDA Master Agreement** (footnote 3). Its key legal feature is **close-out netting**: on default, all trades are terminated and *netted* into a single amount (Section 13.4).
- **Credit Support Annex (CSA):** an annex requiring A, B, or both to post **collateral**, which plays the role of margin.

**Simple two-way CSA mechanics (daily valuation):**
- If the portfolio value to A rises by $X$ (so it falls by $X$ for B), **B posts collateral $X$ to A**.
- If the value to B rises by $X$, **A posts $X$ to B**.
- In exchange-market language, **$X$ is variation margin**.
- Real CSAs also include **thresholds** (exposure allowed before collateral is called), a **minimum transfer amount (MTA)**, **independent amounts**, eligible collateral schedules with **haircuts**, and dispute-resolution terms (Chapter 24).

### 6.3 Business Snapshot 2.2 — Long-Term Capital Management's Big Loss
**Strategy — convergence arbitrage:**
- Find two bonds **X** (less liquid) and **Y** (more liquid) from the same issuer with **the same promised payoffs**. The market prices liquidity, so $P_X < P_Y$.
- **Buy X, short Y**, and wait for the prices to converge.

**Collateral logic LTCM relied on:** both bonds have nearly the same duration, so
- if rates **rise**, both fall about equally: collateral **paid on X** ≈ collateral **received on Y**, net ≈ 0;
- if rates **fall**, both rise about equally: collateral received on X ≈ collateral paid on Y, net ≈ 0.

**What went wrong (August 1998):**
1. **Russia defaulted** on its debt, setting off a **flight to quality**.
2. Investors valued liquidity *much* more than usual, so the **liquid–illiquid spread widened sharply**.
3. $P_X$ (long) **fell** and $P_Y$ (short) **rose**. LTCM had to **post collateral on both legs**: the hedge offered no liquidity protection against a *spread* shock.
4. With **high leverage**, LTCM could not meet the calls, positions had to be closed out, and it **lost about \$4 billion**. (The Federal Reserve Bank of New York organized a \$3.6 billion recapitalization by a consortium of 14 banks in September 1998.)

**Hull's key lesson:** collateral **protected LTCM's counterparties** (credit protection worked), but the leverage it allowed **left LTCM exposed to funding and liquidity risk**. With less leverage it would probably have survived until spreads converged. In other words, **the trade can be right in the long run and still bankrupt you in the short run** if you cannot fund the variation margin.

**Quantifying the LTCM trap:** Let a spread position have notional $N$, spread DV01 $D$ (dollars per bp per unit notional), and equity $E$. A spread widening of $\Delta s$ bp produces a VM outflow of $N D \Delta s$. Ruin happens when
$$N D\,\Delta s \;\ge\; E \quad\Longleftrightarrow\quad \Delta s^{*} = \frac{E}{N D} = \frac{1}{\text{Leverage}\times D}$$
Doubling leverage halves the spread move that wipes out the fund. Convergence trades have **negative skew**: many small gains, then rare and very large VM-driven losses.

### 6.4 Initial Margin in the Bilateral Market (Post-2016 Uncleared Margin Rules)
- Historically **CSAs rarely required initial margin**; VM (often with thresholds) was standard.
- **From 2016**, regulations (BCBS–IOSCO framework, implemented by U.S. prudential regulators/CFTC, EU EMIR, etc.) require **both IM and VM** for **bilaterally cleared transactions between financial institutions**. The rules were phased in from September 2016 to September 2022 by size of derivatives book.
- **IM is posted with a third party** (segregated custodian), so it cannot be rehypothecated and is protected if the collecting party defaults.
- Footnote 4: "financial institutions" include **banks, insurance companies, pension funds, and hedge funds**. **Most nonfinancial corporations** and **some FX transactions** (e.g., physically settled FX forwards and swaps) are exempt.
- **SIMM preview:** Most dealers compute uncleared IM with the **ISDA Standard Initial Margin Model (SIMM)**, a sensitivity-based (delta/vega/curvature) model calibrated to a **99%, 10-day** stressed loss (Section 13.4).

**Why collateral reduces systemic risk:** with CCPs for standard trades and mandatory IM for the rest, a dealer default is absorbed by *pre-funded* resources rather than spreading through unsecured exposures (the Lehman problem).

### 6.5 Figure 2.2 — Bilateral vs. Central Clearing

```
(a) Bilateral: 8 participants                (b) Central: 8 participants + 1 CCP
    up to C(8,2) = 28 bilateral links            8 links (one per participant)

        1 ─── 2                                       1   2
      / │ ╲ ╱ │ \                                      ╲ │ ╱
     8 ─┼──╳──┼─ 3                              8 ──── [CCP] ──── 3
     │ ╲│ ╱ ╲ │╱ │                                     ╱ │ ╲
     7 ─┼─────┼─ 4                                   7   │   4
      \ │ ╲ ╱ │ /                                  6     5
        6 ─── 5
```

- With $n$ participants, bilateral clearing can need up to $\binom{n}{2} = \frac{n(n-1)}{2}$ agreements. For $n=8$ that is **28**. Central clearing needs only $n = 8$.
- **In practice** the market is a **hybrid** of (a) and (b): not all trades are cleared, and there are **several CCPs**.
- **Duffie & Zhu (2011), footnote 5:** the benefit of a CCP depends on the **number of CCPs** and the **share of trades** they clear. Clearing one asset class centrally *removes* it from bilateral netting sets, which can **raise** total exposure if there are too many CCPs. **Multilateral netting across participants** (CCP) competes with **bilateral netting across asset classes** (ISDA).

### 6.6 Futures Trades vs. OTC Trades — Interest on Variation Margin
A subtle but important point:

| | Futures (exchange) | OTC cleared (CCP) or bilateral (CSA) |
|---|---|---|
| **Initial margin (cash)** | Earns interest | Earns interest |
| **Variation margin** | **Does NOT earn interest**: it *is* the daily **settlement** (title passes) | **Earns interest** (when cash): it is **collateral**, since OTC trades are not settled daily |
| **Legal character** | "Settle-to-market" | "Collateralize-to-market" |
| **Form of VM** | **Must be cash** (footnote 6) | Cash or securities (with haircuts) |

**Why it matters:** if VM is settlement, the futures contract's value is reset to zero daily, and the interest earned on a gain belongs to the recipient. If VM is collateral, the trade keeps its accumulated value $V$, and the poster earns interest (the **price alignment interest**, PAI, in CCP language) on the cash it posted. This distinction is exactly why **futures and forward prices can differ** when interest rates are stochastic (Section 13.1). Some CCPs have moved swaps to settle-to-market (e.g., CME, LCH for certain products) to obtain capital and accounting benefits.

**Haircut:** securities posted as margin or collateral are valued at market value reduced by a **haircut**.

---

## 7. Section 2.6 — Market Quotes (Table 2.2)

### 7.1 Table 2.2 — CME Group Commodity Futures Quotes, May 21, 2020 (reconstructed)

| Contract | Month | Open | High | Low | Prior settle | Last trade | Change | Volume |
|---|---|---|---|---|---|---|---|---|
| **Gold** (100 oz, \$/oz) | June 2020 | 1751.7 | 1751.7 | 1715.3 | 1752.1 | 1725.5 | −26.6 | 223,200 |
| | Aug. 2020 | 1765.3 | 1765.3 | 1731.2 | 1765.6 | 1740.7 | −24.9 | 54,503 |
| | Oct. 2020 | 1768.0 | 1768.8 | 1739.0 | 1774.0 | 1747.4 | −26.6 | 2,559 |
| | Dec. 2020 | 1778.8 | 1779.8 | 1743.8 | 1781.7 | 1752.7 | −29.0 | 5,280 |
| | Dec. 2021 | 1779.0 | 1779.0 | 1755.1 | 1790.7 | 1757.2 | −33.5 | 345 |
| **Crude Oil** (1,000 bbl, \$/bbl) | July 2020 | 33.53 | 34.66 | 33.26 | 33.49 | 33.96 | +0.47 | 356,081 |
| | Aug. 2020 | 33.93 | 35.05 | 33.78 | 33.94 | 34.40 | +0.46 | 118,534 |
| | Dec. 2020 | 35.18 | 36.08 | 35.06 | 35.23 | 35.76 | +0.53 | 78,825 |
| | Dec. 2021 | 37.87 | 38.49 | 37.78 | 37.91 | 38.15 | +0.24 | 22,542 |
| | Dec. 2022 | 40.30 | 40.74 | 39.92 | 40.27 | 40.24 | −0.03 | 3,732 |
| **Corn** (5,000 bu, ¢/bu) | July 2020 | 317.75 | 320.25 | 316.25 | 319.50 | 318.00 | −1.50 | 104,099 |
| | Sept. 2020 | 323.50 | 325.00 | 321.25 | 324.25 | 323.00 | −1.25 | 25,967 |
| | Dec. 2020 | 333.25 | 334.50 | 331.00 | 334.00 | 333.00 | −1.00 | 32,855 |
| | Mar. 2021 | 346.00 | 347.00 | 344.00 | 346.50 | 345.75 | −0.75 | 4,449 |
| | May 2021 | 353.75 | 354.50 | 351.50 | 354.00 | 353.50 | −0.50 | 1,077 |
| | Dec. 2021 | 365.25 | 365.75 | 363.50 | 365.75 | 365.75 | 0.00 | 2,775 |
| **Soybeans** (5,000 bu, ¢/bu) | July 2020 | 835.00 | 848.50 | 833.75 | 846.75 | 835.25 | −11.50 | 89,375 |
| | Sept. 2020 | 849.25 | 851.50 | 839.00 | 849.75 | 840.50 | −9.25 | 5,502 |
| | Nov. 2020 | 851.50 | 856.00 | 844.00 | 854.00 | 846.25 | −7.75 | 42,274 |
| | Jan. 2021 | 856.75 | 859.00 | 847.75 | 857.00 | 849.75 | −7.25 | 9,173 |
| | Mar. 2021 | 850.25 | 852.75 | 843.00 | 850.25 | 844.75 | −5.50 | 13,531 |
| | May 2021 | 846.50 | 851.00 | 842.50 | 848.25 | 844.25 | −4.00 | 3,736 |
| | July 2021 | 855.50 | 858.25 | 850.50 | 855.75 | 852.25 | −3.50 | 1,953 |
| **Wheat** (5,000 bu, ¢/bu) | July 2020 | 520.00 | 524.00 | 512.00 | 513.75 | 515.75 | +2.00 | 72,667 |
| | Sept. 2020 | 520.75 | 525.00 | 514.50 | 515.25 | 518.50 | +3.25 | 26,565 |
| | Dec. 2020 | 528.00 | 532.25 | 523.00 | 522.75 | 526.50 | +3.75 | 18,522 |
| | Mar. 2021 | 531.75 | 538.75 | 530.25 | 530.00 | 534.50 | +4.50 | 6,020 |
| | May 2021 | 535.50 | 540.25 | 532.75 | 532.75 | 537.00 | +4.25 | 1,333 |
| **Live Cattle** (40,000 lb, ¢/lb) | June 2020 | 98.775 | 99.200 | 97.975 | 98.400 | 98.650 | +0.250 | 6,567 |
| | Oct. 2020 | 99.800 | 99.975 | 98.775 | 99.625 | 99.800 | +0.175 | 6,875 |
| | Dec. 2020 | 102.750 | 102.950 | 102.050 | 102.725 | 102.800 | +0.075 | 5,511 |
| | June 2021 | 101.750 | 102.750 | 101.625 | 101.975 | 102.675 | +0.700 | 290 |

**Python check:** For every row, Change = Last trade − Prior settlement holds exactly (e.g., gold June: $1725.5 - 1752.1 = -26.6$; soybeans July: $835.25 - 846.75 = -11.50$; live cattle June 2021: $102.675 - 101.975 = +0.700$).

> **Text vs. table discrepancy:** Hull's text (p. 58) gives the June 2020 gold low as **\$1,713.3**; the extracted table shows **1715.3**. One of them is a typo; the logic is unaffected.

### 7.2 Reading the Columns
- **Open:** representative price right after trading starts. June gold opened at **\$1,751.7**, which was also the **high**, and the low was \$1,713.3 (text).
- **Settlement price:** the price used to compute **daily gains and losses and margin requirements**. It is usually the price **just before the close** of the session (exchanges use VWAP over a closing window or similar rules).
- **Prior settlement** (4th number), **last trade** (5th), **change** from prior settlement (6th).
- **Hull's P&L example:** if \$1,725.5 became the May 21 settlement price, a long in one June gold contract **loses** $100 \times 26.6 = \mathbf{\$2{,}660}$ and a short **gains** \$2,660.

**Dollar value of each day's change per contract (verified):**

| Contract | Change | Contract size × change | \$ per contract |
|---|---|---|---|
| Gold June 2020 | −26.6 \$/oz | 100 × (−26.6) | −\$2,660 |
| Crude July 2020 | +0.47 \$/bbl | 1,000 × 0.47 | +\$470 |
| Corn July 2020 | −1.50 ¢/bu | 5,000 × (−\$0.015) | −\$75 |
| Soybeans July 2020 | −11.50 ¢/bu | 5,000 × (−\$0.115) | −\$575 |
| Live cattle June 2020 | +0.250 ¢/lb | 40,000 × \$0.0025 | +\$100 |

### 7.3 Trading Volume vs. Open Interest
- **Trading volume:** the number of contracts traded in the day.
- **Open interest:** the number of contracts **outstanding**, which equals the number of long positions, which equals the number of short positions.
- **Volume can exceed both beginning- and end-of-day open interest** when there is heavy **day trading** (positions opened and closed the same day).
- **Volume concentrates in the front month** (June gold 223,200 vs. Dec 2021 gold 345; July crude 356,081 vs. Dec 2022 crude 3,732), while *open interest* moves to the next month as traders **roll** before first notice day.

**Open interest change rule:**

| Buyer is... | Seller is... | ΔOI |
|---|---|---|
| Opening (new long) | Opening (new short) | **+1** |
| Opening (new long) | Closing (exiting a long) | **0** (long transferred) |
| Closing (exiting a short) | Opening (new short) | **0** (short transferred) |
| Closing (exiting a short) | Closing (exiting a long) | **−1** |

### 7.4 Patterns of Futures Prices: Normal vs. Inverted Markets
- **Normal market:** futures prices **rise** with maturity (contango-like).
- **Inverted market:** futures prices **fall** with maturity (backwardation-like).
- **Mixed:** both, over different maturity ranges.

Using **prior settlement** prices (verified successive differences):

| Contract | Successive differences in prior settlement | Pattern |
|---|---|---|
| Gold | +13.5, +8.4, +7.7, +9.0 | **Normal** (cost of carry, investment asset) |
| Crude oil | +0.45, +1.29, +2.68, +2.36 | **Normal** (steep contango after the COVID-19 demand collapse; April 2020 front-month WTI briefly went *negative*) |
| Corn | +4.75, +9.75, +12.5, +7.5, +11.75 | **Normal** |
| Wheat | +1.5, +7.5, +7.25, +2.75 | **Normal** |
| Soybeans | +3.0, +4.25, +3.0, **−6.75, −2.0**, +7.5 | **Mixed**: normal to Jan 2021, inverted Jan→May 2021 (new-crop/old-crop effects), normal again |
| Live cattle | +1.225, +3.1, **−0.75** | **Mixed**: normal to Dec 2020, inverted Dec 2020→June 2021 |

> **Chapter 5 link:** Normal markets reflect $F = S e^{(r+u-y)T}$ with $r + u > y$. Inverted markets reflect a high convenience yield $y$ (tight current supply) or seasonal effects for non-storable assets such as live cattle.

---

## 8. Section 2.7 — Delivery

Very few futures contracts lead to delivery, but **the possibility of eventual delivery determines the futures price**, so delivery procedures matter.

### 8.1 The Delivery Process
1. The **delivery period** is set by the exchange and differs between contracts.
2. **The short (trader A) decides when to deliver.** A's broker sends a **notice of intention to deliver** to the clearing house, stating the **number of contracts** and, for commodities, the **location** and **grade**.
3. The **exchange chooses a long** to accept delivery. The usual rule: **the party with the oldest outstanding long position**.
4. **The original counterparty is irrelevant.** Trader B (A's original counterparty) may have closed out with C, C with D, and so on. Novation means A's notice goes to whoever is assigned.
5. **Longs must accept delivery notices.** If notices are **transferable**, a long has a short time to find another long willing to take delivery instead.

### 8.2 What "Taking Delivery" Means
| Asset type | Delivery mechanism | Ongoing costs for the long |
|---|---|---|
| Commodity (grain, metals) | **Warehouse receipt** in exchange for immediate payment | **Warehousing / storage** costs |
| Livestock | Physical animals at a designated location | **Feeding and care** (Business Snapshot 2.1) |
| Financial futures | **Wire transfer** (e.g., Treasury securities via Fedwire) | None |

**Price paid:** usually the **most recent settlement price**, adjusted (if the exchange specifies) for **grade, location**, and so on. For Treasury futures: invoice price = settlement price × conversion factor + accrued interest (Ch. 6).

### 8.3 The Three Critical Days

```
 Trading ─────────────────────────────────────┤ Last Trading Day
                     First Notice Day                          Last Notice Day
                            │◄──────────── notice window ────────────►│
 ───────────────────────────┼──────────────────────┼──────────────────┼────► time
   LONGS: roll or close     │  longs may be assigned delivery         │
   BEFORE this day!         │                                         │
```

| Day | Definition |
|---|---|
| **First notice day** | First day a notice of intention to deliver can be submitted |
| **Last notice day** | Last such day |
| **Last trading day** | Generally a few days **before** the last notice day |

**Practical rule:** a long who wants to avoid delivery should **close out before the first notice day**. This is why open interest falls sharply in the weeks before delivery (Q2.23).

### 8.4 Cash Settlement
- Used when delivery is **inconvenient or impossible** (e.g., **S&P 500 futures** would need delivery of a 500-stock portfolio).
- **All outstanding contracts are declared closed on a predetermined day.** The **final settlement price = the spot price of the underlying** at the **open or close** of trading on that day.
- **CME S&P 500 futures:** the predetermined day is the **third Friday of the delivery month**, and final settlement is at the **opening price** (the "Special Opening Quotation", SOQ, built from each component stock's opening price).
- **Convergence is enforced by construction**: $F_T \equiv S_T$ by definition, with no arbitrage needed. The weak spot is manipulation of the *settlement index* (e.g., "banging the close"), which is why settlement procedures are monitored closely.

---

## 9. Section 2.8 — Types of Traders and Types of Orders

### 9.1 Who Executes Trades
| Type | Acts for | Revenue |
|---|---|---|
| **Futures Commission Merchant (FCM)** | **Clients** (follows their instructions) | **Commission** |
| **Local** | **Own account** | Trading profits |

All participants, locals or FCM clients, can be **hedgers, speculators, or arbitrageurs** (Chapter 1).

### 9.2 Speculators by Holding Period
| Type | Holding period | Objective |
|---|---|---|
| **Scalper** | **Minutes** | Profit from very short-term trends and small price changes; supplies liquidity (often market-making) |
| **Day trader** | **Less than one trading day** | Avoid **overnight news risk** |
| **Position trader** | Much longer (days to months) | Profit from **major market moves** |

(Today high-frequency trading firms do the job of the old floor scalpers electronically.)

### 9.3 Order Types — Complete Taxonomy

Let $P$ be the market price, $P_s$ a stop or trigger price, and $P_L$ a limit price.

| Order | Activation | Execution | Guarantees | Typical use |
|---|---|---|---|---|
| **Market** | Immediate | Best available price | **Fill** (not price) | Urgency |
| **Limit** (buy at $P_L$) | Immediate | Only at $P_L$ **or better** (≤ $P_L$ to buy, ≥ $P_L$ to sell) | **Price** (not fill) | Price discipline; passive liquidity |
| **Stop / stop-loss** (sell at $P_s < P$) | When a bid/ask trades at $P_s$ **or less favorable** | Becomes a **market order** | Activation (not price; slippage in gaps) | **Limit losses** on an existing position |
| **Stop-limit** ($P_s$, $P_L$) | When a bid/ask occurs at $P_s$ or less favorable | Becomes a **limit order** at $P_L$ | Price bound (but may **not fill**) | Loss control with slippage protection |
| **Stop-and-limit** | Stop-limit with $P_s = P_L$ | Limit at $P_s$ | — | — |
| **Market-if-touched (MIT) / board order** | When a trade occurs at the specified price **or more favorable** | Becomes a **market order** | Activation | **Take profits** |
| **Discretionary / market-not-held** | Immediate | Market order, but the broker may **delay** to seek a better price | — | Use broker skill |

**Hull's numerical examples:**
- **Limit buy at \$30:** executed only at **\$30 or less**. There is no guarantee of execution.
- **Stop sell at \$30 when market = \$35:** becomes a sell (market) order **when and if** the price falls to \$30.
- **Stop-limit buy, stop \$40 / limit \$41, market = \$35:** once there is a bid or ask at \$40, it becomes a **limit buy at \$41**.

**Stop vs. MIT (the key distinction):** both become market orders when a trigger is hit. The difference is **direction relative to the current price**:

```
For a LONG position being closed (sell orders):
  price ↑  ── MIT sell @ 40   (triggered by FAVORABLE move: locks in profit)
  price    ── current 35
  price ↓  ── STOP sell @ 30  (triggered by UNFAVORABLE move: limits loss)

For a SHORT position being closed (buy orders):
  price ↑  ── STOP buy @ 40   (unfavorable for a short)
  price ↓  ── MIT buy @ 30    (favorable for a short)
```

### 9.4 Time-in-Force Conditions
| Condition | Meaning | In Hull? |
|---|---|---|
| **Day order** | **Default**; expires at the end of the trading day | ✓ |
| **Time-of-day** | Executable only during a specified period of the day | ✓ |
| **Open order / Good-till-canceled (GTC)** | In effect until executed or until trading in the contract ends | ✓ |
| **Fill-or-kill (FOK)** | Executed **immediately on receipt, in full, or not at all** | ✓ |
| **Immediate-or-cancel (IOC)** | Fill whatever is possible immediately; cancel the rest (partial fills allowed, unlike FOK) | Practitioner extension |
| **One-cancels-other (OCO)** | Two linked orders (e.g., MIT profit target + stop-loss); when one fills, the other is canceled. Builds a "bracket" | Practitioner extension |
| **Good-till-date (GTD)** | Active until a specified date | Practitioner extension |

> **Quant insight — orders as options:** A resting **limit order is a free option written to the market.** A limit buy at $P_L$ is economically a short put struck at $P_L$, exercisable by any seller. That is why limit orders suffer **adverse selection** (they are filled exactly when informed traders know the price is going through). A **stop-loss** is a crude attempt to replicate a protective put by *dynamic* trading. It fails in **gaps** (overnight or limit moves), when it fills far below $P_s$.

---

## 10. Section 2.9 — Regulation

### 10.1 The U.S. Regulatory Architecture

```mermaid
flowchart TB
    CONG[U.S. Congress<br/>Commodity Exchange Act; Dodd–Frank 2010]
    CFTC[CFTC — est. 1974<br/>futures, options on futures, swaps]
    SEC[SEC<br/>securities, securities options,<br/>security-based swaps]
    NFA[NFA — est. 1982<br/>self-regulatory organization]
    EX[Exchanges / DCMs<br/>& Clearing Houses / DCOs<br/>front-line self-regulation]
    FCM[FCMs, IBs, CPOs, CTAs, individuals]
    CONG --> CFTC
    CONG --> SEC
    CFTC -->|delegates registration,<br/>membership oversight| NFA
    CFTC -->|oversees rules,<br/>can force discipline| EX
    NFA --> FCM
    SEC <-->|joint jurisdiction:<br/>security futures / mixed swaps| CFTC
```

**Commodity Futures Trading Commission (CFTC, est. 1974), per Hull:**
- **Looks after the public interest.** Ensures **prices are communicated to the public**.
- Requires traders to **report outstanding positions above certain levels** (large-trader reporting; this feeds the weekly *Commitments of Traders* report).
- **Licenses all individuals** who offer futures services to the public: background checks and **minimum capital requirements**.
- Handles **public complaints**, makes sure **disciplinary action** is taken, and can **force exchanges to discipline members** who break exchange rules.
- **Approves new contracts** before trading starts (Summary, p. 66). In practice, exchanges now mostly *self-certify* new contracts, subject to CFTC review.

**National Futures Association (NFA, est. 1982):**
- An organization of **individuals who participate in the futures industry** (a self-regulatory organization). Some CFTC responsibilities were shifted to it.
- Objective: **prevent fraud** and make sure the market works in the **public's best interest**.
- **Monitors trading**, takes **disciplinary action**, and runs an efficient **arbitration system** for disputes.

**Dodd–Frank Act (signed by President Obama, 2010):** expanded the CFTC's role. It is now responsible for rules requiring that **standard OTC derivatives between financial institutions be traded on swap execution facilities (SEFs) and cleared through CCPs** (Section 1.2), plus swap-dealer registration, trade reporting to **swap data repositories**, and anti-manipulation and anti-disruptive-practice rules (e.g., **spoofing** became an explicit offense).

**SEC (practitioner context):** The SEC regulates securities, **options on securities** and indices (e.g., CBOE equity options), and **security-based swaps**. **Security futures** (single-stock futures and narrow-based index futures) are **jointly regulated** by the CFTC and SEC. Broad-based index futures (e.g., S&P 500 futures) are under the CFTC alone.

### 10.2 Trading Irregularities: Cornering the Market

**Mechanics (Hull):**
1. A trader group builds a **huge long futures position** and also tries to **control the supply** of the underlying commodity.
2. As maturity approaches, the group **does not close out**, so open interest can **exceed the deliverable supply**.
3. Shorts realize they **will find it hard to deliver** and become **desperate to close out**, which means buying futures from the cornering group.
4. Result: **large rises in both futures and spot prices**.

**Regulatory remedies (Hull):**
- **Increasing margin requirements**,
- **Imposing stricter position limits**,
- **Prohibiting trades that increase a speculator's open position** ("liquidation-only" trading),
- **Requiring market participants to close out their positions.**

**Hunt brothers (footnote 7):** the attempt to corner **silver in 1979–80**. Between mid-1979 and early 1980, the price rose from **\$6 to \$50 per ounce** (an 8.33× increase, verified). See Section 13.5 for the full story.

**Insider trading and abuse in futures (practitioner context):** For a long time, "insider trading" in commodities was treated differently from securities. Commodity hedgers *legitimately* trade on information about their own business (a farmer knows his crop). Dodd–Frank §753 and **CFTC Rule 180.1** now ban fraud-based manipulation, including trading on **misappropriated** confidential information (e.g., government crop reports before release, or a client's order flow, which is **front-running**). Other banned practices: **wash trades** (trades with yourself that fake volume), **spoofing** (orders placed with intent to cancel), **banging the close**, and **squeezes**.

---

## 11. Section 2.10 — Accounting and Tax

### 11.1 Accounting: Mark-to-Market vs. Hedge Accounting
**General rule:** Changes in a futures contract's market value are recognized **when they occur**, *unless* the contract **qualifies as a hedge**. Then gains and losses are recognized **in the same period as the gains or losses on the hedged item**. This is **hedge accounting**.

**Hull's corn example (verified):**
- December year-end company. **September 2020**: buys **one March 2021 corn futures** (5,000 bu) at **350 ¢/bu**.
- Futures price at **end of 2020**: **370 ¢**. Closed out at **end of February 2021**: **380 ¢**.

| Treatment | 2020 | 2021 | Total |
|---|---|---|---|
| **No hedge accounting** (mark-to-market) | $5{,}000\times(3.70-3.50) = \mathbf{\$1{,}000}$ | $5{,}000\times(3.80-3.70) = \mathbf{\$500}$ | \$1,500 |
| **Hedge accounting** (hedging a Feb 2021 purchase of 5,000 bu) | \$0 | **\$1,500** | \$1,500 |

**Why hedge accounting makes sense:** The futures hedge ensures the *net* price paid for the corn in February 2021 (purchase price less the futures gain) is **close to 350 ¢/bu**. The economic event (the purchase) happens in **2021**, so the hedge gain should hit income in 2021 too. Without hedge accounting, the hedger would show **artificial earnings volatility**: a \$1,000 "profit" in 2020 that is really just an offset to a higher input cost in 2021.

**Standards:**
| Jurisdiction | Older standard | Current standard |
|---|---|---|
| U.S. (FASB) | **FAS 133** | **ASC 815** (amended by ASU 2017-12 to ease hedge accounting) |
| International (IASB) | **IAS 39** | **IFRS 9** (effective 2018; more principles-based, aligned with risk management) |

**Three hedge designations (ASC 815 / IFRS 9):**
| Type | Hedges | Accounting for the derivative's gains and losses |
|---|---|---|
| **Fair value hedge** | Changes in fair value of a recognized asset/liability or firm commitment | Derivative **and** hedged item both marked through P&L, so they offset |
| **Cash flow hedge** | Variability of **forecast** cash flows (e.g., Hull's Feb 2021 corn purchase) | Effective portion goes to **OCI** (other comprehensive income), then is **reclassified** to P&L when the hedged item affects earnings |
| **Net investment hedge** | FX exposure on a foreign subsidiary's net assets | To the **cumulative translation adjustment** in OCI |

Requirements: formal **documentation at inception**, a **highly effective** relationship (historically an 80–125% dollar-offset test under IAS 39; IFRS 9 instead requires an "economic relationship" and a sensible hedge ratio), and ongoing assessment.

### 11.2 Tax (U.S. Rules)
**Two key questions:** (1) the **character** of the gain or loss (**capital** vs. **ordinary income**), and (2) the **timing** of recognition.

| Taxpayer | Capital gains | Capital losses |
|---|---|---|
| **Corporate** | Taxed at the **same rate as ordinary income** | Deductible **only up to capital gains**; **carry back 3 years, forward 5 years** |
| **Noncorporate** | Short-term (held ≤ 1 yr) at ordinary rates; **long-term (held > 1 yr) at max 20%**; plus **3.8%** net investment income tax above income thresholds | Deductible up to capital gains **+ \$3,000 of ordinary income**; **carried forward indefinitely** |

**Futures-specific rules (IRC §1256, "Section 1256 contracts"):**
- **Mark-to-market at year-end:** futures positions are **treated as if closed out on the last day of the tax year**. Unrealized gains are taxed.
- **The 60/40 rule (noncorporate):** gains and losses are treated as **60% long-term and 40% short-term, regardless of holding period**. Blended maximum rate on 60/40 gains ≈ $0.6\times 20\% + 0.4\times 37\% = 26.8\%$ (at the current top ordinary rate), versus 37% for an ordinary short-term gain.
- Noncorporate taxpayers may **carry back net 60/40 losses three years** to offset 60/40 gains from those years.

**Hedging exemption:** Hedging transactions are **exempt** from the 60/40 and mark-to-market rules. **The tax definition of a hedge differs from the accounting definition.** A tax hedge is a transaction entered into **in the normal course of business primarily**:
1. To reduce the risk of **price changes or currency fluctuations** on **property held (or to be held) for producing ordinary income**, or
2. To reduce the risk of **price or interest rate changes or currency fluctuations** on **the taxpayer's borrowings**.

**Requirements and consequences:**
- It must be **clearly identified in a timely manner** in the company's records (generally **same day**) as a hedge.
- Gains and losses are **ordinary income** (not capital), which avoids the capital-loss deduction limits. That is valuable for hedgers that make losses.
- **Timing matches** the recognition of income or expense on the hedged item.

---

## 12. Section 2.11 — Forward vs. Futures Contracts

### 12.1 Table 2.3 — Expanded Comparison

| Feature | Forward | Futures |
|---|---|---|
| Venue | **Private contract between two parties** (OTC) | **Traded on an exchange** |
| Terms | **Not standardized** (custom size, date, asset) | **Standardized** contract |
| Delivery date | **Usually one specified delivery date** | **Range of delivery dates** (delivery period) |
| Settlement | **Settled at end of contract** | **Settled daily** (marked to market) |
| Ending | **Delivery or final cash settlement usually takes place** | **Usually closed out prior to maturity** |
| Credit risk | **Some credit risk** (reduced by CSAs and CCPs post-2008) | **Virtually no credit risk** (clearing house + margin) |
| Counterparty | Known bilateral counterparty | Anonymous; clearing house is legal counterparty |
| Liquidity / exit | Must negotiate unwind or offset with counterparty | Instant offset in the market |
| Price transparency | Dealer quotes | Public, real-time |
| Margin | Collateral per CSA (VM earns interest; IM if UMR applies) | IM + daily VM (VM = settlement, no interest) |
| Price relation | $F^{\text{fwd}}_0 = \mathbb{E}^{T}[S_T]$ (T-forward measure) | $F^{\text{fut}}_0 = \mathbb{E}^{Q}[S_T]$ (risk-neutral measure) |
| Regulation | Swap/forward rules (Dodd–Frank, EMIR; FX forwards partly exempt) | CFTC (U.S.), exchange rules |

### 12.2 Profits from Forward and Futures Contracts (Hull's GBP Example — verified)
- 90-day forward rate = 90-day futures price = **1.2000 USD/GBP**.
- **Trader A:** long **£1 million** in a 90-day **forward**.
- **Trader B:** long **£1 million** in 90-day **futures**. Each CME GBP futures contract is **£62,500**, so B needs $1{,}000{,}000/62{,}500 = \mathbf{16}$ contracts.
- Spot in 90 days = **1.4000**.

$$\text{Total gain (both)} = 1{,}000{,}000 \times (1.4000 - 1.2000) = \mathbf{\$200{,}000}$$

- **A** receives the whole \$200,000 **on day 90**.
- **B** receives the same \$200,000 **spread over the 90 days**: losses on some days, gains on others, netting to \$200,000.
- **Ignoring interest, the totals are identical.** Including interest on daily flows, they differ by the financing of the path, which leads to the convexity analysis in Section 13.1.

### 12.3 Foreign Exchange Quote Conventions
| Market | Convention for USD pairs |
|---|---|
| **Futures** | **Always USD (or US cents) per unit of foreign currency** |
| **Spot & forward** | Same as spot market convention: **USD per unit** for **GBP, EUR, AUD, NZD**; **foreign currency per USD** for other majors (CAD, JPY, CHF, …) |

**CAD example (verified):** A futures quote of **0.7500 USD per CAD** corresponds to a forward quote of
$$\frac{1}{0.7500} = \mathbf{1.3333\ \text{CAD per USD}}$$
(This convention is tested directly in Q2.4 and Q2.13.)

---

## 13. Advanced Quantitative & Practitioner Extensions

### 13.1 The Mathematics of Daily Settlement: Why Futures ≠ Forwards When Rates Are Stochastic

#### (a) Deterministic rates: futures = forward (Cox–Ingersoll–Ross 1981; Hull Ch. 5 Technical Note)
Let the daily interest rate be a constant $\delta$ per day, $n$ days to maturity, futures prices $F_0, F_1, \ldots, F_n = S_T$.

**Strategy:**
1. At the end of day 0, go long $e^{\delta}$ futures contracts.
2. At the end of day $i$, increase the position to $e^{(i+1)\delta}$ contracts.

The gain on day $i$ is $(F_i - F_{i-1})e^{i\delta}$. Compounded to day $n$ it becomes $(F_i - F_{i-1})e^{i\delta}e^{(n-i)\delta} = (F_i - F_{i-1})e^{n\delta}$. Summing (telescoping):
$$\sum_{i=1}^{n}(F_i - F_{i-1})e^{n\delta} = (F_n - F_0)e^{n\delta} = (S_T - F_0)e^{rT}$$
Add an investment of $F_0$ in a riskless bond (worth $F_0e^{rT}$ at $T$). The total terminal value is $S_T e^{rT}$ for an initial outlay of $F_0$.

A forward version (buy $e^{rT}$ forwards at $G_0$, invest $G_0$) gives the same $S_T e^{rT}$ for an outlay of $G_0$. **By no-arbitrage, $F_0 = G_0$.** The argument works whenever the rate path is **known in advance**, so daily re-sizing ("tailing") can be planned ahead.

#### (b) Stochastic rates: measure-theoretic formulas
Let $B_t = e^{\int_0^t r_s ds}$ be the money-market account, $D_T = 1/B_T$, and $P(0,T) = \mathbb{E}^Q[D_T]$.
- **Futures price** (a continuously resettled contract with zero value): $F^{\text{fut}}_0 = \mathbb{E}^Q[S_T]$, because a futures price is a **$Q$-martingale**.
- **Forward price** (one payment at $T$, zero initial value): $\mathbb{E}^Q[D_T(S_T - G_0)] = 0$, so
$$G_0 = \frac{\mathbb{E}^Q[D_T S_T]}{\mathbb{E}^Q[D_T]} = \mathbb{E}^{T}[S_T]$$

Using $\mathbb{E}[XY] = \mathbb{E}[X]\mathbb{E}[Y] + \text{Cov}(X,Y)$:
$$\boxed{F^{\text{fut}}_0 - G_0 = -\frac{\text{Cov}^Q\!\left(S_T,\ D_T\right)}{P(0,T)}}$$

| Correlation of $S$ with rates $r$ | $\text{Cov}(S_T, D_T)$ | Result | Intuition |
|---|---|---|---|
| **Positive** | Negative (high $S$ ↔ high $r$ ↔ low $D$) | $F^{\text{fut}} > G$ | Long futures gains arrive when rates are **high** (reinvested at high rates) and losses when rates are **low** (financed cheaply). The long futures is worth more than a forward, so its price is bid up. |
| **Zero / deterministic rates** | 0 | $F^{\text{fut}} = G$ | Part (a) |
| **Negative** (e.g., bond prices vs. rates) | Positive | $F^{\text{fut}} < G$ | Gains arrive when rates are low; a forward is preferred |

#### (c) Closed-form Gaussian illustration (verified in Python; Monte Carlo agrees)
Model: $dS/S = r\,dt + \sigma_S dW_1$, $r_t = r_0 + \sigma_r W_2(t)$ (Ho–Lee/Merton short rate), $dW_1dW_2 = \rho\,dt$. Then:
$$G_0 = \frac{S_0}{P(0,T)},\quad P(0,T) = e^{-r_0T + \sigma_r^2T^3/6}, \qquad \frac{F^{\text{fut}}_0}{G_0} = \exp\!\left(\tfrac{1}{2}\rho\,\sigma_S\sigma_r T^2\right)$$

With $S_0 = 100$, $r_0 = 4\%$, $\sigma_S = 30\%$, $\sigma_r = 1\%$ (100 bp/yr normal vol), $T = 1$:

| $\rho$ | Forward $G_0$ | Futures $F_0$ | $F - G$ | In bp of price |
|---|---|---|---|---|
| +0.9 | 104.0793 | 104.2199 | **+0.1406** | +13.5 |
| +0.5 | 104.0793 | 104.1574 | +0.0781 | +7.5 |
| 0.0 | 104.0793 | 104.0793 | 0.0000 | 0 |
| −0.9 | 104.0793 | 103.9389 | **−0.1404** | −13.5 |

The effect is **tiny for short maturities** (Hull: "the difference can usually be ignored"), but it **grows with $T^2$**: at $T = 5$ and $\rho = 0.9$ it is $\tfrac12(0.9)(0.3)(0.01)(25) = 3.375\%$, i.e., about 338 bp.

#### (d) Interest rate futures: the convexity adjustment (preview of Ch. 6)
For **interest rate futures** (formerly **Eurodollar**, now **3-month SOFR futures**), the underlying *is* the rate, so the correlation is perfect. A short futures position (the natural hedge against rising rates) gains when rates rise and that cash is reinvested at high rates. Futures **rates** therefore sit **above** forward rates. Under the Ho–Lee model (Hull Ch. 6):
$$\text{Forward rate} = \text{Futures rate} - \tfrac{1}{2}\sigma^2 T_1 T_2$$
where $T_1$ is the futures maturity, $T_2$ the end of the rate period, and $\sigma$ the annual SD of the short-rate change.

**Hull's example (verified):** $\sigma = 0.012$, $T_1 = 8$, $T_2 = 8.25$:
$$\tfrac12(0.012)^2(8)(8.25) = 0.004752 = \mathbf{47.5\ bp}$$
At $T_1 = 2$, $T_2 = 2.25$, $\sigma = 0.01$: only **2.25 bp**. The adjustment is **quadratic in maturity**.

**Mean reversion (Vasicek / Hull–White / CIR intuition):** With mean reversion speed $a$, the variance of the integrated short rate grows more slowly than $T^3$, because shocks decay at rate $e^{-at}$. So the convexity adjustment for long maturities is **smaller** than the Ho–Lee value. In CIR-type models, rate volatility is proportional to $\sqrt{r}$, so the adjustment also **shrinks when rates are low**. Practitioners calibrate the adjustment to swaption volatilities and the SOFR futures-vs-OIS-swap basis.

### 13.2 Embedded Delivery Options: Cheapest-to-Deliver, Quality, Timing, Wild Card

**Principle:** Every choice the exchange leaves open belongs to the **short**. Options have non-negative value, so:
$$F^{\text{fut}}_0 = F^{\text{fwd}}_{0,\text{CTD}} - \underbrace{V_{\text{quality}} + V_{\text{timing}} + V_{\text{wild card}} + V_{\text{location}} + V_{\text{end-of-month}}}_{\text{value of short's embedded options} \;\ge\; 0}$$
The short is **long** these options and the long is **short** them. The long must be paid for writing them, through a **lower futures price** (Q2.5).

#### (a) Quality option → Cheapest-to-Deliver (CTD)
For Treasury bond futures the short receives **(Futures quote × Conversion factor) + Accrued interest** and delivers the bond that **minimizes**
$$\text{Delivery cost}_j = \text{Quoted bond price}_j - F \times CF_j$$

**Toy example (verified),** futures quote $F = 101.80$:

| Bond | Quoted price | CF | $F\times CF$ | Cost = Price − $F\times CF$ |
|---|---|---|---|---|
| A | 112.50 | 1.10 | 111.98 | 0.520 |
| B | 105.00 | 1.03 | 104.854 | **0.146 ← CTD** |
| C | 98.00 | 0.96 | 97.728 | 0.272 |

Conversion factors price every bond at a 6% yield. When yields are **above 6%**, high-duration (long, low-coupon) bonds tend to be CTD; **below 6%**, low-duration bonds do. A *change* in CTD as yields move is a **switch option** for the short (an exchange option on bond spreads), which is valuable when the yield curve is volatile.

**Commodities:** same logic with grade differentials (corn No. 1/2/3 Yellow) and location differentials (FCOJ warehouses). If the exchange's fixed differentials don't track market differentials, the short delivers whatever grade or location is cheapest in the market.

#### (b) Timing option
The short picks the **day** within the delivery month. Rule of thumb: if **carry** (coupon or convenience yield − financing cost) is **positive**, deliver **late**; if negative, deliver **early**. For a high-carry asset (e.g., bonds with coupon > repo rate) the short typically delivers **at the end** of the month.

#### (c) Wild card option (CBOT Treasury futures)
- Futures trading **stops at 2:00 p.m.** Chicago time, and the **invoice price is fixed at the 2:00 p.m. settlement**.
- The short can **file a delivery notice up to 8:00 p.m.** that same day.
- If bond prices **fall** between 2:00 and 8:00 p.m. (e.g., on news), the short **files notice**, buys the bond cheaper in the cash market, and delivers at the higher 2:00 p.m. price. If prices rise, the short waits and the option rolls to the next day.
- Repeated each day of the delivery period, this is a **strip of daily options**.
- **End-of-month option:** after the last trading day, the futures price is fixed but delivery can continue for several business days, which gives the short a further option to pick the cheapest bond at fixed invoice prices.

#### (d) Empirical magnitude
Studies of Treasury futures generally find the combined delivery option worth from a few ticks up to about a point (per \$100 face), higher when yields are near the 6% notional coupon (where CTD switches are most likely) and in volatile markets.

### 13.3 CCP Default Management Waterfall & Systemic Concentration Risk

```
  Loss on defaulting member's portfolio after close-out / auction
  ▼
  ┌─────────────────────────────────────────────────────────────┐
  │ 1. Defaulter's INITIAL MARGIN                               │  "defaulter pays"
  ├─────────────────────────────────────────────────────────────┤
  │ 2. Defaulter's DEFAULT FUND contribution                    │
  ├─────────────────────────────────────────────────────────────┤
  │ 3. CCP's own capital: "SKIN-IN-THE-GAME" (SITG), tranche 1  │  CCP incentive alignment
  ├─────────────────────────────────────────────────────────────┤
  │ 4. SURVIVING MEMBERS' default fund contributions (mutualized)│  loss mutualization
  ├─────────────────────────────────────────────────────────────┤
  │ 5. CCP capital tranche 2 (some CCPs)                        │
  ├─────────────────────────────────────────────────────────────┤
  │ 6. ASSESSMENT POWERS: cash calls on survivors (often capped,│  unfunded
  │    e.g., 1–3× DF contribution)                              │
  ├─────────────────────────────────────────────────────────────┤
  │ 7. RECOVERY TOOLS: VM gains haircutting (VMGH),             │  "end of waterfall"
  │    partial / full TEAR-UP of contracts, IM haircutting      │
  │    (contentious)                                            │
  ├─────────────────────────────────────────────────────────────┤
  │ 8. RESOLUTION by authorities                                │
  └─────────────────────────────────────────────────────────────┘
```

**Numerical walk-through (verified),** all figures \$ million. Close-out loss = 400, defaulter IM = 150, defaulter DF = 30, SITG = 20, survivors' DF = 200, assessments up to 200:

| Layer | Available | Used | Remaining loss |
|---|---|---|---|
| Defaulter IM | 150 | 150 | 250 |
| Defaulter DF | 30 | 30 | 220 |
| CCP SITG | 20 | 20 | 200 |
| Survivors' DF | 200 | **200 (fully exhausted)** | 0 |
| Assessments | 200 | 0 | 0 |

Survivors lose **their entire default fund** and must **replenish** it, a hit that lands exactly in a stress period (procyclical contagion). A loss of 600 would also use the full 200 of assessments, and anything beyond that would go to VMGH or tear-up.

**Definitions:**
- **Cover-2 standard (CPMI–IOSCO PFMI):** a systemically important CCP must hold prefunded resources (default fund + SITG) able to cover the default of the **two members (and affiliates) with the largest exposures** under **extreme but plausible** market conditions.
- **VM gains haircutting (VMGH):** the CCP pays members who are *owed* VM only a fraction of their gains, while members who owe VM still pay in full. Losses are allocated to "winners." This is a way to preserve the CCP's matched book.
- **Tear-up:** the CCP terminates (part of) the contracts opposite the defaulter's unauctionable portfolio at a set price, which forcibly restores a matched book.

**Systemic concerns about CCPs (Hull, *J. Derivatives*, 2012; "CCPs, Their Risks and How They Can Be Reduced"):**
1. **Concentration:** CCPs become **too-big-to-fail** nodes. Clearing mandates have moved risk from many bilateral links into a few CCPs.
2. **Procyclical margin:** IM models raise margin when volatility spikes (March 2020 COVID; 2022 energy crisis, when European energy firms faced billions in margin calls), which drains liquidity exactly when it is scarce.
3. **Member–CCP interdependence:** the same large banks are clearing members of every major CCP. A default at one CCP can cause losses at all of them.
4. **Historical CCP failures and near-failures:** Caisse de Liquidation (Paris, sugar, 1974); Kuala Lumpur Commodity Clearing House (palm oil, 1983); Hong Kong Futures Guarantee Corporation (1987 crash). In 2018, the default of a single Nasdaq Clearing member (Nordic power spreads) used up roughly two-thirds of the mutualized default fund. In 2022, during the nickel short squeeze (price above \$100,000/t), the **LME cancelled trades** to protect members and its clearing house.
5. **Moral hazard:** small SITG weakens the CCP's incentive to set prudent margins, which is the subject of the "skin-in-the-game" debate.

### 13.4 Bilateral Close-Out Netting, VaR/SIMM Initial Margin, MPOR & Wrong-Way Risk

#### (a) Close-out netting math
With trades of value $V_1, \ldots, V_n$ to the bank against one counterparty:
$$E_{\text{no netting}} = \sum_i \max(V_i, 0), \qquad E_{\text{netting}} = \max\Big(\sum_i V_i,\ 0\Big) \le E_{\text{no netting}}$$
The inequality follows from the subadditivity of $\max(\cdot,0)$.

**Example (verified):** $V = (+10, -7, +4, -6, +3)$ \$m.
- Without netting, the bank is a creditor for $10+4+3 = \mathbf{17}$ and must **pay** the 13 it owes in full to the bankrupt estate ("cherry-picking" by the liquidator).
- With ISDA close-out netting, exposure $= \max(10-7+4-6+3, 0) = \mathbf{4}$.
- **Net-to-gross ratio (NGR)** $= 4/17 = 0.235$, a 76.5% reduction. Basel's CEM/SA-CCR formulas give credit for this through NGR-type factors.

**With collateral $C$:** $E = \max(V - C, 0)$. With threshold $H$ and MTA, collateral called is $\max(V - H, 0)$ rounded to MTA increments, so uncollateralized exposure is up to $H + \text{MTA}$.

#### (b) Margin Period of Risk (MPOR)
After the last successful margin call, it takes time to (i) notice non-payment, (ii) declare default (grace periods), (iii) hedge or auction the portfolio. Over this **MPOR** the portfolio can move against the surviving party *with no new collateral coming in*. Q2.27 tests exactly this.

| Setting | Typical MPOR |
|---|---|
| Exchange futures (daily or intraday VM, CCP) | 1–2 days |
| CCP-cleared OTC swaps | 5 days |
| Bilateral uncleared (UMR IM) | **10 days** |
| Basel CVA/SA-CCR, large or illiquid netting sets (>5,000 trades, disputes) | 20 days |

**Brownian approximation:** If portfolio value changes have daily SD $\sigma_d$, then over MPOR $\tau$ days:
- **Expected exposure** $\text{EE} = \mathbb{E}[\max(\Delta V,0)] = \sigma_d\sqrt{\tau}\,\phi(0) = 0.3989\,\sigma_d\sqrt{\tau}$
- **99% potential future exposure** $\text{PFE}_{99} = 2.326\,\sigma_d\sqrt{\tau}$

#### (c) VaR-based initial margin
$$\text{IM} = z_{\alpha}\,\sigma_{\text{annual}}\sqrt{\tfrac{\text{MPOR}}{252}}\times\text{Notional}$$
**Example (verified)**, \$10m notional, $\sigma = 20\%$, $\alpha = 99\%$ ($z = 2.3263$):

| MPOR | IM |
|---|---|
| 2 days (futures-like) | **\$414,495** |
| 5 days (cleared OTC) | **\$655,374** |
| 10 days (uncleared UMR) | **\$926,839** |

10-day IM is $\sqrt{5} = 2.236\times$ the 2-day IM. This **square-root-of-time** penalty is one reason UMR pushes trading toward clearing.

#### (d) ISDA SIMM — structure
SIMM is a **sensitivity-based parametric VaR** (an industry-standard model, recalibrated annually and validated by regulators):
1. Compute sensitivities: **delta** (e.g., PV01 per tenor and currency), **vega**, **curvature** (a proxy for gamma).
2. **Weighted sensitivity** $WS_k = RW_k \times s_k$, where risk weights $RW_k$ are calibrated to a **99%, 10-day** stressed move.
3. **Within a bucket:** $K_b = \sqrt{\sum_k WS_k^2 + \sum_{k\ne l}\rho_{kl}WS_kWS_l}$
4. **Across buckets:** $\text{IM}_{\text{class}} = \sqrt{\sum_b K_b^2 + \sum_{b\ne c}\gamma_{bc}S_bS_c}$, where $S_b$ is the weighted sensitivity of bucket $b$ capped at $\pm K_b$.
5. **Across risk classes** (IR, credit qualifying/non-qualifying, equity, commodity, FX): $\text{SIMM} = \sqrt{\sum_r \text{IM}_r^2 + \sum_{r\ne s}\psi_{rs}\text{IM}_r\text{IM}_s}$, then summed across product classes.

**UMR mechanics:** IM is exchanged **gross** (both sides post, two-way), held at a **third-party custodian**, not rehypothecable, with an **IM threshold of up to €50m/\$50m** per group pair and a combined **MTA of €500k/\$500k**.

#### (e) Wrong-way risk (WWR)
Exposure to a counterparty is **positively correlated with its default probability**.
- **General WWR:** macro factors drive both (e.g., an EM bank that has sold USD forward to you: if its local currency collapses, your exposure rises just as its solvency falls).
- **Specific WWR:** a structural link (e.g., buying a put on Company X's shares *from Company X*, or CDS protection on a bank's sovereign written by that bank; LTCM-style collateral posted in correlated assets).
- **Collateral WWR:** collateral whose value falls when the counterparty defaults (e.g., a counterparty posting its own bonds). Haircuts and eligibility rules exclude this.
- With WWR, standard EE (computed assuming independence) **understates** CVA. Basel applies an **alpha multiplier of 1.4** in exposure models partly for this.

### 13.5 Market Manipulation: Corners, Squeezes & Surveillance

#### (a) Corner economics
Let deliverable supply be $D$, the manipulator's long futures position $L > D$, and its holdings of the physical $H \approx D$. At expiry, shorts owe $L$ units but only $D - H \approx 0$ is available from others. Shorts must either
- **buy back futures from the manipulator** at whatever price it demands, or
- **bid up the physical** (which the manipulator owns) to deliver it.

The manipulator's profit is the **squeeze premium** on $L$, minus the cost of **unwinding $H$ afterwards**. Prices typically **collapse** after the squeeze (a "**burying the corpse**" problem). Successful corners are rare because the manipulator must eventually sell the physical stock into a falling market. Multiple deliverable grades and locations (Section 3.1) are a structural defense because they enlarge $D$.

#### (b) Hunt brothers' silver (1979–80)
- Nelson Bunker and William Herbert Hunt (with Saudi partners) built **enormous physical silver holdings plus long COMEX/CBOT futures**, **taking delivery** instead of rolling, which drained exchange warehouses.
- Silver rose from about **\$6/oz (mid-1979) to about \$50/oz (January 1980)**, per Hull footnote 7.
- **Regulatory response, exactly as in Hull's list:** COMEX raised margins and in January 1980 adopted **"Silver Rule 7"** (limits on leveraged positions) and then **liquidation-only trading**. New longs were banned.
- The price collapsed. On **"Silver Thursday" (March 27, 1980)** the Hunts failed to meet a margin call of more than \$100 million, which threatened their brokers. A bank consortium arranged a rescue loan. The Hunts were later found liable for manipulation and went bankrupt.

#### (c) Sumitomo copper (1990s; Yasuo Hamanaka, "Mr. Five Percent")
- Hamanaka, chief copper trader at Sumitomo Corporation, used **dominant LME positions plus physical warehouse stocks** over about a decade to keep copper prices and **backwardation** artificially high.
- When the scheme unraveled in **June 1996**, Sumitomo announced losses of about **\$1.8 billion**, later revised to about **\$2.6 billion**. The CFTC fined Sumitomo **\$150 million** (1998). Hamanaka was jailed in Japan.
- **Lessons:** off-exchange OTC positions plus physical control can evade exchange position limits. LME reforms followed (position transparency, lending rules for dominant positions).

#### (d) Other cases
- **Ferruzzi soybeans (1989):** CBOT emergency order forcing an Italian conglomerate to reduce its July soybean position.
- **Spoofing:** **Navinder Sarao** (E-mini S&P layering, linked by prosecutors to the May 6, 2010 Flash Crash) and large bank precious-metals spoofing settlements (e.g., JPMorgan's \$920 million in 2020).
- **LME nickel squeeze (2022):** a massive short (Tsingshan) facing a surge in prices, after which the LME **cancelled trades**. This showed how exchanges can fall back on extreme recovery tools.

#### (e) Surveillance toolkit
| Tool | Purpose |
|---|---|
| **Large-trader reporting** (CFTC Form 40, daily position reports) | Identify concentrated positions |
| **Commitments of Traders (COT)** report (weekly) | Public transparency of positions by trader type |
| **Speculative position limits** and **accountability levels** | Cap market power, especially in the spot month |
| **Hedge exemptions** | Allow bona fide hedgers to exceed limits |
| **Emergency powers** (raise margins, liquidation-only, forced reduction) | Break corners in progress |
| **Trade-surveillance algorithms** (order-to-trade ratios, cancellation patterns, cross-market analysis) | Detect spoofing, layering, wash trading, banging the close |

### 13.6 Tax & Hedge-Accounting Asymmetry: The Timing Mismatch

The **accounting** hedge definition (ASC 815 / IFRS 9) and the **tax** hedge definition (IRC §1221 / Treas. Reg. §1.1221-2) are **independent**. A transaction can qualify as a hedge for one and not the other, which causes **book–tax timing differences** (and **deferred tax** entries).

**Extend Hull's corn example:** futures gain \$1,000 in 2020 and \$500 in 2021 (verified above).

| Scenario | Book (P&L) 2020 | Book 2021 | Tax 2020 | Tax 2021 | Consequence |
|---|---|---|---|---|---|
| **A. Accounting cash-flow hedge + tax hedge identified** | \$0 (gain to OCI) | \$1,500 (reclassified, embedded in cost of corn) | \$0 | \$1,500 ordinary | Aligned. No mismatch |
| **B. Accounting hedge, but NOT identified as a tax hedge** (e.g., missed same-day identification) | \$0 | \$1,500 | **\$1,000** (§1256 year-end MTM) | \$500 | **Tax paid before book income**: deferred tax asset; cash tax leakage |
| **C. No accounting hedge (documentation failed), tax hedge OK** | **\$1,000** | \$500 | \$0 | \$1,500 | Earnings volatility; deferred tax liability |
| **D. Neither** | \$1,000 | \$500 | \$1,000 (60/40 for noncorporate, capital for corporate) | \$500 | Earnings volatility **and** capital character (losses restricted) |

**Key asymmetries to master:**
1. **Timing:** Cash-flow hedge accounting **defers** derivative gains in OCI until the hedged forecast transaction hits earnings. §1256 **accelerates** recognition to year-end. The futures VM cash has already been received (or paid) daily. **Three different clocks run at once: cash (daily), tax (year-end), book (when the hedged item hits earnings).**
2. **Character:** A failed tax hedge on a *loss* produces a **capital loss**, deductible by a corporation only against capital gains. A hedger that loses on futures and gains on inventory (ordinary income) can end up **taxed on the ordinary gain while unable to deduct the capital loss**. That is a **whipsaw**.
3. **Liquidity:** Daily VM means the hedge's losses are paid in cash **now**, while the offsetting gain on the hedged item comes in cash **later**. This is the Metallgesellschaft (1993) problem (Ch. 3): an economically sound hedge can create a funding crisis, made worse by accounting that shows huge interim losses.
4. **IFRS 9 vs. ASC 815:** Under ASC 815 (post-ASU 2017-12), the *entire* change in a qualifying cash-flow hedge's fair value goes to OCI, with no separate ineffectiveness in P&L. Under IFRS 9, the **over-hedged** portion (ineffectiveness) still goes to P&L (the "lower-of" test on the cash-flow hedge reserve).

---

## 14. Complete Worked Solutions to All Practice Questions (2.1–2.27)

Every numerical answer below was checked in Python (see the verification note at the top).

---

### Question 2.1
**Problem:** You enter a **short** futures contract to sell July silver at **\$17.20/oz**. Contract size **5,000 oz**, initial margin **\$4,000**, maintenance margin **\$3,000**. What price change leads to a margin call? What happens if you don't meet it?

**Solution:**
- A margin call happens when the account has lost $\text{IM} - \text{MM} = 4{,}000 - 3{,}000 = \$1{,}000$.
- A short loses when the price **rises**. Loss per \$1 rise $= 5{,}000$, so
$$\Delta F = \frac{1{,}000}{5{,}000} = \$0.20 \;\Longrightarrow\; F^{*} = 17.20 + 0.20 = \mathbf{\$17.40\ per\ ounce}$$
- A margin call is issued when the price rises above \$17.40. You must then deposit enough to bring the account **back to \$4,000** (the initial margin).
- **If you don't meet the call, the broker closes out your position** by buying one July silver contract. You remain liable for any deficit.
- *Leverage context:* IM is $4{,}000/(5{,}000\times17.20) = 4.65\%$ of notional, so a 1.16% price move triggers a call.

---

### Question 2.2
**Problem:** In **September 2021** a company goes **long one May 2022 crude oil futures** at **\$48.30/bbl**. It closes out in **March 2022** at **\$50.50**. The price at the **end of December 2021** is **\$49.10**. Contract size is **1,000 bbl**. Total profit? When realized? How is it taxed if the company is (a) a hedger, (b) a speculator? December 31 year-end.

**Solution:**
$$\text{Total profit} = 1{,}000 \times (50.50 - 48.30) = \mathbf{\$2{,}200}$$
**Realization:** Because of daily settlement, the cash is realized **day by day** between September 2021 and March 2022. Split at year-end:
- Sep–Dec 2021: $1{,}000\times(49.10 - 48.30) = \mathbf{\$800}$
- Jan–Mar 2022: $1{,}000\times(50.50 - 49.10) = \mathbf{\$1{,}400}$

**(a) Hedger:** The **entire \$2,200 is taxed in 2022**, when the hedged transaction (presumably a purchase of oil in or near May 2022) is recognized. It is **ordinary income**. (If it also qualifies for hedge accounting, the full \$2,200 is recognized for accounting purposes in 2022.)

**(b) Speculator:** Under the futures mark-to-market rule, the position is treated as **closed out on December 31, 2021**:
- **\$800 taxed in 2021**, **\$1,400 taxed in 2022**.
- A **corporate** speculator gets **capital gains** treatment (same rate as ordinary income, but relevant for loss offsets). A **noncorporate** speculator would apply the **60/40 rule**: for 2021, $0.6\times800 = \$480$ long-term and $0.4\times800 = \$320$ short-term.

---

### Question 2.3
**Problem:** What does a **stop order to sell at \$2** mean? When might it be used? What does a **limit order to sell at \$2** mean? When might it be used?

**Solution:**
- **Stop order to sell at \$2:** placed when the market is *above* \$2. If a bid or ask reaches **\$2 or lower**, it becomes a **market order to sell**, and the fill may be **below \$2** in a fast or gapping market.
  - **Use:** to **limit losses** (or protect profits) on an existing **long** position: "get me out if the price falls to \$2."
- **Limit order to sell at \$2:** can be executed **only at \$2 or higher** (the price must be equal or more favorable). Execution is **not guaranteed**.
  - **Use:** typically placed when the price is *below* \$2, by a trader who wants to sell **only if** the market rallies to a target (to take profits on a long, or to enter a short at a good level). It guarantees the price but not the fill.

| | Stop sell @ \$2 | Limit sell @ \$2 |
|---|---|---|
| Market price when placed (typical) | Above \$2 | Below \$2 |
| Triggered by | Price **falling** to \$2 | Price **rising** to \$2 |
| Execution price | Market price (can be < \$2) | ≥ \$2 only |
| Purpose | Loss control | Profit-taking / price discipline |

---

### Question 2.4
**Problem:** What differences exist in the way prices are quoted in the FX futures, FX spot, and FX forward markets?

**Solution:**
- **FX futures** (with USD as one currency): **always** quoted as **USD (or US cents) per unit of foreign currency**.
- **FX spot and forward:** quoted the **same way as each other**, following spot-market convention:
  - **GBP, EUR, AUD, NZD:** **USD per unit of foreign currency**, directly comparable with futures quotes.
  - **Other majors (CAD, JPY, CHF, etc.):** **foreign currency per USD**, the **reciprocal** of the futures convention.
- **Example:** a CAD futures quote of 0.7500 USD/CAD equals a forward-style quote of $1/0.75 = 1.3333$ CAD/USD.

---

### Question 2.5
**Problem:** The short sometimes has options about the precise asset delivered, where, when, and so on. Do these options increase or decrease the futures price? Explain.

**Solution:** They **decrease** the futures price.
- Every option the exchange leaves open (**quality/grade, location, timing**, and in Treasuries the **wild card** and **end-of-month** options) is exercised by the **short** to its own advantage and so to the **long's disadvantage**.
- An option has non-negative value, so the short holds a **valuable asset** and the long has effectively **written** it.
- To make both sides willing to trade, the long must be compensated. The futures price the long agrees to pay must be **lower** than it would be with no options:
$$F^{\text{with options}} = F^{\text{no options}} - V_{\text{options}} \le F^{\text{no options}}$$
- In equilibrium the futures price tracks the **cheapest-to-deliver** grade/location/timing (Section 13.2).

---

### Question 2.6
**Problem:** Explain how margin accounts protect futures traders against the possibility of default.

**Solution:**
1. **Initial margin as a buffer:** Each trader deposits funds sized (by volatility) to cover a large one-day adverse move, so the clearing house is about 99% confident margin covers losses.
2. **Daily settlement:** Gains and losses are settled **every day** (sometimes intraday). Unpaid losses can never build up beyond roughly **one day's** price move, and each contract's value is reset to zero daily.
3. **Maintenance margin and calls:** When the balance falls below maintenance margin, the trader must restore it to the initial level. **If not, the broker closes out the position**, *before* losses can exceed the remaining margin.
4. **A chain of guarantees:** Client → broker → clearing member → clearing house. Each layer posts margin to the next. **Clearing members** post clearing margin with maintenance = initial, contribute to a **guaranty fund**, and the **clearing house** guarantees performance to everyone.
5. **Result:** A trader with a profitable position is paid from the losing side's margin, without needing to know or assess the counterparty's credit. On major exchanges contracts have always been honored, even on October 19, 1987.

---

### Question 2.7
**Problem:** A trader **buys two July FCOJ futures**. Each contract is **15,000 lb**. Current price **160 ¢/lb**, IM **\$6,000/contract**, MM **\$4,500/contract**. What price change leads to a margin call? Under what circumstances could **\$2,000** be withdrawn?

**Solution:**
- Total exposure $= 2\times15{,}000 = 30{,}000$ lb. Total IM \$12,000, MM \$9,000.
- **Margin call** when loss $> 12{,}000 - 9{,}000 = \$3{,}000$:
$$\Delta F = -\frac{3{,}000}{30{,}000} = -\$0.10/\text{lb} = -10\ \text{¢/lb} \;\Longrightarrow\; F < \mathbf{150\ ¢/lb}$$
  A margin call is triggered if the price **falls by more than 10 ¢, to below 150 ¢/lb**.
- **Withdraw \$2,000** when the balance exceeds IM by \$2,000, i.e., a gain of \$2,000:
$$\Delta F = +\frac{2{,}000}{30{,}000} = \$0.0667/\text{lb} = 6.67\ \text{¢} \;\Longrightarrow\; F = \mathbf{166.67\ ¢/lb}$$
  \$2,000 can be withdrawn if the price **rises by 6.67 ¢ to 166.67 ¢/lb** (assuming no earlier withdrawals or top-ups).

---

### Question 2.8
**Problem:** Show that if the futures price exceeds the spot price during the delivery period there is an arbitrage. Is there an arbitrage if the futures price is below spot?

**Solution:**
- **$F > S$ during delivery:** (1) **Short** a futures contract at $F$; (2) **buy** the asset spot at $S$; (3) **deliver** immediately (the short controls delivery timing). Riskless profit $= F - S > 0$ (less transaction costs). **This is an arbitrage.**
- **$F < S$:** **No clean arbitrage.** The reverse trade (go long futures, take delivery, sell spot) fails because **the long cannot decide when delivery happens, or which grade or location is delivered**. The short chooses, and may deliver at the end of the period or deliver a less valuable grade or location.
  - There is **economic pressure** instead: companies that want to **acquire** the asset find it attractive to go long futures and wait for delivery, which bids the futures price up. Holders of the asset can sell spot and buy futures.
- Together these forces make $F \approx S$ during the delivery period (Section 4).

---

### Question 2.9
**Problem:** Explain the difference between a market-if-touched (MIT) order and a stop order.

**Solution:**
- **Both** become **market orders** once a specified price is reached.
- **MIT:** triggered when the market reaches the specified price **or a more favorable one**. For a sell MIT, the trigger is **above** the current price; for a buy MIT, **below**. It is used to **take profits**.
- **Stop:** triggered when the market reaches the specified price **or a less favorable one**. For a sell stop, the trigger is **below** the current price; for a buy stop, **above**. It is used to **limit losses**.
- *Example:* long at \$35. An MIT sell at \$40 locks in a profit if the price rises; a stop sell at \$30 caps the loss if it falls.

---

### Question 2.10
**Problem:** Explain what a **stop-limit order to sell at 20.30 with a limit of 20.10** means.

**Solution:**
- It is a **sell** order with **stop price 20.30** and **limit price 20.10**. It is placed when the market is above 20.30.
- When a bid or ask occurs at **20.30 or lower** (the stop is hit), it becomes a **limit order to sell at 20.10 or better**: it can fill at any price **≥ 20.10**.
- **Risk:** if the price gaps or falls straight through 20.10, the order may **never execute**, leaving the position open. The trader accepts this in exchange for protection against selling far below 20.10.

---

### Question 2.11
**Problem:** At the end of one day a clearing house member is **long 100 contracts**, settlement price **\$50,000/contract**, original margin **\$2,000/contract**. The next day it clears an additional **20 long contracts** entered at **\$51,000**. Settlement at the end of this day is **\$50,200**. How much must the member add to its margin account with the clearing house?

**Solution:** At the member level, maintenance margin = initial margin, so every component is paid in cash.
1. **Initial margin for the 20 new contracts:** $20\times\$2{,}000 = \mathbf{\$40{,}000}$
2. **Gain on the existing 100 contracts:** $100\times(50{,}200 - 50{,}000) = +\$20{,}000$ (reduces the requirement)
3. **Loss on the new 20 contracts** (first settled against the trade price): $20\times(50{,}200 - 51{,}000) = -\$16{,}000$ (adds to the requirement)

$$\text{Amount to add} = 40{,}000 - 20{,}000 + 16{,}000 = \mathbf{\$36{,}000}$$

---

### Question 2.12
**Problem:** Explain why collateral requirements increased in the OTC market because of regulations introduced since the 2008 crisis.

**Solution:**
1. **Mandatory central clearing:** Most **standardized OTC derivatives between financial institutions** must be cleared through **CCPs**, which require both **initial margin** and **daily variation margin** (plus default fund contributions). Before 2008, many of these trades had no IM and often had VM only with large thresholds, or no collateral at all.
2. **Uncleared margin rules (from 2016):** **Bilaterally cleared** trades between financial institutions must now carry **both VM and IM**. IM is posted **two-way** (gross, both sides) and **segregated with a third party**, so it can't be rehypothecated and must be funded separately by each side.
3. **Calibration:** IM covers a **99%, 10-day** stressed loss (e.g., ISDA SIMM), far more than the old practice of "VM with thresholds."
4. **Why:** regulators wanted to cut **systemic risk** (the Lehman and AIG lessons) by making sure losses are covered by **prefunded collateral** rather than spreading through unsecured exposures.

---

### Question 2.13
**Problem:** The forward price of the **Swiss franc** for delivery in 45 days is **1.1000**. The futures price for delivery in 45 days is **0.9000**. Explain these quotes. Which is better for a trader wanting to **sell** CHF?

**Solution:**
- **Forward 1.1000** follows the spot convention for CHF: **1.1000 CHF per USD**.
- **Futures 0.9000** follows the futures convention: **0.9000 USD per CHF**.
- Convert the forward to USD per CHF: $1/1.1000 = \mathbf{0.9091\ USD/CHF}$.
- A seller of CHF wants the **most USD per CHF**: $0.9091 > 0.9000$, so the **forward is more favorable**. On CHF 1 million, the forward gives about $1{,}000{,}000\times(0.90909 - 0.90000) = \$9{,}091$ more (ignoring daily settlement differences).

---

### Question 2.14
**Problem:** You call your broker and instruct them to **sell one July hogs contract**. Describe what happens.

**Solution:**
1. **Margin:** The broker requires you to deposit **initial margin** in your margin account (cash, or approved securities at a haircut).
2. **Execution:** The broker routes the order (today via electronic matching, e.g., CME Globex; historically to a floor trader in the pit). It is matched with a party wanting to **buy** one July hogs contract, at a price set by the market (or your limit, if you gave one).
3. **Clearing/novation:** The trade is reported to the **clearing house**, which becomes the buyer to you and the seller to the buyer. Your broker (or its clearing member) posts **clearing margin** with the clearing house.
4. **Daily settlement:** Each day your account is credited if the price **falls** (you are short) and debited if it **rises**. If the balance drops below **maintenance margin**, you get a **margin call** to restore it to initial margin; failure means the broker closes you out.
5. **Ending:** You will normally **close out** by buying one July contract before maturity. Otherwise the position is settled under the contract's terms. CME **Lean Hog** futures (40,000 lb) are **cash-settled** against the CME Lean Hog Index, so there is no physical delivery of hogs.

---

### Question 2.15
**Problem:** "Speculation in futures markets is pure gambling. It is not in the public interest to allow speculators to trade on a futures exchange." Discuss.

**Solution:** The statement mixes up the *form* of speculation (a risky bet) with its *function*.
- **Speculators supply liquidity.** Hedgers seldom arrive in exactly offsetting sizes at the same moment (a farmer wants to sell in spring, a miller wants to buy in autumn). Speculators fill the gap and **take on the risk hedgers want to shed**. Without them, hedgers would face wide bid-ask spreads and large price concessions, or could not hedge at all.
- **Risk transfer is economically productive.** Unlike casino gambling, where risk is *created* for entertainment, futures speculation *takes on existing* economic risk (crop prices, energy costs). This lowers producers' and consumers' risk and cost of capital.
- **Price discovery.** Speculators collect and trade on information about supply and demand, which makes futures prices more informative signals for production, storage, and investment decisions.
- **Caveats (the kernel of truth):** Excessive or manipulative speculation can distort prices (corners, squeezes: Hunt brothers, Sumitomo). The answer is **regulation**, not prohibition: **position limits**, **margin requirements**, large-trader reporting, and anti-manipulation enforcement by the CFTC and NFA.
- **Conclusion:** Speculation is **in the public interest**, subject to sensible regulation.

---

### Question 2.16
**Problem:** What would happen if an exchange started trading a contract in which the quality of the underlying asset was incompletely specified?

**Solution:**
- The **short** chooses what to deliver and will always deliver the **cheapest (lowest-quality) acceptable asset**.
- Longs know this, so the futures price falls to reflect the **worst deliverable quality**, possibly well below the price of the standard grade most hedgers care about.
- **Hedgers who want a particular grade** would find the contract **poorly correlated** with their exposure (high **basis risk**), and longs would face **uncertainty** about what they receive.
- Disputes would follow. **Liquidity would dry up**, and the contract would probably **fail** commercially.
- This is why exchanges specify grades carefully (e.g., FCOJ Brix ≥ 62.5; corn No. 2 Yellow with fixed premiums and discounts).

---

### Question 2.17
**Problem:** "When a futures contract is traded on the floor of the exchange, it may be the case that the open interest increases by one, stays the same, or decreases by one." Explain.

**Solution:** Open interest is the number of contracts outstanding (= long positions = short positions). Each trade has a buyer and a seller, each of whom is either **opening** or **closing** a position:

| Buyer | Seller | Effect | ΔOI |
|---|---|---|---|
| Opening a new long | Opening a new short | A new contract is created | **+1** |
| Opening a new long | Closing an existing long | The long position is transferred from seller to buyer | **0** |
| Closing an existing short | Opening a new short | The short position is transferred | **0** |
| Closing an existing short | Closing an existing long | A contract is extinguished | **−1** |

---

### Question 2.18
**Problem:** On **Oct 24, 2022** a company **sells one April 2023 live cattle** futures at **121.20 ¢/lb**. It closes out on **Jan 21, 2023** at **118.30 ¢/lb**. End-of-December 2022 price: **118.80 ¢/lb**. Contract size **40,000 lb**. Total profit? Tax treatment as (a) hedger, (b) speculator? December 31 year-end.

**Solution:** A **short** gains when the price falls.
$$\text{Total profit} = 40{,}000\times(1.2120 - 1.1830) = 40{,}000\times0.029 = \mathbf{\$1{,}160}$$
Split:
- 2022 (to Dec 31): $40{,}000\times(1.2120 - 1.1880) = 40{,}000\times0.024 = \mathbf{\$960}$
- 2023: $40{,}000\times(1.1880 - 1.1830) = 40{,}000\times0.005 = \mathbf{\$200}$

**(a) Hedger** (e.g., hedging a sale of cattle in 2023): the **entire \$1,160 is taxed in 2023** as **ordinary income**, matching the timing of the hedged sale.

**(b) Speculator:** the contract is marked to market at year-end. **\$960 is taxed in 2022 and \$200 in 2023** (capital gains for a corporation; 60/40 treatment for a noncorporate taxpayer, e.g., \$576 long-term / \$384 short-term in 2022).

---

### Question 2.19
**Problem:** A cattle farmer expects to have **120,000 lb** of live cattle to sell in **3 months**. The CME live cattle contract is for **40,000 lb**. How can the farmer hedge? Pros and cons?

**Solution:**
- **Hedge:** **short** $120{,}000/40{,}000 = \mathbf{3}$ **live cattle futures contracts**, choosing the delivery month closest to (but after) the expected sale date. Close out the futures when the cattle are sold.
- If cattle prices **fall**, the loss on the physical sale is offset by the futures gain, and vice versa. The farmer locks in a price close to today's futures price (adjusted for basis).

**Pros:**
- **Reduces uncertainty** about revenue, which helps budgeting, borrowing (lenders like hedged farmers), and survival in price slumps.
- Lets the farmer focus on production rather than price speculation.

**Cons:**
- **Gives up upside**: if prices rise, the futures loss offsets the gain on the cattle.
- **Basis risk:** local cash price vs. futures price, timing mismatch, and grade/location differences mean the hedge is imperfect.
- **Margin/liquidity:** daily settlement may require cash for margin calls *before* the cattle are sold (the Metallgesellschaft issue).
- **Quantity risk:** if the herd weighs more or less than 120,000 lb, the hedge is mismatched.
- **Competitive risk:** if competitors don't hedge and prices rise, the farmer may look worse off than peers (Chapter 3).

---

### Question 2.20
**Problem:** July 2021. A mining company has discovered a small gold deposit. It takes **6 months** to build the mine, and gold is then extracted roughly **continuously for 1 year**. Gold futures delivery months run **every 2 months from August 2021 to December 2022**, **100 oz** per contract. How might the company hedge?

**Solution:**
- **Exposure:** production runs roughly January 2022 to December 2022, with sales spread across those 12 months. The company is **naturally long gold** and needs **short hedges**.
- **Strategy (strip hedge):** estimate monthly production and **short futures across the available delivery months** that match sales: Feb, Apr, Jun, Aug, Oct, Dec 2022 (and Dec 2021 for any early output). Each tranche covers the gold produced in about a 2-month window. For example, if total output is $X$ oz spread evenly, short about $X/(6\times100)$ contracts in each 2022 delivery month.
- **Close out** each tranche as the gold is sold (or **deliver** against the futures if production is of deliverable grade and location).
- **Alternatives and refinements:**
  - **Stack-and-roll:** if the far months are illiquid, put the whole hedge in near months and roll forward (with roll/basis risk).
  - **Hedge only part** of expected output because of **production (quantity) uncertainty**, since geological and construction risks are large for a new mine. Over-hedging turns into speculation if output falls short.
  - Consider **forwards** (customized dates and volumes) or **put options** (which keep the upside) as complements.
- **Risks to manage:** margin calls before revenue exists (the mine isn't producing yet), so the company needs credit lines; and basis risk from timing mismatches within each 2-month window.

---

### Question 2.21
**Problem:** Explain how CCPs work. What are the advantages to the financial system of requiring CCPs for all standardized derivatives transactions between financial institutions?

**Solution:**

**How they work:**
1. Two parties agree an OTC trade and **submit** it to a CCP through clearing members.
2. On acceptance, the CCP **novates**: it becomes **buyer to the seller and seller to the buyer**, carrying both sides' credit risk but no net market risk.
3. Members post **initial margin** (sized to cover a close-out over the margin period of risk at high confidence) and pay or receive **daily (and intraday) variation margin**. They also contribute to a **default fund**.
4. If a member defaults, the CCP **auctions or hedges** its portfolio and covers losses through the **waterfall** (defaulter's IM → defaulter's DF → CCP capital → survivors' DF → assessments).

**Systemic advantages:**
- **Multilateral netting:** exposures net across all members, which reduces gross exposure and collateral needs (Figure 2.2b).
- **Consistent, transparent risk management:** uniform daily valuation, margining, and default procedures replace a patchwork of bilateral CSAs.
- **Prefunded loss absorption:** default losses are covered by collateral and mutualized funds rather than spreading through unsecured bilateral chains (the Lehman lesson).
- **Orderly default management:** a single entity runs the close-out, reducing fire sales and contagion.
- **Transparency for regulators:** positions are centralized, so concentrations are easier to see.
- **Caveats:** CCPs concentrate risk (too big to fail); fragmentation across many CCPs can reduce netting benefits (Duffie & Zhu); margin can be procyclical.

---

### Question 2.22
**Problem:** Trader A enters **futures** contracts to buy **€1 million for \$1.1 million** in three months. Trader B enters a **forward** to do the same. The exchange rate (USD/EUR) **falls sharply in the first two months**, then **rises in the third** to close at **1.1300**. Ignoring daily settlement, what is each trader's total profit? Taking daily settlement into account, which trader has done better?

**Solution:**
- Contracted rate $= 1.1$ million / 1 million $= 1.1000$ USD/EUR.
$$\text{Profit (each)} = 1{,}000{,}000\times(1.1300 - 1.1000) = \mathbf{\$30{,}000}$$
- **With daily settlement:** Trader A (futures) has **losses** during the first two months as the rate falls. These must be **paid in cash** and financed (or interest is lost on them). A then recovers in month three, and those **gains arrive late**, with little time to earn interest.
- Trader B (forward) receives \$30,000 at maturity with **no interim cash flows**.
- **Trader B has done better.** The futures trader's losses came early (costly to finance) and its gains came late. The total is \$30,000 for both, but A's interest-adjusted result is lower.

---

### Question 2.23
**Problem:** Explain open interest. Why does it usually **decline during the month before the delivery month**? On one day there were **2,000 trades**: of the 2,000 buyers, **1,400 were closing** and **600 opening**; of the 2,000 sellers, **1,200 were closing** and **800 opening**. What is the effect on open interest?

**Solution:**
- **Open interest** = the number of contracts outstanding = total long positions = total short positions.
- **Decline before delivery:** most traders (hedgers and speculators) do **not** want delivery. They **close out or roll** their positions **before the first notice day**, so open interest falls as delivery approaches.
- **The day's trading:**
  - **Buyers who are closing** (1,400) are closing **short** positions, so shorts fall by 1,400. **Sellers who are opening** (800) create **new shorts**, so shorts rise by 800. Net change in shorts $= 800 - 1{,}400 = -600$.
  - Check with longs: **buyers opening** (600) create new longs; **sellers closing** (1,200) close existing longs. Net change in longs $= 600 - 1{,}200 = -600$. ✓
$$\Delta\text{OI} = \mathbf{-600}$$
  Open interest **falls by 600** contracts.

---

### Question 2.24
**Problem:** A company enters a **short** futures contract to sell **5,000 bushels of wheat at 750 ¢/bu**. IM **\$3,000**, MM **\$2,000**. What price change leads to a margin call? Under what circumstances could **\$1,500** be withdrawn?

**Solution:**
- **Margin call** when loss $> 3{,}000 - 2{,}000 = \$1{,}000$. A short loses when the price **rises**:
$$\Delta F = \frac{1{,}000}{5{,}000} = \$0.20/\text{bu} = 20\ \text{¢} \;\Longrightarrow\; F > \mathbf{770\ ¢/bu}$$
- **Withdraw \$1,500** after a gain of \$1,500, which for a short means a price **fall**:
$$\Delta F = -\frac{1{,}500}{5{,}000} = -\$0.30/\text{bu} = -30\ \text{¢} \;\Longrightarrow\; F = \mathbf{720\ ¢/bu}$$

---

### Question 2.25
**Problem:** No storage costs for crude oil, and the borrowing/lending rate is **4% per annum**. How could you make money if the **June** and **December** futures for a particular year trade at **\$50** and **\$56**?

**Solution:**
- **Theoretical December price given June** (6 months of carry, no storage, continuous compounding):
$$F_{\text{Dec}}^{\text{theo}} = 50\,e^{0.04\times0.5} = \mathbf{\$51.01}$$
  (With simple interest: $50\times1.02 = \$51.00$.)
- The December contract at **\$56 is overpriced** relative to June. The spread implies a carry rate of $2\ln(56/50) = 22.7\%$ p.a., far above 4%.
- **Arbitrage (a calendar spread cash-and-carry):**
  1. **Today:** **Buy (long) June** futures at \$50 and **sell (short) December** futures at \$56.
  2. **June:** **Take delivery** of the oil, paying \$50/bbl, **financed by borrowing \$50 at 4%** for 6 months.
  3. **December:** **Deliver** the oil against the short December futures for **\$56**, and repay the loan: $50e^{0.02} = 51.01$.
$$\text{Profit} = 56 - 51.01 = \mathbf{\$4.99\ per\ barrel}\ (\approx \$4{,}990\ \text{per 1{,}000-barrel contract})$$
- **Caveats:** you need to be able to store oil at zero cost as assumed, the delivery logistics of a long June position must work, and timing within the delivery months matters. With these, the strategy locks in about \$5/bbl regardless of oil prices.

---

### Question 2.26
**Problem:** What position is equivalent to a **long forward contract to buy an asset at $K$** on a certain date **plus a put option to sell it for $K$** on that date?

**Solution:**
$$\underbrace{(S_T - K)}_{\text{long forward}} + \underbrace{\max(K - S_T, 0)}_{\text{long put}} = \max(S_T - K, 0)$$
- If $S_T \ge K$: $(S_T - K) + 0 = S_T - K$.
- If $S_T < K$: $(S_T - K) + (K - S_T) = 0$.

The combination is equivalent to a **long European call option with strike $K$** and the same maturity. This is the **put–call parity** relationship $c = p + (F_0 - K)e^{-rT}$ in disguise (Ch. 11), and links to Q1.18 in Chapter 1.

---

### Question 2.27
**Problem:** A bank's derivatives transactions with a counterparty are worth **+\$10 million** to the bank and are cleared **bilaterally**. The counterparty has posted **\$10 million of cash collateral**. What credit exposure does the bank have?

**Solution:**
- **Current exposure:** $\max(V - C, 0) = \max(10 - 10, 0) = \mathbf{0}$. If the counterparty defaulted **right now** and the bank could close out instantly at current values, it would lose nothing.
- **But the bank still has potential future exposure.** If the counterparty defaults, there is a **margin period of risk** between the **last collateral posting** and the **close-out and replacement** of the trades: time to notice non-payment, grace periods, legal default declaration, and re-hedging (typically about 10 days, more for large or illiquid portfolios). During this period:
  - The portfolio value may **rise above \$10 million** (e.g., to \$12m), and the defaulting counterparty will **not post the extra collateral**. The bank is then exposed to the **excess over \$10m**.
  - The bank also bears **close-out costs** (bid-ask spreads and slippage in replacing trades in stressed markets) and **legal or operational risk** around enforcing the collateral and netting agreement.
- **Illustration:** if daily portfolio volatility is \$0.5m and MPOR is 10 days, the 99% PFE $\approx 2.326\times0.5\times\sqrt{10} \approx \mathbf{\$3.68m}$ above current value.
- **Mitigation:** this is exactly why post-2016 rules require **initial margin** on top of variation margin for bilateral trades between financial institutions: IM covers the potential increase in exposure during the MPOR.
- **Conclusion:** current exposure is **zero**, but the bank has **potential exposure** to increases in the transactions' value (plus close-out costs) during the time needed to close out after a default.

---

## 15. Formula Sheet, Common Pitfalls & Mastery Checklist

### 15.1 Formula Sheet
| Concept | Formula |
|---|---|
| Daily gain (long) | $G_t = NQ(F_t - F_{t-1})$; short $= -G_t$ |
| Total P&L | $NQ(F_{\text{exit}} - F_{\text{entry}})$, path-independent ignoring interest |
| Margin-call trigger (long / short) | $F^* = F_0 \mp (\text{IM} - \text{MM})/(NQ)$ |
| Withdrawal threshold (long / short) | $F_0 \pm W/(NQ)$ |
| Margin call amount | $\text{IM} - \text{Balance}$ (restore to **initial**, not maintenance) |
| Clearing member payment | New IM + losses − gains (no MM buffer) |
| Collateral value | $(1-h)\times\text{Market value}$ |
| ΔOpen interest | (new longs − closed longs) = (new shorts − closed shorts) |
| Convergence | $F_T \approx S_T$ during delivery; band $S_T - c_2 \le F_T \le S_T + c_1$ |
| Futures vs. forward | $F^{\text{fut}} - G = -\text{Cov}^Q(S_T, D_T)/P(0,T)$ |
| Rate convexity (Ho–Lee) | Fwd rate = Fut rate $-\tfrac12\sigma^2T_1T_2$ |
| Delivery cost (CTD) | $\min_j[\text{Price}_j - F\times CF_j]$ |
| Netting | $\max(\sum V_i, 0) \le \sum\max(V_i, 0)$ |
| VaR IM | $z_\alpha\,\sigma\sqrt{\text{MPOR}/252}\times\text{Notional}$ |
| FX quote conversion | Forward (FC/USD) $= 1/$Futures (USD/FC) |

### 15.2 Common Pitfalls (Exam Traps)
1. **Margin calls restore to *initial* margin**, not maintenance margin (Table 2.1: the Day 7 call is \$4,020, not \$1,020).
2. **Securities can meet initial margin but not variation margin**; futures VM must be cash.
3. **At clearing-member level, MM = IM.** There is no buffer (Q2.11).
4. **New trades are first settled against the trade price**, not the prior settlement (Q2.11: the new contracts lose \$16,000 from 51,000 to 50,200).
5. **The short, not the long, chooses delivery timing, grade, and location.** These options **lower** the futures price (Q2.5).
6. **$F < S$ in the delivery period is NOT a pure arbitrage**, because the long cannot force delivery (Q2.8).
7. **FX futures are always USD per foreign unit.** Forwards follow spot convention (Q2.4, Q2.13).
8. **Hedger vs. speculator tax timing:** hedger gains follow the hedged item; speculator gains are marked to market at year-end (Q2.2, Q2.18).
9. **Futures VM earns no interest** (it is settlement); **OTC VM earns interest** (it is collateral).
10. **Hull text typo:** when futures prices **fall**, funds flow **from longs to shorts**.
11. **Zero current exposure ≠ zero credit risk** (MPOR; Q2.27).
12. **Same total P&L ≠ same economic value**: daily settlement changes the timing of cash, which matters when rates are stochastic and correlated with the underlying (Q2.22).

### 15.3 Mastery Checklist
Before moving to **Chapter 3 (Hedging Strategies Using Futures)**, make sure you can do all of these from first principles:

1. **Contract design:** Explain each specification element (asset/grade, size, location, delivery months, quotes, price and position limits), who chooses among alternatives, and why. Explain why incomplete specification kills a contract (Q2.16).
2. **Convergence:** Prove $F_T \to S_T$ with the arbitrage for $F > S$ and the economic argument for $F < S$, and explain why the two cases are asymmetric.
3. **Margin mechanics:** Rebuild Table 2.1 from scratch, compute trigger and withdrawal prices instantly (Q2.1, 2.7, 2.24), and compute clearing-member flows (Q2.11).
4. **Clearing architecture:** Draw the client → broker → clearing member → clearing house chain; explain net vs. gross margining, the guaranty fund, and the 1987 stress test.
5. **OTC structure:** Contrast CCP and bilateral clearing (ISDA MA, CSA); explain the post-2016 IM rules, SIMM, and MPOR; and explain why LTCM failed *despite* collateral working.
6. **Quotes and open interest:** Read Table 2.2, verify the change column, classify normal/inverted/mixed curves, and calculate open-interest changes (Q2.17, Q2.23).
7. **Delivery:** Know first notice day, last notice day, last trading day, the oldest-long assignment rule, and cash settlement (S&P 500: third Friday, opening price).
8. **Orders:** Distinguish market, limit, stop, stop-limit, MIT, discretionary, and time-in-force conditions; know stop vs. MIT and why stop-losses fail in gaps.
9. **Regulation:** Know the CFTC/NFA/SEC roles, Dodd–Frank, corners (Hunt, Sumitomo), and the four regulatory remedies.
10. **Accounting and tax:** Work through hedge accounting vs. mark-to-market (corn example), the three hedge types, the 60/40 rule, and the tax-hedge identification requirement and its asymmetries.
11. **Forward vs. futures:** Fill in the full comparison table, the FX quote conventions, the deterministic-rate equivalence proof, and the covariance formula for stochastic rates with the convexity-adjustment preview.
12. **Advanced:** Price the CTD and explain the wild card option, walk through a CCP waterfall, compute netting benefits and VaR-based IM across MPORs, and identify wrong-way risk.
