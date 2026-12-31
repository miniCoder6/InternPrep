# Chapter 1: Introduction — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 1 (pp. 23–45)

> **Chapter Thesis:** Derivatives are state-contingent contracts whose values derive from underlying market variables. Whether traded on exchanges or over the counter (OTC), all derivatives share a unified valuation principle—**no-arbitrage**—and serve three core economic functions: **hedging**, **speculation**, and **arbitrage**. Yet their versatility and embedded leverage create acute governance, liquidity, and systemic risks when risk limits or market-structure mechanics fail.

---

## Table of Contents

1. [Big-Picture Foundations & Why Derivatives Exist](#1-big-picture-foundations--why-derivatives-exist)
2. [Section 1.1 — Exchange-Traded Markets & Microstructure](#2-section-11--exchange-traded-markets--microstructure)
3. [Section 1.2 — Over-the-Counter (OTC) Markets, Post-2008 Reform & Market Size](#3-section-12--over-the-counter-otc-markets-post-2008-reform--market-size)
4. [Section 1.3 — Forward Contracts: Mechanics, Payoffs & Pricing Preview](#4-section-13--forward-contracts-mechanics-payoffs--pricing-preview)
5. [Section 1.4 — Futures Contracts](#5-section-14--futures-contracts)
6. [Section 1.5 — Options: Calls, Puts, Quotes & Payoff Geometry](#6-section-15--options-calls-puts-quotes--payoff-geometry)
7. [Section 1.6 — Types of Traders & Hedge Fund Strategies](#7-section-16--types-of-traders--hedge-fund-strategies)
8. [Section 1.7 — Hedgers: Risk Neutralization vs. Insurance](#8-section-17--hedgers-risk-neutralization-vs-insurance)
9. [Section 1.8 — Speculators: Embedded Leverage & Asymmetry](#9-section-18--speculators-embedded-leverage--asymmetry)
10. [Section 1.9 — Arbitrageurs & The Law of One Price](#10-section-19--arbitrageurs--the-law-of-one-price)
11. [Section 1.10 — Dangers, Rogue Trading & Risk Governance](#11-section-110--dangers-rogue-trading--risk-governance)
12. [Advanced Quantitative Extensions & Deep Theory](#12-advanced-quantitative-extensions--deep-theory)
13. [Complete Worked Solutions to All Practice Questions (1.1–1.34)](#13-complete-worked-solutions-to-all-practice-questions-11134)
14. [Mastery Checklist & Self-Test Synthesis](#14-mastery-checklist--self-test-synthesis)

---

## 1. Big-Picture Foundations & Why Derivatives Exist

### 1.1 Formal Definition of a Derivative
A **derivative** is a financial instrument (bilateral contract or exchange-cleared contract) between two parties agreeing to a future transaction whose value **depends on (derives from)** the values of one or more basic **underlying variables**.

- **Common underlying variables:** Prices of traded assets—equities, stock indices, bonds, foreign currencies, commodities (gold, crude oil, corn, hogs, lumber).
- **Non-asset / non-traded underlying variables:** Interest rates (e.g., SOFR, Treasury yields), credit default events, electricity loads, temperature/snowfall at a ski resort (weather derivatives), catastrophic insurance losses, or realized variance.
- **Zero-net-supply property:** Unlike corporate equities or government bonds (which represent net claims on real productive capital or tax revenues and exist in positive net supply), every derivative contract creates **one long side and one short side** whose payoffs sum identically to zero:
  $$\Pi_{\text{long}} + \Pi_{\text{short}} \equiv 0$$
  *(Ignoring transaction costs, clearing fees, and asymmetric funding/credit spreads—a crucial caveat when XVA is introduced in Chapter 9.)*

### 1.2 Economic Functions (Why the Derivatives Market Dwarfs the Cash Market)
Measured by underlying notional principal, the global derivatives market is several times world GDP and vastly larger than global equity markets. Why?
1. **Risk Transfer (Unbundling Risk):** Derivatives separate *price risk* from *asset ownership* and *funding*. A corn farmer does not need to sell land to lock in harvest prices; a U.S. importer does not need to hold physical GBP on deposit for 6 months to hedge an invoice.
2. **Capital Efficiency & Leverage:** Taking directional exposure via futures or options requires posting only initial margin or paying an option premium—a small fraction of the underlying notional.
3. **Lower Transaction Costs & Short-Selling Access:** Shorting physical equities or commodities involves locate fees, borrow costs, and storage/delivery frictions. Taking a short futures/forward or buying a put achieves negative exposure synthetically at tight spreads.
4. **Price Discovery & Market Completeness:** Liquid futures and options aggregate dispersed expectations about future spot prices, forward interest rates, and implied volatility. In Arrow-Debreu general equilibrium theory, options across strikes "complete" the market by spanning nonlinear, state-contingent payoffs.

### 1.3 Evolution Highlighted in Hull 11th Edition (Chapter 1 Roadmap)
Hull notes ten structural evolutions since the 1st edition (1988) that shape modern derivatives:
- New asset classes: credit derivatives (Ch. 25), electricity/energy, weather, and insurance derivatives (Ch. 35).
- Expanded FX, rates, and equity exotics (Ch. 26).
- Advances in risk measurement (VaR, Expected Shortfall, Ch. 22; EWMA/GARCH, Ch. 23).
- **Real options** for capital budgeting (Ch. 36).
- **2008 Global Financial Crisis** and securitization lessons (Ch. 8).
- **Post-2008 OTC regulatory overhaul**: SEFs, mandatory CCP clearing, trade repositories (Ch. 1 & 2).
- **LIBOR phase-out & risk-free rate transition**: shift from LIBOR to overnight risk-free reference rates (e.g., SOFR, ESTR, SONIA) and OIS discounting (Ch. 4 & 7).
- **Valuation Adjustments (XVAs)**: CVA, DVA, FVA, MVA, KVA (Ch. 9).
- **Collateralization & credit mitigation** (CSA agreements, initial/variation margin).
- **Machine learning** in hedging and portfolio management (Ch. 19, 27).

---

## 2. Section 1.1 — Exchange-Traded Markets & Microstructure

A **derivatives exchange** is an organized marketplace where participants trade **standardized contracts** defined by the exchange (specifying exact underlying quality/grade, contract size, tick size, expiration dates, delivery locations, and settlement rules).

### 2.1 Historical Milestones
| Year | Exchange / Event | Significance |
|---|---|---|
| **1848** | **Chicago Board of Trade (CBOT)** founded | Standardized grain quantities/qualities between farmers and merchants; created the *"to-arrive"* contract (precursor to modern futures). |
| **1919** | **Chicago Mercantile Exchange (CME)** founded | Rival futures exchange; later merged with CBOT, NYMEX, and KCBT to form **CME Group** (`www.cmegroup.com`). |
| **1973** | **Chicago Board Options Exchange (CBOE)** begins trading | Launched standardized call options on **16 stocks**—same year Black, Scholes, and Merton published their option pricing papers. |
| **1977** | CBOE launches **put options** | Standardized exchange-traded puts; CBOE now lists options on thousands of stocks and indices (`www.cboe.com`). |

### 2.2 The Exchange Clearing House & Novation
Once Trader A (buyer) and Trader B (seller) agree on a price at the exchange, the **exchange clearing house** steps between them via legal **novation**:

```
Without Clearing House:
  [Trader A] <-------- Bilateral Contract --------> [Trader B]
             (A bears B's default risk; B bears A's)

With Clearing House (Novation):
  [Trader A] <--- Contract 1 ---> [Clearing House] <--- Contract 2 ---> [Trader B]
```

**Example from Hull (p. 25):**
- Trader A agrees to buy 100 oz of gold from Trader B in 6 months at $\$1{,}750/\text{oz}$.
- **Post-novation:** A holds a contract to buy 100 oz at $\$1{,}750/\text{oz}$ *from the clearing house*; B holds a contract to sell 100 oz at $\$1{,}750/\text{oz}$ *to the clearing house*.
- **Credit risk elimination:** Neither A nor B needs to evaluate the other's creditworthiness. Instead, the clearing house manages default risk by requiring both sides to post **margin** (collateral funds) and marking positions to market daily (detailed in Ch. 2).

### 2.3 Open Outcry vs. Electronic Markets & High-Frequency Trading (HFT)
- **Open Outcry:** Traditional trading pit where floor traders physically meet, shout orders, and use hand signals. Now largely obsolete except in niche pits.
- **Electronic Matching Engines:** Orders are submitted electronically and matched by a central limit order book (CLOB) algorithm based on price-time priority.
- **High-Frequency Trading (HFT):** Algorithmic trading without human intervention, reacting in microseconds to order-book imbalances, cross-exchange price discrepancies, and news feeds—providing narrow spreads and high turnover, while introducing flash-crash / latency-arbitrage dynamics.

---

## 3. Section 1.2 — Over-the-Counter (OTC) Markets, Post-2008 Reform & Market Size

The **OTC market** is a decentralized dealer network where banks, institutional asset managers, hedge funds, and corporations negotiate **customized (bespoke)** contracts directly.

### 3.1 Market Makers & Bid-Ask Quotes
Large investment/commercial banks act as **market makers** for liquid OTC products (FX forwards, interest rate swaps, vanilla options):
- **Bid price:** Price at which the dealer stands ready to *buy* the underlying (or take one side of the derivative).
- **Ask (offer) price:** Price at which the dealer stands ready to *sell* the underlying (or take the other side).
- The dealer earns the **bid-ask spread** ($\text{Ask} > \text{Bid}$) as compensation for inventory risk, adverse selection (trading against informed flow), and operating costs.

### 3.2 Clearing Architecture: CCP vs. Bilateral Clearing
1. **Central Counterparty (CCP) Clearing:** Functions like an exchange clearing house for OTC trades—interposes itself via novation between the two OTC counterparties and collects initial & variation margin.
2. **Bilateral Clearing:** Counterparties face each other directly under a master legal framework (typically an **ISDA Master Agreement** with a **Credit Support Annex [CSA]**), which governs:
   - Events of default and early termination triggers,
   - **Close-out netting** (aggregating positive and negative mark-to-market values across all covered trades into a single net claim upon default),
   - Collateral (margin) posting schedules and eligible collateral rules.

### 3.3 Business Snapshots 1.1 & 1.2: Lehman Brothers & Systemic Risk
- **Business Snapshot 1.1 — The Lehman Bankruptcy (Sept 15, 2008):**
  - Largest U.S. bankruptcy; potential acquirers (Korean Development Bank, Barclays, Bank of America) could not close a deal, and the U.S. government declined a bailout.
  - **Root causes:**
    1. **Extreme leverage:** As an investment bank outside commercial-bank deposit capital rules, Lehman hit **31:1 leverage** by 2007 (meaning a mere $3\text{--}4\%$ asset drop wiped out equity).
    2. **Culture & weak risk governance:** CEO Dick Fuld fostered aggressive risk-taking (*"Every day is a battle. You have to kill the enemy"*); the CRO had low clout and was removed from the executive committee in 2007.
    3. **Illiquid subprime exposures** (Ch. 8) funded by **short-term wholesale debt (repo/commercial paper)**—when confidence vanished, lenders refused to roll over funding (a liquidity run).
    4. **OTC web & collateral entanglement:** Lehman held **> 1 million OTC derivatives trades** across **~8,000 counterparties**. Client-posted collateral had often been rehypothecated/commingled, sparking years of litigation over valuation and netting.
- **Business Snapshot 1.2 — Systemic Risk:**
  - **Definition:** The risk that one institution's default triggers a cascading *"ripple effect"* of losses and defaults across interconnected counterparties, threatening the entire financial system (Bank A defaults $\to$ hurts Bank B $\to$ Bank B defaults $\to$ hurts Bank C, etc.).
  - Explains why governments bailed out several institutions in 2007–2008 (Drexel 1990 was smaller; AIG/Bear Stearns/banks posed acute systemic contagion).

### 3.4 Post-2008 Regulatory Reforms (Dodd-Frank, EMIR, etc.)
To make OTC markets more transparent and exchange-like while curbing systemic risk, regulators enacted three pillars:
1. **Swap Execution Facilities (SEFs):** Standardized OTC derivatives between financial institutions in the U.S. must, whenever possible, trade on SEFs (electronic multi-dealer platforms displaying bid/ask quotes).
2. **Mandatory CCP Clearing:** Standardized OTC derivatives between financial institutions must clear through regulated CCPs in most major jurisdictions.
3. **Trade Repositories (Central Reporting):** All OTC trades (cleared or bilateral) must be reported to registered central trade repositories so regulators can monitor aggregate counterparty concentrations.

### 3.5 Market Size, Portfolio Compression & Notional vs. Gross Market Value
From **Bank for International Settlements (BIS)** statistics (Figure 1.1, June 1998 – Dec 2019):
- **December 2019 Notional Principal Outstanding:**
  - **OTC market:** **$\$558.5\text{ trillion}$** *(Note: when a CCP novates an OTC trade, 1 bilateral trade becomes 2 cleared trades in BIS stats.)*
  - **Exchange-traded market:** **$\$96.5\text{ trillion}$** *(Smaller average trade size, higher transaction count.)*
- **Why OTC notional flattened post-2007:** **Portfolio compression**—a multilateral or bilateral optimization where counterparties tear up redundant offsetting contracts (keeping net market risk unchanged) to slash gross notional, operational burden, and leverage-ratio capital charges.
- **Crucial Distinction — Notional Principal vs. Gross Market Value:**
  - Example: A 1-year FX forward to buy $\$100\text{M}$ with GBP has **$\$100\text{M}$ notional principal**, yet its **mark-to-market value** at inception is **$\$0$** and later might be only **$\$1\text{M}$**.
  - In Dec 2019, while OTC notional was $\$558.5\text{T}$, **gross market value** (sum of positive replacement values of all contracts) was **$\$11.6\text{ trillion}$** (~2.1% of notional).

---

## 4. Section 1.3 — Forward Contracts: Mechanics, Payoffs & Pricing Preview

A **forward contract** is a binding OTC agreement to buy or sell an asset at a specified future time $T$ for a specified **delivery price** $K$.
- **Spot contract:** Agreement to buy/sell almost immediately ($T \approx 0$).
- **Long position:** Obligated to **buy** the asset at $T$ for price $K$.
- **Short position:** Obligated to **sell** the asset at $T$ for price $K$.
- **Cost to enter:** **Zero** ($0$) at inception—$K$ is set equal to the current **forward price** $F_0$ such that the contract has zero initial value.

### 4.1 FX Quote Example (Table 1.1 — May 21, 2020, USD per GBP)
| Tenor | Bid (Dealer buys GBP) | Ask (Dealer sells GBP) | Spread |
|---|---:|---:|---:|
| **Spot** | 1.2217 | 1.2220 | 0.0003 (3 pips) |
| **1-month forward** | 1.2218 | 1.2222 | 0.0004 (4 pips) |
| **3-month forward** | 1.2220 | 1.2225 | 0.0005 (5 pips) |
| **6-month forward** | 1.2224 | 1.2230 | 0.0006 (6 pips) |

*(Notice two microstructure facts directly visible in Table 1.1: (1) Bid-ask spreads widen with maturity because longer-dated FX forwards carry greater inventory/hedging risk; (2) Forward USD/GBP > Spot USD/GBP, which by covered interest parity [Ch. 5] implies $r_{\text{USD}} > r_{\text{GBP}}$ at that time.)*

**Worked Example (U.S. Corporation):**
- On May 21, 2020, a U.S. firm must pay **£1 million** in 6 months (Nov 21, 2020).
- It enters a **long 6-month forward** with the bank at the bank's **ask** rate $K = 1.2230$, locking in $\$1{,}223{,}000$.
- **Scenario 1 ($S_T = 1.3000$):** Contract value at maturity $= \$1{,}300{,}000 - \$1{,}223{,}000 = +\$77{,}000$ (or $+\$0.077/\text{£}$).
- **Scenario 2 ($S_T = 1.2000$):** Contract value at maturity $= \$1{,}200{,}000 - \$1{,}223{,}000 = -\$23{,}000$ (or $-\$0.023/\text{£}$).

### 4.2 General Payoff & Profit Equations (Figure 1.2)
Let $S_T$ be the spot price at maturity $T$ and $K$ be the delivery price. Because initial cost $= 0$, **Payoff = Profit**:
- **Long Forward:**
  $$\text{Payoff}_{\text{long}} = S_T - K$$
- **Short Forward:**
  $$\text{Payoff}_{\text{short}} = K - S_T$$

```
  (a) Long Forward Payoff               (b) Short Forward Payoff
      Payoff                                Payoff
        ^       /                             ^  \
        |      /                              |   \
        |     / (slope = +1)                  |    \ (slope = -1)
    ----+----/--------> S_T               ----+-----\-------> S_T
        |   /K                                |     K\
        |  /                                  |       \
```

### 4.3 Forward Prices vs. Spot Prices — First Look at Cash-and-Carry Arbitrage
**Hull's Example (p. 29–30):** A non-dividend-paying stock has spot price $S_0 = \$60$. The 1-year borrowing/lending rate is $r = 5\%$ (annual compounding here). What must the 1-year forward price $F_0$ be?

$$F_0 = S_0 (1 + r)^T = 60 \times 1.05 = \$63.00$$

**Why? Proof by No-Arbitrage:**
1. **Suppose $F_0 = \$67 > \$63$ (Cash-and-Carry Arbitrage):**
   - Today ($t=0$): Borrow $\$60$ at $5\%$ for 1 year; buy 1 share at $\$60$; take a **short** 1-year forward at $F_0 = \$67$. Net cash flow at $t=0$: $\$0$.
   - At $t=1$: Deliver the share under the forward for $\$67$; repay the loan $\$60 \times 1.05 = \$63$.
   - **Riskless profit:** $\$67 - \$63 = \$4.00$.
2. **Suppose $F_0 = \$58 < \$63$ (Reverse Cash-and-Carry Arbitrage):**
   - Today ($t=0$): Sell (or short-sell) 1 share at $\$60$; invest the $\$60$ proceeds at $5\%$ for 1 year; take a **long** 1-year forward at $F_0 = \$58$. Net cash flow at $t=0$: $\$0$.
   - At $t=1$: Investment grows to $\$63$; pay $\$58$ under the forward to buy back the share (returning it to your portfolio or lender).
   - **Riskless profit / enhancement:** $\$63 - \$58 = \$5.00$.

> **Key Insight:** Notice that **expectations about the future spot price $E[S_T]$ play NO role** in pricing the forward on a traded investment asset! Only $S_0$, $r$, $T$ (and income/storage costs in Ch. 5) matter.

---

## 5. Section 1.4 — Futures Contracts

A **futures contract** is also a binding agreement to buy or sell an asset at a future date for a fixed price, **but** differs institutionally from a forward:

| Feature | Forward Contract | Futures Contract |
|---|---|---|
| **Venue** | Over-the-counter (OTC) | Exchange (e.g., CME Group, ICE) |
| **Contract Terms** | Customized (size, grade, date) | Standardized by exchange |
| **Counterparty Credit** | Bilateral or CCP | Exchange clearing house (novation) |
| **Settlement Timing** | Settled at maturity (unless collateralized) | **Marked-to-market daily** via margin accounts (Ch. 2) |
| **Delivery** | Majority settled/closed via physical or cash | Vast majority **closed out** before delivery |
| **Cost to Enter** | $\$0$ (though collateral may apply) | $\$0$ fee (requires posting initial margin) |

- **Price formation:** Suppose on Sept 1 the December gold futures price is $\$1{,}750/\text{oz}$. Just like spot prices, futures prices adjust dynamically by **supply and demand**: excess buy orders push $F_0$ up; excess sell orders push $F_0$ down.

---

## 6. Section 1.5 — Options: Calls, Puts, Quotes & Payoff Geometry

An **option** conveys a **right without an obligation**—creating an asymmetric, nonlinear payoff that must be purchased upfront with a **premium** (option price).

### 6.1 Core Taxonomy
- **Call option:** Right to **buy** the underlying asset by/on expiration date $T$ for strike (exercise) price $K$.
- **Put option:** Right to **sell** the underlying asset by/on expiration date $T$ for strike (exercise) price $K$.
- **Exercise style** *(note: geographic names have nothing to do with exchange location!)*:
  - **American option:** Can be exercised at **any time** up to and including maturity $T$ (most exchange-traded single-stock options are American).
  - **European option:** Can be exercised **only on** the expiration date $T$ itself (easier to value mathematically; used for many index options like SPX and OTC contracts).
- **Contract size (U.S. equity options):** 1 contract = option on **100 shares** (quoted *per share*, so total dollar cost = $100 \times \text{quoted price}$).
- **Four basic option participants:**
  1. Long Call (buyer of call)
  2. Short Call (seller / **writer** of call)
  3. Long Put (buyer of put)
  4. Short Put (seller / **writer** of put)

### 6.2 CBOE Apple (AAPL) Option Chain Analysis (Tables 1.2 & 1.3 — May 21, 2020)
Underlying AAPL Stock Price: **Bid $\$316.23$, Ask $\$316.50$** (Expirations: June 19, Sept 18, Dec 18, 2020 — 3rd Friday of expiration month).

#### Call Option Quotes (Table 1.2)
| Strike ($K$) | June Bid / Ask | Sept Bid / Ask | Dec Bid / Ask |
|---:|:---:|:---:|:---:|
| **290** | 29.80 / 30.85 | 39.35 / 40.40 | 46.20 / 47.60 |
| **300** | 21.55 / 22.40 | 32.50 / 33.90 | 40.00 / 41.15 |
| **310** | 14.35 / 15.30 | 26.35 / 27.25 | 34.25 / 35.65 |
| **320** | 8.65 / 9.00 | 20.45 / 21.70 | 28.65 / 29.75 |
| **330** | 4.20 / 5.00 | 15.85 / 16.25 | 23.90 / 24.75 |
| **340** | 1.90 / 2.12 | 11.35 / 12.00 | 19.50 / 20.30 |

#### Put Option Quotes (Table 1.3)
| Strike ($K$) | June Bid / Ask | Sept Bid / Ask | Dec Bid / Ask |
|---:|:---:|:---:|:---:|
| **290** | 3.00 / 3.30 | 12.70 / 13.65 | 20.05 / 21.30 |
| **300** | 4.80 / 5.20 | 15.85 / 16.85 | 23.60 / 24.90 |
| **310** | 7.15 / 7.85 | 19.75 / 20.50 | 28.00 / 28.95 |
| **320** | 11.25 / 12.05 | 24.05 / 24.80 | 32.45 / 33.35 |
| **330** | 17.10 / 17.85 | 28.75 / 29.85 | 37.45 / 38.40 |
| **340** | 24.40 / 25.45 | 34.45 / 35.65 | 42.95 / 44.05 |

#### Empirical Properties Revealed by Tables 1.2 & 1.3
1. **Strike monotonicity:** Call prices **decrease** as $K$ increases ($C(K_1) \ge C(K_2)$ for $K_1 < K_2$); Put prices **increase** as $K$ increases ($P(K_1) \le P(K_2)$ for $K_1 < K_2$).
2. **Maturity monotonicity (American options):** Both call and put prices **increase** as time to maturity $T$ increases (more time means more optionality; *note: for European puts on high-dividend or non-dividend stocks with positive rates, longer maturity isn't strictly guaranteed to raise European put value—previewed in Ch. 11!*).
3. **Percentage bid-ask spreads are much wider on options than on the stock:**
   - AAPL stock spread: $(316.50 - 316.23)/316.365 \approx 0.085\%$.
   - June $340$ call spread: $(2.12 - 1.90)/2.01 \approx 10.9\%$! Why? Lower liquidity per individual strike/expiry series and market-maker hedging/gamma costs.

### 6.3 Hull's Two AAPL Option Trade Examples (Figure 1.3)
*(Assumed European and held to maturity, ignoring commissions and discounting—footnotes 4 & 5.)*

1. **Trade A — Long 1 Dec $340$ Call Contract:**
   - Buy at **ask** $= \$20.30/\text{share} \implies \text{Cost} = 100 \times \$20.30 = \$2{,}030$.
   - If $S_T \le \$340$: unexercised $\implies$ Loss $= \$2{,}030$ (maximum possible loss).
   - Breakeven $S_T$: $\$340 + \$20.30 = \$360.30$.
   - If $S_T = \$400$: payoff $= 100(400 - 340) = \$6{,}000 \implies$ net profit $= \$6{,}000 - \$2{,}030 = +\$3{,}970$.
2. **Trade B — Short (Write) 1 Sept $290$ Put Contract:**
   - Sell at **bid** $= \$12.70/\text{share} \implies \text{Initial inflow} = 100 \times \$12.70 = +\$1{,}270$.
   - If $S_T \ge \$290$: unexercised $\implies$ Profit $= +\$1{,}270$ (maximum possible profit!).
   - Breakeven $S_T$: $\$290 - \$12.70 = \$277.30$.
   - If $S_T = \$250$: must buy 100 shares at $\$290$ when worth $\$250$ $\implies$ payoff $= -\$4{,}000 \implies$ net profit $= \$1{,}270 - \$4{,}000 = -\$2{,}730$.
   - Maximum loss (if $S_T = 0$): $\$1{,}270 - \$29{,}000 = -\$27{,}730$.

### 6.4 Complete Payoff & Profit Formulas (Per Share, Ignoring Time Value of Premium)
Let $c$ = initial call premium, $p$ = initial put premium:

| Position | Payoff at $T$ | Net Profit (Undiscounted) | Max Gain | Max Loss | Breakeven $S_T$ |
|---|---|---|---|---|---|
| **Long Call** | $\max(S_T - K, 0)$ | $\max(S_T - K, 0) - c$ | Unlimited | $-c$ | $K + c$ |
| **Short Call** | $-\max(S_T - K, 0)$ | $c - \max(S_T - K, 0)$ | $+c$ | Unlimited | $K + c$ |
| **Long Put** | $\max(K - S_T, 0)$ | $\max(K - S_T, 0) - p$ | $K - p$ | $-p$ | $K - p$ |
| **Short Put** | $-\max(K - S_T, 0)$ | $p - \max(K - S_T, 0)$ | $+p$ | $-(K - p)$ | $K - p$ |

---

## 7. Section 1.6 — Types of Traders & Hedge Fund Strategies

Derivatives markets thrive because three distinct archetypes interact, supplying complementary liquidity:
1. **Hedgers:** Already face pre-existing price/rate risk and use derivatives to **reduce or eliminate** it.
2. **Speculators:** Have no offsetting natural exposure; they **take on risk** to bet on market direction (or volatility).
3. **Arbitrageurs:** Simultaneously enter offsetting trades across two or more markets to **lock in a riskless profit** from mispricing.

### Business Snapshot 1.3 — Hedge Funds
- **Structure vs. Mutual Funds:** Accept capital only from accredited/institutional investors; exempt from mutual-fund rules on daily redemptions, full disclosure, and leverage caps. Typical fee structure: **"2 and 20"** ($1\text{--}2\%$ management fee + $20\%$ performance incentive fee); ~$\$2\text{ trillion}$ AUM globally (plus *funds of funds*).
- **3-Step Risk Process:** (1) Evaluate all risk exposures; (2) Separate acceptable (alpha) risks from unacceptable (beta/factor) risks; (3) Use derivatives to hedge away unacceptable risks.
- **Six Classic Hedge Fund Strategies:**
  1. **Long/Short Equities:** Long undervalued stocks + short overvalued stocks, keeping net market beta small.
  2. **Convertible Arbitrage:** Long undervalued convertible bond + dynamically managed short position in the underlying equity (isolating credit/volatility cheapness).
  3. **Distressed Securities:** Buy debt/claims of firms in or near bankruptcy.
  4. **Emerging Markets:** Invest in sovereign and corporate debt/equity of developing economies.
  5. **Global Macro:** Directional bets across currencies, rates, commodities, and indices based on macro trends.
  6. **Merger Arbitrage:** Capture deal spread after M&A announcement (e.g., in stock-for-stock deals: long target, short acquirer).

---

## 8. Section 1.7 — Hedgers: Risk Neutralization vs. Insurance

### 8.1 Hedging with Forwards (Symmetric Risk Elimination)
Using Table 1.1 quotes on May 21, 2020 (3-month FX forward: Bid **1.2220**, Ask **1.2225**):
- **ImportCo (U.S. importer owing £10M on Aug 21, 2020):**
  - *Exposure:* Hurt if GBP appreciates ($S_T$ rises).
  - *Hedge:* Buy £10M 3-month forward at bank's **ask** $= 1.2225 \implies$ locks in cost $= \$12{,}225{,}000$.
  - *Ex-post comparison:* If $S_T = 1.2000$, unhedged cost would be $\$12.0\text{M}$ (hedge looks "worse" by $\$225\text{k}$). If $S_T = 1.3000$, unhedged cost would be $\$13.0\text{M}$ (hedge saves $\$775\text{k}$).
- **ExportCo (U.S. exporter receiving £30M on Aug 21, 2020):**
  - *Exposure:* Hurt if GBP depreciates ($S_T$ falls).
  - *Hedge:* Sell £30M 3-month forward at bank's **bid** $= 1.2220 \implies$ locks in revenue $= \$36{,}660{,}000$.

> **Golden Rule of Hedging:** *The purpose of hedging is to reduce uncertainty (variance), NOT to beat the unhedged outcome ex post.* A hedger who regrets a hedge when the market moves favorably misunderstood the objective (and often faces career/political risk—see Ch. 3 & Ch. 37!).

### 8.2 Hedging with Options (Protective Put / Asymmetric Insurance)
**Hull's Example (p. 35–36, Figure 1.4):**
- Investor owns **1,000 shares** at $S_0 = \$28$ (total value $\$28{,}000$), wants 2-month downside protection.
- Buys **10 July put contracts** ($1{,}000$ shares), strike $K = \$27.50$, quoted price $p = \$1.00/\text{share} \implies \text{Total premium} = \$1{,}000$.
- **Net Portfolio Value in 2 months:**
  $$V_T = 1{,}000\,S_T + 1{,}000\max(27.50 - S_T, 0) - 1{,}000 = 1{,}000\max(S_T, 27.50) - 1{,}000$$
  - Floor if $S_T \le \$27.50$: $\$27{,}500 - \$1{,}000 = \mathbf{\$26{,}500}$ (guaranteed minimum!).
  - Upside if $S_T > \$27.50$: $1{,}000 S_T - \$1{,}000$ (e.g., at $S_T = \$35$, net value $= \$34{,}000$).

### 8.3 Forward Hedging vs. Option Hedging
| Dimension | Forward Hedge | Option Hedge (Protective Put / Call) |
|---|---|---|
| **Payoff Profile** | Linear, symmetric | Nonlinear, kinked (convex) |
| **Upfront Fee** | $\$0$ | Option premium paid upfront |
| **Downside Protection** | Complete (locked at $F_0$) | Complete below $K$ (net of premium) |
| **Upside Participation** | **Surrendered** | **Preserved** (minus premium) |
| **Economic Analogy** | Price lock-in | Casualty/fire insurance with deductible |

---

## 9. Section 1.8 — Speculators: Embedded Leverage & Asymmetry

### 9.1 Speculating with Futures (Table 1.4)
A U.S. speculator expects GBP to rise over 2 months and wants **£250,000** exposure.
- Spot $= 1.2220$; July Futures $= 1.2223$; 1 CME GBP futures contract $= £62{,}500$ $\implies$ **4 contracts** ($4 \times 62{,}500 = £250{,}000$); Initial margin $= \$5{,}000/\text{contract} = \$20{,}000$.

| Strategy | Upfront Capital | July Spot = 1.3000 | July Spot = 1.2000 | Return on Capital (1.30 / 1.20) |
|---|---:|---:|---:|---:|
| **Buy £250,000 Spot** | $\$305{,}500$ | $+\$19{,}500$ | $-\$5{,}500$ | $+6.38\% / -1.80\%$ |
| **Buy 4 Futures** | $\$20{,}000$ (margin) | $+\$19{,}425$ | $-\$5{,}575$ | **$+97.13\% / -27.88\%$** |

- **Leverage Ratio:** $\$305{,}500 / \$20{,}000 \approx \mathbf{15.3\times}$!
- *(Why did futures appear $\$75$ worse in both scenarios? Because spot vs. futures reflects the 2-month USD/GBP interest rate differential, omitted from the raw P&L table.)*

### 9.2 Speculating with Options (Table 1.5, Figure 1.5)
Budget $= \$2{,}000$ in October; $S_0 = \$20$; 2-month Call ($K = \$22.50$) costs $c = \$1.00$.

| Strategy | Capital Invested | Dec Price = $\$15$ | Dec Price = $\$27$ | Return ($\$15$ / $\$27$) |
|---|---:|---:|---:|---:|
| **Buy 100 Shares** | $\$2{,}000$ | $-\$500$ | $+\$700$ | $-25\% / +35\%$ |
| **Buy 2,000 Calls (20 contracts)** | $\$2{,}000$ | $-\$2{,}000$ | $+\$7{,}000$ | **$-100\% / +350\%$** |

- Notice: At $\$27$, options deliver **10×** the dollar profit ($\$7{,}000$ vs. $\$700$), whereas at $\$15$—or even $\$22.50$!—the options lose **100%** of the $\$2{,}000$ stake.

### 9.3 Futures vs. Options for Speculators
- **Futures leverage:** Symmetric—both **upside gains and downside losses are unbounded/huge** (can easily exceed initial margin, triggering margin calls!).
- **Long option leverage:** Asymmetric—upside is magnified, while **maximum loss is strictly capped at the premium paid**. *(Of course, to compensate for this truncation of downside, the speculator must pay time value and beat the strike + premium just to break even!)*

---

## 10. Section 1.9 — Arbitrageurs & The Law of One Price

**Arbitrage** = locking in a **riskless profit** (zero initial net investment, nonnegative cash flows in all states, strictly positive in at least one state—or immediate positive cash flow with zero future obligation) by simultaneously trading in two or more markets.

### Hull's Cross-Listed Stock Arbitrage Example (p. 39)
- Stock trades at **$\$120$** on NYSE and **£100** on LSE; FX rate $= \$1.2300/\text{£}$.
- LSE price in USD $= 100 \times 1.2300 = \$123.00 > \$120.00$.
- **Trade:** Simultaneously buy 100 shares in New York ($\$12{,}000$) and short/sell 100 shares in London (£10,000), converting £10,000 to $\$12{,}300$ spot.
- **Riskless profit (pre-costs):** $100 \times (\$123 - \$120) = \mathbf{\$300}$.
- **Equilibrium consequence:** Buying pressure in NY pushes the USD price up; selling pressure in London pushes the GBP price down; FX demand pushes GBP/USD—until parity holds within transaction costs.

> **Why Arbitrage Is the Bedrock of This Entire Book:**
> We do **not** price derivatives by guessing expected asset returns or investor risk preferences. Instead, because profit-seeking arbitrageurs quickly eliminate mispricings, **no-arbitrage pricing** uniquely pins down forward prices, swap rates, put-call parity, and (via dynamic replication) Black-Scholes-Merton option prices!

---

## 11. Section 1.10 — Dangers, Rogue Trading & Risk Governance

Derivatives' versatility means a trader mandated to **hedge** or **arbitrage** can covertly—or inadvertently—become a **speculator**.

### Business Snapshot 1.4 — SocGen's €4.9 Billion Loss (2008) & Historical Parallels
| Rogue Trader | Institution & Year | Loss | Original Mandate vs. Actual Behavior |
|---|---|---:|---|
| **Jérôme Kerviel** | Société Générale (2008) | **€4.9 billion** | Junior **Delta One** equity-index arbitrage trader (DAX, CAC 40, Euro Stoxx 50). Built tens of billions in directional bets masked by **fictitious offsetting trades** (exploiting compliance knowledge from his prior role). |
| **Nick Leeson** | Barings Bank (1995) | **$1 billion** (bankrupted 200-yr-old bank) | Mandated to arbitrage Nikkei 225 futures between Singapore (SIMEX) and Osaka; instead took massive directional Nikkei bets via futures & short straddles, hiding losses in error account `88888`. |
| **John Rusnak** | Allied Irish Bank (2002) | **$700 million** | Unauthorized directional FX trading hidden with bogus option hedges. |

### The 2007–2008 Model/Assumption Blind Spot
Even *within* formal risk limits, institutions suffered catastrophic losses because:
1. **Extrapolating recent history:** Assumption that U.S. home prices would keep rising or merely plateau.
2. **Correlation breakdown:** Underestimating cross-regional mortgage default correlation.
3. **Silencing risk managers during booms:** Profit centers ignored risk warnings in 2006–2007.

> **Hull's Two Essential Governance Questions (p. 40):**
> 1. **"What can go wrong?"**
> 2. **"If it does go wrong, how much will we lose?"**
> *(Operational corollary: enforce unambiguous **gross and net** risk limits, segregate front-office trading from back-office confirmation/reconciliation, and monitor intraday/daily positions independently.)*

---

## 12. Advanced Quantitative Extensions & Deep Theory

To achieve true **mastery** (quant/interview/graduate-level depth), connect every Chapter 1 concept to its formal mathematical and market-structure machinery:

### 12.1 Static Replication & Piecewise-Linear Payoff Decomposition
Any continuous piecewise-linear payoff function $g(S_T)$ on $[0, \infty)$ can be decomposed **uniquely** into cash (zero-coupon bond), a linear forward/spot term, and European call/put options!
Specifically, if $g(S_T)$ has kinks (slope changes) at strikes $K_1 < K_2 < \dots < K_m$:
$$g(S_T) = g(0) + g'(0^+)\,S_T + \sum_{i=1}^{m} \Delta g'(K_i)\,\max(S_T - K_i, 0)$$
where $\Delta g'(K_i) = g'(K_i^+) - g'(K_i^-)$ is the jump in slope at strike $K_i$!
- **Check on Chapter 1 problems:**
  - **Bull Call Spread (Q1.30):** $g(S_T) = \max(S_T - 30, 0) - \max(S_T - 32.5, 0)$ (slope $0 \to +1 \to 0$).
  - **Standard Oil Bond (Q1.33):** $g(S_T) = 1{,}000 + 170\max(S_T - 25, 0) - 170\max(S_T - 40, 0)$.
  - **Collar / Range Forward (Q1.34):** Treasurer owns £1M ($S_T$) + Long Put ($K_1=1.19$) + Short Call ($K_2=1.25$):
    $$g(S_T) = S_T + \max(1.19 - S_T, 0) - \max(S_T - 1.25, 0)$$
    Slope: $1 + (-1) = 0$ for $S_T < 1.19$; slope $1$ on $(1.19, 1.25)$; slope $1 - 1 = 0$ for $S_T > 1.25$.
  - **Bankers Trust ICON (Q1.19):** Uses the **dual currency** trick ($1/S_T$ is linear in the reciprocal exchange rate $X_T = \text{USD/JPY}$).

*(Advanced bridge to Ch. 20 Appendix — **Breeden–Litzenberger Formula**): Taking the limit of infinitely many infinitesimally spaced butterflies shows that the second derivative of the call price with respect to strike yields the risk-neutral probability density: $\frac{\partial^2 C}{\partial K^2} = e^{-rT} f_Q(K)$!*

### 12.2 Convexity, Jensen's Inequality & Why Volatility Helps Options (Not Forwards)
Compare the mathematical curvature of forwards vs. options:
- **Forward payoff** $\phi_F(S_T) = S_T - K$ is **affine (linear)**: $\phi_F''(S_T) = 0$.
  By linearity of expectation, $\mathbb{E}[\phi_F(S_T)] = \mathbb{E}[S_T] - K$ — completely insensitive to the *variance/volatility* of $S_T$ (holding $\mathbb{E}[S_T]$ fixed)!
- **Call/Put payoffs** $\phi_C(S_T) = \max(S_T - K, 0)$ and $\phi_P(S_T) = \max(K - S_T, 0)$ are **convex functions** ($\phi'' \ge 0$ in the distributional sense, specifically a Dirac delta $K$ with positive mass!).
  By **Jensen's Inequality**, for any convex $\phi$:
  $$\mathbb{E}[\phi(S_T)] \ge \phi(\mathbb{E}[S_T])$$
  Strictly greater uncertainty (mean-preserving spread in $S_T$) increases $\mathbb{E}[\phi(S_T)]$. That is why **long options have positive Vega ($\nu > 0$) and positive Gamma ($\Gamma > 0$)**, while short options have negative Vega and negative Gamma!

### 12.3 No-Arbitrage Option Bounds & Put-Call Parity Preview (Tested on Tables 1.2 & 1.3!)
Let's check **no-arbitrage constraints** directly on Hull's May 21, 2020 Apple quotes (Tables 1.2 & 1.3, $S_{\text{bid}} = 316.23, S_{\text{ask}} = 316.50$):
1. **Intrinsic Value Lower Bound (American Options):**
   For an American option (exercisable immediately), $C_{\text{ask}} \ge \max(S_{\text{bid}} - K, 0)$ and $P_{\text{ask}} \ge \max(K - S_{\text{ask}}, 0)$ (otherwise instant exercise yields arbitrage!).
   - Check June $290$ Call: $S_{\text{bid}} - 290 = 316.23 - 290 = 26.23$. Quoted Ask $= 30.85 \ge 26.23$ (time value $= 30.85 - 26.23 = \$4.62$).
   - Check June $340$ Put: $340 - S_{\text{ask}} = 340 - 316.50 = 23.50$. Quoted Ask $= 25.45 \ge 23.50$ (time value $= \$1.95$).
2. **Put-Call Parity Preview (Forward-Put Equivalence, Q1.18):**
   For European options on the same underlying, strike $K$, and maturity $T$:
   $$c - p = PV_0(F_0 - K) = (F_0 - K)e^{-rT}$$
   - Notice: When $K = F_0$, $c = p$!
   - When $K$ is fixed, **Long Forward (at $F_0$) + Long Put (at $K = F_0$)** has payoff $(S_T - F_0) + \max(F_0 - S_T, 0) = \max(S_T - F_0, 0)$, proving $c(F_0) = p(F_0)$ by no-arbitrage!
3. **Call Spread Slope Bound (Convexity/Monotonicity):**
   For $K_1 < K_2$: $0 \le C(K_1) - C(K_2) \le (K_2 - K_1)$.
   - Check Dec AAPL Calls $K_1=290, K_2=300$: $C_{\text{bid}}(290) - C_{\text{ask}}(300) = 46.20 - 41.15 = 5.05 \in [0, 10]$. No arbitrage!

### 12.4 Continuous vs. Discrete Compounding in Forward Pricing
In Chapter 1 (p. 29), Hull uses simple 1-year compounding: $F_0 = S_0(1+r) = 60(1.05) = 63$.
From Chapter 4 onward, Hull uses **continuous compounding** ($r$ per annum):
$$F_0 = S_0 e^{rT}$$
If $r = 5\%$ continuously compounded for $T=1$, $F_0 = 60 e^{0.05} \approx \$63.076$. For short horizons, $e^{rT} \approx 1 + rT$, so both forms share the identical cash-and-carry replication logic.

### 12.5 Leverage, Margin Spirals & Counterparty Credit (Why "Zero-Sum" Breaks in Crises)
- While contractual *payoffs* satisfy $\Pi_{\text{long}} + \Pi_{\text{short}} = 0$, **expected values and risk exposures are NOT zero-sum once credit and funding enter**:
  - **Wrong-Way Risk:** If you buy credit protection or an option from a dealer whose default probability spikes in the exact state where your contract is deep in the money (e.g., Lehman in 2008), your payoff is truncated while your loss when out-of-the-money is paid in full.
  - **Funding & Margin Spirals:** High leverage (like Lehman's 31:1 or futures margin) forces asset liquidation during price drops, amplifying volatility and illiquidity across markets—a core theme of Ch. 8 & 9.

---

## 13. Complete Worked Solutions to All Practice Questions (1.1–1.34)

Every calculation below has been independently verified against the exact text of Hull 11th Edition (pp. 42–45).

---

### Question 1.1
**Problem:** Explain carefully the difference between selling a call option and buying a put option.

**Solution:**
- **Selling (writing) a call option** creates an **obligation** to sell the underlying asset at strike $K$ *if the buyer chooses to exercise*. You are **short** the option:
  - Upfront cash flow: **Receive** the call premium $+c$.
  - Payoff at $T$: $-\max(S_T - K, 0)$.
  - Upside/Downside: Maximum profit is capped at $+c$ (if $S_T \le K$); **maximum loss is unlimited** (if $S_T \to \infty$).
  - Market view: Bearish to neutral (want $S_T \le K$).
- **Buying a put option** gives the **right** (not obligation) to sell the underlying asset at strike $K$. You are **long** the option:
  - Upfront cash flow: **Pay** the put premium $-p$.
  - Payoff at $T$: $+\max(K - S_T, 0)$.
  - Upside/Downside: Maximum loss is capped at $-p$ (if $S_T \ge K$); maximum profit is $K - p$ (if $S_T \to 0$).
  - Market view: Strongly bearish (want $S_T < K - p$).
- **Key structural contrast:** Both positions benefit when $S_T$ falls (or hurt when $S_T$ rises), *but* selling a call has **capped gain / unlimited risk** (negative convexity), whereas buying a put has **capped risk / large convex gain** (positive convexity).

---

### Question 1.2
**Problem:** Short forward contract to sell $£100{,}000$ for USD at $K = 1.3000$ USD/GBP. Gain or loss if $S_T$ is (a) $1.2900$ and (b) $1.3200$?

**Solution:**
Short forward payoff per £1 is $K - S_T$:
- **(a) $S_T = 1.2900$:**
  $$\text{Gain} = 100{,}000 \times (1.3000 - 1.2900) = \mathbf{+\$1{,}000}$$
  *(You sell £100k for $\$130{,}000$ when market value is $\$129{,}000$.)*
- **(b) $S_T = 1.3200$:**
  $$\text{Loss} = 100{,}000 \times (1.3000 - 1.3200) = \mathbf{-\$2{,}000}\text{ (a loss of } \$2{,}000\text{)}$$

---

### Question 1.3
**Problem:** Short cotton futures contract at $50\text{ cents/lb}$ ($\$0.50/\text{lb}$) on $50{,}000\text{ lbs}$. Gain or loss if final cotton price is (a) $48.20\text{ cents/lb}$ and (b) $51.30\text{ cents/lb}$?

**Solution:**
Short payoff $= 50{,}000 \times (K - S_T)$:
- **(a) $S_T = 48.20\text{¢} = \$0.4820$:**
  $$50{,}000 \times (0.5000 - 0.4820) = 50{,}000 \times 0.0180 = \mathbf{+\$900}$$
- **(b) $S_T = 51.30\text{¢} = \$0.5130$:**
  $$50{,}000 \times (0.5000 - 0.5130) = 50{,}000 \times (-0.0130) = \mathbf{-\$650}\text{ (a loss of } \$650\text{)}$$

---

### Question 1.4
**Problem:** Write a 3-month put contract ($K = \$40$, $100$ shares), current stock price $\$41$. What is your commitment, maximum gain, and maximum loss?

**Solution:**
- **Commitment:** You have sold the counterparty the right to sell you **100 shares at $\$40$/share** (total outlay $\$4{,}000$) at any time over the next 3 months (assuming American exchange-traded equity put).
- **Maximum gain:** The **put premium received** ($100 \times p$), achieved if the stock stays at or above $\$40$ so the put expires worthless.
- **Maximum loss:** Occurs if the stock falls to $\$0$ and the put is exercised: you must pay $\$4{,}000$ for worthless shares, so your net loss is **$\$4{,}000 - 100p$** (ignoring interest on the premium).

---

### Question 1.5
**Problem:** Speculate on stock rising. $S_0 = \$29$; 3-month call ($K = \$30$) costs $\$2.90$. Budget $= \$5{,}800$. Compare stock vs. call strategies.

**Solution:**
- **Strategy 1 (Buy Stock):** Buy $\$5{,}800 / \$29 = \mathbf{200\text{ shares}}$.
  - Payoff $= 200 S_T$; Profit $= 200(S_T - 29)$.
  - Maximum loss: $\$5{,}800$ (only if $S_T = 0$). Gain is unlimited as $S_T$ rises.
- **Strategy 2 (Buy Calls):** Buy $\$5{,}800 / \$2.90 = \mathbf{2{,}000\text{ call options}}$ (20 contracts).
  - Profit $= 2{,}000 \max(S_T - 30, 0) - 5{,}800$.
  - **Comparison at sample outcomes:**
    - If $S_T \le \$30$: Strategy 2 loses **100% ($-\$5{,}800$)**; Strategy 1 at $S_T = \$30$ actually *gains* $+\$200$!
    - Breakeven for Strategy 2: $S_T = 30 + 2.90 = \$32.90$.
    - Crossover point where Strategy 2 beats Strategy 1: $2{,}000(S_T - 30) - 5{,}800 > 200(S_T - 29) \implies 1{,}800 S_T > 60{,}000 \implies S_T > \$33.33$.
    - Example at $S_T = \$40$: Stock profit $= 200(11) = +\$2{,}200$ ($+37.9\%$); Call profit $= 2{,}000(10) - 5{,}800 = \mathbf{+\$14{,}200}$ ($+244.8\%$)!

---

### Question 1.6
**Problem:** You own $5{,}000$ shares worth $\$25$ each. How can put options insure your holding over the next 4 months?

**Solution:**
Buy **50 put option contracts** (each contract $= 100$ shares $\implies 50 \times 100 = 5{,}000$ shares) with expiration in 4 months and a chosen strike price $K$ (e.g., $K = \$25$ for full protection from current value, or lower $K$ for a cheaper "deductible"). If the share price falls below $K$, you can exercise the puts to sell your $5{,}000$ shares for at least $5{,}000 K$ (net floor $= 5{,}000(K - p)$). If the share price rises above $K$, the puts expire worthless and you retain the full upside minus the upfront premium $5{,}000 p$.

---

### Question 1.7
**Problem:** When first issued, a stock provides funds for a company. Is the same true of a stock option? Discuss.

**Solution:**
**No** for standard exchange-traded stock options: they are contracts created between two outside investors (or market makers) in the secondary derivatives market; the company receives zero proceeds when an option is written or traded.
*(Important exception covered later in Ch. 10 & 16: **Warrants**, **employee stock options [ESOs]**, and **convertible bonds** are issued by the company itself—when exercised, the company issues new shares and receives the strike price, causing dilution and raising corporate capital.)*

---

### Question 1.8
**Problem:** Explain why a futures contract can be used for either speculation or hedging.

**Solution:**
Whether a futures trade is a hedge or speculation depends entirely on the trader's **pre-existing exposure**:
- **Hedging:** If a trader already owns (or expects to buy/sell) the underlying asset, taking the **opposite** futures position cancels out price risk (e.g., a wheat farmer shorting wheat futures).
- **Speculation:** If a trader has **no underlying exposure**, taking a long or short futures position creates pure directional price exposure—with high leverage because only initial margin is posted.

---

### Question 1.9
**Problem:** March call option, $K = \$50$, cost $c = \$2.50$, held to maturity. When is there a profit? When is it exercised? Describe the payoff/profit diagram.

**Solution:**
- **Exercised when:** $S_T > \$50$ (even at $S_T = \$51$, exercising captures $\$1.00$ toward offsetting the $\$2.50$ sunk cost, reducing loss from $\$2.50$ to $\$1.50$).
- **Profitable when:** $S_T > \$50 + \$2.50 = \mathbf{\$52.50}$.
- **Diagram profile (Long Call):** Flat at $-\$2.50$ for $S_T \le 50$; rises linearly with slope $+1$ from $(50, -2.50)$, crossing $0$ at $(52.50, 0)$, and reaching $+7.50$ at $S_T = 60$.

---

### Question 1.10
**Problem:** June put option, $K = \$60$, cost $p = \$4$, held to maturity. When does the **seller (short put)** make a profit? When is it exercised? Describe the diagram.

**Solution:**
- **Exercised (by the buyer) when:** $S_T < \$60$.
- **Seller makes a profit when:** $S_T > \$60 - \$4 = \mathbf{\$56.00}$. (At $S_T = 56$, buyer exercises for $\$4$, wiping out the $\$4$ premium received; for $S_T \in (56, 60)$, option is exercised against the seller, yet seller still keeps a net profit between $\$0$ and $\$4$.)
- **Diagram profile (Short Put):** Slope $+1$ from $(0, -56)$ passing through $(56, 0)$ up to $(60, +4)$, then flat at $+\$4$ for all $S_T \ge 60$.

---

### Question 1.11
**Problem:** In May, write a September call ($K = \$20$), $S_0 = \$18$, $c = \$2$. Describe cash flows if held to Sept and $S_T = \$25$.

**Solution:**
- **May (inception):** Receive $+\$2$ per share (or $+\$200$ for a 100-share contract).
- **September ($S_T = \$25$):** Buyer exercises the call. You must sell shares worth $\$25$ for $\$20$, creating an immediate cash outflow/loss of $\$5$ per share ($\$500$ per contract) at exercise.
- **Net profit (ignoring discounting):** $+\$2 - \$5 = \mathbf{-\$3/\text{share}}$ (**$-\$300$** per contract).

---

### Question 1.12
**Problem:** Write a December put ($K = \$30$) for $p = \$4$. Under what circumstances does the trader make a gain?

**Solution:**
Profit $= \$4 - \max(30 - S_T, 0)$. The trader makes a net gain whenever $S_T > 30 - 4 = \mathbf{\$26}$ (ignoring discounting). Specifically: maximum gain of $\$4$ if $S_T \ge \$30$, and partial gain of $(S_T - 26)$ if $\$26 < S_T < \$30$.

---

### Question 1.13
**Problem:** A company knows it will **receive** a foreign currency in 4 months. What type of option contract hedges this?

**Solution:**
**Buy a put option** on that foreign currency (4-month expiration). Since the company will receive the foreign currency and needs to sell it for domestic currency, it faces the risk that the foreign currency depreciates; a **long put** sets a guaranteed floor exchange rate while preserving upside if the foreign currency appreciates.

---

### Question 1.14
**Problem:** A U.S. company expects to **pay** $1\text{ million CAD}$ in 6 months. How to hedge with (a) forward and (b) option?

**Solution:**
- **(a) Forward:** Enter a **long** 6-month forward contract to **buy** $1\text{M CAD}$ at the quoted 6-month forward USD/CAD rate $F_0$. This locks in the exact USD cost $10^6 \times F_0$.
- **(b) Option:** **Buy** 6-month **call options** on $1\text{M CAD}$ at a chosen strike $K$ (USD per CAD), paying an upfront USD premium. This caps the maximum USD cost at $10^6 K$ (plus premium) while letting the company buy CAD cheaper in the spot market if CAD weakens below $K$.

---

### Question 1.15
**Problem:** Short forward on $100\text{ million JPY}$ at $K = \$0.0090/\text{JPY}$. Gain or loss if $S_T$ is (a) $\$0.0084/\text{JPY}$ and (b) $\$0.0101/\text{JPY}$?

**Solution:**
Short forward payoff $= 100{,}000{,}000 \times (0.0090 - S_T)$:
- **(a) $S_T = 0.0084$:** $10^8 \times (0.0090 - 0.0084) = 10^8 \times 0.0006 = \mathbf{+\$60{,}000}$.
- **(b) $S_T = 0.0101$:** $10^8 \times (0.0090 - 0.0101) = 10^8 \times (-0.0011) = \mathbf{-\$110{,}000}$ (loss of $\$110{,}000$).

---

### Question 1.16
**Problem:** The CME Group offers a futures contract on long-term Treasury bonds. Characterize the traders likely to use it.

**Solution:**
- **Hedgers:** Bond portfolio managers, pension funds, insurance companies, and mortgage lenders/banks hedging long-term interest-rate risk (going short futures to protect bond holdings against rising yields, or long futures to lock in yields for anticipated future cash inflows).
- **Speculators:** Macro/fixed-income traders taking leveraged directional views on long-term U.S. interest rates / Federal Reserve policy / inflation.
- **Arbitrageurs:** Fixed-income desks trading cash-and-carry basis between cheapest-to-deliver (CTD) Treasury bonds and T-bond futures (Ch. 6), or curve-arbitrage traders across 2y/5y/10y/30y futures.

---

### Question 1.17
**Problem:** *"Options and futures are zero-sum games."* What is meant by this?

**Solution:**
For every dollar gained by the party with the long position, the party with the short position loses exactly one dollar (ignoring commissions, clearing fees, and taxes):
$$\text{Gain}_{\text{long}} + \text{Gain}_{\text{short}} = 0$$
Unlike stocks or bonds—which pay real-economy dividends/coupons and can rise in aggregate—derivatives merely **transfer wealth** across counterparties based on the realized underlying price. *(Note: in economic welfare terms, they are **positive-sum** because risk reduction creates real value for risk-averse hedgers!)*

---

### Question 1.18
**Problem:** Describe the profit from: Long forward contract (at forward price $F_0$) + Long European put option (same maturity $T$, strike $K = F_0$).

**Solution:**
Let $p$ be the initial cost of the put option (forward costs $\$0$ to enter):
- Payoff from long forward $= S_T - F_0$.
- Payoff from long put ($K = F_0$) $= \max(F_0 - S_T, 0)$.
- **Combined payoff:**
  $$(S_T - F_0) + \max(F_0 - S_T, 0) = \max(S_T - F_0, 0)$$
  - If $S_T \ge F_0$: $(S_T - F_0) + 0 = S_T - F_0$.
  - If $S_T < F_0$: $(S_T - F_0) + (F_0 - S_T) = 0$.
- **Net Profit:** $\max(S_T - F_0, 0) - p$.
This is **identical to the payoff and profit of a long European call option** with strike $K = F_0$! (By Put-Call Parity in Ch. 11, an ATM-forward European call and put have the exact same price $c = p$.)

---

### Question 1.19
**Problem:** Bankers Trust / LTCB Index Currency Option Note (ICON). At maturity, if $S_T > 169$ (JPY/USD), holder receives $\$1{,}000$; if $84.5 \le S_T \le 169$, holder receives $1{,}000 - \max\left[0,\; 1{,}000\left(\frac{169}{S_T} - 1\right)\right]$; if $S_T < 84.5$, holder receives $\$0$. Show this ICON equals a regular bond plus two options.

**Solution:**
Notice that when $S_T < 84.5$, $\frac{169}{S_T} > 2$, so $1{,}000\left(\frac{169}{S_T} - 1\right) > 1{,}000$. Flooring the payoff at $0$ is equivalent to adding back $\max\left[0,\; 1{,}000\left(\frac{169}{S_T} - 2\right)\right]$. Thus, for **all** $S_T > 0$:
$$\text{Payoff} = 1{,}000 - \max\left[0,\; 1{,}000\left(\frac{169}{S_T} - 1\right)\right] + \max\left[0,\; 1{,}000\left(\frac{169}{S_T} - 2\right)\right]$$
Let $X_T = 1/S_T$ be the exchange rate expressed in **USD per JPY**. Factoring out $169{,}000$:
$$\text{Payoff} = 1{,}000 - 169{,}000\max\left(0,\; X_T - \frac{1}{169}\right) + 169{,}000\max\left(0,\; X_T - \frac{1}{84.5}\right)$$
Look at each term:
1. **$\$1{,}000$:** A **regular bond** paying $\$1{,}000$ principal at maturity.
2. **$-169{,}000\max(0, X_T - 1/169)$:** A **short position** in call options to buy $169{,}000\text{ JPY}$ at strike price $\$1/169 \approx \$0.005917/\text{JPY}$ (i.e., $169\text{ JPY/USD}$).
3. **$+169{,}000\max(0, X_T - 1/84.5)$:** A **long position** in call options to buy $169{,}000\text{ JPY}$ at strike price $\$1/84.5 \approx \$0.011834/\text{JPY}$ (i.e., $84.5\text{ JPY/USD}$).

*(Check: For $S_T > 169$, $X_T < 1/169$, both calls expire worthless $\implies \$1{,}000$. For $S_T < 84.5$, $X_T > 1/84.5$, both calls are exercised, yielding $1{,}000 - 169{,}000\left[(X_T - \frac{1}{169}) - (X_T - \frac{2}{169})\right] = 1{,}000 - 169{,}000(\frac{1}{169}) = \$0$.)*

---

### Question 1.20
**Problem:** On July 1, 2021, enter long forward to buy $10\text{M JPY}$ on Jan 1, 2022. On Sept 1, 2021, enter short forward to sell $10\text{M JPY}$ on Jan 1, 2022. Describe the payoff.

**Solution:**
Let $F_1$ be the forward price (USD/JPY) locked in on July 1, 2021, and $F_2$ be the forward price locked in on Sept 1, 2021. On January 1, 2022:
- Long forward payoff $= 10{,}000{,}000(S_T - F_1)$
- Short forward payoff $= 10{,}000{,}000(F_2 - S_T)$
- **Total payoff:**
  $$10{,}000{,}000(S_T - F_1) + 10{,}000{,}000(F_2 - S_T) = \mathbf{10{,}000{,}000(F_2 - F_1)}$$
The company locks in a **guaranteed, riskless cash flow** (positive if $F_2 > F_1$, negative if $F_2 < F_1$) settled on January 1, 2022, completely immune to $S_T$. *(Caveat: if the two forwards are with different counterparties, bilateral credit risk remains until Jan 1, 2022.)*

---

### Question 1.21
**Problem:** USD/GBP rates: Spot $= 1.2580$, 90-day forward $= 1.2556$, 180-day forward $= 1.2518$. Find arbitrage opportunities for:
(a) 180-day European call ($K = 1.22$) costs $2\text{¢}$ ($\$0.02$).
(b) 90-day European put ($K = 1.29$) costs $2\text{¢}$ ($\$0.02$).

**Solution:**
- **(a) Underpriced 180-day Call ($K = 1.22$, $c = 0.02$, $F_{180} = 1.2518$):**
  - **Action at $t=0$:** **Buy** the 180-day call for $\$0.02$ (borrowed at the USD risk-free rate) and **short** a 180-day forward contract to sell £1 at $1.2518$.
  - **Payoff at $T = 180\text{ days}$:**
    - If $S_T > 1.22$: Exercise call to buy £1 at $1.22$, deliver into short forward at $1.2518 \implies \text{cash flow} = 1.2518 - 1.2200 = \mathbf{+\$0.0318}$.
    - If $S_T \le 1.22$: Abandon call, buy £1 spot at $S_T \le 1.22$, deliver into short forward at $1.2518 \implies \text{cash flow} = 1.2518 - S_T \ge \mathbf{+\$0.0318}$.
  - **Arbitrage Profit:** Guaranteed at least $\$0.0318$ at $T=180\text{ days}$ for an upfront cost of $\$0.02$—an assured minimum gain of $\approx \$0.0118$ per £1 (adjusted slightly for 180-day interest on $\$0.02$, and potentially even higher if $S_T < 1.22$).

- **(b) Underpriced 90-day Put ($K = 1.29$, $p = 0.02$, $F_{90} = 1.2556$):**
  - **Action at $t=0$:** **Buy** the 90-day put for $\$0.02$ and go **long** a 90-day forward contract to buy £1 at $1.2556$.
  - **Payoff at $T = 90\text{ days}$:**
    - If $S_T < 1.29$: Buy £1 via long forward at $1.2556$, exercise put to sell £1 at $1.29 \implies \text{cash flow} = 1.2900 - 1.2556 = \mathbf{+\$0.0344}$.
    - If $S_T \ge 1.29$: Buy £1 via long forward at $1.2556$, sell spot at $S_T \ge 1.29 \implies \text{cash flow} = S_T - 1.2556 \ge \mathbf{+\$0.0344}$.
  - **Arbitrage Profit:** Guaranteed at least $\$0.0344$ at $T=90\text{ days}$ for an upfront cost of $\$0.02$—an assured minimum gain of $\approx \$0.0144$ per £1 (less 90-day financing on $\$0.02$, plus upside if $S_T > 1.29$).

---

### Question 1.22
**Problem:** Buy a call ($K = \$30$) for $c = \$3$. Can the trader ever exercise the option and lose money on the trade?

**Solution:**
**Yes!** Whenever the terminal stock price falls in the interval **$\$30 < S_T < \$33$**!
- Example: Suppose $S_T = \$31$. The trader **should exercise** because buying at $\$30$ a share worth $\$31$ yields $+\$1$, reducing the net loss from $-\$3$ (if unexercised) to $-\$2$ ($+1 - 3 = -2$). Never confuse the optimal **exercise decision** (ignores sunk cost $c$; exercise whenever $S_T > K$) with **overall trade profitability** (requires $S_T > K + c = \$33$).

---

### Question 1.23
**Problem:** Sell a put ($K = \$40$) for $p = \$5$. Max gain and max loss? How does this change if it is a call option?

**Solution:**
- **Short Put ($K = \$40, p = \$5$):**
  - Maximum gain: **$\$5$/share** (if $S_T \ge \$40$).
  - Maximum loss: **$\$35$/share** (if $S_T = \$0$: buy for $\$40$, worth $\$0$, offset by $\$5$ premium: $5 - 40 = -35$).
- **Short Call ($K = \$40, c = \$5$):**
  - Maximum gain: **$\$5$/share** (if $S_T \le \$40$).
  - Maximum loss: **Unlimited** (since $S_T$ has no theoretical upper bound, $5 - (S_T - 40) \to -\infty$ as $S_T \to \infty$).

---

### Question 1.24
**Problem:** *"Buying a put option on a stock when the stock is owned is a form of insurance."* Explain.

**Solution:**
If you own a stock worth $S_0$ and buy a put with strike $K$, you guarantee that even if the stock crashes below $K$, you can sell it for $K$ (capping your worst-case portfolio value at $K - p$). Meanwhile, if the stock rallies, you keep the full gain (minus the premium $p$). Just like homeowner's or auto insurance, you pay a fixed upfront premium ($p$) to eliminate catastrophic downside loss below a deductible ($S_0 - K$) while keeping your asset.

---

### Question 1.25
**Problem:** From Table 1.2 (May 21, 2020): AAPL spot ask $= \$316.50$; Sept $320$ Call ask $= \$21.70$. Compare (i) buy 100 shares vs. (ii) buy 100 Sept $320$ calls (1 contract). Find (a) upfront cost, (b) gain if Sept $S_T = \$400$, (c) loss if Sept $S_T = \$300$.

**Solution:**
| Metric | Strategy (i): 100 Shares | Strategy (ii): 100 Calls ($K=320$) |
|---|---:|---:|
| **(a) Upfront Cost** | $100 \times 316.50 = \mathbf{\$31{,}650}$ | $100 \times 21.70 = \mathbf{\$2{,}170}$ |
| **(b) Gain if $S_T = \$400$** | $100(400 - 316.50) = \mathbf{+\$8{,}350}$ ($+26.38\%$) | $100(400 - 320) - 2{,}170 = \mathbf{+\$5{,}830}$ ($+268.66\%$) |
| **(c) Loss if $S_T = \$300$** | $100(300 - 316.50) = \mathbf{-\$1{,}650}$ ($-5.21\%$) | Options expire worthless $\implies \mathbf{-\$2{,}170}$ ($-100\%$) |

---

### Question 1.26
**Problem:** What is arbitrage? Mining stock is $\$50\text{ USD}$ on NYSE and $\$60\text{ CAD}$ on TSX; FX rate is $1\text{ USD} = 1.21\text{ CAD}$. Explain the arbitrage and price adjustment.

**Solution:**
- **Arbitrage:** Simultaneously entering offsetting trades across two or more markets to lock in a riskless profit.
- **Pricing check:** NYSE price in CAD $= \$50 \times 1.21 = \mathbf{\$60.50\text{ CAD}} > \$60.00\text{ CAD}$ on TSX (equivalently, TSX price in USD $= 60 / 1.21 = \$49.5868\text{ USD} < \$50.00$).
- **Arbitrage trade:** Simultaneously **buy** shares on TSX at $\$60\text{ CAD}$ and **sell** shares on NYSE at $\$50\text{ USD}$ (converting proceeds at $1.21\text{ CAD/USD}$).
- **Riskless profit (before transaction costs):** $\mathbf{\$0.50\text{ CAD}}$ (or $\mathbf{\$0.4132\text{ USD}}$) per share.
- **Price impact:** Buying on TSX drives the CAD price up; selling on NYSE drives the USD price down (and converting USD to CAD puts slight downward pressure on CAD/USD) until $\text{Price}_{\text{TSX}} = \text{Price}_{\text{NYSE}} \times \text{FX}$.

---

### Question 1.27
**Problem:** Trader A: Long forward ($K = \$1{,}000$, 1 year). Trader B: Long call ($K = \$1{,}000$, 1 year, cost $\$100$). Compare positions and show profit as a function of $S_T$.

**Solution:**
- **Core difference:** Trader A is **obligated** to buy at $\$1{,}000$ (pays $\$0$ upfront); Trader B has the **right** (not obligation) to buy at $\$1{,}000$ (pays $\$100$ upfront).
- **Profits as a function of $S_T$ (ignoring financing/discounting):**
  - **Trader A (Forward):** $\text{Profit}_A = S_T - 1{,}000$.
  - **Trader B (Call):** $\text{Profit}_B = \max(S_T - 1{,}000, 0) - 100$.
- **Comparison by region:**
  - $S_T < 900$: Trader B loss capped at $-\$100$; Trader A loses $1{,}000 - S_T > \$100$ (e.g., at $S_T = 700$, A loses $\$300$, B loses $\$100$).
  - $900 < S_T < 1{,}000$: Trader A outperforms B (A loses $< \$100$, B loses $\$100$).
  - $S_T \ge 1{,}000$: Trader A earns $S_T - 1{,}000$; Trader B earns $S_T - 1{,}100$ (A beats B by exact $\$100$ option cost). Breakevens: $S_T = \$1{,}000$ for A, $S_T = \$1{,}100$ for B.

---

### Question 1.28
**Problem:** In March, sell 1 July put contract ($S_0 = \$42, K = \$40, p = \$3$). What did the investor agree to? When is it profitable? What are the risks?

**Solution:**
- **Commitment:** Received $\$300$ ($100 \times \$3$) upfront in exchange for the obligation to **buy 100 shares at $\$40$/share** ($\$4{,}000$ total) if exercised by the put buyer before or at July expiration.
- **Profitable when:** $S_T > 40 - 3 = \mathbf{\$37.00}$ at exercise/maturity (maximum profit of $\$300$ if $S_T \ge \$40$).
- **Risks:** If the stock plunges below $\$37$, the investor suffers losses up to a **maximum loss of $\$3{,}700$** (if $S_T = 0$: forced to pay $\$4{,}000$ for worthless stock, net of the $\$300$ premium).

---

### Question 1.29
**Problem:** U.S. company must pay **€3 million** in 3 months; spot $= 1.1500\text{ USD/EUR}$. Discuss hedging via forward vs. options.

**Solution:**
- **Risk:** Euro appreciation (USD/EUR rising above $1.1500$) increases the USD cost of the €3M payment.
- **Forward hedge:** Enter a **long 3-month forward** to buy €3M at the 3-month forward ask rate $F_0$. Cost is completely fixed at $3{,}000{,}000 \times F_0$ USD—zero upfront fee, zero downside surprise, zero upside benefit if EUR falls.
- **Option hedge:** **Buy** 3-month **call options** on €3M at a chosen strike $K$ (e.g., $K = 1.1500$), paying an upfront USD premium. Caps worst-case USD cost at $3{,}000{,}000 K + \text{premium}$, while allowing the firm to buy euros cheaper in the spot market if USD/EUR drops below $K$.

---

### Question 1.30
**Problem:** $S_0 = \$29$. Buy 1 call contract ($K_1 = \$30$) at $\$2.75$, and sell 1 call contract ($K_2 = \$32.50$) at $\$1.50$, same maturity. Describe the position.

**Solution:**
This is a **bull call spread** (discussed in detail in Ch. 12):
- **Initial net cost (debit):** $100 \times (\$2.75 - \$1.50) = \mathbf{\$125}$ ($\$1.25/\text{share}$).
- **Payoff & Profit across $S_T$ (per share / per 100-share contract):**
  - **$S_T \le \$30$:** Both calls expire worthless $\implies$ Payoff $= \$0$, **Net Loss $= -\$1.25/\text{sh}$ ($-\$125$)** *(max loss)*.
  - **$\$30 < S_T < \$32.50$:** Long $30$ call exercised, short $32.50$ call expires $\implies$ Payoff $= S_T - 30$, **Net Profit $= (S_T - 31.25)/\text{sh}$**. Breakeven at $S_T = \mathbf{\$31.25}$.
  - **$S_T \ge \$32.50$:** Both calls exercised $\implies$ Payoff $= (S_T - 30) - (S_T - 32.50) = \$2.50/\text{sh}$, **Net Profit $= \$2.50 - \$1.25 = \mathbf{+\$1.25/\text{sh}}$ ($+\$125$)** *(max gain)*.
- **Economic intuition:** The trader bets the stock will rise modestly (above $\$31.25$), capping upside at $\$32.50$ in exchange for cutting the option purchase cost in half.

---

### Question 1.31
**Problem:** Gold spot $= \$1{,}200/\text{oz}$; 1-year forward $= \$1{,}300/\text{oz}$; borrowing rate $= 3\%$ p.a.; storage cost $= 0$, income $= 0$. What should an arbitrageur do?

**Solution:**
Fair 1-year forward price $= \$1{,}200 \times 1.03 = \mathbf{\$1{,}236/\text{oz}} < \$1{,}300/\text{oz}$ (forward is overpriced).
- **At $t=0$:**
  1. Borrow $\$1{,}200$ per ounce at $3\%$ for 1 year.
  2. Buy 1 oz of gold spot for $\$1{,}200$.
  3. Enter a **short** 1-year forward contract to sell 1 oz of gold at $\$1{,}300$.
  *(Net cash flow at $t=0$ is $\$0$.)*
- **At $t=1\text{ year}$:**
  1. Deliver the gold under the forward contract for $\$1{,}300$.
  2. Repay the loan with interest: $\$1{,}200 \times 1.03 = \$1{,}236$.
  3. **Riskless arbitrage profit:** $\$1{,}300 - \$1{,}236 = \mathbf{+\$64.00\text{ per ounce}}$!

---

### Question 1.32
**Problem:** Own 100 AAPL shares ($S_0 \approx \$316$). Compare (i) buying 1 Dec $\$290$ put contract at $\$21.30$ ($\$2{,}130$) vs. (ii) placing a stop-loss order to sell 100 shares if AAPL hits $\$290$.

**Solution:**
- **Advantages of Stop-Loss (ii):** Zero upfront cost (saves $\$2{,}130$); if AAPL never touches $\$290$, you outperform the put-hedged portfolio by $\$2{,}130$.
- **Critical Disadvantages of Stop-Loss (ii) vs. Put Option (i):**
  1. **Gap / Overnight Jump Risk:** A stop-loss turns into a *market* order once triggered. If AAPL closes at $\$300$ and opens at $\$240$ on bad news, the stop-loss sells at **$\$240$** ($\$5{,}000$ worse than expected!), whereas the put option **guarantees** a sale price of **$\$290$**.
  2. **Whipsaw Risk:** If AAPL briefly dips to $\$289.50$ and then rallies to $\$400$, the stop-loss liquidates your shares at $\$289.50$ and locks in the loss, missing the entire rally. With the put option, you stay invested in the shares and participate in the rally to $\$400$.
- *(Advanced link to Ch. 19: A stop-loss is NOT a zero-cost replication of a put—in continuous time with zero jumps, repeatedly buying at $290+\epsilon$ and selling at $290-\epsilon$ if it oscillates around $290$ incurs infinite transaction costs / expected rebalancing loss equal to the put's Black-Scholes price!)*

---

### Question 1.33
**Problem:** Standard Oil zero-coupon bond pays at maturity: $\$1{,}000 + 170 \times \max(0, \min(S_T, 40) - 25)$, where $S_T$ is oil price per barrel (capped additional amount $= 170 \times 15 = \$2{,}550$). Show it equals a regular bond + long calls ($K=25$) + short calls ($K=40$).

**Solution:**
Notice that for any $S_T \ge 0$, the capped linear ramp above $25$ is identically:
$$170 \times \max(0, \min(S_T, 40) - 25) = 170\max(S_T - 25, 0) - 170\max(S_T - 40, 0)$$
Verify across all three price regions:
1. **$S_T \le 25$:** Bond pays $\$1{,}000 + 0 - 0 = \mathbf{\$1{,}000}$. Matches!
2. **$25 < S_T \le 40$:** Bond pays $\$1{,}000 + 170(S_T - 25) - 0$. Matches! (At $S_T = 40$, additional amount $= 170 \times 15 = \$2{,}550$, total $\$3{,}550$.)
3. **$S_T > 40$:** Bond pays $\$1{,}000 + 170(S_T - 25) - 170(S_T - 40) = 1{,}000 + 170(40 - 25) = \mathbf{\$3{,}550}$. Matches!

Therefore, the Standard Oil bond is **identically replicated** by:
- A **regular zero-coupon bond** with face value $\$1{,}000$,
- **Long $170$ European call options** on oil with strike $K_1 = \$25$, and
- **Short $170$ European call options** on oil with strike $K_2 = \$40$.

---

### Question 1.34
**Problem:** Treasurer will have **£1 million** to sell in 6 months. Wants: if $S_T < 1.19$, get $1.19$; if $S_T > 1.25$, accept $1.25$; if $1.19 \le S_T \le 1.25$, sell at $S_T$. How do you use options to satisfy the treasurer?

**Solution:**
Construct a **collar** (also called a **range forward** in FX):
- **Buy** a 6-month European **put option** on £1,000,000 with strike $K_1 = 1.19$ (right to sell £1M at $1.19$).
- **Sell** a 6-month European **call option** on £1,000,000 with strike $K_2 = 1.25$ (obligation to sell £1M at $1.25$ if counterparty exercises).

**Verify USD Proceeds (plus £1M spot sale at $S_T$):**
- **$S_T < 1.19$:** Treasurer exercises the put $\implies$ receives **$\$1{,}190{,}000$** ($1.19$/£); short call expires worthless.
- **$1.19 \le S_T \le 1.25$:** Both options expire worthless $\implies$ sells £1M spot for **$\$1{,}000{,}000 \times S_T$**.
- **$S_T > 1.25$:** Put expires worthless; counterparty exercises the call $\implies$ treasurer sells £1M at $1.25$ and receives **$\$1{,}250{,}000$**.

*(Note on Table 1.1 pricing: The 6-month forward rate is $\sim 1.2227$, roughly midway between $1.19$ and $1.25$, so the premium received from selling the $1.25$ call largely—or completely, if strikes are calibrated to a **zero-cost collar**—pays for the $1.19$ put!)*

---

## 14. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 2 (Futures Markets and Central Counterparties)**, make sure you can answer all of these from first principles without looking at notes:

1. **Market Architecture:** Explain novation, why CCPs and clearing houses exist, what bilateral ISDA/CSA agreements cover, the three post-2008 OTC rules (SEFs, CCPs, repositories), portfolio compression, and the gap between OTC notional ($\$558.5\text{T}$) and gross market value ($\$11.6\text{T}$).
2. **Payoff Engineering:** Instantly draw and write the formulas for Long/Short Forwards, Calls, and Puts—and decompose arbitrary piecewise-linear structured notes (like Q1.19, Q1.33, Q1.34) into bonds + forwards + vanilla calls/puts.
3. **No-Arbitrage Instinct:** Derive $F_0 = S_0(1+r)^T$ via cash-and-carry / reverse cash-and-carry, explain why $E[S_T]$ disappears, and spot option lower-bound violations (like Q1.21) immediately.
4. **Hedging vs. Speculation vs. Arbitrage:** Distinguish linear risk neutralization (forwards) from convex insurance (options), quantify futures/option leverage, and articulate why stop-loss orders fail to replicate protective puts.
5. **Risk Governance:** Diagnose *why* Lehman failed (31:1 leverage, short-term funding run, CRO sidelined, collateral entanglement) and *how* rogue traders like Kerviel and Leeson masked directional speculation as arbitrage.
