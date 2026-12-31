# Chapter 3: Hedging Strategies Using Futures — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 3 (pp. 70–97), including Practice Questions 3.1–3.25 and the Appendix on the Capital Asset Pricing Model.

> **Chapter Thesis:** A hedge is a futures position chosen so that its P&L offsets the P&L of an existing exposure. A **perfect hedge** (one that removes all risk) is rare. Real hedges leave **basis risk** for three reasons: the asset may differ from the futures underlying, the transaction date may be uncertain, or the futures may have to be closed out before delivery. The quantitative core of the chapter is the **minimum-variance hedge ratio** $h^* = \rho\,\sigma_S/\sigma_F$. Its equity-market version is the **beta hedge** $N^* = \beta V_A/V_F$. Its long-horizon version is **stack and roll**, and Metallgesellschaft showed how a stack and roll can fail through funding (liquidity) risk even when it reduces economic risk.

---

## Table of Contents

1. [Big Picture & Notation](#1-big-picture--notation)
2. [Section 3.1 — Basic Principles: Short Hedges & Long Hedges](#2-section-31--basic-principles-short-hedges--long-hedges)
3. [Section 3.2 — Arguments For and Against Hedging](#3-section-32--arguments-for-and-against-hedging)
4. [Business Snapshot 3.1 — Hedging by Gold Mining Companies](#4-business-snapshot-31--hedging-by-gold-mining-companies)
5. [Section 3.3 — Basis Risk](#5-section-33--basis-risk)
6. [Section 3.4 — Cross Hedging, Minimum-Variance Hedge Ratio, Daily Settlement & Tailing](#6-section-34--cross-hedging-minimum-variance-hedge-ratio-daily-settlement--tailing)
7. [Section 3.5 — Stock Index Futures & Beta Hedging](#7-section-35--stock-index-futures--beta-hedging)
8. [Section 3.6 — Stack and Roll](#8-section-36--stack-and-roll)
9. [Business Snapshot 3.2 — Metallgesellschaft: Hedging Gone Awry](#9-business-snapshot-32--metallgesellschaft-hedging-gone-awry)
10. [Summary & Further Reading](#10-summary--further-reading)
11. [Appendix — The Capital Asset Pricing Model](#11-appendix--the-capital-asset-pricing-model)
12. [Advanced Quantitative Extensions](#12-advanced-quantitative-extensions)
13. [Complete Worked Solutions to All Practice Questions (3.1–3.25)](#13-complete-worked-solutions-to-all-practice-questions-31325)
14. [Mastery Checklist & Formula Sheet](#14-mastery-checklist--formula-sheet)

---

## 1. Big Picture & Notation

### 1.1 What This Chapter Covers
- **Hedge-and-forget strategies:** the hedger opens a futures position at the start of the hedge and closes it at the end, with no adjustment in between. Dynamic hedging, where the position is rebalanced often, is covered in Chapter 19.
- Futures are first **treated as forwards** (daily settlement is ignored). Section 3.4 then adds the corrections needed for daily settlement: percentage-change hedge ratios and **tailing**.

### 1.2 Master Notation

| Symbol | Meaning |
|---|---|
| $S_1, S_2$ | Spot price of the hedged asset at hedge start $t_1$ / hedge close $t_2$ |
| $F_1, F_2$ | Futures price at $t_1$ / $t_2$ |
| $b_1, b_2$ | Basis $= S - F$ at $t_1$ / $t_2$ |
| $S_2^*$ | Spot price at $t_2$ of the asset *underlying the futures* (when it differs from the hedged asset) |
| $\Delta S, \Delta F$ | Change in spot / futures price over the life of the hedge |
| $\sigma_S, \sigma_F, \rho$ | Std. dev. of $\Delta S$, std. dev. of $\Delta F$, correlation between them |
| $h, h^*$ | Hedge ratio, minimum-variance hedge ratio |
| $Q_A, Q_F$ | Units of exposure, units per futures contract |
| $V_A, V_F$ | $V_A = S Q_A$ (value of exposure); $V_F = F Q_F$ (value of one contract) |
| $\hat\sigma_S, \hat\sigma_F, \hat\rho, \hat h$ | Same quantities computed from **percentage one-day changes** |
| $\beta$ | CAPM beta of a portfolio relative to the index |

### 1.3 The One Rule That Picks the Direction

| Exposure | Effect of a price rise | Hedge | Typical users |
|---|---|---|---|
| Own the asset, or will own and sell it later | Gain | **Short hedge** (sell futures) | Oil producers, farmers, exporters receiving FX |
| Must buy the asset later | Loss | **Long hedge** (buy futures) | Fabricators, airlines, importers paying FX |

---

## 2. Section 3.1 — Basic Principles: Short Hedges & Long Hedges

### 2.1 The Neutralization Principle
Suppose a company gains \$10,000 for each 1¢ rise in a commodity price and loses \$10,000 for each 1¢ fall. To neutralize this it needs a futures position that **loses** \$10,000 per 1¢ rise and **gains** \$10,000 per 1¢ fall, which is a short position. Formally, if the exposure P&L is $Q_A\,\Delta S$, choose the futures position so that

$$\Pi_{\text{total}} = Q_A\,\Delta S - N Q_F\,\Delta F \approx 0 .$$

### 2.2 Short Hedge — Oil Producer (worked example)
- **Date:** May 15. The producer has agreed to sell **1 million barrels** at the market price on **August 15**.
- **Exposure:** \$10,000 per 1¢ change in price ($10^6 \times \$0.01$).
- Spot $= \$50$, August futures $F_1 = \$49$. Contract size is 1,000 bbl, so it **shorts 1,000 contracts**.
- August is the delivery month, so on August 15 the futures price ≈ spot price.

| Aug 15 spot $S_2$ | Received from oil sale | Futures P&L per bbl $(F_1 - F_2)$ | Total per bbl | Total |
|---|---|---|---|---|
| \$45 | \$45M | $49 - 45 = +\$4$ | **\$49** | **\$49M** |
| \$55 | \$55M | $49 - 55 = -\$6$ | **\$49** | **\$49M** |

**Lesson:** the hedge locks in roughly the **futures price** of \$49, not the current spot price of \$50.

### 2.3 Long Hedge — Copper Fabricator (worked example)
- **Date:** January 15. The fabricator needs **100,000 lb** of copper on **May 15**.
- Spot = 340¢/lb, May futures = 320¢/lb. CME contract = 25,000 lb, so it goes **long 4 contracts**.

| May 15 spot | Futures P&L | Cost of copper | Net cost |
|---|---|---|---|
| 325¢ | $100{,}000 \times (3.25 - 3.20) = +\$5{,}000$ | \$325,000 | **\$320,000** |
| 305¢ | $100{,}000 \times (3.20 - 3.05) = -\$15{,}000$ (loss) | \$305,000 | **\$320,000** |

**Why not buy the copper spot on January 15?** The fabricator would pay 340¢ instead of 320¢, and would also pay interest and storage costs. A firm that uses copper continuously may accept this because having the copper on hand is convenient (the **convenience yield**, Section 5.11). A firm that does not need the copper until May 15 prefers the futures.

### 2.4 Practical Caveats
1. **Delivery is usually avoided.** The hedge works the same way if delivery occurs, but delivery is costly and inconvenient. Long hedgers in particular close out **before the delivery period**.
2. **Daily settlement** has a small effect: the futures P&L arrives day by day over the life of the hedge rather than all at the end. This is the basis for *tailing* (§6.6, §12.2).

---

## 3. Section 3.2 — Arguments For and Against Hedging

**For hedging:** Most non-financial firms make goods, sell goods, or provide services. They have no edge in forecasting interest rates, exchange rates, or commodity prices (even experts often get these wrong). Hedging removes unpleasant surprises and lets management focus on the core business. In practice, though, **many risks are left unhedged**, for the reasons below.

### 3.1 Hedging and Shareholders
- **Argument:** Shareholders can hedge for themselves.
- **Counter-arguments:** (i) Shareholders have **less information** than managers about the firm's risks. (ii) **Transaction costs** per dollar hedged are lower for large trades, so hedging is cheaper inside the firm.
- **What shareholders do better:** they can **diversify**. A shareholder who owns both a copper user and a copper producer has little net copper exposure. If management acts for well-diversified shareholders, hedging may be unnecessary in many situations. How much managers actually think this way is unclear.

### 3.2 Hedging and Competitors — Table 3.1
If an industry passes raw-material costs through to output prices, a firm that does **not** hedge has **stable margins**, and a firm that **does** hedge has volatile margins.

**Table 3.1 — Danger in hedging when competitors do not hedge (gold jewelry):**

| Change in gold price | Effect on price of gold jewelry | Profits of TakeaChance Co. (unhedged, like the industry) | Profits of SafeandSure Co. (hedged) |
|---|---|---|---|
| Increase | Increase | None | **Increase** |
| Decrease | Decrease | None | **Decrease** |

In extreme cases, SafeandSure's "hedge" can push its margin negative. **Moral:** look at the whole picture. The relevant exposure is to **profit**, not to the input price alone. In mathematical terms, if the output price $P$ moves with gold $G$ so that $\partial(\text{margin})/\partial G \approx 0$, the firm's natural exposure is already about zero, and adding a futures position *creates* risk.

### 3.3 Hedging Can Lead to a Worse Outcome
A hedge removes risk **ex ante**. It does not guarantee a better result **ex post**. In the oil example, if oil ends at \$59, the futures loses \$10/bbl (\$10M) while the oil sale gains \$10M. The **president–treasurer dialogue** in the book makes the point: the president looks only at the \$10M futures loss and ignores the offsetting gain in the business ("That's like saying we do not need to worry when our sales are down in California because they are up in New York"). The treasurer risks losing a bonus for a sensible decision.

**Remedy:** All senior executives should understand hedging *before* the program starts. Ideally the **board of directors** sets hedging strategy, and it is communicated clearly to management and shareholders.

> **Principal–agent insight:** Hedging lowers risk for the firm but can raise **career risk** for the treasurer. Evaluating the futures P&L on its own, separated from the hedged exposure, is a form of *mental accounting* that pushes treasurers toward under-hedging.

---

## 4. Business Snapshot 3.1 — Hedging by Gold Mining Companies

- A mine takes several years to exhaust. Once production starts, the company has a **large, long-dated exposure** to the gold price. A mine that looks profitable at the outset can become unprofitable if gold falls sharply.
- **Two investor clienteles:** non-hedgers attract investors who *want* gold exposure. Hedgers estimate monthly production for the next few years and lock in prices on all or part of it with short futures or forwards.
- **How a bank (e.g., Goldman Sachs) prices and hedges a 1-year fixed-price purchase from a miner:**
  1. Borrow gold from a central bank, paying the **lease rate** $\ell$.
  2. Sell it spot immediately and invest the proceeds at the **risk-free rate** $r$.
  3. In one year, buy the gold from the miner at the agreed price $K$ and return it to the central bank.

  The bank breaks even when $K = S_0(1+r) - \ell S_0$ (lease paid in dollars on the spot value). This is the maximum price it should quote. With continuous compounding the analogous result is $K = S_0 e^{(r-\ell)T}$: the **lease rate works like a dividend yield**, which previews the forward pricing of Chapter 5. Practice Question 3.18 applies this.

---

## 5. Section 3.3 — Basis Risk

### 5.1 Why Hedges Are Imperfect
1. The hedged asset may differ from the futures underlying.
2. The buy or sell date may be uncertain.
3. The hedge may need to be closed out before the futures delivery month.

### 5.2 Definition of the Basis

$$\boxed{\text{Basis} = \text{Spot price of asset to be hedged} - \text{Futures price of contract used}}$$

(For financial futures the reverse definition, Futures − Spot, is sometimes used.)

- If the hedged asset is the futures underlying, the basis is **zero at expiration** (convergence). Before expiration it can be positive or negative.
- **Strengthening** = the basis increases. **Weakening** = the basis decreases.

**Figure 3.1 (conceptual):** Spot and futures paths converge toward each other as time runs from $t_1$ to $t_2$. In the figure the basis is positive before expiration and shrinks to zero at maturity.

```
price
  |  Spot  ~~~~~\_
  |               \~~~~~__
  |  Futures ____/~~~~~~~~ \__~~~___ (converge at expiry)
  |
  +----------------------------------------> time
      t1                              t2 (expiry)
```

### 5.3 Algebra of Basis Risk
Let $b_1 = S_1 - F_1$ and $b_2 = S_2 - F_2$.

**Short hedger (selling the asset at $t_2$):** Receives $S_2$ for the asset plus $F_1 - F_2$ on the futures:

$$\text{Effective price} = S_2 + F_1 - F_2 = F_1 + b_2 .$$

**Long hedger (buying at $t_2$):** Pays $S_2$ and loses $F_1 - F_2$ on the futures:

$$\text{Effective price paid} = S_2 + F_1 - F_2 = F_1 + b_2 .$$

$F_1$ is known at $t_1$. **Basis risk is the uncertainty in $b_2$.** If $b_2$ were known, the hedge would be perfect.

**Numerical example (verified):** $S_1 = 2.50$, $F_1 = 2.20$, $S_2 = 2.00$, $F_2 = 1.90$, so $b_1 = 0.30$ and $b_2 = 0.10$. Effective price $= 2.00 + 2.20 - 1.90 = 2.20 + 0.10 = \mathbf{\$2.30}$.

**Who gains from an unexpected basis change:**

| Basis move (unexpected) | Short hedger (seller) | Long hedger (buyer) |
|---|---|---|
| Strengthens ($b_2 \uparrow$) | **Better** (receives more) | **Worse** (pays more) |
| Weakens ($b_2 \downarrow$) | **Worse** | **Better** |

### 5.4 Decomposition Under Cross Hedging
Let $S_2^*$ be the time-$t_2$ price of the futures' own underlying. Then

$$S_2 + F_1 - F_2 = F_1 + \underbrace{(S_2^* - F_2)}_{\text{basis if assets were identical}} + \underbrace{(S_2 - S_2^*)}_{\text{basis from asset mismatch}} .$$

Cross hedging adds the second term, which **increases basis risk**.

### 5.5 Choice of Contract
Two decisions: (1) **the underlying asset**: choose the futures whose price is most highly correlated with the exposure; (2) **the delivery month**.

**Delivery-month rule of thumb:** choose the delivery month **as close as possible to, but later than,** the hedge expiration. Reasons: futures prices can be erratic in the delivery month, and long hedgers risk having to take physical delivery. Basis risk grows as the gap between hedge expiration and delivery month grows.

| Delivery months: Mar, Jun, Sep, Dec | Contract used |
|---|---|
| Hedge expires Dec, Jan, Feb | March |
| Hedge expires Mar, Apr, May | June |
| Hedge expires Jun, Jul, Aug | September |
| Hedge expires Sep, Oct, Nov | December |

*Liquidity caveat:* liquidity is concentrated in short-dated contracts, so hedgers may use short maturities and roll them (§8).

### 5.6 Example 3.1 — Yen Short Hedge (verified)
- **March 1:** A U.S. company expects to receive **¥50 million** at end-July. CME yen contract = ¥12.5M, so it **shorts 4 September contracts**.
- $F_1 = 1.0800$ ¢/¥. At close-out: $S_2 = 1.0200$, $F_2 = 1.0250$.
- Futures gain $= 1.0800 - 1.0250 = 0.0550$ ¢/¥. Basis $b_2 = 1.0200 - 1.0250 = -0.0050$.
- Effective price $= 1.0200 + 0.0550 = 1.0800 + (-0.0050) = \mathbf{1.0750}$ ¢/¥.
- Total received $= 50\text{M} \times \$0.01075 = \mathbf{\$537{,}500}$.

### 5.7 Example 3.2 — Crude Oil Long Hedge (verified)
- **June 8:** A company must buy **20,000 bbl** in October or November. It goes **long 20 December contracts** at $F_1 = \$48.00$.
- **November 10:** It buys the oil and closes out. $S_2 = \$50.00$, $F_2 = \$49.10$.
- Futures gain $= 49.10 - 48.00 = \$1.10$. Basis $b_2 = 50.00 - 49.10 = +\$0.90$.
- Effective price $= 50.00 - 1.10 = 48.00 + 0.90 = \mathbf{\$48.90}$/bbl. Total $= 48.90 \times 20{,}000 = \mathbf{\$978{,}000}$.

---

## 6. Section 3.4 — Cross Hedging, Minimum-Variance Hedge Ratio, Daily Settlement & Tailing

### 6.1 Cross Hedging & the Hedge Ratio
**Cross hedging** means the hedged asset differs from the futures underlying. Example: an airline hedges **jet fuel** with **heating oil** futures because jet fuel futures trade thinly.
**Hedge ratio** $h$ = (size of futures position) / (size of exposure). With identical assets, $h = 1$ is natural. In a cross hedge, $h=1$ is generally **not** optimal.

### 6.2 Minimum-Variance Hedge Ratio (no daily settlement)
Assume a linear relation (Figure 3.2, a scatter of $\Delta S$ against $\Delta F$ with a best-fit line):

$$\Delta S = a + b\,\Delta F + \varepsilon .$$

The change in value per unit of exposure with hedge ratio $h$ is

$$\Delta S - h\,\Delta F = a + (b-h)\Delta F + \varepsilon ,$$

and its variance is minimized at $h = b$. From the OLS slope formula:

$$\boxed{h^* = \rho\,\frac{\sigma_S}{\sigma_F}} \tag{3.1}$$

- $\rho = 1$, $\sigma_F = \sigma_S$ gives $h^* = 1$ (futures mirrors spot).
- $\rho = 1$, $\sigma_F = 2\sigma_S$ gives $h^* = 0.5$ (futures moves twice as much as spot).
- **Figure 3.3:** The variance of the hedged position is a **parabola in $h$** with its minimum at $h^*$.
- **Hedge effectiveness** = fraction of variance removed $= R^2 = \rho^2$.
- Estimation uses non-overlapping historical intervals. Ideally each interval matches the hedge horizon; shorter intervals are often used to get enough observations.

### 6.3 Optimal Number of Contracts

$$\boxed{N^* = \frac{h^* Q_A}{Q_F}} \tag{3.2}$$

### 6.4 Example 3.3 — Airline Jet-Fuel Cross Hedge (Table 3.2, fully recomputed)
**Table 3.2 — Monthly changes (per gallon):**

| Month $i$ | $\Delta F$ (heating oil futures) | $\Delta S$ (jet fuel) |
|---|---|---|
| 1 | 0.021 | 0.029 |
| 2 | 0.035 | 0.020 |
| 3 | −0.046 | −0.044 |
| 4 | 0.001 | 0.008 |
| 5 | 0.044 | 0.026 |
| 6 | −0.029 | −0.019 |
| 7 | −0.026 | −0.010 |
| 8 | −0.029 | −0.007 |
| 9 | 0.048 | 0.043 |
| 10 | −0.006 | 0.011 |
| 11 | −0.036 | −0.036 |
| 12 | −0.011 | −0.018 |
| 13 | 0.019 | 0.009 |
| 14 | −0.027 | −0.032 |
| 15 | 0.029 | 0.023 |

**Python recomputation (sample statistics, $n-1$ divisor):**

| Statistic | Python value | Hull (rounded) |
|---|---|---|
| $\sigma_F$ | 0.031343 | 0.0313 |
| $\sigma_S$ | 0.026255 | 0.0263 |
| $\rho$ | 0.928372 | 0.928 |
| $h^* = \rho\sigma_S/\sigma_F$ | **0.7777** (= OLS slope; intercept 0.000874) | 0.78 |
| $R^2 = \rho^2$ | 0.8619 | — |

- $h^* = 0.928 \times 0.0263/0.0313 = 0.78$.
- Heating oil contract = 42,000 gal. $N^* = 0.78 \times 2{,}000{,}000 / 42{,}000 = 37.14$, which rounds to **37 contracts long**. (The unrounded $h^*$ gives 37.03, also 37.)
- Hedged variance per gallon falls from $6.893\times10^{-4}$ to $9.52\times10^{-5}$, about **86% removed**. A naive $h = 1$ leaves $1.438\times10^{-4}$, i.e., it **over-hedges**.

### 6.5 Impact of Daily Settlement — Percentage-Change Hedge Ratio
With daily settlement, a futures hedge is a **series of one-day hedges**. Let $\hat\sigma_S, \hat\sigma_F$ be the std. devs. of *percentage* one-day changes, and $\hat\rho$ their correlation. The std. devs. of one-day *price* changes are $\hat\sigma_S S$ and $\hat\sigma_F F$. Applying (3.1) to one-day changes:

$$h^* = \hat\rho\,\frac{\hat\sigma_S S}{\hat\sigma_F F}, \qquad N^* = \hat\rho\,\frac{\hat\sigma_S S Q_A}{\hat\sigma_F F Q_F}.$$

Define $\hat h = \hat\rho\,\hat\sigma_S/\hat\sigma_F$, the slope from regressing daily **percentage** spot changes on daily percentage futures changes. Then

$$\boxed{N^* = \hat h\,\frac{V_A}{V_F}}, \qquad V_A = S Q_A,\; V_F = F Q_F. \tag{3.3}$$

**Worked example (verified):** 2M gallons of jet fuel hedged with heating oil. $S = 1.10$, $F = 1.30$.
$V_A = 2{,}000{,}000 \times 1.10 = 2{,}200{,}000$ and $V_F = 42{,}000 \times 1.30 = 54{,}600$.
With $\hat h = 0.8$: $N^* = 0.8 \times 2{,}200{,}000/54{,}600 = \mathbf{32.23}$, or **32 contracts**.
The optimal hedge changes from day to day as $S/F$ moves, but the changes are usually small and often ignored.

### 6.6 Tailing the Hedge
A refinement accounts for interest earned or paid on daily futures P&L over the remaining life of the hedge. With a 5% annual rate and one year remaining, **divide $N^*$ by 1.05**: $32.23/1.05 = 30.70$, or about **31 contracts**. In continuous time the factor is $e^{-r(T-t)}$ ($e^{-0.05} = 0.9512$), and the position is increased gradually toward the full $N^*$ as $T$ approaches (§12.2).

---

## 7. Section 3.5 — Stock Index Futures & Beta Hedging

### 7.1 Stock Indices
- An index tracks a **hypothetical portfolio**. Its percentage change equals the portfolio's percentage change. **Dividends are usually excluded** (price index). A *total return index* reinvests dividends.
- **Weights drift** with relative prices, even when the hypothetical holdings stay fixed.
  - **Price-weighted:** one share of each stock, so weights are proportional to prices (e.g., the DJIA, with adjustments for splits).
  - **Market-cap-weighted:** weights proportional to price × shares outstanding (S&P 500, Nasdaq-100). These adjust automatically for splits, stock dividends, and new issues.

| Index | Composition | CME contracts (multiplier) | Most active |
|---|---|---|---|
| Dow Jones Industrial Average | 30 U.S. blue chips, price-weighted | \$10 × index; Mini \$5 × index | Mini |
| S&P 500 | 500 stocks (400 industrials, 40 utilities, 20 transportation, 40 financials), cap-weighted, NYSE/Nasdaq | \$250 × index; Mini \$50 × index | Mini |
| Nasdaq-100 | 100 Nasdaq stocks, cap-weighted | \$100 × index; Mini \$20 × index | Mini |
| CSI 300 | 300 Chinese stocks, cap-weighted, trades on CFFEX | — | — |

**Settlement:** **Cash-settled**. Positions are marked to the opening or closing index level on the last trading day. S&P 500 contracts settle at the **opening** level on the **third Friday** of the delivery month.

### 7.2 Table 3.3 — Futures Quotes on Stock Indices (May 21, 2020)
*(Hull's caption says May 21, 2020, while the running text says 2021; the Nasdaq rows are printed "Mar./June 2019". These are print inconsistencies. Every row satisfies Prior settlement + Change = Last trade, checked below.)*

| Contract | Open | High | Low | Prior settlement | Last trade | Change | Volume |
|---|---|---|---|---|---|---|---|
| **Mini DJIA, \$5 × index** — June 2020 | 24,545 | 24,660 | 24,300 | 24,519 | 24,421 | −98 | 210,202 |
| Sept 2020 | 24,426 | 24,542 | 24,212 | 24,411 | 24,311 | −100 | 140 |
| **Mini S&P 500, \$50 × index** — June 2020 | 2,972.25 | 2,973.50 | 2,933.00 | 2,968.50 | 2,944.00 | −24.50 | 1,542,213 |
| Sept 2020 | 2,963.00 | 2,964.75 | 2,924.75 | 2,959.75 | 2,935.50 | −24.25 | 3,048 |
| Dec 2020 | 2,939.50 | 2,955.50 | 2,928.25 | 2,954.50 | 2,930.00 | −24.50 | 183 |
| **Mini Nasdaq-100, \$20 × index** — front | 9,494.75 | 9,510.75 | 9,355.00 | 9,485.50 | 9,372.00 | −113.50 | 420,841 |
| next | 9,470.75 | 9,495.00 | 9,349.50 | 9,469.75 | 9,360.75 | −109.00 | 279 |

**Observations:** (1) Volume is concentrated in the front month. (2) Deferred S&P futures are *below* nearby ones, meaning the dividend yield exceeded the very low interest rates of May 2020, since $F = S e^{(r-q)T}$ (Chapter 5).

### 7.3 Hedging an Equity Portfolio
If the portfolio **mirrors the index** ($\hat h = 1$):

$$N^* = \frac{V_A}{V_F} \tag{3.4}$$

*Example:* $V_A = \$5{,}050{,}000$, futures price 1,010, multiplier \$250, so $V_F = \$252{,}500$ and $N^* = $ **20 contracts short**.

For a general portfolio, use **CAPM beta** (the slope from regressing the portfolio's excess return on the index's excess return):

$$\boxed{N^* = \beta\,\frac{V_A}{V_F}} \tag{3.5}$$

This assumes the futures maturity is close to the hedge maturity. Comparing (3.5) with (3.3) gives $\hat h = \beta$.

### 7.4 The Full Worked Example — Table 3.4 (every cell recomputed)
Data: index = 1,000; futures (4-month) = 1,010; $V_A = \$5{,}050{,}000$; $r = 4\%$ p.a.; dividend yield $q = 1\%$ p.a.; $\beta = 1.5$; hedge horizon 3 months.

$$N^* = 1.5 \times \frac{5{,}050{,}000}{252{,}500} = 30 \text{ contracts short.}$$

**Case index → 900, futures → 902:**
- Futures gain $= 30 \times (1010 - 902) \times 250 = \$810{,}000$.
- Index return incl. dividends $= -10\% + 0.25\% = -9.75\%$.
- CAPM (3-month risk-free ≈ 1%): $1.0 + 1.5 \times (-9.75 - 1.0) = -15.125\%$.
- Expected portfolio value $= 5{,}050{,}000 \times (1 - 0.15125) = \$4{,}286{,}187$.
- Total position $= 4{,}286{,}187 + 810{,}000 = \mathbf{\$5{,}096{,}187}$.

**Table 3.4 — Performance of stock index hedge (Python-verified):**

| Index in 3 months | 900 | 950 | 1,000 | 1,050 | 1,100 |
|---|---|---|---|---|---|
| Futures price today | 1,010 | 1,010 | 1,010 | 1,010 | 1,010 |
| Futures price in 3 months | 902 | 952 | 1,003 | 1,053 | 1,103 |
| Gain on futures (\$) | 810,000 | 435,000 | 52,500 | −322,500 | −697,500 |
| Return on market | −9.750% | −4.750% | 0.250% | 5.250% | 10.250% |
| Expected return on portfolio | −15.125% | −7.625% | −0.125% | 7.375% | 14.875% |
| Expected portfolio value incl. dividends (\$) | 4,286,187 | 4,664,937 | 5,043,687 | 5,422,437 | 5,801,187 |
| **Total value of position (\$)** | **5,096,187** | **5,099,937** | **5,096,187** | **5,099,937** | **5,103,687** |

*(Python gives values ending in .5, e.g. 4,286,187.5; Hull truncates.)*

**Consistency of futures prices with cost of carry (Chapter 5 preview):**
$F_0 = 1000\,e^{(0.04-0.01)\times 4/12} = 1010.05 \approx 1{,}010$. With one month left, $F = I\,e^{0.03/12}$: $900 \to 902.25$, $950 \to 952.38$, $1000 \to 1002.50$, $1050 \to 1052.63$, $1100 \to 1102.75$. These match the 902/952/1,003/1,053/1,103 in the table up to rounding.

**Result:** The hedged position ends near \$5.10M, about **1% (the 3-month risk-free rate) above** \$5.05M, whatever the index does. A beta-neutral hedge turns the portfolio into a synthetic risk-free asset. (Footnote 5: in practice dividends are not perfectly predictable, rates move, and portfolio–index correlation is below 1, so the hedge works less well than the table suggests.)

### 7.5 Reasons for Hedging an Equity Portfolio
If the hedge only earns the risk-free rate, why not sell the portfolio and buy T-bills?
1. **Stock-picking confidence:** The hedger believes the stocks will outperform the market (after adjusting for beta) but is unsure about the market. The hedge removes market risk and leaves only **relative performance (alpha)**.
2. **Temporary protection:** A long-term holder wants short-term protection. Selling and repurchasing would cost much more in transaction costs (and possibly taxes).

### 7.6 Changing the Beta of a Portfolio
Same data ($\beta = 1.5$, $V_A/V_F = 20$):
- Full hedge to $\beta^* = 0$: short **30**.
- To $\beta^* = 0.75$: short $(1.5 - 0.75)\times 20 = $ **15**.
- To $\beta^* = 2.0$: **long** $(2.0 - 1.5)\times 20 = $ **10**.

$$\boxed{\beta > \beta^*:\ \text{short } (\beta - \beta^*)\frac{V_A}{V_F}; \qquad \beta < \beta^*:\ \text{long } (\beta^* - \beta)\frac{V_A}{V_F}}$$

### 7.7 Locking in the Benefits of Stock Picking (verified)
Short $\beta V_A/V_F$ index futures. You profit if the stock beats a well-diversified portfolio with the same beta.

- **April:** The investor holds 20,000 shares at \$100, $\beta = 1.1$, and uses August **Mini S&P 500** futures at 2,100 (\$50 × index).
- $V_A = \$2{,}000{,}000$, $V_F = 2{,}100 \times 50 = \$105{,}000$, so $N^* = 1.1 \times 2{,}000{,}000/105{,}000 = 20.95$. **Short 21**, closed out in July.
- Outcome: stock → \$90, futures → 1,850.
  - Stock loss $= 20{,}000 \times 10 = -\$200{,}000$.
  - Futures gain $= 21 \times 50 \times (2{,}100 - 1{,}850) = +\$262{,}500$.
  - **Net = +\$62,500.** The stock fell less than a $\beta = 1.1$ portfolio would have.

---

## 8. Section 3.6 — Stack and Roll

When the hedge horizon $T$ extends beyond every liquid delivery date, **roll** the hedge: close the expiring contract and open the same position in a later one.

```mermaid
flowchart LR
  A["t1: Short contract 1"] --> B["t2: Close 1, Short 2"]
  B --> C["t3: Close 2, Short 3"]
  C --> D["... tn: Close n-1, Short n"]
  D --> E["T: Close contract n"]
```

### 8.1 Table 3.5 — Rolling an Oil Hedge (verified)
In April 2021, a company expects to sell **100,000 bbl in June 2022**. Hedge ratio 1.0 (no daily-settlement adjustment). Spot \$49. Only the first six delivery months are liquid, so it shorts **100 October 2021** contracts, rolls to **March 2022** in September 2021, and to **July 2022** in February 2022.

| Date | Apr 2021 | Sept 2021 | Feb 2022 | June 2022 |
|---|---|---|---|---|
| Oct 2021 futures | 48.20 | 47.40 | | |
| Mar 2022 futures | | 47.00 | 46.50 | |
| July 2022 futures | | | 46.30 | 45.90 |
| Spot | 49.00 | | | 46.00 |

Gain per barrel:

$$(48.20 - 47.40) + (47.00 - 46.50) + (46.30 - 45.90) = 0.80 + 0.50 + 0.40 = \mathbf{\$1.70}.$$

Effective price $= 46.00 + 1.70 = \$47.70$/bbl. The spot fell \$3.00 but the hedge recovered only \$1.70. This is expected: futures were **below** spot (backwardation), so the most the company can lock in is roughly the price a June 2022 contract would have traded at, not the \$49 spot. The **roll-date spreads** (Oct − Mar = 47.40 − 47.00 = 0.40; Mar − Jul = 46.50 − 46.30 = 0.20) are sources of basis risk.

### 8.2 Practice: Stacking
A firm with an exposure **every month** typically uses the most liquid 1-month contract. It **stacks** enough contracts to cover its exposure to the end of the horizon. A month later it closes them all and **rolls** into new 1-month contracts to cover the new exposure, and so on.

**Moral (Metallgesellschaft):** always consider **liquidity (cash-flow timing) problems** when planning a hedge.

---

## 9. Business Snapshot 3.2 — Metallgesellschaft: Hedging Gone Awry

- **Early 1990s:** MG's U.S. subsidiary sold huge volumes of **5- to 10-year fixed-price** heating oil and gasoline supply contracts, priced **6–8¢ above** market.
- **Hedge:** **Long short-dated futures**, rolled forward (a stack and roll).
- **What happened:** Oil prices **fell**. The long futures generated **margin calls** (immediate cash outflows), while the offsetting gains on the long-term fixed-price contracts would arrive only gradually over many years.
- Senior management and bankers, alarmed by the cash drain, **closed out all hedges** and agreed with customers to **cancel the fixed-price contracts**. **Loss: \$1.33 billion.**
- **Lesson:** a hedge can be economically sound but still fail if it creates a **cash-flow timing mismatch** (funding liquidity risk). See §12.4 for the full mathematics.

---

## 10. Summary & Further Reading

### 10.1 Chapter Summary
- **Short hedge** if you gain when the price rises; **long hedge** if you lose when the price rises.
- Firms often don't hedge: diversified shareholders can offset the risk themselves; competitors' behavior matters; and treasurers fear blame for futures losses.
- **Basis = Spot − Futures.** **Basis risk** is uncertainty about the basis at hedge close.
- **Optimal hedge ratio** = slope from regressing $\Delta S$ on $\Delta F$, which need not be 1.0.
- **Stock index futures** hedge systematic risk with $N^* = \beta V_A/V_F$, and can **change beta** without trading the stocks.
- **Stack and roll** builds a long-dated hedge from a series of short-dated contracts.

### 10.2 Further Reading — Selected Highlights
- **Corporate hedging & value:** Allayannis & Weston (2001, *RFS*); Jin & Jorion (2006, *JF*); Campello et al. (2011, *JF*); Graham & Smith (1999, tax incentives); Stulz (1984, optimal hedging policies).
- **Metallgesellschaft:** Culp & Miller (1995, "synthetic storage"); Edwards & Canter (1995, "unhedgeable risks, poor strategy, or bad luck?"); Mello & Parsons (2000, "Hedging and Liquidity").
- **Long-term exposures with short-term futures:** Neuberger (1999, *RFS*).
- **Gold mining hedging:** Tufano (1996, *JF*).
- **Reconciling hedge-ratio approaches:** Rendleman (1993).
- **Others:** Adam, Dasgupta & Titman (2007); Adam & Fernando (2006); Brown (2001); Campbell, Serfaty-de Medeiros & Viceira (2010); Cotter & Hanly (2009/2010); Haushalter (2000); Petersen & Thiagarajan (2000).

---

## 11. Appendix — The Capital Asset Pricing Model

### 11.1 Systematic vs. Nonsystematic Risk
- **Systematic risk:** related to the market as a whole; cannot be diversified away.
- **Nonsystematic risk:** specific to the asset; can be diversified away.
- CAPM says expected return depends **only on systematic risk**:

$$\boxed{E[R] = R_F + \beta\,(R_M - R_F)} \tag{3A.1}$$

($R_M$ is replaced by $E[R_M]$ if the market return is not known.) $R_M$ is usually proxied by a broad index such as the S&P 500. $\beta$ is estimated as the slope from regressing the asset's excess return on the market's excess return.

- $\beta = 0$: expected return = $R_F$. $\beta = 0.5$: half the market's excess return. $\beta = 1$: expected return = market return.
- **Example (verified):** $R_F = 5\%$, $R_M = 13\%$, $\beta = 0.75$: $0.05 + 0.75\times(0.13 - 0.05) = 0.11 = \mathbf{11\%}$.

### 11.2 Assumptions
1. Investors care only about the mean and standard deviation of returns.
2. Assets are correlated only through the market (a **single factor**).
3. There is a single period, the same for all investors.
4. Investors borrow and lend at the same risk-free rate.
5. Taxes don't affect decisions.
6. Expectations are homogeneous (same means, std. devs., and correlations).

These hold only approximately, but CAPM is a widely used benchmark. For **individual stocks** it predicts poorly. For **well-diversified portfolios** it works much better, so

$$\text{Return on diversified portfolio} = R_F + \beta(R_M - R_F)$$

is the basis for index hedging. Portfolio beta is the **value-weighted average** of the component betas: $\beta_P = \sum_i w_i\beta_i$.

### 11.3 Quick Derivation of Beta as a Regression Slope
Write $R_i - R_F = \alpha_i + \beta_i (R_M - R_F) + \epsilon_i$ with $\operatorname{Cov}(\epsilon_i, R_M) = 0$. Then

$$\beta_i = \frac{\operatorname{Cov}(R_i, R_M)}{\operatorname{Var}(R_M)} = \rho_{iM}\frac{\sigma_i}{\sigma_M},$$

which has exactly the form of $h^* = \rho\sigma_S/\sigma_F$ in percentage terms. So **beta is the minimum-variance hedge ratio for returns**. Variance splits as $\sigma_i^2 = \beta_i^2\sigma_M^2 + \sigma_{\epsilon_i}^2$ (systematic + idiosyncratic). Index futures can remove only the first term.

---

## 12. Advanced Quantitative Extensions

### 12.1 Minimum-Variance Hedge Ratio — Full Derivation

**Setup.** Per unit of exposure, the hedged P&L is $X(h) = \Delta S - h\,\Delta F$.

$$V(h) \equiv \operatorname{Var}(X) = \sigma_S^2 - 2h\,\operatorname{Cov}(\Delta S,\Delta F) + h^2\sigma_F^2 = \sigma_S^2 - 2h\rho\sigma_S\sigma_F + h^2\sigma_F^2 .$$

**First-order condition:**
$$\frac{dV}{dh} = -2\rho\sigma_S\sigma_F + 2h\sigma_F^2 = 0 \;\Longrightarrow\; h^* = \frac{\rho\sigma_S\sigma_F}{\sigma_F^2} = \rho\frac{\sigma_S}{\sigma_F} = \frac{\operatorname{Cov}(\Delta S,\Delta F)}{\operatorname{Var}(\Delta F)} .$$

**Second-order condition:** $d^2V/dh^2 = 2\sigma_F^2 > 0$, so $V$ is strictly convex (the parabola of Figure 3.3) and $h^*$ is the unique global minimum.

**Minimum variance and effectiveness.** Substituting back:

$$V(h^*) = \sigma_S^2 - \frac{(\rho\sigma_S\sigma_F)^2}{\sigma_F^2} = \sigma_S^2(1 - \rho^2), \qquad \text{Effectiveness} = \frac{\sigma_S^2 - V(h^*)}{\sigma_S^2} = \rho^2 = R^2 .$$

Residual std. dev. $= \sigma_S\sqrt{1-\rho^2}$. A correlation of 0.9 removes 81% of variance but only $1 - \sqrt{0.19} \approx 56\%$ of standard deviation. **Correlation must be very high for a hedge to cut risk sharply.**

**Cost of a wrong hedge ratio.** $V(h) - V(h^*) = \sigma_F^2 (h - h^*)^2$, so the loss is quadratic and symmetric. For Table 3.2, using $h = 1$ instead of $h^* = 0.778$ adds $0.03134^2\times 0.2223^2 \approx 4.86\times10^{-5}$ to the variance, which matches the Python difference $1.438\times10^{-4} - 9.52\times10^{-5}$.

**OLS interpretation.** In $\Delta S = a + b\,\Delta F + \varepsilon$, the OLS estimator $\hat b = \widehat{\operatorname{Cov}}/\widehat{\operatorname{Var}}$ is the sample version of $h^*$. The intercept $a$ (a drift in $\Delta S$ not explained by $\Delta F$) does not affect variance and so does not affect the hedge. Practical points:
- The standard error of $\hat b$ is $\approx \sigma_\varepsilon/(\sigma_F\sqrt{n})$. For Table 3.2 ($n = 15$) this is about $0.0101/(0.0313\sqrt{15}) \approx 0.083$, so $h^* \in [0.61, 0.95]$ at roughly 95%. Hedge ratios are estimated **imprecisely**.
- **Overlapping observations** (e.g., using daily data to build 3-month changes) create autocorrelated residuals. Use HAC (Newey–West) standard errors, or estimate on daily data and scale (valid only under i.i.d. increments).
- Volatility clustering makes $h^*$ time-varying. Conditional hedge ratios $h_t^* = \operatorname{Cov}_t/\operatorname{Var}_t$ come from EWMA/GARCH (Ch. 23) or bivariate BEKK/DCC models.
- If $\Delta S$ and $\Delta F$ are cointegrated (i.e., $S - F$ is stationary), a regression in changes ignores the error-correction term. Error-correction models (ECMs) give somewhat different and often better long-horizon hedge ratios.

### 12.2 Price Changes vs. Percentage Returns, Tailing, and Why $S_0/F_0$ Appears

**(a) Two regressions, one hedge.** Let $r_S = \Delta S/S_0$ and $r_F = \Delta F/F_0$. Since $\Delta S = S_0 r_S$ and $\Delta F = F_0 r_F$,

$$h^*_{\text{price}} = \frac{\operatorname{Cov}(\Delta S,\Delta F)}{\operatorname{Var}(\Delta F)} = \frac{S_0F_0\operatorname{Cov}(r_S,r_F)}{F_0^2\operatorname{Var}(r_F)} = \frac{S_0}{F_0}\,\hat h, \qquad \hat h = \frac{\operatorname{Cov}(r_S,r_F)}{\operatorname{Var}(r_F)} = \hat\rho\frac{\hat\sigma_S}{\hat\sigma_F}.$$

Therefore

$$N^* = h^*_{\text{price}}\frac{Q_A}{Q_F} = \hat h\,\frac{S_0 Q_A}{F_0 Q_F} = \hat h\frac{V_A}{V_F}.$$

Equations (3.2) and (3.3) are **the same hedge in different units** provided both are estimated over the same interval with the same $S_0, F_0$. They differ in practice for three reasons:
1. **Non-stationarity of levels.** Over long samples, price-change volatility scales with the price level ($\sigma_{\Delta S} \approx S\hat\sigma_S$). A price-change regression on historical data averages across different price levels. Percentage changes are closer to stationary, so $\hat h$ is the better-estimated quantity, and the $S_0/F_0$ ratio *today* is applied afterwards.
2. **$S_0 \neq F_0$.** When the futures trades at a premium or discount (carry, convenience yield, or a different asset), a \$1 move in $S$ goes with an $F_0/S_0$-dollar move in $F$ for equal percentage moves. In the jet-fuel example $F_0/S_0 = 1.30/1.10 = 1.18$, so a price-change ratio of $h^* = 0.8\times 1.10/1.30 = 0.677$ per gallon corresponds to $\hat h = 0.8$. Both give 32.23 contracts.
3. **Practice Question 3.22(d)** illustrates the subtlety; see the solution in §13.

**(b) Tailing from daily marking to market.** Divide $[0, T]$ into days $t_k$. On day $k$, holding $N_k$ contracts produces cash $N_k Q_F\,\Delta F_k$, which is reinvested (or funded) at $r$ until $T$. Its value at $T$ is $N_k Q_F\,\Delta F_k\, e^{r(T - t_{k+1})}$. The exposure, by contrast, settles at $T$ as $Q_A\Delta S$. To match the hedge's terminal value to the exposure, day by day:

$$N_k\, Q_F\, \Delta F_k\, e^{r(T-t_{k+1})} = h^* Q_A\,\Delta S_k\ \text{(in variance-minimizing sense)} \;\Longrightarrow\; N_k = N^*\,e^{-r(T - t_{k+1})}.$$

Discretely compounded over one year at 5%, this is $N^*/1.05$, Hull's rule. As $T$ approaches, $N_k$ rises toward $N^*$. The "tail" is the amount $N^*(1 - e^{-r(T-t)})$ by which the position is reduced.

**(c) Continuous-time / stochastic-discount-factor view.** A futures contract has zero value and pays $dF_t$ continuously. With money-market account $B_t = e^{\int_0^t r_s ds}$, the time-$T$ value of the futures P&L is $\int_0^T N_t Q_F (B_T/B_t)\, dF_t$. Matching this to $Q_A\,dS_t$-type risk requires $N_t \propto B_t/B_T = P(t,T)$, the zero-coupon bond price (deterministic rates). Under stochastic rates correlated with $F$, the futures/forward difference appears (Ch. 5 convexity), and the tail becomes $P(t,T)$ adjusted by $\operatorname{Cov}(dF, dP)$.

**(d) Why $V_A/V_F$ includes $S_0/F_0$: cost-of-carry derivation.** Suppose the hedged asset is the futures underlying, with carry $F_t = S_t e^{(r-q)(T_f - t)}$. Then $\partial F_t/\partial S_t = e^{(r-q)(T_f-t)} = F_t/S_t$. A **current-value** exposure $Q_A\,dS_t$ (e.g., an equity portfolio hedged over a short window) is neutralized by $N_t$ with $N_t Q_F\, dF_t = Q_A\, dS_t$:

$$N_t = \frac{Q_A}{Q_F}\cdot\frac{S_t}{F_t} = \frac{V_A}{V_F}.$$

So the $S/F$ factor is the **delta of futures with respect to spot**, inverted. If instead the exposure is to the **terminal** price $S_T$ with $T_f = T$, the exposure's delta is $\partial E_t^{T}[S_T]/\partial S_t = F_t/S_t$, which cancels the futures delta, and only the tailing factor $e^{-r(T-t)}$ remains: $N_t = (Q_A/Q_F)e^{-r(T-t)}$. **What you hedge (current value vs. terminal value) determines whether $S/F$ or the discount factor appears.**

### 12.3 Multi-Contract / Multi-Factor Hedging

**(a) Matrix derivation.** With $m$ futures, $\Delta\mathbf F \in \mathbb R^m$, covariance $\Sigma_{FF}$, and cross-covariance $\Sigma_{FS} = \operatorname{Cov}(\Delta\mathbf F, \Delta S)$:

$$V(\mathbf h) = \sigma_S^2 - 2\mathbf h^\top\Sigma_{FS} + \mathbf h^\top\Sigma_{FF}\mathbf h, \qquad \nabla_{\mathbf h}V = -2\Sigma_{FS} + 2\Sigma_{FF}\mathbf h = 0 \Rightarrow \boxed{\mathbf h^* = \Sigma_{FF}^{-1}\Sigma_{FS}} .$$

The Hessian $2\Sigma_{FF}$ is positive definite when no futures is a linear combination of the others, so $\mathbf h^*$ is the unique minimum. This is the multivariate OLS coefficient vector.

**(b) Generalized $R^2$.** $V(\mathbf h^*) = \sigma_S^2 - \Sigma_{SF}\Sigma_{FF}^{-1}\Sigma_{FS}$, so

$$R^2 = \frac{\Sigma_{SF}\Sigma_{FF}^{-1}\Sigma_{FS}}{\sigma_S^2},$$

the squared multiple correlation. It can only rise as contracts are added (in-sample).

**(c) Numerical illustration (Python-verified).** Jet fuel ($\sigma_S = 0.026$) hedged with heating oil ($\sigma_1 = 0.030$) and crude ($\sigma_2 = 0.035$):

| Case | $\rho_{12}$ | $\rho_{S1}$ | $\rho_{S2}$ | $\mathbf h^*$ (HO, crude) | $R^2$ | cond($\Sigma_{FF}$) |
|---|---|---|---|---|---|---|
| Single HO hedge | — | 0.93 | — | 0.806 | 0.8649 | — |
| Two-contract | 0.85 | 0.93 | 0.80 | (0.781, 0.025) | 0.8652 | 12.7 |
| Highly collinear | 0.98 | 0.93 | 0.92 | (0.622, 0.161) | 0.8668 | 101.4 |
| Collinear, $\rho_{S2}$ = 0.91 | 0.98 | 0.93 | 0.91 | (0.836, −0.026) | 0.8649 | 101.4 |
| Ridge $\lambda=5\times10^{-5}$ | 0.98 | 0.93 | 0.92 | (0.416, 0.321) | 0.8642 | — |

**Multicollinearity pitfall:** With $\rho_{12} = 0.98$, a 0.01 change in one estimated correlation swings the crude weight from +0.161 to −0.026, while $R^2$ barely changes. The variance surface is a **flat valley** along the near-singular eigenvector of $\Sigma_{FF}$, so tiny estimation errors produce large offsetting positions. These positions are spurious and cost money to trade. Also, a correlation matrix entered by hand must be **positive semidefinite**. Inconsistent inputs (e.g., $\rho_{12}=0.99$ with $\rho_{S1} = 0.93$, $\rho_{S2} = 0.80$) produce a fake "$R^2 > 1$".

**Regularization:** Ridge $\mathbf h_\lambda = (\Sigma_{FF} + \lambda I)^{-1}\Sigma_{FS}$ shrinks toward balanced weights at a negligible cost in $R^2$ (0.8668 → 0.8642). Other options: Bayesian shrinkage of $\Sigma$ (Ledoit–Wolf), and constraints such as $\mathbf h \ge 0$ or limits on gross notional.

**(d) PCA / factor hedging.** Decompose $\Sigma_{FF} = \sum_k \lambda_k \mathbf e_k\mathbf e_k^\top$. For a commodity forward curve or a yield curve, the first three PCs (**level, slope, curvature**) typically explain more than 95–99% of variance. Factor-hedging steps:
1. Regress the exposure on the factors: $\Delta S = \sum_k \gamma_k f_k + \varepsilon$, where $f_k = \mathbf e_k^\top\Delta\mathbf F$.
2. Choose futures weights $\mathbf h$ so that the hedge's factor loadings $\mathbf e_k^\top\mathbf h$ match $\gamma_k$ for the retained $k$ and are zero for the discarded noisy components.

This is equivalent to **principal-components regression**. It discards the small-eigenvalue directions that cause multicollinearity. In fixed income this is how **key-rate / PCA duration hedges** are built (Chapters 4, 6, 9). In commodities, a long-dated exposure is hedged with front-month contracts for **level** and calendar spreads for **slope**. That is exactly what a 1-for-1 stack does *not* do (§12.4).

### 12.4 The Mathematics of Metallgesellschaft's Stack and Roll

**Setup.** MG is short fixed-price deliveries of $q_i$ barrels at dates $T_i$ ($i = 1..n$, monthly for 10 years) at price $K$. It holds $N_t$ barrels of **front-month** futures, $F_t^{(1)}$. Value of the delivery book (unfunded, forward-valued):

$$\Pi^{\text{book}}_t = \sum_i q_i\,P(t,T_i)\,\big(K - F(t,T_i)\big).$$

**(a) The 1-for-1 stack.** MG held roughly $N = \sum_i q_i$ in near-month futures (plus OTC swaps). The hedge P&L over $dt$ is $N\, dF^{(1)}_t$, paid **in cash daily**. The book's change, $-\sum_i q_i P(t,T_i)\,dF(t,T_i)$, is an **unrealized** change in value.

**(b) Funding mismatch: illustrative numbers (Python-verified).** Take 1M bbl/month for 120 months ($\sum q_i$ = 120M bbl), $r = 5\%$, and a parallel \$5 drop across the curve:
- Variation margin outflow on a 1-for-1 stack $= 120\text{M} \times \$5 = $ **\$600M cash, immediately**.
- PV gain on the fixed-price book $= 5\sum_i q_i e^{-r\tau_i} = $ **\$471M**, received **over 10 years**.

Even with a parallel shift, the stack **over-hedges** in PV terms by $1 - 94.2/120 \approx 21\%$, because it is **not tailed**. The tailed stack is $\sum_i q_i P(0,T_i) = 94.2$M bbl.

**(c) Term-structure (curve) risk: mean reversion.** If spot follows a mean-reverting log process (Schwartz one-factor, speed $\kappa$), long-dated futures respond only partially to spot shocks: $\partial\ln F(t,T)/\partial\ln S_t = e^{-\kappa(T-t)}$. The variance-minimizing front-month equivalent of the book is then

$$N^{\text{MV}} \approx \sum_i q_i\, P(t,T_i)\, e^{-\kappa(T_i - t)} .$$

| $\kappa$ (per year) | Front-month equivalent of 120M bbl book |
|---|---|
| 0 (random walk) | 94.2M bbl |
| 0.3 | 32.8M bbl |
| 0.5 | 21.2M bbl |
| 1.0 | 10.9M bbl |

With $\kappa = 1$, a \$5 *front-month* drop changes the book's PV by only about \$55M while the 1-for-1 stack pays out \$600M. The stack becomes a large **speculative long position on the spread** between front and back. This is the Edwards–Canter / Mello–Parsons critique, set against Culp–Miller's "synthetic storage" defense, which assumes a random walk.

**(d) Roll yield: backwardation vs. contango.** Each roll closes $F^{(1)}$ and opens $F^{(2)}$. Ignoring price moves, the roll P&L per barrel is $F^{(1)}_{\text{roll}} - F^{(2)}_{\text{roll}}$ for a long stack.
- **Backwardation** ($F^{(2)} < F^{(1)}$): the long rolls *up the curve* and earns positive roll yield. MG's strategy historically benefited from the normally backwardated oil market, which is also why the supply contracts looked profitable.
- **Contango** ($F^{(2)} > F^{(1)}$, as in late 1993): every roll costs money. Illustration: a \$0.50/bbl monthly contango on a 120M bbl stack costs **\$60M per month**, while \$0.30 of backwardation earns \$36M per month.

**(e) Stochastic convenience yield and the basis between maturities.** With $F(t,T) = S_t e^{(r - y_t)(T-t)}$:

$$\ln F(t,T_n) - \ln F(t,T_1) = (r - y_t)(T_n - T_1) \;\Longrightarrow\; d\big[\ln F(t,T_n) - \ln F(t,T_1)\big] = -(T_n - T_1)\,dy_t$$

(holding $r$ fixed). A shock to the convenience yield moves the **calendar spread** in proportion to the maturity gap. In Gibson–Schwartz (1990), $dS/S = (\mu - y)dt + \sigma_1 dZ_1$ and $dy = \kappa(\alpha - y)dt + \sigma_2 dZ_2$. The long-end futures sensitivity to $y$ is $-(1 - e^{-\kappa\tau})/\kappa$, which is bounded. A front-month hedge carries unhedged exposure to $dZ_2$. MG was effectively **long the front-back spread**. When inventories rose in 1993, the market moved into contango ($y$ fell), and MG lost on both spread and roll.

**(f) Lessons in formal terms.**
1. Minimize variance of **PV** (tail the hedge) and match **curve factors** (level + slope), not just total barrels.
2. Make sure **funding liquidity** covers the worst-case margin path: $\text{Required liquidity} \approx N\cdot\text{VaR}_{99\%}(\Delta F^{(1)}_{\text{horizon}})$, financed by committed credit lines.
3. Credit risk on customers: the fixed-price contracts gained value exactly when customers had the most incentive to default or renegotiate. MG's ultimate decision to **cancel the contracts** threw away the offsetting gains and locked in the hedge losses (\$1.33B).

### 12.5 Basis Dynamics Under Cost of Carry and Stochastic Convenience Yield

**Carry model.** For a commodity with storage cost $u$ and convenience yield $y$ (Chapter 5), $F_t = S_t e^{(r + u - y)(T - t)}$. Let $c = r + u - y$ be the net carry. Then

$$b_t = S_t - F_t = S_t\big(1 - e^{c(T-t)}\big) \approx -S_t\,c\,(T-t).$$

- **Contango** ($c > 0$): negative basis that strengthens (rises toward 0) as $T$ approaches.
- **Backwardation** ($c < 0$, high convenience yield): positive basis that weakens toward 0.
- **Convergence:** $b_T = 0$ because $T - t \to 0$. In practice **delivery options** (quality, location, and timing choices held by the short) mean $F_T \le$ the price of the cheapest deliverable. So $b_T$ converges to a small non-negative quantity tied to the cheapest-to-deliver grade. For a cross-hedged asset, $b_T = S_T - S_T^*$ (the grade/location spread) **never** converges.

**Basis risk decomposition.** Differentiating:
$$db_t \approx -S_t(T-t)\,dc_t \;+\; (1 - e^{c(T-t)})\,dS_t \;+\; S_t c\,dt,$$
which separates **carry/convenience-yield shocks** (first term), **level-dependent basis** (second, small when $T-t$ is small), and **deterministic convergence** (third). Basis risk is concentrated in $dy_t$ (inventory shocks) and grows with the time-to-delivery mismatch $T - t_2$. This is the mathematical reason for Hull's rule "choose the delivery month as close as possible to, but later than, hedge expiry".

### 12.6 CAPM Beta-Modification Mechanics, Dividends, Portable Alpha & Equitization

**(a) Proof of $N^* = (\beta - \beta^*)V_A/V_F$.** Over a short horizon, the portfolio return is $R_P = R_F + \alpha + \beta(R_M - R_F) + \epsilon$, where $R_M$ includes dividends. Under carry, the index futures P&L per contract is $V_F\,(R_M - R_F)$, approximately: the futures earns the index's **excess total return**, because $F = I e^{(r-q)\tau}$ embeds $+r$ and $-q$. Shorting $N$ contracts:

$$\Pi = V_A R_P - N V_F (R_M - R_F) = V_A\big[R_F + \alpha + \epsilon\big] + (\beta V_A - N V_F)(R_M - R_F).$$

The new beta is $\beta^* = \beta - N V_F/V_A$, so $N = (\beta - \beta^*)V_A/V_F$. ∎ With $N = \beta V_A/V_F$: $\Pi = V_A(R_F + \alpha + \epsilon)$, i.e., **cash plus alpha**. This explains why Table 3.4 earns about 1% per quarter.

**(b) The dividend-yield adjustment, checked with Table 3.4 numbers.** The index's 3-month dividend is 0.25%. The futures price move (1,010 → 902, i.e., −10.69%) is *more negative* than the index's −10%, because the futures loses its carry premium $(r - q)\tau$ while the index investor collects dividends. Under carry, $F_{\text{end}}/F_0 = (I_T/I_0)\,e^{-(r-q)\Delta t} = 0.9\,e^{-0.03\times 0.25} = 0.8933$, a −10.67% change (vs. −10.69% from the rounded 902). This is approximately (index return incl. dividends) − $r\Delta t$ $= -9.75\% - 1\% = -10.75\%$, with the small gap due to compounding and rounding. The futures therefore tracks **excess total return**, which is the right instrument for beta in the CAPM excess-return regression.

**(c) Portable alpha.**
1. Hold an alpha source (e.g., a market-neutral or active fund) with beta $\beta_\alpha$ to the target index.
2. Short $\beta_\alpha V_A/V_F$ futures on that index to remove its beta.
3. Go long $V_A/V_F$ futures on the **target** benchmark (e.g., S&P 500) to set $\beta^* = 1$.

The return is $R_F + \alpha + (R_{\text{bench}} - R_F) = R_{\text{bench}} + \alpha$. The alpha has been "ported" onto any beta exposure. Risks: futures margin (MG-style liquidity), basis and roll costs (futures may trade rich or cheap relative to fair value), and correlation breakdown between the alpha source and the hedging index.

**(d) Equitizing cash.** A fund holding cash $C$ (inflows, transition periods) buys $\beta^* C/V_F$ index futures. Return $\approx R_F + \beta^*(R_M - R_F)$, i.e., synthetic equity, which avoids cash drag. In Hull's beta language: starting from $\beta = 0$ (cash) to $\beta^* = 1$, a long position of $(\beta^* - \beta)V_A/V_F$ contracts is needed.

**(e) Limitations.** Beta is estimated with error and drifts. The regression residual $\epsilon$ (idiosyncratic risk) cannot be hedged with an index. A single stock (like the stock-picking example) carries large $\sigma_\epsilon$, so "locking in alpha" locks in **expected** outperformance plus a lot of idiosyncratic noise.

---

## 13. Complete Worked Solutions to All Practice Questions (3.1–3.25)

*(All numerical answers verified with Python.)*

### Question 3.1
**Problem:** Explain what is meant by a perfect hedge. Does a perfect hedge always lead to a better outcome than an imperfect hedge? Explain.

**Solution:** A **perfect hedge** completely eliminates the hedger's risk: the combined position has a known, certain value. It does **not** always give a better outcome. It gives a more **certain** outcome. An imperfect hedge leaves some exposure, and ex post that exposure may happen to move favorably. Example: a company that hedges its exposure to a commodity price may find, after the fact, that the unhedged price moves would have been profitable. The imperfect hedge would then have done better. Perfect hedging optimizes the *distribution* of outcomes (zero variance), not every individual outcome.

---

### Question 3.2
**Problem:** Under what circumstances does a minimum-variance hedge portfolio lead to no hedging at all?

**Solution:** $h^* = \rho\sigma_S/\sigma_F = 0$ exactly when **$\rho = 0$**: changes in the futures price are uncorrelated with changes in the spot price. Then any futures position *adds* variance ($V(h) = \sigma_S^2 + h^2\sigma_F^2$), so the minimum-variance position is no hedge.

---

### Question 3.3
**Problem:** $\sigma_{\Delta S} = \$0.65$, $\sigma_{\Delta F} = \$0.81$ (quarterly), $\rho = 0.8$. Optimal hedge ratio for a 3-month contract? Meaning?

**Solution:**
$$h^* = 0.8 \times \frac{0.65}{0.81} = \mathbf{0.642}.$$
**Meaning:** the futures position should be **64.2%** of the size of the 3-month exposure. Hedge effectiveness $= \rho^2 = 0.64$, so the hedge removes 64% of the variance.

---

### Question 3.4
**Problem:** \$20M portfolio, $\beta = 1.2$; index futures 1,080, \$250 × index. Minimum-risk hedge? What if the target beta is 0.6?

**Solution:** $V_F = 1{,}080 \times 250 = \$270{,}000$.
- **Minimum-risk hedge:** $N^* = 1.2 \times 20{,}000{,}000/270{,}000 = 88.89$, so **short 89 contracts**.
- **Reduce beta to 0.6:** $(1.2 - 0.6)\times 20{,}000{,}000/270{,}000 = 44.44$, so **short 44 contracts**.

---

### Question 3.5
**Problem:** Corn delivery months: Mar, May, Jul, Sep, Dec. Which contract for a hedge expiring in (a) June, (b) July, (c) January?

**Solution:** Use the first delivery month **after** the hedge expiration (avoiding the expiry month itself):
- **(a) June → July** contract.
- **(b) July → September** contract (avoid holding the July contract through its delivery month).
- **(c) January → March** contract.

---

### Question 3.6
**Problem:** Does a perfect hedge always lock in the current spot price for a future transaction?

**Solution:** **No.** A perfect futures hedge locks in the **futures price** $F_1$ (more precisely $F_1 + b_2$ with $b_2$ known; for an exactly matched hedge closed at delivery, $b_2 = 0$). The futures price generally differs from the current spot because of interest, storage, dividends, and convenience yield. In the oil example the hedge locked in \$49 when spot was \$50. In the copper example it locked in 320¢ when spot was 340¢.

---

### Question 3.7
**Problem:** Why does a short hedger's position improve when the basis strengthens unexpectedly, and worsen when it weakens unexpectedly?

**Solution:** The short hedger's effective selling price is $F_1 + b_2$. $F_1$ is fixed at inception, so an **unexpected increase in $b_2$** (strengthening: spot rises relative to futures) raises the effective price received. An unexpected decrease (weakening) lowers it. Intuitively, the hedger is **long spot and short futures**, so it gains when $S - F$ rises.

---

### Question 3.8
**Problem:** As treasurer of a Japanese company exporting electronics to the U.S., discuss how you would design an FX hedging strategy and sell it to fellow executives.

**Solution (structured answer):**
1. **Map the exposure.** USD receivables convert into JPY. A weaker USD (stronger JPY) cuts yen revenue, so the firm is naturally **long USD**. Estimate the amount and timing of future USD receipts, including firm orders and forecast sales.
2. **Choose instruments and size.** Short USD / long JPY futures or forwards (equivalently, long JPY futures) matched to expected receipt dates. Hedge firm commitments fully, and a declining fraction of forecast sales further out (e.g., 100% / 75% / 50% / 25%). Consider options for uncertain volumes. Use stack and roll for longer horizons and watch liquidity.
3. **Look at the whole picture** (§3.2). How do competitors (Japanese, Korean, U.S.) price? If USD prices adjust when the yen moves, the true exposure is smaller. If yen costs are fixed and USD prices are sticky, exposure is large. Consider natural hedges: USD-denominated costs, U.S. production, USD borrowing.
4. **Sell it internally.** Emphasize that the purpose is **risk reduction, not profit**. Show scenario tables where business P&L + hedge P&L ≈ constant. Get **board approval** of a written hedging policy *before* trading. Report hedge results together with the hedged exposure, never separately. Agree in advance that ex post hedge losses offset by business gains are not failures (the president–treasurer dialogue).
5. **Governance:** set limits and documentation, account for liquidity needs (margin), and review the policy regularly.

---

### Question 3.9
**Problem:** In Example 3.2, suppose the company uses a hedge ratio of 0.8. How does this affect implementation and the result?

**Solution:** It goes long $0.8 \times 20 = $ **16 December contracts** (16,000 bbl) instead of 20.
- Futures gain $= 16{,}000 \times (49.10 - 48.00) = \$17{,}600$.
- Cost of oil $= 20{,}000 \times 50.00 = \$1{,}000{,}000$.
- Net cost $= \$982{,}400$, i.e., **\$49.12/bbl**.

Check: $0.8\times(F_1 + b_2) + 0.2\times S_2 = 0.8\times 48.90 + 0.2\times 50.00 = 49.12$. The unhedged 20% is exposed to the spot price, and because spot rose, the result is worse than the full-hedge \$48.90.

---

### Question 3.10
**Problem:** "If the minimum-variance hedge ratio is calculated as 1.0, the hedge must be perfect." True?

**Solution:** **False.** $h^* = \rho\sigma_S/\sigma_F = 1$ only requires $\rho\sigma_S = \sigma_F$. For example, $\rho = 0.5$ and $\sigma_S = 2\sigma_F$ give $h^* = 1$, but the residual variance is $\sigma_S^2(1 - \rho^2) = 0.75\sigma_S^2$, far from perfect. The hedge is perfect only if $\rho = 1$ (and then $h^* = 1$ requires $\sigma_S = \sigma_F$).

---

### Question 3.11
**Problem:** "If there is no basis risk, the minimum-variance hedge ratio is always 1.0." True?

**Solution:** **True.** No basis risk means $b_2$ is known at $t_1$, so $\Delta S - \Delta F = b_2 - b_1$ is **deterministic**. A hedge ratio of 1.0 then gives $\operatorname{Var}(\Delta S - \Delta F) = 0$, which cannot be beaten. So $h^* = 1$ (equivalently $\Delta S$ and $\Delta F$ are perfectly correlated with equal variance, giving $\rho = 1$, $\sigma_S = \sigma_F$).

---

### Question 3.12
**Problem:** "When the futures price of an asset is less than the spot price, long hedges are likely to be particularly attractive." Explain.

**Solution:** A long hedger locks in roughly $F_1 + b_2$. When $F_1 < S_1$ (backwardation), the hedge locks in a price **below today's spot**, and as delivery approaches $b_2 \to 0$, so the effective price approaches $F_1 < S_1$. Buying spot now would cost more and add storage and interest costs. A company that needs the asset later does better with futures than with buying now: the copper fabricator (340¢ spot vs. 320¢ futures) is the textbook case. Equivalently, if futures are below spot, the basis tends to **weaken** (fall toward zero) as delivery approaches, which benefits a long hedger.

---

### Question 3.13
**Problem:** Live cattle: $\sigma_{\Delta S} = 1.2$, $\sigma_{\Delta F} = 1.4$ (¢/lb, monthly), $\rho = 0.7$. On Oct 15, a beef producer is committed to buy 200,000 lb on Nov 15 and uses December futures (40,000 lb each). Strategy?

**Solution:**
$$h^* = 0.7\times\frac{1.2}{1.4} = 0.6, \qquad N^* = \frac{0.6\times 200{,}000}{40{,}000} = \mathbf{3}.$$
The producer is a future **buyer**, so it takes a **long** position in **3 December live cattle contracts** on October 15 and closes them out on November 15.

---

### Question 3.14
**Problem:** A corn farmer says: "My real risk is not the price of corn but that my whole crop gets wiped out by weather." Discuss. Should the farmer hedge expected production?

**Solution:** The farmer has **quantity risk** as well as price risk, and the two interact.
- If the farmer's crop is small relative to the market, a crop failure leaves market prices roughly unchanged. Shorting futures on expected production then leaves the farmer **with no corn and a short futures position**: still exposed to price, now in the opposite direction.
- If weather hits the whole region, a crop failure tends to coincide with **high prices** (negative correlation between quantity and price). Revenue $P\times Q$ is then partly self-hedging. A full short hedge of expected output would produce large futures losses exactly when the farmer has little crop to sell.

**Conclusion:** The farmer should hedge only part of expected production. The optimal amount minimizes the variance of **revenue** $P Q$ and depends on $\operatorname{Corr}(P,Q)$, $\operatorname{Var}(Q)$, and $\operatorname{Var}(P)$. It is typically less than expected output when $\operatorname{Corr}(P,Q) < 0$. Yield risk itself is better managed with **crop insurance** or weather derivatives, possibly combined with options (puts) that do not create obligations if the crop fails. Price risk is still real, so a partial hedge is generally sensible.

---

### Question 3.15
**Problem:** July 1: 50,000 shares at \$30, $\beta = 1.3$. Index futures 1,500, \$50 × index. Strategy for one month? When profitable?

**Solution:** $V_A = 50{,}000\times 30 = \$1{,}500{,}000$ and $V_F = 1{,}500\times 50 = \$75{,}000$.
$$N^* = 1.3\times\frac{1{,}500{,}000}{75{,}000} = \mathbf{26}.$$
**Short 26 contracts.** The strategy removes market risk and leaves the investor exposed to the stock's performance **relative to** a $\beta = 1.3$ position. It is profitable if the stock **outperforms** what CAPM predicts given the market's move: return $> R_F + 1.3(R_M - R_F)$. Equivalently, it is profitable when the stock's return beats that of a well-diversified portfolio with the same beta (positive alpha). For example, if the market falls but the stock falls by less than 1.3 times the market's excess decline, the futures gain exceeds the stock loss.

---

### Question 3.16
**Problem:** In Table 3.5 the company uses a hedge ratio of 1.5. How does that affect implementation and the result?

**Solution:** It shorts **150 contracts** (150,000 bbl) at each stage: 150 Oct-2021, rolled into 150 Mar-2022, rolled into 150 Jul-2022.
- Futures gain $= 1.5\times 1.70 = \$2.55$/bbl of exposure $= 150{,}000\times 1.70 = \$255{,}000$.
- Effective price $= 46.00 + 2.55 = \mathbf{\$48.55}$/bbl (total \$4,855,000 for 100,000 bbl), vs. \$47.70 with $h = 1$.

The company is **over-hedged**: net short 50,000 bbl. It gained here because prices fell, but it would lose if prices rose. The extra 0.5 is effectively speculation unless justified by a regression slope above 1.

---

### Question 3.17
**Problem:** An airline executive: "There is no point in our using oil futures. There is just as much chance the future price of oil will be below the futures price as above it." Discuss.

**Solution:** The executive may be right that the futures price is an approximately **unbiased** forecast, so the hedge has expected payoff ≈ 0. That is exactly the point: hedging is **not meant to make money in expectation**. It is meant to **reduce variability** of fuel costs and therefore of earnings and cash flow. Lower variance has real value: it avoids financial distress costs, allows stable ticket pricing and capacity planning, lowers the cost of capital, and protects debt covenants. The executive should, however, consider: (i) **competitive effects**: if rival airlines don't hedge and fares track fuel prices, hedging can *add* risk (Table 3.1 logic); (ii) basis risk between jet fuel and the crude or heating oil used. The argument is a reason the hedge is costless in expectation, not a reason to avoid it.

---

### Question 3.18
**Problem:** 1-year gold lease rate 1.5%, 1-year risk-free rate 5.0% (annual compounding). Spot \$1,200. Maximum 1-year forward price Goldman should quote the miner (using Business Snapshot 3.1)?

**Solution:** Goldman borrows 1 oz, sells it for \$1,200, and invests at 5%: $1{,}200\times 1.05 = \$1{,}260$. It pays the lease of $1.5\%\times 1{,}200 = \$18$. Net \$1,242 is available at year end to buy the gold from the miner and return it.
$$K_{\max} = 1{,}260 - 18 = \mathbf{\$1{,}242}\text{ per ounce.}$$
(If the lease were payable **in gold**, Goldman would borrow $1/1.015$ oz now, giving $1{,}200\times 1.05/1.015 = \$1{,}241.38$. Hull's intended answer is \$1,242.) Any quote below this gives Goldman a profit.

---

### Question 3.19
**Problem:** $E[R_M] = 12\%$, $R_F = 5\%$. Expected return for $\beta$ = (a) 0.2, (b) 0.5, (c) 1.4?

**Solution:** $E[R] = 5\% + \beta\times 7\%$:
- **(a)** $5 + 0.2\times 7 = \mathbf{6.4\%}$
- **(b)** $5 + 0.5\times 7 = \mathbf{8.5\%}$
- **(c)** $5 + 1.4\times 7 = \mathbf{14.8\%}$

---

### Question 3.20
**Problem:** June: a company will sell 5,000 bbl of crude in September and uses the October CME contract (1,000 bbl, light sweet crude). Position? Remaining price risks?

**Solution:** **Short 5 October contracts** (hedge ratio 1). Remaining risks are all **basis risk**: the September spot price of the company's oil relative to the October futures price at close-out, $b_2 = S_2 - F_2$. Components:
1. **Timing:** the Oct–Sept calendar spread at close-out (futures closed before delivery).
2. **Quality/grade:** if the company's crude is not light sweet crude, the grade differential $S_2 - S_2^*$.
3. **Location:** the futures delivers at Cushing, Oklahoma, while the company sells at its own location (transport differential).

---

### Question 3.21
**Problem:** 60 silver contracts × 5,000 oz. Basis at close-out = \$0.20/oz. Effect of the basis if (a) hedging a purchase, (b) hedging a sale?

**Solution:** Total ounces $= 60\times 5{,}000 = 300{,}000$. Effective price $= F_1 + b_2$, so the basis adds $0.20\times 300{,}000 = \$60{,}000$ to the effective price.
- **(a) Purchase (long hedge):** effective price paid is \$0.20/oz higher than $F_1$, so the hedger is **worse off by \$60,000**.
- **(b) Sale (short hedge):** effective price received is \$0.20/oz higher than $F_1$, so the hedger is **better off by \$60,000**.

---

### Question 3.22
**Problem:** Owns 55,000 units; futures on a related asset (5,000 units/contract). $S = \$28$, $\sigma_{\Delta S} = 0.43$; $F = \$27$, $\sigma_{\Delta F} = 0.40$; $\rho = 0.95$. (a) MV hedge ratio? (b) Long or short? (c) Optimal contracts, no daily-settlement adjustment? (d) How to account for daily settlement?

**Solution:**
- **(a)** $h^* = 0.95\times 0.43/0.40 = \mathbf{1.0213}$.
- **(b)** The trader owns the asset (loses if the price falls), so take a **short** futures position.
- **(c)** $N^* = 1.0213\times 55{,}000/5{,}000 = 11.23$, so **11 contracts**.
- **(d)** Use the percentage-change formulation (3.3), $N^* = \hat h\,V_A/V_F$, with $V_A = 55{,}000\times 28 = \$1{,}540{,}000$ and $V_F = 5{,}000\times 27 = \$135{,}000$. Hull's intended answer takes the hedge ratio 1.0213 as the percentage-change ratio $\hat h$:
$$N^* = 1.0213\times\frac{1{,}540{,}000}{135{,}000} = 11.65 \;\Rightarrow\; \mathbf{12\ contracts},$$
i.e., the part-(c) number scaled by $S/F = 28/27$. The number should then be **tailed**: divide by $(1 + r)$ over the remaining hedge life (or multiply by $e^{-r(T-t)}$), and adjust as $S/F$ and the remaining life change.
*Subtlety (§12.2):* if 0.43 and 0.40 are dollar std. devs. of price changes, the consistent percentage ratio is $\hat h = 1.0213\times 27/28 = 0.9848$, which gives back $0.9848\times 1{,}540{,}000/135{,}000 = 11.23$. The two formulations agree when estimated consistently. The 28/27 scaling applies when the ratio was estimated from percentage changes.

---

### Question 3.23
**Problem:** New fuel: correlation 0.6 with gasoline futures changes; loses \$1M per 1¢/gal rise over 3 months; its price-change std. dev. is 50% greater than gasoline futures'. Hedge ratio? Exposure in gallons? Position in gallons? Number of contracts (42,000 gal each)?

**Solution:**
- **Hedge ratio:** $h^* = 0.6\times 1.5 = \mathbf{0.9}$.
- **Exposure:** \$1M per \$0.01/gal implies $1{,}000{,}000/0.01 = \mathbf{100\ million\ gallons}$ (a future purchase, short exposure to price).
- **Futures position:** $0.9\times 100\text{M} = \mathbf{90\ million\ gallons}$, **long**.
- **Contracts:** $90{,}000{,}000/42{,}000 = 2{,}142.86$, so **long 2,143 contracts**.

---

### Question 3.24
**Problem:** Portfolio beta 0.2. Last year $R_F = 5\%$, market return −30%, manager's return −10%. The manager claims good performance. Discuss.

**Solution:** CAPM expected return:
$$E[R] = 5\% + 0.2\times(-30\% - 5\%) = 5\% - 7\% = \mathbf{-2\%}.$$
The actual return was −10%, so **alpha $= -10\% - (-2\%) = -8\%$**. The claim is **not justified**. A beta-0.2 portfolio should have lost only about 2% in such a market. Losing 10% is poor risk-adjusted performance. (The investor could have done better by putting 20% in an index fund and 80% in risk-free assets.) Beating the market is not the right benchmark for a low-beta portfolio.

---

### Question 3.25
**Problem:** July 16: \$100M portfolio, $\beta = 1.2$. December index futures 2,000, \$250 × index. Change beta to 0.5 from July 16 to Nov 16. (a) Position? (b) What if instead the beta is raised to 1.5?

**Solution:** $V_F = 2{,}000\times 250 = \$500{,}000$, so $V_A/V_F = 200$.
- **(a)** $(1.2 - 0.5)\times 200 = 140$: **short 140 contracts**.
- **(b)** $(1.5 - 1.2)\times 200 = 60$: **long 60 contracts**.

Positions are opened July 16 and closed November 16, before December expiration.

---

## 14. Mastery Checklist & Formula Sheet

### 14.1 Formula Sheet

| Concept | Formula |
|---|---|
| Basis | $b = S - F$ |
| Effective hedged price | $S_2 + F_1 - F_2 = F_1 + b_2$ |
| Cross-hedge basis split | $F_1 + (S_2^* - F_2) + (S_2 - S_2^*)$ |
| Minimum-variance hedge ratio | $h^* = \rho\,\sigma_S/\sigma_F = \operatorname{Cov}(\Delta S,\Delta F)/\operatorname{Var}(\Delta F)$ |
| Hedge effectiveness | $R^2 = \rho^2$; residual var $= \sigma_S^2(1-\rho^2)$ |
| Contracts (forward-style) | $N^* = h^* Q_A/Q_F$ |
| Contracts (daily settlement) | $N^* = \hat h\,V_A/V_F$, $\hat h = \hat\rho\,\hat\sigma_S/\hat\sigma_F$ |
| Tailing | $N^*_{\text{tailed}} = N^*/(1+r)^{T-t}$ or $N^* e^{-r(T-t)}$ |
| Equity hedge | $N^* = \beta V_A/V_F$ |
| Change beta | short $(\beta - \beta^*)V_A/V_F$ if $\beta > \beta^*$; long $(\beta^* - \beta)V_A/V_F$ if $\beta < \beta^*$ |
| Multi-contract hedge | $\mathbf h^* = \Sigma_{FF}^{-1}\Sigma_{FS}$; $R^2 = \Sigma_{SF}\Sigma_{FF}^{-1}\Sigma_{FS}/\sigma_S^2$ |
| CAPM | $E[R] = R_F + \beta(R_M - R_F)$ |
| Gold forward (lease) | $K = S_0(1 + r) - \ell S_0$ (lease paid in \$) |

### 14.2 Self-Test Checklist
- [ ] I can choose short vs. long hedges from the sign of the exposure.
- [ ] I can explain why hedging may be unnecessary (diversified shareholders) or harmful (competitors don't hedge, Table 3.1).
- [ ] I can compute effective prices with basis, and say who gains when the basis strengthens or weakens.
- [ ] I can pick the right delivery month (closest *after* hedge expiry).
- [ ] I can derive $h^* = \rho\sigma_S/\sigma_F$, prove it minimizes variance, and show effectiveness $= \rho^2$.
- [ ] I can reproduce Example 3.3 (0.78, 37 contracts) and the $\hat h V_A/V_F$ example (32.23, then 30.70 after tailing).
- [ ] I can explain why price-change and percentage-change hedge ratios differ by $S_0/F_0$, and when tailing applies.
- [ ] I can rebuild every column of Table 3.4 and explain why the hedged value grows at the risk-free rate.
- [ ] I can compute contracts to change beta, and design portable-alpha or equitization overlays.
- [ ] I can compute stack-and-roll gains (Table 3.5: \$1.70) and explain why compensation is incomplete in backwardation.
- [ ] I can analyze Metallgesellschaft: the funding mismatch, the untailed stack, curve (mean-reversion / convenience-yield) risk, and roll yield.
- [ ] I can solve Practice Questions 3.1–3.25 without notes.
