# Chapter 6: Interest Rate Futures — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 6 (pp. 152–171)

> **Chapter Thesis:** Interest rate futures are futures on *prices* of interest-rate-sensitive instruments (Treasury bonds and notes) or futures on *rates* themselves, quoted as $100 - R$ (Eurodollar/LIBOR, SOFR, Fed Funds). To use them correctly you need three things: (1) the **conventions** (day counts, discount-rate quotes, 32nds, clean vs. dirty prices), (2) the **contract design quirks** (conversion factors, cheapest-to-deliver, delivery options, settlement timing, the convexity adjustment), and (3) **duration**, which turns these contracts into hedging tools: $N^* = P D_P / (V_F D_F)$. Each of these rests on simplifying assumptions (a known CTD, parallel yield shifts, futures ≈ forwards). A practitioner needs to know when each assumption fails.

> **Verification note:** Every number in this guide (day counts, accrued interest, conversion factors, CTD costs, futures prices, zero-rate bootstraps, hedge ratios, convexity adjustments, and all 24 practice problems) was recomputed in Python using `datetime` for exact calendar day counts. Where the textbook contains a typo, it is flagged with ⚠️.

---

## Table of Contents

1. [Big Picture: The Interest Rate Futures Landscape](#1-big-picture-the-interest-rate-futures-landscape)
2. [Section 6.1 — Day Count and Quotation Conventions](#2-section-61--day-count-and-quotation-conventions)
3. [Section 6.2 — Treasury Bond Futures](#3-section-62--treasury-bond-futures)
4. [Section 6.3 — Eurodollar and SOFR Futures](#4-section-63--eurodollar-and-sofr-futures)
5. [Section 6.4 — Duration-Based Hedging Strategies Using Futures](#5-section-64--duration-based-hedging-strategies-using-futures)
6. [Section 6.5 — Hedging Portfolios of Assets and Liabilities](#6-section-65--hedging-portfolios-of-assets-and-liabilities)
7. [Advanced Quantitative & Practitioner Extensions](#7-advanced-quantitative--practitioner-extensions)
8. [Complete Worked Solutions to All Practice Questions (6.1–6.24)](#8-complete-worked-solutions-to-all-practice-questions-61624)
9. [Formula Sheet, Common Traps & Mastery Checklist](#9-formula-sheet-common-traps--mastery-checklist)

---

## 1. Big Picture: The Interest Rate Futures Landscape

### 1.1 Two Families of Contracts

| Family | Examples (CME Group) | What is quoted | Underlying | Settlement |
|---|---|---|---|---|
| **Price-based (bond) futures** | Ultra T-Bond, T-Bond, 10-Yr / 5-Yr / 2-Yr T-Note | Price in dollars and 32nds per \$100 face | A *basket* of deliverable Treasuries (short side picks one) | **Physical delivery** through conversion factors |
| **Rate-based (money-market) futures** | 3-Month Eurodollar (LIBOR), 1-Month & 3-Month SOFR, 30-Day Fed Funds | $Q = 100 - R$ (IMM index) | A short-term interest rate | **Cash settlement** |

### 1.2 Why This Chapter Is Harder Than Chapter 5

Chapter 5 priced a futures contract on **one** asset with a **known** settlement date: $F_0 = (S_0 - I)e^{rT}$. Interest rate futures break both assumptions:

```
  Chapter 5 world                    Chapter 6 reality
  ---------------                    -----------------
  One underlying asset       --->    T-bond futures: basket of ~20+ bonds; short chooses (CTD option)
  Known delivery date        --->    Delivery any day in the month (timing option)
  Settle at market close     --->    Notice can be given after the 2 pm settlement (wild card play)
  Futures ≈ forward          --->    Rate futures: daily settlement correlated with rates -> convexity adjustment
  Underlying is a price      --->    Eurodollar/SOFR: underlying is a *rate*; price = 100 - rate
```

### 1.3 Chapter Roadmap (Mermaid)

```mermaid
flowchart LR
    A["6.1 Conventions<br/>day counts, T-bill discount quote,<br/>32nds, clean vs dirty"] --> B["6.2 T-Bond Futures<br/>conversion factor, CTD,<br/>wild card, F0 from CTD"]
    A --> C["6.3 Eurodollar & SOFR<br/>Q = 100 − R, $25/bp,<br/>convexity adj, zero curve"]
    B --> D["6.4 Duration Hedging<br/>N* = P·D_P / (V_F·D_F)"]
    C --> D
    D --> E["6.5 Asset-Liability<br/>immunization, GAP buckets"]
```

---

## 2. Section 6.1 — Day Count and Quotation Conventions

### 2.1 The General Day Count Rule

A day count convention is written **X/Y** (the PDF extraction shows this as "X>Y"):
- **X** sets how the number of days *between the two dates* is counted.
- **Y** sets how the number of days *in the reference period* is counted.

$$\boxed{\text{Interest earned between dates} = \frac{\text{Days between dates (X)}}{\text{Days in reference period (Y)}} \times \text{Interest earned in reference period}}$$

### 2.2 The Three U.S. Conventions

| Convention | Used for (U.S.) | Days between dates | Reference period |
|---|---|---|---|
| **Actual/Actual (in period)** | Treasury bonds & notes | Actual calendar days | Actual days in the current coupon period (181–184 for semiannual) |
| **30/360** | Corporate & municipal bonds | Every month counts as 30 days | 360 per year (180 per half-year) |
| **Actual/360** | Money market instruments (T-bills, LIBOR, SOFR, CP) | Actual calendar days | 360 per year |

#### Worked Example (Hull p. 153): 8% bond, coupons March 1 and September 1, \$100 principal, accrual March 1 → July 3

**Treasury (Actual/Actual):**
- Actual days March 1 → July 3 = 30 (Mar) + 30 (Apr) + 31 (May) + 30 (Jun) + 3 = **124**. (Check: Mar 1→Apr 1 = 31, →May 1 = 30, →Jun 1 = 31, →Jul 1 = 30, →Jul 3 = 2; total 124.)
- Actual days March 1 → September 1 = **184**.
- Interest $= \dfrac{124}{184} \times 4 = \mathbf{\$2.6957}$.

**Corporate (30/360):**
- Days March 1 → July 3 $= 4 \times 30 + 2 = \mathbf{122}$; reference period $= 6 \times 30 = 180$.
- Interest $= \dfrac{122}{180} \times 4 = \mathbf{\$2.7111}$.

**Money market (Actual/360):** a quoted rate $R$ earns $R \times \frac{n}{360}$ over $n$ days. So 90 days earns exactly $R/4$, and a full 365-day year earns $\frac{365}{360}R$, which is **1.39% more** than the quoted rate.

> **Conversion tool you'll use constantly:** A rate quoted Act/360 converts to an Act/365 basis by multiplying by $365/360$:
> $$R_{365} = R_{360} \times \frac{365}{360}$$

### 2.3 International Variations
- Money market instruments: **Actual/365** in Australia, Canada, New Zealand.
- LIBOR: Actual/360 for all currencies **except sterling** (Actual/365).
- Euro-denominated and sterling bonds: usually **Actual/Actual**.

### 2.4 Business Snapshot 6.1 — Day Counts Can Be Deceptive

**Setup:** Between **February 28, 2018** and **March 1, 2018** you can own either a U.S. government bond or a U.S. corporate bond with the same coupon and the same quoted price, and no default risk. Which do you prefer?

| | Government (Act/Act) | Corporate (30/360) |
|---|---|---|
| Days counted Feb 28 → Mar 1, 2018 | **1** (2018 is not a leap year) | $30 \times 1 + (1 - 28) = \mathbf{3}$ |
| Interest per day of reference period | $\frac{c/2}{181\text{–}184}$ | $\frac{c/2}{180}$ |
| Interest earned | ≈ 1 day's worth | ≈ **3 days' worth** |

**Answer:** Prefer the **corporate bond**: you earn about **three times** as much accrued interest. The 30/360 convention pretends February has 30 days, so it "invents" Feb 29 and Feb 30.

> **Exam twist:** Practice Question 6.17 reverses the effect. From October 30 to November 1, 30/360 counts **1** day (October 31 is "skipped"), while actual counts **2**, so you prefer the **government** bond. See §7.3 for the exact rules.

### 2.5 Price Quotations of U.S. Treasury Bills (Discount Rate Basis)

A T-bill is quoted as a **discount rate**: interest earned as a percentage of the **final face value** (not of the price paid), on an Actual/360 basis.

$$\boxed{P = \frac{360}{n}(100 - Y)} \qquad\Longleftrightarrow\qquad \boxed{Y = 100 - P\cdot\frac{n}{360}}$$

where $P$ = **quoted price** (the discount rate, in %), $Y$ = **cash price** per \$100 face, $n$ = calendar days to maturity.

> ⚠️ **Notation trap:** Hull deliberately uses $P$ for the *quote* and $Y$ for the *cash price*, which is the reverse of what most students expect. Memorize the formula, not the letters.

**Worked example (91-day bill quoted at 8):**
- Discount interest $= 100 \times 0.08 \times \frac{91}{360} = \$2.0222$.
- Cash price $= 100 - 2.0222 = \$97.9778$.
- **True** return over 91 days $= \dfrac{2.0222}{97.9778} = \mathbf{2.064\%}$, which is larger than $8\% \times 91/360 = 2.022\%$ because you earn the interest on a smaller base.

**Second example:** cash price of a 90-day bill = 99 ⟹ quote $= \frac{360}{90}(100-99) = \mathbf{4}$.

**Why discount yield understates the true yield:**
$$\text{True (money-market) yield} = \frac{100 - Y}{Y}\cdot\frac{360}{n} = \frac{P}{1 - P\,n/36000} > P$$

### 2.6 Price Quotations of U.S. Treasury Bonds (32nds; Clean vs. Dirty)

**32nds notation:** "120-05" means $120\frac{5}{32} = 120.15625$ per \$100 face. On \$100,000 face that is **\$120,156.25**.

| Quote style | Example | Decimal |
|---|---|---|
| Whole 32nds (T-Bond futures) | 179-20 | $179 + 20/32 = 179.625$ |
| Half-32nds (10-Yr T-Note futures) | 139-025 | $139 + 2.5/32 = 139.078125$ |
| Quarter-32nds (5-Yr, 2-Yr futures) | 125-132 | $125 + 13.25/32 = 125.4140625$ |
| Quarter-32nds | 110-127 | $110 + 12.75/32 = 110.3984375$ |

> **Decoding rule for 3-digit fractions:** the last digit is a fraction of a 32nd: **0 → 0, 2 → ¼, 5 → ½, 7 → ¾**. So "-132" = 13¼/32 and "-127" = 12¾/32.

**Clean vs. dirty price:**
$$\boxed{\text{Cash (dirty) price} = \text{Quoted (clean) price} + \text{Accrued interest since last coupon date}}$$

Why quote clean? The dirty price drops by the coupon amount on each coupon date (a sawtooth pattern). The clean price strips out this mechanical accrual, so quoted price moves reflect only *yield* changes.

```
 Dirty price  /|      /|      /|
             / |     / |     / |      <- rises with accrual, drops by coupon
            /  |    /  |    /  |
 Clean ---------------------------    <- smooth (yield-driven only)
          coupon  coupon  coupon
```

#### Worked Example (Hull p. 154): March 5, 2018; 11% coupon bond maturing July 10, 2038; quote 155-16

1. Quote $= 155 + 16/32 = \$155.50$.
2. Coupon dates: January 10 and July 10. Last coupon = **Jan 10, 2018**, next = **Jul 10, 2018**.
3. Actual days Jan 10 → Mar 5 = **54**; Jan 10 → Jul 10 = **181**.
4. Semiannual coupon $= 11/2 = \$5.50$.
5. Accrued interest $= \frac{54}{181}\times 5.50 = \mathbf{\$1.6409} \approx \$1.64$.
6. Cash price $= 155.50 + 1.64 = \mathbf{\$157.14}$ per \$100 ⟹ **\$157,140** per \$100,000 face.

---

## 3. Section 6.2 — Treasury Bond Futures

### 3.1 Contract Specifications (Table 6.1, May 21, 2020)

| Contract | Face value | Deliverable bonds | Quote precision |
|---|---|---|---|
| **Ultra T-Bond** (since 2010) | \$100,000 | Any Treasury bond with maturity **> 25 years** | 1/32 |
| **Treasury Bond** | \$100,000 | Maturity **between 15 and 25 years** | 1/32 |
| **10-Year T-Note** | \$100,000 | Maturity **between 6½ and 10 years** | ½ of 1/32 |
| **5-Year T-Note** | \$100,000 | Remaining life ≈ 5 yrs; original life < 5.25 yrs | ¼ of 1/32 |
| **2-Year T-Note** | **\$200,000** | Remaining life ≈ 2 yrs; original life < 5.25 yrs | ¼ of 1/32 |
| **30-Day Fed Funds** | \$5,000,000 | Cash-settled: $100 -$ arithmetic average fed funds rate over the month | 0.0025 |
| **Eurodollar** | \$1,000,000 | Cash-settled on 3-month LIBOR | 0.005 |
| **1-Month SOFR** | \$5,000,000 | Cash-settled: $100 -$ arithmetic average SOFR over the month | 0.0025 |
| **3-Month SOFR** | \$1,000,000 | Cash-settled: $100 -$ compounded SOFR over the reference quarter | 0.0025–0.005 |

**Selected Table 6.1 data (prior settlement):**

| Contract | Month | Prior settle | Decimal | Volume |
|---|---|---|---|---|
| Ultra T-Bond | June 2020 | 220-17 | 220.53125 | 238,736 |
| Treasury Bond | June 2020 | 179-20 | 179.625 | 395,908 |
| 10-Yr Note | June 2020 | 139-025 | 139.078125 | 1,364,022 |
| 5-Yr Note | June 2020 | 125-205 | 125.640625 | 1,149,055 |
| 2-Yr Note | Sept 2020 | 110-127 | 110.3984375 | 351,107 |
| Eurodollar | Sept 2020 | 99.725 | rate 0.275% | 100,166 |
| 3-Month SOFR | Dec 2021 | 99.990 | rate 0.010% | 9,666 |

**Observation:** The 10-year, 5-year and 2-year note futures are the most heavily traded bond futures. Liquidity is concentrated where hedging demand (mortgages, corporate issuance, bank ALM) is concentrated.

### 3.2 Conversion Factors

**Problem the CF solves:** If the short could deliver *any* bond in the basket at the *same* price, everyone would deliver the cheapest (lowest-coupon) bond. The **conversion factor** scales the invoice price for each bond so that, *if all yields were 6%*, every deliverable bond would be equally attractive.

**Cash received by the short per \$100 face delivered:**
$$\boxed{\text{Invoice} = (\text{Most recent settlement price} \times \text{CF}) + \text{Accrued interest}}$$

**Hull's example:** settlement price 120-00, CF = 1.3800, accrued interest \$3.00:
$$1.3800 \times 120.00 + 3.00 = \$168.60 \text{ per \$100} \;\Rightarrow\; \$168{,}600 \text{ per contract.}$$

#### The Exact CF Rule (T-Bond, Ultra, 10-Yr)

The CF equals **the quoted (clean) price per \$1 of principal on the first day of the delivery month, assuming all rates are 6% per annum with semiannual compounding**, with these rounding conventions:

1. Round the bond's remaining maturity and coupon times **down to the nearest 3 months**.
2. If the rounded maturity is an **exact number of 6-month periods**: the first coupon is paid in 6 months.
3. If there are **3 extra months**: the first coupon is assumed paid in 3 months, and **accrued interest (a half-period, i.e., $c/4$) is subtracted** to get a clean price.
4. For the 2-Yr and 5-Yr note contracts, maturity is rounded to the nearest **month**.

**General formula** with $n$ semiannual periods remaining after rounding, annual coupon $c$ per \$100:

*Case A (exact 6-month multiple):*
$$\text{CF} = \frac{1}{100}\left[\sum_{i=1}^{n}\frac{c/2}{1.03^{i}} + \frac{100}{1.03^{n}}\right]$$

*Case B (extra 3 months):*
$$\text{CF} = \frac{1}{100}\left[\frac{\frac{c}{2} + \sum_{i=1}^{n}\frac{c/2}{1.03^{i}} + \frac{100}{1.03^{n}}}{\sqrt{1.03}} - \frac{c}{4}\right]$$

#### Worked Example 1: 10% coupon, 20 years 2 months to maturity

- Round down → exactly **20 years** = 40 semiannual periods (Case A).
- $$\sum_{i=1}^{40}\frac{5}{1.03^i} + \frac{100}{1.03^{40}} = 115.5735 + 30.6557 = \$146.2295$$
- **CF = 1.4623.**

#### Worked Example 2: 8% coupon, 18 years 4 months to maturity

- Round down → **18 years 3 months** (Case B): 36 full periods plus 3 extra months.
- Value 3 months from now (including the coupon assumed paid then):
$$4 + \sum_{i=1}^{36}\frac{4}{1.03^i} + \frac{100}{1.03^{36}} = \$125.8323$$
- 3-month rate: $\sqrt{1.03} - 1 = 1.4889\%$.
- Discount to today: $125.8323 / 1.014889 = \$123.9862$.
- Subtract accrued interest of $c/4 = 2.0$: $\$121.9862$.
- **CF = 1.2199.**

**Key CF properties to internalize:**

| Bond characteristic | CF |
|---|---|
| Coupon > 6% | CF > 1 (bond is worth more than par at 6%) |
| Coupon = 6% | CF ≈ 1 |
| Coupon < 6% | CF < 1 |
| Longer maturity, coupon > 6% | Higher CF |
| Longer maturity, coupon < 6% | Lower CF |

### 3.3 The Cheapest-to-Deliver (CTD) Bond

The short **receives** $(\text{Settlement price} \times \text{CF}) + \text{AI}$ and must **buy** the bond for $\text{Quoted price} + \text{AI}$. The accrued interest cancels, so the **cost of delivery** is:

$$\boxed{\text{Cost of delivering} = \text{Quoted bond price} - (\text{Most recent settlement price} \times \text{CF})}$$

The **CTD** is the bond that minimizes this quantity, i.e., it maximizes $F \times \text{CF} - P_{\text{clean}}$.

> **Note:** Your prompt referred to the CTD calculation as "Table 6.2". In the 11th edition the CTD worked example is **Example 6.1**; Table 6.2 is the Eurodollar price sequence (§4.1.3 below). Both are covered in full.

#### Example 6.1 Worked Out (Settlement price 93-08 = 93.25)

| Bond | Quoted price | CF | $93.25 \times \text{CF}$ | Cost = Quote − $F \times$CF |
|---|---|---|---|---|
| 1 | 99.50 | 1.0382 | 96.8122 | **\$2.69** |
| 2 | 143.50 | 1.5188 | 141.6281 | **\$1.87** ← CTD |
| 3 | 119.75 | 1.2615 | 117.6349 | **\$2.12** |

**Bond 2 is cheapest to deliver.** Python check: 2.68785, 1.87190, 2.11512.

#### Why Different Bonds Become CTD: The Duration Intuition

Under the CF system, each bond's invoice price is pinned to a 6% flat-yield valuation. Actual prices depend on actual yields.

**Case 1: Yields > 6%.** All bond prices are *below* their 6%-implied values. The price shortfall is largest for the most yield-sensitive (highest-duration) bonds, which are **low-coupon, long-maturity** bonds. Their market price falls furthest below $F\times\text{CF}$, so they are cheapest to deliver.

**Case 2: Yields < 6%.** All prices are *above* their 6%-implied values. The excess is smallest for the **lowest-duration** bonds (**high-coupon, short-maturity**), so they become CTD.

**Case 3: Upward-sloping yield curve.** Long-maturity bonds have higher yields than the CF system assumes relative to short bonds, so they look cheap. **Long-maturity bonds tend to be CTD.**

**Case 4: Downward-sloping curve.** **Short-maturity bonds tend to be CTD.**

```
  Price
    |  \  low-coupon/long (high duration): steep
    |   \  high-coupon/short (low duration): flat
    |    \___
    |   \ \  ‾‾‾‾‾---___
    |    \  \___         ‾‾---  (prices scaled by 1/CF)
    |     \     ‾‾‾---___
    |------X--------------------- yield
          6%
   y < 6%: flat (low-duration) bond is lower  -> CTD = high-coupon/short
   y > 6%: steep (high-duration) bond is lower -> CTD = low-coupon/long
```

At exactly 6% (with a flat curve), every bond's price divided by its CF is (approximately) equal, so the CTD choice is a toss-up. Away from 6% the CTD is determined by **duration**: CF-adjusted price lines cross at 6%.

> **Post-2010 reality:** Treasury yields have been far below 6% for most of the period since the CF formula was set, so the CTD in the T-bond contract is persistently the **lowest-duration** eligible bond (shortest maturity, highest coupon). This is why practitioners treat T-bond futures as having a duration close to that of the shortest-maturity deliverable bond.

### 3.4 Delivery Options: Wild Card Play, Timing and Quality

#### Business Snapshot 6.2 — The Wild Card Play
- The T-bond futures settlement price is fixed at **2:00 p.m. Chicago time**.
- Treasuries keep trading in the cash market after 2:00 p.m., and the short can give notice of intention to deliver **later that day** at the 2:00 p.m. price.
- **Strategy:** If bond prices fall after 2:00 p.m., the short issues notice (e.g., at 3:45 p.m.), buys bonds cheaply in the cash market, and delivers them at an invoice price based on the higher 2:00 p.m. settlement. If prices don't fall, the short waits and repeats the strategy the next day.
- The option is **not free**: its value is reflected in a **lower futures price**.

#### Full List of the Short's Embedded Options (Hull's Summary)

| Option | Description | Effect on $F$ |
|---|---|---|
| **Quality (switching / CTD) option** | Choose which deliverable bond to deliver | Lowers $F$ |
| **Timing option** | Deliver on any business day in the delivery month | Lowers $F$ |
| **Wild card option** | Give notice after 2:00 p.m. at the 2:00 p.m. price | Lowers $F$ |
| **End-of-month option** (practitioner extension) | Trading stops ~7 business days before month-end, yet delivery can happen up to the last business day at a *fixed* final settlement price, so the short can still switch bonds | Lowers $F$ |

**Timing option and carry:** if the bond's coupon yield exceeds the repo (financing) rate (*positive carry*), the short prefers to deliver **late** in the month, earning the carry. With negative carry (inverted curve) the short delivers **early**.

All of these options belong to the **short**, so the long is effectively *short* a bundle of options. Hence:
$$F_{\text{actual}} = F_{\text{forward on CTD}} - \text{Value of delivery options}$$

### 3.5 Determining the Futures Price

If we **assume** the CTD and the delivery date are known, the futures contract is a futures on a traded security that provides known income, so Equation (5.2) applies (the PDF shows this as "F0 = 1S0 - I2erT"):

$$\boxed{F_0 = (S_0 - I)\,e^{rT}} \tag{6.1}$$

where $S_0$ is the **cash (dirty)** price, $I$ is the PV of coupons during the futures life, $T$ is time to futures maturity, and $r$ is the risk-free rate for maturity $T$.

The complete procedure for the **quoted** futures price:

$$\boxed{F_{\text{quoted}} = \frac{(S_0 - I)\,e^{rT} - \text{AI}_T}{\text{CF}}}$$

```
 Step 1: Quoted bond price + AI today        -> cash price S0
 Step 2: PV of coupons before delivery       -> I
 Step 3: (S0 - I) e^{rT}                     -> cash futures price (as if contract on this bond)
 Step 4: subtract accrued interest at delivery -> quoted futures price for this bond
 Step 5: divide by CF                        -> quoted futures price for the standard contract
```

> **Hull footnote 1:** To identify the CTD in practice, analysts assume that zero rates at futures maturity will equal today's forward rates.

#### Example 6.2 Worked Out

**Data:** CTD = 12% coupon bond, CF = 1.6000, delivery in 270 days, last coupon 60 days ago, next coupon in 122 days, following coupon in 305 days; flat curve at 10% (continuous); quoted bond price \$115.

**Timeline (Figure 6.1):**
```
  Coupon          Today          Coupon              Futures         Coupon
  (-60 d)          (0)          (+122 d)           maturity(+270)   (+305 d)
    |---- 60 d ----|---- 122 d ----|------ 148 d ------|---- 35 d ----|
                                   $6 received        AI = 148/183 of $6
```

| Step | Computation | Result |
|---|---|---|
| 1. Cash price | $115 + \frac{60}{60+122}\times 6 = 115 + 1.978$ | **116.978** |
| 2. PV of coupon | $122/365 = 0.3342$ yr; $6e^{-0.1\times 0.3342}$ | **5.803** |
| 3. Cash futures price | $270/365 = 0.7397$ yr; $(116.978 - 5.803)e^{0.1\times 0.7397}$ | **119.711** |
| 4. Quoted futures (12% bond) | $119.711 - 6\times\frac{148}{148+35}$ | **114.859** |
| 5. Quoted futures (standard) | $114.859 / 1.6000$ | **71.79** |

Python check: 116.97802, 5.80277, 119.71099, 114.85853, 71.78658.

**Interpretation:** 71.79 is the *theoretical* price ignoring delivery options. Because the short owns the quality, timing and wild card options, the observed futures price should be **slightly below 71.79**. §7.2 measures this gap with the net basis.

---

## 4. Section 6.3 — Eurodollar and SOFR Futures

### 4.1 Three-Month Eurodollar Futures

#### 4.1.1 Contract Mechanics
- **Underlying:** 3-month (90-day) U.S. dollar **LIBOR**, quarterly compounding, **Actual/360**.
- **Last trading day:** two London business days before the **third Wednesday** of the delivery month.
- **Final settlement:** $Q = 100 - R$, where $R$ is the LIBOR fixing that day (in %). *Example:* LIBOR = 0.75% ⟹ final settlement = **99.250**.
- **Maturities:** up to 10 years out (quarterly cycle, plus serial months near the front).
- **LIBOR transition:** LIBOR was set to be phased out after 2021 (USD LIBOR panels actually ended June 30, 2023). The CME said that if LIBOR ceased, final settlement would use SOFR plus a spread adjustment. In practice, open Eurodollar contracts were converted to SOFR futures in April 2023.

#### 4.1.2 The \$25-per-Basis-Point Rule

$$\boxed{\text{1 bp move in } Q \;\Rightarrow\; \$1{,}000{,}000 \times 0.0001 \times 0.25 = \$25 \text{ per contract}}$$

This equals the change in 3-month interest on \$1 million when the rate changes by 0.01%, so one contract hedges the rate on \$1 million of principal for a 3-month period.

| Move in $Q$ | Long P&L | Short P&L |
|---|---|---|
| +1 bp (rates fall) | +\$25 | −\$25 |
| −1 bp (rates rise) | −\$25 | +\$25 |
| +1.00 (100 bp) | +\$2,500 | −\$2,500 |

*Hull's example:* Sept 2020 settlement goes from 99.725 to 99.685 (−4 bp) ⟹ longs lose $4\times 25 = \$100$ per contract; shorts gain \$100.

> **Sign rule (memorize):** Long rate futures = **long bond-like exposure** = gains when rates **fall**. Short rate futures = gains when rates **rise**.

#### 4.1.3 Table 6.2 — Possible Price Sequence for the September 2020 Contract (long at 99.720 on May 21, 2020)

| Date | Trade price | Settlement | Change | Gain per long contract |
|---|---|---|---|---|
| May 21, 2020 | 99.720 | 99.715 | −0.005 | −\$12.50 |
| May 22, 2020 | | 99.665 | −0.050 | −\$125.00 |
| ⋮ | | ⋮ | ⋮ | ⋮ |
| Sept 14, 2020 | | 99.810 | +0.010 | +\$25.00 |
| **Total** | | | **+0.090** | **+\$225.00** |

**Hedge interpretation:** an investor who will *receive* LIBOR on \$1M for the 3 months starting Sept 14, 2020 goes long one contract and locks in $100 - 99.720 = 0.28\%$.
- Actual LIBOR $= 100 - 99.810 = 0.19\%$; interest received $= 0.25\times 0.0019\times 10^6 = \$475$.
- Plus futures gain \$225 ⟹ total **\$700** $= 0.25 \times 0.0028 \times 10^6$, which corresponds to the locked-in 0.28%. ✔

**Why the hedge is imperfect:**
1. **Daily settlement:** gains and losses arrive over time, not at the end.
2. **Settlement timing:** the futures settles on Sept 14, but the interest is paid 3 months later (Dec).

**Hull footnote 2 ("tailing" for timing):** discount the hedged principal by the futures rate: $1{,}000{,}000/(1 + 0.25\times 0.0028) = \$999{,}300$ per contract. At 0.28% rates this barely matters.

### 4.2 SOFR Futures

#### 4.2.1 One-Month SOFR Futures (modelled on 30-Day Fed Funds futures)
- **Settlement:** $100 -$ the **arithmetic average** of daily SOFR during the contract month. Weekends and holidays use the most recent business-day rate.
- **Size:** \$5,000,000 ⟹ 1 bp $= 5{,}000{,}000 \times 0.0001 \times \frac{1}{12} = \mathbf{\$41.67}$.
- **Listing:** the 13 months following the current month.
- The May 2020 contract still traded on May 21, 2020, even though about two-thirds of the month's rates were already known. Futures-implied rates: May $100 - 99.9525 = 0.0475\%$; June $100 - 99.945 = 0.055\%$; July 0.055%. (⚠️ The textbook prints "0.55%" for July, a typo for 0.055%.)
- Fed Funds futures imply similar rates. In theory Fed Funds (unsecured) should be slightly *higher* than SOFR (secured repo), but in May 2020 the difference was negligible.

#### 4.2.2 Three-Month SOFR Futures (modelled on Eurodollar futures)
- **Size:** \$1,000,000; **\$25 per bp**, the same as Eurodollars.
- **Settlement:** $100 - R$, where $R$ is the **daily-compounded** SOFR over the reference quarter (Section 4.2 method):
$$R = \left[\prod_{i}\left(1 + \frac{r_i d_i}{360}\right) - 1\right]\times\frac{360}{D}$$
  where $r_i$ is SOFR on business day $i$, $d_i$ is the number of calendar days that rate applies, and $D$ is the total days in the period.
- **Contract month = start of the reference quarter.** Settlement happens 3 months later, on the 3rd Wednesday. *Example:* the June 2020 contract covers June 17 → Sept 15, 2020 (the final day's rate is excluded) and settled **Sept 16, 2020**.
- **Listing:** March/June/Sept/Dec, 39 contract months (~10 years).

#### 4.2.3 Eurodollar vs. 3-Month SOFR: The Critical Structural Difference

| Feature | 3-Month Eurodollar | 3-Month SOFR |
|---|---|---|
| Underlying rate | 3-month LIBOR (unsecured, term, panel-estimated) | Overnight SOFR (secured, transaction-based), compounded |
| Nature of rate | **Forward-looking**: fixed at the *start* of the period | **Backward-looking**: known only at the *end* of the period |
| Final settlement date | **Start** of the 3-month period ($T_1$) | **End** of the 3-month period ($T_2$) |
| Contract month refers to | Settlement month (= start of period) | Start of the reference period (settles 3 months later) |
| Price discovery inside the period | None (already settled) | Partial: rate becomes progressively known during the period |
| Credit/term premium | Includes bank credit risk | Near risk-free |

```
Eurodollar:   fix & settle at T1  |=======(interest accrues)=======| paid T2
                                  T1                                T2
SOFR 3M:      reference period    |~~~ daily SOFR observed & compounded ~~~| settle T2
                                  T1                                        T2
```

#### 4.2.4 Example 6.3 — Locking In a Borrowing Rate with SOFR Futures

**Setup (May 21, 2020):** An investor will pay **3-month SOFR + 200 bp** on **\$100 million** for 3 months starting **Dec 16, 2021**. Dec 2021 3-month SOFR futures = **99.990** ⟹ implied SOFR = 0.01%. Target all-in borrowing rate = **2.01%**.

**Hedge:** the borrower loses when rates rise, so **short** futures. Number of contracts $= \$100\text{M}/\$1\text{M} = $ **100 contracts**.

**Scenario A: final settlement 99.200 (SOFR = 0.80%)**

| Item | Calculation | Amount |
|---|---|---|
| Loan interest at 2.80% | $0.25\times 10^8\times 0.028$ | \$700,000 |
| Futures gain (79 bp, short) | $100\times 25\times 79$ | \$197,500 |
| **Net cost** | $700{,}000 - 197{,}500$ | **\$502,500** |
| Effective rate | $502{,}500 / (0.25\times 10^8)$ | **2.01%** ✔ |

(⚠️ The textbook prints "\$700,000 − \$197,000"; the correct gain is \$197,500.)

**Scenario B: final settlement 100.400 (SOFR = −0.40%)**

| Item | Calculation | Amount |
|---|---|---|
| Loan interest at 1.60% | $0.25\times 10^8\times 0.016$ | \$400,000 |
| Futures loss (41 bp, short) | $100\times 25\times 41$ | \$102,500 |
| **Net cost** | $400{,}000 + 102{,}500$ | **\$502,500** ✔ |

(⚠️ The textbook prints \$102,250 and \$502,250; Python gives \$102,500 and \$502,500, consistent with Scenario A.)

**Lessons:** (i) the futures quote can exceed 100, since negative rates are allowed; (ii) the hedge is symmetric, removing both upside and downside.

### 4.3 Forward vs. Futures Interest Rates: The Convexity Adjustment

For contracts longer than about 2 years, futures rates and forward rates must be distinguished:
$$\boxed{\text{Forward rate} = \text{Futures rate} - c,\qquad c > 0}$$

Hull's simple model (Ho-Lee, Technical Note 1), with continuously compounded rates:
$$\boxed{c = \tfrac{1}{2}\sigma^2 T_1 T_2}$$
where $\sigma$ is the annual standard deviation of changes in the short rate, $T_1$ is the futures maturity, and $T_2 = T_1 + 0.25$ is the end of the underlying rate's period.

#### Source 1: Daily Settlement (applies to both Eurodollar and SOFR futures)

Compare **Trader A** (futures, settled daily) and **Trader B** (FRA/forward, settled at the end). Both **gain when rates rise** (e.g., the short in Example 6.3).
- Rates **rise** ⟹ A gains immediately and reinvests the gain at the new, **higher** rates.
- Rates **fall** ⟹ A loses immediately but finances the loss at the new, **lower** rates.
- So A tends to have more cash in the margin account when rates are high, and the daily settlement systematically **favours A**. This is a positive correlation between the margin balance and the reinvestment rate.
- To compensate, B's forward must be more attractive. B profits when rates exceed the contract rate, so a more attractive contract has a **lower** rate: forward rate < futures rate ⟹ $c > 0$.

The same logic holds from the other side: a trader who is long futures (loses when rates rise) is systematically disadvantaged, so the futures price $100 - R_{fut}$ must be *lower* (i.e., $R_{fut}$ higher) to induce them to hold it.

#### Source 2: Settlement Timing (Eurodollar only)

- A Eurodollar futures settles at $T_1$ (start of the period). An FRA effectively settles at $T_2$ (or at $T_1$ as the PV of the $T_2$ amount, as in Hull's footnote 3).
- Trader B (gains when rates rise) receives the payoff only at $T_2$, so its value today is the payoff discounted from $T_2$. When rates turn out **high**, B has a gain, but discounting at the now-high rate shrinks it **a lot**. When rates turn out **low**, B has a loss, but discounting at the now-low rate shrinks it **only a little**. So the delay cuts B's gains more than B's losses, while Trader A (futures, settled at $T_1$) avoids this. Like daily settlement, the timing difference **favours Trader A** ⟹ forward rate < futures rate.
- Formally, the FRA payoff $	au(R - K)$ paid at $T_2$ is worth $	au(R-K)/(1+	au R)$ at $T_1$. That is a **concave** function of $R$, while the futures payoff at $T_1$ is **linear** in $R$. By Jensen's inequality the linear contract needs a higher fair rate.

**c increases** with (i) contract maturity $T_1$ (approximately quadratically) and (ii) interest-rate volatility $\sigma$ (quadratically).

#### Numerical Illustration ($\sigma = 1.2\%$, Ho-Lee)

| $T_1$ (yrs) | $c = \tfrac12\sigma^2 T_1 (T_1+0.25)$ |
|---|---|
| 1 | 0.90 bp |
| 2 | 3.24 bp |
| 5 | 18.90 bp |
| 8 | **47.52 bp** |
| 10 | 73.80 bp |

At short maturities the adjustment is negligible. At 8–10 years it is tens of basis points, which matters for swap curve construction (Chapter 7). Under Hull-White (mean reversion $a$), the adjustment is smaller (see §7.1.4).

### 4.4 Using Eurodollar / SOFR Futures to Extend the Zero Curve

From Equation (4.5), with continuously compounded rates, the forward rate for $[T_1, T_2]$ is:
$$R_F = \frac{R_2 T_2 - R_1 T_1}{T_2 - T_1}$$
Rearranging gives the **bootstrap equation**:
$$\boxed{R_2 = \frac{R_F (T_2 - T_1) + R_1 T_1}{T_2}} \tag{6.2}$$

**Procedure:**
1. Futures quote $Q$ ⟹ futures rate $100 - Q$ (Act/360, quarterly compounding).
2. Subtract the convexity adjustment ⟹ forward rate.
3. Convert to continuous compounding on an Act/365 basis.
4. Apply (6.2) recursively.

```mermaid
flowchart LR
    Q["Futures quote Q"] --> R["Futures rate 100−Q<br/>Act/360, quarterly"]
    R --> C["minus convexity c<br/>= forward rate"]
    C --> K["convert to continuous,<br/>Act/365"]
    K --> B["R2 = (RF·(T2−T1) + R1·T1) / T2"]
    B --> Z["next zero rate;<br/>repeat with next contract"]
```

#### Example 6.4 — Extending the LIBOR Zero Curve

- 300-day zero rate = **2.80%** (continuous; interpolated between 6M and 12M).
- Forwards (continuous, already convexity-adjusted): 3.30% for the period starting at day 300, 3.50% from day 391, 3.60% from day 489.

**Step 1 (391-day rate):**
$$R_{391} = \frac{0.033\times 91 + 0.028\times 300}{391} = \frac{3.003 + 8.400}{391} = \mathbf{0.029164} \;(2.916\%)$$

**Step 2 (489-day rate):**
$$R_{489} = \frac{0.035\times 98 + 0.029164\times 391}{489} = \frac{3.430 + 11.403}{489} = \mathbf{0.030333} \;(3.033\%)$$

Step 3 would use 3.60% to extend to about 580 days, and so on.

> **Subtlety:** the futures rate refers to a 90-day period, but it is assumed to apply to the **91 or 98 days between contract maturities** so the bootstrap leaves no gaps.

#### Example 6.5 — Short-End SOFR Rates (Partially Observed Period)

It is October. The current (Sept–Dec) 3-month SOFR contract has 2 months left. Compounded SOFR already observed (1 month) = **2%**; the futures implies **2.5%** for the whole 3 months (all rates continuous). The 2-month zero rate $R$ solves:
$$0.02\times\frac{1}{12} + R\times\frac{2}{12} = 0.025\times\frac{3}{12} \;\Rightarrow\; R = \frac{0.075 - 0.02}{2} = \mathbf{2.75\%}$$

Then the Dec–Mar contract plus (6.2) gives the 5-month rate, the Mar–Jun contract the 8-month rate, and so on.

---

## 5. Section 6.4 — Duration-Based Hedging Strategies Using Futures

### 5.1 Definitions

| Symbol | Meaning |
|---|---|
| $V_F$ | Contract price of **one** futures contract (quote × contract size / 100) |
| $D_F$ | Duration of the asset **underlying** the futures at the **maturity of the futures** |
| $P$ | **Forward** value of the hedged portfolio at the hedge maturity (in practice, ≈ today's value) |
| $D_P$ | Duration of the portfolio at the **hedge maturity** |
| $\Delta y$ | Change in the (forward) yield, assumed equal for all maturities |

### 5.2 Derivation of the Duration-Based Hedge Ratio

From Chapter 4, $\Delta B \approx -B\,D\,\Delta y$ (with modified duration, or Macaulay duration under continuous compounding).

**Portfolio:** $\Delta P \approx -P\,D_P\,\Delta y$

**One futures contract:** the futures price tracks the forward price of the underlying (the CTD), and that forward price responds to $\Delta y$ through the underlying's duration *as of futures maturity*:
$$\Delta V_F \approx -V_F\,D_F\,\Delta y$$

**Hedged position** (long portfolio, $N$ futures short):
$$\Delta\Pi = \Delta P - N\,\Delta V_F \approx -P D_P\Delta y + N V_F D_F \Delta y$$

Set $\Delta\Pi = 0$ for all small $\Delta y$:
$$\boxed{N^* = \frac{P\,D_P}{V_F\,D_F}} \tag{6.3}$$

Hull calls this the **duration-based hedge ratio** or **price sensitivity hedge ratio**.

#### Why $D_F$ Is the CTD's Duration at Futures Maturity $T$
1. At maturity the futures price converges to $P_{\text{CTD}}(T)/\text{CF}$: the long effectively receives the CTD at time $T$.
2. Before $T$, $F \approx [\text{forward clean price of CTD for delivery at }T]/\text{CF}$.
3. A forward bond price is the value at $T$ of the bond's cash flows **after** $T$, so its yield sensitivity is the duration of those post-$T$ cash flows measured from $T$. That is "the CTD's duration at futures maturity", not its duration today.
4. The CF scales $V_F$ and the dollar sensitivity equally, so it cancels in the *percentage* duration $D_F$ (but see the DV01 version in §7.4, where the CF appears explicitly).

#### Direction Rules
- Loses if rates **rise** (long bonds, future borrower, issuer of CP) ⟹ **short** futures.
- Loses if rates **fall** (future investor, someone with a fixed liability) ⟹ **long** futures.
- Choose a contract whose underlying duration is **close to** $D_P$: Eurodollar/SOFR futures for short-term exposures; T-note, T-bond and Ultra futures for long-term ones.

### 5.3 Example 6.6 — Hedging a \$10M Bond Portfolio

**Data (August 2):** portfolio \$10,000,000; $D_P = 6.80$ years (in 3 months); December T-bond futures 93-02 = 93.0625 ⟹ $V_F = \$93{,}062.50$; CTD = 20-year 12% bond, yield 8.80%, $D_F = 9.20$ years at futures maturity.

$$N^* = \frac{10{,}000{,}000\times 6.80}{93{,}062.50\times 9.20} = \frac{68{,}000{,}000}{856{,}175} = \mathbf{79.42}$$

⟹ **Short 79 contracts.**

**Sanity check:** a 10 bp parallel rise costs the portfolio ≈ $10\text{M}\times 6.8\times 0.001 = \$68{,}000$; 79 short contracts gain ≈ $79\times 93{,}062.5\times 9.2\times 0.001 = \$67{,}637$. ✔

### 5.4 Critical Limitations

| Limitation | Mechanism | Consequence |
|---|---|---|
| **Parallel-shift assumption** | (6.3) assumes the same $\Delta y$ for all maturities | Steepening, flattening and twists break the hedge (Q6.13, Q6.24b) |
| **Short rates more volatile than long rates** | $\sigma(\Delta y_{\text{short}}) > \sigma(\Delta y_{\text{long}})$, correlation < 1 | Duration mismatch between hedge and portfolio produces systematic over- or under-hedging |
| **CTD switching risk** | Rate moves change which bond is CTD ⟹ $D_F$ jumps | The hedge must be rebalanced; performance is worse than planned (Q6.24a) |
| **Basis risk** | Portfolio bonds (corporates, mortgages) ≠ Treasuries; spreads move | Residual P&L even under parallel Treasury shifts |
| **Large rate moves** | Duration is first-order; convexity is ignored | Hedge error ∝ $(\Delta y)^2$ |
| **Duration drift** | $D_P$ and $D_F$ change with time and yields | Periodic rebalancing is required |
| **Embedded delivery options** | Futures duration is *not* exactly CTD duration; the option makes futures price behaviour negatively convex | Effective (option-adjusted) futures duration differs from $D_{\text{CTD}}$ |

---

## 6. Section 6.5 — Hedging Portfolios of Assets and Liabilities

### 6.1 Duration Matching (Portfolio Immunization)

A financial institution treats liabilities as **short bond positions** and sets
$$\boxed{D_A\,V_A = D_L\,V_L} \quad(\text{dollar-duration matching})$$
so that a small parallel shift leaves the economic value of equity unchanged:
$$\Delta E = \Delta V_A - \Delta V_L \approx -(D_A V_A - D_L V_L)\,\Delta y = 0$$

> **Subtle point:** Matching *durations* ($D_A = D_L$) immunizes equity value only if $V_A = V_L$. Because banks have $V_A > V_L$ (equity cushion), immunizing **equity value** requires $D_A V_A = D_L V_L$, i.e. $D_A = D_L\cdot V_L/V_A < D_L$. The **duration gap** is $D_{\text{gap}} = D_A - \frac{V_L}{V_A}D_L$, and $\Delta E \approx -D_{\text{gap}}\,V_A\,\Delta y$.

**Using futures to close the gap:**
$$N^* = \frac{D_A V_A - D_L V_L}{V_F D_F} \qquad (\text{short if positive})$$

### 6.2 Weakness: Non-Parallel Shifts
- Short-term rates are usually **more volatile** than long-term rates and are imperfectly correlated with them. Sometimes they move in **opposite directions**.
- Duration matching is therefore only a **first step**.

### 6.3 Business Snapshot 6.3 — Asset-Liability Management by Banks

- **ALM committees** monitor interest rate exposure closely.
- **GAP management:**
  1. Divide the zero-coupon curve into **buckets** (0–1 month, 1–3 months, 3–6 months, …).
  2. Shift the zero rates in **one bucket** while holding the others fixed.
  3. Measure the change in portfolio value bucket by bucket.
  4. If there is a mismatch, take corrective action by changing deposit and lending rates (Section 4.12) or by using **swaps, FRAs, bond futures, Eurodollar/SOFR futures** and other derivatives.

```
 Bucket:      0-1m  1-3m  3-6m  6-12m  1-2y  2-5y  5-10y  10y+
 Δvalue/bp:   +2k   +5k   -1k   -8k    -20k  -45k  -30k   -5k   (illustrative)
                                         ^^^^^^^^^^^^^^^
                       Large negative exposure 1-10y -> short note futures / pay-fixed swaps
```

### 6.4 Economic Value vs. Net Interest Income (NII) Sensitivity

| Perspective | Question asked | Tool | Horizon |
|---|---|---|---|
| **Economic value of equity (EVE)** | How does the PV of assets minus liabilities change for a rate shock? | Duration gap, key-rate / bucket DV01 | Full life of positions |
| **Net interest income (NII) / repricing gap** | How do earnings over the next 12 months change? | Repricing gap = rate-sensitive assets − rate-sensitive liabilities per period | Short (1–3 yrs) |

A bank can be **EVE-immunized yet NII-exposed** (or the reverse). Example: funding long fixed-rate mortgages with short deposits gives positive NII today but large negative EVE sensitivity, the classic savings-and-loan crisis of the 1980s (and SVB in 2023). Regulators (Basel IRRBB) require monitoring **both**.

---

## 7. Advanced Quantitative & Practitioner Extensions

### 7.1 Formal Proof of the Eurodollar / SOFR Convexity Adjustment

#### 7.1.1 Setup: Ho-Lee Model in the Heath-Jarrow-Morton (HJM) Framework

Under the risk-neutral measure $Q$ (money-market account numeraire), Ho-Lee short-rate dynamics are
$$dr = \theta(t)\,dt + \sigma\,dW_t .$$
Zero-coupon bond volatility is $\sigma(T-t)$, and the HJM no-arbitrage drift gives instantaneous forward rates
$$df(t,u) = \sigma^2 (u - t)\,dt + \sigma\,dW_t \qquad\Longrightarrow\qquad f(t,u) = f(0,u) + \sigma^2\!\left(ut - \tfrac{t^2}{2}\right) + \sigma W_t .$$

**Key fact about futures prices:** a futures contract that is marked to market continuously, with final settlement $X_T$, has futures price $E^Q[X_T]$ (the risk-neutral expectation, *not* the $T$-forward measure expectation). This is the formal statement of the "daily settlement" argument in §4.3.

Define the **forward rate** (continuous) for $[T_1, T_2]$, $\tau = T_2 - T_1$:
$$F(t) = \frac{1}{\tau}\int_{T_1}^{T_2} f(t,u)\,du .$$
This is the rate an FRA (paid at $T_2$) locks in, and it is a martingale under the $T_2$-forward measure. Under $Q$ it drifts upward.

#### 7.1.2 Eurodollar Futures (rate fixed at $T_1$, settled at $T_1$)

The final settlement rate is $F(T_1) = R(T_1, T_2)$. Hence
$$\text{Futures rate} = E^Q[F(T_1)] = F(0) + \frac{1}{\tau}\int_{0}^{T_1}\!\!\int_{T_1}^{T_2}\sigma^2(u-t)\,du\,dt .$$
Inner integral: $\int_{T_1}^{T_2}(u - t)\,du = \frac{T_2^2 - T_1^2}{2} - t\tau$. Then
$$\frac{\sigma^2}{\tau}\int_0^{T_1}\left[\frac{(T_2-T_1)(T_2+T_1)}{2} - t\tau\right]dt = \sigma^2\left[\frac{T_1(T_1+T_2)}{2} - \frac{T_1^2}{2}\right] = \frac{\sigma^2 T_1 T_2}{2}.$$

$$\boxed{\text{Futures rate} - \text{Forward rate} = \tfrac{1}{2}\sigma^2 T_1 T_2 \qquad (\text{Eurodollar, Ho-Lee})}$$

Both of Hull's sources sit inside this one expectation. The $Q$-drift $\sigma^2(u-t)$ is the covariance between the forward rate and the discount bond, which captures daily settlement. Comparing a $T_1$-settled futures with a $T_2$-paid FRA brings in the settlement timing. A rough decomposition is
$$\tfrac12\sigma^2T_1T_2 = \underbrace{\tfrac12\sigma^2 T_1^2}_{\text{grows with time to fixing}} + \underbrace{\tfrac12\sigma^2T_1\tau}_{\text{payment lag }\tau}.$$

#### 7.1.3 Three-Month SOFR Futures (compounded *over* $[T_1, T_2]$, settled at $T_2$)

Final settlement (continuous-rate version) is the average overnight rate:
$$R_{\text{SOFR}} = \frac{1}{\tau}\int_{T_1}^{T_2} r(u)\,du,\qquad r(u) = f(u,u).$$
Using $E^Q[f(u,u)] = f(0,u) + \sigma^2\int_0^u (u-t)\,dt = f(0,u) + \tfrac12\sigma^2u^2$:
$$\text{Futures rate} = F(0) + \frac{\sigma^2}{2\tau}\int_{T_1}^{T_2}u^2\,du = F(0) + \frac{\sigma^2 (T_2^3 - T_1^3)}{6\tau}.$$

$$\boxed{c_{\text{SOFR}} = \frac{\sigma^2\,(T_1^2 + T_1T_2 + T_2^2)}{6}}$$

Comparison with the Eurodollar result for the **same accrual period**:
$$c_{\text{SOFR}} - c_{\text{ED}} = \frac{\sigma^2}{6}\left(T_1^2 + T_1T_2 + T_2^2 - 3T_1T_2\right) = \frac{\sigma^2 (T_2 - T_1)^2}{6} = \frac{\sigma^2\tau^2}{6} \;\geq 0 .$$

#### 7.1.4 Is the SOFR Convexity Adjustment "Smaller"? An Important Correction

Your brief asked why the convexity adjustment is *smaller* for 3-month SOFR futures. That is **true only under one specific comparison**, so the claim needs care:

| Comparison | Ho-Lee result | Verdict |
|---|---|---|
| SOFR futures vs. Eurodollar futures on the **same accrual period** $[T_1,T_2]$ | $c_{\text{SOFR}} = c_{\text{ED}} + \sigma^2\tau^2/6$ | SOFR is **very slightly larger** (+0.015 bp for $\sigma=1.2\%$, $\tau = 0.25$), so in practice they are essentially **equal** |
| SOFR futures vs. a Eurodollar contract **settling on the same date** $T_2$ (accrual $[T_2, T_2+\tau]$) | $\tfrac{\sigma^2}{6}(T_1^2+T_1T_2+T_2^2) < \tfrac12\sigma^2 T_2(T_2+\tau)$ | SOFR is **smaller** |
| SOFR futures vs. an **average-rate** view of the payment lag | The SOFR rate is paid at $T_2$, the end of its accrual period, so the separate "settle at $T_1$, pay at $T_2$" mismatch does **not** exist | The timing source is removed, **but** it is replaced by extra rate uncertainty during $[T_1,T_2]$ |

**Why the two effects nearly cancel.** The Eurodollar rate is known at $T_1$ (its variance under Ho-Lee is $\sigma^2T_1$), but it settles early. The SOFR average is still random during $[T_1,T_2]$ (variance $\sigma^2(T_1 + \tau/3)$), but it settles when the interest is paid. The additional variance raises the adjustment by exactly the amount the timing match lowers it, plus a tiny $\sigma^2\tau^2/6$.

**Numerical verification** ($\sigma = 1.2\%$; Python closed form; Monte Carlo with 2M antithetic paths, 25 steps, at $T_1 = 5$ reproduced 18.900 bp and 18.915 bp):

| $T_1$ | $c_{\text{ED}}$ | $c_{\text{SOFR}}$ | Difference | ED contract settling at $T_2$ |
|---|---|---|---|---|
| 1 | 0.900 bp | 0.915 bp | 0.015 bp | 1.350 bp |
| 2 | 3.240 bp | 3.255 bp | 0.015 bp | 4.050 bp |
| 5 | 18.900 bp | 18.915 bp | 0.015 bp | 20.790 bp |
| 8 | 47.520 bp | 47.535 bp | 0.015 bp | 50.490 bp |
| 10 | 73.800 bp | 73.815 bp | 0.015 bp | 77.490 bp |

> **Practitioner takeaway:** For pricing, use $\approx \tfrac12\sigma^2T_1T_2$ for both contract types. Within the reference period the SOFR adjustment decays smoothly as rates are fixed. That is the real practical difference: SOFR has *no jump* at $T_1$ and retains a small adjustment until $T_2$. (Henrard, 2018, gives the full Hull-White SOFR treatment; Hull's Technical Note 1 gives the Eurodollar treatment.)

#### 7.1.5 Hull-White Extension (mean reversion $a$)

With $dr = [\theta(t) - ar]\,dt + \sigma\,dW$ and $B(t,T) = \frac{1 - e^{-a(T-t)}}{a}$, Hull's formula for Eurodollar futures is
$$c = \frac{B(T_1,T_2)}{T_2 - T_1}\Big[B(T_1,T_2)\left(1 - e^{-2aT_1}\right) + 2a\,B(0,T_1)^2\Big]\frac{\sigma^2}{4a}.$$
**Limit check** ($a\to 0$): $B(T_1,T_2)\to\tau$, $B(0,T_1)\to T_1$, $1 - e^{-2aT_1}\to 2aT_1$, so $c\to \frac{\sigma^2}{4a}\left[2a\tau T_1 + 2aT_1^2\right] = \tfrac12\sigma^2T_1T_2$. ✔

| $T_1$ | $a = 0$ (Ho-Lee) | $a = 0.03$ | $a = 0.10$ |
|---|---|---|---|
| 1 | 0.900 bp | 0.870 bp | 0.803 bp |
| 2 | 3.240 bp | 3.040 bp | 2.626 bp |
| 5 | 18.900 bp | 16.235 bp | 11.564 bp |
| 8 | 47.520 bp | 37.421 bp | 22.263 bp |

Mean reversion damps long-horizon rate variance, so the adjustment grows more slowly than $T_1^2$.

---

### 7.2 Treasury Bond Futures Basis: Gross Basis, Carry, Net Basis & Implied Repo

#### 7.2.1 Definitions

$$\textbf{Gross basis} = P_{\text{clean}} - F\times\text{CF}$$

$$\textbf{Carry} = \underbrace{\text{Coupon income accrued to delivery}}_{\text{income}} - \underbrace{\text{Financing (repo) cost of the dirty price}}_{\text{cost}} \;=\; P_{\text{clean}} - P^{\text{fwd}}_{\text{clean}}(T)$$

$$\textbf{Net basis (BNOC, "basis net of carry")} = \text{Gross basis} - \text{Carry} = P^{\text{fwd}}_{\text{clean}}(T) - F\times\text{CF}$$

where the forward clean price is exactly Hull's numerator:
$$P^{\text{fwd}}_{\text{clean}}(T) = (S_0 - I)e^{rT} - \text{AI}_T .$$

**Implied repo rate (IRR):** the financing rate $y$ at which cash-and-carry exactly breaks even, i.e. buy the bond, deliver it into the futures, and finance at $y$:
$$S_0 = I(y) + (F\times\text{CF} + \text{AI}_T)\,e^{-yT}, \qquad I(y) = \sum_{\text{coupons } t_i < T} c_i e^{-y t_i}.$$
A simple-interest (money-market) version, common on trading desks, is
$$\text{IRR} = \frac{(F\times\text{CF} + \text{AI}_T + C) - S_0}{S_0\,\frac{d}{360} - C\,\frac{d_2}{360}}$$
where $C$ is the interim coupon and $d_2$ the days from that coupon to delivery.

**The CTD is (approximately) the bond with the highest IRR**, equivalently the lowest net basis. This is more precise than Hull's "Quote − $F\times$CF" rule, which ignores carry differences across bonds.

#### 7.2.2 Worked Example (using Example 6.2's bond)

Data: $P_{\text{clean}} = 115$, CF = 1.6, $S_0 = 116.978$, $r = 10\%$, $P^{\text{fwd}}_{\text{clean}} = 114.8585$.

| Quantity | $F = 71.7866$ (theoretical) | $F = 71.50$ (market, below theory) |
|---|---|---|
| $F\times\text{CF}$ | 114.8585 | 114.4000 |
| Gross basis | 0.1415 | 0.6000 |
| Carry $= 115 - 114.8585$ | 0.1415 | 0.1415 |
| **Net basis** (forward value) | **0.0000** | **0.4585** |
| Net basis (PV at 10%) | 0.0000 | 0.4258 |
| **Implied repo rate** | **10.000%** | **9.493%** |

Carry is **positive** (0.1415) because the 12% coupon yield on the bond exceeds the 10% financing rate.

**Interpretation:**
- At Hull's theoretical price, net basis = 0 and IRR = repo. There is no option value, as Hull's model assumes.
- In practice $F$ trades **below** theory. The IRR falls **below** repo, and a buyer of the basis (long bond, short futures) earns less than the repo rate. The shortfall is exactly what is paid for being **long the delivery options**:
$$\boxed{\text{Net basis (BNOC)} \approx \text{Market value of the short's delivery options (quality + timing + wild card + end-of-month)}}$$

#### 7.2.3 T-Bond Futures as "Forward Minus a Switching Option"

$$F\times\text{CF}_{\text{CTD}} = P^{\text{fwd}}_{\text{clean,CTD}}(T) - \text{BNOC}$$

More generally the futures is a **forward on the minimum** of CF-adjusted forward prices across the basket:
$$F_T = \min_{i}\frac{P_i(T)}{\text{CF}_i} \quad\Longrightarrow\quad F_0 \approx E\!\left[\min_i \frac{P_i(T)}{\text{CF}_i}\right] \le \min_i \frac{P^{\text{fwd}}_i}{\text{CF}_i}.$$
The gap (by Jensen's inequality, since min is concave) is the **switching option**, a multi-asset "exchange" option that is most valuable when (i) yields are near 6% (the CTD is ambiguous), (ii) volatility is high, and (iii) the curve could twist.

**Trading implications:**
- **Long the basis** (buy bond, sell futures × CF): earns carry, pays the net basis, and is *long* the delivery options. It profits if a CTD switch or a vol spike occurs.
- **Short the basis**: earns the option premium, like selling volatility.
- Basis traders target bonds whose **IRR is close to the general collateral (GC) repo rate**.

---

### 7.3 Exact 30/360 Rules & Treasury-vs-Corporate Accrual Nuances

Let dates be $(Y_1, M_1, D_1)$ and $(Y_2, M_2, D_2)$. All 30/360 variants use
$$\text{Days} = 360(Y_2 - Y_1) + 30(M_2 - M_1) + (D_2 - D_1)$$
after adjusting $D_1, D_2$:

| Variant | $D_1$ adjustment | $D_2$ adjustment | Typical use |
|---|---|---|---|
| **30/360 U.S. Bond Basis (ISDA "30/360")** | If $D_1 = 31$ → 30 | If $D_2 = 31$ **and** $D_1 \ge 30$ → 30 | U.S. corporates & munis (the rule Hull uses) |
| **30/360 U.S. (SIA, with end-of-Feb rule)** | If $D_1$ is the last day of Feb → 30; if $D_1 = 31$ → 30 | If $D_2$ last day of Feb **and** $D_1$ last day of Feb → 30; if $D_2 = 31$ and $D_1 \ge 30$ → 30 | U.S. agency/MBS, some corporates |
| **30E/360 (Eurobond basis)** | If $D_1 = 31$ → 30 | If $D_2 = 31$ → 30 (unconditionally) | Eurobonds |
| **30E/360 ISDA** | If $D_1 = 31$ **or** last day of Feb → 30 | If $D_2 = 31$, or last day of Feb (unless the maturity date) → 30 | Euro swaps |

**Applying the rules to the textbook cases (Python-verified):**

| Period | Actual | 30/360 Bond Basis | 30/360 SIA (EOM) | 30E/360 | 30E/360 ISDA |
|---|---|---|---|---|---|
| Feb 28 → Mar 1, 2018 (BS 6.1) | **1** | **3** | 1 | 3 | 1 |
| Oct 30 → Nov 1, 2022 (Q6.17) | **2** | **1** | 1 | 1 | 1 |
| Mar 1 → Jul 3, 2018 (text) | 124 | 122 | 122 | 122 | 122 |
| Jul 7 → Aug 8, 2017 (Q6.1) | 32 | 31 | 31 | 31 | 31 |
| Jan 27 → Apr 7, 2022 (Q6.20) | 70 | 70 | 70 | 70 | 70 |

**Explanations:**
- **Feb 28 → Mar 1:** Bond Basis treats February as 30 days, giving 3 days. The EOM rule moves Feb 28 (the last day of February in 2018) to "Feb 30", so only 1 day counts. Hull's Business Snapshot 6.1 implicitly uses the plain Bond Basis rule. **Under the SIA rule the corporate advantage disappears.**
- **Oct 30 → Nov 1:** October 31 is "collapsed" into October 30, so 30/360 counts only **1** day versus **2** actual days. The Treasury holder earns roughly **twice** the accrued interest.
- **Per-day accrual also differs:** Treasuries accrue $\frac{c/2}{N_{\text{actual}}}$ per day with $N_{\text{actual}} \in\{181,\dots,184\}$; corporates accrue $\frac{c/2}{180}$ per 30/360 day. Over a full coupon period both give exactly $c/2$. Only the *split* between buyer and seller differs.

> **Rule of thumb:** 30/360 accrues *faster* than actual across short months (late February) and *slower* across 31st days (Jan 31, Mar 31, May 31, Jul 31, Aug 31, Oct 31, Dec 31).

---

### 7.4 DV01 / PVBP Hedging vs. Duration Hedging; Key-Rate & PCA Hedging

#### 7.4.1 DV01-Based Hedge Ratio

**DV01** (dollar value of a basis point, PVBP) $= -\dfrac{\partial V}{\partial y}\times 0.0001 \approx V\times D_{\text{mod}}\times 0.0001$.

Because $F \approx P^{\text{fwd}}_{\text{CTD}}/\text{CF}$:
$$\text{DV01}_{\text{futures}} \approx \frac{\text{DV01}_{\text{CTD}}}{\text{CF}} \qquad\Longrightarrow\qquad \boxed{N^* = \frac{\text{DV01}_P}{\text{DV01}_{\text{CTD}}/\text{CF}} = \frac{\text{DV01}_P \times \text{CF}}{\text{DV01}_{\text{CTD}}}}$$

**Equivalence with (6.3):** $\text{DV01}_P = P D_P\times 10^{-4}$ and $\text{DV01}_F = V_F D_F\times 10^{-4}$, so the ratios are identical when durations are measured consistently (modified duration and the same yield basis). The DV01 form is preferred on desks because (i) DV01s add across positions, (ii) the CF appears explicitly, and (iii) it extends directly to key rates.

**Worked example (self-consistent numbers, Python-verified):**
- CTD: 4% coupon, 18 years, yield 4.50% (s.a.) ⟹ price **93.8763**, Macaulay duration 12.814, modified duration **12.532**.
- $\text{DV01}_{\text{CTD}}$ per \$100,000 face $= 93.8763\times 1000\times 12.532\times 10^{-4} = \mathbf{\$117.65}$.
- CF (4% coupon, 18 years, at 6%) $= \mathbf{0.7817}$ ⟹ futures ≈ $93.876/0.7817 = 120.10$ (ignoring carry).
- $\text{DV01}_{\text{fut}} = 117.65/0.7817 = \mathbf{\$150.50}$ per contract.
- Portfolio: \$10M, modified duration 6.8 ⟹ $\text{DV01}_P = 10^7\times 6.8\times 10^{-4} = \mathbf{\$6{,}800}$.
- $N^* = 6{,}800/150.50 = \mathbf{45.18}$ ⟹ **short 45**. The duration formula with $V_F = \$120{,}096$ and $D_F = 12.532$ gives the same 45.18. ✔

> **Why low CF raises futures DV01:** with yields below 6%, low-coupon CTDs have CF < 1, so each futures contract controls $1/\text{CF} > 1$ units of CTD price sensitivity.

#### 7.4.2 Key-Rate Hedging with 2Y/5Y/10Y/30Y Futures

Instead of one $\Delta y$, measure portfolio sensitivity to each **key rate** (2, 5, 10, 30 years), holding the others fixed (Business Snapshot 6.3's buckets, applied to the Treasury curve). If each futures loads mainly on its own key rate (a diagonal approximation), then
$$N_k = \frac{\text{KRDV01}_{P,k}}{\text{DV01}_{F,k}}.$$

*Illustrative numbers:*

| Key rate | Portfolio KRDV01 (\$/bp) | Hedge contract | Futures DV01 (\$/bp) | Contracts to short |
|---|---|---|---|---|
| 2Y | 1,500 | 2-Yr Note (TU, \$200k) | 38 | **39.5** |
| 5Y | 4,200 | 5-Yr Note (FV) | 48 | **87.5** |
| 10Y | 6,800 | 10-Yr Note (TY) | 72 | **94.4** |
| 30Y | 3,500 | T-Bond (US) | 190 | **18.4** |
| **Total** | **16,000** | | | |

A single-duration hedge would neutralize the **\$16,000/bp total** but leave the portfolio exposed to steepeners and flatteners. The key-rate hedge neutralizes each bucket.

#### 7.4.3 PCA (Principal Components) Hedging

Empirically, about 95–99% of yield curve variance is explained by three factors: **level**, **slope**, and **curvature**. Let $L_{jk}$ be the bp move of key rate $k$ for a one-standard-deviation move in factor $j$. With three hedge instruments, solve the $3\times3$ system
$$\sum_{m} N_m\,\underbrace{\Big(\sum_k L_{jk}\,\text{DV01}_{m,k}\Big)}_{H_{jm}} = \underbrace{\sum_k L_{jk}\,\text{KRDV01}_{P,k}}_{\text{portfolio factor exposure}_j},\qquad j = 1,2,3 .$$

*Illustrative loadings* (bp per 1-sd move at 2Y/5Y/10Y/30Y): level $(1.0, 1.0, 0.95, 0.85)$, slope $(-1.0, -0.4, 0.3, 0.8)$, curvature $(0.5, -0.4, -0.5, 0.4)$.
- Portfolio factor exposures: level **\$15,135**, slope **\$1,660**, curvature **−\$2,930** per 1-sd.
- Solving with TU, TY and US futures gives: **short 84.3 TU, 148.8 TY, 10.9 US**. The portfolio is then immune to all three factors without a 5-year contract.

**Link to Q6.24(b):** a duration hedge of a 4-year portfolio using 9-year-duration futures is **short slope**: it loses when short and medium rates rise more than long rates (a bear flattener). A PCA hedge would combine TU/FV with US/TY to neutralize slope.

---

### 7.5 Creating Synthetic Cross-Currency Rate Futures (Link to Q6.23)

**Goal:** lock in a **CAD** rate for $[T_1, T_2]$ using **USD** Eurodollar/SOFR futures plus FX forwards.

**Covered interest parity over the forward period.** Let $F_1, F_2$ be today's forward FX rates (CAD per USD) for $T_1$ and $T_2$, and $R_{\$}$ the USD rate locked by futures for $\tau = T_2 - T_1$:
$$\boxed{1 + R_{\text{CAD}}\,\tau = \frac{F_2}{F_1}\left(1 + R_{\$}\,\tau\right)}$$

**Replication (to lock in CAD lending on X CAD at $T_1$):**
1. Forward-sell X CAD for USD at $T_1$ at $F_1$: receive $X/F_1$ USD.
2. Go **long** $X/(F_1\times 10^6)$ Eurodollar/SOFR futures to lock the USD lending rate $R_{\$}$ on $X/F_1$.
3. Forward-sell the USD proceeds $\frac{X}{F_1}(1 + R_{\$}\tau)$ for CAD at $T_2$ at $F_2$.
4. CAD received at $T_2$: $X\frac{F_2}{F_1}(1+R_{\$}\tau)$, a locked-in CAD rate.

(To lock in CAD *borrowing*, reverse every leg and **short** the futures.)

**Numerical example (Python-verified):** $F_1 = 1.3500$, $F_2 = 1.3520$ CAD/USD, USD futures at 97.00 ⟹ $R_{\$} = 3\%$, $\tau = 0.25$:
$$R_{\text{CAD}} = \frac{\frac{1.3520}{1.3500}(1.0075) - 1}{0.25} = \mathbf{3.597\%}$$
For CAD 10M notional: USD notional $= 10{,}000{,}000/1.35 = \$7.407$M ⟹ about **7.4 Eurodollar/SOFR contracts**.

**Caveats:** (i) futures are marked to market (Hull's assumption that futures = forwards); (ii) the USD interest amount is only known once the hedge is locked, so the size of the $T_2$ FX forward is set using the locked rate; (iii) cross-currency basis (deviations from CIP since 2008) creates a spread between synthetic and actual CAD rates (CORRA futures now trade directly).

---

## 8. Complete Worked Solutions to All Practice Questions (6.1–6.24)

> All day counts were computed with Python `datetime`; all arithmetic was verified to at least 4 decimal places.

### Question 6.1
**A U.S. Treasury bond pays a 7% coupon on January 7 and July 7. How much interest accrues per \$100 of principal between July 7, 2017, and August 8, 2017? How would the answer differ for a corporate bond?**

**Treasury (Actual/Actual):**
- Actual days Jul 7 → Aug 8, 2017 = 24 (rest of July) + 8 = **32**.
- Reference period Jul 7, 2017 → Jan 7, 2018 = **184** days.
- Semiannual coupon = \$3.50.
$$\text{AI} = \frac{32}{184}\times 3.50 = \mathbf{\$0.6087}$$

**Corporate (30/360):**
- Days $= 30\times(8-7) + (8-7) = \mathbf{31}$; reference period 180.
$$\text{AI} = \frac{31}{180}\times 3.50 = \mathbf{\$0.6028}$$

The corporate bond accrues slightly less (31 "days" of 180 versus 32 actual days of 184).

---

### Question 6.2
**It is January 9, 2018. A Treasury bond with a 6% coupon maturing October 12, 2030, is quoted at 102-07. What is the cash price?**

1. Quote $= 102 + 7/32 = 102.21875$.
2. Coupon dates: April 12 and October 12. Last coupon **Oct 12, 2017**; next **Apr 12, 2018**.
3. Days Oct 12, 2017 → Jan 9, 2018 = **89**; Oct 12 → Apr 12 = **182**.
4. AI $= \frac{89}{182}\times 3 = 1.4670$.
$$\text{Cash price} = 102.21875 + 1.4670 = \mathbf{\$103.6858}\text{ per \$100 face}$$

---

### Question 6.3
**A three-month SOFR futures price changes from 96.76 to 96.82. What is the gain or loss to a trader who is long two contracts?**

- Change $= +0.06 = +6$ bp.
- Gain $= 6\times\$25\times 2 = \mathbf{\$300}$ (a **gain**, because the long benefits when the price rises, i.e., when the implied rate falls from 3.24% to 3.18%).

---

### Question 6.4
**The 350-day LIBOR rate is 3% (continuous) and the forward rate from a Eurodollar futures maturing in 350 days is 3.2% (continuous). Estimate the 440-day zero rate.**

Equation (6.2), with $T_1 = 350$ and $T_2 = 440$ (the forward covers 90 days):
$$R_{440} = \frac{0.032\times 90 + 0.03\times 350}{440} = \frac{2.88 + 10.5}{440} = \mathbf{3.0409\%}$$

---

### Question 6.5
**January 30. Bond portfolio \$6 million; duration in 6 months 8.2 years. September T-bond futures 108-15; CTD duration in September 7.6 years. How should you hedge?**

- $F = 108 + 15/32 = 108.46875$ ⟹ $V_F = \$108{,}468.75$.
$$N^* = \frac{6{,}000{,}000\times 8.2}{108{,}468.75\times 7.6} = \frac{49{,}200{,}000}{824{,}362.5} = \mathbf{59.68}$$

⟹ **Short 60 September T-bond futures contracts** and close the position at the end of July.

---

### Question 6.6
**A 90-day Treasury bill is quoted at 10.00. What continuously compounded return (Actual/365) does an investor earn over the 90 days?**

1. Cash price $Y = 100 - 10\times\frac{90}{360} = \mathbf{97.50}$.
2. 90-day growth factor $= 100/97.5 = 1.025641$.
3. Continuously compounded annual rate (Act/365):
$$R_c = \frac{365}{90}\ln\!\left(\frac{100}{97.5}\right) = 4.0556\times 0.025318 = \mathbf{10.27\%}$$

(The simple Act/360 money-market yield is 10.40% and the annual-compounding equivalent is 10.81%. All exceed the 10% discount rate.)

---

### Question 6.7
**It is May 5, 2021. A government bond with a 12% coupon maturing July 27, 2034, is quoted at 110-17. What is the cash price?**

1. Quote $= 110 + 17/32 = 110.53125$.
2. Coupons January 27 and July 27. Last coupon **Jan 27, 2021**; next **Jul 27, 2021**.
3. Days Jan 27 → May 5 = 4 + 28 + 31 + 30 + 5 = **98**; Jan 27 → Jul 27 = **181**.
4. AI $= \frac{98}{181}\times 6 = 3.2486$.
$$\text{Cash price} = 110.53125 + 3.2486 = \mathbf{\$113.7799}$$

---

### Question 6.8
**The T-bond futures price is 101-12. Which bond is cheapest to deliver?**

$F = 101 + 12/32 = 101.375$.

| Bond | Price | Decimal | CF | $F\times\text{CF}$ | Cost = Price − $F\times$CF |
|---|---|---|---|---|---|
| 1 | 125-05 | 125.15625 | 1.2131 | 122.9780 | 2.1782 |
| 2 | 142-15 | 142.46875 | 1.3792 | 139.8164 | 2.6524 |
| 3 | 115-31 | 115.96875 | 1.1149 | 113.0230 | 2.9458 |
| 4 | 144-02 | 144.06250 | 1.4026 | 142.1886 | **1.8739** |

**Bond 4 is cheapest to deliver.**

---

### Question 6.9
**July 30, 2021. CTD = 13% coupon bond; delivery Sept 30, 2021; coupons Feb 4 and Aug 4. Flat term structure at 12% (semiannual compounding). CF = 1.5. Quoted bond price \$110. Calculate the quoted futures price.**

**Step 0: convert the rate.** $r_c = 2\ln(1.06) = \mathbf{11.6538\%}$ (continuous).

**Step 1: cash price today.**
- Last coupon Feb 4, 2021 → Jul 30 = **176** days; coupon period Feb 4 → Aug 4 = **181** days.
- AI $= \frac{176}{181}\times 6.5 = 6.3204$ ⟹ $S_0 = 110 + 6.3204 = \mathbf{116.3204}$.

**Step 2: PV of the coupon** due Aug 4 (5 days away):
$$I = 6.5\,e^{-0.116538\times 5/365} = \mathbf{6.4896}$$

**Step 3: cash futures price.** Delivery is 62 days away: $T = 62/365 = 0.16986$.
$$(116.3204 - 6.4896)\,e^{0.116538\times 0.16986} = 109.8308\times 1.019993 = \mathbf{112.0266}$$

**Step 4: accrued interest at delivery.** Aug 4 → Sep 30 = **57** days; Aug 4 → Feb 4, 2022 = **184** days.
$$\text{AI}_T = \frac{57}{184}\times 6.5 = 2.0136$$
Quoted futures on the 13% bond $= 112.0266 - 2.0136 = \mathbf{110.0130}$.

**Step 5: divide by CF.**
$$F_{\text{quoted}} = \frac{110.0130}{1.5} = \mathbf{73.34}$$

---

### Question 6.10
**What complications arise for an arbitrageur from the short's right to deliver any bond with 15–25 years to maturity?**

1. **Unknown underlying:** the cash-and-carry arbitrage $F_0 = (S_0 - I)e^{rT}$ needs a specific bond, but the CTD is not known for certain until delivery. A trader who is **long futures and short a bond** may find a different bond is delivered, leaving a mismatched position.
2. **CTD can switch:** if yields move through 6% or the curve's slope changes, the CTD may change, so a cash-and-carry built on today's CTD can lose money.
3. **Embedded options:** the short's quality, timing, wild card and end-of-month options have value. The futures price is *below* the no-option theoretical price, so an apparent "cheap futures" signal may simply be fair option value (net basis > 0, §7.2).
4. **Conversion factors are imperfect:** the 6% CF system biases deliverability, so a bond-by-bond comparison is needed.
5. **Practical frictions:** repo specialness, financing for different bonds, and delivery-timing uncertainty all affect carry.

So the arbitrage is really a **basis trade with option exposure**, not a riskless arbitrage.

---

### Question 6.11
**The 9-month SOFR rate is 8% and the 6-month SOFR rate is 7.5% (Act/365, continuous). Estimate the 3-month SOFR futures quote for the contract covering months 6–9.**

1. Forward rate (continuous, Act/365):
$$R_F = \frac{0.08\times 0.75 - 0.075\times 0.5}{0.25} = \frac{0.06 - 0.0375}{0.25} = \mathbf{9.00\%}$$
2. Convert to quarterly compounding: $4\left(e^{0.09/4} - 1\right) = \mathbf{9.1020\%}$ (Act/365).
3. Convert to Act/360: $9.1020\times\frac{360}{365} = \mathbf{8.9773\%}$.
4. Futures quote (ignoring the convexity adjustment, which is negligible at 6 months):
$$Q = 100 - 8.9773 = \mathbf{91.02}$$

---

### Question 6.12
**The 300-day LIBOR zero rate is 4%. Eurodollar quotes for contracts maturing in 300, 398 and 489 days are 95.83, 95.62 and 95.48. Calculate the 398-day and 489-day zero rates (no convexity adjustment).**

**Convert the futures rates** (quarterly, Act/360) to continuous Act/365: multiply by 365/360, then $R_c = 4\ln(1 + R/4)$.

| Contract | Futures rate | Act/365 quarterly | Continuous |
|---|---|---|---|
| 300-day (period 300→398) | 4.17% | 4.2279% | **4.2057%** |
| 398-day (period 398→489) | 4.38% | 4.4408% | **4.4164%** |

**398-day rate** (98-day gap):
$$R_{398} = \frac{0.042057\times 98 + 0.04\times 300}{398} = \mathbf{4.0507\%}$$

**489-day rate** (91-day gap):
$$R_{489} = \frac{0.044164\times 91 + 0.040507\times 398}{489} = \mathbf{4.1187\%}$$

(The 95.48 contract would extend the curve to about 580 days.)

---

### Question 6.13
**A bond portfolio with duration 12 years is hedged with a futures whose underlying has duration 4 years. What is the likely impact of the 12-year rate being less volatile than the 4-year rate?**

- The duration hedge (6.3) assumes $\Delta y_{12} = \Delta y_4$. In fact $|\Delta y_{12}| < |\Delta y_4|$ on average.
- The futures position therefore moves **more** than assumed relative to the portfolio: the hedge is **too large (over-hedged)**.
- Result: when rates rise, the short futures gain more than the portfolio loses (and vice versa). The hedger has turned a long-rate exposure into a net **short** exposure to medium-term rates.
- **Fix:** scale the hedge by a volatility (beta) ratio: $N = N^*\times\beta$, with $\beta = \text{Cov}(\Delta y_{12},\Delta y_4)/\text{Var}(\Delta y_4) < 1$. Better still, use a futures with duration close to 12 years (Ultra or T-bond).

---

### Question 6.14
**February 20. On July 17 the company will issue \$5M of 180-day commercial paper. Issued today it would raise \$4,820,000. The September Eurodollar futures is 92.00. How should the treasurer hedge?**

**Direction:** rising rates ⟹ the CP raises less cash ⟹ the company loses ⟹ **short** Eurodollar futures.

**Today's implied CP rate:** $(5/4.82 - 1)\times\frac{360}{180} = 7.47\%$ (discount yield $=\frac{180{,}000}{5{,}000{,}000}\times 2 = 7.2\%$).

**Hedge size (duration-based):**
- Portfolio value $P = \$4{,}820{,}000$; duration of 180-day CP $D_P = 0.5$ years.
- Eurodollar contract price: $V_F = 1{,}000{,}000\times\left[1 - 0.25\times(100-92)/100\right] = \$980{,}000$; $D_F = 0.25$ years.
$$N^* = \frac{4{,}820{,}000\times 0.5}{980{,}000\times 0.25} = \mathbf{9.84} \approx \mathbf{10\ contracts}$$

(Equivalent intuition: \$5M exposed for 180 days = 5 × 2 quarter-periods per \$1M = 10 contracts.)

**Short 10 September Eurodollar contracts** and close them out on July 17. Basis risk remains: (i) the September contract fixes in mid-September, not July 17; (ii) the CP rate ≠ LIBOR (credit spread); (iii) the 180-day CP period spans two quarterly futures periods. A strip (Sept + Dec) would match better.

---

### Question 6.15
**August 1. Portfolio \$10M, duration in October 7.1 years. December T-bond futures 91-12; CTD duration at maturity 8.8 years. How to immunize over the next 2 months?**

- $F = 91 + 12/32 = 91.375$ ⟹ $V_F = \$91{,}375$.
$$N^* = \frac{10{,}000{,}000\times 7.1}{91{,}375\times 8.8} = \frac{71{,}000{,}000}{804{,}100} = \mathbf{88.30}$$

⟹ **Short 88 December T-bond futures contracts.**

---

### Question 6.16
**How can the manager change the portfolio duration to 3.0 years in Problem 6.15?**

Duration change targeted $= 7.1 - 3.0 = 4.1$ years:
$$N = \frac{10{,}000{,}000\times(7.1 - 3.0)}{91{,}375\times 8.8} = \mathbf{50.99}$$

⟹ **Short 51 contracts.** (In general $N = P(D_P - D^*)/(V_F D_F)$. Shorting 88 sets the duration to ≈ 0; a negative $D^*$ requires shorting more than 88; increasing duration requires a **long** position.)

---

### Question 6.17
**Between October 30, 2022, and November 1, 2022, would you prefer a U.S. government bond or a U.S. corporate bond, both with a 12% coupon? Ignore default.**

| | Government (Act/Act) | Corporate (30/360) |
|---|---|---|
| Days counted | Oct 30 → 31 → Nov 1 = **2** | $30\times(11-10) + (1 - 30) = \mathbf{1}$ |
| Coupon per period | \$6 | \$6 |
| Reference period | 181–184 actual days (e.g., 184) | 180 |
| Interest earned | $\frac{2}{184}\times 6 = \mathbf{\$0.0652}$ | $\frac{1}{180}\times 6 = \mathbf{\$0.0333}$ |

**Prefer the government bond:** it earns about **twice** the interest, because 30/360 ignores October 31. This is the mirror image of Business Snapshot 6.1, where 30/360 counts "Feb 29 and Feb 30". The result holds for every possible coupon schedule, since any Treasury reference period is 181–184 days.

---

### Question 6.18
**The 60-day SOFR rate is 3%. The 3-month SOFR futures quote for days 60–150 is 96.5. Estimate the 150-day SOFR rate.**

1. Futures rate $= 3.5\%$ (Act/360, quarterly basis).
2. Act/365: $3.5\times\frac{365}{360} = 3.5486\%$; continuous: $4\ln(1 + 0.035486/4) = \mathbf{3.5330\%}$.
3. Bootstrap (treating 3% as continuous Act/365):
$$R_{150} = \frac{0.03\times 60 + 0.035330\times 90}{150} = \mathbf{3.3198\%}$$

---

### Question 6.19
**Explain why the forward rate is less than the corresponding futures rate from a Eurodollar futures contract.**

1. **Daily settlement (convexity):** a trader who is short Eurodollar futures (gains when rates rise) receives gains when rates are high, so they are reinvested at high rates. Losses occur when rates are low and are financed cheaply. Daily settlement therefore benefits the short relative to an otherwise identical FRA. For the FRA to be equally attractive, its rate must be lower ⟹ forward rate < futures rate.
2. **Settlement timing:** the Eurodollar futures settles at the *start* of the 3-month period, whereas the interest (and economically the FRA payoff) relates to the *end*. Discounting the FRA payoff reduces gains in high-rate states more than losses in low-rate states (a concave payoff, $\tau(R-K)/(1+\tau R)$), which again favours the futures.
3. The adjustment $\approx \tfrac12\sigma^2T_1T_2$ grows with maturity and volatility. It is negligible under about 1 year and tens of bp at 8–10 years.

---

### Question 6.20
**April 7, 2022. U.S. government bond, 6% coupon (semiannual), quoted 120-00, maturing July 27, 2033. What is the cash price? How does it change for a corporate bond?**

- Coupon dates January 27 and July 27. Last coupon **Jan 27, 2022**; next **Jul 27, 2022**. Semiannual coupon \$3.

**Government (Act/Act):**
- Days Jan 27 → Apr 7 = 4 + 28 + 31 + 7 = **70**; Jan 27 → Jul 27 = **181**.
- AI $= \frac{70}{181}\times 3 = 1.1602$ ⟹ **Cash price = \$121.1602**.

**Corporate (30/360):**
- Days $= 30\times(4-1) + (7-27) = 90 - 20 = \mathbf{70}$; reference period 180.
- AI $= \frac{70}{180}\times 3 = 1.1667$ ⟹ **Cash price = \$121.1667**.

The corporate bond's cash price is higher by about **\$0.0064** per \$100, because the same 70-day count is divided by 180 rather than 181.

---

### Question 6.21
**March 10, 2022. CTD in the December 2022 T-bond futures = 8% coupon bond; delivery Dec 31, 2022; coupons Mar 1 and Sep 1; flat 5% (continuous); CF = 1.2191; quoted bond price \$137. Calculate the quoted futures price.**

**Step 1: cash price.** Mar 1 → Mar 10 = **9** days; Mar 1 → Sep 1 = **184** days.
$$\text{AI}_0 = \frac{9}{184}\times 4 = 0.1957 \;\Rightarrow\; S_0 = \mathbf{137.1957}$$

**Step 2: PV of the Sep 1 coupon** (175 days away):
$$I = 4\,e^{-0.05\times 175/365} = \mathbf{3.9052}$$

**Step 3: cash futures price.** $T = 296/365 = 0.81096$:
$$(137.1957 - 3.9052)\,e^{0.05\times 0.81096} = 133.2905\times 1.041381 = \mathbf{138.8061}$$

**Step 4: AI at delivery.** Sep 1 → Dec 31 = **121** days; Sep 1, 2022 → Mar 1, 2023 = **181** days.
$$\text{AI}_T = \frac{121}{181}\times 4 = 2.6740 \;\Rightarrow\; 138.8061 - 2.6740 = 136.1321$$

**Step 5: divide by CF.**
$$F_{\text{quoted}} = \frac{136.1321}{1.2191} = \mathbf{111.67}$$

---

### Question 6.22
**A bank can borrow or lend at the same LIBOR rate. The 90-day rate is 2% and the 180-day rate is 2.2% (continuous, actual/actual). The Eurodollar futures maturing in 91 days is quoted at 97.95. What arbitrage opportunities exist?**

1. **Forward rate** for days 90–180:
$$R_F = \frac{0.022\times 180 - 0.02\times 90}{90} = \mathbf{2.40\%}$$
2. **Futures rate:** $100 - 97.95 = 2.05\%$ (Act/360, quarterly) ⟹ Act/365 2.0785% ⟹ continuous $\approx \mathbf{2.073\%}$.
3. **Mispricing:** theory says forward ≤ futures (convexity), yet here forward (2.40%) > futures (2.07%), a gap of about 33 bp. Forward borrowing is too expensive relative to the futures.

**Arbitrage:** *lend forward at 2.40%, borrow forward at 2.07% via futures*:
- **Borrow** for 90 days at 2%, and **lend** the same amount for 180 days at 2.2%. This locks in lending at 2.40% over days 90–180.
- **Short** Eurodollar futures (maturing on day 91) to lock in the cost of **refinancing** the 90-day borrowing at about 2.07% for days 90–180.
- Profit ≈ $(2.40\% - 2.07\%)\times\frac{90}{365}\approx \mathbf{\$806}$ per \$1M of principal (Python: \$805.9).

**Caveats:** the 1-day mismatch (91 vs 90 days), daily settlement (convexity, which works against this trade only slightly at 3 months), and the bank's actual LIBOR borrowing spread.

---

### Question 6.23
**A Canadian company wants to create a Canadian LIBOR futures contract from a U.S. Eurodollar futures contract and FX forward contracts. Explain using an example (assume futures = forwards).**

**Principle:** a Canadian rate for $[T_1, T_2]$ can be synthesized as *convert CAD to USD at $T_1$, earn the locked USD rate, convert back at $T_2$*:
$$1 + R_{\text{CAD}}\,\tau = \frac{F_2}{F_1}(1 + R_{\$}\tau)$$
with $F_1, F_2$ the forward FX rates (CAD per USD) for $T_1$ and $T_2$.

**Example:** the company wants to lock in a CAD **lending** rate on CAD 10M for September → December.
- Sept Eurodollar futures at 97.00 ⟹ $R_{\$} = 3\%$; forward FX: Sept $F_1 = 1.3500$, Dec $F_2 = 1.3520$ CAD/USD.
- **Leg 1:** forward contract to sell CAD 10M for USD in Sept: receive \$7,407,407.
- **Leg 2:** **buy** about 7.4 Sept Eurodollar futures (\$7.407M ÷ \$1M) to lock in 3% on the USD.
- **Leg 3:** forward contract to sell USD $7{,}407{,}407\times(1 + 0.03\times 0.25) = \$7{,}462{,}963$ for CAD in Dec at 1.3520: receive CAD 10,089,926.
- Synthetic CAD rate $= (10{,}089{,}926/10{,}000{,}000 - 1)\times 4 = \mathbf{3.597\%}$.

For a CAD **borrowing** hedge, reverse every leg (sell CAD forward at $T_2$, buy CAD forward at $T_1$, **short** the Eurodollar futures). The "synthetic CAD futures quote" is $100 - R_{\text{CAD}} = 96.40$.

---

### Question 6.24
**A \$100M portfolio will have duration 4.0 years in 3 months. Futures price 122; contract on \$100,000 of bonds; CTD duration at maturity 9.0 years. What position is required?**

- $V_F = 122\times 1000 = \$122{,}000$.
$$N^* = \frac{100{,}000{,}000\times 4.0}{122{,}000\times 9.0} = \frac{400{,}000{,}000}{1{,}098{,}000} = \mathbf{364.3}$$

⟹ **Short 364 contracts.**

**(a) After 1 month the CTD changes to a bond with duration 7 years:**
$$N^* = \frac{100{,}000{,}000\times 4.0}{122{,}000\times 7.0} = \mathbf{468.4}$$
⟹ **Short 468 contracts**: increase the short by about **104 contracts**. Each futures now has less rate sensitivity (lower $D_F$), so more contracts are needed. (Strictly, the remaining-horizon durations and the current futures price should be updated too.)

**(b) All rates rise, but long rates rise less than short and medium rates:**
- The portfolio (duration 4, medium-term exposure) suffers a large loss, because medium rates rose a lot.
- The futures (CTD duration 9, long-term exposure) gains less than assumed, because long rates rose less.
- ⟹ **The hedge underperforms: the futures gain does not fully offset the portfolio loss.** The hedge was effectively short long-end and long medium-end exposure, which loses in a **bear flattener**. Using 5-year/10-year note futures, or a key-rate/PCA hedge (§7.4), would reduce this risk.

---

## 9. Formula Sheet, Common Traps & Mastery Checklist

### 9.1 Formula Sheet

| Concept | Formula |
|---|---|
| Day count interest | $\dfrac{\text{days (X)}}{\text{days in ref. period (Y)}}\times\text{interest in ref. period}$ |
| T-bill quote ↔ cash price | $P = \dfrac{360}{n}(100 - Y)$; $Y = 100 - P\,n/360$ |
| Dirty price | Clean + AI; AI $= \dfrac{\text{days since last coupon}}{\text{days in coupon period}}\times\dfrac{c}{2}$ |
| 32nds | $a\text{-}b = a + b/32$; last digit 2/5/7 → ¼, ½, ¾ of a 32nd |
| Invoice price (bond futures) | $F\times\text{CF} + \text{AI}$ |
| Conversion factor | Clean price per \$1 at 6% s.a., maturity rounded down to 3 months |
| Cheapest to deliver | $\min_i(P_i - F\times\text{CF}_i)$ (approx.); exact: max implied repo |
| Bond futures price | $F = \dfrac{(S_0 - I)e^{rT} - \text{AI}_T}{\text{CF}}$ |
| Eurodollar/SOFR quote | $Q = 100 - R$; \$25/bp (3M, \$1M); \$41.67/bp (1M, \$5M) |
| Convexity adjustment | Forward = Futures $- \tfrac12\sigma^2T_1T_2$ (Ho-Lee) |
| Zero-curve bootstrap | $R_2 = \dfrac{R_F(T_2 - T_1) + R_1T_1}{T_2}$ |
| Duration hedge | $N^* = \dfrac{P\,D_P}{V_F\,D_F}$; to target $D^*$: $N = \dfrac{P(D_P - D^*)}{V_F D_F}$ |
| DV01 hedge | $N^* = \dfrac{\text{DV01}_P\times\text{CF}}{\text{DV01}_{\text{CTD}}}$ |
| Gross / net basis | $P - F\times\text{CF}$; net = gross − carry |
| Synthetic foreign rate | $1 + R_f\tau = \dfrac{F_2}{F_1}(1 + R_{\$}\tau)$ |

### 9.2 Common Traps

1. **T-bill notation:** Hull's $P$ is the *quote*, $Y$ the *cash price*.
2. **Accrued interest uses the *current* coupon period's actual length** (181–184), not 182.5 or 365/2.
3. **Accrued interest at delivery is subtracted** before dividing by CF.
4. **Use the cash price** ($S_0$ = clean + AI) in $F_0 = (S_0 - I)e^{rT}$, never the clean price.
5. **Convert rates** to continuous before using $e^{rT}$ (Q6.9: 12% s.a. → 11.654%).
6. **Futures rate conventions:** Eurodollar/SOFR rates are Act/360 with quarterly compounding; convert before bootstrapping.
7. **Hedge direction:** rates up ⟹ futures prices down. Long bonds ⟹ **short** futures.
8. **$D_F$ is the CTD's duration at futures maturity**, not today.
9. **2-Yr note futures are \$200,000 face**, not \$100,000.
10. **Contract price** $V_F$ = quote × 1,000 for \$100k-face contracts (93-02 → \$93,062.50).
11. **3-Month SOFR contract month = start of the reference period**; settlement is 3 months later.
12. **Forward < futures** for rates. For futures *prices* (100 − R) the futures price is therefore *below* the FRA-implied price.

### 9.3 Mastery Checklist

- [ ] I can compute Act/Act, 30/360 (Bond Basis, SIA, 30E) and Act/360 day counts, and explain BS 6.1 and Q6.17.
- [ ] I can convert T-bill discount quotes to cash prices and to true and continuously compounded yields.
- [ ] I can decode 32nds, including half- and quarter-32nds, and compute dirty prices.
- [ ] I can compute a conversion factor from first principles in both the 6-month and 3-month-remainder cases.
- [ ] I can identify the CTD and explain, using duration, why yields above or below 6% and curve slope change it.
- [ ] I can list and explain the quality, timing, wild card and end-of-month options and their effect on $F$.
- [ ] I can price a T-bond futures from CTD data in 5 steps (Ex 6.2, Q6.9, Q6.21).
- [ ] I can compute gross basis, carry, net basis and implied repo, and interpret net basis as option value.
- [ ] I can explain Eurodollar vs. 1M/3M SOFR mechanics, the \$25/\$41.67 per bp rules, and forward-looking vs. backward-looking rates.
- [ ] I can hedge a future borrowing or investment with rate futures (Ex 6.3, Table 6.2, Q6.14).
- [ ] I can explain both sources of the convexity adjustment and derive $\tfrac12\sigma^2T_1T_2$ under Ho-Lee, and I know the SOFR result $\sigma^2(T_1^2+T_1T_2+T_2^2)/6$.
- [ ] I can bootstrap zero rates from futures (Ex 6.4, Ex 6.5, Q6.4, Q6.12, Q6.18).
- [ ] I can derive and apply $N^* = PD_P/(V_FD_F)$, including duration targeting (Q6.16).
- [ ] I can state the limitations of duration hedging and extend it to DV01, key-rate and PCA hedges.
- [ ] I can explain duration-gap immunization vs. GAP (bucket) management vs. NII sensitivity.
- [ ] I can construct a synthetic foreign-currency rate futures using CIP (Q6.23).

---

*End of Chapter 6 Mastery Guide.*
