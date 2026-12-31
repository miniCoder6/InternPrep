# Chapter 8: Securitization and the Financial Crisis of 2007–8 — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 8 (pp. 201–215)

> **Chapter Thesis:** Securitization moves credit risk from lenders to investors and reshapes it through **tranching**. Tranching does not destroy risk. It decides *who* bears losses and *in which states of the world*. A tranche is a call spread on portfolio loss, so a tranche of tranches (an ABS CDO) is a much narrower call spread on the same loss. Its "AAA" safety depends on one assumption: that losses in different mortgage pools will not be high at the same time. In 2007–8 U.S. house prices fell nationally and that assumption failed. Lax origination, misaligned incentives, short-term funding and leverage turned the mortgage losses into a global crisis.

> **Verification note:** Every waterfall, every entry in Table 8.1, all the practice-problem numbers and all the model outputs in Section 7 were recomputed in Python. Places where the textbook is loose, or where a popular claim about the crisis needs qualifying, are flagged with ⚠️. Numerical examples that are mine rather than Hull's are labelled *illustrative*.

---

## Table of Contents

1. [Big Picture & Notation](#1-big-picture--notation)
2. [Section 8.1 — Securitization, ABSs and Waterfalls](#2-section-81--securitization-abss-and-waterfalls)
3. [Section 8.1 (cont.) — ABS CDOs and Table 8.1](#3-section-81-cont--abs-cdos-and-table-81)
4. [Section 8.2 — The U.S. Housing Market](#4-section-82--the-us-housing-market)
5. [Section 8.3 — What Went Wrong?](#5-section-83--what-went-wrong)
6. [Section 8.4 — The Aftermath](#6-section-84--the-aftermath)
7. [Advanced Extensions](#7-advanced-extensions)
8. [Complete Worked Solutions to All Practice Questions (8.1–8.12)](#8-complete-worked-solutions-to-all-practice-questions-81812)
9. [Common Traps](#9-common-traps)
10. [Formula Sheet](#10-formula-sheet)
11. [Mastery Checklist & Self-Test Synthesis](#11-mastery-checklist--self-test-synthesis)
12. [Sources Beyond Hull](#12-sources-beyond-hull)

---

## 1. Big Picture & Notation

### 1.1 Where this chapter fits
Chapters 1–7 covered instruments that transfer *market* risk (forwards, futures, swaps). Securitization transfers *credit* risk. The chapter is mostly qualitative, but it rests on one piece of arithmetic, the loss waterfall. Once you can do that arithmetic quickly, the rest of the story follows from it.

### 1.2 The causal chain in one diagram

```mermaid
flowchart TD
    A["Low interest rates 2002-05<br/>Home-ownership policy"] --> B["Housing demand rises"]
    C["Originate-to-distribute<br/>Lax screening"] --> B
    B --> D["House prices rise"]
    D --> E["Defaults look harmless:<br/>refinance or sell"]
    E --> C
    D --> F["Teasers end, prices stall (2006-07)"]
    F --> G["Defaults and foreclosures"]
    G --> H["Prices fall: negative equity"]
    H --> G
    G --> I["BBB tranches wiped out together"]
    I --> J["ABS CDO AAA tranches collapse"]
    J --> K["Bank and insurer losses<br/>Haircuts rise, funding runs"]
    K --> L["Fire sales, credit crunch, recession"]
    L --> H
```

Notice the two loops. The first (prices → looser credit → prices) inflated the bubble. The second (defaults → prices → defaults) deflated it.

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $L$ | Cumulative principal loss on the underlying asset pool, as a fraction of pool principal |
| $A,\ D$ | Attachment and detachment points of a tranche on that pool |
| $L_{[A,D]}$ | Fraction of the tranche's own principal that is lost |
| $x,\ y$ | Attachment and detachment of a CDO tranche, measured on the CDO's *collateral* |
| $p$, LGD | Default probability; loss given default |
| $\rho$ | Copula (asset) correlation; $\sqrt{\rho}$ is the loading on the common factor |
| $M$ | Common factor (the state of the economy or housing market); *low* $M$ is bad |
| $\Phi,\ \Phi_2$ | Univariate and bivariate standard normal distribution functions |
| OC, IC | Overcollateralization and interest coverage |

---

## 2. Section 8.1 — Securitization, ABSs and Waterfalls

### 2.1 Why securitization began
Banks traditionally funded loans with deposits. In the 1960s U.S. mortgage demand outgrew the deposit base, and the **mortgage-backed security (MBS)** market developed in response. Three organizations were central:

| Agency | Nickname | Role |
|---|---|---|
| Government National Mortgage Association | Ginnie Mae (GNMA) | For a fee, guaranteed interest and principal to MBS investors |
| Federal National Mortgage Association | Fannie Mae (FNMA) | Bought, packaged and guaranteed mortgages |
| Federal Home Loan Mortgage Corporation | Freddie Mac (FHLMC) | Bought, packaged and guaranteed mortgages |

Because of the guarantee, agency MBS investors had essentially **no borrower-default risk**. They did have **prepayment risk**. Homeowners prepay most when rates are low, which is exactly when the investor must reinvest at low rates (Hull, footnote 1). In option terms, the investor is short a call on the mortgage, so agency MBS exhibit *negative convexity*.

In the 1980s the technique spread to auto loans and credit card receivables, and investors gradually accepted deals with **no guarantee against default**. That step made credit tranching necessary.

### 2.2 Originate-to-hold versus originate-to-distribute

| Feature | Originate-to-hold | Originate-to-distribute |
|---|---|---|
| Who funds the loan? | Depositors, via the bank | Capital-market investors |
| Who bears default losses? | The originating bank | Tranche holders |
| Lending capacity | Limited by deposits and capital | Limited by investor appetite |
| Originator income | Net interest margin over many years | Upfront fees and sale gains, plus servicing fees |
| Incentive to screen | Strong | Weak, unless the originator keeps risk |
| The question asked | "Is this a credit risk we want to assume?" | "Is this a mortgage we can make money on by selling it to someone else?" |
| Main fragility | Deposit runs, concentrated exposure | Agency problems, opacity, wholesale funding runs |

**Legitimate benefits.** Securitization brings cheaper funding, transfer of concentrated regional risk, a choice of risk levels for investors, and liquidity for illiquid loans. The crisis was a failure of *how* it was done. Autos and prime cards, for instance, performed far better than subprime.

### 2.3 The ABS structure (Figure 8.1)
A pool of income-producing assets is sold to a **special purpose vehicle (SPV)**, which issues tranches:

```
                                        +-----------------------------------+
 Asset 1  --+                           | SENIOR    $80m   LIBOR +    60 bp | AAA
 Asset 2  --+   +-------------------+   +-----------------------------------+
 Asset 3  --+-->|        SPV        |-->| MEZZANINE $15m   LIBOR +   250 bp | BBB
   ...    --+   +-------------------+   +-----------------------------------+
 Asset n  --+                           | EQUITY    $ 5m   LIBOR + 2,000 bp | Not rated
 Pool principal: $100m                  +-----------------------------------+

 Cash flows:  senior first  ->  mezzanine  ->  equity
 Losses:      equity first  ->  mezzanine  ->  senior
```

**What the SPV is for**
- **True sale:** the assets legally leave the originator's estate.
- **Bankruptcy remoteness:** if the originator fails, its creditors cannot reach the pool. The rating can then reflect the assets rather than the originator.
- **Limited recourse:** investors can claim only on the pool. Some sponsors nevertheless rescued their vehicles for reputational reasons (Section 5.8).

**The weighted-average promised spread** is

$$0.80(60) + 0.15(250) + 0.05(2{,}000) = 48 + 37.5 + 100 = \mathbf{185.5\ bp}$$

The assets must earn more than LIBOR + 185.5 bp, after fees, to pay every promise. Anything above that is **excess spread**, which is profit for the structurer and also the first buffer against losses (Section 7.4).

**Is the equity tranche "the best deal"?** Its 2,000 bp spread is a *promised yield*, earned only if no defaults affect the tranche. It is not an expected return. Equity loses everything when pool losses reach just 5%.

### 2.4 The two waterfalls (Figure 8.2)

Principal and interest have **separate** waterfalls.

| | Principal waterfall | Interest waterfall |
|---|---|---|
| 1st | Senior, until principal is fully repaid | Senior, until it has its promised return on *outstanding* principal |
| 2nd | Mezzanine, until fully repaid | Mezzanine, its promised return on outstanding principal |
| 3rd | Equity | Equity, from whatever is left |

**Interest example (*illustrative*, LIBOR = 5%).** Amounts due each year are senior $80 \times 5.6\% = \$4.480$m, mezzanine $15 \times 7.5\% = \$1.125$m, and equity $5 \times 25\% = \$1.250$m, for a total of $\$6.855$m.

| Interest collected | Senior gets | Mezzanine gets | Equity gets | Left over |
|---|---|---|---|---|
| $\$8.0$m | 4.480 | 1.125 | 1.250 | 1.145 |
| $\$5.0$m | 4.480 | 0.520 | 0 | 0 |
| $\$3.0$m | 3.000 | 0 | 0 | 0 |

### 2.5 The same structure seen as losses

| Pool loss $L$ | Equity (0–5%) | Mezzanine (5–20%) | Senior (20–100%) |
|---|---|---|---|
| $L \le 5\%$ | Loses $L/5\%$ | 0 | 0 |
| $5\% < L \le 20\%$ | 100% | Loses $(L-5\%)/15\%$ | 0 |
| $L > 20\%$ | 100% | 100% | Loses $(L-20\%)/80\%$ |

In dollars nothing is lost or created. For $L=13\%$ of $\$100$m, equity loses $\$5$m, mezzanine $\$8$m and senior $\$0$, which sums to $\$13$m.

> **Key idea.** Cash flows run down from the top and losses run up from the bottom. These are two descriptions of one contract.

### 2.6 How real deals differed
- More than three tranches, with a wide range of ratings. The AAA portion was often about 80%, with perhaps 15–20 other tranches of just 1% or 2% each.
- The waterfall was set out in legal documents several hundred pages long, with triggers and exceptions to strict sequential payment.
- **Overcollateralization:** total tranche principal was less than total asset principal.
- **Excess spread:** the average return promised to tranches was below the average return payable on the assets.

Hull's footnote 2 observes that the last two features could also increase the creator's profit.

### 2.7 Who bought what?

| Tranche | Typical rating | Natural buyer |
|---|---|---|
| Senior | AAA | Banks, insurers, money funds (via ABCP) and foreign institutions: yields beat AAA bonds, so selling was easy |
| Mezzanine | BBB | Few natural buyers: too risky for AAA investors, too little yield for equity investors |
| Equity | Unrated | Retained by the originator, or sold to hedge funds |

The difficulty of "finding a home" for the mezzanine tranche led directly to the ABS CDO.

---

## 3. Section 8.1 (cont.) — ABS CDOs and Table 8.1

### 3.1 Construction (Figure 8.3)

```
   ABS #1            ABS #2    ...   ABS #n
 +-----------+    +-----------+   +-----------+
 | Senior 80%|    | Senior 80%|   | Senior 80%|      AAA  -> sold directly
 +-----------+    +-----------+   +-----------+                     ABS CDO
 | Mezz   15%|--->| Mezz   15%|-->| Mezz   15%|--- pooled --->  +------------+
 +-----------+    +-----------+   +-----------+                 | Senior 65% | AAA (!)
 | Equity  5%|    | Equity  5%|   | Equity  5%|                 | Mezz   25% | BBB
 +-----------+    +-----------+   +-----------+                 | Equity 10% | n.r.
                                                                +------------+
```

BBB tranches from many ABSs are pooled and tranched again. The result is an **ABS CDO** or **Mezz ABS CDO**.

**How much AAA was manufactured?**

$$80\% + 65\% \times 15\% = 80\% + 9.75\% = \mathbf{89.75\%} \approx 90\%$$

Resecuritizing the CDO's own mezzanine tranche the same way (Question 8.12) adds $65\% \times 25\% \times 15\% = 2.4375\%$, for a total of **92.19%**. About 92% of a subprime pool would then carry the top rating, even though the underlying mortgages were unchanged.

### 3.2 The three-step method
Assume, as Hull does, that **every underlying pool has the same loss rate $L$**.

**Step 1: loss rate on the ABS mezzanine tranche, which is the CDO's collateral.**
$$m = \frac{\min\big(\max(L-5\%,0),\,15\%\big)}{15\%}$$

**Step 2: run $m$ through the CDO waterfall.**
$$\text{Equity} = \frac{\min(m,10\%)}{10\%},\quad \text{Mezz} = \frac{\min(\max(m-10\%,0),25\%)}{25\%},\quad \text{Senior} = \frac{\max(m-35\%,0)}{65\%}$$

**Step 3: check.** $0.10\,\text{Eq} + 0.25\,\text{Mz} + 0.65\,\text{Sr}$ must equal $m$.

### 3.3 Table 8.1, every row worked

| Underlying loss $L$ | $m$: ABS mezz | CDO equity | CDO mezz | CDO senior (AAA) |
|---|---|---|---|---|
| 10% | $5/15 = 33.3\%$ | 100.0% | $(33.33-10)/25 = 93.3\%$ | 0.0% |
| 13% | $8/15 = 53.3\%$ | 100.0% | 100.0% | $(53.33-35)/65 = 28.2\%$ |
| 17% | $12/15 = 80.0\%$ | 100.0% | 100.0% | $(80-35)/65 = 69.2\%$ |
| 20% | $15/15 = 100.0\%$ | 100.0% | 100.0% | $(100-35)/65 = 100.0\%$ |

All entries match Hull. Check on the 13% row: $0.10(100)+0.25(100)+0.65(28.205) = 53.33\%$ ✓.

### 3.4 The critical loss levels
The CDO senior tranche first loses when $m = 35\%$:

$$L^{*} = 5\% + 0.35 \times 15\% = 5\% + 5.25\% = \mathbf{10.25\%}$$

It is wiped out when $m = 100\%$, i.e. $L = 20\%$. Every instrument can now be put on the same axis, the pool loss:

| Instrument | Loses on pool losses from | to | Corridor width | Tranche loss per 1 point of pool loss |
|---|---|---|---|---|
| ABS equity | 0% | 5% | 5% | 20.00 points |
| ABS mezzanine (BBB) | 5% | 20% | 15% | 6.67 points |
| **ABS senior (AAA)** | **20%** | **100%** | **80%** | **1.25 points** |
| CDO equity | 5% | 6.5% | 1.5% | 66.67 points |
| CDO mezzanine (BBB) | 6.5% | 10.25% | 3.75% | 26.67 points |
| **CDO senior (AAA)** | **10.25%** | **20%** | **9.75%** | **10.26 points** |

```
Pool loss:   0%   5%      10.25%              20%                         100%
ABS senior   |----|----------|-----------------|############################|
CDO senior   |----|----------|#################|  (already 100% lost)       |
                             ^                 ^
                       first dollar      CDO AAA wiped out at the very
                       of CDO AAA loss   point ABS AAA starts to lose
```

**The "AAA versus AAA" comparison.** At $L=20\%$ the ABS AAA holder has lost *nothing* and the CDO AAA holder has lost *everything*. The two securities had the same rating.

### 3.5 Why resecuritization creates cliff risk
1. **Lower attachment.** The CDO senior tranche attaches at 10.25% of pool loss, against 20%.
2. **Narrow corridor.** It goes from intact to worthless within 9.75 points of pool loss. Per dollar invested it loses $80/9.75 = 8.2$ times as fast as the ABS senior tranche.
3. **The collateral loses its usual recovery value.** A defaulted *bond* usually recovers something. A thin *tranche* recovers nothing once losses pass its detachment point.

**With realistic thin tranches it is far worse.** Suppose the BBB input is only 1% wide, covering 5%–6%. The CDO senior tranche then attaches at $5\% + 0.35(1\%) = \mathbf{5.35\%}$ and is wiped out at 6%. The margin between "AAA unharmed" and "AAA worthless" is **0.65 points** of mortgage losses.

### 3.6 The "same loss rate" assumption
Hull notes that his calculations assume identical loss rates across ABS portfolios. If pools differ, the CDO's collateral loss is an *average of clipped losses*, not the clipped average. With half the pools at each rate and an average pool loss of 10% throughout (*illustrative*):

| Pool loss rates | Average ABS mezz loss $m$ | CDO mezz | CDO senior |
|---|---|---|---|
| 10% / 10% | 33.3% | 93.3% | 0.0% |
| 5% / 15% | 33.3% | 93.3% | 0.0% |
| 2% / 18% | 43.3% | 100.0% | **12.8%** |
| 0% / 20% | 50.0% | 100.0% | **23.1%** |

The clipped loss is convex near 5% (the equity cushion is worth nothing to *other* pools) and concave near 20% (losses beyond 20% pass to the ABS senior holder). Dispersion can therefore hurt or help, depending on where the average sits.

The central question is how pool losses co-move. If they are nearly independent, their average stays close to its mean and 35% subordination is ample. If they move together, the table above applies in full. Section 7.2 quantifies this.

---

## 4. Section 8.2 — The U.S. Housing Market

### 4.1 The price path (Figure 8.4)
Hull plots the S&P/Case–Shiller Composite-10 index from January 1987 to February 2020, covering ten metropolitan areas. The shape to remember:

| Phase | Behaviour |
|---|---|
| 1987–2000 | Modest growth |
| c. 2000–2006 | Much faster rise than in the previous decade |
| 2006–2012 | Widespread decline of roughly 35% from the peak |
| After 2012 | Recovery |

Regional house prices had fallen before. What most market participants had *not* considered was a large decline across the country at the same time.

### 4.2 What drove prices up?
- **Very low interest rates, 2002–2005.** The Fed funds target reached 1% in 2003–4 and was then raised to 5.25% by mid-2006. This first cut borrowers' payments and later raised them on adjustable-rate loans.
- **Mortgage-lending practices,** meaning the relaxation of standards described below.
- **Government policy.** Since the 1990s the U.S. government had sought to expand home ownership and pressed lenders to lend to low- and moderate-income people. States such as Ohio and Georgia tried to curb predatory lending, but the courts decided that national standards should prevail.
- **Search for yield.** Investors wanted AAA paper yielding more than AAA bonds.

⚠️ **On Fannie and Freddie.** Subprime deals of the kind in Figures 8.1–8.3 were mostly *private-label*, with no agency guarantee. Fannie and Freddie contributed by buying private-label AAA tranches and by taking on riskier loans, with very thin capital. They were placed in conservatorship in September 2008. Their relative responsibility is still debated, and Hull does not assign it.

### 4.3 The relaxation of lending standards
**Subprime mortgages** are mortgages considered significantly more risky than average. Before 2000 most were *second* mortgages. After 2000, lenders became comfortable with subprime *first* mortgages.

The logic was self-reinforcing:
1. More lending → more housing demand → higher prices.
2. Higher prices → loans better covered by collateral → foreclosure losses look small.
3. Higher prices → first-time buyers priced out → standards must fall *again* to find new borrowers.

| Practice | What it meant |
|---|---|
| Higher loan-to-value (LTV) ratios | Loans of up to about 100% of the price, leaving no equity cushion |
| Teaser-rate ARMs | A low rate for 2–3 years, then a much higher floating rate |
| **Liar loans** | Applicants knew nothing would be checked, and some lied |
| **NINJA borrowers** | **N**o **i**ncome, **n**o **j**ob, no **a**ssets |
| Inflated appraisals | Assessors pressed by lenders to report high values |
| Coached FICO scores | For example, regular payments on a new credit card for a few months |

### 4.4 The teaser-rate ARM
A **2/28 ARM** is fixed for 2 years and then floats for 28. Hull's typical case is a teaser of about 6%, then six-month LIBOR + 6%. Teasers as low as 1% or 2% were reported.

**Payment shock (*illustrative*: \$200,000, 30 years, monthly payments, no rate caps)**

- Teaser payment at 6%:
$$\frac{200{,}000 \times 0.005}{1-1.005^{-360}} = \$1{,}199.10$$
- Balance after 24 payments: $\$194{,}936$.
- With LIBOR at 5.4% the new rate is 11.4%, and the payment over the remaining 336 months is **$\$1{,}932.51$, an increase of 61%**.
- With LIBOR at 2.0% the new rate is 8%, and the payment is $\$1{,}455.70$, an increase of 21%.

Actual contracts usually had periodic caps, so a jump this large would normally arrive in stages.

**The business model was "refinance before the reset."** Lenders expected borrowers to prepay with a new mortgage, which worked only if prices had risen (footnote 3). Prepayment penalties, often zero on prime loans, were quite high on subprime loans. A subprime ARM was therefore a bet on house price appreciation.

⚠️ **Nuance.** Hull stresses defaults when teasers ended. Later empirical work found that many subprime loans defaulted *before* any reset. Falling prices, which closed off refinancing and sale, appear to be at least as important as the rate shock itself.

### 4.5 Why originators failed to screen
Buyers of the securitized products thought they had enough information if they knew two numbers per loan: **LTV** and **FICO** (a score from 300 to 850). Anything else on the application was considered irrelevant and often not checked.

- Information that does not affect the sale price is not worth collecting.
- Once a measure becomes the target, it is manipulated. Both numbers were "of doubtful quality."
- Keys, Mukherjee, Seru and Vig (2010), cited by Hull, study whether securitization led to lax screening. They compare loans on either side of a FICO cutoff (around 620) at which loans became easier to securitize. Loans just *above* the cutoff, which should be slightly safer, defaulted *more*, consistent with weaker screening.

### 4.6 The bubble bursts: the non-recourse put
In many states mortgages are **non-recourse**. The lender can take the house but not the borrower's other assets. The borrower therefore holds an **American-style put option**: the right to sell the house to the lender for the outstanding principal.

$$\text{Put payoff on default} = \max(K_{\text{mortgage balance}} - S_{\text{house value}},\ 0)$$

**Hull's two-neighbour example.** Identical houses, each with a $\$250{,}000$ mortgage, worth $\$200{,}000$, and likely to fetch $\$170{,}000$ in foreclosure. Each owner defaults and buys *the neighbour's* house.

| | Before | After |
|---|---|---|
| House | Identical | Identical |
| Debt or cost | $\$250{,}000$ | $\$170{,}000$ |
| **Gain per owner** | | **$\$80{,}000$** |
| **Loss per lender** | | **$\$80{,}000$ (32% of principal)** |

The $\$80{,}000$ has two parts: $\$50{,}000$ of negative equity, plus the $\$30{,}000$ foreclosure discount. The example ignores credit-score damage, moving costs and the difficulty of financing the purchase, all of which matter in practice (Section 7.3).

**Who defaulted?** Hull warns against treating all defaulters alike. Some could not pay and suffered greatly. Many others were speculators exercising puts on rental properties, and it was their *tenants* who suffered.

**The feedback loop:** default → foreclosure sale → more supply → lower prices → more negative equity → more default.

### 4.7 The losses
Why did a price fall of around 35% generate far larger losses on defaulted loans? Houses in foreclosure were often in poor condition and sold for a small fraction of their pre-crisis value. Losses as high as **75% of principal** were reported in some cases in 2008–9.

*Illustrative decomposition* for a 100% LTV loan of 100: a 35% price fall leaves 65. A 25% foreclosure discount leaves 48.75. Subtracting 18 for legal costs, unpaid taxes and missed interest leaves 30.75. The **loss given default is about 69%**.

**Index evidence**

| Index | Tracks | Loss by end-2007 | Loss by mid-2009 |
|---|---|---|---|
| **ABX** | Tranches originally rated **BBB**, created from subprime mortgages | about 80% | about 97% |
| **TABX** | ABS CDO tranches originally rated **AAA**, created from BBB tranches | about 80% | essentially 100% |

By value, original *AAA* paper did no better than the *BBB* paper it was made from. That is what Table 8.1 predicts for large common losses.

### 4.8 Casualties
- **Large losses:** UBS, Merrill Lynch, Citigroup, and AIG, which had *sold protection* on AAA ABS CDO tranches.
- **Bear Stearns** was taken over by JPMorgan Chase, and **Merrill Lynch** by Bank of America.
- **Goldman Sachs and Morgan Stanley** became bank holding companies.
- **Lehman Brothers** was allowed to fail (Business Snapshot 1.1).

### 4.9 Credit spreads and the credit crunch

| Measure | Definition | Normal | October 2008 peak |
|---|---|---|---|
| **LIBOR–OIS spread** (3-month) | Interbank term rate minus expected overnight rate | About 10 bp pre-crisis | **364 bp** |
| **TED spread** | 3-month Eurodollar deposit rate minus 3-month Treasury rate | 30–50 bp | **Over 450 bp** |

The LIBOR–OIS spread isolates bank credit and term-liquidity risk. The TED spread also captures the flight into Treasury bills, so it can be wider.

**Transmission to the real economy:** tranche losses → eroded bank capital → risk aversion → creditworthy people and firms could not borrow → the worst recession in several generations.

---

## 5. Section 8.3 — What Went Wrong?

### 5.1 "Irrational exuberance"
Alan Greenspan coined the phrase for the 1990s bull market. Hull applies it to the belief that house prices would keep rising. Participants accepted that prices might fall in one or two areas, but a *national* decline was not seriously considered.

Hull's contributing factors:

| Factor | Mechanism |
|---|---|
| Lax lending | Higher default probabilities than historical data implied |
| Risk-transfer products | Originators could pass credit risk on profitably |
| Rating agencies in new territory | Moved from bonds to structured products with little historical data |
| Complexity and opacity | Investors and agencies had inaccurate or incomplete asset information |
| Outsourced judgement | Investors relied on ratings rather than their own analysis |
| Yield | AAA structured products paid more than AAA bonds; that gap was itself a warning |

### 5.2 Default correlation
**Default correlation** measures the tendency of different borrowers to default at about the same time.

- **Low correlation:** idiosyncratic defaults average out, so the pool's loss is close to its mean and the AAA tranche is very safe.
- **High correlation:** the pool loss is either small or very large. The average is unchanged, but the tail is much fatter.

**A coin-flip illustration.** 100 loans each have a 5% default probability. If independent, the chance of more than 20 defaults is negligible. If perfectly correlated, there is a 5% chance that *all* default. Expected defaults are 5 either way.

**Correlation rises in stress.** Historical data from a period of rising prices contain very little information about joint default in a national downturn. In addition, geographic diversification only removes *regional* shocks. It does nothing about shared exposure to national house prices, interest rates and refinancing conditions.

### 5.3 Who gains and who loses when correlation rises?
Total expected loss does not depend on correlation, so correlation *redistributes* risk across tranches:

| Tranche | Effect of higher correlation | Intuition |
|---|---|---|
| **Equity** | Expected loss **falls** | Already hit by average losses. Greater chance of very few defaults helps, and it cannot lose more than 100% |
| **Mezzanine** | **Ambiguous** | Depends on its position relative to expected loss |
| **Senior** | Expected loss **rises** | Only hurt by extreme joint defaults |

The equity holder is *long* correlation and the senior holder is *short* correlation. Equity resembles a limited-liability call, since more dispersion helps it. The proof is in Section 7.2.

**Correlation smile.** If you back out the correlation that matches each tranche's market price, different tranches give different answers, just as options give different implied volatilities by strike. The smile shows that a single-correlation Gaussian copula does not describe the tail properly. **Base correlation** is the standard workaround, quoting correlations for $[0,D]$ tranches. See Hull's Chapter 25.

### 5.4 Why CDO AAA fell so much harder than ABS AAA
1. Lower attachment: 10.25% against 20%.
2. A narrow corridor, so there was little partial recovery.
3. A **second layer** of correlation dependence. ABS AAA depends on correlation *between borrowers*, while CDO AAA also depends on correlation *between pools*.
4. Compounding estimation error: small errors in the default rate become large errors in CDO senior loss.

**Evidence.** Ospina and Uhlig (2018) report that private-label RMBS originally rated AAA had average cumulative *principal losses* of only about 2.3% through 2013. Cordell, Huang and Williams estimate write-downs on structured-finance ABS CDOs of about \$420 billion, or 65% of original issuance. That figure covers all CDO tranches, not only AAA.

⚠️ So "AAA mortgage securities became worthless" is true of many *ABS CDO* tranches and false of *most* AAA RMBS. The latter lost heavily in *market price* in 2008–9, and that was enough to damage leveraged holders even where the cash flows later held up.

### 5.5 Ratings: the same letters, a different distribution

| Agency | Criterion for a tranche rating |
|---|---|
| **S&P, Fitch** | Match the **probability of loss** to that of a similarly rated bond |
| **Moody's** | Match the **expected loss** to that of a similarly rated bond |

Each matches *one* feature of the loss distribution and leaves the others free.

**The thin-tranche problem.** For a BBB tranche covering 5%–6%:
- Losses below 5%: the tranche is safe.
- Losses above 6%: it is wiped out.
- Only losses *between* 5% and 6% give a partial recovery.

Using a one-factor model ($p=5\%$, LGD $=50\%$, $\rho=0.2$, *illustrative*):

| Tranche | P(any loss) | P(wiped out) | P(wiped out given any loss) | Average loss given any loss |
|---|---|---|---|---|
| Thin, 5%–6% | 13.2% | 9.2% | **69.5%** | **83.8%** |
| Wide, 5%–20% | 13.2% | 0.08% | 0.6% | 18.9% |

Under a probability-of-loss criterion these two tranches get the **same rating**, although one has an average loss severity more than four times the other.

**The effect on CDOs.** Losses on a portfolio of BBB *bonds* are unlikely to exceed 25% even in severe conditions. Losses on a portfolio of BBB *tranches* can reach 100% "relatively easily." Treating the second like the first was the basic error in rating ABS CDOs.

**Hull and White's own conclusion (2010):** AAA ratings for senior ABS tranches were *not totally unreasonable*, but AAA ratings for tranches of Mezz ABS CDOs *could not be justified*.

### 5.6 Regulatory arbitrage
Why would banks securitize mortgages and then *buy* the tranches? Because the capital required for the tranches was much less than for the mortgages themselves.

*Illustrative calculation* using pre-crisis U.S.-style risk weights (mortgages 50%, AAA tranches 20%) and an 8% capital ratio, per $\$100$m of mortgages:

| Position | Risk-weighted assets | Capital at 8% |
|---|---|---|
| Hold the $\$100$m of mortgages | $\$50$m | $\$4.00$m |
| Hold the $\$80$m ABS senior tranche | $\$16$m | $\$1.28$m |
| Hold all $\$89.75$m of AAA, including $\$9.75$m of CDO senior | $\$17.95$m | $\$1.44$m |

In the last row, capital falls by **64%** while the bank still holds almost 90% of the principal, including all the losses between 10.25% and 20%. The saving depends on someone else holding the junior pieces. Retaining *everything*, with punitive weights on the unrated equity, would have raised the requirement.

### 5.7 Incentives and agency costs
**Agency costs** arise when the interests of two parties in a business relationship are not perfectly aligned.

| Party | Incentive | Result |
|---|---|---|
| Mortgage originator | Make loans acceptable to the ABS creator | Volume over quality |
| House appraiser | Please the lender to win repeat business | Inflated values and understated LTVs |
| ABS/CDO creator | Maximize the volume of AAA | Structures built around published rating criteria |
| Rating agency | **Paid by the issuer**; about half of income came from structured products | Pressure to accommodate; "ratings shopping" |
| Trader or portfolio manager | Year-end bonus | Short horizon |
| Investor | Beat AAA-bond yields | Reliance on the rating |

**Compensation asymmetry.** Employees receive salary, a year-end bonus, and stock or options. A year-end bonus is a **call option on the year's P&L**: the employee shares in gains and returns nothing after a loss.

*Illustrative trade:* a 90% chance of $+\$10$m and a 10% chance of $-\$100$m. The bonus is 10% of profit.

$$E[\text{firm P\&L}] = 0.9(10) - 0.1(100) = -\$1.0\text{m}, \qquad E[\text{bonus}] = 0.9 \times 1.0 = +\$0.9\text{m}$$

The trade destroys value for the firm, and the trader wants to do it. If the bonus were symmetric, the trader's expectation would be $0.9(1)-0.1(10) = -\$0.1$m and the trade would be refused. Clawbacks and deferral move pay in that direction.

This also explains Hull's 2006 thought experiment. You may *know* there is a bubble and still buy ABS CDOs, because if it bursts after December you keep the 2006 bonus. The behaviour is individually rational and collectively disastrous.

### 5.8 From mortgage losses to systemic crisis
Hull covers this briefly. The details here add background from the wider literature.

| Institution or market | Vulnerability | What happened |
|---|---|---|
| **ABCP conduits and SIVs** | Long-term ABS funded with short-term paper | Investors stopped rolling from August 2007; sponsors took assets back on balance sheet |
| **Northern Rock** (UK) | Heavy reliance on wholesale funding and securitization, *not* large U.S. subprime holdings | Depositor run September 2007; nationalized February 2008 |
| **Monoline insurers** (Ambac, MBIA) | Thin capital against guarantees of CDO tranches | Lost AAA ratings in 2008, weakening everything they had insured |
| **Bear Stearns** | High leverage and short-term repo funding | Lost funding in days; sold to JPMorgan with Fed support, March 2008 |
| **Fannie Mae, Freddie Mac** | Very high leverage on mortgage credit | Conservatorship, September 2008 |
| **Lehman Brothers** | High leverage, real-estate assets, short-term funding | Bankruptcy, 15 September 2008 |
| **AIG** | About \$78 billion of CDS on multi-sector CDOs, with collateral triggers | Downgrade and price falls led to margin calls; \$85 billion Fed facility, 16 September 2008 |
| **Money market funds** | Par redemption promise | Reserve Primary Fund "broke the buck" on Lehman paper, triggering a run |

**Three distinct contagion channels**
1. **Direct exposure:** A's default causes B's loss.
2. **Common exposure and fire sales:** A's selling lowers the price of assets B also holds.
3. **Information:** A's failure makes investors doubt B, C and D. Since nobody knew who held the bad tranches, lenders withdrew from everyone.

**AIG's error is the instructive one.** Its models asked whether the tranches would suffer *credit* losses. Its contracts required collateral when *market values* fell or when AIG was downgraded. It faced a **liquidity** demand long before final credit losses were known, which is also wrong-way risk for its counterparties (Chapter 9).

---

## 6. Section 8.4 — The Aftermath

### 6.1 Summary of reforms, by the problem addressed

| Problem exposed | Reform |
|---|---|
| Opaque bilateral OTC exposures | CCP clearing of standardized derivatives; margin rules for uncleared trades; trade reporting |
| Too little, low-quality capital | Basel II.5, Basel III, Basel IV |
| Short-term funding of long-term assets | LCR, NSFR |
| No skin in the game | 5% risk retention |
| Short-term bonuses | Deferral, clawback, and bonus limits in some jurisdictions |
| Deposit-funded speculation | Volcker rule, Vickers ring-fencing, Liikanen proposals |
| Too big to fail | G-SIB surcharges, TLAC, living wills, resolution regimes |
| Untested tail scenarios | CCAR and DFAST stress tests |
| Mortgage abuses | Consumer Financial Protection Bureau; ability-to-repay rule |
| Reliance on ratings | Removal of rating references from U.S. rules; tighter agency oversight |

### 6.2 OTC derivatives
Before the crisis OTC markets were largely unregulated. Now:
- Most **standardized** OTC derivatives between financial institutions must clear through **CCPs**. Members post **initial margin** and **variation margin** and contribute to a **default fund**.
- For trades that remain **bilateral**, collateral arrangements between financial institutions are regulated rather than chosen by the parties.

**Trade-off.** A CCP nets exposures and mutualizes losses, but it concentrates risk in one institution and makes margin calls procyclical.

### 6.3 Business Snapshot 8.1: the Basel Committee

| Accord | Timing | Content |
|---|---|---|
| **Basel I** | 1988 | Capital for credit risk, with simple risk weights |
| Netting amendment | 1995 | Recognized netting of transactions |
| Market risk amendment | 1996, implemented 1998 | Capital for market risk |
| **Basel II** | Proposed 1999, implemented from 2007 | More complex credit-risk calculation; operational risk added |
| **Basel II.5** | During and after the crisis | **Higher capital for market risk** |
| **Basel III** | Published 2010, phased in to 2019 | More and better capital; **liquidity requirements** |
| **Basel IV** | Hull: to be implemented 2022–2027 | Revises Basel III; more emphasis on standardized approaches, less on internal models |

⚠️ **Three refinements to Hull's text**
1. Hull links the Committee's formation to the 1980s. It was actually established at the end of **1974**, after the Herstatt Bank failure. Its first capital accord came in 1988.
2. Banks are not literally "regulated by" the Committee. It has **no legal authority**. National regulators implement its standards, which is why timing and content differ by country.
3. **Basel IV timing has slipped.** The EU began applying most of the package in January 2025, and the UK plans January 2027. In the U.S., agencies re-proposed the rules in March 2026, and legal and news reports say a final rule was issued on 10 December 2026, effective 1 January 2028. I relied on secondary reports for that, so check the agencies' own releases.

### 6.4 Basel III in detail
**Capital (percent of risk-weighted assets)**

| Requirement | Level |
|---|---|
| Common equity Tier 1 (CET1) minimum | 4.5% |
| Tier 1 minimum | 6.0% |
| Total capital minimum | 8.0% |
| Capital conservation buffer (CET1) | 2.5%, making an effective CET1 of 7.0% |
| Countercyclical buffer | 0–2.5% |
| G-SIB surcharge | 1.0–3.5% |
| Leverage ratio (Tier 1 / total exposure, *not* risk-weighted) | 3% |

The leverage ratio is a backstop against the problem in Section 5.6. It ignores risk weights, so low-weight AAA positions still use capital.

**Liquidity**

$$\text{LCR} = \frac{\text{High-quality liquid assets}}{\text{Net cash outflows over 30 stressed days}} \ge 100\%$$

$$\text{NSFR} = \frac{\text{Available stable funding}}{\text{Required stable funding}} \ge 100\%$$

The LCR asks whether a bank can survive a one-month run. The NSFR asks whether long-term assets have long-term funding. Hull links both to over-reliance on short-term funding (Business Snapshot 4.2).

**Loss-absorbing debt**
- **CoCos** (contingent convertibles) convert to equity or are written down when a trigger is hit, such as a low CET1 ratio. They recapitalize the bank when it is weak without new issuance.
- **TLAC** (total loss-absorbing capacity) requires G-SIBs to hold equity plus bail-in debt of at least 18% of risk-weighted assets and 6.75% of leverage exposure. Creditors, rather than taxpayers, then fund a resolution.

Both are tranching applied to a bank's balance sheet: equity is first loss, then CoCos, then bail-in debt, then deposits.

**Basel IV's output floor:** risk-weighted assets from internal models cannot fall below 72.5% of the standardized figure once fully phased in.

**Securitization capital:** risk weights were raised, and **resecuritizations** now carry much higher weights than ordinary securitizations. Basel II.5 doubled the weight on AAA resecuritizations relative to AAA securitizations, a direct response to ABS CDOs.

### 6.5 Dodd–Frank, the Volcker rule and their equivalents
- **Dodd–Frank Act (2010)** created the Financial Stability Oversight Council, the Consumer Financial Protection Bureau, an orderly liquidation authority, living wills, and the OTC derivatives reforms.
- **Volcker rule:** restricts proprietary trading and similar activities by deposit-taking institutions. Market making and hedging are allowed, and separating these from proprietary trading is the hard part in practice.
- **Vickers (UK):** retail banking is **ring-fenced**, in force since 2019.
- **Liikanen (EU):** recommended separating proprietary trading and other high-risk activities. The resulting EU proposal was later withdrawn.

### 6.6 Skin in the game
U.S. and EU rules generally require securitizers to keep at least **5%** of the credit risk.

| Form of retention | Meaning | Alignment |
|---|---|---|
| **Vertical** | 5% of *every* tranche | Pro-rata loss: 5% of whatever investors lose |
| **Horizontal** | First-loss residual worth 5% of deal value | Strong at low losses, but nothing further to lose once it is wiped out |
| **Combination** | A mix totalling at least 5% | Intermediate |

*Example.* With a 13% pool loss on a $\$100$m deal, a vertical holder loses $0.05 \times 13 = \$0.65$m, while a holder of the first-loss $\$5$m loses all $\$5$m. Horizontal retention gives stronger screening incentives. But once losses pass 5% the holder may prefer to gamble.

In the U.S., **qualified residential mortgages** are exempt, as are managers of open-market CLOs following a 2018 court ruling. Retention also has limits as a cure. Several banks kept large "super-senior" positions and were badly hurt, so skin in the game helps only if the holder *understands* the risk.

### 6.7 Compensation
Bonuses are now more often spread over several years so that part can be **clawed back** if results disappoint. Some jurisdictions limit the size of bonuses. The EU caps variable pay at 100% of fixed pay, or 200% with shareholder approval. The UK removed its cap in 2023, partly because caps push up fixed pay, which cannot be clawed back.

### 6.8 Stress testing
- **CCAR** assesses large U.S. banks' capital planning, including dividends and buybacks.
- **DFAST** is the Dodd–Frank supervisory stress test under common severe scenarios.
- Since 2020 the stress-test result feeds into a **stress capital buffer**.

Stress tests address the specific failure of 2007: they *impose* a nationwide house price fall instead of asking a model how likely it is.

### 6.9 Costs and open questions
Hull notes that reform reduces bank profitability. Further debates concern migration of risk to **non-bank lenders**, reduced dealer market-making capacity, procyclical margin, and whether regulators are too reliant on standardized formulas after having been too reliant on internal models.


---

## 7. Advanced Extensions

### 7.1 Mathematical Tranching, Call-Spread Decomposition & Resecuritization Mapping

Let $L \in [0, 1]$ denote the cumulative fractional principal loss on the underlying asset pool. A tranche defined by **attachment point** $A$ and **detachment point** $D$ ($0 \le A < D \le 1$) absorbs pool losses in the corridor $[A, D]$.

#### Exact Tranche Loss as a Call Spread on Portfolio Loss
The dollar loss per $\$1$ of tranche notional is:
$$L_{[A, D]}(L) = \frac{\min\big(\max(L - A, 0),\, D - A\big)}{D - A} = \frac{\max(L - A, 0) - \max(L - D, 0)}{D - A}$$

This identity is fundamental in quantitative credit pricing (Hull Ch. 25):
- Buying protection on $[A, D]$ is **identical** to buying $1/(D-A)$ call options on portfolio loss $L$ struck at $A$ and selling $1/(D-A)$ call options struck at $D$ (a **bull call spread on $L$**).
- Equivalently, the **remaining principal fraction** $1 - L_{[A,D]}(L)$ is a **bear put spread** on $L$:
  $$1 - L_{[A,D]}(L) = \frac{\max(D - L, 0) - \max(A - L, 0)}{D - A}$$

#### Conservation of Loss (Sum Rule)
For any partition $0 = A_0 < A_1 < \dots < A_K = 1$ with tranche widths $w_k = A_k - A_{k-1}$:
$$\sum_{k=1}^K w_k\, L_{[A_{k-1}, A_k]}(L) = \sum_{k=1}^K \Big[\max(L - A_{k-1}, 0) - \max(L - A_k, 0)\Big] = L$$
Tranching *never* alters $\mathbb{E}[L]$—it only slices $L$ into nonlinear contingent pieces.

#### Double-Tranching Composition (ABS CDO & CDO-Squared)
Suppose every underlying ABS pool experiences the same loss $L$, and we take an ABS mezzanine tranche $[a, d]$ ($w_{\text{ABS}} = d - a$) as collateral for a CDO tranche $[x, y]$ (measured as fractions of the CDO collateral). Mapping the CDO tranche back onto the original mortgage pool loss $L$ gives:
$$A_{\text{eff}} = a + x(d - a), \qquad D_{\text{eff}} = a + y(d - a)$$
Because the composition of two piecewise-linear maps on a homogeneous pool is another piecewise-linear call spread, **an ABS CDO tranche on identical pools collapses to a single much narrower tranche $[A_{\text{eff}}, D_{\text{eff}}]$**:
- **ABS CDO Senior ($[0.35, 1.00]$ on ABS $[0.05, 0.20]$):**
  $$A_{\text{eff}} = 0.05 + 0.35(0.15) = \mathbf{10.25\%}, \qquad D_{\text{eff}} = 0.05 + 1.00(0.15) = \mathbf{20.00\%}$$
- **CDO-Squared Senior (Question 8.12 — $[0.35, 1.00]$ on CDO Mezz $[0.10, 0.35]$ on ABS $[0.05, 0.20]$):**
  First map CDO Mezz $[0.10, 0.35]$ onto $L$: $[0.05 + 0.10(0.15),\; 0.05 + 0.35(0.15)] = [6.50\%, 10.25\%]$ (width $3.75\%$).
  Next map CDO-Squared Senior $[0.35, 1.00]$ onto that corridor:
  $$A_{\text{eff}}^{(2)} = 6.50\% + 0.35(3.75\%) = \mathbf{7.8125\%}, \qquad D_{\text{eff}}^{(2)} = \mathbf{10.25\%}$$
  Look at the progression of "AAA" detachment corridors: $[20\%, 100\%]$ (ABS) $\to$ $[10.25\%, 20\%]$ (ABS CDO) $\to$ $[7.8125\%, 10.25\%]$ (CDO-squared)—completely non-overlapping, stacked directly underneath each other!

*(Note: When underlying pools are **heterogeneous**, $m = \frac{1}{N}\sum_{j=1}^N L_{[a,d]}(L_j) \neq L_{[a,d]}(\bar{L})$. Because $L_{[a,d]}$ is convex near $a$ and concave near $d$, dispersion across pools can push CDO losses up even when $\bar{L} < a$!)*

---

### 7.2 One-Factor Gaussian Copula (Vasicek / Li Model) & Why Correlation Moves Tranches in Opposite Directions

To price credit tranches quantitatively (developed further in Hull Ch. 24–25), the market standard prior to and during the crisis was the **One-Factor Gaussian Copula** (Vasicek 1987 / Li 2000).

#### Model Setup (Large Homogeneous Portfolio, LHP)
Each borrower $i \in \{1, \dots, N\}$ has a latent normalized asset-value / credit-worthiness index $X_i$ driven by one systematic macro factor $M \sim \mathcal{N}(0, 1)$ and an idiosyncratic shock $\varepsilon_i \sim \mathcal{N}(0, 1)$ (all independent):
$$X_i = \sqrt{\rho}\, M + \sqrt{1 - \rho}\, \varepsilon_i, \qquad \rho \in [0, 1)$$
Borrower $i$ defaults before horizon $T$ if $X_i \le \Phi^{-1}(p)$, where $p$ is the unconditional marginal default probability.

**Conditional on the macro state $M = m$**, defaults across borrowers are **independent**, and the conditional default probability is:
$$p(m) = \mathbb{P}(X_i \le \Phi^{-1}(p) \mid M = m) = \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{\rho}\, m}{\sqrt{1 - \rho}}\right)$$
By the Law of Large Numbers ($N \to \infty$), with constant $\text{LGD} = 1 - R$, the realized pool loss fraction is a deterministic function of $M$:
$$L(M) = \text{LGD} \cdot \Phi\!\left(\frac{\Phi^{-1}(p) - \sqrt{\rho}\, M}{\sqrt{1 - \rho}}\right)$$

#### Proof of Correlation Monotonicity (Section 5.3 Cross-Reference)
Consider how increasing $\rho$ changes the distribution of $L(M)$:
1. **Mean invariance:** Since $X_i \sim \mathcal{N}(0, 1)$ unconditionally for *every* $\rho$, $\mathbb{E}[L(M)] = \text{LGD} \cdot \mathbb{E}[\mathbf{1}_{\{X_i \le \Phi^{-1}(p)\}}] = \text{LGD} \cdot p$, independent of $\rho$.
2. **Stochastic spread (Second-Order Stochastic Dominance):** Let $Z(\rho, M) = \frac{\Phi^{-1}(p) - \sqrt{\rho}\,M}{\sqrt{1-\rho}}$. Note that $L(M)$ is strictly decreasing in $M$, and the variance of the probit score $\text{Var}(\frac{\sqrt{\rho}}{\sqrt{1-\rho}} M) = \frac{\rho}{1-\rho}$ increases strictly in $\rho$. More precisely, as $\rho$ rises from $\rho_1$ to $\rho_2$:
   - The density of $L$ becomes **more dispersed** (more probability mass near $L \approx 0$ and near $L \approx \text{LGD}$, less near the mean)—a **mean-preserving spread** in the distribution of $L$.
3. **Apply Jensen's Inequality / Convexity of Call & Concavity of Equity Payoffs:**
   - **Senior tranche** ($A$ well above $\mathbb{E}[L]$, $D = 1$): $L_{[A, 1]}(L) = \frac{\max(L - A, 0)}{1 - A}$ is a **convex** function of $L$ (a pure call option on $L$). By Jensen's inequality / second-order stochastic dominance, any mean-preserving spread **strictly increases** $\mathbb{E}[L_{[A,1]}(L)]$:
     $$\frac{\partial \mathbb{E}[L_{[A, 1]}]}{\partial \rho} > 0 \qquad (\text{Senior holder is short correlation})$$
   - **Equity tranche** ($A = 0$, $D$ small): $L_{[0, D]}(L) = \frac{\min(L, D)}{D} = 1 - \frac{\max(D - L, 0)}{D}$ is a **concave** function of $L$ (short a put on $L$, capped at 100% loss). By concavity, a mean-preserving spread **strictly decreases** $\mathbb{E}[L_{[0,D]}(L)]$:
     $$\frac{\partial \mathbb{E}[L_{[0, D]}]}{\partial \rho} < 0 \qquad (\text{Equity holder is long correlation})$$
   - **Mezzanine tranche** ($0 < A < D < 1$): $L_{[A,D]}(L)$ is convex around $A$ and concave around $D$, so $\frac{\partial \mathbb{E}[L_{[A,D]}]}{\partial \rho}$ changes sign depending on where $[A, D]$ sits relative to $\mathbb{E}[L]$.

#### Numerical Illustration (Python-Verified Vasicek LHP Model: $p = 5\%$, $\text{LGD} = 60\%$, Pool $\text{EL} = 3.0\%$)
Using Figure 8.3's capital structure (ABS: Equity $0\text{--}5\%$, Mezz $5\text{--}20\%$, Senior $20\text{--}100\%$; ABS CDO: $[10.25\%, 20\%]$; CDO-Squared Senior: $[7.8125\%, 10.25\%]$):

| Correlation $\rho$ | ABS Equity EL | ABS Mezz EL | ABS Senior EL (PD) | CDO Senior AAA EL (PD) | CDO² Senior AAA EL |
|---:|---:|---:|---:|---:|---:|
| **0.05** | 57.94% | 0.69% | 0.000% (0.00%) | 0.007% (0.07%) | 0.274% |
| **0.15** | 50.99% | 2.99% | 0.002% (0.06%) | 0.641% (2.37%) | 3.842% |
| **0.30** | 42.15% | 5.63% | 0.060% (0.95%) | 2.732% (6.05%) | 7.822% |
| **0.50** | 32.17% | 7.58% | 0.318% (2.90%) | 5.127% (8.47%) | 9.869% |

Look at the **$\rho = 0.15 \to 0.30$** regime shift:
- **ABS Senior AAA** expected loss stays tiny ($0.002\% \to 0.060\%$), consistent with Hull & White's finding that senior ABS AAAs had reasonable structural protection.
- **ABS CDO Senior AAA** expected loss jumps to **$2.732\%$** (and default probability hits **$6.05\%$**)—roughly **$45\times$** higher expected loss than ABS Senior at $\rho = 0.30$! And notice why the Gaussian copula underpriced tail risk further: normal tail dependence vanishes asymptotically ($\lim_{u \to 0} \mathbb{P}(U_2 < u \mid U_1 < u) = 0$ for $\rho < 1$), whereas real housing downturns exhibit strong **lower-tail dependence** (Student-$t$ copula / random recovery / stochastic correlation).

---

### 7.3 Embedded Put Option in Non-Recourse Mortgages & Strategic Default

In non-recourse jurisdictions, a mortgage with outstanding principal $B_t$ on a house of market value $H_t$ grants the homeowner an **American-style put option** with strike $B_t$ (minus transaction/relocation/credit-score friction $c_f$):
$$\text{Default threshold: } H_t < B_t - c_f \quad \iff \quad \text{LTV}_t = \frac{B_t}{H_t} > \frac{1}{1 - c_f/B_t}$$
From structural credit pricing (Merton 1974):
1. **Effective Recovery on Foreclosure:** Even if $H_t$ drops $35\%$ below $B_0$, foreclosure deadweight costs (vacant-property decay, legal fees, broker commissions, distressed auction discounts) mean the lender recovers $(1 - \delta)H_t$, explaining Hull's observation of **75% principal losses** when prices fell 35%.
2. **Double Optionality (Prepay + Put):** Borrowers are simultaneously long a **call on interest rates / house equity** (refinance/prepay when $H_t$ rises or rates fall) and long a **put on the house** (default when $H_t$ falls). Investors in non-agency subprime MBS are **short both options**—suffering negative convexity in *both* tails!

---

### 7.4 Credit Enhancement Mechanics: Excess Spread, OC, Reserve Accounts & Cash-Trap Triggers

Real subprime deals did not rely solely on sequential principal subordination. Four interlocking internal credit enhancements protected senior tranches:
1. **Subordination:** Junior tranches ($20\%$ in Fig. 8.1) absorb principal write-downs bottom-up.
2. **Excess Spread (Section 2.3):** Weighted-average mortgage coupon minus tranche coupons and servicing fees (e.g., $200\text{--}400\text{ bp}$/yr). Month-by-month, excess spread covers current-period charge-offs *before* principal subordination is touched. *(Fatal trap: excess spread vanishes when prepayments spike or teaser defaults surge, and is smaller than headline numbers once fixed-vs-floating swap hedges break!)*
3. **Overcollateralization (OC):** Pool asset principal exceeds total bond principal (e.g., $\$102\text{M}$ mortgages backing $\$100\text{M}$ notes $\implies \$2\text{M}$ initial OC buffer). Excess spread is often trapped to build OC up to a target ("turboing").
4. **OC / IC & Delinquency Triggers (Step-Down vs. Sequential Lockout):**
   - Initially deals pay principal **sequentially** (AAA first). After a seasoning period (e.g., 36 months), *if* cumulative losses and 60+ day delinquencies pass a clean test, amortization switches to **pro-rata** (releasing cash to mezzanine/equity).
   - **If a trigger breaches**, cash flows snap back to **strict sequential ("turbo" / cash-trap)**: mezzanine and equity interest/principal are diverted to pay down AAA principal faster, accelerating junior losses while shielding senior notes.

---

### 7.5 Leverage, Repo Haircut Spirals & Fire-Sale Amplification

Why did $\sim\$400\text{B}\text{--}\$500\text{B}$ of eventual subprime mortgage losses trigger a multi-trillion-dollar global solvency and liquidity freeze? **Margin and loss spirals** (Brunnermeier & Pedersen 2009):

Suppose a levered vehicle (SIV or broker-dealer) holds $\$100$ of ABS/CDO tranches funded with short-term repo at initial haircut $h_0 = 2\%$ (leverage $1/h_0 = 50\times$, equity $= \$2$, repo debt $= \$98$).
1. **Price drop + Haircut jump:** Market value drops $5\%$ to $\$95$, and repo lenders raise haircuts from $2\%$ to $h_1 = 20\%$ (maximum loan $= 0.80 \times 95 = \$76$).
2. **Equity & funding shock:** Even though equity is wiped out ($95 - 98 = -\$3$) or severely impaired, even at a milder $1\%$ price drop ($P = 99$, equity $= 1$, repo $= 98$), a haircut jump to $h_1 = 10\%$ cuts borrowing capacity to $0.90 \times 99 = \$89.10$, creating an immediate **$\$8.90$ cash shortfall**.
3. **Fire-sale feedback:** Forced liquidation of illiquid tranches into a dealer-constrained market drives prices down further, triggering mark-to-market losses across *every* mark-to-market institution (contagion channel 2) and pushing repo haircuts on private-label structured credit toward $50\text{--}100\%$ (funding freeze).

---

## 8. Complete Worked Solutions to All Practice Questions (8.1–8.12)

*(All calculations verified in Python against Hull 11th Ed., p. 215.)*

---

### Question 8.1
**Problem:** What are the numbers in Table 8.1 for a loss rate of (a) $12\%$ and (b) $15\%$?

**Solution:**
Recall Figure 8.3: ABS tranches are Equity $[0\%, 5\%]$, Mezzanine $[5\%, 20\%]$ (width $15\%$), Senior $[20\%, 100\%]$; ABS CDO tranches (built from ABS Mezz) are Equity $[0\%, 10\%]$, Mezzanine $[10\%, 35\%]$ (width $25\%$), Senior $[35\%, 100\%]$ (width $65\%$).

- **(a) Underlying asset loss $L = 12\%$:**
  1. **Losses to ABS Mezzanine tranche:** Equity absorbs the first $5\%$, leaving $12\% - 5\% = 7\%$ out of $15\%$:
     $$m = \frac{7\%}{15\%} = \mathbf{46.7\%}\quad (46.67\%)$$
  2. **Losses to ABS CDO Equity tranche ($0\text{--}10\%$):** $46.67\% > 10\% \implies \mathbf{100.0\%}$.
  3. **Losses to ABS CDO Mezzanine tranche ($10\text{--}35\%$):** $46.67\% > 35\% \implies \mathbf{100.0\%}$.
  4. **Losses to ABS CDO Senior tranche ($35\text{--}100\%$):** Absorbs $46.67\% - 35\% = 11.67\%$ out of $65\%$:
     $$\frac{46.6667\% - 35\%}{65\%} = \frac{7/15 - 0.35}{0.65} = \frac{0.116667}{0.65} = \mathbf{17.9\%}\quad (17.95\%)$$

- **(b) Underlying asset loss $L = 15\%$:**
  1. **Losses to ABS Mezzanine tranche:** Absorbs $15\% - 5\% = 10\%$ out of $15\%$:
     $$m = \frac{10\%}{15\%} = \mathbf{66.7\%}\quad (66.67\%)$$
  2. **Losses to ABS CDO Equity tranche:** $\mathbf{100.0\%}$.
  3. **Losses to ABS CDO Mezzanine tranche:** $\mathbf{100.0\%}$.
  4. **Losses to ABS CDO Senior tranche:**
     $$\frac{66.6667\% - 35\%}{65\%} = \frac{31.6667\%}{65\%} = \mathbf{48.7\%}\quad (48.72\%)$$

| Underlying Loss $L$ | ABS Mezz ($m$) | CDO Equity | CDO Mezz | CDO Senior (AAA) |
|---:|---:|---:|---:|---:|
| **12%** | 46.7% | 100.0% | 100.0% | **17.9%** (17.95%) |
| **15%** | 66.7% | 100.0% | 100.0% | **48.7%** (48.72%) |

---

### Question 8.2
**Problem:** Why do you think the increase in house prices during the 2000 to 2007 period is referred to as a bubble?

**Solution:**
An asset-price **bubble** occurs when prices detach from underlying economic fundamentals (such as household incomes, rents, and sustainable debt-service capacity) and are propelled by self-reinforcing credit expansion and speculative expectations of continued price appreciation. During 2000–2007:
1. Low interest rates (2002–2005) and relaxed subprime underwriting ("teaser" 2/28 ARMs, high LTVs, NINJA/liar loans) injected artificial purchasing demand into housing.
2. Rising prices made even bad loans look safe temporarily (borrowers could refinance or sell at a profit) and drew in speculators exploiting **non-recourse put options**.
3. Once teaser rates reset higher and marginal buyer inflows stalled in 2006–2007, demand collapsed and prices reverted sharply (Figure 8.4)—revealing that the 2000–2006 price surge was unsustainable.

---

### Question 8.3
**Problem:** Why did mortgage lenders frequently not check on information provided by potential borrowers on mortgage application forms during the 2000 to 2007 period?

**Solution:**
Because of the **originate-to-distribute** incentive structure (agency problem):
- Originators knew they would **securitize and sell** the mortgages quickly rather than hold the credit risk on their own balance sheets.
- Buyers of ABS pools priced and accepted mortgages largely on just two summary numbers: **FICO score** and **loan-to-value (LTV) ratio**. Income, employment, and assets reported on applications were treated as irrelevant to resale execution.
- Checking applications slowed volume and risked disqualifying borrowers—reducing origination fees—while rising house prices masked defaults anyway. Thus lenders asked *"Can we make a fee selling this mortgage?"* rather than *"Is this a good credit risk?"*

---

### Question 8.4
**Problem:** How were the risks in ABS CDOs misjudged by the market?

**Solution:**
Four compounding analytical errors caused widespread mispricing:
1. **Underestimating macro/housing correlation:** Market participants assumed U.S. house prices could not fall nationwide simultaneously and relied on benign historical correlation data from a rising market, ignoring that default correlations surge during stress.
2. **Equating tranche ratings with corporate bond ratings:** S&P/Fitch matched only *probability of loss* and Moody's matched only *expected loss*, ignoring loss severity and cliff risk. Investors treated a BBB ABS tranche as equivalent to a BBB corporate bond.
3. **Ignoring thin-tranche binary risk:** Mezzanine ABS tranches were often only $1\text{--}2\%$ wide (or $5\text{--}20\%$ in Hull's stylized figure), meaning pool losses easily caused **100% wipeout** across *all* BBB tranches simultaneously—unlike diversified BBB corporate bonds where recoveries keep portfolio losses well below $25\%$ even in severe recessions.
4. **Underestimating the second layer of leverage:** Repackaging mezzanine tranches shifted AAA attachment down (from $20\%$ to $10.25\%$ in Fig. 8.3) and compressed the detachment corridor (to $9.75\%$ wide), multiplying sensitivity to small errors in underlying default rates and correlations.

---

### Question 8.5
**Problem:** How is an ABS CDO created? What was the motivation to create ABS CDOs?

**Solution:**
- **Creation:** An SPV purchases a diversified pool of **mezzanine (typically BBB-rated) tranches** from many different underlying ABS deals (each backed by subprime mortgages or other loans) and re-tranches the cash flows from that pool into new Senior (AAA), Mezzanine (BBB), and Equity CDO tranches (Figure 8.3).
- **Motivation:** Senior (AAA) ABS tranches (~80% of a deal) and equity tranches (~5%) were easy to place with risk-averse institutions and hedge funds/originators, respectively, but **ABS mezzanine tranches (~15%) had few natural buyers** (too risky for AAA buyers, too low-yielding for equity buyers). Pooling them into an ABS CDO allowed structurers to manufacture another ~65% of AAA-rated paper ($65\% \times 15\% = 9.75\%$ of the original mortgages), turning ~90% of a subprime pool into salable AAA securities at higher yields than regular AAA corporate bonds.

---

### Question 8.6
**Problem:** Explain the impact of an increase in default correlation on the risks of the senior tranche of an ABS. What is its impact on the risks of the equity tranche?

**Solution:**
Total expected loss on the asset pool does not depend on correlation; higher default correlation spreads the distribution of total losses outward (making *both* very low defaults and very high joint defaults more probable):
- **Senior tranche (risk increases):** The senior tranche suffers losses only in the extreme right tail when defaults are unusually high. Higher correlation raises the probability of mass joint defaults, **increasing** the senior tranche's expected loss and risk.
- **Equity tranche (risk decreases):** The equity tranche already absorbs routine/average losses, and its loss is capped at $100\%$. Higher correlation increases the chance that very few defaults occur (leaving equity intact or lightly hit) while bad states merely cap equity at $100\%$ loss, thereby **reducing** the equity tranche's expected loss (though its survival is more all-or-nothing).

---

### Question 8.7
**Problem:** Explain why the AAA-rated tranche of an ABS CDO is more risky than the AAA-rated tranche of an ABS.

**Solution:**
Using Hull's Figure 8.3 benchmark (assuming identical pool losses $L$):
1. **Lower attachment point:** The ABS AAA tranche does not lose a dollar until pool losses exceed **$20\%$**; the ABS CDO AAA tranche begins losing money as soon as pool losses exceed **$10.25\%$**.
2. **Narrower loss corridor & faster wipeout:** At $L = 20\%$, the ABS AAA tranche still has **$0\%$ loss**, whereas the ABS CDO AAA tranche is **100% wiped out** (losing $10.26\%$ of principal per $1\%$ of pool loss across the $9.75\%$-wide corridor $[10.25\%, 20\%]$, vs. $1.25\%$ per $1\%$ for ABS AAA).
3. **Greater sensitivity to correlation & model error:** Resecuritization concentrates systematic macro/housing correlation exposure and creates extreme cliff risk—small underestimates of $p$ or $\rho$ leave ABS AAA untouched while destroying CDO AAA.

---

### Question 8.8
**Problem:** Explain why the end-of-year bonus is sometimes referred to as *"short-term compensation."*

**Solution:**
Because annual cash bonuses are typically evaluated on **current-year accounting or mark-to-market profits** and paid in full at year-end without multi-year deferral or clawbacks. This creates an asymmetric **short-horizon call option** for traders and managers:
- Strategies that earn steady upfront spreads/profits in years 1–2 (such as buying high-yielding ABS CDO tranches during a bubble) generate large immediate bonuses, while severe tail losses arriving in year 3 or 4 do not require returning prior bonuses (at worst costing the employee their job). This encourages taking tail risk and ignoring long-term bubble risks.

---

### Question 8.9
**Problem:** Add rows in Table 8.1 corresponding to losses on the underlying assets of (a) $2\%$, (b) $6\%$, (c) $14\%$, and (d) $18\%$.

**Solution:**
Using the Figure 8.3 waterfall ($m = \min(\max(L - 5\%, 0), 15\%)/15\%$; CDO Equity $0\text{--}10\%$; CDO Mezz $10\text{--}35\%$; CDO Senior $35\text{--}100\%$):

- **(a) $L = 2\%$:** Below ABS Equity's $5\%$ width $\implies m = 0.0\%$, so all CDO tranches lose **$0.0\%$**.
- **(b) $L = 6\%$:** $m = (6\% - 5\%)/15\% = 1/15 = \mathbf{6.7\%}$ ($6.67\%$).
  - CDO Equity: $6.67\% / 10\% = \mathbf{66.7\%}$.
  - CDO Mezz & Senior: $\mathbf{0.0\%}$.
- **(c) $L = 14\%$:** $m = (14\% - 5\%)/15\% = 9/15 = \mathbf{60.0\%}$.
  - CDO Equity: $\mathbf{100.0\%}$; CDO Mezz: $\mathbf{100.0\%}$.
  - CDO Senior: $(60\% - 35\%)/65\% = 25/65 = \mathbf{38.5\%}$ ($38.46\%$).
- **(d) $L = 18\%$:** $m = (18\% - 5\%)/15\% = 13/15 = \mathbf{86.7\%}$ ($86.67\%$).
  - CDO Equity: $\mathbf{100.0\%}$; CDO Mezz: $\mathbf{100.0\%}$.
  - CDO Senior: $(86.6667\% - 35\%)/65\% = 51.6667\%/65\% = \mathbf{79.5\%}$ ($79.49\%$).

| Underlying Loss $L$ | ABS Mezz ($m$) | CDO Equity | CDO Mezz | CDO Senior (AAA) |
|---:|---:|---:|---:|---:|
| **2%** | 0.0% | 0.0% | 0.0% | 0.0% |
| **6%** | 6.7% | 66.7% | 0.0% | 0.0% |
| **14%** | 60.0% | 100.0% | 100.0% | 38.5% |
| **18%** | 86.7% | 100.0% | 100.0% | 79.5% |

---

### Question 8.10
**Problem:** Suppose that the principal assigned to the senior, mezzanine, and equity tranches is $70\%$, $20\%$, and $10\%$ for both the ABS and the ABS CDO in Figure 8.3. What difference does this make to Table 8.1?

**Solution:**
Here both structures have Equity $[0\%, 10\%]$, Mezzanine $[10\%, 30\%]$ (width $20\%$), and Senior $[30\%, 100\%]$ (width $70\%$).
- ABS Mezz loss rate: $m = \frac{\min(\max(L - 10\%, 0), 20\%)}{20\%}$.
- CDO Senior attachment in terms of $L$: $L^* = 10\% + 0.30(20\%) = \mathbf{16.0\%}$ (detachment at $30\%$).

Compute each original Table 8.1 row ($L = 10\%, 13\%, 17\%, 20\%$):
- **$L = 10\%$:** Absorbed entirely by ABS Equity $\implies m = \mathbf{0.0\%}$, CDO Equity $= \mathbf{0.0\%}$, CDO Mezz $= \mathbf{0.0\%}$, CDO Senior $= \mathbf{0.0\%}$.
- **$L = 13\%$:** $m = (13\% - 10\%)/20\% = 3/20 = \mathbf{15.0\%}$.
  - CDO Equity ($0\text{--}10\%$): $\mathbf{100.0\%}$.
  - CDO Mezz ($10\text{--}30\%$): $(15\% - 10\%)/20\% = \mathbf{25.0\%}$.
  - CDO Senior ($30\text{--}100\%$): $\mathbf{0.0\%}$.
- **$L = 17\%$:** $m = (17\% - 10\%)/20\% = 7/20 = \mathbf{35.0\%}$.
  - CDO Equity: $\mathbf{100.0\%}$; CDO Mezz: $\mathbf{100.0\%}$.
  - CDO Senior: $(35\% - 30\%)/70\% = 5/70 = \mathbf{7.1\%}$ ($7.14\%$).
- **$L = 20\%$:** $m = (20\% - 10\%)/20\% = 10/20 = \mathbf{50.0\%}$.
  - CDO Equity: $\mathbf{100.0\%}$; CDO Mezz: $\mathbf{100.0\%}$.
  - CDO Senior: $(50\% - 30\%)/70\% = 20/70 = \mathbf{28.6\%}$ ($28.57\%$).

| Underlying Loss $L$ | ABS Mezz ($m$) | CDO Equity | CDO Mezz | CDO Senior (AAA) |
|---:|---:|---:|---:|---:|
| **10%** | 0.0% | 0.0% | 0.0% | 0.0% |
| **13%** | 15.0% | 100.0% | 25.0% | 0.0% |
| **17%** | 35.0% | 100.0% | 100.0% | 7.1% |
| **20%** | 50.0% | 100.0% | 100.0% | 28.6% |

**Summary of impact:** Thicker junior cushions ($10\%$ equity + $20\%$ mezz instead of $5\% + 15\%$, and $70\%$ senior instead of $80\%/65\%$) dramatically reduce losses across all four Table 8.1 scenarios—CDO Senior loses $0\%$ at $10\%$ and $13\%$, and only $28.6\%$ (instead of $100\%$) at $20\%$ pool loss.

---

### Question 8.11
**Problem:** *"Resecuritization was a badly flawed idea. AAA tranches created from the mezzanine tranches of ABSs are bound to have a higher probability of default than the AAA-rated tranches of ABSs."* Discuss this point of view.

**Solution:**
This statement is **not strictly true in general as a mathematical theorem**—it depends on **how thick the junior tranches of the ABS CDO are** (and the default correlation across the underlying ABS pools)!
- **Counterexample (why it's not *bound* to be riskier):** In Figure 8.3, if the ABS CDO's senior tranche were allocated only $30\%$ of the CDO (meaning CDO Equity + Mezzanine absorb $70\%$ of the ABS Mezz losses) rather than $65\%$, then CDO Senior would attach at $L^* = 5\% + 0.70(15\%) = 15.5\%$—still below $20\%$ on identical pools, *or* if the ABS Mezz itself were $[10\%, 30\%]$ and CDO Senior took $[55\%, 100\%]$, $L^*$ would be $10\% + 0.55(20\%) = 21\% > 20\%$! Moreover, if underlying ABS pools were genuinely uncorrelated across distinct asset classes (e.g., prime auto loans + credit cards + diversified corporate loans), pooling mezzanine tranches could provide real diversification.
- **Why it WAS badly flawed in 2005–2007 subprime practice:**
  1. Structurers pushed CDO Senior sizes up to $65\text{--}80\%$ of narrow ($1\text{--}2\%$ wide) subprime BBB tranches so total AAA issuance hit ~90%+ of the mortgage pool—making $L^*$ far *lower* than ABS AAA's attachment point.
  2. All underlying subprime pools shared the **same systematic U.S. housing factor**, so diversification across pools largely vanished in a downturn, leaving CDO AAA tranches vastly riskier (both in PD and in binary loss severity) than ABS AAA tranches.

---

### Question 8.12
**Problem:** Suppose that mezzanine tranches of the ABS CDOs, similar to those in Figure 8.3, are resecuritized to form a *"CDO squared."* As in Figure 8.3, $65\%$ of principal is allocated to a AAA tranche, $25\%$ to a BBB tranche, and $10\%$ to the equity tranche. How high does the loss percentage have to be on the underlying assets for losses to be experienced by a AAA-rated tranche created in this way? (Assume every underlying ABS portfolio experiences the same loss rate.)

**Solution:**
Trace the waterfall upward from the CDO-squared AAA tranche back to the underlying asset pool loss $L$:
1. **CDO-squared Senior (AAA) tranche:** Attaches after the CDO-squared Equity ($10\%$) and BBB ($25\%$) tranches are exhausted—i.e., when losses on its collateral (the **ABS CDO Mezzanine tranches**) exceed:
   $$10\% + 25\% = 35\%$$
2. **ABS CDO Mezzanine tranche:** Covers losses on its collateral (the ABS Mezzanine tranches) from $10\%$ to $35\%$ (a width of $25\%$). A $35\%$ loss on the ABS CDO Mezzanine tranche occurs when the ABS Mezzanine loss rate $m$ reaches:
   $$m = 10\% + 0.35 \times 25\% = 10\% + 8.75\% = 18.75\%$$
3. **ABS Mezzanine tranche:** Covers underlying asset pool losses from $5\%$ to $20\%$ (a width of $15\%$). An $18.75\%$ loss on the ABS Mezzanine tranche occurs when the underlying pool loss $L$ reaches:
   $$L^{**} = 5\% + 0.1875 \times 15\% = 5\% + 2.8125\% = \mathbf{7.8125\%}$$

*(And note how fast it wipes out: at $L = 10.25\%$—the exact threshold where the first-generation ABS CDO AAA tranche only **begins** to lose its first dollar—this CDO-squared AAA tranche is already **100% wiped out**!)*

---

## 9. Common Traps

1. **Confusing tranche-share losses with pool-share losses:** In Figure 8.3, at $L = 13\%$, ABS Mezz loses $8\%$ of *pool principal*, which is $8/15 = 53.3\%$ of *tranche principal*. Always divide dollar tranche loss by tranche width $(D - A)$.
2. **Assuming $L_{\text{CDO}} = \text{waterfall}(L_{\text{avg}})$ across heterogeneous pools:** Because tranche payoffs are nonlinear, averaging pool losses first and tranching second understates senior CDO risk whenever pools disperse across the mezzanine threshold.
3. **Treating "AAA" as a complete risk metric:** S&P/Fitch match default probability and Moody's matches expected loss, leaving **loss severity given default** (cliff risk) and **correlation sensitivity** unconstrained.
4. **Conflating credit loss with mark-to-market liquidity loss:** As AIG and AAA-RMBS holders discovered in 2007–2008, even securities with low eventual principal write-downs can trigger fatal margin calls when market prices drop and repo haircuts jump.
5. **Thinking higher default correlation increases equity tranche risk:** Higher $\rho$ helps equity ($\partial \text{EL}_{\text{Eq}} / \partial \rho < 0$) and hurts senior ($\partial \text{EL}_{\text{Sr}} / \partial \rho > 0$), because total pool expected loss is invariant to $\rho$.
6. **Forgetting the prepayment vs. default option asymmetry on non-recourse mortgages:** Investors in unguaranteed subprime MBS are short *both* a prepayment call (rates down / prices up) and a default put (prices down).

---

## 10. Formula Sheet

| Concept | Formula |
|---|---|
| **Tranche fractional loss** | $L_{[A,D]}(L) = \dfrac{\min(\max(L - A, 0),\, D - A)}{D - A} = \dfrac{\max(L - A, 0) - \max(L - D, 0)}{D - A}$ |
| **Loss conservation across tranches** | $\sum_{k=1}^K (A_k - A_{k-1})\, L_{[A_{k-1}, A_k]}(L) = L$ |
| **Weighted-average promised spread** | $\bar{s} = \sum_{k=1}^K w_k s_k$ |
| **Two-layer ABS CDO effective corridor** *(homogeneous pools)* | $A_{\text{eff}} = a + x(d - a), \qquad D_{\text{eff}} = a + y(d - a)$ |
| **Three-layer CDO² attachment** *(homogeneous pools)* | $L^{**} = a + \big[x_1 + x_2(y_1 - x_1)\big](d - a)$ |
| **One-factor Gaussian copula latent variable** | $X_i = \sqrt{\rho}\,M + \sqrt{1 - \rho}\,\varepsilon_i, \quad M, \varepsilon_i \stackrel{\text{iid}}{\sim} \mathcal{N}(0,1)$ |
| **Conditional default probability & LHP loss** | $p(m) = \Phi\!\left(\dfrac{\Phi^{-1}(p) - \sqrt{\rho}\,m}{\sqrt{1 - \rho}}\right), \qquad L(m) = \text{LGD}\cdot p(m)$ |
| **Basel III Liquidity Ratios** | $\text{LCR} = \dfrac{\text{HQLA}}{\text{30-day stressed net outflows}} \ge 100\%, \qquad \text{NSFR} = \dfrac{\text{ASF}}{\text{RSF}} \ge 100\%$ |

---

## 11. Mastery Checklist & Self-Test Synthesis

- [ ] I can compare **originate-to-hold** vs. **originate-to-distribute** incentives and explain why an SPV provides bankruptcy remoteness and true sale.
- [ ] I can trace both the **interest waterfall** and **principal waterfall** (Fig. 8.1–8.2) and verify weighted-average promised spread vs. excess spread.
- [ ] I can compute any row of **Table 8.1** (and variations like Q8.1, Q8.9, Q8.10) from scratch and derive the exact attachment/detachment corridors for an **ABS CDO** ($10.25\text{--}20\%$) and **CDO-squared** ($7.8125\text{--}10.25\%$, Q8.12).
- [ ] I can explain the **non-recourse mortgage put option**, teaser-rate resets (2/28 ARMs), NINJA/liar loans, and why foreclosure losses reached $75\%$ on a $35\%$ price drop.
- [ ] I can prove mathematically using convexity/concavity why **higher default correlation $\rho$ decreases equity expected loss and increases senior expected loss**.
- [ ] I can explain why rating agencies' criteria (PD for S&P/Fitch, EL for Moody's) failed on **thin mezzanine tranches**, why **ABS CDO AAA** collapsed far harder than **ABS AAA**, and how **regulatory arbitrage** cut capital by ~64% in pre-crisis rules.
- [ ] I can trace how subprime losses escalated into a **systemic liquidity crisis** (ABCP/SIVs, Northern Rock, monolines, Bear Stearns, Lehman, AIG collateral triggers, Reserve Primary Fund, LIBOR–OIS $364\text{ bp}$, TED $>450\text{ bp}$).
- [ ] I can summarize the **post-crisis regulatory architecture**: CCP/margin rules, Basel I $\to$ II $\to$ II.5 $\to$ III $\to$ IV (CET1, leverage ratio, LCR/NSFR, CoCos, TLAC, 72.5% output floor), Dodd–Frank/Volcker/Vickers, 5% risk retention, bonus clawbacks, and CCAR/DFAST.

---

## 12. Sources Beyond Hull

- **Brunnermeier, M. K., & Pedersen, L. H. (2009).** *"Market Liquidity and Funding Liquidity."* *Review of Financial Studies*, 22(6), 2201–2238. *(Formalizes margin and loss spirals.)*
- **Cordell, L., Huang, Y., & Williams, M. (2012).** *"Collateral Damage: Sizing and Assessing the Subprime CDO Crisis."* Federal Reserve Bank of Philadelphia Working Paper 11-30/R.
- **Hull, J. C., & White, A. (2010).** *"The Risk of Tranches Created from Mortgages."* *Financial Analysts Journal*, 66(5), 54–67.
- **Hull, J. C., & White, A. (2012).** *"Ratings Arbitrage and Structured Products."* *Journal of Derivatives*, 20(1), 80–86.
- **Keys, B. J., Mukherjee, T., Seru, A., & Vig, V. (2010).** *"Did Securitization Lead to Lax Screening? Evidence from Subprime Loans."* *Quarterly Journal of Economics*, 125(1), 307–362.
- **Li, D. X. (2000).** *"On Default Correlation: A Copula Function Approach."* *Journal of Fixed Income*, 9(4), 43–54.
- **Ospina, J., & Uhlig, H. (2018).** *"Mortgage-Backed Securities and the Financial Crisis of 2008: A Post Mortem."* NBER Working Paper 24509.
- **Vasicek, O. (1987).** *"Probability of Loss on Loan Portfolio."* KMV Corporation (and *"The Distribution of Loan Portfolio Value,"* *Risk*, Dec. 2002).

---

*End of Chapter 8 Mastery Guide.*
