# Chapter 35: Energy and Commodity Derivatives — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 35 (pp. 785–801)

> **Chapter Thesis:** Two ideas carry the chapter. (1) A commodity's spot price is not a freely storable investment asset, so its risk-neutral drift is not $r$. It must be **read from the futures curve**, usually with mean reversion, seasonality and sometimes jumps added. (2) Weather and catastrophe losses carry **no systematic risk**, so real-world and risk-neutral expectations coincide and **historical data can be used directly** for pricing.

---

## Table of Contents

1. [Big Picture, Notation & Equation Map](#1-big-picture-notation--equation-map)
2. [Section 35.1 — Agricultural Commodities](#2-section-351--agricultural-commodities)
3. [Section 35.2 — Metals](#3-section-352--metals)
4. [Section 35.3 — Energy Products](#4-section-353--energy-products)
5. [Section 35.4 — Modeling Commodity Prices](#5-section-354--modeling-commodity-prices)
6. [Section 35.5 — Weather Derivatives](#6-section-355--weather-derivatives)
7. [Section 35.6 — Insurance Derivatives](#7-section-356--insurance-derivatives)
8. [Section 35.7 — Pricing Weather and Insurance Derivatives](#8-section-357--pricing-weather-and-insurance-derivatives)
9. [Section 35.8 — How an Energy Producer Can Hedge Risks](#9-section-358--how-an-energy-producer-can-hedge-risks)
10. [Advanced Quantitative Extensions & Practitioner Topics](#10-advanced-quantitative-extensions--practitioner-topics)
11. [Complete Worked Solutions to All Practice Questions (35.1–35.16)](#11-complete-worked-solutions-to-all-practice-questions-3513516)
12. [Python Toolkit](#12-python-toolkit)
13. [Formula Sheet, Pitfalls & Mastery Checklist](#13-formula-sheet-pitfalls--mastery-checklist)

---

## 1. Big Picture, Notation & Equation Map

### 1.1 Which Approach Prices What?

```
                    What is the underlying?
                             |
        +--------------------+---------------------+
        |                                          |
   Commodity price                        Weather or CAT losses
   (systematic risk possible)             (no systematic risk)
        |                                          |
   Is only the price at one               Estimate expected payoff
   date T needed (European)?              from HISTORICAL data,
        |                                 discount at risk-free rate
   +----+-----------------+
   | yes                  | no (American, swing, path-dependent)
   |                      |
 Black's model with    Model the SPOT process:
 F(T) and the vol to T  drift fitted to futures curve
                        + mean reversion, seasonality, jumps
                        -> trinomial tree or Monte Carlo
```

A European option on the spot with maturity $T$ has the same payoff as a European option on a futures contract that also matures at $T$, because the futures price converges to spot. That is why Black's model (Chapter 18) is enough for European options. Anything that depends on the spot price at *several* dates needs a full process.

### 1.2 The Commodities Compared

| | Agricultural | Investment metals (gold, silver) | Consumption metals (copper) | Oil | Natural gas | Electricity |
|---|---|---|---|---|---|---|
| Storable? | Costly, limited time | Easily | Easily | Yes | Yes, costly | **Essentially no** |
| Seasonal? | Yes | No | No | Mild | Yes | Yes, strongly |
| Mean reversion? | Some | **No** (arbitrage) | Some | Yes | Yes | Very fast |
| Jumps? | Yes, supply shocks | Rare | Rare | Occasional | Yes, demand shocks | **Extreme** |
| Weather matters? | Supply side | No | No | Little | Demand side | Demand side |

*The "Mild", "Rare" and "Occasional" entries are general market characterizations, not statements from Hull.*

### 1.3 Notation

| Symbol | Meaning |
|---|---|
| $S,\ S(t)$ | Spot price of the commodity |
| $F(t)$ | Futures price today for maturity $t$ |
| $F(t,T)$ | Futures price at time $t$ for maturity $T$ (Section 10) |
| $\hat E$ | Expectation in the traditional risk-neutral world |
| $\mu(t)$ | Risk-neutral expected growth rate in the simple model |
| $\theta(t)$ | Drift function that fits the futures curve |
| $a$ | Mean reversion rate; the half-life is $\ln2/a$ |
| $\sigma$ | Volatility of the spot price |
| $X$ | Driftless mean-reverting variable, $X(0)=0$ |
| $\alpha_i$ | Displacement of tree nodes at time step $i$ |
| $y$ | Convenience yield |
| $l$ | Metal lease rate (Section 3.3) |
| HDD, CDD | Heating and cooling degree days |

### 1.4 Concordance

| Hull reference | Content | In this guide |
|---|---|---|
| Eq. (35.1), Examples 35.1, 35.2 | Simple process, live cattle | [5.1](#51-a-simple-process) |
| Eqs. (35.2), (35.3) | Mean reversion | [5.2](#52-mean-reversion) |
| Figures 35.1, 35.2 | Trinomial tree | [5.3](#53-building-the-tree-step-by-step) |
| Example 35.3, Figure 35.3 | American put | [5.4](#54-example-353-an-american-put-on-the-spot-price) |
| Interpolation and seasonality | Seasonal factors | [5.5](#55-interpolation-and-seasonality) |
| Jumps, other models | Jumps, Gibson–Schwartz, Eydeland–Geman | [5.6](#56-jumps)–[5.7](#57-other-models) |
| Example 35.4 | Option on HDD | [8.2](#82-example-354-an-hdd-call) |

> **Precision note.** Every number was recomputed at full precision in Python, then rounded. One printed value in Hull does not follow from his own figures; see [Section 5.4](#54-example-353-an-american-put-on-the-spot-price). Sections marked *(beyond Hull)* are additions to the textbook.

---

## 2. Section 35.1 — Agricultural Commodities

**Coverage.** Grown products (corn, wheat, soybeans, cocoa, coffee, sugar, cotton, frozen orange juice) and livestock (cattle, hogs, pork bellies).

### 2.1 The Stocks-to-Use Ratio
$$\text{Stocks-to-use}=\frac{\text{year-end inventory}}{\text{annual usage}}\qquad\text{(typically 20\%–40\%)}$$

**Low ratio → high volatility.** Inventory is a shock absorber. With plenty in storage, a poor harvest is met by drawing down stocks. With little in storage, price is the only thing left that can balance supply and demand, so it must move further.

### 2.2 Four Features to Model

| Feature | Economic cause |
|---|---|
| **Mean reversion** | High prices attract production and low prices discourage it, so supply pulls price back |
| **Seasonality** | Harvests are periodic, while storage is expensive and time-limited |
| **Seasonal volatility** | Highest *before* harvest, when crop size is uncertain; falls once it is known |
| **Jumps** | Weather during the growing season: Brazilian frost (coffee), Florida hurricane (orange juice) |

**Chain of dependence:** weather → corn price → feed cost → livestock prices and slaughter timing.

---

## 3. Section 35.2 — Metals

Metals are not weather-dependent, not seasonal, divisible, and relatively easy to store.

| | Investment assets | Consumption assets |
|---|---|---|
| Examples | Gold, silver | Copper |
| Who holds them? | Some holders purely for investment | Almost all for use in manufacturing |
| Mean-reverting model? | **No** | Possibly |

### 3.1 Why Investment Metals Cannot Mean-Revert Predictably
Suppose gold were known to be pulled down from high prices. Investors holding it purely as an investment would sell and buy back later. That selling removes the predictable fall. More formally, for an investment asset with storage cost rate $u$, arbitrage fixes the futures price at $F(T)=Se^{(r+u)T}$, so the risk-neutral drift must be $r+u$ **whatever the level of $S$**. There is no room for a drift that depends on $\ln S$.

For copper, holders need the metal for production and will not sell inventory just because futures are cheap. The arbitrage only gives $F\le Se^{(r+u)T}$, and the slack is the **convenience yield**. A convenience yield that rises with $S$ produces mean reversion.

### 3.2 Drivers of Price and Volatility
- **Short term:** inventory levels, and exchange rates when the producing country differs from the quotation currency.
- **Long term:** usage trends, new sources, extraction methods, geopolitics, cartels, environmental regulation.
- **Recycling:** Hull's illustration is 10% of a metal returning to the market over the next 20 years.

### 3.3 Metal Lease Rates *(beyond Hull)*
Central banks and other large holders **lend** gold and silver, and borrowers (refiners, fabricators, dealers hedging miners' forward sales) pay a **lease rate** $l$ for the use of the metal. It plays the role that a dividend yield plays for a stock: someone who holds metal instead of lending it gives up $l$.

**The arbitrage.** Borrow $S(0)$ at the repo rate $r$, buy the metal, lend it out until $t$, and sell it forward. With storage netted into $l$:
$$\boxed{F(t)=S(0)\,e^{(r-l)t}\qquad\Longleftrightarrow\qquad l=r-\frac1t\ln\frac{F(t)}{S(0)}}$$

**How $l$, $r$ and $y$ connect.** Write $f=\frac1t\ln[F(t)/S(0)]$ for the **forward (metal swap) rate**, the rate for borrowing dollars against metal.
- $l=r-f$: the lease rate is the repo rate minus the forward rate.
- With convenience yield $y$ and storage cost $u$, the general cost-of-carry formula is $F(t)=S(0)e^{(r+u-y)t}$, so $l=y-u$. The lease rate is the **net convenience yield**, made observable because the metal can be lent.

> ⚠️ **A notation trap.** The relation is sometimes quoted as $l=r-y$. That is right only if $y$ means the *forward rate* $f$. If $y$ is the convenience yield, combining $l=r-y$ with $F=S(0)e^{(r-l)t}$ would give $F=S(0)e^{yt}$, a curve that *rises* with the convenience yield, which is backward.

**Example.** Gold at $S(0)=\$1{,}800$, $r=3\%$, 1-year maturity:

| Lease rate $l$ | 1-year forward | Curve |
|---:|---:|---|
| 0.5% (metal plentiful) | $\$1{,}845.57$ | Contango |
| 5% (metal scarce) | $\$1{,}764.36$ | Backwardation |

- **Shape of the curve:** contango when $l<r$, backwardation when $l>r$. For gold $l$ is normally small, so contango is the usual case.
- **Link to Section 3.1:** the formula there, $Se^{(r+u)T}$, is the case with no lease income ($l=-u$). In general the risk-neutral drift is $r-l$. The conclusion stands: provided $l$ does not depend systematically on $S$, the drift does not depend on $\ln S$ and there is no mean reversion.

---

## 4. Section 35.3 — Energy Products

All three are plausibly mean reverting: a high price reduces consumption and increases production, and a low price does the opposite.

### 4.1 Crude Oil
- The largest commodity market. Hull quotes demand of about 90 million barrels a day.
- **Benchmarks:** Brent (North Sea) and West Texas Intermediate (WTI). Grades vary by gravity and sulfur content.
- **OTC:** virtually every equity-style derivative exists, including ten-year fixed-for-floating swaps.

| Futures contract | Size | Settlement |
|---|---|---|
| Brent crude (ICE) | 1,000 barrels | Has a **cash settlement** option |
| Light sweet crude (CME Group) | 1,000 barrels | **Physical delivery** |
| Heating oil, gasoline (CME Group) | 42,000 gallons | Delivery |

> *Check:* a barrel is 42 gallons, so 42,000 gallons is also 1,000 barrels. This makes crack-spread hedges (crude against products) easy to size.

### 4.2 Natural Gas
- Deregulated in the 1980s and 1990s, so the supplier is not necessarily the producer.
- **Typical OTC contract:** a specified amount delivered at a **roughly uniform rate over one month**. The seller usually moves the gas through pipelines to the agreed location.
- **CME Group futures:** 10,000 million British thermal units, physically delivered to a hub in Louisiana at a roughly uniform rate during the month.
- **Demand:** winter heating, plus summer air-conditioning through gas-fired electricity.

**Seasonal storage *(beyond Hull)*.** In North America gas is typically injected from April to October and withdrawn from November to March, so winter futures usually trade above summer futures. A storage facility is an option on this **calendar spread**:
- *Intrinsic value:* buy summer futures, sell winter futures and lock in the spread, less injection, withdrawal and financing costs.
- *Extrinsic value:* the right to re-optimize as the curve moves, subject to limits on capacity and flow rates.

Limited storage is also why the winter–summer spread is not arbitraged away: gas can be carried *forward* in time, never back.

**Locational basis *(beyond Hull)*.** The Louisiana hub in the CME contract is **Henry Hub**. Gas elsewhere trades at
$$\text{basis}=\text{regional hub price}-\text{Henry Hub price}$$
Basis reflects pipeline cost and, above all, *congestion*. It can become very large at a demand center in a cold spell and negative in a producing region that lacks pipeline capacity. A Henry Hub hedge therefore leaves basis risk, which is covered with **basis swaps**. A pipeline between two hubs is a strip of options on the price difference, and can be valued like the spreads in [Section 10.4](#104-spark-and-crack-spreads-kirks-approximation-beyond-hull).

### 4.3 Electricity
**The defining fact is that it cannot easily be stored.** Pumping water uphill to a hydroelectric plant is the closest substitute. Consequences:

1. Supply and demand must match *at every moment*, with supply capped by plant capacity.
2. No inventory absorbs a shock, so price spikes. Heat waves have raised spot prices by as much as **1,000%** for short periods.
3. No cash-and-carry arbitrage links the prices on different dates. Power for July and power for August are, economically, different commodities.
4. Prices are regional. The United States has about 140 **control areas**; only excess power is sold between them, subject to transmission capacity, cost and losses.

**Contract blocks**

| Contract | Days | Hours |
|---|---|---|
| $5\times8$ | Monday–Friday | Off-peak: 11 p.m. to 7 a.m. |
| $5\times16$ | Monday–Friday | On-peak: 7 a.m. to 11 p.m. |
| $7\times24$ | Every day | Around the clock |

**Exercise styles**

| Style | Decision | What it is |
|---|---|---|
| **Daily exercise** | Each day, with one day's notice | A strip of separate daily options |
| **Monthly exercise** | Once, at the start of the month | One option on the whole month's power |

Daily exercise is worth at least as much, because its holder can copy any monthly decision. Question 35.12 shows how large the gap can be.

### 4.4 Swing (Take-and-Pay) Options
Used for electricity and natural gas. The contract sets a minimum and maximum purchase **for each day** and **for the month in total**, at a fixed price. The holder can change ("swing") the rate of purchase, usually with a limit on the number of changes. A numerical valuation is in [Section 10.5](#105-valuing-a-swing-option-beyond-hull).

### 4.5 Spark and Dark Spreads *(beyond Hull)*
A generator's margin per MWh of electricity is the power price less the cost of the fuel burned to make it. With fuel measured in MWh of heat content and thermal efficiency $\eta$, the **heat rate** is $H=1/\eta$:

| Spread | Plant | Formula |
|---|---|---|
| **Spark** | Gas | $P_{\text{power}}-H_{\text{gas}}P_{\text{gas}}$ |
| **Dark** | Coal | $P_{\text{power}}-H_{\text{coal}}P_{\text{coal}}$ |
| **Clean spark / clean dark** | Either | The above, less (emissions in tonnes per MWh) × (carbon price) |

**Example (illustrative inputs).** Power at $\$75$/MWh, coal at $\$100$/tonne containing 6.978 MWh of heat per tonne, $\eta=36\%$, emissions of 0.34 tonnes of CO₂ per MWh of heat, carbon at $\$20$/tonne.
- Coal burned: $1/(6.978\times0.36)=0.398$ tonnes per MWh, costing $\$39.81$. **Dark spread** $=75-39.81=\$35.19$.
- Emissions: $0.34/0.36=0.944$ tonnes per MWh, costing $\$18.89$. **Clean dark spread** $=\$16.30$.

Coal emits more than twice as much CO₂ per MWh of power as an efficient gas plant, so a higher carbon price hurts dark spreads more than spark spreads and causes **fuel switching** from coal to gas. The *option* to run only when the spread is positive is valued in [Section 10.4](#104-spark-and-crack-spreads-kirks-approximation-beyond-hull); for coal, replace $F_2$ by the coal cost per MWh and include carbon and other operating costs in $K$.

---

## 5. Section 35.4 — Modeling Commodity Prices

**Starting point.** From Section 18.6, the futures price is the expected future spot price in the traditional risk-neutral world:
$$F(t)=\hat E[S(t)]$$
Every model below is **calibrated to this**. We never have to estimate the real-world drift.

### 5.1 A Simple Process
$$\frac{dS}{S}=\mu(t)\,dt+\sigma\,dz\tag{35.1}$$
Then $F(t)=\hat E[S(t)]=S(0)e^{\int_0^t\mu(\tau)d\tau}$. Taking logs and differentiating:
$$\boxed{\mu(t)=\frac{\partial}{\partial t}\ln F(t)}$$

The drift is the **slope of the log futures curve**: positive in contango, negative in backwardation.

#### Example 35.1: live cattle futures

| Maturity | Aug 2021 | Oct 2021 | Dec 2021 | Feb 2022 | Apr 2022 | Jun 2022 |
|---|---:|---:|---:|---:|---:|---:|
| Price (cents/lb) | 62.20 | 60.60 | 62.70 | 63.37 | 64.42 | 64.40 |
| Growth from previous (2 months) | | −2.61% | **3.41%** | 1.06% | 1.64% | −0.03% |
| Annualized | | −15.6% | **20.4%** | 6.4% | 9.9% | −0.2% |

For October to December: $\ln(62.70/60.60)=0.034$ per two months, or $6\times0.0341=20.4\%$ per year.

> These are *risk-neutral* growth rates. They are not forecasts, because they also contain any risk premium.

#### Example 35.2: a cattle-breeding investment
Invest $\$100{,}000$ now and $\$20{,}000$ at 3, 6 and 9 months. Expect 300,000 extra pounds of cattle in one year. The 1-year futures price is 64.40 cents and $r=10\%$. In thousands of dollars:
$$-100-20e^{-0.1\times0.25}-20e^{-0.1\times0.5}-20e^{-0.1\times0.75}+300\times0.644\,e^{-0.1\times1}=\mathbf{17.729}$$

**The method:** replace the uncertain price by its *futures price*, then discount at the *risk-free rate*. No risk-adjusted discount rate is needed. This is the bridge to real options in Chapter 36.

**Two assumptions make it valid:**
1. Uncertainty about the *quantity* has zero systematic risk.
2. Quantity and price are **uncorrelated**, so $\hat E[QS]=\hat E[Q]\,\hat E[S]$. If a disease outbreak cut quantity and raised prices, the covariance would be negative and 17.729 would be too high.

*Break-even (beyond Hull):* NPV is zero at a futures price of **57.87 cents**, about 10% below the market price.

### 5.2 Mean Reversion
$$\boxed{d\ln S=[\theta(t)-a\ln S]\,dt+\sigma\,dz}\tag{35.2}$$

- This is the commodity version of the lognormal short-rate model of Chapter 32 (Black–Karasinski with constant $a$ and $\sigma$).
- $\ln S$ is pulled toward the moving target $\theta(t)/a$ at speed $a$.

**Equivalent form.** With $\theta^*(t)=\theta(t)+\tfrac12\sigma^2$,
$$\frac{dS}{S}=[\theta^*(t)-a\ln S]\,dt+\sigma\,dz$$
*Proof.* Apply Itô's lemma to $\ln S$: its drift is the drift of $dS/S$ minus $\tfrac12\sigma^2$, giving $\theta^*-\tfrac12\sigma^2-a\ln S=\theta-a\ln S$. ∎

**What mean reversion does to uncertainty.** The variance of $\ln S(t)$ is
$$v(t)=\frac{\sigma^2}{2a}\left(1-e^{-2at}\right)\quad\text{instead of}\quad\sigma^2t$$

| $t$ (years), $a=0.1$, $\sigma=0.2$ | 1 | 2 | 3 | 10 | $\infty$ |
|---|---:|---:|---:|---:|---:|
| $\sigma^2t$ | 0.0400 | 0.0800 | 0.1200 | 0.4000 | $\infty$ |
| $v(t)$ | 0.0363 | 0.0659 | 0.0902 | 0.1729 | 0.2000 |

Uncertainty **saturates**. Using $\sigma\sqrt T$ for long-dated options on a mean-reverting commodity overprices them.

### 5.3 Building the Tree, Step by Step
**Data:** $S(0)=20$; 1-, 2- and 3-year futures of 22, 23 and 24; $a=0.1$; $\sigma=0.2$; $\Delta t=1$ year.

#### Stage 1: a tree for $X$ (Figure 35.1)
$$dX=-aX\,dt+\sigma\,dz,\qquad X(0)=0\tag{35.3}$$

- **Spacing:** $\Delta X=\sigma\sqrt{3\Delta t}=0.2\sqrt3=0.3464$.
- **Where branching switches:** $j_{\max}$ is the smallest integer above $0.184/(a\Delta t)=1.84$, so $j_{\max}=2$.
- **Probabilities at node $j$**, matching the mean $-aj\Delta X\Delta t$ and variance $\sigma^2\Delta t$ of the change in $X$:

| Branching | $p_u$ | $p_m$ | $p_d$ |
|---|---|---|---|
| Normal, $\lvert j\rvert<j_{\max}$ | $\frac16+\frac12(a^2j^2\Delta t^2-aj\Delta t)$ | $\frac23-a^2j^2\Delta t^2$ | $\frac16+\frac12(a^2j^2\Delta t^2+aj\Delta t)$ |
| Top, $j=j_{\max}$ (same, down 1, down 2) | $\frac76+\frac12(a^2j^2\Delta t^2-3aj\Delta t)$ | $-\frac13-a^2j^2\Delta t^2+2aj\Delta t$ | $\frac16+\frac12(a^2j^2\Delta t^2-aj\Delta t)$ |
| Bottom, $j=-j_{\max}$ (up 2, up 1, same) | $\frac16+\frac12(a^2j^2\Delta t^2+aj\Delta t)$ | $-\frac13-a^2j^2\Delta t^2-2aj\Delta t$ | $\frac76+\frac12(a^2j^2\Delta t^2+3aj\Delta t)$ |

| Node | A, C, G | B, F | D, H | E | I |
|---|---:|---:|---:|---:|---:|
| $j$ | 0 | 1 | −1 | 2 | −2 |
| $p_u$ | 0.1667 | 0.1217 | 0.2217 | 0.8867 | 0.0867 |
| $p_m$ | 0.6666 | 0.6566 | 0.6566 | 0.0266 | 0.0266 |
| $p_d$ | 0.1667 | 0.2217 | 0.1217 | 0.0867 | 0.8867 |

Mean reversion is visible here: above the center, down moves are more likely; below it, up moves are.

#### Stage 2: displace the nodes to fit futures prices
$\ln S$ follows the same process as $X$ apart from a time-dependent drift, so $\ln S=X+\alpha_i$ at step $i$. Let $Q_{i,j}$ be the **probability of reaching** node $(i,j)$. Requiring $\hat E[S]=F$ gives $\sum_jQ_{i,j}e^{j\Delta X+\alpha_i}=F_i$, so
$$\boxed{\alpha_i=\ln\frac{F_i}{\sum_jQ_{i,j}\,e^{j\Delta X}}}$$

> **Difference from the interest-rate tree.** In Chapter 32, $Q_{i,j}$ is an Arrow–Debreu price that includes discounting. Here it is a plain **probability**. The commodity tree is easier, because $\alpha_i$ always has this closed form.

**Reaching probabilities.** For node F: $0.1667\times0.6566+0.6666\times0.1667=0.2206$. All of them:

| $j$ | Year 1 | Year 2 | Year 3 |
|---:|---:|---:|---:|
| 2 | – | 0.0203 | 0.0448 |
| 1 | 0.1667 | 0.2206 | 0.2318 |
| 0 | 0.6666 | 0.5183 | 0.4468 |
| −1 | 0.1667 | 0.2206 | 0.2318 |
| −2 | – | 0.0203 | 0.0448 |

**Displacements:** $\alpha_0=\ln20=2.996$, $\alpha_1=3.071$, $\alpha_2=3.099$, $\alpha_3=3.129$.

#### The finished tree for $S$ (Figure 35.2)

```
  t=0        t=1        t=2        t=3
                        E 44.35    J 45.68
             B 30.49    F 31.37    K 32.30
  A 20.00    C 21.56    G 22.18    L 22.85
             D 15.25    H 15.69    M 16.16
                        I 11.10    N 11.43
```

*Check:* at year 1, $0.1667(30.49)+0.6666(21.56)+0.1667(15.25)=22.0$. ✓

The central node (21.56) is below the futures price (22) because of convexity: the average of $e^X$ exceeds $e^{E[X]}$.

### 5.4 Example 35.3: an American Put on the Spot Price
Strike 20, maturity 3 years, $r=3\%$ continuously compounded, so the one-step discount factor is $e^{-0.03}=0.97045$.

| Node | Spot | Continuation | Exercise | Value | Decision |
|---|---:|---:|---:|---:|---|
| E, F | 44.35, 31.37 | 0 | 0 | 0 | Hold |
| G | 22.18 | 0.62 | 0 | 0.62 | Hold |
| H | 15.69 | 3.46 | 4.31 | 4.31 | **Exercise** |
| I | 11.10 | 7.48 | 8.91 | 8.91 | **Exercise** |
| B | 30.49 | 0.13 | 0 | 0.13 | Hold |
| C | 21.56 | 1.10 | 0 | 1.10 | Hold |
| D | 15.25 | 3.93 | 4.75 | 4.75 | **Exercise** |
| **A** | 20.00 | **1.50** | 0 | **1.50** | Hold |

> ⚠️ **Discrepancy with the printed answer.** Hull gives **\$1.48** in both the text and Figure 35.3. His own year-1 values and probabilities imply
> $$0.97045\,(0.1667\times0.13+0.6666\times1.10+0.1667\times4.75)=0.97045\times1.547=\mathbf{1.50}$$
> All the other nodes agree with the figure to within a cent. This guide uses **\$1.50**. If an assignment is marked against the book, quote both.

**Why exercise early at D?** The futures curve slopes up, so the risk-neutral drift at 15.25 is strongly positive: the price is expected to recover. Waiting costs the put holder both that recovery and the interest on the strike.

**Convergence (beyond Hull).** With linear interpolation of the futures curve $(20,22,23,24)$:

| Steps per year | 1 | 4 | 12 | 50 | 200 |
|---|---:|---:|---:|---:|---:|
| American put | 1.501 | 1.429 | 1.449 | 1.447 | 1.448 |
| European put | 1.165 | 1.023 | 1.011 | 0.999 | 0.998 |

The exact European value from Black's model with $\sqrt{v(3)}=0.3004$ is **0.997**. The converged American value is about **\$1.45**, so the early exercise premium is about \$0.45.

### 5.5 Interpolation and Seasonality
A fine tree needs a futures price at every step. Interpolating directly through a seasonal curve would erase the season, so remove it first.

**Estimating the factors:** the percentage seasonal factor for a month is the average over the years of
$$\frac{\text{spot price for the month}}{\text{12-month moving average centered on the month}}$$

**Deseasonalize → interpolate → reseasonalize.** Hull's example, with September and December futures of 40 and 44:

| | Sep | Oct | Nov | Dec |
|---|---:|---:|---:|---:|
| Seasonal factor | 0.95 | 0.85 | 0.80 | 1.10 |
| Observed futures | 40 | – | – | 44 |
| Deseasonalized (interpolated in *italics*) | 42.1 | *41.4* | *40.7* | 40.0 |
| **Futures for the tree** | 40 | **35.2** | **32.6** | 44 |

Direct interpolation would have given 41.3 and 42.7, too high by 17% and 31%.

**Seasonal volatility** is handled the same way: estimate a percentage seasonal factor for volatility and replace $\sigma$ by $\sigma(t)$ in (35.2) and (35.3). Hull's Technical Notes 9 and 16 give a tree procedure for time-dependent volatility.

### 5.6 Jumps
$$d\ln S=[\theta(t)-a\ln S]\,dt+\sigma\,dz+dp$$
where $dp$ is a Poisson process generating percentage jumps, as in Merton's mixed jump–diffusion model (Section 27.1).

- **Demand shocks:** electricity, natural gas. **Supply shocks:** agricultural commodities.
- **Calibration:** choose the jump frequency and size distribution. Compute the average increase in the time-$t$ price caused by jumps. Fit $\theta(t)$ with the tree to futures prices **reduced by that increase**.
- **Pricing:** Monte Carlo simulation (Sections 21.6 and 27.1).

The size of the reduction is derived in [Section 10.6](#106-the-jump-adjustment-with-mean-reversion-beyond-hull).

### 5.7 Other Models

| Model | Equations | What it adds |
|---|---|---|
| **Gibson–Schwartz** (oil) | $\frac{dS}{S}=(r-y)dt+\sigma_1dz_1$; $\;dy=k(\alpha-y)dt+\sigma_2dz_2$ | Stochastic convenience yield. Make $\alpha$ a function of time to fit the futures curve |
| **Eydeland–Geman** (gas, power) | $\frac{dS}{S}=a(b-\ln S)dt+\sqrt V\,dz_1$; $\;dV=c(d-V)dt+e\sqrt V\,dz_2$ | Stochastic volatility: Heston with mean reversion in price |
| **Geman** (oil) | As above with $b$ stochastic | A moving long-run price level |

In each case $dz_1$ and $dz_2$ are correlated.

> **Unifying view.** Convenience yield and mean reversion are two descriptions of the same behavior. Comparing the drifts in $dS/S$, model (35.2) is a model in which the convenience yield is $y=r-\theta^*(t)+a\ln S$: it rises when the spot price rises.

### 5.8 Estimating $a$, $\sigma$ and Jump Parameters from Historical Data *(beyond Hull)*
The futures curve supplies $\theta(t)$ but not $a$, $\sigma$ or the jumps. History is one source.

**Step 1: deseasonalize.** Divide each price by its seasonal factor (Section 5.5). Otherwise the regression mistakes the predictable seasonal cycle for mean reversion.

**Step 2: regress.** With a constant $\theta$, model (35.2) sampled at interval $\Delta t$ is *exactly* an AR(1) process, so run OLS on
$$\ln S_{t+\Delta t}=c+\phi\ln S_t+\varepsilon_t$$
(here $\phi$ is a coefficient, not the normal distribution). Matching coefficients:
$$\boxed{a=-\frac{\ln\phi}{\Delta t},\qquad\sigma=\text{sd}(\varepsilon)\sqrt{\frac{2a}{1-\phi^2}},\qquad\text{long-run mean of }\ln S=\frac{c}{1-\phi}}$$

*Proof.* Solving (35.2) over one interval gives $\phi=e^{-a\Delta t}$ and $\text{var}(\varepsilon)=\frac{\sigma^2}{2a}(1-e^{-2a\Delta t})=\frac{\sigma^2}{2a}(1-\phi^2)$. Invert both. ∎

**Step 3: filter out jumps.** When spikes are present, iterate:
1. Estimate $\phi$, $c$ and $\text{sd}(\varepsilon)$.
2. Flag every observation with $\lvert\varepsilon_t\rvert$ above a threshold, typically 3 or 4 standard deviations.
3. Re-estimate from the unflagged observations only. Repeat until no flags change.
4. With $n_J$ jumps flagged in $T$ years, $\hat\lambda=n_J/T$. The jump-size mean is the average flagged residual, and its variance is the variance of the flagged residuals less $\text{var}(\varepsilon)$.

**Test on simulated data** (1,000 years of daily prices, true $a=2$, $\sigma=40\%$; jumps $\lambda=4$ a year, mean 0.3, standard deviation 0.1; 4-standard-deviation threshold):

| | $a$ | $\sigma$ | $\lambda$ | Jump mean | Jump s.d. |
|---|---:|---:|---:|---:|---:|
| True | 2.00 | 40.0% | 4.00 | 0.300 | 0.100 |
| No jumps in data, plain OLS | 2.01 | 40.0% | – | – | – |
| Jumps in data, **not** filtered | 2.10 | **74.6%** | – | – | – |
| Jumps in data, filtered | 2.02 | 40.0% | 3.92 | 0.304 | 0.096 |

**Cautions**
- **$a$ is very hard to estimate.** Its standard error is about $\sqrt{2a/T}$, which depends on the number of *years*, not on the sampling frequency. With $a=2$ and 10 years of data it is 0.63. OLS also biases $a$ upward in short samples. $\sigma$, by contrast, is estimated well from daily data.
- **The threshold is a compromise.** With daily data, 3 standard deviations wrongly flags about 0.7 ordinary days a year. A higher threshold misses small jumps, so $\lambda$ is understated and the mean jump overstated.
- **Spike decay is not a jump.** If spikes fade much faster than ordinary moves, the sharp falls after them are flagged as negative jumps. Model them separately ([Section 10.6](#106-the-jump-adjustment-with-mean-reversion-beyond-hull)).
- **Real world versus risk-neutral.** $\sigma$ carries over, and so does $a$ if the market price of risk is constant. The *level* $c/(1-\phi)$ does not: in pricing it is replaced by $\theta(t)$ from the futures curve. Using historical jump parameters assumes that jump risk is not priced.

---

## 6. Section 35.5 — Weather Derivatives

### 6.1 Degree Days
Let $A$ be the **average of the day's highest and lowest temperature** (°F) at a specified weather station.
$$\boxed{\text{HDD}=\max(0,\,65-A)\qquad\text{CDD}=\max(0,\,A-65)}$$

*Example:* maximum 68°, minimum 44°. Then $A=56$, HDD $=9$ and CDD $=0$.

- **HDD** measures energy needed for **heating**; **CDD** measures energy needed for **cooling**.
- $A$ is the midpoint of the extremes, not the 24-hour mean.
- On any one day at most one is positive, and $\text{CDD}-\text{HDD}=A-65$. This is put–call parity for temperature.

### 6.2 A Typical OTC Contract
A call on cumulative February HDD at Chicago O'Hare: strike 700, payment rate $\$10{,}000$ per degree day.

- If cumulative HDD is 820, the payoff is $(820-700)\times\$10{,}000=\$1.2$ million.
- With a **payment cap** of $\$1.5$ million, the cap binds above $700+150=850$. The capped contract is a **bull spread**: long a 700 call, short an 850 call.

### 6.3 Exchange-Traded Contracts
CME began trading weather futures and European options on them in September 1999. The underlying is monthly cumulative HDD or CDD, at **$\$20$ per degree day**, settled in cash just after month end.

### 6.4 Who Uses Them?
Mainly energy producers and consumers, but also retailers, supermarkets, food and drink makers, health services, agriculture and leisure. The U.S. Department of Energy estimated that one-seventh of the U.S. economy is subject to weather risk.

> **Key distinction:** weather derivatives hedge **volume**, meaning how much is sold. Energy derivatives hedge **price**. See [Section 9](#9-section-358--how-an-energy-producer-can-hedge-risks).

---

## 7. Section 35.6 — Insurance Derivatives

### 7.1 Derivative versus Insurance Contract
Both protect against adverse events. The difference is **insurable interest**: a buyer of insurance must be exposed to the risk; a buyer of a derivative need not be. You cannot insure someone else's house, but you can buy a put on a stock you do not own.

### 7.2 Reinsurance
An insurer has a $\$100$ million California earthquake exposure and wants to keep only $\$30$ million.

| Form | How it works | If losses are $\$50$ million, the insurer bears |
|---|---|---:|
| **Pro rata**, 70% | Reinsurer pays 70% of every loss | $\$15$ million |
| **Excess-of-loss layers** above $\$30$ million | Layer $\$30$–40m, layer $\$40$–50m, and so on | $\$30$ million |

Excess-of-loss cover is more popular because premiums are lower: the insurer keeps the frequent, smaller losses.

**Each layer is a bull spread on total losses $L$:**
$$\text{Payout on layer }[A,B]=\max(L-A,0)-\max(L-B,0)$$

```
 Payout
  B-A |            ___________     long call at A,
      |           /                short call at B
      |          /
    0 |_________/
      +--------A----B-----------> Total losses L
```

> **Whose spread?** Hull says that the reinsurer has *written* a bull spread and then describes it as "long a call... and short a call". The long-lower, short-upper description is the bull spread itself, which is the **insurer's** position. The reinsurer has the opposite side: short the call at $A$, long the call at $B$.

Reinsurance can also pay a lump sum if losses reach a set level. The reinsurer is then writing a **cash-or-nothing binary call** on losses.

### 7.3 CAT Bonds
A **CAT bond** is issued by a subsidiary of an insurance company and pays above-normal interest. In exchange, the holder provides an excess-of-loss reinsurance contract.

```
   Investors --- principal ---> Issuing subsidiary --- protection ---> Insurer
             <-- high coupon --                    <--- premium -----
             <-- principal, less any qualifying losses
```

**Covering the $\$30$–40 million layer:**
- *Principal at risk:* issue $\$10$ million of bonds. Losses above $\$30$ million reduce the principal.
- *Interest only at risk:* a much bigger issue is needed, because only the coupons are available to meet claims.

**Why the market exists.** Hurricane Andrew (1992) caused about $\$15$ billion of insurance costs in Florida, more than the relevant premiums collected there over the previous seven years. A direct hit on Miami was estimated at over $\$40$ billion. Premiums rose, and insurers looked to capital markets.

### 7.4 CAT Bond Trigger Mechanisms *(beyond Hull)*
The **trigger** defines which "qualifying losses" reduce the principal.

| Trigger | Payout depends on | Basis risk for insurer | Moral hazard | Settlement |
|---|---|---|---|---|
| **Indemnity** | The insurer's *own* losses | Very low | **Highest** | Slow: claims must be settled and audited |
| **Industry-loss index** | Total insured losses, as estimated by an agency such as **PCS** (Property Claim Services, U.S.) | Moderate | Low | Medium |
| **Parametric** | *Physical* measurements: magnitude and epicenter, wind speed, central pressure | **Highest** | Practically none | Fast: days or weeks |

A **modeled-loss** trigger lies in between: measured event parameters are fed into an agreed catastrophe model. A **parametric index** weights readings from many locations by the insurer's exposure in order to reduce basis risk.

#### The Fundamental Trade-Off: Basis Risk versus Moral Hazard
- **Moral hazard** arises when the protected party can influence the payout. With an indemnity trigger, the insurer has less reason to underwrite carefully or resist inflated claims once losses reach the layer. There is also **adverse selection**: the insurer knows its own book better than investors do. Investors respond with a higher spread, more disclosure and **co-participation** (the insurer keeps, say, 10% of the layer).
- **Basis risk** arises when the payout and the insurer's loss differ. With a parametric trigger, an earthquake just outside the defined zone may cause heavy losses and pay nothing.

**The two cannot both be eliminated.** Tying the payout more closely to the insurer's own losses removes basis risk but puts the payout under the insurer's influence. Tying it to something nobody controls does the reverse.

**How much does basis risk matter?** With correlation $\rho$ between the insurer's losses and the index, a minimum-variance hedge leaves a fraction $\sqrt{1-\rho^2}$ of the standard deviation:

| $\rho$ | 0.80 | 0.90 | 0.95 | 1 (indemnity) |
|---|---:|---:|---:|---:|
| Risk remaining | 60% | 44% | 31% | 0% |

Even a correlation of 0.9 leaves 44% of the risk. An insurer whose book resembles the industry's can use an index cheaply; one with concentrated or unusual exposure needs an indemnity trigger. Weather derivatives face the same issue: they are parametric contracts, free of moral hazard, but the weather station may not represent the hedger's customers.

---

## 8. Section 35.7 — Pricing Weather and Insurance Derivatives

### 8.1 The Principle
$$\boxed{f_0=e^{-rT}\,E_{\text{historical}}[\text{payoff}]}$$

**Why is this allowed?** Moving from the real to the risk-neutral world changes the growth rate of a variable by $\lambda\sigma$, where $\lambda$ is its market price of risk. Risk that is uncorrelated with the market is not priced, so $\lambda=0$ and nothing changes. The two expectations are equal.

*In practice observed premia are not zero; [Section 10.10](#1010-why-weather-and-cat-risk-premia-can-be-nonzero-despite-zero-beta-beyond-hull) explains why.*

**How uncertainty grows with the horizon:**

| Underlying | Uncertainty at 4 years compared with 1 year |
|---|---|
| Stock price | About $\sqrt4=2$ times |
| Commodity price | Considerably greater, but less than 2 times |
| February HDD | Only a little greater |
| Earthquake losses in a future period | Only a little greater |

So for weather, the standard deviation goes into the formula **as estimated**. Do *not* multiply it by $\sqrt T$.

### 8.2 Example 35.4: an HDD Call
February 2019 cumulative HDD at O'Hare, strike 700, $\$10{,}000$ per degree day. Fifty years of data suggest a lognormal distribution with mean 710 and standard deviation of $\ln(\text{HDD})$ equal to 0.07. From equation (15A.1):
$$E[\text{payoff}]=10{,}000\,[710\,N(d_1)-700\,N(d_2)]$$
$$d_1=\frac{\ln(710/700)+0.07^2/2}{0.07}=0.2376,\qquad d_2=\frac{\ln(710/700)-0.07^2/2}{0.07}=0.1676$$

Expected payoff: $\mathbf{\$250{,}900}$. One year before maturity with $r=3\%$, value $=250{,}900\,e^{-0.03}=\mathbf{\$243{,}400}$.

**Adjusting for a trend.** Suppose HDD has been falling by 0.5 per year. The 50-year average of 710 is the level at the *middle* of the sample, so the trend line runs from about 722.5 to 697.5, and next year's estimate is **697**.

| Mean HDD | Expected payoff | Value | Change in value |
|---:|---:|---:|---:|
| 710 | $\$250{,}900$ | $\$243{,}400$ | – |
| **697** | $\$180{,}400$ | $\$175{,}100$ | −28% |

A 1.8% change in the mean moves the option by 28%. **The mean is the critical input**, and [Section 10.7](#107-how-accurate-is-a-weather-price-beyond-hull) quantifies how well it can be known. Meteorologists' long-range forecasts can shift it further.

### 8.3 CAT Bonds: Evidence and Appeal
- Litzenberger, Beaglehole and Reynolds (1996) found **no statistically significant correlation** between CAT bond returns and stock market returns. Actuarial data can therefore be used for valuation.
- Investors get a high probability of above-normal interest and a small probability of a big loss.
- The expected return, *after* allowing for losses, exceeds the risk-free rate, yet the risk can in theory be diversified away. CAT bonds can therefore improve a portfolio's risk–return trade-off.

> **A puzzle worth noticing.** If the risk is completely diversifiable, theory says that the expected return should *equal* the risk-free rate. Investors are attracted precisely because it does not. Common explanations (Froot, 2001, studies this market) are limited capital, few specialist investors and costly information. In practice, "discount the expected loss at the risk-free rate" gives a **lower bound** on observed CAT spreads.

**Diversification example (beyond Hull).** A one-year CAT bond has a 2% chance of an event that destroys 60% of principal, and pays a spread of 5%.
- Expected loss $=0.02\times0.6=1.2\%$, so the expected excess return is $5\%-1.2\%=3.8\%$.
- The standard deviation is $0.6\sqrt{0.02\times0.98}=8.4\%$ for one bond, 2.7% for ten *independent* bonds and 0.84% for one hundred.

---

## 9. Section 35.8 — How an Energy Producer Can Hedge Risks

| Risk | Meaning | Hedge |
|---|---|---|
| **Price risk** | The market price of energy | Energy derivatives |
| **Volume risk** | The amount that will be bought | Weather derivatives |

Prices adjust to volumes, but imperfectly, so both must be considered. Let $Y$ be the month's profit, $P$ the average energy price and $T$ the month's HDD or CDD. Estimate from history:
$$Y=a+bP+cT+\epsilon$$

$$\boxed{\text{Hedge: position of }-b\text{ in energy forwards or futures and }-c\text{ in weather forwards or futures}}$$

The profit variation left is $\epsilon$. The regression can also be used to test option strategies.

### Worked Example *(beyond Hull)*
Let $Y$ be in millions of dollars, with $b=0.4$ per $\$1$/MWh and $c=0.04$ per HDD. The standard deviations are $\sigma_P=\$8$, $\sigma_T=50$ and $\sigma_\epsilon=1$, with $\rho_{PT}=0.5$.

**Contracts.** Short $400{,}000$ MWh of forwards. For weather, $c=\$40{,}000$ per HDD and one CME contract is $\$20$ per HDD, so short $40{,}000/20=\mathbf{2{,}000}$ contracts.

| Strategy | Variance of profit | Std. dev. (\$ million) |
|---|---|---:|
| No hedge | $3.2^2+2^2+2(0.5)(3.2)(2)+1=21.64$ | 4.65 |
| Energy only, using $b=0.400$ | $2^2+1=5$ | 2.24 |
| Energy only, using best ratio $0.525$ | $2^2(1-0.5^2)+1=4$ | 2.00 |
| **Both** | $1$ | **1.00** |

**Two lessons:**
1. If only the energy hedge is used, the right ratio is not $b$. It is $b+c\,\rho\,\sigma_T/\sigma_P=0.525$, the coefficient from regressing $Y$ on $P$ *alone*, because price then also stands in for weather.
2. The regression is linear, but revenue is price × volume. The product term leaves a residual that forwards cannot remove, which is why options are often added.

---

## 10. Advanced Quantitative Extensions & Practitioner Topics

*Everything in this section goes beyond Hull's chapter.*

### 10.1 Closed Form for the Mean-Reverting Model *(beyond Hull)*
Write $\ln S(t)=X(t)+\alpha(t)$ with $dX=-aX\,dt+\sigma\,dz$ and $X(0)=0$. Then $X(t)\sim\phi(0,v(t))$ and $F(t)=e^{\alpha(t)+v(t)/2}$, so
$$\alpha(t)=\ln F(t)-\frac{\sigma^2}{4a}\left(1-e^{-2at}\right)$$
Since $\theta(t)=\alpha'(t)+a\,\alpha(t)$:
$$\boxed{\theta(t)=\frac{\partial\ln F(t)}{\partial t}+a\ln F(t)-\frac{\sigma^2}{4}\left(1+e^{-2at}\right)}$$

*Check 1:* as $a\to0$, $\theta=\partial\ln F/\partial t-\sigma^2/2$, the simple model (35.1) in log form.
*Check 2:* the exact $\alpha(1),\alpha(2),\alpha(3)$ for Hull's data are 3.073, 3.103 and 3.133, against 3.071, 3.099 and 3.129 on his three-step tree.

**European options need no tree.** They follow from Black's model with volatility $\sqrt{v(T)/T}$.

#### Exact Calibration and the Jensen's-Inequality Shift
The calibration condition concerns the *mean of $S$*, but the tree is centered on the *mean of $\ln S$*. Because $\ln$ is concave, the two differ:
$$\boxed{\hat E[\ln S_{t_i}]=\alpha(t_i)=\ln F(0,t_i)-\tfrac12v(t_i)\;<\;\ln F(0,t_i)}$$
$\ln S$ is symmetric about $\alpha(t_i)$, so the **median** price is $e^{\alpha(t_i)}=F(0,t_i)\,e^{-v(t_i)/2}$. For Hull's data:

| $t_i$ | 1 | 2 | 3 |
|---|---:|---:|---:|
| $F(0,t_i)$ | 22 | 23 | 24 |
| $v(t_i)$ | 0.0363 | 0.0659 | 0.0902 |
| Factor $e^{-v(t_i)/2}$ | 0.9820 | 0.9676 | 0.9559 |
| Exact median | 21.60 | 22.25 | 22.94 |
| Central node of the three-step tree | 21.56 | 22.18 | 22.85 |

The central nodes are slightly lower because the one-year steps use variance $\sigma^2\Delta t=0.04$ instead of the exact 0.0363. The gap closes as $\Delta t\to0$. Setting the central node *equal* to the futures price is a common mistake: it would overstate every expected price by the factor $e^{v/2}$.

#### Reaching Probabilities versus Arrow–Debreu Prices
The tree of Section 5.3 satisfies, with $X_{i,j}=j\Delta X$ and plain probabilities $Q_{i,j}$,
$$\sum_jQ_{i,j}\,e^{X_{i,j}+\alpha_i}=F(0,t_i)$$
Let $P(0,t_i)$ be the discount factor. The **Arrow–Debreu price** of a node, the value today of $\$1$ paid only if that node is reached, is $Q^{\text{AD}}_{i,j}=P(0,t_i)\,Q_{i,j}$. Multiplying through:
$$\sum_jQ^{\text{AD}}_{i,j}\,e^{X_{i,j}+\alpha_i}=P(0,t_i)\,F(0,t_i)$$
The right side is the present value of receiving the commodity at $t_i$, so this is the same condition stated in today's money. The discount factor cancels and $\alpha_i$ is identical either way. The mistake is to **mix** them, for example by using $Q^{\text{AD}}$ with an undiscounted $F$, which would raise $\alpha_i$ by $-\ln P(0,t_i)$.

The factorization needs interest rates that are **non-random**. In the Chapter 32 trees the discount factor differs from node to node, so $Q^{\text{AD}}$ must be carried through the tree directly.

### 10.2 The Samuelson Effect *(beyond Hull)*
Taking conditional expectations of $S(T)$ at time $t$ gives the futures curve dynamics:
$$\boxed{\frac{dF(t,T)}{F(t,T)}=\sigma e^{-a(T-t)}\,dz}$$

*Proof.* $X(T)=e^{-a(T-t)}X(t)+(\text{noise independent of time }t)$, so $\ln F(t,T)$ is linear in $X(t)$ with coefficient $e^{-a(T-t)}$. $F$ is a martingale, so it has no drift. ∎

**Futures volatility declines with maturity**, because a shock today will largely have faded by delivery:

| Maturity (years) | 0 (spot) | 0.25 | 0.5 | 1 | 2 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| $a=0.1,\ \sigma=20\%$ | 20.0% | 19.5% | 19.0% | 18.1% | 16.4% | 12.1% |
| $a=0.5,\ \sigma=35\%$ | 35.0% | 30.9% | 27.3% | 21.2% | 12.9% | 2.9% |
| $a=20,\ \sigma=200\%$ (power-like) | 200% | 1.3% | 0.0% | 0.0% | 0.0% | 0.0% |

**Options on futures.** If the option expires at $t$ and the futures at $T\ge t$, use Black with total variance
$$\sigma^2e^{-2a(T-t)}\,\frac{1-e^{-2at}}{2a}$$
For $F=K=60$, $a=0.5$, $\sigma=35\%$, $r=3\%$ and a 1-year option:

| Futures maturity $T$ | 1 year | 2 years | 3 years |
|---|---:|---:|---:|
| Total standard deviation | 27.8% | 16.9% | 10.2% |
| Call value | 6.44 | 3.92 | 2.38 |

Using one volatility for all three contracts would be a serious error.

**Weakness of the one-factor model.** It says that long-dated futures hardly move and that the whole curve is perfectly correlated. Observed long-dated oil futures do move, which motivates two factors.

### 10.3 Gibson–Schwartz Futures Prices *(beyond Hull)*
With constant $r$ and risk-neutral $\alpha$, let $B(\tau)=(1-e^{-k\tau})/k$. Then
$$\ln F(T)=\ln S-y\,B(T)+A(T)$$
$$A(T)=\left(r-\alpha+\frac{\sigma_2^2}{2k^2}-\frac{\rho\sigma_1\sigma_2}{k}\right)T+\frac{\sigma_2^2(1-e^{-2kT})}{4k^3}+\left(\alpha k+\rho\sigma_1\sigma_2-\frac{\sigma_2^2}{k}\right)\frac{1-e^{-kT}}{k^2}$$
$$\sigma_F^2(\tau)=\sigma_1^2+\sigma_2^2B(\tau)^2-2\rho\,\sigma_1\sigma_2B(\tau)$$

**Example:** $S=60$, $y=10\%$, $r=3\%$, $k=1.5$, $\alpha=6\%$, $\sigma_1=\sigma_2=0.35$, $\rho=0.7$.

| Maturity (years) | 0 | 0.25 | 0.5 | 1 | 2 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Futures price | 60.00 | 58.93 | 57.88 | 55.91 | 52.45 | 43.77 |
| Futures volatility | 35.0% | 30.3% | 27.8% | 25.8% | 25.1% | 25.0% |

The curve is in backwardation because the convenience yield exceeds $r$. Volatility falls with maturity but **levels off at 25%** instead of going to zero, which is the realistic feature the one-factor model lacks. Positive $\rho$ is what creates the fall: when spot jumps, convenience yield rises too, which lowers the drift and dampens distant futures.

#### The Schwartz (1997) One-, Two- and Three-Factor Models
Schwartz (1997) compares three nested ways of modeling commodity prices:

| Model | Random factors | In this guide |
|---|---|---|
| One-factor | $S$, with mean-reverting $\ln S$ | (35.2), Sections 10.1–10.2 |
| Two-factor | $S$ and convenience yield $y$ | Gibson–Schwartz, above |
| **Three-factor** | $S$, $y$ and the short rate $r$ | Below |

The three-factor model adds a Vasicek short rate (Chapter 31). In the risk-neutral world:
$$\frac{dS}{S}=(r-y)\,dt+\sigma_1dz_1,\qquad dy=k(\alpha-y)\,dt+\sigma_2dz_2,\qquad\boxed{dr=m(r^*-r)\,dt+\sigma_3\,dz_3}$$
with correlations $\rho$ (between $dz_1$ and $dz_2$), $\rho_{13}$ and $\rho_{23}$. Let $B_\kappa(\tau)=(1-e^{-\kappa\tau})/\kappa$. Then $\ln S_T$ is normal, and taking its mean plus half its variance gives
$$\ln F(T)=\ln S-yB_k(T)-\alpha[T-B_k(T)]+rB_m(T)+r^*[T-B_m(T)]+\tfrac12\int_0^T\left[\sigma_F^2(\tau)-\sigma_1^2\right]d\tau$$
$$\sigma_F^2(\tau)=\sigma_1^2+\sigma_2^2B_k^2+\sigma_3^2B_m^2-2\rho\sigma_1\sigma_2B_k+2\rho_{13}\sigma_1\sigma_3B_m-2\rho_{23}\sigma_2\sigma_3B_kB_m$$
With $\sigma_3=0$ and $r=r^*$ this is the two-factor formula.

**When does a random $r$ matter?** Use the example above with $r=r^*=3\%$, $m=0.2$, $\sigma_3=1\%$ and $\rho_{13}=\rho_{23}=0$:

| Maturity (years) | 1 | 2 | 5 | 10 |
|---|---:|---:|---:|---:|
| Two-factor futures price | 55.91 | 52.45 | 43.77 | 32.43 |
| Three-factor futures price | 55.91 | 52.46 | 43.81 | 32.59 |
| Difference | 0.00% | 0.01% | 0.11% | 0.48% |
| Effect of a 1% rise in today's $r$ | +0.9% | +1.7% | +3.2% | +4.4% |

- **The curve itself barely changes**, so two factors capture most of its dynamics. The cumulative rate effect $B_m(\tau)$ is small at short maturities, and oil volatility of 25–35% dwarfs rate volatility of 1%.
- **Rate *exposure* grows with maturity.** For 5- to 10-year oil swaps, a 1% move in rates changes the futures price by 3–4%, *on top of* the change in the swap's discount factors. Hedging, counterparty exposure and long-dated options then need the third factor.
- With random rates correlated with $S$, **futures and forward prices are no longer equal** (Section 5.8 of Hull). The formula above is for futures. A long-dated swap needs forward prices, so it requires a convexity adjustment.

### 10.4 Spark and Crack Spreads: Kirk's Approximation *(beyond Hull)*
A gas-fired plant is a strip of options on the **spark spread**, with payoff
$$\max(P_{\text{power}}-H\times P_{\text{gas}}-K,\ 0)$$
where $H$ is the heat rate and $K$ the operating cost. Crack spreads (oil products minus crude) work the same way. Kirk's approximation, with $w=F_2/(F_2+K)$:
$$c\approx e^{-rT}\left[F_1N(d_1)-(F_2+K)N(d_2)\right],\qquad\sigma^2=\sigma_1^2-2\rho\sigma_1\sigma_2w+\sigma_2^2w^2$$
$$d_1=\frac{\ln[F_1/(F_2+K)]+\sigma^2T/2}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$
With $K=0$ this is exactly Margrabe's formula (Chapter 26).

**Example.** Power $F_1=50$. Gas at 5 with heat rate 8, so $F_2=40$. $K=3$, $\sigma_1=50\%$, $\sigma_2=40\%$, $T=0.5$, $r=3\%$.

| Correlation | 0 | 0.3 | **0.6** | 0.9 |
|---|---:|---:|---:|---:|
| Value per MWh | 11.89 | 10.75 | **9.38** | 7.62 |

- Numerical integration for $\rho=0.6$ gives 9.381, against Kirk's 9.380.
- The discounted intrinsic value is only 6.90. The rest is the value of the option to *switch off*.
- **Correlation is the critical input**: the owner of the plant is short correlation.

### 10.5 Valuing a Swing Option *(beyond Hull)*
Simplify the swing contract to **$n$ rights** over a 30-day month, with at most one right used per day to buy 1 MWh at $K$. Add the number of remaining rights $m$ to the state and work backward:
$$V_i(S,m)=\max\Big\{\underbrace{\hat E\text{-continuation}(m)}_{\text{do not use}},\ \underbrace{(S-K)+\hat E\text{-continuation}(m-1)}_{\text{use one right}}\Big\}$$

**Rule:** exercise when $S-K$ exceeds the *marginal value of one right*.

Take a flat futures curve at 50, $K=50$, $a=20$, $\sigma=200\%$, $r=3\%$, daily steps, using the tree of Section 5.3:

| Rights $n$ | 1 | 2 | 5 | 10 | 20 | 30 |
|---|---:|---:|---:|---:|---:|---:|
| Swing value | 10.79 | 21.26 | 49.94 | 87.93 | 140.94 | 159.40 |
| Best $n$ fixed-date European calls | 6.29 | 12.56 | 31.29 | 62.06 | 119.81 | 159.40 |
| Value per right | 10.79 | 10.63 | 9.99 | 8.79 | 7.05 | 5.31 |

- With 30 rights in 30 days there is nothing to ration, so the swing equals the strip of daily options.
- With few rights, *choosing when* is worth a great deal: 72% more than the best fixed date for $n=1$.
- **Bounds:** (best $n$ European options) ≤ swing ≤ ($n$ × one-right American option).

#### When a Tree Is Not Enough: Least Squares Monte Carlo
A tree works for one factor. With stochastic convenience yield, separate spike and base components, or jumps, the number of nodes explodes. **LSMC** (Longstaff and Schwartz, 2001; Section 27.8 of Hull) keeps the dynamic program above but estimates continuation values by **regression across simulated paths**.

Let $x_i$ be the vector of state variables on day $i$. For each number of remaining rights $m$,
$$C_i(x,m)=\hat E\left[e^{-r\Delta t}V_{i+1}(x_{i+1},m)\mid x_i=x\right]\approx\sum_b\beta_{i,m,b}\,\psi_b(x)$$
where the $\psi_b$ are basis functions such as $1,\,S,\,S^2,\,(S-K)^+$ and products of the state variables.

1. Simulate many paths of $x$ once.
2. On the last day, $V=\max(S-K,0)$ if $m\ge1$, and 0 if $m=0$.
3. Step back one day. For **every** $m=1,\dots,n$, regress the discounted next-day values on the $\psi_b(x_i)$ to obtain $C_i(\cdot,m)$. Set $C_i(\cdot,0)=0$.
4. On each path, use a right if
$$(S_i-K)+C_i(x_i,m-1)>C_i(x_i,m)$$
that is, if the payoff exceeds the estimated marginal value of a right.
5. Carry back the **realized** discounted cash flows, not the fitted values, and use the regression only for the decision. Repeat to day 1.

**Practical points**
- **Cost:** one set of paths serves all $m$, so the work is about (days) × (rights) regressions. It grows slowly with the number of factors, whereas a tree grows exponentially.
- **Choose the state carefully.** With spike and base components, $S$ alone is not enough: a price of 100 caused by a spike has a very different continuation value from a base price of 100. Include both components in $\psi_b$.
- **Bias:** apply the fitted exercise rule to a *fresh* set of paths. Any imperfect rule then gives a **lower bound** (up to sampling error). Dual methods give a matching upper bound.
- **Minimum-take constraints:** make cumulative volume the discrete state in place of $m$, and add the shortfall penalty to the final value.

### 10.6 The Jump Adjustment with Mean Reversion *(beyond Hull)*
Let jumps in $\ln S$ arrive at rate $\lambda$ with sizes $\phi(m,s^2)$. A jump at time $u$ has decayed by $e^{-a(t-u)}$ at time $t$. The expected spot price is multiplied by
$$J(t)=\exp\left\{\lambda\int_0^t\left[e^{\,m\,e^{-au}+\frac12s^2e^{-2au}}-1\right]du\right\}$$
Fit the no-jump tree to $F(t)/J(t)$. This is the precise meaning of Hull's "futures prices reduced by this increase".

For $\lambda=4$ a year, $m=0.3$, $s=0.2$:

| $t$ (years) | 0.02 | 0.10 | 0.25 | 1.00 |
|---|---:|---:|---:|---:|
| $J(t)$ with $a=20$ | 1.024 | 1.061 | 1.069 | 1.070 |
| $J(t)$ with no mean reversion | 1.031 | 1.163 | 1.458 | 4.520 |

Fast mean reversion makes spikes **transient**. Without it, frequent upward jumps would accumulate absurdly.

> **Modeling warning.** One rate $a$ must serve both everyday fluctuations and spikes. Real power prices revert from spikes within hours or days but from ordinary moves more slowly. Practitioners therefore often use separate spike and base components or regime-switching models.

#### Two-Speed Jump–Diffusion: Separating Base and Spike
Give each component its own reversion rate:
$$\boxed{\ln S_t=f(t)+X_t^{\text{base}}+Y_t^{\text{spike}},\qquad\kappa_{\text{spike}}\gg\kappa_{\text{base}}}$$
$$dX=-\kappa_{\text{base}}X\,dt+\sigma\,dz,\qquad dY=-\kappa_{\text{spike}}Y\,dt+dp$$
Here $f(t)$ is the deterministic seasonal and curve-fitting term, and $X_0=Y_0=0$ in what follows.

> **Whose model is it?** Clewlow and Strickland (2000) and Cartea and Figueroa (2005) set out mean-reverting jump–diffusions for energy and electricity prices, with **one** reversion rate shared by diffusion and jumps, as in Section 5.6. The two-speed form extends them, and is usually associated with later work such as Hambly, Howison and Kluge (2009). The names are often attached loosely to the whole family.

**Calibration.** The components are independent, so their effects on $F(t)$ multiply:
$$f(t)=\ln F(t)-\frac{\sigma^2}{4\kappa_{\text{base}}}\left(1-e^{-2\kappa_{\text{base}}t}\right)-\ln J_{\text{spike}}(t)$$
where $J_{\text{spike}}(t)$ is the $J(t)$ above with $a$ replaced by $\kappa_{\text{spike}}$. The same jumps ($\lambda=4$, $m=0.3$, $s=0.2$) give:

| Reversion rate applied to the jumps | Half-life | $J(0.25)$ | $J(1)$ |
|---|---:|---:|---:|
| $\kappa_{\text{base}}=2$ | 126 days | 1.328 | 1.805 |
| $\kappa_{\text{spike}}=200$ | 1.3 days | **1.007** | **1.007** |

**Why two speeds are needed.** Suppose spot doubles. The effect on a forward for delivery $\tau$ later is approximately:

| Delivery in | 1 day | 7 days | 30 days |
|---|---:|---:|---:|
| Doubling is a **spike** ($\kappa=200$) | +49% | +1.5% | 0.0% |
| Doubling is a **base** move ($\kappa=2$) | +99% | +95% | +80% |

A single rate must be wrong for one of them. The same spot price therefore implies very different hedges, depending on *why* it is high.

#### Markov Regime-Switching Models
Instead of adding jumps, let the market move between a **normal** regime $N$ and a **spike** regime $H$, each with its own process:
$$\ln S_t=f(t)+\begin{cases}X_t^{N}\ \text{(slow mean reversion, low volatility)}&\text{in regime }N\\X_t^{H}\ \text{(high mean, high volatility)}&\text{in regime }H\end{cases}$$
Switches from $N$ to $H$ occur with intensity $\lambda_{NH}$ and back with intensity $\lambda_{HN}$. Starting in the normal regime,
$$\Pr(\text{spike regime at }t)=\frac{\lambda_{NH}}{\lambda_{NH}+\lambda_{HN}}\left[1-e^{-(\lambda_{NH}+\lambda_{HN})t}\right],\qquad\text{mean spike duration}=\frac1{\lambda_{HN}}$$

**Example.** $\lambda_{NH}=6$ and $\lambda_{HN}=100$ per year: spikes last 3.65 days on average, and the long-run fraction of time in the spike regime is $6/106=5.7\%$. If the expected price in a spike is 4 times normal, spikes raise the average price by $0.057\times3=17\%$.

| | Two-speed jump–diffusion | Regime switching |
|---|---|---|
| End of a spike | Gradual exponential decay | Abrupt return to normal |
| Sustained high prices | Needs repeated jumps | Natural: the regime persists |
| Futures prices | Closed form up to an integral | Closed form when the regimes are independent |
| Estimation | Filtering ([Section 5.8](#58-estimating-a-sigma-and-jump-parameters-from-historical-data-beyond-hull)) | Maximum likelihood with a hidden state (Hamilton filter) |

Both can be made seasonal by letting $\lambda$ or $\lambda_{NH}$ depend on the time of year.

### 10.7 How Accurate Is a Weather Price? *(beyond Hull)*
Treat Example 35.4's inputs as estimates from 50 independent years. The annual standard deviation is about $0.07\times710=49.7$ HDD.

| Source of error | One standard error | Expected payoff range |
|---|---|---|
| Mean | $49.7/\sqrt{50}=7.0$ HDD | $\$211{,}100$ to $\$294{,}500$ |
| Standard deviation of the log | $0.07/\sqrt{100}=0.007$ | $\$231{,}600$ to $\$270{,}200$ |

The mean alone creates an error of roughly **±17%**.

**Is the trend real?** With years numbered 1 to 50, $\sum(t-\bar t)^2=10{,}412.5$:
- The standard error of the slope is $49.7/\sqrt{10{,}412.5}=0.49$ per year. A slope of $-0.5$ then has a $t$-statistic of about $-1$, which is **not statistically significant**.
- The standard error of the year-51 trend estimate is $49.7\sqrt{\frac1{50}+\frac{25.5^2}{10{,}412.5}}=14.3$, twice that of the simple mean and larger than the 13-HDD adjustment itself.

So whether to detrend is a judgment call that uses climate science as well as the sample. Dealers respond by averaging several methods and charging for parameter risk.

**Daily modeling.** An alternative is to model daily temperature as a seasonal mean plus an autocorrelated residual (a discrete Ornstein–Uhlenbeck process). Every month of data then contributes, not just past Februaries. Autocorrelation must be included: with daily AR(1) coefficient $\varphi=0.7$, the standard deviation of a 28-day sum is **2.3 times** the independent-days figure.

### 10.8 Pricing an Excess-of-Loss Layer *(beyond Hull)*
Suppose annual losses are lognormal with mean $\$20$ million and log standard deviation 0.8. Each layer is a call spread, valued with (15A.1):

| Layer (\$ million) | 30–40 | 40–50 | 50–60 |
|---|---:|---:|---:|
| Probability of any loss to the layer | 18.2% | 10.3% | 6.1% |
| Expected payout (\$ million) | 1.380 | 0.798 | 0.485 |
| Expected loss as % of layer | 13.8% | 8.0% | 4.9% |

Upper layers have low expected losses but the greatest dependence on the assumed *tail*. Real catastrophe losses usually have fatter tails than a lognormal, so extreme value methods (Chapter 22) are more suitable there.

### 10.9 Practitioner Warnings *(beyond Hull)*
1. **Prices can be negative.** The expiring May 2020 WTI futures contract settled at **−\$37.63** on April 20, 2020, when storage was scarce. Power prices are negative regularly in some regions. Lognormal models, including (35.2), cannot produce this. Alternatives are the Bachelier (normal) model or a shifted lognormal.
2. **"Spot" is a location, a grade and a time.** A hedge with Louisiana gas or WTI futures leaves **basis risk** elsewhere.
3. **Delivery is over a period.** A monthly power or gas forward settles on an *average*, so its volatility is below that of any single day.
4. **The market is incomplete.** Electricity cannot be stored, so a spot option cannot be delta hedged with spot. Hedge with forwards and expect residual spike risk.
5. **Calibrating to the futures curve fits the mean only.** $a$, $\sigma$ and the jump parameters must come from option prices, the term structure of futures volatilities, or history.
6. **Climate is not stationary**, and weather stations are moved. Clean the data before using 50 years of it.

### 10.10 Why Weather and CAT Risk Premia Can Be Nonzero Despite Zero Beta *(beyond Hull)*
Section 8.1 sets the market price of risk to zero. This is a statement about a *frictionless* market in which every investor holds a sliver of every risk. The example in Section 8.3 shows the gap: an expected loss of 1.2% against a spread of 5%, a multiple of about 4. Three mechanisms explain why the seller of protection demands more than the expected loss.

**1. Limited risk-bearing capital (Froot and O'Connell).** Catastrophe risk is not spread over all investors. It is concentrated in a few reinsurers and specialist funds, and outside capital is slow and expensive to raise. The marginal investor therefore cares about covariance with *its own* portfolio, not with the market:
$$\text{spread}\approx\text{expected loss}+\gamma\,\text{cov}(\text{loss on this contract},\ \text{loss on the reinsurer's portfolio})$$
where $\gamma$ is higher when capital is scarcer. A bond with zero market beta can have a high beta relative to a reinsurer full of Florida wind risk. Two predictions follow, and Froot and O'Connell's work on U.S. catastrophe reinsurance supports the first:
- Prices **rise after a major catastrophe**, when capital is depleted, by more than any revision to expected losses would justify. They fall back as capital returns.
- Perils that diversify a reinsurer's book carry lower spreads than peak perils.

**2. Parameter uncertainty.** The probability itself is an estimate. [Section 10.7](#107-how-accurate-is-a-weather-price-beyond-hull) found that 50 years of data still leave about **±17%** on an HDD option, before allowing for a non-stationary climate. For rare catastrophes the data are far thinner. This error is **common to all similar contracts**, so holding more of them does not remove it. Take the bond of Section 8.3 (loss of 60% with probability 2%), and let the 2% itself have a standard deviation of 1%, shared by all bonds:

| Number of independent bonds | 1 | 10 | 100 | $\infty$ |
|---|---:|---:|---:|---:|
| Std. dev., probability known | 8.40% | 2.66% | 0.84% | 0 |
| Std. dev., probability uncertain | 8.40% | 2.72% | 1.03% | **0.60%** |

The floor of $0.6\times1\%=0.60\%$ cannot be diversified away *within* the CAT market.

**3. Extreme tail skew.** The bond gains a little with probability 98% and loses 60% with probability 2%. The skewness of the loss is $(1-2p)/\sqrt{p(1-p)}=0.96/0.14=\mathbf{6.9}$. CAPM looks only at mean and variance, but investors dislike rare large losses, and reinsurers must hold capital against them to satisfy regulators and rating agencies. That capital has a cost, which goes into the spread. A 99% VaR for this one bond is already the full 60% loss, 50 times the expected loss.

**Synthesis**

| Mechanism | Assumption that fails | When the premium is largest |
|---|---|---|
| Limited capital | Risk is spread over all investors | After large losses; peak perils |
| Parameter uncertainty | Probabilities are known | Rare events, short data, changing climate |
| Tail skew | Only mean and variance matter | High layers, low probabilities |

**What this means for pricing.** Read $e^{-rT}E[\text{payoff}]$ as the *actuarial value*. A seller of protection adds a **risk loading**, so for the buyer of an option or of reinsurance it is typically a lower bound on the price. It also explains why the loading, as a *multiple* of expected loss, is typically greatest for the highest layers of [Section 10.8](#108-pricing-an-excess-of-loss-layer-beyond-hull). None of this contradicts Hull's argument: as capital flows in from diversified investors, which is exactly what CAT bonds encourage, premia should shrink toward the zero-beta benchmark.

---

## 11. Complete Worked Solutions to All Practice Questions (35.1–35.16)

> **Conventions.** Questions are paraphrased.

### Question 35.1
**Problem:** What do HDD and CDD mean?

**Solution:**
With $A$ the average of the day's highest and lowest temperatures in °F at a specified station:
- **Heating degree days:** $\text{HDD}=\max(0,65-A)$, a measure of the energy needed for heating that day.
- **Cooling degree days:** $\text{CDD}=\max(0,A-65)$, a measure of the energy needed for cooling.

Contracts are usually written on the cumulative total for a month.

---

### Question 35.2
**Problem:** How is a typical natural gas forward structured?

**Solution:**
One side agrees to deliver a **specified amount** of gas at a **specified price** to a **specified location**, at a **roughly uniform rate during a particular month**. The seller is usually responsible for moving the gas through pipelines to that location. It is delivery over a period, not on a single day.

---

### Question 35.3
**Problem:** Distinguish the historical data approach from the risk-neutral approach. When do they agree?

**Solution:**

| | Historical data | Risk-neutral |
|---|---|---|
| Expected payoff | Real-world, estimated from past data | In a risk-neutral world, consistent with market prices |
| Discount rate | Risk-free | Risk-free |
| Valid | Only when the risk is not priced | Always, given no arbitrage |

They agree when the underlying variables have **no systematic risk**, that is, a zero market price of risk. Expected growth rates are then the same in both worlds. Weather and catastrophe losses are the main examples.

---

### Question 35.4
**Problem:** Every July day has a minimum of 68°F and a maximum of 82°F. Find the payoff from a call on cumulative July CDD with strike 250 and $\$5{,}000$ per degree day.

**Solution:**
$$A=\frac{68+82}2=75,\qquad\text{daily CDD}=75-65=10,\qquad\text{cumulative}=31\times10=310$$
$$\text{Payoff}=(310-250)\times\$5{,}000=\mathbf{\$300{,}000}$$

---

### Question 35.5
**Problem:** Why is electricity more volatile than other energy sources?

**Solution:**
Because it **cannot easily be stored**. For oil and gas, inventories absorb a surge in demand. For electricity, supply at each moment is limited by the capacity of plants in the region and the transmission lines into it. When a heat wave pushes demand toward capacity, price has to do all the adjusting. Spot prices have risen by as much as 1,000% for short periods, then fallen back when the weather changed.

---

### Question 35.6
**Problem:** Why does the historical data approach suit weather derivatives and CAT bonds?

**Solution:**
Their payoffs depend on temperature and on catastrophe losses, which have **no systematic risk**. The market does not reward investors for bearing them, so expected payoffs estimated from history also apply in the risk-neutral world and can be discounted at the risk-free rate. Evidence for CAT bonds: Litzenberger et al. found no significant correlation between their returns and those of the stock market.

A practical point supports this: uncertainty about these variables hardly grows with the horizon, so the historical distribution remains relevant for contracts several years ahead.

---

### Question 35.7
**Problem:** "HDD and CDD can be regarded as payoffs from options on temperature." Explain.

**Solution:**
Let the underlying be $A$, the day's average temperature, with a strike of 65°F.
- $\text{HDD}=\max(65-A,0)$ is the payoff from a **put**.
- $\text{CDD}=\max(A-65,0)$ is the payoff from a **call**.

Cumulative HDD is therefore the total payoff on a **strip of daily puts**. An option on cumulative HDD is an option on that portfolio of options, so it resembles a compound option. In months when every day is below 65°F, cumulative HDD is just $65n-\sum A$ for the $n$ days, a linear function of average temperature.

---

### Question 35.8
**Problem:** You have 50 years of temperature data. How would you value a forward on cumulative CDD for a particular month?

**Solution:**
1. **Compute** each day's $A$ and CDD for that month in all 50 years, at the contract's weather station.
2. **Sum** to get 50 values of cumulative CDD.
3. **Check the data** for station moves, missing values and outliers.
4. **Look for a trend**, for example by regressing cumulative CDD on the year. If one is accepted, *extrapolate it to the contract year*; do not just use the average.
5. **Adjust** for meteorologists' forecasts if they are informative.
6. The result is the expected cumulative CDD, $\hat C$. Since there is no systematic risk, $\hat C$ is the **forward price**.
7. **Value an existing long forward** with delivery level $K$ and payment rate $R$ per degree day:
$$f=R\,(\hat C-K)\,e^{-rT}$$

A forward is linear, so only the **mean** is needed. For an option, a full probability distribution would have to be fitted as well.

---

### Question 35.9
**Problem:** Is the volatility of the 1-year forward price of oil greater or less than that of the spot price?

**Solution:**
**Less.** Oil prices mean-revert. If the spot price jumps today, part of the move is expected to have disappeared in a year, so the 1-year forward moves by less. In model (35.2) the volatility of the forward is $\sigma e^{-a}$, against $\sigma$ for spot. With $a=0.5$ and $\sigma=35\%$, it is 21.2% ([Section 10.2](#102-the-samuelson-effect-beyond-hull)).

With *no* mean reversion ($a=0$ and constant interest rates and convenience yield), the two would be equal.

---

### Question 35.10
**Problem:** What characterizes an energy source with very high volatility and very high mean reversion? Give an example.

**Solution:**
The price makes **large moves that disappear quickly**: spikes caused by short-lived imbalances between supply and demand that cannot be smoothed by storage. The imbalance ends when conditions normalize, and price falls back.

The example is **electricity**. A heat wave produces a spike that ends with the heat wave. A consequence is that long-dated forwards are far less volatile than spot.

---

### Question 35.11
**Problem:** How can an energy producer use derivatives to hedge?

**Solution:**
The producer faces **price risk** and **volume risk**.
1. Use historical monthly data to estimate $Y=a+bP+cT+\epsilon$, where $Y$ is profit, $P$ the average energy price and $T$ the relevant HDD or CDD.
2. Hedge price risk with a position of $-b$ in **energy** forwards or futures.
3. Hedge volume risk with a position of $-c$ in **weather** forwards or futures.
4. Use the same relationship to assess option strategies, for example puts on the energy price or on HDD, which keep the upside.

[Section 9](#9-section-358--how-an-energy-producer-can-hedge-risks) has a numerical example.

---

### Question 35.12
**Problem:** Explain a $5\times8$ electricity option with daily exercise and one with monthly exercise. Which is worth more?

**Solution:**
Both concern power for the **off-peak hours (11 p.m. to 7 a.m.), Monday to Friday**, during a specified month at a specified strike price.
- **Daily exercise:** on each day, with one day's notice, the holder chooses whether to receive that day's power at the strike.
- **Monthly exercise:** at the start of the month, the holder makes one decision covering the whole month.

**Daily exercise is worth more.** The holder can reproduce any monthly decision by making the same choice every day, and can also do better by taking power only on expensive days. It is a *portfolio of options* rather than an *option on a portfolio*.

**Size of the gap (beyond Hull).** Model (35.2) with $a=20$, $\sigma=200\%$, a flat forward curve at 50, $K=50$, $r=3\%$, and a 30-day month starting in 3 months (every day counted, for simplicity):

| Exercise | Value per MWh |
|---|---:|
| Daily | 6.23 |
| Monthly | 2.94 |

Daily is worth more than twice as much. Mean reversion explains it: what is known on the first day says little about prices late in the month.

---

### Question 35.13
**Problem:** Explain how CAT bonds work.

**Solution:**
- A subsidiary of an insurance company **issues** a bond paying a **higher-than-normal interest rate**.
- In return, holders agree to provide **excess-of-loss reinsurance**. If specified catastrophe losses fall in a given range, interest, principal or both are used to meet claims.
- *Example:* to cover California earthquake losses between $\$30$ million and $\$40$ million, issue $\$10$ million of bonds. Losses of $\$34$ million would cost holders $\$4$ million, or 40% of principal; losses of $\$40$ million or more would cost them everything.
- If only interest is at risk, the issue must be much larger.

The holder is effectively long a risk-free bond and short a bull spread on catastrophe losses.

---

### Question 35.14
**Problem:** A B-rated corporate bond and a CAT bond have the same coupon, maturity, price and expected losses over time. Which should a portfolio manager buy?

**Solution:**
**The CAT bond.** Same price, promised payments and expected losses mean the **same expected return**. The risks differ:

| | Corporate bond | CAT bond |
|---|---|---|
| Source of loss | Default, more likely in recessions | Natural catastrophe |
| Correlation with the market | Positive | About zero |
| Risk | Partly **systematic** | **Diversifiable** |

In a diversified portfolio the CAT bond adds little risk, so it improves the risk–return trade-off. Put differently, the corporate bond should offer a *higher* expected return to be equally attractive.

*Caveats:* the argument requires a well-diversified portfolio, several unrelated perils rather than many bonds on the same one, and adequate liquidity.

---

### Question 35.15
**Problem:** A commodity has constant volatility $\sigma$ and an expected growth rate that depends only on time. Show that in the traditional risk-neutral world $\ln S_T\sim\phi\left[\ln F(T)-\tfrac12\sigma^2T,\ \sigma^2T\right]$.

**Solution:**
The process is $dS/S=\mu(t)\,dt+\sigma\,dz$. By Itô's lemma,
$$d\ln S=\left[\mu(t)-\tfrac12\sigma^2\right]dt+\sigma\,dz$$
Integrating from 0 to $T$:
$$\ln S_T=\ln S_0+\int_0^T\mu(t)\,dt-\tfrac12\sigma^2T+\sigma z(T),\qquad z(T)\sim\phi(0,T)$$
So $\ln S_T$ is normal with variance $\sigma^2T$ and mean $\ln S_0+\int_0^T\mu(t)dt-\frac12\sigma^2T$.

From Section 35.4, $F(T)=\hat E(S_T)=S_0e^{\int_0^T\mu(t)dt}$, that is,
$$\ln F(T)=\ln S_0+\int_0^T\mu(t)\,dt$$
Substituting:
$$\boxed{\ln S_T\sim\phi\left[\ln F(T)-\tfrac12\sigma^2T,\ \sigma^2T\right]}\qquad∎$$

**Significance.** Only $F(T)$ matters, not the path of $\mu(t)$. This is exactly the distribution assumed by Black's model, so it proves that **Black's model values European options on the spot**. With mean reversion the same result holds with $\sigma^2T$ replaced by $v(T)$.

---

### Question 35.16
**Problem:** The 1- and 2-year futures prices are $\$21$ and $\$22$ instead of $\$22$ and $\$23$. How does the tree in Figure 35.2 change, and how does the American option in Example 35.3 change?

**Solution:**
**Tree.** The tree for $X$, its probabilities and the reaching probabilities do not change. Only the displacements do. Since $\alpha_i=\ln F_i-(\text{constant})$, every node in a column is **scaled** by the ratio of new to old futures price:

| | Old $\alpha$ | New $\alpha$ | Scale factor |
|---|---:|---:|---:|
| Year 1 | 3.0710 | **3.0245** | 21/22 |
| Year 2 | 3.0993 | **3.0548** | 22/23 |
| Year 3 | 3.1288 | 3.1288 | 1 |

```
  t=0        t=1        t=2        t=3 (unchanged)
                        E 42.42    J 45.68
             B 29.11    F 30.00    K 32.30
  A 20.00    C 20.58    G 21.22    L 22.85
             D 14.56    H 15.01    M 16.16
                        I 10.61    N 11.43
```

**Option.** Rolling back with $K=20$ and $r=3\%$:

| Node | Continuation | Exercise | Value |
|---|---:|---:|---:|
| E, F | 0 | 0 | 0 |
| G | 0.62 | 0 | 0.62 |
| H | 3.46 | 4.99 | **4.99** (exercise) |
| I | 7.48 | 9.39 | **9.39** (exercise) |
| B | 0.13 | 0 | 0.13 |
| C | 1.21 | 0 | 1.21 |
| D | 4.43 | 5.44 | **5.44** (exercise) |
| **A** | **1.68** | 0 | **1.68** |

$$0.97045\,(0.1667\times0.13+0.6666\times1.21+0.1667\times5.44)=\mathbf{\$1.68}$$

The value rises from $\$1.50$ on a consistent rollback of the original tree (Hull prints $\$1.48$) to $\$1.68$, an increase of about $\$0.18$. Lower spot prices at years 1 and 2 make early exercise more profitable.

> **Insight.** The *European* put is worth $\$1.165$ on **both** trees, because it depends only on the year-3 futures price. The whole change comes from the early exercise premium.

---

### Answer Key at a Glance

| Question | Answer |
|---|---|
| 35.4 | $\$300{,}000$ |
| 35.9 | Less than spot |
| 35.10 | Electricity |
| 35.12 | Daily exercise is worth more |
| 35.14 | The CAT bond |
| 35.16 | Node values scale by $21/22$ and $22/23$; option $=\$1.68$ |

---

## 12. Python Toolkit

The block below is self-contained (NumPy and SciPy). Running it re-checks the examples, the numerical practice answers and the main extension results.

```python
import numpy as np
from math import exp, log, sqrt, ceil
from scipy.stats import norm
from scipy.integrate import quad
from scipy.linalg import expm
from scipy.signal import lfilter
N = norm.cdf

# ---------- Black / lognormal expectations ----------
def call_exp(F, K, s):                    # E[max(V-K,0)], E[V]=F, sd(ln V)=s: eq. (15A.1)
    d1 = log(F / K) / s + s / 2
    return F * N(d1) - K * N(d1 - s)

def put_exp(F, K, s):
    return call_exp(F, K, s) - F + K

# ---------- one-factor mean-reverting model, eq. (35.2) ----------
def var_x(a, sig, t):                     # variance of ln S(t)
    return sig**2 * (1 - exp(-2 * a * t)) / (2 * a) if a else sig**2 * t

class Tree:
    """Hull-White style trinomial tree for ln S fitted to futures prices."""
    def __init__(self, S0, fut, a, sig, dt):
        self.n, self.dt, self.S0 = len(fut), dt, S0
        self.J = J = ceil(0.184 / (a * dt))
        dx = sig * sqrt(3 * dt); j = np.arange(-J, J + 1); m = a * j * dt
        pu = 1/6 + (m*m - m)/2; pm = 2/3 - m*m; pd = 1/6 + (m*m + m)/2
        k = j.copy()                      # central successor
        pu[-1], pm[-1], pd[-1] = 7/6 + (m[-1]**2 - 3*m[-1])/2, -1/3 - m[-1]**2 + 2*m[-1], 1/6 + (m[-1]**2 - m[-1])/2
        pd[0], pm[0], pu[0] = pu[-1], pm[-1], pd[-1]
        k[-1] -= 1; k[0] += 1
        self.P = np.zeros((2*J + 1, 2*J + 1))
        for i in range(2*J + 1):
            for q, s in ((pu, 1), (pm, 0), (pd, -1)):
                self.P[i, k[i] + J + s] += q[i]
        self.Q = [np.eye(2*J + 1)[J]]; self.alpha = [log(S0)]
        for F in fut:
            self.Q.append(self.Q[-1] @ self.P)
            self.alpha.append(log(F / (self.Q[-1] @ np.exp(j * dx))))
        self.S = [np.exp(al + j * dx) for al in self.alpha]

    def price(self, payoff, r, american=False):
        V = payoff(self.S[-1]); self.V = [V]; d = exp(-r * self.dt)
        for i in range(self.n - 1, -1, -1):
            V = d * (self.P @ V)
            if american: V = np.maximum(V, payoff(self.S[i]))
            self.V.insert(0, V)
        return V[self.J]

    def swing(self, K, r, rights):
        """Up to `rights` exercises, at most one per step (steps 1..n)."""
        d = exp(-r * self.dt); W = np.zeros((rights + 1, 2*self.J + 1))
        for i in range(self.n, 0, -1):
            pay = np.maximum(self.S[i] - K, 0); H = W.copy()
            W[1:] = np.maximum(H[1:], pay + H[:-1])
            W = d * (W @ self.P.T)
        return W[rights, self.J]

# ---------- weather, spreads, jumps, two factors ----------
def hdd(tmax, tmin): return max(0, 65 - (tmax + tmin) / 2)
def cdd(tmax, tmin): return max(0, (tmax + tmin) / 2 - 65)

def kirk(F1, F2, K, s1, s2, rho, T, r):   # call on F1 - F2 - K
    w = F2 / (F2 + K)
    s = sqrt(s1**2 - 2*rho*s1*s2*w + (s2*w)**2)
    return exp(-r * T) * call_exp(F1, F2 + K, s * sqrt(T))

def jump_factor(lam, m, s, a, t):         # E[S] with jumps / E[S] without
    return exp(lam * quad(lambda u: exp(m*exp(-a*u) + s*s*exp(-2*a*u)/2) - 1, 0, t)[0])

def gibson_schwartz(S, y, r, k, al, s1, s2, rho, T):
    B = (1 - exp(-k * T)) / k
    A = (r - al + s2**2/(2*k*k) - s1*s2*rho/k) * T + s2**2 * (1 - exp(-2*k*T)) / (4*k**3) \
        + (al*k + s1*s2*rho - s2**2/k) * (1 - exp(-k*T)) / k**2
    return S * exp(-y * B + A)

def gs_three_factor(S, y, r, k, al, s1, s2, rho, T, m, rbar, s3, r13=0, r23=0):
    B = lambda c, u: (1 - exp(-c * u)) / c    # Schwartz (1997) three-factor futures price
    adj = quad(lambda u: (s2*B(k, u))**2 + (s3*B(m, u))**2 - 2*rho*s1*s2*B(k, u)
               + 2*r13*s1*s3*B(m, u) - 2*r23*s2*s3*B(k, u)*B(m, u), 0, T)[0]
    return S * exp(-y*B(k, T) - al*(T - B(k, T)) + r*B(m, T) + rbar*(T - B(m, T)) + adj/2)

def spike_prob(l_up, l_down, t):          # P(spike regime at t | normal at 0)
    return l_up / (l_up + l_down) * (1 - exp(-(l_up + l_down) * t))

# ---------- historical estimation (Section 5.8) ----------
def ar1_to_ou(phi, sd, dt):               # AR(1) coefficient, residual sd -> a, sigma
    a = -log(phi) / dt
    return a, sd * sqrt(2 * a / (1 - phi**2))

def fit_ou(x, dt, threshold=None):
    """OLS of x[t+1] on x[t], x = deseasonalized ln S. With a threshold, iteratively
    drops jumps. Returns a, sigma, jump rate, jump mean, jump sd."""
    X, Y = x[:-1], x[1:]; keep = np.ones(len(X), bool)
    for _ in range(100):
        phi, c = np.polyfit(X[keep], Y[keep], 1)
        e = Y - c - phi * X; sd = e[keep].std()
        new = np.abs(e) <= threshold * sd if threshold else keep
        if np.array_equal(new, keep): break
        keep = new
    a, sig = ar1_to_ou(phi, sd, dt); z = e[~keep]
    if len(z) == 0: return a, sig, 0.0, 0.0, 0.0
    return a, sig, len(z) / (len(X) * dt), z.mean(), sqrt(max(z.var() - sd**2, 0))

if __name__ == "__main__":
    def check(name, x, target, tol):
        assert abs(x - target) <= tol, (name, x, target)
        print(f"{name:<36}{x:>14.4f}")

    check("Ex 35.1 annual growth", 6 * log(62.70 / 60.60), .204, .0005)
    cost = 100 + 20 * sum(exp(-.1 * t) for t in (.25, .5, .75))
    check("Ex 35.2 NPV ($000)", 300 * .644 * exp(-.1) - cost, 17.729, .0005)
    check("Ex 35.2 break-even (cents)", 100 * cost * exp(.1) / 300, 57.87, .005)

    put = lambda S: np.maximum(20 - S, 0)
    t1 = Tree(20, [22, 23, 24], .1, .2, 1.0); t2 = Tree(20, [21, 22, 24], .1, .2, 1.0)
    print("Tree for S:", *[s.round(2) for s in t1.S[1:]], sep="\n  ")
    check("Ex 35.3 American put (Hull: 1.48)", t1.price(put, .03, True), 1.50, .005)
    check("Q35.16 American put", t2.price(put, .03, True), 1.68, .005)
    check("European put, both trees", t1.price(put, .03), t2.price(put, .03), 1e-12)
    n = 100; T = np.arange(1, 3 * n + 1) / n
    fine = Tree(20, np.interp(T, [0, 1, 2, 3], [20, 22, 23, 24]), .1, .2, 1 / n)
    exact = exp(-.09) * put_exp(24, 20, sqrt(var_x(.1, .2, 3)))
    check("European put, fine tree vs Black", fine.price(put, .03), exact, .002)
    check("American put, fine tree", fine.price(put, .03, True), 1.447, .002)

    d = np.interp([1, 2], [0, 3], [40 / .95, 44 / 1.1])
    check("Seasonal futures, October", d[0] * .85, 35.2, .05)
    check("Seasonal futures, November", d[1] * .80, 32.6, .05)

    check("HDD on a 68/44 day", hdd(68, 44), 9, 0)
    check("Q35.4 payoff", 5000 * max(31 * cdd(82, 68) - 250, 0), 300000, 0)
    for mean, target in ((710, 243400), (697, 175100)):
        check(f"Ex 35.4 value, mean {mean}", 1e4 * exp(-.03) * call_exp(mean, 700, .07), target, 60)

    check("10.2 call on 2-year futures",
          exp(-.03) * call_exp(60, 60, sqrt(var_x(.5, .35, 1) * exp(-1))), 3.92, .005)
    check("10.3 Gibson-Schwartz 1y futures",
          gibson_schwartz(60, .10, .03, 1.5, .06, .35, .35, .7, 1), 55.91, .005)
    check("10.4 spark spread (Kirk)", kirk(50, 40, 3, .5, .4, .6, .5, .03), 9.38, .005)
    power = Tree(50, [50] * 30, 20, 2.0, 1 / 360)
    for rights, target in ((1, 10.79), (10, 87.93), (30, 159.40)):
        check(f"10.5 swing, {rights} rights", power.swing(50, .03, rights), target, .005)
    check("10.6 jump factor, 0.25 years", jump_factor(4, .3, .2, 20, .25), 1.069, .0005)
    check("10.8 layer 30-40 ($m)", call_exp(20, 30, .8) - call_exp(20, 40, .8), 1.380, .0005)

    check("3.3 gold forward, lease 0.5%", 1800 * exp(.03 - .005), 1845.57, .005)
    coal = 100 / (6.978 * .36)
    check("4.5 dark spread", 75 - coal, 35.19, .005)
    check("4.5 clean dark spread", 75 - coal - 20 * .34 / .36, 16.30, .005)

    # 5.8: exact inversion, then recovery from simulated daily data
    a0, s0, dt = 2.0, .4, 1 / 252; phi = exp(-a0 * dt); sd = sqrt(var_x(a0, s0, dt))
    a, s = ar1_to_ou(phi, sd, dt)
    check("5.8 AR(1) inversion, a", a, a0, 1e-9)
    check("5.8 AR(1) inversion, sigma", s, s0, 1e-9)
    rng = np.random.default_rng(35); n = 252 * 1000
    eps = sd * rng.standard_normal(n)
    jumps = np.where(rng.random(n) < 4 * dt, rng.normal(.3, .1, n), 0)
    simulate = lambda shocks: log(50) + lfilter([1], [1, -phi], shocks)
    a, s, *_ = fit_ou(simulate(eps), dt)
    check("5.8 simulated, a", a, a0, 3 * sqrt(2 * a0 / 1000))     # 3 standard errors
    check("5.8 simulated, sigma", s, s0, .003)
    spiky = simulate(eps + jumps)
    check("5.8 jumps unfiltered, sigma", fit_ou(spiky, dt)[1], .746, .005)
    a, s, lam, jm, js = fit_ou(spiky, dt, threshold=4)
    check("5.8 jumps filtered, a", a, a0, 3 * sqrt(2 * a0 / 1000))
    check("5.8 jumps filtered, sigma", s, s0, .003)
    check("5.8 jump rate", lam, 4, .2)
    check("5.8 jump mean", jm, .3, .01)
    check("5.8 jump s.d.", js, .1, .01)

    # 10.1: median node, and probabilities versus Arrow-Debreu prices
    check("10.1 exact median, year 1", 22 * exp(-var_x(.1, .2, 1) / 2), 21.60, .005)
    for i, F in enumerate((22, 23, 24), 1):
        P0 = exp(-.03 * i); QAD = P0 * t1.Q[i]
        check(f"10.1 sum Q S, year {i}", t1.Q[i] @ t1.S[i], F, 1e-9)
        check(f"10.1 sum Q_AD S, year {i}", QAD @ t1.S[i], P0 * F, 1e-9)

    gs = (60, .10, .03, 1.5, .06, .35, .35, .7)
    check("10.3 three-factor, sigma3 = 0", gs_three_factor(*gs, 5, .2, .03, 0), gibson_schwartz(*gs, 5), 1e-6)
    check("10.3 three-factor, 10 years", gs_three_factor(*gs, 10, .2, .03, .01), 32.59, .005)

    # 10.6: two-speed spike decay, checked by Monte Carlo, and regime switching
    check("10.6 jump factor at base speed", jump_factor(4, .3, .2, 2, .25), 1.328, .0005)
    J = jump_factor(4, .3, .2, 200, .25)
    check("10.6 jump factor at spike speed", J, 1.007, .0005)
    M = 500000; cnt = rng.poisson(4 * .25, M); path = np.repeat(np.arange(M), cnt)
    age = rng.uniform(0, .25, cnt.sum()); size = rng.normal(.3, .2, cnt.sum())
    Y = np.bincount(path, size * np.exp(-200 * age), M)
    check("10.6 same, Monte Carlo", np.exp(Y).mean(), J, .0004)
    f = log(50) - var_x(2, .4, .25) / 2 - log(J)
    check("10.6 two-speed refit of F = 50", exp(f + var_x(2, .4, .25) / 2) * np.exp(Y).mean(), 50, .02)
    check("10.6 spike after 7 days", exp(log(2) * exp(-200 * 7 / 365)) - 1, .015, .0005)
    G = np.array([[-6, 6], [100, -100]])
    check("10.6 spike-regime probability", spike_prob(6, 100, .01), expm(G * .01)[0, 1], 1e-10)
    check("10.6 long-run spike fraction", spike_prob(6, 100, 5), .0566, .00005)

    var_n = lambda n, sp: .36 * ((.02 * .98 - sp**2) / n + sp**2)     # n bonds, 60% loss
    check("10.10 s.d., 100 bonds (%)", 100 * sqrt(var_n(100, .01)), 1.03, .005)
    check("10.10 s.d., 100 bonds, p known", 100 * sqrt(var_n(100, 0)), .84, .005)
    check("10.10 skewness of CAT loss", .96 / sqrt(.02 * .98), 6.86, .005)
    print("All checks passed.")
```

---

## 13. Formula Sheet, Pitfalls & Mastery Checklist

### 13.1 Formula Sheet

| Topic | Formula |
|---|---|
| Futures and spot | $F(t)=\hat E[S(t)]$ |
| Simple model | $dS/S=\mu(t)dt+\sigma dz$, $\;\mu(t)=\partial\ln F(t)/\partial t$ |
| Distribution, simple model | $\ln S_T\sim\phi[\ln F(T)-\frac12\sigma^2T,\ \sigma^2T]$ |
| Mean reversion | $d\ln S=[\theta(t)-a\ln S]dt+\sigma dz$ |
| Same, for $dS/S$ | $\theta^*(t)=\theta(t)+\frac12\sigma^2$ |
| Variance of $\ln S(t)$ | $\sigma^2(1-e^{-2at})/(2a)$ |
| Tree spacing, displacement | $\Delta X=\sigma\sqrt{3\Delta t}$, $\;\alpha_i=\ln[F_i/\sum_jQ_{i,j}e^{j\Delta X}]$ |
| Exact drift | $\theta(t)=\partial\ln F/\partial t+a\ln F-\frac{\sigma^2}4(1+e^{-2at})$ |
| Futures volatility | $\sigma e^{-a(T-t)}$ |
| Seasonality | Divide by factor → interpolate → multiply by factor |
| Degree days | $\text{HDD}=\max(0,65-A)$, $\;\text{CDD}=\max(0,A-65)$ |
| Weather and insurance value | $e^{-rT}\times$ historical expected payoff |
| Lognormal expected payoff | $E[\max(V-K,0)]=E(V)N(d_1)-KN(d_2)$ |
| Excess-of-loss layer $[A,B]$ | $\max(L-A,0)-\max(L-B,0)$ |
| Producer's hedge | $Y=a+bP+cT+\epsilon$; positions $-b$ and $-c$ |
| Metal lease rate | $F(t)=S(0)e^{(r-l)t}$, $\;l=y-u$ |
| Clean dark spread | $P_{\text{power}}-H_{\text{coal}}P_{\text{coal}}-$ emissions cost |
| Estimation from history | $a=-\ln\phi/\Delta t$, $\;\sigma=\text{sd}(\varepsilon)\sqrt{2a/(1-\phi^2)}$ |
| Median versus futures price | $e^{\alpha(t)}=F(t)e^{-v(t)/2}$ |
| Arrow–Debreu price | $Q^{\text{AD}}_{i,j}=P(0,t_i)Q_{i,j}$ (non-random rates) |
| Two-speed model | $\ln S_t=f(t)+X_t^{\text{base}}+Y_t^{\text{spike}}$ |

### 13.2 Common Pitfalls
1. **Giving a commodity the drift $r$.** Use the futures curve instead.
2. **Assigning mean reversion to gold or silver.** For investment assets it implies arbitrage.
3. **Using $\sigma\sqrt T$ with mean reversion.** Use $\sqrt{v(T)}$.
4. **Applying spot volatility to long-dated futures options.** Futures volatility declines with maturity.
5. **Interpolating a seasonal futures curve directly.** Deseasonalize first.
6. **Discounting inside $Q_{i,j}$.** In the commodity tree these are probabilities, not state prices.
7. **Confusing $\theta$ and $\theta^*$.** They differ by $\frac12\sigma^2$.
8. **Multiplying a weather standard deviation by $\sqrt T$.** Its uncertainty barely grows with the horizon.
9. **Using the sample average when there is a trend.** The average belongs to the middle of the sample.
10. **Mixing up HDD and CDD.** HDD is a put on temperature; CDD is a call.
11. **Using $A$ as the 24-hour mean.** It is the average of the high and the low.
12. **Hedging only price.** Volume risk needs weather derivatives.
13. **Centering the tree on the futures price.** The median is lower, by the factor $e^{-v/2}$.
14. **Estimating volatility without removing spikes.** In Section 5.8 it nearly doubles $\sigma$.
15. **Letting spikes decay at the everyday reversion rate.** Use two speeds or two regimes.
16. **Ignoring the trigger on a CAT bond.** Index and parametric triggers leave the insurer with basis risk.

### 13.3 Mastery Checklist
Before moving to **Chapter 36 (Real Options)**, make sure you can do each of these without notes:

- [ ] Explain why agricultural, metal and energy prices behave differently.
- [ ] Explain why a low stocks-to-use ratio means high volatility.
- [ ] Say why gold cannot follow a mean-reverting process but copper can.
- [ ] Describe $5\times8$, $5\times16$ and $7\times24$ contracts and swing options.
- [ ] Derive $\mu(t)=\partial\ln F(t)/\partial t$ and apply it to a futures curve.
- [ ] Value an investment with a commodity payoff, stating both assumptions behind Example 35.2.
- [ ] Build the three-step tree in Figure 35.2 from scratch.
- [ ] Price the American put, and explain why this guide gets \$1.50 rather than \$1.48.
- [ ] Interpolate a seasonal futures curve.
- [ ] Explain how jumps change the calibration of $\theta(t)$.
- [ ] Derive the declining term structure of futures volatility.
- [ ] Compute HDD, CDD and the payoff on a capped weather option.
- [ ] Show that an excess-of-loss layer is a bull spread.
- [ ] Reproduce Example 35.4, with and without the trend adjustment.
- [ ] Justify using historical data for weather and CAT derivatives, and not for oil.
- [ ] Set up a producer's regression hedge and convert it into numbers of contracts.
- [ ] Relate the lease rate, repo rate and convenience yield to the gold forward curve.
- [ ] Compute spark, dark and clean dark spreads.
- [ ] Estimate $a$ and $\sigma$ from an AR(1) regression, and explain why $a$ is imprecise.
- [ ] Compare indemnity, industry-loss and parametric triggers in terms of basis risk and moral hazard.
- [ ] Explain when a swing option needs LSMC instead of a tree.
- [ ] Give three reasons why zero-beta CAT risk can still earn a premium.
