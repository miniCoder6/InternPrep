# Chapter 17: Options on Stock Indices and Currencies — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 17 (pp. 384–400)

> **Chapter Thesis:** A stock index and a foreign currency are both assets that pay a **continuous yield**: the dividend yield $q$ in one case, the foreign risk-free rate $r_f$ in the other. One substitution, $S_0 \to S_0e^{-qT}$, therefore extends the European Black–Scholes–Merton (BSM) results to both markets. Economically, index puts are **portfolio insurance** (scaled by beta), currency options are **insurance on exchange rates**, and range forwards are insurance financed by surrendering upside. The same yield that lowers call values also makes early exercise of American calls rational.

---

## Table of Contents

1. [Big Picture: One Yield, Three Asset Classes](#1-big-picture-one-yield-three-asset-classes)
2. [Section 17.1 — Options on Stock Indices & Portfolio Insurance](#2-section-171--options-on-stock-indices--portfolio-insurance)
3. [Section 17.2 — Currency Options & Range Forwards](#3-section-172--currency-options--range-forwards)
4. [Section 17.3 — Options on Stocks Paying Known Dividend Yields](#4-section-173--options-on-stocks-paying-known-dividend-yields)
5. [Section 17.4 — Valuation of European Stock Index Options](#5-section-174--valuation-of-european-stock-index-options)
6. [Section 17.5 — Valuation of European Currency Options](#6-section-175--valuation-of-european-currency-options)
7. [Section 17.6 — American Options](#7-section-176--american-options)
8. [Advanced Quantitative Extensions & Practitioner Topics](#8-advanced-quantitative-extensions--practitioner-topics)
9. [Complete Worked Solutions to All Practice Questions (17.1–17.26)](#9-complete-worked-solutions-to-all-practice-questions-1711726)
10. [Formula Sheet, Pitfalls & Mastery Checklist](#10-formula-sheet-pitfalls--mastery-checklist)

**Conventions.** Rates and yields are continuously compounded unless stated otherwise. $N(\cdot)$ and $n(\cdot)$ are the standard normal CDF and density. In FX sections $S_0$ is the **domestic price of one unit of foreign currency** (USD per GBP, say), $r \equiv r_d$ is the domestic rate and $r_f$ the foreign rate. In the CAPM sections only, $r_f$ denotes the risk-free rate, as is standard there. Numbers labelled *illustrative* use inputs that are not from Hull.

---

## 1. Big Picture: One Yield, Three Asset Classes

| Underlying | Yield $q$ | Forward price $F_0$ | Who receives the yield |
|---|---|---|---|
| Non-dividend stock / total-return index | $0$ | $S_0e^{rT}$ | Nobody (reinvested inside the index) |
| Stock or price index with dividend yield | $q$ | $S_0e^{(r-q)T}$ | Holder of the shares, **not** the option holder |
| Foreign currency | $r_f$ | $S_0e^{(r-r_f)T}$ | Holder of the foreign deposit, **not** the option holder |

The last column is the whole story. An option holder does not collect the yield while waiting, so:

- a **call** is worth less than on a non-paying asset, because the asset leaks value before the holder can own it;
- a **put** is worth more, for the same reason;
- an **American call** may be exercised early, because exercising starts the flow of yield.

---

## 2. Section 17.1 — Options on Stock Indices & Portfolio Insurance

### 2.1 The Contracts

| Ticker | Index | Style | Note |
|---|---|---|---|
| **SPX** | S&P 500 | European | Benchmark institutional contract |
| **OEX** | S&P 100 | **American** | Early exercise is possible |
| **XEO** | S&P 100 | European | Same index as OEX, so OEX − XEO isolates the early-exercise premium |
| **DJX** | Dow Jones Industrial Average | European | Written on **0.01 ×** the quoted Dow |
| **NDX** | Nasdaq 100 | European | Technology-heavy |

CBOE also offers LEAPS (long-dated) and flex options on indices.

**Multiplier and cash settlement.** One contract is usually on **100 times** the index. No basket of shares is delivered. On exercise the holder receives, and the writer pays,

$$\text{Call: } (S-K)\times 100 \qquad\qquad \text{Put: } (K-S)\times 100$$

where $S$ is the index at the close of trading on the exercise day.

> **Example.** A quoted price of $51.83$ means one contract costs $\$5{,}183$. If an SPX-style 900 call finishes with the index at 930, the holder receives $(930-900)\times100=\$3{,}000$.

**Practitioner detail (beyond the text).**
- Standard third-Friday SPX options are **a.m.-settled**: the settlement value is computed from the *opening* prices of the constituents on expiration Friday, although the options stop trading the day before. The holder therefore bears overnight gap risk with no ability to trade the option. SPX Weeklys (SPXW) are **p.m.-settled**.
- Exercising an American cash-settled option is awkward. The amount is fixed at that day's close, so someone who exercises intraday does not know the exact payoff.

**Why cash settlement?** Delivering 500 stocks in exact index weights would be expensive. Cash settlement transfers the same economic value without that friction.

### 2.2 Portfolio Insurance When $\beta = 1$

Let the portfolio be worth $V_P$ and the index stand at $S_0$. If $\beta = 1$ and the portfolio's dividend yield equals the index's, percentage changes in the two match approximately. The portfolio then behaves like $V_P/S_0$ units of the index, so insure it with

$$\boxed{N_{\text{puts}}=\frac{V_P}{100\,S_0}}\qquad\text{at strike } K = S_0\,\frac{V_{\min}}{V_P}$$

**Hull's example.** $V_P=\$500{,}000$, $S_0=1{,}000$, floor $V_{\min}=\$450{,}000$, horizon three months.

- Contracts: $500{,}000/(100\times1{,}000)=\mathbf{5}$. Strike: $1{,}000\times0.9=\mathbf{900}$.
- If the index falls to 880, the portfolio is worth about $\$440{,}000$ and the puts pay $5\times(900-880)\times100=\$10{,}000$.
- Total: $\$440{,}000+\$10{,}000=\mathbf{\$450{,}000}$. ✓

### 2.3 Portfolio Insurance When $\beta \neq 1$

Two things change: **how many** puts, and **which strike**.

#### Step 1: the number of puts (match the slope)

Work with simple returns over the horizon. Let $r_f$ be the risk-free return, $q_I$ and $q_P$ the index and portfolio dividend yields, all **per period**. CAPM, with the residual ignored, gives

$$R_P-r_f=\beta\,(R_M-r_f),\qquad R_M=\frac{S_T-S_0}{S_0}+q_I,\qquad \frac{V_T}{V_P}=1+R_P-q_P$$

Substituting,

$$\boxed{\frac{V_T}{V_P}=1+r_f-q_P+\beta\left(\frac{S_T}{S_0}-1+q_I-r_f\right)}\tag{A}$$

The portfolio value is linear in $S_T$ with slope $\beta V_P/S_0$. One put contract has slope $-100$ below its strike. To cancel the slope,

$$\boxed{N=\frac{\beta V_P}{100\,S_0}}$$

#### Step 2: the strike (match the level)

The puts must start paying exactly when the portfolio reaches $V_{\min}$. Set $V_T=V_{\min}$ in (A) and solve for $S_T=K$:

$$\boxed{K_{\text{index}}=S_0\left[1+r_f-q_I+\frac{1}{\beta}\left(\frac{V_{\min}}{V_P}-1+q_P-r_f\right)\right]}\tag{B}$$

#### Step 3: the floor

For $S_T\le K$,

$$V_T+100N(K-S_T)=V_{\min}+\frac{\beta V_P}{S_0}(S_T-K)+\frac{\beta V_P}{S_0}(K-S_T)=V_{\min}$$

The floor holds **for every** $S_T \le K$, not only at $K$. For $S_T>K$ the puts expire worthless and $V_T>V_{\min}$.

### 2.4 Hull's $\beta=2$ Example

$V_P=\$500{,}000$, $S_0=1{,}000$, $r_f=12\%$ p.a., $q_I=q_P=4\%$ p.a., $T=3$ months, $V_{\min}=\$450{,}000$. Per quarter: $r_f=3\%$, $q=1\%$.

**Contracts:** $N=2\times\dfrac{500{,}000}{1{,}000\times100}=\mathbf{10}$.

**Reproducing Table 17.1 (index at 1,040):**

| Line | Calculation | Value |
|---|---|---:|
| Return from change in index | $40/1{,}000$ | 4% |
| Dividends from index | $0.25\times4\%$ | 1% |
| Total return from index | $4\%+1\%$ | 5% |
| Risk-free rate | $0.25\times12\%$ | 3% |
| Excess return from index | $5\%-3\%$ | 2% |
| Expected excess return from portfolio | $2\times2\%$ | 4% |
| Expected return from portfolio | $3\%+4\%$ | 7% |
| Dividends from portfolio | $0.25\times4\%$ | 1% |
| Expected increase in portfolio value | $7\%-1\%$ | 6% |
| Expected portfolio value | $500{,}000\times1.06$ | **\$530,000** |

**Strike from (B):**

$$K=1{,}000\left[1+0.03-0.01+\tfrac12(0.90-1+0.01-0.03)\right]=1{,}000[1.02-0.06]=\mathbf{960}$$

**Table 17.2 extended with the hedge:**

| Index | Unhedged portfolio | Payoff of 10 puts, $K=960$ | Hedged total |
|---:|---:|---:|---:|
| 1,080 | \$570,000 | \$0 | \$570,000 |
| 1,040 | \$530,000 | \$0 | \$530,000 |
| 1,000 | \$490,000 | \$0 | \$490,000 |
| 960 | \$450,000 | \$0 | **\$450,000** |
| 920 | \$410,000 | \$40,000 | **\$450,000** |
| 880 | \$370,000 | \$80,000 | **\$450,000** |

> **Why is an unchanged index worth only \$490,000?** With the index flat at 1,000, its total return is 1% (dividends only), 2% below the risk-free rate. A $\beta=2$ portfolio underperforms the risk-free rate by 4%: total return $3\%-4\%=-1\%$, less 1% paid out in dividends, gives $-2\%$.

**Footnote 1 (counting dividends toward the floor).** About 1% of $\$500{,}000$, or $\$5{,}000$, is received in dividends. If the insured $\$450{,}000$ is to *include* them, the ex-dividend portfolio only needs to be worth $\$445{,}000$. Each index point is worth $\$1{,}000$, so the strike drops by 5 to **955**.

### 2.5 What the Insurance Costs

A higher beta raises cost through **two** channels: more puts, and a higher strike per put.

*Illustrative*, using $\sigma=20\%$ (Hull gives no volatility here) with $r=12\%$, $q=4\%$, $T=0.25$:

| Portfolio | Puts | Strike | Total premium |
|---|---:|---:|---:|
| $\beta=1$ | 5 | 900 | \$2,332 |
| $\beta=2$ | 10 | 960 | \$15,973 |

The cost rises almost sevenfold, not twofold. The strike effect dominates.

**The floor is gross of premium.** If the premium is borrowed, the true floor is $V_{\min}-(\text{premium})\times e^{rT}$. A manager who needs a *net* floor must solve for strike, quantity and premium together.

---

## 3. Section 17.2 — Currency Options & Range Forwards

### 3.1 Where They Trade

- **OTC (dominant).** Large sizes, with strikes, expiries and features tailored to corporate treasurers.
- **Exchange-traded.** NASDAQ OMX in the U.S. (the options business of the former Philadelphia Stock Exchange, PHLX). It is far smaller than the OTC market.

**Hull's payoff examples:**

| Contract | Strike | $S_T$ | Payoff |
|---|---:|---:|---|
| Call: buy €1,000,000 with USD | 1.1000 | 1.1500 | $1{,}000{,}000\times(1.1500-1.1000)=\$50{,}000$ |
| Put: sell A\$10,000,000 for USD | 0.7000 | 0.6700 | $10{,}000{,}000\times(0.7000-0.6700)=\$300{,}000$ |

### 3.2 Corporate Hedging

| Exposure (U.S. company) | Fear | Option hedge | Guarantee |
|---|---|---|---|
| **Receivable** in GBP | GBP falls | Buy GBP **put** | Sale rate never below $K$ |
| **Payable** in GBP | GBP rises | Buy GBP **call** | Purchase rate never above $K$ |

A forward **locks** the rate and costs nothing up front. An option **insures** the rate, keeps the favourable side, and requires a premium.

### 3.3 Range Forwards (Zero-Cost Collars)

Choose $K_1<F_0<K_2$.

| Position | Construction | Who uses it |
|---|---|---|
| **Short range forward** | Long put at $K_1$ + short call at $K_2$ | Exporter / receiver of foreign currency |
| **Long range forward** | Long call at $K_2$ + short put at $K_1$ | Importer / payer of foreign currency |

**The realised rate is the same for both users.** For the exporter,

$$S_T+(K_1-S_T)^+-(S_T-K_2)^+=\min\{\max(S_T,K_1),K_2\}$$

For the importer the cost per unit is $S_T-(S_T-K_2)^++(K_1-S_T)^+$, which is the *same* expression. Hence Hull's single Figure 17.2:

```
Realised
  rate
   K2 |                 ___________
      |               /
      |             /
   K1 |___________/
      +-----------+-----+---------- Market rate S_T
                  K1    K2
```

**Zero cost** means choosing the strikes so that $p(K_1)=c(K_2)$.

**Hull's example.** The company will receive £1 million in three months; $S_0=F_0=1.3200$ because both rates are 2%; $\sigma=14\%$.

- Put at $K_1=1.3000$: $\mathbf{0.0273}$ per pound.
- Call at $K_2=1.3414$: $\mathbf{0.0273}$ per pound. Solving exactly gives $K_2=1.34137$. ✓

**Comparing hedges for the £1 million receivable** (the put premium of $\$27{,}305$ is carried to maturity at 2%, giving $\$27{,}442$):

| $S_T$ | No hedge | Short forward at 1.32 | Put at 1.30, net of premium | Range forward |
|---:|---:|---:|---:|---:|
| 1.2500 | \$1,250,000 | \$1,320,000 | \$1,272,558 | **\$1,300,000** |
| 1.3200 | \$1,320,000 | \$1,320,000 | \$1,292,558 | **\$1,320,000** |
| 1.4000 | \$1,400,000 | \$1,320,000 | \$1,372,558 | **\$1,341,400** |

**Limit.** As $K_1$ and $K_2$ are moved together they must meet at $F_0$ if the cost is to stay zero. A long call plus short put, both at $K=F_0$, pays $S_T-F_0$: a regular long forward.

> **Zero cost is not zero value given up.** The upside sold is worth exactly as much as the protection bought.

### 3.4 Foreign–Domestic Symmetry

The right to **buy €1 for $K$ dollars** *is* the right to **sell $K$ dollars for €1**. The same contract is therefore a EUR call and a USD put. From the euro investor's side it is $K$ puts on USD 1, each with strike $1/K$ euros.

$$\boxed{\text{Call}(S_0,K)=S_0\,K\cdot\text{Put}\!\left(\frac1{S_0},\frac1K\right)}$$

with the two interest rates also swapped inside the put. The factors are unit conversions:

| Factor | Converts |
|---|---|
| $\text{Put}(1/S_0,1/K)$ | EUR price of a put on **one** dollar |
| $\times K$ | to a put on $K$ dollars (the notional) |
| $\times S_0$ | from EUR to USD |

*Illustrative check:* $S_0=1.10$, $K=1.12$, $r_{\text{USD}}=5\%$, $r_{\text{EUR}}=3\%$, $\sigma=10\%$, $T=0.5$. The EUR call costs $\$0.0265201$. The USD put costs €$0.0215261$ per dollar, and $1.10\times1.12\times0.0215261=0.0265201$. ✓ Section 8.1 proves this in two ways.

---

## 4. Section 17.3 — Options on Stocks Paying Known Dividend Yields

### 4.1 The Substitution Rule

A yield $q$ reduces the growth rate of the *price* by $q$. If the price goes from $S_0$ to $S_T$ with the yield, then without it the price would go

- from $S_0$ to $S_Te^{qT}$, or equivalently
- from $S_0e^{-qT}$ to $S_T$.

So the distribution of $S_T$ is identical in these two cases:

1. the stock starts at $S_0$ and pays a yield $q$;
2. the stock starts at $S_0e^{-qT}$ and pays nothing.

> **Rule.** To value a **European** option on an asset with yield $q$, replace $S_0$ by $S_0e^{-qT}$ and treat the asset as non-dividend-paying.

**Replication view.** Buy $e^{-qT}$ shares and reinvest every dividend. The holding satisfies $dn=qn\,dt$, so $n_T=e^{-qT}e^{qT}=1$. An outlay of $S_0e^{-qT}$ today therefore delivers exactly one share, worth $S_T$, at time $T$. This makes $S_0e^{-qT}$ the **prepaid forward price** of the stock: what you pay today for delivery at $T$ without the dividends.

### 4.2 Lower Bounds

$$\boxed{c\ge\max(S_0e^{-qT}-Ke^{-rT},\,0)}\ (17.1)\qquad\boxed{p\ge\max(Ke^{-rT}-S_0e^{-qT},\,0)}\ (17.2)$$

**Proof of (17.1).**
- *Portfolio A:* one European call plus cash $Ke^{-rT}$. At $T$ the cash is $K$, so A is worth $(S_T-K)^++K=\max(S_T,K)$.
- *Portfolio B:* $e^{-qT}$ shares with dividends reinvested. At $T$ it is worth $S_T$.

A is worth at least as much as B in every state, so it must cost at least as much today: $c+Ke^{-rT}\ge S_0e^{-qT}$. An option cannot have a negative price, so $c\ge0$ as well. ∎

**The arbitrage if it fails.** Suppose $c<S_0e^{-qT}-Ke^{-rT}$. Short $e^{-qT}$ shares (reinvesting the dividends owed into a larger short), buy the call, and invest the remainder, which exceeds $Ke^{-rT}$. At $T$ the short is one share. Pay $\min(S_T,K)$ to close it, using the call if $S_T>K$. The investment has grown to more than $K$, so a profit is certain.

**Proof of (17.2).**
- *Portfolio C:* one European put plus $e^{-qT}$ shares with dividends reinvested. At $T$ it is worth $(K-S_T)^++S_T=\max(S_T,K)$.
- *Portfolio D:* cash $Ke^{-rT}$. At $T$ it is worth $K$.

C dominates D, so $p+S_0e^{-qT}\ge Ke^{-rT}$. ∎

### 4.3 Put–Call Parity

Portfolios A and C are **both** worth $\max(S_T,K)$ at $T$. European options cannot be exercised earlier, so the portfolios must cost the same today:

$$\boxed{c+Ke^{-rT}=p+S_0e^{-qT}}\tag{17.3}$$

For **American** options only bounds are available (proved in Question 17.10):

$$S_0e^{-qT}-K\le C-P\le S_0-Ke^{-rT}$$

### 4.4 Why the Rule Fails for American Options

The rule matches the distribution of the price **at $T$ only**. At an earlier time $t$, the substitute stock that ends at the same $S_T$ is worth

$$\hat S_t=S_te^{-q(T-t)}<S_t$$

An American call exercised at $t$ pays $S_t-K$ on the true stock but only $\hat S_t-K$ on the substitute. The rule therefore understates early-exercise payoffs. It would also declare that the American call is never exercised early, because the substitute pays no dividends.

*Illustrative check:* $S_0=K=100$, $r=2\%$, $q=6\%$, $\sigma=12\%$, $T=1$. The European call is worth $2.929$. The American call is worth $3.361$ (2,000-step tree). Applying the rule to the American call returns $2.929$ and misses 13% of the value.

### 4.5 Pricing Formulas (Merton 1973)

Substitute $S_0e^{-qT}$ into BSM and use $\ln\dfrac{S_0e^{-qT}}{K}=\ln\dfrac{S_0}{K}-qT$:

$$\boxed{c=S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2)}\ (17.4)\qquad\boxed{p=Ke^{-rT}N(-d_2)-S_0e^{-qT}N(-d_1)}\ (17.5)$$

$$d_1=\frac{\ln(S_0/K)+(r-q+\sigma^2/2)T}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

- "Dividend" means the **reduction in the stock price on the ex-dividend date** caused by the dividend.
- If the yield is known but not constant, use its **average annualised value** over the option's life.

### 4.6 The Differential Equation

Let $dS=(\mu-q)S\,dt+\sigma S\,dz$, where $\mu$ is the total expected return. Hold $-1$ derivative and $+\partial f/\partial S$ shares:

$$\Pi=-f+\frac{\partial f}{\partial S}S$$

By Itô's lemma the capital gain is riskless:

$$d\Pi=\left(-\frac{\partial f}{\partial t}-\frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}\right)dt$$

The shares also pay dividends of $qS\dfrac{\partial f}{\partial S}dt$. The holder's total gain must equal $r\Pi\,dt$:

$$-\frac{\partial f}{\partial t}-\frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}+qS\frac{\partial f}{\partial S}=-rf+rS\frac{\partial f}{\partial S}$$

$$\boxed{\frac{\partial f}{\partial t}+(r-q)S\frac{\partial f}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}=rf}\tag{17.6}$$

The expected return $\mu$ has dropped out, so risk-neutral valuation applies. Note where $q$ appears: in the **drift** term, never in the discounting term on the right.

### 4.7 Risk-Neutral Valuation

In a risk-neutral world the *total* return is $r$. Dividends supply $q$ of it, so the price grows at $r-q$:

$$dS=(r-q)S\,dt+\sigma S\,dz\tag{17.7}$$

Hence $\hat E[S_T]=S_0e^{(r-q)T}=F_0$. For lognormal $S_T$,

$$\hat E[(S_T-K)^+]=\hat E[S_T]N(d_1)-KN(d_2)=S_0e^{(r-q)T}N(d_1)-KN(d_2)$$

Discounting at $r$ gives (17.4). Interpretation:
- $N(d_2)$ is the risk-neutral probability of exercise.
- $N(d_1)$ is the probability of exercise when the reinvested stock is the numeraire.

---

## 5. Section 17.4 — Valuation of European Stock Index Options

### 5.1 Inputs

$S_0$ is the index level, $\sigma$ the index volatility, and $q$ the **average annualised dividend yield over the option's life**, counting only dividends whose **ex-dividend dates** fall within that life.

- U.S. ex-dividend dates cluster in the first week of February, May, August and November, so the correct $q$ depends on the option's maturity.
- In Japan all companies tend to use the same ex-dividend dates, which makes the effect stronger.
- If cash dividends are known instead, use plain BSM with $S_0$ reduced by their present value. This is hard for a broad index because it needs a forecast for every constituent.

### 5.2 Hull's Example 17.1

Two-month European call: $S_0=930$, $K=900$, $r=8\%$, $\sigma=20\%$, $T=2/12$. Dividend yields are 0.2% in month 1 and 0.3% in month 2.

**Yield:** $0.2\%+0.3\%=0.5\%$ over two months, so $q=0.5\%\times6=3\%$ per annum.

$$d_1=\frac{\ln(930/900)+(0.08-0.03+0.2^2/2)\times2/12}{0.2\sqrt{2/12}}=0.5444\ (0.54448),\qquad d_2=0.4628$$

$$N(d_1)=0.7069,\qquad N(d_2)=0.6782\text{ in the text }(0.67826\text{ exactly})$$

$$c=930\times0.7069e^{-0.03\times2/12}-900\times0.6783e^{-0.08\times2/12}=\mathbf{51.83}$$

(computed with unrounded $N(d_1)$ and $N(d_2)$).

One contract on 100 times the index costs $\mathbf{\$5{,}183}$. By parity the matching put is $51.83+888.08-925.36=\mathbf{14.55}$, and equation (17.5) agrees.

### 5.3 Greeks With a Yield

| Greek | Call | Put |
|---|---|---|
| $\Delta$ | $e^{-qT}N(d_1)$ | $-e^{-qT}N(-d_1)$ |
| $\Gamma$ | $\dfrac{n(d_1)e^{-qT}}{S_0\sigma\sqrt T}$ | same |
| $\mathcal V$ | $S_0\sqrt T\,n(d_1)e^{-qT}$ | same |
| $\Theta$ | $-\dfrac{S_0n(d_1)\sigma e^{-qT}}{2\sqrt T}+qS_0N(d_1)e^{-qT}-rKe^{-rT}N(d_2)$ | $-\dfrac{S_0n(d_1)\sigma e^{-qT}}{2\sqrt T}-qS_0N(-d_1)e^{-qT}+rKe^{-rT}N(-d_2)$ |
| $\rho=\partial/\partial r$ | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |
| $\partial/\partial q$ | $-TS_0e^{-qT}N(d_1)$ | $TS_0e^{-qT}N(-d_1)$ |

**Values for Example 17.1:**

| Greek | Call | Put | Reading |
|---|---:|---:|---|
| $\Delta$ | 0.7034 | −0.2916 | They differ by $e^{-qT}=0.9950$, not 1 |
| $\Gamma$ | 0.004507 | 0.004507 | Delta change per index point |
| $\mathcal V$ | 129.95 | 129.95 | 1.30 per volatility point |
| $\Theta$ | −106.53 | −63.25 | Per year; the call loses 0.29 per calendar day |
| $\rho$ | 100.39 | −47.62 | 1.00 and −0.48 per 1% in $r$ |
| $\partial/\partial q$ | −109.03 | 45.20 | −1.09 and 0.45 per 1% in $q$ |

**PDE check:** $\Theta+(r-q)S\Delta+\frac12\sigma^2S^2\Gamma=4.1466=0.08\times51.833=rc$. ✓

### 5.4 Forward-Price Form

With $F_0=S_0e^{(r-q)T}$ we have $S_0e^{-qT}=F_0e^{-rT}$, so

$$\boxed{c=e^{-rT}[F_0N(d_1)-KN(d_2)]}\ (17.8)\qquad\boxed{p=e^{-rT}[KN(-d_2)-F_0N(-d_1)]}\ (17.9)$$

$$d_1=\frac{\ln(F_0/K)+\sigma^2T/2}{\sigma\sqrt T},\qquad d_2=\frac{\ln(F_0/K)-\sigma^2T/2}{\sigma\sqrt T}$$

**Why desks prefer it.** The dividend yield has vanished: the market's estimate is already inside $F_0$, which can be read from futures. In Example 17.1, $F_0=930e^{0.05/6}=937.78$ and (17.8) returns the same $51.83$.

### 5.5 Extracting the Forward and the Implied Dividend Yield

From parity, $c+Ke^{-rT}=p+F_0e^{-rT}$, so

$$\boxed{F_0=K+(c-p)e^{rT}}\tag{17.10}$$

| Source | Formula |
|---|---|
| Futures/forward price | $q=r-\dfrac1T\ln\dfrac{F_0}{S_0}$ |
| Matched European call and put | $q=-\dfrac1T\ln\dfrac{c-p+Ke^{-rT}}{S_0}$ |

**Reliability.** Differentiating the second formula, $\partial q/\partial(c-p)=-1/(TS_0e^{-qT})$. For the data of Question 17.16 ($S_0=1{,}500$, $T=0.5$), a one-point quote error moves $q$ by about $0.13\%$ against an estimate of about $2\%$. A single pair is noisy, so combine many strikes to obtain a term structure of $q$.

**Practitioner refinement.** Two strikes also reveal the funding rate the options market is using (the **box spread**), so $r$ need not be assumed:

$$e^{-rT}=\frac{(c_1-p_1)-(c_2-p_2)}{K_2-K_1}$$

**American index options** still need an explicit $q$, because the tree must know the yield at each step.

### 5.6 Business Snapshot 17.1 — Can We Guarantee That Stocks Will Beat Bonds in the Long Run?

A fund manager wants to guarantee that an S&P 500-type fund will match risk-free bonds over 10 years. Historically stocks have outperformed over almost any 10-year period, so the guarantee looks almost free. It is not.

**Set-up.** $S_0=1{,}000$, $q=1\%$, $\sigma=15\%$, $r=5\%$, $T=10$. Dividends provide 1% per annum, so the index itself must grow at 4%:

$$K=1{,}000e^{0.04\times10}=1{,}492$$

The guarantee is a European put with this strike.

$$d_1=0.2369,\qquad d_2=-0.2374,\qquad p=\mathbf{169.7}$$

The guarantee is worth about **17% of the fund**.

**Why the intuition fails.** Two different quantities are being confused:

| Quantity | Behaviour as $T\to\infty$ (equity premium large enough) |
|---|---|
| Real-world **probability** that stocks lose to bonds | Falls to 0 |
| Average **size** of the shortfall, given that one occurs | **Rises** |
| **Market cost** of insuring the shortfall | **Rises towards the full value of the stock**, initially like $\sqrt T$ |

- The spread of possible outcomes grows with $\sigma\sqrt T$, so the bad outcomes become worse.
- Those outcomes occur in the most expensive states of the world, when investors are poorest. The market charges more for a dollar paid there than its real-world probability suggests.
- Pricing does not use the equity premium at all. The writer must hedge, and the hedging cost depends on $\sigma\sqrt T$, not on $\mu$.

**A shortcut.** The strike equals the forward price, so $d_1=-d_2=\frac12\sigma\sqrt T$ and

$$p=S_0e^{-qT}\left[2N\!\left(\tfrac12\sigma\sqrt T\right)-1\right]=904.84\times0.18748=169.6$$

(the text's 169.7 uses the rounded strike 1,492; the unrounded strike is 1,491.82).

> **A subtlety.** The figure 169.7 insures **one index unit**. If the $\$1{,}000$ fund *reinvests* its dividends, it holds $e^{qT}$ units by year 10, so a full total-return guarantee costs $169.64\,e^{0.1}=\mathbf{187.5}$, or **18.7%**. The conclusion is only strengthened. Section 8.5 gives the full analysis.

---

## 6. Section 17.5 — Valuation of European Currency Options

### 6.1 Currency as a Yield-Paying Asset

A holder of foreign currency earns $r_f$ by depositing it. So a currency is an asset with yield $q=r_f$, and Section 17.3 applies directly. This is the **Garman–Kohlhagen (1983)** model.

**Bounds and parity:**

$$c\ge\max(S_0e^{-r_fT}-Ke^{-rT},0),\qquad p\ge\max(Ke^{-rT}-S_0e^{-r_fT},0),\qquad c+Ke^{-rT}=p+S_0e^{-r_fT}$$

**Derivation.** Under the domestic risk-neutral measure the value of the foreign deposit in domestic currency, $S_te^{r_ft}$, must grow at $r$. Hence $dS=(r-r_f)S\,dt+\sigma S\,dz$. Evaluating $e^{-rT}\hat E[(S_T-K)^+]$ as in Section 4.7 gives

$$\boxed{c=S_0e^{-r_fT}N(d_1)-Ke^{-rT}N(d_2)}\tag{17.11}$$

$$\boxed{p=Ke^{-rT}N(-d_2)-S_0e^{-r_fT}N(-d_1)}\tag{17.12}$$

$$d_1=\frac{\ln(S_0/K)+(r-r_f+\sigma^2/2)T}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

Both rates are for maturity $T$.

### 6.2 Greeks

Replace $q$ by $r_f$ in Section 5.3. There are now **two** rhos:

| Greek | Call | Put |
|---|---|---|
| $\Delta$ (spot) | $e^{-r_fT}N(d_1)$ | $-e^{-r_fT}N(-d_1)$ |
| $\Gamma$ | $\dfrac{n(d_1)e^{-r_fT}}{S_0\sigma\sqrt T}$ | same |
| $\mathcal V$ | $S_0\sqrt T\,n(d_1)e^{-r_fT}$ | same |
| $\Theta$ | $-\dfrac{S_0n(d_1)\sigma e^{-r_fT}}{2\sqrt T}+r_fS_0N(d_1)e^{-r_fT}-rKe^{-rT}N(d_2)$ | $-\dfrac{S_0n(d_1)\sigma e^{-r_fT}}{2\sqrt T}-r_fS_0N(-d_1)e^{-r_fT}+rKe^{-rT}N(-d_2)$ |
| $\rho_d$ (domestic) | $KTe^{-rT}N(d_2)$ | $-KTe^{-rT}N(-d_2)$ |
| $\rho_f$ (foreign) | $-TS_0e^{-r_fT}N(d_1)$ | $TS_0e^{-r_fT}N(-d_1)$ |

### 6.3 Hull's Example 17.2 — Implied Volatility

Four-month European call on sterling: $S_0=K=1.6000$, $r=8\%$, $r_f=11\%$, $T=0.3333$, market price $c=0.043$.

| $\sigma$ | Model price |
|---:|---:|
| 20% | 0.0639 |
| 10% | 0.0285 |
| 14.1% | 0.0430 |

The implied volatility is **14.1%** (14.11% to two decimals). At $\sigma=14.1\%$: $d_1=-0.0821$, $d_2=-0.1635$, $N(d_1)=0.4673$, $N(d_2)=0.4350$.

**Extensions.** The forward rate is $1.6e^{-0.01}=1.5841$. By parity the put is worth $0.043+1.6e^{-0.08/3}-1.6e^{-0.11/3}=\mathbf{0.0585}$. The put is dearer than the call because the spot rate lies *above* the forward. Greeks at 14.1%:

| | $\Delta$ | $\Gamma$ | $\mathcal V$ | $\Theta$ | $\rho_d$ | $\rho_f$ |
|---|---:|---:|---:|---:|---:|---:|
| Call | 0.4504 | 2.943 | 0.3541 | −0.0498 | 0.2259 | −0.2402 |
| Put | −0.5136 | 2.943 | 0.3541 | −0.0949 | −0.2934 | 0.2739 |

### 6.4 Using Forward Exchange Rates

Covered interest parity gives

$$F_0=S_0e^{(r-r_f)T}$$

If $F_0$ were higher, one could borrow $S_0e^{-r_fT}$ dollars, buy $e^{-r_fT}$ pounds, deposit them to obtain £1 at $T$, and sell that £1 forward for a certain profit of $F_0-S_0e^{(r-r_f)T}$. If it were lower, the reverse trade would work. Substituting:

$$c=e^{-rT}[F_0N(d_1)-KN(d_2)]\ (17.13)\qquad p=e^{-rT}[KN(-d_2)-F_0N(-d_1)]\ (17.14)$$

$$d_1=\frac{\ln(F_0/K)+\sigma^2T/2}{\sigma\sqrt T},\qquad d_2=d_1-\sigma\sqrt T$$

These are identical to (17.8)–(17.9). A European option on the spot price of *any* asset can be valued from the forward or futures price **with the same maturity as the option** (Chapter 18). Only one market rate, $r$, is then needed explicitly.

---

## 7. Section 17.6 — American Options

### 7.1 The Binomial Tree With a Yield

$$u=e^{\sigma\sqrt{\Delta t}},\qquad d=\frac1u,\qquad p=\frac{a-d}{u-d}$$

| Underlying | Growth factor $a$ |
|---|---|
| Non-dividend stock | $e^{r\Delta t}$ |
| Index | $e^{(r-q)\Delta t}$ (17.15) |
| Currency | $e^{(r-r_f)\Delta t}$ (17.16) |

**Derivation of $p$.** Over one step the holder of $\Delta$ shares receives the price change and the yield, so the total return is $r$ only if the *price* is expected to grow at $r-q$: $puS+(1-p)dS=Se^{(r-q)\Delta t}$. Solve for $p$.

**Backward induction:**

$$f=\max\Big(\text{intrinsic value},\;e^{-r\Delta t}[pf_u+(1-p)f_d]\Big)$$

> **Classic error.** The yield changes $p$. It does **not** change the discount factor, which stays $e^{-r\Delta t}$.

### 7.2 Worked Trees (Hull's Examples 13.1 and 13.2, cited in this section)

**Index call.** $S_0=810$, $K=800$, $r=5\%$, $q=2\%$, $\sigma=20\%$, $T=0.5$, two steps. Here $u=1.1052$, $d=0.9048$, $a=1.0075$, $p=0.5126$, discount $0.9876$.

| Step | Index | Continuation | Intrinsic | Value |
|---:|---:|---:|---:|---:|
| 2 | 989.34 | – | 189.34 | 189.34 |
| 2 | 810.00 | – | 10.00 | 10.00 |
| 2 | 663.17 | – | 0 | 0 |
| 1 | 895.19 | 100.66 | 95.19 | 100.66 |
| 1 | 732.92 | 5.06 | 0 | 5.06 |
| 0 | 810.00 | 53.39 | 10.00 | **53.39** |

Early exercise is never optimal here, so European and American tree values coincide. (The BSM value is 56.28; two steps are only a rough approximation.)

**Currency call.** $S_0=0.6100$, $K=0.6000$, $r=5\%$, $r_f=7\%$, $\sigma=12\%$, $T=0.25$, three steps. Here $u=1.0352$, $d=0.9660$, $a=0.9983$, $p=0.4673$, discount $0.9958$.

| Step | Rate | Continuation | Intrinsic | Value |
|---:|---:|---:|---:|---:|
| 3 | 0.6768, 0.6315, 0.5892, 0.5498 | – | – | 0.0768, 0.0315, 0, 0 |
| 2 | 0.6538 | 0.0525 | **0.0538** | **0.0538 (exercise)** |
| 2 | 0.6100 | 0.0147 | 0.0100 | 0.0147 |
| 2 | 0.5692 | 0 | 0 | 0 |
| 1 | 0.6315 | 0.0328 | 0.0315 | 0.0328 |
| 1 | 0.5892 | 0.0068 | 0 | 0.0068 |
| 0 | 0.6100 | 0.0189 | 0.0100 | **0.019** |

The foreign rate exceeds the domestic rate, so the call **is** exercised early at the top node of step 2.

### 7.3 Why American Calls Can Be Exercised Early When $q>0$

Compare exercising a deep in-the-money call now with waiting a short time $dt$ (the insurance value of the option is negligible):

| | Gain from exercising now | Cost of exercising now |
|---|---|---|
| **Call** | Yield on the asset: $qS\,dt$ | Interest on the strike: $rK\,dt$ |
| **Put** | Interest on the strike: $rK\,dt$ | Yield forgone on the asset: $qS\,dt$ |

- With $q=0$ the call holder gains nothing by exercising. Hence an American call on a non-dividend stock is never exercised early (for $r\ge0$).
- With $q>0$ and $S$ large enough, $qS>rK$. Exercise becomes optimal once this advantage exceeds the option's remaining insurance value.
- Symmetrically, with $r=0$ and $q\ge0$ an American put is never exercised early.

**From the lower bound.** Deep in the money, the European value approaches $S_0e^{-qT}-Ke^{-rT}$. This is less than intrinsic value $S_0-K$ exactly when $S_0(1-e^{-qT})>K(1-e^{-rT})$. An American call must be worth at least $S_0-K$, so in that region it is worth strictly more than the European call.

### 7.4 Which Options Are Exercised Early?

| Option | Early exercise is most likely when | Reason |
|---|---|---|
| Call on a currency | $r_f$ high relative to $r$ | The currency is expected to depreciate (risk-neutral drift $r-r_f<0$) |
| Put on a currency | $r_f$ low relative to $r$ | The currency is expected to appreciate |
| Call on an index | $q$ high relative to $r$ | Low index growth, high dividends |
| Put on an index | $q$ low relative to $r$ | High index growth makes waiting costly |

*Illustrative values* ($S_0=K=100$, $\sigma=12\%$, $T=1$; American values from a 2,000-step tree):

| $r$ | $q$ or $r_f$ | European call | American call | European put | American put |
|---:|---:|---:|---:|---:|---:|
| 2% | 6% | 2.929 | **3.361** | 6.772 | 6.772 |
| 4% | 4% | 4.597 | 4.636 | 4.597 | 4.636 |
| 6% | 2% | 6.772 | 6.772 | 2.929 | **3.361** |
| 4% | 0% | 6.909 | 6.909 | 2.988 | **3.396** |
| 0% | 4% | 2.988 | **3.396** | 6.909 | 6.909 |

The table is symmetric: swapping $r$ and $q$ swaps call and put (Section 8.4). In the first and third rows the equalities are only to the accuracy shown. An early-exercise premium exists in principle whenever $q>0$ for calls and $r>0$ for puts, but it is negligible there.

---

## 8. Advanced Quantitative Extensions & Practitioner Topics

### 8.1 Foreign–Domestic Symmetry: Two Proofs

**Theorem.** In the Garman–Kohlhagen model,

$$\boxed{c_{\text{dom}}(S_0,K,r_d,r_f,\sigma,T)=S_0K\;p_{\text{for}}\!\left(\frac1{S_0},\frac1K,r_f,r_d,\sigma,T\right)}$$

In $p_{\text{for}}$ the third argument is the discount rate of the *foreign* investor ($r_f$) and the fourth is the yield on the asset being priced, the domestic currency ($r_d$).

#### (a) Direct algebra

Write $d_1',d_2'$ for the inputs under $S_0\mapsto1/S_0$, $K\mapsto1/K$, $r_d\leftrightarrow r_f$:

$$d_1'=\frac{\ln\frac{1/S_0}{1/K}+(r_f-r_d+\frac12\sigma^2)T}{\sigma\sqrt T}=-\frac{\ln(S_0/K)+(r_d-r_f-\frac12\sigma^2)T}{\sigma\sqrt T}=-d_2$$

$$d_2'=d_1'-\sigma\sqrt T=-d_2-\sigma\sqrt T=-d_1$$

So the transformation **swaps and negates** $d_1$ and $d_2$. The put formula becomes

$$p_{\text{for}}=\frac1Ke^{-r_fT}N(-d_2')-\frac1{S_0}e^{-r_dT}N(-d_1')=\frac1Ke^{-r_fT}N(d_1)-\frac1{S_0}e^{-r_dT}N(d_2)$$

Multiply by $S_0K$:

$$S_0K\,p_{\text{for}}=S_0e^{-r_fT}N(d_1)-Ke^{-r_dT}N(d_2)=c_{\text{dom}}\qquad\blacksquare$$

#### (b) Change of numeraire

Under $\mathbb Q^{\text{dom}}$ (numeraire: the domestic money market account $e^{r_dt}$),

$$dS_t=(r_d-r_f)S_t\,dt+\sigma S_t\,dW_t$$

The foreign money market account, valued in domestic currency, is the traded asset $S_te^{r_ft}$. Taking it as numeraire defines $\mathbb Q^{\text{for}}$:

$$\boxed{\left.\frac{d\mathbb Q^{\text{for}}}{d\mathbb Q^{\text{dom}}}\right|_T=\frac{S_Te^{r_fT}}{S_0e^{r_dT}}=\exp\!\left(\sigma W_T-\tfrac12\sigma^2T\right)}$$

This is a positive martingale with mean 1, so it is a valid density. By Girsanov, $W_t^{\text{for}}=W_t-\sigma t$ is a Brownian motion under $\mathbb Q^{\text{for}}$.

*Dynamics of the inverse rate.* Let $X=1/S$. Itô's lemma gives $dX=X[(r_f-r_d+\sigma^2)dt-\sigma\,dW]$. Substituting $dW=dW^{\text{for}}+\sigma\,dt$,

$$dX_t=(r_f-r_d)X_t\,dt-\sigma X_t\,dW_t^{\text{for}}$$

This is exactly the risk-neutral process a foreign investor would write for the domestic currency, with the same volatility $\sigma$.

*Pricing.* Use $(S_T-K)^+=S_TK\left(\frac1K-X_T\right)^+$:

$$\begin{aligned}
c_{\text{dom}}&=e^{-r_dT}\,\mathbb E^{\text{dom}}\!\left[S_TK\left(\tfrac1K-X_T\right)^+\right]\\
&=e^{-r_dT}K\,S_0e^{(r_d-r_f)T}\;\mathbb E^{\text{for}}\!\left[\left(\tfrac1K-X_T\right)^+\right]\\
&=S_0K\;e^{-r_fT}\,\mathbb E^{\text{for}}\!\left[\left(\tfrac1K-X_T\right)^+\right]=S_0K\,p_{\text{for}}\qquad\blacksquare
\end{aligned}$$

**What each proof buys.** Proof (a) works only for the lognormal formula. In proof (b), the pricing step uses only the density $S_Te^{r_fT}/(S_0e^{r_dT})$, so the *price identity* holds in **any** arbitrage-free model for which that density is a true martingale (local or stochastic volatility, for example). It simply states that both currencies' investors agree on the value of one contract.

**Siegel's paradox resolved.** Under $\mathbb Q^{\text{dom}}$ the drift of $1/S$ is $r_f-r_d+\sigma^2$, not $r_f-r_d$. The extra $\sigma^2$ is a Jensen/convexity effect of using the "wrong" measure. It disappears under $\mathbb Q^{\text{for}}$.

**Numbers** ($S_0=1.10$, $K=1.12$, $r_d=5\%$, $r_f=3\%$, $\sigma=10\%$, $T=0.5$):

| | Domestic call | Foreign put |
|---|---:|---:|
| $d_1$ | −0.078043 | 0.148754 |
| $d_2$ | −0.148754 | 0.078043 |
| Price per unit | \$0.0265201 | €0.0215261 |
| On €1,000,000 / \$1,120,000 | \$26,520 | €24,109 |

and €$24{,}109.20\times1.10=\$26{,}520$. ✓

---

### 8.2 Portfolio Insurance Under Imperfect Beta and Basis Risk

Add a residual to equation (A):

$$\frac{V_T}{V_P}=1+r_f-q_P+\beta E_M+\epsilon,\qquad E_M=\frac{S_T}{S_0}-1+q_I-r_f,\qquad\mathbb E[\epsilon]=0,\ \epsilon\perp S_T$$

$E_M$ is the index's excess return.

#### Failure 1: idiosyncratic risk is not insured

With $N$ and $K$ chosen as in Section 2.3, the hedged value is

$$H_T=\underbrace{\max\{V(S_T),V_{\min}\}}_{g(S_T)}+V_P\,\epsilon$$

where $V(S_T)$ is the residual-free value from (A). Independence gives

$$\boxed{\operatorname{Var}(H_T)=\operatorname{Var}[g(S_T)]+V_P^2\sigma_\epsilon^2T}$$

The puts truncate only the first term. The residual variance passes through **one for one**, whatever number of index puts is bought.

**The striking consequence.** If the puts finish in the money, then $H_T=V_{\min}+V_P\epsilon$. For a symmetric residual,

$$\mathbb P(H_T<V_{\min}\mid S_T<K)=\tfrac12\qquad\text{for \emph{any} }\sigma_\epsilon>0$$

The "floor" becomes the *centre* of a distribution. For normal residuals the expected shortfall below it, given $S_T<K$, is $V_P\sigma_\epsilon\sqrt{T}/\sqrt{2\pi}$.

*Illustrative simulation* of Hull's $\beta=2$ example (4 million paths; index volatility 20%, index price drift 10% p.a., $\sigma_\epsilon$ annualised):

| $\sigma_\epsilon$ | $\operatorname{sd}(V_P\epsilon)$ | P(breach) | P(breach given $S_T<960$) | Mean shortfall given breach | 1st percentile of $H_T$ |
|---:|---:|---:|---:|---:|---:|
| 0% | \$0 | 0% | 0% | – | \$450,000 |
| 4% | \$10,000 | 15.0% | 50% | \$7,800 | \$431,900 |
| 8% | \$20,000 | 16.5% | 50% | \$15,300 | \$413,400 |
| 16% | \$40,000 | 19.5% | 50% | \$29,700 | \$375,200 |

**Remedies:** options on a closer index or basket, single-stock puts on concentrated positions, a higher strike as a buffer, or reducing the active risk itself.

#### Failure 2: beta is wrong

Suppose the hedge uses $\hat\beta$ but the true beta is $\beta$ (and $\epsilon=0$). For $S_T\le K$, where $K$ is built from $\hat\beta$,

$$\boxed{H_T-V_{\min}=(\beta-\hat\beta)\,V_P\,E_M}$$

*Proof.* The hedged slope is $(\beta-\hat\beta)V_P/S_0$. At $S_T=K$ the $\hat\beta$-model value is $V_{\min}$, so the true value differs from it by $(\beta-\hat\beta)V_PE_M(K)$. Adding the slope term from $K$ to $S_T$ gives the result. ∎

If $\beta>\hat\beta$ and $E_M<0$, the shortfall **grows linearly with the size of the crash**. It is an unhedged short-crash position. Example: $\hat\beta=2.0$, true $\beta=2.3$, index at 880. Then $E_M=-0.12+0.01-0.03=-0.14$ and the shortfall is $0.3\times500{,}000\times0.14=\mathbf{\$21{,}000}$. Betas and correlations tend to rise in crashes, so this error usually goes the wrong way.

#### Failure 3: leverage mismatch when $\beta\ne1$

Equation (A) treats CAPM as holding for **one simple return over the whole period**, giving a value that is linear in $S_T$. A portfolio whose beta is held *constant through time* by rebalancing instead has

$$\frac{V_T}{V_P}=\left(\frac{S_T}{S_0}\right)^{\beta}\exp\left\{\left[(1-\beta)\left(r_f+\tfrac12\beta\sigma^2\right)+\beta q_I-q_P\right]T\right\}$$

with annualised continuously compounded rates. (Derivation: the portfolio earns $dV/V=r_fdt+\beta(dS/S+q_Idt-r_fdt)-q_Pdt$; apply Itô to $\ln V$ and $\ln S$ and eliminate the Brownian term.)

The portfolio is now a **power** of the index, but the puts are still linear. In a decline:

- $\beta>1$: the function is convex. De-leveraging on the way down makes losses *smaller* than linear, so the static hedge is **over-hedged** in a crash.
- $\beta<1$: the function is concave. Losses are *larger* than linear, so the static hedge is **under-hedged** and the floor fails.

Hull's parameters with $\sigma=20\%$ (illustrative), hedged with the linear recipe:

| Index | $\beta=2$: linear $V$ | $\beta=2$: rebalanced $V$ | $\beta=2$: rebalanced + puts | $\beta=0.5$: rebalanced $V$ | $\beta=0.5$: rebalanced + puts |
|---:|---:|---:|---:|---:|---:|
| 960 | \$450,000 | \$447,181 | \$447,181 | \$495,440 | \$495,440 |
| 880 | \$370,000 | \$375,757 | \$455,757 | \$474,348 | \$474,348 |
| 800 | \$290,000 | \$310,543 | \$470,543 | \$452,273 | \$452,273 |
| 700 | \$190,000 | \$237,759 | \$497,759 | \$423,063 | **\$443,063** |
| 600 | \$90,000 | \$174,680 | \$534,680 | \$391,680 | **\$436,680** |

(The $\beta=0.5$ hedge is 2.5 contracts at strike 780, from equation (B).) Even for $\beta=2$ the floor is missed slightly near the strike. The term $\frac12\beta(1-\beta)\sigma^2T$ is the familiar **volatility drag** of leveraged funds.

**Summary:** for $\beta=1$ with matching yields the static hedge is exact in both models. For $\beta\neq1$, it is exact only under buy-and-hold linearity.

---

### 8.3 FX Market Conventions

#### 8.3.1 Quoting the premium

One contract, four quotations. With $c$ in domestic currency per unit of foreign:

| Convention | Formula | Illustrative value |
|---|---|---:|
| Domestic pips per unit of foreign | $c$ | 0.026520 = 265.2 USD pips |
| % of foreign notional | $c/S_0$ | 2.411% of EUR notional |
| % of domestic notional | $c/K$ | 2.368% of USD notional |
| Foreign pips per unit of domestic | $c/(S_0K)$ | 0.021526 = 215.3 EUR pips |

(Same inputs as Section 8.1.) The last line is $p_{\text{for}}$: the symmetry theorem is a quoting convention in disguise.

#### 8.3.2 Four deltas

Let $\phi=+1$ for a call and $-1$ for a put.

| Delta | Formula | Hedge instrument | Call value |
|---|---|---|---:|
| **Spot** (pips) | $\Delta_{\text{spot}}=\phi e^{-r_fT}N(\phi d_1)$ | Spot | 0.4619 |
| **Forward** (pips) | $\Delta_{\text{fwd}}=\phi N(\phi d_1)$ | Forward with same maturity | 0.4689 |
| **Premium-included spot** | $\Delta_{\text{PA}}=\phi\dfrac K{S_0}e^{-r_dT}N(\phi d_2)$ | Spot | 0.4378 |
| **Premium-included forward** | $\Delta_{\text{PA,fwd}}=\phi\dfrac K{F_0}N(\phi d_2)$ | Forward | 0.4444 |

**Deriving the premium-included delta.** A dealer who sells a call and receives the premium **in foreign currency** already holds $c/S_0$ units of foreign currency. Only the balance needs to be bought:

$$\Delta_{\text{PA}}=\Delta_{\text{spot}}-\frac c{S_0}=e^{-r_fT}N(d_1)-\left[e^{-r_fT}N(d_1)-\frac K{S_0}e^{-r_dT}N(d_2)\right]=\boxed{\frac K{S_0}e^{-r_dT}N(d_2)}$$

Check: $0.461916-0.026520/1.10=0.437807$. ✓ For the put, $-0.5232-0.0352/1.10=-0.5552$. Equivalently, $\Delta_{\text{PA}}=S_0\,\partial(c/S_0)/\partial S_0$: it is the delta seen by someone whose books are in foreign currency.

**Which applies?** It depends on the premium currency of the pair:
- EUR/USD premiums are normally paid in USD (the domestic, or quote, currency), so the premium-**excluded** delta is standard. If the premium is agreed in EUR, use the premium-included delta.
- USD/JPY premiums are normally paid in USD, the foreign (base) currency of that pair, so the premium-**included** delta is standard.
- Spot delta is typical for short-dated G10 pairs; forward delta is common for long maturities and emerging markets. Always confirm the convention before converting a delta to a strike.

**Trap.** For calls, $\Delta_{\text{PA}}$ is **not monotonic** in $K$: the factor $K$ rises while $N(d_2)$ falls. A given premium-included call delta can correspond to two strikes. Desks take the higher one, to the right of the maximum.

#### 8.3.3 Delta-neutral straddle (DNS) strikes

"ATM" in FX usually means the strike at which a **straddle has zero delta**.

*Premium-excluded.* $N(d_1)-N(-d_1)=0\Rightarrow d_1=0$:

$$\ln\frac{F_0}K+\tfrac12\sigma^2T=0\quad\Longrightarrow\quad\boxed{K_{\text{ATM-DNS}}=F_0e^{+\frac12\sigma^2T}}$$

*Premium-included.* $\frac K{S_0}e^{-r_dT}[N(d_2)-N(-d_2)]=0\Rightarrow d_2=0$:

$$\ln\frac{F_0}K-\tfrac12\sigma^2T=0\quad\Longrightarrow\quad\boxed{K_{\text{ATM-DNS}}=F_0e^{-\frac12\sigma^2T}}$$

The spot/forward distinction does not matter, because the factor $e^{-r_fT}$ cancels. With $F_0=1.11106$, $\sigma=10\%$, $T=0.5$:

| Convention | Strike | Straddle delta in that convention |
|---|---:|---:|
| Premium-excluded | 1.11384 | 0 |
| ATM-forward | 1.11106 | not zero in either |
| Premium-included | 1.10828 | 0 |

At $K=F_0e^{\frac12\sigma^2T}$ (premium-excluded) vega is also maximal in $K$, since $\mathcal V\propto n(d_1)$. A DNS is therefore a clean long-vega position.

#### 8.3.4 The smile: risk reversals and butterflies

FX smiles are quoted by **delta**, using three numbers per expiry:

$$\text{RR}_{25}=\sigma_{25C}-\sigma_{25P},\qquad\text{BF}_{25}=\tfrac12(\sigma_{25C}+\sigma_{25P})-\sigma_{\text{ATM}}$$

$$\Longrightarrow\quad\sigma_{25C}=\sigma_{\text{ATM}}+\text{BF}_{25}+\tfrac12\text{RR}_{25},\qquad\sigma_{25P}=\sigma_{\text{ATM}}+\text{BF}_{25}-\tfrac12\text{RR}_{25}$$

- RR measures **skew**: which direction the market pays to insure.
- BF measures **curvature**: the price of fat tails.

**Delta to strike** (premium-excluded spot delta; closed form):

$$K_{25C}=F_0\exp\!\left[-N^{-1}(0.25e^{r_fT})\sigma_{25C}\sqrt T+\tfrac12\sigma_{25C}^2T\right],\quad K_{25P}=F_0\exp\!\left[N^{-1}(0.25e^{r_fT})\sigma_{25P}\sqrt T+\tfrac12\sigma_{25P}^2T\right]$$

*Caveat:* the butterfly brokers quote is usually the **market strangle**, a single volatility applied to both wings, not the smile butterfly above. The two differ noticeably when RR is large.

#### 8.3.5 Vanna–Volga pricing

**Idea.** Black–Scholes at $\sigma_{\text{ATM}}$ ignores the cost of hedging volatility risk. Build a portfolio of the three liquid options ($K_1=K_{25P}$, $K_2=K_{\text{ATM}}$, $K_3=K_{25C}$) that matches the target's **vega, vanna** ($\partial^2V/\partial S\partial\sigma$) and **volga** ($\partial^2V/\partial\sigma^2$), then charge the smile cost of that portfolio:

$$V^{\text{VV}}=V^{\text{BS}}(\sigma_{\text{ATM}})+\sum_{i=1}^3x_i\left[C^{\text{MKT}}(K_i)-C^{\text{BS}}(K_i)\right]$$

For a vanilla with strike $K$ the matching system has the closed-form solution

$$x_1=\frac{\mathcal V(K)}{\mathcal V(K_1)}\frac{\ln\frac{K_2}K\ln\frac{K_3}K}{\ln\frac{K_2}{K_1}\ln\frac{K_3}{K_1}},\quad x_2=\frac{\mathcal V(K)}{\mathcal V(K_2)}\frac{\ln\frac K{K_1}\ln\frac{K_3}K}{\ln\frac{K_2}{K_1}\ln\frac{K_3}{K_2}},\quad x_3=\frac{\mathcal V(K)}{\mathcal V(K_3)}\frac{\ln\frac K{K_1}\ln\frac K{K_2}}{\ln\frac{K_3}{K_1}\ln\frac{K_3}{K_2}}$$

The ATM term contributes nothing to the correction, because $C^{\text{MKT}}(K_2)=C^{\text{BS}}(K_2)$.

*Illustrative example:* $S_0=1.10$, $r_d=5\%$, $r_f=3\%$, $T=0.5$, $\sigma_{\text{ATM}}=10\%$, RR $=-1.0\%$, BF $=0.3\%$. Then $\sigma_{25C}=9.8\%$, $\sigma_{25P}=10.8\%$ and $K_1=1.0593$, $K_2=1.1138$, $K_3=1.1661$. Per-unit smile costs are $0.001933$ at $K_1$ and $-0.000493$ at $K_3$.

| Call strike | $x_1$ | $x_2$ | $x_3$ | BS at 10% | Vanna–Volga | Implied vol |
|---:|---:|---:|---:|---:|---:|---:|
| 1.05 | 1.1661 | −0.2842 | 0.1032 | 0.06851 | 0.07071 | 10.99% |
| 1.15 | −0.1068 | 0.4473 | 0.6645 | 0.01572 | 0.01519 | 9.81% |
| 1.1661 | 0 | 0 | 1 | 0.01153 | 0.01104 | 9.80% ✓ |

The method reproduces the three quoted options exactly and interpolates between them. The weights agree with a direct numerical solution of the $3\times3$ vega/vanna/volga system.

**For exotics** the same three-option hedge is computed from the exotic's own vega, vanna and volga. For barrier products the correction is commonly scaled by a survival probability or expected first-exit time, because the hedge is only needed while the option is alive. This scaling is a market heuristic. Vanna–Volga is not an arbitrage-free model, and it can misbehave far in the wings or at long maturities.

---

### 8.4 American FX Options: Put–Call Symmetry and the Exercise Boundary

#### 8.4.1 The symmetry

$$\boxed{C(S_0,K,r_d,r_f,\sigma,T)=P(K,S_0,r_f,r_d,\sigma,T)=S_0K\,P\!\left(\tfrac1{S_0},\tfrac1K,r_f,r_d,\sigma,T\right)}$$

**Proof.** For every stopping time $\tau\le T$, optional sampling lets us use the density evaluated at $\tau$, $Z_\tau=S_\tau e^{r_f\tau}/(S_0e^{r_d\tau})$:

$$\mathbb E^{\text{dom}}\!\left[e^{-r_d\tau}(S_\tau-K)^+\right]=S_0K\,\mathbb E^{\text{for}}\!\left[e^{-r_f\tau}\left(\tfrac1K-X_\tau\right)^+\right]$$

exactly as in Section 8.1(b). The set of stopping times is the same on both sides (the measures are equivalent and the information is the same). Take the supremum over $\tau$: the left side is the American call and the right side is $S_0K$ times the American put on $X=1/S$. This is the second equality.

For the first, American put values are homogeneous of degree one: $P(\lambda S,\lambda K)=\lambda P(S,K)$. Set $\lambda=S_0K$: $S_0K\,P(1/S_0,1/K)=P(K,S_0)$. ∎

**It is exact on a CRR tree too.** If $p$ is the domestic up-probability, the reweighted probability of a *down* move in $S$ (an *up* move in $1/S$) is

$$1-\frac{pu}a=\frac{a-pu}a=\frac{1/a-d}{u-d}\qquad(\text{using }ud=1)$$

which is the foreign investor's tree probability, with $a^{-1}=e^{(r_f-r_d)\Delta t}$. With $S_0=1.10$, $K=1.12$, $r_d=3\%$, $r_f=6\%$, $\sigma=10\%$, $T=1$, a 1,000-step tree gives $0.0241713$ for all three expressions (the European value is $0.0216309$).

#### 8.4.2 Boundary symmetry

Apply the theorem to the exercise regions. The call is exercised when $S\ge S_c^*$, and its mirror put when $1/S$ falls to the put boundary for strike $1/K$. By homogeneity that boundary is $S_p^*(K)/K^2$. Hence

$$\boxed{S_c^*(t;K,r_d,r_f)\times S_p^*(t;K,r_f,r_d)=K^2}$$

One boundary calculation serves both options. Note that the rates are **swapped** in the put.

#### 8.4.3 The boundary near expiry

**Claim.** For $r_d\ge0$ and $r_f>0$, $\;S_c^*(t)\to\max\!\left(K,\dfrac{r_d}{r_f}K\right)$ as $t\to T^-$.

**Key computation.** While $S>K$, the drift of the discounted exercise value under $\mathbb Q^{\text{dom}}$ is

$$e^{-r_du}\left[(r_d-r_f)S-r_d(S-K)\right]du=e^{-r_du}\,(r_dK-r_fS)\,du$$

Waiting earns interest on the strike and forgoes the foreign yield. The sign changes at $S=r_dK/r_f$.

**Lower bound (true at every $t<T$).** Exercise is never optimal for $S\le K$, since it pays nothing while the option has positive value. If $K<S<r_dK/r_f$, wait until $S$ leaves this interval or $T$ arrives. The drift is strictly positive throughout, so waiting beats exercising now. Hence $S_c^*(t)\ge\max(K,r_dK/r_f)$.

**Upper bound.** Fix $S_0>\max(K,r_dK/r_f)$ and choose $b$ strictly between them. Let $\tau_b$ be the first time $S$ hits $b$, let $\theta$ be any stopping time not exceeding the remaining life $\delta$, and let $\kappa=r_fb-r_dK>0$.

1. Before $\tau_b$ the drift is at most $-\kappa e^{-r_d\delta}$, so waiting costs at least $\kappa e^{-r_d\delta}\,\mathbb E[\theta\wedge\tau_b]$.
2. After $\tau_b$, the extra value from continuing is at most $M(\delta)$, where $M(\delta)=O(\sqrt\delta)\to0$. It is collected only if $\tau_b<\theta$.
3. Apply Itô to $\varphi(S)=[(S_0-S)^+]^2$. Its drift is bounded, so $(S_0-b)^2\,\mathbb P(\tau_b<\theta)\le A\,\mathbb E[\theta\wedge\tau_b]$ for a constant $A$.

The net gain from waiting is at most $\left[-\kappa e^{-r_d\delta}+\dfrac{A\,M(\delta)}{(S_0-b)^2}\right]\mathbb E[\theta\wedge\tau_b]$. This is negative for small $\delta$, whatever $\theta>0$ is chosen. So immediate exercise is optimal at $S_0$ close to expiry, and the boundary cannot remain above $\max(K,r_dK/r_f)$. ∎

**The put.** By boundary symmetry, $S_p^*(t;K,r_d,r_f)=K^2/S_c^*(t;K,r_f,r_d)$, so for $r_d>0$

$$S_p^*(t)\to\frac{K^2}{\max(K,\,r_fK/r_d)}=\min\!\left(K,\frac{r_d}{r_f}K\right)$$

(read as $K$ when $r_f=0$).

| Case | Call boundary at $T^-$ | Put boundary at $T^-$ | Interpretation |
|---|---|---|---|
| $r_d>r_f>0$ | $\frac{r_d}{r_f}K>K$ | $K$ | Low-yield currency: even just before expiry, slightly ITM calls should be held |
| $r_d=r_f$ | $K$ | $K$ | Symmetric |
| $0<r_d<r_f$ | $K$ | $\frac{r_d}{r_f}K<K$ | High-yield currency: calls are exercised readily, puts must be deeper ITM |
| $r_f\to0$ | $\infty$ | $K$ | Never exercise the call (the non-dividend stock result) |
| $r_d\to0$ | $K$ | $0$ | Never exercise the put |

When $r_d>r_f$ the call boundary is **discontinuous at $T$**: at expiry itself any $S_T>K$ is exercised.

*Numerical confirmation* ($K=100$, $\sigma=10\%$, 2,000-step trees; $\delta$ is time to expiry in years):

| $\delta$ | Call, $r_d=6\%,r_f=3\%$ | Put, $r_d=6\%,r_f=3\%$ | Call, $r_d=3\%,r_f=6\%$ | Put, $r_d=3\%,r_f=6\%$ |
|---:|---:|---:|---:|---:|
| 1 | 211.1 | 90.9 | 110.0 | 47.4 |
| 0.25 | 205.9 | 93.7 | 106.8 | 48.6 |
| 0.01 | 201.2 | 98.0 | 102.1 | 49.7 |
| 0.001 | 200.3 | 99.2 | 100.8 | 49.9 |
| **Limit** | **200** | **100** | **100** | **50** |

Boundary symmetry can be read from the first row: $211.1\times47.4\approx100^2$.

---

### 8.5 Business Snapshot 17.1 in Depth: Bodie's (1995) Critique of Time Diversification

**The folk claim.** "Stocks are less risky in the long run, because the chance that they underperform bonds goes to zero."

Let $S$ be a **total-return** index (dividends reinvested, so $q=0$). Guarantee $S_T\ge S_0e^{rT}$, that is, hold a put with strike $K=S_0e^{rT}$.

#### 8.5.1 The cost of the guarantee

$\ln(S_0/K)=-rT$, so

$$d_1=\frac{-rT+(r+\frac12\sigma^2)T}{\sigma\sqrt T}=\tfrac12\sigma\sqrt T,\qquad d_2=-\tfrac12\sigma\sqrt T$$

$$p=S_0e^{rT}e^{-rT}N(\tfrac12\sigma\sqrt T)-S_0N(-\tfrac12\sigma\sqrt T)$$

$$\boxed{p=S_0\left[2N\!\left(\tfrac12\sigma\sqrt T\right)-1\right]}$$

- **No $r$ and no $\mu$ appear.** Only total volatility $\sigma\sqrt T$ matters.
- **Increasing in $T$**: $\dfrac{\partial p}{\partial T}=\dfrac{S_0\sigma}{2\sqrt T}\,n\!\left(\tfrac12\sigma\sqrt T\right)>0$.
- **Small $\sigma\sqrt T$:** $p\approx\dfrac{S_0\sigma\sqrt T}{\sqrt{2\pi}}\approx0.4\,S_0\sigma\sqrt T$. This is the $\sqrt T$ growth.
- **Limit:** $p\to S_0$ as $T\to\infty$. The remaining gap is $2S_0N(-\frac12\sigma\sqrt T)$.
- **Put = call.** The strike is the forward price, so parity gives $p=c$. The guarantee costs exactly as much as the entire upside over bonds is worth.

#### 8.5.2 The physical probability of a shortfall

With $dS=\mu S\,dt+\sigma S\,dW^{\mathbb P}$,

$$\boxed{\mathbb P(S_T<S_0e^{rT})=N\!\left(-\frac{\mu-r-\frac12\sigma^2}\sigma\sqrt T\right)}$$

This tends to $0$ when $\mu>r+\frac12\sigma^2$. If $\mu=r+\frac12\sigma^2$ it is stuck at $\frac12$, and if $\mu<r+\frac12\sigma^2$ it tends to **1**. The folk claim is not even qualitatively guaranteed; it needs a sufficiently large equity premium.

#### 8.5.3 The severity of a shortfall

Let $a=\mu-r-\frac12\sigma^2>0$ and let $Y=\ln(S_T/S_0e^{rT})\sim\mathcal N(aT,\sigma^2T)$. The expected shortfall as a fraction of the guaranteed amount is

$$\mathbb E^{\mathbb P}\!\left[(1-e^Y)^+\right]=N\!\left(-\frac{a\sqrt T}\sigma\right)-e^{(\mu-r)T}N\!\left(-\frac{(\mu-r+\frac12\sigma^2)\sqrt T}\sigma\right)$$

For large $T$ the density of $Y$ just below zero is proportional to $e^{aY/\sigma^2}$, so $-Y$ given $Y<0$ becomes exponential with rate $\lambda=a/\sigma^2$. The **conditional severity** therefore converges *upwards* to

$$\boxed{\mathbb E^{\mathbb P}\!\left[1-\frac{S_T}{S_0e^{rT}}\,\Big|\,\text{shortfall}\right]\longrightarrow\frac1{1+\lambda}=\frac{\sigma^2}{\mu-r+\frac12\sigma^2}}$$

#### 8.5.4 The contrast in numbers

$\sigma=15\%$, $r=5\%$ (Hull) and $\mu=9\%$ (illustrative). Limit severity: $43.9\%$.

| $T$ (years) | Cost of guarantee ($p/S_0$) | P(shortfall) | Severity given shortfall | Unconditional expected shortfall |
|---:|---:|---:|---:|---:|
| 1 | 6.0% | 42.4% | 10.1% | 4.3% |
| 5 | 13.3% | 33.4% | 18.7% | 6.2% |
| 10 | 18.7% | 27.2% | 23.3% | 6.3% |
| 20 | 26.3% | 19.6% | 28.1% | 5.5% |
| 30 | 31.9% | 14.7% | 30.7% | 4.5% |
| 50 | 40.4% | 8.8% | 33.9% | 3.0% |
| 100 | 54.7% | 2.8% | 37.4% | 1.0% |
| 200 | 71.1% | 0.3% | 40.0% | 0.1% |

(The last column is the expected shortfall as a fraction of $S_0e^{rT}$, which is also its present value at rate $r$ per dollar invested.)

#### 8.5.5 Reconciling the columns

The unconditional expected shortfall *eventually falls*, yet the insurance price rises. There is no contradiction. The price is

$$p=e^{-rT}\,\mathbb E^{\mathbb P}\!\left[\frac{d\mathbb Q}{d\mathbb P}\,(K-S_T)^+\right],\qquad\frac{d\mathbb Q}{d\mathbb P}=\exp\!\left(-\eta W_T^{\mathbb P}-\tfrac12\eta^2T\right),\quad\eta=\frac{\mu-r}\sigma$$

The density is largest exactly where $S_T$ is lowest, and its variability grows with $T$. The same equity premium that makes a shortfall unlikely also makes a dollar in shortfall states expensive. Under $\mathbb Q$ the probability of a shortfall is $N(\frac12\sigma\sqrt T)$, which *rises* to 1.

> **What Bodie's argument does and does not show.** It shows that if risk is measured by the market cost of eliminating it, stocks become *riskier* with horizon. It does not show that long-horizon investors should avoid stocks. That depends on preferences, human capital and whether returns mean-revert, and mean reversion would lower long-run volatility below $\sigma\sqrt T$. It also does not say stocks have a low expected return. It says the higher expected return is **compensation for risk**, not a free lunch.

**Link to Hull's number.** With $q=1\%$, one index unit costs $S_0e^{-qT}[2N(\frac12\sigma\sqrt T)-1]=169.6$. The fund with dividends reinvested holds $e^{qT}$ units, costing $S_0[2N(\frac12\sigma\sqrt T)-1]=187.5$, the 18.7% in the table.

---

## 9. Complete Worked Solutions to All Practice Questions (17.1–17.26)

*Problem statements are condensed, with all parameters preserved. Every numerical answer was computed in Python at full precision and then rounded, so multiplying the rounded intermediates shown may differ in the last digit.*

---

### Question 17.1
**Problem:** Index 300, dividend yield 3%, risk-free rate 8%. Find a lower bound for a six-month European call with strike 290.

**Solution:** From (17.1),

$$c\ge S_0e^{-qT}-Ke^{-rT}=300e^{-0.03\times0.5}-290e^{-0.08\times0.5}=295.53-278.63=\mathbf{16.90}$$

---

### Question 17.2
**Problem:** Currency worth $\$0.80$, volatility 12%, domestic rate 6%, foreign rate 8%. Use a two-step tree to value a four-month call with strike 0.79 that is (a) European and (b) American.

**Solution:** $\Delta t=2/12=0.16667$.

$$u=e^{0.12\sqrt{0.16667}}=1.0502,\quad d=0.9522,\quad a=e^{(0.06-0.08)\times0.16667}=0.9967,\quad p=\frac{0.9967-0.9522}{1.0502-0.9522}=0.4538$$

One-step discount factor: $e^{-0.06\times0.16667}=0.9900$.

| Node | Rate | Continuation | Intrinsic | European | American |
|---|---:|---:|---:|---:|---:|
| $uu$ | 0.8824 | – | 0.0924 | 0.0924 | 0.0924 |
| $ud$ | 0.8000 | – | 0.0100 | 0.0100 | 0.0100 |
| $dd$ | 0.7253 | – | 0 | 0 | 0 |
| $u$ | 0.8402 | 0.0469 | 0.0502 | 0.0469 | **0.0502 (exercise)** |
| $d$ | 0.7618 | 0.0045 | 0 | 0.0045 | 0.0045 |
| Root | 0.8000 | – | 0.0100 | **0.0235** | **0.0250** |

- **(a)** European: $\mathbf{\$0.0235}$.
- **(b)** American: $\mathbf{\$0.0250}$. Early exercise at node $u$ adds $0.0015$, because the foreign rate exceeds the domestic rate.

*(Reference values: Garman–Kohlhagen gives 0.0238 for the European; a 2,000-step tree gives 0.0246 for the American.)*

---

### Question 17.3
**Problem:** Explain how corporations can use range forwards to hedge a future **receipt** of foreign currency.

**Solution:** The fear is depreciation of the foreign currency. The company enters a **short range forward**:

- **buy** a put with strike $K_1$ (below the forward rate), and
- **sell** a call with strike $K_2$ (above the forward rate),

both for the amount and date of the receipt, with strikes chosen so that the premiums cancel.

| $S_T$ | What happens | Rate realised |
|---|---|---|
| $S_T<K_1$ | The company exercises the put | $K_1$ |
| $K_1\le S_T\le K_2$ | Both options lapse | $S_T$ |
| $S_T>K_2$ | The call is exercised against the company | $K_2$ |

The rate is guaranteed to lie between $K_1$ and $K_2$ at no up-front cost. The price of the protection is the upside given up above $K_2$. (A company that must *pay* foreign currency does the reverse: buy the call at $K_2$, sell the put at $K_1$.)

---

### Question 17.4
**Problem:** Value a three-month at-the-money European call: index 250, $r=10\%$, $\sigma=18\%$, $q=3\%$.

**Solution:** $S_0=K=250$, $T=0.25$, $\sigma\sqrt T=0.09$.

$$d_1=\frac{0+(0.10-0.03+0.18^2/2)\times0.25}{0.09}=0.2394,\qquad d_2=0.1494$$

$$N(d_1)=0.5946,\qquad N(d_2)=0.5594$$

$$c=250e^{-0.0075}\times0.5946-250e^{-0.025}\times0.5594=\mathbf{11.15}$$

---

### Question 17.5
**Problem:** Value an eight-month European put on a currency: $K=0.50$, $S_0=0.52$, $\sigma=12\%$, $r=4\%$, $r_f=8\%$.

**Solution:** $T=0.6667$, $\sigma\sqrt T=0.0980$.

$$d_1=\frac{\ln(0.52/0.50)+(0.04-0.08+0.12^2/2)\times0.6667}{0.0980}=0.1771,\qquad d_2=0.0791$$

$$N(-d_1)=0.4297,\qquad N(-d_2)=0.4685$$

$$p=0.50e^{-0.04\times0.6667}\times0.4685-0.52e^{-0.08\times0.6667}\times0.4297=\mathbf{0.0162}$$

---

### Question 17.6
**Problem:** Show that (17.12) for a put to sell one unit of currency A for currency B at strike $K$ gives the same value as (17.11) for a call to buy $K$ units of currency B for currency A at strike $1/K$.

**Solution:** Let $S_0$ be the value of one unit of A in units of B, and let $r_A,r_B$ be the two rates.

**Put (valued in B).** B is the "domestic" currency:

$$p=Ke^{-r_BT}N(-d_2)-S_0e^{-r_AT}N(-d_1),\qquad d_{1,2}=\frac{\ln(S_0/K)+(r_B-r_A\pm\sigma^2/2)T}{\sigma\sqrt T}$$

**Call (valued in A).** The asset is B, worth $1/S_0$ units of A, with strike $1/K$. A is now "domestic" and B "foreign":

$$c^*=\frac1{S_0}e^{-r_BT}N(d_1^*)-\frac1Ke^{-r_AT}N(d_2^*)$$

$$d_1^*=\frac{\ln\frac{1/S_0}{1/K}+(r_A-r_B+\sigma^2/2)T}{\sigma\sqrt T}=-\frac{\ln(S_0/K)+(r_B-r_A-\sigma^2/2)T}{\sigma\sqrt T}=-d_2,\qquad d_2^*=d_1^*-\sigma\sqrt T=-d_1$$

The contract covers $K$ units of B. Its value in currency A is $Kc^*$, and in currency B it is $S_0Kc^*$:

$$S_0Kc^*=Ke^{-r_BT}N(-d_2)-S_0e^{-r_AT}N(-d_1)=p\qquad\blacksquare$$

*(The volatility of $1/S$ equals the volatility of $S$, because $\ln(1/S)=-\ln S$.)*

---

### Question 17.7
**Problem:** Currency worth $\$1.50$, domestic rate 5%, foreign rate 9%. Find a lower bound for a six-month call with strike $\$1.40$ that is (a) European and (b) American.

**Solution:**

**(a) European:** $1.50e^{-0.09\times0.5}-1.40e^{-0.05\times0.5}=1.4340-1.3654=\mathbf{\$0.0686}$

**(b) American:** it can be exercised at once, so $C\ge S_0-K=\mathbf{\$0.10}$. This exceeds the European bound, so it is the binding one.

The gap reflects the high foreign rate: waiting forgoes more foreign interest than it saves on the strike.

---

### Question 17.8
**Problem:** Index 250, $q=4\%$, $r=6\%$. A three-month European call with strike 245 is worth $\$10$. Value the three-month put with strike 245.

**Solution:** By put–call parity (17.3),

$$p=c+Ke^{-rT}-S_0e^{-qT}=10+245e^{-0.015}-250e^{-0.01}=10+241.35-247.51=\mathbf{\$3.84}$$

---

### Question 17.9
**Problem:** Index 696, $\sigma=30\%$, $r=7\%$, $q=4\%$. Value a three-month European put with exercise price 700.

**Solution:** $T=0.25$, $\sigma\sqrt T=0.15$.

$$d_1=\frac{\ln(696/700)+(0.07-0.04+0.3^2/2)\times0.25}{0.15}=0.0868,\qquad d_2=-0.0632$$

$$N(-d_1)=0.4654,\qquad N(-d_2)=0.5252$$

$$p=700e^{-0.0175}\times0.5252-696e^{-0.01}\times0.4654=\mathbf{40.55}$$

---

### Question 17.10
**Problem:** Show that American prices satisfy $S_0e^{-qT}-K<C-P<S_0-Ke^{-rT}$ (with $r>0$).

**Solution:** We take $q\ge0$, as is natural for a dividend yield.

**First inequality.**
- *Portfolio A:* a **European** call plus an amount $K$ invested at the risk-free rate.
- *Portfolio B:* an **American** put plus $e^{-qT}$ shares with dividends reinvested.

*If the put is not exercised early*, then at $T$: B is worth $\max(S_T,K)$, and A is worth $\max(S_T-K,0)+Ke^{rT}=\max(S_T,K)+K(e^{rT}-1)$. A is worth more.

*If the put is exercised at $\tau<T$*, then at $\tau$: B is worth $K-S_\tau+S_\tau e^{-q(T-\tau)}\le K$, and A is worth at least $Ke^{r\tau}\ge K$. A is worth at least as much. (It is strictly more for $\tau>0$; at $\tau=0$ the call's positive value gives strictness.)

A is therefore worth more than B, so today $c+K>P+S_0e^{-qT}$. Since $C\ge c$,

$$C-P>S_0e^{-qT}-K$$

**Second inequality.**
- *Portfolio C:* an **American** call plus $Ke^{-rT}$ invested at the risk-free rate.
- *Portfolio D:* a **European** put plus one share with dividends reinvested.

*If the call is not exercised early*, then at $T$: C is worth $\max(S_T,K)$, and D is worth $\max(K-S_T,0)+S_Te^{qT}=\max(S_T,K)+S_T(e^{qT}-1)$. D is worth at least as much.

*If the call is exercised at $\tau<T$*, then at $\tau$: C is worth $S_\tau-K+Ke^{-r(T-\tau)}<S_\tau$, and D is worth at least $S_\tau e^{q\tau}\ge S_\tau$. D is worth more.

So $C+Ke^{-rT}\le p+S_0$, and with $P\ge p$,

$$C-P\le S_0-Ke^{-rT}$$

*On strictness.* The inequality is strict if $q>0$, because D is then strictly better in every case. In the limiting case $q=0$, where the call is never exercised early, strictness comes instead from $P>p$: with $r>0$ the American put's early-exercise right has positive value. ∎

---

### Question 17.11
**Problem:** Show that a European currency call has the same price as the corresponding put when the forward price equals the strike.

**Solution:** Parity in forward form is

$$c-p=S_0e^{-r_fT}-Ke^{-rT}=e^{-rT}(F_0-K)$$

using $S_0e^{-r_fT}=F_0e^{-rT}$. If $K=F_0$ the right side is zero, so $c=p$. ∎

**Intuition:** long call + short put at strike $K$ is a forward contract with delivery price $K$. At $K=F_0$ that forward is worth zero. The result is model-free.

---

### Question 17.12
**Problem:** Would you expect the volatility of a stock index to be greater or less than that of a typical stock?

**Solution:** **Less.** A stock's risk is part systematic and part idiosyncratic. In an index the idiosyncratic parts largely diversify away. With $n$ equally weighted stocks of common volatility $\sigma$ and pairwise correlation $\rho$,

$$\sigma_I^2=\sigma^2\left[\frac1n+\left(1-\frac1n\right)\rho\right]\;\xrightarrow[n\to\infty]{}\;\rho\,\sigma^2$$

For example, $\sigma=30\%$, $\rho=0.3$, $n=500$ gives $\sigma_I=16.5\%$. The index matches a single stock only if $\rho=1$. This is also why index volatility jumps in crises: correlations rise.

---

### Question 17.13
**Problem:** Does the cost of portfolio insurance increase or decrease as beta increases?

**Solution:** It **increases**, for two reasons:

1. **More puts.** $N=\beta V_P/(100S_0)$ is proportional to beta.
2. **A higher strike.** A higher-beta portfolio reaches $V_{\min}$ after a smaller fall in the index, so the puts must be closer to the money and each one costs more. From equation (B), $K$ rises with $\beta$ whenever $V_{\min}/V_P<1+r_f-q_P$, i.e. whenever the floor is below what a riskless portfolio would be worth. That always holds for an attainable floor.

In Hull's example, moving from $\beta=1$ to $\beta=2$ raises the requirement from 5 puts at 900 to 10 puts at 960.

---

### Question 17.14
**Problem:** Portfolio $\$60$ million, index 1,200, portfolio mirrors the index. What options protect against the value falling below $\$54$ million in one year?

**Solution:** The floor is a 10% fall. Since the portfolio mirrors the index, that corresponds to $K=1{,}200\times0.9=1{,}080$.

$$N=\frac{60{,}000{,}000}{1{,}200\times100}=500$$

**Buy 500 one-year European put contracts with strike 1,080.**

*Check at index 1,000:* portfolio $\$50$m; puts pay $500\times100\times80=\$4$m; total $\$54$m. ✓

---

### Question 17.15
**Problem:** As in 17.14, but $\beta=2.0$, $r=5\%$, and the dividend yield on both portfolio and index is 3%. What options should be purchased?

**Solution:**

**Number:** $N=2\times500=\mathbf{1{,}000}$ contracts.

**Strike:** work backwards from the floor.

| Step | Value |
|---|---:|
| Capital loss on portfolio at the floor | −10% |
| Add portfolio dividends (3%) → total portfolio return | −7% |
| Subtract risk-free (5%) → portfolio excess return | −12% |
| Divide by $\beta=2$ → index excess return | −6% |
| Add risk-free (5%) → index total return | −1% |
| Subtract index dividends (3%) → index price change | **−4%** |

$$K=0.96\times1{,}200=\mathbf{1{,}152}$$

**Buy 1,000 one-year European put contracts with strike 1,152.**

*Verification:*

| Index | Portfolio | Put payoff | Total |
|---:|---:|---:|---:|
| 1,200 | \$58.8m | \$0 | \$58.8m |
| 1,152 | \$54.0m | \$0 | **\$54.0m** |
| 1,000 | \$38.8m | \$15.2m | **\$54.0m** |
| 900 | \$28.8m | \$25.2m | **\$54.0m** |

*Illustrative cost* at $\sigma=20\%$ (not given in the question), with $r=5\%$ and $q=3\%$ in both cases: $\$1.76$ million in 17.14 against $\$5.98$ million here, which confirms Question 17.13.

---

### Question 17.16
**Problem:** Index 1,500. Six-month European call and put with strike 1,400 cost 154.00 and 34.25. The six-month rate is 5%. Find the implied dividend yield.

**Solution:** From parity,

$$S_0e^{-qT}=c-p+Ke^{-rT}=154.00-34.25+1{,}400e^{-0.025}=119.75+1{,}365.43=1{,}485.18$$

$$q=-\frac1{0.5}\ln\frac{1{,}485.18}{1{,}500}=0.0199=\mathbf{1.99\%}$$

*(The implied forward price is $1{,}400+119.75e^{0.025}=1{,}522.78$, and $0.05-2\ln(1{,}522.78/1{,}500)$ gives the same yield.)*

---

### Question 17.17
**Problem:** A total return index tracks the return, including dividends, on a portfolio. How would you value (a) forwards and (b) European options on it?

**Solution:** Dividends are reinvested *inside* the index, so the index behaves like a security that pays **no income**: $q=0$.

**(a)** $F_0=S_0e^{rT}$. A long forward with delivery price $K$ is worth $S_0-Ke^{-rT}$.

**(b)** Use the ordinary Black–Scholes–Merton formulas with $q=0$, where $S_0$ and $\sigma$ are the level and volatility of the total return index:

$$c=S_0N(d_1)-Ke^{-rT}N(d_2),\quad p=Ke^{-rT}N(-d_2)-S_0N(-d_1),\quad d_{1,2}=\frac{\ln(S_0/K)+(r\pm\sigma^2/2)T}{\sigma\sqrt T}$$

---

### Question 17.18
**Problem:** What is put–call parity for European currency options?

**Solution:** Set $q=r_f$ in (17.3):

$$\boxed{c+Ke^{-rT}=p+S_0e^{-r_fT}}$$

*Why:* a call plus $Ke^{-rT}$ of domestic cash, and a put plus $e^{-r_fT}$ units of foreign currency on deposit, are both worth $\max(S_T,K)$ at $T$. Equivalently, $c-p=e^{-rT}(F_0-K)$.

---

### Question 17.19
**Problem:** Prove (17.1), (17.2) and (17.3) using the portfolios indicated.

**Solution:** Values at maturity:

| Portfolio | Contents today | If $S_T>K$ | If $S_T\le K$ | Value at $T$ |
|---|---|---:|---:|---|
| **A** | Call + cash $Ke^{-rT}$ | $(S_T-K)+K=S_T$ | $0+K=K$ | $\max(S_T,K)$ |
| **B** | $e^{-qT}$ shares, dividends reinvested | $S_T$ | $S_T$ | $S_T$ |
| **C** | Put + $e^{-qT}$ shares, dividends reinvested | $0+S_T=S_T$ | $(K-S_T)+S_T=K$ | $\max(S_T,K)$ |
| **D** | Cash $Ke^{-rT}$ | $K$ | $K$ | $K$ |

Reinvesting a continuous yield $q$ turns $e^{-qT}$ shares into exactly one share by time $T$.

- **(17.1):** A $\ge$ B always, so $c+Ke^{-rT}\ge S_0e^{-qT}$. With $c\ge0$: $c\ge\max(S_0e^{-qT}-Ke^{-rT},0)$.
- **(17.2):** C $\ge$ D always, so $p+S_0e^{-qT}\ge Ke^{-rT}$. With $p\ge0$: $p\ge\max(Ke^{-rT}-S_0e^{-qT},0)$.
- **(17.3):** A $=$ C always, and neither option can be exercised early, so $c+Ke^{-rT}=p+S_0e^{-qT}$. ∎

---

### Question 17.20
**Problem:** Can an option on the yen/euro exchange rate be created from an option on dollar/euro and an option on dollar/yen?

**Solution:** **No.** Let $S_A$ be dollars per euro and $S_B$ dollars per yen. The yen/euro rate is $S_A/S_B$. An option to buy one euro for $K$ yen pays, in dollars,

$$\max(S_A-KS_B,\,0)$$

This depends on the two rates **jointly**. Options on each rate separately pay $f(S_A)+g(S_B)$, and no such sum reproduces the payoff.

*Proof of the last step.* For any $f(S_A)+g(S_B)$, the "cross difference" over a rectangle, $h(a_2,b_2)-h(a_1,b_2)-h(a_2,b_1)+h(a_1,b_1)$, is zero. For $h=\max(a-Kb,0)$ on a rectangle straddling the line $a=Kb$ it is not. For example, with $K=1$, $a\in\{1,2\}$ and $b\in\{1,2\}$: $0-0-1+0=-1$.

**What the missing ingredient is: correlation.** The volatility of the cross rate is

$$\sigma_{A/B}^2=\sigma_A^2+\sigma_B^2-2\rho\,\sigma_A\sigma_B$$

Prices of the two dollar options pin down $\sigma_A$ and $\sigma_B$ but say nothing about $\rho$.

**What the two options *can* do** is super-hedge. For any $K_A$, setting $K_B=K_A/K$,

$$\max(S_A-KS_B,0)\le\max(S_A-K_A,0)+K\max(K_B-S_B,0)$$

so a dollar/euro call plus dollar/yen puts costs at least as much. *Illustrative numbers:* $S_A=1.10$, $S_B=0.0090$, at the money, $T=0.5$, $\sigma_A=10\%$, $\sigma_B=12\%$, zero interest rates. The pair costs $\$0.0682$. The cross option is worth $\$0.0484$ if $\rho=0$, $\$0.0377$ if $\rho=0.4$, and $\$0.0224$ if $\rho=0.8$.

---

### Question 17.21
**Problem:** The Dow is 27,000. A two-month European call with strike 270 costs $\$5.35$. $r=0.25\%$, $q=2\%$. Find the implied volatility, the price of a two-month put with strike 270, and the put's implied volatility. (Options are on the Dow divided by 100.)

**Solution:** $S_0=K=270$, $T=2/12$.

**Implied volatility of the call.** Solve $270e^{-0.02/6}N(d_1)-270e^{-0.0025/6}N(d_2)=5.35$ numerically:

$$\boxed{\sigma_{\text{imp}}=13.07\%}\qquad(d_1=-0.0280,\ d_2=-0.0813)$$

**Put price by parity:**

$$p=5.35+270e^{-0.0025/6}-270e^{-0.02/6}=5.35+269.89-269.10=\mathbf{\$6.14}\ (6.136)$$

**Implied volatility of the put:** $\mathbf{13.07\%}$, the same as the call's. This is not a coincidence. Parity holds for market prices and for BSM prices at any $\sigma$, so a European call and put with the same strike and maturity must have the same implied volatility.

---

### Question 17.22
**Problem:** Index 300, $\sigma=20\%$, $r=8\%$, $q=3\%$. Use a three-step tree to value a six-month put with strike 300 that is (a) European and (b) American.

**Solution:** $\Delta t=1/6$.

$$u=e^{0.2\sqrt{1/6}}=1.0851,\quad d=0.9216,\quad a=e^{0.05/6}=1.0084,\quad p=0.5308,\quad e^{-0.08/6}=0.9868$$

| Step | Index | Intrinsic | European value | American value |
|---:|---:|---:|---:|---:|
| 3 | 383.27 | 0 | 0 | 0 |
| 3 | 325.52 | 0 | 0 | 0 |
| 3 | 276.48 | 23.52 | 23.52 | 23.52 |
| 3 | 234.82 | 65.18 | 65.18 | 65.18 |
| 2 | 353.22 | 0 | 0 | 0 |
| 2 | 300.00 | 0 | 10.89 | 10.89 |
| 2 | 254.80 | 45.20 | 42.50 | **45.20 (exercise)** |
| 1 | 325.52 | 0 | 5.04 | 5.04 |
| 1 | 276.48 | 23.52 | 25.38 | 26.63 |
| 0 | 300.00 | 0 | **14.39** | **14.97** |

- **(a)** European put: $\mathbf{14.39}$.
- **(b)** American put: $\mathbf{14.97}$. The early-exercise premium of 0.58 comes from the node at 254.80.

*(Converged values: BSM gives 13.06 for the European; a 2,000-step tree gives 13.84 for the American. Three steps overstate both.)*

---

### Question 17.23
**Problem:** CAD spot is US\$0.75, $\sigma=8\%$, Canadian rate 4%, U.S. rate 5%. Value a nine-month European call to buy C\$1 for US\$0.75; use parity to value the put to sell C\$1 for US\$0.75; and find the price of a call to buy US\$0.75 with C\$1.

**Solution:** $S_0=K=0.75$, $r=5\%$, $r_f=4\%$, $T=0.75$, $\sigma\sqrt T=0.0693$.

$$d_1=\frac{(0.05-0.04+0.08^2/2)\times0.75}{0.0693}=0.1429,\quad d_2=0.0736,\quad N(d_1)=0.5568,\quad N(d_2)=0.5293$$

**Call:** $c=0.75e^{-0.03}\times0.5568-0.75e^{-0.0375}\times0.5293=\mathbf{US\$0.0229}$

**Put by parity:** $p=0.02287+0.75e^{-0.0375}-0.75e^{-0.03}=\mathbf{US\$0.0174}$

**Call to buy US\$0.75 with C\$1:** this is the *same contract* as the put to sell C\$1 for US\$0.75, so its price is also $\mathbf{US\$0.0174}$. In Canadian dollars that is $0.01744/0.75=C\$0.0232$. Direct valuation from the Canadian side, $0.75\times c^*(1/0.75,\,1/0.75)$ with the rates swapped, also gives C\$0.0232. ✓

---

### Question 17.24
**Problem:** Index 1,000, $r=4\%$. Three-month European call and put with strike 950 cost 78 and 26. Estimate (a) the dividend yield and (b) the implied volatility.

**Solution:**

**(a)** By parity, $S_0e^{-qT}=78-26+950e^{-0.01}=52+940.55=992.55$, so

$$q=-\frac1{0.25}\ln\frac{992.55}{1{,}000}=0.0299=\mathbf{2.99\%}$$

**(b)** With this $q$, solve $c(\sigma)=78$ numerically:

$$\boxed{\sigma_{\text{imp}}=24.68\%}\qquad(d_1=0.4978,\ d_2=0.3743)$$

The put price of 26 gives the same volatility, as it must once $q$ is taken from parity.

---

### Question 17.25
**Problem:** The price of currency A in terms of currency B follows $dS=(r_B-r_A)S\,dt+\sigma S\,dz$. What process does the price of currency B in terms of currency A follow?

**Solution:** Let $G=1/S$. Then $\dfrac{\partial G}{\partial S}=-\dfrac1{S^2}$, $\dfrac{\partial^2G}{\partial S^2}=\dfrac2{S^3}$, $\dfrac{\partial G}{\partial t}=0$. By Itô's lemma,

$$dG=\left[-\frac1{S^2}(r_B-r_A)S+\frac12\cdot\frac2{S^3}\sigma^2S^2\right]dt-\frac1{S^2}\sigma S\,dz$$

$$\boxed{dG=(r_A-r_B+\sigma^2)\,G\,dt-\sigma G\,dz}$$

Since $-dz$ has the same distribution as $dz$, $G$ is also a geometric Brownian motion with volatility $\sigma$.

**The puzzle (Siegel's paradox).** By symmetry one might expect the drift $r_A-r_B$. The extra $\sigma^2$ arises because the given process is risk-neutral for an investor who measures value in **currency B**. For an investor who measures value in currency A, the numeraire changes, and Girsanov's theorem ($dz=dz^A+\sigma\,dt$) removes the $\sigma^2$:

$$dG=(r_A-r_B)\,G\,dt-\sigma G\,dz^A$$

---

### Question 17.26
**Problem:** In Business Snapshot 17.1, what is the cost of a guarantee that the return on the fund will not be negative over the next 10 years?

**Solution:** $S_0=1{,}000$, $q=1\%$, $r=5\%$, $\sigma=15\%$, $T=10$. The answer depends on whether dividends count towards the "return", so both readings are given.

**Reading 1: the index value must not fall ($K=1{,}000$).** This is the direct put on the index:

$$d_1=1.0804,\qquad d_2=0.6061,\qquad p=1{,}000e^{-0.5}N(-0.6061)-1{,}000e^{-0.1}N(-1.0804)=\mathbf{38.46}$$

The guarantee costs about **3.8% of the fund**.

**Reading 2: the total return, including dividends, must not be negative.** The Snapshot itself credits the 1% dividend yield towards the guaranteed return. By the same logic the index may fall at 1% per annum:

$$K=1{,}000e^{-0.01\times10}=904.84,\qquad d_1=1.2913,\quad d_2=0.8169,\qquad p=\mathbf{24.65}$$

or about **2.5% of the fund**. (If the fund reinvests its dividends it holds $e^{0.1}$ units, and the cost is $24.65e^{0.1}=27.24$, or 2.7%.)

**Which to quote?** Reading 1 is the simplest interpretation: the guarantee protects the initial capital and investors keep the dividends on top. Reading 2 is the like-for-like comparison with the Snapshot's 169.7. Either way, guaranteeing "no loss" is far cheaper than guaranteeing "at least the bond return", because the strike is so much lower.

---

## 10. Formula Sheet, Pitfalls & Mastery Checklist

### 10.1 Formula Sheet

| Result | Index / yield $q$ | Currency ($q\to r_f$) |
|---|---|---|
| Forward price | $S_0e^{(r-q)T}$ | $S_0e^{(r-r_f)T}$ |
| Call lower bound | $S_0e^{-qT}-Ke^{-rT}$ | $S_0e^{-r_fT}-Ke^{-rT}$ |
| Put lower bound | $Ke^{-rT}-S_0e^{-qT}$ | $Ke^{-rT}-S_0e^{-r_fT}$ |
| Parity | $c+Ke^{-rT}=p+S_0e^{-qT}$ | $c+Ke^{-rT}=p+S_0e^{-r_fT}$ |
| Call | $S_0e^{-qT}N(d_1)-Ke^{-rT}N(d_2)$ | $S_0e^{-r_fT}N(d_1)-Ke^{-rT}N(d_2)$ |
| Put | $Ke^{-rT}N(-d_2)-S_0e^{-qT}N(-d_1)$ | $Ke^{-rT}N(-d_2)-S_0e^{-r_fT}N(-d_1)$ |
| Tree growth factor $a$ | $e^{(r-q)\Delta t}$ | $e^{(r-r_f)\Delta t}$ |
| Implied yield | $-\frac1T\ln\frac{c-p+Ke^{-rT}}{S_0}$ | same, giving $r_f$ |

**Portfolio insurance** (per-period rates): $\;N=\dfrac{\beta V_P}{100S_0},\qquad K=S_0\left[1+r_f-q_I+\dfrac1\beta\left(\dfrac{V_{\min}}{V_P}-1+q_P-r_f\right)\right]$

### 10.2 Common Mistakes

1. **Discounting at $r-q$.** The yield changes the drift, not the discount rate.
2. **Scaling only the number of puts by beta** and leaving the strike at $V_{\min}/V_P\times S_0$. For $\beta\ne1$ the strike must come from CAPM.
3. **Forgetting to convert annual rates** to the hedge horizon in the CAPM calculation.
4. **Using the substitution $S_0\to S_0e^{-qT}$ for American options.**
5. **Mixing up $r$ and $r_f$.** The domestic rate is that of the currency in which the option is *priced*; $r_f$ belongs to the currency being *bought or sold*.
6. **Using the current annual dividend yield** instead of the yield from ex-dividend dates falling within the option's life.
7. **Forgetting the Dow scaling.** DJX options are on the index divided by 100.
8. **Treating an index put floor as absolute** when the portfolio has idiosyncratic risk.
9. **Converting an FX delta to a strike** without checking spot/forward and premium-included/excluded conventions.

### 10.3 Mastery Checklist

Before moving to **Chapter 18 (Futures Options and Black's Model)**, make sure you can do each of these without notes:

1. **Substitution rule:** Explain by replication why $S_0\to S_0e^{-qT}$ works for European options and fails for American ones.
2. **Portfolio insurance:** Derive $N$ and $K$ for any beta, rebuild Table 17.2, and verify the floor at three index levels below the strike.
3. **Hedge design:** Choose the correct option or range forward for a receivable and for a payable, and compute the realised rate in all three regions.
4. **Pricing:** Reproduce Examples 17.1 (51.83) and 17.2 (14.1%), then reprice from the forward alone.
5. **Implied yield:** Extract $q$ and $F_0$ from a matched call and put, and explain why one pair is unreliable.
6. **Symmetry:** Prove call/put FX equivalence by algebra *and* by change of numeraire.
7. **Early exercise:** Predict from $r$ versus $q$ whether the call or the put carries the larger early-exercise premium, and state both boundary limits at expiry.
8. **Time diversification:** Explain in two sentences why the shortfall probability falls while the cost of insuring it rises.
