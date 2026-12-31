# Chapter 18: Futures Options and Black's Model — Complete Mastery Guide

**Reference Text:** John C. Hull, *Options, Futures, and Other Derivatives*, 11th Edition (Global Edition), Chapter 18 (pp. 401–416)

> **Chapter Thesis:** A futures contract costs nothing to enter, so in a risk-neutral world its price cannot drift. A futures price therefore behaves like a stock paying a dividend yield equal to the risk-free rate, $q=r$. Put that one substitution into Chapter 17 and everything follows: put–call parity, bounds, binomial trees, and **Black's 1976 formula**. Because a European futures option equals the matching spot option when both contracts mature together, Black's model also becomes the market's preferred way to price European *spot* options. The forward price already contains everything the market knows about dividends, foreign rates, storage and convenience yield.

**Conventions used throughout**

- Rates are continuously compounded. Prices are per unit of the underlying unless a contract size is given.
- $c, p$ are European prices and $C, P$ are American prices. $F_0$ is today's futures price, $T$ is the option maturity, and $T^*\ge T$ is the futures (or forward) maturity.
- Every number was recomputed in Python at full precision and rounded only for display.
- Example, figure and equation numbers are those printed in the 11th Global Edition: Examples 18.1–18.7, Figures 18.1–18.2, equations (18.1)–(18.10). This edition prints **no Table 18.1**. Where a quote table is useful, this guide uses the corn option quotes that Hull gives in Question 18.21.
- Hull treats futures as if they were forwards settled at maturity in several proofs (his footnote 2). Section 5.3 shows why this is harmless when rates are constant.
- "Section 18.x" always means a section of Hull's chapter. Other section numbers refer to this guide. Material that goes beyond the book is in Section 13 or marked *(beyond Hull)*.

---

## Table of Contents

1. [Big-Picture Foundations](#1-big-picture-foundations)
2. [Section 18.1 — Nature of Futures Options](#2-section-181--nature-of-futures-options)
3. [Section 18.2 — Reasons for the Popularity of Futures Options](#3-section-182--reasons-for-the-popularity-of-futures-options)
4. [Section 18.3 — European Spot and Futures Options](#4-section-183--european-spot-and-futures-options)
5. [Section 18.4 — Put–Call Parity](#5-section-184--putcall-parity)
6. [Section 18.5 — Bounds for Futures Options](#6-section-185--bounds-for-futures-options)
7. [Section 18.6 — Drift of a Futures Price in a Risk-Neutral World](#7-section-186--drift-of-a-futures-price-in-a-risk-neutral-world)
8. [Section 18.7 — Black's Model for Valuing Futures Options](#8-section-187--blacks-model-for-valuing-futures-options)
9. [Section 18.8 — Using Black's Model Instead of Black–Scholes–Merton](#9-section-188--using-blacks-model-instead-of-blackscholesmerton)
10. [Section 18.9 — Valuation Using Binomial Trees](#10-section-189--valuation-using-binomial-trees)
11. [Section 18.10 — American Futures Options vs. American Spot Options](#11-section-1810--american-futures-options-vs-american-spot-options)
12. [Section 18.11 — Futures-Style Options](#12-section-1811--futures-style-options)
13. [Advanced Extensions](#13-advanced-extensions)
14. [Complete Worked Solutions to All Practice Questions (18.1–18.23)](#14-complete-worked-solutions-to-all-practice-questions-1811823)
15. [Mastery Checklist & Self-Test Synthesis](#15-mastery-checklist--self-test-synthesis)

---

## 1. Big-Picture Foundations

### 1.1 Spot Options vs. Futures Options

A **spot option** (option on spot) delivers the asset itself, immediately, when exercised. A **futures option** (option on futures) delivers a *position in a futures contract*.

| Feature | Spot option | Futures option |
|---|---|---|
| Delivered on exercise | Asset (or cash) for $K$ | Futures position + cash marked to the last settlement price |
| Cash needed to exercise a call | Full strike $K$ | None; the holder *receives* cash, then posts futures margin |
| Net value of exercising a call | $S-K$ | $F-K$ |
| Effective dividend yield | $q$ | $r$ |
| Risk-neutral drift of the underlying | $r-q$ | $0$ |
| Usual style on exchanges | Both | Generally American |

### 1.2 A Little History

- **1976:** Fischer Black publishes "The Pricing of Commodity Contracts" (*Journal of Financial Economics*, 3, 167–179).
- **1982:** The CFTC authorizes trading of options on futures in the U.S. on an experimental basis.
- **1987:** Permanent trading is approved. Popularity has grown very fast since.

### 1.3 The Chapter on One Page

| Result | Formula |
|---|---|
| Put–call parity (18.1) | $c+Ke^{-rT}=p+F_0e^{-rT}$ |
| American relationship (18.2) | $F_0e^{-rT}-K < C-P < F_0-Ke^{-rT}$ |
| European lower bounds (18.3), (18.4) | $c\ge\max[(F_0-K)e^{-rT},0]$, $\;p\ge\max[(K-F_0)e^{-rT},0]$ |
| Risk-neutral process (18.5) | $dF=\sigma F\,dz$ |
| Differential equation (18.6) | $\frac{\partial f}{\partial t}+\frac12\sigma^2F^2\frac{\partial^2 f}{\partial F^2}=rf$ |
| Black call (18.7) | $c=e^{-rT}[F_0N(d_1)-KN(d_2)]$ |
| Black put (18.8) | $p=e^{-rT}[KN(-d_2)-F_0N(-d_1)]$ |
| Tree (18.9), (18.10) | $f=e^{-rT}[pf_u+(1-p)f_d]$, $\;p=\frac{1-d}{u-d}$ |
| Futures-style call / put | $F_0N(d_1)-KN(d_2)$ / $KN(-d_2)-F_0N(-d_1)$ |

---

## 2. Section 18.1 — Nature of Futures Options

### 2.1 Definition and Exercise Mechanics

A **futures option** is the right, but not the obligation, to enter into a futures contract at a certain futures price by a certain date.

- **Futures call:** right to enter a **long** futures contract at $K$.
- **Futures put:** right to enter a **short** futures contract at $K$.

Write $F_s$ for the most recent settlement price and $F$ for the futures price at the time of exercise.

| | Cash received on exercise | Futures position acquired | Value of that position if closed now | Total |
|---|---|---|---|---|
| **Call holder** | $F_s-K$ | Long | $F-F_s$ | $F-K$ |
| **Put holder** | $K-F_s$ | Short | $F_s-F$ | $K-F$ |

The settlement price cancels, so the effective payoffs are

$$\text{Call: }\max(F-K,0),\qquad \text{Put: }\max(K-F,0)$$

**Why does the settlement price appear at all?** The new futures position is opened at $K$ and immediately marked to market at the last settlement price. That marking creates the cash amount. From then on the position is an ordinary futures contract carried at $F_s$, with zero value just after each settlement.

**The writer's side.** The writer takes the opposite futures position and pays the cash amount. A call writer ends up **short** futures, and a put writer ends up **long** futures.

```
CALL exercised:   Writer  ---- cash (Fs - K) ---->  Holder
                  Writer becomes SHORT futures      Holder becomes LONG futures

PUT exercised:    Writer  ---- cash (K - Fs) ---->  Holder
                  Writer becomes LONG futures       Holder becomes SHORT futures
```

### 2.2 Example 18.1 — Exercising a Copper Call

It is August 15. A trader holds one September futures call on copper, $K=320$ cents/lb, contract size 25,000 lb. The current futures price is 331 cents. Yesterday's settlement was 330 cents.

1. **Cash on exercise:** $25{,}000\times(330-320)\text{ cents}=\$2{,}500$.
2. **Futures position:** long one September contract. Closing it at once gives $25{,}000\times(331-330)\text{ cents}=\$250$.
3. **Total:** $\$2{,}500+\$250=\mathbf{\$2{,}750}$, which equals $25{,}000(F-K)=25{,}000\times 0.11$.

### 2.3 Example 18.2 — Exercising a Corn Put

A trader holds one December futures put on corn, $K=600$ cents/bushel, contract size 5,000 bushels. The current futures price is 580 cents. The last settlement was 579 cents.

1. **Cash on exercise:** $5{,}000\times(600-579)\text{ cents}=\$1{,}050$.
2. **Futures position:** short one December contract. Closing it costs $5{,}000\times(580-579)\text{ cents}=\$50$.
3. **Net:** $\$1{,}050-\$50=\mathbf{\$1{,}000}$, which equals $5{,}000(K-F)=5{,}000\times0.20$.

### 2.4 Expiration Months

- A futures option is named by the **delivery month of the underlying futures**, *not* by the month in which the option expires.
- The option usually expires a short time **before** the last trading day of the futures. For example, the CME Group Treasury bond futures option expires on the latest Friday that precedes by at least two business days the end of the month before the futures delivery month.
- **Exceptions:** CME *mid-curve* Eurodollar and mid-curve three-month SOFR options, where the futures contract expires much later than the option.

> **Practical trap:** a "July corn option" can expire in June. In Question 18.21, July options mature on June 19. The $T$ in Black's formula is the *option's* life, not the futures contract's.

### 2.5 What a Quote Sheet Looks Like

This edition has no quote table in Section 18.1. The quotes in Question 18.21 serve the same purpose: July corn options on February 4, futures price 278.25 cents/bushel. Intrinsic and time values are added here.

| Strike | Call | Call intrinsic | Call time value | Put | Put intrinsic | Put time value |
|---:|---:|---:|---:|---:|---:|---:|
| 260 | 26.75 | 18.25 | 8.50 | 8.50 | 0 | 8.50 |
| 270 | 21.25 | 8.25 | 13.00 | 13.50 | 0 | 13.50 |
| 280 | 17.25 | 0 | 17.25 | 19.00 | 1.75 | 17.25 |
| 290 | 14.00 | 0 | 14.00 | 25.625 | 11.75 | 13.875 |
| 300 | 11.375 | 0 | 11.375 | 32.625 | 21.75 | 10.875 |

Three patterns matter for the rest of the chapter:

1. Call prices fall and put prices rise with the strike.
2. Time value peaks near the money.
3. Call and put time values at the same strike are almost equal. That is put–call parity (Section 5) with a small interest rate.

With 5,000 bushels per contract, the 280 call costs $5{,}000\times\$0.1725=\$862.50$.

### 2.6 Options on Interest Rate Futures

**Treasury bond futures options.** The underlying is one Treasury bond futures contract, for delivery of bonds with $\$100{,}000$ principal. Option prices are quoted as a percentage of face value to the nearest **sixty-fourth** of 1%. The futures themselves are quoted in **thirty-seconds**.

| Quote | Instrument | Meaning |
|---|---|---|
| 96-09 | Futures | $96+\frac{9}{32}=96.28125$ |
| 1-04 | Option | $1+\frac{4}{64}=1.0625$, i.e. $\$1{,}062.50$ per contract |

**Eurodollar and three-month SOFR futures options.** One basis point in the futures price is worth $\$25$ per contract, and the same is true of the options.

- The Eurodollar rate is **forward-looking**: a borrowing rate for the *next* three months.
- SOFR is **backward-looking**: overnight rates compounded over the *previous* three months.
- CME launched options on three-month SOFR futures in January 2020. They were expected to replace Eurodollar options as LIBOR was phased out.

**Direction of the bet.** Interest rate futures prices rise when rates fall.

| View | Short-term rates | Long-term rates |
|---|---|---|
| Rates will **rise** | Buy **puts** on Eurodollar/SOFR futures | Buy **puts** on Treasury note/bond futures |
| Rates will **fall** | Buy **calls** on Eurodollar/SOFR futures | Buy **calls** on Treasury note/bond futures |

### 2.7 Example 18.3 — A SOFR Futures Call

June SOFR futures are at 99.35, i.e. a rate of 0.65%. An investor expects a rate below 0.5% and buys a call with $K=99.50$ at a price of 0.05 (5 basis points).

- **Cost:** $\$25\times5=\$125$.
- **Exercise at 99.70** (rate 0.30%): the payoff is 20 basis points, $\$25\times20=\$500$.
- **Profit:** $\$500-\$125=\mathbf{\$375}$.

### 2.8 Example 18.4 — A Treasury Bond Futures Call

In August the December Treasury bond futures price is 96-09 and long-term yields are about 6.4%. An investor buys December calls with $K=98$ at 1-04.

If yields fall to 6% and the futures price rises to 100-00, the profit per $\$100$ of bond futures is

$$100.00-98.00-1.0625=0.9375$$

For a contract on $\$100{,}000$ face value, that is $\mathbf{\$937.50}$.

---

## 3. Section 18.2 — Reasons for the Popularity of Futures Options

| Reason | Explanation |
|---|---|
| **Liquidity of the underlying** | Futures are often more liquid and easier to trade than the asset. Hull gives this as the main reason. Treasury bond futures trade far more actively than any single Treasury bond. |
| **Price transparency** | A futures price is known immediately from the exchange. A bond's current price can be found only by contacting one or more dealers. |
| **Convenient delivery** | Delivering a live-cattle *futures contract* is a bookkeeping entry. Delivering live cattle is not. |
| **No delivery of the asset in practice** | The futures position obtained on exercise is normally closed out before delivery, so futures options are normally settled in cash in the end. |
| **Low capital requirement** | Exercising a spot call requires $K$ in cash. Exercising a futures call does not, which helps investors with limited capital. |
| **Same exchange** | Futures and futures options trade side by side. This helps hedging, arbitrage and speculation, and makes the markets more efficient. |
| **Transaction costs** | Often lower than for spot options. |

**Two further points for practitioners** *(beyond Hull)*

- **Easy shorting.** Delta-hedging a long call or a short put needs a short position in the underlying. Shorting a futures contract is as easy as buying one. There is nothing to borrow.
- **One margin system.** When the option and its hedge clear at the same place, margin can be set on the combined position rather than on each leg.

**Physical vs. financial settlement.** Exercise of a futures option is *physical* in a narrow sense, because a futures contract is delivered. Economically it is *financial*, because that contract can be closed at once for $F-K$ or $K-F$. A trader who holds the futures into its delivery period takes on the futures contract's own delivery terms, which are a separate matter.

---

## 4. Section 18.3 — European Spot and Futures Options

### 4.1 The Equivalence

Compare two European calls with the same $K$ and $T$:

$$\text{Spot call payoff}=\max(S_T-K,0),\qquad \text{Futures call payoff}=\max(F_T-K,0)$$

If the futures contract matures **at the same time as the option**, convergence gives $F_T=S_T$. The payoffs are identical in every state, so the prices are identical. The same holds for puts.

> **Key fact:** for *European* options with $T^*=T$, futures option = spot option. This needs no assumption about volatility, interest rates or the price process.

Hull notes that most traded futures options are American. European results are still worth deriving because they give the prices of European *spot* options (Section 9).

### 4.2 When the Futures Contract Matures Later *(beyond Hull)*

If $T^*>T$ then $F_T\ne S_T$ in general. With constant $r$ and yield $q$ on the asset,

$$F_T=S_Te^{(r-q)(T^*-T)}\equiv \lambda S_T$$

so

$$\max(F_T-K,0)=\lambda\max\left(S_T-\frac{K}{\lambda},0\right)$$

A European futures call is therefore $\lambda$ spot calls with strike $K/\lambda$. With $\lambda>1$ (contango) the futures call is worth more than the spot call with strike $K$. With $\lambda<1$ (backwardation) it is worth less.

The table uses $S_0=K=100$, $r=5\%$, $\sigma=25\%$, $T=0.5$, $T^*=1$.

| Case | $q$ | Spot call | Futures call ($T^*=T$) | Futures call ($T^*=1$) |
|---|---:|---:|---:|---:|
| Contango | 1% | 7.968 | 7.968 | 9.178 |
| Flat | 5% | 6.869 | 6.869 | 6.869 |
| Backwardation | 9% | 5.879 | 5.879 | 4.994 |

---

## 5. Section 18.4 — Put–Call Parity

### 5.1 The Two-Portfolio Proof

European futures call and put, both with strike $K$ and maturity $T$.

- **Portfolio A:** one European futures call + cash $Ke^{-rT}$.
- **Portfolio B:** one European futures put + one long futures contract + cash $F_0e^{-rT}$.

| At time $T$ | $F_T>K$ | $F_T\le K$ |
|---|---|---|
| **A:** call | $F_T-K$ | $0$ |
| **A:** cash | $K$ | $K$ |
| **A total** | $F_T$ | $K$ |
| **B:** put | $0$ | $K-F_T$ |
| **B:** futures | $F_T-F_0$ | $F_T-F_0$ |
| **B:** cash | $F_0$ | $F_0$ |
| **B total** | $F_T$ | $K$ |

Both portfolios are worth $\max(F_T,K)$. European options cannot be exercised early, so the portfolios must be worth the same today. The futures contract is worth **zero** today, so

$$\boxed{c+Ke^{-rT}=p+F_0e^{-rT}}\tag{18.1}$$

or $c-p=(F_0-K)e^{-rT}$.

**Comparison with a non-dividend-paying stock.** Equation (11.6) is $c+Ke^{-rT}=p+S_0$. The only change is $S_0\to F_0e^{-rT}$, the *discounted* futures price. Buying a stock uses up $S_0$ of cash. Entering a futures contract uses none, so we must hold $F_0e^{-rT}$ in cash to reach the same terminal wealth.

### 5.2 Example 18.5

A six-month European call on a commodity costs $\$0.56$ with $K=\$8.50$. The six-month futures price is $\$8.00$ and $r=10\%$. The put with the same terms is

$$p=c+Ke^{-rT}-F_0e^{-rT}=0.56+8.50e^{-0.1\times 6/12}-8.00e^{-0.1\times 6/12}$$

$$p=0.56+8.0855-7.6098=1.0356\approx\mathbf{\$1.04}$$

Hull describes the put as an option *on the spot price*. That is allowed because the futures matures with the option, so Section 4.1 applies.

### 5.3 Does Daily Settlement Break the Proof? *(beyond Hull)*

Hull's footnote 2 treats the futures as a forward, settled at the end of its life. With constant $r$ this can be fixed exactly by **tailing**. Hold $e^{-r(T-t)}$ futures contracts at time $t$ instead of one, and invest each day's gain to $T$ at rate $r$. The total at $T$ is

$$\int_0^T e^{-r(T-t)}\,e^{r(T-t)}\,dF_t=F_T-F_0$$

This is exactly the payoff the proof needs, at zero cost.

### 5.4 The American Relationship

$$\boxed{F_0e^{-rT}-K < C-P < F_0-Ke^{-rT}}\tag{18.2}$$

This holds for $r>0$. The full proof is the solution to Question 18.15. American exercise replaces the parity *equality* with a *band* of width $(F_0+K)(1-e^{-rT})$. The band shrinks to a point as $r\to0$, and at $r=0$ it gives $C-P=F_0-K$.

---

## 6. Section 18.5 — Bounds for Futures Options

### 6.1 Summary

| Option | Lower bound | Upper bound |
|---|---|---|
| European call | $\max[(F_0-K)e^{-rT},0]$ | $F_0e^{-rT}$ |
| American call | $\max(F_0-K,0)$ | $F_0$ |
| European put | $\max[(K-F_0)e^{-rT},0]$ | $Ke^{-rT}$ |
| American put | $\max(K-F_0,0)$ | $K$ |

Hull derives the lower bounds. The upper bounds are the natural companions of those in Chapter 11.

### 6.2 European Lower Bounds from Parity (Hull's Route)

Since $p\ge0$, equation (18.1) gives $c+Ke^{-rT}\ge F_0e^{-rT}$. Combined with $c\ge0$:

$$c\ge\max\left[(F_0-K)e^{-rT},0\right]\tag{18.3}$$

Since $c\ge0$, equation (18.1) gives $Ke^{-rT}\le F_0e^{-rT}+p$. Hence

$$p\ge\max\left[(K-F_0)e^{-rT},0\right]\tag{18.4}$$

### 6.3 Direct Arbitrage Proofs

**Call lower bound.** Suppose $c<(F_0-K)e^{-rT}$. Borrow $c$, buy the call, and short one futures contract. The cost today is zero. At $T$:

$$\max(F_T-K,0)+(F_0-F_T)-ce^{rT}\ \ge\ (F_0-K)-ce^{rT}\ >\ 0$$

*Numerical illustration* (Question 18.6 data: $F_0=47$, $K=40$, $r=10\%$, $T=2/12$). The bound is $6.884$. If the European call traded at $6.50$, the loan would grow to $6.50e^{0.1/6}=6.609$. The option and futures together pay at least $7$, so the locked-in profit is at least $\mathbf{0.391}$ per unit.

**Put lower bound.** Suppose $p<(K-F_0)e^{-rT}$. Borrow $p$, buy the put, and go long one futures contract. At $T$:

$$\max(K-F_T,0)+(F_T-F_0)-pe^{rT}\ \ge\ (K-F_0)-pe^{rT}\ >\ 0$$

**Call upper bound.** Suppose $c>F_0e^{-rT}$. Sell the call, invest $c$, and go long one futures contract. At $T$:

$$ce^{rT}+(F_T-F_0)-\max(F_T-K,0)=ce^{rT}-F_0+\min(F_T,K)\ >\ 0$$

For an American call sold at $C>F_0$, use the same trade. If the buyer exercises at time $\tau$, you have $Ce^{r\tau}+(F_\tau-F_0)-(F_\tau-K)=Ce^{r\tau}-F_0+K>0$. If the buyer never exercises, you have $Ce^{rT}+F_T-F_0>0$.

**Put upper bound.** A put can never pay more than $K$. If $p>Ke^{-rT}$, sell it and invest the proceeds, which grow to more than $K$. For the American put, $P>K$ gives cash of at least $K$ at every possible exercise time.

**American lower bounds.** If $C<F_0-K$, buy the option and exercise at once for an instant profit. The same applies to the put. So

$$C\ge\max(F_0-K,0),\qquad P\ge\max(K-F_0,0)$$

### 6.4 Two Important Consequences

1. **Deep in-the-money European options sit just above their lower bounds.** By parity, $c-(F_0-K)e^{-rT}=p$. When the call is deep in the money, the matching put is deep out of the money and $p\approx0$.
2. **With $r>0$, the American bound exceeds the European bound**, because $F_0-K>(F_0-K)e^{-rT}$ for an in-the-money call. A deep in-the-money European futures option is therefore worth *less than its intrinsic value*. An American holder would exercise in that situation. This is true for **both calls and puts**, and it is the source of the early-exercise results in Sections 10, 11 and 13.2.

---

## 7. Section 18.6 — Drift of a Futures Price in a Risk-Neutral World

### 7.1 The Result

> **In a risk-neutral world a futures price behaves like a stock paying a dividend yield at the domestic risk-free rate $r$. Its drift is zero.**

**A first clue.** Put–call parity for a stock with yield $q$ is $c+Ke^{-rT}=p+S_0e^{-qT}$, equation (17.3). Replace $S_0$ by $F_0$ and set $q=r$, and you get (18.1).

### 7.2 Hull's Formal Proof

Let settlement dates be $0,\Delta t,2\Delta t,\dots$ Enter a long futures contract at time 0. Its value is zero. At $\Delta t$ it pays $F_{\Delta t}-F_0$. With $r$ the $\Delta t$-period rate at time 0, risk-neutral valuation gives

$$e^{-r\Delta t}\,\hat E[F_{\Delta t}-F_0]=0\quad\Longrightarrow\quad \hat E[F_{\Delta t}]=F_0$$

The same argument at each later date gives $\hat E[F_{2\Delta t}]=F_{\Delta t}$ (seen from $\Delta t$), $\hat E[F_{3\Delta t}]=F_{2\Delta t}$, and so on. By iterated expectations

$$\boxed{\hat E[F_T]=F_0\quad\text{for any }T}$$

From equation (17.7), a stock with yield $q$ has risk-neutral drift $r-q$. Zero drift means $q=r$.

**How general is this?** Very. Hull stresses that it does not depend on assumptions about interest rates or volatilities. Footnote 3 adds the precise statement: a futures price is a **martingale** in the traditional risk-neutral world, whose numeraire is the money market account. A *forward* price is a martingale in a *different* risk-neutral world, whose numeraire is a zero-coupon bond maturing at $T$. Section 13.1 develops this.

**Economic intuition.** In a risk-neutral world every *investment* earns $r$ on the money invested. A futures position requires no investment, so it must earn zero on average.

**What the result does not say.** It is not a claim that futures prices are unbiased forecasts in the *real* world. There, a futures price can drift up or down to reward risk-bearing (Chapter 5).

### 7.3 The Usual Process

$$dF=\sigma F\,dz\tag{18.5}$$

with constant $\sigma$. By Itô's lemma, $d\ln F=-\frac12\sigma^2dt+\sigma\,dz$, so

$$\ln F_T\sim\phi\left(\ln F_0-\tfrac12\sigma^2T,\ \sigma^2T\right)$$

in Hull's mean–variance notation. The martingale property ($\hat E[F_T]=F_0$) and the lognormal shape are separate statements. The first is no-arbitrage; the second is a modelling choice.

### 7.4 The Same Conclusion from the Differential Equation

Let $f(F,t)$ be the value of a derivative on the futures price, and let the real-world process be $dF=\mu F\,dt+\sigma F\,dz$. Itô's lemma gives

$$df=\left(\frac{\partial f}{\partial F}\mu F+\frac{\partial f}{\partial t}+\frac12\frac{\partial^2f}{\partial F^2}\sigma^2F^2\right)dt+\frac{\partial f}{\partial F}\sigma F\,dz$$

Form the portfolio: short one derivative, long $\partial f/\partial F$ futures contracts.

- **Its value** is $\Pi=-f$, because the futures are worth zero.
- **Its gain** over $dt$ is $-df+\frac{\partial f}{\partial F}dF=-\left(\frac{\partial f}{\partial t}+\frac12\frac{\partial^2f}{\partial F^2}\sigma^2F^2\right)dt$. Both $\mu$ and $dz$ have gone.

A riskless gain must equal $r\Pi\,dt=-rf\,dt$. Therefore

$$\boxed{\frac{\partial f}{\partial t}+\frac12\frac{\partial^2f}{\partial F^2}\sigma^2F^2=rf}\tag{18.6}$$

Compare equation (17.6) for a stock with yield $q$:

$$\frac{\partial f}{\partial t}+(r-q)S\frac{\partial f}{\partial S}+\frac12\sigma^2S^2\frac{\partial^2f}{\partial S^2}=rf$$

Setting $q=r$ removes the first-derivative term and gives (18.6). In the stock case that term is the cost of financing the hedge. A futures hedge needs no financing.

---

## 8. Section 18.7 — Black's Model for Valuing Futures Options

### 8.1 The Formulas

Replace $S_0$ by $F_0$ and set $q=r$ in equations (17.4) and (17.5):

$$\boxed{c=e^{-rT}\left[F_0N(d_1)-KN(d_2)\right]}\tag{18.7}$$

$$\boxed{p=e^{-rT}\left[KN(-d_2)-F_0N(-d_1)\right]}\tag{18.8}$$

$$d_1=\frac{\ln(F_0/K)+\sigma^2T/2}{\sigma\sqrt T},\qquad d_2=\frac{\ln(F_0/K)-\sigma^2T/2}{\sigma\sqrt T}=d_1-\sigma\sqrt T$$

where $\sigma$ is the volatility of the **futures** price. Neither $r$ nor $q$ appears in $d_1$ or $d_2$. The interest rate enters only through the discount factor.

### 8.2 Direct Derivation

Under $\mathbb Q$, $F_T=F_0\exp(-\frac12\sigma^2T+\sigma\sqrt T\,Z)$ with $Z\sim\phi(0,1)$. The call finishes in the money when $Z>-d_2$. Then

$$\hat E[\max(F_T-K,0)]=\int_{-d_2}^{\infty}F_0e^{-\frac12\sigma^2T+\sigma\sqrt Tz}\,\frac{e^{-z^2/2}}{\sqrt{2\pi}}\,dz-K\,\mathbb Q(Z>-d_2)$$

Completing the square in the first integral shifts the variable by $\sigma\sqrt T$:

$$=F_0\int_{-d_2-\sigma\sqrt T}^{\infty}\frac{e^{-y^2/2}}{\sqrt{2\pi}}\,dy-KN(d_2)=F_0N(d_1)-KN(d_2)$$

Discounting by $e^{-rT}$ gives (18.7). The put follows in the same way, or from parity.

**Interpretation**

- $N(d_2)$ is the risk-neutral probability that the call is exercised.
- $F_0N(d_1)$ is the risk-neutral expectation of $F_T$ counted only in the states where the call is exercised.
- $F_0N(d_1)-KN(d_2)$ is the *undiscounted* price. It is exactly the futures-style option price of Section 12.

### 8.3 Parity Check

$$c-p=e^{-rT}\{F_0[N(d_1)+N(-d_1)]-K[N(d_2)+N(-d_2)]\}=e^{-rT}(F_0-K)$$

This is (18.1), as it must be.

### 8.4 Which Volatility?

When the cost of carry and convenience yield are functions **only of time**, the futures price volatility equals the volatility of the underlying asset. The reason is that $F_t=S_te^{\int_t^{T^*}(\text{carry})\,du}$ is then a deterministic multiple of $S_t$, so $dF/F$ and $dS/S$ have the same random part. When carry is itself random, the two differ (Section 13.4).

### 8.5 At-the-Money Shortcut *(beyond Hull)*

If $F_0=K$ then $d_1=-d_2=\sigma\sqrt T/2$ and

$$c=p=e^{-rT}F_0\left[2N\left(\tfrac{\sigma\sqrt T}{2}\right)-1\right]\approx e^{-rT}F_0\,\sigma\sqrt{\frac{T}{2\pi}}\approx0.4\,e^{-rT}F_0\,\sigma\sqrt T$$

This gives a one-line implied volatility estimate, used in Question 18.22.

### 8.6 Example 18.6 — A European Commodity Futures Put

$F_0=20$, $K=20$, $r=0.09$, $T=4/12$, $\sigma=0.25$. Since $\ln(F_0/K)=0$:

$$d_1=\frac{\sigma\sqrt T}{2}=0.07217,\qquad d_2=-0.07217$$

Hull prints $0.07216$; the exact value is $0.0721688$.

$$N(-d_1)=0.4712,\qquad N(-d_2)=0.5288$$

$$p=e^{-0.09\times4/12}(20\times0.5288-20\times0.4712)=0.97045\times1.1507=\mathbf{\$1.12}$$

At full precision $p=1.1166$. The call is worth the same because the option is at the money (Question 18.13). The shortcut gives $0.97045\times20\times0.25\times\sqrt{0.3333/6.2832}=1.118$.

---

## 9. Section 18.8 — Using Black's Model Instead of Black–Scholes–Merton

### 9.1 The Idea

European futures options and spot options are equivalent when the contracts mature together (Section 4.1). So equations (18.7) and (18.8) price a European option **on the spot price**, provided $F_0$ is the futures price for a contract maturing at the same time as the option.

### 9.2 Example 18.7 — A European Call on Spot Gold

Six-month call on spot gold: $K=1{,}200$, six-month futures price $F_0=1{,}240$, $r=5\%$, futures volatility 20%.

$$d_1=\frac{\ln(1{,}240/1{,}200)+0.2^2\times0.5/2}{0.2\sqrt{0.5}}=0.3026,\qquad d_2=\frac{\ln(1{,}240/1{,}200)-0.2^2\times0.5/2}{0.2\sqrt{0.5}}=0.1611$$

$N(d_1)=0.61889$, $N(d_2)=0.56401$, $e^{-0.025}=0.97531$, so

$$c=0.97531\,(1{,}240\times0.61889-1{,}200\times0.56401)=\mathbf{\$88.37}$$

We never needed the spot price of gold, its lease rate or its storage cost.

*Check by parity:* the put is $\$49.36$, and $88.37-49.36=39.01=40e^{-0.025}$. ✓

### 9.3 Exact Equivalence with Black–Scholes–Merton

With deterministic rates, $F_0=S_0e^{(r-q)T}$. Substitute into (18.7):

$$e^{-rT}F_0N(d_1)=S_0e^{-qT}N(d_1),\qquad \ln\frac{F_0}{K}+\frac{\sigma^2T}{2}=\ln\frac{S_0}{K}+\left(r-q+\frac{\sigma^2}{2}\right)T$$

These are exactly the terms of the Merton formula (17.4). The two models are the same model written in different variables.

| Underlying | Forward price | What $F_0$ saves you from estimating | Hull reference |
|---|---|---|---|
| Stock index | $F_0=S_0e^{(r-q)T}$ | Dividends | (17.8), (17.9) |
| Currency | $F_0=S_0e^{(r-r_f)T}$ | Foreign risk-free rate $r_f$ | (17.13), (17.14) |
| Asset with known income | $F_0=(S_0-I)e^{rT}$ | Present value of income $I$ | Chapter 5 |
| Consumption commodity | $F_0=S_0e^{(r+u-y)T}$ | Storage $u$ and convenience yield $y$ | Chapter 5 |

The third row is also the logic behind Black's model for European **bond options**, where $F_0$ is the forward bond price (Chapter 29). The volatility there is that of the forward bond price.

### 9.4 Why Practitioners Prefer It

1. **Fairly general.** The asset can be an investment or consumption asset, with or without income.
2. **No income or convenience yield estimate is needed.** The futures or forward price already includes the market's estimate. Hull calls this the *big advantage*. Convenience yield is not directly observable, while $F_0$ is.
3. **It survives stochastic interest rates.** Traders often set $F_0$ equal to the *forward* price. With deterministic rates, forward and futures prices are equal, so this is valid. With stochastic rates it is *still* valid to use the forward price, **provided $r$ is the risk-free rate for maturity $T$**. Section 13.1 proves this.
4. **The forward is the natural hedge.** Quoting off the forward separates the price into a hedgeable part and a volatility part.

**When no forward is quoted.** For indices, Hull (Section 17.4) uses put–call parity on actively traded options to *imply* the forward price:

$$F_0=K+(c-p)e^{rT}$$

He then interpolates between maturities. The same approach works for many other assets.

> **Scope warning:** the equivalence is for *European* options. It fails for American options (Section 11).

---

## 10. Section 18.9 — Valuation Using Binomial Trees

### 10.1 Numerical Example (Figure 18.1)

The futures price is 30. In one month it will be 33 or 28. Value a one-month call with $K=29$; $r=6\%$. The key difference from a stock is that **entering a futures contract costs nothing up front**.

```
                 F = 33    option pays 4    long futures worth +3
        30  <
                 F = 28    option pays 0    long futures worth -2
```

**Riskless portfolio:** short one call, long $\Delta$ futures.

$$3\Delta-4=-2\Delta\quad\Longrightarrow\quad\Delta=0.8$$

The portfolio is worth $3\times0.8-4=-1.6$ in both states. Its value today is $-1.6e^{-0.06/12}=-1.592$. The futures are worth zero today, so the option is worth $\mathbf{1.592}$.

Hull's footnote 6 notes an approximation: the gain on the futures is realized day by day, not at $T$. The approximation improves as the time step shrinks.

### 10.2 The General Formula (Figure 18.2)

```
                 F0*u ,  fu
     F0 , f  <
                 F0*d ,  fd
```

The riskless hedge is

$$\Delta=\frac{f_u-f_d}{F_0u-F_0d}$$

The portfolio is worth $(F_0u-F_0)\Delta-f_u$ at $T$ for certain. Today it is worth $-f$. Therefore

$$-f=\left[(F_0u-F_0)\Delta-f_u\right]e^{-rT}$$

Substitute $\Delta$. Since $(F_0u-F_0)\Delta=\frac{u-1}{u-d}(f_u-f_d)$,

$$f=e^{-rT}\left[f_u-\frac{u-1}{u-d}(f_u-f_d)\right]=e^{-rT}\left[\frac{1-d}{u-d}f_u+\frac{u-1}{u-d}f_d\right]$$

$$\boxed{f=e^{-rT}[pf_u+(1-p)f_d]}\tag{18.9}$$

$$\boxed{p=\frac{1-d}{u-d}}\tag{18.10}$$

**Link to Chapter 13.** The general tree has $p=(a-d)/(u-d)$ with $a=e^{(r-q)\Delta t}$. Here $q=r$, so $a=1$. Also $pu+(1-p)d=1$, so the expected futures price does not change. That is zero drift on a tree.

**Check on the example.** $u=1.1$, $d=0.9333$, $f_u=4$, $f_d=0$:

$$p=\frac{1-0.9333}{1.1-0.9333}=0.4,\qquad f=e^{-0.06/12}(0.4\times4+0.6\times0)=\mathbf{1.592}\ ✓$$

> **Common mistake:** setting $a=1$ removes the drift, *not* the discounting. You still multiply by $e^{-r\Delta t}$ at every step.

### 10.3 Multistep Trees

For an $n$-step tree with $\Delta t=T/n$:

$$u=e^{\sigma\sqrt{\Delta t}},\qquad d=\frac1u,\qquad p=\frac{1-d}{u-d}$$

At each node of an American option, take

$$f=\max\left(\text{intrinsic value},\ e^{-r\Delta t}[pf_u+(1-p)f_d]\right)$$

Hull's Figures 18.1 and 18.2 are the one-step diagrams above. His multistep futures examples are Example 13.3 (Chapter 13) and Example 21.3 (Chapter 21). To see American exercise at work here, use the data of Questions 18.8 and 18.9.

### 10.4 A Two-Step American Call *and* Put

$F_0=K=60$, $\sigma=30\%$, $r=8\%$, $T=0.5$, $\Delta t=0.25$.

$$u=e^{0.3\sqrt{0.25}}=1.16183,\quad d=0.86071,\quad p=\frac{1-0.86071}{1.16183-0.86071}=0.46257,\quad e^{-r\Delta t}=0.98020$$

```
FUTURES PRICES                 AMERICAN CALL                  AMERICAN PUT

              80.9915                       20.9915                         0
      69.7101                       9.7101*                         0
60            60.0000        4.4026         0              4.4026           0
      51.6425                       0                               8.3575*
              44.4491                       0                               15.5509

                         * = early exercise is optimal
```

| Node | Continuation value | Intrinsic value | Decision |
|---|---:|---:|---|
| Call, up node ($F=69.7101$) | $0.98020\times0.46257\times20.9915=9.5178$ | $9.7101$ | **Exercise** |
| Put, down node ($F=51.6425$) | $0.98020\times0.53743\times15.5509=8.1920$ | $8.3575$ | **Exercise** |

| | European | American | Early-exercise premium |
|---|---:|---:|---:|
| Call | 4.3155 | 4.4026 | 0.0871 |
| Put | 4.3155 | 4.4026 | 0.0871 |

The call and put premiums are identical. That is not an accident: see the symmetry in Section 13.2.

### 10.5 Why *Both* Calls and Puts Can Be Exercised Early

At the up node the option is certain to finish in or at the money on this tree. Its holder will receive an expected $F-K=9.7101$, but *three months from now*. Exercising delivers $9.7101$ *now*. Waiting only loses interest:

$$9.7101\times(1-0.98020)=0.1923=9.7101-9.5178$$

The put at the down node is the mirror image. Contrast this with a non-dividend-paying stock:

| Effect of early exercise | Stock call ($q=0$) | Stock put | Futures call | Futures put |
|---|---|---|---|---|
| Interest | **Lost** on $K$ paid | Gained on $K$ received | Gained on $F-K$ | Gained on $K-F$ |
| Insurance value | Lost | Lost | Lost | Lost |
| Early exercise possible? | **Never optimal** | Yes | **Yes** | **Yes** |

---

## 11. Section 18.10 — American Futures Options vs. American Spot Options

### 11.1 American vs. European Futures Options

If $r>0$ there is always some chance that early exercise will be optimal. American futures options are therefore worth **more** than European ones.

### 11.2 American Futures vs. American Spot Options

For *European* options with a common maturity, futures and spot options are equal. For *American* options this is **not generally true**, because before maturity $F_t\ne S_t$. Early exercise therefore produces different payoffs. Hull's footnote 7 defines the "corresponding" spot option as the one with the same strike and expiration date.

| Market | Futures vs. spot before maturity | American **call** | American **put** |
|---|---|---|---|
| **Normal** (contango) | $F_t>S_t$ | Futures call **>** spot call | Futures put **<** spot put |
| **Inverted** (backwardation) | $F_t<S_t$ | Futures call **<** spot call | Futures put **>** spot put |

**Proof for the normal-market call** *(a compact version of Hull's argument)*. Whatever exercise rule the spot holder uses, the futures holder can copy it. At any exercise time before maturity the futures holder collects $F_\tau-K>S_\tau-K$. At maturity the two collect the same amount. So the futures call is worth at least as much. It is worth strictly more when there is a chance that early exercise is used. The other three cases follow in the same way.

These differences also hold when the futures contract **expires later** than the option. In fact, the later it expires, the greater the differences tend to be.

### 11.3 Numerical Evidence *(beyond Hull)*

$S_0=K=100$, $r=5\%$, $\sigma=25\%$, option life $T=0.5$, trees with 2,000 steps. "$T^*=1$" means the futures matures six months after the option.

| Market | $F_0$ ($T^*=0.5$) | $F_0$ ($T^*=1$) | Spot call | Futures call ($T^*=0.5$) | Futures call ($T^*=1$) |
|---|---:|---:|---:|---:|---:|
| Contango ($q=1\%$) | 102.02 | 104.08 | 7.967 | 8.010 | 9.232 |
| Flat ($q=5\%$) | 100.00 | 100.00 | 6.902 | 6.902 | 6.902 |
| Backwardation ($q=9\%$) | 98.02 | 96.08 | 6.105 | 5.905 | 5.015 |

| Market | Spot put | Futures put ($T^*=0.5$) | Futures put ($T^*=1$) |
|---|---:|---:|---:|
| Contango ($q=1\%$) | 6.184 | 6.024 | 5.220 |
| Flat ($q=5\%$) | 6.902 | 6.902 | 6.902 |
| Backwardation ($q=9\%$) | 7.809 | 7.851 | 8.870 |

Every inequality in Section 11.2 is confirmed, and every gap widens when the futures matures later. In the flat case $F_t=S_t$ at all times, so all three options coincide.

---

## 12. Section 18.11 — Futures-Style Options

### 12.1 What They Are

A **futures-style option** is a *futures contract on the payoff from an option*. Some exchanges trade them, particularly in Europe.

| | Conventional (premium-paid) option | Futures-style option |
|---|---|---|
| At trade date | Buyer pays the premium, seller receives it | No premium; **both sides post margin** |
| During its life | Buyer has no further payments | Daily settlement of changes in the option's futures price |
| At maturity | Payoff is received | Final settlement price = option payoff |
| Quoted number | Present value | Futures price of the payoff |

As Hull puts it, a futures contract is a bet on what an asset price will be, and a futures-style option is a bet on what an option *payoff* will be.

**Cash flows.** Suppose you buy at a quote of 5.00, daily settlements are 5.40, 4.90 and 6.10, and the final payoff is 6.10. Your cash flows are $+0.40$, $-0.50$ and $+1.20$. The total is $6.10-5.00=1.10$: payoff minus the original quote, with no premium ever paid up front.

### 12.2 Pricing

If interest rates are constant, the futures price of the option payoff equals its forward price. By Chapter 5, that is the current option price compounded forward at the risk-free rate, $e^{rT}\times$ (option price). Multiplying (18.7) and (18.8) by $e^{rT}$ cancels the discounting:

$$\boxed{c_{\text{fut-style}}=F_0N(d_1)-KN(d_2)},\qquad\boxed{p_{\text{fut-style}}=KN(-d_2)-F_0N(-d_1)}$$

- The formulas **do not depend on the level of interest rates**.
- They hold for a futures-style option on a futures contract ($F_0$ is that contract's price) and for one on a spot asset ($F_0$ is the futures price for a contract maturing with the option).

**Numerical illustration** (Example 18.7 data)

| | Conventional | Futures-style | Ratio |
|---|---:|---:|---:|
| Call | 88.37 | 90.61 | $e^{0.025}=1.0253$ |
| Put | 49.36 | 50.61 | $1.0253$ |

### 12.3 Put–Call Parity

Multiply (18.1) by $e^{rT}$:

$$\boxed{p+F_0=c+K}$$

*Check:* $50.61+1{,}240=1{,}290.61=90.61+1{,}200$. ✓

### 12.4 No Early Exercise

An American futures-style option can be exercised early, with immediate final settlement at intrinsic value. It is **never optimal**, because the option's futures price always exceeds its intrinsic value.

*Proof.* With $F$ a martingale and the payoff convex, Jensen's inequality gives

$$\hat E_t[\max(F_T-K,0)]\ \ge\ \max(\hat E_t[F_T]-K,0)=\max(F_t-K,0)$$

The inequality is strict while there is uncertainty about whether the option will finish in the money. The same holds for the put. So an American futures-style option can be valued as if it were European.

**Intuition.** Early exercise of a conventional futures option gains interest on $|F-K|$. A futures-style holder has already received the option's gains through daily settlement, so there is no interest left to gain, only insurance value to lose.

| | Conventional | Futures-style |
|---|---|---|
| Discounting in formula | $e^{-rT}$ | None |
| Early exercise when $r>0$ | Possible for calls *and* puts | Never |
| American = European? | No | **Yes** |

---

## 13. Advanced Extensions

*Everything in this section goes beyond Hull's Chapter 18.*

### 13.1 Zero Drift Under $\mathbb Q$, and Black's Formula Under $\mathbb Q^T$

#### (a) The futures price is a $\mathbb Q$-martingale

**Constant $r$: a direct replication proof.** Start with zero wealth. At each time $t$ hold $e^{-r(T-t)}$ long futures and keep all settlement gains in the bank account. Section 5.3 showed that this self-financing strategy ends with exactly $F_T-F_0$. It cost nothing, so its risk-neutral value is zero:

$$e^{-rT}\,\mathbb E^{\mathbb Q}[F_T-F_0]=0\quad\Longrightarrow\quad\mathbb E^{\mathbb Q}[F_T]=F_0$$

Starting the strategy at $t$ gives $\mathbb E_t^{\mathbb Q}[F_T]=F_t$.

**Stochastic $r$: the general proof.** Let $B_t=\exp\left(\int_0^tr_u\,du\right)$. Hold $\theta_t$ futures and keep all wealth $V_t$ in the bank account:

$$dV=rV\,dt+\theta\,dF\quad\Longrightarrow\quad d\left(\frac VB\right)=\frac{\theta}{B}\,dF$$

Under $\mathbb Q$ the discounted value of every self-financing strategy is a martingale. Choose $\theta=B$ and the right-hand side is just $dF$. So $F$ is a martingale (given the usual integrability conditions). Constant rates were **not** needed: continuous settlement does the work.

#### (b) The forward price is a $\mathbb Q^{T^*}$-martingale

Let $P(t,T^*)$ be the price of a zero-coupon bond paying 1 at $T^*$. The forward price of $S$ for $T^*$ on an asset with no income is

$$F^{\text{for}}(t,T^*)=\frac{S_t}{P(t,T^*)}$$

This is a traded asset divided by the numeraire $P(\cdot,T^*)$. Under the measure $\mathbb Q^{T^*}$ associated with that numeraire, any such ratio is a martingale. (With income, replace $S_t$ by the value of the prepaid forward.)

#### (c) Black's formula with stochastic rates

Take a European option on the spot price, maturing at $T$. Use the forward price for the *same* date, $T^*=T$, so that $F^{\text{for}}(T,T)=S_T$. Change numeraire to $P(\cdot,T)$:

$$c=P(0,T)\,\mathbb E^{T}\left[\max(F^{\text{for}}(T,T)-K,0)\right]$$

The random discount factor has come outside the expectation as the *observed* bond price. If $F^{\text{for}}$ has deterministic volatility $\sigma_F(t)$, it is a lognormal martingale under $\mathbb Q^T$, and

$$\boxed{c=P(0,T)\left[F_0N(d_1)-KN(d_2)\right],\qquad\sigma^2T=\int_0^T\sigma_F^2(t)\,dt}$$

This is Black (1976) with $e^{-rT}=P(0,T)$, i.e. $r$ equal to the zero rate for maturity $T$. That is precisely Hull's proviso in Section 18.8. It is the engine of Chapters 28 and 29: bond options, caps and swaptions are all priced this way with different numeraires.

**Fine print on what is "exact"**

| Contract | Exact Black formula under stochastic rates? |
|---|---|
| European spot option, forward maturing at $T$ | **Yes**, discount at $P(0,T)$, use $\sigma_F$ |
| European option at $T$ to enter a *forward* maturing at $T^*>T$ | **Yes**, but use $\mathbb Q^{T^*}$ and discount at $P(0,T^*)$, because the gain $F_T-K$ is paid at $T^*$ |
| European option on a *futures* price, cash paid at $T$ | **Not exactly.** The futures price is a martingale under $\mathbb Q$, not $\mathbb Q^T$, so a convexity adjustment appears |

For short-dated options on commodities, indices and currencies the last effect is normally negligible. It matters more for long-dated contracts and for interest rate futures.

#### (d) Numerical test

A Ho–Lee short rate with a flat 4% initial curve, $S_0=100$, $K=105$, $T=5$, $\sigma_S=20\%$, absolute short-rate volatility $\sigma_r=1.5\%$, correlation $\rho=-0.3$. In this model

$$\sigma_F^2T=\sigma_S^2T+\rho\sigma_S\sigma_rT^2+\tfrac13\sigma_r^2T^3$$

| Quantity | Value |
|---|---:|
| Forward price $S_0/P(0,T)$ | 122.140 |
| Average forward volatility $\sigma_F$ | 19.333% |
| **Black with $F^{\text{for}}$, $P(0,T)$ and $\sigma_F$** | **23.875** |
| Monte Carlo under $\mathbb Q$ with random discounting (4 million antithetic paths) | 23.868 (standard error below 0.02) |
| Black using $\sigma_S=20\%$ by mistake | 24.383 |
| Futures price $\mathbb E^{\mathbb Q}[S_T]$ (closed form / simulated) | 121.911 / 121.908 |

Black's formula is right, and the *volatility input* is where the care is needed. The futures price is also below the forward price here. That is the Chapter 5 result for an asset negatively correlated with rates, partly offset by the $\sigma_r^2$ term.

### 13.2 Put–Call Symmetry and Early-Exercise Symmetry

#### (a) The theorem

Let $dF=\sigma F\,dz$ under $\mathbb Q$. Write $C(F_0,K)$ and $P(F_0,K)$ with the futures price first and the strike second. Then

$$\boxed{C(F_0,K)=P(K,F_0)}$$

A call on a futures at $F_0$ with strike $K$ equals a put on a futures at $K$ with strike $F_0$. It holds for European *and* American options.

#### (b) Proof by change of numeraire

For any exercise time $\tau\le T$, factor $F_\tau$ out of the payoff:

$$\mathbb E^{\mathbb Q}\left[e^{-r\tau}(F_\tau-K)^+\right]=\mathbb E^{\mathbb Q}\left[e^{-r\tau}\frac{F_\tau}{F_0}\left(F_0-\frac{F_0K}{F_\tau}\right)^+\right]$$

Since $F$ is a positive martingale, $F_\tau/F_0$ defines a new probability measure $\hat{\mathbb Q}$. Put $Y_t=F_0K/F_t$. Then $Y_0=K$, and by Itô's lemma and Girsanov's theorem ($d\hat z=dz-\sigma dt$ is a Wiener process under $\hat{\mathbb Q}$)

$$dY=-\sigma Y\,dz+\sigma^2Y\,dt=-\sigma Y\,d\hat z$$

So $Y$ is a driftless geometric Brownian motion with volatility $\sigma$, starting at $K$. The right-hand side is $\hat{\mathbb E}[e^{-r\tau}(F_0-Y_\tau)^+]$: a put with strike $F_0$ on a futures starting at $K$. Taking the maximum over all $\tau$ proves the theorem. $\blacksquare$

The key step is that *both* drifts are zero. For a stock, the same argument gives $C(S_0,K,r,q)=P(K,S_0,q,r)$: the roles of $r$ and $q$ swap. For futures $q=r$, so nothing changes.

**Numerical check** ($r=8\%$, $\sigma=30\%$, $T=0.5$)

| | Call, $F_0=60$, $K=50$ | Put, $F_0=50$, $K=60$ |
|---|---:|---:|
| European (Black) | 10.8107 | 10.8107 |
| American (2,000-step tree) | 10.9875 | 10.9875 |

**Corollary.** With $F_0=K$, $C=P$ for **American** futures options as well. On the Section 10.4 data the converged value of each is $4.911$, against $4.869$ for the European options.

#### (c) Symmetric exercise boundaries

Let $F_c^*(t)$ and $F_p^*(t)$ be the critical prices above and below which the call and put with strike $K$ should be exercised. Symmetry and homogeneity give

$$\boxed{F_c^*(t)\,F_p^*(t)=K^2}$$

With $K=60$, $r=8\%$, $\sigma=30\%$ and six months remaining, a 1,000-step tree gives $F_c^*=87.93$ and $F_p^*=40.94$. The product is $3{,}600=60^2$.

For a **perpetual** option the boundary is explicit. With $\beta=\frac12+\sqrt{\frac14+\frac{2r}{\sigma^2}}$:

$$F_c^*=\frac{\beta}{\beta-1}K,\qquad F_p^*=\frac{\beta-1}{\beta}K$$

Here $\beta=1.924$, $F_c^*=124.94$ and $F_p^*=28.81$.

#### (d) Why deep in-the-money options are exercised early

By parity, a European futures call is worth $c=(F-K)e^{-r(T-t)}+p$. Holding on to it is worse than taking the intrinsic value when

$$\underbrace{(F-K)\left(1-e^{-r(T-t)}\right)}_{\text{interest forfeited by waiting}}\ >\ \underbrace{p}_{\text{insurance value}}$$

As $F$ rises, the left side grows without limit while $p\to0$. So a call deep enough in the money *must* be exercised. The put condition swaps $c$ and $p$ and uses $K-F$. There is no dividend or strike-financing term to upset the balance, which is why the two cases mirror each other.

| $K=60$, $r=8\%$, $\sigma=30\%$, $T=0.5$ | European value | Intrinsic value | Loss from not exercising |
|---|---:|---:|---:|
| Call at $F=120$ | 57.650 | 60 | 2.350 |
| Put at $F=30$ | 28.825 | 30 | 1.175 |

### 13.3 Deriving Futures-Style Prices from Daily Settlement

Let $V_t^{\text{FS}}$ be the quoted price of a futures-style option with payoff $X_T$. It has two defining features:

1. Entering costs nothing, and the holder receives $dV^{\text{FS}}$ through settlement.
2. Final settlement is at the payoff: $V_T^{\text{FS}}=X_T$.

Feature 1 is all that Section 13.1(a) used about a futures price. So $V^{\text{FS}}$ is a $\mathbb Q$-martingale. With feature 2:

$$\boxed{V_t^{\text{FS}}=\mathbb E_t^{\mathbb Q}[X_T]}$$

There is no discount factor, and this holds even with stochastic rates. A conventional option is worth $V_t=\mathbb E_t^{\mathbb Q}\left[e^{-\int_t^Tr\,du}X_T\right]$. If rates are constant (or deterministic),

$$V_t^{\text{FS}}=e^{r(T-t)}V_t$$

Using $dF=\sigma F\,dz$ gives $F_0N(d_1)-KN(d_2)$ for a call.

**Consequences**

| Property | Conventional futures option | Futures-style option |
|---|---|---|
| PDE | $f_t+\frac12\sigma^2F^2f_{FF}=rf$ | $f_t+\frac12\sigma^2F^2f_{FF}=0$ |
| Rho, holding $F$ fixed | $-Tc$ | $\mathbf 0$ |
| Futures delta of a call | $e^{-rT}N(d_1)$ | $N(d_1)$ |
| Tree | $f=e^{-r\Delta t}[pf_u+(1-p)f_d]$ | $f=pf_u+(1-p)f_d$ |

*Check of "American = European":* for $F_0=60$, $K=50$, $\sigma=30\%$, $T=0.5$, a 1,000-step undiscounted tree gives $11.2524$ with and without early exercise. The closed form is $11.2519$.

> **Caveat on zero rho:** if the *spot* price is held fixed instead, a change in $r$ moves $F_0$, and through it the option quote. With stochastic rates, $V^{\text{FS}}$ also differs from $V_t/P(t,T)$ by a covariance term. See the Chen–Scott paper in Hull's footnote 8.

### 13.4 Term-Structure of Volatility: $\sigma_F$ vs. $\sigma_S$

Section 8.4 said $\sigma_F=\sigma_S$ when carry depends only on time. Two common situations break this.

#### (a) Mean reversion and convenience yield: the Samuelson effect

If the spot price is pulled back towards a long-run level at rate $\kappa$, a shock today will have partly faded by a distant delivery date. In the one-factor mean-reverting model for $\ln S$,

$$\sigma_F(t,T^*)=\sigma_Se^{-\kappa(T^*-t)}$$

Volatility **rises as the futures approaches maturity**. This is the *Samuelson effect*. Black's formula still applies, using the average variance over the option's life:

$$\bar\sigma^2=\frac1T\int_0^T\sigma_S^2e^{-2\kappa(T^*-t)}dt=\frac{\sigma_S^2}{2\kappa T}\left(e^{-2\kappa(T^*-T)}-e^{-2\kappa T^*}\right)$$

For $\sigma_S=40\%$, $\kappa=1.5$, $T=0.5$, and an at-the-money call with $F_0=K=80$, $r=5\%$:

| Futures maturity $T^*$ | Futures volatility today | Average volatility $\bar\sigma$ | Black price |
|---:|---:|---:|---:|
| 0.5 | 18.9% | 28.8% | 6.33 |
| 1.0 | 8.9% | 13.6% | 2.99 |
| 2.0 | 2.0% | 3.0% | 0.67 |
| *Spot volatility used by mistake* | | *40.0%* | *8.77* |

Using spot volatility for a futures option can be badly wrong when the spot price mean-reverts.

#### (b) Stochastic interest rates

For an asset without income, $F^{\text{for}}=S/P(t,T^*)$. If the bond has volatility $\sigma_P$ and its return has correlation $\rho_{SP}$ with the asset's return,

$$\sigma_F^2=\sigma_S^2+\sigma_P^2-2\rho_{SP}\,\sigma_S\,\sigma_P$$

For short maturities $\sigma_P$ is tiny and $\sigma_F\approx\sigma_S$. For long-dated equity or FX options it is not. The five-year example in Section 13.1(d) had $\sigma_F=19.3\%$ against $\sigma_S=20\%$, a difference of $0.51$ in price.

> **Practitioner rule:** the volatility in Black's formula always belongs to the *forward or futures price being modelled*. Implied volatilities from Black's formula are already in these terms. Historical volatilities estimated from spot data are not.

### 13.5 Greeks in Black's Model

With $\varphi(x)=e^{-x^2/2}/\sqrt{2\pi}$ and the identity $F_0\varphi(d_1)=K\varphi(d_2)$:

| Greek | Call | Put |
|---|---|---|
| Futures delta $\Delta_F$ | $e^{-rT}N(d_1)$ | $-e^{-rT}N(-d_1)$ |
| Gamma $\Gamma_F$ | $\dfrac{e^{-rT}\varphi(d_1)}{F_0\sigma\sqrt T}$ | same |
| Vega $\mathcal V$ | $e^{-rT}F_0\varphi(d_1)\sqrt T$ | same |
| Theta $\Theta$ | $-\dfrac{e^{-rT}F_0\varphi(d_1)\sigma}{2\sqrt T}+rc$ | $-\dfrac{e^{-rT}F_0\varphi(d_1)\sigma}{2\sqrt T}+rp$ |
| Rho (with $F_0$ fixed) | $-Tc$ | $-Tp$ |

**Why is rho $-Tc$?** With $F_0$ held fixed, $r$ appears only in $e^{-rT}$. Differentiating gives $-T$ times the price, for calls and puts alike. A Black–Scholes–Merton call has *positive* rho because raising $r$ with $S_0$ fixed raises the forward price. The two are consistent by the chain rule. With $F_0=S_0e^{(r-q)T}$, $\partial F_0/\partial r=TF_0$, and

$$\left.\frac{\partial c}{\partial r}\right|_{S_0}=-Tc+\Delta_FTF_0=KTe^{-rT}N(d_2)$$

**Futures delta vs. spot delta.** For a futures maturing with the option, $F_0=S_0e^{(r-q)T}$, so

$$\Delta_S=\frac{\partial c}{\partial S}=\Delta_F\,e^{(r-q)T}=e^{-qT}N(d_1)$$

| Hedge instrument | Units needed to hedge one short call |
|---|---|
| Futures contracts | $e^{-rT}N(d_1)$ |
| Forward contracts maturing at $T$ | $N(d_1)$ |
| The asset itself | $e^{-qT}N(d_1)$ |

The first two differ because a futures gain is paid immediately, while a forward gain is paid at $T$ and is worth only $e^{-rT}$ as much today.

**Numerical values** (Example 18.7 call; each checked against finite differences)

| Greek | Value | Reading |
|---|---:|---|
| $\Delta_F$ | 0.60361 | Short 0.604 futures to hedge a long call ($N(d_1)=0.61889$) |
| $\Gamma_F$ | 0.0021195 | Delta rises 0.0021 per $\$1$ rise in $F$ |
| Vega | 325.90 | $\$3.26$ per volatility point |
| Theta | $-60.76$ per year | $-\$0.166$ per calendar day |
| Rho, $F_0$ fixed | $-44.19$ | $-\$0.44$ per 1% rise in $r$ |
| Rho, $S_0$ fixed | $+330.05$ | $+\$3.30$ per 1% rise in $r$ |

**PDE check.** Equation (18.6) requires $\Theta+\frac12\sigma^2F_0^2\Gamma_F=rc$. Numerically $-60.7606+65.1793=4.4187=0.05\times88.3737$. ✓

---

## 14. Complete Worked Solutions to All Practice Questions (18.1–18.23)

### Question 18.1
**Problem:** A futures price is 50. In six months it will be 56 or 46. $r=6\%$. Value a six-month European call with $K=50$.

**Solution:** $u=56/50=1.12$, $d=46/50=0.92$, $f_u=6$, $f_d=0$.

$$p=\frac{1-0.92}{1.12-0.92}=0.4,\qquad f=e^{-0.06\times0.5}(0.4\times6+0.6\times0)=2.4e^{-0.03}=\mathbf{2.33}$$

**Check by hedging:** $\Delta=6/(56-46)=0.6$. Long 0.6 futures and short one call is worth $0.6\times6-6=-2.4$ in the up state and $0.6\times(-4)=-2.4$ in the down state. Its present value is $-2.33$, so the call is worth $2.33$. ✓

---

### Question 18.2
**Problem:** An American futures call and its underlying futures contract expire at the same time. When is the futures option worth more than the corresponding American option on the asset?

**Solution:** When the futures price is **above the spot price** before maturity (a normal market, or contango), and there is some chance of early exercise.

- If neither option is exercised early, both pay $\max(S_T-K,0)$, since $F_T=S_T$.
- On early exercise at $\tau$, the futures option pays $F_\tau-K$ and the spot option pays $S_\tau-K$. With $F_\tau>S_\tau$ the futures option pays more.

So the American futures call is worth more in a normal market. In an inverted market ($F_t<S_t$) it is worth less.

---

### Question 18.3
**Problem:** Value a five-month European futures put with $F_0=19$, $K=20$, $r=12\%$, $\sigma=20\%$.

**Solution:** $T=5/12=0.41667$ and $\sigma\sqrt T=0.12910$.

$$d_1=\frac{\ln(19/20)+0.04\times0.41667/2}{0.12910}=-0.3328,\qquad d_2=-0.4619$$

$N(-d_1)=0.6303$, $N(-d_2)=0.6779$, $e^{-0.05}=0.95123$.

$$p=0.95123\,(20\times0.67791-19\times0.63034)=\mathbf{\$1.50}$$

---

### Question 18.4
**Problem:** You buy a put on October gold futures with $K=\$1{,}400$/oz. The contract is on 100 oz. What happens if you exercise when the October futures price is $\$1{,}380$?

**Solution:**

1. You acquire a **short** position in one October gold futures contract.
2. You receive cash of $100\times(1{,}400-F_s)$, where $F_s$ is the most recent settlement price.
3. If you close the futures position immediately at 1,380, you gain a further $100\times(F_s-1{,}380)$.

The total is $100\times(1{,}400-1{,}380)=\mathbf{\$2{,}000}$, whatever $F_s$ was. For example, if $F_s=1{,}380$, you receive $\$2{,}000$ in cash and a short futures position with zero value. If you keep the position instead, you are effectively short gold at $\$1{,}400$ and must post futures margin.

---

### Question 18.5
**Problem:** You sell a call on April live cattle futures with $K=130$ cents/lb. The contract is on 40,000 lb. What happens if it is exercised when the futures price is 135 cents?

**Solution:** You are the writer, so you are on the losing side.

1. You acquire a **short** position in one April live cattle futures contract.
2. You pay cash of $40{,}000\times(F_s-130)$ cents, where $F_s$ is the most recent settlement price.
3. Closing the short position at 135 costs a further $40{,}000\times(135-F_s)$ cents.

The total loss is $40{,}000\times(135-130)\text{ cents}=\mathbf{\$2{,}000}$, before counting the premium you received for selling the call.

---

### Question 18.6
**Problem:** Two-month futures call, $K=40$, $r=10\%$, $F_0=47$. Find a lower bound if the option is (a) European, (b) American.

**Solution:**

- **(a) European:** $(F_0-K)e^{-rT}=(47-40)e^{-0.1\times2/12}=\mathbf{6.88}$
- **(b) American:** $F_0-K=47-40=\mathbf{7.00}$

The American bound is higher because the 7 can be collected at once.

---

### Question 18.7
**Problem:** Four-month futures put, $K=50$, $r=10\%$, $F_0=47$. Find a lower bound if the option is (a) European, (b) American.

**Solution:**

- **(a) European:** $(K-F_0)e^{-rT}=(50-47)e^{-0.1\times4/12}=\mathbf{2.90}$
- **(b) American:** $K-F_0=50-47=\mathbf{3.00}$

---

### Question 18.8
**Problem:** $F_0=60$, $\sigma=30\%$, $r=8\%$. Use a two-step tree to value a six-month European call with $K=60$. If it were American, would early exercise ever be worthwhile?

**Solution:** $\Delta t=0.25$.

$$u=e^{0.3\sqrt{0.25}}=1.1618,\quad d=0.8607,\quad p=\frac{1-0.8607}{1.1618-0.8607}=0.4626,\quad e^{-0.02}=0.9802$$

Final futures prices are $80.99$, $60.00$ and $44.45$, so the call pays $20.99$, $0$ and $0$.

- **Up node** ($F=69.71$): $0.9802\times0.4626\times20.99=9.518$
- **Down node** ($F=51.64$): $0$
- **Root:** $0.9802\times0.4626\times9.518=\mathbf{4.32}$

**If American: yes.** At the up node, immediate exercise gives $69.71-60=9.71$, which exceeds $9.518$. The root value becomes $0.9802\times0.4626\times9.710=\mathbf{4.40}$. At the root itself exercise yields zero, so the holder waits.

*For reference:* Black's formula gives $4.87$ for the European call. Two steps are a coarse approximation.

---

### Question 18.9
**Problem:** Use the tree of Question 18.8 for a six-month European put with $K=60$. Would early exercise of an American put ever be worthwhile? Verify put–call parity.

**Solution:** Final payoffs are $0$, $0$ and $60-44.4491=15.551$, and $1-p=0.5374$.

- **Up node:** $0$
- **Down node** ($F=51.64$): $0.9802\times0.5374\times15.551=8.192$
- **Root:** $0.9802\times0.5374\times8.192=\mathbf{4.32}$

**If American: yes.** At the down node, exercise gives $60-51.64=8.358>8.192$. The root value becomes $0.9802\times0.5374\times8.358=\mathbf{4.40}$.

**Parity check (European):**

$$c+Ke^{-rT}=4.3155+60e^{-0.04}=61.9629,\qquad p+F_0e^{-rT}=4.3155+60e^{-0.04}=61.9629\ ✓$$

**American relationship (18.2):** $C-P=4.4026-4.4026=0$ lies between $60e^{-0.04}-60=-2.35$ and $60-60e^{-0.04}=+2.35$. ✓

---

### Question 18.10
**Problem:** $F_0=25$, $\sigma=30\%$, $r=10\%$. Value a nine-month European call with $K=26$.

**Solution:** $T=0.75$ and $\sigma\sqrt T=0.25981$.

$$d_1=\frac{\ln(25/26)+0.09\times0.75/2}{0.25981}=-0.0211,\qquad d_2=-0.2809$$

$N(d_1)=0.4916$, $N(d_2)=0.3894$, $e^{-0.075}=0.92774$.

$$c=0.92774\,(25\times0.49160-26\times0.38941)=\mathbf{2.01}$$

---

### Question 18.11
**Problem:** $F_0=70$, $\sigma=20\%$, $r=6\%$. Value a five-month European put with $K=65$.

**Solution:** $T=5/12$ and $\sigma\sqrt T=0.12910$.

$$d_1=\frac{\ln(70/65)+0.04\times0.41667/2}{0.12910}=0.6386,\qquad d_2=0.5095$$

$N(-d_1)=0.2615$, $N(-d_2)=0.3052$, $e^{-0.025}=0.97531$.

$$p=0.97531\,(65\times0.30521-70\times0.26155)=\mathbf{1.49}$$

---

### Question 18.12
**Problem:** The one-year futures price is 35. A one-year European call and put with $K=34$ are both priced at 2. $r=10\%$. Find an arbitrage.

**Solution:** Check parity:

$$c+Ke^{-rT}=2+34e^{-0.1}=32.76,\qquad p+F_0e^{-rT}=2+35e^{-0.1}=33.67$$

Parity requires $c-p=(35-34)e^{-0.1}=0.905$, but the market has $c-p=0$. The call is **too cheap relative to the put**.

**Trade:** buy one call, sell one put, short one futures contract. The initial cost is $2-2+0=0$.

| At maturity | $F_T>34$ | $F_T\le34$ |
|---|---|---|
| Long call | $F_T-34$ | $0$ |
| Short put | $0$ | $-(34-F_T)$ |
| Short futures | $35-F_T$ | $35-F_T$ |
| **Total** | $\mathbf{1}$ | $\mathbf{1}$ |

The trade makes a **certain profit of 1** in one year, with present value $0.905$, for no outlay. (Margin interest and daily settlement are ignored, as in Hull's proof.)

---

### Question 18.13
**Problem:** "The price of an at-the-money European futures call always equals the price of a similar at-the-money European futures put." Explain why this is true.

**Solution:** At the money means $K=F_0$. Then (18.1) gives

$$c-p=(F_0-K)e^{-rT}=0\quad\Longrightarrow\quad c=p$$

This uses only no-arbitrage. It does not need Black's model or a symmetric distribution. The payoff difference between the call and the put is the payoff on a long futures contract at $K=F_0$, and that costs nothing.

**Contrast with a stock:** for $K=S_0$ on a non-dividend-paying stock, $c-p=S_0(1-e^{-rT})>0$.

*Extension:* under Black's assumptions the statement is also true for American options (Section 13.2).

---

### Question 18.14
**Problem:** $F_0=30$, $r=5\%$. A three-month American futures call with $K=28$ is worth 4. Find bounds for the three-month American put with $K=28$.

**Solution:** From (18.2), with $e^{-0.05\times0.25}=0.98758$:

$$30e^{-0.0125}-28<4-P<30-28e^{-0.0125}$$

$$1.627<4-P<2.348$$

$$\boxed{1.65<P<2.37}$$

---

### Question 18.15
**Problem:** For American futures options with $r>0$, and assuming no difference between futures and forward contracts, show that $F_0e^{-rT}-K<C-P<F_0-Ke^{-rT}$.

**Solution:** Let $c$ and $p$ be the matching European prices, so $C\ge c$ and $P\ge p$. In each half, one portfolio holds an American option that may be exercised at some time $\tau$. The other holds a European option.

**Part 1: $F_0e^{-rT}-K<C-P$.** Compare:

- **Portfolio A:** European call + cash $K$ invested at $r$.
- **Portfolio B:** American put + cash $F_0e^{-rT}$ invested at $r$ + one long futures contract.

*If the put is exercised at $\tau<T$:*

$$B=(K-F_\tau)+(F_\tau-F_0)+F_0e^{-r(T-\tau)}=K-F_0\left(1-e^{-r(T-\tau)}\right)<K$$

$$A\ge Ke^{r\tau}\ge K$$

So $A>B$.

*If the put is held to $T$:*

$$B=\max(K-F_T,0)+(F_T-F_0)+F_0=\max(F_T,K)$$

$$A=\max(F_T-K,0)+Ke^{rT}=\max(F_T,K)+K(e^{rT}-1)$$

Again $A>B$.

A is worth more in every case, so it must be worth more today: $c+K>P+F_0e^{-rT}$. Since $C\ge c$,

$$C-P>F_0e^{-rT}-K$$

**Part 2: $C-P<F_0-Ke^{-rT}$.** Compare:

- **Portfolio C:** American call + cash $Ke^{-rT}$ invested at $r$.
- **Portfolio D:** European put + cash $F_0$ invested at $r$ + one long futures contract.

*If the call is exercised at $\tau<T$:*

$$C\text{-portfolio}=(F_\tau-K)+Ke^{-r(T-\tau)}<F_\tau$$

$$D\ge F_0e^{r\tau}+(F_\tau-F_0)\ge F_\tau$$

So $D$ is worth more.

*If the call is held to $T$:*

$$C\text{-portfolio}=\max(F_T-K,0)+K=\max(F_T,K)$$

$$D=\max(K-F_T,0)+F_0e^{rT}+F_T-F_0=\max(F_T,K)+F_0(e^{rT}-1)$$

Again $D$ is worth more.

So $C+Ke^{-rT}<p+F_0$. Since $P\ge p$,

$$C-P<F_0-Ke^{-rT}$$

Together the two parts prove (18.2). $\blacksquare$

---

### Question 18.16
**Problem:** Price a three-month European call on the spot value of silver. The three-month futures price is $\$12$, $K=\$13$, $r=4\%$, $\sigma=25\%$.

**Solution:** The futures matures with the option, so the spot option equals the futures option and Black's model applies. $T=0.25$, $\sigma\sqrt T=0.125$.

$$d_1=\frac{\ln(12/13)+0.0625\times0.25/2}{0.125}=-0.5778,\qquad d_2=-0.7028$$

$N(d_1)=0.2817$, $N(d_2)=0.2411$, $e^{-0.01}=0.99005$.

$$c=0.99005\,(12\times0.28169-13\times0.24108)=\mathbf{\$0.244}$$

---

### Question 18.17
**Problem:** In three months a corporation will have $\$5$ million to invest for 90 days at LIBOR minus 50 basis points. It wants to earn at least 6.5%. What exchange-traded option position should it take?

**Solution:**

1. **Translate the target.** A rate of LIBOR $-0.5\%\ge6.5\%$ requires LIBOR $\ge7\%$. A 7% rate corresponds to a Eurodollar futures quote of $100-7=93.00$.
2. **Choose the option.** The corporation loses if rates *fall*. Eurodollar futures prices rise when rates fall, so it should **buy calls** on Eurodollar futures with $K=93.00$, expiring in three months.
3. **Choose the number.** Each contract covers $\$1$ million for three months, or $\$25$ per basis point. The exposure is $5{,}000{,}000\times0.0001\times90/360=\$125$ per basis point, so it needs $125/25=\mathbf{5}$ contracts.

**Check with LIBOR at 6%** (futures price 94.00):

| Item | Amount |
|---|---:|
| Interest at 5.5% for 90 days: $5{,}000{,}000\times0.055\times0.25$ | $\$68{,}750$ |
| Option payoff: $5\times25\times100$ basis points | $\$12{,}500$ |
| **Total** | $\mathbf{\$81{,}250}$ |
| Target at 6.5%: $5{,}000{,}000\times0.065\times0.25$ | $\$81{,}250$ ✓ |

If LIBOR is above 7% the calls expire worthless, and the company invests at more than 6.5%.

**Caveats:** the option premium reduces the return actually achieved. The option payoff arrives at the start of the 90 days while interest arrives at the end, which is a small effect in the company's favour. With LIBOR phased out, the same hedge would use calls on three-month SOFR futures. Because SOFR is backward-looking, the contract chosen must cover the actual 90-day investment period.

---

### Question 18.18
**Problem:** A futures price is 40. In three months it will be 35 or 45. $r=7\%$. Value a three-month European call with $K=42$.

**Solution:** $u=1.125$, $d=0.875$, $f_u=3$, $f_d=0$.

$$p=\frac{1-0.875}{1.125-0.875}=0.5,\qquad f=e^{-0.07\times0.25}(0.5\times3)=1.5e^{-0.0175}=\mathbf{1.47}$$

**Check by hedging:** $\Delta=3/10=0.3$. The portfolio is worth $0.3\times5-3=-1.5$ or $0.3\times(-5)=-1.5$. Its present value is $-1.474$. ✓

---

### Question 18.19
**Problem:** $F_0=78$, $r=3\%$. A six-month put with $K=80$ is worth 6.5. Find the value of the six-month call with $K=80$ if both are European, and the range of values if both are American.

**Solution:** $e^{-0.03\times0.5}=0.98511$.

**European:**

$$c=p+(F_0-K)e^{-rT}=6.5+(78-80)\times0.98511=\mathbf{4.53}$$

**American,** from (18.2):

$$78e^{-0.015}-80<C-6.5<78-80e^{-0.015}$$

$$-3.161<C-6.5<-0.809$$

$$\boxed{3.34<C<5.69}$$

---

### Question 18.20
**Problem:** Use a three-step tree to value an American futures put with $F_0=50$, $K=50$, $T=9$ months, $r=3\%$, $\sigma=25\%$.

**Solution:** $\Delta t=0.25$.

$$u=e^{0.25\sqrt{0.25}}=1.13315,\quad d=0.88250,\quad p=\frac{1-0.88250}{1.13315-0.88250}=0.46879,\quad e^{-0.0075}=0.99253$$

```
FUTURES PRICES                              AMERICAN PUT VALUES

                         72.7496                                    0
              64.2013                                    0
     56.6574             56.6574                1.6332              0
50            50.0000                 4.5943             3.0976
     44.1248             44.1248                7.2725              5.8752
              38.9400                                    11.0600*
                         34.3645                                    15.6355

                                      * = early exercise is optimal
```

| Step | Node $F$ | Continuation | Intrinsic | Value |
|---|---:|---:|---:|---:|
| 2 | 64.2013 | 0 | 0 | 0 |
| 2 | 50.0000 | $0.99253\times0.53121\times5.8752=3.0976$ | 0 | 3.0976 |
| 2 | 38.9400 | $0.99253(0.46879\times5.8752+0.53121\times15.6355)=10.9773$ | **11.0600** | **11.0600** |
| 1 | 56.6574 | $0.99253\times0.53121\times3.0976=1.6332$ | 0 | 1.6332 |
| 1 | 44.1248 | $0.99253(0.46879\times3.0976+0.53121\times11.0600)=7.2725$ | 5.8752 | 7.2725 |
| 0 | 50.0000 | $0.99253(0.46879\times1.6332+0.53121\times7.2725)=4.5943$ | 0 | **4.5943** |

$$P=\mathbf{4.59}$$

The European value on the same tree is $4.571$, so early exercise adds $0.023$. A 3,000-step tree gives $4.232$ for the American put, and Black's formula gives $4.214$ for the European put. Three steps overstate the price here.

---

### Question 18.21
**Problem:** On February 4, July corn calls with strikes 260, 270, 280, 290, 300 cost 26.75, 21.25, 17.25, 14.00, 11.375. Puts cost 8.50, 13.50, 19.00, 25.625, 32.625. The options mature on June 19, the July futures price is 278.25, and $r=1.1\%$. Calculate implied volatilities and comment.

**Solution:** From February 4 to June 19 is 135 days in a non-leap year, so $T=135/365=0.3699$. Hull suggests DerivaGem. The figures below solve the same equations in Python. "American" averages binomial trees with 400 and 401 steps.

| Strike | Call: European | Call: American | Put: European | Put: American |
|---:|---:|---:|---:|---:|
| 260 | 24.72% | 24.68% | 24.59% | 24.58% |
| 270 | 25.43% | 25.40% | 26.15% | 26.13% |
| 280 | 26.88% | 26.86% | 26.89% | 26.87% |
| 290 | 28.13% | 28.12% | 28.02% | 27.99% |
| 300 | 29.26% | 29.24% | 28.61% | 28.56% |

**Comments**

1. **Implied volatility rises with the strike,** from about 24.6% to about 29%. Black's model would have it constant, so the market does not believe the futures price is lognormal with constant volatility.
2. **The skew is opposite to the equity skew.** The market gives large *upward* moves more weight than the lognormal model does. That fits a crop whose price can jump when weather or supply problems strike.
3. **Calls and puts with the same strike agree closely,** as parity requires. The largest gaps are about 0.7 points, at 270 and 300. At 270, $c-p=7.75$ against a European parity value of $8.22$. This is still well inside the American band ($7.12$ to $9.35$), so it is not an arbitrage. Quotes that are not simultaneous, or bid–ask spreads, could explain it.
4. **American and European volatilities are almost identical,** because the early-exercise premium is tiny when $r$ is only 1.1%.

---

### Question 18.22
**Problem:** Find the implied volatility of soybean futures from a European put: $F_0=525$, $K=525$, $r=6\%$, $T=5$ months, $p=20$.

**Solution:** The option is at the money, so $d_1=-d_2=\sigma\sqrt T/2$ and

$$20=525e^{-0.06\times5/12}\left[2N\left(\frac{\sigma\sqrt T}{2}\right)-1\right]$$

$$2N\left(\frac{\sigma\sqrt T}{2}\right)-1=\frac{20e^{0.025}}{525}=0.03906\quad\Longrightarrow\quad N\left(\frac{\sigma\sqrt T}{2}\right)=0.51953$$

Inverting the normal distribution gives $\sigma\sqrt T/2=0.04897$. With $\sqrt T=0.64550$:

$$\sigma=\frac{2\times0.04897}{0.64550}=\mathbf{15.17\%\ \text{per annum}}$$

**Checks:** putting $\sigma=15.174\%$ into (18.8) returns $p=20.000$. Trying $\sigma=16\%$ gives $21.09$, which is too high. The shortcut of Section 8.5 gives $15.17\%$ directly.

---

### Question 18.23
**Problem:** Price a six-month European put on the spot value of an index. The six-month forward price is 1,400, $K=1{,}450$, $r=5\%$, $\sigma=15\%$.

**Solution:** The forward matures with the option, so use Black's model with $F_0=1{,}400$. No dividend yield is needed. $T=0.5$ and $\sigma\sqrt T=0.10607$.

$$d_1=\frac{\ln(1{,}400/1{,}450)+0.0225\times0.5/2}{0.10607}=-0.2778,\qquad d_2=-0.3839$$

$N(-d_1)=0.6094$, $N(-d_2)=0.6495$, $e^{-0.025}=0.97531$.

$$p=0.97531\,(1{,}450\times0.64947-1{,}400\times0.60942)=\mathbf{86.35}$$

**Parity check:** the call is $37.58$, and $37.58-86.35=-48.77=(1{,}400-1{,}450)e^{-0.025}$. ✓

---

### Answer Key at a Glance

| Q | Answer | Q | Answer |
|---|---|---|---|
| 18.1 | 2.33 | 18.13 | Parity with $K=F_0$ |
| 18.2 | When $F_t>S_t$ (normal market) | 18.14 | $1.65<P<2.37$ |
| 18.3 | 1.50 | 18.15 | Proof |
| 18.4 | Short futures; gain $\$2{,}000$ | 18.16 | 0.244 |
| 18.5 | Short futures; lose $\$2{,}000$ | 18.17 | Buy 5 calls, $K=93.00$ |
| 18.6 | 6.88; 7.00 | 18.18 | 1.47 |
| 18.7 | 2.90; 3.00 | 18.19 | 4.53; $3.34<C<5.69$ |
| 18.8 | 4.32; yes (American 4.40) | 18.20 | 4.59 |
| 18.9 | 4.32; yes (American 4.40) | 18.21 | About 24.6% rising to 29% |
| 18.10 | 2.01 | 18.22 | 15.17% |
| 18.11 | 1.49 | 18.23 | 86.35 |
| 18.12 | Buy call, sell put, short futures; profit 1 | | |

---

## 15. Mastery Checklist & Self-Test Synthesis

Before moving to **Chapter 19 (The Greek Letters)**, make sure you can do all of these without notes:

1. **Exercise mechanics:** State the cash flow and futures position for the holder *and* the writer of a call and a put, and show why the last settlement price cancels.
2. **Parity and bounds:** Prove $c+Ke^{-rT}=p+F_0e^{-rT}$ with two portfolios, explain why $F_0$ is discounted, and derive the American band.
3. **Zero drift:** Prove $\hat E[F_T]=F_0$ from the fact that a futures contract costs nothing, and explain why this means $q=r$.
4. **Black's model:** Write (18.7) and (18.8) from memory. Explain why $r$ is missing from $d_1$ and $d_2$, and why the model prices European *spot* options.
5. **Trees:** Use $p=(1-d)/(u-d)$ and remember that you still discount.
6. **Early exercise:** Explain why American futures calls and puts can *both* be exercised early, while futures-style options never are.
7. **Spot vs. futures options:** Rank American futures and spot options in normal and inverted markets, for calls and puts.
8. **Advanced:** State which measure makes futures and forward prices martingales. Use $C(F_0,K)=P(K,F_0)$. Reconcile $\rho=-Tc$ with the positive rho of a Black–Scholes–Merton call.

**Six traps to avoid**

| Trap | Correct statement |
|---|---|
| "Zero drift means no discounting." | Only futures-style options are undiscounted. |
| "The option month is the expiry month." | It is the futures *delivery* month. |
| "American calls are never exercised early." | True for non-dividend-paying stocks, false for futures. |
| "Use spot volatility in Black's formula." | Use the volatility of the futures or forward price. |
| "Futures option = spot option." | Only if European and maturing together. |
| "$N(d_1)$ is the number of futures in the hedge." | It is $e^{-rT}N(d_1)$. |
