# Part 1 — Foundations: Learning Theory and the Mathematical Bridge

*Unified from Mitchell (Ch. 1, 2, 5, 6, 7), Bishop (Ch. 1–3, App. D & E), Murphy (Ch. 1–6, 9) and Goodfellow–Bengio–Courville (Ch. 1–5).*

---

## Before we begin

Here are ten noisy dots on a page. I draw a smooth curve through them and announce what the eleventh dot will be. **Why should you believe me?**

That is the whole of this Part. It is not a rhetorical question, and the honest answer has several layers. We will find that, without assumptions, you should *not* believe me (P1.2 and P1.3 prove it). We will find that with modest assumptions you may believe me *up to a stated error, with a stated confidence* (P1.11 and P1.12 prove that too). Between those two results lies the machinery on which every later Part depends: information theory, matrix calculus, constrained optimization, estimation, Bayesian inference and decision theory.

> [!INTUITION]
> Learning is **compression plus a bet**. You replace a pile of data with a short rule, and you bet that whatever made the rule fit the past will still be at work tomorrow. Every topic in this Part is about either finding the rule, measuring the quality of the bet, or being honest about how much you could lose.

**What I assume you already know.** Basic probability (random variables, expectation, variance, Bayes' rule, the everyday distributions), multivariable calculus, and matrix algebra up to eigenvalues. I will not re-teach these. I *will* derive everything that is built from them.

**What you should be able to do at the end.** Two exit tests, both from the syllabus:

1. Derive the bias–variance decomposition for squared loss on a blank sheet.
2. Derive $m \ge \frac{1}{\epsilon}\left(\ln\lvert\mathcal H\rvert + \ln\frac{1}{\delta}\right)$ and say, in words, what each symbol costs you.

### How each module is built

Every module follows the same six steps: **Intuition → Visual mental model → Full derivation → Algorithmic recipe → Cross-book synthesis → Pitfalls & checkpoints.** If you are revising, read the callouts first. If you are learning, keep a pencil in your hand and redo each derivation before reading the next paragraph.

### Notation, and a phrasebook for the four books

Vectors are bold lowercase ($\mathbf x$), matrices bold uppercase ($\mathbf X$, one example per row), sets calligraphic ($\mathcal D$, $\mathcal H$). There are $N$ examples and $D$ features. $\log$ is the natural logarithm unless a base is written.

| Concept | This guide | Bishop | Murphy | Goodfellow et al. | Mitchell |
|---|---|---|---|---|---|
| number of examples | $N$ (and $m$ in P1.12) | $N$ | $N$ | $m$ | $n$ (Ch. 5), $m$ (Ch. 7) |
| target | $y$ | $t$ | $y$ | $y$ | $c(x)$, $d$ |
| learned function | $\hat f$, $h$ | $y(\mathbf x,\mathbf w)$ | $\hat y$, $\delta(\mathbf x)$ | $\hat f$, $f(\mathbf x;\boldsymbol\theta)$ | $h$ |
| learning rate | $\epsilon$ (P1.5), $\eta$ (P1.1) | $\eta$ | $\eta$ | $\epsilon$ | $\eta$ |
| precision (inverse variance) | $\lambda$, $\boldsymbol\Lambda$ | $\beta$, $\boldsymbol\Lambda$ | $\lambda$, $\boldsymbol\Lambda$ | $\beta$ | — |
| log-partition function | $A(\boldsymbol\eta)$ | $-\ln g(\boldsymbol\eta)$ | $A(\boldsymbol\theta)$ | $\log Z(\boldsymbol\theta)$ | — |
| sufficient statistic | $\mathbf T(x)$ | $\mathbf u(x)$ | $\boldsymbol\phi(x)$ | — | — |
| KKT multiplier for inequalities | $\mu_i$ | $\lambda$, $\mu_k$ | $\alpha_i$ | $\alpha_j$ | — |

> [!PITFALL]
> The symbol $\epsilon$ means *learning rate* in Goodfellow, *noise* in Bishop, and *tolerated true error* in PAC theory. The symbol $D$ is a *dimension* in Bishop and Murphy but a *data distribution* $\mathcal D$ in Mitchell. When a formula looks wrong, check the alphabet before you check the algebra.

### The map of this Part

| Module | Question it answers |
|---|---|
| **P1.1** What learning is | What exactly is being improved, and at what? |
| **P1.2** Concept learning & inductive bias | Why is learning impossible without assumptions? |
| **P1.3** Generalization, capacity, dimensionality | Why does fitting better sometimes predict worse? |
| **P1.4** Information theory | How do we measure surprise and mismatch? |
| **P1.5** Matrix calculus, SVD, numerics | How do we differentiate, factor and compute safely? |
| **P1.6** Constrained & functional optimization | How do we optimize with rules, or over whole functions? |
| **P1.7** MLE, MAP, full Bayes | How do data become parameters? |
| **P1.8** Exponential family | Why do so many of these formulas look alike? |
| **P1.9** Bayesian statistics & model comparison | How do we compare whole models? |
| **P1.10** Decision theory | Given beliefs, what should we *do*? |
| **P1.11** Frequentist evaluation | How good is our estimator, and our experiment? |
| **P1.12** Computational learning theory | How much data is *enough*, with proof? |

---

## P1.1 — What Learning Is

### Step 1 — Intuition

Nobody would say a calculator "learns", although it does something clever. Nobody would deny that a child learns to catch a ball, although they could never write down the equations. The difference is **change with experience, in a direction we can measure**.

Mitchell turned that into the definition the field still uses:

> [!KEY]
> A computer program is said to **learn** from experience $E$ with respect to some class of tasks $T$ and performance measure $P$, if its performance at tasks in $T$, as measured by $P$, improves with experience $E$.

The definition is deliberately demanding. If you cannot name all three letters, you do not yet have a learning problem. You have a wish.

| Problem | Task $T$ | Performance $P$ | Experience $E$ |
|---|---|---|---|
| Checkers | playing checkers | fraction of games won in a tournament | games played against itself |
| Handwriting | classifying images of words | fraction classified correctly | labelled images |
| Driving | driving on public roads by vision | distance travelled before an error (as judged by a human) | images plus recorded steering commands |
| Spam | labelling e-mail | expected cost of mistakes | messages marked by users |

Notice how much is decided by $P$. A spam filter judged on *accuracy* may quietly delete your job offer; one judged on *cost* will not. P1.10 is devoted to this point.

### Step 2 — Visual mental model

Imagine a workshop with four workers. Mitchell shows that almost any learner has this shape:

| Worker | Takes in | Gives out | In checkers |
|---|---|---|---|
| **Performance System** | a new problem, the current hypothesis $\hat V$ | a solution trace | plays one full game |
| **Critic** | the trace | training examples $\langle b, V_{train}(b)\rangle$ | says which board states were good |
| **Generalizer** | training examples | a new hypothesis $\hat V$ | adjusts the weights |
| **Experiment Generator** | the current hypothesis | a new problem to try | proposes the next starting board |

The output of the last worker feeds the first, so the workshop runs in a loop. In supervised learning from a fixed dataset, the first two and the last workers have gone home: someone else already played the games and labelled the boards. That is convenient, but remember that the loop was there. It comes back in active learning and reinforcement learning (Part 12).

### Step 3 — Full development: designing a checkers learner

We need to make four design decisions. Watch how each one *narrows* what can be learned.

**Decision 1: what experience?**

- *Direct feedback*: board states, each with the correct move. Easy to learn from, expensive to obtain.
- *Indirect feedback*: whole move sequences and the final result only. Now we face **credit assignment**: if you lost at move 60, was move 12 to blame? A game can be lost by a blunder early on even when every later move was perfect.

Two further questions matter. Who controls the examples (a teacher, the learner's own questions, or random chance)? And does the training distribution match the test distribution? A checkers program that trains only against itself may never see the positions a human champion will create.

> [!PITFALL]
> Almost every theorem in this Part assumes training and test examples come from the **same distribution, independently**. Mitchell points out in his first chapter that this is often violated in practice. When a deployed model disappoints, suspect this assumption before you suspect the optimizer.

**Decision 2: what function should be learned?** The obvious choice is $\mathit{ChooseMove}: \text{Board}\to\text{Move}$. With indirect feedback, that is painfully hard. A better choice is an *evaluation* function $V:\text{Board}\to\mathbb R$, because the program can generate all legal moves and pick the one with the best resulting board. Define:

- $V(b)=100$ if $b$ is a final board that is won, $-100$ if lost, $0$ if drawn;
- otherwise $V(b)=V(b')$, where $b'$ is the best final board reachable from $b$ with optimal play by both sides.

This definition is perfectly correct and perfectly useless. Computing it means searching to the end of the game. Mitchell calls it **nonoperational**. Learning is the search for an *operational approximation* $\hat V$.

**Decision 3: how is $\hat V$ represented?** Take six board features and a linear form:

$$\hat V(b) = w_0 + w_1x_1 + w_2x_2 + w_3x_3 + w_4x_4 + w_5x_5 + w_6x_6$$

with $x_1$ = black pieces, $x_2$ = red pieces, $x_3$ = black kings, $x_4$ = red kings, $x_5$ = black pieces threatened by red, $x_6$ = red pieces threatened by black. A whole game has become *seven numbers*. That is a huge gain in learnability and a huge loss in expressiveness. This trade is the central drama of machine learning, and P1.3 studies it.

**Decision 4: how are the weights learned?** We need training values for intermediate boards. Mitchell's simple rule is

$$V_{train}(b) \leftarrow \hat V(\mathit{Successor}(b))$$

where $\mathit{Successor}(b)$ is the next board on which it is again our turn. We are using the current guess to improve the current guess. It sounds circular, but it works reasonably because $\hat V$ tends to be more accurate near the end of the game, and accuracy flows backwards. Keep this idea: it is the seed of temporal-difference learning (Part 12).

Now choose weights minimizing the squared error $E=\sum_b \left(V_{train}(b)-\hat V(b)\right)^2$. For one example, differentiate:

$$\frac{\partial}{\partial w_i}\,\tfrac12\left(V_{train}(b)-\hat V(b)\right)^2 = -\left(V_{train}(b)-\hat V(b)\right)x_i$$

Stepping *against* the gradient gives the **LMS (least mean squares) rule**:

$$w_i \leftarrow w_i + \eta\left(V_{train}(b)-\hat V(b)\right)x_i$$

Read it aloud. If the prediction was right, change nothing. If it was too low, raise the weight of every feature that was present, *in proportion to how present it was*. A feature with $x_i=0$ is not blamed.

**Worked step.** A won final board has $x_1=3$, $x_3=1$, all other features zero, so $V_{train}=100$. Let the current weights be $w_0=0,\ w_1=1,\ w_3=3$ and take $\eta=0.01$.

- Prediction: $\hat V = 0+1\cdot3+3\cdot1 = 6$. Error: $100-6=94$.
- Update: $w_0 = 0+0.01\cdot94\cdot1=0.94$; $w_1 = 1+0.01\cdot94\cdot3 = 3.82$; $w_3 = 3+0.01\cdot94\cdot1 = 3.94$.
- New prediction: $0.94+3(3.82)+3.94 = 16.34$.

The prediction moved from 6 to 16.34. The change of $10.34$ equals $\eta\cdot\text{error}\cdot(1+x_1^2+x_3^2)=0.01\cdot94\cdot11$. One step does not finish the job, and it should not: a step that jumped straight to 100 would let a single game overrule all the others.

### Three kinds of feedback

| Setting | Data | Goal | A one-line picture |
|---|---|---|---|
| **Supervised** (predictive) | $\{(\mathbf x_n,y_n)\}$ | learn $p(y\mid\mathbf x)$ or $f:\mathbf x\mapsto y$ | an answer key exists |
| **Unsupervised** (descriptive) | $\{\mathbf x_n\}$ | learn structure in $p(\mathbf x)$ | find the seams in the cloth |
| **Reinforcement** | states, actions, delayed rewards | learn a policy maximizing long-run reward | the coach only shouts "good" or "bad", and late |

The borders are soft. Goodfellow et al. point out that the chain rule $p(\mathbf x)=\prod_i p(x_i\mid x_1,\dots,x_{i-1})$ turns one unsupervised problem into $D$ supervised ones, and that $p(y\mid\mathbf x)=p(\mathbf x,y)/\sum_{y'}p(\mathbf x,y')$ turns a supervised problem into an unsupervised one. Modern language models use the first trick at enormous scale (Part 10).

### Step 4 — Algorithmic recipe: the four-part kit

Goodfellow et al. (§5.10) give the most useful sentence for a practitioner: *nearly all* learning algorithms are a combination of

$$\text{dataset} \;+\; \text{model} \;+\; \text{cost function} \;+\; \text{optimization procedure}.$$

1. **Name $T$, $P$ and $E$.** Write them down. Check that $E$ resembles the conditions of use.
2. **Choose the model**, i.e. the family of functions you are willing to consider.
3. **Choose the cost**, usually a negative log-likelihood (P1.7), perhaps plus a regularizer.
4. **Choose the optimizer**: closed form, gradient-based, or special-purpose (as for decision trees and $k$-means, whose costs have flat regions that defeat gradients).
5. **Evaluate $P$ on data not used for steps 2–4.**

Swap one ingredient at a time and you can generate most of this guide:

| Algorithm | Model | Cost | Optimizer | Home |
|---|---|---|---|---|
| Linear regression | $\mathbf w^\top\mathbf x+b$ | squared error | normal equations | Part 2 |
| Logistic regression | $\sigma(\mathbf w^\top\mathbf x)$ | cross-entropy | Newton / gradient | Part 2 |
| SVM | $\mathbf w^\top\mathbf x+b$ | hinge + $\lVert\mathbf w\rVert^2$ | quadratic programming | Part 3 |
| PCA (first direction) | $r(\mathbf x)=\mathbf w\mathbf w^\top\mathbf x$, $\lVert\mathbf w\rVert=1$ | reconstruction error | eigendecomposition | Part 5 |
| Deep network | composed layers | cross-entropy | SGD family | Parts 7–8 |

### Step 5 — Cross-book synthesis

| Book | Its starting point | What it adds |
|---|---|---|
| Mitchell | $(T,P,E)$ and design choices | learning as **search** through a hypothesis space |
| Bishop | curve fitting with uncertainty | learning as **probability + decision** |
| Murphy | $p(y\mid\mathbf x,\mathcal D)$ | probability everywhere; **MAP versus averaging**; parametric versus non-parametric |
| Goodfellow et al. | $(T,P,E)$, then the four-part kit | **representation**: learn the features too |

They do not contradict one another. Mitchell tells you what the question is, Bishop and Murphy tell you how to be uncertain about the answer, and Goodfellow tells you how to build the machine.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Optimizing the measurable instead of the meaningful.** The training cost is almost never $P$. We minimize cross-entropy because it is smooth, while we *care* about cost-weighted errors. Always report $P$ itself.

**Check yourself.**

> [!CHECKPOINT]
> **Q.** A music app wants to "recommend good songs". Give one valid $(T,P,E)$ and name one way its training distribution will differ from its test distribution.
>
> **A.** $T$: rank songs for a user session. $P$: fraction of recommended songs played for more than 30 seconds. $E$: past sessions with plays and skips. The mismatch: past logs only contain songs that the *old* recommender chose to show, so we never learn how users would have reacted to the rest.

---

## P1.2 — Concept Learning and Inductive Bias

### Step 1 — Intuition

Your friend Aldo enjoys his favourite water sport on some days and not others. You have watched four days. What is the rule?

This toy problem is the cleanest laboratory in all of machine learning. There is no noise, no probability and no calculus. There is only a set of possible rules and a few facts. Precisely because it is so clean, it lets us *prove* something profound: **a learner that assumes nothing can conclude nothing.**

**The setup.** A *concept* is a Boolean function $c:\mathcal X\to\{0,1\}$. We see examples $\langle x,c(x)\rangle$ and look for a hypothesis $h\in\mathcal H$ with $h(x)=c(x)$ for every $x\in\mathcal X$, not only for the ones we saw.

| Day | Sky | AirTemp | Humidity | Wind | Water | Forecast | EnjoySport |
|---|---|---|---|---|---|---|---|
| 1 | Sunny | Warm | Normal | Strong | Warm | Same | **Yes** |
| 2 | Sunny | Warm | High | Strong | Warm | Same | **Yes** |
| 3 | Rainy | Cold | High | Strong | Warm | Change | **No** |
| 4 | Sunny | Warm | High | Strong | Cool | Change | **Yes** |

A hypothesis is a **conjunction** of six slots. Each slot holds a required value, a `?` (anything goes) or a `∅` (nothing is acceptable). For instance $\langle$Sunny, ?, ?, Strong, ?, ?$\rangle$ says "sunny with strong wind".

**Count before you search.** Sky has 3 values and the other five attributes have 2.

- Distinct days: $3\cdot2^5 = 96$.
- *Syntactically* distinct hypotheses: $5\cdot4^5=5120$ (each slot may also be `?` or `∅`).
- *Semantically* distinct: any `∅` makes the hypothesis reject everything, so all of those are one hypothesis. That leaves $1+4\cdot3^5 = 973$.
- All possible concepts on 96 days: $2^{96}\approx 7.9\times10^{28}$.

So our language can express 973 concepts out of about $10^{28}$. We made an enormous assumption before seeing a single day. Hold that thought.

> [!KEY]
> **The inductive learning hypothesis.** Any hypothesis found to approximate the target function well over a *sufficiently large* set of training examples will also approximate it well over other, unobserved examples. This is an assumption, not a theorem. P1.12 will tell us exactly when, and how strongly, it can be justified.

### Step 2 — Visual mental model: the general-to-specific ladder

Say $h_j$ is **more general than or equal to** $h_k$, written $h_j\ge_g h_k$, when

$$(\forall x\in\mathcal X)\;\left[h_k(x)=1 \Rightarrow h_j(x)=1\right].$$

This is a statement about *sets of accepted days*, not about training data. It is a partial order: two hypotheses may be incomparable, as $\langle$Sunny,?,?,?,?,?$\rangle$ and $\langle$?,Warm,?,?,?,?$\rangle$ are.

Picture a building. On the roof is $\langle ?,?,?,?,?,?\rangle$, which accepts everything. In the basement is $\langle\emptyset,\dots,\emptyset\rangle$, which accepts nothing. **Positive examples push the floor up**, because the rule must grow to accept them. **Negative examples push the ceiling down**, because the rule must shrink to reject them. Whatever is left between floor and ceiling is what the data still permit. That set is called the **version space**:

$$VS_{\mathcal H,\mathcal D} = \{h\in\mathcal H \mid h(x)=c(x)\ \text{for all}\ \langle x,c(x)\rangle\in\mathcal D\}.$$

### Step 3 — Full development

#### Find-S: only the floor

1. Start with $h=\langle\emptyset,\emptyset,\emptyset,\emptyset,\emptyset,\emptyset\rangle$.
2. For each **positive** example, replace every slot that conflicts with it by the next more general constraint that is satisfied.
3. Ignore negative examples.

Trace: after day 1, $h$ is day 1 itself. Day 2 differs in Humidity, giving $\langle$Sunny, Warm, ?, Strong, Warm, Same$\rangle$. Day 3 is negative and is ignored. Day 4 differs in Water and Forecast, giving $\langle$Sunny, Warm, ?, Strong, ?, ?$\rangle$.

*Why is it safe to ignore negatives?* Suppose the target $c$ is in $\mathcal H$ and the data are clean. The hypothesis $h$ is the most specific one covering the positives, and $c$ also covers them, so $c\ge_g h$. Since $c$ rejects every negative, and $h$ accepts only a subset of what $c$ accepts, $h$ rejects them too. $\blacksquare$

But Find-S has four weaknesses. It does not tell you whether other hypotheses also fit. It has no reason to prefer the most specific one. It cannot detect inconsistent data. And in richer languages there may be several maximally specific hypotheses.

#### Candidate-Elimination: floor *and* ceiling

We keep two boundary sets: $S$ (the maximally specific members of the version space) and $G$ (the maximally general ones). The next theorem explains why two boundaries are enough.

> [!MATH]
> **Version space representation theorem.** For every $\mathcal X,\mathcal H,c,\mathcal D$ for which $S$ and $G$ are well defined,
>
> $$ VS_{\mathcal H,\mathcal D}=\{h\in\mathcal H \mid (\exists s\in S)(\exists g\in G)\; g\ge_g h\ge_g s\}. $$
>
> **Proof, right-hand side is inside $VS$.** Let $g\ge_g h\ge_g s$. Every positive example is accepted by $s$, hence by $h$. Every negative example is rejected by $g$, hence by $h$. So $h$ is consistent with $\mathcal D$.
>
> **Proof, $VS$ is inside the right-hand side.** Let $h$ be consistent. If $h\in S$, take $s=h$. If not, some consistent hypothesis is strictly more specific than $h$; replace $h$ by it and repeat. In a finite space this descent stops at a member of $S$. Climbing in the same way reaches a member of $G$. $\blacksquare$

**The algorithm.** Start with $S=\{\langle\emptyset,\dots\rangle\}$ and $G=\{\langle?,\dots\rangle\}$.

- **On a positive example $d$:** delete from $G$ every hypothesis that rejects $d$. For each $s\in S$ that rejects $d$, replace it by its *minimal generalizations* that accept $d$ and are still below some member of $G$. Remove from $S$ anything more general than another member of $S$.
- **On a negative example $d$:** delete from $S$ every hypothesis that accepts $d$. For each $g\in G$ that accepts $d$, replace it by its *minimal specializations* that reject $d$ and are still above some member of $S$. Remove from $G$ anything less general than another member of $G$.

**Full EnjoySport trace.** Do this once by hand and you will never forget it.

**Start.** $S_0=\{\langle\emptyset,\emptyset,\emptyset,\emptyset,\emptyset,\emptyset\rangle\}$, $G_0=\{\langle?,?,?,?,?,?\rangle\}$.

**Day 1 (+).** $G$ accepts it, so the ceiling stays. The floor must rise to $S_1=\{\langle$Sunny, Warm, Normal, Strong, Warm, Same$\rangle\}$.

**Day 2 (+).** Humidity is now High. The minimal generalization is $S_2=\{\langle$Sunny, Warm, ?, Strong, Warm, Same$\rangle\}$. The ceiling stays.

**Day 3 (−): (Rainy, Cold, High, Strong, Warm, Change).** $S_2$ already rejects it, so $S_3=S_2$. But $G$ accepts it, so the ceiling must come down. Which *single* constraint rejects day 3 while still lying above $S_2$? Go slot by slot:

| Slot | Constraint that rejects day 3 | Above $S_2$? | Keep? |
|---|---|---|---|
| Sky | Sunny (or Cloudy) | Sunny yes; Cloudy no, since $S_2$ requires Sunny | **Sunny** |
| AirTemp | Warm | yes | **Warm** |
| Humidity | Normal | no: $S_2$ has `?` because day 2 was High and positive | – |
| Wind | Light | no: $S_2$ requires Strong | – |
| Water | Cool | no: $S_2$ requires Warm | – |
| Forecast | Same | yes | **Same** |

So $G_3=\{\langle$Sunny,?,?,?,?,?$\rangle,\ \langle$?,Warm,?,?,?,?$\rangle,\ \langle$?,?,?,?,?,Same$\rangle\}$. See how the *positive* examples, remembered through $S$, limited what the *negative* example could do.

**Day 4 (+): (Sunny, Warm, High, Strong, Cool, Change).** The hypothesis $\langle$?,?,?,?,?,Same$\rangle$ rejects this positive day, so it must go: no specialization could ever rescue it. The floor rises on Water and Forecast:

- $S_4=\{\langle$Sunny, Warm, ?, Strong, ?, ?$\rangle\}$
- $G_4=\{\langle$Sunny,?,?,?,?,?$\rangle,\ \langle$?,Warm,?,?,?,?$\rangle\}$

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "rankSpacing": 18, "padding": 6}}}%%
flowchart TD
    G0["G0 : ( ?, ?, ?, ?, ?, ? )<br/>ceiling accepts everything"]
    G3["G3 : ( Sunny, ?, ?, ?, ?, ? )<br/>( ?, Warm, ?, ?, ?, ? )<br/>( ?, ?, ?, ?, ?, Same )"]
    G4["G4 : ( Sunny, ?, ?, ?, ?, ? )<br/>( ?, Warm, ?, ?, ?, ? )"]
    MID["Between the boundaries<br/>( Sunny, ?, ?, Strong, ?, ? )<br/>( Sunny, Warm, ?, ?, ?, ? )<br/>( ?, Warm, ?, Strong, ?, ? )"]
    S4["S4 : ( Sunny, Warm, ?, Strong, ?, ? )"]
    S2["S2 = S3 : ( Sunny, Warm, ?, Strong, Warm, Same )"]
    S1["S1 : ( Sunny, Warm, Normal, Strong, Warm, Same )"]
    S0["S0 : ( none, none, none, none, none, none )<br/>floor accepts nothing"]
    G0 -->|"Day 3 is negative: ceiling drops"| G3
    G3 -->|"Day 4 is positive: Same is removed"| G4
    G4 --- MID
    MID --- S4
    S4 ---|"Day 4 is positive: floor rises from S3 to S4"| S2
    S2 ---|"Day 2 is positive: floor rises from S1 to S2"| S1
    S1 ---|"Day 1 is positive: floor rises from S0 to S1"| S0
```

*The version space after four days; read it from both ends towards the middle. Positive days lift the floor $S$; the negative day lowers the ceiling $G$. Six hypotheses survive: one in $S_4$, two in $G_4$, three in between.*

**Using a version space that has not converged.** Six rules survive. Let them vote on new days:

| New day | Votes (+/−) | What we may say |
|---|---|---|
| A: Sunny, Warm, Normal, Strong, Cool, Change | 6 / 0 | certainly positive (it satisfies $S$) |
| B: Rainy, Cold, Normal, Light, Warm, Same | 0 / 6 | certainly negative (every $g\in G$ rejects it) |
| C: Sunny, Warm, Normal, Light, Warm, Same | 3 / 3 | no idea, so **this is the best question to ask** |
| D: Sunny, Cold, Normal, Strong, Warm, Same | 2 / 4 | leaning negative, with no guarantee |

For days A and B we need not even list the six members. Checking the boundaries is enough. Day C illustrates active learning: a question that splits the version space in half removes half of it whatever the answer, so in the ideal case about $\lceil\log_2\lvert VS\rvert\rceil$ well-chosen questions suffice.

> [!TEACHER NOTE]
> What if the version space becomes *empty*? Then no conjunction fits. Either a label is wrong, or the true concept is outside $\mathcal H$. Suppose Aldo enjoys the sport on Sunny **or** Cloudy days but not on Rainy days, all else equal. The two positive days force Sky to `?`, which then accepts the Rainy day. The conjunctive language simply cannot say "or".

#### The futility of bias-free learning

The natural reaction is: "Then use a language that can express *everything*!" Let $\mathcal H$ be the full power set of $\mathcal X$, all $2^{96}$ concepts. Now the target is certainly inside. Here is what happens.

> [!MATH]
> **Theorem (an unbiased learner cannot generalize).** Let $\mathcal H$ contain every Boolean function on a finite $\mathcal X$. For any noise-free data $\mathcal D$ and any **unseen** instance $x$, exactly half of the hypotheses in $VS_{\mathcal H,\mathcal D}$ label $x$ positive and half label it negative.
>
> **Proof.** Take any $h\in VS$ and define $h'$ to agree with $h$ everywhere except at $x$, where $h'(x)=1-h(x)$. Since $x$ is not in $\mathcal D$, $h'$ is just as consistent with $\mathcal D$ as $h$. Since $\mathcal H$ contains every function, $h'\in\mathcal H$, so $h'\in VS$. The map $h\mapsto h'$ is its own inverse, so it pairs the members of $VS$ perfectly, and each pair casts one vote each way. $\blacksquare$

The vote on every unseen day is an exact tie, forever, until you have seen all 96 days. The learner has become a photocopier.

> [!KEY]
> **A learner that makes no prior assumptions about the identity of the target concept has no rational basis for classifying any unseen instance.** Generalization does not come from data alone. It comes from data *plus bias*.

#### Defining inductive bias precisely

"Bias" here is not a flaw. It is the set of extra premises that would turn the learner's inductive leaps into logical deductions. Let $L(x_i,\mathcal D_c)$ be the label that learner $L$ gives $x_i$ after training on $\mathcal D_c$. The **inductive bias** of $L$ is any minimal set of assertions $B$ such that for every target $c$ and corresponding data $\mathcal D_c$,

$$(\forall x_i\in\mathcal X)\;\left[(B\wedge\mathcal D_c\wedge x_i)\vdash L(x_i,\mathcal D_c)\right],$$

where $\vdash$ means "logically entails". This lets us rank learners by how much they assume:

| Learner | Rule for a new $x$ | Inductive bias |
|---|---|---|
| Rote learner | look it up; otherwise refuse | none, and no generalization |
| Candidate-Elimination | answer only if the version space is unanimous | "the target $c$ is in $\mathcal H$" |
| Find-S | answer with the most specific consistent $h$ | "$c\in\mathcal H$, **and** everything is negative unless its opposite is entailed" |

*Why is "$c\in\mathcal H$" exactly the bias of Candidate-Elimination?* If $c\in\mathcal H$, then $c$ is in the version space because it is consistent with its own data. If the version space is unanimous on $x$, then $c(x)$ equals that unanimous label. The classification therefore follows *deductively*.

The stronger the bias, the more unseen cases the learner dares to answer, and the more it depends on the bias being true.

### Step 4 — Algorithmic recipe

1. Write down the instance space and the hypothesis language. **Count both.** Compare $\lvert\mathcal H\rvert$ with $2^{\lvert\mathcal X\rvert}$; the gap is your bias.
2. Initialize $S$ and $G$ to the bottom and the top.
3. For each example, apply the positive or the negative rule above. Prune non-minimal and non-maximal members.
4. If $S=G$ and both are singletons, you have identified the concept. If either set is empty, look for noise or enlarge $\mathcal H$.
5. To classify $x$: accept if every $s\in S$ accepts it; reject if every $g\in G$ rejects it; otherwise report the vote *as a vote*.

Cost warning: $G$ can grow exponentially with the number of examples even for plain conjunctions, although $S$ stays a single hypothesis there.

### Step 5 — Cross-book synthesis

| Idea here | Reappears as |
|---|---|
| restricting $\mathcal H$ (*restriction bias*) | choosing a linear model, a convolutional architecture |
| ordering $\mathcal H$ (*preference bias*) | regularizers, priors, "shortest tree first" (Part 4) |
| version space | the support of a Bayesian posterior: with a uniform prior and noise-free labels, $P(h\mid\mathcal D)=1/\lvert VS\rvert$ for consistent $h$ and $0$ otherwise (Mitchell §6.3) |
| voting over the version space | Bayesian model averaging (P1.7, P1.10); Murphy's "number game" (§3.2) |
| "unbiased learner cannot generalize" | the No Free Lunch theorem (P1.3) |

Only Mitchell develops version spaces. The other three books take the *lesson* for granted. That is why we started here.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Two meanings of "bias".** *Inductive bias* is the set of assumptions that make generalization possible. *Statistical bias* (P1.11) is $\mathbb E[\hat\theta]-\theta$, a systematic error. They are related, because strong assumptions can cause systematic error, but they are not the same quantity. And neither is the intercept $b$ of a linear model, which is sometimes also called a "bias".

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Why did day 3 not add $\langle$?,?,Normal,?,?,?$\rangle$ to $G$?
>
> **A1.** That hypothesis rejects day 3, but it also rejects day 2, which was positive. In terms of boundaries, it is not more general than $S_2$.
>
> **Q2.** A colleague says: "My model has no inductive bias; I let the data speak." Reply in one sentence.
>
> **A2.** "Then on every unseen input exactly half of the functions that fit your data disagree with your model, so what made you choose this one?"

---

## P1.3 — Generalization, Capacity and the Curse of Dimensionality

### Step 1 — Intuition

Think of two students before an exam. One memorizes every past paper word for word. The other learns a single slogan and applies it to everything. Both fail: the first on any new question, the second on almost all of them. The good student sits in between, learning *as much structure as the evidence supports, and no more*.

Machine learning differs from pure optimization in exactly this way. We *minimize* training error, but we *want* low **generalization error** (also called test error or true error): the expected error on a fresh example from the same distribution. Everything therefore depends on two gaps:

1. make the training error small (otherwise we **underfit**), and
2. make the *gap* between training and test error small (otherwise we **overfit**).

### Step 2 — Visual mental model

![Polynomial Curve Fitting and Bias-Variance Tradeoff](figures/fig01_overfitting_capacity.png)

*Figure 1.1. Left: twelve noisy samples of a sine wave, fitted with polynomials of degree 1 (too stiff), 3 (about right) and 9 (chasing the noise). Right: a schematic of the general pattern. Training error keeps falling as capacity rises; test error falls, bottoms out, then climbs, because squared bias shrinks while variance grows. The right panel is an illustration of the shape, not a measurement; the measured version is in P1.11.*

### Step 3 — Full development

#### The polynomial laboratory

Bishop's running example: inputs $x\in[0,1]$, targets $t=\sin(2\pi x)+\text{noise}$. Fit

$$y(x,\mathbf w)=\sum_{j=0}^{M}w_jx^j,\qquad E(\mathbf w)=\frac12\sum_{n=1}^{N}\left(y(x_n,\mathbf w)-t_n\right)^2.$$

The model is non-linear in $x$ but **linear in $\mathbf w$**, so $E$ is quadratic and the minimizer has a closed form (Part 2). To compare datasets of different sizes we report the root-mean-square error $E_{RMS}=\sqrt{2E(\mathbf w^\star)/N}$.

I ran this with $N=10$ equally spaced points, noise standard deviation $0.3$ and 1000 test points (NumPy, `default_rng(0)`). These are measured numbers from that single dataset:

| Degree $M$ | Train RMSE | Test RMSE | Largest $\lvert w_j\rvert$ |
|---|---|---|---|
| 0 | 0.650 | 0.767 | 0.025 |
| 1 | 0.433 | 0.535 | 1.5 |
| 3 | 0.132 | **0.338** | 26 |
| 6 | 0.033 | 0.371 | 1 198 |
| 9 | **0.000** | 0.377 | 79 650 |
| 9, penalty $\lambda=e^{-18}$ | 0.033 | 0.364 | 569 |
| 9, penalty $\lambda=1$ | 0.450 | 0.587 | 0.38 |

Four lessons are packed in here.

- **Zero training error is not a triumph.** With $M=9$ there are 10 coefficients and 10 points, so the curve can pass through all of them, noise included.
- **The floor is the noise.** No predictor can expect a test RMSE below $0.3$. The honest comparison is the *excess*: $\sqrt{0.338^2-0.3^2}\approx0.16$ for $M=3$ against $\sqrt{0.377^2-0.3^2}\approx0.23$ for $M=9$.
- **Overfitting is visible in the weights.** They explode, with huge positive and negative terms cancelling delicately. That is why penalizing $\lVert\mathbf w\rVert^2$ is a sensible cure. It is also visible in the table that *too much* penalty underfits.
- **More data also cures it.** With $M=9$ fixed and $N=100$, the same polynomial behaves well. Capacity must be judged *relative to $N$*, not to the number of parameters alone.

> [!TEACHER NOTE]
> Bishop makes a remark that is easy to skip: least squares is a special case of maximum likelihood, and overfitting is a property of *maximum likelihood*. A Bayesian who averages over parameters can use a model with far more parameters than data points without this disaster, because the *effective* number of parameters adapts to the data. We earn this statement in P1.9.

#### Capacity

**Capacity** is a model's ability to fit a wide variety of functions. Goodfellow et al. draw a useful distinction:

- **Representational capacity**: what the family *could* express with ideal parameters.
- **Effective capacity**: what the training algorithm *actually reaches*, given imperfect optimization, early stopping and regularization. It can be much smaller.

In P1.12 we give capacity an exact number, the VC dimension. One subtlety is worth knowing now. *Counting parameters is not enough.* The one-parameter family $h(x)=\mathbb I(\sin(ax)>0)$ can separate arbitrarily many well-chosen points into any labelling just by tuning $a$. One parameter, infinite VC dimension.

**The Bayes error.** Even an oracle that knows the true $p(\mathbf x,y)$ makes mistakes when $y$ is genuinely random given $\mathbf x$. This irreducible level is the **Bayes error**. For non-parametric models such as nearest neighbours, capacity can grow with $N$, so with enough data the error may approach the Bayes error. For a fixed parametric family, it approaches the best error *within the family*.

**Regularization**, in the broadest definition (Goodfellow §5.2.2), is *any modification to a learning algorithm intended to reduce its generalization error but not its training error*. Penalties, priors, early stopping, dropout and data augmentation all qualify (Parts 2 and 8).

#### Hyperparameters and the validation set

The degree $M$ and the penalty $\lambda$ are **hyperparameters**: settings that control capacity. Why not choose them on the training set? Because the training set always votes for maximum capacity. $M=9$ beats $M=3$ on training error *by construction*, since the families are nested.

So we split the data three ways:

| Set | Used to choose | May I look at it repeatedly? |
|---|---|---|
| **Training** | parameters $\mathbf w$ | yes |
| **Validation** | hyperparameters $M,\lambda$, architecture, when to stop | yes, but it slowly wears out |
| **Test** | nothing: it only *reports* | once |

The validation error of the winner is optimistic, because we picked it for being small. P1.11 quantifies this and develops cross-validation for small datasets.

#### No Free Lunch

We proved in P1.2 that an unbiased *learner* cannot generalize. Wolpert's theorem says the same about *algorithms*.

> [!MATH]
> **No Free Lunch (noise-free binary classification, off-training-set error).** Let $\mathcal X$ be finite and let the target $f:\mathcal X\to\{0,1\}$ be drawn uniformly from all $2^{\lvert\mathcal X\rvert}$ functions. Then for any fixed training inputs, every learning algorithm has expected error exactly $\tfrac12$ on every unseen point.
>
> **Proof.** Fix the training inputs and an unseen $x$. Under the uniform prior the values of $f$ at different points are independent fair coin flips. So $f(x)$ is independent of the training labels, and hence of the prediction $\hat f(x)$, which is a function of those labels. Therefore $P(\hat f(x)\ne f(x))=\tfrac12$ whatever the algorithm does. $\blacksquare$

It is not a counsel of despair. It says that averaged over *all conceivable worlds*, no algorithm is best. We do not live in all conceivable worlds. In ours, nearby inputs usually have similar outputs, causes are few, and structure repeats. **The goal is not a universal learner but one whose bias suits the kind of world we meet.**

#### The curse of dimensionality

Our intuition was trained in three dimensions. In high dimensions it is not merely imprecise; it is wrong. Four facts, all short to derive:

**Fact 1: cells multiply.** Divide each axis into $v$ bins. There are $v^D$ cells. With $v=10$ and $D=10$ that is ten billion cells, and nearly all of them will contain no data. "Look at the examples in the same cell" stops being a method.

**Fact 2: neighbourhoods are not local.** Data are uniform in the unit cube. To capture a fraction $f$ of the points with a smaller cube, its edge must be

$$e_D(f)=f^{1/D}.$$

For $D=10$: capturing 1% of the data needs an edge of $0.01^{0.1}=0.63$, and 10% needs $0.80$. The "local" neighbourhood covers most of every axis.

**Fact 3: volume lives in the shell.** The volume of a ball of radius $r$ is $V_D(r)=K_Dr^D$. The fraction of a unit ball lying in the outer shell of thickness $\epsilon$ is

$$\frac{V_D(1)-V_D(1-\epsilon)}{V_D(1)}=1-(1-\epsilon)^D\;\longrightarrow\;1.$$

With a skin of only 1%, a ball in $D=500$ dimensions has $1-0.99^{500}=99.3\%$ of its volume in the skin. A high-dimensional orange is all peel. A related surprise: the ball inscribed in a cube fills $79\%$ of it for $D=2$, $52\%$ for $D=3$, but only $0.25\%$ for $D=10$. The cube is nearly all *corners*.

**Fact 4: distances concentrate.** Let $\mathbf x,\mathbf x'$ have independent coordinates. The squared distance is a sum of $D$ i.i.d. terms $Z_d=(x_d-x'_d)^2$ with mean $\mu_Z$ and variance $\sigma_Z^2$. Hence

$$\frac{\operatorname{sd}\left[\lVert\mathbf x-\mathbf x'\rVert^2\right]}{\mathbb E\left[\lVert\mathbf x-\mathbf x'\rVert^2\right]}=\frac{\sqrt{D}\,\sigma_Z}{D\,\mu_Z}=\frac{\sigma_Z}{\mu_Z}\cdot\frac{1}{\sqrt D}\;\longrightarrow\;0.$$

For uniform coordinates $\mu_Z=\tfrac16$ and $\sigma_Z^2=\tfrac{1}{15}-\tfrac1{36}=\tfrac{7}{180}$, so the ratio is about $1.18/\sqrt D$. At $D=1000$ all pairwise squared distances agree to within about 4%. "Nearest" and "farthest" neighbour become almost the same word.

![The Curse of Dimensionality in High-Dimensional Space](figures/fig03_curse_of_dimensionality.png)

*Figure 1.2. Left: the fraction of a ball's volume in its outer shell, $1-(1-\epsilon)^D$, for skins of 1%, 5% and 10%. Right: the relative contrast $(d_{\max}-d_{\min})/d_{\min}$ from a query to 250 uniform random points. As $D$ grows the contrast collapses, so nearest-neighbour rankings lose their meaning.*

**The same effect in Gaussians.** For $\mathbf x\sim\mathcal N(\mathbf 0,\sigma^2\mathbf I)$, $\lVert\mathbf x\rVert^2$ has mean $D\sigma^2$ and standard deviation $\sqrt{2D}\,\sigma^2$. So samples live in a thin shell at radius about $\sigma\sqrt D$, even though the *density* is highest at the origin. Typical points are nowhere near the mode. This matters later: a posterior mode can be a very untypical parameter value (P1.7).

#### Why learning works anyway

Two escapes, both of them *assumptions about the world*.

1. **Smoothness.** If the target varies slowly, interpolation works. Nearest neighbours, kernels and decision trees rely on this. Its limit: to distinguish $O(k)$ regions one needs $O(k)$ examples. A checkerboard with more squares than data points defeats any purely local method, although its *pattern* is trivial. Goodfellow et al. argue that **distributed, compositional representations** break this barrier, describing exponentially many regions with $O(k)$ parameters (Part 7).
2. **The manifold hypothesis.** Real data do not fill $\mathbb R^D$. They concentrate near a region of much lower dimension. Random pixels give television static, never a face; random letters never give a sentence. And from a real image you can *move* to neighbouring real images by brightening, shifting or rotating. So the relevant dimension is the number of ways you can *move along* the data, not the number of pixels.

> [!INTUITION]
> We locate a house by its number along the street, a single coordinate, although the street lives in three-dimensional space. A good representation finds the street.

### Step 4 — Algorithmic recipe: controlling capacity

1. Split off a test set. Lock it away.
2. Start with a model that can clearly **over**fit; confirm that it reaches low training error.
3. Rein it in (penalty, prior, early stopping, more data), choosing by validation error.
4. Diagnose from the two errors:

| Training error | Validation error | Diagnosis | Try |
|---|---|---|---|
| high | about equally high | underfitting (or a high Bayes error) | more capacity, better features, longer training |
| low | much higher | overfitting | more data, regularization, less capacity |
| low | low | good | stop, and report test error once |
| low | low, but poor in deployment | distribution shift | collect data that resemble the real use |

5. Plot both errors against $N$ (a **learning curve**). A persistent gap means more data will help. Two flat, high curves mean that it will not.

### Step 5 — Cross-book synthesis

| Book | View of overfitting | View of the curse |
|---|---|---|
| Mitchell | $h$ overfits if some $h'$ is worse on training data but better on the whole distribution | mentioned for nearest neighbours |
| Bishop | an artefact of maximum likelihood; cured by Bayesian averaging | shells, cells, Gaussian mass; real data are often confined to a region of "lower effective dimensionality" |
| Murphy | the U-shaped curve; "all models are wrong, but some are useful" | edge length $f^{1/D}$; use parametric models |
| Goodfellow | capacity relative to task and data; NFL | the main motivation for depth and for the manifold view |

**A modern footnote.** In heavily over-parameterized networks the test curve may descend a *second* time after the interpolation point ("double descent"). It does not contradict this chapter. It shows that parameter count is a poor stand-in for *effective* capacity. None of our four books covers it; Part 8 returns to it.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Leakage.** Standardizing features, selecting variables or removing outliers using the *whole* dataset before splitting lets the test set whisper to the training procedure. Every data-dependent step belongs inside the training fold.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Points are uniform in a unit ball in $D=20$. What is the median distance from the centre?
>
> **A1.** Solve $r^{20}=\tfrac12$: $r=2^{-1/20}\approx0.966$. Half of all points lie in the outer 3.4% of the radius.
>
> **Q2.** Does No Free Lunch say that cross-validation is useless?
>
> **A2.** Only when averaged uniformly over all possible targets, where *everything* is useless. Under the structured distributions of our world, held-out performance is informative; P1.12 proves this for i.i.d. data.

---

## P1.4 — Information Theory

### Step 1 — Intuition

"The sun rose this morning." You learn nothing. "It snowed in the Sahara." You learn a great deal. **Information is surprise**, and surprise depends on probability. Three modest demands are enough to fix its formula:

1. A certain event carries zero information.
2. Rarer events carry more.
3. Information from independent events *adds*.

Demand 3 with $p(x,y)=p(x)p(y)$ requires $I(p\,q)=I(p)+I(q)$, and the only monotone functions that turn products into sums are logarithms. Hence the **self-information**

$$I(x)=-\log p(x).$$

Base 2 gives **bits**, base $e$ gives **nats**; 1 nat $=1/\ln2\approx1.443$ bits.

### Step 2 — Visual mental model

Picture information theory as the study of *telegram bills*. You design a codebook, giving short codewords to common messages.

- **Entropy** $\mathbb H(p)$: the average bill with the *best* codebook for the true frequencies $p$.
- **Cross-entropy** $\mathbb H(p,q)$: the average bill when the world follows $p$ but your codebook was designed for $q$.
- **KL divergence** $\mathrm{KL}(p\,\Vert\,q)$: the money wasted by having the wrong codebook.

![Entropy, Cross-Entropy, and Forward vs Reverse KL Asymmetry](figures/fig02_kl_divergence_asymmetry.png)

*Figure 1.3. Left: binary entropy, and the straight line of cross-entropy for a codebook built for $q=0.25$. The line touches the curve only at $p=q$; the shaded gap is the KL divergence. Right: fitting one Gaussian to a two-humped density. Minimizing forward KL gives a broad Gaussian covering both humps; minimizing reverse KL gives a narrow one locked onto a single hump.*

### Step 3 — Full development

#### Entropy

$$\mathbb H(p)=-\sum_xp(x)\log p(x)=\mathbb E_{x\sim p}[-\log p(x)],\qquad 0\log0:=0.$$

**Worked example (Bishop).** Eight horses win with probabilities $\left(\frac12,\frac14,\frac18,\frac1{16},\frac1{64},\frac1{64},\frac1{64},\frac1{64}\right)$. Then

$$\mathbb H=\tfrac12(1)+\tfrac14(2)+\tfrac18(3)+\tfrac1{16}(4)+\tfrac4{64}(6)=2\text{ bits}.$$

Use the code `0, 10, 110, 1110, 111100, 111101, 111110, 111111`. Its average length is $\tfrac12(1)+\tfrac14(2)+\tfrac18(3)+\tfrac1{16}(4)+\tfrac4{64}(6)=2$ bits, exactly the entropy. No codeword is the beginning of another, so messages can be strung together without separators. A codebook built for *uniform* horses would use 3 bits each, and the waste of 1 bit is precisely $\mathrm{KL}(p\,\Vert\,\text{uniform})=3-2$.

> [!KEY]
> **Shannon's source coding theorem (statement).** No uniquely decodable code can have an average length below $\mathbb H_2(p)$ bits per symbol, and some code comes within 1 bit of it. By coding long blocks, the overhead per symbol can be made as small as we like.

**Where does the formula come from? A counting argument.** Put $N$ balls into bins with $n_i$ in bin $i$. The number of arrangements is $W=N!/\prod_in_i!$. With Stirling's $\ln n!\approx n\ln n-n$,

$$\frac1N\ln W\approx\frac1N\left(N\ln N-\sum_in_i\ln n_i\right)=-\sum_i\frac{n_i}{N}\ln\frac{n_i}{N}.$$

Entropy is the logarithm of the *number of ways* per ball. High entropy means that many microscopic arrangements look the same from far away.

**Extremes.** $\mathbb H\ge0$, with equality iff one outcome is certain. With $K$ outcomes $\mathbb H\le\log K$, with equality iff uniform; the proof follows in a moment from KL.

#### Convexity and Jensen's inequality

A function $f$ is **convex** if every chord lies on or above it: $f(\lambda a+(1-\lambda)b)\le\lambda f(a)+(1-\lambda)f(b)$ for $\lambda\in[0,1]$. For twice-differentiable $f$ on an interval this is equivalent to $f''\ge0$.

> [!MATH]
> **Jensen's inequality.** If $f$ is convex, then $f(\mathbb E[X])\le\mathbb E[f(X)]$. If $f$ is *strictly* convex, equality holds iff $X$ is constant (almost surely).
>
> **Proof.** A convex function has a supporting line at $\mu=\mathbb E[X]$: there is a slope $a$ with $f(x)\ge f(\mu)+a(x-\mu)$ for all $x$. Take expectations of both sides. The linear term vanishes because $\mathbb E[X-\mu]=0$, leaving $\mathbb E[f(X)]\ge f(\mu)$. If $f$ is strictly convex, the first inequality is strict whenever $x\ne\mu$, so equality needs $X=\mu$ with probability one. $\blacksquare$

A memory aid: $\mathbb E[X^2]\ge(\mathbb E[X])^2$ is Jensen for $f(x)=x^2$, and the gap is the variance.

#### Cross-entropy and KL divergence

$$\mathbb H(p,q)=-\sum_xp(x)\log q(x),\qquad\mathrm{KL}(p\,\Vert\,q)=\sum_xp(x)\log\frac{p(x)}{q(x)}=\mathbb H(p,q)-\mathbb H(p).$$

If somewhere $q(x)=0$ while $p(x)>0$, the divergence is $+\infty$: you met a message for which you had no codeword.

> [!MATH]
> **Gibbs' inequality: $\mathrm{KL}(p\,\Vert\,q)\ge0$, with equality iff $p=q$.**
>
> **Proof.** Let $\mathcal A=\{x:p(x)>0\}$. The function $-\log$ is strictly convex, so by Jensen
>
> $$ \mathrm{KL}(p\,\Vert\,q)=\sum_{x\in\mathcal A}p(x)\left[-\log\frac{q(x)}{p(x)}\right]\ge-\log\sum_{x\in\mathcal A}p(x)\frac{q(x)}{p(x)}=-\log\sum_{x\in\mathcal A}q(x)\ge-\log1=0. $$
>
> Equality in the first step needs $q(x)/p(x)=c$ constant on $\mathcal A$. Equality in the last step needs $\sum_{\mathcal A}q(x)=1$. Together they give $c=1$, so $p=q$. For densities, replace sums by integrals; equality then holds almost everywhere. $\blacksquare$

**Immediate corollary: the uniform distribution has maximum entropy.** Let $u(x)=1/K$. Then $0\le\mathrm{KL}(p\,\Vert\,u)=\log K-\mathbb H(p)$. In one line, $\mathbb H(p)\le\log K$. Laplace's "principle of insufficient reason" is the *maximum entropy* choice when you know nothing else.

**KL is not a distance.** It is not symmetric and it violates the triangle inequality. With $p=(\tfrac12,\tfrac12)$ and $q=(\tfrac14,\tfrac34)$:

- $\mathrm{KL}(p\,\Vert\,q)=\tfrac12\log_2\frac{1/2}{1/4}+\tfrac12\log_2\frac{1/2}{3/4}=0.5-0.2925=0.2075$ bits;
- $\mathrm{KL}(q\,\Vert\,p)=\tfrac14\log_2\tfrac12+\tfrac34\log_2\tfrac32=-0.25+0.4387=0.1887$ bits.

#### Forward versus reverse KL

Suppose $p$ is a complicated truth and we approximate it with $q$ from a simple family. Which direction should we minimize? The answer changes the *personality* of the approximation.

**Forward, $\mathrm{KL}(p\,\Vert\,q)=\mathbb E_p[\log p-\log q]$.** The average is over $p$. Wherever $p$ has mass, $q$ must not be small, or the penalty $-\log q$ explodes. So $q$ is **zero-avoiding** and stretches to *cover* every mode, even if this puts mass in empty valleys. It is called **mean-seeking** or *mass-covering*, and for a Gaussian $q$ this is exact:

> [!MATH]
> **Forward KL to a Gaussian is moment matching.** With $q=\mathcal N(\mu,\sigma^2)$, only $-\mathbb E_p[\log q]$ depends on the parameters:
>
> $$ J(\mu,\sigma^2)=\tfrac12\log(2\pi\sigma^2)+\frac{\mathbb E_p[(x-\mu)^2]}{2\sigma^2}. $$
>
> Setting $\partial J/\partial\mu=0$ gives $\mu=\mathbb E_p[x]$. Setting $\partial J/\partial\sigma^2=\frac{1}{2\sigma^2}-\frac{\mathbb E_p[(x-\mu)^2]}{2\sigma^4}=0$ gives $\sigma^2=\operatorname{var}_p[x]$. P1.8 generalizes this to every exponential family.

**Reverse, $\mathrm{KL}(q\,\Vert\,p)=\mathbb E_q[\log q-\log p]$.** The average is now over $q$, *our own* choice. Wherever $p\approx0$, $q$ must be nearly zero too, or $-\log p$ explodes. But $q$ pays nothing for ignoring a region where $p$ is large. So $q$ is **zero-forcing**: it hides inside one mode. It is called **mode-seeking**.

| | Forward $\mathrm{KL}(p\,\Vert\,q)$ | Reverse $\mathrm{KL}(q\,\Vert\,p)$ |
|---|---|---|
| Average under | the truth $p$ | the model $q$ |
| Heavily punishes | $q\approx0$ where $p>0$ | $q>0$ where $p\approx0$ |
| Behaviour | covers all modes; blurry | picks one mode; over-confident |
| Needs | samples from $p$ | samples from $q$, and $p$ up to a constant |
| Used in | maximum likelihood; expectation propagation | variational inference (Part 6) |

> [!INTUITION]
> A nervous translator (forward) includes every possible meaning so as never to miss the right one. A careful translator (reverse) says only what they are sure is acceptable, and stays silent about the rest.

#### Maximum likelihood is KL minimization

Let $\hat p_{data}$ put mass $1/N$ on each example. For a model $q_\theta$,

$$\mathrm{KL}(\hat p_{data}\,\Vert\,q_\theta)=\underbrace{-\mathbb H(\hat p_{data})}_{\text{no }\theta}-\frac1N\sum_{n=1}^{N}\log q_\theta(x_n).$$

So the same $\theta$ minimizes the KL divergence, minimizes the cross-entropy and maximizes the likelihood. *Every* negative log-likelihood is a cross-entropy between the empirical distribution and the model, including mean squared error, which is the cross-entropy with a Gaussian model. The word "cross-entropy" does not belong to classifiers alone. (For continuous data $\mathbb H(\hat p_{data})$ is not a finite differential entropy, but the $\theta$-dependent term, which is what we use, is unaffected.)

#### Differential entropy

For a density, slice the axis into bins of width $\Delta$. The bin probabilities are about $p(x_i)\Delta$, so the discrete entropy is

$$-\sum_ip(x_i)\Delta\ln\left(p(x_i)\Delta\right)\approx-\int p(x)\ln p(x)\,dx-\ln\Delta.$$

As $\Delta\to0$ the term $-\ln\Delta$ diverges, since specifying a real number exactly takes infinitely many bits. Dropping it defines the **differential entropy** $h(p)=-\int p\ln p\,dx$. Two warnings follow at once: it **can be negative**, and it **changes under a change of variables**. For a Gaussian,

$$h(\mathcal N(\mu,\sigma^2))=\tfrac12\ln(2\pi e\sigma^2),$$

which is negative when $\sigma^2<1/(2\pi e)\approx0.0585$. KL divergence has neither defect, because the $\ln\Delta$ terms cancel in the ratio. P1.6 proves that this Gaussian value is the *largest possible* for a given variance.

**A formula you will reuse constantly** (Parts 6 and 11). For univariate Gaussians $p=\mathcal N(\mu_1,\sigma_1^2)$ and $q=\mathcal N(\mu_2,\sigma_2^2)$, use $\mathbb E_p[(x-\mu_2)^2]=\sigma_1^2+(\mu_1-\mu_2)^2$ to get

$$\mathrm{KL}(p\,\Vert\,q)=\ln\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12.$$

#### Conditional entropy and mutual information

$$\mathbb H(Y\mid X)=-\sum_{x,y}p(x,y)\log p(y\mid x),\qquad\mathbb H(X,Y)=\mathbb H(X)+\mathbb H(Y\mid X).$$

The second identity is the expectation of $\log p(x,y)=\log p(x)+\log p(y\mid x)$. **Mutual information** measures how far $X$ and $Y$ are from independence:

$$\mathbb I(X;Y)=\mathrm{KL}\left(p(x,y)\,\Vert\,p(x)p(y)\right)=\mathbb H(X)-\mathbb H(X\mid Y)=\mathbb H(Y)-\mathbb H(Y\mid X)\ge0,$$

with equality iff $X$ and $Y$ are independent. To see the middle form, write $\log\frac{p(x,y)}{p(x)p(y)}=\log p(x\mid y)-\log p(x)$ and average. Two gifts fall out:

- $\mathbb H(X\mid Y)\le\mathbb H(X)$: **on average**, information never hurts. (One particular observation $Y=y$ *may* increase your uncertainty, as when a clear case is upset by a new witness.)
- Unlike correlation, $\mathbb I=0$ guarantees independence. With $X$ uniform on $\{-1,0,1\}$ and $Y=X^2$ the correlation is zero, but $\mathbb I(X;Y)=\mathbb H(Y)=0.918$ bits.

**Worked example.** Let $p(x,y)$ be $0.4$ on the two agreeing cells and $0.1$ on the two disagreeing cells. Both marginals are fair coins: $\mathbb H(X)=\mathbb H(Y)=1$ bit. The joint entropy is $-2(0.4\log_20.4)-2(0.1\log_20.1)=1.722$ bits. So $\mathbb I=1+1-1.722=0.278$ bits. Knowing $Y$ removes 28% of our uncertainty about $X$.

This quantity is the "information gain" that decision trees maximize (Part 4).

### Step 4 — Algorithmic recipe

1. To *measure* a classifier's probabilistic quality: average $-\log q(y_n\mid\mathbf x_n)$ over held-out data.
2. To *compare with the best possible*: subtract an estimate of $\mathbb H(Y\mid X)$ if you have one. Cross-entropy does **not** go to zero for noisy labels.
3. To *approximate* a distribution: choose forward KL if you can sample from the truth and must not miss anything; choose reverse KL if you can only evaluate the truth up to a constant.
4. To *score features*: estimate $\mathbb I(X_j;Y)$ from counts, with smoothing. Plug-in estimates are biased upwards when counts are small.
5. Compute with log-probabilities, never with raw probabilities (P1.5).

### Step 5 — Cross-book synthesis

| Topic | Bishop §1.6 | Murphy §2.8 | Goodfellow §3.13 | Mitchell |
|---|---|---|---|---|
| Entropy | from surprise *and* from counting arrangements | definition, DNA logos | self-information; nats | bits, for tree splitting (§3.4) |
| KL $\ge0$ | via Jensen with $-\ln$ | via Jensen with $\log$; uniform is maxent | stated | – |
| Asymmetry | Ch. 10 (variational inference) | Ch. 21 | Figure 3.6, bimodal $p$ | – |
| Notation | $\mathrm H[x]$, $\mathrm{KL}(p\Vert q)$ | $\mathbb H(X)$, $\mathbb{KL}(p\Vert q)$ | $H(\mathrm x)$, $D_{KL}(P\Vert Q)$ | *Entropy(S)* |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Minimize the KL divergence" is an incomplete sentence.** Always ask *in which direction*. Many arguments about why a generative model is blurry, or why it drops modes, begin here (Part 11).

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** A classifier outputs $q=(0.7,0.2,0.1)$ and the true class is the first. What is the cross-entropy loss, and which entropy does it approach at best?
>
> **A1.** $-\ln0.7=0.357$ nats. With a one-hot target the entropy of the target is $0$, so for this example the best value is $0$.
>
> **Q2.** Show in one line that conditioning cannot increase entropy on average.
>
> **A2.** $\mathbb H(X)-\mathbb H(X\mid Y)=\mathbb I(X;Y)=\mathrm{KL}(\cdot\Vert\cdot)\ge0$.

---

## P1.5 — Matrix Calculus, SVD and Numerical Computation

### Step 1 — Intuition

Three skills separate someone who *reads* machine learning from someone who *does* it: seeing a matrix as a geometric action, differentiating with respect to a whole vector at once, and distrusting the computer's arithmetic. This module gives you all three.

> [!INTUITION]
> Every matrix, however ugly, does only three things in sequence: **rotate, stretch along the axes, rotate again.** That is the singular value decomposition, and once you believe it, pseudoinverses, PCA, condition numbers and ridge regression are all the same picture.

### Step 2 — Visual mental model

Draw the unit circle and apply $\mathbf A$. You get an ellipse. Its longest half-axis has length $\sigma_1$ and its shortest $\sigma_2$. The input directions that land on those axes are the right-singular vectors $\mathbf v_1,\mathbf v_2$; the directions of the axes themselves are the left-singular vectors $\mathbf u_1,\mathbf u_2$. If the ellipse is thin, the matrix is *ill-conditioned*: some information has almost been crushed flat, and undoing the map would magnify noise enormously.

### Step 3 — Full development

#### Norms: how big is it?

A norm satisfies $f(\mathbf x)=0\Rightarrow\mathbf x=\mathbf 0$, $f(\mathbf x+\mathbf y)\le f(\mathbf x)+f(\mathbf y)$ and $f(\alpha\mathbf x)=\lvert\alpha\rvert f(\mathbf x)$.

| Norm | Formula | Character |
|---|---|---|
| $L_2$ | $\left(\sum_ix_i^2\right)^{1/2}$ | smooth; gradient of its square is $2\mathbf x$, so it hardly cares about tiny entries |
| $L_1$ | $\sum_i\lvert x_i\rvert$ | pulls every non-zero entry equally hard, so it creates exact zeros (Part 2) |
| $L_\infty$ | $\max_i\lvert x_i\rvert$ | only the largest entry matters |
| "$L_0$" | number of non-zeros | *not a norm*: scaling $\mathbf x$ does not scale it |
| Frobenius | $\lVert\mathbf A\rVert_F=\sqrt{\sum_{ij}A_{ij}^2}=\sqrt{\operatorname{tr}(\mathbf A\mathbf A^\top)}$ | $L_2$ norm of a matrix seen as a long vector |
| Spectral | $\lVert\mathbf A\rVert_2=\max_{\lVert\mathbf x\rVert=1}\lVert\mathbf A\mathbf x\rVert=\sigma_1$ | the largest stretch |

#### Eigendecomposition of symmetric matrices

Every real symmetric matrix factors as $\mathbf A=\mathbf Q\boldsymbol\Lambda\mathbf Q^\top=\sum_i\lambda_i\mathbf q_i\mathbf q_i^\top$ with orthonormal $\mathbf q_i$ and real $\lambda_i$. Two consequences are used everywhere.

> [!MATH]
> **Rayleigh quotient.** For symmetric $\mathbf A$ and $\lVert\mathbf x\rVert=1$, $\;\lambda_{\min}\le\mathbf x^\top\mathbf A\mathbf x\le\lambda_{\max}$, and the extremes are reached at eigenvectors.
>
> **Proof.** Write $\mathbf x=\sum_ic_i\mathbf q_i$ with $\sum_ic_i^2=1$. Then $\mathbf x^\top\mathbf A\mathbf x=\sum_i\lambda_ic_i^2$ is a weighted average of eigenvalues. An average lies between the smallest and the largest. $\blacksquare$

**Definiteness.** $\mathbf A\succeq0$ (positive semidefinite) means $\mathbf x^\top\mathbf A\mathbf x\ge0$ for all $\mathbf x$, equivalently all $\lambda_i\ge0$. $\mathbf A\succ0$ requires strict positivity for $\mathbf x\ne\mathbf 0$. Every $\mathbf X^\top\mathbf X$ is PSD, because $\mathbf v^\top\mathbf X^\top\mathbf X\mathbf v=\lVert\mathbf X\mathbf v\rVert^2\ge0$. So is every covariance matrix, since $\mathbf v^\top\boldsymbol\Sigma\mathbf v=\operatorname{var}[\mathbf v^\top\mathbf x]$.

#### The singular value decomposition

Eigendecomposition needs a square matrix, and even then it may fail. The SVD never does. Every $\mathbf A\in\mathbb R^{m\times n}$ of rank $r$ can be written

$$\mathbf A=\mathbf U\mathbf D\mathbf V^\top=\sum_{i=1}^{r}\sigma_i\mathbf u_i\mathbf v_i^\top,\qquad\sigma_1\ge\dots\ge\sigma_r>0,$$

with $\mathbf U$ and $\mathbf V$ orthogonal and $\mathbf D$ rectangular diagonal.

> [!MATH]
> **Construction (a proof that it exists).** The matrix $\mathbf A^\top\mathbf A$ is symmetric PSD, so it has orthonormal eigenvectors $\mathbf v_i$ with eigenvalues $\lambda_i\ge0$. Set $\sigma_i=\sqrt{\lambda_i}$, and for $\sigma_i>0$ define $\mathbf u_i=\mathbf A\mathbf v_i/\sigma_i$. These are orthonormal:
>
> $$ \mathbf u_i^\top\mathbf u_j=\frac{\mathbf v_i^\top\mathbf A^\top\mathbf A\mathbf v_j}{\sigma_i\sigma_j}=\frac{\lambda_j\,\mathbf v_i^\top\mathbf v_j}{\sigma_i\sigma_j}=\delta_{ij}. $$
>
> For $\sigma_i=0$ we have $\lVert\mathbf A\mathbf v_i\rVert^2=\lambda_i=0$, so $\mathbf A\mathbf v_i=\mathbf 0$. Complete the $\mathbf u_i$ to an orthonormal basis. Then $\mathbf A\mathbf V=\mathbf U\mathbf D$ column by column, and right-multiplying by $\mathbf V^\top$ gives $\mathbf A=\mathbf U\mathbf D\mathbf V^\top$. $\blacksquare$

So the right-singular vectors are eigenvectors of $\mathbf A^\top\mathbf A$, the left-singular vectors are eigenvectors of $\mathbf A\mathbf A^\top$, and $\sigma_i^2$ are their shared non-zero eigenvalues.

**Worked example.** Let $\mathbf A=\begin{pmatrix}3&0\\4&5\end{pmatrix}$. Then $\mathbf A^\top\mathbf A=\begin{pmatrix}25&20\\20&25\end{pmatrix}$ has eigenvalues $45$ and $5$ with eigenvectors $\frac{1}{\sqrt2}(1,1)$ and $\frac1{\sqrt2}(1,-1)$.

- $\sigma_1=\sqrt{45}\approx6.708$, $\sigma_2=\sqrt5\approx2.236$. Check: $\sigma_1\sigma_2=15=\lvert\det\mathbf A\rvert$. ✓
- $\mathbf u_1=\frac{1}{\sqrt{45}}\cdot\frac{1}{\sqrt2}(3,9)=\frac1{\sqrt{10}}(1,3)$ and $\mathbf u_2=\frac1{\sqrt5}\cdot\frac{1}{\sqrt2}(3,-1)=\frac1{\sqrt{10}}(3,-1)$. They are orthogonal. ✓

**Best low-rank approximation (Eckart–Young, stated).** Keeping only the top $k$ terms of $\sum_i\sigma_i\mathbf u_i\mathbf v_i^\top$ gives the best rank-$k$ approximation in both Frobenius and spectral norm. This is the theorem behind PCA (Part 5) and LoRA (Part 10).

#### The Moore–Penrose pseudoinverse

$\mathbf A\mathbf x=\mathbf y$ may have no solution (tall $\mathbf A$) or infinitely many (wide $\mathbf A$). Define

$$\mathbf A^+=\mathbf V\mathbf D^+\mathbf U^\top=\lim_{\alpha\downarrow0}\left(\mathbf A^\top\mathbf A+\alpha\mathbf I\right)^{-1}\mathbf A^\top,$$

where $\mathbf D^+$ transposes $\mathbf D$ and inverts its *non-zero* entries.

> [!MATH]
> **What $\mathbf A^+\mathbf y$ does.** Among all minimizers of $\lVert\mathbf A\mathbf x-\mathbf y\rVert$, the vector $\mathbf x^+=\mathbf A^+\mathbf y$ is the one with the smallest norm.
>
> **Proof.** Let $\mathbf z=\mathbf V^\top\mathbf x$ and $\mathbf c=\mathbf U^\top\mathbf y$. Orthogonal matrices preserve length, so
>
> $$ \lVert\mathbf A\mathbf x-\mathbf y\rVert^2=\lVert\mathbf D\mathbf z-\mathbf c\rVert^2=\sum_{i\le r}(\sigma_iz_i-c_i)^2+\sum_{i>r}c_i^2. $$
>
> The first sum is zero iff $z_i=c_i/\sigma_i$ for $i\le r$; the second cannot be influenced. The remaining $z_i$ ($i>r$) are free, and $\lVert\mathbf x\rVert=\lVert\mathbf z\rVert$ is smallest when they are $0$. That is exactly $\mathbf z=\mathbf D^+\mathbf c$. $\blacksquare$

**Tiny examples.** *Wide:* solve $x_1+2x_2=5$. Here $\mathbf A=(1\;\;2)$, $\mathbf A^+=\frac15(1,2)^\top$ and $\mathbf x^+=(1,2)$: of all points on the line, the one closest to the origin. *Tall:* the equations $x=1$ and $x=3$ contradict each other. $\mathbf A=(1,1)^\top$, $\mathbf A^+=\frac12(1\;\;1)$, $x^+=2$: the average, which is the least-squares compromise.

**From the limit formula to ridge regression.** The SVD of $(\mathbf A^\top\mathbf A+\alpha\mathbf I)^{-1}\mathbf A^\top$ replaces $1/\sigma_i$ by $\sigma_i/(\sigma_i^2+\alpha)$. Directions with $\sigma_i^2\gg\alpha$ are untouched, while noisy directions with $\sigma_i^2\ll\alpha$ are damped. That is ridge regression, and we have it for free (Part 2).

#### Change of variables

Let $\mathbf y=\mathbf g(\mathbf x)$ be smooth and invertible. Probability *mass* is conserved, $p_y(\mathbf y)\,d\mathbf y=p_x(\mathbf x)\,d\mathbf x$, but the volume element is stretched. Hence

$$p_y(\mathbf y)=p_x\left(\mathbf g^{-1}(\mathbf y)\right)\left\lvert\det\frac{\partial\mathbf x}{\partial\mathbf y}\right\rvert,\qquad\left(\frac{\partial\mathbf x}{\partial\mathbf y}\right)_{ij}=\frac{\partial x_i}{\partial y_j}.$$

The determinant is there because a small cube is mapped to a parallelepiped whose volume is multiplied by $\lvert\det\mathbf J\rvert$.

- *A classic mistake.* Let $x\sim U(0,1)$ and $y=x/2$. The naive $p_y(y)=p_x(2y)$ equals 1 on $[0,\frac12]$ and integrates to $\frac12$. The missing factor is $\lvert dx/dy\rvert=2$.
- *A many-to-one map.* $x\sim U(-1,1)$, $y=x^2$: both $\pm\sqrt y$ contribute, so $p_y(y)=2\cdot\frac12\cdot\frac1{2\sqrt y}=\frac{1}{2\sqrt y}$ on $(0,1)$.
- *Polar coordinates.* $\mathbf x=(r\cos\theta,r\sin\theta)$ has $\det\mathbf J=r\cos^2\theta+r\sin^2\theta=r$, so $p(r,\theta)=r\,p_x(r\cos\theta,r\sin\theta)$. That $r$ is why the typical radius of a Gaussian is not zero.

> [!PITFALL]
> **The mode of a density moves under reparameterization.** If $x\sim\mathcal N(0,1)$ and $y=e^x$, the mode of $x$ is $0$, but the mode of $y$ is $e^{-1}$, not $e^0=1$. The Jacobian factor tilts the curve. Remember this when we criticize MAP estimates in P1.7. (Normalizing flows in Part 11 are built entirely on this Jacobian formula.)

#### Matrix calculus you will use every week

Convention: the gradient $\nabla_{\mathbf x}f$ of a scalar has the same shape as $\mathbf x$. The **Jacobian** of $\mathbf f:\mathbb R^n\to\mathbb R^m$ is $J_{ij}=\partial f_i/\partial x_j$, of shape $m\times n$. The **Hessian** $H_{ij}=\partial^2f/\partial x_i\partial x_j$ is the Jacobian of the gradient, and is symmetric when second derivatives are continuous.

**The one reliable method: differentials.** Compute $df$, use the trace to move $d\mathbf X$ to the end, and read off the gradient from

$$df=\operatorname{tr}\left(\mathbf G^\top d\mathbf X\right)\quad\Longleftrightarrow\quad\nabla_{\mathbf X}f=\mathbf G.$$

The tools are $\operatorname{tr}(\mathbf{ABC})=\operatorname{tr}(\mathbf{CAB})$, $\operatorname{tr}(\mathbf A)=\operatorname{tr}(\mathbf A^\top)$ and the product rule.

| Function | Gradient | One-line reason |
|---|---|---|
| $\mathbf a^\top\mathbf x$ | $\mathbf a$ | $df=\mathbf a^\top d\mathbf x$ |
| $\mathbf x^\top\mathbf A\mathbf x$ | $(\mathbf A+\mathbf A^\top)\mathbf x$ | $df=d\mathbf x^\top\mathbf A\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x$ |
| $\lVert\mathbf X\mathbf w-\mathbf y\rVert^2$ | $2\mathbf X^\top(\mathbf X\mathbf w-\mathbf y)$ | with $\mathbf r=\mathbf X\mathbf w-\mathbf y$, $df=2\mathbf r^\top\mathbf X\,d\mathbf w$ |
| $\operatorname{tr}(\mathbf B\mathbf A)$ w.r.t. $\mathbf A$ | $\mathbf B^\top$ | definition |
| $\log\lvert\det\mathbf A\rvert$ | $\mathbf A^{-\top}$ | $d\log\lvert\det\mathbf A\rvert=\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$ |
| $\operatorname{tr}(\mathbf A^{-1}\mathbf S)$ | $-(\mathbf A^{-1}\mathbf S\mathbf A^{-1})^\top$ | $d(\mathbf A^{-1})=-\mathbf A^{-1}(d\mathbf A)\mathbf A^{-1}$ |

> [!MATH]
> **Why $d\log\det\mathbf A=\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$.** Write $\det(\mathbf A+d\mathbf A)=\det\mathbf A\cdot\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$. For small $\mathbf M$ with eigenvalues $m_i$, $\det(\mathbf I+\mathbf M)=\prod_i(1+m_i)=1+\operatorname{tr}\mathbf M+O(\lVert\mathbf M\rVert^2)$. Take logs.
>
> **Why $d(\mathbf A^{-1})=-\mathbf A^{-1}(d\mathbf A)\mathbf A^{-1}$.** Differentiate $\mathbf A\mathbf A^{-1}=\mathbf I$: $(d\mathbf A)\mathbf A^{-1}+\mathbf A\,d(\mathbf A^{-1})=\mathbf 0$, then solve. $\blacksquare$

**Second-order Taylor expansion.** With gradient $\mathbf g$ and Hessian $\mathbf H$ at $\mathbf x_0$,

$$f(\mathbf x_0+\boldsymbol\delta)\approx f(\mathbf x_0)+\mathbf g^\top\boldsymbol\delta+\tfrac12\boldsymbol\delta^\top\mathbf H\boldsymbol\delta.$$

At a critical point ($\mathbf g=\mathbf 0$): $\mathbf H\succ0$ implies a local minimum, $\mathbf H\prec0$ a local maximum, mixed signs a **saddle point**; a zero eigenvalue with the rest of one sign is inconclusive.

#### Conditioning: why gradient descent crawls

Take one step $\boldsymbol\delta=-\epsilon\mathbf g$ and substitute:

$$f(\mathbf x_0-\epsilon\mathbf g)\approx f(\mathbf x_0)-\epsilon\,\mathbf g^\top\mathbf g+\tfrac12\epsilon^2\,\mathbf g^\top\mathbf H\mathbf g.$$

The middle term is the promised improvement; the last is the bill for curvature. If $\mathbf g^\top\mathbf H\mathbf g>0$, minimizing over $\epsilon$ gives

$$\epsilon^\star=\frac{\mathbf g^\top\mathbf g}{\mathbf g^\top\mathbf H\mathbf g}\in\left[\frac1{\lambda_{\max}},\frac1{\lambda_{\min}}\right]$$

(for $\mathbf H\succ0$, by the Rayleigh bounds). In the steepest-curvature direction the safe step is only $1/\lambda_{\max}$. Now follow the consequence over many steps.

> [!MATH]
> **Condition number controls the speed.** Let $f(\mathbf x)=\tfrac12(\mathbf x-\mathbf x^\star)^\top\mathbf H(\mathbf x-\mathbf x^\star)$ with $\mathbf H\succ0$. Then $\nabla f=\mathbf H(\mathbf x-\mathbf x^\star)$, so the error $\mathbf e_t=\mathbf x_t-\mathbf x^\star$ obeys $\mathbf e_{t+1}=(\mathbf I-\epsilon\mathbf H)\mathbf e_t$. In the eigenbasis of $\mathbf H$ every coordinate shrinks independently:
>
> $$ e_{t,i}=(1-\epsilon\lambda_i)^t\,e_{0,i}. $$
>
> **Stability** needs $\lvert1-\epsilon\lambda_i\rvert<1$ for all $i$, i.e. $0<\epsilon<2/\lambda_{\max}$. **Speed** is set by the worst factor $\max_i\lvert1-\epsilon\lambda_i\rvert$. That is smallest when the two extremes balance, $1-\epsilon\lambda_{\min}=\epsilon\lambda_{\max}-1$, so $\epsilon=\frac{2}{\lambda_{\max}+\lambda_{\min}}$, and the best achievable rate is
>
> $$ \rho=\frac{\lambda_{\max}-\lambda_{\min}}{\lambda_{\max}+\lambda_{\min}}=\frac{\kappa-1}{\kappa+1},\qquad\kappa=\frac{\lambda_{\max}}{\lambda_{\min}}. \qquad\blacksquare $$

In general the condition number of a matrix is $\sigma_{\max}/\sigma_{\min}$; for a symmetric positive definite Hessian this is $\lambda_{\max}/\lambda_{\min}$.

**Numbers to remember.** Iterations needed to shrink the error by $10^6$, using the best fixed step: $\kappa=1$: one step; $\kappa=5$: about 35; $\kappa=100$: about 691. For large $\kappa$ it is roughly $\frac{\kappa}{2}\ln(1/\text{tol})$, *linear in $\kappa$*. The picture is a long canyon: the gradient points at the opposite wall, not along the valley, so we zig-zag.

> [!INTUITION]
> One learning rate has to serve every direction. The steep direction dictates its *maximum*; the flat direction suffers from it. Feature scaling, batch normalization, momentum, Adam and Newton's method are five different ways of rounding the canyon (Part 8).

**Newton's method** minimizes the quadratic model exactly: $\mathbf x^\star=\mathbf x_0-\mathbf H^{-1}\mathbf g$. On a positive-definite quadratic it lands in *one* step whatever $\kappa$ is. Two caveats: storing and solving with $\mathbf H$ costs $O(D^2)$ memory and $O(D^3)$ time, and near a saddle point it is *attracted* to the saddle, because dividing by a negative eigenvalue reverses the step.

#### Overflow, underflow and the log-sum-exp trick

A computer keeps finitely many digits. In 32-bit floating point, $e^{89}$ is already `inf` and $e^{-104}$ is already `0`; in 64-bit the limits are about $e^{709.8}$ and $e^{-745}$. Consider

$$\operatorname{softmax}(\mathbf z)_i=\frac{e^{z_i}}{\sum_je^{z_j}}.$$

With $\mathbf z=(1000,1000,1001)$ we get $\infty/\infty=$ `nan`. With $\mathbf z=(-1000,-1000,-999)$ we get $0/0$. Both have the same perfectly ordinary answer.

> [!MATH]
> **Log-sum-exp.** Let $m=\max_jz_j$. Factor out $e^m$:
>
> $$ \log\sum_je^{z_j}=m+\log\sum_je^{z_j-m}. $$
>
> Now every exponent is $\le0$, so nothing overflows, and at least one term equals $e^0=1$, so the sum cannot underflow to zero. The identity is exact, not an approximation. The same shift makes softmax stable, because softmax is unchanged when a constant is subtracted from all its inputs.

For $\mathbf z=(1000,1000,1001)$: subtract $1001$ to get $(e^{-1},e^{-1},1)$ with sum $1.7358$. The softmax is $(0.212,0.212,0.576)$ and the log-sum-exp is $1001+\ln1.7358=1001.55$.

**One more trap.** Even a stable softmax can return a probability that rounds to $0$, whose logarithm is $-\infty$. So compute **log-softmax directly**, $z_i-\operatorname{LSE}(\mathbf z)$, and never `log(softmax(z))`. That is why libraries offer "cross-entropy with logits".

Related identities worth memorizing, with $\zeta(x)=\log(1+e^x)$ the **softplus** and $\sigma$ the logistic sigmoid: $\sigma'(x)=\sigma(x)(1-\sigma(x))$, $\;1-\sigma(x)=\sigma(-x)$, $\;\log\sigma(x)=-\zeta(-x)$, $\;\zeta'(x)=\sigma(x)$, $\;\sigma^{-1}(p)=\log\frac p{1-p}$.

### Step 4 — Algorithmic recipe

```python
import numpy as np

def logsumexp(z, axis=-1, keepdims=False):
    m = np.max(z, axis=axis, keepdims=True)
    s = m + np.log(np.sum(np.exp(z - m), axis=axis, keepdims=True))
    return s if keepdims else np.squeeze(s, axis=axis)

def log_softmax(z, axis=-1):
    return z - logsumexp(z, axis=axis, keepdims=True)

def grad_check(f, grad, x, h=1e-5):
    """Compare an analytic gradient with central differences."""
    num = np.zeros_like(x)
    for i in range(x.size):
        e = np.zeros_like(x); e.flat[i] = h
        num.flat[i] = (f(x + e) - f(x - e)) / (2 * h)
    a = grad(x)
    return np.linalg.norm(a - num) / (np.linalg.norm(a) + np.linalg.norm(num) + 1e-12)
```

1. Derive gradients with differentials; check **shapes** first, then run `grad_check` in 64-bit precision (a relative error around $10^{-7}$ is good).
2. Never form $\mathbf A^{-1}$ to solve $\mathbf A\mathbf x=\mathbf b$. Use a Cholesky factorization for SPD matrices, QR or SVD for least squares.
3. Remember $\kappa(\mathbf X^\top\mathbf X)=\kappa(\mathbf X)^2$: forming the normal equations *squares* the condition number.
4. Standardize features before gradient descent.
5. Work in log space for products of probabilities.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow | Bishop | Murphy |
|---|---|---|---|
| SVD / pseudoinverse | §2.8–2.9, geometric | App. C, §3.1.1 | §12.2.3, via PCA |
| Change of variables | §3.12 | Eq. 1.27, with the warning about modes | §2.6, with polar example |
| Numerics | Ch. 4, the fullest | brief | log-sum-exp in §3.5.3 |
| Conditioning | §4.3.1, with $\kappa=5$ zig-zag | – | §4.6, covariance shrinkage |

Goodfellow is the main source here. The other books assume that the arithmetic works.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> A tiny determinant does **not** mean ill-conditioned. The matrix $0.1\,\mathbf I$ in 100 dimensions has determinant $10^{-100}$ and condition number exactly $1$. Judge by $\kappa$, not by $\det$.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Find $\nabla_{\mathbf w}\left(\lVert\mathbf X\mathbf w-\mathbf y\rVert^2+\lambda\lVert\mathbf w\rVert^2\right)$ and its Hessian. What does $\lambda$ do to $\kappa$?
>
> **A1.** Gradient $2\mathbf X^\top(\mathbf X\mathbf w-\mathbf y)+2\lambda\mathbf w$; Hessian $2(\mathbf X^\top\mathbf X+\lambda\mathbf I)$. Each eigenvalue $s_i$ of $\mathbf X^\top\mathbf X$ becomes $s_i+\lambda$, so $\kappa=\frac{s_{\max}+\lambda}{s_{\min}+\lambda}$ falls. Regularization helps the *optimizer* as well as the statistics.
>
> **Q2.** The step size is $\epsilon=2.1/\lambda_{\max}$. What happens?
>
> **A2.** The factor in the steepest direction is $1-2.1=-1.1$: the error flips sign and grows by 10% per step. The loss diverges with oscillation.

---

## P1.6 — Constrained and Functional Optimization

### Step 1 — Intuition

So far we have been free to walk anywhere. Real problems have fences: probabilities must sum to one, margins must be at least one, budgets are finite. And sometimes the unknown is not a vector but an entire *function*: which density has the largest entropy? Which predictor has the smallest risk? This module extends calculus in both directions.

> [!INTUITION]
> Walk along a path on a hillside. You are at the highest point *of the path* when the path is momentarily level, that is, when the slope of the hill points straight across the path, not along it. "The gradient of $f$ is perpendicular to the constraint" is the whole of Lagrange's method.

### Step 2 — Visual mental model

For an inequality constraint there are two situations only:

- **The fence is not touching you.** The best point is strictly inside. The constraint is *inactive*; you may delete it, and its multiplier is $0$.
- **You are leaning on the fence.** You want to go further and the fence pushes back. The constraint is *active*, and its multiplier is the **force** of the fence.

In both cases *either the slack is zero or the force is zero*. That is complementary slackness. You cannot be pushed by a fence you are not touching.

### Step 3 — Full development

#### Convexity: when local is global

A set is convex if it contains the segment between any two of its points. A function is convex if its domain is a convex set and its chords lie on or above it. For differentiable $f$ this is equivalent to each of the following:

$$f(\mathbf y)\ge f(\mathbf x)+\nabla f(\mathbf x)^\top(\mathbf y-\mathbf x)\quad\forall\mathbf x,\mathbf y,\qquad\text{and (if twice differentiable)}\qquad\nabla^2f(\mathbf x)\succeq0\quad\forall\mathbf x.$$

> [!MATH]
> **Hessian $\succeq0$ implies the tangent-plane inequality.** By Taylor's theorem with exact remainder, there is a point $\mathbf z$ on the segment from $\mathbf x$ to $\mathbf y$ with $f(\mathbf y)=f(\mathbf x)+\nabla f(\mathbf x)^\top(\mathbf y-\mathbf x)+\tfrac12(\mathbf y-\mathbf x)^\top\nabla^2f(\mathbf z)(\mathbf y-\mathbf x)$, and the last term is $\ge0$.
>
> **A stationary point of a convex function is a global minimum.** Put $\nabla f(\mathbf x)=\mathbf 0$ in the inequality: $f(\mathbf y)\ge f(\mathbf x)$ for every $\mathbf y$. $\blacksquare$

*A calculus of convexity.* Non-negative weighted sums, pointwise maxima, and compositions $f(\mathbf A\mathbf x+\mathbf b)$ of convex functions are convex. So least squares, logistic loss, hinge loss and all norms are convex in linear parameters. Deep networks are not convex in their weights.

One caution: strict convexity does not need $\nabla^2f\succ0$ everywhere. The function $x^4$ is strictly convex although its second derivative vanishes at $0$.

#### Lagrange multipliers for equalities

Maximize $f(\mathbf x)$ subject to $g(\mathbf x)=0$. Let $\boldsymbol\epsilon$ be a small move along the constraint surface. Then $0=g(\mathbf x+\boldsymbol\epsilon)\approx\boldsymbol\epsilon^\top\nabla g$, so $\nabla g$ is *normal* to the surface. At a constrained maximum no allowed move improves $f$, so $\boldsymbol\epsilon^\top\nabla f=0$ for all tangent $\boldsymbol\epsilon$ too. Both gradients are normal to the same surface (we assume $\nabla g\ne\mathbf 0$), hence parallel:

$$\nabla f+\lambda\nabla g=\mathbf 0,\qquad\text{i.e. a stationary point of}\quad L(\mathbf x,\lambda)=f(\mathbf x)+\lambda g(\mathbf x).$$

Setting $\partial L/\partial\lambda=0$ returns the constraint.

**Example (Bishop).** Maximize $1-x_1^2-x_2^2$ subject to $x_1+x_2=1$. Then $-2x_1+\lambda=0$, $-2x_2+\lambda=0$, $x_1+x_2=1$ give $x_1=x_2=\tfrac12$ and $\lambda=1$.

**Example you will use for ever: the MLE of a categorical distribution.** Maximize $\sum_kN_k\log\theta_k$ subject to $\sum_k\theta_k=1$. Setting $N_k/\theta_k-\lambda=0$ gives $\theta_k=N_k/\lambda$; summing, $\lambda=N$. So $\hat\theta_k=N_k/N$. The objective is concave, so this is the global maximum. (The constraint $\theta_k\ge0$ looks after itself.)

> [!TEACHER NOTE]
> **What does $\lambda$ mean?** Change the constraint to $g(\mathbf x)=c$ and let $f^\star(c)$ be the optimal value. With $L=f+\lambda(g-c)$ in the maximization form above, $\frac{df^\star}{dc}=-\lambda$. In every sign convention the size of the multiplier is the **shadow price**: how much the optimum changes per unit of relaxation. In the example, moving the line to $x_1+x_2=c$ gives $f^\star(c)=1-c^2/2$, whose derivative at $c=1$ is $-1$. ✓

#### KKT conditions for inequalities

Take the standard form: minimize $f(\mathbf x)$ subject to $g_i(\mathbf x)\le0$ and $h_j(\mathbf x)=0$. The **generalized Lagrangian** is

$$L(\mathbf x,\boldsymbol\mu,\boldsymbol\lambda)=f(\mathbf x)+\sum_i\mu_ig_i(\mathbf x)+\sum_j\lambda_jh_j(\mathbf x),\qquad\mu_i\ge0.$$

*Why does this work?* Consider the inner maximization over multipliers. If $\mathbf x$ is feasible, the best $\boldsymbol\mu$ can do is make $\mu_ig_i=0$, so the maximum equals $f(\mathbf x)$. If some $g_i(\mathbf x)>0$, let $\mu_i\to\infty$ and the maximum is $+\infty$. Therefore

$$\min_{\mathbf x}\;\max_{\boldsymbol\lambda,\,\boldsymbol\mu\ge0}L(\mathbf x,\boldsymbol\mu,\boldsymbol\lambda)=\min_{\mathbf x\text{ feasible}}f(\mathbf x).$$

The fence has become a price. At the solution we have the four **Karush–Kuhn–Tucker conditions**:

| Condition | Formula | In words |
|---|---|---|
| **Stationarity** | $\nabla f+\sum_i\mu_i\nabla g_i+\sum_j\lambda_j\nabla h_j=\mathbf 0$ | the forces balance |
| **Primal feasibility** | $g_i(\mathbf x)\le0,\;h_j(\mathbf x)=0$ | you are inside the fence |
| **Dual feasibility** | $\mu_i\ge0$ | fences push inwards, never pull |
| **Complementary slackness** | $\mu_ig_i(\mathbf x)=0$ | no contact, no force |

*Why the sign $\mu_i\ge0$?* At a boundary minimum, $-\nabla f$ (the direction you want to go) must point *out* of the feasible region, i.e. along $+\nabla g_i$. Hence $-\nabla f=\mu_i\nabla g_i$ with $\mu_i\ge0$. If $\mu_i$ were negative you could walk inwards and still improve.

> [!MATH]
> **For convex problems KKT is sufficient.** Let $f,g_i$ be convex and $h_j$ affine, and let $(\mathbf x^\star,\boldsymbol\mu,\boldsymbol\lambda)$ satisfy KKT. Then $L(\cdot,\boldsymbol\mu,\boldsymbol\lambda)$ is convex in $\mathbf x$ and stationary at $\mathbf x^\star$, so $\mathbf x^\star$ minimizes it. For any feasible $\mathbf x$:
>
> $$ f(\mathbf x^\star)=L(\mathbf x^\star,\boldsymbol\mu,\boldsymbol\lambda)\le L(\mathbf x,\boldsymbol\mu,\boldsymbol\lambda)=f(\mathbf x)+\sum_i\underbrace{\mu_ig_i(\mathbf x)}_{\le0}+\sum_j\underbrace{\lambda_jh_j(\mathbf x)}_{=0}\le f(\mathbf x). $$
>
> The first equality uses complementary slackness and feasibility. $\blacksquare$
>
> **Necessity** needs a mild regularity condition (a *constraint qualification*, such as Slater's: some strictly feasible point exists for a convex problem). Without one, an optimum may fail to have multipliers.

**Worked example.** Minimize $x_1^2+x_2^2$ subject to $x_1+x_2\ge1$. Rewrite as $g=1-x_1-x_2\le0$, so $L=x_1^2+x_2^2+\mu(1-x_1-x_2)$. Stationarity gives $x_1=x_2=\mu/2$.

- *Try $\mu=0$:* $\mathbf x=\mathbf 0$ violates the constraint. ✗
- *So the constraint is active:* $\mu/2+\mu/2=1$, giving $\mu=1\ge0$ ✓, $\mathbf x=(\tfrac12,\tfrac12)$ and $f=\tfrac12$.

Change the constraint to $x_1+x_2\ge-1$: now $\mu=0$, $\mathbf x=\mathbf 0$ satisfies everything, and the fence is irrelevant. "Try each constraint on or off" is the hand method.

**The dual.** Swap min and max: $q(\mu)=\min_{\mathbf x}L=\mu-\mu^2/2$, which is maximal at $\mu=1$ with value $\tfrac12$. It equals the primal optimum: **strong duality**. In general $\max_{\boldsymbol\mu\ge 0}q\le\min f$ (weak duality), with equality for convex problems under Slater's condition. The support vector machine is solved this way, and *support vectors* are precisely the points with $\mu_i>0$ (Part 3).

**A first look at regularization.** Minimizing $J(\mathbf w)$ subject to $\lVert\mathbf w\rVert^2\le c$ gives $\nabla J+2\mu\mathbf w=\mathbf 0$, the same equation as minimizing $J(\mathbf w)+\mu\lVert\mathbf w\rVert^2$. A *constraint* and a *penalty* are two views of one thing. The relation between $c$ and $\mu$ depends on the data.

#### Calculus of variations: optimizing over functions

A **functional** $F[y]$ takes a whole function and returns a number. Entropy is one: $h[p]=-\int p\ln p\,dx$. To find the best function, disturb it by a small multiple $\epsilon\eta(x)$ of an arbitrary shape and demand that nothing changes at first order. The **functional derivative** is defined by

$$F[y+\epsilon\eta]=F[y]+\epsilon\int\frac{\delta F}{\delta y(x)}\,\eta(x)\,dx+O(\epsilon^2).$$

Compare $f(\mathbf x+\epsilon\mathbf v)=f(\mathbf x)+\epsilon\sum_i\frac{\partial f}{\partial x_i}v_i$. It is the same statement, with the sum replaced by an integral. A function is a vector with a continuum of coordinates.

> [!MATH]
> **Euler–Lagrange equation.** Let $F[y]=\int G(y,y',x)\,dx$ with $y$ fixed at the ends, so $\eta=0$ there. Expand to first order and integrate the second term by parts:
>
> $$ \delta F=\epsilon\int\left(\frac{\partial G}{\partial y}\eta+\frac{\partial G}{\partial y'}\eta'\right)dx=\epsilon\int\left(\frac{\partial G}{\partial y}-\frac{d}{dx}\frac{\partial G}{\partial y'}\right)\eta(x)\,dx. $$
>
> The boundary term $\left[\frac{\partial G}{\partial y'}\eta\right]$ vanishes. This must be zero for *every* $\eta$. If the bracket were non-zero near some $x_0$, choose $\eta$ to be a small bump there and get a contradiction. Hence
>
> $$ \frac{\partial G}{\partial y}-\frac{d}{dx}\frac{\partial G}{\partial y'}=0. $$
>
> When $G$ does not involve $y'$, this reduces to $\partial G/\partial y=0$ *pointwise*: optimize at each $x$ separately.

*Check on something you know.* Arc length has $G=\sqrt{1+y'^2}$. Then $\partial G/\partial y=0$, so $y'/\sqrt{1+y'^2}$ is constant, so $y'$ is constant. The shortest path is a straight line.

**Application 1: the best regressor is the conditional mean.** The expected squared loss of a prediction function $f$ is

$$\mathbb E[L]=\iint\left(f(\mathbf x)-y\right)^2p(\mathbf x,y)\,dy\,d\mathbf x.$$

There is no $f'$, so differentiate with respect to $f(\mathbf x)$ at each $\mathbf x$: $2\int(f(\mathbf x)-y)p(\mathbf x,y)\,dy=0$. Solving,

$$f^\star(\mathbf x)=\frac{\int y\,p(\mathbf x,y)\,dy}{p(\mathbf x)}=\mathbb E[y\mid\mathbf x].$$

Nobody assumed linearity, or Gaussian noise. *Squared loss alone* forces the conditional mean, the regression function.

**Application 2: the maximum-entropy density with fixed mean and variance is Gaussian.** Maximize $-\int p\ln p$ subject to $\int p=1$, $\int xp=\mu$ and $\int(x-\mu)^2p=\sigma^2$. The Lagrangian functional has integrand

$$G(p,x)=-p\ln p+\lambda_1p+\lambda_2xp+\lambda_3(x-\mu)^2p.$$

Setting $\partial G/\partial p=0$ gives $-\ln p-1+\lambda_1+\lambda_2x+\lambda_3(x-\mu)^2=0$, so

$$p(x)=\exp\left(-1+\lambda_1+\lambda_2x+\lambda_3(x-\mu)^2\right).$$

The exponent is quadratic. The mean constraint requires symmetry about $\mu$, so $\lambda_2=0$. The variance requires $\lambda_3=-\frac1{2\sigma^2}$, and normalization fixes $\lambda_1$. The result is $\mathcal N(\mu,\sigma^2)$.

> [!MATH]
> **Is it really the maximum? A KL proof.** Let $q$ be any density with the same mean and variance, and let $p=\mathcal N(\mu,\sigma^2)$. Since $\ln p(x)$ is a quadratic in $x$, its expectation depends only on the first two moments, so $\mathbb E_q[\ln p]=\mathbb E_p[\ln p]$. Therefore
>
> $$ 0\le\mathrm{KL}(q\,\Vert\,p)=-h(q)-\mathbb E_q[\ln p]=-h(q)-\mathbb E_p[\ln p]=-h(q)+h(p). $$
>
> So $h(q)\le h(p)$, with equality iff $q=p$. The identical argument works in $D$ dimensions, where $h(p)=\tfrac12\ln\lvert2\pi e\boldsymbol\Sigma\rvert$. $\blacksquare$

| What you know | Maximum-entropy distribution |
|---|---|
| support is $\{1,\dots,K\}$ | uniform |
| support $[a,b]$ | uniform density |
| support $[0,\infty)$, mean | exponential |
| support $\mathbb R$, mean and variance | Gaussian |
| $\mathbb E[\mathbf T(x)]$ for any chosen $\mathbf T$ | exponential family with statistic $\mathbf T$ (P1.8) |

> [!KEY]
> Choosing a Gaussian is not a claim that the world is Gaussian. It says: "I know the mean and the variance, and I refuse to pretend that I know more."

### Step 4 — Algorithmic recipe

1. Put the problem in standard form (minimize; $g_i\le0$; $h_j=0$). Watch the signs.
2. Check convexity. If it is convex, KKT is your certificate of *global* optimality.
3. Write $L$, set $\nabla_{\mathbf x}L=\mathbf 0$ and solve for $\mathbf x$ in terms of the multipliers.
4. Enumerate which constraints are active (by hand), or maximize the dual (by computer).
5. Verify all four conditions, *especially* $\mu_i\ge0$.
6. If the unknown is a function without derivatives in the integrand, optimize pointwise.
7. Practical alternatives: **projected gradient** (step, then project back), or **reparameterize** so that the constraint holds automatically: $\boldsymbol\theta=\operatorname{softmax}(\mathbf z)$ for a simplex, $\sigma=\operatorname{softplus}(s)$ for positivity.

### Step 5 — Cross-book synthesis

| Topic | Bishop App. D, E | Goodfellow §4.4 | Murphy |
|---|---|---|---|
| Setting | *maximize* $f$, constraints $g\ge0$, $L=f+\lambda g$ | *minimize* $f$, constraints $h\le0$, $L=f+\alpha h$ | *minimize*; used for SVMs (§14.5) |
| Style | geometry of normals | min–max game | Lagrangians in passing |
| Variational calculus | the full derivation of Euler–Lagrange | §19.4.2 | avoided: "treat $p$ as a fixed-length vector" |

The two sign conventions agree: in both, $\lambda,\alpha\ge0$ and the product with the constraint vanishes. Write down which one you are using before every calculation.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **A stationary point of the Lagrangian is generally a saddle of $L$**, not a minimum: it is a minimum in $\mathbf x$ and a maximum in the multipliers. Running plain gradient descent on $(\mathbf x,\lambda)$ jointly will wander off.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Find the maximum-entropy density on $[0,\infty)$ with mean $\theta$.
>
> **A1.** Stationarity: $-\ln p-1+\lambda_1+\lambda_2x=0$, so $p\propto e^{\lambda_2x}$ with $\lambda_2<0$. Normalization and the mean give $p(x)=\frac1\theta e^{-x/\theta}$.
>
> **Q2.** At a solution you find $\mu_3=0$ and $g_3(\mathbf x^\star)=0$. Contradiction?
>
> **A2.** No. Complementary slackness allows both to vanish: the fence touches you without pushing. This is a *degenerate* constraint.

---

## P1.7 — Parameter Estimation: MLE, MAP and Full Bayes

### Step 1 — Intuition

You toss an unfamiliar coin three times and see three heads. What is the probability that the next toss is heads?

- The **maximum-likelihood** friend says: "$3/3=1$. Tails is impossible." Mathematically flawless; practically absurd.
- The **MAP** friend says: "Coins are usually roughly fair. I'll take the most plausible value given both facts: $0.8$."
- The **Bayesian** friend says: "I don't know $\theta$. I'll keep *every* value in play, weighted by its plausibility, and average the predictions: $0.71$."

They all use the same likelihood. They differ in how much of their uncertainty they are willing to throw away.

> [!INTUITION]
> MLE asks "which parameter makes my data least surprising?" MAP asks "which parameter is most plausible, given my data and my experience?" Full Bayes refuses to answer the question "which parameter?" at all, because you never wanted the parameter. You wanted the prediction.

### Step 2 — Visual mental model

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart TD
    D["Data D<br/>+ likelihood p(D given theta)"]
    MLE["MLE<br/>one point: argmax of likelihood<br/>3 heads in 3 tosses: 1.00"]
    MAP["MAP<br/>one point: argmax of likelihood x prior<br/>3 heads, Beta(2,2) prior: 0.80"]
    POST["Full posterior<br/>a whole curve over theta<br/>Beta(5,2)"]
    PRED["Posterior predictive<br/>average over the curve<br/>P(next is heads) = 0.714"]
    D -->|"trust data only"| MLE
    MLE -->|"add a prior"| MAP
    MAP -->|"keep the whole curve, not only its peak"| POST
    POST -->|"integrate theta out"| PRED
    PRED -.->|"as N grows, all agree"| MLE
```

*The estimation spectrum. Moving down, we discard less uncertainty and usually pay more computation. With plenty of data (and a prior that does not rule out the truth) the three meet again.*

### Step 3 — Full development

#### Maximum likelihood

For i.i.d. data the log-likelihood is $\ell(\boldsymbol\theta)=\sum_n\log p(x_n\mid\boldsymbol\theta)$ and $\hat{\boldsymbol\theta}_{MLE}=\arg\max\ell$. We take logs because products of many small numbers underflow, because sums are easy to differentiate, and because $\log$ does not move the maximum.

We proved in P1.4 that maximizing $\ell$ minimizes $\mathrm{KL}(\hat p_{data}\,\Vert\,p_\theta)$. By the law of large numbers, $\frac1N\ell(\boldsymbol\theta)\to\mathbb E_{p^\star}[\log p_\theta(x)]$, so with much data MLE seeks the member of the family *closest in forward KL to the truth*, even when the truth is outside the family.

**Two loss functions derived, not invented.**

> [!MATH]
> **Gaussian noise gives least squares.** Let $y_n=f(\mathbf x_n;\mathbf w)+\varepsilon_n$ with $\varepsilon_n\sim\mathcal N(0,\sigma^2)$ independent. Then
>
> $$ -\log p(\mathbf y\mid\mathbf X,\mathbf w)=\frac{1}{2\sigma^2}\sum_{n}\left(y_n-f(\mathbf x_n;\mathbf w)\right)^2+\frac N2\log(2\pi\sigma^2). $$
>
> Whatever $\sigma^2$ is, the best $\mathbf w$ minimizes the sum of squares.
>
> **Bernoulli labels give cross-entropy.** Let $p(y_n=1\mid\mathbf x_n)=\pi_n(\mathbf w)$. Then
>
> $$ -\log p(\mathbf y\mid\mathbf X,\mathbf w)=-\sum_n\left[y_n\log\pi_n+(1-y_n)\log(1-\pi_n)\right]. $$

So a loss function is a *statement about noise* in disguise. Laplace noise would give absolute error; Student-$t$ noise would give a loss that nearly ignores outliers.

**MLE for a univariate Gaussian, and its bias.** Setting derivatives to zero: $\hat\mu=\bar x$ and $\hat\sigma^2=\frac1N\sum_n(x_n-\bar x)^2$. This variance is systematically too small:

> [!MATH]
> **$\mathbb E[\hat\sigma^2_{MLE}]=\frac{N-1}N\sigma^2$.** Add and subtract $\mu$:
>
> $$ \sum_n(x_n-\bar x)^2=\sum_n(x_n-\mu)^2-N(\bar x-\mu)^2. $$
>
> Take expectations: $N\sigma^2-N\cdot\frac{\sigma^2}N=(N-1)\sigma^2$. Divide by $N$. $\blacksquare$
>
> The fitted mean sits in the middle of *these* points, so they look closer together than they are. We spent one degree of freedom on $\bar x$. Dividing by $N-1$ repairs the bias.

With $N=2$ the MLE underestimates the variance by half on average. Bishop reads it as overfitting in its simplest form.

#### MAP

$$\hat{\boldsymbol\theta}_{MAP}=\arg\max_{\boldsymbol\theta}\left[\log p(\mathcal D\mid\boldsymbol\theta)+\log p(\boldsymbol\theta)\right].$$

The extra term is a regularizer. A Gaussian prior $\mathcal N(\mathbf 0,\tau^2\mathbf I)$ on weights with Gaussian noise gives $\frac1{2\sigma^2}\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\frac{1}{2\tau^2}\lVert\mathbf w\rVert^2$: ridge regression with $\lambda=\sigma^2/\tau^2$ (Part 2). *Noisy data or a tight prior mean strong regularization.*

MAP is convenient, but Murphy lists its weaknesses, and they are serious:

1. **No uncertainty.** A point is not a distribution, so predictions are over-confident.
2. **The mode can be untypical.** A density may have a tall, needle-thin spike that contains almost no probability, and in high dimensions the mode is far from typical samples (P1.3).
3. **It is not invariant to reparameterization.** Let the posterior for $\mu\in[0,1]$ be uniform, so that every $\mu$ is a mode. Put $\theta=\sqrt\mu$. By the change-of-variables rule $p(\theta)=2\theta$, whose mode is $\theta=1$, i.e. $\mu=1$. Put instead $\phi=1-\sqrt{1-\mu}$. Then $p(\phi)=2(1-\phi)$, whose mode is $\phi=0$, i.e. $\mu=0$. Same beliefs, opposite answers.

The MLE *is* invariant, since a likelihood is a function and not a density. The posterior mean is not invariant in general, but it answers a definite question (minimize expected squared error, P1.10). Probabilities and predictions from the full posterior are invariant.

#### Full Bayes

$$p(\boldsymbol\theta\mid\mathcal D)=\frac{p(\mathcal D\mid\boldsymbol\theta)\,p(\boldsymbol\theta)}{p(\mathcal D)},\qquad p(x_{new}\mid\mathcal D)=\int p(x_{new}\mid\boldsymbol\theta)\,p(\boldsymbol\theta\mid\mathcal D)\,d\boldsymbol\theta.$$

The second formula, the **posterior predictive**, is the point of the exercise. The integral is usually hard; Part 6 is about approximating it. Here we study the beautiful cases where algebra does the job.

A prior is **conjugate** to a likelihood if the posterior is in the same family as the prior.

##### Beta–Binomial

The likelihood of $N_1$ heads and $N_0$ tails is $\theta^{N_1}(1-\theta)^{N_0}$. Take $p(\theta)=\operatorname{Beta}(\theta\mid a,b)=\frac{1}{B(a,b)}\theta^{a-1}(1-\theta)^{b-1}$. Multiply:

$$p(\theta\mid\mathcal D)\propto\theta^{N_1+a-1}(1-\theta)^{N_0+b-1}\quad\Rightarrow\quad\theta\mid\mathcal D\sim\operatorname{Beta}(a+N_1,\;b+N_0).$$

No integral was computed: we *recognized* the shape. The hyperparameters $a,b$ act as **pseudo-counts** of imaginary tosses. Let $n_0=a+b$ be the prior's equivalent sample size and $m=a/n_0$ its mean. Then

$$\mathbb E[\theta\mid\mathcal D]=\frac{a+N_1}{n_0+N}=w\,m+(1-w)\,\hat\theta_{MLE},\qquad w=\frac{n_0}{n_0+N}.$$

The posterior mean is a *compromise* between prior and data, and the prior's vote fades like $1/N$. Also

$$\hat\theta_{MAP}=\frac{a+N_1-1}{a+b+N-2},\qquad\operatorname{var}[\theta\mid\mathcal D]\approx\frac{\hat\theta(1-\hat\theta)}N\ \text{for large }N.$$

So the posterior standard deviation shrinks like $1/\sqrt N$, and we are most uncertain when $\hat\theta=\frac12$.

**Posterior predictive for one toss:** $P(\text{heads}\mid\mathcal D)=\int\theta\,p(\theta\mid\mathcal D)\,d\theta=\mathbb E[\theta\mid\mathcal D]$. With a uniform prior, $a=b=1$, this is **Laplace's rule of succession** $\frac{N_1+1}{N+2}$.

**Now the coin.** Prior $\operatorname{Beta}(2,2)$, data 3 heads and 0 tails, posterior $\operatorname{Beta}(5,2)$:

| | value | P(next toss heads) | P(next *two* tosses heads) |
|---|---|---|---|
| MLE | $1$ | $1.000$ | $1.000$ |
| MAP | $\frac{4}{5}$ | $0.800$ | $0.640$ |
| Posterior mean, plugged in | $\frac57$ | $0.714$ | $0.510$ |
| **Full predictive** | – | $0.714$ | $\frac{5\cdot6}{7\cdot8}=0.536$ |

Look at the last column. For one toss, plugging in the posterior mean equals the full answer. For *two* tosses it does not: $\mathbb E[\theta^2]=\mathbb E[\theta]^2+\operatorname{var}[\theta]$. The first head is *evidence* that the coin favours heads, so it raises the probability of the second. Only the full predictive knows that.

> [!KEY]
> The **zero-count problem** (or black-swan paradox): "never seen" is not "impossible". The MLE assigns probability exactly zero to anything absent from the training set, and one such event makes the likelihood of an entire test set zero. Pseudo-counts are the cure.

##### Dirichlet–Multinomial

For $K$ outcomes with counts $N_k$, the prior $\operatorname{Dir}(\boldsymbol\theta\mid\boldsymbol\alpha)\propto\prod_k\theta_k^{\alpha_k-1}$ on the simplex gives

$$\boldsymbol\theta\mid\mathcal D\sim\operatorname{Dir}(\alpha_1+N_1,\dots,\alpha_K+N_K),\qquad P(X=k\mid\mathcal D)=\frac{\alpha_k+N_k}{\alpha_0+N},\quad\alpha_0=\sum_k\alpha_k.$$

The MAP estimate follows from the Lagrange computation of P1.6 with $N_k$ replaced by $N_k+\alpha_k-1$: $\hat\theta_k=\frac{N_k+\alpha_k-1}{N+\alpha_0-K}$ (when all numerators are non-negative).

**Example (Murphy).** From a nursery rhyme with a 10-word vocabulary we count mary 2, lamb 4, little 4, big 0, fleece 1, white 1, black 0, snow 1, rain 0, unknown 4 ($N=17$). With $\alpha_k=1$, the predictive probability of "lamb" is $\frac{5}{27}$, and of the never-seen "rain" $\frac1{27}$, not zero. This is add-one smoothing, and it returns in Naive Bayes (Part 2) and language models (Part 10).

##### The multivariate Gaussian: maximum likelihood

$$\mathcal N(\mathbf x\mid\boldsymbol\mu,\boldsymbol\Sigma)=\frac{1}{(2\pi)^{D/2}\lvert\boldsymbol\Sigma\rvert^{1/2}}\exp\left(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\right).$$

*Geometry.* With $\boldsymbol\Sigma=\sum_i\lambda_i\mathbf u_i\mathbf u_i^\top$ the exponent is $-\frac12\sum_iy_i^2/\lambda_i$, where $y_i=\mathbf u_i^\top(\mathbf x-\boldsymbol\mu)$. The contours are ellipsoids with axes $\mathbf u_i$ and half-lengths proportional to $\sqrt{\lambda_i}$. The quantity $\Delta^2=(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)$ is the squared **Mahalanobis distance**: Euclidean distance after rotating and rescaling the ellipsoid into a sphere.

> [!MATH]
> **MLE.** Use the precision $\boldsymbol\Lambda=\boldsymbol\Sigma^{-1}$ and the *trace trick* $\mathbf a^\top\boldsymbol\Lambda\mathbf a=\operatorname{tr}(\boldsymbol\Lambda\mathbf a\mathbf a^\top)$. Up to a constant,
>
> $$ \ell(\boldsymbol\mu,\boldsymbol\Lambda)=\frac N2\log\lvert\boldsymbol\Lambda\rvert-\frac12\operatorname{tr}\left(\boldsymbol\Lambda\mathbf S_\mu\right),\qquad\mathbf S_\mu=\sum_n(\mathbf x_n-\boldsymbol\mu)(\mathbf x_n-\boldsymbol\mu)^\top. $$
>
> *Mean:* $\nabla_{\boldsymbol\mu}\ell=\boldsymbol\Lambda\sum_n(\mathbf x_n-\boldsymbol\mu)=\mathbf 0$ gives $\hat{\boldsymbol\mu}=\bar{\mathbf x}$.
>
> *Covariance:* by the table in P1.5, $\nabla_{\boldsymbol\Lambda}\ell=\frac N2\boldsymbol\Lambda^{-1}-\frac12\mathbf S_\mu=\mathbf 0$, so $\hat{\boldsymbol\Sigma}=\frac1N\sum_n(\mathbf x_n-\bar{\mathbf x})(\mathbf x_n-\bar{\mathbf x})^\top$. Since $\log\lvert\boldsymbol\Lambda\rvert$ is concave in $\boldsymbol\Lambda$, this is the maximum. $\blacksquare$

If $N\le D$, $\hat{\boldsymbol\Sigma}$ is singular (after centring, its rank is at most $N-1$) and the density does not even exist. There are $D(D+3)/2$ free parameters; for $D=100$ that is 5150. This is why we need priors, or structure, on covariances.

##### Marginals and conditionals of a Gaussian

This is the most reused result in the whole guide: Gaussian processes (Part 3), factor analysis (Part 5), Kalman filters (Part 6) and diffusion models (Part 11) are all applications.

Partition

$$\mathbf x=\begin{pmatrix}\mathbf x_1\\\mathbf x_2\end{pmatrix},\quad\boldsymbol\mu=\begin{pmatrix}\boldsymbol\mu_1\\\boldsymbol\mu_2\end{pmatrix},\quad\boldsymbol\Sigma=\begin{pmatrix}\boldsymbol\Sigma_{11}&\boldsymbol\Sigma_{12}\\\boldsymbol\Sigma_{21}&\boldsymbol\Sigma_{22}\end{pmatrix}.$$

> [!KEY]
> **Marginal:** $\;p(\mathbf x_2)=\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$. Just read off the block.
>
> **Conditional:** $\;p(\mathbf x_1\mid\mathbf x_2)=\mathcal N(\boldsymbol\mu_{1\mid2},\boldsymbol\Sigma_{1\mid2})$ with
>
> $$ \boldsymbol\mu_{1\mid2}=\boldsymbol\mu_1+\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}(\mathbf x_2-\boldsymbol\mu_2),\qquad\boldsymbol\Sigma_{1\mid2}=\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}. $$

The matrix $\boldsymbol\Sigma/\boldsymbol\Sigma_{22}:=\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ is the **Schur complement** of $\boldsymbol\Sigma_{22}$.

> [!MATH]
> **Proof by decorrelation.** Subtract from $\mathbf x_1$ the part that $\mathbf x_2$ predicts linearly: let $\mathbf z=\mathbf x_1-\mathbf B\mathbf x_2$ with $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$. Then
>
> $$ \operatorname{cov}[\mathbf z,\mathbf x_2]=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0. $$
>
> The pair $(\mathbf z,\mathbf x_2)$ is a linear map of a Gaussian, so it is jointly Gaussian, and for jointly Gaussian vectors zero covariance means **independence**. So conditioning on $\mathbf x_2$ does not change the law of $\mathbf z$. Now $\mathbf x_1=\mathbf z+\mathbf B\mathbf x_2$, hence
>
> $$ \mathbb E[\mathbf x_1\mid\mathbf x_2]=\mathbb E[\mathbf z]+\mathbf B\mathbf x_2=\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2+\mathbf B\mathbf x_2, $$
>
> $$ \operatorname{cov}[\mathbf x_1\mid\mathbf x_2]=\operatorname{cov}[\mathbf z]=\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top=\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}. $$
>
> The last three terms of the middle expression are each $\pm\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$, and one net copy with a minus sign remains. $\blacksquare$

There is a second route to the same formulas, worth knowing for its by-products.

> [!MATH]
> **The same result by block elimination** (Murphy's route, which also yields the matrix inversion lemma). For $\mathbf M=\begin{pmatrix}\mathbf E&\mathbf F\\\mathbf G&\mathbf H\end{pmatrix}$ with $\mathbf H$ invertible,
>
> $$ \begin{pmatrix}\mathbf I&-\mathbf F\mathbf H^{-1}\\\mathbf 0&\mathbf I\end{pmatrix}\mathbf M\begin{pmatrix}\mathbf I&\mathbf 0\\-\mathbf H^{-1}\mathbf G&\mathbf I\end{pmatrix}=\begin{pmatrix}\mathbf M/\mathbf H&\mathbf 0\\\mathbf 0&\mathbf H\end{pmatrix},\qquad\mathbf M/\mathbf H=\mathbf E-\mathbf F\mathbf H^{-1}\mathbf G. $$
>
> Taking determinants gives $\lvert\mathbf M\rvert=\lvert\mathbf M/\mathbf H\rvert\,\lvert\mathbf H\rvert$. Inverting gives $\mathbf M^{-1}$, whose top-left block is $(\mathbf M/\mathbf H)^{-1}$. Eliminating with $\mathbf E$ instead and equating the two expressions for that block gives the **Sherman–Morrison–Woodbury formula**
>
> $$ (\mathbf E-\mathbf F\mathbf H^{-1}\mathbf G)^{-1}=\mathbf E^{-1}+\mathbf E^{-1}\mathbf F(\mathbf H-\mathbf G\mathbf E^{-1}\mathbf F)^{-1}\mathbf G\mathbf E^{-1}. $$

**Read the conditional like a sentence.** *New mean = old mean + gain × surprise.* The surprise is $\mathbf x_2-\boldsymbol\mu_2$; the gain $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$ is a regression coefficient. The conditional covariance is never larger than $\boldsymbol\Sigma_{11}$ and *does not depend on the observed value*, only on the fact of having observed.

**Example.** Unit variances, correlation $\rho=0.8$, and we observe $x_2=1$: $\;\mu_{1\mid2}=0.8$, $\;\sigma^2_{1\mid2}=1-0.64=0.36$. The estimate is pulled *less* than the full way (0.8, not 1). That is Galton's **regression towards the mean**.

**Precision (information) form.** Let $\boldsymbol\Lambda=\boldsymbol\Sigma^{-1}$ and $\boldsymbol\xi=\boldsymbol\Lambda\boldsymbol\mu$. Then $p(\mathbf x_1\mid\mathbf x_2)$ has precision simply $\boldsymbol\Lambda_{11}$ and mean $\boldsymbol\mu_1-\boldsymbol\Lambda_{11}^{-1}\boldsymbol\Lambda_{12}(\mathbf x_2-\boldsymbol\mu_2)$.

| Operation | easy in moment form $(\boldsymbol\mu,\boldsymbol\Sigma)$ | easy in information form $(\boldsymbol\xi,\boldsymbol\Lambda)$ |
|---|---|---|
| marginalize | ✓ read a block | Schur complement |
| condition | Schur complement | ✓ read a block |
| multiply two densities | messy | ✓ add $\boldsymbol\xi$'s and $\boldsymbol\Lambda$'s |

> [!PITFALL]
> $\boldsymbol\Lambda_{11}\ne\boldsymbol\Sigma_{11}^{-1}$ in general. The first is the inverse of the *conditional* covariance, the second of the *marginal* one. And $\Lambda_{ij}=0$ means that $x_i,x_j$ are independent **given all the others**, whereas $\Sigma_{ij}=0$ means that they are independent outright.

##### Linear Gaussian systems: Bayes' rule for Gaussians

Let $\mathbf x$ be hidden and $\mathbf y$ a noisy linear measurement:

$$p(\mathbf x)=\mathcal N(\boldsymbol\mu_x,\boldsymbol\Sigma_x),\qquad p(\mathbf y\mid\mathbf x)=\mathcal N(\mathbf A\mathbf x+\mathbf b,\boldsymbol\Sigma_y).$$

> [!KEY]
> $$ p(\mathbf y)=\mathcal N\left(\mathbf A\boldsymbol\mu_x+\mathbf b,\;\boldsymbol\Sigma_y+\mathbf A\boldsymbol\Sigma_x\mathbf A^\top\right) $$
>
> $$ p(\mathbf x\mid\mathbf y)=\mathcal N(\boldsymbol\mu_{x\mid y},\boldsymbol\Sigma_{x\mid y}),\qquad\boldsymbol\Sigma_{x\mid y}^{-1}=\boldsymbol\Sigma_x^{-1}+\mathbf A^\top\boldsymbol\Sigma_y^{-1}\mathbf A $$
>
> $$ \boldsymbol\mu_{x\mid y}=\boldsymbol\Sigma_{x\mid y}\left[\mathbf A^\top\boldsymbol\Sigma_y^{-1}(\mathbf y-\mathbf b)+\boldsymbol\Sigma_x^{-1}\boldsymbol\mu_x\right] $$

*Derivation.* Write $\mathbf y=\mathbf A\mathbf x+\mathbf b+\boldsymbol\varepsilon$ with independent noise. The marginal follows from the rules for means and covariances of linear maps. For the posterior, collect the terms in $\mathbf x$ in $\log p(\mathbf x)+\log p(\mathbf y\mid\mathbf x)$. The quadratic part is $-\frac12\mathbf x^\top(\boldsymbol\Sigma_x^{-1}+\mathbf A^\top\boldsymbol\Sigma_y^{-1}\mathbf A)\mathbf x$, which identifies the posterior precision. The linear part is $\mathbf x^\top[\boldsymbol\Sigma_x^{-1}\boldsymbol\mu_x+\mathbf A^\top\boldsymbol\Sigma_y^{-1}(\mathbf y-\mathbf b)]$, which must equal $\mathbf x^\top\boldsymbol\Sigma_{x\mid y}^{-1}\boldsymbol\mu_{x\mid y}$. This technique is called **completing the square**. $\blacksquare$

*In words: precisions add, and means are averaged with precision as weight.*

**The scalar case.** Prior $\mu\sim\mathcal N(\mu_0,\sigma_0^2)$, data $x_n\sim\mathcal N(\mu,\sigma^2)$ with $\sigma^2$ known:

$$\frac{1}{\sigma_N^2}=\frac1{\sigma_0^2}+\frac N{\sigma^2},\qquad\mu_N=\sigma_N^2\left(\frac{\mu_0}{\sigma_0^2}+\frac{N\bar x}{\sigma^2}\right).$$

*A thermometer.* Yesterday's forecast says $20\pm2$ degrees ($\sigma_0^2=4$). Three readings with $\sigma^2=1$ average $22$. The precision is $0.25+3=3.25$ and the mean is $(0.25\cdot20+3\cdot22)/3.25=21.85$, with standard deviation $0.55$. The next *reading* has variance $\sigma_N^2+\sigma^2=1.31$: uncertainty about the parameter plus noise in the world.

**A two-dimensional surprise.** Let $x_1,x_2\sim\mathcal N(0,1)$ be independent and measure only their sum, $y=x_1+x_2+\varepsilon$ with $\varepsilon\sim\mathcal N(0,1)$, obtaining $y=3$. The posterior precision is $\begin{pmatrix}2&1\\1&2\end{pmatrix}$, the covariance $\frac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$ and the mean $(1,1)$. The two variables were independent and have become **negatively correlated**: if one is larger, the other must be smaller. This "explaining away" returns in graphical models (Part 6).

##### Unknown covariance: Wishart and inverse-Wishart

What prior is conjugate for a precision matrix? The likelihood in $\boldsymbol\Lambda$ is $\lvert\boldsymbol\Lambda\rvert^{N/2}\exp(-\frac12\operatorname{tr}(\boldsymbol\Lambda\mathbf S_\mu))$. The prior of the same shape is the **Wishart**, the matrix version of the Gamma:

$$\operatorname{Wi}(\boldsymbol\Lambda\mid\mathbf W,\nu)\propto\lvert\boldsymbol\Lambda\rvert^{(\nu-D-1)/2}\exp\left(-\tfrac12\operatorname{tr}(\boldsymbol\Lambda\mathbf W^{-1})\right),\quad\nu>D-1,\quad\mathbb E[\boldsymbol\Lambda]=\nu\mathbf W.$$

It has a physical meaning: if $\mathbf z_1,\dots,\mathbf z_\nu\sim\mathcal N(\mathbf 0,\mathbf W)$, then the scatter matrix $\sum_i\mathbf z_i\mathbf z_i^\top\sim\operatorname{Wi}(\mathbf W,\nu)$. If $\boldsymbol\Lambda$ is Wishart, $\boldsymbol\Sigma=\boldsymbol\Lambda^{-1}$ is **inverse-Wishart**, $p(\boldsymbol\Sigma)\propto\lvert\boldsymbol\Sigma\rvert^{-(\nu+D+1)/2}\exp(-\frac12\operatorname{tr}(\mathbf S_0\boldsymbol\Sigma^{-1}))$ with $\mathbf S_0=\mathbf W^{-1}$.

With known mean, multiplying by the likelihood simply adds: $\nu_N=\nu_0+N$ and $\mathbf S_N=\mathbf S_0+\mathbf S_\mu$. The prior is *imaginary scatter from imaginary observations*. The posterior mode is

$$\hat{\boldsymbol\Sigma}_{MAP}=\frac{\mathbf S_0+\mathbf S_\mu}{\nu_0+D+1+N}=\lambda\,\boldsymbol\Sigma_0+(1-\lambda)\,\hat{\boldsymbol\Sigma}_{MLE},$$

$$N_0=\nu_0+D+1,\qquad\lambda=\frac{N_0}{N_0+N},\qquad\boldsymbol\Sigma_0=\frac{\mathbf S_0}{N_0}.$$

This is **covariance shrinkage**. It is invertible even when $N<D$, and its condition number is far better than the MLE's. A common choice is $\boldsymbol\Sigma_0=\operatorname{diag}(\hat{\boldsymbol\Sigma}_{MLE})$: keep the variances and shrink the correlations.

##### Both unknown: normal–inverse-Wishart

The conjugate prior is $p(\boldsymbol\mu,\boldsymbol\Sigma)=\mathcal N(\boldsymbol\mu\mid\mathbf m_0,\frac1{\kappa_0}\boldsymbol\Sigma)\,\operatorname{IW}(\boldsymbol\Sigma\mid\mathbf S_0,\nu_0)$, where $\kappa_0$ counts imaginary observations of the mean and $\nu_0$ of the covariance. The update is

$$\kappa_N=\kappa_0+N,\qquad\nu_N=\nu_0+N,\qquad\mathbf m_N=\frac{\kappa_0\mathbf m_0+N\bar{\mathbf x}}{\kappa_N},$$

$$\mathbf S_N=\mathbf S_0+\sum_n(\mathbf x_n-\bar{\mathbf x})(\mathbf x_n-\bar{\mathbf x})^\top+\frac{\kappa_0N}{\kappa_0+N}(\bar{\mathbf x}-\mathbf m_0)(\bar{\mathbf x}-\mathbf m_0)^\top.$$

The last term is the subtle one. If the data mean is far from the prior mean, that *disagreement* is itself evidence for a larger spread. It comes from completing the square: $N(\bar{\mathbf x}-\boldsymbol\mu)(\cdot)^\top+\kappa_0(\boldsymbol\mu-\mathbf m_0)(\cdot)^\top=\kappa_N(\boldsymbol\mu-\mathbf m_N)(\cdot)^\top+\frac{\kappa_0N}{\kappa_N}(\bar{\mathbf x}-\mathbf m_0)(\cdot)^\top$, where $(\cdot)$ repeats the preceding vector.

##### The Student-$t$: what you get by admitting that you do not know the variance

> [!MATH]
> **A Gaussian with Gamma-distributed precision is a Student-$t$.** Let $x\mid\tau\sim\mathcal N(\mu,\tau^{-1})$ and $\tau\sim\operatorname{Ga}(a,b)$ (rate $b$). Integrate $\tau$ out:
>
> $$ p(x)=\int_0^\infty\frac{b^a\tau^{a-1}e^{-b\tau}}{\Gamma(a)}\sqrt{\frac\tau{2\pi}}\,e^{-\frac\tau2(x-\mu)^2}d\tau=\frac{b^a}{\Gamma(a)\sqrt{2\pi}}\cdot\frac{\Gamma(a+\frac12)}{\left(b+\frac12(x-\mu)^2\right)^{a+1/2}}, $$
>
> using $\int_0^\infty\tau^{c-1}e^{-\beta\tau}d\tau=\Gamma(c)/\beta^c$. With $\nu=2a$ and $\lambda=a/b$ this is
>
> $$ \operatorname{St}(x\mid\mu,\lambda,\nu)=\frac{\Gamma(\frac{\nu+1}2)}{\Gamma(\frac\nu2)}\left(\frac\lambda{\pi\nu}\right)^{1/2}\left[1+\frac{\lambda(x-\mu)^2}\nu\right]^{-\frac{\nu+1}2}. \qquad\blacksquare $$

So a Student-$t$ is an *infinite mixture of Gaussians* with one centre and many widths. Its tails fall like a power, not like $e^{-x^2}$: an outlier is explained by a wide component instead of by dragging the mean. That is **robustness**. $\nu=1$ is the Cauchy (no mean at all); $\nu\to\infty$ is the Gaussian. For $\nu>2$ the variance is $\frac{\nu}{\nu-2}\lambda^{-1}$, so $\lambda$ is *not* the inverse variance.

**In $D$ dimensions** the same integral gives $\operatorname{St}(\mathbf x\mid\boldsymbol\mu,\boldsymbol\Lambda,\nu)\propto[1+\Delta^2/\nu]^{-(\nu+D)/2}$. The posterior predictive of the normal–inverse-Wishart model is of this type: a Gaussian model with *honest* uncertainty makes heavy-tailed predictions. With the non-informative prior $p(\mu,\sigma^2)\propto1/\sigma^2$ in one dimension,

$$\frac{\mu-\bar x}{s/\sqrt N}\;\Big|\;\mathcal D\;\sim\;t_{N-1},\qquad s^2=\frac{1}{N-1}\sum_n(x_n-\bar x)^2.$$

*Example.* Data $4.8,5.1,5.4,5.7$: $\bar x=5.25$, $s^2=0.15$, and the central 95% interval is $5.25\pm3.182\sqrt{0.15/4}=5.25\pm0.62$. Using the normal's $1.96$ would give $\pm0.38$, far too confident for four points.

##### Angles: the von Mises distribution

Two wind directions, $1^\circ$ and $359^\circ$. Their arithmetic mean is $180^\circ$, the exact opposite of the truth. Periodic data live on a circle, so average *points on the circle*:

$$\bar\theta=\operatorname{atan2}\left(\sum_n\sin\theta_n,\;\sum_n\cos\theta_n\right).$$

For $1^\circ,359^\circ$: the sines cancel, the cosines are positive, and $\bar\theta=0^\circ$. ✓

Take a 2-D isotropic Gaussian with mean at radius $r_0$ and angle $\theta_0$, and look at it only on the unit circle. The exponent $-\frac{1}{2\sigma^2}\left(1+r_0^2-2r_0\cos(\theta-\theta_0)\right)$ leaves

$$p(\theta\mid\theta_0,m)=\frac{1}{2\pi I_0(m)}\exp\left(m\cos(\theta-\theta_0)\right),\qquad m=\frac{r_0}{\sigma^2},$$

the **von Mises** distribution, the "circular normal", with $I_0$ a Bessel function. Here $m$ is a concentration, like a precision. The MLE of $\theta_0$ is exactly the $\bar\theta$ above, and $\hat m$ solves $\frac{I_1(\hat m)}{I_0(\hat m)}=\frac1N\sum_n\cos(\theta_n-\bar\theta)$.

### Step 4 — Algorithmic recipe

1. Write the likelihood. Identify the **sufficient statistics**: counts, sums, sums of squares.
2. If a conjugate prior exists, choose it by asking "how many imaginary observations, with which average?"
3. Update by adding. Report the posterior, not only its centre.
4. Predict with the posterior predictive.
5. Without conjugacy: MAP plus a Laplace approximation (P1.9), or variational/sampling methods (Part 6).
6. Rule of thumb: if $N$ is large *relative to the number of parameters*, MLE is fine. If not, regularize, and prefer averaging.

| Likelihood | Conjugate prior | Posterior update | Posterior predictive |
|---|---|---|---|
| Bernoulli/Binomial | $\operatorname{Beta}(a,b)$ | add successes, failures | Beta-Binomial |
| Categorical/Multinomial | $\operatorname{Dir}(\boldsymbol\alpha)$ | add counts | $\frac{\alpha_k+N_k}{\alpha_0+N}$ |
| Gaussian, $\mu$ unknown | Gaussian | precisions add | Gaussian |
| Gaussian, $\boldsymbol\Sigma$ unknown | inverse-Wishart (Wishart on $\boldsymbol\Lambda$) | add scatter | Student-$t$ |
| Gaussian, both unknown | normal–inverse-Wishart | as above | Student-$t$ |

### Step 5 — Cross-book synthesis

| Book | Emphasis | Watch for |
|---|---|---|
| Mitchell Ch. 6 | MAP over *discrete* hypotheses; proves that least squares and cross-entropy are MLEs | "$h_{ML}$" means maximum likelihood, not machine learning |
| Bishop Ch. 2 | conjugacy and completing the square | parameterizes by precision $\beta$, $\boldsymbol\Lambda$ |
| Murphy Ch. 3–4 | fullest treatment: Dirichlet, NIW, Student-$t$, shrinkage | $\operatorname{IW}(\mathbf S,\nu)$ is written with $\mathbf S$ in the role of the Wishart scale, so his $\mathbf S_0^{-1}$ appears in the first slot |
| Goodfellow §5.5–5.6 | MLE as KL minimization; Bayes as an alternative | writes a *covariance* as $\boldsymbol\Lambda_0$ in §5.6 |

> [!TEACHER NOTE]
> Goodfellow et al. remark that maximum likelihood is "the best estimator asymptotically" and that no consistent estimator has a lower MSE for large samples. Read this with its conditions: a correctly specified, regular model with a fixed number of parameters. For finite samples it is false, as the James–Stein estimator in P1.10 shows spectacularly.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **A prior of exactly zero can never be undone.** If $p(\theta)=0$ somewhere, no amount of data can move the posterior there. Cromwell's rule: leave a little probability for being wrong.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** A new restaurant has 2 reviews, both positive. An old one has 90 positive out of 100. Which do you prefer, under a uniform prior?
>
> **A1.** Posterior means: $\frac{3}{4}=0.75$ against $\frac{91}{102}=0.892$. The MLE ranking ($1.00$ against $0.90$) is reversed.
>
> **Q2.** In the thermometer example, what happens as $\sigma_0^2\to\infty$?
>
> **A2.** The prior precision vanishes: $\mu_N\to\bar x$ and $\sigma_N^2\to\sigma^2/N$. A flat prior reproduces the MLE and its standard error *in this model*.
>
> **Q3.** Why does the conditional covariance not depend on the value of $\mathbf x_2$, and would this hold for a non-Gaussian joint?
>
> **A3.** Because $\mathbf z=\mathbf x_1-\mathbf B\mathbf x_2$ is *independent* of $\mathbf x_2$. This is special to the Gaussian. In general, zero correlation does not give independence, and conditional variances do vary with the observed value.

---

## P1.8 — The Exponential Family and Conjugate Duality

### Step 1 — Intuition

By now you may feel a certain *déjà vu*. Every MLE matched an average. Every conjugate update added counts. The logistic sigmoid and the softmax appeared without being invited. This is no coincidence. Bernoulli, categorical, Gaussian, Poisson, Gamma, Beta, Dirichlet and Wishart are all *one* distribution wearing different clothes. Learn that one, and you have learnt them all.

### Step 2 — Visual mental model

Think of a volume control. Start from a base measure $h(x)$. Choose features $\mathbf T(x)$ that you care about. Turn the dial $\boldsymbol\eta$: outcomes with large $\boldsymbol\eta^\top\mathbf T(x)$ get louder. Finally rescale so that the total is one. The logarithm of the rescaling factor is a single convex function $A(\boldsymbol\eta)$, and **this one function knows all the moments**.

### Step 3 — Full development

#### Definition

$$p(x\mid\boldsymbol\eta)=h(x)\exp\left(\boldsymbol\eta^\top\mathbf T(x)-A(\boldsymbol\eta)\right),\qquad A(\boldsymbol\eta)=\log\int h(x)\exp\left(\boldsymbol\eta^\top\mathbf T(x)\right)dx.$$

- $\boldsymbol\eta$: **natural** (canonical) parameters.
- $\mathbf T(x)$: **sufficient statistics**, everything the data have to say about $\boldsymbol\eta$.
- $A(\boldsymbol\eta)$: **log-partition** (cumulant) function; $Z=e^A$.
- $h(x)$: base measure, not involving $\boldsymbol\eta$.

#### Three conversions

**Bernoulli.** $\mu^x(1-\mu)^{1-x}=\exp\left(x\log\frac{\mu}{1-\mu}+\log(1-\mu)\right)$. So $\eta=\log\frac\mu{1-\mu}$, the *log-odds*; inverting, $\mu=\sigma(\eta)$. And $A(\eta)=-\log(1-\mu)=\log(1+e^\eta)$. **The sigmoid is not a design choice. It is what the Bernoulli's mean looks like in natural coordinates.**

**Categorical.** With $\theta_K=1-\sum_{k<K}\theta_k$, $\eta_k=\log(\theta_k/\theta_K)$ for $k<K$ and $\eta_K=0$. Inverting gives $\theta_k=e^{\eta_k}/\sum_je^{\eta_j}$, the **softmax**, and $A=\log\sum_ke^{\eta_k}$, our log-sum-exp.

**Gaussian.** Expand $-\frac{1}{2\sigma^2}(x-\mu)^2$:

$$\mathbf T(x)=\begin{pmatrix}x\\x^2\end{pmatrix},\quad\boldsymbol\eta=\begin{pmatrix}\mu/\sigma^2\\-1/(2\sigma^2)\end{pmatrix},\quad A(\boldsymbol\eta)=-\frac{\eta_1^2}{4\eta_2}-\frac12\log(-2\eta_2),\quad h=\frac1{\sqrt{2\pi}}.$$

*Check:* $-\eta_1^2/(4\eta_2)=\mu^2/(2\sigma^2)$ and $-\frac12\log(1/\sigma^2)=\log\sigma$. ✓

**Not in the family:** the uniform on $[0,\theta]$ (its support moves with the parameter) and the Student-$t$ with unknown location (its log-density cannot be written as a finite sum of parameter × statistic).

#### The log-partition function generates moments

> [!MATH]
> **Theorem.** $\nabla A(\boldsymbol\eta)=\mathbb E[\mathbf T(x)]$ and $\nabla^2A(\boldsymbol\eta)=\operatorname{Cov}[\mathbf T(x)]$.
>
> **First derivative.** Differentiate under the integral (allowed in the interior of the parameter space):
>
> $$ \nabla A=\frac{\int\mathbf T(x)h(x)e^{\boldsymbol\eta^\top\mathbf T(x)}dx}{\int h(x)e^{\boldsymbol\eta^\top\mathbf T(x)}dx}=\int\mathbf T(x)\,h(x)e^{\boldsymbol\eta^\top\mathbf T(x)-A(\boldsymbol\eta)}dx=\mathbb E[\mathbf T(x)]. $$
>
> **Second derivative.** Note $\nabla_{\boldsymbol\eta}\,p(x\mid\boldsymbol\eta)=p(x\mid\boldsymbol\eta)\left(\mathbf T(x)-\nabla A\right)$. Hence
>
> $$ \nabla^2A=\int p(x\mid\boldsymbol\eta)\,\mathbf T(x)\left(\mathbf T(x)-\mathbb E[\mathbf T]\right)^\top dx=\mathbb E[\mathbf T\mathbf T^\top]-\mathbb E[\mathbf T]\,\mathbb E[\mathbf T]^\top=\operatorname{Cov}[\mathbf T(x)]. \qquad\blacksquare $$

**Corollary.** A covariance matrix is PSD, so **$A$ is convex**, and the log-likelihood $\boldsymbol\eta^\top\sum_n\mathbf T(x_n)-NA(\boldsymbol\eta)$ is *concave*. There are no bad local optima. (If the statistics are linearly independent, the family is **minimal**, $A$ is strictly convex, and the solution is unique when it exists.)

*Check on Bernoulli:* $A=\log(1+e^\eta)$, $A'=\sigma(\eta)=\mu$, $A''=\sigma(\eta)(1-\sigma(\eta))=\mu(1-\mu)$. ✓ Mean and variance by differentiation, with no sums.

#### Maximum likelihood is moment matching

$$\nabla_{\boldsymbol\eta}\,\ell=\sum_n\mathbf T(x_n)-N\nabla A(\boldsymbol\eta)=\mathbf 0\quad\Longrightarrow\quad\mathbb E_{\hat{\boldsymbol\eta}}[\mathbf T(x)]=\frac1N\sum_{n=1}^{N}\mathbf T(x_n).$$

*Choose the parameters for which the model's average statistics equal the data's.* Every MLE in P1.7 is an instance. Replacing the empirical average by $\mathbb E_p[\mathbf T]$ proves that minimizing *forward* KL onto an exponential family matches moments, as promised in P1.4.

The data enter only through $\sum_n\mathbf T(x_n)$, a vector whose size does not depend on $N$. You may throw the dataset away. The Pitman–Koopman–Darmois theorem says that, under regularity conditions including fixed support, *only* exponential families have this property. (The uniform on $[0,\theta]$ has the sufficient statistic $\max_nx_n$ and is not a counterexample, because its support moves.)

#### Maximum entropy produces the exponential family

Suppose all we know is $\mathbb E[T_k(x)]=\tau_k$ for some features. Maximize entropy relative to a base measure $h$, $-\sum_xp(x)\log\frac{p(x)}{h(x)}$, under these constraints and normalization. The Lagrangian stationarity condition is

$$-\log\frac{p(x)}{h(x)}-1+\lambda_0+\sum_k\eta_kT_k(x)=0\quad\Longrightarrow\quad p(x)=h(x)\exp\left(\boldsymbol\eta^\top\mathbf T(x)-A(\boldsymbol\eta)\right).$$

The natural parameters *are* the Lagrange multipliers. Each $\eta_k$ is the price of its constraint. Exactly the KL proof of P1.6 shows that this is the global maximum: $\log(p/h)$ is linear in $\mathbf T$, so its expectation is the same under every distribution satisfying the constraints.

**Worked example (Jaynes' die).** A die is thrown many times and the average is $4.5$ instead of $3.5$. Nothing else is known. Assign probabilities. The answer is $p_k\propto e^{\eta k}$ with $\eta$ chosen so that the mean is $4.5$. Numerically $\eta=0.371$ and

$$\mathbf p=(0.054,\;0.079,\;0.114,\;0.165,\;0.240,\;0.348).$$

The entropy is $1.614$ nats, down from $\ln6=1.792$. We tilted the die just enough to explain the average, and not a bit more.

#### Conjugate priors, once and for all

The likelihood is $\propto\exp\left(\boldsymbol\eta^\top\sum_n\mathbf T(x_n)-NA(\boldsymbol\eta)\right)$. A prior of the same shape is

$$p(\boldsymbol\eta\mid\nu_0,\bar{\boldsymbol\tau}_0)\propto\exp\left(\nu_0\,\boldsymbol\eta^\top\bar{\boldsymbol\tau}_0-\nu_0A(\boldsymbol\eta)\right).$$

It looks like $\nu_0$ **pseudo-observations whose average statistic is $\bar{\boldsymbol\tau}_0$**. Multiplying, with $\bar{\mathbf T}=\frac1N\sum_n\mathbf T(x_n)$:

$$\nu_N=\nu_0+N,\qquad\bar{\boldsymbol\tau}_N=\frac{\nu_0\bar{\boldsymbol\tau}_0+N\bar{\mathbf T}}{\nu_0+N}.$$

Every update in the table of P1.7 is this one line. *Bernoulli check:* the prior is $\propto e^{\nu_0\bar\tau_0\eta}(1+e^\eta)^{-\nu_0}=\mu^{\nu_0\bar\tau_0}(1-\mu)^{\nu_0(1-\bar\tau_0)}$ as a function of $\eta$. The Jacobian $d\eta/d\mu=1/(\mu(1-\mu))$ turns it into $\operatorname{Beta}\left(\nu_0\bar\tau_0,\;\nu_0(1-\bar\tau_0)\right)$ as a density for $\mu$.

> [!TEACHER NOTE]
> Murphy's corresponding example (§9.2.5.5) obtains $\alpha=\tau_0+1$, $\beta=\nu_0-\tau_0+1$ instead. Both are correct. He writes the conjugate *shape* directly as a density over $\theta$; we wrote it as a density over $\eta$ and transformed. The difference of $1$ is the Jacobian, a good reminder that "the same prior" depends on the coordinates.

**The marginal likelihood comes free.** If $Z(\nu,\boldsymbol\tau)$ normalizes the prior, with $\boldsymbol\tau=\nu\bar{\boldsymbol\tau}$, then $p(\mathcal D)=\left[\prod_nh(x_n)\right]Z(\nu_N,\boldsymbol\tau_N)/Z(\nu_0,\boldsymbol\tau_0)$. *Evidence = posterior normalizer ÷ prior normalizer.* We use it in P1.9.

#### A preview of duality

We have two coordinate systems: natural parameters $\boldsymbol\eta$ and **mean parameters** $\boldsymbol\mu=\mathbb E[\mathbf T(x)]=\nabla A(\boldsymbol\eta)$. The bridge between them is the **convex conjugate**

$$A^*(\boldsymbol\mu)=\sup_{\boldsymbol\eta}\left[\boldsymbol\eta^\top\boldsymbol\mu-A(\boldsymbol\eta)\right].$$

> [!MATH]
> **$A^*$ is the negative entropy** (taken relative to $h$). The supremum is attained where $\boldsymbol\mu=\nabla A(\boldsymbol\eta)$, that is, at the matching natural parameter. Then
>
> $$ A^*(\boldsymbol\mu)=\boldsymbol\eta^\top\boldsymbol\mu-A(\boldsymbol\eta)=\mathbb E_{\boldsymbol\eta}\left[\boldsymbol\eta^\top\mathbf T(x)-A(\boldsymbol\eta)\right]=\mathbb E_{\boldsymbol\eta}\left[\log\frac{p(x\mid\boldsymbol\eta)}{h(x)}\right]. $$
>
> For $h=1$ this is exactly $-\mathbb H(p)$. $\blacksquare$

*Bernoulli:* maximizing $\eta\mu-\log(1+e^\eta)$ gives $\eta=\log\frac\mu{1-\mu}$ and $A^*(\mu)=\mu\log\mu+(1-\mu)\log(1-\mu)$. Minus the binary entropy, as promised.

Since $A$ is convex (and closed), applying the conjugate twice returns it:

$$A(\boldsymbol\eta)=\sup_{\boldsymbol\mu}\left[\boldsymbol\eta^\top\boldsymbol\mu-A^*(\boldsymbol\mu)\right].$$

> [!KEY]
> The intractable sum hidden in $A(\boldsymbol\eta)$ has become an **optimization problem**: expected score plus entropy, maximized over achievable means. Restrict the search to a tractable set and you get a lower bound. That sentence *is* variational inference (Part 6), and the bound is the ELBO.

One more identity links back to P1.4. For two members of the same family,

$$\mathrm{KL}(p_{\boldsymbol\eta_1}\Vert\,p_{\boldsymbol\eta_2})=A(\boldsymbol\eta_2)-A(\boldsymbol\eta_1)-\nabla A(\boldsymbol\eta_1)^\top(\boldsymbol\eta_2-\boldsymbol\eta_1).$$

The KL divergence is the *gap between the convex function $A$ and its tangent plane* (a **Bregman divergence**). Non-negativity and asymmetry are now visible at a glance.

### Step 4 — Algorithmic recipe

1. Write $\log p(x\mid\boldsymbol\theta)$. Group terms as (function of $\boldsymbol\theta$) × (function of $x$).
2. Read off $\boldsymbol\eta$, $\mathbf T$ and $h$; whatever remains is $-A$.
3. Differentiate $A$ for the mean and covariance.
4. MLE: average $\mathbf T$ and invert $\nabla A$. Streaming data: keep only $N$ and $\sum\mathbf T$.
5. Conjugate prior: choose $\nu_0$ (how many pseudo-observations) and $\bar{\boldsymbol\tau}_0$ (their average).
6. Modelling with little knowledge: choose features, impose their averages, and use maximum entropy.

### Step 5 — Cross-book synthesis

| | Bishop §2.4 | Murphy §9.2 | Goodfellow |
|---|---|---|---|
| Form | $h(\mathbf x)g(\boldsymbol\eta)\exp(\boldsymbol\eta^\top\mathbf u(\mathbf x))$ | $h(\mathbf x)\exp(\boldsymbol\theta^\top\boldsymbol\phi(\mathbf x)-A(\boldsymbol\theta))$ | energy form $\frac1Z e^{-E(\mathbf x)}$ (Ch. 16) |
| Dictionary | $A=-\ln g$ | $\boldsymbol\theta$ is natural here | $\boldsymbol\eta^\top\mathbf T=-E$ |
| Moments | $-\nabla\ln g(\boldsymbol\eta)=\mathbb E[\mathbf u]$ | $\nabla A=\mathbb E[\boldsymbol\phi]$, $\nabla^2A=\operatorname{cov}[\boldsymbol\phi]$ | – |
| Extra | conjugate prior $(\boldsymbol\chi,\nu)$ | maximum-entropy derivation; GLMs | sigmoid and softmax as output units |

Generalized linear models, which let $\boldsymbol\eta=\mathbf w^\top\mathbf x$, live in Part 2.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Over-complete parameterizations.** If you use all $K$ logits of a softmax, adding a constant to every logit changes nothing, so $\boldsymbol\eta$ is not identifiable and $\nabla^2A$ is singular. Usually harmless for prediction; fatal if you try to invert a Hessian or a Fisher matrix.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Put the Poisson $p(x\mid\lambda)=\lambda^xe^{-\lambda}/x!$ in canonical form and find its mean and variance from $A$.
>
> **A1.** $h=1/x!$, $T=x$, $\eta=\log\lambda$, $A=\lambda=e^\eta$. Then $A'=A''=e^\eta=\lambda$: mean and variance are both $\lambda$.
>
> **Q2.** The data are all heads, $N_1=N$. What does moment matching say about $\hat\eta$?
>
> **A2.** We need $\sigma(\hat\eta)=1$, which no finite $\eta$ satisfies: the MLE is at infinity. The same thing happens in logistic regression with separable data (Part 2). A conjugate prior repairs it.

---

## P1.9 — Bayesian Statistics and Model Comparison

### Step 1 — Intuition

In P1.7 we were uncertain about a *parameter inside* a model. Now we are uncertain about the model itself. Is the coin fair or bent? Degree 3 or degree 9? Two clusters or five?

The naive answer, "choose the model that fits best", always picks the most flexible one. The Bayesian answer contains a surprise: **if you apply probability theory honestly, simplicity is rewarded automatically.** No penalty term is needed.

> [!INTUITION]
> A flexible model is a fortune-teller who says: "Tomorrow it may rain, snow, shine or hail." They are never wrong, and you should not be impressed. A simple model says "It will rain." If it rains, the bold prophet deserves more credit, because they *risked* more. Marginal likelihood is exactly this accounting of credit.

### Step 2 — Visual mental model

![Bayesian Occam's Razor and Marginal Likelihood](figures/fig04_bayesian_occams_razor.png)

*Figure 1.4. Each model spreads one unit of probability over all possible datasets. The simple $M_1$ bets on a few; the complex $M_3$ spreads itself thinly over many. At the observed $\mathcal D_0$ the intermediate model $M_2$ gives the highest evidence: $M_1$ hardly allows such data, and $M_3$ wasted most of its probability elsewhere.*

The crucial fact is $\sum_{\mathcal D'}p(\mathcal D'\mid M)=1$ for every model. Nobody gets extra probability to spend. *Being able to explain everything costs you.*

### Step 3 — Full development

#### Summarizing a posterior: credible intervals

A $100(1-\alpha)\%$ **credible interval** is a region $C$ with $P(\theta\in C\mid\mathcal D)=1-\alpha$. Two common kinds:

- the **central** interval cuts $\alpha/2$ from each tail;
- the **highest posterior density (HPD)** region contains the $1-\alpha$ mass with the *highest* density. For a unimodal posterior it is the shortest interval.

For $\operatorname{Beta}(3,9)$ (2 heads in 10 tosses, uniform prior), the central 95% interval is $(0.060,0.518)$ and the HPD $(0.041,0.484)$. The central one excludes some points that are *more* plausible than points it includes. With two separated modes, the HPD can be two separate intervals, which is honest.

#### Credible versus confidence: they answer different questions

| | Bayesian credible interval | Frequentist confidence interval |
|---|---|---|
| What is random? | $\theta$ (our knowledge of it) | the interval, through the data |
| Statement | "given *this* data, $\theta$ is in $C$ with probability 0.95" | "the *procedure* covers the true $\theta$ in 95% of repeated experiments" |
| Needs a prior? | yes | no |
| Conditions on | the observed data | nothing: it averages over data you did not see |

Usually the numbers are similar, and in some cases identical: a Gaussian mean with a flat prior. But not always.

> [!MATH]
> **A legal but silly confidence interval (Berger's example, via Murphy).** Two draws are independent, each equal to $\theta$ or $\theta+1$ with probability $\frac12$. Let $m=\min(x_1,x_2)$ and report $[m,m]$.
>
> *Coverage:* the report is wrong only if both draws are $\theta+1$, with probability $\frac14$. So it is a valid 75% confidence interval.
>
> *But look at the data.* If $(x_1,x_2)=(39,40)$, then $\theta=39$ with certainty, yet the report says "75%". If $(39,39)$, then $\theta$ is $38$ or $39$, each with probability $\frac12$ under a flat prior, yet the report again says "75%".

The guarantee concerns the long run, and the data in your hand may tell you that you are in an unusually lucky or unlucky case.

#### Marginal likelihood, and two ways to understand Occam's razor

For a model $M$ with parameters $\boldsymbol\theta$, the **evidence** (marginal likelihood) is

$$p(\mathcal D\mid M)=\int p(\mathcal D\mid\boldsymbol\theta,M)\,p(\boldsymbol\theta\mid M)\,d\boldsymbol\theta,\qquad p(M\mid\mathcal D)\propto p(\mathcal D\mid M)\,p(M).$$

It is the *average* likelihood under the prior. The maximum likelihood takes the best case; the evidence takes the average case.

**View 1: sequential prediction.** By the chain rule,

$$p(\mathcal D\mid M)=p(x_1\mid M)\,p(x_2\mid x_1,M)\cdots p(x_N\mid x_{1:N-1},M).$$

Each factor predicts the next point *before seeing it*. Evidence is a built-in, sequential form of validation. An overfitting model would predict the later points badly.

**View 2: the Occam factor.** Suppose the likelihood is sharply peaked at $\hat w$ with width $\Delta w_{post}$, and the prior is flat with width $\Delta w_{prior}$, so $p(w)=1/\Delta w_{prior}$. Then for one parameter

$$p(\mathcal D\mid M)\approx p(\mathcal D\mid\hat w)\cdot\underbrace{\frac{\Delta w_{post}}{\Delta w_{prior}}}_{\text{Occam factor }<1}.$$

With $K$ parameters of similar ratio,

$$\ln p(\mathcal D\mid M)\approx\ln p(\mathcal D\mid\hat{\mathbf w})+K\ln\frac{\Delta w_{post}}{\Delta w_{prior}}.$$

As the model grows, the first term **increases** (a better best fit) while the second falls roughly in proportion to $K$. The optimum lies in between.

> [!TEACHER NOTE]
> In Bishop's discussion of this formula (§3.4) the text says that the first term "will typically *decrease*" with complexity. The logic of the paragraph, and the mathematics, require *increase*: a richer nested model can never have a lower maximum likelihood. Trust the derivation.

**Worked example: is the coin fair?** Let $M_0:\theta=\frac12$ and $M_1:\theta\sim U(0,1)$. For a particular sequence with $h$ heads in $N$ tosses,

$$p(\mathcal D\mid M_0)=2^{-N},$$

$$p(\mathcal D\mid M_1)=\int_0^1\theta^h(1-\theta)^{N-h}d\theta=B(h+1,N-h+1)=\frac{h!\,(N-h)!}{(N+1)!}.$$

For $N=5$:

| Heads $h$ | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| $p(\mathcal D\mid M_1)$ | 1/6 | 1/30 | 1/60 | 1/60 | 1/30 | 1/6 |
| $p(\mathcal D\mid M_0)$ | 1/32 | 1/32 | 1/32 | 1/32 | 1/32 | 1/32 |
| Bayes factor $BF_{1,0}$ | 5.33 | 1.07 | 0.53 | 0.53 | 1.07 | 5.33 |

$M_1$ can always fit at least as well as $M_0$ (choose $\theta=h/N$), yet at $h=2$ or $3$ the evidence prefers the *simple* coin by nearly 2 to 1. That is Occam's razor falling out of an integral.

#### Bayes factors

$$\underbrace{\frac{p(M_1\mid\mathcal D)}{p(M_0\mid\mathcal D)}}_{\text{posterior odds}}=\underbrace{\frac{p(\mathcal D\mid M_1)}{p(\mathcal D\mid M_0)}}_{BF_{1,0}}\times\underbrace{\frac{p(M_1)}{p(M_0)}}_{\text{prior odds}}.$$

| $BF_{1,0}$ (Jeffreys' rough scale) | Reading |
|---|---|
| $>100$ | decisive for $M_1$ |
| 10 – 100 | strong |
| 3 – 10 | moderate |
| 1 – 3 | barely worth a mention |
| below 1 | the same scale, in favour of $M_0$ |

Unlike a $p$-value, a Bayes factor can provide evidence *for* the null.

**On average, the truth wins.** If the data come from $M_1$, then $\mathbb E_{\mathcal D\sim M_1}\left[\ln\frac{p(\mathcal D\mid M_1)}{p(\mathcal D\mid M_0)}\right]=\mathrm{KL}\left(p(\mathcal D\mid M_1)\Vert\,p(\mathcal D\mid M_0)\right)\ge0$. Individual datasets can mislead; the average cannot. The assumption is that the truth is among the candidates.

#### Laplace approximation: evidence when the integral is hard

> [!MATH]
> Let $E(\boldsymbol\theta)=-\log p(\mathcal D,\boldsymbol\theta)$, let $\hat{\boldsymbol\theta}$ be its minimizer (the MAP estimate) and $\mathbf H=\nabla^2E(\hat{\boldsymbol\theta})$, with $K$ parameters. The gradient vanishes at the minimum, so a second-order Taylor expansion gives
>
> $$ p(\mathcal D)=\int e^{-E(\boldsymbol\theta)}d\boldsymbol\theta\approx e^{-E(\hat{\boldsymbol\theta})}\int e^{-\frac12(\boldsymbol\theta-\hat{\boldsymbol\theta})^\top\mathbf H(\boldsymbol\theta-\hat{\boldsymbol\theta})}d\boldsymbol\theta=e^{-E(\hat{\boldsymbol\theta})}(2\pi)^{K/2}\lvert\mathbf H\rvert^{-1/2}. $$
>
> Taking logs,
>
> $$ \log p(\mathcal D)\approx\log p(\mathcal D\mid\hat{\boldsymbol\theta})+\underbrace{\log p(\hat{\boldsymbol\theta})+\tfrac K2\log2\pi-\tfrac12\log\lvert\mathbf H\rvert}_{\text{log Occam factor}}. $$

As a by-product, the posterior is approximated by $\mathcal N(\hat{\boldsymbol\theta},\mathbf H^{-1})$.

**From Laplace to BIC in two lines.** With i.i.d. data, $\mathbf H\approx N\bar{\mathbf H}$ where $\bar{\mathbf H}$ is a fixed per-example matrix, so $\log\lvert\mathbf H\rvert\approx K\log N+\log\lvert\bar{\mathbf H}\rvert$. Drop everything that does not grow with $N$:

$$\log p(\mathcal D)\approx\log p(\mathcal D\mid\hat{\boldsymbol\theta})-\frac K2\log N.$$

This is the **Bayesian Information Criterion**. By contrast, **AIC** uses $\log p(\mathcal D\mid\hat{\boldsymbol\theta}_{MLE})-K$, derived from predictive accuracy instead of evidence; for $\log N>2$, BIC punishes parameters harder. Part 2 applies both.

**Check it on a coin.** $N=20$, $h=14$, uniform prior, so $\hat\theta=0.7$ and $H=N/(\hat\theta(1-\hat\theta))$:

| Method | $\log p(\mathcal D\mid M_1)$ |
|---|---|
| exact, $\log B(15,7)$ | $-13.610$ |
| Laplace | $-13.577$ |
| BIC | $-13.715$ |

Laplace is within 0.03 nats with twenty tosses. Compared with the fair coin, $20\log\frac12=-13.863$, the exact Bayes factor is $e^{0.253}=1.29$: 14 heads in 20 is *barely worth a mention*.

#### The Jeffreys–Lindley paradox

A Bayes factor is sensitive to the width of the prior, and in a way that parameter inference is not. Let $x_n\sim\mathcal N(\theta,\sigma^2)$, $M_0:\theta=0$, and $M_1:\theta\sim\mathcal N(0,\tau^2)$. The evidence depends on the data only through $\bar x$ (other factors cancel). Under $M_0$, $\bar x\sim\mathcal N(0,\sigma^2/N)$; under $M_1$, by the linear-Gaussian rule, $\bar x\sim\mathcal N(0,\tau^2+\sigma^2/N)$. With $z=\sqrt N\bar x/\sigma$ and $r=N\tau^2/\sigma^2$,

$$BF_{0,1}=\sqrt{1+r}\;\exp\left(-\frac{z^2}2\cdot\frac r{1+r}\right).$$

Now fix $z=1.96$, "just significant at 5%", with $\tau=\sigma$, and let $N$ grow:

| $N$ | $BF_{0,1}$ | $P(M_0\mid\mathcal D)$ with even prior odds |
|---|---|---|
| 100 | 1.5 | 0.60 |
| 10 000 | 14.7 | 0.94 |
| 1 000 000 | 146 | 0.99 |

The $p$-value says "reject the null" every time. The Bayes factor says that the null is *strongly supported*. Both are computed correctly. With $N=10^6$, $z=1.96$ means $\bar x\approx0.002\sigma$: an effect so tiny that $M_1$, which expected effects of size about $\sigma$, finds it very surprising.

And if $\tau\to\infty$, a "maximally vague" prior, $BF_{0,1}\to\infty$ *whatever the data are*. With improper priors it is even worse: a prior $p(\theta)=c$ has an arbitrary constant $c$, and that constant does not cancel in the ratio.

> [!PITFALL]
> **Never use improper or absurdly vague priors on parameters that appear in only one of two models being compared.** They are often harmless for *estimating* parameters and meaningless for *comparing models*. (An improper prior on a parameter shared by both models is usually acceptable, because the constant cancels.)

#### Choosing priors

**Uninformative priors.** "Uniform" sounds neutral, but in which coordinates? A flat prior on $\theta$ is not flat on $\log\theta$. Jeffreys asked for a rule giving the *same* prior whatever the parameterization:

> [!MATH]
> **Jeffreys prior:** $p(\theta)\propto\sqrt{I(\theta)}$, where $I(\theta)=\mathbb E\left[\left(\frac{d}{d\theta}\log p(x\mid\theta)\right)^2\right]$ is the Fisher information.
>
> **Invariance.** Let $\phi=\phi(\theta)$ be monotone. By the chain rule $\frac{d\log p}{d\theta}=\frac{d\log p}{d\phi}\frac{d\phi}{d\theta}$, so $I(\theta)=I(\phi)\left(\frac{d\phi}{d\theta}\right)^2$ and
>
> $$ \sqrt{I(\theta)}=\sqrt{I(\phi)}\left\lvert\frac{d\phi}{d\theta}\right\rvert. $$
>
> This is exactly the change-of-variables rule for densities. Applying the rule in $\theta$ and transforming gives the same prior as applying it in $\phi$. $\blacksquare$

- *Bernoulli:* the score is $\frac x\theta-\frac{1-x}{1-\theta}=\frac{x-\theta}{\theta(1-\theta)}$, whose second moment is $\frac{\theta(1-\theta)}{\theta^2(1-\theta)^2}=\frac1{\theta(1-\theta)}$. So $p(\theta)\propto\theta^{-1/2}(1-\theta)^{-1/2}$, a $\operatorname{Beta}(\frac12,\frac12)$.
- *Location parameter* (such as a Gaussian mean): $p(\mu)\propto1$, by translation invariance.
- *Scale parameter* (such as $\sigma$): $p(\sigma)\propto1/\sigma$, uniform on $\log\sigma$. The intervals 1–10 and 10–100 get equal weight, so metres or kilometres make no difference.

The last two are improper; make sure that the *posterior* is proper.

**Robust priors.** Suppose you believe that $\theta$ has median $0$ and quartiles $\pm1$. Both $\mathcal N(0,2.19)$ (variance $2.19$) and a standard Cauchy fit this belief. Now observe a single $x=5$ from $\mathcal N(\theta,1)$. The Gaussian prior gives posterior mean $3.43$. The Cauchy gives $4.56$. The heavy tail *concedes* when data and prior conflict; the Gaussian insists on compromise.

**Mixtures of conjugate priors.** "Probably fair, but perhaps biased towards heads": $p(\theta)=\frac12\operatorname{Beta}(20,20)+\frac12\operatorname{Beta}(30,10)$. The posterior is again a mixture, in which each component is updated as usual and *its weight is multiplied by its evidence*. After 20 heads and 10 tails:

$$p(\theta\mid\mathcal D)=0.346\,\operatorname{Beta}(\theta\mid40,30)+0.654\,\operatorname{Beta}(\theta\mid50,20).$$

> [!TEACHER NOTE]
> Murphy §5.4.4.1 prints these posterior components and weights but states the second prior component as $\operatorname{Beta}(10,10)$. That cannot produce $\operatorname{Beta}(50,20)$. I recomputed the example: $\operatorname{Beta}(30,10)$ reproduces both the components and the weights $0.346/0.654$.

#### Hierarchical models and empirical Bayes

Where do $a,b,\tau^2$ come from? Often from *related problems*. You must estimate cancer rates in many towns, some with only a hundred inhabitants. Estimating each alone is noisy, while pooling them all ignores real differences. The middle way: put a prior on the towns, $\theta_d\sim p(\theta\mid\boldsymbol\eta)$, and learn $\boldsymbol\eta$ from *all* of them.

$$\boldsymbol\eta\to\boldsymbol\theta\to\mathcal D.$$

Small towns **borrow statistical strength** from large ones.

| Method | What is computed |
|---|---|
| Maximum likelihood | $\hat{\boldsymbol\theta}=\arg\max p(\mathcal D\mid\boldsymbol\theta)$ |
| MAP | $\hat{\boldsymbol\theta}=\arg\max p(\mathcal D\mid\boldsymbol\theta)p(\boldsymbol\theta\mid\boldsymbol\eta)$ |
| **ML-II (empirical Bayes)** | $\hat{\boldsymbol\eta}=\arg\max\int p(\mathcal D\mid\boldsymbol\theta)p(\boldsymbol\theta\mid\boldsymbol\eta)d\boldsymbol\theta$ |
| MAP-II | the same, times $p(\boldsymbol\eta)$ |
| **Full Bayes** | $p(\boldsymbol\theta,\boldsymbol\eta\mid\mathcal D)\propto p(\mathcal D\mid\boldsymbol\theta)p(\boldsymbol\theta\mid\boldsymbol\eta)p(\boldsymbol\eta)$ |

The further down, the more Bayesian: more integration and less optimization, so less overfitting.

**Worked shrinkage.** Let $x_d\sim\mathcal N(\theta_d,\sigma^2)$ and $\theta_d\sim\mathcal N(m,\tau^2)$. Integrating out $\theta_d$ gives $x_d\sim\mathcal N(m,\sigma^2+\tau^2)$. So ML-II sets $\hat m=\bar x$ and $\hat\tau^2=\left(\frac1D\sum_d(x_d-\bar x)^2-\sigma^2\right)_+$. The posterior mean is then

$$\hat\theta_d=\hat B\,\bar x+(1-\hat B)\,x_d,\qquad\hat B=\frac{\sigma^2}{\sigma^2+\hat\tau^2}.$$

With five schools scoring $(0,4,8,12,16)$ and $\sigma^2=16$: $\bar x=8$, the observed variance is $32$, so $\hat\tau^2=16$, $\hat B=0.5$, and the estimates become $(4,6,8,10,12)$. *Half of the visible spread was noise.* Extreme results are pulled in most, in absolute terms. In Murphy's baseball example (18 players, predicting the rest of the season from the first 45 at-bats) this kind of shrinkage cuts the mean squared error by more than a factor of three.

> [!TEACHER NOTE]
> Empirical Bayes uses the data twice, once to choose the prior and once to update it. With many groups this does little harm. With few groups it understates uncertainty, and a hyper-prior is safer.

#### Minimum description length

Take $-\log_2$ of MAP over discrete hypotheses (Mitchell §6.6):

$$h_{MAP}=\arg\min_{h}\left[\underbrace{-\log_2P(h)}_{\text{bits to describe }h}+\underbrace{-\log_2P(\mathcal D\mid h)}_{\text{bits to describe the data, given }h}\right].$$

By Shannon's theorem these are the lengths of the messages under *optimal codes*. The **MDL principle** says: choose the hypothesis that minimizes the total message length $L_{C_1}(h)+L_{C_2}(\mathcal D\mid h)$. The best theory is the best *compression*.

*Example.* You must send the labels of 1000 messages (the receiver has the inputs) with two classes. Tree A costs 40 bits and makes 8 mistakes, each of which must be corrected by naming the position, $\log_2 1000\approx10$ bits. Total about $40+80=120$ bits. Tree B costs 150 bits and is perfect: 150 bits. MDL prefers the imperfect tree A. Sending the raw labels would cost up to 1000 bits, so both trees have really learnt something.

Mitchell adds an important caution. MDL equals MAP **only** if the code lengths match the prior and the likelihood. With arbitrary codes, "simplest" only means "shortest in the language I happened to choose".

### Step 4 — Algorithmic recipe

1. List the candidate models with *proper* priors, and check by simulation that these priors generate plausible data.
2. Compute $\log p(\mathcal D\mid M)$: exactly if conjugate (ratio of normalizers), otherwise Laplace, BIC, or the methods of Part 6.
3. Convert to posterior probabilities with the log-sum-exp trick.
4. Report Bayes factors *and* how they change when the prior widths are doubled or halved.
5. For prediction, average: $p(y\mid\mathbf x,\mathcal D)=\sum_Mp(M\mid\mathcal D)\,p(y\mid\mathbf x,\mathcal D,M)$.
6. Also check the winner's *absolute* fit. The best of three bad models is a bad model.

### Step 5 — Cross-book synthesis

| Question | Bishop | Murphy | Mitchell | Goodfellow |
|---|---|---|---|---|
| Model choice | evidence §3.4; Occam factor | evidence, BIC, Bayes factors §5.3 | MDL §6.6 | validation error §5.3 |
| Priors | conjugate; location and scale §2.4.3 | Jeffreys, robust, mixtures §5.4 | uniform or simplicity | implicit in architecture |
| Hierarchy | evidence approximation §3.5 | hierarchical and empirical Bayes §5.5–5.6 | – | – |
| Averaging | §3.4, §14.1 | §5.3 | Bayes-optimal classifier §6.7 | ensembles, dropout Ch. 7 |

*Cross-validation or evidence?* Both estimate how well a model predicts unseen data. Evidence uses all the data, treats many hyperparameters at once, and is sensitive to priors. Cross-validation is robust to wrong models but costs $K$ trainings and handles only a few hyperparameters. When they disagree sharply, suspect the model or the prior.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Occam's razor does not say that simple models are more often true.** It says that among models that explain the data equally well, the one that made sharper predictions earned more support. With enough data the evidence will happily choose the complex model, if the complexity is real.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Five tosses give 5 heads. Compute $P(M_0\mid\mathcal D)$ with prior odds 9:1 in favour of the fair coin.
>
> **A1.** $BF_{1,0}=5.33$, so posterior odds $M_0:M_1=9/5.33=1.69$, and $P(M_0\mid\mathcal D)=1.69/2.69=0.63$. Still probably fair.
>
> **Q2.** Why does the maximum likelihood of nested models never decrease with complexity, while the evidence can?
>
> **A2.** A maximum over a larger set is at least as large. The evidence is an *average*, and enlarging the parameter space with poorly fitting regions lowers an average.

---

## P1.10 — Decision Theory

### Step 1 — Intuition

A doctor's model says: "probability of cancer, 5%." Should they order a biopsy? *The model cannot tell you.* A probability is a belief; a biopsy is an action. Between them stands the question "what does each mistake cost?"

> [!KEY]
> **Learning gives beliefs. A loss function turns beliefs into actions.** Keep the two apart: when the costs change, you should not have to retrain.

### Step 2 — Visual mental model

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420}}}%%
flowchart LR
    P["Posterior p(y given x, D)<br/>all we believe"]
    L{"Which loss?"}
    P --> L
    L -->|"0-1 loss"| A1["Posterior MODE<br/>most probable value"]
    L -->|"squared loss"| A2["Posterior MEAN<br/>conditional expectation"]
    L -->|"absolute loss"| A3["Posterior MEDIAN<br/>half the mass on each side"]
    L -->|"asymmetric linear loss<br/>costs a (too low), b (too high)"| A4["Posterior QUANTILE<br/>at level a/(a+b)"]
    L -->|"loss matrix"| A5["Row with least expected cost<br/>threshold moves away from 1/2"]
    L -->|"0-1 loss with reject cost"| A6["Mode, or ABSTAIN<br/>when no class is probable enough"]
```

*The loss-to-estimator map. "The best estimate" has no meaning until a loss is named. For a symmetric unimodal posterior the first three coincide, which is why beginners do not notice the choice.*

### Step 3 — Full development

#### The Bayes-optimal rule

Choose an action $a\in\mathcal A$ after seeing $\mathbf x$, and pay $L(y,a)$ when the truth is $y$. The **posterior expected loss** is $\rho(a\mid\mathbf x)=\mathbb E_{p(y\mid\mathbf x)}[L(y,a)]$, and the **Bayes estimator** is

$$\delta(\mathbf x)=\arg\min_{a\in\mathcal A}\;\rho(a\mid\mathbf x).$$

> [!MATH]
> **Zero-one loss gives the mode.** For discrete $y$ and $L=\mathbb I(y\ne a)$: $\rho(a\mid\mathbf x)=1-p(y=a\mid\mathbf x)$, smallest at $\arg\max_yp(y\mid\mathbf x)$.
>
> **Squared loss gives the mean.** $\frac{d}{da}\mathbb E[(y-a)^2]=-2\mathbb E[y]+2a=0$, so $a=\mathbb E[y\mid\mathbf x]$; the second derivative is $2>0$. The minimum loss is $\operatorname{var}[y\mid\mathbf x]$.
>
> **Asymmetric linear loss gives a quantile.** Let being too low cost $\alpha(y-a)$ and too high cost $\beta(a-y)$. Then
>
> $$ \rho(a)=\alpha\int_a^\infty(y-a)p(y)\,dy+\beta\int_{-\infty}^a(a-y)p(y)\,dy,\qquad\rho'(a)=-\alpha\left(1-P(a)\right)+\beta P(a). $$
>
> Setting $\rho'(a)=0$ gives $P(a)=\frac{\alpha}{\alpha+\beta}$, where $P$ is the cumulative distribution. For $\alpha=\beta$ this is $\frac12$: **absolute loss gives the median.** $\blacksquare$

*A baker's problem.* An unsold loaf loses 1 euro and a missing loaf loses 4 euros of profit. Demand is $\mathcal N(100,15^2)$. Bake at the quantile $\frac4{4+1}=0.8$: $100+0.8416\cdot15\approx113$ loaves. Not the mean, not the mode.

**The Huber loss** is squared near zero and linear far away:

$$L_\delta(r)=\begin{cases}\frac12r^2&\lvert r\rvert\le\delta\\\delta\lvert r\rvert-\frac12\delta^2&\lvert r\rvert>\delta\end{cases}$$

It is continuous with a continuous derivative ($r$ versus $\pm\delta$ at the joint). Its optimal action lies between mean and median and has no closed form: large residuals get bounded influence, small ones are averaged efficiently.

| Loss | Bayes action | Influence of an outlier | Typical use |
|---|---|---|---|
| 0-1 | mode | none | classification |
| squared | mean | grows without limit | regression by default |
| absolute | median | constant | robust regression |
| quantile (pinball) | quantile | constant, asymmetric | inventory, prediction intervals |
| Huber | in between | capped at $\delta$ | robust *and* smooth |
| log loss | the full distribution $p$ itself | large if confident and wrong | probabilistic prediction |

The last row is worth a pause: if your action is to *announce a distribution* $q$, the expected log loss is $\mathbb H(p,q)$, minimized by $q=p$. Honesty is optimal. Such losses are called **proper scoring rules**.

#### Classification with a loss matrix

With loss $L_{kj}$ for deciding class $j$ when the truth is $k$, choose $j$ to minimize $\sum_kL_{kj}\,p(\mathcal C_k\mid\mathbf x)$. For two classes with false-positive cost $L_{FP}$ and false-negative cost $L_{FN}$, let $p=p(y=1\mid\mathbf x)$. Predict 1 when its expected cost is lower:

$$L_{FP}(1-p)<L_{FN}\,p\quad\Longleftrightarrow\quad p>\frac{L_{FP}}{L_{FP}+L_{FN}}.$$

If a missed cancer is $c$ times worse than a false alarm, the threshold is $\frac1{1+c}$. With Bishop's cancer matrix (1000 to 1) we act as soon as $p>\frac{1}{1001}$.

> [!TEACHER NOTE]
> Murphy §5.7.2 says, for $L_{FN}=cL_{FP}$, to predict 1 when the *odds* $p/(1-p)$ exceed $c/(1+c)$, which is $2/3$ for $c=2$. His own preceding equation gives the odds threshold $L_{FP}/L_{FN}=1/c=\frac12$, which is the same as $p>\frac13$. (The quantity $c/(1+c)$ is the threshold on $p(y=0\mid\mathbf x)$: predict 1 when that falls *below* it.) As $c$ grows we should raise the alarm more easily, so the threshold on the odds must *fall*, whereas $c/(1+c)$ rises. A quick check of this kind, "which way should it move?", catches many errors, in books and in code.

**The reject option.** Add an action "ask a human" with cost $\lambda_r$, while a wrong decision costs $\lambda_s$. Deciding for the top class costs $\lambda_s(1-\max_kp_k)$, so

$$\text{reject}\iff\max_kp(\mathcal C_k\mid\mathbf x)<1-\frac{\lambda_r}{\lambda_s}.$$

If $\lambda_r=0$, always ask unless certain. If $\lambda_r\ge\lambda_s(1-\frac1K)$, never ask.

**Three routes to a decision (Bishop):**

1. **Generative**: model $p(\mathbf x\mid\mathcal C_k)$ and $p(\mathcal C_k)$, then use Bayes. Demanding, but it can detect outliers through $p(\mathbf x)$ and can use unlabelled data.
2. **Discriminative**: model $p(\mathcal C_k\mid\mathbf x)$ directly.
3. **Discriminant function**: learn $f(\mathbf x)\mapsto$ class, with no probabilities.

Route 3 is the most economical but gives up four things: changing the loss without retraining, the reject option, combining separate models, and **correcting for class priors**. The last matters in practice. If you trained on an artificially balanced set, multiply each posterior by $\frac{\text{true prior}}{\text{training prior}}$ and renormalize.

#### Bayes-optimal versus Gibbs classifier

Which *label* is most probable, given that we are unsure about the hypothesis? Not necessarily the label chosen by the most probable hypothesis.

**Example (Mitchell).** Three hypotheses have posteriors $0.4,0.3,0.3$. For a new $x$, the first says $+$ and the other two say $-$. MAP answers $+$. The **Bayes-optimal classifier** lets all of them vote: $P(+)=0.4$, $P(-)=0.6$, so it answers $-$:

$$\arg\max_{v}\sum_{h\in\mathcal H}P(v\mid h)P(h\mid\mathcal D).$$

No method using the same hypothesis space and the same prior can do better *on average*. But it may require consulting every hypothesis. The **Gibbs classifier** is lazier: draw a *single* $h$ from the posterior and use its answer.

> [!MATH]
> **Gibbs errs at most twice as often (in expectation).** Assume that the target is drawn from the prior the learner uses, and that labels are noise-free. Given $\mathcal D$ and $x$, let $p=P(+\mid x,\mathcal D)$. The Bayes-optimal error is $\min(p,1-p)$. Under Gibbs, the drawn hypothesis and the true one are independent draws from the same posterior; they disagree with probability
>
> $$ 2p(1-p)\le2\min(p,1-p). $$
>
> Average over $x$ and $\mathcal D$. $\blacksquare$

A striking consequence: with a uniform prior over $\mathcal H$ (and targets really drawn that way), picking a *random* member of the version space has at most twice the Bayes-optimal expected error.

#### Frequentist risk

A frequentist does not average over $\theta$. Fix the truth $\theta^\star$ and average over *datasets*:

$$R(\theta^\star,\delta)=\mathbb E_{\mathcal D\sim p(\cdot\mid\theta^\star)}\left[L(\theta^\star,\delta(\mathcal D))\right].$$

The trouble is that this is a *function* of the unknown $\theta^\star$. Estimator A may be better for some truths and worse for others. Three ways out:

1. **Bayes risk**: average over a prior, $\int R(\theta,\delta)p(\theta)d\theta$. Exchanging integrals shows that it is minimized by *minimizing the posterior expected loss for each dataset separately*. So the Bayes estimator is the answer to a frequentist question as well.
2. **Minimax**: minimize the worst case, $\min_\delta\max_\theta R(\theta,\delta)$. Cautious, sometimes to excess: it plays against nature as if nature were an enemy.
3. **Admissibility**: at least discard any $\delta$ that is *dominated*, meaning that another estimator is never worse and somewhere better.

**A minimax example.** Estimate a coin's $\theta$ under squared loss. The MLE has risk $\theta(1-\theta)/N$, at worst $\frac1{4N}$. Take the posterior mean under $\operatorname{Beta}(\frac{\sqrt N}2,\frac{\sqrt N}2)$, that is $\hat\theta=\frac{N_1+\sqrt N/2}{N+\sqrt N}$. Its risk (variance plus squared bias) is

$$\frac{N\theta(1-\theta)+N\left(\frac12-\theta\right)^2}{(N+\sqrt N)^2}=\frac{N/4}{(N+\sqrt N)^2}=\frac1{4(1+\sqrt N)^2},$$

*constant in $\theta$*. A Bayes estimator with constant risk is minimax: if another estimator had a smaller maximum risk, it would also have a smaller average risk under this prior, contradicting Bayes optimality. Yet for large $N$ most people prefer the MLE, which is better except when $\theta$ is close to $\frac12$. Minimax guards against a narrow danger.

**Admissible does not mean good.** The estimator "$\hat\theta=17$, whatever the data" is admissible for a Gaussian mean: nothing beats it when $\theta=17$. **Wald's theorem** gives the useful direction: under suitable conditions, every admissible rule is a Bayes rule for some prior, or a limit of such rules. So even a committed frequentist loses little by looking among Bayesian procedures.

#### Stein's paradox

Now one of the most startling facts in statistics. Observe a single $\mathbf x\sim\mathcal N(\boldsymbol\theta,\mathbf I_D)$ and estimate $\boldsymbol\theta$ under $\lVert\hat{\boldsymbol\theta}-\boldsymbol\theta\rVert^2$. The MLE is $\mathbf x$ itself, with risk $D$. For $D\ge3$ the **James–Stein estimator**

$$\hat{\boldsymbol\theta}_{JS}=\left(1-\frac{D-2}{\lVert\mathbf x\rVert^2}\right)\mathbf x$$

has strictly smaller risk for **every** $\boldsymbol\theta$. The MLE is *inadmissible*.

> [!MATH]
> **Proof.** *Stein's lemma:* for $x\sim\mathcal N(\theta,1)$ and suitable $g$, $\mathbb E[(x-\theta)g(x)]=\mathbb E[g'(x)]$ (integrate by parts, using $\phi'(x-\theta)=-(x-\theta)\phi(x-\theta)$).
>
> Write $\hat{\boldsymbol\theta}_{JS}=\mathbf x-\mathbf g(\mathbf x)$ with $\mathbf g=(D-2)\mathbf x/\lVert\mathbf x\rVert^2$. The risk is
>
> $$ R=\mathbb E\lVert\mathbf x-\boldsymbol\theta\rVert^2-2\,\mathbb E\left[(\mathbf x-\boldsymbol\theta)^\top\mathbf g\right]+\mathbb E\lVert\mathbf g\rVert^2 $$
>
> $$ \phantom{R}=D-2\,\mathbb E\left[\textstyle\sum_i\partial g_i/\partial x_i\right]+(D-2)^2\,\mathbb E\left[\lVert\mathbf x\rVert^{-2}\right]. $$
>
> Differentiate: $\sum_i\frac{\partial}{\partial x_i}\frac{x_i}{\lVert\mathbf x\rVert^2}=\frac D{\lVert\mathbf x\rVert^2}-\frac{2\lVert\mathbf x\rVert^2}{\lVert\mathbf x\rVert^4}=\frac{D-2}{\lVert\mathbf x\rVert^2}$. Therefore
>
> $$ R=D+\left(-2(D-2)^2+(D-2)^2\right)\mathbb E\left[\lVert\mathbf x\rVert^{-2}\right]=D-(D-2)^2\,\mathbb E\left[\lVert\mathbf x\rVert^{-2}\right]<D. \qquad\blacksquare $$

I simulated $D=10$ with 400 000 draws. The MLE always has risk 10:

| True $\boldsymbol\theta$ | James–Stein risk |
|---|---|
| all zeros | 2.00 |
| all ones | 6.21 |
| all threes | 9.34 |

The gain is largest near the shrinkage target but is never negative. *How can the price of tea help to estimate the speed of light?* It cannot help **that** coordinate reliably. The guarantee is for the *total* error: a noisy vector is on average too long, $\mathbb E\lVert\mathbf x\rVert^2=\lVert\boldsymbol\theta\rVert^2+D$, so shrinking it helps the sum. This is empirical Bayes (P1.9) in frequentist clothes. When shrinking towards the *estimated* overall mean instead of a fixed point, one needs $D\ge4$.

#### Hypothesis testing: Neyman–Pearson

A test decides between $H_0$ and $H_1$. $\alpha$ = P(reject $H_0$ when it is true) is the **type I error** (false alarm); $\beta$ = P(accept $H_0$ when $H_1$ is true) is the **type II error** (miss); **power** is $1-\beta$. Among tests with a given $\alpha$, which has the greatest power?

> [!MATH]
> **Neyman–Pearson lemma.** For simple hypotheses, let $\phi^\star$ reject $H_0$ when $\frac{p(x\mid H_1)}{p(x\mid H_0)}>t$, with size $\alpha$. Then no test of size $\le\alpha$ has greater power.
>
> **Proof.** Let $\phi(x)\in[0,1]$ be any other test's rejection probability. Then for every $x$,
>
> $$ \left(\phi^\star(x)-\phi(x)\right)\left(p(x\mid H_1)-t\,p(x\mid H_0)\right)\ge0, $$
>
> because where the second factor is positive, $\phi^\star=1\ge\phi$, and where it is negative, $\phi^\star=0\le\phi$. Integrate: $\text{power}(\phi^\star)-\text{power}(\phi)\ge t\left(\text{size}(\phi^\star)-\text{size}(\phi)\right)\ge0$. $\blacksquare$

So *the likelihood ratio is the right thing to threshold*, for a frequentist choosing $t$ through $\alpha$ just as for a Bayesian choosing $t$ through costs and priors.

#### Evaluating classifiers: ROC, AUC, precision and recall

At any threshold, count the four cells: TP, FP, FN, TN.

| Name | Formula | Conditions on |
|---|---|---|
| recall = sensitivity = TPR | TP / (TP + FN) | truth is positive |
| false-positive rate | FP / (FP + TN) | truth is negative |
| precision | TP / (TP + FP) | *we said* positive |
| $F_1$ | $\frac{2PR}{P+R}$, the harmonic mean | both |

**ROC curve**: TPR against FPR as the threshold sweeps from strict to lax. A random scorer gives the diagonal. **AUC** is the area under it, and it has a lovely meaning:

$$\mathrm{AUC}=P\left(\text{score of a random positive}>\text{score of a random negative}\right)$$

(ties count one half). *Example:* positives score $0.9,0.8,0.6,0.4$ and negatives $0.7,0.5,0.3,0.2,0.1$. Count winning pairs: $5+5+4+3=17$ of $20$, so AUC $=0.85$. At threshold $0.55$: TP = 3, FP = 1, FN = 1, TN = 4, so precision, recall and $F_1$ are all $0.75$ and FPR is $0.2$.

**When positives are rare, use precision and recall.** With prevalence 1%, TPR 0.90 and FPR 0.09, the ROC point looks excellent. But

$$\text{precision}=\frac{0.01\cdot0.90}{0.01\cdot0.90+0.99\cdot0.09}=0.092.$$

Eleven alarms, ten of them false. The ROC curve does not depend on the class balance; the user's experience does.

*Why the harmonic mean?* If you label everything positive with a prevalence of $10^{-4}$, recall is 1 and precision $10^{-4}$. The arithmetic mean gives a flattering $0.5$; $F_1$ gives $0.0002$.

**Several classes:** *macro*-averaging averages the per-class scores (small classes count equally); *micro*-averaging pools the counts first (large classes dominate). With one class at 10 TP and 10 FP and another at 90 TP and 10 FP, macro precision is $\frac{0.5+0.9}2=0.70$, and micro is $\frac{100}{120}=0.83$.

### Step 4 — Algorithmic recipe

1. Write the loss matrix with the person who will pay the losses.
2. Train a *probabilistic* model with a proper scoring rule, usually log loss.
3. Check **calibration**: of the cases given probability 0.8, do about 80% turn out positive?
4. Correct for training priors if you rebalanced.
5. Choose the action by minimizing expected loss; add a reject option if someone can handle the rejects.
6. If the costs are unknown, report the whole ROC or precision–recall curve rather than one arbitrary point.

### Step 5 — Cross-book synthesis

| Topic | Bishop §1.5 | Murphy §5.7, §6.3 | Mitchell §6.7–6.8 | Goodfellow §11.1 |
|---|---|---|---|---|
| Decisions | joint-region geometry; reject; three routes | general actions; estimators for all losses | Bayes-optimal and Gibbs classifiers | choosing metrics; coverage with reject |
| Risk | minimal | risk functions, minimax, admissibility, James–Stein | – | – |
| ROC, PR | brief | ROC, PR, $F_1$, FDR | – | precision–recall, $F$-score |

Neyman–Pearson is not proved in any of the four; it is included here because it explains *why* ROC curves are built from likelihood ratios.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Accuracy on imbalanced data.** A fraud detector that always says "no fraud" is 99.9% accurate and worthless. Before celebrating any score, compute what the laziest possible classifier would get.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** A posterior is $p(\theta)=2\theta$ on $[0,1]$. Give the Bayes estimates under 0-1-type, squared and absolute loss.
>
> **A1.** Mode $1$; mean $\int2\theta^2d\theta=\frac23$; median from $m^2=\frac12$, $m=0.707$. Three different "best" answers.
>
> **Q2.** A wrong decision costs 10 and asking an expert costs 2. When do you ask?
>
> **A2.** When $\max_kp_k<1-\frac2{10}=0.8$.

---

## P1.11 — Frequentist Evaluation and Statistical Testing

### Step 1 — Intuition

Your classifier makes 12 mistakes on 40 test examples. Is its true error 30%? It might be 20%, and you were unlucky; or 40%, and you were lucky. Your friend's classifier makes 10 mistakes on the same 40. Is it better?

The Bayesian imagines many possible *parameters* and one dataset. The frequentist imagines one truth and many possible *datasets*, and asks: **if I repeated the whole experiment, how much would my answer jump around?** Even a committed Bayesian needs this question when buying, publishing or deploying a system.

### Step 2 — Visual mental model

Picture four archers, each shooting ten arrows at a target.

| | tight group | scattered |
|---|---|---|
| **centred on the bullseye** | low bias, low variance: excellent | low bias, high variance: right *on average*, wrong each time |
| **off to one side** | high bias, low variance: consistently wrong | both high |

Each arrow is *one training set* run through your algorithm. You only ever shoot **one** arrow. That is what makes the subject difficult: you must infer the shape of the group from a single hole.

### Step 3 — Full development

#### Sampling distributions, bias, variance, consistency

An **estimator** $\hat\theta=g(\mathcal D)$ is a function of random data, so it is itself random. Its distribution over repeated datasets is the **sampling distribution**. Define

$$\operatorname{bias}(\hat\theta)=\mathbb E[\hat\theta]-\theta^\star,\qquad\operatorname{se}(\hat\theta)=\sqrt{\operatorname{var}(\hat\theta)}.$$

The sample mean has bias $0$ and standard error $\sigma/\sqrt N$. That square root governs all of empirical science: *ten times the precision costs a hundred times the data*.

- **Unbiased** is a statement about averages for a fixed $N$. **Consistent** means $\hat\theta\to\theta^\star$ in probability as $N\to\infty$.
- Neither implies the other. "Use only the first observation $x_1$" is unbiased for the mean at every $N$, and never converges. The MLE of a Gaussian variance is biased at every $N$, and converges.
- Unbiasedness does not survive nonlinear maps: even if $s^2$ is unbiased for $\sigma^2$, $\mathbb E[s]<\sigma$, by Jensen's inequality for the concave square root.

> [!MATH]
> **MSE = variance + bias².** Let $\bar\theta=\mathbb E[\hat\theta]$. Then
>
> $$ \mathbb E[(\hat\theta-\theta^\star)^2]=\mathbb E\left[(\hat\theta-\bar\theta)^2\right]+2(\bar\theta-\theta^\star)\underbrace{\mathbb E[\hat\theta-\bar\theta]}_{0}+(\bar\theta-\theta^\star)^2=\operatorname{var}(\hat\theta)+\operatorname{bias}(\hat\theta)^2. \qquad\blacksquare $$

**A little bias can pay for itself.** Estimate $\theta^\star=1$ with $\bar x$, where $\sigma^2/N=1$. The MSE is $1$. Shrink it: $\hat\theta=\frac12\bar x$ has bias $-\frac12$ and variance $\frac14$, so MSE $=\frac14+\frac14=\frac12$. In general the best factor is $c^\star=\frac{\theta^{\star2}}{\theta^{\star2}+\sigma^2/N}<1$. We cannot compute it, since it needs $\theta^\star$. But it proves that *some* shrinkage always helps, and empirical Bayes estimates how much.

#### The full bias–variance decomposition for prediction

*This is exit test number one. Close the book afterwards and reproduce it.*

**Setting.** $y=f(\mathbf x)+\varepsilon$ with $\mathbb E[\varepsilon]=0$ and $\operatorname{var}[\varepsilon]=\sigma^2$. A learning algorithm maps a random training set $\mathcal D$ to a predictor $\hat f_{\mathcal D}$. We judge it at a fixed $\mathbf x$ on a *new* $y$, whose noise is independent of $\mathcal D$. Let $\bar f(\mathbf x)=\mathbb E_{\mathcal D}[\hat f_{\mathcal D}(\mathbf x)]$ be the prediction averaged over all training sets.

> [!MATH]
> **Step 1: split off the noise.** Add and subtract $f$:
>
> $$ \mathbb E\left[(y-\hat f_{\mathcal D})^2\right]=\mathbb E\left[(\varepsilon+f-\hat f_{\mathcal D})^2\right]=\mathbb E[\varepsilon^2]+2\,\mathbb E[\varepsilon]\,\mathbb E[f-\hat f_{\mathcal D}]+\mathbb E\left[(f-\hat f_{\mathcal D})^2\right]. $$
>
> The cross term factorizes because $\varepsilon$ is independent of $\mathcal D$, and it vanishes because $\mathbb E[\varepsilon]=0$. So the total is $\sigma^2+\mathbb E_{\mathcal D}[(f-\hat f_{\mathcal D})^2]$.
>
> **Step 2: split the rest.** Add and subtract $\bar f$, which does not depend on $\mathcal D$:
>
> $$ \mathbb E_{\mathcal D}\left[(f-\bar f+\bar f-\hat f_{\mathcal D})^2\right]=(f-\bar f)^2+2(f-\bar f)\,\underbrace{\mathbb E_{\mathcal D}[\bar f-\hat f_{\mathcal D}]}_{=\,\bar f-\bar f\,=\,0}+\mathbb E_{\mathcal D}\left[(\hat f_{\mathcal D}-\bar f)^2\right]. $$
>
> **Result:**
>
> $$ \mathbb E\left[(y-\hat f_{\mathcal D}(\mathbf x))^2\right]=\underbrace{\sigma^2}_{\text{noise}}+\underbrace{\left(f(\mathbf x)-\bar f(\mathbf x)\right)^2}_{\text{bias}^2}+\underbrace{\mathbb E_{\mathcal D}\left[(\hat f_{\mathcal D}(\mathbf x)-\bar f(\mathbf x))^2\right]}_{\text{variance}}. \qquad\blacksquare $$
>
> Averaging over $p(\mathbf x)$ gives the decomposition of the expected test error.

In Bishop's more general form, $f(\mathbf x)$ is replaced by $h(\mathbf x)=\mathbb E[y\mid\mathbf x]$ and $\sigma^2$ by $\mathbb E_{\mathbf x}[\operatorname{var}(y\mid\mathbf x)]$. No assumption is needed about how $y$ depends on $\mathbf x$.

**A measurement.** I drew 20 000 training sets of $N=25$ equally spaced points from $\sin2\pi x$ with noise variance $0.09$, fitted polynomials by least squares, and averaged over $x\in[0,1]$:

| Degree $M$ | bias² | variance | noise | expected test MSE |
|---|---|---|---|---|
| 0 | 0.4975 | 0.0036 | 0.09 | 0.591 |
| 1 | 0.2029 | 0.0070 | 0.09 | 0.300 |
| 3 | 0.0050 | 0.0131 | 0.09 | **0.108** |
| 5 | 0.0000 | 0.0191 | 0.09 | 0.109 |
| 9 | 0.0000 | 0.0328 | 0.09 | 0.123 |
| 12 | 0.0000 | 0.0480 | 0.09 | 0.138 |

There is the famous U-curve, in numbers. Degree 5 is almost exactly right *on average* and still loses, narrowly, to degree 3, which is slightly wrong but steadier. The variance grows roughly like $\sigma^2(M+1)/N$: you pay per parameter, and more data lowers the price.

**Caveats.** (i) The additive formula is special to squared loss. For 0-1 loss, bias and variance interact multiplicatively: near the correct side of the decision boundary extra variance hurts, but if the average prediction is on the *wrong* side, variance can actually help. (ii) In practice one has a single dataset, so the decomposition explains more than it diagnoses. Use validation curves for diagnosis.

#### Large-sample theory: Fisher information and the MLE

The **score** is $s(\theta)=\frac{\partial}{\partial\theta}\log p(x\mid\theta)$. Two facts hold for regular models. Differentiate $\int p(x\mid\theta)dx=1$ once: $\int p\,s\,dx=0$, so $\mathbb E[s(\theta)]=0$ at the true parameter. Differentiate again: $\int(p\,s^2+p\,s')dx=0$. So the **Fisher information** has two equivalent forms,

$$I(\theta)=\mathbb E[s(\theta)^2]=-\mathbb E\left[\frac{\partial^2}{\partial\theta^2}\log p(x\mid\theta)\right].$$

It is the expected *curvature* of the log-likelihood. Sharp peak, much information. (Mind the signs: Murphy Eq. 5.52 and 5.54 put a minus sign in front of the expected *squared* score, which is a slip: $I(\theta)$ is never negative.)

> [!MATH]
> **Asymptotic normality of the MLE (sketch for a regular, correctly specified model).** Let $\ell'(\theta)=\sum_ns_n(\theta)$. The MLE satisfies $\ell'(\hat\theta)=0$. Expand around $\theta^\star$:
>
> $$ 0\approx\ell'(\theta^\star)+(\hat\theta-\theta^\star)\,\ell''(\theta^\star)\quad\Rightarrow\quad\sqrt N(\hat\theta-\theta^\star)\approx\frac{\frac1{\sqrt N}\ell'(\theta^\star)}{-\frac1N\ell''(\theta^\star)}. $$
>
> The numerator is a normalized sum of i.i.d. terms with mean $0$ and variance $I(\theta^\star)$, so by the central limit theorem it tends to $\mathcal N(0,I)$. The denominator tends to $I$ by the law of large numbers. The ratio tends to $\mathcal N(0,I/I^2)=\mathcal N(0,I^{-1})$:
>
> $$ \hat\theta\;\approx\;\mathcal N\left(\theta^\star,\;\frac{1}{N\,I(\theta^\star)}\right). $$

*Bernoulli:* $I=\frac1{\theta(1-\theta)}$, so $\operatorname{se}\approx\sqrt{\hat\theta(1-\hat\theta)/N}$, the formula we are about to use.

> [!MATH]
> **Cramér–Rao bound.** Any unbiased $\hat\theta$ (in a regular model) has $\operatorname{var}(\hat\theta)\ge\frac1{N\,I(\theta)}$.
>
> **Proof.** Let $S=\ell'(\theta)$, with mean $0$ and variance $NI(\theta)$. Unbiasedness says $\int\hat\theta(\mathcal D)\,p(\mathcal D\mid\theta)\,d\mathcal D=\theta$. Differentiate with respect to $\theta$: $\mathbb E[\hat\theta S]=1$, which equals $\operatorname{cov}(\hat\theta,S)$ because $\mathbb E[S]=0$. By Cauchy–Schwarz $1=\operatorname{cov}(\hat\theta,S)^2\le\operatorname{var}(\hat\theta)\cdot NI(\theta)$. $\blacksquare$

So the MLE is *asymptotically efficient*: in the limit it reaches the bound. The bound concerns **unbiased** estimators only, and biased ones may do better at finite $N$, as we have just seen.

#### The bootstrap

What if no formula exists for the standard error of, say, a median or an AUC? **Pretend that the sample is the population.** Draw $B$ new datasets of size $N$ from the data *with replacement*, recompute the statistic on each, and look at the spread.

*Example.* Data: $2.1, 3.4, 1.9, 5.6, 2.8, 4.1, 3.0, 9.7, 2.5, 3.7$, with median $3.2$. From 100 000 bootstrap samples, the standard error of the median is about $0.53$ and the percentile interval is about $(2.45,4.65)$. The *mean* has standard error $0.73$, larger because of the outlier $9.7$.

Each bootstrap sample contains on average a fraction $1-(1-\frac1N)^N\to1-e^{-1}\approx63\%$ of the distinct points. The remaining 37% serve as free validation data, the "out-of-bag" idea of random forests (Part 4). With a flat prior, the bootstrap distribution often resembles the posterior, but it needs a complete refit per draw. The bootstrap fails for extreme statistics such as the maximum, and for dependent data unless one resamples blocks.

#### Empirical risk minimization and structural risk minimization

For prediction we care about the **risk** $R(h)=\mathbb E_{(\mathbf x,y)\sim p^\star}[L(y,h(\mathbf x))]$. We do not know $p^\star$, so we minimize its plug-in version, the **empirical risk**:

$$\hat R(h)=\frac1N\sum_{n=1}^{N}L(y_n,h(\mathbf x_n)),\qquad\hat h_{ERM}=\arg\min_{h\in\mathcal H}\hat R(h).$$

With $L=-\log p(y\mid\mathbf x,h)$, ERM *is* maximum likelihood, and it overfits in the same way. Adding a penalty, $\hat R(h)+\lambda C(h)$, gives **regularized risk minimization**; with log loss and $\lambda C=-\frac1N\log p(h)$ this *is* MAP. **Structural risk minimization** arranges hypothesis classes $\mathcal H_1\subset\mathcal H_2\subset\cdots$ and chooses the one with the best *estimated* risk, using cross-validation or a theoretical bound (P1.12).

Where does the error come from? Let $R^\star$ be the best risk possible and $h^\star$ the best in $\mathcal H$:

$$R(\hat h)-R^\star=\underbrace{R(h^\star)-R^\star}_{\text{approximation error}}+\underbrace{R(\hat h)-R(h^\star)}_{\text{estimation error}}.$$

A bigger $\mathcal H$ reduces the first and increases the second. It is the bias–variance story again, valid for *any* loss.

#### Surrogate losses

The 0-1 loss is a staircase: its gradient is zero almost everywhere, and minimizing it is computationally hard even for linear classifiers. With $y\in\{-1,+1\}$, score $f(\mathbf x)$ and **margin** $m=yf(\mathbf x)$, we replace it by a convex upper bound:

| Loss | Formula | At $m=0$ | Method |
|---|---|---|---|
| 0-1 | $\mathbb I(m\le0)$ | 1 | the target |
| logistic (base 2) | $\log_2(1+e^{-m})$ | 1 | logistic regression |
| hinge | $\max(0,1-m)$ | 1 | SVM |
| exponential | $e^{-m}$ | 1 | AdaBoost |

Each is $\ge\mathbb I(m\le0)$ everywhere, so driving the surrogate down drives the training error down. Surrogates can even be *better* than the original: after the training error reaches zero, the log loss continues to push for larger margins, which often continues to improve test error.

#### Cross-validation

With little data, a single split wastes examples and gives a noisy verdict. In **$K$-fold cross-validation**, split the data into $K$ parts; for each part, train on the other $K-1$ and test on it; average the $K$ errors.

- $K=5$ or $10$ is the usual choice. $K=N$ is **leave-one-out**: nearly unbiased, but expensive, and its $N$ models are almost identical.
- **The one-standard-error rule:** choose the *simplest* model whose CV error is within one standard error of the best.
- Selection and assessment need separate data: use **nested** CV, with an inner loop to choose hyperparameters and an outer loop to report.
- The standard error computed from folds is only approximate, because training sets overlap. Goodfellow et al. note that *no unbiased estimator of the variance of the CV estimate exists* (a result of Bengio and Grandvalet).

**The winner's curse, in numbers.** Twenty models all have a true error of 30%. Test each on 100 independent validation examples and report the best. Its *validation* error is on average $21.7\%$. Nothing has been learnt; we selected good luck. That is why the test set must stay locked.

#### Mitchell's toolbox: how accurate is my hypothesis?

**True error** $error_{\mathcal D}(h)=P_{x\sim\mathcal D}[c(x)\ne h(x)]$, against **sample error** $error_S(h)=r/n$, where $r$ is the number of mistakes on $n$ test examples drawn independently of $h$. Since $r\sim\operatorname{Bin}(n,error_{\mathcal D}(h))$, the sample error is unbiased with standard deviation $\approx\sqrt{\frac{error_S(1-error_S)}n}$. For large $n$ the binomial is nearly Gaussian, giving the confidence interval

$$error_S(h)\pm z_\alpha\sqrt{\frac{error_S(h)\left(1-error_S(h)\right)}n}.$$

| Confidence | 50% | 68% | 80% | 90% | 95% | 98% | 99% |
|---|---|---|---|---|---|---|---|
| $z$ | 0.67 | 1.00 | 1.28 | 1.64 | 1.96 | 2.33 | 2.58 |

*Example.* $r=12$, $n=40$: $0.30\pm1.96\cdot0.0725=0.30\pm0.14$. The one-sided 97.5% upper bound is $0.44$. Forty examples say very little!

Mitchell's rule of thumb is $n\ge30$, or $n\,e(1-e)\ge5$. The interval is optimistic when errors are rare: with true error $5\%$ and $n=40$, its actual coverage is only about $87\%$. At $n=1$ it is absurd, giving zero width. The **Wilson interval** repairs this; for the example it gives $(0.18,0.45)$.

**Comparing two hypotheses** on independent test sets, with $\hat d=e_1-e_2$: variances add,

$$\sigma_{\hat d}\approx\sqrt{\frac{e_1(1-e_1)}{n_1}+\frac{e_2(1-e_2)}{n_2}}.$$

With $e_1=0.30$, $e_2=0.20$, $n_1=n_2=100$: $\sigma_{\hat d}=0.061$ and $\hat d=0.10=1.64\,\sigma_{\hat d}$. A one-sided test just reaches 95% confidence.

> [!TEACHER NOTE]
> Mitchell phrases this as "the *probability* that $error_{\mathcal D}(h_1)>error_{\mathcal D}(h_2)$ is approximately 0.95". Strictly, a frequentist cannot say this: the true errors are fixed numbers. The correct reading is "a procedure like this errs at most 5% of the time when there is no difference". The Bayesian sentence *is* available, but it requires a prior (with a flat one, the number happens to be the same).

**Comparing two learning algorithms.** Use the *same* folds for both, so that the difficulty of each fold cancels. For differences $\delta_1,\dots,\delta_K$ in error on $K$ folds, the paired $t$ interval is

$$\bar\delta\pm t_{K-1}\,s_{\bar\delta},\qquad s_{\bar\delta}=\sqrt{\frac{1}{K(K-1)}\sum_{i=1}^{K}(\delta_i-\bar\delta)^2}.$$

*Example.* Five folds give $\delta=(0.02,0.01,0.03,0.02,0.02)$. Then $\bar\delta=0.02$, $s_{\bar\delta}=0.0032$, $t_4=2.776$ for 95%, and the interval is $0.020\pm0.009$. The differences are small but *consistent*, so pairing detects them.

> [!PITFALL]
> The $\delta_i$ are not independent, because training sets overlap, so this test is **over-confident**. Treat borderline results sceptically, repeat with several seeds, and test on several datasets.

#### What a $p$-value is, and is not

$$p\text{-value}=P\left(T(\tilde{\mathcal D})\ge T(\mathcal D)\mid\tilde{\mathcal D}\sim H_0\right).$$

It is the probability of data *at least as extreme as ours, if the null hypothesis were true*. It is **not** $P(H_0\mid\mathcal D)$, nor the probability that the result is a fluke, nor a measure of the size of an effect.

**Problem 1: it overstates the evidence.** A bound due to Sellke, Bayarri and Berger states that, for $p<1/e$ and over a broad class of alternatives, the Bayes factor in favour of $H_0$ is at least $-e\,p\ln p$. At $p=0.05$ that is $0.407$, so with even prior odds $P(H_0\mid\mathcal D)\ge\frac{0.407}{1.407}=0.29$. "Significant at 5%" can leave the null with nearly a one-in-three chance. And if most hypotheses tested in a field are false to begin with, the proportion of false discoveries is higher still.

**Problem 2: it depends on data that never happened.** You toss a coin and observe 9 heads and 3 tails. Is it biased towards heads?

- If you had planned *12 tosses*: $p=\sum_{k=9}^{12}\binom{12}k2^{-12}=\frac{299}{4096}=0.073$. Not significant.
- If you had planned to *stop at the third tail*: $p=P(\text{at least 12 tosses are needed})=P(\le2\text{ tails in }11\text{ tosses})=\frac{67}{2048}=0.033$. Significant!

The same coin, the same tosses, opposite conclusions, because of an *intention* in the experimenter's head. A Bayesian (and anyone who accepts the **likelihood principle**) uses only $\theta^9(1-\theta)^3$, identical in both designs.

**Problem 3: optional stopping.** Under a true null, test after *every* observation from the 10th to the 1000th and stop as soon as $p<0.05$. I simulated 20 000 such experiments:

| Looks at the data | Chance of a false "discovery" |
|---|---|
| once, at the end | 5% |
| 5 equally spaced looks | 14% |
| 10 equally spaced looks | 19% |
| after every observation from 10 to 1000 | **46%** |

With unlimited patience it tends to 100%. This is how honest people produce false results with A/B-test dashboards.

> [!TEACHER NOTE]
> This does not make $p$-values worthless. Used as designed (hypothesis, sample size and test fixed *in advance*; corrected for the number of tests; reported with an effect size and an interval), they control the rate of false alarms. And Bayesian answers have their own dependence, on the prior and, for point nulls, very strongly so (P1.9). Know what each tool guarantees.

### Step 4 — Algorithmic recipe: a defensible experiment

1. Fix the metric, the hypothesis, the sample size and the stopping rule *before* you look.
2. Split the data; put every fitted step inside the training fold.
3. Tune by CV with the one-standard-error rule. Give the *baseline* the same tuning effort.
4. Evaluate once on the test set. Report the estimate **with an interval** (Wilson, or bootstrap for unusual metrics).
5. Compare methods with *paired* tests, on several seeds and datasets.
6. If you make $m$ comparisons, correct for them (Bonferroni: use level $\alpha/m$; or control the false-discovery rate).
7. State the effect size in the units of the problem.

### Step 5 — Cross-book synthesis

| Topic | Mitchell Ch. 5 | Bishop | Murphy Ch. 6 | Goodfellow §5.4 |
|---|---|---|---|---|
| Error intervals | the fullest, step by step | – | Wald interval and its failure | $\pm1.96$ SE |
| Bias–variance | – (implicit) | for curves, with 100 datasets (§3.2) | for estimators, and for 0-1 loss | for estimators, with MSE |
| Testing | paired $t$, $k$-fold | – | strong critique (§6.6) | common practice: A beats B if its interval lies wholly below B's |
| Attitude | practical | Bayesian ("of limited practical value") | Bayesian, polemical | pragmatic frequentist |

**The disagreement, stated openly.** Murphy regards frequentist inference as riddled with "pathologies". Mitchell uses it without apology. Goodfellow finds it "simple to justify" to integrate over uncertainty, and then trains with point estimates because of the cost. My advice: use Bayesian reasoning *inside* the model, where you have one dataset and must decide; use frequentist evaluation *outside* it, where you want a guarantee that does not depend on your own prior beliefs.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Not significant" does not mean "no difference".** With 40 examples, a real difference of 10 points will usually be missed. Look at the width of the interval. Absence of evidence from a small test is just a small test.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** You double the training set. What happens, typically, to noise, bias² and variance?
>
> **A1.** Noise: unchanged. Bias²: about the same for a fixed model class. Variance: about halved. So more data favours *richer* models.
>
> **Q2.** Averaging 10 independently trained models: what does it change?
>
> **A2.** $\bar f$ is the same, so the bias is unchanged; the variance is divided by 10 if the models were trained on independent data, and by less when they are correlated. That is bagging (Part 4).

---

## P1.12 — Computational Learning Theory

### Step 1 — Intuition

Let us finally answer the question asked on page one. How can finite experience justify claims about the unseen?

**The core idea in one breath.** Suppose a hypothesis is *bad*: it errs on more than 5% of the world. How long can it hide? Each random example has at least a 5% chance of exposing it. After 100 examples its chance of still looking perfect is below $0.95^{100}\approx0.6\%$. One impostor is easily caught. If there are only finitely many hypotheses, *all* the impostors are probably caught. So whatever survives is probably good.

> [!INTUITION]
> We do not prove that the learner is right. We prove that a *badly wrong* hypothesis would very probably have been found out. It is a theory of catching liars.

### Step 2 — Visual mental model

Imagine the hypothesis space as a hall full of people, each with a hidden error rate. Every training example is a question put to everyone; anybody who answers wrongly leaves. After $m$ questions we choose someone who remains (a *consistent* hypothesis). The danger is a bad person with a lucky streak. More people in the hall (larger $\lvert\mathcal H\rvert$) means more chances for luck; more questions (larger $m$) means less.

### Step 3 — Full development

In this module we write $m$ for the number of examples, following Mitchell and most of the learning-theory literature. Everywhere else it is $N$.

#### The PAC framework

Examples are drawn i.i.d. from an unknown, *arbitrary* but fixed distribution $\mathcal D$. The target is $c\in\mathcal C$, and the true error is $error_{\mathcal D}(h)=P_{x\sim\mathcal D}[c(x)\ne h(x)]$. Two concessions are unavoidable:

- We cannot demand *zero* error, since rare cases may never appear. So we tolerate $\epsilon$: "**approximately** correct".
- We cannot demand *certain* success, since the sample may be freakish. So we tolerate failure with probability $\delta$: "**probably**".

> [!KEY]
> **PAC-learnability.** $\mathcal C$ is PAC-learnable by $L$ using $\mathcal H$ if for all $c\in\mathcal C$, all distributions $\mathcal D$ and all $\epsilon,\delta\in(0,\frac12)$, $L$ outputs with probability at least $1-\delta$ some $h\in\mathcal H$ with $error_{\mathcal D}(h)\le\epsilon$, in time polynomial in $1/\epsilon$, $1/\delta$, the size $n$ of an instance, and the size of $c$.

Note what is *not* assumed: nothing about the form of $\mathcal D$. What *is* assumed: training and test data come from the same $\mathcal D$.

#### Finite $\mathcal H$, consistent learner

*This is exit test number two.*

> [!MATH]
> **Theorem (Haussler).** Let $\mathcal H$ be finite and let $m\ge1$ i.i.d. noise-free examples be drawn. The probability that some $h\in\mathcal H$ is consistent with all of them and yet has true error greater than $\epsilon$ is at most $\lvert\mathcal H\rvert e^{-\epsilon m}$.
>
> **Proof.**
>
> *One bad hypothesis.* Let $error_{\mathcal D}(h)>\epsilon$. A random example agrees with $h$ with probability less than $1-\epsilon$. The $m$ examples are independent, so $P(h\text{ consistent with all }m)<(1-\epsilon)^m$.
>
> *All bad hypotheses.* Let $h_1,\dots,h_k$ be the bad ones, $k\le\lvert\mathcal H\rvert$. By the **union bound** $P(A_1\cup\dots\cup A_k)\le\sum_iP(A_i)$, whatever the dependence between the events,
>
> $$ P(\text{some bad }h\text{ survives})\le k(1-\epsilon)^m\le\lvert\mathcal H\rvert(1-\epsilon)^m\le\lvert\mathcal H\rvert e^{-\epsilon m}, $$
>
> where the last step uses $1-\epsilon\le e^{-\epsilon}$. $\blacksquare$

Demand that this failure probability be at most $\delta$ and solve: $\lvert\mathcal H\rvert e^{-\epsilon m}\le\delta$ gives

$$\boxed{\,m\ge\frac1\epsilon\left(\ln\lvert\mathcal H\rvert+\ln\frac1\delta\right)\,}$$

**What each symbol costs:**

| Symbol | In words | Price |
|---|---|---|
| $1/\epsilon$ | accuracy | *linear*: half the error costs twice the data |
| $\ln\frac1\delta$ | confidence | *logarithmic*: from 95% to 99.9999% adds only $\ln\frac{0.05}{10^{-6}}\approx11$ to the bracket. Certainty is cheap |
| $\ln\lvert\mathcal H\rvert$ | the richness of the language, *your bias* | logarithmic in the number of hypotheses, i.e. linear in the bits needed to name one |
| $c,\mathcal D$ | the target and the world | *absent*: the bound holds for all of them |

In Mitchell's language, after that many examples the version space is, with probability $1-\delta$, **$\epsilon$-exhausted**: every surviving hypothesis has error below $\epsilon$. So *any* consistent learner will do. The bias of P1.2 has become a number, $\ln\lvert\mathcal H\rvert$.

**Example: conjunctions.** For $n$ Boolean variables each literal may appear positively, negated, or not at all: $\lvert\mathcal H\rvert=3^n$ (ignoring the always-false hypothesis). So $m\ge\frac1\epsilon\left(n\ln3+\ln\frac1\delta\right)$. With $n=10$, $\epsilon=0.1$, $\delta=0.05$: $m\ge10(10.99+3.00)=139.8$, so 140 examples suffice. This is linear in $n$, and Find-S takes $O(n)$ time per example, so conjunctions are PAC-learnable.

**Example: the unbiased learner.** All Boolean functions on $n$ variables: $\lvert\mathcal H\rvert=2^{2^n}$, so $m\ge\frac1\epsilon\left(2^n\ln2+\ln\frac1\delta\right)$. For $n=10$ this is $7128$ examples, although there are only $1024$ different instances! The theory has rediscovered the futility of bias-free learning.

> [!TEACHER NOTE]
> **Statistical and computational difficulty are different.** For $k$-term DNF formulas (a disjunction of $k$ conjunctions), $\ln\lvert\mathcal H\rvert\le nk\ln3$ is small, so few examples suffice, but *finding* a consistent formula is NP-hard for fixed $k\ge2$. Surprisingly, every such formula can be rewritten as a $k$-CNF. That class is *larger*, yet a consistent member can be found in polynomial time. A richer hypothesis space can make learning *easier* to compute, at the price of somewhat more data. Remember this when you meet over-parameterized networks.

#### Agnostic learning: when the target may not be in $\mathcal H$

Real data are noisy and our model class is wrong. Then no $h$ may be consistent, and the best we can ask for is an $h$ close to the *best in class*. Now we need the training error to be a good **estimate** of the true error, for all $h$ at once.

> [!MATH]
> **Hoeffding's inequality.** For i.i.d. $Z_i\in[0,1]$ with mean $\mu$: $P(\mu-\bar Z>\epsilon)\le e^{-2m\epsilon^2}$, and $P(\lvert\bar Z-\mu\rvert>\epsilon)\le2e^{-2m\epsilon^2}$.
>
> **Uniform convergence for finite $\mathcal H$.** Apply it to $Z_i=\mathbb I(h(x_i)\ne y_i)$ for each *fixed* $h$, then take the union bound:
>
> $$ P\left(\max_{h\in\mathcal H}\left\lvert\hat R(h)-R(h)\right\rvert>\epsilon\right)\le2\lvert\mathcal H\rvert e^{-2m\epsilon^2}. $$
>
> **Consequence for ERM.** If the maximum deviation is at most $\epsilon$, then, with $h^\star$ the best in $\mathcal H$,
>
> $$ R(\hat h)\le\hat R(\hat h)+\epsilon\le\hat R(h^\star)+\epsilon\le R(h^\star)+2\epsilon. \qquad\blacksquare $$

The middle step is where ERM is used: $\hat h$ has the smallest *training* error. Solving for $m$:

- *One-sided*, for "the true error of my chosen $h$ exceeds its **training** error by at most $\epsilon$" (Mitchell's form):

$$m\ge\frac1{2\epsilon^2}\left(\ln\lvert\mathcal H\rvert+\ln\frac1\delta\right).$$

- *Two-sided*, for the chain above, giving $R(\hat h)\le\min_hR(h)+2\epsilon$: $\;m\ge\frac{1}{2\epsilon^2}\ln\frac{2\lvert\mathcal H\rvert}\delta$.

For the ten-variable conjunctions with $\epsilon=0.1$, $\delta=0.05$ these give 700 and 734, against 140 in the noise-free case. *The price of accuracy has gone from $1/\epsilon$ to $1/\epsilon^2$.* Estimating a rate is harder than catching a liar.

*Why must we take the union over all of $\mathcal H$, although we use only one $\hat h$?* Because $\hat h$ was chosen by *looking at the data*. For a fixed hypothesis Hoeffding alone suffices, and that is why a test set, untouched by the choice, needs no $\ln\lvert\mathcal H\rvert$ term.

#### Infinite $\mathcal H$: shattering and the VC dimension

Linear classifiers have infinitely many hypotheses, and $\ln\infty$ is no use. But on $m$ points there are at most $2^m$ *different labellings*. Count behaviours, not hypotheses.

- $\mathcal H$ **shatters** a set $S$ if it can realize all $2^{\lvert S\rvert}$ labellings of $S$.
- **VC dimension** $VC(\mathcal H)$: the size of the *largest* finite set that $\mathcal H$ can shatter ($\infty$ if arbitrarily large sets can be shattered).

To prove $VC(\mathcal H)=d$ you need two things: exhibit **one** set of $d$ points that is shattered, and show that **no** set of $d+1$ points is.

If $\mathcal H$ shatters $d$ points it contains at least $2^d$ hypotheses, so $VC(\mathcal H)\le\log_2\lvert\mathcal H\rvert$.

**Intervals on the line**, $h(x)=\mathbb I(a<x<b)$: any two points can be shattered (none, left only, right only, both). For three points $x_1<x_2<x_3$ the labelling $+,-,+$ is impossible. So $VC=2$.

**Half-planes in $\mathbb R^2$:** three non-collinear points can be shattered. Four never can: either one lies inside the triangle of the others (or on it), and cannot be isolated from them, or they form a quadrilateral, and labelling opposite corners alike (XOR) defeats every line. $VC=3$.

> [!MATH]
> **Affine hyperplanes in $\mathbb R^d$ have VC dimension exactly $d+1$.**
>
> **At least $d+1$.** Take $\mathbf x_0=\mathbf 0$ and $\mathbf x_i=\mathbf e_i$ for $i=1,\dots,d$. For any labels $y_0,\dots,y_d\in\{-1,+1\}$ set $b=\frac{y_0}2$ and $w_i=y_i$. Then $\mathbf w^\top\mathbf x_0+b=\frac{y_0}2$ has the sign of $y_0$, and $\mathbf w^\top\mathbf x_i+b=y_i+\frac{y_0}2$ has the sign of $y_i$. All labellings are realized.
>
> **At most $d+1$ (Radon's argument).** Take any $d+2$ points. The $d+2$ vectors $(\mathbf x_i,1)\in\mathbb R^{d+1}$ are linearly dependent, so there are coefficients $a_i$, not all zero, with $\sum_ia_i\mathbf x_i=\mathbf 0$ and $\sum_ia_i=0$. Let $P=\{i:a_i>0\}$ and $Q=\{i:a_i<0\}$; both are non-empty and $\sum_Pa_i=\sum_Q\lvert a_i\rvert=:s>0$. Then
>
> $$ \mathbf z=\sum_{i\in P}\frac{a_i}s\mathbf x_i=\sum_{i\in Q}\frac{\lvert a_i\rvert}s\mathbf x_i $$
>
> lies in the convex hull of both groups. If a hyperplane had $P$ strictly on the positive side and $Q$ on the other, $\mathbf z$ would be on both sides at once. So this labelling is impossible. $\blacksquare$

| Hypothesis class | VC dimension |
|---|---|
| intervals on $\mathbb R$ | 2 |
| axis-parallel rectangles in $\mathbb R^2$ | 4 |
| affine hyperplanes in $\mathbb R^d$ | $d+1$ |
| conjunctions of up to $n$ Boolean literals | $n$ (for $n\ge2$) |
| $\mathbb I(\sin(ax)>0)$, one parameter | $\infty$ |
| 1-nearest neighbour | $\infty$ |
| layered acyclic networks of $s$ perceptrons with $r$ inputs each | $\le2(r+1)s\log_2(es)$ |

So a one-parameter class may be infinitely rich and a many-parameter class modest. VC dimension measures what a class can *do*, not how it is written.

**Sauer's lemma: why finite VC dimension is enough.** Let $\Pi_{\mathcal H}(m)$ be the largest number of distinct labellings of $m$ points. If $VC(\mathcal H)=d$, then

$$\Pi_{\mathcal H}(m)\le\sum_{i=0}^{d}\binom mi\le\left(\frac{em}d\right)^d\quad(m\ge d\ge1).$$

> [!INTUITION]
> Up to $m=d$ the class may be able to do *anything*: $2^m$ labellings, exponential growth, no learning. The instant $m$ exceeds $d$, growth collapses to a *polynomial* of degree $d$. There is nothing in between. For $d=3$ and $m=20$: at most $1351$ labellings out of $1\,048\,576$. From that moment on, each further example teaches something.
>
> *Why?* By induction: remove one point $x$. The labellings of the remaining $m-1$ points number at most $\sum_{i\le d}\binom{m-1}i$. The extra ones are those that extend to $x$ in *both* ways. That sub-family can shatter at most $d-1$ points, because adding $x$ would give one more. So there are at most $\sum_{i\le d-1}\binom{m-1}i$ extras, and Pascal's rule adds the two sums to $\sum_{i\le d}\binom mi$.

Now $\ln\Pi_{\mathcal H}(2m)\approx d\ln\frac{2em}d$ can play the role of $\ln\lvert\mathcal H\rvert$. (The rigorous proof compares the sample with a second "ghost" sample of size $m$, so that only finitely many labellings ever matter.) The resulting bound for consistent learners (Blumer et al., as given by Mitchell) is

$$m\ge\frac1\epsilon\left(4\log_2\frac2\delta+8\,VC(\mathcal H)\log_2\frac{13}\epsilon\right).$$

For lines in the plane ($VC=3$), $\epsilon=0.1$, $\delta=0.05$: about $1899$ examples. In practice far fewer do. The bound is a worst case over *all* distributions and targets.

**A lower bound shows that VC dimension is the right quantity.** For $VC(\mathcal C)\ge2$, $\epsilon<\frac18$ and $\delta<\frac1{100}$, any learner needs in the worst case at least $\max\left[\frac1\epsilon\log\frac1\delta,\;\frac{VC(\mathcal C)-1}{32\epsilon}\right]$ examples. So finite VC dimension is not only sufficient but *necessary* for distribution-free learning.

**In agnostic form** (Bishop and Murphy quote versions of it): with probability at least $1-\delta$, for all $h\in\mathcal H$ simultaneously,

$$R(h)\le\hat R(h)+O\left(\sqrt{\frac{d\ln(m/d)+\ln(1/\delta)}m}\right).$$

Training error plus a price for complexity. Minimizing the right-hand side over nested classes *is* structural risk minimization.

#### The mistake-bound model

A different question: examples arrive one at a time, you predict, then you are told the truth. How many mistakes will you make *in total* before you have the concept? No distribution, no i.i.d. assumption; an adversary may choose the order.

**Find-S on conjunctions of $n$ Boolean literals: at most $n+1$ mistakes.** Start with all $2n$ literals. Its hypothesis is always at least as specific as the target, so it errs only on positives. The first such mistake removes exactly $n$ literals (those contradicted by that example), and each later mistake removes at least one of the remaining $n$. Total: at most $1+n$.

**Halving algorithm.** Keep the version space; predict by majority vote; delete those that were wrong. Every mistake means that *at least half* were wrong, so the version space at least halves. Since the target always survives,

$$M_{Halving}\le\left\lfloor\log_2\lvert\mathcal H\rvert\right\rfloor.$$

It may make no mistakes and still learn, as the minority is deleted even when the majority was right. The optimal mistake bound satisfies $VC(\mathcal C)\le Opt(\mathcal C)\le M_{Halving}(\mathcal C)\le\log_2\lvert\mathcal C\rvert$, tying the two theories together.

**Weighted Majority.** Halving expels an expert after one error: fatal if there is noise, or if nobody is perfect. Be gentler. Give each of $n$ predictors a weight $w_i=1$; predict with the weighted vote; multiply the weight of each wrong predictor by $\beta<1$.

> [!MATH]
> **Theorem.** With $\beta=\frac12$, if the best of the $n$ predictors makes $k$ mistakes, Weighted Majority makes at most $2.41\,(k+\log_2n)$.
>
> **Proof.** Let $W$ be the total weight, initially $n$. When the algorithm errs, at least half of the weight voted wrongly, and that part is halved. So $W$ drops to at most $\frac34W$. After $M$ mistakes, $W\le n\left(\frac34\right)^M$. But the best predictor alone still holds weight $\left(\frac12\right)^k$, which cannot exceed $W$:
>
> $$ \left(\tfrac12\right)^k\le n\left(\tfrac34\right)^M\;\Longrightarrow\;M\le\frac{k+\log_2n}{-\log_2\frac34}\approx2.41\,(k+\log_2n). \qquad\blacksquare $$

For general $\beta$ the bound is $\dfrac{k\log_2\frac1\beta+\log_2n}{\log_2\frac2{1+\beta}}$. *Example:* $n=16$ experts, the best makes $k=5$ errors: at most $2.41(5+4)\approx21.7$, so 21 mistakes, on *any* sequence, even one designed by an enemy. The number of experts enters only logarithmically, so inviting a thousand fools is cheap. This is the ancestor of boosting (Part 4) and of online learning.

### Step 4 — Algorithmic recipe

1. **Quantify the bias.** Compute $\ln\lvert\mathcal H\rvert$ or $VC(\mathcal H)$. On a computer every model is finite: $D$ parameters at 32 bits give $\ln\lvert\mathcal H\rvert\le32D\ln2$.
2. **Choose the scenario**: realizable ($1/\epsilon$) or agnostic ($1/\epsilon^2$).
3. **Solve for** $m$, or, with $m$ fixed, for $\epsilon$.
4. **Use the result for *scaling***, not as a literal prescription: how does the need for data grow if I double the features?
5. For an actual number, use a held-out set: with $\lvert\mathcal H\rvert=1$, Hoeffding gives $\pm\sqrt{\ln(2/\delta)/(2m)}$, which is $\pm1.4\%$ for $m=10\,000$ at 95%.

### Step 5 — Cross-book synthesis

| Topic | Mitchell Ch. 7 | Bishop §7.1.5 | Murphy §6.5.4 | Goodfellow §5.2 |
|---|---|---|---|---|
| Depth | full: PAC, VC, mistakes | one page | the finite bound proved; VC mentioned | capacity, VC mentioned |
| Opinion | a foundation of the field | bounds are "very conservative" | "usually very loose"; cross-validation is slow but preferred | "rarely used in practice" for deep learning |

**Who is right?** All of them. Classical bounds are often vacuous for deep networks: 10 million weights and 1 million examples give a bound above 100%. But the theory tells us *which quantities matter*, why held-out data can be trusted, and why some restriction is unavoidable. Bayesians add that PAC is a worst case over all distributions, whereas the world is not that hostile. Tighter, data-dependent tools (margins in Part 3, Rademacher complexity, PAC-Bayes) continue the same programme.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"VC dimension $d$ means that every set of $d$ points can be shattered."** No: only that *some* set can. Three collinear points cannot be shattered by lines, although lines in the plane have VC dimension 3.

And a second confusion, just as common:

> [!PITFALL]
> **$\delta$ is not the error rate.** $\epsilon$ is how wrong the hypothesis may be; $\delta$ is how often the whole training procedure may fail to deliver such a hypothesis.

**Check yourself.**

> [!CHECKPOINT]
> **Q1.** Your classifier class doubles its number of hypotheses. How many more examples do you need in the realizable case?
>
> **A1.** Only $\frac{\ln2}\epsilon$ more; for $\epsilon=0.01$ about 69.
>
> **Q2.** A colleague tunes a model for weeks on a fixed "test" set and quotes Hoeffding's inequality with $\lvert\mathcal H\rvert=1$. What went wrong?
>
> **A2.** The hypothesis was chosen by looking at that set, so it is not fixed in advance. At the very least the union bound over all configurations tried is needed, and even that ignores adaptive choices.

---

## Putting It All Together

### The five threads of Part 1

1. **No bias, no learning.** The version-space vote (P1.2), No Free Lunch (P1.3), infinite VC dimension (P1.12) and priors that never rule anything out (P1.9) are four faces of one fact. Your assumptions do not contaminate learning; they make it possible. So state them.
2. **Everything is a KL divergence.** Maximum likelihood minimizes one. Maximum entropy is proved with one. The expected log Bayes factor is one. Mutual information is one. For exponential families it is the gap under a convex function.
3. **Complexity is always paid for.** In variance (P1.11), in the Occam factor (P1.9), in $\ln\lvert\mathcal H\rvert$ or $d_{VC}$ (P1.12), in bits (MDL). Different currencies, one invoice.
4. **Average rather than maximize, when you can afford it.** Posterior predictives beat plug-in estimates, Bayes-optimal beats MAP classification, shrinkage beats the MLE.
5. **Beliefs are not actions, and training scores are not truth.** A loss function converts the first; an untouched test set corrects the second.

### One idea, four vocabularies

| Idea | Mitchell | Bishop | Murphy | Goodfellow et al. |
|---|---|---|---|---|
| what limits the learner | inductive bias, $\lvert\mathcal H\rvert$, VC | model complexity $M$ | capacity, prior | representational and effective capacity |
| penalizing complexity | MDL, short trees | $\lambda=\alpha/\beta$, evidence | MAP, RRM, BIC | weight decay, regularization |
| checking the result | sample error with interval | held-out set, evidence | CV, risk bounds | validation and test split |
| ideal prediction | Bayes-optimal classifier | predictive distribution | posterior predictive | "integrate over $\boldsymbol\theta$" |

### Formula sheet

| Name | Formula |
|---|---|
| LMS rule | $w_i\leftarrow w_i+\eta\,(y-\hat y)\,x_i$ |
| Shell fraction | $1-(1-\epsilon)^D$ |
| Entropy, cross-entropy, KL | $\mathbb H(p,q)=\mathbb H(p)+\mathrm{KL}(p\,\Vert\,q)$ |
| KL of Gaussians | $\ln\frac{\sigma_2}{\sigma_1}+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12$ |
| Mutual information | $\mathbb I(X;Y)=\mathbb H(X)-\mathbb H(X\mid Y)$ |
| SVD, pseudoinverse | $\mathbf A=\mathbf U\mathbf D\mathbf V^\top,\;\mathbf A^+=\mathbf V\mathbf D^+\mathbf U^\top$ |
| Change of variables | $p_y(\mathbf y)=p_x(\mathbf x)\lvert\det\partial\mathbf x/\partial\mathbf y\rvert$ |
| Gradient descent rate | $\frac{\kappa-1}{\kappa+1}$ at $\epsilon=\frac2{\lambda_{\max}+\lambda_{\min}}$; stable iff $\epsilon<\frac2{\lambda_{\max}}$ |
| Log-sum-exp | $m+\log\sum_je^{z_j-m},\;m=\max_jz_j$ |
| KKT | $\nabla f+\sum\mu_i\nabla g_i+\sum\lambda_j\nabla h_j=\mathbf 0,\;\mu_i\ge0,\;\mu_ig_i=0$, feasible |
| Euler–Lagrange | $\frac{\partial G}{\partial y}=\frac{d}{dx}\frac{\partial G}{\partial y'}$ |
| Gaussian conditional | $\boldsymbol\mu_1+\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}(\mathbf x_2-\boldsymbol\mu_2),\;\;\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ |
| Linear-Gaussian posterior precision | $\boldsymbol\Sigma_x^{-1}+\mathbf A^\top\boldsymbol\Sigma_y^{-1}\mathbf A$ |
| Exponential family | $\nabla A=\mathbb E[\mathbf T],\;\nabla^2A=\operatorname{Cov}[\mathbf T]$ |
| Conjugate update | $\nu_N=\nu_0+N,\;\nu_N\bar{\boldsymbol\tau}_N=\nu_0\bar{\boldsymbol\tau}_0+\sum_n\mathbf T(x_n)$ |
| Laplace evidence | $\log p(\mathcal D,\hat{\boldsymbol\theta})+\frac K2\log2\pi-\frac12\log\lvert\mathbf H\rvert$ |
| BIC | $\log p(\mathcal D\mid\hat{\boldsymbol\theta})-\frac K2\log N$ |
| Binary decision threshold | $p>\frac{L_{FP}}{L_{FP}+L_{FN}}$ |
| Bias–variance | $\sigma^2+(f-\bar f)^2+\mathbb E[(\hat f-\bar f)^2]$ |
| MLE asymptotics | $\hat\theta\approx\mathcal N\left(\theta^\star,\frac1{N\,I(\theta^\star)}\right)$ |
| Error interval | $e\pm1.96\sqrt{e(1-e)/n}$ |
| PAC, realizable | $m\ge\frac1\epsilon\left(\ln\lvert\mathcal H\rvert+\ln\frac1\delta\right)$ |
| PAC, agnostic (one-sided) | $m\ge\frac1{2\epsilon^2}\left(\ln\lvert\mathcal H\rvert+\ln\frac1\delta\right)$ |
| Hyperplanes in $\mathbb R^d$ | $VC=d+1$ |

### Corrections to the source books used in this Part

Good books contain slips. While checking the calculations I found these. If you read the originals side by side, note them in the margin.

| Place | Printed | Should be |
|---|---|---|
| Murphy §5.7.2, Exercise 5.10 | odds threshold $c/(1+c)$ when $L_{FN}=cL_{FP}$ | odds threshold $1/c$, i.e. $p>1/(1+c)$ |
| Murphy §5.4.4.1 | second mixture component $\operatorname{Beta}(10,10)$ | $\operatorname{Beta}(30,10)$, which reproduces the printed posterior |
| Murphy Eq. 5.52, 5.54 | $I=-\mathbb E[(\text{score})^2]$ | $I=+\mathbb E[(\text{score})^2]=-\mathbb E[\text{second derivative}]$ |
| Bishop §3.4, after Eq. 3.72 | first term "will typically decrease" with complexity | increase (a better best fit) |
| Mitchell §5.5.1 | "the probability that" one true error exceeds the other is 0.95 | confidence of the *procedure*; a probability only with a prior |

---

## Part 1 Mastery Exam

*Closed book, about three hours. Do each question on paper before reading its answer. Full marks require the reasoning, not only the number.*

### Section A — Learning, bias and generalization

**Question 1 (version spaces).** Objects have Size $\in\{$Small, Large$\}$, Colour $\in\{$Red, Blue$\}$ and Shape $\in\{$Circle, Triangle$\}$. Hypotheses are conjunctions.

- (a) How many semantically distinct hypotheses and how many concepts are there?
- (b) Trace $S$ and $G$ for: (Small, Red, Circle) +; (Large, Red, Triangle) −; (Small, Blue, Circle) +; (Small, Red, Triangle) −.
- (c) Which query would finish the job?

> [!CHECKPOINT]
> **Answer 1.** (a) $1+3^3=28$ hypotheses; $2^8=256$ concepts.
>
> (b) After the first $+$: $S=\{(\text{Small, Red, Circle})\}$ and $G=\{(?,?,?)\}$. The negative (Large, Red, Triangle): Small rejects it and lies above $S$; Blue rejects it but is not above $S$; Circle rejects it and lies above $S$. So $G=\{(\text{Small},?,?),(?,?,\text{Circle})\}$. The second $+$ generalizes Colour: $S=\{(\text{Small},?,\text{Circle})\}$; both members of $G$ accept it. The last negative (Small, Red, Triangle) is accepted by $(\text{Small},?,?)$, which must be specialized. Blue is not above $S$; Circle gives $(\text{Small},?,\text{Circle})$, which is less general than $(?,?,\text{Circle})$ and is dropped. Final: $S=\{(\text{Small},?,\text{Circle})\}$, $G=\{(?,?,\text{Circle})\}$.
>
> (c) Two hypotheses remain, differing only on *large circles*. Ask about (Large, any colour, Circle): "yes" leaves only $(?,?,\text{Circle})$, "no" leaves only $(\text{Small},?,\text{Circle})$.

**Question 2 (futility).** Prove that if $\mathcal H$ contains all Boolean functions on a finite $\mathcal X$, a version-space learner can never classify an unseen instance. What does the PAC bound say about this $\mathcal H$ when $\mathcal X=\{0,1\}^n$?

> [!CHECKPOINT]
> **Answer 2.** For unseen $x$ and $h\in VS$, let $h'$ agree with $h$ except at $x$. It is consistent with the same data and lies in $\mathcal H$, so $h'\in VS$. The map $h\mapsto h'$ is an involution without fixed points, so $VS$ splits into pairs that disagree at $x$: the vote is always tied. For PAC, $\ln\lvert\mathcal H\rvert=2^n\ln2$, so $m\ge\frac1\epsilon(2^n\ln2+\ln\frac1\delta)$. This is exponential in $n$, and larger than the number of distinct instances for every $\epsilon<\ln2$.

**Question 3 (dimensionality).** (a) In $D=100$ dimensions, what fraction of a ball's volume lies within 2% of its surface? (b) Data are uniform in $[0,1]^{100}$. What edge length does a sub-cube need to contain 1% of the data? (c) Why does $k$-nearest-neighbours nevertheless work on images with thousands of pixels?

> [!CHECKPOINT]
> **Answer 3.** (a) $1-0.98^{100}=1-0.1326=0.867$. (b) $0.01^{1/100}=0.955$. The "neighbourhood" spans 95.5% of every axis. (c) Images concentrate near manifolds of much lower dimension. Distances *along* the manifold remain informative, so the effective $D$ is the intrinsic dimension and not the number of pixels.

### Section B — Mathematical tools

**Question 4 (KL).** Let $p=\mathcal N(0,1)$ and $q=\mathcal N(1,4)$ (variance 4). Compute both KL divergences. Which direction would you minimize to fit a unimodal $q$ to a multimodal $p$ if missing a mode were catastrophic?

> [!CHECKPOINT]
> **Answer 4.** $\mathrm{KL}(p\,\Vert\,q)=\ln2+\frac{1+1}{8}-\frac12=0.443$ nats. $\mathrm{KL}(q\,\Vert\,p)=\ln\frac12+\frac{4+1}2-\frac12=1.307$ nats. The second is larger, because $q$ puts mass where the narrow $p$ is tiny. To avoid missing a mode, minimize the *forward* divergence $\mathrm{KL}(p\,\Vert\,q)$: it becomes huge when $q\approx0$ somewhere $p>0$.

**Question 5 (Jensen).** Prove $\mathrm{KL}(p\,\Vert\,q)\ge0$ and deduce that $\mathbb I(X;Y)\ge0$ and that $\mathbb H(X)\le\log K$.

> [!CHECKPOINT]
> **Answer 5.** On the support of $p$, $-\mathrm{KL}(p\,\Vert\,q)=\mathbb E_p\left[\log\frac{q(x)}{p(x)}\right]\le\log\mathbb E_p\left[\frac{q(x)}{p(x)}\right]=\log\sum_{p(x)>0}q(x)\le\log1=0$, by Jensen for the concave $\log$. Equality forces $q/p$ to be constant and $q$ to have all its mass on the support of $p$, hence $p=q$. Mutual information is $\mathrm{KL}(p(x,y)\Vert\,p(x)p(y))\ge0$. With uniform $u$: $0\le\mathrm{KL}(p\,\Vert\,u)=\sum_xp\log p+\log K=\log K-\mathbb H(X)$.

**Question 6 (conditioning and numerics).** (a) $f(\mathbf x)=\frac12\mathbf x^\top\operatorname{diag}(1,50)\mathbf x$. For which learning rates does gradient descent converge? What is the best fixed rate, and how many steps reduce the error by $10^4$? (b) Evaluate $\log(e^{-1000}+e^{-1001})$ safely.

> [!CHECKPOINT]
> **Answer 6.** (a) Convergence iff $0<\epsilon<\frac2{50}=0.04$. The best is $\epsilon=\frac2{51}=0.0392$ with factor $\rho=\frac{49}{51}=0.9608$. Steps: $\frac{\ln10^4}{-\ln0.9608}=230.2$, so 231. Newton's method needs one. (b) With $m=-1000$: $-1000+\ln(1+e^{-1})=-1000+0.3133=-999.687$. The naive formula gives $\log0=-\infty$.

**Question 7 (KKT).** Project $\mathbf a=(0.9,0.5,-0.2)$ onto the probability simplex: minimize $\frac12\lVert\mathbf x-\mathbf a\rVert^2$ subject to $\sum_ix_i=1$, $x_i\ge0$. Verify all the KKT conditions.

> [!CHECKPOINT]
> **Answer 7.** With $g_i=-x_i\le0$, $L=\frac12\lVert\mathbf x-\mathbf a\rVert^2+\lambda(\sum_ix_i-1)-\sum_i\mu_ix_i$. Stationarity: $x_i=a_i-\lambda+\mu_i$. If $x_i>0$ then $\mu_i=0$ and $x_i=a_i-\lambda$; otherwise $x_i=0$. So $x_i=\max(a_i-\lambda,0)$.
>
> Suppose that the first two are positive: $1.4-2\lambda=1$ gives $\lambda=0.2$ and $\mathbf x=(0.7,0.3,0)$. Check the third: $\mu_3=x_3-a_3+\lambda=0+0.2+0.2=0.4\ge0$ ✓. Primal feasible ✓. Complementary slackness: $\mu_1=\mu_2=0$ and $x_3=0$ ✓. The problem is convex, so this is the global optimum. Note that the projection produced an exact zero, like $L_1$ regularization.

**Question 8 (calculus of variations).** Among all functions $f$, find the minimizer of $\mathbb E[(y-f(\mathbf x))^2]$, and separately of $\mathbb E[\lvert y-f(\mathbf x)\rvert]$.

> [!CHECKPOINT]
> **Answer 8.** Neither integrand contains derivatives of $f$, so optimize pointwise. Squared: $\int2(f(\mathbf x)-y)p(\mathbf x,y)\,dy=0$, so $f(\mathbf x)=\mathbb E[y\mid\mathbf x]$. Absolute: $\int\operatorname{sign}(f(\mathbf x)-y)p(y\mid\mathbf x)\,dy=0$, so $P(y<f\mid\mathbf x)=P(y>f\mid\mathbf x)$, the conditional median.

### Section C — Estimation, Bayes and decisions

**Question 9 (Beta–Bernoulli).** Ten trials give 7 successes; the prior is uniform. Find (a) the MLE, the MAP estimate and the posterior mean; (b) the probability that the next *two* trials both succeed; (c) the Bayes factor against $\theta=\frac12$.

> [!CHECKPOINT]
> **Answer 9.** The posterior is $\operatorname{Beta}(8,4)$. (a) MLE $0.7$; MAP $\frac{8-1}{12-2}=0.7$ (a uniform prior does not move the mode); mean $\frac8{12}=0.667$. (b) $\mathbb E[\theta^2]=\frac{8\cdot9}{12\cdot13}=0.4615$, compared with $0.49$ from plugging in the MLE and $0.444$ from the posterior mean. (c) $p(\mathcal D\mid M_1)=B(8,4)=\frac{7!\,3!}{11!}=\frac1{1320}$ and $p(\mathcal D\mid M_0)=\frac1{1024}$, so $BF_{1,0}=\frac{1024}{1320}=0.78$. Seven successes in ten slightly *favour* the fair coin.

**Question 10 (Gaussian conditioning).** Let $\boldsymbol\mu=(1,2)$ and $\boldsymbol\Sigma=\begin{pmatrix}4&2\\2&3\end{pmatrix}$. Find $p(x_1\mid x_2=5)$ and check it against the precision matrix.

> [!CHECKPOINT]
> **Answer 10.** Mean $1+\frac23(5-2)=3$; variance $4-\frac{2\cdot2}3=\frac83$. The precision matrix is $\boldsymbol\Lambda=\frac18\begin{pmatrix}3&-2\\-2&4\end{pmatrix}$, so $\Lambda_{11}^{-1}=\frac83$ ✓, and the mean is $1-\Lambda_{11}^{-1}\Lambda_{12}(5-2)=1+\frac83\cdot\frac14\cdot3=3$ ✓.

**Question 11 (exponential family).** Write $p(x\mid\lambda)=\lambda e^{-\lambda x}$, $x\ge0$, in canonical form. Derive its mean and variance from $A$, its MLE, and its conjugate prior.

> [!CHECKPOINT]
> **Answer 11.** $\eta=-\lambda$, $T(x)=x$, $h=1$, $A(\eta)=-\log(-\eta)$. $A'=-\frac1\eta=\frac1\lambda$ (mean) and $A''=\frac1{\eta^2}=\frac1{\lambda^2}$ (variance). Moment matching: $\frac1{\hat\lambda}=\bar x$. Conjugate prior: $\exp(\nu_0\bar\tau_0\eta-\nu_0A(\eta))=\lambda^{\nu_0}e^{-\nu_0\bar\tau_0\lambda}$, which, read as a density in $\lambda$, is $\operatorname{Ga}(\nu_0+1,\;\text{rate }\nu_0\bar\tau_0)$. (The Jacobian $\lvert d\eta/d\lambda\rvert=1$.) After $N$ observations: shape $\nu_0+N+1$, rate $\nu_0\bar\tau_0+\sum_nx_n$.

**Question 12 (decisions).** Missing a defect costs 9, a false alarm costs 1, and sending an item to an inspector costs 0.4. For which $p=P(\text{defect}\mid\mathbf x)$ do you accept, reject or inspect?

> [!CHECKPOINT]
> **Answer 12.** Expected costs: declare "defect" $1-p$; declare "fine" $9p$; inspect $0.4$. Declare "defect" when $1-p\le0.4$, i.e. $p\ge0.6$. Declare "fine" when $9p\le0.4$, i.e. $p\le0.044$. Inspect in between. Without an inspector the threshold would be $\frac1{1+9}=0.1$, which lies inside the inspection zone, as it must: that is where the other two actions are equally bad.

**Question 13 (model comparison).** Explain why a "very vague" prior can make the Bayes factor favour the null hypothesis for almost any data, although the posterior for $\theta$ under $M_1$ is hardly affected.

> [!CHECKPOINT]
> **Answer 13.** The evidence averages the likelihood over the prior. With prior width $\tau$, the prior density near the data is about $1/\tau$, so $p(\mathcal D\mid M_1)\propto1/\tau\to0$, while $p(\mathcal D\mid M_0)$ is fixed. So $BF_{0,1}\to\infty$. In the posterior under $M_1$, the same factor $1/\tau$ appears in the numerator and the denominator and cancels. Estimation is robust to vagueness; comparison is not. This is the Jeffreys–Lindley paradox.

### Section D — Guarantees

**Question 14 (exit test 1: bias–variance).** State the assumptions and derive the decomposition of $\mathbb E[(y-\hat f_{\mathcal D}(\mathbf x))^2]$. Say why each cross term vanishes.

> [!CHECKPOINT]
> **Answer 14.** Assume $y=f(\mathbf x)+\varepsilon$, $\mathbb E[\varepsilon]=0$, $\operatorname{var}\varepsilon=\sigma^2$, with the *test* noise $\varepsilon$ independent of $\mathcal D$. Write $\bar f=\mathbb E_{\mathcal D}[\hat f_{\mathcal D}]$ and split $y-\hat f=\varepsilon+(f-\bar f)+(\bar f-\hat f)$. Square and take expectations:
>
> $$ \mathbb E[(y-\hat f)^2]=\underbrace{\mathbb E[\varepsilon^2]}_{\sigma^2}+\underbrace{(f-\bar f)^2}_{\text{bias}^2}+\underbrace{\mathbb E_{\mathcal D}[(\bar f-\hat f)^2]}_{\text{variance}}+2T_1+2T_2+2T_3. $$
>
> $T_1=\mathbb E[\varepsilon](f-\bar f)=0$ because the noise has mean zero. $T_2=\mathbb E[\varepsilon(\bar f-\hat f)]=\mathbb E[\varepsilon]\,\mathbb E[\bar f-\hat f]=0$ by independence. $T_3=(f-\bar f)\,\mathbb E_{\mathcal D}[\bar f-\hat f]=0$ by the definition of $\bar f$, since $f-\bar f$ is not random.

**Question 15 (exit test 2: PAC).** Derive the realizable sample-complexity bound for finite $\mathcal H$ and explain each symbol. Compute $m$ for conjunctions over $n=8$ Boolean variables with $\epsilon=0.05$, $\delta=0.01$. What changes in the agnostic case, and why?

> [!CHECKPOINT]
> **Answer 15.** A fixed $h$ with true error above $\epsilon$ survives one random example with probability below $1-\epsilon$, and $m$ independent ones with probability below $(1-\epsilon)^m\le e^{-\epsilon m}$. The union bound over at most $\lvert\mathcal H\rvert$ bad hypotheses gives $P(\text{failure})\le\lvert\mathcal H\rvert e^{-\epsilon m}$. Requiring this to be $\le\delta$ gives $m\ge\frac1\epsilon(\ln\lvert\mathcal H\rvert+\ln\frac1\delta)$. Accuracy costs $1/\epsilon$; confidence costs only $\ln\frac1\delta$; the richness of the language costs $\ln\lvert\mathcal H\rvert$.
>
> Here $m\ge20(8\ln3+\ln100)=20(8.789+4.605)=267.9$, so 268. In the agnostic case no hypothesis need be consistent, so a bad one is not *eliminated* by a single error. We must *estimate* error rates instead, and Hoeffding's $e^{-2m\epsilon^2}$ replaces $e^{-\epsilon m}$, so $\frac1\epsilon$ becomes $\frac1{2\epsilon^2}$.

**Question 16 (VC dimension).** Prove that axis-parallel rectangles in the plane (positive inside) have VC dimension 4.

> [!CHECKPOINT]
> **Answer 16.** *At least 4:* take $(0,1),(0,-1),(1,0),(-1,0)$. For any subset, its bounding box contains none of the other points, because each point is the *only* one that is extreme in its own direction. (The empty subset uses an empty rectangle placed elsewhere.) So all 16 labellings are possible. *At most 4:* given five points, choose one that is leftmost, one rightmost, one topmost and one bottommost (at most four points). Label these $+$ and a remaining one $-$. Any rectangle containing the chosen points contains their bounding box, hence the remaining point. This labelling is impossible.

**Question 17 (evaluation).** Classifier A makes 24 errors on 200 test examples; classifier B makes 20 on another independent 200. (a) Give a 95% interval for A's error. (b) Is B better? (c) Roughly how large must each test set be for a difference of 0.02 to reach $z=1.96$? (d) How would you design the comparison better?

> [!CHECKPOINT]
> **Answer 17.** (a) $0.12\pm1.96\sqrt{0.12\cdot0.88/200}=0.12\pm0.045$, i.e. $(0.075,0.165)$. (b) $\hat d=0.02$ and $\sigma_{\hat d}=\sqrt{0.000528+0.00045}=0.0313$, so $z=0.64$: no evidence of a difference. This does not show that they are equal. (c) $n\ge\frac{1.96^2(0.1056+0.09)}{0.02^2}\approx1879$ each, and even then the power is only about 50%. (d) Test both on the *same* examples, and analyse only the cases on which they disagree (a paired test), which removes the shared difficulty of the examples.

**Question 18 (judgement).** True or false? Correct the false statements.

- (a) "A 95% confidence interval contains the true value with probability 95%, given my data."
- (b) "The MLE is the best estimator."
- (c) "A model with one parameter cannot overfit."
- (d) "$p=0.03$ means there is a 3% chance that the null hypothesis is true."
- (e) "With enough data the prior does not matter."

> [!CHECKPOINT]
> **Answer 18.** (a) False. The *procedure* covers in 95% of repetitions; the statement given is that of a credible interval, which needs a prior. (b) False. It is asymptotically efficient in regular, well-specified models; at finite samples with $D\ge3$ James–Stein dominates it for Gaussian means. (c) False. $\mathbb I(\sin(ax)>0)$ has infinite VC dimension. (d) False. It is the probability of data at least this extreme *if* the null is true; the posterior probability of the null can easily be 30%. (e) True for *estimation* in regular, identifiable models with a fixed number of parameters and a prior positive near the truth. False for model comparison (Jeffreys–Lindley), for hierarchical models with few groups, and when the number of parameters grows with $N$.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q14 and Q15 perfect, at least 13 others solid | go to Part 2 |
| Q14 or Q15 shaky | rewrite both derivations from memory on three different days |
| Section B weak | redo P1.5 and P1.6 with pencil: every later Part uses them |
| Section C weak | redo the worked numbers of P1.7–P1.10 by hand |

---

## Where we go next

We began with ten noisy dots and the question of why the past should tell us anything about data we have never seen. We can now answer. *It tells us something exactly to the extent that we restrict what we are willing to believe, that the future is drawn from the same source as the past, and that we are honest about $\epsilon$ and $\delta$.*

**Part 2** takes the simplest restriction of all, "the output is a weighted sum of the inputs", and shows how far it can go. Least squares will turn out to be the Gaussian likelihood of P1.7. Ridge will be both the prior of P1.7 and the damped pseudoinverse of P1.5. Logistic regression will be the Bernoulli of P1.8 in its natural coordinates. BIC will be the Laplace approximation of P1.9. You have already met all the characters. Now the story begins.
