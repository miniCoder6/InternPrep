# Part 6 — Probabilistic Graphical Models & Exact/Approximate Inference

*Unified from Bishop (Ch. 8, 10, 11, 13), Murphy (Ch. 10, 17–24, 26), Goodfellow–Bengio–Courville (§3.14, Ch. 16, 17, §19.1, §19.4) and Mitchell (§6.11).*

---

## Before we begin

Ten yes/no questions about a patient have $2^{10}=1024$ possible answer sheets. Thirty questions have a billion. A probability table over a tiny black-and-white image of $32\times32$ pixels would need more entries than there are atoms in the universe, many times over. So nobody can *store* a joint distribution, let alone learn it or sum over it.

And yet you reason about hundreds of uncertain things every day. You manage because most things do not influence each other *directly*. The weather affects the traffic, the traffic affects your arrival, and once you know the traffic, the weather tells you nothing more about your arrival. This Part turns that remark into mathematics: a **graph** whose missing edges say what does not interact directly.

> [!INTUITION]
> Three questions, and the whole Part is their answers.
>
> 1. **Representation.** How do I write down a distribution over hundreds of variables? *As a product of small factors, read off a graph* (P6.1, P6.2, and learning it in P6.6, P6.11).
> 2. **Exact inference.** How do I compute with it? *Push sums inside products and pass messages* (P6.3), which on a chain becomes the forward–backward algorithm and the Kalman filter (P6.4, P6.5).
> 3. **Approximate inference.** What if the graph is too tangled? *Either optimize a simpler distribution towards the true one* (P6.7, P6.8), *or draw samples from the true one* (P6.9, P6.10).

**What I assume.** Part 1: entropy, KL divergence and mutual information (P1.4), Lagrange multipliers and functional derivatives (P1.6), Gaussian conditioning and linear-Gaussian systems (P1.7), conjugate priors and the exponential family (P1.8), the evidence (P1.9). Part 2: logistic regression (P2.6), the lasso (P2.11). Part 3: the hinge loss and the SVM (P3.4–P3.5). Part 5: the EM algorithm and Gaussian mixtures.

**What you should be able to do at the end** (the exit test from the syllabus):

1. Show that forward–backward *is* sum-product on a chain.
2. Explain why minimizing $\mathrm{KL}(q\,\Vert\,p)$ with a factorized $q$ tends to underestimate variance.

| Module | Question it answers |
|---|---|
| **P6.1** Directed models | Which facts become irrelevant once I know which others? |
| **P6.2** Undirected models | What if influence has no direction? |
| **P6.3** Exact inference | How do I sum over $2^{100}$ states in a millisecond, and when can I not? |
| **P6.4** Markov and hidden Markov models | What was the hidden cause of this sequence? |
| **P6.5** Linear dynamical systems | Where is the aeroplane, given noisy radar? |
| **P6.6** Learning undirected and structured models | How do I train a model whose normalizer I cannot compute? |
| **P6.7** Variational inference | Can I turn integration into optimization? |
| **P6.8** Message passing with loops, and MAP relaxations | What if I pass messages although I am not allowed to? |
| **P6.9** Monte Carlo and particle filters | Can I replace an integral by a crowd of guesses? |
| **P6.10** Markov chain Monte Carlo | Can I sample from a density that I cannot normalize? |
| **P6.11** Structure learning and causality | Where does the graph come from, and when does an arrow mean "causes"? |

This is the heaviest Part of the guide. Take it in two passes: P6.1–P6.6 first, then P6.7–P6.11.

### Notation, and a phrasebook for this Part

| Concept | This guide | Bishop | Murphy | Goodfellow | Mitchell |
|---|---|---|---|---|---|
| parents of node $i$ | $\mathrm{pa}_i$ | $\mathrm{pa}_k$ | $\mathrm{pa}(t)$ | $Pa_{\mathcal G}(x_i)$ | $Parents(Y_i)$ |
| independence | $A\perp B\mid C$ | $A\perp\!\!\!\perp B\mid C$ | $A\perp B\mid C$ | $A\perp B\mid C$ | in words |
| clique factor | $\psi_C(\mathbf x_C)$ | $\psi_C$ | $\psi_c$ | $\phi(\mathcal C)$ | — |
| partition function | $Z$ | $Z$ | $Z(\boldsymbol\theta)$ | $Z$, with $\tilde p$ | — |
| hidden state at time $t$ | $\mathbf z_t$ | $\mathbf z_n$ | $z_t$ | $\mathbf h$ | — |
| observation at time $t$ | $\mathbf x_t$ | $\mathbf x_n$ | $\mathbf x_t$; $\mathbf y_t$ in Ch. 18 | $\mathbf v$ | — |
| transition matrix | $A_{jk}=p(z_t=k\mid z_{t-1}=j)$ | $A_{jk}$ | $A(i,j)$, $\Psi$ | — | — |
| variational distribution | $q$ | $q$ | $q$ | $q$ | — |
| lower bound on $\ln p(\mathbf x)$ | $\mathcal L(q)$, the ELBO | $\mathcal L(q)$ | $L(q)=-J(q)$ | $\mathcal L(\mathbf v,\boldsymbol\theta,q)$ | — |

> [!PITFALL]
> **Two overloaded letters.** In P6.4, $\alpha$ and $\beta$ are the forward and backward messages. In Bishop, $\alpha(\mathbf z_n)$ is a *joint* probability $p(\mathbf x_{1:n},\mathbf z_n)$ and $\hat\alpha$ is the normalized one; in Murphy, $\alpha_t$ is already the normalized *filtered* distribution $p(z_t\mid\mathbf x_{1:t})$. Check which one a formula uses before you copy it.

---

## P6.1 — Directed Graphical Models (Bayesian Networks)

### Step 1 — Intuition

Goodfellow and colleagues tell the story of a relay race. Alice runs first, Bob second, Carol third. Is Carol's finishing time related to Alice's? Certainly: if Alice is slow, everybody is late. But suppose I tell you when Bob handed over the baton. Now Alice's time is worthless for predicting Carol's. Alice matters to Carol *only through Bob*.

So we need two small tables (Alice's effect on Bob, and Bob's effect on Carol) and not one enormous table over all three. If times are cut into 100 bins, the full table has $100^3-1=999{,}999$ free numbers. The relay structure needs $99+100\cdot99+100\cdot99=19{,}899$, fifty times fewer. The saving came from one missing arrow.

### Step 2 — Visual mental model

Draw a node for every variable and an arrow for every *direct* influence. The first picture is the relay race; the second is a car's fuel gauge, which will be our laboratory.

```
   RELAY RACE                         FUEL SYSTEM (Bishop)

   Alice ──▶ Bob ──▶ Carol            Battery       Fuel tank
                                            \        /
   p(a) p(b|a) p(c|b)                        ▼      ▼
                                            Gauge reading
                                        p(B) p(F) p(G|B,F)
```

Think of information as water in pipes. Observing a variable turns a valve. The surprise of this module is that observation *closes* the valve at some nodes and *opens* it at others.

![d-Separation Rules: Chain, Fork, and Collider Triples](figures/fig15_d_separation_triples.png)

*Chain and fork: the path is open until you observe the middle. Collider: the path is shut until you observe the middle, or anything below it.*

### Step 3 — Full development

#### Factorization

The product rule holds for any distribution and any ordering of the variables:

$$
p(x_1,\dots,x_D)=\prod_{i=1}^{D}p(x_i\mid x_1,\dots,x_{i-1})
$$

Nothing has been assumed, and nothing gained. Now let a **directed acyclic graph** (DAG) name for each node a small set of **parents** $\mathrm{pa}_i$ among its predecessors, and assume that given the parents the other predecessors are irrelevant:

$$
\boxed{\;p(\mathbf x)=\prod_{i=1}^{D}p(x_i\mid\mathrm{pa}_i)\;}
$$

This is a **Bayesian network**. Two checks. (i) It is normalized automatically: sum over the last node in the order; it appears in only one factor, which sums to 1; repeat. (ii) Acyclicity is essential, because otherwise no "last node" exists.

> [!TEACHER NOTE]
> Murphy warns that there is nothing particularly *Bayesian* about a Bayesian network, and nothing necessarily *causal* about its arrows. $X\to Y$ and $X\leftarrow Y$ describe exactly the same set of distributions. The arrow says "I chose to write this factor as $p(y\mid x)$". When an arrow may be read as "causes" is the subject of P6.11.

**Counting parameters.** With $K$ states per node and at most $m$ parents, the tables need $O(DK^{m+1})$ numbers instead of $K^D-1$. A chain of $D$ nodes needs $(K-1)+(D-1)K(K-1)$; if all steps share one table, $K^2-1$, whatever the length.

**When a node has many parents**, even one table is too large: $M$ binary parents give $2^M$ rows. Two standard cures:

- *Logistic*: $p(y=1\mid\mathbf x)=\sigma(w_0+\mathbf w^\top\mathbf x)$, with $M+1$ parameters. A network made of these is a *sigmoid belief net*.
- *Noisy-OR*: each active cause $s$ tries to switch the effect on, and fails independently with probability $\theta_s$. The effect stays off only if every active cause fails, and so does an always-active "leak" that stands for all other causes: $p(y=0\mid\mathbf x)=\theta_0\prod_s\theta_s^{x_s}$. The QMR network for medical diagnosis (diseases above, symptoms below) uses this.

**Continuous nodes.** Let every node be Gaussian around a linear function of its parents, $x_i=b_i+\sum_{j\in\mathrm{pa}_i}w_{ij}x_j+\sqrt{v_i}\,\varepsilon_i$. Stacking gives $(\mathbf I-\mathbf W)\mathbf x=\mathbf b+\mathbf V^{1/2}\boldsymbol\varepsilon$ with $\mathbf W$ strictly lower triangular, so the joint is Gaussian with

$$
\boldsymbol\Sigma=(\mathbf I-\mathbf W)^{-1}\mathbf V(\mathbf I-\mathbf W)^{-\top},\qquad
\boldsymbol\Sigma^{-1}=(\mathbf I-\mathbf W)^\top\mathbf V^{-1}(\mathbf I-\mathbf W)
$$

A directed Gaussian model *is* a triangular factorization of the precision matrix, and missing arrows are zeros in the triangle. Factor analysis, probabilistic PCA (Part 5) and the Kalman filter (P6.5) are special cases.

**Sampling is free.** Visit the nodes in topological order and draw each from $p(x_i\mid\mathrm{pa}_i)$. This is **ancestral sampling**. It produces perfect samples of the joint, but only of the *joint*: if a leaf has been observed, the arrows run against you, and we need inference.

#### Plates: drawing a loop

A Bayesian model of $N$ data points has $N$ identical nodes. We draw one and put a box, a **plate**, around it with the count in the corner.

```
   the long way                     with a plate

        θ                               θ
     ╱  │  ╲                            │
   x₁  x₂ … x_N                    ┌────▼────┐
                                   │   x_n   │      p(θ) ∏ₙ p(xₙ|θ)
                                   └──────N──┘
```

Shaded nodes are observed; small solid dots are fixed parameters. Plates can be nested (topics inside documents inside a corpus) and can cross (users and films).

#### Conditional independence: three triples

We write $A\perp B\mid C$ when $p(a,b\mid c)=p(a\mid c)\,p(b\mid c)$ for *every* value $c$ with positive probability. Every question about a graph reduces to three pictures of three nodes.

**1. Chain (head-to-tail)** $A\to C\to B$, joint $p(a)p(c\mid a)p(b\mid c)$. Unobserved $C$: $\sum_cp(c\mid a)p(b\mid c)=p(b\mid a)$, which depends on $a$, so $A\not\perp B$. Observed $C$:

$$
p(a,b\mid c)=\frac{p(a)\,p(c\mid a)\,p(b\mid c)}{p(c)}=p(a\mid c)\,p(b\mid c)\quad\Rightarrow\quad A\perp B\mid C
$$

**2. Fork (tail-to-tail)** $A\leftarrow C\to B$, joint $p(c)p(a\mid c)p(b\mid c)$. A common cause makes its effects dependent. Divide by $p(c)$, and they become independent: $A\perp B\mid C$. This is naive Bayes.

**3. Collider (head-to-head)** $A\to C\leftarrow B$, joint $p(a)p(b)p(c\mid a,b)$. Unobserved $C$: sum it out, and $p(a,b)=p(a)p(b)$, *independent*. Observed $C$:

$$
p(a,b\mid c)=\frac{p(a)\,p(b)\,p(c\mid a,b)}{p(c)}
$$

which does not split. Two independent causes become dependent when their common effect is seen. This is **explaining away** (also *Berkson's paradox*).

> [!MATH]
> **Explaining away, with numbers (Bishop's fuel gauge).** The battery is charged with probability $0.9$ and the tank full with probability $0.9$, independently. The gauge says "full" with probability $0.8$ if both are fine, $0.2$ if exactly one is, $0.1$ if neither is.
>
> The gauge says *empty*. First, $p(G=0)=0.81(0.2)+0.09(0.8)+0.09(0.8)+0.01(0.9)=0.315$. Then
>
> $$p(F=0\mid G=0)=\frac{0.09(0.8)+0.01(0.9)}{0.315}=\frac{0.081}{0.315}=0.257$$
>
> The suspicion of an empty tank rose from $0.1$ to $0.257$. Now you find the battery is flat:
>
> $$p(F=0\mid G=0,B=0)=\frac{0.1(0.9)}{0.1(0.9)+0.9(0.8)}=\frac{0.09}{0.81}=0.111$$
>
> The dead battery *explains* the reading, and the tank is nearly acquitted. Had the battery been fine, the suspicion would have grown instead: $p(F=0\mid G=0,B=1)=0.308$.

The rule includes the descendants of the collider. Suppose you do not see the gauge, but a passenger reads it to you and is right 90% of the time. If the passenger says "empty", $p(F=0)$ becomes $0.213$; learning in addition that the battery is flat lowers it to $0.110$. A weak whisper about the common effect is enough to couple the causes.

#### d-separation

Now take any DAG and three disjoint sets $A,B,C$. A path from $A$ to $B$ (ignoring the direction of arrows) is **blocked** by $C$ if it contains a node $m$ such that

- $m$ is a chain or fork node on this path, and $m\in C$; or
- $m$ is a collider on this path, and neither $m$ *nor any descendant of $m$* is in $C$.

If every path is blocked, $A$ and $B$ are **d-separated** by $C$, and then $A\perp B\mid C$ in *every* distribution that factorizes over the graph.

> [!MATH]
> **Why it is true.** Here is a short proof through undirected graphs. (1) Let $U$ be $A\cup B\cup C$ together with all ancestors. Nodes outside $U$ can be summed out from the bottom up, and each sum gives 1. So $p(\mathbf x_U)=\prod_{i\in U}p(x_i\mid\mathrm{pa}_i)$. (2) Each factor involves a node and its parents. Connect the parents of every common child with each other and drop the arrows: the **moral graph** of $U$. Every factor now lives inside a clique. (3) If $C$ separates $A$ from $B$ in this undirected graph, no factor contains variables from both sides, so the product splits as $g(\mathbf x_{\text{left}},\mathbf x_C)\,h(\mathbf x_{\text{right}},\mathbf x_C)$, which is conditional independence. (4) Finally, separation in the moral ancestral graph is the same condition as d-separation: a moral edge exists exactly where a collider has itself or a descendant in $A\cup B\cup C$, which is the clause about descendants.

The proof is also an algorithm, and it is the one I recommend: **keep the ancestors, marry the parents, drop the arrows, delete $C$, and look for a path.** The popular alternative is the **Bayes ball**: throw a ball from $A$ and let it travel in either direction. It passes through unobserved chains and forks, is stopped by observed ones, bounces off an unobserved collider, and passes through an observed one. If it never reaches $B$, the sets are d-separated. Same answers, different choreography.

> [!CHECKPOINT]
> In the graph $a\to e\leftarrow f\to b$ with an extra arrow $e\to c$: is $a\perp b\mid c$? Is $a\perp b\mid f$? *(No: $e$ is a collider whose descendant $c$ is observed, so it is open, and $f$ is an unobserved fork, also open. Yes: the fork $f$ is observed, and moreover $e$ is an unobserved collider without observed descendants. Either would suffice.)*

#### What the graph promises, and what it does not

Let $I(\mathcal G)$ be the set of independences read from the graph and $I(p)$ those that hold in the distribution. $\mathcal G$ is an **I-map** of $p$ if $I(\mathcal G)\subseteq I(p)$: *the graph never lies, but it may keep silent*. The complete graph claims nothing, so it is an I-map of everything, and useless. A *minimal* I-map loses this property if any edge is removed. A **perfect map** has $I(\mathcal G)=I(p)$, and some distributions have none.

The two readings of a DAG are equivalent: $p$ factorizes over $\mathcal G$ **if and only if** it satisfies all the independences given by d-separation. Bishop pictures the graph as a *filter* that lets through exactly these distributions.

**Markov equivalence.** Different DAGs can make identical promises. $X\to Y\to Z$, $X\leftarrow Y\leftarrow Z$ and $X\leftarrow Y\to Z$ all say only $X\perp Z\mid Y$. The collider $X\to Y\leftarrow Z$ says something else. In general (Verma and Pearl), *two DAGs are Markov equivalent if and only if they have the same skeleton and the same v-structures* (**v-structures** are colliders whose parents are not adjacent). Consequence: observational data alone can never tell the first three apart. Remember this for P6.11.

> [!PITFALL]
> **Some independences do not fit into any graph.** If $b=c$ whenever $a=1$, but $b\perp c$ whenever $a=0$, you must draw the edge $b$–$c$, and the graph then conceals the independence at $a=0$. This is *context-specific* independence. The numbers in the tables know more than the picture.

#### The Markov blanket

What must I observe to make $x_i$ independent of *everything else*? Write $p(x_i\mid\mathbf x_{-i})=p(\mathbf x)/\sum_{x_i}p(\mathbf x)$. Every factor that does not mention $x_i$ cancels. The survivors are

$$
p(x_i\mid\mathbf x_{-i})\;\propto\;p(x_i\mid\mathrm{pa}_i)\prod_{k\in\mathrm{ch}(i)}p(x_k\mid\mathrm{pa}_k)
$$

So the **Markov blanket** consists of the *parents*, the *children*, and the *co-parents* (the other parents of the children). Why the co-parents? Because of explaining away: the children are observed colliders, and through them the co-parents have something to say. This expression is called the **full conditional**, and Gibbs sampling (P6.10) is nothing but the repeated use of it.

#### Learning the tables

If the graph is known and all variables are observed, the log-likelihood falls apart into one term per node, $\ln p(\mathcal D\mid\boldsymbol\theta)=\sum_i\sum_n\ln p(x_{ni}\mid\mathrm{pa}_{ni},\boldsymbol\theta_i)$. Each table is estimated alone. With a Dirichlet prior on each row, the posterior mean is "counts plus pseudo-counts":

$$
\bar\theta_{ick}=\frac{N_{ick}+\alpha_{ick}}{\sum_{k'}(N_{ick'}+\alpha_{ick'})}
$$

where $N_{ick}$ counts how often node $i$ is in state $k$ while its parents are in configuration $c$. This is naive Bayes generalized.

With **hidden** variables the terms no longer separate. Mitchell presents the gradient method of Russell and colleagues. For one table entry $w_{ijk}=p(Y_i=y_{ij}\mid U_i=u_{ik})$,

$$
\frac{\partial\ln P(\mathcal D\mid h)}{\partial w_{ijk}}=\sum_{d\in\mathcal D}\frac{P(Y_i=y_{ij},U_i=u_{ik}\mid d)}{w_{ijk}}
$$

followed by renormalization of each row. The numerator is an inference problem, and it is exactly the expected count that EM uses (Part 5). *Learning with hidden variables contains inference as a subroutine.* That is why the next modules are about inference.

#### Decisions: influence diagrams

Add **decision nodes** (rectangles) and **utility nodes** (diamonds) to a Bayesian network, and it can plan. Murphy's oil example: a well is dry, wet or soaking with probabilities $(0.5,0.3,0.2)$, and drilling pays $(-70,50,200)$. Without more information, $\mathbb E[U]=-35+15+40=20$, so drill.

Now a seismic test reports $s\in\{0,1,2\}$ with rows $p(s\mid o)$ equal to $(0.6,0.3,0.1)$, $(0.3,0.4,0.3)$, $(0.1,0.4,0.5)$. Then $p(s)=(0.41,0.35,0.24)$ and the expected gains from drilling are $-30.5$, $32.9$ and $87.5$. We drill unless $s=0$, for a value of $0.35(32.86)+0.24(87.5)=32.5$. So the test is worth up to $32.5-20=12.5$. This is the *value of information*, and it is never negative: you may always ignore what you learn. (Murphy calls it the value of *perfect* information. That would be the value of learning $o$ itself: $0.3(50)+0.2(200)-20=35$.) Unrolled over time, such diagrams become the decision processes of Part 12.

### Step 4 — Algorithmic recipe

**Test $A\perp B\mid C$ in a DAG.**

1. Keep only $A\cup B\cup C$ and their ancestors.
2. Connect all pairs of parents that share a child; drop the arrows.
3. Delete the nodes of $C$.
4. $A$ and $B$ are d-separated exactly when no path remains. Cost: linear in the graph after step 2.

```python
import itertools

def d_separated(parents, A, B, C):
    """parents: dict node -> list of parents. A, B, C: sets of nodes."""
    keep, stack = set(), list(A | B | C)
    while stack:                                   # 1. ancestral set
        v = stack.pop()
        if v not in keep:
            keep.add(v); stack += parents[v]
    nbr = {v: set() for v in keep}
    for v in keep:                                 # 2. moralize
        family = [v] + parents[v]
        for a, b in itertools.combinations(family, 2):
            nbr[a].add(b); nbr[b].add(a)
    seen, stack = set(), list(A)                   # 3-4. search avoiding C
    while stack:
        v = stack.pop()
        if v in seen or v in C: continue
        seen.add(v); stack += nbr[v]
    return not (seen & B)

G = {"a": [], "f": [], "e": ["a", "f"], "b": ["f"], "c": ["e"]}
print(d_separated(G, {"a"}, {"b"}, {"c"}))         # False: descendant opens the collider
print(d_separated(G, {"a"}, {"b"}, {"f"}))         # True
print(d_separated(G, {"a"}, {"b"}, set()))         # True

# Explaining away on the fuel gauge
pB, pF = {0: .1, 1: .9}, {0: .1, 1: .9}
pG0 = {(1, 1): .2, (1, 0): .8, (0, 1): .8, (0, 0): .9}          # p(G=0 | B, F)
joint = {(b, f): pB[b]*pF[f]*pG0[b, f] for b in (0, 1) for f in (0, 1)}
Z = sum(joint.values())
print(round((joint[0, 0] + joint[1, 0])/Z, 3))                  # 0.257
print(round(joint[0, 0]/(joint[0, 0] + joint[0, 1]), 3))        # 0.111
```

### Step 5 — Cross-book synthesis

| Topic | Bishop §8.1–8.2 | Murphy Ch. 10 | Goodfellow §3.14, §16.2 | Mitchell §6.11 |
|---|---|---|---|---|
| Motivation | graphs as pictures of algebra | expert systems, genetics | memory, statistics, run time | relaxing naive Bayes |
| d-separation | three triples; graph as a filter | Bayes ball; Markov properties; ancestral moral graph | "active paths" | nondescendants given parents |
| Many parents | logistic | noisy-OR | "the graph limits arguments, not forms" | full tables |
| Learning with hidden nodes | EM (Ch. 9) | EM (Ch. 11) | approximate inference (Ch. 19) | gradient ascent on the tables |
| Unique contribution | linear-Gaussian networks in detail | plates, influence diagrams | how deep models differ: many hidden units, dense layers, no fixed meaning | K2 rebuilt a 37-node hospital network almost perfectly from 3,000 cases |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Forgetting the descendants** of a collider. This is the most frequent error in d-separation exercises.
> 2. **"Controlling for everything is safest."** Conditioning on a collider *creates* dependence. Among film stars, looks and talent may be negatively correlated merely because one of them suffices to become a star.
> 3. **Reading dependence from an open path.** Not d-separated means *possibly* dependent. Special numbers can cancel.
> 4. **Leaving out the co-parents** from the Markov blanket.
> 5. **Reading arrows as causes** without an argument.

Now test yourself.

> [!CHECKPOINT]
>
> 1. In naive Bayes with class $y$ and features $x_1,x_2$, are the features independent? *(Only given $y$. Marginally the fork is open.)*
> 2. Why are i.i.d. data points *dependent* in a Bayesian model? *(They are independent given $\boldsymbol\theta$; with $\boldsymbol\theta$ unobserved, the fork is open, and that is precisely why past data predict future data.)*
> 3. How many Markov equivalence classes are there for three nodes on a line $X-Y-Z$? *(Two: the collider alone, and the other three orientations together.)*
> 4. A hidden leaf has no observed descendants. May I delete it before inference? *(Yes. It sums to 1. This is called removing barren nodes.)*

---

## P6.2 — Undirected Graphical Models (Markov Random Fields)

### Step 1 — Intuition

Two neighbouring pixels in a photograph usually have similar colours. Which one causes the other? The question is silly. If you force arrows onto a grid, strange things follow: the Markov blanket of a pixel becomes lopsided, containing some diagonal neighbours and not others.

Undirected models drop the arrows. Instead of asking "what is the probability of the child given the parents?", each edge or small group of variables gives a **score of compatibility**: high if the variables suit each other, low if they do not. Multiply all scores. The result is not yet a probability, since nobody promised that it sums to 1. So divide by the total. That total, called $Z$, is where all the trouble lives.

### Step 2 — Visual mental model

Imagine guests at a round table who quarrel or agree with their neighbours. A seating's "energy" is the sum of the quarrels. Nature prefers low energy, but not absolutely: seatings with a little more energy occur a little less often.

```
   y₁   y₂   y₃          noisy pixels (observed)
   │    │    │
   x₁ ─ x₂ ─ x₃           true pixels: each edge says "please agree",
   │    │    │            each vertical link says "please resemble your
   x₄ ─ x₅ ─ x₆           observation"
```

### Step 3 — Full development

#### Independence is separation

In an undirected graph, $A\perp B\mid C$ holds if every path from $A$ to $B$ passes through $C$. No colliders, no descendants, no exceptions. Three versions of the statement:

- **Global**: separation implies independence.
- **Local**: a node is independent of the rest given its *neighbours*; so the Markov blanket is just the set of neighbours.
- **Pairwise**: two non-adjacent nodes are independent given all others.

Global implies local, which implies pairwise. If $p(\mathbf x)>0$ everywhere, pairwise implies global, and all three are the same.

#### Factorization

A **clique** is a set of nodes that are all connected to each other; it is **maximal** if no node can be added. Non-adjacent variables must never share a factor (otherwise they could interact directly), so factors must live on cliques:

$$
\boxed{\;p(\mathbf x)=\frac1Z\prod_{C}\psi_C(\mathbf x_C),\qquad Z=\sum_{\mathbf x}\prod_C\psi_C(\mathbf x_C),\qquad\psi_C\ge0\;}
$$

The $\psi_C$ are **potential functions**. They are *not* probabilities, not even locally. $Z$ is the **partition function** (German *Zustandssumme*, sum over states).

Two warnings from Goodfellow. $Z$ may fail to exist: with $\psi(x)=x^2$ on the real line, nothing can be normalized. And the *domain* matters as much as the potentials: $\psi_i(x_i)=e^{b_ix_i}$ gives independent sigmoids if $\mathbf x\in\{0,1\}^n$, a softmax if $\mathbf x$ is one-hot, and nothing at all if $\mathbf x\in\mathbb R^n$.

#### The Hammersley–Clifford theorem

The two readings of an undirected graph, by separation and by factorization, agree.

> [!KEY]
> **Theorem (Hammersley–Clifford).** Let $p(\mathbf x)>0$ for all $\mathbf x$. Then $p$ satisfies the Markov properties of $\mathcal G$ **if and only if** $p$ is a product of positive factors over the cliques of $\mathcal G$.

Here is the full proof.

> [!MATH]
> **Factorization ⇒ Markov.** Let $C$ separate $A$ from $B$. Delete $C$; let $L$ be everything still connected to $A$, and $R$ the rest. No clique meets both $L$ and $R$. So $p(\mathbf x)=g(\mathbf x_L,\mathbf x_C)\,h(\mathbf x_R,\mathbf x_C)$, hence $L\perp R\mid C$.
>
> **Markov ⇒ factorization.** Pick a reference state and call it $0$ for every variable. For a set $S$ of nodes let $h(S)=\ln p(\mathbf x_S,\mathbf 0_{\text{rest}})$, which is finite because $p>0$. Define
>
> $$\phi_S(\mathbf x_S)=\sum_{W\subseteq S}(-1)^{\lvert S\rvert-\lvert W\rvert}h(W)$$
>
> *Step 1: these add up to $\ln p$.* In $\sum_S\phi_S$ the coefficient of $h(W)$ is $\sum_{S\supseteq W}(-1)^{\lvert S\rvert-\lvert W\rvert}=(1-1)^{D-\lvert W\rvert}$, which is $0$ unless $W$ is the full set. So $\sum_S\phi_S(\mathbf x_S)=\ln p(\mathbf x)$.
>
> *Step 2: $\phi_S=0$ if $S$ is not a clique.* Then $S$ contains two non-adjacent nodes $s,t$. Group the subsets by $W\subseteq S\setminus\{s,t\}$. Up to a sign, each group is
>
> $$h(W\cup\{s,t\})-h(W\cup\{t\})-h(W\cup\{s\})+h(W)=\ln\frac{p(x_s\mid x_t,\cdot)}{p(0_s\mid x_t,\cdot)}-\ln\frac{p(x_s\mid0_t,\cdot)}{p(0_s\mid0_t,\cdot)}$$
>
> where the dot stands for the same setting of all other nodes. By the pairwise Markov property $x_s$ ignores $x_t$, so the two logarithms are equal and the group vanishes. Only cliques survive, and $\psi_S=e^{\phi_S}>0$. ∎

Positivity is needed. With hard constraints (some states impossible) there are distributions that satisfy the Markov properties and do not factorize.

#### Energies

Since the potentials are positive we may write $\psi_C=e^{-E_C}$, and multiplication becomes addition:

$$
p(\mathbf x)=\frac1Ze^{-E(\mathbf x)},\qquad E(\mathbf x)=\sum_CE_C(\mathbf x_C)
$$

This is the **Boltzmann** (or Gibbs) distribution. Energies may be any real numbers, so learning them needs no constraints. If each energy is linear in parameters, $-E_C=\boldsymbol\theta_C^\top\boldsymbol\phi_C(\mathbf x_C)$, we have a **log-linear** or maximum-entropy model: an exponential family (P1.8) whose log-partition function is $\ln Z(\boldsymbol\theta)$. Goodfellow's image: each term is an *expert* with a veto; the product of experts allows only what no expert strongly forbids. Energy-based models return in Part 11.

#### Directed or undirected?

**From directed to undirected: moralize.** Each factor $p(x_i\mid\mathrm{pa}_i)$ needs a clique that contains the node and all its parents. So marry the parents, drop the arrows, and set each potential to the product of the conditionals assigned to it. $Z=1$ for free. The price: marrying $A$ and $B$ in $A\to C\leftarrow B$ destroys the statement $A\perp B$.

**From undirected to directed: triangulate.** Take the 4-cycle $A-B-C-D-A$. It says $A\perp C\mid\{B,D\}$ and $B\perp D\mid\{A,C\}$. No DAG on these four nodes says exactly this: an acyclic orientation of a chordless cycle always has a node with two unmarried parents, a v-structure. To convert we must add a chord, and lose a statement.

| | V-structure $A\to C\leftarrow B$ | Chordless 4-cycle | Chain, tree, chordal graph |
|---|---|---|---|
| directed model | perfect | impossible | perfect (no v-structures) |
| undirected model | impossible | perfect | perfect |

Neither language is stronger. They agree exactly on **chordal** (decomposable) graphs, in which every cycle longer than three has a chord.

There is a deeper difference. In undirected graphs, independence is *monotone*: observing more never destroys an independence that separation has granted. In directed graphs it can, through explaining away.

| | Directed | Undirected |
|---|---|---|
| factors | conditional probabilities | arbitrary non-negative scores |
| normalization | automatic | global, usually intractable |
| natural for | causal, sequential, generative stories | mutual influence: images, networks, physics |
| exact sampling | easy (ancestral) | hard (needs MCMC) |
| fitting with complete data | one table at a time | all parameters coupled through $Z$ |

#### Canonical examples

**Ising model.** Spins $x_s\in\{-1,+1\}$ on a grid, with

$$
p(\mathbf x)=\frac1Z\exp\Big(\sum_{s\sim t}w_{st}x_sx_t+\sum_sb_sx_s\Big)
$$

Positive coupling $w_{st}=J>0$ rewards agreement (a ferromagnet). Negative coupling rewards disagreement. If the graph has odd cycles, not everybody can disagree with everybody: the system is *frustrated*. (On a square grid it is not: colour the grid like a chessboard, flip all black spins, and $J$ becomes $-J$.)

> [!MATH]
> **Compute one $Z$ by hand.** Four spins in a ring, no field. Each edge factor is $e^{Jx_sx_t}=\cosh J+x_sx_t\sinh J$. Multiply the four factors and sum over all states: every term with an unpaired spin sums to zero, and only "no edge" and "all four edges" survive:
>
> $$Z=2^4(\cosh^4J+\sinh^4J)$$
>
> For $J=0.5$: $Z=27.05$. The two aligned states together have probability $2e^{4J}/Z=0.546$, although they are 2 of 16. With $t=\tanh J=0.462$, neighbours have correlation $\frac{t+t^3}{1+t^4}=0.536$ and opposite corners $\frac{2t^2}{1+t^4}=0.408$. Influence travels both ways round the ring and fades with distance.

On an infinite two-dimensional grid something dramatic happens: at $J_c=\tfrac12\ln(1+\sqrt2)=0.441$ the fading stops, and the whole plane agrees. This is a **phase transition**. Near it, sampling becomes extremely slow (P6.10).

**Potts model.** $K$ labels, with $\psi_{st}=e^{J}$ if $x_s=x_t$ and $1$ otherwise. It is a prior for image segmentation. On the square grid the transition lies at $J_c=\ln(1+\sqrt K)$, which is $1.426$ for $K=10$.

**Hopfield networks and Boltzmann machines.** A fully connected Ising model with learned weights can store patterns as low-energy valleys; start from half a pattern, roll downhill, and it completes the rest. With hidden units and random updates it becomes a Boltzmann machine (Part 11).

**Image denoising.** Let $y_i$ be the observed noisy pixel and $x_i$ the true one, all in $\{-1,+1\}$:

$$
E(\mathbf x,\mathbf y)=h\sum_ix_i-\beta\sum_{i\sim j}x_ix_j-\eta\sum_ix_iy_i
$$

**Iterated conditional modes** (ICM) visits one pixel at a time and sets it to the sign of $\beta\sum_{j\sim i}x_j+\eta y_i-h$. It is coordinate descent: quick, but it stops in a local minimum. In Bishop's figure, with $\beta=1$, $\eta=2.1$, $h=0$ and 10% flipped pixels, ICM restores 96% and an exact *graph cut* (P6.8) 99%.

**Gaussian MRFs.** Write a Gaussian in information form with precision $\boldsymbol\Lambda=\boldsymbol\Sigma^{-1}$ and $\boldsymbol\eta=\boldsymbol\Lambda\boldsymbol\mu$:

$$
p(\mathbf x)\propto\exp\Big(\boldsymbol\eta^\top\mathbf x-\tfrac12\sum_s\Lambda_{ss}x_s^2-\sum_{s<t}\Lambda_{st}x_sx_t\Big)
$$

This is a pairwise MRF with edge factors $e^{-\Lambda_{st}x_sx_t}$. If $\Lambda_{st}=0$ the factor disappears, and so does the edge:

$$
\boxed{\;\Lambda_{st}=0\iff x_s\perp x_t\mid\text{all others},\qquad\qquad\Sigma_{st}=0\iff x_s\perp x_t\;}
$$

> [!MATH]
> **Two matrices to remember.** *Chain* $x_1\to x_2\to x_3$ with unit weights and unit noise:
>
> $$\boldsymbol\Lambda=\begin{pmatrix}2&-1&0\\-1&2&-1\\0&-1&1\end{pmatrix},\qquad\boldsymbol\Sigma=\begin{pmatrix}1&1&1\\1&2&2\\1&2&3\end{pmatrix}$$
>
> The precision has a zero where the edge is missing. The covariance has none, since everything is correlated.
>
> *Collider* $x_3=x_1+x_2+\varepsilon$ with independent unit variables:
>
> $$\boldsymbol\Sigma=\begin{pmatrix}1&0&1\\0&1&1\\1&1&3\end{pmatrix},\qquad\boldsymbol\Lambda=\begin{pmatrix}2&1&-1\\1&2&-1\\-1&-1&1\end{pmatrix}$$
>
> Now the *covariance* has the zero and the precision is full. The partial correlation of $x_1$ and $x_2$ given $x_3$ is $-\Lambda_{12}/\sqrt{\Lambda_{11}\Lambda_{22}}=-\frac12$. That is explaining away, visible in a matrix.

**Markov logic networks** (Murphy §19.4.5). Take rules in logic, such as "smoking causes cancer" and "friends of smokers smoke", and give each a weight $w_c$. For every way of filling in the people's names, create a factor $e^{w_c\,\mathbb I(\text{clause true})}$. The rules become a *template* that unrolls into an MRF of any size. A violated rule makes a world less probable instead of impossible, which repairs the brittleness of the pure logic of Part 4.

### Step 4 — Algorithmic recipe

**To design an MRF.** (1) One node per variable. (2) One edge per *direct* interaction. (3) Energies on nodes, edges and perhaps larger cliques; low energy means "liked". (4) Before computing anything, ask how you will handle $Z$.

```python
import itertools, math
import numpy as np

# Partition function of the 4-ring by brute force and by formula
J, ring = 0.5, [(0, 1), (1, 2), (2, 3), (3, 0)]
states = list(itertools.product([-1, 1], repeat=4))
w = [math.exp(J*sum(s[a]*s[b] for a, b in ring)) for s in states]
Z = sum(w)
print(round(Z, 3), round(16*(math.cosh(J)**4 + math.sinh(J)**4), 3))     # 27.049 27.049
print(round(sum(wi*s[0]*s[1] for wi, s in zip(w, states))/Z, 3))         # 0.536 neighbours
print(round(sum(wi*s[0]*s[2] for wi, s in zip(w, states))/Z, 3))         # 0.408 corners

def icm(y, beta=1.0, eta=2.1, sweeps=10):
    """Iterated conditional modes for binary image denoising."""
    x = y.copy(); H, W = x.shape
    for _ in range(sweeps):
        old = x.copy()
        for i in range(H):
            for j in range(W):
                nb = sum(x[a, b] for a, b in ((i-1, j), (i+1, j), (i, j-1), (i, j+1))
                         if 0 <= a < H and 0 <= b < W)
                x[i, j] = 1 if beta*nb + eta*y[i, j] > 0 else -1
        if (x == old).all(): break
    return x

rng = np.random.default_rng(0)
truth = -np.ones((40, 40), int); truth[8:32, 8:18] = 1; truth[8:18, 8:32] = 1
noisy = np.where(rng.random(truth.shape) < 0.1, -truth, truth)
print((noisy == truth).mean().round(3), (icm(noisy) == truth).mean().round(3))   # 0.898 0.958
```

### Step 5 — Cross-book synthesis

| Topic | Bishop §8.3 | Murphy §19.1–19.4 | Goodfellow §16.2 |
|---|---|---|---|
| Hammersley–Clifford | stated, with the filter picture | stated; "the proof was never published" by its authors | assumed through energy functions |
| Favourite example | image denoising with ICM and graph cuts | the full zoo: Ising, Potts, Hopfield, Gaussian, logic | who infected whom with a cold |
| Conversions | moralization, perfect maps | ancestral moral graphs, chordal graphs | immoralities and chords, drawn step by step |
| Emphasis | algebra | breadth, physics | energies, experts, and domains |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Reading a potential as a marginal.** $\psi_{12}$ large at $(1,1)$ does not make $(1,1)$ probable. The other factors have a vote.
> 2. **Confusing the two matrices.** Zero *covariance* means marginal independence; zero *precision* means conditional independence. Inverting mixes them.
> 3. **Dropping arrows without marrying the parents.** You would claim $A\perp B\mid C$ for a collider, which is exactly false.
> 4. **Hiding the factorization.** A triangle may carry one factor of three variables, or three factors of two. The graph looks the same, the parameter counts do not. Factor graphs (next module) resolve this.

Now test yourself.

> [!CHECKPOINT]
>
> 1. Which statement about $A,B,C$ can a DAG express and an MRF cannot? *($A\perp B$ together with $A\not\perp B\mid C$.)*
> 2. Why does $Z$ cancel in $p(x_i\mid\mathbf x_{-i})$? *(It is a ratio of two sums over the same unnormalized product.)*
> 3. If you double all energies, what happens to the most probable state, and to the distribution? *(The mode stays, and the distribution becomes sharper. This is lowering the temperature; see annealing in P6.10.)*

---

## P6.3 — Exact Inference

### Step 1 — Intuition

You want $\sum_{a}\sum_bf(a)\,g(b)$ with a hundred values for each. The honest way needs 10,000 products. But the sum equals $\big(\sum_af(a)\big)\big(\sum_bg(b)\big)$: two hundred additions and one multiplication. That is all. **Exact inference is the distributive law, $ab+ac=a(b+c)$, applied with patience.**

The second idea is not to repeat work. If everybody in a village needs a total that includes everybody else, it is foolish for each person to walk from house to house. Pass notes to your neighbours, each note summarizing "everything on my side", and after two notes per street everybody knows everything.

### Step 2 — Visual mental model

```
 "everything on     "everything on              A message is a small table:
  the left"           the right"                one number for each state of the
      ──▶                ◀──                    variable it is about. It says what
 x₁ ─── x₂ ─── x₃ ─── x₄ ─── x₅                 a whole side of the graph believes.
               ▲
        belief = left × right
```

### Step 3 — Full development

#### The tasks

Split the variables into observed evidence $\mathbf x_E$, queries $\mathbf x_Q$ and nuisance variables $\mathbf x_N$. We want

- **marginals** $p(\mathbf x_Q\mid\mathbf x_E)\propto\sum_{\mathbf x_N}p(\mathbf x_Q,\mathbf x_N,\mathbf x_E)$,
- the **probability of the evidence** $p(\mathbf x_E)$, for comparing models,
- the **MAP state** $\arg\max_{\mathbf x}p(\mathbf x\mid\mathbf x_E)$.

Evidence is easy: clamp the observed variables to their values (multiply by an indicator), so that sums over them have only one term.

#### Inference on a chain

Let $p(\mathbf x)=\frac1Z\prod_{n=2}^N\psi_n(x_{n-1},x_n)$ with $K$ states each. For the marginal of $x_n$, sum out $x_1$ first: only $\psi_2$ contains it. Then $x_2$, and so on; similarly from the right end:

$$
p(x_n)=\frac1Z\,\mu_\alpha(x_n)\,\mu_\beta(x_n),\qquad
\begin{aligned}
\mu_\alpha(x_n)&=\sum_{x_{n-1}}\psi_n(x_{n-1},x_n)\,\mu_\alpha(x_{n-1})\\
\mu_\beta(x_n)&=\sum_{x_{n+1}}\psi_{n+1}(x_n,x_{n+1})\,\mu_\beta(x_{n+1})
\end{aligned}
$$

Each step costs $K^2$, so the total is $O(NK^2)$ and not $K^N$. Store all messages from one forward and one backward sweep, and *every* marginal is available at once, for twice the price of one. The pairs come free too: $p(x_{n-1},x_n)=\frac1Z\mu_\alpha(x_{n-1})\psi_n(x_{n-1},x_n)\mu_\beta(x_n)$.

#### Variable elimination on any graph

For a general graph do the same symbolically: choose an order, and for each variable multiply the factors that mention it, sum it out, and put the new factor back.

Take the "student" network (Koller and Friedman, used by Murphy): course **C**oherence, **D**ifficulty, **I**ntelligence, **G**rade, **S**AT score, **L**etter, **J**ob, **H**appiness, with joint $p(C)p(D\mid C)p(I)p(G\mid I,D)p(S\mid I)p(L\mid G)p(J\mid L,S)p(H\mid G,J)$. To get $p(J)$ in the order $C,D,I,H,G,S,L$:

| Eliminate | Multiply factors over | New factor | Largest table touched |
|---|---|---|---|
| $C$ | $C,D$ | $\tau_1(D)$ | $2^2$ |
| $D$ | $G,I,D$ | $\tau_2(G,I)$ | $2^3$ |
| $I$ | $G,I,S$ | $\tau_3(G,S)$ | $2^3$ |
| $H$ | $H,G,J$ | $\tau_4(G,J)$ | $2^3$ |
| $G$ | $G,L,J,S$ | $\tau_5(J,L,S)$ | $2^4$ |
| $S$ | $J,L,S$ | $\tau_6(J,L)$ | $2^3$ |
| $L$ | $J,L$ | $\tau_7(J)$ | $2^2$ |

If you start with $G$ instead, you must multiply everything that touches the grade: a table over $G,I,D,L,H,J$ with $2^6$ entries. *Same answer, different bill.* With variables of 50 states, the difference is $50^4$ against $50^6$, a factor of 2500.

**Graphically**, eliminating $x$ connects all its current neighbours to each other (*fill-in edges*), because they now share a factor. The cost is governed by the largest clique so created.

$$
\text{cost}=O(D\,K^{w+1}),\qquad w=\min_{\text{orders}}\;(\text{largest clique created})-1
$$

The number $w$ is the **treewidth**. Trees have $w=1$: eliminate leaves first, and no fill-in ever appears. An $m\times n$ grid has $w=\min(m,n)$, so exact inference in a $100\times100$ Ising model costs about $2^{100}$. Finding the best order is itself NP-hard, but greedy rules ("eliminate the node that adds the fewest edges") work well.

> [!KEY]
> Sums and products are not special. The derivation used only the distributive law, so any pair of operations that obeys it (a *commutative semiring*) works. $(+,\times)$ gives marginals. $(\max,\times)$ gives the most probable state, since $\max(ab,ac)=a\max(b,c)$ for $a\ge0$. $(\min,+)$ gives shortest paths. $(\vee,\wedge)$ gives satisfiability. One algorithm, many jobs.

#### Factor graphs

To state message passing once for all models we make the factors visible. A **factor graph** has round nodes for variables and square nodes for factors, with an edge whenever the variable is an argument: $p(\mathbf x)=\frac1Z\prod_sf_s(\mathbf x_s)$. It has two advantages. It distinguishes one factor over three variables from three pairwise factors. And a directed *polytree* (nodes with several parents, but no loops), which acquires loops when moralized, remains a tree as a factor graph.

#### Belief propagation: the sum-product algorithm

Let the factor graph be a tree. Hang it up at the variable $x$. Each neighbouring factor $f_s$ holds a separate subtree with variables $X_s$ and product of factors $F_s(x,X_s)$. So

$$
p(x)\propto\sum_{\text{others}}\prod_{s\in\mathrm{ne}(x)}F_s(x,X_s)=\prod_{s\in\mathrm{ne}(x)}\underbrace{\sum_{X_s}F_s(x,X_s)}_{\mu_{f_s\to x}(x)}
$$

The interchange is legal because the subtrees share no variables. This is the only place where "tree" is used, and it is essential. Expanding $F_s$ into the factor $f_s$ and the subtrees below it gives the two rules:

$$
\boxed{\;
\mu_{f\to x}(x)=\sum_{x_1,\dots,x_M}f(x,x_1,\dots,x_M)\prod_{m}\mu_{x_m\to f}(x_m),
\qquad
\mu_{x\to f}(x)=\prod_{g\in\mathrm{ne}(x)\setminus f}\mu_{g\to x}(x)
\;}
$$

In words: *a variable multiplies what the other factors told it; a factor multiplies in its own opinion and sums out everybody except the recipient.* Leaves start: a variable leaf sends $1$, a factor leaf sends $f(x)$. After a sweep to an arbitrary root and a sweep back, each edge has carried one message in each direction, and

$$
p(x)\propto\prod_{f\in\mathrm{ne}(x)}\mu_{f\to x}(x),\qquad
p(\mathbf x_s)\propto f_s(\mathbf x_s)\prod_{i\in\mathrm{ne}(f_s)}\mu_{x_i\to f_s}(x_i)
$$

**A complete example.** Take Bishop's tree $f_a(x_1,x_2)\,f_b(x_2,x_3)\,f_c(x_2,x_4)$ with binary variables and tables (rows: first argument)

$$
f_a=\begin{pmatrix}3&1\\1&3\end{pmatrix},\quad f_b=\begin{pmatrix}2&1\\1&3\end{pmatrix},\quad f_c=\begin{pmatrix}1&2\\3&1\end{pmatrix}
$$

*Towards the root $x_3$:*

- $\mu_{x_1\to f_a}=(1,1)$, so $\mu_{f_a\to x_2}=$ column sums of $f_a=(4,4)$.
- $\mu_{x_4\to f_c}=(1,1)$, so $\mu_{f_c\to x_2}=$ row sums of $f_c=(3,4)$.
- $\mu_{x_2\to f_b}=(4,4)\cdot(3,4)=(12,16)$, elementwise.
- $\mu_{f_b\to x_3}=(2\cdot12+1\cdot16,\;1\cdot12+3\cdot16)=(40,60)$.

So $Z=100$ and $p(x_3)=(0.40,0.60)$.

*Back to the leaves:*

- $\mu_{f_b\to x_2}=$ row sums of $f_b=(3,4)$, hence $p(x_2)\propto(4,4)(3,4)(3,4)=(36,64)$.
- $\mu_{x_2\to f_a}=(3,4)(3,4)=(9,16)$, hence $\mu_{f_a\to x_1}=(27+16,\;9+48)=(43,57)$.
- $\mu_{x_2\to f_c}=(4,4)(3,4)=(12,16)$, hence $\mu_{f_c\to x_4}=(12+48,\;24+16)=(60,40)$.

Every marginal sums to the same $Z=100$. This is the best check that you have not slipped.

#### Max-sum: the most probable state

Replace $\sum$ by $\max$, and take logarithms to avoid underflow; products become sums:

$$
\mu_{f\to x}(x)=\max_{x_1,\dots,x_M}\Big[\ln f(x,x_1,\dots,x_M)+\sum_m\mu_{x_m\to f}(x_m)\Big],\qquad
\mu_{x\to f}(x)=\sum_{g\ne f}\mu_{g\to x}(x)
$$

In the example (keeping products for readability): $\mu_{f_a\to x_2}=(3,3)$, $\mu_{f_c\to x_2}=(2,3)$, product $(6,9)$, and $\mu_{f_b\to x_3}=\big(\max(12,9),\max(6,27)\big)=(12,27)$. The maximum is $27$, at $x_3=2$. Now **backtrack**: which $x_2$ produced the 27? The second. Which $x_1$ and $x_4$ gave $x_2=2$ its values? The second and the first. So $\mathbf x^{\max}=(2,2,2,1)$ with probability $0.27$.

> [!PITFALL]
> **The best sequence is not the sequence of bests.** Bishop's table: $p(x{=}0,y{=}0)=0.3$, $p(1,0)=0.4$, $p(0,1)=0.3$, $p(1,1)=0$. The joint maximum is $(1,0)$. But the marginals are $p(x)=(0.6,0.4)$ and $p(y)=(0.7,0.3)$, whose separate maxima are $(0,0)$. Marginal decisions minimize the expected number of wrong *variables*; the MAP state maximizes the chance that *everything* is right. In sequences, the marginal decisions may even form an impossible path.

The other subtlety is ties. If two states are equally good, choosing each variable separately from max-messages may mix two optimal solutions into a bad one. Backtracking through stored choices cannot.

#### The junction tree algorithm

What if the graph has loops? Glue variables together until it is a tree.

1. **Moralize** (if directed): marry the parents, drop the arrows.
2. **Triangulate**: run variable elimination symbolically and add all fill-in edges. The result is chordal.
3. **Build the clique tree**: the nodes are the maximal cliques; connect them by a *maximum-weight spanning tree*, where the weight is the number of shared variables. The shared set on an edge is the **separator**.
4. **Assign** each original factor to one clique that contains it.
5. **Pass messages** between cliques: sum out what the neighbour does not know, send the rest over the separator. Inwards, then outwards.

For the student network the cliques are $\{C,D\}$, $\{G,I,D\}$, $\{G,S,I\}$, $\{G,J,S,L\}$ and $\{H,G,J\}$:

```
 {C,D} ──D── {G,I,D} ──G,I── {G,S,I} ──G,S── {G,J,S,L} ──G,J── {H,G,J}
```

Why must we triangulate? Because only then does the tree have the **running intersection property**: if a variable appears in two cliques, it appears in every clique between them. Without it, two distant cliques could hold different beliefs about the same variable and nobody would notice. With it, local agreement implies global agreement, and the final clique tables are exact marginals. They also give a closed form:

$$
p(\mathbf x)=\frac{\prod_{\text{cliques}}p(\mathbf x_C)}{\prod_{\text{separators}}p(\mathbf x_S)}
$$

(On a chain: $p(\mathbf x)=\prod_np(x_{n-1},x_n)\big/\prod_{\text{inner}}p(x_n)$.) The cost is $O(\lvert\mathcal C\rvert K^{w+1})$: exponential in the treewidth, and for exact inference by local computation this is as good as it gets. For Gaussians the tables are replaced by small matrices, and the cost is only cubic in $w$. Murphy describes two implementations: *Shafer–Shenoy* multiplies all messages but one, *Hugin* multiplies all and divides one out.

#### Why no clever trick will save us

> [!MATH]
> **Exact inference is #P-hard.** Take any 3-SAT formula over Boolean variables $Q_1,\dots,Q_n$ with $m$ clauses. Build a Bayesian network: $p(Q_i=1)=\frac12$; a deterministic node for each clause, whose parents are its three variables; and a chain of AND nodes ending in $X$ = "all clauses are true". Every node has at most three parents, so the tables are tiny. But
>
> $$p(X=1)=\frac{\#\{\text{satisfying assignments}\}}{2^n}$$
>
> Deciding whether this is positive is NP-hard. Computing it means *counting* solutions, which is #P-hard. Even approximating marginals to a guaranteed accuracy is NP-hard in the worst case.

So all guarantees are lost in general. MAP inference can be easier than marginals (it needs one good state and no counting), and for some loopy models it is exactly solvable (P6.8). For everything else we approximate. Here is the map for the rest of this Part.

```mermaid
%%{init: {"flowchart": {"rankSpacing": 26, "nodeSpacing": 24, "padding": 8}}}%%
flowchart TD
    A["Need p(z | x) or its normalizer"] --> B{{"Is the treewidth small?<br/>(discrete or linear-Gaussian)"}}
    B -->|"Yes"| C["<b>Exact</b><br/>Variable elimination: one query<br/>Belief propagation: trees and chains<br/>Junction tree: all marginals"]
    B -->|"No"| D{{"What matters most?"}}
    D -->|"Fast answer,<br/>rough uncertainty is enough"| E["<b>Deterministic approximation</b><br/>Mean-field VI (P6.7)<br/>EP, loopy BP (P6.8)"]
    D -->|"Asymptotically exact<br/>posterior"| F{{"What kind of variables?"}}
    F -->|"Continuous,<br/>gradients available"| G["Hamiltonian Monte Carlo (P6.10)"]
    F -->|"Discrete, or easy<br/>full conditionals"| H["Gibbs sampling (P6.10)"]
    F -->|"Arriving over time"| I["Particle filter (P6.9)"]
    D -->|"Only the best state"| J["Graph cuts, LP relaxation,<br/>dual decomposition (P6.8)"]
```

*The decision tree of inference. The first question is always about the graph, not about the data.*

### Step 4 — Algorithmic recipe

The code below is a complete exact-inference engine: variable elimination with `einsum`-style factors, usable for sums and maxima.

```python
import numpy as np

def multiply(f, g):
    """A factor is (tuple of names, array)."""
    (vf, tf), (vg, tg) = f, g
    v = vf + tuple(x for x in vg if x not in vf)
    a = tf.reshape(tf.shape + (1,)*(len(v) - len(vf)))
    order = [vg.index(x) for x in v if x in vg]
    shape = [tg.shape[vg.index(x)] if x in vg else 1 for x in v]
    return v, a*tg.transpose(order).reshape(shape)

def eliminate(factors, order, op=np.sum):
    """Remove the variables in 'order'; op=np.sum for marginals, np.max for MAP values."""
    factors, widest = list(factors), 0
    for x in order:
        hit = [f for f in factors if x in f[0]]
        factors = [f for f in factors if x not in f[0]]
        prod = hit[0]
        for f in hit[1:]: prod = multiply(prod, f)
        widest = max(widest, len(prod[0]))
        axis = prod[0].index(x)
        factors.append((prod[0][:axis] + prod[0][axis+1:], op(prod[1], axis=axis)))
    out = factors[0]
    for f in factors[1:]: out = multiply(out, f)
    return out, widest

fa = (("x1", "x2"), np.array([[3, 1], [1, 3.]]))
fb = (("x2", "x3"), np.array([[2, 1], [1, 3.]]))
fc = (("x2", "x4"), np.array([[1, 2], [3, 1.]]))
print(eliminate([fa, fb, fc], ["x1", "x4", "x2"])[0][1])              # [40. 60.]
print(eliminate([fa, fb, fc], ["x3", "x4", "x2"])[0][1])              # [43. 57.]
print(eliminate([fa, fb, fc], ["x1", "x4", "x2"], np.max)[0][1])      # [12. 27.]

# The student network: the elimination order decides the bill
rng = np.random.default_rng(0)
scopes = ["C", "DC", "I", "GID", "SI", "LG", "JLS", "HGJ"]
student = [(tuple(s), rng.random((2,)*len(s))) for s in scopes]
good, wide_good = eliminate(student, list("CDIHGSL"))
bad, wide_bad = eliminate(student, list("GISLHCD"))
print(wide_good, wide_bad, np.allclose(good[1], bad[1]))              # 4 6 True
```

### Step 5 — Cross-book synthesis

| Topic | Bishop §8.4 | Murphy Ch. 20 | Goodfellow §16.6 |
|---|---|---|---|
| Main tool | sum-product on factor graphs, derived in full | belief propagation on pairwise MRFs; variable elimination by example | "exact inference is usually not an option" |
| Message form | multiply all but one | also *belief updating*: multiply all, divide by one | — |
| Junction tree | half a page of flavour | construction, calibration, complexity | — |
| Hardness | treewidth | reduction from 3-SAT | the same reduction, as motivation for approximation |
| Extra | max-sum with careful backtracking | semirings; Gaussian BP solves $\boldsymbol\Lambda\boldsymbol\mu=\boldsymbol\eta$ | why deep models avoid loopy BP |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Echo.** The message from $x$ to $f$ must *exclude* what $f$ said before. Otherwise evidence is counted twice.
> 2. **Underflow.** Multiply a thousand messages and you get zero. Normalize each message or use log-sum-exp (P1.5). Keep the normalizers: their product is $p(\text{evidence})$.
> 3. **Blaming the number of variables.** A chain of a million nodes is easy. A $40\times40$ grid is not. Treewidth is what counts.
> 4. **Treating the junction tree as a way around hardness.** It organizes the exponential cost. It does not remove it.

Now test yourself.

> [!CHECKPOINT]
>
> 1. Compute $p(x_1,x_2)$ in the numerical example. *(Factor times incoming messages: $f_a(x_1,x_2)\cdot1\cdot(9,16)=\begin{pmatrix}27&16\\9&48\end{pmatrix}/100$. Row sums $43,57$; column sums $36,64$. Consistent.)*
> 2. What is the treewidth of a cycle with 20 nodes? *(2. Eliminating a node joins its two neighbours; the largest clique is a triangle.)*
> 3. Why may BP on a tree start only at the leaves, in the serial version? *(A node may speak only after hearing from everybody except the recipient, and only leaves have nobody else to wait for.)*

---

## P6.4 — Markov Models and Hidden Markov Models

### Step 1 — Intuition

A casino sometimes swaps its fair die for a loaded one. You never see the swap. You only see the rolls: 6 6 4 1 5 3 2 1 6 … You want to know *when* the loaded die was on the table.

One roll tells you almost nothing, because a fair die also shows sixes. But dice are not swapped at every throw. If the neighbours of a suspicious roll are suspicious too, your suspicion grows. **The hidden cause is sticky, so evidence can be pooled over time.** That one sentence is the hidden Markov model.

The same picture fits many problems. In speech, the hidden thing is the word or phone, and the visible thing is the sound. In part-of-speech tagging, it is noun or verb behind each word. In gene finding, it is "coding region or not" behind each letter of DNA.

> [!INTUITION]
> **Three detectives.** The *filtering* detective reports live: "given the clues so far, who is the suspect right now?" The *smoothing* detective writes the report after the case is closed and uses later clues to reinterpret earlier ones. The *Viterbi* detective must tell one complete, consistent story from beginning to end. They may disagree, and all three are right, because they answer different questions.

### Step 2 — Visual mental model

```mermaid
flowchart LR
    S(["..."]) -.-> Z1
    Z1(("z(t-1)<br/>hidden")) -->|"transition A"| Z2(("z(t)<br/>hidden"))
    Z2 -->|"transition A"| Z3(("z(t+1)<br/>hidden"))
    Z3 -.-> E(["..."])
    Z1 -->|"emission"| X1["x(t-1)<br/>observed"]
    Z2 -->|"emission"| X2["x(t)<br/>observed"]
    Z3 -->|"emission"| X3["x(t+1)<br/>observed"]
    style X1 fill:#cfe2ff,stroke:#1f4e9c
    style X2 fill:#cfe2ff,stroke:#1f4e9c
    style X3 fill:#cfe2ff,stroke:#1f4e9c
```

*The state-space model, unrolled in time. If the hidden states are discrete this is an HMM (P6.4). If everything is linear and Gaussian it is a linear dynamical system (P6.5). The graph, and so the inference algorithm, is the same.*

Read off two facts by d-separation. First, given $z_t$, the past and the future are independent. Second, the *observations alone* are not Markov of any order: the path $x_1\leftarrow z_1\to\cdots\to z_t\to x_t$ never passes through an observed node, so every old observation still matters. A tiny hidden state buys unlimited memory.

Unroll the *states* over time and you get the **trellis**. An assignment $z_{1:T}$ is one path from left to right.

```
            t=1       t=2       t=3       t=4       t=5
  Fair       ●─────────●─────────●─────────●─────────●
              ╲       ╱ ╲       ╱ ╲       ╱ ╲       ╱
               ╲     ╱   ╲     ╱   ╲     ╱   ╲     ╱
                ╲   ╱     ╲   ╱     ╲   ╱     ╲   ╱
                 ╲ ╱       ╲ ╱       ╲ ╱       ╲ ╱
                 ╱ ╲       ╱ ╲       ╱ ╲       ╱ ╲
  Loaded     ●─────────●─────────●─────────●─────────●

  K^T paths, but only K·T nodes and K²·(T-1) edges.
  Forward algorithm = SUM over paths.   Viterbi = MAX over paths.
```

### Step 3 — Full development

#### Markov chains and their long-run behaviour

A first-order **Markov chain** assumes $p(x_{1:T})=p(x_1)\prod_{t\ge2}p(x_t\mid x_{t-1})$. If the transition table does not change with time, the chain is *homogeneous* and is described by a **transition matrix** $A_{jk}=p(x_t=k\mid x_{t-1}=j)$, whose rows sum to one. Order $m$ means looking back $m$ steps and costs $K^m(K-1)$ parameters. This is the $n$-gram language model, and that exponent is why $n$ stays small.

*Learning is counting.* The log-likelihood is $\sum_{jk}N_{jk}\ln A_{jk}$, where $N_{jk}$ counts the transitions $j\to k$. A Lagrange multiplier per row gives $\hat A_{jk}=N_{jk}/\sum_{k'}N_{jk'}$. Unseen pairs get probability zero, which is a disaster in language, so we smooth. A Dirichlet prior on each row, $\mathrm{Dir}(\alpha_0\mathbf m)$, gives

$$
\bar A_{jk}=(1-\lambda_j)\,\frac{N_{jk}}{N_j}+\lambda_j\,m_k,\qquad\lambda_j=\frac{\alpha_0}{N_j+\alpha_0}
$$

This is *deleted interpolation* with an adaptive weight: a context seen often trusts its own counts, a rare one backs off to $\mathbf m$.

*Moving the distribution forward.* Let the row vector $\boldsymbol\pi_t$ hold the probabilities of the states at time $t$. Then $\boldsymbol\pi_{t}=\boldsymbol\pi_{t-1}\mathbf A$, and $n$ steps multiply by $\mathbf A^n$ (Chapman–Kolmogorov). A distribution that no longer moves is **stationary**:

$$
\boxed{\;\boldsymbol\pi=\boldsymbol\pi\mathbf A\;}\qquad\Longleftrightarrow\qquad\pi_i\sum_{j\neq i}A_{ij}=\sum_{j\neq i}\pi_jA_{ji}\quad\text{(global balance: flow out = flow in)}
$$

So $\boldsymbol\pi^\top$ is an eigenvector of $\mathbf A^\top$ with eigenvalue 1. For two states with $A_{12}=\alpha,\ A_{21}=\beta$, flow balance $\pi_1\alpha=\pi_2\beta$ gives $\boldsymbol\pi=\left(\frac{\beta}{\alpha+\beta},\frac{\alpha}{\alpha+\beta}\right)$.

When does the chain *forget its start* and converge to a unique $\boldsymbol\pi$? A finite chain does so if it is

- **irreducible**: every state can be reached from every other; and
- **aperiodic**: it does not cycle with a fixed period. (With $\alpha=\beta=1$ it flips for ever. The distribution $(\frac12,\frac12)$ is stationary, but the chain never settles down to it.)

One self-loop in an irreducible chain already ensures aperiodicity. For infinite state spaces one also needs *positive recurrence*: the expected return time to a state must be finite. An unbiased random walk on the integers always returns, but takes infinitely long on average, so it has no stationary distribution.

A stronger and easier condition to check is **detailed balance**: $\pi_iA_{ij}=\pi_jA_{ji}$ for every pair. Sum over $i$: $\sum_i\pi_iA_{ij}=\pi_j\sum_iA_{ji}=\pi_j$. So detailed balance implies stationarity. The converse is false: a one-way loop $1\to2\to3\to1$ has balanced totals but all the traffic runs in one direction. In P6.10 we will turn this section around. There $\boldsymbol\pi$ is given, and we *design* $\mathbf A$.

#### Google PageRank

Model a random surfer who clicks a random link on each page. A page is important if important pages link to it:

$$
\pi_j=\sum_i\pi_iA_{ij}
$$

The importance vector is the stationary distribution of the surfer. Real web graphs are neither irreducible nor free of dead ends, so two repairs are made. With probability $p=0.85$ the surfer follows a link; with probability $1-p$ the surfer gets bored and jumps to a uniformly random page. From a page without links, always jump. Now every entry of $\mathbf A$ is positive, so $\boldsymbol\pi$ exists, is unique, and is reached from any start.

*Computing it.* The matrix is dense, but it is a sparse matrix plus a rank-one term, so multiplying by it is cheap. Repeat $\boldsymbol\pi\leftarrow\boldsymbol\pi\mathbf A$ until nothing changes: the **power method**. The error shrinks at least by the factor $p$ per step, whatever the size of the web.

On a six-page web with links $1\to\{2,6\},\ 2\to\{3,4\},\ 3\to\{4,5,6\},\ 4\to1,\ 6\to1$, and page 5 a dead end, the result is

$$
\boldsymbol\pi=(0.321,\ 0.171,\ 0.107,\ 0.137,\ 0.064,\ 0.201)
$$

Pages 1, 4 and 6 all have two incoming links, but page 1 wins clearly: the *who* matters, not only the *how many*.

#### The hidden Markov model

Now hide the chain. An **HMM** has parameters $\boldsymbol\theta=(\boldsymbol\pi,\mathbf A,\mathbf B)$: the initial distribution $\pi_k=p(z_1=k)$, the transition matrix, and the **emission** distributions $p(\mathbf x_t\mid z_t=k)$. These are tables for symbols, Gaussians for vectors, or the output of a neural network.

$$
\boxed{\;p(\mathbf x_{1:T},z_{1:T})=p(z_1)\prod_{t=2}^{T}p(z_t\mid z_{t-1})\prod_{t=1}^{T}p(\mathbf x_t\mid z_t)\;}
$$

A single time slice is a mixture model (Part 5). An HMM is a mixture whose component choice has memory: if all rows of $\mathbf A$ are equal, we are back to the plain mixture.

A useful special shape is the **left-to-right** HMM, with $A_{jk}=0$ for $k<j$. It moves through the parts of a word or a pen stroke in order, staying longer or shorter in each. That is how HMMs absorb local stretching of time: a slowly spoken "Bayes" is still "Bayes".

The canonical problems:

| Problem | Question | Algorithm |
|---|---|---|
| Evaluation | how likely is this sequence, $p(\mathbf x_{1:T})$? | Forward |
| Filtering | where am I now, $p(z_t\mid\mathbf x_{1:t})$? | Forward, normalized |
| Smoothing | where was I, $p(z_t\mid\mathbf x_{1:T})$? | Forward–Backward |
| Decoding | what is the best complete story? | Viterbi |
| Learning | what are $\boldsymbol\pi,\mathbf A,\mathbf B$? | Baum–Welch (EM) |

Between filtering and smoothing sits *fixed-lag* smoothing, $p(z_{t-\ell}\mid\mathbf x_{1:t})$: wait a few steps, gain most of the accuracy. *Prediction* $h$ steps ahead multiplies the filtered distribution by $\mathbf A^h$.

#### Problem 1: evaluation, by the forward algorithm

The naive sum over paths has $K^T$ terms. Define

$$
\alpha_t(k)=p(\mathbf x_{1:t},z_t=k)
$$

and derive a recursion. Every step uses one rule:

$$
\begin{aligned}
\alpha_t(k)&=\sum_j p(\mathbf x_{1:t-1},\mathbf x_t,z_{t-1}=j,z_t=k)&&\text{(sum rule)}\\
&=\sum_j p(\mathbf x_{1:t-1},z_{t-1}=j)\;p(z_t=k\mid z_{t-1}=j)\;p(\mathbf x_t\mid z_t=k)&&\text{(d-separation)}
\end{aligned}
$$

$$
\boxed{\;\alpha_t(k)=p(\mathbf x_t\mid z_t=k)\sum_{j}\alpha_{t-1}(j)\,A_{jk},\qquad\alpha_1(k)=\pi_k\,p(\mathbf x_1\mid z_1=k)\;}
$$

and $p(\mathbf x_{1:T})=\sum_k\alpha_T(k)$. The cost is $O(K^2T)$: exponential has become linear, purely by pushing sums inside products (P6.3).

*Underflow.* $\alpha_t$ shrinks exponentially with $t$. So normalize at each step. With $\hat\alpha_t(k)=p(z_t=k\mid\mathbf x_{1:t})$ the recursion becomes the **predict–update** cycle

$$
c_t\,\hat\alpha_t(k)=\underbrace{p(\mathbf x_t\mid z_t=k)}_{\text{update}}\;\underbrace{\sum_j\hat\alpha_{t-1}(j)A_{jk}}_{\text{predict}},\qquad c_t=p(\mathbf x_t\mid\mathbf x_{1:t-1}),\qquad\ln p(\mathbf x_{1:T})=\sum_t\ln c_t
$$

The normalizers are not a nuisance: they *are* the likelihood.

#### Problem 2: smoothing, by forward–backward

Split the evidence at time $t$. Given $z_t$, past and future are independent, so

$$
p(z_t=k,\mathbf x_{1:T})=\underbrace{p(\mathbf x_{1:t},z_t=k)}_{\alpha_t(k)}\;\underbrace{p(\mathbf x_{t+1:T}\mid z_t=k)}_{\beta_t(k)}
$$

The **backward** message $\beta_t(k)$ is how well state $k$ explains the future. Its recursion runs from the right:

$$
\begin{aligned}
\beta_t(j)&=\sum_k p(\mathbf x_{t+2:T},\mathbf x_{t+1},z_{t+1}=k\mid z_t=j)\\
&=\sum_k\beta_{t+1}(k)\,p(\mathbf x_{t+1}\mid z_{t+1}=k)\,A_{jk},\qquad\beta_T(k)=1
\end{aligned}
$$

Note that $\beta_t$ is a likelihood and need not sum to one over the states. Combining, we get the two posteriors that learning needs:

$$
\boxed{\;\gamma_t(k)=p(z_t=k\mid\mathbf x_{1:T})=\frac{\alpha_t(k)\beta_t(k)}{p(\mathbf x_{1:T})}\;}
$$

$$
\boxed{\;\xi_t(j,k)=p(z_{t}=j,z_{t+1}=k\mid\mathbf x_{1:T})=\frac{\alpha_{t}(j)\,A_{jk}\,p(\mathbf x_{t+1}\mid z_{t+1}=k)\,\beta_{t+1}(k)}{p(\mathbf x_{1:T})}\;}
$$

With scaled messages, divide $\beta_t$'s recursion by $c_{t+1}$; then $\gamma_t=\hat\alpha_t\hat\beta_t$ exactly.

> [!KEY]
> **Forward–backward is sum-product on a chain (exit test 1).** Condition on the observations and absorb each emission into the transition factor next to it: $h(z_1)=p(z_1)p(\mathbf x_1\mid z_1)$ and $f_t(z_{t-1},z_t)=p(z_t\mid z_{t-1})\,p(\mathbf x_t\mid z_t)$. The factor graph is a chain $h-z_1-f_2-z_2-\cdots-f_T-z_T$. Each $z_t$ has at most two neighbours, so variable nodes just pass messages on. The factor rule of P6.3 then reads
>
> $$\mu_{f_t\to z_t}(z_t)=\sum_{z_{t-1}}f_t(z_{t-1},z_t)\,\mu_{f_{t-1}\to z_{t-1}}(z_{t-1}),\quad\mu_{f_{t+1}\to z_t}(z_t)=\sum_{z_{t+1}}f_{t+1}(z_t,z_{t+1})\,\mu_{f_{t+2}\to z_{t+1}}(z_{t+1})$$
>
> The first line is the $\alpha$ recursion with the same start, $h=\alpha_1$. The second is the $\beta$ recursion with the same start, 1. The belief "product of incoming messages" is $\alpha_t\beta_t$. Nothing new was invented; only the name is older.

#### Problem 3: decoding, by Viterbi

We want $\arg\max_{z_{1:T}}p(z_{1:T}\mid\mathbf x_{1:T})$, the best *path*. Replace sums by maxima:

$$
\boxed{\;\delta_t(k)=p(\mathbf x_t\mid z_t=k)\max_j\delta_{t-1}(j)A_{jk},\qquad\delta_1(k)=\pi_kp(\mathbf x_1\mid z_1=k)\;}
$$

$\delta_t(k)$ is the probability of the *best* path that ends in state $k$ at time $t$. Why may we throw the other paths away? Whatever happens after time $t$ depends only on $z_t$. If two paths meet in the same state, the worse one can never overtake the better one. So keep $K$ survivors. Store the winning predecessor, the **backpointer** $b_t(k)=\arg\max_j\delta_{t-1}(j)A_{jk}$. At the end, pick the best final state and follow the pointers home. In practice add logarithms: $\log\max=\max\log$, so no scaling is needed.

> [!MATH]
> **Viterbi by hand.** A gambler uses a Fair coin (heads $0.5$) or a Loaded coin (heads $0.9$). They keep the same coin with probability $0.8$ and start with either with probability $0.5$. We observe $\mathbf x=$ H, H, H, T, T.
>
> - $t=1$ (H): $\delta(F)=0.5\cdot0.5=0.25$; $\delta(L)=0.5\cdot0.9=0.45$.
> - $t=2$ (H): into $F$: from $F$ $0.25\cdot0.8=0.200$, from $L$ $0.45\cdot0.2=0.090$; keep $F$; $\delta(F)=0.200\cdot0.5=0.1$. Into $L$: from $F$ $0.050$, from $L$ $0.360$; keep $L$; $\delta(L)=0.360\cdot0.9=0.324$.
> - $t=3$ (H): into $F$: $0.0800$ against $0.0648$; keep $F$; $\delta(F)=0.04$. Into $L$: $0.0200$ against $0.2592$; keep $L$; $\delta(L)=0.23328$.
> - $t=4$ (T): into $F$: from $F$ $0.0320$, from $L$ $0.046656$; **keep $L$**; $\delta(F)=0.023328$. Into $L$: $0.0080$ against $0.186624$; keep $L$; $\delta(L)=0.186624\cdot0.1=0.0186624$.
> - $t=5$ (T): into $F$: from $F$ $0.0186624$, from $L$ $0.00373$; keep $F$; $\delta(F)=0.0093312$. Into $L$: $0.00467$ against $0.01493$; keep $L$; $\delta(L)=0.001493$.
>
> **Traceback.** Best end: $F$ at $t=5$. Its pointer says $F$ at $t=4$. *That* pointer says $L$ at $t=3$. Then $L$, then $L$. The best story is $\mathbf{L\,L\,L\,F\,F}$ with joint probability $0.0093312$.

Here is the same trellis with the survivors drawn. Dead ends such as $F\to F\to F$ at the top left were good paths until $t=3$ and then were never used again.

```
            H          H          H          T            T
  F      0.25 ───▶ 0.10 ───▶ 0.04       0.0233 ═════▶ 0.00933  ◀ best end
                                       ╱╱
                                     ╱╱
  L      0.45 ════▶ 0.324 ════▶ 0.233 ─────▶ 0.0187 ───▶ 0.00149

  ═══ survivor on the best path      ─── other survivors
```

Compare with the other detectives. The total probability is $p(\mathbf x)=0.03274$, so the best path carries only $0.00933/0.03274=28.5\%$ of the posterior. The probability of "loaded" is

| $t$ | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| filtered, $p(L\mid\mathbf x_{1:t})$ | 0.643 | 0.718 | 0.755 | 0.273 | 0.103 |
| smoothed, $p(L\mid\mathbf x_{1:5})$ | 0.680 | 0.651 | 0.503 | 0.139 | 0.103 |

At $t=3$ the live detective is 75% sure. After seeing the two tails, hindsight says 50–50: perhaps the switch had already happened. The last column agrees in both rows, because at $t=T$ there is no future left.

> [!PITFALL]
> **The best path is not the path of best states.** Take two binary variables with $p(0,0)=0.04,\ p(0,1)=0.36,\ p(1,0)=0.30,\ p(1,1)=0.30$. The best pair is $(0,1)$. But the marginals prefer $z_1=1$ (0.60) and $z_2=1$ (0.66), so the string of best states is $(1,1)$. That string can even have probability *zero* if the transition between two individually likely states is forbidden. If you count errors per position, use the smoothed marginals. If you need one legal story ("recognize speech", not "wreck a nice beach"), use Viterbi.

Two relatives are worth knowing. The *$N$-best list* keeps the top $N$ paths, for rescoring by a better model. *Forward filtering, backward sampling* draws whole paths from the posterior: run the forward pass, sample $z_T\sim\hat\alpha_T$, then go back with

$$
p(z_t=j\mid z_{t+1}=k,\mathbf x_{1:t})\propto\hat\alpha_t(j)A_{jk}
$$

#### Problem 4: learning, by Baum–Welch

If we knew the states, learning would be counting, as for a plain Markov chain. We do not, so we use EM (Part 5): fill in *expected* counts, re-estimate, repeat. The expected complete-data log-likelihood is

$$
Q(\boldsymbol\theta,\boldsymbol\theta^{\text{old}})=\sum_k\gamma_1(k)\ln\pi_k+\sum_{t=1}^{T-1}\sum_{j,k}\xi_t(j,k)\ln A_{jk}+\sum_{t=1}^{T}\sum_k\gamma_t(k)\ln p(\mathbf x_t\mid z_t=k)
$$

**E-step:** run forward–backward to get $\gamma$ and $\xi$. **M-step:** three separate problems. The first two are of the form "maximize $\sum_k n_k\ln p_k$ with $\sum_kp_k=1$", solved by $p_k\propto n_k$:

$$
\boxed{\;\pi_k=\gamma_1(k),\qquad A_{jk}=\frac{\sum_{t=1}^{T-1}\xi_t(j,k)}{\sum_{t=1}^{T-1}\gamma_t(j)}=\frac{\text{expected number of }j\to k}{\text{expected number of departures from }j}\;}
$$

The third is a weighted version of the ordinary estimate, exactly as in a mixture model:

$$
B_{kl}=\frac{\sum_t\gamma_t(k)\,\mathbb I[x_t=l]}{\sum_t\gamma_t(k)},\qquad\boldsymbol\mu_k=\frac{\sum_t\gamma_t(k)\mathbf x_t}{\sum_t\gamma_t(k)},\qquad\boldsymbol\Sigma_k=\frac{\sum_t\gamma_t(k)(\mathbf x_t-\boldsymbol\mu_k)(\mathbf x_t-\boldsymbol\mu_k)^\top}{\sum_t\gamma_t(k)}
$$

With several sequences, add the expected counts over sequences before dividing. This matters for left-to-right models, where one sequence passes each transition at most once.

*One iteration on our coin example.* Forward–backward gives the expected transitions $\sum_t\boldsymbol\xi_t=\begin{pmatrix}1.852&0.176\\0.753&1.219\end{pmatrix}$ (they add to 4, the number of steps). Normalizing the rows, the new $\mathbf A$ is $\begin{pmatrix}0.913&0.087\\0.382&0.618\end{pmatrix}$. The new heads probabilities are $0.399$ and $0.884$. Five coin flips are far too few to learn from, but the arithmetic is the whole algorithm.

Three practical warnings:

- *Initialization decides the outcome.* The likelihood has many local maxima. Start the emissions from K-means or a mixture fit, or restart several times.
- *Zeros stay zero.* If $A_{jk}=0$ then $\xi_t(j,k)=0$ for ever. Useful for imposing a structure, dangerous by accident.
- *Bayesian and discriminative variants.* Variational Bayes and blocked Gibbs (sampling whole paths) replace point estimates. For classification with one HMM per class, maximizing $p(\text{class}\mid\mathbf x)$ works better than maximizing $p(\mathbf x\mid\text{class})$, but needs gradients instead of EM. The logical end of that road is the CRF of P6.6.

*How many states?* Cross-validated likelihood, BIC, a variational bound, or a nonparametric prior (the "infinite HMM").

#### Extensions

**Semi-Markov models.** In an HMM the time spent in state $k$ is geometric:

$$
p(d)\propto A_{kk}^{\,d}=\exp(d\ln A_{kk})
$$

The most likely stay is always the shortest one. This is wrong for vowels, exons and naps. A **hidden semi-Markov model** draws an explicit duration $d\sim p(d\mid k)$ on entering the state, and emits a segment of that length. Exact inference costs $O(TK^2D)$ where $D$ is the maximal duration. A cheap trick: replace the state by $n$ copies in a row, each with self-loop $p$. The stay becomes a sum of $n$ geometric variables, the *negative binomial* $\binom{d-1}{n-1}p^{d-n}(1-p)^n$, which has a proper hump.

**Factorial HMMs.** To remember 10 bits, an HMM needs $2^{10}=1024$ states. A **factorial HMM** uses 10 binary chains side by side, all feeding the same observation. A distributed representation, with an exponential gain in memory. The price: the observation is a collider, so the chains become dependent by explaining away. The exact E-step flattens the chains into one with $K^M$ states, or passes messages chain by chain in $O(TMK^{M+1})$. Structured mean field (P6.7) restores tractability.

**Others, briefly.**

- *Autoregressive HMM* (regime switching): add arrows $x_{t-1}\to x_t$. Only the local evidence changes, and forward–backward is untouched.
- *Input–output HMM*: transitions and emissions depend on an input $\mathbf u_t$. Supervised learning for sequences.
- *Hierarchical HMM*: states that call sub-HMMs, as words call phones.
- *Coupled HMM*: neighbouring chains influence each other's transitions, as for audio and video of the same speaker.

**Dynamic Bayesian networks** are the general case: specify the first slice and the arrows between two consecutive slices, and unroll. The network does not change over time; it *describes* something that does. The bad news is **entanglement**: even when each variable has few parents, after a few steps all hidden variables of a slice are correlated through their common past. A sparse graph does not imply a small treewidth. This is where P6.7–P6.9 come in.

### Step 4 — Algorithmic recipe

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)

def forward_backward(pi, A, E):
    """E[t, k] = p(x_t | z_t = k). Returns gamma, summed xi, log-likelihood, filtered."""
    T, K = E.shape
    a, b, c = np.zeros((T, K)), np.ones((T, K)), np.zeros(T)
    for t in range(T):
        a[t] = (pi if t == 0 else a[t-1] @ A)*E[t]        # predict, then update
        c[t] = a[t].sum(); a[t] /= c[t]                   # c_t = p(x_t | past)
    xi = np.zeros((K, K))
    for t in range(T-2, -1, -1):
        w = E[t+1]*b[t+1]/c[t+1]
        xi += a[t][:, None]*A*w                           # expected transitions
        b[t] = A @ w
    return a*b, xi, np.log(c).sum(), a

def viterbi(pi, A, E):
    d, back = np.log(pi) + np.log(E[0]), []
    for e in E[1:]:
        s = d[:, None] + np.log(A)
        back.append(s.argmax(0)); d = s.max(0) + np.log(e)
    z = [d.argmax()]
    for bp in reversed(back): z.append(bp[z[-1]])
    return np.array(z[::-1]), d.max()

# 1. The hand trace: heads = 0, tails = 1; state 0 = fair coin, 1 = loaded coin
pi, A = np.array([.5, .5]), np.array([[.8, .2], [.2, .8]])
B = np.array([[.5, .5], [.9, .1]]); x = np.array([0, 0, 0, 1, 1])
g, xi, ll, filt = forward_backward(pi, A, B[:, x].T)
path, lp = viterbi(pi, A, B[:, x].T)
print(path, np.exp(lp).round(5), np.exp(ll).round(5))     # [1 1 1 0 0] 0.00933 0.03274
print(filt[:, 1])                      # [0.643 0.718 0.755 0.273 0.103]
print(g[:, 1])                         # [0.68  0.651 0.503 0.139 0.103]

# 2. The occasionally dishonest casino
rng = np.random.default_rng(1)
A = np.array([[.95, .05], [.10, .90]]); B = np.array([[1/6]*6, [.1]*5 + [.5]])
def simulate(T):
    z = np.zeros(T, int)
    for t in range(1, T): z[t] = rng.choice(2, p=A[z[t-1]])
    return z, np.array([rng.choice(6, p=B[k]) for k in z])
z, x = simulate(6000)
g, _, ll, filt = forward_backward(np.array([.5, .5]), A, B[:, x].T)
path, _ = viterbi(np.array([.5, .5]), A, B[:, x].T)
for name, s in [("filter", filt.argmax(1)), ("smooth", g.argmax(1)), ("viterbi", path)]:
    print(name, (s != z).mean().round(3))   # filter 0.214 | smooth 0.164 | viterbi 0.182

# 3. Baum-Welch: forget A and B, learn them from the rolls alone
pi, Ah = np.array([.5, .5]), np.array([[.8, .2], [.2, .8]])
Bh = np.array([[1/6]*6, [.14]*5 + [.3]]); trace = []
for _ in range(60):
    g, xi, l, _ = forward_backward(pi, Ah, Bh[:, x].T); trace.append(l)
    pi, Ah = g[0], xi/xi.sum(1, keepdims=True)
    Bh = np.array([g[x == s].sum(0) for s in range(6)]).T/g.sum(0)[:, None]
print(np.all(np.diff(trace) > -1e-8))   # True: EM never goes downhill
print(Ah)
# [[0.952 0.048] [0.109 0.891]]   truth .95 .05 / .10 .90
print(Bh[:, 5], trace[-1] > ll)         # [0.163 0.541] True   truth .167 and .5
```

### Step 5 — Cross-book synthesis

| Topic | Bishop §13.1–13.2 | Murphy Ch. 17 |
|---|---|---|
| Entry point | sequences as a tree-structured graph | language models, then PageRank, then HMMs |
| Forward–backward | derived twice: by hand, then as sum-product; scaling factors $c_n$ | as a filter followed by a smoother; the trellis |
| Viterbi | from max-sum on the chain | with the comparison of MAP path and marginal modes |
| Learning | EM, left-to-right models, many sequences | EM, initialization, Bayesian and discriminative training |
| Unique contribution | "a mixture model with memory" | stationarity theory, duration models, dynamic Bayesian networks |

Goodfellow and Mitchell do not treat HMMs in depth. Goodfellow's recurrent networks (Part 10) are the modern answer to the same question. The difference in one line: an HMM keeps a *distribution* over a small discrete state, a recurrent network keeps one *deterministic* large vector.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Rows or columns?** Here the *rows* of $\mathbf A$ sum to one and distributions are row vectors. Half of the literature transposes this. Check one row before running anything.
> 2. **Decoding with filtered states** and calling it Viterbi. In our casino the error rates were 21% for filtering, 18% for Viterbi and 16% for smoothing. Smoothing wins on errors per position because this is exactly what it optimizes.
> 3. **Scaling $\alpha$ but not $\beta$.** Use the same $c_t$ in both, or work in logarithms.
> 4. **Reading meaning into state numbers.** After Baum–Welch, "state 1" may be the loaded die. The labels can be permuted freely (Part 5).

Now test yourself.

> [!CHECKPOINT]
>
> 1. Why are the observations of an HMM not a Markov chain? *(The path through the hidden states is never blocked by observations.)*
> 2. What does forward–backward return if all rows of $\mathbf A$ are equal to $\boldsymbol\pi$? *(The responsibilities of a plain mixture model: neighbours carry no information.)*
> 3. You double the number of states. How does the cost change? *(Four times, because of $K^2T$.)*
> 4. Which value in the forward pass is the surprise caused by the newest observation? *($-\ln c_t$. It is large when the model did not expect $\mathbf x_t$. Summed over time, it is the negative log-likelihood.)*

---

## P6.5 — Linear Dynamical Systems (State-Space Models)

### Step 1 — Intuition

You measure a temperature with a cheap thermometer. If the temperature is constant, average all readings. If it changes quickly, trust only the last one. If it changes slowly, take something in between: a weighted average in which old readings fade. But how fast should they fade? Bishop starts the chapter with this question, and remarks that a hand-made answer is unlikely to be optimal.

The optimal answer comes from two numbers: how much the *world* moves between readings, and how much the *sensor* lies. The **Kalman filter** turns them into a weight and keeps the weight up to date by itself. It landed Apollo on the Moon, and it is in your phone.

> [!INTUITION]
> Walk through a dark room that you know well. With each step you *predict* where you are, and you become a little less sure. Then your hand touches a chair, and you *correct*. Predict, correct, predict, correct. How far you let the chair move your opinion depends on which you trust more, your steps or your hand.

### Step 2 — Visual mental model

The graph is the HMM of P6.4 with one change: the hidden state is now a real vector (position, velocity, temperature), and a belief is a Gaussian bump instead of a table.

```
  belief at t-1          PREDICT                  UPDATE
                        (the world moves)        (the sensor speaks)

      ▁▃█▃▁      ──▶    ▁▂▃▅▅▃▂▁      ──▶            ▁▄█▄▁
      narrow            shifted by A,             pulled towards x_t,
                        wider by Q                narrower again

  uncertainty:   V   ──▶   P = A V Aᵀ + Q   ──▶   V' = P − K S Kᵀ
```

### Step 3 — Full development

#### The model

$$
\boxed{\;
\begin{aligned}
\mathbf z_t&=\mathbf A\mathbf z_{t-1}+\mathbf w_t,&\mathbf w_t&\sim\mathcal N(\mathbf 0,\mathbf Q)&&\text{(the world moves)}\\
\mathbf x_t&=\mathbf C\mathbf z_t+\mathbf v_t,&\mathbf v_t&\sim\mathcal N(\mathbf 0,\mathbf R)&&\text{(the sensor reports)}
\end{aligned}
\qquad\mathbf z_1\sim\mathcal N(\mathbf m_1,\mathbf P_1)\;}
$$

This is a **linear dynamical system** (LDS), or linear-Gaussian state-space model. A known control input (the pilot pulls the stick) adds a term $\mathbf B\mathbf u_t$ to the first line. It shifts means and changes nothing else, so I leave it out. Bishop writes $\boldsymbol\Gamma,\boldsymbol\Sigma$ for my $\mathbf Q,\mathbf R$; Murphy calls the observation $\mathbf y_t$.

*Tracking.* State: position and velocity in the plane. One time step apart,

$$
\mathbf z=\begin{pmatrix}p_1\\p_2\\\dot p_1\\\dot p_2\end{pmatrix},\qquad
\mathbf A=\begin{pmatrix}1&0&\Delta&0\\0&1&0&\Delta\\0&0&1&0\\0&0&0&1\end{pmatrix},\qquad
\mathbf C=\begin{pmatrix}1&0&0&0\\0&1&0&0\end{pmatrix}
$$

In words: the new position is the old one plus velocity times time, velocities drift, and the radar sees only positions. The filter will still estimate the velocity, although nobody measures it.

A single time slice is factor analysis (Part 5). So an LDS is factor analysis with memory, as an HMM is a mixture with memory.

**Why everything stays Gaussian.** The joint of all $\mathbf z$ and $\mathbf x$ is a linear-Gaussian network (P6.1), hence one large Gaussian. We could condition it directly, at a cost of $O(T^3)$. Message passing gives the same answer in $O(T)$. Only two facts from P1.7 are needed:

- **Push through a linear map:** if $\mathbf z\sim\mathcal N(\boldsymbol\mu,\mathbf V)$, then $\mathbf A\mathbf z+\mathbf w\sim\mathcal N(\mathbf A\boldsymbol\mu,\;\mathbf A\mathbf V\mathbf A^\top+\mathbf Q)$.
- **Condition a joint Gaussian:** $\mathbb E[\mathbf z\mid\mathbf x]=\boldsymbol\mu_z+\boldsymbol\Sigma_{zx}\boldsymbol\Sigma_{xx}^{-1}(\mathbf x-\boldsymbol\mu_x)$ and $\operatorname{cov}[\mathbf z\mid\mathbf x]=\boldsymbol\Sigma_{zz}-\boldsymbol\Sigma_{zx}\boldsymbol\Sigma_{xx}^{-1}\boldsymbol\Sigma_{xz}$.

#### The Kalman filter, derived

Suppose we know $p(\mathbf z_{t-1}\mid\mathbf x_{1:t-1})=\mathcal N(\boldsymbol\mu_{t-1},\mathbf V_{t-1})$.

**Predict.** Apply the first fact:

$$
p(\mathbf z_t\mid\mathbf x_{1:t-1})=\mathcal N(\mathbf m_t,\mathbf P_t),\qquad\mathbf m_t=\mathbf A\boldsymbol\mu_{t-1},\qquad\mathbf P_t=\mathbf A\mathbf V_{t-1}\mathbf A^\top+\mathbf Q
$$

**Write the joint of state and new observation.** Since $\mathbf x_t=\mathbf C\mathbf z_t+\mathbf v_t$ with $\mathbf v_t$ independent of everything before,

$$
p\left(\begin{matrix}\mathbf z_t\\\mathbf x_t\end{matrix}\;\middle|\;\mathbf x_{1:t-1}\right)=\mathcal N\left(\begin{pmatrix}\mathbf m_t\\\mathbf C\mathbf m_t\end{pmatrix},\begin{pmatrix}\mathbf P_t&\mathbf P_t\mathbf C^\top\\\mathbf C\mathbf P_t&\mathbf S_t\end{pmatrix}\right),\qquad\mathbf S_t=\mathbf C\mathbf P_t\mathbf C^\top+\mathbf R
$$

**Update.** Apply the second fact. That is the whole derivation:

$$
\boxed{\;
\begin{aligned}
\mathbf K_t&=\mathbf P_t\mathbf C^\top\mathbf S_t^{-1}&&\text{(Kalman gain)}\\
\boldsymbol\mu_t&=\mathbf m_t+\mathbf K_t(\mathbf x_t-\mathbf C\mathbf m_t)&&\text{(prediction + gain × surprise)}\\
\mathbf V_t&=\mathbf P_t-\mathbf K_t\mathbf S_t\mathbf K_t^\top=(\mathbf I-\mathbf K_t\mathbf C)\mathbf P_t&&\text{(uncertainty shrinks)}
\end{aligned}
\;}
$$

The difference $\mathbf r_t=\mathbf x_t-\mathbf C\mathbf m_t$ is the **innovation**: the part of the observation that was not expected. And the likelihood comes free, exactly as the $c_t$ of the HMM:

$$
\ln p(\mathbf x_{1:T})=\sum_{t}\ln\mathcal N(\mathbf x_t\mid\mathbf C\mathbf m_t,\mathbf S_t)
$$

> [!TEACHER NOTE]
> Both books multiply two Gaussian densities and then use the matrix inversion lemma several times. Conditioning the joint avoids the lemma altogether. If you want the other form, add precisions: $\mathbf V_t^{-1}=\mathbf P_t^{-1}+\mathbf C^\top\mathbf R^{-1}\mathbf C$. This is the *information filter*. It also gives $\mathbf K_t=\mathbf V_t\mathbf C^\top\mathbf R^{-1}$.

**Reading the gain.** In one dimension with $C=1$,

$$
K_t=\frac{P_t}{P_t+R}
$$

Bad sensor ($R\to\infty$): $K\to0$, ignore the reading. Lively world ($P\gg R$): $K\to1$, believe the reading and forget the past. A world that does not move ($Q=0$) with a vague prior: $K_t=1/t$, and the filter computes the running average. So both extremes of Step 1 come out, and the formula fills in everything between.

> [!MATH]
> **The filter by hand.** A temperature drifts with $Q=1$ per step; the thermometer has variance $R=12$; $A=C=1$. Our belief before the first step is $\mathcal N(10,3)$. We read $14,15,12$.
>
> - *Step 1.* Predict: $m=10$, $P=3+1=4$. Gain $K=\frac4{4+12}=\frac14$. Update: $\mu=10+\frac14(14-10)=11$, $V=(1-\frac14)4=3$.
> - *Step 2.* Predict: $m=11$, $P=4$, $K=\frac14$. Update: $\mu=11+\frac14(15-11)=12$, $V=3$.
> - *Step 3.* Predict: $m=12$, $P=4$. The reading is $12$, no surprise: $\mu=12$, $V=3$.
>
> The variance went $3\to4\to3$: what the world adds, the sensor removes. This is a **steady state**. From then on the filter is the simple rule $\mu\leftarrow\mu+\frac14(x-\mu)$, exponential smoothing, with the optimal rate.

The covariances and gains never look at the data $\mathbf x_t$, so they can be computed before the flight. The recursion for $\mathbf P_t$ is a *Riccati equation*; in one dimension its fixed point solves $V=\frac{(V+Q)R}{V+Q+R}$. This independence is a peculiarity of the linear-Gaussian model, and also a warning: a Kalman filter that has gone badly wrong still reports small error bars.

#### The smoother

After the flight we want $p(\mathbf z_t\mid\mathbf x_{1:T})$. We walk backwards. The Markov property says: *if we knew $\mathbf z_{t+1}$, the later data would tell us nothing more about $\mathbf z_t$*. So condition on $\mathbf z_{t+1}$ first, then average over what we believe about it.

From the filter, the joint of two neighbours given $\mathbf x_{1:t}$ is Gaussian with cross-covariance $\mathbf V_t\mathbf A^\top$. Condition:

$$
\mathbb E[\mathbf z_t\mid\mathbf z_{t+1},\mathbf x_{1:t}]=\boldsymbol\mu_t+\mathbf J_t(\mathbf z_{t+1}-\mathbf m_{t+1}),\qquad\mathbf J_t=\mathbf V_t\mathbf A^\top\mathbf P_{t+1}^{-1},\qquad\operatorname{cov}=\mathbf V_t-\mathbf J_t\mathbf P_{t+1}\mathbf J_t^\top
$$

Now average over $\mathbf z_{t+1}\sim\mathcal N(\hat{\boldsymbol\mu}_{t+1},\hat{\mathbf V}_{t+1})$, the smoothed belief of the next step. The means average; for the covariance use "variance of the mean plus mean of the variance":

$$
\boxed{\;
\hat{\boldsymbol\mu}_t=\boldsymbol\mu_t+\mathbf J_t(\hat{\boldsymbol\mu}_{t+1}-\mathbf m_{t+1}),\qquad
\hat{\mathbf V}_t=\mathbf V_t+\mathbf J_t(\hat{\mathbf V}_{t+1}-\mathbf P_{t+1})\mathbf J_t^\top
\;}
$$

starting from $\hat{\boldsymbol\mu}_T=\boldsymbol\mu_T,\hat{\mathbf V}_T=\mathbf V_T$. These are the **Rauch–Tung–Striebel** (RTS) equations. In words: "Tomorrow turned out differently from what I predicted yesterday, so correct today by a part of the difference." The backward pass needs no data, only the stored filter results.

*Continue the example.* $J=\frac34$. $\hat\mu_3=12$. $\hat\mu_2=12+\frac34(12-12)=12$ with $\hat V_2=3+\frac9{16}(3-4)=2.44$. $\hat\mu_1=11+\frac34(12-11)=11.75$ with $\hat V_1=3+\frac9{16}(2.44-4)=2.12$. The first estimate has moved up, since the later readings show that it was already warm.

Two remarks. In the HMM the best path and the path of best states could differ. Here they agree, because a joint Gaussian has its mode at its mean. So there is no separate Viterbi algorithm. And the smoothed covariance of neighbours, $\operatorname{cov}[\mathbf z_{t+1},\mathbf z_t\mid\mathbf x_{1:T}]=\hat{\mathbf V}_{t+1}\mathbf J_t^\top$, is needed for learning.

#### Learning the parameters

Use EM. The E-step is the smoother; it delivers $\mathbb E[\mathbf z_t]$, $\mathbb E[\mathbf z_t\mathbf z_t^\top]$ and $\mathbb E[\mathbf z_t\mathbf z_{t-1}^\top]$. The M-step is linear regression with expected sufficient statistics: regress $\mathbf z_t$ on $\mathbf z_{t-1}$, and $\mathbf x_t$ on $\mathbf z_t$.

$$
\mathbf A^{\text{new}}=\Big(\sum_{t=2}^T\mathbb E[\mathbf z_t\mathbf z_{t-1}^\top]\Big)\Big(\sum_{t=2}^T\mathbb E[\mathbf z_{t-1}\mathbf z_{t-1}^\top]\Big)^{-1},\qquad
\mathbf C^{\text{new}}=\Big(\sum_{t=1}^T\mathbf x_t\mathbb E[\mathbf z_t]^\top\Big)\Big(\sum_{t=1}^T\mathbb E[\mathbf z_t\mathbf z_t^\top]\Big)^{-1}
$$

and $\mathbf Q,\mathbf R$ are the expected mean squared residuals. Warnings from Murphy:

- If $\mathbf z$ has no fixed meaning, its coordinates are arbitrary (as in factor analysis); you may fix $\mathbf Q=\mathbf I$.
- The eigenvalues of $\mathbf A$ should lie inside the unit circle, or the state explodes.
- EM depends on the start. *Subspace methods* (essentially an SVD of stacked observations) give a good one.

#### One model, many jobs

- **Recursive least squares.** Let the hidden state be the weight vector of a regression, with $\mathbf A=\mathbf I$, $\mathbf Q=\mathbf 0$ and $\mathbf C_t=\boldsymbol\phi_t^\top$. The Kalman filter becomes online Bayesian linear regression. It reaches the exact batch answer in *one* pass, while the LMS rule (P2.2) needs many passes and a learning rate. With $\mathbf Q>0$ the weights may drift: *dynamic* regression.
- **Structural time series.** Stack a level, a slope and seasonal offsets into the state. A sales forecast is then a Kalman prediction. Classical ARMA models can be written this way too.
- **SLAM** (simultaneous localization and mapping). A robot does not know where it is, nor where the landmarks are. State: robot position *and* all landmark positions. Its uncertainty grows while it explores. When it sees an old landmark again, it "closes the loop", and *all* uncertainties shrink, because errors were shared.

Why were they shared? By d-separation: landmarks $L_1$ and $L_2$ are connected through the unknown path of the robot. So the posterior couples all landmarks, and the update costs grow with the square of their number. But look at the same graph again: *given the path*, the landmarks are independent. This observation is worth gold; we collect it in P6.9 (FastSLAM).

#### When the world is not linear

A radar reports distance and angle, and these are not linear in position. A turning car does not follow a matrix. Let

$$
\mathbf z_t=g(\mathbf z_{t-1})+\mathbf w_t,\qquad\mathbf x_t=h(\mathbf z_t)+\mathbf v_t
$$

A Gaussian pushed through a curved function is no longer Gaussian. We keep a Gaussian belief anyway and ask how to choose its mean and variance.

**Extended Kalman filter (EKF): approximate the function.** Replace $g$ and $h$ by their tangents at the current mean, with Jacobians $\mathbf G_t=\partial g/\partial\mathbf z\,|_{\boldsymbol\mu_{t-1}}$ and $\mathbf H_t=\partial h/\partial\mathbf z\,|_{\mathbf m_t}$. Then use the Kalman equations with $\mathbf A\to\mathbf G_t$ and $\mathbf C\to\mathbf H_t$, but compute the *means* with the true functions:

$$
\mathbf m_t=g(\boldsymbol\mu_{t-1}),\quad\mathbf P_t=\mathbf G_t\mathbf V_{t-1}\mathbf G_t^\top+\mathbf Q,\quad\boldsymbol\mu_t=\mathbf m_t+\mathbf K_t(\mathbf x_t-h(\mathbf m_t))
$$

It works if the function is nearly straight *over the width of the belief*. It fails when the belief is wide or the curve is sharp.

**Unscented Kalman filter (UKF): approximate the Gaussian.** "It is easier to approximate a Gaussian than to approximate a function." Choose $2d+1$ **sigma points** that have the right mean and covariance, push each through the true function, and measure mean and covariance of the results:

$$
\mathbf s_0=\boldsymbol\mu,\qquad\mathbf s_{\pm i}=\boldsymbol\mu\pm\big(\sqrt{(d+\lambda)\mathbf V}\big)_{:i},\qquad w_0=\frac{\lambda}{d+\lambda},\qquad w_{\pm i}=\frac1{2(d+\lambda)}
$$

$$
\hat{\boldsymbol\mu}_y=\sum_iw_if(\mathbf s_i),\qquad\hat{\boldsymbol\Sigma}_y=\sum_iw_i\big(f(\mathbf s_i)-\hat{\boldsymbol\mu}_y\big)\big(f(\mathbf s_i)-\hat{\boldsymbol\mu}_y\big)^\top
$$

The square root is a Cholesky factor. (The general version writes $\lambda=\alpha^2(d+\kappa)-d$ and gives $w_0$ an extra $1-\alpha^2+\beta$ in the covariance. With $\alpha=1,\beta=0$ it is the one above.) The UKF uses this *unscented transform* twice per step, once for $g$ and once for $h$. The gain is then $\mathbf K=\boldsymbol\Sigma_{zx}\mathbf S^{-1}$, both estimated from the sigma points. No derivatives are needed, the order of the cost is the same, $O(d^3)$, and the mean is correct to second order.

> [!MATH]
> **EKF against UKF on $y=x^2$.** Let $x\sim\mathcal N(1,0.25)$. The truth: $\mathbb E[y]=1+0.25=1.25$ and $\operatorname{var}[y]=4\mu^2\sigma^2+2\sigma^4=1+0.125=1.125$.
>
> *EKF.* Mean $1^2=1$; slope $2$; variance $2^2\cdot0.25=1$. Both too small, because the tangent does not know that the curve bends upwards.
>
> *UKF* with $d=1,\lambda=2$. Points $1$ and $1\pm\sqrt{3\cdot0.25}=1\pm0.866$, weights $\frac23,\frac16,\frac16$. Images: $1,\;3.482,\;0.018$. Mean $\frac23+\frac{3.482+0.018}6=1.25$. Variance $\frac23(0.0625)+\frac16(4.982)+\frac16(1.518)=1.125$. Both exact, from three function calls.

A more practical example is a radar that knows the range well and the angle badly: range $10\pm0.2$, angle $90^\circ\pm29^\circ$. The true cloud is a banana. Its mean along the beam is $8.83$. The EKF says $10$ with a standard deviation of $0.2$ along the beam; the true standard deviation is $1.57$. The UKF says $8.83$ and $1.67$. Being wrong is forgivable. Being wrong with confidence ruins a filter.

#### Assumed density filtering, and switching models

Both methods are examples of a general pattern, **assumed density filtering** (ADF): *predict, update, project*. Do an exact update, find that the posterior has left your convenient family $\mathcal Q$, and go back to the nearest member:

$$
q_t=\arg\min_{q\in\mathcal Q}\mathrm{KL}(\hat p_t\,\Vert\,q)
$$

For an exponential family this means **moment matching** (P1.8): give $q$ the mean and variance of $\hat p$. The Boyen–Koller algorithm does the same for dynamic Bayesian networks with a product of marginals. P6.8 adds one idea, "go back and reconsider earlier projections", and ADF becomes expectation propagation.

A **switching linear dynamical system** combines this module with the last one: a discrete $s_t$ (engine normal or broken; economy growing or shrinking) selects which matrices are in force. Exact inference explodes: with $K$ regimes the belief is a mixture of $K$ Gaussians after one step, $K^2$ after two, $K^t$ after $t$. The remedies: prune unlikely histories (*multiple hypothesis tracking*); after each step merge the $K^2$ Gaussians into $K$ by moment matching (*Gaussian sum filter*); or sample the discrete history (P6.9). Merging uses

$$
\boldsymbol\mu=\sum_k\pi_k\boldsymbol\mu_k,\qquad\boldsymbol\Sigma=\sum_k\pi_k\big[\boldsymbol\Sigma_k+(\boldsymbol\mu_k-\boldsymbol\mu)(\boldsymbol\mu_k-\boldsymbol\mu)^\top\big]
$$

The same difficulty appears when several aircraft are on the screen and we do not know which blip belongs to which. This is **data association**. The simplest cure is to match blips to predictions with the Hungarian algorithm, $O(N^3)$, and then to run one Kalman filter per aircraft.

### Step 4 — Algorithmic recipe

1. Choose the state so that the *future depends only on it* (position alone is not enough for a moving object: add the velocity).
2. Write $\mathbf A,\mathbf C$ from physics. Set $\mathbf R$ from the sensor's data sheet. Tune $\mathbf Q$, or learn it by EM.
3. Filter forward. Watch the innovations: they should look like white noise with covariance $\mathbf S_t$. If not, the model is wrong.
4. Offline? Add the backward pass. Nonlinear? UKF. Several modes? Particle filter (P6.9).

```python
import numpy as np
np.set_printoptions(precision=3, suppress=True)

def kalman(X, A, C, Q, R, mu, V):
    """(mu, V) is the belief before the first step. Returns (m, P, mu, V) per step."""
    out = []
    for x in X:
        m, P = A @ mu, A @ V @ A.T + Q                    # predict
        S = C @ P @ C.T + R
        K = np.linalg.solve(S, C @ P).T                   # K = P C' S^-1
        mu, V = m + K @ (x - C @ m), P - K @ S @ K.T      # update
        out.append((m, P, mu, V))
    return out

def rts(out, A):
    mu, V = out[-1][2:]; res = [(mu, V)]
    for (m1, P1, *_), (*_, mf, Vf) in zip(out[:0:-1], out[-2::-1]):
        J = np.linalg.solve(P1, A @ Vf).T                 # J = V A' P^-1
        mu, V = mf + J @ (mu - m1), Vf + J @ (V - P1) @ J.T
        res.append((mu, V))
    return res[::-1]

# 1. The hand example
I = np.eye(1)
f = kalman(np.array([[14.], [15.], [12.]]), I, I, 1*I, 12*I, np.array([10.]), 3*I)
print(*[f"{o[2].item():.2f}/{o[3].item():.2f}" for o in f])
# 11.00/3.00 12.00/3.00 12.00/3.00
print(*[f"{m.item():.2f}/{V.item():.2f}" for m, V in rts(f, I)])
# 11.75/2.12 12.00/2.44 12.00/3.00

# 2. Tracking in the plane: only positions are measured
rng = np.random.default_rng(0)
A = np.block([[np.eye(2), np.eye(2)], [np.zeros((2, 2)), np.eye(2)]])
C = np.eye(2, 4); Q = np.diag([.01, .01, .02, .02]); R = 4*np.eye(2)
z, Z = np.array([0, 0, 1, .5]), []
for _ in range(300):
    z = A @ z + rng.multivariate_normal(np.zeros(4), Q); Z.append(z)
Z = np.array(Z); X = Z[:, :2] + 2*rng.normal(size=(300, 2))
f = kalman(X, A, C, Q, R, np.zeros(4), 100*np.eye(4)); s = rts(f, A)
F = np.array([o[2] for o in f]); S = np.array([o[0] for o in s])
rmse = lambda E: np.sqrt((E**2).sum(1).mean()).round(2)
print(rmse(X - Z[:, :2]), rmse((F - Z)[:, :2]), rmse((S - Z)[:, :2]))   # 2.92 1.5 0.88
print(rmse((F - Z)[:, 2:]))
# 0.52 (velocity, never measured)

# 3. The unscented transform
def unscented(f, mu, V, lam=2.0):
    d = len(mu); L = np.linalg.cholesky((d + lam)*V)
    pts = np.vstack([mu, mu + L.T, mu - L.T])
    w = np.r_[lam, np.full(2*d, .5)]/(d + lam)
    Y = np.array([f(p) for p in pts]); m = w @ Y
    return m, (w[:, None]*(Y - m)).T @ (Y - m)

print(*unscented(lambda x: x**2, np.array([1.]), np.array([[.25]])))    # [1.25] [[1.125]]
polar = lambda s: np.array([s[0]*np.cos(s[1]), s[0]*np.sin(s[1])])
m, V = unscented(polar, np.array([10., np.pi/2]), np.diag([.04, .25]), lam=1.0)
print(m, np.sqrt(np.diag(V)))
# [0.    8.826] [4.398 1.672]
P = rng.multivariate_normal([10., np.pi/2], np.diag([.04, .25]), 10**6)
print((P[:, 0]*np.sin(P[:, 1])).mean().round(2), (P[:, 0]*np.sin(P[:, 1])).std().round(2))
# 8.83 1.58
```

The filter halves the error of the raw radar, and the smoother halves it almost again.

### Step 5 — Cross-book synthesis

| Topic | Bishop §13.3 | Murphy Ch. 18 |
|---|---|---|
| Entry point | "how should I average a changing quantity?" | tracking, SLAM, regression, time series |
| Filter | from the chain's $\alpha$ recursion, Gaussian integrals | Bayes' rule for Gaussians |
| Smoother | from $\alpha\beta$, "after some manipulation" | conditioning on $\mathbf z_{t+1}$, fully derived |
| Learning | EM complete with M-step | identifiability, stability, subspace methods |
| Nonlinear models | mentions the EKF; particle filters | EKF, UKF, ADF, switching models |
| Unique contribution | the unity with HMMs and factor analysis | the breadth of applications |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Choosing $\mathbf Q$ too small.** The filter becomes sure of itself, the gain goes to zero, and it stops listening while the target flies away. This is called *divergence*. Too large a $\mathbf Q$ is only noisy; too small is fatal.
> 2. **Numerical loss of symmetry or positivity** in $(\mathbf I-\mathbf K\mathbf C)\mathbf P$. Use the symmetric form $\mathbf P-\mathbf K\mathbf S\mathbf K^\top$, or a square-root filter that updates the Cholesky factor.
> 3. **Outliers.** A Gaussian sensor model believes every reading in proportion to its size. One wild value drags the state. Reject innovations that are too large relative to $\mathbf S_t$, or use heavy tails and a particle filter.
> 4. **Missing observations are not a problem.** Predict, and skip the update.

Now test yourself.

> [!CHECKPOINT]
>
> 1. In the hand example, what would the steady gain be for a perfect thermometer? *($R\to0$ gives $K=1$.)*
> 2. Why is the smoothed variance never larger than the filtered one? *(It conditions on more data, and for Gaussians the posterior covariance cannot grow with data.)*
> 3. What is a Kalman filter with $\mathbf A=\mathbf I,\ \mathbf Q=\mathbf 0$? *(Bayesian estimation of a constant: the posterior precision grows by $\mathbf C^\top\mathbf R^{-1}\mathbf C$ at each step.)*
> 4. Two landmarks are far apart and were never seen at the same time. Why are their estimates correlated? *(Both were measured relative to the robot's uncertain path; an error in the path moves both.)*

---

## P6.6 — Learning Undirected & Discriminative Structured Models

### Step 1 — Intuition

Fitting a Bayesian network with complete data is bookkeeping: count, divide, done. Fitting an undirected model is not, and the culprit is $Z$. Raise one weight, and *every* probability changes, because the total must stay one.

Think of learning as a tug of war. The data pull the weights so that observed patterns become more probable. The model pulls back at the patterns it believes in itself. Learning stops when both pull with the same force, that is, when the model "dreams" the same statistics that the world shows.

The second half of the module asks a different question. If we always *see* the sentence and only want its *tags*, why model the sentence at all? Condition on it. That is the step from naive Bayes to logistic regression (Part 2), taken for whole structures at once.

### Step 2 — Visual mental model

Three ways to model a sequence of labels $y$ with observations $x$:

```
    HMM (generative)        MEMM (locally normalized)     CRF (globally normalized)

    y₁ ──▶ y₂ ──▶ y₃        y₁ ──▶ y₂ ──▶ y₃              y₁ ─── y₂ ─── y₃
    │      │      │         ▲      ▲      ▲               │      │      │
    ▼      ▼      ▼         │      │      │               │      │      │
    x₁     x₂     x₃        x₁     x₂     x₃              x₁     x₂     x₃

    models x as well        each step sums to 1           one Z(x) for the whole
    x₃ informs y₁           x₃ is silent about y₁         sequence; x₃ informs y₁
```

Look at the middle picture with the eyes of P6.1: $x_3\to y_3\leftarrow y_2$ is an unobserved collider. It blocks. Late evidence cannot reach early labels.

### Step 3 — Full development

#### The gradient: data minus model

Take a log-linear MRF $p(\mathbf y\mid\boldsymbol\theta)=\frac1{Z(\boldsymbol\theta)}\exp\big(\sum_c\boldsymbol\theta_c^\top\boldsymbol\phi_c(\mathbf y)\big)$. The mean log-likelihood is $\ell(\boldsymbol\theta)=\frac1N\sum_i\sum_c\boldsymbol\theta_c^\top\boldsymbol\phi_c(\mathbf y_i)-\ln Z(\boldsymbol\theta)$. And

$$
\frac{\partial\ln Z}{\partial\boldsymbol\theta_c}=\frac1Z\sum_{\mathbf y}\boldsymbol\phi_c(\mathbf y)\,e^{\sum_{c'}\boldsymbol\theta_{c'}^\top\boldsymbol\phi_{c'}(\mathbf y)}=\sum_{\mathbf y}p(\mathbf y\mid\boldsymbol\theta)\,\boldsymbol\phi_c(\mathbf y)
$$

so

$$
\boxed{\;\frac{\partial\ell}{\partial\boldsymbol\theta_c}=\mathbb E_{\text{data}}[\boldsymbol\phi_c(\mathbf y)]-\mathbb E_{\text{model}}[\boldsymbol\phi_c(\mathbf y)]\;}
$$

The first is called the *clamped* term, the second the *free* term. The Hessian of $\ell$ is $-\operatorname{cov}_{\text{model}}[\boldsymbol\phi]$, which is negative semidefinite. So $\ell$ is concave: no local maxima. At the maximum the two expectations agree (**moment matching**, as for every exponential family in P1.8).

The catch: the free term is an *inference* problem, and it must be solved again at every gradient step.

With hidden variables $\mathbf h$, the clamped term also becomes an expectation, and concavity is lost:

$$
\frac{\partial\ell}{\partial\boldsymbol\theta_c}=\frac1N\sum_i\Big(\mathbb E[\boldsymbol\phi_c(\mathbf y_i,\mathbf h)\mid\mathbf y_i]-\mathbb E[\boldsymbol\phi_c(\mathbf y,\mathbf h)]\Big)
$$

#### Four ways around the free term

**1. Exact**, if the treewidth is small: the junction tree of P6.3 delivers it.

**2. Pseudo-likelihood.** Replace the joint by the product of full conditionals:

$$
\ell_{\mathrm{PL}}(\boldsymbol\theta)=\frac1N\sum_i\sum_{d}\ln p(y_{id}\mid\mathbf y_{i,-d},\boldsymbol\theta)
$$

$Z$ cancels in each factor; only one small sum over the states of one node remains. For an Ising model this is a set of logistic regressions, each spin predicted from its neighbours, with shared weights. It is consistent: with infinite data from the model it finds the true parameters. Its weakness: every node is told the truth about its neighbours. If two neighbours predict each other perfectly, the model learns to rely on that and neglects the local evidence, which is all it has at test time.

**3. Stochastic maximum likelihood.** Estimate the free term by a few MCMC samples (P6.10). Do not restart the sampler at every step: the parameters have moved only a little, so the old samples are nearly right. Continue from them. This is also called *persistent contrastive divergence* (Part 11).

**4. Iterative proportional fitting (IPF).** If every potential is a full table, go round the cliques and *force* each marginal to be right:

$$
\boxed{\;\psi_c(\mathbf y_c)\;\leftarrow\;\psi_c(\mathbf y_c)\cdot\frac{p_{\text{data}}(\mathbf y_c)}{p_{\text{model}}(\mathbf y_c)}\;}
$$

*Why it works:* multiply the whole joint by this ratio and sum out everything but $\mathbf y_c$. The new marginal is $p_{\text{model}}(\mathbf y_c)\cdot\frac{p_{\text{data}}(\mathbf y_c)}{p_{\text{model}}(\mathbf y_c)}=p_{\text{data}}(\mathbf y_c)$. Repairing one clique disturbs the others a little, so repeat. It is coordinate ascent on a concave function, and it converges to the maximum.

*Example.* Of 52 men, 43 are right-handed; of 48 women, 44 are. Fit a model *without* the edge between sex and handedness. Only the margins must match: $(0.52,0.48)$ and $(87,13)$. The fitted table is their outer product, $\begin{pmatrix}45.24&6.76\\41.76&6.24\end{pmatrix}$, reached in one round.

> [!KEY]
> **For chordal graphs no iteration is needed.** From P6.3, $p(\mathbf y)=\prod_{\text{cliques}}p(\mathbf y_c)/\prod_{\text{separators}}p(\mathbf y_s)$. Insert the empirical marginals and you have the maximum likelihood estimate. Do not forget the separators: the clique marginals alone count them twice.

#### Conditional random fields

A **CRF** is an MRF over $\mathbf y$ whose potentials may look at all of $\mathbf x$:

$$
\boxed{\;p(\mathbf y\mid\mathbf x,\mathbf w)=\frac1{Z(\mathbf x,\mathbf w)}\exp\Big(\sum_c\mathbf w_c^\top\boldsymbol\phi_c(\mathbf x,\mathbf y_c)\Big)\;}
$$

With a single $y$ this is softmax regression. So a CRF is logistic regression for structured outputs, and it inherits the trade-off of P2: it does not waste effort on modelling $\mathbf x$, and features may overlap and look anywhere ("the word ends in *-ing*", "the next word is *of*", "there is an edge in the image between these two pixels, so do not smooth here"). In exchange it needs labelled data and cannot generate $\mathbf x$.

The **linear-chain CRF** has node scores $u_t(k)=\mathbf w_k^\top\mathbf f_t(\mathbf x)$ and edge scores $W_{jk}$. Everything from P6.4 carries over, with $e^{u_t(k)}$ in place of the emission and $e^{W_{jk}}$ in place of the transition: forward–backward gives the marginals and $Z(\mathbf x)$, Viterbi the best labelling. The gradient is again data minus model, now for each sentence:

$$
\frac{\partial\ell}{\partial W_{jk}}=\sum_t\Big(\mathbb I[y_t=j,y_{t+1}=k]-p(y_t=j,y_{t+1}=k\mid\mathbf x)\Big)
$$

$$
\frac{\partial\ell}{\partial\mathbf w_k}=\sum_t\big(\mathbb I[y_t=k]-p(y_t=k\mid\mathbf x)\big)\mathbf f_t(\mathbf x)
$$

This costs one forward–backward pass per sentence per step, since $Z(\mathbf x)$ depends on the sentence. An MRF needs one inference per step in total. The objective is still concave. Add an $\ell_2$ penalty.

Uses: noun-phrase chunking and named entities (labels *Begin*, *Inside*, *Outside*), handwriting, protein side chains, depth from stereo images. When the graph is a chain, all is exact. When we add long-range links, for example "the same word should get the same tag everywhere" (*skip-chain* CRF), or work on a pixel grid, we need the approximations of P6.8. A neural network with a CRF on top is still a standard architecture for tagging (Part 10).

#### The label-bias problem

Why not simply chain logistic regressions, $p(\mathbf y\mid\mathbf x)=\prod_tp(y_t\mid y_{t-1},\mathbf x)$? This is the **maximum-entropy Markov model** (MEMM). It is cheap to train. And it has a hidden defect.

> [!MATH]
> **"rib" and "rob".** (The example of Lafferty, McCallum and Pereira, with numbers.) Two state paths read three letters: path $R_1\!-\!I\!-\!B_1$ for *rib* and $R_2\!-\!O\!-\!B_2$ for *rob*. In training, *rib* occurs three times and *rob* once.
>
> *MEMM.* After the letter *r* the first step gives $p(R_1)=0.75$, $p(R_2)=0.25$. State $R_1$ has only *one* successor. Since the outgoing probabilities must sum to one, $p(I\mid R_1,\text{letter})=1$ **whatever the letter is**. The same holds everywhere after. So for the input *rob*:
>
> $$p(\text{path }rib\mid\text{“rob”})=0.75\cdot1\cdot1=0.75$$
>
> The model reads an *o*, and does not care.
>
> *CRF.* Factors need not sum to one. Give a bonus $e^\beta$ when a state meets its own letter. For *rob* the middle letter favours path 2:
>
> $$p(\text{path }rob\mid\text{“rob”})=\frac{1\cdot e^{\beta}}{1\cdot e^{\beta}+3}\;\xrightarrow{\;\beta=3\;}\;\frac{20.1}{23.1}=0.87$$

The general statement: *in a locally normalized model a state must pass on all the mass it receives, so states with few successors ignore their observations.* A globally normalized model lets a path *lose* mass. The same thing seen from the graph: in "banks … fishing", the late word cannot revise the early tag, because of the collider in Step 2.

The price of the cure: you get no valid distribution until the whole sequence has been read. For online use, prefer a directed model.

#### Structural SVMs

At test time we only decode: $\hat{\mathbf y}=\arg\max_{\mathbf y}\mathbf w^\top\boldsymbol\phi(\mathbf x,\mathbf y)$. If decoding is easy but marginals are hard (graph cuts in P6.8 are the prime example), can we train with decoding alone? Yes, by extending the multiclass SVM (P3.5) to exponentially many classes.

Ask that the true output beat every other output, and that it beat *very wrong* outputs by *more*:

$$
\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y_i)\;\ge\;\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y)+L(\mathbf y_i,\mathbf y)-\xi_i\qquad\text{for all }\mathbf y
$$

$L$ is the task loss, for example the number of wrong labels. This is **margin rescaling**. (*Slack rescaling* divides $\xi_i$ by the loss instead.) The smallest possible slack is the largest violation, so

$$
\boxed{\;\min_{\mathbf w}\;\frac12\lVert\mathbf w\rVert^2+C\sum_i\Big(\underbrace{\max_{\mathbf y}\big[L(\mathbf y_i,\mathbf y)+\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y)\big]}_{\text{loss-augmented decoding}}-\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y_i)\Big)\;}
$$

A maximum of linear functions is convex. And each bracket is an *upper bound on the training loss*: put $\mathbf y=\hat{\mathbf y}_i$ into the maximum, and use $\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\hat{\mathbf y}_i)\ge\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y_i)$.

*Example.* The true labelling scores $5.0$. A rival with one wrong label scores $4.5$, another with three wrong labels scores $3.0$. The decoder is right. But loss-augmented values are $5.0,\ 5.5,\ 6.0$. The *third* is the most violated constraint, with hinge loss $6.0-5.0=1.0$: a badly wrong answer should be further away than that.

> [!TEACHER NOTE]
> **CRF and structural SVM are the same formula with a soft and a hard maximum.** The CRF minimizes $\ln\sum_{\mathbf y}e^{\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y)}-\mathbf w^\top\boldsymbol\phi(\mathbf x_i,\mathbf y_i)$. Replace the log-sum-exp by a max and add the loss, and you have the SVM. Murphy derives this as a bound on the expected loss. The CRF needs sum-product and gives probabilities; the SVM needs max-product and knows your loss function.

**Training it.** Two methods, both built around one routine, the *loss-augmented decoder*.

- *Subgradient descent.* With $\tilde{\mathbf y}_i$ the maximizer: $\mathbf w\leftarrow\mathbf w-\eta\big[\lambda\mathbf w+\boldsymbol\phi(\mathbf x_i,\tilde{\mathbf y}_i)-\boldsymbol\phi(\mathbf x_i,\mathbf y_i)\big]$. Drop the loss, the penalty and the step size, and you have Collins' **structured perceptron**: decode, and if wrong, add the features of the truth and subtract those of the guess. Average the weights over time.
- *Cutting planes.* There are $N\lvert\mathcal Y\rvert$ constraints, exponentially many, but few of them matter. Start with none. Repeat: solve the small quadratic program; for each example find the most violated constraint; add it if the violation exceeds the slack by more than $\epsilon$. A polynomial number of rounds suffices.

If the loss is a sum over positions (Hamming loss), loss-augmented decoding is ordinary Viterbi: add $1$ to the score of every wrong label at every position.

With hidden variables (the position of an object in an image, the alignment of a translation) the objective becomes a *difference* of convex functions. The **concave–convex procedure** fills in the best hidden values, solves the convex problem, and repeats: a hard-EM for SVMs.

### Step 4 — Algorithmic recipe

1. Labels interact, inputs are always observed, labelled data exist? Use a CRF. Need the probabilities? Train by likelihood. Have a special loss, or only a fast decoder? Structural SVM.
2. Write *one* inference routine and check the gradient numerically.
3. Start from the independent classifier ($\mathbf W=\mathbf 0$). It is the baseline to beat.

```python
import numpy as np

def logsumexp(a, axis):
    m = a.max(axis=axis, keepdims=True)
    return (m + np.log(np.exp(a - m).sum(axis=axis, keepdims=True))).squeeze(axis)

def marginals(U, W):
    """U[t, k]: node scores, W[j, k]: edge scores.
    Returns log Z, node marginals and summed edge marginals."""
    T, K = U.shape
    a, b = U.copy(), np.zeros((T, K))
    for t in range(1, T): a[t] += logsumexp(a[t-1][:, None] + W, 0)
    for t in range(T-2, -1, -1): b[t] = logsumexp(W + U[t+1] + b[t+1], 1)
    logZ = logsumexp(a[-1], 0)
    edge = sum(np.exp(a[t][:, None] + W + U[t+1] + b[t+1] - logZ) for t in range(T-1))
    return logZ, np.exp(a + b - logZ), edge

def viterbi(U, W):
    d, back = U[0], []
    for u in U[1:]:
        s = d[:, None] + W; back.append(s.argmax(0)); d = s.max(0) + u
    y = [d.argmax()]
    for bp in back[::-1]: y.append(bp[y[-1]])
    return np.array(y[::-1])

K, D = 3, 4
# the features phi(x, y) of one labelled chain
def counts(X, y):
    N, E = np.zeros((D, K)), np.zeros((K, K))
    for x, k in zip(X, y): N[:, k] += x
    np.add.at(E, (y[:-1], y[1:]), 1)
    return N, E

rng = np.random.default_rng(2)                     # sticky labels, noisy inputs
P = np.full((K, K), .1) + .7*np.eye(K); M = rng.normal(size=(K, D-1))
def sample(T=20):
    y = [rng.integers(K)]
    for _ in range(T-1): y.append(rng.choice(K, p=P[y[-1]]))
    return np.c_[M[y] + rng.normal(size=(T, D-1)), np.ones(T)], np.array(y)
train, test = [sample() for _ in range(60)], [sample() for _ in range(200)]

def fit(kind, epochs=20, lam=1e-3):
    V, W, k = np.zeros((D, K)), np.zeros((K, K)), 0
    for _ in range(epochs):
        for i in rng.permutation(len(train)):
            X, y = train[i]; U = X @ V; N, E = counts(X, y); k += 1
            if kind == "ssvm":                     # features of the loss-augmented decoding
                N2, E2 = counts(X, viterbi(U + (np.arange(K) != y[:, None]), W))
            else:                                  # expected features under the model
                _, g, E2 = marginals(U, W); N2 = X.T @ g
            eta = .05/np.sqrt(1 + k/60)
            V += eta*(N - N2 - lam*V)              # data minus model
            if kind != "independent": W += eta*(E - E2 - lam*W)
    return V, W

for kind in ("independent", "crf", "ssvm"):
    V, W = fit(kind)
    print(kind, np.mean([(viterbi(X @ V, W) == y).mean() for X, y in test]).round(3))
# independent 0.784 | crf 0.863 | ssvm 0.85

# Iterative proportional fitting: all pairwise margins of a triangle
p = rng.random((2, 2, 2)); p /= p.sum(); q = np.ones((2, 2, 2))/8
for _ in range(30):
    for ax in range(3):                            # summing out one axis leaves one edge
        q = q*p.sum(ax, keepdims=True)/q.sum(ax, keepdims=True)
print(all(np.allclose(p.sum(a), q.sum(a)) for a in range(3)), np.allclose(p, q))
# True False
```

IPF matches all three edges and still differs from $p$, because $p$ contains a genuine three-way interaction that pairwise factors cannot express. Among all distributions with these margins, $q$ is the one with the largest entropy.

### Step 5 — Cross-book synthesis

| Topic | Murphy §19.5–19.7 | Bishop | Goodfellow |
|---|---|---|---|
| MRF gradient | clamped minus free | only in passing (§8.3) | Ch. 18, *positive and negative phase* (our Part 11) |
| Cheap estimators | pseudo-likelihood, stochastic ML, IPF | — | the same family, plus score matching (Part 11) |
| CRF, label bias | **the main source** | — | mentions conditional models |
| Structural SVM | probabilistic view, cutting planes | multiclass SVM only | — |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Wrong sign.** "Data minus model" is the direction of *ascent*. With the opposite sign the model learns to hate the data.
> 2. **Comparing unnormalized scores between sentences.** $\mathbf w^\top\boldsymbol\phi$ ranks labellings of *one* input. Between inputs, subtract $\ln Z(\mathbf x)$.
> 3. **Forgetting the loss in the decoder** during SVM training, or leaving it in at test time.
> 4. **Trusting pseudo-likelihood at test time** when neighbours are strongly coupled and unobserved.

Now test yourself.

> [!CHECKPOINT]
>
> 1. Why is an MRF with complete data harder to fit than a Bayesian network with complete data? *(The parameters are coupled through $Z$; in a Bayesian network each table is normalized alone.)*
> 2. What does a CRF become if $\mathbf W=\mathbf 0$? *(Independent softmax regressions, one per position.)*
> 3. With 0–1 loss, $L=1$ for every wrong labelling. Which labelling can be the most violated? *(The best-scoring wrong one: either the decoder's answer, or the second best if the decoder is right.)*
> 4. Why can an MEMM not repair an early mistake when later evidence arrives? *(The unobserved collider at $y_t$ blocks the path from $x_t$ to $y_{t-1}$.)*

---

## P6.7 — Variational Inference

### Step 1 — Intuition

You need the true posterior, and you cannot have it: normalizing it means an impossible integral. So change the question. Instead of *computing* the posterior, *search* for its best imitation inside a family of distributions that you can handle. An integral has become an optimization problem, and optimization is what we are good at.

Imagine an artist who may work only with straight strokes and has to draw a cloud. The result will not be the cloud. But "best drawing with straight strokes" is a well-posed task with a computable score. That score is the ELBO, and you already know it from the EM algorithm.

### Step 2 — Visual mental model

```
      ln p(x)  ─────────────────────────────────  fixed: the data are what they are
                        ▲
                        │  KL( q ‖ posterior )     the gap: how bad the imitation is
                        ▼
      L(q)     ═════════════════════════════════  the ELBO: we push this up
```

Since the ceiling is fixed, *raising the bound* and *closing the gap* are the same act.

![Forward vs Reverse KL Asymmetry](figures/fig02_kl_divergence_asymmetry.png)

*The same target, two kinds of best fit. $\mathrm{KL}(p\,\Vert\,q)$ makes $q$ cover everything; $\mathrm{KL}(q\,\Vert\,p)$ makes $q$ choose one mode. We met this figure in Part 1. Here it decides how our algorithms fail.*

### Step 3 — Full development

#### The bound

Let $\mathbf z$ collect *all* unknowns, latent variables and parameters alike. From P5.3,

$$
\boxed{\;\ln p(\mathbf x)=\underbrace{\mathbb E_q\!\left[\ln\frac{p(\mathbf x,\mathbf z)}{q(\mathbf z)}\right]}_{\mathcal L(q)}+\mathrm{KL}\big(q(\mathbf z)\,\Vert\,p(\mathbf z\mid\mathbf x)\big)\;}
$$

$\mathcal L$ needs only the *joint* $p(\mathbf x,\mathbf z)$, which we can evaluate, and never the posterior. Three ways to read it:

- $\mathcal L=\mathbb E_q[\ln p(\mathbf x,\mathbf z)]+\mathbb H[q]$: be where the joint is large, but stay spread out.
- $\mathcal L=\mathbb E_q[\ln p(\mathbf x\mid\mathbf z)]-\mathrm{KL}(q(\mathbf z)\,\Vert\,p(\mathbf z))$: explain the data, but stay near the prior. (This is the form used in variational autoencoders, Part 11.)
- $-\mathcal L$ is expected energy minus entropy: the *variational free energy* of physics.

EM is the special case in which $q$ is unrestricted. Now we restrict it. There is no overfitting danger in making $q$ richer: a richer $q$ only imitates the same posterior better.

#### Forward or reverse KL?

$$
\underbrace{\mathrm{KL}(p\,\Vert\,q)=\mathbb E_p\Big[\ln\frac pq\Big]}_{\text{forward, moment projection}}\qquad\qquad
\underbrace{\mathrm{KL}(q\,\Vert\,p)=\mathbb E_q\Big[\ln\frac qp\Big]}_{\text{reverse, information projection}}
$$

*Forward.* If $p>0$ somewhere and $q\to0$ there, the penalty is infinite. So $q$ must avoid zeros: **zero-avoiding**, mass-covering, too wide.

*Reverse.* If $p\to0$ somewhere and $q>0$ there, the penalty is infinite. So $q$ must be zero where $p$ is: **zero-forcing**, mode-seeking, too narrow.

We use the reverse form, and the reason is practical: its expectations are under $q$, which we chose to be easy. For a posterior with several equivalent modes (label switching) it is also the wiser choice, since the average of two good solutions is usually a bad one.

> [!MATH]
> **Exit test 2: why a factorized $q$ underestimates variance.** Let $p(\mathbf z)=\mathcal N(\boldsymbol\mu,\boldsymbol\Lambda^{-1})$ in two dimensions and $q=q_1(z_1)q_2(z_2)$.
>
> *Reverse KL.* The rule derived below gives $q_j=\mathcal N(\mu_j,\Lambda_{jj}^{-1})$. *Forward KL.* The best factorized $q$ is the product of the true marginals, $q_j=\mathcal N(\mu_j,\Sigma_{jj})$. For correlation $\rho$,
>
> $$\frac1{\Lambda_{11}}=\Sigma_{11}(1-\rho^2)=\operatorname{var}[z_1\mid z_2]\;\le\;\operatorname{var}[z_1]=\Sigma_{11}$$
>
> The factorized $q_1$ gets the *conditional* variance and not the marginal one. It is told: "$z_2$ is an independent thing"; so all uncertainty about $z_1$ that comes *through* $z_2$ is lost. With $\rho=0.9$ the variance is $0.19$ instead of $1$. The means are exact.
>
> The general reason: $q$ pays for every place where $q$ is large and $p$ is small. A wide axis-parallel ellipse would stick out of a tilted narrow one. So $q$ shrinks until it fits inside.

This is a tendency and not a theorem for every model, but expect it: *mean-field error bars are too small.*

#### Mean field

Assume only that $q$ factorizes into groups:

$$
q(\mathbf z)=\prod_{j=1}^Mq_j(\mathbf z_j)
$$

No functional form is assumed for the factors. Now maximize $\mathcal L$ over *one* of them, with the others fixed.

> [!MATH]
> **Derivation of the coordinate update.** Insert the product and collect what depends on $q_j$:
>
> $$\mathcal L=\int q_j\Big(\int\ln p(\mathbf x,\mathbf z)\prod_{i\ne j}q_i\,d\mathbf z_i\Big)d\mathbf z_j-\int q_j\ln q_j\,d\mathbf z_j+\text{const}$$
>
> The entropy of a product is the sum of the entropies, so those of the others are constants. Name the inner bracket $\mathbb E_{i\ne j}[\ln p(\mathbf x,\mathbf z)]=:\ln\tilde p_j(\mathbf z_j)+\text{const}$, with $\tilde p_j$ normalized. Then
>
> $$\mathcal L=\int q_j\ln\frac{\tilde p_j}{q_j}\,d\mathbf z_j+\text{const}=-\mathrm{KL}(q_j\,\Vert\,\tilde p_j)+\text{const}$$
>
> which is largest exactly at $q_j=\tilde p_j$. ∎

$$
\boxed{\;\ln q_j^*(\mathbf z_j)=\mathbb E_{i\neq j}\big[\ln p(\mathbf x,\mathbf z)\big]+\text{const}\;}
$$

In words: *write down the log joint, average over everything else, and read off which distribution in $\mathbf z_j$ you see.* Cycle through the factors. Each step raises $\mathcal L$ (which is concave in each $q_j$), so the algorithm, **coordinate-ascent variational inference** (CAVI), converges to a local maximum.

Only factors in the *Markov blanket* of $\mathbf z_j$ matter; the rest is constant. Compare Gibbs sampling (P6.10): the same local computation, but Gibbs sends *samples* to its neighbours, and mean field sends *averages*. The scheme can be automated for all models built from conjugate exponential families (*variational message passing*).

*Check it on the Gaussian.* Keep the terms with $z_1$ in $-\frac12(\mathbf z-\boldsymbol\mu)^\top\boldsymbol\Lambda(\mathbf z-\boldsymbol\mu)$, average over $z_2$:

$$
\ln q_1^*=-\tfrac12\Lambda_{11}(z_1-\mu_1)^2-\Lambda_{12}(z_1-\mu_1)\big(\mathbb E[z_2]-\mu_2\big)+\text{const}
$$

A quadratic, so a Gaussian (nobody assumed it), with precision $\Lambda_{11}$ and mean $m_1=\mu_1-\Lambda_{11}^{-1}\Lambda_{12}(m_2-\mu_2)$. Iterating shrinks the error by $\rho^2$ per cycle: with $\rho=0.9$ and start $(2,-1)$ the first mean goes $-0.9,\,-0.73,\,-0.59,\dots\to0$. *Strong correlation makes mean field both wrong and slow.*

#### Example 1: the Ising model

With $\ln p(\mathbf x)=\sum_{i\sim j}J_{ij}x_ix_j+\sum_ih_ix_i$, the terms with $x_i$ are $x_i(\sum_jJ_{ij}x_j+h_i)$. Average the neighbours, and normalize over $x_i=\pm1$:

$$
\mu_i=\tanh\Big(\sum_{j\sim i}J_{ij}\mu_j+h_i\Big)
$$

Each spin feels the *mean field* of its neighbours. Here the name comes from. (Update one spin at a time or damp the updates; parallel updates on a grid may flicker like a chessboard.)

*How wrong can it be?* Take $h=0$. By symmetry the truth is $\mathbb E[x_i]=0$ always. The equation $\mu=\tanh(dJ\mu)$, with $d$ neighbours, has the single solution $0$ if $dJ\le1$, and two more, $\pm m$, if $dJ>1$. Then mean field picks a side: *symmetry breaking*, the mode-seeking of the reverse KL. On the square grid it announces a phase transition at $J=\frac14$; the truth is $0.441$. And neighbours are independent under $q$ by construction, whatever the data say.

#### Structured mean field

Do not break what you can handle. In the factorial HMM of P6.4 keep each *chain* intact, and factorize only *between* chains: $q=\prod_mq_m(\mathbf z_{1:T}^{(m)})$. The update rule holds for groups. Each chain sees the averages of the others as a corrected observation, and forward–backward does the rest: $O(TMK^2)$ per sweep instead of $O(TMK^{M+1})$, and all correlations in time are kept.

#### Variational Bayes: parameters are unknowns too

**Example 2: a Gaussian with unknown mean and precision.** Data $x_1,\dots,x_N$, flat prior on $\mu$, $p(\tau)\propto1/\tau$. The exact posterior couples $\mu$ and $\tau$ (if the precision is low, the mean is uncertain). We pretend that it does not: $q(\mu)\,q(\tau)$.

The log joint is $\frac N2\ln\tau-\frac\tau2\sum_n(x_n-\mu)^2-\ln\tau+\text{const}$. Average over $\tau$, look at $\mu$: a quadratic, so a Gaussian. Average over $\mu$, look at $\tau$: $\ln\tau$ and $\tau$, so a gamma:

$$
q(\mu)=\mathcal N\Big(\bar x,\;\frac1{N\,\mathbb E[\tau]}\Big),\qquad
q(\tau)=\mathrm{Gam}\Big(\frac N2,\;\frac12\Big[\sum_n(x_n-\bar x)^2+N\operatorname{var}_q[\mu]\Big]\Big)
$$

Each needs a moment of the other. Here we can solve the loop by hand. Put $u=1/\mathbb E[\tau]$. Then $u=\frac1N\big[\sum_n(x_n-\bar x)^2+u\big]$, so

$$
\frac1{\mathbb E[\tau]}=\frac1{N-1}\sum_n(x_n-\bar x)^2=s^2
$$

The *unbiased* variance estimate appears by itself, because the uncertainty of $\mu$ has been counted.

> [!MATH]
> **Numbers.** Data $4,5,5,6,10$: $\bar x=6$, sum of squares $22$, $s^2=5.5$. Variational: $\operatorname{var}_q[\mu]=\frac{5.5}5=1.1$. Exact: $\mu$ has a Student distribution with $4$ degrees of freedom and scale$^2$ $1.1$, so its variance is $1.1\cdot\frac42=2.2$. The mean is right, and the variance is *half* of the truth. For large $N$ the difference vanishes.

**Example 3: Bayesian linear regression with unknown prior precision.** For $p(\mathbf w\mid\alpha)=\mathcal N(\mathbf 0,\alpha^{-1}\mathbf I)$, $p(\alpha)=\mathrm{Gam}(a_0,b_0)$ and known noise precision $\beta$, take $q(\mathbf w)q(\alpha)$. The same procedure gives

$$
q(\mathbf w)=\mathcal N(\mathbf m,\mathbf S),\quad\mathbf S^{-1}=\mathbb E[\alpha]\mathbf I+\beta\boldsymbol\Phi^\top\boldsymbol\Phi,\quad\mathbf m=\beta\mathbf S\boldsymbol\Phi^\top\mathbf t,\qquad
\mathbb E[\alpha]=\frac{a_0+M/2}{b_0+\frac12(\mathbf m^\top\mathbf m+\operatorname{tr}\mathbf S)}
$$

This is ridge regression that sets its own penalty. For $a_0=b_0=0$ it coincides with the EM version of the evidence procedure of Part 2. With one $\alpha_j$ per weight it performs automatic relevance determination.

**Example 4: the Bayesian mixture of Gaussians.** Unknown: assignments $\mathbf Z$, weights $\boldsymbol\pi\sim\mathrm{Dir}(\alpha_0)$, means and precisions with Gaussian–Wishart priors $\mathcal N(\boldsymbol\mu_k\mid\mathbf m_0,(\beta_0\boldsymbol\Lambda_k)^{-1})\,\mathcal W(\boldsymbol\Lambda_k\mid\mathbf W_0,\nu_0)$. One assumption: $q(\mathbf Z)\,q(\boldsymbol\pi,\boldsymbol\mu,\boldsymbol\Lambda)$. All further factorizations *follow* from d-separation in the model (*induced* factorizations). This is **variational Bayes EM** (VBEM).

*Variational M-step.* With $N_k=\sum_nr_{nk}$ and weighted means $\bar{\mathbf x}_k$ and covariances $\mathbf S_k$ exactly as in EM, "prior plus counts":

$$
\begin{aligned}
\alpha_k&=\alpha_0+N_k,\qquad\beta_k=\beta_0+N_k,\qquad\nu_k=\nu_0+N_k,\qquad\mathbf m_k=\frac{\beta_0\mathbf m_0+N_k\bar{\mathbf x}_k}{\beta_k}\\
\mathbf W_k^{-1}&=\mathbf W_0^{-1}+N_k\mathbf S_k+\frac{\beta_0N_k}{\beta_0+N_k}(\bar{\mathbf x}_k-\mathbf m_0)(\bar{\mathbf x}_k-\mathbf m_0)^\top
\end{aligned}
$$

*Variational E-step.* The responsibilities use *expected logarithms* instead of plugged-in parameters ($\psi$ is the digamma function):

$$
\ln r_{nk}=\mathbb E[\ln\pi_k]+\tfrac12\mathbb E[\ln\lvert\boldsymbol\Lambda_k\rvert]-\frac D{2\beta_k}-\frac{\nu_k}2(\mathbf x_n-\mathbf m_k)^\top\mathbf W_k(\mathbf x_n-\mathbf m_k)+\text{const}
$$

$$
\mathbb E[\ln\pi_k]=\psi(\alpha_k)-\psi\Big(\sum_j\alpha_j\Big),\qquad\mathbb E[\ln\lvert\boldsymbol\Lambda_k\rvert]=\sum_{i=1}^D\psi\Big(\frac{\nu_k+1-i}2\Big)+D\ln2+\ln\lvert\mathbf W_k\rvert
$$

The cost is that of EM. The gains:

1. *No collapse* onto single points; the prior prevents it.
2. *The bound chooses models.* $\mathcal L$ approximates the evidence, so compare it for different $K$. (Add $\ln K!$, since $q$ sits in only one of the $K!$ relabelled modes.)
3. *Superfluous components die.* For $x>1$, $e^{\psi(x)}\approx x-\frac12$. Every cluster pays a tax of half a point. A cluster with 200 points does not notice it; one with 0.6 points is ruined. With $\alpha_0\ll1$ you may start with too many components and keep what survives.

#### Local bounds: when conjugacy fails

Mean field gives closed forms only for conjugate pieces. In Bayesian logistic regression the prior is Gaussian and the likelihood a product of sigmoids. Idea: replace each sigmoid by a *Gaussian-shaped lower bound* with an adjustable parameter. The result is again a lower bound on the evidence, and everything is Gaussian.

> [!MATH]
> **The Jaakkola–Jordan bound.** Split off the odd part: $\ln\sigma(a)=\frac a2-\ln(e^{a/2}+e^{-a/2})$. The function $f(a)=-\ln(e^{a/2}+e^{-a/2})$ is *convex as a function of $a^2$*. A convex function lies above its tangents. The tangent in the variable $a^2$ at the point $\xi^2$ has slope
>
> $$\frac{df}{d(a^2)}=\frac1{2\xi}f'(\xi)=-\frac1{4\xi}\tanh\frac\xi2=:-\lambda(\xi),\qquad\lambda(\xi)=\frac1{2\xi}\Big(\sigma(\xi)-\frac12\Big)$$
>
> so $f(a)\ge f(\xi)-\lambda(\xi)(a^2-\xi^2)$. Put $\frac a2$ back:
>
> $$\boxed{\;\sigma(a)\;\ge\;\sigma(\xi)\exp\Big\{\frac{a-\xi}2-\lambda(\xi)\,(a^2-\xi^2)\Big\}\;}$$
>
> Equality at $a=\pm\xi$. *Example:* $\xi=2.5$ gives $\lambda=0.0848$, and at $a=0$ the bound is $0.450$ against the true $0.5$.

The exponent is quadratic in $a=\mathbf w^\top\boldsymbol\phi$, so the posterior is Gaussian. For labels $t_n\in\{0,1\}$ and prior $\mathcal N(\mathbf m_0,\mathbf S_0)$:

$$
\mathbf S^{-1}=\mathbf S_0^{-1}+2\sum_n\lambda(\xi_n)\boldsymbol\phi_n\boldsymbol\phi_n^\top,\quad
\mathbf m=\mathbf S\Big(\mathbf S_0^{-1}\mathbf m_0+\sum_n(t_n-\tfrac12)\boldsymbol\phi_n\Big),\quad
\xi_n^2=\boldsymbol\phi_n^\top(\mathbf S+\mathbf m\mathbf m^\top)\boldsymbol\phi_n
$$

Alternate the first two with the third. One bound per data point, each tuned to where that point needs it.

For several classes use **Böhning's bound**. Expand $\operatorname{lse}(\boldsymbol\eta)=\ln(1+\sum_me^{\eta_m})$ to second order and replace its Hessian by a *constant* matrix that is never smaller:

$$
\nabla^2\operatorname{lse}(\boldsymbol\eta)\;\preceq\;\mathbf A=\tfrac12\Big[\mathbf I_M-\tfrac1{M+1}\mathbf 1\mathbf 1^\top\Big],\qquad M=C-1
$$

For two classes this is $\sigma(1-\sigma)\le\frac14$. More curvature means a parabola that stays above. $\mathbf A$ does not depend on the data, so one matrix inversion serves the whole run. It is looser than Jaakkola–Jordan: it touches at one point only.

#### Approximate inference changes what you learn

A warning from Goodfellow. If you *learn* parameters by raising $\mathcal L$ and not the likelihood, the model adapts to the weakness of $q$. It moves to parameters where the posterior *is* nearly factorized. The assumption becomes a self-fulfilling prophecy. A small gap $\ln p-\mathcal L$ at the end proves that the bound is good *there*. It does not prove that no better model exists elsewhere, with a posterior that $q$ could not follow.

The most modern step: do not solve an optimization for every new $\mathbf x$, but train a network to output $q(\mathbf z\mid\mathbf x)$ directly. This is *amortized* inference, the encoder of the variational autoencoder (Part 11).

### Step 4 — Algorithmic recipe

1. Write $\ln p(\mathbf x,\mathbf z)$. Choose groups: keep strongly dependent variables together if you can.
2. For each group take the expectation of the log joint over the others. Recognize the distribution.
3. Cycle. Compute $\mathcal L$ after every update: *if it ever falls, there is a bug.* This is the best debugging tool in Bayesian computation.
4. Restart from several initial points; keep the best $\mathcal L$.

```python
import numpy as np
from scipy.special import digamma, gammaln
np.set_printoptions(precision=3, suppress=True)

# 1. Mean field on a correlated Gaussian: right means, wrong variances
S = np.array([[1, .9], [.9, 1]]); L = np.linalg.inv(S); m = np.array([2., -1.])
for _ in range(60):
    for i in (0, 1): m[i] = -L[i, 1-i]*m[1-i]/L[i, i]
print(np.abs(m).max() < 1e-4, 1/np.diag(L), np.diag(S))        # True [0.19 0.19] [1. 1.]

# 2. Unknown mean and precision, proper conjugate prior: the bound against the exact evidence
x = np.array([4., 5, 5, 6, 10]); N = len(x); k0, a0, b0 = .01, 1., 1.          # prior mean 0
kN, muN = k0 + N, x.sum()/(k0 + N)
bE = b0 + .5*((x - x.mean())**2).sum() + .5*k0*N*x.mean()**2/kN; aE = a0 + N/2
exact = (gammaln(aE) - gammaln(a0) + a0*np.log(b0) - aE*np.log(bE)
         + .5*np.log(k0/kN) - N/2*np.log(2*np.pi))
aN, Et, trace = a0 + (N + 1)/2, 1., []
for _ in range(20):
    v = 1/(kN*Et)                                              # q(mu) = N(muN, v)
    R = ((x - muN)**2).sum() + N*v + k0*(muN**2 + v)
    bN = b0 + R/2; Et = aN/bN; Eln = digamma(aN) - np.log(bN)  # q(tau) = Gam(aN, bN)
    trace.append((N + 1)/2*Eln - N/2*np.log(2*np.pi) + .5*np.log(k0/(2*np.pi)) - Et*R/2
                 + a0*np.log(b0) - gammaln(a0) + (a0 - 1)*Eln - b0*Et
                 + .5*np.log(2*np.pi*np.e*v)
                 + aN - np.log(bN) + gammaln(aN) + (1 - aN)*digamma(aN))
print(np.all(np.diff(trace) > -1e-9), round(trace[-1], 3), round(exact, 3))
# True -15.321 -15.251
print(round(v, 3), round(bE/(kN*(aE - 1)), 3))
# var(mu): 0.695 against the exact 0.972

# 3. Variational Bayes for Gaussian mixtures: eight components offered, three needed
def vb_gmm(X, K=8, alpha0=1e-2, beta0=1e-2, iters=300, seed=0):
    N, D = X.shape; m0, nu0 = X.mean(0), D                     # W0 = identity
    R = np.random.default_rng(seed).dirichlet(np.ones(K), N)
    for _ in range(iters):
        Nk = R.sum(0) + 1e-10; xb = R.T @ X/Nk[:, None]        # M-step: hyperparameters
        al, be, nu = alpha0 + Nk, beta0 + Nk, nu0 + Nk
        m = (beta0*m0 + Nk[:, None]*xb)/be[:, None]
        logr = np.zeros((N, K))
        for k in range(K):
            d, e = X - xb[k], xb[k] - m0
            W = np.linalg.inv(np.eye(D) + (R[:, k]*d.T) @ d
                              + beta0*Nk[k]/be[k]*np.outer(e, e))
            Epi = digamma(al[k]) - digamma(al.sum())           # E-step: expected logarithms
            Elam = (digamma((nu[k] - np.arange(D))/2).sum() + D*np.log(2)
                    + np.linalg.slogdet(W)[1])
            q = X - m[k]
            logr[:, k] = Epi + Elam/2 - D/2/be[k] - nu[k]/2*((q @ W)*q).sum(1)
        R = np.exp(logr - logr.max(1, keepdims=True)); R /= R.sum(1, keepdims=True)
    return Nk

rng = np.random.default_rng(0)
X = np.vstack([np.array(c) + rng.normal(size=(n, 2))*[.8, .6]
               for c, n in zip([(0, 0), (4, 0), (2, 3.5)], (150, 100, 50))])
for a in (.01, 1., 10.):
    print(a, np.sort(vb_gmm(X, alpha0=a))[::-1].round(0))
# 0.01 [151.  99.  50.   0.   0.   0.   0.   0.]
# 1.0 [151.  97.  50.   2.   0.   0.   0.   0.]
# 10.0 [50. 41. 39. 36. 36. 35. 35. 28.]

# 4. Bayesian logistic regression in one dimension: five points, all of class 1
sig = lambda a: 1/(1 + np.exp(-a))
X, t, s0 = np.array([.5, 1, 1.5, 2, 3]), np.ones(5), 10.
g = np.linspace(-15, 60, 200001); h = g[1] - g[0]              # brute-force truth on a grid
p = np.exp(-g**2/2/s0 + sum(np.log(sig(u*g)) for u in X)); Z = p.sum()*h
mean = (g*p).sum()*h/Z
print("truth  ", mean.round(2), np.sqrt(((g - mean)**2*p).sum()*h/Z).round(2))
w = 0.                                                         # Laplace: Newton to the mode
for _ in range(100): s = sig(w*X); w += ((t - s) @ X - w/s0)/((s*(1 - s)) @ X**2 + 1/s0)
print("laplace", w.round(2), (((s*(1 - s)) @ X**2 + 1/s0)**-.5).round(2))
xi = np.ones(5)                                                # Jaakkola-Jordan
for _ in range(200):
    lam = (sig(xi) - .5)/2/xi; v = 1/(1/s0 + 2*lam @ X**2); mu = v*((t - .5) @ X)
    xi = np.abs(X)*np.sqrt(v + mu**2)
print("bound  ", mu.round(2), np.sqrt(v).round(2))
# truth   3.4 1.88 | laplace 2.46 1.81 | bound   2.99 0.86
```

The last experiment is honest advertising. The variational *mean* is better than Laplace's, since the posterior is skewed and its peak is not its centre. The variational *spread* is far too small.

### Step 5 — Cross-book synthesis

| Topic | Bishop §10.1–10.6 | Murphy Ch. 21 | Goodfellow §19.1, §19.4 |
|---|---|---|---|
| Objective | maximize $\mathcal L$ | minimize $J=-\mathcal L$, an energy | inference *is* optimization |
| Derivation of mean field | a KL in disguise | the same | calculus of variations |
| Main example | GMM, complete with bound | Ising, factorial HMM, GMM | binary sparse coding |
| Regression | linear, with evidence comparison; logistic with JJ | linear with unknown noise; Böhning and JJ | — |
| Unique contribution | induced factorizations from d-separation | the "rich get richer" tax, multiclass bounds | learning and inference interact; amortization |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Trusting the error bars.** Mean-field variances are typically too small, sometimes grossly.
> 2. **Reading independence out of $q$.** You put it in.
> 3. **Comparing bounds of different looseness.** $\mathcal L_1>\mathcal L_2$ does not strictly imply that model 1 has more evidence; the gaps differ.
> 4. **Which KL is "reverse"?** Bishop calls $\mathrm{KL}(p\Vert q)$ the reverse form (reversed relative to his main topic); Murphy uses that word for $\mathrm{KL}(q\Vert p)$, as I do. Always look at the order of the arguments.

Now test yourself.

> [!CHECKPOINT]
>
> 1. When is mean field exact? *(When the posterior itself factorizes in the assumed way.)*
> 2. What is EM in this language? *($q(\mathbf Z)$ free, $q(\boldsymbol\theta)$ a point mass.)*
> 3. For a Gaussian with $\rho=0.99$, what is the ratio of mean-field to true variance? *($1-0.99^2=0.0199$: fifty times too small.)*
> 4. Your ELBO rises for 40 iterations and then drops slightly. What do you do? *(Look for a bug, or for a numerically damaged term. It cannot happen in exact arithmetic.)*

---

## P6.8 — Message Passing with Loops, and MAP by Optimization

### Step 1 — Intuition

On a tree, belief propagation is exact because every message brings *new* evidence. Put a loop into the graph and evidence can travel in a circle and come back disguised as news. It is like a rumour. You tell a friend, the friend tells another, and next week a third person tells *you*. If you now believe it twice as strongly, you have counted your own voice.

The exact cure is the junction tree, and for wide graphs it is unaffordable. The bold alternative is to ignore the problem: run the tree equations on the loopy graph anyway and see what happens. This sounds like a mistake, and it carries much of modern telecommunication. In this module I show what the algorithm really computes, how expectation propagation extends it to continuous variables, and how the easier question "what is the *single best* configuration?" can sometimes be solved exactly.

### Step 2 — Visual mental model

```
   THE REAL GRAPH               WHAT NODE 1 THINKS IT SEES (computation tree)

      1 ─── 2                              1
      │     │                          ┌───┴───┐
      4 ─── 3                          2       4
                                       3       3'      ← the same node, twice
                                       4'      2'
                                       1'      1'      ← and node 1 hears itself
```

Loopy BP is *exact inference in the wrong model*: an unrolled tree with copies. If influence decays along the branches, the copies are far away and faint, and the answer is good. If couplings are strong, the echo is loud.

And here is the map of the whole family. All methods maximize "expected score plus entropy"; they differ in where they search and which entropy they use.

```
   ┌───────────────────────────────────────────┐   L(G): locally consistent beliefs
   │      ┌─────────────────────────────┐      │         loopy BP, LP relaxation
   │      │     ┌───────────────┐       │      │
   │      │     │  mean field   │       │      │   M(G): beliefs of real distributions
   │      │     └───────────────┘       │      │         exact inference
   │      └─────────────────────────────┘      │
   └───────────────────────────────────────────┘
```

### Step 3 — Full development

#### Loopy belief propagation

Same equations as in P6.3. Only the schedule is new, since there are no leaves to start from:

$$
m_{s\to t}(x_t)\;\propto\;\sum_{x_s}\psi_s(x_s)\,\psi_{st}(x_s,x_t)\prod_{u\in\mathrm{nbr}(s)\setminus t}m_{u\to s}(x_s),\qquad
b_s(x_s)\;\propto\;\psi_s(x_s)\prod_{t\in\mathrm{nbr}(s)}m_{t\to s}(x_s)
$$

Start with uniform messages. Repeat until nothing changes. Then hope.

*Does it converge?* Not always. On a tree, yes. With a single loop and positive potentials, yes. In general it may oscillate, and it may have several fixed points. Three practical aids:

- **Damping.** Use $m\leftarrow(1-\lambda)\,m_{\text{new}}+\lambda\,m_{\text{old}}$, with $\lambda\approx0.5$. It kills oscillations and does not move the fixed points.
- **Asynchronous updates.** Use new messages at once. This usually converges more often than parallel updating.
- **Residual scheduling.** Send next the message that would change the most. Computation flows where the news is.

*Is it accurate?* Three facts are worth remembering.

- *Long loops are harmless.* The random graphs of turbo codes and LDPC codes have mostly long loops, and loopy BP decodes them within a fraction of a decibel of Shannon's limit. Your phone does it all day.
- *For Gaussian models*, if it converges, the *means are exact*, and the variances are in general wrong.
- *Strong short loops are the enemy.* The beliefs become overconfident.

> [!MATH]
> **The ring, by hand.** Take our ring of four spins, $J=0.5$, no fields. The uniform messages already are a fixed point. The belief of an edge is then proportional to $e^{Jx_sx_t}$ alone, as if the other three edges did not exist:
>
> $$\mathbb E_{\text{BP}}[x_1x_2]=\tanh J=0.462,\qquad\mathbb E_{\text{true}}[x_1x_2]=\frac{t+t^3}{1+t^4}=0.536\quad(t=\tanh J)$$
>
> The term $t^3$ is the second route, around the ring the other way. Loopy BP misses it. Mean field misses everything: under it the spins are independent, so the correlation is $0$.

#### What it computes: the Bethe free energy

For fifteen years loopy BP was a trick. Then Yedidia, Freeman and Weiss found its objective function. The path there explains all approximate inference at once.

*First: exact inference is an optimization.* For $p(\mathbf x)\propto e^{\sum_c\theta_c(\mathbf x_c)}$, the bound of P6.7 with unrestricted $q$ is tight:

$$
\ln Z=\max_q\Big\{\sum_c\mathbb E_q[\theta_c]+\mathbb H[q]\Big\}
$$

The first term needs only the *marginals* of $q$ on edges and nodes. So we may search over marginals $\boldsymbol\mu$. Two obstacles remain:

1. *Which tables are marginals of something?* The set of all realizable $\boldsymbol\mu$ is the **marginal polytope** $\mathbb M(G)$. It has exponentially many faces.
2. *What is the entropy as a function of the marginals?* In general there is no formula.

*Second: two replacements.* Instead of $\mathbb M(G)$, use the **local polytope** $\mathbb L(G)$: tables $\tau$ that are nonnegative, normalized, and agree on shared nodes, $\sum_{x_t}\tau_{st}(x_s,x_t)=\tau_s(x_s)$. And use the entropy formula that is *exact on trees*, where $p=\prod_sp_s\prod_{st}\frac{p_{st}}{p_sp_t}$:

$$
\boxed{\;\mathbb H_{\text{Bethe}}(\boldsymbol\tau)=\sum_s\mathbb H_s(\tau_s)-\sum_{(s,t)\in E}\mathbb I_{st}(\tau_{st})\;}
$$

Maximizing $\sum_c\mathbb E_{\tau}[\theta_c]+\mathbb H_{\text{Bethe}}(\boldsymbol\tau)$ over $\mathbb L(G)$ is the **Bethe problem**. Its negative is the *Bethe free energy*.

> [!INTUITION]
> **Locally consistent, globally impossible.** Three binary variables. Suppose the tables say $P(x_1=x_2)=0.8$, $P(x_2=x_3)=0.8$, $P(x_1=x_3)=0.2$, with all single marginals uniform. Every pair agrees with its neighbours about single nodes. But if $x_1=x_2$ and $x_2=x_3$ hold with $0.8$ each, both hold at least $0.6$ of the time, and then $x_1=x_3$. So $0.2$ is impossible. These tables are in $\mathbb L$ and not in $\mathbb M$. We call them *pseudo-marginals*. On a tree $\mathbb L=\mathbb M$.

*Third: solve it.*

> [!MATH]
> **Fixed points of loopy BP = stationary points of the Bethe problem.** Write $d_s$ for the degree of node $s$. In terms of joint entropies, $\mathbb H_{\text{Bethe}}=\sum_{st}\mathbb H_{st}-\sum_s(d_s-1)\mathbb H_s$. Give each constraint $\sum_{x_t}\tau_{st}=\tau_s$ a multiplier $\lambda_{ts}(x_s)$ and set derivatives to zero:
>
> $$\tau_{st}\propto\psi_{st}\,e^{\lambda_{ts}(x_s)+\lambda_{st}(x_t)},\qquad(d_s-1)\ln\tau_s=\sum_{t}\lambda_{ts}(x_s)-\theta_s(x_s)+\text{const}$$
>
> Now rename: $\lambda_{ts}(x_s)=\theta_s(x_s)+\sum_{u\ne t}\ln m_{u\to s}(x_s)$. In the sum over the $d_s$ neighbours, $\theta_s$ appears $d_s$ times and each $\ln m_{u\to s}$ appears $d_s-1$ times. So the second equation becomes $\tau_s\propto\psi_s\prod_um_{u\to s}$: the belief formula. Insert both into $\sum_{x_t}\tau_{st}=\tau_s$, cancel common factors, and the message update stands there. ∎

So *messages are Lagrange multipliers*, written as exponentials. They are the prices that make neighbouring beliefs agree. Since a stationary point always exists, a fixed point exists too, even if the iteration does not find it.

*The ring once more.* At the fixed point the Bethe value is $\ln(16\cosh^4J)$. The exact value is $\ln\big(16(\cosh^4J+\sinh^4J)\big)$. In numbers: $Z_{\text{Bethe}}=25.87$, $Z=27.05$, and mean field gives $16$. The missing term $\sinh^4J$ is precisely the one that needs the closed loop.

| | Searches in | Entropy | Value versus $\ln Z$ | Concave problem? |
|---|---|---|---|---|
| Exact | $\mathbb M(G)$ | exact | equal | yes, but intractable |
| Mean field | a non-convex *inner* set | exact there | *lower bound* always | no |
| Loopy BP | $\mathbb L(G)$, *outer* | Bethe | no guarantee | in general no |
| Tree-reweighted BP | $\mathbb L(G)$, *outer* | average over spanning trees | *upper bound* always | yes |

(For attractive binary models the Bethe value happens to be a lower bound too.) **Tree-reweighted BP** scales each $\mathbb I_{st}$ with the probability that a random spanning tree contains that edge; this makes the problem concave, with one optimum. **Generalized BP** goes the other way, for accuracy: messages between *clusters* of nodes, with the *Kikuchi* entropy. If the clusters form a junction tree, it is exact.

#### Expectation propagation

Loopy BP needs tables. What about continuous variables whose messages have no finite form? Idea: after every step, *project back* onto an exponential family by matching moments.

Setting: $p(\boldsymbol\theta\mid\mathcal D)=\frac1Z\prod_if_i(\boldsymbol\theta)$. Approximate each factor by a simple one and keep the product, $q(\boldsymbol\theta)\propto\prod_i\tilde f_i(\boldsymbol\theta)$, for example with Gaussian-shaped $\tilde f_i$.

Fitting each $\tilde f_i$ to its $f_i$ alone would be silly: it would work hard in regions which the other factors have excluded. EP refines one factor *in the context of all others*:

1. **Remove.** The *cavity* distribution: $q_{\setminus i}\propto q/\tilde f_i$. (Subtract natural parameters.)
2. **Include the truth.** The *tilted* distribution: $\hat p_i=\frac1{Z_i}f_i\,q_{\setminus i}$.
3. **Project.** $q^{\text{new}}=\arg\min_q\mathrm{KL}(\hat p_i\,\Vert\,q)$: match the moments.
4. **Divide.** $\tilde f_i=Z_i\,q^{\text{new}}/q_{\setminus i}$.

> [!MATH]
> **Forward KL in an exponential family is moment matching.** Let $q(\boldsymbol\theta)=h(\boldsymbol\theta)e^{\boldsymbol\eta^\top\mathbf u(\boldsymbol\theta)-A(\boldsymbol\eta)}$. Then $\mathrm{KL}(\hat p\,\Vert\,q)=A(\boldsymbol\eta)-\boldsymbol\eta^\top\mathbb E_{\hat p}[\mathbf u]+\text{const}$. Set the gradient to zero and use $\nabla A=\mathbb E_q[\mathbf u]$:
>
> $$\boxed{\;\mathbb E_q[\mathbf u]=\mathbb E_{\hat p}[\mathbf u]\;}$$
>
> For a Gaussian $q$: copy the mean and the covariance. The problem is convex in $\boldsymbol\eta$, so this is the global minimum.

Notice the direction. Mean field uses $\mathrm{KL}(q\Vert p)$ and becomes too narrow. EP uses the *forward* form, locally, and keeps the width honest.

- **One pass** of EP, never returning to a factor, is *assumed density filtering* (ADF), which we met with switching models in P6.5. Its result depends on the order of the data. EP repairs this by going back.
- **Loopy BP is the special case** of EP in which $q$ is a fully factorized discrete distribution. Then matching moments means matching single-node marginals.
- **Weak points.** No convergence guarantee, since no quantity is known to improve in every step. A division may produce a "Gaussian" $\tilde f_i$ with *negative* variance; that is legal as long as $q$ and the cavities stay proper. And for a posterior with separated modes the forward KL averages over them, which can be useless. EP shines when factors are log-concave: it is the method of choice for Gaussian-process classification.

> [!MATH]
> **The clutter problem.** Each measurement is a good one, $\mathcal N(x\mid\theta,1)$, with probability $1-w$, or clutter, $\mathcal N(x\mid0,a)$, with probability $w$. The posterior of $\theta$ after $N$ points is a mixture of $2^N$ Gaussians. With the cavity $\mathcal N(\theta\mid m,v)$ the normalizer of the tilted distribution is
>
> $$Z_n=(1-w)\,\mathcal N(x_n\mid m,v+1)+w\,\mathcal N(x_n\mid0,a)$$
>
> Let $\rho_n=1-\frac w{Z_n}\mathcal N(x_n\mid0,a)$ be the probability that the point is not clutter. Then the moments are
>
> $$m^{\text{new}}=m+\rho_n\frac v{v+1}(x_n-m),\qquad v^{\text{new}}=v-\rho_n\frac{v^2}{v+1}+\rho_n(1-\rho_n)\frac{v^2(x_n-m)^2}{(v+1)^2}$$
>
> Read it: a Kalman update, multiplied by the trust $\rho_n$, plus a term for the doubt whether the point counts. For $\rho_n=1$ it *is* the Kalman update.

#### TrueSkill: EP for a million players

How good is a player? Each has a skill $s_i\sim\mathcal N(\mu_i,\sigma_i^2)$. In a match, performance is $\pi_i\sim\mathcal N(s_i,\beta^2)$, a team's performance is the sum over its members, and the higher performance wins. The factor graph is a chain of Gaussian factors with *one* troublemaker: the observation "the difference $d$ is positive", an indicator that turns a Gaussian into a truncated one. There, and only there, we match moments.

For two players, $d\sim\mathcal N(\mu_d,\sigma_d^2)$ with $\mu_d=\mu_w-\mu_\ell$ (winner minus loser) and $\sigma_d^2=\sigma_w^2+\sigma_\ell^2+2\beta^2$. With $t=\mu_d/\sigma_d$ and

$$
\Psi(t)=\frac{\mathcal N(t\mid0,1)}{\Phi(t)},\qquad\Lambda(t)=\Psi(t)\big(\Psi(t)+t\big)
$$

(mean shift and variance loss of a truncated standard Gaussian), the update is

$$
\mu_w\leftarrow\mu_w+\frac{\sigma_w^2}{\sigma_d}\Psi(t),\qquad\mu_\ell\leftarrow\mu_\ell-\frac{\sigma_\ell^2}{\sigma_d}\Psi(t),\qquad
\sigma_i^2\leftarrow\sigma_i^2\Big[1-\frac{\sigma_i^2}{\sigma_d^2}\Lambda(t)\Big]
$$

*Numbers.* Unit skill variances, total performance noise $2\beta^2=1$, so $\sigma_d^2=3$.

| Winner's and loser's mean before | after | both variances after |
|---|---|---|
| $0,\;0$ | $+0.461,\;-0.461$ | $0.788$ |
| $+1,\;-1$ (as expected) | $+1.135,\;-1.135$ | $0.892$ |
| $-1,\;+1$ (upset) | $-0.047,\;+0.047$ | $0.727$ |

*Surprise moves skills; confirmation hardly does.* Compare Elo, which has no variances and so cannot know that a newcomer should move faster than a veteran.

#### MAP: the best configuration as an optimization problem

Now ask only for $\mathbf x^*=\arg\max_{\mathbf x}\sum_c\theta_c(\mathbf x_c)$. The entropy disappears from the story. Since a linear function takes its maximum in a corner, and the corners of $\mathbb M(G)$ are the individual configurations,

$$
\max_{\mathbf x}\sum_c\theta_c(\mathbf x_c)=\max_{\boldsymbol\mu\in\mathbb M(G)}\boldsymbol\theta^\top\boldsymbol\mu\;\le\;\max_{\boldsymbol\tau\in\mathbb L(G)}\boldsymbol\theta^\top\boldsymbol\tau
$$

The right side is the **LP relaxation**: a linear program of polynomial size. It has a wonderful property: *if its solution is integral, it is the exact MAP*, with proof. If it is fractional, you know that too.

*When it fails.* A *frustrated* triangle: three spins, every pair wants to differ, score $+1$ for each unequal pair and $-1$ for each equal one. At best two pairs can be satisfied: score $1$. The LP sets every node to $\frac12$ and lets every pair "always differ": score $3$, a fantasy. The gap comes from the odd cycle.

*When it is tight.* On trees. And for binary attractive problems on *any* graph, for which there is a faster algorithm than a general LP solver.

**Max-product** on loopy graphs is the MAP version of loopy BP. If it converges, no change of any set of nodes that spans only trees and single loops can improve the result. That is a far larger neighbourhood than the single flips of ICM.

#### Graph cuts

Take binary $x_i$ and minimize an energy $E(\mathbf x)=\sum_iE_i(x_i)+\sum_{ij}\lambda_{ij}[x_i\ne x_j]$ with $\lambda_{ij}\ge0$. Build a network of pipes:

- A source $s$ and a sink $t$, and one node per variable. After cutting, the nodes on the side of $s$ get $x_i=0$, those on the side of $t$ get $x_i=1$.
- An edge $s\to i$ with capacity $E_i(1)$: it is cut when $i$ is on the side of $t$. An edge $i\to t$ with capacity $E_i(0)$.
- Between neighbours, both directions, capacity $\lambda_{ij}$: cut if they are separated.

Then *the cost of a cut equals the energy of the labelling*. So the **minimum cut is the MAP**, and by the max-flow/min-cut theorem we find it by pushing as much water as possible from $s$ to $t$. Polynomial time, exact, any graph.

> [!MATH]
> **By hand** (Murphy's four-node example). Unary costs: $E_1(0)=7$, $E_2(1)=2$, $E_3(1)=1$, $E_4(1)=6$, all others $0$. So node 1 wants to be $1$ and the others want to be $0$. Pairs: $\lambda_{12}=6$, $\lambda_{23}=6$, $\lambda_{34}=2$, $\lambda_{14}=1$.
>
> All $0$: cost $7$. All $1$: cost $2+1+6=9$. Everyone as they wish, $(1,0,0,0)$: cost $6+1=7$. The optimum is $(1,1,1,0)$: cost $2+1+2+1=6$. Nodes 2 and 3 are *pulled along* by node 1, because resisting would cost more than giving in.
>
> The flow proves it: send $2$ along $s\to2\to1\to t$, $1$ along $s\to3\to2\to1\to t$, $2$ along $s\to4\to3\to2\to1\to t$ and $1$ along $s\to4\to1\to t$. Total $6$. No cut can cost less than a flow that passes through it.

*Which pair energies can be cut?* Write a general pair energy as

$$
E(x_u,x_v)=\begin{pmatrix}A&B\\C&D\end{pmatrix}:\quad
E=A+(C-A)\,x_u+(D-C)\,x_v+(B+C-A-D)\,(1-x_u)\,x_v
$$

The first terms are unary. The last is one directed pipe, and a capacity must not be negative. So the condition is

$$
\boxed{\;E(0,0)+E(1,1)\;\le\;E(0,1)+E(1,0)\;}
$$

This is **submodularity**: agreement is cheaper than disagreement, on average. It is the discrete cousin of convexity. Repulsive pairs break it, and then the problem is NP-hard in general.

*More than two labels* (stereo depth, segmentation): NP-hard already for the Potts model, but binary cuts make huge *moves*.

- **$\alpha$-expansion.** Pick a label $\alpha$. Every node decides: keep your label, or switch to $\alpha$? One binary cut finds the best among all these exponentially many joint moves. Cycle over $\alpha$ until nothing improves. The pair cost must be a metric. The final energy is at most twice the optimum for Potts.
- **$\alpha\beta$-swap.** Nodes labelled $\alpha$ or $\beta$ may exchange their labels. It needs weaker conditions, and gives no such guarantee.

#### Dual decomposition

What if the problem is a sum of parts, each easy alone, and only their combination is hard? For example a parser (tree algorithm) plus a tagger (Viterbi) that must agree on the tags.

Give every part $f$ its *own copy* of the variables and demand agreement. Relax the demand with prices $\delta_{fi}(x_i)$:

$$
L(\boldsymbol\delta)=\sum_i\max_{x_i}\Big[\theta_i(x_i)+\sum_{f\ni i}\delta_{fi}(x_i)\Big]+\sum_f\max_{\mathbf x_f}\Big[\theta_f(\mathbf x_f)-\sum_{i\in f}\delta_{fi}(x_i)\Big]\;\ge\;\text{MAP value}
$$

For any prices this is an upper bound: if all copies are forced to be equal, the prices cancel, and separate maximization can only be larger. Now minimize over $\boldsymbol\delta$. The function is convex and piecewise linear, so use subgradients: *where two copies disagree, make the disputed values more expensive for the one who insists on them.*

*Certificate:* if at some point all copies agree, the bound is attained and the solution is the exact MAP. If they never agree, there is a duality gap; the minimum of $L$ equals the LP relaxation. You can also descend one block of prices at a time, which gives message-passing algorithms that converge (MPLP), unlike max-product.

### Step 4 — Algorithmic recipe

1. Marginals, discrete, loopy: run damped loopy BP. If it does not converge, the couplings are probably strong; use TRW, clusters, or sampling.
2. Factors that are awkward but one-dimensional or log-concave: EP.
3. MAP, binary, submodular: graph cut, always. Several labels with a metric cost: $\alpha$-expansion.
4. MAP, otherwise: LP or dual decomposition, and *check for the certificate*.

```python
import itertools, numpy as np
from scipy.stats import norm
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_flow, breadth_first_order
np.set_printoptions(precision=3, suppress=True)

# 1. Ising models: exact, loopy BP with its Bethe value, mean field
def exact(n, E, J, h):
    S = np.array(list(itertools.product([-1, 1], repeat=n)))
    w = np.exp(S @ h + sum(J*S[:, a]*S[:, b] for a, b in E))
    return np.log(w.sum()), w @ S/w.sum()

# a message is one number: half its log-odds
def loopy_bp(n, E, J, h, iters=200, damp=.5):
    nb = {s: [b if a == s else a for a, b in E if s in (a, b)] for s in range(n)}
    m = {(s, t): 0. for s in nb for t in nb[s]}
    cavity = lambda s, t: h[s] + sum(m[u, s] for u in nb[s] if u != t)
    for _ in range(iters):
        for s, t in m:
            m[s, t] = damp*m[s, t] + (1 - damp)*np.arctanh(np.tanh(J)*np.tanh(cavity(s, t)))
    mu = np.array([np.tanh(cavity(s, None)) for s in nb])
    H = lambda p: -(p*np.log(p)).sum()
    F = h @ mu + sum((1 - len(nb[s]))*H(np.array([1 + mu[s], 1 - mu[s]])/2) for s in nb)
    x = np.array([-1, 1]); xx = np.outer(x, x)
    for a, b in E:
        P = np.exp(J*xx + cavity(a, b)*x[:, None] + cavity(b, a)*x); P /= P.sum()
        F += J*(P*xx).sum() + H(P)
    return F, mu

def mean_field(n, E, J, h, iters=500):
    W = np.zeros((n, n)); mu = np.zeros(n)
    for a, b in E: W[a, b] = W[b, a] = J
    for _ in range(iters):
        for i in range(n): mu[i] = np.tanh(W[i] @ mu + h[i])
    p = (1 + mu)/2
    return h @ mu + mu @ W @ mu/2 - (p*np.log(p) + (1 - p)*np.log(1 - p)).sum(), mu

ring, z = [(0, 1), (1, 2), (2, 3), (3, 0)], np.zeros(4)
print(np.exp([exact(4, ring, .5, z)[0], loopy_bp(4, ring, .5, z)[0]]))
# [27.049 25.869]
grid = [(3*i+j, 3*i+j+1) for i in range(3) for j in range(2)] + [(j, j+3) for j in range(6)]
h = np.array([.5, 0, 0, 0, -.2, 0, 0, 0, .1])
# ln Z, and the worst error of a mean
for J in (.2, .4, .8):
    a, b, c = exact(9, grid, J, h), loopy_bp(9, grid, J, h), mean_field(9, grid, J, h)
    print(J, np.array([a[0], b[0], c[0]]),
          np.array([np.abs(a[1]-b[1]).max(), np.abs(a[1]-c[1]).max()]))
# 0.2 [6.619 6.614 6.387] [0.002 0.031]
# 0.4 [7.383 7.296 6.535] [0.022 0.652]
# 0.8 [10.68  10.263 10.171] [0.662 0.707]

# 2. Expectation propagation for the clutter problem, against numerical integration
w, A, B = .5, 10., 100.; rng = np.random.default_rng(3); N = 20
x = np.where(rng.random(N) < w, rng.normal(0, np.sqrt(A), N), rng.normal(2, 1, N))
def ep(x, sweeps):
    # natural parameters: total, per factor
    lam, eta, li, ei = 1/B, 0., np.zeros(N), np.zeros(N)
    for _ in range(sweeps):
        for n, y in enumerate(x):
            lc, ec = lam - li[n], eta - ei[n]                  # 1. remove
            if lc <= 0: continue
            v, m = 1/lc, ec/lc
            good, bad = (1-w)*norm.pdf(y, m, np.sqrt(v+1)), w*norm.pdf(y, 0, np.sqrt(A))
            r = good/(good + bad)                              # 2. include the exact factor
            mn = m + r*v/(v+1)*(y - m)                         # 3. match the moments
            vn = v - r*v*v/(v+1) + r*(1-r)*(v*(y - m)/(v+1))**2
            lam, eta = 1/vn, mn/vn; li[n], ei[n] = lam - lc, eta - ec      # 4. divide
    return np.array([eta/lam, lam**-.5])
g = np.linspace(-15, 15, 30001)
p = norm.pdf(g, 0, np.sqrt(B))
for y in x: p = p*((1-w)*norm.pdf(y, g, 1) + w*norm.pdf(y, 0, np.sqrt(A)))
p /= p.sum(); mt = p @ g
print("truth", np.array([mt, np.sqrt(p @ (g - mt)**2)]))
# truth [1.768 0.521]
print("ADF  ", ep(x, 1), ep(x[::-1], 1), " EP", ep(x, 20), ep(x[::-1], 20))
# ADF   [2.119 0.605] [1.528 1.963]  EP [1.767 0.524] [1.767 0.524]

# 3. Exact image restoration by a minimum cut (the energy of P6.2)
def energy(x, y, beta=1., eta=2.1):
    return -beta*((x[1:]*x[:-1]).sum() + (x[:, 1:]*x[:, :-1]).sum()) - eta*(x*y).sum()
def graph_cut(y, beta=1., eta=2.1):
    H, W = y.shape; n = H*W; s, t = n, n + 1; idx = np.arange(n).reshape(H, W); f = y.ravel()
    a = np.r_[idx[:, :-1].ravel(), idx[:-1].ravel()]
    b = np.r_[idx[:, 1:].ravel(), idx[1:].ravel()]
    up, dn = np.flatnonzero(f > 0), np.flatnonzero(f < 0)      # source side = +1
    row, col = np.r_[a, b, np.full(len(up), s), dn], np.r_[b, a, up, np.full(len(dn), t)]
    # integers for the solver
    cap = np.r_[np.full(2*len(a), 2*beta), np.full(n, 2*eta)]*10
    G = coo_matrix((cap.astype(np.int32), (row, col)), shape=(n+2, n+2)).tocsr()
    R = G - maximum_flow(G, s, t).flow; R.data[R.data < 0] = 0; R.eliminate_zeros()
    out = -np.ones(n + 2, int); out[breadth_first_order(R, s, return_predecessors=False)] = 1
    return out[:n].reshape(H, W)
def icm(y, beta=1., eta=2.1):
    x = np.pad(y, 1)
    for _ in range(10):
        for i in range(1, x.shape[0]-1):
            for j in range(1, x.shape[1]-1):
                field = beta*(x[i-1, j] + x[i+1, j] + x[i, j-1] + x[i, j+1]) + eta*y[i-1, j-1]
                x[i, j] = 1 if field > 0 else -1
    return x[1:-1, 1:-1]
rng = np.random.default_rng(0)
truth = -np.ones((40, 40), int); truth[8:32, 8:18] = 1; truth[8:18, 8:32] = 1
noisy = np.where(rng.random(truth.shape) < .1, -truth, truth)
images = dict(noisy=noisy, icm=icm(noisy), cut=graph_cut(noisy), truth=truth)
for name, im in images.items():
    print(name, (im == truth).mean().round(3), energy(im, noisy).round(1))
# noisy 0.898 -5218.0
# icm 0.958 -5564.8
# cut 0.981 -5617.2
# truth 1.0 -5599.2
```

Three lessons. *Loopy BP is excellent until the couplings are strong*, and then both approximations commit to one side while the truth hesitates between two. *ADF depends on the order of the data* (compare its two results), and EP does not. And the last block: the cut has a *lower* energy than the true image. The optimizer is perfect; what remains wrong is the model. ICM alone could never have told us that.

### Step 5 — Cross-book synthesis

| Topic | Bishop §8.4.7, §10.7 | Murphy Ch. 22 | Goodfellow |
|---|---|---|---|
| Loopy BP | half a page: "apply it anyway" | convergence, damping, schedules, codes | named; "little used in deep learning" |
| Why it works | — | marginal polytope, Bethe, Kikuchi, TRW | — |
| EP | derivation, clutter problem, EP with factorized graph = loopy BP | the same, plus TrueSkill in full | — |
| MAP | ICM and graph cuts mentioned in P6.2's example | LP, graph cuts, $\alpha$-expansion, dual decomposition | — |

Read EP in Bishop first, then everything else in Murphy.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **"It converged, so it is right."** Convergence means a stationary point of an *approximate* objective, not correct marginals.
> 2. **Treating the Bethe value as a bound.** In general it is neither an upper nor a lower bound.
> 3. **Graph cut with a repulsive edge.** Negative capacity. The algorithm will return something; it will not be the MAP.
> 4. **Rounding a fractional LP solution and calling it MAP.** Only integral solutions carry the certificate.
> 5. **EP without checks.** Watch for negative cavity variances. Skip the factor or damp the update.

Now test yourself.

> [!CHECKPOINT]
>
> 1. Why is loopy BP exact on trees, in the language of polytopes? *(There $\mathbb L=\mathbb M$, and the Bethe entropy is the true entropy.)*
> 2. EP and mean field on a Gaussian with correlation $0.9$, factorized $q$: which variances? *(EP: matching moments with one joint factor gives the true marginals, $1$. Mean field: $0.19$.)*
> 3. Is $E(x_u,x_v)=\begin{pmatrix}0&1\\3&2\end{pmatrix}$ submodular? *($0+2\le1+3$: yes.)*
> 4. Why does the favourite's win teach TrueSkill so little? *($t$ is large, so $\Psi(t)$ is small: the truncation cuts off almost nothing.)*

---

## P6.9 — Monte Carlo and Particle Filters

### Step 1 — Intuition

What is the average height in a country? Nobody integrates over a density. You measure a few thousand random people and take the mean. That is **Monte Carlo**: replace an integral by a crowd.

$$
\mathbb E_p[f]=\int f(\mathbf z)\,p(\mathbf z)\,d\mathbf z\;\approx\;\hat f=\frac1S\sum_{s=1}^Sf(\mathbf z^{(s)}),\qquad\mathbf z^{(s)}\sim p
$$

The estimate is unbiased, with variance $\operatorname{var}[f]/S$. Look at what is *missing* in this formula: the dimension. A grid with 10 points per axis needs $10^D$ evaluations. The crowd does not care whether $\mathbf z$ has 2 coordinates or 2 million. The error falls like $1/\sqrt S$: for one more decimal digit, a hundred times more samples.

So everything is solved? The catch sits in the last symbol: $\mathbf z^{(s)}\sim p$. *How do we get independent samples from a complicated $p$, which we can evaluate only up to a constant?* This module gives the direct methods. They are perfect in low dimension and collapse in high dimension. Then a chain structure rescues them once more, in the particle filter.

### Step 2 — Visual mental model

```
  REJECTION                     IMPORTANCE                    RESAMPLING
  throw darts under an          keep every dart,              clone the heavy,
  envelope, keep those          but weigh it                  bury the light
  under the curve
     ____                          p/q large                  ●   ●   ·   ·
   /  ×   \   M·q                 ●●●                          │\  │
  / × __ × \                    ●     ●    ·                   │ \ │
 / ×/ ●● \ ×\                  ·   p     ·    q                ●  ● ●
 __/ ●  ● \___                                                 two copies, one copy, none
```

```
  PARTICLE FILTER, one step

   cloud at t−1  ──move each──►  predicted cloud  ──weigh by p(x_t|z_t)──►  weighted cloud
        ▲                                                                       │
        └──────────  t := t+1  ──────────  cloud at t  ◄──────resample──────────┘
```

### Step 3 — Full development

#### From uniform numbers to everything

A computer supplies $u\sim\mathcal U(0,1)$. **Inverse CDF:** if $F$ is the target's cumulative distribution, then $F^{-1}(u)\sim p$. Proof in one line: $P(F^{-1}(u)\le x)=P(u\le F(x))=F(x)$.

*Example.* Exponential: $F(x)=1-e^{-\lambda x}$, so $x=-\frac1\lambda\ln(1-u)$. Since $1-u$ is uniform as well, $-\frac1\lambda\ln u$ will do. For $\lambda=2$, $u=0.3$: $x=0.602$.

The Gaussian has no closed-form $F^{-1}$. A trick with two dimensions helps.

> [!MATH]
> **Box–Muller.** In polar coordinates two independent standard Gaussians have density
>
> $$\frac1{2\pi}e^{-(x_1^2+x_2^2)/2}\,dx_1dx_2=\frac{d\phi}{2\pi}\cdot e^{-r^2/2}\,r\,dr=\frac{d\phi}{2\pi}\cdot\tfrac12e^{-w/2}\,dw,\qquad w=r^2$$
>
> So the angle is uniform, the squared radius is exponential with rate $\frac12$, and they are independent. We can sample both:
>
> $$x_1=\sqrt{-2\ln u_1}\,\cos(2\pi u_2),\qquad x_2=\sqrt{-2\ln u_1}\,\sin(2\pi u_2)$$
>
> *Polar version* (no trigonometry): draw $(z_1,z_2)$ uniformly in the unit disk; then $r^2=z_1^2+z_2^2$ is uniform and can play $u_1$, and $z_i/r$ are the cosine and sine: $x_i=z_i\sqrt{-2\ln r^2/r^2}$.

A general Gaussian: $\mathbf y=\boldsymbol\mu+\mathbf L\mathbf x$ with the Cholesky factor $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$. And a directed graphical model: **ancestral sampling**, parents before children.

#### Rejection sampling

We can evaluate $\tilde p(\mathbf z)=Z_p\,p(\mathbf z)$. Choose a simple $q$ and a constant $M$ with $Mq(\mathbf z)\ge\tilde p(\mathbf z)$ everywhere. Draw $\mathbf z\sim q$ and $u\sim\mathcal U(0,1)$. Accept if $u\le\tilde p(\mathbf z)/(Mq(\mathbf z))$.

*Why correct?* The density of "proposed at $\mathbf z$ and accepted" is $q(\mathbf z)\cdot\frac{\tilde p(\mathbf z)}{Mq(\mathbf z)}\propto\tilde p(\mathbf z)$. The proposal cancels. Accepted samples are *exact* and independent. The rate is

$$
P(\text{accept})=\int\frac{\tilde p}{Mq}\,q\,d\mathbf z=\frac{Z_p}M
$$

so take $M$ as small as the inequality allows.

**Adaptive rejection sampling** (ARS) builds the envelope itself, for *log-concave* densities. A concave function lies below its tangents. So tangents to $\ln\tilde p$ at a few points form a roof that is piecewise linear, and its exponential is a piecewise exponential density, easy to sample. Every rejected point becomes a new tangent point. The roof tightens exactly where it was bad.

> [!MATH]
> **ARS by hand.** Target: the half-Gaussian $\tilde p(x)=e^{-x^2/2}$, $x\ge0$, area $\sqrt{\pi/2}=1.2533$.
>
> *One tangent* at $x=1$: $\ln\tilde p\le\frac12-x$. The roof has area $e^{1/2}=1.649$, so the acceptance rate is $1.2533/1.649=0.760$. *Add the tangent at $0$*, the horizontal line: area $0.5+1=1.5$, rate $0.836$. *Add $x=2$* (the line $2-2x$, which meets $\frac12-x$ at $1.5$): area $0.5+(1-e^{-1})+\frac12e^{-1}=1.316$, rate $0.952$. Three tangents, and hardly anything is wasted.

ARS was the engine inside general Gibbs-sampling software (BUGS), where thousands of one-dimensional log-concave conditionals must be sampled.

> [!KEY]
> **The curse of dimension for rejection.** Target $\mathcal N(\mathbf 0,\sigma_p^2\mathbf I)$, proposal $\mathcal N(\mathbf 0,\sigma_q^2\mathbf I)$ with $\sigma_q\ge\sigma_p$. The best constant is $M=(\sigma_q/\sigma_p)^D$, so
>
> $$P(\text{accept})=(\sigma_p/\sigma_q)^D$$
>
> With a proposal that is only *one percent* too wide, and $D=1000$: $1.01^{-1000}=1/20{,}959$. With one that is 20% too wide, 100 dimensions suffice for a rate of $10^{-8}$. Small mismatches multiply.

#### Importance sampling

Rejecting is wasteful. Keep every sample, but correct its weight:

$$
\mathbb E_p[f]=\int f(\mathbf z)\frac{p(\mathbf z)}{q(\mathbf z)}\,q(\mathbf z)\,d\mathbf z\approx\frac1S\sum_sw_sf(\mathbf z^{(s)}),\qquad w_s=\frac{p(\mathbf z^{(s)})}{q(\mathbf z^{(s)})}
$$

This is unbiased for any $q$ that covers the region where $fp\ne0$.

> [!MATH]
> **The best proposal.** The variance is $\frac1S\big(\mathbb E_q[f^2w^2]-\mathbb E_p[f]^2\big)$; only the first term depends on $q$. By Jensen,
>
> $$\mathbb E_q[f^2w^2]\ge\big(\mathbb E_q[\lvert f\rvert w]\big)^2=\Big(\int\lvert f\rvert\,p\,d\mathbf z\Big)^2,\qquad\text{equality for}\quad q^*(\mathbf z)=\frac{\lvert f(\mathbf z)\rvert\,p(\mathbf z)}{\int\lvert f\rvert p\,d\mathbf z}$$
>
> For $f\ge0$ the variance becomes *zero*. Of course, the normalizer of $q^*$ is the very integral we want. But the advice remains: sample where $\lvert f\rvert p$ is large, not where $p$ is large.

So importance sampling can beat sampling from $p$ itself. *Example: a rare event.* $P(z>4)$ for a standard Gaussian is $3.17\cdot10^{-5}$. With $10{,}000$ samples from $p$ you expect $0.3$ hits; my run gives the estimate $0$. With $q=\mathcal N(4,1)$, half of the samples hit, and the estimate is $3.11\cdot10^{-5}$ with a standard error of $2\%$. Plain sampling would need 70 million draws for that.

**Unknown constants.** With $\tilde w_s=\tilde p(\mathbf z^{(s)})/\tilde q(\mathbf z^{(s)})$, the mean weight estimates $Z_p/Z_q$. Divide by it:

$$
\boxed{\;\mathbb E_p[f]\approx\sum_sW_sf(\mathbf z^{(s)}),\qquad W_s=\frac{\tilde w_s}{\sum_{r}\tilde w_{r}}\;}
$$

This is **self-normalized** importance sampling. A ratio of two estimates is biased, but the bias falls like $1/S$, faster than the random error.

*The danger.* A few samples may carry nearly all the weight. Measure it with the **effective sample size**:

$$
S_{\text{eff}}=\frac1{\sum_sW_s^2},\qquad1\le S_{\text{eff}}\le S
$$

All weights equal: $S$. One weight dominant: $1$. For a Gaussian proposal 20% too wide, the fraction $S_{\text{eff}}/S$ is $0.95^D$: $95\%$ in one dimension, $61\%$ in ten, $9\%$ in fifty, and $0.005\%$ in two hundred. The same curse, a little later.

> [!PITFALL]
> **Too narrow is worse than too wide.** If $q$ has lighter tails than $p$, weights are unbounded, and the variance can be *infinite*. For Gaussians this happens as soon as $\sigma_q^2\le\frac12\sigma_p^2$. Example: estimate $\mathbb E[z^2]=1$ with $\sigma_q=0.6$ and $S=1000$. The typical (median) answer is $0.84$, and once in a thousand runs you get $15.7$. Worse, a *typical* run looks perfectly calm, since the dangerous region was never visited. The method fails without telling you. Use heavy-tailed proposals.

**Likelihood weighting** is importance sampling for a Bayesian network with evidence. Go through the nodes in ancestral order. Sample the unobserved ones from $p(x_i\mid\mathrm{pa}_i)$; *clamp* the observed ones. Then $p/q$ leaves only $w=\prod_{i\in\text{evidence}}p(x_i\mid\mathrm{pa}_i)$. It is far better than sampling everything and discarding contradictions (*logic sampling*). It is still poor if the evidence sits at the leaves and is surprising, since the roots were sampled without knowing about it.

**Sampling–importance–resampling** (SIR). If you want *unweighted* samples, draw from the set $\{\mathbf z^{(s)}\}$ with probabilities $W_s$. As $S\to\infty$ the result is distributed as $p$: $\sum_sW_s\mathbb I[z^{(s)}\le a]\to\int_{-\infty}^ap(z)\,dz$. With the prior as proposal, the weights are the likelihoods. Bayes' rule becomes "survival of the fittest". Resampling *adds* noise, so compute expectations from the weights *before* it.

**Monte Carlo EM** uses such samples when the E-step has no closed form: $Q(\boldsymbol\theta)\approx\frac1S\sum_s\ln p(\mathbf X,\mathbf Z^{(s)}\mid\boldsymbol\theta)$.

#### Particle filters

Now the state-space model of P6.4: $\mathbf z_t\sim p(\mathbf z_t\mid\mathbf z_{t-1})$, $\mathbf x_t\sim p(\mathbf x_t\mid\mathbf z_t)$, with arbitrary nonlinearities and noises. We represent the belief $p(\mathbf z_t\mid\mathbf x_{1:t})$ by a weighted cloud.

> [!MATH]
> **Sequential importance sampling.** Work with whole trajectories. The posterior obeys
>
> $$p(\mathbf z_{1:t}\mid\mathbf x_{1:t})\;\propto\;p(\mathbf x_t\mid\mathbf z_t)\,p(\mathbf z_t\mid\mathbf z_{t-1})\,p(\mathbf z_{1:t-1}\mid\mathbf x_{1:t-1})$$
>
> Let the proposal grow in the same way, $q(\mathbf z_{1:t})=q(\mathbf z_t\mid\mathbf z_{t-1},\mathbf x_t)\,q(\mathbf z_{1:t-1})$. Divide the two lines. The old factors form the old weight:
>
> $$\boxed{\;w_t^{(s)}\;\propto\;w_{t-1}^{(s)}\,\frac{p(\mathbf x_t\mid\mathbf z_t^{(s)})\,p(\mathbf z_t^{(s)}\mid\mathbf z_{t-1}^{(s)})}{q(\mathbf z_t^{(s)}\mid\mathbf z_{t-1}^{(s)},\mathbf x_t)}\;}$$
>
> Constant work per step, and no need to store the past.

*This alone fails.* It is importance sampling in a space whose dimension grows with $t$. After a few steps one particle has all the weight: **degeneracy**. In the experiment below, 500 particles have an effective size of $34$ after 5 steps, and of $1$ after 50.

*The cure is resampling.* When $S_{\text{eff}}$ falls below $S/2$, draw $S$ new particles with probabilities $W$, and set all weights to $1/S$. Hopeless trajectories die and good ones branch. This is the difference between an army of hermits and an evolving population.

**How to resample.** Drawing $S$ times independently (*multinomial*) adds needless noise: a particle of weight exactly $1/S$ may vanish. **Systematic** resampling uses *one* random number: put $S$ equally spaced pointers $\frac{u+i}S$, $i=0,\dots,S-1$, on the unit interval, divided into pieces of length $W_s$. A particle of weight $W_s$ gets either $\lfloor SW_s\rfloor$ or $\lceil SW_s\rceil$ copies.

> [!MATH]
> **By hand.** Weights $0.5,\,0.3,\,0.15,\,0.05$. $S_{\text{eff}}=1/(0.25+0.09+0.0225+0.0025)=2.74$. With $u=0.4$ the pointers are $0.1,\,0.35,\,0.6,\,0.85$, and the cumulative weights are $0.5,\,0.8,\,0.95,\,1$. Pointers 1 and 2 fall into the first piece, 3 into the second, 4 into the third. New cloud: particle 1 twice, 2 once, 3 once, 4 dead.

**Which proposal?**

- *The prior*, $q=p(\mathbf z_t\mid\mathbf z_{t-1})$. Then $w_t\propto w_{t-1}\,p(\mathbf x_t\mid\mathbf z_t)$: move blindly, then judge. This is the **bootstrap filter** (in vision: *condensation*). You only need to *simulate* the dynamics, not to evaluate them. It is bad when the sensor is much sharper than the dynamics, for nearly all particles then land where the likelihood is zero.
- *The optimal one*, $q=p(\mathbf z_t\mid\mathbf z_{t-1},\mathbf x_t)$: look at the measurement *before* moving. The weight becomes $w_t\propto w_{t-1}\,p(\mathbf x_t\mid\mathbf z_{t-1})$, which does not depend on where the particle lands, so the draw adds no variance to the weights. It is available for discrete states, and for nonlinear dynamics with a *linear* Gaussian sensor.
- *In between:* take the Gaussian of a small EKF or UKF for each particle.

**Impoverishment** is the side effect: after resampling there are many copies of few ancestors. If the dynamics are noisy, the copies spread again. If a component is *constant* (an unknown parameter, a landmark), they never do, and the cloud collapses onto one value. Remedies: resample only when needed; add an MCMC move after resampling (*resample–move*); jitter with a kernel. The best remedy comes next. For the same reason, trust the marginal of the *recent* states, not the histories: go back far enough and all particles share one ancestor.

A by-product: the average unnormalized weight estimates $p(\mathbf x_t\mid\mathbf x_{1:t-1})$. The product over time is an *unbiased* estimate of the likelihood. So we can compare models and learn parameters.

**Localization.** A robot with a map, a distance sensor and no idea where it is. Start with particles everywhere. After one scan the cloud concentrates in all narrow corridors. After some metres, on two symmetric places. After a turn, on one. No Gaussian could have represented the middle act of this story.

#### Rao–Blackwellized particle filters

*Do not sample what you can integrate.* Split the hidden state into $(\mathbf r_t,\mathbf v_t)$ such that, given the path $\mathbf r_{1:t}$, the rest $\mathbf v$ can be handled *exactly*. Then a particle is a path plus a *distribution*:

$$
p(\mathbf r_{1:t},\mathbf v\mid\mathbf x_{1:t})=\underbrace{p(\mathbf r_{1:t}\mid\mathbf x_{1:t})}_{\text{particles}}\;\underbrace{p(\mathbf v\mid\mathbf r_{1:t},\mathbf x_{1:t})}_{\text{closed form}}
$$

> [!MATH]
> **Why it helps (Rao–Blackwell).** The law of total variance:
>
> $$\operatorname{var}[f(\mathbf r,\mathbf v)]=\operatorname{var}_{\mathbf r}\big[\mathbb E[f\mid\mathbf r]\big]+\mathbb E_{\mathbf r}\big[\operatorname{var}[f\mid\mathbf r]\big]\;\ge\;\operatorname{var}_{\mathbf r}\big[\mathbb E[f\mid\mathbf r]\big]$$
>
> The left side is the variance per sample if we sample both; the right side if we sample $\mathbf r$ and average over $\mathbf v$ exactly. Fewer sampled dimensions, less noise.

- **Switching linear systems** (P6.5): sample the regime sequence, run one Kalman filter per particle. The weight is the filter's predictive density $\mathcal N(\mathbf x_t\mid\hat{\mathbf x}_t,\mathbf S_t)$.
- **FastSLAM.** Here I redeem the promise of P6.5. Given the robot's path, the landmarks are independent by d-separation. So a particle is a path with $L$ small Kalman filters, one per landmark, instead of one filter with an $L\times L$ covariance. A measurement touches *one* of the small filters. The cost is linear in the number of particles, and at most $L$ per particle for copying (with a tree structure only $\log L$).

A joint particle filter over robot *and* map is hopeless: landmarks do not move, so nothing restores their diversity. In the experiment below (20 landmarks, 200 particles) it ends with *one single* surviving map and an error of $3.6$. The Rao–Blackwellized filter has an error of $0.76$, against $0.73$ for the exact Kalman solution.

### Step 4 — Algorithmic recipe

1. One dimension, invertible CDF: invert. Log-concave: ARS. Few dimensions: rejection or importance sampling with a *wide* proposal.
2. Always report $S_{\text{eff}}$. Work with log-weights and subtract the maximum before exponentiating.
3. Time series: bootstrap filter with systematic resampling at $S_{\text{eff}}\lt S/2$. If the cloud starves, improve the proposal before you add particles.
4. Search for a part of the state that can be integrated exactly.

```python
import numpy as np
from scipy.stats import norm
np.set_printoptions(precision=3, suppress=True)

# 1. Importance sampling: a rare event, and the curse of dimension
rng = np.random.default_rng(0); S = 10000
z = rng.normal(size=S); y = rng.normal(4, 1, S)
f = (y > 4)*np.exp(norm.logpdf(y) - norm.logpdf(y, 4, 1))
print(f"{norm.sf(4):.3g}  plain {(z > 4).mean():.3g}  "
      f"importance {f.mean():.3g} +- {f.std()/S**.5:.1g}")
# 3.17e-05  plain 0  importance 3.11e-05 +- 7e-07
# target N(0, I), proposal 20% too wide
for D in (1, 10, 50):
    X = 1.2*rng.normal(size=(100000, D)); lw = -.5*(X**2).sum(1)*(1 - 1/1.44)
    W = np.exp(lw - lw.max()); W /= W.sum()
    print(D, "ESS fraction", round(1/(W**2).sum()/1e5, 2),
          " rejection sampling accepts", round(1.2**-D, 4))
# 1 ESS fraction 0.95  rejection sampling accepts 0.8333
# 10 ESS fraction 0.61  rejection sampling accepts 0.1615
# 50 ESS fraction 0.08  rejection sampling accepts 0.0001

# 2. Particle filters on a linear-Gaussian model, where the Kalman filter knows the truth
def systematic(W, u):
    S = len(W); return np.minimum(np.searchsorted(np.cumsum(W), (u + np.arange(S))/S), S - 1)
print(systematic(np.array([.5, .3, .15, .05]), .4))            # [0 0 1 2]

def kalman(y, a, q, r):
    m, P, ll, out = 0., q/(1 - a*a), 0., []
    for t, yt in enumerate(y):
        if t: m, P = a*m, a*a*P + q
        s = P + r; ll += norm.logpdf(yt, m, s**.5); K = P/s
        m, P = m + K*(yt - m), (1 - K)*P; out.append(m)
    return np.array(out), ll

def particle_filter(y, a, q, r, S=500, proposal="prior", resample=True, seed=0):
    rng = np.random.default_rng(seed); lw = np.full(S, -np.log(S))
    ll, ess, mean = 0., [], []
    z = rng.normal(0, np.sqrt(q/(1 - a*a)), S)
    for t, yt in enumerate(y):
        if t and proposal == "optimal":                        # look at y first, then move
            lw += norm.logpdf(yt, a*z, np.sqrt(q + r)); K = q/(q + r)
            z = a*z + K*(yt - a*z) + np.sqrt((1 - K)*q)*rng.normal(size=S)
        else:                                                  # move blindly, then weigh
            if t: z = a*z + np.sqrt(q)*rng.normal(size=S)
            lw += norm.logpdf(yt, z, np.sqrt(r))
        c = lw.max(); W = np.exp(lw - c); ll += c + np.log(W.sum()); W /= W.sum()
        lw = np.log(W + 1e-300); ess.append(1/(W**2).sum()); mean.append(W @ z)
        if resample and ess[-1] < S/2:
            z, lw = z[systematic(W, rng.random())], np.full(S, -np.log(S))
    return np.array(mean), ll, np.array(ess)

rng = np.random.default_rng(0)
# an ordinary and a very sharp sensor
for r in (1., .01):
    z = [0.]
    for _ in range(99): z.append(.95*z[-1] + rng.normal())
    y = np.array(z) + np.sqrt(r)*rng.normal(size=100); km, kl = kalman(y, .95, 1., r)
    print("noise variance", r, " log-likelihood", round(kl, 1))
    variants = dict(SIS=dict(resample=False), bootstrap={}, optimal=dict(proposal="optimal"))
    for name, kw in variants.items():
        R = [particle_filter(y, .95, 1., r, seed=s, **kw) for s in range(10)]
        rm = np.sqrt(np.mean([(m - km)**2 for m, _, _ in R]))
        E = np.mean([e for _, _, e in R], 0)
        print("  %-9s error %.3f  loglik %.1f  ESS at t=5: %.0f, t=50: %.0f"
              % (name, rm, np.mean([l for _, l, _ in R]), E[4], E[49]))
# noise variance 1.0  log-likelihood -189.8
#   SIS       error 1.663  loglik -340.8  ESS at t=5: 34, t=50: 1
#   bootstrap error 0.053  loglik -190.3  ESS at t=5: 214, t=50: 162
#   optimal   error 0.045  loglik -190.0  ESS at t=5: 278, t=50: 333
# noise variance 0.01  log-likelihood -156.7
#   SIS       error 0.896  loglik -7316.8  ESS at t=5: 1, t=50: 1
#   bootstrap error 0.042  loglik -164.4  ESS at t=5: 21, t=50: 3
#   optimal   error 0.005  loglik -156.7  ESS at t=5: 483, t=50: 255

# 3. FastSLAM in one dimension: robot path by particles, landmarks by small Kalman filters
def slam(L=20, T=60, S=200, q=.04, r=.25, seed=0):
    rng = np.random.default_rng(seed); lm = rng.uniform(0, 10, L)
    u = np.where(np.arange(T) % 20 < 10, .8, -.8)
    path = np.cumsum(u + np.sqrt(q)*rng.normal(size=T))
    # relative positions
    I = rng.integers(L, size=T); Y = lm[I] - path + np.sqrt(r)*rng.normal(size=T)
    # exact: joint Kalman
    m = np.r_[0, np.full(L, 5.)]; P = np.diag(np.r_[0, np.full(L, 9.)])
    # joint particles
    X1, M = np.zeros(S), rng.normal(5, 3, (S, L))
    # Rao-Blackwellized
    X2, mu, V = np.zeros(S), np.full((S, L), 5.), np.full((S, L), 9.)
    for t in range(T):
        i = I[t]; m[0] += u[t]; P[0, 0] += q; H = np.zeros(L+1); H[0], H[1+i] = -1, 1
        K = P @ H/(H @ P @ H + r); m = m + K*(Y[t] - H @ m); P = P - np.outer(K, H @ P)
        X1 = X1 + u[t] + np.sqrt(q)*rng.normal(size=S)
        W = np.exp(-.5*(Y[t] - M[:, i] + X1)**2/r) + 1e-300
        j = systematic(W/W.sum(), rng.random())
        X1, M = X1[j], M[j]
        X2 = X2 + u[t] + np.sqrt(q)*rng.normal(size=S)
        s = V[:, i] + r; e = Y[t] + X2 - mu[:, i]; W = np.exp(-.5*e*e/s)/np.sqrt(s)
        k = V[:, i]/s
        mu[:, i] += k*e; V[:, i] *= 1 - k; j = systematic(W/W.sum(), rng.random())
        X2, mu, V = X2[j], mu[j], V[j]
    err = lambda est: np.sqrt(np.mean((est - lm)**2))
    return err(m[1:]), err(M.mean(0)), err(mu.mean(0)), len(np.unique(M[:, 0]))
print(np.mean([slam(seed=s) for s in range(20)], 0))
# Kalman, joint PF, RBPF, distinct maps left
# [0.734 3.64  0.762 1.   ]
```

With the ordinary sensor, resampling is everything and the proposal matters little. With the sharp one, the bootstrap filter wastes well over nine particles out of ten, and *looking before moving* keeps the cloud healthy at no extra cost.

### Step 5 — Cross-book synthesis

| Topic | Bishop §11.1, §13.3.4 | Murphy Ch. 23 | Goodfellow §17.1–17.2 |
|---|---|---|---|
| Basics | transformation, Box–Muller, rejection, ARS | the same, plus likelihood weighting | why sampling: cheap sums and gradients |
| Importance sampling | with the warning "arbitrarily wrong, with no diagnostic" | optimal $q^*$ derived; ESS | $q^*$ and the biased, self-normalized form; use in deep models |
| Particle filter | two pages, resampling at every step | complete: degeneracy, ESS, proposals, tracking, localization | — |
| Rao–Blackwell | — | switching systems, FastSLAM | — |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **A proposal with light tails.** Infinite variance, and the output looks calm.
> 2. **A high ESS as proof.** ESS is computed from the samples you have. If a whole mode was missed, all weights are nicely equal.
> 3. **Resampling at every step.** It costs diversity. Resample when $S_{\text{eff}}$ is low.
> 4. **Static parameters inside a particle state.** They collapse. Integrate them or move them by MCMC.
> 5. **Underflow.** Weights are products. Use logarithms.

Now test yourself.

> [!CHECKPOINT]
>
> 1. You need 10 times less Monte Carlo error. How many more samples? *(100 times.)*
> 2. Rejection sampling with the prior as proposal: which $M$, and which acceptance probability? *($M$ is the maximum of the likelihood; accept with $p(\mathcal D\mid\boldsymbol\theta)/p(\mathcal D\mid\hat{\boldsymbol\theta})$. Poor when the data are informative.)*
> 3. Why does the optimal proposal add no variance? *(The weight $p(\mathbf x_t\mid\mathbf z_{t-1})$ is known before the particle moves.)*
> 4. Weights $(0.7,0.1,0.1,0.1)$: what is $S_{\text{eff}}$? *($1/(0.49+0.03)=1.92$. Below $S/2=2$, so resample.)*

---

## P6.10 — Markov Chain Monte Carlo

### Step 1 — Intuition

You want to know how people in a dark city distribute over its districts. You cannot draw a random inhabitant, since you have no register. But you can *walk*. At every corner you look at the next house and decide: if more people live there, go; if fewer, go only sometimes. With the right rule for "sometimes", the time that you spend in each district becomes proportional to its population.

That is **Markov chain Monte Carlo** (MCMC). It needs no envelope, no global proposal and no normalizing constant, only *comparisons* between neighbouring points. The price: consecutive samples resemble each other, and nobody rings a bell when you have walked long enough.

In P6.4 the transition matrix was given and we asked for its stationary distribution. Now we turn the question around: *the stationary distribution $p$ is given; design the transitions.*

### Step 2 — Visual mental model

![Random-walk Metropolis vs Hamiltonian Monte Carlo](figures/fig16_mcmc_rwmh_vs_hmc.png)

*Two samplers on the same narrow, tilted Gaussian. Left: random-walk Metropolis takes small blind steps and diffuses. Right: Hamiltonian Monte Carlo uses the gradient and glides along the valley. The right panel needs 18 proposals where the left one spends 180 steps.*

```
  too small a step            about right                 too large a step
  ──────────────              ──────────────              ──────────────
      ~~~~/~~~~~~~            /\  /\/\   /\                ____      ______
   ~~/                       /  \/    \/\/  \  /          |    |____|
  accepts 98%, crawls        accepts ~ 25–45%             accepts 2%, sticks
```

### Step 3 — Full development

#### What the chain must satisfy

Let $T(\mathbf z\to\mathbf z')$ be the probability (density) of moving from $\mathbf z$ to $\mathbf z'$. We need two things.

1. **Invariance:** $\sum_{\mathbf z}p(\mathbf z)\,T(\mathbf z\to\mathbf z')=p(\mathbf z')$. Once distributed as $p$, always distributed as $p$.
2. **Ergodicity:** from every start, the chain converges to $p$. For this it must be able to reach every region (irreducible) and must not cycle (aperiodic).

A sufficient condition for invariance, easy to check, is **detailed balance**:

$$
\boxed{\;p(\mathbf z)\,T(\mathbf z\to\mathbf z')=p(\mathbf z')\,T(\mathbf z'\to\mathbf z)\;}
$$

Sum over $\mathbf z$; the right side becomes $p(\mathbf z')\sum_{\mathbf z}T(\mathbf z'\to\mathbf z)=p(\mathbf z')$. ∎ In words: the traffic between any two places is the same in both directions.

*Combining moves.* If $T_1$ and $T_2$ both leave $p$ invariant, so does choosing one at random, and so does applying one after the other. (The sequence need not satisfy detailed balance, and it does not have to.) So we may design many simple moves, each perhaps not ergodic alone, and mix them.

#### Metropolis–Hastings

At $\mathbf z$, propose $\mathbf z'\sim q(\mathbf z'\mid\mathbf z)$. Accept with probability

$$
\boxed{\;A(\mathbf z\to\mathbf z')=\min\left(1,\;\frac{\tilde p(\mathbf z')\,q(\mathbf z\mid\mathbf z')}{\tilde p(\mathbf z)\,q(\mathbf z'\mid\mathbf z)}\right)\;}
$$

If rejected, *stay, and count the old point once more*. Only the ratio $\tilde p(\mathbf z')/\tilde p(\mathbf z)$ appears, so $Z$ cancels. For a symmetric proposal the $q$'s cancel as well (*Metropolis*, 1953); the general form with the correction is by Hastings (1970).

> [!MATH]
> **Proof of detailed balance.** For $\mathbf z\ne\mathbf z'$ the transition probability is $T(\mathbf z\to\mathbf z')=q(\mathbf z'\mid\mathbf z)A(\mathbf z\to\mathbf z')$. Therefore
>
> $$p(\mathbf z)\,q(\mathbf z'\mid\mathbf z)\,A(\mathbf z\to\mathbf z')=\min\big(p(\mathbf z)\,q(\mathbf z'\mid\mathbf z),\;p(\mathbf z')\,q(\mathbf z\mid\mathbf z')\big)$$
>
> The right side does not change if we exchange $\mathbf z$ and $\mathbf z'$. So neither does the left. For $\mathbf z=\mathbf z'$ there is nothing to show. ∎

*By hand.* Three states with $p=(0.2,0.3,0.5)$; propose one of the other two with probability $\frac12$ each. From 3 to 1: $\frac12\cdot\frac{0.2}{0.5}=0.2$. All moves:

$$
\mathbf T=\begin{pmatrix}0&\frac12&\frac12\\ \frac13&\frac16&\frac12\\ \frac15&\frac3{10}&\frac12\end{pmatrix}
$$

Traffic $1\to3$: $0.2\cdot\frac12=0.1$. Traffic $3\to1$: $0.5\cdot0.2=0.1$. Balanced. The diagonal entries $\frac16$ and $\frac12$ come from *rejections*. If you forget to count them, the answer is wrong.

#### The trouble with walking blindly

The common proposal is $\mathcal N(\mathbf z'\mid\mathbf z,s^2\mathbf I)$: **random-walk Metropolis**. Consider a Gaussian target whose narrowest width is $\sigma_{\min}$ and whose widest is $\sigma_{\max}$.

- To be accepted, a step must fit into the narrow direction: $s\sim\sigma_{\min}$.
- A random walk of $n$ steps gets only $s\sqrt n$ far. To cross the wide direction it needs
$$
n\;\sim\;(\sigma_{\max}/\sigma_{\min})^2
$$

A valley ten times longer than wide costs a hundred steps for *one* new independent sample. This square is the central enemy of the module.

*Tuning.* Acceptance near $100\%$ means that you crawl, near $0\%$ that you stand. Theory for Gaussian targets in high dimension: the best acceptance rate is $0.234$, reached with the proposal covariance $\frac{2.38^2}D\boldsymbol\Sigma$; in one dimension about $0.44$. Practical rule: between $25\%$ and $45\%$. The shape matters as much as the scale. Estimate $\boldsymbol\Sigma$ from a pilot run or from the inverse Hessian at the mode.

*Adapting on the fly* breaks the Markov property, because the kernel then depends on the past. It is allowed if the adaptation fades out. The safe way: adapt during burn-in, then freeze.

#### Gibbs sampling

Choose one variable (or cycle through them) and draw it from its **full conditional**, given the current values of all others:

$$
z_i\sim p(z_i\mid\mathbf z_{-i})=p(z_i\mid\text{Markov blanket of }z_i)
$$

> [!MATH]
> **Gibbs is Metropolis–Hastings that never rejects.** The proposal is $q(\mathbf z'\mid\mathbf z)=p(z_i'\mid\mathbf z_{-i})$ with $\mathbf z'_{-i}=\mathbf z_{-i}$. Then
>
> $$\frac{p(\mathbf z')\,q(\mathbf z\mid\mathbf z')}{p(\mathbf z)\,q(\mathbf z'\mid\mathbf z)}=\frac{p(z_i'\mid\mathbf z_{-i})\,p(\mathbf z_{-i})\;p(z_i\mid\mathbf z_{-i})}{p(z_i\mid\mathbf z_{-i})\,p(\mathbf z_{-i})\;p(z_i'\mid\mathbf z_{-i})}=1$$

No tuning, no rejection. It is ergodic if all conditionals are positive everywhere. (Counterexample: probability mass on two diagonal squares that touch only at a corner. No axis-parallel move leads from one to the other.)

*Example: Ising.* With coupling $J$ and field $h_i$,

$$
p(x_i=+1\mid\mathbf x_{-i})=\sigma\Big(2J\sum_{j\sim i}x_j+2h_i\Big)
$$

Compare mean field: the same formula with *averages* of the neighbours, and ICM: the same with "take the more probable value".

*Example: Gaussian mixtures.* With conjugate priors, alternate: assignments $z_n\sim\mathrm{Cat}(r_{n1},\dots,r_{nK})$; weights from a Dirichlet; means from Gaussians; covariances from inverse Wisharts, all "prior plus counts". It is EM with dice: both the E-step and the M-step draw a sample instead of computing an average or a maximum. (This two-block form is called *data augmentation*, or imputation–posterior.)

**Label switching.** The posterior of a mixture has $K!$ equal modes. A chain that mixes well visits them all, and the average of "$\mu_1$" is then the same meaningless number for every component. Do not repair the chain; ask better questions. "Are points $i$ and $j$ in the same cluster?" does not depend on names.

**When Gibbs crawls.** It moves parallel to the axes, with steps of the *conditional* width. For a two-dimensional Gaussian with correlation $\rho$, one sweep gives $z_1'=\rho^2z_1+\text{noise}$: the correlation between sweeps is $\rho^2$. With $\rho=0.99$ one hundred sweeps are worth one independent sample. (Do you recognize $\rho^2$? It was the convergence rate of mean field in P6.7. Same coordinates, same problem.) Four remedies:

- **Blocking.** Draw correlated variables *together*. In an HMM: sample the whole path at once with forward filtering, backward sampling (P6.4).
- **Collapsing.** Integrate variables out (next heading).
- **Over-relaxation.** Move to the opposite side of the conditional mean: $z_i'=\mu_i+\alpha(z_i-\mu_i)+\sigma_i\sqrt{1-\alpha^2}\,\nu$ with $-1\lt\alpha\lt0$. Mean and variance stay right, and the motion becomes directed.
- **Auxiliary variables.** Below.

#### Collapsed Gibbs sampling

By Rao–Blackwell (P6.9): what you can integrate, do not sample. For a mixture with a symmetric Dirichlet prior $\mathrm{Dir}(\alpha/K,\dots,\alpha/K)$ and conjugate components, remove $\boldsymbol\pi$ and all $\boldsymbol\theta_k$. Only the assignments remain.

> [!MATH]
> **The collapsed conditional.** Integrate the weights out: $p(\mathbf z)=\frac{\Gamma(\alpha)}{\Gamma(N+\alpha)}\prod_k\frac{\Gamma(N_k+\alpha/K)}{\Gamma(\alpha/K)}$. Divide by the same expression without point $i$. With $\Gamma(x+1)=x\Gamma(x)$ almost everything cancels:
>
> $$p(z_i=k\mid\mathbf z_{-i})=\frac{N_{k,-i}+\alpha/K}{N-1+\alpha}$$
>
> Multiply by the predictive density of the point under the points now in cluster $k$:
>
> $$\boxed{\;p(z_i=k\mid\mathbf z_{-i},\mathbf X)\;\propto\;\Big(N_{k,-i}+\frac\alpha K\Big)\;p(\mathbf x_i\mid\{\mathbf x_j:z_j=k,\,j\ne i\})\;}$$
>
> Popularity times fit.

You have seen this three times already: for LDA (P5.9) with $\frac{(n_{dk}+\alpha)(n_{kw}+\beta)}{n_k+V\beta}$, with $K\to\infty$ as the Chinese restaurant process (P5.10), and now with the reason why it is allowed: each step is a Gibbs step on the integrated joint, so it leaves the exact posterior invariant. The implementation is always the same: *remove the point from the counts, compute $K$ numbers, draw, add it back.*

Collapsing couples all assignments, so the algorithm becomes sequential. For huge data an uncollapsed sampler that runs in parallel can win on the clock.

#### Slice sampling

To sample from $\tilde p(z)$ is to sample *uniformly from the area under its graph* and forget the height. So alternate two uniform draws: a height $u\sim\mathcal U(0,\tilde p(z))$; then a new $z$, uniform on the **slice** $\{z:\tilde p(z)>u\}$.

The slice is found by *stepping out*: put an interval of width $w$ randomly around the current point and extend each end in steps of $w$ until it is outside. Then draw uniformly; if you miss the slice, shrink the interval to that point (always keeping the current $z$ inside) and try again.

There are no rejections, and a bad $w$ costs only a few evaluations: with $w$ too small, stepping out takes longer; too large, shrinking does. For one-dimensional conditionals inside a Gibbs sampler it is the most carefree tool.

#### Hamiltonian Monte Carlo

The square $(\sigma_{\max}/\sigma_{\min})^2$ comes from *forgetting the direction* at every step. Give the particle a memory: momentum.

Write $p(\mathbf z)=\frac1Ze^{-E(\mathbf z)}$. Imagine a frictionless puck on the landscape $E$. Add an auxiliary momentum $\mathbf r\sim\mathcal N(\mathbf 0,\mathbf I)$ and define the total energy

$$
H(\mathbf z,\mathbf r)=E(\mathbf z)+\tfrac12\lVert\mathbf r\rVert^2,\qquad p(\mathbf z,\mathbf r)\propto e^{-H(\mathbf z,\mathbf r)}
$$

The two are independent under the joint, so dropping $\mathbf r$ gives back $p(\mathbf z)$. Now let nature move the puck:

$$
\frac{d\mathbf z}{d\tau}=\frac{\partial H}{\partial\mathbf r}=\mathbf r,\qquad\frac{d\mathbf r}{d\tau}=-\frac{\partial H}{\partial\mathbf z}=-\nabla E(\mathbf z)
$$

> [!MATH]
> **Why this motion leaves $p(\mathbf z,\mathbf r)$ invariant.** Three properties.
>
> *Energy is conserved:* $\frac{dH}{d\tau}=\sum_i\frac{\partial H}{\partial z_i}\frac{\partial H}{\partial r_i}-\frac{\partial H}{\partial r_i}\frac{\partial H}{\partial z_i}=0$. So the density $e^{-H}$ is constant along the path.
>
> *Volume is conserved* (Liouville): the divergence of the flow is $\sum_i\frac{\partial}{\partial z_i}\frac{\partial H}{\partial r_i}-\frac{\partial}{\partial r_i}\frac{\partial H}{\partial z_i}=0$. So no Jacobian appears.
>
> *It is reversible:* flip the sign of $\mathbf r$ and the particle runs back the same way.
>
> Same density, same volume: probability is transported without distortion.

The energy level never changes along a path, so the motion alone is not ergodic. Therefore *draw a fresh momentum* before every path. That is a Gibbs step on $\mathbf r$.

A computer must take finite steps. Ordinary Euler integration spirals outward. The **leapfrog** scheme keeps two of the three properties *exactly*:

$$
\mathbf r\leftarrow\mathbf r-\tfrac\epsilon2\nabla E(\mathbf z),\qquad\mathbf z\leftarrow\mathbf z+\epsilon\,\mathbf r,\qquad\mathbf r\leftarrow\mathbf r-\tfrac\epsilon2\nabla E(\mathbf z)
$$

Every line changes one block by a function of the *other*. Such a map is a shear, with determinant 1. And it is symmetric in time. Only the energy is slightly wrong, by $O(\epsilon^2)$. We repair this with a Metropolis step at the end of $L$ leapfrogs:

$$
\boxed{\;A=\min\big(1,\;e^{H(\mathbf z,\mathbf r)-H(\mathbf z^*,\mathbf r^*)}\big)\;}
$$

*By hand.* $E=\frac12z^2$, start $z=1,\,r=0$, so $H=0.5$. One step with $\epsilon=0.5$: $r=-0.25$; $z=0.875$; $r=-0.25-0.21875=-0.46875$. Now $H=0.3828+0.1099=0.4927$. The exact path gives $\cos0.5=0.8776$ and $-\sin0.5=-0.479$. Not bad for one step, and since $H$ fell, the point is accepted for sure.

**The gain.** Stability needs $\epsilon\lesssim\sigma_{\min}$, as before. But the path is *directed*: to cross the wide direction takes $L\sim\sigma_{\max}/\sigma_{\min}$ steps, and not the square. In high dimension the cost of an independent sample grows like $D^{5/4}$, against $D^2$ for the random walk.

**Tuning.** Two knobs: $\epsilon$ (aim at an acceptance around $0.65$–$0.8$) and $L$. Vary $\epsilon$ a little at random, since otherwise a path may be exactly periodic and return to its start. The **No-U-Turn Sampler** (NUTS) sets $L$ automatically: run until the path begins to come back. It is the engine of Stan and PyMC. HMC needs gradients, so discrete variables must be summed out. And like every local method it cannot jump between separated modes.

#### How long is long enough?

**Burn-in.** The first samples remember the start. Discard them. The time to forget is governed by the second-largest eigenvalue $\lambda_2$ of $\mathbf T$: the error shrinks like $\lvert\lambda_2\rvert^t$. Chains with a *bottleneck* (two regions with a tiny probability of crossing) have $\lambda_2\approx1$.

**Autocorrelation** and **effective sample size.** Let $\rho_t$ be the correlation between samples at distance $t$. The variance of a mean over $S$ dependent samples is

$$
\operatorname{var}[\hat f]\approx\frac{\operatorname{var}[f]}S\Big(1+2\sum_{t\ge1}\rho_t\Big)\qquad\Longrightarrow\qquad\boxed{\;S_{\text{eff}}=\frac S{1+2\sum_{t\ge1}\rho_t}\;}
$$

If $\rho_t=\phi^t$, this is $S\,\frac{1-\phi}{1+\phi}$. For the Gibbs sampler with $\rho=0.99$: $\phi=0.98$, and $20{,}000$ sweeps are worth $201$ independent samples. Measured below: $181$. **Thinning** (keep every $k$th sample) saves memory. It does not improve the estimate; it throws information away.

**The Gelman–Rubin diagnostic.** Run several chains from *widely scattered* starts. If they have forgotten the starts, the variance between chains agrees with the variance within them. With $C$ chains of length $S$, chain means $\bar y_c$ and grand mean $\bar y$:

$$
B=\frac S{C-1}\sum_c(\bar y_c-\bar y)^2,\quad W=\frac1C\sum_cs_c^2,\quad\hat V=\frac{S-1}SW+\frac1SB,\qquad\boxed{\;\hat R=\sqrt{\hat V/W}\;}
$$

$W$ is too small if the chains have not seen everything; $\hat V$ is too large if they started too widely. When both agree, $\hat R\approx1$. Demand $\hat R\lt1.01$ for everything that you report.

> [!PITFALL]
> **All diagnostics can prove failure, never success.** If all chains sit in the same mode, $\hat R=1.00$ and all plots look beautiful, although half of the probability is missing. Look at trace plots, use scattered starts, and think about where other modes could be.

#### Separated modes: use temperature

The trouble with modes: a local walker must cross a desert of low probability. Goodfellow adds: as a model learns sharper distributions, its deserts become drier, so sampling gets harder *because* learning succeeds.

Idea: replace $p$ by $p^\beta$, with an inverse temperature $\beta=1/T$. At high temperature ($\beta\to0$) the landscape is flat, and walking is easy.

**Simulated annealing** uses this for *optimization*. To minimize $f$, run Metropolis on $e^{-f(\mathbf z)/T}$ and lower $T$ slowly to $0$. Uphill moves are accepted with $e^{-\Delta f/T}$: often at first, and hardly ever at the end. With a cooling schedule of $T_k\propto1/\ln k$ the global optimum is guaranteed, but no one has that much time. In practice take $T_k=T_0c^k$ with $c$ just below $1$, without a guarantee. (At $T=0$ from the start it is ICM.)

**Parallel tempering** is for *sampling*. Run chains at $1=\beta_1>\beta_2>\dots>\beta_K$ at the same time. Now and then propose to swap the states of neighbours $k$ and $l$, and accept with

$$
\min\Big(1,\;\exp\big\{(\beta_k-\beta_l)\,[\ln\tilde p(\mathbf z_l)-\ln\tilde p(\mathbf z_k)]\big\}\Big)
$$

This is Metropolis–Hastings on the product space, so the cold chain samples exactly from $p$. The hot chains explore, and good finds trickle down.

**Swendsen–Wang** treats the Ising model near its critical point, where single flips are hopeless because whole continents must turn. Put a *bond* between equal neighbours with probability $1-e^{-2J}$ (this is an auxiliary variable). Then flip every connected cluster as a whole with probability $\frac12$. It works for attractive couplings only.

#### The normalizing constant

MCMC works without $Z$. But the evidence *is* a $Z$, and we want it for model comparison.

*The trap:* the harmonic mean, $1/p(\mathcal D)\approx\frac1S\sum_s1/p(\mathcal D\mid\boldsymbol\theta^{(s)})$ with posterior samples. The formula is correct and its variance is usually infinite. Radford Neal called it "the worst Monte Carlo method ever".

*The method:* **annealed importance sampling** (AIS). Go from an easy $\tilde p_0$ (known $Z_0$, for example the prior) to the target $\tilde p_K$ through $\tilde p_k=\tilde p_0^{1-\beta_k}\tilde p_K^{\beta_k}$, with $0=\beta_0\lt\dots\lt\beta_K=1$. Draw $\mathbf z_1\sim p_0$; then for $k=1,\dots,K-1$ let $\mathbf z_{k+1}$ come from $\mathbf z_k$ by a few MCMC steps that leave $p_k$ invariant. The weight is

$$
w=\prod_{k=1}^K\frac{\tilde p_k(\mathbf z_k)}{\tilde p_{k-1}(\mathbf z_k)},\qquad\mathbb E[w]=\frac{Z_K}{Z_0}
$$

> [!MATH]
> **Why it is right, although the chains never reach equilibrium.** AIS is ordinary importance sampling on the *path* $(\mathbf z_1,\dots,\mathbf z_K)$. The proposal is $p_0(\mathbf z_1)\prod_{k=1}^{K-1}T_k(\mathbf z_k\to\mathbf z_{k+1})$. As target take the path run backwards: $p_K(\mathbf z_K)\prod_{k=1}^{K-1}\tilde T_k(\mathbf z_{k+1}\to\mathbf z_k)$ with the reversed kernel $\tilde T_k(\mathbf z'\to\mathbf z)=T_k(\mathbf z\to\mathbf z')\,\tilde p_k(\mathbf z)/\tilde p_k(\mathbf z')$. Its last coordinate has the distribution $p_K$. In the ratio of the unnormalized versions all $T_k$ cancel, and what remains is
>
> $$\frac{\tilde p_K(\mathbf z_K)}{\tilde p_0(\mathbf z_1)}\prod_{k=1}^{K-1}\frac{\tilde p_k(\mathbf z_k)}{\tilde p_k(\mathbf z_{k+1})}=\prod_{k=1}^K\frac{\tilde p_k(\mathbf z_k)}{\tilde p_{k-1}(\mathbf z_k)}=w\qquad∎$$

One big, hopeless importance-sampling step has become many small, harmless ones.

#### MCMC or variational inference?

| | Variational (P6.7, P6.8) | MCMC |
|---|---|---|
| Error | systematic; does not vanish with more time | vanishes like $1/\sqrt{S_{\text{eff}}}$ |
| Speed | fast; scales to millions with mini-batches | slow; every step wants all data (with exceptions such as stochastic-gradient Langevin methods) |
| When to stop | bound stops rising | hard to know |
| Uncertainty | too small | right, if the chain has mixed |
| Use it when | many data, prediction matters | uncertainty itself is the result |

They cooperate well: use a variational solution as start and as proposal shape for the sampler.

### Step 4 — Algorithmic recipe

1. Continuous and differentiable: HMC/NUTS. Discrete or conjugate: Gibbs, blocked or collapsed. A stubborn one-dimensional conditional: slice sampling.
2. Work with $\ln\tilde p$. Rescale the parameters so that all widths are similar.
3. At least four chains from scattered starts. Discard the first half.
4. Report $\hat R$ and $S_{\text{eff}}$ for each quantity, then the estimate with its error $\sqrt{\operatorname{var}[f]/S_{\text{eff}}}$.
5. Several modes: tempering. Evidence: AIS.

```python
import itertools, numpy as np
np.set_printoptions(precision=3, suppress=True)

# sum autocorrelations in pairs until they turn negative
def ess(x):
    x = x - x.mean(); n = len(x); f = np.fft.rfft(x, 2*n); r = np.fft.irfft(f*f.conj())[:n]
    r /= r[0]
    g = r[:n//2*2:2] + r[1:n//2*2:2]; k = np.argmax(g < 0) if (g < 0).any() else len(g)
    return n/(2*g[:k].sum() - 1)
def rhat(C):                                                   # rows are chains
    n = C.shape[1]; W = C.var(1, ddof=1).mean(); B = n*C.mean(1).var(ddof=1)
    return np.sqrt(((n - 1)/n*W + B/n)/W)
def metropolis(logp, x, s, S, rng):
    x = np.array(x, float); l, out, acc = logp(x), np.empty((S, len(x))), 0
    for t in range(S):
        y = x + s*rng.normal(size=len(x)); ly = logp(y)
        if np.log(rng.random()) < ly - l: x, l, acc = y, ly, acc + 1
        # a rejection repeats the old state
        out[t] = x
    return out, acc/S
def hmc(logp, grad, x, eps, L, S, rng):
    x = np.array(x, float); out, acc = np.empty((S, len(x))), 0
    for t in range(S):
        r = rng.normal(size=len(x)); y, h0 = x, r @ r/2 - logp(x)
        e = eps*rng.uniform(.8, 1.2)
        r = r + e/2*grad(y)
        for i in range(L):
            y = y + e*r; r = r + (e if i < L - 1 else e/2)*grad(y)
        if np.log(rng.random()) < h0 - (r @ r/2 - logp(y)): x, acc = y, acc + 1
        out[t] = x
    return out, acc/S

# 0. The three-state example
T = np.array([[0, 1/2, 1/2], [1/3, 1/6, 1/2], [1/5, 3/10, 1/2]])
print(np.array([.2, .3, .5]) @ T)
# [0.2 0.3 0.5]

# 1. Gibbs on a Gaussian with correlation 0.99: measured and predicted effective sample size
rng = np.random.default_rng(0); rho, S = .99, 20000; g, x = np.empty((S, 2)), np.zeros(2)
for t in range(S):
    for i in (0, 1): x[i] = rho*x[1-i] + np.sqrt(1 - rho**2)*rng.normal()
    g[t] = x
print("Gibbs ESS", ess(g[:, 0]).round(), " theory", round(S*(1 - rho**2)/(1 + rho**2)))
# 181  theory 201

# 2. Twenty dimensions, widths from 0.05 to 1: equal budget of 50,000 steps each
sd = np.linspace(.05, 1, 20); logp = lambda x: -.5*((x/sd)**2).sum()
grad = lambda x: -x/sd**2
for s in (.02, .1):
    c, a = metropolis(logp, np.zeros(20), s, 50000, rng)
    print("RWM", s, "accept %.2f, ESS %.0f" % (a, ess(c[:, -1])))
c, a = hmc(logp, grad, np.zeros(20), .07, 25, 2000, rng)
print("HMC accept %.2f, ESS %.0f" % (a, ess(c[:, -1])))
# RWM 0.02 accept 0.82, ESS 10 | RWM 0.1 accept 0.29, ESS 22 | HMC accept 0.84, ESS 1938

# 3. Two modes with weights 0.3 and 0.7: R-hat raises the alarm, tempering solves it
lp = lambda x: np.logaddexp(np.log(.3) - .5*(x + 5)**2, np.log(.7) - .5*(x - 5)**2)
C = np.array([metropolis(lambda x: lp(x[0]), [m], 1., 5000, rng)[0][1000:, 0]
              for m in (-8, -4, 4, 8)])
print("single chains: Rhat %.2f, share of the right mode" % rhat(C), (C > 0).mean(1))
def tempering(beta, S, rng):
    x = np.zeros(len(beta)); l = lp(x); out = np.empty(S)
    for t in range(S):
        y = x + rng.normal(size=len(x))/np.sqrt(beta); ly = lp(y)
        ok = np.log(rng.random(len(x))) < beta*(ly - l)
        x, l = np.where(ok, y, x), np.where(ok, ly, l)
        k = rng.integers(len(x) - 1); j = [k, k + 1]
        if np.log(rng.random()) < (beta[k] - beta[k+1])*(l[k+1] - l[k]):
            x[j], l[j] = x[j[::-1]], l[j[::-1]]
        out[t] = x[0]
    return out
C = np.array([tempering(np.array([1, .3, .1, .03]), 5000, np.random.default_rng(i))[1000:]
              for i in range(4)])
print("tempering:     Rhat %.2f, share of the right mode" % rhat(C), (C > 0).mean(1))
# single chains: Rhat 5.79, share of the right mode [0. 0. 1. 1.]
# tempering:     Rhat 1.01, share of the right mode [0.722 0.707 0.616 0.696]

# 4. Annealed importance sampling: ln Z of a 4 x 4 Ising model, against enumeration
n = 4
E = [(n*i+j, n*i+j+1) for i in range(n) for j in range(n-1)]
E += [(j, j+n) for j in range(n*n-n)]
score = lambda x: sum(x[:, a]*x[:, b] for a, b in E)
nbr = [[b if a == i else a for a, b in E if i in (a, b)] for i in range(16)]
states = np.array(list(itertools.product([-1, 1], repeat=16)))      # all 65,536
exact = np.log(np.exp(1.0*score(states)).sum())
def ais(J, K, R, rng):
    # beta = 0: independent coins, Z0 = 2^16
    x = rng.choice([-1, 1], size=(R, 16)); lw = np.zeros(R)
    for k in range(1, K + 1):
        lw += J/K*score(x)
        for i in range(16):
            up = 1/(1 + np.exp(-2*J*k/K*x[:, nbr[i]].sum(1)))
            x[:, i] = np.where(rng.random(R) < up, 1, -1)
    c = lw.max(); W = np.exp(lw - c)
    return 16*np.log(2) + c + np.log(W.mean()), W.sum()**2/(W**2).sum()
print("exact ln Z %.3f" % exact)
for K in (1, 20, 100):
    print("K = %3d  ln Z %.3f  weight ESS %.0f of 1000" % (K, *ais(1.0, K, 1000, rng)))
# exact ln Z 24.818
# K =   1  ln Z 20.463  weight ESS 2 of 1000
# K =  20  ln Z 24.557  weight ESS 73 of 1000
# K = 100  ln Z 24.834  weight ESS 595 of 1000
```

Read block 2 twice. Both samplers had the same budget, and HMC returned almost ninety times more information. (So small an ESS as 22 is itself a noisy number; with another seed I got a factor of thirty.) And in block 3 every single chain looks perfectly healthy. Only the comparison of *several* chains shows the disaster.

### Step 5 — Cross-book synthesis

| Topic | Bishop §11.2–11.6 | Murphy Ch. 24 | Goodfellow Ch. 17 |
|---|---|---|---|
| Theory | detailed balance, proof in two lines | proof by cases, mixing time, conductance | eigenvalues of the transition matrix |
| Gibbs | principle, over-relaxation, blocking | Ising, GMM, collapsed, hierarchical models, BUGS | block Gibbs for energy-based models |
| Beyond | slice; *HMC derived in full* | Swendsen–Wang, probit with auxiliary variables; HMC in one paragraph | tempering; depth may help mixing |
| Diagnostics | — | burn-in, $\hat R$, ACF, ESS | "we usually do not know whether a chain has mixed" |
| Partition function | ratios, chaining | AIS, and a warning about the harmonic mean | (Ch. 18) AIS and bridge sampling |

Bishop for HMC, Murphy for practice.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Dropping rejected steps.** A rejection repeats the old state. Without the repetition the chain has the wrong distribution.
> 2. **Forgetting the Hastings correction** with asymmetric proposals, for example a log-normal step for a positive variable.
> 3. **Maximizing the acceptance rate.** Step size zero accepts everything.
> 4. **One chain, one plot, one conclusion.**
> 5. **Averaging the parameters of mixture components** over a chain with label switching.
> 6. **Using a sampler near a phase transition** and stopping early. Early samples of a Potts model look like natural image segments. They are not samples of the model but snapshots of a chain that has not converged.

Now test yourself.

> [!CHECKPOINT]
>
> 1. From $\mathbf z$ with $\tilde p=4$ you propose $\mathbf z'$ with $\tilde p=1$, symmetric proposal. Acceptance? *($\frac14$.)*
> 2. An AR(1)-like chain has lag-one correlation $0.9$. What are $10{,}000$ samples worth? *($10{,}000\cdot\frac{0.1}{1.9}=526$.)*
> 3. Why must the momentum be redrawn in HMC? *(Otherwise $H$ stays constant and only one energy shell is visited.)*
> 4. Which property of leapfrog removes the Jacobian from the acceptance rule? *(Volume preservation: each substep is a shear.)*
> 5. What do Gibbs, ICM and mean field have in common, and what differs? *(All update one variable from its Markov blanket: with a sample, with the maximum, with an average.)*

---

## P6.11 — Learning the Graph, and Learning What Arrows Mean

### Step 1 — Intuition

So far someone gave us the graph. Now we have only a table of data and ask two questions. They sound alike and are very different.

1. *Which graph describes the data well?* That is statistics: find the dependencies that are direct.
2. *What will happen if I intervene?* That is causality.

Barometer and storm are linked. For question 1 an edge between them is fine, in either direction. But if you turn the needle of the barometer by hand, no storm will come. The data table alone cannot tell you this. You need an assumption about *mechanisms*, and the graph is the language in which you state it.

### Step 2 — Visual mental model

```
  SEEING:  p(y | x)                      DOING:  p(y | do(x))

       F                                      F
      ↙ ↘                                       ↘
     X → Y                                  X → Y        all arrows INTO X are cut:
                                            ▲            my hand decides, not F
  X carries news about F                    hand
```

```
  THE SEARCH SPACE                           one class, three DAGs, no data can separate them
  nodes   DAGs
    3     25                                 X → Y → Z
    5     29,281                             X ← Y ← Z     =   X — Y — Z     (a PDAG)
    6     3,781,503                          X ← Y → Z
   10     about 4·10^18                      X → Y ← Z     =   a class of its own
```

### Step 3 — Full development

#### Quick looks: relevance and dependency networks

*Relevance network:* draw an edge wherever the mutual information $\mathbb I(x_s;x_t)$ exceeds a threshold. It is nearly always too dense, since in a chain $A\to B\to C$ the ends are dependent as well. Correlation does not distinguish direct from indirect.

*Dependency network:* predict every variable from all others with a sparse regression ($\ell_1$) and connect it to the chosen predictors. That estimates Markov blankets. It is fast and good for a first look, although the separate conditionals need not fit together into one joint distribution.

#### The best tree: Chow–Liu

For trees the optimal structure can be found *exactly and quickly*. This is a small miracle, and the proof is short.

> [!MATH]
> **Likelihood = sum of mutual informations.** A tree distribution can be written symmetrically:
>
> $$p(\mathbf x\mid T)=\prod_tp(x_t)\prod_{(s,t)\in T}\frac{p(x_s,x_t)}{p(x_s)\,p(x_t)}$$
>
> For a fixed tree, the maximum-likelihood tables are the empirical frequencies. Insert them, take logs and average over the data:
>
> $$\frac1N\ln p(\mathcal D\mid T)=-\sum_t\hat{\mathbb H}(x_t)+\sum_{(s,t)\in T}\hat{\mathbb I}(x_s;x_t)$$
>
> The first sum does not depend on the tree. ∎

So: *compute all pairwise mutual informations and find the **maximum-weight spanning tree**.* Kruskal's algorithm: go through the edges from heavy to light, and take each one that does not close a cycle. Cost $O(ND^2)$ for counting plus $O(D^2\ln D)$.

*By hand.* Informations: $(1,2){:}\,0.30$, $(2,3){:}\,0.25$, $(1,3){:}\,0.20$, $(3,4){:}\,0.15$, $(2,4){:}\,0.10$, $(1,4){:}\,0.05$. Take $(1,2)$, take $(2,3)$, *skip* $(1,3)$ because of the cycle, take $(3,4)$. Finished. The skipped edge is precisely the indirect dependence that fools the relevance network: in the chain $1-2-3$, $\mathbb I(1;3)\le\min(\mathbb I(1;2),\mathbb I(2;3))$.

All trees have equally many parameters if the variables have equally many states, so there is no overfitting *between* trees. With a penalty for each edge, weak edges drop out and you get a *forest*. Several trees can be combined into a *mixture of trees* with EM: the M-step is a weighted Chow–Liu.

#### General DAGs: which score?

For any DAG the same calculation gives $\frac1N\ln\hat p(\mathcal D\mid G)=\sum_t\hat{\mathbb I}(x_t;\mathrm{pa}_t)-\sum_t\hat{\mathbb H}(x_t)$. More parents never reduce the mutual information, so maximum likelihood always chooses the *complete* graph. We need a price for complexity.

**BIC.** With $K_t$ states and $C_t$ parent configurations, node $t$ has $C_t(K_t-1)$ free parameters:

$$
\mathrm{BIC}(G)=\sum_t\Big[\sum_{c,k}N_{tck}\ln\frac{N_{tck}}{N_{tc}}-\frac{\ln N}2\,C_t(K_t-1)\Big]
$$

**Bayesian score.** Give each row of each table a Dirichlet prior and integrate the tables out (the calculation of P5.9):

$$
\boxed{\;p(\mathcal D\mid G)=\prod_t\prod_c\frac{\Gamma(\alpha_{tc})}{\Gamma(\alpha_{tc}+N_{tc})}\prod_k\frac{\Gamma(\alpha_{tck}+N_{tck})}{\Gamma(\alpha_{tck})}\;}
$$

Occam's razor is built in. Which pseudo-counts? Equivalent graphs should get equal scores. This excludes innocent choices such as $\alpha_{tck}=1$. It is satisfied by the **BDeu** prior $\alpha_{tck}=\alpha/(K_tC_t)$: a total of $\alpha$ imaginary observations, spread evenly over each table.

> [!MATH]
> **Two nodes, eight data points.** $N(x_1)=(5,3)$; the joint counts are $4,1$ in the row $x_1=1$ and $1,2$ in the row $x_1=2$. With $\alpha=4$: $p(\mathcal D\mid X_1\to X_2)=7.215\cdot10^{-6}$ and $p(\mathcal D\mid\text{no edge})=6.747\cdot10^{-6}$. With equal prior odds the posterior probability of the edge is $0.517$. Eight points say almost nothing, and the score admits it.

Both scores are sums over families, one term per node with its parents. So changing one edge changes one or two terms, and the search is cheap.

#### General DAGs: the search

Finding the best DAG is NP-hard. What people do:

- *Order known* (time, for example): choose parents for each node separately among its predecessors. No cycle can arise (**K2**).
- *Up to 20 or 30 nodes*: dynamic programming over subsets, exact, $O(D\,2^D)$.
- *Otherwise*: **greedy hill climbing**. Add, delete or reverse one edge at a time, starting from the Chow–Liu tree, with restarts. It finds local optima.
- *If the uncertainty matters*: MCMC over graphs or over orders (P6.10), and report the probability of each *edge*. A single best graph among thousands of nearly equal ones says little.

**Constraint-based** methods (the *PC algorithm*) go another way: test conditional independences, delete the edges that some conditioning set explains away, then orient the v-structures. This is fast on sparse graphs. Its weakness: one wrong test spoils later decisions.

#### Markov equivalence: the limit of all data

> [!KEY]
> **Theorem (Verma–Pearl).** Two DAGs imply the same independences if and only if they have the same skeleton and the same v-structures.

The members of a class fit *every* dataset equally well (and BIC and BDeu score them equally). So from observations alone, even infinitely many, you learn a class and not a DAG. We draw a class as a **PDAG**, a partially directed graph: arrows that all members share are *compelled*, the others stay undirected.

*Example.* In $A\to C\leftarrow B$, $C\to D$ every arrow is compelled: the first two form a v-structure, and reversing $C\to D$ would create a new one ($A\to C\leftarrow D$). In a chain, none is.

#### Hidden variables: structural EM

With missing values or latent nodes the score does not decompose, and each candidate graph would need its own EM run. **Structural EM**: *complete the data once* with the current graph and parameters (expected counts), then use these counts to score *all* neighbouring graphs. Move, refit, repeat. As in ordinary EM, an improvement of the expected score guarantees at least as large an improvement of the true (BIC) score.

Hidden variables can make a graph simpler. Ten symptoms that all depend on each other need a dense graph, or one hidden disease with ten arrows. A near-clique in a learned graph is a hint that something is missing. In Murphy's example (college plans), a direct edge from social status to IQ looks odd, and a hidden common cause makes the model $2\cdot10^{10}$ times more probable.

#### Undirected Gaussian graphs: the graphical lasso

For Gaussians, *a missing edge is a zero in the precision matrix* $\boldsymbol\Omega=\boldsymbol\Sigma^{-1}$ (P6.2). With the empirical covariance $\mathbf S$:

$$
\ell(\boldsymbol\Omega)=\ln\det\boldsymbol\Omega-\operatorname{tr}(\mathbf S\boldsymbol\Omega),\qquad\nabla\ell=\boldsymbol\Omega^{-1}-\mathbf S
$$

*Graph known.* Free entries of $\boldsymbol\Omega$ have zero gradient, so $\hat\Sigma_{st}=S_{st}$ on edges and on the diagonal; the other entries of $\boldsymbol\Omega$ are zero. This is *moment matching on the edges*, as for every MRF (P6.6). *Example:* on the ring $1-2-3-4-1$ with $S_{13}=5$ and $S_{24}=6$ measured, the fit replaces exactly these two by $1.31$ and $0.87$, the values that follow from the neighbours.

*Graph unknown.* Add an $\ell_1$ penalty:

$$
\boxed{\;\min_{\boldsymbol\Omega\succ0}\;-\ln\det\boldsymbol\Omega+\operatorname{tr}(\mathbf S\boldsymbol\Omega)+\lambda\sum_{s\ne t}\lvert\omega_{st}\rvert\;}
$$

This is the **graphical lasso**. It is convex. At the optimum $\lvert\hat\Sigma_{st}-S_{st}\rvert\le\lambda$: each covariance may be missed by up to $\lambda$, and this slack is used to set as many edges as possible to zero. Solve it one column at a time (each is a lasso problem), or by ADMM as below. Let $\lambda$ run from large to small and watch the graph grow. A practical bonus: whenever $\lvert S_{st}\rvert\le\lambda$ between two groups of variables, the problem splits into separate blocks.

Two warnings. The lasso shrinks the surviving entries, so *refit* on the chosen graph. And a $\lambda$ that is best for prediction usually keeps too many edges. For non-Gaussian marginals, transform each variable monotonically to a Gaussian first (the *nonparanormal* or copula trick). For discrete variables use a group lasso on the edge tables with pseudo-likelihood.

#### Causality: seeing and doing

Now read the arrows as mechanisms. $X\to Y$ means: *if I set $X$, the distribution of $Y$ reacts*. Each factor $p(x_i\mid\mathrm{pa}_i)$ is an autonomous machine that can be replaced without touching the others.

An intervention $\mathrm{do}(X=x)$ removes the machine that normally produces $X$. What remains is the **truncated factorization**, "graph surgery":

$$
\boxed{\;p\big(\mathbf x_{-j}\mid\mathrm{do}(X_j=x_j)\big)=\prod_{i\ne j}p(x_i\mid\mathrm{pa}_i)\;}\qquad\text{compare}\qquad p(\mathbf x_{-j}\mid x_j)=\frac{\prod_ip(x_i\mid\mathrm{pa}_i)}{p(x_j)}
$$

*Example.* Smoking $\to$ yellow fingers. Seeing yellow fingers raises the probability of smoking. *Painting* fingers yellow does not: the arrow into "yellow" is cut, so $p(\text{smoker}\mid\mathrm{do}(\text{yellow}))=p(\text{smoker})$.

#### Simpson's paradox

A drug is given to 40 patients, 40 others get none (numbers from Pearl).

| | Everyone | Men | Women |
|---|---|---|---|
| Drug | $20/40=50\%$ | $18/30=60\%$ | $2/10=20\%$ |
| No drug | $16/40=40\%$ | $7/10=70\%$ | $9/30=30\%$ |

The drug helps people. It harms men. It harms women. How can that be?

The arithmetic is harmless: men recover more often anyway, and most of the drug went to men. The *question* was wrong. We want $p(\text{recovery}\mid\mathrm{do}(\text{drug}))$, not $p(\text{recovery}\mid\text{drug})$. Sex $F$ influences both the treatment and the recovery: a **confounder**. By surgery, the distribution of $F$ is that of the population, not that of the treated group:

$$
p(e\mid\mathrm{do}(c))=\sum_fp(e\mid c,f)\,p(f)
$$

Half of the patients are men: with drug $\frac12(0.6+0.2)=0.4$; without $\frac12(0.7+0.3)=0.5$. *The drug is harmful.*

> [!KEY]
> **The same table can demand the opposite answer.** Keep all the numbers, and rename the columns from "men, women" to "low, high blood pressure *after* treatment". Now the arrow is $C\to F$: the drug acts *through* blood pressure. There is no confounder, nothing has to be adjusted, and the total effect is the first column: $50\%$ against $40\%$, *the drug helps*. No statistical test can choose between the two tables of advice, because the data are identical. The causal graph chooses.

#### Which variables must I adjust for?

A **backdoor path** from $X$ to $Y$ is a path that begins with an arrow *into* $X$. It transmits association which is not an effect of $X$.

$$
\boxed{\;p(y\mid\mathrm{do}(x))=\sum_{\mathbf z}p(y\mid x,\mathbf z)\,p(\mathbf z)\;}
$$

This **backdoor adjustment** is valid if $\mathbf Z$ contains no descendant of $X$ and blocks all backdoor paths (the *backdoor criterion*). "Blocks" is meant in the sense of d-separation (P6.1). So the three elementary structures become practical advice:

| $Z$ is a … | Picture | Adjust? | If you do the wrong thing |
|---|---|---|---|
| common cause (fork) | $X\leftarrow Z\to Y$ | **yes** | confounding |
| mediator (chain) | $X\to Z\to Y$ | **no**, for the total effect | you remove the very effect you look for |
| common effect (collider) | $X\to Z\leftarrow Y$ | **never** | you *create* a dependence (selection bias) |

"Control for everything you have measured" is therefore bad advice. A **randomized experiment** solves the problem by brute force: the coin cuts all arrows into $X$, including those from causes that nobody has thought of.

*When the confounder is hidden.* Sometimes a detour works. If $X$ acts on $Y$ only through a measured mediator $M$, and the hidden confounder does not touch $M$ directly, the **front-door** formula gives

$$
p(y\mid\mathrm{do}(x))=\sum_mp(m\mid x)\sum_{x'}p(y\mid m,x')\,p(x')
$$

The general tool behind both formulas is Pearl's **do-calculus**: three rules which say when, in a suitably cut graph, one may (1) add or drop an observation, (2) exchange $\mathrm{do}(z)$ for seeing $z$, (3) add or drop an action. Write $G_{\overline X}$ for the graph without the arrows into $X$, and $G_{\underline Z}$ for the one without the arrows out of $Z$:

$$
\begin{aligned}
(1)\;\;&p(y\mid\mathrm{do}(x),z,w)=p(y\mid\mathrm{do}(x),w)&&\text{if }Y\perp Z\mid X,W\text{ in }G_{\overline X}\\
(2)\;\;&p(y\mid\mathrm{do}(x),\mathrm{do}(z),w)=p(y\mid\mathrm{do}(x),z,w)&&\text{if }Y\perp Z\mid X,W\text{ in }G_{\overline X\underline Z}\\
(3)\;\;&p(y\mid\mathrm{do}(x),\mathrm{do}(z),w)=p(y\mid\mathrm{do}(x),w)&&\text{if }Y\perp Z\mid X,W\text{ in }G_{\overline X\,\overline{Z(W)}}
\end{aligned}
$$

where $Z(W)$ are those nodes of $Z$ that are not ancestors of $W$ in $G_{\overline X}$. The rules are *complete*: if they cannot remove all the $\mathrm{do}$'s, the effect cannot be computed from observational data with this graph, no matter how clever you are.

#### Can causal graphs be learned?

Under three assumptions, partly.

- **Causal Markov:** each variable is independent of its non-effects, given its direct causes.
- **Causal sufficiency:** no hidden common causes. (The strongest one, and rarely true.)
- **Faithfulness:** no independence arises by accidental cancellation, for example two paths with effects $+1$ and $-1$.

Then the methods above find the correct PDAG as $N\to\infty$, and only the PDAG. Undirected edges remain open. You can still bound an effect: compute it in every DAG of the class and take the smallest (*IDA*).

*Interventions break the tie.* In $X-Y$, set $X$ by force and look whether $Y$ reacts. For scoring, one small change is enough: when counting for node $t$, *skip the cases in which $t$ itself was set by hand*; they tell nothing about its natural mechanism. Biologists have recovered most of a protein signalling network in this way from experiments with inhibitors.

### Step 4 — Algorithmic recipe

1. Want a picture? Chow–Liu tree, or graphical lasso along a path of $\lambda$.
2. Want a DAG? BDeu or BIC with hill climbing; report edge probabilities or bootstrap frequencies, and the *PDAG*.
3. Want an effect? Draw the causal graph from *knowledge*. List the backdoor paths. Find a set that blocks them. Adjust.
4. No such set? Front door, an instrument, or an experiment. Otherwise say honestly that the data cannot answer.

```python
import itertools, numpy as np
from scipy.special import gammaln
np.set_printoptions(precision=3, suppress=True); rng = np.random.default_rng(0)

# 1. Chow-Liu recovers a tree with the edges 0-1, 1-2, 1-3, 3-4, 3-5
def mutual_info(a, b):
    P = np.zeros((2, 2)); np.add.at(P, (a, b), 1); P /= P.sum()
    Q = np.outer(P.sum(1), P.sum(0)); m = P > 0
    return (P[m]*np.log(P[m]/Q[m])).sum()
def chow_liu(X):
    D = X.shape[1]; comp, tree = list(range(D)), []
    for w, i, j in sorted(((mutual_info(X[:
        , i], X[:, j]), i, j) for j in range(D) for i in range(j)), reverse=True):
        if comp[i] != comp[j]:
            tree.append((i, j)); comp = [comp[i] if c == comp[j] else c for c in comp]
    return sorted(tree)
X = np.zeros((2000, 6), int); X[:, 0] = rng.random(2000) < .5
for t, p in ((1, 0), (2, 1), (3, 1), (4, 3), (5, 3)):
    X[:, t] = np.where(rng.random(2000) < .85, X[:, p], 1 - X[:, p])
print(chow_liu(X))
# [(0, 1), (1, 2), (1, 3), (3, 4), (3, 5)]

# 2. Every DAG on a few binary nodes, scored with BDeu
def bdeu(X, t, pa, a=4.):
    q = 2**len(pa)
    c = X[:, list(pa)] @ 2**np.arange(len(pa)) if pa else np.zeros(len(X), int)
    C = np.zeros((q, 2)); np.add.at(C, (c, X[:, t]), 1); A = a/(2*q)
    return ((gammaln(2*A) - gammaln(C.sum(1) + 2*A)).sum()
            + (gammaln(C + A) - gammaln(A)).sum())
# a DAG = a parent set for every node, without cycles
def dags(D):
    others = [[j for j in range(D) if j != t] for t in range(D)]
    sets = [[s for r in range(D) for s in itertools.combinations(o, r)] for o in others]
    for G in itertools.product(*sets):
        left = set(range(D))
        while left:
            free = {t for t in left if not left & set(G[t])}
            if not free: break
            left -= free
        if not left: yield G
def ranking(X):
    # the score decomposes, so compute each family once
    D = X.shape[1]; family = {}
    def score(t, pa):
        if (t, pa) not in family: family[t, pa] = float(bdeu(X, t, pa))
        return family[t, pa]
    S = sorted(((round(sum(score(t, G[t]) for t in range(D)), 6), G) for G in dags(D)),
               reverse=True)
    p = np.exp([s - S[0][0] for s, _ in S]); p /= p.sum()
    return [(round(s, 2), G) + (float(q.round(3)),) for (s, G), q in zip(S, p)]
two = np.array([[0, 0]]*4 + [[0, 1]] + [[1, 0]] + [[1, 1]]*2)
g = np.exp([bdeu(two, 0, ()) + bdeu(two, 1, (0,)), bdeu(two, 0, ()) + bdeu(two, 1, ())])
print(g*1e6, (g[0]/g.sum()).round(3))
# [7.215 6.747] 0.517
print([sum(1 for _ in dags(D)) for D in (2, 3, 4)])            # [3, 25, 543]
N = 3000; f = lambda x, keep: np.where(rng.random(N) < keep, x, 1 - x)
a = (rng.random(N) < .5).astype(int); b = f(a, .8); c = f(b, .8)
for r in ranking(np.c_[a, b, c])[:4]: print(r)
# the chain a - b - c: a three-fold tie
a = (rng.random(N) < .4).astype(int); b = (rng.random(N) < .5).astype(int)
c = (rng.random(N) < np.array([[.1, .7], [.6, .95]])[a, b]).astype(int); d = f(c, .8)
for r in ranking(np.c_[a, b, c, d])[:2]: print(r)              # a -> c <- b, c -> d: no tie
# (-5080.18, ((1,), (2,), ()), 0.331)
# (-5080.18, ((1,), (), (1,)), 0.331)
# (-5080.18, ((), (0,), (1,)), 0.331)
# (-5085.84, ((2,), (0, 2), ()), 0.001)
# (-6990.63, ((), (), (0, 1), (2,)), 0.75)
# (-6993.93, ((2,), (0, 2), (3,), ()), 0.028)

# 3. Graphical lasso (ADMM) on a chain of eight variables
def glasso(S, lam, iters=500):
    I = np.eye(len(S)); Z, U = I, 0*I
    for _ in range(iters):
        # keeps O positive definite
        w, V = np.linalg.eigh(Z - U - S); O = (V*((w + np.sqrt(w*w + 4))/2)) @ V.T
        # soft threshold
        Z = np.sign(O + U)*np.maximum(np.abs(O + U) - lam*(1 - I), 0); U = U + O - Z
    return Z
K = np.eye(8) - .4*(np.eye(8, k=1) + np.eye(8, k=-1))
C = np.corrcoef(rng.multivariate_normal(np.zeros(8), np.linalg.inv(K), size=500).T)
up = np.triu_indices(8, 1)
print("pairs with |correlation| > 0.1:", (np.abs(C[up]) > .1).sum(), " true edges: 7")
for lam in (.02, .1, .2, .3):
    hit = np.abs(glasso(C, lam)[up]) > 1e-6
    print(lam, "edges", hit.sum(), "of them true", (hit & (K[up] != 0)).sum())
# pairs with |correlation| > 0.1: 16  true edges: 7
# 0.02 edges 20 of them true 7
# 0.1 edges 10 of them true 7
# 0.2 edges 7 of them true 7
# 0.3 edges 7 of them true 7

# 4. Simpson's paradox by adjustment, and a hidden trap in regression
# rows: drug, none; columns: men, women
good = np.array([[18, 2], [7, 9]]); n = np.array([[30, 10], [10, 30]])
print(good.sum(1)/n.sum(1), (good/n) @ (n.sum(0)/n.sum()))
# seeing [0.5 0.4], doing [0.4 0.5]
u = rng.normal(size=100000); x = u + rng.normal(size=100000)
y = 1*x - 3*u + rng.normal(size=100000)
# x set by a coin
xd = rng.normal(size=100000); yd = 1*xd - 3*u + rng.normal(size=100000)
slope = lambda A, y: np.linalg.lstsq(A, y, rcond=None)[0][0]
print("naive %.2f  adjusted %.2f  experiment %.2f"
      % (slope(x[:, None], y), slope(np.c_[x, u], y), slope(xd[:, None], yd)))
# naive -0.50  adjusted 1.00  experiment 1.01
```

Block 2 shows a tuple of parent sets for each graph. The chain ends in a perfect three-way tie, its equivalence class; the graph with the v-structure stands alone. The last line is the whole module in three numbers. The true effect of $x$ on $y$ is $+1$. A naive regression on 100,000 points reports $-0.50$ with a tiny error bar: *the wrong sign, very precisely*. More data would only make it more confident.

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy Ch. 26 | Goodfellow §16.5 |
|---|---|---|---|
| Structure learning | one page (§8.3–8.4) | the complete tour | "add latent variables instead of learning edges" |
| Trees | — | Chow–Liu, forests, latent trees | — |
| Gaussian graphs | precision zeros (§2.3) | graphical lasso, copulas | — |
| Causality | a warning in one sentence | do-notation, Simpson, learning from interventions | — |

Goodfellow's position deserves a thought: in deep learning one fixes a simple structure, visible and hidden layers, and lets hidden units carry all dependencies. The graph is no longer the result. It is a design.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> 1. **Reading causes from a learned DAG.** Its arrows may be reversible, and hidden confounders may be at work.
> 2. **Maximum likelihood for structure.** It always prefers more edges.
> 3. **Adjusting for a collider or a mediator.** More controls can mean more bias.
> 4. **Absence of evidence.** An edge missing in a small sample is not a proof of independence.
> 5. **Believing that big data solves confounding.** Bias does not shrink with $N$.

Now test yourself.

> [!CHECKPOINT]
>
> 1. Which of the DAGs $A\to B\to C$, $A\leftarrow B\to C$, $A\to B\leftarrow C$ are equivalent? *(The first two.)*
> 2. In the sprinkler network you make the grass wet with a bucket. What happens to the probability that the sprinkler was on? *(Nothing: $p(S\mid\mathrm{do}(W))=p(S)$.)*
> 3. Among film stars, talent and beauty are negatively correlated. Must they be so in the population? *(No. Fame is a collider: conditioning on it creates the correlation.)*
> 4. Why does the Chow–Liu tree need no penalty for complexity? *(All spanning trees have the same number of parameters, if all variables have equally many states.)*

---

## Putting It All Together

### The seven threads of Part 6

1. **A graph is a list of things that do not matter.** Every missing edge is an independence, and every independence saves parameters and computation. All the rest of the Part spends this saving.
2. **One algorithm, many names.** Push sums inside products, and store the partial results as messages. On a chain it is forward–backward, with Gaussians it is Kalman, with "max" instead of "sum" it is Viterbi, on a clique tree it is the junction tree (P6.3–P6.5).
3. **Loops are the price of realism.** Exact inference costs exponentially in the treewidth. No cleverness removes this; you can only choose *how* to be wrong.
4. **Two ways of being wrong.** Optimize inside a family (fast, biased, and you know when to stop), or sample (slow, right in the limit, and you never quite know).
5. **The direction of the KL decides the character of the error.** $\mathrm{KL}(q\Vert p)$: too narrow, picks a mode. $\mathrm{KL}(p\Vert q)$: too wide, covers all. Mean field and EP are twins with opposite temperaments.
6. **Learning is moment matching.** For every undirected model the gradient is "what the data say minus what the model says". When the second term is hard, inference has become the inner loop of learning (P6.6).
7. **The arrows of statistics are not the arrows of the world.** A likelihood cannot tell $X\to Y$ from $X\leftarrow Y$. An intervention can.

### One table to place every inference method

| Method | Idea | Gives | Exact when | Typical failure | Module |
|---|---|---|---|---|---|
| Variable elimination | reorder sums | one marginal | always; cost $K^{w+1}$ | treewidth | P6.3 |
| Sum-product | messages | all marginals, $Z$ | trees | loops | P6.3 |
| Junction tree | messages between cliques | all marginals, $Z$ | always | memory | P6.3 |
| Forward–backward, Viterbi | the same on a chain | smoothing; best path | HMM | large $K$ | P6.4 |
| Kalman, RTS | the same with Gaussians | mean and covariance | linear, Gaussian | nonlinearity | P6.5 |
| EKF, UKF | local Gaussian | approximate belief | — | several modes | P6.5 |
| Mean field | factorized $q$, reverse KL | lower bound on $\ln Z$ | $p$ factorizes | too confident | P6.7 |
| Loopy BP | tree equations on a loopy graph | approximate marginals | trees | strong short loops | P6.8 |
| EP | local moment matching | approximate marginals, $Z$ | one factor in the family | divergence, several modes | P6.8 |
| Graph cut | min cut = max flow | MAP | binary, submodular | repulsive edges | P6.8 |
| LP, dual decomposition | relax and certify | MAP and a bound | integral solution | odd cycles | P6.8 |
| Importance sampling | weights | expectations, $Z$ | limit | high dimension | P6.9 |
| Particle filter | weights and resampling | filtering, any model | limit | impoverishment | P6.9 |
| Metropolis–Hastings, Gibbs | local moves | samples | limit | random walk, modes | P6.10 |
| HMC | moves with momentum | samples | limit | modes, discrete variables | P6.10 |
| AIS, tempering | a bridge of temperatures | $Z$; samples across modes | limit | too few steps | P6.10 |

### Cross-Book Synthesis: who teaches what best

| Topic | Bishop (Ch. 8, 10, 11, 13) | Murphy (Ch. 10, 17–24, 26) | Goodfellow et al. (Ch. 3, 16, 17, 19) | Mitchell (§6.11) |
|---|---|---|---|---|
| Graphs and d-separation | **the clearest path** | influence diagrams, many examples | why structure at all; energy view | the gentlest example |
| Exact inference | **factor graphs, sum-product** | **elimination, junction tree, hardness** | short | — |
| HMMs | **scaling factors, sum-product view** | **applications, variants, language models** | — | — |
| Linear dynamical systems | derivation from the chain | **EKF, UKF, SLAM, switching models** | — | — |
| MRF and CRF learning | short | **the only complete source** | (Ch. 18) the partition function | — |
| Variational inference | **the standard text** | **Ising, VBEM, multiclass bounds** | learning and inference interact; amortization | — |
| Loopy BP, polytopes, MAP | half a page | **the only source** | — | — |
| Expectation propagation | **derivation, clutter** | **TrueSkill** | — | — |
| Basic Monte Carlo | **rejection, ARS, importance** | likelihood weighting, **particle filters** | the variance view | — |
| MCMC | **HMC derived in full** | **diagnostics, collapsed Gibbs, annealing** | mixing between modes | — |
| Structure, causality | a remark | **the only source** | latent variables instead of edges | — |

*Bold marks the book I would open first for that row.*

### Rosetta vocabulary

| Idea | Names you will meet |
|---|---|
| directed model | Bayesian network, belief network, DGM, causal network (with an extra assumption) |
| undirected model | Markov random field, Markov network, UGM; Gibbs distribution; log-linear or maximum-entropy model |
| $\ln\psi$, with the opposite sign | energy, cost, negative score |
| $Z$ | partition function, normalizer; for a posterior: evidence, marginal likelihood |
| sum-product | belief propagation, message passing, forward–backward, peeling |
| max-sum | min-sum, Viterbi, dynamic programming |
| linear dynamical system | linear-Gaussian state-space model, Kalman filter model |
| smoothing for an LDS | RTS smoother, Kalman smoother |
| $\mathcal L(q)$ | ELBO, evidence lower bound, negative variational free energy |
| reverse KL, $\mathrm{KL}(q\Vert p)$ | information projection, I-projection, exclusive KL |
| forward KL, $\mathrm{KL}(p\Vert q)$ | moment projection, M-projection, inclusive KL |
| one pass of EP | assumed density filtering, moment matching, weak marginalization |
| particle filter | sequential Monte Carlo, bootstrap filter, condensation, survival of the fittest |
| Gibbs sampling | heat bath, Glauber dynamics |
| Hamiltonian Monte Carlo | hybrid Monte Carlo |
| confounder | hidden common cause, lurking variable |

### Part 6 Formula Sheet

| Name | Formula |
|---|---|
| **Representation** | |
| Directed | $p(\mathbf x)=\prod_ip(x_i\mid\mathrm{pa}_i)$ |
| Undirected | $p(\mathbf x)=\frac1Z\prod_C\psi_C(\mathbf x_C)$ |
| Markov blanket (directed) | parents, children, co-parents |
| Gaussian MRF | no edge $s-t$ $\iff$ $\Lambda_{st}=0$ |
| Ising ring of $n$ spins | $Z=(2\cosh J)^n+(2\sinh J)^n$ |
| **Exact inference** | |
| Variable to factor | $\mu_{x\to f}(x)=\prod_{g\ne f}\mu_{g\to x}(x)$ |
| Factor to variable | $\mu_{f\to x}(x)=\sum_{\mathbf x_f\setminus x}f(\mathbf x_f)\prod_{y\ne x}\mu_{y\to f}(y)$ |
| Marginal | $p(x)\propto\prod_f\mu_{f\to x}(x)$ |
| **Chains** | |
| Forward | $\alpha_t(k)=p(\mathbf x_t\mid k)\sum_j\alpha_{t-1}(j)A_{jk}$ |
| Backward | $\beta_{t-1}(j)=\sum_kA_{jk}\,p(\mathbf x_t\mid k)\,\beta_t(k)$ |
| Smoothing; pairs | $\gamma_t\propto\alpha_t\beta_t$; $\;\xi_t(j,k)\propto\alpha_{t-1}(j)A_{jk}\,p(\mathbf x_t\mid k)\beta_t(k)$ |
| Kalman predict | $\mathbf m_t=\mathbf A\boldsymbol\mu_{t-1},\;\mathbf P_t=\mathbf A\mathbf V_{t-1}\mathbf A^\top+\mathbf Q$ |
| Kalman update | $\mathbf K=\mathbf P\mathbf C^\top(\mathbf C\mathbf P\mathbf C^\top+\mathbf R)^{-1}$, $\boldsymbol\mu=\mathbf m+\mathbf K(\mathbf x-\mathbf C\mathbf m)$, $\mathbf V=(\mathbf I-\mathbf K\mathbf C)\mathbf P$ |
| **Learning** | |
| Log-linear gradient | $\mathbb E_{\text{data}}[\boldsymbol\phi]-\mathbb E_{\text{model}}[\boldsymbol\phi]$ |
| Structured hinge | $\max_{\mathbf y}\big[\Delta(\mathbf y_n,\mathbf y)+\mathbf w^\top\boldsymbol\phi(\mathbf x_n,\mathbf y)\big]-\mathbf w^\top\boldsymbol\phi(\mathbf x_n,\mathbf y_n)$ |
| **Deterministic approximation** | |
| Decomposition | $\ln p(\mathbf x)=\mathcal L(q)+\mathrm{KL}(q\Vert p(\mathbf z\mid\mathbf x))$ |
| Mean field | $\ln q_j^*=\mathbb E_{i\ne j}[\ln p(\mathbf x,\mathbf z)]+\text{const}$ |
| Ising mean field | $\mu_i=\tanh(\sum_jJ_{ij}\mu_j+h_i)$ |
| Bethe entropy | $\sum_s\mathbb H_s-\sum_{st}\mathbb I_{st}$ |
| EP step | $\mathbb E_q[\mathbf u]=\mathbb E_{\hat p}[\mathbf u]$, $\;\hat p\propto f_i\,q/\tilde f_i$ |
| Submodular pair | $E(0,0)+E(1,1)\le E(0,1)+E(1,0)$ |
| **Sampling** | |
| Self-normalized IS | $\sum_sW_sf(\mathbf z^{(s)})$, $\;W_s\propto\tilde p/\tilde q$; $\;S_{\text{eff}}=1/\sum_sW_s^2$ |
| Particle weight | $w_t\propto w_{t-1}\,p(\mathbf x_t\mid\mathbf z_t)\,p(\mathbf z_t\mid\mathbf z_{t-1})/q(\mathbf z_t\mid\mathbf z_{t-1},\mathbf x_t)$ |
| Metropolis–Hastings | $\min\Big(1,\frac{\tilde p(\mathbf z')q(\mathbf z\mid\mathbf z')}{\tilde p(\mathbf z)q(\mathbf z'\mid\mathbf z)}\Big)$ |
| Collapsed Gibbs | $\big(N_{k,-i}+\frac\alpha K\big)\,p(\mathbf x_i\mid\mathbf X_{k,-i})$ |
| HMC | $H=E(\mathbf z)+\frac12\lVert\mathbf r\rVert^2$, accept with $\min(1,e^{H-H^*})$ |
| Dependent samples | $S_{\text{eff}}=S/(1+2\sum_t\rho_t)$ |
| AIS weight | $\prod_k\tilde p_k(\mathbf z_k)/\tilde p_{k-1}(\mathbf z_k)$, mean $Z_K/Z_0$ |
| **Structure and causality** | |
| Chow–Liu | maximum spanning tree with weights $\hat{\mathbb I}(x_s;x_t)$ |
| Graphical lasso | $\min_{\boldsymbol\Omega\succ0}-\ln\det\boldsymbol\Omega+\operatorname{tr}(\mathbf S\boldsymbol\Omega)+\lambda\sum_{s\ne t}\lvert\omega_{st}\rvert$ |
| Intervention | $p(\mathbf x_{-j}\mid\mathrm{do}(x_j))=\prod_{i\ne j}p(x_i\mid\mathrm{pa}_i)$ |
| Backdoor adjustment | $p(y\mid\mathrm{do}(x))=\sum_{\mathbf z}p(y\mid x,\mathbf z)\,p(\mathbf z)$ |

### Corrections to the source books used in this Part

I recalculated the sources while writing and compared each of these places with the text of the book. My attention was most systematic from P6.5 onwards, so do not take the silence about earlier chapters as a certificate. Later printings may have repaired some of these.

| Place | Printed | Should be |
|---|---|---|
| Bishop after Eq. 10.9 | the bound is *convex* in each factor | concave (that is why the update is a maximum) |
| Bishop Eq. 10.29 | $a_N=a_0+N/2$ | $a_0+(N+1)/2$, since the prior of $\mu$ given $\tau$ contributes a factor $\tau^{1/2}$ |
| Bishop Eq. 10.119–10.121 | exponent with $\boldsymbol\chi_N$ alone | $\nu_N\boldsymbol\chi_N=\nu_0\boldsymbol\chi_0+\sum_n\mathbb E[\mathbf u_n]$ |
| Bishop Eq. 11.10–11.11 | $z_i(-2\ln z_i/r^2)^{1/2}$ | $\ln r^2$ inside the root |
| Bishop Eq. 11.68–11.69 | $\min\{1,e^{-H(\mathcal R)+H(\mathcal R')}\}$ | $e^{H(\mathcal R)-H(\mathcal R')}$, as in his own 11.67 |
| Bishop Eq. 13.100 | $\boldsymbol\mu_{n+1}-\mathbf A\boldsymbol\mu_N$ | $\mathbf A\boldsymbol\mu_n$ |
| Murphy Ch. 10, oil example | "value of perfect information" $12.5$ | that is the value of the *test*; perfect information is worth $35$ |
| Murphy Eq. 18.39 | $\mathbf C^\top\mathbf R\mathbf C$ | $\mathbf C^\top\mathbf R^{-1}\mathbf C$ |
| Murphy Eq. 18.82 | $\mathbf H_t(\mathbf y_t-\boldsymbol\mu)$ | $\mathbf H_t(\mathbf z_t-\boldsymbol\mu)$ |
| Murphy §18.6.1.1 | collapse a mixture by $\min\mathrm{KL}(q\Vert p)$ | $\mathrm{KL}(p\Vert q)$: moment matching is the forward form |
| Murphy Eq. 18.135 | the weights lack the likelihood | multiply by $\mathcal N(\mathbf y_t\mid\hat{\mathbf y}_{ij},\mathbf S_{ij})$ |
| Murphy Eq. 18.140–18.142 | weights $\pi_{j\mid i}$ | $\pi_{i\mid j}=\pi_{ij}/\sum_{i'}\pi_{i'j}$ |
| Murphy near Eq. 19.38 | the log-likelihood is *convex* | concave |
| Murphy Alg. 19.1 | step $-\eta\mathbf g$ with $\mathbf g=\boldsymbol\phi(\mathbf y)-\mathbb E[\boldsymbol\phi]$ | $+\eta\mathbf g$: we climb |
| Murphy Eq. 19.59–19.61 | clique potentials = clique marginals | divide by the separator marginals |
| Murphy after Eq. 19.108 | the second-best path differs in one position | false for strong coupling |
| Murphy Eq. 21.20 | forward KL gives variances $\Lambda_{jj}^{-1}$ | $\Sigma_{jj}$; the printed ones belong to the reverse KL |
| Murphy Eq. 21.86 | entropy $+\frac12\ln\kappa_N$ | $-\frac12\ln\kappa_N$ |
| Murphy Eq. 21.145 | $\nu_k=\nu_0+N_k+1$ | $\nu_0+N_k$ |
| Murphy after Eq. 21.159 | $\mathbf A\prec\mathbf H$ | $\mathbf A\succeq\mathbf H$: an upper bound needs more curvature |
| Murphy Eq. 22.36, 22.38 | entropy without its minus sign; $+\sum_s(d_s-1)\mathbb H_s$ | $-\sum_x\mu\ln\mu$; $\;-\sum_s(d_s-1)\mathbb H_s$ |
| Murphy §22.3.5.3 | for attractive models Bethe is an *upper* bound | a *lower* bound (our ring: $25.87\lt27.05$) |
| Murphy Eq. 22.64 | tree-reweighted: $\ln\hat Z\le\ln Z$ | $\ge$ |
| Murphy Eq. 22.93 | $\lVert\mathbf y_i-\mathbf m_i\rVert^2$ | the *cavity* mean $\mathbf m_{-i}$ |
| Murphy after Eq. 22.107 | $\mathbb L$ is the *union* of the constraints | the intersection |
| Murphy Eq. 22.143 | the loser's message has mean $\mu_{d\to h}-\mu_{s\to h}$ | the opposite sign |
| Murphy Eq. 24.6 | $\sigma(2J\eta_t-\ln\frac{\psi_t(+1)}{\psi_t(-1)})$ | plus: evidence for $+1$ must raise its probability |
| Murphy after Eq. 24.91 | $\nu=1$ gives probit regression | $\nu\to\infty$; $\nu=1$ is a Cauchy |
| Murphy after Eq. 24.111 | $Z_n=p(\mathcal D)$, prior constant $Z_0$ | exchanged: $Z_0=p(\mathcal D)$, and $Z_n$ belongs to the prior |
| Murphy §26.5.2 | scoring every neighbour with VBEM is "very *efficient*" | inefficient, which is why structural EM exists |

---

## Part 6 Mastery Exam

*Closed book, about three hours and a half. Calculator allowed. Write the full answer before you open the solution. Questions 5 and 10 are the exit test of the syllabus.*

### Section A — Graphs and exact inference

**Question 1 (d-separation).** A network has the edges $A\to C$, $B\to C$, $C\to D$, $B\to E$; all variables are binary. True or false: (a) $A\perp B$. (b) $A\perp B\mid D$. (c) $A\perp E\mid C$. (d) $A\perp E\mid\{B,C\}$. (e) Give the Markov blanket of $B$. (f) How many parameters does the network have, and how many a full table?

> [!CHECKPOINT]
> **Answer 1.** (a) True: the only path meets the collider $C$, unobserved. (b) False: $D$ is a descendant of the collider and opens it. (c) False: $A\to C\leftarrow B\to E$ is open at $C$ (observed collider) and at $B$ (unobserved fork). (d) True: $B$ now blocks.
>
> (e) Child $C$, co-parent $A$, child $E$. (f) $1+1+4+2+2=10$, against $2^5-1=31$.

**Question 2 (explaining away).** Two independent diseases have probability $0.1$ each. The symptom occurs with probability $0.8$ if only the first is present, $0.5$ if only the second, $0.9$ if both, $0$ if none. Compute $p(D_1\mid S)$ and $p(D_1\mid S,D_2)$. What do you observe?

> [!CHECKPOINT]
> **Answer 2.** $p(S)=0.09\cdot0.8+0.09\cdot0.5+0.01\cdot0.9=0.126$, so $p(D_1\mid S)=\frac{0.072+0.009}{0.126}=0.643$.
>
> With $D_2$ known: $\frac{0.1\cdot0.9}{0.1\cdot0.9+0.9\cdot0.5}=0.167$. The second disease explains the symptom, and the first falls back almost to its prior. The diseases are independent *a priori* and dependent given the symptom.

**Question 3 (an Ising chain).** Three spins $x_i=\pm1$ in a row, $p\propto e^{J(x_1x_2+x_2x_3)}$ with $e^J=2$. (a) Compute $Z$. (b) Compute $\mathbb E[x_1x_3]$. (c) Why can no undirected graph on three nodes express exactly the independences of $X\to Y\leftarrow Z$?

> [!CHECKPOINT]
> **Answer 3.** (a) Sum from the end: each edge gives $2\cosh J=2.5$, and the first spin a factor $2$: $Z=2\cdot2.5^2=12.5$.
>
> (b) $\tanh J=\frac{2-0.5}{2.5}=0.6$; along a chain correlations multiply: $0.36$.
>
> (c) We need $X\perp Z$ but $X\not\perp Z\mid Y$. In an undirected graph observing more can only *block* paths. If $X$ and $Z$ are separated by nothing, they are also separated given $Y$. Moralization adds the edge $X-Z$ and gives up the marginal independence.

**Question 4 (messages).** Three binary variables in a chain, $\psi_{12}=\psi_{23}=\begin{pmatrix}3&1\\1&3\end{pmatrix}$, and evidence $\psi_3=(1,2)$. (a) Compute $p(x_1)$ and $Z$ by sum-product. (b) Find the MAP by max-product. (c) What is the treewidth of a tree, of a ring, and of an $n\times n$ grid, and what follows?

> [!CHECKPOINT]
> **Answer 4.** (a) $m_{3\to2}=(3\cdot1+1\cdot2,\;1\cdot1+3\cdot2)=(5,7)$; $m_{2\to1}=(3\cdot5+7,\;5+3\cdot7)=(22,26)$. $Z=48$, $p(x_1)=(0.458,\,0.542)$.
>
> (b) $m_{3\to2}=(\max(3,2),\max(1,6))=(3,6)$; $m_{2\to1}=(\max(9,6),\max(3,18))=(9,18)$. Best value $18$ at $x_1=2$; backtrack: $x_2=2$, $x_3=2$.
>
> (c) $1$, $2$ and $n$. Exact inference costs $O(K^{w+1})$ per clique: cheap on trees and rings, hopeless on large images.

### Section B — Chains in time, and learning

**Question 5 (exit test 1).** Show that the forward–backward algorithm is sum-product on a chain.

> [!CHECKPOINT]
> **Answer 5.** Write the HMM as a factor graph. Conditioned on the observations, the joint is a product of factors on neighbouring states:
>
> $$p(\mathbf z,\mathbf x)=f_1(z_1)\prod_{t=2}^Tf_t(z_{t-1},z_t),\quad f_1=\pi_{z_1}p(\mathbf x_1\mid z_1),\quad f_t=A_{z_{t-1}z_t}\,p(\mathbf x_t\mid z_t)$$
>
> This graph is a chain, hence a tree. A variable node with two neighbours just passes on what it receives. So the message going right obeys
>
> $$\mu_{f_t\to z_t}(k)=\sum_jf_t(j,k)\,\mu_{f_{t-1}\to z_{t-1}}(j)=p(\mathbf x_t\mid k)\sum_jA_{jk}\,\mu_{f_{t-1}\to z_{t-1}}(j)$$
>
> with the start $\mu_{f_1\to z_1}=\pi_kp(\mathbf x_1\mid k)$. That is the $\alpha$-recursion, so $\mu_{f_t\to z_t}=\alpha_t$.
>
> The message going left starts with $1$ at the leaf $z_T$ and obeys
>
> $$\mu_{f_{t}\to z_{t-1}}(j)=\sum_kA_{jk}\,p(\mathbf x_t\mid k)\,\mu_{f_{t+1}\to z_t}(k)$$
>
> That is the $\beta$-recursion, so $\mu_{f_{t+1}\to z_t}=\beta_t$. The sum-product rule for marginals, "multiply all incoming messages", gives $p(z_t,\mathbf x)=\alpha_t(z_t)\,\beta_t(z_t)$, and the rule for a factor gives $\xi_t$. The sum over $z_t$ is $p(\mathbf x)$ at every $t$. Replace the sum by max, and it is Viterbi; replace tables by Gaussians, and it is the Kalman smoother. ∎

**Question 6 (an HMM by hand).** $\boldsymbol\pi=(0.5,0.5)$, $\mathbf A=\begin{pmatrix}0.8&0.2\\0.3&0.7\end{pmatrix}$, $p(a\mid z)=(0.9,0.2)$, $p(b\mid z)=(0.1,0.8)$. You observe $a,b$. Compute (a) the likelihood, (b) $p(z_2\mid a,b)$, (c) $p(z_1\mid a,b)$, (d) the Viterbi path, (e) the expected number of transitions $1\to2$.

> [!CHECKPOINT]
> **Answer 6.** (a) $\alpha_1=(0.45,0.10)$. Predict: $(0.39,0.16)$. Times the emission: $\alpha_2=(0.039,0.128)$. Likelihood $0.167$.
>
> (b) $(0.234,\,0.766)$. (c) $\beta_1=(0.8\cdot0.1+0.2\cdot0.8,\;0.3\cdot0.1+0.7\cdot0.8)=(0.24,0.59)$; products $0.108,\,0.059$; so $(0.647,\,0.353)$.
>
> (d) Paths: $11{:}\,0.036$, $12{:}\,0.072$, $21{:}\,0.003$, $22{:}\,0.056$. Best: $1,2$. (e) $0.072/0.167=0.431$.

**Question 7 (Kalman).** A random walk $z_t=z_{t-1}+\mathcal N(0,1)$ is observed with noise variance $2$. The filtered belief is $\mathcal N(0,1)$ and you now observe $x=3$. (a) Update. (b) What is special about the variance? (c) To which simple forecasting method has the filter converged? (d) Why does the variance not depend on the data?

> [!CHECKPOINT]
> **Answer 7.** (a) Predicted variance $P=1+1=2$, gain $K=\frac2{2+2}=0.5$, mean $0+0.5\cdot3=1.5$, variance $(1-0.5)\cdot2=1$.
>
> (b) It is again $1$: the steady state. (c) $\mu_t=0.5\,\mu_{t-1}+0.5\,x_t$: exponential smoothing.
>
> (d) For Gaussians the posterior precision is the sum of the precisions, and these are model constants. A surprising measurement shifts the mean and never says "I am less sure now". For that you need a switching or a heavy-tailed model.

**Question 8 (learning).** (a) Derive the gradient of the log-likelihood of $p(\mathbf y\mid\boldsymbol\theta)=\frac1Ze^{\boldsymbol\theta^\top\boldsymbol\phi(\mathbf y)}$, and show that the problem is concave. (b) What does a CRF gain over an HMM, and at what cost? (c) What is label bias? (d) What must be computed for training a structural SVM, and what for a CRF?

> [!CHECKPOINT]
> **Answer 8.** (a) $\frac1N\ell=\boldsymbol\theta^\top\bar{\boldsymbol\phi}-\ln Z$ and $\nabla\ln Z=\frac1Z\sum_{\mathbf y}\boldsymbol\phi e^{\boldsymbol\theta^\top\boldsymbol\phi}=\mathbb E_{\boldsymbol\theta}[\boldsymbol\phi]$. So the gradient is $\bar{\boldsymbol\phi}-\mathbb E_{\boldsymbol\theta}[\boldsymbol\phi]$. The Hessian is $-\operatorname{cov}_{\boldsymbol\theta}[\boldsymbol\phi]\preceq0$: concave.
>
> (b) It models $p(\mathbf y\mid\mathbf x)$ only, so it may use rich, overlapping features of the whole input without modelling their dependence. Cost: $Z(\mathbf x)$ for every training case at every step; labelled data; no natural treatment of missing inputs.
>
> (c) In a chain of locally normalized classifiers, a state with a single successor passes on all its mass, whatever the observation says. Global normalization cures it.
>
> (d) SVM: a loss-augmented *maximization*. CRF: *marginals*, that is a summation. For graph-cut models the first is easy and the second hard.

### Section C — Deterministic approximation

**Question 9 (the bound).** (a) Prove $\ln p(\mathbf x)=\mathcal L(q)+\mathrm{KL}(q\Vert p(\mathbf z\mid\mathbf x))$. (b) Derive the mean-field update. (c) Why does the algorithm converge?

> [!CHECKPOINT]
> **Answer 9.** (a) $\ln p(\mathbf x)=\ln p(\mathbf x,\mathbf z)-\ln p(\mathbf z\mid\mathbf x)$ for every $\mathbf z$. Add and subtract $\ln q(\mathbf z)$ and average over $q$: $\mathbb E_q[\ln\frac{p(\mathbf x,\mathbf z)}q]+\mathbb E_q[\ln\frac q{p(\mathbf z\mid\mathbf x)}]$.
>
> (b) With $q=\prod_jq_j$, everything that depends on $q_j$ is $\int q_j\,\mathbb E_{i\ne j}[\ln p(\mathbf x,\mathbf z)]\,d\mathbf z_j-\int q_j\ln q_j\,d\mathbf z_j$. This is $-\mathrm{KL}(q_j\Vert\tilde p_j)+\text{const}$ with $\tilde p_j\propto\exp\mathbb E_{i\ne j}[\ln p(\mathbf x,\mathbf z)]$. The maximum is $q_j=\tilde p_j$.
>
> (c) Every step maximizes $\mathcal L$ over one factor, so $\mathcal L$ never falls, and it is bounded above by $\ln p(\mathbf x)$. The limit is a local optimum.

**Question 10 (exit test 2).** Explain why minimizing $\mathrm{KL}(q\Vert p)$ with a factorized $q$ tends to underestimate variance. Compute the case of two Gaussian variables with unit variances and correlation $0.8$. What does $\mathrm{KL}(p\Vert q)$ give?

> [!CHECKPOINT]
> **Answer 10.** *The reason.* $\mathrm{KL}(q\Vert p)=\mathbb E_q[\ln\frac qp]$ punishes $q$ where $q$ is large and $p$ small, and it does not punish $q$ for leaving out places where $p$ is large. If $p$ is a tilted ridge and $q$ must be axis-parallel, a $q$ as wide as the marginals would stick out on both sides of the ridge. The cheapest way out is to shrink into it.
>
> *The calculation.* $\ln q_1^*=\mathbb E_{q_2}[\ln p(z_1,z_2)]+\text{const}=-\frac12\Lambda_{11}z_1^2+\text{(linear)}$, so $\operatorname{var}_q[z_1]=\Lambda_{11}^{-1}=1-\rho^2=0.36$, the *conditional* variance $\operatorname{var}[z_1\mid z_2]$. The true marginal variance is $1$. In general $\Lambda_{jj}^{-1}\le\Sigma_{jj}$. The uncertainty that comes from not knowing $z_2$ is lost, because in $q$ the variables cannot talk to each other.
>
> *The other direction.* $\mathrm{KL}(p\Vert q)=-\sum_j\mathbb E_p[\ln q_j]+\text{const}$ is minimized by the true marginals: variance $1$. For a $p$ with several modes this form covers them all and becomes too *wide*. "Tends to", because for models other than the Gaussian it is a tendency and not a theorem.

**Question 11 (three approximations on a triangle).** Three spins on a ring, no field, $\tanh J=0.5$. (a) Exact $\mathbb E[x_1x_2]$? (b) Loopy BP? (c) Mean field? (d) $Z_{\text{Bethe}}/Z$? (e) In which set does each method search?

> [!CHECKPOINT]
> **Answer 11.** Let $t=0.5$. (a) $\frac{t+t^2}{1+t^3}=\frac{0.75}{1.125}=0.667$. (b) $t=0.5$: the way around the ring is not counted.
>
> (c) $J=0.549$ and each spin has two neighbours: $2J=1.10>1$. So $\mu=\tanh(2J\mu)$ has the solutions $\pm\frac12$ besides $0$. Mean field breaks a symmetry that the truth keeps ($\mathbb E[x_i]=0$), and it gives $\mathbb E_q[x_1x_2]=\mu^2=0.25$.
>
> (d) $\frac1{1+t^3}=0.889$. (e) Exact: the marginal polytope. BP: the larger local polytope, with an approximate entropy. Mean field: a non-convex subset of the marginal polytope, with the exact entropy, and therefore a true lower bound.

**Question 12 (EP).** Prior $\mathcal N(z\mid0,1)$, and one factor $f(z)=\mathbb I[z>0]$. (a) Which Gaussian does EP return? (b) What are precision and mean of the approximate factor $\tilde f$? (c) What would the reverse KL do here?

> [!CHECKPOINT]
> **Answer 12.** (a) The tilted distribution is a half-Gaussian: mean $\sqrt{2/\pi}=0.798$, variance $1-\frac2\pi=0.363$. EP copies both.
>
> (b) Divide by the cavity $\mathcal N(0,1)$, that is, subtract natural parameters. Precision: $\frac1{0.363}-1=1.752$. Precision times mean: $\frac{0.798}{0.363}-0=2.196$. So $\tilde f\propto\mathcal N(z\mid1.253,\,0.571)$: a hard step, replaced by a soft bump.
>
> (c) $\mathrm{KL}(q\Vert p)$ is infinite for *every* Gaussian $q$, since each puts mass on $z\lt0$ where $p=0$. Mean field in this form is impossible here; moment matching has no problem.

**Question 13 (MAP).** (a) Minimize $E=4[x_1=0]+3[x_2=1]+\lambda[x_1\ne x_2]$ for $\lambda=2$ and $\lambda=5$. (b) For which $\lambda$ can a graph cut be used? (c) Three spins each want to differ from the other two. Give the LP solution and the true optimum. (d) What does it mean if all copies in dual decomposition agree?

> [!CHECKPOINT]
> **Answer 13.** (a) Costs of $(x_1,x_2)$: $(0,0){:}\,4$; $(1,1){:}\,3$; $(1,0){:}\,\lambda$; $(0,1){:}\,7+\lambda$. So $\lambda=2$ gives $(1,0)$ with cost $2$, and $\lambda=5$ gives $(1,1)$ with cost $3$.
>
> (b) $E(0,0)+E(1,1)\le E(0,1)+E(1,0)$ requires $0\le2\lambda$: $\lambda\ge0$.
>
> (c) Best true configuration: two of three pairs satisfied. LP: all node marginals $\frac12$, every pair "always different", all three satisfied. The solution is fractional, so it warns you itself.
>
> (d) The dual value is an upper bound for every price vector. Agreement means that a real configuration attains it. So it is the exact MAP, with a certificate.

### Section D — Sampling, structure, causality

**Question 14 (basic Monte Carlo).** (a) You sample from $\mathcal N(\mathbf 0,\mathbf I_D)$ by rejection from $\mathcal N(\mathbf 0,4\mathbf I_D)$. Acceptance rate for $D=1$ and $D=10$? (b) Normalized weights $0.6,\,0.2,\,0.1,\,0.1$: effective sample size? (c) Which proposal minimizes the variance of $\frac1S\sum_sw_sf(z_s)$? (d) When is the variance infinite for zero-mean Gaussians?

> [!CHECKPOINT]
> **Answer 14.** (a) $M=(\sigma_q/\sigma_p)^D=2^D$: $0.5$ and $1/1024$. (b) $1/(0.36+0.04+0.01+0.01)=2.38$.
>
> (c) $q^*\propto\lvert f\rvert p$, by Jensen: $\mathbb E_q[f^2w^2]\ge(\mathbb E_q[\lvert f\rvert w])^2$ with equality if $\lvert f\rvert w$ is constant.
>
> (d) $\int p^2/q$ has the exponent $-z^2\big(\frac1{\sigma_p^2}-\frac1{2\sigma_q^2}\big)$. It diverges if $\sigma_q^2\le\frac12\sigma_p^2$: proposals that are too narrow.

**Question 15 (particle filters).** (a) Derive the weight recursion. (b) What does it become for the bootstrap filter and for the optimal proposal? (c) Why resample, and why not always? (d) What makes FastSLAM fast?

> [!CHECKPOINT]
> **Answer 15.** (a) $p(\mathbf z_{1:t}\mid\mathbf x_{1:t})\propto p(\mathbf x_t\mid\mathbf z_t)p(\mathbf z_t\mid\mathbf z_{t-1})\,p(\mathbf z_{1:t-1}\mid\mathbf x_{1:t-1})$. Divide by $q(\mathbf z_t\mid\mathbf z_{t-1},\mathbf x_t)\,q(\mathbf z_{1:t-1})$: $w_t\propto w_{t-1}\,\frac{p(\mathbf x_t\mid\mathbf z_t)p(\mathbf z_t\mid\mathbf z_{t-1})}{q(\mathbf z_t\mid\mathbf z_{t-1},\mathbf x_t)}$.
>
> (b) Bootstrap: $w_{t-1}\,p(\mathbf x_t\mid\mathbf z_t)$. Optimal: $w_{t-1}\,p(\mathbf x_t\mid\mathbf z_{t-1})$, independent of the new draw.
>
> (c) Without it the weights degenerate to one particle. Each resampling destroys diversity and adds noise, so do it only when $S_{\text{eff}}$ is low.
>
> (d) Given the path, d-separation makes the landmarks independent. Only the path is sampled. Each particle carries $L$ tiny Kalman filters instead of one covariance matrix with $O(L^2)$ entries.

**Question 16 (MCMC).** (a) Prove that Metropolis–Hastings leaves $p$ invariant. (b) For a positive variable you propose $z'=ze^{\epsilon}$ with $\epsilon\sim\mathcal N(0,s^2)$. Which acceptance rule? (c) One leapfrog step for $E=\frac12z^2$ from $z=0$, $r=1$ with $\epsilon=1$: new state and acceptance probability? (d) The autocorrelation is $0.8^t$. What are $9000$ samples worth? (e) Four chains give $\hat R=1.00$. Are you done?

> [!CHECKPOINT]
> **Answer 16.** (a) $p(\mathbf z)q(\mathbf z'\mid\mathbf z)A(\mathbf z\to\mathbf z')=\min\big(p(\mathbf z)q(\mathbf z'\mid\mathbf z),\,p(\mathbf z')q(\mathbf z\mid\mathbf z')\big)$ is symmetric in $\mathbf z,\mathbf z'$: detailed balance. Sum over $\mathbf z$ to get invariance.
>
> (b) The proposal density is $q(z'\mid z)=\frac1{z'}\mathcal N(\ln z'\mid\ln z,s^2)$. The Gaussians cancel, the Jacobians do not: $A=\min\big(1,\frac{\tilde p(z')\,z'}{\tilde p(z)\,z}\big)$.
>
> (c) $r=1-\frac12\cdot0=1$; $z=1$; $r=1-\frac12\cdot1=0.5$. $H$ goes from $0.5$ to $0.5+0.125=0.625$. Accept with $e^{-0.125}=0.88$.
>
> (d) $9000\cdot\frac{1-0.8}{1+0.8}=1000$. (e) No. The chains agree with *each other*. If all started near the same mode, they agree on an incomplete picture. Scatter the starts, look at the traces, think about symmetries.

**Question 17 (structure).** Four binary variables have the mutual informations $AB{:}\,0.40$, $AC{:}\,0.35$, $BC{:}\,0.30$, $CD{:}\,0.20$, $BD{:}\,0.10$, $AD{:}\,0.05$. (a) Find the Chow–Liu tree. (b) How many directed trees are equivalent to it? (c) Why is maximum likelihood useless for general DAGs? (d) Which arrows of $A\to C\leftarrow B$, $C\to D$ can be learned from infinite observational data?

> [!CHECKPOINT]
> **Answer 17.** (a) Take $AB$, take $AC$, skip $BC$ (cycle), take $CD$: the chain $B-A-C-D$.
>
> (b) Any of the four nodes may be the root, and each root gives one orientation without v-structures: $4$.
>
> (c) $\hat{\mathbb I}(x_t;\mathrm{pa}_t)$ never falls when a parent is added, so the complete graph always wins. Use BIC or the marginal likelihood.
>
> (d) All three (assuming faithfulness and no hidden causes). $A\to C\leftarrow B$ is a v-structure, and $D\to C$ would create new ones.

**Question 18 (causality).** Two treatments for kidney stones (a real study). Treatment $A$: small stones $81/87$ cured, large $192/263$. Treatment $B$: small $234/270$, large $55/80$. (a) Compare overall and within groups. (b) Doctors chose the treatment by the size of the stone. Compute $p(\text{cure}\mid\mathrm{do}(A))$ and $p(\text{cure}\mid\mathrm{do}(B))$. (c) Give a causal story in which the overall numbers would be the right ones. (d) Define the backdoor criterion.

> [!CHECKPOINT]
> **Answer 18.** (a) Overall $A$: $273/350=78.0\%$, $B$: $289/350=82.6\%$. Within groups $A$ wins twice: $93.1\%$ against $86.7\%$, and $73.0\%$ against $68.8\%$. Simpson's paradox: the difficult cases were sent to $A$.
>
> (b) Size is a confounder. $p(\text{small})=357/700=0.51$. For $A$: $0.51\cdot0.931+0.49\cdot0.730=0.833$. For $B$: $0.51\cdot0.867+0.49\cdot0.688=0.779$. Choose $A$.
>
> (c) If the second variable were a *consequence* of the treatment (say, blood pressure afterwards), it would be a mediator. Adjusting for it would remove part of the effect, and the overall comparison would be right, provided that the treatment itself was assigned without confounding.
>
> (d) $\mathbf Z$ contains no descendant of $X$ and blocks every path from $X$ to $Y$ that begins with an arrow into $X$. Then $p(y\mid\mathrm{do}(x))=\sum_{\mathbf z}p(y\mid x,\mathbf z)p(\mathbf z)$.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q5 and Q10 perfect, at least 13 others solid | go to Part 7 |
| Q5 shaky | redo the factor-graph example of P6.3 by hand, then write the $\alpha$ and $\beta$ recursions as messages from memory |
| Q10 shaky | derive the two-dimensional Gaussian case on three different days; it returns with variational autoencoders in Part 11 |
| Section A weak | reread P6.1 and P6.3 before anything else; the rest of the Part rests on them |
| Section B weak | code the two-observation HMM of Question 6 and check every number |
| Section C weak | run the ring and the triangle through all methods; one example, five algorithms |
| Section D weak | return after Part 7 for the sampling half; do not postpone the causality half, you will need it with the first real dataset |

---

## Where we go next

Look at what this Part has achieved. With a graph, a normalizer and one of a dozen algorithms, you can reason about systems with thousands of uncertain parts. You can say how sure you are, and you know which kind of error you have accepted.

And now look at what we never questioned. In every model somebody had to say *what the variables are*. The features of the CRF, the states of the HMM, the potentials of the image model: a person wrote them down. Where the person had a good idea, the model was excellent. For a photograph, a sound or a sentence, nobody knows which ten thousand features matter.

Back in Part 2, logistic regression was a linear decision on fixed features $\boldsymbol\phi(\mathbf x)$. Part 3 hid the features in a kernel, and still they were fixed. What if the features themselves were *learned*, by the same gradient that trains the classifier, layer upon layer?

**Part 7** takes that step. A neural network is a composition of simple functions; backpropagation is the chain rule, organized by a graph and swept backwards once. You will recognize the pattern, for it is message passing again. The price is high: no convexity, no exact posterior, no guarantee. The reward is a machine that finds its own representation.

You have learned to ask: *how are all the hidden things connected?* Now we ask: *what if the machine invents the hidden things itself?*
