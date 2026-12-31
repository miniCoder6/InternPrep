# Part 3 — Instance-Based Learning, Kernel Methods, SVMs and Gaussian Processes

*Unified from Mitchell (Ch. 8), Bishop (§2.5, Ch. 6, §7.1.1–7.1.4, §7.2), Murphy (§1.4.2, §14.1–14.3, §14.4.1, §14.4.3, §14.5–14.7, Ch. 15), Goodfellow–Bengio–Courville (§5.7.2–5.7.3) and Bengio's* Learning Deep Architectures for AI *(§3.1).*

---

## Before we begin

A doctor with thirty years of practice sees a new patient and says: "You remind me of a case from 1998." No formula, no list of weights. A memory, a sense of likeness, and a guess.

In Part 2 we did the opposite. We squeezed the training set into a weight vector and threw the examples away. Now we keep them. **What if we let the training data itself be the model?**

The idea sounds primitive, and its first form is: look up the nearest example and copy its answer. But follow it patiently and it leads somewhere surprising. "Likeness" turns out to be an inner product in a space we never have to visit. Asking *which* memories matter gives the support vector machine. Asking *how sure* a memory makes us gives the Gaussian process. And at the end of the road stands a neural network with infinitely many neurons.

> [!INTUITION]
> Every method in this Part makes predictions with the same sentence:
>
> $$f(\mathbf x)=\sum_{n}a_n\,k(\mathbf x,\mathbf x_n)\;(+\,b)$$
>
> *Compare the query with the stored examples, then combine their opinions.* Only three questions separate the methods:
>
> 1. **What is likeness?** The kernel $k$.
> 2. **How are the opinions weighted?** By the raw labels ($K$-NN, Nadaraya–Watson), by solving a linear system (kernel ridge, Gaussian processes) or by solving a constrained optimization (SVM).
> 3. **Who gets a voice?** Everybody (kernel ridge, GP), the neighbours ($K$-NN), the hard cases (SVM), or a few prototypes (RVM).

**What I assume.** KKT conditions and duality (P1.6), conditioning a multivariate Gaussian (P1.7), the evidence and Occam's razor (P1.9), the curse of dimensionality (P1.3); ridge regression and its dual form (P2.2), Bayesian linear regression (P2.3), logistic regression (P2.6), the Laplace approximation (P2.7), automatic relevance determination (P2.11).

**What you should be able to do at the end** (the exit test from the syllabus):

1. Derive the SVM dual and use complementary slackness to show that points strictly outside the margin get zero weight.
2. Show that the Gaussian process predictive mean equals kernel ridge regression with $\lambda=\sigma^2$.

### The map of the territory

```mermaid
flowchart TD
    Q{"<b>A new query x arrives.</b><br/>Which stored examples speak,<br/>and with what weight?"}
    Q --> LOC["<b>Local templates</b><br/>only the neighbours speak,<br/>weights = raw closeness"]
    Q --> DUAL["<b>Global dual, sparse</b><br/>weights learned together,<br/>most become zero"]
    Q --> GPF["<b>Probabilistic function space</b><br/>everybody speaks, and the model<br/>reports its own doubt"]

    LOC --> KNN["K-nearest neighbours<br/>P3.1"]
    LOC --> LWR["Locally weighted regression<br/>P3.1"]
    LOC --> KDE["KDE, Nadaraya-Watson<br/>P3.2"]

    MER["<b>Mercer kernel</b><br/>likeness = inner product<br/>P3.3"] --> DUAL
    MER --> GPF
    MER --> KRR["Kernel ridge regression<br/>P3.3: dense, no error bars"]

    DUAL --> SVM["<b>SVM</b>: sparse through<br/>the hinge loss P3.4, P3.5"]
    DUAL --> RVM["<b>RVM</b>: sparse through<br/>the ARD prior P3.6"]
    GPF --> GPR["GP regression<br/>exact, P3.7"]
    GPF --> GPC["GP classification<br/>Laplace or EP, P3.8"]

    KRR -. "same mean" .-> GPR
    RVM -. "a degenerate GP" .-> GPR
    GPC -. "infinitely wide<br/>neural network" .-> NN["Part 7"]

    classDef root fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef loc fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef dual fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef gp fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class Q,MER,NN root
    class LOC,KNN,LWR,KDE loc
    class DUAL,SVM,RVM,KRR dual
    class GPF,GPR,GPC gp
```

| Module | Question it answers |
|---|---|
| **P3.1** Instance-based learning | Can I predict by simply remembering? What does it cost, and where does it break? |
| **P3.2** Density estimation and radial basis functions | How do local votes become smooth densities and smooth curves? |
| **P3.3** Kernels, Mercer, RKHS | When is a similarity an inner product, and why does that change everything? |
| **P3.4** Support vector machine | Of all separating boundaries, which one is safest? |
| **P3.5** SVM extensions | Many classes, real-valued targets, probabilities, tuning? |
| **P3.6** Relevance vector machine | Can I be sparser *and* probabilistic? What is the catch? |
| **P3.7** Gaussian process regression | Can I put a prior on functions directly? |
| **P3.8** GP classification, connections, scaling | What if the likelihood is not Gaussian, or $N$ is large? How does it all fit together? |

### Notation, and a phrasebook for this Part

| Concept | This guide | Bishop | Murphy | Goodfellow | Mitchell |
|---|---|---|---|---|---|
| target | $y_n$; for SVMs $y_n\in\{-1,+1\}$ | $t_n$ | $y_i$ | $y^{(i)}$ | $f(x_i)$ |
| (Mercer) kernel | $k(\mathbf x,\mathbf x')$ | $k(\mathbf x,\mathbf x')$ | $\kappa(\mathbf x,\mathbf x')$ | $k(\mathbf x,\mathbf x')$ | — |
| smoothing kernel, bandwidth | $\kappa_h(u)$, $h$ | $k(u)$, $h$ | $\kappa_h(u)$, $h$ | — | $K(d(x_q,x_i))$ |
| Gram matrix | $\mathbf K$, $K_{nm}=k(\mathbf x_n,\mathbf x_m)$ | $\mathbf K$ | $\mathbf K$ | — | — |
| query and its kernel vector | $\mathbf x_*$, $\mathbf k_*=[k(\mathbf x_n,\mathbf x_*)]_n$ | $\mathbf x_{N+1}$, $\mathbf k$ | $\mathbf x_*$, $\mathbf k_*$ | $\mathbf x$ | $x_q$ |
| expansion coefficients | $a_n$ in $f=\sum_na_nk(\cdot,\mathbf x_n)$ | $a_n$ | $\alpha_i$ | $\alpha_i$ | $w_u$ |
| SVM multipliers | $\alpha_n\ge0$, with $a_n=\alpha_ny_n$ | $a_n\ge0$ | $\lambda_i$, $\alpha_i=\lambda_iy_i$ | $\alpha_i$ (signed) | — |
| noise variance; signal variance | $\sigma^2=1/\beta$; $\sigma_f^2$ | $\beta^{-1}$; $\theta_0$ | $\sigma_y^2$; $\sigma_f^2$ | — | — |
| lengthscale | $\ell$ | $\theta_1=1/\ell^2$ | $\ell$ | — | $\sigma_u$ |
| number of classes | $J$ | $K$ | $C$ | — | $\lvert V\rvert$ |

> [!PITFALL]
> Four collisions to survive. **(1)** "Kernel" has two meanings. A *smoothing* kernel $\kappa_h$ is a normalized bump used for averaging (P3.2). A *Mercer* kernel $k$ is an inner product in disguise (P3.3). The Gaussian happens to be both, which hides the difference. **(2)** $K$ in italics counts neighbours; $\mathbf K$ in bold is the Gram matrix; $C$ is the penalty of the SVM and not a number of classes. **(3)** $\alpha_n$ is a Lagrange multiplier in P3.4–P3.5, but in P3.6 $\alpha_j$ is a *prior precision*, as in P2.11. A large multiplier means "important"; a large precision means "delete me". **(4)** Bishop writes $a_n$ for the nonnegative multipliers, so his SVM predictor is $\sum_na_nt_nk(\mathbf x,\mathbf x_n)+b$.

---

## P3.1 — Instance-Based Learning

### Step 1 — Intuition

You want to know what a flat in your street would sell for. You do not fit an equation. You ask what the three most similar flats nearby sold for, and take the average.

That is the whole method. *Training* is writing the examples into a notebook. *Prediction* is opening the notebook. All the thinking is postponed until a question arrives, which is why these methods are called **lazy**. A neural network or a linear model is **eager**: it thinks hard first, commits to one global answer, and then forgets the examples.

Laziness has a real advantage. The lazy learner has seen the question before it decides how to generalize. It may build a different little model for every query. It also has a real price: every prediction must search the notebook, and "similar" must mean something.

> [!INTUITION]
> The bias of the nearest-neighbour rule is one sentence: *nearby inputs have similar outputs.* If your distance makes this sentence true, the method is excellent. If not, no amount of cleverness will repair it. **In instance-based learning, the distance is the model.**

### Step 2 — Visual mental model

Give every training point a territory: all the locations that are closer to it than to any other training point. The territories are convex polygons that tile the plane, the **Voronoi tessellation**. The 1-nearest-neighbour classifier paints each territory with the colour of its owner. Its decision boundary is made of those polygon edges that separate different colours, that is, of pieces of perpendicular bisectors.

![k-Nearest Neighbors Decision Boundaries Across Neighborhood Size K](figures/fig10_knn_bias_variance.png)

*Figure 3.1. The same 70 points, three neighbourhood sizes. $K=1$: every point rules its own territory, and a single stray label creates an island (low bias, high variance). $K=7$: isolated errors are outvoted. $K=35$: half of the data vote every time, and the boundary hardly listens to local evidence (high bias). The effective number of parameters is roughly $N/K$, so* large *$K$ is the* simple *model.*

### Step 3 — Full development

#### The algorithm, and where it comes from

Let $\mathcal N_K(\mathbf x)$ be the indices of the $K$ training points closest to $\mathbf x$. Then

$$
\hat p(y=c\mid\mathbf x)=\frac1K\sum_{n\in\mathcal N_K(\mathbf x)}\mathbb I[y_n=c],\qquad\hat f(\mathbf x)=\frac1K\sum_{n\in\mathcal N_K(\mathbf x)}y_n
$$

for classification and regression. This is not just a heuristic; it is Bayes' rule with a very local density estimate.

> [!MATH]
> **$K$-NN from Bayes' rule.** In a small region of volume $V$ around $\mathbf x$ the density is roughly (points inside)/($N\cdot V$); we derive this in P3.2. Grow a ball around $\mathbf x$ until it holds $K$ points, and let $K_c$ of them belong to class $c$, which has $N_c$ examples in total. Then
>
> $$p(\mathbf x\mid c)\approx\frac{K_c}{N_cV},\qquad p(\mathbf x)\approx\frac K{NV},\qquad p(c)\approx\frac{N_c}N.$$
>
> Bayes' rule gives $p(c\mid\mathbf x)=\dfrac{p(\mathbf x\mid c)\,p(c)}{p(\mathbf x)}\approx\dfrac{K_c}{N_cV}\cdot\dfrac{N_c}N\cdot\dfrac{NV}K=\dfrac{K_c}K$. Everything cancels except the vote. $\blacksquare$

#### How good can copying be? The theorem of Cover and Hart

Remember the *Bayes error* $R^*$ from P1.10: the error of the best possible classifier, which knows the true probabilities. Copying one single neighbour seems hopelessly naive in comparison. It is not.

> [!MATH]
> **Theorem (Cover and Hart, 1967).** As $N\to\infty$, the error $R_{1}$ of the 1-nearest-neighbour rule satisfies
>
> $$\boxed{\;R^*\;\le\;R_{1}\;\le\;R^*\Big(2-\frac J{J-1}R^*\Big)\;\le\;2R^*\;}$$
>
> **Proof.** Write $\eta_c(\mathbf x)=p(c\mid\mathbf x)$. As $N\to\infty$ the nearest neighbour $\mathbf x'$ of $\mathbf x$ converges to $\mathbf x$, so (for $\eta$ continuous almost everywhere) $\eta_c(\mathbf x')\to\eta_c(\mathbf x)$. The label $y$ of the query and the label $y'$ of the neighbour are independent draws from the *same* distribution $\eta(\mathbf x)$. We err when they differ:
>
> $$r_1(\mathbf x)=1-\sum_c\eta_c(\mathbf x)^2.$$
>
> The Bayes classifier errs with probability $r^*(\mathbf x)=1-\eta_{\max}(\mathbf x)$.
>
> *Lower bound.* $\sum_c\eta_c^2\le\eta_{\max}\sum_c\eta_c=\eta_{\max}$, so $r_1\ge r^*$.
>
> *Upper bound.* Separate the winner: $\sum_c\eta_c^2=(1-r^*)^2+\sum_{c\ne\max}\eta_c^2$. The $J-1$ losing probabilities sum to $r^*$, and by Cauchy–Schwarz their squares sum to at least $\frac{(r^*)^2}{J-1}$. Hence
>
> $$r_1\le1-(1-r^*)^2-\frac{(r^*)^2}{J-1}=2r^*-\frac J{J-1}(r^*)^2.$$
>
> *Average over $\mathbf x$.* The right side is a concave function of $r^*$, so by Jensen's inequality its mean is at most its value at the mean $R^*$. $\blacksquare$

**Read it.** *Half of all the information about the label, in an infinite sample, sits in the nearest neighbour.* And why a factor of two? Because two things can go wrong: the query's label may be the unusual one, or the neighbour's may be.

For two classes with $\eta=(0.9,0.1)$: Bayes error $0.1$, 1-NN error $2\cdot0.9\cdot0.1=0.18$. A larger jury approaches the optimum. In the limit $N\to\infty$ the $K$ neighbours are $K$ independent draws from $\eta$, and the majority errs less and less:

| $K$ (with $N\to\infty$) | 1 | 3 | 5 | 11 | 51 | Bayes |
|---|---|---|---|---|---|---|
| error for $\eta=0.9$ | $0.180$ | $0.122$ | $0.107$ | $0.100$ | $0.100$ | $0.1$ |
| error for $\eta=0.7$ | $0.420$ | $0.386$ | $0.365$ | $0.331$ | $0.301$ | $0.3$ |

So $K$-NN reaches the Bayes error if $K\to\infty$ *and* $K/N\to0$: many voters, all of them close.

With finite data, $K$ is a bias–variance knob. A simulation with one input, uniform on $[0,1]$, and $p(y=1\mid x)=0.9$ to the right of $\frac12$ and $0.1$ to the left (Bayes error $0.1$):

| test error | $K=1$ | $K=5$ | $K=15$ |
|---|---|---|---|
| $N=20$ | $0.179$ | $0.142$ | $0.250$ |
| $N=100$ | $0.176$ | $0.114$ | $0.114$ |
| $N=1000$ | $0.181$ | $0.106$ | $0.100$ |

With 20 points, 15 "neighbours" are almost everybody. With 1000 points they are still a neighbourhood. And 1-NN never improves beyond $0.18$, no matter how much data it gets.

> [!PITFALL]
> Goodfellow et al. (§5.7.3) say that 1-NN "converges to double the Bayes error". Double is the *upper bound*. In the two-class case with constant $\eta$ the limit is $2R^*(1-R^*)$: with $R^*=0.1$ it is $0.18$ and not $0.20$, and with $R^*=0.5$ it is $0.5$ and not $1$. The factor approaches two only when $R^*\to0$.

#### Distance-weighted voting

A neighbour at distance 1 should count more than one at distance 10. Weight each vote by a decreasing function of the distance, for instance $w_n=1/d(\mathbf x,\mathbf x_n)^2$:

$$
\hat y(\mathbf x)=\arg\max_c\sum_{n\in\mathcal N_K}w_n\mathbb I[y_n=c],\qquad\hat f(\mathbf x)=\frac{\sum_{n\in\mathcal N_K}w_ny_n}{\sum_{n\in\mathcal N_K}w_n}
$$

If $d=0$, return the stored label (the majority, if there are several). With weights there is no harm in letting *all* examples vote; this global version is **Shepard's method**. Its only disadvantage is time.

**Worked example.** The query is the origin.

| point | label | $d^2$ | $1/d^2$ |
|---|---|---|---|
| $(1,0)$ | $+$ | 1 | $1$ |
| $(0,2)$ | $-$ | 4 | $0.25$ |
| $(2,1)$ | $-$ | 5 | $0.20$ |
| $(-2,2)$ | $+$ | 8 | $0.125$ |
| $(3,3)$ | $-$ | 18 | $0.056$ |

$K=1$ says $+$. $K=3$ says $-$, by two votes to one. $K=5$ says $-$, by three to two. Weighted, with $K=3$: $+$ has $1$ and $-$ has $0.45$, so $+$. Weighted with all five: $1.125$ against $0.506$, still $+$. The weighted answer hardly depends on $K$, which is its main practical attraction.

#### When the distance lies: irrelevant features

$K$-NN uses *every* attribute in the distance. Trees and the lasso select; $K$-NN cannot. Two demonstrations.

*Mitchell's scenario:* 20 attributes, only 2 matter. I took 200 uniform points in $[0,1]^{20}$, labelled by $x_1+x_2>1$, with $K=5$. Accuracy with all 20 attributes: **75%**. With the 2 relevant ones: **96%**. If the 18 irrelevant axes are shrunk to a fifth of their length: **94%**.

*Goodfellow's scenario:* the target is simply $y=x_1$, without noise, and the other coordinates are Gaussian distractions ($N=1000$):

| $R^2$ on test data | $D=1$ | $5$ | $10$ | $20$ | $100$ |
|---|---|---|---|---|---|
| 1-NN | $1.00$ | $0.90$ | $0.64$ | $0.34$ | $-0.32$ |
| 10-NN | $1.00$ | $0.92$ | $0.79$ | $0.65$ | $0.33$ |

A linear model needs 100 examples to solve the last column *exactly*. With 1000 examples, 1-NN is worse than predicting the mean.

The repair is to **stretch the axes**: use $d(\mathbf x,\mathbf x')^2=\sum_jz_j^2(x_j-x'_j)^2$ and choose the factors $z_j$ by cross-validation. Setting $z_j=0$ removes attribute $j$. Leave-one-out is particularly cheap here, because "retraining" means crossing one line out of the notebook. We will meet these $z_j$ again under the name of ARD lengthscales, chosen by gradient ascent instead of search (P3.7). Letting the stretch vary from place to place is possible and usually overfits.

> [!PITFALL]
> **Always standardize first.** If income is measured in euros and age in years, "nearest" means "nearest in income". This is the same trap as in ridge regression (P2.2), but there it merely distorted the penalty. Here it distorts the entire model.

#### The curse, once more

In P1.3 we computed that to capture 1% of uniform data in ten dimensions a cube needs 63% of every axis, and that distances concentrate. For $K$-NN both facts are fatal in the same way: the "nearest" neighbour is neither near nor much nearer than the others. There are two honest escapes: a target that depends on few directions (stretch the axes), or data that live near a low-dimensional manifold. The number that counts is the *intrinsic* dimension.

#### Finding neighbours quickly

The naive search costs $O(ND)$ per query.

**$k$-d trees.** Split the data at the median of one coordinate, then each half at the median of another, and so on. A query walks down to its leaf in $O(\log N)$ steps and gets a candidate at distance $r$. Going back up, it must visit the other side of a splitting plane only if that plane is closer than $r$. In low dimension most branches are pruned. In high dimension $r$ is so large that the ball crosses almost every plane. I counted, for 10,000 uniform points, the fraction of the data that an exact 1-NN query examines:

| dimension $D$ | 2 | 4 | 8 | 12 | 16 | 20 |
|---|---|---|---|---|---|---|
| fraction visited | 0.2% | 0.7% | 7.8% | 82% | 99.6% | 100% |

Beyond about ten (intrinsic) dimensions the tree is an expensive way to do a full scan.

**Locality-sensitive hashing** gives up exactness. Choose a random hash function under which *near points collide more often than far points*. For angles: draw a random direction $\mathbf r$ and hash to the bit $\mathbb I[\mathbf r^\top\mathbf x\ge0]$. Two vectors at angle $\theta$ are separated exactly when the random hyperplane falls between them, so

$$
P(\text{same bit})=1-\frac\theta\pi=:p
$$

One bit hardly discriminates. Amplify: concatenate $b$ bits (all must agree: probability $p^b$) and use $L$ independent tables (at least one must match):

$$
P(\text{candidate})=1-(1-p^b)^L
$$

| angle | 1 bit | $b=10$, $L=1$ | $b=10$, $L=20$ |
|---|---|---|---|
| $15^\circ$ | $0.917$ | $0.419$ | $0.99998$ |
| $60^\circ$ | $0.667$ | $0.017$ | $0.295$ |
| $90^\circ$ | $0.500$ | $0.001$ | $0.019$ |

The *and* makes collisions selective, the *or* wins the near ones back. Only the candidates are then compared exactly. (Our books mention tree indexing; LSH is an addition of mine, because today's vector databases live on this family of ideas.)

#### Locally weighted regression (LOESS)

$K$-NN fits a *constant* near the query. Why not a line? For each query $\mathbf x_*$ solve a small weighted least-squares problem in which near examples count more:

$$
\hat{\boldsymbol\beta}(\mathbf x_*)=\arg\min_{\boldsymbol\beta}\sum_n\omega_n\big(y_n-\boldsymbol\beta^\top\boldsymbol\phi(\mathbf x_n)\big)^2,\qquad\omega_n=\kappa_h\big(d(\mathbf x_*,\mathbf x_n)\big),\quad\boldsymbol\phi(\mathbf x)=(1,\mathbf x)
$$

With $\boldsymbol\Omega=\operatorname{diag}(\omega_n)$ the normal equations of P2.1 become weighted:

$$
\boxed{\;\hat f(\mathbf x_*)=\boldsymbol\phi(\mathbf x_*)^\top(\boldsymbol\Phi^\top\boldsymbol\Omega\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\boldsymbol\Omega\,\mathbf y=\sum_n w_n(\mathbf x_*)\,y_n\;}
$$

Use the fit for this one query and throw it away. Mitchell lists three choices for the error: only the $K$ nearest points, all points with weights, or the $K$ nearest *with* weights. The last is the practical one, since its cost does not grow with $N$. He also gives the gradient rule $\Delta\beta_j=\eta\sum_{n\in\mathcal N_K}\omega_n(y_n-\hat f(\mathbf x_n))\phi_j(\mathbf x_n)$: least mean squares with each error multiplied by its closeness. Since the problem is linear, solve it directly instead.

> [!MATH]
> **Why the line is worth it.** *A local line reproduces every linear function exactly, whatever the weights and wherever the data lie.* If $y_n=\mathbf c^\top\boldsymbol\phi(\mathbf x_n)$, then $\mathbf y=\boldsymbol\Phi\mathbf c$ and $\hat f(\mathbf x_*)=\boldsymbol\phi_*^\top(\boldsymbol\Phi^\top\boldsymbol\Omega\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\boldsymbol\Omega\boldsymbol\Phi\mathbf c=\boldsymbol\phi_*^\top\mathbf c$.
>
> A local *constant* does not. At the left edge of the data all neighbours are on the right, so a rising function is overestimated. With $y=x$, points at $0,1,2$, a Gaussian weight with $h=1$ and the query at $x_*=0$: the weights are $1,\,0.607,\,0.135$ and the weighted mean is $0.50$ instead of $0$. The local line gives $0$ exactly.
>
> In general the bias of the local constant at a boundary is $O(h)$; that of the local line is $O(h^2)$ everywhere.

**Worked example.** $x=(0,1,2,3)$, $y=(1,3,4,4)$, Gaussian weights with $h=1$, query $x_*=0$. The weights are $(1,\,0.607,\,0.135,\,0.011)$. Weighted mean: $1.94$. Weighted line: intercept $1.09$ and slope $1.63$, so the prediction is $1.09$, close to the observed $1$.

#### Case-based reasoning

What if the instances are not points but *stories*: legal precedents, support tickets, engineering designs? **Case-based reasoning** keeps two of the three ideas of $K$-NN (be lazy; use similar cases) and drops the third (points in Euclidean space).

*Mitchell's example, CADET,* helps to design water taps. Its library holds about 75 mechanical designs. Each case stores a *structure* (say, a T-junction of pipes) and its *function* as a graph of influences: "outflow $Q_3$ rises with inflow $Q_1$", "rises with $Q_2$". A new problem states only the desired function: "the control signal $C_t$ must influence the mixed temperature, $C_f$ the flow". CADET looks for stored cases whose function graph matches a *subgraph* of the wanted one. If nothing fits, it rewrites the graph with general knowledge: "$A$ increases $B$" may be replaced by "$A$ increases some $x$, and $x$ increases $B$". Several matching pieces are then assembled.

| | $K$-NN | Case-based reasoning |
|---|---|---|
| instance | vector | symbolic description, graph |
| similarity | Euclidean distance | e.g. size of the largest shared subgraph |
| combining cases | average or vote | knowledge-based assembly, may need backtracking |
| typical failure | irrelevant attributes | retrieved cases do not fit together |

The usual cycle is *retrieve, reuse, revise, retain*. A failure is useful: a case that looked similar but proved useless tells you that the *similarity measure* must be corrected. (A modern echo: a language model that retrieves documents and assembles an answer is case-based reasoning with learned similarity.) In P3.3 we will see a more disciplined way to compare graphs and strings: kernels.

#### Lazy versus eager

The difference in speed is obvious. Is there a difference in *what can be learned*?

> [!KEY]
> A lazy learner sees the query $\mathbf x_*$ *before* it chooses how to generalize. An eager learner has already committed. With the **same hypothesis space** $\mathcal H$, the lazy one is therefore richer: locally weighted linear regression uses a different line for every query, so its implicit global function is curved, although $\mathcal H$ contains only lines.

| | Lazy | Eager |
|---|---|---|
| Examples | $K$-NN, LOESS, CBR | linear models, trees, neural networks, RBF networks |
| Training | store: $O(1)$ per example | expensive |
| Query | expensive: search and maybe fit | cheap |
| Memory | all the data | parameters only |
| New example | append it | retrain, or use an online rule |
| Forget one example (privacy) | delete it | hard |
| Approximation | many local ones, targeted at the query | one global one |
| Loses information? | never | whatever the parameters cannot hold |

Radial basis function networks (P3.2) stand in between: they are built from local bumps, but the bumps are placed at training time, around the *data* and not around the unknown queries.

#### The limits of matching local templates

Now the most important criticism of everything local. It comes from Bengio (*FTML* §3.1), and it explains why this Part is not the last one of the guide.

A local method can be read as a two-layer machine. Layer one compares the input with stored **templates**. Layer two adds up the matches. It generalizes through one assumption only, *smoothness*: the answer here resembles the answer nearby. For that to work, every "bump" of the target function needs its own examples.

> [!MATH]
> **Counting bumps.** Let $f(\mathbf x)=b+\sum_{i=1}^{k}a_ie^{-\gamma\lVert\mathbf x-\mathbf x_i\rVert^2}$ be a Gaussian kernel machine with $k$ templates of one common width. *Along any straight line, $f$ changes sign at most $2k$ times* (unless it vanishes on the whole line).
>
> **Proof.** On the line $\mathbf x=\mathbf u+t\mathbf v$ with $\lVert\mathbf v\rVert=1$, each Gaussian becomes a constant times $e^{-\gamma(t-t_i)^2}$, where $t_i$ is the projection of $\mathbf x_i$ onto the line. Differentiate, and use $e^{-\gamma(t-t_i)^2}=e^{-\gamma t^2}e^{2\gamma t_it}e^{-\gamma t_i^2}$:
>
> $$f'(t)=e^{-\gamma t^2}\sum_{i}(\text{linear polynomial in }t)\cdot e^{2\gamma t_it}.$$
>
> A sum $\sum_iP_i(t)e^{s_it}$ with $k$ distinct real exponents has at most $\sum_i(\deg P_i+1)-1$ real zeros. (Induction with Rolle's theorem: multiply by $e^{-s_1t}$, differentiate $\deg P_1+1$ times to destroy the first term, and count.) Here this is $2k-1$. By Rolle again, $f$ has at most one zero more than $f'$, so at most $2k$. $\blacksquare$
>
> *Consequence:* a target that changes sign $S$ times along a line needs at least $S/2$ templates, hence at least $S/2$ training examples.

The number of *variations* decides, not the dimension as such. But the number of variations can grow exponentially with the dimension. The extreme case is **parity**: $y=1$ if the number of ones among $D$ bits is odd. Flip any one bit, and the answer flips. So *every nearest neighbour has the wrong label.* I trained on a random half of the $2^{10}=1024$ inputs and tested on the other half:

| method | test accuracy |
|---|---|
| coin toss | 50% |
| 1-NN | **0.1%** |
| 5-NN | **5%** |
| SVM with a Gaussian kernel ($\gamma=1$), 100% correct on the training half | **16%** |

These methods are not merely ignorant. They are *confidently wrong*, because smoothness is exactly the wrong assumption. Yet parity is a trivial program: a short loop with an XOR. A model that can *compose* features represents it with a handful of units (Part 7).

> [!TEACHER NOTE]
> Do not conclude that kernels are bad. Bengio's argument has a condition: local methods fail on functions with *many variations that share an underlying regularity*. If the variations have no regularity, nobody can do better than a local method. If there are few variations, a local method is excellent and simple. Speech and vision are of the first kind; a great many tables in industry are not. There is also a third way: **learn the space in which you compare**. A deep network followed by a kernel or a nearest-neighbour rule on its last layer is exactly that, and modern retrieval systems work this way. Part 11 returns to this subject under the name *distributed representations*.

### Step 4 — Algorithmic recipe

1. Standardize every feature; remove or down-weight irrelevant ones.
2. Choose $K$ (or $h$) by leave-one-out or cross-validation; try $K=1,3,5,9,17,33,\dots$, odd for two classes.
3. For regression prefer local *linear* fits, especially near boundaries.
4. Up to about ten dimensions use a $k$-d tree; beyond, use brute force with matrix operations or an approximate index such as LSH.
5. Compare with a linear model. If $K$-NN is much better, the target is nonlinear and smooth. If it is much worse, suspect the distance.

```python
import numpy as np

def knn_predict(X, y, Xq, K, weighted=False):
    d2 = ((Xq[:, None, :] - X[None, :, :])**2).sum(-1)       # all squared distances
    idx = np.argsort(d2, axis=1, kind="stable")[:, :K]       # K nearest per query
    votes = np.zeros((len(Xq), y.max() + 1))
    for q, nb in enumerate(idx):
        w = 1 / np.maximum(d2[q, nb], 1e-12) if weighted else np.ones(K)
        np.add.at(votes[q], y[nb], w)
    return votes.argmax(1)

def local_linear(x, y, xq, h):
    w = np.exp(-(x - xq)**2 / (2 * h**2))                    # Gaussian closeness
    Phi = np.c_[np.ones_like(x), x - xq]  # centred: intercept = prediction
    return np.linalg.solve((Phi.T * w) @ Phi, (Phi.T * w) @ y)[0]

X = np.array([[1, 0], [0, 2], [2, 1], [-2, 2], [3, 3]]); y = np.array([1, 0, 0, 1, 0])
q = np.zeros((1, 2))
assert [knn_predict(X, y, q, K)[0] for K in (1, 3, 5)] == [1, 0, 0]
assert [knn_predict(X, y, q, K, True)[0] for K in (1, 3, 5)] == [1, 1, 1]
x1 = np.arange(4.0)
# reproduces lines exactly
assert abs(local_linear(x1, 2 * x1 + 1, 0.3, 1.0) - 1.6) < 1e-10
assert abs(local_linear(x1, np.array([1., 3, 4, 4]), 0.0, 1.0) - 1.0935) < 1e-3
```

### Step 5 — Cross-book synthesis

| Topic | Mitchell | Bishop | Murphy | Goodfellow | Bengio FTML |
|---|---|---|---|---|---|
| $K$-NN | §8.2, **Voronoi, distance weights, axis stretching** | §2.5.2, from density estimation | §1.4.2, §14.7.3 | §5.7.3, capacity and irrelevant features | §3.1, as a template matcher |
| Cover–Hart | cited | stated | stated | stated, loosely | — |
| Curse of dimensionality | irrelevant attributes | cells, shells | **edge length $f^{1/D}$** | number of regions | **number of variations** |
| Locally weighted regression | **§8.3, three criteria** | — | §14.7.5, closed form | — | — |
| Case-based reasoning; lazy vs eager | **§8.5, §8.6** | — | — | — | — |

Mitchell and Bengio use the phrase "curse of dimensionality" for different illnesses. Mitchell means *irrelevant* attributes that drown the relevant ones. Bengio insists that dimension as such is innocent: what costs data is the number of ups and downs of the target. Both are right about their own illness, and the cures differ. For the first, stretch the axes. For the second, change the representation.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Reporting the *training* error of 1-NN. It is always zero (each point is its own neighbour). Use leave-one-out.
> - Believing that $K$-NN "has no parameters". It has $K$, the metric, and $N$ stored examples: its capacity grows with the data.
> - Unbalanced classes: with 95% negatives a neighbourhood is mostly negative everywhere. Threshold $K_c/K$ against the prior instead of $\frac12$.
> - Extrapolation: outside the data the prediction of $K$-NN is a constant. LOESS continues a line, which can be worse.

Check yourself.

> [!CHECKPOINT]
>
> 1. Three equally likely classes with $\eta=(0.8,0.1,0.1)$ everywhere. Give the Bayes error, the limiting 1-NN error and the Cover–Hart upper bound.
> 2. Why does leave-one-out cost nothing extra for $K$-NN?
> 3. Mitchell's Exercise 8.2 replaces the weight $\omega_n$ by $\omega_n$ (fractional) copies of example $n$. What changes?
> 4. A 1-NN classifier on $D$-bit parity is trained on *all* $2^D$ inputs except the query. What does it answer?
>
> **Answers.** (1) $R^*=0.2$; $1-(0.64+0.01+0.01)=0.34$; bound $0.2(2-1.5\cdot0.2)=0.34$. Equality, because the losing classes are equally likely. (2) There is no training to repeat: exclude the point itself from its own neighbour list. (3) Nothing: $\omega_n$ copies contribute $\omega_n(y_n-\hat f_n)^2$ to the sum. Weighting *is* fractional replication. (4) Always the wrong answer: all $D$ nearest neighbours differ in one bit and have the opposite parity.

---

## P3.2 — Density Estimation and Radial Basis Functions

### Step 1 — Intuition

Drop a grain of sand on the floor for every data point. Where the grains lie densely, the probability is high. But a grain has no width, and we want a smooth landscape. So replace each grain by a small heap. The heaps overlap and add up, and the landscape appears.

Everything in this module is that picture. The only delicate question is the width of the heap. Too narrow, and you see individual grains. Too wide, and two hills melt into one.

### Step 2 — Visual mental model

```
data:         |  | |                    | |  |

narrow h:    /\ /\/\                   /\/\ /\       spikes: noise is taken for structure

good h:       .-~~-.                    .-~~-.
            _/      \__________________/      \_     two hills

wide h:       ___.--~~~~~~~~~~~~~~~~~~~~--.___       one hill: structure is taken for noise
```

Keep the three curves in mind. The bandwidth $h$ is to a density what the degree is to a polynomial and what $K$ is to $K$-NN, with one reversal: *large* $h$ is the *simple* model.

### Step 3 — Full development

#### Histograms

Cut the axis into bins of width $\Delta$, count $n_i$ points in bin $i$, and normalize:

$$
\hat p(x)=\frac{n_i}{N\Delta}\qquad\text{for }x\text{ in bin }i
$$

It integrates to one, it can be updated point by point, and the data may be discarded afterwards. For a quick look in one or two dimensions it is perfect. But it jumps at the bin edges, for reasons that have nothing to do with the data, it depends on where the first bin starts, and $M$ bins per axis need $M^D$ cells. It teaches two lessons that survive: *use the points in a neighbourhood*, and *choose the size of the neighbourhood with care*.

#### The master formula

Take a small region $\mathcal R$ of volume $V$ around $\mathbf x$, with probability $P=\int_{\mathcal R}p(\mathbf x')d\mathbf x'$. The number $K$ of the $N$ points that fall inside is binomial, with $\mathbb E[K/N]=P$ and $\operatorname{var}[K/N]=P(1-P)/N$. For large $N$, $K\approx NP$. If $p$ hardly varies inside $\mathcal R$, then $P\approx p(\mathbf x)V$. Together:

$$
\boxed{\;p(\mathbf x)\approx\frac K{NV}\;}
$$

The two approximations pull in opposite directions. The first wants *many* points inside (large $V$), the second a *small* region. This is bias against variance in its purest form. We can use the formula in two ways:

- **fix $V$, count $K$**: kernel density estimation;
- **fix $K$, measure $V$**: $K$-nearest-neighbour density estimation.

#### Kernel density estimation (Parzen windows)

Take as region a cube of side $h$ centred on $\mathbf x$. With $\kappa(\mathbf u)=1$ if all $\lvert u_i\rvert\le\frac12$ and $0$ otherwise, the count is $K=\sum_n\kappa\big(\frac{\mathbf x-\mathbf x_n}h\big)$, and with $V=h^D$

$$
\hat p(\mathbf x)=\frac1N\sum_{n=1}^N\frac1{h^D}\,\kappa\!\left(\frac{\mathbf x-\mathbf x_n}h\right)=\frac1N\sum_{n=1}^N\kappa_h(\mathbf x-\mathbf x_n)
$$

By symmetry of $\kappa$ we may read this the other way round: not one cube around $\mathbf x$, but *$N$ cubes, one around each data point*. Nothing forces us to use cubes. Any $\kappa\ge0$ with $\int\kappa=1$ gives a proper density; the Gaussian gives a smooth one:

$$
\hat p(\mathbf x)=\frac1N\sum_{n=1}^N\frac1{(2\pi h^2)^{D/2}}\exp\!\left(-\frac{\lVert\mathbf x-\mathbf x_n\rVert^2}{2h^2}\right)
$$

(Bishop's Eq. 2.250 prints the exponent $\frac12$ instead of $\frac D2$; it is right only in one dimension.)

| Smoothing kernel | $\kappa(u)$ | Support | Smoothness |
|---|---|---|---|
| Boxcar | $\frac12\mathbb I[\lvert u\rvert\le1]$ | compact | jumps |
| Epanechnikov | $\frac34(1-u^2)\mathbb I[\lvert u\rvert\le1]$ | compact | kink at the edge |
| Tri-cube | $\frac{70}{81}(1-\lvert u\rvert^3)^3\mathbb I[\lvert u\rvert\le1]$ | compact | two derivatives at the edge |
| Gaussian | $\frac1{\sqrt{2\pi}}e^{-u^2/2}$ | everywhere | infinitely smooth |

A **smoothing kernel** satisfies $\int\kappa=1$, $\int u\,\kappa=0$ and $0<\int u^2\kappa<\infty$. Compact support is convenient: far points contribute exactly zero and can be skipped with a neighbour index. The *shape* of $\kappa$ matters little. The *width* matters enormously.

**Worked example.** Data $1,2,2,5$. At $x=2$ a box of total width 2 covers $[1,3]$ and holds three points: $\hat p=\frac3{4\cdot2}=0.375$. A Gaussian with $h=1$ gives $\frac14(0.242+0.399+0.399+0.004)=0.261$. At $x=3.5$ the box is empty and claims probability *zero*; the Gaussian says $0.102$.

#### Choosing the bandwidth

> [!MATH]
> **Bias, variance and the best $h$ (one dimension).** Let $\mu_2=\int u^2\kappa(u)du$ and $R(g)=\int g(u)^2du$.
>
> *Bias.* $\mathbb E[\hat p(x)]=\int\kappa_h(x-x')p(x')dx'=\int\kappa(u)\,p(x-hu)\,du$. Expand $p(x-hu)=p-hu\,p'+\frac12h^2u^2p''-\dots$. The linear term integrates to zero, so
>
> $$\text{bias}\approx\tfrac12h^2\mu_2\,p''(x).$$
>
> Hills ($p''<0$) are lowered and valleys filled: smoothing blurs.
>
> *Variance.* $\operatorname{var}[\hat p(x)]\approx\frac1N\int\kappa_h(x-x')^2p(x')dx'\approx\dfrac{p(x)\,R(\kappa)}{Nh}$. The effective number of points is $Nh$.
>
> *Total.* Integrate bias² plus variance over $x$: $\;\frac14h^4\mu_2^2R(p'')+\dfrac{R(\kappa)}{Nh}$. Setting the derivative to zero gives
>
> $$h^*=\left(\frac{R(\kappa)}{\mu_2^2\,R(p'')\,N}\right)^{1/5},\qquad\text{error}\propto N^{-4/5}.$$
>
> *Gaussian kernel, Gaussian truth.* Here $\mu_2=1$, $R(\kappa)=\frac1{2\sqrt\pi}$ and $R(p'')=\frac3{8\sqrt\pi\,\sigma^5}$, so
>
> $$\boxed{\;h=\Big(\frac4{3N}\Big)^{1/5}\sigma\approx1.06\,\sigma N^{-1/5}\;}\qquad\blacksquare$$

In $D$ dimensions the variance is of order $1/(Nh^D)$, the best bandwidth scales as $N^{-1/(D+4)}$ and the error only as $N^{-4/(D+4)}$. To halve the error you need $2^{5/4}=2.4$ times more data for $D=1$, but $2^{14/4}=11.3$ times more for $D=10$. The curse of dimensionality, as an exponent.

The rule of thumb assumes that the truth is one Gaussian hill. Use a robust width estimate, $\hat\sigma=1.4826\cdot\operatorname{median}\lvert x-\operatorname{median}(x)\rvert$, against outliers. Against *several* hills nothing helps except looking at the data. The general method is **leave-one-out likelihood**:

$$
\max_h\sum_n\ln\Big[\frac1{N-1}\sum_{m\ne n}\kappa_h(x_n-x_m)\Big]
$$

> [!PITFALL]
> The exclusion $m\ne n$ is essential. With it removed, each point sits on its own spike, and the likelihood grows without bound as $h\to0$. Maximum likelihood "learns" to memorize. On the 200 points of the next experiment the mean training log likelihood is $-1.23$ for $h=0.1$, $-0.78$ for $h=0.01$ and $+0.78$ for $h=0.001$.

*An experiment.* 200 points from two hills at $\pm2$, each with standard deviation $0.5$. The global standard deviation is $2.06$, so the rule of thumb gives $h=0.76$, which is wider than the hills themselves. Leave-one-out gives $h=0.22$. The integrated squared error is $0.048$ for the rule and $0.003$ for leave-one-out: **fifteen times smaller**.

#### $K$-nearest-neighbour density estimation

A single $h$ is wrong somewhere: too wide in the crowd, too narrow in the desert. Fix $K$ instead, and let the ball around $\mathbf x$ grow until it holds $K$ points: $\hat p(\mathbf x)=\frac K{N\,V_K(\mathbf x)}$. The resolution adapts to the data. But the result is not a density. In one dimension, far to the right, the ball reaches back to the $K$-th largest point, so $V\approx2x$ and $\hat p\sim\frac K{2Nx}$. The integral of $1/x$ diverges. Use it inside Bayes' rule, where $V$ cancels (P3.1), and not as a density.

#### From densities to regression: Nadaraya–Watson

We want $f(\mathbf x)=\mathbb E[y\mid\mathbf x]$, the best prediction under squared loss (P1.10). Estimate the *joint* density with a product kernel and take the conditional mean.

> [!MATH]
> With $\hat p(\mathbf x,y)=\frac1N\sum_n\kappa_h(\mathbf x-\mathbf x_n)\,\kappa_h(y-y_n)$,
>
> $$\hat f(\mathbf x)=\frac{\int y\,\hat p(\mathbf x,y)\,dy}{\int\hat p(\mathbf x,y)\,dy}=\frac{\sum_n\kappa_h(\mathbf x-\mathbf x_n)\int y\,\kappa_h(y-y_n)dy}{\sum_n\kappa_h(\mathbf x-\mathbf x_n)\int\kappa_h(y-y_n)dy}.$$
>
> A smoothing kernel has mass one and mean zero, so the lower integral is $1$ and the upper one is $y_n$:
>
> $$\boxed{\;\hat f(\mathbf x)=\sum_nw_n(\mathbf x)\,y_n,\qquad w_n(\mathbf x)=\frac{\kappa_h(\mathbf x-\mathbf x_n)}{\sum_m\kappa_h(\mathbf x-\mathbf x_m)}\;}\qquad\blacksquare$$

This is the distance-weighted average of P3.1, now with a pedigree. The weights are positive and sum to one, so the prediction is a *convex combination* of the observed targets. It can never leave their range, and it is the local-*constant* fit whose boundary bias we met in P3.1. The construction gives more than the mean: the whole conditional density $\hat p(y\mid\mathbf x)=\sum_nw_n(\mathbf x)\kappa_h(y-y_n)$, a mixture, which may well have two peaks.

**A second derivation, from noisy inputs** (Bishop §6.3). Suppose the *inputs* are uncertain: the true input is $\mathbf x_n+\boldsymbol\xi$ with $\boldsymbol\xi\sim\nu$. Minimize the expected error over all functions $f$:

$$
E[f]=\frac12\sum_n\int\big(f(\mathbf x_n+\boldsymbol\xi)-y_n\big)^2\nu(\boldsymbol\xi)\,d\boldsymbol\xi=\frac12\int\sum_n\big(f(\mathbf z)-y_n\big)^2\nu(\mathbf z-\mathbf x_n)\,d\mathbf z
$$

The functional derivative (P1.6) at $\mathbf z$ is $\sum_n(f(\mathbf z)-y_n)\nu(\mathbf z-\mathbf x_n)=0$. Solve for $f(\mathbf z)$, and Nadaraya–Watson appears with $\kappa_h=\nu$. *Smoothing with a bump is optimal when your inputs are blurred by that bump.*

#### Radial basis function networks

Nadaraya–Watson *averages* the targets. Alternatively, use the bumps as **basis functions** and *solve* for the weights:

$$
f(\mathbf x)=\sum_{m=1}^{M}w_m\,h(\lVert\mathbf x-\mathbf c_m\rVert)\;(+\,w_0),\qquad h(r)=e^{-r^2/2s^2}\text{ for instance}
$$

It is a network with one hidden layer: hidden unit $m$ asks "how close is the input to my centre $\mathbf c_m$?", and the output adds the answers. Once centres and widths are fixed, it is a *linear model*, and all of Part 2 applies.

**Exact interpolation.** Historically the centres are the data themselves, $M=N$, and we demand $f(\mathbf x_n)=y_n$ for all $n$: $\mathbf K\mathbf w=\mathbf y$ with $K_{nm}=h(\lVert\mathbf x_n-\mathbf x_m\rVert)$. For the Gaussian and distinct points, $\mathbf K$ is positive definite, so the solution exists and is unique.

**With noise** interpolation is overfitting. Add a penalty: $\mathbf w=(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y$. Regularization theory (Poggio and Girosi) says where this comes from: minimize squared error plus a penalty on roughness, $\lambda\lVert\mathcal D f\rVert^2$ with a differential operator $\mathcal D$, over *all* functions. The solution is a sum of $N$ copies of the Green's function of $\mathcal D^\dagger\mathcal D$, one on each data point. If the operator treats all directions alike, the bumps are radial. In P3.3 this becomes the representer theorem.

**Worked example: averaging versus solving.** Data $x=(0,1,3)$, $y=(1,3,2)$; Gaussian bumps of width 1; query $x_*=1.5$ with $\mathbf k_*=(0.325,\,0.882,\,0.325)$.

| Method | weights on $\mathbf k_*$ | $f(1.5)$ | value at $x=0,1,3$ | $f(10)$ |
|---|---|---|---|---|
| Nadaraya–Watson | $y_n/\sum_mk_m$ | $2.36$ | $1.77,\;2.22,\;2.11$ | $2.00$ |
| RBF interpolation | $\mathbf K^{-1}\mathbf y=(-1.12,\,3.47,\,1.54)$ | $3.20$ | $1,\;3,\;2$ | $0.00$ |
| RBF, $\lambda=0.1$ | $(-0.73,\,2.95,\,1.46)$ | $2.84$ | $1.07,\;2.70,\;1.85$ | $0.00$ |

Three characters. The averager never leaves the range of the data and clings to the last value far away. The interpolator hits every point and may overshoot ($3.20$ is above every target). And far from the data an RBF expansion falls back to *zero*, or to $w_0$. To avoid the holes, some people **normalize** the basis functions, $h_m(\mathbf x)/\sum_{m'}h_{m'}(\mathbf x)$, so that somebody is always responsible.

**The width.** Take the same three points and make the bumps wider:

| width $s$ | $0.5$ | $1$ | $3$ | $10$ |
|---|---|---|---|---|
| condition number of $\mathbf K$ | $1.3$ | $4.3$ | $180$ | $23{,}000$ |
| largest $\lvert w_m\rvert$ | $2.9$ | $3.5$ | $66$ | $8283$ |

Narrow bumps do not talk to each other, and the function drops to zero between the points. Wide bumps are nearly the same function, and the weights become giants that cancel. Somewhere in the middle, or with a penalty, lies the useful regime.

**Fewer centres.** With large $N$ choose $M\ll N$ centres:

| Strategy | Remark |
|---|---|
| random subset of the data | simple, a good baseline |
| uniform grid | only in one, two or three dimensions |
| cluster centres ($K$-means or EM, Part 5) | follows the density of the *inputs*; but crowded regions are not necessarily where the *output* is difficult |
| orthogonal least squares | add greedily the data point that reduces the error most |
| all data as centres, then a sparse prior | $\ell_1$: the *L1VM*; ARD: the *RVM* (P3.6) |

Training has two stages: first the centres and widths from the inputs alone, then the output weights by linear least squares. That is far quicker than backpropagation, and it is also the weakness: the centres are chosen without looking at the target. The four corner points of XOR, for instance, are easily separated with one bump on each of them, while no linear classifier can do it.

### Step 4 — Algorithmic recipe

1. *Density in one or two dimensions:* Gaussian KDE, starting from the rule of thumb with a robust $\hat\sigma$; then leave-one-out; then *look* at the curve for $h/2$, $h$, $2h$.
2. *Density in more than about five dimensions:* do not use KDE. Use a mixture (Part 5) or another parametric model.
3. *Smooth curve through noisy data:* local linear regression, or better a Gaussian process (P3.7).
4. *Fast nonlinear model with a fixed budget:* an RBF network with $M$ centres and a ridge penalty.

```python
import numpy as np

gauss = lambda u: np.exp(-u**2 / 2) / np.sqrt(2 * np.pi)

def kde(xq, X, h):
    return gauss((np.atleast_1d(xq)[:, None] - X) / h).mean(1) / h

def loo_loglik(X, h):
    G = gauss((X[:, None] - X) / h) / h
    np.fill_diagonal(G, 0.0)  # never let a point vote for itself
    return np.log(G.sum(1) / (len(X) - 1)).mean()

def nadaraya_watson(xq, X, y, h):
    W = gauss((np.atleast_1d(xq)[:, None] - X) / h)
    return (W @ y) / W.sum(1)

assert abs(kde(2.0, np.array([1., 2, 2, 5]), 1.0)[0] - 0.2611) < 1e-4
X, y = np.array([0., 1, 3]), np.array([1., 3, 2])
assert abs(nadaraya_watson(1.5, X, y, 1.0)[0] - 2.364) < 1e-3
K = np.exp(-(X[:, None] - X)**2 / 2); k = np.exp(-(1.5 - X)**2 / 2)
assert abs(k @ np.linalg.solve(K, y) - 3.2006) < 1e-3  # interpolation
assert abs(k @ np.linalg.solve(K + 0.1 * np.eye(3), y) - 2.8415) < 1e-3     # regularized

rng = np.random.default_rng(0)
two = np.r_[rng.normal(-2, .5, 100), rng.normal(2, .5, 100)]
rule = (4 / (3 * 200))**0.2 * two.std()
hs = np.geomspace(0.05, 2, 60); best = hs[np.argmax([loo_loglik(two, h) for h in hs])]
assert best < rule / 2  # the rule of thumb oversmooths two hills
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Mitchell |
|---|---|---|---|
| Histogram, $K/(NV)$ | **§2.5** | — | — |
| KDE | §2.5.1 | §14.7.1–14.7.2, more kernels | — |
| Bandwidth | "neither too large nor too small" | rule of thumb, robust scale (§14.7.4) | — |
| Nadaraya–Watson | §6.3.1, **also from noisy inputs** | §14.7.4 | distance-weighted averages (§8.2.1) |
| RBF networks | §6.3, Green's functions | §14.3.1, as a GLM on kernel features | **§8.4, as a bridge between lazy and eager** |

Murphy prints the bandwidth rule $h=(4/3N)^{1/5}\hat\sigma$ in his section on *regression*. As the derivation above shows, it optimizes the estimate of a *density*. For regression the best $h$ depends on the curvature of $f$ and on the noise, not on the spread of $x$; use cross-validation.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Using the training likelihood to choose $h$ (it chooses $h=0$).
> - One bandwidth for features on different scales. Standardize, or use one $h_j$ per dimension.
> - Forgetting that an RBF network without a constant term predicts zero far away.
> - Expecting KDE to cluster. It gives a landscape and no labels.

Check yourself.

> [!CHECKPOINT]
>
> 1. What does Nadaraya–Watson predict for $h\to0$ and for $h\to\infty$?
> 2. Why can Nadaraya–Watson never predict a value above the largest training target, while an RBF network can?
> 3. You have $N=1000$ points in one dimension and are satisfied with the density estimate. For the same quality in $D=6$, would $N=10{,}000$ suffice?
>
> **Answers.** (1) For $h\to0$ the nearest neighbour gets all the weight: 1-NN. For $h\to\infty$ all weights are equal: the global mean. (2) Its weights are nonnegative and sum to one. RBF weights solve a linear system and may be negative or large. (3) No. The error scales as $N^{-4/5}$ in one dimension and as $N^{-4/10}$ in six. Ignoring constants, $N_6^{-0.4}=1000^{-0.8}$ gives $N_6=1000^2$, a million.

---

## P3.3 — Kernels, Mercer's Theorem and Function Spaces

### Step 1 — Intuition

Suppose I give you no coordinates of the cities of a country, only a table of similarities between every pair. Can you still do geometry? If the table contains *inner products*, yes: from inner products follow lengths ($\lVert\mathbf a\rVert^2=\langle\mathbf a,\mathbf a\rangle$), distances and angles. The coordinates were never needed.

That is the kernel idea. Many learning algorithms look at the inputs *only through inner products*. Replace each inner product by some other function $k(\mathbf x,\mathbf x')$, and the algorithm runs, unchanged, in another space. That space may have a million dimensions, or infinitely many. We never go there. We only ask for the similarity of pairs.

Two questions must be answered. *Which functions $k$ are inner products somewhere?* (Mercer's theorem.) *And why is it enough to look at $N$ points, if the space is infinite?* (The representer theorem.)

### Step 2 — Visual mental model

```
   input space                    feature space  (z1, z2) = (x1², x2²)

      o  o  o                      z2 |
    o  x  x  o                        | o
    o x  +  x o       φ               |  o o
    o  x  x  o     -------->          | x  o o          a straight line
      o  o  o                         |x x   o o        separates them
                                      +-----------> z1
  no line separates x and o
```

A circle in the plane becomes a straight line after squaring the coordinates, since $x_1^2+x_2^2=r^2$ is linear in $z_1$ and $z_2$. *Linear methods in feature space are nonlinear methods in input space.* The kernel is the messenger who knows the inner products upstairs and saves us the stairs.

### Step 3 — Full development

#### The dual of ridge regression, and the Gram matrix

In P2.2 we met the identity $(\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I)^{-1}\boldsymbol\Phi^\top=\boldsymbol\Phi^\top(\boldsymbol\Phi\boldsymbol\Phi^\top+\lambda\mathbf I)^{-1}$. Here is where it wanted to go. Let us rederive it in a way that shows the structure.

> [!MATH]
> **Kernel ridge regression.** Minimize $J(\mathbf w)=\frac12\sum_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n)-y_n)^2+\frac\lambda2\lVert\mathbf w\rVert^2$. Set the gradient to zero:
>
> $$\mathbf w=\sum_na_n\boldsymbol\phi(\mathbf x_n)=\boldsymbol\Phi^\top\mathbf a,\qquad a_n=\frac{y_n-\mathbf w^\top\boldsymbol\phi(\mathbf x_n)}\lambda.$$
>
> The optimal weight vector is a combination of the training features, and each coefficient is the scaled *residual* of its point. Insert $\mathbf w=\boldsymbol\Phi^\top\mathbf a$ into the definition of $\mathbf a$, with the **Gram matrix** $\mathbf K=\boldsymbol\Phi\boldsymbol\Phi^\top$, $K_{nm}=\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_m)=k(\mathbf x_n,\mathbf x_m)$:
>
> $$\lambda\mathbf a=\mathbf y-\mathbf K\mathbf a\quad\Longrightarrow\quad\mathbf a=(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y.$$
>
> The prediction is
>
> $$\boxed{\;f(\mathbf x_*)=\mathbf w^\top\boldsymbol\phi(\mathbf x_*)=\sum_na_nk(\mathbf x_n,\mathbf x_*)=\mathbf k_*^\top(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y\;}\qquad\blacksquare$$

The feature map $\boldsymbol\phi$ has vanished. Only $k$ is left. The bill: we solve an $N\times N$ system, $O(N^3)$, instead of an $M\times M$ system, $O(M^3)$. That is a poor deal when $M\ll N$, and the only possible deal when $M=\infty$.

**Worked example (primal and dual agree).** $x=(-1,0,1,2)$, $y=(1,0,1,3)$, $\lambda=1$ and $k(x,x')=(1+xx')^2$. Expanding, $k=1+2xx'+x^2x'^2$, so the hidden features are $\boldsymbol\phi(x)=(1,\sqrt2x,x^2)$.

$$
\mathbf K=\begin{bmatrix}4&1&0&1\\1&1&1&1\\0&1&4&9\\1&1&9&25\end{bmatrix},\qquad
\mathbf a=\begin{bmatrix}0.2228\\-0.1978\\0.0891\\0.0836\end{bmatrix},\qquad
\mathbf w=\boldsymbol\Phi^\top\mathbf a=\begin{bmatrix}0.1978\\0.0473\\0.6462\end{bmatrix}
$$

At $x_*=3$: dual, $\mathbf k_*=(4,1,16,49)$ gives $f=6.215$. Primal, $0.1978+0.0473\cdot3\sqrt2+0.6462\cdot9=6.215$ ✓.

> [!KEY]
> **The kernel trick.** *If an algorithm can be written so that inputs enter only as inner products $\mathbf x^\top\mathbf x'$, replace them by a kernel $k(\mathbf x,\mathbf x')$, and you have the algorithm in the feature space of $k$.* Distances qualify too, because
>
> $$\lVert\boldsymbol\phi(\mathbf x)-\boldsymbol\phi(\mathbf x')\rVert^2=k(\mathbf x,\mathbf x)-2k(\mathbf x,\mathbf x')+k(\mathbf x',\mathbf x').$$

So $K$-NN can be kernelized immediately, and so can clustering and PCA (Part 5). The perceptron of P2.10 too: each mistake adds $y_n\boldsymbol\phi(\mathbf x_n)$ to $\mathbf w$, so $\mathbf w=\sum_na_ny_n\boldsymbol\phi(\mathbf x_n)$ where $a_n$ counts the mistakes on example $n$, and the prediction is $\operatorname{sign}\sum_na_ny_nk(\mathbf x_n,\mathbf x)$. The *kernel perceptron* (1964) is thirty years older than the SVM.

#### Which functions are kernels?

A symmetric function $k$ is called **positive semidefinite** (or a *Mercer kernel*) if for every finite set $\mathbf x_1,\dots,\mathbf x_N$ the Gram matrix is positive semidefinite: $\mathbf c^\top\mathbf K\mathbf c\ge0$ for all $\mathbf c$. Entries may be negative; it is the *matrix* that has no negative direction.

> [!MATH]
> **Theorem.** *$k$ is symmetric and positive semidefinite if and only if there are a Hilbert space $\mathcal H$ and a map $\boldsymbol\phi$ into it with $k(\mathbf x,\mathbf x')=\langle\boldsymbol\phi(\mathbf x),\boldsymbol\phi(\mathbf x')\rangle$.*
>
> **($\Leftarrow$)** $\mathbf c^\top\mathbf K\mathbf c=\sum_{n,m}c_nc_m\langle\boldsymbol\phi_n,\boldsymbol\phi_m\rangle=\big\lVert\sum_nc_n\boldsymbol\phi_n\big\rVert^2\ge0$.
>
> **($\Rightarrow$), finite version.** For a finite set of inputs diagonalize $\mathbf K=\mathbf U\boldsymbol\Lambda\mathbf U^\top$ with $\boldsymbol\Lambda\ge0$. Give point $n$ the features $\boldsymbol\phi(\mathbf x_n)=\boldsymbol\Lambda^{1/2}\mathbf U_{n,:}^\top$. Then $\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_m)=\mathbf U_{n,:}\boldsymbol\Lambda\mathbf U_{m,:}^\top=K_{nm}$. If one eigenvalue were negative we would need the square root of a negative number: the picture breaks exactly there.
>
> **($\Rightarrow$), general version (Moore–Aronszajn).** Let the feature of $\mathbf x$ be the *function* $\boldsymbol\phi(\mathbf x)=k(\cdot,\mathbf x)$: "how similar is everybody to me?" Take all finite combinations $f=\sum_na_nk(\cdot,\mathbf x_n)$, $g=\sum_mb_mk(\cdot,\mathbf x'_m)$ and define
>
> $$\langle f,g\rangle=\sum_{n,m}a_nb_mk(\mathbf x_n,\mathbf x'_m).$$
>
> It is symmetric and bilinear, and it does not depend on the chosen representation, because it equals $\sum_mb_mf(\mathbf x_m')=\sum_na_ng(\mathbf x_n)$. Positive semidefiniteness gives $\langle f,f\rangle\ge0$. Choose $g=k(\cdot,\mathbf x)$ to get the **reproducing property**
>
> $$\boxed{\;\langle f,k(\cdot,\mathbf x)\rangle=f(\mathbf x)\;}$$
>
> Cauchy–Schwarz then gives $\lvert f(\mathbf x)\rvert^2\le\langle f,f\rangle\,k(\mathbf x,\mathbf x)$, so $\langle f,f\rangle=0$ forces $f=0$: a true inner product. Completing the space (adding limits) yields a Hilbert space, and $\langle k(\cdot,\mathbf x),k(\cdot,\mathbf x')\rangle=k(\mathbf x,\mathbf x')$. $\blacksquare$

This space is the **reproducing kernel Hilbert space** (RKHS) of $k$. It is a space of *functions on the input space*, and evaluating a function at a point is an inner product.

**Mercer's theorem** (1909) describes the same features by an eigen-expansion. For a continuous positive semidefinite kernel on a compact set with a measure $\mu$ there are orthonormal eigenfunctions $\psi_i$ and eigenvalues $\lambda_i\ge0$, with $\int k(\mathbf x,\mathbf x')\psi_i(\mathbf x')d\mu(\mathbf x')=\lambda_i\psi_i(\mathbf x)$, such that

$$
k(\mathbf x,\mathbf x')=\sum_{i=1}^\infty\lambda_i\,\psi_i(\mathbf x)\psi_i(\mathbf x')
$$

It is $\mathbf K=\mathbf U\boldsymbol\Lambda\mathbf U^\top$ with functions instead of vectors, and $\sqrt{\lambda_i}\psi_i$ are the features.

> [!PITFALL]
> **Popular does not mean valid.** The "sigmoid kernel" $\tanh(a\,\mathbf x^\top\mathbf x'+b)$ was used in SVMs for years because it looks like a neural network. Take $x\in\{\frac12,1,2\}$ and $\tanh(xx'-1)$. The first diagonal entry is $\tanh(-\frac34)<0$: a vector with a *negative squared length*. The eigenvalues are $-0.96,\,-0.11,\,1.43$. An SVM solver may still return an answer, but the problem is no longer convex and the geometry is fiction.

#### Building new kernels

Nobody checks eigenvalues of all possible Gram matrices. We build complicated kernels from simple ones by rules that preserve validity. Let $k_1,k_2$ be kernels with features $\boldsymbol\phi_1,\boldsymbol\phi_2$.

| New kernel | Condition | Why it is valid |
|---|---|---|
| $c\,k_1$ | $c\ge0$ | $\mathbf c^\top(c\mathbf K_1)\mathbf c\ge0$; features $\sqrt c\,\boldsymbol\phi_1$ |
| $k_1+k_2$ | — | sum of nonnegative quadratic forms; features stacked: $(\boldsymbol\phi_1,\boldsymbol\phi_2)$ |
| $k_1k_2$ | — | Schur product (below); features are all products $\phi_{1i}\phi_{2j}$ |
| $g(\mathbf x)k_1(\mathbf x,\mathbf x')g(\mathbf x')$ | any real $g$ | features $g(\mathbf x)\boldsymbol\phi_1(\mathbf x)$ |
| $q(k_1)$ | polynomial with coefficients $\ge0$ | scalars, products, sums |
| $\exp(k_1)$ | — | $\sum_j k_1^j/j!$, limit of such polynomials |
| $k_3(\mathbf g(\mathbf x),\mathbf g(\mathbf x'))$ | $k_3$ a kernel, any map $\mathbf g$ | a Gram matrix of the points $\mathbf g(\mathbf x_n)$ |
| $\mathbf x^\top\mathbf A\mathbf x'$ | $\mathbf A$ symmetric PSD | features $\mathbf A^{1/2}\mathbf x$ |
| $k_a(\mathbf x_a,\mathbf x_a')+k_b(\mathbf x_b,\mathbf x_b')$, or the product | $\mathbf x=(\mathbf x_a,\mathbf x_b)$ | special cases of the above |

> [!MATH]
> **The product rule (Schur).** Let $\mathbf K_1,\mathbf K_2$ be PSD, $\mathbf K_1=\sum_i\lambda_i\mathbf u_i\mathbf u_i^\top$ with $\lambda_i\ge0$. The elementwise product satisfies
>
> $$\mathbf c^\top(\mathbf K_1\circ\mathbf K_2)\mathbf c=\sum_i\lambda_i\sum_{n,m}(c_nu_{in})(c_mu_{im})(\mathbf K_2)_{nm}=\sum_i\lambda_i\,(\mathbf c\circ\mathbf u_i)^\top\mathbf K_2(\mathbf c\circ\mathbf u_i)\ge0.\qquad\blacksquare$$

*The grammar of kernels.* A **sum** means OR: two points are similar if they are similar in one respect *or* the other. A **product** means AND. "Periodic $\times$ slowly decaying" is a rhythm that slowly changes. In a Gaussian process (P3.7) this grammar describes a time series as trend + season + noise.

#### The catalog

**Polynomial kernels.** $(\mathbf x^\top\mathbf x'+c)^M$. With $c=0$: all monomials of degree exactly $M$; with $c>0$: all up to degree $M$. For $\mathbf x\in\mathbb R^2$, $M=2$, $c=1$:

$$
(1+\mathbf x^\top\mathbf x')^2=\boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x'),\qquad\boldsymbol\phi(\mathbf x)=(1,\sqrt2x_1,\sqrt2x_2,x_1^2,x_2^2,\sqrt2x_1x_2)
$$

The number of features is $\binom{D+M}M$. For images of $16\times16$ pixels and $M=5$ that is about $9.7\cdot10^9$; the kernel costs 256 multiplications and one power.

**The Gaussian (RBF, squared exponential) kernel.**

$$
k(\mathbf x,\mathbf x')=\exp\!\Big(-\frac{\lVert\mathbf x-\mathbf x'\rVert^2}{2\ell^2}\Big)=e^{-\gamma\lVert\mathbf x-\mathbf x'\rVert^2},\qquad\gamma=\frac1{2\ell^2}
$$

> [!MATH]
> **It is valid, and its feature space is infinite-dimensional.** Expand the square:
>
> $$k(\mathbf x,\mathbf x')=\underbrace{e^{-\lVert\mathbf x\rVert^2/2\ell^2}}_{g(\mathbf x)}\;\underbrace{e^{\mathbf x^\top\mathbf x'/\ell^2}}_{\exp(\text{kernel})}\;\underbrace{e^{-\lVert\mathbf x'\rVert^2/2\ell^2}}_{g(\mathbf x')}.$$
>
> The middle is the exponential of a kernel; the outer factors are the $g$-rule. So it is valid. In one dimension use the Taylor series $e^{xx'/\ell^2}=\sum_{j=0}^\infty\frac{(xx')^j}{\ell^{2j}j!}$ and split each term:
>
> $$k(x,x')=\sum_{j=0}^\infty\phi_j(x)\phi_j(x'),\qquad\boxed{\;\phi_j(x)=e^{-x^2/2\ell^2}\,\frac{x^j}{\ell^j\sqrt{j!}},\quad j=0,1,2,\dots\;}\qquad\blacksquare$$

Polynomials of *every* degree, with a damping factor. Check with $x=1$, $x'=\frac12$, $\ell=1$, where $k=e^{-1/8}=0.8825$. The partial sums are $0.5353,\;0.8029,\;0.8698,\;0.8810,\;0.8823$. Five features are practically enough here, although infinitely many exist. Since $k(\mathbf x,\mathbf x)=1$ and $k>0$, all points are mapped to a unit sphere, and any two of them form an angle below $90°$. And the Gram matrix of distinct points has full rank, so with $\lambda\to0$ an RBF machine can fit *any* labels.

**Lengthscales per dimension (ARD).** $\exp\big(-\frac12\sum_j(x_j-x_j')^2/\ell_j^2\big)$. If $\ell_j\to\infty$, input $j$ becomes irrelevant. These are the stretched axes of P3.1.

**Matérn kernels.** The Gaussian kernel promises infinitely smooth functions, which is often too much. With $r=\lVert\mathbf x-\mathbf x'\rVert$:

$$
k_\nu(r)=\frac{2^{1-\nu}}{\Gamma(\nu)}\Big(\frac{\sqrt{2\nu}\,r}\ell\Big)^{\nu}K_\nu\Big(\frac{\sqrt{2\nu}\,r}\ell\Big)
$$

($K_\nu$ is a modified Bessel function.) A process with this covariance is $m$ times differentiable for every $m<\nu$. For half-integers everything is elementary:

| $\nu$ | $k(r)$ | sample functions |
|---|---|---|
| $\frac12$ | $e^{-r/\ell}$ | continuous but nowhere smooth (Ornstein–Uhlenbeck) |
| $\frac32$ | $\big(1+\frac{\sqrt3r}\ell\big)e^{-\sqrt3r/\ell}$ | once differentiable |
| $\frac52$ | $\big(1+\frac{\sqrt5r}\ell+\frac{5r^2}{3\ell^2}\big)e^{-\sqrt5r/\ell}$ | twice differentiable; a very good default |
| $\infty$ | $e^{-r^2/2\ell^2}$ | infinitely smooth |

**Strings and sequences.** Two documents of different length, two proteins: no vectors in sight, but similarity is natural. With $\#_s(\mathbf x)$ the number of times the string $s$ occurs in $\mathbf x$,

$$
k(\mathbf x,\mathbf x')=\sum_{s}w_s\,\#_s(\mathbf x)\,\#_s(\mathbf x'),\qquad w_s\ge0
$$

which is an inner product of count vectors, hence valid. If only the strings of length one count, this is the *bag of characters*; words: the *bag of words*; all strings of length $k$: the **$k$-spectrum kernel**.

*Example.* "banana" contains an, an, na, na, ba. "ananas" contains an, an, na, na, as. The 2-spectrum kernel is $2\cdot2+2\cdot2=8$; each word with itself gives $4+4+1=9$; the cosine is $8/9=0.89$.

The **subsequence kernel** also allows gaps: "car" is found in "**ca**te**r**", with a penalty $\delta^{\text{span}}$, $0<\delta<1$, for the length spanned. A naive sum over all strings is hopeless, but suffix trees (for substrings) and dynamic programming (for subsequences) need only time proportional to $\lvert\mathbf x\rvert+\lvert\mathbf x'\rvert$ and $k\,\lvert\mathbf x\rvert\lvert\mathbf x'\rvert$ respectively. *The feature space is enormous, the inner product is cheap: exactly the kernel spirit.*

For documents the plain cosine of word counts is a poor kernel, because common words dominate. Use TF–IDF: $\text{tf}(\text{count}_j)=\ln(1+\text{count}_j)$ times $\text{idf}(j)=\ln\frac N{1+(\text{number of documents containing }j)}$, and take the cosine of those vectors.

**Pyramid match kernels.** An image is an unordered *set* of local descriptors, and different images have different numbers of them. Matching sets optimally is expensive. Instead lay grids of increasing coarseness over the descriptor space, and at each level count how many points of both sets fall in the same cell (*histogram intersection*). New matches at a finer level count more:

$$
k(A,B)=\sum_{l=0}^{L}2^{-l}\big(I_l-I_{l-1}\big),\qquad I_l=\sum_{\text{cells}}\min\big(\text{count}_A,\text{count}_B\big),\quad I_{-1}=0
$$

*Example in one dimension.* $A=\{1,3,10\}$, $B=\{2,3,12,15\}$, cell widths $1,2,4,8$ (cells starting at 0). The intersections are $1,1,2,3$, so the new matches are $1,0,1,1$, and $k=1+0+\frac14+\frac18=1.375$. The kernel is valid, since $\min(a,b)$ is one: $\min(a,b)=\sum_{i\ge1}\mathbb I[i\le a]\,\mathbb I[i\le b]$ for integers, an inner product of "thermometer" codes. The cost is linear in the number of points.

**Kernels from probabilistic models.** Let a generative model tell us what is similar.

- *Trivial:* $k(\mathbf x,\mathbf x')=p(\mathbf x)p(\mathbf x')$, a one-dimensional feature. More useful is a mixture, $k=\sum_ip(i)p(\mathbf x\mid i)p(\mathbf x'\mid i)$: two inputs are similar if the same hidden cause explains both. With a hidden Markov model this compares sequences of different lengths.
- *Probability product:* fit a density $p_{\mathbf x}$ to each object and take $k=\int p_{\mathbf x}(\mathbf z)^\rho p_{\mathbf x'}(\mathbf z)^\rho d\mathbf z$.
- **Fisher kernel** (Jaakkola and Haussler). Fit *one* model $p(\mathbf x\mid\boldsymbol\theta)$ to all data, and describe $\mathbf x$ by the direction in which it would like to move the parameters:

$$
\mathbf g(\mathbf x)=\nabla_{\boldsymbol\theta}\ln p(\mathbf x\mid\boldsymbol\theta)\Big|_{\hat{\boldsymbol\theta}},\qquad\boxed{\;k(\mathbf x,\mathbf x')=\mathbf g(\mathbf x)^\top\mathbf F^{-1}\mathbf g(\mathbf x')\;},\qquad\mathbf F=\mathbb E[\mathbf g\mathbf g^\top]
$$

Two inputs are similar if they pull the model in the same direction. The Fisher information $\mathbf F$ makes the kernel independent of the parametrization: for $\boldsymbol\psi=\boldsymbol\psi(\boldsymbol\theta)$ with Jacobian $\mathbf J=\partial\boldsymbol\theta/\partial\boldsymbol\psi$, $\mathbf g\to\mathbf J^\top\mathbf g$ and $\mathbf F\to\mathbf J^\top\mathbf F\mathbf J$, and $\mathbf J$ cancels.

*Example.* For $\mathcal N(\boldsymbol\mu,\mathbf S)$ with $\mathbf S$ fixed: $\mathbf g=\mathbf S^{-1}(\mathbf x-\boldsymbol\mu)$, $\mathbf F=\mathbf S^{-1}$, hence $k=(\mathbf x-\boldsymbol\mu)^\top\mathbf S^{-1}(\mathbf x'-\boldsymbol\mu)$: the inner product that belongs to the Mahalanobis distance.

#### The representer theorem

One riddle remains. In an infinite-dimensional feature space, how can $N$ numbers $a_n$ describe the optimum? For ridge regression we saw it by setting a gradient to zero. It is true far more generally.

> [!MATH]
> **Representer theorem.** Let $\mathcal H$ be the RKHS of $k$, let $L$ be *any* loss that depends on $f$ only through its values at the training points, and let $\Omega$ be strictly increasing. Then every minimizer over $f\in\mathcal H$ of
>
> $$J(f)=L\big(f(\mathbf x_1),\dots,f(\mathbf x_N)\big)+\Omega\big(\lVert f\rVert_{\mathcal H}\big)$$
>
> has the form $\;\boxed{f(\cdot)=\sum_{n=1}^Na_nk(\cdot,\mathbf x_n)}$.
>
> **Proof.** Split $f=f_\parallel+f_\perp$, where $f_\parallel$ lies in the span $\mathcal S$ of the $N$ functions $k(\cdot,\mathbf x_n)$ and $f_\perp$ is orthogonal to it. (The span is finite-dimensional, so the projection exists.)
>
> *The loss does not see $f_\perp$.* By the reproducing property, $f_\perp(\mathbf x_n)=\langle f_\perp,k(\cdot,\mathbf x_n)\rangle=0$ for every $n$. So $f(\mathbf x_n)=f_\parallel(\mathbf x_n)$.
>
> *The penalty does see it.* By Pythagoras $\lVert f\rVert^2=\lVert f_\parallel\rVert^2+\lVert f_\perp\rVert^2$, so if $f_\perp\ne0$ we have $\Omega(\lVert f\rVert)>\Omega(\lVert f_\parallel\rVert)$.
>
> Dropping $f_\perp$ therefore changes nothing in the loss and strictly lowers the penalty. At a minimum $f_\perp=0$. $\blacksquare$

*Whatever part of the function the data cannot see is pure cost, so the optimum has none of it.* The theorem says nothing about convexity or about squared error. It covers kernel ridge, the SVM, kernel logistic regression and many others. An unpenalized constant $b$ may be added.

Insert the expansion. With $\mathbf f=\mathbf K\mathbf a$ and $\lVert f\rVert_{\mathcal H}^2=\langle\sum_na_nk(\cdot,\mathbf x_n),\sum_ma_mk(\cdot,\mathbf x_m)\rangle=\mathbf a^\top\mathbf K\mathbf a$ we get a finite problem:

$$
\min_{\mathbf a}\;L(\mathbf K\mathbf a)+\frac\lambda2\,\mathbf a^\top\mathbf K\mathbf a
$$

**What does the norm measure?** Write $f=\sum_if_i\psi_i$ in Mercer's eigenfunctions. Then

$$
\lVert f\rVert_{\mathcal H}^2=\sum_i\frac{f_i^2}{\lambda_i}
$$

Directions with small eigenvalues, which are the wiggly ones for a smooth kernel, are *expensive*. For the Gaussian kernel $\lambda_i$ decays faster than any power, so roughness is punished without mercy. A direction with $\lambda_i=0$ is forbidden. **Choosing a kernel means choosing which functions count as simple.**

> [!TEACHER NOTE]
> "The feature space is infinite-dimensional, so how can this generalize?" Because dimension is the wrong measure of complexity here. What counts is the *norm* we permit. We saw the same in ridge regression (P2.2), where the effective number of parameters $\sum_i\frac{\lambda_i}{\lambda_i+\lambda}$, and not $D$, was decisive. In the infinite sum all but a few terms are practically zero.

### Step 4 — Algorithmic recipe

1. Vectors, no special knowledge: standardize, then Gaussian or Matérn-$\frac52$. For text and very many sparse features: linear.
2. Start with $\ell$ equal to the *median distance* between training points, then tune on a logarithmic grid.
3. Structured objects: write down which *parts* two objects share, and with what weight. That is a kernel (string, set, graph).
4. New formula? Prove validity with the closure rules, and check the smallest eigenvalue of a few Gram matrices.
5. In code always add a little "jitter" to the diagonal and solve with Cholesky. Never invert.

```python
import numpy as np
from collections import Counter

def rbf(A, B, ell=1.0):
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1) - 2 * A @ B.T
    return np.exp(-np.maximum(d2, 0) / (2 * ell**2))

def spectrum(s, t, k):
    a, b = (Counter(z[i:i+k] for i in range(len(z) - k + 1)) for z in (s, t))
    return sum(a[u] * b[u] for u in a)

def krr(K, y, lam):
    return np.linalg.solve(K + lam * np.eye(len(y)), y)

x, y = np.array([-1., 0, 1, 2]), np.array([1., 0, 1, 3])
a = krr((1 + np.outer(x, x))**2, y, 1.0)
Phi = np.c_[np.ones(4), np.sqrt(2) * x, x**2]
w = np.linalg.solve(Phi.T @ Phi + np.eye(3), Phi.T @ y)
assert np.allclose(Phi.T @ a, w)  # w is a combination of features
# dual = primal = 6.2145
assert np.isclose((1 + 3 * x)**2 @ a, w @ [1, 3 * np.sqrt(2), 9])

assert (spectrum("banana", "ananas", 2), spectrum("banana", "banana", 2)) == (8, 9)
z = np.array([.5, 1, 2])
# tanh is not a kernel
assert np.linalg.eigvalsh(np.tanh(np.outer(z, z) - 1)).min() < -0.9
R = np.random.default_rng(0).normal(size=(50, 3))
# product of kernels is
assert np.linalg.eigvalsh(rbf(R, R) * (1 + R @ R.T)**2).min() > -1e-9
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Goodfellow |
|---|---|---|---|
| Dual of ridge regression | **§6.1** | §14.4.3 | §5.7.2, kernel trick in one page |
| Closure rules | **§6.2, complete list** | §14.2.3 | — |
| Mercer | stated as "necessary and sufficient" | §14.2.3 finite, §15.4.4 eigenfunctions | — |
| RKHS, representer theorem | Exercise 6.16 | **§15.4.4** | — |
| Matérn, strings, pyramid match, TF–IDF | — | **§14.2** | — |
| Fisher and generative kernels | §6.2 | §14.2.7 | — |

Bishop introduces kernels as *algebra* (dualize, and the features disappear). Murphy introduces them as *modelling* (your objects are molecules; how similar are they?). Goodfellow introduces them as *history*: a trick that makes a linear model nonlinear with a convex optimization, whose price is that the cost of a prediction grows with $N$ and that generic kernels generalize no better than smoothness allows.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - A similarity need not be a kernel. "Largest common substring length" and $\tanh$ look innocent and fail.
> - A Gram matrix with only positive *entries* need not be PSD, and a PSD matrix may have negative entries.
> - A Gaussian kernel with a tiny $\ell$ gives $\mathbf K\approx\mathbf I$: every point is similar only to itself, and nothing is generalized.
> - In high dimensions all pairwise distances are similar, so $\mathbf K$ degenerates in the same way. The kernel trick does not lift the curse of dimensionality.

Check yourself.

> [!CHECKPOINT]
>
> 1. Is $k(\mathbf x,\mathbf x')=k_1(\mathbf x,\mathbf x')-k_2(\mathbf x,\mathbf x')$ always a kernel?
> 2. Show that $k(A,B)=2^{\lvert A\cap B\rvert}$ is a kernel on the subsets of a finite set $D$.
> 3. Normalize a kernel so that every point has length one in feature space. Is the result a kernel?
> 4. Where does the proof of the representer theorem fail for the penalty $\lVert\mathbf w\rVert_1$?
>
> **Answers.** (1) No: take $k_1=0$. (2) Give $A$ one binary feature per subset $U\subseteq D$: $\phi_U(A)=\mathbb I[U\subseteq A]$. The inner product counts the subsets contained in both, $2^{\lvert A\cap B\rvert}$. (3) $\tilde k=k(\mathbf x,\mathbf x')/\sqrt{k(\mathbf x,\mathbf x)k(\mathbf x',\mathbf x')}$ is the $g$-rule with $g(\mathbf x)=k(\mathbf x,\mathbf x)^{-1/2}$. Yes. (4) Pythagoras: the $\ell_1$ norm does not come from an inner product, so removing the orthogonal part need not reduce it. That is why the lasso cannot be kernelized in the same way.

---

## P3.4 — The Support Vector Machine

### Step 1 — Intuition

Two villages are at peace and want to draw a border. Many straight lines separate them. Which one is fair and safe? The one that leaves the widest no-man's-land on both sides.

And who decides where this border runs? Not the farmers in the middle of their village. Only the few houses that stand right at the edge of the no-man's-land. Move a farmhouse far behind the front, and the border does not move. Those few frontier houses are the **support vectors**.

> [!INTUITION]
> The SVM combines two independent ideas. **(1) Maximum margin:** of all separating boundaries take the one farthest from the data. **(2) Kernels:** do it in a feature space. Kernel ridge regression has (2) without (1). What (1) adds is *sparsity*: the boundary remembers only the hard cases.

### Step 2 — Visual mental model

![SVM Maximum-Margin Hyperplane and Non-Linear RBF Kernel Boundary](figures/fig08_svm_margin_and_kernels.png)

*Figure 3.2. Left: the anatomy of a soft-margin SVM (a schematic, drawn by hand and not fitted). The solid line is $f=0$, the dashed lines are $f=\pm1$. Circled points on the dashed lines are support vectors. The point with the arrow has entered the margin and pays a slack $\xi=\frac23$, but it is still on its correct side. Right: a Gaussian kernel ($\gamma=0.9$) turns a flat boundary in feature space into a closed curve in the plane. (The curve in this panel was computed with a regularized kernel least-squares classifier; an SVM with the same kernel draws a boundary of the same type.)*

One picture to keep: *a street between the two classes, as wide as possible.* The boundary is the middle line. The support vectors stand on the kerbs, or, if we allow it, on the street.

### Step 3 — Full development

#### Geometry and the canonical scale

The classifier is $\operatorname{sign}f(\mathbf x)$ with $f(\mathbf x)=\mathbf w^\top\boldsymbol\phi(\mathbf x)+b$, and the labels are $y_n\in\{-1,+1\}$. From P2.10 we know the signed distance of a point to the hyperplane: $f(\mathbf x)/\lVert\mathbf w\rVert$. A point is classified correctly when $y_nf(\mathbf x_n)>0$, and then its distance is $y_nf(\mathbf x_n)/\lVert\mathbf w\rVert$. The **margin** is the smallest of these distances, and we want

$$
\max_{\mathbf w,b}\;\Big\{\frac1{\lVert\mathbf w\rVert}\min_n\big[y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n)+b)\big]\Big\}
$$

This is ugly, but it has a freedom we can use. Multiply $\mathbf w$ and $b$ by the same positive number: boundary and distances do not change. So we may *choose* the scale such that the closest point has exactly $y_nf(\mathbf x_n)=1$. This is the **canonical representation**:

$$
y_n\big(\mathbf w^\top\boldsymbol\phi(\mathbf x_n)+b\big)\ge1\quad\text{for all }n
$$

The margin is now $1/\lVert\mathbf w\rVert$ on each side, so the street is $2/\lVert\mathbf w\rVert$ wide. Maximizing it is the same as minimizing $\lVert\mathbf w\rVert^2$:

$$
\boxed{\;\min_{\mathbf w,b}\;\frac12\lVert\mathbf w\rVert^2\quad\text{subject to}\quad y_n\big(\mathbf w^\top\boldsymbol\phi(\mathbf x_n)+b\big)\ge1,\quad n=1,\dots,N\;}
$$

A convex quadratic program: a bowl as objective, linear constraints. It has no local minima, and $\mathbf w$ is unique. The number $b$ seems to have disappeared from the objective, but it still acts through the constraints.

*Notice what happened.* The penalty $\lVert\mathbf w\rVert^2$, which in ridge regression we introduced out of caution, now appears from pure geometry. *Large margin = small weights.*

#### The dual, step by step

We follow the recipe of P1.6. One multiplier $\alpha_n\ge0$ per constraint:

$$
\mathcal L(\mathbf w,b,\boldsymbol\alpha)=\frac12\lVert\mathbf w\rVert^2-\sum_{n=1}^N\alpha_n\big\{y_n(\mathbf w^\top\boldsymbol\phi(\mathbf x_n)+b)-1\big\}
$$

(Minus sign, since we minimize over $\mathbf w,b$ and maximize over $\boldsymbol\alpha$: a violated constraint makes the brace negative, and the maximizer would punish it without limit.)

> [!MATH]
> **Step 1: stationarity.**
>
> $$\frac{\partial\mathcal L}{\partial\mathbf w}=0\;\Rightarrow\;\mathbf w=\sum_n\alpha_ny_n\boldsymbol\phi(\mathbf x_n),\qquad\frac{\partial\mathcal L}{\partial b}=0\;\Rightarrow\;\sum_n\alpha_ny_n=0.$$
>
> **Step 2: substitute.** Expand the Lagrangian:
>
> $$\mathcal L=\frac12\mathbf w^\top\mathbf w-\mathbf w^\top\underbrace{\sum_n\alpha_ny_n\boldsymbol\phi(\mathbf x_n)}_{=\,\mathbf w}-b\underbrace{\sum_n\alpha_ny_n}_{=\,0}+\sum_n\alpha_n=\sum_n\alpha_n-\frac12\mathbf w^\top\mathbf w.$$
>
> **Step 3: insert $\mathbf w$ once more.** Only inner products survive, so the kernel enters:
>
> $$\boxed{\;\max_{\boldsymbol\alpha}\;\tilde L(\boldsymbol\alpha)=\sum_n\alpha_n-\frac12\sum_{n,m}\alpha_n\alpha_my_ny_m\,k(\mathbf x_n,\mathbf x_m)\quad\text{s.t.}\quad\alpha_n\ge0,\;\;\sum_n\alpha_ny_n=0\;}$$
>
> **Step 4: the prediction.** $f(\mathbf x)=\sum_n\alpha_ny_nk(\mathbf x,\mathbf x_n)+b$. $\blacksquare$

The matrix with entries $y_ny_mk(\mathbf x_n,\mathbf x_m)$ is PSD if $k$ is a valid kernel, so the dual is concave with a unique optimal value. The primal is convex with affine constraints, so (if it is feasible at all) strong duality holds: both optima are equal.

#### Complementary slackness, and why the solution is sparse

The KKT conditions say at the optimum:

$$
\alpha_n\ge0,\qquad y_nf(\mathbf x_n)-1\ge0,\qquad\boxed{\;\alpha_n\big\{y_nf(\mathbf x_n)-1\big\}=0\;}
$$

The product is zero, so for *every single point* one of two things is true:

- $y_nf(\mathbf x_n)>1$: the point lies strictly outside the margin. Then $\alpha_n=0$. It contributes nothing to $\mathbf w$ and nothing to any prediction. **We may delete it and get the same classifier.**
- $\alpha_n>0$: then $y_nf(\mathbf x_n)=1$. The point stands exactly on the kerb. It is a *support vector*.

*That is the first half of the exit test.* Sparsity is not an approximation we impose. It is a theorem about the optimum.

**The offset.** For any support vector, $y_nf(\mathbf x_n)=1$. Multiply by $y_n$ and use $y_n^2=1$: $b=y_n-\sum_m\alpha_my_mk(\mathbf x_n,\mathbf x_m)$. For numerical safety average over all support vectors.

**The value of the margin.** Multiply the equality above by $\alpha_n$ and sum: $\lVert\mathbf w\rVert^2=\sum_n\alpha_n$ at the optimum. With $\rho=1/\lVert\mathbf w\rVert$ the distance from the boundary to the closest point,

$$
\frac1{\rho^2}=\sum_n\alpha_n
$$

**Worked example 1.** Take $(0,0)$ with label $-1$, and $(2,2),(3,1),(4,3)$ with label $+1$, linear kernel.

*Guess* that the closest opposite pair $(0,0),(2,2)$ supports the street. $\sum\alpha_ny_n=0$ gives $\alpha_1=\alpha_2=\alpha$, so $\mathbf w=\alpha(2,2)$. The dual objective is $2\alpha-\frac12\alpha^2\cdot8$, maximal at $\alpha=\frac14$. So $\mathbf w=(\frac12,\frac12)$, and from the first point $b=-1$:

$$
f(\mathbf x)=\tfrac12x_1+\tfrac12x_2-1
$$

*Verify all points:* $y_nf(\mathbf x_n)=1,\,1,\,1,\,2.5$. All $\ge1$, so primal feasible, dual feasible and complementary: the guess is optimal. Dual value $\frac12-\frac14=\frac14=\frac12\lVert\mathbf w\rVert^2$ ✓. Street width $2/\lVert\mathbf w\rVert=2\sqrt2$, the distance of the two points ✓.

Look at $(3,1)$. It stands on the kerb and yet has $\alpha=0$. Complementary slackness excludes "$\alpha_n>0$ away from the margin". It does *not* say that every point on the margin has $\alpha_n>0$.

**Worked example 2: XOR with a kernel.** The points $(\pm1,\pm1)$, label $-1$ if both signs agree, otherwise $+1$. Take $k(\mathbf x,\mathbf z)=(1+\mathbf x^\top\mathbf z)^2$. Then $K_{nn}=9$ and all other entries are $1$. By symmetry all $\alpha_n=\alpha$. The quadratic form is $\alpha^2\sum_{n,m}y_ny_mK_{nm}=\alpha^2(4\cdot9+4\cdot1-8\cdot1)=32\alpha^2$, so $\tilde L=4\alpha-16\alpha^2$, with the maximum at $\alpha=\frac18$. The predictor collapses to

$$
f(\mathbf x)=\frac18\sum_ny_n(1+\mathbf x^\top\mathbf x_n)^2=-x_1x_2
$$

(the constant, linear and square terms cancel, and $b=0$). The machine has *discovered* that the product of the inputs is the relevant feature. All four points are support vectors, with margin $1/\lVert\mathbf w\rVert=1/\sqrt{4/8}=\sqrt2$ in feature space.

#### The soft margin

Real classes overlap. Even if a kernel can separate them, a boundary that bends around every mislabelled point is a bad idea. So allow violations and charge for them. Give each point a **slack** $\xi_n\ge0$:

$$
\boxed{\;\min_{\mathbf w,b,\boldsymbol\xi}\;\frac12\lVert\mathbf w\rVert^2+C\sum_n\xi_n\quad\text{s.t.}\quad y_nf(\mathbf x_n)\ge1-\xi_n,\quad\xi_n\ge0\;}
$$

| $\xi_n$ | Where is the point? |
|---|---|
| $0$ | on or outside the margin, correct side |
| $0<\xi_n\le1$ | inside the margin, correct side ($\xi_n=1$: on the boundary itself) |
| $\xi_n>1$ | misclassified |

Therefore $\sum_n\xi_n$ is an upper bound on the number of training errors. $C$ is the price of a violation: $C\to\infty$ brings back the hard margin, small $C$ gives a wide street with trespassers. $C$ acts like $1/\lambda$.

> [!MATH]
> **The soft-margin dual.** Multipliers $\alpha_n\ge0$ for the margin constraints, $\mu_n\ge0$ for $\xi_n\ge0$:
>
> $$\mathcal L=\frac12\lVert\mathbf w\rVert^2+C\sum_n\xi_n-\sum_n\alpha_n\{y_nf(\mathbf x_n)-1+\xi_n\}-\sum_n\mu_n\xi_n.$$
>
> Stationarity in $\mathbf w$ and $b$ is as before. Stationarity in $\xi_n$ gives $C-\alpha_n-\mu_n=0$, that is, $\alpha_n=C-\mu_n$. With this, all terms in $\xi_n$ cancel: $\xi_n(C-\alpha_n-\mu_n)=0$. The dual function is **the same as before**. The only trace of the slack is $\mu_n\ge0$, which means $\alpha_n\le C$:
>
> $$\boxed{\;\max_{\boldsymbol\alpha}\;\sum_n\alpha_n-\frac12\sum_{n,m}\alpha_n\alpha_my_ny_mk(\mathbf x_n,\mathbf x_m)\quad\text{s.t.}\quad0\le\alpha_n\le C,\;\;\sum_n\alpha_ny_n=0\;}\qquad\blacksquare$$

*The box constraint has a meaning:* nobody may shout louder than $C$. An outlier can no longer dictate the boundary.

There are now two complementarity conditions, $\alpha_n\{y_nf(\mathbf x_n)-1+\xi_n\}=0$ and $\mu_n\xi_n=(C-\alpha_n)\xi_n=0$. Read them case by case:

| Multiplier | Conclusion | Geometry |
|---|---|---|
| $\alpha_n=0$ | $\mu_n=C>0$, so $\xi_n=0$ and $y_nf\ge1$ | on or outside the margin, irrelevant |
| $0<\alpha_n<C$ | $\mu_n>0$, so $\xi_n=0$ and $y_nf=1$ | exactly **on** the margin ("free" support vector) |
| $\alpha_n=C$ | $\xi_n\ge0$ allowed, $y_nf=1-\xi_n\le1$ | on the margin, inside the street or misclassified ("bound" support vector) |

Compute $b$ from the *free* support vectors only: for the bound ones $\xi_n$ is unknown.

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 420, "rankSpacing": 32, "nodeSpacing": 28}}}%%
flowchart TD
    P["<b>Primal</b><br/>min ½‖w‖² + C Σ ξₙ<br/>subject to yₙ f(xₙ) ≥ 1 − ξₙ, ξₙ ≥ 0"]
    P -->|"multipliers αₙ ≥ 0 (margin), μₙ ≥ 0 (slack)"| S["<b>Stationarity of the Lagrangian</b><br/>∂/∂w: w = Σ αₙ yₙ φ(xₙ)<br/>∂/∂b: Σ αₙ yₙ = 0<br/>∂/∂ξₙ: αₙ = C − μₙ, so αₙ ≤ C"]
    S -->|"substitute"| D["<b>Dual</b><br/>max Σ αₙ − ½ ΣΣ αₙ αₘ yₙ yₘ k(xₙ, xₘ)<br/>0 ≤ αₙ ≤ C, Σ αₙ yₙ = 0"]
    D --> CS["<b>Complementary slackness</b><br/>αₙ ( yₙ f(xₙ) − 1 + ξₙ ) = 0<br/>( C − αₙ ) ξₙ = 0"]
    CS -->|"αₙ = 0"| OUT["<b>Behind the kerb</b><br/>yₙ f(xₙ) ≥ 1, ξₙ = 0<br/>can be deleted"]
    CS -->|"0 &lt; αₙ &lt; C"| ON["<b>On the kerb</b><br/>yₙ f(xₙ) = 1, ξₙ = 0<br/>free support vector, fixes b"]
    CS -->|"αₙ = C"| IN["<b>On the street or beyond</b><br/>yₙ f(xₙ) = 1 − ξₙ ≤ 1<br/>bound support vector"]
    ON --> F["<b>Predictor</b><br/>f(x) = Σ αₙ yₙ k(x, xₙ) + b<br/>over support vectors only"]
    IN --> F
    classDef a fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef b fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef c fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef d fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class P,F a
    class S,D,CS b
    class OUT,ON c
    class IN d
```

*Figure 3.3. From primal to dual to geometry. The value of $\alpha_n$ alone tells you where the point lives.*

**Worked example 3 (soft margin by hand).** One feature, $C=1$:

| $n$ | $x_n$ | $y_n$ | $f=\frac12x-\frac12$ | $y_nf$ | $\xi_n$ | $\alpha_n$ | status |
|---|---|---|---|---|---|---|---|
| 1 | $-3$ | $-1$ | $-2$ | $2$ | $0$ | $0$ | behind the kerb |
| 2 | $-1$ | $-1$ | $-1$ | $1$ | $0$ | $0.375$ | free |
| 3 | $2$ | $-1$ | $0.5$ | $-0.5$ | $1.5$ | $1$ | bound, misclassified |
| 4 | $1$ | $+1$ | $0$ | $0$ | $1$ | $1$ | bound, on the boundary |
| 5 | $3$ | $+1$ | $1$ | $1$ | $0$ | $0.375$ | free |

Check: $\sum\alpha_ny_n=-0.375-1+1+0.375=0$ ✓. $w=\sum\alpha_ny_nx_n=0.375-2+1+1.125=0.5$ ✓. Primal: $\frac12\cdot0.25+1\cdot(1.5+1)=2.625$. Dual: $\sum\alpha_n-\frac12w^2=2.75-0.125=2.625$ ✓. Equal values prove optimality of both.

> [!PITFALL]
> Two popular beliefs are wrong. "Every support vector is a *correctly* classified point near the boundary": no, *every* misclassified training point is a support vector with $\alpha_n=C$. And "SVMs are always sparse": with overlapping classes the number of support vectors grows *linearly* with $N$, since at least all the errors are among them.

#### The same thing seen as a loss: the hinge

For given $f$, the best slack is $\xi_n=\max(0,1-y_nf(\mathbf x_n))$. Insert it and the constraints are gone. Divide by $C$ and set $\lambda=1/C$:

$$
\boxed{\;\min_f\;\sum_n\underbrace{\max\big(0,\,1-y_nf(\mathbf x_n)\big)}_{\text{hinge loss}}+\frac\lambda2\lVert\mathbf w\rVert^2\;}
$$

*Loss plus penalty*, as always since P1.2. Compare the losses as functions of $z=yf$:

| Loss | formula | at $z=-2$ | $0$ | $1$ | $3$ | behaviour |
|---|---|---|---|---|---|---|
| 0–1 | $\mathbb I[z\le0]$ | $1$ | $1$ | $0$ | $0$ | what we want, impossible to optimize |
| hinge | $\max(0,1-z)$ | $3$ | $1$ | $0$ | $0$ | **exactly zero** for $z\ge1$: sparsity |
| logistic$/\ln2$ | $\log_2(1+e^{-z})$ | $3.07$ | $1$ | $0.45$ | $0.07$ | never zero: probabilities, no sparsity |
| squared | $(1-z)^2$ | $9$ | $1$ | $0$ | $4$ | punishes points that are "too correct" |

Sparsity comes from the *flat piece* of the hinge: a point there exerts no force on $\mathbf w$. And the kink at $z=1$ is why $\alpha_n$ may lie anywhere between 0 and $C$ for points on the margin: $\alpha_n/C$ is (minus) a subgradient of the hinge.

Is the hinge the negative logarithm of a likelihood? It would need $e^{-C\,\text{hinge}(f)}+e^{-C\,\text{hinge}(-f)}$, the sum over both labels, to be constant in $f$. At $f=0$ it is $2e^{-C}$; at $f=1$ it is $1+e^{-2C}$. For $C=1$: $0.74$ and $1.14$. Not constant. *The SVM is not a probabilistic model*, and we will pay for that in P3.5.

#### What the hinge estimates

With infinite data, which $f(\mathbf x)$ minimizes the expected loss? Let $\eta=p(y=1\mid\mathbf x)$. Logistic loss: $f=\ln\frac\eta{1-\eta}$, the log-odds. Hinge: for $\lvert f\rvert\le1$ the expected loss is $\eta(1-f)+(1-\eta)(1+f)=1+f(1-2\eta)$, linear in $f$, so the minimum is at an end:

$$
f^*(\mathbf x)=\operatorname{sign}\big(\eta(\mathbf x)-\tfrac12\big)
$$

*The SVM goes directly for the decision and does not care about the probability.* That is Vapnik's principle: do not solve a harder problem as an intermediate step. It is elegant, and it is also the reason why the values of $f$ do not say how certain we are.

#### Why does a large margin generalize?

The honest short version. By P1.12 the generalization gap depends on the capacity of the class. In feature space the dimension may be infinite, but the capacity of *hyperplanes with margin $\rho$ on data within a ball of radius $R$* is of order $\min(R^2/\rho^2,\,D)+1$, independent of the dimension if the margin is large. There is also a neat direct argument. Leave out one point: if it is not a support vector, the solution does not change and the point is classified correctly. So for the hard margin

$$
\text{leave-one-out error}\le\frac{\text{number of support vectors}}N
$$

It is a bound, not a promise. And a finite margin is not a sin of Bayesians either: a wide street corresponds to a small $\lVert\mathbf w\rVert$, the MAP preference we have always had.

#### Solving it: sequential minimal optimization

A general QP solver needs the $N\times N$ matrix and $O(N^3)$ time. Yet most multipliers will be 0 or $C$. Early "chunking" and decomposition methods kept only a working set. Platt's **SMO** (1999) goes to the extreme: *the smallest possible working set*.

One multiplier alone cannot move, because $\sum\alpha_ny_n=0$ ties it to the rest. So take **two**, and solve that tiny problem by hand.

> [!MATH]
> **The two-variable step.** Change $\alpha_i,\alpha_j$ and keep $y_i\alpha_i+y_j\alpha_j$ constant. We move along a line; the dual is a downward parabola there. Let $E_n=f(\mathbf x_n)-y_n$ be the current errors, and let
>
> $$\eta=k(\mathbf x_i,\mathbf x_i)+k(\mathbf x_j,\mathbf x_j)-2k(\mathbf x_i,\mathbf x_j)=\lVert\boldsymbol\phi(\mathbf x_i)-\boldsymbol\phi(\mathbf x_j)\rVert^2\ge0.$$
>
> The maximum along the line is at
>
> $$\alpha_j^{\text{new}}=\alpha_j+\frac{y_j(E_i-E_j)}\eta,\quad\text{clipped to }[L,H],\qquad\alpha_i^{\text{new}}=\alpha_i+y_iy_j(\alpha_j-\alpha_j^{\text{new}}).$$
>
> The box $[0,C]^2$ cuts the line to a segment: if $y_i\ne y_j$, $L=\max(0,\alpha_j-\alpha_i)$ and $H=\min(C,C+\alpha_j-\alpha_i)$; if $y_i=y_j$, $L=\max(0,\alpha_i+\alpha_j-C)$ and $H=\min(C,\alpha_i+\alpha_j)$.
>
> *Derivation.* Shift $\alpha_jy_j$ by $\delta$ and $\alpha_iy_i$ by $-\delta$. Then $\mathbf w$ moves by $\delta(\boldsymbol\phi_j-\boldsymbol\phi_i)$, so
>
> $$\Delta\tilde L=\delta(y_j-y_i)-\delta\,\mathbf w^\top(\boldsymbol\phi_j-\boldsymbol\phi_i)-\frac{\delta^2}2\eta=\delta(E_i-E_j)-\frac{\delta^2}2\eta.$$
>
> The maximum is $\delta=(E_i-E_j)/\eta$, and $\alpha_j$ changes by $y_j\delta$. $\blacksquare$

*Read it.* Take two points that disagree about where $b$ should be. Shift weight between them until they agree or one of them hits the wall of the box. Repeat. No matrix is ever stored. In practice SMO scales between linearly and quadratically in $N$. The heuristics concern only *which pair*: take the pair that violates the KKT conditions most.

For *linear* kernels do not use the dual at all. Subgradient descent on the hinge form (Pegasos) or coordinate descent (LIBLINEAR) costs $O(ND)$ per pass and handles millions of sparse documents.

### Step 4 — Algorithmic recipe

```python
import numpy as np

def smo(K, y, C, tol=1e-6, max_iter=100_000):
    """Maximal-violating-pair SMO for the soft-margin dual."""
    a, F = np.zeros(len(y)), -y.astype(float)        # F_n = sum_m a_m y_m K_nm - y_n
    for _ in range(max_iter):
        up  = ((y > 0) & (a < C - 1e-12)) | ((y < 0) & (a > 1e-12))   # y*a may increase
        low = ((y > 0) & (a > 1e-12)) | ((y < 0) & (a < C - 1e-12))   # y*a may decrease
        j = np.where(up)[0][np.argmin(F[up])]
        i = np.where(low)[0][np.argmax(F[low])]
        if F[i] - F[j] < tol:
            break
        room_j = C - a[j] if y[j] > 0 else a[j]  # how far each may travel inside the box
        room_i = a[i] if y[i] > 0 else C - a[i]
        eta = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
        d = min((F[i] - F[j]) / eta, room_j, room_i)
        a[j] += y[j] * d; a[i] -= y[i] * d
        F += d * (K[:, j] - K[:, i])
    return a, -(F[i] + F[j]) / 2                     # multipliers and offset b

x = np.array([-3., -1, 2, 1, 3]); y = np.array([-1, -1, -1, 1, 1])
a, b = smo(np.outer(x, x), y, C=1.0)
w = (a * y) @ x; f = w * x + b; xi = np.maximum(0, 1 - y * f)
assert np.allclose(a, [0, .375, 1, 1, .375], atol=1e-4)
assert np.allclose([w, b], [.5, -.5], atol=1e-4)
assert abs((.5 * w**2 + xi.sum()) - (a.sum() - .5 * w**2)) < 1e-4  # duality gap closed

X = np.array([[1, 1], [-1, -1], [1, -1], [-1, 1]]); t = np.array([-1, -1, 1, 1])
a, b = smo((1 + X @ X.T)**2, t, C=1e6)
assert np.allclose(a, 1 / 8) and abs(b) < 1e-9                          # XOR
```

The stopping rule is worth a remark. $F_n=E_n-b$ is the error without the offset. The dual is optimal exactly when *no* pair wants to exchange weight: $\max_{\text{low}}F\le\min_{\text{up}}F$. Then any $b$ between $-\min_{\text{up}}F$ and $-\max_{\text{low}}F$ satisfies all KKT conditions.

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Goodfellow |
|---|---|---|---|
| Route | geometry → constraints → dual | **loss + penalty → sparsity**; geometry afterwards | two pages, for the kernel trick |
| Dual with all KKT cases | **§7.1, §7.1.1, best source** | §14.5.2 (result only) | — |
| Hinge versus logistic | **Figure 7.5** | §14.5.2 | — |
| No probabilistic reading | mentioned | **§14.5.5, table of kernel machines** | "only class identities" |
| Solvers | chunking, decomposition, SMO | SMO in a paragraph, linear SVMs | — |
| Attitude | respectful, then turns to the RVM | critical: *kernel trick, sparsity and margin are three separate ideas* | historical |

Murphy's separation is worth remembering. The *kernel trick* prevents underfitting (rich features). The *$\ell_2$ penalty*, i.e. the margin, prevents overfitting. The *hinge* produces sparsity. You may combine them freely: kernel ridge has the first two, an L1VM has kernels and sparsity without a margin.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Not scaling the features. The margin is a *distance*.
> - Interpreting $\lvert f(\mathbf x)\rvert$ as confidence. See P3.5.
> - Unbalanced classes: use different penalties $C_+$ and $C_-$, for instance inversely proportional to the class sizes.
> - Penalizing $b$. The usual SVM does not; some fast linear solvers do, and their results differ slightly.

Check yourself.

> [!CHECKPOINT]
>
> 1. You delete all points with $\alpha_n=0$ and train again. What changes? And if you delete one *free* support vector?
> 2. Two points only: $x=0$ with $y=-1$ and $x=4$ with $y=+1$. Give $w,b,\alpha_1,\alpha_2$ for the hard margin.
> 3. In worked example 3, change $x_1$ from $-3$ to $-300$. What happens to the boundary? What would least squares do?
> 4. A hard-margin SVM on 500 points has 20 support vectors. Bound its leave-one-out error.
>
> **Answers.** (1) Nothing: the remaining KKT conditions still hold. Deleting a free support vector generally moves the boundary. (2) The middle is $x=2$: $w=\frac12$, $b=-1$. From $w=4\alpha_2$: $\alpha_1=\alpha_2=\frac18$. Check: $\sum\alpha=\frac14=w^2$ ✓. (3) Nothing, since $\alpha_1=0$ and $y_1f$ only grows. Least squares would swing its line towards the far point (P2.10). (4) At most $20/500=4\%$.

---

## P3.5 — Extending the SVM: Many Classes, Regression, Probabilities, Tuning

### Step 1 — Intuition

The SVM of the last module answers exactly one type of question: *red or blue?* Life also asks: *which of ten digits? how many degrees tomorrow? how sure are you?* None of these fits naturally. The extensions in this module are four pieces of good engineering, and it is instructive to see which of them are elegant (regression), which are pragmatic (many classes) and which are patches (probabilities).

### Step 2 — Visual mental model

```
 SVM regression: a tube around the function

   y |            * (above the tube: pays ξ)
     |      - - - - - - - - - - -   f + ε
     |     .   .       .              inside the tube: costs nothing,
     |   ===========================  f          has no influence
     |        .     .     .
     |      - - - - o - - - - - -   f − ε      on the edge: free support vector
     |                    * (below: pays ξ̂)
     +-------------------------------- x
```

In classification the points *behind the kerb* are silent. In regression the points *inside the tube* are silent. It is the same idea both times: a loss with a flat piece creates zeros.

### Step 3 — Full development

#### Many classes

Let there be $J$ classes.

**One versus the rest.** Train $J$ machines "class $j$ against all others" and predict $\arg\max_jf_j(\mathbf x)$. Problems: the $J$ machines were trained on different tasks, so their outputs are *not on a common scale*. And each task is unbalanced: with ten equal classes, 10% positives against 90% negatives. (A repair by Lee et al.: use $-\frac1{J-1}$ instead of $-1$ as negative target.)

**One versus one.** Train $J(J-1)/2$ machines, one for each pair, and let them vote. More machines, but small ones. If training costs $\propto N^2$ and the classes are equally large, one-versus-rest costs $J\cdot N^2$ and one-versus-one $\frac{J(J-1)}2\big(\frac{2N}J\big)^2\approx2N^2$: *cheaper*, for every $J>2$. Votes can be tied, and there are regions of the input space where nobody wins (P2.10). At prediction time the *DAGSVM* arranges the pairs in a tournament: each match eliminates one class, so $J-1$ evaluations suffice.

**A single joint machine (Crammer and Singer).** Demand that the correct class beats *every* rival by a margin:

$$
\min\;\frac12\sum_{j=1}^J\lVert\mathbf w_j\rVert^2+C\sum_n\xi_n\quad\text{s.t.}\quad\mathbf w_{y_n}^\top\boldsymbol\phi_n-\mathbf w_j^\top\boldsymbol\phi_n\ge1-\xi_n\;\;\forall j\ne y_n,\quad\xi_n\ge0
$$

Eliminate the slack, and the multiclass hinge appears:

$$
\boxed{\;\ell_n=\max\Big(0,\;1+\max_{j\ne y_n}f_j(\mathbf x_n)-f_{y_n}(\mathbf x_n)\Big)\;}
$$

*Example.* Scores $(2.0,\,1.5,\,-1)$ and the first class is correct: the runner-up is only $0.5$ behind, so the loss is $1+1.5-2=0.5$, although the prediction is right. All scores are on one scale by construction, and there are no ambiguous regions. The price is one large optimization problem. This is the template of *structured* SVMs, in which the "classes" are whole sentences or trees (Part 6).

*In practice:* one-versus-one (LIBSVM) and one-versus-rest (LIBLINEAR) are the defaults, and the difference in accuracy is usually small.

**One class.** With *no* labels at all, one can still ask for the region where the data live: the hyperplane that separates the data from the *origin* of feature space with maximum margin (Schölkopf), or the smallest sphere around them (Tax and Duin). Useful for *novelty detection*.

**The $\nu$-SVM** replaces $C\in(0,\infty)$ by $\nu\in(0,1]$ with a meaning: $\nu$ is an upper bound on the fraction of margin errors and a lower bound on the fraction of support vectors.

#### Support vector regression

We want sparsity for real targets. So we need a loss with a flat piece: errors smaller than $\varepsilon$ are free.

$$
E_\varepsilon(r)=\max(0,\,\lvert r\rvert-\varepsilon)
$$

Minimize $C\sum_nE_\varepsilon(y_n-f(\mathbf x_n))+\frac12\lVert\mathbf w\rVert^2$. A point can leave the tube at the top or at the bottom, so there are two slacks:

$$
\min\;\frac12\lVert\mathbf w\rVert^2+C\sum_n(\xi_n+\hat\xi_n)\quad\text{s.t.}\quad
\begin{cases}y_n\le f(\mathbf x_n)+\varepsilon+\xi_n\\y_n\ge f(\mathbf x_n)-\varepsilon-\hat\xi_n\\\xi_n,\hat\xi_n\ge0\end{cases}
$$

> [!MATH]
> **The SVR dual.** Multipliers $\alpha_n,\hat\alpha_n\ge0$ for the tube, $\mu_n,\hat\mu_n\ge0$ for the slacks:
>
> $$\begin{aligned}\mathcal L={}&\tfrac12\lVert\mathbf w\rVert^2+C\sum_n(\xi_n+\hat\xi_n)-\sum_n(\mu_n\xi_n+\hat\mu_n\hat\xi_n)\\&-\sum_n\alpha_n(\varepsilon+\xi_n+f_n-y_n)-\sum_n\hat\alpha_n(\varepsilon+\hat\xi_n-f_n+y_n)\end{aligned}$$
>
> Stationarity:
>
> $$\mathbf w=\sum_n(\alpha_n-\hat\alpha_n)\boldsymbol\phi(\mathbf x_n),\quad\sum_n(\alpha_n-\hat\alpha_n)=0,\quad\alpha_n+\mu_n=C,\quad\hat\alpha_n+\hat\mu_n=C.$$
>
> Substitute; the slacks and $b$ cancel as before:
>
> $$\max_{0\le\alpha_n,\hat\alpha_n\le C}\;-\frac12\sum_{n,m}(\alpha_n-\hat\alpha_n)(\alpha_m-\hat\alpha_m)k(\mathbf x_n,\mathbf x_m)-\varepsilon\sum_n(\alpha_n+\hat\alpha_n)+\sum_n(\alpha_n-\hat\alpha_n)y_n$$
>
> with $\sum_n(\alpha_n-\hat\alpha_n)=0$, and
>
> $$\boxed{\;f(\mathbf x)=\sum_n(\alpha_n-\hat\alpha_n)\,k(\mathbf x,\mathbf x_n)+b\;}\qquad\blacksquare$$

*Complementary slackness again tells the story.* $\alpha_n(\varepsilon+\xi_n+f_n-y_n)=0$: only a point on or above the upper edge can have $\alpha_n>0$. Likewise $\hat\alpha_n>0$ only on or below the lower edge. Never both, since for $\varepsilon>0$ no point is above and below at once. **Strictly inside the tube both are zero.** The coefficient $a_n=\alpha_n-\hat\alpha_n\in[-C,C]$ is positive for points that pull the curve up and negative for points that pull it down.

**Worked example.** $x=(0,1,2,3)$, $y=(0,\,1.5,\,1,\,3)$, linear kernel, $\varepsilon=\frac12$, $C=1$. Solution: $f(x)=0.75x+0.25$.

| $x_n$ | $y_n$ | $f(x_n)$ | $y_n-f(x_n)$ | place | $a_n$ |
|---|---|---|---|---|---|
| 0 | $0$ | $0.25$ | $-0.25$ | inside | $0$ |
| 1 | $1.5$ | $1.0$ | $+0.5$ | upper edge | $+0.125$ |
| 2 | $1$ | $1.75$ | $-0.75$ | below, $\hat\xi=0.25$ | $-1=-C$ |
| 3 | $3$ | $2.5$ | $+0.5$ | upper edge | $+0.875$ |

Check: $\sum a_n=0$ ✓; $w=0.125\cdot1-1\cdot2+0.875\cdot3=0.75$ ✓. Primal: $\frac12\cdot0.5625+0.25=0.531$. Dual: $-0.281-\frac12\cdot2+1.8125=0.531$ ✓.

The $\varepsilon$-insensitive loss grows linearly, so SVR is also *robust* against outliers: nobody pulls with a force larger than $C$. With $\varepsilon=0$ it becomes regularized least absolute deviations, and sparsity is lost.

#### Probabilities: Platt scaling

The output $f(\mathbf x)$ is a score. To get a probability, fit a one-dimensional logistic regression on top of it:

$$
p(y=1\mid\mathbf x)\approx\sigma\big(Af(\mathbf x)+B\big)
$$

Three rules. *(1)* Fit $A,B$ on scores of **held-out** data (or cross-validated scores): the training scores are pushed to $\pm1$ and beyond by the training itself. *(2)* Platt replaces the targets 1 and 0 by $\frac{N_++1}{N_++2}$ and $\frac1{N_-+2}$, a Laplace smoothing which prevents $A\to\infty$ if the scores happen to separate the classes. *(3)* Fit by Newton's method (P2.6); it is a convex problem with two unknowns.

This works often. It cannot work always. The sigmoid is *monotone*, so it can rescale scores but it cannot repair their *order*, and P3.4 showed that the ideal $f$ is only a sign.

*Tipping's example.* Class 0 is uniform on $[0,1]$ and class 1 on $[0.5,1.5]$. The truth: $p=0$ on the left, exactly $0.5$ on the overlap, $1$ on the right. I trained an SVM with 1000 points:

| $x$ | $0.25$ | $0.55$ | $0.65$ | $0.75$ | $0.85$ | $0.95$ | $1.25$ |
|---|---|---|---|---|---|---|---|
| true $p$ | $0$ | $0.5$ | $0.5$ | $0.5$ | $0.5$ | $0.5$ | $1$ |
| SVM score $f$ | $-1.00$ | $0.44$ | $1.00$ | $0.93$ | $0.45$ | $0.88$ | $1.00$ |
| after Platt | $0.02$ | $0.43$ | $0.75$ | $0.72$ | $0.43$ | $0.69$ | $0.75$ |

The *decisions* are optimal: the test error is 25%, the Bayes error. But a point at $x=0.65$ (a coin toss) and one at $x=1.25$ (certain) get the *same score*, 1.00. No monotone function can separate them again. If you need probabilities, use a model that was built for them: logistic regression, or a Gaussian process (P3.8).

#### Choosing $C$ and $\gamma$

With the Gaussian kernel, $\gamma=1/2\ell^2$ says how far the influence of a support vector reaches, and $C$ how loudly it may speak. They must be tuned *together*. Two moons, $N=200$, noise $0.3$; the table shows cross-validation error / test error / number of support vectors:

| | $C=0.1$ or smaller | $C=1$ | large $C$ |
|---|---|---|---|
| $\gamma=0.01$ | — | $0.195\,/\,0.178\,/\,143$ | $C=10^4$: $0.155\,/\,0.131\,/\,75$ |
| $\gamma=0.1$ | — | $0.180\,/\,0.149\,/\,96$ | $C=10^3$: $0.105\,/\,0.095\,/\,59$ |
| $\gamma=1$ | $0.140\,/\,0.112\,/\,128$ | $\mathbf{0.075\,/\,0.088\,/\,72}$ | $C=10^4$: $0.120\,/\,0.108\,/\,44$ |
| $\gamma=10$ | $0.100\,/\,0.087\,/\,199$ | $0.095\,/\,0.092\,/\,113$ | $C=10^3$: $0.150\,/\,0.170\,/\,69$ |
| $\gamma=100$ | — | $0.150\,/\,0.133\,/\,194$ | $C\ge10$: $\approx0.155\,/\,0.15\,/\,188$ |

Three lessons. *(1)* The good region is a **diagonal valley**: a smoother kernel (small $\gamma$) wants a larger $C$. If the kernel is stiff, allow more effort. *(2)* For large $\gamma$ nearly all points become support vectors: each is an island. *(3)* The number of support vectors is no reliable measure of quality. The best model has 72 of them, and a worse one has 44.

> [!TEACHER NOTE]
> A recipe that works: standardize; coarse grid $C\in\{2^{-5},2^{-3},\dots,2^{15}\}$, $\gamma\in\{2^{-15},2^{-13},\dots,2^3\}$ with 5-fold cross-validation; then a finer grid around the best cell. Try the *linear* kernel first when $D\gg N$. And if the best cell lies on the edge of the grid, the grid was too small.

### Step 4 — Algorithmic recipe

```python
import numpy as np

def platt(f, y01, iters=50):
    """Fit p = sigmoid(A f + B) on held-out scores, with Platt's smoothed targets."""
    n1 = y01.sum(); n0 = len(y01) - n1
    t = np.where(y01 == 1, (n1 + 1) / (n1 + 2), 1 / (n0 + 2))
    X, v = np.c_[f, np.ones_like(f)], np.zeros(2)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ v))
        v -= np.linalg.solve((X.T * (p * (1 - p))) @ X + 1e-9 * np.eye(2), X.T @ (p - t))
    return v

def crammer_singer_loss(F, y):
    rows = np.arange(len(y)); rival = F.astype(float).copy(); rival[rows, y] = -np.inf
    return np.maximum(0, 1 + rival.max(1) - F[rows, y])

rng = np.random.default_rng(0)
f = rng.normal(size=20_000)
y = (rng.random(20_000) < 1 / (1 + np.exp(-(2 * f - .5)))).astype(int)
assert np.allclose(platt(f, y), [2, -.5], atol=0.1)  # recovers the true calibration curve
F = np.array([[2., 1.5, -1], [3, 0, 1]])
assert np.allclose(crammer_singer_loss(F, np.array([0, 0])), [.5, 0])

# SVR, C=1, eps=.5
x, t = np.arange(4.0), np.array([0, 1.5, 1, 3]); a = np.array([0, .125, -1, .875])
w, b = a @ x, .25; xi = np.maximum(0, abs(t - w * x - b) - .5)
# no duality gap
assert np.isclose(.5 * w**2 + xi.sum(), -.5 * w**2 - .5 * abs(a).sum() + a @ t)
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy |
|---|---|---|
| Multiclass | **§7.1.3, scale problem, DAGSVM** | §14.5.2.4, one-versus-one figures |
| SVR | **§7.1.4, full dual, $\nu$ version** | §14.5.1, result only |
| Probabilities | Platt "can give a poor approximation" | **§14.5.2.3, Tipping's counterexample** |
| Choosing $C,\gamma$ | cross-validation | **§14.5.3, grids and regularization path** |

A small correction to Murphy: his equation 14.51 for SVR lists the coefficients as $\alpha_i\ge0$. The combined coefficients $a_n=\alpha_n-\hat\alpha_n$ have either sign, as our example shows.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Tuning $C$ and $\gamma$ on the test set, or standardizing before splitting. Both leak.
> - Calibrating on training scores.
> - Choosing $\varepsilon$ without thinking about units: it has the unit of $y$, and a good first guess is about the noise standard deviation.
> - Comparing raw one-versus-rest scores of machines with different $C$ or $\gamma$.

Check yourself.

> [!CHECKPOINT]
>
> 1. For $J=10$, $N=10{,}000$ and training cost $\propto N^2$: compare one-versus-rest and one-versus-one.
> 2. In SVR, what happens as $\varepsilon$ exceeds half the range of the targets?
> 3. An SVM has 100% training accuracy, 95% of the points are support vectors, and the test error is poor. Which parameter do you change, and in which direction?
>
> **Answers.** (1) $10\cdot10^8=10^9$ against $45\cdot2000^2=1.8\cdot10^8$: one-versus-one is 5.6 times cheaper. (2) A constant function fits all points inside the tube, so $\mathbf w=0$ and there is not a single support vector. (3) Decrease $\gamma$ (longer reach), perhaps also decrease $C$.

---

## P3.6 — Relevance Vector Machines

### Step 1 — Intuition

The SVM keeps the *difficult* examples, those at the border. Think of a teacher who explains "dog" and "cat" by showing only the animals that are almost impossible to tell apart. It works, but you need many of them. You could instead show a few *typical* dogs and cats.

The **relevance vector machine** does the second. It starts with one basis function per training point, as an SVM does. Then it lets each one *justify its existence* with a Bayesian question: does the evidence increase if you are here? Most cannot, and disappear. What remains is a handful of prototypes. And because the model is probabilistic from the start, it delivers error bars for free.

For free? At the end of this module we will find a flaw in those error bars, and it will lead us to Gaussian processes.

### Step 2 — Visual mental model

```
 SVM: keeps the frontier               RVM: keeps typical examples

     x  x  x (x)|                         x  x  x  x |
   x  x  x (x)  |(o) o  o               x (x) x  x   |  o  o  o
     x  x  x (x)|  (o)  o                 x  x  x  x |    o (o) o
       x  x  (x)| (o) o  o                  x  x  x  |  o  o  o  o

 ( ) = stored for prediction           usually far fewer, usually not at the border
```

### Step 3 — Full development

#### The model

Take the form of an SVM predictor, but treat it as an ordinary *linear model* with basis functions $\phi_n(\mathbf x)=k(\mathbf x,\mathbf x_n)$ and a constant:

$$
p(y\mid\mathbf x,\mathbf w,\beta)=\mathcal N\big(y\mid f(\mathbf x),\beta^{-1}\big),\qquad f(\mathbf x)=\sum_{n=1}^Nw_nk(\mathbf x,\mathbf x_n)+w_0
$$

Here $k$ need *not* be a Mercer kernel: it only supplies basis functions. So any similarity is allowed, even $\tanh$. The design matrix $\boldsymbol\Phi$ is $N\times M$ with $M=N+1$.

The decisive ingredient is the prior. Every weight gets **its own** precision:

$$
\boxed{\;p(\mathbf w\mid\boldsymbol\alpha)=\prod_{j=1}^M\mathcal N\big(w_j\mid0,\alpha_j^{-1}\big)\;}
$$

This is the automatic relevance determination of P2.11, applied to *examples* instead of features. For fixed $\boldsymbol\alpha,\beta$ everything is Bayesian linear regression (P2.3), with $\mathbf A=\operatorname{diag}(\alpha_j)$:

$$
p(\mathbf w\mid\mathbf y)=\mathcal N(\mathbf m,\boldsymbol\Sigma),\qquad\boldsymbol\Sigma=(\mathbf A+\beta\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1},\qquad\mathbf m=\beta\boldsymbol\Sigma\boldsymbol\Phi^\top\mathbf y
$$

#### Learning: maximize the evidence

Integrate out the weights. Since $\mathbf y=\boldsymbol\Phi\mathbf w+\boldsymbol\epsilon$ is a sum of Gaussians,

$$
\ln p(\mathbf y\mid\boldsymbol\alpha,\beta)=-\frac12\big\{N\ln2\pi+\ln\lvert\mathbf C\rvert+\mathbf y^\top\mathbf C^{-1}\mathbf y\big\},\qquad\mathbf C=\beta^{-1}\mathbf I+\boldsymbol\Phi\mathbf A^{-1}\boldsymbol\Phi^\top
$$

Setting derivatives to zero (exactly as in P2.4) gives fixed-point equations. With $\gamma_j=1-\alpha_j\Sigma_{jj}\in[0,1]$, the degree to which the *data* determine $w_j$:

$$
\boxed{\;\alpha_j^{\text{new}}=\frac{\gamma_j}{m_j^2},\qquad(\beta^{\text{new}})^{-1}=\frac{\lVert\mathbf y-\boldsymbol\Phi\mathbf m\rVert^2}{N-\sum_j\gamma_j}\;}
$$

Alternate these with $\mathbf m,\boldsymbol\Sigma$. Many $\alpha_j$ run to infinity: the prior nails $w_j$ to zero, and column $j$ can be deleted. The examples that survive are the **relevance vectors**.

#### Why do weights become *exactly* zero?

We need to see that the optimum of $\alpha_j$ can lie at infinity. P2.11 gave the general argument; here is the short form, which is also a fast algorithm.

> [!MATH]
> **One precision at a time (Tipping and Faul).** Split off the contribution of column $\boldsymbol\varphi_j$ of $\boldsymbol\Phi$: $\mathbf C=\mathbf C_{-j}+\alpha_j^{-1}\boldsymbol\varphi_j\boldsymbol\varphi_j^\top$. The determinant lemma and the Sherman–Morrison formula give
>
> $$\lvert\mathbf C\rvert=\lvert\mathbf C_{-j}\rvert\Big(1+\frac{s_j}{\alpha_j}\Big),\qquad\mathbf y^\top\mathbf C^{-1}\mathbf y=\mathbf y^\top\mathbf C_{-j}^{-1}\mathbf y-\frac{q_j^2}{\alpha_j+s_j},$$
>
> with the *sparsity* and the *quality* of basis function $j$:
>
> $$s_j=\boldsymbol\varphi_j^\top\mathbf C_{-j}^{-1}\boldsymbol\varphi_j,\qquad q_j=\boldsymbol\varphi_j^\top\mathbf C_{-j}^{-1}\mathbf y.$$
>
> So the evidence depends on $\alpha_j$ only through
>
> $$\lambda(\alpha_j)=\frac12\Big[\ln\alpha_j-\ln(\alpha_j+s_j)+\frac{q_j^2}{\alpha_j+s_j}\Big],\qquad\frac{d\lambda}{d\alpha_j}=\frac{\alpha_j^{-1}s_j^2-(q_j^2-s_j)}{2(\alpha_j+s_j)^2}.$$
>
> Therefore
>
> $$\boxed{\;\alpha_j=\begin{cases}\dfrac{s_j^2}{q_j^2-s_j}&\text{if }q_j^2>s_j\\[2mm]\infty&\text{if }q_j^2\le s_j\quad\text{(delete it)}\end{cases}}\qquad\blacksquare$$

*Read it.* $s_j$ measures how much the basis function overlaps with what the model already has. $q_j$ measures how well it is aligned with what the rest of the model does *not* explain. **You may stay only if your use exceeds your redundancy.**

*Example.* $\mathbf y=(1,1)$, $\beta=1$, no other basis functions, so $\mathbf C_{-j}=\mathbf I$. The column $\boldsymbol\varphi=(1,\,0.8)$ points towards $\mathbf y$: $s=1.64$, $q^2=1.8^2=3.24>s$, so it stays, with $\alpha=1.64^2/1.6=1.68$. The column $(1,-1)$ is orthogonal to $\mathbf y$: $s=2$, $q=0$. Deleted. *Geometrically:* giving variance to a direction in which the data do not extend only spreads the density over useless regions, and the evidence falls.

The algorithm of Tipping and Faul starts from an empty model and repeatedly picks a $j$: *add* it (if $q_j^2>s_j$ and it is absent), *re-estimate* it, or *delete* it. The cost is governed by the number of *active* functions and not by $N$.

> [!TEACHER NOTE]
> Integrate the precision out with a broad Gamma hyperprior, and each weight gets a Student-t prior; in the limit $p(w_j)\propto1/\lvert w_j\rvert$. In two dimensions its contours are stars with spikes along the axes, more pointed than the diamond of the lasso. That is where the sparsity comes from in the prior picture. The price is that the objective is **not convex**: different starts may give different relevance vectors.

#### Classification

Put $f$ through a sigmoid, $p(y=1\mid\mathbf x)=\sigma(f(\mathbf x))$, with the same prior. The posterior is no longer Gaussian, so apply Laplace (P2.7): find the mode by iteratively reweighted least squares, use the curvature $\boldsymbol\Sigma=(\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi+\mathbf A)^{-1}$ with $\mathbf R=\operatorname{diag}\big(\sigma_n(1-\sigma_n)\big)$, and update $\alpha_j=\gamma_j/m_j^2$ as before. For $J$ classes use a softmax. The probabilities come out of the model itself: no Platt scaling, no voting.

#### Why is it sparser than an SVM?

> [!KEY]
> An SVM is sparse *by accident of its loss*: every point on or inside the margin **must** be a support vector, including every training error. With overlapping classes the number therefore grows in proportion to $N$. The RVM is sparse *by design*: a basis function stays only if it improves the evidence. Once a region of the function is explained by one bump, its neighbours, who say nearly the same, are redundant. The number of relevance vectors follows the *complexity of the function* and not the number of points.

*An experiment.* $y=\frac{\sin x}x$ plus noise with $\sigma=0.1$, $N=100$ on $[-10,10]$, Gaussian basis functions of width 2:

| Model | stored vectors | RMSE to the truth | noise estimate |
|---|---|---|---|
| RVM | **6** | $0.044$ | $0.097$ ✓ |
| SVR, $\varepsilon=0.02$ (chosen by cross-validation) | 88 | $0.050$ | — |
| SVR, $\varepsilon=0.1$ | 32 | $0.042$ | — |
| SVR, $\varepsilon=0.2$ | 9 | $0.072$ | — |
| Gaussian process (P3.7) | 100 (dense) | $\mathbf{0.039}$ | $0.097$ ✓ |

The RVM has the accuracy of a good SVR with a fraction of the vectors, and *no* cross-validation: $\beta$ and all $\alpha_j$ were learned from the training data.

#### The flaw: confident ignorance

The predictive distribution is Gaussian with mean $\mathbf m^\top\boldsymbol\phi(\mathbf x_*)$ and variance

$$
\sigma^2(\mathbf x_*)=\underbrace{\beta^{-1}}_{\text{noise}}+\underbrace{\boldsymbol\phi(\mathbf x_*)^\top\boldsymbol\Sigma\,\boldsymbol\phi(\mathbf x_*)}_{\text{uncertainty of the weights}}
$$

Now move $\mathbf x_*$ far away from all data. The basis functions are localized, so $\boldsymbol\phi(\mathbf x_*)\to\mathbf 0$ and the second term *vanishes*. The model is **most certain where it knows nothing**. (A bias term would leave a constant contribution, and still no growth.) In the experiment above:

| $x_*$ | $0$ | $5$ | $10$ | $12$ | $15$ | $20$ |
|---|---|---|---|---|---|---|
| RVM predictive standard deviation | $0.100$ | $0.098$ | $0.105$ | $0.099$ | $0.097$ | $0.097$ |
| GP predictive standard deviation | $0.102$ | $0.100$ | $0.129$ | $0.316$ | $0.410$ | $0.412$ |

> [!MATH]
> **Why the GP does better.** Look at the *prior* over functions. The RVM's function is $f=\sum_jw_j\phi_j$ with $w_j\sim\mathcal N(0,\alpha_j^{-1})$, so
>
> $$\operatorname{var}[f(\mathbf x)]=\sum_j\alpha_j^{-1}\phi_j(\mathbf x)^2\;\longrightarrow\;0\quad\text{far from the centres.}$$
>
> *Before seeing any data* the RVM already believes that the function is zero far away. Its possible functions simply do not include one that does something over there. A GP with a stationary kernel has prior variance $k(\mathbf x,\mathbf x)=\sigma_f^2$ *everywhere*. Far from the data nothing reduces it, so its predictive variance returns to $\sigma_f^2+\sigma^2$. $\blacksquare$

So the RVM *is* a Gaussian process, with the covariance function $k(\mathbf x,\mathbf x')=\sum_j\alpha_j^{-1}\phi_j(\mathbf x)\phi_j(\mathbf x')$. But it is a *degenerate* one of finite rank, and one that depends on the training inputs. *Error bars are only as honest as the prior.*

#### Four machines side by side

| | Logistic regression (kernelized) | SVM | RVM | Gaussian process |
|---|---|---|---|---|
| Loss / likelihood | logistic | hinge | Gaussian or logistic | any, e.g. Gaussian or logistic |
| Regularization | $\ell_2$ or $\ell_1$ on weights | $\ell_2$ (= margin) | ARD, one precision per vector | the kernel as a prior on functions |
| Kernel must be PSD | only for the $\ell_2$ dual | **yes** | no | **yes** |
| Optimization | convex | convex (QP) | **not convex** | closed form (regression) for fixed hyperparameters; not convex in them |
| Sparse | no with $\ell_2$; yes with $\ell_1$ | yes, border cases | **yes, very; prototypes** | no |
| Probabilities | yes (plug-in) | no (Platt afterwards) | yes | **yes, with full uncertainty** |
| Uncertainty far from the data | — | — | shrinks: wrong | grows: right |
| Hyperparameters | cross-validation | cross-validation ($C,\gamma,\varepsilon$) | evidence; kernel width by CV or evidence | **evidence, by gradient** |
| Training | $O(N^3)$ per Newton step | between $N$ and $N^2$ (SMO) | $O(M^3)$, or by active set | $O(N^3)$ |
| Prediction per query | $O(N)$, or fewer with $\ell_1$ | $O(N_{SV})$ | $O(N_{RV})$: fastest | $O(N)$ mean, $O(N^2)$ variance |
| Multiclass | softmax | combinations of binary machines | softmax | softmax, approximate inference |

### Step 4 — Algorithmic recipe

```python
import numpy as np

def rvm(Phi, y, iters=500, prune=1e6):
    keep = np.arange(Phi.shape[1]); alpha = np.ones(len(keep)); beta = 1 / (0.1 * y.var())
    for _ in range(iters):
        P = Phi[:, keep]
        S = np.linalg.inv(np.diag(alpha) + beta * P.T @ P)
        m = beta * S @ P.T @ y
        gamma = 1 - alpha * np.diag(S)  # how well determined is each weight?
        alpha = np.maximum(gamma, 1e-12) / np.maximum(m**2, 1e-300)
        beta = (len(y) - gamma.sum()) / ((y - P @ m)**2).sum()
        ok = alpha < prune
        keep, alpha = keep[ok], alpha[ok]
    P = Phi[:, keep]; S = np.linalg.inv(np.diag(alpha) + beta * P.T @ P)
    return keep, beta * S @ P.T @ y, S, beta

rng = np.random.default_rng(1); x = np.linspace(-10, 10, 100)
truth = np.sinc(x / np.pi); y = truth + 0.1 * rng.normal(size=100)
basis = lambda q: np.exp(-(np.atleast_1d(q)[:, None] - x)**2 / (2 * 2.0**2))
keep, m, S, beta = rvm(basis(x), y)
def sd(q):                                         # predictive standard deviation
    B = basis(q)[:, keep]
    return np.sqrt(1 / beta + np.einsum("ij,jk,ik->i", B, S, B))
assert len(keep) <= 12 and 0.08 < beta**-0.5 < 0.12  # few vectors, correct noise level
assert np.sqrt(np.mean((basis(x)[:, keep] @ m - truth)**2)) < 0.07
assert sd(30.)[0] < sd(0.)[0]  # the flaw: more certain far away!
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy |
|---|---|---|
| Model and evidence updates | **§7.2.1** | §14.3.2, §13.7 (as sparse Bayesian learning) |
| Sparsity analysis | **§7.2.2, geometric picture** | §13.7 (our P2.11) |
| Classification | §7.2.3 | with an EM scheme |
| Variance far from the data | **noted explicitly** | seen from the GP side, §15.3.4 |
| Experimental comparison | regression and classification examples | **§14.3.2, §14.6: L1VM, L2VM, RVM, SVM** |

> [!PITFALL]
> Two misprints in Bishop's §7.2 cost students an evening. Equation 7.119 prints $\mathbf C=\mathbf B+\boldsymbol\Phi\mathbf A\boldsymbol\Phi^\top$; it must be $\mathbf C=\mathbf B^{-1}+\boldsymbol\Phi\mathbf A^{-1}\boldsymbol\Phi^\top$, since both matrices are precisions. And the design matrix with a bias column is $N\times(N+1)$, not square.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Trusting RVM error bars outside the training region.
> - Forgetting the $O(M^3)$ cost and $O(M^2)$ memory at the start, when all $M=N+1$ functions are active. Use the incremental version.
> - Reading $\alpha_j$ as an SVM multiplier. A *large* $\alpha_j$ here means "irrelevant".

Check yourself.

> [!CHECKPOINT]
>
> 1. A basis function has $s_j=2$ and $q_j=1.2$. Keep it? And if $q_j=2$?
> 2. What does $\gamma_j\approx1$ mean?
> 3. Double the training set of the sinc experiment. How do you expect the numbers of support and relevance vectors to change?
>
> **Answers.** (1) $q^2=1.44<2$: delete. For $q=2$: $4>2$, keep it, $\alpha=4/(4-2)=2$. (2) $\alpha_j\Sigma_{jj}\approx0$: the posterior is much narrower than the prior, so the data determine this weight. (3) For fixed $\varepsilon$ the support vectors roughly double, since the share of points outside the tube is constant. The relevance vectors hardly increase: the function has not become more complicated.

---

## P3.7 — Gaussian Process Regression

### Step 1 — Intuition

Somebody measures the temperature at 8 o'clock: 12 degrees. What do you believe about 8:05? Almost the same, almost surely. About noon? Somewhat warmer, perhaps, and you are much less sure. About next Tuesday? The one measurement tells you nothing.

You have just done Gaussian process regression in your head. You did not write down a formula with weights. You had a belief about *functions*: values at nearby times are strongly correlated, values at distant times are not. A measurement then tells you something about its neighbourhood, and your uncertainty grows with the distance.

> [!INTUITION]
> In Part 2 we put a prior on *weights*, which induced a prior on functions. Now we skip the weights. **A Gaussian process is a prior directly on functions**, and the kernel is its covariance: $k(\mathbf x,\mathbf x')$ answers "if I knew $f(\mathbf x)$, how much would that tell me about $f(\mathbf x')$?"

### Step 2 — Visual mental model

![Gaussian Process Prior Samples and Posterior Conditioning](figures/fig09_gaussian_process_regression.png)

*Figure 3.4. Left: functions drawn from the prior (squared exponential kernel, $\ell=0.65$, $\sigma_f=1$). They are all smooth, and otherwise they do as they please. The band is $\pm2$ standard deviations. Right: the posterior after six noisy observations. Functions that miss the data have been discarded. The band is narrow at the data, opens in the gaps and returns to the prior width outside.*

Another picture for the hand: hold a bundle of flexible wires. Every measurement is a ring through which all wires must pass (a tight ring for exact data, a loose one for noisy data). Near a ring the wires are close together. Between the rings they spread.

### Step 3 — Full development

#### From weights to functions

> [!MATH]
> **The weight-space view.** Take $f(\mathbf x)=\mathbf w^\top\boldsymbol\phi(\mathbf x)$ with $\mathbf w\sim\mathcal N(\mathbf 0,\alpha^{-1}\mathbf I)$. The vector of function values $\mathbf f=\boldsymbol\Phi\mathbf w$ is a linear map of a Gaussian, so it is Gaussian, with
>
> $$\mathbb E[\mathbf f]=\boldsymbol\Phi\,\mathbb E[\mathbf w]=\mathbf 0,\qquad\operatorname{cov}[\mathbf f]=\boldsymbol\Phi\,\mathbb E[\mathbf w\mathbf w^\top]\boldsymbol\Phi^\top=\frac1\alpha\boldsymbol\Phi\boldsymbol\Phi^\top=\mathbf K,$$
>
> with entries $K_{nm}=\frac1\alpha\boldsymbol\phi(\mathbf x_n)^\top\boldsymbol\phi(\mathbf x_m)$.
>
> The prior on functions is described *completely* by the kernel. The features and weights have left the stage. $\blacksquare$

**The function-space view** takes this as the starting point.

> [!KEY]
> **Definition.** A **Gaussian process** is a collection of random variables $f(\mathbf x)$, one for each input $\mathbf x$, such that *every finite subset is jointly Gaussian*. It is determined by its mean function $m(\mathbf x)=\mathbb E[f(\mathbf x)]$ and its covariance function $k(\mathbf x,\mathbf x')=\operatorname{cov}[f(\mathbf x),f(\mathbf x')]$. We write $f\sim\mathcal{GP}(m,k)$.

An infinite object, but we only ever touch finitely many values, and for those it is an ordinary multivariate Gaussian. Any Mercer kernel can serve, because "covariance matrix" and "PSD Gram matrix" are the same requirement. We usually take $m=0$ after centring the targets.

*To draw a function:* choose a fine grid, compute $\mathbf K$, factorize $\mathbf K=\mathbf L\mathbf L^\top$ and return $\mathbf L\mathbf u$ with $\mathbf u\sim\mathcal N(\mathbf 0,\mathbf I)$.

#### Prediction without noise

The training values $\mathbf f$ and the test values $\mathbf f_*$ are jointly Gaussian *by definition*:

$$
\begin{pmatrix}\mathbf f\\\mathbf f_*\end{pmatrix}\sim\mathcal N\left(\begin{pmatrix}\mathbf m\\\mathbf m_*\end{pmatrix},\begin{pmatrix}\mathbf K&\mathbf K_*\\\mathbf K_*^\top&\mathbf K_{**}\end{pmatrix}\right)
$$

with $\mathbf K_*=k(\mathbf X,\mathbf X_*)$ and $\mathbf K_{**}=k(\mathbf X_*,\mathbf X_*)$. We have observed $\mathbf f$. So *condition*, with the formula of P1.7:

$$
\boldsymbol\mu_*=\mathbf m_*+\mathbf K_*^\top\mathbf K^{-1}(\mathbf f-\mathbf m),\qquad\boldsymbol\Sigma_*=\mathbf K_{**}-\mathbf K_*^\top\mathbf K^{-1}\mathbf K_*
$$

*There is no learning step.* Prediction is one application of the most important formula of Part 1. At a training point the mean reproduces the observed value and the variance is zero: a perfect interpolator, useful for example as a cheap emulator of an expensive computer simulation.

#### Prediction with noise

Now $y_n=f(\mathbf x_n)+\epsilon_n$ with $\epsilon_n\sim\mathcal N(0,\sigma^2)$ independent. Noise adds to the variance of each observation, and to nothing else:

$$
\operatorname{cov}[y_n,y_m]=k(\mathbf x_n,\mathbf x_m)+\sigma^2\delta_{nm},\qquad\mathbf K_y=\mathbf K+\sigma^2\mathbf I
$$

The covariance between $\mathbf y$ and $\mathbf f_*$ is still $\mathbf K_*$, since the noise is independent of $f$. For a single query, with $m=0$ and $k_{**}=k(\mathbf x_*,\mathbf x_*)$:

$$
\boxed{\;\bar f_*=\mathbf k_*^\top(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf y,\qquad\operatorname{var}[f_*]=k_{**}-\mathbf k_*^\top(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf k_*\;}
$$

For a new *observation* $y_*$, add $\sigma^2$ to the variance.

**Read the variance.** Prior variance *minus* what the data explain. It never exceeds $k_{**}$. Far away $\mathbf k_*\to\mathbf 0$ and we are back at the prior: the flaw of the RVM is gone. And notice what is missing: $\mathbf y$. For fixed hyperparameters the error bars depend only on *where* we measured, not on *what* we found. (So one may plan measurements in advance. Once the hyperparameters are learned, $\mathbf y$ enters through them.)

#### The mean is kernel ridge regression

> [!MATH]
> **Second half of the exit test.** With $\mathbf a=(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf y$ the predictive mean is
>
> $$\bar f(\mathbf x_*)=\sum_na_nk(\mathbf x_n,\mathbf x_*).$$
>
> Kernel ridge regression (P3.3) minimizes $\frac12\sum_n(y_n-f(\mathbf x_n))^2+\frac\lambda2\lVert f\rVert_{\mathcal H}^2$ and predicts $\mathbf k_*^\top(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y$. The two are identical for
>
> $$\boxed{\;\lambda=\sigma^2\;}$$
>
> *Why it had to be so.* The posterior of $\mathbf f$ satisfies
>
> $$-\ln p(\mathbf f\mid\mathbf y)=\frac1{2\sigma^2}\lVert\mathbf y-\mathbf f\rVert^2+\frac12\mathbf f^\top\mathbf K^{-1}\mathbf f+\text{const}.$$
>
> With $\mathbf f=\mathbf K\mathbf a$ the second term is $\frac12\mathbf a^\top\mathbf K\mathbf a=\frac12\lVert f\rVert^2_{\mathcal H}$. Multiply by $\sigma^2$, and it is the ridge objective with $\lambda=\sigma^2$. Its minimizer is the posterior mode, and for a Gaussian the mode is the mean. $\blacksquare$

*Ridge is MAP* was the refrain of Part 2. Here it returns in infinitely many dimensions. What the Gaussian process adds to kernel ridge: **error bars**, and a principled way to **learn the kernel**.

*And the kernel absorbs the prior variance.* With $k=\alpha^{-1}\boldsymbol\phi^\top\boldsymbol\phi$ and $\sigma^2=1/\beta$ this is ridge regression with $\lambda=\alpha/\beta$ on the features, as in P2.3. Take the three points of Part 2, $x=(0,1,2)$, $y=(1,2,4)$, with $\alpha=1$, $\beta=4$. The GP with $k(x,x')=1+xx'$ and $\sigma^2=\frac14$ predicts $2.26,\,3.69,\,6.54$ at $x=1,2,4$ and has log evidence $-4.859$, all identical to Bayesian linear regression. *Same model, other coordinates.*

**Worked example.** $x=(0,1)$, $y=(1,2)$, squared exponential kernel with $\ell=\sigma_f=1$, noise variance $\sigma^2=0.1$. Then $k(0,1)=e^{-1/2}=0.6065$ and

$$
\mathbf K_y=\begin{pmatrix}1.1&0.6065\\0.6065&1.1\end{pmatrix},\qquad\lvert\mathbf K_y\rvert=0.8421,\qquad\mathbf a=\mathbf K_y^{-1}\mathbf y=\begin{pmatrix}-0.134\\1.892\end{pmatrix}
$$

| $x_*$ | $\mathbf k_*$ | $\bar f_*$ | $\operatorname{var}[f_*]$ | $\bar f_*$, noise-free | var, noise-free |
|---|---|---|---|---|---|
| $0$ | $(1,\,0.607)$ | $1.013$ | $0.087$ | $1$ | $0$ |
| $0.5$ | $(0.882,\,0.882)$ | $1.551$ | $0.087$ | $1.648$ | $0.031$ |
| $1$ | $(0.607,\,1)$ | $1.811$ | $0.087$ | $2$ | $0$ |
| $2$ | $(0.135,\,0.607)$ | $1.130$ | $0.614$ | $1.291$ | $0.547$ |
| $4$ | $(0.0003,\,0.011)$ | $0.021$ | $1.000$ | $0.024$ | $1.000$ |

With noise, the mean does not pass through the points. At $x=1$ the observed 2 is pulled down to $1.81$, by the prior mean zero and by the neighbour. At $x=4$ the process has forgotten everything. *Extrapolation with a stationary kernel returns to the mean*, so a trend must be put into the kernel or into $m(\mathbf x)$.

#### The numerically stable way

Never invert $\mathbf K_y$. Factorize it (P1.4):

```
Input: X, y, kernel k, noise σ², query x*
1.  L  = cholesky(K + σ² I)                    N³/3 operations, once
2.  a  = Lᵀ \ (L \ y)                          N²
3.  mean = k*ᵀ a                               N   per query
4.  v  = L \ k*                                N²  per query
5.  var  = k(x*,x*) − vᵀ v
6.  log p(y|X) = −½ yᵀa − Σᵢ ln Lᵢᵢ − (N/2) ln 2π
```

*Line 5:* $\mathbf k_*^\top\mathbf K_y^{-1}\mathbf k_*=\mathbf k_*^\top\mathbf L^{-\top}\mathbf L^{-1}\mathbf k_*=\mathbf v^\top\mathbf v$. A sum of squares, so the subtraction is as accurate as it can be. *Line 6:* $\ln\lvert\mathbf K_y\rvert=2\sum_i\ln L_{ii}$, no overflow. In the example $\mathbf L=\begin{pmatrix}1.0488&0\\0.5783&0.8750\end{pmatrix}$. In the noise-free case add a "jitter" of about $10^{-8}\sigma_f^2$ to the diagonal, since smooth kernels give nearly singular matrices.

#### What the hyperparameters do

The standard choice is

$$
k(\mathbf x,\mathbf x')=\sigma_f^2\exp\!\Big(-\frac12\sum_{j=1}^D\frac{(x_j-x'_j)^2}{\ell_j^2}\Big),\qquad\text{plus }\sigma^2\delta_{nm}\text{ for the noise}
$$

| Hyperparameter | Question it answers | Too small | Too large |
|---|---|---|---|
| $\ell$, lengthscale | how far must I walk before the value is unrelated? | nervous curve; the band opens between all points | stiff curve, structure is called noise |
| $\sigma_f$, signal | how far does $f$ stray from its mean? | curve pulled to zero, bands too narrow | wide bands away from the data |
| $\sigma$, noise | how much do repeated measurements scatter? | noise is interpolated | everything is smoothed away |

A useful fact: in one dimension a zero-mean process with the squared exponential kernel crosses zero on average $\frac1{\pi\ell}$ times per unit length (I checked it with 400 sampled functions: $0.313$ against $0.318$ for $\ell=1$). One full oscillation has two crossings. If you see about one oscillation in $L$ units, then $\frac1{\pi\ell}\cdot L\approx2$, so $\ell\approx\frac L{2\pi}$: *the lengthscale is several times shorter than the wavelength you see.*

With one $\ell_j$ per input we get **automatic relevance determination** once more: if learning drives $\ell_j\to\infty$, input $j$ has no influence. The axis stretching of P3.1, done by gradient ascent.

#### Learning the hyperparameters: the marginal likelihood

Integrate out the function, not a formality here but one line, since $\mathbf y\sim\mathcal N(\mathbf 0,\mathbf K_y)$:

$$
\boxed{\;\ln p(\mathbf y\mid\mathbf X,\boldsymbol\theta)=\underbrace{-\frac12\mathbf y^\top\mathbf K_y^{-1}\mathbf y}_{\text{data fit}}\;\underbrace{-\frac12\ln\lvert\mathbf K_y\rvert}_{\text{complexity penalty}}\;-\frac N2\ln2\pi\;}
$$

**Why is the determinant a complexity penalty?** $\lvert\mathbf K_y\rvert^{1/2}$ is proportional to the volume of the ellipsoid of data sets that the model considers plausible. A tiny $\ell$ gives $\mathbf K_y\approx(\sigma_f^2+\sigma^2)\mathbf I$, the largest possible determinant: *everything* is plausible, so nothing gets much probability. A large $\ell$ gives a nearly singular $\mathbf K$ and a small volume: the model commits itself, and is punished by the data-fit term if the data disagree. Occam's razor of P1.9, in one matrix.

*An experiment.* 20 points drawn from a GP with $\ell=1$, $\sigma_f=1$, $\sigma=0.2$; only $\ell$ varies. (The effective number of parameters is $\operatorname{tr}[\mathbf K(\mathbf K+\sigma^2\mathbf I)^{-1}]$, as in P2.2.)

| $\ell$ | data fit | $-\frac12\ln\lvert\mathbf K_y\rvert$ | log evidence | effective parameters |
|---|---|---|---|---|
| $0.05$ | $-8.2$ | $1.6$ | $-25.0$ | $18.5$ |
| $0.3$ | $-9.3$ | $8.8$ | $-18.8$ | $14.4$ |
| $\mathbf{1}$ | $-10.7$ | $17.6$ | $\mathbf{-11.5}$ | $8.0$ |
| $2$ | $-17.5$ | $22.0$ | $-13.9$ | $5.3$ |
| $10$ | $-48.3$ | $27.2$ | $-39.5$ | $2.4$ |

The fit gets worse with growing $\ell$, the penalty gets milder, and the sum peaks at the truth. *Without a validation set.*

> [!MATH]
> **The gradient.** Use $\partial\mathbf K^{-1}=-\mathbf K^{-1}(\partial\mathbf K)\mathbf K^{-1}$ and $\partial\ln\lvert\mathbf K\rvert=\operatorname{tr}(\mathbf K^{-1}\partial\mathbf K)$. With $\mathbf a=\mathbf K_y^{-1}\mathbf y$:
>
> $$\frac{\partial}{\partial\theta_j}\ln p(\mathbf y\mid\mathbf X)=\frac12\mathbf a^\top\frac{\partial\mathbf K_y}{\partial\theta_j}\mathbf a-\frac12\operatorname{tr}\Big(\mathbf K_y^{-1}\frac{\partial\mathbf K_y}{\partial\theta_j}\Big)=\frac12\operatorname{tr}\Big[\big(\mathbf a\mathbf a^\top-\mathbf K_y^{-1}\big)\frac{\partial\mathbf K_y}{\partial\theta_j}\Big].\qquad\blacksquare$$

After the $O(N^3)$ factorization each partial derivative costs only $O(N^2)$. So *many* hyperparameters are feasible, where a grid search would be hopeless. Optimize over $\ln\theta_j$, to keep them positive.

**It is not convex.** Seven points may be explained as "a wiggly function with little noise" or as "a slow function with much noise". In one small experiment I found two local maxima: $(\ell,\sigma)=(0.92,\,0.03)$ with log evidence $-3.87$, and $(16.9,\,0.34)$ with $-4.43$. Both are reasonable readings of seven points. Restart from several initial values. With very few data average over the hyperparameters (by sampling or on a coarse grid) instead of choosing one.

> [!TEACHER NOTE]
> **Leave-one-out comes for free.** With $\mathbf a=\mathbf K_y^{-1}\mathbf y$ the prediction of $y_n$ from all the others is
>
> $$\mu_{-n}=y_n-\frac{a_n}{[\mathbf K_y^{-1}]_{nn}},\qquad\sigma^2_{-n}=\frac1{[\mathbf K_y^{-1}]_{nn}}.$$
>
> One factorization instead of $N$. Compare standardized errors $(y_n-\mu_{-n})/\sigma_{-n}$ with $\mathcal N(0,1)$. It is the fastest check whether your error bars deserve trust.

#### A mean function with parameters

If you expect a trend, model it: $f(\mathbf x)=\boldsymbol\beta^\top\boldsymbol\phi(\mathbf x)+r(\mathbf x)$, $r\sim\mathcal{GP}(0,k)$. With $\boldsymbol\beta\sim\mathcal N(\mathbf 0,\mathbf B)$ this is again a GP, with kernel $k(\mathbf x,\mathbf x')+\boldsymbol\phi(\mathbf x)^\top\mathbf B\boldsymbol\phi(\mathbf x')$. For a vague prior the solution is *generalized least squares for the trend, then a GP on the residuals*:

$$
\hat{\boldsymbol\beta}=(\boldsymbol\Phi^\top\mathbf K_y^{-1}\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\mathbf K_y^{-1}\mathbf y,\qquad\bar f_*=\boldsymbol\phi_*^\top\hat{\boldsymbol\beta}+\mathbf k_*^\top\mathbf K_y^{-1}(\mathbf y-\boldsymbol\Phi\hat{\boldsymbol\beta})
$$

A line that is allowed to be wrong, and a process that says where.

### Step 4 — Algorithmic recipe

```python
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

def se(A, B, ell, sf):
    return sf**2 * np.exp(-(A[:, None] - B)**2 / (2 * ell**2))

def gp_fit(K, y, s2):
    L = np.linalg.cholesky(K + s2 * np.eye(len(y)))
    a = solve_triangular(L.T, solve_triangular(L, y, lower=True))
    return L, a, -.5 * y @ a - np.log(np.diag(L)).sum() - .5 * len(y) * np.log(2 * np.pi)

def gp_predict(L, a, Ks, kss):                       # Ks: N x (number of queries)
    v = solve_triangular(L, Ks, lower=True)
    return Ks.T @ a, kss - (v**2).sum(0)             # mean and variance of the latent f

def neg_log_ml(logt, x, y):  # value and gradient in log(ell, sf, sigma)
    ell, sf, s = np.exp(logt)
    K = se(x, x, ell, sf); L, a, lml = gp_fit(K, y, s**2)
    W = np.outer(a, a) - cho_solve((L, True), np.eye(len(y)))
    dK = [K * (x[:, None] - x)**2 / ell**2, 2 * K, 2 * s**2 * np.eye(len(y))]
    return -lml, np.array([-.5 * (W * D).sum() for D in dK])

x, y, q = np.array([0., 1]), np.array([1., 2]), np.array([0, .5, 1, 2, 4])
L, a, lml = gp_fit(se(x, x, 1, 1), y, 0.1)
mean, var = gp_predict(L, a, se(x, q, 1, 1), 1.0)
assert np.allclose(mean, [1.013, 1.551, 1.811, 1.130, .021], atol=1e-3)
assert np.allclose(var, [.087, .0873, .087, .614, .9998], atol=1e-3)
assert abs(lml + 3.577) < 1e-3

# Part 2 data
x2, y2, q2 = np.array([0., 1, 2]), np.array([1., 2, 4]), np.array([1., 2, 4])
L, a, lml = gp_fit(1 + np.outer(x2, x2), y2, 1 / 4)
assert np.allclose((1 + np.outer(q2, x2)) @ a, [2.26, 3.69, 6.54], atol=6e-3)
assert abs(lml + 4.859) < 1e-3

rng = np.random.default_rng(0)
X = np.sort(rng.uniform(0, 10, 60))
Y = np.sin(X) + .2 * rng.normal(size=60)
t0 = np.log([.5, .5, .5]); g = neg_log_ml(t0, X, Y)[1]; e = 1e-5 * np.eye(3)
num = [(neg_log_ml(t0 + d, X, Y)[0] - neg_log_ml(t0 - d, X, Y)[0]) / 2e-5 for d in e]
assert np.allclose(g, num, rtol=1e-4)  # gradient is right
starts = [np.log([l, 1, s]) for l in (.3, 1, 3) for s in (.1, .5)]
best = min((minimize(neg_log_ml, t, (X, Y), jac=True) for t in starts), key=lambda r: r.fun)
assert .12 < np.exp(best.x[2]) < .28  # noise level recovered
# leave-one-out check
Ki = np.linalg.inv(se(X, X, 1, 1) + .04 * np.eye(60)); r = np.arange(60) != 7
L, a, _ = gp_fit(se(X[r], X[r], 1, 1), Y[r], .04)
assert np.isclose((se(X[7:8], X[r], 1, 1) @ a)[0], Y[7] - (Ki @ Y)[7] / Ki[7, 7])
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy |
|---|---|---|
| From weights to functions | **§6.4.1** | §15.1 starts with functions |
| Derivation of the prediction | conditioning a *partitioned covariance* (§6.4.2) | the same, noise-free first (**§15.2.1–15.2.2**) |
| Hyperparameters | §6.4.3 | **§15.2.4, table of trade-offs and local optima** |
| Stable computation | — | **§15.2.5** |
| ARD | §6.4.4 | §15.2.3 |
| Semiparametric models | — | **§15.2.6** |

> [!PITFALL]
> Murphy (§15.4.2) writes the GP mean as a smoother $\sum_nw_n(\mathbf x_*)y_n$, $\mathbf w=(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf k_*$, and says that the weights sum to one. For a zero-mean GP they do not. In our worked example the sums are $0.94$ at $x_*=0$, $1.03$ at $0.5$, $0.44$ at $2$ and $0.007$ at $4$. Precisely this deficit pulls the prediction back to the prior mean. Weights can also be *negative* ($-0.26$ for the point $x=0$ and the query $2$), in contrast to Nadaraya–Watson.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Confusing $\operatorname{var}[f_*]$ with $\operatorname{var}[y_*]$. The band for new *measurements* is wider by $\sigma^2$.
> - Not centring $\mathbf y$ with a zero-mean GP: the curve sinks to zero in every gap.
> - Trusting error bars from a badly chosen kernel. They are correct *given* the prior.
> - Computing `inv(K)` and the determinant directly: overflow, negative variances.

Check yourself.

> [!CHECKPOINT]
>
> 1. One observation $y_1$ at $x_1$, $\sigma_f^2=1$, noise $\sigma^2$. Give the posterior mean and variance at $x_1$, and interpret.
> 2. You measure twice at the same place, with results 1 and 3. Does the noise-free GP work? The noisy one?
> 3. Can a new observation ever increase the posterior variance somewhere (hyperparameters fixed)?
> 4. The maximum marginal likelihood gives $\ell_3=10^4$ for a standardized input. What does it mean?
>
> **Answers.** (1) Mean $\frac{y_1}{1+\sigma^2}$, variance $1-\frac1{1+\sigma^2}=\frac{\sigma^2}{1+\sigma^2}$: the shrinkage of a Gaussian mean from Part 1. (2) No: $\mathbf K$ has two equal rows and is singular, and the data contradict the model. With noise there is no problem. (3) No. Conditioning a Gaussian subtracts a PSD matrix. (4) Input 3 is irrelevant.

---

## P3.8 — GP Classification, Connections and Scaling

### Step 1 — Intuition

For classification a latent function $f(\mathbf x)$ that runs over the whole real line must become a probability. We know the trick from logistic regression: squash it through a sigmoid. If $f$ is a random function, the squashed one is a random *probability* function.

There is a catch. A label is a far poorer message than a measurement. "$y=2.3$" pins $f$ down symmetrically. "$y=+1$" only says: "$f$ is probably not very negative here". That one-sided message makes the posterior lopsided. Not a Gaussian any more, and the beautiful formula of P3.7 no longer applies. We have to *approximate* the posterior by a Gaussian. Two ways: match the peak (Laplace), or match mean and width (expectation propagation).

Then we climb a hill and look back. From the top one sees that splines, SVMs, kernel ridge and even neural networks are villages in the same valley. Finally we ask how to do all this when $N$ is a million.

### Step 2 — Visual mental model

```
 one label y = +1, prior f ~ N(0, 4):

  prior × likelihood = posterior          (skewed to the right)

        .-.                 __----          .-.
      .'   '.      ×     .-'         =     /   '-.
    .'       '.       __-                _/       '-.__
   ------0------     ------0------      ------0--^-^-----
                                                 |  |
                             Laplace sits on the peak | EP sits on the mean
```

### Step 3 — Full development

#### The model and the two integrals

Labels $y_n\in\{-1,+1\}$ and $p(y\mid f)=\sigma(yf)$, or the probit $\Phi(yf)$; $f\sim\mathcal{GP}(0,k)$. For a query we need

$$
p(f_*\mid\mathbf y)=\int p(f_*\mid\mathbf f)\,p(\mathbf f\mid\mathbf y)\,d\mathbf f,\qquad p(y_*=1\mid\mathbf y)=\int\sigma(f_*)\,p(f_*\mid\mathbf y)\,df_*
$$

$$
p(\mathbf f\mid\mathbf y)=\frac1Z\,\mathcal N(\mathbf f\mid\mathbf 0,\mathbf K)\prod_{n=1}^N\sigma(y_nf_n)
$$

In regression the likelihood factors are Gaussian in $f_n$, and a product of Gaussians is Gaussian. Here each factor is a sigmoid, so the first integral has no closed form. If we had a Gaussian $q(\mathbf f)\approx p(\mathbf f\mid\mathbf y)$, everything else would be easy. One comfort: the logarithm of the posterior is *strictly concave* (a concave log likelihood plus a negative definite quadratic), so there is exactly one peak.

#### The Laplace approximation

> [!MATH]
> Let $t_n=(y_n+1)/2\in\{0,1\}$, $\pi_n=\sigma(f_n)$ and $\Psi(\mathbf f)=\ln p(\mathbf y\mid\mathbf f)-\frac12\mathbf f^\top\mathbf K^{-1}\mathbf f+\text{const}$.
>
> $$\nabla\Psi=(\mathbf t-\boldsymbol\pi)-\mathbf K^{-1}\mathbf f,\qquad\nabla\nabla\Psi=-\mathbf W-\mathbf K^{-1},\qquad\mathbf W=\operatorname{diag}\big(\pi_n(1-\pi_n)\big).$$
>
> *Newton step.* $\mathbf f^{\text{new}}=(\mathbf K^{-1}+\mathbf W)^{-1}\big(\mathbf W\mathbf f+\mathbf t-\boldsymbol\pi\big)=\mathbf K(\mathbf I+\mathbf W\mathbf K)^{-1}\big(\mathbf W\mathbf f+\mathbf t-\boldsymbol\pi\big)$. Iterate.
>
> *At the peak* the gradient is zero: $\hat{\mathbf f}=\mathbf K(\mathbf t-\hat{\boldsymbol\pi})$. The posterior is approximated by $q(\mathbf f)=\mathcal N\big(\hat{\mathbf f},(\mathbf K^{-1}+\mathbf W)^{-1}\big)$.
>
> *Prediction.* Given $\mathbf f$, $f_*$ has mean $\mathbf k_*^\top\mathbf K^{-1}\mathbf f$ and variance $k_{**}-\mathbf k_*^\top\mathbf K^{-1}\mathbf k_*$. Average over $q$:
>
> $$\boxed{\;\bar f_*=\mathbf k_*^\top(\mathbf t-\hat{\boldsymbol\pi}),\qquad v_*=k_{**}-\mathbf k_*^\top(\mathbf K+\mathbf W^{-1})^{-1}\mathbf k_*\;}$$
>
> *For the variance:* the two contributions are $k_{**}-\mathbf k_*^\top\mathbf K^{-1}\mathbf k_*+\mathbf k_*^\top\mathbf K^{-1}(\mathbf K^{-1}+\mathbf W)^{-1}\mathbf K^{-1}\mathbf k_*$, and the Woodbury identity gives $\mathbf K^{-1}-\mathbf K^{-1}(\mathbf K^{-1}+\mathbf W)^{-1}\mathbf K^{-1}=(\mathbf K+\mathbf W^{-1})^{-1}$. $\blacksquare$

*Compare with regression.* $\mathbf W^{-1}$ stands where $\sigma^2\mathbf I$ stood: every label acts like a measurement with its own noise variance $1/\pi_n(1-\pi_n)\ge4$. And the coefficients $a_n=t_n-\hat\pi_n$ are the *residuals*. A well-classified point has a residual near zero and hardly any influence: the points near the boundary matter most. The SVM pushes the same idea to exactly zero.

The last one-dimensional integral is done as in P2.7: $p(y_*=1)\approx\sigma\big(\bar f_*/\sqrt{1+\pi v_*/8}\big)$ for the logistic (here $\pi=3.14\dots$), and exactly $\Phi\big(\bar f_*/\sqrt{1+v_*}\big)$ for the probit.

*Hyperparameters.* The Laplace evidence is

$$
\ln p(\mathbf y\mid\mathbf X,\boldsymbol\theta)\approx\ln p(\mathbf y\mid\hat{\mathbf f})-\frac12\hat{\mathbf f}^\top\mathbf K^{-1}\hat{\mathbf f}-\frac12\ln\big\lvert\mathbf I+\mathbf W^{1/2}\mathbf K\mathbf W^{1/2}\big\rvert
$$

Its gradient has two parts, because $\hat{\mathbf f}$ moves when $\boldsymbol\theta$ changes. *Numerically:* use $\mathbf B=\mathbf I+\mathbf W^{1/2}\mathbf K\mathbf W^{1/2}$ throughout. Its eigenvalues are at least 1, so its Cholesky factorization is always safe, and $\mathbf K$ is never inverted.

**Worked example.** $x=(-2,-1,1,2)$ with $y=(-,-,+,+)$, squared exponential kernel, $\ell=1$, $\sigma_f^2=4$. Newton converges to $\hat{\mathbf f}=(-1.351,-1.257,1.257,1.351)$, and indeed $\hat{\mathbf f}=\mathbf K(\mathbf t-\hat{\boldsymbol\pi})$ ✓. The log evidence is $-2.48$ (exact by numerical integration: $-2.40$).

| $x_*$ | $\bar f_*$ | $v_*$ | $\sigma(\bar f_*)$, plug-in | averaged over $f_*$ | exact |
|---|---|---|---|---|---|
| $0$ | $0$ | $2.86$ | $0.500$ | $0.500$ | $0.500$ |
| $1$ | $1.257$ | $2.14$ | $0.778$ | $0.716$ | $0.740$ |
| $1.5$ | $1.468$ | $1.99$ | $0.813$ | $0.750$ | $0.778$ |
| $3$ | $0.619$ | $3.42$ | $0.650$ | $0.600$ | $0.614$ |
| $6$ | $0.000$ | $4.00$ | $0.500$ | $0.500$ | $0.500$ |

Look at the last row. Far from all data the classifier says "I do not know": $0.5$. Logistic regression would say "certainly $+$" there, because its linear function grows for ever. *That is the practical reason to use a Gaussian process for classification.*

#### Expectation propagation

The Laplace approximation sits on the peak. For a skewed posterior the peak is not the centre of mass. EP aims at the *mean and variance*. The idea in four lines (the general theory is in Part 6):

1. Replace every likelihood factor by an unnormalized Gaussian "site": $p(y_n\mid f_n)\approx\tilde Z_n\mathcal N(f_n\mid\tilde\mu_n,\tilde\sigma_n^2)$. The whole approximation is then Gaussian.
2. Remove one site $n$. What is left for $f_n$ is the *cavity* distribution $\mathcal N(\mu_{-n},v_{-n})$: the opinion of everybody else.
3. Multiply the cavity by the **true** factor $p(y_n\mid f_n)$, compute mean and variance of this one-dimensional *tilted* distribution, and choose the site so that the approximation has the same moments.
4. Repeat over all $n$ until nothing changes.

> [!MATH]
> **The moments for the probit** (the reason why EP prefers it). With the cavity $\mathcal N(\mu,v)$ and $z=y\mu/\sqrt{1+v}$:
>
> $$Z=\Phi(z),\qquad\mathbb E[f]=\mu+\frac{y\,v\,\mathcal N(z)}{\Phi(z)\sqrt{1+v}},\qquad\operatorname{var}[f]=v-\frac{v^2\,\mathcal N(z)}{(1+v)\,\Phi(z)}\Big(z+\frac{\mathcal N(z)}{\Phi(z)}\Big).$$

**One label, both methods.** Prior $\mathcal N(0,4)$, observation $y=+1$, probit likelihood:

| | mean | variance | evidence $Z$ |
|---|---|---|---|
| exact | $1.427$ | $1.963$ | $0.500$ |
| Laplace | $1.062$ | $1.661$ | $0.479$ |
| EP | $1.427$ | $1.963$ | $0.500$ |

With one factor EP is exact by construction. With many it is not, but in practice it is remarkably accurate, in particular for the evidence. Laplace systematically underestimates the latent mean, as the table shows, and so its probabilities are too timid. It is simpler and quicker, and its *decisions* are often the same.

**Several classes.** One latent function per class, $p(y=j\mid\mathbf f)=e^{f_j}/\sum_ie^{f_i}$, each with its own GP prior. In the Laplace method the peak has the same form, $\hat{\mathbf f}=\mathbf K(\mathbf t-\hat{\boldsymbol\pi})$ with stacked vectors and block-diagonal $\mathbf K$, but $\mathbf W=\operatorname{diag}(\boldsymbol\pi)-\boldsymbol\Pi\boldsymbol\Pi^\top$ couples the classes. Its structure permits $O(JN^3)$ instead of $O(J^3N^3)$. EP works as well, with more difficult moments. The final average over the softmax is done by sampling.

*Counts and others.* Every likelihood that depends on $f_n$ alone fits the scheme: $y_n\sim\text{Poisson}(e^{f_n})$ gives a smooth map of disease risk, for example.

#### Connections 1: kernels, RKHS and splines

We have already proved the first bridge: *GP mean = kernel ridge = penalized least squares in the RKHS.* In general,

$$
\text{MAP of a GP model}\iff\min_f\;-\sum_n\ln p(y_n\mid f(\mathbf x_n))+\frac12\lVert f\rVert_{\mathcal H}^2
$$

One warning. *Samples* of the GP are rougher than functions in the RKHS (for infinite-dimensional spaces they lie outside it with probability one). The posterior *mean* is in it.

**Smoothing splines** come from classical statistics: minimize

$$
\sum_n\big(y_n-f(x_n)\big)^2+\lambda\int f''(x)^2\,dx
$$

over all twice differentiable functions. The solution is a *natural cubic spline*: a cubic between neighbouring data points, two continuous derivatives, straight lines outside. $\lambda\to0$ interpolates; $\lambda\to\infty$ gives the least-squares line, because lines have no curvature and pay nothing.

> [!MATH]
> **It is a Gaussian process** (Wahba). Take $x\in[0,1]$ and $f(x)=\beta_0+\beta_1x+r(x)$ with a vague prior on $\beta_0,\beta_1$ and $r\sim\mathcal{GP}(0,\sigma_f^2k_{sp})$,
>
> $$k_{sp}(x,x')=\int_0^1(x-u)_+(x'-u)_+\,du=\frac{\lvert x-x'\rvert v^2}2+\frac{v^3}3,\qquad v=\min(x,x').$$
>
> *Where does it come from?* $(x-u)_+$ is the response of "integrate twice" to an impulse at $u$. So $r$ is white noise integrated twice: $r''=\sigma_f\cdot$(white noise). The negative log density of white noise is $\frac12\int(r''/\sigma_f)^2$, which is the roughness penalty. Comparing with the squared error $\frac1{2\sigma^2}\sum(\cdot)^2$ gives
>
> $$\lambda=\sigma^2/\sigma_f^2,$$
>
> and the posterior mean is the smoothing spline with this $\lambda$. $\blacksquare$

(The code below compares this GP with SciPy's smoothing spline, and they agree.) Regression splines with a fixed number of knots, and tensor or thin-plate splines in several dimensions, are relatives. The Bayesian view adds what the classical one lacks: error bars, and $\lambda$ from the evidence.

#### Connections 2: the SVM

The SVM minimizes $\frac12\lVert\mathbf w\rVert^2+C\sum_n(1-y_nf_n)_+$. Eliminate $\mathbf w$ with the representer theorem and it becomes $\frac12\mathbf f^\top\mathbf K^{-1}\mathbf f+C\sum_n(1-y_nf_n)_+$. A GP classifier in MAP form minimizes

$$
\frac12\mathbf f^\top\mathbf K^{-1}\mathbf f+\sum_n\ln(1+e^{-y_nf_n})
$$

*The same prior, a different loss.* From the SVM's side we get sparsity and lose the likelihood (P3.4). From the GP's side we get probabilities, evidence and a gradient for the kernel parameters, and lose sparsity. The RVM and sparse GPs are attempts to have both.

#### Connections 3: an infinitely wide neural network

> [!MATH]
> **Neal's theorem (1994).** Take a network with one hidden layer of $H$ units and random weights:
>
> $$f(\mathbf x)=b+\sum_{j=1}^Hv_j\,g(\mathbf x;\mathbf u_j),\qquad b\sim\mathcal N(0,\sigma_b^2),\quad v_j\sim\mathcal N\Big(0,\frac{\omega^2}H\Big),\quad\mathbf u_j\sim p(\mathbf u)$$
>
> all independent, with $g$ bounded. Then as $H\to\infty$ the function $f$ converges to a Gaussian process with mean zero and covariance
>
> $$\boxed{\;k(\mathbf x,\mathbf x')=\sigma_b^2+\omega^2\,\mathbb E_{\mathbf u}\big[g(\mathbf x;\mathbf u)\,g(\mathbf x';\mathbf u)\big]\;}$$
>
> **Proof.** *Mean:* $\mathbb E[v_j]=0$. *Covariance:* $\mathbb E[f(\mathbf x)f(\mathbf x')]=\sigma_b^2+\sum_j\mathbb E[v_j^2]\,\mathbb E[g(\mathbf x;\mathbf u_j)g(\mathbf x';\mathbf u_j)]=\sigma_b^2+H\cdot\frac{\omega^2}H\mathbb E_{\mathbf u}[gg']$; cross terms vanish because $\mathbb E[v_iv_j]=0$. *Gaussianity:* for any finite set of inputs, the vector $(f(\mathbf x_1),\dots,f(\mathbf x_m))$ is $b\mathbf 1$ plus a sum of $H$ independent, identically distributed vectors with finite variance, scaled by $1/\sqrt H$. By the multivariate central limit theorem it becomes jointly Gaussian. That is the definition of a GP. $\blacksquare$

The scaling $\omega^2/H$ is essential: many units, each with a small voice. For the activation $g=\operatorname{erf}(u_0+\mathbf u^\top\mathbf x)$ with $\tilde{\mathbf u}\sim\mathcal N(\mathbf 0,\boldsymbol\Sigma)$ and $\tilde{\mathbf x}=(1,\mathbf x)$ the expectation is known (Williams):

$$
\mathbb E[gg']=\frac2\pi\arcsin\frac{2\tilde{\mathbf x}^\top\boldsymbol\Sigma\tilde{\mathbf x}'}{\sqrt{(1+2\tilde{\mathbf x}^\top\boldsymbol\Sigma\tilde{\mathbf x})(1+2\tilde{\mathbf x}'^\top\boldsymbol\Sigma\tilde{\mathbf x}')}}
$$

With $\boldsymbol\Sigma=4\mathbf I$ and inputs $0.5$ and $-1$ it gives $0.1890$; a simulation of random networks gave $0.1885$. How quickly does the output become Gaussian? The excess kurtosis (zero for a Gaussian) of $f(0.5)$ was $0.67$ for $H=1$, $0.23$ for $H=3$, $0.05$ for $H=10$, and not distinguishable from zero for $H\ge100$.

> [!TEACHER NOTE]
> Is a neural network then "just a GP"? No, and the difference is the whole point of Part 7. In the limit $H\to\infty$ with this prior the kernel is *fixed before seeing data*: the hidden features are random and are not learned. A finite network moves its features towards the task. MacKay asked in this context: "Did we throw the baby out with the bath water?" The limit explains why wide networks behave well. It does not explain what depth and feature learning achieve. (Bengio's bumps argument from P3.1 applies to a GP with a Gaussian kernel, too.)

#### Connections 4: the map

| If you take … | and change … | you get |
|---|---|---|
| ridge regression | the inner product to $k$ | kernel ridge regression |
| kernel ridge | nothing, but read it as a posterior | GP regression (the same mean, plus error bars) |
| GP regression | the likelihood to a sigmoid | GP classification |
| GP classification (MAP) | the logistic loss to the hinge | SVM |
| GP with $k=\sum_j\alpha_j^{-1}\phi_j\phi_j'$ | learn all $\alpha_j$ by evidence | RVM |
| GP with twice integrated white noise | — | cubic smoothing spline |
| Bayesian neural network | $H\to\infty$ | GP with a fixed kernel |
| probabilistic PCA | integrate out the *loadings*, replace $\mathbf Z\mathbf Z^\top$ by a kernel | GP latent variable model |

About the last line: in the **GPLVM** the inputs $\mathbf Z$ themselves are unknown. Each output column is a GP over latent positions, $p(\mathbf Y\mid\mathbf Z)=\prod_{d}\mathcal N(\mathbf y_{:,d}\mid\mathbf 0,\mathbf K_Z+\sigma^2\mathbf I)$, and we move the positions $\mathbf z_n$ by gradient ascent until the outputs look plausible. With a linear kernel this is PCA (Part 5). With a Gaussian kernel it is nonlinear dimensionality reduction: a few latent coordinates that generate a walking figure, for example.

#### Scaling to large $N$

The exact GP needs $O(N^3)$ time and $O(N^2)$ memory. For $N=10^5$ the matrix alone needs 80 GB. What can be saved?

**The key observation.** Smooth kernels have rapidly decaying eigenvalues. In an experiment with $N=2000$ points on $[0,10]$, $\ell=0.5$ and $\sigma^2=0.04$, only 28 eigenvalues of $\mathbf K$ exceed the noise variance, and the effective number of parameters is $28.2$. *Two thousand points, but only 28 questions that are really asked.*

**Inducing points.** Choose $M\ll N$ inputs $\mathbf Z$ whose function values $\mathbf u=f(\mathbf Z)$ summarize the function. Assume that, given $\mathbf u$, the training values and the test values are independent: *all communication passes through the summary*. The low-rank matrix behind it is the **Nyström approximation**

$$
\mathbf K\approx\mathbf Q=\mathbf K_{NM}\mathbf K_{MM}^{-1}\mathbf K_{MN}
$$

which is exact if $\mathbf K$ has rank $M$ and the inducing points span it. With the Woodbury identity only an $M\times M$ system remains:

$$
\boxed{\;\bar f_*=\sigma^{-2}\,\mathbf k_{*M}^\top\mathbf S\,\mathbf K_{MN}\,\mathbf y,\qquad\mathbf S=\big(\mathbf K_{MM}+\sigma^{-2}\mathbf K_{MN}\mathbf K_{NM}\big)^{-1}\;}
$$

Cost: $O(NM^2)$ for training, $O(M)$ and $O(M^2)$ per query for mean and variance.

| Method | What it does | Remark |
|---|---|---|
| Subset of data | train on $M$ points only | simple baseline; wastes data |
| Subset of regressors, Nyström | use $\mathbf Q$ in place of $\mathbf K$ *everywhere* | degenerate GP: variance $\to0$ far away, the RVM flaw again |
| DTC | $\mathbf Q$ for training, the true $k_{**}$ for the variance | honest far away: $v_*=k_{**}-\mathbf k_{*M}^\top\mathbf K_{MM}^{-1}\mathbf k_{*M}+\mathbf k_{*M}^\top\mathbf S\mathbf k_{*M}$ |
| FITC | also corrects the *diagonal* of $\mathbf Q$ to that of $\mathbf K$ | often accurate; may misjudge the noise |
| Variational (Titsias) | mean and variance as DTC, but chooses $\mathbf Z$ by a lower *bound* on the evidence | the safe default; mini-batches possible |
| Structure | grids (Toeplitz, Kronecker), Markov kernels in time (Kalman filter, $O(N)$) | exact, if the structure exists |
| Iterative | conjugate gradients: only products $\mathbf K\mathbf v$, $O(N^2)$ each | exact up to a tolerance; suits GPUs |

The variational bound deserves to be seen:

$$
\ln p(\mathbf y)\ge\ln\mathcal N(\mathbf y\mid\mathbf 0,\mathbf Q+\sigma^2\mathbf I)-\frac1{2\sigma^2}\operatorname{tr}(\mathbf K-\mathbf Q)
$$

The trace is the variance of $f$ that the summary does *not* explain. Moving the inducing points so as to maximize the bound cannot overfit, because we approach the exact evidence from below. In the experiment, with inducing points on a regular grid:

| $M$ | difference from the exact mean (RMSE) | lower bound | exact log evidence |
|---|---|---|---|
| $5$ | $0.679$ | $-27{,}531$ | $316.0$ |
| $10$ | $0.388$ | $-9{,}333$ | $316.0$ |
| $20$ | $0.049$ | $141$ | $316.0$ |
| $40$ | $0.0001$ | $316.0$ | $316.0$ |

Below 28 inducing points the approximation is poor; a little above it is perfect, at about one hundredth of the time.

### Step 4 — Algorithmic recipe

1. Regression with $N\lesssim10^4$: exact GP. More: variational inducing points; increase $M$ until the bound stops rising.
2. Classification: Laplace for speed, EP or variational inference for calibrated probabilities.
3. Always average over $f_*$; never report the plug-in $\sigma(\bar f_*)$.
4. Baseline for everything: kernel ridge or an SVM with cross-validation.

```python
import numpy as np
from scipy.stats import norm
from scipy.interpolate import make_smoothing_spline

def gpc_laplace(K, t, iters=50):
    f = np.zeros(len(t))
    for _ in range(iters):
        p = 1 / (1 + np.exp(-f)); w = p * (1 - p); sw = np.sqrt(w)
        # B: eigenvalues >= 1
        L = np.linalg.cholesky(np.eye(len(t)) + sw[:, None] * K * sw)
        b = w * f + t - p
        a = b - sw * np.linalg.solve(L.T, np.linalg.solve(L, sw * (K @ b)))
        f = K @ a
    loglik = -np.logaddexp(0, -(2 * t - 1) * f).sum()
    logml = loglik - .5 * a @ f - np.log(np.diag(L)).sum()
    return f, t - 1 / (1 + np.exp(-f)), w, logml

se = lambda A, B, l, s2: s2 * np.exp(-(A[:, None] - B)**2 / (2 * l * l))
x, t, q = np.array([-2., -1, 1, 2]), np.array([0., 0, 1, 1]), np.array([0, 1, 1.5, 3, 6])
K, Ks = se(x, x, 1, 4), se(x, q, 1, 4)
f, r, w, lml = gpc_laplace(K, t)
mean, var = Ks.T @ r, 4 - (Ks * np.linalg.solve(K + np.diag(1 / w), Ks)).sum(0)
prob = 1 / (1 + np.exp(-mean / np.sqrt(1 + np.pi * var / 8)))
assert np.allclose(prob, [.5, .716, .750, .600, .500], atol=1e-3)
assert abs(lml + 2.483) < 1e-3

def tilted_probit(mu, v, y):  # the EP moment step
    z = y * mu / np.sqrt(1 + v); h = norm.pdf(z) / norm.cdf(z)
    return norm.cdf(z), mu + y * v * h / np.sqrt(1 + v), v - v**2 * h * (z + h) / (1 + v)
assert np.allclose(tilted_probit(0, 4, 1), [.5, 1.4273, 1.9628], atol=1e-4)

rng = np.random.default_rng(0)
X = np.sort(rng.random(30))
Y = np.sin(6 * X) + .1 * rng.normal(size=30)
v = np.minimum(X[:, None], X); Ksp = abs(X[:, None] - X) * v**2 / 2 + v**3 / 3
lam = 1e-4; P = np.c_[np.ones(30), X]; A = np.linalg.inv(Ksp + lam * np.eye(30))
beta = np.linalg.solve(P.T @ A @ P, P.T @ A @ Y)  # vague prior on the line
gp_mean = P @ beta + Ksp @ A @ (Y - P @ beta)
assert np.allclose(gp_mean, make_smoothing_spline(X, Y, lam=lam)(X), atol=1e-6)

X = np.sort(rng.uniform(0, 10, 500))
Y = np.sin(2 * X) + .2 * rng.normal(size=500)
s2 = .04
Z = np.linspace(0, 10, 40)
Kmn, Kmm = se(Z, X, .5, 1), se(Z, Z, .5, 1) + 1e-8 * np.eye(40)
sparse = Kmn.T @ np.linalg.solve(Kmm + Kmn @ Kmn.T / s2, Kmn @ Y) / s2
full = se(X, X, .5, 1) @ np.linalg.solve(se(X, X, .5, 1) + s2 * np.eye(500), Y)
assert np.sqrt(np.mean((sparse - full)**2)) < 1e-3
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy |
|---|---|---|
| Laplace for GP classification | **§6.4.5–6.4.6, step by step** | §15.3.1, numerically stable form |
| EP | mentioned | **§15.3.4 and Ch. 22** |
| Multiclass, Poisson | — | **§15.3.2–15.3.3** |
| Splines, RKHS, SVM, RVM as GPs | RVM (§7.2.1) | **§15.4, the whole family** |
| Neural networks | §6.4.7, statement | **§15.4.5, with derivation** |
| GPLVM | — | **§15.5** |
| Large data | citations | **§15.6** |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Coding the evidence gradient from Bishop's Equation 6.94. It prints $(\mathbf I+\mathbf W_N\mathbf C_N)^{-1}$, but his own Equation 6.93 leads to $(\mathbf I+\mathbf C_N\mathbf W_N)^{-1}$, and the two matrices do not commute. Always test a gradient against finite differences.
> - Two different $\pi$ in one formula: the probability $\pi_n$ and the number in $\sqrt{1+\pi v/8}$.
> - Subset-of-regressors variances away from the inducing points: overconfident.
> - Too few inducing points for a short lengthscale: the bound then favours a *longer* lengthscale or more noise.

Check yourself.

> [!CHECKPOINT]
>
> 1. In Laplace GP classification, which training points have the largest coefficients $\lvert a_n\rvert$?
> 2. Why does every label have an equivalent noise variance of at least 4 (logistic likelihood)?
> 3. A network has hidden weights $v_j\sim\mathcal N(0,\omega^2)$ *without* the factor $1/H$. What happens as $H\to\infty$?
> 4. $N=10^6$, $M=1000$: compare the operation counts of the exact and the inducing-point GP.
>
> **Answers.** (1) $a_n=t_n-\hat\pi_n$: the misclassified and the uncertain ones. (2) $\pi(1-\pi)\le\frac14$. (3) The variance of $f$ grows like $H$ without bound; there is no limit. (4) $N^3/3\approx3\cdot10^{17}$ against $NM^2=10^{12}$: three hundred thousand times fewer.

---

## Putting It All Together

### The six threads of Part 3

1. **Loss plus penalty.** Squared loss plus the RKHS norm: kernel ridge and GP mean. Hinge plus the same norm: SVM. $\varepsilon$-insensitive: SVR. Logistic: GP classification. *Change the loss and keep the kernel.*
2. **Bias versus variance.** $K$, $h$, $\ell$, $1/\gamma$, $1/C$ and $\sigma^2$ are one knob with six names. Turned up, each of them makes the model smoother.
3. **Probability.** A kernel is a covariance. The GP posterior is nothing but the conditioning of a Gaussian. The evidence chooses the hyperparameters without a validation set.
4. **Optimization.** The primal in $M$ unknowns, the dual in $N$. KKT conditions tell who matters. Convex: kernel ridge, SVM. Not convex: evidence maximization.
5. **Representation.** A kernel is a fixed, very rich representation. It is chosen and not learned, and there lies the limit (Bengio's bumps) and the door to Part 7.
6. **Computation.** $O(N^3)$ is the price of a Gram matrix. SMO, $k$-d trees, hashing, inducing points: all are ways of not touching all pairs.

*One sentence to take home:* **the model is a weighted conversation between the query and the training examples; the kernel says who understands whom, and the loss says who gets to speak.**

### Cross-Book Synthesis: who teaches what best

Bold = open this one first.

| Topic | Mitchell | Bishop | Murphy | Goodfellow / Bengio |
|---|---|---|---|---|
| Nearest neighbours, LOESS, CBR | **Ch. 8** | §2.5.2 | §1.4.2, §14.7 | DL §5.7.3 |
| Limits of local methods | §8.2.3 | §1.4 | §1.4.3 | **FTML §3.1** |
| Density estimation | — | **§2.5** | §14.7 | — |
| Kernel algebra | — | **§6.1–6.2** | §14.2 | DL §5.7.2 |
| Kernels for objects | — | — | **§14.2** | — |
| Representer theorem, RKHS | — | Ex. 6.16 | **§15.4.4** | — |
| SVM | — | **§7.1** | §14.5, critical view | DL §5.7.2 |
| RVM | — | **§7.2** | §14.3.2 | — |
| GP regression | — | §6.4.1–6.4.4 | **§15.2** | — |
| GP classification | — | **§6.4.5–6.4.6** | §15.3 | — |
| Connections, scaling | — | §6.4.7 | **§15.4–15.6** | — |

> [!TEACHER NOTE]
> The four authors look at the same landscape from four sides. *Mitchell* asks what a learner does with its memories. *Bishop* derives everything from duality and Gaussians. *Murphy* asks which loss and which prior, and then which software. *Bengio* asks what such methods can never do efficiently. If you can retell this Part four times, once from each side, you know it.

### Rosetta vocabulary

| Word here | Also called |
|---|---|
| instance-based | memory-based, exemplar-based, lazy, nonparametric |
| locally weighted regression | LOESS, LOWESS, local polynomial regression |
| Nadaraya–Watson | kernel regression, kernel smoothing (*not* kernel ridge) |
| kernel density estimate | Parzen window |
| Gram matrix | kernel matrix; in a GP: covariance matrix |
| squared exponential kernel | Gaussian kernel, RBF kernel, exponentiated quadratic |
| kernel ridge regression | regularization network; GP posterior mean; kriging predictor |
| GP regression | kriging (geostatistics), Kalman smoothing (for Markov kernels) |
| marginal likelihood | evidence, type-II likelihood |
| bound support vector | margin error, $\alpha_n=C$ |
| inducing points | pseudo-inputs, active set, landmarks |

### Part 3 Formula Sheet

| Result | Formula |
|---|---|
| Local density | $p(\mathbf x)\approx K/(NV)$ |
| Cover–Hart | $R^*\le R_1\le R^*\big(2-\frac J{J-1}R^*\big)$ |
| Nadaraya–Watson | $\hat f=\sum_n\kappa_h(\mathbf x-\mathbf x_n)y_n/\sum_m\kappa_h(\mathbf x-\mathbf x_m)$ |
| LOESS | $\boldsymbol\phi_*^\top(\boldsymbol\Phi^\top\boldsymbol\Omega\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\boldsymbol\Omega\mathbf y$ |
| Bandwidth rule (one Gaussian hill) | $h=(4/3N)^{1/5}\hat\sigma$ |
| Kernel ridge | $\mathbf k_*^\top(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y$ |
| Reproducing property | $\langle f,k(\cdot,\mathbf x)\rangle=f(\mathbf x)$ |
| Representer theorem | $f=\sum_na_nk(\cdot,\mathbf x_n)$, $\lVert f\rVert^2=\mathbf a^\top\mathbf K\mathbf a$ |
| Fisher kernel | $\mathbf g(\mathbf x)^\top\mathbf F^{-1}\mathbf g(\mathbf x')$ |
| SVM primal | $\frac12\lVert\mathbf w\rVert^2+C\sum_n\max(0,1-y_nf_n)$ |
| SVM dual | $\max\sum\alpha_n-\frac12\sum\sum\alpha_n\alpha_my_ny_mk_{nm}$, $0\le\alpha_n\le C$, $\sum\alpha_ny_n=0$ |
| Street width | $2/\lVert\mathbf w\rVert$; hard margin: $\lVert\mathbf w\rVert^2=\sum\alpha_n$ |
| SVR | $f=\sum_n(\alpha_n-\hat\alpha_n)k(\mathbf x,\mathbf x_n)+b$ |
| RVM updates | $\alpha_j=\gamma_j/m_j^2$, $\gamma_j=1-\alpha_j\Sigma_{jj}$; keep if $q_j^2>s_j$ |
| GP mean, variance | $\mathbf k_*^\top\mathbf K_y^{-1}\mathbf y$, $\;k_{**}-\mathbf k_*^\top\mathbf K_y^{-1}\mathbf k_*$ |
| GP evidence | $-\frac12\mathbf y^\top\mathbf K_y^{-1}\mathbf y-\frac12\ln\lvert\mathbf K_y\rvert-\frac N2\ln2\pi$ |
| Evidence gradient | $\frac12\operatorname{tr}[(\mathbf a\mathbf a^\top-\mathbf K_y^{-1})\,\partial\mathbf K_y]$ |
| GP leave-one-out | $\mu_{-n}=y_n-a_n/[\mathbf K_y^{-1}]_{nn}$ |
| GP classification (Laplace) | $\hat{\mathbf f}=\mathbf K(\mathbf t-\hat{\boldsymbol\pi})$, $v_*=k_{**}-\mathbf k_*^\top(\mathbf K+\mathbf W^{-1})^{-1}\mathbf k_*$ |
| Infinite network | $k=\sigma_b^2+\omega^2\mathbb E_{\mathbf u}[g\,g']$ |
| Nyström | $\mathbf K\approx\mathbf K_{NM}\mathbf K_{MM}^{-1}\mathbf K_{MN}$ |

### Corrections to the source books used in this Part

If your edition disagrees with this guide, check here first. (Page layouts differ between printings, and some of these may be corrected in yours.)

| Place | Printed | Should be |
|---|---|---|
| Bishop Eq. 2.250 | normalizer $(2\pi h^2)^{1/2}$ | $(2\pi h^2)^{D/2}$ |
| Bishop §6.2, after Eq. 6.27 | $\lvert A\rvert$ is "the number of subsets in $A$" | the number of *elements* |
| Bishop §6.4.6 | posterior "is log convex" | log *concave* |
| Bishop Eq. 6.94 | $(\mathbf I+\mathbf W_N\mathbf C_N)^{-1}$ | $(\mathbf I+\mathbf C_N\mathbf W_N)^{-1}$, from Eq. 6.93 |
| Bishop §7.1 | dual $\tilde L(\mathbf a)$ "bounded below" | bounded *above* (it is maximized) |
| Bishop §7.1.1, after Eq. 7.32 | "minimize" the dual | *maximize* |
| Bishop §7.2.1 | "symmetric $(N+1)\times(N+1)$ kernel matrix" | the design matrix is $N\times(N+1)$ |
| Bishop Eq. 7.119 | $\mathbf B+\boldsymbol\Phi\mathbf A\boldsymbol\Phi^\top$ | $\mathbf B^{-1}+\boldsymbol\Phi\mathbf A^{-1}\boldsymbol\Phi^\top$ |
| Murphy Eq. 14.27 | $\mathbf F=\nabla\nabla\log p$ | $\mathbf F=-\mathbb E[\nabla\nabla\log p]$ |
| Murphy §14.3.2, on Fig. 14.5 | sparsest: RVM, "then L2VM" | then *L1VM* (the L2VM is dense) |
| Murphy Eq. 14.51, 14.59 | coefficients "$\alpha_i\ge0$", support vectors "$\alpha_i>0$" | signed; support vectors have $\alpha_i\ne0$ |
| Murphy §14.5.3 | for maximal $\lambda$ "no support vectors remain" | *all* points are support vectors |
| Murphy Eq. 14.76 | boxcar $\mathbb I(\lvert x\rvert\le1)$ | $\frac12\mathbb I(\lvert x\rvert\le1)$ |
| Murphy Eq. 14.89 | bandwidth rule quoted for kernel *regression* | optimal for *density* estimation |
| Murphy Eq. 14.90 | "mean absolute deviation" | *median* absolute deviation |
| Murphy Eq. 14.96 | middle expression without $\boldsymbol\phi(\mathbf x_*)^\top$ | multiply by it from the left |
| Murphy §15.4.2 | $\sum_iw_i(\mathbf x_*)=1$ | false in general for a zero-mean GP |
| Murphy §15.4.3 | hinge is zero for "errors larger than 1" | for *margins* $y_if_i$ larger than 1 |
| Murphy Eq. 15.86, 15.87 | $\frac12\mathbf f^\top\mathbf f$ | $\frac12\mathbf f^\top\mathbf K^{-1}\mathbf f$ |
| Murphy Eq. 15.93 | $\mathbb E_v[g\,g']$ | $\mathbb E_{\mathbf u}[g\,g']$ |
| Murphy Eq. 15.114 | $\hat{\boldsymbol\alpha}=(\mathbf K+\sigma_y^2\mathbf I)^{-1}$ | $(\mathbf K+\sigma_y^2\mathbf I)^{-1}\mathbf y$ |
| Goodfellow §5.7.3 | 1-NN "converges to double the Bayes error" | *at most* double |

---

## Part 3 Mastery Exam

*Work with pen and paper and cover the answers. Questions marked ★ are the exit test from the syllabus. Section A: understanding. Section B: derivations. Section C: calculations. Section D: judgement.*

### Section A — Understanding

**Question 1 (lazy and eager).** Locally weighted linear regression and ordinary linear regression use the same hypothesis space. Why can the first fit a sine curve and the second cannot?

> [!CHECKPOINT]
> **Answer 1.** Linear regression must commit to *one* line before any query is known. The local version chooses a new line for each query. The implicit global function is the envelope of many local lines and can be curved. The price: a least-squares problem per query, and all data in memory.

**Question 2 (two meanings of "kernel").** Is the Epanechnikov kernel, as a function $k(x,x')=\max(0,1-(x-x')^2)$ on the real line, a Mercer kernel? Does Nadaraya–Watson need it to be?

> [!CHECKPOINT]
> **Answer 2.** No, it is not. Take $x=0,\,0.7,\,1.4$. The neighbours have similarity $1-0.49=0.51$, and the outer pair has $0$, since $1.4>1$. With $\mathbf c=(1,-\sqrt2,1)$: $\mathbf c^\top\mathbf K\mathbf c=4-4\sqrt2\cdot0.51=1.12>0$, so this set does not reveal the problem. The clean test for a kernel that depends on $x-x'$ is Bochner's theorem: its Fourier transform must be nonnegative. For $1-u^2$ on $[-1,1]$ it is proportional to $\frac{\sin\omega-\omega\cos\omega}{\omega^3}$, which at $\omega=2\pi$ equals $-\frac1{(2\pi)^2}<0$. So some finite set has a Gram matrix with a negative eigenvalue. (Numerically: 120 points at spacing $0.1$ give a smallest eigenvalue of $-1.14$.) Nadaraya–Watson does not care: it needs only nonnegative weights. An SVM or a GP does. *Moral: a few successful Gram matrices prove nothing.*

**Question 3 (support vectors).** True or false? (a) Every point on the margin has $\alpha_n>0$. (b) Every misclassified training point has $\alpha_n=C$. (c) Removing a point with $\alpha_n=0$ changes nothing. (d) Doubling all inputs, with a linear kernel and a hard margin, changes the boundary's classification of the (doubled) points.

> [!CHECKPOINT]
> **Answer 3.** (a) False: $\alpha_n=0$ is possible (worked example 1 in P3.4). (b) True: $\xi_n>1>0$ forces $\mu_n=0$, so $\alpha_n=C$. (c) True: the remaining KKT conditions still hold. (d) False: $\mathbf w$ halves, the street becomes twice as wide, and the classification is the same. With a *soft* margin or a Gaussian kernel the scale does matter.

**Question 4 (error bars).** Three models are trained on $[0,1]$ and asked for the prediction at $x=100$: an RVM with Gaussian basis functions, a GP with a Gaussian kernel, and Bayesian linear regression. What does each say about its uncertainty, and why?

> [!CHECKPOINT]
> **Answer 4.** *RVM:* only noise variance, since all basis functions are zero there; overconfident. *GP:* $\sigma_f^2+\sigma^2$, the full prior uncertainty. *Bayesian linear regression:* variance growing like $x^2$, because the uncertainty of the slope is multiplied by the distance. The last two are honest within their assumptions. The linear model believes in the line everywhere, the GP believes only in local similarity.

**Question 5 (local templates).** A target changes sign 1000 times along a line. What can you say about a Gaussian SVM that represents it? Why is this not a statement about dimension?

> [!CHECKPOINT]
> **Answer 5.** By the zero-counting theorem of P3.1, $k$ Gaussians of common width have at most $2k$ sign changes along a line, so it needs at least 500 support vectors, hence at least 500 examples. The count depends on the *number of variations*. A high-dimensional but slowly varying function can be easy, and a one-dimensional, rapidly varying one is hard. A model that can represent the *regularity* of the oscillation, such as $\sin(\omega x)$, needs a handful of parameters.

### Section B — Derivations

**Question 6 ★ (the SVM dual and sparsity).** Starting from the soft-margin primal, derive the dual. Then prove that points strictly outside the margin have zero weight.

> [!CHECKPOINT]
> **Answer 6.** *Primal:* $\min\frac12\lVert\mathbf w\rVert^2+C\sum_n\xi_n$ subject to $y_nf_n\ge1-\xi_n$, $\xi_n\ge0$, with $f_n=\mathbf w^\top\boldsymbol\phi_n+b$.
>
> *Lagrangian* with $\alpha_n,\mu_n\ge0$:
>
> $$\mathcal L=\tfrac12\lVert\mathbf w\rVert^2+C\sum_n\xi_n-\sum_n\alpha_n(y_nf_n-1+\xi_n)-\sum_n\mu_n\xi_n.$$
>
> *Stationarity:* $\mathbf w=\sum_n\alpha_ny_n\boldsymbol\phi_n$; $\sum_n\alpha_ny_n=0$; $\alpha_n=C-\mu_n$.
>
> *Substitute:* the $\xi_n$ terms have the factor $C-\alpha_n-\mu_n=0$. The $b$ term has the factor $\sum\alpha_ny_n=0$. The rest is $\frac12\lVert\mathbf w\rVert^2-\lVert\mathbf w\rVert^2+\sum\alpha_n$, so
>
> $$\max_{\boldsymbol\alpha}\sum_n\alpha_n-\frac12\sum_{n,m}\alpha_n\alpha_my_ny_mk(\mathbf x_n,\mathbf x_m),\qquad0\le\alpha_n\le C,\quad\sum_n\alpha_ny_n=0.$$
>
> The upper limit comes from $\mu_n\ge0$.
>
> *Sparsity:* the problem is convex with affine constraints, and it is feasible, so the KKT conditions hold at the optimum, among them $\alpha_n(y_nf_n-1+\xi_n)=0$. Let $y_nf_n>1$. Since $\xi_n\ge0$, the bracket is at least $y_nf_n-1>0$. A product with a positive factor is zero only if the other factor is zero: $\alpha_n=0$. The point contributes neither to $\mathbf w$ nor to $f(\mathbf x)=\sum_n\alpha_ny_nk(\mathbf x,\mathbf x_n)+b$. $\blacksquare$

**Question 7 ★ (GP mean = kernel ridge).** Derive the GP predictive mean from the joint Gaussian, derive the kernel ridge solution from its objective, and show that they agree for $\lambda=\sigma^2$.

> [!CHECKPOINT]
> **Answer 7.** *GP.* $f\sim\mathcal{GP}(0,k)$ and $y_n=f(\mathbf x_n)+\epsilon_n$ give
>
> $$\begin{pmatrix}\mathbf y\\f_*\end{pmatrix}\sim\mathcal N\left(\mathbf 0,\begin{pmatrix}\mathbf K+\sigma^2\mathbf I&\mathbf k_*\\\mathbf k_*^\top&k_{**}\end{pmatrix}\right)\;\Rightarrow\;\mathbb E[f_*\mid\mathbf y]=\mathbf k_*^\top(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf y.$$
>
> *Kernel ridge.* Minimize $\frac12\sum_n(y_n-f(\mathbf x_n))^2+\frac\lambda2\lVert f\rVert_{\mathcal H}^2$. By the representer theorem $f=\sum_na_nk(\cdot,\mathbf x_n)$, so $J(\mathbf a)=\frac12\lVert\mathbf y-\mathbf K\mathbf a\rVert^2+\frac\lambda2\mathbf a^\top\mathbf K\mathbf a$. The gradient is $-\mathbf K(\mathbf y-\mathbf K\mathbf a)+\lambda\mathbf K\mathbf a=\mathbf K\big[(\mathbf K+\lambda\mathbf I)\mathbf a-\mathbf y\big]$. It vanishes for $\mathbf a=(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y$, and $J$ is convex. The prediction is $\mathbf k_*^\top(\mathbf K+\lambda\mathbf I)^{-1}\mathbf y$.
>
> *Comparison.* Identical for $\lambda=\sigma^2$. (With the objective without the factors $\frac12$ in *both* terms the result is the same; with $\frac1N\sum$ in front of the loss it would be $\lambda=\sigma^2/N$.) The GP additionally supplies $k_{**}-\mathbf k_*^\top(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf k_*$. $\blacksquare$

**Question 8 (validity).** Prove from the closure rules that $k(\mathbf x,\mathbf x')=\big(1+\lVert\mathbf x\rVert^2\lVert\mathbf x'\rVert^2\big)\,e^{-\lVert\mathbf x-\mathbf x'\rVert^2}$ is a kernel. Is $\lVert\mathbf x-\mathbf x'\rVert^2$ one?

> [!CHECKPOINT]
> **Answer 8.** The constant $1$ is a kernel (feature: $1$). $\lVert\mathbf x\rVert^2\lVert\mathbf x'\rVert^2$ is a kernel (single feature $\lVert\mathbf x\rVert^2$). Their sum is one. The Gaussian is one. The product of two kernels is one. The squared distance is not: the Gram matrix of two different points is $\begin{pmatrix}0&d\\d&0\end{pmatrix}$ with eigenvalues $\pm d$.

**Question 9 (representer theorem without an offset).** Prove the theorem for kernel logistic regression, $\sum_n\ln(1+e^{-y_nf(\mathbf x_n)})+\frac\lambda2\lVert f\rVert^2_{\mathcal H}$, and derive an equation for the coefficients. Are they sparse?

> [!CHECKPOINT]
> **Answer 9.** Split $f=f_\parallel+f_\perp$ with respect to the span of the $k(\cdot,\mathbf x_n)$. $f_\perp(\mathbf x_n)=\langle f_\perp,k(\cdot,\mathbf x_n)\rangle=0$: the loss does not change. $\lVert f\rVert^2=\lVert f_\parallel\rVert^2+\lVert f_\perp\rVert^2$: the penalty falls if $f_\perp$ is dropped. So $f=\sum_na_nk(\cdot,\mathbf x_n)$.
>
> The derivative of the loss with respect to $f_n$ is $-y_n\sigma(-y_nf_n)$. Stationarity: $\lambda a_n=y_n\,\sigma(-y_nf(\mathbf x_n))$. A sigmoid is never zero, so *no* $a_n$ vanishes: dense. For the hinge the derivative is exactly zero beyond the margin: sparse.

**Question 10 (variance without data values).** Show that adding an observation never increases the GP posterior variance (fixed hyperparameters).

> [!CHECKPOINT]
> **Answer 10.** Condition in two steps. After the first $N$ observations the posterior is a GP with some covariance $k_N$. A further noisy observation at $\mathbf x'$ gives, by the one-point formula,
>
> $$k_{N+1}(\mathbf x_*,\mathbf x_*)=k_N(\mathbf x_*,\mathbf x_*)-\frac{k_N(\mathbf x_*,\mathbf x')^2}{k_N(\mathbf x',\mathbf x')+\sigma^2}\le k_N(\mathbf x_*,\mathbf x_*).$$
>
> Equality holds exactly when $\mathbf x_*$ and $\mathbf x'$ are uncorrelated given the old data. The *value* $y'$ does not appear.

**Question 11 (from the prior to the kernel).** Let $f(x)=\sum_{j=1}^Mw_j\phi_j(x)$ with $\phi_j(x)=e^{-(x-c_j)^2/2s^2}$, $w_j\sim\mathcal N(0,\omega^2\Delta)$ and centres on a grid of spacing $\Delta$ over the whole real line. Find the covariance for $\Delta\to0$. What does it teach about "infinitely many basis functions"?

> [!CHECKPOINT]
> **Answer 11.** $k(x,x')=\omega^2\sum_j\Delta\,\phi_j(x)\phi_j(x')\to\omega^2\int e^{-[(x-c)^2+(x'-c)^2]/2s^2}dc$. Complete the square: $(x-c)^2+(x'-c)^2=2\big(c-\frac{x+x'}2\big)^2+\frac{(x-x')^2}2$. The Gaussian integral over $c$ is $\sqrt\pi\,s$, hence
>
> $$k(x,x')=\sqrt\pi\,s\,\omega^2\,\exp\!\Big(-\frac{(x-x')^2}{2(\sqrt2s)^2}\Big).$$
>
> A squared exponential kernel with $\ell=\sqrt2s$. An RBF network with infinitely many bumps *everywhere* is a GP. Its variance does not depend on $x$: with bumps everywhere, the RVM's flaw disappears.

### Section C — Calculations

**Question 12 (neighbours).** Query $(0,0)$. Data: $(1,1)\,A$, $(2,0)\,B$, $(0,2)\,B$, $(3,0)\,A$. Classify with $K=3$ by majority and with weights $1/d^2$. Then multiply the first coordinate by 3 and repeat with $K=1$.

> [!CHECKPOINT]
> **Answer 12.** $d^2=2,4,4,9$. $K=3$: $A,B,B$, majority $B$. Weighted: $A$ has $\frac12$, $B$ has $\frac14+\frac14=\frac12$: an exact tie! With all four points $A$ gets $\frac12+\frac19$ and wins. After stretching: $(3,1),(6,0),(0,2),(9,0)$ with $d^2=10,36,4,81$. The nearest is now $(0,2)$: $B$, whereas before it was $(1,1)$: $A$. *Units decide.*

**Question 13 (hard margin by hand).** Negative: $(1,0),(0,1)$. Positive: $(3,2),(2,3),(4,4)$. Find $\mathbf w$, $b$ and the street width. Is $\boldsymbol\alpha$ unique?

> [!CHECKPOINT]
> **Answer 13.** By symmetry $\mathbf w\propto(1,1)$. The sums $x_1+x_2$ are $1,1$ against $5,5,8$. So the middle is at $3$, and $w(5-1)=2$ gives $w=\frac12$: $\mathbf w=(\frac12,\frac12)$, $b=-\frac32$. Check: $f=-1,-1,1,1,2.5$ ✓. Width $2/\lVert\mathbf w\rVert=2\sqrt2$.
>
> For optimality we need $\alpha\ge0$ with $\sum\alpha_ny_n\mathbf x_n=\mathbf w$. The pair $(1,0),(3,2)$ with $\alpha=\frac14$ each gives $\frac14(2,2)=\mathbf w$ ✓. So does the pair $(0,1),(2,3)$, and every mixture of the two. $\mathbf w$ is unique, but $\boldsymbol\alpha$ is *not*. In every solution $\sum\alpha_n=\frac12=\lVert\mathbf w\rVert^2$ ✓.

**Question 14 (a kernel SVM in feature space; after Murphy, Ex. 14.1).** Two training points: $x=0$ with $y=-1$ and $x=\sqrt2$ with $y=+1$. Use $\boldsymbol\phi(x)=(1,\sqrt2x,x^2)$. Find $\mathbf w$, $w_0$, the margin and $f(x)$.

> [!CHECKPOINT]
> **Answer 14.** $\boldsymbol\phi_1=(1,0,0)$, $\boldsymbol\phi_2=(1,2,2)$. With two points $\mathbf w$ is parallel to their difference $(0,2,2)$, whose length is $2\sqrt2$. The margin on each side is half of it, $\sqrt2$, so $\lVert\mathbf w\rVert=1/\sqrt2$ and $\mathbf w=(0,\frac12,\frac12)$. From $f(0)=w_0=-1$: $w_0=-1$. Check: $f(\sqrt2)=\frac12\cdot2+\frac12\cdot2-1=1$ ✓. So $f(x)=\frac{x}{\sqrt2}+\frac{x^2}2-1$. (The boundary: $x^2+\sqrt2x-2=0$, $x=\frac{-\sqrt2+\sqrt{10}}2=0.874$, and a second one at $x=-2.288$.)

**Question 15 (a small GP).** $x=(0,2)$, $y=(1,-1)$, $k=e^{-(x-x')^2/2}$, $\sigma^2=\frac14$. Compute mean and variance of $f$ at $x_*=0,\,1,\,5$, and the log evidence.

> [!CHECKPOINT]
> **Answer 15.** $k(0,2)=e^{-2}=0.1353$. $\mathbf K_y=\begin{pmatrix}1.25&0.1353\\0.1353&1.25\end{pmatrix}$, determinant $1.5442$. By antisymmetry $\mathbf a=a(1,-1)$ with $a=\frac1{1.25-0.1353}=0.8971$.
>
> $x_*=0$: $\mathbf k_*=(1,\,0.1353)$, mean $0.8971\cdot0.8647=0.776$, variance $0.199$. $x_*=1$: $\mathbf k_*=(0.6065,\,0.6065)$, mean $0$, variance $1-\frac{2\cdot0.3679}{1.3853}=0.469$. $x_*=5$: mean $-0.010$, variance $1.000$.
>
> Evidence: $-\frac12\cdot2\cdot0.8971-\frac12\ln1.5442-\ln2\pi=-0.897-0.217-1.838=-2.952$.

**Question 16 (bandwidth by leave-one-out).** Data $0,1,3$ and Gaussian kernels. The leave-one-out log likelihood is $-14.75$ for $h=0.5$, $-7.54$ for $h=1$ and $-6.40$ for $h=2$. Verify the value for $h=1$. Which point dominates for $h=0.5$, and why?

> [!CHECKPOINT]
> **Answer 16.** With $\mathcal N(1)=0.2420$, $\mathcal N(2)=0.0540$, $\mathcal N(3)=0.0044$: $\hat p_{-1}(0)=\frac12(0.2420+0.0044)=0.1232$; $\hat p_{-2}(1)=\frac12(0.2420+0.0540)=0.1480$; $\hat p_{-3}(3)=\frac12(0.0044+0.0540)=0.0292$. The logs are $-2.094-1.911-3.533=-7.54$ ✓. For $h=0.5$ the lonely point $3$ is four bandwidths away from its nearest neighbour, has density $0.00013$ and contributes $-8.9$ of the $-14.75$. Leave-one-out fears *isolated* points and can therefore oversmooth when there are outliers.

### Section D — Judgement

**Question 17 (choose the tool).** Which method first, and why? (a) 200 expensive experiments with 4 parameters, find good settings. (b) 5 million documents, 100,000 words, 2 classes. (c) 3000 molecules as graphs, with an activity value. (d) 60,000 images of faces, "find the most similar". (e) 100,000 rows, 30 mixed columns, calibrated probabilities required.

> [!CHECKPOINT]
> **Answer 17.** (a) GP regression: small $N$, noise, and its variance tells where to measure next (Bayesian optimization). (b) A *linear* SVM or logistic regression in the primal; a kernel matrix is out of the question and unnecessary in so many dimensions. (c) A graph kernel with an SVR or a GP. (d) Nearest neighbours in the space of a *learned* representation with an approximate index; raw pixels are a poor metric. (e) Not from this Part: boosted trees (Part 4) with calibration, or regularized logistic regression as a baseline; a sparse GP is conceivable.

**Question 18 (diagnosis).** A colleague trains an RBF-SVM on raw data with columns *income* (0–200,000) and *age* (18–90), $\gamma=1$, $C=1$. Training accuracy 100%, test accuracy equal to the majority class, and every training point is a support vector. Explain the mechanism and give the remedy in order.

> [!CHECKPOINT]
> **Answer 18.** With $\gamma=1$ two people whose incomes differ by 10 have a similarity of $e^{-100}\approx0$. So $\mathbf K\approx\mathbf I$: nobody resembles anybody. For balanced classes the dual separates into independent problems with $\alpha_n=\min(1,C)$, so all are support vectors and all training points are fitted. (With unbalanced classes the multipliers differ, the picture does not.) For a new point all kernel values vanish and $f(\mathbf x)=b$: a constant, so everybody gets the same label, that of the majority. *Remedy:* (1) standardize, with the statistics of the training set only; (2) start with $\gamma\approx1/D$ or the median heuristic; (3) tune $C$ and $\gamma$ together on a logarithmic grid by cross-validation; (4) compare with a linear model and check the fraction of support vectors.

### Scoring yourself

| Correct (of 18) | Meaning |
|---|---|
| 16–18 | You own Part 3. Go on. |
| 12–15 | Solid. Repeat the derivations you missed, on paper. |
| 8–11 | Read again: Step 3 of P3.3, P3.4 and P3.7. |
| below 8 | Start with the prerequisites: KKT (P1.6), Gaussian conditioning (P1.7), ridge regression (P2.2). |

Independent of the score: if you cannot do questions 6 and 7 without help, the Part is not finished.

---

## Where we go next

In Part 2 the model was a list of weights. In this Part it was the data themselves, seen through a kernel. In both cases one thing was missing: you could not *read* the model. "Because $\alpha_{17}=0.83$" is not an explanation for a patient.

**Part 4** takes a third road. It asks the input a series of simple questions: *Is the temperature above 38? Is the cough dry?* The answers lead to a leaf, and the path is the explanation. Trees choose their relevant features by themselves, do not care about units, and are, alone, rather poor predictors. Then something remarkable happens. If we let many of them vote, they become one of the strongest methods that exist for tables. How a committee of mediocre members can be excellent is a question about bias and variance, and that you already understand.

*Until now we asked: whom do you resemble? From now on we ask: which questions should I put to you?*
