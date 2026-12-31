# Part 5 — Unsupervised Learning, Clustering, EM and Latent Variable Models

*Unified from Bishop (§2.3.9, Ch. 9, Ch. 12, §14.5), Murphy (Ch. 11, 12, §13.8, §14.4, §15.5, Ch. 25, §27.1–27.6), Goodfellow–Bengio–Courville (§2.12, §5.8, §12.5.1, Ch. 13, §19.2–19.3) and Mitchell (§6.12).*

---

## Before we begin

Until now a teacher stood next to the data. Every $\mathbf x_n$ came with a $y_n$, and learning meant agreeing with $y_n$.

Now the teacher leaves the room. You receive a pile of photographs, a pile of documents, a table of measurements. No labels. **What could it even mean to learn something?**

The answer of this Part fits in one sentence: *the data look complicated because something simple was not written down.* The photographs show three kinds of digit, but nobody recorded which. The thousand pixels move because one hand moved. The two microphones hear one conversation. We call the missing quantity a **latent variable** $\mathbf z$, we invent it, and we ask the data to tell us what it was.

> [!INTUITION]
> A detective finds footprints. The footprints are $\mathbf x$. The walker is $\mathbf z$. Nobody saw the walker, yet two questions have good answers:
>
> 1. *Given a theory of how people walk, who made this print?* That is **inference**: compute $p(\mathbf z\mid\mathbf x,\boldsymbol\theta)$.
> 2. *Given guesses about who made which print, what is a better theory of walking?* That is **learning**: improve $\boldsymbol\theta$.
>
> Each question is easy if the other is answered. So alternate. That is the EM algorithm, and it is the spine of this Part.

**What I assume.** KL divergence, entropy and Jensen's inequality (P1.4); the spectral theorem, the SVD and matrix derivatives (P1.5); Lagrange multipliers (P1.6); maximum likelihood, MAP and Gaussian conditioning (P1.7); the exponential family (P1.8); evidence and BIC (P1.9). From Part 2: least squares and ridge (P2.1–P2.2), softmax regression and IRLS (P2.6), the lasso and its proximal algorithm (P2.11). Kernels (Part 3) help in P5.8.

**What you should be able to do at the end** (the exit test from the syllabus):

1. Prove that one EM iteration cannot decrease the log-likelihood.
2. Obtain $K$-means as the $\sigma^2\to0$ limit of EM on spherical Gaussians.

### The map of the territory

Three questions place every model of this Part. Is the latent variable a *choice* (discrete) or a *position* (continuous)? Is the map from $\mathbf z$ to $\mathbf x$ linear? Is the latent variable Gaussian?

```mermaid
flowchart TD
    ROOT["<b>Latent variable model</b><br/>p(x) = sum or integral over z of p(z) p(x given z)"]
    ROOT --> DISC["<b>Discrete z</b><br/>which one?"]
    ROOT --> CONT["<b>Continuous z</b><br/>where?"]

    DISC --> D1["<b>One label per object</b><br/>K-means, GMM, Bernoulli mixture<br/>P5.1 to P5.3"]
    DISC --> D2["<b>Label depends on an input</b><br/>mixture of experts P5.4"]
    DISC --> D3["<b>Many labels per object</b><br/>LDA, block models P5.9"]
    DISC --> D4["<b>Unbounded number of labels</b><br/>Dirichlet process P5.10"]

    CONT --> LIN["<b>Linear map</b><br/>x = Wz + mean + noise"]
    CONT --> NON["<b>Nonlinear map</b>"]
    LIN --> LG["<b>Gaussian z</b><br/>PCA, PPCA, FA, CCA, PMF<br/>P5.5, P5.6, P5.9"]
    LIN --> LNG["<b>Non-Gaussian z</b><br/>ICA, sparse coding P5.7<br/>NMF P5.9"]
    NON --> NG["<b>Kernels and graphs</b><br/>kernel PCA, GPLVM,<br/>Isomap, LLE P5.8"]
    NON --> NN["<b>Neural decoders</b><br/>autoencoder, VAE Part 11"]
    D3 -. "topics are a<br/>factorization too" .-> LNG

    classDef root fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef disc fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef gauss fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef non fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class ROOT,CONT,LIN root
    class DISC,D1,D2,D3,D4 disc
    class LG gauss
    class LNG,NON,NG,NN non
```

| Module | Question it answers |
|---|---|
| **P5.1** Clustering | How do I group things when nobody tells me the groups? |
| **P5.2** Mixture models | Can a group be a probability distribution, and membership a degree? |
| **P5.3** The EM algorithm | How do I maximize a likelihood when some variables are missing? |
| **P5.4** Conditional mixtures | What if different regions of the input obey different laws? |
| **P5.5** PCA | Which few directions carry the data? |
| **P5.6** PPCA, FA and paired data | What is the probability model behind PCA, and what do two views share? |
| **P5.7** ICA, SFA, sparse coding | What if the hidden causes are independent, slow or rare? |
| **P5.8** Nonlinear reduction | What if the data lie on a curved sheet? |
| **P5.9** Discrete and relational data | What about words, networks and film ratings? |
| **P5.10** Dirichlet processes | Must I choose the number of clusters at all? |

### Notation, and a phrasebook for this Part

Examples are rows of $\mathbf X\in\mathbb R^{N\times D}$; $\bar{\mathbf x}$ is the sample mean and $\mathbf S=\frac1N\sum_n(\mathbf x_n-\bar{\mathbf x})(\mathbf x_n-\bar{\mathbf x})^\top$ the data covariance. $K$ counts clusters or topics, $L$ counts continuous latent dimensions.

| Idea | This guide | Bishop | Murphy | Goodfellow et al. | Mitchell |
|---|---|---|---|---|---|
| latent variable | $\mathbf z_n$ | $\mathbf z_n$ (1-of-$K$ or real) | $z_i$, $\mathbf z_i$ | $\boldsymbol h$ | $z_{ij}$, "hidden" |
| responsibility | $\gamma_{nk}=\gamma(z_{nk})$ | $\gamma(z_{nk})$ | $r_{ik}$ | — | $E[z_{ij}]$ |
| latent dimension | $L$ | $M$ | $L$ | $l$ or $n$ | — |
| loading, decoder | $\mathbf W$ ($D\times L$) | $\mathbf W$ | $\mathbf W$ | $\boldsymbol W$, $\boldsymbol D$ | — |
| principal axis | $\mathbf u_j$, eigenvalue $\lambda_j$ | $\mathbf u_j$ | $\mathbf v_j$, $\mathbf w_j$ | column of $\boldsymbol D$ | — |
| lower bound | $\mathcal L(q,\boldsymbol\theta)$ | $\mathcal L(q,\boldsymbol\theta)$ | $Q(\boldsymbol\theta,\mathbf q)$ | $\mathcal L(\boldsymbol v,\boldsymbol\theta,q)$, ELBO | $Q(h'\mid h)$ |
| topic $k$ over words | $\boldsymbol\phi_k\sim\mathrm{Dir}(\beta)$ | — | $\mathbf b_k\sim\mathrm{Dir}(\gamma)$ | — | — |

> [!PITFALL]
> **Five symbols do double duty in this subject.**
>
> - "LDA" is *linear discriminant analysis* in P2.5 and *latent Dirichlet allocation* here.
> - $\mathbf W$ is a similarity matrix in spectral clustering and a loading matrix from P5.6 on.
> - $\mathbf L$ (bold) is a graph Laplacian, $\mathcal L$ (script) the lower bound, $L$ (plain) a latent dimension.
> - $Q$ in Bishop and Mitchell is the expected complete-data log-likelihood, *without* the entropy of $q$. The bound $\mathcal L$ includes it.
> - "GEM" is *generalized EM* in P5.3 and the *Griffiths–Engen–McCloskey* distribution in P5.10.

---

## P5.1 — Clustering

### Step 1 — Intuition

Tip a box of mixed screws onto a table. Your hands sort them before your mind has named the types. You did two things: you decided what *similar* means (length? thread? head?), and you kept a pile coherent while keeping piles apart.

A clustering algorithm does the same two things, and **the first matters more than the second**. A red car, a red truck, a grey car and a grey truck have two perfect clusterings, by colour and by type. No algorithm can tell you which one you wanted. Goodfellow puts it bluntly: the clustering problem is ill-posed. The data do not contain the question.

> [!INTUITION]
> Classification asks "is it right?". Clustering can only ask "is it useful?". Your choice of features and of distance *is* the supervision, given in advance and in disguise.

### Step 2 — Visual mental model

Four families, four pictures of what a cluster is:

| Family | A cluster is… | Natural shape | Input it needs |
|---|---|---|---|
| **Centres** ($K$-means, $K$-medoids) | the points nearest to a flag | round, similar size | vectors, or distances |
| **Trees** (hierarchical) | a branch cut at some height | depends on the linkage | pairwise distances |
| **Graphs** (spectral) | a crowd with many inner friendships and few outer ones | any connected shape | pairwise similarities |
| **Densities** (mixtures, P5.2) | one bump of a probability density | ellipses, or any chosen family | vectors |

For $K$-means picture $K$ flags on a map. Draw the line of equal distance between each two flags: the plane falls into convex cells (the **Voronoi tessellation**). Every point pays the squared distance to its flag. Then each flag walks to the middle of its cell, the borders move, and it all starts again. Because the cells are always convex, two rings, one inside the other, are beyond the reach of $K$-means for ever.

### Step 3 — Full development

#### Dissimilarity: the decision that comes first

For real features the default is $d(\mathbf x,\mathbf x')=\sum_j(x_j-x_j')^2$. It is dominated by the features with the largest variance, so **standardize** unless the units are shared and meaningful. The other everyday choices:

| Data | Dissimilarity | Remark |
|---|---|---|
| real, outliers | $\sum_j\lvert x_j-x_j'\rvert$ (city block) | grows linearly, so an outlier shouts less |
| curves, expression profiles | $1-\mathrm{corr}(\mathbf x,\mathbf x')$ | ignores level and scale |
| ordinal | replace rank $r\in\{1,\dots,R\}$ by $r/R$, then use a real distance | assumes equal steps |
| categorical | $\sum_j\mathbb I(x_j\ne x_j')$ (Hamming) | reweight if one feature has many values |
| sets, sparse binary | $1-\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}$ (Jaccard) | joint absences do not count as similarity |

Correlation is not a separate world. If each $\mathbf x$ is standardized *along its own features* to $\bar x=0$ and $\sum_jx_j^2=D$, then $\lVert\mathbf x-\mathbf x'\rVert^2=D+D-2\sum_jx_jx_j'=2D\big(1-\mathrm{corr}(\mathbf x,\mathbf x')\big)$. Clustering by correlation *is* Euclidean clustering of standardized profiles.

A dissimilarity need not be a metric. If you need an embedding or a kernel, though, check the triangle inequality, or positive definiteness.

#### $K$-means as coordinate descent

Let $r_{nk}\in\{0,1\}$ with $\sum_kr_{nk}=1$ say which cluster owns point $n$. The **distortion** is

$$J(\mathbf r,\boldsymbol\mu)=\sum_{n=1}^N\sum_{k=1}^Kr_{nk}\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2 .$$

We minimize over two blocks of variables, one block at a time.

**Assignment step ($\boldsymbol\mu$ fixed).** $J$ is a sum over $n$ of separate terms, and term $n$ is smallest when all its weight sits on the nearest centre:

$$r_{nk}=\begin{cases}1&k=\arg\min_j\lVert\mathbf x_n-\boldsymbol\mu_j\rVert^2\\0&\text{otherwise.}\end{cases}$$

**Update step ($\mathbf r$ fixed).** $J$ is a convex quadratic in each $\boldsymbol\mu_k$. Set the gradient to zero: $-2\sum_nr_{nk}(\mathbf x_n-\boldsymbol\mu_k)=\mathbf 0$, hence

$$\boldsymbol\mu_k=\frac{\sum_nr_{nk}\mathbf x_n}{\sum_nr_{nk}} ,$$

the mean of the members. Hence the name.

> [!MATH]
> **Theorem (finite convergence).** With a fixed rule for ties and no empty cluster, $K$-means stops after finitely many iterations.
>
> *Proof.* Each half-step minimizes $J$ over one block with the other fixed, so $J$ never increases. There are at most $K^N$ assignments. For each assignment the optimal centres are unique, so after an update step $J$ is a function of the assignment alone. If the assignment changes and $J$ strictly falls, no earlier assignment can return. If $J$ does not fall, then no point has a strictly closer centre; the tie rule keeps the assignment, and the algorithm stops. A strictly decreasing sequence on a finite set is finite. ∎

The end point is only a **local** optimum. Take the corners of a $4\times1$ rectangle, $(0,0),(0,1),(4,0),(4,1)$. Started from the centres $(2,0)$ and $(2,1)$, the algorithm pairs top with top and bottom with bottom. Every point is already nearest to its own centre, and it stops with $J=16$. The right answer, left against right, has $J=1$. Finding the global optimum is NP-hard in general.

**Worked example, on paper.** Data $1,2,3,8,9,13$; $K=2$; start at $\mu=(1,2)$.

| Step | Clusters | Centres | $J$ after the step |
|---|---|---|---|
| assign | $\{1\},\{2,3,8,9,13\}$ | $1,\;2$ | $207$ |
| update | the same | $1,\;7$ | $82$ |
| assign | $\{1,2,3\},\{8,9,13\}$ | $1,\;7$ | $46$ |
| update | the same | $2,\;10$ | $16$ |
| assign | no change | $2,\;10$ | $16$, stop |

The total sum of squares around $\bar x=6$ is $112$, so two centres explain $1-\frac{16}{112}=86\%$ of the variation. $J$ fell in *every half-step*. When your own code shows a rise, you have a bug, not bad luck.

Two consequences will return. **(i)** An identity: $\frac12\sum_{n,m\in k}\lVert\mathbf x_n-\mathbf x_m\rVert^2=N_k\sum_{n\in k}\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2$. Compactness around a centre and compactness between pairs are the same thing. **(ii)** An online version: for each arriving point move only the winner, $\boldsymbol\mu_k\leftarrow\boldsymbol\mu_k+\eta_n(\mathbf x_n-\boldsymbol\mu_k)$. With $\eta_n=1/N_k$ this is the exact running mean of the points assigned so far.

#### Seeding: $K$-means++

Bad starts cause bad optima, so choose starts that are spread out, but not greedily, because the farthest point is often an outlier. **$K$-means++** draws the first centre uniformly and each further centre from the data with probability

$$p(\mathbf x_n)=\frac{D(\mathbf x_n)^2}{\sum_mD(\mathbf x_m)^2},\qquad D(\mathbf x)=\text{distance to the nearest centre chosen so far.}$$

In the example, if the first centre is $2$, the squared distances are $1,0,1,36,49,121$ with sum $208$. The second centre lands in the right-hand group with probability $206/208=99\%$. In expectation the seeding alone already satisfies $\mathbb E[J]\le8(\ln K+2)\,J_{\text{opt}}$. Lloyd's iterations then only improve it.

#### Vector quantization: clustering as compression

Send the index of the nearest centre instead of the point itself. The centres form the **codebook**, and $J/N$ is the mean squared error of the code. An RGB image of $240\times180=43\,200$ pixels needs $24\times43\,200=1\,036\,800$ bits. With $K$ palette colours we need $24K$ bits for the palette and $\lceil\log_2K\rceil$ bits per pixel:

| $K$ | bits | share of the original |
|---|---|---|
| $2$ | $48+43\,200=43\,248$ | $4.2\%$ |
| $3$ | $72+86\,400=86\,472$ | $8.3\%$ |
| $10$ | $240+172\,800=173\,040$ | $16.7\%$ |

This treats every pixel as an independent draw. Real image coders do far better, because neighbouring pixels agree. Quantizing small *patches* already uses some of that.

#### $K$-medoids: centres that must be data points

Replace the squared distance by any dissimilarity, and the mean may have no meaning (what is the mean of two DNA strings?). Require each centre to be an example:

$$m_k=\arg\min_{n\in k}\sum_{m\in k}d(\mathbf x_n,\mathbf x_m).$$

Only the matrix of distances is needed, the prototypes are real cases you can show to a doctor, and outliers have limited influence. The price is $O(N_k^2)$ for each update instead of $O(N_kD)$. With $d(\mathbf x,\mathbf x')=k(\mathbf x,\mathbf x)-2k(\mathbf x,\mathbf x')+k(\mathbf x',\mathbf x')$ you obtain a kernelized version (Part 3).

#### How good is a clustering?

**With reference labels.** Put clusters in rows and classes in columns. My running example has 17 objects:

| | class × | class ○ | class ◇ | size |
|---|---|---|---|---|
| cluster 1 | **5** | 1 | 0 | 6 |
| cluster 2 | 1 | **4** | 1 | 6 |
| cluster 3 | 2 | 0 | **3** | 5 |
| size | 8 | 5 | 4 | 17 |

*Purity* gives each cluster its majority class: $\frac{5+4+3}{17}=0.71$. It is cheap and easily fooled, because singleton clusters have purity 1.

The *Rand index* judges **pairs** of objects. Out of $\binom{17}2=136$ pairs:

- together in both: $TP=\binom52+\binom42+\binom32+\binom22=10+6+3+1=20$;
- together in the clustering: $\binom62+\binom62+\binom52=40$, so $FP=20$;
- together in the reference: $\binom82+\binom52+\binom42=44$, so $FN=24$;
- the rest: $TN=72$.

$R=\frac{TP+TN}{136}=\frac{92}{136}=0.68$. It sounds respectable. But random labels with the same sizes would already give many agreements. The **adjusted Rand index** subtracts chance, $\mathrm{ARI}=\frac{\text{index}-\text{expected}}{\text{max}-\text{expected}}$, computed on $TP$ with expected value $\frac{40\cdot44}{136}=12.94$ and maximum $\frac{40+44}2=42$: $\frac{20-12.94}{42-12.94}=0.24$. That is the honest number.

*Normalized mutual information* uses P1.4: treat a random object's cluster $U$ and class $V$ as random variables, and

$$\mathrm{NMI}=\frac{\mathbb I(U;V)}{\frac12[\mathbb H(U)+\mathbb H(V)]}=\frac{0.392}{\frac12(1.095+1.055)}=0.36 .$$

The denominator punishes splitting into tiny clusters, which mutual information alone would reward.

**Without labels.** For object $n$ let $a_n$ be its mean distance to its own cluster and $b_n$ its mean distance to the nearest *other* cluster. The **silhouette** is

$$s_n=\frac{b_n-a_n}{\max(a_n,b_n)}\in[-1,1].$$

Near $1$: well inside. Near $0$: on the border. Negative: probably in the wrong cluster. In the six-point example, $x=1$ has $a=\frac{1+2}2=1.5$ and $b=\frac{7+8+12}3=9$, so $s=0.83$. The average is $0.70$ for $K=2$, and $0.65$ if we split off the point $13$ (a singleton gets $s=0$ by convention). The silhouette votes for $K=2$. Remember that it rewards round, separated clusters; it will reject a perfect clustering of two rings.

#### Hierarchical clustering

Why commit to one $K$? **Agglomerative** clustering starts with $N$ singletons and repeatedly merges the two closest clusters. The merge heights draw a binary tree, the **dendrogram**. Cut it at any height and read off a clustering. Everything depends on what "distance between two *sets*" means:

| Linkage | $d(A,B)$ | Character |
|---|---|---|
| single | $\min_{a\in A,b\in B}d(a,b)$ | finds any connected shape, but **chains** through a few bridging points |
| complete | $\max_{a\in A,b\in B}d(a,b)$ | compact clusters of small diameter; may split large natural groups |
| average | $\frac1{\lvert A\rvert\lvert B\rvert}\sum_{a,b}d(a,b)$ | a compromise; changes if you transform $d$ monotonically |
| Ward | increase of $J$ caused by the merge | the hierarchical cousin of $K$-means |

For Ward let me derive the formula. Merge $A$ and $B$, with means $\boldsymbol\mu_A,\boldsymbol\mu_B$, into a set with mean $\boldsymbol\mu$. By the parallel-axis theorem, the points of $A$ now pay an extra $N_A\lVert\boldsymbol\mu_A-\boldsymbol\mu\rVert^2$, with $\boldsymbol\mu_A-\boldsymbol\mu=\frac{N_B}{N_A+N_B}(\boldsymbol\mu_A-\boldsymbol\mu_B)$, and likewise for $B$. Together:

$$\Delta J=\frac{N_AN_B^2+N_BN_A^2}{(N_A+N_B)^2}\lVert\boldsymbol\mu_A-\boldsymbol\mu_B\rVert^2=\frac{N_AN_B}{N_A+N_B}\lVert\boldsymbol\mu_A-\boldsymbol\mu_B\rVert^2 .$$

**Same data, different trees.** Take $0,2,5,7,11$. All linkages first join $\{0,2\}$ and $\{5,7\}$ at height $2$. Then they disagree:

| Linkage | $\{0,2\}$ with $\{5,7\}$ | $\{5,7\}$ with $\{11\}$ | Two clusters |
|---|---|---|---|
| single | $\min=3$ | $\min=4$ | $\{0,2,5,7\}$, $\{11\}$ |
| complete | $\max=7$ | $\max=6$ | $\{0,2\}$, $\{5,7,11\}$ |
| average | $5$ | $5$ | a tie: the order of your rows decides |
| Ward $\Delta J$ | $\frac{2\cdot2}4\cdot25=25$ | $\frac{2\cdot1}3\cdot25=16.7$ | $\{0,2\}$, $\{5,7,11\}$ |

Single linkage builds exactly the edges of the minimum spanning tree of the points, in order of length. That gives $O(N^2)$ time. The general algorithm costs $O(N^3)$ naively and $O(N^2\log N)$ with priority queues. Single and complete linkage use only the *order* of the distances, so a monotone transformation of $d$ does not change the tree. Average and Ward linkage do not have this property.

**Divisive** clustering goes top-down: split everything in two, and recurse. A set of $N$ has $2^{N-1}-1$ possible bipartitions, so we need heuristics: *bisecting $K$-means* (split the worst cluster with $K=2$), or removing the longest edge of the minimum spanning tree, which reproduces single linkage from above. Top-down decisions see the whole data first, and if you need only a few big clusters you may stop early.

**Bayesian hierarchical clustering.** A dendrogram always looks convincing, even on pure noise. Heller and Ghahramani replaced the distance by a hypothesis test. When subtrees $i$ and $j$ are candidates for a merge into $k$, let $\mathcal H_k$ say that all data below $k$ come from *one* component:

$$p(\mathcal D_k\mid\mathcal H_k)=\int\prod_{n\in\mathcal D_k}p(\mathbf x_n\mid\boldsymbol\theta)\,p(\boldsymbol\theta)\,d\boldsymbol\theta,\qquad p(\mathcal D_k\mid T_k)=\pi_kp(\mathcal D_k\mid\mathcal H_k)+(1-\pi_k)p(\mathcal D_i\mid T_i)p(\mathcal D_j\mid T_j).$$

Merge the pair with the largest posterior $r_k=\pi_kp(\mathcal D_k\mid\mathcal H_k)/p(\mathcal D_k\mid T_k)$, and **cut where $r_k\lt0.5$**: there the data prefer to stay apart. The prior follows from a Dirichlet process (P5.10): $d_k=\alpha\Gamma(N_k)+d_id_j$ and $\pi_k=\alpha\Gamma(N_k)/d_k$, with $d=\alpha$, $\pi=1$ at the leaves. The tree then sums over exponentially many partitions, and its evidence is a lower bound on that of the Dirichlet process mixture.

#### Spectral clustering: cut the graph

Forget positions. Keep only a weighted graph with similarities $W_{ij}=W_{ji}\ge0$: for example $W_{ij}=e^{-\lVert\mathbf x_i-\mathbf x_j\rVert^2/2\sigma^2}$, sparsified by keeping the $k$ nearest neighbours of each node. Let $d_i=\sum_jW_{ij}$, $\mathbf D=\operatorname{diag}(d_i)$, $\operatorname{vol}(A)=\sum_{i\in A}d_i$, and

$$\operatorname{cut}(A,B)=\sum_{i\in A,\,j\in B}W_{ij}.$$

Minimizing the cut alone snips off a single lonely node. So we ask for balance:

$$\operatorname{RatioCut}=\sum_k\frac{\operatorname{cut}(A_k,\bar A_k)}{\lvert A_k\rvert},\qquad\operatorname{Ncut}=\sum_k\frac{\operatorname{cut}(A_k,\bar A_k)}{\operatorname{vol}(A_k)} .$$

Both are NP-hard. The key that unlocks a relaxation is the **graph Laplacian** $\mathbf L=\mathbf D-\mathbf W$.

> [!MATH]
> **The one identity to remember.** For every vector $\mathbf f\in\mathbb R^N$, one number per node,
>
> $$\mathbf f^\top\mathbf L\mathbf f=\sum_id_if_i^2-\sum_{i,j}W_{ij}f_if_j=\tfrac12\Big(\sum_{i,j}W_{ij}f_i^2-2\sum_{i,j}W_{ij}f_if_j+\sum_{i,j}W_{ij}f_j^2\Big)=\frac12\sum_{i,j}W_{ij}(f_i-f_j)^2 .$$
>
> So $\mathbf f^\top\mathbf L\mathbf f$ measures how much $\mathbf f$ varies *across strong edges*. Therefore $\mathbf L\succeq0$, and $\mathbf L\mathbf 1=\mathbf 0$.

**Zero eigenvalues count the connected components.** If $\mathbf L\mathbf f=\mathbf 0$, then $\frac12\sum W_{ij}(f_i-f_j)^2=0$, so $f_i=f_j$ along every edge, and hence $\mathbf f$ is constant on each connected component. The null space is spanned by the indicator vectors of the components. If the graph has exactly $K$ pieces, the bottom $K$ eigenvectors *are* the clustering. Real graphs have weak bridges between the pieces, the zeros become small positive numbers, and the eigenvectors become slightly blurred indicators. That is the whole method.

**The Shi–Malik relaxation, derived.** Take two clusters $A,B$ and encode them by

$$f_i=\sqrt{\operatorname{vol}B/\operatorname{vol}A}\;\;(i\in A),\qquad f_i=-\sqrt{\operatorname{vol}A/\operatorname{vol}B}\;\;(i\in B).$$

Compute three things. First, $\sum_id_if_i=\sqrt{\operatorname{vol}A\operatorname{vol}B}-\sqrt{\operatorname{vol}A\operatorname{vol}B}=0$, so $\mathbf f\perp\mathbf D\mathbf 1$. Second, $\mathbf f^\top\mathbf D\mathbf f=\operatorname{vol}B+\operatorname{vol}A=\operatorname{vol}V$. Third, only edges between $A$ and $B$ contribute to the identity above:

$$\mathbf f^\top\mathbf L\mathbf f=\operatorname{cut}(A,B)\Big(\sqrt{\tfrac{\operatorname{vol}B}{\operatorname{vol}A}}+\sqrt{\tfrac{\operatorname{vol}A}{\operatorname{vol}B}}\Big)^2=\operatorname{cut}(A,B)\frac{(\operatorname{vol}V)^2}{\operatorname{vol}A\operatorname{vol}B}=\operatorname{vol}V\cdot\operatorname{Ncut}(A,B).$$

Divide the third by the second:

$$\boxed{\;\min_{A,B}\operatorname{Ncut}(A,B)=\min_{\mathbf f\text{ of the two-valued form}}\frac{\mathbf f^\top\mathbf L\mathbf f}{\mathbf f^\top\mathbf D\mathbf f}\quad\text{subject to }\mathbf f^\top\mathbf D\mathbf 1=0\;}$$

So far this is exact and just as hard. Now **relax**: let $\mathbf f$ be any real vector. A generalized Rayleigh quotient is minimized by the generalized eigenvector $\mathbf L\mathbf f=\lambda\mathbf D\mathbf f$ with the smallest eigenvalue. The constraint excludes $\mathbf f=\mathbf 1$, $\lambda=0$, so we take the **second** smallest: the *Fiedler vector*. Threshold it to get the two clusters. Relaxing can only lower a minimum, so $\lambda_2\le\min\operatorname{Ncut}$: you also receive a certificate of how good your cut could possibly be.

The two normalized Laplacians are two costumes of this equation:

$$\mathbf L_{\mathrm{rw}}=\mathbf D^{-1}\mathbf L=\mathbf I-\mathbf D^{-1}\mathbf W,\qquad\mathbf L_{\mathrm{sym}}=\mathbf D^{-1/2}\mathbf L\mathbf D^{-1/2}=\mathbf I-\mathbf D^{-1/2}\mathbf W\mathbf D^{-1/2}.$$

They share their eigenvalues: if $\mathbf L_{\mathrm{rw}}\mathbf f=\lambda\mathbf f$, then $\mathbf g=\mathbf D^{1/2}\mathbf f$ satisfies $\mathbf L_{\mathrm{sym}}\mathbf g=\lambda\mathbf g$. The first is easy to interpret: $\mathbf P=\mathbf D^{-1}\mathbf W$ is the transition matrix of a random walk, and $\operatorname{Ncut}(A,\bar A)=p(\bar A\mid A)+p(A\mid\bar A)$ in its stationary distribution. A good cluster is one where the walker gets trapped. The second is symmetric, which is what a numerical eigensolver wants. The unnormalized $\mathbf L$ with $\lVert\mathbf f\rVert^2$ in the denominator relaxes the ratio cut in the same way.

**Worked example.** Two triangles $\{1,2,3\}$ and $\{4,5,6\}$, all weights $1$, joined by the edge $3$–$4$. Degrees $(2,2,3,3,2,2)$, $\operatorname{vol}=7$ on each side.

| | eigenvalues | second eigenvector |
|---|---|---|
| $\mathbf L$ | $0,\;0.438,\;3,\;3,\;3,\;4.562$ | $(-.46,-.46,-.26,\,.26,\,.46,\,.46)$ |
| $\mathbf L_{\mathrm{rw}}$ | $0,\;0.205,\;1.167,\;1.5,\;1.5,\;1.629$ | $\propto(-1,-1,-.59,\,.59,\,1,\,1)$ |

The signs give the triangles. The bridge nodes 3 and 4 have the smallest absolute values: they are the least certain members. Check the certificate: $\operatorname{Ncut}=\frac17+\frac17=0.286\ge0.205$ ✓. Now weaken the bridge to $0.1$: the second eigenvalue of $\mathbf L$ falls from $0.438$ to $0.064$, and the vector becomes almost a perfect indicator.

**More than two clusters.** Write the clusters as columns $\mathbf h_k=\mathbf 1_{A_k}/\sqrt{\operatorname{vol}A_k}$. Then $\operatorname{Ncut}=\operatorname{tr}(\mathbf H^\top\mathbf L\mathbf H)$ with $\mathbf H^\top\mathbf D\mathbf H=\mathbf I$. Relax: the solution is given by the bottom $K$ eigenvectors. Each node becomes a row of $K$ numbers, and $K$-means on the rows turns them back into labels. With $\mathbf L_{\mathrm{sym}}$ first normalize each row to length one, because its null vectors are $\mathbf D^{1/2}\mathbf 1_{A_k}$ and not the plain indicators. A large gap after the $K$-th eigenvalue suggests that $K$.

#### Affinity propagation: let the points elect their representatives

Give every pair a similarity $s(i,k)$, typically $-\lVert\mathbf x_i-\mathbf x_k\rVert^2$, and every point a *preference* $s(k,k)$ to be a representative. Choose $c_i$, the exemplar of point $i$, to maximize $\sum_is(i,c_i)$ subject to consistency: whoever is chosen as an exemplar must choose itself. Max-sum message passing (P6.4) leads to two kinds of message:

$$r(i,k)\leftarrow s(i,k)-\max_{k'\ne k}\{a(i,k')+s(i,k')\},\qquad a(i,k)\leftarrow\min\Big\{0,\;r(k,k)+\sum_{i'\notin\{i,k\}}\max\{0,r(i',k)\}\Big\},$$

with $a(k,k)\leftarrow\sum_{i'\ne k}\max\{0,r(i',k)\}$. The **responsibility** $r(i,k)$ says "how much I prefer you to my best alternative". The **availability** $a(i,k)$ says "how much support I already have". Mix each new message with the old one (damping of about one half) to prevent oscillation. You never set $K$; the preference controls it. A common choice is the median similarity. The price is $O(N^2)$ per iteration, or $O(\lvert E\rvert)$ on a sparse graph.

#### Biclustering and multi-view clustering

In a matrix of genes by conditions, or users by films, rows *and* columns have types. **Biclustering** gives each row a label $r_i$ and each column a label $c_j$:

$$p(\mathbf X\mid\mathbf r,\mathbf c,\boldsymbol\theta)=\prod_{i,j}p(x_{ij}\mid\theta_{r_i,c_j}).$$

Sort rows and columns by label, and a checkerboard appears. Alternate as in $K$-means: with $\mathbf c$ fixed, reassign rows; with $\mathbf r$ fixed, reassign columns. The stochastic block model of P5.9 is this idea on a square matrix.

A single row partition for all columns can be wrong. Sort animals by *body* features and the bat stands with the mouse; sort them by *way of moving* and it stands with the bird. **Multi-view clustering** (crosscat) first partitions the *columns* into views, and then gives each view its own partition of the rows:

$$p(\mathbf X\mid\mathbf c,\{\mathbf r_v\},\boldsymbol\theta)=\prod_{i,j}p\big(x_{ij}\mid\theta_{j,\,r_{i,c_j}}\big),\qquad c_j=\text{view of column }j.$$

That is one principled answer to the red cars and grey trucks: keep both clusterings.

### Step 4 — Algorithmic recipe

**$K$-means:** (1) standardize; (2) seed with $K$-means++; (3) alternate nearest-centre and mean until the labels stop changing; (4) repeat from about 10 seeds and keep the smallest $J$. Cost $O(NKD)$ per iteration.

**Normalized spectral clustering:** (1) similarity graph; (2) $\mathbf L_{\mathrm{sym}}$; (3) bottom $K$ eigenvectors, as columns of $\mathbf U$; (4) normalize the rows; (5) $K$-means on the rows. Cost $O(N^3)$ dense, or a few Lanczos iterations on a sparse graph.

```python
import numpy as np

def sqdist(A, B):
    return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1) - 2*A @ B.T, 0)

def kmeans(X, K, rng, restarts=10):
    best = (np.inf, None, None)
    for _ in range(restarts):
        M = X[[rng.integers(len(X))]]                      # k-means++ seeding
        while len(M) < K:
            d = sqdist(X, M).min(1)
            M = np.vstack([M, X[rng.choice(len(X), p=d/d.sum())]])
        old = np.inf
        while True:
            D = sqdist(X, M); r = D.argmin(1)              # assignment step
            J = D[np.arange(len(X)), r].sum()
            assert J <= old + 1e-9                         # the theorem, as a test
            if J >= old - 1e-12: break
            old = J
            M = np.array([X[r == k].mean(0) if (r == k).any() else M[k]
                          for k in range(K)])              # update step
        if J < best[0]: best = (J, r, M)
    return best

def spectral(X, K, sigma, rng):
    W = np.exp(-sqdist(X, X)/(2*sigma**2)); np.fill_diagonal(W, 0)
    s = 1/np.sqrt(W.sum(1))
    Lsym = np.eye(len(X)) - s[:, None]*W*s
    lam, U = np.linalg.eigh(Lsym)                          # ascending eigenvalues
    U = U[:, :K]; U /= np.linalg.norm(U, axis=1, keepdims=True)
    return kmeans(U, K, rng)[1], lam[:4]

rng = np.random.default_rng(0)
t = rng.uniform(0, 2*np.pi, 400); y = np.repeat([0, 1], 200)
X = np.c_[np.cos(t), np.sin(t)]*np.where(y, 3.0, 1.0)[:, None] + rng.normal(0, .1, (400, 2))
agree = lambda r: max((r == y).mean(), (r != y).mean())
r_sp, lam = spectral(X, 2, 0.3, rng)
print("k-means :", agree(kmeans(X, 2, rng)[1]))
print("spectral:", agree(r_sp), "smallest eigenvalues", lam.round(4) + 0.0)
```

```text
k-means : 0.52
spectral: 1.0 smallest eigenvalues [0.     0.     0.0019 0.0026]
```

$K$-means scores a coin flip on the two rings. The graph sees two chains of neighbours and separates them perfectly: two eigenvalues are numerically zero, then comes the gap.

### Step 5 — Cross-book synthesis

| Aspect | Bishop §9.1 | Murphy §11.4.2, §25.1, 25.4–25.7 | Goodfellow §5.8.2 | Mine |
|---|---|---|---|---|
| $K$-means | **distortion, both steps, compression** | as hard EM and vector quantization | as a one-hot representation | the finite-convergence proof in full |
| Evaluation | — | **purity, Rand, NMI** | the ill-posedness argument | adds ARI and the silhouette |
| Hierarchies | — | **linkages, divisive, Bayesian** | — | Ward derived; one data set through all linkages |
| Spectral | — | Laplacians and their null space | — | the Shi–Malik relaxation derived, with its lower bound |

> [!TEACHER NOTE]
> **Three books, three questions.** Bishop asks what $K$-means *minimizes*, and it becomes the doorway to EM. Murphy asks which clustering you should *trust*, and it becomes a chapter. Goodfellow asks what a cluster label *represents*. A one-hot code says "red truck" in one word; a **distributed** code says "red" and "truck" separately, so $n$ binary features tell $2^n$ things apart where $n$ clusters tell apart $n$. That remark is the seed of deep learning (Part 7).

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **$K$-means always answers.** It will report $K$ tidy clusters in uniform noise. Compare $J$ with its value on shuffled columns, look at the stability across subsamples, and look at the clusters themselves.

And one about distance.

> [!PITFALL]
> **"Choose $K$ where the test error is smallest" fails for $K$-means.** More centres tile the space more finely, so the distortion on held-out data keeps falling too. A probabilistic model has a proper held-out likelihood with a real minimum (P5.3). For $K$-means use a knee, the silhouette or the gap statistic.

Check yourself.

> [!CHECKPOINT]
>
> 1. Why is the boundary between two $K$-means clusters always a hyperplane? *(Set $\lVert\mathbf x-\boldsymbol\mu_1\rVert^2=\lVert\mathbf x-\boldsymbol\mu_2\rVert^2$: the quadratic terms cancel.)*
> 2. A graph Laplacian has eigenvalues $0,0,0,0.4,\dots$ What do you know? *(Three connected components.)*
> 3. You replace every distance by its square. Which linkages give the same tree? *(Single and complete.)*

---
## P5.2 — Mixture Models

### Step 1 — Intuition

Measure the height of every person in a school, teachers and first-graders together. The histogram has two humps, and no single Gaussian fits. But the story is simple: *first* somebody is a child or an adult, *then* a height is drawn from the bell curve of that group. You recorded the height and forgot the group.

A **mixture model** is that story in symbols. It improves on $K$-means in three ways. Membership comes in degrees. Groups may have their own size, shape and orientation. And the model is a density, so it can compute the probability of new data, handle missing values and be compared with other models.

> [!INTUITION]
> $K$-means asks "which cluster?". A mixture asks "how strongly would each cluster *claim* this point?" For a height of 1.45 m, the honest answer is "probably a child, perhaps a small adult", not a coin that has already landed.

### Step 2 — Visual mental model

Draw the generative story as a graph with one arrow, inside a plate that repeats it $N$ times:

$$\boldsymbol\pi\longrightarrow z_n\longrightarrow\mathbf x_n\longleftarrow\{\boldsymbol\theta_k\},\qquad n=1,\dots,N .$$

Imagine paint. Component 1 is red, component 2 green, component 3 blue. Before you know the labels every point is a *mixed* colour, with proportions given by its responsibilities. Points deep inside a group are pure. Points between two groups are purple. Learning makes the picture less muddy, but an honest model keeps some purple. You will see exactly this picture in P5.3.

### Step 3 — Full development

#### The latent variable view

Let $\mathbf z\in\{0,1\}^K$ be a one-hot vector with $p(z_k=1)=\pi_k$, $\pi_k\ge0$, $\sum_k\pi_k=1$. In compact form

$$p(\mathbf z)=\prod_k\pi_k^{z_k},\qquad p(\mathbf x\mid\mathbf z)=\prod_kp(\mathbf x\mid\boldsymbol\theta_k)^{z_k}.$$

Sum over the $K$ possible values of $\mathbf z$:

$$p(\mathbf x)=\sum_{\mathbf z}p(\mathbf z)p(\mathbf x\mid\mathbf z)=\sum_{k=1}^K\pi_kp(\mathbf x\mid\boldsymbol\theta_k).$$

It looks as if we gained nothing: we wrote a sum as a sum. What we gained is a **joint** distribution $p(\mathbf x,\mathbf z)$, a *product* whose logarithm is simple. All of EM lives on this difference.

The **Gaussian mixture model** (GMM) has $p(\mathbf x\mid\boldsymbol\theta_k)=\mathcal N(\mathbf x\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)$. With enough components it approximates any continuous density as closely as you like.

#### Responsibilities

By Bayes' rule, the posterior probability that component $k$ generated $\mathbf x_n$ is

$$\boxed{\;\gamma(z_{nk})\equiv p(z_{nk}=1\mid\mathbf x_n)=\frac{\pi_kp(\mathbf x_n\mid\boldsymbol\theta_k)}{\sum_{j}\pi_jp(\mathbf x_n\mid\boldsymbol\theta_j)}\;}$$

$\pi_k$ is the prior claim of component $k$, and $\gamma(z_{nk})$ is its claim after seeing $\mathbf x_n$. Compare P2.5: this is exactly a generative classifier. The only difference is that there the labels of the training data were known. With a shared covariance the responsibilities are a softmax of linear functions of $\mathbf x$; with separate covariances, of quadratic functions.

**Worked example.** $\boldsymbol\pi=(0.7,0.3)$, means $0$ and $3$, both variances $1$. For $x=2$:

$$0.7\,\mathcal N(2\mid0,1)=0.7\times0.0540=0.0378,\qquad0.3\,\mathcal N(2\mid3,1)=0.3\times0.2420=0.0726 .$$

So $\boldsymbol\gamma=(0.34,0.66)$. For $x=1$ it is $(0.91,0.09)$. Exactly at the midpoint $x=1.5$ the likelihoods are equal, and the responsibilities are the prior, $(0.7,0.3)$. The point of indifference has moved to $x=1.5+\frac13\ln\frac{0.7}{0.3}=1.78$: the rarer component needs more evidence.

In code always work with logarithms: $\ln\gamma_{nk}=a_{nk}-\operatorname{logsumexp}_ja_{nj}$ with $a_{nk}=\ln\pi_k+\ln p(\mathbf x_n\mid\boldsymbol\theta_k)$. In 64 dimensions the raw densities underflow (P1.5).

#### Why the direct attack is awkward

The log-likelihood is

$$\ln p(\mathbf X\mid\boldsymbol\pi,\boldsymbol\theta)=\sum_{n=1}^N\ln\Big\{\sum_{k=1}^K\pi_kp(\mathbf x_n\mid\boldsymbol\theta_k)\Big\}.$$

The logarithm stops in front of the inner sum and cannot reach the exponential. Differentiate anyway. For any parameter of component $k$,

$$\nabla_{\boldsymbol\theta_k}\ln p(\mathbf X)=\sum_n\frac{\pi_k\nabla p(\mathbf x_n\mid\boldsymbol\theta_k)}{\sum_j\pi_jp(\mathbf x_n\mid\boldsymbol\theta_j)}=\sum_n\gamma(z_{nk})\,\nabla_{\boldsymbol\theta_k}\ln p(\mathbf x_n\mid\boldsymbol\theta_k),$$

because $\nabla p=p\nabla\ln p$. Read this aloud: *the gradient for component $k$ is the ordinary gradient of a single model, with every point weighted by its responsibility.* For a Gaussian mean, setting it to zero gives

$$\boldsymbol\mu_k=\frac1{N_k}\sum_n\gamma(z_{nk})\mathbf x_n,\qquad N_k=\sum_n\gamma(z_{nk}).$$

This is **not** a solution, since $\gamma$ depends on $\boldsymbol\mu$. It is a consistency condition. But it suggests an algorithm: compute $\gamma$, then $\boldsymbol\mu$, then $\gamma$ again… P5.3 proves that this naive idea is safe.

#### Mixtures of Bernoullis: clusters of binary images

A binary image is $\mathbf x\in\{0,1\}^D$. One product of Bernoullis, $\prod_i\mu_i^{x_i}(1-\mu_i)^{1-x_i}$, treats pixels as independent. That is hopeless for digits, where the pixels of one stroke switch on together. Now mix $K$ of them:

$$p(\mathbf x)=\sum_k\pi_k\prod_{i=1}^D\mu_{ki}^{x_i}(1-\mu_{ki})^{1-x_i}.$$

*Within* a component the pixels are independent. *Across* the mixture they are not. With $\boldsymbol\Sigma_k=\operatorname{diag}\{\mu_{ki}(1-\mu_{ki})\}$ and $\mathbb E[\mathbf x\mathbf x^\top\mid k]=\boldsymbol\Sigma_k+\boldsymbol\mu_k\boldsymbol\mu_k^\top$,

$$\mathbb E[\mathbf x]=\sum_k\pi_k\boldsymbol\mu_k,\qquad\operatorname{cov}[\mathbf x]=\sum_k\pi_k\big\{\boldsymbol\Sigma_k+\boldsymbol\mu_k\boldsymbol\mu_k^\top\big\}-\mathbb E[\mathbf x]\mathbb E[\mathbf x]^\top .$$

The last matrix is not diagonal. **Hidden labels create visible correlations**: that is the deepest reason to use latent variables at all.

**Worked example, three pixels.** $\boldsymbol\pi=(0.6,0.4)$, $\boldsymbol\mu_1=(0.9,0.8,0.1)$, $\boldsymbol\mu_2=(0.2,0.7,0.9)$.

| Image | $\pi_1p_1$ | $\pi_2p_2$ | $\gamma_1$ |
|---|---|---|---|
| $110$ | $0.6\cdot0.9\cdot0.8\cdot0.9=0.3888$ | $0.4\cdot0.2\cdot0.7\cdot0.1=0.0056$ | $0.986$ |
| $011$ | $0.6\cdot0.1\cdot0.8\cdot0.1=0.0048$ | $0.4\cdot0.8\cdot0.7\cdot0.9=0.2016$ | $0.023$ |
| $111$ | $0.0432$ | $0.0504$ | $0.462$ |

And $\operatorname{cov}[x_1,x_3]=0.6\cdot0.9\cdot0.1+0.4\cdot0.2\cdot0.9-0.62\cdot0.42=-0.134$. Pixels 1 and 3 avoid each other, although no component contains any interaction.

Given responsibilities, the best parameters are again weighted averages (derived in P5.3):

$$\pi_k=\frac{N_k}N,\qquad\boldsymbol\mu_k=\frac1{N_k}\sum_n\gamma(z_{nk})\mathbf x_n .$$

So $\boldsymbol\mu_k$ is a *grey-scale average image* of the points claimed by $k$. Look at the output of Step 4: three legible digits, discovered without a label. With 10 components on real handwritten digits you do **not** get the digits 0 to 9. Some digits appear twice, in different slants, and some are missing. The model finds writing styles that have high probability, not the categories you had in mind.

For features with $V$ values use one categorical distribution per feature (a mixture of *multinoullis*): $\mu_{kiv}=\frac1{N_k}\sum_n\gamma(z_{nk})\mathbb I(x_{ni}=v)$. With Dirichlet pseudo-counts, zeros disappear as in P2.5.

#### Pathology 1: infinite likelihood

Take a GMM with $K\ge2$ and put $\boldsymbol\mu_1=\mathbf x_1$ exactly on a data point, with $\boldsymbol\Sigma_1=\sigma^2\mathbf I$. That point contributes at least

$$\ln\{\pi_1\mathcal N(\mathbf x_1\mid\mathbf x_1,\sigma^2\mathbf I)\}=\ln\pi_1-\tfrac D2\ln(2\pi\sigma^2)\;\longrightarrow\;+\infty\quad(\sigma\to0).$$

All other points are covered by component 2, which keeps their contributions finite. So the likelihood is **unbounded**, and the "maximum likelihood estimate" does not exist. A single Gaussian is safe: if it collapses on one point, the *other* points get density zero, exponentially fast, and the product goes to zero.

Numerically, take data $-1,0,0.5,2$. One component sits on $0.5$; the other has the sample mean and variance; $\pi=\frac12$ each.

| $\sigma$ | $1$ | $0.1$ | $10^{-2}$ | $10^{-4}$ | $10^{-8}$ |
|---|---|---|---|---|---|
| $\ln p(\mathbf X)$ | $-6.01$ | $-6.29$ | $-4.07$ | $0.53$ | $9.74$ |

Notice the first step: the likelihood first gets *worse*. Between the sensible solution and the abyss there is a hill, which is why EM often works in spite of all this. After the hill every factor of 10 adds $\ln10=2.3$, for ever.

Cures: a MAP estimate with an inverse-Wishart prior (below), a floor on the variances, a shared covariance, or restarting a collapsing component. For *discrete* data the likelihood is bounded, because probabilities are at most 1. A mixture of Bernoullis has no infinite spikes, but it can still set $\mu_{ki}=0$ and declare unseen images impossible.

#### Pathology 2: label switching

Exchange the names of components 1 and 2, and nothing observable changes. Every solution has $K!$ equivalent copies, for $K=10$ that is $3\,628\,800$. The parameters are **unidentifiable**. For maximum likelihood it does not matter which copy you find. For Bayesian sampling it matters a lot: *averaging* $\boldsymbol\mu_1$ over posterior samples averages over names, and in the limit all components have the same mean. Report only quantities that do not depend on names: the density, or the probability that points $n$ and $m$ share a cluster.

The posterior is multimodal for a second reason as well: truly different clusterings may fit almost equally well. So the exact optimum is out of reach (NP-hard in general), and all of us use local search with restarts.

#### MAP estimation repairs the first pathology

Use $\boldsymbol\pi\sim\mathrm{Dir}(\boldsymbol\alpha)$ and an inverse-Wishart prior on $\boldsymbol\Sigma_k$ with scale $\mathbf S_0$ and $\nu_0$ degrees of freedom (with a flat prior on the means, as the limit of the normal–inverse-Wishart). With the weighted scatter matrix $\mathbf S_k=\sum_n\gamma_{nk}(\mathbf x_n-\boldsymbol\mu_k)(\mathbf x_n-\boldsymbol\mu_k)^\top$, the updates become

$$\hat\pi_k=\frac{N_k+\alpha_k-1}{N+\sum_j\alpha_j-K},\qquad\hat{\boldsymbol\Sigma}_k=\frac{\mathbf S_0+\mathbf S_k}{\nu_0+N_k+D+2} .$$

As $\mathbf S_k\to\mathbf 0$ the covariance stops at $\mathbf S_0/(\nu_0+N_k+D+2)$: no singularity. A weak default is $\nu_0=D+2$ and $\mathbf S_0=K^{-1/D}\operatorname{diag}(s_1^2,\dots,s_D^2)$ with the pooled variances $s_j^2$. In high dimension this is not a luxury. With $N_k\lt D$ the ML covariance is singular from the start.

### Step 4 — Algorithmic recipe

For a mixture of Bernoullis: (1) initialize $\boldsymbol\mu_k$ randomly in $(0.25,0.75)$, *not all equal*, for identical components stay identical for ever; (2) compute $a_{nk}=\ln\pi_k+\sum_i[x_{ni}\ln\mu_{ki}+(1-x_{ni})\ln(1-\mu_{ki})]$; (3) $\gamma=\operatorname{softmax}(a)$; (4) weighted averages with one pseudo-count; (5) repeat. Cost $O(NKD)$ per iteration.

```python
import numpy as np
from scipy.special import logsumexp
from sklearn.datasets import load_digits              # 8x8 grey images, ships with sklearn

def bernoulli_mixture(X, K, rng, iters=100):
    N, D = X.shape
    pi, mu = np.full(K, 1/K), rng.uniform(.25, .75, (K, D))
    for _ in range(iters):
        logj = np.log(pi) + X @ np.log(mu).T + (1-X) @ np.log(1-mu).T   # ln pi_k p(x|mu_k)
        lse = logsumexp(logj, axis=1, keepdims=True)
        g = np.exp(logj - lse)                                          # responsibilities
        Nk = g.sum(0)
        pi, mu = Nk/N, (g.T @ X + 1)/(Nk[:, None] + 2)                  # one pseudo-count
    return pi, mu, g, lse.sum()

rng = np.random.default_rng(1)
d = load_digits(); keep = np.isin(d.target, [2, 3, 4])
X, y = (d.data[keep] > 7).astype(float), d.target[keep]
pi, mu, g, ll = max((bernoulli_mixture(X, 3, rng) for _ in range(10)), key=lambda s: s[3])
print("mixing weights", pi.round(3), " log-lik per image", round(ll/len(X), 2))
for k in range(3):
    print("component", k, {int(c): int(((g.argmax(1) == k) & (y == c)).sum()) for c in (2, 3, 4)})
one = X.mean(0).clip(1e-3, 1-1e-3)
print("a single product of Bernoullis:", round((X@np.log(one) + (1-X)@np.log(1-one)).mean(), 2))
for row in range(8):                                                    # the three mean images
    print("   ".join("".join(" .:*#"[int(4.99*v)] for v in mu[k].reshape(8, 8)[row]) for k in range(3)))
```

```text
mixing weights [0.398 0.265 0.336]  log-lik per image -19.21
component 0 {2: 36, 3: 181, 4: 0}
component 1 {2: 138, 3: 2, 4: 3}
component 2 {2: 3, 3: 0, 4: 178}
a single product of Bernoullis: -25.12
  :##:       *#:         :#
  #*##      .###         #:
  . **      .:.#.       *#...
   :#.        .#        #.:*:
   .#*        **       *#*##.
    .*.      .#:       :*##*
  ::*#.      ###*:       :#.
  :##*       *##*:       :#
```

A 3, a 2 and a 4 appear out of 541 unlabelled images, and the clusters agree with the hidden labels for 92 % of them. The mixture is worth almost six nats per image more than independent pixels.

### Step 5 — Cross-book synthesis

| Aspect | Bishop §2.3.9, 9.2, 9.3.3 | Murphy §11.2–11.3 | Goodfellow §3.9.6 | Mine |
|---|---|---|---|---|
| Latent view | **$\mathbf z$ one-hot, ancestral sampling** | a table of all latent variable models | GMM as a universal density approximator | hidden labels create visible correlations |
| Singularities | **the argument against one spike** | MAP repair with numbers for $\mathbf S_0,\nu_0$ | — | the hill before the abyss, in numbers |
| Unidentifiability | $K!$ | **$K!$, posterior with several modes, NP-hardness** | weight-space symmetry in networks (§8.2.2) | — |
| Discrete data | **Bernoulli mixture on digits** | multinoullis on MNIST and DNA motifs | — | a run on real digits |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Initialize every component differently.** If $\boldsymbol\theta_1=\dots=\boldsymbol\theta_K$, then $\gamma_{nk}=\pi_k$ for all $n$, and all components receive the same update. EM converges after one step to a single distribution in $K$ copies.

Check yourself.

> [!CHECKPOINT]
>
> 1. At which point do the responsibilities equal the mixing weights? *(Where all components have the same density, for example at the midpoint of two equal spheres.)*
> 2. Can a mixture of two Gaussians have one mode? *(Yes: two equal unit-variance components with means closer than $2\sigma$.)*
> 3. Why does a mixture of Bernoullis have no singularities? *(Each factor is a probability $\le1$, so the likelihood is at most 1.)*

---
## P5.3 — The EM Algorithm in General

### Step 1 — Intuition

Two easy problems are tied together into a hard one. If you knew who belongs to which group, fitting the groups would be counting and averaging. If you knew the groups, assigning people would be Bayes' rule. You know neither.

**Expectation–maximization** (EM) does the obvious thing: guess one, solve for the other, and repeat. The surprise is a theorem. The likelihood of the data you *did* see goes up, or stays, at every round, with no step size and no gradient.

> [!INTUITION]
> You climb a mountain in fog. You cannot see the mountain (the log-likelihood). But at any place you can put up a tent (a lower bound) that touches the ground exactly where you stand and is nowhere above the mountain. You *can* find the highest point of the tent. Walk there. The ground below that point is at least as high as the tent. Put up a new tent. You never go down.

### Step 2 — Visual mental model

The cycle has two moves. One moves $q$ and closes the gap; the other moves $\boldsymbol\theta$ and raises the floor.

```mermaid
flowchart LR
    A["<b>Current parameters θ_old</b><br/>ln p(X given θ_old) = L(q, θ_old) + KL"]
    B["<b>E-step: move q</b><br/>q(Z) = p(Z given X, θ_old)<br/>now KL = 0 and the bound<br/>touches ln p(X given θ_old)"]
    C["<b>M-step: move θ</b><br/>θ_new = argmax over θ of L(q, θ)<br/>the bound rises"]
    D["<b>q is now out of date</b><br/>KL(q, p(Z given X, θ_new)) ≥ 0<br/>so ln p rises at least<br/>as much as the bound"]
    E{"improvement<br/>below tolerance?"}
    F["<b>Stop</b><br/>stationary point of ln p"]
    A --> B --> C --> D --> E
    E -- "no: θ_old ← θ_new" --> A
    E -- "yes" --> F

    classDef state fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef estep fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef mstep fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef stop fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,D,E state
    class B estep
    class C mstep
    class F stop
```

The figure shows the same thing on data. The colours are the responsibilities. At iteration 0 all three components sit in the centre, and everything is muddy. After three rounds the groups have started to separate. After twenty they are found, and one point between the groups keeps its mixed colour: the model is *correctly* undecided.

![Expectation-Maximization Convergence on a 2D Gaussian Mixture Model](figures/fig13_em_gmm_convergence.png)

### Step 3 — Full development

#### Complete and incomplete data

Collect the observed variables in $\mathbf X$, the latent variables in $\mathbf Z$.

- The **complete-data log-likelihood** $\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)$ is what we could maximize if $\mathbf Z$ had been recorded. For mixtures it is

$$\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)=\sum_n\sum_kz_{nk}\{\ln\pi_k+\ln p(\mathbf x_n\mid\boldsymbol\theta_k)\}.$$

- The **incomplete-data log-likelihood** is what we must maximize:

$$\ln p(\mathbf X\mid\boldsymbol\theta)=\ln\sum_{\mathbf Z}p(\mathbf X,\mathbf Z\mid\boldsymbol\theta).$$

In the first the logarithm acts directly on the exponential family, and maximization has a closed form. In the second a sum stands in the way. EM turns the second problem into a sequence of problems of the first kind.

#### The decomposition, by direct algebra

Let $q(\mathbf Z)$ be **any** distribution over the latent variables. The product rule says, for *every* value of $\mathbf Z$,

$$\ln p(\mathbf X\mid\boldsymbol\theta)=\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)-\ln p(\mathbf Z\mid\mathbf X,\boldsymbol\theta).$$

The left side does not contain $\mathbf Z$. Subtract and add $\ln q(\mathbf Z)$, then average both sides under $q$. The left side does not change, because $\sum_{\mathbf Z}q(\mathbf Z)=1$:

$$\boxed{\;\ln p(\mathbf X\mid\boldsymbol\theta)=\underbrace{\sum_{\mathbf Z}q(\mathbf Z)\ln\frac{p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)}{q(\mathbf Z)}}_{\mathcal L(q,\boldsymbol\theta)}\;+\;\underbrace{\sum_{\mathbf Z}q(\mathbf Z)\ln\frac{q(\mathbf Z)}{p(\mathbf Z\mid\mathbf X,\boldsymbol\theta)}}_{D_{\mathrm{KL}}(q\,\Vert\,p(\mathbf Z\mid\mathbf X,\boldsymbol\theta))}\;}$$

This is an *equality*, true for every $q$ and every $\boldsymbol\theta$. Since $D_{\mathrm{KL}}\ge0$ (P1.4), $\mathcal L(q,\boldsymbol\theta)\le\ln p(\mathbf X\mid\boldsymbol\theta)$. That is why $\mathcal L$ is called the **evidence lower bound**, or ELBO.

#### The same bound, by Jensen's inequality

Multiply and divide by $q$, and use that $\ln$ is concave, $\ln\mathbb E[u]\ge\mathbb E[\ln u]$:

$$\ln p(\mathbf X\mid\boldsymbol\theta)=\ln\sum_{\mathbf Z}q(\mathbf Z)\frac{p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)}{q(\mathbf Z)}\;\ge\;\sum_{\mathbf Z}q(\mathbf Z)\ln\frac{p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)}{q(\mathbf Z)}=\mathcal L(q,\boldsymbol\theta).$$

Jensen is an equality exactly when $u$ is constant where $q\gt0$: $p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)/q(\mathbf Z)=c$. Since $q$ sums to one, $c=p(\mathbf X\mid\boldsymbol\theta)$ and $q(\mathbf Z)=p(\mathbf Z\mid\mathbf X,\boldsymbol\theta)$. Jensen is quicker. The algebra tells you more: it names the gap.

**In numbers.** One observation, a binary $z$, with $p(x,z{=}1)=0.03$ and $p(x,z{=}2)=0.01$. So $\ln p(x)=\ln0.04=-3.219$, and the posterior is $(0.75,0.25)$.

| $q$ | $\mathcal L$ | $D_{\mathrm{KL}}$ | sum |
|---|---|---|---|
| $(0.5,0.5)$ | $\frac12\ln\frac{.03}{.5}+\frac12\ln\frac{.01}{.5}=-3.363$ | $0.144$ | $-3.219$ |
| $(0.75,0.25)$ | $-3.219$ | $0$ | $-3.219$ |

#### Two faces of the lower bound

Split the logarithm in $\mathcal L$:

$$\mathcal L(q,\boldsymbol\theta)=\underbrace{\mathbb E_q[\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)]}_{\text{expected complete-data log-likelihood}}+\underbrace{\mathbb H[q]}_{\text{no }\boldsymbol\theta\text{ here}} .$$

With $q(\mathbf Z)=p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{old}})$ the first term is the famous **$Q$ function**

$$Q(\boldsymbol\theta,\boldsymbol\theta^{\text{old}})=\sum_{\mathbf Z}p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{old}})\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta).$$

The entropy does not depend on $\boldsymbol\theta$, so maximizing $\mathcal L$ over $\boldsymbol\theta$ and maximizing $Q$ are the same.

> [!KEY]
> **The EM algorithm.** Choose $\boldsymbol\theta^{\text{old}}$. Repeat:
>
> - **E-step:** $q\leftarrow\arg\max_q\mathcal L(q,\boldsymbol\theta^{\text{old}})$, that is $q(\mathbf Z)=p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{old}})$.
> - **M-step:** $\boldsymbol\theta^{\text{new}}\leftarrow\arg\max_{\boldsymbol\theta}\mathcal L(q,\boldsymbol\theta)$, that is $\arg\max_{\boldsymbol\theta}Q(\boldsymbol\theta,\boldsymbol\theta^{\text{old}})$.
>
> EM is **coordinate ascent** on one function $\mathcal L$ of two arguments.

Why is the posterior the maximizer in the E-step? Because $\ln p(\mathbf X\mid\boldsymbol\theta^{\text{old}})$ does not depend on $q$, and $\mathcal L=\ln p(\mathbf X\mid\boldsymbol\theta^{\text{old}})-D_{\mathrm{KL}}$. The bound is largest where the KL divergence vanishes.

#### The monotonicity theorem (exit test 1)

> [!MATH]
> **Theorem.** $\ln p(\mathbf X\mid\boldsymbol\theta^{\text{new}})\ge\ln p(\mathbf X\mid\boldsymbol\theta^{\text{old}})$.
>
> *Proof.* Let $q(\mathbf Z)=p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{old}})$. Then
>
> $$\ln p(\mathbf X\mid\boldsymbol\theta^{\text{new}})\;\overset{(1)}\ge\;\mathcal L(q,\boldsymbol\theta^{\text{new}})\;\overset{(2)}\ge\;\mathcal L(q,\boldsymbol\theta^{\text{old}})\;\overset{(3)}=\;\ln p(\mathbf X\mid\boldsymbol\theta^{\text{old}}).$$
>
> (1) $\mathcal L$ is a lower bound for every $q$ and every $\boldsymbol\theta$. (2) The M-step maximizes $\mathcal L(q,\cdot)$, so its value is at least the value at $\boldsymbol\theta^{\text{old}}$. (3) The E-step made the KL divergence zero. ∎

The proof tells you more than the theorem does.

- **How much we gain.** Exactly $[\mathcal L(q,\boldsymbol\theta^{\text{new}})-\mathcal L(q,\boldsymbol\theta^{\text{old}})]+D_{\mathrm{KL}}\big(p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{old}})\,\Vert\,p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{new}})\big)$. The second term is a bonus.
- **An improvement is enough.** Step (2) needs only $\mathcal L(q,\boldsymbol\theta^{\text{new}})\ge\mathcal L(q,\boldsymbol\theta^{\text{old}})$, not a maximum. That licence is called *generalized EM*.
- **An exact E-step is essential for (3).** With an approximate $q$ the bound still rises, but the likelihood may fall. That is the world of variational inference (P6.7).

**Where does it stop?** For smooth models the bound is *tangent* to the log-likelihood at $\boldsymbol\theta^{\text{old}}$. Indeed $D_{\mathrm{KL}}(q\Vert p(\mathbf Z\mid\mathbf X,\boldsymbol\theta))\ge0$ has its minimum, zero, at $\boldsymbol\theta^{\text{old}}$, so its gradient vanishes there, and

$$\nabla_{\boldsymbol\theta}\ln p(\mathbf X\mid\boldsymbol\theta)\big\vert_{\boldsymbol\theta^{\text{old}}}=\nabla_{\boldsymbol\theta}\mathcal L(q,\boldsymbol\theta)\big\vert_{\boldsymbol\theta^{\text{old}}}=\nabla_{\boldsymbol\theta}Q(\boldsymbol\theta,\boldsymbol\theta^{\text{old}})\big\vert_{\boldsymbol\theta^{\text{old}}} .$$

A fixed point of EM in the interior is therefore a stationary point of the likelihood: usually a local maximum, sometimes a saddle. This identity (Fisher's identity) also gives you the gradient of *any* latent variable model for free.

**How fast?** Linearly, with a rate given by the *fraction of missing information*. If the posterior is nearly certain, the bound hugs the likelihood, and EM jumps almost like Newton. If the components overlap strongly, the bound is a narrow tent, and EM crawls.

#### EM for Gaussian mixtures, every step

**E-step.** The posterior factorizes over $n$, and $\mathbb E[z_{nk}]=\gamma_{nk}$. So

$$Q=\sum_n\sum_k\gamma_{nk}\Big\{\ln\pi_k-\tfrac D2\ln2\pi-\tfrac12\ln\lvert\boldsymbol\Sigma_k\rvert-\tfrac12(\mathbf x_n-\boldsymbol\mu_k)^\top\boldsymbol\Sigma_k^{-1}(\mathbf x_n-\boldsymbol\mu_k)\Big\}.$$

**M-step, means.** $\nabla_{\boldsymbol\mu_k}Q=\sum_n\gamma_{nk}\boldsymbol\Sigma_k^{-1}(\mathbf x_n-\boldsymbol\mu_k)=\mathbf 0$. Multiply by $\boldsymbol\Sigma_k$:

$$\boldsymbol\mu_k=\frac1{N_k}\sum_n\gamma_{nk}\mathbf x_n,\qquad N_k=\sum_n\gamma_{nk}.$$

**M-step, covariances.** Use $\boldsymbol\Lambda_k=\boldsymbol\Sigma_k^{-1}$ and the scatter $\mathbf S_k=\sum_n\gamma_{nk}(\mathbf x_n-\boldsymbol\mu_k)(\mathbf x_n-\boldsymbol\mu_k)^\top$. The relevant part of $Q$ is $\frac{N_k}2\ln\lvert\boldsymbol\Lambda_k\rvert-\frac12\operatorname{tr}(\boldsymbol\Lambda_k\mathbf S_k)$. With $\partial\ln\lvert\boldsymbol\Lambda\rvert/\partial\boldsymbol\Lambda=\boldsymbol\Lambda^{-1}$ and $\partial\operatorname{tr}(\boldsymbol\Lambda\mathbf S)/\partial\boldsymbol\Lambda=\mathbf S$ (symmetric matrices, P1.5):

$$\frac{N_k}2\boldsymbol\Sigma_k-\frac12\mathbf S_k=\mathbf 0\quad\Longrightarrow\quad\boldsymbol\Sigma_k=\frac1{N_k}\sum_n\gamma_{nk}(\mathbf x_n-\boldsymbol\mu_k)(\mathbf x_n-\boldsymbol\mu_k)^\top .$$

**M-step, mixing weights.** Maximize $\sum_kN_k\ln\pi_k+\lambda(\sum_k\pi_k-1)$: $\frac{N_k}{\pi_k}+\lambda=0$. Multiply by $\pi_k$ and sum over $k$: $\lambda=-N$, hence

$$\pi_k=\frac{N_k}N .$$

Everything is the ordinary maximum likelihood answer with *fractional counts*. The same three lines work for any exponential family: the M-step matches the expected sufficient statistics. For Bernoulli components $\boldsymbol\mu_k=\frac1{N_k}\sum_n\gamma_{nk}\mathbf x_n$, as promised.

**An M-step by hand.** $x=(1,10,20)$, responsibilities for component 1: $(1,0.4,0)$; for component 2: $(0,0.6,1)$. Then $N=(1.4,1.6)$,

$$\boldsymbol\pi=(0.467,0.533),\qquad\mu_1=\frac{1+4}{1.4}=3.57,\qquad\mu_2=\frac{6+20}{1.6}=16.25,\qquad\sigma^2=(16.5,\,23.4).$$

**A whole run by hand.** Data $0,1,5$; $\boldsymbol\pi=(\frac12,\frac12)$ and $\sigma^2=1$ held fixed; start at $\boldsymbol\mu=(0,4)$.

| Iteration | $\boldsymbol\mu$ | $\ln p(\mathbf X)$ | $\gamma_{n1}$ for $x=0,1,5$ |
|---|---|---|---|
| 0 | $(0,\;4)$ | $-5.8178$ | $0.9997,\;0.9820,\;0.0000$ |
| 1 | $(0.4956,\;4.9277)$ | $-5.0883$ | $1.0000,\;0.9995,\;0.0000$ |
| 2 | $(0.5000,\;4.9979)$ | $-5.0858$ | $1.0000,\;0.9996,\;0.0000$ |

**And a disaster by hand.** Same data and start, but let EM learn the variances and weights too. After one step $\boldsymbol\sigma^2=(0.25,\,0.29)$ and $\ln p=-3.66$. After the second step component 2 owns the point $5$ *alone*; its variance is almost exactly zero, and the log-likelihood leaps to $+7.95$ on its way to infinity. EM climbs faithfully. It has just climbed into the singularity of P5.2.

#### $K$-means is EM with the temperature turned to zero (exit test 2)

Take spherical components with one common, *fixed* variance, $\boldsymbol\Sigma_k=\epsilon\mathbf I$. The responsibilities are

$$\gamma_{nk}=\frac{\pi_k\exp\{-\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2/2\epsilon\}}{\sum_j\pi_j\exp\{-\lVert\mathbf x_n-\boldsymbol\mu_j\rVert^2/2\epsilon\}} .$$

Let $j^*$ be the nearest centre of $\mathbf x_n$, assumed unique, and $\Delta_{nj}=\lVert\mathbf x_n-\boldsymbol\mu_j\rVert^2-\lVert\mathbf x_n-\boldsymbol\mu_{j^*}\rVert^2\gt0$ for $j\ne j^*$. Divide numerator and denominator by the term of $j^*$:

$$\gamma_{nj^*}=\frac1{1+\sum_{j\ne j^*}\frac{\pi_j}{\pi_{j^*}}e^{-\Delta_{nj}/2\epsilon}}\;\xrightarrow{\;\epsilon\to0\;}\;1,\qquad\gamma_{nj}\to0\;\;(j\ne j^*).$$

So $\gamma_{nk}\to r_{nk}$: the E-step becomes the *assignment step*. The mixing weights drop out as long as they are positive, for a fixed ratio is no match for an exponential. The M-step for the means, $\boldsymbol\mu_k=\sum_n\gamma_{nk}\mathbf x_n/N_k$, becomes the *update step*. And the objective: multiply $Q$ by $\epsilon$,

$$\epsilon\,Q=-\frac12\sum_n\sum_k\gamma_{nk}\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2+\epsilon\sum_{n,k}\gamma_{nk}\ln\pi_k-\frac{ND}2\epsilon\ln(2\pi\epsilon)\;\longrightarrow\;-\frac12J .$$

Maximizing the expected complete-data log-likelihood becomes minimizing the distortion. $K$-means is EM. $\square$

Watch it happen. Centres $0$ and $4$. The point $2.5$, with equal weights, and the point $2.1$, almost in the middle, with $\boldsymbol\pi=(0.9,0.1)$:

| $\epsilon$ | $4$ | $1$ | $0.25$ | $0.05$ |
|---|---|---|---|---|
| $\gamma_1$ at $x=2.5$, $\boldsymbol\pi=(.5,.5)$ | $0.378$ | $0.119$ | $3\cdot10^{-4}$ | $4\cdot10^{-18}$ |
| $\gamma_1$ at $x=2.1$, $\boldsymbol\pi=(.9,.1)$ | $0.891$ | $0.858$ | $0.645$ | $0.003$ |

In the second row a strong prior first wins against the distance and finally loses. $K$-means therefore carries hidden assumptions: round clusters, equal spread, no notion of size, no doubt. Keeping full covariances but hard assignments gives *elliptical $K$-means*. Choosing $q(\mathbf Z)$ as a point mass at the mode, for any model, is called **hard EM** or Viterbi training. It optimizes $\max_{\mathbf Z}p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)$, not the likelihood, and its parameter estimates are biased even with infinite data.

#### EM for MAP, and EM as a general tool

With a prior, use $\ln p(\boldsymbol\theta\mid\mathbf X)=\mathcal L(q,\boldsymbol\theta)+D_{\mathrm{KL}}+\ln p(\boldsymbol\theta)-\ln p(\mathbf X)$. The E-step does not change. The M-step maximizes $Q+\ln p(\boldsymbol\theta)$. That is where the regularized updates of P5.2 come from.

The latent variables need not be labels. Inventing them can be a trick:

- **Student-$t$ noise.** A Student distribution is a Gaussian whose precision was multiplied by a random $z\sim\mathrm{Gam}(\frac\nu2,\frac\nu2)$. The E-step gives $\mathbb E[z_n]=\frac{\nu+D}{\nu+\delta_n}$ with the squared Mahalanobis distance $\delta_n$; the M-step is weighted least squares. That was the robust regression of P2.2. A mixture of Student distributions replaces a GMM when there are outliers.
- **Bayesian linear regression.** Treat $\mathbf w$ as latent. The E-step gives $\mathcal N(\mathbf m_N,\mathbf S_N)$; the M-step gives $\alpha=M/(\mathbf m_N^\top\mathbf m_N+\operatorname{tr}\mathbf S_N)$. This maximizes the evidence of P2.3, with guaranteed ascent.
- **Mitchell's version** (§6.12). $K$ Gaussians with equal weights and one *known* variance; estimate only the means. He calls it the "$k$-means" problem, but his algorithm is **soft EM**: $\mathbb E[z_{nk}]$ is a fraction. It is a perfect first exercise.

#### EM for missing data

Now the oldest use. Some entries of the data matrix are empty. *Why* they are empty decides everything. Let $\mathbf m$ be the pattern of missingness:

| Name | Condition | Example | May we ignore the mechanism? |
|---|---|---|---|
| **MCAR**, completely at random | $p(\mathbf m\mid\mathbf x)=p(\mathbf m)$ | a test tube breaks | yes; even deleting rows is unbiased, only wasteful |
| **MAR**, at random | $p(\mathbf m\mid\mathbf x)=p(\mathbf m\mid\mathbf x_{\text{obs}})$ | blood pressure is recorded only for old patients, and age is known | yes *for likelihood methods*; deleting rows is biased |
| **MNAR**, not at random | depends on the missing value itself | the rich do not state their income | no: you must model $p(\mathbf m\mid\mathbf x)$ |

Under MAR, with separate parameters for the two parts, $\int p(\mathbf x\mid\boldsymbol\theta)p(\mathbf m\mid\mathbf x_{\text{obs}},\boldsymbol\psi)\,d\mathbf x_{\text{mis}}=p(\mathbf m\mid\mathbf x_{\text{obs}},\boldsymbol\psi)\,p(\mathbf x_{\text{obs}}\mid\boldsymbol\theta)$. The first factor does not contain $\boldsymbol\theta$. So maximize the likelihood of what you saw, and treat the holes as latent variables.

For a multivariate Gaussian, let $v$ and $h$ be the visible and hidden parts of row $n$ (they differ from row to row). **E-step**, by Gaussian conditioning (P1.7):

$$\mathbf m_n=\boldsymbol\mu_h+\boldsymbol\Sigma_{hv}\boldsymbol\Sigma_{vv}^{-1}(\mathbf x_{nv}-\boldsymbol\mu_v),\qquad\mathbf V_n=\boldsymbol\Sigma_{hh}-\boldsymbol\Sigma_{hv}\boldsymbol\Sigma_{vv}^{-1}\boldsymbol\Sigma_{vh}.$$

**M-step.** Fill the holes with $\mathbf m_n$ to obtain $\hat{\mathbf x}_n$, and let $\hat{\mathbf V}_n$ be $\mathbf V_n$ padded with zeros at the visible places:

$$\boldsymbol\mu=\frac1N\sum_n\hat{\mathbf x}_n,\qquad\boldsymbol\Sigma=\frac1N\sum_n\big\{(\hat{\mathbf x}_n-\boldsymbol\mu)(\hat{\mathbf x}_n-\boldsymbol\mu)^\top+\hat{\mathbf V}_n\big\}.$$

The term $\hat{\mathbf V}_n$ is the whole point. $\mathbb E[x^2]=\mathbb E[x]^2+\operatorname{var}[x]$. EM does **not** "fill in the blanks and carry on": it fills in the *sufficient statistics*, including the uncertainty about the blanks. A test: two correlated Gaussians, $\rho=0.8$, and $x_2$ hidden whenever $x_1\gt0$.

```python
import numpy as np
rng = np.random.default_rng(0); N = 500
X = rng.multivariate_normal([0, 0], [[1, .8], [.8, 1]], N)
miss = X[:, 0] > 0                                    # x2 is hidden whenever x1 > 0: MAR
Y = X.copy(); Y[miss, 1] = np.nan

def em(Y, miss, add_variance, iters=300):
    m = np.nanmean(Y, 0); S = np.diag(np.nanvar(Y, 0))
    for _ in range(iters):
        b = S[1, 0]/S[0, 0]; v = S[1, 1] - b*S[0, 1]  # regression of x2 on x1, and its variance
        Z = Y.copy(); Z[miss, 1] = m[1] + b*(Y[miss, 0] - m[0])         # E[x2 | x1]
        m = Z.mean(0); S = (Z - m).T @ (Z - m)/len(Y)
        if add_variance: S[1, 1] += miss.mean()*v     # E[x2^2] = mean^2 + variance
    return m, S
naive = np.where(np.isnan(Y), np.nanmean(Y, 0), Y)
rows = {"complete data (never available)": (X.mean(0), np.cov(X.T, bias=True)),
        "fill in the column mean": (naive.mean(0), np.cov(naive.T, bias=True)),
        "EM without the variance term": em(Y, miss, False), "EM": em(Y, miss, True)}
for name, (m, S) in rows.items():
    print(f"{name:32s} mean {m[1]:6.2f}  variance {S[1,1]:.2f}  covariance {S[0,1]:.2f}")
```

```text
complete data (never available)  mean   0.08  variance 0.96  covariance 0.78
fill in the column mean          mean  -0.62  variance 0.23  covariance 0.11
EM without the variance term     mean   0.11  variance 0.81  covariance 0.81
EM                               mean   0.11  variance 0.99  covariance 0.81
```

Filling in the mean ruins everything. Leaving out the variance term gives the right line and too much confidence. EM recovers the truth, although more than half of the column is gone and the visible part is a badly biased sample.

#### Variants

| Variant | What changes | When |
|---|---|---|
| **Generalized EM** (GEM) | M-step only *increases* $\mathcal L$, for example by a gradient step | no closed-form M-step (P5.4) |
| **ECM** | M-step in blocks: maximize over $\boldsymbol\theta_1$, then $\boldsymbol\theta_2$, … | parameters are coupled |
| **Incremental EM** | update $q$ for *one* example, then the M-step at once | large $N$; still coordinate ascent on $\mathcal L$, so still monotone in $\mathcal L$ |
| **Online (stepwise) EM** | blend statistics: $\mathbf s\leftarrow(1-\eta_t)\mathbf s+\eta_t\mathbf s_{\text{batch}}$, $\eta_t=(t+2)^{-\kappa}$, $\kappa\in(0.5,1]$ | streams; needs no memory of the past |
| **Annealed EM** | $q\propto p(\mathbf Z\mid\mathbf X,\boldsymbol\theta)^{1/T}$, $T\downarrow1$ | bad local optima |
| **Variational EM** | $q$ restricted to a tractable family | exact posterior impossible (P6.7) |
| **Monte Carlo EM** | expectations by sampling | the same (P6.9) |

For incremental EM on a GMM, when the responsibility of point $m$ changes, $N_k$ and $\boldsymbol\mu_k$ can be corrected in $O(D)$:

$$N_k^{\text{new}}=N_k+\gamma_{mk}^{\text{new}}-\gamma_{mk}^{\text{old}},\qquad\boldsymbol\mu_k^{\text{new}}=\boldsymbol\mu_k+\frac{\gamma_{mk}^{\text{new}}-\gamma_{mk}^{\text{old}}}{N_k^{\text{new}}}(\mathbf x_m-\boldsymbol\mu_k).$$

EM belongs to a larger family, the **minorize–maximize** (MM) algorithms: find any function that touches the objective at the present point and lies below it elsewhere, and maximize that. The IRLS bounds of P2.6 and the multiplicative updates of P5.9 are relatives.

#### How many components?

The training likelihood of nested models cannot choose $K$: more components never fit worse. Count the free parameters of a full-covariance GMM,

$$P(K)=(K-1)+KD+K\frac{D(D+1)}2,$$

and use one of the following.

- **BIC** $=-2\ln p(\mathbf X\mid\hat{\boldsymbol\theta})+P\ln N$, smallest is best. It approximates the evidence (P2.7). The Laplace argument behind it needs a regular maximum, and mixtures are singular where components coincide or vanish. In practice it still works well.
- **AIC** $=-2\ln p(\mathbf X\mid\hat{\boldsymbol\theta})+2P$. It aims at prediction and is more generous.
- **Held-out likelihood**, or cross-validation. It needs the fewest assumptions. Unlike the distortion of $K$-means it has a real optimum: superfluous components become narrow, and narrow components are punished by new data.
- **Bayesian answers**: a sparse Dirichlet prior in variational Bayes, which empties superfluous components (P6.7), or no fixed $K$ at all (P5.10).

### Step 4 — Algorithmic recipe

1. Initialize from $K$-means, or from random data points with the pooled covariance.
2. **E:** $a_{nk}=\ln\pi_k+\ln\mathcal N(\mathbf x_n\mid\boldsymbol\mu_k,\boldsymbol\Sigma_k)$ by Cholesky; $\gamma=\operatorname{softmax}(a)$; the log-likelihood is $\sum_n\operatorname{logsumexp}_ka_{nk}$ and costs nothing extra.
3. **M:** $N_k,\boldsymbol\mu_k,\boldsymbol\Sigma_k,\pi_k$, with a floor or a prior on $\boldsymbol\Sigma_k$.
4. **Assert that the log-likelihood did not fall.** This is the best unit test in machine learning.
5. Stop at a small relative improvement. Restart several times; keep the best.

Cost per iteration: $O(NKD^2+KD^3)$, or $O(NKD)$ with diagonal covariances.

```python
import numpy as np
from scipy.special import logsumexp
from scipy.stats import multivariate_normal as mvn

def log_joint(X, pi, mu, S):
    return np.stack([np.log(pi[k]) + mvn.logpdf(X, mu[k], S[k]) for k in range(len(pi))], 1)

def em_gmm(X, K, rng, iters=200, tol=1e-8, floor=1e-6):
    N, D = X.shape
    pi, mu = np.full(K, 1/K), X[rng.choice(N, K, replace=False)]
    S = np.array([np.cov(X.T, bias=True)]*K); trace = []
    for _ in range(iters):
        lj = log_joint(X, pi, mu, S)
        lse = logsumexp(lj, axis=1, keepdims=True)
        trace.append(lse.sum())
        g = np.exp(lj - lse)                                  # E-step
        Nk = g.sum(0); pi = Nk/N; mu = (g.T @ X)/Nk[:, None]  # M-step
        for k in range(K):
            Z = X - mu[k]
            S[k] = (g[:, k, None]*Z).T @ Z/Nk[k] + floor*np.eye(D)
        if len(trace) > 1 and trace[-1] - trace[-2] < tol*abs(trace[-1]): break
    return pi, mu, S, g, np.array(trace)

rng = np.random.default_rng(3)
true = np.array([[-2, -1.2], [.2, 1.8], [2.2, -.8]])
X = np.vstack([rng.normal(m, .7, (150, 2)) for m in true])
Xt = np.vstack([rng.normal(m, .7, (150, 2)) for m in true])   # held-out set
print(" K   log-lik      BIC   held-out")
for K in range(1, 7):
    pi, mu, S, g, tr = max((em_gmm(X, K, rng) for _ in range(8)), key=lambda s: s[4][-1])
    assert (np.diff(tr) > -1e-6).all()                        # monotone, as proved
    p = (K-1) + 2*K + 3*K
    print(f"{K:2d} {tr[-1]:9.1f} {-2*tr[-1] + p*np.log(len(X)):8.1f}",
          f"{logsumexp(log_joint(Xt, pi, mu, S), axis=1).sum():9.1f}")
    if K == 3:
        lj = log_joint(X, pi, mu, S); g = np.exp(lj - logsumexp(lj, axis=1, keepdims=True))
        q = rng.dirichlet(np.ones(3), len(X))                 # ANY q splits ln p(X) the same way
        L, KL = (q*(lj - np.log(q))).sum(), (q*(np.log(q) - np.log(g))).sum()
        print(f"    random q: bound {L:.1f} + KL {KL:.1f} = {L+KL:.1f}")
```

```text
 K   log-lik      BIC   held-out
 1   -1748.6   3527.8   -1726.6
 2   -1533.6   3134.4   -1511.9
 3   -1425.5   2954.9   -1436.3
    random q: bound -5843.3 + KL 4417.8 = -1425.5
 4   -1420.7   2981.8   -1442.1
 5   -1409.6   2996.3   -1447.9
 6   -1406.3   3026.4   -1450.6
```

The training likelihood rises for ever. BIC has its minimum at $K=3$, and the held-out likelihood its maximum: the truth. The line in the middle shows the decomposition with a *random* $q$. The bound is terrible, the KL divergence is huge, and their sum is the log-likelihood.

### Step 5 — Cross-book synthesis

| Aspect | Bishop §9.3–9.4 | Murphy §11.4–11.6 | Goodfellow §19.2–19.3 | Mitchell §6.12 |
|---|---|---|---|---|
| Entry | GMM first, theory later | **the catalogue: GMM, Student, probit, missing data** | the ELBO first, EM as a remark | an instance-by-instance story |
| Theory | **the decomposition, coordinate ascent** | $Q$ plus entropy, tangency | $q$ stays fixed while $\boldsymbol\theta$ takes one large step | $Q(h'\mid h)$ and a statement of convergence |
| Limits | $\epsilon\to0$ | hard EM; vector quantization | MAP inference as a Dirac $q$; for continuous $\mathbf z$ that bound is infinitely loose | — |
| Variants | GEM, incremental | **online, annealed, ECM, MM** | learned inference (P11) | — |

> [!TEACHER NOTE]
> **Bishop's decomposition is the one to keep.** Murphy gives you more algorithms, Mitchell a gentler start. But only the picture "$\ln p$ = bound + KL" survives into Part 6 (variational inference: $q$ restricted) and Part 11 (the variational autoencoder: $q$ computed by a neural network, both steps by gradient). Learn it once, use it four times.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Monotone does not mean successful.** EM guarantees *not worse*. It does not promise a global optimum, nor a finite one (singularities), nor speed. And the thing that rises is the *training* likelihood.

And one about bookkeeping.

> [!PITFALL]
> **Compute $\gamma$ once, then update all parameters with the same $\gamma$.** The new $\boldsymbol\mu_k$ goes into the formula for $\boldsymbol\Sigma_k$. The new $\boldsymbol\mu_k$ must *not* go back into $\gamma$ before $\boldsymbol\Sigma_k$ and $\pi_k$ are done. That would be another algorithm (a legitimate multi-cycle ECM if you do it on purpose).

Check yourself.

> [!CHECKPOINT]
>
> 1. Where in the proof is the *exact* posterior used? *(Only at the equality (3).)*
> 2. EM runs on data without any latent uncertainty: $\gamma\in\{0,1\}$ and stays so. How many iterations? *(One M-step: the bound equals the likelihood along the way.)*
> 3. Your log-likelihood falls by $10^{-3}$ in iteration 7. What do you do? *(Look for a bug, or for a covariance floor that is not part of the objective.)*

---
## P5.4 — Conditional Mixtures and Mixtures of Experts

### Step 1 — Intuition

One doctor for every illness is a mediocre doctor. A hospital has a *receptionist* who looks at you for ten seconds and sends you to a specialist. The specialists stay simple, because each sees only one kind of patient. The receptionist stays simple, because routing is easier than healing.

That is a **mixture of experts**: simple models, each valid in its own region, and a **gating network** that decides whom to trust for this input.

> [!INTUITION]
> There is a second reason to mix. Some questions have *several* right answers. "Which joint angles bring the robot's hand here?" Elbow up, or elbow down. A regression network answers with the average, and the average of two correct answers is a broken arm. A conditional mixture can say "either this or that".

### Step 2 — Visual mental model

Plot $t=f(x)$ with noise, an S-shaped band, and turn the page by $90°$. Predicting $x$ from $t$ is easy, one value for each. In the turned picture some inputs have *three* bands above them. A least-squares curve runs through the empty space between the bands. Three short line segments, each switched on in its own region, follow the bands exactly.

### Step 3 — Full development

#### Mixtures of linear regressions

Start without a gate. $K$ regression lines with one common noise precision $\beta$:

$$p(t\mid\mathbf x,\boldsymbol\theta)=\sum_{k=1}^K\pi_k\,\mathcal N(t\mid\mathbf w_k^\top\boldsymbol\phi,\beta^{-1}).$$

The latent $\mathbf z_n$ says which line produced example $n$. **E-step:**

$$\gamma_{nk}=\frac{\pi_k\mathcal N(t_n\mid\mathbf w_k^\top\boldsymbol\phi_n,\beta^{-1})}{\sum_j\pi_j\mathcal N(t_n\mid\mathbf w_j^\top\boldsymbol\phi_n,\beta^{-1})} .$$

Note that $\gamma$ uses the *target* $t_n$. It answers "who explains this pair?", and that is available only in training.

**M-step.** The part of $Q$ with $\mathbf w_k$ is $-\frac\beta2\sum_n\gamma_{nk}(t_n-\mathbf w_k^\top\boldsymbol\phi_n)^2$: *weighted least squares*. With $\mathbf R_k=\operatorname{diag}(\gamma_{nk})$, set the gradient to zero:

$$\mathbf w_k=(\boldsymbol\Phi^\top\mathbf R_k\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\mathbf R_k\mathbf t,\qquad\frac1\beta=\frac1N\sum_n\sum_k\gamma_{nk}(t_n-\mathbf w_k^\top\boldsymbol\phi_n)^2,\qquad\pi_k=\frac{N_k}N .$$

The model has a flaw. The $\pi_k$ do not depend on $\mathbf x$, so the predictive density has all $K$ humps at *every* $\mathbf x$, also where only one line has data. It fits well and predicts badly.

#### Mixtures of logistic regressions

Exchange the Gaussian for a Bernoulli with $\mu_{nk}=\sigma(\mathbf w_k^\top\boldsymbol\phi_n)$. The E-step has the same form. The M-step has no closed form, but it is a weighted logistic regression with

$$\nabla_{\mathbf w_k}Q=\sum_n\gamma_{nk}(t_n-\mu_{nk})\boldsymbol\phi_n,\qquad\mathbf H_k=-\sum_n\gamma_{nk}\mu_{nk}(1-\mu_{nk})\boldsymbol\phi_n\boldsymbol\phi_n^\top\preceq0 .$$

It is concave, so a few IRLS steps (P2.6) suffice. By generalized EM, even *one* step that increases $Q$ is enough. A mixture of two logistic models has a boundary that is not a line: it can solve XOR.

#### The gate

Let the mixing weights depend on the input:

$$\boxed{\;p(t\mid\mathbf x)=\sum_{k=1}^K\underbrace{\pi_k(\mathbf x)}_{\text{gate}}\;\underbrace{p(t\mid\mathbf x,\boldsymbol\theta_k)}_{\text{expert}},\qquad\pi_k(\mathbf x)=\frac{e^{\mathbf v_k^\top\mathbf x}}{\sum_je^{\mathbf v_j^\top\mathbf x}}\;}$$

With a softmax gate the regions of trust are convex polytopes with soft borders.

**EM for a mixture of experts.**

- *E-step:* $\gamma_{nk}\propto\pi_k(\mathbf x_n)\,p(t_n\mid\mathbf x_n,\boldsymbol\theta_k)$. The gate is the prior, the expert's success is the likelihood.
- *M-step, experts:* one weighted regression or classification each, as above. With separate noise levels $\sigma_k^2=\frac1{N_k}\sum_n\gamma_{nk}(t_n-\mathbf w_k^\top\boldsymbol\phi_n)^2$.
- *M-step, gate:* maximize $\sum_n\sum_k\gamma_{nk}\ln\pi_k(\mathbf x_n)$. That is **softmax regression with the responsibilities as soft targets**, with gradient $\sum_n(\gamma_{nk}-\pi_k(\mathbf x_n))\mathbf x_n$: error times input once more (P2.6).

The gate learns to predict, from $\mathbf x$ alone, what the E-step found out by also looking at $t$.

**Prediction.** Mean: $\sum_k\pi_k(\mathbf x)\,\mathbf w_k^\top\boldsymbol\phi$. When the density has several humps the mean may lie where nothing ever happens. Report the mode, or the mean of the most probable expert, or the whole density.

#### Hierarchical mixtures of experts

Put gates inside gates: a tree whose internal nodes are softmax gates and whose leaves are linear experts. For two levels

$$p(t\mid\mathbf x)=\sum_{i}g_i(\mathbf x)\sum_{j}g_{j\mid i}(\mathbf x)\,p(t\mid\mathbf x,\boldsymbol\theta_{ij}).$$

It is a **probabilistic decision tree** (Part 4). Every split is soft and may use a combination of features; every example goes down *all* paths with some weight; and there is a likelihood, so EM trains everything together. The E-step multiplies the gate probabilities along each path with the likelihood at its leaf, and normalizes. The M-step solves one weighted (generalized) linear model per node.

The gates must look at $\mathbf x$. If they are constants, the products $\pi_i\pi_{j\mid i}$ are again just constants, and the hierarchy collapses into a flat mixture.

#### Relation to neural networks

A **mixture density network** (Bishop §5.6, Part 7) lets one neural network output all $\pi_k(\mathbf x)$, $\boldsymbol\mu_k(\mathbf x)$ and $\sigma_k(\mathbf x)$. Its components share hidden features, and training is by gradient, not by convex M-steps. Modern *sparse* mixtures of experts inside large language models keep the receptionist and change the economics: the gate picks the top few of many expert subnetworks, so that most parameters rest for any single token.

### Step 4 — Algorithmic recipe

(1) Random experts, neutral gate. (2) E-step with logsumexp. (3) $K$ weighted least-squares problems. (4) One or a few IRLS steps for the gate. (5) Monitor the log-likelihood; use restarts. Cost per iteration $O(NKM^2)$ for $M$ features.

The data below are the classic inverse problem: $x=t+0.3\sin(2\pi t)+\text{noise}$, and we predict $t$ from $x$.

```python
import numpy as np
from scipy.special import logsumexp, softmax

def moe(x, t, K, rng, gated, iters=300):
    P = np.c_[np.ones_like(x), x - x.mean()]            # features for experts and gate
    W, V, s2 = rng.normal(0, 1, (K, 2)), np.zeros((K, 2)), np.full(K, .05)
    for _ in range(iters):
        G = softmax(P @ V.T, axis=1)                    # gate pi_k(x)
        lj = np.log(G + 1e-300) - .5*np.log(2*np.pi*s2) - (t[:, None] - P @ W.T)**2/(2*s2)
        ll = logsumexp(lj, axis=1, keepdims=True); g = np.exp(lj - ll)       # E-step
        for k in range(K):                              # experts: weighted least squares
            A = P.T*g[:, k]
            W[k] = np.linalg.solve(A @ P + 1e-6*np.eye(2), A @ t)
            s2[k] = g[:, k] @ (t - P @ W[k])**2/g[:, k].sum() + 1e-5
        if gated:                                       # gate: one IRLS step per class on
            for k in range(K):                          # soft targets g (generalized EM)
                p = softmax(P @ V.T, axis=1)[:, k]
                H = (P.T*(p*(1 - p))) @ P + 1e-3*np.eye(2)
                V[k] += np.linalg.solve(H, P.T @ (g[:, k] - p) - 1e-3*V[k])
        else:                                           # mixing weights without input
            V[:, 0] = np.log(g.mean(0) + 1e-12)
    return W, V, s2, ll.sum()

rng = np.random.default_rng(0)
t = rng.uniform(0, 1, 400)                              # forward: cause t -> effect x
x = t + .3*np.sin(2*np.pi*t) + rng.uniform(-.05, .05, 400)     # now predict t from x
for name, K, gated in [("one line", 1, False), ("mixture, no gate", 3, False), ("mixture of experts", 3, True)]:
    W, V, s2, ll = max((moe(x, t, K, rng, gated) for _ in range(8)), key=lambda s: s[3])
    print(f"{name:20s} log-lik per point {ll/400:6.3f}")
for x0 in (0.1, 0.5, 0.9):
    q = np.array([1., x0 - x.mean()]); w = softmax(V @ q); m = W @ q
    print(f"x={x0}: gate {w.round(2)}  expert means {m.round(2)}  overall mean {w @ m:.2f}")
```

```text
one line             log-lik per point  0.150
mixture, no gate     log-lik per point  1.133
mixture of experts   log-lik per point  1.459
x=0.1: gate [0.98 0.02 0.  ]  expert means [0.03 1.13 0.62]  overall mean 0.06
x=0.5: gate [0.12 0.72 0.16]  expert means [0.2  0.51 0.8 ]  overall mean 0.52
x=0.9: gate [0.   0.02 0.98]  expert means [ 0.37 -0.12  0.97]  overall mean 0.95
```

The gate is worth a third of a nat per point. At $x=0.1$ and $x=0.9$ one expert is in charge. At $x=0.5$ the experts propose $0.20$, $0.51$ and $0.80$, exactly the three branches of the curve. The overall mean $0.52$ is no better than the middle proposal alone and hides the other two. The gate weights are less good than the experts: from the slopes of the curve the true shares are about $0.27,0.45,0.27$, but a softmax that is linear in $x$ cannot switch from one branch to three and back.

### Step 5 — Cross-book synthesis

| Aspect | Bishop §14.5 | Murphy §11.2.4, 11.4.3 | Mine |
|---|---|---|---|
| Path | **linear, then logistic, then experts** | experts directly, EM in half a page | the hospital, and the gate as softmax with soft targets |
| Weak spot shown | humps without data | **mean against mode in inverse problems** | gate shares checked against the true ones |
| Hierarchy | why gates must depend on $\mathbf x$ | HME as a soft decision tree | the link to sparse experts today |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Do not use $\gamma$ at prediction time.** The responsibilities contain the answer $t$. For a new input you only have the gate $\pi_k(\mathbf x)$. Confusing the two gives splendid and meaningless results.

Check yourself.

> [!CHECKPOINT]
>
> 1. All experts are constants, $\mathbf w_k^\top\boldsymbol\phi=c_k$, and the gate is a very steep softmax. What have you built? *(A regression tree with oblique splits.)*
> 2. Why are $K$ weighted regressions not the same as $K$ regressions on disjoint subsets? *(Every point counts in every regression, with weight $\gamma_{nk}$. Disjoint subsets are the hard-EM version.)*

---
## P5.5 — Principal Component Analysis

### Step 1 — Intuition

Hold a coffee cup in front of a lamp and look at its shadow. From above, a disc; from the side, a cup with a handle. Same object, two dimensions each, very different amounts of information. **PCA finds the direction of the lamp that gives the most informative flat shadow.**

"Most informative" can mean two things. The shadow is as *spread out* as possible (maximum variance). Or the shadow *loses* as little as possible (minimum reconstruction error). It is a small miracle, and a one-line proof, that the two are the same.

> [!INTUITION]
> A photograph of a face has a million pixels, but a face does not have a million ways to change. Light, pose, expression, identity: perhaps fifty knobs. PCA is the simplest attempt to find the knobs, under the brave assumption that every knob moves the pixels *linearly*.

### Step 2 — Visual mental model

The data form a cloud shaped like a rugby ball, tilted in space. PCA places a new coordinate system at the centre of the ball and turns it until the first axis runs along the length, the second along the next widest direction, and so on. In the new coordinates the covariance is diagonal. Dropping the last axes flattens the ball onto a sheet; each point falls *perpendicularly* onto it.

Compare regression, where the errors are vertical, parallel to the $y$ axis. In PCA no variable is the target, and the errors are orthogonal to the sheet.

### Step 3 — Full development

#### Formulation 1: maximum variance

Project onto a unit vector $\mathbf u_1$. The projected mean is $\mathbf u_1^\top\bar{\mathbf x}$, and the projected variance

$$\frac1N\sum_n\big(\mathbf u_1^\top\mathbf x_n-\mathbf u_1^\top\bar{\mathbf x}\big)^2=\mathbf u_1^\top\mathbf S\mathbf u_1 .$$

Without a constraint we could make $\mathbf u_1$ long and the variance infinite. So maximize $\mathbf u_1^\top\mathbf S\mathbf u_1+\lambda_1(1-\mathbf u_1^\top\mathbf u_1)$. The gradient $2\mathbf S\mathbf u_1-2\lambda_1\mathbf u_1$ vanishes when

$$\boxed{\;\mathbf S\mathbf u_1=\lambda_1\mathbf u_1,\qquad\text{and then the variance is }\mathbf u_1^\top\mathbf S\mathbf u_1=\lambda_1\;}$$

Every eigenvector is stationary, and the variance equals its eigenvalue. The maximum is the eigenvector with the *largest* eigenvalue. The multiplier has become the answer.

**Further directions, by induction.** Suppose $\mathbf u_1,\dots,\mathbf u_L$ are the top $L$ eigenvectors. Maximize $\mathbf u^\top\mathbf S\mathbf u$ subject to $\mathbf u^\top\mathbf u=1$ and $\mathbf u^\top\mathbf u_j=0$ for $j\le L$:

$$2\mathbf S\mathbf u-2\lambda\mathbf u-\sum_{j\le L}\eta_j\mathbf u_j=\mathbf 0 .$$

Multiply from the left by $\mathbf u_i^\top$. The first term gives $2\mathbf u_i^\top\mathbf S\mathbf u=2\lambda_i\mathbf u_i^\top\mathbf u=0$, the second is $0$, so $\eta_i=0$. Again $\mathbf S\mathbf u=\lambda\mathbf u$, and the best remaining eigenvector is the $(L+1)$-st. The total projected variance is $\sum_{j\le L}\lambda_j$.

#### Formulation 2: minimum reconstruction error

Take *any* complete orthonormal basis $\mathbf u_1,\dots,\mathbf u_D$. Approximate every point with $L$ numbers of its own, plus constants shared by all points in the other directions:

$$\tilde{\mathbf x}_n=\sum_{j\le L}z_{nj}\mathbf u_j+\sum_{j\gt L}b_j\mathbf u_j,\qquad J=\frac1N\sum_n\lVert\mathbf x_n-\tilde{\mathbf x}_n\rVert^2 .$$

Because the basis is orthonormal, $J=\frac1N\sum_n\big[\sum_{j\le L}(\mathbf u_j^\top\mathbf x_n-z_{nj})^2+\sum_{j\gt L}(\mathbf u_j^\top\mathbf x_n-b_j)^2\big]$. Hence $z_{nj}=\mathbf u_j^\top\mathbf x_n$ (orthogonal projection) and $b_j=\mathbf u_j^\top\bar{\mathbf x}$. What remains is

$$J=\sum_{j\gt L}\mathbf u_j^\top\mathbf S\mathbf u_j .$$

> [!MATH]
> **The two formulations are the same problem.** For every orthonormal basis,
>
> $$\underbrace{\sum_{j\le L}\mathbf u_j^\top\mathbf S\mathbf u_j}_{\text{variance kept}}+\underbrace{\sum_{j\gt L}\mathbf u_j^\top\mathbf S\mathbf u_j}_{\text{reconstruction error }J}=\operatorname{tr}\mathbf S=\text{constant}.$$
>
> This is Pythagoras, averaged over the data: $\lVert\mathbf x_n-\bar{\mathbf x}\rVert^2=\lVert\text{shadow}\rVert^2+\lVert\text{residual}\rVert^2$. Maximizing the first is minimizing the second. At the optimum
>
> $$\boxed{\;J_{\min}=\sum_{j\gt L}\lambda_j\;}$$
>
> the sum of the discarded eigenvalues.

Goodfellow (§2.12) takes a third road to the same place. Choose a linear decoder $g(\mathbf c)=\mathbf D\mathbf c$ with orthonormal columns; the best code is $\mathbf c=\mathbf D^\top\mathbf x$; and minimizing $\lVert\mathbf X-\mathbf X\mathbf D\mathbf D^\top\rVert_F^2$ is maximizing $\operatorname{tr}(\mathbf D^\top\mathbf X^\top\mathbf X\mathbf D)$. In that language **PCA is the optimal linear autoencoder**.

**Worked example, on paper.** The points $(2,1),(1,2),(-1,-2),(-2,-1)$ have mean zero and

$$\mathbf S=\frac14\begin{pmatrix}10&8\\8&10\end{pmatrix}=\begin{pmatrix}2.5&2\\2&2.5\end{pmatrix},\quad\lambda_1=4.5,\;\mathbf u_1=\tfrac1{\sqrt2}\begin{pmatrix}1\\1\end{pmatrix},\quad\lambda_2=0.5,\;\mathbf u_2=\tfrac1{\sqrt2}\begin{pmatrix}1\\-1\end{pmatrix}.$$

The first component keeps $4.5/5=90\%$ of the variance. The scores on it are $\pm\frac3{\sqrt2}=\pm2.12$. The point $(2,1)$ is reconstructed as $(1.5,1.5)$, with squared error $0.25+0.25=0.5$. It is the same for all four points, and equal to $\lambda_2$ ✓.

#### Computing it: use the SVD

Let $\tilde{\mathbf X}$ be the centred data and $\tilde{\mathbf X}=\mathbf U\mathbf D\mathbf V^\top$ its SVD, with singular values $d_j$. Then $\mathbf S=\frac1N\tilde{\mathbf X}^\top\tilde{\mathbf X}=\mathbf V\frac{\mathbf D^2}N\mathbf V^\top$. So

- the principal axes $\mathbf u_j$ are the columns of $\mathbf V$ (unlucky letters; the SVD's own $\mathbf U$ lives in the space of examples);
- the eigenvalues are $\lambda_j=d_j^2/N$;
- the scores are $\mathbf Z=\tilde{\mathbf X}\mathbf V_L=\mathbf U_L\mathbf D_L$.

Never form $\tilde{\mathbf X}^\top\tilde{\mathbf X}$ if accuracy matters: it squares the condition number (P2.1). By Eckart–Young the truncated SVD is the best rank-$L$ approximation, with $\lVert\tilde{\mathbf X}-\tilde{\mathbf X}_L\rVert_F^2=\sum_{j\gt L}d_j^2$ and spectral-norm error $d_{L+1}$. A grey image of $200\times320$ pixels at rank $20$ needs $20(200+320+1)=10\,420$ numbers instead of $64\,000$.

**More dimensions than examples.** With $N=100$ images of a million pixels, $\mathbf S$ is a million by a million, but its rank is at most $N-1$. Start from $\frac1N\tilde{\mathbf X}\tilde{\mathbf X}^\top\mathbf v=\lambda\mathbf v$ (only $N\times N$) and multiply by $\tilde{\mathbf X}^\top$: $\mathbf S(\tilde{\mathbf X}^\top\mathbf v)=\lambda(\tilde{\mathbf X}^\top\mathbf v)$. So

$$\mathbf u=\frac1{\sqrt{N\lambda}}\,\tilde{\mathbf X}^\top\mathbf v$$

is the unit eigenvector we want, at $O(N^3)$ instead of $O(D^3)$. Look closely: only *inner products between examples* were needed. That is the door to kernel PCA (P5.8).

#### Whitening

Standardizing gives every feature unit variance but leaves the correlations. **Whitening** (sphering) removes both. With $\mathbf U=(\mathbf u_1,\dots,\mathbf u_D)$ and $\boldsymbol\Lambda=\operatorname{diag}(\lambda_j)$,

$$\mathbf y_n=\boldsymbol\Lambda^{-1/2}\mathbf U^\top(\mathbf x_n-\bar{\mathbf x}),\qquad\frac1N\sum_n\mathbf y_n\mathbf y_n^\top=\boldsymbol\Lambda^{-1/2}\mathbf U^\top\mathbf S\mathbf U\boldsymbol\Lambda^{-1/2}=\mathbf I .$$

A whitened cloud is a ball, and turning a ball leaves a ball: $\mathbf R\mathbf y$ is white for every orthogonal $\mathbf R$. So second-order statistics cannot tell you the right rotation. Remember this sentence for ICA. Directions with $\lambda_j\approx0$ contain mostly noise, and whitening amplifies it. Use $1/\sqrt{\lambda_j+\varepsilon}$ or drop them.

#### Scree plots, biplots, and how many components

- **Scree plot:** $\lambda_j$ against $j$. Look for the elbow, where the mountain ends and the rubble (*scree*) begins.
- **Variance explained:** the smallest $L$ with $\sum_{j\le L}\lambda_j/\sum_j\lambda_j\ge0.95$. It is a convention, not a law.
- **Held-out error does not help directly.** The reconstruction error of PCA on *new* data also falls all the way as $L$ grows, since a larger subspace contains the smaller one. PCA is not a density and pays nothing for the extra freedom. The probabilistic version in P5.6 has a proper test likelihood with a U-shape.
- **Biplot:** in one picture, draw the examples as points at $(z_{n1},z_{n2})$ and each original feature $i$ as an arrow $(u_{i1},u_{i2})$. Long arrows pointing the same way mean features that rise together; an example far out along an arrow has a large value of that feature. In a data set about cars, horsepower, engine size, weight and price point one way, and miles per gallon the opposite way. The first axis is "big against economical", and you learned it in five seconds.

#### PCA as a manifold learner

Goodfellow's picture (§13.5): probability mass concentrates near a thin sheet, a **pancake**. It is wide in a few directions and thin across. Linear factor models learn the pancake: a flat one. PCA fits the affine plane $\{\bar{\mathbf x}+\mathbf U_L\mathbf z\}$. Encoding, $\mathbf z=\mathbf U_L^\top(\mathbf x-\bar{\mathbf x})$, gives coordinates *on* the sheet; decoding returns a point *of* the sheet; the reconstruction error is the squared distance *to* the sheet. If the true manifold is curved, PCA needs more dimensions than there are knobs. A single object moving across an image has two degrees of freedom but traces a wildly curved surface in pixel space. For that we need P5.8, or an autoencoder with nonlinear layers (Part 11).

#### What PCA does not know

- **It does not know your labels.** The direction that separates two classes may have tiny variance and be thrown away. Fisher's direction (P2.4) uses labels.
- **It does not know your units.** Multiply one feature by 1000 (kilometres to metres), and it becomes the first component. PCA is invariant under rotations of the space, not under rescaling of the features. Standardize if units differ: PCA of the *correlation* matrix.
- **It does not know independence.** The scores are uncorrelated, and that is all.

### Step 4 — Algorithmic recipe

(1) Centre, and standardize if units differ. (2) Thin SVD. (3) Keep $L$ right singular vectors. (4) Encode, decode. *Fit the mean, the scales and the axes on the training set only*, and apply them unchanged to the test set. Cost $O(ND\min(N,D))$, or about $O(NDL)$ with randomized or iterative methods.

```python
import numpy as np
np.set_printoptions(suppress=True, precision=4)

def pca(X, L):
    mean = X.mean(0)
    U, d, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, Vt[:L].T, d**2/len(X)            # mean, principal axes (D x L), eigenvalues

rng = np.random.default_rng(0)
A = rng.normal(size=(5, 2))                       # a 2-D plane inside 5 dimensions
X = rng.normal(size=(300, 2))*[3, 1] @ A.T + rng.normal(0, .1, (300, 5)) + 7
mean, U, lam = pca(X, 2)
Z = (X - mean) @ U
print("eigenvalues       ", lam)
print("variance explained", np.cumsum(lam)/lam.sum())
err = ((X - mean - Z @ U.T)**2).sum(1).mean()
print("mean squared reconstruction error", err.round(5), "= discarded", lam[2:].sum().round(5))
W = Z/np.sqrt(lam[:2])                            # whitening
print("whitened scores have identity covariance:", np.allclose(W.T @ W/300, np.eye(2)))
```

```text
eigenvalues        [27.9398  1.2251  0.012   0.0103  0.0093]
variance explained [0.957  0.9989 0.9993 0.9997 1.    ]
mean squared reconstruction error 0.03159 = discarded 0.03159
whitened scores have identity covariance: True
```

### Step 5 — Cross-book synthesis

| Aspect | Bishop §12.1 | Murphy §12.2 | Goodfellow §2.12, 5.8.1, 13.5 | Mine |
|---|---|---|---|---|
| Route | **both formulations, induction** | reconstruction error, then SVD | the best linear decoder; a trace calculation | equivalence as Pythagoras |
| Computation | the $N\lt D$ trick | **SVD, truncated SVD, cost** | — | the letter clash of $\mathbf U$ and $\mathbf V$ |
| Uses | compression, visualization, **whitening** | **biplots, latent semantics, genes** | decorrelated representation | — |
| Meaning | limit of a density model | the same, with model selection | **pancake manifold** | — |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Forgetting to centre.** Then the first singular vector points at the mean, and you have spent a component on finding out where the data are. (For sparse text matrices people skip centring on purpose, to keep the zeros. They call it latent semantic analysis and accept the consequence.)

Check yourself.

> [!CHECKPOINT]
>
> 1. $\mathbf S=\operatorname{diag}(4,4,1)$, $L=2$. Are the axes unique? *(The plane is; the axes inside it are not. Equal eigenvalues leave a rotation free.)*
> 2. All eigenvalues are equal. What does PCA achieve? *(Nothing: the cloud is a ball, and every projection is equally good.)*
> 3. PCA to $L=D$, then whitening. Which information has been lost? *(None for the points, if you store $\bar{\mathbf x},\mathbf U,\boldsymbol\Lambda$; but Euclidean distances have changed.)*

---
## P5.6 — Probabilistic PCA, Factor Analysis and Paired Data

### Step 1 — Intuition

PCA draws a sheet through the data. It does not tell you how probable a new point is, what to do if half the measurements are missing, or whether three components are better than four. Those are questions for a *probability model*.

So tell a story. A low-dimensional cause $\mathbf z$ is drawn from a standard Gaussian. It is stretched and turned into data space by a matrix $\mathbf W$. Sensors add noise:

$$\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_L),\qquad\mathbf x=\mathbf W\mathbf z+\boldsymbol\mu+\boldsymbol\epsilon .$$

If all sensors have the *same* noise level, the story is **probabilistic PCA** (PPCA). If each sensor has *its own*, it is **factor analysis** (FA). That is the only difference, and it changes what the model believes about your units.

> [!INTUITION]
> FA was born in psychology. Pupils take ten exams. The marks are correlated. Perhaps two hidden abilities explain the correlations, and each exam also has its own private luck. The private luck goes into the noise, and what the exams *share* goes into the factors. FA models covariances *between* features; it does not care about large variances as such.

### Step 2 — Visual mental model

Take a one-dimensional Gaussian on a stick (the latent axis). Lay the stick in the plane along the direction $\mathbf w$, stretched by $\lVert\mathbf w\rVert$. Now spray paint around it as it slides, with a round nozzle. The result is an elongated elliptical cloud: a pancake. With a nozzle that sprays wider horizontally than vertically, you have FA.

Inference runs backwards. Given a paint spot $\mathbf x$, where on the stick was the nozzle? The posterior is a narrow Gaussian, centred at the orthogonal projection but *pulled a little towards zero*, because the prior says that extreme positions are rare.

### Step 3 — Full development

#### The marginal, and what the model says about the covariance

$\mathbf x$ is a linear function of Gaussians, so it is Gaussian, with mean $\boldsymbol\mu$ and

$$\operatorname{cov}[\mathbf x]=\mathbb E[(\mathbf W\mathbf z+\boldsymbol\epsilon)(\mathbf W\mathbf z+\boldsymbol\epsilon)^\top]=\mathbf W\mathbf W^\top+\boldsymbol\Psi\equiv\mathbf C .$$

| Model | $\boldsymbol\Psi$ | Free parameters in $\mathbf C$ | Unchanged under |
|---|---|---|---|
| full Gaussian | — | $D(D+1)/2$ | any linear map |
| **FA** | $\operatorname{diag}(\psi_1,\dots,\psi_D)$ | $DL+D-L(L-1)/2$ | rescaling single features |
| **PPCA** | $\sigma^2\mathbf I$ | $DL+1-L(L-1)/2$ | rotations of data space |
| spherical | $\sigma^2\mathbf I$, $\mathbf W=\mathbf 0$ | $1$ | rotations |

For $D=100$, $L=5$: $5050$ numbers for a full covariance, $491$ for PPCA. *Factor models are a way to have correlations without paying for all of them.*

#### Inference: the posterior over $\mathbf z$

By Gaussian conditioning (P1.7), or by completing the square in $-\frac12\mathbf z^\top\mathbf z-\frac12(\mathbf x-\boldsymbol\mu-\mathbf W\mathbf z)^\top\boldsymbol\Psi^{-1}(\mathbf x-\boldsymbol\mu-\mathbf W\mathbf z)$:

$$\boxed{\;p(\mathbf z\mid\mathbf x)=\mathcal N\big(\mathbf z\mid\mathbf G\mathbf W^\top\boldsymbol\Psi^{-1}(\mathbf x-\boldsymbol\mu),\;\mathbf G\big),\qquad\mathbf G=(\mathbf I+\mathbf W^\top\boldsymbol\Psi^{-1}\mathbf W)^{-1}\;}$$

For PPCA this is $\mathcal N(\mathbf M^{-1}\mathbf W^\top(\mathbf x-\boldsymbol\mu),\sigma^2\mathbf M^{-1})$ with $\mathbf M=\mathbf W^\top\mathbf W+\sigma^2\mathbf I$. This is ridge regression of $\mathbf x$ on the columns of $\mathbf W$ (P2.2). Two remarks. Only an $L\times L$ matrix is inverted, however large $D$ is; the likelihood uses the same trick, $\mathbf C^{-1}=\boldsymbol\Psi^{-1}-\boldsymbol\Psi^{-1}\mathbf W\mathbf G\mathbf W^\top\boldsymbol\Psi^{-1}$ (Woodbury). And the posterior covariance does not depend on $\mathbf x$.

#### PPCA in closed form

With $\boldsymbol\mu=\bar{\mathbf x}$ the log-likelihood is

$$\ln p(\mathbf X\mid\mathbf W,\sigma^2)=-\frac N2\big\{D\ln2\pi+\ln\lvert\mathbf C\rvert+\operatorname{tr}(\mathbf C^{-1}\mathbf S)\big\}.$$

Setting the derivative with respect to $\mathbf W$ to zero gives $\mathbf S\mathbf C^{-1}\mathbf W=\mathbf W$. Write the SVD $\mathbf W=\mathbf U\operatorname{diag}(\ell_j)\mathbf R^\top$, with $\ell_j\gt0$. From the definition of $\mathbf C$, $\mathbf C\mathbf u_j=(\ell_j^2+\sigma^2)\mathbf u_j$, so $\mathbf C^{-1}\mathbf W$ has the columns $\mathbf u_j\ell_j/(\ell_j^2+\sigma^2)$ before the rotation. The stationarity condition becomes, column by column,

$$\mathbf S\mathbf u_j=(\sigma^2+\ell_j^2)\,\mathbf u_j .$$

So the columns of $\mathbf U$ **are eigenvectors of $\mathbf S$**, and $\ell_j=\sqrt{\lambda_j-\sigma^2}$. Insert this into the likelihood:

$$\ln p=-\frac N2\Big\{D\ln2\pi+\sum_{j\,\text{kept}}\ln\lambda_j+(D-L)\ln\sigma^2+L+\frac1{\sigma^2}\sum_{j\,\text{discarded}}\lambda_j\Big\}.$$

Differentiate with respect to $\sigma^2$: $\sigma^2$ is the *average* discarded eigenvalue. Which ones should be discarded? What is left to minimize is, up to a constant, $(D-L)\big[\ln(\text{mean of discarded }\lambda)-\text{mean of }\ln(\text{discarded }\lambda)\big]$. That is non-negative by Jensen and small when the discarded values are close together. We also need $\lambda_j\ge\sigma^2$ for all kept ones. So the *smallest* go. The result (Tipping and Bishop):

$$\boxed{\;\mathbf W_{\mathrm{ML}}=\mathbf U_L(\boldsymbol\Lambda_L-\sigma^2\mathbf I)^{1/2}\mathbf R,\qquad\sigma^2_{\mathrm{ML}}=\frac1{D-L}\sum_{j\gt L}\lambda_j\;}$$

with *any* orthogonal $\mathbf R$. In a principal direction the model gives the variance $(\lambda_j-\sigma^2)+\sigma^2=\lambda_j$, which is exact. In the others it gives their average.

**On the four points of P5.5.** $\lambda=(4.5,0.5)$, $L=1$: $\sigma^2=0.5$, $\mathbf w=\sqrt{4}\,\mathbf u_1=(1.414,1.414)$, and $\mathbf C=\mathbf w\mathbf w^\top+0.5\mathbf I$ reproduces $\mathbf S$ exactly. For $\mathbf x=(2,1)$: $M=4.5$, $\mathbb E[z\mid\mathbf x]=\frac{\mathbf w^\top\mathbf x}M=\frac{4.243}{4.5}=0.943$, variance $\frac{0.5}{4.5}=0.111$. The reconstruction $\mathbf w\,\mathbb E[z\mid\mathbf x]=(1.33,1.33)$ lies closer to the origin than PCA's $(1.5,1.5)$. That is shrinkage. For $\sigma^2\to0$ it vanishes, and the posterior mean becomes the orthogonal projection: **PCA is the zero-noise limit of PPCA**, as $K$-means is of the GMM.

#### Rotational unidentifiability

Let $\mathbf R$ be orthogonal and $\tilde{\mathbf W}=\mathbf W\mathbf R$. Then $\tilde{\mathbf W}\tilde{\mathbf W}^\top=\mathbf W\mathbf R\mathbf R^\top\mathbf W^\top=\mathbf W\mathbf W^\top$. The covariance, and so the entire distribution of the data, is unchanged. *No amount of data can tell $\mathbf W$ from $\mathbf W\mathbf R$.* A round Gaussian prior looks the same from every side.

Consequences. Count the parameters net of the $L(L-1)/2$ rotations, as in the table. Do not read a meaning into a single factor without more assumptions. In FA there cannot be more factors than the covariance can pay for: $L\le\lfloor D+\frac12(1-\sqrt{1+8D})\rfloor$, for example $3$ for $D=6$. To pin down the rotation one can demand orthogonal, ordered columns (PCA's choice), a lower triangular $\mathbf W$, a rotation with many near-zero loadings (*varimax*), or a sparse prior on $\mathbf W$. Or give up the Gaussian prior on $\mathbf z$. That last idea is ICA (P5.7), the only one of these that lets the *data* decide.

#### Factor analysis or PCA: a small horror story

Let $z_1,z_2,z_3$ be independent standard Gaussians and

$$x_1=z_1,\qquad x_2=z_1+0.001z_2,\qquad x_3=10z_3 .$$

PCA with $L=1$ chooses $x_3$, which has variance $100$. FA with one factor chooses $x_1+x_2$, because these two *share* something; it books $x_3$ as private noise with $\psi_3=100$. PCA explains variance. FA explains covariance. If the loud sensor is just a noisy sensor, FA is right. And if you change the units of $x_3$, FA merely rescales $\psi_3$ and the third row of $\mathbf W$; PCA changes its mind.

#### EM for FA and PPCA

FA has no closed form, so use EM. Here the latent variables are the $\mathbf z_n$. Let $\tilde{\mathbf x}_n=\mathbf x_n-\bar{\mathbf x}$.

**E-step.** We need two expected statistics:

$$\mathbb E[\mathbf z_n]=\mathbf G\mathbf W^\top\boldsymbol\Psi^{-1}\tilde{\mathbf x}_n,\qquad\mathbb E[\mathbf z_n\mathbf z_n^\top]=\mathbf G+\mathbb E[\mathbf z_n]\mathbb E[\mathbf z_n]^\top .$$

**M-step.** $Q=-\frac N2\ln\lvert\boldsymbol\Psi\rvert-\frac12\sum_n\mathbb E\big[(\tilde{\mathbf x}_n-\mathbf W\mathbf z_n)^\top\boldsymbol\Psi^{-1}(\tilde{\mathbf x}_n-\mathbf W\mathbf z_n)\big]+\dots$ is a regression of $\mathbf x$ on the *uncertain* inputs $\mathbf z$:

$$\mathbf W^{\text{new}}=\Big[\sum_n\tilde{\mathbf x}_n\mathbb E[\mathbf z_n]^\top\Big]\Big[\sum_n\mathbb E[\mathbf z_n\mathbf z_n^\top]\Big]^{-1},\qquad\boldsymbol\Psi^{\text{new}}=\operatorname{diag}\Big\{\mathbf S-\mathbf W^{\text{new}}\frac1N\sum_n\mathbb E[\mathbf z_n]\tilde{\mathbf x}_n^\top\Big\}.$$

For PPCA replace the diagonal of $\boldsymbol\Psi$ by its average, $\sigma^2=\frac1D\operatorname{tr}\{\cdot\}$.

Why would you use EM for PPCA when a closed form exists? Because the closed form wants the $D\times D$ matrix $\mathbf S$: $O(ND^2)$ to build it, $O(D^3)$ to decompose it. EM never builds it. One iteration costs $O(NDL)$. It runs on streams and in mini-batches, and it handles missing entries: just drop the unseen rows of $\mathbf W$ for that example.

**The zero-noise limit** gives a beautiful algorithm for plain PCA. Let $\tilde{\mathbf X}$ be $N\times D$ and $\mathbf Z$ be $N\times L$:

$$\text{E: }\;\mathbf Z=\tilde{\mathbf X}\mathbf W(\mathbf W^\top\mathbf W)^{-1},\qquad\text{M: }\;\mathbf W=\tilde{\mathbf X}^\top\mathbf Z(\mathbf Z^\top\mathbf Z)^{-1}.$$

It is alternating least squares. Picture for $L=1$: the data are nails in a board, joined by springs to a rigid rod. *E:* hold the rod, let the spring ends slide to the feet of the perpendiculars. *M:* fix the attachment points, release the rod, let it turn to the position of least energy. It converges to the principal *subspace*; orthogonalize at the end to get the axes.

#### Choosing the latent dimension $L$

Now that we have a likelihood, we have the whole machinery.

- **Held-out likelihood.** Unlike the reconstruction error of PCA, it gets worse when $L$ is too large.
- **BIC.** With $\hat\sigma^2$ the mean of the discarded eigenvalues and $m=DL-L(L+1)/2$ the dimension of the set of $L$-frames, $\ln p(\mathbf X\mid L)\approx-\frac N2\sum_{j\le L}\ln\lambda_j-\frac{N(D-L)}2\ln\hat\sigma^2-\frac{m+L}2\ln N$.
- **Minka's Laplace approximation** integrates properly over the set of orthonormal frames. It needs only the eigenvalues, so it scans all $L$ after a single SVD. In scikit-learn: `PCA(n_components='mle')`.
- **Bayesian PCA with ARD.** Prior $p(\mathbf W\mid\boldsymbol\alpha)=\prod_j(\alpha_j/2\pi)^{D/2}e^{-\frac12\alpha_j\lVert\mathbf w_j\rVert^2}$, one precision for each *column*. EM changes in one place and gains one line:

$$\mathbf W=\Big[\sum_n\tilde{\mathbf x}_n\mathbb E[\mathbf z_n]^\top\Big]\Big[\sum_n\mathbb E[\mathbf z_n\mathbf z_n^\top]+\sigma^2\operatorname{diag}(\boldsymbol\alpha)\Big]^{-1},\qquad\alpha_j=\frac D{\mathbf w_j^\top\mathbf w_j}.$$

Useless columns get $\alpha_j\to\infty$ and vanish. Start with $L=D-1$ and see what survives. It is the relevance idea of P2.11, for latent dimensions.

#### Mixtures of factor analysers

Combine P5.2 with this module: $p(\mathbf x)=\sum_k\pi_k\mathcal N(\mathbf x\mid\boldsymbol\mu_k,\mathbf W_k\mathbf W_k^\top+\boldsymbol\Psi)$. Many small pancakes, tangent to a curved sheet: clustering and local dimension reduction at once, and a mixture whose covariances do not need $D^2$ parameters each. EM is the two E-steps multiplied.

#### Other data types: exponential-family PCA

Squared error is absurd for binary or count data. Keep the linear latent structure, but put it in the *natural parameters* (P1.8, P2.8):

$$p(\mathbf x_n\mid\mathbf z_n)=\prod_i\operatorname{Expfam}\big(x_{ni}\mid\eta_{ni}\big),\qquad\eta_{ni}=\mathbf w_i^\top\mathbf z_n+\mu_i .$$

With Bernoulli outputs, $x_{ni}\sim\mathrm{Ber}(\sigma(\eta_{ni}))$: logistic regression in which the *inputs are unknown too*. For fixed $\mathbf Z$ it is convex in $\mathbf W$, and the other way round, so alternate. The posterior over $\mathbf z$ is no longer Gaussian; full EM needs a variational bound or sampling. In psychology this model is called *item response theory*: $\mathbf z$ is ability, $\mu_i$ the easiness of question $i$.

#### Paired data: supervised PCA, PLS and CCA

Often there are two views of each object: $\mathbf x\in\mathbb R^{D_x}$ and $\mathbf y\in\mathbb R^{D_y}$. An image and its caption. Genes and symptoms. Three linear Gaussian models differ only in *who has private causes*:

| Model | $\mathbf x=$ | $\mathbf y=$ | Consequence |
|---|---|---|---|
| **Supervised PCA** | $\mathbf W_x\mathbf z+\boldsymbol\epsilon$ | $\mathbf W_y\mathbf z+\boldsymbol\epsilon$ | one shared bottleneck must explain everything in both |
| **PLS** | $\mathbf W_x\mathbf z+\mathbf B_x\mathbf z_x+\boldsymbol\epsilon$ | $\mathbf W_y\mathbf z+\boldsymbol\epsilon$ | $\mathbf x$ may have variation that is irrelevant for $\mathbf y$ |
| **CCA** | $\mathbf W_x\mathbf z+\mathbf B_x\mathbf z_x+\boldsymbol\epsilon$ | $\mathbf W_y\mathbf z+\mathbf B_y\mathbf z_y+\boldsymbol\epsilon$ | the shared $\mathbf z$ carries *only* what the views have in common |

With supervised PCA the $\mathbf x$ part has many more dimensions and usually dominates, so $\mathbf z$ describes $\mathbf x$ and neglects $\mathbf y$. One remedy is to weight the two likelihoods. Another is private subspaces.

**Canonical correlation analysis, derived.** Classically, look for directions $\mathbf a$ and $\mathbf b$ such that $\mathbf a^\top\mathbf x$ and $\mathbf b^\top\mathbf y$ are as correlated as possible. The correlation ignores scale, so fix the scale:

$$\max_{\mathbf a,\mathbf b}\;\mathbf a^\top\boldsymbol\Sigma_{xy}\mathbf b\quad\text{subject to}\quad\mathbf a^\top\boldsymbol\Sigma_{xx}\mathbf a=\mathbf b^\top\boldsymbol\Sigma_{yy}\mathbf b=1 .$$

Whiten both views: $\mathbf a=\boldsymbol\Sigma_{xx}^{-1/2}\mathbf c$, $\mathbf b=\boldsymbol\Sigma_{yy}^{-1/2}\mathbf d$. The constraints become $\lVert\mathbf c\rVert=\lVert\mathbf d\rVert=1$, and the objective

$$\mathbf c^\top\underbrace{\boldsymbol\Sigma_{xx}^{-1/2}\boldsymbol\Sigma_{xy}\boldsymbol\Sigma_{yy}^{-1/2}}_{\mathbf T}\mathbf d .$$

This is largest at the top singular vectors of $\mathbf T$. The **canonical correlations** are the singular values $\rho_1\ge\rho_2\ge\dots$, all in $[0,1]$. *CCA is an SVD after whitening each view.* PLS in its classical form maximizes the **covariance** instead: the SVD of $\boldsymbol\Sigma_{xy}$ without whitening. It is therefore attracted by directions with large variance.

**By hand.** $\boldsymbol\Sigma_{xx}=\operatorname{diag}(9,1)$, $\boldsymbol\Sigma_{yy}=\operatorname{diag}(1,9)$, and the only cross-covariance is $\operatorname{cov}(x_2,y_1)=0.8$. PCA in each view chooses $x_1$ and $y_2$, the loud ones, whose correlation is $0$. CCA: $T_{21}=1\cdot0.8\cdot1=0.8$, so $\rho_1=0.8$ with $\mathbf a=(0,1)$ and $\mathbf b=(1,0)$. It found the whisper that both rooms share.

### Step 4 — Algorithmic recipe

**PPCA:** SVD, average the discarded eigenvalues, done. **FA:** the EM loop above. **CCA:** centre, whiten each view, SVD of the cross-covariance. In high dimension add a ridge to $\boldsymbol\Sigma_{xx}$ and $\boldsymbol\Sigma_{yy}$ (see the pitfall).

```python
import numpy as np

def fa_em(X, L, iters, isotropic, rng):
    N, D = X.shape; X = X - X.mean(0); v = (X**2).mean(0)
    W, psi = rng.normal(0, .1, (D, L)), v.copy(); trace = []
    if isotropic: psi = np.full(D, psi.mean())
    for _ in range(iters):
        B = W.T/psi                                        # W^T Psi^-1
        G = np.linalg.inv(np.eye(L) + B @ W)               # only an L x L inverse
        Ez = X @ (G @ B).T                                 # E-step: N x L posterior means
        Szz = N*G + Ez.T @ Ez                              # sum of E[z z^T]
        logdet = np.log(psi).sum() - np.linalg.slogdet(G)[1]
        maha = (X**2/psi).sum() - ((X @ B.T)*Ez).sum()     # Woodbury identity
        trace.append(-.5*(N*D*np.log(2*np.pi) + N*logdet + maha))
        XZ = X.T @ Ez
        W = np.linalg.solve(Szz, XZ.T).T                   # M-step
        psi = v - (W*XZ).sum(1)/N                          # diag of S - W (1/N) sum E[z] x^T
        if isotropic: psi = np.full(D, psi.mean())
    return W, psi, np.array(trace)

rng = np.random.default_rng(0); N, D, L = 2000, 6, 2
W0 = rng.normal(size=(D, L)); noise = np.array([.1, .1, .1, .1, .1, 4.])
X = rng.normal(size=(N, L)) @ W0.T + rng.normal(size=(N, D))*np.sqrt(noise)
S = np.cov(X.T, bias=True); lam, U = np.linalg.eigh(S); lam, U = lam[::-1], U[:, ::-1]
s2 = lam[L:].mean(); Wml = U[:, :L]*np.sqrt(lam[:L] - s2)  # closed form for PPCA
C = Wml @ Wml.T + s2*np.eye(D)
ll = -.5*N*(D*np.log(2*np.pi) + np.linalg.slogdet(C)[1] + np.trace(np.linalg.solve(C, S)))
W, psi, tr = fa_em(X, L, 500, True, rng)
assert (np.diff(tr) > -1e-6).all()
print("PPCA  closed form", round(ll, 3), " EM", round(tr[-1], 3))
print("      W_EM = W_ML?", np.allclose(W, Wml, atol=1e-2), "  W W^T equal?", np.allclose(W@W.T, Wml@Wml.T, atol=1e-3))
W, psi, tr = fa_em(X, L, 500, False, rng)
print("FA    EM", round(tr[-1], 3), " noise variances", psi.round(2))

# CCA: two views share one weak signal h; each has its own loud private signal
h, a, b = rng.normal(size=(3, 5000))
P = np.c_[3*a, .5*h + .2*a] + .2*rng.normal(size=(5000, 2))
Q = np.c_[.5*h - .2*b, 3*b] + .2*rng.normal(size=(5000, 2))
white = lambda M: np.linalg.svd(M - M.mean(0), full_matrices=False)[0]
print("CCA   canonical correlations", np.linalg.svd(white(P).T @ white(Q))[1].round(3))
print("PCA   |correlation| of the two first components", abs(white(P)[:, 0] @ white(Q)[:, 0]).round(3))
```

```text
PPCA  closed form -15168.685  EM -15168.685
      W_EM = W_ML? False   W W^T equal? True
FA    EM -13017.673  noise variances [0.1  0.1  0.11 0.13 0.07 4.1 ]
CCA   canonical correlations [0.862 0.008]
PCA   |correlation| of the two first components 0.008
```

EM reaches the closed-form likelihood to all printed digits. Its $\mathbf W$ is *not* the closed-form $\mathbf W$, but $\mathbf W\mathbf W^\top$ agrees: that is the rotation $\mathbf R$, caught in the act. FA wins by more than 2000 nats because one sensor is far noisier than the others, which PPCA cannot say. CCA hears the shared signal where the leading principal components of the two views are uncorrelated.

### Step 5 — Cross-book synthesis

| Aspect | Bishop §12.2 | Murphy §12.1–12.5 | Goodfellow §13.1 | Mine |
|---|---|---|---|---|
| Order | **PPCA first, FA as a variant** | FA first, PCA as a special case | both on one page as linear factor models | FA against PCA as covariance against variance |
| ML solution | stated, with intuition | theorem stated | — | stationarity worked out, and why the smallest go |
| $L$ | **Bayesian PCA with ARD** | profile likelihood, Minka | — | — |
| Paired data | probabilistic CCA mentioned | **supervised PCA, PLS, CCA as one family** | — | CCA derived as whitening plus SVD |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **CCA in high dimension always finds perfect correlations.** If $D_x+D_y\ge N$, the column spaces of two pure-noise matrices intersect, and $\rho_1=1$ on the training data. Regularize the whitening, and report the correlation on *held-out* data.

And a classic of the social sciences.

> [!PITFALL]
> **Naming the factors.** "Factor 1 is verbal intelligence." Perhaps. But $\mathbf W\mathbf R$ fits equally well, and with a different rotation the same data speak of other factors. The subspace is a finding. The axes are a choice.

Check yourself.

> [!CHECKPOINT]
>
> 1. PPCA with $L=D-1$: what does it model? *(Any covariance matrix: $\sigma^2$ is the smallest eigenvalue, and nothing is lost.)*
> 2. Why is the posterior mean of PPCA shorter than the PCA score, after rescaling? *(The Gaussian prior acts as a ridge penalty.)*
> 3. Two views share nothing but both contain a daily temperature cycle. What does CCA find? *(The cycle. Shared does not mean causal.)*

---
## P5.7 — ICA, Slow Feature Analysis and Sparse Coding

### Step 1 — Intuition

Two people talk at the same time in a room with two microphones. Each microphone records a *mixture*: a bit more of one voice here, a bit more of the other there. Can you recover the two voices without knowing the room, the people or the language? This is the **cocktail party problem**. It sounds impossible. It is solved by a single assumption: the two speakers do not listen to each other, so their signals are **statistically independent**.

PCA cannot do it. PCA and FA assume Gaussian causes, and the last module showed that Gaussian causes leave a rotation undetermined. This module asks: *what else can we assume about the hidden causes, so that the rotation is no longer free?* Three answers.

> [!INTUITION]
>
> - **Independent** causes that are not Gaussian: independent component analysis (ICA).
> - **Slow** causes: the pixels flicker, but the thing you look at changes slowly. Slow feature analysis (SFA).
> - **Rare** causes: of a thousand possible reasons, only a few are active now. Sparse coding.

### Step 2 — Visual mental model

![Principal Component Analysis vs Independent Component Analysis on Non-Gaussian Data](figures/fig14_pca_vs_ica.png)

On the left, a Gaussian cloud: PCA's orthogonal axes tell the whole story. On the right, two independent *uniform* sources were mixed. Before mixing the data filled a square, afterwards a parallelogram. The true directions $\mathbf a_1,\mathbf a_2$ run along its **edges**. They are not orthogonal, and PCA's axes, always orthogonal, miss them. But you can *see* the edges. The shape, that is, the non-Gaussianity, carries the information that the covariance does not have.

Keep two steps in mind. Whitening turns the parallelogram back into a **rotated square**. Then one question is left: by which angle?

### Step 3 — Full development

#### Independent is more than uncorrelated

Uncorrelated: $\mathbb E[y_1y_2]=\mathbb E[y_1]\mathbb E[y_2]$. Independent: $\mathbb E[f(y_1)g(y_2)]=\mathbb E[f(y_1)]\,\mathbb E[g(y_2)]$ for *all* functions $f,g$. The first is one equation, the second infinitely many.

The standard counterexample: $y_1$ symmetric around zero, $y_2=y_1^2$. Then $\operatorname{cov}[y_1,y_2]=\mathbb E[y_1^3]=0$, yet $y_1$ determines $y_2$ completely. Only for *jointly Gaussian* variables are the two notions the same, since the covariance is all they have.

#### The model, and why Gaussian sources are hopeless

ICA in its basic form has as many sensors as sources and no noise:

$$\mathbf x=\mathbf A\mathbf z,\qquad p(\mathbf z)=\prod_{j=1}^Dp_j(z_j),\qquad\mathbf z=\mathbf V\mathbf x,\quad\mathbf V=\mathbf A^{-1}.$$

We may assume that $\mathbf x$ is centred and the sources have unit variance, because a factor can be moved between $\mathbf A$ and $\mathbf z$.

> [!MATH]
> **Why the sources must not be Gaussian.** Suppose $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$ and let $\mathbf R$ be any orthogonal matrix. The sources $\mathbf z'=\mathbf R\mathbf z$ are again $\mathcal N(\mathbf 0,\mathbf I)$, so independent, and with $\mathbf A'=\mathbf A\mathbf R^\top$ they give $\mathbf A'\mathbf z'=\mathbf A\mathbf z$: *the same data*. Formally, $\mathbf x\sim\mathcal N(\mathbf 0,\mathbf A\mathbf A^\top)$ contains only $\mathbf A\mathbf A^\top=\mathbf A'\mathbf A'^\top$. A symmetric matrix has $D(D+1)/2$ numbers; $\mathbf A$ has $D^2$. The missing $D(D-1)/2$ are exactly a rotation.
>
> For non-Gaussian sources the rotation *is* determined: if at most one source is Gaussian, $\mathbf A$ is identifiable up to the order, the sign and the scale of its columns (Comon's theorem).

Those three ambiguities never go away. ICA cannot tell you which voice is "first", how loud it was, or whether the wave was upside down.

#### Whitening does half of the work

Whiten the data: $\mathbf y=\boldsymbol\Lambda^{-1/2}\mathbf U^\top\mathbf x$. Then $\mathbf y=\tilde{\mathbf A}\mathbf z$ with $\mathbf I=\operatorname{cov}[\mathbf y]=\tilde{\mathbf A}\operatorname{cov}[\mathbf z]\tilde{\mathbf A}^\top=\tilde{\mathbf A}\tilde{\mathbf A}^\top$. So the remaining mixing matrix is **orthogonal**. From $D^2$ unknowns we are down to $D(D-1)/2$; in two dimensions, one angle.

#### Maximum likelihood, and infomax

Change of variables (P1.4), with $\mathbf v_j^\top$ the $j$-th row of $\mathbf V$:

$$\boxed{\;\ln p(\mathbf X\mid\mathbf V)=N\ln\lvert\det\mathbf V\rvert+\sum_{n=1}^N\sum_{j=1}^D\ln p_j(\mathbf v_j^\top\mathbf x_n)\;}$$

The first term stops $\mathbf V$ from squashing everything to zero. With $\varphi_j(z)=\frac{d}{dz}\ln p_j(z)$ the gradient per example is

$$\nabla_{\mathbf V}=\mathbf V^{-\top}+\boldsymbol\varphi(\mathbf z)\mathbf x^\top .$$

Multiply from the right by $\mathbf V^\top\mathbf V\succ0$, still an ascent direction, and the inverse disappears. This is the **natural gradient** rule of Amari:

$$\mathbf V\leftarrow\mathbf V+\eta\big(\mathbf I+\boldsymbol\varphi(\mathbf z)\mathbf z^\top\big)\mathbf V .$$

Which prior $p_j$? Surprisingly, it need not be exact. For speech and natural signals a *heavy-tailed* density works, for example $p(z)=\frac1{\pi\cosh z}$ with $\varphi(z)=-\tanh z$, or the logistic density, $\ln p(z)=-2\ln\cosh(z/2)-\ln4$. What matters is that it leans to the correct side of the Gaussian. The stationarity condition $\mathbb E[\varphi(z_i)z_j]=0$ for $i\ne j$ is precisely a *nonlinear* decorrelation. With Gaussian $p_j$, $\varphi(z)=-z$, it would be ordinary decorrelation, which any rotation satisfies.

**Infomax** (Bell and Sejnowski) arrives from another side. Send $z_j$ through a squashing function $g_j$ and maximize the entropy of the outputs. The entropy is $\mathbb H[\mathbf x]+\ln\lvert\det\mathbf V\rvert+\sum_j\mathbb E[\ln g_j'(\mathbf v_j^\top\mathbf x)]$. Choose $g_j'=p_j$, the squashing function equal to the cumulative distribution of the source, and this *is* the likelihood. Different story, same algorithm.

#### Looking for the least Gaussian direction

By the central limit theorem a sum of independent variables is "more Gaussian" than its parts. So a mixture is more Gaussian than a pure source. Turn that around: **search for the projection that is *least* Gaussian; it is a source.**

Measure non-Gaussianity by the **negentropy**. For a variable $y$ with variance $\sigma^2$,

$$J(y)=\mathbb H[\mathcal N(0,\sigma^2)]-\mathbb H[y]\ge0,$$

non-negative because the Gaussian has the largest entropy for a given variance (P1.6). For unit variance, the uniform density has $J=1.419-1.242=0.176$ nats and the Laplace density $1.419-1.347=0.072$.

> [!MATH]
> **All roads meet.** For whitened data and orthogonal $\mathbf V$ the mutual information of the outputs is
>
> $$\mathbb I(z_1,\dots,z_D)=\sum_j\mathbb H[z_j]-\mathbb H[\mathbf V\mathbf y]=\sum_j\mathbb H[z_j]-\mathbb H[\mathbf y]=\text{const}-\sum_jJ(z_j).$$
>
> The joint entropy does not change under a rotation. So *minimum mutual information*, *maximum total negentropy* and *maximum likelihood* with the correct source densities are the same problem.

Entropy is hard to estimate from samples, so approximate it. Two practical contrasts:

- **Excess kurtosis** $\kappa(y)=\mathbb E[y^4]-3$ for unit variance. It is zero for a Gaussian, $-1.2$ for a uniform (*sub-Gaussian*, flat), and $+3$ for a Laplace density (*super-Gaussian*, peaked with heavy tails). Speech is strongly super-Gaussian. The fourth power makes kurtosis the servant of a few outliers.
- **Robust contrasts** $J(y)\approx c\,\big(\mathbb E[G(y)]-\mathbb E[G(\nu)]\big)^2$, $\nu\sim\mathcal N(0,1)$, with $G(y)=\ln\cosh y$.

#### FastICA

Find $\mathbf v$ with $\lVert\mathbf v\rVert=1$ such that $\mathbb E[G(\mathbf v^\top\mathbf y)]$ is extremal, for white $\mathbf y$. Let $g=G'$. The Lagrange condition is

$$F(\mathbf v)=\mathbb E[\mathbf y\,g(\mathbf v^\top\mathbf y)]-\beta\mathbf v=\mathbf 0 .$$

Apply Newton's method. The Jacobian is $\mathbb E[\mathbf y\mathbf y^\top g'(\mathbf v^\top\mathbf y)]-\beta\mathbf I$. Since $\mathbf y$ is white, approximate the first term by $\mathbb E[\mathbf y\mathbf y^\top]\,\mathbb E[g'(\mathbf v^\top\mathbf y)]=\mathbb E[g']\,\mathbf I$. The matrix is now a multiple of the identity, and inverting it is free:

$$\mathbf v^{+}=\mathbf v-\frac{\mathbb E[\mathbf y\,g(\mathbf v^\top\mathbf y)]-\beta\mathbf v}{\mathbb E[g'(\mathbf v^\top\mathbf y)]-\beta} .$$

Multiply by the scalar $\beta-\mathbb E[g']$. The terms with $\beta\mathbf v$ cancel, and since we normalize anyway the scalar does not matter:

$$\boxed{\;\mathbf v\leftarrow\mathbb E[\mathbf y\,g(\mathbf v^\top\mathbf y)]-\mathbb E[g'(\mathbf v^\top\mathbf y)]\,\mathbf v,\qquad\mathbf v\leftarrow\mathbf v/\lVert\mathbf v\rVert\;}$$

No step size, and very fast convergence. With $G=\frac14y^4$ it is the kurtosis version, $\mathbf v\leftarrow\mathbb E[\mathbf y(\mathbf v^\top\mathbf y)^3]-3\mathbf v$. For several components keep them orthogonal: one after another (*deflation*: subtract the projections on those already found), or all at once (*symmetric*: replace $\mathbf V$ by $\mathbf U\mathbf R^\top$, where $\mathbf V=\mathbf U\mathbf D\mathbf R^\top$ is its SVD). The second does not let errors pile up on the last component.

If there is noise, or if there are more sources than sensors, inversion is no longer possible. Then treat ICA as a latent variable model with a non-Gaussian prior, for instance a mixture of Gaussians for each source, and use (variational) EM: *independent factor analysis*.

#### Slow feature analysis

A zebra walks past. Each pixel jumps between black and white; the concept "zebra on the left" changes slowly. **Slowness principle:** the important things in the world change more slowly than the raw sensor values. So look for features $f(\mathbf x_t)$ that vary as slowly as possible over time:

$$\min_{\boldsymbol\theta}\;\mathbb E_t\big[(f_i(\mathbf x_{t+1})-f_i(\mathbf x_t))^2\big]\quad\text{s.t.}\quad\mathbb E[f_i]=0,\;\;\mathbb E[f_i^2]=1,\;\;\mathbb E[f_if_j]=0\;(j\lt i).$$

Each constraint blocks a cheat. Without unit variance, the constant $f=0$ wins. Without decorrelation, all features would be copies of the slowest one. The mean constraint makes the solution unique.

For linear features $f_i(\mathbf x)=\mathbf w_i^\top\mathbf x$ this has a closed form. Whiten: $\mathbf y=\boldsymbol\Lambda^{-1/2}\mathbf U^\top(\mathbf x-\bar{\mathbf x})$. The constraints now say that the $\mathbf v_i$ are orthonormal, and the objective is $\mathbf v^\top\operatorname{cov}[\dot{\mathbf y}]\mathbf v$ with $\dot{\mathbf y}_t=\mathbf y_{t+1}-\mathbf y_t$. So the slowest features are the eigenvectors with the **smallest** eigenvalues of the covariance of the temporal differences. *SFA is a PCA of the changes, after a PCA of the values, read from the bottom.*

Expand the input first with quadratic terms $x_ix_j$, and the same linear algebra gives nonlinear features. Trained on patches moving over natural images, quadratic SFA develops units that resemble the complex cells of the visual cortex. Stacked, it learns *where* a simulated rat is and *in which direction* it looks. One can even calculate in advance what SFA will learn, a rare virtue among deep models. Its weak point: slowness can be too strong a prior. A small fast ball in a video is important, and SFA ignores it.

#### Sparse coding

Now allow **more causes than dimensions**, $L\gt D$ (an *overcomplete* dictionary), but insist that few are active at a time. A sentence uses ten words from a dictionary of fifty thousand. The model is $\mathbf x=\mathbf W\mathbf z+\boldsymbol\epsilon$ with a Laplace prior on $\mathbf z$. The columns of $\mathbf W$ are called **atoms**. The MAP code of an example is a lasso (P2.11):

$$\mathbf z_n=\arg\min_{\mathbf z}\;\tfrac12\lVert\mathbf x_n-\mathbf W\mathbf z\rVert^2+\lambda\lVert\mathbf z\rVert_1 ,$$

and the dictionary minimizes the sum of these costs subject to $\lVert\mathbf w_j\rVert\le1$. Without this constraint one could shrink $\mathbf z$ and grow $\mathbf W$, and the penalty would mean nothing.

**Worked example.** Three atoms in the plane: $\mathbf e_1$, $\mathbf e_2$, $\frac1{\sqrt2}(1,1)$. Code $\mathbf x=(1,1)$ with $\lambda=0.2$.

| Code $\mathbf z$ | Residual | Cost |
|---|---|---|
| $(0.8,\,0.8,\,0)$, only axis atoms | $(0.2,0.2)$ | $0.04+0.32=0.36$ |
| $(0,\,0,\,\sqrt2-0.2)=(0,0,1.214)$ | $(0.141,0.141)$ | $0.02+0.243=0.263$ ✓ |

Optimality: $\mathbf W^\top\mathbf r=(0.141,0.141,0.2)$. It equals $\lambda$ on the active atom and is smaller on the others ✓. The minimum-$\ell_2$ solution would be $(0.5,0.5,0.707)$: a bit of everything. Sparse coding *chooses an explanation*.

**Learning** alternates, exactly like $K$-means and EM:

1. *Inference:* with $\mathbf W$ fixed, solve a lasso for each example, by ISTA or its accelerated form: $\mathbf z\leftarrow\operatorname{soft}\big(\mathbf z+\eta\mathbf W^\top(\mathbf x-\mathbf W\mathbf z),\,\eta\lambda\big)$.
2. *Dictionary update:* with all codes fixed, least squares for $\mathbf W$, then rescale the columns.

Each subproblem is convex. The joint problem is not, so different starts give different dictionaries. With exactly one active atom, and its coefficient fixed at one, we are back at $K$-means: *vector quantization is sparse coding with one word per sentence*.

What do you get on patches of natural images? PCA yields global waves, because the statistics of images are the same everywhere in the picture. Sparse coding and ICA yield small, localized, oriented **edge detectors** that look like Gabor filters, and like the receptive fields of the simple cells in area V1 (Olshausen and Field, 1996). The same kind of filter turns up in the first layer of every convolutional network (Part 9). When three so different methods agree, the regularity is in the *world*.

Some fine print, from Goodfellow (§13.4). The encoder is not a function you compute but an *optimization you run*. That is slow and needs care when you want gradients through it. On the other hand it always finds a good code for the given dictionary, also for unusual inputs, where a learned encoder fails. Samples from the *prior* are never exactly sparse, since a Laplace variable is zero with probability zero. Only the *MAP estimates* have exact zeros. A true sparse prior is spike-and-slab (P2.11).

**Compressed sensing, a preview.** You measure only $M\ll D$ random projections $\mathbf y=\mathbf R\mathbf x+\boldsymbol\epsilon$. Hopeless in general. But if $\mathbf x=\mathbf W\mathbf z$ with $\mathbf z$ having only $s$ non-zeros, solve the lasso with the matrix $\mathbf R\mathbf W$, and $\mathbf x$ can be recovered from a number of measurements of the order of $s\ln(L/s)$. That is why some MRI scans take minutes less. The same idea repairs images: delete the rows of the missing pixels, infer $\mathbf z$ from the rest, and multiply by the full $\mathbf W$ (*inpainting*). More in Part 11.

### Step 4 — Algorithmic recipe

**FastICA:** centre; whiten; random orthogonal $\mathbf V$; fixed-point update for all columns; symmetric orthogonalization; repeat until $\lvert\mathbf v_j^\top\mathbf v_j^{\text{old}}\rvert=1$. Cost $O(ND^2)$ per iteration.

```python
import numpy as np

def whiten(X):
    X = X - X.mean(0); lam, U = np.linalg.eigh(X.T @ X/len(X))
    return X @ U/np.sqrt(lam)                            # identity covariance

def fastica(Y, rng, iters=200):                          # Y must be whitened
    D = Y.shape[1]; V = np.linalg.qr(rng.normal(size=(D, D)))[0]
    for _ in range(iters):
        A = Y @ V; g = np.tanh(A)                        # G = log cosh, g = tanh
        U, _, Rt = np.linalg.svd(Y.T @ g/len(Y) - V*(1 - g**2).mean(0))
        old, V = V, U @ Rt                               # symmetric orthogonalization
        if np.allclose(abs((old*V).sum(0)), 1, atol=1e-10): break
    return Y @ V

def worst(S, Z):                                         # weakest |corr| of a source with its best match
    return abs(np.corrcoef(S.T, Z.T)[:2, 2:]).max(1).min()

rng = np.random.default_rng(0); N = 5000; A = np.array([[2., 3.], [2., 1.]])
draw = {"uniform": lambda: rng.uniform(-1, 1, (N, 2)), "Laplace": lambda: rng.laplace(size=(N, 2)),
        "Gaussian": lambda: rng.normal(size=(N, 2))}
for name, f in draw.items():
    res = []
    for _ in range(6):
        S = f(); Y = whiten(S @ A.T); res.append(worst(S, fastica(Y, rng)))
    print(f"{name:9s} whitening only {worst(S, Y):.3f}   FastICA on six data sets", np.round(res, 3))

# slow feature analysis: a slow wave hidden under a fast one with 25 times the variance
t = np.linspace(0, 4*np.pi, 2000); slow = np.sin(t)
X = np.c_[slow, 5*np.sin(37*t)] @ np.array([[1, .5], [.8, -1]])
Y = whiten(X); dY = np.diff(Y, axis=0)
lam, V = np.linalg.eigh(dY.T @ dY/len(dY))               # SMALLEST eigenvalue = slowest
pc1 = np.linalg.svd(X - X.mean(0), full_matrices=False)[0][:, 0]
corr = lambda a: round(abs(np.corrcoef(a, slow)[0, 1]), 3)
print("|corr| with the slow wave: SFA", corr(Y @ V[:, 0]), "  first principal component", corr(pc1))
```

```text
uniform   whitening only 0.750   FastICA on six data sets [1. 1. 1. 1. 1. 1.]
Laplace   whitening only 0.752   FastICA on six data sets [1. 1. 1. 1. 1. 1.]
Gaussian  whitening only 0.742   FastICA on six data sets [0.99  0.711 0.983 1.    0.807 0.997]
|corr| with the slow wave: SFA 1.0   first principal component 0.038
```

After whitening alone each source is still a mixture (0.75). FastICA finds uniform and Laplace sources perfectly, in six out of six data sets. With Gaussian sources the answer is a lottery: sometimes 1.0 by luck, sometimes 0.71. *No error message appears.* SFA finds the quiet slow wave that PCA cannot see, because PCA looks at size and SFA at tempo.

**Dictionary learning:** 24 hidden atoms in 16 dimensions, three active in each example.

```python
import numpy as np

def fista(X, W, lam, iters=60):                          # sparse codes for all rows of X at once
    Z = B = np.zeros((len(X), W.shape[1])); eta, s = 1/np.linalg.norm(W, 2)**2, 1.
    for _ in range(iters):
        A = B - eta*(B @ W.T - X) @ W
        new = np.sign(A)*np.maximum(abs(A) - eta*lam, 0) # soft threshold: exact zeros
        s, prev = (1 + np.sqrt(1 + 4*s*s))/2, s
        B = new + (prev - 1)/s*(new - Z); Z = new
    return Z
unit = lambda W: W/np.linalg.norm(W, axis=0)

rng = np.random.default_rng(0); N, D, L = 2000, 16, 24   # twice as many atoms as dimensions
W0 = unit(rng.normal(size=(D, L))); Z0 = np.zeros((N, L))
for z in Z0: z[rng.choice(L, 3, replace=False)] = rng.choice([-1, 1], 3)*rng.uniform(1, 2, 3)
X = Z0 @ W0.T; W = unit(X[rng.choice(N, L, replace=False)].T)
for it in range(80):
    Z = fista(X, W, .15)                                 # step 1: lasso for the codes
    W = unit(np.linalg.solve(Z.T @ Z + 1e-3*np.eye(L), Z.T @ X).T)   # step 2: least squares
print("atoms recovered (|cosine| > 0.95):", int((abs(W0.T @ W).max(1) > .95).sum()), "of", L)
print("exact zeros in the codes:", round((Z == 0).mean(), 2), "  true fraction:", 1 - 3/L)
```

```text
atoms recovered (|cosine| > 0.95): 24 of 24
exact zeros in the codes: 0.82   true fraction: 0.875
```

### Step 5 — Cross-book synthesis

| Aspect | Bishop §12.4.1 | Murphy §12.6, 13.8 | Goodfellow §13.2–13.4 | Mine |
|---|---|---|---|---|
| ICA | in two pages, as a non-Gaussian latent model | **ML, FastICA, negentropy, mutual information, infomax** | ICA as a family; nonlinear ICA (NICE), topographic ICA | the Newton step written out; the Gaussian lottery in code |
| SFA | — | — | **the only source** | "PCA of the changes" |
| Sparse coding | — | **dictionary learning, compressed sensing, inpainting** | **the encoder as an optimizer** | the three-atom example |

> [!TEACHER NOTE]
> **One equation, many methods.** $\mathbf x=\mathbf W\mathbf z+\text{noise}$. Prior one-hot: $K$-means and mixtures. Prior Gaussian: PPCA and FA. Independent and heavy-tailed: ICA. Laplace and overcomplete: sparse coding. Non-negative: NMF. A Dirichlet on the simplex: topic models. If you must describe this Part in one line on a whiteboard, write the equation and then the list of priors.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **ICA is not "better PCA".** PCA *ranks and reduces*. ICA does neither: it returns as many components as you ask for, unordered and without a scale. The usual pipeline is PCA to reduce and whiten, then ICA to rotate.

Check yourself.

> [!CHECKPOINT]
>
> 1. One source is Gaussian and one is uniform. Can ICA separate them? *(Yes. At most one Gaussian is allowed.)*
> 2. In a 2-D whitened scatter plot of two uniform sources, where are the ICA directions? *(Perpendicular to the sides of the square, not along its diagonals.)*
> 3. Set $\lambda$ in sparse coding above $\max_j\lvert\mathbf w_j^\top\mathbf x\rvert$. What is the code? *($\mathbf z=\mathbf 0$.)*

---
## P5.8 — Nonlinear Dimensionality Reduction

### Step 1 — Intuition

Roll up a sheet of paper with a map on it. Two cities that were a metre apart on the map may now almost touch through the air. An ant that walks on the paper still needs the full metre. PCA measures through the air. **To unroll the paper we must learn to think like the ant.**

Three strategies follow. Lift the data into a space where the sheet *is* flat, and do PCA there (kernel PCA). Invent flat coordinates and a random smooth map that bends them into the data (GPLVM). Or measure only between close neighbours, where air and paper agree, and sew the local pieces together (Isomap, LLE).

> [!INTUITION]
> Locally, every smooth surface looks flat. That is why people believed for so long that the earth is flat. All manifold methods use this belief where it is right, in small neighbourhoods, and refuse to use it where it is wrong.

### Step 2 — Visual mental model

| Picture | Method | What it keeps |
|---|---|---|
| two rings pulled apart by a new, invisible axis | kernel PCA | inner products in feature space |
| a rubber sheet pushed through the points | GPLVM | a smooth map from latent space to data |
| walking distances on a road network | Isomap | geodesic distances |
| a patchwork: every patch glued to its neighbours | LLE | local linear reconstruction weights |

### Step 3 — Full development

#### Kernel PCA

Map every point to features $\boldsymbol\phi(\mathbf x)$, perhaps infinitely many. Suppose for a moment that they are centred, $\sum_n\boldsymbol\phi(\mathbf x_n)=\mathbf 0$. PCA in feature space needs the eigenvectors of $\mathbf C=\frac1N\sum_n\boldsymbol\phi(\mathbf x_n)\boldsymbol\phi(\mathbf x_n)^\top$:

$$\frac1N\sum_n\boldsymbol\phi(\mathbf x_n)\{\boldsymbol\phi(\mathbf x_n)^\top\mathbf v\}=\lambda\mathbf v .$$

For $\lambda\gt0$ the left side is a combination of the $\boldsymbol\phi(\mathbf x_n)$, hence so is $\mathbf v$: $\mathbf v=\sum_na_n\boldsymbol\phi(\mathbf x_n)$. Insert this, multiply by $\boldsymbol\phi(\mathbf x_l)^\top$, and use $k(\mathbf x,\mathbf x')=\boldsymbol\phi(\mathbf x)^\top\boldsymbol\phi(\mathbf x')$ with $K_{nm}=k(\mathbf x_n,\mathbf x_m)$:

$$\mathbf K^2\mathbf a=\lambda N\,\mathbf K\mathbf a\qquad\Longleftarrow\qquad\boxed{\;\mathbf K\mathbf a=\lambda N\,\mathbf a\;}$$

(Solutions that differ by a null vector of $\mathbf K$ give the same projections.) The features have disappeared; only the $N\times N$ matrix remains.

**Normalization.** $1=\mathbf v^\top\mathbf v=\mathbf a^\top\mathbf K\mathbf a=\lambda N\,\mathbf a^\top\mathbf a$. So divide the unit eigenvector of $\mathbf K$ by the square root of its eigenvalue $\lambda N$.

**Projection of any point, old or new:**

$$y_j(\mathbf x)=\boldsymbol\phi(\mathbf x)^\top\mathbf v_j=\sum_na_{jn}k(\mathbf x,\mathbf x_n).$$

**Centring.** We cannot subtract a mean we cannot write down. But we can subtract it *inside the kernel*. With $\tilde{\boldsymbol\phi}(\mathbf x_n)=\boldsymbol\phi(\mathbf x_n)-\frac1N\sum_l\boldsymbol\phi(\mathbf x_l)$,

$$\tilde K_{nm}=\tilde{\boldsymbol\phi}(\mathbf x_n)^\top\tilde{\boldsymbol\phi}(\mathbf x_m)=K_{nm}-\frac1N\sum_lK_{lm}-\frac1N\sum_lK_{nl}+\frac1{N^2}\sum_{l,l'}K_{ll'},$$

$$\boxed{\;\tilde{\mathbf K}=\mathbf K-\mathbf 1_N\mathbf K-\mathbf K\mathbf 1_N+\mathbf 1_N\mathbf K\mathbf 1_N=\mathbf H\mathbf K\mathbf H,\qquad\mathbf H=\mathbf I-\mathbf 1_N\;}$$

where $\mathbf 1_N$ is the matrix with every entry $1/N$. For a new point, centre its kernel row with the *training* means: $\tilde k(\mathbf x,\mathbf x_n)=k(\mathbf x,\mathbf x_n)-\operatorname{mean}_l k(\mathbf x,\mathbf x_l)-\operatorname{mean}_lK_{ln}+\operatorname{mean}_{l,l'}K_{ll'}$.

**Worked example.** Points $-1,0,1$ and $k(x,x')=(xx')^2$, whose feature is simply $\phi(x)=x^2$. Then

$$\mathbf K=\begin{pmatrix}1&0&1\\0&0&0\\1&0&1\end{pmatrix},\qquad\tilde{\mathbf K}=\frac19\begin{pmatrix}1&-2&1\\-2&4&-2\\1&-2&1\end{pmatrix}.$$

One non-zero eigenvalue, $\frac23$, with the unit eigenvector $\frac1{\sqrt6}(1,-2,1)$. The projections are $\sqrt{2/3}$ times this vector: $(\frac13,-\frac23,\frac13)$. Compare the centred feature $x^2-\frac23=(\frac13,-\frac23,\frac13)$ ✓. Linear PCA would have ordered the points $-1,0,1$. Kernel PCA says that $-1$ and $1$ are the same and $0$ is different.

Three facts to keep in mind. There can be more than $D$ components, up to $N-1$. The cost is $O(N^3)$, not dependent on $D$. And in general you cannot go back: the point $\sum_jy_j\mathbf v_j$ in feature space usually has no **pre-image** $\mathbf x$, so reconstruction needs an approximation.

With an RBF kernel, kernel PCA is a close relative of spectral clustering: both take eigenvectors of a similarity matrix. One centres it, the other normalizes it by degree.

#### GPLVM: turn PPCA around

PPCA puts a prior on $\mathbf z$ and *optimizes* $\mathbf W$. Do the opposite: put a prior on $\mathbf W$, integrate it out, and optimize $\mathbf Z$. With $\mathbf w_i\sim\mathcal N(\mathbf 0,\mathbf I)$ for each output dimension $i$, column $i$ of the centred data matrix is $\mathbf Z\mathbf w_i+\boldsymbol\epsilon$, so

$$p(\mathbf X\mid\mathbf Z)=\prod_{i=1}^D\mathcal N(\mathbf X_{:,i}\mid\mathbf 0,\mathbf K_z),\qquad\mathbf K_z=\mathbf Z\mathbf Z^\top+\sigma^2\mathbf I .$$

That is a product of $D$ **Gaussian processes** (Part 3) with a linear kernel, all sharing the same unknown inputs $\mathbf Z$. The optimum is again PCA. But now nothing forces the kernel to be linear. Choose an RBF kernel, $K_{z,nm}=e^{-\lVert\mathbf z_n-\mathbf z_m\rVert^2/2\ell^2}+\sigma^2\delta_{nm}$, and you have a nonlinear latent variable model, the **GPLVM** (Lawrence):

$$\ln p(\mathbf X\mid\mathbf Z)=-\frac D2\ln\lvert\mathbf K_z\rvert-\frac12\operatorname{tr}(\mathbf K_z^{-1}\mathbf X\mathbf X^\top)+\text{const}.$$

Maximize over $\mathbf Z$ and the kernel parameters by gradient, starting from PCA: $\frac{\partial\ln p}{\partial\mathbf K_z}=\frac12(\mathbf K_z^{-1}\mathbf X\mathbf X^\top\mathbf K_z^{-1}-D\mathbf K_z^{-1})$, then the chain rule.

Note the direction. Kernel PCA maps *data to latent*: easy projection, no reconstruction. The GPLVM maps *latent to data*: reconstruction with error bars, but projecting a new point is an optimization. It keeps points that are far apart in data space apart in latent space; it does not promise that close points stay close. On the oil-flow data in Murphy, the nearest-neighbour errors in a 2-D latent space are 20 for PCA, 13 for kernel PCA and 4 for the GPLVM. The price is $O(N^3)$ per gradient and local optima.

#### Isomap: walk, do not fly

*Classical multidimensional scaling* (MDS) recovers coordinates from distances. If $D^{(2)}_{nm}=\lVert\mathbf x_n-\mathbf x_m\rVert^2$, double centring gives inner products:

$$-\tfrac12\mathbf H\mathbf D^{(2)}\mathbf H=\tilde{\mathbf X}\tilde{\mathbf X}^\top,$$

because $\lVert\mathbf x_n\rVert^2$ depends only on the row and $\lVert\mathbf x_m\rVert^2$ only on the column, and $\mathbf H$ removes both. The top eigenvectors times $\sqrt{\text{eigenvalue}}$ are the coordinates: PCA once more. **Isomap** changes one thing, the distances:

1. connect each point to its $k$ nearest neighbours, with the Euclidean distance as edge length;
2. approximate the **geodesic** distance by the shortest path in this graph (Dijkstra);
3. do classical MDS on the geodesic distances.

One wrong edge, a *short circuit* between two layers of the roll, destroys the global geometry. Take $k$ large enough for a connected graph and no larger. Holes in the manifold also bend the paths.

#### Locally linear embedding

**LLE** never measures a long distance.

1. Reconstruct each point from its neighbours: minimize $\sum_n\lVert\mathbf x_n-\sum_{m\in\mathcal N(n)}W_{nm}\mathbf x_m\rVert^2$ subject to $\sum_mW_{nm}=1$. These weights do not change when a patch is rotated, scaled or moved. They describe the geometry *inside* the patch.
2. Find low-dimensional points with the same weights: minimize over $\mathbf Z$

$$\sum_n\Big\lVert\mathbf z_n-\sum_mW_{nm}\mathbf z_m\Big\rVert^2=\operatorname{tr}\big(\mathbf Z^\top(\mathbf I-\mathbf W)^\top(\mathbf I-\mathbf W)\mathbf Z\big),\qquad\frac1N\mathbf Z^\top\mathbf Z=\mathbf I .$$

The solution is given by the bottom eigenvectors of the sparse matrix $(\mathbf I-\mathbf W)^\top(\mathbf I-\mathbf W)$, without the constant one, whose eigenvalue is $0$. *Laplacian eigenmaps* do the same with the graph Laplacian of P5.1: spectral clustering without the last $K$-means step.

#### Older and newer relatives

*Principal curves* pass through the middle of the data: each point of the curve is the mean of the data projecting onto it. The *self-organizing map* is $K$-means in which the centres sit on a grid and pull their grid neighbours along; it is useful but has no objective function. The *generative topographic mapping* is its probabilistic version: a Gaussian mixture whose centres are the images of a latent grid under a smooth map, trained by EM. In practice you will also meet **t-SNE** and **UMAP**. They match neighbourhood probabilities in two dimensions and draw beautiful islands. Read which points are neighbours; do *not* read the sizes of the islands or the distances between them.

### Step 4 — Algorithmic recipe

**Kernel PCA:** (1) $\mathbf K$; (2) centre; (3) top eigenvectors; (4) divide by $\sqrt{\text{eigenvalue}}$; (5) project with centred kernel rows. **Isomap:** neighbour graph, shortest paths, MDS.

```python
import numpy as np
from scipy.sparse.csgraph import shortest_path

def sqdist(A, B): return np.maximum((A**2).sum(1)[:, None] + (B**2).sum(1) - 2*A @ B.T, 0)

def kpca(X, kernel, L):
    K = kernel(X, X); r, m = K.mean(0), K.mean()
    lam, A = np.linalg.eigh(K - r - r[:, None] + m)       # centred Gram matrix
    lam, A = lam[::-1][:L], A[:, ::-1][:, :L]
    A = A/np.sqrt(lam)                                    # makes each feature-space axis a unit vector
    def project(Xnew):                                    # works for new points too
        k = kernel(Xnew, X)
        return (k - k.mean(1, keepdims=True) - r + m) @ A
    return project

def classical_mds(D2, L):
    H = np.eye(len(D2)) - 1/len(D2); lam, U = np.linalg.eigh(-.5*H @ D2 @ H)
    return U[:, ::-1][:, :L]*np.sqrt(lam[::-1][:L])

rng = np.random.default_rng(0)
t = rng.uniform(0, 2*np.pi, 300); y = np.repeat([0, 1], 150)
X = np.c_[np.cos(t), np.sin(t)]*np.where(y, 3., 1.)[:, None] + rng.normal(0, .1, (300, 2))
pca = np.linalg.svd(X - X.mean(0), full_matrices=False); pca = pca[0]*pca[1]
lin = kpca(X, lambda A, B: A @ B.T, 2)(X)
print("linear kernel gives PCA:", np.allclose(abs(lin), abs(pca)))
Z = kpca(X, lambda A, B: np.exp(-sqdist(A, B)/2), 3)(X)
best = lambda z: max(max(((z > c) == y).mean(), ((z <= c) == y).mean()) for c in z)
print("rings, best threshold on one coordinate: PCA", round(max(map(best, pca.T)), 3),
      " kernel PCA", round(max(map(best, Z.T)), 3))

s = np.sort(rng.uniform(1.5*np.pi, 4.5*np.pi, 500))       # position along a spiral
X = np.c_[s*np.cos(s), s*np.sin(s)]
D = np.sqrt(sqdist(X, X)); G = np.zeros_like(D)
for i, nb in enumerate(np.argsort(D, 1)[:, 1:7]): G[i, nb] = D[i, nb]      # 6-neighbour graph
geo = shortest_path(G, directed=False)
arc = .5*(s*np.sqrt(1 + s**2) + np.arcsinh(s))            # true length along the spiral
corr = lambda z: round(abs(np.corrcoef(z[:, 0], arc)[0, 1]), 4)
print("spiral, |corr| with arc length: PCA", corr(classical_mds(D**2, 1)), " Isomap", corr(classical_mds(geo**2, 1)))
```

```text
linear kernel gives PCA: True
rings, best threshold on one coordinate: PCA 0.723  kernel PCA 1.0
spiral, |corr| with arc length: PCA 0.2965  Isomap 1.0
```

With a linear kernel we recover PCA exactly: the best unit test for a kernel PCA. With an RBF kernel one coordinate separates the rings perfectly. Isomap measures position along the spiral with correlation $1.0000$ (to four digits), where PCA has $0.30$.

### Step 5 — Cross-book synthesis

| Aspect | Bishop §12.3–12.4.3 | Murphy §14.4.4, 15.5 | Goodfellow §5.11.3, 13.5 | Mine |
|---|---|---|---|---|
| Kernel PCA | **derivation, centring, pre-images** | algorithm, comparison with PCA and GPLVM on oil-flow data | — | the three-point example; a link to spectral clustering |
| GPLVM | — | **derivation as dual PPCA, motion capture** | — | — |
| Manifolds | a survey: MDS, LLE, Isomap, GTM, SOM | — | **why data lie near manifolds** | LLE and Isomap as eigenproblems |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Kernel PCA with a badly chosen width is useless in two ways.** Very narrow RBF: $\mathbf K\to\mathbf I$, all points are equally far apart, and all eigenvalues are equal. Very wide: $1-\frac{\lVert\mathbf x-\mathbf x'\rVert^2}{2\sigma^2}$ takes over, and you get linear PCA back. A width near the median distance to the neighbours is a decent start.

Check yourself.

> [!CHECKPOINT]
>
> 1. Kernel PCA for $N=50$, $D=3$, RBF kernel. How many components can there be? *(Up to 49.)*
> 2. Why must the weights in LLE sum to one? *(So that adding the same vector to all points changes nothing.)*
> 3. Isomap on data from a flat plane gives what? *(PCA, up to small errors of the graph distances.)*

---
## P5.9 — Latent Variables for Discrete and Relational Data

### Step 1 — Intuition

So far $\mathbf x$ was a vector of numbers. Now take the data on which the internet runs: words in documents, friendships between people, ratings of films. These are **tables of counts, links and scores**, mostly empty and never Gaussian.

One idea covers them all. *Every table can be explained as a product of two thinner tables.* A document does not choose words. It chooses topics, and topics choose words. You do not like films. You like slow stories and good music, and films have these to different degrees.

> [!INTUITION]
> A mixture model says: this newspaper article is about sport. An **admixture** says: 70 % sport, 20 % law, 10 % medicine. It is a story about a footballer in court with a broken leg. The first gives a label to each *document*. The second gives a label to each *word*.

### Step 2 — Visual mental model

$$\underbrace{\text{documents}\times\text{words}}_{\text{huge, sparse}}\;\approx\;\underbrace{\text{documents}\times\text{topics}}_{\text{who talks about what}}\;\times\;\underbrace{\text{topics}\times\text{words}}_{\text{what a topic sounds like}}$$

Change the captions and you have users × films, or people × people. Change the constraints on the two factors and you have the methods of this module:

| Constraint on the factors | Method |
|---|---|
| none, squared error | SVD, latent semantic analysis |
| non-negative | NMF |
| rows are probability vectors, Dirichlet priors | LDA |
| Gaussian priors, only *observed* entries count | PMF |
| one-hot rows on both sides | biclustering, stochastic block model |

### Step 3 — Full development

#### Non-negative matrix factorization

Given $\mathbf V\ge0$ ($N\times D$), find $\mathbf W\ge0$ ($N\times L$) and $\mathbf H\ge0$ ($L\times D$) with $\mathbf V\approx\mathbf W\mathbf H$. Each row of $\mathbf V$ is a *sum of parts* (rows of $\mathbf H$), and **nothing can be subtracted**. PCA may build a face as "average, plus a ghost, minus another ghost". NMF can only add, so it tends to learn pieces that really occur in some faces and not in others: noses, eyes, moustaches. That is the famous *parts-based* representation.

Minimize $F=\frac12\lVert\mathbf V-\mathbf W\mathbf H\rVert_F^2$. The gradient with respect to $\mathbf H$ is $\mathbf W^\top\mathbf W\mathbf H-\mathbf W^\top\mathbf V$: a positive part minus a positive part. Gradient descent with its own step size for each entry, $\eta_{ld}=H_{ld}/(\mathbf W^\top\mathbf W\mathbf H)_{ld}$, turns subtraction into multiplication:

$$\boxed{\;\mathbf H\leftarrow\mathbf H\odot\frac{\mathbf W^\top\mathbf V}{\mathbf W^\top\mathbf W\mathbf H},\qquad\mathbf W\leftarrow\mathbf W\odot\frac{\mathbf V\mathbf H^\top}{\mathbf W\mathbf H\mathbf H^\top}\;}$$

These are the Lee–Seung updates. Positive stays positive, there is no step size, and they stop where "positive part = negative part".

> [!MATH]
> **Why the error never rises.** Take one column $\mathbf v$ of $\mathbf V$ and $\mathbf h$ of $\mathbf H$; $F(\mathbf h)=\frac12\lVert\mathbf v-\mathbf W\mathbf h\rVert^2$. At the present point $\mathbf h'$ define the diagonal matrix $K_{aa}=(\mathbf W^\top\mathbf W\mathbf h')_a/h'_a$ and
>
> $$G(\mathbf h,\mathbf h')=F(\mathbf h')+(\mathbf h-\mathbf h')^\top\nabla F(\mathbf h')+\tfrac12(\mathbf h-\mathbf h')^\top\mathbf K(\mathbf h-\mathbf h').$$
>
> $F$ is the same expression with $\mathbf W^\top\mathbf W$ in place of $\mathbf K$. So $G\ge F$ if $\mathbf K-\mathbf W^\top\mathbf W\succeq0$. Test it with vectors of the form $u_a=h'_a\nu_a$:
>
> $$\mathbf u^\top(\mathbf K-\mathbf W^\top\mathbf W)\mathbf u=\tfrac12\sum_{a,b}(\mathbf W^\top\mathbf W)_{ab}h'_ah'_b(\nu_a-\nu_b)^2\ge0 .$$
>
> It is the graph Laplacian identity of P5.1 again. Minimizing $G$ over $\mathbf h$ gives $h_a=h'_a(\mathbf W^\top\mathbf v)_a/(\mathbf W^\top\mathbf W\mathbf h')_a$, the update. Then $F(\mathbf h)\le G(\mathbf h,\mathbf h')\le G(\mathbf h',\mathbf h')=F(\mathbf h')$: the proof of EM, turned upside down. ∎

**By hand.** $\mathbf V=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $L=1$, start with ones. The squared error is $14$. Update $\mathbf H=(\frac42,\frac62)=(2,3)$: error $4$. Update $\mathbf W=(\frac8{13},\frac{18}{13})^\top$: error $0.154$. The best possible rank-one error, from the SVD, is $0.134$. Two updates, almost there.

With the divergence $\sum V\ln\frac V{WH}-V+WH$ instead of squares, NMF is maximum likelihood for Poisson counts. After normalization it is the same as *probabilistic latent semantic analysis*, the maximum-likelihood ancestor of LDA. NMF is not unique in general, and its result depends on the start.

#### From mixtures of multinomials to topics

Bags of words: document $d$ has the words $w_{d1},\dots,w_{dN_d}$ from a vocabulary of size $V$. Order is ignored. A *mixture* of multinomials draws one topic per document. **Latent Dirichlet allocation** (LDA) draws one topic per *word*:

1. For each topic $k=1..K$: a distribution over words $\boldsymbol\phi_k\sim\mathrm{Dir}(\beta\mathbf 1_V)$.
2. For each document $d$: topic proportions $\boldsymbol\theta_d\sim\mathrm{Dir}(\alpha\mathbf 1_K)$.
3. For each position $i$ in document $d$: a topic $z_{di}\sim\mathrm{Cat}(\boldsymbol\theta_d)$, then a word $w_{di}\sim\mathrm{Cat}(\boldsymbol\phi_{z_{di}})$.

The plate diagram, with a box for each repetition (grey: observed):

```mermaid
flowchart LR
    AL(["α"]) --> TH(("θ_d"))
    subgraph DOC["plate: documents d = 1..M"]
        TH --> Z(("z_di"))
        subgraph WORD["plate: words i = 1..N_d"]
            Z --> W(("w_di"))
        end
    end
    subgraph TOP["plate: topics k = 1..K"]
        PH(("φ_k"))
    end
    PH --> W
    BE(["β"]) --> PH
    classDef obs fill:#cbd5e1,stroke:#0f172a,color:#0f172a
    classDef lat fill:#ffffff,stroke:#1d4ed8,color:#0f172a
    classDef hyp fill:#fef9c3,stroke:#a16207,color:#0f172a
    class W obs
    class TH,Z,PH lat
    class AL,BE hyp
```

Integrate out $z$: $p(w_{di}=v\mid\boldsymbol\theta_d,\boldsymbol\Phi)=\sum_k\theta_{dk}\phi_{kv}$. So LDA *is* a matrix factorization with rows on the simplex. Geometrically, each topic is a corner of a small simplex inside the simplex of all word distributions, and a document is a point in it.

What do the Dirichlet parameters do? $\alpha\lt1$ makes documents talk about few topics. $\beta\lt1$ makes topics use few words. The two wishes compete, and the compromise is what makes topics readable: words that occur together are pushed into the same topic. *Polysemy* comes for free. In a corpus the word "play" lives in a theatre topic, a music topic and a sports topic, and its neighbours in the document decide which.

#### Collapsed Gibbs sampling for LDA

The exact posterior is intractable: $\boldsymbol\theta$ and $\boldsymbol\phi$ are coupled through $z$. But they are conjugate, so integrate them out and sample only the $z_{di}$, one at a time. By the Dirichlet–multinomial formula (P1.7) the predictive probability of one more draw is "count plus pseudo-count, normalized". It applies once for the word and once for the topic:

$$\boxed{\;p(z_{di}=k\mid\mathbf z_{-di},\mathbf w)\;\propto\;\underbrace{\frac{n_{kv}^{-}+\beta}{n_{k}^{-}+V\beta}}_{\text{does topic }k\text{ like this word?}}\;\times\;\underbrace{\big(n_{dk}^{-}+\alpha\big)}_{\text{does this document like topic }k?}\;}$$

Here $v=w_{di}$; $n_{kv}$ counts how often word $v$ has topic $k$; $n_k=\sum_vn_{kv}$; $n_{dk}$ counts the words of document $d$ with topic $k$; and the minus sign means "without the present token".

**One token by hand.** $V=5$, $\beta=0.1$, $\alpha=0.5$, the word is *bank*. Topic 1 (water) has *bank* 10 times among 50 tokens; topic 2 (money) 20 among 40. In this document 6 other words are in topic 1 and 1 in topic 2.

$$\text{topic 1: }\frac{10.1}{50.5}\times6.5=0.200\times6.5=1.300,\qquad\text{topic 2: }\frac{20.1}{40.5}\times1.5=0.496\times1.5=0.744 .$$

Normalize: $(0.636,0.364)$. The word alone votes for money, 5 to 2. The document is about a river, and the context wins.

Why does it work, and when has it mixed? That is the business of P6.10. The other road is **variational inference** (P6.7): approximate the posterior by a product $q(\boldsymbol\theta_d)\prod_iq(z_{di})\prod_kq(\boldsymbol\phi_k)$ and climb the ELBO. The update looks like EM with one change, $\exp\mathbb E[\ln\theta]=\exp\{\psi(\cdot)-\psi(\cdot)\}$ in place of $\theta$. It is deterministic, and with stochastic steps over mini-batches of documents it scales to millions of them.

**How good is a topic model?** By held-out *perplexity* $\exp\{-\frac{\sum_d\ln p(\mathbf w_d)}{\sum_dN_d}\}$, the effective number of equally likely words. Lower is better; a uniform guess gives $V$. Computing $p(\mathbf w_d)$ is itself a hard integral. And people do not always prefer the topics with the best perplexity. Show the top words to a human.

**Extensions**, all by changing one arrow:

| Model | Change | Because |
|---|---|---|
| **Correlated** topic model | $\boldsymbol\theta_d=\operatorname{softmax}(\boldsymbol\eta_d)$, $\boldsymbol\eta_d\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | genetics goes with disease; a Dirichlet cannot say this |
| **Dynamic** topic model | natural parameters drift, $\mathbf b_{t,k}=\mathbf b_{t-1,k}+\text{noise}$; $\boldsymbol\phi_{t,k}=\operatorname{softmax}(\mathbf b_{t,k})$ | the words of physics in 1900 are not those of 2000 |
| **Supervised** LDA | a label $y_d$ from a GLM on $\bar{\mathbf z}_d$, the document's *actual* topic counts | topics that predict the rating |
| LDA-HMM | function words by a Markov chain, content words by topics | "the" is not a topic |

In supervised LDA the label must depend on $\bar{\mathbf z}_d$, the topics really used by the words, and not on $\boldsymbol\theta_d$. Otherwise the model may set aside a few topics to explain the labels while the others explain the text.

#### Graphs: the stochastic block model

Observe a directed graph, $R_{ij}\in\{0,1\}$. The **stochastic block model** (SBM) gives every node a type, and the types decide about links:

$$q_i\sim\mathrm{Cat}(\boldsymbol\pi),\qquad R_{ij}\mid q_i=a,q_j=b\;\sim\;\mathrm{Ber}(\eta_{ab}).$$

The $K\times K$ matrix $\boldsymbol\eta$ is the plot of the network:

$$\underbrace{\begin{pmatrix}.9&.1\\.1&.9\end{pmatrix}}_{\text{communities}}\quad\underbrace{\begin{pmatrix}.1&.9\\.9&.1\end{pmatrix}}_{\text{buyers and sellers}}\quad\underbrace{\begin{pmatrix}.1&.9\\.1&.1\end{pmatrix}}_{\text{followers of stars}}$$

Two nodes belong together if they *relate to others in the same way* (stochastic equivalence), not only if they are linked to each other. A community finder that minimizes cuts sees only the first matrix. For given labels, $\hat\eta_{ab}=\frac{\text{edges from }a\text{ to }b}{\text{possible edges}}$. The likelihood couples all labels, so exact EM is impossible. Use Gibbs sampling, variational EM or a spectral start.

People play several roles: colleague at noon, football player at night. The **mixed-membership SBM** gives node $i$ proportions $\boldsymbol\theta_i\sim\mathrm{Dir}(\alpha)$ and lets it draw a *new role for each relation*: $q_{i\to j}\sim\mathrm{Cat}(\boldsymbol\theta_i)$, $q_{i\leftarrow j}\sim\mathrm{Cat}(\boldsymbol\theta_j)$, $R_{ij}\sim\mathrm{Ber}(\eta_{q_{i\to j},q_{i\leftarrow j}})$. The step from SBM to MMSBM is the step from a mixture to LDA. On Sampson's monastery data (18 monks, "who likes whom") it finds the known factions *and* the undecided monks who stood between them.

#### Ratings: probabilistic matrix factorization

In 2006 Netflix offered a million dollars for a 10 % improvement of its recommender. The table had 480 189 users, 17 770 films and 100 480 507 ratings: 99 % of the cells were empty. The company's own system had a root mean squared error of $0.9525$ on the test data, so the target was $0.8572$. It was reached in September 2009 by a blend of very many models, and the core of the best ones was this.

Let $\mathcal O$ be the set of *observed* pairs, $\mathbf u_i\in\mathbb R^L$ the taste of user $i$ and $\mathbf v_j\in\mathbb R^L$ the character of film $j$:

$$r_{ij}\sim\mathcal N(\mu+b_i+c_j+\mathbf u_i^\top\mathbf v_j,\;\sigma^2)\;\;\text{for }(i,j)\in\mathcal O,\qquad\mathbf u_i\sim\mathcal N(\mathbf 0,\sigma_u^2\mathbf I),\quad\mathbf v_j\sim\mathcal N(\mathbf 0,\sigma_v^2\mathbf I).$$

The biases $b_i$ (a generous user) and $c_j$ (a popular film) explain a great deal before any "taste" enters. Take the MAP estimate and multiply by $\sigma^2$:

$$\min\;\frac12\sum_{(i,j)\in\mathcal O}e_{ij}^2+\frac{\lambda}2\Big(\sum_i\lVert\mathbf u_i\rVert^2+\sum_j\lVert\mathbf v_j\rVert^2\Big),\qquad e_{ij}=r_{ij}-\mu-b_i-c_j-\mathbf u_i^\top\mathbf v_j,\quad\lambda=\frac{\sigma^2}{\sigma_u^2}.$$

**SGD**, one rating at a time:

$$\mathbf u_i\leftarrow\mathbf u_i+\eta(e_{ij}\mathbf v_j-\lambda\mathbf u_i),\qquad\mathbf v_j\leftarrow\mathbf v_j+\eta(e_{ij}\mathbf u_i-\lambda\mathbf v_j).$$

**Alternating least squares:** with $\mathbf V$ fixed, each user is a small ridge regression, $\mathbf u_i=(\sum_{j\in\mathcal O_i}\mathbf v_j\mathbf v_j^\top+\lambda\mathbf I)^{-1}\sum_{j\in\mathcal O_i}\mathbf v_j(r_{ij}-\mu-b_i-c_j)$, and all users run in parallel.

*One step by hand.* $r=5$, $\mu+b+c=4.1$, $\mathbf u=(0.5,-0.2)$, $\mathbf v=(1,0.5)$, $\eta=\lambda=0.1$. Prediction $4.1+0.4=4.5$, error $0.5$. New $\mathbf u=(0.545,-0.173)$, new $\mathbf v=(1.015,0.485)$, and the error falls to $0.43$.

Why not simply an SVD? Because the SVD needs a full table. Filling the holes with zeros or averages *trains the model on 99 % invented data*. With missing entries the problem has no closed form and is not convex, but gradient methods work well.

Practical wisdom, partly from Goodfellow (§12.5.1). **Cold start:** a new user has no ratings, so $\mathbf u_i=\mathbf 0$; add content features. **Missing not at random:** people rate what they chose to watch, and they watch what they expect to like. *That* somebody rated a film is information in itself (P5.3), and models with such *implicit feedback* were much better. **Exploration:** a system that recommends only what it knows to be good never learns anything new; it needs bandits (Part 12).

### Step 4 — Algorithmic recipe

```python
import numpy as np

def nmf(V, L, rng, iters=500):
    W, H = rng.uniform(.5, 1, (V.shape[0], L)), rng.uniform(.5, 1, (L, V.shape[1])); err = []
    for _ in range(iters):
        H *= (W.T @ V)/(W.T @ W @ H + 1e-12)
        W *= (V @ H.T)/(W @ H @ H.T + 1e-12)
        err.append(((V - W @ H)**2).sum())
    assert (np.diff(err) < 1e-9).all()                    # Lee-Seung monotonicity
    return W, H, err

def lda_gibbs(docs, K, V, alpha, beta, rng, sweeps=80):
    z = [rng.integers(K, size=len(d)) for d in docs]
    ndk, nkv = np.zeros((len(docs), K)), np.zeros((K, V))
    for d, doc in enumerate(docs):
        for i, w in enumerate(doc): ndk[d, z[d][i]] += 1; nkv[z[d][i], w] += 1
    for _ in range(sweeps):
        for d, doc in enumerate(docs):
            for i, w in enumerate(doc):
                k = z[d][i]; ndk[d, k] -= 1; nkv[k, w] -= 1             # remove the token
                p = (nkv[:, w] + beta)/(nkv.sum(1) + V*beta)*(ndk[d] + alpha)
                k = np.searchsorted(np.cumsum(p), rng.random()*p.sum())
                z[d][i] = k; ndk[d, k] += 1; nkv[k, w] += 1             # put it back
    return (ndk + alpha)/(ndk + alpha).sum(1, keepdims=True), (nkv + beta)/(nkv + beta).sum(1, keepdims=True)

rng = np.random.default_rng(0)
parts = np.array([[1,1,0,0,0,0], [0,0,1,1,0,0], [0,0,0,0,1,1.]])        # three "strokes"
W, H, err = nmf(rng.exponential(1, (100, 3)) @ parts, 3, rng)
print(f"NMF error {err[0]:.1f} -> {err[-1]:.2f}, parts found:\n", (H/H.max(1, keepdims=True)).round(1))

vocab = ["river", "stream", "bank", "money", "loan"]
topics = np.array([[1/3, 1/3, 1/3, 0, 0], [0, 0, 1/3, 1/3, 1/3]])
mix = rng.dirichlet([.3, .3], 40)
docs = [[rng.choice(5, p=topics[rng.choice(2, p=th)]) for _ in range(20)] for th in mix]
theta, phi = lda_gibbs(docs, 2, 5, .3, .1, rng)
for row in phi: print("LDA topic", dict(zip(vocab, row.round(2).tolist())))
print("|corr| of true and inferred topic share", abs(np.corrcoef(theta[:, 0], mix[:, 0])[0, 1]).round(3))
```

```text
NMF error 502.5 -> 0.02, parts found:
 [[0. 0. 0. 0. 1. 1.]
 [1. 1. 0. 0. 0. 0.]
 [0. 0. 1. 1. 0. 0.]]
LDA topic {'river': 0.0, 'stream': 0.0, 'bank': 0.34, 'money': 0.32, 'loan': 0.34}
LDA topic {'river': 0.29, 'stream': 0.34, 'bank': 0.37, 'money': 0.0, 'loan': 0.0}
|corr| of true and inferred topic share 0.961
```

NMF finds the three strokes exactly, up to their order. LDA separates river language from bank language, and gives the word *bank* one third in *both* topics, as in the generating model. And now ratings:

```python
import numpy as np

def pmf(R, seen, L, lam, eta, epochs, rng):
    n, m = R.shape; mu = R[seen].mean(); f, g = np.zeros(n), np.zeros(m)
    U, V = rng.normal(0, .1, (n, L)), rng.normal(0, .1, (m, L)); idx = np.argwhere(seen)
    for _ in range(epochs):
        for i, j in rng.permutation(idx):                 # one observed rating at a time
            e = R[i, j] - mu - f[i] - g[j] - U[i] @ V[j]
            f[i] += eta*(e - lam*f[i]); g[j] += eta*(e - lam*g[j])
            U[i], V[j] = U[i] + eta*(e*V[j] - lam*U[i]), V[j] + eta*(e*U[i] - lam*V[j])
    return mu + f[:, None] + g + U @ V.T

rng = np.random.default_rng(0); n, m = 80, 100
R = 3.5 + rng.normal(0, .3, (n, 1)) + rng.normal(0, .5, m) + .7*rng.normal(size=(n, 2)) @ rng.normal(size=(2, m))
R += rng.normal(0, .3, (n, m)); seen = rng.random((n, m)) < .3       # 70 percent of the table is hidden
rmse = lambda P: round(np.sqrt(((P - R)[~seen]**2).mean()), 3)
print("RMSE on hidden ratings: global mean", rmse(np.full((n, m), R[seen].mean())))
filled = np.where(seen, R, R[seen].mean()); c = filled.mean(); a, d, b = np.linalg.svd(filled - c)
print("  zero-filled SVD, rank 2       ", rmse(c + a[:, :2]*d[:2] @ b[:2]))
print("  biases only                   ", rmse(pmf(R, seen, 0, .05, .02, 40, rng)))
print("  biases + 2 factors            ", rmse(pmf(R, seen, 2, .05, .02, 60, rng)))
print("  biases + 20 factors, lam=0    ", rmse(pmf(R, seen, 20, 0., .02, 60, rng)))
print("  biases + 20 factors, lam=0.2  ", rmse(pmf(R, seen, 20, .2, .02, 60, rng)))
```

```text
RMSE on hidden ratings: global mean 1.231
  zero-filled SVD, rank 2        1.037
  biases only                    1.167
  biases + 2 factors             0.356
  biases + 20 factors, lam=0     0.539
  biases + 20 factors, lam=0.2   0.518
```

Read the numbers from top to bottom. Filling the holes hurts badly. Two factors, trained on observed cells only, come close to the noise floor of $0.3$. Twenty factors overfit; the penalty helps a little, and choosing the right $L$ helps more.

### Step 5 — Cross-book synthesis

| Aspect | Murphy Ch. 27 | Goodfellow §12.5.1 | Bishop | Mine |
|---|---|---|---|---|
| Topics | **LDA, Gibbs, variational, many extensions** | — | Ch. 9–12 end before it | LDA as constrained factorization |
| NMF | with mPCA and GaP | — | — | the Lee–Seung proof as MM |
| Graphs | **SBM, MMSBM, relational topics** | — | — | three plots of $\boldsymbol\eta$ |
| Ratings | **PMF, Netflix, side information** | bilinear models, cold start, contextual bandits | — | zero-filling measured |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Topics are not facts.** Different runs give different topics, numbering is arbitrary (label switching), and stop words will form a topic if you let them. Never compare "topic 7" of two runs.

Check yourself.

> [!CHECKPOINT]
>
> 1. In LDA let $\alpha\to0$. Which model do you approach? *(One topic per document: a mixture of multinomials.)*
> 2. Can the NMF update revive an entry that is exactly zero? *(No. $0\times\text{anything}=0$. Start strictly positive.)*
> 3. In PMF replace $\mathbf U,\mathbf V$ by $\mathbf U\mathbf R,\mathbf V\mathbf R$ with orthogonal $\mathbf R$. What changes? *(Nothing: the rotation problem of P5.6 again.)*

---
## P5.10 — Bayesian Nonparametrics: Dirichlet Process Mixtures

### Step 1 — Intuition

How many species of beetle are there? Whatever number you fix today, a new expedition may find another one. "How many clusters?" is often the same kind of question. The honest answer is: *as many as the data have shown so far, and always room for one more.*

A **Dirichlet process mixture** puts infinitely many clusters into the model. Any finite data set occupies only a few of them. The number of occupied clusters is not a setting. It is inferred, and it grows slowly with the data.

> [!INTUITION]
> "Nonparametric" does not mean "no parameters". It means that the number of parameters *grows with the data*, as in $k$-nearest neighbours or a Gaussian process.

### Step 2 — Visual mental model

**The Chinese restaurant process.** A restaurant has infinitely many tables. The first customer sits down somewhere. Every later customer joins an occupied table with probability proportional to the number of people already there, or opens a new table with probability proportional to $\alpha$. Tables are clusters. The dish served at a table is the parameter $\boldsymbol\theta_k$ of that cluster. The rich get richer, but the door to a new table never closes.

**The stick.** Take a stick of length one. Break off a random piece: $\pi_1$. Break off a random fraction of the *rest*: $\pi_2$. Continue for ever. The pieces are the mixing weights.

### Step 3 — Full development

#### From finite $K$ to infinite $K$

Start with an ordinary Bayesian mixture with a symmetric prior whose *total* mass is fixed:

$$\boldsymbol\pi\sim\mathrm{Dir}\Big(\frac\alpha K,\dots,\frac\alpha K\Big),\quad z_n\sim\mathrm{Cat}(\boldsymbol\pi),\quad\boldsymbol\theta_k\sim G_0,\quad\mathbf x_n\sim p(\mathbf x\mid\boldsymbol\theta_{z_n}).$$

Integrate out $\boldsymbol\pi$. The Dirichlet–multinomial predictive for the next label, given $N$ earlier ones with counts $N_k$, is

$$p(z_{N+1}=k\mid z_{1:N})=\frac{N_k+\alpha/K}{N+\alpha}.$$

Now let $K\to\infty$. For each of the $K_+$ *occupied* components this tends to $\frac{N_k}{N+\alpha}$. Each empty one has $\frac{\alpha/K}{N+\alpha}\to0$, but there are $K-K_+$ of them, and together they keep $\frac{\alpha(1-K_+/K)}{N+\alpha}\to\frac\alpha{N+\alpha}$. Hence:

$$\boxed{\;p(z_{N+1}=k\mid z_{1:N})=\begin{cases}\dfrac{N_k}{N+\alpha}&k\text{ an occupied table}\\[2ex]\dfrac{\alpha}{N+\alpha}&\text{a new table}\end{cases}\;}$$

That is the **Chinese restaurant process**, $\mathrm{CRP}(\alpha)$. With tables of sizes $3$ and $1$ and $\alpha=1$, customer 5 chooses with probabilities $\frac35,\frac15,\frac15$.

> [!MATH]
> **The order of arrival does not matter.** Multiply the predictive probabilities for $N$ customers at $K_+$ tables with sizes $N_1,\dots,N_{K_+}$. Each table pays $\alpha$ when it is opened and then $1\cdot2\cdots(N_k-1)$:
>
> $$p(\text{partition})=\frac{\alpha^{K_+}\prod_k(N_k-1)!}{\alpha(\alpha+1)\cdots(\alpha+N-1)} .$$
>
> Only the sizes appear, not the order: the sequence is **exchangeable**. By de Finetti's theorem there must be a random distribution behind it, given which the draws are independent. That object is the Dirichlet process.

**How many tables?** Customer $i$ opens one with probability $\frac\alpha{\alpha+i-1}$, so

$$\mathbb E[K_+]=\sum_{i=1}^N\frac\alpha{\alpha+i-1}\approx\alpha\ln\Big(1+\frac N\alpha\Big).$$

For $\alpha=1$: $2.9$ tables for $10$ customers and $7.5$ for $1000$. The growth is logarithmic. If you expect a power law (words, cities), use the **Pitman–Yor process**: a discount $0\le d\lt1$ gives weights $N_k-d$ and $\alpha+dK_+$, and $K_+$ grows like $N^d$.

#### The Dirichlet process itself

A Dirichlet distribution is a distribution over probability vectors. A Dirichlet *process* is a distribution over probability **measures**. $G\sim\mathrm{DP}(\alpha,G_0)$ means: for *every* finite partition $T_1,\dots,T_m$ of the space,

$$\big(G(T_1),\dots,G(T_m)\big)\sim\mathrm{Dir}\big(\alpha G_0(T_1),\dots,\alpha G_0(T_m)\big).$$

$G_0$, the **base measure**, is the mean: $\mathbb E[G(T)]=G_0(T)$. $\alpha$, the **concentration**, says how close $G$ is to it: $\operatorname{var}[G(T)]=\frac{G_0(T)(1-G_0(T))}{1+\alpha}$. Conjugacy is inherited. After observing $\boldsymbol\theta_1,\dots,\boldsymbol\theta_N\sim G$,

$$G\mid\boldsymbol\theta_{1:N}\sim\mathrm{DP}\Big(\alpha+N,\;\frac{\alpha G_0+\sum_n\delta_{\boldsymbol\theta_n}}{\alpha+N}\Big).$$

The mean of this is the predictive distribution of $\boldsymbol\theta_{N+1}$: with probability $\frac\alpha{\alpha+N}$ a fresh draw from $G_0$, otherwise an old value. That is the restaurant with its dishes. It also shows that $G$ is **discrete** even when $G_0$ is continuous, since repetitions have positive probability. This is just what we want for clustering, and it is the reason why we do not use a DP *directly* as a density but as the prior over the parameters of a mixture.

#### Stick-breaking

Sethuraman's construction writes $G$ down explicitly:

$$\beta_k\sim\mathrm{Beta}(1,\alpha),\qquad\pi_k=\beta_k\prod_{l\lt k}(1-\beta_l),\qquad\boldsymbol\theta_k\sim G_0,\qquad G=\sum_{k=1}^\infty\pi_k\delta_{\boldsymbol\theta_k}.$$

We write $\boldsymbol\pi\sim\mathrm{GEM}(\alpha)$. What is left after $k$ breaks is $\prod_{l\le k}(1-\beta_l)$, with mean $\big(\frac\alpha{1+\alpha}\big)^k$: geometric decay. For $\alpha=1$ the first piece is on average one half, the second a quarter. So truncating after a moderate number of sticks is harmless, and variational inference does exactly that.

The **DP mixture** is then

$$G\sim\mathrm{DP}(\alpha,G_0),\qquad\boldsymbol\theta_n\sim G,\qquad\mathbf x_n\sim p(\mathbf x\mid\boldsymbol\theta_n),$$

or equivalently $\boldsymbol\pi\sim\mathrm{GEM}(\alpha)$, $z_n\sim\mathrm{Cat}(\boldsymbol\pi)$, $\mathbf x_n\sim p(\mathbf x\mid\boldsymbol\theta_{z_n})$. Restaurant, measure and stick are three views of one model.

#### Inference, in outline

With a conjugate $G_0$ integrate out all $\boldsymbol\theta_k$ and all weights. By exchangeability every customer may be treated as the *last* one. So take point $n$ away and let it sit down again:

$$p(z_n=k\mid\mathbf z_{-n},\mathbf X)\propto\begin{cases}N_k^{-}\;p(\mathbf x_n\mid\mathbf X_k^{-})&\text{occupied table}\\[1ex]\alpha\;p(\mathbf x_n)&\text{new table}\end{cases}$$

where $p(\mathbf x_n\mid\mathbf X_k^-)$ is the posterior predictive of the points now at table $k$, and $p(\mathbf x_n)=\int p(\mathbf x_n\mid\boldsymbol\theta)dG_0(\boldsymbol\theta)$. Compare this with the collapsed Gibbs sampler of LDA. The second line *is* the whole difference between finite and infinite. An automatic Occam's razor sits inside it: a vague $G_0$ makes $p(\mathbf x_n)$ small, so new tables need a reason.

Single-point moves mix slowly when a cluster has to be split or merged. Split–merge moves, slice sampling and truncated variational inference (P6.7) help; the machinery is the subject of P6.10. A quick deterministic cousin is **DP-means**, the zero-variance limit: $K$-means that opens a new cluster whenever a point is farther than a threshold from every centre. The Bayesian hierarchical clustering of P5.1 is another approximation. And if several groups should *share* clusters (documents sharing topics), let $G_0$ itself be a draw from a DP: the *hierarchical Dirichlet process*, LDA without a fixed number of topics.

### Step 4 — Algorithmic recipe

(1) Choose $G_0$ conjugate and on the scale of the data; put a gamma prior on $\alpha$, or try several values. (2) Start with everybody at one table. (3) Sweep: remove, compute the weights of all tables plus a new one, draw, update the statistics. (4) Report quantities that do not depend on labels. Cost $O(NK_+)$ predictive evaluations per sweep.

```python
import numpy as np

rng = np.random.default_rng(0)
def crp(N, alpha):                                        # number of tables after N customers
    n = []
    for i in range(N):
        k = np.searchsorted(np.cumsum(n + [alpha]), rng.random()*(i + alpha))
        if k == len(n): n.append(1)
        else: n[k] += 1
    return len(n)
for alpha in (1, 5):
    print(f"alpha={alpha}: simulated E[K]={np.mean([crp(500, alpha) for _ in range(400)]):.2f},",
          f"exact {sum(alpha/(alpha + i) for i in range(500)):.2f}")

def dpmm(x, alpha, s2, m0, t0, sweeps):                   # x ~ N(mu_k, s2), mu_k ~ N(m0, t0)
    def pred(xi, n, total):                               # posterior predictive of one table
        v = 1/(1/t0 + n/s2); m = v*(m0/t0 + total/s2)
        return np.exp(-.5*(xi - m)**2/(v + s2))/np.sqrt(2*np.pi*(v + s2))
    z = [0]*len(x); n, tot = {0: len(x)}, {0: x.sum()}; Ks, top3 = [], []
    for sweep in range(sweeps):
        for i, xi in enumerate(x):
            k = z[i]; n[k] -= 1; tot[k] -= xi             # customer i stands up
            if n[k] == 0: del n[k], tot[k]
            new = max(n, default=-1) + 1; tables = list(n) + [new]
            p = [n[k]*pred(xi, n[k], tot[k]) for k in n] + [alpha*pred(xi, 0, 0.)]
            k = tables[np.searchsorted(np.cumsum(p), rng.random()*sum(p))]
            z[i] = k; n[k] = n.get(k, 0) + 1; tot[k] = tot.get(k, 0.) + xi   # and sits down
        if sweep >= sweeps//2: Ks.append(len(n)); top3.append(sum(sorted(n.values())[-3:])/len(x))
    return np.bincount(Ks)/len(Ks), np.mean(top3)

x = np.r_[rng.normal(-5, 1, 50), rng.normal(0, 1, 50), rng.normal(5, 1, 50)]
pK, top3 = dpmm(x, 1., 1., 0., 25., 2000)
print("p(number of occupied clusters):", {k: float(p.round(2)) for k, p in enumerate(pK) if p > .005})
print("share of the data in the three largest clusters:", top3.round(3))
```

```text
alpha=1: simulated E[K]=6.88, exact 6.79
alpha=5: simulated E[K]=23.82, exact 23.59
p(number of occupied clusters): {3: 0.01, 4: 0.08, 5: 0.19, 6: 0.26, 7: 0.2, 8: 0.12, 9: 0.08, 10: 0.04, 11: 0.02}
share of the data in the three largest clusters: 0.849
```

I checked this sampler on five points, where all 52 partitions can be enumerated: exact posterior $(0.144,0.520,0.281,0.052,0.003)$ for $1$ to $5$ clusters, sampler $(0.144,0.523,0.279,0.051,0.002)$. So the code is right, and the output deserves your attention. Three well-separated clusters generated these data, and the posterior for the number of *occupied* tables is centred between 5 and 7 (longer runs with other seeds agree). Most points sit at three big tables; a few small ones come and go.

### Step 5 — Cross-book synthesis

| Aspect | Murphy §25.2–25.3 | Bishop | Goodfellow | Mine |
|---|---|---|---|---|
| Definition | **DP on partitions, stick-breaking, CRP** | finite Dirichlet mixtures in Ch. 10 | — | the $K\to\infty$ limit first, the measure afterwards |
| Inference | collapsed Gibbs | variational, finite $K$ | — | the sampler verified by enumeration |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **A DP mixture does not "find the true number of clusters".** It assumes infinitely many. If the truth is finite, the posterior on the number of occupied tables does not concentrate on it with growing $N$ (Miller and Harrison, 2013): small extra tables always remain. Use it for density estimation, or when growth is plausible. If you believe in a fixed but unknown $K$, put a prior on $K$.

Check yourself.

> [!CHECKPOINT]
>
> 1. What happens for $\alpha\to0$ and for $\alpha\to\infty$? *(One cluster; every point its own cluster.)*
> 2. Why can two draws from $G$ be exactly equal although $G_0$ is a Gaussian? *($G$ is a sum of point masses.)*
> 3. Three customers, $\alpha=1$. Probability that all share one table? *($1\cdot\frac12\cdot\frac23=\frac13$.)*

---
## Putting It All Together

### The seven threads of Part 5

1. **Hidden simplicity explains visible complexity.** Integrate out a simple $\mathbf z$, and the visible $\mathbf x$ acquires correlations, several modes, curved shapes. The Bernoulli mixture had independent pixels *given* the label and dependent ones without it (P5.2).
2. **Alternate what you cannot solve jointly.** $K$-means, EM, dictionary learning, alternating least squares and Gibbs sampling all hold one block fixed and treat the other as an easy textbook problem.
3. **One bound, one proof.** $\ln p=\mathcal L+D_{\mathrm{KL}}$. The E-step closes the gap, the M-step raises the floor. The Lee–Seung updates have the same proof with another touching function.
4. **Turn the noise to zero and a famous algorithm appears.** GMM → $K$-means. PPCA → PCA. DP mixture → DP-means. The probabilistic version always tells you what the algorithm silently assumed.
5. **A symmetry is a question the data cannot answer.** Permuting labels ($K!$), rotating Gaussian factors ($\mathbf W\mathbf R$), order and sign in ICA. Breaking a symmetry needs an *assumption*: orthogonality, independence, sparsity, non-negativity.
6. **The eigenvector is the workhorse.** PCA, PPCA, CCA, SFA, kernel PCA, MDS, Isomap, LLE and spectral clustering are all "extremize a quadratic form under a normalization". They differ in the matrix.
7. **Likelihood never falls, and never tells you when to stop.** Complexity must be paid for by BIC, a prior, held-out data or a process that charges $\alpha$ for every new table.

### One table to place every model

$$\mathbf x=f(\mathbf z)+\text{noise}$$

| Model | Prior on $\mathbf z$ | Map and noise | Learned by | Module |
|---|---|---|---|---|
| $K$-means | one-hot, uniform | $\boldsymbol\mu_k$; $\epsilon\to0$ | coordinate descent | P5.1 |
| GMM | one-hot, $\boldsymbol\pi$ | $\boldsymbol\mu_k$; noise $\boldsymbol\Sigma_k$ | EM | P5.2–5.3 |
| Mixture of experts | one-hot, $\boldsymbol\pi(\mathbf x)$ | one regression per expert | EM with IRLS | P5.4 |
| PPCA, PCA | $\mathcal N(\mathbf 0,\mathbf I)$ | linear; $\sigma^2\mathbf I$, PCA $\sigma\to0$ | SVD or EM | P5.5–5.6 |
| Factor analysis | $\mathcal N(\mathbf 0,\mathbf I)$ | linear; diagonal $\boldsymbol\Psi$ | EM | P5.6 |
| ICA | independent, non-Gaussian | square, invertible; no noise | FastICA, maximum likelihood | P5.7 |
| Sparse coding | Laplace, $L\gt D$ | linear; $\sigma^2\mathbf I$ | lasso and least squares | P5.7 |
| GPLVM | $\mathcal N(\mathbf 0,\mathbf I)$ | Gaussian process | gradient on $\mathbf Z$ | P5.8 |
| NMF | $\ge0$ | linear, weights $\ge0$ | multiplicative updates | P5.9 |
| LDA | Dirichlet, on the simplex | topics on the simplex; categorical | Gibbs, variational | P5.9 |
| PMF | Gaussian on both sides | $\mathbf u_i^\top\mathbf v_j$; observed cells only | SGD, ALS | P5.9 |
| DP mixture | one-hot over infinitely many | any component family | Gibbs, variational | P5.10 |
| VAE | $\mathcal N(\mathbf 0,\mathbf I)$ | neural network | gradient on the ELBO | Part 11 |

### Cross-Book Synthesis: who teaches what best

| Topic | Bishop (Ch. 9, 12, 14.5) | Murphy (Ch. 11, 12, 25, 27) | Goodfellow et al. (Ch. 13, 19) | Mitchell (§6.12) |
|---|---|---|---|---|
| Clustering | $K$-means as an objective | **evaluation, hierarchical, spectral, biclustering** | why the problem is ill-posed | — |
| Mixtures and EM | **the slow, perfect build-up** | **breadth: Student, probit, missing data, online** | EM as large steps on the ELBO | the gentlest first example |
| Mixtures of experts | **from linear mixtures to HME** | inverse problems | — | — |
| PCA family | **two derivations, PPCA, Bayesian PCA** | FA first, SVD, model selection, **CCA, PLS** | linear autoencoder, **pancakes** | — |
| ICA and sparse coding | short | **ICA complete, sparse coding, compressed sensing** | **SFA; the encoder as an optimizer** | — |
| Kernel PCA, GPLVM | **kernel PCA** | **GPLVM** | — | — |
| Topics, graphs, ratings | — | **the only source** | recommender practice | — |
| Dirichlet process | — | **the only source** | — | — |

*Bold marks the book I would open first for that row.*

### Rosetta vocabulary

| Idea | Names you will meet |
|---|---|
| latent variable $\mathbf z$ | hidden variable, factor, cause, code, score, embedding, topic assignment |
| $\mathbf W$ | loading matrix, dictionary, decoder weights, mixing matrix, principal axes |
| $\mathcal L(q,\boldsymbol\theta)$ | lower bound, ELBO, negative variational free energy |
| responsibility | posterior membership, soft assignment, expected label |
| principal component analysis | Karhunen–Loève transform, empirical orthogonal functions, latent semantic analysis (uncentred, for text) |
| vector quantization | $K$-means, LBG algorithm, codebook learning |
| type-II choice of $K$ or $L$ | model selection, complexity control, automatic relevance determination |

### Part 5 Formula Sheet

| Name | Formula |
|---|---|
| **Clustering** | |
| Distortion | $J=\sum_n\sum_kr_{nk}\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2$ |
| $K$-means++ | next centre with $p\propto D(\mathbf x)^2$ |
| Ward | $\Delta J=\frac{N_AN_B}{N_A+N_B}\lVert\boldsymbol\mu_A-\boldsymbol\mu_B\rVert^2$ |
| Silhouette | $s=(b-a)/\max(a,b)$ |
| Laplacian | $\mathbf L=\mathbf D-\mathbf W$, $\;\mathbf f^\top\mathbf L\mathbf f=\frac12\sum_{ij}W_{ij}(f_i-f_j)^2$ |
| Normalized cut | $\mathbf L\mathbf f=\lambda\mathbf D\mathbf f$, second smallest; $\lambda_2\le\min\operatorname{Ncut}$ |
| **Mixtures and EM** | |
| Responsibility | $\gamma_{nk}=\pi_kp_k(\mathbf x_n)/\sum_j\pi_jp_j(\mathbf x_n)$ |
| Decomposition | $\ln p(\mathbf X\mid\boldsymbol\theta)=\mathcal L(q,\boldsymbol\theta)+D_{\mathrm{KL}}(q\,\Vert\,p(\mathbf Z\mid\mathbf X,\boldsymbol\theta))$ |
| Bound | $\mathcal L=\mathbb E_q[\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)]+\mathbb H[q]$ |
| GMM M-step | $\boldsymbol\mu_k=\frac1{N_k}\sum_n\gamma_{nk}\mathbf x_n,\;\boldsymbol\Sigma_k=\frac1{N_k}\sum_n\gamma_{nk}(\mathbf x_n-\boldsymbol\mu_k)(\mathbf x_n-\boldsymbol\mu_k)^\top,\;\pi_k=\frac{N_k}N$ |
| Missing Gaussian entries | $\mathbf m=\boldsymbol\mu_h+\boldsymbol\Sigma_{hv}\boldsymbol\Sigma_{vv}^{-1}(\mathbf x_v-\boldsymbol\mu_v)$, and add $\mathbf V=\boldsymbol\Sigma_{hh}-\boldsymbol\Sigma_{hv}\boldsymbol\Sigma_{vv}^{-1}\boldsymbol\Sigma_{vh}$ |
| GMM parameters | $(K-1)+KD+KD(D+1)/2$ |
| Mixture of experts | $p(t\mid\mathbf x)=\sum_k\pi_k(\mathbf x)\,p(t\mid\mathbf x,\boldsymbol\theta_k)$, gate = softmax |
| **Continuous latent variables** | |
| PCA | $\mathbf S\mathbf u_j=\lambda_j\mathbf u_j$, $\;J_{\min}=\sum_{j\gt L}\lambda_j$, $\;\lambda_j=d_j^2/N$ |
| Whitening | $\mathbf y=\boldsymbol\Lambda^{-1/2}\mathbf U^\top(\mathbf x-\bar{\mathbf x})$ |
| Factor posterior | $\mathbf G=(\mathbf I+\mathbf W^\top\boldsymbol\Psi^{-1}\mathbf W)^{-1}$, mean $\mathbf G\mathbf W^\top\boldsymbol\Psi^{-1}(\mathbf x-\boldsymbol\mu)$ |
| PPCA | $\mathbf W=\mathbf U_L(\boldsymbol\Lambda_L-\sigma^2\mathbf I)^{1/2}\mathbf R$, $\;\sigma^2=\frac1{D-L}\sum_{j\gt L}\lambda_j$ |
| CCA | singular values of $\boldsymbol\Sigma_{xx}^{-1/2}\boldsymbol\Sigma_{xy}\boldsymbol\Sigma_{yy}^{-1/2}$ |
| ICA likelihood | $N\ln\lvert\det\mathbf V\rvert+\sum_{n,j}\ln p_j(\mathbf v_j^\top\mathbf x_n)$ |
| FastICA | $\mathbf v\leftarrow\mathbb E[\mathbf yg(\mathbf v^\top\mathbf y)]-\mathbb E[g'(\mathbf v^\top\mathbf y)]\mathbf v$, normalize |
| Sparse code | $\min_{\mathbf z}\frac12\lVert\mathbf x-\mathbf W\mathbf z\rVert^2+\lambda\lVert\mathbf z\rVert_1$, $\;\lVert\mathbf w_j\rVert\le1$ |
| Kernel PCA | $\tilde{\mathbf K}\mathbf a=\lambda N\mathbf a$, $\;\lambda N\mathbf a^\top\mathbf a=1$, $\;y(\mathbf x)=\sum_na_n\tilde k(\mathbf x,\mathbf x_n)$ |
| **Discrete and nonparametric** | |
| NMF | $\mathbf H\leftarrow\mathbf H\odot\frac{\mathbf W^\top\mathbf V}{\mathbf W^\top\mathbf W\mathbf H}$ |
| LDA Gibbs | $\frac{n_{kv}^-+\beta}{n_k^-+V\beta}(n_{dk}^-+\alpha)$ |
| PMF step | $\mathbf u_i\leftarrow\mathbf u_i+\eta(e_{ij}\mathbf v_j-\lambda\mathbf u_i)$ |
| CRP | old table $\frac{N_k}{N+\alpha}$, new table $\frac\alpha{N+\alpha}$; $\;\mathbb E[K_+]=\sum_{i=1}^N\frac\alpha{\alpha+i-1}$ |
| Stick-breaking | $\pi_k=\beta_k\prod_{l\lt k}(1-\beta_l),\;\beta_k\sim\mathrm{Beta}(1,\alpha)$ |

### Corrections to the source books used in this Part

I recalculated the sources while writing and compared each of these places with the text of the book. None of them damages the books; all of them can cost you an evening.

| Place | Printed | Should be |
|---|---|---|
| Murphy Eq. 25.9 | $TP=\binom52+\binom52+\binom32+\binom22=20$ | that sum is 24; the second term is $\binom42$, and then the total is 20 |
| Murphy after Eq. 25.6 | purity ranges between 0 (bad) and 1 | with $C$ classes it is at least $1/C$ |
| Murphy Eq. 25.42 and 25.48 | $\operatorname{Ncut}$ defined with a factor $\frac12$, then $\operatorname{Ncut}=p(\bar A\mid A)+p(A\mid\bar A)$ | the second statement holds without the $\frac12$, as in our definition |
| Murphy §11.4.2.7 | farthest-point clustering "or" $K$-means++, distortion "never more than $O(\log K)$ worse" | farthest-point is the greedy, non-random relative; the $K$-means++ bound holds *in expectation* |
| Murphy Eq. 12.5 | $\tilde{\mathbf W}=\mathbf W\boldsymbol\Sigma_0^{-1/2}$ absorbs a prior covariance $\boldsymbol\Sigma_0$ | $\tilde{\mathbf W}=\mathbf W\boldsymbol\Sigma_0^{+1/2}$, so that $\tilde{\mathbf W}\tilde{\mathbf W}^\top=\mathbf W\boldsymbol\Sigma_0\mathbf W^\top$ |
| Murphy Eq. 12.57 | $\lVert\mathbf X-\mathbf X_L\rVert_F\approx\sigma_{L+1}$ | exact for the *spectral* norm; the Frobenius norm is $\sqrt{\sum_{j\gt L}\sigma_j^2}$ |
| Murphy Eq. 12.60 | $-\frac N2\ln\lvert\mathbf C\rvert+\operatorname{tr}(\mathbf C^{-1}\hat{\boldsymbol\Sigma})$ | $-\frac N2\big[\ln\lvert\mathbf C\rvert+\operatorname{tr}(\mathbf C^{-1}\hat{\boldsymbol\Sigma})\big]$ |
| Murphy after Eq. 12.62 | $\hat{\mathbf W}\to\mathbf V$ as $\sigma^2\to0$ | $\hat{\mathbf W}\to\mathbf V\boldsymbol\Lambda^{1/2}$, by his own Eq. 12.61: only the *directions* are those of PCA |
| Murphy §12.6.4.3 | logistic case: $\ln\phi'(z)=\ln\cosh(z)$ up to constants | $-2\ln\cosh(z/2)$: the sign matters, it decides between heavy and light tails |
| Murphy §27.6.2 | test RMSE $0.9525$, ten percent less is $0.8563$ | ten percent below $0.9525$ is $0.8572$; $0.8563$ belongs to $0.9514$, the score on the other (quiz) set |
| Bishop §9.4, at Fig. 9.14 | the bound is "a convex function having a unique maximum" | *concave* is meant (in the natural parameters); a non-constant convex function has no interior maximum |
| Mitchell §6.12 | "estimating the means of $k$ Gaussians", called the $k$-means problem | a fine algorithm, but it is soft EM with known variance, not the hard $K$-means of P5.1 |

---

## Part 5 Mastery Exam

*Closed book, about three hours and a half. A simple calculator is allowed. Do each question on paper before reading its answer. Full marks require the reasoning, not only the number.*

### Section A — Clustering

**Question 1 ($K$-means).** Data $0,1,2,6,7,11$, $K=2$, initial centres $0$ and $1$. (a) Run the algorithm to convergence and give $J$ after every half-step. (b) Prove that it always terminates. (c) Draw the $K$-means++ seeding probabilities if the first centre is $1$. (d) A colleague chooses $K$ by the distortion on a held-out set. Comment.

> [!CHECKPOINT]
> **Answer 1.** (a) Assign $\{0\},\{1,2,6,7,11\}$: $J=0+1+25+36+100=162$. Means $0$ and $5.4$: $J=65.2$. Assign: the border is $2.7$, so $\{0,1,2\},\{6,7,11\}$, $J=39.28$. Means $1$ and $8$: $J=2+14=16$. The next assignment changes nothing. Total sum of squares $89.5$, so $82\%$ is explained.
>
> (b) Each half-step minimizes $J$ over one block, so $J$ does not rise. There are at most $K^N$ assignments, each with one optimal set of centres. While $J$ falls strictly, no assignment can repeat; when it does not fall, a fixed tie rule keeps the assignment, and we stop.
>
> (c) Squared distances to $1$: $1,0,1,25,36,100$, sum $163$. Probabilities $0.006,0,0.006,0.153,0.221,0.613$: with $99\%$ the second centre is in the right group.
>
> (d) Held-out distortion keeps falling with $K$, because more centres cover the space more finely. Use the silhouette, a knee, stability, or a mixture model with a held-out likelihood.

**Question 2 (evaluation and linkage).** (a) Two clusters and two classes with the table $\begin{pmatrix}4&1\\1&4\end{pmatrix}$. Compute purity, Rand index and adjusted Rand index. (b) Why is the last so much smaller? (c) Points $0,2,5,7,11$: which two clusters do single and complete linkage return? (d) Derive the cost of a merge in Ward's method.

> [!CHECKPOINT]
> **Answer 2.** (a) Purity $\frac{8}{10}=0.8$. Pairs: $\binom{10}2=45$. $TP=6+0+0+6=12$. Same cluster: $2\binom52=20$, so $FP=8$; same class: $20$, so $FN=8$; $TN=17$. $R=\frac{29}{45}=0.644$. Expected index $\frac{20\cdot20}{45}=8.89$, maximum $20$: $\mathrm{ARI}=\frac{12-8.89}{20-8.89}=0.28$.
>
> (b) Two random balanced clusterings agree on about half of all pairs. ARI measures only what lies above chance.
>
> (c) Single: $\{0,2,5,7\},\{11\}$, since the gap $3$ is smaller than $4$. Complete: $\{0,2\},\{5,7,11\}$, since the diameter $6$ is smaller than $7$.
>
> (d) By the parallel-axis theorem $\Delta J=N_A\lVert\boldsymbol\mu_A-\boldsymbol\mu\rVert^2+N_B\lVert\boldsymbol\mu_B-\boldsymbol\mu\rVert^2$ with $\boldsymbol\mu=\frac{N_A\boldsymbol\mu_A+N_B\boldsymbol\mu_B}{N_A+N_B}$, which gives $\frac{N_AN_B}{N_A+N_B}\lVert\boldsymbol\mu_A-\boldsymbol\mu_B\rVert^2$.

**Question 3 (spectral clustering).** The path $1$–$2$–$3$–$4$ with unit weights. (a) Write $\mathbf L$ and prove $\mathbf f^\top\mathbf L\mathbf f=\frac12\sum_{ij}W_{ij}(f_i-f_j)^2$. (b) Show that the multiplicity of the eigenvalue $0$ is the number of components. (c) Compute $\operatorname{Ncut}$ for the middle cut and for cutting off node 1. (d) The eigenvalues of $\mathbf L_{\mathrm{sym}}$ are $0,0.5,1.5,2$. What does $0.5$ tell you about (c)?

> [!CHECKPOINT]
> **Answer 3.** (a) $\mathbf L=\begin{pmatrix}1&-1&0&0\\-1&2&-1&0\\0&-1&2&-1\\0&0&-1&1\end{pmatrix}$. Expand: $\frac12\sum_{ij}W_{ij}(f_i^2-2f_if_j+f_j^2)=\sum_id_if_i^2-\sum_{ij}W_{ij}f_if_j$.
>
> (b) $\mathbf L\mathbf f=\mathbf 0$ implies $\sum W_{ij}(f_i-f_j)^2=0$, so $\mathbf f$ is constant along edges, hence on components. The indicators of the components are a basis of the null space.
>
> (c) Volumes: degrees $1,2,2,1$. Middle: $\frac13+\frac13=0.667$. End: $\frac11+\frac15=1.2$. The balanced cut wins, although both cut one edge.
>
> (d) The relaxation gives $\lambda_2\le\min\operatorname{Ncut}$. No cut can be better than $0.5$; ours has $0.667$, so it is close to optimal (in fact optimal). The Fiedler vector of $\mathbf L$, $\propto(0.65,0.27,-0.27,-0.65)$, has its sign change in the middle.

### Section B — Mixtures and EM

**Question 4 (responsibilities).** $\boldsymbol\pi=(0.7,0.3)$, unit variances, means $0$ and $3$. (a) Compute the responsibilities at $x=1$ and $x=2$. (b) Where are both equal to $\frac12$? (c) Show that for a shared covariance the responsibilities are a softmax of linear functions.

> [!CHECKPOINT]
> **Answer 4.** (a) $x=1$: $0.7\cdot0.2420=0.1694$ and $0.3\cdot0.0540=0.0162$, so $(0.913,0.087)$. $x=2$: $(0.342,0.658)$.
>
> (b) $\ln\frac{0.7}{0.3}-\frac{x^2}2+\frac{(x-3)^2}2=0$, so $x=1.5+\frac{0.847}3=1.78$.
>
> (c) $\ln\pi_k-\frac12(\mathbf x-\boldsymbol\mu_k)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu_k)$ contains $-\frac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x$, which is common to all $k$ and cancels. What remains is $\mathbf w_k^\top\mathbf x+w_{k0}$, as in linear discriminant analysis (P2.5).

**Question 5 (exit test 1: EM never decreases the likelihood).** (a) State and prove the decomposition of $\ln p(\mathbf X\mid\boldsymbol\theta)$, once by algebra and once by Jensen. (b) Prove monotonicity and mark where the exactness of the E-step is used. (c) Show that the gradients of $Q$ and of the log-likelihood agree at $\boldsymbol\theta^{\text{old}}$. (d) Is the limit a global maximum?

> [!CHECKPOINT]
> **Answer 5.** (a) $\ln p(\mathbf X\mid\boldsymbol\theta)=\ln p(\mathbf X,\mathbf Z\mid\boldsymbol\theta)-\ln p(\mathbf Z\mid\mathbf X,\boldsymbol\theta)$ for every $\mathbf Z$. Add and subtract $\ln q(\mathbf Z)$ and take the expectation under $q$: $\ln p=\mathcal L(q,\boldsymbol\theta)+D_{\mathrm{KL}}(q\Vert p(\mathbf Z\mid\mathbf X,\boldsymbol\theta))$. Jensen: $\ln\mathbb E_q[p(\mathbf X,\mathbf Z)/q]\ge\mathbb E_q[\ln p(\mathbf X,\mathbf Z)/q]=\mathcal L$, with equality exactly for a constant ratio, i.e. $q=p(\mathbf Z\mid\mathbf X,\boldsymbol\theta)$.
>
> (b) With $q=p(\mathbf Z\mid\mathbf X,\boldsymbol\theta^{\text{old}})$: $\ln p(\mathbf X\mid\boldsymbol\theta^{\text{new}})\ge\mathcal L(q,\boldsymbol\theta^{\text{new}})\ge\mathcal L(q,\boldsymbol\theta^{\text{old}})=\ln p(\mathbf X\mid\boldsymbol\theta^{\text{old}})$. First: KL $\ge0$. Second: the M-step. The *equality* is the exact E-step, KL $=0$.
>
> (c) $D_{\mathrm{KL}}(q\Vert p(\mathbf Z\mid\mathbf X,\boldsymbol\theta))$ as a function of $\boldsymbol\theta$ has a minimum at $\boldsymbol\theta^{\text{old}}$, so its gradient is zero there, and $\nabla\ln p=\nabla\mathcal L=\nabla Q$ (the entropy of $q$ does not depend on $\boldsymbol\theta$).
>
> (d) No. It is a stationary point, generally a local maximum; for GMMs with free covariances the likelihood is not even bounded.

**Question 6 (exit test 2: $K$-means as a limit).** Derive $K$-means from EM on a GMM with $\boldsymbol\Sigma_k=\epsilon\mathbf I$. Treat the responsibilities, the updates and the objective. What happens to $\boldsymbol\pi$? Name three assumptions that $K$-means inherits.

> [!CHECKPOINT]
> **Answer 6.** Divide by the term of the nearest centre $j^*$: $\gamma_{nk}=\frac{(\pi_k/\pi_{j^*})e^{-\Delta_{nk}/2\epsilon}}{1+\sum_{j\ne j^*}(\pi_j/\pi_{j^*})e^{-\Delta_{nj}/2\epsilon}}$, with $\Delta_{nk}=\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2-\lVert\mathbf x_n-\boldsymbol\mu_{j^*}\rVert^2\gt0$. For $\epsilon\to0$ this tends to $1$ for $k=j^*$ and to $0$ otherwise: the assignment step. The M-step $\boldsymbol\mu_k=\sum_n\gamma_{nk}\mathbf x_n/\sum_n\gamma_{nk}$ becomes the cluster mean.
>
> Objective: $\epsilon Q=-\frac12\sum_{n,k}\gamma_{nk}\lVert\mathbf x_n-\boldsymbol\mu_k\rVert^2+\epsilon\sum_{n,k}\gamma_{nk}\ln\pi_k-\frac{ND}2\epsilon\ln(2\pi\epsilon)\to-\frac12J$, because $\epsilon\ln\epsilon\to0$. The weights $\pi_k\gt0$ have no influence in the limit: a constant ratio against an exponential.
>
> Inherited: round clusters, equal spread, certain membership (and no role for cluster sizes).

**Question 7 (one step of EM).** Two biased coins. In each of four rounds somebody picks one coin at random (probability $\pi_k$) and throws it ten times. Heads: $9,8,2,3$. Start with $\boldsymbol\pi=(\frac12,\frac12)$, $\boldsymbol\theta=(0.6,0.4)$. Do one full EM iteration.

> [!CHECKPOINT]
> **Answer 7.** The ratio of the likelihoods is $(0.6/0.4)^{h-(10-h)}=1.5^{2h-10}$. For $h=9$: $1.5^8=25.6$, $\gamma_1=0.962$. For $h=8$: $1.5^6=11.4$, $0.919$. For $h=2$: $0.081$. For $h=3$: $1.5^{-4}=0.198$, $0.165$.
>
> $N_1=2.127$, $N_2=1.873$, so $\boldsymbol\pi=(0.532,0.468)$. $\theta_1=\frac{0.962\cdot9+0.919\cdot8+0.081\cdot2+0.165\cdot3}{10\cdot2.127}=0.784$, $\theta_2=0.285$.
>
> The log-likelihood (without the constant binomial coefficients) rises from $-26.06$ to $-22.81$, and the next responsibilities are $1.000,0.997,0.001,0.005$.

**Question 8 (pathologies).** (a) Show that the likelihood of a two-component GMM is unbounded, and that of a single Gaussian on distinct data is not. (b) Give three remedies. (c) Why is the posterior mean of $\boldsymbol\mu_1$ meaningless under a symmetric prior? (d) All means start at the same place, with equal covariances. What does EM do?

> [!CHECKPOINT]
> **Answer 8.** (a) Put $\boldsymbol\mu_1=\mathbf x_1$, $\boldsymbol\Sigma_1=\sigma^2\mathbf I$. The factor of $\mathbf x_1$ is at least $\pi_1(2\pi\sigma^2)^{-D/2}\to\infty$; every other factor is at least $\pi_2\mathcal N(\mathbf x_n\mid\boldsymbol\mu_2,\boldsymbol\Sigma_2)\gt0$, independent of $\sigma$. The product diverges. With one spherical Gaussian the other points contribute $e^{-c/\sigma^2}$, which beats every power of $1/\sigma$. (With a full covariance one also needs data that span the space.)
>
> (b) Inverse-Wishart prior and MAP; a floor or a shared covariance; detect and restart. Variational Bayes also avoids it.
>
> (c) The posterior is invariant under permutations of the labels, so all $\mathbb E[\boldsymbol\mu_k]$ are equal: an average over names.
>
> (d) $\gamma_{nk}=\pi_k$ for all $n$. All components receive the global mean and covariance and stay there: a saddle point.

**Question 9 (missing data).** (a) $\boldsymbol\mu=(1,2)$, $\boldsymbol\Sigma=\begin{pmatrix}4&2\\2&3\end{pmatrix}$; an example has $x_1=3$, and $x_2$ is missing. Compute $\mathbb E[x_2]$ and $\mathbb E[x_2^2]$. (b) What goes wrong if one uses $\mathbb E[x_2]^2$ instead? (c) Classify: a scale that fails when it is overloaded; a survey page that was lost in the mail; a test that is ordered only if a recorded first test is positive.

> [!CHECKPOINT]
> **Answer 9.** (a) $\mathbb E[x_2]=2+\frac24(3-1)=3$, variance $3-\frac{4}{4}=2$, so $\mathbb E[x_2^2]=9+2=11$.
>
> (b) The variance of $x_2$ is underestimated at every iteration, by the missing fraction times the conditional variance. The fitted correlations become too strong and the model overconfident.
>
> (c) MNAR (the missing weight itself is the cause); MCAR; MAR.

**Question 10 (mixture of experts).** (a) Two regression lines through the origin, data $(x,t)=(1,1),(2,2),(1,-1),(2,-2)$, $\gamma_{n1}=(0.9,0.8,0.2,0.1)$. Do the M-step for both slopes. (b) Derive the gradient for a softmax gate. (c) Why must the gates of a hierarchical mixture depend on $\mathbf x$? (d) When is the predictive mean a bad prediction?

> [!CHECKPOINT]
> **Answer 10.** (a) $w_1=\frac{\sum\gamma xt}{\sum\gamma x^2}=\frac{0.9+3.2-0.2-0.4}{0.9+3.2+0.2+0.4}=\frac{3.5}{4.7}=0.745$; $w_2=\frac{0.1+0.8-0.8-3.6}{0.1+0.8+0.8+3.6}=\frac{-3.5}{5.3}=-0.660$. They are on their way to $\pm1$.
>
> (b) $\partial\ln\pi_k/\partial a_j=\delta_{kj}-\pi_j$, so $\nabla_{\mathbf v_j}\sum_{n,k}\gamma_{nk}\ln\pi_k(\mathbf x_n)=\sum_n(\gamma_{nj}-\pi_j(\mathbf x_n))\mathbf x_n$, using $\sum_k\gamma_{nk}=1$.
>
> (c) With constant gates the products of the gates along the paths are constants that sum to one: a flat mixture.
>
> (d) When $p(t\mid\mathbf x)$ has several modes, as in inverse problems. The mean may lie in a region of zero density.

### Section C — Continuous latent variables

**Question 11 (PCA).** (a) Derive the first principal direction with a Lagrange multiplier, and the second. (b) Prove that maximum variance and minimum error are the same. (c) Compute everything for the points $(2,1),(1,2),(-1,-2),(-2,-1)$ with $L=1$. (d) $N=100$, $D=10^6$: how do you compute it?

> [!CHECKPOINT]
> **Answer 11.** (a) Stationarity of $\mathbf u^\top\mathbf S\mathbf u+\lambda(1-\mathbf u^\top\mathbf u)$: $\mathbf S\mathbf u=\lambda\mathbf u$, with variance $\lambda$, so take the largest. For the second add $-\eta\,\mathbf u^\top\mathbf u_1$; multiplying by $\mathbf u_1^\top$ gives $\eta=0$, so again an eigenvector, the next one.
>
> (b) For an orthonormal basis $\frac1N\sum_n\lVert\mathbf x_n-\bar{\mathbf x}\rVert^2=\sum_{j\le L}\mathbf u_j^\top\mathbf S\mathbf u_j+\sum_{j\gt L}\mathbf u_j^\top\mathbf S\mathbf u_j$. The left side is fixed; the first sum is the kept variance, the second the error.
>
> (c) $\mathbf S=\begin{pmatrix}2.5&2\\2&2.5\end{pmatrix}$, $\lambda=(4.5,0.5)$, $\mathbf u_1=(1,1)/\sqrt2$, scores $\pm2.12$, reconstructions $\pm(1.5,1.5)$, error $0.5$ per point, $90\%$ kept.
>
> (d) Eigenvectors $\mathbf v$ of the $100\times100$ matrix $\frac1N\tilde{\mathbf X}\tilde{\mathbf X}^\top$, then $\mathbf u=\tilde{\mathbf X}^\top\mathbf v/\sqrt{N\lambda}$; or directly a thin SVD. At most $99$ components have variance.

**Question 12 (PPCA).** The eigenvalues of $\mathbf S$ are $6,3,1.5,0.9,0.6$, and $L=2$. (a) Give $\sigma^2_{\mathrm{ML}}$ and the lengths of the columns of $\mathbf W_{\mathrm{ML}}$ (for $\mathbf R=\mathbf I$). (b) How many free parameters has the covariance, compared with a full one? (c) Prove that $\mathbf W$ can be determined only up to a rotation. (d) Show that the posterior mean becomes the PCA projection for $\sigma^2\to0$. (e) With $N=200$, BIC gives the log evidence $-354.6,-312.9,-303.8,-305.1$ (up to a constant) for $L=1,2,3,4$. Your conclusion?

> [!CHECKPOINT]
> **Answer 12.** (a) $\sigma^2=\frac{1.5+0.9+0.6}3=1$. Lengths $\sqrt{6-1}=2.236$ and $\sqrt{3-1}=1.414$.
>
> (b) $DL+1-\frac{L(L-1)}2=10+1-1=10$, against $15$.
>
> (c) $\mathbf W\mathbf R(\mathbf W\mathbf R)^\top=\mathbf W\mathbf W^\top$, so $\mathbf C$ and the entire distribution of $\mathbf x$ are the same.
>
> (d) $\mathbb E[\mathbf z]=(\mathbf W^\top\mathbf W+\sigma^2\mathbf I)^{-1}\mathbf W^\top(\mathbf x-\boldsymbol\mu)\to(\mathbf W^\top\mathbf W)^{-1}\mathbf W^\top(\mathbf x-\boldsymbol\mu)$, the least-squares coefficients. Then $\mathbf W\mathbb E[\mathbf z]$ is the orthogonal projection on the span of $\mathbf W$, the principal subspace.
>
> (e) $L=3$, but $L=4$ is only $1.2$ nats behind: hardly evidence (P1.9). $L\le2$ is clearly rejected.

**Question 13 (FA, PCA, CCA).** (a) $x_1=z_1$, $x_2=z_1+0.001z_2$, $x_3=10z_3$ with independent unit Gaussians. Which direction does PCA find, which does one-factor FA find, and why? (b) $\boldsymbol\Sigma_{xx}=\operatorname{diag}(4,1)$, $\operatorname{var}[y]=1$, $\operatorname{cov}[\mathbf x,y]=(1,0.6)$. Find the canonical correlation and direction. (c) Which direction does classical PLS choose, and what correlation does it reach?

> [!CHECKPOINT]
> **Answer 13.** (a) PCA: $x_3$, because its variance $100$ is the largest. FA: $x_1+x_2$, because only these two are correlated; $x_3$ becomes private noise, $\psi_3=100$.
>
> (b) $\mathbf T=\boldsymbol\Sigma_{xx}^{-1/2}\boldsymbol\Sigma_{xy}=(\frac12,0.6)$, $\rho=\sqrt{0.25+0.36}=0.781$, direction $\mathbf a\propto\boldsymbol\Sigma_{xx}^{-1}\boldsymbol\Sigma_{xy}=(0.25,0.6)$. With one-dimensional $y$, CCA is linear regression.
>
> (c) PLS maximizes the covariance: $\mathbf a\propto(1,0.6)$. Its correlation is $\frac{1+0.36}{\sqrt{4+0.36}}=0.651$. The large variance of $x_1$ attracted it.

**Question 14 (ICA).** (a) Why can Gaussian sources not be separated? (b) Give two variables that are uncorrelated but dependent. (c) White data $\mathbf y$ come from two independent sources of unit variance with excess kurtosis $\kappa_1,\kappa_2$. Show that $y=\cos\theta\,z_1+\sin\theta\,z_2$ has $\kappa(y)=\cos^4\theta\,\kappa_1+\sin^4\theta\,\kappa_2$, and evaluate this for two uniform sources at $0°$ and $45°$. (d) Derive the FastICA update.

> [!CHECKPOINT]
> **Answer 14.** (a) $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$ and $\mathbf R\mathbf z$ have the same distribution, so $\mathbf A$ and $\mathbf A\mathbf R^\top$ give the same data distribution $\mathcal N(\mathbf 0,\mathbf A\mathbf A^\top)$.
>
> (b) $y_1\sim\mathcal N(0,1)$, $y_2=y_1^2$: covariance $\mathbb E[y_1^3]=0$.
>
> (c) $\mathbb E[y^4]=c^4\mathbb E[z_1^4]+6c^2s^2+s^4\mathbb E[z_2^4]$ (odd terms vanish). Subtract $3=3(c^2+s^2)^2=3c^4+6c^2s^2+3s^4$. Uniform, $\kappa=-1.2$: at $0°$ $-1.2$, at $45°$ $-1.2(\frac14+\frac14)=-0.6$. The mixture is closer to Gaussian, so searching for the largest $\lvert\kappa\rvert$ finds a source.
>
> (d) Stationarity on the unit sphere: $\mathbb E[\mathbf yg(\mathbf v^\top\mathbf y)]=\beta\mathbf v$. Newton with $\mathbb E[\mathbf y\mathbf y^\top g']\approx\mathbb E[g']\mathbf I$; multiply by $\beta-\mathbb E[g']$: $\mathbf v\propto\mathbb E[\mathbf yg]-\mathbb E[g']\mathbf v$.

**Question 15 (sparse coding and kernel PCA).** (a) Atoms $\mathbf e_1,\mathbf e_2,\frac1{\sqrt2}(1,1)$, $\mathbf x=(1,1)$, $\lambda=0.2$. Verify that $\mathbf z=(0,0,\sqrt2-0.2)$ is optimal. (b) Why do we need $\lVert\mathbf w_j\rVert\le1$? (c) Derive the kernel PCA eigenproblem and its normalization. (d) Compute the centred kernel matrix and the projections for $x=-1,0,1$ and $k=(xx')^2$.

> [!CHECKPOINT]
> **Answer 15.** (a) Residual $\mathbf r=(1,1)-1.214\cdot(0.707,0.707)=(0.141,0.141)$. $\mathbf W^\top\mathbf r=(0.141,0.141,0.2)$. Active atom: equal to $\lambda\operatorname{sign}(z_3)=0.2$ ✓; the others: at most $\lambda$ in absolute value ✓. The lasso is convex, so this is a global optimum.
>
> (b) Replace $\mathbf W$ by $c\mathbf W$ and $\mathbf z$ by $\mathbf z/c$: same fit, penalty divided by $c$. Without a bound the penalty can be made as small as we like.
>
> (c) $\mathbf v=\sum_na_n\boldsymbol\phi(\mathbf x_n)$ in $\mathbf C\mathbf v=\lambda\mathbf v$, multiplied by all $\boldsymbol\phi(\mathbf x_l)^\top$, gives $\mathbf K^2\mathbf a=\lambda N\mathbf K\mathbf a$, solved by $\mathbf K\mathbf a=\lambda N\mathbf a$. $\lVert\mathbf v\rVert^2=\mathbf a^\top\mathbf K\mathbf a=\lambda N\lVert\mathbf a\rVert^2=1$.
>
> (d) $\tilde{\mathbf K}=\frac19(1,-2,1)^\top(1,-2,1)$, eigenvalue $\frac69=\frac23$, projections $(\frac13,-\frac23,\frac13)$, up to sign: the centred values of $x^2$.

### Section D — Discrete, relational and nonparametric models

**Question 16 (NMF and matrix factorization).** (a) Derive the multiplicative update for $\mathbf H$ from gradient descent. (b) $\mathbf V=\begin{pmatrix}1&2\\3&4\end{pmatrix}$, $L=1$, all ones: do one update of $\mathbf H$ and one of $\mathbf W$. (c) PMF: $r=5$, $\mu+b+c=4.1$, $\mathbf u=(0.5,-0.2)$, $\mathbf v=(1,0.5)$, $\eta=\lambda=0.1$: one SGD step. (d) Why is the SVD of the table with zeros in the empty cells wrong?

> [!CHECKPOINT]
> **Answer 16.** (a) $\nabla_{\mathbf H}F=\mathbf W^\top\mathbf W\mathbf H-\mathbf W^\top\mathbf V$. With step $H_{ld}/(\mathbf W^\top\mathbf W\mathbf H)_{ld}$ the term $H_{ld}$ cancels, and $H_{ld}(\mathbf W^\top\mathbf V)_{ld}/(\mathbf W^\top\mathbf W\mathbf H)_{ld}$ remains.
>
> (b) $\mathbf H=(4,6)/2=(2,3)$, squared error $1+1+1+1=4$ (before: $0+1+4+9=14$). $\mathbf W=(8,18)/13=(0.615,1.385)$, error $0.154$.
>
> (c) $\mathbf u^\top\mathbf v=0.4$, $e=0.5$. $\mathbf u=(0.5+0.1(0.5-0.05),\,-0.2+0.1(0.25+0.02))=(0.545,-0.173)$, $\mathbf v=(1+0.1(0.25-0.1),\,0.5+0.1(-0.1-0.05))=(1.015,0.485)$. New error $0.43$.
>
> (d) It treats "not rated" as "rated zero". With $99\%$ empty cells, almost all of the loss is about invented numbers.

**Question 17 (LDA and block models).** (a) Write the generative story of LDA. In what way is it more than a mixture of multinomials? (b) $V=4$, $\beta=0.5$, $\alpha=1$. Without the present token: the word occurs $4$ times among $20$ in topic 1, $1$ time among $10$ in topic 2; the document has $3$ tokens in topic 1 and $5$ in topic 2. Compute the Gibbs probabilities. (c) Give a matrix $\boldsymbol\eta$ of a block model whose blocks a minimum-cut method cannot find.

> [!CHECKPOINT]
> **Answer 17.** (a) $\boldsymbol\phi_k\sim\mathrm{Dir}(\beta)$; $\boldsymbol\theta_d\sim\mathrm{Dir}(\alpha)$; for each token $z\sim\mathrm{Cat}(\boldsymbol\theta_d)$, $w\sim\mathrm{Cat}(\boldsymbol\phi_z)$. The topic is drawn per *word* and not per document, so one document can mix topics.
>
> (b) Topic 1: $\frac{4.5}{22}\cdot4=0.818$. Topic 2: $\frac{1.5}{12}\cdot6=0.75$. Normalized: $0.522$ and $0.478$.
>
> (c) $\begin{pmatrix}0.1&0.9\\0.9&0.1\end{pmatrix}$: almost all edges run *between* the blocks. The nodes of a block are equivalent, but not connected to each other.

**Question 18 (Dirichlet processes).** (a) Derive the CRP from a finite mixture with a $\mathrm{Dir}(\alpha/K)$ prior. (b) $\alpha=2$, four customers: expected number of tables? (c) Show that the probability of a partition does not depend on the order of arrival. (d) Why is a draw $G\sim\mathrm{DP}(\alpha,G_0)$ discrete, and why is that useful? (e) The posterior of a DP mixture on 150 points has its mode at 6 clusters. May you publish "there are six types"?

> [!CHECKPOINT]
> **Answer 18.** (a) $p(z_{N+1}=k)=\frac{N_k+\alpha/K}{N+\alpha}\to\frac{N_k}{N+\alpha}$ for occupied components. The $K-K_+$ empty ones together have $\frac{\alpha(1-K_+/K)}{N+\alpha}\to\frac\alpha{N+\alpha}$.
>
> (b) $\frac22+\frac23+\frac24+\frac25=2.57$.
>
> (c) Each table contributes $\alpha\cdot1\cdot2\cdots(N_k-1)$ in the numerators; the denominators are $\alpha,\alpha+1,\dots,\alpha+N-1$ in any case. The product depends only on the sizes.
>
> (d) By stick-breaking $G=\sum_k\pi_k\delta_{\boldsymbol\theta_k}$. Draws repeat with positive probability, and points with the same $\boldsymbol\theta$ form a cluster.
>
> (e) No. Under a DP mixture small superfluous clusters are expected at every sample size, and the number depends on $\alpha$ and $G_0$. Report co-clustering probabilities and the large, stable clusters, and test the sensitivity to the prior.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q5 and Q6 perfect, at least 13 others solid | go to Part 6 |
| Q5 or Q6 shaky | write both derivations from memory on three different days; they return in Parts 6 and 11 |
| Section A weak | redo the six-point and two-triangle examples of P5.1 by hand |
| Section B weak | code EM for the coins of Question 7 and assert that the likelihood rises |
| Section C weak | reread the spectral theorem and the SVD (P1.5), then P5.5; most of the section is one Rayleigh quotient |
| Section D weak | not urgent for Part 6 except the Gibbs formula of LDA; return after P6.10 |

---

## Where we go next

We asked whether one can learn without a teacher. One can, if one is willing to tell a story about how the data came to be, and to let the data correct the story.

Look back at what made it work. In every model the E-step was *possible*. For a mixture the posterior is a table with $K$ entries; for factor analysis it is a Gaussian. We were lucky, or rather we were careful: we chose only stories whose hidden part can be computed exactly. LDA was the first crack. There the words of a document tie all its topics together, and no formula exists.

What if the hidden variables form a chain in time, a grid of pixels, a network of diseases and symptoms? What if the posterior has no name? Then we need two new things: a **language** for saying which variable depends on which, and **algorithms** for inference when the exact answer is out of reach.

**Part 6** supplies both. Graphical models are the language; the plates of this Part were its first sentences. Message passing is the E-step on chains and trees, and with it EM will train hidden Markov models. Where exactness ends, take the decomposition $\ln p=\mathcal L+D_{\mathrm{KL}}$ and maximize $\mathcal L$ over a *restricted* family of $q$: that is variational inference. Or draw samples, as our two Gibbs samplers already did, and learn why that is allowed.

You have learned to ask: *what is hidden behind the data?* Now we ask: *how are all the hidden things connected?*
