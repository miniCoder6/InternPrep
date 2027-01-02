# Part 11 — Representation Learning, Autoencoders, Energy-Based & Deep Generative Models

*Unified from Goodfellow–Bengio–Courville (Ch. 14, 15, 18, 20, with §8.7.6, §13.4, §16.7, §19.3, §19.5), Bengio's* Learning Deep Architectures for AI *(§1, §3, §4.3–4.6, §5–10), Murphy (§13.8, §19.4.2, §19.5, §27.7, Ch. 28), Bishop (§12.4.2) and Nielsen (Ch. 6, on deep belief networks).*

---

## Before we begin

So far, almost every network in this guide had a teacher. Someone wrote the label, the network guessed, and the error flowed back. Take the teacher away. You have a million photographs and not one label. What can you still learn?

Two things, and this Part shows that they are nearly the same thing:

1. **A good description.** Find new coordinates in which the data become simple. That is *representation learning*.
2. **A good imagination.** Find the probability distribution the data came from, so well that you can draw new examples. That is *generative modelling*.

Why nearly the same? To invent a convincing face you must know that faces have a pose, a light direction, an age and a mood, and that these can be changed one at a time. Whoever can generate has understood what varies. And whoever has found what varies needs only a little more to generate.

One difficulty runs through all ten modules. A probability must sum to one. For an image of $28\times28$ binary pixels the sum has $2^{784}$ terms. Every model below is one particular way to live with that sum: estimate it, avoid it, bound it, factor it away, or stop asking for probabilities at all.

> [!INTUITION]
> Imagine a landscape on which every possible image is a place. Real images lie in the valleys, noise lies on the high plateaus. Learning means shaping this landscape.
>
> An *autoencoder* learns which way is downhill. An *energy-based model* learns the height itself, but not the sea level. A *VAE* and a *GAN* do not draw the landscape at all: they learn a machine that throws balls so that they land in the valleys. An *autoregressive* model walks there one coordinate at a time, and knows the exact probability of every step.

**What I assume.** KL divergence and its two directions (P1.4); Jacobians, change of variables and matrix calculus (P1.5); EM and the identity "log-likelihood = bound + KL" (P5.3); PCA and probabilistic PCA (P5.5–P5.6); sparse coding (P5.7); undirected graphs, the Boltzmann distribution and the MRF gradient (P6.2, P6.6); variational inference (P6.7); importance sampling, Gibbs sampling, AIS and Hamiltonian Monte Carlo (P6.9–P6.10); backpropagation (P7.4); batch normalization (P8.6); convolution (Part 9).

**What you should be able to do at the end** (the exit test from the syllabus):

1. Derive the ELBO, and explain why the reparameterization trick is needed.
2. Write the RBM log-likelihood gradient as a positive minus a negative phase, and say what contrastive divergence approximates.

### The map of the territory

```mermaid
flowchart LR
    A["<b>P11.1</b><br/>Philosophy of<br/>representation"] --> B["<b>P11.2</b><br/>Autoencoders<br/>and manifolds"]
    A --> C["<b>P11.3</b><br/>Energy-based<br/>models"]
    C --> D["<b>P11.4</b><br/>RBMs and<br/>CD"]
    D --> E["<b>P11.5</b><br/>Confronting the<br/>partition function"]
    D --> F["<b>P11.6</b><br/>DBNs, DBMs,<br/>pretraining"]
    D --> G["<b>P11.7</b><br/>Specialized<br/>Boltzmann models"]
    B --> H["<b>P11.8</b><br/>VAEs, GANs,<br/>autoregressive nets"]
    F --> H
    H --> I["<b>P11.9</b><br/>Sampling and<br/>evaluating"]
    E --> I
    I --> J["<b>P11.10</b><br/>Continuation and<br/>open questions"]

    classDef rep fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef ener fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef dirg fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef meta fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,B rep
    class C,D,E,F,G ener
    class H,I dirg
    class J meta
```

| Module | Question it answers |
|---|---|
| **P11.1** Philosophy of representation | What makes one description of the data better than another? |
| **P11.2** Autoencoders and manifolds | What does a network learn when it only copies its input under a handicap? |
| **P11.3** Energy-based models | How do we turn any score into a probability, and why does learning get two phases? |
| **P11.4** RBMs and contrastive divergence | Which Boltzmann machine is simple enough to train, and by what shortcut? |
| **P11.5** The partition function | What can we do when $Z$ is out of reach? |
| **P11.6** DBNs, DBMs, pretraining | How did depth first become trainable, and why does stacking make sense? |
| **P11.7** Specialized Boltzmann models | What about real numbers, images, and sequences? |
| **P11.8** Directed generative models | How do VAEs, GANs and autoregressive networks escape $Z$? |
| **P11.9** Sampling and evaluating | How do I sample from a denoiser, and how do I not fool myself? |
| **P11.10** Continuation, open questions | How do we find good optima, and why did unsupervised learning return? |

Here is the same territory from another side: how does each family treat the probability of an example?

```mermaid
flowchart TB
    G["<b>Deep generative models</b><br/>trained by (approximate)<br/>maximum likelihood or a game"]
    G --> EX["<b>Explicit density</b><br/>there is a formula for p(x)"]
    G --> IM["<b>Implicit density</b><br/>only a sampler"]
    EX --> TR["<b>Tractable</b><br/>exact log p(x)"]
    EX --> AP["<b>Approximate</b><br/>bound or MCMC"]
    TR --> AR["Autoregressive<br/>FVBN, NADE, MADE,<br/>PixelRNN, PixelCNN"]
    TR --> FL["Normalizing flows<br/>invertible change<br/>of variables"]
    AP --> VA["Variational, directed<br/>VAE"]
    AP --> MC["Boltzmann family<br/>RBM, DBN, DBM"]
    IM --> GA["One-shot sampler<br/>GAN, moment matching"]
    IM --> GS["Markov-chain sampler<br/>GSN, denoising AE"]

    classDef root fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef exact fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef appr fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef impl fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    class G,EX root
    class TR,AR,FL exact
    class AP,VA,MC appr
    class IM,GA,GS impl
```

Keep this tree in mind. Each branch buys something and pays for it, and P11.8 will say exactly what.

### Notation, and a phrasebook for this Part

Vectors are columns. For Boltzmann machines I write $\mathbf v$ for the visible units, $\mathbf h$ for the hidden units, and always

$$
E(\mathbf v,\mathbf h)=-\mathbf b^\top\mathbf v-\mathbf c^\top\mathbf h-\mathbf v^\top\mathbf W\mathbf h ,
$$

with $\mathbf b$ the visible bias, $\mathbf c$ the hidden bias, and $\mathbf W$ of size $n_v\times n_h$. For autoencoders and directed models the input is $\mathbf x$ and the code is $\mathbf h$ or $\mathbf z$. $\sigma(\cdot)$ is the logistic sigmoid, $\zeta(a)=\log(1+e^a)$ the softplus, and $\log$ is the natural logarithm. A tilde on a distribution, $\tilde p$, means *not normalized*.

| Idea | This Part | Goodfellow et al. | Bengio (FTML) | Murphy |
|---|---|---|---|---|
| visible, hidden units | $\mathbf v,\ \mathbf h$ | $\boldsymbol v,\ \boldsymbol h$ | $\mathbf x,\ \mathbf h$ | $\mathbf v,\ \mathbf h$ ($R$ and $K$ of them) |
| RBM interaction | $\mathbf v^\top\mathbf W\mathbf h$ | $\boldsymbol v^\top\boldsymbol W\boldsymbol h$ | $\mathbf h'W\mathbf x$ (so $W$ is transposed) | $\mathbf v^\top\mathbf W\mathbf h$ |
| minus log of the unnormalized marginal | free energy $F(\mathbf v)$ | writes $\log\tilde p(\boldsymbol v)$ | $\mathrm{FreeEnergy}(\mathbf x)$ | $F(\mathbf v)$ |
| encoder, decoder | $f,\ g$ | $f,\ g$ | $\mathbf c(\cdot),\ \mathbf f(\cdot)$ | — |
| approximate posterior | $q(\mathbf h\mid\mathbf v)$ | $q$ | $Q$ | $q$ |
| variational lower bound | $\mathcal L$, ELBO | $\mathcal L(\boldsymbol v,\boldsymbol\theta,q)$ | right side of its eq. (56) | $L$ |
| persistent chains | PCD | SML or PCD | persistent MCMC | SML, PCD |

> [!PITFALL]
> **Five traps of vocabulary.**
>
> - *Energy* depends on visible **and** hidden units. *Free energy* depends on the visible units only: the hidden ones have been summed out.
> - *Contrastive divergence* is the name of an objective **and** of a learning rule, and the rule is not exactly the gradient of the objective.
> - A *deep belief network* (DBN) is not a *deep Boltzmann machine* (DBM), and neither is a *dynamic Bayesian network*, which Murphy also calls DBN.
> - *Score* in this Part means $\nabla_{\mathbf x}\log p(\mathbf x)$, a derivative with respect to the **data**. In statistics the word often means the derivative with respect to the parameters.
> - The log-likelihood of continuous data is a **density**. It can be positive, and it changes when you rescale the pixels.

---
## P11.1 — The Philosophy of Representation Learning

### Step 1 — Intuition

Divide 210 by 6. Easy. Now divide CCX by VI. Same question, same answer, but most people first translate into Arabic digits. The *information* is identical; the *work* is not. That is Goodfellow's opening example, and it contains the whole definition:

> [!KEY]
> A good representation is one that makes the **next task easy**.

This is why the hidden layers of a classifier are interesting. The last layer is only a linear classifier. So everything below it has one job: to bend the data until a straight cut is enough.

Now think of how you describe a person to a friend at the station. You do not say "it is person number 4,812". You say "tall, red coat, glasses, carries a cello". Four attributes, and your friend can recognize someone nobody has ever described before. Numbering people is a *local* code. Listing attributes is a *distributed* code. Most of the power of deep learning comes from the second.

### Step 2 — Visual mental model

Three straight cuts through a cake. Each cut asks one yes/no question, and each piece has its own answer pattern:

```text
   LOCAL CODE: one unit per region           DISTRIBUTED CODE: one unit per question

   . c1 .  |  . c2 .                               \  h1       /  h2
  ---------+---------                          100  \   110   /  010
   . c3 .  |  . c4 .                         --------X-------X--------- h3
                                             101    / \ 111 /  \   011
   4 prototypes -> 4 regions                       / 001 \ /    \
   n prototypes -> n regions                  3 cuts -> 7 regions (000 is empty)
                                              n cuts -> about n^2/2 regions in the plane
```

On the left, a new region costs a new unit, and knowing the answer in $c_1$ says nothing about $c_4$. On the right, three units name seven regions, and pieces that share a digit share something about the world.

### Step 3 — Full development

#### Local, distributed, sparse

Take $N$ things to name. A **one-hot** code needs $N$ units, of which exactly one is active. A dense binary code needs only $\log_2N$ units. Between them lies a whole family:

| Code | Active units | Things it can name with $n$ units | Typical learner |
|---|---|---|---|
| local (one-hot) | 1 | $n$ | $k$-means, trees, nearest neighbours, Gaussian mixtures, $n$-grams |
| sparse | $k\ll n$ | $\binom nk$ | sparse coding, sparse autoencoders, the cortex |
| dense distributed | about $n/2$ | $2^n$ | RBMs, ordinary hidden layers |

If each of $n$ features takes $k$ values instead of two, a distributed code names $O(k^n)$ things; a local code of the same size still names $O(n)$.

Bengio's word for the learners in the first row is **local estimators**. A Gaussian-kernel machine predicts by comparing with stored examples. To learn a function with many bumps, it needs at least one example per bump. A decision tree cannot do better: it can only give different answers in as many regions as it has leaves, and each leaf needs its own examples. A forest is already different. Three trees that each split the space differently tell you *three* things about a point. Together their leaf numbers are a distributed code.

> [!MATH]
> **How many regions can $n$ hyperplanes make?** Let $R(n,d)$ be the largest number of regions into which $n$ hyperplanes cut $\mathbb R^d$.
>
> Add the $n$-th hyperplane to an arrangement of $n-1$. The old ones cut the new one along $n-1$ hyperplanes of dimension $d-2$, so the new hyperplane itself, which is a copy of $\mathbb R^{d-1}$, falls into $R(n-1,d-1)$ pieces. Each piece splits one old region in two. Hence
>
> $$R(n,d)=R(n-1,d)+R(n-1,d-1),\qquad R(0,d)=1,\quad R(n,0)=1 .$$
>
> The sum $S(n,d)=\sum_{j=0}^d\binom nj$ satisfies the same rule, because $\binom nj=\binom{n-1}j+\binom{n-1}{j-1}$. Both agree at the start, so
>
> $$R(n,d)=\sum_{j=0}^{d}\binom nj=O(n^d). \qquad\blacksquare$$

So $n$ linear-threshold features of a $d$-dimensional input need only $O(nd)$ parameters, and separate $O(n^d)$ regions. A local learner needs $O(n^d)$ parameters for the same number of regions.

Does that much freedom not mean overfitting? No, and this is the subtle point. The number of *regions* is large, but the number of *different labelings* that can be learned is not. The VC dimension of a network of linear-threshold units with $w$ weights is only $O(w\log w)$. The classifier on top cannot give every region an arbitrary label. It is forced to respect the shared attributes. That restriction is exactly what lets it speak about regions in which it never saw an example.

> [!TEACHER NOTE]
> There are two ways to generalize. *"This is close to something I have seen"* is smoothness, and it fails in high dimension (P1.3). *"This is a new combination of attributes that I know"* is distributed representation. Glasses learned on men transfer to women. No amount of smoothness gives you that.

#### Sparse representations

Why not always use the dense code? It is the shortest, but it is tangled. Change one property of the scene, and every unit may change. Bengio gives three arguments for a **sparse** code, in which a few units out of many are active:

- **Variable size.** Simple inputs use few units, complicated ones use many. A dense code of fixed length must be long enough for the worst case.
- **Easy to read.** If only the units that matter are on, the next layer can be linear, and interactions become simple.
- **Biology.** About 1 to 4% of cortical neurons are active at the same time.

You already know one machine for sparse codes from P5.7: *sparse coding*, which minimizes

$$
\frac12\lVert\mathbf x-\mathbf D\mathbf h\rVert_2^2+\lambda\lVert\mathbf h\rVert_1
$$

over $\mathbf h$. Here is what this Part adds to it.

> [!MATH]
> **Sparse coding is approximate inference with a point.** Take the directed model $p(h_j)=\frac{\lambda}{2}e^{-\lambda\lvert h_j\rvert}$, $p(\mathbf x\mid\mathbf h)=\mathcal N(\mathbf D\mathbf h,\beta^{-1}\mathbf I)$. The posterior $p(\mathbf h\mid\mathbf x)$ has no useful closed form: all the $h_j$ explain the same $\mathbf x$, so they compete.
>
> Use the bound of P6.7, $\mathcal L(q)=\mathbb E_q[\log p(\mathbf x,\mathbf h)]+H[q]$, and allow for $q$ only a Dirac spike at one point $\boldsymbol\mu$. Then
>
> $$\arg\max_{\boldsymbol\mu}\mathcal L=\arg\max_{\boldsymbol\mu}\ \log p(\mathbf h=\boldsymbol\mu,\mathbf x) =\arg\min_{\boldsymbol\mu}\ \lambda\lVert\boldsymbol\mu\rVert_1+\frac\beta2\lVert\mathbf x-\mathbf D\boldsymbol\mu\rVert_2^2 .$$
>
> That is MAP inference. Alternating it with a gradient step on $\mathbf D$ is EM with a very crude E-step. (The entropy of a spike is $-\infty$, so as a *number* the bound is infinitely loose. As a *learning rule* it works, because this constant does not depend on the parameters.) $\blacksquare$

Three remarks that will come back later. First, a Laplace prior is only sparse in its MAP estimate. A *sample* from it contains no exact zeros. If you want real zeros in samples, use the spike and slab of P2.11. Second, inference is an optimization for every single input, hundreds of times slower than one pass through a network. **Learned ISTA** unrolls a fixed number of its iterations into a network and trains that; so does the *amortized* inference of P11.8. Third, the code can be unstable: a small change of $\mathbf x$ may switch on a different set of dictionary atoms.

> [!NOTE]
> **Compressed sensing**, promised in P5.7. Suppose a signal with $D$ coordinates is $\mathbf x=\boldsymbol\Phi\mathbf z$ with a sparse $\mathbf z$. You measure only $\mathbf y=\mathbf R\mathbf x$, with $\mathbf R$ a random $M\times D$ matrix and $M\ll D$. The equations are hopelessly underdetermined, and yet the $\ell_1$ solution recovers $\mathbf z$ exactly once $M$ is of the order $k\log(D/k)$ for $k$ non-zeros. Sparsity supplies the missing equations. Block 4 shows the sudden change between 20 and 30 measurements.

#### Disentangling the causes

What is the *ideal* representation? The hypothesis of Goodfellow and Bengio: one in which the features correspond to the **underlying causes** of the data, each in its own direction. A photograph has a camera angle, a light source, a person. In pixels these are multiplied and mixed. In the ideal code they are separate knobs.

This tells you when unlabeled data can help a classifier, the question of P8.9:

- **It fails** if $p(\mathbf x)$ is uniform and says nothing about $\mathbb E[\mathbf y\mid\mathbf x]$. Then no amount of $\mathbf x$ helps.
- **It succeeds** if $\mathbf y$ is one of the causes. Suppose $p(\mathbf x)$ is a mixture with one well-separated component per class. The unlabeled data show you the components, and one label per component finishes the job.

More precisely, if $\mathbf h$ collects the causes, $p(\mathbf x)=\mathbb E_{\mathbf h}\,p(\mathbf x\mid\mathbf h)$, and $\mathbf y$ is one of the $h_j$, then Bayes' rule

$$
p(\mathbf y\mid\mathbf x)=\frac{p(\mathbf x\mid\mathbf y)\,p(\mathbf y)}{p(\mathbf x)}
$$

ties the structure of $p(\mathbf x)$ to the thing you want. There is a bonus. Mechanisms are stable. If tomorrow the hospital sees more flu, $p(\mathbf y)$ changes, but how flu causes fever, $p(\mathbf x\mid\mathbf y)$, does not. Models built along the causal direction need less repair when the world shifts.

But there are always more causes than you can encode. Which ones count? Any training criterion answers this silently. **Squared error on pixels says: a cause matters if it changes many pixels, or changes them strongly.** Goodfellow shows an autoencoder for a robot that must play ping-pong. The reconstruction is perfect, except that the ball is missing. It is only a few pixels. Another example is a face model trained with squared error, which paints heads without ears. A model trained with an *adversarial* criterion restores the ears, because a missing ear is easy to notice, even if it is few pixels. Keep this picture for P11.8.

#### What a representation should share: generic priors

Without labels you need hints about which factors to look for. Goodfellow §15.6 and Bengio §3.1 give the list. These are not theorems. They are bets about the world, and each regularizer in this Part is one of them turned into a formula.

| Bet | What it says | Where it appears |
|---|---|---|
| smoothness | $f(\mathbf x+\boldsymbol\epsilon)\approx f(\mathbf x)$ | every kernel method |
| multiple factors | many causes, mostly independent given the code | distributed codes |
| depth | causes are built from simpler causes | DBN, DBM |
| shared factors | tasks use overlapping causes | multi-task and transfer, P8.9 |
| manifolds | the data fill a thin, curved sheet | autoencoders, P11.2 |
| natural clusters | classes are separated by empty regions | semi-supervised learning, tangent classifier |
| coherence in time and space | important causes change slowly | slow features, temporal RBMs |
| sparsity | most causes are absent in one example | sparse coding, sparse AEs |
| simple dependencies | on the top level, a linear or factorial prior is enough | VAE prior $\mathcal N(\mathbf 0,\mathbf I)$ |

> [!NOTE]
> **Bengio's wish list for learning toward AI** (FTML §1.3). Learn functions with far more variations than training examples; learn all levels of abstraction with little human input; learn from very many examples, in time close to linear; learn from mostly unlabeled data; exploit the common structure of many tasks; and capture most of the statistical structure of what is observed. Read this list again after P11.10. It was written in 2009, and it describes modern self-supervised learning rather well.

### Step 4 — Algorithmic recipe

**Is my representation good? A checklist.**

1. Freeze it. Train a *linear* classifier on top, with few labels. Good codes need little.
2. Look at neighbours: do nearby codes mean similar things?
3. Change one factor of the input. Do few code units move (disentangled, sparse), or all of them?
4. Hold out *combinations*, not just examples: train on red squares and blue circles, test on red circles.

The code counts regions, and then runs test 4.

```python
# Block 1 — Counting regions, and why shared attributes generalize
import numpy as np
from math import comb
from itertools import combinations, product
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(0)

def count_regions(W, b):
    """All codes h = 1[Wx+b>0] of n lines in the plane: every region touches a crossing."""
    codes = set()
    for i, j in combinations(range(len(W)), 2):
        x = np.linalg.solve(W[[i, j]], -b[[i, j]])       # where lines i and j cross
        h = (W @ x + b > 0).astype(int)
        for hi, hj in product((0, 1), repeat=2):         # the four regions around it
            h[i], h[j] = hi, hj
            codes.add(tuple(h))
    return len(codes)

print(" n  parameters  regions found  formula  parameters of a one-symbol-per-region code")
for n in (3, 10, 30):
    R = count_regions(rng.normal(size=(n, 2)), rng.normal(size=n))
    f = sum(comb(n, j) for j in range(3))
    print(f"{n:2d}  {3*n:10d}  {R:13d}  {f:7d}  {2*f:6d}")

# Objects = 4 attributes with 5 values each: 625 kinds. Train on 60 of them.
kinds = np.array(list(product(range(5), repeat=4)))
effect = rng.normal(size=(4, 5))
y = (sum(effect[a, kinds[:, a]] for a in range(4)) > 0).astype(int)
distributed = np.concatenate([np.eye(5)[kinds[:, a]] for a in range(4)], axis=1)   # 20 bits
symbolic = np.eye(625)                                    # one bit per kind of object
order = rng.permutation(625); tr, te = order[:60], order[60:]
for name, F in (("symbolic (one-hot)", symbolic), ("distributed", distributed)):
    acc = LogisticRegression(C=10, max_iter=999).fit(F[tr], y[tr]).score(F[te], y[te])
    print(f"{name:19s} {F.shape[1]:3d} features, accuracy on the 565 new: {acc:.3f}")
```

```text
 n  parameters  regions found  formula  parameters of a one-symbol-per-region code
 3           9              7        7      14
10          30             56       56     112
30          90            466      466     932
symbolic (one-hot)  625 features, accuracy on the 565 new: 0.405
distributed          20 features, accuracy on the 565 new: 0.853
```

The formula is met exactly. Thirty cuts in the plane cost 90 parameters and name 466 regions; one prototype per region would cost 932.

The second experiment is the important one. Both classifiers saw the same 60 labeled kinds. The symbolic code cannot say anything about a kind it never saw, so it gives all of them the same constant answer, and scores 0.405. The distributed code learned the *attributes* from the 60 kinds and recombines them: 0.853 on kinds that never occurred in training.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow Ch. 15 | Bengio FTML §1, §3 | Murphy §13.8, §28.2 |
|---|---|---|---|
| Main argument | regions: $O(n^d)$ from $O(nd)$ parameters | local estimators need examples in proportion to the bumps | layers of features, with an analogy to the visual cortex |
| Sparse codes | §13.4, and §19.3 as a Dirac $q$ | variable effective size, instability, biology | full algorithms and compressed sensing |
| Causes | robust to a change of $p(\mathbf y)$; salience | "factors of variation" | — |
| Best at | the theory of *why* | the vision | the algorithms |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Unsupervised features are neutral."** They are not. The training criterion decides what counts as signal. Squared error drops the ping-pong ball. Before you trust a code, ask which small thing in the input would be a large thing for your task.

Check yourself.

> [!CHECKPOINT]
> **Q.** Ten binary features of a three-dimensional input. How many regions at most? And why can a linear classifier on these features not label all of them freely?
> **A.** $\binom{10}0+\binom{10}1+\binom{10}2+\binom{10}3=1+10+45+120=176$ regions. The classifier has 11 parameters. A linear function of 10 features can realize only a small fraction of the $2^{176}$ labelings. That is a restriction on capacity, and it is the reason it generalizes to empty regions.

---
## P11.2 — Autoencoders & Manifold Learning

### Step 1 — Intuition

Ask a student to copy a page. They learn nothing. Ask them to read the page, write a summary on a small card, throw the page away, and rebuild it from the card. Now they must understand which sentences carry the content and which follow from the others.

An **autoencoder** is that student. An encoder $\mathbf h=f(\mathbf x)$ writes the card, a decoder $\mathbf r=g(\mathbf h)$ rebuilds the page. Copying is not the goal. *Copying under a handicap* is, and the handicap decides what is learned:

- a **small card**: the undercomplete autoencoder;
- **few words allowed**, on a card of any size: the sparse autoencoder;
- a **page with coffee stains**, and you must restore the clean one: the denoising autoencoder;
- **a fine for every nervous reaction** to a change of the page: the contractive autoencoder.

### Step 2 — Visual mental model

```text
      x ---[ encoder f ]---> h ---[ decoder g ]---> r        loss L(x, r)
                             ^
                             handicap goes here

  THE DATA MANIFOLD, seen by a denoising autoencoder

         o  corrupted point x~
          \
           \  r(x~) - x~   = the arrow back to the sheet
            v
  ~~~~~~~~~~*~~~~~~~~~~~~~~~~~~  sheet of high probability
            ^          -------->  tangent: moving here gives another real example,
           /                      so the code MUST change
          o
          |  normal: moving here leaves the data,
          |  so the code should NOT change
```

The **manifold hypothesis**: natural data do not fill their space. Random pixels never look like a face. Real images concentrate near a thin, curved sheet of low dimension, on which you can travel by turning the head or moving the light. The directions of travel at a point span its **tangent plane**. PCA was the flat version of this picture, the "pancake" of P5.5. Autoencoders allow the pancake to bend.

### Step 3 — Full development

#### Undercomplete autoencoders, and what a linear one learns

Let the code be smaller than the input, $k\lt D$, and minimize $L(\mathbf x,g(f(\mathbf x)))$. The network cannot keep everything, so it must keep what matters most *for this loss*. If encoder and decoder are linear and the loss is squared error, we can say exactly what that is.

> [!MATH]
> **Theorem.** Let the data be centred with covariance $\mathbf S$, eigenvalues $\lambda_1\ge\dots\ge\lambda_D$, eigenvectors $\mathbf u_1,\dots,\mathbf u_D$ and $\lambda_k\gt\lambda_{k+1}$. Minimize
>
> $$J(\mathbf E,\mathbf G)=\mathbb E\lVert\mathbf x-\mathbf G\mathbf E\mathbf x\rVert^2, \qquad\mathbf E\in\mathbb R^{k\times D},\ \mathbf G\in\mathbb R^{D\times k}.$$
>
> Then at every global minimum $\mathbf G\mathbf E=\mathbf U_k\mathbf U_k^\top$, the PCA projection, and $J_{\min}=\sum_{i\gt k}\lambda_i$.
>
> **Step 1: the best decoder output.** All reconstructions lie in the column space of $\mathbf G$, a subspace $\mathcal M$ of dimension at most $k$. Let $\mathbf P$ be the orthogonal projection onto $\mathcal M$. For each $\mathbf x$, the closest point of $\mathcal M$ is $\mathbf P\mathbf x$. Hence
> $\lVert\mathbf x-\mathbf G\mathbf E\mathbf x\rVert^2\ge\lVert\mathbf x-\mathbf P\mathbf x\rVert^2$, and we lose nothing by taking $\mathbf G\mathbf E=\mathbf P$.
>
> **Step 2: the best subspace.** With $\mathbf P^2=\mathbf P=\mathbf P^\top$,
>
> $$\mathbb E\lVert\mathbf x-\mathbf P\mathbf x\rVert^2=\operatorname{tr}\big((\mathbf I-\mathbf P)\mathbf S\big) =\operatorname{tr}\mathbf S-\operatorname{tr}(\mathbf P\mathbf S).$$
>
> Write $\operatorname{tr}(\mathbf P\mathbf S)=\sum_i\lambda_i\,\mathbf u_i^\top\mathbf P\mathbf u_i=\sum_i\lambda_iw_i$. Each weight satisfies $0\le w_i\le1$, because $\mathbf P$ is a projection, and $\sum_iw_i=\operatorname{tr}\mathbf P\le k$. The largest possible weighted sum gives weight 1 to the $k$ largest eigenvalues and 0 to the rest. That is $\mathbf P=\mathbf U_k\mathbf U_k^\top$, unique because of the gap, and what remains is $\sum_{i\gt k}\lambda_i$. $\blacksquare$

What is *not* determined? For any invertible $\mathbf A$, the pair $(\mathbf A\mathbf E,\mathbf G\mathbf A^{-1})$ has the same loss. So the autoencoder finds the **subspace** but not the axes. The code units may be correlated, unordered and of any scale. PCA adds orthogonality and order by convention.

Bishop §12.4.2 sharpens the result. Suppose you make the *hidden* units nonlinear but keep a single hidden layer and linear outputs. The minimum is still the PCA subspace, because Step 1 never used that the encoder was linear: the reconstructions still lie in a $k$-dimensional linear space. To bend the sheet you need a nonlinear **decoder**, hence extra hidden layers on both sides of the bottleneck. That is *nonlinear PCA*, or in modern words a **deep autoencoder**. The price: the loss is no longer free of bad local minima, and before 2006 nobody could train it well.

> [!WARNING]
> A small code is not enough of a handicap if the encoder is too powerful. In principle a very flexible encoder with *one* code unit could map the $i$-th training example to the number $i$, and the decoder could look it up. Perfect copying, nothing learned. Capacity must be limited, or better, the loss must ask for more than copying. That is what the *regularized* autoencoders do. Their code may even be larger than the input (**overcomplete**).

#### Sparse autoencoders

Add a penalty on the code:

$$
J=L\big(\mathbf x,g(f(\mathbf x))\big)+\Omega(\mathbf h).
$$

Two choices are common.

**The $\ell_1$ penalty,** $\Omega(\mathbf h)=\lambda\sum_j\lvert h_j\rvert$. With ReLU code units you get true zeros. This is not weight decay: the penalty depends on the *data* through $\mathbf h$, so it is not a prior on the parameters. There is a better reading. Think of a generative model $p(\mathbf h)p(\mathbf x\mid\mathbf h)$ and approximate its log-likelihood with one good value of $\mathbf h$, the encoder output:

$$
\log p(\mathbf x)=\log\sum_{\mathbf h}p(\mathbf h,\mathbf x)\ \approx\ \log p(\mathbf h)+\log p(\mathbf x\mid\mathbf h).
$$

With the Laplace prior, $-\log p(\mathbf h)=\sum_j\big(\lambda\lvert h_j\rvert-\log\frac\lambda2\big)$. So the sparsity penalty is the $-\log p(\mathbf h)$ of a latent-variable model. It is not a trick to avoid copying; it is a prior on the code.

**The KL penalty on the average activation.** With sigmoid units let $\hat\rho_j=\frac1m\sum_ih_j^{(i)}$ be the mean activity of unit $j$, and choose a small target such as $\rho=0.05$:

$$
\Omega=\beta\sum_j\mathrm{KL}(\rho\,\Vert\,\hat\rho_j)=\beta\sum_j\Big[\rho\log\frac\rho{\hat\rho_j}+(1-\rho)\log\frac{1-\rho}{1-\hat\rho_j}\Big].
$$

> [!MATH]
> **Its gradient.** Differentiate one term with respect to $\hat\rho_j$:
>
> $$\frac{\partial\,\mathrm{KL}}{\partial\hat\rho_j}=-\frac{\rho}{\hat\rho_j}+\frac{1-\rho}{1-\hat\rho_j} =\frac{\hat\rho_j-\rho}{\hat\rho_j(1-\hat\rho_j)} .$$
>
> In backpropagation, add $\beta$ times this number (divided by $m$) to the derivative of the loss with respect to $h_j^{(i)}$. A unit that is too active is pushed down on every example. Near $\hat\rho_j=1$ the push grows without limit; that is the difference from a plain square. $\blacksquare$

Note what the KL version asks for. Each unit must be rarely active *over the data set*. This does not require that few units be active *for one example*, although with many units the two usually go together. FTML adds a deep remark: in an energy-based model, the partition function stops the model from giving every input a high probability. A sparsity penalty can play the same role. If few codes are available, not every input can be reconstructed well.

#### Denoising autoencoders learn the score

Corrupt the input, $\tilde{\mathbf x}\sim C(\tilde{\mathbf x}\mid\mathbf x)$, by adding noise or setting pixels to zero. Then ask for the *clean* one: minimize $L(\mathbf x,g(f(\tilde{\mathbf x})))$. The identity function is now a bad solution. To undo the damage, the network must know what clean data look like.

How much does it know? With Gaussian noise and squared error, the answer is beautiful: it knows the gradient of the log-density.

> [!MATH]
> **Theorem (Tweedie, Miyasawa, Vincent, Alain–Bengio).** Let $\tilde{\mathbf x}=\mathbf x+\sigma\boldsymbol\epsilon$, $\boldsymbol\epsilon\sim\mathcal N(\mathbf 0,\mathbf I)$, and let $p_\sigma$ be the density of $\tilde{\mathbf x}$. The function that minimizes $\mathbb E\lVert\mathbf r(\tilde{\mathbf x})-\mathbf x\rVert^2$ satisfies
>
> $$\mathbf r^*(\tilde{\mathbf x})-\tilde{\mathbf x}=\sigma^2\,\nabla_{\tilde{\mathbf x}}\log p_\sigma(\tilde{\mathbf x}).$$
>
> **Proof.** The minimizer of an expected squared error is the conditional mean (P1.10): $\mathbf r^*(\tilde{\mathbf x})=\mathbb E[\mathbf x\mid\tilde{\mathbf x}]$. Now differentiate $p_\sigma(\tilde{\mathbf x})=\int p(\mathbf x)\,\mathcal N(\tilde{\mathbf x};\mathbf x,\sigma^2\mathbf I)\,d\mathbf x$. The gradient of the Gaussian with respect to $\tilde{\mathbf x}$ is $\frac{\mathbf x-\tilde{\mathbf x}}{\sigma^2}$ times the Gaussian, so
>
> $$\nabla p_\sigma(\tilde{\mathbf x})=\int p(\mathbf x)\,\frac{\mathbf x-\tilde{\mathbf x}}{\sigma^2}\,\mathcal N(\tilde{\mathbf x};\mathbf x,\sigma^2\mathbf I)\,d\mathbf x =\frac{p_\sigma(\tilde{\mathbf x})}{\sigma^2}\Big(\mathbb E[\mathbf x\mid\tilde{\mathbf x}]-\tilde{\mathbf x}\Big).$$
>
> Divide by $p_\sigma(\tilde{\mathbf x})$ and use $\nabla p/p=\nabla\log p$. $\blacksquare$

Read it slowly. The arrow from the damaged point to its repair is, up to $\sigma^2$, the direction in which probability grows fastest. A denoiser is a compass that always points to the data. No normalization constant appears anywhere, because the gradient of $\log Z$ with respect to $\mathbf x$ is zero.

Two details that are often lost. The score belongs to the **noisy** density $p_\sigma$, not to $p$; the two agree only as $\sigma\to0$. And the theorem is about the *optimal* function. A real network gives an estimate.

> [!NOTE]
> **This one formula is the root of diffusion models.** Learn denoisers for a whole ladder of noise levels. Start with pure noise and walk along the scores while $\sigma$ shrinks. P11.9 turns a single denoiser into a sampler, and P11.10 adds the ladder.

#### Contractive autoencoders

Now punish the encoder for reacting:

$$
\Omega(\mathbf h)=\lambda\,\Big\lVert\frac{\partial f(\mathbf x)}{\partial\mathbf x}\Big\rVert_F^2=\lambda\sum_{j,i}\Big(\frac{\partial h_j}{\partial x_i}\Big)^2 .
$$

Two forces pull in opposite directions. The penalty says: *do not react to anything*. The reconstruction says: *react whenever the clean $\mathbf x$ changes*. The compromise is to react only to changes that actually occur in the data. Along the manifold neighbouring examples exist, so the code must tell them apart. Across the manifold there are no examples, so silence is free.

> [!MATH]
> **The cheap formula.** For a sigmoid layer $\mathbf h=\sigma(\mathbf W\mathbf x+\mathbf b)$ the Jacobian has entries $h_j(1-h_j)W_{ji}$. So
>
> $$\lVert\mathbf J\rVert_F^2=\sum_jh_j^2(1-h_j)^2\sum_iW_{ji}^2,$$
>
> which costs no more than a forward pass.
>
> **What the singular values say.** Write $\mathbf J=\mathbf U\boldsymbol\Sigma\mathbf V^\top$. A small step $\mathbf d$ moves the code by $\lVert\mathbf J\mathbf d\rVert$. The penalty is $\sum_i\sigma_i^2$, so each direction pays separately. Directions that the reconstruction does not need are pushed to $\sigma_i\approx0$. The right singular vectors with *large* $\sigma_i$ span the estimated tangent plane. The Manifold Tangent Classifier of P8.3 uses exactly these vectors. $\blacksquare$

DAE and CAE are cousins. For small Gaussian noise, denoising is equivalent to a contractive penalty on the whole *reconstruction* map $g\circ f$. The CAE puts its penalty on the *encoder* only. So: a DAE makes the reconstruction resist finite pushes, a CAE makes the code resist tiny ones.

> [!WARNING]
> A CAE can cheat. Let the encoder multiply by a tiny $\epsilon$ and the decoder divide by it. The Jacobian goes to zero, the reconstruction stays perfect, and nothing has been learned. The usual lock is **tied weights**: the decoder uses $\mathbf W^\top$.

#### Predictive sparse decomposition

Sparse coding gives excellent codes but needs an optimization for every input. A parametric encoder is instant but less exact. **PSD** trains both to agree:

$$
\min_{\mathbf h,f,g}\ \lVert\mathbf x-g(\mathbf h)\rVert^2+\lambda\lVert\mathbf h\rVert_1+\gamma\lVert\mathbf h-f(\mathbf x)\rVert^2 .
$$

During training, $\mathbf h$ is optimized, starting from $f(\mathbf x)$. At test time you use $f(\mathbf x)$ only. It is an early case of **learned approximate inference**: a network that predicts the result of an optimization. The VAE encoder is the same idea with a probability distribution instead of a point.

#### What autoencoders are used for

- **Dimensionality reduction.** Hinton and Salakhutdinov (2006) trained a deep autoencoder with a 30-unit bottleneck. Its reconstruction error was lower than that of PCA with 30 components, and the classes separated more clearly. Murphy shows the same on 804,414 news stories with layers 2000–500–250–125–2, starting from stacked RBMs.
- **Semantic hashing** (Murphy §28.4.3). Force the code to be *binary*. Use it as a memory address. Similar documents then live at the same or neighbouring addresses, and you find them by flipping a few bits: the search time does not depend on the size of the library. A trick makes the code binary: add noise just before the sigmoid during training. The unit must then push its activation far to one side to be heard through the noise, so it saturates near 0 or 1.

> [!MATH]
> **Murphy's numbers.** With 20 bits there are $2^{20}=1{,}048{,}576$ addresses. For 402,207 documents that is $0.38$ documents per address. A ball of Hamming radius 4 contains
> $1+20+190+1140+4845=6196$ addresses, so it returns about $6196\times0.384\approx2400$ candidates, without a single comparison. (Murphy rounds $0.384$ to $0.4$ and gets about 2500.) $\blacksquare$

- **Anomaly detection.** An input far from the manifold is reconstructed badly. This works often, but not always: some strange inputs are easy to copy.

### Step 4 — Algorithmic recipe

**Choosing and training an autoencoder.**

1. Match the output to the data: linear output and squared error for real values; sigmoid and cross-entropy for values in $[0,1]$.
2. Choose the handicap: compression → bottleneck; features → denoising or sparse; tangents → contractive.
3. Tune the handicap (noise level, $\lambda$) by the *use* of the code, not by the reconstruction error. The best reconstruction belongs to the identity map.
4. Go deep on both sides of the code. Batch norm and ReLU made layer-wise pretraining unnecessary here too.

First, the PCA theorem.

```python
# Block 2 — A linear autoencoder finds the PCA subspace, but not the PCA axes
import numpy as np
rng = np.random.default_rng(1)
N, D, k = 1000, 6, 2
Rot = np.linalg.qr(rng.normal(size=(D, D)))[0]
X = (rng.normal(size=(N, D)) * [3, 2, 1, .7, .5, .3]) @ Rot
X = (X - X.mean(0)).T                                     # columns are examples
S = X @ X.T / N
lam, U = np.linalg.eigh(S); lam, U = lam[::-1], U[:, ::-1]

E, G = rng.normal(size=(k, D)) * .1, rng.normal(size=(D, k)) * .1     # encoder, decoder
for t in range(4000):
    R = (G @ E - np.eye(D)) @ S                           # half-gradient of E||GEx - x||^2
    E, G = E - .05 * G.T @ R, G - .05 * R @ E.T
loss = np.trace((np.eye(D) - G @ E) @ S @ (np.eye(D) - G @ E).T)
print("loss of the autoencoder  %.6f" % loss)
print("sum of discarded eigenvalues %.6f" % lam[k:].sum())
print("max |GE - U_k U_k'|      %.1e" % np.abs(G @ E - U[:, :k] @ U[:, :k].T).max())
cos = np.linalg.svd(np.linalg.qr(G)[0].T @ U[:, :k], compute_uv=False)
print("cosines of principal angles", cos.round(6))
print("G'G (would be I for PCA) =", (G.T @ G).round(3).tolist())
```

```text
loss of the autoencoder  1.819680
sum of discarded eigenvalues 1.819680
max |GE - U_k U_k'|      2.1e-10
cosines of principal angles [1. 1.]
G'G (would be I for PCA) = [[1.005, 0.009], [0.009, 1.02]]
```

Plain gradient descent found the global minimum. The loss equals the sum of the discarded eigenvalues, and $\mathbf G\mathbf E$ equals the PCA projection to ten digits. The columns of $\mathbf G$ are not quite orthonormal, just as the theorem allows.

Now the two theorems about nonlinear ones: score, and tangent.

```python
# Block 3 — A denoising autoencoder learns the score; a contractive one learns the tangent
import numpy as np, torch
from torch import nn
torch.manual_seed(0); torch.set_num_threads(1)
K, tau2 = 12, .01                                         # 12 tight Gaussians on a circle
ang = torch.arange(K) * 2 * np.pi / K
C = torch.stack([ang.cos(), ang.sin()], 1)
data = lambda n: C[torch.randint(K, (n,))] + tau2**.5 * torch.randn(n, 2)

def score(x, s2):                                         # exact grad log p_sigma(x)
    v = tau2 + s2
    w = torch.softmax(-((x[:, None] - C)**2).sum(-1) / (2*v), 1)
    return (w @ C - x) / v

for sigma in (.1, .3):
    net = nn.Sequential(nn.Linear(2, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(),
                        nn.Linear(64, 2))
    opt = torch.optim.Adam(net.parameters(), 5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
    for t in range(3000):
        x = data(512); xt = x + sigma * torch.randn_like(x)
        loss = ((net(xt) - x)**2).sum(1).mean()           # predict the CLEAN point
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        xt = data(20000); xt = xt + sigma * torch.randn_like(xt)
        a, b = net(xt) - xt, sigma**2 * score(xt, sigma**2)
        cos = (a*b).sum() / (a.norm() * b.norm()); err = ((a-b)**2).sum() / (b**2).sum()
        print("sigma %.1f: cosine(r(x)-x, score) %.3f, relative squared error %.3f"
              % (sigma, cos, err))

# Contractive autoencoder, tied weights, on a closed curve that winds through 6 dimensions
f = torch.tensor([1., 2., 3.])
def curve(n):                                             # points and their unit tangents
    a = torch.rand(n, 1) * 2 * np.pi
    x = torch.cat([torch.cos(a*f), torch.sin(a*f)], 1)
    T = torch.cat([-f*torch.sin(a*f), f*torch.cos(a*f)], 1)
    return x + .02 * torch.randn(n, 6), T / T.norm(dim=1, keepdim=True)

for lam in (0., .1):
    W = nn.Parameter(.5 * torch.randn(30, 6)); b = nn.Parameter(torch.zeros(30))
    c = nn.Parameter(torch.zeros(6)); opt = torch.optim.Adam([W, b, c], 1e-2)
    for t in range(2500):
        x, _ = curve(256); h = torch.sigmoid(x @ W.T + b)
        frob = (((h * (1-h))**2) @ (W**2).sum(1)).mean()  # ||J||_F^2 for one sigmoid layer
        loss = ((h @ W + c - x)**2).sum(1).mean() + lam * frob
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        x, T = curve(1000); h = torch.sigmoid(x @ W.T + b)
        J = (h * (1-h))[:, :, None] * W                   # one 30 x 6 Jacobian per point
        _, S, Vh = torch.linalg.svd(J, full_matrices=False)
        align = (Vh[:, 0] * T).sum(1).abs().mean()        # top singular vector vs tangent
        mse = ((h @ W + c - x)**2).sum(1).mean()
    print(f"lambda {lam}: reconstruction {mse:.4f}, |cos(top direction, tangent)| "
          f"{align:.2f}")
    print("   mean singular values of J:", S.mean(0).numpy().round(2))
```

```text
sigma 0.1: cosine(r(x)-x, score) 0.856, relative squared error 0.267
sigma 0.3: cosine(r(x)-x, score) 0.999, relative squared error 0.003
lambda 0.0: reconstruction 0.0002, |cos(top direction, tangent)| 0.26
   mean singular values of J: [0.5  0.49 0.48 0.46 0.45 0.41]
lambda 0.1: reconstruction 0.0037, |cos(top direction, tangent)| 0.69
   mean singular values of J: [0.49 0.46 0.43 0.4  0.36 0.32]
```

With $\sigma=0.3$ the network's arrows agree with the exact score almost perfectly: 0.3% squared error, although it never saw a density. With $\sigma=0.1$ the error is 27%. That is not a failure of the theorem but of the estimate: the corrections are now much smaller, and between the twelve narrow bumps the true function has sharper steps. *Small noise gives the score you want, large noise gives the score you can learn.* The noise ladder of diffusion models is the answer to that dilemma.

In the second half, the plain autoencoder reacts to all six directions equally (singular values from 0.50 to 0.41), and its most sensitive direction is unrelated to the curve. With the penalty, the values spread out, and the top direction leans toward the true tangent: cosine 0.69 instead of 0.26. The effect is real but moderate, since one sigmoid layer with tied weights cannot do more on such a curved line.

Finally, compressed sensing (from P11.1) and semantic hashing.

```python
# Block 4 — Compressed sensing, and semantic hashing of digit images
import numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
from sklearn.linear_model import Lasso
rng = np.random.default_rng(0); torch.manual_seed(0); torch.set_num_threads(1)

print("100 unknowns, 5 non-zero. Exact recovery from M random measurements (20 trials):")
for M in (10, 20, 30, 40):
    good = 0
    for _ in range(20):
        z = np.zeros(100); z[rng.choice(100, 5, replace=False)] = rng.choice([-1, 1], 5)
        A = rng.normal(size=(M, 100)) / M**.5
        zhat = Lasso(alpha=1e-4, fit_intercept=False, max_iter=20000).fit(A, A @ z).coef_
        good += np.abs(zhat - z).max() < .1
    print(f"  M = {M}: {good}/20")

X, y = load_digits(return_X_y=True); X = torch.tensor(X / 16, dtype=torch.float32)
perm = rng.permutation(len(X)); tr, te = perm[:1300], perm[1300:]
bits = 12
enc = nn.Sequential(nn.Linear(64, 128), nn.ReLU(), nn.Linear(128, bits))
dec = nn.Sequential(nn.Linear(bits, 128), nn.ReLU(), nn.Linear(128, 64))
opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 2e-3)
T = 3000
for t in range(T):
    x = X[tr[rng.integers(1300, size=128)]]
    a = enc(x) + 4 * t / T * torch.randn(128, bits)       # growing noise BEFORE the sigmoid
    loss = nn.functional.binary_cross_entropy_with_logits(dec(torch.sigmoid(a)), x)
    opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    p = torch.sigmoid(enc(X)).numpy()
print("activations within 0.05 of 0 or 1: %.2f" % np.mean((p < .05) | (p > .95)))
pca = (X - X[tr].mean(0)).numpy(); V = np.linalg.svd(pca[tr], full_matrices=False)[2][:bits]
rand = pca @ rng.normal(size=(64, bits))
print("class purity (chance 0.10) of the training images found within Hamming radius r:")
codes = {"learned": p > .5, "sign of PCA": pca @ V.T > 0, "random": rand > 0}
for name, code in codes.items():
    H = (code[te][:, None] != code[tr][None]).sum(-1); out = []
    for r in (0, 1, 2):
        hit = H <= r
        pure = (hit * (y[te][:, None] == y[tr][None])).sum() / hit.sum()
        out.append("r=%d: %.2f (%.0f found)" % (r, pure, hit.sum(1).mean()))
    print(f"  {name:12s}", "  ".join(out))
```

```text
100 unknowns, 5 non-zero. Exact recovery from M random measurements (20 trials):
  M = 10: 0/20
  M = 20: 7/20
  M = 30: 20/20
  M = 40: 20/20
activations within 0.05 of 0 or 1: 0.90
class purity (chance 0.10) of the training images found within Hamming radius r:
  learned      r=0: 0.98 (5 found)  r=1: 0.91 (24 found)  r=2: 0.74 (64 found)
  sign of PCA  r=0: 0.90 (1 found)  r=1: 0.78 (8 found)  r=2: 0.58 (33 found)
  random       r=0: 0.73 (4 found)  r=1: 0.62 (23 found)  r=2: 0.48 (70 found)
```

Compressed sensing changes abruptly: 20 measurements are mostly not enough, 30 always were. For hashing, 90% of the code units became nearly binary, only because of the noise. Images at the same address are of the same class in 98% of the cases, against 73% for a random projection. The model never saw a label.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow Ch. 14 | Bengio FTML §4.6, §7 | Bishop §12.4.2 | Murphy §28.3–28.4 |
|---|---|---|---|---|
| Linear AE = PCA | stated | stated, with a warning on early stopping | explained, also for nonlinear hidden units | — |
| Sparse | as an approximate ML of a latent model | as a substitute for $Z$ | — | on RBM units |
| Denoising | vector field, score | as a building block for depth | — | — |
| Contractive | singular values, tangents | — | — | — |
| Applications | hashing, retrieval | initialization of deep nets | — | hashing with numbers |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Lower reconstruction error means better features."** With an overcomplete code the error can go to zero while the code is useless. Reconstruction measures copying. The handicap is what creates the learning, and it always *raises* the error.

Check yourself.

> [!CHECKPOINT]
> **Q.** The data are one-dimensional, $x\sim\mathcal N(0,\tau^2)$. What does the optimal denoiser do, and does it agree with the theorem?
> **A.** The conditional mean is $r^*(\tilde x)=\frac{\tau^2}{\tau^2+\sigma^2}\tilde x$: shrink toward the mean. Then $r^*-\tilde x=-\frac{\sigma^2}{\tau^2+\sigma^2}\tilde x$. The noisy density is $\mathcal N(0,\tau^2+\sigma^2)$, with score $-\tilde x/(\tau^2+\sigma^2)$. Times $\sigma^2$: the same.

---
## P11.3 — Energy-Based Models & Boltzmann Machines

### Step 1 — Intuition

Judging is easier than counting. Show me two pictures, and I can tell you at once which one looks more like a real street. Ask me for the *probability* of the first picture, and I am lost. To answer I would have to compare it with every picture that could exist.

An **energy-based model** starts from judging. It assigns to every configuration a number, the energy: low for plausible, high for absurd. Any function will do, even a neural network with a single output. Only afterwards do we turn energies into probabilities, by dividing by a sum over everything. That sum is the price.

Physics has done this since Boltzmann. A cup of coffee does not choose the state of lowest energy; it visits states with probability $e^{-E/T}$. Learning runs the physics backwards: we see which states occur, and look for the energy.

### Step 2 — Visual mental model

```text
 energy                                      what one learning step does
   |   __                    __
   |  /  \      ___         /  \             v  push DOWN at the data      (positive phase)
   | /    \    /   \   __  /    \            ^  push UP at what the model  (negative phase)
   |/      \  /     \_/  \/      \              itself believes in
   |        \/        ^           \__
   |         v        |              ^       done when both places are the same:
   |       data    phantom valley    |       model samples look like the data
   +----------------------------------------> configurations
```

If you only pushed down at the data, the whole landscape would sink, and nothing would be learned: every energy goes to $-\infty$ together. You need the opposite force. And where should you push up? Exactly where the model puts its probability without justification.

### Step 3 — Full development

#### From energy to probability

$$
p(\mathbf x)=\frac{e^{-E(\mathbf x)}}{Z},\qquad Z=\sum_{\mathbf x}e^{-E(\mathbf x)} .
$$

The exponential makes everything positive, so $E$ is free of constraints. It also turns sums of energies into products of probabilities. (For continuous $\mathbf x$ the sum is an integral, and $E$ must grow fast enough to make it finite.) Every distribution without zeros can be written this way (P6.2).

Now add **hidden units** $\mathbf h$, in order to express more than the visible units can say directly. The probability of $\mathbf x$ is a sum over them. We hide that sum in a new function.

> [!KEY]
> **Free energy.**
>
> $$F(\mathbf x)=-\log\sum_{\mathbf h}e^{-E(\mathbf x,\mathbf h)} \qquad\Longrightarrow\qquad p(\mathbf x)=\frac{e^{-F(\mathbf x)}}{Z},\quad Z=\sum_{\mathbf x}e^{-F(\mathbf x)} .$$
>
> The free energy is the energy of $\mathbf x$ after all hidden explanations have been counted. It is a soft minimum over $\mathbf h$: $F(\mathbf x)\le\min_{\mathbf h}E(\mathbf x,\mathbf h)$, because many good explanations are better than one.

The physicist's formula "energy minus entropy" is the same thing.

> [!MATH]
> **Free energy = mean energy − entropy.** Let $p=p(\mathbf h\mid\mathbf x)=e^{-E(\mathbf x,\mathbf h)+F(\mathbf x)}$. Then $\log p=-E+F$. Average over $p$: $-H[p]=-\mathbb E_p[E]+F$, so
>
> $$F(\mathbf x)=\mathbb E_{p(\mathbf h\mid\mathbf x)}[E(\mathbf x,\mathbf h)]-H\big[p(\mathbf h\mid\mathbf x)\big].$$
>
> For any other $q(\mathbf h)$ the right side is *larger*, by exactly $\mathrm{KL}(q\Vert p)$. With a minus sign, this is the ELBO of P6.7. The variational bound is an upper bound on free energy. $\blacksquare$

#### The two phases

Where do the positive and the negative phase come from? From one derivative.

> [!MATH]
> **The gradient of an energy-based model with hidden units.** Start with $-\log p(\mathbf x)=F(\mathbf x)+\log Z$.
>
> *First term.*
>
> $$\nabla_\theta F(\mathbf x)=-\frac{\sum_{\mathbf h}e^{-E(\mathbf x,\mathbf h)}\big(-\nabla_\theta E(\mathbf x,\mathbf h)\big)}{\sum_{\mathbf h}e^{-E(\mathbf x,\mathbf h)}} =\mathbb E_{p(\mathbf h\mid\mathbf x)}\big[\nabla_\theta E(\mathbf x,\mathbf h)\big].$$
>
> *Second term.*
>
> $$\nabla_\theta\log Z=\frac{\sum_{\tilde{\mathbf x}}e^{-F(\tilde{\mathbf x})}\big(-\nabla_\theta F(\tilde{\mathbf x})\big)}{Z} =-\mathbb E_{\tilde{\mathbf x}\sim p}\big[\nabla_\theta F(\tilde{\mathbf x})\big].$$
>
> Together:
>
> $$-\nabla_\theta\log p(\mathbf x)=\underbrace{\nabla_\theta F(\mathbf x)}_{\text{positive phase}}-\underbrace{\mathbb E_{\tilde{\mathbf x}\sim p}\big[\nabla_\theta F(\tilde{\mathbf x})\big]}_{\text{negative phase}} . \qquad\blacksquare$$

Descending this gradient *lowers* the free energy of the data and *raises* it at the model's own samples. The two phases are not a design choice. The first is the numerator of $e^{-F}/Z$, the second is the denominator.

Now the difficulty is in plain sight. The positive phase needs $p(\mathbf h\mid\mathbf x)$, an inference problem. The negative phase needs samples from the model, which are usually obtained with a Markov chain, at *every* step of learning. P11.4 to P11.6 are about making the first cheap and the second bearable.

> [!INTUITION]
> **The dream interpretation.** Awake, the network looks at the world and strengthens what it sees. Asleep, it runs freely, dreams, and *unlearns* its dreams. When the dreams look like the days, the two cancel, and learning stops. This is a metaphor. Whether brains do it is an open question.

#### Products of experts

An energy can be a sum of terms, $E(\mathbf x)=\sum_if_i(\mathbf x)$. The probability is then a product:

$$
p(\mathbf x)\propto\prod_ip_i(\mathbf x)=\prod_ie^{-f_i(\mathbf x)} .
$$

Each $f_i$ is an **expert**. Compare it with a mixture, $p(\mathbf x)=\sum_i\pi_ip_i(\mathbf x)$:

| | Mixture (sum) | Product of experts |
|---|---|---|
| Logic | OR: one friend is enough | AND: every expert has a veto |
| Shape | broader than its components | sharper than its experts |
| Each expert must | model the whole input | check one single constraint |
| Code | local: *which* component? | distributed: *which subset* is satisfied? |
| Normalization | free | the partition function |

> [!MATH]
> **A product of Gaussians is sharper than each factor.** Up to a constant,
>
> $$\prod_i\mathcal N(x;\mu_i,s_i^2)\propto\exp\Big(-\frac12\Big[x^2\sum_i\frac1{s_i^2}-2x\sum_i\frac{\mu_i}{s_i^2}\Big]\Big).$$
>
> So the result is Gaussian: its precision is the **sum** of the precisions, and its mean is the precision-weighted mean. With $s^2=4,4,1$ the precision is $\frac14+\frac14+1=1.5$, and the variance $0.667$ is below the smallest one. A mixture can never do that: its variance is at least the average variance of its components. $\blacksquare$

Murphy has a charming example of the difference (from Hinton). Imagine a hidden unit for "government", one for "mafia" and one for "playboy". Each alone allows many names. Multiply the three, and one name gets nearly all the probability. A mixture of topics can never be more certain than its most certain topic.

#### Hopfield networks: energy as memory

Take units $s_i\in\{-1,+1\}$ and symmetric weights with $W_{ii}=0$, and let

$$
E(\mathbf s)=-\frac12\mathbf s^\top\mathbf W\mathbf s-\mathbf b^\top\mathbf s .
$$

Update one unit at a time to the sign of its input, $s_i\leftarrow\operatorname{sign}(\sum_jW_{ij}s_j+b_i)$.

> [!MATH]
> **The network always comes to rest.** Changing $s_i$ by $\Delta s_i$ changes the energy by $\Delta E=-\Delta s_i\big(\sum_jW_{ij}s_j+b_i\big)$, since $W_{ii}=0$ and $\mathbf W$ is symmetric. The rule moves $s_i$ toward the sign of the bracket, so $\Delta E\le0$. There are finitely many states, so with a fixed rule for ties the network stops. $\blacksquare$

The resting points are the memories. Store patterns with Hebb's rule, $\mathbf W=\frac1n\sum_p\mathbf s^{(p)}\mathbf s^{(p)\top}$ without the diagonal. Start at a damaged pattern, and the dynamics rolls down to the original. This is a memory addressed by *content*, not by location. Its capacity is limited: beyond roughly $0.14\,n$ random patterns, recall collapses. Choosing the weights by maximum likelihood instead of Hebb's rule improves it (Murphy §19.4.2).

#### Boltzmann machines: memory plus noise plus hidden units

Make two changes to the Hopfield network. Let every unit choose *at random*, with probability $\sigma(\text{input})$ for being on. And hide some of the units. For binary units $x_i\in\{0,1\}$,

$$
E(\mathbf x)=-\mathbf x^\top\mathbf U\mathbf x-\mathbf b^\top\mathbf x,\qquad \mathbf x=(\mathbf v,\mathbf h).
$$

Here Goodfellow's $\mathbf U$ is summed over ordered pairs, so with a symmetric $\mathbf U$ each pair counts twice. Bengio uses the same convention, and that is why a factor 2 stands in his conditional (his eq. 29). I will count each pair once, with a symmetric $\mathbf W$ and $E=-\frac12\mathbf x^\top\mathbf W\mathbf x-\mathbf b^\top\mathbf x$. Then

$$
p(x_i=1\mid\mathbf x_{-i})=\sigma\Big(\sum_{j\ne i}W_{ij}x_j+b_i\Big),
$$

the formula of an ordinary artificial neuron, now with dice. And the two phases take a famous form:

$$
\frac{\partial\log p(\mathbf v)}{\partial W_{ij}}=\langle x_ix_j\rangle_{\text{data}}-\langle x_ix_j\rangle_{\text{model}} .
$$

In the first average the visible units are clamped to the data; in the second everything runs freely. The rule is **local**: the connection $(i,j)$ only needs to know how often its own two ends fire together. No error signal travels through the network. That is the appeal for neuroscience (Hebb: *fire together, wire together*, minus the same thing asleep).

Without hidden units, a Boltzmann machine can only match means and pairwise correlations; the log-likelihood is concave (P6.6). With enough hidden units it can approximate any distribution over the visible ones. The price: both averages need MCMC in a fully connected graph. With general connections even $p(\mathbf h\mid\mathbf v)$ is intractable, and training is hopelessly slow.

### Step 4 — Algorithmic recipe

**Building an energy-based model.**

1. Write $E(\mathbf x,\mathbf h)$. Sum energies when *all* constraints must hold.
2. Can you sum out $\mathbf h$ analytically? If yes, work with $F$.
3. Check that $Z$ is finite (always true for finite discrete states).
4. Learn: positive phase on data, negative phase on model samples. Watch the two averages approach each other.

```python
# Block 5 — A Hopfield memory; experts that multiply against experts that add
import numpy as np
rng = np.random.default_rng(0)
n = 200
def recall(P, flips=.2):
    S = rng.choice([-1, 1], size=(P, n))                  # P random patterns
    W = S.T @ S / n; np.fill_diagonal(W, 0)               # Hebb's rule
    s = S[0] * np.where(rng.random(n) < flips, -1, 1)     # damaged copy of pattern 0
    E = lambda s: -.5 * s @ W @ s
    energies = [E(s)]
    for sweep in range(20):
        for i in rng.permutation(n): s[i] = 1 if W[i] @ s >= 0 else -1
        energies.append(E(s))
    return np.mean(s == S[0]), energies
for P in (5, 20, 60):
    frac, en = recall(P)
    mono = bool(np.all(np.diff(en) <= 1e-9))
    print(f"{P:2d} patterns in {n} units: {frac:.3f} bits correct, "
          f"energy {en[0]:.1f} -> {en[-1]:.1f}, never rises: {mono}")

x = np.linspace(-12, 12, 240001); dx = x[1] - x[0]
N = lambda m, v: np.exp(-(x-m)**2 / (2*v)) / np.sqrt(2*np.pi*v)
def stats(p):
    p = p / (p.sum()*dx); m = (p*x).sum()*dx; return m, ((x-m)**2*p).sum()*dx
experts = [(-1, 4.), (1, 4.), (0, 1.)]
print("product: mean %.3f variance %.3f" % stats(np.prod([N(*e) for e in experts], 0)))
print("mixture: mean %.3f variance %.3f" % stats(np.mean([N(*e) for e in experts], 0)))
```

```text
 5 patterns in 200 units: 1.000 bits correct, energy -32.6 -> -98.5, never rises: True
20 patterns in 200 units: 1.000 bits correct, energy -34.2 -> -104.5, never rises: True
60 patterns in 200 units: 0.675 bits correct, energy -41.5 -> -144.4, never rises: True
product: mean 0.000 variance 0.667
mixture: mean -0.000 variance 3.667
```

With 5 or 20 patterns the network repairs 20% damaged bits perfectly. With 60 patterns, far above $0.14\times200=28$, the energy still falls at every step, but it falls into a phantom valley where the patterns have melted together: only two thirds of the bits are right. The last two lines confirm "AND sharpens, OR broadens": variance 0.667 against 3.667.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §16.2, §18.1, §20.1 | Bengio FTML §5 | Murphy §19.4, §27.7 |
|---|---|---|---|
| Two phases | derived from $\nabla\log Z$, hallucinations | derived through free energy | as clamped and unclamped terms |
| Experts | mentioned | **best**: product = distributed, mixture = local | the example with three topics |
| Hopfield | history | history | **best**: memory, energy, comparison of learning rules |
| Local learning | **best**: Hebb, biology | brief | — |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Low energy means high probability."** Only for *comparisons within the same model*. Energies have no sea level. Add 1000 to every energy and nothing changes. You cannot compare the energy of one image under two different models without their $Z$'s.

Check yourself.

> [!CHECKPOINT]
> **Q.** One visible and one hidden binary unit, $E=-2vh$. Compute $F(0)$, $F(1)$ and $p(v=1)$.
> **A.** $F(0)=-\log(1+1)=-0.693$. $F(1)=-\log(1+e^2)=-\log8.389=-2.127$. $Z=2+8.389=10.389$, so $p(v=1)=8.389/10.389=0.807$.

---
## P11.4 — Restricted Boltzmann Machines & Contrastive Divergence

### Step 1 — Intuition

In a general Boltzmann machine everybody talks to everybody, and nobody can say anything definite without waiting for all the others. Now introduce a rule for the meeting. There are two groups. Members of the *same* group are not allowed to talk to each other.

Suddenly everything is easy. If you know what the whole left group says, every member on the right can make up their mind alone, and all at the same time. Then the left group does the same. The meeting becomes ping-pong. That is a **restricted** Boltzmann machine: the restriction is the invention.

### Step 2 — Visual mental model

```text
   hidden   h1    h2    h3        no line inside a layer
             |\  /|\  /|
             | \/ | \/ |          given v: all h_j are independent
             | /\ | /\ |          given h: all v_i are independent
             |/  \|/  \|
   visible  v1    v2    v3

   Gibbs chain:   v0 --> h0 --> v1 --> h1 --> v2 --> ... --> model sample
                  data          |
                                CD-1 stops here, and calls v1 "the model's opinion"
```

And here is the RBM among its relatives. Lines without arrows are undirected.

```mermaid
flowchart TB
    subgraph R["<b>RBM</b><br/>undirected"]
        direction TB
        rh((h)) --- rv((v))
    end
    subgraph M["<b>DBM</b><br/>undirected, deep"]
        direction TB
        m2((h2)) --- m1((h1))
        m1 --- mv((v))
    end
    subgraph B["<b>DBN</b><br/>hybrid"]
        direction TB
        b2((h2)) --- b1((h1))
        b1 --> bv((v))
    end
    subgraph V["<b>VAE</b><br/>directed"]
        direction TB
        vz((z)) -->|"decoder p(x|z)"| vx((x))
        vx -.->|"encoder q(z|x)"| vz
    end
    R ~~~ M
    M ~~~ B
    B ~~~ V

    classDef hid fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef vis fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    class rh,m1,m2,b1,b2,vz hid
    class rv,mv,bv,vx vis
```

| | RBM | DBM | DBN | VAE |
|---|---|---|---|---|
| Edges | undirected | undirected, all layers | top pair undirected, rest downward | directed, downward |
| $p(\mathbf h\mid\mathbf v)$ | exact, one pass | mean-field iteration | intractable, approximated by one upward pass | intractable, approximated by a trained encoder |
| Drawing a sample | long Gibbs chain | long Gibbs chain over all layers | Gibbs in the top pair, then one pass down | one pass down |
| $\log p(\mathbf v)$ | up to $Z$ | bound, up to $Z$ | bound, up to the top $Z$ | lower bound, no $Z$ |

### Step 3 — Full development

#### Exact conditionals

With $E=-\mathbf b^\top\mathbf v-\mathbf c^\top\mathbf h-\mathbf v^\top\mathbf W\mathbf h$ and binary units:

> [!MATH]
> **The posterior factorizes.** Collect everything that contains $\mathbf h$:
>
> $$p(\mathbf h\mid\mathbf v)\propto e^{\mathbf c^\top\mathbf h+\mathbf v^\top\mathbf W\mathbf h}=\prod_je^{h_j(c_j+\mathbf v^\top\mathbf W_{:,j})} .$$
>
> A product of functions of single $h_j$ means independence. Normalize each factor over $h_j\in\{0,1\}$:
>
> $$p(h_j=1\mid\mathbf v)=\frac{e^{c_j+\mathbf v^\top\mathbf W_{:,j}}}{1+e^{c_j+\mathbf v^\top\mathbf W_{:,j}}}=\sigma\big(c_j+\mathbf v^\top\mathbf W_{:,j}\big).$$
>
> By symmetry $p(v_i=1\mid\mathbf h)=\sigma\big(b_i+\mathbf W_{i,:}\mathbf h\big)$. $\blacksquare$

Stop for a moment and compare with sparse coding or a VAE. There, hidden causes *compete* to explain the same input, so the posterior is entangled ("explaining away", P6.1). In an RBM the hidden units are independent *given the data*, exactly. But then they are **not** independent beforehand: the prior $p(\mathbf h)$ is complicated. Directed models put the difficulty into the posterior, RBMs put it into the prior.

#### The exact free energy

> [!MATH]
>
> $$\begin{aligned} F(\mathbf v)&=-\log\sum_{\mathbf h}e^{\mathbf b^\top\mathbf v+\sum_jh_j(c_j+\mathbf v^\top\mathbf W_{:,j})} =-\mathbf b^\top\mathbf v-\log\prod_j\sum_{h_j\in\{0,1\}}e^{h_j(c_j+\mathbf v^\top\mathbf W_{:,j})}\\ &=-\mathbf b^\top\mathbf v-\sum_j\log\Big(1+e^{\,c_j+\mathbf v^\top\mathbf W_{:,j}}\Big) =-\mathbf b^\top\mathbf v-\sum_j\zeta\big(c_j+\mathbf v^\top\mathbf W_{:,j}\big).\qquad\blacksquare \end{aligned}$$

A sum over $2^{n_h}$ terms has become a sum over $n_h$ terms. The free energy is a small neural network with one softplus layer.

Three consequences.

1. **An RBM is a product of experts.** $e^{-F(\mathbf v)}=e^{\mathbf b^\top\mathbf v}\prod_j\big(1+e^{c_j+\mathbf v^\top\mathbf W_{:,j}}\big)$. Each hidden unit is one expert, and it says "I am indifferent" (factor near 1) or "yes, my pattern is here".
2. **An RBM is also an enormous mixture.** $p(\mathbf v)=\sum_{\mathbf h}p(\mathbf h)p(\mathbf v\mid\mathbf h)$ has $2^{n_h}$ components, which share only $O(n_vn_h)$ parameters.
3. **It is a universal approximator** of distributions on binary vectors. Unless the model is already perfect, one more hidden unit can always improve the likelihood (Le Roux and Bengio).

$Z$ itself stays hard. You can sum out one of the layers, so it costs $O\big(\min(n_v2^{n_h},n_h2^{n_v})\big)$: fine for 20 hidden units, hopeless for 500. Our experiments use sizes where the truth is computable.

#### The gradient

Insert the free energy into the two phases of P11.3. Since $\zeta'=\sigma$,

$$
-\frac{\partial F(\mathbf v)}{\partial W_{ij}}=v_i\,\sigma(c_j+\mathbf v^\top\mathbf W_{:,j})=v_i\,p(h_j=1\mid\mathbf v),
$$

and therefore

> [!KEY]
>
> $$\frac{\partial\log p(\mathbf v)}{\partial W_{ij}}=\underbrace{v_i\,p(h_j=1\mid\mathbf v)}_{\text{positive phase: data}}-\underbrace{\mathbb E_{\tilde{\mathbf v}\sim p}\big[\tilde v_i\,p(h_j=1\mid\tilde{\mathbf v})\big]}_{\text{negative phase: model}}$$
>
> For the biases, replace $v_ip(h_j=1\mid\mathbf v)$ by $v_i$ (visible) or by $p(h_j=1\mid\mathbf v)$ (hidden).

The positive phase is now exact and costs one matrix multiplication. Only the negative phase needs a sampler, and there the bipartite graph helps again: **block Gibbs sampling** updates all of $\mathbf h$ at once, then all of $\mathbf v$ at once.

#### Contrastive divergence

A Gibbs chain that starts anywhere needs a long time to reach the model distribution, and you would need it at every update. Hinton's idea (2002): **start the chain at a training example, and run only $k$ steps.** Why should that be sensible? If the model were already good, the data would already be samples from it, and the chain would start in equilibrium. We are not asking "what does the model believe?", but "in which direction does the model drift away from the data?" That drift is what must be corrected.

What exactly is thrown away? Bengio's Theorem 5.1 says it precisely.

> [!MATH]
> **The CD expansion.** Let $\mathbf v_1\to\mathbf v_2\to\cdots$ be the Gibbs chain that starts at the training example $\mathbf v_1$. For every $t$,
>
> $$\frac{\partial\log p(\mathbf v_1)}{\partial\theta}=-\frac{\partial F(\mathbf v_1)}{\partial\theta}+\mathbb E\Big[\frac{\partial F(\mathbf v_t)}{\partial\theta}\Big]+\mathbb E\Big[\frac{\partial\log p(\mathbf v_t)}{\partial\theta}\Big],$$
>
> with the expectations over the chain given $\mathbf v_1$.
>
> **Proof.** From $\log p(\mathbf v)=-F(\mathbf v)-\log Z$ we get, for *any* $\mathbf v$, $\ \partial_\theta\log Z=-\partial_\theta F(\mathbf v)-\partial_\theta\log p(\mathbf v)$. The left side does not depend on $\mathbf v$, so we may average the right side over $\mathbf v_t$. Insert this into $\partial_\theta\log p(\mathbf v_1)=-\partial_\theta F(\mathbf v_1)-\partial_\theta\log Z$.
>
> **The last term vanishes as $t\to\infty$**, because $\mathbf v_t$ becomes a model sample and $\sum_{\mathbf v}p(\mathbf v)\,\partial_\theta\log p(\mathbf v)=\partial_\theta\sum_{\mathbf v}p(\mathbf v)=0$. $\blacksquare$

The first two terms with $t=k+1$ are **CD$_k$**. The third is its bias. Truncate even *earlier*, before one full step is done, and use a mean-field value for $\mathbf h$: Bengio shows that you get approximately the gradient of the *reconstruction error* of an autoencoder. So the autoencoder, CD$_1$, CD$_k$ and maximum likelihood are points on one line.

**Why CD$_1$ works locally.** One step moves the chain from the data to a nearby reconstruction $\mathbf v'$. The update lowers $F$ at the data and raises it at $\mathbf v'$. So it corrects the *slope* of the energy around each training example until the model has no wish to leave.

**When it fails.** CD never visits what is far from the data. Suppose the model has a deep valley where there are no data: a **spurious mode**. A chain that starts at a training example does not get there in $k$ steps, so nothing ever fills the valley. Learning looks fine, reconstructions look fine, and a long chain produces garbage. Three more facts complete the picture:

- The expected CD$_k$ update is not the gradient of any function (Sutskever and Tieleman).
- Its variance is low, because the chain is short and starts at the example. That makes training stable.
- The bias grows with the weights: large weights mean deep valleys and slow mixing.

#### Persistent contrastive divergence

**PCD**, also called *stochastic maximum likelihood* (SML), changes one line. Do not restart the chain at the data. Keep a set of "fantasy particles", and continue each of them from where the last update left it.

Why is that allowed? The model changes only a little per update, so particles that were samples from the old model are almost samples from the new one; a few steps repair the difference. The particles wander far from the data, and find spurious valleys.

There is a beautiful side effect. The negative phase raises the energy *exactly where the particles sit*. So it pushes them out of their own valley, and they mix faster than an ordinary Gibbs chain at fixed parameters. *Fast PCD* exploits this on purpose, with a second set of rapidly changing, rapidly decaying weights.

The condition is a small learning rate. If the model runs faster than the particles can follow, their opinion is out of date. For the same reason, never judge a model by its training particles: they show many modes *because* they were being pushed. Start fresh chains.

| | CD$_k$ | PCD / SML |
|---|---|---|
| Chain starts at | a training example, every time | its own last state |
| Bias | large when mixing is slow; never sees distant modes | small if the learning rate is small |
| Variance | low | higher |
| Good for | quick features, pretraining | a good density model |

### Step 4 — Algorithmic recipe

**One update of a binary RBM, mini-batch $\mathbf V$ (rows are examples here).**

1. *Up:* $\mathbf P=\sigma(\mathbf V\mathbf W+\mathbf c)$. Positive statistics: $\frac1m\mathbf V^\top\mathbf P$.
2. *Choose the start:* CD takes $\mathbf V$, PCD takes the stored particles.
3. *Repeat $k$ times:* **sample** binary $\mathbf h$; sample $\mathbf v$.
4. *Up once more:* use the probabilities $\mathbf Q$, not samples, to reduce noise.
5. $\mathbf W\leftarrow\mathbf W+\alpha\big(\frac1m\mathbf V^\top\mathbf P-\frac1{m'}\mathbf V'^\top\mathbf Q\big)$, and the biases likewise.
6. Monitor the *gap* in free energy between training and validation data (there $Z$ cancels), not only the reconstruction error.

> [!WARNING]
> In step 3 do not replace the binary $\mathbf h$ by its probabilities. Probabilities are real numbers and can carry far more information than one bit per unit. The code would no longer be the bottleneck that the model assumes.

Check all formulas on a machine with $2^{10}$ joint states, and measure the CD bias exactly, without any sampling:

```python
# Block 6 — Every RBM formula checked by enumeration; the exact bias of CD-k
import numpy as np
from itertools import product
rng = np.random.default_rng(0)
sig = lambda z: 1 / (1 + np.exp(-z))
nv, nh = 6, 4
V = np.array(list(product((0, 1), repeat=nv)), float)     # 64 x 6: every visible state
H = np.array(list(product((0, 1), repeat=nh)), float)     # 16 x 4: every hidden state

def free_energy(V, W, b, c): return -V @ b - np.logaddexp(0, V @ W + c).sum(1)
def model(W, b, c):
    f = -free_energy(V, W, b, c); logZ = np.logaddexp.reduce(f)
    return np.exp(f - logZ), logZ
W, b, c = rng.normal(size=(nv, nh)), rng.normal(size=nv), rng.normal(size=nh)

brute = -np.logaddexp.reduce(V @ b[:, None] + (H @ c)[None] + V @ W @ H.T, axis=1)
print("free energy: formula against the sum over 16 hidden states: %.1e"
      % np.abs(brute - free_energy(V, W, b, c)).max())
post = np.exp(V @ b[:, None] + (H @ c)[None] + V @ W @ H.T)
post /= post.sum(1, keepdims=True)
p1 = sig(V @ W + c)                                       # p(h_j = 1 | v)
fact = np.prod(np.where(H[None] == 1, p1[:, None], 1 - p1[:, None]), axis=2)
print("p(h|v) factorizes: %.1e" % np.abs(post - fact).max())

p, _ = model(W, b, c); v0 = V[37]                         # one training example
stat = lambda q: np.einsum("s,si,sj->ij", q, V, p1)       # E_q[v p(h|v)']
exact = np.outer(v0, p1[37]) - stat(p)
num = np.zeros_like(W)
for i, j in np.ndindex(W.shape):
    for s in (1, -1):
        Wp = W.copy(); Wp[i, j] += s*1e-5
        num[i, j] += s*np.log(model(Wp, b, c)[0][37]) / 2e-5
print("gradient: positive minus negative phase, against differences: %.1e"
      % np.abs(num - exact).max())

print("\nExpected CD-k update against the true gradient, averaged over 20 random RBMs")
print("weights    k=1          k=5          k=25   (relative error, cosine)")
for scale in (.5, 2., 4.):
    rows = []
    for rep in range(20):
        W = scale * rng.normal(size=(nv, nh)); b = -W.sum(1)/2; c = -W.sum(0)/2
        p, _ = model(W, b, c); p1 = sig(V @ W + c)
        PH = np.prod(np.where(H[None] == 1, p1[:, None], 1 - p1[:, None]), axis=2)
        q1 = sig(H @ W.T + b)
        PV = np.prod(np.where(V[None] == 1, q1[:, None], 1 - q1[:, None]), axis=2)
        T = PH @ PV                                       # one Gibbs step v -> h -> v'
        d = np.zeros(64); d[rng.choice(64, 5, replace=False)] = .2        # five data points
        true = stat(d) - stat(p); r = []
        for k in (1, 5, 25):
            cd = stat(d) - stat(d @ np.linalg.matrix_power(T, k))
            r += [np.linalg.norm(cd-true) / np.linalg.norm(true),
                  (cd*true).sum() / np.linalg.norm(cd) / np.linalg.norm(true)]
        rows.append(r)
    m = np.mean(rows, 0)
    print(f"{scale:5.1f}   " + "   ".join(f"{m[2*i]:.3f} {m[2*i+1]:.3f}" for i in range(3)))
```

```text
free energy: formula against the sum over 16 hidden states: 1.8e-15
p(h|v) factorizes: 2.2e-16
gradient: positive minus negative phase, against differences: 3.4e-10

Expected CD-k update against the true gradient, averaged over 20 random RBMs
weights    k=1          k=5          k=25   (relative error, cosine)
  0.5   0.082 0.998   0.000 1.000   0.000 1.000
  2.0   0.475 0.891   0.245 0.971   0.059 0.993
  4.0   0.639 0.774   0.404 0.905   0.268 0.947
```

Free energy, factorization and gradient are right to rounding error. The table is the message. With small weights, one single Gibbs step gives practically the true gradient. With large weights, CD$_1$ is off by 64%, and even 25 steps leave 27%. Yet the cosine remains high (0.77 or better): *the length is wrong, the direction is mostly right.* That is why CD trains, and why it does not converge to the maximum likelihood solution.

Next, the likelihoods themselves. The data are the 14 "bars and stripes" images on a $3\times3$ grid, where nothing needs to be estimated.

```python
# Block 7 — Bars and stripes: exact likelihood after exact, CD-1, CD-10 and PCD-1 learning
import numpy as np
from itertools import product
from scipy.special import expit as sig
V = np.array(list(product((0, 1), repeat=9)), float)      # all 512 images of 3 x 3 pixels
half = list(product((0, 1), repeat=3))
D = np.array(sorted({tuple(np.repeat(b, 3)) for b in half}
                    | {tuple(np.tile(b, 3)) for b in half}), float)
print(len(D), "patterns; best possible mean log-likelihood -ln 14 = %.3f" % -np.log(len(D)))

class RBM:
    def __init__(s, nh, seed):
        s.r = np.random.default_rng(seed)
        s.t = [.05*s.r.normal(size=(9, nh)), np.zeros(9), np.zeros(nh)]
        s.chains = s.r.integers(0, 2, (100, 9)).astype(float)
    def up(s, v): return sig(v @ s.t[0] + s.t[2])
    def down(s, h): return sig(h @ s.t[0].T + s.t[1])
    def logp(s, X):                                       # exact: normalize over 512 images
        f = lambda v: v @ s.t[1] + np.logaddexp(0, v @ s.t[0] + s.t[2]).sum(1)
        return f(X) - np.logaddexp.reduce(f(V))
    def gibbs(s, v, k):
        for _ in range(k):
            h = s.r.random((len(v), len(s.t[2]))) < s.up(v)
            v = (s.r.random(v.shape) < s.down(h)).astype(float)
        return v

def train(kind, X, m, steps, lr):
    for t in range(steps):
        w = np.full(100, .01)                             # weights of the negative samples
        if kind == "exact": neg, w = V, np.exp(m.logp(V))
        elif kind == "PCD-1": neg = m.chains = m.gibbs(m.chains, 1)     # chains go on
        else: neg = m.gibbs(X[m.r.integers(len(X), size=100)], int(kind[3:]))  # restart
        P, Q = m.up(X), m.up(neg)
        g = X.T @ P/len(X) - (neg.T*w) @ Q, X.mean(0) - w @ neg, P.mean(0) - w @ Q
        for a, d in zip(m.t, g): a += lr*(1 - t/steps) * d
    return m

print("mean log-likelihood after 5000 updates, 3 seeds, 12 hidden units")
for kind in ("exact", "CD-1", "CD-10", "PCD-1"):
    r = [train(kind, D, RBM(12, s), 5000, .2).logp(D).mean() for s in range(3)]
    print(f"  {kind:6s}", np.round(r, 3))

# A spurious mode: the model believes in A and in B, the data now contain only A
A = np.array([[1, 1, 1, 1, 0, 0, 0, 0, 0]], float); B = 1 - A
print("model mass on the far pattern B, before and after 200, 400, 600 updates on A only")
for kind in ("exact", "CD-1", "PCD-1"):
    m = train("exact", np.vstack([A, B]), RBM(4, 0), 2000, .1)
    m.chains = m.gibbs(np.repeat(np.vstack([A, B]), 50, 0), 1)        # chains in both modes
    line = [np.exp(m.logp(B))[0]]
    for _ in range(3): line.append(np.exp(train(kind, A, m, 200, .05).logp(B))[0])
    print(f"  {kind:6s}", np.round(line, 3), " p(A) = %.3f" % np.exp(m.logp(A))[0])
```

```text
14 patterns; best possible mean log-likelihood -ln 14 = -2.639
mean log-likelihood after 5000 updates, 3 seeds, 12 hidden units
  exact  [-2.714 -2.716 -2.721]
  CD-1   [-3.187 -3.011 -3.167]
  CD-10  [-2.732 -2.746 -2.729]
  PCD-1  [-2.891 -2.762 -2.837]
model mass on the far pattern B, before and after 200, 400, 600 updates on A only
  exact  [0.45  0.004 0.002 0.001]  p(A) = 0.955
  CD-1   [0.45  0.304 0.197 0.125]  p(A) = 0.812
  PCD-1  [0.45 0.   0.   0.  ]  p(A) = 0.983
```

Three lessons. First, the ranking: exact learning nearly reaches the optimum, CD$_{10}$ is close behind, PCD$_1$ is third, and CD$_1$ is clearly worst, although PCD$_1$ costs the same per update. Second, more Gibbs steps help a lot. On this tiny problem, CD$_{10}$ beats PCD$_1$; do not repeat "PCD is always better than CD" without looking.

Third, the spurious mode. The model starts with 45% of its mass on the pattern $B$, the negative of $A$, while the data now contain only $A$. Exact learning empties the valley at once, and so does PCD, whose particles sit in it. CD$_1$ needs three times as many updates and still leaves 12.5%, because the chains start at $A$ and rarely see $B$.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §18.2, §20.2 | Bengio FTML §5.3–5.4 | Murphy §27.7 |
|---|---|---|---|
| Derivations | conditionals, gradient | **best**: free energy and the exact CD expansion | conditionals and algorithms, with misprints (see the end of this Part) |
| CD | bias, spurious modes | bias as a vanishing term, link to autoencoders | recipe, with warnings on sampling |
| PCD | **best**: mixing, learning rate, FPCD | brief | recipe |
| Uses | building block | building block | Netflix, documents, language |

Murphy's table of RBM *types* is worth remembering: change the visible units (binary, categorical, Gaussian, counts), keep the logic. For word counts, the **replicated softmax** shares one softmax over all $L$ words of a document and multiplies the hidden bias by $L$. As a product of experts it models documents with a lower perplexity than the topic mixture LDA.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"The reconstruction error goes down, so the model improves."** Reconstruction error is not what CD minimizes, and not the likelihood either. It also falls when the weights grow and the chain stops moving: a chain that never leaves the data has perfect reconstructions, and may be a terrible model.

Check yourself.

> [!CHECKPOINT]
> **Q (exit test).** Write the gradient of the RBM log-likelihood with respect to $W_{ij}$ as two phases. Which one does CD approximate, how, and what is neglected?
> **A.** $\partial_{W_{ij}}\log p(\mathbf v)=v_ip(h_j=1\mid\mathbf v)-\mathbb E_{\tilde{\mathbf v}\sim p}[\tilde v_ip(h_j=1\mid\tilde{\mathbf v})]$. The first is exact. CD$_k$ replaces the model expectation by one sample after $k$ Gibbs steps from the training example. Neglected is $\mathbb E[\partial_\theta\log p(\mathbf v_{k+1})]$, which goes to zero as $k\to\infty$ and is large when the chain mixes slowly or when the model has modes far from the data.

---
## P11.5 — Confronting the Partition Function

### Step 1 — Intuition

You want to know which share of the world's wealth is yours. You can count your own coins. But the *share* needs the total, and nobody can count that.

There are five honest ways out. Estimate the total by a survey (Monte Carlo). Compare only yourself with your neighbours, so that the total cancels (pseudolikelihood). Ask not how much, but in which direction it increases (score matching). Mix your coins with coins of known origin, and train a detective to separate them (noise contrastive estimation). Or build a staircase from a country whose total you know to the one you care about (annealed importance sampling).

### Step 2 — Visual mental model

```text
                        log p(x) = log p~(x) - log Z          Z depends on theta!
                                          |
        +-----------------+---------------+---------------+--------------------+
        |                 |               |               |                    |
   follow grad log Z   ratios where   derivative in x  Z becomes a       only for the final
   with samples        Z cancels      d log Z/dx = 0   parameter         report
        |                 |               |               |                    |
   CD, PCD          pseudolikelihood  score matching      NCE               AIS, bridge
                    ratio matching    denoising SM                          sampling
```

### Step 3 — Full development

#### The problem in one line

For a model $p(\mathbf x)=\tilde p(\mathbf x;\theta)/Z(\theta)$ we found in P11.3

$$
-\nabla_\theta\log p(\mathbf x)=\nabla_\theta F(\mathbf x)-\mathbb E_{\tilde{\mathbf x}\sim p}\big[\nabla_\theta F(\tilde{\mathbf x})\big],
\qquad F=-\log\tilde p .
$$

You may not simply drop $Z$. If you maximize $\tilde p$ alone, the best you can do is to raise it everywhere. The negative phase is what forces probability to be a limited resource. CD and PCD estimate this term. The next three methods change the *objective*, so that the term never appears.

#### Pseudolikelihood

Conditional probabilities are ratios, and in ratios $Z$ cancels. For binary $\mathbf x$, let $\mathbf x^{(i)}$ denote $\mathbf x$ with bit $i$ flipped:

$$
p(x_i\mid\mathbf x_{-i})=\frac{\tilde p(\mathbf x)}{\tilde p(\mathbf x)+\tilde p(\mathbf x^{(i)})} .
$$

The **pseudo-log-likelihood** (P6.6) is $\sum_i\log p(x_i\mid\mathbf x_{-i})$. It needs $n$ extra evaluations of $\tilde p$ instead of $2^n$. With infinite data, and if the model family contains the truth, its maximum is the truth: it is *consistent*. For a fully visible Boltzmann machine it is just $n$ logistic regressions, one per unit.

Its weakness follows from its form. Each term asks for *one* missing coordinate given *all* others. It teaches the model to fill small gaps. It does not teach it to generate from nothing, nor to weigh two distant modes against each other. The **generalized** version groups variables that belong together, for example a block of pixels.

#### Score matching

For continuous $\mathbf x$, differentiate with respect to the data. The **score** of the model is

$$
\boldsymbol\psi(\mathbf x)=\nabla_{\mathbf x}\log p(\mathbf x;\theta)=\nabla_{\mathbf x}\log\tilde p(\mathbf x;\theta)-\underbrace{\nabla_{\mathbf x}\log Z(\theta)}_{=\,\mathbf 0}.
$$

If two smooth positive densities have the same score everywhere, they differ by a factor; since both integrate to one, they are equal. So let us minimize the distance of the scores. But we do not know the score of the data distribution! Hyvärinen's trick is one integration by parts.

> [!MATH]
> **Score matching.** Minimize $J(\theta)=\frac12\mathbb E_{p_{\text{data}}}\lVert\boldsymbol\psi(\mathbf x)-\nabla_{\mathbf x}\log p_{\text{data}}(\mathbf x)\rVert^2$. Expand the square:
>
> $$J=\mathbb E\Big[\frac12\lVert\boldsymbol\psi\rVert^2\Big]-\mathbb E\big[\boldsymbol\psi^\top\nabla\log p_{\text{data}}\big]+\text{const}.$$
>
> In the middle term use $p_{\text{data}}\nabla\log p_{\text{data}}=\nabla p_{\text{data}}$, and integrate by parts in each coordinate:
>
> $$\int\psi_i(\mathbf x)\,\frac{\partial p_{\text{data}}}{\partial x_i}\,d\mathbf x =\underbrace{\big[\psi_i\,p_{\text{data}}\big]_{-\infty}^{\infty}}_{\to\,0}-\int p_{\text{data}}(\mathbf x)\,\frac{\partial\psi_i}{\partial x_i}\,d\mathbf x .$$
>
> The boundary term vanishes if $\boldsymbol\psi\,p_{\text{data}}$ goes to zero far away. Hence
>
> $$J(\theta)=\mathbb E_{p_{\text{data}}}\Big[\sum_i\Big(\frac{\partial^2\log\tilde p(\mathbf x)}{\partial x_i^2}+\frac12\Big(\frac{\partial\log\tilde p(\mathbf x)}{\partial x_i}\Big)^2\Big)\Big]+\text{const}. \qquad\blacksquare$$

This is an average over the training set of things we can compute. Read it: the second term wants the training points to be *stationary* (slope zero), the first wants them to be *maxima* (negative curvature). There is no $Z$ and no sampling.

The price is the sum of second derivatives, the **trace of the Hessian** of $\log\tilde p$. For a deep network in $D$ dimensions this costs about $D$ backward passes. Also, the method needs derivatives in $\mathbf x$, so it does not apply to discrete data. (*Ratio matching* is the variant for binary data, based on bit flips.)

> [!MATH]
> **Worked example: a Gaussian.** Let $\log\tilde p=-\frac{\lambda}2(x-\mu)^2$. Then $\psi=-\lambda(x-\mu)$, $\psi'=-\lambda$, and $J=-\lambda+\frac{\lambda^2}2\mathbb E(x-\mu)^2$. Setting $\partial_\mu J=0$ gives $\mu=\bar x$. Setting $\partial_\lambda J=0$ gives $1/\lambda=\mathbb E(x-\bar x)^2$. These are the maximum likelihood estimates, and we never needed $\sqrt{2\pi/\lambda}$. $\blacksquare$

**Denoising score matching** removes the Hessian. Blur the data with noise $q_\sigma(\tilde{\mathbf x}\mid\mathbf x)$, and match the score of the *blurred* data. Vincent (2011) showed that, up to a constant,

$$
\frac12\,\mathbb E_{q_\sigma(\tilde{\mathbf x})}\lVert\boldsymbol\psi(\tilde{\mathbf x})-\nabla\log q_\sigma(\tilde{\mathbf x})\rVert^2
=\frac12\,\mathbb E_{\mathbf x,\tilde{\mathbf x}}\Big\lVert\boldsymbol\psi(\tilde{\mathbf x})-\frac{\mathbf x-\tilde{\mathbf x}}{\sigma^2}\Big\rVert^2+\text{const}.
$$

> [!MATH]
> **Proof.** Expand both squares. The terms $\frac12\mathbb E\lVert\boldsymbol\psi\rVert^2$ agree. In the cross term,
>
> $$\mathbb E_{q_\sigma(\tilde{\mathbf x})}\big[\boldsymbol\psi^\top\nabla\log q_\sigma\big]=\int\boldsymbol\psi^\top\nabla q_\sigma(\tilde{\mathbf x})\,d\tilde{\mathbf x} =\int\!\!\int\boldsymbol\psi^\top p_{\text{data}}(\mathbf x)\,q_\sigma(\tilde{\mathbf x}\mid\mathbf x)\,\nabla\log q_\sigma(\tilde{\mathbf x}\mid\mathbf x)\,d\mathbf x\,d\tilde{\mathbf x},$$
>
> and for Gaussian noise $\nabla_{\tilde{\mathbf x}}\log q_\sigma(\tilde{\mathbf x}\mid\mathbf x)=(\mathbf x-\tilde{\mathbf x})/\sigma^2$. The remaining terms contain no $\theta$. $\blacksquare$

Now write $\boldsymbol\psi(\tilde{\mathbf x})=(\mathbf r(\tilde{\mathbf x})-\tilde{\mathbf x})/\sigma^2$. The objective becomes $\frac{1}{2\sigma^4}\mathbb E\lVert\mathbf r(\tilde{\mathbf x})-\mathbf x\rVert^2$: **the denoising autoencoder**. Two doors, one room. In P11.2 we started with an autoencoder and found a score; here we started with a score and found an autoencoder.

#### Noise contrastive estimation

Treat $c=-\log Z$ as one more parameter: $\log p_m(\mathbf x)=\log\tilde p(\mathbf x;\theta)+c$. Maximum likelihood cannot do this, since it would send $c\to\infty$. But a *classification* problem can.

Mix data with an equal number of samples from a known noise distribution $p_n$, and let the label be $y=1$ for data. By Bayes' rule with equal priors,

$$
p(y=1\mid\mathbf x)=\frac{p_m(\mathbf x)}{p_m(\mathbf x)+p_n(\mathbf x)}=\sigma\big(\log p_m(\mathbf x)-\log p_n(\mathbf x)\big).
$$

Train that logistic regression over $(\theta,c)$. The optimal classifier needs the *true* ratio $p_{\text{data}}/p_n$. So the optimal $p_m$ is $p_{\text{data}}$ itself, with the right constant. The normalization is learned, because a wrong $c$ would misclassify.

NCE works well when there are few variables that take many values, such as the next word given the context (P10.5). It works badly when the noise is too easy to spot: then the classifier wins by one crude feature, and learns nothing about fine structure. So the noise should resemble the data. *Self-contrastive estimation* uses a copy of the current model as noise, and its expected gradient is the maximum likelihood gradient. And if you replace the fixed noise by a **trained generator**, and the energy by a free classifier, you have arrived at a GAN (P11.8).

#### Annealed importance sampling for $\log Z$

For learning, $Z$ can be avoided. For *comparing* two models on test data it cannot. Simple importance sampling with a proposal $p_0$ with known $Z_0$ says

$$
\frac{Z_1}{Z_0}=\mathbb E_{p_0}\Big[\frac{\tilde p_1(\mathbf x)}{\tilde p_0(\mathbf x)}\Big].
$$

It is unbiased, and useless if $p_0$ and $p_1$ hardly overlap: the average is ruled by events you never see. **AIS** (derived in P6.10) puts a staircase between them, $\tilde p_{t}$ for $0=t_0\lt\dots\lt t_K=1$, moves a set of particles along with a Markov chain, and multiplies the small ratios:

$$
\log w=\sum_{k=0}^{K-1}\Big[\log\tilde p_{t_{k+1}}(\mathbf x_k)-\log\tilde p_{t_k}(\mathbf x_k)\Big],\qquad\hat Z_1=Z_0\cdot\frac1M\sum_m w^{(m)} .
$$

For an RBM a natural path multiplies $\mathbf W$ and $\mathbf c$ by $t$. At $t=0$ all units are independent and $Z_0=2^{n_h}\prod_i(1+e^{b_i})$.

> [!WARNING]
> $\hat Z$ is unbiased, but $\log\hat Z$ is not. By Jensen, $\mathbb E[\log\hat Z]\le\log Z$. A bad AIS run usually **underestimates** $Z$, and so **overestimates** the log-likelihood of your model. The error flatters you. Always show a second run with more steps.

**Bridge sampling** improves the plain ratio when the two distributions are moderately close: it uses samples from *both*, and a bridge $p_*\propto\tilde p_0\tilde p_1/(r\tilde p_0+\tilde p_1)$ with $r\approx Z_1/Z_0$, found by iteration.

#### What fits with hidden units?

If $\log\tilde p(\mathbf v)$ itself is intractable, as in a DBM, you have only a lower bound on it. Methods that need $\nabla\log\tilde p$ in the positive phase can use the bound: SML and CD (in the form of an upper bound on the energy). Methods that need the *value* or the *$\mathbf x$-derivatives* of $\log\tilde p$ do not fit: score matching, ratio matching and NCE. In NCE, for instance, a lower bound inside a sigmoid with both signs is a bound on nothing.

### Step 4 — Algorithmic recipe

| Situation | Use |
|---|---|
| RBM or deep Boltzmann machine | PCD; CD for a quick start |
| Fully visible, discrete | pseudolikelihood |
| Continuous, smooth energy | denoising score matching |
| Huge softmax, conditional | NCE or negative sampling |
| Reporting test log-likelihood | AIS, with increasing numbers of steps |

```python
# Block 8 — One unnormalized model, four ways to learn it without knowing Z
import numpy as np
from itertools import product
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
rng = np.random.default_rng(1)
# Model: log p~(x) = a x^2 + b x^4, a double well; Z(a, b) has no closed form
grid = np.linspace(-6, 6, 24001); dx = grid[1] - grid[0]
logZ = lambda t: np.logaddexp.reduce(t[0]*grid**2 + t[1]*grid**4) + np.log(dx)
true = np.array([2., -1.])
pg = np.exp(true[0]*grid**2 + true[1]*grid**4 - logZ(true)) * dx
x = rng.choice(grid, size=20000, p=pg/pg.sum())
nll = lambda t: -(t[0]*(x**2).mean() + t[1]*(x**4).mean()) + logZ(t)
ml = minimize(nll, [0., -.5], method="Nelder-Mead").x
# Score matching: score = 2ax + 4bx^3 is linear in (a, b), so the optimum is a linear system
F = np.stack([2*x, 4*x**3]); dF = np.stack([0*x + 2, 12*x**2])
sm = np.linalg.solve(F @ F.T / len(x), -dF.mean(1))
# NCE: logistic regression, data against noise N(0, 1.5^2); the learned bias c is -ln Z
s = 1.5; xn = s * rng.normal(size=len(x))
allx = np.r_[x, xn]; y = np.r_[0*x + 1, 0*xn]
lpn = -allx**2/(2*s*s) - np.log(s*np.sqrt(2*np.pi))
def nce(t):
    g = t[0]*allx**2 + t[1]*allx**4 + t[2] - lpn          # logit = ln p_model - ln p_n
    r = expit(g) - y
    grad = [np.mean(r*allx**2), np.mean(r*allx**4), r.mean()]
    return np.mean(np.logaddexp(0, g) - y*g), np.array(grad)
nc = minimize(nce, [0., -.5, 0.], jac=True, method="BFGS").x
print("true              a = 2.000  b = -1.000  ln Z = %.3f" % logZ(true))
for name, t in (("max. likelihood", ml), ("score matching", sm)):
    print(f"{name:16s}  a = {t[0]:.3f}  b = {t[1]:.3f}  (ln Z not needed for the fit)")
print(f"noise-contrastive a = {nc[0]:.3f}  b = {nc[1]:.3f}  ln Z = {-nc[2]:.3f} (learned)")

# Pseudolikelihood for a fully visible Boltzmann machine with 8 units
n = 8; S = np.array(list(product((0, 1), repeat=n)), float)
U = np.triu(rng.normal(size=(n, n)), 1); U = U + U.T; b = -U.sum(1)/2
f = .5*((S @ U) * S).sum(1) + S @ b; p = np.exp(f - np.logaddexp.reduce(f))
for m in (1000, 10000, 100000):
    X = S[rng.choice(256, size=m, p=p)]; Up = np.zeros((n, n))
    for i in range(n):                                    # each unit from all the others
        o = [j for j in range(n) if j != i]
        Up[i, o] = LogisticRegression(C=1e6, max_iter=500).fit(X[:, o], X[:, i]).coef_[0]
    err = np.sqrt(np.mean(((Up+Up.T)/2 - U)[np.triu_indices(n, 1)]**2))
    print(f"pseudolikelihood, {m:6d} examples: rms error of the weights {err:.3f}")
```

```text
true              a = 2.000  b = -1.000  ln Z = 1.680
max. likelihood   a = 2.044  b = -1.017  (ln Z not needed for the fit)
score matching    a = 2.069  b = -1.026  (ln Z not needed for the fit)
noise-contrastive a = 2.104  b = -1.036  ln Z = 1.726 (learned)
pseudolikelihood,   1000 examples: rms error of the weights 0.148
pseudolikelihood,  10000 examples: rms error of the weights 0.058
pseudolikelihood, 100000 examples: rms error of the weights 0.017
```

The model is a double well, $\tilde p(x)=e^{2x^2-x^4}$, whose $Z$ has no elementary formula. Score matching needs only a $2\times2$ linear system, and is close to maximum likelihood. It is not identical, and it pays a little: over twelve repeated data sets the standard deviation of $\hat a$ was 0.044, against 0.031 for maximum likelihood. NCE recovers the parameters *and* $\log Z=1.73$ (true: 1.68), a number that nobody ever told it. The pseudolikelihood column shows consistency: a hundred times more data, about nine times less error.

Now AIS, on an RBM with $2^{42}$ joint states and a $Z$ that we can still compute by summing over the 12 hidden units.

```python
# Block 9 — Annealed importance sampling: ln Z of an RBM against the exact answer
import numpy as np
from itertools import product
rng = np.random.default_rng(3)
sig = lambda z: 1 / (1 + np.exp(-z)); lse = np.logaddexp.reduce
nv, nh, M = 30, 12, 500                                   # 2^42 joint states, 500 chains
W = 1.2*rng.normal(size=(nv, nh)); b = -W.sum(1)/2; c = -W.sum(0)/2
H = np.array(list(product((0, 1), repeat=nh)), float)     # sum out v, enumerate h
exact = lse(H @ c + np.logaddexp(0, H @ W.T + b).sum(1))
print("exact ln Z = %.3f" % exact)
# t is the inverse temperature of W and c; at t = 0 all units are independent
minusF = lambda v, t: v @ b + np.logaddexp(0, t*(v @ W + c)).sum(1)
logZ0 = np.logaddexp(0, b).sum() + nh*np.log(2)
for K in (1, 10, 100, 1000):
    v = (rng.random((M, nv)) < sig(b)).astype(float); logw = np.zeros(M)
    ts = np.linspace(0, 1, K+1)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        logw += minusF(v, t1) - minusF(v, t0)             # weight first, then move
        h = rng.random((M, nh)) < sig(t1*(v @ W + c))
        v = (rng.random((M, nv)) < sig(t1*(h @ W.T) + b)).astype(float)
    ess = np.exp(2*lse(logw) - lse(2*logw))
    est = logZ0 + lse(logw) - np.log(M)
    print(f"K = {K:4d}: ln Z = {est:.3f}, effective chains {ess:5.1f} of {M}")
```

```text
exact ln Z = 41.638
K =    1: ln Z = 37.437, effective chains   4.0 of 500
K =   10: ln Z = 41.309, effective chains   8.9 of 500
K =  100: ln Z = 41.599, effective chains 175.8 of 500
K = 1000: ln Z = 41.655, effective chains 430.0 of 500
```

With one step (plain importance sampling), $\log Z$ is too low by 4.2 nats, and four of 500 chains do all the work. With 1000 steps the error is 0.02. And note the direction of all the bad estimates: *too low*. The warning above is not a theoretical worry.

### Step 5 — Cross-book synthesis

| Method | Goodfellow Ch. 18 | Bengio FTML | Murphy | Elsewhere here |
|---|---|---|---|---|
| CD, PCD | §18.2 | §5.4 | §19.5.5, §27.7.2 | P11.4 |
| Pseudolikelihood | §18.3 | §5.4.3 (briefly) | §19.5.4 | P6.6 |
| Score matching, DSM | §18.4–18.5 | — | — | P11.2 |
| NCE | §18.6 | — | — | P10.5 |
| AIS, bridge | §18.7 | — | §24.6.2 | P6.10 |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"No partition function, no problem."** Score matching and pseudolikelihood are *local*. Take two well-separated clusters with weights 0.9 and 0.1. Inside each cluster the score is nearly the same as for weights 0.5 and 0.5; the difference is visible only in the empty land between them, where there are no data. The relative weight of distant modes is exactly the information that local methods lose.

Check yourself.

> [!CHECKPOINT]
> **Q.** Why can NCE estimate $c=-\log Z$ and maximum likelihood cannot?
> **A.** The likelihood $\sum\log\tilde p(\mathbf x^{(i)})+mc$ grows without limit in $c$. In NCE, a larger $c$ also raises $p_m$ on the *noise* samples, and so the classifier is punished for calling noise "data". The optimum is where $p_m=p_{\text{data}}$, which integrates to one by itself.

---
## P11.6 — Deep Belief Networks, Deep Boltzmann Machines & Greedy Pretraining

### Step 1 — Intuition

Before 2006, people knew that depth should help, and they knew that it did not. A network with one hidden layer trained well; one with four trained worse. Imagine that you must tune four instruments of an orchestra at the same time, while hearing only the total noise. You turn one screw, and three others become wrong.

Hinton, Osindero and Teh proposed something almost childishly simple: tune one instrument at a time. Teach the first layer to describe the images, *without labels*. Freeze it. Let the second layer describe the descriptions. Continue. Only at the end let the whole orchestra play together and make small corrections with the labels.

It worked, and it started the third wave of neural networks. You will hardly ever pretrain like this today. But you should understand it for three reasons: the variational argument behind it is the same as behind VAEs, the reasons *why* it helped are still true, and "pretrain without labels, then fine-tune" is exactly how today's large models are made.

### Step 2 — Visual mental model

```text
  GREEDY LAYER-WISE PRETRAINING                          THEN

  step 1          step 2             step 3              fine-tune
                                     h3                  y
                                     || RBM 3            |
                  h2                 h2                  h3
                  || RBM 2           |  frozen           |     labels: all
  h1              h1                 h1                  h2    weights move
  || RBM 1        |  frozen          |  frozen           |     a little
  v               v                  v                   h1
                                                         |
  data: v         data: h1 ~ Q(h1|v) data: h2 ~ Q(h2|h1) x

  one shallow, unsupervised problem at a time            one deep, supervised one
```

### Step 3 — Full development

#### Why deep nets were hard

You know the reasons from Part 8, in modern words: saturating sigmoids, vanishing gradients (P8.1), poor initial scales, ill-conditioning. The experiments of the time described the symptom like this. The *top* two layers can fit the training set alone, whatever the lower layers do. So the lower layers get weak and unreliable gradients, stay close to random, and the network generalizes no better than a shallow one on random features. What was missing was a signal for the lower layers that is **near** them. An unsupervised criterion per layer is such a signal.

> [!KEY]
> **Greedy layer-wise unsupervised pretraining.** *Greedy*: each piece is optimized alone. *Layer-wise*: the pieces are layers. *Unsupervised*: each layer models the output of the one before. *Pretraining*: it only prepares for the joint fine-tuning.
>
> 1. Set $\mathbf x^{(0)}=\mathbf x$.
> 2. For $l=1,\dots,L$: train an RBM or an autoencoder on $\mathbf x^{(l-1)}$, keep its encoder $f^{(l)}$, compute $\mathbf x^{(l)}=f^{(l)}(\mathbf x^{(l-1)})$.
> 3. Put a classifier on $\mathbf x^{(L)}$, and train everything by backpropagation.

With RBMs in step 2 this gives a DBN; with autoencoders, a **stacked autoencoder** (Bengio and others, 2007). Autoencoders are easier to train and to monitor, and allow any unit type. In early comparisons RBMs were slightly better; with denoising autoencoders the difference vanished.

Why does it help? Two different ideas are mixed here, and Goodfellow separates them carefully.

- **Optimization or regularization by the starting point.** The final minimum depends on where you begin. Erhan and others (2010) trained many networks: with pretraining they ended in one small region of function space, reliably, and random starts never went there. This idea has aged. Modern training no longer stops at a point that is so dependent on the start.
- **Learning about $p(\mathbf x)$ helps with $p(\mathbf y\mid\mathbf x)$.** If the causes of $\mathbf x$ include $\mathbf y$, features for the input are features for the label (P11.1). This idea is alive.

So pretraining helps most when labels are few, when unlabeled data are plentiful, when the input representation is poor (one-hot words say nothing about similarity), and when the function is complicated. It helps little or even hurts when you have millions of labels.

#### What a DBN is

A **deep belief network** with layers $\mathbf v,\mathbf h^{(1)},\dots,\mathbf h^{(L)}$ has a mixed graph. The top two layers form an RBM. All other connections point *downward*:

$$
p(\mathbf v,\mathbf h^{(1)},\dots,\mathbf h^{(L)})=p\big(\mathbf h^{(L-1)},\mathbf h^{(L)}\big)\ \prod_{l=1}^{L-2}p\big(\mathbf h^{(l)}\mid\mathbf h^{(l+1)}\big)\ p\big(\mathbf v\mid\mathbf h^{(1)}\big),
$$

with $p(h_i^{(l)}=1\mid\mathbf h^{(l+1)})=\sigma\big(b_i^{(l)}+\mathbf W^{(l+1)}_{i,:}\mathbf h^{(l+1)}\big)$. To draw a sample: run Gibbs in the top RBM, then one single pass down.

Inference upwards is hard, since $\mathbf v$ is a common effect of competing causes. In practice one uses the upward pass $Q(\mathbf h^{(1)}\mid\mathbf v)=\sigma(\mathbf c+\mathbf W^\top\mathbf v)$ of the first RBM. For the RBM this was exact. In the DBN it is an approximation. Remember this sentence, the whole proof hangs on it.

#### Why stacking RBMs is not a hack

> [!MATH]
> **The variational argument.** For any distribution $Q(\mathbf h\mid\mathbf v)$, with $\mathbf h=\mathbf h^{(1)}$ (P5.3, P6.7):
>
> $$\begin{aligned}\log P(\mathbf v)=\ &\mathrm{KL}\big(Q(\mathbf h\mid\mathbf v)\Vert P(\mathbf h\mid\mathbf v)\big)\\ &+\underbrace{H\big[Q(\mathbf h\mid\mathbf v)\big]+\sum_{\mathbf h}Q(\mathbf h\mid\mathbf v)\big(\log P(\mathbf h)+\log P(\mathbf v\mid\mathbf h)\big)}_{\text{the bound }\mathcal L(\mathbf v)} .\end{aligned}$$
>
> *Start.* Train RBM 1 with weights $\mathbf W_1$. Its own $P(\mathbf h\mid\mathbf v)$ is factorial. Take $Q$ equal to it. The KL term is **zero**, and the bound is **tight**.
>
> *A silent substitution.* RBM 1 defines the prior $P(\mathbf h)=\sum_{\mathbf v}P(\mathbf v,\mathbf h)$. Now build RBM 2 on $(\mathbf h,\mathbf h^{(2)})$ with weights $\mathbf W_2=\mathbf W_1^\top$ and exchanged biases. Its marginal over $\mathbf h$ is the *same* prior: it is the same machine, seen from the other side. So a two-layer DBN with $\mathbf W_2=\mathbf W_1^\top$ is exactly RBM 1. Adding the layer changed nothing yet.
>
> *Improve.* Freeze $\mathbf W_1$, hence $Q(\mathbf h\mid\mathbf v)$ and $P(\mathbf v\mid\mathbf h)$. In the bound, summed over the data, only one term still moves:
>
> $$\sum_{\mathbf v}\hat P(\mathbf v)\sum_{\mathbf h}Q(\mathbf h\mid\mathbf v)\log P(\mathbf h)=\sum_{\mathbf h}P^*(\mathbf h)\log P(\mathbf h), \qquad P^*(\mathbf h)=\sum_{\mathbf v}\hat P(\mathbf v)Q(\mathbf h\mid\mathbf v).$$
>
> This is the log-likelihood of RBM 2 on "data" $\mathbf h\sim P^*$. So **training RBM 2 on the hidden samples of RBM 1 raises the bound.** The KL term started at zero and cannot be negative, so the true $\log P(\mathbf v)$ rises at least as much, measured from the start. $\blacksquare$

The argument repeats for each layer. Hinton's original form is even prettier: an RBM is equivalent to an *infinitely deep* directed network with tied weights, whose Gibbs chain is unrolled into layers. Training the next RBM **unties** the weights of all layers above.

The honest small print, from Bengio §8:

- The guarantee is only *relative to the starting point*. Once the bound is no longer tight, a later step can raise the bound and lower the true likelihood.
- RBM 2 must start at $\mathbf W_1^\top$, so the layer sizes must alternate. In practice nobody does this; one uses random starts, free sizes, and CD instead of maximum likelihood.
- Adding layers with the same width does not always improve the model (there are counterexamples).

There is another way to read the target $P^*(\mathbf h)$. The prior is asked to match the **aggregated posterior**, the average of the codes over the data. The same quantity sits inside every VAE. When the prior of a VAE does not fit its aggregated posterior, samples look bad. Today's remedy, *train a second generative model on the codes of the first*, is the DBN idea again.

#### Wake–sleep, and fine-tuning

The greedy weights are frozen too early: $\mathbf W_1$ was chosen before the upper layers existed. Two ways to go on:

**As a classifier.** Use the weights to initialize a feed-forward network, and backpropagate. This is a heuristic. The network is not an inference procedure for the DBN, but it works.

**As a generative model.** Separate the recognition weights (upward, $Q$) from the generative weights (downward, $P$), and use the **wake–sleep** algorithm:

- *Wake.* Go up with $Q$ from a real image. Train the generative weights to reconstruct each layer from the one above. This is gradient ascent on the bound with respect to $P$.
- *Sleep.* Go down with $P$ from the top: dream an image. Here the causes are known, because you invented them. Train the recognition weights to recover them.

The sleep phase is easy to compute and slightly wrong. It minimizes $\mathrm{KL}(P(\mathbf h\mid\mathbf v)\Vert Q(\mathbf h\mid\mathbf v))$ on *dreamt* images, while the bound asks for $\mathrm{KL}(Q\Vert P)$ on *real* ones. At the beginning dreams look nothing like data, and $Q$ practises on the wrong pictures. Thirteen years of thinking about this mismatch led to the VAE.

#### Deep Boltzmann machines

What if *all* edges are undirected? With two hidden layers (biases omitted):

$$
E(\mathbf v,\mathbf h^{(1)},\mathbf h^{(2)})=-\mathbf v^\top\mathbf W^{(1)}\mathbf h^{(1)}-\mathbf h^{(1)\top}\mathbf W^{(2)}\mathbf h^{(2)} .
$$

Given its neighbours, each unit is independent of the rest of its own layer. More: the **odd** layers are independent given the **even** ones. So one Gibbs sweep needs only two block updates, however deep the model is.

The posterior now contains both directions of influence:

$$
p(h_j^{(1)}=1\mid\mathbf v,\mathbf h^{(2)})=\sigma\big(\mathbf v^\top\mathbf W^{(1)}_{:,j}+\mathbf W^{(2)}_{j,:}\mathbf h^{(2)}\big).
$$

The upper layer *talks back*. An ambiguous detail is interpreted in the light of the global hypothesis, just as you read a smeared letter with the help of the word. A DBN with one upward pass cannot do that.

The posterior over $(\mathbf h^{(1)},\mathbf h^{(2)})$ is not factorial, so we use **mean field** (P6.7): $Q=\prod_jQ(h_j^{(1)})\prod_kQ(h_k^{(2)})$, with $\hat h$ the probabilities.

> [!MATH]
> **The fixed-point equations.** For a factorial $Q$ the optimal factor is $Q(h)\propto\exp\mathbb E_{-h}[-E]$. The energy is linear in each single unit, so the expectation just replaces the neighbours by their means:
>
> $$\hat{\mathbf h}^{(1)}=\sigma\big(\mathbf W^{(1)\top}\mathbf v+\mathbf W^{(2)}\hat{\mathbf h}^{(2)}\big),\qquad \hat{\mathbf h}^{(2)}=\sigma\big(\mathbf W^{(2)\top}\hat{\mathbf h}^{(1)}\big).$$
>
> Alternate them. Each block update maximizes the bound exactly given the other, so the bound never falls. $\blacksquare$

Training is **variational stochastic maximum likelihood**: positive phase by mean field, negative phase by persistent Gibbs chains.

> [!WARNING]
> Why not mean field in *both* phases? Because of the sign. In the positive phase, updating $\theta$ makes the approximation better: the model is encouraged to have posteriors that mean field can describe. The negative phase enters with a minus. There, the update would push the model to make the approximation *worse*, and the bound would become useless.

A DBM trained from random weights fails: the upper layers become useless. The classical remedy is again greedy, a stack of RBMs, but composed differently. In a DBM the layer $\mathbf h^{(1)}$ gets input from *both* sides. Each of the two RBMs has already explained $\mathbf h^{(1)}$ on its own, so adding both would count the evidence twice. Hence the inner weights are halved, or equivalently the first RBM is trained with two copies of the visible units with tied weights. On MNIST the DBM reached 0.95% error; the comparable DBN had 1.2%. Later, the *centered* DBM (subtract the means of the units, for a better conditioned Hessian) and the *multi-prediction* DBM made joint training possible.

> [!NOTE]
> **The numbers of an era.** Hinton's DBN on MNIST: 784–500–500–2000 plus 10 label units, 1.66 million parameters, 1.25% error without any knowledge about images (an SVM had 1.4%, nearest neighbours 3.1%). Pretraining took hours per layer, fine-tuning about a week. A small convolutional network today reaches 0.5% within minutes, and it is the convolution and the ReLU that make the difference, not the computer alone.

### Step 4 — Algorithmic recipe

**Train a DBN by stacking.**

1. Train RBM 1 on the data with CD or PCD.
2. For every $\mathbf v$ compute $Q(\mathbf h\mid\mathbf v)$; sample $\mathbf h$ (or use the probabilities).
3. Train RBM 2 on these, starting from $\mathbf W_1^\top$ if you want the guarantee.
4. Repeat. Then fine-tune: backpropagation for classification, up–down for generation.

Can we *see* the theorem? On $3\times3$ bars and stripes with five hidden units, everything can be enumerated:

```python
# Block 10 — Stacking RBMs, exactly: tied start, rising bound, better likelihood
import numpy as np
from itertools import product
sig = lambda z: 1 / (1 + np.exp(-z)); lse = np.logaddexp.reduce
rng = np.random.default_rng(0)
states = lambda n: np.array(list(product((0, 1), repeat=n)), float)
V, H = states(9), states(5)
D = np.array(sorted({tuple(np.repeat(b, 3)) for b in product((0, 1), repeat=3)}
             | {tuple(np.tile(b, 3)) for b in product((0, 1), repeat=3)}), float)
def logmarg(X, S, W, b, c):                               # exact log p of the visible layer
    f = lambda v: v @ b + np.logaddexp(0, v @ W + c).sum(1)
    return f(X) - lse(f(S))
def fit(X, w, S, t, steps, lr=.2):                        # exact ML, weights w
    W, b, c = t
    for _ in range(steps):
        q = np.exp(logmarg(S, S, W, b, c)); P, Q = sig(X @ W + c), sig(S @ W + c)
        W = W + lr*((X.T*w) @ P - (S.T*q) @ Q)
        b = b + lr*(w @ X - q @ S); c = c + lr*(w @ P - q @ Q)
    return W, b, c
def cond(X, S, W, bias):                                  # table p(S row | X row)
    p = sig(X @ W + bias)
    return np.exp(S @ np.log(p).T + (1-S) @ np.log(1-p).T).T

init = (.1*rng.normal(size=(9, 5)), np.zeros(9), np.zeros(5))
W1, b1, c1 = fit(D, np.full(14, 1/14), V, init, 3000)
print("one RBM, 5 hidden units: log p(v) = %.4f" % logmarg(D, V, W1, b1, c1).mean())
Q = cond(D, H, W1, c1)                                    # Q(h1 | v): frozen recognition
Pv = cond(H, D, W1.T, b1)                                 # P(v | h1): frozen generation
ent = -(Q*np.log(Q)).sum(1)
target = Q.mean(0)                                        # aggregated posterior P*(h1)
top = (W1.T.copy(), c1.copy(), b1.copy())                 # RBM 2 = RBM 1, transposed
print("steps of RBM 2   bound     log p(v)   KL(Q||P)")
for block in (0, 10, 100, 1000, 10000):
    top = fit(H, target, H, top, block)
    lp = logmarg(H, H, *top)                              # new prior log P(h1)
    bound = (ent + (Q*(lp + np.log(Pv).T)).sum(1)).mean()
    ll = np.log(np.exp(lp) @ Pv).mean()
    print(f"{block:8d} more  {bound:.4f}   {ll:.4f}    {ll-bound:.4f}")
```

```text
one RBM, 5 hidden units: log p(v) = -3.0998
steps of RBM 2   bound     log p(v)   KL(Q||P)
       0 more  -3.0998   -3.0998    0.0000
      10 more  -3.0979   -3.0979    0.0000
     100 more  -3.0914   -3.0912    0.0002
    1000 more  -3.0746   -3.0717    0.0029
   10000 more  -3.0644   -3.0580    0.0064
```

Row one: the DBN with tied weights has the likelihood of the single RBM to all digits, and the bound is tight. Then the second RBM trains. The bound rises, and the true likelihood rises *more*, because the KL gap opens. The gain is small (0.04 nats), since five hidden bits are already the bottleneck here. What is shown is the direction, not a sensation.

Next, inference in a deep Boltzmann machine.

```python
# Block 11 — Mean-field inference in a deep Boltzmann machine against the exact posterior
import numpy as np
from itertools import product
sig = lambda z: 1 / (1 + np.exp(-z)); lse = np.logaddexp.reduce
rng = np.random.default_rng(2)
S = lambda n: np.array(list(product((0, 1), repeat=n)), float)
nv, n1, n2 = 8, 6, 4; A, B = S(n1), S(n2)
W1, W2 = .8*rng.normal(size=(nv, n1)), 1.5*rng.normal(size=(n1, n2))
a, c = -W2.sum(1)/2, -W2.sum(0)/2                         # biases of h1 and h2
Hb = lambda m: -(m*np.log(m) + (1-m)*np.log(1-m)).sum()
def bound(v, m1, m2):                                     # on log p~(v), without ln Z
    return v @ W1 @ m1 + a @ m1 + m1 @ W2 @ m2 + c @ m2 + Hb(m1) + Hb(m2)
gap_up, gap_mf, e_up, e_mf, its = [], [], [], [], []
for v in S(nv)[rng.choice(256, 100, replace=False)]:
    J = (A @ (W1.T @ v + a))[:, None] + A @ W2 @ B.T + (B @ c)[None]
    lp = lse(J.ravel()); P = np.exp(J - lp); true1 = P.sum(1) @ A
    m1 = sig(W1.T @ v + a); m2 = sig(m1 @ W2 + c)         # one upward pass
    gap_up.append(lp - bound(v, m1, m2)); e_up.append(np.abs(m1-true1).mean())
    for it in range(1, 500):
        old = m1
        m1 = sig(W1.T @ v + a + W2 @ m2)                  # bottom-up AND top-down
        m2 = sig(m1 @ W2 + c)
        if np.abs(m1-old).max() < 1e-6: break
    gap_mf.append(lp - bound(v, m1, m2)); e_mf.append(np.abs(m1-true1).mean())
    its.append(it)
print("average over 100 inputs     gap of the bound   error of E[h1|v]")
row = "%-27s     %.3f              %.3f"
print(row % ("one upward pass", np.mean(gap_up), np.mean(e_up)))
print(row % ("mean field to a fixed point", np.mean(gap_mf), np.mean(e_mf)))
print("median number of iterations:", int(np.median(its)))
```

```text
average over 100 inputs     gap of the bound   error of E[h1|v]
one upward pass                 1.993              0.262
mean field to a fixed point     0.743              0.133
median number of iterations: 13
```

One upward pass ignores what $\mathbf h^{(2)}$ would say back. Letting both layers talk until they agree, typically 13 rounds, cuts the gap to the true log-likelihood from 1.99 to 0.74 nats and halves the error of the beliefs. The remaining gap is the price of the factorial assumption.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §15.1, §20.3–20.4 | Bengio FTML §4, §6, §8 | Murphy §28.2 | Nielsen Ch. 6 |
|---|---|---|---|---|
| Why depth failed | initialization, two ideas | **best**: experiments of the time | — | earlier chapters |
| Stacking proof | short | **best**: decomposition, infinite unrolling, caveats | complementary priors | — |
| DBM | **best**: equations, algorithm, centering | brief | energy and results | — |
| Judgement | historic, mostly replaced | the great hope | biological appeal | interesting because generative; science fashions can be winner-takes-all |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **DBN $\ne$ DBM $\ne$ pretrained MLP.** Draw the arrows. DBN: only the top pair is undirected. DBM: all pairs are. The MLP has no probability at all; it only borrowed the weights.

Check yourself.

> [!CHECKPOINT]
> **Q.** At which exact point of the stacking proof do we need $\mathbf W_2=\mathbf W_1^\top$ at the start?
> **A.** It makes $P(\mathbf h)$ equal to the prior of RBM 1, so that $Q=P(\mathbf h\mid\mathbf v)$, KL $=0$, and the bound equals the likelihood. From a tight bound, each increase of the bound is an increase of the likelihood over the start. With a random $\mathbf W_2$ the bound begins far below, and its rise proves nothing.

---
## P11.7 — Specialized Boltzmann Models

### Step 1 — Intuition

The binary RBM is a prototype engine. To drive on real roads you change parts: other wheels for real numbers, a weight-sharing gearbox for images, a memory for sequences, a clutch that lets one variable control the connection between two others. In each case only the energy function changes. The routine stays the same: write the energy, read off the conditionals, compute the free energy, train with two phases.

### Step 2 — Visual mental model

```text
 Gaussian RBM         mean-covariance RBM        conditional RBM         factored 3-way
 h: o o o             h_m: o o     h_c: o o      h: o o o                 y
    |X|X|               shift       squeeze        |X|X|  \                |
 v: real numbers        the mean   the ellipse   v: o o o   context x   v--[f]--h
 one round blob        and covariance            biases b(x), c(x)      y switches the weights
 per code h            both depend on h          move with x            between v and h
```

### Step 3 — Full development

#### Gaussian–Bernoulli RBMs

We want real-valued $\mathbf v$ with $p(\mathbf v\mid\mathbf h)=\mathcal N(\mathbf v;\mathbf W\mathbf h,\boldsymbol\beta^{-1})$, where $\boldsymbol\beta$ is a diagonal precision. Expand the log of this Gaussian:

$$
-\frac12(\mathbf v-\mathbf W\mathbf h)^\top\boldsymbol\beta(\mathbf v-\mathbf W\mathbf h)
=-\frac12\mathbf v^\top(\boldsymbol\beta\odot\mathbf v)+(\boldsymbol\beta\odot\mathbf v)^\top\mathbf W\mathbf h-\frac12\,\mathbf h^\top\mathbf W^\top\operatorname{diag}(\boldsymbol\beta)\mathbf W\mathbf h .
$$

The last term couples hidden units with each other. If we kept it, $p(\mathbf h\mid\mathbf v)$ would no longer factorize. So we leave the cross terms out of the energy; $p(\mathbf v\mid\mathbf h)$ does not change, because this term does not contain $\mathbf v$. One common choice is

$$
E(\mathbf v,\mathbf h)=\frac12\mathbf v^\top(\boldsymbol\beta\odot\mathbf v)-(\boldsymbol\beta\odot\mathbf v)^\top\mathbf W\mathbf h-\mathbf c^\top\mathbf h ,
\qquad p(h_j=1\mid\mathbf v)=\sigma\big(c_j+(\boldsymbol\beta\odot\mathbf v)^\top\mathbf W_{:,j}\big).
$$

> [!MATH]
> **What such a machine is.** Take $\boldsymbol\beta=\mathbf 1$ and a visible bias $\mathbf b$: $E=\frac12\lVert\mathbf v-\mathbf b\rVert^2-\mathbf v^\top\mathbf W\mathbf h-\mathbf c^\top\mathbf h$. Complete the square for fixed $\mathbf h$, with $\boldsymbol\mu_{\mathbf h}=\mathbf b+\mathbf W\mathbf h$:
>
> $$-E=-\frac12\lVert\mathbf v-\boldsymbol\mu_{\mathbf h}\rVert^2+\frac12\lVert\boldsymbol\mu_{\mathbf h}\rVert^2-\frac12\lVert\mathbf b\rVert^2+\mathbf c^\top\mathbf h .$$
>
> So $p(\mathbf v)$ is a mixture of $2^{n_h}$ Gaussians, all with covariance $\mathbf I$, whose means are the corners of a sheared cube, and whose weights are $p(\mathbf h)\propto\exp\big(\mathbf c^\top\mathbf h+\frac12\lVert\boldsymbol\mu_{\mathbf h}\rVert^2-\frac12\lVert\mathbf b\rVert^2\big)$. $\blacksquare$

That is also its weakness. Natural images are not characterized by the *mean* color of each pixel, but by **how pixels depend on each other**: neighbours are equal, except across an edge. A Gaussian RBM can only move round blobs. Also in practice it is delicate: use standardized data and a learning rate ten times smaller than for binary units.

#### Modelling covariance: mcRBM, mPoT, spike and slab

The **mean–covariance RBM** has two kinds of hidden units. The mean units $\mathbf h^{(m)}$ work as before. Each covariance unit $h^{(c)}_j$ has a direction $\mathbf r^{(j)}$ and adds an energy

$$
\frac12\,h_j^{(c)}\big(\mathbf v^\top\mathbf r^{(j)}\big)^2 .
$$

When the unit is on, it demands that $\mathbf v^\top\mathbf r^{(j)}$ be near zero. With $\mathbf r=(1,-1)$ this means "these two pixels are equal". When an edge separates them, the demand is violated, and the unit switches *off*. A covariance unit is a smoothness rule that can be suspended. Given the units,

$$
p(\mathbf v\mid\mathbf h)=\mathcal N\Big(\mathbf C\sum_jh_j^{(m)}\mathbf W_{:,j},\ \mathbf C\Big),\qquad
\mathbf C=\Big(\sum_jh_j^{(c)}\mathbf r^{(j)}\mathbf r^{(j)\top}+\mathbf I\Big)^{-1}.
$$

The covariance is *full* and *changes with $\mathbf h$*. So sampling $\mathbf v$ needs a matrix inversion for each configuration, which is too expensive for Gibbs. The way out: integrate out $\mathbf h$, and run Hamiltonian Monte Carlo (P6.10) directly on the free energy of $\mathbf v$.

Two relatives. **mPoT** replaces the binary covariance units by Gamma variables, which gives heavy Student-$t$ tails. The **spike-and-slab RBM** gives each hidden unit a binary spike and a real-valued slab; it models covariance and still has simple conditionals, so block Gibbs works without inversion.

#### Convolutional RBMs and DBNs

A fully connected RBM on a $200\times200$ image has 40,000 weights per hidden unit, and must learn each edge again at every place. Replace $\mathbf W$ by a small filter that slides (Part 9). The energy of a convolutional RBM with filters $\mathbf w^{(k)}$ and hidden maps $\mathbf h^{(k)}$ is

$$
E(\mathbf v,\mathbf h)=-\sum_k\sum_t h^{(k)}_t\big(\mathbf w^{(k)}\star\mathbf v\big)_t-\sum_kc_k\sum_th^{(k)}_t-b\sum_iv_i .
$$

Upward inference is a cross-correlation, $p(h^{(k)}_t=1\mid\mathbf v)=\sigma\big((\mathbf w^{(k)}\star\mathbf v)_t+c_k\big)$. The way down is the transposed operation, a *full* convolution with the same filter. It is an ordinary RBM with a Toeplitz weight matrix, so all theory carries over.

Max pooling is a problem, since it is not invertible and not an energy. Literally, one would need to sum over all $2^n$ states of $n$ detectors under one pooling unit. **Probabilistic max pooling** allows *at most one* active detector per block. This leaves $n+1$ states:

$$
p(h_t=1\mid\mathbf v)=\frac{e^{I_t}}{1+\sum_{t'}e^{I_{t'}}},\qquad p(\text{pool}=1\mid\mathbf v)=\frac{\sum_{t'}e^{I_{t'}}}{1+\sum_{t'}e^{I_{t'}}} ,
$$

a softmax with an extra "nobody" option. For a $3\times3$ block: 10 states instead of 512.

Stacked, these layers form a **convolutional DBN**. Trained on photographs without labels (Lee and others, 2009), the first layer finds edges, the second object parts, the third whole objects, if it was trained on one class at a time (Murphy §28.4.5). On speech spectrograms, the one-dimensional version finds units that resemble phonemes (§28.4.4). A limitation: undirected models have trouble with borders. The energy of a pixel depends on how many filter positions cover it, so padding is not innocent.

#### Conditional and temporal RBMs

Make the biases depend on a context $\mathbf x$, and leave $\mathbf W$ alone:

$$
\mathbf b(\mathbf x)=\mathbf b+\mathbf A\mathbf x,\qquad\mathbf c(\mathbf x)=\mathbf c+\mathbf M\mathbf x .
$$

For fixed $\mathbf x$ this is an ordinary RBM. The gradient of the free energy passes through the biases, so by the chain rule $\Delta\mathbf M=\Delta\mathbf c\,\mathbf x^\top$. If $\mathbf x$ is the recent past $\mathbf v_{t-1},\dots,\mathbf v_{t-k}$, you get an autoregressive model of time series with hidden units. Taylor, Hinton and Roweis used it for human motion: joint angles of a walking person go in, and the model can walk on.

In a **temporal RBM** the bias depends on the past *hidden* states too, which makes inference harder. The **RNN–RBM** uses the state of a recurrent network to set the biases at every step. It was used for polyphonic music. Why not simply a softmax output? Because the notes of a chord are strongly dependent, and an RBM models exactly such joint distributions over many binary variables.

A different use is the **discriminative RBM**: visible units are inputs *and* a one-hot label. Then $p(y\mid\mathbf x)$ is available exactly, since a sum over a handful of classes is cheap: $p(y\mid\mathbf x)\propto e^{-F(\mathbf x,y)}$. You may train $\log p(y\mid\mathbf x)$, or $\log p(\mathbf x,y)$, or a weighted sum of both.

#### Higher-order, factored RBMs

What if the context should not only shift the biases, but change the *connections*? Let three groups interact:

$$
E(\mathbf v,\mathbf h,\mathbf y)=-\sum_{i,j,k}W_{ijk}\,v_ih_jy_k .
$$

Now $\mathbf y$ selects a weight matrix $\sum_ky_k\mathbf W_{::k}$. One application: a one-hot $\mathbf y$ picks features per class. Another: $\mathbf y$ is the previous image, and $\mathbf h$ codes the *transformation* between the two. But the tensor has $n_vn_hn_y$ entries. **Factor** it:

$$
W_{ijk}=\sum_{f=1}^FA_{if}B_{jf}C_{kf}
\quad\Longrightarrow\quad
E=-\sum_f\big(\mathbf A_{:f}^\top\mathbf v\big)\big(\mathbf B_{:f}^\top\mathbf h\big)\big(\mathbf C_{:f}^\top\mathbf y\big).
$$

With 1000 units in each group the full tensor has $10^9$ entries, with $F=100$ factors only $3\times10^5$. Each factor filters the three groups and *multiplies* the results. Such **multiplicative** interactions are not exotic: the gates of the LSTM and the attention of the transformer (Part 10) are of this kind.

### Step 4 — Algorithmic recipe

**Which visible units?** Binary pixels or notes → Bernoulli. One choice out of many → softmax. Word counts → replicated softmax. Real numbers → standardize, Gaussian; if dependence between the inputs matters, spike-and-slab or a covariance model.

Then test your energy on a toy case, as here:

```python
# Block 12 — Gaussian, covariance and convolutional RBMs: four identities
import numpy as np
from itertools import product
rng = np.random.default_rng(0); sig = lambda z: 1/(1+np.exp(-z)); lse = np.logaddexp.reduce
# (a) a Gaussian-Bernoulli RBM is a mixture of 2^n Gaussians with tied means
W, b, c = rng.normal(size=(1, 3)), np.array([.5]), rng.normal(size=3)
x = np.linspace(-15, 15, 60001); dx = x[1]-x[0]
logp = -.5*(x-b)**2 + np.logaddexp(0, x[:, None]*W[0] + c).sum(1)        # minus free energy
p = np.exp(logp - lse(logp)) / dx
H = np.array(list(product((0, 1), repeat=3)), float); mu = b + H @ W[0]
lw = H @ c + .5*mu**2 - .5*b**2; w = np.exp(lw - lse(lw))                # weights p(h)
mix = (w * np.exp(-.5*(x[:, None]-mu)**2) / np.sqrt(2*np.pi)).sum(1)
print("(a) max difference RBM - mixture of 8 Gaussians: %.1e" % np.abs(p-mix).max())
# (b) covariance units: each active one adds r r' to the precision, so it squeezes along r
r = np.array([[1., -1.]]) * 3                             # one unit: 'the pixels are equal'
for h in (0, 1):
    C = np.linalg.inv(h * r.T @ r + np.eye(2))
    print(f"(b) h_c = {h}: variance {C[0,0]:.3f}, correlation {C[0,1]/C[0,0]:.3f}")
# (c) a convolutional RBM is an RBM whose W is a Toeplitz matrix
v, filt = rng.integers(0, 2, 10).astype(float), rng.normal(size=3)
T = np.zeros((10, 8))
for t in range(8): T[t:t+3, t] = filt
h = rng.integers(0, 2, 8).astype(float)
print("(c) upward   = correlation:", np.allclose(v @ T, np.correlate(v, filt, "valid")),
      "| downward = full convolution:", np.allclose(T @ h, np.convolve(h, filt, "full")))
print("    free parameters %d instead of %d" % (3, T.size))
# (d) probabilistic max pooling over n = 4 detectors: n + 1 states instead of 2^n
I = np.array([2., 0., -1., 1.])
pd = np.exp(I) / (1 + np.exp(I).sum())
print("(d) p(detector on) =", pd.round(3), " p(pool on) = %.3f" % pd.sum())
```

```text
(a) max difference RBM - mixture of 8 Gaussians: 4.2e-13
(b) h_c = 0: variance 1.000, correlation 0.000
(b) h_c = 1: variance 0.526, correlation 0.900
(c) upward   = correlation: True | downward = full convolution: True
    free parameters 3 instead of 80
(d) p(detector on) = [0.592 0.08  0.029 0.218]  p(pool on) = 0.920
```

(a) The Gaussian RBM *is* the mixture, to $10^{-13}$. (b) One covariance unit takes the correlation of two pixels from 0 to 0.9. (c) The convolutional RBM is an RBM with 3 free parameters instead of 80. (d) Under probabilistic max pooling the four detectors share one softmax, and at most one of them fires.

### Step 5 — Cross-book synthesis

| Model | Goodfellow | Bengio FTML | Murphy |
|---|---|---|---|
| Gaussian RBM | §20.5.1, careful derivation | §5.3, exponential family | §27.7.1.3 (sign misprint) |
| Covariance models | §20.5.2–20.5.3 | §7 (outlook) | — |
| Convolutional | §20.6 | — | §28.4.4–28.4.5, with pictures |
| Conditional, temporal | §20.7 | §7.4, **best** | — |
| Factored | §20.8 | §7.5–7.6 | — |
| Categorical, counts | — | — | §27.7.1.2, §27.7.3, **best** |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Real values in a binary RBM.** Gray pixels in $[0,1]$ are often fed into Bernoulli units as if they were probabilities. This works well enough for MNIST, where most pixels are nearly 0 or 1. For natural images and audio it is wrong: the model then says that a mid-gray pixel is *a coin toss between black and white*, not a gray pixel.

Check yourself.

> [!CHECKPOINT]
> **Q.** A $5\times5$ filter bank with 40 maps on a $100\times100$ image. Compare the number of weights with a fully connected RBM that has the same hidden layer.
> **A.** Convolutional: $40\times25=1000$ weights (plus biases). The hidden layer has $40\times96\times96=368{,}640$ units; fully connected this makes $10^4\times368{,}640\approx3.7\times10^9$ weights.

---
## P11.8 — Directed Deep Generative Models: VAEs, GANs & Autoregressive Networks

### Step 1 — Intuition

A Boltzmann machine is a committee. Everybody influences everybody, and to get one picture out of it you must wait until the discussion settles down. A **directed** model is a factory. Raw material enters on the left (random numbers), passes through a machine (a neural network), and a picture falls out on the right. One pass, no waiting, no $Z$.

So why did people not do this from the beginning? Because a factory is easy to *run* and hard to *teach*. You see a real photograph. Which raw material should have produced it? Nobody tells you. Without that, you cannot say "the machine should have turned *this* input into *that* output", and ordinary backpropagation has nothing to compare.

There are three answers, and each of them founded a school:

- **The VAE hires an inspector** who looks at the photograph and guesses the raw material. Factory and inspector are trained together.
- **The GAN hires a critic** who never asks about raw material. The critic only says "this looks fake", and explains in which direction it should change.
- **The autoregressive network abolishes the raw material.** It paints the picture pixel by pixel, each one given all the earlier ones. Nothing is hidden, so nothing must be guessed.

### Step 2 — Visual mental model

![Variational Autoencoder Reparameterization Trick and GAN Minimax Game](figures/fig23_vae_and_gan.png)

*Left: the encoder outputs $\boldsymbol\mu$ and $\boldsymbol\sigma$; the dice $\boldsymbol\epsilon$ enter from the side, so the gradient can travel from the decoder back to the encoder. Right: the generator never sees a real image. All it learns comes through the discriminator.*

And the third school:

```text
   AUTOREGRESSIVE                        each variable sees ALL earlier ones

   x1                 ->  p(x1)
   x1  x2             ->  p(x2 | x1)           TRAIN:   one pass, all rows at once
   x1  x2  x3         ->  p(x3 | x1,x2)        SAMPLE:  D passes, row after row
   x1  x2  x3  x4     ->  p(x4 | x1,x2,x3)     exact log p(x): no Z, no bound
```

| | VAE | GAN | Autoregressive |
|---|---|---|---|
| Helper network | encoder $q(\mathbf z\mid\mathbf x)$ | discriminator $D(\mathbf x)$ | none |
| What you optimize | a lower bound on $\log p$ | a game | $\log p$ itself |
| Density of an image | bounded | not available | exact |
| A sample costs | one pass | one pass | $D$ passes |
| A code for an image | yes | not by itself | no |
| Typical illness | blur, ignored codes | instability, missing modes | slow, local detail before global plan |

### Step 3 — Full development

#### Two ways to differentiate through dice

Every model in this module needs the gradient of an *expectation whose distribution depends on the parameters*:

$$
J(\boldsymbol\phi)=\mathbb E_{\mathbf z\sim q_{\boldsymbol\phi}}\big[f(\mathbf z)\big],\qquad\nabla_{\boldsymbol\phi}J=\;?
$$

You cannot simply write $\mathbb E_q[\nabla_{\boldsymbol\phi}f(\mathbf z)]$. That is zero, since $f$ does not contain $\boldsymbol\phi$. The parameters sit in the dice, not in the payoff. Two roads lead out.

> [!MATH]
> **Road 1: REINFORCE (the score-function estimator).** Use $\nabla q=q\,\nabla\log q$:
>
> $$\nabla_{\boldsymbol\phi}J=\int f(\mathbf z)\,\nabla_{\boldsymbol\phi}q_{\boldsymbol\phi}(\mathbf z)\,d\mathbf z =\mathbb E_{q}\big[f(\mathbf z)\,\nabla_{\boldsymbol\phi}\log q_{\boldsymbol\phi}(\mathbf z)\big].$$
>
> *Baselines.* For any $b$ that does not depend on $\mathbf z$, $\ \mathbb E_q[b\,\nabla\log q]=b\,\nabla\!\int q\,d\mathbf z=b\,\nabla1=\mathbf 0$. So $f$ may be replaced by $f-b$ without a bias. Write $s=\partial_{\phi_i}\log q$. The variance of $(f-b)s$ is $\mathbb E[(f-b)^2s^2]$ minus a constant; its derivative in $b$ vanishes at
>
> $$b_i^*=\frac{\mathbb E[f\,s^2]}{\mathbb E[s^2]} .$$
>
> **Road 2: the reparameterization trick.** Suppose the sample can be written as $\mathbf z=g(\boldsymbol\epsilon;\boldsymbol\phi)$ with noise $\boldsymbol\epsilon\sim p(\boldsymbol\epsilon)$ that knows nothing about $\boldsymbol\phi$. Then
>
> $$J=\mathbb E_{\boldsymbol\epsilon}\big[f(g(\boldsymbol\epsilon;\boldsymbol\phi))\big] \quad\Longrightarrow\quad \nabla_{\boldsymbol\phi}J=\mathbb E_{\boldsymbol\epsilon}\Big[\Big(\frac{\partial g}{\partial\boldsymbol\phi}\Big)^{\!\top}\nabla_{\mathbf z}f(\mathbf z)\Big].$$
>
> The distribution no longer moves, so gradient and expectation may be exchanged. For a Gaussian: $\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon$, $\ \partial z_i/\partial\mu_i=1$, $\ \partial z_i/\partial\sigma_i=\epsilon_i$. $\blacksquare$

What is the difference, in one picture? You stand on a hillside in fog and want to climb. REINFORCE jumps to random places, is told only the *height* there, and concludes "more often in that direction". Reparameterization is told the *slope* under its feet. In one dimension the heights do fairly well. In a thousand dimensions, one number per jump must be shared among a thousand directions, and the signal drowns.

Why not always take the second road? It needs a differentiable $f$ and a smooth $g$. If $\mathbf z$ is **discrete**, $g$ is a staircase: its derivative is zero almost everywhere. For binary codes, for words, for actions in a game, only REINFORCE remains (or relaxations such as the Gumbel-softmax, which replace the staircase by a steep ramp and accept a bias). You will meet REINFORCE again in Part 12, where it is called a policy gradient.

#### The variational autoencoder

The model: $\mathbf z\sim p(\mathbf z)=\mathcal N(\mathbf 0,\mathbf I)$, then $\mathbf x\sim p_{\boldsymbol\theta}(\mathbf x\mid\mathbf z)$, where a **decoder** network computes the parameters of this distribution. It is an infinite mixture: one component for each point of the code space. With a linear decoder and Gaussian noise this is precisely the probabilistic PCA of P5.6. With a deep decoder, the pancake can bend.

The likelihood $p(\mathbf x)=\int p(\mathbf x\mid\mathbf z)p(\mathbf z)\,d\mathbf z$ is out of reach, and so is the posterior $p(\mathbf z\mid\mathbf x)$. Variational inference (P6.7) proposes an approximate $q$ for each $\mathbf x$, found by an optimization *per example*. The new idea of Kingma and Welling, and at the same time of Rezende and others: **let a network compute it.**

$$
q_{\boldsymbol\phi}(\mathbf z\mid\mathbf x)=\mathcal N\big(\mathbf z;\ \boldsymbol\mu_{\boldsymbol\phi}(\mathbf x),\ \operatorname{diag}\boldsymbol\sigma^2_{\boldsymbol\phi}(\mathbf x)\big).
$$

This is **amortized** inference. The cost of learning to infer is paid once, and every new image profits from it.

> [!MATH]
> **The evidence lower bound, complete (exit test).** For any $q(\mathbf z\mid\mathbf x)$ that is positive where the posterior is,
>
> $$\begin{aligned} \log p_{\boldsymbol\theta}(\mathbf x) &=\mathbb E_{q}\big[\log p_{\boldsymbol\theta}(\mathbf x)\big] =\mathbb E_{q}\Big[\log\frac{p_{\boldsymbol\theta}(\mathbf x,\mathbf z)}{p_{\boldsymbol\theta}(\mathbf z\mid\mathbf x)}\Big]\\ &=\underbrace{\mathbb E_{q}\Big[\log\frac{p_{\boldsymbol\theta}(\mathbf x,\mathbf z)}{q(\mathbf z\mid\mathbf x)}\Big]}_{\mathcal L(\boldsymbol\theta,\boldsymbol\phi;\mathbf x)} +\underbrace{\mathbb E_{q}\Big[\log\frac{q(\mathbf z\mid\mathbf x)}{p_{\boldsymbol\theta}(\mathbf z\mid\mathbf x)}\Big]}_{\mathrm{KL}(q\,\Vert\,p(\mathbf z\mid\mathbf x))\ \ge\ 0}. \end{aligned}$$
>
> The first line is legal because $\log p(\mathbf x)$ does not depend on $\mathbf z$. So $\mathcal L\le\log p(\mathbf x)$, with equality exactly when $q$ is the true posterior. Now split the joint, $p(\mathbf x,\mathbf z)=p(\mathbf x\mid\mathbf z)\,p(\mathbf z)$:
>
> $$\mathcal L=\underbrace{\mathbb E_{q_{\boldsymbol\phi}(\mathbf z\mid\mathbf x)}\big[\log p_{\boldsymbol\theta}(\mathbf x\mid\mathbf z)\big]}_{\text{reconstruct the input}} -\underbrace{\mathrm{KL}\big(q_{\boldsymbol\phi}(\mathbf z\mid\mathbf x)\,\Vert\,p(\mathbf z)\big)}_{\text{do not stray from the prior}}. \qquad\blacksquare$$

It *is* an autoencoder: $\mathbf x\to\mathbf z\to\hat{\mathbf x}$, with reconstruction loss. And the KL term is the handicap, in the sense of P11.2. The card on which you may write is noisy, and every bit that distinguishes your card from a blank one costs a fee.

> [!MATH]
> **The fee in closed form.** For one coordinate, $q=\mathcal N(\mu,\sigma^2)$ and $p=\mathcal N(0,1)$:
>
> $$\mathrm{KL}=\mathbb E_q\Big[-\frac12\log\sigma^2-\frac{(z-\mu)^2}{2\sigma^2}+\frac{z^2}2\Big] =-\frac12\log\sigma^2-\frac12+\frac{\mu^2+\sigma^2}2 .$$
>
> Sum over the coordinates:
>
> $$\mathrm{KL}\big(q_{\boldsymbol\phi}\,\Vert\,\mathcal N(\mathbf 0,\mathbf I)\big)=\frac12\sum_{j}\big(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\big).$$
>
> It is zero only for $\mu_j=0,\ \sigma_j=1$: a code that ignores $\mathbf x$. $\blacksquare$

Now see where the trick is needed. The gradient with respect to the decoder $\boldsymbol\theta$ is harmless, since $\boldsymbol\theta$ sits only inside the expectation. The KL is a formula. But the reconstruction term is $\mathbb E_{q_{\boldsymbol\phi}}[\dots]$, and $\boldsymbol\phi$ sits in the dice. So write $\mathbf z=\boldsymbol\mu_{\boldsymbol\phi}(\mathbf x)+\boldsymbol\sigma_{\boldsymbol\phi}(\mathbf x)\odot\boldsymbol\epsilon$, and everything from the loss back to the first layer of the encoder is one differentiable graph. One sample $\boldsymbol\epsilon$ per image and step is usually enough.

> [!TEACHER NOTE]
> Compare this with wake–sleep (P11.6). There the encoder practised on dreams, with the KL in the wrong direction. Here both networks climb *the same* objective, on *real* images. That one change closed the gap between an elegant idea and a working method.

**Tightening the bound.** With several samples $\mathbf z_1,\dots,\mathbf z_K\sim q$, the importance-weighted bound of Burda and others is

$$
\mathcal L_K=\mathbb E\Big[\log\frac1K\sum_{k=1}^K\frac{p(\mathbf x,\mathbf z_k)}{q(\mathbf z_k\mid\mathbf x)}\Big]\ \le\ \log p(\mathbf x).
$$

It is Jensen again: the average inside is an unbiased estimate of $p(\mathbf x)$. $K=1$ gives the ELBO, and a larger $K$ never makes the bound worse. Use it to *report* a likelihood, even if you train with $K=1$.

#### Why VAE images are blurred, and why codes die

> [!MATH]
> **The optimal Gaussian decoder is an average.** Take $p(\mathbf x\mid\mathbf z)=\mathcal N(g(\mathbf z),s^2\mathbf I)$ and training images $\mathbf x_1,\dots,\mathbf x_m$. In the ELBO, $g$ appears only in $-\frac1{2s^2}\sum_i\mathbb E_{q(\mathbf z\mid\mathbf x_i)}\lVert\mathbf x_i-g(\mathbf z)\rVert^2$. Minimize for each $\mathbf z$ separately:
>
> $$g^*(\mathbf z)=\frac{\sum_iq(\mathbf z\mid\mathbf x_i)\,\mathbf x_i}{\sum_iq(\mathbf z\mid\mathbf x_i)} .$$
>
> If the codes of several images overlap at $\mathbf z$, the decoder outputs their weighted **mean**. The mean of two sharp edges in slightly different places is one soft edge. $\blacksquare$

So three things work together. The KL fee forces codes to overlap. Squared error answers an overlap with an average. And maximum likelihood, the forward $\mathrm{KL}(p_{\text{data}}\Vert p_{\text{model}})$ of P1.4, punishes a missing image far more than a strange one, so the model prefers to cover too much. Goodfellow writes that the causes are "not yet known"; since then the picture above has become the usual explanation. It also tells you the cures: a richer decoder, a better-fitting prior, a loss in feature space instead of pixel space.

The second illness is **posterior collapse**: some code units satisfy $q(z_j\mid\mathbf x)=p(z_j)$ for every $\mathbf x$. They pay no fee and carry no information. In the linear case we can say exactly which ones.

> [!MATH]
> **Which codes survive?** Let the decoder be linear with fixed noise variance $s^2$. The model is then pPCA. Let $\lambda_1\ge\lambda_2\ge\dots$ be the eigenvalues of the data covariance. By P5.6 the maximum likelihood solution has $\lVert\mathbf w_j\rVert^2=\lambda_j-s^2$ if this is positive, and $\mathbf w_j=\mathbf 0$ otherwise. So
>
> $$\text{code }j\text{ is alive}\iff\lambda_j\gt s^2 .$$
>
> Now multiply the KL term by $\beta$. Dividing the objective by $\beta$ turns $\frac1{2s^2}$ into $\frac1{2\beta s^2}$ and leaves the KL alone, which is the same problem with noise $\beta s^2$. Hence code $j$ is alive if and only if $\lambda_j\gt\beta s^2$. $\blacksquare$

Read it as economics: *a direction of variation is encoded only if it explains more than the noise the decoder already tolerates.* The pathological case is a decoder so strong (an autoregressive one, for instance) that it needs no code at all. Then everything collapses. Common remedies raise $\beta$ slowly from 0 to 1, or grant each unit a few free bits.

And what is gained over an ordinary autoencoder? The KL term packs the codes into one connected cloud around the origin. Points *between* two codes decode to something sensible, and a random draw from the prior lands in inhabited territory. Goodfellow shows the two-dimensional code of a VAE for faces: one axis became the angle of the head, the other the smile. Nobody asked for that.

#### Generative adversarial networks

A forger and a detective. The forger $G$ turns noise $\mathbf z$ into a picture $G(\mathbf z)$; call the distribution of these pictures $p_g$. The detective $D$ outputs the probability that a picture is real:

$$
\min_G\max_D\ V(D,G)=\mathbb E_{\mathbf x\sim p_{\text{data}}}\big[\log D(\mathbf x)\big]+\mathbb E_{\mathbf z\sim p_{\mathbf z}}\big[\log\big(1-D(G(\mathbf z))\big)\big].
$$

For $D$ this is ordinary logistic regression: real against fake. For $G$ it is a loss function that *learns*. Where the generator is weakest, there the discriminator will look next.

> [!MATH]
> **What the game minimizes.** *Step 1: the optimal discriminator.* Write both expectations as integrals over $\mathbf x$:
>
> $$V=\int\Big[p_{\text{data}}(\mathbf x)\log D(\mathbf x)+p_g(\mathbf x)\log\big(1-D(\mathbf x)\big)\Big]d\mathbf x .$$
>
> $D$ can be chosen freely at each $\mathbf x$, so maximize $a\log y+b\log(1-y)$ over $y\in(0,1)$, for $a,b\gt0$. The derivative $\frac ay-\frac b{1-y}$ vanishes at $y=\frac a{a+b}$, and the second derivative $-\frac a{y^2}-\frac b{(1-y)^2}$ is negative, so it is the maximum:
>
> $$D^*(\mathbf x)=\frac{p_{\text{data}}(\mathbf x)}{p_{\text{data}}(\mathbf x)+p_g(\mathbf x)} .$$
>
> *Step 2: insert it.* Let $m=\frac12(p_{\text{data}}+p_g)$, so that $D^*=\frac{p_{\text{data}}}{2m}$ and $1-D^*=\frac{p_g}{2m}$:
>
> $$\begin{aligned} V(D^*,G)&=\mathbb E_{p_{\text{data}}}\Big[\log\frac{p_{\text{data}}}{2m}\Big]+\mathbb E_{p_g}\Big[\log\frac{p_g}{2m}\Big]\\ &=\mathrm{KL}(p_{\text{data}}\Vert m)+\mathrm{KL}(p_g\Vert m)-2\log2\\ &=2\,\mathrm{JS}(p_{\text{data}}\Vert p_g)-\log4 . \end{aligned}$$
>
> *Step 3: the minimum.* The Jensen–Shannon divergence is an average of two KLs, so it is $\ge0$, and it is zero only if $p_{\text{data}}=m=p_g$. The best generator reproduces the data distribution exactly. Then $D^*=\frac12$ everywhere, and $V=-\log4\approx-1.386$. $\blacksquare$

Notice that the logit of the optimal discriminator is $\log\frac{p_{\text{data}}}{p_g}$, a **density ratio**, obtained from samples alone. This is the noise contrastive estimation of P11.5 with one change: the noise distribution has become a student.

**The loss that is actually used.** Early in training, the detective wins easily: $D(G(\mathbf z))\approx0$. Let $a$ be the logit, $D=\sigma(a)$. Then

$$
\frac{\partial}{\partial a}\log(1-\sigma(a))=-\sigma(a)\approx0,\qquad
\frac{\partial}{\partial a}\big(-\log\sigma(a)\big)=-(1-\sigma(a))\approx-1 .
$$

Under the minimax loss the forger learns nothing exactly when there is most to learn. So one lets $G$ minimize $-\mathbb E[\log D(G(\mathbf z))]$ instead: the **non-saturating** loss. The fixed point is the same, but the game is no longer zero-sum, and Goodfellow stresses that the motivation is purely practical.

**Why it is hard.** Three separate problems are often thrown into one pot.

1. *No common descent.* The equilibrium is a saddle point, not a minimum. In the game $v(a,b)=ab$ both players follow their own gradient, and in continuous time they circle around the solution forever. With finite simultaneous steps of size $\eta$ it is worse: the squared distance grows by the factor $1+\eta^2$ at each step.
2. *Mode collapse.* The theory solves $\min_G\max_D$. In practice we alternate, and if $G$ moves much faster, we are closer to $\max_D\min_G$. Against a *fixed* $D$, the best reply of $G$ is to put everything on the single point where $D$ is highest. Then $D$ learns to reject that point, $G$ jumps to the next, and so on. Variety is never rewarded within one move.
3. *No overlap, no gradient.* Real images and early fakes live on thin sheets that hardly meet. Where the supports are disjoint, $\mathrm{JS}=\log2$, whether the sheets are near or far. A perfect detective gives no directions. This motivated, after our books were written, the Wasserstein GAN, whose critic measures *how far* the mass must be moved.

> [!NOTE]
> **The DCGAN guidelines** (Radford and others, 2015), the first recipe that worked reliably on images:
>
> - strided convolutions instead of pooling in $D$, transposed convolutions in $G$ (P9.7);
> - batch normalization in both, but not in the output layer of $G$ nor in the input layer of $D$;
> - no hidden dense layers;
> - ReLU in $G$ with $\tanh$ at the output, leaky ReLU in $D$;
> - Adam with learning rate $0.0002$ and $\beta_1=0.5$: less momentum, because the target moves.
>
> Goodfellow adds dropout in the discriminator. The code space turned out to be meaningful: *man with glasses* − *man* + *woman* gives a woman with glasses.

Two extensions are worth a name. A **conditional GAN** gives the label $\mathbf y$ to both players, and learns $p(\mathbf x\mid\mathbf y)$. **LAPGAN** generates a small image first, and then lets a sequence of conditional GANs add detail, scale by scale. Human judges took up to 40% of its images for real.

Remember the heads without ears from P11.1. Squared error had decided that ears are small. A discriminator finds out within minutes that *all* real heads have them. That is the essential difference: **a fixed loss knows beforehand what matters, an adversarial loss finds out.**

> [!NOTE]
> **Can one do without the critic?** *Generative moment matching networks* compare real and generated batches through a kernel: the maximum mean discrepancy is the distance of the two mean vectors in the feature space of P3.2, and it is zero only if the distributions agree (for a characteristic kernel such as the Gaussian). No game, no saddle point. But it needs large batches, and a fixed kernel on raw pixels is a weak judge. It works better on the codes of an autoencoder.

#### Autoregressive networks

The chain rule of probability is exact, for every distribution and every order of the variables:

$$
p(\mathbf x)=\prod_{i=1}^Dp(x_i\mid x_1,\dots,x_{i-1}).
$$

Each factor is a small prediction problem with *one* output, and its normalization is trivial: a sigmoid or a softmax. The huge sum $Z$ has dissolved into $D$ tiny ones. The only question is how to build $D$ predictors without $D$ separate networks.

- **Fully visible belief network.** One logistic regression per variable: $\frac{D(D-1)}2$ weights plus $D$ biases, a convex problem, but only linear interactions.
- **NADE.** One hidden layer whose weights are *shared* among all predictors:

$$
\mathbf h_i=\sigma\big(\mathbf c+\mathbf W_{:,\lt i}\,\mathbf x_{\lt i}\big),\qquad p(x_i=1\mid\mathbf x_{\lt i})=\sigma\big(b_i+\mathbf V_{i,:}\mathbf h_i\big).
$$

> [!MATH]
> **Why NADE is cheap.** Let $\mathbf a_i=\mathbf c+\mathbf W_{:,\lt i}\mathbf x_{\lt i}$ be the input of the hidden layer. From one variable to the next, only one column is added:
>
> $$\mathbf a_{i+1}=\mathbf a_i+\mathbf W_{:,i}\,x_i .$$
>
> Each step costs $O(H)$ for $H$ hidden units, and the whole likelihood $O(DH)$, instead of $O(D^2H)$ for separate networks. $\blacksquare$

The sharing was not chosen at random. NADE imitates the first step of mean-field inference in an RBM that must fill in the missing $x_i$. What was an intractable model with a partition function becomes a tractable one with almost the same computation.

- **MADE.** Take an ordinary autoencoder and cut connections until the output $\hat x_i$ can no longer see $x_i$ or anything after it. Give each hidden unit $k$ a *degree* $m(k)\in\{1,\dots,D-1\}$: the last input it may see.

> [!MATH]
> **The masks.** Input $j$ has degree $j$, output $i$ has degree $i$. Keep the connection
>
> - input $j\to$ hidden $k$ if $m(k)\ge j$;
> - hidden $k\to$ hidden $k'$ (next layer) if $m(k')\ge m(k)$;
> - hidden $k\to$ output $i$ if $i\gt m(k)$.
>
> Along any path from input $j$ to output $i$ we have $j\le m(k)\le m(k')\lt i$. So $\hat x_i$ depends only on $x_j$ with $j\lt i$: the Jacobian $\partial\hat{\mathbf x}/\partial\mathbf x$ is strictly lower triangular, and the product of the outputs is a normalized distribution. $\blacksquare$

One forward pass gives all $D$ conditionals. The ordinary cross-entropy of an autoencoder has become an exact log-likelihood.

- **PixelRNN and PixelCNN.** For images, take the raster order, and use a recurrent network over the pixels, or a convolution whose filter is masked: zeros to the right of and below the centre, and in the first layer at the centre too. Each color value is predicted by a **softmax over 256 values**. That looks wasteful, since 200 and 201 are almost the same color, but it can express that a pixel is *either* dark *or* bright, which a Gaussian cannot. The idea is not limited to pictures. WaveNet does it with sound, and a language model (P10.5) does it with words: GPT is an autoregressive network whose conditionals are computed by a masked Transformer.

The price appears when you sample. Training is parallel, because all true pixels are known (*teacher forcing*, P10.1). Sampling is sequential: pixel 784 must wait for 783 others. And there is a fixed order, so "fill in the upper half given the lower" is awkward. The orderless version of NADE trains one network for random orders, which allows any conditional and, as a bonus, an ensemble over orders.

> [!NOTE]
> **The third exact family: normalizing flows.** If the generator $\mathbf x=g(\mathbf z)$ is *invertible*, the change of variables of P1.5 gives the density, $\ p(\mathbf x)=p_{\mathbf z}(g^{-1}(\mathbf x))\,\lvert\det\partial g^{-1}/\partial\mathbf x\rvert$ (Goodfellow's eq. 20.73). The art is to design layers with a cheap determinant. A *coupling layer* leaves half of the coordinates alone, and uses them to scale and shift the other half: a triangular Jacobian, whose determinant is a product. The price: the code must have as many dimensions as the data.

#### What each branch of the tree pays

In the first section I promised an exact bill.

| Family | Escapes $Z$ by | Gains | Pays with |
|---|---|---|---|
| RBM, DBM | not at all: estimates $\nabla\log Z$ | symmetric inference, any conditional by clamping | Markov chains in training *and* sampling |
| VAE | a normalized decoder, and a bound for the integral over $\mathbf z$ | fast sampling, an encoder, stable training | a bound gap, blur, collapse |
| GAN | no density at all | sharp samples, a learned loss | an unstable game, missing modes, no likelihood |
| Autoregressive | the chain rule | exact likelihood, simple training | sequential sampling, no code, a fixed order |
| Flow | change of variables | exact likelihood *and* fast sampling | invertible layers, no compression |
| Denoiser, diffusion | the score, in which $Z$ vanishes | quality and coverage, a plain regression loss | many network calls per sample (P11.9) |

### Step 4 — Algorithmic recipe

**One VAE update.** (1) Encode: $\boldsymbol\mu,\log\boldsymbol\sigma$. (2) Draw $\boldsymbol\epsilon$, set $\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon$. (3) Decode, take the *sum* (not the mean) of the log-likelihood over the pixels. (4) Subtract the closed-form KL. (5) Ascend. Output $\log\boldsymbol\sigma$, never $\boldsymbol\sigma$: it needs no constraint.

**One GAN update.** (1) Real batch and fake batch; one step on $D$ with $G$ frozen. (2) New noise; one step on $G$ with $-\log D(G(\mathbf z))$, letting the gradient pass through $D$ without changing it. (3) Look at samples *and* at the diversity. The loss curves tell you little: there is no number that must go down.

First, the two roads through the dice.

```python
# Block 13 — Two unbiased gradients of the same expectation, and their variances
import numpy as np
rng = np.random.default_rng(0)
n = 200000
print("mean and variance of one-sample estimates")
print("  D   true    REINFORCE         with baseline      reparameterized")
for D in (1, 10, 100):
    mu, sigma = np.zeros(D), 1.0                          # J = E||z - 1||^2, z ~ N(mu, I)
    r1, r2, r3 = [], [], []
    for _ in range(10):
        eps = rng.normal(size=(n//10, D)); z = mu + sigma*eps
        f = ((z-1)**2).sum(1)
        s = (z[:, 0]-mu[0]) / sigma**2                    # d log q / d mu_1
        r1.append(f*s); r2.append((f - 2*D)*s)            # baseline 2D = E[f]
        r3.append(2*(z[:, 0]-1))
    out = [np.concatenate(r) for r in (r1, r2, r3)]
    print(f"{D:3d}   {2*(mu[0]-1):.1f}  "
          + "  ".join(f"{r.mean():6.2f} {r.var():9.1f}" for r in out))
```

```text
mean and variance of one-sample estimates
  D   true    REINFORCE         with baseline      reparameterized
  1   -2.0   -2.01      30.5   -2.01      18.4   -2.00       4.0
 10   -2.0   -1.98     548.7   -1.99      71.1   -2.00       4.0
100   -2.0   -1.51   41309.4   -1.97     602.6   -2.00       4.0
```

All three columns estimate the same $-2$. With 100 dimensions, the variance of REINFORCE is ten thousand times that of the reparameterized gradient: even 200,000 samples leave the mean visibly wrong ($-1.51$). A baseline repairs a factor of 70. The reparameterized gradient does not notice the dimension at all, because the slope in direction 1 has nothing to do with the other 99.

Next, a VAE whose exact answer we know.

```python
# Block 14 — A linear VAE must reach the exact likelihood of probabilistic PCA
import numpy as np, torch
torch.manual_seed(0); torch.set_num_threads(1); rng = np.random.default_rng(0)
N, D, k = 2000, 6, 2
Z = rng.normal(size=(N, k)); Wt = np.linalg.qr(rng.normal(size=(D, k)))[0] * [3., 1.5]
X = Z @ Wt.T + .5*rng.normal(size=(N, D)); X -= X.mean(0)
S = X.T @ X / N; lam = np.linalg.eigvalsh(S)[::-1]
s2 = lam[k:].mean()                                       # exact ML solution of pPCA (P5.6)
exact = -.5*(D*np.log(2*np.pi) + np.log(lam[:k]).sum() + (D-k)*np.log(s2) + D)
print("exact log-likelihood of pPCA   %.4f   noise variance %.4f" % (exact, s2))

X = torch.tensor(X, dtype=torch.float32)
enc = torch.nn.Linear(D, k); logs = torch.nn.Parameter(torch.zeros(k))     # q(z|x)
dec = torch.nn.Linear(k, D); logn = torch.nn.Parameter(torch.zeros(()))    # p(x|z)
par = [*enc.parameters(), logs, *dec.parameters(), logn]
opt = torch.optim.Adam(par, .02)
sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 3000)
def terms(z, m):
    rec = (-.5*((X-dec(z))/logn.exp())**2 - logn - .5*np.log(2*np.pi)).sum(-1)
    kl = .5*(m**2 + (2*logs).exp() - 1 - 2*logs).sum(-1)  # closed-form Gaussian KL
    return rec, kl
for t in range(3000):
    m = enc(X); z = m + logs.exp()*torch.randn_like(m)    # reparameterization
    rec, kl = terms(z, m); loss = -(rec-kl).mean()
    opt.zero_grad(); loss.backward(); opt.step(); sch.step()
def bounds(shift, K):                                     # importance-weighted bound
    with torch.no_grad():
        m = enc(X)*shift; e = torch.randn(K, *m.shape); z = m + logs.exp()*e
        lw = terms(z, m)[0] + (-.5*z**2 + .5*e**2 + logs).sum(-1)
        return (torch.logsumexp(lw, 0) - np.log(K)).mean().item()
print("ELBO of the trained linear VAE %.4f   noise variance %.4f"
      % (np.mean([bounds(1., 1) for _ in range(200)]), (2*logn).exp().item()))
print("now spoil the encoder (means shrunk by 10%):")
for K, rep in ((1, 200), (10, 50), (100, 10), (1000, 2)):
    print(f"  K = {K:4d}: bound {np.mean([bounds(.9, K) for _ in range(rep)]):.3f}")
```

```text
exact log-likelihood of pPCA   -7.2482   noise variance 0.2446
ELBO of the trained linear VAE -7.2483   noise variance 0.2446
now spoil the encoder (means shrunk by 10%):
  K =    1: bound -7.472
  K =   10: bound -7.281
  K =  100: bound -7.252
  K = 1000: bound -7.249
```

The linear VAE, trained with nothing but noisy gradients, reaches the exact likelihood of pPCA to four digits, and finds the noise variance too. Here the true posterior is Gaussian with a covariance that does not depend on $\mathbf x$, so $q$ can match it and the bound is tight. The second half spoils the encoder on purpose. The ELBO falls by 0.22 nats, although the *model* is unchanged: this is the amortization gap. A thousand importance samples recover nearly all of it.

Now a nonlinear VAE on handwritten digits, with the KL term weighted by $\beta$.

```python
# Block 15 — A nonlinear VAE on 8 x 8 digits: what the KL term buys and costs
import numpy as np, torch
from torch import nn
from sklearn.datasets import load_digits
torch.set_num_threads(1)
X = torch.tensor(load_digits().data / 16, dtype=torch.float32)
bce_all = nn.functional.binary_cross_entropy_with_logits
torch.manual_seed(0); X = (X > .5).float()[torch.randperm(len(X))]
Xtr, Xte = X[:1500], X[1500:]
def run(beta, k=16, steps=2000):
    torch.manual_seed(0)
    enc = nn.Sequential(nn.Linear(64, 200), nn.ReLU(), nn.Linear(200, 2*k))
    dec = nn.Sequential(nn.Linear(k, 200), nn.ReLU(), nn.Linear(200, 64))
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], 1e-3, weight_decay=1e-5)
    bce = lambda z, x: bce_all(dec(z), x.expand(*z.shape[:-1], 64),
                               reduction="none").sum(-1)
    for t in range(steps):
        x = Xtr[torch.randint(1500, (128,))]
        m, ls = enc(x).chunk(2, -1); z = m + ls.exp()*torch.randn_like(m)
        kl = .5*(m**2 + (2*ls).exp() - 1 - 2*ls)
        loss = (bce(z, x) + beta*kl.sum(1)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        m, ls = enc(Xte).chunk(2, -1); e = torch.randn(200, *m.shape); z = m + ls.exp()*e
        kl = .5*(m**2 + (2*ls).exp() - 1 - 2*ls); rec = bce(z, Xte)
        lw = -rec + (-.5*z**2 + .5*e**2 + ls).sum(-1)
        iw = (torch.logsumexp(lw, 0) - np.log(200)).mean()
        px = torch.sigmoid(dec(torch.randn(2000, k)))     # images decoded from the PRIOR
        near = torch.cdist((px > .5).float(), Xtr, p=1).min(1).values.mean()
    R, K, act = rec.mean(), kl.sum(1).mean(), (kl.mean(0) > .05).sum()
    print(f"{beta:4.2f}      {R:5.1f}       {K:5.1f}   {-R-K:6.1f}     {iw:6.1f}"
          f"       {act:2d}/{k}      {near:.1f}")
print("beta  reconstruction   KL     ELBO   log p(x) ~  active  distance of samples")
for beta in (.01, 1., 4.): run(beta)
with torch.no_grad():
    d = torch.cdist(Xte, Xtr, p=1).min(1).values.mean()
print("distance = pixels to the nearest training image; held-out real images: %.1f" % d)
```

```text
beta  reconstruction   KL     ELBO   log p(x) ~  active  distance of samples
0.01        3.1        75.7    -78.8      -72.6       16/16      6.9
1.00       11.2         7.3    -18.5      -17.5       14/16      3.7
4.00       24.5         0.1    -24.5      -24.0        0/16      3.4
distance = pixels to the nearest training image; held-out real images: 3.0
```

Read the three rows as three characters.

- $\beta=0.01$, *the hoarder.* Excellent reconstruction (3.1 nats), enormous codes (75.7 nats). As a density model it is hopeless ($-72.6$), and pictures decoded from the prior are far from any digit (6.9 pixels): the codes live where the prior never goes.
- $\beta=1$, *the honest one.* By far the best likelihood.
- $\beta=4$, *the miser.* No unit is active. The decoder ignores $\mathbf z$ and prints the same average picture every time. And now look at the last column: 3.4 pixels, the *best* score of the three! One plausible picture repeated 2000 times passes a test that looks only at the quality of single samples. Keep this in mind for P11.9.

Then the theory of GANs in numbers.

```python
# Block 16 — GAN theory in numbers: D*, Jensen-Shannon, saturation, and the endless circle
import numpy as np
x = np.linspace(-12, 12, 48001); dx = x[1]-x[0]
N = lambda m, s=1.: np.exp(-(x-m)**2/(2*s*s)) / (s*np.sqrt(2*np.pi))
KL = lambda p, q: np.sum(p * np.log(p/q))*dx
pd = .5*N(-2) + .5*N(2)
print("generator     V(D*,G)   2 JS - ln 4")
for name, pg in (("N(0,1)", N(0)), ("one mode", N(2)), ("perfect", pd)):
    m = (pd+pg)/2; Dstar, oneminus = pd/(pd+pg), pg/(pd+pg)
    val = np.sum(pd*np.log(Dstar) + pg*np.log(oneminus))*dx
    js = .5*KL(pd, m) + .5*KL(pg, m)
    print(f"{name:12s} {val:8.4f}   {2*js - np.log(4):8.4f}")
print("\nD(G(z))   slope of log(1-D)   slope of -log D   (with respect to the logit a)")
for D in (.5, .01, 1e-4):
    print(f"{D:7.4f}   {-D:12.4f}   {-(1-D):18.4f}")
print("\nGame v(a,b) = ab, start (1,0), step 0.1: distance from the equilibrium")
sim, alt = np.array([1., 0.]), np.array([1., 0.])
for t in range(1, 1001):
    sim = sim + .1*np.array([-sim[1], sim[0]])
    alt[0] -= .1*alt[1]; alt[1] += .1*alt[0]
    if t in (10, 100, 1000):
        a, b = np.linalg.norm(sim), np.linalg.norm(alt)
        print(f"  step {t:4d}: simultaneous {a:8.3f}   alternating {b:.3f}")
```

```text
generator     V(D*,G)   2 JS - ln 4
N(0,1)        -0.9354    -0.9354
one mode      -0.9969    -0.9969
perfect       -1.3863    -1.3863

D(G(z))   slope of log(1-D)   slope of -log D   (with respect to the logit a)
 0.5000        -0.5000              -0.5000
 0.0100        -0.0100              -0.9900
 0.0001        -0.0001              -0.9999

Game v(a,b) = ab, start (1,0), step 0.1: distance from the equilibrium
  step   10: simultaneous    1.051   alternating 1.024
  step  100: simultaneous    1.645   alternating 1.023
  step 1000: simultaneous  144.773   alternating 0.980
```

The identity $V(D^*,G)=2\,\mathrm{JS}-\log4$ holds to all digits. At $D(G(\mathbf z))=10^{-4}$ the minimax gradient has practically vanished, the non-saturating one is at full strength. And the tiny game $v=ab$ shows problem 1: simultaneous steps spiral outwards, alternating steps circle, and neither arrives.

Finally a real GAN, small enough to see all its modes.

```python
# Block 17 — Mode collapse on a ring of eight Gaussians, and what triggers it
import numpy as np, torch
from torch import nn
torch.manual_seed(0); torch.set_num_threads(1)
ang = torch.arange(8)*np.pi/4; C = 2*torch.stack([ang.cos(), ang.sin()], 1)
R, B = 3, 128                                             # three seeds, side by side
real = lambda: C[torch.randint(8, (R, B))] + .05*torch.randn(R, B, 2)
noise = lambda: torch.randn(R, B, 2)
softplus = nn.functional.softplus                         # softplus(-a) = -log sigma(a)
class Nets(nn.Module):                                    # R separate three-layer networks
    def __init__(s, sizes, slope):
        super().__init__(); s.slope, pairs = slope, list(zip(sizes, sizes[1:]))
        s.W = nn.ParameterList([torch.randn(R, a, b)*(2/a)**.5 for a, b in pairs])
        s.b = nn.ParameterList([torch.zeros(R, 1, b) for a, b in pairs])
    def forward(s, x):
        for i in range(3):
            x = torch.baddbmm(s.b[i], x, s.W[i])
            if i < 2: x = nn.functional.leaky_relu(x, s.slope)
        return x
def run(g_steps, rounds):
    G, D = Nets([2, 64, 64, 2], 0.), Nets([2, 64, 64, 1], .2)
    og, od = [torch.optim.Adam(n.parameters(), 1e-3, (.5, .999)) for n in (G, D)]
    for t in range(rounds):
        x, f = real(), G(noise()).detach()                # one step of the discriminator
        ld = (softplus(-D(x)) + softplus(D(f))).mean((1, 2)).sum()
        od.zero_grad(); ld.backward(); od.step()
        for _ in range(g_steps):                          # non-saturating loss -log D(G(z))
            lg = softplus(-D(G(noise()))).mean((1, 2)).sum()
            og.zero_grad(); lg.backward(); og.step()
    with torch.no_grad():
        x = torch.cat([G(noise()) for _ in range(30)], 1)
        d, j = torch.cdist(x, C[None]).min(2)
    share = torch.stack([(j == k).float().mean(1) for k in range(8)], 1)
    print(f"{g_steps:2d} generator steps per discriminator step: modes with >1% of samples:"
          f" {(share > .01).sum(1).tolist()} of 8\n   spread (data: 2.00)"
          f" {x.std(1).norm(dim=1).numpy().round(2)}, share within 5 s.d. of a mode"
          f" {(d < .25).float().mean(1).numpy().round(2)}")
run(1, 2500); run(5, 800); run(20, 250)
```

```text
 1 generator steps per discriminator step: modes with >1% of samples: [8, 8, 8] of 8
   spread (data: 2.00) [1.98 1.98 2.01], share within 5 s.d. of a mode [0.78 0.79 0.83]
 5 generator steps per discriminator step: modes with >1% of samples: [8, 3, 6] of 8
   spread (data: 2.00) [2.46 2.98 2.42], share within 5 s.d. of a mode [0.09 0.09 0.11]
20 generator steps per discriminator step: modes with >1% of samples: [4, 2, 3] of 8
   spread (data: 2.00) [0.11 1.23 1.27], share within 5 s.d. of a mode [0.   0.11 0.09]
```

With one generator step per discriminator step, all eight modes are found with every seed. Let the generator run ahead, five or twenty steps against a discriminator that stands still, and modes disappear: with twenty steps only 2 to 4 of 8 receive samples, and hardly any sample lies near a mode. That is $\max_D\min_G$ in action.

And the quiet competitor: MADE on the bars and stripes of P11.4.

```python
# Block 18 — MADE: one masked network, nine conditionals, an exactly normalized likelihood
import numpy as np, torch
from itertools import product
torch.manual_seed(0); torch.set_num_threads(1)
V = torch.tensor(list(product((0., 1.), repeat=9)))
D = torch.tensor(sorted({tuple(np.repeat(b, 3)) for b in product((0., 1.), repeat=3)}
                 | {tuple(np.tile(b, 3)) for b in product((0., 1.), repeat=3)})).float()
nh, d = 60, 9
m_in = torch.arange(1, d+1); m_h = torch.arange(nh) % (d-1) + 1           # degrees 1..8
M1 = (m_h[:, None] >= m_in[None]).float()                 # hidden k sees inputs <= m(k)
M2 = (m_in[:, None] > m_h[None]).float()                  # output i sees hiddens <  i
W1, W2 = [torch.nn.Parameter(.1*torch.randn(*M.shape)) for M in (M1, M2)]
b1, b2 = torch.nn.Parameter(torch.zeros(nh)), torch.nn.Parameter(torch.zeros(d))
logits = lambda x: torch.tanh(x @ (W1*M1).T + b1) @ (W2*M2).T + b2
logp = lambda x: (x*logits(x) - torch.nn.functional.softplus(logits(x))).sum(1)
J = torch.autograd.functional.jacobian(lambda x: logits(x), torch.rand(9))
print("output i depends on input j >= i:", bool(J.triu().abs().max() > 0))
print("sum of p(v) over all 512 images before training: %.6f" % logp(V).exp().sum().item())
opt = torch.optim.Adam([W1, W2, b1, b2], .02)
for t in range(3000):
    loss = -logp(D).mean(); opt.zero_grad(); loss.backward(); opt.step()
print("after training: sum %.6f, mean log-likelihood %.4f, optimum %.4f"
      % (logp(V).exp().sum().item(), logp(D).mean().item(), -np.log(14)))
x = torch.zeros(2000, 9)
for i in range(9):                                        # sampling is sequential: 9 passes
    x[:, i] = (torch.rand(2000) < torch.sigmoid(logits(x)[:, i])).float()
print("share of 2000 samples that are bars or stripes: %.3f"
      % (torch.cdist(x, D).min(1).values < .5).float().mean().item())
```

```text
output i depends on input j >= i: False
sum of p(v) over all 512 images before training: 1.000000
after training: sum 1.000000, mean log-likelihood -2.6391, optimum -2.6391
share of 2000 samples that are bars or stripes: 1.000
```

The masks do what the proof says: no output sees its own input, and the 512 probabilities sum to one *before any training*. After training, the log-likelihood reaches the optimum $-\log14=-2.6391$, which neither CD nor PCD could do in P11.4. Every one of the 2000 samples is a bar or a stripe. No $Z$, no chain, no game.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §20.9–20.10 | Elsewhere in our library | After the books |
|---|---|---|---|
| Gradients through dice | both estimators, optimal baseline | Part 12: policy gradients | Gumbel-softmax |
| VAE | bound, blur, IWAE, the face manifold | Bishop §10.1 and Murphy §21 for the bound; Bengio §8 for its ancestor | $\beta$-VAE, discrete codes, VAE as the first stage of image generators |
| GAN | game, non-convergence, DCGAN, LAPGAN | P11.5: NCE | Wasserstein, spectral normalization, StyleGAN |
| Autoregressive | FVBN, NADE, **best** on parameter sharing | P10.5: language models | MADE, PixelCNN, WaveNet, GPT |
| Directed versus undirected | history in §20.10 | Murphy §28.2.1: why directed models were thought to be too slow | — |

Murphy's sentence of 2012 is instructive. Inference in deep directed models is "intractable", hence learning is slow. True for *exact* inference. One year later the encoder replaced it by a network that is wrong by a controlled amount.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"The discriminator's loss went to zero, training is going well."** It is going badly. A perfect detective has nothing to teach. In a healthy GAN, $D$ stays uncertain, and its loss hovers somewhere between 0 and $\log4$.

And one more, which costs beginners whole weekends.

> [!PITFALL]
> **Averaging the reconstruction over pixels, but summing the KL over codes.** With $D=784$ pixels you have silently set $\beta=784$. Every code unit dies, and all samples look like the mean digit. Sum both, or average both over the same number.

Check yourself.

> [!CHECKPOINT]
> **Q (exit test).** Why is the reparameterization trick needed in a VAE, and exactly where? Why is it not needed for the decoder?
> **A.** In $\mathbb E_{q_{\boldsymbol\phi}(\mathbf z\mid\mathbf x)}[\log p_{\boldsymbol\theta}(\mathbf x\mid\mathbf z)]$ the distribution itself depends on $\boldsymbol\phi$. After sampling, $\mathbf z$ is just a number, and the path from the loss to $\boldsymbol\phi$ is cut. Writing $\mathbf z=\boldsymbol\mu_{\boldsymbol\phi}+\boldsymbol\sigma_{\boldsymbol\phi}\odot\boldsymbol\epsilon$ moves the randomness into an input that does not depend on $\boldsymbol\phi$, and the path is restored. $\boldsymbol\theta$ appears only inside the expectation, so $\nabla_{\boldsymbol\theta}$ can be exchanged with $\mathbb E_q$ directly. REINFORCE would also be unbiased for $\boldsymbol\phi$, but its variance grows with the dimension.

---
## P11.9 — Sampling & Evaluating Generative Models

### Step 1 — Intuition

Two questions are left, and both sound easier than they are.

*How do I draw a picture from a denoiser?* A denoising autoencoder was trained to clean, not to invent. But think of a sculptor who can only remove the dirt from a figure. Give them a figure, throw a little mud at it, let them clean it. The result is a slightly *different* figure, because under the mud not everything was visible and they had to guess. Repeat. The figure wanders through the whole museum of possible figures. The sculptor has become an artist without noticing.

*How do I know whether my generator is good?* A student hands in ten perfect essays. Is the student brilliant, or did they copy? Another one hands in clumsy essays, but on every topic you can think of. Who understood more? There is no single grade that answers both questions. This module shows how people were fooled, and how you can avoid it.

### Step 2 — Visual mental model

```text
   PSEUDO-GIBBS SAMPLING FROM A DENOISER

     x0 --corrupt--> x~0 --sample p(x|x~)--> x1 --corrupt--> x~1 --sample--> x2 ...

     little noise:  each x~ has one plausible origin      -> safe, never leaves the mode
     much noise:    each x~ could come from many places   -> bold, but a hard guess


   THREE PROPERTIES THAT ARE NOT THE SAME

                       good samples            high likelihood          covers all modes
   memorized images        yes                       no                       (yes)
   99% garbage              no                       yes                       yes
   one perfect face        yes                       no                        no
```

### Step 3 — Full development

#### A denoiser defines a Markov chain

Let $C(\tilde{\mathbf x}\mid\mathbf x)$ be the corruption, and suppose the denoiser outputs a *distribution* $p(\mathbf x\mid\tilde{\mathbf x})$, not only a point. Alternate the two.

> [!MATH]
> **Theorem (Bengio and others, 2013).** If the denoiser is exact, that is, $p(\mathbf x\mid\tilde{\mathbf x})$ is the true conditional of the joint distribution $p_{\text{data}}(\mathbf x)\,C(\tilde{\mathbf x}\mid\mathbf x)$, then $p_{\text{data}}$ is a stationary distribution of the chain $\mathbf x\to\tilde{\mathbf x}\to\mathbf x'$.
>
> **Proof.** The transition is $T(\mathbf x'\mid\mathbf x)=\sum_{\tilde{\mathbf x}}C(\tilde{\mathbf x}\mid\mathbf x)\,p(\mathbf x'\mid\tilde{\mathbf x})$. Let $\tilde p(\tilde{\mathbf x})$ be the marginal of the corrupted data. Bayes' rule says $p_{\text{data}}(\mathbf x)\,C(\tilde{\mathbf x}\mid\mathbf x)=\tilde p(\tilde{\mathbf x})\,p(\mathbf x\mid\tilde{\mathbf x})$, so
>
> $$p_{\text{data}}(\mathbf x)\,T(\mathbf x'\mid\mathbf x)=\sum_{\tilde{\mathbf x}}\tilde p(\tilde{\mathbf x})\,p(\mathbf x\mid\tilde{\mathbf x})\,p(\mathbf x'\mid\tilde{\mathbf x}).$$
>
> The right side does not change when $\mathbf x$ and $\mathbf x'$ are exchanged. That is **detailed balance** (P6.10), and it implies stationarity. If the noise can connect any two states in finitely many steps, the stationary distribution is unique. $\blacksquare$

This is simply a Gibbs sampler on the pair $(\mathbf x,\tilde{\mathbf x})$. Why *pseudo*-Gibbs? Because a trained network gives conditionals that need not belong to any common joint distribution. Then detailed balance fails, and one only hopes that a good denoiser has a good stationary distribution. The theorem supports the hope: it is consistent, the better the denoiser, the better the chain.

*In practice, with squared error and Gaussian noise:* add noise, apply the network, and then add noise **again**, with a variance equal to the mean squared reconstruction error. If you forget the second noise, you sample only means, and the chain shrinks toward a few points.

**The dilemma of the noise level.** With little noise, each corrupted point has one plausible origin. The guess is easy, and the chain hardly moves. With much noise, the chain jumps freely, but now $p(\mathbf x\mid\tilde{\mathbf x})$ has many modes, and a network with independent outputs cannot express "either a 3 or an 8, but not half of each". You met the same dilemma in P11.2 with the score. P11.10 resolves both.

Three refinements from Goodfellow §20.11–20.12:

- **Walk-back training.** Start at a training example, run the chain for several steps, and train the denoiser to return from wherever it has gone. This removes spurious modes far from the data. It is to denoising what CD$_k$ is to CD$_1$.
- **Clamping.** To complete an image, keep the observed pixels fixed in each step, and resample only the free ones.
- **Generative stochastic networks (GSNs)** add a hidden state to the chain: $\mathbf h_k\sim p(\mathbf h_k\mid\mathbf h_{k-1},\mathbf x_{k-1})$, $\ \mathbf x_k\sim p(\mathbf x_k\mid\mathbf h_k)$. The model *is* the chain. Nobody ever writes down a formula for $p(\mathbf x)$; it exists only as the stationary distribution. In the tree at the beginning of this Part, that was the branch "implicit, Markov chain".

The second way from a denoiser to samples uses the score. **Langevin dynamics** needs nothing else. It is the Hamiltonian Monte Carlo of P6.10 with a single step per momentum draw and without the accept–reject test:

$$
\mathbf x\leftarrow\mathbf x+\frac\eta2\,\nabla_{\mathbf x}\log p(\mathbf x)+\sqrt\eta\,\boldsymbol\epsilon,\qquad
\nabla_{\mathbf x}\log p_\sigma(\mathbf x)=\frac{\mathbf r(\mathbf x)-\mathbf x}{\sigma^2}.
$$

#### How to sample from everything else

| Model | Procedure | What goes wrong |
|---|---|---|
| RBM, DBM | long Gibbs chain from a *fresh* start | the chain stays in one mode |
| DBN | Gibbs in the top pair, then one pass down | the same, but at a more abstract level, where mixing is easier |
| VAE | $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$, decode | the prior does not match the aggregated posterior |
| GAN | $\mathbf z\sim p_{\mathbf z}$, generate | missing modes |
| Autoregressive | one variable after another | early mistakes are never corrected |
| DAE, GSN | corrupt, denoise, repeat | slow mixing, wrong stationary distribution |

> [!WARNING]
> For a VAE or an RBM people often show the *mean* of $p(\mathbf x\mid\mathbf h)$ instead of a sample. It looks nicer, since the pixel noise is gone. It is honest only if you say so.

#### Likelihood and sample quality are different things

Theis, van den Oord and Bethge (2015) collected the traps. The core is two small constructions.

> [!MATH]
> **High likelihood, terrible samples.** Let $p$ be an excellent model and $n$ be white noise. Consider $q=0.01\,p+0.99\,n$. For every $\mathbf x$,
>
> $$\log q(\mathbf x)\ \ge\ \log\big(0.01\,p(\mathbf x)\big)=\log p(\mathbf x)-\log100\approx\log p(\mathbf x)-4.61 .$$
>
> So 99 of 100 samples are garbage, and the log-likelihood falls by *at most* 4.61 nats. Good models of small color images differ by hundreds of nats, because the log-likelihood grows with the number of pixels. The constant 4.61 does not. Nobody would notice.
>
> **Terrible likelihood, perfect samples.** Store the $m$ training images and emit one of them at random, plus invisible noise: $q=\frac1m\sum_i\mathcal N(\mathbf x_i,s^2\mathbf I)$ with a tiny $s$. Each sample is a real photograph. A test image at distance $d$ from its nearest neighbour has $\log q\approx-\frac{d^2}{2s^2}-D\log s+\dots$, which goes to $-\infty$ as $s\to0$. $\blacksquare$

Goodfellow's version: a model of cats and dogs that reproduces the training dogs has overfitted (it copies) *and* underfitted (no cats). Yet a human who looks at single pictures is delighted.

Why does the criterion matter so much? Because of the direction of the KL divergence (P1.4). Maximum likelihood minimizes $\mathrm{KL}(p_{\text{data}}\Vert p_{\text{model}})$, which punishes *missing* modes. Judging samples is closer to $\mathrm{KL}(p_{\text{model}}\Vert p_{\text{data}})$, which punishes *strange samples* and forgives missing modes. An imperfect model must choose. So: **evaluate for the purpose you have.** Compression and anomaly detection need likelihood. Illustration needs samples. Feature learning needs neither: train a linear classifier on the codes.

#### The traps of the likelihood itself

- **The units of a density.** Multiply all pixels by $0.1$. In $D$ dimensions every density is multiplied by $10^D$, and the log-likelihood rises by $2.3\,D$ nats. For MNIST that is 1805 nats, for nothing. Never compare across different preprocessing.

> [!MATH]
> **Discrete pixels, continuous models.** Pixels are integers $0,\dots,255$. A density may put a narrow spike on each integer, and its log-likelihood grows without limit. The cure is **uniform dequantization**: add $\mathbf u\sim U[0,1)^D$. Let $P(\mathbf x)=\int_{[0,1)^D}p(\mathbf x+\mathbf u)\,d\mathbf u$ be the discrete model that belongs to the density $p$. By Jensen,
>
> $$\mathbb E_{\mathbf u}\big[\log p(\mathbf x+\mathbf u)\big]\ \le\ \log\int_{[0,1)^D}p(\mathbf x+\mathbf u)\,d\mathbf u=\log P(\mathbf x)\ \le\ 0 .$$
>
> So the reported number is now a *lower bound* on a true log-probability, and nobody can cheat. Divide by $-D\log2$ to get **bits per dimension**. $\blacksquare$

- **Binarization.** A threshold at $0.5$, one fixed random draw, or a new random draw for every epoch: these are three different data sets, with very different likelihoods.
- **Constant pixels.** A real-valued model of MNIST gains without limit by giving the black border a variance near zero. An impressive number, a useless achievement.
- **Bounds against estimates.** If A reports an ELBO and B an AIS estimate, then A is a lower bound, and B is probably too high (P11.5). The comparison tells you nothing.

#### Parzen windows: a ruler made of rubber

GANs give no likelihood. For a while, people drew samples from the generator, put a Gaussian on each one, chose the width on validation data, and reported the likelihood of the test set under this **Parzen window** (P3.1). It fails in high dimension for a familiar reason. Even many thousands of samples do not fill the space (P1.3). The estimate is far below the true value, and, much worse, the *ranking* is wrong.

What does a Parzen score reward? Samples that are close, *on average*, to many test images. That is what an average image is. So a model that emits cluster centres beats the real data. The block below demonstrates it.

#### Inception score and its relatives

Take a classifier trained on a large labeled data set (the Inception network). For a good set of images, each image should be recognized clearly, so $p(y\mid\mathbf x)$ is sharp, and the classes should vary, so $p(y)=\mathbb E_{\mathbf x}\,p(y\mid\mathbf x)$ is broad:

$$
\mathrm{IS}=\exp\Big(\mathbb E_{\mathbf x\sim p_g}\,\mathrm{KL}\big(p(y\mid\mathbf x)\,\Vert\,p(y)\big)\Big).
$$

> [!MATH]
> **What it really measures.** The exponent is the mutual information between an image and its predicted label:
>
> $$\mathbb E_{\mathbf x}\,\mathrm{KL}\big(p(y\mid\mathbf x)\Vert p(y)\big)=H[y]-H[y\mid\mathbf x]=I(\mathbf x;y).$$
>
> With $K$ classes, $0\le I\le\log K$, hence $1\le\mathrm{IS}\le K$. $\blacksquare$

It agrees reasonably well with human judgement. But look at what is absent: **the real data do not appear in the formula.** One perfect picture per class gives the maximal score. Diversity *within* a class is invisible. And the classifier judges only what it was trained to see.

The **Fréchet inception distance** (2017, after our books) repairs the main defect. It fits a Gaussian to the network's features of real and of generated images, and compares the two:

$$
\mathrm{FID}=\lVert\boldsymbol\mu_r-\boldsymbol\mu_g\rVert^2+\operatorname{tr}\big(\boldsymbol\Sigma_r+\boldsymbol\Sigma_g-2(\boldsymbol\Sigma_r\boldsymbol\Sigma_g)^{1/2}\big).
$$

Lower is better. It notices missing variety. It is biased for small sample sizes, and it still does not notice copying.

> [!TEACHER NOTE]
> The popular test for copying, "here are the nearest training images in pixel distance", is weaker than it looks. Shift a stolen photograph by two pixels, and its nearest neighbour in Euclidean distance may be a completely different image. Search in feature space, and compare the likelihood of training and test data wherever you have one.

### Step 4 — Algorithmic recipe

**Reporting a generative model honestly.**

1. Say what the model is *for*, and choose the measure for that purpose.
2. Likelihood: in bits per dimension, with preprocessing, binarization and type (exact, bound, estimate) stated.
3. Samples: random, not chosen by hand; many of them; next to real images.
4. Diversity: FID, or count the modes where you know them.
5. Copying: neighbours in feature space; train–test gap.
6. Usefulness: a small classifier on the codes, or a classifier trained on generated and tested on real data.

First, the denoiser as a sampler, in a world with 512 images where the ideal denoiser and the stationary distribution can be computed exactly.

```python
# Block 19 — A denoiser is a sampler: the chain 'corrupt, then denoise'
import numpy as np
from itertools import product
V = np.array(list(product((0, 1), repeat=9)))
bars = {tuple(np.repeat(b, 3)) for b in product((0, 1), repeat=3)}
bars |= {tuple(np.tile(b, 3)) for b in product((0, 1), repeat=3)}
p = np.array([tuple(v) in bars for v in V]) * (1. + np.arange(512) % 3); p /= p.sum()
ham = (V[:, None] != V[None]).sum(-1)
print("flip   |stationary - p_data|   steps until the start is forgotten")
for q in (.02, .1, .3):
    C = q**ham * (1-q)**(9-ham)                           # corruption C(x~ | x)
    R = p[:, None]*C; R = (R / R.sum(0)).T                # ideal denoiser p(x | x~)
    T = C @ R                                             # one step of the chain
    pi = np.linalg.matrix_power(T, 2**20)[0]
    ev = np.sort(np.abs(np.linalg.eigvals(T)))[::-1]
    print(f"{q:.2f}   {np.abs(pi-p).sum():.1e}                 {-1/np.log(ev[1]):6.1f}")
```

```text
flip   |stationary - p_data|   steps until the start is forgotten
0.02   3.4e-10                  190.1
0.10   4.1e-10                    8.3
0.30   3.6e-10                    0.9
```

For every noise level the stationary distribution is the data distribution: the theorem. But the speed is another matter. With 2% of the pixels flipped, the chain needs about 190 steps to forget where it started, with 30% less than one. In this toy world we could afford the ideal denoiser. A real network would pay for the third row with a much harder learning problem.

And now the three ways to be fooled.

```python
# Block 20 — Three ways to be fooled when evaluating a generative model
import numpy as np
from sklearn.datasets import load_digits
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
rng = np.random.default_rng(0); lse = np.logaddexp.reduce
X, y = load_digits(return_X_y=True)
X = X/16 + rng.uniform(0, 1/16, X.shape)                  # dequantized
i = rng.permutation(len(X)); tr, te = i[:1200], i[1200:]
# 1. A model that emits garbage 99% of the time loses at most ln 100 nats
good = GaussianMixture(10, reg_covar=1e-3, random_state=0).fit(X[tr])
lg = good.score_samples(X[te])
ln = np.full(len(te), -64*np.log(17/16))                  # uniform noise on the cube
mix = np.logaddexp(np.log(.01) + lg, np.log(.99) + ln)
print("1. good model %.1f nats, 99%% garbage %.1f nats, difference %.2f, ln 100 = %.2f"
      % (lg.mean(), mix.mean(), (lg-mix).mean(), np.log(100)))
# 2. Parzen windows: centroids beat real images as 'samples of the model'
def parzen(S, T):
    d = ((T[:, None]-S[None])**2).sum(-1); best = -np.inf
    for h in (.05, .08, .1, .13, .16, .2, .25, .3):
        lp = lse(-d/(2*h*h), axis=1) - np.log(len(S)) - 32*np.log(2*np.pi*h*h)
        best = max(best, lp.mean())
    return best
real = X[tr[:200]]
cent = KMeans(200, n_init=1, random_state=0).fit(X[tr]).cluster_centers_
print("2. Parzen score of 200 'samples': real images %.1f, k-means centroids %.1f"
      % (parzen(real, X[te]), parzen(cent, X[te])))
# 3. Inception score: exp E KL(p(y|x) || p(y)), with a classifier in the role of Inception
clf = LogisticRegression(max_iter=3000, C=10).fit(X[tr], y[tr])
def IS(S):
    p = clf.predict_proba(S) + 1e-12; return np.exp((p*np.log(p/p.mean(0))).sum(1).mean())
ten = np.array([X[tr][y[tr] == c][0] for c in range(10)])
sets = {"real test images": X[te], "ten memorized images": np.tile(ten, (60, 1)),
        "one class only": X[te][y[te] == 3], "uniform noise": rng.uniform(0, 1, (600, 64))}
print("3. Inception-type score, at most 10:")
for k, v in sets.items(): print(f"   {k:20s} {IS(v):.1f}")
```

```text
1. good model 56.9 nats, 99% garbage 53.0 nats, difference 3.91, ln 100 = 4.61
2. Parzen score of 200 'samples': real images 14.6, k-means centroids 26.3
3. Inception-type score, at most 10:
   real test images     8.7
   ten memorized images 9.7
   one class only       1.2
   uniform noise        2.6
```

1. A model that prints garbage 99 times out of 100 loses 3.9 nats, less than the theoretical maximum $\log100$: on a few strange test images the noise component even helps.
2. Real images as "samples of a model" get a Parzen score of 14.6. Cluster centres, blurred averages that nobody would call good samples, get 26.3. *By this measure, averages are better than reality.*
3. Ten memorized images score 9.7, higher than 597 real test images with 8.7. The score does detect a missing variety of classes (1.2) and noise (2.6).

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §20.11–20.14 | Elsewhere in our library | After the books |
|---|---|---|---|
| Sampling from denoisers | **best**: chain, clamping, walk-back, GSN | P6.10: detailed balance | score-based models |
| Diffusion inversion | one page in §20.13, with the right argument | P11.2, P11.5 | the leading family for images |
| AIS pitfalls | §18.7, §20.14 | Murphy §24.6.2 | — |
| Preprocessing traps | **best** | P1.5: densities and units | bits per dimension as a standard |
| Parzen windows | — | P3.1; Murphy §14.7.2; Bishop §2.5.1 | Theis and others |
| Inception score, FID | — | P1.4: mutual information | standard, with known defects |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Our model has the best FID, so it is the best model."** For *this* data set, this feature network, this number of samples, and this purpose. Change one, and the ranking may change. A single number invites you to optimize the number.

Check yourself.

> [!CHECKPOINT]
> **Q.** A friend's VAE has a better ELBO than yours. Your samples look sharper. Your friend concludes that your model must be overfitted. Right?
> **A.** Not necessarily. Quality of samples and likelihood are largely independent. Your model may be sharper because it covers fewer modes, or has a less noisy decoder, or because the two bounds differ in tightness. To check for overfitting, compare the same quantity on training and test data. To compare the models, compute importance-weighted bounds with many samples on the same preprocessed test set, and compare the diversity of the samples too.

---
## P11.10 — Global Optimization, Continuation, Curriculum & Open Questions

### Step 1 — Intuition

You have lost your keys in a landscape of a thousand hollows, at night. If you walk downhill from where you stand, you end in the nearest hollow. Now imagine the same landscape under a deep layer of snow. The small hollows have vanished. Only the one great valley is still visible. Walk down to its bottom. Then let the snow melt slowly, and keep walking downhill while the details come back. You will probably end in one of the deep hollows *of the great valley*.

That is a **continuation method**: solve an easy, blurred version of the problem first, and follow the solution while the problem turns into the real one.

Once you know the pattern, you see it everywhere. A good school teaches addition before algebra. Pretraining solves an easy problem before the hard one. And the noise ladder, which makes modern image generators work, is literally a landscape under melting snow.

### Step 2 — Visual mental model

```text
   blur large   \                                     /     one valley: any start will do
                 `-.___                         ___.-'
                       `---.____     ____.---'
                                `-o-'
                                  |  follow the minimum
   blur medium  \    _            v           _    /
                 \__/ `-._             _.-' \___/
                          `-.__   __.-'
                               `o'
                                |
   blur zero    \  /\  /\       v      /\  /\  /         many valleys, but we stand
                 \/  \/  \  /\    /\  /  \/  \/          in the right one
                          \/  \  /  \/
                               \o/
```

### Step 3 — Full development

#### Continuation by blurring

P8.6 introduced the idea in two paragraphs, as one optimization trick among others. Here it gets its theory, and its second career. We want to minimize a difficult $J(\boldsymbol\theta)$. Build a family of functions $J^{(0)},J^{(1)},\dots,J^{(n)}=J$ of increasing difficulty, and start each minimization at the solution of the one before. The classical family is the convolution with a Gaussian:

$$
J^{(i)}(\boldsymbol\theta)=\mathbb E_{\boldsymbol\theta'\sim\mathcal N(\boldsymbol\theta,\,\sigma_i^2\mathbf I)}\big[J(\boldsymbol\theta')\big],\qquad\sigma_0\gt\sigma_1\gt\dots\gt\sigma_n=0 .
$$

> [!MATH]
> **Why blurring removes the small hollows first.** Take one wave, $J(\theta)=\cos(\omega\theta)$. With $\theta'=\theta+\sigma\epsilon$,
>
> $$\mathbb E\big[\cos(\omega\theta+\omega\sigma\epsilon)\big]=\cos(\omega\theta)\,\mathbb E[\cos(\omega\sigma\epsilon)]-\sin(\omega\theta)\,\mathbb E[\sin(\omega\sigma\epsilon)]=e^{-\omega^2\sigma^2/2}\cos(\omega\theta),$$
>
> since the sine is odd, and $\mathbb E[e^{i\omega\sigma\epsilon}]=e^{-\omega^2\sigma^2/2}$. So a wave of frequency $\omega$ is damped by $e^{-\omega^2\sigma^2/2}$: **fast wiggles die first, the broad shape survives.** A quadratic $\frac a2\theta^2$ becomes $\frac a2\theta^2+\frac a2\sigma^2$: same minimum, same curvature.
>
> *An example.* $J=\frac{0.1}2\theta^2-\cos5\theta$ has dozens of minima. Blurred, the second derivative is $0.1+25\,e^{-12.5\sigma^2}\cos5\theta$. It is nonnegative everywhere as soon as $25\,e^{-12.5\sigma^2}\le0.1$, that is $\sigma\ge\sqrt{\ln250/12.5}=0.665$. From this blur upward the problem is **convex**. $\blacksquare$

In high dimension one does not compute the integral. One samples $\boldsymbol\theta'$: it amounts to adding noise to the parameters, and reducing it slowly. That is a close relative of simulated annealing.

**Three ways to fail** (Goodfellow §8.7.6):

1. The path exists, but needs so many steps that nothing is gained. An NP-hard problem stays NP-hard.
2. No blur makes the function convex. Take $J=-\boldsymbol\theta^\top\boldsymbol\theta$: blurring only adds a constant.
3. The blurred function is convex, but its minimum leads to a *local* minimum of the original. A broad shallow basin beats a deep narrow one. The second half of Block 21 shows it. (For learning, that may be a blessing: broad minima are often suspected to generalize better.)

Today we believe that bad local minima are not the main problem of large networks (P8.5). Goodfellow therefore gives continuation a second justification, and it is the more important one today. The easier functions can remove flat regions, reduce the variance of the gradient, and improve the conditioning. In short: they make the *local* steps point to where the solution is.

#### Continuation in disguise

Bengio's §9.1 finds the same idea in places where nobody had looked for it.

- **Greedy layer-wise training.** Seen as an infinitely deep network with tied weights (P11.6), the *architecture* never changes. First, all layers are tied. Then the first layer is released, then the second. Each step relaxes a constraint, a discrete sequence of ever harder problems.
- **From unsupervised to supervised.** Start with a criterion that depends on $p(\mathbf x)$, and move slowly to one that depends on $p(y\mid\mathbf x)$.
- **Temperature and weight size.** An RBM with tiny weights is a hot system: all configurations are nearly equally likely. He considers

$$
C_\lambda(\boldsymbol\theta)=-\sum_i\log P_{\boldsymbol\theta}(\mathbf x_i)-\lVert\boldsymbol\theta\rVert^2\log\lambda,\qquad\lambda\in(0,1].
$$

For $\lambda\to0$ the penalty is enormous, $\boldsymbol\theta\to\mathbf 0$, and the problem is convex there. For $\lambda=1$ the penalty is gone. Now look at ordinary SGD from a small initialization. The weights begin near zero and grow: it *approximately* follows this path all by itself. Early stopping (P8.2) means leaving the path before its end.

- **Curriculum.** Do not blur the function, reweight the *examples*.

#### Curriculum learning

Human beings need about two decades of organized training. Nobody starts with quantum mechanics. Formally, one trains on a sequence of distributions:

$$
\hat P_t(\mathbf x)\ \propto\ W_t(\mathbf x)\,\hat P(\mathbf x),\qquad 0\le W_t(\mathbf x)\le1,\qquad W_1(\mathbf x)=1,
$$

in which the weight $W_t$ of each example grows with $t$, simple ones first. At the end we train on the true distribution. This is a continuation method, since $\sum_\mathbf x\hat P_t(\mathbf x)L(\mathbf x;\boldsymbol\theta)$ is a family of cost functions over the same $\boldsymbol\theta$.

What does a teacher contribute? Two things: knowledge about the right order, and observation of the student. An example that is *too easy* changes nothing. One that is *too hard* cannot be connected to anything known, and acts like an outlier. Learning happens in the narrow band between.

Three empirical warnings.

- Zaremba and Sutskever trained recurrent networks on long dependencies. A strict order, easy first, hard later, brought *no improvement*. What worked was a **stochastic curriculum**: always a mixture, in which the average share of hard examples slowly rises.
- "Easy" must be defined by somebody. Length of a sentence, noise in an image, the loss of a small model: each is a guess.
- With very large data sets and modern optimizers, the gain is often small. Curricula pay off where learning otherwise does not start at all: long dependencies, sparse rewards, exploration in reinforcement learning (Part 12).

#### The noise ladder: continuation for densities

Now we can keep the promise of P11.2 and P11.9. Remember the dilemma. With small noise, the denoiser knows the right density, but only near the data. With large noise, it knows the whole map, but only a blurred one. So do what the snow taught us.

> [!KEY]
> **Diffusion in four sentences.** Convolve the data density with Gaussians of decreasing width, $p_\sigma=p_{\text{data}}*\mathcal N(\mathbf 0,\sigma^2\mathbf I)$, $\ \sigma_1\gt\dots\gt\sigma_n\approx0$. Train *one* network, told the noise level, to denoise at all of them: $\min\ \mathbb E\,w(\sigma)\lVert\mathbf r(\mathbf x+\sigma\boldsymbol\epsilon,\sigma)-\mathbf x\rVert^2$. By the theorem of P11.2, it then knows every score $\nabla\log p_\sigma$. To generate, start with pure noise and follow the scores while $\sigma$ falls.

It is a continuation method *in the space of distributions*. At high noise there is one broad hill, and any start finds it. As the noise sinks, the hill splits into modes, and each sample decides its way while the modes are still connected. That is why the *proportions* of the modes come out right, the very information that a single score at low noise loses (see the pitfall of P11.5).

Goodfellow §20.13 already describes the ancestor, the diffusion inversion of Sohl-Dickstein and others (2015), and gives the right reason. A denoising autoencoder must return *all the way* from a heavily damaged image in one leap. Diffusion asks only for *one small step* back at a time, and a small step has a simple, nearly Gaussian answer. It took five more years to become the leading method for images.

#### Why unsupervised pretraining disappeared, and why it came back

Here is a puzzle. In 2006 unsupervised pretraining started deep learning. By 2012 it had vanished from computer vision. By 2018 it was back, and today almost every large model is pretrained without labels. What happened?

| | 2006 | 2012–2017 | since 2018 |
|---|---|---|---|
| Problem | deep nets do not train at all | a million labels exist | labels for *everything* are impossible |
| Reason to pretrain | near signal for the lower layers | none: ReLU, good initialization, dropout, batch norm and residual connections solved it | learn about the world once, reuse it for thousands of tasks |
| Method | RBMs, autoencoders, layer by layer | supervised from scratch, or supervised transfer | predict hidden parts of the input, the whole network at once |
| Goodfellow's two ideas (P11.6) | mostly the first, *optimization* | the first is obsolete | the second, *$p(\mathbf x)$ helps $p(y\mid\mathbf x)$* |

So the 2006 recipe combined two reasons. Better optimization killed the first one. The second was waiting for more data and for a better *question*. Autoencoders asked "can you copy this?", and much capacity went into irrelevant details. The new question is "can you predict what I have hidden?" To fill a gap in a sentence, you need grammar, facts and logic. This is **self-supervised learning**, and you already know all its ancestors.

| Modern method | What it does | Its ancestor in this Part |
|---|---|---|
| masked language models (BERT), masked image autoencoders | hide some of the input, predict it | denoising autoencoder; pseudolikelihood |
| GPT and its relatives | predict the next token | autoregressive network |
| word2vec with negative samples; contrastive image learning (InfoNCE) | tell the true partner from noise samples | noise contrastive estimation |
| teacher–student methods without negatives | agree on two views of an image, with a trick against collapse | the handicap of the autoencoder; slow features |
| diffusion models | remove noise at many levels | DAE, denoising score matching |
| latent diffusion | autoencoder first, then a generative model on its codes | stacking in the DBN, aggregated posterior |
| preference training, adversarial losses | a learned critic instead of a fixed loss | GAN discriminator |

And then **fine-tuning** with few labels: the third arrow of the picture in P11.6, unchanged.

#### The open questions of 2009, read today

Bengio closes his monograph with 27 open questions. An honest teacher goes back and checks.

| Question (FTML §9.3, shortened) | Today |
|---|---|
| Why does gradient descent from random initialization often fail? (4) | bad scales and saturating units. With a good initialization, ReLU, normalization and skip connections, it does not (Part 8) |
| Are poor local minima the true obstacle? (6) | mostly not: saddle points, plateaus, conditioning (P8.5) |
| Can one improve on CD? (11) | PCD and better samplers, yes. But the field went *around* the partition function |
| Can all layers be trained jointly? (17) | yes: VAE, GAN, diffusion |
| Are there other efficiently trainable deep architectures? (20) | residual networks, Transformers, and many more |
| Do the principles carry over to recurrent networks and long-term dependencies? (22) | yes: gates, then attention (Part 10) |
| Trees, graphs, variable size? (23) | attention, graph networks |
| Is a curriculum needed for high-level abstractions? (21) | open; often helpful, apparently not necessary |
| Are there analogs of these computations in the brain? (26) | open |
| Is there a depth that suffices for human-level performance? (2) | open, and perhaps the wrong question |

Murphy's closing section (§28.5) asks something else. His DBN for digits has 1.66 million parameters, *as many as 0.002 cubic millimetres of mouse cortex*, in Hinton's comparison. He sees two ways forward: larger networks, or a higher level of abstraction, where models reason about objects and parts instead of pixels (the **symbol grounding problem**). The first way was taken, farther than anybody expected: GPT-3, in 2020, had 175 billion parameters, a hundred thousand times as many. How much of the second way appears inside such networks by itself is one of the liveliest questions of the field.

### Step 4 — Algorithmic recipe

**Continuation, in general.** (1) Find a knob that makes the problem easy: blur, noise, weight penalty, easy examples, low resolution, short sequences. (2) Solve the easy end. (3) Turn the knob in small steps, and start each time from the last solution. (4) Check that the end is the *original* problem. (5) Compare honestly with spending the same budget directly.

```python
# Block 21 — Continuation: blur the landscape, follow the minimum while it sharpens
import numpy as np
rng = np.random.default_rng(0)
# J(t) = 0.05 (t-3)^2 - cos(2t - 6) - cos(5t - 15): many minima, the global one at t = 3
def grad(t, s):                                           # J blurred with N(0, s^2)
    return (.1*(t-3) + 2*np.exp(-2*s*s)*np.sin(2*t-6)
            + 5*np.exp(-12.5*s*s)*np.sin(5*t-15))
def descend(t, s, steps=400, lr=.02):
    for _ in range(steps): t = t - lr*grad(t, s)
    return t
start = rng.uniform(-15, 15, 2000)
hit = lambda t: 100*np.mean(np.abs(t - 3) < .1)
print("plain gradient descent, 2000 steps: global minimum from %.1f%% of the starts"
      % hit(descend(start, 0., 2000)))
t = start
for s in (3., 1.2, .8, .4, 0.):
    t = descend(t, s, 400, .02 if s < 3 else .2)
    print(f"  blur {s:.1f}: spread of the solutions {t.std():.3f}, mean {t.mean():.3f}")
print("continuation, 2000 steps:           global minimum from %.1f%%" % hit(t))
# When it misleads: a wide shallow basin beats a narrow deep one
g = lambda t, s: sum(a*w*(t-m) / (w*w+s*s)**1.5 * np.exp(-(t-m)**2/(2*(w*w+s*s)))
                     for a, m, w in ((1., 0., 1.), (1.5, 3., .1)))
t = np.array([1.5])
for s in (2., 1., .5, .2, 0.):
    for _ in range(3000): t = t - .01*g(t, s)
print("wide basin, depth 1.0, at 0; narrow basin, depth 1.5, at 3: we end at %.2f" % t[0])
```

```text
plain gradient descent, 2000 steps: global minimum from 4.5% of the starts
  blur 3.0: spread of the solutions 0.003, mean 2.999
  blur 1.2: spread of the solutions 0.000, mean 3.000
  blur 0.8: spread of the solutions 0.000, mean 3.000
  blur 0.4: spread of the solutions 0.000, mean 3.000
  blur 0.0: spread of the solutions 0.000, mean 3.000
continuation, 2000 steps:           global minimum from 100.0%
wide basin, depth 1.0, at 0; narrow basin, depth 1.5, at 3: we end at 0.00
```

Plain gradient descent finds the global minimum from 4.5% of the starting points. With the same number of steps, continuation finds it from all of them. At a blur of 3 everything is already decided: the 2000 solutions lie within a few thousandths of each other. And the last line is the warning. A deep, narrow hole at 3 and a shallow, wide bowl at 0: the blur sees only the bowl, and we end at 0.

The same idea for sampling. The data have two modes with weights 80 and 20 percent, and we use exact denoisers, so that every error is the fault of the *sampler*.

```python
# Block 22 — The noise ladder: continuation in the space of densities
import numpy as np
from scipy.special import expit
rng = np.random.default_rng(0)
# data: 80% near -4, 20% near +4, both with standard deviation 0.2
def denoise(x, s):                                        # E[clean | noisy], exact
    v = .04 + s*s
    w = expit(np.log(.8/.2) - 8*x/v)                      # p(left mode | noisy x)
    mean = lambda m: m + .04/v*(x-m)
    return w*mean(-4.) + (1-w)*mean(4.)
def langevin(x, s, steps):                                # x + eta/2 score + noise
    eta = .2*(.04 + s*s)
    for _ in range(steps):
        score = (denoise(x, s) - x) / s**2                # the theorem of P11.2
        x = x + eta/2*score + np.sqrt(eta)*rng.normal(size=x.shape)
    return x
start = 10*rng.normal(size=20000)
report = lambda name, x: print(f"{name:34s} left {np.mean(x < 0):.3f}   right "
    f"{np.mean(x > 0):.3f}   spread inside a mode {(x - 4*np.sign(x)).std():.3f}")
report("one noise level, 1000 steps", langevin(start, .05, 1000))
x = start
for s in np.geomspace(10, .05, 20): x = langevin(x, s, 50)
report("ladder of 20 levels, 1000 steps", x)
print("truth                              left 0.800   right 0.200"
      "   spread inside a mode 0.206")
```

```text
one noise level, 1000 steps        left 0.502   right 0.498   spread inside a mode 0.211
ladder of 20 levels, 1000 steps    left 0.786   right 0.213   spread inside a mode 0.212
truth                              left 0.800   right 0.200   spread inside a mode 0.206
```

With one small noise level, each particle climbs the nearest hill, and the result is 50 : 50, simply because the start was symmetric. The score is exact, the spread inside each mode is right, and the distribution is wrong. With the ladder and the *same* number of steps we get 79 : 21, close to the truth; the remaining error shrinks with more steps per level. This small experiment contains the reason for the success of diffusion models.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §8.7.6, §15.1, §20.13 | Bengio FTML §9–10 | Murphy §28.4–28.5 |
|---|---|---|---|
| Continuation | definition, three failures, second justification | **best**: layer-wise training, temperature, regularization path | — |
| Curriculum | the results, stochastic curriculum | **best**: teacher, "too easy, too hard" | — |
| Pretraining | **best**: why it waned | why it must work | hours per layer, a week of fine-tuning |
| Outlook | open-ended | 27 questions | scale versus structure |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"Unsupervised learning lost in 2012."** *Layer-wise* pretraining lost, and only for tasks with plenty of labels. The claim behind it, that knowledge about $\mathbf x$ is knowledge about the world, was right. It needed a better question, more data and a better optimizer.

Check yourself.

> [!CHECKPOINT]
> **Q.** Explain how greedy pretraining, a curriculum and a diffusion model are all continuation methods. What is the knob in each case?
> **A.** Greedy pretraining: the constraint that tied layers must be equal, released one layer after the other. Curriculum: the weights of the examples, from "simple only" to the full distribution. Diffusion: the width $\sigma$ of the blur applied to the data density, from pure noise to nearly zero. In all three the solution of each stage is the starting point of the next, and the last stage is the original problem.

---
## Putting It All Together

### The seven threads of Part 11

1. **A handicap creates knowledge.** Copying teaches nothing. Copying through a bottleneck, through noise, through sparsity or through a fee per bit teaches the structure of the data (P11.2, P11.8).
2. **Attributes, not numbers.** A distributed code names exponentially many things with linearly many units, and can speak about combinations it has never seen (P11.1).
3. **Probability is a limited resource.** To raise it here, you must lower it there. That is the negative phase, and $Z$ is its bookkeeper (P11.3, P11.4).
4. **Everybody must deal with $Z$.** Estimate it (CD, PCD, AIS), cancel it (pseudolikelihood), differentiate it away (score), learn it (NCE), bound it (VAE), factor it (autoregressive), or give up the density (GAN) (P11.5, P11.8).
5. **One identity carries half of this Part.** $\log p(\mathbf x)=\mathcal L+\mathrm{KL}(q\Vert p(\mathbf z\mid\mathbf x))$ justifies the stacking of RBMs, mean field in DBMs, wake–sleep, and the VAE (P11.6, P11.8).
6. **A denoiser knows the landscape.** The arrow from a damaged point to its repair is the gradient of the log-density. From it come score matching, sampling, and diffusion (P11.2, P11.5, P11.9, P11.10).
7. **Start with the easy version.** Layer by layer, blurred to sharp, noisy to clean, unlabeled to labeled (P11.6, P11.10).

### One table to place every idea

| If the difficulty is… | then the tool is… | and its price is… |
|---|---|---|
| no labels, features wanted | denoising or masked autoencoder | the corruption must fit the domain |
| an interpretable, sparse code | sparse coding, sparse autoencoder | inference, or an approximate encoder |
| fast search in a huge library | semantic hashing | a few bits of precision |
| many soft constraints at once | product of experts, energy model | $Z$ |
| $p(\mathbf h\mid\mathbf v)$ should be exact | RBM | Gibbs sampling for the negative phase |
| biased learning with CD$_1$ | more steps, or persistent chains | time; a small learning rate |
| $Z$ in the way, continuous data | denoising score matching | the score of *blurred* data |
| $Z$ in the way, huge vocabulary | NCE, negative samples | the noise must be hard enough |
| reporting a likelihood with $Z$ | AIS, with growing numbers of steps | errors flatter you |
| continuous codes, stable training | VAE | blur, unused codes |
| the sharpest samples in one pass | GAN | an unstable game, missing modes |
| exact likelihood | autoregressive network, flow | slow sampling; no compression |
| quality *and* coverage | diffusion | many steps per sample |
| discrete hidden variables | REINFORCE with a baseline, relaxations | variance; bias |
| training does not start at all | continuation, curriculum, pretraining | a schedule to choose |

### Cross-Book Synthesis: who teaches what best

| Topic | Read first | Then | Why |
|---|---|---|---|
| Why representations | **Goodfellow Ch. 15** | Bengio §1, §3 | theory first, then the vision behind it |
| Autoencoders | **Goodfellow Ch. 14** | Bishop §12.4.2 | geometry; one perfect page on the linear case |
| Products of experts | **Bengio §5.1** | Murphy §27.7 | product against mixture, distributed against local |
| RBM and CD | **Bengio §5.3–5.4** | Goodfellow §18.2, §20.2 | the exact expansion, then the practice |
| RBM variants in use | **Murphy §27.7** | Goodfellow §20.5–20.8 | ratings, documents, language |
| Partition function | **Goodfellow Ch. 18** | — | the only systematic treatment |
| DBN theory | **Bengio §6, §8** | Murphy §28.2 | bound, unrolling, caveats |
| DBM | **Goodfellow §20.4** | Murphy §28.2.2 | equations and training |
| Deep autoencoders at work | **Murphy §28.3–28.4** | — | numbers from real applications |
| VAE, GAN, autoregressive | **Goodfellow §20.9–20.10** | the original papers | the books end in 2016 |
| Evaluation | **Goodfellow §20.14** | Theis and others (2015) | the traps, honestly |
| Continuation, outlook | **Bengio §9** | Goodfellow §8.7.6, Murphy §28.5 | ideas that aged well |
| Historical judgement | **Nielsen Ch. 6** | — | why one should know DBNs at all |

### Rosetta vocabulary

| You read… | …it is the same as |
|---|---|
| autoassociative network, autoencoder, diabolo network | a network trained to output its input |
| bottleneck, code, latent, representation, embedding | $\mathbf h$ or $\mathbf z$ |
| recognition model, inference network, encoder | $q_{\boldsymbol\phi}(\mathbf z\mid\mathbf x)$ |
| generator, decoder, generative weights | $p_{\boldsymbol\theta}(\mathbf x\mid\mathbf z)$ or $G(\mathbf z)$ |
| ELBO, variational free energy (negative), Helmholtz free energy (negative) | $\mathcal L$ |
| free energy of an RBM | $-\log\tilde p(\mathbf v)$ |
| clamped phase, positive phase, wake, Hebbian term | expectation under the data |
| unclamped or free phase, negative phase, sleep, dreaming | expectation under the model |
| harmonium | RBM |
| fantasy particles | samples of the persistent chains |
| SML | PCD |
| score (here) | $\nabla_{\mathbf x}\log p(\mathbf x)$ |
| score-function estimator, likelihood-ratio estimator, policy gradient | REINFORCE |
| pathwise derivative, stochastic backpropagation, perturbation analysis | reparameterization trick |
| critic, adversary | discriminator |
| fully visible belief network (FVBN), neural language model | autoregressive network |
| product of experts | sum of energies |
| shaping | curriculum learning |
| diffusion inversion | diffusion model |
| DBN | deep belief network, but *dynamic Bayesian network* in Part 6 |

### Part 11 Formula Sheet

**Representations.** Regions of $n$ hyperplanes in $\mathbb R^d$: $\sum_{j=0}^d\binom nj=O(n^d)$, from $O(nd)$ parameters.

**Autoencoders.** Linear with squared error: $\mathbf G\mathbf E=\mathbf U_k\mathbf U_k^\top$, $\ J_{\min}=\sum_{i\gt k}\lambda_i$. Sparse: $\partial\,\mathrm{KL}(\rho\Vert\hat\rho)/\partial\hat\rho=\frac{\hat\rho-\rho}{\hat\rho(1-\hat\rho)}$. Contractive, sigmoid: $\lVert\mathbf J\rVert_F^2=\sum_jh_j^2(1-h_j)^2\sum_iW_{ji}^2$.

**Denoising = score.**

$$
\mathbf r^*(\tilde{\mathbf x})=\mathbb E[\mathbf x\mid\tilde{\mathbf x}]=\tilde{\mathbf x}+\sigma^2\nabla\log p_\sigma(\tilde{\mathbf x})
$$

**Energy.** $p=e^{-F}/Z$; $\ F(\mathbf x)=-\log\sum_{\mathbf h}e^{-E(\mathbf x,\mathbf h)}=\mathbb E_{p(\mathbf h\mid\mathbf x)}[E]-H[p(\mathbf h\mid\mathbf x)]$;

$$
-\nabla_\theta\log p(\mathbf x)=\nabla_\theta F(\mathbf x)-\mathbb E_{\tilde{\mathbf x}\sim p}\big[\nabla_\theta F(\tilde{\mathbf x})\big]
$$

**RBM.** $p(h_j=1\mid\mathbf v)=\sigma(c_j+\mathbf v^\top\mathbf W_{:,j})$; $\ p(v_i=1\mid\mathbf h)=\sigma(b_i+\mathbf W_{i,:}\mathbf h)$; $\ F(\mathbf v)=-\mathbf b^\top\mathbf v-\sum_j\zeta(c_j+\mathbf v^\top\mathbf W_{:,j})$;

$$
\partial_{W_{ij}}\log p(\mathbf v)=v_i\,p(h_j=1\mid\mathbf v)-\mathbb E_{\tilde{\mathbf v}\sim p}\big[\tilde v_i\,p(h_j=1\mid\tilde{\mathbf v})\big]
$$

CD$_k$: replace the model expectation by the state after $k$ Gibbs steps from the data; neglected is $\mathbb E[\partial_\theta\log p(\mathbf v_{k+1})]$. PCD: continue the chain.

**Gaussian RBM.** $E=\frac12\lVert\mathbf v-\mathbf b\rVert^2-\mathbf v^\top\mathbf W\mathbf h-\mathbf c^\top\mathbf h$; $\ p(\mathbf v\mid\mathbf h)=\mathcal N(\mathbf b+\mathbf W\mathbf h,\mathbf I)$.

**DBM, mean field.** $\hat{\mathbf h}^{(1)}=\sigma(\mathbf W^{(1)\top}\mathbf v+\mathbf W^{(2)}\hat{\mathbf h}^{(2)})$, $\ \hat{\mathbf h}^{(2)}=\sigma(\mathbf W^{(2)\top}\hat{\mathbf h}^{(1)})$.

**Without $Z$.** Pseudolikelihood $\sum_i\log p(x_i\mid\mathbf x_{-i})$. Score matching:

$$
J=\mathbb E_{p_{\text{data}}}\sum_i\Big[\partial_i^2\log\tilde p+\frac12(\partial_i\log\tilde p)^2\Big]
$$

NCE: logistic regression with logit $\log\tilde p(\mathbf x)+c-\log p_n(\mathbf x)$, $\ c\to-\log Z$. AIS: $\hat Z_1=Z_0\cdot\frac1M\sum_m\prod_k\frac{\tilde p_{t_{k+1}}(\mathbf x_k)}{\tilde p_{t_k}(\mathbf x_k)}$; $\ \mathbb E\log\hat Z\le\log Z$.

**Gradients through dice.** $\nabla_{\boldsymbol\phi}\mathbb E_q[f]=\mathbb E_q[(f-b)\nabla\log q]=\mathbb E_{\boldsymbol\epsilon}[(\partial g/\partial\boldsymbol\phi)^\top\nabla f]$; $\ b^*=\mathbb E[fs^2]/\mathbb E[s^2]$.

**VAE.** $\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon$;

$$
\log p(\mathbf x)\ \ge\ \mathbb E_q[\log p(\mathbf x\mid\mathbf z)]-\frac12\sum_j\big(\mu_j^2+\sigma_j^2-1-\log\sigma_j^2\big)
$$

Linear decoder: code $j$ is alive iff $\lambda_j\gt\beta s^2$.

**GAN.** $D^*=\frac{p_{\text{data}}}{p_{\text{data}}+p_g}$; $\ V(D^*,G)=2\,\mathrm{JS}(p_{\text{data}}\Vert p_g)-\log4$; generator loss in practice: $-\mathbb E\log D(G(\mathbf z))$.

**Autoregressive.** $p(\mathbf x)=\prod_ip(x_i\mid\mathbf x_{\lt i})$; NADE: $\mathbf a_{i+1}=\mathbf a_i+\mathbf W_{:,i}x_i$, cost $O(DH)$; MADE: input $\to$ hidden if $m(k)\ge j$, hidden $\to$ output if $i\gt m(k)$.

**Flow.** $p(\mathbf x)=p_{\mathbf z}(g^{-1}(\mathbf x))\,\lvert\det\partial g^{-1}/\partial\mathbf x\rvert$.

**Sampling.** Langevin: $\mathbf x\leftarrow\mathbf x+\frac\eta2\nabla\log p+\sqrt\eta\,\boldsymbol\epsilon$. Denoising chain: $\mathbf x\to\tilde{\mathbf x}\sim C\to\mathbf x'\sim p(\mathbf x\mid\tilde{\mathbf x})$, in detailed balance with $p_{\text{data}}$.

**Evaluation.** Scaling pixels by $a$ changes $\log p$ by $-D\log a$. Mixing a share $1-\pi$ of garbage costs at most $\log\frac1\pi$. $\ \mathrm{IS}=e^{I(\mathbf x;y)}\in[1,K]$.

**Continuation.** $\mathbb E[\cos\omega(\theta+\sigma\epsilon)]=e^{-\omega^2\sigma^2/2}\cos\omega\theta$.

### Corrections to the source books used in this Part

I compared each of these places with the text of the book. Later printings may have repaired some of them. None of them spoils a good book. Each can cost you an evening.

| Place | Printed | Should be |
|---|---|---|
| Goodfellow Eq. 18.22–18.23 | a factor $\frac12$ in $L$ *and* another one in $J$ | one of them is enough (harmless: the minimum is the same) |
| Goodfellow §20.11.2 | for $p(\mathbf x_f\mid\mathbf x_o)$, clamp the *observed* units $\mathbf x_f$ and resample the *free* units $\mathbf x_o$ | exchanged: clamp $\mathbf x_o$, resample $\mathbf x_f$ |
| Goodfellow §20.14 | multiplying the input by 0.1 raises the likelihood by a factor of 10 | by $10$ *per dimension*, so $10^D$ |
| Bengio §8.3.1 | the wake phase *maximizes* the expected value of $F(\mathbf x)$ | of $-F$; his Eq. 57–58 define $-F$ as the lower bound |
| Bengio §9.1.3 | for $\lambda\to0$ the RBM log-likelihood becomes *convex* | concave; it is the *cost* that becomes convex |
| Murphy after Eq. 19.21 | switch a Hopfield unit on if $\sum_tw_{st}y_t\gt b_s$ | $\gt-b_s$, as follows from his own 19.21 |
| Murphy Eq. 27.107 | $p(h_k=1\mid\mathbf c,\boldsymbol\theta)$ | conditioned on $\mathbf v$ |
| Murphy Eq. 27.108 | Gaussian RBM: $-\frac12\sum_r(v_r-b_r)^2$ in the energy | $+\frac12$; otherwise the density cannot be normalized |
| the same equation, and 27.111 | hidden bias $a_k$, then $c_k$ | the same quantity |
| Murphy Eq. 27.114–27.117 | $F(\mathbf v)=\sum_{\mathbf h}E(\mathbf v,\mathbf h)=\sum_{\mathbf h}\exp(\dots)$ | $F(\mathbf v)=-\log\sum_{\mathbf h}e^{-E(\mathbf v,\mathbf h)}$; the last line needs $-\log$, and becomes $-\sum_k\log(1+\dots)$ |
| Murphy Eq. 27.116 | product over $k$, sum over $h_r$ | sum over $h_k$ |
| Murphy Eq. 27.128 | $\mathbb E_q[\mathbf v\mathbf h^\top]\approx\mathbf v_i(\mathbf h_i')^\top$ | $\mathbf v_i'(\mathbf h_i')^\top$: both from the reconstruction |
| Murphy §27.7.3 | "Another advantage of the *LDA*": one matrix product for inference | of the *RBM* |
| Murphy §28.3.1 | the gradient becomes weaker the further we move away from the *data* | from the *output*; the layers next to the data suffer most |

And four statements that were right when they were written, but have aged.

| Statement | Since then |
|---|---|
| Murphy §28.2.1: inference in deep directed models is too slow for learning | amortized inference with the reparameterization trick |
| Goodfellow §20.10.3: the causes of blurred VAE samples are not known | overlapping codes and a Gaussian decoder explain most of it (P11.8) |
| Goodfellow §20.10.4: stabilization of GANs is an open problem | better, by controlling the slope of the discriminator; not solved |
| Goodfellow §20.13: diffusion inversion is one of several other schemes | the leading approach for images |

---

## Part 11 Mastery Exam

*Closed book. Three hours. Paper and pencil, a calculator, and for Question 7 an editor.*

### Section A — Representations and autoencoders

**Question 1 (regions).** Five straight lines in general position in the plane. (a) How many regions? (b) How many parameters do the five threshold units have, and how many coordinates do as many prototypes need? (c) How many of the $2^5$ code words never occur? (d) Why does such a code generalize to a region without training examples?

> [!CHECKPOINT]
> **Answer 1.** (a) $1+5+10=16$.
>
> (b) $5\cdot(2+1)=15$ parameters. Sixteen prototypes need $32$ coordinates.
>
> (c) $32-16=16$.
>
> (d) The classifier on top has only 6 parameters, one weight per attribute and a bias. It must treat an attribute in the same way in every region. What it learned about attribute 3 in one region, it applies in all the others.

**Question 2 (linear autoencoder).** Centred data with $\mathbf S=\begin{pmatrix}3&1\\1&3\end{pmatrix}$. (a) The optimal $\mathbf G\mathbf E$ for $k=1$, and the loss. (b) Is $\mathbf E=(2,2)$, $\mathbf G=\frac14(1,1)^\top$ optimal? (c) Would a sigmoid in the single hidden layer allow a curved manifold? (d) Now $k=2$, but the input is corrupted by $\mathcal N(\mathbf 0,\mathbf I)$. What is the best linear reconstruction, and where does it send $\tilde{\mathbf x}=(1,1)$? Check with the score.

> [!CHECKPOINT]
> **Answer 2.** (a) Eigenvalues 4 and 2, $\mathbf u_1=(1,1)/\sqrt2$. So $\mathbf G\mathbf E=\frac12\begin{pmatrix}1&1\\1&1\end{pmatrix}$, loss $2$.
>
> (b) Yes: the product is the same. Only the subspace is determined, not the scale.
>
> (c) No. With a linear output layer all reconstructions still lie on a straight line. A nonlinear *decoder* is needed.
>
> (d) Regression of $\mathbf x$ on $\tilde{\mathbf x}$: $\mathbf R=\mathbf S(\mathbf S+\mathbf I)^{-1}$. The vector $(1,1)$ is an eigenvector with $\lambda=4$, so it goes to $\frac45(1,1)$. The arrow is $(-0.2,-0.2)$. The score of $\mathcal N(\mathbf 0,\mathbf S+\mathbf I)$ at this point is $-\frac15(1,1)$, and $\sigma^2=1$. They agree.

**Question 3 (the denoiser of two points).** $x$ is $+1$ or $-1$ with equal probability, $\tilde x=x+\sigma\epsilon$. (a) Find the optimal denoiser. (b) Derive it a second time from the score. (c) Evaluate both for $\tilde x=0.5$, $\sigma^2=0.5$. (d) What happens for $\sigma\to0$, and for $\sigma\to\infty$?

> [!CHECKPOINT]
> **Answer 3.** (a) The posterior odds are $e^{2\tilde x/\sigma^2}$, so $p(x=1\mid\tilde x)=\sigma_{\text{logistic}}(2\tilde x/\sigma^2)$, and $r^*=2p-1=\tanh(\tilde x/\sigma^2)$.
>
> (b) $p_\sigma(\tilde x)\propto e^{-\tilde x^2/2\sigma^2}\cosh(\tilde x/\sigma^2)$. The derivative of the logarithm is $\big(-\tilde x+\tanh(\tilde x/\sigma^2)\big)/\sigma^2$. Times $\sigma^2$, plus $\tilde x$: the same.
>
> (c) $r^*=\tanh1=0.7616$; score $=(0.7616-0.5)/0.5=0.5232$.
>
> (d) For $\sigma\to0$ a hard decision, the sign. For $\sigma\to\infty$ it returns $0$, the mean: the input says nothing any more.

**Question 4 (penalties).** (a) One sigmoid unit with $\mathbf w=(3,4)$ at the point where $\mathbf w^\top\mathbf x+b=0$. What is the contractive penalty? In which direction is the unit blind? (b) Target activity $\rho=0.05$, observed $\hat\rho=0.2$. The derivative of the KL penalty? (c) Why does a contractive autoencoder need tied weights or something similar?

> [!CHECKPOINT]
> **Answer 4.** (a) $\mathbf J=h(1-h)\mathbf w=0.25\,(3,4)$, so $\lVert\mathbf J\rVert^2=0.0625\cdot25=1.5625$. Blind along $(4,-3)$.
>
> (b) $\frac{0.15}{0.2\cdot0.8}=0.9375$.
>
> (c) Otherwise the encoder shrinks by $\epsilon$, the decoder enlarges by $1/\epsilon$, and the penalty vanishes without any learning.

### Section B — Energies, RBMs, partition functions

**Question 5 (derivation).** (a) Show that $F(\mathbf x)\le\min_{\mathbf h}E(\mathbf x,\mathbf h)$ for discrete $\mathbf h$. (b) Derive the two phases of $-\nabla_\theta\log p(\mathbf x)$. (c) Combine $\mathcal N(0,1)$ and $\mathcal N(4,1)$, once as a product and once as an equal mixture. Mean and variance? (d) Which of the two can represent "both conditions hold"?

> [!CHECKPOINT]
> **Answer 5.** (a) A sum of positive terms is at least its largest term: $\sum_{\mathbf h}e^{-E}\ge e^{-\min E}$. Take $-\log$.
>
> (b) $-\log p=F+\log Z$, and $\nabla\log Z=\frac1Z\sum_{\tilde{\mathbf x}}e^{-F(\tilde{\mathbf x})}(-\nabla F(\tilde{\mathbf x}))=-\mathbb E_p[\nabla F]$.
>
> (c) Product: precision $1+1=2$, mean $2$, variance $0.5$. Mixture: mean $2$, variance $1+4=5$.
>
> (d) The product.

**Question 6 (exit test, by hand).** An RBM with two visible units and one hidden unit: $\mathbf b=\mathbf 0$, $c=0$, $W_1=\log2$, $W_2=\log3$. (a) Compute $e^{-F(\mathbf v)}$ for all four $\mathbf v$, then $Z$ and $p(\mathbf v)$. (b) Positive phase, negative phase and gradient for the training example $\mathbf v=(1,1)$. (c) The expected CD$_1$ update for $W_1$. (d) What exactly did CD$_1$ neglect?

> [!CHECKPOINT]
> **Answer 6.** (a) $e^{-F}=1+e^{\mathbf v^\top\mathbf W}$. For $(0,0),(1,0),(0,1),(1,1)$: $2,3,4,7$. So $Z=16$, $p=\frac1{16}(2,3,4,7)$.
>
> (b) $p(h=1\mid\mathbf v)=\frac12,\frac23,\frac34,\frac67$. Positive: $\frac67$ for both weights. Negative for $W_1$: $\frac3{16}\cdot\frac23+\frac7{16}\cdot\frac67=\frac12$. For $W_2$: $\frac4{16}\cdot\frac34+\frac7{16}\cdot\frac67=\frac9{16}$. Gradient: $(0.3571,\ 0.2946)$.
>
> (c) With $h=1$ (probability $\frac67$): $p(v_1'=1)=\frac23$, $p(v_2'=1)=\frac34$, so $\mathbb E[v_1'\,p(h\mid\mathbf v')]=\frac16\cdot\frac23+\frac12\cdot\frac67=0.5397$. With $h=0$ (probability $\frac17$) both are fair coins: $\frac14\cdot\frac23+\frac14\cdot\frac67=0.3810$. Together $0.5170$, and the update is $0.8571-0.5170=0.3401$ instead of $0.3571$.
>
> (d) The term $\mathbb E[\partial_{W_1}\log p(\mathbf v_2)]=0.0170$, where $\mathbf v_2$ is the state after one step. It is small, since the weights are small and the chain forgets quickly.

**Question 7 (code).** Write one gradient estimate for a binary RBM that does CD$_1$ or, if it is given particles, PCD. Test it on Question 6.

> [!CHECKPOINT]
> **Answer 7.** Where do most mistakes happen? Sampling $\mathbf h$ and $\mathbf v$ is compulsory; only the last hidden layer may use probabilities. The function returns the particles, so that the caller can continue them.

```python
# Exam, Question 7 — CD-1 and PCD for a binary RBM, checked against Question 6
import numpy as np
rng = np.random.default_rng(0)
sig = lambda a: 1/(1+np.exp(-a))
flip = lambda p: (rng.random(p.shape) < p) * 1.           # one coin per unit
def gradient(V, W, b, c, chain=None):                     # rows of V are examples
    P = sig(V @ W + c)                                    # positive phase: exact
    X = V if chain is None else chain                     # CD starts at the data
    X = flip(sig(flip(sig(X @ W + c)) @ W.T + b))         # h sampled, then v sampled
    Q = sig(X @ W + c)                                    # last step: probabilities
    dW = V.T @ P/len(V) - X.T @ Q/len(X)
    return dW, V.mean(0) - X.mean(0), P.mean(0) - Q.mean(0), X
W, b, c = np.log([[2.], [3.]]), np.zeros(2), np.zeros(1)
V = np.ones((400000, 2))                                  # the training example (1, 1)
print("CD-1     ", gradient(V, W, b, c)[0].ravel().round(3), " by hand 0.340 and 0.272")
X = flip(np.full((400000, 2), .5))                        # particles that persist
for _ in range(20): dW, _, _, X = gradient(V, W, b, c, X)
print("PCD      ", dW.ravel().round(3), " exact   0.357 and 0.295")
```

```text
CD-1      [0.341 0.273]  by hand 0.340 and 0.272
PCD       [0.358 0.295]  exact   0.357 and 0.295
```

CD-1 reproduces our hand calculation, including its bias. The persistent chains find the exact gradient.

**Question 8 (without $Z$).** (a) The model is $\log\tilde p(x)=-\frac\lambda4x^4$, the data are $\pm1,\pm2$. Estimate $\lambda$ by score matching. (b) Why does the method never see $Z$? (c) An AIS run gives a $\log\hat Z$ that is 4.2 too low. The true test log-likelihood is $-90.0$. What will be reported? (d) Name one thing that score matching cannot learn from two distant clusters.

> [!CHECKPOINT]
> **Answer 8.** (a) $\psi=-\lambda x^3$, $\psi'=-3\lambda x^2$. $J=-3\lambda\,\mathbb E[x^2]+\frac{\lambda^2}2\mathbb E[x^6]$, so $\lambda=\frac{3\,\mathbb E[x^2]}{\mathbb E[x^6]}=\frac{3\cdot2.5}{32.5}=0.2308$.
>
> (b) $Z$ does not depend on $\mathbf x$, so $\nabla_{\mathbf x}\log Z=\mathbf 0$.
>
> (c) $\log p=\log\tilde p-\log Z$, so $-85.8$. Too good.
>
> (d) Their relative weights.

**Question 9 (deep).** (a) At which point of the stacking proof is the bound tight, and why? (b) A DBM has one unit in each layer, $W^{(1)}=1$, $W^{(2)}=2$, no biases, $v=1$. Start at $\hat h^{(2)}=0.5$ and do one round of mean field. (c) The fixed point is $(0.9390,\ 0.8674)$. Compute the exact marginals. What do you notice? (d) Why must the negative phase not use mean field?

> [!CHECKPOINT]
> **Answer 9.** (a) Directly after unrolling, with $\mathbf W_2=\mathbf W_1^\top$: then $P(\mathbf h)$ is the prior of RBM 1, $Q$ is the true posterior, and the KL term is zero.
>
> (b) $\hat h^{(1)}=\sigma(1+2\cdot0.5)=0.8808$, then $\hat h^{(2)}=\sigma(2\cdot0.8808)=0.8534$.
>
> (c) The weights of $(h^{(1)},h^{(2)})=(0,0),(0,1),(1,0),(1,1)$ are $1,1,e,e^3$; their sum is $24.80$. So $p(h^{(1)}=1)=\frac{e+e^3}{24.80}=0.9194$, $p(h^{(2)}=1)=\frac{1+e^3}{24.80}=0.8501$. Mean field is **overconfident**, as the reverse KL always tends to be (P6.7).
>
> (d) It enters the gradient with a minus sign. The update would change the parameters so that the approximation becomes worse.

### Section C — Directed generative models

**Question 10 (exit test).** (a) Derive the ELBO as an exact identity, and say when it is tight. (b) Write it as reconstruction minus KL. (c) Compute the KL for $\boldsymbol\mu=(1,0)$, $\boldsymbol\sigma=(0.5,1)$. (d) Explain, with the computation graph, why the reparameterization trick is needed.

> [!CHECKPOINT]
> **Answer 10.** (a) $\log p(\mathbf x)=\mathbb E_q\big[\log\frac{p(\mathbf x,\mathbf z)}{q(\mathbf z\mid\mathbf x)}\big]+\mathrm{KL}\big(q\Vert p(\mathbf z\mid\mathbf x)\big)$. Tight iff $q$ is the exact posterior.
>
> (b) $\mathbb E_q[\log p(\mathbf x\mid\mathbf z)]-\mathrm{KL}(q\Vert p(\mathbf z))$.
>
> (c) $\frac12(1+0.25-1-\log0.25)+0=0.8181$ nats. The second coordinate is unused.
>
> (d) The node "draw $\mathbf z\sim q_{\boldsymbol\phi}$" has no derivative, so the encoder gets no gradient from the reconstruction. With $\mathbf z=\boldsymbol\mu+\boldsymbol\sigma\odot\boldsymbol\epsilon$ the randomness becomes an *input*. The node is now a sum and a product, with $\partial\mathbf z/\partial\boldsymbol\mu=\mathbf I$ and $\partial z_j/\partial\sigma_j=\epsilon_j$.

**Question 11 (variance).** $J(\mu)=\mathbb E[z^2]$, $z\sim\mathcal N(\mu,1)$, at $\mu=1$. (a) The exact gradient. (b) Mean and variance of the one-sample reparameterized estimator. (c) The same for REINFORCE. (d) With the baseline $b=\mathbb E[f]$, and with the optimal one. (*Use $\mathbb E[\epsilon^2]=1$, $\mathbb E[\epsilon^4]=3$, $\mathbb E[\epsilon^6]=15$.*)

> [!CHECKPOINT]
> **Answer 11.** (a) $J=\mu^2+1$, so $2$.
>
> (b) $2z=2+2\epsilon$: mean 2, variance 4.
>
> (c) $(1+\epsilon)^2\epsilon=\epsilon+2\epsilon^2+\epsilon^3$: mean $2$. Second moment $\mathbb E[\epsilon^2+4\epsilon^4+\epsilon^6+2\epsilon^4]=1+12+15+6=34$. Variance $30$.
>
> (d) $b=2$: $(\epsilon^3+2\epsilon^2-\epsilon)$ has the second moment $15+12+1-6=22$, variance $18$. Optimal: $b^*=\mathbb E[(1+\epsilon)^2\epsilon^2]/\mathbb E[\epsilon^2]=1+3=4$. Then $\epsilon^3+2\epsilon^2-3\epsilon$ gives $15+12+9-18=18$, variance $14$. Note that the optimal baseline is *not* the mean of $f$.

**Question 12 (blur and collapse).** (a) At the point $\mathbf z$, $q(\mathbf z\mid\mathbf x_1)=0.6$ and $q(\mathbf z\mid\mathbf x_2)=0.2$ for the images $\mathbf x_1=(1,0)$, $\mathbf x_2=(0,1)$; all others are zero. What does the best Gaussian decoder output? (b) A linear VAE with fixed noise variance $0.5$ on data with the covariance eigenvalues $5,\,2,\,0.4$. How many codes are alive for $\beta=1,5,12$? (c) A colleague averages the squared error over 1000 pixels but sums the KL. What happens?

> [!CHECKPOINT]
> **Answer 12.** (a) $\frac{0.6\,\mathbf x_1+0.2\,\mathbf x_2}{0.8}=(0.75,\ 0.25)$: a mixture of both images, a blur.
>
> (b) Thresholds $\beta s^2=0.5,\ 2.5,\ 6$. Alive: 2, 1, 0.
>
> (c) That is $\beta=1000$. All codes collapse, and every sample is the mean image.

**Question 13 (GAN).** (a) Derive $D^*$ and the value $2\,\mathrm{JS}-\log4$. (b) Three possible images, $p_{\text{data}}=(0.5,0.5,0)$, $p_g=(0,0.5,0.5)$. Compute $D^*$, $V(D^*,G)$ and JS. (c) $D(G(\mathbf z))=0.01$. Compare the gradients of the two generator losses with respect to the logit. (d) Why does a perfect discriminator stop the learning, even if the fakes get closer to the real images?

> [!CHECKPOINT]
> **Answer 13.** (a) Maximize $a\log y+b\log(1-y)$ for each $\mathbf x$: $y=\frac a{a+b}$. Inserting it, with $m=\frac12(p_{\text{data}}+p_g)$, gives $\mathrm{KL}(p_{\text{data}}\Vert m)+\mathrm{KL}(p_g\Vert m)-2\log2$.
>
> (b) $D^*=(1,\ \frac12,\ 0)$. $V=0.5\log\frac12+0.5\log\frac12=-0.6931$. $\mathrm{JS}=\frac12(V+\log4)=0.3466=\frac12\log2$: they share half of their mass.
>
> (c) $-0.01$ against $-0.99$.
>
> (d) With disjoint supports $\mathrm{JS}=\log2$ for every distance. A constant has no slope.

**Question 14 (autoregressive).** (a) Parameters of a fully visible logistic belief network on 784 binary pixels? Of a NADE with 500 hidden units? (b) Multiplications per likelihood for NADE, and for 784 separate networks with 500 hidden units, in orders of magnitude? (c) MADE with $D=3$ and two hidden units of degree 1 and 2. Write both masks and check the product. (d) How many passes for a likelihood, how many for a sample?

> [!CHECKPOINT]
> **Answer 14.** (a) $\frac{784\cdot783}2+784=307\,720$. NADE: $2\cdot784\cdot500+784+500=785\,284$.
>
> (b) $O(DH)$, about $8\cdot10^5$; separate networks $O(D^2H)$, some $10^8$.
>
> (c) $\mathbf M_1=\begin{pmatrix}1&0&0\\1&1&0\end{pmatrix}$, $\ \mathbf M_2=\begin{pmatrix}0&0\\1&0\\1&1\end{pmatrix}$, $\ \mathbf M_2\mathbf M_1=\begin{pmatrix}0&0&0\\1&0&0\\2&1&0\end{pmatrix}$: strictly lower triangular. (The entries count the paths.)
>
> (d) One, and three.

### Section D — Sampling, evaluating, looking back

**Question 15 (a denoiser as sampler).** $x\in\{0,1\}$ with $p(1)=0.8$; the corruption flips the bit with probability $0.25$. (a) The ideal denoiser $p(x=1\mid\tilde x)$ for both $\tilde x$. (b) The transition matrix of the chain. (c) Its stationary distribution. (d) The second eigenvalue. What does it mean, and what would happen to it with less noise?

> [!CHECKPOINT]
> **Answer 15.** (a) $p(1\mid\tilde1)=\frac{0.8\cdot0.75}{0.6+0.05}=0.9231$; $\ p(1\mid\tilde0)=\frac{0.8\cdot0.25}{0.2+0.15}=0.5714$.
>
> (b) $T(1\mid1)=0.75\cdot0.9231+0.25\cdot0.5714=0.8352$; $\ T(1\mid0)=0.25\cdot0.9231+0.75\cdot0.5714=0.6593$.
>
> (c) $\pi_1=\frac{0.6593}{0.6593+0.1648}=0.8$, the data distribution.
>
> (d) $0.8352-0.6593=0.1758$: after each step 18% of the memory of the start is left. With less noise it goes to 1, and the chain freezes.

**Question 16 (evaluation).** (a) A model emits 99% noise and 1% excellent images. How much log-likelihood can it lose at most? How much is that in bits per pixel for 784 pixels? (b) One group models pixels in $[0,255]$, another in $[0,1]$. By how much do the log-densities of the *same* model differ? (c) A generator makes perfectly recognizable pictures of only two of ten classes, equally often. Inception score? (d) Construct a worthless generator with the score 10.

> [!CHECKPOINT]
> **Answer 16.** (a) $\log100=4.605$ nats; $4.605/(784\log2)=0.0085$ bits per pixel. Practically invisible.
>
> (b) $784\log255=4344$ nats, in favour of the smaller scale.
>
> (c) $I(\mathbf x;y)=\log2$, so the score is 2.
>
> (d) One memorized, clear image per class, each with probability $\frac1{10}$.

**Question 17 (continuation).** (a) $J(\theta)=\frac{0.1}2\theta^2-\cos5\theta$. From which blur $\sigma$ on is it convex? (b) Name the three ways in which continuation can fail. (c) Write curriculum learning as a continuation method. (d) In which space does a diffusion model do continuation?

> [!CHECKPOINT]
> **Answer 17.** (a) $J_\sigma''=0.1+25\,e^{-12.5\sigma^2}\cos5\theta\ge0$ everywhere iff $e^{-12.5\sigma^2}\le\frac1{250}$: $\sigma\ge0.665$.
>
> (b) Too many steps are needed; no blur makes the function convex; the minimum of the blurred function leads to a local one.
>
> (c) $J^{(t)}(\boldsymbol\theta)=\sum_{\mathbf x}\hat P_t(\mathbf x)L(\mathbf x;\boldsymbol\theta)$ with $\hat P_t\propto W_t\hat P$, where the weights of harder examples rise to 1.
>
> (d) In the space of densities: $p_\sigma=p_{\text{data}}*\mathcal N(\mathbf 0,\sigma^2\mathbf I)$ with a falling $\sigma$.

**Question 18 (the big picture).** In three sentences each: (a) Why do directed models have a hard posterior, and RBMs a hard prior? (b) Which idea of this Part lives on in GPT, which in BERT, and which in word2vec? (c) Why did unsupervised pretraining vanish from vision around 2012, and why did it return? (d) You have 50,000 unlabeled X-ray images and 300 labeled ones, and want a classifier. What do you do, and how do you evaluate it?

> [!CHECKPOINT]
> **Answer 18.** (a) In a directed model the causes are independent beforehand, but compete to explain the same effect (explaining away), so they become dependent afterwards. In an RBM no edges connect the hidden units, so given $\mathbf v$ they are independent. Summing out $\mathbf v$ couples them all, and the prior is complicated.
>
> (b) GPT: the chain rule, an autoregressive network. BERT: predicting hidden parts of the input, a denoising autoencoder, close to pseudolikelihood. Word2vec: telling true pairs from noise, after NCE.
>
> (c) Its first reason, making depth trainable, was taken over by ReLU, initialization, normalization and skip connections, while millions of labels were at hand. Its second reason, that $p(\mathbf x)$ informs about $p(y\mid\mathbf x)$, remained true. With much more unlabeled data and the better task "predict what is hidden" it paid off again.
>
> (d) Pretrain on the 50,000 (masked or denoising autoencoder, or a contrastive method; compare with an encoder pretrained on other images, P8.9), then fine-tune with few labels and strong regularization. Ignore the reconstruction error when you choose. Use cross-validation on the labeled images, split by *patient*, with a linear classifier on the frozen code as the baseline.

### Check the arithmetic

All numerical answers, recomputed.

```python
# Block 24 — the arithmetic of the Mastery Exam
import numpy as np
from itertools import product
from math import comb
sig = lambda a: 1/(1+np.exp(-a)); ln = np.log
print("Q1 ", sum(comb(5, j) for j in range(3)), "regions")
S = np.array([[3., 1.], [1., 3.]]); x = np.ones(2)
r = S @ np.linalg.solve(S + np.eye(2), x)
print("Q2 ", np.linalg.eigvalsh(S), "denoised", r, "score", r - x)
t = np.tanh(1.); print("Q3  r %.4f score %.4f" % (t, (t-.5)/.5))
J = .25*np.array([3., 4.])
print("Q4  ||J||^2 %.4f, KL slope %.4f" % (J @ J, .15/(.2*.8)))
V = np.array(list(product((0, 1), repeat=2)), float); w = ln([2., 3.])
pt = 1 + np.exp(V @ w); p = pt/pt.sum(); q = sig(V @ w)
pos = q[3]*np.ones(2); neg = (p*q) @ V
pv = lambda h: np.prod(np.where(V == 1, sig(w*h), 1-sig(w*h)), 1)
v1 = q[3]*pv(1) + (1-q[3])*pv(0)
print("Q6  p*16", (16*p).round(6), "gradient", (pos-neg).round(4),
      "CD-1", (pos - (v1*q) @ V).round(4))
d = np.array([1, 1, 2, 2.]); print("Q8  lambda %.4f" % (3*(d**2).mean()/(d**6).mean()))
h2, out = .5, []
for _ in range(200): h1 = sig(1+2*h2); h2 = sig(2*h1); out.append((h1, h2))
e = np.exp; Z = 2 + e(1) + e(3)
print("Q9  round 1 %.4f %.4f  limit %.4f %.4f" % (*out[0], *out[-1]),
      " exact %.4f %.4f" % ((e(1)+e(3))/Z, (1+e(3))/Z))
print("Q10 KL %.4f" % (.5*(1+.25-1-ln(.25))))
z, g = np.polynomial.hermite_e.hermegauss(20); g = g/g.sum(); f = (1+z)**2
for b in (0, 2, 4):
    u = (f-b)*z; print("Q11 baseline %d: mean %.3f variance %.3f"
                       % (b, g @ u, g @ u**2 - (g @ u)**2))
print("Q13 V %.4f JS %.4f" % (ln(.5), (ln(.5)+ln(4))/2))
print("Q14", 784*783//2 + 784, "parameters")
a, b = .6/.65, .2/.35; T11, T01 = .75*a+.25*b, .25*a+.75*b
print("Q15 %.4f %.4f  T(1,1) %.4f T(0,1) %.4f  stationary %.4f  eigenvalue %.4f"
      % (a, b, T11, T01, T01/(T01+1-T11), T11-T01))
print("Q16 %.3f nats, %.5f bits per pixel, rescaling %.1f nats"
      % (ln(100), ln(100)/784/ln(2), 784*ln(255)))
print("Q17 blur at least %.4f" % np.sqrt(ln(250)/12.5))
```

```text
Q1  16 regions
Q2  [2. 4.] denoised [0.8 0.8] score [-0.2 -0.2]
Q3  r 0.7616 score 0.5232
Q4  ||J||^2 1.5625, KL slope 0.9375
Q6  p*16 [2. 4. 3. 7.] gradient [0.3571 0.2946] CD-1 [0.3401 0.2717]
Q8  lambda 0.2308
Q9  round 1 0.8808 0.8534  limit 0.9390 0.8674  exact 0.9194 0.8501
Q10 KL 0.8181
Q11 baseline 0: mean 2.000 variance 30.000
Q11 baseline 2: mean 2.000 variance 18.000
Q11 baseline 4: mean 2.000 variance 14.000
Q13 V -0.6931 JS 0.3466
Q14 307720 parameters
Q15 0.9231 0.5714  T(1,1) 0.8352 T(0,1) 0.6593  stationary 0.8000  eigenvalue 0.1758
Q16 4.605 nats, 0.00847 bits per pixel, rescaling 4344.4 nats
Q17 blur at least 0.6646
```

### Scoring yourself

| Result | What to do next |
|---|---|
| Q6 and Q10 perfect (the exit test), at least 12 others solid | go to Part 12 |
| Q6 shaky | invent your own RBM with two visible and one hidden unit, and compute everything again. Then change one weight to $\log20$ and watch the error of CD |
| Q10 shaky | derive the identity "bound + KL" on three different days, starting from P5.3 |
| Section A weak | reread the two theorems of P11.2; they are short, and half of this Part rests on them |
| Q8 or Q9 weak | return to P6.7 and P6.10, then P11.5 and P11.6 |
| Section C weak | code a VAE on two-dimensional data from an empty file, before you touch images |
| Q15–Q17 weak | rerun Blocks 19 to 22 with other noise levels, and predict the table before you look |

---

## Where we go next

At the beginning of this Part we sent the teacher away. What remained was a pile of pictures and one question: what can be learned from data alone? The answer was: a landscape. We learned its slope, its height, a machine that throws into its valleys, a path through it. The same four or five ideas came back in new clothes every time: the bound, the two phases, the density ratio, the denoiser, the easy version first.

But look at what our learner has *never* done. It has watched. It classified, it described, it imagined. Not once did it *do* anything. No picture ever changed because of what the network answered. A child does not learn to ride a bicycle from a million photographs of bicycles. It gets on, falls off, and tries again.

**Part 12** lets the learner act. Now there is neither a label nor merely an observation, but a *consequence*: a reward, often late, and nobody says which of the last hundred decisions earned it. You will recognize several old friends. The expectation whose distribution depends on the parameters returns as the policy gradient, and its estimator is REINFORCE, baseline included. Dynamic programming returns from Part 6. And there is a new dilemma that no data set ever posed: should I use what I know, or find out what I do not?

After that we climb the last hill together, and look back over all twelve Parts, with an atlas that tells you which method to choose, and with examinations that mix everything.

You have learned to ask: *what does the world look like?* Now we ask: *what should I do in it?*
