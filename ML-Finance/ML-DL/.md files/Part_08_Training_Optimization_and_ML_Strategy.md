# Part 8 — Training, Regularization, Optimization and ML Strategy

*Unified from Nielsen (Ch. 3, 5), Goodfellow–Bengio–Courville (§5.9, Ch. 7, 8, 11, §12.1, §15.2), Bishop (§5.5), Murphy (§8.3, §16.5.6), Mitchell (§4.6.5, §4.8, §12.4), Bengio's* Learning Deep Architectures for AI *(§4.2, §9) and Andrew Ng's Course 2,* Improving Deep Neural Networks *(weeks 1–3), and Course 3,* Structuring Machine Learning Projects *(weeks 1–2, with both flight-simulator quizzes).*

---

## Before we begin

Part 7 ended with a promise and a worry. The promise: a deep network can represent almost anything, and backpropagation tells every weight in which direction to move. The worry: *none of that says training will work*. Gradients that travel through twenty layers may arrive as nothing. A valley a thousand times longer than it is wide defeats a single step size. And a network that reaches zero error on the training set may have learned the training set and nothing else.

This Part is about the three separate things that must go right:

1. **The training loss must go down.** That is *optimization*: initialization, step sizes, momentum, Adam, normalization, curvature.
2. **What was learned must still hold on new data.** That is *regularization*: weight decay, dropout, early stopping, augmentation, invariance.
3. **You must work on the right one of the two.** That is *strategy*: how to measure, how to diagnose, and how to decide on Monday morning what to do until Friday.

Most tired teams have trouble with the third point and believe they have trouble with the first.

> [!INTUITION]
> Training a network is like hiking down into a valley in fog, with a map drawn from yesterday's weather.
>
> *Optimization* is walking: how long is your step, do you keep your momentum, do you look at the curve of the ground under your feet? *Regularization* is remembering that the map is not the land: the deepest hole on the map may be a smudge of ink, so stop a little earlier, or prefer broad valleys. *Strategy* is looking at your watch and your altitude, and asking whether you are even on the right mountain.

**What I assume.** Eigenvalues, Taylor expansion and the condition number (P1.5); bias and variance (P1.3); MAP estimation and priors (P1.7); ridge and lasso (P2.2, P2.11); stochastic and online gradients (P2.9); backpropagation, error signals $\boldsymbol\delta^{[l]}$ and the gradient check (P7.4); the Hessian of a network and Hessian–vector products (P7.5); Bayesian networks (P7.8), which I will only cite here.

**What you should be able to do at the end** (the exit test from the syllabus):

1. Human error 0%, training error 1%, train-dev error 1.5%, dev error 10%. Name the main problem and two sensible next actions.
2. Show, for a quadratic loss, why early stopping behaves like $\ell_2$ regularization.

### The map of the territory

```mermaid
flowchart LR
    A["<b>P8.1</b><br/>Unstable gradients<br/>and initialization"] --> D["<b>P8.4</b><br/>First-order<br/>optimizers"]
    D --> E["<b>P8.5</b><br/>Second-order<br/>methods"]
    D --> F["<b>P8.6</b><br/>Batch norm and<br/>meta-algorithms"]
    B["<b>P8.2</b><br/>Regularization<br/>arsenal"] --> C["<b>P8.3</b><br/>Invariance and<br/>adversarial examples"]
    F --> G["<b>P8.7</b><br/>Tuning and<br/>debugging"]
    B --> G
    G --> H["<b>P8.8</b><br/>ML strategy"]
    H --> I["<b>P8.9</b><br/>Learning<br/>across tasks"]
    H --> J["<b>P8.10</b><br/>Frameworks<br/>and scale"]

    classDef opt fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef reg fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef strat fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef lab fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,D,E,F opt
    class B,C reg
    class G,H,I strat
    class J lab
```

| Module | Question it answers |
|---|---|
| **P8.1** Unstable gradients, initialization | Why do early layers learn slowly or explode, and how do I start so that they do not? |
| **P8.2** The regularization arsenal | How can a network be large and still not memorize? |
| **P8.3** Invariance, adversarial examples | How do I teach what must *not* change the answer? |
| **P8.4** First-order optimization | How do I walk down a narrow, noisy valley with gradients only? |
| **P8.5** Second-order optimization | What does curvature buy, and what does it cost? |
| **P8.6** Batch norm, meta-algorithms | Can I change the landscape instead of the walker? |
| **P8.7** Tuning and debugging | Which knobs first, on which scale, and is it a bug? |
| **P8.8** ML strategy | What should I do next? |
| **P8.9** Learning across tasks | When does knowledge from task A help task B? |
| **P8.10** Frameworks and scale | How is all this done in practice, and on many machines? |

### Notation, and a phrasebook for this Part

We keep Ng's column convention from Part 7: examples are columns, $[l]$ is a layer, $(i)$ an example. New here: $\{t\}$ is a **mini-batch**. $\alpha$ is the learning rate, $\lambda$ the regularization strength, $\mathbf g=\nabla J$ the gradient, $\mathbf H$ the Hessian, $\lambda_i$ (with an index) its eigenvalues.

| Idea | This guide (Ng) | Goodfellow et al. | Nielsen | Bishop / Murphy | Mitchell |
|---|---|---|---|---|---|
| learning rate | $\alpha$ | $\epsilon$ | $\eta$ | $\eta$ | $\eta$ |
| weight decay | $\frac{\lambda}{2m}\lVert\mathbf w\rVert^2$ | $\frac\alpha2\lVert\boldsymbol w\rVert^2$ | $\frac{\lambda}{2n}\sum w^2$ | $\frac\lambda2\lVert\mathbf w\rVert^2$ | $\gamma\sum w^2$ |
| momentum coefficient | $\beta$ | $\alpha$ | $\mu$ | — | $\alpha$ |
| momentum buffer | average: $\beta v+(1-\beta)g$ | sum: $\alpha\boldsymbol v-\epsilon\boldsymbol g$ | sum: $\mu v-\eta\nabla C$ | — | sum |
| second-moment decay | $\beta_2$ | $\rho$, $\rho_2$ | — | — | — |
| dropout parameter | `keep_prob`, the chance to **stay** | inclusion probability | fraction **dropped** | — | — |
| held-out set for choices | dev set | validation set | `validation_data` | validation set | validation set |

> [!PITFALL]
> **Five traps of vocabulary.**
>
> - The letter $\alpha$ is Ng's learning rate, Goodfellow's weight penalty *and* Goodfellow's momentum. Look at the sentence, not at the letter.
> - Ng's momentum **averages** gradients; everybody else's **sums** them. With the same learning rate, the sum takes steps $1/(1-\beta)$ times longer: ten times for $\beta=0.9$.
> - Ng divides the penalty by $m$. So the decay per step is $\alpha\lambda/m$, and the same $\lambda$ means less when the data set grows.
> - $\beta$ has three jobs: momentum, Adam's $\beta_1,\beta_2$, and the learned shift in batch normalization.
> - PyTorch's `Dropout(p)` takes the probability of **dropping**. Ng's `keep_prob` is $1-p$.

---

## P8.1 — Unstable Gradients and Weight Initialization

### Step 1 — Intuition

Whisper a sentence to the first person in a line of twenty. Each person passes on what was heard, a little more quietly. The last person hears nothing. Now let each person speak a little *louder* than what was heard. The last one is shouting nonsense. Only when each person repeats at *exactly* the volume received does the message arrive.

A deep network is such a line, twice. Activations travel forward through it, error signals travel backward. Every layer multiplies the signal by something. Twenty numbers slightly below one multiply to nothing; twenty numbers slightly above one multiply to a giant.

> [!INTUITION]
> The problem is not that gradients are small, or that they are large. The problem is that they are **products**, and products of many factors are never of moderate size by accident. Somebody has to arrange it. That somebody is you, at the moment of initialization.

### Step 2 — Visual mental model

```text
 forward:   x --[W1]--> a1 --[W2]--> a2 -- ... --[W20]--> a20      size: product of 20 gains
 backward:  d1 <--W2'-- d2 <--W3'-- d3 ... <--W20'-- d20 <-- loss  size: product of 19 gains

 gain per layer        after 20 layers
     0.50   ........   0.000001        whisper: the first layers learn nothing
     0.90   ........   0.12
     1.00   ........   1               message arrives
     1.10   ........   6.7
     1.50   ........   3325            shouting: the first step destroys the network
```

Nielsen measured it on MNIST with sigmoid layers of 30 neurons, right after a random start. The "speed" of a hidden layer is the length of its error vector $\lVert\boldsymbol\delta^{[l]}\rVert$, that is, the size of the bias gradient.

| Hidden layers | layer 1 | layer 2 | layer 3 | layer 4 |
|---|---|---|---|---|
| 2 | 0.07 | 0.31 | | |
| 3 | 0.012 | 0.060 | 0.283 | |
| 4 | 0.003 | 0.017 | 0.070 | 0.285 |

Read the last row. The first layer learns about a **hundred times more slowly** than the fourth. And the first layer is the one that sees the picture.

### Step 3 — Full development

#### The simplest deep network

Take Nielsen's chain: one neuron per layer, three hidden layers, one output. Write $z_j=w_ja_{j-1}+b_j$, $a_j=\sigma(z_j)$, cost $C(a_4)$. How does $C$ react to the very first bias?

Push $b_1$ by $\Delta b_1$ and follow the push:

- $\Delta a_1\approx\sigma'(z_1)\,\Delta b_1$, because $a_1=\sigma(w_1a_0+b_1)$.
- $\Delta z_2=w_2\Delta a_1$, then $\Delta a_2\approx\sigma'(z_2)\,w_2\,\sigma'(z_1)\,\Delta b_1$.
- Every further layer adds one factor $w_j$ and one factor $\sigma'(z_j)$.

At the end

$$
\frac{\partial C}{\partial b_1}=\sigma'(z_1)\;w_2\,\sigma'(z_2)\;w_3\,\sigma'(z_3)\;w_4\,\sigma'(z_4)\;\frac{\partial C}{\partial a_4}.
$$

For the third bias the push starts later, so two pairs are missing:

$$
\frac{\partial C}{\partial b_3}=\sigma'(z_3)\;w_4\,\sigma'(z_4)\;\frac{\partial C}{\partial a_4}.
$$

Now the slope of the sigmoid: $\sigma'=\sigma(1-\sigma)$ is largest at $\sigma=\frac12$, where it is $\frac14$. With weights drawn from $\mathcal N(0,1)$ most satisfy $\lvert w_j\rvert\lt1$. Then every pair obeys $\lvert w_j\sigma'(z_j)\rvert\lt\frac14$, and the two extra pairs of $b_1$ make its gradient **at least sixteen times smaller** (up to the slightly different last slopes). Four more layers cost another factor of $256$. This is the **vanishing gradient problem**.

It is easy to build the opposite. Choose $w_j=100$ and biases $b_j=-100\,a_{j-1}$, so that all $z_j=0$ and all slopes are $\frac14$. Each pair is now $100\cdot\frac14=25$, and three pairs give $15\,625$. This is the **exploding gradient problem**.

> [!KEY]
> **The unstable gradient problem.** The gradient of an early layer is a product of terms from all later layers. Unless something balances these terms, layers learn at wildly different speeds. Vanishing and exploding are two faces of one instability.

#### The same with matrices

For real layers we use BP2 of Part 7, $\boldsymbol\delta^{[l]}=\mathbf D^{[l]}\mathbf W^{[l+1]\top}\boldsymbol\delta^{[l+1]}$ with $\mathbf D^{[l]}=\mathrm{diag}\big(g'(\mathbf z^{[l]})\big)$, and unroll it:

$$
\boldsymbol\delta^{[l]}=\mathbf D^{[l]}\mathbf W^{[l+1]\top}\,\mathbf D^{[l+1]}\mathbf W^{[l+2]\top}\cdots\mathbf D^{[L-1]}\mathbf W^{[L]\top}\,\mathbf D^{[L]}\,\nabla_{\mathbf a}\mathcal L .
$$

Taking norms gives the bound

$$
\lVert\boldsymbol\delta^{[l]}\rVert\le\Big(\prod_{k=l+1}^{L}\lVert\mathbf W^{[k]}\rVert\;\max_j\lvert g'(z^{[k]}_j)\rvert\Big)\;\max_j\lvert g'(z^{[l]}_j)\rvert\;\lVert\nabla_{\mathbf a}\mathcal L\rVert .
$$

For sigmoids each slope is at most $\frac14$. If the spectral norms $\lVert\mathbf W^{[k]}\rVert$ stay below 4, the product shrinks geometrically. In Ng's cleanest example the activations are linear and every $\mathbf W^{[l]}$ is $c\,\mathbf I$. Then $\hat y$ carries the factor $c^{L-1}$. For $L=50$, $c=1.5$ gives $4\times10^8$, and $c=0.5$ gives $2\times10^{-15}$. The gradients do the same.

#### Can large weights save the sigmoid?

"If $\lvert w\sigma'\rvert$ is too small, make $w$ large!" Tempting, and wrong. The slope is $\sigma'(wa+b)$: the same $w$ that multiplies also drives $z$ into the flat region. Nielsen asks how wide the useful range is. Let us solve it.

We need $\lvert w\rvert\,u(1-u)\ge1$ with $u=\sigma(wa+b)$. The equation $u(1-u)=1/\lvert w\rvert$ has the roots

$$
u_\pm=\frac{1\pm\sqrt{1-4/\lvert w\rvert}}2 ,
$$

which are real only if $\lvert w\rvert\ge4$. The roots satisfy $u_++u_-=1$ and $u_+u_-=1/\lvert w\rvert$. In terms of $z=\ln\frac{u}{1-u}$ the useful range is symmetric, from $-z_+$ to $z_+$, with

$$
z_+=\ln\frac{u_+}{u_-}=\ln\Big(\frac{1-u_-}{u_-}\Big)=\ln\big(\lvert w\rvert u_+-1\big).
$$

Divide by $\lvert w\rvert$ to return from $z$ to the input $a$. The interval of inputs for which the gradient does not shrink has width

$$
\frac{2}{\lvert w\rvert}\ln\Big(\frac{\lvert w\rvert\big(1+\sqrt{1-4/\lvert w\rvert}\big)}{2}-1\Big).
$$

Block 2 finds its maximum: **0.45**, at $\lvert w\rvert\approx6.9$. So even with the best weight, the previous activation must lie in one particular window narrower than half of its range $[0,1]$, in *every* layer, to avoid a loss. That will not happen by luck. This is why sigmoid gradients nearly always vanish, and why hidden layers today use units with slope 1 over half of their domain.

#### First repair: normalize the inputs

Before we touch the weights, look at the first signal, $\mathbf x$ itself. Compute on the **training set**

$$
\mu_j=\frac1m\sum_ix_j^{(i)},\qquad\sigma_j^2=\frac1m\sum_i\big(x_j^{(i)}-\mu_j\big)^2,\qquad x_j\leftarrow\frac{x_j-\mu_j}{\sigma_j}.
$$

Why does it help? For a linear unit with squared error the Hessian is the matrix of second moments,

$$
\mathbf H=\frac1m\sum_i\mathbf x^{(i)}\mathbf x^{(i)\top}=\mathrm{Cov}(\mathbf x)+\boldsymbol\mu\boldsymbol\mu^\top .
$$

A feature between 1 and 1000 next to one between 0 and 1 gives eigenvalues that differ by a factor of about a million. A large mean adds the giant eigenvalue $\lVert\boldsymbol\mu\rVert^2$ on top. Gradient descent needs a step below $2/\lambda_{\max}$ and then crawls along $\lambda_{\min}$ (P1.5). After normalization all diagonal entries are 1 and the mean term is gone. Ng's picture: the cigar becomes a bowl.

> [!WARNING]
> Compute $\boldsymbol\mu$ and $\boldsymbol\sigma$ on the training set **once**, store them with the model, and apply the *same numbers* to dev, test and live data. If you normalize the test set by its own statistics, you apply a different function to the same picture, and one test example alone would always become zero.

What about the weights?

#### Second repair: keep the variance

We want every layer to pass on the volume it receives. Take one unit $z=\sum_{j=1}^{n}w_ja_j$ with $n=n^{[l-1]}$ inputs. Assume at initialization:

- (a) the $w_j$ are independent, with mean 0 and variance $\mathrm{Var}(w)$;
- (b) they are independent of the inputs $a_j$;
- (c) the bias is 0.

**Forward.** Then $\mathbb E[z]=0$. In $\mathbb E[z^2]$ all mixed terms contain $\mathbb E[w_jw_k]=0$ and drop out. What remains is

$$
\mathrm{Var}(z)=\sum_j\mathbb E[w_j^2]\,\mathbb E[a_j^2]=n^{[l-1]}\,\mathrm{Var}(w)\,\mathbb E[a^2].
$$

Note $\mathbb E[a^2]$, not $\mathrm{Var}(a)$: the mean of the activations counts too. The recipe now depends on what the activation did to the previous $z$.

*Nielsen, sigmoid.* Suppose half of $n=1000$ inputs are 1, the rest 0, and weights and bias are $\mathcal N(0,1)$. Then $z$ is a sum of 501 standard Gaussians and has standard deviation $\sqrt{501}\approx22.4$. Almost every hidden neuron starts saturated. With $w\sim\mathcal N(0,1/n_{\rm in})$ the standard deviation becomes $\sqrt{500/1000+1}=\sqrt{3/2}\approx1.22$. In his experiment (30 hidden neurons) the first epoch jumped from below 87% to almost 93%. The final accuracy was about equal: *initialization changes the speed first*, and only sometimes the destination.

*Xavier (Glorot), tanh.* Near zero $\tanh z\approx z$, so $\mathbb E[a^2]\approx\mathrm{Var}(z^{[l-1]})$ and

$$
\mathrm{Var}(z^{[l]})=n^{[l-1]}\mathrm{Var}(w)\,\mathrm{Var}(z^{[l-1]})\quad\Longrightarrow\quad\boxed{\mathrm{Var}(w)=\frac1{n^{[l-1]}}}
$$

*He, ReLU.* Now $a=\max(0,z)$, and $z$ is symmetric around 0. Exactly half of the second moment survives: $\mathbb E[a^2]=\frac12\mathbb E[z^2]$. To compensate, double the variance:

$$
\mathrm{Var}(z^{[l]})=\tfrac12n^{[l-1]}\mathrm{Var}(w)\,\mathrm{Var}(z^{[l-1]})\quad\Longrightarrow\quad\boxed{\mathrm{Var}(w)=\frac2{n^{[l-1]}}}
$$

**Backward.** The same argument runs the other way. From $\delta^{[l]}_j=g'(z_j)\sum_kw_{kj}\delta^{[l+1]}_k$ with the sum over $n^{[l+1]}$ units,

$$
\mathrm{Var}(\delta^{[l]})=n^{[l+1]}\,\mathrm{Var}(w)\,\mathbb E[g'(z)^2]\,\mathrm{Var}(\delta^{[l+1]}).
$$

For tanh near zero $\mathbb E[g'^2]\approx1$, for ReLU $\frac12$. So the backward pass asks for $\mathrm{Var}(w)=1/n_{\rm out}$, while the forward pass asked for $1/n_{\rm in}$. Both hold only in a square layer. Glorot and Bengio proposed the compromise

$$
\boxed{\mathrm{Var}(w)=\frac{2}{n_{\rm in}+n_{\rm out}}}\qquad\text{or}\qquad w\sim U\Big[-\sqrt{\tfrac{6}{n_{\rm in}+n_{\rm out}}},\;\sqrt{\tfrac{6}{n_{\rm in}+n_{\rm out}}}\Big].
$$

The $\sqrt6$ is no magic: a uniform variable on $[-r,r]$ has variance $r^2/3$, and $6/3=2$.

For ReLU, choosing only one of the two conditions is enough. With $\mathrm{Var}(w)=2/n_{\rm in}$ the backward gains multiply to $\prod_ln^{[l]}/n^{[l-1]}$, a ratio of the last width to the first. The product telescopes, so it does not grow with depth.

| Hidden units | Rule | Code (`n = n[l-1]`) |
|---|---|---|
| sigmoid | $1/n_{\rm in}$ (Nielsen) | `randn(...) * np.sqrt(1/n)` |
| tanh | $1/n_{\rm in}$ or $2/(n_{\rm in}+n_{\rm out})$ | `randn(...) * np.sqrt(1/n)` |
| ReLU and relatives | $2/n_{\rm in}$ (He) | `randn(...) * np.sqrt(2/n)` |
| biases | 0 in most cases | `zeros((n_l, 1))` |

Ng's advice: treat the constant in the numerator as a hyperparameter too, but one of low priority.

> [!TEACHER NOTE]
> **When is a nonzero bias right?** Goodfellow §8.4 gives three cases. (1) *Output units*: start at the base rate. If class 1 has frequency 0.01, set $b=\ln\frac{0.01}{0.99}=-4.6$; then the network does not waste its first epochs learning that positives are rare. For softmax solve $\mathrm{softmax}(\mathbf b)=\mathbf c$ for the class frequencies $\mathbf c$. (2) *ReLU hidden units*: $b=0.1$ makes most units active at the start; this is a habit and fits badly with some initializers. (3) *Gates*: the forget gate of an LSTM gets bias 1, so that it remembers by default (Part 10).

#### Other ways to start

- **Orthogonal matrices with a gain** (Saxe et al.). An orthogonal $\mathbf W$ preserves the length of *every* vector exactly, in both directions, not only on average. The gain $\phi$ repairs what the nonlinearity takes away ($\sqrt2$ for ReLU).
- **Sparse initialization** (Martens). Each unit gets exactly $k$ nonzero incoming weights. The total input stays independent of $n$ without making every single weight tiny. The price: a strong prior on a few arbitrary connections.
- **Let the data decide** (Mishkin and Matas). Feed one mini-batch, measure the standard deviation of each layer's output, divide the weights by it, continue with the next layer. This automates the derivation above and needs no assumptions about $g$.
- **Never zeros, never equal.** We proved in P7.2 that identical units stay identical forever.

> [!NOTE]
> Why not simply choose weights that are "small to be safe"? In a shallow network that is fine. In a deep one it is the whisper. Block 1 shows a tanh network with standard deviation 0.01: after 20 layers the signal is $10^{-17}$ of what it should be.

### Step 4 — Algorithmic recipe

1. Normalize each input feature with training statistics. Store $\boldsymbol\mu,\boldsymbol\sigma$.
2. Draw $\mathbf W^{[l]}$ with variance $2/n^{[l-1]}$ for ReLU, $1/n^{[l-1]}$ for tanh. Biases 0, output bias at the base rate.
3. Run one mini-batch. Print the standard deviation of $\mathbf Z^{[l]}$ and of $\mathrm d\mathbf Z^{[l]}$ per layer. They should stay within a factor of a few.
4. If they drift, rescale layer by layer, or add normalization layers (P8.6) or skip connections (Part 9).

```python
# Block 1 — How signals and gradients survive (or die) in a 20-layer network
import numpy as np
rng = np.random.default_rng(0)
L, n, m = 20, 200, 300
X = rng.standard_normal((n, m))                     # normalized inputs, examples in columns

sig = lambda z: 1 / (1 + np.exp(-z))
acts = {"sigmoid": (sig, lambda z: sig(z) * (1 - sig(z))),
        "tanh":    (np.tanh, lambda z: 1 - np.tanh(z)**2),
        "relu":    (lambda z: np.maximum(0, z), lambda z: (z > 0) * 1.0)}

def probe(act, std):
    g, dg = acts[act]
    A, Ws, Zs = X, [], []
    for _ in range(L):                               # forward pass
        W = rng.standard_normal((n, n)) * std
        Z = W @ A
        A = g(Z); Ws.append(W); Zs.append(Z)
    D = rng.standard_normal((n, m)) * dg(Zs[-1])     # a unit error enters at the top
    first = np.linalg.norm(D)
    for l in range(L - 1, 0, -1):                    # delta[l] = W^T delta[l+1] * g'(Z)
        D = (Ws[l].T @ D) * dg(Zs[l - 1])
    return np.std(Zs[0]), np.std(Zs[-1]), np.linalg.norm(D) / first

print(f"{'activation':<10}{'init std':<16}{'std z[1]':>10}{'std z[20]':>11}"
      f"{'|d[1]|/|d[20]|':>17}")
for act, name, std in [("sigmoid", "1 (old habit)", 1.0),
                       ("sigmoid", "sqrt(1/n)", np.sqrt(1 / n)),
                       ("tanh", "1", 1.0), ("tanh", "0.01", 0.01),
                       ("tanh", "sqrt(1/n)", np.sqrt(1 / n)),
                       ("relu", "0.01", 0.01), ("relu", "sqrt(1/n)", np.sqrt(1 / n)),
                       ("relu", "sqrt(2/n)", np.sqrt(2 / n)),
                       ("relu", "sqrt(4/n)", np.sqrt(4 / n))]:
    a, b, r = probe(act, std)
    print(f"{act:<10}{name:<16}{a:>10.3g}{b:>11.3g}{r:>17.3g}")
```

```text
activationinit std          std z[1]  std z[20]   |d[1]|/|d[20]|
sigmoid   1 (old habit)         14.2       9.75             23.2
sigmoid   sqrt(1/n)                1       0.54         9.93e-13
tanh      1                     14.2       13.7         2.39e+08
tanh      0.01                 0.142   1.04e-17          7.4e-17
tanh      sqrt(1/n)            0.993       0.16              0.2
relu      0.01                 0.142   2.04e-20         1.14e-19
relu      sqrt(1/n)                1   0.000956          0.00128
relu      sqrt(2/n)             1.42       1.27             1.06
relu      sqrt(4/n)                2   1.09e+03              688
```

Read the table slowly; each row is a lesson.

- **Sigmoid with $\sqrt{1/n}$**: the forward signal is healthy, the backward one is dead: $10^{-12}$. No surprise: with $z$ near 0 every slope is close to $\frac14$, and $0.25^{19}=3.6\times10^{-12}$. Initialization cannot repair a slope of $\frac14$.
- **Sigmoid with the old habit** has a last-to-first ratio that is not small at all. But look at the standard deviation of $z$: 14. Nearly all units are saturated, and what gets through passes the few that are not. A norm can look healthy while most units receive nothing. In Nielsen's narrow layers of 30 units the same start gave the vanishing numbers of Step 2.
- **tanh with standard deviation 1** explodes: $2\times10^8$. **ReLU with 0.01** vanishes.
- **tanh with $\sqrt{1/n}$** loses a factor of 5 in 20 layers, because $\tanh$ squeezes a little; hence the gains slightly above 1 in some libraries.
- **ReLU: $\sqrt{1/n}$, $\sqrt{2/n}$, $\sqrt{4/n}$** give $0.0013$, $1.06$ and $688$. A factor $\sqrt2$ in the start separates death from explosion.

The second block checks the formula for the useful interval and Nielsen's standard deviations, and shows what normalization does to the condition number.

```python
# Block 2 — Why a sigmoid cannot easily save itself with large weights; why 1/sqrt(n_in)
import numpy as np
from math import erf, sqrt
w = np.linspace(4.0001, 60, 200_000)
width = (2 / w) * np.log(w * (1 + np.sqrt(1 - 4 / w)) / 2 - 1)
k = width.argmax()
print(f"widest useful input interval: {width[k]:.4f} at |w| = {w[k]:.2f}")
for v in (5, 6.9, 20, 100):
    print(f"  |w|={v:>5}: width = {2/v*np.log(v*(1+sqrt(1-4/v))/2-1):.3f}")

s = lambda z: 1 / (1 + np.exp(-z))
rng = np.random.default_rng(0)
x = np.r_[np.ones(500), np.zeros(500)]               # Nielsen's input: half on, half off
for name, sd in [("w ~ N(0,1)", 1.0), ("w ~ N(0,1/n)", 1 / sqrt(1000))]:
    z = (rng.standard_normal((20_000, 1000)) * sd) @ x + rng.standard_normal(20_000)
    theory = sqrt(500 * sd**2 + 1)
    print(f"{name:<13} std z = {z.std():6.3f} (theory {theory:6.3f})   "
          f"P(|z|>4) = {np.mean(abs(z) > 4):.4f}   slope = {(s(z)*(1-s(z))).mean():.4f}")

R = np.c_[rng.uniform(1, 1000, 2000), rng.uniform(0, 1, 2000)]   # two badly scaled features
Z = (R - R.mean(0)) / R.std(0)
cond = lambda A: np.linalg.cond(np.c_[np.ones(len(A)), A].T @ np.c_[np.ones(len(A)), A])
print(f"condition number of X^T X (with bias): raw {cond(R):.3g}, normalized {cond(Z):.3g}")
```

```text
widest useful input interval: 0.4477 at |w| = 6.89
  |w|=    5: width = 0.385
  |w|=  6.9: width = 0.448
  |w|=   20: width = 0.289
  |w|=  100: width = 0.092
w ~ N(0,1)    std z = 22.320 (theory 22.383)   P(|z|>4) = 0.8551   slope = 0.0180
w ~ N(0,1/n)  std z =  1.240 (theory  1.225)   P(|z|>4) = 0.0018   slope = 0.1921
condition number of X^T X (with bias): raw 5.12e+06, normalized 1.03
```

With the old start 86% of the hidden neurons begin with $\lvert z\rvert\gt4$, where the slope is below $0.018$. And normalization lowers the condition number from five million to one.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Nielsen Ch. 5 | The chain of single neurons, the measured speeds, the word "unstable". The best explanation in print. |
| Nielsen Ch. 3 | $1/\sqrt{n_{\rm in}}$ from $\sqrt{501}$; the honest remark that the final accuracy was almost the same. |
| Ng C2 W1 | $1.5^L$ against $0.5^L$; normalization with stored training statistics; the table of numerators. |
| Goodfellow §8.4 | Orthogonal, sparse and data-driven initialization; biases; the warning that our understanding is still primitive. |
| Glorot and Bengio 2010 (via both) | Forward and backward variance, and the compromise. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Using `np.random.rand` (uniform on $[0,1]$) instead of `randn`: all weights positive, all units nearly equal.
> - Using $n^{[l]}$ instead of $n^{[l-1]}$. In `W.shape = (n_l, n_prev)` it is the **second** number.
> - Normalizing with statistics of train and test together. That leaks information.
> - Dividing by $\sigma_j=0$ for a constant feature. Drop the feature or add a small constant.
> - Believing that He initialization cures sigmoid networks. It cannot change the factor $\frac14$.

Check yourself.

> [!CHECKPOINT]
>
> 1. Why sixteen, in "the gradient of $b_1$ is at least sixteen times smaller than that of $b_3$"? *(Two extra pairs $w\sigma'$, each below $\frac14$.)*
> 2. A tanh layer has 400 inputs and 100 units. Standard deviations by the simple rule and by Glorot's? *($1/20=0.05$ and $\sqrt{2/500}=0.063$.)*
> 3. Where does the 2 in He's rule come from? *(ReLU deletes half of the second moment.)*
> 4. Nielsen asks: would an activation with a much larger derivative avoid the problem? *(It avoids vanishing and invites exploding. The instability is in the product.)*
> 5. Your colleague normalizes the test set with the mean of the test set. What is wrong? *(The same input now gives different outputs depending on its neighbours, and the model was fitted to another scale.)*

---

## P8.2 — The Regularization Arsenal

### Step 1 — Intuition

Enrico Fermi was once shown a model that agreed beautifully with an experiment. He asked how many free parameters it had. "Four", was the answer. Fermi replied that his friend von Neumann used to say: with four parameters I can fit an elephant, and with five I can make him wiggle his trunk.

Nielsen's small network has almost 24 000 parameters, and he trained it on 1000 digits. The cost on the training data fell smoothly to zero for 400 epochs. The accuracy on test data stopped improving near epoch 280, at 82.27%, and the test *cost* had been getting worse since about epoch 15. The training accuracy reached 100%. The network had learned the pictures, not the digits.

You can use fewer parameters. But large networks are more powerful, and we would like to keep that power. **Regularization** is every change of the learning algorithm that is meant to reduce the test error, though possibly not the training error (Goodfellow §5.2).

> [!INTUITION]
> Regularizers look like a bag of unrelated tricks. Almost all of them say one of three sentences:
>
> - *"Prefer simple explanations."* L2, L1, max-norm, early stopping, soft weight sharing, pruning.
> - *"Do not depend on any single detail."* Dropout, input and weight noise, label smoothing.
> - *"I know something about the world."* Data augmentation, tangent propagation, parameter sharing, multi-task learning.

### Step 2 — Visual mental model

```text
 cost                                       w2
  |\                                         |        ___________
  | \      dev                               |      /     w*      \    w* = best on training
  |  \    ___--------                        |     |       x       |   elongated bowl
  |   \__/    ^ gap = memorizing             |      \_____________/
  |    \  *  <- stop here                    |  ,--.  /
  |     \____                                | ( o--x~   <- L2: circle around 0 pulls back
  |          \_____ train                    |  `--'     mostly along FLAT directions
  +------------------ epochs                 +---------------------- w1
   early stopping: limit the path             weight decay: limit the length
```

The two pictures are the same picture. We will prove it: along a flat direction neither the short walk nor the weak spring lets the weights get far.

### Step 3 — Full development

#### L2 regularization (weight decay)

Ng and Nielsen add to the cost, for all weights but not the biases,

$$
\tilde J=J+\frac{\lambda}{2m}\sum_{l=1}^{L}\lVert\mathbf W^{[l]}\rVert_F^2 ,\qquad\lVert\mathbf W\rVert_F^2=\sum_{i,j}W_{ij}^2 .
$$

The gradient gains the term $\frac\lambda m\mathbf W$, and the update becomes

$$
\mathbf W\leftarrow\mathbf W-\alpha\Big(\mathrm d\mathbf W+\frac\lambda m\mathbf W\Big)=\underbrace{\Big(1-\frac{\alpha\lambda}{m}\Big)}_{\text{shrink factor}}\mathbf W-\alpha\,\mathrm d\mathbf W .
$$

Every step first shrinks the weights a little and then follows the data. That is why the method is called **weight decay**. Take Nielsen's numbers: $\alpha=0.5$, $\lambda=0.1$, $m=1000$. The factor is $0.99995$. One epoch has 100 mini-batches of ten, so in 400 epochs a weight that the data never use is multiplied by $0.99995^{40000}=0.135$.

When Nielsen returned to all 50 000 images he raised $\lambda$ to $5.0$. The reason is in the formula: the factor contains $\lambda/m$, and to keep it fixed $\lambda$ must grow with $m$. Results: with 1000 images the accuracy rose from 82.27% to 87.1%; with 50 000 from 95.49% to 96.49%; a net of 100 hidden neurons reached 97.92%, and 98.04% with a little tuning.

**Why no penalty on biases?** A bias shifts one unit and touches no input. It has no neighbours to conspire with, it is well determined by the data, and a large bias can be needed to place a threshold. Penalizing it adds bias (in the statistical sense) and saves little variance.

##### What weight decay does, direction by direction

Goodfellow §7.1.1 uses the penalty $\frac\alpha2\lVert\mathbf w\rVert^2$; let me write $\lambda'=\lambda/m$ for its strength. Approximate the unregularized cost near its minimum $\mathbf w^*$ by a quadratic:

$$
\hat J(\mathbf w)=J(\mathbf w^*)+\tfrac12(\mathbf w-\mathbf w^*)^\top\mathbf H(\mathbf w-\mathbf w^*).
$$

There is no linear term, because the gradient at a minimum is zero, and $\mathbf H$ is positive semidefinite. Add the penalty and set the gradient to zero at $\tilde{\mathbf w}$:

$$
\lambda'\tilde{\mathbf w}+\mathbf H(\tilde{\mathbf w}-\mathbf w^*)=0\quad\Longrightarrow\quad\tilde{\mathbf w}=(\mathbf H+\lambda'\mathbf I)^{-1}\mathbf H\mathbf w^* .
$$

Diagonalize $\mathbf H=\mathbf Q\boldsymbol\Lambda\mathbf Q^\top$ and look along the eigenvectors:

$$
\boxed{\;(\mathbf Q^\top\tilde{\mathbf w})_i=\frac{\lambda_i}{\lambda_i+\lambda'}\,(\mathbf Q^\top\mathbf w^*)_i\;}
$$

- Steep direction, $\lambda_i\gg\lambda'$: factor near 1. The data insist, and the penalty gives way.
- Flat direction, $\lambda_i\ll\lambda'$: factor near 0. The data do not care, and the penalty decides.

So weight decay does not shrink everything alike. It removes the components *that did not matter for the training cost*. The number $\gamma=\sum_i\lambda_i/(\lambda_i+\lambda')$ counts the directions that survive: the **effective number of parameters** (P2.3). For linear regression $\mathbf H=\mathbf X\mathbf X^\top$ in our column convention, and the formula is ridge regression.

> [!MATH]
> **By hand.** $\mathbf w^*=(4,4)$ in eigen-coordinates, eigenvalues $9$ and $0.25$, $\lambda'=1$. Then $\tilde w_1=\frac{9}{10}\cdot4=3.6$ and $\tilde w_2=\frac{0.25}{1.25}\cdot4=0.8$. The steep component loses 10%, the flat one 80%. Effective parameters: $0.9+0.2=1.1$ out of 2.

Let me add two more views.

**The Bayesian view.** $\exp(-\frac{\lambda'}{2}\lVert\mathbf w\rVert^2)$ is a Gaussian prior; the regularized minimum is the MAP estimate (P1.7).

**The view of the nonlinearity (Ng).** Small weights give small $z$. For $\tanh$, small $z$ means the nearly linear middle. A network of nearly linear layers is nearly a linear model, which cannot draw a wild boundary. This is a picture, not a proof, but it is a good one. It also shows the danger: too large a $\lambda$ gives a linear model.

> [!NOTE]
> **Is simpler really truer?** Nielsen warns us with two stories. In the 1940s the physicist Marcel Schein announced a new particle. Hans Bethe looked at the photographic plates and found, for each one, some ordinary problem that explained it. Schein protested: Bethe needed a different theory for every plate, while he had *one* hypothesis that explained them all. Bethe answered that the only difference was that Schein's explanation was wrong and all of his own were right. Nature agreed with Bethe: the *simple* explanation was the false one.
>
> And in 1859 Le Verrier found that Mercury's orbit deviates a little from Newton's theory. Small changes of Newton's law could explain it. The truth was general relativity, a far more complicated theory, which also predicted much else correctly.
>
> So: which of two explanations is simpler is a subtle question; simplicity is a guide to be used with great caution; and the true test is not simplicity but success in *new* situations. That regularization helps is an empirical fact with a story attached, not a law.

##### A consistency check from Bishop

One penalty for all layers has a hidden flaw (Bishop §5.5.1). Rescale the inputs, $\mathbf x\to a\mathbf x$. The network can compensate exactly by $w\to w/a$ in the first layer. A good regularizer should give an equivalent network. But $\frac\lambda2\sum w^2$ over *all* weights treats the layers alike, and changes its preference. The cure is one coefficient per layer, with biases left out:

$$
\frac{\lambda_1}2\sum_{w\in\mathcal W_1}w^2+\frac{\lambda_2}2\sum_{w\in\mathcal W_2}w^2 .
$$

If the first-layer weights become $w/a$, then $\lambda_1\to a^2\lambda_1$ leaves everything unchanged; if targets are scaled by $c$ and the output weights become $cw$, then $\lambda_2\to c^{-2}\lambda_2$. (Bishop prints other exponents; see the table of corrections.) The practical lesson: normalize inputs, or one $\lambda$ is not one $\lambda$.

#### L1 regularization

The penalty $\lambda'\sum_i\lvert w_i\rvert$ has gradient $\lambda'\,\mathrm{sgn}(w_i)$. L2 pulls in proportion to the weight; L1 pulls with **constant force**. Large weights feel L1 less than L2, small weights feel it more, and are pulled all the way to zero.

With a diagonal Hessian we can solve it exactly, one coordinate at a time:

$$
\min_{w_i}\ \tfrac12H_{ii}(w_i-w_i^*)^2+\lambda'\lvert w_i\rvert\quad\Longrightarrow\quad\tilde w_i=\mathrm{sgn}(w^*_i)\,\max\Big(\lvert w^*_i\rvert-\frac{\lambda'}{H_{ii}},\,0\Big).
$$

*Proof.* Take $w^*_i\gt0$. For $w_i\gt0$ the derivative $H_{ii}(w_i-w_i^*)+\lambda'$ vanishes at $w_i^*-\lambda'/H_{ii}$, valid if this is positive. Otherwise the derivative is positive for every $w_i\gt0$ and negative for every $w_i\lt0$, so the minimum sits exactly at the kink, 0. The case $w^*_i\lt0$ is the mirror image. $\blacksquare$

L1 produces exact zeros and so selects features; L2 multiplies by a positive factor and never does. L1 is MAP with a Laplace prior; the full story with soft thresholding, LARS and proximal steps is in P2.11.

#### Max-norm: a wall instead of a spring

A penalty and a constraint are two views of one thing (KKT, P1.6): each $\lambda'$ corresponds to a radius $k$ with $\Omega(\mathbf w)\le k$. In practice the constraint can be better. A constraint with projection acts *only when the weights leave the region*. It does not push small weights toward zero, so it does not trap units that are nearly dead, and it stops the runaway loop "large weights, large gradients, larger weights". Hinton recommends it together with a high learning rate, and applied **per unit**: after each step

$$
\mathbf w_j\leftarrow\mathbf w_j\cdot\min\Big(1,\frac{c}{\lVert\mathbf w_j\rVert}\Big),
$$

where $\mathbf w_j$ are the incoming weights of unit $j$. Constraining each unit, rather than the whole matrix, keeps one unit from taking the entire budget.

#### Early stopping

Train, measure the dev cost every so often, keep a copy of the best parameters, and stop when there has been no improvement for a while (the **patience**). Return the copy, not the last state. It costs one dev evaluation now and then and a second copy of the weights. No change of the cost function. Goodfellow calls it probably the most common form of regularization in deep learning.

Mitchell saw it already in 1997 in face and robot data: the weights start small and grow, so *the number of iterations is a complexity parameter*.

##### Theorem: on a quadratic bowl, early stopping is L2

Let $\hat J$ be the quadratic above. Start at $\mathbf w^{(0)}=\mathbf 0$ and run $\tau$ steps of gradient descent with learning rate $\epsilon$ (I keep Goodfellow's letter here), with $\epsilon\lt1/\lambda_{\max}$.

*Step 1: one step.* $\mathbf w^{(t)}=\mathbf w^{(t-1)}-\epsilon\mathbf H(\mathbf w^{(t-1)}-\mathbf w^*)$. Subtract $\mathbf w^*$ on both sides:

$$
\mathbf w^{(t)}-\mathbf w^*=(\mathbf I-\epsilon\mathbf H)(\mathbf w^{(t-1)}-\mathbf w^*).
$$

*Step 2: eigen-directions.* With $\mathbf H=\mathbf Q\boldsymbol\Lambda\mathbf Q^\top$,

$$
\mathbf Q^\top(\mathbf w^{(t)}-\mathbf w^*)=(\mathbf I-\epsilon\boldsymbol\Lambda)\,\mathbf Q^\top(\mathbf w^{(t-1)}-\mathbf w^*).
$$

*Step 3: iterate from zero.* $\mathbf Q^\top(\mathbf w^{(\tau)}-\mathbf w^*)=-(\mathbf I-\epsilon\boldsymbol\Lambda)^\tau\mathbf Q^\top\mathbf w^*$, that is

$$
\boxed{\;\mathbf Q^\top\mathbf w^{(\tau)}=\big[\mathbf I-(\mathbf I-\epsilon\boldsymbol\Lambda)^\tau\big]\mathbf Q^\top\mathbf w^*\;}
$$

*Step 4: L2 in the same form.* Since $\frac{\lambda_i}{\lambda_i+\lambda'}=1-\frac{\lambda'}{\lambda_i+\lambda'}$,

$$
\mathbf Q^\top\tilde{\mathbf w}=\big[\mathbf I-(\boldsymbol\Lambda+\lambda'\mathbf I)^{-1}\lambda'\big]\mathbf Q^\top\mathbf w^* .
$$

*Step 5: compare.* The two solutions agree if for every $i$

$$
(1-\epsilon\lambda_i)^\tau=\frac{\lambda'}{\lambda_i+\lambda'}=\frac1{1+\lambda_i/\lambda'} .
$$

Take logarithms: $\tau\ln(1-\epsilon\lambda_i)=-\ln(1+\lambda_i/\lambda')$. When $\epsilon\lambda_i\ll1$ and $\lambda_i/\lambda'\ll1$, use $\ln(1+x)\approx x$ on both sides: $-\tau\epsilon\lambda_i\approx-\lambda_i/\lambda'$. The eigenvalue cancels:

$$
\boxed{\;\tau\approx\frac1{\epsilon\lambda'},\qquad\lambda'\approx\frac1{\tau\epsilon}\;}
$$

$\blacksquare$

**In words.** *The number of steps times the learning rate acts like the inverse of the weight decay coefficient.* Directions of high curvature are learned first; flat directions are learned late, or never if you stop.

How exact is it? The match by one $\lambda'$ for all directions holds to first order in $\lambda_i/\lambda'$. Outside this regime both filters still agree on the essentials: factor near 1 for steep directions, small for flat ones. Block 3 shows both the agreement and the difference.

> [!TEACHER NOTE]
> **And yet Ng does not love it.** His objection is not about mathematics but about work. He wants separate tools for separate jobs (*orthogonalization*, P8.8): one set of tools to drive $J$ down, another to reduce variance. Early stopping does both at once with one knob: you interrupt the optimization of $J$ *in order to* regularize. His alternative is L2, trained to the end; its price is a search over $\lambda$, many full runs. Early stopping explores small, middle and large weights in *one* run. Goodfellow counts that as its great advantage: the only hyperparameter you can search during a single training. Both are right. If compute is scarce, stop early. If you need clean diagnosis, use L2.

##### What to do with the dev data afterwards

Early stopping holds data back. Goodfellow gives two ways to use them at the end. (1) *Start again* on train + dev, for the same number of steps $\tau^*$; nobody knows whether the same number of parameter updates or of epochs is right, since the set is now larger. (2) *Continue* from the stopped weights with all data, until the cost on the dev part falls below the training cost at which you stopped. Cheaper, and less well behaved: it may never get there.

#### Dropout

At each training step, for each example, remove each hidden unit with probability $1-\mathtt{keep\_prob}$. Train the thinned network with ordinary backpropagation. Next step, draw a new mask.

Ng's **inverted dropout** for one layer, vectorized:

```python
D = np.random.rand(*A.shape) < keep_prob   # mask: True with probability keep_prob
A = A * D                                  # shut units off
A = A / keep_prob                          # scale up: the expected value is unchanged
# backward:
dA = dA * D / keep_prob                    # the SAME mask, the same scale
```

At **test time do nothing**: no mask, no scaling. This is possible because of the division: $\mathbb E[A\,D/k]=A\cdot k/k=A$. The next layer's $\mathbf z$ keeps its expected size. In the original version there is no division in training, and one must multiply the weights by the keep probability at test time instead. The inverted form keeps the deployed code clean.

Typical values: $0.8$ for inputs, $0.5$ for large hidden layers, $1.0$ for tiny layers and for the output. Ng: a layer with a $7\times7$ weight matrix needs a lower `keep_prob` than one with 3 units.

##### Why it works: a committee of $2^n$ networks

**Bagging first** (P4.5). Average $k$ models whose errors have variance $v$ and covariance $c$. The expected squared error of the average is

$$
\mathbb E\Big[\Big(\frac1k\sum_i\epsilon_i\Big)^2\Big]=\frac1{k^2}\big(kv+k(k-1)c\big)=\frac vk+\frac{k-1}kc .
$$

Perfectly correlated errors ($c=v$): no gain. Uncorrelated errors ($c=0$): the error falls like $1/k$. So an ensemble is never worse than its members on average. But ten large networks cost ten times as much.

A network with $n$ droppable units contains $2^n$ sub-networks. Dropout trains them all, with **shared weights**, each for at most a moment. Three differences from bagging: the members are not independent, most are never sampled, and each sampled one sees one mini-batch. Sharing the parameters makes up for it.

**Prediction.** The committee should vote. Averaging $2^n$ probabilities is impossible, so use the *geometric* mean, renormalized. Claim (**weight scaling rule**): for a softmax classifier with keep probability $\frac12$ this mean is computed *exactly* by one pass with halved weights.

*Proof.* The sub-network with mask $\mathbf d\in\{0,1\}^n$ gives $P(y\mid\mathbf v;\mathbf d)=\mathrm{softmax}(\mathbf W(\mathbf d\odot\mathbf v)+\mathbf b)_y$. The geometric mean is

$$
\tilde P(y\mid\mathbf v)=\Big(\prod_{\mathbf d}P(y\mid\mathbf v;\mathbf d)\Big)^{1/2^n}\propto\exp\Big(\frac1{2^n}\sum_{\mathbf d}\big[\mathbf w_y^\top(\mathbf d\odot\mathbf v)+b_y\big]\Big).
$$

The denominators of the softmax do not depend on $y$ and go into the proportionality. Each $d_i$ equals 1 in exactly half of the masks, so $\frac1{2^n}\sum_{\mathbf d}\mathbf d=\frac12\mathbf 1$ and

$$
\tilde P(y\mid\mathbf v)\propto\exp\big(\tfrac12\mathbf w_y^\top\mathbf v+b_y\big).
$$

That is a softmax with weights $\frac12\mathbf W$. $\blacksquare$

With a nonlinearity after the mask the rule is only an approximation, and it works remarkably well. Block 4 enumerates 1024 masks to show both.

##### Why it works: other views

**A penalty that knows the data.** For linear regression, dropout on the inputs can be averaged exactly. Let $\mathbf X$ here have examples in rows, targets $\mathbf y$, mask entries $D_{ij}\in\{0,1\}$ with probability $p$ of being 1:

$$
\mathbb E\lVert\mathbf y-(\mathbf D\odot\mathbf X)\mathbf w\rVert^2=\lVert\mathbf y-p\mathbf X\mathbf w\rVert^2+p(1-p)\sum_jw_j^2\sum_iX_{ij}^2 .
$$

(Bias-variance split of each residual: the mean uses $\mathbb E[D]=p$, the variance is $\sum_jX_{ij}^2w_j^2\,p(1-p)$.) This is ridge regression in which each weight is penalized in proportion to the second moment of *its* feature. For deep networks no such equality holds.

**No co-adaptation.** A unit cannot rely on one particular partner to correct its mistakes, because the partner may be missing. Goodfellow's example: a unit that detects a face by its nose. Drop it, and the network must learn a second detector, or another way to the face, such as the mouth. The noise destroys *extracted information*, not raw pixels: far cleverer than noise on the input.

**Spreading weights (Ng).** A unit that cannot trust any single input spreads its weights over many. Spreading lowers $\sum w^2$. Again a relative of L2.

> [!PITFALL]
> **What dropout costs.**
>
> - $J$ is no longer a fixed function. The cost curve need not fall monotonically. Ng: set `keep_prob = 1`, check that $J$ falls, then switch dropout on.
> - Effective capacity drops, so you need a larger network and more steps.
> - With very few labels (below about 5000, Srivastava et al.) Bayesian networks did better. With very many labels the gain is small.
> - It is a tool against overfitting. Without overfitting, do not use it. Computer vision uses it by default because there are never enough pictures.

#### Data augmentation: invent data

The best regularizer is more data (P1.3). When you cannot buy them, make them: mirror a cat, crop it, rotate it by a few degrees, change its colours. Simard, Steinkraus and Platt used an ordinary network with 800 hidden units on MNIST: 98.4% without, 98.9% with shifts and rotations, 99.3% with "elastic distortions" that imitate the shaking of a hand.

Two rules.

1. **The label must survive.** A mirrored cat is a cat. A mirrored *b* is a *d*; a rotated 6 is a 9.
2. **The transformed data must look like data you expect.** Block 5 will punish us for forgetting this.

Goodfellow's note on honesty: when you compare algorithms, give both the same augmentation. Otherwise you compare augmentations. Nielsen makes the same point with an SVM trained on 50 000 images (94.48%) that beats his network trained on 5000 (93.24%): "algorithm A is better than B" is an incomplete sentence until you add *on which training set*.

#### Noise as a regularizer

**Noise on the inputs.** Add $\boldsymbol\epsilon$ with mean 0 and covariance $\nu\mathbf I$ to the input of a linear model:

$$
\mathbb E\big[(\mathbf w^\top(\mathbf x+\boldsymbol\epsilon)-y)^2\big]=(\mathbf w^\top\mathbf x-y)^2+\nu\lVert\mathbf w\rVert^2 .
$$

The mixed term vanishes, and noise *is* weight decay. For a network it is a penalty on $\lVert\nabla_{\mathbf x}\hat y\rVert^2$ (Bishop's Tikhonov term, derived in P8.3).

**Noise on the weights.** Perturb $\mathbf W$ by $\boldsymbol\epsilon_{\mathbf W}\sim\mathcal N(0,\eta\mathbf I)$ while computing the output. To first order the output moves by $\boldsymbol\epsilon_{\mathbf W}^\top\nabla_{\mathbf W}\hat y$, so

$$
\mathbb E\big[(\hat y_{\epsilon}-y)^2\big]\approx(\hat y-y)^2+\eta\,\lVert\nabla_{\mathbf W}\hat y\rVert^2 .
$$

(The second-order term is $\eta(\hat y-y)\,\mathrm{tr}\nabla^2_{\mathbf W}\hat y$; it is small near a good fit, where residuals average to zero.) The penalty prefers regions where the output hardly reacts to the weights: not only minima, but minima **surrounded by flat land**. For linear regression $\nabla_{\mathbf w}\hat y=\mathbf x$, the extra term is constant and does nothing.

**Noise on the labels.** Some labels are wrong. If a label is right with probability $1-\epsilon$, replace the hard targets by $1-\epsilon$ for the given class and $\epsilon/(K-1)$ for the others: **label smoothing**. It has a second benefit. A softmax can never output exactly 0 or 1, so with hard targets the weights grow forever in pursuit; with soft targets there is a finite optimum. (PyTorch's `label_smoothing=e` spreads $e$ over all $K$ classes, including the right one: $1-e+e/K$.)

#### Soft weight sharing

Convolutional networks force groups of weights to be *equal* (Part 9). Nowlan and Hinton suggest something softer: *encourage* weights to form groups, and learn the groups. Take a mixture of Gaussians as the prior (Bishop §5.5.7):

$$
p(\mathbf w)=\prod_i\sum_{j=1}^{M}\pi_j\,\mathcal N(w_i\mid\mu_j,\sigma_j^2),\qquad\tilde E=E+\lambda\Omega,\qquad\Omega=-\sum_i\ln\sum_j\pi_j\mathcal N(w_i\mid\mu_j,\sigma_j^2).
$$

With one component at $\mu=0$ this is L2. With several, each weight is pulled toward a *cluster*, and centres, widths and shares are learned together with the weights. The responsibilities are those of P5.2, with weights in the role of data:

$$
\gamma_j(w_i)=\frac{\pi_j\mathcal N(w_i\mid\mu_j,\sigma_j^2)}{\sum_k\pi_k\mathcal N(w_i\mid\mu_k,\sigma_k^2)} .
$$

Differentiate $-\ln\sum_j\pi_j\mathcal N_j$ exactly as in P5.2:

$$
\frac{\partial\tilde E}{\partial w_i}=\frac{\partial E}{\partial w_i}+\lambda\sum_j\gamma_j(w_i)\frac{w_i-\mu_j}{\sigma_j^2},\qquad
\frac{\partial\tilde E}{\partial\mu_j}=\lambda\sum_i\gamma_j(w_i)\frac{\mu_j-w_i}{\sigma_j^2},
$$

$$
\frac{\partial\tilde E}{\partial\sigma_j}=\lambda\sum_i\gamma_j(w_i)\Big(\frac1{\sigma_j}-\frac{(w_i-\mu_j)^2}{\sigma_j^3}\Big),\qquad
\frac{\partial\tilde E}{\partial\eta_j}=\lambda\sum_i\big(\pi_j-\gamma_j(w_i)\big)\ \text{ for }\ \pi=\mathrm{softmax}(\eta).
$$

Each weight is pulled toward the centres it belongs to; each centre is pulled toward its weights. Optimize $\ln\sigma_j^2$ instead of $\sigma_j$: it stays positive, and it discourages the collapse of a component onto a single weight. Block 6 checks all four derivatives. They show that the indices in Bishop's (5.142) must be a misprint (see the table of corrections). Today the idea lives on in compression: cluster the weights, store the cluster numbers.

#### Pruning, growing, sparse activations

**Pruning.** Train a large network, delete weights, retrain. By which criterion?

- *Magnitude*: delete the smallest $\lvert w\rvert$. Crude and effective.
- *Optimal brain damage*: at a minimum, with a diagonal Hessian, setting $w_i$ to zero raises the cost by $\frac12H_{ii}w_i^2$ (Taylor, first-order term zero). Delete the smallest **saliency**, not the smallest weight. A small weight on a steep axis can matter more than a large one on a flat axis.
- *Automatic relevance determination* (P3.6, P7.8): one prior precision per weight group, learned by the evidence; irrelevant groups die by themselves.

**Growing** (Mitchell §4.8.4). *Cascade-correlation* starts without hidden units and adds one at a time: train the outputs; if the error is still high, train a candidate unit to correlate maximally with the residual error, freeze its input weights, connect it to all outputs, repeat. Only one layer of weights is trained at a time, so it is fast; and since it can always add a unit, it can overfit.

**Sparse representations** (Goodfellow §7.10). An L1 penalty on the *activations*, $\Omega(\mathbf h)=\sum_i\lvert h_i\rvert$, makes few units active per example. Sparse weights: few connections exist. Sparse activations: all exist, few speak at a time (P5.7).

**Other error functions** (Mitchell §4.8.1) belong here too: weight penalties, penalties on slopes (P8.3), tied weights. All of them are additional terms in $E$, and all of them express a belief.

### Step 4 — Algorithmic recipe

1. Train without regularization until you *can* overfit. If you cannot, you have a different problem (P8.8).
2. Add data: real ones first, then augmentation that keeps labels and stays plausible.
3. L2 on weights only. Search $\lambda$ on a log scale; when $m$ grows, grow $\lambda$ with it.
4. Still a gap? Dropout in the largest layers. Consider max-norm with a high learning rate.
5. Always monitor the dev cost and keep the best copy, even if you do not stop there.
6. Deploying on a phone? Prune, retrain, repeat.

**Early stopping against L2, in four directions.**

```python
# Block 3 — Early stopping and L2 on the same quadratic bowl
import numpy as np
Lam = np.array([10.0, 1.0, 0.1, 0.01])               # Hessian eigenvalues
w_star = np.array([1.0, 1.0, 1.0, 1.0])           # unregularized optimum, eigen-coordinates
eps, tau = 0.01, 100                                 # learning rate, number of steps

w = np.zeros(4)
for _ in range(tau):
    w -= eps * Lam * (w - w_star)                 # gradient descent on 1/2 sum lam (w-w*)^2
closed = (1 - (1 - eps * Lam)**tau) * w_star
alpha = 1 / (eps * tau)
ridge = Lam / (Lam + alpha) * w_star
exact = Lam * (1 - eps * Lam)**tau / (1 - (1 - eps * Lam)**tau)
print("gd == closed form:", np.allclose(w, closed), "  matched alpha =", alpha)
print(f"{'lambda':>8}{'early stop':>12}{'L2':>9}{'alpha that matches exactly':>29}")
for row in zip(Lam, w, ridge, exact):
    print(f"{row[0]:>8}{row[1]:>12.4f}{row[2]:>9.4f}{row[3]:>29.4f}")
print(f"effective parameters: early stopping {w.sum():.3f},  L2 {ridge.sum():.3f}")
```

```text
gd == closed form: True   matched alpha = 1.0
  lambda  early stop       L2   alpha that matches exactly
    10.0      1.0000   0.9091                       0.0003
     1.0      0.6340   0.5000                       0.5774
     0.1      0.0952   0.0909                       0.9503
    0.01      0.0100   0.0099                       0.9950
effective parameters: early stopping 1.739,  L2 1.510
```

The matched strength is $\lambda'=1/(\epsilon\tau)=1$. In the two flat directions the methods agree to within 5%. In the steep direction early stopping has already converged fully while L2 still keeps 9% back: early stopping is the *sharper* filter. The last column solves Step 5 exactly for each direction. It approaches 1 as $\lambda_i\to0$, as the theorem promises, and falls far below for large $\lambda_i$.

**Dropout's weight scaling rule.**

```python
# Block 4 — Weight scaling is exact for a softmax regression, approximate for a deep net
import numpy as np
np.set_printoptions(suppress=True)
from itertools import product
rng = np.random.default_rng(1)
soft = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
n = 10
masks = np.array(list(product([0, 1], repeat=n)))    # all 2^10 = 1024 sub-networks

def geo_ensemble(f):
    logp = np.mean([np.log(f(d)) for d in masks], axis=0)   # geometric mean over masks
    return np.exp(logp) / np.exp(logp).sum()                # then renormalize

W, b, v = rng.normal(size=(3, n)), rng.normal(size=3), rng.normal(size=n)
print("softmax regression, mask on inputs, keep_prob = 1/2")
print("  ensemble of 1024:", geo_ensemble(lambda d: soft(W @ (d * v) + b)).round(6))
print("  one pass with W/2:", soft(W @ (0.5 * v) + b).round(6))

W1, W2 = rng.normal(size=(n, n)), rng.normal(size=(3, n))
deep = lambda d: soft(W2 @ np.maximum(0, W1 @ (d * v)) + b)
print("one ReLU layer after the mask")
print("  ensemble of 1024:", geo_ensemble(deep).round(4))
print("  one pass with W/2:", deep(0.5 * np.ones(n)).round(4))

a = rng.random((5, 200_000)); keep = 0.8             # inverted dropout keeps the mean
d = (rng.random(a.shape) < keep) / keep
print(f"inverted dropout: mean {a.mean():.4f} -> {(a*d).mean():.4f},  "
      f"variance {a.var():.4f} -> {(a*d).var():.4f}")
```

```text
softmax regression, mask on inputs, keep_prob = 1/2
  ensemble of 1024: [0.471408 0.054675 0.473917]
  one pass with W/2: [0.471408 0.054675 0.473917]
one ReLU layer after the mask
  ensemble of 1024: [0.0018 0.0005 0.9977]
  one pass with W/2: [0.0017 0.0009 0.9974]
inverted dropout: mean 0.5000 -> 0.5000,  variance 0.0834 -> 0.1666
```

For the softmax regression 1024 sub-networks and one pass agree in every printed digit. With a ReLU in between they differ in the fourth decimal. The last line shows what inverted dropout does *not* preserve: the mean stays, the variance doubles. That extra variance is the regularizer. It is also a reason why dropout and batch normalization do not always live well together: BN learns the training variance and meets another one at test time.

**The whole arsenal.** To make memorizing visible I gave a network with 7510 parameters only 200 digits, and *made 40 of the labels wrong*. Test labels are clean. Averages over three seeds.

```python
# Block 5 — The whole arsenal on 200 digits, 20% of them mislabeled
import numpy as np, torch, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)

def shift(x, g):                                  # one random 1-pixel (or zero) translation
    dx, dy = torch.randint(-1, 2, (2,), generator=g).tolist()
    return torch.roll(x.view(-1, 8, 8), (dy, dx), (1, 2)).reshape(-1, 64)

def run(seed, l2=0, l1=0, maxnorm=0, drop=0, noise=0, smooth=0, aug=0, stop=0, T=600):
    g = torch.Generator().manual_seed(seed)
    p = torch.randperm(len(X), generator=g)
    tr, va, te = p[:200], p[200:400], p[400:]
    n = [64, 100, 10]
    yt = y[tr].clone(); yt[:40] = (yt[:40] + torch.randint(1, 10, (40,), generator=g)) % 10
    W = [(torch.randn(n[i+1], n[i], generator=g) * (2 / n[i])**.5).requires_grad_()
         for i in (0, 1)]
    b = [torch.zeros(n[i+1], requires_grad=True) for i in (0, 1)]
    opt = torch.optim.SGD(W + b, lr=0.1, momentum=0.9)
    def net(x, train=False):
        h = F.relu(x @ W[0].T + b[0])
        if train and drop:
            h = h * (torch.rand(h.shape, generator=g) > drop) / (1 - drop)
        return h @ W[1].T + b[1]
    best = (9, 0)
    for t in range(T):
        x = shift(X[tr], g) if aug else X[tr]
        if noise: x = x + noise * torch.randn(x.shape, generator=g)
        J = F.cross_entropy(net(x, True), yt, label_smoothing=smooth)
        J = J + l2 / 2 * sum((w**2).sum() for w in W) + l1 * sum(w.abs().sum() for w in W)
        opt.zero_grad(); J.backward(); opt.step()
        with torch.no_grad():
            if maxnorm:                        # project each hidden unit's incoming weights
                W[0] *= (maxnorm / W[0].norm(dim=1, keepdim=True)).clamp(max=1)
            if stop and t % 5 == 0:
                v = F.cross_entropy(net(X[va]), y[va]).item()
                if v < best[0]:
                    best = (v, t, (net(X[te]).argmax(1) == y[te]).float().mean().item())
    with torch.no_grad():
        acc = lambda s: (net(X[s]).argmax(1) == y[s]).float().mean().item()
        zero = np.mean([(w.abs() < 1e-3).float().mean().item() for w in W])
        size = sum((w**2).sum().item() for w in W)
        fit = (net(X[tr]).argmax(1) == yt).float().mean().item()
        return fit, best[2] if stop else acc(te), size, zero, best[1]

print(f"{'method':<26}{'train':>7}{'test':>8}{'sum w^2':>9}{'zeros':>7}")
for name, kw in [("nothing", {}), ("L2 (lambda/m = 0.003)", dict(l2=3e-3)),
                 ("L1 (lambda/m = 0.0003)", dict(l1=3e-4)),
                 ("max-norm c = 1", dict(maxnorm=1)),
                 ("dropout, keep_prob 0.5", dict(drop=.5)),
                 ("input noise, sd 0.2", dict(noise=.2)),
                 ("label smoothing 0.1", dict(smooth=.1)), ("early stopping", dict(stop=1)),
                 ("augmentation (shifts)", dict(aug=1)),
                 ("noise + dropout + L2", dict(noise=.2, drop=.5, l2=3e-3))]:
    r = np.mean([run(s, **kw) for s in range(3)], axis=0)
    print(f"{name:<26}{r[0]:>7.3f}{r[1]:>8.4f}{r[2]:>9.0f}{r[3]:>7.2f}"
          + (f"   (stopped near step {r[4]:.0f})" if kw.get('stop') else ""))
```

```text
method                      train    test  sum w^2  zeros
nothing                     1.000  0.7375      632   0.00
L2 (lambda/m = 0.003)       0.998  0.7845      214   0.01
L1 (lambda/m = 0.0003)      1.000  0.7404      398   0.42
max-norm c = 1              1.000  0.7495      448   0.01
dropout, keep_prob 0.5      1.000  0.8306      727   0.00
input noise, sd 0.2         0.998  0.8344      619   0.00
label smoothing 0.1         1.000  0.7705      465   0.00
early stopping              1.000  0.8754      632   0.00   (stopped near step 28)
augmentation (shifts)       0.850  0.8194      795   0.00
noise + dropout + L2        0.898  0.8905      177   0.01
```

What do we learn?

- Without regularization the network fits 100% of the labels, *including the wrong ones*, and pays with 26% test error.
- **Early stopping** wins among the single methods. True structure is learned first (steep directions), the wrong labels last. It had help: its dev set of 200 clean labels.
- **Dropout and input noise** give 9 points each, L2 gives 5. L1 sets 42% of the weights to zero and improves almost nothing: it selected weights, but there is no reason why wrong labels should live in few weights. Max-norm at this radius hardly acts.
- **The combination** of noise, dropout and L2 is best. Note its training accuracy: 0.898 on labels of which 20% are wrong. It *refused* to learn a good part of the errors.
- Shifts help here, and yet less than plain noise. One pixel is an eighth of an $8\times8$ picture, and the test digits are centred. We asked the network to be good at something the exam does not ask. Rule 2 above.

Please do not carry the ranking to other problems. Differences of one or two points are within the noise of three seeds. Carry the *method*: one table, same data, same budget.

**Soft weight sharing and pruning.**

```python
# Block 6 — Soft weight sharing: check every derivative; then magnitude pruning
import numpy as np
rng = np.random.default_rng(3)
w = np.r_[rng.normal(0, .05, 12), rng.normal(1, .1, 6)]
eta_pi, mu, eta_s = np.array([.3, -.2]), np.array([.1, .7]), np.log(np.array([.09, .16]))

def parts(w, a, mu, s):
    pi, var = np.exp(a) / np.exp(a).sum(), np.exp(s)
    N = pi * np.exp(-(w[:, None] - mu)**2 / (2 * var)) / np.sqrt(2 * np.pi * var)
    return -np.log(N.sum(1)).sum(), N / N.sum(1, keepdims=True), pi, var
Om, gam, pi, var = parts(w, eta_pi, mu, eta_s)
d = w[:, None] - mu
grads = {"w":  (gam * d / var).sum(1),               # (5.141) pulled toward the centres
         "mu": (gam * -d / var).sum(0),              # (5.142) with mu_j - w_i
         "eta_s": .5 * (gam * (1 - d**2 / var)).sum(0),
         "eta_pi": (pi - gam).sum(0)}                # (5.147)
args = {"w": w, "eta_pi": eta_pi, "mu": mu, "eta_s": eta_s}
for name, g in grads.items():
    num = np.zeros_like(g)
    for i in range(len(g)):
        v = []
        for e in (1e-5, -1e-5):
            q = {k: a.copy() for k, a in args.items()}; q[name][i] += e
            v.append(parts(q["w"], q["eta_pi"], q["mu"], q["eta_s"])[0])
        num[i] = (v[0] - v[1]) / 2e-5
    rel = np.linalg.norm(num - g) / (np.linalg.norm(num) + np.linalg.norm(g))
    print(f"dOmega/d{name:<7} relative error {rel:.1e}")
for _ in range(300):                                 # fit the mixture to the weights by EM
    _, gam, _, _ = parts(w, eta_pi, mu, eta_s)
    mu = gam.T @ w / gam.sum(0)
    eta_s = np.log((gam * (w[:, None] - mu)**2).sum(0) / gam.sum(0))
    eta_pi = np.log(gam.mean(0))
print("centres", mu.round(3), " widths", np.exp(eta_s / 2).round(3),
      " shares", np.exp(eta_pi).round(2))


import torch, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1); torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
p = torch.randperm(len(X)); tr, te = p[:1200], p[1200:]

def fit(P, masks, steps):                            # Adam, holding pruned weights at zero
    opt = torch.optim.Adam(P, lr=3e-3)
    for _ in range(steps):
        J = F.cross_entropy(out(P, X[tr]), y[tr])
        opt.zero_grad(); J.backward(); opt.step()
        with torch.no_grad():
            P[0] *= masks[0]; P[2] *= masks[1]
out = lambda P, x: F.relu(x @ P[0] + P[1]) @ P[2] + P[3]
acc = lambda P: (out(P, X[te]).argmax(1) == y[te]).float().mean().item()
P = [torch.randn(64, 100) * (2 / 64)**.5, torch.zeros(100),
     torch.randn(100, 10) * (2 / 100)**.5, torch.zeros(10)]
for q in P: q.requires_grad_()
fit(P, (1, 1), 400)
print("pruned   kept weights   cut only   cut + retrain")
for q in (0, .5, .8, .9, .95, .98):
    M = [(P[i].abs() >= torch.quantile(P[i].abs().detach(), q)).float() for i in (0, 2)]
    Q = [(P[0] * M[0]), P[1] * 1, (P[2] * M[1]), P[3] * 1]
    Q = [t.detach().requires_grad_() for t in Q]
    cut = acc(Q); fit(Q, M, 200)
    print(f"{q:>5.0%} {int(M[0].sum() + M[1].sum()):>13}{cut:>12.3f}{acc(Q):>14.3f}")
```

```text
dOmega/dw       relative error 4.9e-11
dOmega/dmu      relative error 1.1e-10
dOmega/deta_s   relative error 1.9e-11
dOmega/deta_pi  relative error 2.7e-10
centres [-0.005  0.964]  widths [0.076 0.047]  shares [0.67 0.33]
pruned   kept weights   cut only   cut + retrain
   0%          7400       0.972         0.977
  50%          3700       0.948         0.975
  80%          1480       0.712         0.963
  90%           740       0.404         0.906
  95%           370       0.335         0.677
  98%           148       0.178         0.283
```

The four gradients are right, and the mixture finds the two groups from which I drew the weights (centres 0 and 1, shares two thirds and one third). Pruning: half of the weights go without a trace once we retrain, and at 80% we lose one point. *Cut only* is a disaster at the same place: the retraining is not optional.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Nielsen Ch. 3 | The elephant, overfitting measured day by day, $\lambda$ and $n$, and an honest discussion of why simplicity is only a guide. |
| Goodfellow Ch. 7 | The eigen-analysis, the proof for early stopping, dropout as bagging with the weight scaling proof, noise on weights and labels. The reference. |
| Bishop §5.5.1–5.5.2, 5.5.7 | Consistency under scaling, one $\lambda$ per layer, soft weight sharing. |
| Ng C2 W1 | Inverted dropout as code, the frank criticism of early stopping, what to try first. |
| Mitchell §4.6.5, §4.8 | Weight decay and validation sets in 1997; alternative error functions; cascade-correlation. |
| Murphy §16.5.6 | "Make $H$ large and regularize"; pruning by OBD, L1, ARD. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Forgetting $\frac\lambda m\mathbf W$ in the gradient after adding the penalty to the cost, or the reverse.
> - Dropout active at test time. The same picture then gets a different answer every time.
> - A new mask in the backward pass. It must be the *same* mask.
> - Regularizing when the training error is already high. You make it higher.
> - L2 inside Adam is not weight decay: the penalty's gradient is divided by $\sqrt{s}$ like any other. Use decoupled decay (AdamW, P8.4).

Check yourself.

> [!CHECKPOINT]
>
> 1. $\alpha=0.1$, $\lambda=5$, $m=1000$. Shrink factor? *($1-0.0005=0.9995$.)*
> 2. An eigen-direction has $\lambda_i=\lambda'$. What fraction of $w^*_i$ survives L2? *(One half.)*
> 3. $\epsilon=0.01$ and you stop after 500 steps. Which weight decay does this resemble? *($\lambda'\approx1/5=0.2$.)*
> 4. Four networks, error variance 1, covariance 0.6. Error of the average? *($\frac14+\frac34\cdot0.6=0.7$.)*
> 5. A unit has activation 3 and `keep_prob = 0.75`. What values can it take in training, and what is the mean? *(4 with probability 0.75, 0 otherwise; mean 3.)*
> 6. Why may the training curve with dropout lie *above* the dev curve? *(Training is measured with units missing, dev with the full network.)*

---

## P8.3 — Invariance and Adversarial Examples

### Step 1 — Intuition

A digit moved one pixel to the right is the same digit. You know it; the network does not. To the network, the shifted picture is another point in a space of 784 dimensions, perhaps far away: a thin stroke, moved by its own width, has no pixel in common with itself.

And there is a mirror image of this blindness. Take a picture of a panda, which a good network recognizes with 57.7% confidence. Change each pixel by an amount too small to see. The network now says *gibbon*, with 99.3% confidence.

> [!INTUITION]
> Both facts are about the same thing: **in which directions may I walk without changing the answer?**
>
> Along the shift, the network should not react, and it does. Along the adversarial direction, the network should not react either, and it reacts violently. Regularization by derivatives tells it, direction by direction, where to be calm.

### Step 2 — Visual mental model

```text
  pixel space                                    a linear unit in n dimensions
                                                  
        M: all shifted copies of one "3"          each input moved by only eps, in the
       ____________                               direction sign(w):
     /              \
    |   x            |                             change of w.x = eps*|w1| + ... + eps*|wn|
    |    \ tau       |  tau = tangent                           = eps * n * (average |w|)
     \    v         /        = direction of
       \__________ /           "shift a little"    n = 10:      tiny
                                                   n = 100 000: overwhelming
   ask:  derivative of output along tau = 0        ask: derivative small in ALL directions
```

### Step 3 — Full development

#### Four ways to get an invariance

Bishop §5.5.3 sorts them:

1. **Augment** the training set with transformed copies.
2. **Penalize** the change of the output under the transformation: *tangent propagation*.
3. **Pre-process**: compute features that are already invariant.
4. **Build it into the architecture**: local receptive fields and shared weights, the convolutional network of Part 9.

The first is easy and costs computing. The third needs a genius for each problem and may throw away what you need. The fourth is the best when it is available. We now study the second, and show that it is the first in disguise.

#### Tangent propagation

A transformation $\mathbf s(\mathbf x,\xi)$ with a continuous parameter, for example "shift right by $\xi$ pixels", with $\mathbf s(\mathbf x,0)=\mathbf x$. As $\xi$ varies, the picture draws a curve in pixel space, part of a manifold $\mathcal M$. Its direction at $\mathbf x$ is the **tangent vector**

$$
\boldsymbol\tau=\frac{\partial\mathbf s(\mathbf x,\xi)}{\partial\xi}\bigg|_{\xi=0}.
$$

How do the outputs change along the curve? Chain rule, with the Jacobian $J_{ki}=\partial y_k/\partial x_i$:

$$
\frac{\partial y_k}{\partial\xi}\bigg|_{\xi=0}=\sum_i\frac{\partial y_k}{\partial x_i}\frac{\partial x_i}{\partial\xi}=\sum_iJ_{ki}\tau_i .
$$

Invariance means that this is zero. So penalize its square (Simard et al. 1992):

$$
\tilde E=E+\lambda\Omega,\qquad\boxed{\;\Omega=\frac12\sum_n\sum_k\big(\mathbf J^{(n)}\boldsymbol\tau^{(n)}\big)_k^2\;}
$$

Usually $\boldsymbol\tau$ comes from finite differences: shift the picture a little, subtract, divide. With several transformations, add one term for each.

**How to train it.** $\Omega$ contains a derivative of the network with respect to its *input*. Its gradient with respect to the weights is a derivative of a derivative. Bishop's exercise 5.26 writes it as a second forward and backward sweep that carries $\dot a=\sum w\dot z$ and $\dot z=h'(a)\dot a$: the forward-mode trick of P7.5. In a modern framework you ask for a gradient and differentiate through it: **double backpropagation**.

> [!MATH]
> **By hand.** One unit $y=\tanh(w_1x_1+w_2x_2)$ at $\mathbf x=(0,0)$, weights $(2,1)$, tangent $\boldsymbol\tau=(1,-1)$. Slope at 0 is 1, so $\mathbf J=(2,1)$ and $\mathbf J\boldsymbol\tau=1$. Penalty $\frac12$. Its gradient near $z=0$ is $(\mathbf J\boldsymbol\tau)\,\boldsymbol\tau=(1,-1)$: descend, and $w_1$ falls, $w_2$ rises, until $w_1=w_2$. Then the unit sees only $x_1+x_2$ and is blind to the exchange $x_1\uparrow,x_2\downarrow$. That is exactly the invariance we asked for. Compare L2, which would have pulled both to zero.

**Limits** (Goodfellow §7.14). It constrains only an *infinitesimal* neighbourhood; augmentation also teaches large shifts. And in ReLU networks a slope can be made small only by switching units off, not by saturating at a large value, so the method fits smooth units better. Mitchell adds: wrong derivatives hurt, because TangentProp believes them.

#### Augmentation is tangent propagation, to second order

This is Bishop §5.5.5, and worth every line. Take squared error for one output and infinitely many data:

$$
E=\frac12\iint\{y(\mathbf x)-t\}^2p(t\mid\mathbf x)p(\mathbf x)\,\mathrm d\mathbf x\,\mathrm dt .
$$

Now perturb each input by a random $\xi$ with mean 0 and small variance $\nu$: $E'=\mathbb E_\xi$ of the same with $y(\mathbf s(\mathbf x,\xi))$. Expand

$$
\mathbf s(\mathbf x,\xi)=\mathbf x+\xi\boldsymbol\tau+\tfrac12\xi^2\boldsymbol\tau'+O(\xi^3),
$$

$$
y(\mathbf s)=y+\xi\,\boldsymbol\tau^\top\nabla y+\tfrac12\xi^2\big[\boldsymbol\tau'^\top\nabla y+\boldsymbol\tau^\top\nabla\nabla y\,\boldsymbol\tau\big]+O(\xi^3).
$$

Insert this in $\frac12\{y(\mathbf s)-t\}^2$, use $\mathbb E[\xi]=0$ and $\mathbb E[\xi^2]=\nu$, and integrate over $t$:

$$
E'=E+\nu\,\Omega,\qquad
\Omega=\frac12\int\Big[\{y-\mathbb E[t\mid\mathbf x]\}\{\boldsymbol\tau'^\top\nabla y+\boldsymbol\tau^\top\nabla\nabla y\,\boldsymbol\tau\}+(\boldsymbol\tau^\top\nabla y)^2\Big]p(\mathbf x)\,\mathrm d\mathbf x .
$$

The optimal $y$ for $E$ alone is $\mathbb E[t\mid\mathbf x]$, so for $E'$ it is $\mathbb E[t\mid\mathbf x]+O(\nu)$. The first product is therefore itself of order $\nu$ and contributes only $O(\nu^2)$. What is left:

$$
\boxed{\;\Omega\simeq\frac12\int(\boldsymbol\tau^\top\nabla y)^2\,p(\mathbf x)\,\mathrm d\mathbf x\;}
$$

exactly the tangent propagation penalty. **Augmentation with small random transformations is tangent propagation.** $\blacksquare$

*Special case.* Let the transformation be independent noise on every input, $\mathbf x\to\mathbf x+\boldsymbol\xi$. There is one tangent per axis, and

$$
\Omega=\frac12\int\lVert\nabla y(\mathbf x)\rVert^2p(\mathbf x)\,\mathrm d\mathbf x,
$$

**Tikhonov regularization**. Input noise asks for calm in all directions; tangent propagation asks for calm in the directions that you know.

#### Relatives

**Tangent distance.** Use the tangents in nearest-neighbour classification (P3.1). The right distance between two pictures is between their *manifolds*, which is hard. Replace each manifold by its tangent plane:

$$
d^2(\mathbf x,\mathbf z)=\min_{\mathbf a,\mathbf b}\lVert(\mathbf x+\mathbf T_x\mathbf a)-(\mathbf z+\mathbf T_z\mathbf b)\rVert^2 .
$$

That is a small linear least-squares problem. A shifted 3 is then near a 3, where Euclidean distance saw an 8.

**Manifold tangent classifier.** Must a human supply the tangents? Rifai et al. learn them. (1) Train an autoencoder without labels; its Jacobian shows in which directions the data vary (Part 11). (2) Use these directions as $\boldsymbol\tau$ in tangent propagation. No knowledge of shifts and rotations is needed.

**EBNN** (Mitchell §12.4, introduced in P4.3). Here the derivatives come from *previously learned networks*, the domain theory. For each training example, explain it with the theory, take the theory's derivative of the target with respect to each feature, and train on value and slopes together. The key is trust. Each slope gets a weight

$$
\mu_i=1-\frac{\lvert A(\mathbf x_i)-f(\mathbf x_i)\rvert}{c},
$$

where $A(\mathbf x_i)$ is the theory's prediction, $f(\mathbf x_i)$ the observed value and $c$ a normalizing constant. If the theory predicts the target of this example well, believe its slopes; if not, ignore them. *Example:* targets in $[0,1]$, $c=1$, observed 1, predicted 0.9: $\mu=0.9$. Predicted 0.2: $\mu=0.2$. So EBNN survives an imperfect theory, where plain TangentProp does not.

> [!NOTE]
> A **Bayesian** network (P7.8) answers a neighbouring question: not "where should the output be constant" but "where do I not know". It averages over weights, regularizes itself through the evidence, and reports error bars. Everything about it is in P7.8.

#### Adversarial examples

Szegedy et al. searched, by optimization, for an input $\mathbf x'$ close to $\mathbf x$ on which a network fails. They found one near almost *every* example, and the same $\mathbf x'$ often fooled other networks too. The first guess was "extreme nonlinearity". Goodfellow, Shlens and Szegedy showed that the reason is the opposite: **too much linearity in too many dimensions**.

Take one linear unit and let an adversary move each input by at most $\epsilon$:

$$
\mathbf w^\top(\mathbf x+\boldsymbol\eta)=\mathbf w^\top\mathbf x+\mathbf w^\top\boldsymbol\eta,\qquad\lVert\boldsymbol\eta\rVert_\infty\le\epsilon .
$$

The worst $\boldsymbol\eta$ treats each coordinate separately: $\eta_i=\epsilon\,\mathrm{sgn}(w_i)$. The change is

$$
\boxed{\;\max_{\lVert\boldsymbol\eta\rVert_\infty\le\epsilon}\mathbf w^\top\boldsymbol\eta=\epsilon\lVert\mathbf w\rVert_1=\epsilon\,n\,\overline{\lvert w\rvert}\;}
$$

It grows **linearly with the dimension**, while the size of the change per pixel stays $\epsilon$. A *random* sign pattern gives a sum that grows only like $\sqrt n$. In a thousand dimensions many invisible nudges in agreement make a great push. ReLU networks, and sigmoids kept in their linear range, are nearly linear on purpose, because this makes them easy to train. We pay here.

For a network, linearize the cost around $\mathbf x$: $J(\mathbf x+\boldsymbol\eta)\approx J(\mathbf x)+\boldsymbol\eta^\top\nabla_{\mathbf x}J$. The same argument gives the **fast gradient sign method** (FGSM):

$$
\boxed{\;\mathbf x_{\rm adv}=\mathbf x+\epsilon\,\mathrm{sgn}\big(\nabla_{\mathbf x}J(\boldsymbol\theta,\mathbf x,y)\big)\;}
$$

One backward pass, continued by one layer to the input. The panda became a gibbon with $\epsilon=0.007$, less than one step of an 8-bit image.

#### Adversarial training

Use the attack as augmentation: minimize

$$
\tilde J=\tfrac12J(\boldsymbol\theta,\mathbf x,y)+\tfrac12J\big(\boldsymbol\theta,\mathbf x+\epsilon\,\mathrm{sgn}(\nabla_{\mathbf x}J),y\big),
$$

and create the adversarial examples afresh in each step, against the current weights. This is a small game: the inner player maximizes the loss, the outer minimizes.

For logistic regression with labels $y=\pm1$ the inner game has a solution. The loss is $\zeta(-y(\mathbf w^\top\mathbf x+b))$ with the softplus $\zeta$; the worst perturbation lowers the margin by $\epsilon\lVert\mathbf w\rVert_1$:

$$
\mathbb E\,\zeta\big(-y(\mathbf w^\top\mathbf x+b)+\epsilon\lVert\mathbf w\rVert_1\big).
$$

This looks like L1 but is not the same. The penalty sits *inside* the loss. When the prediction is confidently right, $\zeta$ is flat and the penalty disappears. L1 goes on pulling.

Purely linear models can never resist: to be constant near the data and yet different between classes needs a nonlinear function. A network with a hidden layer *can*, if it is trained to. That is Goodfellow's reason for adversarial training as a regularizer: it teaches **local constancy near the data**. If no label is known, use the model's own prediction $\hat y$ as the target: *virtual* adversarial examples, a method for semi-supervised learning (P8.9).

> [!WARNING]
> FGSM is the simplest attack, not the strongest. A model that withstands FGSM may fall to an attack that takes several smaller steps. Never call a model "robust"; say *against which attack, at which $\epsilon$*.

### Step 4 — Algorithmic recipe

1. List the transformations that must not change the answer.
2. Can the architecture have them? Use it. Can you generate them? Augment.
3. Are they tiny and smooth, and data are scarce? Compute tangents by finite differences, check them by eye, add $\lambda\Omega$ by double backpropagation.
4. Is there an adversary, or do you want local constancy? Mix in FGSM examples; report accuracy as a function of $\epsilon$.

**Tangent propagation on 100 digits.** I give the network the tangents for small shifts right and down and test on unshifted, half-shifted and fully shifted digits.

```python
# Block 7 — Tangent propagation: teach the slope, not only the value
import numpy as np, torch, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
I = X.view(-1, 8, 8)
pad = F.pad(I, (1, 1, 1, 1))
Tx = ((pad[:, 1:-1, :-2] - pad[:, 1:-1, 2:]) / 2).reshape(-1, 64)  # d image/d(right)
Ty = ((pad[:, :-2, 1:-1] - pad[:, 2:, 1:-1]) / 2).reshape(-1, 64)  # d image/d(down)

def moved(x, s):                                    # shift right by s pixels (interpolated)
    return (1 - s) * x + s * F.pad(x.view(-1, 8, 8), (1, 0))[:, :, :-1].reshape(-1, 64)

def train(lam, seed, N=100, T=500):
    torch.manual_seed(seed)
    p = torch.randperm(len(X)); tr, te = p[:N], p[N:]
    net = torch.nn.Sequential(torch.nn.Linear(64, 60), torch.nn.Tanh(),
                              torch.nn.Linear(60, 10))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(T):
        x = X[tr].clone().requires_grad_()
        out = net(x)
        J = F.cross_entropy(out, y[tr])
        if lam:                                      # Omega = mean over data of |J_x tau|^2
            u = torch.zeros_like(out, requires_grad=True)
            g, = torch.autograd.grad(out, x, u, create_graph=True)       # J^T u
            for tau in (Tx[tr], Ty[tr]):
                jv, = torch.autograd.grad((g * tau).sum(), u, create_graph=True)  # J tau
                J = J + lam / 2 * (jv**2).sum(1).mean()
        opt.zero_grad(); J.backward(); opt.step()
    acc = lambda Z: (net(Z).argmax(1) == y[te]).float().mean().item()
    with torch.no_grad():
        return acc(X[te]), acc(moved(X[te], .5)), acc(moved(X[te], 1.))
print(f"{'lambda':>7}{'test':>9}{'shift 1/2 px':>14}{'shift 1 px':>12}")
for lam in (0, .01, .1, 1.):
    print(f"{lam:>7}" + "".join(f"{v:>{k}.3f}" for v, k in
          zip(np.mean([train(lam, s) for s in range(3)], 0), (9, 14, 12))))
```

```text
 lambda     test  shift 1/2 px  shift 1 px
      0    0.890         0.736       0.366
   0.01    0.878         0.759       0.441
    0.1    0.875         0.793       0.467
    1.0    0.864         0.771       0.475
```

A trick deserves a comment. We need $\mathbf J\boldsymbol\tau$, but frameworks give vector–Jacobian products $\mathbf J^\top\mathbf u$. This is *linear in $\mathbf u$*. Differentiate $(\mathbf J^\top\mathbf u)^\top\boldsymbol\tau=\mathbf u^\top\mathbf J\boldsymbol\tau$ with respect to $\mathbf u$, and you get $\mathbf J\boldsymbol\tau$.

The result is what the theory says, including the unpleasant part. On digits shifted by half a pixel accuracy rises from 0.74 to 0.79, on fully shifted ones from 0.37 to 0.47. On *unshifted* digits it falls slightly, from 0.89 to 0.87–0.88. We bought robustness; the test on centred digits did not ask for it. And 0.47 after a full pixel is still poor: a derivative at a point says little about a large step.

**The dimension argument and FGSM.**

```python
# Block 8 — Why linear models in high dimension are easy to fool; adversarial training
import numpy as np, torch, torch.nn.functional as F
rng = np.random.default_rng(0)
print("dimension n   random push   sign push   (both change every input by 0.01)")
for n in (10, 100, 1000, 100_000):
    w = rng.choice([-1., 1.], n) * rng.uniform(.5, 1.5, n)
    r = np.sqrt(np.mean([(w @ (.01 * rng.choice([-1, 1], n)))**2 for _ in range(200)]))
    print(f"{n:>11}{r:>14.3f}{w @ (.01*np.sign(w)):>12.2f}")

from sklearn.datasets import load_digits
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor(X / 16, dtype=torch.float32); y = torch.tensor(y)
p = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
tr, te = p[:1000], p[1000:]

def fgsm(net, x, t, eps):
    x = x.clone().requires_grad_()
    g, = torch.autograd.grad(F.cross_entropy(net(x), t), x)
    return (x + eps * g.sign()).clamp(0, 1).detach()

def train(adv, seed=0):
    torch.manual_seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(64, 100), torch.nn.ReLU(),
                              torch.nn.Linear(100, 10))
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(500):
        J = F.cross_entropy(net(X[tr]), y[tr])
        if adv: J = (J + F.cross_entropy(net(fgsm(net, X[tr], y[tr], .1)), y[tr])) / 2
        opt.zero_grad(); J.backward(); opt.step()
    return net
acc = lambda net, x: (net(x).argmax(1) == y[te]).float().mean().item()
print("eps:                 0      0.05     0.10     0.15   random .10")
for name, adv in (("standard", False), ("adversarial", True)):
    net = train(adv)
    torch.manual_seed(1); noise = .1 * torch.sign(torch.randn(X[te].shape))
    a = [acc(net, fgsm(net, X[te], y[te], e)) for e in (0, .05, .1, .15)]
    a.append(acc(net, (X[te] + noise).clamp(0, 1)))
    print(f"{name:<14}" + "".join(f"{v:>9.3f}" for v in a))
```

```text
dimension n   random push   sign push   (both change every input by 0.01)
         10         0.037        0.11
        100         0.105        1.00
       1000         0.373       10.17
     100000         3.133     1000.71
eps:                 0      0.05     0.10     0.15   random .10
standard          0.972    0.763    0.335    0.066    0.941
adversarial       0.982    0.952    0.841    0.563    0.981
```

The upper table is the whole theory: from 10 to 100 000 dimensions the random push grows from 0.04 to 3, the adversarial push from 0.1 to 1000. In the lower table compare two numbers of the first row. A *random* change of 0.1 per pixel costs three points (0.972 to 0.941). The *chosen* change of the same size costs sixty-four (0.335). After adversarial training the network keeps 0.841 at the same $\epsilon$, and here its clean accuracy is even a little better. (Do not count on that second gift: on many problems robustness costs clean accuracy.)

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Bishop §5.5.3–5.5.5 | The four approaches; tangent propagation; the proof that augmentation equals it to second order; Tikhonov. |
| Goodfellow §7.13–7.14 | Adversarial training, the linearity explanation, tangent distance, the manifold tangent classifier, limits of tangent methods. |
| Mitchell §12.4 | The oldest view: *knowledge changes the objective*. EBNN learns how far to trust each piece of knowledge. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Penalizing the full Jacobian when you know only one invariance. The network must also react to something.
> - Forgetting to detach the adversarial input: you then differentiate through the attack.
> - Leaving the valid pixel range. Clip to $[0,1]$ after the attack.
> - Teaching invariance that is wrong for the task. A detector of *position* must not be invariant to shifts.

Check yourself.

> [!CHECKPOINT]
>
> 1. $\mathbf w=(2,-1,0.5)$, $\epsilon=0.1$. Worst perturbation, and its effect on $\mathbf w^\top\mathbf x$? *($(0.1,-0.1,0.1)$; $0.1\cdot3.5=0.35$.)*
> 2. In $\Omega$ for augmentation, why may we drop the term with the second derivatives? *(It is multiplied by $y-\mathbb E[t\mid\mathbf x]$, which is of order $\nu$ at the optimum.)*
> 3. Which is stronger, L1 or adversarial training, on an example that is already classified with a huge margin? *(L1. The adversarial term vanishes there.)*
> 4. Tikhonov and tangent propagation: which needs knowledge about the world? *(Tangent propagation. Tikhonov asks for smoothness everywhere.)*

---

## P8.4 — First-Order Optimization

### Step 1 — Intuition

You stand in a long, narrow canyon. The river is far away, at the end of the canyon, and the canyon floor slopes toward it so gently that you hardly feel it. The walls are steep. You may only feel the slope under your feet, and take a step downhill.

The slope says: *cross the canyon!* So you climb down one wall, overshoot, stand on the other wall, and are told to cross back. You spend the day zig-zagging and reach the river next week.

Every method of this module is an answer to that canyon.

> [!INTUITION]
>
> - **Mini-batches**: look at the ground quickly and often, rather than perfectly and rarely.
> - **Momentum**: be a heavy ball, not a hiker. Back-and-forth pushes cancel; steady pushes add up.
> - **RMSProp**: take small steps along axes where the ground is steep, large ones where it is flat.
> - **Adam**: both together.
> - **Decay**: near the goal, shorten your stride.

### Step 2 — Visual mental model

![Optimization Trajectories in an Ill-Conditioned Ravine: SGD, Momentum, RMSProp, Adam](figures/fig19_optimization_trajectories.png)

The figure shows the loss $J=0.08\,w_1^2+2.2\,w_2^2$. Its curvatures are $0.16$ and $4.4$: condition number $27.5$. All four walkers start at $(-4.2,\,1.35)$ and take 35 steps.

- **SGD** (learning rate 0.38) multiplies $w_2$ by $1-0.38\cdot4.4=-0.67$ in each step: the sign flips every time. Along the floor it multiplies $w_1$ by $1-0.38\cdot0.16=0.94$: a crawl.
- **Momentum** damps the oscillation and gathers speed along the floor.
- **RMSProp** divides each coordinate by its own typical gradient. It moves almost diagonally, as if the canyon were round.
- **Adam**, with the settings of the figure, runs past the minimum and comes back in a loop. Memory has a price.

Do not take this as a ranking. The learning rates were chosen by hand for each method, and this canyon has two dimensions and no noise.

### Step 3 — Full development

#### Learning is not pure optimization

What we want is a small **risk**, the expected loss under the true distribution. What we have is the **empirical risk** $J=\frac1m\sum_i\mathcal L^{(i)}$. Goodfellow §8.1 names three differences from textbook optimization.

1. **The loss we minimize is a surrogate.** We care about classification errors, a step function with derivative zero almost everywhere. We minimize cross-entropy instead. The surrogate can even be better: the test error often keeps falling long after the training error has reached zero, because cross-entropy goes on pushing the classes apart.
2. **We stop before the minimum.** Early stopping halts by the dev error, while the gradient may still be large. In pure optimization you stop when the gradient is small.
3. **The cost is a sum over examples**, so we can estimate it from a few.

#### Mini-batch gradient descent

Ng's example: $m=5\,000\,000$. Batch gradient descent reads all five million examples for *one* step. Cut them into 5000 mini-batches of 1000, and one pass, an **epoch**, gives 5000 steps.

For mini-batch $\{t\}$ of size $B$: forward on $\mathbf X^{\{t\}}$, cost $J^{\{t\}}=\frac1B\sum\mathcal L+\frac{\lambda}{2B}\sum\lVert\mathbf W\rVert^2$, backward, update. (With $\frac\lambda{2B}$ the decay is $\lambda/B$ per step. Many codes use $\lambda/m$. Decide, and write it down.)

**What does a smaller batch cost?** The mean of $B$ gradients has standard error

$$
\mathrm{SE}=\frac{\sigma}{\sqrt B}.
$$

One hundred times more examples, one hundred times more work, and only **ten times** less error. After the first few hundred examples you pay a lot for little. Also, data sets repeat themselves; many examples say nearly the same.

| | Batch, $B=m$ | Mini-batch | Stochastic, $B=1$ |
|---|---|---|---|
| direction | exact | roughly right | noisy, right on average |
| cost curve | falls every step | falls with wobbles | very noisy |
| vectorization | yes | yes | lost |
| steps per epoch | 1 | $m/B$ | $m$ |
| near the minimum | converges | hovers | hovers more |

**Choosing $B$.** Fewer than about 2000 examples: use them all. Otherwise 64, 128, 256 or 512; powers of 2 fit memory and hardware. The batch must fit into CPU or GPU memory, or everything becomes suddenly slow. Very small batches have a regularizing effect through their noise, but need a small learning rate. Methods that use only $\mathbf g$ work with around 100 examples; methods that invert $\mathbf H$ need far more, because the inverse magnifies errors (Goodfellow §8.1.3).

**Shuffle.** Data sets are often sorted: all blood tests of patient 1, then patient 2. Then neighbouring examples are dependent and the estimates are biased. Shuffle $\mathbf X$ and $\mathbf Y$ with *the same* permutation. Shuffling once is usually enough; not shuffling at all can seriously hurt.

**A gift in the first epoch.** As long as no example is repeated, each mini-batch is a fresh sample from the true distribution. Its gradient is then an unbiased estimate of the gradient of the *true risk*, not merely of the training cost. Only from the second epoch on do we begin to optimize the training set.

*Nielsen's compass.* You sail to the magnetic pole with a compass that is off by 10 to 20 degrees each time you look, but right on average. If you look often, you arrive. You do not need a perfect compass you may consult once a day.

#### What makes the landscape hard

**Ill-conditioning.** Expand the cost for a step $-\alpha\mathbf g$:

$$
J(\mathbf w-\alpha\mathbf g)\approx J-\alpha\,\mathbf g^\top\mathbf g+\tfrac12\alpha^2\,\mathbf g^\top\mathbf H\mathbf g .
$$

If $\frac12\alpha\,\mathbf g^\top\mathbf H\mathbf g\gt\mathbf g^\top\mathbf g$, a step *downhill* raises the cost. On a quadratic the limit is $\alpha\lt2/\lambda_{\max}$. The best constant rate $\alpha=2/(\lambda_{\max}+\lambda_{\min})$ shrinks the worst error component per step by $(\kappa-1)/(\kappa+1)$. For our canyon that is $0.93$; for $\kappa=1000$ it is $0.998$. In real networks $\mathbf g^\top\mathbf H\mathbf g$ can grow during training while $\mathbf g^\top\mathbf g$ stays the same size: learning becomes slow *although the gradient is large*, because curvature forces smaller steps.

**Local minima** worried people for decades. First, many are copies: permuting hidden units gives $n!$ equal minima per layer (P7.2). They are harmless. The harmful ones would have high cost.

**Saddle points** are the real inhabitants of high dimensions (Dauphin et al. 2014; Goodfellow §8.2.3). At a critical point the Hessian has $n$ eigenvalues. For a minimum *all* must be positive. Toss a coin for each sign: $n$ heads in a row have probability $2^{-n}$. So critical points of random functions are nearly always saddles. Second fact: near a point of *low* cost the coin is loaded toward heads. Critical points of high cost are mostly saddles, and local minima tend to have low cost. Good news twice.

Block 11 in the next module plays the game. Gradient descent usually escapes saddles, because the smallest component along a downhill direction grows exponentially. The plateau *around* them costs time. Newton's method has a more serious problem, which we meet in P8.5.

**Cliffs.** Products of many weights create walls (P8.1). One step on a wall throws you to the other end of the landscape. The gradient's *direction* is still useful, its *length* is nonsense. **Gradient clipping** repairs the length:

$$
\text{if }\lVert\mathbf g\rVert\gt v:\qquad\mathbf g\leftarrow v\,\frac{\mathbf g}{\lVert\mathbf g\rVert} .
$$

It matters most for recurrent networks (Part 10), where the same matrix is multiplied $t$ times and $\mathbf W^t=\mathbf V\mathrm{diag}(\boldsymbol\lambda)^t\mathbf V^{-1}$.

**Bad global structure.** Sometimes every local step is fine, and yet the path is long, or the starting point lies on the wrong side of a mountain. No local method helps. A good start does.

#### Exponentially weighted averages

Before momentum, one tool. Given numbers $\theta_1,\theta_2,\dots$ (Ng: daily temperatures in London), define

$$
v_0=0,\qquad v_t=\beta v_{t-1}+(1-\beta)\theta_t .
$$

Unroll: $v_t=(1-\beta)\sum_{k=0}^{t-1}\beta^k\theta_{t-k}$. Old days fade geometrically. How long is the memory? $\beta^{1/(1-\beta)}\approx1/e$, for example $0.9^{10}=0.35$. After $1/(1-\beta)$ days the weight has dropped to about a third. So $v_t$ averages roughly the last $1/(1-\beta)$ days: 10 for $\beta=0.9$, 50 for $0.98$, 2 for $0.5$. It costs one number of memory and one line of code.

**Bias correction.** Because $v_0=0$, the first averages are too small. The weights in the sum add up to

$$
(1-\beta)\sum_{k=0}^{t-1}\beta^k=1-\beta^t,
$$

not to 1. Divide by exactly that:

$$
\boxed{\;\hat v_t=\frac{v_t}{1-\beta^t}\;}
$$

If all $\theta$ have the same mean $\mu$, then $\mathbb E[v_t]=\mu(1-\beta^t)$, and $\hat v_t$ is unbiased. With $\beta=0.9$ and temperatures 40, 49: $v_1=4$, $v_2=0.9\cdot4+4.9=8.5$; corrected $4/0.1=40$ and $8.5/0.19=44.7$. For large $t$ the correction disappears.

#### Momentum

Average the gradients and walk along the average:

$$
\mathbf v\leftarrow\beta\mathbf v+(1-\beta)\mathbf g,\qquad\mathbf w\leftarrow\mathbf w-\alpha\mathbf v .
$$

Across the canyon the gradients alternate in sign and the average is near zero. Along the floor they agree. Default: $\beta=0.9$. Bias correction is usually omitted here; after ten steps it does not matter.

**Physics.** Goodfellow writes $\mathbf v\leftarrow a\mathbf v-\epsilon\mathbf g$, $\mathbf w\leftarrow\mathbf w+\mathbf v$. A particle of unit mass, pushed by the force $-\nabla J$ and slowed by friction proportional to its velocity. Nielsen: $1-\mu$ is the friction. Without friction ($\mu=1$) the ball never comes to rest; with full friction ($\mu=0$) we are back at gradient descent.

**Terminal velocity.** If the gradient is always $\mathbf g$, the velocity settles where $\mathbf v=a\mathbf v-\epsilon\mathbf g$, so

$$
\lVert\mathbf v\rVert=\frac{\epsilon\lVert\mathbf g\rVert}{1-a}.
$$

With $a=0.9$ the ball rolls ten times faster than gradient descent. (In Ng's averaged form the terminal step is $\alpha\mathbf g$: the factor 10 is already divided out. Rescale $\alpha$ when you change convention.)

**How much does it help?** For a quadratic with the best constants, the worst component shrinks per step by

$$
\text{gradient descent: }\frac{\kappa-1}{\kappa+1},\qquad\text{momentum: }\frac{\sqrt\kappa-1}{\sqrt\kappa+1}.
$$

For $\kappa=27.5$: $0.93$ against $0.68$. For $\kappa=10\,000$ gradient descent needs about 5000 steps per factor $e$, momentum about 50. The condition number is replaced by its **square root**.

#### Nesterov momentum

If the ball will roll by $a\mathbf v$ anyway, measure the slope *there*, not here:

$$
\mathbf v\leftarrow a\mathbf v-\epsilon\,\nabla J(\mathbf w+a\mathbf v),\qquad\mathbf w\leftarrow\mathbf w+\mathbf v .
$$

It is a correction in advance: if the look-ahead point already lies on the opposite wall, its gradient brakes the ball one step earlier. For convex functions with exact gradients the error after $k$ steps falls like $O(1/k^2)$ instead of $O(1/k)$. For *stochastic* gradients this improvement of the rate is not proven to hold; in practice the method is about as good as momentum, often a little calmer.

#### Per-coordinate step sizes: AdaGrad, RMSProp

The canyon is steep along $w_2$ and flat along $w_1$. Why use one learning rate?

**AdaGrad** (P2.9) divides by the root of the sum of *all* squared gradients:

$$
\mathbf r\leftarrow\mathbf r+\mathbf g\odot\mathbf g,\qquad\mathbf w\leftarrow\mathbf w-\frac{\alpha}{\delta+\sqrt{\mathbf r}}\odot\mathbf g .
$$

A lovely method for convex problems and rare features. For deep networks the sum remembers the steep beginning forever, and the steps become too small before a good region is reached.

**RMSProp** (Hinton) forgets: it replaces the sum by an exponential average,

$$
\mathbf s\leftarrow\beta_2\mathbf s+(1-\beta_2)\,\mathbf g\odot\mathbf g,\qquad\mathbf w\leftarrow\mathbf w-\alpha\frac{\mathbf g}{\sqrt{\mathbf s}+\varepsilon}.
$$

Each coordinate moves by about $\alpha$ times "how unusual is this gradient compared with recent ones". The small $\varepsilon=10^{-8}$ protects against division by zero.

#### Adam

Momentum for the direction, RMSProp for the scale, bias correction for both. For $t=1,2,\dots$ on mini-batch $\{t\}$:

$$
\begin{aligned}
\mathbf v&\leftarrow\beta_1\mathbf v+(1-\beta_1)\,\mathbf g, &\qquad\mathbf s&\leftarrow\beta_2\mathbf s+(1-\beta_2)\,\mathbf g\odot\mathbf g,\\
\hat{\mathbf v}&=\frac{\mathbf v}{1-\beta_1^t}, &\hat{\mathbf s}&=\frac{\mathbf s}{1-\beta_2^t},\\
&&\mathbf w&\leftarrow\mathbf w-\alpha\,\frac{\hat{\mathbf v}}{\sqrt{\hat{\mathbf s}}+\varepsilon}.
\end{aligned}
$$

| Hyperparameter | Default | Tune it? |
|---|---|---|
| $\alpha$ | 0.001 | **always** |
| $\beta_1$ (mean of $g$) | 0.9 | rarely |
| $\beta_2$ (mean of $g^2$) | 0.999 | rarely |
| $\varepsilon$ | $10^{-8}$ | almost never |

The name: *adaptive moment estimation*.

> [!MATH]
> **By hand.** One weight, $\alpha=0.001$, first gradient $g=5$. $v=0.5$, $s=0.025$. Corrected: $\hat v=0.5/0.1=5$, $\hat s=0.025/0.001=25$. Step: $0.001\cdot5/5=0.001$. The first step of Adam has length $\alpha$ in *every* coordinate, whatever the gradient: Adam is scale-free.
>
> Without correction: $0.001\cdot0.5/\sqrt{0.025}=0.00316$. **More than three times too long**, at the moment when we know least. $\mathbf s$ starts at zero and needs a thousand steps to fill. That is why correction matters for Adam, and hardly for momentum.

Goodfellow's verdict in 2016 was that no optimizer is best everywhere; the choice depends mostly on how well you know its knobs. Two remarks from after the books. Adam can stop at slightly worse *test* error than well-tuned SGD with momentum on some vision tasks. And **AdamW** decouples weight decay: it applies $\mathbf w\leftarrow(1-\alpha\lambda')\mathbf w$ separately, instead of sending the penalty's gradient through the division by $\sqrt{\hat{\mathbf s}}$, where weights with large gradients would hardly decay at all.

#### Learning rate decay

With mini-batches the gradient never becomes zero; at the minimum the noise remains. A constant $\alpha$ ends as a cloud around the minimum, whose size is proportional to $\alpha$. So shrink it.

Sufficient conditions for convergence (Robbins and Monro):

$$
\sum_{k=1}^\infty\alpha_k=\infty\ \text{(you can reach any place)},\qquad\sum_{k=1}^\infty\alpha_k^2\lt\infty\ \text{(the noise dies)}.
$$

| Schedule | Formula |
|---|---|
| Ng, inverse | $\alpha=\alpha_0/(1+\mathtt{decay\_rate}\cdot\mathtt{epoch})$ |
| exponential | $\alpha=0.95^{\rm epoch}\,\alpha_0$ |
| square root | $\alpha=k\,\alpha_0/\sqrt{\rm epoch}$ |
| staircase | halve it every few epochs, or when the dev error stalls |
| linear (Goodfellow) | $\alpha_k=(1-\frac k\tau)\alpha_0+\frac k\tau\alpha_\tau$ up to $k=\tau$, then constant; $\alpha_\tau\approx0.01\,\alpha_0$ |
| by hand | watch the run for days and turn the knob |

*Example.* $\alpha_0=0.2$, decay rate 1: epochs 1 to 4 give $0.1,\ 0.067,\ 0.05,\ 0.04$.

**Do not optimize the last digit.** For a convex cost the excess error of SGD after $k$ steps is $O(1/\sqrt k)$, for a strongly convex one $O(1/k)$. Batch methods converge faster in theory. But the generalization error itself cannot fall faster than $O(1/k)$ in the number of examples (Cramér–Rao). Chasing a faster rate on the training cost means overfitting more precisely (Bottou and Bousquet).

**Which $\alpha_0$?** Nielsen's procedure, still the best to do by hand: start at $0.01$; if the training cost falls in the first epochs, try $0.1$, $1.0$, … until it oscillates; otherwise go down. You then know the *threshold*. Use about half of it. Judge by the **training cost**: the learning rate is there to control the minimization. (All other hyperparameters are judged on the dev set.)

### Step 4 — Algorithmic recipe

1. Shuffle. Batches of 64 to 512.
2. Start with Adam, $\alpha=10^{-3}$, or with momentum $\beta=0.9$.
3. Find the threshold for $\alpha$; use half of it.
4. Plot the cost per mini-batch and a moving average of it. Spikes: clip gradients or lower $\alpha$.
5. When the cost stalls, decay $\alpha$ by 2 to 10.
6. Only then compare optimizers, *each with its own tuned learning rate*.

```python
# Block 9 — Four optimizers in the ravine of the figure, and why bias correction exists
import numpy as np
curv = np.array([0.16, 4.4])                        # J = 0.08 w1^2 + 2.2 w2^2, kappa = 27.5
start = np.array([-4.2, 1.35])
J = lambda w: 0.5 * np.sum(curv * w**2)

def sgd(lr=0.38):
    def step(g, s, t): return -lr * g
    return step
def momentum(lr=0.42, b=0.8):
    def step(g, s, t):
        s["v"] = b * s.get("v", 0) + (1 - b) * g
        return -lr * s["v"]
    return step
def nesterov(lr=0.42, b=0.8):                   # look-ahead, rewritten at the shifted point
    def step(g, s, t):
        s["v"] = b * s.get("v", 0) + (1 - b) * g
        return -lr * (b * s["v"] + (1 - b) * g)
    return step
def adagrad(lr=1.0, e=1e-8):
    def step(g, s, t):
        s["r"] = s.get("r", 0) + g**2
        return -lr * g / (np.sqrt(s["r"]) + e)
    return step
def rmsprop(lr=0.18, b=0.9, e=1e-8):
    def step(g, s, t):
        s["s"] = b * s.get("s", 0) + (1 - b) * g**2
        return -lr * g / (np.sqrt(s["s"]) + e)
    return step
def adam(lr=0.28, b1=0.85, b2=0.90, e=1e-8, correct=True):
    def step(g, s, t):
        s["v"] = b1 * s.get("v", 0) + (1 - b1) * g
        s["s"] = b2 * s.get("s", 0) + (1 - b2) * g**2
        v, r = (s["v"]/(1-b1**t), s["s"]/(1-b2**t)) if correct else (s["v"], s["s"])
        return -lr * v / (np.sqrt(r) + e)
    return step

print(f"{'method':<12}{'after 1 step':>18}{'J, 10':>9}{'J, 35':>9}"
      f"{'J, 100':>10}{'w2 flips':>10}")
for name, opt in [("SGD", sgd()), ("momentum", momentum()), ("Nesterov", nesterov()),
                  ("AdaGrad", adagrad()), ("RMSProp", rmsprop()), ("Adam", adam())]:
    w, s, path = start.copy(), {}, [start]
    for t in range(1, 101):
        w = w + opt(curv * w, s, t); path.append(w)
    path = np.array(path); flips = np.sum(np.diff(np.sign(path[:36, 1])) != 0)
    print(f"{name:<12}{np.round(path[1], 3)!s:>18}{J(path[10]):>9.2g}{J(path[35]):>9.2g}"
          f"{J(path[100]):>10.2g}{flips:>10}")

print("\nfirst Adam steps, defaults b1=.9, b2=.999, lr=.001, constant gradient g = 5")
for c in (True, False):
    s, f = {}, adam(lr=1e-3, b1=.9, b2=.999, correct=c)
    steps = [round(float(-f(5.0, s, t)) * 1e3, 3) for t in range(1, 7)]
    print(f"  corrected={c!s:<6}", steps, "x 1e-3")
```

```text
method            after 1 step    J, 10    J, 35    J, 100  w2 flips
SGD            [-3.945 -0.907]      0.4    0.017     5e-06        35
momentum       [-4.144  0.851]     0.93   0.0028   7.5e-10         7
Nesterov       [-4.098  0.452]     0.49   0.0035   1.8e-10         7
AdaGrad          [-3.2   0.35]    0.039  2.1e-05   6.6e-14         0
RMSProp        [-3.631  0.781]      0.2  4.7e-05     0.026        13
Adam             [-3.92  1.07]     0.71    0.017   0.00075         4

first Adam steps, defaults b1=.9, b2=.999, lr=.001, constant gradient g = 5
  corrected=True   [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] x 1e-3
  corrected=False  [3.162, 4.25, 4.95, 5.442, 5.797, 6.057] x 1e-3
```

Check row by row against the figure. SGD changes the sign of $w_2$ in all 35 steps. Momentum is *behind* after ten steps and six times ahead after 35: it needs time to gather speed. After 100 steps the two momentum methods are four orders of magnitude better than SGD.

Look at RMSProp's last column. After 35 steps its cost was $0.00005$, after 100 it is $0.026$, *worse*. RMSProp divides by the size of recent gradients. Near the minimum gradients shrink and so does the divisor; the step stays about $\alpha$, and the walker trembles around the goal. Adam trembles less, but also has a floor. This is why adaptive methods need **decay**. AdaGrad, whose sum never forgets, has the decay built in, and wins this convex toy. On a deep network the same memory is its weakness.

The last lines confirm our hand calculation, and show that without correction the error grows for a while: six times too long after six steps.

```python
# Block 10 — Mini-batches, moving averages, and the noise floor
import numpy as np
rng = np.random.default_rng(0)

def mini_batches(X, Y, size, rng):                   # examples in columns, Ng's convention
    p = rng.permutation(X.shape[1])                  # ONE permutation for both X and Y
    return [(X[:, p[k:k+size]], Y[:, p[k:k+size]]) for k in range(0, len(p), size)]
parts = mini_batches(rng.random((3, 1000)), rng.random((1, 1000)), 256, rng)
print("batch sizes for m=1000, size 256:", [b[0].shape[1] for b in parts])

g = 0.2 + rng.standard_normal(1_000_000)             # per-example gradients: mean 0.2, sd 1
for B in (1, 100, 10_000):
    est = g[:1_000_000 // B * B].reshape(-1, B).mean(1)
    print(f"  B={B:>6}: sd of gradient {est.std():.4f} (theory {B**-.5:.4f}),"
          f"  wrong sign {np.mean(est < 0):.3f}")

theta = np.array([40, 49, 45, 44, 50.])              # Ng's temperatures, beta = 0.9
v = 0
print("day  raw average  corrected")
for t, th in enumerate(theta, 1):
    v = .9 * v + .1 * th
    print(f"{t:>3}{v:>12.2f}{v / (1 - .9**t):>11.2f}")

lam, d = np.array([1.0, 0.1]), 2                     # noisy quadratic: J = 1/2 sum lam w^2
def sgd(rate, T=20_000, runs=400):
    w = np.ones((runs, d)) * 3; mean = np.zeros_like(w); r = np.random.default_rng(1)
    for t in range(T):
        w = w - rate(t) * (lam * w + r.standard_normal(w.shape))
        mean = .999 * mean + .001 * w
    return .5 * (lam * w**2).sum(1).mean(), .5 * (lam * mean**2).sum(1).mean()
print("excess loss after 20000 noisy steps      last point   averaged weights")
for name, f in [("constant 0.1", lambda t: .1), ("constant 0.01", lambda t: .01),
                ("0.1/(1 + 0.01 t)", lambda t: .1 / (1 + .01 * t)),
                ("0.1/sqrt(1 + 0.01 t)", lambda t: .1 / (1 + .01 * t)**.5)]:
    a, b = sgd(f); print(f"  {name:<34}{a:>12.5f}{b:>16.5f}")
```

```text
batch sizes for m=1000, size 256: [256, 256, 256, 232]
  B=     1: sd of gradient 1.0007 (theory 1.0000),  wrong sign 0.420
  B=   100: sd of gradient 0.1001 (theory 0.1000),  wrong sign 0.023
  B= 10000: sd of gradient 0.0101 (theory 0.0100),  wrong sign 0.000
day  raw average  corrected
  1        4.00      40.00
  2        8.50      44.74
  3       12.15      44.83
  4       15.34      44.59
  5       18.80      45.91
excess loss after 20000 noisy steps      last point   averaged weights
  constant 0.1                           0.05047         0.00260
  constant 0.01                          0.00498         0.00163
  0.1/(1 + 0.01 t)                       0.00040         0.00036
  0.1/sqrt(1 + 0.01 t)                   0.00363         0.00142
```

The first part verifies $\sigma/\sqrt B$. With a single example the direction is wrong 42% of the time, and learning works nevertheless. The temperatures agree with the hand calculation. The last table is a law: divide a constant $\alpha$ by 10, and the noise floor falls by 10; decay like $1/t$, and it falls to almost nothing. The right column belongs to P8.6: *averaging the weights* gives much of this for free.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Ng C2 W2 | The clearest path: averages first, then momentum, RMSProp, Adam. Bias correction with temperatures. |
| Goodfellow Ch. 8, §5.9 | What learning has that optimization has not; the catalogue of obstacles; convergence rates; Nesterov. |
| Nielsen Ch. 3 | The compass, finding $\alpha$ by its threshold, momentum as friction. |
| Mitchell §4.5.2 | Momentum in 1997: rolling through small local minima and over flat regions. |
| Dauphin et al. (via Goodfellow) | Saddles, not local minima, dominate in high dimension. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Comparing two optimizers at the same learning rate. The numbers mean different things.
> - Shuffling $\mathbf X$ and $\mathbf Y$ with different permutations. The network then learns nothing and no error is raised.
> - Resetting $t$ in Adam at each epoch. The bias correction then starts again and again.
> - Clipping each layer's gradient separately and expecting the direction to be kept. Clip the norm of the *whole* gradient.
> - Decaying the learning rate too early. The curve looks beautiful and stops too high.

Check yourself.

> [!CHECKPOINT]
>
> 1. $\beta=0.98$. Over how many steps does the average look back? What is the correction factor at $t=1$? *(About 50; divide by 0.02.)*
> 2. $m=1000$, $B=64$. How many mini-batches, and how large is the last? *(16; the last has 40.)*
> 3. $\alpha$ is far too large for Adam's taste, and the gradient suddenly becomes 1000 times larger. By what factor does the next step grow at most? *(Not by 1000. With $\beta_2=0.999$: $\hat v$ takes 10% of $g$, $\sqrt{\hat s}$ about 3.2% of it; the ratio is near 3.2.)*
> 4. Your cost oscillates with constant amplitude. What do you try first? *(Decay $\alpha$, or a larger batch. It is the noise floor.)*
> 5. Why are high-cost local minima rare in high dimension? *(All $n$ eigenvalues must be positive, and at high cost each is about as likely to be negative.)*

---

## P8.5 — Second-Order Optimization

### Step 1 — Intuition

The gradient tells you which way is down. It does not tell you *how far* the floor is. For that you must feel how the slope changes: the curvature. If the ground drops steeply but flattens fast, the bottom is near. If it drops gently and does not flatten, the bottom is far away, and you may run.

Newton's method replaces the landscape around you by the bowl that fits best, and jumps to the bottom of that bowl. In a true bowl that takes *one* jump, whatever its shape.

> [!INTUITION]
> Second-order methods are expensive advice. One good adviser (the Hessian) who needs a week for each answer, or a thousand quick guesses from people in the street (SGD)? For small, smooth, noise-free problems take the adviser. For deep networks with noisy gradients the street usually wins. The art is to get the adviser's opinion without paying the full fee.

### Step 2 — Visual mental model

```text
  gradient descent        Newton                   Newton near a saddle

   \    |    /          \         /                     up
    \ . |   /            \       /                       |
     \ `.  /              \  .  /  <- jump to the   left-+-right : down on both sides
      \_|_/                \_*_/      bottom of          |
   many steps            the fitted bowl            * <- Newton jumps HERE: the fitted
                                                         "bowl" has its critical point,
                                                         and Newton does not ask which kind
```

### Step 3 — Full development

#### Newton's method

Second-order Taylor expansion around $\mathbf w_0$:

$$
J(\mathbf w)\approx J(\mathbf w_0)+(\mathbf w-\mathbf w_0)^\top\mathbf g+\tfrac12(\mathbf w-\mathbf w_0)^\top\mathbf H(\mathbf w-\mathbf w_0).
$$

Set the gradient of the right side to zero, $\mathbf g+\mathbf H(\mathbf w-\mathbf w_0)=0$:

$$
\boxed{\;\mathbf w\leftarrow\mathbf w_0-\mathbf H^{-1}\mathbf g\;}
$$

On a quadratic with $\mathbf H\succ0$ this is the exact minimum. Otherwise repeat. In an eigen-direction of $\mathbf H$ the step is $-g_i/\lambda_i$: *each direction gets its own learning rate $1/\lambda_i$*. The canyon becomes a round bowl. The method is also invariant under linear changes of coordinates, which gradient descent is not. IRLS for logistic regression (P2.6) is Newton's method.

**Why it is not the standard method for networks.**

1. *Price.* $\mathbf H$ has $k^2$ entries and inverting it costs $O(k^3)$, at every step. A small network with $10^6$ weights would need $10^{12}$ numbers.
2. *Noise.* $\mathbf H^{-1}$ magnifies errors in $\mathbf g$. One needs batches of about 10 000.
3. *Saddles.* The next paragraph.

#### Saddle points attract Newton

Let the critical point be $\mathbf w^*$, and take a region where the quadratic model is exact, so $\mathbf g=\mathbf H(\mathbf w-\mathbf w^*)$. Then the Newton step is

$$
\mathbf w-\mathbf H^{-1}\mathbf H(\mathbf w-\mathbf w^*)=\mathbf w^* ,
$$

*for any invertible* $\mathbf H$. Nothing in the formula asks whether the eigenvalues are positive. Along an axis with $\lambda_i\lt0$ gradient descent moves by $-\alpha\lambda_i(w_i-w_i^*)$, away from the saddle, which is right. Newton divides by the negative $\lambda_i$, the sign flips, and it moves *uphill*, to the saddle. And P8.4 told us that in high dimension nearly all critical points are saddles.

**Two repairs.**

*Damping* (Levenberg–Marquardt): $\mathbf w\leftarrow\mathbf w_0-(\mathbf H+\alpha\mathbf I)^{-1}\mathbf g$. If $\alpha\gt\lvert\lambda_{\min}\rvert$, all $\lambda_i+\alpha$ are positive and every step goes downhill. For large $\alpha$ the step becomes $\mathbf g/\alpha$: gradient descent. With strong negative curvature $\alpha$ must be so large that you lose the advantage. We met the same matrix in P8.2: there $\alpha$ was a prior, here it is caution.

*Saddle-free Newton* (Dauphin et al.): replace every eigenvalue by its absolute value, $\lvert\mathbf H\rvert=\mathbf Q\lvert\boldsymbol\Lambda\rvert\mathbf Q^\top$. The step length keeps the information "how curved", the direction stays downhill.

#### Line search

Given a downhill direction $\mathbf p$, find a good $\eta$ along it. *Exact*: minimize $J(\mathbf w+\eta\mathbf p)$. *Backtracking*: start with $\eta=1$ and halve it until the cost has fallen by a reasonable part of what the slope promised,

$$
J(\mathbf w+\eta\mathbf p)\le J(\mathbf w)+c\,\eta\,\mathbf g^\top\mathbf p,\qquad c=10^{-4}.
$$

Steepest descent with *exact* line search zig-zags on principle. At the best point along $\mathbf p$ the new gradient is orthogonal to $\mathbf p$: otherwise one could go on. So each direction is perpendicular to the one before, and each step partly destroys what the previous step achieved.

#### Conjugate gradients

Can we choose the next direction so that it does *not* disturb the previous one? After minimizing along $\mathbf d_{t-1}$ the gradient component along it is zero. Moving along $\mathbf d_t$ changes the gradient by $\eta\mathbf H\mathbf d_t$. We demand that this has no component along $\mathbf d_{t-1}$:

$$
\mathbf d_{t-1}^\top\mathbf H\,\mathbf d_t=0 .
$$

Such directions are called **conjugate**. In $k$ dimensions there are $k$ of them, and $k$ line searches reach the minimum of a quadratic exactly. Look for the new direction in the form

$$
\mathbf d_t=-\mathbf g_t+\beta_t\mathbf d_{t-1}.
$$

It looks as if one needs $\mathbf H$ to find $\beta_t$. Multiply by $\mathbf d_{t-1}^\top\mathbf H$, demand zero:

$$
\beta_t=\frac{\mathbf g_t^\top\mathbf H\mathbf d_{t-1}}{\mathbf d_{t-1}^\top\mathbf H\mathbf d_{t-1}},\qquad\text{and with}\quad\mathbf H\mathbf d_{t-1}=\frac{\mathbf g_t-\mathbf g_{t-1}}{\eta}
$$

the Hessian disappears. Exact line searches give $\mathbf g_t^\top\mathbf d_{t-1}=0$ and, on a quadratic, $\mathbf g_t^\top\mathbf g_{t-1}=0$. Then the denominator (times $\eta$) is $(\mathbf g_t-\mathbf g_{t-1})^\top\mathbf d_{t-1}=-\mathbf g_{t-1}^\top\mathbf d_{t-1}=\mathbf g_{t-1}^\top\mathbf g_{t-1}$, and we get the two famous formulas:

$$
\beta^{\rm FR}_t=\frac{\mathbf g_t^\top\mathbf g_t}{\mathbf g_{t-1}^\top\mathbf g_{t-1}}\ \text{(Fletcher–Reeves)},\qquad
\beta^{\rm PR}_t=\frac{(\mathbf g_t-\mathbf g_{t-1})^\top\mathbf g_t}{\mathbf g_{t-1}^\top\mathbf g_{t-1}}\ \text{(Polak–Ribière)}.
$$

Equal on quadratics, different elsewhere. Notice the form: $\mathbf d_t=-\mathbf g_t+\beta_t\mathbf d_{t-1}$ is **momentum with a coefficient computed at each step**. The error falls per step by about $(\sqrt\kappa-1)/(\sqrt\kappa+1)$, the best rate we saw in P8.4, without tuning.

For a non-quadratic cost, *nonlinear CG* restarts from $-\mathbf g$ now and then, since old directions lose their conjugacy.

#### BFGS and L-BFGS

Build an approximation of $\mathbf H^{-1}$ from the gradients you have seen anyway. After a step $\mathbf s=\mathbf w_{t+1}-\mathbf w_t$ the gradient changed by $\mathbf y=\mathbf g_{t+1}-\mathbf g_t$. On a quadratic $\mathbf y=\mathbf H\mathbf s$. So demand of the new approximation $\mathbf M$ the **secant condition**

$$
\mathbf M_{t+1}\,\mathbf y=\mathbf s .
$$

That does not determine $\mathbf M$. BFGS takes the symmetric matrix closest (in a suitable norm) to the old one:

$$
\boxed{\;\mathbf M_{t+1}=\Big(\mathbf I-\frac{\mathbf s\mathbf y^\top}{\mathbf y^\top\mathbf s}\Big)\mathbf M_t\Big(\mathbf I-\frac{\mathbf y\mathbf s^\top}{\mathbf y^\top\mathbf s}\Big)+\frac{\mathbf s\mathbf s^\top}{\mathbf y^\top\mathbf s}\;}
$$

*Check.* $\big(\mathbf I-\frac{\mathbf y\mathbf s^\top}{\mathbf y^\top\mathbf s}\big)\mathbf y=\mathbf y-\mathbf y=0$, and $\frac{\mathbf s\mathbf s^\top\mathbf y}{\mathbf y^\top\mathbf s}=\mathbf s$. The condition holds. If $\mathbf M_t\succ0$ and $\mathbf y^\top\mathbf s\gt0$, then $\mathbf M_{t+1}\succ0$, so $\mathbf p=-\mathbf M\mathbf g$ always points downhill: BFGS cannot be attracted by saddles as Newton is. The price per step is $O(k^2)$ instead of $O(k^3)$, and the line search may be sloppy.

It still stores $k^2$ numbers. **L-BFGS** stores no matrix, only the last $m$ pairs $(\mathbf s,\mathbf y)$, 5 to 20 of them. The product $\mathbf M\mathbf g$ comes from a "two-loop recursion" at cost $O(mk)$. With $m=0$ history and exact line search it reduces to a form of conjugate gradients. For logistic regression, CRFs and any medium-sized smooth full-batch problem it is the first choice (Murphy §8.3.5). With small noisy mini-batches it suffers, because $\mathbf y$ is a *difference of two noisy gradients*.

#### Hessian-free optimization

CG needs $\mathbf H$ only in products $\mathbf H\mathbf d$, and P7.5 gave us those for the price of about one more gradient:

$$
\mathbf H\mathbf v=\nabla_{\mathbf w}\big[(\nabla_{\mathbf w}J)^\top\mathbf v\big]\approx\frac{\nabla J(\mathbf w+\epsilon\mathbf v)-\nabla J(\mathbf w-\epsilon\mathbf v)}{2\epsilon}.
$$

So: solve the Newton system $(\mathbf G+\alpha\mathbf I)\mathbf p=-\mathbf g$ approximately by a few dozen CG steps, then step along $\mathbf p$, adapt $\alpha$, repeat. Usually $\mathbf G$ is the Gauss–Newton matrix (P7.5), which is positive semidefinite, so CG is safe and saddles do not attract. Murphy calls the family *truncated Newton*; Martens (2010) trained deep autoencoders with it, from a random start, that first-order methods had failed on. Later, good initialization and well-scheduled momentum reached similar results at a lower price (Sutskever et al.).

| Method | Uses | Memory | Work per step | Good for |
|---|---|---|---|---|
| gradient descent, SGD | $\mathbf g$ | $k$ | one gradient | everything large and noisy |
| momentum, Adam | $\mathbf g$ + averages | $2k$–$3k$ | one gradient | the same |
| nonlinear CG | $\mathbf g$ + line search | $3k$ | several costs | smooth, full batch |
| L-BFGS | $m$ pairs | $2mk$ | $O(mk)$ + line search | smooth, full batch, convex |
| BFGS | $\mathbf M\approx\mathbf H^{-1}$ | $k^2$ | $O(k^2)$ | up to some thousand weights |
| Newton | $\mathbf H$ | $k^2$ | $O(k^3)$ | tiny problems; IRLS |
| Hessian-free | products $\mathbf H\mathbf v$ | a few $k$ | dozens of gradients | hard, large, big batches |

#### And the diagonal?

Adam's $1/\sqrt{\hat{\mathbf s}}$ looks like a diagonal Newton method. Careful: $\hat{\mathbf s}$ averages *squared gradients*, not second derivatives, and Adam takes a root. On a quadratic with exact gradients the two are not the same. The right reading is "normalize each coordinate by its typical gradient": a rough, robust, cheap preconditioner.

### Step 4 — Algorithmic recipe

1. Small smooth problem, full batch: L-BFGS from a library. Done.
2. A linear system or quadratic with a cheap $\mathbf H\mathbf v$: conjugate gradients.
3. A deep network: Adam or momentum. Consider second-order ideas only if the batch is large and the canyon extreme.
4. Any Newton step on a non-convex cost: damp it, or use Gauss–Newton. Never invert a raw Hessian.

```python
# Block 11 — Local minima are rare in high dimension; Newton walks into saddles
import numpy as np
rng = np.random.default_rng(0)
print("n   P(all eigenvalues > 0)   coin model 2^-n      (random symmetric Hessians)")
for n in range(1, 7):
    A = rng.standard_normal((400_000, n, n)); H = (A + A.transpose(0, 2, 1)) / 2
    print(f"{n}{np.mean(np.linalg.eigvalsh(H)[:, 0] > 0):>18.5f}{2.0**-n:>20.5f}")
print("shift the spectrum (a point of lower cost has more positive curvature), n = 6:")
for c in (0, 1, 2, 3):
    H = (A + A.transpose(0, 2, 1)) / 2 + c * np.eye(6)
    print(f"  shift {c}: P(minimum) = {np.mean(np.linalg.eigvalsh(H)[:, 0] > 0):.4f}")

f = lambda w: .5 * w[0]**2 - .5 * w[1]**2 + .25 * w[1]**4   # saddle at 0, minima (0, +-1)
grad = lambda w: np.array([w[0], -w[1] + w[1]**3])
hess = lambda w: np.diag([1.0, -1 + 3 * w[1]**2])
def saddle_free(w):
    e, Q = np.linalg.eigh(hess(w)); return Q @ (Q.T @ grad(w) / np.maximum(abs(e), 1e-3))
rules = {"gradient descent, lr 0.3": lambda w: .3 * grad(w),
         "Newton": lambda w: np.linalg.solve(hess(w), grad(w)),
         "damped Newton, alpha 1.5":
             lambda w: np.linalg.solve(hess(w) + 1.5 * np.eye(2), grad(w)),
         "saddle-free Newton |H|": saddle_free}
for name, step in rules.items():
    w = np.array([1.0, 0.1])
    for _ in range(25): w = w - step(w)
    print(f"{name:<26} ends at ({w[0]:+.4f}, {w[1]:+.4f}),  J = {f(w):+.4f}")
```

```text
n   P(all eigenvalues > 0)   coin model 2^-n      (random symmetric Hessians)
1           0.49988             0.50000
2           0.14636             0.25000
3           0.02489             0.12500
4           0.00256             0.06250
5           0.00011             0.03125
6           0.00000             0.01562
shift the spectrum (a point of lower cost has more positive curvature), n = 6:
  shift 0: P(minimum) = 0.0000
  shift 1: P(minimum) = 0.0044
  shift 2: P(minimum) = 0.1686
  shift 3: P(minimum) = 0.7050
gradient descent, lr 0.3   ends at (+0.0001, +1.0000),  J = -0.2500
Newton                     ends at (+0.0000, +0.0000),  J = +0.0000
damped Newton, alpha 1.5   ends at (+0.0000, +1.0000),  J = -0.2500
saddle-free Newton |H|     ends at (+0.0000, +1.0000),  J = -0.2500
```

The coin model was even too optimistic. For the random symmetric matrices used here the probability that all eigenvalues are positive falls far faster than $2^{-n}$, because eigenvalues repel each other: the smallest is pushed down. For $n=6$ not one of 400 000 matrices was positive definite. Shift the whole spectrum upward, as happens at low cost, and minima become common.

The lower part shows the attraction. Four methods start at the same point, next to a saddle. Newton walks into it and stays, at $J=0$. The other three find a minimum at $J=-0.25$.

```python
# Block 12 — Conjugate gradients, BFGS, L-BFGS from scratch; Hessian-free products
import numpy as np
from collections import deque
rng = np.random.default_rng(0)
n = 50
Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
H = Q @ np.diag(np.logspace(0, 3, n)) @ Q.T; b = rng.standard_normal(n)
star = np.linalg.solve(H, b)
err = lambda x: np.linalg.norm(x - star) / np.linalg.norm(star)

def steepest(T):
    x = np.zeros(n)
    for _ in range(T):
        g = H @ x - b; x = x - (g @ g) / (g @ H @ g) * g
    return x
def cg(T):
    x = np.zeros(n); r = b - H @ x; d = r.copy()
    for _ in range(T):
        Hd = H @ d; a = (r @ r) / (d @ Hd)           # only products H d are needed
        x = x + a * d; r2 = r - a * Hd
        d = r2 + (r2 @ r2) / (r @ r) * d; r = r2     # Fletcher-Reeves beta
    return x
print("quadratic, n = 50, condition number 1000: relative distance to the optimum")
for T in (10, 25, 50, 60):
    print(f"  {T:>3} steps: steepest descent {err(steepest(T)):.1e}   CG {err(cg(T)):.1e}")

def rosen(w): return np.sum(100 * (w[1:] - w[:-1]**2)**2 + (1 - w[:-1])**2)
def grad(w):
    g = np.zeros_like(w); d = w[1:] - w[:-1]**2
    g[:-1] = -400 * w[:-1] * d - 2 * (1 - w[:-1]); g[1:] += 200 * d
    return g
def search(w, p, g, c=1e-4):                         # backtracking, sufficient decrease
    a = 1.0
    while rosen(w + a * p) > rosen(w) + c * a * (g @ p): a *= .5
    return a
def bfgs(w, T):
    M = np.eye(len(w)); g = grad(w)
    for t in range(1, T + 1):
        p = -M @ g; a = search(w, p, g); s = a * p; w = w + s
        g2 = grad(w); y = g2 - g; g = g2
        if y @ s > 1e-12:                            # keeps M positive definite
            V = np.eye(len(w)) - np.outer(s, y) / (y @ s)
            M = V @ M @ V.T + np.outer(s, s) / (y @ s)
        if np.linalg.norm(g) < 1e-6: break
    return t, rosen(w)
def lbfgs(w, T, m=5):
    mem = deque(maxlen=m); g = grad(w)
    for t in range(1, T + 1):
        q, al = g.copy(), []
        for s, y in reversed(mem):               # two-loop recursion: M g without storing M
            al.append((s @ q) / (y @ s)); q -= al[-1] * y
        if mem: s, y = mem[-1]; q *= (s @ y) / (y @ y)
        for (s, y), a in zip(mem, reversed(al)):
            q += s * (a - (y @ q) / (y @ s))
        a = search(w, -q, g); s = -a * q; w = w + s
        g2 = grad(w); y = g2 - g; g = g2
        if y @ s > 1e-12: mem.append((s, y))
        if np.linalg.norm(g) < 1e-6: break
    return t, rosen(w)
w0 = np.full(10, -1.0); w = w0.copy(); t = 0
while np.linalg.norm(grad(w)) > 1e-6 and t < 100_000:
    g = grad(w); w = w - search(w, -g, g) * g; t += 1
print("10-dimensional Rosenbrock valley, steps until |g| < 1e-6 (or limit)")
print(f"  gradient descent + line search: {t:>6}   J = {rosen(w):.1e}")
print("  BFGS  :  steps %d   J = %.1e" % bfgs(w0.copy(), 2000))
print("  L-BFGS (5 pairs): steps %d   J = %.1e" % lbfgs(w0.copy(), 2000))
v = rng.standard_normal(10); e = 1e-5
Hv = (grad(w0 + e * v) - grad(w0 - e * v)) / (2 * e) # Hessian-free: two gradients
Hfull = np.array([(grad(w0 + e*u) - grad(w0 - e*u)) / (2 * e) for u in np.eye(10)])
print("Hessian-vector product, relative error:",
      f"{np.linalg.norm(Hv - Hfull @ v) / np.linalg.norm(Hv):.0e}")
```

```text
quadratic, n = 50, condition number 1000: relative distance to the optimum
   10 steps: steepest descent 9.1e-01   CG 5.7e-01
   25 steps: steepest descent 8.2e-01   CG 1.2e-01
   50 steps: steepest descent 7.1e-01   CG 1.9e-03
   60 steps: steepest descent 6.7e-01   CG 3.2e-04
10-dimensional Rosenbrock valley, steps until |g| < 1e-6 (or limit)
  gradient descent + line search:  21447   J = 5.5e-13
  BFGS  :  steps 46   J = 8.8e-17
  L-BFGS (5 pairs): steps 57   J = 1.1e-15
Hessian-vector product, relative error: 4e-11
```

On the quadratic with $\kappa=1000$ steepest descent has covered a third of the way after 60 steps; CG has three correct digits. Theory promises the *exact* minimum after 50 CG steps, and we see $2\times10^{-3}$: rounding errors destroy the conjugacy slowly, so in practice one simply continues. On the curved Rosenbrock valley gradient descent needs 21 447 steps, BFGS 46, L-BFGS with five pairs 57. If your problem is small and exact, use curvature.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Goodfellow §8.6 | Newton, CG, BFGS from the viewpoint of deep learning, and why they are rarely used there. |
| Murphy §8.3 | The precise formulas for $\mathbf B$ and $\mathbf C$, L-BFGS, truncated Newton, all tied to logistic regression. |
| Bishop §5.4 (P7.5) | Exact Hessian–vector products. |
| Nielsen Ch. 3 | The "Hessian technique" in one page, and momentum as its cheap relative. |
| Mitchell §4.8.2 | Line search and conjugate gradients as alternative minimization procedures. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - A Newton step without damping on a non-convex cost.
> - Applying BFGS when $\mathbf y^\top\mathbf s\le0$. Skip the update, or use a line search that guarantees the sign.
> - L-BFGS with a new mini-batch for each gradient. $\mathbf y$ then measures the change of the *data*, not the curvature. Use the same batch for both gradients.
> - Computing $\mathbf H^{-1}$. Always solve $\mathbf H\mathbf p=-\mathbf g$ instead.

Check yourself.

> [!CHECKPOINT]
>
> 1. $J=\frac12(10w_1^2+0.1w_2^2)$ at $(1,1)$. The Newton step? Best single gradient step length in each axis? *($-(1,1)$; $\alpha=0.1$ for the first, $10$ for the second.)*
> 2. $J=w_1^2-w_2^2$ at $(1,1)$. Where does Newton go? *(To $(0,0)$, the saddle.)*
> 3. Which $\alpha$ makes damping safe there? *(Eigenvalues are $2,-2$: any $\alpha\gt2$.)*
> 4. What does BFGS store that CG does not? *(An estimate of the whole inverse Hessian; CG keeps one previous direction.)*
> 5. Why does conjugate gradients need so few vectors? *(Conjugacy to the last direction and the recursion imply conjugacy to all earlier ones, on a quadratic.)*

---

## P8.6 — Batch Normalization and Meta-Algorithms

### Step 1 — Intuition

Imagine an orchestra in which each musician tunes to the neighbour, while the neighbour is tuning too. Everybody corrects, everybody makes the others wrong. That is a deep network in training: the gradient tells each layer how to change *if all other layers stand still*, and then all layers change at once.

One can tell the musicians to move very slowly. That is a small learning rate. Or one can give them a tuning fork: before each layer, the signal is brought back to a standard, mean 0 and variance 1. Now a layer may change without ruining the pitch of the next.

> [!INTUITION]
> P8.4 and P8.5 made the *walker* smarter. This module changes the *ground*. Batch normalization re-writes the network so that the same functions are reached over a smoother landscape. Polyak averaging, pretraining, curricula and skip connections share this spirit: **it is often easier to design a model that is easy to optimize than an algorithm that optimizes a hard one** (Goodfellow §8.7.5).

### Step 2 — Visual mental model

```text
  one layer,  Z is (units x examples)

           m examples ------>
    unit 1 | z z z z z z | --> mean, var over the ROW = BATCH NORM (one unit, many examples)
    unit 2 | z z z z z z |
    unit 3 | z z z z z z |
    unit 4 | z z z z z z |
             |
             +--> mean, var over the COLUMN = LAYER NORM (one example, many units)

   z  --normalize-->  z_norm  --scale gamma, shift beta-->  z_tilde  --> g(z_tilde)
      (mean 0, var 1)            (learned: any mean, any variance)
```

### Step 3 — Full development

#### Why layers disturb each other

Goodfellow's toy: a chain of linear units without bias, $\hat y=x\,w_1w_2\cdots w_L$. Suppose $\hat y$ should be a bit smaller. Gradient descent changes all weights together, $w_i\leftarrow w_i-\epsilon g_i$. First-order theory predicts a decrease of $\epsilon\,\mathbf g^\top\mathbf g$. What really happens is

$$
\hat y_{\rm new}=x(w_1-\epsilon g_1)(w_2-\epsilon g_2)\cdots(w_L-\epsilon g_L).
$$

Multiply it out. There are terms of every order up to $\epsilon^L$. One second-order term is $\epsilon^2g_1g_2\prod_{i=3}^{L}w_i$. If the remaining weights are above 1, this product is huge; below 1, it is nothing. No fixed $\epsilon$ is right: the effect of one layer's step depends on all other layers. Second-order methods capture one more order of $L$. We need another idea.

#### The algorithm

For one unit and a mini-batch $z^{(1)},\dots,z^{(m)}$ (Ng normalizes $z$, before the activation):

$$
\mu=\frac1m\sum_iz^{(i)},\qquad\sigma^2=\frac1m\sum_i\big(z^{(i)}-\mu\big)^2,
$$

$$
z^{(i)}_{\rm norm}=\frac{z^{(i)}-\mu}{\sqrt{\sigma^2+\varepsilon}},\qquad
\boxed{\;\tilde z^{(i)}=\gamma\,z^{(i)}_{\rm norm}+\beta\;}
$$

Then $a^{(i)}=g(\tilde z^{(i)})$. The shift $\beta$ and the scale $\gamma$, one pair per unit, are **parameters**: learned by gradient descent, Adam or whatever you use. (This $\beta$ has nothing to do with momentum.)

**Why add $\gamma$ and $\beta$ after removing mean and variance?** We do not always want mean 0 and variance 1. A sigmoid would then live in its linear part. With $\gamma=\sqrt{\sigma^2+\varepsilon}$ and $\beta=\mu$ the layer can undo the normalization completely, so *nothing is lost in expressive power*. But the dynamics are different. Before, the mean of a unit was the result of a complicated interplay of all lower layers. Now it is one number, $\beta$, that gradient descent sets directly.

**The bias disappears.** In $z=\mathbf w^\top\mathbf a+b$ the constant $b$ is subtracted again with $\mu$. Drop it; $\beta$ does its job. Parameters of a layer: $\mathbf W^{[l]},\boldsymbol\gamma^{[l]},\boldsymbol\beta^{[l]}$, the last two of shape $(n^{[l]},1)$.

**The essential detail**: we back-propagate *through* $\mu$ and $\sigma$. Earlier attempts normalized the statistics now and then, outside the gradient. Gradient descent then proposed to raise a mean, the normalization took it back, and so on forever. In BN the gradient *knows* that changing the mean or the scale of $z$ has no effect.

#### The backward pass

Let $\bar z=\partial J/\partial z$ and so on; drop the unit index. Outer steps first:

$$
\bar\gamma=\sum_i\bar{\tilde z}^{(i)}z^{(i)}_{\rm norm},\qquad\bar\beta=\sum_i\bar{\tilde z}^{(i)},\qquad\bar u^{(i)}=\gamma\,\bar{\tilde z}^{(i)},
$$

where $u=z_{\rm norm}$. Now $u^{(i)}=(z^{(i)}-\mu)/s$ with $s=\sqrt{\sigma^2+\varepsilon}$. A change of $z^{(j)}$ changes its own $u$, all of them through $\mu$, and all through $s$:

$$
\frac{\partial\mu}{\partial z^{(j)}}=\frac1m,\qquad
\frac{\partial s}{\partial z^{(j)}}=\frac1{2s}\cdot\frac{2(z^{(j)}-\mu)}m=\frac{u^{(j)}}m .
$$

(In $\partial\sigma^2/\partial z^{(j)}$ the part through $\mu$ vanishes, because $\sum_i(z^{(i)}-\mu)=0$.) Together

$$
\frac{\partial u^{(i)}}{\partial z^{(j)}}=\frac1s\Big(\mathbb 1[i=j]-\frac1m-\frac{u^{(i)}u^{(j)}}m\Big),
$$

and, summed over $i$,

$$
\boxed{\;\bar z^{(j)}=\frac1s\Big(\bar u^{(j)}-\frac1m\sum_i\bar u^{(i)}-u^{(j)}\,\frac1m\sum_iu^{(i)}\bar u^{(i)}\Big)\;}
$$

Read it geometrically. $\bar{\mathbf u}$ is projected: its component along $\mathbf 1$ (shift the whole batch) is removed, and its component along $\mathbf u$ (stretch the whole batch). *Nobody wastes effort on directions that the normalization would cancel anyway.*

> [!MATH]
> **By hand.** Batch $z=(1,3)$, $\varepsilon=0$. $\mu=2$, $\sigma=1$, $u=(-1,1)$. With $\gamma=2$, $\beta=5$: $\tilde z=(3,7)$. Add 10 to both inputs, or multiply both by 4: the output is again $(3,7)$. For any incoming error $\bar{\mathbf u}=(p,q)$: mean $\frac{p+q}2$, $\frac1m\sum u\bar u=\frac{q-p}2$, so $\bar z^{(1)}=p-\frac{p+q}2+\frac{q-p}2=0$. Two examples can only be shifted and stretched, and both are undone: no gradient at all. That is an extreme example of why **very small batches are bad for BN**.

#### Test time

One example has no batch. So during training keep running averages, per unit, over the mini-batches,

$$
\mu_{\rm run}\leftarrow\rho\,\mu_{\rm run}+(1-\rho)\,\mu^{\{t\}},\qquad\sigma^2_{\rm run}\leftarrow\rho\,\sigma^2_{\rm run}+(1-\rho)\,\sigma^{2\{t\}},
$$

and at test time compute $\tilde z=\gamma\frac{z-\mu_{\rm run}}{\sqrt{\sigma^2_{\rm run}+\varepsilon}}+\beta$. Now the output depends on this one input only. (PyTorch's `momentum=0.1` is our $1-\rho$, the weight of the *new* value.)

For a convolutional layer the same $\mu,\sigma$ are used at all positions of a feature map, so that the map keeps treating every place alike (Part 9).

#### Why does it work?

*First story: internal covariate shift* (Ioffe and Szegedy; Ng tells it well). Covariate shift: a cat detector trained on black cats fails on coloured cats, because the distribution of $\mathbf x$ has changed, though the rule "cat or not" has not. For the third layer the second layer's activations are the input $\mathbf x$, and their distribution shifts with every update of the first two layers. BN holds mean and variance still (at values set by $\beta,\gamma$), so later layers stand on firmer ground.

*Second story: a smoother landscape.* Santurkar et al. (2018) tested the first. They added random noise with *changing* mean and variance after the BN layers, and so put covariate shift back in. The networks trained almost as well. What BN changed measurably was the landscape: loss and gradient vary less along the step, so the gradient remains right over a longer distance and larger learning rates are possible. This agrees with Goodfellow's chain: BN removes much of the higher-order interaction between layers.

*Third: scale invariance.* Multiply the weights of a normalized unit by $c\gt0$: the output does not change, so $J(c\mathbf w)=J(\mathbf w)$. Differentiate with respect to $\mathbf w$:

$$
\nabla J(c\mathbf w)=\frac1c\nabla J(\mathbf w).
$$

Large weights receive small gradients. Only the *direction* of $\mathbf w$ matters, and it turns at the effective rate $\alpha/\lVert\mathbf w\rVert^2$. A step that was too large makes the weights longer, and the next steps are automatically smaller: a built-in brake. Consequence: **L2 on normalized weights is no longer a limit on complexity**. It shortens $\mathbf w$ and so *raises* the effective learning rate.

*And a side effect.* The statistics come from a random mini-batch, so each example receives a little noise from its neighbours: a slight regularization, weaker for large batches. Ng: do not use BN *as* a regularizer.

What we should tell a student honestly: *that* it works is beyond doubt; *why*, in the order of importance, is still debated. Nielsen has a beautiful page about such stories. Explanations like "dropout prevents co-adaptation" are heuristics. Use them as a spur to experiments, not as proofs. Santurkar's paper is what happens when somebody takes a story seriously enough to test it.

#### Layer norm and group norm

| | Statistics over | Depends on the batch? | Home |
|---|---|---|---|
| Batch norm | examples, per unit | **yes** | convolutional networks with batches of 32 or more |
| Layer norm | units, per example | no | transformers, recurrent networks (Part 10) |
| Group norm | groups of channels, per example | no | vision with tiny batches |

Layer norm needs no running averages and is the same function in training and test. It removes a different thing: the overall level of *one example*, not of one unit.

#### Coordinate descent

If you minimize over one variable (or block) at a time you surely reach a point where no single one can improve. Sparse coding (P5.7) is ideal: the cost is convex in the dictionary and convex in the codes, but not in both. Its failure: $f=(x_1-x_2)^2+\alpha(x_1^2+x_2^2)$ with small $\alpha$. The first term says "be equal", so moving one variable alone is nearly forbidden, and progress to the minimum at 0 is a crawl. Use it when the variables fall into groups that hardly interact.

#### Polyak averaging

Return the *average of the points visited*, not the last one:

$$
\hat{\mathbf w}^{(t)}=\frac1t\sum_{i\le t}\mathbf w^{(i)}\qquad\text{or, for non-convex costs,}\qquad\hat{\mathbf w}^{(t)}=\rho\,\hat{\mathbf w}^{(t-1)}+(1-\rho)\mathbf w^{(t)} .
$$

If the iterates jump from wall to wall across the valley, their average lies near the floor, though no iterate ever was there. For convex problems it has optimal convergence guarantees. For networks one uses the exponential average, since the distant past was in another valley. Block 10 showed it: at constant $\alpha=0.1$ the averaged weights had twenty times less excess cost.

#### Supervised pretraining

*Greedy supervised pretraining*: train a network with one hidden layer; keep that layer, put a new one on top, train; and so on; finally fine-tune all. Each sub-problem is shallow and hence easy, and gives good guidance to the lower layers. The idea returns in **transfer learning** (P8.9) and in **FitNets**: a wide shallow teacher is trained first; then a thin deep student gets, besides the labels, the task of predicting a *middle* layer of the teacher. The hint makes a net trainable that otherwise was not.

Greedy *unsupervised* pretraining started the deep learning revival in 2006. Bengio (§4.2) shows evidence that it acted both as a regularizer and as a help to optimize the lower layers. Part 11 is its home.

#### Continuation and curriculum learning

*Continuation*: build a sequence of costs $J^{(0)},J^{(1)},\dots,J^{(n)}=J$ of growing difficulty, solve the first, use the solution as the start for the next. Classically $J^{(i)}$ is a blurred $J$, $\mathbb E_{\mathbf w'\sim\mathcal N(\mathbf w,\sigma_i^2\mathbf I)}J(\mathbf w')$; blurring fills small dents. It can fail in three ways: too many stages are needed; the function does not become convex however strongly it is blurred; or the minimum of the blurred cost leads to a poor local minimum of the true one.

*Curriculum learning* is continuation on the data (Bengio §9). Start with easy examples and move the weights toward hard ones. Formally the training distribution changes from $P_0$ to $P_1=P$ in such a way that entropy grows and no example loses weight. Teachers have always done so. A finding of Zaremba and Sutskever is worth remembering for human teaching too: a *stochastic* curriculum, which always mixes easy and hard examples and only raises the share of the hard ones, beat a strict order.

#### Design models that are easy to optimize

Most progress since 1980 came not from better optimizers but from friendlier models: ReLU instead of sigmoid, linear paths through LSTMs, skip connections that shorten the path from the loss to the first layer, auxiliary outputs attached to middle layers. Momentum of the 1980s still trains today's networks. Keep that in mind before you invent an optimizer.

### Step 4 — Algorithmic recipe

1. Place BN between $\mathbf Z$ and $g$ in each hidden layer; set `bias=False`; start $\gamma=1$, $\beta=0$.
2. Mini-batch of at least 32. Smaller: use layer or group norm.
3. Raise the learning rate; try 3 to 10 times the old value.
4. `net.train()` for training, `net.eval()` for anything else.
5. Keep an exponential average of the weights ($\rho\approx0.999$) and evaluate both versions.

```python
# Block 13 — Batch norm: forward, backward, gradient check, and the test-time average
import numpy as np
rng = np.random.default_rng(0)
eps = 1e-5

def bn_forward(Z, gamma, beta):                 # Z is (n_units, m): statistics along axis 1
    mu = Z.mean(1, keepdims=True); var = Z.var(1, keepdims=True)
    Zn = (Z - mu) / np.sqrt(var + eps)
    return gamma * Zn + beta, (Z, Zn, mu, var, gamma)

def bn_backward(dZt, cache):
    Z, Zn, mu, var, gamma = cache
    m = Z.shape[1]
    dgamma = (dZt * Zn).sum(1, keepdims=True)
    dbeta = dZt.sum(1, keepdims=True)
    dZn = dZt * gamma
    dZ = (dZn - dZn.mean(1, keepdims=True)           # shift direction removed
          - Zn * (dZn * Zn).mean(1, keepdims=True)) / np.sqrt(var + eps)   # scale direction
    return dZ, dgamma, dbeta

Z = 3 * rng.standard_normal((4, 6)) + 7
gamma, beta = rng.random((4, 1)) + .5, rng.random((4, 1))
R = rng.standard_normal(Z.shape)                     # loss = sum(R * output)
out, cache = bn_forward(Z, gamma, beta)
g = dict(zip(("Z", "gamma", "beta"), bn_backward(R, cache)))
P = {"Z": Z, "gamma": gamma, "beta": beta}
for k in P:
    num = np.zeros_like(P[k])
    for i in np.ndindex(num.shape):
        v = []
        for e in (1e-5, -1e-5):
            q = {a: b.copy() for a, b in P.items()}; q[k][i] += e
            v.append((R * bn_forward(q["Z"], q["gamma"], q["beta"])[0]).sum())
        num[i] = (v[0] - v[1]) / 2e-5
    rel = np.linalg.norm(num - g[k]) / (np.linalg.norm(num) + np.linalg.norm(g[k]))
    print(f"d{k:<6} relative error {rel:.1e}")
print("sum of dZ over the batch:", np.abs(g["Z"].sum(1)).max().round(12),
      "  output mean - beta:", np.abs(out.mean(1) - beta[:, 0]).max().round(12))
b2 = bn_forward(Z + 100, gamma, beta)[0]             # a bias before BN is erased
print("adding 100 to every z changes the output by", np.abs(b2 - out).max().round(10))

run_mu = run_var = 0.0; mom = 0.9                    # running statistics for one unit
for t in range(1, 101):
    z = 2 * rng.standard_normal(64) + 5              # the unit's z has mean 5, variance 4
    run_mu = mom * run_mu + (1 - mom) * z.mean()
    run_var = mom * run_var + (1 - mom) * z.var()
    if t in (1, 10, 100):
        print(f"after {t:>3} batches: running mean {run_mu:.3f}, variance {run_var:.3f}")
print(f"test example z = 9 becomes {(9 - run_mu) / np.sqrt(run_var + eps):.3f} (ideal 2)")
```

```text
dZ      relative error 7.4e-11
dgamma  relative error 2.7e-11
dbeta   relative error 1.1e-11
sum of dZ over the batch: 0.0   output mean - beta: 0.0
adding 100 to every z changes the output by 0.0
after   1 batches: running mean 0.514, variance 0.398
after  10 batches: running mean 3.228, variance 2.557
after 100 batches: running mean 5.069, variance 3.837
test example z = 9 becomes 2.007 (ideal 2)
```

The compact backward formula passes the check to $10^{-11}$. The gradient over a batch sums to zero, as the projection says. Adding 100 to all $z$ changes nothing: here you see why the bias is useless. After one batch the running mean is $0.514$ instead of 5, for the same reason as in P8.4: a start at zero without bias correction. **Ten test batches after ten training steps give nonsense.** PyTorch starts the running variance at 1 and has the same trap.

What does BN buy? Eight hidden layers of 50 ReLUs, six epochs, four learning rates, three scales of the He start:

```python
# Block 14 — What batch norm buys: a wide range of learning rates and initial scales
import torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor((X - X.mean()) / X.std(), dtype=torch.float32); y = torch.tensor(y)
p = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
tr, te = p[:1200], p[1200:]

def run(norm, lr, scale, batch=64, epochs=6):
    torch.manual_seed(0)
    layers, n = [], 64
    for _ in range(8):                               # eight hidden layers of 50 ReLUs
        lin = nn.Linear(n, 50, bias=norm is None)    # BN makes the bias redundant
        nn.init.normal_(lin.weight, 0, scale * (2 / n)**.5)
        layers += [lin] + ([norm(50)] if norm else []) + [nn.ReLU()]; n = 50
    net = nn.Sequential(*layers, nn.Linear(50, 10))
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    for _ in range(epochs):
        q = tr[torch.randperm(len(tr))]
        for k in range(0, len(q) - batch + 1, batch):
            J = F.cross_entropy(net(X[q[k:k+batch]]), y[q[k:k+batch]])
            opt.zero_grad(); J.backward(); opt.step()
    net.eval()                                      # running averages, not batch statistics
    return (net(X[te]).argmax(1) == y[te]).float().mean().item()

rates = (.001, .01, .1, 1.)
print(f"{'network':<12}{'init x':>7}" + "".join(f"{'lr '+str(r):>10}" for r in rates))
for name, norm in (("plain", None), ("batch norm", nn.BatchNorm1d),
                   ("layer norm", nn.LayerNorm)):
    for scale in (.3, 1, 3):
        accs = [run(norm, r, scale) for r in rates]
        print(f"{name:<12}{scale:>7}" + "".join(f"{a:>10.3f}" for a in accs))
```

```text
network      init x  lr 0.001   lr 0.01    lr 0.1    lr 1.0
plain           0.3     0.104     0.104     0.099     0.099
plain             1     0.142     0.430     0.516     0.089
plain             3     0.089     0.089     0.089     0.089
batch norm      0.3     0.283     0.874     0.956     0.945
batch norm        1     0.101     0.377     0.915     0.956
batch norm        3     0.089     0.152     0.657     0.918
layer norm      0.3     0.377     0.908     0.464     0.099
layer norm        1     0.104     0.499     0.911     0.201
layer norm        3     0.099     0.144     0.628     0.673
```

The plain network learns only for the right start *and* a middle learning rate, and then poorly (0.52 after six epochs). With BN it reaches above 0.9 from every one of the three starts, for a suitable rate, and even $\alpha=1$ works. That is the practical meaning of a smooth landscape: **a wide target for your hyperparameters**.

You can also see the scale invariance. With BN, weights three times larger behave like a learning rate nine times smaller: compare $(\times3,\ \alpha=1)$ with $(\times1,\ \alpha=0.1)$: $0.918$ and $0.915$. The relation is not exact, because the last layer is not normalized. Layer norm helps almost as much at moderate rates and is more fragile at $\alpha=1$ in this experiment.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Ng C2 W3 | The algorithm in four lines, the vanishing bias, test-time averages, the black and coloured cats. |
| Goodfellow §8.7.1 | The product chain: the best theoretical motivation; back-propagating through the statistics. |
| Santurkar et al. 2018 | The experiment against covariate shift; smoothness. |
| Goodfellow §8.7.2–8.7.6 | Coordinate descent, Polyak, supervised pretraining, easy-to-optimize models, continuation. |
| Bengio FTML §9 | Curriculum as a continuation method, formally. |
| Nielsen Ch. 3 | "On stories in neural networks": how to live with heuristics. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Forgetting `eval()`. Predictions then depend on which other examples are in the batch.
> - Batch of size 1 with BN on dense layers: $z-\mu=0$, all inputs give the same output.
> - Test data with another distribution than training: running statistics are wrong. Re-estimate them on new, unlabeled data.
> - Fine-tuning with tiny batches: freeze the BN statistics.
> - Trusting L2 to limit normalized weights.

Check yourself.

> [!CHECKPOINT]
>
> 1. A layer has 100 inputs and 50 units with BN. How many trainable parameters? *($5000+50+50=5100$. No bias. The 100 running statistics are stored, not trained.)*
> 2. $z=(0,4,8)$. Normalized values? *($\mu=4$, $\sigma^2=32/3$, $\sigma=3.27$: $(-1.22,0,1.22)$.)*
> 3. Which axis does `mean` take for BN and for LN with Ng's shape $(n,m)$? *(BN: axis 1; LN: axis 0.)*
> 4. Why does BN allow larger learning rates? *(Smoother cost; interactions between layers are reduced; and an over-large step lengthens $\mathbf w$, which lowers the effective rate.)*

---

## P8.7 — Hyperparameter Tuning and Debugging

### Step 1 — Intuition

You have a machine with thirty knobs and one gauge, and each reading of the gauge takes a day. Two people help you. One turns knobs at random and believes what the gauge says. The other first asks whether the gauge is connected.

Be the second one, then the first.

> [!INTUITION]
> **A bug in a learning system does not crash. It learns a little worse.** The other layers adapt and hide it. A network with a wrong bias gradient still reaches 90%. This makes debugging the hardest craft in our field, and gives the first rule: *know what number you expect before you look.*

### Step 2 — Visual mental model

```text
 grid search, 9 runs                     random search, 9 runs

 eps |  o     o     o                    eps |    o        o
     |                                       |  o      o
     |  o     o     o                        |      o        o
     |                                       |   o     o
     |  o     o     o                        |          o
     +-----------------  alpha               +-----------------  alpha
     only 3 different alphas                 9 different alphas

 but alpha matters a thousand times more than eps
```

### Step 3 — Full development

#### Three sets with three jobs

- **Training set**: fits the parameters.
- **Dev set** (validation): chooses hyperparameters, architecture and stopping time.
- **Test set**: used once, at the end, to report an honest number.

| Amount of data | Split |
|---|---|
| 100 to 10 000 examples | 60/20/20 (or 70/30 without test) |
| 1 000 000 | 98/1/1 |
| far more | 99.5/0.25/0.25 or less |

The size of dev and test follows from the question they must answer, not from a percentage (P8.8). Dev and test must come from the **same distribution**. If you do not need an unbiased estimate, you may work without a test set; then do not call the dev set "test".

Mitchell's version for little data: $k$-fold cross-validation finds a good number of iterations in each fold; train on everything for the average number (P1.11).

#### Which knobs matter

Ng's ranking: **first** the learning rate $\alpha$. **Second** momentum $\beta$, number of hidden units, mini-batch size. **Third** number of layers and learning rate decay. **Hardly ever** Adam's $\beta_1,\beta_2,\varepsilon$.

If you have time to tune only one, tune the learning rate. It controls the *effective* capacity in a complicated way: too small is slow and can get stuck at a high training error; too large, and the training error explodes. For a quadratic the best rate lies a factor of two below the explosion.

Most other knobs move capacity in one known direction (Goodfellow, Table 11.1):

| Knob | Capacity grows when it is… | Why | Caveat |
|---|---|---|---|
| hidden units | increased | more functions | time, memory |
| learning rate | set *right* | otherwise optimization fails | both extremes harm |
| convolution kernel width | increased | more parameters | output shrinks unless padded |
| zero padding | increased | keeps representation size | time, memory |
| weight decay $\lambda$ | decreased | weights may grow | |
| dropout rate | decreased | units can conspire | |

The generalization error over such a knob is a U-curve: underfitting on one side, overfitting on the other (P1.3).

#### Random, not grid

A grid over $n$ hyperparameters with $k$ values each costs $k^n$ runs, and examines only $k$ values of each. If only one of them matters, all other runs are repetitions. Random search with the same number of runs $N$ tries $N$ *different* values of every hyperparameter (Bergstra and Bengio). You do not have to know which one matters.

How many random runs are enough? If the best 5% of the space is good enough for you, each run misses it with probability 0.95. After $N$ runs you hit it at least once with probability $1-0.95^N$, and $N=59$ gives 95%. *In any number of dimensions.*

Then go **from coarse to fine**: zoom into the region around the best points and sample more densely.

#### The right scale

For the number of layers (2 to 4) or units (50 to 100) uniform sampling is fine. For $\alpha$ between $0.0001$ and $1$ it is not: 90% of uniform samples lie between $0.1$ and $1$. What matters for a learning rate is its *ratio*. Sample the exponent:

$$
r\sim U(-4,0),\qquad\alpha=10^r .
$$

In general, for a range $[10^a,10^b]$: $r\sim U(a,b)$.

For $\beta$ between $0.9$ and $0.999$ sample $1-\beta$ on the log scale:

$$
r\sim U(-3,-1),\qquad\beta=1-10^r .
$$

The reason: the memory is $1/(1-\beta)$. From $0.9$ to $0.9005$ nothing changes (10 steps against 10.05). From $0.999$ to $0.9995$ the memory doubles, from 1000 to 2000 steps. Near 1 you need a fine sampling.

#### Pandas and caviar

*Panda*: you have one model and little compute. You watch it daily, turn $\alpha$ a little up, then down, go back to yesterday's copy. *Caviar*: you start many models in parallel and take the best curve. The amount of compute decides. And settings get stale: re-test your knobs every few months, when data and machines have changed.

**Model-based search** treats "hyperparameters to dev error" as an unknown function and fits it, usually with a Gaussian process (P3.7) that gives a mean and an uncertainty. The next trial goes where the predicted improvement is best, a trade between using what is known and exploring. It can beat random search, and it can also fail badly; Goodfellow could not recommend it as an established tool. One clear weakness: a random search can abandon a hopeless run early, as a human does.

#### Is the gradient right?

A two-sided difference:

$$
\frac{J(\theta+\varepsilon)-J(\theta-\varepsilon)}{2\varepsilon}=J'(\theta)+O(\varepsilon^2),\qquad\text{one-sided: }O(\varepsilon).
$$

*Example (Ng).* $J=\theta^3$ at $\theta=1$, $\varepsilon=0.01$: two-sided $3.0001$, one-sided $3.0301$. True: 3.

Put all parameters into one vector $\boldsymbol\theta$. For each $i$ compute $d_i^{\rm approx}$, then compare

$$
\boxed{\;\text{diff}=\frac{\lVert\mathbf d^{\rm approx}-\mathbf d\rVert_2}{\lVert\mathbf d^{\rm approx}\rVert_2+\lVert\mathbf d\rVert_2}\;}
$$

With $\varepsilon=10^{-7}$: about $10^{-7}$ or less is great; $10^{-5}$, look closer; $10^{-3}$, worry.

The rules of use:

- Only for debugging, never in training: it costs $2P$ forward passes.
- When it fails, look at *which* components differ. All in $\mathrm d\mathbf b^{[3]}$? Then you know the line.
- Include the regularization term.
- **It does not work with dropout**: every evaluation draws another mask, so $J$ is a different function each time. Set `keep_prob = 1`, or fix the masks.
- Check at the random start *and* after some training; some errors appear only when weights are not near 0.

Two refinements (Goodfellow §11.5). For vector functions test a *random projection* $\mathbf u^\top g(\mathbf v x)$ instead of each entry. And if your code accepts complex numbers, use $f'(x)\approx\mathrm{Im}\,f(x+i\varepsilon)/\varepsilon$: nothing is subtracted, so nothing cancels, and $\varepsilon=10^{-150}$ is possible.

#### Goodfellow's debugging list

*Why is it hard?* We do not know what the right behaviour would be; and the parts of the model adapt to each other. His example: a bias update without the gradient, $\mathbf b\leftarrow\mathbf b-\alpha$. The biases drift to minus infinity; the weights compensate; the output does not look absurd.

1. **Look at the model at work.** Look at detections on pictures, listen to generated speech. A bug in the *evaluation* can make a bad system look good, and is the most expensive of all.
2. **Look at the worst mistakes.** Sort the errors by confidence. In the Street View project the crops cut off digits; this appeared at the top of the list. Widening the crop raised the coverage by ten points.
3. **Reason from train and test error.** Train low, test high: overfitting, *or* the test pipeline differs, *or* the model was not saved and loaded properly. Both high: underfitting or a bug. Next test:
4. **Fit a tiny data set.** One example, or ten. Even a small network must memorize them. If it cannot, it is a bug, not capacity.
5. **Compare back-propagated with numerical derivatives.**
6. **Look at histograms** of activations and gradients. How many ReLUs are always off? Are tanh units saturated? Compare the size of the update with the size of the weights: about 1% per mini-batch is healthy, not 50% and not 0.001%. (Rare features are an exception.)
7. **Test guarantees.** Does the cost fall in each step for an algorithm that promises it? Is the gradient zero at claimed convergence? Allow for rounding.

#### Nielsen's rule: speed up your feedback

A new problem, and nothing learns. Nielsen's advice: *strip it down*. Only zeros and ones instead of ten digits: five times fewer data and an easier question. The smallest network that may work. Check accuracy after every 1000 examples, not after each epoch. 100 validation images are enough to see a signal. Then you try dozens of settings in the time of one. First get *any* signal above chance, then improve: learning rate, then regularization ($\lambda=1.0$ to begin, then by factors of 10), then layers.

The choice of mini-batch size is almost independent of the others: tune it once, plotting dev accuracy against *real elapsed time*, not epochs.

#### A default first system

| Data | First model |
|---|---|
| fixed-size vectors | dense network with ReLU; also boosted trees (P4.6) |
| images | convolutional network (Part 9) |
| sequences | gated recurrent network or transformer (Part 10) |

Optimizer: Adam, or momentum with decay. Batch norm if the training gives trouble. Early stopping almost always; dropout as a simple next step. If a similar problem has been solved, **copy that model first**, perhaps with its weights.

### Step 4 — Algorithmic recipe

1. Expect a number: a $K$-class softmax with small weights starts at cost $\ln K$.
2. Overfit ten examples. Run the gradient check on any hand-written gradient.
3. Search $\alpha$ on a log scale, alone.
4. Random search over 2 to 5 knobs with sensible scales, 20 to 60 runs; zoom in.
5. Retrain the best with several seeds. Evaluate once on test.

```python
# Block 15 — Gradient checking: catch planted bugs, and see why dropout must be off
import numpy as np
rng = np.random.default_rng(0)
X = rng.standard_normal((4, 30)); Y = (X[0] * X[1] > 0).astype(float)[None]
shapes = [(5, 4), (5, 1), (3, 5), (3, 1), (1, 3), (1, 1)]
theta = np.concatenate([rng.standard_normal(s).ravel() * .7 for s in shapes])
lam, m = 0.5, X.shape[1]

def unpack(t):
    out, k = [], 0
    for s in shapes: out.append(t[k:k+s[0]*s[1]].reshape(s)); k += s[0]*s[1]
    return out
def cost_grad(t, bug=None, r=None):
    W1, b1, W2, b2, W3, b3 = unpack(t)
    A1 = np.tanh(W1 @ X + b1)
    if r is not None: A1 = A1 * (r.random(A1.shape) < .8) / .8
    A2 = np.tanh(W2 @ A1 + b2); A3 = 1 / (1 + np.exp(-(W3 @ A2 + b3)))
    J = -np.mean(Y * np.log(A3) + (1 - Y) * np.log(1 - A3))
    J += lam / (2 * m) * sum((W**2).sum() for W in (W1, W2, W3))
    d3 = (A3 - Y) / m
    d2 = (W3.T @ d3) * (1 if bug == "forgot g'" else 1 - A2**2)
    d1 = (W2.T @ d2) * (1 - A1**2)
    reg = 0 if bug == "forgot L2 in dW" else lam / m
    db = d1.sum(1, keepdims=True) * (0.5 if bug == "wrong db1" else 1)
    G = [d1 @ X.T + reg*W1, db, d2 @ A1.T + reg*W2, d2.sum(1, keepdims=True),
         d3 @ A2.T + reg*W3, d3.sum(1, keepdims=True)]
    return J, np.concatenate([g.ravel() for g in G])
def check(eps=1e-7, one_sided=False, **kw):
    g = cost_grad(theta, **kw)[1]; num = np.zeros_like(g)
    for i in range(len(g)):
        e = np.zeros_like(theta); e[i] = eps
        lo = cost_grad(theta if one_sided else theta - e, **kw)[0]
        num[i] = (cost_grad(theta + e, **kw)[0] - lo) / (eps if one_sided else 2 * eps)
    rel = np.linalg.norm(num - g) / (np.linalg.norm(num) + np.linalg.norm(g))
    names = np.repeat(["W1", "b1", "W2", "b2", "W3", "b3"], [a*b for a, b in shapes])
    bad = abs(num - g) > 1e-4 * abs(num).max()
    return f"{rel:.1e}   suspects: {', '.join(dict.fromkeys(names[bad])) or 'none'}"
print(f"{'correct backprop':<24}", check())
for bug in ("forgot L2 in dW", "wrong db1", "forgot g'"):
    print(f"{bug:<24}", check(bug=bug))
print(f"{'dropout left on':<24}", check(r=np.random.default_rng(1)))
print("\nstep size eps      centred     one-sided")
for e in (1e-1, 1e-3, 1e-5, 1e-7, 1e-10, 1e-13):
    print(f"{e:>10.0e}{check(e).split()[0]:>15}{check(e, True).split()[0]:>14}")
```

```text
correct backprop         8.4e-09   suspects: none
forgot L2 in dW          1.1e-01   suspects: W1, W2, W3
wrong db1                3.8e-02   suspects: b1
forgot g'                8.3e-02   suspects: W1, b1, W2, b2
dropout left on          1.0e+00   suspects: W1, b1, W2, b2, W3, b3

step size eps      centred     one-sided
     1e-01        1.7e-03       3.7e-02
     1e-03        1.7e-07       3.7e-04
     1e-05        7.3e-11       3.7e-06
     1e-07        8.4e-09       4.9e-08
     1e-10        7.7e-06       1.7e-05
     1e-13        8.5e-03       1.9e-02
```

The check finds each planted bug *and says where*. A missing L2 term shows up in the weights and not in the biases. A missing $g'$ in layer 2 spoils layers 2 and 1, but not layer 3: errors travel backward. So **the highest wrong layer contains the bug**. With dropout left on, everything looks wrong although the code is right.

The table of step sizes shows two enemies. For large $\varepsilon$ the Taylor error: falls by $10^4$ when $\varepsilon$ falls by 100 for the centred formula, by 100 for the one-sided. For tiny $\varepsilon$ the rounding: about $10^{-16}/\varepsilon$, growing again. The best is near $10^{-5}$; Ng's $10^{-7}$ is still fine.

```python
# Block 16 — Random against grid search, and sampling on the right scale
import numpy as np
rng = np.random.default_rng(0)

def best(scheme, side, trials=4000, dims=2):         # only u1 matters much
    c = rng.random((trials, 1, dims)); k = side**dims
    if scheme == "grid":
        ax = (np.arange(side) + .5) / side
        U = np.stack(np.meshgrid(*[ax] * dims), -1).reshape(1, k, dims)
    else:
        U = rng.random((trials, k, dims))
    w = np.array([40.] + [.2] * (dims - 1))
    return (np.exp(-(w * (U - c)**2).sum(-1))).max(1).mean()
print("mean best score found (1 = optimum); one hyperparameter matters")
for dims, sides in ((2, (3, 5)), (3, (3, 4))):
    for s in sides:
        a, b = best("grid", s, dims=dims), best("random", s, dims=dims)
        print(f"  {dims} hyperparameters, {s**dims:>3} runs: grid {a:.3f}   random {b:.3f}")

u = rng.random(100_000)
bins = np.array([1e-4, 1e-3, 1e-2, 1e-1, 1])
share = lambda a: (np.histogram(a, bins)[0] / len(a)).round(3)
print("share of samples per decade 1e-4..1e-3..1e-2..1e-1..1")
print("  alpha uniform in [0.0001, 1]:", share(1e-4 + u * (1 - 1e-4)))
print("  alpha = 10^r, r ~ U(-4, 0)  :", share(10**(-4 * u)))
print("\nbeta    memory 1/(1-beta)")
for b in (.9, .9005, .999, .9995): print(f"{b:<8}{1/(1-b):>8.1f}")
r = -1 - 2 * rng.random(100_000); beta = 1 - 10**r
print("beta = 1 - 10^r, r ~ U(-3,-1): median", np.median(beta).round(4),
      " share above 0.99:", np.mean(beta > .99).round(3))
n = int(np.ceil(np.log(.05) / np.log(.95)))
print("runs for a 95% chance of one in the best 5%:", n)
```

```text
mean best score found (1 = optimum); one hyperparameter matters
  2 hyperparameters,   9 runs: grid 0.726   random 0.820
  2 hyperparameters,  25 runs: grid 0.881   random 0.948
  3 hyperparameters,  27 runs: grid 0.720   random 0.931
  3 hyperparameters,  64 runs: grid 0.827   random 0.966
share of samples per decade 1e-4..1e-3..1e-2..1e-1..1
  alpha uniform in [0.0001, 1]: [0.001 0.009 0.089 0.901]
  alpha = 10^r, r ~ U(-4, 0)  : [0.25  0.252 0.249 0.249]

beta    memory 1/(1-beta)
0.9         10.0
0.9005      10.1
0.999     1000.0
0.9995    2000.0
beta = 1 - 10^r, r ~ U(-3,-1): median 0.99  share above 0.99: 0.5
runs for a 95% chance of one in the best 5%: 59
```

With three hyperparameters, of which one matters, 27 grid runs reach $0.72$ and 27 random runs $0.93$. Even 64 grid runs lose against 27 random ones. (If you *know* the one that matters, a grid on that one alone would be best of all. You usually do not know.) The histogram confirms the 90%.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Ng C2 W1, W3 | Splits for big data, gradient checking as practice, scales, pandas and caviar. |
| Goodfellow Ch. 11 | The complete methodology: goals, baselines, more data or not, tuning, debugging. |
| Nielsen Ch. 3 | How to get the first signal when nothing works; thresholds; early stopping while exploring. |
| Bergstra and Bengio 2012 | Random against grid. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Tuning on the test set. After ten looks it is a dev set, and you have no test set.
> - The best value lies at the edge of your range. Extend the range.
> - Changing three things at once. If it improves, you do not know why.
> - Reporting the best seed.
> - Ignoring failed runs. They tell where the cliff is.

Check yourself.

> [!CHECKPOINT]
>
> 1. Sample the number of units between 10 and 1000 sensibly. *($10^r$ with $r\sim U(1,3)$, rounded.)*
> 2. A 10-class network starts with cost 6.9. What does it tell you? *($\ln10=2.30$; here the start is confident and wrong: weights too large.)*
> 3. $J=\theta^2$ at 3 with $\varepsilon=0.1$: two-sided and one-sided? *(6 exactly, since the third derivative is zero; 6.1.)*
> 4. Training error 30% on ten examples. More data? *(No. It cannot even memorize ten: a bug, or a broken learning rate.)*

---

## P8.8 — Machine Learning Strategy

### Step 1 — Intuition

Your cat detector is 90% accurate. That is not enough. Ideas are cheap: more data, more varied data, train longer, Adam instead of SGD, a bigger network, a smaller network, dropout, L2, another architecture. Each idea costs weeks. Some teams have spent six months collecting data that could not have helped, and a page of arithmetic on the first day would have shown it.

This module is that page of arithmetic. It is Andrew Ng's Course 3 almost complete, together with Goodfellow's Chapter 11, and it has very few formulas. It is nevertheless the module that will save you the most time.

> [!INTUITION]
> **A doctor does not prescribe all medicines at once.** First the temperature, then the blood test, then *one* treatment, aimed at the finding. In our field the temperature is called training error, the blood test is called dev error, and most of the art is subtracting numbers in the right order.

### Step 2 — Visual mental model

![Andrew Ng Error Decomposition: Avoidable Bias, Variance, and Data Mismatch](figures/fig20_ml_strategy_bias_variance.png)

Each bar is one dev error, cut into its causes. In the figure the best possible error (Bayes) is about 1%. Systems A, B and C all have a dev error between 10% and 11%. **From the outside they are indistinguishable.** A needs a bigger model, B needs more data or regularization, C needs different data. The medicine for A does nothing for C.

The numbers come from a chain of measurements, and each gap between neighbours has one name and one set of tools:

```mermaid
%%{init: {"flowchart": {"rankSpacing": 22, "nodeSpacing": 30, "wrappingWidth": 300}}}%%
flowchart TD
    H["<b>Human-level error</b>,<br/>stand-in for Bayes error"] --> G1["Is <b>training</b> error<br/>much higher?"]
    G1 -- "yes" --> A1["<b>AVOIDABLE BIAS</b><br/>Bigger network, train longer,<br/>better optimizer, batch norm,<br/>other architecture,<br/>less regularization"]
    G1 -- "no" --> G2["Is <b>train-dev</b> error<br/>much higher?"]
    G2 -- "yes" --> A2["<b>VARIANCE</b><br/>More data like the training<br/>data, augmentation, L2,<br/>dropout, early stopping"]
    G2 -- "no" --> G3["Is <b>dev</b> error<br/>much higher?"]
    G3 -- "yes" --> A3["<b>DATA MISMATCH</b><br/>Error analysis: how does<br/>dev differ? Collect data like<br/>dev, or synthesize with care"]
    G3 -- "no" --> G4["Is <b>test</b> error<br/>much higher?"]
    G4 -- "yes" --> A4["<b>DEV OVERFIT</b><br/>Get a bigger, fresh dev set;<br/>choose among fewer models"]
    G4 -- "no" --> G5["Does it work<br/>in <b>real use</b>?"]
    G5 -- "no" --> A5["<b>WRONG TARGET</b><br/>Change the dev and test<br/>set, or the metric"]
    G5 -- "yes" --> Z["Ship it, monitor it,<br/>start the next iteration"]

    classDef start fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef q fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef act fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef good fill:#dcfce7,stroke:#15803d,color:#0f172a
    class H start
    class G1,G2,G3,G4,G5 q
    class A1,A2,A3,A4,A5 act
    class Z good
```

Every orange box leads back to the first question; I left these arrows out to keep the picture readable. After every repair *measure all numbers again*: curing bias often uncovers variance.

### Step 3 — Full development

#### Orthogonalization: one knob, one effect

An old television had a knob for height, one for width, one for the tilt. Imagine a single knob that changes $0.1\times$ height $+\,0.3\times$ width $-\,1.7\times$ tilt. Nobody could tune the picture. A car has a wheel for direction and pedals for speed, not two levers that each mix both.

For supervised learning four things must hold, in this order, and each should have its own knobs:

| # | The system must… | If it does not |
|---|---|---|
| 1 | fit the **training** set well on the cost (near human level, in many applications) | bigger network, Adam, train longer |
| 2 | fit the **dev** set well | regularization, more training data |
| 3 | fit the **test** set well | a bigger dev set |
| 4 | perform well in the **real world** | change the dev set or the cost |

That is why Ng dislikes early stopping: it turns knobs 1 and 2 at the same time (P8.2).

#### One number to decide

A team without a single number discusses; a team with one iterates.

**Precision and recall.** Of the pictures called "cat", how many are cats (precision)? Of the cats, how many were found (recall)? Classifier A has 95% and 90%, classifier B 98% and 85%. Which is better? Combine them by the harmonic mean:

$$
F_1=\frac{2}{\frac1P+\frac1R}=\frac{2PR}{P+R}.
$$

A: $92.4\%$. B: $91.0\%$. Choose A. Why not the ordinary mean? A classifier that says "cat" to everything has recall 100% and, say, precision 2%. Mean: 51%. $F_1$: 3.9%. The harmonic mean is ruled by the *smaller* number, as it should be.

**Many regions.** Errors in the US, China, India and elsewhere for six algorithms:

| Algorithm | US | China | India | Other | Average |
|---|---|---|---|---|---|
| A | 3% | 7% | 5% | 9% | 6% |
| B | 5% | 6% | 5% | 10% | 6.5% |
| **C** | 2% | 3% | 4% | 5% | **3.5%** |
| D | 5% | 8% | 7% | 2% | 5.5% |
| E | 4% | 5% | 2% | 4% | 3.75% |
| F | 7% | 11% | 8% | 12% | 9.5% |

**Satisficing and optimizing.** Accuracy *and* speed? Do not invent $\text{accuracy}-0.5\cdot\text{time}$. Say: *maximize accuracy subject to running time below 100 ms*. A (90%, 80 ms), B (92%, 95 ms), C (95%, 1500 ms): choose B. With $N$ wishes: **one** is optimized, the other $N-1$ must only be good enough. For a wake word such as "Hey device": maximize the chance of waking up when called, subject to at most one false alarm in 24 hours.

**Coverage** (Goodfellow §11.1). Let the system refuse when it is unsure. Street View had to match human accuracy of 98% on house numbers. It could always do so by refusing hard pictures; so accuracy was fixed at 98%, and *coverage*, the share of answered pictures, became the number to optimize.

#### The dev set is the target

> [!KEY]
> Dev set plus metric define where the team is aiming. Choose dev and test sets to reflect the data you *expect to get in the future and consider important to do well on*, and take both from the **same distribution**.

Two stories. Ng's cat app has data from eight regions. Four for dev, four for test? Then the team spends months aiming at one target and is tested on another. Shuffle all eight, then split. And a real team optimized for three months on loan applications from middle-income zip codes, and then wanted to use the system in low-income ones. Three months lost.

**How large?** The dev set must be large enough to *see the differences that matter to you*. Let two models have error near 2%. On $n$ independent examples each measured error has standard deviation $\sqrt{0.02\cdot0.98/n}$. To see 2.0% against 1.9% at two standard deviations of the difference you need

$$
n\ge\frac{4\cdot2\cdot0.02\cdot0.98}{0.001^2}\approx157\,000 .
$$

(On the *same* examples, comparing pairwise, fewer suffice: P1.11.) With 1000 examples you can only see differences of about a percent. Test set: large enough for confidence in the final number, often 10 000 or 100 000, not 30% of a hundred million.

**When to change it?** Algorithm A has 3% error, B has 5%. But A lets pornographic pictures through. The users and you prefer B, the metric prefers A. *Then the metric is wrong.* Place the target anew, for example by weights:

$$
\text{Error}=\frac1{\sum_iw^{(i)}}\sum_iw^{(i)}\,\mathbb 1\big[\hat y^{(i)}\neq y^{(i)}\big],\qquad w^{(i)}=\begin{cases}1&\text{harmless}\\10&\text{offensive.}\end{cases}
$$

Placing the target and hitting it are two separate tasks. Or: the dev set has beautiful pictures from the web, while the users send blurred ones. Then change the dev and test set.

A quick, imperfect metric *today* beats a perfect one in a month. You may change it. Working for months without one is the real mistake.

#### Human level and avoidable bias

Why does everyone compare with humans? (1) As long as people are better, you can get labels from them, learn from their insight into single errors, and analyse bias and variance. (2) For many tasks of perception human error is close to **Bayes error**, the lowest error that any function of $\mathbf x$ can reach (P1.10). Above human level progress slows down, because little is left and these tools fail.

The same training 8% and dev 10% mean different things:

| | Cats, clear pictures | Cats, blurred pictures |
|---|---|---|
| human error (≈ Bayes) | 1% | 7.5% |
| training error | 8% | 8% |
| dev error | 10% | 10% |
| **avoidable bias** | **7%** | 0.5% |
| **variance** | 2% | **2%** |
| work on | bias | variance |

$$
\boxed{
\begin{aligned}
\text{avoidable bias}&=\text{training error}-\text{Bayes error (estimated)}\\
\text{variance}&=\text{dev error}-\text{training error}
\end{aligned}}
$$

**What is "human-level"?** X-rays: a typical person 3%, a typical doctor 1%, an experienced doctor 0.7%, a team of experienced doctors 0.5%. As an *estimate of Bayes error* use 0.5%: the team shows that Bayes is at most 0.5%. For a publication or a product, "better than a typical doctor" may be the useful definition. The purpose decides.

The choice matters only when you are close:

| | Scenario A | Scenario B | Scenario C |
|---|---|---|---|
| human | 1 / 0.7 / 0.5 | 1 / 0.7 / 0.5 | 0.5 |
| training | 5 | 1 | 0.7 |
| dev | 6 | 5 | 0.8 |
| conclusion | bias ≥ 4, variance 1 | bias ≤ 0.5, variance 4 | bias **0.2**, variance 0.1 |

In scenario C the answer "human = 0.7" would hide the remaining bias completely.

**Better than humans.** Team 0.5%, one doctor 1%, training 0.3%, dev 0.4%. Is Bayes 0.1%, 0.2%, 0.3%? You cannot know whether 0.2% was overfitted. Your compass has lost its north. Systems are clearly above human level mostly on *structured* data (advertising, product recommendation, logistics, loan approval), where they have seen more examples than any person could. In perception it is harder, and happens too.

> [!NOTE]
> Human error is only an **upper bound** for Bayes error. "You cannot do better than humans without overfitting" is a sentence one hears; it is false. If training error falls below human error, that may be progress, or overfitting. Only the dev set can tell.

#### Error analysis

Your classifier has 10% dev error, and a colleague noticed that it takes some dogs for cats. Start a project for dogs? **Look first.** Take about 100 wrong dev examples and count.

- 5 of 100 are dogs: even a perfect dog solution brings 10% to 9.5%. This is the **ceiling** of the idea.
- 50 of 100: 10% could become 5%. Go.

Evaluate several ideas in parallel, in a table:

| Image | Dog | Great cat | Blurry | Instagram filter | Comments |
|---|---|---|---|---|---|
| 1 | ✓ | | | | pit bull |
| 2 | | | ✓ | ✓ | |
| 3 | | ✓ | ✓ | | rainy day at the zoo |
| … | | | | | |
| **% of total** | 8% | 43% | 61% | 12% | |

Ceilings at 10% dev error: 0.8, 4.3 and 6.1 points. Categories may overlap and you may add columns while counting. The percentages do not order you to do blur first; they show what each direction is *worth at most*, and you weigh that against its cost. Five to ten minutes for 100 pictures of cats, an hour or two at worst. Many engineers find looking at examples beneath them. It has saved Ng months.

**Ceiling analysis for a pipeline.** The same idea for systems of several stages: replace one stage after another by the perfect answer and measure the whole system. (My numbers:)

| Perfect from here on | System accuracy | Gain |
|---|---|---|
| nothing | 72% | |
| text detection | 89% | **17** |
| + character segmentation | 90% | 1 |
| + character recognition | 100% | 10 |

Two people working for a year on segmentation could have won one point.

**Wrong labels.**

- *In the training set*: deep learning is quite robust against **random** errors, if there are not too many. It is not robust against **systematic** ones: if all white dogs are labelled "cat", it will learn precisely that.
- *In dev and test*: count them in an extra column. Dev error 10%, of which 0.6% from wrong labels: ignore. Dev error 2%, of which 0.6%: now it is a third, and it blurs the comparison of a model with 2.1% against one with 1.9%. Repair.

If you repair: the same procedure for dev *and* test, so that they stay one distribution. Look also at examples your algorithm got *right*, or you favour it. The training set may then differ slightly; that is acceptable.

**Build the first system quickly, then iterate.** Set dev set and metric, build something simple within days, run bias/variance and error analysis, choose the next step. Exceptions: you have great experience in the field, or there is a rich literature on the very same problem.

#### Training and testing on different distributions

A cat app: 10 000 blurred pictures from users (that is what counts) and 200 000 sharp ones from the web.

*Option 1*: mix all, split at random: 205 000 / 2500 / 2500. The dev set then has only 119 of 2500 app pictures on average. You are aiming at the web. **Bad.**

*Option 2*: training = 200 000 web + 5000 app; dev = 2500 app; test = 2500 app. The distributions differ, but the target is right. **Good**, in the long run.

The price is a new ambiguity. Training error 1%, dev error 10%. Variance? Or are the dev pictures simply harder? Two things changed at once: the *examples* are new and the *distribution* is new. Change one at a time. Cut off a small piece of the shuffled training data and do not train on it: the **train-dev set**. Same distribution as training, never seen.

$$
\boxed{
\begin{aligned}
\text{human (Bayes)}&\ \xrightarrow{\ \text{avoidable bias}\ }\ \text{training}\ \xrightarrow{\ \text{variance}\ }\ \text{train-dev}\\
&\ \xrightarrow{\ \text{data mismatch}\ }\ \text{dev}\ \xrightarrow{\ \text{overfitting to dev}\ }\ \text{test}
\end{aligned}}
$$

| | A | B | C | D | E |
|---|---|---|---|---|---|
| human | 0 | 0 | 0 | 0 | 4 |
| training | 1 | 1 | 10 | 10 | 7 |
| train-dev | 9 | 1.5 | 11 | 11 | 10 |
| dev | 10 | 10 | 12 | 20 | 6 |
| test | | | | | 6 |
| problem | **variance** | **mismatch** | **bias** | **bias and mismatch** | bias, variance; dev is *easier* |

Column E can really happen: speech recorded in studios for training was harder than what the users of a mirror in a car say. The general form is a table with two axes, *data* (general speech, mirror speech) and *how used* (human level, trained on, not trained on). Fill all six cells and the comparison of the two distributions becomes visible: human error on both tells which of the two is harder.

**Repairing mismatch.** There is no systematic theory. (1) Find by error analysis how dev differs from training: car noise, street numbers. (2) Make training data more similar: collect such data, or synthesize them.

> [!WARNING]
> **Artificial data and the memorized noise.** You have 10 000 hours of clean speech and *one hour* of car noise. Repeat that hour 10 000 times and add it. To your ears the result is perfect. Yet the network may memorize this one hour out of all possible car noises. The same with cars rendered from a video game: a game with 20 different cars looks realistic, picture by picture, and covers a tiny part of the cars on the road. *People judge single pictures. Networks learn the set.*

#### Should I collect more data?

Goodfellow's rules (§11.3), in the same spirit:

1. Training error bad? More data do not help. Make the model larger, tune the learning rate. If a large and well-tuned model still fails, the *data* may be bad: too noisy, or the inputs lack the information.
2. Training good, test bad? Collecting data is among the best answers, if it is affordable. Otherwise regularize and reduce the model.
3. How much? Plot the error against the size of the training set **on a logarithmic scale**. Doubling teaches more than adding ten percent.

#### Flight simulator 1: the birds of Peacetopia

*(The case study of week 1, my wording.)* The citizens are afraid of birds. You are to raise an alarm when a bird flies over the city. The council wants (1) high accuracy, (2) a quick decision and (3) a small memory, and gives you 10 000 000 labelled pictures from security cameras.

- *Three metrics?* Make one: maximize accuracy, subject to 10 seconds and 10 MB. Accuracy is optimizing, the others satisficing.
- *Split?* 9 500 000 / 250 000 / 250 000. Not 60/20/20.
- *Citizens send 1 000 000 pictures of another distribution.* Put them into **training**. Not into dev or test: these must show the security cameras.
- *Training 4.0%, dev 4.5%. Bigger network?* You cannot say: the human error is missing. A room of experts makes 0.3%, one expert 0.5%, a normal person more: use **0.3%** or the best known as the estimate of Bayes. Then avoidable bias is 3.7, variance 0.5: work on bias.
- *Best human 0.1%, training 2.0%, dev 2.1%.* Bias 1.9, variance 0.1: bigger model, less regularization.
- *Test 7.0%, dev 2.1%.* You have overfitted the **dev** set. Get a bigger one.
- *Later, human 0.10%, training 0.05%, dev 0.05%.* Either you have overfitted, or Bayes error is below 0.05%. Harder now to know where to go on; but there may still be progress.
- *A competitor has worse accuracy, but fewer missed birds, and the council prefers it.* Your metric does not express the wish. Change the metric so that false negatives cost more, and continue.
- *A new species arrives, and performance drops; you have 1000 pictures of it.* First define the target anew: a new dev and test set that contains it, a metric with it. Then use the rest in training, with augmentation.
- *100 000 000 pictures for a cat detector, two weeks per training.* Use 10 million. Ten times faster iteration is worth a little accuracy, and faster computers help too.

#### Flight simulator 2: the self-driving car

*(The case study of week 2.)* Detect signs, lights and pedestrians in a picture. 100 000 pictures from your car's front camera, 900 000 from the internet.

- *What first?* Train a basic model within days and look at its errors.
- *Output layer?* A picture may contain a sign *and* a light: several labels may be 1. Five **sigmoids**, not a softmax (P7.3).
- *Labels missing for some objects?* Sum the loss only over the known ones (P8.9).
- *Error analysis on what?* On 500 *misclassified* dev pictures.
- *Split?* Training: 900 000 internet + 80 000 car. Dev 10 000 car, test 10 000 car.
- *Human 0.5, training 8.8, train-dev 9.1, dev 14.3, test 14.8.* Bias 8.3, variance 0.3, mismatch 5.2, dev overfit 0.5. A large avoidable bias *and* a large mismatch.
- *"Then the training distribution is easier!"* You cannot say so without human error on **both** distributions.
- *Of 14.3 points of dev error fog causes 8.0, wrong labels 4.1, rain drops 2.2, others 1.0. Fog first?* That is the largest ceiling. But the decision also depends on what each repair costs.
- *Rain drops cause 2.2.* Then at most 2.2 points can be won there.
- *You synthesize fog with 1000 pictures of fog.* The course's answer is that it helps as long as the result looks realistic to the human eye. I add the warning of the lecture itself: with 1000 pictures spread over hundreds of thousands, look out for memorized fog, and test on *real* fog.
- *Wrong labels corrected in dev?* Then also in test. The training set may stay a little different.
- *Now yellow lights, which are rare.* Transfer from the present model.
- *Now sirens, from microphones.* Neither transfer nor multi-task learning: sound shares no low-level features with pictures.
- *Camera to steering, end to end?* Only with a great many pairs of picture and steering angle. See P8.9.

### Step 4 — Algorithmic recipe

1. Choose the dev and test distribution, one optimizing metric, the satisficing ones.
2. Estimate human or best known error.
3. Build a simple system within days.
4. Write the chain human, training, (train-dev), dev, test in one row; subtract neighbours; take the largest gap *that you can reduce*.
5. Take the matching box of the flowchart. Within the box, use error analysis to choose.
6. Repeat from 4.

```python
# Block 17 — Ng's diagnosis as a function, run on every example in the course
def diagnose(human, train, traindev, dev, test=None):
    parts = {"avoidable bias": train - human}
    if traindev is None: parts["variance"] = dev - train
    else:
        parts["variance"] = traindev - train
        parts["data mismatch"] = dev - traindev
    if test is not None: parts["overfit to dev"] = test - dev
    return parts, max(parts, key=parts.get)

cases = [("cat, humans 1%",       1,   8,   None, 10,   None),
         ("cat, humans 7.5%",     7.5, 8,   None, 10,   None),
         ("mismatch A",           0,   1,   9,    10,   None),
         ("mismatch B",           0,   1,   1.5,  10,   None),
         ("mismatch C",           0,   10,  11,   12,   None),
         ("mismatch D",           0,   10,  11,   20,   None),
         ("dev easier than train", 4,  7,   10,   6,    6),
         ("exit test",            0,   1,   1.5,  10,   None),
         ("Peacetopia",           0.1, 2.0, None, 2.1,  7.0),
         ("autonomous driving",   0.5, 8.8, 9.1,  14.3, 14.8)]
print(f"{'case':<23}{'bias':>6}{'var':>6}{'mism':>6}{'dev-of':>7}   work on")
for name, *e in cases:
    p, worst = diagnose(*e)
    cell = lambda k, w: f"{p[k]:>{w}.1f}" if k in p else f"{'-':>{w}}"
    print(f"{name:<23}{cell('avoidable bias', 6)}{cell('variance', 6)}"
          f"{cell('data mismatch', 6)}{cell('overfit to dev', 7)}   {worst}")
```

```text
case                     bias   var  mism dev-of   work on
cat, humans 1%            7.0   2.0     -      -   avoidable bias
cat, humans 7.5%          0.5   2.0     -      -   variance
mismatch A                1.0   8.0   1.0      -   variance
mismatch B                1.0   0.5   8.5      -   data mismatch
mismatch C               10.0   1.0   1.0      -   avoidable bias
mismatch D               10.0   1.0   9.0      -   avoidable bias
dev easier than train     3.0   3.0  -4.0    0.0   avoidable bias
exit test                 1.0   0.5   8.5      -   data mismatch
Peacetopia                1.9   0.1     -    4.9   overfit to dev
autonomous driving        8.3   0.3   5.2    0.5   avoidable bias
```

The function returns the largest gap; you must still think. Mismatch D and the car have *two* large gaps. In "dev easier than train" bias and variance are equal, and the function names the first. The exit test: mismatch 8.5, all else small.

```python
# Block 18 — Metrics, dev-set size, and how a dev set wears out
import numpy as np
F1 = lambda p, r: 2 * p * r / (p + r)
print("F1:", {k: round(F1(*v), 1) for k, v in {"A": (95, 90), "B": (98, 85)}.items()},
      "  always-yes classifier (2, 100):", round(F1(2, 100), 1), "not", (2 + 100) / 2)
T = {"A": [3, 7, 5, 9], "B": [5, 6, 5, 10], "C": [2, 3, 4, 5], "D": [5, 8, 7, 2],
     "E": [4, 5, 2, 4], "F": [7, 11, 8, 12]}
print("region averages:", {k: float(np.mean(v)) for k, v in T.items()})
models = {"A": (90, 80), "B": (92, 95), "C": (95, 1500)}
ok = {k: v for k, v in models.items() if v[1] <= 100}
print("best accuracy with running time <= 100 ms:", max(ok, key=lambda k: ok[k][0]))

err = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0]); offensive = np.array([1, 0] + [0] * 8)
w = np.where(offensive, 10, 1)
print(f"plain error {err.mean():.2f}, weighted error {(w * err).sum() / w.sum():.2f}")

p, delta = 0.02, 0.001                               # two models near 2% error, 0.1% apart
print("dev examples needed to see 2.0% against 1.9% (2 sigma, independent sets):",
      f"{int(np.ceil(4 * 2 * p * (1 - p) / delta**2)):,}")
rng = np.random.default_rng(0)
print("\nK equally good models (true error 10%), pick the best on the dev set")
print(f"{'dev size':>9}{'K':>6}{'dev error of winner':>21}{'optimism':>10}{'theory':>9}")
for n in (500, 10_000):
    for K in (1, 20, 1000):
        win = (rng.binomial(n, .1, (4000, K)) / n).min(1).mean()
        th = (.09 / n)**.5 * (2 * np.log(K))**.5
        print(f"{n:>9}{K:>6}{win:>21.4f}{.1 - win:>10.4f}{th:>9.4f}")
```

```text
F1: {'A': 92.4, 'B': 91.0}   always-yes classifier (2, 100): 3.9 not 51.0
region averages: {'A': 6.0, 'B': 6.5, 'C': 3.5, 'D': 5.5, 'E': 3.75, 'F': 9.5}
best accuracy with running time <= 100 ms: B
plain error 0.20, weighted error 0.58
dev examples needed to see 2.0% against 1.9% (2 sigma, independent sets): 156,800

K equally good models (true error 10%), pick the best on the dev set
 dev size     K  dev error of winner  optimism   theory
      500     1               0.0998    0.0002   0.0000
      500    20               0.0758    0.0242   0.0328
      500  1000               0.0593    0.0407   0.0499
    10000     1               0.1001   -0.0001   0.0000
    10000    20               0.0945    0.0055   0.0073
    10000  1000               0.0904    0.0096   0.0112
```

The last table is about *wearing out*. Take $K$ models that are all equally good (10% error) and choose the best on the dev set. With 500 dev examples and 1000 candidates the winner shows 5.9%: four points of pure luck. The luck is about $\sqrt{p(1-p)/n}\,\sqrt{2\ln K}$ (an upper estimate). With 10 000 examples it is one point. This is "overfitting to dev" in its purest form: no weight was trained on the dev set, only *you* were.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Ng C3 W1 | Orthogonalization, one metric, satisficing, dev/test as target, human level, avoidable bias. |
| Ng C3 W2 | Error analysis, wrong labels, the train-dev set, mismatch, synthesis and its traps. |
| Goodfellow Ch. 11 | Coverage, baselines, "more data or not" with learning curves on a log scale. |
| Part 1 (P1.3, P1.11) | What bias, variance, Bayes error and confidence intervals *are*. Ng uses the words more loosely: his "bias" is a gap of measured errors, not the squared bias of an estimator. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Calling training minus **zero** "bias". Always subtract the best achievable error.
> - Diagnosing variance from train and dev when the two come from different distributions.
> - Taking the train-dev set from the *dev* data. It must come from the training distribution.
> - Collecting data for months because "more data always help". Not against bias.
> - Repairing wrong labels only among the errors, and only in the dev set.

Check yourself.

> [!CHECKPOINT]
>
> 1. Human 2%, train 2.5%, dev 8%, same distribution. What next? *(Variance 5.5: more data, regularization, augmentation.)*
> 2. In 100 errors 12 are caused by glasses; dev error is 6%. Ceiling of a glasses project? *(6% to 5.28%.)*
> 3. Precision 60%, recall 90%. $F_1$? *(72%.)*
> 4. Train 1%, train-dev 1.2%, dev 1.4%, test 6%. What happened, and what do you do? *(Overfitting to dev; a larger fresh dev set.)*
> 5. Your training error is 0.4%, human error 0.6%. Overfitting? *(Not necessarily. Human error is an upper bound of Bayes error. Look at dev.)*

---

## P8.9 — Learning Across Tasks

### Step 1 — Intuition

Someone who plays the piano learns the organ in months, not years. The hands know scales, the ears know harmony, the eyes read notes. Only the pedals are new. Now let the same person learn to box. The piano helps little, and the careful hands may even be in the way.

Networks are the same. The first layers of a vision network learn edges, spots, textures. These are useful for cats, for X-rays, for satellite pictures. The last layers learn "cat".

> [!INTUITION]
> The question is never "is task A like task B?" but "**do they need the same intermediate concepts, and which task has the data to learn them?**"

### Step 2 — Visual mental model

```text
 TRANSFER (one after the other)          MULTI-TASK (at the same time)  END-TO-END

 task A: x ->[====trunk====]-> yA         x ->[====trunk====]-+-> y1    x ---------------> y
                   | copy                                      +-> y2    instead of
 task B: x ->[====trunk====]-> NEW head                        +-> y3    x -> phonemes ->
              frozen or fine-tuned                             +-> y4      words -> y
```

### Step 3 — Full development

#### Transfer learning

1. Train a network on task A with many data (**pre-training**).
2. Remove the output layer with its weights, sometimes the last two layers. Put a new, randomly initialized head on top for task B.
3. Train on the data of B.

How much of it to train?

| Data for B | What to do |
|---|---|
| very few | freeze the whole trunk; train only the head. (You may compute the trunk's outputs once and store them.) |
| medium | freeze the lower layers, train the upper ones and the head |
| many | use the weights of A only as the start; **fine-tune** everything with a small learning rate |

**When does it make sense from A to B?** Ng's three conditions:

- A and B have the same type of input $\mathbf x$ (both pictures, both sound);
- you have *much more data for A than for B*. An example of B is worth more to you than one of A; if B already has more, nothing is to be gained;
- the low-level features of A could be helpful for B.

*Examples.* A million pictures of objects, then a few thousand X-rays. Ten thousand hours of speech, then one hour of a wake word.

**Why** does it work? Two ideas, both from Part 11's world (Goodfellow §15.1): the initial parameters lead into another region of parameter space, *and* features that explain $\mathbf x$ help to predict $y$.

**Which end to share?** Usually the *input* side: raw pixels differ little in meaning between tasks. But for speech recognition for different speakers the *output* side is shared: sentences are the same for all, voices differ. Then the lower layers are personal and the upper ones common. Share where the tasks share *meaning*.

**A vocabulary around transfer** (Goodfellow §15.2):

- *Domain adaptation*: same task, other distribution of $\mathbf x$. Sentiment in reviews of books, then of electronics.
- *Concept drift*: the distribution changes slowly over time.
- *One-shot learning*: one labelled example of a new class suffices, if the representation separates classes cleanly (Part 9: face recognition).
- *Zero-shot learning*: none at all. The task itself is described by a vector $T$, and the model learns $p(y\mid\mathbf x,T)$. If you have read that a cat has four legs and pointed ears, you recognize your first cat.

#### Multi-task learning

One network, several questions at once. For the car: pedestrian? car? stop sign? light? The output is a vector of four sigmoids, the cost is a double sum:

$$
J=\frac1m\sum_{i=1}^{m}\sum_{j=1}^{4}\mathcal L\big(\hat y^{(i)}_j,y^{(i)}_j\big).
$$

It is **not softmax**: several answers can be true for one picture.

**Missing labels are no obstacle.** If for picture $i$ nobody has marked whether there is a traffic light, write "?" and let the inner sum run only over known labels. In code: multiply the loss by a mask of zeros and ones, and divide by the number of ones.

**When does it make sense?**

- The tasks profit from the same low-level features.
- The amounts of data are usually similar. With 100 tasks of 1000 examples each, task 100 gets help from 99 000 others.
- The network is **large enough**. Rich Caruana found that multi-task learning hurts compared with separate networks mainly when the network is too small.

As a *regularizer* (Goodfellow §7.7): the shared parameters are now constrained by all tasks. The prior belief is "among the factors that explain the variation of the data, some are shared by tasks". Compare the Bayesian version for linear models in P2.10.

In practice transfer is used far more often than multi-task learning. Object detection is the great exception (Part 9).

#### Semi-supervised learning

Many $\mathbf x$, few $y$. A generative model of $p(\mathbf x)$ and a discriminative $p(y\mid\mathbf x)$ share parameters; the unlabeled data shape the representation, so that points which lie in one cluster get one label. It helps when the structure of $p(\mathbf x)$ is related to $y$; if not, it does nothing or harm. Virtual adversarial training (P8.3) and tangents learned by autoencoders belong here. Part 11 treats representation learning itself.

#### End-to-end deep learning

Classical speech recognition: audio, hand-made features (MFCC), phonemes, words, transcript. End-to-end: audio in, transcript out, one network.

| For it | Against it |
|---|---|
| Lets the data speak. *Phonemes* may be an invention of linguists; the network need not use them. | Needs **very many** pairs $(\mathbf x,y)$ from the first input to the last output. |
| Less design by hand. | Excludes useful hand-made knowledge, which is worth most when data are few. |

The key question: *do you have enough data to learn a function of the complexity needed to map $\mathbf x$ to $y$?*

- **Speech**: 3000 hours, the pipeline wins. 10 000 to 100 000 hours, end-to-end begins to shine.
- **Machine translation**: works end-to-end, because there are many sentence pairs.
- **Turnstile with face recognition**: *two steps win.* First find the face and crop it, then compare it with the employee's picture. Each step is simple and each has millions of examples. For "camera picture to identity" there are few.
- **Age of a child from an X-ray of the hand**: *two steps.* Segment the bones (easy), then look up their lengths in a table. The direct way would need far more pictures than exist.
- **Driving**: picture to steering is exciting and, with the data most teams have, not the most promising. Use deep learning for "what is where?", and planning and control for the rest.

The pattern: **split a problem when the parts have data and the whole has none.**

### Step 4 — Algorithmic recipe

1. Is there a published network for your kind of input? Start from its weights.
2. New head. Freeze the trunk. Train. This is your baseline.
3. Unfreeze from the top down, with a learning rate 10 times smaller, while the dev error falls.
4. **Always compare with training from scratch.** Transfer can hurt.
5. Several labels per example? One trunk, several heads, a mask for unknown labels.

```python
# Block 19 — Transfer that helps, transfer that hurts, and missing labels in multi-task
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1)
X, y = load_digits(return_X_y=True)
X = torch.tensor((X - 5) / 6, dtype=torch.float32); y = torch.tensor(y)
trunk = lambda: nn.Sequential(nn.Linear(64, 100), nn.ReLU(), nn.Linear(100, 40), nn.ReLU())

def fit(params, loss, steps=150, lr=3e-3):
    opt = torch.optim.Adam(params, lr=lr)
    for _ in range(steps): J = loss(); opt.zero_grad(); J.backward(); opt.step()

def target(task, k, mode, seed):
    torch.manual_seed(seed)
    p = torch.randperm(len(X)); S, T, te = p[:900], p[900:1300], p[1300:]
    if task == "parity":  src, lab = S, y % 2       # new question about the same ten digits
    else:                                            # new classes: 0-4 -> 5-9
        src, T, te, lab = S[y[S] < 5], T[y[T] > 4], te[y[te] > 4], y - 5
    tr = torch.cat([T[y[T] == c][:k] for c in range(10)])
    t = trunk()
    if mode != "scratch":                            # pre-train on the source task
        h0 = nn.Linear(40, 10)
        both = [*t.parameters(), *h0.parameters()]
        fit(both, lambda: F.cross_entropy(h0(t(X[src])), y[src]))
    head = nn.Linear(40, 5)                          # a NEW output layer
    ps = [*head.parameters()] + ([] if mode == "frozen" else [*t.parameters()])
    lr = 1e-3 if mode == "tuned" else 3e-3           # gentle steps for a pre-trained trunk
    fit(ps, lambda: F.cross_entropy(head(t(X[tr])), lab[tr]), lr=lr)
    return (head(t(X[te])).argmax(1) == lab[te]).float().mean().item()

modes = ("scratch", "frozen", "tuned")
print(f"{'target task':<34}{'per digit':>9}" + "".join(f"{m:>9}" for m in modes))
for task, name in (("parity", "even or odd (source: ten digits)"),
                   ("classes", "digits 5-9 (source: digits 0-4)")):
    for k in (1, 5, 30):
        r = [np.mean([target(task, k, m, s) for s in range(4)]) for m in modes]
        print(f"{name:<34}{k:>9}" + "".join(f"{v:>9.3f}" for v in r))

d = y[:, None]                                      # four yes/no questions about each digit
loops = torch.isin(d, torch.tensor([0, 6, 8, 9]))
tasks = torch.cat([d % 2 == 0, d > 4, loops, d % 3 == 0], 1).float()
def multi(shared, frac, seed):
    torch.manual_seed(seed)
    p = torch.randperm(len(X)); tr, te = p[:400], p[400:]
    known = (torch.rand(400, 4) < frac).float()      # the other labels are "?"
    nets = [nn.Sequential(trunk(), nn.Linear(40, 4 if shared else 1))
            for _ in range(1 if shared else 4)]
    out = lambda x: torch.cat([n(x) for n in nets], 1)
    def masked():                                    # only known labels enter the cost
        L = F.binary_cross_entropy_with_logits(out(X[tr]), tasks[tr], reduction="none")
        return (L * known).sum() / known.sum()
    fit([q for n in nets for q in n.parameters()], masked)
    return ((out(X[te]) > 0) == (tasks[te] > .5)).float().mean().item()
print("\nfour binary tasks, 400 images   separate nets   shared trunk   gain (+- s.e.)")
for frac in (.1, 1.):
    a, b = (np.array([multi(s, frac, i) for i in range(6)]) for s in (False, True))
    print(f"  {frac:>4.0%} of the labels known{a.mean():>16.3f}{b.mean():>15.3f}"
          f"{(b-a).mean():>+11.3f} ({(b-a).std(ddof=1)/6**.5:.3f})")
```

```text
target task                       per digit  scratch   frozen    tuned
even or odd (source: ten digits)          1    0.808    0.828    0.823
even or odd (source: ten digits)          5    0.874    0.874    0.898
even or odd (source: ten digits)         30    0.950    0.909    0.945
digits 5-9 (source: digits 0-4)           1    0.726    0.413    0.598
digits 5-9 (source: digits 0-4)           5    0.921    0.614    0.882
digits 5-9 (source: digits 0-4)          30    0.965    0.714    0.961

four binary tasks, 400 images   separate nets   shared trunk   gain (+- s.e.)
   10% of the labels known           0.829          0.833     +0.004 (0.006)
  100% of the labels known           0.960          0.959     -0.001 (0.001)
```

I wanted to show you a success, and got something more useful: *both sides*.

- **A new question about the same digits.** The trunk knows all ten digits, and the question "even or odd" is easy on top of that. With one example per digit the frozen trunk wins, with five the fine-tuned one, by more than two points. With 30 per digit the network from scratch has caught up.
- **New classes.** The trunk has learned only what separates 0 to 4. What separates a 5 from an 8 it was never asked for, and it threw that away. Frozen, it is a disaster (0.41 against 0.73); fine-tuned, still worse than nothing. This is **negative transfer**. The source was too small and too narrow: 450 pictures of five classes. A trunk trained on a thousand classes has had to keep nearly everything. Ng's second condition is not a formality.
- **Multi-task**: no gain beyond the standard error. The four questions are easy, and each separate network can learn what it needs. No free lunch from the shared trunk here, and, with this size, no harm either. The mask does its work at 10% known labels.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Ng C3 W2 | The conditions, and honest examples of when *not*. |
| Goodfellow §7.6–7.7, §15.2 | Shared parameters as a prior; which end to share; domain adaptation, one-shot, zero-shot. |
| Murphy §9.5 (P2.10) | Multi-task learning as a hierarchical Bayesian model. |
| Bengio FTML | Reusable features as the central promise of depth. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Fine-tuning at the original learning rate. The random head sends large errors down and destroys the trunk. Train the head first.
> - Other input normalization than in pre-training. Use the *source's* mean and variance.
> - Averaging the masked loss over all labels instead of the known ones.
> - Softmax for questions that can be true together.
> - Calling something end-to-end because it is elegant. Count your pairs.

Check yourself.

> [!CHECKPOINT]
>
> 1. 200 000 cat pictures, 100 X-rays. Freeze or fine-tune? *(Freeze all but the head.)*
> 2. A has 1000 examples, B has 100 000. Transfer from A to B? *(Not useful; it will do little harm.)*
> 3. $\hat{\mathbf y}=(0.9,0.2,0.5)$, $\mathbf y=(1,0,?)$. Masked cost? *($-\frac12(\ln0.9+\ln0.8)=0.164$.)*
> 4. A network for steering finds pedestrians badly. What does the split of a pipeline allow that end-to-end does not? *(Train and test the pedestrian detector alone, with its own much larger data.)*

---

## P8.10 — Deep Learning Frameworks and Large-Scale Training

### Step 1 — Intuition

You have now written forward passes, backward passes, Adam and batch norm by hand. That was to understand them. For work you use a framework, as a carpenter who can sharpen a chisel still uses a machine. A framework gives you three things: arrays that live on fast hardware, *automatic* derivatives, and tested building blocks.

And when one machine is too slow, you use many. Then a new enemy appears: machines spend their time *waiting*, for data or for each other.

> [!INTUITION]
> A framework is a stenographer. You compute; it writes down every operation. When you say `backward()`, it reads its notes from the last line to the first and applies the chain rule to each. That is all the magic of P7.4.

### Step 2 — Visual mental model

```text
 STATIC GRAPH (define, then run)            DYNAMIC GRAPH (define by run)
   1. describe:  w -> [w*w] -> [-] -> J       every forward pass writes a new tape
   2. compile, optimize                       ordinary Python: if, while, print
   3. run many times with data                easy to debug

 DATA PARALLEL                              MODEL PARALLEL
   batch -> shard 1 -> worker 1 (all W) \     batch -> [layers 1-10 on GPU 1]
         -> shard 2 -> worker 2 (all W) -> mean gradient      |
         -> shard 3 -> worker 3 (all W) /          -> [layers 11-20 on GPU 2] -> loss
```

### Step 3 — Full development

#### Static and dynamic graphs

Early TensorFlow (the version of Ng's original course) had two phases. First you built a graph of placeholders; nothing was computed. Then a `Session` ran it. The advantage: the whole program is known, so it can be optimized and exported. The drawback: loops and conditions needed special nodes, and errors appeared far from their cause.

PyTorch builds the graph *while computing*, freshly each time. TensorFlow 2 also works eagerly by default, and `@tf.function` compiles a function to a static graph on request; PyTorch's `torch.compile` goes the same way. The two worlds have met: **write dynamically, compile what is hot.**

How to choose a framework (Ng): ease of programming, running speed, and whether it is *truly open* with good governance.

#### The same tiny problem in TensorFlow 2

Minimize $J=w^2-10w+25=(w-5)^2$. You write the forward pass; the tape gives the rest. *(I have not run this snippet: TensorFlow is not installed on the machine that checked the blocks of this Part. The PyTorch version below has been run.)*

```python
import tensorflow as tf
w = tf.Variable(0.0, dtype=tf.float32)
optimizer = tf.keras.optimizers.Adam(0.1)

def train_step():
    with tf.GradientTape() as tape:            # record the forward pass
        cost = w**2 - 10*w + 25
    grads = tape.gradient(cost, [w])           # reverse sweep
    optimizer.apply_gradients(zip(grads, [w]))

for _ in range(1000):
    train_step()                               # w approaches 5
```

A classifier in Keras is a list of layers:

```python
model = tf.keras.Sequential([
    tf.keras.layers.Dense(25, activation="relu"),
    tf.keras.layers.Dense(12, activation="relu"),
    tf.keras.layers.Dense(6)])                 # logits: no softmax here
model.compile(optimizer="adam",
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=["accuracy"])
# model.fit(X_train, y_train, batch_size=32, epochs=100, validation_data=(X_dev, y_dev))
```

`from_logits=True` tells the loss that it gets $\mathbf z$ and not probabilities. It can then compute $-\ln\mathrm{softmax}$ stably (P7.3). In frameworks **examples are rows**, against our column convention: `X` has shape `(m, n)`.

#### PyTorch in five words

`Tensor` (array with a memory of its origin), `Module` (layer with parameters), `loss.backward()` (reverse sweep, *adds* to `.grad`), `optimizer.step()` (update), `DataLoader` (shuffled mini-batches). The training loop is always the same five lines:

```python
for xb, yb in loader:
    loss = loss_fn(model(xb), yb)   # forward
    optimizer.zero_grad()           # forget the old gradients
    loss.backward()                 # backward
    optimizer.step()                # update
```

Why must one clear the gradients? Because `backward()` accumulates. That is useful, too: if the batch does not fit into memory, call `backward()` on four quarters (each loss divided by 4) and step once.

#### Why GPUs

Training needs few kinds of operations, on enormous arrays, the same for all elements. Graphics cards were built for exactly that: thousands of simple, slow cores and, above all, a very wide connection to memory. Networks have so many parameters, activations and gradients that they fall out of the cache of a CPU; *memory bandwidth*, not arithmetic, is often the limit.

What GPUs do badly: branching. Neighbouring threads execute the same instruction, so `if` costs both ways. So write in terms of whole matrices, and take the libraries that experts have tuned. On a CPU a careful choice of number format can also give a lot; in 2011 fixed-point arithmetic made a network three times faster than a good floating-point version (Goodfellow §12.1.1).

**Precision.** Networks tolerate little precision: 8 to 16 bits suffice for the weights in use, and training works with 16 bits if small gradients are protected (dynamic scaling). Fewer bits mean less memory traffic. Block 21 measures it.

#### Many machines

**Data parallelism in use** is trivial: each machine answers other requests. **In training**: every worker has a copy of the weights and one part of the mini-batch. The mean of the partial gradients *is* the gradient of the whole mini-batch,

$$
\mathbf g=\frac1B\sum_{i=1}^{B}\nabla\mathcal L^{(i)}=\frac1K\sum_{k=1}^{K}\Big(\frac KB\sum_{i\in S_k}\nabla\mathcal L^{(i)}\Big).
$$

So $K$ workers simulate a batch $K$ times as large. But P8.4 says that the benefit of a larger batch grows only like $\sqrt K$, and all wait for the slowest.

**Model parallelism**: each machine holds a part of the *network*. Needed when the model does not fit into one memory.

**Asynchronous SGD** (Goodfellow §12.1.3). Do not wait. Workers read the shared weights without a lock, compute a gradient, add it, continue. Some updates overwrite others, and every gradient is a little *old*. The mean progress per step is worse, but there are so many more steps that the whole is faster. A **parameter server** holds the weights in larger systems (Dean et al.).

*How bad is an old gradient?* Take $J=\frac12\lambda w^2$ and a delay of $d$ steps:

$$
w_{t+1}=w_t-\alpha\lambda\,w_{t-d}.
$$

Without delay it is stable for $\alpha\lambda\lt2$. With $d=1$ try $w_t=r^t$: $r^2-r+\alpha\lambda=0$. The product of the two roots is $\alpha\lambda$, and for complex roots $\lvert r\rvert^2=\alpha\lambda$, so stability needs $\alpha\lambda\lt1$. *One step of delay halves the largest learning rate.* In general the limit is $2\sin\frac{\pi}{2(2d+1)}$, about $\frac{\pi}{2d+1}$. Old gradients act like additional momentum, and one has to lower $\alpha$ or $\beta$. Synchronous training on fast networks has become the usual choice for this reason.

#### Models for small machines

Training happens once, on a big computer; use happens a million times, on a phone. **Model compression** (Buciluă et al.; Hinton's *distillation*): the large model, or a committee, is needed not because the *function* is complicated but because it was hard to *find* from few data. Once it is found, a small network can imitate it, on as many inputs as you like: the labels come from the teacher and are free.

Soft targets teach more than hard ones. "This 2 looks 10% like a 3 and not at all like a 4" is information about similarity. To make it visible, raise the temperature: $\mathrm{softmax}(\mathbf z/T)$ with $T\gt1$.

Further tools: pruning (P8.2), weight clusters, quantization.

**Dynamic structure.** Not every input deserves the whole computation.

- *Cascade*: a first, cheap model with **high recall** rejects the simple negative cases; the last, expensive one has **high precision**. Viola and Jones find faces so. Street View first locates the number and then reads it.
- *Gated experts*: a small network chooses which expert to compute (P5.4). A *soft* mixture saves nothing, since all are computed; only a *hard* choice saves time.
- The price: branching destroys the uniform work that hardware likes. Sort inputs into groups that take the same path.

*Example.* Stage 1 costs 1 unit and rejects 95% of windows; stage 2 costs 100. Mean cost per window $1+0.05\cdot100=6$ instead of 100. If stage 1 keeps 99.5% of the faces and stage 2 finds 98% of those, the total recall is $0.975$. *Recalls multiply*, so the early stages must be nearly perfect.

### Step 4 — Algorithmic recipe

1. Get the model right on one small machine, on a little data (P8.7).
2. Measure: is the GPU waiting for data? Then repair the input pipeline first.
3. 16-bit training, compilation of the hot function.
4. One machine, several GPUs, synchronous data parallelism. When the batch grows by $K$, raise the learning rate too, with a gentle start (warm-up).
5. Model parallelism only when memory forces you.
6. For delivery: distil, prune, quantize; measure after each step.

```python
# Block 20 — PyTorch in one page: autograd, a module, a DataLoader, a training loop
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.datasets import load_digits
torch.manual_seed(0); torch.set_num_threads(1)

w = torch.tensor(0.0, requires_grad=True)          # Ng's first example: J = w^2 - 10 w + 25
opt = torch.optim.Adam([w], lr=0.1)
for _ in range(1000):
    J = w**2 - 10 * w + 25                           # forward pass records the graph
    opt.zero_grad(); J.backward(); opt.step()        # clear, reverse sweep, update
print("w =", round(w.item(), 5))

x = torch.tensor(3.0, requires_grad=True)      # dynamic graph: ordinary Python control flow
v, k = x, 0
while v < 100: v = v * x; k += 1
v.backward(); print(f"x^{k + 1} = {v.item():.0f}, derivative {x.grad.item():.0f}")

X, y = load_digits(return_X_y=True)
X = torch.tensor(X, dtype=torch.float32); y = torch.tensor(y)
mu, sd = X[:1200].mean(0), X[:1200].std(0) + 1e-6    # statistics of the TRAINING set only
X = (X - mu) / sd
train = DataLoader(TensorDataset(X[:1200], y[:1200]), batch_size=64, shuffle=True)

net = nn.Sequential(nn.Linear(64, 25), nn.BatchNorm1d(25), nn.ReLU(), nn.Dropout(0.2),
                    nn.Linear(25, 12), nn.ReLU(), nn.Linear(12, 10))   # ends in LOGITS
loss_fn = nn.CrossEntropyLoss()                   # softmax + cross-entropy, stable together
opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=30)
for epoch in range(1, 31):
    net.train(); total = 0.0                         # dropout on, batch statistics
    for xb, yb in train:
        J = loss_fn(net(xb), yb)
        opt.zero_grad(); J.backward(); opt.step()
        total += J.item() * len(xb)
    sched.step()
    net.eval()                                       # dropout off, running statistics
    if epoch in (1, 5, 30):
        with torch.no_grad():
            acc = (net(X[1200:]).argmax(1) == y[1200:]).float().mean().item()
        print(f"epoch {epoch:>2}: train loss {total / 1200:.3f}, held-out acc {acc:.3f}")
print("parameters:", sum(p.numel() for p in net.parameters()))
```

```text
w = 5.0
x^5 = 243, derivative 405
epoch  1: train loss 2.137, held-out acc 0.549
epoch  5: train loss 0.567, held-out acc 0.881
epoch 30: train loss 0.111, held-out acc 0.915
parameters: 2117
```

Note the details, each of which was a module: training statistics (P8.1), batch norm before ReLU and `eval()` (P8.6), dropout and AdamW (P8.2, P8.4), a schedule for the rate (P8.4), logits into the loss (P7.3). The `while` loop shows the dynamic graph: the number of multiplications depends on the data, and the derivative is right, $5\cdot3^4=405$. The network is Ng's small one (25 and 12 units); it is deliberately narrow, and P8.7 tells you how to do better.

```python
# Block 21 — Data parallelism, stale gradients, low precision, distillation
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import load_digits
torch.set_num_threads(1); torch.manual_seed(0)
X, y = load_digits(return_X_y=True)
X = torch.tensor((X - 5) / 6, dtype=torch.float32); y = torch.tensor(y)
p = torch.randperm(len(X)); lab, pool, te = p[:300], p[:1000], p[1000:]
mlp = lambda h: nn.Sequential(nn.Linear(64, h), nn.ReLU(), nn.Linear(h, 10))
acc = lambda f: (f(X[te]).argmax(1) == y[te]).float().mean().item()
count = lambda n: sum(q.numel() for q in n.parameters())

net = mlp(20)                                        # 1. four workers, one shard each
def grad(idx):
    net.zero_grad(); F.cross_entropy(net(X[idx]), y[idx]).backward()
    return torch.cat([q.grad.ravel() for q in net.parameters()])
full = grad(lab[:256]); shards = sum(grad(s) for s in lab[:256].chunk(4)) / 4
gap = (full - shards).abs().max()
print(f"averaged shard gradients vs full batch: max difference {gap:.0e}")

def stable(lr, delay):                           # 2. w <- w - lr * (gradient from the past)
    w = [1.0] * (delay + 1)
    for _ in range(3000):
        w.append(w[-1] - lr * w[-1 - delay])
        if abs(w[-1]) > 1e6: return False
    return abs(w[-1]) < 1
for d in (0, 1, 4, 16):
    lo, hi = 0.0, 3.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stable(mid, d) else (lo, mid)
    print(f"gradient {d:>2} steps old: largest stable lr on J = w^2/2 is {lo:.3f}")

def fit(n, x, target, steps=400):
    opt = torch.optim.Adam(n.parameters(), lr=5e-3)
    for _ in range(steps):
        J = F.cross_entropy(n(x), target); opt.zero_grad(); J.backward(); opt.step()
    return n
T = 3.0                                            # 3. distill ten networks into a tiny one
teachers = [fit(mlp(100), X[lab], y[lab]) for _ in range(10)]
with torch.no_grad():
    committee = lambda x: sum(F.softmax(t(x), 1) for t in teachers) / 10
    soft = sum(F.softmax(t(X[pool]) / T, 1) for t in teachers) / 10
print(f"committee of ten: {sum(map(count, teachers))} parameters, "
      f"accuracy {acc(committee):.3f}")
hard, dist = [], []
for s in range(5):
    torch.manual_seed(s); hard.append(acc(fit(mlp(8), X[lab], y[lab])))
    torch.manual_seed(s); dist.append(acc(fit(mlp(8), X[pool], soft)))
print(f"student with {count(mlp(8))} parameters: hard labels {np.mean(hard):.3f}, "
      f"soft targets on 1000 unlabeled images {np.mean(dist):.3f}")

big = teachers[0]; W = [q.detach().clone() for q in big.parameters()]   # 4. fixed point
for bits in (8, 4, 3, 2):
    with torch.no_grad():
        for q, w0 in zip(big.parameters(), W):
            s = w0.abs().max() / (2**(bits - 1) - 1); q.copy_((w0 / s).round() * s)
    print(f"weights rounded to {bits} bits: accuracy {acc(big):.3f}")
```

```text
averaged shard gradients vs full batch: max difference 3e-08
gradient  0 steps old: largest stable lr on J = w^2/2 is 2.000
gradient  1 steps old: largest stable lr on J = w^2/2 is 1.000
gradient  4 steps old: largest stable lr on J = w^2/2 is 0.348
gradient 16 steps old: largest stable lr on J = w^2/2 is 0.097
committee of ten: 75100 parameters, accuracy 0.944
student with 610 parameters: hard labels 0.915, soft targets on 1000 unlabeled images 0.935
weights rounded to 8 bits: accuracy 0.946
weights rounded to 4 bits: accuracy 0.937
weights rounded to 3 bits: accuracy 0.930
weights rounded to 2 bits: accuracy 0.197
```

1. Four shards or one batch: the same gradient up to rounding.
2. Staleness: $2,\ 1,\ 0.35,\ 0.10$, as the formula says.
3. Ten networks with 75 100 parameters are imitated by one with 610, **123 times smaller**, at a loss of one point. Trained directly on the 300 labels the small one is two points worse. Two effects are mixed here: soft targets, *and* 700 more unlabelled pictures. That is precisely the offer of compression: the teacher makes unlabelled data useful.
4. From 32 to 4 bits per weight costs about a point, 3 bits a little more. With 2 bits (three values: $-s,0,s$) the simple rounding collapses; such networks must be *trained* with rounding.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| Ng C2 W3 | From NumPy to TensorFlow, by one-variable examples; criteria for choosing. |
| Goodfellow §12.1 | CPUs, GPUs, data and model parallelism, asynchronous SGD, compression, cascades, precision. |
| Goodfellow §6.5 (P7.4) | Why automatic differentiation costs as little as it does. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Forgetting `zero_grad()`. Gradients add up over all steps: strange, violent momentum.
> - Softmax in the model *and* in the loss. It still learns, but slowly and badly.
> - Keeping `loss` (with its graph) in a list. Memory grows until it ends. Keep `loss.item()`.
> - Forgetting `model.eval()` and `torch.no_grad()` in the evaluation.
> - Raising the number of workers and comparing *epochs* instead of time.

Check yourself.

> [!CHECKPOINT]
>
> 1. Which of `Dropout`, `BatchNorm`, `ReLU` behave differently after `eval()`? *(The first two.)*
> 2. 8 workers, each with 32 examples, synchronous. Effective batch, and noise of the gradient compared with one worker? *(256; smaller by $\sqrt8\approx2.8$.)*
> 3. Three cascade stages with recall 0.99 each. Total? *(0.970.)*
> 4. $d=2$ steps of delay, $\lambda=1$. Largest stable rate? *($2\sin(\pi/10)=0.618$.)*

---

## Putting It All Together

### The seven threads of Part 8

1. **Depth multiplies.** Signals and gradients are products of many factors. Initialization, normalization and slope-1 activations exist to keep these products near one (P8.1, P8.6).
2. **The condition number is the enemy, and everything fights it.** Normalized inputs, momentum, Adam, batch norm and Newton's method are five answers to one long, narrow canyon (P8.1, P8.4–P8.6).
3. **Curvature decides what is learned first.** Along steep directions the data speak; along flat ones the regularizer does. This one picture explains weight decay, early stopping and the effective number of parameters (P8.2).
4. **Noise is a tool.** Mini-batches, dropout, input noise, augmentation: averaged over the noise, each becomes a penalty or a committee (P8.2–P8.4).
5. **Regularization is knowledge.** "Weights are small", "a shifted 3 is a 3", "these four tasks share features". Say what you know, and check that it is true (P8.2, P8.3, P8.9).
6. **Measure before you repair.** Five error numbers, four gaps, one largest gap. All of strategy is the discipline to subtract first (P8.7, P8.8).
7. **Bugs hide, because networks adapt.** Know what number you expect before you look (P8.7).

### The selection matrix

Start on the left with what you *see*. Do not start on the right with the method you happened to read about yesterday.

The first half is optimization, the second is regularization.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 16, "rankSpacing": 40, "wrappingWidth": 320}}}%%
flowchart LR
    O["<b>OPTIMIZATION</b><br/>Training cost<br/>is too high"]
    O --> O1["Early layers do not move,<br/>or the cost is nan"]
    O --> O2["Cost zig-zags or crawls"]
    O --> O3["Cost hovers at a<br/>constant level"]
    O --> O4["Works only for one<br/>lucky learning rate"]
    O --> O5["Small, smooth problem,<br/>full batch"]
    O1 --> T1["He or Xavier start, ReLU,<br/>gradient clipping"]
    O2 --> T2["Normalize inputs,<br/>momentum or Adam"]
    O3 --> T3["Decay the learning rate,<br/>larger batch, Polyak average"]
    O4 --> T4["Batch norm; layer norm<br/>if batches are tiny"]
    O5 --> T5["L-BFGS or<br/>conjugate gradients"]

    classDef opt fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef act fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class O,O1,O2,O3,O4,O5 opt
    class T1,T2,T3,T4,T5 act
```

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 16, "rankSpacing": 40, "wrappingWidth": 320}}}%%
flowchart LR
    R["<b>REGULARIZATION</b><br/>Training fine,<br/>train-dev is bad"]
    R --> R1["More data can be had"]
    R --> R2["You know what must<br/>not change the answer"]
    R --> R3["Large dense layers"]
    R --> R4["Compute is scarce"]
    R --> R5["Few labels, but a<br/>related big data set"]
    R --> R6["Model must be small"]
    R1 --> U1["Collect them. This is<br/>the best regularizer"]
    R2 --> U2["Augmentation,<br/>tangent propagation"]
    R3 --> U3["L2 or AdamW, dropout,<br/>max-norm"]
    R4 --> U4["Early stopping"]
    R5 --> U5["Transfer: freeze,<br/>then fine-tune"]
    R6 --> U6["L1, pruning,<br/>distillation"]

    classDef reg fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef act fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class R,R1,R2,R3,R4,R5,R6 reg
    class U1,U2,U3,U4,U5,U6 act
```

If *both* the training cost and the gap are bad, repair the training cost first: a regularizer on a model that does not fit yet makes it worse. If the gap appears only between train-dev and dev, neither half of the picture helps. That is data mismatch, and the flowchart of P8.8 continues from there.

### One table to place every idea

| Tool | Acts on | What it assumes | What it costs |
|---|---|---|---|
| input normalization | condition number | training statistics fit the test data | nothing |
| He, Xavier | product of gains at the start | independent weights with mean zero | nothing |
| momentum, Nesterov | condition number, from $\kappa$ to $\sqrt\kappa$ | gradients agree over some steps | one buffer |
| RMSProp, Adam | scale of each coordinate | the axes are meaningful directions | two buffers; a noise floor without decay |
| learning rate decay | noise at the end | you are already in a good valley | a schedule to choose |
| Newton, BFGS | full curvature | exact gradients, few weights | $k^2$ to $k^3$; saddles for raw Newton |
| batch norm | landscape | batches of about 32 or more | another function at test time |
| L2, weight decay | flat directions | small weights are plausible | a search over $\lambda$ |
| L1 | small weights | few connections matter | a kink at zero |
| early stopping | flat directions, by time | small start, honest dev set | mixes two goals |
| dropout | dependence on single units | large layers | longer training, noisy $J$ |
| augmentation, tangents | known invariances | the label survives | your knowledge must be right |
| adversarial training | sensitivity in all directions | an attack model | two to many gradients per step |
| transfer | too few labels | shared low-level features | possible negative transfer |

### Cross-Book Synthesis: who teaches what best

| Topic | Read first | Then | Why |
|---|---|---|---|
| Unstable gradients | **Nielsen Ch. 5** | Goodfellow §8.2.5 | one neuron per layer, and everything becomes visible |
| Initialization | **Ng C2 W1** | Goodfellow §8.4; Nielsen Ch. 3 | the rule first; then biases, orthogonal and sparse starts |
| L2, L1, early stopping | **Goodfellow §7.1, 7.8** | Nielsen Ch. 3; Murphy §16.5.6 | the eigenvector analysis; then the experiments |
| Consistent priors, weight sharing | **Bishop §5.5.1, 5.5.7** | Murphy §16.5.6 | one $\lambda$ per layer, and why |
| Dropout | **Ng C2 W1** | Goodfellow §7.12 | code first; then the committee and its proof |
| Invariance, tangents | **Bishop §5.5.3–5.5.5** | Goodfellow §7.14; Mitchell §12.4 | the only full derivation |
| Adversarial examples | **Goodfellow §7.13** | — | the linear explanation, by its author |
| Momentum to Adam | **Ng C2 W2** | Goodfellow §8.3, 8.5 | averages first, then everything is one step |
| Landscape, saddles | **Goodfellow §8.2** | Ng C2 W2 | a complete catalogue of obstacles |
| Quasi-Newton | **Murphy §8.3.5** | Goodfellow §8.6 | correct formulas in half a page |
| Batch norm | **Ng C2 W3** | Goodfellow §8.7.1 | the algorithm; then the reason |
| Pretraining, curricula | **Bengio FTML §4.2, §9** | Goodfellow §15.1, 8.7.6 | the evidence of 2009; then the verdict of 2016 |
| Tuning and debugging | **Goodfellow Ch. 11** | Nielsen Ch. 3; Ng C2 W3 | a method, not a list of tricks |
| Strategy | **Ng C3** | Goodfellow §11.1–11.3 | nobody else teaches it |
| Transfer, multi-task | **Ng C3 W2** | Goodfellow §7.7, 15.2 | when *not* to; then the theory |
| Hardware and scale | **Goodfellow §12.1** | Ng C2 W3 | principles that outlive the hardware |

**Where the sources disagree.** Agreement is boring. Here you learn something.

| Question | One voice | Another voice | My advice |
|---|---|---|---|
| Early stopping? | Ng: avoid it, one knob with two effects | Goodfellow: probably the most used regularizer, simple and effective | always *save* the best copy; for a clean diagnosis also train to the end |
| Why does batch norm work? | Ng: later layers see a steadier input | Goodfellow: it tames the interaction of layers; Santurkar: smoother landscape | use it; trust the second story more |
| Unsupervised pretraining? | Bengio 2009: clearly better, above all for the lower layers | Goodfellow 2016: largely abandoned, except for language | read §4.2 as history that returned: today's language models are pretrained (Part 10) |
| L-BFGS? | Murphy: often the method of choice for smooth unconstrained problems | Goodfellow: BFGS is impractical for millions of weights, and curvature needs large batches | both are right, for different problems |
| Bias? | Ng: a gap between two measured errors | Bishop, Part 1: squared bias of an estimator | same spirit, different number; name which one you mean |
| Simpler is better? | the usual story | Nielsen: a heuristic, not a law | believe the held-out set |

### Rosetta vocabulary

The *symbols* were translated at the beginning of this Part. Here are the *words*.

| You read… | …it is the same as |
|---|---|
| weight decay, L2, ridge, Tikhonov (on weights), Gaussian prior | $\frac{\lambda'}2\lVert\mathbf w\rVert^2$; with Adam only the *decoupled* form is a true decay |
| dev set, validation set, hold-out set, development-test set | the data for *your* choices |
| train-dev set, training-development set | unseen data from the *training* distribution |
| avoidable bias (Ng), underfitting gap | training error minus best achievable error |
| data mismatch, distribution shift, domain shift; covariate shift if only $p(\mathbf x)$ moves | training data differ from what counts |
| Bayes error, irreducible error, optimal error | the lowest error of any function of $\mathbf x$ |
| exponentially weighted average, EMA, leaky average, low-pass filter | $v\leftarrow\beta v+(1-\beta)\theta$ |
| momentum, heavy ball, Polyak's method | $\mathbf v\leftarrow a\mathbf v-\epsilon\mathbf g$ |
| Polyak averaging, Polyak–Ruppert, weight averaging, EMA of the weights | average of the *iterates*, not of the gradients |
| damping, Levenberg–Marquardt, trust region (in spirit) | $\mathbf H+\alpha\mathbf I$ |
| quasi-Newton, variable metric, secant method | $\mathbf M\approx\mathbf H^{-1}$ from differences of gradients |
| truncated Newton, Hessian-free, Newton–CG | CG on $\mathbf H\mathbf p=-\mathbf g$ with products only |
| fan-in, $n_{\rm in}$, $n^{[l-1]}$ | number of inputs of a unit |
| Glorot = Xavier; Kaiming = He | first name and family name of the same person |
| tangent propagation, double backpropagation, directional derivative penalty | $\lVert\mathbf J\boldsymbol\tau\rVert^2$ |
| distillation, model compression, teacher and student | fit the *function* of a large model |
| ablation, ceiling analysis, error analysis | what is each part worth? |

### Part 8 Formula Sheet

**Gradient through depth.** $\boldsymbol\delta^{[l]}=\mathbf D^{[l]}\mathbf W^{[l+1]\top}\mathbf D^{[l+1]}\cdots\mathbf W^{[L]\top}\mathbf D^{[L]}\nabla_{\mathbf a}\mathcal L$; for the sigmoid every entry of $\mathbf D$ is at most $\frac14$.

**Initialization.** tanh: $\mathrm{Var}(w)=\frac1{n_{\rm in}}$. ReLU: $\frac2{n_{\rm in}}$. Glorot: $\frac2{n_{\rm in}+n_{\rm out}}$. Output bias: $\mathrm{softmax}(\mathbf b)=$ class frequencies.

**L2.** Update $\mathbf W\leftarrow(1-\frac{\alpha\lambda}m)\mathbf W-\alpha\,\mathrm d\mathbf W$. With $\lambda'=\lambda/m$, on a quadratic:

$$
\tilde w_i=\frac{\lambda_i}{\lambda_i+\lambda'}w_i^*,\qquad\gamma=\sum_i\frac{\lambda_i}{\lambda_i+\lambda'},\qquad
\text{early stopping: }w_i^{(\tau)}=\big[1-(1-\epsilon\lambda_i)^\tau\big]w_i^*,\quad\lambda'\approx\frac1{\tau\epsilon}
$$

**L1**, diagonal Hessian: $\tilde w_i=\mathrm{sgn}(w_i^*)\max(\lvert w_i^*\rvert-\lambda'/H_{ii},0)$. **Max-norm:** $\mathbf w_j\leftarrow\mathbf w_j\min(1,c/\lVert\mathbf w_j\rVert)$.

**Dropout.** Train: $\mathbf a\leftarrow\mathbf a\odot\mathbf d/q$ with $q=\mathtt{keep\_prob}$. Test: nothing. **Ensemble of $k$ models:** $\frac vk+\frac{k-1}kc$.

**Soft weight sharing.** $\Omega=-\sum_i\ln\sum_j\pi_j\mathcal N(w_i\mid\mu_j,\sigma_j^2)$, $\;\partial\Omega/\partial w_i=\sum_j\gamma_j(w_i)(w_i-\mu_j)/\sigma_j^2$.

**Invariance.** $\Omega=\frac12\sum_n\lVert\mathbf J^{(n)}\boldsymbol\tau^{(n)}\rVert^2$. **FGSM:** $\mathbf x+\epsilon\,\mathrm{sgn}(\nabla_{\mathbf x}J)$; $\;\max_{\lVert\boldsymbol\eta\rVert_\infty\le\epsilon}\mathbf w^\top\boldsymbol\eta=\epsilon\lVert\mathbf w\rVert_1$.

**First-order methods.**

| Method | State | Step |
|---|---|---|
| momentum (Ng) | $\mathbf v\leftarrow\beta\mathbf v+(1-\beta)\mathbf g$ | $-\alpha\mathbf v$ |
| momentum (sum) | $\mathbf v\leftarrow a\mathbf v-\epsilon\mathbf g$ | $+\mathbf v$; terminal length $\epsilon\lVert\mathbf g\rVert/(1-a)$ |
| Nesterov | the same with $\mathbf g=\nabla J(\mathbf w+a\mathbf v)$ | $+\mathbf v$ |
| AdaGrad | $\mathbf r\leftarrow\mathbf r+\mathbf g\odot\mathbf g$ | $-\alpha\,\mathbf g/(\delta+\sqrt{\mathbf r})$ |
| RMSProp | $\mathbf s\leftarrow\beta_2\mathbf s+(1-\beta_2)\mathbf g\odot\mathbf g$ | $-\alpha\,\mathbf g/(\sqrt{\mathbf s}+\varepsilon)$ |
| Adam | both averages, $\hat{\mathbf v}=\frac{\mathbf v}{1-\beta_1^t}$, $\hat{\mathbf s}=\frac{\mathbf s}{1-\beta_2^t}$ | $-\alpha\,\hat{\mathbf v}/(\sqrt{\hat{\mathbf s}}+\varepsilon)$ |

**Rates on a quadratic.** Stable for $\alpha\lt2/\lambda_{\max}$. Best contraction per step: gradient descent $\frac{\kappa-1}{\kappa+1}$, momentum $\frac{\sqrt\kappa-1}{\sqrt\kappa+1}$. Memory of an average: about $\frac1{1-\beta}$ steps. Gradient noise: $\sigma/\sqrt B$. Decay: $\sum\alpha_k=\infty$, $\sum\alpha_k^2\lt\infty$.

**Second-order methods.** Newton $-\mathbf H^{-1}\mathbf g$; damped $-(\mathbf H+\alpha\mathbf I)^{-1}\mathbf g$; saddle-free $-\lvert\mathbf H\rvert^{-1}\mathbf g$; CG $\mathbf d_t=-\mathbf g_t+\beta_t\mathbf d_{t-1}$ with $\beta_t^{\rm FR}=\frac{\mathbf g_t^\top\mathbf g_t}{\mathbf g_{t-1}^\top\mathbf g_{t-1}}$; BFGS $\mathbf p=-\mathbf M\mathbf g$ with

$$
\mathbf M\leftarrow\Big(\mathbf I-\frac{\mathbf s\mathbf y^\top}{\mathbf y^\top\mathbf s}\Big)\mathbf M\Big(\mathbf I-\frac{\mathbf y\mathbf s^\top}{\mathbf y^\top\mathbf s}\Big)+\frac{\mathbf s\mathbf s^\top}{\mathbf y^\top\mathbf s},\qquad\mathbf M\mathbf y=\mathbf s .
$$

**Batch norm.** $u=\frac{z-\mu}{\sqrt{\sigma^2+\varepsilon}}$, $\tilde z=\gamma u+\beta$, $\;\bar z^{(j)}=\frac1s\big(\bar u^{(j)}-\frac1m\sum_i\bar u^{(i)}-u^{(j)}\frac1m\sum_iu^{(i)}\bar u^{(i)}\big)$. Test: running averages.

**Tuning.** $\alpha=10^r$; $\beta=1-10^r$; $1-0.95^N$. Gradient check: $\frac{\lVert\mathbf d^{\rm approx}-\mathbf d\rVert}{\lVert\mathbf d^{\rm approx}\rVert+\lVert\mathbf d\rVert}$, great below $10^{-7}$, alarming above $10^{-3}$.

**Strategy.** Avoidable bias = train − human. Variance = train-dev − train. Mismatch = dev − train-dev. Overfitting to dev = test − dev. $F_1=\frac{2PR}{P+R}$. Dev examples to see a difference $\Delta$ near error $p$ at two standard deviations: $n\approx8p(1-p)/\Delta^2$. Luck of the best of $K$ models: at most about $\sqrt{p(1-p)/n}\,\sqrt{2\ln K}$.

**Stale gradients.** Delay $d$ on curvature $\lambda$: stable for $\alpha\lambda\lt2\sin\frac{\pi}{2(2d+1)}$.

### Corrections to the source books used in this Part

I compared each of these places with the page or slide itself, not only with extracted text. The list is what I stumbled over, not a certificate for the rest. Later printings may have repaired some of it.

| Place | Printed | Should be |
|---|---|---|
| Bishop after (5.121) | $\lambda_1\to a^{1/2}\lambda_1$, $\lambda_2\to c^{-1/2}\lambda_2$ | $a^2\lambda_1$ and $c^{-2}\lambda_2$: the weights become $w/a$ and $cw$, and the penalty is quadratic |
| Bishop (5.132) and the display before it | $\frac12\{\cdots\}+(\boldsymbol\tau^\top\nabla y)^2$ | $\frac12$ also before the square, as in (5.134) on the next page |
| Bishop (5.133) | $y=\mathbb E[t\mid\mathbf x]+O(\xi)$ | $O(\xi^2)$: the linear term has mean zero. Only so may the first term be dropped |
| Bishop (5.142) | $(\mu_i-w_j)/\sigma_j^2$ | $(\mu_j-w_i)/\sigma_j^2$: the indices are exchanged |
| Bishop (5.147) | $\sum_i\{\pi_j-\gamma_j(w_i)\}$ | $\lambda\sum_i\{\cdots\}$, as in (5.142) and (5.143) |
| Goodfellow (8.29) | $\boldsymbol d_t=\nabla_{\boldsymbol\theta}J+\beta_t\boldsymbol d_{t-1}$ | $-\nabla_{\boldsymbol\theta}J+\beta_t\boldsymbol d_{t-1}$, as in Algorithm 8.9 |
| Goodfellow §8.6.3 | descent direction $\boldsymbol\rho_t=\boldsymbol M_t\boldsymbol g_t$, used with $+\epsilon^*\boldsymbol\rho_t$ in (8.33) | $\boldsymbol\rho_t=-\boldsymbol M_t\boldsymbol g_t$; otherwise a positive step climbs |
| Goodfellow Alg. 8.6 | $\boldsymbol v\leftarrow\alpha\boldsymbol v-\frac{\epsilon}{\sqrt{\boldsymbol r}}\odot\boldsymbol g$ | $\sqrt{\delta+\boldsymbol r}$, as in Alg. 8.5; else a zero gradient at the start divides by zero |
| Goodfellow after (7.51) | the error of the ensemble decreases *linearly* with its size | *inversely*: $v/k$ |
| Murphy (8.27)–(8.28) | $\mathbf B_{k+1}$ uses $\mathbf s_k=\boldsymbol\theta_k-\boldsymbol\theta_{k-1}$, $\mathbf y_k=\mathbf g_k-\mathbf g_{k-1}$ | $\boldsymbol\theta_{k+1}-\boldsymbol\theta_k$ and $\mathbf g_{k+1}-\mathbf g_k$; else the newest step is ignored |
| Murphy (8.30) | $\mathrm{NLL}(\mathbf w)+\lambda\mathbf w^\top\mathbf w$ | $\frac\lambda2\mathbf w^\top\mathbf w$, to match the gradient $\mathbf g+\lambda\mathbf w$ and the Hessian $\mathbf H+\lambda\mathbf I$ |
| Nielsen Ch. 3, overfitting | 97.86% is "only 1.53 percent higher" than 95.33% | $2.53$ |
| Course 3, W1 slide with six algorithms | average of D (5, 8, 7, 2): $5.25\%$ | $5.5\%$. (In my copy a white box hides the column; the number is in the text of the file.) |
| Course 3, W1 handout 9, scenario C | you cannot go below human level "otherwise the training set is overfitting" | human error is only an *upper bound* of Bayes error; see handout 10, scenario B |
| Course 3, W2 handout 2 | from $200\,000$ web and $10\,000$ app pictures: $205\,000$ web, $5000$ app; dev $5000$, test $5000$ | those are $220\,000$. Training $200\,000$ web $+\,5000$ app $=205\,000$; dev $2500$, test $2500$ |
| Course 3, W2 quiz, question 8 | dev error $14.3$; causes $4.1+8.0+2.2+1.0$ | the causes add to $15.3$: either they overlap or one number is wrong |

---

## Part 8 Mastery Exam

*Closed book, three hours and a half, calculator allowed. Write derivations in full. Questions 4 and 15 are the exit test of the syllabus. All numbers are recomputed in Blocks 22 and 23 after the last question.*

### Section A — Signals at the start

**Question 1 (unstable gradients).** A chain has ten sigmoid neurons, one per layer, $z_j=w_ja_{j-1}+b_j$. (a) Express $\frac{\partial C}{\partial b_1}\big/\frac{\partial C}{\partial b_{10}}$ as a product. (b) Bound it if all $\lvert w_j\rvert\le1$. (c) Now $w_j=100$ and all $z_j=0$. What does each pair contribute, and what do three pairs give? (d) "Then I choose the weights so that every pair is exactly 1." Why is this not a cure for the sigmoid?

> [!CHECKPOINT]
> **Answer 1.** (a) A push at $b_1$ passes $\sigma'(z_1)$, then for every later layer one weight and one slope; a push at $b_{10}$ passes only $\sigma'(z_{10})$. What follows is common to both. So the ratio is $\sigma'(z_1)\big[\prod_{j=2}^{9}w_j\sigma'(z_j)\big]w_{10}$.
>
> (b) It contains nine slopes, each at most $\frac14$, and nine weights, each at most 1: $\lvert\text{ratio}\rvert\le4^{-9}=3.8\times10^{-6}$.
>
> (c) $100\cdot\frac14=25$, and $25^3=15\,625$.
>
> (d) The slope depends on the same weight: $\lvert w\rvert\,\sigma'(wa+b)\ge1$ needs $\lvert w\rvert\ge4$ and holds only while the input $a$ stays in a window at most $0.45$ wide. This would have to be true in every layer, for every example, during the whole training. A unit with slope 1 on a half line has no such window.

**Question 2 (initialization).** (a) Derive $\mathrm{Var}(w)=2/n_{\rm in}$ for ReLU. Mark each place where you use an assumption. (b) A network has layers $1000\to500\to250$, all ReLU. Give both standard deviations by He, and the first by Glorot. (c) You use $1/n_{\rm in}$ by mistake in 30 ReLU layers. What happens to the size of the signal? (d) Generalize to the leaky ReLU with slope $c$ on the left. (e) Three classes have frequencies 0.7, 0.2, 0.1. How do you start the output biases?

> [!CHECKPOINT]
> **Answer 2.** (a) $z=\sum_jw_ja_j$. The weights are independent with mean zero, and independent of $\mathbf a$, so all mixed terms vanish: $\mathrm{Var}(z)=n_{\rm in}\mathrm{Var}(w)\,\mathbb E[a^2]$. The previous $z$ is symmetric around zero (symmetric weights, zero bias), so ReLU keeps exactly half of the second moment: $\mathbb E[a^2]=\frac12\mathrm{Var}(z^{\rm prev})$. Demand equal variances: $\frac12n_{\rm in}\mathrm{Var}(w)=1$.
>
> (b) $\sqrt{2/1000}=0.0447$ and $\sqrt{2/500}=0.0632$. Glorot: $\sqrt{2/1500}=0.0365$.
>
> (c) The variance halves in each layer, so the standard deviation falls by $2^{-15}=3\times10^{-5}$. The gradient that travels back suffers in the same way.
>
> (d) $\mathbb E[a^2]=\frac{1+c^2}2\mathbb E[z^2]$, so $\mathrm{Var}(w)=\frac{2}{(1+c^2)n_{\rm in}}$. For $c=1$ the unit is linear and we are back at $1/n_{\rm in}$.
>
> (e) $\mathbf b=\ln(0.7,0.2,0.1)=(-0.357,-1.609,-2.303)$, up to a common constant. With small weights the softmax then starts at the class frequencies.

### Section B — Regularization and invariance

**Question 3 (weight decay in the right coordinates).** Near its minimum a cost is quadratic with $\mathbf w^*=(4,2)$ and $\mathbf H=\begin{pmatrix}5&3\\3&5\end{pmatrix}$. Add $\frac{\lambda'}2\lVert\mathbf w\rVert^2$ with $\lambda'=2$. (a) Compute $\tilde{\mathbf w}$ through the eigenvectors. (b) Effective number of parameters? (c) The first weight lost 27.5%, the second only 5%. Does the penalty prefer the second weight? (d) Which $\lambda$ in Ng's notation is this for $m=500$, and what must you do with it when $m$ becomes 5000?

> [!CHECKPOINT]
> **Answer 3.** (a) Eigenvalues 8 and 2, with eigenvectors $(1,1)/\sqrt2$ and $(1,-1)/\sqrt2$. Coordinates of $\mathbf w^*$: $6/\sqrt2$ and $2/\sqrt2$. Factors $\frac8{10}$ and $\frac24$ give $4.8/\sqrt2$ and $1/\sqrt2$. Back: $\tilde{\mathbf w}=\frac12(4.8+1,\;4.8-1)=(2.9,\,1.9)$.
>
> (b) $0.8+0.5=1.3$.
>
> (c) No. The penalty knows no weights, only directions. The sum $w_1+w_2$ lies along the steep direction and loses 20%; the difference $w_1-w_2$ lies along the flat one and loses 50%. The single weights are mixtures of the two.
>
> (d) $\lambda=\lambda'm=1000$. To keep the same strength per example, $\lambda$ must grow with $m$, to $10\,000$. Whether you *want* the same strength is another question: with more data you usually need less.

**Question 4 (exit test: early stopping is L2).** (a) Prove the equivalence on a quadratic bowl and derive $\lambda'\approx1/(\tau\epsilon)$. State both approximations. (b) Take $\mathbf H$ and $\mathbf w^*$ of Question 3, $\epsilon=0.1$, five steps from zero. Compare the factors with those of $\lambda'=2$. Why is the agreement poor? (c) Repeat with $\mathbf H/100$. (d) Give Ng's objection and Goodfellow's defence in one sentence each.

> [!CHECKPOINT]
> **Answer 4.** (a) $\mathbf w^{(t)}-\mathbf w^*=(\mathbf I-\epsilon\mathbf H)(\mathbf w^{(t-1)}-\mathbf w^*)$. In eigen-coordinates and from $\mathbf w^{(0)}=0$: $w_i^{(\tau)}=[1-(1-\epsilon\lambda_i)^\tau]w_i^*$. L2 gives $\tilde w_i=[1-\frac{\lambda'}{\lambda_i+\lambda'}]w_i^*$. They agree if $(1-\epsilon\lambda_i)^\tau=(1+\lambda_i/\lambda')^{-1}$. Take logarithms and use $\ln(1+x)\approx x$ twice, for $\epsilon\lambda_i\ll1$ and for $\lambda_i/\lambda'\ll1$: $\tau\epsilon\lambda_i\approx\lambda_i/\lambda'$. The eigenvalue cancels.
>
> (b) $1/(\tau\epsilon)=2$, so the match should be $\lambda'=2$. Early stopping: $1-0.2^5=0.9997$ and $1-0.8^5=0.672$. L2: $0.8$ and $0.5$. But $\lambda_i/\lambda'$ is 4 and 1, not small. Both agree only in the order: the steep direction survives, the flat one is held back.
>
> (c) Eigenvalues $0.08$ and $0.02$. Early stopping: $0.0394$ and $0.00996$. L2: $0.0385$ and $0.00990$. Now the largest deviation is 2.3%.
>
> (d) Ng: one knob then changes the fit *and* the regularization, and I can no longer reason about them separately. Goodfellow: it tries many strengths in a single run and leaves the cost function untouched.

**Question 5 (L1, L2, walls).** $\mathbf H=\mathrm{diag}(4,1)$, $\mathbf w^*=(1,\,0.5)$, strength $\lambda'=0.6$. (a) Solve for the L1 and for the L2 penalty. (b) Explain in one sentence why only one of them gives a zero. (c) A unit has incoming weights $(3,4)$. Apply max-norm with $c=1$; then again to $(0.3,0.4)$. (d) Name one situation in which the wall is better than the spring.

> [!CHECKPOINT]
> **Answer 5.** (a) L1: thresholds $\lambda'/H_{ii}$ are $0.15$ and $0.6$, so $\tilde{\mathbf w}=(0.85,\,0)$. L2: $(\frac4{4.6},\,\frac{0.5}{1.6})=(0.870,\,0.313)$.
>
> (b) L1 pulls with constant force even at $w\to0$, while the pull of L2 fades in proportion to the weight.
>
> (c) Length 5: $(0.6,0.8)$. Length $0.5$: unchanged; the wall is not touched.
>
> (d) With a high learning rate: the wall stops the loop "large weights, large gradients, larger weights" and does not draw small weights to zero, where units die.

**Question 6 (dropout).** (a) Why does inverted dropout divide by `keep_prob`, and what would you have to do at test time without the division? (b) A logistic unit has weights $(2,-1)$, bias 0, input $(1,1)$ and keep probability $\frac12$ on the inputs. List the four sub-networks. Compute the renormalized geometric mean of their predictions, the arithmetic mean, and the prediction of one pass with halved weights. (c) A unit has the constant activation 3, `keep_prob = 0.75`. Variance of its value in training? (d) Five models, error variance 1, covariance 0.2: error of the average? (e) A colleague sees training accuracy 91% and dev accuracy 94% with dropout and suspects a leak. Your answer?

> [!CHECKPOINT]
> **Answer 6.** (a) So that the expected input of the next layer is the same in training and test: $\mathbb E[ad/k]=a$. Without it, multiply the outgoing weights by `keep_prob` at test time.
>
> (b) Logits $0,\,2,\,-1,\,1$, mean $0.5$. For two classes the renormalized geometric mean is the sigmoid of the *mean logit*: $\sigma(0.5)=0.622$. Halved weights: $\sigma(1-0.5)=0.622$, exactly the same. The arithmetic mean is $0.595$: another committee rule, another answer.
>
> (c) The value is 4 with probability 0.75, else 0: $0.75\cdot16-9=3$. In general $a^2\frac{1-k}k$.
>
> (d) $\frac15+\frac45\cdot0.2=0.36$.
>
> (e) Not necessarily. The training figure is measured with units missing, the dev figure with the full network. Measure the training accuracy once more in evaluation mode, then compare.

**Question 7 (invariance and attack).** (a) Expand the error under a random transformation with mean 0 and variance $\nu$ to second order, and show which term survives. (b) A linear classifier has $\mathbf w=(1,-2,0.5,3)$, $b=-1$, and an example $\mathbf x=(1,0,2,0.5)$ with label $+1$ and loss $\ln(1+e^{-\text{margin}})$. Compute margin and loss. (c) Construct the worst perturbation with $\lVert\boldsymbol\eta\rVert_\infty\le0.5$. New margin, new loss? (d) Smallest $\epsilon$ that changes the class? (e) Why does the same attack become easier for pictures with more pixels, if the average $\lvert w\rvert$ stays the same?

> [!CHECKPOINT]
> **Answer 7.** (a) With $y(\mathbf s)=y+\xi\,\boldsymbol\tau^\top\nabla y+\frac12\xi^2[\cdot]$ the squared error becomes $\frac12(y-t)^2+\xi(y-t)\boldsymbol\tau^\top\nabla y+\frac12\xi^2\{(\boldsymbol\tau^\top\nabla y)^2+(y-t)[\cdot]\}$. The linear term has mean zero. The factor $(y-\mathbb E[t\mid\mathbf x])$ is itself of order $\nu$ at the optimum, so the last term is of order $\nu^2$. What remains is $\nu\cdot\frac12(\boldsymbol\tau^\top\nabla y)^2$: tangent propagation.
>
> (b) $1+0+1+1.5-1=2.5$, loss $0.079$.
>
> (c) $\boldsymbol\eta=-0.5\,\mathrm{sgn}(\mathbf w)$, so $\mathbf x'=(0.5,\,0.5,\,1.5,\,0)$. The margin falls by $0.5\cdot\lVert\mathbf w\rVert_1=0.5\cdot6.5=3.25$ to $-0.75$; loss $1.137$.
>
> (d) $2.5/6.5=0.385$.
>
> (e) The damage is $\epsilon\lVert\mathbf w\rVert_1=\epsilon\,n\,\overline{\lvert w\rvert}$, linear in $n$, while the change of each pixel stays $\epsilon$.

### Section C — Optimization

**Question 8 (the canyon).** $J=\frac12(w_1^2+25w_2^2)$. (a) Largest stable learning rate? (b) Best constant rate and its contraction per step? (c) How many steps to reduce the distance by a factor 1000? (d) The best contraction with momentum? Which $\beta$ and $\epsilon$ reach it, in the summing form? (e) By the rate alone momentum should need $\ln1000/\ln1.5\approx17$ steps. Block 22 counts 26. Explain. (f) You replace batches of 64 by batches of 256. What happens to the noise, and what to the work?

> [!CHECKPOINT]
> **Answer 8.** (a) $2/25=0.08$. (b) $2/(25+1)=0.0769$; contraction $24/26=0.923$.
>
> (c) $\ln1000/\ln(26/24)=86.3$, so 87 steps.
>
> (d) $\frac{5-1}{5+1}=\frac23$, with $\beta=(\frac23)^2=\frac49$ and $\epsilon=\big(\frac2{5+1}\big)^2=\frac19$. (Per coordinate the iteration is $w_{t+1}=(1+\beta-\epsilon\lambda_i)w_t-\beta w_{t-1}$; complex or double roots have modulus $\sqrt\beta$.)
>
> (e) At exactly these constants both coordinates have a *double* root. The error then behaves like $(a+bt)\,(\frac23)^t$, and the factor $t$ costs some extra steps. Rates are statements about long runs.
>
> (f) The noise halves, the work per step is four times as large.

**Question 9 (averages and Adam).** (a) Derive the factor $1/(1-\beta^t)$. (b) Adam with default values sees the gradients $+4$ and then $-4$ for one weight. Compute the two steps. What do you learn? (c) The length of the first step without bias correction? (d) Two weights are both 1, but $\sqrt{\hat s}$ is 1 for the first and 0.01 for the second. Compare the shrinking caused by an L2 term in the gradient with that of AdamW. (e) Write Adam as a function of at most seven lines.

> [!CHECKPOINT]
> **Answer 9.** (a) $v_t=(1-\beta)\sum_{k\lt t}\beta^k\theta_{t-k}$. If all $\mathbb E[\theta]=\mu$, then $\mathbb E[v_t]=\mu(1-\beta)\frac{1-\beta^t}{1-\beta}=\mu(1-\beta^t)$.
>
> (b) Step 1: $\hat v=4$, $\hat s=16$: step $-0.001$. Step 2: $v=0.9\cdot0.4-0.4=-0.04$, $\hat v=-0.04/0.19=-0.211$, $\hat s=16$: step $+0.001\cdot0.211/4=+0.000053$. The contradiction nearly stops the walk: the mean cancels, while the scale $\sqrt{\hat s}$ remembers how large the gradients were.
>
> (c) $0.001\cdot0.4/\sqrt{0.016}=0.00316$, more than three times too long.
>
> (d) The L2 term $\lambda'w$ enters the average like any gradient and is divided by $\sqrt{\hat s}$: the second weight shrinks 100 times faster than the first, only because its gradients are small. AdamW multiplies both by the same $1-\alpha\lambda'$.
>
> (e) See `adam` in Block 22.

**Question 10 (a saddle).** $J=\frac12(4w_1^2-w_2^2)$ at $\mathbf w=(1,1)$. (a) Take one step each: gradient descent with $\alpha=0.1$; Newton; damped Newton with $\alpha=2$; saddle-free Newton. Evaluate $J$ after each. (b) Which method went to the wrong place, and what did it do along $w_2$? (c) Which damping guarantees a downhill direction? (d) Why are saddles the normal case in a million dimensions, and why are bad minima rare?

> [!CHECKPOINT]
> **Answer 10.** (a) $\mathbf g=(4,-1)$, $\mathbf H=\mathrm{diag}(4,-1)$, $J=1.5$ at the start.
>
> - Gradient descent: $(0.6,\,1.1)$, $J=0.115$.
> - Newton: $(0,0)$, $J=0$.
> - Damped: $\big(1-\frac46,\;1+\frac1{1}\big)=(0.333,\,2)$, $J=-1.778$.
> - Saddle-free: $(0,\,2)$, $J=-2$.
>
> (b) Newton. It jumped to the critical point, where the gradient is zero and every method stops. Along $w_2$ it walked *uphill*.
>
> (c) $\alpha\gt1=\lvert\lambda_{\min}\rvert$.
>
> (d) A minimum needs $n$ positive eigenvalues at once. And at high cost the signs are mixed, while near low cost they tend to be positive, so what minima there are tend to be good ones.

**Question 11 (conjugate gradients and BFGS by hand).** $J=\frac12\mathbf w^\top\mathbf H\mathbf w-\mathbf b^\top\mathbf w$ with $\mathbf H=\begin{pmatrix}4&1\\1&3\end{pmatrix}$, $\mathbf b=(1,2)$, start at 0. (a) Do two CG steps with exact line search. (b) Verify conjugacy. (c) Goodfellow prints $\boldsymbol d_t=\nabla J+\beta_t\boldsymbol d_{t-1}$. Show with your numbers that this direction climbs. (d) From $\mathbf M_0=\mathbf I$ make one BFGS update with the first step. Check the secant condition and compare $-\mathbf M_1\mathbf g_1$ with $\mathbf d_1$. (e) Why does nobody train a network with $10^8$ weights by BFGS?

> [!CHECKPOINT]
> **Answer 11.** (a) $\mathbf g_0=(-1,-2)$, $\mathbf d_0=(1,2)$, $\eta_0=\frac{5}{20}=0.25$, $\mathbf w_1=(0.25,\,0.5)$. $\mathbf g_1=(0.5,-0.25)$, $\beta_1=\frac{0.3125}{5}=0.0625$ (both formulas, since $\mathbf g_1^\top\mathbf g_0=0$), $\mathbf d_1=(-0.4375,\,0.375)$, $\eta_1=\frac4{11}$, $\mathbf w_2=(\frac1{11},\frac7{11})$. This is the exact minimum, after two steps in two dimensions.
>
> (b) $\mathbf H\mathbf d_1=(-1.375,\,0.6875)$ and $\mathbf d_0^\top\mathbf H\mathbf d_1=-1.375+1.375=0$.
>
> (c) $\mathbf g_1+\beta_1\mathbf d_0=(0.5625,\,-0.125)$ has slope $\mathbf g_1^\top(\cdot)=0.3125\gt0$. A positive step along it raises $J$.
>
> (d) $\mathbf s=(0.25,0.5)$, $\mathbf y=(1.5,1.75)$, $\mathbf y^\top\mathbf s=1.25$, $\mathbf M_1=\begin{pmatrix}0.6625&-0.425\\-0.425&0.65\end{pmatrix}$. $\mathbf M_1\mathbf y=(0.25,0.5)=\mathbf s$. And $-\mathbf M_1\mathbf g_1=(-0.4375,0.375)=\mathbf d_1$: with exact line searches on a quadratic, BFGS from $\mathbf M_0=\mathbf I$ walks the path of CG.
>
> (e) $\mathbf M$ would have $10^{16}$ entries. L-BFGS solves the memory problem, but $\mathbf y$ is a difference of two noisy gradients when the batches are small.

**Question 12 (batch norm).** One unit, batch $z=(1,3,5,7)$, $\gamma=2$, $\beta=1$, $\varepsilon=0$. (a) Compute $\tilde z$. (b) The loss is $J=\tilde z^{(1)}$. Compute all $\partial J/\partial z^{(j)}$, $\partial J/\partial\gamma$, $\partial J/\partial\beta$. (c) Which two sums must vanish, and why? (d) A layer has 64 inputs and 32 units. Trainable parameters with and without BN? (e) Every batch has mean 4. The running average starts at 0 with $\rho=0.9$. Its value after three batches? (f) Why does L2 on $\mathbf W$ not limit the capacity of this layer?

> [!CHECKPOINT]
> **Answer 12.** (a) $\mu=4$, $\sigma=\sqrt5$, $u=(-1.342,-0.447,0.447,1.342)$, $\tilde z=(-1.683,\,0.106,\,1.894,\,3.683)$.
>
> (b) $\bar u=(2,0,0,0)$, $\frac1m\sum\bar u=0.5$, $\frac1m\sum u\bar u=-0.671$. So $\bar z^{(j)}=\frac1{\sqrt5}(\bar u^{(j)}-0.5+0.671\,u^{(j)})=(0.268,\,-0.358,\,-0.089,\,0.179)$. $\partial J/\partial\gamma=u^{(1)}=-1.342$, $\partial J/\partial\beta=1$.
>
> (c) $\sum_j\bar z^{(j)}=0$ and $\sum_ju^{(j)}\bar z^{(j)}=0$. Shifting or stretching the whole batch does not change the output. (The second is exact only for $\varepsilon=0$.)
>
> (d) With: $64\cdot32+32+32=2112$, without bias. Without: $64\cdot32+32=2080$.
>
> (e) $4(1-0.9^3)=1.084$. Three batches are far too few for `eval()`.
>
> (f) $J(c\mathbf W)=J(\mathbf W)$: the length has no effect on the function. The penalty shortens $\mathbf W$, and this raises the effective learning rate $\alpha/\lVert\mathbf w\rVert^2$.

### Section D — Tuning and debugging

**Question 13 (search).** (a) How do you sample $\alpha\in[10^{-5},10^{-1}]$ and $\beta\in[0.9,0.999]$? (b) With which probability does $\alpha$ fall between $10^{-4}$ and $10^{-3}$, with your rule and with uniform sampling? (c) How many random runs give a 99% chance to hit the best 2% of the space? How does this depend on the number of hyperparameters? (d) A colleague spends 125 runs on a $5\times5\times5$ grid. What is wrong with it if only $\alpha$ matters? (e) The best value found is $\alpha=0.1$. Next step?

> [!CHECKPOINT]
> **Answer 13.** (a) $\alpha=10^r$ with $r\sim U(-5,-1)$; $\beta=1-10^r$ with $r\sim U(-3,-1)$.
>
> (b) One decade of four: 25%. Uniform: $0.0009/0.09999=0.9\%$.
>
> (c) $0.98^N\le0.01$, $N\ge\ln0.01/\ln0.98=227.9$, so 228. It does not depend on the dimension. (But "the best 2% of the space" may be less good in a badly chosen space.)
>
> (d) The grid tests only five values of $\alpha$, each 25 times. Random search would have tested 125.
>
> (e) The optimum sits at the edge of the range. Extend the range upward before you refine.

**Question 14 (gradient check and clinic).** (a) $J=\theta^4$ at $\theta=1$ with $\varepsilon=0.1$: two-sided and one-sided estimate? Explain the size of both errors. (b) In a network with three layers the check reports relative errors of $10^{-1}$ for $\mathbf W^{[1]},\mathbf b^{[1]},\mathbf W^{[2]},\mathbf b^{[2]}$ and $10^{-9}$ for $\mathbf W^{[3]},\mathbf b^{[3]}$. Where do you look? (c) Diagnose: (i) the same picture gets another prediction in each call; (ii) the prediction for a picture depends on the *other* pictures in the test batch; (iii) dev accuracy is 95%, and the phone app with the same weights reaches 60%; (iv) a model with six classes starts at cost 9; (v) the network cannot memorize ten examples.

> [!CHECKPOINT]
> **Answer 14.** (a) Two-sided $4.04$: error $\frac{\varepsilon^2}6J'''=\frac{0.01}6\cdot24=0.04$. One-sided $4.641$: error about $\frac\varepsilon2J''=0.6$ plus smaller terms.
>
> (b) Errors travel backward, so the highest wrong layer contains the bug: the computation of $\boldsymbol\delta^{[2]}$ from $\boldsymbol\delta^{[3]}$. The usual suspects are a missing $g'(\mathbf Z^{[2]})$ or a wrong factor $\mathbf W^{[3]\top}$. Everything from layer 3 upward is right.
>
> (c) (i) Dropout is still active. (ii) Batch norm still uses batch statistics. Both: `eval()` was forgotten. (iii) The pipelines differ, most often another normalization, cropping or colour order; feed one identical picture through both and compare layer by layer. (iv) $\ln6=1.79$ is expected; the start is confident and wrong, so the last weights are too large or the inputs are not normalized. (v) A bug or a hopeless learning rate; more data would only hide it.

### Section E — Strategy, tasks and scale

**Question 15 (exit test: diagnosis).** Four systems, errors in percent:

| | P | Q | R | S |
|---|---|---|---|---|
| human | 0 | 2 | 5 | 4 |
| training | 1 | 2.5 | 6 | 12 |
| train-dev | 1.5 | 9 | 6.4 | 12.5 |
| dev | 10 | 9.5 | 6.6 | 18 |
| test | 10.5 | 9.8 | 11 | 18.3 |

(a) Name the main problem of each. (b) For P, propose two sensible next actions, and one popular action that would be a waste. (c) The team of S switches off all regularization and trains longer: training 5, train-dev 11. Was that a failure? (d) Somebody computed only training and dev error for P and called it "variance 9". What was missing?

> [!CHECKPOINT]
> **Answer 15.** (a) P: **data mismatch**, 8.5, against bias 1 and variance 0.5. Q: **variance**, 6.5. R: **overfitting to the dev set**, 4.4. S: **avoidable bias**, 8, and in second place mismatch, 5.5.
>
> (b) First, look at about 100 wrong dev examples and find out *how* dev differs from training. Second, bring training closer to dev: collect such data, or synthesize what the analysis found, with much variety. A waste: more data from the *training* distribution, or more dropout. Both treat variance, which is 0.5.
>
> (c) No. Avoidable bias fell from 8 to 1. The variance rose from 0.5 to 6 and is now the next problem, with its own tools. Train-dev error went from 12.5 to 11 on the way. That is the normal order of work.
>
> (d) A train-dev set. Between training and dev two things change at once, the examples and the distribution.

**Question 16 (one number, enough examples, the right work).** (a) Three classifiers have precision and recall A (90, 80), B (99, 70), C (85, 85), and need 40, 60 and 300 ms. The limit is 100 ms. Which one do you choose? (b) Dev error is 8%. Of 200 wrong examples 90 are night pictures, 50 fog, 24 wrong labels, 36 others. Ceilings? (c) Night costs six weeks, fog two, labels half a week. In which order do you work? What is special about the labels? (d) How many dev examples do you need to see a difference of half a point near 5% error, at two standard deviations? (e) A model with 3% error lets offensive pictures through, one with 5% does not, and everyone prefers the second. What do you change?

> [!CHECKPOINT]
> **Answer 16.** (a) $F_1=84.7,\;82.0,\;85.0$. C is best but too slow: time is a satisficing metric. Choose A.
>
> (b) Night $3.6$ points, fog $2.0$, labels $0.96$, others $1.44$.
>
> (c) Points per week, at most: labels $1.9$, fog $1.0$, night $0.6$. So fog before night, although night is the larger class. The labels are different in kind: repairing them does not improve the product, it improves the *measurement*. Half a week is well spent if errors of one point decide between models. Repair dev **and** test, and look also at examples the model got right.
>
> (d) $8\cdot0.05\cdot0.95/0.005^2=15\,200$ on independent sets; on the same examples, comparing in pairs, fewer.
>
> (e) The metric, not the model. Weight offensive errors, for example by 10, and only then optimize again.

**Question 17 (the talking mirror).** You build a speech-operated car mirror. You have 500 000 clips of general speech and 20 000 from the mirror. (a) Propose a split. (b) After training you measure:

| | general speech | mirror speech |
|---|---|---|
| human | 4 | 6 |
| trained on | 7 | not measured |
| not trained on | 10 | 12 |

Compute bias, variance and mismatch. A colleague wants to spend the next month on making the training data sound more like cars. Do you agree? (c) The colleague has one hour of car noise and 10 000 hours of clean speech. What is the danger, and how would you notice it? (d) Someone cut the train-dev set out of the mirror data. Which gap has become meaningless?

> [!CHECKPOINT]
> **Answer 17.** (a) Training: 500 000 general and 10 000 mirror clips. Dev 5000 and test 5000, *mirror only*. From the shuffled training data cut off a train-dev set of a few thousand clips.
>
> (b) Bias $7-4=3$, variance $10-7=3$, mismatch $12-10=2$. But mirror speech is also 2 points harder *for people*. The distance to the human is 6 on both sides, $10-4$ and $12-6$. The mismatch is fully explained by the harder task, and nothing suggests that the network suffers from the change of distribution. So work on bias and variance first. (The empty cell would help to confirm it.)
>
> (c) The hour would be repeated 10 000 times. The network can memorize it, although each clip sounds perfect to you. You notice it when the error on *synthetic* clips falls and the error on real mirror clips with other noise does not. Cure: many different hours of noise.
>
> (d) Variance. Train-dev minus training now mixes new examples with a new distribution, and the mismatch looks like zero.

**Question 18 (tasks and machines).** (a) Transfer or not? (i) A million photographs, then 500 skin images. (ii) 2000 skin images, then a million photographs. (iii) A million photographs, then 300 recordings of heart sounds. (b) $\hat{\mathbf y}=(0.8,0.3,0.6,0.1)$, $\mathbf y=(1,?,0,0)$. Loss with the correct mask? (c) Give a case in which two steps beat end-to-end learning, and the reason in terms of data. (d) Three workers have 64, 64 and 32 examples and mean gradients 1, 2 and 6 for some weight. The parameter server averages the three numbers. Error? (e) Your asynchronous workers deliver gradients that are one step old. What happens to the largest stable learning rate? (f) A cascade: stage 1 costs 1 and lets 8% of the windows pass, stage 2 costs 50. The recalls are 0.99 and 0.95. Mean cost, total recall?

> [!CHECKPOINT]
> **Answer 18.** (a) (i) Yes: same kind of input, much more data in the source. Freeze the trunk, train a new head, then perhaps fine-tune the top. (ii) Pointless: the target has more data than the source. (iii) No: photographs and raw sound share no low-level features. (If you turn the sound into spectrogram pictures the inputs become comparable; then try it, against training from scratch.)
>
> (b) $-\frac13(\ln0.8+\ln0.4+\ln0.9)=0.415$. Dividing by 4 would silently punish well-labelled examples more than others.
>
> (c) Turnstile with face recognition: "find the face" and "are these two faces the same" both have millions of examples, but few pairs of camera picture and identity exist. Or the age of a child from an X-ray: bones first, then a table.
>
> (d) It obtains 3. Correct is the mean weighted by the number of examples: $(64+128+192)/160=2.4$. The small shard got too much influence.
>
> (e) It halves: from $\alpha\lambda\lt2$ to $\alpha\lambda\lt1$.
>
> (f) $1+0.08\cdot50=5$ per window, a tenth of 50. Recall $0.99\cdot0.95=0.94$: recalls multiply.

### Check the arithmetic

```python
# Block 22 — the arithmetic of the Mastery Exam, questions 1 to 9
import numpy as np
from numpy.linalg import solve, norm
np.set_printoptions(precision=4, suppress=True)
I, sig = np.eye(2), lambda z: 1 / (1 + np.exp(-z))

print("Q1  bound", 0.25**9, "  exploding", (100 / 4)**3)
print("Q2  He", np.sqrt([2/1000, 2/500]), " Glorot", np.sqrt([2/1500]),
      " bias", np.log([.7, .2, .1]))
H, ws = np.array([[5., 3], [3, 5]]), np.array([4., 2])
print("Q3  L2:", solve(H + 2*I, H @ ws), " effective parameters", 8/10 + 2/4)
for scale in (1, 0.01):
    w = np.zeros(2)
    for _ in range(5): w -= 0.1 * scale * H @ (w - ws)
    print(f"Q4  H x {scale}: 5 steps {w}, L2 {solve(scale*H + 2*I, scale*H @ ws)}")
z = np.array([0., 2, -1, 1])                            # logits of the four sub-networks
print("Q6  geometric", sig(z.mean()).round(4), " arithmetic", sig(z).mean().round(4))
w, x = np.array([1, -2, .5, 3]), np.array([1, 0, 2, .5])
for name, u in (("clean", x), ("attacked", x - 0.5 * np.sign(w))):
    print(f"Q7  {name}: margin {w @ u - 1:.2f}, loss {np.log1p(np.exp(1 - w @ u)):.4f}")

def steps(update, tol=1e-3):                            # Q8: curvatures 1 and 25
    w, v, k = np.ones(2), np.zeros(2), 0
    while norm(w) > tol * np.sqrt(2): w, v, k = *update(w, v), k + 1
    return k
h = np.array([1., 25])
heavy = lambda w, v: (w + 4/9*v - h*w/9, 4/9*v - h*w/9)
print("Q8  steps: gradient descent", steps(lambda w, v: (w - h*w/13, v)),
      " momentum", steps(heavy))

def adam(w, grad, T, lr=1e-3, b1=.9, b2=.999, eps=1e-8):
    v = s = 0
    for t in range(1, T + 1):
        g = grad(t); v = b1*v + (1 - b1)*g; s = b2*s + (1 - b2)*g*g
        w = w - lr * v/(1 - b1**t) / (np.sqrt(s/(1 - b2**t)) + eps)
    return w
flip = lambda t: 4 * (-1)**(t + 1)                      # gradients +4, -4, +4, ...
print("Q9  Adam after 1 and 2 steps:", [f"{adam(0., flip, T):.3e}" for T in (1, 2)])
```

```text
Q1  bound 3.814697265625e-06   exploding 15625.0
Q2  He [0.0447 0.0632]  Glorot [0.0365]  bias [-0.3567 -1.6094 -2.3026]
Q3  L2: [2.9 1.9]  effective parameters 1.3
Q4  H x 1: 5 steps [3.6714 2.3267], L2 [2.9 1.9]
Q4  H x 0.01: 5 steps [0.1281 0.1081], L2 [0.1253 0.1055]
Q6  geometric 0.6225  arithmetic 0.5952
Q7  clean: margin 2.50, loss 0.0789
Q7  attacked: margin -0.75, loss 1.1369
Q8  steps: gradient descent 87  momentum 26
Q9  Adam after 1 and 2 steps: ['-1.000e-03', '-9.474e-04']
```

```python
# Block 23 — the arithmetic of the Mastery Exam, questions 10 to 18
import numpy as np
np.set_printoptions(precision=4, suppress=True)
I = np.eye(2)

d, g = np.array([4., -1]), np.array([4., -1])           # Q10: diag(H), gradient at (1,1)
for name, q in (("gradient", 10), ("Newton", d), ("damped", d + 2), ("|H|", abs(d))):
    w = 1 - g / q
    print(f"Q10 {name:<9} -> {w}, J = {(d @ w**2) / 2:+.3f}")

A, b, w0 = np.array([[4., 1], [1, 3]]), np.array([1., 2]), np.zeros(2)
g0 = A @ w0 - b;  d0 = -g0;  w1 = w0 + (g0 @ g0) / (d0 @ A @ d0) * d0;  g1 = A @ w1 - b
d1 = -g1 + (g1 @ g1) / (g0 @ g0) * d0;  w2 = w1 - (g1 @ d1) / (d1 @ A @ d1) * d1
s, y = w1 - w0, g1 - g0;  V = I - np.outer(y, s) / (y @ s)
M = V.T @ V + np.outer(s, s) / (y @ s)
print("Q11 CG:", w1, d1, w2)
print("    BFGS: -M g =", -M @ g1, "  secant holds:", np.allclose(M @ y, s))
print("    slope along the printed direction g + beta d:", g1 @ (g1 + d0 / 16))

z = np.array([1., 3, 5, 7])
f = lambda z: (2 * (z - z.mean()) / z.std() + 1)[0]     # Q12: J = first output
print("Q12", 2*(z - 4)/np.sqrt(5) + 1,
      " dJ/dz", np.array([(f(z+e) - f(z-e))/2e-5 for e in 1e-5*np.eye(4)]))
print("Q13", round((1e-3 - 1e-4)/(1e-1 - 1e-5), 4), np.ceil(np.log(.01)/np.log(.98)))
print("Q14", round((1.1**4 - .9**4)/.2, 4), round((1.1**4 - 1)/.1, 4))
F1 = lambda p, r: 2*p*r/(p + r)
print("Q16", np.round([F1(90, 80), F1(99, 70), F1(85, 85)], 1),
      8*np.array([50, 90, 24])/200, round(8 * .05 * .95 / .005**2))
print("Q18", round(-np.log([.8, .4, .9]).sum() / 3, 4),
      np.dot([1, 2, 6], [64, 64, 32]) / 160, .99 * .95)
```

```text
Q10 gradient  -> [0.6 1.1], J = +0.115
Q10 Newton    -> [0. 0.], J = +0.000
Q10 damped    -> [0.3333 2.    ], J = -1.778
Q10 |H|       -> [0. 2.], J = -2.000
Q11 CG: [0.25 0.5 ] [-0.4375  0.375 ] [0.0909 0.6364]
    BFGS: -M g = [-0.4375  0.375 ]   secant holds: True
    slope along the printed direction g + beta d: 0.3125
Q12 [-1.6833  0.1056  1.8944  3.6833]  dJ/dz [ 0.2683 -0.3578 -0.0894  0.1789]
Q13 0.009 228.0
Q14 4.04 4.641
Q16 [84.7 82.  85. ] [2.   3.6  0.96] 15200
Q18 0.4149 2.4 0.9405
```

### Scoring yourself

| Result | What to do next |
|---|---|
| Q4 and Q15 perfect, at least 12 others solid | go to Part 9 |
| Q4 shaky | rotate to eigenvectors by hand for a $2\times2$ matrix of your own, until it bores you; Parts 9 to 11 assume it |
| Q15–Q17 weak | reread P8.8 with an error table from your *own* project; made-up tables teach less |
| Q1–Q2 weak | return to P8.1; without it the skip connections of Part 9 and the gates of Part 10 will look like magic |
| Q3, Q5–Q7 weak | redo P2.2 and P2.11 first, then P8.2 |
| Q8–Q9 weak | implement SGD, momentum and Adam on the canyon of the figure, and change one number at a time |
| Q10–Q11 weak | not urgent for deep learning practice; repeat P8.5 before you use L-BFGS for a CRF or a logistic regression |
| Q12 weak | derive the backward pass of batch norm once on an empty sheet; layer norm in Part 10 is the same with the axes exchanged |
| Q13–Q14 weak | plant a bug in the network of Part 7 and let a friend find it with P8.7 |

---

## Where we go next

Part 7 told us what a network *can* do. This Part told us how to get it there: start so that the signal survives, walk with a memory and a step size for each coordinate, flatten the ground, hold back what the data do not insist on, and subtract five numbers before you decide what to do next week. You can now take a dense network, any dense network, and make it train.

But look at the bill. A picture of $1000\times1000$ pixels in three colours has three million inputs. One dense layer with 1000 units on top of it has **three billion weights**. No amount of dropout will save it. And it is not only expensive, it is foolish: the network must learn *separately*, for every place in the picture, what an edge looks like. In P8.3 we saw the consequence. Digits shifted by a single pixel dropped our accuracy from 0.89 to 0.37, and tangent propagation bought back only a part.

There were four ways to teach an invariance. We have used two, augmentation and a penalty, and mentioned a third, better features. **Part 9** is the fourth: *build it into the architecture*. If the same small detector slides over the whole picture, a shift of the input becomes a shift of the output, for free, and three billion weights become a few hundred. This is the convolution. From it we will build LeNet, VGG, Inception and ResNet, whose skip connections are the most elegant answer to the whispering line of P8.1. Then we go from "is there a cat?" to "where is it?" (detection), to "which pixels are cat?" (segmentation), and to "is this the same person?" (face verification).

Everything from this Part comes along: He initialization, batch norm after every convolution, momentum with decay, augmentation, transfer from a big network to your small data set.

You have learned to ask: *how do I make it learn, and what should I repair next?* Now we ask: *what does the network not have to learn, because we already know it?*
