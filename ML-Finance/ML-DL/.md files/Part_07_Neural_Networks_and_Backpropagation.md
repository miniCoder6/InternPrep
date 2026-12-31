# Part 7 — Neural Networks and Backpropagation

*Unified from Nielsen (Ch. 1–5), Goodfellow–Bengio–Courville (§1.2, Ch. 6, §15.5), Bishop (§5.1–5.4, 5.6–5.7), Murphy (§16.5, §28.1, §28.3.1), Mitchell (§4.1–4.7, §6.5), Bengio's* Learning Deep Architectures for AI *(§2, §4.1) and Andrew Ng's Course 1,* Neural Networks and Deep Learning *(weeks 1–4: slides, quizzes and labs).*

---

## Before we begin

For six Parts a human being stood between the data and the model. In Part 2 you chose the basis functions $\boldsymbol\phi(\mathbf x)$. In Part 3 you chose the kernel. In Part 4 you chose which questions a tree may ask. The learning algorithm then found the best weights *for the features you had already picked*. When the features were good, a straight line was enough. When they were bad, nothing helped.

This Part removes the human. **What if the features themselves were learned?**

The change fits on one line. A linear model computes $\mathbf w^\top\boldsymbol\phi(\mathbf x)$ with $\boldsymbol\phi$ fixed. A neural network computes $\mathbf w^\top\boldsymbol\phi(\mathbf x;\boldsymbol\theta)$ and trains $\boldsymbol\theta$ as well. Everything else in this Part is a consequence: the loss stops being convex, the gradient needs a clever algorithm, and the class of functions we can represent becomes, in a precise sense, everything.

> [!INTUITION]
> Think of a newspaper. Reporters in the first room turn raw events into notes. Editors in the second room never see the events; they see the notes, and turn them into stories. The editor-in-chief sees only stories, and decides on the front page.
>
> When the front page is wrong, the chief does not rewrite the notes. The chief tells each editor how much *their* story contributed to the mistake. Each editor passes the blame on to the reporters, in proportion to how much each note was used. **That is backpropagation**: blame, travelling backward along the same wires that carried the information forward.

**What I assume.** The chain rule, Jacobians and matrix derivatives (P1.5); maximum likelihood and MAP (P1.7); cross-entropy and KL divergence (P1.4); the exponential family and GLMs (P1.8, P2.8); logistic and softmax regression (P2.6); the perceptron (P2.4); the Laplace approximation and evidence (P1.9, P2.3, P2.7); mixtures of Gaussians (P5.2). Gradient descent with a fixed learning rate is enough here. Better optimizers, initialization schemes and regularizers are the business of Part 8.

**What you should be able to do at the end** (the exit test from the syllabus):

1. Derive all four backpropagation equations.
2. Show that $\boldsymbol\delta^{[L]}=\mathbf a^{[L]}-\mathbf y$ for a softmax output with cross-entropy.
3. Implement a two-layer network in NumPy that passes a gradient check.

### The map of the territory

```mermaid
flowchart LR
    A["<b>P7.1</b><br/>One neuron<br/>and the XOR wall"] --> B["<b>P7.2</b><br/>Layers, shapes,<br/>symmetry"]
    B --> C["<b>P7.3</b><br/>Activations,<br/>outputs, losses"]
    C --> D["<b>P7.4</b><br/>Backpropagation"]
    D --> E["<b>P7.5</b><br/>Curvature:<br/>Jacobian, Hessian"]
    C --> F["<b>P7.6</b><br/>Universal<br/>approximation"]
    F --> G["<b>P7.7</b><br/>Why depth"]
    E --> H["<b>P7.8</b><br/>Probabilistic<br/>networks"]
    D --> I["<b>P7.9</b><br/>Laboratory"]
    G --> I

    classDef model fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef learn fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef power fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef lab fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,B,C model
    class D,E learn
    class F,G,H power
    class I lab
```

| Module | Question it answers |
|---|---|
| **P7.1** From neuron to network | Why is one neuron not enough, and why is one more layer? |
| **P7.2** Layers, shapes, symmetry | How do I write a whole network, for a whole batch, in two lines without a shape bug? |
| **P7.3** Activations, outputs, losses | Which nonlinearity inside, which output unit, which loss, and why do they come in pairs? |
| **P7.4** Backpropagation | How do I get a million derivatives for the price of two function evaluations? |
| **P7.5** Jacobians and Hessians | What can I know about curvature without ever storing it? |
| **P7.6** Universal approximation | What can a network represent at all? |
| **P7.7** Why depth matters | If one hidden layer suffices, why build ten? |
| **P7.8** Probabilistic networks | What if one input has several right answers, or the network should say "I do not know"? |
| **P7.9** Laboratory | Can I build all of it with NumPy alone? |

### Notation, and a phrasebook for this Part

From here to Part 12 we use **Ng's column convention**. One example is one **column**. Superscript $[l]$ names a layer, superscript $(i)$ names an example.

$$
\mathbf X=\begin{pmatrix}|&&|\\ \mathbf x^{(1)}&\cdots&\mathbf x^{(m)}\\ |&&|\end{pmatrix}\in\mathbb R^{n_x\times m},\qquad\mathbf A^{[0]}=\mathbf X,
$$

$$
\mathbf Z^{[l]}=\mathbf W^{[l]}\mathbf A^{[l-1]}+\mathbf b^{[l]},\qquad
\mathbf A^{[l]}=g^{[l]}(\mathbf Z^{[l]}),\qquad l=1,\dots,L .
$$

$\mathcal L$ is the loss of one example, $J=\frac1m\sum_i\mathcal L^{(i)}$ the cost of the batch, and $\boldsymbol\delta^{[l]}=\partial\mathcal L/\partial\mathbf z^{[l]}$ the **error signal** of layer $l$.

| Idea | This guide (Ng) | Nielsen | Bishop | Murphy | Goodfellow et al. | Mitchell |
|---|---|---|---|---|---|---|
| pre-activation | $\mathbf z^{[l]}$ | $z^l$ | $a_j$ | $a_{nj}$, $b_{nk}$ | $\boldsymbol a^{(l)}$ | $net_j$ |
| activation | $\mathbf a^{[l]}$ | $a^l$ | $z_j=h(a_j)$ | $z_{nj}$ | $\boldsymbol h^{(l)}$ | $o_j$ |
| weights | $\mathbf W^{[l]}$ | $w^l$ | $w^{(l)}_{ji}$ | $\mathbf V,\mathbf W$ | $\boldsymbol W^{(l)}$ | $w_{ji}$ |
| error signal | $\boldsymbol\delta^{[l]}$, `dZ` | $\delta^l$ | $\delta_j$ | $\delta^v_{nj},\delta^w_{nk}$ | gradient $\boldsymbol g$ | $\delta_j$, **opposite sign** |
| examples | $m$, columns | $n$, one $x$ at a time | $N$, rows | $N$, rows | $m$, rows | $D$ |
| learning rate | $\alpha$ | $\eta$ | $\eta$ | $\eta$ | $\epsilon$ | $\eta$ |
| target | $\mathbf y$ | $y(x)$ | $\mathbf t$ | $\mathbf y$ | $\boldsymbol y$ | $t$ |

> [!PITFALL]
> **Four traps of vocabulary, each of which has cost somebody an evening.**
>
> - Bishop's $a$ is our $z$, and Bishop's $z$ is our $a$. The two letters are exactly exchanged.
> - Mitchell defines $\delta_j=-\partial E/\partial net_j$, so his updates carry a plus sign where ours carry a minus.
> - A "two-layer network" has two layers of *weights* (Bishop, Ng). Older texts count the input too and call the same thing three-layer.
> - $\alpha$ is the learning rate in Ng and in P7.1–P7.4. In P7.8 it is the prior precision of the weights, as in Bishop. The two never meet in one formula.

---

## P7.1 — From the Biological Neuron to the Multilayer Network

### Step 1 — Intuition

Suppose you must decide whether to go to a cheese festival (Nielsen's example). Three facts matter: is the weather good, does your friend come, is there a train? Weather matters most, so it gets weight 6; the others get weight 2. You go if the total reaches 5. With this threshold only the weather counts. Lower the threshold to 3 and you go also when the friend comes *and* the train runs. Weights say **what you care about**. The threshold says **how easily you are persuaded**.

That is one neuron. It weighs evidence and draws one line. Now two questions decide the history of our subject. *Which decisions cannot be made by one weighing?* And *can a machine find the weights by itself?*

> [!INTUITION]
> One neuron asks one question of the world: "on which side of this line are you?" Some truths are not on a side of any line. "Exactly one of the two switches is on" is such a truth. To see it you must first ask two simpler questions, and then ask a question *about the answers*. A question about answers is a second layer.

### Step 2 — Visual mental model

Put the four inputs of XOR on the corners of a square. The corners $(0,1)$ and $(1,0)$ belong to class 1; $(0,0)$ and $(1,1)$ belong to class 0. The two classes sit on opposite diagonals. A line can cut off one corner, or separate two neighbouring corners from the other two. It can never separate a diagonal.

```text
      input space x                        hidden space h = (h1, h2)

  x2                                   h2
   1 |  1 ------- 0                     1 |              0  <- (1,1) went here
     |  |         |        layer 1        |
     |  |         |       ========>       |       1   <- (0,1) AND (1,0), glued
   0 |  0 ------- 1                     0 |  0 ------ 1 ------ 2    h1
        0         1    x1                  ^ (0,0)
   no line separates                       one line separates
```

The first layer does not classify. It **moves the points**. It folds the square so that the two class-1 corners land on the same spot, and then one line is enough. Keep this picture. Every hidden layer in this book does the same thing with more dimensions: it moves the data until the next layer finds the problem easy.

### Step 3 — Full development

#### The biological numbers

Mitchell's figures are worth remembering, because they set the terms of the analogy. The human brain has about $10^{11}$ neurons, each connected on average to $10^4$ others. A neuron switches in about $10^{-3}$ s; a transistor of his day needed $10^{-10}$ s. Yet you recognize your mother in about $10^{-1}$ s. In that time a chain of neurons can fire at most a few hundred times in sequence. So whatever the brain does, it does it in **few sequential steps and with enormous parallelism, on representations spread over many units**.

The analogy ends there. Real neurons fire timed spikes, not real numbers, and nobody has found the brain's backward pass. Goodfellow is firm about this: neuroscience is a source of inspiration, not a rigid guide. Take from biology the idea of many simple units, and take everything else from calculus.

#### Generation 1: McCulloch and Pitts (1943)

The first formal neuron takes binary inputs and fires if enough of them are active:

$$
y=\mathbb 1\Big[\sum_j w_jx_j\ge\theta\Big].
$$

A human sets the weights. The point of the paper was logical, not statistical: networks of such units can compute any logical expression.

#### Generation 2: Rosenblatt's perceptron (1958)

Rosenblatt let the machine set the weights. Move the threshold to the other side and call it a **bias**, $b=-\theta$:

$$
\hat y=\mathbb 1[\mathbf w^\top\mathbf x+b\gt0],\qquad \mathbf w\leftarrow\mathbf w+\alpha(y-\hat y)\mathbf x,\qquad b\leftarrow b+\alpha(y-\hat y).
$$

The weights change only after a mistake. We proved in P2.4 that if a separating line exists, this rule finds one after finitely many mistakes. If none exists, it never stops.

What can one perceptron do? With inputs in $\{0,1\}$:

| Function | $w_1$ | $w_2$ | $b$ | Values at $(0,0),(0,1),(1,0),(1,1)$ of $\mathbf w^\top\mathbf x+b$ |
|---|---|---|---|---|
| AND | $1$ | $1$ | $-1.5$ | $-1.5,\,-0.5,\,-0.5,\,+0.5$ |
| OR | $1$ | $1$ | $-0.5$ | $-0.5,\,+0.5,\,+0.5,\,+1.5$ |
| NAND | $-2$ | $-2$ | $3$ | $+3,\,+1,\,+1,\,-1$ |
| XOR | impossible | | | |

NAND alone is a universal gate: every digital circuit can be built from it. So *networks* of perceptrons can compute anything a circuit can (Nielsen builds a half-adder this way). The missing piece was never what networks can represent. It was how to train them.

#### The XOR wall: two proofs

> [!MATH]
> **Theorem.** No $w_1,w_2,b$ satisfy $\operatorname{sign}(w_1x_1+w_2x_2+b)=$ XOR on the four corners.
>
> **Proof by adding.** The four corners demand
>
> $$b\le0,\qquad w_2+b\gt0,\qquad w_1+b\gt0,\qquad w_1+w_2+b\le0 .$$
>
> Add the two middle ones: $w_1+w_2+2b\gt0$. Add the two outer ones: $w_1+w_2+2b\le0$. Contradiction. $\blacksquare$
>
> **Proof by geometry.** Both classes contain the point $(\tfrac12,\tfrac12)$ in their convex hull: it is the midpoint of $(0,1),(1,0)$ and also of $(0,0),(1,1)$. A line that separates two sets separates their convex hulls. These hulls meet. $\blacksquare$

Ask least squares instead, and it answers with a shrug. The best linear fit to XOR is $w_1=w_2=0$, $b=\tfrac12$: predict one half everywhere (Goodfellow §6.1; verified in the code below). In Minsky and Papert's book *Perceptrons* (1969) this example grew into a theory. Parity of $d$ bits, of which XOR is the case $d=2$, and connectedness of a figure defeat any perceptron whose feature detectors each look at a few pixels only. They were right about single layers. The field heard "about neural networks", and funding dried up for a decade.

#### One hidden layer solves it

**By logic.** XOR is "at least one, but not both":

$$
x_1\oplus x_2=(x_1\ \mathrm{OR}\ x_2)\ \mathrm{AND}\ (x_1\ \mathrm{NAND}\ x_2).
$$

Two perceptrons in the first layer, one in the second. Done. The argument generalizes. Any Boolean function is an OR of ANDs, one AND per input row where it equals 1, so **every Boolean function has a two-layer threshold network**. In the worst case it needs exponentially many units. Remember that remark; P7.7 lives on it.

**By rectified linear units** (Goodfellow §6.1). In our column convention take

$$
\mathbf W^{[1]}=\begin{pmatrix}1&1\\1&1\end{pmatrix},\quad \mathbf b^{[1]}=\begin{pmatrix}0\\-1\end{pmatrix},\quad \mathbf W^{[2]}=\begin{pmatrix}1&-2\end{pmatrix},\quad b^{[2]}=0,\qquad g(z)=\max(0,z).
$$

| $\mathbf x^\top$ | $\mathbf z^{[1]\top}=(x_1+x_2,\;x_1+x_2-1)$ | $\mathbf a^{[1]\top}$ | $\hat y=a_1-2a_2$ |
|---|---|---|---|
| $(0,0)$ | $(0,-1)$ | $(0,0)$ | $0$ |
| $(0,1)$ | $(1,0)$ | $(1,0)$ | $1$ |
| $(1,0)$ | $(1,0)$ | $(1,0)$ | $1$ |
| $(1,1)$ | $(2,1)$ | $(2,1)$ | $0$ |

Rows two and three are identical after the first layer. That is the fold in the picture.

> [!KEY]
> **Without a nonlinearity, depth is an illusion.** If $g(z)=z$, then
>
> $$\mathbf W^{[2]}(\mathbf W^{[1]}\mathbf x+\mathbf b^{[1]})+\mathbf b^{[2]}=(\mathbf W^{[2]}\mathbf W^{[1]})\mathbf x+(\mathbf W^{[2]}\mathbf b^{[1]}+\mathbf b^{[2]}),$$
>
> one linear map again. A hundred linear layers are one linear layer, and XOR stays out of reach. The bend between the layers is what makes the second layer worth having.

#### Generation 3: the sigmoid neuron

Now the training problem. A step function has derivative zero everywhere and a jump at one point. Nudge a weight, and either nothing changes or the output flips, and everything downstream flips with it. Learning by small corrections is impossible, because small causes do not have small effects.

Nielsen states what we need as a demand: *a small change in a weight should cause only a small corresponding change in the output.* So replace the step by a smooth step:

$$
a=\sigma(z)=\frac1{1+e^{-z}},\qquad z=\mathbf w^\top\mathbf x+b .
$$

Because $\sigma$ is differentiable, a first-order Taylor expansion gives

$$
\Delta a\approx\sum_j\frac{\partial a}{\partial w_j}\Delta w_j+\frac{\partial a}{\partial b}\Delta b=\sigma'(z)\Big(\sum_jx_j\Delta w_j+\Delta b\Big).
$$

$\Delta a$ is a **linear function** of the changes $\Delta w_j,\Delta b$. This is the whole license for gradient-based learning. If you know the partial derivatives, you know which small changes will move the output where you want it.

The perceptron is still inside. Multiply all weights and the bias by $c\gt0$. Then $\sigma(cz)\to1$ if $z\gt0$ and $\to0$ if $z\lt0$, so for $c\to\infty$ a network of sigmoid neurons behaves like the same network of perceptrons, as long as no $z$ is exactly zero. There $\sigma(0)=\tfrac12$ for every $c$. This limit returns in P7.6 as the engine of a proof.

> [!TEACHER NOTE]
> The name "multilayer perceptron" stuck, and Bishop calls it a misnomer. Perceptrons have steps. The networks we train have smooth or at least piecewise-smooth units and are closer to stacked logistic regressions. Say "MLP" with everyone else, and know what it is.

#### Three waves

| Wave | Years | Slogan | What it added | Why it ebbed |
|---|---|---|---|---|
| **Cybernetics** | 1940s–60s | the neuron computes | McCulloch–Pitts 1943, Hebb 1949, perceptron 1958, ADALINE 1960 (trained by what we now call SGD) | one trainable layer only; Minsky–Papert 1969 |
| **Connectionism**, PDP | 1980s–mid 90s | intelligence from many simple units | backpropagation made famous (Rumelhart, Hinton, Williams 1986), distributed representation, LeNet, LSTM 1997 | inflated promises; SVMs and graphical models did well; computers too slow |
| **Deep learning** | 2006– | depth | greedy pretraining (Hinton 2006), then ReLU, GPUs, large labelled sets; soon plain supervised training from the start | |

Two remarks from Goodfellow §1.2 deserve to be kept. First, the algorithms of the 1980s "work quite well"; around 2006 it was believed that deep networks could not be trained, and the obstacle was mostly computation. Second, **distributed representation**. To recognize red, green and blue cars, trucks and birds you can use nine detectors, one per combination. Or you can use three for colour and three for object: six units, and the redness unit learns from cars, trucks *and* birds. With $k$ factors of $v$ values the count is $v^k$ against $vk$. P7.7 turns this into theorems.

### Step 4 — Algorithmic recipe

1. Try a single neuron. If the perceptron rule or logistic regression separates the data, stop.
2. If it does not, insert a hidden layer with a nonlinear $g$.
3. Use smooth or piecewise-linear units, never steps, so that small weight changes have small effects.
4. Cost of one neuron: $O(n_x)$. Cost of a layer: $O(n^{[l]}n^{[l-1]})$.

```python
# Block 1 — the perceptron, the XOR wall, and one hidden layer
import numpy as np

X = np.array([[0, 0, 1, 1],
              [0, 1, 0, 1]], dtype=float)          # (n_x, m): columns are examples
targets = {"AND": [0,0,0,1], "OR": [0,1,1,1], "NAND": [1,1,1,0], "XOR": [0,1,1,0]}

def perceptron(X, y, max_epochs=1000):
    w, b = np.zeros((X.shape[0], 1)), 0.0
    for epoch in range(1, max_epochs + 1):
        mistakes = 0
        for i in range(X.shape[1]):
            x = X[:, i:i+1]                        # keep it a (2,1) column
            e = y[i] - float((w.T @ x).item() + b > 0)
            w += e * x;  b += e;  mistakes += (e != 0)
        if mistakes == 0:
            return w.ravel(), b, epoch
    return w.ravel(), b, None

for name, y in targets.items():
    w, b, ep = perceptron(X, y)
    print(f"{name:4s} w={w}, b={b:+.0f}  ->", f"separated in epoch {ep}" if ep
          else "still making mistakes after 1000 epochs")

# Best LINEAR regression answer to XOR: the constant 1/2
A = np.vstack([X, np.ones(4)]).T
print("least squares (w1, w2, b) on XOR:", np.linalg.lstsq(A, np.array(targets["XOR"]),
                                                          rcond=None)[0].round(12) + 0.0)

# Goodfellow's hand-built network: 2 ReLU hidden units, linear output
W1 = np.array([[1., 1.], [1., 1.]]);  b1 = np.array([[0.], [-1.]])
W2 = np.array([[1., -2.]]);           b2 = np.array([[0.]])
Z1 = W1 @ X + b1;  A1 = np.maximum(0, Z1);  Yhat = W2 @ A1 + b2
print("hidden features A1 =\n", A1, "\noutput =", Yhat)

# Nielsen's point: a sigmoid turns a small weight change into a small output change
sig = lambda z: 1 / (1 + np.exp(-z))
x, w, b, dw = np.array([1., 1.]), np.array([2., -1.9999]), 0.0, np.array([0., -2e-4])
z, z2 = w @ x + b, (w + dw) @ x + b
print("step   :", int(z > 0), "->", int(z2 > 0))
print("sigmoid: change %.3e, linear prediction %.3e"
      % (sig(z2) - sig(z), sig(z) * (1 - sig(z)) * (dw @ x)))
```

```text
AND  w=[2. 1.], b=-2  -> separated in epoch 6
OR   w=[1. 1.], b=+0  -> separated in epoch 4
NAND w=[-2. -1.], b=+3  -> separated in epoch 6
XOR  w=[-1.  0.], b=+1  -> still making mistakes after 1000 epochs
least squares (w1, w2, b) on XOR: [0.  0.  0.5]
hidden features A1 =
 [[0. 1. 1. 2.]
 [0. 0. 0. 1.]] 
output = [[0. 1. 1. 0.]]
step   : 1 -> 0
sigmoid: change -5.000e-05, linear prediction -5.000e-05
```

Three functions are learned in a few epochs. XOR runs for a thousand and would run for ever. The last two lines are Nielsen's demand made visible. The same tiny change of one weight flips the step neuron completely, while the sigmoid neuron moves by $5\times10^{-5}$, exactly as the linear formula predicts.

### Step 5 — Cross-book synthesis

| Source | What it adds to the story of the first neuron |
|---|---|
| **Nielsen Ch. 1** | The best motivation of the sigmoid: small change in, small change out. NAND universality. Networks as devices for weighing evidence about evidence. |
| **Goodfellow §1.2, §6.1** | The three waves with their causes; XOR solved with explicit ReLU weights, read as a change of representation. |
| **Mitchell §4.1–4.4** | The biological numbers; the perceptron rule against the delta rule; when neural learning is appropriate (noisy, high-dimensional input, long training acceptable, no need for humans to read the result). |
| **Bishop §5.1** | The network as linear basis functions with adaptive $\boldsymbol\phi$; "misnomer". |
| **Murphy §16.5** | The network as a GLM stacked on GLMs, with a compact timeline. |
| **Ng C1 W1** | Why now: more data, more computation, better algorithms, and the sigmoid-to-ReLU switch as the example of the last. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> "XOR shows that neural networks cannot learn XOR." It shows that *one-layer* networks cannot. The remedy was known in 1969. What was missing was a training rule for the hidden layer, because the data never say what a hidden unit should output. That is the **credit assignment problem**, and backpropagation is its solution.

Check yourself.

> [!CHECKPOINT]
>
> 1. With inputs in $\{-1,+1\}$ and $w_1=w_2=0.5$, which $b$ gives AND and which gives OR? *(AND: the sums are $-1,0,0,1$, so any $-1\lt b\le0$, for instance $-0.8$. OR needs $0\lt b\le1$, for instance $+0.3$. Mitchell prints $-0.3$, which gives AND again; see the corrections table.)*
> 2. A colleague stacks five layers without activation functions "to see whether depth helps". What will be seen? *(A linear model with a more awkward parametrization.)*
> 3. Why does the limit $c\to\infty$ fail when $\mathbf w^\top\mathbf x+b=0$? *($\sigma(c\cdot0)=\tfrac12$ for every $c$; the perceptron outputs 0.)*

---

## P7.2 — Layers, Shapes, Vectorization and Symmetry

### Step 1 — Intuition

A network is a pile of logistic regressions. You could write it with four nested loops: over steps, over examples, over layers, over units. It would be correct, and it would be hundreds of times too slow. The art of this module is to make three of the four loops disappear into matrix products, and to know at every moment **what shape each object has**.

> [!INTUITION]
> Shapes are to a deep learner what units are to a physicist. A physicist who gets kilograms where metres should be has found the error without understanding the experiment. If `dW` does not have the shape of `W`, something is wrong, and you know it before you have run anything.

### Step 2 — Visual mental model

Picture the data matrix as a sheet. **Down** a column you walk through the features, or hidden units, of one example. **Across** a row you walk through the examples for one unit.

```text
                 example ->
                 (1) (2)  ...  (m)
        unit  1 [  .   .        .  ]
          |   2 [  .   .        .  ]        A[l]  has shape  (n[l], m)
          v   . [  .   .        .  ]
            n[l][  .   .        .  ]

   W[l] :  (n[l]  ,  n[l-1])      row j = the weights INTO unit j of layer l
            to       from
```

Read $W^{[l]}_{jk}$ from right to left: *from* unit $k$ of layer $l-1$ *to* unit $j$ of layer $l$. The odd order is chosen so that $\mathbf W\mathbf a$ needs no transpose.

### Step 3 — Full development

#### One unit, one layer, one batch

Unit $j$ of layer $l$ computes $z^{[l]}_j=\sum_kW^{[l]}_{jk}a^{[l-1]}_k+b^{[l]}_j$ and $a^{[l]}_j=g(z^{[l]}_j)$. Stack the units: $\mathbf z^{[l]}=\mathbf W^{[l]}\mathbf a^{[l-1]}+\mathbf b^{[l]}$. Stack the examples side by side. A matrix product acts on each column separately, so

$$
\boxed{\;\mathbf Z^{[l]}=\mathbf W^{[l]}\mathbf A^{[l-1]}+\mathbf b^{[l]},\qquad \mathbf A^{[l]}=g^{[l]}(\mathbf Z^{[l]}),\qquad l=1,\dots,L\;}
$$

is the forward pass of the entire batch. The only explicit loop left is the one over layers. Nobody knows how to remove that one, because layer $l$ must wait for layer $l-1$.

| Object | Shape | Remark |
|---|---|---|
| $\mathbf X=\mathbf A^{[0]}$ | $(n_x,m)$ | $n^{[0]}=n_x$ |
| $\mathbf W^{[l]}$, `dW` | $(n^{[l]},n^{[l-1]})$ | independent of $m$ |
| $\mathbf b^{[l]}$, `db` | $(n^{[l]},1)$ | broadcast over the $m$ columns |
| $\mathbf Z^{[l]},\mathbf A^{[l]}$, `dZ`, `dA` | $(n^{[l]},m)$ | one column per example |
| $\mathbf Y,\hat{\mathbf Y}=\mathbf A^{[L]}$ | $(n^{[L]},m)$ | $n^{[L]}=1$ for binary classification |

**Counting parameters.** Layer $l$ has $n^{[l]}(n^{[l-1]}+1)$ of them. Nielsen's digit network $[784,30,10]$ has $30\cdot785+10\cdot31=23\,860$. Ng's cat network $[12288,20,7,5,1]$ has $245\,973$, of which $245\,780$ sit in the first layer. In fully connected networks on images the first layer always dominates. This is the seed of Part 9.

> [!COURSERA]
> **Counting layers.** The input does not count. A network with one hidden layer is a 2-layer network; logistic regression is a 1-layer network. In code, `layer_dims` has $L+1$ entries, so the loop is `for l in range(1, len(layer_dims))`. This is a favourite quiz question in week 4.

#### Rosetta Stone: rows and columns

Statistics books put examples in rows. Transposing the equation above gives their version:

$$
\underbrace{\mathbf Z^\top}_{(m,\,n^{[l]})}=\underbrace{\mathbf A^{[l-1]\top}}_{(m,\,n^{[l-1]})}\;\underbrace{\mathbf W^{[l]\top}}_{(n^{[l-1]},\,n^{[l]})}+\mathbf b^{[l]\top}.
$$

| | Columns (Ng; this guide from Part 7) | Rows (Bishop, Murphy, Goodfellow's design matrix; PyTorch, Keras, scikit-learn) |
|---|---|---|
| data | $\mathbf X:(n_x,m)$ | $\mathbf X:(m,n_x)$ |
| layer | $\mathbf W\mathbf A+\mathbf b$ | $\mathbf H\mathbf W+\mathbf b^\top$ with $\mathbf W$ stored transposed |
| weight gradient | $\frac1m\,\mathrm{d}\mathbf Z\,\mathbf A_{prev}^\top$ | $\frac1m\,\mathbf H_{prev}^\top\,\mathrm d\mathbf Z$ |
| sum over examples | `axis=1` | `axis=0` |

One warning about PyTorch. `nn.Linear` takes rows but *stores* its weight as (out, in), like Ng, and computes $\mathbf X\mathbf W^\top+\mathbf b$. Goodfellow §6.1 writes $\boldsymbol W^\top\boldsymbol x$, so his $\boldsymbol W$ is the transpose of ours. XOR hides this, because there $\boldsymbol W$ is symmetric.

#### Broadcasting: a gift with a trap

NumPy compares shapes from the **right**. Two dimensions fit if they are equal or if one of them is 1; the 1 is stretched. That is why `+ b` works: $(n,m)+(n,1)$ copies the column $m$ times.

| Expression | Shapes | Result |
|---|---|---|
| `Z + b` | $(4,6)+(4,1)$ | $(4,6)$, as intended |
| `A / A.sum(axis=0, keepdims=True)` | $(3,4)/(1,4)$ | column percentages |
| `a * b` | $(4,3)*(3,2)$ | **error**: `*` is elementwise, use `@` |
| `a + b` | $(3,1)+(1,4)$ | $(3,4)$, silently |
| `yhat - y` | $(4,1)-(4,)$ | $(4,4)$, silently, and **wrong** |

The last line is the most expensive bug in elementary deep learning. An array of shape `(n,)` is a *rank-1 array*. It is neither a row nor a column, its transpose is itself, and `a @ a.T` is a number where you expected a matrix. Subtract it from a column and broadcasting builds an $n\times n$ table of all pairwise differences. No error is raised. The mean of that table is a perfectly plausible loss.

> [!COURSERA]
> **Ng's three habits.** Create vectors as `np.random.randn(5, 1)`, never `randn(5)`. Sprinkle `assert a.shape == (5, 1)`; it costs nothing. When handed a rank-1 array, `reshape` it at the door. And always pass `keepdims=True` to `np.sum`.

#### Symmetry: many weight vectors, one function

Bishop §5.1.1 asks a simple question. How many weight vectors give the same network function? Take one hidden layer of $M$ tanh units.

**Sign flips.** $\tanh(-z)=-\tanh(z)$. Reverse all weights *into* unit $j$, including its bias, and all weights *out of* it. The two minus signs cancel. Each unit offers this choice independently: $2^M$.

**Permutations.** Exchange two hidden units together with all their incoming and outgoing weights. The next layer sums over units and does not notice the order: $M!$.

$$
\boxed{\;\text{every weight vector belongs to a family of }\;M!\,2^M\;\text{ equivalent ones}\;}
$$

For $M=10$ this is $3\,715\,891\,200$. With several hidden layers, multiply the factors of all layers. For ReLU the sign flip is lost, but something larger appears: since $\max(0,cz)=c\max(0,z)$ for $c\gt0$, you may multiply the input weights and bias of a unit by any $c\gt0$ and divide its output weights by $c$. Equivalent ReLU networks form a continuum, not a finite set.

Three consequences:

- **Do not average networks in weight space.** The mean of two excellent solutions that sit in different symmetric copies is usually a bad network (Murphy §16.5.5). The code shows it. Average *predictions*.
- **Many minima are harmless.** If there is one good minimum, there are $M!\,2^M$ of them, all equally good. The number of minima says nothing about how hard training is.
- **Weights are not identifiable.** "Hidden unit 3" means nothing across two runs. A Bayesian who approximates the posterior around one mode must remember the others; the factor $M!\,2^M$ returns in P7.8.

#### Why zero weights fail, and zero biases do not

Symmetry has a dark side. If two hidden units *start* equal, they stay equal.

> [!MATH]
> **Claim.** Suppose units $j$ and $k$ of a hidden layer start with equal incoming weights, equal biases and equal outgoing weights. Then after any number of gradient steps they are still equal.
>
> **Proof by induction.** Equal incoming weights and biases give $z_j=z_k$ and $a_j=a_k$ for every example. Equal outgoing weights give equal errors, because $\delta_j=g'(z_j)\sum_iW_{ij}\delta_i$ depends on $j$ only through $z_j$ and the outgoing weights. The updates are $\Delta W_{j\cdot}\propto\delta_j\mathbf x^\top$ and $\Delta W_{\cdot j}\propto\boldsymbol\delta\,a_j$: equal for $j$ and $k$. So the units are equal after the step. $\blacksquare$

A layer initialized with a constant is therefore **one unit, copied**. Its weight matrix has rank one for ever. Zero is worse. With $\mathbf W^{[1]}=\mathbf W^{[2]}=\mathbf 0$ and tanh or ReLU, all activations are $0$ and all hidden errors are $0$. Only the output bias learns, and the network ends as a constant predictor of the class frequency.

The bias is innocent. If the rows of $\mathbf W$ differ, the units already compute different things, and $\mathbf b=\mathbf 0$ spoils nothing. The recipe of C1 W3 is

$$
\texttt{W = np.random.randn(n\_out, n\_in) * 0.01},\qquad \texttt{b = np.zeros((n\_out, 1))}.
$$

**Why small?** With sigmoid or tanh units a large $\mathbf W$ makes $|z|$ large, the unit saturates, $g'\approx0$ and learning crawls. A quiz in week 3 multiplies by 1000 to make the point. **Why not smaller still?** In deep networks a factor $0.01$ per layer shrinks the signal to nothing. The right scale is of order $1/\sqrt{n^{[l-1]}}$, derived in Part 8. Our laboratory already uses it.

> [!TEACHER NOTE]
> Why was logistic regression happy with zero weights (P2.6)? It has one unit, so there is nobody to be confused with, and its loss is convex, so every start leads to the same place. The symmetry problem begins with the second unit. Mitchell's face-recognition network makes a nice exam question: he starts the weights from the pixels to the hidden units at *zero* and it works, because the weights from hidden to output are random. Then the errors $\delta_j$ differ from the first step on. It suffices to break the symmetry somewhere.

### Step 4 — Algorithmic recipe

1. Fix `layer_dims = [n_x, n1, ..., nL]`.
2. For $l=1..L$: draw $\mathbf W^{[l]}$ at random with a small scale, set $\mathbf b^{[l]}=\mathbf 0$ with shape $(n^{[l]},1)$.
3. Reshape every rank-1 array at the door.
4. Forward: loop over layers only; assert $\mathbf Z^{[l]}$ is $(n^{[l]},m)$.
5. Cost per batch: $O(m\sum_ln^{[l]}n^{[l-1]})$ operations. Memory for the caches: $O(m\sum_ln^{[l]})$.

```python
# Block 2 — shapes, broadcasting traps, and the symmetries of weight space
import numpy as np
rng = np.random.default_rng(0)

# (a) the rank-1 trap
a = rng.normal(size=5);  c = a.reshape(-1, 1)
print("a.shape", a.shape, "| a.T.shape", a.T.shape, "| (a @ a.T).shape", (a @ a.T).shape)
print("c.shape", c.shape, "| c.T.shape", c.T.shape, "| (c @ c.T).shape", (c @ c.T).shape)
y    = np.array([1., 0., 1., 1.])                  # (4,)   forgotten reshape
yhat = np.array([[.9], [.2], [.8], [.7]])          # (4,1)  network output
print("yhat - y has shape", (yhat - y).shape,
      "| 'MSE' = %.4f, true MSE = %.4f" % (((yhat - y)**2).mean(),
                                          ((yhat - y.reshape(-1, 1))**2).mean()))

# (b) one forward pass = the loop over examples
nx, n1, n2, m = 3, 4, 2, 6
X  = rng.normal(size=(nx, m))
W1, b1 = rng.normal(size=(n1, nx)), rng.normal(size=(n1, 1))
W2, b2 = rng.normal(size=(n2, n1)), rng.normal(size=(n2, 1))
f = lambda X, W1, b1, W2, b2: W2 @ np.tanh(W1 @ X + b1) + b2
loop = np.hstack([f(X[:, i:i+1], W1, b1, W2, b2) for i in range(m)])
print("vectorized equals loop:", np.allclose(f(X, W1, b1, W2, b2), loop))

# (c) the M! 2^M equivalent networks
perm = rng.permutation(n1);  s = np.array([1., -1., -1., 1.]).reshape(-1, 1)
W1p, b1p = (s * W1)[perm], (s * b1)[perm]
W2p = (W2 * s.T)[:, perm]
print("permuted + sign-flipped network is the same function:",
      np.allclose(f(X, W1, b1, W2, b2), f(X, W1p, b1p, W2p, b2)))
avg = f(X, (W1 + W1p) / 2, (b1 + b1p) / 2, (W2 + W2p) / 2, b2)
print("average of the two weight vectors: max error %.2f"
      % np.abs(avg - f(X, W1, b1, W2, b2)).max())

# (d) why zero (or constant) weights never recover
def train(W1, b1, W2, b2, X, Y, lr=0.5, steps=2000):
    m = X.shape[1]
    for _ in range(steps):
        A1 = np.tanh(W1 @ X + b1);  A2 = 1 / (1 + np.exp(-(W2 @ A1 + b2)))
        dZ2 = A2 - Y;               dZ1 = (W2.T @ dZ2) * (1 - A1**2)
        W2 = W2 - lr * dZ2 @ A1.T / m;  b2 = b2 - lr * dZ2.mean(1, keepdims=True)
        W1 = W1 - lr * dZ1 @ X.T / m;   b1 = b1 - lr * dZ1.mean(1, keepdims=True)
    A2 = 1 / (1 + np.exp(-(W2 @ np.tanh(W1 @ X + b1) + b2)))
    return W1, W2, -np.mean(Y * np.log(A2) + (1 - Y) * np.log(1 - A2))

X = np.array([[0., 0, 1, 1], [0, 1, 0, 1]]);  Y = np.array([[0., 1, 1, 0]])
z = np.zeros
R1, R2 = rng.normal(size=(4, 2)), rng.normal(size=(1, 4))
for name, w1, w2 in [("zeros   ", z((4, 2)), z((1, 4))),
                     ("constant", z((4, 2)) + .5, z((1, 4)) + .5),
                     ("random  ", R1, R2)]:
    W1, W2, J = train(w1, z((4, 1)), w2, z((1, 1)), X, Y)
    print(f"{name} weights, zero biases: loss {J:.4f}, "
          f"rank of W1 = {np.linalg.matrix_rank(W1, tol=1e-8)}")
```

```text
a.shape (5,) | a.T.shape (5,) | (a @ a.T).shape ()
c.shape (5, 1) | c.T.shape (1, 5) | (c @ c.T).shape (5, 5)
yhat - y has shape (4, 4) | 'MSE' = 0.2700, true MSE = 0.0450
vectorized equals loop: True
permuted + sign-flipped network is the same function: True
average of the two weight vectors: max error 1.16
zeros    weights, zero biases: loss 0.6931, rank of W1 = 0
constant weights, zero biases: loss 0.4814, rank of W1 = 1
random   weights, zero biases: loss 0.0025, rank of W1 = 2
```

Look at the third line. The forgotten reshape reports a loss of 0.27 where the truth is 0.045, and nothing complains. Then look at the end. On XOR, zero weights stay at $\ln2=0.6931$ for ever. Constant weights improve a little, with a weight matrix of rank one: four units doing the work of one. Random weights solve the problem.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Ng C1 W2–W4** | The column convention, the shape table, broadcasting discipline, `W * 0.01`. The most useful engineering advice in this Part. |
| **Bishop §5.1.1** | The exact count $M!\,2^M$ and its two generators. |
| **Murphy §16.5.5** | Non-identifiability as a statistical fact: do not average parameters. |
| **Goodfellow §6.1, §6.4** | Matrix notation; the architecture as a design choice (width, depth, connections). |
| **Nielsen Ch. 1–2** | Why $w_{jk}$ is ordered "to, from"; code with $(n,1)$ arrays, and a warning about $(n,)$. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Adding noise to broken symmetry is not the same as breaking it well.** Weights $0.5+10^{-6}\varepsilon$ are formally different. The differences must first grow from $10^{-6}$ to something useful, and until then you train one unit. Random signs matter more than random decimals.

Check yourself.

> [!CHECKPOINT]
>
> 1. $\mathbf X$ is $(12288,209)$ and layer 1 has 7 units. Shapes of $\mathbf W^{[1]}$, $\mathbf b^{[1]}$, $\mathbf Z^{[1]}$? *($(7,12288)$, $(7,1)$, $(7,209)$.)*
> 2. `a = np.random.randn(3,4); b = np.random.randn(4,1); c = a + b.T`. Shape of `c`, and what is `c[i][j]`? *(`b.T` is $(1,4)$, so `c` is $(3,4)$ with `a[i][j] + b[j]`.)*
> 3. How many equivalent weight vectors has a network with two hidden layers of 3 tanh units each? *($(3!\,2^3)^2=48^2=2304$.)*
> 4. Does an initialization with $\mathbf W^{[1]}$ random and $\mathbf W^{[2]}=\mathbf0$ train? *(Yes. The hidden errors are zero in the first step, but $\mathbf W^{[2]}$ receives different updates for different units, and from the second step on everything moves.)*

---

## P7.3 — Activations, Output Units and Loss Functions

### Step 1 — Intuition

When you hit a badly wrong note on the piano, you know at once and you never play it again. When you are slightly out of rhythm, you may go on for years. Humans learn fastest from their worst mistakes (Nielsen's observation, from his own first recital).

Now train one sigmoid neuron with squared error, and start it badly wrong: output 0.98 where 0 is wanted. It hardly moves. Start it only mildly wrong and it learns at once. The machine learns *slowest* from its worst mistakes. Something in the design is broken. This module finds it, repairs it, and discovers that the repair was already in Part 2 under the name of maximum likelihood.

> [!INTUITION]
> An output unit is a translator. The network speaks in unbounded real numbers. The world wants a probability, a category or a price. Each translator has **one** loss that speaks its language. Pair them well and the error signal is simply *what you said minus what you should have said*. Pair them badly and the message is lost in translation exactly when it matters most.

### Step 2 — Visual mental model

![Activation Functions, Derivatives, and Why Cross-Entropy Fixes MSE Slowdown](figures/fig17_activations_and_gradients.png)

*Left: four activations. Middle: their derivatives; the sigmoid never exceeds $0.25$ and dies on both sides, the ReLU is $0$ or $1$ and nothing else, the GELU even goes below zero. Right: the size of the error signal at an output whose target is $0$, as a function of the prediction $a$. Cross-entropy gives the straight line $a$. Squared error gives $a^2(1-a)$, which climbs to $4/27\approx0.148$ at $a=2/3$ and then **falls back to zero as the prediction becomes completely wrong**.*

To choose an output unit, ask only one question: what kind of thing is $y$?

```mermaid
flowchart TD
    Q{"<b>What is the target y?</b>"}
    Q -->|"a real number"| R{"Can one x have<br/>several good answers?"}
    Q -->|"yes or no"| S["<b>1 sigmoid unit</b><br/>Bernoulli likelihood<br/>binary cross-entropy"]
    Q -->|"one of K classes"| M["<b>K softmax units</b><br/>Multinoulli likelihood<br/>categorical cross-entropy"]
    Q -->|"several labels at once"| ML["<b>K sigmoid units</b><br/>K independent Bernoullis<br/>sum of binary cross-entropies"]
    R -->|"no, one answer plus noise"| L["<b>Linear unit</b><br/>Gaussian likelihood<br/>mean squared error"]
    R -->|"yes, several"| D["<b>Mixture density outputs</b><br/>softmax, linear and exp units<br/>mixture NLL, see P7.8"]
    L --> E["<b>Error signal at the output</b><br/>delta = a - y"]
    S --> E
    M --> E
    ML --> E
    D --> F["<b>Responsibility-weighted</b><br/>errors, one set per component"]

    classDef ask fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef unit fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef mdn fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef out fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class Q,R ask
    class L,S,M,ML unit
    class D,F mdn
    class E out
```

### Step 3 — Full development

#### The principle: the loss is a likelihood in disguise

Let the network output the parameters of a distribution $p(\mathbf y\mid\mathbf x;\boldsymbol\theta)$, and take

$$
J(\boldsymbol\theta)=-\frac1m\sum_{i=1}^m\ln p(\mathbf y^{(i)}\mid\mathbf x^{(i)};\boldsymbol\theta).
$$

This is maximum likelihood (P1.7), equal to minimizing the cross-entropy between data and model (P1.4). You never *choose* a loss again. You choose a distribution, and the loss follows. Let $\mathbf z=\mathbf z^{[L]}$ be the last linear layer.

**Linear unit, Gaussian.** Let $\hat{\mathbf y}=\mathbf z$ and $p(\mathbf y\mid\mathbf x)=\mathcal N(\mathbf y\mid\hat{\mathbf y},\beta^{-1}\mathbf I)$. Then

$$
-\ln p=\frac\beta2\lVert\hat{\mathbf y}-\mathbf y\rVert^2+\text{const},\qquad \frac{\partial}{\partial\mathbf z}\,\tfrac12\lVert\mathbf z-\mathbf y\rVert^2=\hat{\mathbf y}-\mathbf y .
$$

$\beta$ does not influence the best weights; estimate it afterwards from the residuals, $1/\beta_{\mathrm{ML}}=\frac1{mK}\sum_i\lVert\hat{\mathbf y}^{(i)}-\mathbf y^{(i)}\rVert^2$. A linear unit never saturates.

**Sigmoid unit, Bernoulli.** Where does the sigmoid come from? Suppose the *unnormalized* log-probability is linear in $y$ and $z$: $\ln\tilde p(y)=yz$. Exponentiate and normalize over $y\in\{0,1\}$:

$$
p(y)=\frac{e^{yz}}{1+e^{z}}=\sigma\big((2y-1)z\big).
$$

The sigmoid is not a design choice. It is what normalization does to a linear score (Goodfellow §6.2.2.2). The loss is

$$
\mathcal L=-\big[y\ln a+(1-y)\ln(1-a)\big]=\zeta\big((1-2y)z\big),\qquad a=\sigma(z),\quad \zeta(u)=\ln(1+e^u).
$$

The softplus form tells the whole story. If the answer is right with confidence, $(1-2y)z\ll0$ and the loss is flat: nothing left to learn. If the answer is wrong with confidence, $\zeta(u)\approx u$: a **slope of one**, however wrong you are. The logarithm in the loss undoes the exponential in the unit.

**Softmax unit, Multinoulli.** The same argument with $K$ classes, $\ln\tilde p(y=k)=z_k$, gives

$$
a_k=\frac{e^{z_k}}{\sum_je^{z_j}},\qquad \mathcal L=-\sum_ky_k\ln a_k=-z_c+\ln\sum_je^{z_j}\quad(c\text{ the true class}).
$$

Read the last form: *raise the score of the right class, push down the (soft) maximum of all scores*. If the right class already has the largest score by far, the two terms cancel. Otherwise the loss is roughly the gap between the winner and the truth.

#### The theorem of this module

> [!MATH]
> **For each of the three matched pairs, $\boldsymbol\delta^{[L]}=\partial\mathcal L/\partial\mathbf z^{[L]}=\mathbf a^{[L]}-\mathbf y$.**
>
> *Linear.* Shown above.
>
> *Sigmoid.* $\dfrac{\partial\mathcal L}{\partial a}=-\dfrac ya+\dfrac{1-y}{1-a}=\dfrac{a-y}{a(1-a)}$, and $\dfrac{da}{dz}=a(1-a)$. The product is $a-y$.
>
> *Softmax.* First the Jacobian. By the quotient rule, with $S=\sum_je^{z_j}$,
>
> $$\frac{\partial a_k}{\partial z_j}=\frac{\mathbb 1[k=j]\,e^{z_k}S-e^{z_k}e^{z_j}}{S^2}=a_k(\mathbb 1[k=j]-a_j).$$
>
> Then
>
> $$\frac{\partial\mathcal L}{\partial z_j}=-\sum_k\frac{y_k}{a_k}\,a_k(\mathbb 1[k=j]-a_j)=-y_j+a_j\sum_ky_k=a_j-y_j ,$$
>
> because $\sum_ky_k=1$. $\blacksquare$

This is the second item of the exit test. It is no accident either: P2.8 proved it for every GLM with canonical link, because the derivative of the log-partition function is the mean. A network with a matched output **is** a GLM on learned features, so it inherits the result.

**Worked example.** $\mathbf z=(2,1,-1)$, true class 2. The softmax is $(0.7054,\,0.2595,\,0.0351)$, the loss is $-\ln0.2595=1.3490$, and $\boldsymbol\delta=(0.7054,\,-0.7405,\,0.0351)$. The components sum to zero, as they must: whatever probability one class gains, the others lose. With squared error on the same softmax the signal is $(0.2813,-0.2717,-0.0095)$. It is weaker by a factor of almost three, and for class 3 even the *sign* has turned: it would raise the score of a wrong class.

#### Nielsen's diagnosis: why squared error slows down

One neuron, $a=\sigma(wx+b)$, cost $C=\frac12(y-a)^2$. The chain rule gives

$$
\frac{\partial C}{\partial w}=(a-y)\,\sigma'(z)\,x,\qquad \frac{\partial C}{\partial b}=(a-y)\,\sigma'(z).
$$

Look at the factor in the middle. When the neuron is badly wrong, $a\approx1$ with $y=0$, it sits far out on the flat shoulder of the sigmoid, where $\sigma'(z)=a(1-a)\approx0$. The error $(a-y)$ shouts and $\sigma'(z)$ turns the volume to zero. **The slowdown is not caused by a small error but by a saturated messenger.**

> [!MATH]
> **Deriving the cure.** Demand a cost whose gradient lacks $\sigma'$. We want $\partial C/\partial b=a-y$. By the chain rule $\partial C/\partial b=\dfrac{\partial C}{\partial a}\,\sigma'(z)=\dfrac{\partial C}{\partial a}\,a(1-a)$. So we need
>
> $$\frac{\partial C}{\partial a}=\frac{a-y}{a(1-a)}=-\frac ya+\frac{1-y}{1-a}.$$
>
> Integrate with respect to $a$:
>
> $$C=-\big[y\ln a+(1-y)\ln(1-a)\big]+\text{const}.$$
>
> The cross-entropy is not a lucky guess. It is the *only* cost, up to a constant, whose error signal is the plain error. $\blacksquare$

Numbers for target $y=0$:

| $z$ | $a$ | cross-entropy signal $a$ | squared-error signal $a^2(1-a)$ | ratio $1/\sigma'(z)$ |
|---|---|---|---|---|
| $-1$ | $0.2689$ | $0.2689$ | $0.0529$ | $5.1$ |
| $1$ | $0.7311$ | $0.7311$ | $0.1437$ | $5.1$ |
| $3$ | $0.9526$ | $0.9526$ | $0.0430$ | $22$ |
| $4$ | $0.9820$ | $0.9820$ | $0.0173$ | $57$ |
| $8$ | $0.9997$ | $0.9997$ | $0.0003$ | $2983$ |

From $a=2/3$ on, the more wrong the neuron, the *less* it learns. Two remarks save you from wrong conclusions:

- **The input factor $x$ stays.** No cost function can remove it, because $z$ depends on $w$ only through $wx$. A weight whose input is zero learns nothing. This is one reason to normalize inputs (Part 8).
- **Only the output layer is cured.** In hidden layers $g'(z)$ appears again, once per layer, and no loss can cancel it. That is the vanishing gradient problem, and it calls for a different activation, not a different cost.

> [!TEACHER NOTE]
> With *linear* output units squared error has $\delta=a-y$ and no slowdown at all. So the rule "MSE is bad" is wrong. The right rule is: **match**. MSE belongs to the linear unit as cross-entropy belongs to the sigmoid. Nielsen also gives a rough guide for changing costs: the average of $a(1-a)$ for $a$ uniform on $[0,1]$ is $\int_0^1a(1-a)\,da=\tfrac16$. So start the cross-entropy with a learning rate about six times smaller.

#### Numerical safety: compute the loss from $z$, never from $a$

In double precision $\sigma(40)$ is exactly 1, and $\ln(1-a)$ is $-\infty$. Fuse the unit and the loss:

$$
\mathcal L=\max(z,0)-zy+\ln(1+e^{-|z|}),\qquad \ln\sum_je^{z_j}=z_{\max}+\ln\sum_je^{z_j-z_{\max}} .
$$

Subtracting the maximum leaves the softmax unchanged, since $\mathrm{softmax}(\mathbf z+c)=\mathrm{softmax}(\mathbf z)$. The same identity shows one redundant degree of freedom: a two-class softmax is a sigmoid of $z_1-z_2$. In frameworks this fusion is called `BCEWithLogitsLoss`, `CrossEntropyLoss` or `from_logits=True`.

#### When the variance also depends on the input

Let the network produce two numbers, $\mu(\mathbf x)$ and $z_\beta(\mathbf x)$, with precision $\beta(\mathbf x)=\zeta(z_\beta)\gt0$. The loss is $\frac{\beta}{2}(y-\mu)^2-\frac12\ln\beta$. This is **heteroscedastic regression**: the network may declare a region noisy, and it pays $-\frac12\ln\beta$ for the excuse. Parametrize the precision and not the variance. The loss then needs only a multiplication and a logarithm, and avoids the division whose gradient explodes near zero (Goodfellow §6.2.2.4). If several *different* answers are right, one Gaussian is not enough, whatever its width: P7.8.

#### Hidden units and their exact derivatives

| Unit | $g(z)$ | $g'(z)$ | Range | Remark |
|---|---|---|---|---|
| **Sigmoid** | $\sigma(z)=\frac1{1+e^{-z}}$ | $\sigma(1-\sigma)\le\frac14$ | $(0,1)$ | outputs and gates only; not centred |
| **Tanh** | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | $1-\tanh^2z\le1$ | $(-1,1)$ | centred, near identity at 0; saturates |
| **ReLU** | $\max(0,z)$ | $\mathbb 1[z\gt0]$ | $[0,\infty)$ | the default |
| **Leaky ReLU** | $\max(\epsilon z,z)$, $\epsilon=0.01$ | $\epsilon$ or $1$ | $\mathbb R$ | never completely dead |
| **PReLU** | $\max(\epsilon_jz,z)$ | same; $\partial g/\partial\epsilon_j=\min(0,z)$ | $\mathbb R$ | $\epsilon_j$ is learned |
| **ELU** | $z$ if $z\gt0$, else $c(e^z-1)$ | $1$ or $ce^z=g+c$ | $(-c,\infty)$ | smooth for $c=1$, mean nearer 0 |
| **GELU** | $z\,\Phi(z)$ | $\Phi(z)+z\varphi(z)$ | $\ge-0.17$ | smooth, not monotone; the Transformer default |
| **Softplus** | $\ln(1+e^z)$ | $\sigma(z)$ | $(0,\infty)$ | a smooth ReLU, usually no better |
| **Maxout** | $\max_{j\le k}(\mathbf w_j^\top\mathbf x+b_j)$ | $\mathbf x$ for the winning $j$, $0$ for the others | $\mathbb R$ | learns its own convex shape; $k$ times the weights |

($\Phi$ and $\varphi$ are the standard normal distribution function and density.)

> [!MATH]
> **The two derivatives you must be able to produce on demand.**
>
> $$\sigma'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\frac1{1+e^{-z}}\cdot\frac{e^{-z}}{1+e^{-z}}=\sigma(z)\big(1-\sigma(z)\big).$$
>
> $$\tanh'(z)=\frac{\cosh^2z-\sinh^2z}{\cosh^2z}=1-\tanh^2z .$$
>
> Both are functions of the *output* only. After the forward pass they cost one multiplication.

**Tanh is a sigmoid in better clothes.** $\tanh(z)=2\sigma(2z)-1$. So any network of sigmoid hidden units can be rewritten with tanh units: halve the incoming weights, halve the outgoing weights, and absorb a constant into the next bias (Bishop, Exercise 5.1). They represent the same functions, but they do not *train* alike. The outputs of sigmoid units are all positive, so for one unit of the next layer all weight gradients $\delta_ja_k$ share the sign of $\delta_j$. All its weights must go up together or down together, and the path zigzags. Tanh outputs are centred. Hence Ng's rule: tanh beats sigmoid in hidden layers almost always, and ReLU beats both.

**Why ReLU won.** Where a unit is active its derivative is exactly 1. The gradient passes unchanged, layer after layer, and second derivatives are zero almost everywhere. The price is that an inactive unit passes *nothing*. A unit inactive on all training examples receives zero gradient and stays **dead**. Starting biases at a small positive value such as $0.1$ makes most units active at first; the leaky variants avoid the problem by design.

**And the corner at zero?** The function has no derivative at $z=0$, only a left one (0) and a right one (1). Software returns one of them, usually 0. This is legitimate. The value 0 in a computer rarely is exactly 0, and training is not expected to arrive at a point with zero gradient anyway (Goodfellow §6.3).

**The design space is wide and flat.** $\cos(\mathbf W\mathbf x+\mathbf b)$ reaches under 1% error on MNIST. Many differentiable functions work about as well as the famous ones, and unpublished ones are unpublished because they are not *better*. Choose ReLU, and spend your time elsewhere.

### Step 4 — Algorithmic recipe

1. Name the distribution of $y$ given $\mathbf x$. Read off output unit and loss from the flowchart.
2. Compute the loss from the logits $\mathbf z^{[L]}$, never from saturated probabilities.
3. Start the backward pass with $\boldsymbol\delta^{[L]}=\mathbf a^{[L]}-\mathbf y$.
4. Hidden layers: ReLU first. Leaky ReLU, ELU or GELU if units die or smoothness matters. Tanh in small or recurrent networks. Sigmoid only as output or gate.
5. Cost: $O(n^{[l]}m)$ per activation, negligible next to the matrix products.

```python
# Block 3 — activations, matched losses, and Nielsen's learning slowdown
import numpy as np
from math import erf, pi, sqrt
sig = lambda z: 1 / (1 + np.exp(-z))
Phi = np.vectorize(lambda z: 0.5 * (1 + erf(z / sqrt(2))))
phi = lambda z: np.exp(-z**2 / 2) / sqrt(2 * pi)

acts = {                      #  g(z)                                g'(z)
 "sigmoid"   : (sig,                                       lambda z: sig(z) * (1 - sig(z))),
 "tanh"      : (np.tanh,                                   lambda z: 1 - np.tanh(z)**2),
 "ReLU"      : (lambda z: np.maximum(0, z),                lambda z: (z > 0) * 1.0),
 "leaky .01" : (lambda z: np.where(z > 0, z, .01 * z),
                lambda z: np.where(z > 0, 1, .01)),
 "ELU a=1"   : (lambda z: np.where(z > 0, z, np.exp(z) - 1),
                lambda z: np.where(z > 0, 1, np.exp(z))),
 "GELU"      : (lambda z: z * Phi(z),                      lambda z: Phi(z) + z * phi(z)),
 "softplus"  : (lambda z: np.log1p(np.exp(z)),             sig),
}
z = np.array([-3., -1., -.2, .3, 1., 3.]);  h = 1e-6
print("g'(z) at z =", z)
for name, (g, dg) in acts.items():
    err = np.abs((g(z + h) - g(z - h)) / (2 * h) - dg(z)).max()
    print(f"  {name:10s}", np.array2string(dg(z), precision=3, floatmode="fixed"),
          f" check {err:.0e}")

# Nielsen's one-neuron toy: map x = 1 to y = 0, 300 steps
def run(w, b, eta, cost):
    out = []
    for t in range(301):
        a = sig(w + b)
        out.append(a)
        delta = a * a * (1 - a) if cost == "quadratic" else a      # dC/dz with y = 0
        w -= eta * delta;  b -= eta * delta
    return np.array(out)
print("\noutput a after      0     50    100    150    200    300 steps")
for cost, eta in [("quadratic", .15), ("cross-ent", .005), ("cross-ent", .15)]:
    for w0, b0 in [(.6, .9), (2., 2.)]:
        a = run(w0, b0, eta, cost)
        print(f"{cost} eta={eta:<5} start {a[0]:.2f}:", "  ".join(f"{a[k]:.3f}" for k in
              (0, 50, 100, 150, 200, 300)))
```

```text
g'(z) at z = [-3.  -1.  -0.2  0.3  1.   3. ]
  sigmoid    [0.045 0.197 0.248 0.244 0.197 0.045]  check 6e-11
  tanh       [0.010 0.420 0.961 0.915 0.420 0.010]  check 3e-11
  ReLU       [0.000 0.000 0.000 1.000 1.000 1.000]  check 1e-10
  leaky .01  [0.010 0.010 0.010 1.000 1.000 1.000]  check 1e-10
  ELU a=1    [0.050 0.368 0.819 1.000 1.000 1.000]  check 1e-10
  GELU       [-0.012 -0.083  0.343  0.732  1.083  1.012]  check 7e-11
  softplus   [0.047 0.269 0.450 0.574 0.731 0.953]  check 9e-11

output a after      0     50    100    150    200    300 steps
quadratic eta=0.15  start 0.82: 0.818  0.387  0.211  0.153  0.124  0.094
quadratic eta=0.15  start 0.98: 0.982  0.976  0.964  0.933  0.789  0.203
cross-ent eta=0.005 start 0.82: 0.818  0.752  0.679  0.605  0.535  0.418
cross-ent eta=0.005 start 0.98: 0.982  0.971  0.954  0.928  0.891  0.780
cross-ent eta=0.15  start 0.82: 0.818  0.079  0.037  0.024  0.018  0.012
cross-ent eta=0.15  start 0.98: 0.982  0.099  0.041  0.026  0.019  0.012
```

Read the second table line by line. With squared error, the neuron that starts at $0.98$ is still at $0.96$ after a hundred steps, and needs three hundred to reach the point where its luckier sister was after a hundred. With cross-entropy at the same rate $0.15$ the two starts are hardly distinguishable after fifty steps. The rate $0.005$ is the one Nielsen quotes for his cross-entropy animation. What counts is how the speed *changes*. With cross-entropy the badly wrong neuron moves its $z$ at full speed from the first step, by about $0.010$ per step. With squared error it starts at $0.005$ per step, although its learning rate is thirty times larger.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Nielsen Ch. 3** | The diagnosis with one neuron, and the derivation of the cross-entropy from the demand that $\sigma'$ disappear. Unsurpassed. |
| **Goodfellow §6.2–6.3** | Output units derived from unnormalized log-probabilities; saturation in softplus form; learned variances; the full catalogue of hidden units with frank uncertainty. |
| **Bishop §5.2** | The table of natural pairs with $\partial E/\partial a_k=y_k-t_k$, and the noise precision by maximum likelihood. |
| **Mitchell §6.5** | Why a network trained for probabilities should minimize cross-entropy: the maximum-likelihood argument, one decade earlier. |
| **Murphy §16.5** | The network as a GLM with learned features, hence the canonical-link result for free. |
| **Ng C1 W3** | Practical advice: ReLU by default, tanh over sigmoid, `Z <= 0` handled in code. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Applying softmax twice.** Most framework losses expect *logits*. If your last layer already is a softmax, the loss applies a second one. Training still runs and the loss still falls, but it can never reach zero: after two softmaxes the most confident of $K=10$ outputs is $e/(e+9)=0.23$.

Check yourself.

> [!CHECKPOINT]
>
> 1. A picture may contain a dog, a car and a tree at once. Softmax or sigmoids? *(Three sigmoids. Softmax forces the probabilities to compete.)*
> 2. Where does $a^2(1-a)$ have its maximum? *(Derivative $2a-3a^2=0$, so $a=2/3$, value $4/27$.)*
> 3. Your targets are $0.3$ and $0.7$ instead of $0$ and $1$. Is cross-entropy still minimal at $a=y$? *(Yes: $\partial\mathcal L/\partial a=(a-y)/(a(1-a))$ vanishes only there. The minimum value is now the binary entropy of $y$ and not zero.)*
> 4. Why does a sigmoid *hidden* unit slow learning even with cross-entropy? *(BP2 multiplies by $\sigma'(z)\le\frac14$ in each hidden layer. The loss cancels only the last one.)*

---

## P7.4 — Backpropagation and Automatic Differentiation

### Step 1 — Intuition

You have a network with a million weights and one number, the loss. You want a million derivatives. The naive way: change one weight a little, run the whole network again, see what happened, and repeat a million times. One gradient step costs a million forward passes.

Backpropagation delivers **all** of them for about the price of *two* forward passes. This is not an approximation. It is the chain rule, plus one habit of good bookkeeping: never compute the same thing twice.

> [!INTUITION]
> Nielsen puts a demon into the network. The demon sits at neuron $j$ of layer $l$ and adds a little change $\Delta z_j$ to its weighted input. The loss changes by about $\frac{\partial\mathcal L}{\partial z_j}\Delta z_j$. If this derivative is large, the demon can do a lot of good by pushing the right way. If it is near zero, the neuron is already as good as it can be, for the moment. So $\delta_j=\partial\mathcal L/\partial z_j$ measures **how much is wrong at this neuron**. Compute the $\delta$'s, and every weight gradient is one multiplication away.

### Step 2 — Visual mental model

Values flow from the inputs to the loss. Then the direction turns, and sensitivities flow back through the same operations in reverse order. At each node they are multiplied by the local slope. The drawing shows one layer.

```mermaid
flowchart TB
    A0["<b>A_prev</b> (n_prev, m)"] --> Z
    W["<b>W</b> (n, n_prev)"] --> Z
    B["<b>b</b> (n, 1)"] --> Z
    Z["<b>Z = W A_prev + b</b><br/>(n, m)"] --> A["<b>A = g(Z)</b><br/>(n, m)"]
    A --> N["<b>later layers, loss J</b>"]
    N ==>|"turn around: dJ = 1"| dA["<b>dA</b><br/>(n, m)"]
    dA ==> dZ["<b>dZ = dA * g'(Z)</b><br/>(n, m)"]
    dZ ==> dA0["<b>dA_prev = W^T dZ</b><br/>(n_prev, m)"]
    dZ ==> dW["<b>dW = dZ A_prev^T / m</b><br/>(n, n_prev)"]
    dZ ==> dB["<b>db = row sums of dZ / m</b><br/>(n, 1)"]
    Z -. "cache Z" .-> dZ
    A0 -. "cache A_prev" .-> dW
    W -. "cache W" .-> dA0

    classDef val fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef par fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef adj fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class A0,Z,A,N val
    class W,B par
    class dA,dZ,dW,dB,dA0 adj
```

*Blue and green: the forward pass with its primal values and parameters. Orange, thick arrows: the reverse pass with the adjoints. Each adjoint has the shape of its primal.*

The dotted arrows are the reason for the **cache**. The reverse pass needs $\mathbf A^{[l-1]}$, $\mathbf Z^{[l]}$ and $\mathbf W^{[l]}$ from the forward pass. Training therefore needs far more memory than prediction: $O(m\sum_ln^{[l]})$ activations must be kept alive.

### Step 3 — Full development

#### Warm-up: Ng's little graph

$J=3(a+bc)$ at $a=5,b=3,c=2$. Break it into single operations:

$$
u=bc=6,\qquad v=a+u=11,\qquad J=3v=33 .
$$

Now walk back and carry at each node the number "how much does $J$ change if I change you":

$$
\bar v=\frac{dJ}{dv}=3,\qquad \bar a=\bar v\cdot1=3,\qquad \bar u=\bar v\cdot1=3,\qquad \bar b=\bar u\cdot c=6,\qquad \bar c=\bar u\cdot b=9 .
$$

Notice that $\bar u$ was used twice, for $b$ and for $c$, and computed once. That is the entire economy of the method. The quantity $\bar v=\partial J/\partial v$ is called the **adjoint** of $v$; in Ng's code it is the variable `dv`.

#### The chain rule on a graph

If a value $x$ feeds several nodes $y_1,\dots,y_k$, its influence on $J$ is the sum over all of them:

$$
\boxed{\;\bar x=\frac{\partial J}{\partial x}=\sum_{i=1}^k\frac{\partial J}{\partial y_i}\frac{\partial y_i}{\partial x}=\sum_{i\,\in\,\text{children}(x)}\bar y_i\,\frac{\partial y_i}{\partial x}\;}
$$

Unroll this completely, and the derivative is a **sum over all paths** from $x$ to $J$ of the product of the slopes along the path. The number of paths grows exponentially with depth. The recursion visits every *edge* once. This is dynamic programming, the same trick as message passing in graphical models (Part 6). The experiment in Step 4 has $2\times10^{14}$ paths and 240 edges.

For vectors, slopes become Jacobians. If $\mathbf y=f(\mathbf x)$, then

$$
\nabla_{\mathbf x}J=\Big(\frac{\partial\mathbf y}{\partial\mathbf x}\Big)^{\!\top}\nabla_{\mathbf y}J .
$$

A layer never has to *build* its Jacobian. It only has to know how to multiply its transpose with a vector. Two such rules carry the whole of this Part. For $\mathbf C=\mathbf A\mathbf B$ with incoming gradient $\mathbf G=\partial J/\partial\mathbf C$:

$$
\frac{\partial J}{\partial\mathbf A}=\mathbf G\mathbf B^\top,\qquad \frac{\partial J}{\partial\mathbf B}=\mathbf A^\top\mathbf G .
$$

(Check with components: $\frac{\partial J}{\partial A_{ij}}=\sum_nG_{in}B_{jn}$. Or check with shapes: there is only one way to multiply $\mathbf G$ and $\mathbf B$ into the shape of $\mathbf A$.) For elementwise $\mathbf y=g(\mathbf x)$ the Jacobian is diagonal, and the rule is $\bar{\mathbf x}=\bar{\mathbf y}\odot g'(\mathbf x)$.

#### The four fundamental equations, line by line

One example. Definitions: $\mathbf z^{[l]}=\mathbf W^{[l]}\mathbf a^{[l-1]}+\mathbf b^{[l]}$, $\mathbf a^{[l]}=g(\mathbf z^{[l]})$, $\delta^{[l]}_j=\partial\mathcal L/\partial z^{[l]}_j$.

> [!MATH]
> **(BP1) The error at the output.** For an elementwise output unit, $\mathcal L$ depends on $z^{[L]}_j$ only through $a^{[L]}_j$:
>
> $$\delta^{[L]}_j=\sum_k\frac{\partial\mathcal L}{\partial a^{[L]}_k}\frac{\partial a^{[L]}_k}{\partial z^{[L]}_j}=\frac{\partial\mathcal L}{\partial a^{[L]}_j}\,g'(z^{[L]}_j)\quad\Longrightarrow\quad\boxed{\boldsymbol\delta^{[L]}=\nabla_{\mathbf a}\mathcal L\odot g'(\mathbf z^{[L]})}$$
>
> For softmax the sum over $k$ does not collapse; use its Jacobian. For matched pairs both roads end at $\mathbf a^{[L]}-\mathbf y$ (P7.3).
>
> **(BP2) From layer $l+1$ to layer $l$.** A change of $z^{[l]}_j$ reaches the loss only through the units of layer $l+1$:
>
> $$\delta^{[l]}_j=\sum_k\frac{\partial\mathcal L}{\partial z^{[l+1]}_k}\frac{\partial z^{[l+1]}_k}{\partial z^{[l]}_j}=\sum_k\delta^{[l+1]}_k\frac{\partial z^{[l+1]}_k}{\partial z^{[l]}_j}.$$
>
> Since $z^{[l+1]}_k=\sum_iW^{[l+1]}_{ki}g(z^{[l]}_i)+b^{[l+1]}_k$, we have $\partial z^{[l+1]}_k/\partial z^{[l]}_j=W^{[l+1]}_{kj}\,g'(z^{[l]}_j)$. Hence
>
> $$\delta^{[l]}_j=g'(z^{[l]}_j)\sum_kW^{[l+1]}_{kj}\delta^{[l+1]}_k\quad\Longrightarrow\quad\boxed{\boldsymbol\delta^{[l]}=\big(\mathbf W^{[l+1]\top}\boldsymbol\delta^{[l+1]}\big)\odot g'(\mathbf z^{[l]})}$$
>
> **(BP3) Bias.** $\partial z^{[l]}_j/\partial b^{[l]}_j=1$, therefore
>
> $$\boxed{\frac{\partial\mathcal L}{\partial\mathbf b^{[l]}}=\boldsymbol\delta^{[l]}}$$
>
> **(BP4) Weight.** $W^{[l]}_{jk}$ enters only $z^{[l]}_j$, with $\partial z^{[l]}_j/\partial W^{[l]}_{jk}=a^{[l-1]}_k$, therefore
>
> $$\frac{\partial\mathcal L}{\partial W^{[l]}_{jk}}=\delta^{[l]}_j\,a^{[l-1]}_k\quad\Longrightarrow\quad\boxed{\frac{\partial\mathcal L}{\partial\mathbf W^{[l]}}=\boldsymbol\delta^{[l]}\,\mathbf a^{[l-1]\top}}$$

This is the first item of the exit test. Learn BP4 as a sentence: *the gradient of a weight is the error at its output end times the activation at its input end.*

**What the equations say about learning.** A weight learns slowly if (i) its input neuron is quiet, $a^{[l-1]}_k\approx0$, or (ii) its output neuron is saturated, $g'(z^{[l]}_j)\approx0$, or (iii) the errors behind it are small. Unroll BP2 down to the first layer:

$$
\boldsymbol\delta^{[1]}=\mathbf D^{[1]}\mathbf W^{[2]\top}\mathbf D^{[2]}\mathbf W^{[3]\top}\cdots\mathbf D^{[L-1]}\mathbf W^{[L]\top}\boldsymbol\delta^{[L]},\qquad\mathbf D^{[l]}=\operatorname{diag}g'(\mathbf z^{[l]}).
$$

A product of $L-1$ matrices either shrinks or grows, exponentially in $L$. With sigmoids every $\mathbf D$ contributes a factor of at most $\frac14$. Five such layers cost a factor of a thousand unless the weights are large. Nielsen measures it in Chapter 5: early layers learn far more slowly than late ones. This **vanishing gradient problem** opens Part 8.

#### Ng's vectorized block

Stack the $\boldsymbol\delta$'s of $m$ examples as columns: `dZ` $=[\boldsymbol\delta^{(1)}\cdots\boldsymbol\delta^{(m)}]$. The batch cost is a mean, so the gradients of the *parameters* are means over examples. The matrix product performs the sum by itself: $\sum_i\boldsymbol\delta^{(i)}\mathbf a^{(i)\top}=\mathrm d\mathbf Z\,\mathbf A^\top$.

$$
\begin{aligned}
\mathrm d\mathbf Z^{[l]}&=\mathrm d\mathbf A^{[l]}\odot g^{[l]\prime}(\mathbf Z^{[l]}) &&(n^{[l]},m)\\
\mathrm d\mathbf W^{[l]}&=\tfrac1m\,\mathrm d\mathbf Z^{[l]}\mathbf A^{[l-1]\top} &&(n^{[l]},n^{[l-1]})\\
\mathrm d\mathbf b^{[l]}&=\tfrac1m\,\texttt{np.sum}(\mathrm d\mathbf Z^{[l]},\ \texttt{axis=1, keepdims=True}) &&(n^{[l]},1)\\
\mathrm d\mathbf A^{[l-1]}&=\mathbf W^{[l]\top}\mathrm d\mathbf Z^{[l]} &&(n^{[l-1]},m)
\end{aligned}
$$

Start with $\mathrm d\mathbf A^{[L]}=-(\mathbf Y/\mathbf A-(1-\mathbf Y)/(1-\mathbf A))$, or better, directly with $\mathrm d\mathbf Z^{[L]}=\mathbf A^{[L]}-\mathbf Y$.

> [!COURSERA]
> **Where does the $\frac1m$ go?** Ng's `dZ` and `dA` are *per-example* derivatives, so they carry no $\frac1m$. Only `dW` and `db` do. Put it into `dZ` *and* into `dW` and you divide by $m^2$: training runs, $m$ times too slowly, and looks like a bad learning rate. A shape check cannot find this bug. A gradient check can.

#### Worked example: one complete step by hand

Two inputs, two sigmoid hidden units, one sigmoid output, cross-entropy, one example $\mathbf x=(1,2)^\top$ with $y=1$:

$$
\mathbf W^{[1]}=\begin{pmatrix}0.5&-0.5\\1&0\end{pmatrix},\quad\mathbf b^{[1]}=\begin{pmatrix}0\\-1\end{pmatrix},\quad\mathbf W^{[2]}=\begin{pmatrix}1&2\end{pmatrix},\quad b^{[2]}=-0.5 .
$$

| Step | Computation | Result |
|---|---|---|
| forward | $\mathbf z^{[1]}=\mathbf W^{[1]}\mathbf x+\mathbf b^{[1]}$ | $(-0.5,\;0)$ |
| | $\mathbf a^{[1]}=\sigma(\mathbf z^{[1]})$ | $(0.37754,\;0.5)$ |
| | $z^{[2]}=0.37754+2(0.5)-0.5$ | $0.87754$ |
| | $a^{[2]}=\sigma(0.87754)$, $\;\mathcal L=-\ln a^{[2]}$ | $0.70631,\quad0.34770$ |
| BP1 | $\delta^{[2]}=a^{[2]}-y$ | $-0.29369$ |
| BP2 | $\mathbf W^{[2]\top}\delta^{[2]}$ | $(-0.29369,\;-0.58738)$ |
| | $\odot\,\mathbf a^{[1]}(1-\mathbf a^{[1]})=(0.23500,\,0.25)$ | $\boldsymbol\delta^{[1]}=(-0.06902,\;-0.14684)$ |
| BP4 | $\mathrm d\mathbf W^{[2]}=\delta^{[2]}\mathbf a^{[1]\top}$ | $(-0.11088,\;-0.14684)$ |
| | $\mathrm d\mathbf W^{[1]}=\boldsymbol\delta^{[1]}\mathbf x^\top$ | $\begin{pmatrix}-0.06902&-0.13804\\-0.14684&-0.29369\end{pmatrix}$ |
| BP3 | $\mathrm db^{[2]},\;\mathrm d\mathbf b^{[1]}$ | $-0.29369;\;(-0.06902,-0.14684)$ |

One step with $\alpha=1$ moves the prediction from $0.706$ to $0.863$ and the loss from $0.348$ to $0.147$. All gradients are negative, so all parameters grow: every one of them wants the output to rise. Do this example once with pen and paper. After that, backpropagation will never be a mystery again.

#### The price

Forward through layer $l$: one product, about $n^{[l]}n^{[l-1]}m$ multiplications. Backward: one product for `dW` and one for `dA_prev`, the same size each. So

$$
\boxed{\;\text{cost(all gradients)}=O(\text{cost(forward)}),\qquad\text{independent of how many parameters there are.}\;}
$$

More generally, reverse mode costs a small constant times the evaluation, for *any* program with one scalar output. Compare the alternatives for $P$ parameters:

| Method | Passes needed | Accuracy | Use |
|---|---|---|---|
| one-sided difference $\frac{J(\theta+\varepsilon)-J(\theta)}\varepsilon$ | $P+1$ forward | $O(\varepsilon)$ | never |
| central difference $\frac{J(\theta+\varepsilon)-J(\theta-\varepsilon)}{2\varepsilon}$ | $2P$ forward | $O(\varepsilon^2)$ | **testing** |
| forward-mode AD | $P$ sweeps | exact | few inputs, many outputs |
| reverse-mode AD | 1 forward + 1 reverse | exact | **training** |

#### Forward mode and reverse mode

A network is a composition $J=f_L\circ\cdots\circ f_1$, so its derivative is a product of Jacobians, $\mathbf J_L\mathbf J_{L-1}\cdots\mathbf J_1$. Matrix multiplication is associative, so all orders give the same result. They do not cost the same.

- **Forward mode** multiplies from the right. It pushes a *direction* $\mathbf v$ of the input through the network next to the values: $\dot{\mathbf y}=\mathbf J\dot{\mathbf x}$, a **Jacobian–vector product** (JVP). One sweep gives the derivative of *all outputs* with respect to *one input direction*. No cache is needed.
- **Reverse mode** multiplies from the left. It pulls a covector back: $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$, a **vector–Jacobian product** (VJP). One sweep gives the derivative of *one output* with respect to *all inputs*. The values must be cached.

A loss has one output and millions of inputs. That is why learning runs in reverse. For a matrix picture: $\mathbf A\mathbf B\mathbf C\mathbf D\,\mathbf d$ with a column at the right end is cheap from the right, and with a row at the left end cheap from the left. In the general case, with branches and unequal sizes, finding the cheapest order is **NP-complete** (Naumann 2008).

#### Symbol-to-number and symbol-to-symbol

Goodfellow §6.5.5–6.5.6 distinguishes two designs of software.

| | **Symbol-to-number** | **Symbol-to-symbol** |
|---|---|---|
| Takes | a graph and input values | a graph |
| Returns | the numerical gradient at these inputs | a *new graph* that computes the gradient |
| Historical examples | Torch, Caffe | Theano, TensorFlow |
| Higher derivatives | need separate code | run the procedure again on the new graph |
| Optimization | what you wrote is what runs | the gradient graph can be simplified and compiled |

The first is what we wrote by hand above. The second treats differentiation as a program transformation: input a program, output a program. Its output is again a graph, so it can be differentiated again. We will need this in P7.5. Modern systems blend the two. PyTorch records the operations as they happen and can record the backward pass as well (`create_graph=True`). JAX transforms functions into functions.

> [!TEACHER NOTE]
> Keep three words apart. **Backpropagation** computes a gradient. **Gradient descent** uses a gradient. **A multilayer network** is one of many things you can differentiate. Goodfellow insists on this because students say "backprop" for all three. And the method was not born in 1986: the reverse accumulation of derivatives appears in Linnainmaa's work of the 1970s, Werbos proposed it for neural networks in 1981, and its roots go to optimal control around 1960. Rumelhart, Hinton and Williams showed what it was *good for*: hidden units that invent useful representations.

#### Gradient checking

Central differences are far too slow for training and perfect for testing. Compare the vectors by their relative distance:

$$
r=\frac{\lVert\mathbf g_{num}-\mathbf g\rVert_2}{\lVert\mathbf g_{num}\rVert_2+\lVert\mathbf g\rVert_2}.
$$

With $\varepsilon\approx10^{-6}$ in double precision, $r\lt10^{-7}$ is a pass and $r\gt10^{-3}$ a bug. Smaller $\varepsilon$ is not better. The truncation error falls like $\varepsilon^2$, but rounding error grows like $10^{-16}/\varepsilon$, and the sum is smallest near $\varepsilon\sim10^{-5}$. Around ReLU corners a check can fail honestly, when $\pm\varepsilon$ straddles the kink.

### Step 4 — Algorithmic recipe

1. **Forward.** For $l=1..L$ compute $\mathbf Z^{[l]},\mathbf A^{[l]}$; cache $(\mathbf A^{[l-1]},\mathbf Z^{[l]})$.
2. **Turn.** $\mathrm d\mathbf Z^{[L]}=\mathbf A^{[L]}-\mathbf Y$.
3. **Backward.** For $l=L..1$: `dW`, `db`, then `dA_prev`, then the `dZ` of the layer below.
4. **Update** all parameters, *after* the entire backward pass: $\mathbf W\leftarrow\mathbf W-\alpha\,\mathrm d\mathbf W$.
5. **Check** once with central differences on a tiny network. Then remove the check.
6. Cost: two to three forward passes in time, $O(m\sum_ln^{[l]})$ in memory.

First the general engine, in forty lines. It knows nothing about neural networks.

```python
# Block 4a — a complete reverse-mode autodiff engine, and forward mode beside it
import math

class Var:
    def __init__(self, val, parents=()):           # parents: (Var, local derivative)
        self.val, self.parents, self.bar = val, parents, 0.0
    def __add__(s, o):  o = wrap(o); return Var(s.val + o.val, ((s, 1.0), (o, 1.0)))
    def __mul__(s, o):  o = wrap(o); return Var(s.val * o.val, ((s, o.val), (o, s.val)))
    __radd__, __rmul__ = __add__, __mul__
    def __sub__(s, o):  return s + (-1.0) * wrap(o)
    def tanh(s):        t = math.tanh(s.val); return Var(t, ((s, 1 - t * t),))
    def backward(self):
        order, seen = [], set()
        def visit(v):                              # topological sort
            if id(v) not in seen:
                seen.add(id(v))
                for p, _ in v.parents: visit(p)
                order.append(v)
        visit(self);  self.bar = 1.0
        for v in reversed(order):                  # each edge is used exactly once
            for p, d in v.parents: p.bar += v.bar * d
        return sum(len(v.parents) for v in order)
wrap = lambda x: x if isinstance(x, Var) else Var(float(x))

a, b, c = Var(5), Var(3), Var(2)                   # Ng: J = 3 (a + b c)
J = 3 * (a + b * c);  J.backward()
print("J =", J.val, "| dJ/da, dJ/db, dJ/dc =", a.bar, b.bar, c.bar)

w, b = Var(0.4), Var(-0.1)                         # one neuron, squared loss, x = 2, y = 1
e = (w * 2 + b).tanh() - 1;  L = e * e;  L.backward()
t = math.tanh(0.7);  print(f"neuron: dL/dw = {w.bar:.6f}, by hand {2*(t-1)*(1-t*t)*2:.6f}")

x = Var(0.3);  y = x                               # 30 levels, each uses y three times
for _ in range(30): y = 3.44 * (y - y * y)
edges = y.backward()
def f(t):
    for _ in range(30): t = 3.44 * (t - t * t)
    return t
print(f"30 levels: dy/dx = {x.bar:.7f}, finite difference = "
      f"{(f(.3 + 1e-6) - f(.3 - 1e-6)) / 2e-6:.7f}")
print(f"           edges visited {edges}, distinct paths x -> y: 3^30 = {3**30:.2e}")

# Forward mode: carry (value, derivative) pairs; one sweep per INPUT direction
def J_dual(a, b, c):
    mul = lambda u, v: (u[0] * v[0], u[1] * v[0] + u[0] * v[1])
    add = lambda u, v: (u[0] + v[0], u[1] + v[1])
    return mul((3, 0), add(a, mul(b, c)))
print("forward mode, three sweeps:", [J_dual(*[(v, float(i == k)) for i, v in
      enumerate((5, 3, 2))])[1] for k in range(3)])
```

```text
J = 33.0 | dJ/da, dJ/db, dJ/dc = 3.0 6.0 9.0
neuron: dL/dw = -1.004494, by hand -1.004494
30 levels: dy/dx = -3.7429213, finite difference = -3.7429219
           edges visited 240, distinct paths x -> y: 3^30 = 2.06e+14
forward mode, three sweeps: [3.0, 6.0, 9.0]
```

Each of the thirty levels uses $y$ three times, so there are $3^{30}$ paths. The engine visits 240 edges and agrees with the finite difference. Now the network version, written exactly like the four equations:

```python
# Block 4b — the vectorized L-layer backward pass, with a gradient check
import numpy as np
rng = np.random.default_rng(1)
sig = lambda z: 1 / (1 + np.exp(-z))
G  = {"relu": lambda z: np.maximum(0, z), "tanh": np.tanh, "sigmoid": sig}
dG = {"relu": lambda z: (z > 0) * 1.0, "tanh": lambda z: 1 - np.tanh(z)**2,
      "sigmoid": lambda z: sig(z) * (1 - sig(z))}

def init(dims, scale=1.0):
    P = {}
    for l in range(1, len(dims)):
        P[f"W{l}"] = scale * rng.normal(size=(dims[l], dims[l-1])) / np.sqrt(dims[l-1])
        P[f"b{l}"] = np.zeros((dims[l], 1))
    return P

def forward(X, P, acts):
    A, caches = X, []
    for l, g in enumerate(acts, start=1):
        Z = P[f"W{l}"] @ A + P[f"b{l}"]
        assert Z.shape == (P[f"W{l}"].shape[0], X.shape[1])
        caches.append((A, Z));  A = G[g](Z)
    return A, caches

def cost(AL, Y):
    return float(-np.sum(Y * np.log(AL) + (1 - Y) * np.log(1 - AL)) / Y.shape[1])

def backward(AL, Y, caches, P, acts):
    grads, L, m = {}, len(acts), Y.shape[1]
    dA = -(Y / AL - (1 - Y) / (1 - AL))                          # per-example dL/da
    for l in range(L, 0, -1):
        A_prev, Z = caches[l-1]
        dZ = dA * dG[acts[l-1]](Z)                               # BP1 (l = L), BP2
        grads[f"b{l}"] = dZ.sum(axis=1, keepdims=True) / m       # BP3
        grads[f"W{l}"] = dZ @ A_prev.T / m                       # BP4
        dA = P[f"W{l}"].T @ dZ                                   # dA_prev, feeds BP2
        assert grads[f"W{l}"].shape == P[f"W{l}"].shape
    return grads

def grad_check(X, Y, P, acts, eps=1e-6):
    g = backward(*(lambda r: (r[0], Y, r[1]))(forward(X, P, acts)), P, acts)
    num, ana = [], []
    for k in P:
        for i in np.ndindex(P[k].shape):
            old = P[k][i]
            P[k][i] = old + eps;  Jp = cost(forward(X, P, acts)[0], Y)
            P[k][i] = old - eps;  Jm = cost(forward(X, P, acts)[0], Y)
            P[k][i] = old
            num.append((Jp - Jm) / (2 * eps));  ana.append(g[k][i])
    num, ana = np.array(num), np.array(ana)
    return np.linalg.norm(num - ana) / (np.linalg.norm(num) + np.linalg.norm(ana)), len(num)

X = rng.normal(size=(4, 7));  Y = (rng.random((1, 7)) > .5) * 1.0
for dims, acts in [((4, 5, 1), ("tanh", "sigmoid")),
                   ((4, 6, 5, 3, 1), ("relu", "tanh", "relu", "sigmoid"))]:
    P = init(dims);  r, n = grad_check(X, Y, P, acts)
    print(f"dims {dims}: {n} parameters, relative error {r:.1e}, "
          f"cost evaluations: {2*n}")
```

```text
dims (4, 5, 1): 31 parameters, relative error 4.3e-10, cost evaluations: 62
dims (4, 6, 5, 3, 1): 87 parameters, relative error 8.4e-10, cost evaluations: 174
```

This is the third item of the exit test, passed with two orders of magnitude to spare. The check itself used 174 evaluations of the cost for 87 parameters; the analytic gradient used one forward and one backward pass.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Nielsen Ch. 2** | The demon, the four equations, what they say about slow learning, and the sum over paths. The best place to understand *why*. |
| **Goodfellow §6.5** | Backpropagation as an algorithm on general graphs; operations with `bprop` methods; symbol-to-symbol; complexity; history. The best place to understand *how general* it is. |
| **Bishop §5.3** | The compact derivation with $\delta_j=h'(a_j)\sum_kw_{kj}\delta_k$; $O(W)$ against $O(W^2)$; the Jacobian by the same recursion. |
| **Ng C1 W3–W4** | The vectorized block with shapes and caches; per-example derivatives with $\frac1m$ only at the parameters. |
| **Mitchell §4.5** | Stochastic (per example) updates with $\delta$ of opposite sign; local minima; momentum; stopping criteria. |
| **Murphy §16.5.4** | The derivation as a GLM plus one application of the chain rule. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Updating too early.** If you change $\mathbf W^{[l]}$ before computing $\mathrm d\mathbf A^{[l-1]}=\mathbf W^{[l]\top}\mathrm d\mathbf Z^{[l]}$, the error is sent back through weights that were not used in the forward pass. The result is not the gradient of anything. It often trains anyway, a little worse, which is why this bug survives code reviews.

One more trap is about time and not about truth.

> [!PITFALL]
> **The silent change of precision.** If `X` and `W` are `float32` and the labels `Y` are integers, then `A - Y` is `float64`, and every following matrix product first converts its inputs. When this Part was prepared, exactly this mistake made one matrix product of the laboratory about four to eight times slower. Cast the labels once: `Y = Y.astype(np.float32)`.

Check yourself.

> [!CHECKPOINT]
>
> 1. Rewrite the four equations for a linear network, $g(z)=z$. *($\boldsymbol\delta^{[L]}=\nabla_{\mathbf a}\mathcal L$; $\boldsymbol\delta^{[l]}=\mathbf W^{[l+1]\top}\boldsymbol\delta^{[l+1]}$; BP3 and BP4 unchanged.)*
> 2. Why does the reverse pass need the forward values, while forward-mode AD does not need a cache? *(The local slopes depend on the values. Reverse mode uses them in the opposite order of their creation, so they must wait. Forward mode uses each at once.)*
> 3. A network has 3 inputs and 1000 outputs and you want the full Jacobian. Which mode? *(Forward: 3 sweeps against 1000.)*
> 4. What does the gradient of a max operation do? *(It routes the entire gradient to the winner and gives the losers zero. Addition copies the gradient; multiplication exchanges the factors.)*

---

## P7.5 — Jacobians, Exact Hessians and the Outer-Product Approximation

### Step 1 — Intuition

The gradient tells you which way is down. It does not tell you how far the slope will last. For that you need curvature, and curvature of $W$ parameters is a $W\times W$ table. For a small network of $10^6$ weights that is $10^{12}$ numbers, four terabytes in single precision. You will never see it.

And yet there are three cheap windows onto this giant object. You can look at its diagonal. You can replace it by a sum of outer products. And, the most beautiful one, you can multiply it by any vector *exactly* for the price of about two gradients, without ever knowing a single entry.

> [!INTUITION]
> You are blindfolded in a valley and hold a very good instrument: it tells you the slope where you stand. Take the reading, make a tiny step in direction $\mathbf v$, take the reading again. The *change of the slope* is the Hessian times $\mathbf v$. You learned how the valley bends along your step without a map of the valley. The R-operator is this experiment with a step of length zero.

### Step 2 — Visual mental model

Near a minimum the loss is a bowl, and its contours are ellipses. The axes point along the eigenvectors $\mathbf u_i$ of $\mathbf H$, and their lengths are proportional to $\lambda_i^{-1/2}$: a large eigenvalue means a steep, *narrow* direction. Four portraits of the same bowl:

| Portrait | What it keeps | Storage | Picture |
|---|---|---|---|
| exact $\mathbf H$ | everything, also saddles | $O(W^2)$ | the tilted ellipse |
| outer product | the part that cannot be negative | $O(W^2)$, or as factors | a tilted ellipse, never a saddle |
| diagonal | curvature along each axis | $O(W)$ | an ellipse forced to stand upright |
| $\mathbf H\mathbf v$ | one direction, exactly | $O(W)$ | one cut through the bowl |

### Step 3 — Full development

Notation of this module: $W$ in plain type counts all parameters, $\mathbf w\in\mathbb R^W$ is the vector of all of them, and $E=\sum_nE_n$ is a sum over examples as in Bishop.

#### The Jacobian of a network

$J_{ki}=\partial\hat y_k/\partial x_i$ asks how the outputs react to the *inputs*. It measures sensitivity to measurement errors, $\Delta\hat y_k\approx\sum_iJ_{ki}\Delta x_i$, and allows the network to be one trainable module in a larger differentiable system. Run the backward recursion once per output, started with a unit vector:

$$
\frac{\partial\hat y_k}{\partial z^{[l]}_j}=g'(z^{[l]}_j)\sum_iW^{[l+1]}_{ij}\frac{\partial\hat y_k}{\partial z^{[l+1]}_i},\qquad J_{ki}=\sum_jW^{[1]}_{ji}\frac{\partial\hat y_k}{\partial z^{[1]}_j}.
$$

At the output start with $\partial\hat y_k/\partial z^{[L]}_i$, that is $\mathbb 1[k=i]$ for linear units, $\mathbb 1[k=i]\,\hat y_k(1-\hat y_k)$ for sigmoids and $\hat y_k(\mathbb 1[k=i]-\hat y_i)$ for softmax. In matrix form, for linear outputs, $\mathbf J=\mathbf W^{[L]}\mathbf D^{[L-1]}\mathbf W^{[L-1]}\cdots\mathbf D^{[1]}\mathbf W^{[1]}$. The same technique with the *weights* at the end of the line gives the vectors $\mathbf g_n=\nabla_{\mathbf w}\hat y_n$ that we need next.

#### Why care about the Hessian

Bishop lists the customers: fast optimizers; quick re-training after a small change of the data; pruning (which weights can be removed at least cost?); and, for us in P7.8, the Laplace approximation of a Bayesian network, which needs $\mathbf H$, its determinant and its inverse.

#### The outer-product (Gauss–Newton) approximation

Take one output and squared error, $E=\frac12\sum_n(\hat y_n-y_n)^2$. Differentiate twice:

$$
\nabla E=\sum_n(\hat y_n-y_n)\,\mathbf g_n,\qquad
\mathbf H=\nabla\nabla E=\underbrace{\sum_n\mathbf g_n\mathbf g_n^\top}_{\text{first derivatives only}}+\underbrace{\sum_n(\hat y_n-y_n)\,\nabla\nabla\hat y_n}_{\text{second derivatives}} .
$$

Drop the second sum:

$$
\boxed{\;\mathbf H\approx\mathbf H_{GN}=\sum_n\mathbf g_n\mathbf g_n^\top,\qquad\mathbf g_n=\nabla_{\mathbf w}\hat y_n=\nabla_{\mathbf w}z_n\;}
$$

**Why may we drop it?** If the network fits well, the residuals $\hat y_n-y_n$ are small. Even if they are not small, the best possible regression function is $\mathbb E[y\mid\mathbf x]$, for which the residuals are zero *on average* and uncorrelated with $\nabla\nabla\hat y_n$. The second sum is then a sum of random signs. Both arguments hold only **near a good minimum of a well-specified network**. Far away the approximation can be bad, as the experiment shows.

**For cross-entropy** the residual term is dropped in the same way, and the curvature of the matched loss with respect to $z$ appears as a weight:

$$
\mathbf H\approx\sum_n\hat y_n(1-\hat y_n)\,\mathbf g_n\mathbf g_n^\top,\qquad\mathbf g_n=\nabla_{\mathbf w}z_n^{[L]},\qquad
\mathbf H\approx\sum_n\mathbf G_n^\top\big(\operatorname{diag}\hat{\mathbf y}_n-\hat{\mathbf y}_n\hat{\mathbf y}_n^\top\big)\mathbf G_n\ \text{ (softmax)}.
$$

You have met this matrix. For a network without hidden layer it is exactly the IRLS Hessian $\mathbf X^\top\mathbf R\mathbf X$ of P2.6.

Three properties make it valuable:

1. **It is positive semidefinite,** since $\mathbf v^\top\mathbf H_{GN}\mathbf v=\sum_n(\mathbf g_n^\top\mathbf v)^2\ge0$. The true Hessian often is not.
2. **It needs only first derivatives,** one backward pass per example (and per output).
3. **It can be inverted on the fly.** Start with $\mathbf H_0=\alpha\mathbf I$ and add one example at a time. By Sherman–Morrison (P1.5),

$$
\mathbf H_{n+1}^{-1}=\mathbf H_n^{-1}-\frac{\mathbf H_n^{-1}\mathbf g_{n+1}\mathbf g_{n+1}^\top\mathbf H_n^{-1}}{1+\mathbf g_{n+1}^\top\mathbf H_n^{-1}\mathbf g_{n+1}},\qquad O(W^2)\text{ per example.}
$$

> [!PITFALL]
> **Two different vectors are called $\mathbf g_n$.** In the outer-product approximation $\mathbf g_n$ is the gradient of the network's **output**. If you insert the gradient of the **loss**, $\nabla E_n=(\hat y_n-y_n)\mathbf g_n$, you get $\sum_n(\hat y_n-y_n)^2\mathbf g_n\mathbf g_n^\top$. That is the *empirical Fisher matrix*, which goes to zero as the fit becomes perfect, while the curvature does not. Many papers and libraries call both of them "Gauss–Newton".

**Levenberg–Marquardt** builds an optimizer from it: $\Delta\mathbf w=-(\mathbf H_{GN}+\lambda\mathbf I)^{-1}\nabla E$. A large $\lambda$ gives a small gradient step, a small $\lambda$ a Newton step. Because $\mathbf H_{GN}+\lambda\mathbf I$ is positive definite, every step is a descent direction. For networks with some hundred weights and squared error it is still hard to beat.

#### The diagonal approximation

Apply the chain rule twice and keep only $\partial^2E_n/\partial w_{ji}^2$:

$$
\frac{\partial^2E_n}{\partial w_{ji}^2}=\frac{\partial^2E_n}{\partial z_j^2}\,a_i^2,\qquad
\frac{\partial^2E_n}{\partial z_j^2}=g'(z_j)^2\sum_k\sum_{k'}w_{kj}w_{k'j}\frac{\partial^2E_n}{\partial z_k\partial z_{k'}}+g''(z_j)\sum_kw_{kj}\frac{\partial E_n}{\partial z_k}.
$$

If one also neglects the off-diagonal terms $k\ne k'$ of the *inner* sum, the recursion costs $O(W)$, like backpropagation. The diagonal is trivially inverted. But Hessians of networks are strongly **non-diagonal**: change an incoming weight and you can compensate with an outgoing one, which is precisely an off-diagonal entry. Bishop warns to use it with care. In our experiment it misses more than 70% of the matrix.

#### The exact Hessian of a two-layer network

For small networks everything can be written down. Let $\hat y_k=\sum_jw^{(2)}_{kj}a_j$ with $a_j=g(z_j)$, $z_j=\sum_iw^{(1)}_{ji}x_i$, and define $\delta_k=\partial E_n/\partial z^{[2]}_k$ and $M_{kk'}=\partial^2E_n/\partial z^{[2]}_k\partial z^{[2]}_{k'}$ (the identity for squared error).

$$
\begin{aligned}
\text{both in layer 2:}\quad&\frac{\partial^2E_n}{\partial w^{(2)}_{kj}\partial w^{(2)}_{k'j'}}=a_ja_{j'}M_{kk'}\\
\text{both in layer 1:}\quad&\frac{\partial^2E_n}{\partial w^{(1)}_{ji}\partial w^{(1)}_{j'i'}}=x_ix_{i'}\Big[g''(z_j)\mathbb 1[j=j']\sum_kw^{(2)}_{kj}\delta_k+g'(z_j)g'(z_{j'})\sum_{k,k'}w^{(2)}_{kj}w^{(2)}_{k'j'}M_{kk'}\Big]\\
\text{one in each:}\quad&\frac{\partial^2E_n}{\partial w^{(1)}_{ji}\partial w^{(2)}_{kj'}}=x_i\,g'(z_j)\Big[\delta_k\mathbb 1[j=j']+a_{j'}\sum_{k'}w^{(2)}_{k'j}M_{kk'}\Big]
\end{aligned}
$$

> [!MATH]
> **The mixed block, derived.** Start from BP4 for the second layer: $\partial E_n/\partial w^{(2)}_{kj'}=\delta_ka_{j'}$. Differentiate with respect to $w^{(1)}_{ji}$. Both factors depend on it.
>
> *First factor.* $\dfrac{\partial\delta_k}{\partial w^{(1)}_{ji}}=\sum_{k'}M_{kk'}\dfrac{\partial z^{[2]}_{k'}}{\partial w^{(1)}_{ji}}=\sum_{k'}M_{kk'}w^{(2)}_{k'j}\,g'(z_j)\,x_i$.
>
> *Second factor.* $\dfrac{\partial a_{j'}}{\partial w^{(1)}_{ji}}=\mathbb 1[j=j']\,g'(z_j)\,x_i$.
>
> Product rule, factor out $x_ig'(z_j)$: the third line above. $\blacksquare$ (Bishop's printed (5.95) exchanges $j$ and $j'$ in part of the formula; the code confirms the version given here to ten digits.)

The computation is $O(W^2)$ per example, and no method can do better, because there are $W^2$ entries to write down. As a check use central differences of the **gradient**, $\mathbf H_{\cdot i}\approx[\nabla E(\mathbf w+\varepsilon\mathbf e_i)-\nabla E(\mathbf w-\varepsilon\mathbf e_i)]/2\varepsilon$: also $O(W^2)$, where double differences of $E$ itself would cost $O(W^3)$.

#### $\mathbf H\mathbf v$ without $\mathbf H$: the R-operator

Many algorithms never need $\mathbf H$, only products $\mathbf H\mathbf v$: conjugate gradients, Lanczos for eigenvalues, influence functions. Observe that

$$
\mathbf H\mathbf v=\lim_{r\to0}\frac{\nabla E(\mathbf w+r\mathbf v)-\nabla E(\mathbf w)}r=\frac{d}{dr}\nabla E(\mathbf w+r\mathbf v)\Big|_{r=0}.
$$

This is a *directional derivative of the gradient code*. Define $\mathcal R\{q\}=\frac{d}{dr}q(\mathbf w+r\mathbf v)\big|_{r=0}$ for any quantity $q$ computed along the way. $\mathcal R$ is an ordinary derivative, so it obeys the product and chain rules, and $\mathcal R\{\mathbf w\}=\mathbf v$, $\mathcal R\{\mathbf x\}=\mathbf 0$. Apply it to **every line** of the forward and backward pass (Pearlmutter 1994):

| Line of the program (linear output, squared error) | The same line under $\mathcal R$ |
|---|---|
| $\mathbf z=\mathbf W^{(1)}\mathbf x$ | $\mathcal R\{\mathbf z\}=\mathbf V^{(1)}\mathbf x$ |
| $\mathbf a=g(\mathbf z)$ | $\mathcal R\{\mathbf a\}=g'(\mathbf z)\odot\mathcal R\{\mathbf z\}$ |
| $\hat{\mathbf y}=\mathbf W^{(2)}\mathbf a$ | $\mathcal R\{\hat{\mathbf y}\}=\mathbf W^{(2)}\mathcal R\{\mathbf a\}+\mathbf V^{(2)}\mathbf a$ |
| $\boldsymbol\delta_2=\hat{\mathbf y}-\mathbf y$ | $\mathcal R\{\boldsymbol\delta_2\}=\mathcal R\{\hat{\mathbf y}\}$ |
| $\boldsymbol\delta_1=g'(\mathbf z)\odot\mathbf W^{(2)\top}\boldsymbol\delta_2$ | $g''(\mathbf z)\odot\mathcal R\{\mathbf z\}\odot\mathbf W^{(2)\top}\boldsymbol\delta_2+g'(\mathbf z)\odot\big(\mathbf V^{(2)\top}\boldsymbol\delta_2+\mathbf W^{(2)\top}\mathcal R\{\boldsymbol\delta_2\}\big)$ |
| $\nabla_{\mathbf W^{(2)}}E=\boldsymbol\delta_2\mathbf a^\top$ | $\mathcal R\{\boldsymbol\delta_2\}\mathbf a^\top+\boldsymbol\delta_2\mathcal R\{\mathbf a\}^\top$ |
| $\nabla_{\mathbf W^{(1)}}E=\boldsymbol\delta_1\mathbf x^\top$ | $\mathcal R\{\boldsymbol\delta_1\}\mathbf x^\top$ |

The last two lines together *are* $\mathbf H\mathbf v$. No limit, no $\varepsilon$, no matrix.

$$
\boxed{\;\text{one product }\mathbf H\mathbf v\text{ costs }O(W)\text{: a constant number }O(1)\text{ of forward and backward passes}\;}
$$

In the language of P7.4 this is *forward mode over reverse mode*. With symbol-to-symbol software there is a second way in one line (Goodfellow §6.5.10): $\mathbf H\mathbf v=\nabla_{\mathbf w}\big[(\nabla_{\mathbf w}E)^\top\mathbf v\big]$, treating $\mathbf v$ as a constant. That is *reverse over reverse*. If you really need all of $\mathbf H$, take $\mathbf v=\mathbf e_1,\dots,\mathbf e_W$ and collect the columns.

#### Worked example: the smallest interesting network

$\hat y=v\tanh(wx)$ with $w=1,\ v=2,\ x=1$, target $y=1$. Then $a=\tanh1=0.7616$, $g'=1-a^2=0.4200$, $g''=-2ag'=-0.6397$, $\hat y=1.5232$, residual $e=0.5232$.

$$
\nabla E=\begin{pmatrix}e\,v\,g'\,x\\e\,a\end{pmatrix}=\begin{pmatrix}0.4395\\0.3985\end{pmatrix},
$$

$$
\mathbf H=\begin{pmatrix}(vg'x)^2+e\,v\,g''x^2&x\,g'(e+av)\\\cdot&a^2\end{pmatrix}=\begin{pmatrix}0.0361&0.8594\\0.8594&0.5800\end{pmatrix}.
$$

Its eigenvalues are $-0.593$ and $1.210$: a **saddle**, in a network with two weights. The outer product gives $\mathbf g\mathbf g^\top=\begin{pmatrix}0.7055&0.6397\\0.6397&0.5800\end{pmatrix}$, positive semidefinite, and it does not see the saddle.

Now $\mathbf H\mathbf v$ for the direction $(1,-1)$ by the table: $\mathcal R\{z\}=1$, $\mathcal R\{a\}=0.4200$, $\mathcal R\{\hat y\}=2(0.4200)-0.7616=0.0784$. Then $\mathcal R\{\delta_1\}=-0.6397\cdot1\cdot2\cdot0.5232+0.4200\,(-0.5232+2\cdot0.0784)=-0.8233$, and for the second weight $0.0784\cdot0.7616+0.5232\cdot0.4200=0.2794$. Compare with the matrix: $0.0361-0.8594=-0.8233$ and $0.8594-0.5800=0.2794$. The same.

### Step 4 — Algorithmic recipe

1. Need only products? Use $\mathbf H\mathbf v$: $O(W)$ per product.
2. Need an inverse or a determinant near a good minimum? Use the outer product, plus $\alpha\mathbf I$ from the prior.
3. Need the smallest and largest eigenvalue? Lanczos or power iteration on $\mathbf H\mathbf v$.
4. Need the exact matrix of a small network? Blocks, or $W$ products $\mathbf H\mathbf e_i$. Verify with differences of gradients.
5. The diagonal is the last resort. Say so when you use it.

```python
# Block 5 — Jacobian, exact Hessian, Hv by the R-operator, Gauss-Newton, diagonal
import numpy as np
rng = np.random.default_rng(3)
D, M, K, N = 3, 4, 2, 40                           # two-layer tanh net, linear outputs
X = rng.normal(size=(D, N));  T = np.vstack([np.sin(X[0]) + X[1], X[1] * X[2]])
nW1 = M * D
unpack = lambda w: (w[:nW1].reshape(M, D), w[nW1:].reshape(K, M))

def grad(w):                                       # E = 1/2 sum_n |y_n - t_n|^2
    W1, W2 = unpack(w)
    A = W1 @ X;  Zh = np.tanh(A);  dk = W2 @ Zh - T
    dj = (1 - Zh**2) * (W2.T @ dk)
    return np.concatenate([(dj @ X.T).ravel(), (dk @ Zh.T).ravel()])

def Hv(w, v):                                      # Pearlmutter: push v through BOTH passes
    (W1, W2), (V1, V2) = unpack(w), unpack(v)
    A = W1 @ X;   Zh = np.tanh(A);  h1 = 1 - Zh**2;  h2 = -2 * Zh * h1
    RA = V1 @ X;  RZ = h1 * RA;     RY = W2 @ RZ + V2 @ Zh          # R{forward}
    dk = W2 @ Zh - T;  back = W2.T @ dk;  dj = h1 * back
    Rdk = RY                                                        # R{backward}
    Rdj = h2 * RA * back + h1 * (V2.T @ dk + W2.T @ Rdk)
    return np.concatenate([(Rdj @ X.T).ravel(), (Rdk @ Zh.T + dk @ RZ.T).ravel()])

def exact_hessian(w):                              # Bishop (5.93)-(5.95), M_kk' = I
    W1, W2 = unpack(w);  H = np.zeros((w.size, w.size))
    for n in range(N):
        x = X[:, n];  a = W1 @ x;  z = np.tanh(a);  h1 = 1 - z**2;  h2 = -2 * z * h1
        d = W2 @ z - T[:, n]
        H11 = np.diag(h2 * (W2.T @ d)) + np.outer(h1, h1) * (W2.T @ W2)       # (j,j')
        H12 = (np.einsum('k,jp->jkp', d, np.eye(M)) + np.einsum('p,kj->jkp', z, W2)
               ) * h1[:, None, None]                                         # (j; k,j')
        H22 = np.kron(np.eye(K), np.outer(z, z))
        H[:nW1, :nW1] += np.kron(H11, np.outer(x, x))
        C = np.einsum('i,jkp->jikp', x, H12).reshape(nW1, K * M)
        H[:nW1, nW1:] += C;  H[nW1:, :nW1] += C.T;  H[nW1:, nW1:] += H22
    return H

def gauss_newton(w):                               # sum_n J_n^T J_n, J_n is K x W
    W1, W2 = unpack(w);  H = np.zeros((w.size, w.size))
    for n in range(N):
        x = X[:, n];  z = np.tanh(W1 @ x)
        J1 = np.einsum('kj,j,i->kji', W2, 1 - z**2, x).reshape(K, -1)
        J = np.hstack([J1, np.kron(np.eye(K), z)]);  H += J.T @ J
    return H

rel = lambda A, B: np.linalg.norm(A - B) / np.linalg.norm(B)
w0 = rng.normal(size=nW1 + K * M);  W = w0.size;  I = np.eye(W)
w = w0.copy()                                      # train with Levenberg-Marquardt
for it in range(200): w -= np.linalg.solve(gauss_newton(w) + 0.1 * I, grad(w))

for name, u in [("random weights ", w0), ("after training", w)]:
    H = exact_hessian(u);  e = 1e-5
    Hfd = np.array([(grad(u + e * i) - grad(u - e * i)) / (2 * e) for i in I])
    v = rng.normal(size=W);  GN = gauss_newton(u);  ev = np.linalg.eigvalsh(H)
    print(f"{name}: W = {W}, |grad| = {np.linalg.norm(grad(u)):.1e}")
    print(f"  exact vs finite differences {rel(H, Hfd):.1e} | R-operator vs H v "
          f"{rel(Hv(u, v), H @ v):.1e}")
    print(f"  Gauss-Newton error {rel(GN, H):.3f} | diagonal-only error "
          f"{rel(np.diag(np.diag(H)), H):.3f}")
    print(f"  eigenvalues of H: min {ev[0]:.3f}, max {ev[-1]:.1f}, "
          f"negative: {(ev < -1e-6).sum()}"
          f" | of GN: min {np.linalg.eigvalsh(GN)[0]:.4f}")
```

```text
random weights : W = 20, |grad| = 7.6e+01
  exact vs finite differences 3.2e-10 | R-operator vs H v 1.9e-16
  Gauss-Newton error 0.524 | diagonal-only error 0.802
  eigenvalues of H: min -28.185, max 76.8, negative: 7 | of GN: min 0.0567
after training: W = 20, |grad| = 1.7e-02
  exact vs finite differences 2.9e-10 | R-operator vs H v 1.8e-16
  Gauss-Newton error 0.006 | diagonal-only error 0.729
  eigenvalues of H: min 0.001, max 10271.8, negative: 0 | of GN: min 0.0000
```

At random weights seven of the twenty eigenvalues are negative and Gauss–Newton is wrong by half. After training the residuals are small, and the same approximation is within 0.6% of the truth. The diagonal remains wrong in both places. The R-operator agrees with $\mathbf H\mathbf v$ to machine precision, always. Note also the spread of the eigenvalues after training, from $0.001$ to $10^4$. This ill-conditioning is the first enemy of gradient descent in Part 8.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Bishop §5.3.4, §5.4** | The complete tour: Jacobian, diagonal, outer product, sequential inverse, finite differences, exact blocks, R-operator. No other book in our library comes close. |
| **Goodfellow §6.5.10** | $\mathbf H\mathbf v$ as the gradient of $(\nabla f)^\top\mathbf v$; why software never builds $\mathbf H$; Krylov methods. |
| **Murphy §16.5.7** | The customer: $\mathbf A=\beta\mathbf H+\alpha\mathbf I$; the warning that diagonal approximations are usually very inaccurate. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **"The Hessian of a ReLU network is zero."** The second derivative $g''$ is zero almost everywhere, so the terms with $g''$ vanish. The products $g'(z_j)g'(z_{j'})\sum w\,w\,M$ and the mixed blocks remain. The Hessian of a ReLU network is very much alive.

Check yourself.

> [!CHECKPOINT]
>
> 1. What is the rank of $\sum_{n=1}^N\mathbf g_n\mathbf g_n^\top$ at most, and why does it matter when $W\gt N$? *($\min(N,W)$. With fewer examples than weights it is singular, so $\alpha\mathbf I$ or $\lambda\mathbf I$ is a necessity.)*
> 2. For which models is the outer product exact with squared error? *(For models linear in $\mathbf w$: $\nabla\nabla\hat y=\mathbf 0$.)*
> 3. You want the largest eigenvalue of a network with $10^7$ weights. How? *(Power iteration: $\mathbf v\leftarrow\mathbf H\mathbf v/\lVert\mathbf H\mathbf v\rVert$, each step costs about two gradients. It finds the eigenvalue of largest absolute value.)*
> 4. Why does the empirical Fisher vanish at a perfect fit? *(It contains the squared residual as a factor.)*

---

## P7.6 — The Universal Approximation Theorem

### Step 1 — Intuition

A linear model can represent only linear functions. We bought more power with hidden layers. How much more? The answer is a surprise: with **one** hidden layer you can already approximate *every* continuous function on a bounded region, as closely as you like. There is no need for a special architecture for each kind of function. The network that recognizes digits and the network that prices houses are one family.

Most books quote the theorem and move on. We will *build* the function, with our hands, following Nielsen. No training, no analysis beyond drawing.

> [!INTUITION]
> Give a child enough wooden blocks and ask for the skyline of a city. The child cannot carve curves. But a row of thin blocks of the right heights follows any skyline, and thinner blocks follow it better. A pair of hidden neurons is one block. The rest is patience.

### Step 2 — Visual mental model

![Michael Nielsen's Visual Proof of the Universal Approximation Theorem](figures/fig18_universal_approx_towers.png)

*Left: two steep sigmoids ($w=80$), one stepping up at $0.35$ and one stepping down at $0.65$, add up to a bump of height $1.4$. Right: ten bumps side by side follow a wavy target. (At the two ends the picture falls to half height, because the outermost steps sit exactly on the border of the interval. Push them outside and the defect is gone; our code does so.)*

The proof is a chain of five drawings:

```text
 sigmoid --(steep w)--> STEP --(minus a shifted step)--> BUMP
                                                          |
                     any f(x)  <------(side by side)------+
                                                          |  cross two bumps,
                                                          v  keep only the overlap
             any f(x1,...,xd)  <------(side by side)--- TOWER
```

### Step 3 — Full development

#### The statement

> [!MATH]
> **Theorem (Cybenko 1989; Hornik, Stinchcombe, White 1989; Hornik 1991).** Let $g$ be a continuous sigmoidal function, that is $g(z)\to0$ for $z\to-\infty$ and $g(z)\to1$ for $z\to+\infty$. For every continuous $f:[0,1]^d\to\mathbb R$ and every $\varepsilon\gt0$ there are $N$, $v_i,b_i\in\mathbb R$ and $\mathbf w_i\in\mathbb R^d$ such that
>
> $$F(\mathbf x)=\sum_{i=1}^Nv_i\,g(\mathbf w_i^\top\mathbf x+b_i)\qquad\text{satisfies}\qquad\sup_{\mathbf x\in[0,1]^d}|F(\mathbf x)-f(\mathbf x)|\lt\varepsilon .$$
>
> **Extension (Leshno, Lin, Pinkus, Schocken 1993).** For locally bounded, piecewise continuous $g$ the statement holds **if and only if $g$ is not a polynomial**. So ReLU is included. A polynomial of degree $r$ fails for a plain reason: the network output is then a polynomial of degree at most $r$, however many units you use.

Read the order of the quantifiers. First you name $f$ and $\varepsilon$, then you receive a network. It is not one network for all functions, and it is not exact. Continuity is needed too, although a function with jumps can be approximated well outside small neighbourhoods of the jumps.

#### Drawing 1: a step

Take $\sigma(wx+b)$ and let $w$ be large. The transition happens where $wx+b=0$, that is at

$$
s=-\frac bw .
$$

Its width is of order $1/w$. So a hidden neuron with a large weight is a step, described by **one number, its position $s$**. Forget $w$ and $b$ from now on: $w=1000$ and $b=-1000s$ will do.

#### Drawing 2: a bump

Two hidden neurons with steps at $s_1\lt s_2$, output weights $+h$ and $-h$:

$$
h\,\sigma(w(x-s_1))-h\,\sigma(w(x-s_2))\approx\begin{cases}h & s_1\lt x\lt s_2\\0&\text{otherwise.}\end{cases}
$$

A bump is an *if–then–else* statement: "if the input lies between $s_1$ and $s_2$, add $h$ to the output, else add nothing".

#### Drawing 3: any function of one variable

Cut $[0,1]$ into $N$ intervals and place on each a bump with the height of $f$ in the middle. This is a histogram, and histograms of continuous functions converge. Let us be precise about it, since it costs only five lines.

> [!MATH]
> **Proof for $d=1$.** Let $\omega(h)=\max_{|x-x'|\le h}|f(x)-f(x')|$. A continuous function on $[0,1]$ is uniformly continuous, so $\omega(h)\to0$ for $h\to0$. Let $m_1,\dots,m_N$ be the midpoints and $e_i=i/N$ the inner borders. Neighbouring bumps share a border, so the sum telescopes into a staircase:
>
> $$F(x)=f(m_1)+\sum_{i=1}^{N-1}\big[f(m_{i+1})-f(m_i)\big]\,\sigma\big(w(x-e_i)\big).$$
>
> Take $x$ in interval $k$. Compare $F(x)$ with the perfect staircase value $f(m_k)$. The step nearest to $x$ may be unfinished; it is off by at most $\frac12$ of its height, and heights are at most $\omega(1/N)$. Every other step is at distance at least $\frac1{2N}$ from $x$ and therefore off by at most a fraction $e^{-w/2N}$. Hence
>
> $$|F(x)-f(x)|\le\underbrace{\omega\big(\tfrac1{2N}\big)}_{\text{staircase}}+\underbrace{\tfrac12\,\omega\big(\tfrac1N\big)}_{\text{nearest step}}+\underbrace{N\,\omega\big(\tfrac1N\big)e^{-w/2N}}_{\text{all other steps}} .$$
>
> Choose $N$ so large that the first two terms are below $\varepsilon/2$, then $w$ so large that the third is. $\blacksquare$

Two details that Nielsen handles with care:

- *The windows of failure.* Around each border the step is unfinished. Steeper weights make the windows narrower, never empty. His repair: use two staircases, each for $f/2$, shifted by half an interval against each other. Where one is in its window, the other is flat. With $M$ shifted copies of $f/M$ the damage shrinks like $1/M$.
- *A sigmoid at the output.* If the output neuron is a sigmoid and not linear, let the hidden layer approximate $\sigma^{-1}\circ f$, for $f$ with values in $(0,1)$.

#### Drawing 4: a tower

Now two inputs. A step in direction $x_1$ ignores $x_2$: give $x_2$ the weight zero. A bump in $x_1$ is then a long *ridge* that runs parallel to the $x_2$ axis. Cross it with a ridge in $x_2$:

$$
\underbrace{\text{ridge in }x_1}_{h}+\underbrace{\text{ridge in }x_2}_{h}=\begin{cases}2h&\text{on the crossing}\\h&\text{on one ridge only}\\0&\text{elsewhere.}\end{cases}
$$

We want the crossing alone. Send the sum through *one more neuron* that fires only above $\frac{3h}2$:

$$
\boxed{\;\text{tower}(x_1,x_2)=\sigma\Big(\text{ridge}_1(x_1)+\text{ridge}_2(x_2)-\tfrac{3h}2\Big)\;}
$$

For $h=10$ the three values are $\sigma(5)=0.993$, $\sigma(-5)=0.007$ and $\sigma(-15)\approx0$: a square tower. A second-layer neuron computes a logical **AND** of the two conditions. In $d$ dimensions cross $d$ ridges and use the threshold $(d-\frac12)h$, because the crossing gives $dh$ and the best impostor $(d-1)h$.

#### Drawing 5: a city of towers

Tile $[0,1]^d$ with small cubes, put a tower with the height of $f$ on each, and add. The error analysis is that of drawing 3 with cubes instead of intervals. $\blacksquare$ (for **two** hidden layers)

#### From two hidden layers to one

Nielsen's towers use two hidden layers. The theorem claims one is enough. Here is a short proof that uses only what we have, plus one classical fact.

> [!MATH]
> **Step 1: cosines suffice.** Consider all finite sums $\sum_ic_i\cos(\mathbf w_i^\top\mathbf x+b_i)$. This set contains the constants, it separates points, and it is closed under multiplication because
>
> $$\cos A\cos B=\tfrac12\cos(A+B)+\tfrac12\cos(A-B)$$
>
> turns products into sums of the same kind. By the **Stone–Weierstrass theorem**, such a set approximates every continuous function on $[0,1]^d$ uniformly. So some sum with $n$ terms is within $\varepsilon/2$ of $f$.
>
> **Step 2: each cosine is a one-dimensional function.** $\cos(\mathbf w_i^\top\mathbf x+b_i)$ depends on $\mathbf x$ only through the number $u=\mathbf w_i^\top\mathbf x+b_i$, which stays in a bounded interval. By drawing 3, approximate $c_i\cos u$ within $\varepsilon/2n$ by a sum of sigmoids $\sigma(\alpha u+\beta)$. But $\alpha u+\beta=(\alpha\mathbf w_i)^\top\mathbf x+(\alpha b_i+\beta)$ is an ordinary hidden unit fed directly by $\mathbf x$.
>
> **Step 3: add.** All units of all $n$ terms sit side by side in *one* hidden layer, with total error below $\varepsilon$. $\blacksquare$

The second layer of the tower construction was a convenience for the eye and not a necessity.

**With ReLUs it is even simpler.** $\max(0,x-e_i)$ is a hinge. A sum of hinges is any continuous piecewise-linear function you like, with one kink per unit. Connect the points $(e_i,f(e_i))$ by straight lines: for smooth $f$ the error falls like $1/N^2$, against $1/N$ for bumps.

#### What the theorem does not say

This is the part people forget. The theorem is a statement about **existence**.

1. **It does not say how many units.** The tower construction needs $N^d$ towers for resolution $1/N$. For $d=784$ pixels at resolution $1/10$ that is $10^{784}$. This is the curse of dimensionality (P1.2) in person. And it is not only our clumsy construction: there are $2^{2^n}$ Boolean functions of $n$ bits, so to name one of them takes $2^n$ bits, hence in general $O(2^n)$ degrees of freedom. *Most* functions are hopeless for *every* representation. We survive because the functions of our world are not typical functions.
2. **It does not say that training finds the weights.** The loss is non-convex. The algorithm may stall, or may choose another function that fits the same training data.
3. **It does not say that the network generalizes.** A network that can represent everything can also represent the noise. By the no-free-lunch theorem (P1.2) no universal procedure picks the right function from finite data.
4. **It says nothing special about neural networks.** Polynomials are universal (Weierstrass 1885). So are Fourier series, decision trees with many leaves, and RBF kernels. Universality is the ticket for entering the race, not the medal.

> [!KEY]
> The right conclusion is not "one hidden layer is enough, so stop there". It is: **representation is never the excuse**. If your network fails on the training set, blame optimization or size. If it fails on the test set, blame data or regularization. Whether *deep* networks reach the same functions with far fewer units is the question of the next module.

### Step 4 — Algorithmic recipe

1. Choose the resolution $N$ from $\omega(1/N)\lesssim\varepsilon$.
2. Steps at the borders $i/N$, weight $w\gg N$; move the outermost ones outside the domain.
3. Output weights $\pm f(m_i)$: paired bumps, or height differences of the staircase.
4. For $d\ge2$: ridges, then an AND unit with threshold $(d-\frac12)h$.
5. Size: $2N$ hidden units for $d=1$; $2dN^d$ and $N^d$ for towers.

```python
# Block 6 — building functions out of steps, bumps and towers (no training anywhere)
import numpy as np
sig = lambda z: 1 / (1 + np.exp(-np.clip(z, -500, 500)))

# (a) one bump = two steep sigmoids:  w = 80, steps at .35 and .65, height 1.4
bump = lambda x, s1, s2, h, w: h * sig(w * (x - s1)) - h * sig(w * (x - s2))
print("bump at .20 .35 .50 .65 .80:",
      bump(np.array([.2, .35, .5, .65, .8]), .35, .65, 1.4, 80).round(3))

# (b) one dimension: N bumps side by side, one hidden layer of 2N sigmoids
f = lambda x: .5 + .38 * np.sin(2.4 * np.pi * x) + .15 * np.cos(4 * np.pi * x)
x = np.linspace(0, 1, 4001)
def approx(N, w):
    e = np.linspace(0, 1, N + 1);  mid = (e[1:] + e[:-1]) / 2
    e = e.copy();  e[0], e[-1] = -1, 2             # push the outer steps off the interval
    return sum(bump(x, e[i], e[i+1], f(mid[i]), w) for i in range(N))
for N in (5, 10, 40, 160, 640):
    r = np.abs(approx(N, 200 * N) - f(x))
    print(f"N = {N:3d} bumps, {2*N:4d} hidden units: max error {r.max():.4f}, "
          f"N x error = {N * r.max():.2f}")

# (c) two dimensions: a tower = threshold( two crossed ridges )
def tower(x1, x2, box, h=10., w=300.):
    (l1, r1), (l2, r2) = box
    s = (sig(w*(x1-l1)) - sig(w*(x1-r1)) + sig(w*(x2-l2)) - sig(w*(x2-r2)))
    return sig(h * s - 1.5 * h)                    # second hidden layer, bias -3h/2
P = {"inside": (.5, .5), "on one ridge": (.5, .9), "outside": (.9, .9)}
for h in (2., 10., 30.):
    print(f"h = {h:4.0f}:", {k: round(float(tower(*p, ((.4, .6), (.4, .6)), h)), 4)
                             for k, p in P.items()})

g = lambda x1, x2: np.sin(3 * x1) * np.cos(4 * x2) + x1 * x2
G1, G2 = np.meshgrid(np.linspace(.005, .995, 100), np.linspace(.005, .995, 100))
for N in (5, 10, 20):
    e = np.linspace(0, 1, N + 1);  m = (e[1:] + e[:-1]) / 2
    out = sum(g(m[i], m[j]) * tower(G1, G2, ((e[i], e[i+1]), (e[j], e[j+1])), 60., 3000.)
              for i in range(N) for j in range(N))
    err = np.abs(out - g(G1, G2))
    print(f"2-D, {N}x{N} = {N*N:3d} towers: "
          f"mean error {err.mean():.4f}, max {err.max():.4f}")
print("towers at resolution 1/10 for d = 2, 3, 10, 784:",
      ", ".join(f"10^{d}" for d in (2, 3, 10, 784)))
```

```text
bump at .20 .35 .50 .65 .80: [0.  0.7 1.4 0.7 0. ]
N =   5 bumps,   10 hidden units: max error 0.4211, N x error = 2.11
N =  10 bumps,   20 hidden units: max error 0.2146, N x error = 2.15
N =  40 bumps,   80 hidden units: max error 0.0544, N x error = 2.18
N = 160 bumps,  320 hidden units: max error 0.0134, N x error = 2.14
N = 640 bumps, 1280 hidden units: max error 0.0033, N x error = 2.14
h =    2: {'inside': 0.7311, 'on one ridge': 0.2689, 'outside': 0.0474}
h =   10: {'inside': 0.9933, 'on one ridge': 0.0067, 'outside': 0.0}
h =   30: {'inside': 1.0, 'on one ridge': 0.0, 'outside': 0.0}
2-D, 5x5 =  25 towers: mean error 0.1073, max 0.4761
2-D, 10x10 = 100 towers: mean error 0.0538, max 0.2350
2-D, 20x20 = 400 towers: mean error 0.0265, max 0.1055
towers at resolution 1/10 for d = 2, 3, 10, 784: 10^2, 10^3, 10^10, 10^784
```

The product $N\times$ error is constant. It is close to $\frac12\max|f'|=2.33$, the value predicted for an ideal staircase. (A little below it, because smooth steps average at the borders.) The AND unit does its work only if $h$ is large enough: at $h=2$ a single ridge still leaks $0.27$. And in the last line, the bill.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Nielsen Ch. 4** | The visual proof, the windows of failure, the if–then–else reading. A small masterpiece of teaching. |
| **Goodfellow §6.4.1** | What the theorem does not say; the count $2^{2^n}$; Leshno's extension to ReLU. |
| **Bishop §5.1** | Two-layer networks as universal approximators for a wide range of activations, *polynomials excluded*. |
| **Mitchell §4.6.2** | The practical ladder: Boolean functions with two layers, bounded continuous functions with two, arbitrary functions with three. |
| **Murphy §16.5** | The remark in one sentence, with the warning that width must be chosen. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> "The network has universal capacity, so it will fit my function outside the training range too." The theorem lives on a **compact** set. Outside, a tanh network goes flat and a ReLU network continues as a straight line, whatever $f$ does there.

Check yourself.

> [!CHECKPOINT]
>
> 1. Why does $g(z)=z^2$ not give a universal family? *(All outputs are polynomials of degree 2.)*
> 2. In three dimensions, which threshold selects the crossing of three ridges of height $h$? *($\frac52h$: the crossing gives $3h$, the impostors at most $2h$.)*
> 3. Can $\sin$ be the activation? *(Yes, it is continuous and not a polynomial. Step 1 of the proof is just this case.)*
> 4. How do bumps look with ReLU? *(Four hinges make a trapezoid, three a triangle.)*

---

## P7.7 — Why Depth Matters

### Step 1 — Intuition

One hidden layer can represent everything. So why does nobody use one hidden layer?

Imagine a programming language without functions. You can still write every program: whenever you need a square root, you paste the code of the square root. The program works, and it is monstrous. A language *with* functions lets you write the square root once and call it a thousand times. **Depth is the permission to call functions.** Layer 3 may use, again and again, what layer 2 has computed, and layer 2 what layer 1 has.

> [!INTUITION]
> Fold a sheet of paper in the middle, then fold the folded sheet, and so on, ten times. Cut one notch and unfold: 1024 notches. You did eleven simple actions. Somebody who may not fold must cut 1024 times. A layer is a fold.

### Step 2 — Visual mental model

```text
 pixels --> edges --> eyes, noses, wheels --> faces, cars --> "Anna", "taxi"
  layer 0    1            2                       3               4

 audio  --> low-level waveforms --> phonemes --> words --> sentences

      each arrow: "combine a few things from the previous level"
      each thing: used by MANY things of the next level  (reuse)
```

Ng teaches depth with this picture in C1 W4, and Nielsen with a face detector: *Is there a face?* becomes *Is there an eye at the top left? Is there a nose in the middle?*, and each of these becomes *Is there an eyebrow? An iris?* until the questions are so simple that single pixels answer them. An eye detector serves every face. It is stored once.

### Step 3 — Full development

#### What depth means

Depth is the length of the longest path from an input to the output, measured in **units of an agreed set of operations**. If the operations are $\{\times,+,\sin\}$, the function $x\sin(ax+b)$ has depth 4. If the operation is "one neuron", depth is the number of layers. Bengio's list (FTML §2) puts our whole course on one scale: linear and logistic regression have depth 1; kernel machines, trees and networks with one hidden layer have depth 2; boosting adds one level to its base learners; the visual cortex seems to use 5 to 10. So the question "why depth?" is the question what we lost in Parts 2 to 4.

#### Exhibit 1: Boolean circuits and parity

Every Boolean function has a circuit of depth 2 (P7.1). At what price? Take **parity** of $d$ bits, "is the number of ones odd?".

> [!MATH]
> **A depth-2 circuit (OR of ANDs) for parity needs $2^{d-1}$ AND gates.** Let one AND gate of the first level use only some of the variables, and let $x_j$ be a variable it ignores. Choose an input where the gate is on. Then the OR is on, so the parity is odd. Now flip $x_j$: the gate stays on, the output stays 1, but the parity has become even. Contradiction. So every AND gate must look at all $d$ variables, which means that it recognizes *exactly one* input. There are $2^{d-1}$ odd inputs. $\blacksquare$
>
> **With depth of order $\log d$, $3(d-1)$ gates suffice.** Combine bits in pairs with XOR (two ANDs and one OR), then pairs of pairs, and so on: a tree with $d-1$ XOR nodes. $\blacksquare$

For $d=16$ that is 45 gates against 32 769. The general results are stronger. Yao (1985) and Håstad (1986) proved that there are functions with polynomial-size circuits of depth $k$ that need **exponential** size at depth $k-1$. And Håstad and Goldmann (1991) carried this over to threshold units with positive weights: there is a function computed by a small tree of depth $k$ with $N^{2k-2}$ inputs for which every monotone threshold circuit of depth $k-1$ needs at least $2^{cN}$ units.

> [!TEACHER NOTE]
> Parity is also a fair warning about words like "need". With *general* weights, a threshold network with one hidden layer computes parity with $d$ units: let unit $i$ fire if at least $i$ ones are present, and add with alternating signs. That does not contradict Yao; he counts AND/OR gates. Every depth theorem is relative to the set of allowed operations. And no theorem says that *your* task belongs to the family that needs depth. Bengio says so himself, and speaks of results that *suggest*.

#### Exhibit 2: factorized polynomials

Look at the expression (Bengio's Figure 3)

$$
(x_1x_2)(x_2x_3)+(x_1x_2)(x_3x_4)+(x_2x_3)^2+(x_2x_3)(x_3x_4)=(x_1x_2+x_2x_3)(x_2x_3+x_3x_4).
$$

The right side is a deep circuit: products, sums, product. The left side is what is left when only a sum of products is allowed. The product $x_2x_3$ was computed *once* on the right, and appears in four terms on the left. Repeat the pattern and the loss grows exponentially:

$$
\prod_{i=1}^k(x_i+y_i)\quad\text{costs }2k-1\text{ operations; expanded it has }2^k\text{ monomials.}
$$

A deep architecture is a **factorization** of a large shallow one. Sum–product networks turn this into theorems for probability models (Delalleau and Bengio 2011; Goodfellow §15.5).

#### Exhibit 3: counting the linear pieces of ReLU networks

A ReLU network is a piecewise-linear function. A rough measure of its flexibility is the number of linear pieces.

**One hidden layer, one input.** Each of the $n$ units adds one kink. At most $n+1$ pieces: *linear* in the number of units.

**Depth.** Two ReLUs make the tent function $T(x)=2\max(0,x)-4\max(0,x-\frac12)$, which maps $[0,\frac12]$ onto $[0,1]$ and then $[\frac12,1]$ back onto $[0,1]$. It *folds* the interval. Compose:

$$
T\circ T\circ\cdots\circ T\ (L\text{ times})\quad\text{has }2^L\text{ pieces and uses }2L\text{ units.}
$$

A network with one hidden layer needs at least $2^L-1$ units for the same function (the argument is Telgarsky's). With $L=12$: 24 units against 4095.

> [!MATH]
> **In $d$ dimensions.** The $n$ units of one hidden layer define $n$ hyperplanes. The number of regions they create is at most (Zaslavsky 1975)
>
> $$r(n,d)=\sum_{j=0}^d\binom nj=O(n^d).$$
>
> **Theorem (Montúfar, Pascanu, Cho, Bengio 2014).** A ReLU network with $d$ inputs and $L$ hidden layers of $n\ge d$ units can produce at least
>
> $$\Big\lfloor\frac nd\Big\rfloor^{d(L-1)}\sum_{j=0}^d\binom nj\;=\;\Omega\Big(\big(\tfrac nd\big)^{d(L-1)}n^d\Big)$$
>
> linear regions. For maxout units with $k$ pieces the number is at least $k^{L-1+d}$.
>
> **Idea of the proof.** Split the $n$ units of a layer into $d$ groups of $p=\lfloor n/d\rfloor$. Each group acts on one coordinate as a zigzag that folds it $p$ times. Then $p^d$ different cubes of the input are mapped onto the *same* cube. Whatever the next layers draw in that cube appears in the input space $p^d$ times. Each layer but the last multiplies the count by $p^d$. $\blacksquare$

The count is **exponential in depth** $L$ and only polynomial in width $n$. Goodfellow's Figure 6.5 shows the folding with absolute values: each unit creates a mirror, and a pattern drawn behind the mirror is seen on both sides.

> [!PITFALL]
> Goodfellow's (6.42) prints the binomial coefficient $\binom nd^{d(l-1)}n^d$ and an upper-bound symbol $O$. The theorem has the *fraction* $n/d$ and is a **lower** bound. The printed form cannot be right. With $n=8,\ d=2$ each additional layer would multiply the regions by $\binom82^2=784$, but a layer of 8 units cuts any region of the plane into at most $r(8,2)=37$ pieces.

Two honest limits. First, this counts what the *best* deep network can do, not what a trained one does. Second, the $2^L$ pieces are not independent. A deep network with 24 units cannot place 4096 pieces at will; they are mirror images of each other. That is the point. **Depth is a prior for functions with regularities**: repetition, symmetry, composition.

#### Exhibit 4: statistics

Fewer parameters for the same function also means fewer examples needed to find it (P1.3). The chain runs: the target is a composition $\Rightarrow$ a deep network represents it with few units $\Rightarrow$ few degrees of freedom to be selected by data $\Rightarrow$ better generalization. Goodfellow §15.5 adds that this gain comes *on top* of the gain by distributed representations: $n$ hidden features used together distinguish $O(n^d)$ regions with $O(nd)$ parameters, where a method with local templates (nearest neighbours, a decision tree, a Gaussian kernel) needs about one parameter set per region. In Bengio's §4 this is the main charge against the methods of Parts 3 and 4: they generalize only to places near examples they have seen.

Empirically, Goodfellow reports house-number transcription where accuracy grows steadily from 3 to 11 layers. Networks made larger *without* being made deeper do not follow: the shallow ones overfit at around 20 million parameters, the deep ones still profit at 60 million.

> [!COURSERA]
> **Ng's three arguments in C1 W4:** the hierarchy edges → parts → objects; the circuit argument (XOR of $n$ inputs with $O(\log n)$ depth, or about $2^{n-1}$ units in one layer); and the brain, which he offers as loose inspiration only. His practical advice is just as important: **start with logistic regression, then one hidden layer, then two**, and treat the depth as a hyperparameter to be chosen on the development set.

#### Then why did it take until 2006?

Because the theorems are about representation, and training is another matter. Nielsen adds a second, third and fourth hidden layer of 30 sigmoid neurons to his digit network, and the accuracy goes up a little and then *down*. The extra layers could simply copy their input and do no harm. Gradient descent does not find even that: the early layers hardly learn, because the gradient that reaches them is tiny (P7.4). Depth became useful when ReLUs, sensible initialization, normalization and residual connections kept the gradient alive. Those are the stories of Parts 8 and 9.

### Step 4 — Algorithmic recipe

1. Start shallow. Measure on the development set.
2. If the training error is too high, add layers before adding width without limit, and take care of initialization and normalization (Part 8).
3. Expect gains from depth where the task is compositional: images, speech, language, programs. Expect little on small unstructured tables; there the boosted trees of Part 4 are hard to beat.
4. Compare networks at an equal number of *parameters*, not of units.

```python
# Block 7 — counting what depth buys: regions, gates, monomials
import numpy as np
from itertools import product
from math import comb
relu = lambda z: np.maximum(0, z)

# (a) a tent map from 2 ReLUs, composed L times
def tent_net(x, L):
    for _ in range(L): x = 2 * relu(x) - 4 * relu(x - .5)
    return x
def count_pieces(y, x):                            # slope changes on a fine dyadic grid
    s = np.diff(y) / np.diff(x)
    return 1 + int(np.sum(np.abs(np.diff(s)) > 1e-6))
x = np.linspace(0, 1, 2**14 + 1)
print(" L  deep units  pieces  shallow units needed (n units give at most n+1 pieces)")
for L in (1, 2, 4, 8, 12):
    p = count_pieces(tent_net(x, L), x)
    print(f"{L:2d}  {2*L:10d}  {p:6d}  {p-1:6d}")

# (b) the counting bounds for n units per layer, d inputs, L layers
def shallow_max(n, d): return sum(comb(n, j) for j in range(d + 1))          # Zaslavsky
def deep_min(n, d, L): return (n // d)**(d * (L - 1)) * shallow_max(n, d)    # Montufar
for n, d, L in ((8, 2, 1), (8, 2, 3), (8, 2, 6)):
    params = (d + 1) * n + (L - 1) * (n + 1) * n + n + 1
    N = 1
    while (d + 2) * N + 1 < params: N += 1                                   # d+1 in, 1 out
    print(f"d={d}, {L} layers of {n}: at least {deep_min(n, d, L):8,d} regions; "
          f"one layer, same size: at most {shallow_max(N, d):,d}")

# (c) parity: depth log d against depth 2
def parity_tree(bits):
    gates, layer = 0, list(bits)
    while len(layer) > 1:
        nxt = [(a and not b) or (b and not a) for a, b in zip(layer[::2], layer[1::2])]
        gates += 3 * len(nxt)                                                # 2 AND, 1 OR
        layer = nxt + (layer[-1:] if len(layer) % 2 else [])
    return bool(layer[0]), gates
for d in (4, 8, 16):
    ok = all(parity_tree(b)[0] == bool(sum(b) % 2) for b in product((0, 1), repeat=d))
    print(f"parity of {d:2d} bits: tree of {parity_tree((0,)*d)[1]:2d} gates, "
          f"correct on all {2**d:5d}: {ok}; depth 2 needs {2**(d-1) + 1} gates")

# (d) prod_i (x_i + y_i): factored circuit against its expansion
for k in (4, 10, 20):
    print(f"k={k:2d}: {k} additions + {k-1} products, expanded: {2**k:,} monomials")
```

```text
 L  deep units  pieces  shallow units needed (n units give at most n+1 pieces)
 1           2       2       1
 2           4       4       3
 4           8      16      15
 8          16     256     255
12          24    4096    4095
d=2, 1 layers of 8: at least       37 regions; one layer, same size: at most 37
d=2, 3 layers of 8: at least    9,472 regions; one layer, same size: at most 991
d=2, 6 layers of 8: at least 38,797,312 regions; one layer, same size: at most 4,852
parity of  4 bits: tree of  9 gates, correct on all    16: True; depth 2 needs 9 gates
parity of  8 bits: tree of 21 gates, correct on all   256: True; depth 2 needs 129 gates
parity of 16 bits: tree of 45 gates, correct on all 65536: True; depth 2 needs 32769 gates
k= 4: 4 additions + 3 products, expanded: 16 monomials
k=10: 10 additions + 9 products, expanded: 1,024 monomials
k=20: 20 additions + 19 products, expanded: 1,048,576 monomials
```

The second part compares at equal numbers of weights. With one layer the two columns agree, because they are the same network. With six layers of eight units the guaranteed number of regions is almost 39 million, and the best possible single layer of equal size stays below five thousand.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Bengio FTML §2, §4** | The definition of depth relative to a set of operations; circuits, parity, factorization; the statistical reading; locality as the weakness of shallow methods. |
| **Goodfellow §6.4.1, §15.5** | Montúfar's regions and the folding picture; extension to probabilistic models; the experiments. |
| **Ng C1 W4** | Edges → parts → objects; circuits in two minutes; depth as a hyperparameter. |
| **Nielsen Ch. 1, 5** | Decomposing the question "is this a face?"; and the honest counter-experiment, where depth hurts. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> "Deeper is always better." Depth costs optimization difficulty, latency and memory. For a target that is *not* compositional it buys nothing. The theorems say *there exist functions*. They do not say *your function*.

Check yourself.

> [!CHECKPOINT]
>
> 1. Depth of a kernel machine, in Bengio's sense? *(2: match with templates, then combine linearly.)*
> 2. How many pieces does the composition of a function with 3 folds per layer have after 5 layers? *($3^5=243$.)*
> 3. Write parity of 3 bits as a one-hidden-layer threshold network with 3 units. *($s=x_1+x_2+x_3$; units $\mathbb 1[s\ge1],\mathbb 1[s\ge2],\mathbb 1[s\ge3]$; output weights $+1,-1,+1$.)*

---

## P7.8 — Probabilistic Neural Networks

### Step 1 — Intuition

So far our networks give one answer, and they give it with a straight face. Two situations make this dangerous.

**Several right answers.** A robot arm must bring its hand to a point. The elbow may be up or down: both work. Ask a network trained with squared error, and it returns the *average* of the two angles. The average of two correct answers is a wrong answer. The hand misses.

**No right answer.** Ask a network about an input unlike anything it was trained on. It should say "I do not know". It says "97% cat".

> [!INTUITION]
> Two kinds of uncertainty, and two cures. *The world is ambiguous*: let the output be an entire distribution. That is the **mixture density network**. *I have seen too little*: do not trust one weight vector, ask all plausible ones. That is the **Bayesian neural network**. The first uncertainty stays when more data arrive. The second goes away.

### Step 2 — Visual mental model

```text
 Forward law  t -> x  (easy)          Inverse  x -> t  (three answers in the middle)

   x |          ....                    t |              .......
     |        ..    ..  .                 |          .........
     |      ..       ....                 |        ....   <- average: nobody lives here
     |    ..                              |    .......
     |  ..                                | .......
     +----------------- t                 +----------------- x

 Bayesian network: a bundle of curves

   y |  \\\        ____        ///       far from the data the curves disagree:
     |    \\\ ..  /    \  .. ///         wide error bars
     |      ....=       =....            on the data they agree: narrow
     +--------------------------- x
```

### Step 3 — Full development

#### Part A — Mixture density networks

**The model.** Let the network output *all parameters of a mixture* (Bishop §5.6):

$$
p(\mathbf y\mid\mathbf x)=\sum_{k=1}^K\pi_k(\mathbf x)\,\mathcal N\big(\mathbf y\mid\boldsymbol\mu_k(\mathbf x),\sigma_k^2(\mathbf x)\mathbf I\big),\qquad\mathbf y\in\mathbb R^D .
$$

Every parameter has its own constraint, and every constraint its own output unit:

| Parameter | Constraint | Output unit | Number |
|---|---|---|---|
| $\pi_k$ | positive, sum to 1 | softmax: $\pi_k=e^{z^\pi_k}/\sum_je^{z^\pi_j}$ | $K$ |
| $\boldsymbol\mu_k$ | none | linear: $\mu_{kj}=z^\mu_{kj}$ | $KD$ |
| $\sigma_k$ | positive | exponential: $\sigma_k=e^{z^\sigma_k}$ | $K$ |

In total $K(D+2)$ outputs, where a normal network has $D$. Compare with the mixture of experts (P5.4). There, every expert and the gate have their own parameters. Here all share the same hidden units.

**The loss** is the negative log-likelihood, $\mathcal L=-\ln\sum_k\pi_k\mathcal N_k$ with $\mathcal N_k=\mathcal N(\mathbf y\mid\boldsymbol\mu_k,\sigma_k^2\mathbf I)$. Backpropagation needs only one new thing, the three error signals at the output. Define the responsibilities exactly as in EM (P5.2),

$$
\gamma_k=\frac{\pi_k\mathcal N_k}{\sum_j\pi_j\mathcal N_j}=p(k\mid\mathbf x,\mathbf y).
$$

> [!MATH]
> **The three $\boldsymbol\delta$'s.** For any parameter $\theta$ of component $k$ only, $\dfrac{\partial\mathcal L}{\partial\theta}=-\dfrac{\pi_k\,\partial\mathcal N_k/\partial\theta}{\sum_j\pi_j\mathcal N_j}=-\gamma_k\dfrac{\partial\ln\mathcal N_k}{\partial\theta}$, where $\ln\mathcal N_k=-D\ln\sigma_k-\dfrac{\lVert\mathbf y-\boldsymbol\mu_k\rVert^2}{2\sigma_k^2}+\text{const}$.
>
> *Means:* $\dfrac{\partial\ln\mathcal N_k}{\partial\boldsymbol\mu_k}=\dfrac{\mathbf y-\boldsymbol\mu_k}{\sigma_k^2}$, hence
>
> $$\boxed{\frac{\partial\mathcal L}{\partial z^\mu_{kj}}=\gamma_k\,\frac{\mu_{kj}-y_j}{\sigma_k^2}}$$
>
> *Widths:* $\sigma_k=e^{z^\sigma_k}$ gives $\dfrac{\partial}{\partial z^\sigma_k}=\sigma_k\dfrac{\partial}{\partial\sigma_k}$, and $\sigma_k\dfrac{\partial\ln\mathcal N_k}{\partial\sigma_k}=-D+\dfrac{\lVert\mathbf y-\boldsymbol\mu_k\rVert^2}{\sigma_k^2}$, hence
>
> $$\boxed{\frac{\partial\mathcal L}{\partial z^\sigma_k}=\gamma_k\Big(D-\frac{\lVert\mathbf y-\boldsymbol\mu_k\rVert^2}{\sigma_k^2}\Big)}$$
>
> *Mixing coefficients:* write $\mathcal L=-\ln\sum_je^{z^\pi_j}\mathcal N_j+\ln\sum_je^{z^\pi_j}$ and differentiate:
>
> $$\boxed{\frac{\partial\mathcal L}{\partial z^\pi_k}=\pi_k-\gamma_k}\qquad\blacksquare$$

Read them. The mixing coefficient is told *prior minus posterior*: again "what you said minus what you should have said". Each mean is pulled to the target as in least squares, weighted by how responsible it is. Each width grows if the target lies farther away than it expected, and shrinks otherwise.

**Worked numbers.** $K=3$, $D=1$, $\boldsymbol\pi=(0.5,0.3,0.2)$, $\boldsymbol\mu=(0.2,0.5,0.8)$, all $\sigma_k=0.1$, target $y=0.25$. The densities are $(3.521,\,0.175,\,\approx0)$, so $p(y\mid x)=1.813$ and $\mathcal L=-0.595$. (A negative loss is fine: densities may exceed 1.) Responsibilities $(0.971,\,0.029,\,0)$. Signals: $\boldsymbol\delta^\pi=(-0.471,\,0.271,\,0.200)$, $\boldsymbol\delta^\mu=(-4.855,\,0.725,\,0)$, $\boldsymbol\delta^\sigma=(0.728,\,-0.152,\,0)$. Component 1 is told to grow in weight, to move right towards $0.25$, and to become narrower, since the target is only half a $\sigma$ away. Component 3 is told nothing except to lose weight.

**Using the result.** From the predicted mixture you may take

$$
\mathbb E[\mathbf y\mid\mathbf x]=\sum_k\pi_k\boldsymbol\mu_k,\qquad
\mathbb E\lVert\mathbf y-\mathbb E[\mathbf y\mid\mathbf x]\rVert^2=\sum_k\pi_k\Big\{D\sigma_k^2+\Big\lVert\boldsymbol\mu_k-\sum_j\pi_j\boldsymbol\mu_j\Big\rVert^2\Big\}.
$$

The mean is what least squares would have given, now with an honest variance. But the mean is not what a robot needs. It needs *one of the modes*. There is no closed formula for the mode of a mixture. The usual substitute is the mean $\boldsymbol\mu_k$ of the most probable component; for the highest peak compare $\pi_k/\sigma_k^D$.

> [!PITFALL]
> **Mixtures have a trapdoor.** As in P5.2 the likelihood is unbounded: a component that sits exactly on one training target with $\sigma_k\to0$ gives infinite density. Bound $\sigma_k$ from below, or put a prior on it. Compute the loss with log-sum-exp. And spread the initial means over the range of the targets, otherwise components share one mode and others die. (A first version of our own experiment, with purely random initialization, lost one of its three components in this way.)

#### Part B — Bayesian neural networks by Laplace's method

> [!TEACHER NOTE]
> The syllabus gives Bayesian networks their main home in Part 8, among the regularizers. We build them here because all the tools are on the table: P7.5 gave us the Hessian, and Parts 1 and 2 the evidence framework. In this section $\alpha$ is a prior precision and not a learning rate.

**Set-up** (Bishop §5.7.1; Murphy §16.5.7). One real target with Gaussian noise of precision $\beta$, and a Gaussian prior on all $W$ weights:

$$
p(y\mid\mathbf x,\mathbf w,\beta)=\mathcal N\big(y\mid\hat y(\mathbf x,\mathbf w),\beta^{-1}\big),\qquad p(\mathbf w\mid\alpha)=\mathcal N(\mathbf w\mid\mathbf 0,\alpha^{-1}\mathbf I).
$$

In P2.3 the model was linear in $\mathbf w$, the posterior was Gaussian, and everything was exact. Now $\hat y$ is nonlinear in $\mathbf w$. The posterior is not Gaussian and has many modes. We make **two approximations**: a Gaussian around one mode, and a linearization of the network around that mode.

**Step 1: find the mode.** Maximize the log-posterior, or minimize

$$
E(\mathbf w)=\frac\beta2\sum_{n=1}^N\big(\hat y(\mathbf x_n,\mathbf w)-y_n\big)^2+\frac\alpha2\mathbf w^\top\mathbf w .
$$

This is ordinary training with weight decay, $\lambda=\alpha/\beta$. The result is $\mathbf w_{MAP}$.

**Step 2: curvature at the mode.** Second-order Taylor expansion gives

$$
q(\mathbf w)=\mathcal N(\mathbf w\mid\mathbf w_{MAP},\mathbf A^{-1}),\qquad\mathbf A=\nabla\nabla E=\alpha\mathbf I+\beta\mathbf H,
$$

with $\mathbf H$ the Hessian of $\frac12\sum_n(\hat y_n-y_n)^2$. In practice take the outer product $\mathbf H\approx\sum_n\mathbf g_n\mathbf g_n^\top$. It keeps $\mathbf A$ positive definite, which the exact Hessian cannot promise.

> [!MATH]
> **Step 3: predictive distribution.** Even with a Gaussian $q$, the integral $\int p(y\mid\mathbf x,\mathbf w)q(\mathbf w)\,d\mathbf w$ is intractable, because $\hat y(\mathbf x,\mathbf w)$ is nonlinear. The posterior is narrow compared with the scale on which $\hat y$ bends (we hope), so linearize:
>
> $$\hat y(\mathbf x,\mathbf w)\approx\hat y(\mathbf x,\mathbf w_{MAP})+\mathbf g(\mathbf x)^\top(\mathbf w-\mathbf w_{MAP}),\qquad\mathbf g(\mathbf x)=\nabla_{\mathbf w}\hat y(\mathbf x,\mathbf w)\big|_{\mathbf w_{MAP}} .$$
>
> Now it is a linear-Gaussian model. The mean is $\hat y(\mathbf x,\mathbf w_{MAP})$. The variance of the linear term is $\mathbf g^\top\mathbf A^{-1}\mathbf g$, and the independent noise adds $\beta^{-1}$:
>
> $$\boxed{\;p(y\mid\mathbf x,\mathcal D)\approx\mathcal N\big(y\mid\hat y(\mathbf x,\mathbf w_{MAP}),\;\sigma^2(\mathbf x)\big),\qquad\sigma^2(\mathbf x)=\underbrace{\beta^{-1}}_{\text{the world}}+\underbrace{\mathbf g(\mathbf x)^\top\mathbf A^{-1}\mathbf g(\mathbf x)}_{\text{my ignorance}}\;}\qquad\blacksquare$$

The second term is large where the output reacts strongly to weights that the data have left undetermined. Compare P2.3: replace $\mathbf g(\mathbf x)$ by $\boldsymbol\phi(\mathbf x)$ and you have Bayesian linear regression.

**Step 4: choose $\alpha$ and $\beta$ by the evidence.** Laplace's formula (P1.9) for $p(\mathcal D\mid\alpha,\beta)=\int p(\mathcal D\mid\mathbf w,\beta)p(\mathbf w\mid\alpha)d\mathbf w$ gives

$$
\ln p(\mathcal D\mid\alpha,\beta)\approx-E(\mathbf w_{MAP})-\tfrac12\ln|\mathbf A|+\tfrac W2\ln\alpha+\tfrac N2\ln\beta-\tfrac N2\ln2\pi .
$$

Let $\lambda_i$ be the eigenvalues of $\beta\mathbf H$. Then $\ln|\mathbf A|=\sum_i\ln(\lambda_i+\alpha)$. Differentiate with respect to $\alpha$ (treating $\lambda_i$ as fixed) and set to zero:

$$
\frac{W}{2\alpha}-\frac12\mathbf w_{MAP}^\top\mathbf w_{MAP}-\frac12\sum_i\frac1{\lambda_i+\alpha}=0,
$$

and after multiplication by $2\alpha$,

$$
\alpha\,\mathbf w_{MAP}^\top\mathbf w_{MAP}=W-\sum_i\frac\alpha{\lambda_i+\alpha}=\sum_i\frac{\lambda_i}{\lambda_i+\alpha}=:\gamma .
$$

$$
\boxed{\;\gamma=\sum_{i=1}^W\frac{\lambda_i}{\lambda_i+\alpha},\qquad\alpha\leftarrow\frac\gamma{\mathbf w_{MAP}^\top\mathbf w_{MAP}},\qquad\frac1\beta\leftarrow\frac1{N-\gamma}\sum_n\big(\hat y(\mathbf x_n,\mathbf w_{MAP})-y_n\big)^2\;}
$$

$\gamma$ is the **effective number of parameters**: the number of directions in weight space that the data determine, not the prior. Then train again with the new $\alpha,\beta$, and alternate. The weight-decay coefficient has been learned from the training data alone, without a validation set. That was a real sensation in 1992 (MacKay).

**Step 5: compare architectures.** The evidence of networks with different $M$ can be compared. The Gaussian covers one mode, and we know from P7.2 that there are $M!\,2^M$ copies of it. If the copies do not overlap, add $\ln(M!\,2^M)$. Bishop recommends this. The experiment below shows when it goes wrong.

**Classification.** With a sigmoid output there is no $\beta$, and $\mathbf A=\alpha\mathbf I+\mathbf H$ with the cross-entropy Hessian. Linearize the *logit* and not the output, since the output is squeezed into $(0,1)$:

$$
z\mid\mathbf x,\mathcal D\sim\mathcal N\big(z_{MAP}(\mathbf x),\,\sigma_z^2(\mathbf x)\big),\quad\sigma_z^2=\mathbf g^\top\mathbf A^{-1}\mathbf g,
$$

$$
p(y=1\mid\mathbf x,\mathcal D)\approx\sigma\big(\kappa(\sigma_z^2)\,z_{MAP}\big),\quad\kappa(s^2)=\frac1{\sqrt{1+\pi s^2/8}} .
$$

This is the *moderated output* of P2.7. Uncertain weights pull the probability towards $\frac12$. The decision boundary at $\frac12$ does not move, because $\kappa\gt0$ does not change the sign of $z_{MAP}$. So moderation changes nothing if you only count errors, and everything if you act on the confidence.

**What this buys and what it does not.** You get error bars, a principled $\alpha$ and a model-comparison score from one training run plus some linear algebra. The price is $\mathbf A$, a $W\times W$ matrix: small networks only, or structured approximations. And the approximation is *local*. It knows one mode, and it trusts a linearization. Modern relatives keep the idea and change the integral: deep ensembles, dropout at test time, variational posteriors, Laplace on the last layer only. Part 8 returns to them. For $M\to\infty$ the prior over functions becomes a Gaussian process, and you are back in P3.8.

### Step 4 — Algorithmic recipe

**MDN**

1. Choose $K$; the last layer gets $K(D+2)$ linear outputs.
2. Spread the biases of the means over the targets; start with moderate widths.
3. Forward: softmax, identity, exp. Loss with log-sum-exp.
4. Backward: start with the three boxed signals, then ordinary BP2–BP4.
5. Predict with the most probable mode, or sample. Do not use the mean unless you know it is a possible answer.

```python
# Block 8a — a mixture density network against least squares on an inverse problem
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(0)
N, M, K = 400, 8, 3                                # examples, tanh units, components
t = rng.uniform(0, 1, N)
x = t + .3 * np.sin(2 * np.pi * t) + rng.uniform(-.1, .1, N)   # forward law: t -> x
shapes = [(M, 1), (M, 1), (3*K, M), (3*K, 1)]      # one target dimension: 3K outputs
sizes = [int(np.prod(s)) for s in shapes]
cuts = np.cumsum(sizes)[:-1]
unpack = lambda w: [p.reshape(s) for p, s in zip(np.split(w, cuts), shapes)]

def params_of(w, x):
    W1, b1, W2, b2 = unpack(w)
    A = np.tanh(W1 @ x[None] + b1);  Z = W2 @ A + b2
    p = np.exp(Z[:K] - Z[:K].max(0));  p /= p.sum(0)
    return A, p, Z[K:2*K], np.exp(Z[2*K:])         # pi: softmax, mu: identity, sigma: exp

def loss_grad(w):
    A, p, mu, s = params_of(w, x)
    r = (t - mu) / s
    logs = np.log(p + 1e-300) - .5 * r**2 - np.log(s) - .5 * np.log(2 * np.pi)
    top = logs.max(0);  ll = top + np.log(np.exp(logs - top).sum(0))
    g = np.exp(logs - ll)                          # responsibilities gamma_k
    dZ = np.vstack([p - g, g * (mu - t) / s**2, g * (1 - r**2)])       # the three deltas
    W2 = unpack(w)[2];  dH = (W2.T @ dZ) * (1 - A**2)
    G = [dH @ x[:, None], dH.sum(1, keepdims=True), dZ @ A.T, dZ.sum(1, keepdims=True)]
    return -ll.mean(), np.concatenate([q.ravel() for q in G]) / N

w0 = rng.normal(size=sum(sizes));  I = np.eye(w0.size)
num = np.array([(loss_grad(w0 + 1e-6*i)[0] - loss_grad(w0 - 1e-6*i)[0]) / 2e-6 for i in I])
print("gradient check, max abs error: %.1e" % np.abs(num - loss_grad(w0)[1]).max())
def start():                                # spread the initial means over the targets
    w = rng.normal(size=w0.size);  w[sizes[0] + sizes[1]:] *= .1
    w[-2*K:-K] = (.2, .5, .8);  w[-K:] = np.log(.2)
    return w
best = min((minimize(loss_grad, start(), jac=True, method="L-BFGS-B",
                     options=dict(maxiter=500)) for _ in range(5)), key=lambda r: r.fun)

def ls(w):                                  # the same body with a single linear output
    a, b, c, d = np.split(w, [M, 2*M, 3*M]);  A = np.tanh(np.outer(a, x) + b[:, None])
    e = c @ A + d - t;  dH = np.outer(c, e) * (1 - A**2)
    return .5 * np.mean(e**2), np.concatenate([dH @ x, dH.sum(1), A @ e, [e.sum()]]) / N
q = min((minimize(ls, rng.normal(size=3*M + 1), jac=True, method="L-BFGS-B",
                  options=dict(maxiter=600)) for _ in range(5)), key=lambda r: r.fun)
s2 = 2 * q.fun
print("negative log-likelihood per point: MDN %.3f | least squares with best noise %.3f"
      % (best.fun, .5 * np.log(2 * np.pi * s2) + .5))
forward = lambda t: t + .3 * np.sin(2 * np.pi * t)
for x0 in (.1, .42, .58):
    p, mu, s = (v[:, 0] for v in params_of(best.x, np.array([x0]))[1:])
    a, b, c, d = np.split(q.x, [M, 2*M, 3*M])
    mean = float((c @ np.tanh(a*x0 + b) + d).item())
    print(f"x = {x0}: pi {p.round(2)}, mu {mu.round(2)}, sigma {s.round(2)}")
    print(f"        MDN mean {p @ mu:.2f}, least squares {mean:.2f} -> lands at x = "
          f"{forward(mean):.2f} | top mode {mu[np.argmax(p/s)]:.2f} -> x = "
          f"{forward(mu[np.argmax(p/s)]):.2f}")
```

```text
gradient check, max abs error: 4.9e-10
negative log-likelihood per point: MDN -1.097 | least squares with best noise -0.256
x = 0.1: pi [0.95 0.05 0.  ], mu [0.04 0.82 0.44], sigma [0.02 0.07 0.08]
        MDN mean 0.08, least squares 0.05 -> lands at x = 0.14 | top mode 0.04 -> x = 0.12
x = 0.42: pi [0.31 0.55 0.15], mu [0.17 0.58 0.72], sigma [0.03 0.08 0.05]
        MDN mean 0.48, least squares 0.51 -> lands at x = 0.49 | top mode 0.17 -> x = 0.43
x = 0.58: pi [0.05 0.51 0.44], mu [0.25 0.41 0.83], sigma [0.04 0.08 0.03]
        MDN mean 0.58, least squares 0.52 -> lands at x = 0.48 | top mode 0.83 -> x = 0.56
```

Here $t$ is the hidden cause and $x=t+0.3\sin(2\pi t)+$ noise its effect. We ask for $t$ given $x$. Look at $x=0.42$. The three components sit at $0.17$, $0.58$ and $0.72$: three different causes. Least squares answers $0.51$, and if you feed this answer into the forward law, you land at $0.49$ and not at $0.42$. The top mode, $0.17$, lands at $0.43$. The same happens at $0.58$. Even at $x=0.1$, where there is only one good answer, least squares is distorted. (`top mode` is the component with the largest $\pi_k/\sigma_k$.)

**BNN**

1. Initialize $\alpha,\beta$. Train to $\mathbf w_{MAP}$.
2. One backward pass per example gives $\mathbf g_n$; build $\mathbf A=\alpha\mathbf I+\beta\sum_n\mathbf g_n\mathbf g_n^\top$.
3. Update $\gamma,\alpha,\beta$. Go to 1 until they settle.
4. Predict with $\hat y(\mathbf x,\mathbf w_{MAP})$ and $\beta^{-1}+\mathbf g^\top\mathbf A^{-1}\mathbf g$.
5. Restart from several seeds; keep the highest evidence.
6. Cost: $O(NW^2+W^3)$ per round.

```python
# Block 8b — a Bayesian neural network by Laplace's method and the evidence
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(2)
x = np.concatenate([rng.uniform(-3, -1, 20), rng.uniform(1.2, 3, 20)])       # a gap
f = lambda x: np.sin(1.5 * x);  t = f(x) + rng.normal(0, .15, x.size);  N = x.size

def net(w, x, M):                                  # output y and its gradient g = dy/dw
    a, b, c, d = np.split(w, [M, 2*M, 3*M])
    A = np.tanh(np.outer(a, x) + b[:, None]);  back = c[:, None] * (1 - A**2)
    return c @ A + d, np.vstack([back * x, back, A, np.ones_like(x)])        # (W, n)

def fit(M, seed, rounds=30):
    r = np.random.default_rng(seed);  w = r.normal(size=3*M + 1);  W = w.size
    alpha, beta = .1, 10.
    def E(w):
        y, g = net(w, x, M);  e = y - t
        return .5*beta*e@e + .5*alpha*w@w, beta*g@e + alpha*w
    for _ in range(rounds):
        w = minimize(E, w, jac=True, method="L-BFGS-B", options=dict(maxiter=500)).x
        y, g = net(w, x, M);  lam = np.maximum(np.linalg.eigvalsh(beta * g @ g.T), 0)
        gamma = np.sum(lam / (lam + alpha))        # well-determined parameters
        alpha = gamma / (w @ w);  beta = (N - gamma) / np.sum((y - t)**2)
    A = alpha * np.eye(W) + beta * g @ g.T         # outer-product Hessian: always positive
    logev = (-E(w)[0] - .5 * np.linalg.slogdet(A)[1] + .5 * W * np.log(alpha)
             + .5 * N * np.log(beta / (2 * np.pi)))
    return logev, w, A, alpha, beta, gamma

print(" M   W  log evidence, one mode  + ln(M! 2^M)   gamma  alpha  noise sd")
runs = {}
for M in (1, 2, 3, 4, 6, 8):
    runs[M] = max((fit(M, s) for s in range(6)), key=lambda r: r[0])
    ev, w, A, al, be, ga = runs[M]
    sym = sum(np.log(np.arange(1, M + 1))) + M * np.log(2)
    print(f"{M:2d}  {3*M+1:2d}  {ev:22.1f}  {ev + sym:13.1f}  "
          f"{ga:6.1f}  {al:5.2f}  {be**-.5:8.3f}")
M = max(runs, key=lambda k: runs[k][0]);  ev, w, A, al, be, ga = runs[M]
q = np.array([-5., -2., 0., 2., 5.]);  y, g = net(w, q, M)
var = 1/be + np.einsum('in,ij,jn->n', g, np.linalg.inv(A), g)
print(f"predictions with M = {M}\n  x     truth   mean    predictive sd   noise part")
for i in range(5):
    print(f"{q[i]:4.0f}  {f(q[i]):6.2f}  {y[i]:6.2f}  {var[i]**.5:10.2f}  {be**-.5:12.2f}")

# classification: moderating an over-confident output
sig = lambda a: 1 / (1 + np.exp(-a));  kap = lambda s2: (1 + np.pi * s2 / 8)**-.5
z = rng.normal(size=1_000_000)
for s2 in (0., 1., 10., 100.):
    print(f"a_MAP = 3, var {s2:5.0f}: plain {sig(3):.3f}, moderated {sig(kap(s2)*3):.3f}, "
          f"Monte Carlo {sig(3 + s2**.5 * z).mean():.3f}")
```

```text
 M   W  log evidence, one mode  + ln(M! 2^M)   gamma  alpha  noise sd
 1   4                   -38.9          -38.2     3.1   0.17     0.522
 2   7                    -5.4           -3.3     6.4   0.10     0.151
 3  10                    -5.0           -1.1     7.5   0.38     0.154
 4  13                    -4.9            1.1     7.4   0.39     0.154
 6  19                    -4.9            5.8     7.3   0.39     0.154
 8  25                    -4.9           11.3     7.3   0.40     0.154
predictions with M = 4
  x     truth   mean    predictive sd   noise part
  -5   -0.94    1.41        0.54          0.15
  -2   -0.14   -0.10        0.16          0.15
   0    0.00    0.65        0.98          0.15
   2    0.14    0.11        0.16          0.15
   5    0.94   -1.34        0.40          0.15
a_MAP = 3, var     0: plain 0.953, moderated 0.953, Monte Carlo 0.953
a_MAP = 3, var     1: plain 0.953, moderated 0.927, Monte Carlo 0.931
a_MAP = 3, var    10: plain 0.953, moderated 0.794, Monte Carlo 0.797
a_MAP = 3, var   100: plain 0.953, moderated 0.616, Monte Carlo 0.617
```

There is much to learn from this table.

- **The noise is found.** The data were made with standard deviation $0.15$, and every sufficient network reports about $0.15$.
- **The error bars open in the gap.** There are no data between $-1$ and $1.2$. At $x=0$ the mean is off by $0.65$, but the predicted deviation is $0.98$: the network knows that it does not know.
- **Effective parameters saturate.** $W$ grows from 7 to 25, and $\gamma$ stays near 7.3. The surplus weights are held by the prior. The one-mode evidence is flat from $M=3$ on. Automatic regularization, exactly as promised.
- **The symmetry term can mislead.** With $\ln(M!\,2^M)$ added, the evidence rises for ever, and the largest network always wins. The term assumes separated copies. Look into the trained network with $M=8$: five of its units have shrunk to small, nearly identical copies of each other (up to sign, input weight about $\pm0.18$, output weight about $\pm0.29$). Exchanging two identical units gives the *same* weight vector and not a new mode, so we count the same probability mass several times.
- **Extrapolation is still overconfident.** At $x=\pm5$ the mean is wrong by more than two units, which is four to six predicted deviations. Laplace explores the neighbourhood of one solution. Other solutions that fit equally well and extrapolate differently are invisible to it.

The last four lines check the moderated output against a brute-force average over a million draws. The formula is good to about half a percentage point.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Bishop §5.6** | The MDN, invented by the author of the book: motivation by the robot arm, all gradients, mean, variance and mode. |
| **Bishop §5.7** | Laplace, evidence, $\gamma$, the factor $M!\,2^M$, moderated outputs. |
| **Murphy §16.5.7** | The same programme in a page, with alternatives: Hamiltonian Monte Carlo, variational Bayes, expectation propagation. |
| **Goodfellow §6.2.2.4** | MDNs as one more output unit; numerical advice (clip gradients, use precisions); use in speech and handwriting. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **Softmax probabilities are not uncertainty about the weights.** They come from *one* weight vector. Far from the data, the logits of a ReLU network grow linearly along almost every ray, so the softmax becomes *more* confident the farther you go. A number near 1 may mean "typical of class 3", or "so strange that I have left the map".

Check yourself.

> [!CHECKPOINT]
>
> 1. How many outputs has an MDN with $K=4$ for targets in $\mathbb R^3$? *($4\cdot(3+2)=20$.)*
> 2. An MDN with $K=1$ and fixed $\sigma$: which loss? *(Mean squared error up to constants. With learned $\sigma(\mathbf x)$: heteroscedastic regression.)*
> 3. Which part of $\sigma^2(\mathbf x)$ goes to zero as $N\to\infty$? *($\mathbf g^\top\mathbf A^{-1}\mathbf g$, because $\mathbf A$ grows with $N$. The noise $\beta^{-1}$ stays.)*
> 4. What is $\gamma$ for $\alpha\to0$ and for $\alpha\to\infty$? *($W$ if all $\lambda_i\gt0$; and 0.)*

---

## P7.9 — Laboratory: Neural Networks from Scratch

### Step 1 — Intuition

You do not own an algorithm until you have typed it. This laboratory follows Ng's three programming assignments (C1 W2, W3, W4) and ends with Nielsen's little masterpiece `network.py`. The four programs are one program, growing:

> [!INTUITION]
> *One neuron* (W2) becomes *one neuron that listens to four others* (W3), and then *a loop over layers* (W4). The backward pass never changes: `dZ`, `dW`, `db`, `dA_prev`. Whoever has understood W2 completely already knows 80% of W4.

### Step 2 — Visual mental model

| | 9a: logistic (W2) | 9b: planar (W3) | 9c: deep (W4) | 9d: Nielsen |
|---|---|---|---|---|
| Layers | $[12288,1]$ | $[2,4,1]$ | $[768,20,7,5,1]$ | $[64,30,10]$ |
| Hidden unit | none | tanh | ReLU | sigmoid |
| Output, loss | sigmoid, CE | sigmoid, CE | sigmoid, CE | 10 sigmoids, MSE or CE |
| Batch | all examples | all examples | all examples | mini-batches of 10 |
| Initialization | zeros | $0.01\cdot$randn | randn$/\sqrt{n_{prev}}$ | randn |
| Style | vectorized over $m$ | vectorized over $m$ | vectorized over $m$ | one example at a time |

> [!TEACHER NOTE]
> **About the data.** Ng's cat photographs and the MNIST files are not part of this guide, and the programs here should run on your machine without a download. So 9a and 9c *draw their own pictures* with the exact shapes of the cat assignment: an "animal" is a round head on a coloured ground, and label 1 means that it has two pointed ears. 9b uses the original generator of the Coursera flower. 9d uses the small $8\times8$ digits that ship with scikit-learn. All numbers below were produced by the code above them; on another machine the last digit may differ. Results from the original assignments are quoted only where we say so.

### Step 3 — Full development

#### Laboratory A — the image pipeline and the one-neuron classifier (C1 W2)

The five moves of the assignment:

1. **Look at the shapes.** `train_set_x_orig` is $(209,64,64,3)$.
2. **Flatten.** `X.reshape(X.shape[0], -1).T` gives $(12288,209)$.
3. **Standardize.** Divide by 255.
4. **Propagate.** Forward `A = sigmoid(w.T @ X + b)`; backward `dZ = A - Y`, `dw = X @ dZ.T / m`, `db = mean(dZ)`.
5. **Optimize and predict.** Threshold at $0.5$, that is $z\gt0$.

> [!PITFALL]
> `X.reshape(12288, 209)` **is not** `X.reshape(209, 12288).T`. Both have the right shape. The first slices the memory in the wrong order and mixes the pixels of different pictures into each column. No assertion can find this. Always flatten first, then transpose, and test it: `X_flat[:, 0]` must equal `X[0].ravel()`.

```python
# Block 9a — C1 W2: from pictures to a one-neuron network
import numpy as np

def make_pictures(m, seed, flip=False):
    """Synthetic stand-in for Ng's cat photographs. Label 1: a disc WITH two pointed ears.
    flip=True: in a random half of the pictures the animal is darker than the ground."""
    r = np.random.default_rng(seed);  yy, xx = np.mgrid[0:64, 0:64]
    X, Y = np.zeros((m, 64, 64, 3), np.uint8), r.integers(0, 2, m)
    for i in range(m):
        cx, cy, R = r.uniform(27, 37), r.uniform(33, 41), r.uniform(12, 17)
        ground, animal = r.uniform(0, 120, 3), r.uniform(135, 255, 3)
        if flip and r.random() < .5: ground, animal = animal, ground
        mask = (xx - cx)**2 + (yy - cy)**2 < R**2
        if Y[i]:
            for s in (-1, 1):
                ex, ey = cx + s * .62 * R, cy - .6 * R       # base centre of the ear
                h = ey - yy                                  # height above the base
                mask |= (h >= 0) & (np.abs(xx - ex) < .45 * R * (1 - h / (1.1 * R)))
        picture = np.where(mask[..., None], animal, ground) + r.normal(0, 20, (64, 64, 3))
        X[i] = np.clip(picture, 0, 255)
    return X, Y.reshape(1, m)

def flatten(X): return X.reshape(X.shape[0], -1).T.astype(np.float32) / 255  # (12288, m)
sig = lambda z: 1 / (1 + np.exp(-z))

def propagate(w, b, X, Y):
    m = X.shape[1]
    Z = w.T @ X + b                                          # (1, m)
    J = np.mean(np.logaddexp(0, Z) - Y * Z)                  # stable cross-entropy
    dZ = (sig(Z) - Y).astype(np.float32)                     # (1, m)
    dw, db = X @ dZ.T / m, dZ.mean()
    assert dw.shape == w.shape
    return dw, db, J

def fit_logistic(X, Y, steps=1000, lr=.005):
    w, b = np.zeros((X.shape[0], 1), np.float32), np.float32(0)   # convex, one unit: fine
    for t in range(steps + 1):
        dw, db, J = propagate(w, b, X, Y)
        if t % 500 == 0: print(f"  step {t:4d}  cost {J:.4f}")
        w -= lr * dw;  b -= np.float32(lr) * db
    return w, b

for flip in (False, True):
    train_orig, Ytr = make_pictures(209, 0, flip)
    test_orig, Yte = make_pictures(500, 1, flip)
    Xtr, Xte = flatten(train_orig), flatten(test_orig)
    print("contrast:", "animal lighter OR darker" if flip else "animal always lighter",
          "|", train_orig.shape, "->", Xtr.shape)
    w, b = fit_logistic(Xtr, Ytr)
    acc = [100 * np.mean((w.T @ X + b > 0) == Y) for X, Y in ((Xtr, Ytr), (Xte, Yte))]
    print(f"  logistic regression: train {acc[0]:.1f}%, test {acc[1]:.1f}%")

# data for block 9c: more pictures, every 4th pixel, both contrasts
small = lambda X: X[:, ::4, ::4, :]
(A, Ya), (B, Yb) = make_pictures(1000, 2, True), make_pictures(500, 3, True)
np.savez("pictures.npz", Xtr=flatten(small(A)), Ytr=Ya, Xte=flatten(small(B)), Yte=Yb)
```

```text
contrast: animal always lighter | (209, 64, 64, 3) -> (12288, 209)
  step    0  cost 0.6931
  step  500  cost 0.1003
  step 1000  cost 0.0555
  logistic regression: train 100.0%, test 97.6%
contrast: animal lighter OR darker | (209, 64, 64, 3) -> (12288, 209)
  step    0  cost 0.6931
  step  500  cost 1.0058
  step 1000  cost 0.7815
  logistic regression: train 58.9%, test 47.2%
```

This is one of the most instructive experiments of the Part. In the first world the animal is always lighter than the ground. The neuron only has to lay a template over the picture, bright pixels at the places of the ears, and it is right in 97.6% of 500 new cases.

In the second world the animal is lighter *or darker* than the ground. For a human this is the same task. For the neuron it is hopeless: 47% on new pictures, a coin toss. The reason is P7.1. "Ears" now means: ear pixels and head pixels are **both** bright or **both** dark. Same or different: that is XOR, in $12\,288$ dimensions. No template can express it.

In Ng's assignment the same one-neuron network reaches about 99% on his 209 training pictures and 70% on his 50 test pictures. Remember when you compare such numbers that 50 test examples mean a standard error of about 6 percentage points. That is why we use 500.

#### Laboratory B — planar data with one hidden layer (C1 W3)

Two classes on the petals of a flower. One hidden layer of 4 tanh units, small random weights, zero biases. The backward pass in Ng's six lines:

$$
\begin{aligned}
\mathrm d\mathbf Z^{[2]}&=\mathbf A^{[2]}-\mathbf Y, & \mathrm d\mathbf W^{[2]}&=\tfrac1m\mathrm d\mathbf Z^{[2]}\mathbf A^{[1]\top}, & \mathrm d\mathbf b^{[2]}&=\tfrac1m\textstyle\sum_{\text{axis 1}}\mathrm d\mathbf Z^{[2]},\\
\mathrm d\mathbf Z^{[1]}&=\mathbf W^{[2]\top}\mathrm d\mathbf Z^{[2]}\odot(1-\mathbf A^{[1]2}), & \mathrm d\mathbf W^{[1]}&=\tfrac1m\mathrm d\mathbf Z^{[1]}\mathbf X^\top, & \mathrm d\mathbf b^{[1]}&=\tfrac1m\textstyle\sum_{\text{axis 1}}\mathrm d\mathbf Z^{[1]}.
\end{aligned}
$$

```python
# Block 9b — C1 W3: the planar flower, logistic regression against one hidden layer
import numpy as np

def flower(m=400, petals=4):                       # the generator of the Coursera lab
    np.random.seed(1);  N = m // 2
    X, Y = np.zeros((m, 2)), np.zeros((m, 1))
    for j in range(2):
        ix = range(N * j, N * (j + 1))
        th = np.linspace(j * 3.12, (j + 1) * 3.12, N) + np.random.randn(N) * .2
        r = petals * np.sin(4 * th) + np.random.randn(N) * .2
        X[ix] = np.c_[r * np.sin(th), r * np.cos(th)];  Y[ix] = j
    return X.T, Y.T

sig = lambda z: 1 / (1 + np.exp(-z))
def cost(A, Y): return -np.mean(Y * np.log(A) + (1 - Y) * np.log(1 - A))

def nn_model(X, Y, n_h, steps=10000, lr=1.2, show=False):
    np.random.seed(2);  m = X.shape[1]
    W1, b1 = np.random.randn(n_h, 2) * .01, np.zeros((n_h, 1))    # small, random
    W2, b2 = np.random.randn(1, n_h) * .01, np.zeros((1, 1))      # biases may be zero
    for t in range(steps):
        A1 = np.tanh(W1 @ X + b1)                                  # (n_h, m)
        A2 = sig(W2 @ A1 + b2)                                     # (1, m)
        if show and t % 2500 == 0: print(f"  step {t:5d}  cost {cost(A2, Y):.4f}")
        dZ2 = A2 - Y                                               # (1, m)
        dW2, db2 = dZ2 @ A1.T / m, dZ2.sum(1, keepdims=True) / m
        dZ1 = (W2.T @ dZ2) * (1 - A1**2)                           # (n_h, m)
        dW1, db1 = dZ1 @ X.T / m, dZ1.sum(1, keepdims=True) / m
        W1 -= lr * dW1;  b1 -= lr * db1;  W2 -= lr * dW2;  b2 -= lr * db2
    return lambda X: sig(W2 @ np.tanh(W1 @ X + b1) + b2) > .5

X, Y = flower();  print("X", X.shape, "Y", Y.shape)
w, b = np.zeros((2, 1)), 0.
for _ in range(5000):
    d = sig(w.T @ X + b) - Y;  w -= .1 * X @ d.T / 400;  b -= .1 * d.mean()
print(f"logistic regression: {100 * np.mean((w.T @ X + b > 0) == Y):.1f}% (training set)")
predict = nn_model(X, Y, 4, show=True)
print(f"4 tanh units: {100 * np.mean(predict(X) == Y):.1f}%")
print("n_h -> accuracy:", ", ".join(
      f"{n}: {100 * np.mean(nn_model(X, Y, n, 5000)(X) == Y):.1f}%"
      for n in (1, 2, 3, 5, 20)))
```

```text
X (2, 400) Y (1, 400)
logistic regression: 47.0% (training set)
  step     0  cost 0.6930
  step  2500  cost 0.2405
  step  5000  cost 0.2226
  step  7500  cost 0.2166
4 tanh units: 90.8%
n_h -> accuracy: 1: 67.5%, 2: 67.2%, 3: 90.8%, 5: 91.2%, 20: 90.0%
```

Logistic regression is worse than guessing: 47%, the number known from the assignment. Four hidden units reach about 91%. One or two units are not enough to bend around the petals. From three units on nothing is gained: twenty units have the capacity, but the noise at the centre of the flower remains, and *training* accuracy says nothing about new points. In the assignment Ng lets you scan sizes up to 50 to see this.

#### Laboratory C — the deep network (C1 W4)

Now the general program, `[LINEAR -> RELU] x (L-1) -> LINEAR -> SIGMOID`, with an assertion wherever a shape can go wrong. The task is the *hard* world of Laboratory A, lighter or darker animals. We take every fourth pixel, $16\times16\times3=768$ inputs, and 1000 training pictures, so that a laptop finishes in well under a minute.

| Object | $l=1$ | $l=2$ | $l=3$ | $l=4$ |
|---|---|---|---|---|
| `W`, `dW` | $(20,768)$ | $(7,20)$ | $(5,7)$ | $(1,5)$ |
| `b`, `db` | $(20,1)$ | $(7,1)$ | $(5,1)$ | $(1,1)$ |
| `Z`, `A`, `dZ`, `dA` | $(20,1000)$ | $(7,1000)$ | $(5,1000)$ | $(1,1000)$ |

```python
# Block 9c — C1 W4: the deep [linear -> relu] x (L-1) -> linear -> sigmoid classifier
import numpy as np
d = np.load("pictures.npz")                                    # written by block 9a
Xtr, Ytr, Xte, Yte = (d[k].astype(np.float32) for k in ("Xtr", "Ytr", "Xte", "Yte"))

def initialize(layer_dims, seed=1):
    r, P = np.random.default_rng(seed), {}
    for l in range(1, len(layer_dims)):
        P[f"W{l}"] = (r.normal(size=(layer_dims[l], layer_dims[l-1]))
                       / np.sqrt(layer_dims[l-1]))
        P[f"b{l}"] = np.zeros((layer_dims[l], 1))
    return {k: p.astype(np.float32) for k, p in P.items()}     # float32: twice as fast

def model_forward(X, P):
    L, A, caches = len(P) // 2, X, []
    for l in range(1, L + 1):
        Z = P[f"W{l}"] @ A + P[f"b{l}"]
        caches.append((A, Z))                                  # A_prev and Z
        A = np.maximum(0, Z) if l < L else 1 / (1 + np.exp(-Z))
        assert A.shape == (P[f"W{l}"].shape[0], X.shape[1])
    return A, caches

def model_backward(AL, Y, caches, P):
    L, m, grads = len(caches), Y.shape[1], {}
    dZ = AL - Y                                                # sigmoid + cross-entropy
    for l in range(L, 0, -1):
        A_prev, Z = caches[l-1]
        grads[f"dW{l}"] = dZ @ A_prev.T / m
        grads[f"db{l}"] = dZ.sum(axis=1, keepdims=True) / m
        assert grads[f"dW{l}"].shape == P[f"W{l}"].shape
        if l > 1:
            dA_prev = P[f"W{l}"].T @ dZ
            dZ = dA_prev * (caches[l-2][1] > 0)                # relu' of the layer below
    return grads

def train(layer_dims, steps=2500, lr=.015, seed=1):
    P = initialize(layer_dims, seed)
    for t in range(steps + 1):
        AL, caches = model_forward(Xtr, P)
        if t % 500 == 0:
            Z = caches[-1][1]
            print(f"  step {t:4d}  cost {np.mean(np.logaddexp(0, Z) - Ytr * Z):.3f}")
        g = model_backward(AL, Ytr, caches, P)
        for l in range(1, len(layer_dims)):
            P[f"W{l}"] -= lr * g[f"dW{l}"];  P[f"b{l}"] -= lr * g[f"db{l}"]
    acc = [100 * np.mean((model_forward(X, P)[0] > .5) == Y)
           for X, Y in ((Xtr, Ytr), (Xte, Yte))]
    print(f"layer_dims {layer_dims}: {sum(p.size for p in P.values()):,} parameters, "
          f"train {acc[0]:.1f}%, test {acc[1]:.1f}%")
    return P

for dims in ([768, 1], [768, 20, 1], [768, 20, 7, 5, 1]): train(dims)
```

```text
  step    0  cost 0.811
  step  500  cost 0.677
  step 1000  cost 0.665
  step 1500  cost 0.654
  step 2000  cost 0.644
  step 2500  cost 0.635
layer_dims [768, 1]: 769 parameters, train 70.2%, test 52.2%
  step    0  cost 0.696
  step  500  cost 0.566
  step 1000  cost 0.326
  step 1500  cost 0.196
  step 2000  cost 0.130
  step 2500  cost 0.094
layer_dims [768, 20, 1]: 15,401 parameters, train 99.0%, test 97.8%
  step    0  cost 0.693
  step  500  cost 0.681
  step 1000  cost 0.478
  step 1500  cost 0.185
  step 2000  cost 0.048
  step 2500  cost 0.025
layer_dims [768, 20, 7, 5, 1]: 15,573 parameters, train 99.7%, test 98.8%
```

The linear model learns 70% of the training pictures by heart and nothing of the rule: 52% on new ones. One hidden layer of 20 ReLUs solves the task: about 98%. So the wall was representation, and the hidden layer took it down.

Now two honest remarks.

**The deeper network is not clearly better.** 98.8% against 97.8% on 500 pictures is a difference of two standard errors at most, and it depends on when you stop. With twice the learning rate we ran both architectures from three seeds each, and both ended near 99%. A task that one fold can solve does not need three. In Ng's assignment, with real photographs, the step from two to four layers does help (72% to 80% on his 50 test pictures). Depth is a hyperparameter. You have to look.

**The learning rate decides whether the experiment can be repeated.** At $\alpha=0.03$ the four-layer network also learned the task, but its cost jumped up and down on the way. The *same seed* ended once at 99.0% and once at 94.0%. The only difference was the order in which parallel threads added their `float32` numbers. At $\alpha=0.015$ the curve is smooth: across our repetitions the printed cost changed by at most $0.003$, and the final accuracies did not change at all. If your result changes when nothing has changed, suspect the step size first.

> [!COURSERA]
> **Three details of the W4 code that are asked again and again.** (1) `for l in reversed(range(L-1))` runs over the ReLU layers, whose index is shifted by one against the caches. (2) In `relu_backward`, `dZ[Z <= 0] = 0` works on a *copy* of `dA`; forget the copy and you destroy `dA`. (3) The gradient of layer $l$ needs `A_prev` of layer $l$, which is the `A` of layer $l-1$. That is why the linear cache stores `(A_prev, W, b)`.

#### Laboratory D — Nielsen's `network.py`

74 lines, as Nielsen counts them, made digit recognition understandable for a generation of students. Three things are new. **Mini-batches:** each step uses 10 examples, so one epoch makes many small, noisy, cheap steps. **Ten outputs** with one-hot targets; the answer is the most active one. **Negative indices:** `weights[-l]` counts layers from the end, which is the natural direction of the backward pass.

```python
# Block 9d — Nielsen's network.py, on the 8x8 digits that ship with scikit-learn
import numpy as np
from sklearn.datasets import load_digits
sigmoid = lambda z: 1 / (1 + np.exp(-z))

class Network:
    def __init__(self, sizes, seed=0, cost="quadratic"):
        self.rng, self.cost = np.random.default_rng(seed), cost
        self.sizes, self.num_layers = sizes, len(sizes)
        self.biases  = [self.rng.normal(size=(y, 1)) for y in sizes[1:]]
        self.weights = [self.rng.normal(size=(y, x)) for x, y in zip(sizes[:-1], sizes[1:])]

    def feedforward(self, a):                                  # a may hold many columns
        for b, w in zip(self.biases, self.weights): a = sigmoid(w @ a + b)
        return a

    def backprop(self, x, y):                                  # x, y: one column each
        activation, activations, zs = x, [x], []
        for b, w in zip(self.biases, self.weights):
            z = w @ activation + b;  zs.append(z)
            activation = sigmoid(z); activations.append(activation)
        delta = activations[-1] - y                                             # BP1
        if self.cost == "quadratic": delta = delta * activation * (1 - activation)
        nabla_b, nabla_w = [None] * len(self.biases), [None] * len(self.weights)
        nabla_b[-1], nabla_w[-1] = delta, delta @ activations[-2].T             # BP3, BP4
        for l in range(2, self.num_layers):
            sp = activations[-l] * (1 - activations[-l])
            delta = (self.weights[-l+1].T @ delta) * sp                         # BP2
            nabla_b[-l], nabla_w[-l] = delta, delta @ activations[-l-1].T
        return nabla_b, nabla_w

    def SGD(self, X, Y, epochs, mini_batch_size, eta, test=None):
        for j in range(epochs):
            order = self.rng.permutation(X.shape[1])
            for k in range(0, len(order), mini_batch_size):
                batch = order[k:k + mini_batch_size]
                gs = [self.backprop(X[:, [i]], Y[:, [i]]) for i in batch]
                step = eta / len(batch)
                self.biases  = [b - step * sum(g[0][l] for g in gs)
                                for l, b in enumerate(self.biases)]
                self.weights = [w - step * sum(g[1][l] for g in gs)
                                for l, w in enumerate(self.weights)]
            if test and j in (0, 1, 2, 9, 29):
                print(f"  Epoch {j}: {self.evaluate(*test)} / {len(test[1])}")
    def evaluate(self, X, labels):
        return int(np.sum(self.feedforward(X).argmax(0) == labels))

D = load_digits();  order = np.random.default_rng(0).permutation(len(D.target))
X, lab = D.data[order].T / 16.0, D.target[order]               # (64, 1797)
Y = np.eye(10)[lab].T                                          # one-hot columns
tr, te = slice(0, 1437), slice(1437, None)
for sizes, cost, eta in [([64, 30, 10], "quadratic", 3.0),
                         ([64, 30, 10], "cross-entropy", .5),
                         ([64, 10], "cross-entropy", .5)]:
    print(f"sizes {sizes}, {cost} cost, eta = {eta}")
    net = Network(sizes, cost=cost)
    net.SGD(X[:, tr], Y[:, tr], 30, 10, eta, test=(X[:, te], lab[te]))
dark = np.array([X[:, tr].mean(0)[lab[tr] == c].mean() for c in range(10)])
guess = np.abs(X[:, te].mean(0)[:, None] - dark).argmin(1)
print(f"baseline 'how dark is the image': {np.sum(guess == lab[te])} / {len(lab[te])}")
```

```text
sizes [64, 30, 10], quadratic cost, eta = 3.0
  Epoch 0: 248 / 360
  Epoch 1: 298 / 360
  Epoch 2: 327 / 360
  Epoch 9: 348 / 360
  Epoch 29: 353 / 360
sizes [64, 30, 10], cross-entropy cost, eta = 0.5
  Epoch 0: 289 / 360
  Epoch 1: 319 / 360
  Epoch 2: 339 / 360
  Epoch 9: 351 / 360
  Epoch 29: 354 / 360
sizes [64, 10], cross-entropy cost, eta = 0.5
  Epoch 0: 310 / 360
  Epoch 1: 326 / 360
  Epoch 2: 338 / 360
  Epoch 9: 345 / 360
  Epoch 29: 350 / 360
baseline 'how dark is the image': 43 / 360
```

- The network with 30 hidden sigmoids recognizes 353 of 360 unseen digits, 98%. On the full MNIST set of 60 000 images Nielsen reports about 95% for the network $[784,30,10]$ and above 96% for 100 hidden units.
- **Cross-entropy starts faster:** 289 against 248 correct after the first epoch, although its learning rate is six times smaller. This is the cure of P7.3 at work. The final results differ by one digit, which means nothing.
- **No hidden layer** gives 350. On these tiny, centred digits a linear classifier is already very good. Try it before you build anything else.
- Guessing from the *average darkness* alone gives 43 of 360. Nielsen invented this baseline as a joke with a serious purpose: a number like 98% means something only next to a stupid method.

> [!TEACHER NOTE]
> Why ten outputs and not four, when four bits suffice to encode ten digits? Nielsen's answer: an output neuron must *weigh evidence from shapes*. "Is it a 0?" is a question about shapes: a loop on the left, a loop on the right. "Is the first bit of the digit's number a 1?" is not a question about shapes at all.

### Step 4 — Algorithmic recipe

The general checklist, valid for every network you will ever write:

1. **Baseline** first: majority class, average darkness, logistic regression.
2. Print shapes. Flatten, scale, cast to one dtype.
3. Initialize: random weights with scale $1/\sqrt{n_{prev}}$, zero biases.
4. Look at the first loss. For $K$ balanced classes it must be close to $\ln K$ ($0.693$ for two). If not, stop and search.
5. **Gradient check** on a tiny network.
6. **Overfit five examples.** If the loss does not go to zero, there is a bug.
7. Train. Plot the cost. Rising or wildly jumping: lower $\alpha$. Falling like a straight line: raise it.
8. Judge on data that were never used, and enough of them.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Ng C1 W2–W4 labs** | The canonical decomposition into helper functions; assertions; the habit of testing each function alone. |
| **Nielsen Ch. 1–2** | SGD with mini-batches in readable code; baselines; the honest story of a badly chosen learning rate (at $\eta=0.001$ almost nothing happens, at $\eta=100$ the network guesses). |
| **Mitchell §4.7** | A complete case study with *design decisions*: encoding the input, 1-of-$n$ output, targets $0.1/0.9$ so that the weights stay finite, number of hidden units, momentum. |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> **A network with a bug still learns.** Networks are so flexible that they work around wrong gradients. A forgotten `(1 - A1**2)`, a doubled $\frac1m$, a bias that is never updated: the loss still falls, only less. "The cost goes down" is not a test. The gradient check is.

Check yourself.

> [!CHECKPOINT]
>
> 1. The first printed cost of a binary classifier is $4.2$. What do you suspect? *(Weights too large or inputs not scaled. A fresh network should say about $\ln2$.)*
> 2. In 9a, why may the weights start at zero? *(One unit, convex loss, no symmetry to break.)*
> 3. One epoch of 9d uses 1437 examples with batches of 10. How many updates? *(144; the last batch has 7 examples.)*
> 4. Your four-layer network and your two-layer network have 99.0% and 99.2% on 500 test pictures. Which is better? *(Undecided. The standard error is about 0.4 points.)*

---

## Putting It All Together

### The seven threads of Part 7

1. **Learn the features.** A network is a linear model on top of $\boldsymbol\phi(\mathbf x;\boldsymbol\theta)$. The hidden layers move the data until the last layer finds the problem easy (P7.1).
2. **Shapes are the units of our physics.** Every gradient has the shape of its parameter. Many weight vectors describe one function, and identical units stay identical, so start with random weights (P7.2).
3. **The loss is a likelihood.** Choose the distribution of $y$. Output unit and loss follow, and the error signal is $\mathbf a-\mathbf y$ (P7.3).
4. **Never compute anything twice.** That is all of backpropagation. The gradient costs as much as a few forward passes, whatever the number of weights (P7.4).
5. **Curvature is available on demand.** You cannot store $\mathbf H$, but you can multiply with it exactly, and near a good minimum approximate it by outer products (P7.5).
6. **Representation is never the excuse, but size is.** One hidden layer can do everything, sometimes only at exponential width. Depth is reuse (P7.6, P7.7).
7. **One number is not an answer.** Predict a distribution if the world is ambiguous, and average over weights if you are ignorant (P7.8).

### One table to place every idea

| If the difficulty is… | then the tool is… | and its price is… |
|---|---|---|
| classes not linearly separable | a hidden layer | a non-convex loss |
| identical hidden units | random initial weights | results depend on the seed |
| slow learning at the output | the matched loss | none |
| slow learning in early layers | ReLU, good scaling (Part 8) | dead units |
| too many derivatives | reverse-mode AD | memory for the cache |
| doubt about your gradient | central differences | $2P$ forward passes, once |
| ill-conditioned curvature | Gauss–Newton, $\mathbf H\mathbf v$ | linear systems |
| exponential width | depth | harder optimization |
| several correct answers | mixture density network | no closed form for the mode |
| overconfidence away from data | Bayesian network | a $W\times W$ matrix, a local approximation |

### Cross-Book Synthesis: who teaches what best

| Topic | Read first | Then | Why |
|---|---|---|---|
| Neurons, sigmoid, SGD | **Nielsen Ch. 1** | Mitchell §4.1–4.4 | patience, pictures, working code |
| Shapes and implementation | **Ng C1 W2–W4** | — | nobody is more careful |
| Backpropagation | **Nielsen Ch. 2** | Goodfellow §6.5 | first the four equations, then the general graph |
| Output units and losses | **Goodfellow §6.2** | Nielsen Ch. 3; Bishop §5.2 | likelihood first; then the slowdown |
| Hidden units | **Goodfellow §6.3** | Ng C1 W3 | complete and honest about what is unknown |
| Jacobian and Hessian | **Bishop §5.3–5.4** | Goodfellow §6.5.10 | the only complete account |
| Universal approximation | **Nielsen Ch. 4** | Goodfellow §6.4.1 | see it; then learn its limits |
| Depth | **Bengio FTML §2** | Goodfellow §6.4, §15.5 | the arguments, with their fine print |
| MDN and Bayesian networks | **Bishop §5.6–5.7** | Murphy §16.5.7 | derivations with all steps |
| History | **Goodfellow §1.2** | Murphy §16.5 | causes, not only dates |

### Rosetta vocabulary

| You read… | …it is the same as |
|---|---|
| feedforward network, MLP, fully connected or dense network | a composition of affine maps and elementwise nonlinearities |
| pre-activation, weighted input, logit (last layer), $net_j$ | $z$ |
| error, delta, sensitivity, adjoint of $z$, `dZ` | $\partial\mathcal L/\partial z$ |
| backpropagation, reverse-mode AD, reverse accumulation, VJP | $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$ |
| forward-mode AD, tangent propagation of values, JVP, R-operator | $\dot{\mathbf y}=\mathbf J\dot{\mathbf x}$ |
| cross-entropy, log loss, negative log-likelihood, deviance (up to a factor 2) | $-\ln p(y\mid\mathbf x)$ |
| Multinoulli, categorical, 1-of-$K$, one-hot target | one of $K$ classes |
| outer-product approximation, Gauss–Newton, Levenberg–Marquardt matrix | $\sum_n\mathbf g_n\mathbf g_n^\top$ of *outputs* |
| weight decay, L2 penalty, Gaussian prior | $\frac\alpha2\lVert\mathbf w\rVert^2$ |
| epoch / iteration | one pass over the data / one parameter update |

### Part 7 Formula Sheet

**Forward.** $\mathbf Z^{[l]}=\mathbf W^{[l]}\mathbf A^{[l-1]}+\mathbf b^{[l]}$, $\;\mathbf A^{[l]}=g^{[l]}(\mathbf Z^{[l]})$, $\;\mathbf W^{[l]}:(n^{[l]},n^{[l-1]})$, parameters $\sum_ln^{[l]}(n^{[l-1]}+1)$.

**Backward, one example.**

$$
\boldsymbol\delta^{[L]}=\nabla_{\mathbf a}\mathcal L\odot g'(\mathbf z^{[L]}),\quad
\boldsymbol\delta^{[l]}=(\mathbf W^{[l+1]\top}\boldsymbol\delta^{[l+1]})\odot g'(\mathbf z^{[l]}),\quad
\frac{\partial\mathcal L}{\partial\mathbf b^{[l]}}=\boldsymbol\delta^{[l]},\quad
\frac{\partial\mathcal L}{\partial\mathbf W^{[l]}}=\boldsymbol\delta^{[l]}\mathbf a^{[l-1]\top}
$$

**Backward, batch.** $\mathrm d\mathbf W^{[l]}=\frac1m\mathrm d\mathbf Z^{[l]}\mathbf A^{[l-1]\top}$, $\;\mathrm d\mathbf b^{[l]}=\frac1m\sum_i\mathrm d\mathbf Z^{[l](i)}$, $\;\mathrm d\mathbf A^{[l-1]}=\mathbf W^{[l]\top}\mathrm d\mathbf Z^{[l]}$.

**Matched outputs.** linear + MSE, sigmoid + BCE, softmax + CCE: $\boldsymbol\delta^{[L]}=\mathbf a^{[L]}-\mathbf y$. Mismatched: sigmoid + MSE gives $(a-y)\,a(1-a)$.

**Derivatives.** $\sigma'=\sigma(1-\sigma)$; $\tanh'=1-\tanh^2$; $\mathrm{ReLU}'=\mathbb 1[z\gt0]$; $\zeta'=\sigma$; $\mathrm{GELU}'=\Phi(z)+z\varphi(z)$; $\partial a_k/\partial z_j=a_k(\mathbb 1[k=j]-a_j)$ for softmax.

**Matrix product rule.** $\mathbf C=\mathbf A\mathbf B$: $\;\bar{\mathbf A}=\bar{\mathbf C}\mathbf B^\top$, $\;\bar{\mathbf B}=\mathbf A^\top\bar{\mathbf C}$.

**Curvature.**

$$
\mathbf H\approx\sum_n\mathbf g_n\mathbf g_n^\top\ \text{(MSE)},\qquad\mathbf H\approx\sum_n\hat y_n(1-\hat y_n)\mathbf g_n\mathbf g_n^\top\ \text{(BCE)}
$$

$$
\mathbf H\mathbf v=\mathcal R\{\nabla E\}=\nabla_{\mathbf w}\big[(\nabla_{\mathbf w}E)^\top\mathbf v\big]
$$

**Symmetry.** $M!\,2^M$ copies for $M$ tanh units; for ReLU also the continuous scaling $c,\,1/c$.

**Approximation.** step at $s=-b/w$; bump = difference of two steps; tower threshold $(d-\frac12)h$; $N^d$ towers.

**Depth.** pieces of a tent network $2^L$; regions of one layer $\le\sum_{j\le d}\binom nj$; deep $\ge\lfloor n/d\rfloor^{d(L-1)}\sum_{j\le d}\binom nj$; parity: $2^{d-1}+1$ gates in depth 2, $3(d-1)$ in a tree.

**MDN.** $\partial\mathcal L/\partial z^\pi_k=\pi_k-\gamma_k$; $\;\partial\mathcal L/\partial z^\mu_{kj}=\gamma_k(\mu_{kj}-y_j)/\sigma_k^2$; $\;\partial\mathcal L/\partial z^\sigma_k=\gamma_k(D-\lVert\mathbf y-\boldsymbol\mu_k\rVert^2/\sigma_k^2)$; $K(D+2)$ outputs.

**BNN.** $\mathbf A=\alpha\mathbf I+\beta\mathbf H$; $\;\sigma^2(\mathbf x)=\beta^{-1}+\mathbf g^\top\mathbf A^{-1}\mathbf g$; $\;\gamma=\sum_i\lambda_i/(\lambda_i+\alpha)$; $\;\alpha=\gamma/\lVert\mathbf w\rVert^2$; $\;\beta^{-1}=\sum_ne_n^2/(N-\gamma)$; $\;p\approx\sigma(z/\sqrt{1+\pi\sigma_z^2/8})$.

### Corrections to the source books used in this Part

I compared each of the book places with the printed page. None of them damages the books; all of them can cost you an evening.

| Place | Printed | Should be |
|---|---|---|
| Bishop, caption of Fig. 5.6 | axis lengths inversely proportional to the square roots of the *eigenvectors* $\lambda_i$ | *eigenvalues* |
| Bishop §5.3.2 | hidden units with "logistic sigmoid activation functions given by" $h(a)\equiv\tanh(a)$ | tanh, as in the formula |
| Bishop (5.95) | $x_ih'(a_{j'})\{\delta_kI_{jj'}+z_j\sum_{k'}w^{(2)}_{k'j'}H_{kk'}\}$ | $x_ih'(a_j)\{\delta_kI_{jj'}+z_{j'}\sum_{k'}w^{(2)}_{k'j}M_{kk'}\}$ |
| Bishop §5.6, (5.149)–(5.153) | text: $L$ components and $K$ target dimensions; sums run over $K$ components, in (5.153) even to $k$ | one letter for each; here $K$ components, $D$ dimensions |
| Bishop (5.157) | $-\gamma_k\{\lVert\mathbf t-\boldsymbol\mu_k\rVert^2/\sigma_k^3-1/\sigma_k\}$ as derivative with respect to $a^\sigma_k$ | $\gamma_k\{D-\lVert\mathbf t-\boldsymbol\mu_k\rVert^2/\sigma_k^2\}$; the printed form is the derivative with respect to $\sigma_k$, for one target dimension |
| Bishop (5.190) | $\sigma(\kappa(\sigma_a^2)\,\mathbf b^\top\mathbf w_{MAP})$ | $\sigma(\kappa(\sigma_a^2)\,a_{MAP}(\mathbf x))$: the network is not linear in $\mathbf w$ |
| Goodfellow (6.42) | $O\big(\binom nd^{d(l-1)}n^d\big)$ | $\Omega\big((n/d)^{d(l-1)}n^d\big)$: a fraction, and a lower bound |
| Murphy (16.66) | $J=-\sum_n\sum_k(\hat y_{nk}-y_{nk})^2$ | no minus sign; with $\frac12$ it matches his $\delta=\hat y-y$ in (16.69) |
| Murphy (16.89) | $E_D=\sum_n[y_n\ln f+(1-y_n)\ln f]$ | $E_D=-\sum_n[y_n\ln f+(1-y_n)\ln(1-f)]$ |
| Murphy after (16.96) | $\mathbf g=\nabla_{\mathbf x}a(\mathbf x,\mathbf w_{MP})$ | $\nabla_{\mathbf w}a$, as in his (16.93) |
| Mitchell §4.4.1 | OR with inputs $\pm1$, $w_1=w_2=.5$: threshold weight $w_0=-.3$ | $w_0=+.3$; with $-.3$ the unit still computes AND |
| Course 1 notation handout | cost sums start at $i=0$ | $i=1,\dots,m$ |

---

## Part 7 Mastery Exam

*Closed book. Two and a half hours. Paper and pencil, a calculator, and for Question 9 an editor. Write derivations in full: the exam asks for reasons, not for results.*

### Section A — Neurons, shapes, symmetry

**Question 1 (XOR).** (a) Prove that no single threshold unit computes XOR. (b) Give weights for a network with two threshold units and one threshold output that does. (c) Why does a network with ten *linear* hidden layers not help?

> [!CHECKPOINT]
> **Answer 1.** (a) The corners demand $b\le0$, $w_1+b\gt0$, $w_2+b\gt0$, $w_1+w_2+b\le0$. The sum of the middle two is $w_1+w_2+2b\gt0$, the sum of the outer two $w_1+w_2+2b\le0$. Contradiction.
>
> (b) $h_1=\mathbb 1[x_1+x_2-0.5\gt0]$ (OR), $h_2=\mathbb 1[-2x_1-2x_2+3\gt0]$ (NAND), $y=\mathbb 1[h_1+h_2-1.5\gt0]$ (AND).
>
> (c) A product of matrices is a matrix: the network is one linear map.

**Question 2 (shapes).** A network has `layer_dims = [12288, 20, 7, 5, 1]`, and the batch has $m=209$ columns. (a) Shapes of $\mathbf W^{[2]}$, $\mathbf b^{[3]}$, $\mathbf Z^{[1]}$, $\mathrm d\mathbf A^{[2]}$. (b) Number of parameters. (c) The labels arrive with shape `(209,)`. The code computes `AL - Y`. What happens in NumPy? (d) And if the output layer had 3 units and `Y` the shape `(3,)`?

> [!CHECKPOINT]
> **Answer 2.** (a) $(7,20)$, $(5,1)$, $(20,209)$, $(7,209)$.
>
> (b) $20\cdot12289+7\cdot21+5\cdot8+1\cdot6=245\,780+147+40+6=245\,973$.
>
> (c) `AL` is $(1,209)$. NumPy aligns from the right, $(1,209)-(209,)\to(1,209)$: correct by luck. In the row convention, $(209,1)-(209,)\to(209,209)$: silently wrong.
>
> (d) $(3,209)-(3,)$: the last dimensions 209 and 3 do not match, an error. Reshape to $(3,1)$ and it would subtract the same target from every example.

**Question 3 (symmetry).** (a) How many equivalent weight vectors has a network with one hidden layer of 5 tanh units? Justify both factors. (b) What changes for ReLU? (c) Prove that two hidden units with equal initial weights stay equal. (d) Zero weights from input to hidden, random weights from hidden to output: does it train?

> [!CHECKPOINT]
> **Answer 3.** (a) $5!\cdot2^5=3840$. Permuting units with all their weights leaves the sum in the next layer unchanged. Since tanh is odd, reversing the signs of all incoming and all outgoing weights of a unit cancels.
>
> (b) No sign flips. But incoming weights and bias times $c\gt0$ and outgoing weights times $1/c$ give the same function: a continuum.
>
> (c) Equal inputs give equal $z$ and $a$; equal outgoing weights give equal $\delta$; so all updates are equal, and by induction the units are equal for ever.
>
> (d) Yes, with tanh or sigmoid: $\delta_j=g'(0)\sum_kW_{kj}\delta_k$ differs between units. With ReLU and the convention $g'(0)=0$ it does **not**: all $z_j=0$, all $\delta_j=0$, and the input weights never move.

### Section B — Outputs, losses, activations

**Question 4 (exit test).** Derive $\boldsymbol\delta^{[L]}=\mathbf a^{[L]}-\mathbf y$ for softmax with cross-entropy. Then compute $\mathbf a$, $\mathcal L$ and $\boldsymbol\delta$ for $\mathbf z=(1,1,0)$ and true class 3.

> [!CHECKPOINT]
> **Answer 4.** $\mathcal L=-\sum_ky_kz_k+\ln\sum_je^{z_j}$, using $\sum_ky_k=1$. Differentiate: $\partial\mathcal L/\partial z_j=-y_j+e^{z_j}/\sum_ie^{z_i}=a_j-y_j$. (This way needs no Jacobian.)
>
> $\mathbf a=(e,e,1)/(2e+1)=(0.4223,0.4223,0.1554)$, $\mathcal L=\ln(2e+1)=1.8620$, $\boldsymbol\delta=(0.4223,0.4223,-0.8446)$.

**Question 5 (learning slowdown).** (a) For a sigmoid neuron with squared error and $y=0$, find the output $a$ at which it learns fastest. (b) Compare the two error signals at $a=0.99$. (c) Derive the cross-entropy from the demand $\partial C/\partial z=a-y$. (d) Does cross-entropy also remove the slowdown in hidden layers?

> [!CHECKPOINT]
> **Answer 5.** (a) Maximize $a^2(1-a)$: $2a-3a^2=0$, $a=\frac23$.
>
> (b) Squared error $0.99^2\cdot0.01=0.0098$; cross-entropy $0.99$. A factor of 101.
>
> (c) $\frac{\partial C}{\partial a}=\frac{a-y}{a(1-a)}=-\frac ya+\frac{1-y}{1-a}$; integrate: $C=-y\ln a-(1-y)\ln(1-a)+$ const.
>
> (d) No. BP2 contains $g'(\mathbf z^{[l]})$ for every hidden layer.

**Question 6 (choosing outputs).** Name output unit and loss: (a) tomorrow's temperature; (b) tomorrow's temperature with a statement of how sure you are; (c) which of 5 species is on the photo; (d) which of 5 species *are* on the photo, any number; (e) joint angles that bring a robot's hand to a given point.

> [!CHECKPOINT]
> **Answer 6.** (a) Linear, MSE. (b) Linear mean plus softplus precision (or exp width), Gaussian NLL. (c) 5 softmax units, categorical cross-entropy. (d) 5 sigmoids, sum of binary cross-entropies. (e) Mixture density network, because several poses are correct and their average is not.

**Question 7 (activations).** (a) Derive $\tanh'$ and show $\tanh z=2\sigma(2z)-1$. (b) $\mathrm{GELU}'(0)$? (c) A ReLU unit has $z\lt0$ on all training examples. What will training do to it? Name two remedies. (d) How many linear pieces can a maxout unit with $k$ pieces have on one input, and what shape must it have?

> [!CHECKPOINT]
> **Answer 7.** (a) $\tanh=\sinh/\cosh$ and the quotient rule give $1-\tanh^2$. $2\sigma(2z)-1=\frac{2}{1+e^{-2z}}-1=\frac{1-e^{-2z}}{1+e^{-2z}}=\tanh z$.
>
> (b) $\Phi(0)+0\cdot\varphi(0)=\frac12$.
>
> (c) Nothing: its $\delta$ is zero on every example, it is dead. Remedies: a leaky variant, a smaller learning rate, a small positive initial bias.
>
> (d) At most $k$. As a maximum of linear functions it is convex.

### Section C — Backpropagation

**Question 8 (exit test).** State and derive the four equations of backpropagation. Then do one hand calculation: $\mathbf x=(1,2)^\top$, $\mathbf W^{[1]}=\begin{pmatrix}1&-1\\2&1\end{pmatrix}$, $\mathbf b^{[1]}=\mathbf0$, ReLU, $\mathbf W^{[2]}=(3,\,1)$, $b^{[2]}=0$, linear output, $\mathcal L=\frac12(\hat y-y)^2$, $y=1$. Find all gradients, and the loss after one step with $\alpha=0.01$.

> [!CHECKPOINT]
> **Answer 8.** Derivations as in P7.4: chain rule from $z^{[L]}$ through $a^{[L]}$; from $z^{[l]}_j$ through all $z^{[l+1]}_k$; $\partial z_j/\partial b_j=1$; $\partial z_j/\partial W_{jk}=a_k$.
>
> Forward: $\mathbf z^{[1]}=(-1,4)$, $\mathbf a^{[1]}=(0,4)$, $\hat y=4$, $\mathcal L=4.5$.
>
> Backward: $\delta^{[2]}=3$; $\mathrm d\mathbf W^{[2]}=(0,12)$, $\mathrm db^{[2]}=3$; $\boldsymbol\delta^{[1]}=(9,3)\odot(0,1)=(0,3)$; $\mathrm d\mathbf W^{[1]}=\begin{pmatrix}0&0\\3&6\end{pmatrix}$, $\mathrm d\mathbf b^{[1]}=(0,3)$. The first hidden unit is off and learns nothing.
>
> Update: second row of $\mathbf W^{[1]}$ is $(1.97,0.94)$ with bias $-0.03$; $\mathbf W^{[2]}=(3,0.88)$, $b^{[2]}=-0.03$. Now $a_2=1.97+1.88-0.03=3.82$, $\hat y=0.88\cdot3.82-0.03=3.3316$, $\mathcal L=2.718$. (The first unit stays off.)

**Question 9 (exit test).** Write a two-layer network (tanh, sigmoid, cross-entropy) in NumPy with a gradient check, and train it on XOR.

> [!CHECKPOINT]
> **Answer 9.** One solution follows below. Yours passes if the relative error is under $10^{-7}$.

```python
# Exam, Question 9 — a two-layer network that passes a gradient check
import numpy as np
rng = np.random.default_rng(0)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

def cost_and_grads(P, X, Y):
    W1, b1, W2, b2 = P;  m = X.shape[1]
    Z1 = W1 @ X + b1;   A1 = np.tanh(Z1)
    Z2 = W2 @ A1 + b2
    J = np.mean(np.maximum(Z2, 0) - Y * Z2 + np.log1p(np.exp(-np.abs(Z2))))
    dZ2 = sigmoid(Z2) - Y                                   # BP1, matched pair
    dZ1 = (W2.T @ dZ2) * (1 - A1**2)                        # BP2
    return J, [dZ1 @ X.T / m,  dZ1.sum(1, keepdims=True) / m,
               dZ2 @ A1.T / m, dZ2.sum(1, keepdims=True) / m]

X = np.array([[0., 0, 1, 1], [0, 1, 0, 1]]);  Y = np.array([[0., 1, 1, 0]])
P = [rng.normal(size=(4, 2)), np.zeros((4, 1)), rng.normal(size=(1, 4)), np.zeros((1, 1))]
J, G = cost_and_grads(P, X, Y);  num = [np.zeros_like(p) for p in P];  e = 1e-6
for p, n in zip(P, num):
    for i in np.ndindex(p.shape):
        old = p[i]
        p[i] = old + e;  up = cost_and_grads(P, X, Y)[0]
        p[i] = old - e;  dn = cost_and_grads(P, X, Y)[0]
        p[i] = old;      n[i] = (up - dn) / (2 * e)
g, n = (np.concatenate([q.ravel() for q in L]) for L in (G, num))
r = np.linalg.norm(g - n) / (np.linalg.norm(g) + np.linalg.norm(n))
print("relative error %.1e" % r)
for t in range(2000):
    J, G = cost_and_grads(P, X, Y)
    for p, d in zip(P, G): p -= 0.5 * d
print("XOR after 2000 steps: cost %.4f, predictions" % J,
      sigmoid(P[2] @ np.tanh(P[0] @ X + P[1]) + P[3]).round(3))
```

```text
relative error 3.8e-10
XOR after 2000 steps: cost 0.0015, predictions [[0.001 0.998 0.998 0.002]]
```

**Question 10 (automatic differentiation).** (a) $f:\mathbb R^3\to\mathbb R^{1000}$: which mode for the full Jacobian, and how many sweeps? (b) Why does reverse mode need memory proportional to depth? (c) Between $x$ and $J$ there are 20 levels, and in each the value is used twice. How many paths are there, and how many edges must be visited? (d) What is the difference between symbol-to-number and symbol-to-symbol differentiation, and which one gives second derivatives without new code?

> [!CHECKPOINT]
> **Answer 10.** (a) Forward mode, 3 sweeps; reverse would need 1000.
>
> (b) Local derivatives depend on forward values, and are used in reversed order. All values must be kept, or recomputed (checkpointing trades time for memory).
>
> (c) $2^{20}=1\,048\,576$ paths. The number of edges is proportional to 20.
>
> (d) The first returns numbers for given inputs. The second returns a new graph for the derivative, which can be differentiated again.

### Section D — Curvature

**Question 11 (a small Hessian).** $\hat y=v\,\mathrm{ReLU}(wx)$ with $w=1,\ v=2,\ x=1,\ y=1$ and $E=\frac12(\hat y-y)^2$. (a) Gradient, exact Hessian, eigenvalues. (b) The outer-product approximation. What does it miss? (c) $\mathbf H\mathbf v$ for the direction $(1,-1)$ by the R-operator.

> [!CHECKPOINT]
> **Answer 11.** Here $\hat y=vw=2$, $e=1$. (a) $\nabla E=(ev,ew)=(2,1)$. $\mathbf H=\begin{pmatrix}v^2&e+vw\\e+vw&w^2\end{pmatrix}=\begin{pmatrix}4&3\\3&1\end{pmatrix}$, eigenvalues $\frac{5\pm\sqrt{45}}2=5.854,\,-0.854$.
>
> (b) $\mathbf g=(v,w)=(2,1)$, $\mathbf g\mathbf g^\top=\begin{pmatrix}4&2\\2&1\end{pmatrix}$. It misses the residual term $e\,\nabla\nabla\hat y$, which sits off the diagonal, and with it the negative eigenvalue.
>
> (c) $\mathcal R\{a\}=1$, $\mathcal R\{\hat y\}=v\cdot1+(-1)\cdot a=1$, $\mathcal R\{e\}=1$. $\mathcal R\{ev\}=1\cdot2+1\cdot(-1)=1$; $\mathcal R\{ea\}=1\cdot1+1\cdot1=2$. So $\mathbf H\mathbf v=(1,2)$. Check: $(4-3,\,3-1)$.

**Question 12 (outer products).** (a) Derive the outer-product approximation for squared error and give two reasons for dropping the second term. (b) What replaces it for the sigmoid with cross-entropy? (c) What goes wrong if one uses gradients of the loss instead of gradients of the output?

> [!CHECKPOINT]
> **Answer 12.** (a) $\mathbf H=\sum\mathbf g_n\mathbf g_n^\top+\sum(\hat y_n-y_n)\nabla\nabla\hat y_n$. The residuals are small for a good fit; or they have mean zero and are uncorrelated with $\nabla\nabla\hat y_n$ if $\hat y\approx\mathbb E[y\mid\mathbf x]$.
>
> (b) $\sum\hat y_n(1-\hat y_n)\mathbf g_n\mathbf g_n^\top$, with $\mathbf g_n$ the gradient of the logit.
>
> (c) One gets $\sum(\hat y_n-y_n)^2\mathbf g_n\mathbf g_n^\top$, the empirical Fisher matrix, which vanishes at a perfect fit although the curvature does not.

### Section E — Power and depth

**Question 13 (universal approximation).** (a) State the theorem with its quantifiers. (b) Build a tower in $d=3$: how many first-layer units, which threshold? (c) How many towers for resolution $1/20$? (d) Name three things the theorem does not promise. (e) Why are polynomials excluded as activation?

> [!CHECKPOINT]
> **Answer 13.** (a) For every continuous $f$ on $[0,1]^d$ and every $\varepsilon\gt0$ *there exist* a width and weights such that the largest error is below $\varepsilon$.
>
> (b) Three ridges of two steps each: 6 units. Threshold $\frac52h$.
>
> (c) $20^3=8000$.
>
> (d) A moderate width; that training finds the weights; that the result generalizes. (Also: anything outside the compact set.)
>
> (e) With an activation of degree $r$ all networks of any width are polynomials of degree at most $r$.

**Question 14 (depth).** (a) Prove that a depth-2 OR-of-ANDs for parity of $d$ bits needs $2^{d-1}$ AND gates. (b) Evaluate it for $d=6$ and compare with a tree. (c) Guaranteed number of regions for $d=2$, $n=4$, $L=3$? (d) "The theorem proves that my tabular data need ten layers." Reply.

> [!CHECKPOINT]
> **Answer 14.** (a) An AND gate that ignores $x_j$ stays on when $x_j$ flips, but the parity changes. So each gate fixes all $d$ bits and accepts one input. There are $2^{d-1}$ odd inputs.
>
> (b) $32$ ANDs and one OR, against $3\cdot5=15$ gates.
>
> (c) $\lfloor4/2\rfloor^{2\cdot2}\big(1+4+6\big)=16\cdot11=176$.
>
> (d) The theorems show that functions exist which need depth. They say nothing about your function. Try a shallow model and boosted trees first.

### Section F — Probabilistic networks and practice

**Question 15 (MDN).** (a) Derive $\partial\mathcal L/\partial z^\pi_k=\pi_k-\gamma_k$. (b) $K=2$, $D=1$, $\boldsymbol\pi=(\frac12,\frac12)$, $\boldsymbol\mu=(0,1)$, $\sigma_1=\sigma_2=1$, target $y=0$: compute all six error signals. (c) Why should you not predict the mean?

> [!CHECKPOINT]
> **Answer 15.** (a) $\mathcal L=-\ln\sum_je^{z^\pi_j}\mathcal N_j+\ln\sum_je^{z^\pi_j}$; the derivative is $-\gamma_k+\pi_k$.
>
> (b) $\gamma_1=1/(1+e^{-1/2})=0.6225$, $\gamma_2=0.3775$. $\boldsymbol\delta^\pi=(-0.1225,\,0.1225)$. $\boldsymbol\delta^\mu=(0,\,0.3775)$. $\boldsymbol\delta^\sigma=(0.6225\cdot(1-0),\;0.3775\cdot(1-1))=(0.6225,\,0)$.
>
> (c) Between two modes the mean may have almost no probability: the average of two good solutions need not be a solution.

**Question 16 (Bayesian network).** (a) Name the two approximations of the Laplace treatment. (b) One weight, $\alpha=1$, $\beta=4$, output gradients $g_n=1,2,2$ on three training points. Compute $A$, $\gamma$, and the predictive standard deviation at a point with $g=3$. (c) $z_{MAP}=2$, $\sigma_z^2=4$: plain and moderated probability? (d) Does moderation change the decisions at threshold $\frac12$?

> [!CHECKPOINT]
> **Answer 16.** (a) A Gaussian posterior around one mode; an output linear in $\mathbf w$ around it.
>
> (b) $A=1+4(1+4+4)=37$, $\gamma=\frac{36}{37}=0.973$, $\sigma^2=\frac14+\frac9{37}=0.493$, $\sigma=0.702$. The noise alone would be $0.5$.
>
> (c) $\sigma(2)=0.881$; $\kappa=(1+\pi/2)^{-1/2}=0.624$, $\sigma(1.247)=0.777$.
>
> (d) No, $\kappa\gt0$ keeps the sign. It changes decisions with unequal costs or a reject option.

**Question 17 (the clinic).** Diagnose: (a) the first cost of a 10-class network is 2.30 and stays there; all weights were set to zero; (b) the loss falls, but the gradient check gives $r=0.3$ with all shapes correct; (c) training accuracy 100%, test accuracy 52%; (d) the cost becomes `nan` after 200 steps, with the loss computed as `log(1 - A)`; (e) in a 6-layer sigmoid network the last layers learn and the first do not.

> [!CHECKPOINT]
> **Answer 17.** (a) $\ln10=2.30$: a uniform prediction, held by symmetry. Initialize at random.
>
> (b) Wrong gradient. The usual suspects: $\frac1m$ twice or never, missing $g'$, `sum` over the wrong axis, a parameter updated before its use, a missing regularization term.
>
> (c) Memorized, not learned. More data, regularization, or, as in Laboratory A, a model that cannot express the rule.
>
> (d) $A$ was rounded to exactly 1. Compute the loss from the logits.
>
> (e) Vanishing gradients: a factor of at most $\frac14$ per layer. ReLU, scaled initialization, normalization, residual connections: Part 8.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q4, Q8 and Q9 perfect, at least 11 others solid | go to Part 8 |
| Q8 shaky | derive BP1–BP4 from memory on three different days; every later Part uses them |
| Q9 does not pass the check | work through the hand example of P7.4 with your code open, and print every intermediate value |
| Section B weak | reread P2.6 and P2.8 first, then P7.3 |
| Section D weak | redo the smallest network of P7.5 by hand; needed again for second-order optimizers in Part 8 |
| Section E weak | play with the code of P7.6 and P7.7, change one number at a time |
| Section F weak | return to P5.2 for responsibilities and to P2.3 for the evidence |

---

## Where we go next

We asked what happens if the features themselves are learned. The answer: one hidden layer can represent every continuous function, depth makes many of them affordable, and one backward sweep tells every weight in which direction to go. That is a complete theory of *what is possible*.

It is not yet a theory of *what happens*. We saw the cracks ourselves. The gradient that reaches the first layer is a product of many factors, and may arrive as almost nothing. The Hessian of a network with twenty weights already had curvatures from $0.001$ to $10\,000$, and plain gradient descent has only one step size for all of them. A logistic regression with $12\,289$ parameters learned some of its 209 pictures and guessed on new ones. And a four-layer network was no better than a two-layer network, until you know which of your hundred knobs to turn.

**Part 8** is about making it work. How to initialize so that signals neither die nor explode. Momentum, RMSprop, Adam and batch normalization, and what they do to the narrow valley. Weight decay, dropout, augmentation and early stopping: how to have a large network without its bad habits. And Ng's strategy course: how to decide, on Monday morning, what to do next.

You have learned to ask: *in which direction should every weight move?* Now we ask: *how do we actually get there, and what will still be true on new data?*
