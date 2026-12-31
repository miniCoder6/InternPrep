# Part 2 — Linear Models, Generalized Linear Models and Sparsity

*Unified from Bishop (Ch. 3, 4), Murphy (§3.5, §4.2, Ch. 7, 8, §9.3–9.7, §13.1–13.7), Goodfellow–Bengio–Courville (§4.5, §5.1.4, §5.7.1, §7.1.2), Mitchell (§4.4, §6.9–6.10) and Andrew Ng (Course 1 Week 2, Course 2 Week 3).*

---

## Before we begin

Take some numbers that describe a thing. Multiply each by a weight. Add them up. That is the entire hypothesis class of this Part.

It sounds too poor to be interesting. Yet from this one sentence we will build regression, classification, spam filters, credible intervals, gene selection and search-engine ranking. We will also build, without noticing, the single neuron from which all of deep learning is assembled. **How far can a weighted sum take us?** Much further than it deserves, and we will learn exactly where it stops.

> [!INTUITION]
> Every model in this Part is made of the same three pieces, like a sentence with a subject, a verb and an object:
>
> 1. a **score** $a=\mathbf w^\top\boldsymbol\phi(\mathbf x)$, always linear in the weights;
> 2. a **noise story** that says how the target scatters around what the score predicts (Gaussian, Bernoulli, Poisson, Laplace…), which decides the *loss*;
> 3. a **belief about the weights** before seeing data (flat, Gaussian, Laplace, spike-and-slab…), which decides the *regularizer*.
>
> Change piece 2 and you move between regression and classification. Change piece 3 and you move between least squares, ridge and lasso. Once you see this, forty named methods collapse into one small table.

**What I assume.** Part 1: maximum likelihood and MAP (P1.7), the singular value decomposition and matrix derivatives (P1.5), convexity and KKT (P1.6), Gaussian conditioning (P1.7), the exponential family (P1.8), the evidence (P1.9).

**What you should be able to do at the end** (the exit test from the syllabus):

1. Show that the gradient of the logistic loss is $\mathbf X^\top(\boldsymbol\mu-\mathbf y)$ and that its Hessian is positive semidefinite.
2. Explain, geometrically *and* with subgradients, why $\ell_1$ gives exact zeros while $\ell_2$ does not.

### The map of the territory

```mermaid
flowchart TD
    ROOT["<b>Linear score</b><br/>a = wᵀφ(x)"]
    ROOT --> REG["<b>Regression</b><br/>target is a number"]
    ROOT --> CLS["<b>Classification</b><br/>target is a label"]
    ROOT --> GLM["<b>GLMs and beyond</b><br/>counts, ordered grades, rankings<br/>P2.8, P2.10"]

    REG --> RF["<b>Frequentist: a point estimate</b>"]
    REG --> RB["<b>Bayesian: a distribution over w</b>"]
    RF --> R1["Least squares P2.1"]
    RF --> R2["Ridge, Huber P2.2"]
    RF --> R3["Lasso family P2.11"]
    RB --> R4["Posterior, predictive, evidence P2.3"]
    RB --> R5["Spike-and-slab, ARD P2.11"]

    CLS --> CD["<b>Discriminant function</b><br/>only a boundary"]
    CLS --> CG["<b>Generative</b><br/>model p(x given class) and p(class)"]
    CLS --> CP["<b>Discriminative</b><br/>model p(class given x)"]
    CD --> C1["Least squares, Fisher,<br/>perceptron P2.4"]
    CG --> C2["LDA, QDA,<br/>naive Bayes P2.5"]
    CP --> C3["Logistic, softmax P2.6"]
    CP --> C4["Bayesian logistic P2.7"]
    C2 -. "shared covariance gives<br/>the same functional form" .-> C3

    classDef root fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef freq fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef bayes fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef cls fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class ROOT,REG,CLS,GLM root
    class RF,R1,R2,R3,CD,C1 freq
    class RB,R4,R5,C4 bayes
    class CG,CP,C2,C3 cls
```

| Module | Question it answers |
|---|---|
| **P2.1** Least squares and projection | What does "best fit" mean, and how do I compute it safely? |
| **P2.2** Ridge and robust regression | What if the data are too few, or some of them lie? |
| **P2.3** Bayesian linear regression | How sure should I be, and *where* am I unsure? |
| **P2.4** Discriminant functions | Can I just draw a line between two classes? |
| **P2.5** Generative classifiers | Can I classify by describing what each class looks like? |
| **P2.6** Logistic and softmax regression | Can I model the class probability directly? |
| **P2.7** Laplace and Bayesian logistic regression | How do I get honest probabilities from a classifier? |
| **P2.8** Generalized linear models | Why do all these gradients look the same? |
| **P2.9** Online learning; generative versus discriminative | What if data arrive in a stream? Which family should I choose? |
| **P2.10** Many related tasks, mixed models, ranking | What if there are thousands of small problems, or the output is an ordering? |
| **P2.11** Sparse linear models | Which of ten thousand features matter? |

### Notation, and a phrasebook for this Part

| Concept | This guide | Bishop | Murphy | Goodfellow | Mitchell | Ng |
|---|---|---|---|---|---|---|
| target | $y_n$ | $t_n$ | $y_i$ | $y^{(i)}$ | $t_d$ | $y^{(i)}$ |
| prediction | $\hat y_n$; for probabilities $\mu_n$ | $y_n$ | $\hat y_i$, $\mu_i$ | $\hat y$ | $o_d$ | $\hat y=a$ |
| design matrix | $\boldsymbol\Phi$ ($N\times M$, examples in **rows**); $\mathbf X$ when $\boldsymbol\phi(\mathbf x)=\mathbf x$ | $\boldsymbol\Phi$ | $\mathbf X$ | $\mathbf X$ | — | $\mathbf X$ ($n_x\times m$, examples in **columns**) |
| linear score | $a_n=\mathbf w^\top\boldsymbol\phi_n$ | $a_n$ | $\eta_i$ | $\boldsymbol\theta^\top\mathbf x$ | $\vec w\cdot\vec x$ | $z=w^\top x+b$ |
| noise precision | $\beta=1/\sigma^2$ | $\beta$ | $1/\sigma^2$ ($\lambda$ in §7.6.4) | $\beta$ | — | — |
| prior precision | $\alpha=1/\tau^2$ | $\alpha$ | $1/\tau^2$, $\alpha$ | $\alpha$ | — | — |
| regularization strength | $\lambda$ | $\lambda$ | $\lambda$ | $\alpha$ | — | $\lambda$ |
| singular values of the design matrix | $d_j$ | — | $\sigma_j$ | — | — | — |

> [!PITFALL]
> Three collisions to survive. **(1)** Bishop's $y$ is the *prediction* and $t$ the *target*; everybody else uses $y$ for the target. If you read $\sum_n(y_n-t_n)\boldsymbol\phi_n$ in Bishop, it is our $\sum_n(\mu_n-y_n)\boldsymbol\phi_n$. **(2)** $\sigma(\cdot)$ with an argument is the logistic sigmoid; $\sigma^2$ is a variance; and some books also use $\sigma_j$ for singular values, which is why we write $d_j$. **(3)** Ng puts examples in columns, so his $\mathbf X$ is the transpose of ours.

---

## P2.1 — Linear Regression and Geometric Projection

### Step 1 — Intuition

You have $N$ measurements and want a rule. No straight line passes through all of them, because the world is noisy. So you must *forgive* some error. The question is how to divide the forgiveness.

Least squares says: make the sum of the squared misses as small as possible. Three different people arrive at this rule for three different reasons.

- The **engineer** says: squares are easy to differentiate.
- The **statistician** says: if the noise is Gaussian, this is the maximum likelihood estimate.
- The **geometer** says: drop a perpendicular from the data onto the set of things the model can say.

All three are right, and the third is the one you will remember in ten years.

**"Linear" means linear in $\mathbf w$, not in $\mathbf x$.** We may first pass the input through any fixed functions $\phi_0,\dots,\phi_{M-1}$, called **basis functions**, with $\phi_0(\mathbf x)=1$ playing the role of the intercept:

$$
f(\mathbf x,\mathbf w)=\sum_{j=0}^{M-1}w_j\phi_j(\mathbf x)=\mathbf w^\top\boldsymbol\phi(\mathbf x)
$$

| Basis | $\phi_j(x)$ | Reach | Comment |
|---|---|---|---|
| Polynomial | $x^j$ | **global** | a change in one region disturbs the fit everywhere |
| Gaussian | $\exp\!\left(-\frac{(x-m_j)^2}{2s^2}\right)$ | local | $m_j$ places the bump, $s$ sets its width; no probabilistic meaning, so no normalizer |
| Sigmoidal | $\sigma\!\left(\frac{x-m_j}{s}\right)$ | half-global | a soft step; $\tanh(a)=2\sigma(2a)-1$ gives an equivalent family |
| Spline | piecewise polynomial | local | fixes the main vice of polynomials |
| Fourier | $\sin,\cos$ of fixed frequency | global in space, sharp in frequency | signals |
| Wavelet | localized oscillation | local in both | images, time series |

### Step 2 — Visual mental model

Forget the scatter plot for a moment. Imagine a room with $N$ axes, **one per example**. The whole target vector $\mathbf y\in\mathbb R^N$ is *one point* in this room. Each basis function, evaluated on all the examples, is one arrow in the room: a *column* $\boldsymbol\varphi_j$ of the design matrix

$$
\boldsymbol\Phi=\begin{pmatrix}\phi_0(\mathbf x_1)&\cdots&\phi_{M-1}(\mathbf x_1)\\\vdots&&\vdots\\\phi_0(\mathbf x_N)&\cdots&\phi_{M-1}(\mathbf x_N)\end{pmatrix}
$$

The predictions $\boldsymbol\Phi\mathbf w$ are combinations of these arrows, so they can only live on the flat sheet that the arrows span. The point $\mathbf y$ floats above the sheet. The best fit is its **shadow at noon**: the foot of the perpendicular.

```
              y  •
                 |\
                 | \   residual  r = y − ŷ
                 |  \  (perpendicular to every column of Φ)
        _________|___\____________
       /       ŷ •               /
      /       ↗    ↘            /    the column space of Φ:
     /     φ₀       φ₁         /     everything the model can say
    /_________________________/
```

> [!TEACHER NOTE]
> There are two pictures of regression, and students mix them. In the **scatter plot**, axes are *features* and there are $N$ points; the errors are *vertical* and are not perpendicular to the line. In the **projection picture**, axes are *examples* and there is one point $\mathbf y$; here the residual *is* perpendicular to the sheet. Always ask which room you are in.

### Step 3 — Full development

#### Least squares is Gaussian maximum likelihood

Assume $y_n=\mathbf w^\top\boldsymbol\phi_n+\varepsilon_n$ with $\varepsilon_n\sim\mathcal N(0,\beta^{-1})$, independent. Then

$$
\ln p(\mathbf y\mid\mathbf w,\beta)=\sum_{n=1}^N\ln\mathcal N(y_n\mid\mathbf w^\top\boldsymbol\phi_n,\beta^{-1})
=\frac N2\ln\beta-\frac N2\ln2\pi-\beta E_D(\mathbf w),
\qquad E_D(\mathbf w)=\frac12\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2
$$

The weights appear only in $E_D$. So *maximizing the likelihood over $\mathbf w$ is minimizing the squared error*, whatever $\beta$ is.

#### The normal equations

Expand, then differentiate (P1.5):

$$
E_D=\tfrac12\mathbf w^\top\boldsymbol\Phi^\top\boldsymbol\Phi\mathbf w-\mathbf w^\top\boldsymbol\Phi^\top\mathbf y+\tfrac12\mathbf y^\top\mathbf y,\qquad
\nabla E_D=\boldsymbol\Phi^\top\boldsymbol\Phi\mathbf w-\boldsymbol\Phi^\top\mathbf y=\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)
$$

Setting the gradient to zero gives the **normal equations** and, if the columns of $\boldsymbol\Phi$ are independent, their solution:

$$
\boxed{\;\boldsymbol\Phi^\top\boldsymbol\Phi\,\hat{\mathbf w}=\boldsymbol\Phi^\top\mathbf y,\qquad \hat{\mathbf w}=(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\mathbf y=\boldsymbol\Phi^{\dagger}\mathbf y\;}
$$

The Hessian is $\boldsymbol\Phi^\top\boldsymbol\Phi$, and $\mathbf u^\top\boldsymbol\Phi^\top\boldsymbol\Phi\mathbf u=\lVert\boldsymbol\Phi\mathbf u\rVert^2\ge0$. So $E_D$ is a convex bowl and any stationary point is a global minimum. The minimum is *unique* exactly when $\boldsymbol\Phi\mathbf u=\mathbf 0$ only for $\mathbf u=\mathbf 0$, that is, when $\boldsymbol\Phi$ has full column rank. Because $E_D$ is quadratic, Newton's method reaches the minimum in a single step from anywhere, a fact we will exploit in P2.6.

#### The geometry: an orthogonal projection

Read the normal equations again, without inverting anything: $\boldsymbol\Phi^\top(\mathbf y-\boldsymbol\Phi\hat{\mathbf w})=\mathbf 0$. Row $j$ says $\boldsymbol\varphi_j^\top\mathbf r=0$. *The residual is perpendicular to every column.* That is the perpendicular of our picture, and it is why the equations are called "normal". The prediction is

$$
\hat{\mathbf y}=\boldsymbol\Phi\hat{\mathbf w}=\mathbf H\mathbf y,\qquad \mathbf H=\boldsymbol\Phi(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top
$$

$\mathbf H$ is the **hat matrix**: it puts the hat on $\mathbf y$.

> [!MATH]
> **$\mathbf H$ is an orthogonal projector.** Three facts, each one line.
>
> - *Idempotent:* $\mathbf H^2=\boldsymbol\Phi(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\boldsymbol\Phi(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top=\mathbf H$. The shadow of a shadow is itself.
> - *Symmetric:* $\mathbf H^\top=\mathbf H$. So the projection is perpendicular, not slanted.
> - *Trace equals $M$:* $\operatorname{tr}\mathbf H=\operatorname{tr}\big((\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\boldsymbol\Phi\big)=\operatorname{tr}\mathbf I_M=M$. The trace counts the parameters. Keep this: in P2.2 it becomes the *effective* number of parameters.
>
> **It really is the closest point.** For any $\mathbf w$, write $\mathbf y-\boldsymbol\Phi\mathbf w=\mathbf r+\boldsymbol\Phi(\hat{\mathbf w}-\mathbf w)$. The two parts are orthogonal, so by Pythagoras $\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2=\lVert\mathbf r\rVert^2+\lVert\boldsymbol\Phi(\hat{\mathbf w}-\mathbf w)\rVert^2\ge\lVert\mathbf r\rVert^2$. No calculus was needed.

#### Worked example, by hand

Data: $x=(0,1,2)$ and $y=(1,2,4)$. Fit $\hat y=w_0+w_1x$.

$$
\boldsymbol\Phi=\begin{pmatrix}1&0\\1&1\\1&2\end{pmatrix},\quad
\boldsymbol\Phi^\top\boldsymbol\Phi=\begin{pmatrix}3&3\\3&5\end{pmatrix},\quad
\boldsymbol\Phi^\top\mathbf y=\begin{pmatrix}7\\10\end{pmatrix}
\;\Rightarrow\;\hat{\mathbf w}=\begin{pmatrix}5/6\\3/2\end{pmatrix}
$$

Predictions $\hat{\mathbf y}=(0.833,2.333,3.833)$ and residual $\mathbf r=(\frac16,-\frac13,\frac16)$. Check the perpendicularity: $\mathbf 1^\top\mathbf r=0$ ✓ and $\mathbf x^\top\mathbf r=-\frac13+\frac26=0$ ✓. The hat matrix is

$$
\mathbf H=\frac16\begin{pmatrix}5&2&-1\\2&2&2\\-1&2&5\end{pmatrix},\qquad\operatorname{tr}\mathbf H=2=M
$$

Its diagonal is the **leverage** of each point. The end points ($\frac56$) pull the line much harder than the middle one ($\frac13$). We will use this data set again in P2.3 and P2.9.

#### The intercept, and why we centre

Setting $\partial E_D/\partial w_0=0$ alone gives

$$
\hat w_0=\bar y-\sum_{j\ge1}\hat w_j\bar\phi_j
$$

The intercept only repairs the difference between averages. So we may centre every column and the target, fit without an intercept, and restore $\hat w_0$ at the end. For a single input this gives the formulas of every first statistics course: $\hat w_1=\frac{\sum_n(x_n-\bar x)(y_n-\bar y)}{\sum_n(x_n-\bar x)^2}$, which is $\operatorname{cov}(x,y)/\operatorname{var}(x)$.

#### The noise level

Maximizing over $\beta$ gives $\frac1{\hat\beta}=\hat\sigma^2_{ML}=\frac1N\lVert\mathbf r\rVert^2$. This is biased *downwards*, because the fit has already absorbed some noise. Precisely: $\mathbf r=(\mathbf I-\mathbf H)\mathbf y=(\mathbf I-\mathbf H)\boldsymbol\varepsilon$, so

$$
\mathbb E\lVert\mathbf r\rVert^2=\sigma^2\operatorname{tr}(\mathbf I-\mathbf H)=\sigma^2(N-M)
\quad\Longrightarrow\quad \hat\sigma^2=\frac{\lVert\mathbf r\rVert^2}{N-M}\text{ is unbiased}
$$

In our example $\lVert\mathbf r\rVert^2=\frac16$: the ML estimate is $0.056$ and the unbiased one is $0.167$, three times larger. With $N$ close to $M$ the difference is dramatic. Likewise $\operatorname{cov}[\hat{\mathbf w}]=\sigma^2(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}$: directions in which the features barely vary are directions in which the weights are barely known.

#### Several outputs at once

With $K$ targets per example, stack them in $\mathbf Y$ ($N\times K$). If the noise is Gaussian, $\hat{\mathbf W}=\boldsymbol\Phi^\dagger\mathbf Y$. The problem **decouples**: column $k$ of $\hat{\mathbf W}$ is the ordinary regression of target $k$. One factorization of $\boldsymbol\Phi$ serves all outputs. (Bishop shows this for isotropic noise; it holds for any shared noise covariance, because the pseudoinverse does not involve it.)

#### Solving it safely: normal equations, QR, SVD

The formula $(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\mathbf y$ is for thinking, not for computing. Forming $\boldsymbol\Phi^\top\boldsymbol\Phi$ **squares the condition number**, and half of your digits can disappear.

**QR.** Factor $\boldsymbol\Phi=\mathbf Q\mathbf R$ with $\mathbf Q^\top\mathbf Q=\mathbf I_M$ and $\mathbf R$ upper triangular. The normal equations become $\mathbf R^\top\mathbf R\mathbf w=\mathbf R^\top\mathbf Q^\top\mathbf y$, and cancelling the invertible $\mathbf R^\top$,

$$
\mathbf R\hat{\mathbf w}=\mathbf Q^\top\mathbf y
$$

which back-substitution solves from the bottom row upwards. No square, no inverse.

**SVD.** Factor $\boldsymbol\Phi=\mathbf U\mathbf D\mathbf V^\top$ (P1.5). Then

$$
\hat{\mathbf w}=\mathbf V\mathbf D^{+}\mathbf U^\top\mathbf y=\sum_{d_j>0}\frac{\mathbf u_j^\top\mathbf y}{d_j}\,\mathbf v_j
$$

This works even when $\boldsymbol\Phi$ is rank-deficient; among all the minimizers it returns the one of smallest norm. It also shows the disease: a tiny $d_j$ in the denominator makes a huge weight. P2.2 is the cure.

> [!PITFALL]
> **A matrix that breaks the textbook formula.** Take
>
> $$\boldsymbol\Phi=\begin{pmatrix}1&1\\\epsilon&0\\0&\epsilon\end{pmatrix},\quad\epsilon=10^{-8},\quad\mathbf y=\boldsymbol\Phi\begin{pmatrix}1\\1\end{pmatrix}.$$
>
> The exact answer is $(1,1)$ and $\operatorname{cond}(\boldsymbol\Phi)\approx1.4\times10^8$. But $\boldsymbol\Phi^\top\boldsymbol\Phi$ has diagonal $1+10^{-16}$, which double precision rounds to exactly $1$. The matrix becomes $\begin{pmatrix}1&1\\1&1\end{pmatrix}$ and NumPy's solver reports "Singular matrix". QR and SVD both return $(1,1)$.

| Method | Cost ($N\ge M$) | Stability | Use when |
|---|---|---|---|
| Normal equations + Cholesky | $\approx NM^2+\frac13M^3$ | depends on $\operatorname{cond}^2$ | well-conditioned, or regularized; very large $N$ (sums can be streamed) |
| QR | $\approx2NM^2$ | depends mainly on $\operatorname{cond}$ | the default |
| SVD | a few times QR | best; reveals the rank | near-collinear or rank-deficient |
| Gradient / stochastic gradient | $O(NM)$ per pass | slow if ill-conditioned | huge $N$ and $M$ (P2.9) |

**Gradient descent with a leash.** Goodfellow §4.5 uses this same problem to show numerical optimization at work. Descent is $\mathbf w\leftarrow\mathbf w-\eta\,\boldsymbol\Phi^\top(\boldsymbol\Phi\mathbf w-\mathbf y)$. Now add the constraint $\mathbf w^\top\mathbf w\le1$. The Lagrangian is $\frac12\lVert\boldsymbol\Phi\mathbf w-\mathbf y\rVert^2+\nu(\mathbf w^\top\mathbf w-1)$ with $\nu\ge0$, and stationarity gives

$$
\mathbf w=(\boldsymbol\Phi^\top\boldsymbol\Phi+2\nu\mathbf I)^{-1}\boldsymbol\Phi^\top\mathbf y
$$

If the pseudoinverse solution already satisfies the constraint, $\nu=0$. Otherwise we raise $\nu$ until $\lVert\mathbf w\rVert=1$. Look at the formula: *a limit on the size of the weights is ridge regression.* That is the next module.

### Step 4 — Algorithmic recipe

1. Choose the basis. Start with the raw features plus a constant.
2. Standardize the columns (needed as soon as you regularize; harmless before).
3. Solve with QR or SVD. Never write `inv`.
4. Look at the residuals: against $\hat y$, against each feature, and as a quantile plot. Structure in the residuals is a missing basis function.
5. Estimate the noise with $N-M$ in the denominator, and report errors on held-out data.

```python
import numpy as np

x = np.array([0., 1., 2.]); y = np.array([1., 2., 4.])
Phi = np.column_stack([np.ones_like(x), x])        # design matrix, examples in rows

Q, R = np.linalg.qr(Phi)                           # stable route
w_qr = np.linalg.solve(R, Q.T @ y)
w_svd, *_ = np.linalg.lstsq(Phi, y, rcond=None)    # SVD; also handles rank deficiency
assert np.allclose(w_qr, [5/6, 1.5]) and np.allclose(w_qr, w_svd)

r = y - Phi @ w_qr
assert np.allclose(Phi.T @ r, 0)                   # the residual is orthogonal to the columns
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Bishop | §3.1 | the basis-function view, the projection picture, the role of the bias |
| Murphy | §7.1–7.3, §7.5.2 | MLE derivation, hat matrix, QR for stable solutions |
| Goodfellow | §4.5, §5.1.4 | least squares as a first optimization problem; task–performance–experience view |
| Mitchell | §4.4.3 | the same loss, reached by gradient descent on one linear unit |
| Ng | C1 W2 | a neuron without its activation function |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Extrapolating.** The fit is only supported where the data are. High-degree polynomials explode just outside the range.
> - **Interpreting weights as causes.** $\hat w_j$ is the effect of $x_j$ *with the other included features held fixed*. Add or drop a correlated feature and it may change sign.
> - **More features always reduce the training error.** Adding a column enlarges the sheet, so the shadow can only get closer. This is geometry and not learning.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Why is $\mathbf r\perp\mathbf 1$ whenever an intercept is included? What does it say about the average residual?
> 2. If $M=N$ and $\boldsymbol\Phi$ is invertible, what is $\mathbf H$? What is the training error?
>
> **Answers.** (1) $\mathbf 1$ is a column of $\boldsymbol\Phi$, so $\sum_nr_n=0$: the residuals average to zero *by construction*, which therefore proves nothing about the model. (2) $\mathbf H=\mathbf I$ and the error is zero: the sheet fills the room, and the model memorizes.

---

## P2.2 — Ridge and Robust Regression

### Step 1 — Intuition

Least squares has two weaknesses, and they come from opposite sides.

**It trusts itself too much.** Murphy fits a polynomial of degree 14 to 21 noisy points. The fitted coefficients are numbers like $6.6,\,-36.9,\,\dots,\,8524.5,\,-12640.1,\dots$: giants of opposite sign that cancel each other almost perfectly to thread the curve through the noise. Move one point a little and the giants rearrange completely. The remedy is to *charge rent on large weights*. That is **ridge regression**.

**It trusts the data too much.** A miss of 10 costs a hundred times more than a miss of 1. So a single typing error in the data can drag the entire line. The remedy is a loss that *stops caring more and more*. That is **robust regression**.

In the language of our three pieces: ridge changes the *belief about the weights*; robustness changes the *noise story*.

| Likelihood $p(y\mid\mathbf x,\mathbf w)$ | Prior $p(\mathbf w)$ | MAP estimate is called |
|---|---|---|
| Gaussian | flat | least squares |
| Gaussian | Gaussian | **ridge** |
| Gaussian | Laplace | lasso (P2.11) |
| Laplace | flat | robust ($\ell_1$) regression |
| Student-$t$ | flat | robust regression |

### Step 2 — Visual mental model

*Ridge.* The squared error is an elliptical valley in weight space. Across the valley the walls are steep: the data have an opinion. Along the valley the floor is nearly flat: the data hardly care. Ridge adds a round bowl centred at the origin. The minimum slides toward the origin, **mostly along the flat floor**, because there it costs almost nothing.

*Robustness.* Attach each point to the line with a spring. A Gaussian spring pulls in proportion to the distance, without limit. A Laplace "spring" pulls with constant force. A Student-$t$ spring *gives up* when stretched too far. The next table is the whole story of robust statistics:

| Loss $\rho(r)$ | Pull $\psi(r)=\rho'(r)$ | Weight $\psi(r)/r$ | A distant outlier… |
|---|---|---|---|
| $\frac12r^2$ (Gaussian) | $r$ | $1$ | dominates |
| $\lvert r\rvert$ (Laplace) | $\operatorname{sign}(r)$ | $1/\lvert r\rvert$ | gets one vote like everybody else |
| Huber | $r$, clipped to $\pm\delta$ | $\min(1,\delta/\lvert r\rvert)$ | gets a bounded pull |
| $\frac{\nu+1}2\ln\!\left(1+\frac{r^2}{\nu\sigma^2}\right)$ (Student) | $\frac{(\nu+1)r}{\nu\sigma^2+r^2}$ | $\frac{\nu+1}{\nu\sigma^2+r^2}$ | is gradually ignored |

### Step 3 — Full development

#### Ridge as a Gaussian prior

Take $y_n\mid\mathbf w\sim\mathcal N(\mathbf w^\top\boldsymbol\phi_n,\sigma^2)$ and $w_j\sim\mathcal N(0,\tau^2)$. The negative log posterior is

$$
-\ln p(\mathbf w\mid\mathbf y)=\frac1{2\sigma^2}\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+\frac1{2\tau^2}\lVert\mathbf w\rVert^2+\text{const}
$$

Multiply by $\sigma^2$ and set $\lambda=\sigma^2/\tau^2=\alpha/\beta$:

$$
J(\mathbf w)=\tfrac12\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+\tfrac\lambda2\lVert\mathbf w\rVert^2,\qquad
\boxed{\;\hat{\mathbf w}_{\text{ridge}}=(\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I)^{-1}\boldsymbol\Phi^\top\mathbf y\;}
$$

Interpretation of $\lambda$: *noise variance divided by prior variance*. Noisy data or a strong belief in small weights both increase it. Since $\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I$ has eigenvalues $d_j^2+\lambda\ge\lambda>0$, the solution exists and is unique even if $M>N$. A statistical repair has turned out to be a numerical repair too.

> [!PITFALL]
> **The factor of $N$.** Murphy's Eq. 7.32 *averages* the squared error, $\frac1N\sum_n(\cdot)^2+\lambda\lVert\mathbf w\rVert^2$, but his Eq. 7.33 is the solution for the *sum*. For the averaged loss the solution is $(\boldsymbol\Phi^\top\boldsymbol\Phi+N\lambda\mathbf I)^{-1}\boldsymbol\Phi^\top\mathbf y$. Software libraries differ in the same way, so a $\lambda$ copied from one to another can be wrong by a factor of $N$ or $2N$.

<!-- -->

> [!PITFALL]
> **Do not penalize the intercept.** The intercept sets the height of the function and not its complexity. If you penalize it, adding 1000 to all targets changes the shape of the fit. Centre $\mathbf y$ and the columns, fit, then restore $\hat w_0=\bar y-\hat{\mathbf w}^\top\bar{\boldsymbol\phi}$.

#### Shrinkage, direction by direction

Insert the SVD $\boldsymbol\Phi=\mathbf U\mathbf D\mathbf V^\top$. Because $\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I=\mathbf V(\mathbf D^2+\lambda\mathbf I)\mathbf V^\top$ on the row space,

$$
\hat{\mathbf w}_{\text{ridge}}=\mathbf V(\mathbf D^2+\lambda\mathbf I)^{-1}\mathbf D\mathbf U^\top\mathbf y,\qquad
\boxed{\;\hat{\mathbf y}_{\text{ridge}}=\sum_j\mathbf u_j\,\frac{d_j^2}{d_j^2+\lambda}\,\mathbf u_j^\top\mathbf y\;}
$$

(In books that write $\sigma_j$ for singular values the factor reads $\frac{\sigma_j^2}{\sigma_j^2+\lambda}$.) Compare with least squares, $\hat{\mathbf y}=\sum_j\mathbf u_j\mathbf u_j^\top\mathbf y$: same directions, but now each has a volume knob between 0 and 1.

**Effective degrees of freedom.** For a linear smoother $\hat{\mathbf y}=\mathbf S\mathbf y$ we count parameters by $\operatorname{tr}\mathbf S$, as the hat matrix taught us:

$$
\operatorname{df}(\lambda)=\sum_j\frac{d_j^2}{d_j^2+\lambda},\qquad \operatorname{df}(0)=M,\quad\operatorname{df}(\infty)=0
$$

*Worked numbers.* Singular values $10,1,0.1$ and $\lambda=1$: the factors are $\frac{100}{101}=0.990$, $\frac12$ and $\frac{0.01}{1.01}=0.0099$. So $\operatorname{df}=1.50$. The model *has* three weights but *uses* one and a half.

#### Ridge meets PCA

With centred columns, $\frac1N\boldsymbol\Phi^\top\boldsymbol\Phi$ is the empirical covariance, so $\mathbf v_j$ are the principal directions and $d_j^2/N$ the variance along them. A small $d_j$ is a direction in which the inputs hardly vary. The posterior covariance of $\mathbf w$ under a flat prior is $\sigma^2(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}$, with variance $\sigma^2/d_j^2$ along $\mathbf v_j$: *little variation in the input means great ignorance about the weight*. Ridge shrinks exactly there.

| | keeps direction $j$ with factor | style |
|---|---|---|
| Least squares | $1$ | believes everything |
| Principal components regression | $1$ if $j\le K$, else $0$ | a hard cut |
| Ridge | $\frac{d_j^2}{d_j^2+\lambda}$ | a soft fade; usually predicts better |

#### A small disaster, repaired

Two almost identical features, and true weights $(1,1)$:

$$
\mathbf X=\begin{pmatrix}1&1.01\\2&1.99\\3&3.01\\4&3.99\end{pmatrix},\qquad d_1=7.74,\;d_2=0.0139
$$

Without noise, least squares finds $(1,1)$. Now add a noise of only $\pm0.05$ to the targets:

| | $\hat w_1$ | $\hat w_2$ |
|---|---|---|
| Least squares | $-4.00$ | $6.00$ |
| Ridge, $\lambda=0.1$ | $0.987$ | $1.006$ |

The *sum* of the weights is well determined (both give about 2), the *difference* is not. Least squares divided the noise by $0.0139$; ridge refused to.

#### Computing ridge: the virtual-data trick

Ridge is ordinary least squares on data augmented with $M$ **pretend observations** that say "I measured $w_j$ and got 0":

$$
\tilde{\boldsymbol\Phi}=\begin{pmatrix}\boldsymbol\Phi\\\sqrt\lambda\,\mathbf I_M\end{pmatrix},\quad\tilde{\mathbf y}=\begin{pmatrix}\mathbf y\\\mathbf 0\end{pmatrix}
\quad\Longrightarrow\quad\lVert\tilde{\mathbf y}-\tilde{\boldsymbol\Phi}\mathbf w\rVert^2=\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+\lambda\lVert\mathbf w\rVert^2
$$

So factor $\tilde{\boldsymbol\Phi}=\mathbf Q\mathbf R$ and solve $\mathbf R\hat{\mathbf w}=\mathbf Q^\top\tilde{\mathbf y}$. A general prior $\mathcal N(\mathbf 0,\boldsymbol\Lambda^{-1})$ works the same way, with a square root of $\sigma^2\boldsymbol\Lambda$ in place of $\sqrt\lambda\,\mathbf I$. A prior is nothing mystical: *it is data you did not have to collect.*

**When $M\gg N$**, work in the $N$-dimensional space in which the data live. With $\mathbf Z=\mathbf U\mathbf D$ ($N\times N$) we have $\boldsymbol\Phi=\mathbf Z\mathbf V^\top$ and

$$
\hat{\mathbf w}=\mathbf V(\mathbf Z^\top\mathbf Z+\lambda\mathbf I_N)^{-1}\mathbf Z^\top\mathbf y
$$

at cost $O(MN^2)$ instead of $O(M^3)$. It works because a spherical prior does not notice a rotation. The same idea, written as $\hat{\mathbf w}=\boldsymbol\Phi^\top(\boldsymbol\Phi\boldsymbol\Phi^\top+\lambda\mathbf I_N)^{-1}\mathbf y$, uses only inner products between examples. That is the door to kernels (Part 3).

#### Robust regression

**Laplace noise.** $p(y\mid\mathbf x,\mathbf w)\propto\exp(-\frac1b\lvert y-\mathbf w^\top\mathbf x\rvert)$ gives the loss $\sum_n\lvert r_n\rvert$. Its kink cannot be differentiated, but it can be turned into a **linear program**. Split every residual into two nonnegative parts, $r_n=r_n^+-r_n^-$:

$$
\min_{\mathbf w,\mathbf r^+,\mathbf r^-}\sum_n(r_n^++r_n^-)\quad\text{subject to}\quad\mathbf w^\top\mathbf x_n+r_n^+-r_n^-=y_n,\;\;r_n^\pm\ge0
$$

At the optimum at least one part of each pair is zero, so $r_n^++r_n^-=\lvert r_n\rvert$. (Mind the signs: the printed equation in Murphy has them interchanged; see the corrections table.)

**Huber loss.** Quadratic near zero, linear far away:

$$
L_H(r,\delta)=\begin{cases}\frac12r^2&\lvert r\rvert\le\delta\\\delta\lvert r\rvert-\frac12\delta^2&\lvert r\rvert>\delta\end{cases}
$$

Both the value and the slope match at $\pm\delta$ (value $\frac12\delta^2$, slope $\pm\delta$). So the loss is smooth and convex, and ordinary gradient methods apply.

**Student-$t$ noise.** Heavy tails, $\nu$ degrees of freedom; small $\nu$ is very forgiving, $\nu\to\infty$ is Gaussian. The log likelihood is not concave, so there may be local optima.

> [!MATH]
> **One algorithm for all of them: iteratively reweighted least squares.** Stationarity of $\sum_n\rho(r_n)$ is $\sum_n\psi(r_n)\boldsymbol\phi_n=\mathbf 0$. Write $\psi(r_n)=\omega_nr_n$ with $\omega_n=\psi(r_n)/r_n$. Then
>
> $$\sum_n\omega_n(y_n-\mathbf w^\top\boldsymbol\phi_n)\boldsymbol\phi_n=\mathbf 0\;\Longrightarrow\;\mathbf w=(\boldsymbol\Phi^\top\boldsymbol\Omega\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\boldsymbol\Omega\mathbf y,\quad\boldsymbol\Omega=\operatorname{diag}(\omega_n).$$
>
> The weights depend on $\mathbf w$, so alternate: compute residuals, compute weights, solve, repeat. For the Student-$t$ this is exactly the EM algorithm (Part 5), and $\omega_n$ is the expected precision of point $n$: the model decides how much to trust each observation.

*Worked example: the "average" of $1,2,3,4,100$.* Least squares gives the mean, $22$, which resembles none of the data. The $\ell_1$ loss gives the median, $3$. Huber with $\delta=1$ gives $3$. Student-$t$ with $\nu=3$, $\sigma=1$ gives $2.52$, and the final weight of the point 100 is $0.0004$: it has been dismissed. (It is close to $2.5$, the mean of the four sensible points.)

### Step 4 — Algorithmic recipe

1. Centre $\mathbf y$; standardize the columns of $\boldsymbol\Phi$; keep the means and scales for test time.
2. Compute one SVD. Then every value of $\lambda$ costs only $O(NM)$, so scan a logarithmic grid.
3. Choose $\lambda$ by cross-validation. For linear smoothers leave-one-out needs no refitting: the left-out residual is $r_n/(1-S_{nn})$.
4. Plot the residuals. If a few are enormous, switch to Huber, and *look at those points*: an outlier is sometimes the discovery.

### Step 5 — Cross-book synthesis

| Source | Name | Angle |
|---|---|---|
| Bishop §3.1.4 | regularized least squares, weight decay | the constraint picture; $\lambda=\alpha/\beta$ |
| Murphy §7.4–7.5 | ridge, robust regression | table of likelihood × prior; numerics; PCA; big data as a regularizer |
| Goodfellow §4.5, §7.1.1 | norm constraint; $L^2$ parameter penalty | the penalty is a Lagrange multiplier; $\lambda\mathbf I$ makes the inputs look as if they had more variance |
| Ng C2 W1 | Frobenius norm, weight decay | the factor $(1-\eta\lambda/m)$ in the update (Part 8) |

> [!TEACHER NOTE]
> **More data is also a regularizer.** In $J=\frac12\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+\frac\lambda2\lVert\mathbf w\rVert^2$ the first term grows with $N$ and the second does not, so the prior fades by itself. The test error falls to a plateau made of two parts: the *noise floor*, which nobody can beat, and the *structural error* of a model that is too simple. More data removes neither. On the other hand, even "big data" becomes small as soon as you personalize: billions of queries, but only forty from you. We return to this in P2.10.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Forgetting to standardize. Measure a length in millimetres instead of metres, and its weight becomes 1000 times smaller and practically free of penalty.
> - Expecting ridge to select features. It shrinks everything and zeroes nothing (P2.11).
> - Believing that robust losses protect against outliers in the **inputs**. They protect against bad *targets*. A point with extreme $\mathbf x$ has high leverage and can still drag an $\ell_1$ or Huber fit.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Show that $\lVert\hat{\mathbf w}(\lambda)\rVert$ decreases in $\lambda$.
> 2. Which of $\nu=2$ and $\nu=100$ would you choose for sensor data with occasional glitches?
>
> **Answers.** (1) $\lVert\hat{\mathbf w}\rVert^2=\sum_j\frac{d_j^2(\mathbf u_j^\top\mathbf y)^2}{(d_j^2+\lambda)^2}$, and each term decreases in $\lambda$. (2) $\nu=2$: heavy tails expect glitches. $\nu=100$ is practically Gaussian.

---

## P2.3 — Bayesian Linear Regression

### Step 1 — Intuition

Ridge gave us *one* best weight vector. Suppose I now ask for a prediction far away from all the data. Ridge will answer with exactly the same confidence as in the middle of the data. That is not honest.

The Bayesian does not choose a line. The Bayesian keeps **all the lines**, each with a degree of belief, and lets them vote. Where the data are, all plausible lines agree, and the prediction is sharp. Far away they fan out, and the prediction says "I do not know". You get error bars for free, and they are wide *in the right places*.

There is a second gift. Because the Bayesian averages over the weights instead of maximizing, more complex models are not automatically better on the training data. So the strength of the regularizer can be learned **from the training data alone**, without a validation set.

### Step 2 — Visual mental model

![Sequential Bayesian Linear Regression and Predictive Uncertainty](figures/fig06_bayesian_linear_regression.png)

Read the figure from left to right.

- **After one point**, the lines (thin purple) must pass near it but may tilt freely. The band is narrow near the point and opens like a fan elsewhere.
- **After three points**, both the height and the tilt are constrained. The posterior mean (blue) still leans toward the prior and is flatter than the truth (green, dashed).
- **After twenty points**, the lines nearly coincide. The band is now almost parallel: what remains is the noise in the observations themselves, which no amount of data can remove.

> [!KEY]
> **Two kinds of uncertainty.** *Aleatoric* uncertainty is noise in the world: it stays. *Epistemic* uncertainty is ignorance of the weights: data removes it. Bayesian regression keeps them apart, and only the second depends on $\mathbf x$.

### Step 3 — Full development

#### The posterior over the weights

Prior $p(\mathbf w)=\mathcal N(\mathbf m_0,\mathbf S_0)$, likelihood $p(\mathbf y\mid\mathbf w)=\mathcal N(\boldsymbol\Phi\mathbf w,\beta^{-1}\mathbf I)$. Both are exponentials of quadratics in $\mathbf w$, so the posterior is Gaussian and we only have to match terms:

$$
-2\ln p(\mathbf w\mid\mathbf y)=\beta\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+(\mathbf w-\mathbf m_0)^\top\mathbf S_0^{-1}(\mathbf w-\mathbf m_0)+c
$$
$$
=\mathbf w^\top\underbrace{(\mathbf S_0^{-1}+\beta\boldsymbol\Phi^\top\boldsymbol\Phi)}_{\mathbf S_N^{-1}}\mathbf w-2\mathbf w^\top\underbrace{(\mathbf S_0^{-1}\mathbf m_0+\beta\boldsymbol\Phi^\top\mathbf y)}_{\mathbf S_N^{-1}\mathbf m_N}+c'
$$

A Gaussian $\mathcal N(\mathbf m_N,\mathbf S_N)$ has exactly this form, so

$$
\boxed{\;\mathbf S_N^{-1}=\mathbf S_0^{-1}+\beta\boldsymbol\Phi^\top\boldsymbol\Phi,\qquad\mathbf m_N=\mathbf S_N\big(\mathbf S_0^{-1}\mathbf m_0+\beta\boldsymbol\Phi^\top\mathbf y\big)\;}
$$

In words: *precisions add; the mean is a precision-weighted compromise between the prior and the data.* Checks:

- With $\mathbf m_0=\mathbf 0$ and $\mathbf S_0=\alpha^{-1}\mathbf I$: $\mathbf S_N^{-1}=\alpha\mathbf I+\beta\boldsymbol\Phi^\top\boldsymbol\Phi$ and $\mathbf m_N=\beta\mathbf S_N\boldsymbol\Phi^\top\mathbf y$. This is ridge with $\lambda=\alpha/\beta$. For a Gaussian the mean is the mode, so ridge is the *centre* of the Bayesian answer.
- $\alpha\to0$: least squares. $N=0$: the prior.
- **Sequential learning.** $\boldsymbol\Phi^\top\boldsymbol\Phi=\sum_n\boldsymbol\phi_n\boldsymbol\phi_n^\top$ is a sum over examples. So today's posterior is tomorrow's prior, and the order does not matter.

#### The predictive distribution

For a new input with features $\boldsymbol\phi_*$, $y_*=\mathbf w^\top\boldsymbol\phi_*+\varepsilon_*$. This is the sum of two independent Gaussian variables: $\mathbf w^\top\boldsymbol\phi_*\sim\mathcal N(\mathbf m_N^\top\boldsymbol\phi_*,\;\boldsymbol\phi_*^\top\mathbf S_N\boldsymbol\phi_*)$ and $\varepsilon_*\sim\mathcal N(0,\beta^{-1})$. Therefore, with no integral to compute,

$$
\boxed{\;p(y_*\mid\mathbf x_*,\mathcal D)=\mathcal N\big(\mathbf m_N^\top\boldsymbol\phi_*,\;\sigma_N^2(\mathbf x_*)\big),\qquad\sigma_N^2(\mathbf x_*)=\underbrace{\frac1\beta}_{\text{aleatoric}}+\underbrace{\boldsymbol\phi_*^\top\mathbf S_N\boldsymbol\phi_*}_{\text{epistemic}}\;}
$$

> [!MATH]
> **More data never increases the uncertainty.** Adding an example $\boldsymbol\phi$ changes the precision by $\beta\boldsymbol\phi\boldsymbol\phi^\top$. By the Sherman–Morrison formula,
>
> $$\boldsymbol\phi_*^\top\mathbf S_{N+1}\boldsymbol\phi_*=\boldsymbol\phi_*^\top\mathbf S_N\boldsymbol\phi_*-\frac{\beta(\boldsymbol\phi_*^\top\mathbf S_N\boldsymbol\phi)^2}{1+\beta\boldsymbol\phi^\top\mathbf S_N\boldsymbol\phi}\le\boldsymbol\phi_*^\top\mathbf S_N\boldsymbol\phi_*.$$
>
> Notice that the variance does not depend on the *targets*. You know how much you will learn from a measurement before you make it, which is the basis of active learning and experimental design. (It assumes that $\beta$ is known; when $\beta$ is estimated, surprising targets do widen the bars.)

**Worked example.** The data of P2.1, $x=(0,1,2)$, $y=(1,2,4)$, with $\alpha=1$, $\beta=4$:

$$
\mathbf S_N^{-1}=\mathbf I+4\begin{pmatrix}3&3\\3&5\end{pmatrix}=\begin{pmatrix}13&12\\12&21\end{pmatrix},\quad
\mathbf S_N=\frac1{129}\begin{pmatrix}21&-12\\-12&13\end{pmatrix},\quad\mathbf m_N=\begin{pmatrix}0.837\\1.426\end{pmatrix}
$$

| $x_*$ | mean | aleatoric | epistemic | standard deviation |
|---|---|---|---|---|
| $1$ (centre) | $2.26$ | $0.25$ | $0.078$ | $0.57$ |
| $2$ (edge) | $3.69$ | $0.25$ | $0.194$ | $0.67$ |
| $4$ (outside) | $6.54$ | $0.25$ | $1.031$ | $1.13$ |

The epistemic part grows by a factor of 13 between the centre and $x_*=4$. A plug-in prediction would have reported $0.5$ everywhere.

#### The equivalent kernel: the same model seen from the data

Substitute $\mathbf m_N$ into the predictive mean:

$$
\mathbf m_N^\top\boldsymbol\phi(\mathbf x)=\sum_{n=1}^N\underbrace{\beta\,\boldsymbol\phi(\mathbf x)^\top\mathbf S_N\boldsymbol\phi(\mathbf x_n)}_{k(\mathbf x,\mathbf x_n)}\,y_n
$$

The prediction is a **weighted sum of the training targets**. The weights $k(\mathbf x,\mathbf x_n)$, the *equivalent kernel* or *smoother matrix*, are large for $\mathbf x_n$ near $\mathbf x$, even if the basis functions themselves are global like polynomials. We started from features and arrived at similarity. The kernel also gives the covariance between predictions: $\operatorname{cov}[f(\mathbf x),f(\mathbf x')]=\boldsymbol\phi(\mathbf x)^\top\mathbf S_N\boldsymbol\phi(\mathbf x')=\beta^{-1}k(\mathbf x,\mathbf x')$, so nearby predictions rise and fall together.

> [!INTUITION]
> This is the **dual view**. *Primal:* invent features, learn a weight for each. *Dual:* invent a similarity, compare with every example. If we skip the features altogether and define the kernel directly, we obtain Gaussian processes. That is the bridge to Part 3.

<!-- -->

> [!PITFALL]
> Bishop states that the kernel weights sum to one, $\sum_nk(\mathbf x,\mathbf x_n)=1$. That is exact only in the limit $\alpha\to0$ with a constant basis function. In our example with $\alpha=1$ the sums are $0.93$ at $x=1$ and $1.21$ at $x=4$. Also, weights can be **negative**: at $x=2$ they are $(-0.09,\,0.34,\,0.78)$. This is not an average in the everyday sense.

#### When the noise is unknown too

The conjugate prior for $(\mathbf w,\sigma^2)$ is the **normal–inverse-gamma**, $\mathcal N(\mathbf w\mid\mathbf w_0,\sigma^2\mathbf V_0)\operatorname{IG}(\sigma^2\mid a_0,b_0)$. Completing the square as before gives a posterior of the same form with

$$
\mathbf V_N=(\mathbf V_0^{-1}+\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1},\quad\mathbf w_N=\mathbf V_N(\mathbf V_0^{-1}\mathbf w_0+\boldsymbol\Phi^\top\mathbf y),\quad a_N=a_0+\tfrac N2
$$
$$
b_N=b_0+\tfrac12\big(\mathbf w_0^\top\mathbf V_0^{-1}\mathbf w_0+\mathbf y^\top\mathbf y-\mathbf w_N^\top\mathbf V_N^{-1}\mathbf w_N\big)
$$

Integrating out $\sigma^2$ turns Gaussians into **Student-$t$** distributions: the weights have the marginal $\mathcal T(\mathbf w_N,\frac{b_N}{a_N}\mathbf V_N,2a_N)$ and the prediction is $\mathcal T\big(\mathbf w_N^\top\boldsymbol\phi_*,\frac{b_N}{a_N}(1+\boldsymbol\phi_*^\top\mathbf V_N\boldsymbol\phi_*),2a_N\big)$. The heavier tails are the price of not knowing $\sigma^2$.

*Two useful priors.*

- **Zellner's $g$-prior**, $\mathbf V_0=g(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}$ with $\mathbf w_0=\mathbf 0$: the posterior mean is simply $\frac g{g+1}\hat{\mathbf w}_{ML}$. It is invariant to rescaling the inputs; $g=N$ is the *unit information* prior, worth one observation.
- **The uninformative prior** $p(\mathbf w,\sigma^2)\propto\sigma^{-2}$: with $s^2=\lVert\mathbf r\rVert^2$, each weight has $p(w_j\mid\mathcal D)=\mathcal T\big(\hat w_j,\;C_{jj}\frac{s^2}{N-M},\;N-M\big)$ where $\mathbf C=(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}$. This coincides with the sampling distribution behind the classical $t$-test. So here the 95% credible interval and the 95% confidence interval are *numerically identical*, although they answer different questions (P1.9). When $N<M$ the classical theory has nothing to say, while a proper prior still gives an answer.

#### The evidence approximation: learning $\alpha$ and $\beta$ from the training data

A full Bayesian would also put priors on $\alpha$ and $\beta$ and integrate, but that integral is intractable. The compromise, known as **empirical Bayes**, **type-II maximum likelihood** or the **evidence procedure**, is to integrate out $\mathbf w$ exactly and then *maximize* over $\alpha,\beta$.

**Step A: compute the evidence.** Define $E(\mathbf w)=\frac\beta2\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+\frac\alpha2\mathbf w^\top\mathbf w$ and $\mathbf A=\alpha\mathbf I+\beta\boldsymbol\Phi^\top\boldsymbol\Phi=\mathbf S_N^{-1}$. A quadratic equals its value at the minimum plus the curvature term, $E(\mathbf w)=E(\mathbf m_N)+\frac12(\mathbf w-\mathbf m_N)^\top\mathbf A(\mathbf w-\mathbf m_N)$, so

$$
p(\mathbf y\mid\alpha,\beta)=\Big(\frac\beta{2\pi}\Big)^{\!N/2}\Big(\frac\alpha{2\pi}\Big)^{\!M/2}\!\!\int e^{-E(\mathbf w)}d\mathbf w,\qquad\int e^{-E(\mathbf w)}d\mathbf w=e^{-E(\mathbf m_N)}(2\pi)^{M/2}\lvert\mathbf A\rvert^{-1/2}
$$

$$
\boxed{\;\ln p(\mathbf y\mid\alpha,\beta)=\frac M2\ln\alpha+\frac N2\ln\beta-E(\mathbf m_N)-\frac12\ln\lvert\mathbf A\rvert-\frac N2\ln2\pi\;}
$$

For the example above this gives $-4.859$. The direct route, $\mathbf y\sim\mathcal N(\mathbf 0,\beta^{-1}\mathbf I+\alpha^{-1}\boldsymbol\Phi\boldsymbol\Phi^\top)$, gives the same number, which is an excellent unit test for your code. The term $-E(\mathbf m_N)$ rewards fit; $\frac M2\ln\alpha-\frac12\ln\lvert\mathbf A\rvert$ punishes complexity. For Bishop's sinusoid and polynomials of increasing degree the evidence peaks at $M=3$: the cubic is the simplest model that explains the data. It even *drops* from $M=1$ to $M=2$, because a quadratic term cannot help to fit an odd function.

**Step B: maximize over $\alpha$.** Let $\lambda_i$ be the eigenvalues of $\beta\boldsymbol\Phi^\top\boldsymbol\Phi$ (that is, $\lambda_i=\beta d_i^2$). Then $\ln\lvert\mathbf A\rvert=\sum_i\ln(\lambda_i+\alpha)$. The dependence through $\mathbf m_N$ can be ignored, since $\mathbf m_N$ *minimizes* $E$. So

$$
0=\frac M{2\alpha}-\frac12\mathbf m_N^\top\mathbf m_N-\frac12\sum_i\frac1{\lambda_i+\alpha}
\;\Longrightarrow\;\alpha\,\mathbf m_N^\top\mathbf m_N=M-\sum_i\frac\alpha{\lambda_i+\alpha}=\sum_i\frac{\lambda_i}{\lambda_i+\alpha}\equiv\gamma
$$

**Step C: maximize over $\beta$.** Since $\lambda_i\propto\beta$, $\frac{d\lambda_i}{d\beta}=\frac{\lambda_i}\beta$ and $\frac d{d\beta}\ln\lvert\mathbf A\rvert=\frac\gamma\beta$. Hence $0=\frac N{2\beta}-\frac12\lVert\mathbf y-\boldsymbol\Phi\mathbf m_N\rVert^2-\frac\gamma{2\beta}$. Together:

$$
\boxed{\;\gamma=\sum_i\frac{\lambda_i}{\lambda_i+\alpha},\qquad\alpha=\frac\gamma{\mathbf m_N^\top\mathbf m_N},\qquad\frac1\beta=\frac{\lVert\mathbf y-\boldsymbol\Phi\mathbf m_N\rVert^2}{N-\gamma}\;}
$$

These are implicit equations ($\mathbf m_N$ and $\gamma$ depend on $\alpha,\beta$), so iterate until nothing changes.

> [!KEY]
> **$\gamma$ is the effective number of parameters.** Because $\lambda_i/(\lambda_i+\alpha)=d_i^2/(d_i^2+\alpha/\beta)$, it is *exactly the same number* as the ridge $\operatorname{df}(\lambda)$ of P2.2. Directions with $\lambda_i\gg\alpha$ are determined by the data and count as 1. Directions with $\lambda_i\ll\alpha$ are determined by the prior and count as 0. The noise estimate divides by $N-\gamma$, the Bayesian version of "$N-M$": only parameters that were really fitted use up degrees of freedom.

*A run on real numbers.* Bishop's set-up: $N=25$ noisy samples of $\sin2\pi x$ (true noise standard deviation $0.3$), nine Gaussian bumps plus a bias, so $M=10$. In my simulation the iteration converges to $\gamma=6.4$ effective parameters out of 10 and an estimated noise of $0.23$; dividing by $N$ instead of $N-\gamma$ would give $0.20$, further from the truth. The weight norm falls from $2.77$ (least squares) to $1.13$, and the error of the curve from $0.226$ to $0.208$. No validation set was used.

When $N\gg M$ all directions are well determined, $\gamma\to M$, and the simple approximations $\alpha=M/\lVert\mathbf m_N\rVert^2$, $\beta=N/\lVert\mathbf y-\boldsymbol\Phi\mathbf m_N\rVert^2$ suffice.

#### The limits of fixed basis functions

Everything here is closed-form because the basis functions were fixed *before* seeing the data. That is also the great weakness. To cover a $D$-dimensional cube with bumps at ten positions per axis you need $10^D$ of them: the curse of dimensionality (P1.3) in full force. Two properties of real data offer a way out.

1. *Data live near a low-dimensional manifold.* So put basis functions only where there are data: radial basis functions, support vector machines and relevance vector machines (Part 3).
2. *Targets depend on only a few directions of the input.* So let the basis functions **adapt** their directions: neural networks (Part 7).

There is one more subtle flaw. With *local* basis functions, $\boldsymbol\phi_*\to\mathbf 0$ far from the data, so the epistemic term also vanishes and the model becomes *most* confident where it knows *least*. Gaussian processes repair this (Part 3).

### Step 4 — Algorithmic recipe

```python
import numpy as np

def evidence_regression(Phi, y, n_iter=200):
    """Bayesian linear regression with alpha, beta set by maximizing the evidence."""
    N, M = Phi.shape
    eig = np.linalg.eigvalsh(Phi.T @ Phi).clip(min=0)       # computed once
    alpha, beta = 1.0, 1.0
    for _ in range(n_iter):
        A = alpha * np.eye(M) + beta * Phi.T @ Phi
        m = beta * np.linalg.solve(A, Phi.T @ y)
        gamma = np.sum(beta * eig / (beta * eig + alpha))   # effective number of parameters
        alpha = gamma / (m @ m)
        beta = (N - gamma) / np.sum((y - Phi @ m) ** 2)
    A = alpha * np.eye(M) + beta * Phi.T @ Phi
    m = beta * np.linalg.solve(A, Phi.T @ y)
    return m, np.linalg.inv(A), alpha, beta, gamma

def predict(phi, m, S, beta):
    return phi @ m, 1 / beta + np.sum((phi @ S) * phi, axis=1)   # mean, variance

rng = np.random.default_rng(0)
x = np.sort(rng.uniform(0, 1, 25)); y = np.sin(2 * np.pi * x) + rng.normal(0, 0.3, 25)
basis = lambda x: np.column_stack([np.ones(len(x)),
                                   np.exp(-(x[:, None] - np.linspace(0, 1, 9)) ** 2 / 0.02)])
m, S, alpha, beta, gamma = evidence_regression(basis(x), y)
assert 6 < gamma < 7 and abs(beta ** -0.5 - 0.232) < 0.01
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Bishop | §3.3, §3.5, §3.6 | equivalent kernel, evidence, $\gamma$, limits of fixed bases |
| Murphy | §7.6 | unknown $\sigma^2$, $g$-prior, agreement with frequentist intervals |
| Murphy | §13.7 | one $\alpha_j$ per weight: automatic relevance determination (P2.11) |
| Goodfellow | §5.6 (Part 1) | the same posterior as the prime example of Bayesian statistics |

> [!TEACHER NOTE]
> **Evidence or cross-validation?** With one or two hyperparameters they usually agree, and cross-validation is safer when the model is wrong. The evidence wins when there are *many* hyperparameters: you can follow its gradient in a thousand dimensions, but you cannot cross-validate over a thousand-dimensional grid.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - The error bars are conditional on the model. If the truth is curved and you fit a line, the posterior concentrates confidently on the best wrong line.
> - The evidence is undefined for improper priors, since their arbitrary constant multiplies it (P1.9).
> - Maximizing the evidence over very many hyperparameters can itself overfit.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. As $N\to\infty$, what happens to each of the two variance terms?
> 2. Why does $\beta$ estimated by $N/\lVert\mathbf y-\boldsymbol\Phi\hat{\mathbf w}\rVert^2$ come out too large?
>
> **Answers.** (1) The epistemic term tends to 0 if the design keeps informing all directions; $1/\beta$ stays. (2) The fit has absorbed noise in $M$ directions, so the residuals are too small; divide by $N-M$ (or $N-\gamma$).

---


## P2.4 — Discriminant Functions

### Step 1 — Intuition

Now the target is a label. The boldest approach ignores probabilities and asks only: *on which side of a line does the point lie?* A **discriminant function** maps the input straight to a class.

$$
a(\mathbf x)=\mathbf w^\top\mathbf x+w_0,\qquad\text{class }1\text{ if }a(\mathbf x)\ge0,\text{ otherwise class }0
$$

We will try three ways of choosing $\mathbf w$: reuse least squares (and watch it fail), look for the most revealing projection (Fisher), and learn from mistakes (Rosenblatt's perceptron). The failures here are as useful as the successes, because each of them motivates something in P2.5 and P2.6.

### Step 2 — Visual mental model

$\mathbf w$ is an arrow perpendicular to the boundary. It says *which way is class 1*. The bias $w_0$ slides the boundary along the arrow. The signed distance of a point from the boundary is

$$
r=\frac{a(\mathbf x)}{\lVert\mathbf w\rVert}
$$

> [!MATH]
> Write $\mathbf x=\mathbf x_\perp+r\frac{\mathbf w}{\lVert\mathbf w\rVert}$ with $\mathbf x_\perp$ on the boundary. Multiply by $\mathbf w^\top$ and add $w_0$: $a(\mathbf x)=\underbrace{\mathbf w^\top\mathbf x_\perp+w_0}_{0}+r\lVert\mathbf w\rVert$.

**More than two classes.** Do not glue together two-class classifiers carelessly. *One-versus-rest* leaves regions claimed by two classes or by none. *One-versus-one* votes can end in a tie of three. The clean solution is a single machine with $K$ linear scores, $a_k(\mathbf x)=\mathbf w_k^\top\mathbf x+w_{k0}$, that picks the largest. The boundary between $k$ and $j$ is the hyperplane $(\mathbf w_k-\mathbf w_j)^\top\mathbf x+(w_{k0}-w_{j0})=0$.

> [!MATH]
> **Every region is then convex and connected.** Let $\mathbf x_A,\mathbf x_B$ be in region $k$ and $\hat{\mathbf x}=\theta\mathbf x_A+(1-\theta)\mathbf x_B$ with $0\le\theta\le1$. By linearity $a_k(\hat{\mathbf x})=\theta a_k(\mathbf x_A)+(1-\theta)a_k(\mathbf x_B)>\theta a_j(\mathbf x_A)+(1-\theta)a_j(\mathbf x_B)=a_j(\hat{\mathbf x})$ for every $j\ne k$. No islands, no holes.

### Step 3 — Full development

#### Attempt 1: least squares on labels

Code the class as a one-hot row vector, stack into $\mathbf Y$ ($N\times K$), and regress: $\hat{\mathbf W}=\mathbf X^\dagger\mathbf Y$ (with a constant column in $\mathbf X$). Since least squares approximates the conditional mean $\mathbb E[\mathbf y\mid\mathbf x]$, and the mean of a one-hot vector is the vector of class probabilities, this looks reasonable. The outputs even sum to one:

> [!MATH]
> If every training target satisfies $\mathbf c^\top\mathbf y_n=b$, then so does every prediction (given a bias). With $\mathbf c=\mathbf 1$, $b=1$: $\hat{\mathbf W}\mathbf 1=\mathbf X^\dagger\mathbf Y\mathbf 1=\mathbf X^\dagger\mathbf 1$. This is the regression of the constant 1 on $\mathbf X$, which the bias column fits exactly. So the outputs sum to $1$ for every $\mathbf x$.

But they are not confined to $[0,1]$, and two things go badly wrong.

![Outlier Sensitivity of Least Squares vs Logistic Regression and LDA vs QDA](figures/fig07_linear_classification_boundaries.png)

**Failure A: it punishes points for being too right.** Look at Panel A. The orange points at the upper right belong to class 1 and lie deep on the correct side. Any sensible classifier is pleased. But squared error wants the output to be *exactly* 1, sees an output of, say, 2, and calls it an error of 1. To reduce it, the boundary (orange dashed) rotates and misclassifies ordinary points. The logistic boundary (green) hardly moves.

*By hand.* Targets $\pm1$ at $x=(-2,-1,1,2)$: the fit is $a(x)=0.6x$ with its boundary at $0$. Now add one perfectly easy positive example at $x=20$. The fit becomes $a(x)=-0.067+0.067x$ and the boundary jumps to $x=1$, right on top of a training point.

**Failure B: masking.** Put three classes on a line at $x=-1,0,1$. Regression on the indicators gives the three outputs $\frac13-\frac x2,\;\frac13,\;\frac13+\frac x2$. The middle class has a *constant* output and never strictly wins anywhere. It is masked by its neighbours, although the classes are perfectly separated. (With $K$ classes in a row one needs polynomials up to degree $K-1$ to escape.)

The deeper reason for both failures: least squares is maximum likelihood under *Gaussian* noise, and a label is about as non-Gaussian as a number can be. P2.6 replaces the noise story, and both failures disappear.

#### Attempt 2: Fisher's linear discriminant

View classification as **projection**. Squash the $D$-dimensional clouds onto a line, $z=\mathbf w^\top\mathbf x$, and choose the direction from which the classes look best separated. Separating the projected *means* is not enough, because elongated clouds can still overlap. Fisher's idea: *large distance between the means, small spread within each class.*

$$
J(\mathbf w)=\frac{(m_1-m_0)^2}{s_0^2+s_1^2}=\frac{\mathbf w^\top\mathbf S_B\mathbf w}{\mathbf w^\top\mathbf S_W\mathbf w}
$$
$$
\mathbf S_B=(\mathbf m_1-\mathbf m_0)(\mathbf m_1-\mathbf m_0)^\top,\qquad\mathbf S_W=\sum_{k}\sum_{n\in C_k}(\mathbf x_n-\mathbf m_k)(\mathbf x_n-\mathbf m_k)^\top
$$

> [!MATH]
> **Maximizing the ratio.** Setting the derivative of the quotient to zero, $(\mathbf w^\top\mathbf S_B\mathbf w)\mathbf S_W\mathbf w=(\mathbf w^\top\mathbf S_W\mathbf w)\mathbf S_B\mathbf w$. But $\mathbf S_B\mathbf w=(\mathbf m_1-\mathbf m_0)\,[(\mathbf m_1-\mathbf m_0)^\top\mathbf w]$ always points along $\mathbf m_1-\mathbf m_0$. Scalars do not affect a direction, so $\mathbf S_W\mathbf w\propto\mathbf m_1-\mathbf m_0$ and
>
> $$\boxed{\;\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_1-\mathbf m_0)\;}$$

*Example.* $\mathbf S_W=\begin{pmatrix}4&3\\3&4\end{pmatrix}$ and $\mathbf m_1-\mathbf m_0=(3,1)$. Fisher's direction is $\frac17(9,-5)$: the second component is *negative* although class 1 is higher in the second feature! The features are correlated, and subtracting the second removes shared noise. The gain is real: $J=3.14$, against $1.72$ for the naive direction $(3,1)$.

**Fisher is least squares in disguise.** Use the targets $N/N_1$ for class 1 and $-N/N_0$ for class 0. They sum to zero, so the equation for the bias gives $w_0=-\mathbf w^\top\mathbf m$. Substituting into the equation for $\mathbf w$ gives

$$
\Big(\mathbf S_W+\frac{N_0N_1}{N}\mathbf S_B\Big)\mathbf w=N(\mathbf m_1-\mathbf m_0)
$$

and since $\mathbf S_B\mathbf w\parallel\mathbf m_1-\mathbf m_0$, again $\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_1-\mathbf m_0)$. As a bonus we obtain a threshold: class 1 if $\mathbf w^\top(\mathbf x-\mathbf m)>0$.

**Several classes.** Project onto $L$ directions, $\mathbf z=\mathbf W^\top\mathbf x$ with $\mathbf W$ of size $D\times L$. With $\mathbf S_B=\sum_kN_k(\mathbf m_k-\mathbf m)(\mathbf m_k-\mathbf m)^\top$, maximize

$$
J(\mathbf W)=\operatorname{tr}\big\{(\mathbf W^\top\mathbf S_W\mathbf W)^{-1}(\mathbf W^\top\mathbf S_B\mathbf W)\big\}
$$

The solution is the set of $L$ leading eigenvectors of $\mathbf S_W^{-1}\mathbf S_B$. $\mathbf S_B$ is a sum of $K$ rank-one matrices linked by one constraint ($\sum_kN_k(\mathbf m_k-\mathbf m)=\mathbf 0$), so its rank is at most $K-1$: **with $K$ classes Fisher finds at most $K-1$ useful directions.** Compare PCA (Part 5), which looks for directions of large variance and ignores labels. The direction with the largest variance may be exactly the one that mixes the classes.

> [!PITFALL]
> If $D>N-K$, $\mathbf S_W$ is singular, and some direction makes the within-class spread zero: $J=\infty$ on the training set and nonsense on new data. Reduce the dimension with PCA first, or regularize with $\mathbf S_W+\lambda\mathbf I$.

#### Attempt 3: the perceptron

Rosenblatt (1962) thought of a machine that learns by being corrected. Use targets $y_n\in\{-1,+1\}$ and $\hat y=\operatorname{sign}(\mathbf w^\top\boldsymbol\phi)$. An example is correct when $y_n\mathbf w^\top\boldsymbol\phi_n>0$. Counting the errors gives a piecewise constant function with zero gradient almost everywhere, useless for descent. So charge each misclassified point in proportion to how wrong it is:

$$
E_P(\mathbf w)=-\sum_{n\in\mathcal M}y_n\mathbf w^\top\boldsymbol\phi_n
\qquad\Longrightarrow\qquad
\boxed{\;\text{on a mistake: }\mathbf w\leftarrow\mathbf w+\eta\,y_n\boldsymbol\phi_n\;}
$$

Correct points do nothing. A misclassified positive is *added* to $\mathbf w$; a misclassified negative is *subtracted*. In Mitchell's notation $\Delta w_i=\eta(t-o)x_i$, the same rule up to a factor of 2. Each update improves the score of the current example, $y_n\mathbf w_{\text{new}}^\top\boldsymbol\phi_n=y_n\mathbf w^\top\boldsymbol\phi_n+\eta\lVert\boldsymbol\phi_n\rVert^2$, but may break others. So the total error is *not* guaranteed to fall at each step. Yet:

> [!MATH]
> **Perceptron convergence theorem.** Suppose $\lVert\boldsymbol\phi_n\rVert\le R$ and there is a unit vector $\mathbf u$ with $y_n\mathbf u^\top\boldsymbol\phi_n\ge\gamma>0$ for all $n$ (the data are separable with margin $\gamma$). Starting from $\mathbf w=\mathbf 0$ with $\eta=1$, the perceptron makes at most $R^2/\gamma^2$ mistakes.
>
> *Proof.* Let $\mathbf w_k$ be the weights after $k$ mistakes.
>
> 1. *Progress.* $\mathbf u^\top\mathbf w_k=\mathbf u^\top\mathbf w_{k-1}+y_n\mathbf u^\top\boldsymbol\phi_n\ge\mathbf u^\top\mathbf w_{k-1}+\gamma$, so $\mathbf u^\top\mathbf w_k\ge k\gamma$.
> 2. *Bounded length.* $\lVert\mathbf w_k\rVert^2=\lVert\mathbf w_{k-1}\rVert^2+2\underbrace{y_n\mathbf w_{k-1}^\top\boldsymbol\phi_n}_{\le0\text{ (a mistake)}}+\lVert\boldsymbol\phi_n\rVert^2\le\lVert\mathbf w_{k-1}\rVert^2+R^2$, so $\lVert\mathbf w_k\rVert^2\le kR^2$.
> 3. *Squeeze.* By Cauchy–Schwarz $k\gamma\le\mathbf u^\top\mathbf w_k\le\lVert\mathbf w_k\rVert\le\sqrt k\,R$. Hence $k\le R^2/\gamma^2$. $\blacksquare$
>
> The projection grows like $k$, the length only like $\sqrt k$. They cannot both go on for ever. The dimension $D$ appears nowhere in the bound; that observation is the seed of the support vector machine.

*By hand: learning AND.* Inputs $\pm1$ with a leading bias 1, targets $+1$ only for $(1,1)$. Start from zero and count a tie as a mistake.

| Example $(1,x_1,x_2)$ | $y$ | score before | $\mathbf w$ after |
|---|---|---|---|
| $(1,1,1)$ | $+1$ | $0$ → mistake | $(1,1,1)$ |
| $(1,1,-1)$ | $-1$ | $1$ → mistake | $(0,0,2)$ |
| $(1,-1,1)$ | $-1$ | $2$ → mistake | $(-1,1,1)$ |
| $(1,-1,-1)$ | $-1$ | $-3$ ✓ | $(-1,1,1)$ |

The second pass is free of errors. Three mistakes, comfortably below the bound: $R^2=3$ and $\gamma=1/\sqrt3$ give $R^2/\gamma^2=9$.

**What it cannot do.** AND, OR and any "at least $m$ of $n$" function are linearly separable; **XOR is not**. If a single line had $+$ on $(0,1),(1,0)$ and $-$ on $(0,0),(1,1)$, adding the scores of the first pair would give a positive number, adding those of the second a non-positive one, yet both sums equal $w_1+w_2+2w_0$. On non-separable data the perceptron never settles; it cycles. And on separable data the answer depends on the starting point and the order, and you cannot distinguish "slow" from "never" while waiting.

#### Adaline and the delta rule

Widrow and Hoff proposed to train the *unthresholded* output $o=\mathbf w^\top\boldsymbol\phi$ with squared error:

$$
\mathbf w\leftarrow\mathbf w+\eta\,(y_n-\mathbf w^\top\boldsymbol\phi_n)\,\boldsymbol\phi_n
$$

The formula looks like the perceptron rule, but the difference is essential:

| | Perceptron rule | Delta rule (Adaline, LMS) |
|---|---|---|
| Error signal | thresholded, $y-\operatorname{sign}(a)$ | raw, $y-a$ |
| Updates | only on mistakes | always |
| Separable data | converges in finitely many steps to zero errors | converges only asymptotically (small $\eta$) to the least-squares fit, which *may still misclassify* |
| Non-separable data | never converges | still converges to the minimum-error fit |
| Descendant | support vector machine, structured perceptron | backpropagation |

The delta rule matters historically because it is gradient descent on a differentiable error, and *that* idea generalizes to networks with many layers (Part 7).

### Step 4 — Algorithmic recipe

1. For quick visualization of labelled data: Fisher's discriminant, $K-1$ dimensions, after PCA if $D$ is large.
2. For a stream of data with a clean margin: the perceptron; keep the *average* of all the weight vectors, which is more stable than the last one.
3. For everything else: do not stop here. Go to P2.6.

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Mitchell |
|---|---|---|---|
| Least squares for classes | §4.1.3, with both failures | mentions it as a poor idea | — |
| Fisher | §4.1.4–4.1.6 | §8.6.3 | — |
| Perceptron | §4.1.7, error function and history | §8.5.4, as online learning | §4.4.1–4.4.2, training rule and expressiveness |
| Delta rule | §3.1.3 as LMS | §8.5.3 | §4.4.3, the longest treatment |

> [!TEACHER NOTE]
> Murphy asks a good question about the perceptron: it learns only from mistakes, so what should it do with *unlabelled* data? Nothing; it has no opinion about $p(\mathbf x)$. Probabilistic models have an opinion, and that is why we now turn to them.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> Mitchell (§4.4.1) says that a perceptron computes AND with $w_0=-0.8$, $w_1=w_2=0.5$ and OR with $w_0=-0.3$. With inputs $\pm1$ the OR version fails: for $(1,-1)$ the score is $-0.3<0$. It is right for inputs in $\{0,1\}$; with $\pm1$ use $w_0=+0.3$. A good habit: test logic units on *all* rows of the truth table.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. If you double all inputs, how does the mistake bound change?
> 2. Four classes in 100 dimensions: how many Fisher directions carry information?
>
> **Answers.** (1) Not at all: $R$ and $\gamma$ both double. (2) At most three.

---

## P2.5 — Generative Classifiers

### Step 1 — Intuition

Two people learn to distinguish oaks from maples. One learns only the *difference*: look at the leaf edge. The other learns what an oak *is* and what a maple *is*, then asks which description fits the new tree better. The second person is a **generative** classifier.

$$
p(y=c\mid\mathbf x)=\frac{p(\mathbf x\mid y=c)\,p(y=c)}{\sum_{c'}p(\mathbf x\mid y=c')\,p(y=c')}
$$

Model each class separately, then let Bayes' rule do the classification. We need a model for $p(\mathbf x\mid y=c)$. For continuous features take a Gaussian: this is **Gaussian discriminant analysis**. For high-dimensional discrete features, assume that the features are independent within the class: this is **naive Bayes**.

And then comes a surprise. For a large family of class models, all the machinery collapses into $\sigma(\mathbf w^\top\mathbf x+w_0)$.

### Step 2 — Visual mental model

Panel B of the figure in P2.4 shows it. Each class is a hill. The boundary is the set of places where the two hills (scaled by their priors) are equally high.

- **Same shape of hill** (shared $\boldsymbol\Sigma$): the quadratic terms are identical and cancel, and the boundary is a **straight line** (LDA, green dashed).
- **Different shapes**: a quadratic remains, and the boundary is a **conic**: ellipse, parabola or hyperbola (QDA, purple).

The prior shifts the boundary toward the rarer class and gives more territory to the common one.

### Step 3 — Full development

#### Where the sigmoid comes from

For two classes divide numerator and denominator by the numerator:

$$
p(y=1\mid\mathbf x)=\frac1{1+\exp(-a)}=\sigma(a),\qquad a=\ln\frac{p(\mathbf x\mid y=1)\,p(y=1)}{p(\mathbf x\mid y=0)\,p(y=0)}
$$

For $K$ classes, with $a_c=\ln p(\mathbf x\mid c)p(c)$, we get the **softmax**, $p(c\mid\mathbf x)=\frac{e^{a_c}}{\sum_je^{a_j}}$. So far this is an empty rewriting that is true for any two densities. It becomes useful when $a$ is *simple*. The sigmoid was not invented; it is Bayes' rule in the log domain. Facts to remember: $\sigma(-a)=1-\sigma(a)$, the inverse is the **logit** $a=\ln\frac\sigma{1-\sigma}$ (the log odds), and $\sigma'(a)=\sigma(a)(1-\sigma(a))$.

#### From Gaussians to a line: the full derivation

Let $p(\mathbf x\mid y=c)=\mathcal N(\boldsymbol\mu_c,\boldsymbol\Sigma_c)$ and $p(y=c)=\pi_c$. Then

$$
\ln\pi_c\,p(\mathbf x\mid c)=\ln\pi_c-\frac D2\ln2\pi-\frac12\ln\lvert\boldsymbol\Sigma_c\rvert-\frac12(\mathbf x-\boldsymbol\mu_c)^\top\boldsymbol\Sigma_c^{-1}(\mathbf x-\boldsymbol\mu_c)
$$

Using this directly is **quadratic discriminant analysis (QDA)**. Now impose $\boldsymbol\Sigma_c=\boldsymbol\Sigma$ and expand the square:

$$
=\underbrace{-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x-\tfrac D2\ln2\pi-\tfrac12\ln\lvert\boldsymbol\Sigma\rvert}_{\text{the same for every class}}+\underbrace{\boldsymbol\mu_c^\top\boldsymbol\Sigma^{-1}\mathbf x}_{\text{linear}}\underbrace{-\tfrac12\boldsymbol\mu_c^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_c+\ln\pi_c}_{\text{constant}}
$$

A term that is common to all classes cancels in the softmax. What is left is **linear discriminant analysis (LDA)**:

$$
\boxed{\;p(y=c\mid\mathbf x)=\frac{e^{\mathbf w_c^\top\mathbf x+w_{c0}}}{\sum_je^{\mathbf w_j^\top\mathbf x+w_{j0}}},\quad\mathbf w_c=\boldsymbol\Sigma^{-1}\boldsymbol\mu_c,\quad w_{c0}=-\tfrac12\boldsymbol\mu_c^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_c+\ln\pi_c\;}
$$

For two classes this is $\sigma(\mathbf w^\top\mathbf x+w_0)$ with

$$
\mathbf w=\boldsymbol\Sigma^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_0),\qquad w_0=-\tfrac12\boldsymbol\mu_1^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_1+\tfrac12\boldsymbol\mu_0^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_0+\ln\frac{\pi_1}{\pi_0}
$$

Three observations.

- $\mathbf w=\boldsymbol\Sigma^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_0)$ is **Fisher's direction**. Fisher needed no Gaussians; the Gaussian model explains why the idea works and supplies the threshold.
- The prior enters *only the bias*. If the class proportions change between training and deployment, add the change in log prior odds to $w_0$. No retraining.
- LDA is nearest-centroid classification in **Mahalanobis distance**, corrected for the priors. Whiten the data and it becomes ordinary nearest centroid.

*Worked example.* $\boldsymbol\Sigma=\begin{pmatrix}2&1\\1&2\end{pmatrix}$, $\boldsymbol\mu_1=(2,2)$, $\boldsymbol\mu_0=(0,0)$, equal priors. $\boldsymbol\Sigma^{-1}=\frac13\begin{pmatrix}2&-1\\-1&2\end{pmatrix}$, so $\mathbf w=(\frac23,\frac23)$ and $w_0=-\frac43$. For $\mathbf x=(1,2)$: $a=2-\frac43=\frac23$ and $p=\sigma(0.667)=0.661$. If class 1 has prior only $0.2$, add $\ln\frac{0.2}{0.8}=-1.386$: $a=-0.720$ and $p=0.327$. The same evidence leads to the opposite decision.

*QDA in one dimension.* $\mathcal N(0,1)$ against $\mathcal N(0,4)$, equal priors. The means coincide, so LDA is blind. QDA equates the densities, $\ln2-\frac{x^2}2+\frac{x^2}8=0$, and assigns $\lvert x\rvert<\sqrt{\tfrac83\ln2}=1.36$ to the narrow class. A region with two borders: impossible for a line.

#### Fitting by maximum likelihood

The complete-data likelihood splits into one part for the priors and one per class, so there is nothing to iterate:

$$
\hat\pi_c=\frac{N_c}N,\qquad\hat{\boldsymbol\mu}_c=\frac1{N_c}\sum_{n:y_n=c}\mathbf x_n,\qquad\hat{\boldsymbol\Sigma}_c=\frac1{N_c}\sum_{n:y_n=c}(\mathbf x_n-\hat{\boldsymbol\mu}_c)(\mathbf x_n-\hat{\boldsymbol\mu}_c)^\top,\qquad\hat{\boldsymbol\Sigma}=\sum_c\frac{N_c}N\hat{\boldsymbol\Sigma}_c
$$

The shared covariance is the weighted average of the class covariances. Since the Gaussian fit is not robust, neither is LDA: an outlier drags a mean and inflates $\boldsymbol\Sigma$.

**Count the parameters.** Two classes, $M$ features, shared covariance: $2M$ for the means, $\frac{M(M+1)}2$ for $\boldsymbol\Sigma$, $1$ for the prior, in total $\frac{M(M+5)}2+1$. The decision needs only $M+1$ numbers. For $M=100$: $5251$ against $101$. This is the argument for modelling the posterior directly, as P2.6 will.

> [!KEY]
> **Not only for Gaussians.** If the class-conditional densities belong to the exponential family (P1.8) with $\mathbf u(\mathbf x)=\mathbf x$ and a shared scale, $p(\mathbf x\mid\boldsymbol\lambda_c)=h(\mathbf x)g(\boldsymbol\lambda_c)e^{\boldsymbol\lambda_c^\top\mathbf x}$, then $h(\mathbf x)$ cancels and $a_c=\boldsymbol\lambda_c^\top\mathbf x+\ln g(\boldsymbol\lambda_c)+\ln\pi_c$ is linear again. Gaussian, Bernoulli, Poisson, gamma with known shape: many generative stories, *one* form of posterior. So logistic regression makes weaker assumptions than any of them, a fact that decides the debate in P2.9.

#### When there are too few examples: regularized and diagonal LDA

With $D>N_c$ the matrix $\hat{\boldsymbol\Sigma}_c$ is singular, and QDA cannot even be evaluated. The remedies form a ladder:

| Remedy | Assumption | Covariance parameters |
|---|---|---|
| QDA | none | $K\frac{D(D+1)}2$ |
| LDA | shared $\boldsymbol\Sigma$ | $\frac{D(D+1)}2$ |
| Regularized (RDA) | $\boldsymbol\Sigma=\rho\operatorname{diag}(\hat{\boldsymbol\Sigma})+(1-\rho)\hat{\boldsymbol\Sigma}$ | the same, but shrunk; it is a MAP estimate with an inverse-Wishart prior |
| Diagonal LDA | shared diagonal | $D$ |

RDA *keeps the diagonal and shrinks the correlations*, which is sensible because variances are much easier to estimate than correlations. It is always invertible for $\rho>0$ (if no feature is constant). Diagonal LDA is naive Bayes with Gaussian features and a shared variance. Its score is a sum over features, and in very high dimension it often beats full LDA, simply because it estimates fewer things.

#### Nearest shrunken centroids: selecting features

Diagonal LDA still uses *every* feature. For 20,000 genes and 60 patients we want few. Write each class mean as the overall mean plus an offset, $\mu_{cj}=m_j+\Delta_{cj}$, and put a Laplace prior on the offsets. The MAP estimate is a **soft threshold** (derived in P2.11). In practice we threshold a $t$-like statistic:

$$
d_{cj}=\frac{\bar x_{cj}-\bar x_j}{m_c(s_j+s_0)},\qquad d'_{cj}=\operatorname{sign}(d_{cj})\,(\lvert d_{cj}\rvert-\Delta)_+,\qquad\mu'_{cj}=\bar x_j+m_c(s_j+s_0)\,d'_{cj}
$$

where $s_j$ is the pooled standard deviation, $m_c=\sqrt{1/N_c-1/N}$ and $s_0$ a small constant against tiny variances. If $d'_{cj}=0$ for *all* classes, feature $j$ has the same mean everywhere and drops out of the classifier.

*A famous result.* Small round blue-cell tumours: 2308 genes, 63 training and 20 test patients, 4 classes. Diagonal LDA made 5 test errors; shrunken centroids made **0** with only 39 genes. On a harder problem (16,603 genes, 14 classes) the method made 17 errors out of 54 with 6,520 genes, and RDA made 12 using all of them. Sparsity is a hypothesis about nature and not a law.

#### Naive Bayes

Let the features be conditionally independent given the class:

$$
p(\mathbf x\mid y=c,\boldsymbol\theta)=\prod_{j=1}^Dp(x_j\mid\theta_{jc})
$$

The assumption is almost always false, hence "naive". It works because it needs only $O(KD)$ parameters, so each is well estimated, and because *classification only needs the right class to win*, not the right probability.

| Features | Class-conditional | ML estimate |
|---|---|---|
| Binary (word present?) | $\operatorname{Ber}(\theta_{jc})$ | $\hat\theta_{jc}=N_{jc}/N_c$ |
| Counts (bag of words) | $\operatorname{Mult}(\boldsymbol\theta_c)$ | $\hat\theta_{jc}=n_{jc}/\sum_kn_{kc}$ |
| Real | $\mathcal N(\mu_{jc},\sigma^2_{jc})$ | class mean and variance |

*Worked example (Mitchell's PlayTennis).* Fourteen days, 9 "yes" and 5 "no". New day: sunny, cool, high humidity, strong wind.

$$
\text{yes: }\tfrac9{14}\cdot\tfrac29\cdot\tfrac39\cdot\tfrac39\cdot\tfrac39=0.0053,\qquad\text{no: }\tfrac5{14}\cdot\tfrac35\cdot\tfrac15\cdot\tfrac45\cdot\tfrac35=0.0206
$$

Normalize: $P(\text{no})=\frac{0.0206}{0.0259}=0.795$.

**The zero problem and Laplace smoothing.** If a word never occurred in the training spam, its estimated probability is 0, and *one such word vetoes all other evidence*. The cure is a prior on $\boldsymbol\theta$. With a $\operatorname{Beta}(a,a)$ or symmetric Dirichlet prior, the posterior mean adds pseudo-counts:

$$
\hat\theta_{jc}^{\text{Bernoulli}}=\frac{N_{jc}+1}{N_c+2},\qquad\hat\theta_{jc}^{\text{multinomial}}=\frac{n_{jc}+1}{\sum_kn_{kc}+V}
$$

with vocabulary size $V$. Mitchell's general form is the **$m$-estimate**, $\frac{n_c+mp}{n+m}$: pretend you saw $m$ extra examples distributed according to the prior guess $p$.

*Worked example (from an exercise in Murphy).* Spam: "million dollar offer", "secret offer today", "secret is secret". Ham: "low price for valued customer", "play secret sports today", "sports is healthy", "low price pizza". Here $\hat\pi_{\text{spam}}=\frac37$, $V=15$, with 9 tokens of spam and 15 of ham. With add-one smoothing, for the message "secret offer":

$$
\text{spam: }\tfrac37\cdot\tfrac{3+1}{24}\cdot\tfrac{2+1}{24}=0.00893,\qquad\text{ham: }\tfrac47\cdot\tfrac{1+1}{30}\cdot\tfrac{0+1}{30}=0.00127\quad\Rightarrow\;P(\text{spam})=0.875
$$

Without smoothing the ham probability would be exactly zero, since "offer" never appears in ham. For "secret price" the answer is $P(\text{spam})=0.44$: the two words disagree.

**Bernoulli or multinomial?** The Bernoulli model also uses the *absence* of words, through the factors $1-\theta_{jc}$, and ignores repetitions. The multinomial model ignores absences and counts repetitions. For long documents the multinomial is usually better.

> [!TEACHER NOTE]
> **Burstiness.** A word that appears once in a document is much more likely to appear again: "Obama" is rare, but an article that says it once says it ten times. The multinomial does not know this. The **Dirichlet compound multinomial** draws a fresh $\boldsymbol\theta$ for every document, like Pólya's urn: draw a ball, return it *with a copy*. For a word of average probability $0.1$ and three positions, the multinomial gives $P(0,1,2,3\text{ occurrences})=(0.729,0.243,0.027,0.001)$, and a bursty DCM with $\boldsymbol\alpha=(0.1,0.9)$ gives $(0.827,0.086,0.050,0.039)$. *Usually absent; but if present, then probably repeated.*

**Naive Bayes is a linear classifier.** Take logs of the multinomial model: $\ln p(c\mid\mathbf x)=\ln\pi_c+\sum_jx_j\ln\theta_{jc}+\text{const}$. Linear in the counts, as the exponential-family argument promised.

**Computing it without underflow.** A product of 1,000 probabilities is zero in floating point. Add logs, $b_c=\ln\pi_c+\sum_j\ln p(x_j\mid\theta_{jc})$, and normalize with the log-sum-exp trick of P1.5: $\ln p(c\mid\mathbf x)=b_c-\ln\sum_{c'}e^{b_{c'}}$, where $\ln\sum_{c'}e^{b_{c'}}=B+\ln\sum_{c'}e^{b_{c'}-B}$ and $B=\max_cb_c$.

**Feature selection by mutual information.** Naive Bayes suffers from thousands of irrelevant words. Rank them by $I(X_j;Y)$ (P1.4). For binary features with $\theta_j=\sum_c\pi_c\theta_{jc}$,

$$
I_j=\sum_c\Big[\theta_{jc}\pi_c\ln\frac{\theta_{jc}}{\theta_j}+(1-\theta_{jc})\pi_c\ln\frac{1-\theta_{jc}}{1-\theta_j}\Big]
$$

In our seven messages "offer" carries $0.47$ bits, "sports" and "price" $0.29$, "secret" $0.13$, "is" and "today" only $0.006$. In Murphy's Windows-versus-X newsgroups example the most *probable* words are useless ones like "subject", while the most *informative* are "windows", "microsoft", "dos", "motif".

*How well does it work?* Mitchell reports 20 newsgroups, 1,000 articles each: naive Bayes reached 89% accuracy against 5% by chance, after removing the 100 most frequent words and those that occurred fewer than three times.

### Step 4 — Algorithmic recipe

1. Look at the class sizes. $N_c\gg D$: QDA is possible. Otherwise LDA; if $D\gtrsim N$: RDA or diagonal LDA; if you want few features: shrunken centroids.
2. For text: multinomial naive Bayes with smoothing (tune the pseudo-count), always in the log domain. It is the baseline every text classifier must beat.
3. If the deployment proportions differ from training, correct the bias with $\ln\pi^{\text{new}}_c-\ln\pi^{\text{train}}_c$.
4. Treat probabilities from naive Bayes as scores; calibrate them before using them in a decision (P1.10).

```python
import numpy as np

spam = ["million dollar offer", "secret offer today", "secret is secret"]
ham = ["low price for valued customer", "play secret sports today", "sports is healthy", "low price pizza"]
vocab = sorted({w for d in spam + ham for w in d.split()})
count = lambda docs: np.array([sum(d.split().count(w) for d in docs) for w in vocab])

counts = np.stack([count(spam), count(ham)])                                   # (classes, words)
log_theta = np.log((counts + 1) / (counts.sum(1, keepdims=True) + len(vocab)))  # add-one smoothing
log_prior = np.log(np.array([3, 4]) / 7)

def posterior(message):
    b = log_prior + log_theta @ count([message])
    B = b.max()
    return np.exp(b - (B + np.log(np.exp(b - B).sum())))                       # log-sum-exp

assert abs(posterior("secret offer")[0] - 0.875) < 1e-3
assert abs(posterior("secret price")[0] - 0.439) < 1e-3
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Mitchell |
|---|---|---|---|
| Gaussian classes ⇒ sigmoid | §4.2.1–4.2.2 | §4.2.1–4.2.4 | — |
| Exponential-family generalization | §4.2.4 | §8.6 in passing | — |
| RDA, diagonal LDA, shrunken centroids | — | §4.2.5–4.2.8 | — |
| Naive Bayes | §4.2.3 (short) | §3.5 (fitting, prediction, MI, DCM) | §6.9–6.10 (weather, text, $m$-estimate) |

> [!TEACHER NOTE]
> The same thing appears under different names: Laplace smoothing (Murphy) is an $m$-estimate with uniform $p$ and $m=V$ (Mitchell), which is the posterior mean under a flat Dirichlet prior (Bishop). Also, "LDA" means *linear discriminant analysis* here and *latent Dirichlet allocation* in Part 5.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Overconfident naive Bayes.** Duplicate a feature and its evidence counts twice. In text many words carry the same information, so the posteriors come out as $0.9999$. The ranking of classes often survives; the probabilities do not.
> - **Discarding the $\ln\lvert\boldsymbol\Sigma_c\rvert$ term in QDA.** It is not constant across classes.
> - **Smoothing with $+1$ by reflex.** With a vocabulary of 50,000, add-one gives most of the mass to unseen words. Tune it.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. In LDA, what happens to the boundary as $\pi_1\to1$?
> 2. Naive Bayes with Gaussian features and class-*dependent* variances: is the boundary linear?
>
> **Answers.** (1) $w_0\to\infty$: the boundary moves away through class 0 until everything is assigned to class 1; its orientation does not change. (2) No. $x_j^2$ terms survive with coefficients $\frac1{2\sigma_{j0}^2}-\frac1{2\sigma_{j1}^2}$. It is QDA with diagonal covariances.

---

## P2.6 — Logistic and Softmax Regression

### Step 1 — Intuition

P2.5 took a detour: estimate thousands of numbers describing the classes, then combine them into a few weights $\mathbf w$. Why not learn $\mathbf w$ directly? We know the form of the answer, $p(y=1\mid\mathbf x)=\sigma(\mathbf w^\top\boldsymbol\phi)$. Choose the $\mathbf w$ that makes the observed labels most probable. That is **logistic regression**: a method for *classification*, despite its name.

It is also a neuron: a weighted sum followed by a squashing function. When you understand its gradient, you have understood the last layer of almost every classifier in deep learning.

### Step 2 — Visual mental model

The score $a=\mathbf w^\top\boldsymbol\phi$ is a ramp over the input space. The sigmoid bends the ramp into an S-shaped cliff that rises from 0 to 1. The direction of $\mathbf w$ tells which way the cliff rises; its **length tells how steep** it is. Long $\mathbf w$: a sharp cliff, a very confident classifier. Short $\mathbf w$: a gentle slope, a modest one.

*The loss* for a positive example is $-\ln\sigma(a)$. Far on the correct side it is nearly $0$. On the wrong side it grows like $\lvert a\rvert$: linearly and not quadratically. That is why logistic regression neither punishes points for being "too right" nor panics about outliers.

> [!INTUITION]
> **Reading a weight.** The model says $\ln\frac{p}{1-p}=\mathbf w^\top\boldsymbol\phi$. Increasing $\phi_j$ by one unit, the rest fixed, multiplies the **odds** by $e^{w_j}$. A weight of $0.693$ doubles the odds. It does *not* add a fixed amount to the probability: near $p=\frac12$ the change in $p$ is about $w_j/4$, near 0 or 1 almost nothing.

### Step 3 — Full development

#### The loss

With $\mu_n=\sigma(\mathbf w^\top\boldsymbol\phi_n)$ and $y_n\in\{0,1\}$, one Bernoulli observation has the likelihood $\mu_n^{y_n}(1-\mu_n)^{1-y_n}$. The negative log likelihood is the **binary cross-entropy**:

$$
E(\mathbf w)=-\sum_{n=1}^N\big[y_n\ln\mu_n+(1-y_n)\ln(1-\mu_n)\big]
$$

With labels $\tilde y_n\in\{-1,+1\}$ it takes the compact form $E=\sum_n\ln\!\big(1+e^{-\tilde y_na_n}\big)$, the *log loss* of P1.11.

#### The gradient

> [!MATH]
> **Exit test, part 1.** By the chain rule with $\sigma'=\sigma(1-\sigma)$, for one example:
>
> $$\frac{\partial E_n}{\partial a_n}=\Big[-\frac{y_n}{\mu_n}+\frac{1-y_n}{1-\mu_n}\Big]\mu_n(1-\mu_n)=-y_n(1-\mu_n)+(1-y_n)\mu_n=\mu_n-y_n$$
>
> The ugly denominators cancel. With $\nabla_{\mathbf w}a_n=\boldsymbol\phi_n$,
>
> $$\boxed{\;\nabla E(\mathbf w)=\sum_{n=1}^N(\mu_n-y_n)\boldsymbol\phi_n=\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y)\;}$$

*Error times input.* It is the same formula as in linear regression, where $\mu_n=\mathbf w^\top\boldsymbol\phi_n$. That is no accident; P2.8 explains it. But now $\boldsymbol\mu$ is nonlinear in $\mathbf w$, so setting the gradient to zero has no closed-form solution.

At the optimum, the equation for the bias says $\sum_n\mu_n=\sum_ny_n$: the average predicted probability equals the observed frequency. Without regularization, logistic regression is automatically *calibrated on average* on its training set.

#### The Hessian, and convexity

> [!MATH]
> **Exit test, part 2.** Differentiate again, $\nabla\mu_n=\mu_n(1-\mu_n)\boldsymbol\phi_n$:
>
> $$\boxed{\;\mathbf H=\nabla\nabla E=\sum_n\mu_n(1-\mu_n)\boldsymbol\phi_n\boldsymbol\phi_n^\top=\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi,\qquad\mathbf R=\operatorname{diag}\big(\mu_n(1-\mu_n)\big)\;}$$
>
> For any $\mathbf u$: $\mathbf u^\top\mathbf H\mathbf u=\sum_n\mu_n(1-\mu_n)(\boldsymbol\phi_n^\top\mathbf u)^2\ge0$, since $0<\mu_n<1$. So $\mathbf H\succeq0$ and $E$ is **convex**: every local minimum is global. It is *strictly* convex exactly when $\boldsymbol\Phi$ has full column rank.

Two cautions. Convex does not mean that a minimizer *exists* (see separable data below). And it depends on the loss: with *squared* error, $\frac12(\sigma(w)-1)^2$ has second derivative $-0.037$ at $w=-3$ and $+0.063$ at $w=0$, so it is not convex. Worse, a confidently wrong example ($w\to-\infty$) has nearly zero gradient under squared error and learns nothing. Cross-entropy keeps the gradient close to $1$ there.

#### Newton–Raphson, also known as IRLS

A quadratic was solved by one Newton step. The logistic loss is nearly quadratic near its minimum, so repeat the step: $\mathbf w\leftarrow\mathbf w-\mathbf H^{-1}\nabla E$. Substitute and rearrange:

$$
\mathbf w^{\text{new}}=\mathbf w-(\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y)
=(\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\mathbf R\underbrace{\big(\boldsymbol\Phi\mathbf w-\mathbf R^{-1}(\boldsymbol\mu-\mathbf y)\big)}_{\text{working response }\mathbf z}
$$

This is a **weighted least-squares** problem with targets $\mathbf z$ and weights $R_{nn}=\mu_n(1-\mu_n)$, the variance of the $n$-th label under the model. The weights depend on $\mathbf w$, so recompute and repeat: **iteratively reweighted least squares (IRLS)**. The working response is the label transported to the score axis by the local slope, $z_n=a_n+\frac{y_n-\mu_n}{\mu_n(1-\mu_n)}$. Uncertain points ($\mu\approx\frac12$) get the largest weight.

*By hand.* One weight, no bias, $x=(-2,-1,1,2)$, $y=(0,1,0,1)$. At $w=0$ all $\mu_n=\frac12$: the gradient is $\sum(\frac12-y_n)x_n=-1$ and the Hessian $\frac14(4+1+1+4)=2.5$. The first step gives $w=0.4$.

| Iteration | $w$ | loss | gradient |
|---|---|---|---|
| 0 | $0$ | $2.7726$ | $-1$ |
| 1 | $0.4$ | $2.5682$ | $-0.043$ |
| 2 | $0.41949$ | $2.56781$ | $-2.7\times10^{-4}$ |
| 3 | $0.41962$ | $2.56781$ | $-1\times10^{-8}$ |

The number of correct digits roughly *doubles* each time: quadratic convergence. The price is $O(NM^2+M^3)$ per iteration. Far from the optimum a full step may overshoot, so real implementations add a line search or damping.

#### When $M$ is large: L-BFGS

With a million weights the Hessian has $10^{12}$ entries. **Quasi-Newton** methods learn the curvature from the gradients they compute anyway. After a step $\mathbf s_k=\mathbf w_{k+1}-\mathbf w_k$ the gradient has changed by $\mathbf q_k=\mathbf g_{k+1}-\mathbf g_k$, and any good approximation of the inverse Hessian must satisfy the *secant condition* $\mathbf C_{k+1}\mathbf q_k=\mathbf s_k$. BFGS makes the smallest symmetric change that does so:

$$
\mathbf C_{k+1}=\Big(\mathbf I-\frac{\mathbf s_k\mathbf q_k^\top}{\mathbf q_k^\top\mathbf s_k}\Big)\mathbf C_k\Big(\mathbf I-\frac{\mathbf q_k\mathbf s_k^\top}{\mathbf q_k^\top\mathbf s_k}\Big)+\frac{\mathbf s_k\mathbf s_k^\top}{\mathbf q_k^\top\mathbf s_k}
$$

It stays positive definite as long as $\mathbf q_k^\top\mathbf s_k>0$, which a Wolfe line search guarantees. **L-BFGS** never stores $\mathbf C$; it keeps the last $m\approx20$ pairs $(\mathbf s,\mathbf q)$ and computes $\mathbf C_k\mathbf g_k$ from them in $O(mM)$. For batch problems with a smooth convex loss it is the standard choice. For huge $N$, use stochastic gradients (P2.9).

#### Separable data: the weights run away

Suppose a hyperplane classifies all training points correctly, $\tilde y_n\mathbf w^\top\boldsymbol\phi_n>0$. Replace $\mathbf w$ by $c\,\mathbf w$ and let $c\to\infty$. Every term $\ln(1+e^{-c\,\tilde y_na_n})\to0$. The infimum of the loss is $0$ and is **never attained**: the cliff becomes a vertical step and the classifier becomes infinitely sure.

*By hand.* The same $x$, but now $y=(0,0,1,1)$. Newton gives $w=0,\,1.20,\,2.02,\,2.91,\,3.86,\,4.84,\,5.83,\dots$, soon increasing by about 1 per iteration for ever, while the loss falls as $2.77,\,0.70,\,0.28,\,0.11,\,0.04,\dots$ Meanwhile $\mathbf R\to\mathbf 0$, so the Hessian becomes singular and the software reports numerical errors.

**The remedy is a prior.** With $E_\lambda=E+\frac\lambda2\lVert\mathbf w\rVert^2$,

$$
\nabla E_\lambda=\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y)+\lambda\mathbf w,\qquad\mathbf H_\lambda=\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi+\lambda\mathbf I\succ0
$$

Now a minimizer exists, is unique, and Newton is well behaved. In high dimension ($D\ge N$ in general position) data are *always* separable, so regularization is not an option but a necessity. (Leave the bias unpenalized, as in ridge; a finite solution then needs both classes to be present.)

#### Many classes: softmax regression

$$
\mu_{nk}=\frac{e^{a_{nk}}}{\sum_je^{a_{nj}}},\quad a_{nk}=\mathbf w_k^\top\boldsymbol\phi_n,\qquad E(\mathbf W)=-\sum_n\sum_ky_{nk}\ln\mu_{nk}
$$

with one-hot $\mathbf y_n$. This is the **multiclass cross-entropy**: minus the log probability given to the correct class.

> [!MATH]
> **Softmax derivative.** $\ln\mu_k=a_k-\ln\sum_je^{a_j}$, so $\frac{\partial\ln\mu_k}{\partial a_j}=\delta_{kj}-\mu_j$ and $\frac{\partial\mu_k}{\partial a_j}=\mu_k(\delta_{kj}-\mu_j)$. For one example,
>
> $$\frac{\partial E_n}{\partial a_{nj}}=-\sum_ky_{nk}(\delta_{kj}-\mu_{nj})=-y_{nj}+\mu_{nj}\sum_ky_{nk}=\mu_{nj}-y_{nj}.$$
>
> So $\nabla_{\mathbf w_j}E=\sum_n(\mu_{nj}-y_{nj})\boldsymbol\phi_n$: error times input once more. Differentiating again, block $(k,j)$ of the Hessian is
>
> $$\nabla_{\mathbf w_k}\nabla_{\mathbf w_j}E=\sum_n\mu_{nk}(\delta_{kj}-\mu_{nj})\,\boldsymbol\phi_n\boldsymbol\phi_n^\top.$$
>
> *Positive semidefinite:* for one example and score directions $v_k=\mathbf u_k^\top\boldsymbol\phi_n$, the quadratic form is $\sum_k\mu_kv_k^2-\big(\sum_k\mu_kv_k\big)^2=\operatorname{var}_{k\sim\boldsymbol\mu}[v_k]\ge0$. A variance cannot be negative.

*Worked example.* Scores $(2,1,0.1)$: exponentials $7.389,2.718,1.105$, sum $11.212$, probabilities $(0.659,0.242,0.099)$. If class 1 is correct, the loss is $-\ln0.659=0.417$ and the gradient with respect to the scores is $(-0.341,0.242,0.099)$. It sums to zero: whatever one class gains, the others lose.

**Redundancy.** Adding the same vector to all $\mathbf w_k$ changes nothing, since a common factor cancels. So the unregularized optimum is never unique, and the Hessian is singular in those directions. Either fix $\mathbf w_K=\mathbf 0$ (with $K=2$ this gives exactly the binary model with $\mathbf w=\mathbf w_1-\mathbf w_2$), or let the $\ell_2$ penalty choose: summing the stationarity conditions over $k$ gives $\lambda\sum_k\mathbf w_k=\mathbf 0$, so the penalized solution is the *centred* one.

**Temperature.** $\operatorname{softmax}(\mathbf a/T)$: as $T\to0$ all mass goes to the maximum (hence "soft max"); as $T\to\infty$ it becomes uniform.

#### Andrew Ng's vectorized recipe

> [!COURSERA]
> **Course 1, Week 2.** Examples in **columns**: $\mathbf X\in\mathbb R^{n_x\times m}$, $\mathbf Y\in\mathbb R^{1\times m}$, the bias kept separate, and the cost *averaged*: $J=\frac1m\sum_i\mathcal L(\hat y^{(i)},y^{(i)})$.
>
>     Z  = W.T @ X + b          # (1, m)    all scores at once
>     A  = sigmoid(Z)           # (1, m)    all probabilities
>     dZ = A - Y                # (1, m)    error signal
>     dW = X @ dZ.T / m         # (n_x, 1)  error times input, averaged
>     db = np.sum(dZ) / m
>     W  = W - lr * dW
>     b  = b - lr * db
>
> No loop over examples and none over features. The remaining loop is over iterations. The code name `dZ` means "derivative of $J$ (per example) with respect to `Z`". A $64\times64$ colour picture becomes a column of $64\cdot64\cdot3=12{,}288$ numbers.

<!-- -->

> [!COURSERA]
> **Three habits from the course that prevent hours of debugging.**
>
> - *No rank-1 arrays.* `np.random.randn(5)` has shape `(5,)`; its transpose is itself. Use `(5,1)` and `assert a.shape == (5, 1)`.
> - *Know broadcasting.* `(3,4) + (4,1)` is an error, but `(3,1) + (1,4)` silently gives `(3,4)`. A stray `(m,)` minus `(m,1)` gives an $m\times m$ matrix and no warning.
> - *Normalize the inputs* so that the valley is round and one learning rate suits all directions.
>
> **Course 2, Week 3** generalizes to `softmax(Z)` with `dZ = A - Y`, exactly our gradient. Note that in the hand-written loop of one lecture slide the line `dz = a(1-a)` appears: that is $da/dz$. The derivative of the loss is `dz = a - y`, as the next slides have it.

### Step 4 — Algorithmic recipe

```python
import numpy as np

def sigmoid(z):
    return np.where(z >= 0, 1 / (1 + np.exp(-np.abs(z))), np.exp(-np.abs(z)) / (1 + np.exp(-np.abs(z))))

def cost(W, b, X, Y, lam=0.0):
    """Mean cross-entropy computed from the scores: no log(0), no overflow."""
    Z = W.T @ X + b
    return np.mean(np.logaddexp(0, Z) - Y * Z) + lam / 2 * np.sum(W ** 2)

def gradients(W, b, X, Y, lam=0.0):
    m = X.shape[1]
    Z = W.T @ X + b
    A = sigmoid(Z)
    dZ = A - Y
    return X @ dZ.T / m + lam * W, np.sum(dZ) / m

def fit(X, Y, lr=0.5, n_iter=2000, lam=0.0):
    W, b = np.zeros((X.shape[0], 1)), 0.0       # zeros are fine here: the problem is convex
    for _ in range(n_iter):
        dW, db = gradients(W, b, X, Y, lam)
        W, b = W - lr * dW, b - lr * db
    return W, b

rng = np.random.default_rng(0)
m = 400
Y = (rng.random((1, m)) < 0.5).astype(float)
X = rng.normal(size=(2, m)) + np.array([[1.0], [-0.5]]) * (2 * Y - 1)     # two Gaussian clouds

# Gradient check: always do it once.
W0, b0, eps = rng.normal(size=(2, 1)), 0.3, 1e-6
dW, db = gradients(W0, b0, X, Y, 0.1)
for j in range(2):
    e = np.zeros((2, 1)); e[j] = eps
    numeric = (cost(W0 + e, b0, X, Y, 0.1) - cost(W0 - e, b0, X, Y, 0.1)) / (2 * eps)
    assert abs(numeric - dW[j, 0]) < 1e-7

W, b = fit(X, Y)
accuracy = np.mean((sigmoid(W.T @ X + b) > 0.5) == Y)
assert accuracy > 0.84                          # theory (P2.5): the true weights are (2, -1), bias 0
```

The loss is computed from the *score*: $-y\ln\sigma(a)-(1-y)\ln(1-\sigma(a))=\ln(1+e^a)-ya$. That is why deep-learning libraries want "logits" (`from_logits=True`) and fuse softmax with cross-entropy. For small dense problems use Newton; for medium and large batch problems L-BFGS; for streams SGD.

### Step 5 — Cross-book synthesis

| Topic | Bishop §4.3 | Murphy §8.1–8.3 | Goodfellow §5.7.1 | Ng |
|---|---|---|---|---|
| Loss | cross-entropy error | NLL; also the $\pm1$ form | $-\ln p(y\mid\mathbf x)$ | $J=\frac1m\sum\mathcal L$ |
| Optimizer | IRLS | steepest descent, Newton, IRLS, (L-)BFGS | gradient methods | vectorized gradient descent |
| Classes | softmax, block Hessian | the same, plus $\ell_2$ MAP | softmax units (Part 7) | C2 W3 |
| Warning | separable data | regularize always | saturation | initialization, shapes |

> [!TEACHER NOTE]
> Bishop calls the logistic error function "concave" with a unique minimum. The word must be *convex*; and the minimum is unique only if the design has full rank and exists only if the data are not separable. The next pages of the same book show the separable case, so read the sentence as a slip.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Computing `np.log(sigmoid(z))` for large negative `z` gives `-inf`. Work with scores.
> - Believing that a huge weight means an important feature. It may mean a large *unit*, a rare feature or separable data.
> - Interpreting unregularized softmax weights class by class. Only their *differences* are identified.
> - Averaging or summing the loss without adapting $\lambda$ (the factor $N$ of P2.2 again).

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Two classes, inputs $\mathcal N(\pm\mathbf m,\mathbf I)$, equal priors. What $\mathbf w$ will logistic regression approach with infinite data?
> 2. Why is starting at $\mathbf w=\mathbf 0$ fine here but fatal in a neural network with hidden units?
>
> **Answers.** (1) From LDA: $\mathbf w=\boldsymbol\Sigma^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_0)=2\mathbf m$. In the code above $\mathbf m=(1,-0.5)$, hence $(2,-1)$. (2) The loss is convex and the gradient at 0 differs between features. In a network, identical hidden units receive identical gradients and never become different (Part 7).

---


## P2.7 — The Laplace Approximation and Bayesian Logistic Regression

### Step 1 — Intuition

In P2.3 the Bayesian kept all the lines and got honest error bars, because a Gaussian prior times a Gaussian likelihood is a Gaussian. For logistic regression the likelihood is a product of sigmoids. The posterior has no name and no closed form.

But look at it: with a Gaussian prior, its log is smooth and concave, with a single peak. Near its top every smooth hill looks like a parabola, and *a parabola in the log is a Gaussian*. So climb to the summit, measure the curvature, and replace the hill by the Gaussian with the same summit and the same curvature. That is the **Laplace approximation**. It costs one optimization, which we do anyway, plus one Hessian, which Newton computes anyway.

### Step 2 — Visual mental model

Many S-shaped cliffs are compatible with the data, some steeper, some tilted. Ordinary logistic regression keeps the best one, and *that single cliff is equally steep everywhere*: far from the data it says 0.99999. Average many cliffs of slightly different direction, and near the data they agree, but far away they fan out, some saying 1 and some 0. The average moves toward $\frac12$. **The straight contour lines of the probability spread out like a fan.** This is the classification twin of the opening band in the figure of P2.3.

### Step 3 — Full development

#### The approximation in general

Let $p(\mathbf z)=\frac1Zf(\mathbf z)$ with unknown $Z$. Find a mode, $\nabla f(\mathbf z_0)=\mathbf 0$, and expand the logarithm. The linear term vanishes *because* we are at a mode:

$$
\ln f(\mathbf z)\approx\ln f(\mathbf z_0)-\tfrac12(\mathbf z-\mathbf z_0)^\top\mathbf A(\mathbf z-\mathbf z_0),\qquad\mathbf A=-\nabla\nabla\ln f(\mathbf z)\big|_{\mathbf z_0}
$$

Exponentiate and normalize:

$$
\boxed{\;p(\mathbf z)\approx q(\mathbf z)=\mathcal N(\mathbf z\mid\mathbf z_0,\mathbf A^{-1}),\qquad Z\approx f(\mathbf z_0)\frac{(2\pi)^{M/2}}{\lvert\mathbf A\rvert^{1/2}}\;}
$$

*Example (Bishop's).* $f(z)=e^{-z^2/2}\sigma(20z+4)$. The mode is $z_0=0.078$ and $A=2.54$, so $q=\mathcal N(0.078,\,0.627^2)$. The true mean is $0.673$ and the true standard deviation $0.643$: the width is good, the centre is not, because the density is skewed and Laplace sees only the neighbourhood of the peak. For the normalizer it gives $1.56$ instead of $1.45$.

**When it works.** By the Bernstein–von Mises effect, posteriors of regular models become more Gaussian as $N$ grows, so Laplace improves with data. **When it fails:** skewed or multimodal posteriors (one mode at a time), bounded parameters (transform them first: $\ln\sigma^2$ instead of $\sigma^2$), and modes at a kink or a boundary.

#### From Laplace to BIC

Apply the formula for $Z$ to $f(\boldsymbol\theta)=p(\mathcal D\mid\boldsymbol\theta)p(\boldsymbol\theta)$, whose normalizer is the evidence:

$$
\ln p(\mathcal D)\approx\underbrace{\ln p(\mathcal D\mid\hat{\boldsymbol\theta})}_{\text{best fit}}+\underbrace{\ln p(\hat{\boldsymbol\theta})+\frac M2\ln2\pi-\frac12\ln\lvert\mathbf A\rvert}_{\text{Occam factor}}
$$

> [!MATH]
> **Three steps to BIC.** (i) With a broad prior, $\ln p(\hat{\boldsymbol\theta})$ does not grow with $N$; drop it, and use the MLE for $\hat{\boldsymbol\theta}$. (ii) $\mathbf A=\sum_n\mathbf A_n\approx N\bar{\mathbf A}$ is a sum over examples. (iii) So $\ln\lvert\mathbf A\rvert\approx\ln\lvert N\bar{\mathbf A}\rvert=M\ln N+\ln\lvert\bar{\mathbf A}\rvert$ provided $\bar{\mathbf A}$ has full rank, and the last term is $O(1)$. What remains is
>
> $$\boxed{\;\ln p(\mathcal D)\approx\ln p(\mathcal D\mid\hat{\boldsymbol\theta})-\frac M2\ln N\;}$$

This is the BIC of P1.9, now with its origin visible. It is crude: it counts all parameters as fully determined, whereas P2.3 taught that many are not ($\gamma<M$). It fails when the Hessian is singular (mixtures, neural networks).

#### The posterior in logistic regression

Prior $\mathcal N(\mathbf m_0,\mathbf S_0)$. The negative log posterior is the regularized loss of P2.6, so $\mathbf w_{MAP}$ comes from Newton's method and

$$
q(\mathbf w)=\mathcal N(\mathbf w\mid\mathbf w_{MAP},\mathbf S_N),\qquad\mathbf S_N^{-1}=\mathbf S_0^{-1}+\sum_n\mu_n(1-\mu_n)\boldsymbol\phi_n\boldsymbol\phi_n^\top=\mathbf S_0^{-1}+\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi
$$

Compare with P2.3: $\beta\boldsymbol\Phi^\top\boldsymbol\Phi$ has become $\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi$. *Each example contributes information according to its uncertainty.* Points with $\mu_n\approx\frac12$ teach the most, points with $\mu_n\approx1$ almost nothing.

#### The predictive distribution: moderated output

We want $p(y=1\mid\boldsymbol\phi)=\int\sigma(\mathbf w^\top\boldsymbol\phi)q(\mathbf w)\,d\mathbf w$, an integral over $M$ dimensions. But $\mathbf w$ enters only through the scalar $a=\mathbf w^\top\boldsymbol\phi$, and a linear function of a Gaussian is Gaussian:

$$
p(y=1\mid\boldsymbol\phi)=\int\sigma(a)\,\mathcal N(a\mid\mu_a,\sigma_a^2)\,da,\qquad\mu_a=\mathbf w_{MAP}^\top\boldsymbol\phi,\quad\sigma_a^2=\boldsymbol\phi^\top\mathbf S_N\boldsymbol\phi
$$

One dimension remains. It has no closed form for the sigmoid, but it has one for the **probit** function $\Phi(a)=\int_{-\infty}^a\mathcal N(t\mid0,1)dt$, and the two are nearly the same curve: $\sigma(a)\approx\Phi(\lambda a)$ with $\lambda^2=\pi/8$, chosen so that the slopes at 0 agree ($\frac14=\frac\lambda{\sqrt{2\pi}}$).

> [!MATH]
> **The probit–Gaussian integral without calculus.** Let $a\sim\mathcal N(\mu,\sigma^2)$ and, independently, $t\sim\mathcal N(0,1)$. Then $\Phi(\lambda a)=P(t\le\lambda a\mid a)$, so
>
> $$\int\Phi(\lambda a)\mathcal N(a\mid\mu,\sigma^2)da=P(t\le\lambda a)=P\big(t/\lambda-a\le0\big).$$
>
> $t/\lambda-a$ is Gaussian with mean $-\mu$ and variance $\lambda^{-2}+\sigma^2$. The probability that it is negative is $\Phi\!\left(\frac{\mu}{\sqrt{\lambda^{-2}+\sigma^2}}\right)$. Now translate back with $\Phi(x)\approx\sigma(x/\lambda)$: the argument becomes $\frac{\mu}{\lambda\sqrt{\lambda^{-2}+\sigma^2}}=\frac{\mu}{\sqrt{1+\lambda^2\sigma^2}}$. Hence
>
> $$\boxed{\;p(y=1\mid\boldsymbol\phi)\approx\sigma\big(\kappa(\sigma_a^2)\,\mu_a\big),\qquad\kappa(\sigma^2)=\big(1+\pi\sigma^2/8\big)^{-1/2}\;}$$

How good is it?

| $\mu_a$ | $\sigma_a^2$ | exact | approximation | plug-in $\sigma(\mu_a)$ |
|---|---|---|---|---|
| $1$ | $1$ | $0.697$ | $0.700$ | $0.731$ |
| $2$ | $4$ | $0.775$ | $0.777$ | $0.881$ |
| $4$ | $25$ | $0.774$ | $0.771$ | $0.982$ |

**Moderation.** Since $0<\kappa\le1$, uncertainty always pulls the probability toward $\frac12$. But it never crosses $\frac12$: the *decision* with equal costs is the same as with the plug-in. The Bayesian machinery pays off exactly when you need the probability itself: unequal costs, a reject option, combining with other evidence.

*Worked example: the separable data of P2.6*, $x=(-2,-1,1,2)$, $y=(0,0,1,1)$, prior $\mathcal N(0,1)$. The MLE was infinite. Now $w_{MAP}=1.007$ with variance $0.450$.

| $x$ | plug-in | moderated | exact Bayes |
|---|---|---|---|
| $1$ | $0.732$ | $0.717$ | $0.736$ |
| $3$ | $0.953$ | $0.867$ | $0.898$ |
| $10$ | $0.99996$ | $0.911$ | $0.954$ |

At $x=10$ the plug-in claims odds of 24,000 to 1 after *four* data points. The exact answer is about 21 to 1. The moderated value is somewhat too cautious here, mainly because the true posterior is skewed toward large $w$. The Laplace evidence is $0.1687$ and the exact one $0.1704$: very close.

**Alternatives.** Sample $\mathbf w^{(s)}$ from $q$ and average $\sigma(\mathbf w^{(s)\top}\boldsymbol\phi)$; this also works for softmax. Or avoid the approximation altogether with MCMC or variational bounds (Part 6).

### Step 4 — Algorithmic recipe

1. Find $\mathbf w_{MAP}$ with Newton.
2. Form $\mathbf S_N^{-1}=\mathbf S_0^{-1}+\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi$ and keep its Cholesky factor.
3. For each test point: $\mu_a$, $\sigma_a^2$, then $\sigma(\kappa\mu_a)$.
4. To choose the prior precision, maximize the Laplace evidence, just as in P2.3.

```python
import numpy as np

sigmoid = lambda a: 1 / (1 + np.exp(-a))

def laplace_logistic(Phi, y, alpha=1.0, n_iter=20):
    M = Phi.shape[1]; w = np.zeros(M)
    for _ in range(n_iter):                                      # Newton on the log posterior
        mu = sigmoid(Phi @ w)
        A = alpha * np.eye(M) + (Phi.T * (mu * (1 - mu))) @ Phi
        w = w - np.linalg.solve(A, Phi.T @ (mu - y) + alpha * w)
    mu = sigmoid(Phi @ w)
    return w, np.linalg.inv(alpha * np.eye(M) + (Phi.T * (mu * (1 - mu))) @ Phi)

def moderated(phi, w, S):
    s2 = np.sum((phi @ S) * phi, axis=1)
    return sigmoid(phi @ w / np.sqrt(1 + np.pi * s2 / 8))

Phi = np.array([[-2.], [-1.], [1.], [2.]]); y = np.array([0., 0., 1., 1.])
w, S = laplace_logistic(Phi, y)
assert abs(w[0] - 1.0066) < 1e-3 and abs(S[0, 0] - 0.4497) < 1e-3
assert abs(moderated(np.array([[10.]]), w, S)[0] - 0.911) < 1e-3
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy |
|---|---|---|
| Laplace | §4.4, with the skewed example | §8.4.1, in the language of energies |
| BIC | §4.4.1 | §8.4.2 |
| Bayesian logistic regression | §4.5.1–4.5.2 | §8.4.3–8.4.4, with Monte Carlo alternative |
| In neural networks | §5.7 (Part 8) | — |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> Murphy's Eq. 8.72 says that the moderated probability is always *smaller* than the plug-in one. That holds only for $\mu_a\ge0$. For $\mu_a<0$ it is *larger*. The right statement covers both cases: it is closer to $\frac12$.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. What does Laplace give when the posterior is exactly Gaussian?
> 2. As $x\to\infty$ in the example, what does the moderated probability approach?
>
> **Answers.** (1) The exact answer: the expansion has no higher terms. (2) $\mu_a=wx$ and $\sigma_a^2=sx^2$ (with $s$ the posterior variance), so $\kappa\mu_a\to w\sqrt{8/(\pi s)}=1.0066\cdot\sqrt{8/(\pi\cdot0.4497)}=2.395$ and the probability approaches $0.916$. However far you go, four points never justify certainty.

---

## P2.8 — Generalized Linear Models

### Step 1 — Intuition

You have now seen three times that the gradient is *error times input*: linear regression, logistic regression, softmax. Either this is a miracle or there is a reason. The reason is the exponential family (P1.8), and it lets us build a regression for *any* kind of target: counts, proportions, waiting times, ordered grades.

A **generalized linear model (GLM)** has three parts:

1. a score, $a_n=\mathbf w^\top\boldsymbol\phi_n$;
2. a distribution for the target from the exponential family with mean $\mu_n$;
3. a curve that connects them, $\mu_n=g^{-1}(a_n)$.

### Step 2 — Visual mental model

```
   x ──φ──►  a = wᵀφ  ──g⁻¹──►  μ = E[y|x]  ──ψ──►  θ  ──►  p(y | θ, φ)
             any real           must be in           natural
             number             the legal range      parameter
```

The score can be any real number. A mean often cannot: a probability lies in $(0,1)$, an expected count is positive. The **response function** $g^{-1}$ bends the real line into the legal range; its inverse $g$ is the **link function**. If the link is chosen such that $\theta=a$ (the last two arrows undo each other), it is **canonical**, and the mathematics becomes beautifully simple.

### Step 3 — Full development

#### The family with a dispersion

$$
p(y\mid\theta,\varphi)=\exp\Big[\frac{y\theta-A(\theta)}\varphi+c(y,\varphi)\Big],\qquad\boxed{\;\mathbb E[y]=\mu=A'(\theta),\quad\operatorname{var}[y]=\varphi\,A''(\theta)\;}
$$

Here $\varphi$ is the **dispersion** and $A$ the log-partition function. (The proof is that of P1.8: differentiate $\int p\,dy=1$ once and twice.) Since $A''>0$, $\mu$ is an increasing function of $\theta$ and can be inverted, $\theta=\psi(\mu)$. The **canonical link** is $g=\psi$.

| Target | Distribution | $\theta$ | $A(\theta)$ | $\varphi$ | $\operatorname{var}$ | canonical link $g(\mu)$ | mean |
|---|---|---|---|---|---|---|---|
| real | Gaussian | $\mu$ | $\theta^2/2$ | $\sigma^2$ | $\sigma^2$ | identity | $a$ |
| yes/no | Bernoulli | $\ln\frac\mu{1-\mu}$ | $\ln(1+e^\theta)$ | $1$ | $\mu(1-\mu)$ | logit | $\sigma(a)$ |
| count | Poisson | $\ln\mu$ | $e^\theta$ | $1$ | $\mu$ | log | $e^a$ |
| one of $K$ | categorical | $\ln\mu_k$ (up to a constant) | $\ln\sum_ke^{\theta_k}$ | $1$ | $\operatorname{diag}\boldsymbol\mu-\boldsymbol\mu\boldsymbol\mu^\top$ | log-ratios | softmax |

*Check for Bernoulli:* $\mu^y(1-\mu)^{1-y}=\exp\big[y\ln\frac\mu{1-\mu}+\ln(1-\mu)\big]$, so $\theta=\ln\frac\mu{1-\mu}$ and $A=-\ln(1-\mu)=\ln(1+e^\theta)$. Differentiate: $A'=\sigma(\theta)$ ✓.

#### Why all the gradients look the same

> [!MATH]
> With the canonical link $\theta_n=a_n=\mathbf w^\top\boldsymbol\phi_n$, the negative log likelihood is $E=-\frac1\varphi\sum_n[y_na_n-A(a_n)]+\text{const}$. Therefore
>
> $$\boxed{\;\nabla E=\frac1\varphi\sum_n(\mu_n-y_n)\boldsymbol\phi_n=\frac1\varphi\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y),\qquad\mathbf H=\frac1\varphi\sum_nA''(a_n)\boldsymbol\phi_n\boldsymbol\phi_n^\top=\frac1\varphi\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi\succeq0\;}$$
>
> *One line* proves the gradient formula and convexity for linear, logistic, softmax and Poisson regression together.

Setting the gradient to zero gives $\boldsymbol\Phi^\top\boldsymbol\mu=\boldsymbol\Phi^\top\mathbf y$: at the optimum the model reproduces the observed total of every feature. This is *moment matching* (P1.8).

**With another link** the chain rule leaves an additional factor,

$$
\nabla E=\sum_n\frac{\mu_n-y_n}{\operatorname{var}[y_n]}\,\frac{d\mu_n}{da_n}\,\boldsymbol\phi_n
$$

and the true Hessian depends on $\mathbf y$ and may fail to be positive definite. **Fisher scoring** replaces it by its expectation, $\mathbf H\to\boldsymbol\Phi^\top\operatorname{diag}\!\big(\frac{(d\mu_n/da_n)^2}{\operatorname{var}[y_n]}\big)\boldsymbol\Phi$, which is always positive semidefinite. For canonical links Newton and Fisher scoring coincide. Both take the form of IRLS, and that is why one short program fits every GLM.

#### Poisson regression, by hand and by machine

Counts $y=(1,3,6,16)$ at $x=(0,1,2,3)$ (say, bacteria per hour). Model $\ln\mu=w_0+w_1x$. Newton from $(\ln6.5,\,0)$ gives $(0.764,0.738)\to(0.251,0.843)\to(0.090,0.890)\to(0.079,0.894)$, converged. The fitted means are $(1.08,2.65,6.47,15.81)$. The interpretation is *multiplicative*: every hour multiplies the expected count by $e^{0.894}=2.44$.

With unequal exposure (days observed, population), use an **offset**: $\ln\mu_n=\ln t_n+\mathbf w^\top\boldsymbol\phi_n$. If the counts vary more than a Poisson allows ($\operatorname{var}>\mu$), the error bars are too small; use a dispersion or a negative binomial.

#### Probit regression and random utility

Any cumulative distribution function is a possible response. With $\Phi(a)$ we get **probit regression**. It has a pleasant story: there is a hidden continuous quantity, and we see only its sign.

$$
u_n=\mathbf w^\top\boldsymbol\phi_n+\varepsilon_n,\quad\varepsilon_n\sim\mathcal N(0,1),\quad y_n=\mathbb I(u_n\ge0)\;\Longrightarrow\;p(y_n=1)=P(\varepsilon_n\ge-a_n)=\Phi(a_n)
$$

If the noise is *logistic* instead, the same argument gives logistic regression. In economics $u$ is the difference between the *utilities* of two options: this is the **random utility model**. If each option's utility has independent Gumbel noise, the difference is logistic, and the choice among $K$ options follows the softmax. So *softmax is what a rational chooser with Gumbel noise looks like from the outside.*

| Misclassified by $a=$ | $-2$ | $-4$ | $-6$ |
|---|---|---|---|
| logistic loss | $2.13$ | $4.02$ | $6.00$ |
| probit loss (matched at 0, $\Phi(\sqrt{\pi/8}\,a)$) | $2.25$ | $5.10$ | $9.37$ |

The curves look alike, but in the tails the probit loss grows *quadratically*, so probit is more sensitive to mislabelled points. If you expect wrong labels, model them: $p(y=1\mid\mathbf x)=\epsilon+(1-2\epsilon)\sigma(a)$ limits the loss of any single example to $-\ln\epsilon$.

#### Ordered categories: ordinal probit

"Bad, medium, good" has an order but no distances. Cut the hidden line at thresholds $-\infty=\gamma_0<\gamma_1<\dots<\gamma_C=\infty$:

$$
y_n=c\iff\gamma_{c-1}<u_n\le\gamma_c,\qquad p(y_n=c)=\Phi(\gamma_c-a_n)-\Phi(\gamma_{c-1}-a_n)
$$

Set $\gamma_1=0$ to fix the origin (otherwise the thresholds and the bias can shift together). *Example:* $a=0.5$ and $\gamma=(0,1.5)$ give $\Phi(-0.5)=0.309$, $\Phi(1)-\Phi(-0.5)=0.533$ and $1-\Phi(1)=0.159$. Increase $a$, and the mass moves from "bad" through "medium" to "good". Softmax would ignore the order; squared error would invent distances.

#### Bayesian GLMs, briefly

No conjugate prior helps outside the Gaussian case. Options: Laplace as in P2.7; Gibbs sampling, which is especially easy for probit because the hidden $u_n$ are truncated Gaussians given $\mathbf w$ (Part 6).

### Step 4 — Algorithmic recipe

1. Ask what values the target can take. That chooses the distribution.
2. Use the canonical link unless the domain suggests another.
3. Fit with IRLS (or L-BFGS), with an $\ell_2$ penalty.
4. Check the variance: compare squared residuals with $\operatorname{var}[y_n]$. Overdispersion is the most common failure.
5. Interpret on the scale of the link: differences for identity, odds ratios for logit, rate ratios for log.

```python
import numpy as np

def glm_newton(Phi, y, mean, var, w, n_iter=25):
    """Any canonical-link GLM: pass the response function and the variance function."""
    for _ in range(n_iter):
        mu = mean(Phi @ w)
        w = w - np.linalg.solve((Phi.T * var(mu)) @ Phi, Phi.T @ (mu - y))
    return w

Phi = np.column_stack([np.ones(4), np.arange(4.)])
y = np.array([1., 3., 6., 16.])
w = glm_newton(Phi, y, np.exp, lambda mu: mu, np.array([np.log(y.mean()), 0.]))
assert np.allclose(w, [0.0785, 0.8940], atol=1e-3)
assert np.allclose(Phi.T @ np.exp(Phi @ w), Phi.T @ y)        # moments are matched

w_lin = glm_newton(Phi, y, lambda a: a, np.ones_like, np.zeros(2), n_iter=1)
assert np.allclose(w_lin, np.linalg.lstsq(Phi, y, rcond=None)[0])   # Gaussian: one step
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Goodfellow |
|---|---|---|---|
| GLM | §4.3.6, canonical links | §9.3, dispersion form and table | output units (§6.2.2, Part 7) are GLMs on learned features |
| Probit | §4.3.5, tails and label noise | §9.4, gradient, latent variables, ordinal, multinomial | — |

> [!TEACHER NOTE]
> The phrase to carry into Part 7: *a neural network classifier is a GLM whose basis functions are learned.* Linear output with squared error, sigmoid with binary cross-entropy, softmax with cross-entropy: each pair is a distribution with its canonical link. That is why the output error is always $\boldsymbol\mu-\mathbf y$.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Regressing $\ln y$ with least squares is not Poisson regression. It models $\mathbb E[\ln y]$, not $\ln\mathbb E[y]$, and breaks for $y=0$.
> - "Link" and "response" are inverse to each other, and books and libraries mix them up. The *logit* is the link; the *sigmoid* is the response.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Derive the variance of a Poisson variable from $A(\theta)=e^\theta$.
> 2. Mixed pair: sigmoid output with squared error. Which factor appears in the gradient, and what harm does it do?
>
> **Answers.** (1) $A''=e^\theta=\mu$. (2) $(\mu-y)\,\mu(1-\mu)$: the additional $\mu(1-\mu)$ vanishes when the unit is saturated, even if it is completely wrong.

---

## P2.9 — Online Learning, and Generative versus Discriminative

### Step 1 — Intuition

So far the whole data set was on the table. But mail arrives one message at a time, and a click log never ends. **Online learning**: an example comes, you predict, you pay, you adjust, you forget the example.

The same technique helps with *offline* data that are too many. If the data contain every example twice, the batch gradient does twice the work for the same direction, while an online method simply gets two passes for the price of one. Real data sets are full of near-duplicates.

In the second half of the module we settle a question that has been open since P2.5: to classify, should you describe the classes, or draw the boundary?

### Step 2 — Visual mental model

Batch gradient descent is a careful hiker who surveys the whole valley before each step. Stochastic gradient descent asks *one passer-by* for the way and takes a small step at once. Each answer is wrong, but right on average. Far from the goal the hurried hiker is much faster. Near the goal it staggers around, and must take smaller and smaller steps to come to rest.

### Step 3 — Full development

#### Regret

Without assumptions on how the data arise, how do we judge an online learner? Compare it with the best *fixed* decision in hindsight:

$$
\operatorname{Regret}_T=\sum_{t=1}^Tf_t(\mathbf w_t)-\min_{\mathbf u}\sum_{t=1}^Tf_t(\mathbf u)
$$

If the regret grows slower than $T$, then on average we do as well as if we had known the future. The simplest algorithm achieves it: **online gradient descent**, $\mathbf w_{t+1}=\Pi_{\mathcal W}(\mathbf w_t-\eta\,\mathbf g_t)$ with $\mathbf g_t=\nabla f_t(\mathbf w_t)$, where $\Pi_{\mathcal W}$ projects back onto the allowed convex set.

> [!MATH]
> **Regret of online gradient descent is $O(\sqrt T)$.** Assume convex $f_t$, $\lVert\mathbf g_t\rVert\le G$, and $\lVert\mathbf w_1-\mathbf u\rVert\le B$. Projection never increases the distance to a point $\mathbf u$ of the set, so
>
> $$\lVert\mathbf w_{t+1}-\mathbf u\rVert^2\le\lVert\mathbf w_t-\mathbf u\rVert^2-2\eta\,\mathbf g_t^\top(\mathbf w_t-\mathbf u)+\eta^2\lVert\mathbf g_t\rVert^2.$$
>
> Convexity gives $f_t(\mathbf w_t)-f_t(\mathbf u)\le\mathbf g_t^\top(\mathbf w_t-\mathbf u)$. Solve for that term and sum over $t$; the distances telescope:
>
> $$\operatorname{Regret}_T\le\frac{B^2}{2\eta}+\frac{\eta G^2T}2=BG\sqrt T\quad\text{for }\eta=\frac B{G\sqrt T}.$$
>
> The average regret is at most $BG/\sqrt T\to0$. Notice that *no probability appeared*. The data may even be chosen by an adversary.

#### Stochastic gradient descent

If the examples are random draws and we want to minimize the expected loss, use the same update with a step that decreases:

$$
\mathbf w_{k+1}=\mathbf w_k-\eta_k\nabla f(\mathbf w_k,\mathbf z_k),\qquad\sum_k\eta_k=\infty,\quad\sum_k\eta_k^2<\infty
$$

The **Robbins–Monro** conditions say: the steps must be able to reach any distance, yet the accumulated noise must remain finite. A common schedule is $\eta_k=(\tau_0+k)^{-\kappa}$ with $\kappa\in(\frac12,1]$. Three improvements:

- **Polyak–Ruppert averaging**: report $\bar{\mathbf w}_k=\bar{\mathbf w}_{k-1}+\frac1k(\mathbf w_k-\bar{\mathbf w}_{k-1})$; the staggering averages out.
- **Mini-batches** of about 100: less noise, and they exploit vectorized hardware.
- **A step per parameter** (AdaGrad): $w_j\leftarrow w_j-\eta\frac{g_j}{\tau_0+\sqrt{s_j}}$, $s_j\leftarrow s_j+g_j^2$. Rare features keep a large step, frequent ones calm down. Its descendants (RMSProp, Adam) rule Part 8.

#### LMS and its limit

For linear regression SGD is the **least mean squares** rule, the delta rule of P2.4: $\mathbf w\leftarrow\mathbf w+\eta(y_n-\mathbf w^\top\boldsymbol\phi_n)\boldsymbol\phi_n$.

> [!MATH]
> **How large may $\eta$ be?** Let $\mathbf C=\mathbb E[\boldsymbol\phi\boldsymbol\phi^\top]$ and $\mathbf e_k=\mathbf w_k-\mathbf w^*$. Taking expectations for independent examples, $\mathbb E[\mathbf e_{k+1}]=(\mathbf I-\eta\mathbf C)\,\mathbb E[\mathbf e_k]$. The mean converges exactly if every eigenvalue satisfies $\lvert1-\eta\lambda_i\rvert<1$, that is $0<\eta<2/\lambda_{\max}(\mathbf C)$. The slowest direction needs about $\lambda_{\max}/\lambda_{\min}$ steps, hence the advice to standardize the inputs. (Stability of the *variance* needs a somewhat smaller $\eta$.)

*On the data of P2.1* with $\eta=0.1$ and $\mathbf w=\mathbf 0$, the first pass gives $(0.1,0)\to(0.29,0.19)\to(0.623,0.856)$. After 400 passes with the *constant* step we are at $(0.811,1.547)$, close to the exact $(0.833,1.5)$ but not equal to it, and we never will be: the three examples keep pulling in different directions. Decrease the step, or average.

**Exact online learning exists for this model.** The sequential Bayesian update of P2.3 with a nearly flat prior is **recursive least squares**: $\mathbf w\leftarrow\mathbf w+\beta\mathbf S_n\boldsymbol\phi_n(y_n-\mathbf w^\top\boldsymbol\phi_n)$. The scalar step has become a matrix, the current covariance. A single pass gives exactly $(0.833,1.5)$, at a cost of $O(M^2)$ per example instead of $O(M)$.

**Online logistic regression** is the same with $\mu_n=\sigma(a_n)$: $\mathbf w\leftarrow\mathbf w-\eta(\mu_n-y_n)\boldsymbol\phi_n$. Replace $\mu_n$ by the hard decision, and you have the **perceptron** again. The perceptron is SGD that has lost its sense of proportion.

#### Generative versus discriminative

Both roads lead to $p(y=1\mid\mathbf x)=\sigma(\mathbf w^\top\mathbf x+w_0)$. LDA maximizes the *joint* likelihood $\prod_np(\mathbf x_n,y_n)$; logistic regression the *conditional* $\prod_np(y_n\mid\mathbf x_n)$. The same function class with different estimates.

Logistic regression assumes less. The generative model implies a linear log odds, but linear log odds do not imply Gaussian classes (Poisson classes also give them). So:

- **If the generative assumption is right**, it is extra information, and LDA needs fewer examples. In Efron's classical analysis (1975), logistic regression is typically only between one half and two thirds as efficient when the classes really are Gaussian.
- **If it is wrong**, LDA converges to the wrong line, and logistic regression to the best line there is.

> [!KEY]
> **Ng and Jordan (2002).** Let the pair be naive Bayes and logistic regression with $p$ features. (1) As $N\to\infty$, logistic regression has an error no larger than naive Bayes. (2) But naive Bayes approaches *its own* limit after $O(\log p)$ examples, while logistic regression needs $O(p)$. So the curves may cross: *generative wins the sprint, discriminative wins the marathon.*
>
> *Why the logarithm?* Naive Bayes estimates $2p$ frequencies independently. By Hoeffding (P1.12) one of them is wrong by more than $\epsilon$ with probability at most $2e^{-2N\epsilon^2}$ and *any* of them with at most $4pe^{-2N\epsilon^2}$. To keep this small, $N\propto\ln p$ suffices. Logistic regression must fit $p$ interacting weights, and its VC dimension is $p+1$ (P1.12).

I simulated both cases: 30 binary features, 10 of them informative, 60 repetitions, average test error.

| $N$ | 20 | 50 | 100 | 300 | 1000 | 5000 |
|---|---|---|---|---|---|---|
| *Features independent given the class* | | | | | | |
| naive Bayes | **0.290** | **0.231** | **0.200** | **0.177** | 0.172 | 0.172 |
| logistic regression | 0.351 | 0.309 | 0.266 | 0.191 | 0.173 | 0.173 |
| *Ten features are near-copies of an informative one* | | | | | | |
| naive Bayes | **0.316** | 0.320 | 0.312 | 0.334 | 0.341 | 0.343 |
| logistic regression | 0.339 | **0.297** | **0.251** | **0.195** | **0.175** | **0.173** |

In the first case naive Bayes learns three to five times faster and both end at the same place. In the second it counts the same evidence eleven times and gets stuck at twice the achievable error, whatever $N$.

| Consideration | Generative (LDA, naive Bayes) | Discriminative (logistic) |
|---|---|---|
| Fitting | counting and averaging | convex optimization |
| Adding a class | fit only the new class | retrain everything |
| Missing features at test time | integrate them out | no principled answer |
| Unlabelled data | usable (Part 11) | hard to use |
| Clever feature transformations | dangerous: new features are dependent | **free**: any $\boldsymbol\phi(\mathbf x)$ |
| Quality of probabilities | often extreme | usually better calibrated |
| Changed class proportions | adjust the prior | adjust the bias |
| Run "backwards" (class → input) | yes | no |

#### Missing features

First ask *why* a value is missing. **MCAR** (missing completely at random): a tube was dropped. **MAR**: the missingness depends only on what is observed. **NMAR**: it depends on the missing value itself, for instance high earners who do not state their income. Then the mechanism itself must be modelled; no trick saves you.

Under MCAR or MAR, *a generative model has the answer at test time*: marginalize. For naive Bayes simply omit the factor: $p(c\mid\mathbf x_{\text{obs}})\propto\pi_c\prod_{j\in\text{obs}}p(x_j\mid c)$, because the missing factor integrates to one. For LDA, delete the rows and columns of $\boldsymbol\mu_c,\boldsymbol\Sigma$ of the missing features (a marginal of a Gaussian is a Gaussian) and compute the weights anew. With missing values during *training*, use EM (Part 5). For logistic regression there is no model of $\mathbf x$. In practice one imputes the value and adds a "was missing" indicator, but it is a repair and not a theory.

**A hybrid.** Fisher's projection to $K-1$ dimensions followed by a flexible generative classifier often combines the advantages. *Heteroscedastic* LDA extends the projection to class covariances that differ, and has long been used in speech recognition.

### Step 4 — Algorithmic recipe

1. Shuffle the data. Choose the step size on a small subsample.
2. Use mini-batches, a decreasing step, and average the last iterates.
3. For a stream: predict *first*, then update; the running loss is an honest test error.
4. Few examples or missing features: start generative. Many examples or invented features: discriminative. When in doubt, plot both learning curves.

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Mitchell | Ng |
|---|---|---|---|---|
| Online gradient | §3.1.3 (LMS) | §8.5 (regret, SGD, LMS, perceptron) | §4.4.3.3 (stochastic approximation) | mini-batches in C2 W2 (Part 8) |
| Generative vs. discriminative | §1.5.4, §4.3 | §8.6, full list and missing data | §6.9–6.10 (naive Bayes in practice) | — |

> [!TEACHER NOTE]
> Bishop prefers the discriminative road when $\mathbf x$ has high dimension, because of the parameter count. Murphy gives a balanced list. Mitchell celebrates naive Bayes. They do not contradict each other: they look at different points of the learning curve.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Feeding sorted data (all class 0, then all class 1) to SGD.
> - Comparing generative and discriminative models at a single $N$ and declaring a winner for ever.
> - Filling missing values with 0 and forgetting that 0 is a value.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Which $\kappa$ in $\eta_k=k^{-\kappa}$ satisfy Robbins–Monro?
> 2. You add $x_1x_2$ and $x_1^2$ to the features. Good for LDA? For logistic regression?
>
> **Answers.** (1) $\sum k^{-\kappa}=\infty$ requires $\kappa\le1$; $\sum k^{-2\kappa}<\infty$ requires $\kappa>\frac12$. (2) They are certainly not jointly Gaussian with $x_1,x_2$, so the LDA assumption is broken. Logistic regression does not care: it makes no assumption about the distribution of the inputs.

---


## P2.10 — Extensions: Many Tasks, Mixed Models, and Ranking

### Step 1 — Intuition

Three situations that the plain GLM does not cover, although a weighted sum is still enough:

- **Many small related problems.** A spam filter for a million users. Each has different taste, and most have marked only a handful of messages. One filter for all is wrong; a million separate filters have too little data.
- **Repeated measurements.** Five blood tests from the same patient are not five independent observations.
- **The output is an order.** A search engine does not need to know *how* relevant page 7 is, only that page 3 belongs above it.

The first two have the same solution: *let the weights themselves come from a distribution and learn that distribution*. It is the hierarchical Bayes of P1.9, applied to regression.

### Step 2 — Visual mental model

```
                 w*   the taste of humankind
             ╱    │    ╲
          w₁      w₂      w₃  …   personal taste = w* + a personal deviation
          │       │        │
       3 mails  4000 mails  0 mails
          │       │        │
      close to   almost    exactly
        w*     independent   w*
```

Everybody hangs from the common centre on a rubber band. Many data stretch the band; no data, and you sit at the centre. *New users get a sensible filter on the first day, and heavy users get their own.*

### Step 3 — Full development

#### Hierarchical Bayes for multi-task learning

For task (user) $j$ with examples $(\mathbf x_{ij},y_{ij})$:

$$
\mathbb E[y_{ij}\mid\mathbf x_{ij}]=g^{-1}(\mathbf w_j^\top\mathbf x_{ij}),\qquad\mathbf w_j\sim\mathcal N(\mathbf w_*,\sigma_j^2\mathbf I),\qquad\mathbf w_*\sim\mathcal N(\boldsymbol\mu,\sigma_*^2\mathbf I)
$$

The tasks are independent *given* $\mathbf w_*$. Since $\mathbf w_*$ is unknown, evidence flows from one task to another through it: tasks **borrow statistical strength**. $\sigma_j^2$ says how far task $j$ may deviate. It can be chosen by cross-validation per group, or learned with empirical Bayes; choosing it by maximizing the joint posterior is a trap, because $\sigma_j\to0$ with $\mathbf w_j=\mathbf w_*$ makes the density infinite.

*How strongly does it shrink?* In the simplest case, a personal mean with $n$ observations of variance $\sigma^2$ and $\tau^2$ the variance between persons, the posterior mean (P1.7) is

$$
\hat w_j=B_n\,\bar y_j+(1-B_n)\,w_*,\qquad B_n=\frac n{n+\sigma^2/\tau^2}
$$

With $\sigma^2/\tau^2=4$: one observation gets weight $0.2$, four get $0.5$, a hundred get $0.96$. This is the James–Stein shrinkage of P1.10, now with a purpose.

> [!MATH]
> **A trick that needs no new software (feature augmentation).** Write $\mathbf w_j=\mathbf w_*+\mathbf v_j$ and take $\boldsymbol\mu=\mathbf 0$. The negative log prior becomes $\frac{\lVert\mathbf w_*\rVert^2}{2\sigma_*^2}+\sum_j\frac{\lVert\mathbf v_j\rVert^2}{2\sigma_j^2}$, and the score is
>
> $$\mathbf w_j^\top\mathbf x=\mathbf w_*^\top\mathbf x+\mathbf v_j^\top\mathbf x=(\mathbf w_*,\mathbf v_1,\dots,\mathbf v_J)^\top(\mathbf x,\mathbf 0,\dots,\underbrace{\mathbf x}_{\text{slot }j},\dots,\mathbf 0).$$
>
> So copy every feature twice, once in a shared slot and once in a personal one, and run *ordinary* $\ell_2$-regularized logistic regression. For spam: the feature "viagra" is accompanied by "viagra & user 1234". The learner decides which copy carries the weight. With hashing the long vector never needs to be stored.

**Domain adaptation** is the same with "task" replaced by "source": train a parser on newspaper text, adapt it to e-mail. The copy trick is known there as "frustratingly easy domain adaptation". It is supervised adaptation: some labels from the target domain are required.

**Other priors.** If tasks come in clusters, sharing one centre causes **negative transfer**: pulling a user towards people with the opposite taste. Use a mixture of centres. If all tasks use the same few features, put a group-sparse prior across tasks (P2.11).

#### Generalized linear mixed models

Now a statistician's version. Observations $i$ in groups $j$ (patients, schools):

$$
g\big(\mathbb E[y_{ij}\mid\boldsymbol\beta,\mathbf b_j]\big)=\underbrace{\boldsymbol\phi_{ij}^\top\boldsymbol\beta}_{\text{fixed effects}}+\underbrace{\mathbf z_{ij}^\top\mathbf b_j}_{\text{random effects}},\qquad\mathbf b_j\sim\mathcal N(\mathbf 0,\boldsymbol\Omega)
$$

*Fixed* means shared by all, *random* means drawn anew for each group. In Bayesian eyes both are unknown, and the only difference is the level of the hierarchy.

*What a random intercept does.* Take $y_{ij}=\boldsymbol\phi_{ij}^\top\boldsymbol\beta+b_j+\varepsilon_{ij}$ with variances $\tau^2$ and $\sigma^2$. Two measurements on the same person share $b_j$, so

$$
\operatorname{cov}(y_{ij},y_{kj})=\tau^2,\qquad\operatorname{corr}=\frac{\tau^2}{\tau^2+\sigma^2}\quad(i\ne k)
$$

the **intraclass correlation**. Ignore it, and you believe you have many independent observations when you have a few people measured many times: your error bars are too small.

*Murphy's example:* spinal bone density of girls and young women from four ethnic groups, a few measurements per person at different ages. The model has a smooth curve for age, an effect per ethnic group and a random intercept per person. It separates three questions: how density develops with age, how groups differ, and how individuals vary.

*Computation.* The random effects must be integrated out. For Gaussian targets this is exact; for other targets one uses quadrature, Laplace, variational methods or MCMC. **Generalized estimating equations (GEE)** avoid the integral and estimate only the population curve.

> [!TEACHER NOTE]
> **Two different questions, two different slopes.** In a logistic model with a random intercept, $\boldsymbol\beta$ describes the effect *for one person*. The effect *averaged over the population* is smaller. We have already computed by how much: averaging a sigmoid over a Gaussian multiplies the score by $\kappa(\tau^2)=(1+\pi\tau^2/8)^{-1/2}$ (P2.7). Neither number is wrong; decide whether you advise a patient or a ministry.

#### Learning to rank

For a query $q$ and documents $d_1,\dots,d_m$, form feature vectors $\boldsymbol\phi(q,d)$: word matches, language-model score, PageRank, clicks. A classic feature is the smoothed query likelihood, $\prod_ip(q_i\mid d)$ with $p(t\mid d)=(1-\lambda)\frac{\mathrm{TF}(t,d)}{\mathrm{LEN}(d)}+\lambda\,p(t\mid\text{background})$. It is the same smoothing idea as in P2.5. Then learn a score $s(\mathbf x)=\mathbf w^\top\boldsymbol\phi$ and sort by it.

**Pointwise.** Predict the relevance grade of each document alone, with ordinal regression (P2.8). Simple, but it does not know that only the *order within one query* matters, and that the top matters most.

**Pairwise.** People are better at comparing than at grading. For a pair in which $j$ should be above $k$, **RankNet** sets

$$
p(j\succ k)=\sigma(s_j-s_k),\qquad L_{jk}=\ln\big(1+e^{-(s_j-s_k)}\big),\qquad\nabla_{\mathbf w}L_{jk}=-\sigma(s_k-s_j)\,(\boldsymbol\phi_j-\boldsymbol\phi_k)
$$

Look at it: this is *logistic regression without a bias on the difference vectors* $\boldsymbol\phi_j-\boldsymbol\phi_k$. Replace the log loss by the hinge, $\max(0,1-(s_j-s_k))$, and you have **RankSVM**. *Example:* scores $1.5$ and $2.0$, but the first should win: $p=\sigma(-0.5)=0.378$, loss $0.974$, and the gradient pushes $\mathbf w$ toward $\boldsymbol\phi_j-\boldsymbol\phi_k$ with strength $0.622$. (In the original RankNet $s$ is a neural network; the loss is the same.)

**Listwise.** Model the entire permutation. **Plackett–Luce**: choose the top item with a softmax over all, then the next with a softmax over the rest, and so on:

$$
p(\pi\mid\mathbf s)=\prod_{j=1}^m\frac{s_{\pi(j)}}{\sum_{u=j}^ms_{\pi(u)}},\qquad s_i>0,\;\text{e.g. }s_i=e^{\mathbf w^\top\boldsymbol\phi_i}
$$

*Example:* strengths $(3,2,1)$: $p(ABC)=\frac36\cdot\frac23\cdot\frac11=\frac13$. There are $m!$ permutations, so **ListNet** compares only the *first choice*: the cross-entropy between the softmax of the true relevance and the softmax of the scores, $-\sum_ip^{\text{true}}_i\ln p_i(\mathbf s)$. It is multiclass logistic regression in which the "classes" are the documents.

**How to measure a ranking.**

| Metric | Definition | Idea |
|---|---|---|
| MRR | mean of $1/(\text{rank of the first relevant result})$ | one good answer suffices |
| Precision@$k$ | fraction of relevant results in the top $k$ | the first page |
| MAP | mean over queries of $\mathrm{AP}=\frac{\sum_kP@k\cdot\mathbb I[k\text{ relevant}]}{\#\text{relevant}}$ | rewards early hits, binary relevance |
| NDCG@$k$ | $\mathrm{DCG}/\mathrm{DCG}_{\text{ideal}}$ with $\mathrm{DCG}=r_1+\sum_{i\ge2}\frac{r_i}{\log_2i}$ | graded relevance, discounted by position |
| Kendall's $\tau$ | (agreeing − disagreeing pairs)/(all pairs) | compares two orders |

*AP by hand:* relevance pattern $(1,0,1,0,1)$: precision at the hits is $1,\frac23,\frac35$, mean $0.756$.
*NDCG by hand:* grades $(3,2,3,0,1,2)$: $\mathrm{DCG}=3+\frac2{1}+\frac3{1.585}+0+\frac1{2.322}+\frac2{2.585}=8.097$. The ideal order $(3,3,2,2,1,0)$ has $8.693$, so $\mathrm{NDCG}=0.931$. The other common form, $\sum_i\frac{2^{r_i}-1}{\log_2(1+i)}$, gives $0.949$ for the same list. *Always say which one you use.*

The metrics are piecewise constant in $\mathbf w$: their gradient is zero almost everywhere, the problem of the 0–1 loss again. Hence the smooth surrogates above. Weighting the pairs by how much swapping them would change the metric brings training closer to the goal.

### Step 4 — Algorithmic recipe

1. Many tasks: fit the pooled model first; add the personal copies of the features with a stronger penalty; tune the ratio of the two penalties.
2. Grouped data: add at least a random intercept, and split train and test **by group**.
3. Ranking: build difference vectors only within a query; fit logistic regression without intercept; evaluate NDCG on held-out *queries*.

### Step 5 — Cross-book synthesis

| Topic | Source | Continued in |
|---|---|---|
| Multi-task, personalization, domain adaptation | Murphy §9.5 | hard parameter sharing in networks (Goodfellow §7.7, Part 8), transfer learning (Part 11) |
| Mixed models, GEE | Murphy §9.6 | latent-variable models (Part 5) |
| Learning to rank | Murphy §9.7 | support vector machines (Part 3) |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - Splitting at random when one patient has several rows. The model recognizes the patient, and the test score is a fiction.
> - Building pairs across queries. "Relevant for query A" and "irrelevant for query B" cannot be compared.
> - Forcing unrelated tasks to share. Check that the pooled prior helps the *worst* tasks too.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. What do $\sigma_j\to0$ and $\sigma_j\to\infty$ mean for a personalized filter?
> 2. Why has RankNet no bias term?
>
> **Answers.** (1) One common filter; completely separate filters. (2) A bias is the same for both documents and cancels in $s_j-s_k$.

---

## P2.11 — Sparse Linear Models

### Step 1 — Intuition

Twenty thousand genes, sixty patients. Almost certainly only a few genes matter, but which? We want weights that are **exactly zero** for the rest. Three reasons:

- **interpretation**: a list of twelve genes can be tested in a laboratory; 20,000 small numbers cannot;
- **statistics**: when $D\gg N$, the assumption "few matter" is what makes learning possible;
- **cost**: features with zero weight need not be measured, stored or multiplied.

The direct approach, trying all subsets, dies at $2^D$. The great discovery of this module is that a tiny change in ridge, replacing squares by absolute values, performs selection and estimation *in a single convex problem*.

### Step 2 — Visual mental model

![Geometric Comparison of L1 Lasso vs L2 Ridge Regularization](figures/fig05_ridge_vs_lasso.png)

Both panels minimize the same squared error (elliptical contours around the least-squares solution) within a budget. Inflate the ellipse until it touches the allowed region.

- **Right, $\ell_2$:** the region is a smooth ball. It has no special places. The ellipse touches it somewhere, almost surely with *both* coordinates nonzero. Shrunken, but dense.
- **Left, $\ell_1$:** the region is a diamond with **corners on the axes**. Corners stick out, so the ellipse tends to hit one first. At a corner a coordinate is *exactly* zero.

> [!INTUITION]
> **Think of the slope at zero.** Near zero the ridge penalty $\frac\lambda2w^2$ is flat: reducing $w$ from $0.01$ to $0$ earns practically nothing, so nobody bothers. The lasso penalty $\lambda\lvert w\rvert$ has slope $\lambda$ *all the way down*. A weak feature pays full price for its last crumb, and if the data do not pay at least $\lambda$ for it, it goes to zero and stays there.

And the map of the whole family:

```mermaid
flowchart LR
    Q["<b>What do you believe<br/>about the weights?</b>"]
    Q -->|"all small,<br/>none exactly zero"| L2["<b>L2 Ridge</b><br/>dense, stable<br/>closed form"]
    Q -->|"few matter"| L1["<b>L1 Lasso</b><br/>exact zeros<br/>convex, biased"]
    L2 --> EN["<b>Elastic Net</b><br/>L1 + L2<br/>keeps correlated groups"]
    L1 -->|"correlated features,<br/>or D larger than N"| EN
    L1 -->|"features come in<br/>known blocks"| GL["<b>Group Lasso</b><br/>whole blocks on or off"]
    L1 -->|"neighbours<br/>are equal"| FL["<b>Fused Lasso</b><br/>piecewise constant"]
    L1 -->|"less bias on<br/>large weights"| AL["<b>Adaptive / Bridge</b><br/>non-convex, sparser"]
    EN --> ARD["<b>ARD</b><br/>one learned precision<br/>per weight, no grid search"]
    GL --> ARD
    AL --> ARD

    classDef q fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef cvx fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef non fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef bay fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class Q q
    class L2,L1,EN,GL,FL cvx
    class AL non
    class ARD bay
```

### Step 3 — Full development

> [!PITFALL]
> **Our convention.** Throughout, the lasso is $\frac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda\lVert\mathbf w\rVert_1$. Murphy uses $\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda'\lVert\mathbf w\rVert_1$, so $\lambda'=2\lambda$. scikit-learn uses $\frac1{2N}\lVert\cdot\rVert^2+\alpha\lVert\mathbf w\rVert_1$, so $\alpha=\lambda/N$.

#### The ideal: Bayesian variable selection

Let $\gamma_j\in\{0,1\}$ say whether feature $j$ is relevant. We want $p(\boldsymbol\gamma\mid\mathcal D)$. The **spike-and-slab** prior is

$$
p(\boldsymbol\gamma)=\pi_0^{\lVert\boldsymbol\gamma\rVert_0}(1-\pi_0)^{D-\lVert\boldsymbol\gamma\rVert_0},\qquad p(w_j\mid\gamma_j)=\begin{cases}\delta_0(w_j)&\gamma_j=0\quad\text{(spike)}\\\mathcal N(w_j\mid0,\sigma_w^2)&\gamma_j=1\quad\text{(slab)}\end{cases}
$$

where $\lVert\boldsymbol\gamma\rVert_0$ counts the nonzeros and $\pi_0$ is the probability of being relevant. Taking logs, each relevant feature costs $\ln\frac{1-\pi_0}{\pi_0}$. For a very wide slab the MAP problem becomes

$$
\min_{\mathbf w}\;\tfrac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda_0\lVert\mathbf w\rVert_0
$$

**$\ell_0$ regularization**: a flat fee per feature. (BIC is the special case $\lambda_0=\frac{\sigma^2}2\ln N$.) It says exactly what we mean, but it is discontinuous and has $2^D$ candidates.

*Which summary?* The single most probable subset may have tiny probability. In Murphy's example with $D=10$ (1024 models) the posterior is spread over many similar subsets. The **marginal inclusion probabilities** $p(\gamma_j=1\mid\mathcal D)$ are more robust; taking all with probability above $\frac12$ gives the *median model*.

*Searching.* Greedy methods: forward selection; **orthogonal least squares** (add the feature that reduces the error most after refitting); **orthogonal matching pursuit** (add the feature most correlated with the residual, $\operatorname{argmax}_j\lvert\mathbf x_j^\top\mathbf r\rvert$, then refit); **matching pursuit** (no refit); backward deletion. Or stochastic search with MCMC (Part 6).

#### The convex relaxation: the lasso

Replace the count by $\sum_j\lvert w_j\rvert$, the closest convex relative of $\ell_0$:

$$
\hat{\mathbf w}=\arg\min_{\mathbf w}\tfrac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda\lVert\mathbf w\rVert_1
$$

It is MAP with a **Laplace prior** $p(w_j)=\frac1{2b}e^{-\lvert w_j\rvert/b}$ and $\lambda=\sigma^2/b$. By Lagrangian duality (P1.6) it equals least squares under $\lVert\mathbf w\rVert_1\le t$: the diamond of the figure.

*Why $\ell_1$?* Among the balls $\sum\lvert w_j\rvert^q\le t$, corners on the axes need $q\le1$, and convexity needs $q\ge1$. **Only $q=1$ has both.**

#### Optimality: the subdifferential

$\lvert w\rvert$ has no derivative at 0. Use the set of all slopes of lines that touch the graph from below (P1.6):

$$
\partial\lvert w\rvert=\begin{cases}\{-1\}&w<0\\ [-1,1]&w=0\\\{+1\}&w>0\end{cases}
$$

A convex function is minimal where $0$ belongs to its subdifferential. Isolate one coordinate. With the partial residual $\mathbf r_{-j}=\mathbf y-\mathbf X_{-j}\mathbf w_{-j}$, define

$$
a_j=\lVert\mathbf x_j\rVert^2,\qquad c_j=\mathbf x_j^\top\mathbf r_{-j}
$$

$c_j$ measures how much feature $j$ correlates with what the *others* leave unexplained. The objective in $w_j$ alone is $\frac12a_jw_j^2-c_jw_j+\lambda\lvert w_j\rvert+\text{const}$.

> [!MATH]
> **Exit test, part 3: soft thresholding.** Optimality: $0\in a_jw_j-c_j+\lambda\,\partial\lvert w_j\rvert$. Three cases.
>
> - $w_j>0$: $a_jw_j=c_j-\lambda$. Consistent only if $c_j>\lambda$.
> - $w_j<0$: $a_jw_j=c_j+\lambda$. Consistent only if $c_j<-\lambda$.
> - $w_j=0$: $c_j\in[-\lambda,\lambda]$. **A whole interval of data leads to exactly zero.**
>
> $$\boxed{\;\hat w_j=\frac{\operatorname{soft}(c_j,\lambda)}{a_j},\qquad\operatorname{soft}(c,\lambda)=\operatorname{sign}(c)\,(\lvert c\rvert-\lambda)_+\;}$$
>
> *And ridge?* $a_jw_j-c_j+\lambda w_j=0$ gives $\hat w_j=\frac{c_j}{a_j+\lambda}$, which is zero only if $c_j$ is *exactly* zero: an event of probability zero for continuous data. That is the complete answer. Geometrically: at a corner of the diamond a whole *cone* of gradient directions is balanced; at a point of the smooth ball only one direction is.

In full: $\hat{\mathbf w}$ is optimal if and only if $\mathbf x_j^\top(\mathbf y-\mathbf X\hat{\mathbf w})=\lambda\operatorname{sign}(\hat w_j)$ for the active features and $\lvert\mathbf x_j^\top(\mathbf y-\mathbf X\hat{\mathbf w})\rvert\le\lambda$ for the others. *All selected features have equal correlation $\lambda$ with the residual; no unselected feature has more.* Always verify your solver with this. At $\hat{\mathbf w}=\mathbf 0$ it says that everything is zero when

$$
\lambda\ge\lambda_{\max}=\max_j\lvert\mathbf x_j^\top\mathbf y\rvert=\lVert\mathbf X^\top\mathbf y\rVert_\infty
$$

#### Four ways to treat a coefficient

If $\mathbf X^\top\mathbf X=\mathbf I$, all coordinates separate, and everything is a function of the least-squares coefficient $z$:

| $\lambda=1$ | Rule | $z=3$ | $z=-2$ | $z=0.8$ | $z=0.3$ |
|---|---|---|---|---|---|
| Least squares | $z$ | $3$ | $-2$ | $0.8$ | $0.3$ |
| Ridge | $\frac z{1+\lambda}$ | $1.5$ | $-1$ | $0.4$ | $0.15$ |
| Lasso | $\operatorname{soft}(z,\lambda)$ | $2$ | $-1$ | $0$ | $0$ |
| Best subset | $z\,\mathbb I(\lvert z\rvert>\sqrt{2\lambda_0})$ | $3$ | $-2$ | $0$ | $0$ |
| Elastic net ($\lambda_1=\lambda_2=1$) | $\frac{\operatorname{soft}(z,\lambda_1)}{1+\lambda_2}$ | $1$ | $-0.5$ | $0$ | $0$ |

Ridge *divides*, lasso *subtracts*, best subset *keeps or kills*. The price of the lasso is visible: the large coefficient $3$ also loses $1$. The lasso is **biased** on the features that it keeps. A simple cure is **debiasing**: let the lasso select, then refit the selected features with ordinary least squares.

Goodfellow §7.1.2 reaches the same formula with a quadratic approximation around the unregularized optimum $\mathbf w^*$ with diagonal Hessian: $w_i=\operatorname{sign}(w^*_i)\max\big(\lvert w^*_i\rvert-\frac\alpha{H_{ii}},0\big)$ for $\ell_1$, against $\frac{H_{ii}}{H_{ii}+\alpha}w_i^*$ for $\ell_2$. So the same reasoning holds locally for neural networks.

#### Algorithm 1: coordinate descent

Cycle over the coordinates and apply the boxed formula. Each update is exact, and with a maintained residual it costs $O(N)$. It converges to the global optimum because the non-smooth part is *separable*. (For non-separable kinks, such as the fused lasso, coordinate descent can get stuck.) With **warm starts** along a decreasing sequence of $\lambda$ this is the method of the popular package glmnet.

*By hand.* $\mathbf x_1=(1,0)$, $\mathbf x_2=(\frac12,\frac{\sqrt3}2)$, $\mathbf y=(3,1)$, $\lambda=1$. So $a_j=1$, $\mathbf x_1^\top\mathbf x_2=\frac12$, $\mathbf X^\top\mathbf y=(3,2.366)$.

| Sweep | $w_1=\operatorname{soft}(3-\frac12w_2,1)$ | $w_2=\operatorname{soft}(2.366-\frac12w_1,1)$ |
|---|---|---|
| 1 | $2$ | $0.366$ |
| 2 | $1.817$ | $0.458$ |
| 3 | $1.771$ | $0.480$ |
| $\infty$ | $1.756$ | $0.488$ |

Check: the correlations with the final residual are $(1,1)=\lambda$ ✓. Least squares would give $(2.42,1.15)$.

#### Algorithm 2: LARS and the path

> [!MATH]
> **The path is piecewise linear.** On an interval of $\lambda$ on which the active set $\mathcal A$ and the signs $\mathbf s$ do not change, the optimality condition $\mathbf X_{\mathcal A}^\top(\mathbf y-\mathbf X_{\mathcal A}\mathbf w_{\mathcal A})=\lambda\mathbf s$ gives
>
> $$\mathbf w_{\mathcal A}(\lambda)=(\mathbf X_{\mathcal A}^\top\mathbf X_{\mathcal A})^{-1}(\mathbf X_{\mathcal A}^\top\mathbf y-\lambda\mathbf s),$$
>
> a straight line in $\lambda$. So it suffices to find the *kinks*, where a feature enters or leaves.

**LARS** walks along the kinks. Start with $\mathbf w=\mathbf 0$ and the feature that is most correlated with $\mathbf y$. Increase its weight until a second feature has the *same* correlation with the residual. Then move both together so that the correlations stay equal, and so on. With the modification that a variable whose weight reaches zero is dropped, this produces the entire lasso path for about the cost of one least-squares fit. Such path following is called a **homotopy method**.

*In our example:* $\lambda_{\max}=3$. Only $w_1=3-\lambda$ is active at first. The correlation of feature 2 is $2.366-\frac12(3-\lambda)$, which reaches $\lambda$ at $\lambda=\sqrt3=1.732$, where $w_1=1.268$. From there both move linearly and at $\lambda=1$ arrive at $(1.756,0.488)$ ✓.

#### Algorithm 3: proximal gradient (ISTA and FISTA)

For the sum of a smooth $f$ and a simple $R$, replace $f$ by an upper bound that touches it at the current point. If $L\ge\lambda_{\max}(\mathbf X^\top\mathbf X)$,

$$
f(\mathbf w)+R(\mathbf w)\le f(\mathbf w_k)+\mathbf g_k^\top(\mathbf w-\mathbf w_k)+\tfrac L2\lVert\mathbf w-\mathbf w_k\rVert^2+R(\mathbf w)
$$

Completing the square, the minimum of the right side is a gradient step followed by a **proximal operator**:

$$
\mathbf w_{k+1}=\operatorname{prox}_{R/L}\Big(\mathbf w_k-\frac1L\mathbf g_k\Big),\qquad\operatorname{prox}_h(\mathbf u)=\arg\min_{\mathbf z}\tfrac12\lVert\mathbf z-\mathbf u\rVert^2+h(\mathbf z)
$$

For $R=\lambda\lVert\cdot\rVert_1$ the prox is soft thresholding with $\lambda/L$: **ISTA**, *gradient step, then shrink*. Since the bound touches at $\mathbf w_k$, the objective never increases. In our example ($L=1.5$) it falls $3.000\to2.950\to2.928\to2.919\to\dots\to2.911$. If $R$ is the indicator of a convex set, the prox is the projection, so projected gradient is a special case.

ISTA has error $O(1/k)$. **FISTA** takes the gradient at an extrapolated point, $\mathbf v_k=\mathbf w_k+\frac{k-1}{k+2}(\mathbf w_k-\mathbf w_{k-1})$, and reaches $O(1/k^2)$ for no extra cost. Proximal methods are the tool for large $N$ and $D$ and for all the penalties below.

#### Choosing $\lambda$, and what the lasso does not promise

- **Prediction**: cross-validation, often with the one-standard-error rule.
- **Selection**: cross-validation chooses *too small* a $\lambda$. Because the lasso shrinks true effects, prediction prefers less shrinkage and lets false features in. *The best $\lambda$ for prediction does not recover the true set*, even with infinite data.
- **Stability**: a small change in the data can change the selected set. **Stability selection** (or bolasso) runs the lasso on many bootstrap samples and keeps the features that are chosen in most of them.
- **Limits**: if $D>N$ there is a solution with at most $N$ nonzeros. Among strongly correlated features the lasso picks one more or less arbitrarily.
- **Bayesian warning**: only the *mode* under a Laplace prior is sparse. The posterior mean has no exact zeros.

#### Structure: group, fused, elastic net

**Group lasso.** A categorical variable with ten levels is ten columns; select all or none. Penalize the *unsquared* norm of each block:

$$
\tfrac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda\sum_g\sqrt{d_g}\,\lVert\mathbf w_g\rVert_2,\qquad\operatorname{prox}:\;\mathbf w_g=\Big(1-\frac{\lambda_g}{\lVert\mathbf b_g\rVert}\Big)_{\!+}\mathbf b_g
$$

with $\lambda_g=\lambda\sqrt{d_g}$, so that large groups are not favoured. *Example:* $\mathbf b=(3,4)$ has length 5; with $\lambda_g=2$ it becomes $0.6\cdot(3,4)=(1.8,2.4)$: same direction, length 3. If its length were below 2, the whole block would vanish. Between groups it acts like lasso, within a group like ridge. (Squaring the norms would give plain ridge and no selection at all.)

**Fused lasso.** If the features have an order (time, position on a chromosome), penalize jumps too: $\lambda_1\sum_j\lvert w_j\rvert+\lambda_2\sum_j\lvert w_{j+1}-w_j\rvert$. The differences become exactly zero, and the result is piecewise constant. With $\mathbf X=\mathbf I$ it denoises a signal while keeping its edges; in images this is *total variation* denoising.

**Elastic net.** $\frac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda_1\lVert\mathbf w\rVert_1+\frac{\lambda_2}2\lVert\mathbf w\rVert^2$: a diamond with bulging sides. It keeps the corners (sparsity) and is strictly convex (unique, stable), and more than $N$ features can enter.

> [!MATH]
> **The grouping effect.** Let $\hat w_i,\hat w_j$ be nonzero with the same sign, columns of unit length with correlation $\rho$, and residual $\mathbf r$. Stationarity: $\mathbf x_i^\top\mathbf r=\lambda_1s+\lambda_2\hat w_i$, and the same for $j$. Subtract:
>
> $$\lvert\hat w_i-\hat w_j\rvert=\frac{\lvert(\mathbf x_i-\mathbf x_j)^\top\mathbf r\rvert}{\lambda_2}\le\frac{\sqrt{2(1-\rho)}}{\lambda_2}\lVert\mathbf y\rVert,$$
>
> using $\lVert\mathbf x_i-\mathbf x_j\rVert^2=2(1-\rho)$ and $\lVert\mathbf r\rVert\le\lVert\mathbf y\rVert$ (because $\mathbf w=\mathbf 0$ is a candidate). *Highly correlated features receive nearly equal weights.* For the lasso, $\lambda_2=0$, and there is no bound: with two identical columns any split of the weight is equally good.

*Computation:* append $\sqrt{\lambda_2}\,\mathbf I$ to $\mathbf X$ and zeros to $\mathbf y$ (the virtual data of P2.2), and run any lasso solver. Because of the double shrinkage, Zou and Hastie recommend multiplying the solution of this "naive" elastic net by $1+\lambda_2$.

#### Non-convex penalties: less bias, more risk

We would like to penalize small weights strongly and large ones hardly at all. This requires a penalty that flattens out, and it cannot be convex.

- **Bridge**: $\lambda\sum_j\lvert w_j\rvert^q$ with $q<1$. Sharper corners, sparser, local minima.
- **Adaptive lasso**: $\lambda\sum_j\frac{\lvert w_j\rvert}{\lvert\hat w^{(0)}_j\rvert}$ with weights from a first estimate. A feature that looked large pays little, one that looked tiny pays a lot. Convex in each stage, and under suitable conditions consistent for selection.
- **Hierarchical adaptive lasso**: iterate this. A gamma prior on the rate of the Laplace distribution gives the penalty $(a+1)\sum_j\ln\!\big(1+\frac{\lvert w_j\rvert}{b}\big)$, and EM gives the new weight $\lambda_j=\frac{a+1}{b+\lvert w_j\rvert}$ (in units of the log posterior).

> [!MATH]
> **All of these are Gaussians with a random variance.** $p(w)=\int\mathcal N(w\mid0,\tau^2)\,p(\tau^2)\,d\tau^2$: exponential $p(\tau^2)$ gives the Laplace, inverse-gamma the Student-$t$, a half-Cauchy on $\tau$ the **horseshoe**. For the Laplace prior with rate $\gamma$, EM treats $\tau_j^2$ as hidden, with $\mathbb E[1/\tau_j^2\mid w_j]=\gamma/\lvert w_j\rvert$. The M-step is then *ridge regression with a separate penalty per weight*. As $w_j\to0$ its penalty grows without limit and closes the door behind it. A lasso is thus an iteratively reweighted ridge.

#### ARD: let the evidence decide

Go back to P2.3 and give **every weight its own precision**: $p(\mathbf w\mid\boldsymbol\alpha)=\prod_j\mathcal N(w_j\mid0,\alpha_j^{-1})$. Integrate out $\mathbf w$ and maximize the evidence over all $\alpha_j$:

$$
\ln p(\mathbf y\mid\boldsymbol\alpha,\beta)=-\tfrac12\big[N\ln2\pi+\ln\lvert\mathbf C\rvert+\mathbf y^\top\mathbf C^{-1}\mathbf y\big],\qquad\mathbf C=\beta^{-1}\mathbf I+\sum_j\alpha_j^{-1}\mathbf x_j\mathbf x_j^\top
$$

Many $\alpha_j$ go to infinity. Then $w_j$ is pinned to zero: the feature is **automatically found irrelevant**. This is ARD or **sparse Bayesian learning**.

> [!MATH]
> **Why does a *Gaussian* prior give exact zeros here?** Separate feature $j$: $\mathbf C=\mathbf C_{-j}+\alpha_j^{-1}\mathbf x_j\mathbf x_j^\top$. With $s=\mathbf x_j^\top\mathbf C_{-j}^{-1}\mathbf x_j$ and $q=\mathbf x_j^\top\mathbf C_{-j}^{-1}\mathbf y$, the matrix determinant and inversion lemmas give the part that depends on $\alpha_j$:
>
> $$\ell(\alpha_j)=\tfrac12\Big[\ln\alpha_j-\ln(\alpha_j+s)+\frac{q^2}{\alpha_j+s}\Big],\qquad\frac{d\ell}{d\alpha_j}=\frac{\alpha_j^{-1}s^2-(q^2-s)}{2(\alpha_j+s)^2}.$$
>
> If $q^2>s$ there is a finite maximum at $\alpha_j=\frac{s^2}{q^2-s}$. If $q^2\le s$ the derivative is positive for all $\alpha_j$, and the maximum is at $\alpha_j=\infty$. *Read it:* $q^2$ measures how much the feature explains, $s$ what a random direction would explain by chance. A feature must beat chance or it is removed.
>
> *Geometry:* including $\mathbf x_j$ stretches the ellipsoid $\mathbf C$ in its direction. Probability mass is conserved, so stretching toward a direction in which $\mathbf y$ does not lie *lowers* the density at $\mathbf y$. It is Occam's razor (P1.9), one feature at a time.

*Updates.* As in P2.3, with $\boldsymbol\Sigma=(\operatorname{diag}\boldsymbol\alpha+\beta\mathbf X^\top\mathbf X)^{-1}$ and $\mathbf m=\beta\boldsymbol\Sigma\mathbf X^\top\mathbf y$:

$$
\gamma_j=1-\alpha_j\Sigma_{jj},\qquad\alpha_j\leftarrow\frac{\gamma_j}{m_j^2},\qquad\beta^{-1}\leftarrow\frac{\lVert\mathbf y-\mathbf X\mathbf m\rVert^2}{N-\sum_j\gamma_j}
$$

(EM gives the slower $\alpha_j\leftarrow1/(m_j^2+\Sigma_{jj})$.) Compared with the lasso: no $\lambda$ to tune, error bars, little bias on large weights, typically sparser; but the objective is not convex, and each iteration costs $O(D^3)$ unless one adds and removes features one at a time.

*Comparison on one data set* ($N=50$, $D=10$, true weights $(2,-1.5,0,0,0.8,0,\dots,0)$, noise $0.5$):

| | $w_1$ | $w_2$ | $w_5$ | the seven irrelevant weights |
|---|---|---|---|---|
| Least squares | $2.05$ | $-1.56$ | $0.79$ | all nonzero, up to $0.08$ |
| Ridge, $\lambda=15$ | $1.48$ | $-1.15$ | $0.58$ | all nonzero, up to $0.17$ |
| Lasso, $\lambda=5$ | $1.94$ | $-1.43$ | $0.70$ | **all exactly 0** |
| Lasso, $\lambda=15$ | $1.71$ | $-1.21$ | $0.49$ | **all exactly 0** |
| ARD | $2.05$ | $-1.54$ | $0.79$ | four at $0$, three below $0.03$ |

The lasso has the cleanest zeros here and the largest bias among the good methods; ARD is nearly unbiased but kept three tiny weights. One data set is an illustration and not a verdict.

### Step 4 — Algorithmic recipe

1. Standardize the columns; centre $\mathbf y$; leave the intercept out of the penalty.
2. Compute $\lambda_{\max}$. Take 50–100 values on a log scale down to $10^{-3}\lambda_{\max}$, with warm starts.
3. Choose $\lambda$ by cross-validation; check the KKT conditions.
4. Correlated features: elastic net. Blocks: group lasso. Selection as the goal: stability selection, then a refit.
5. Report how often each feature was selected and not only the final list.

```python
import numpy as np

soft = lambda c, lam: np.sign(c) * np.maximum(np.abs(c) - lam, 0)

def lasso_cd(X, y, lam, w=None, tol=1e-10, max_sweeps=10_000):
    """Minimize 0.5*||y - Xw||^2 + lam*||w||_1 by coordinate descent."""
    w = np.zeros(X.shape[1]) if w is None else w.copy()
    a = (X ** 2).sum(axis=0)
    r = y - X @ w
    for _ in range(max_sweeps):
        biggest = 0.0
        for j in range(len(w)):
            old = w[j]
            w[j] = soft(X[:, j] @ r + a[j] * old, lam) / a[j]      # c_j uses the partial residual
            r -= X[:, j] * (w[j] - old)
            biggest = max(biggest, abs(w[j] - old))
        if biggest < tol:
            break
    return w

def ista(X, y, lam, n_iter=2000):
    L = np.linalg.norm(X, 2) ** 2                                  # largest eigenvalue of X'X
    w = np.zeros(X.shape[1])
    for _ in range(n_iter):
        w = soft(w - X.T @ (X @ w - y) / L, lam / L)
    return w

rng = np.random.default_rng(1)
X = rng.normal(size=(50, 10)); w_true = np.array([2, -1.5, 0, 0, .8, 0, 0, 0, 0, 0])
y = X @ w_true + rng.normal(0, 0.5, 50)
lam = 12.0
w = lasso_cd(X, y, lam)
g = X.T @ (y - X @ w)                                              # the optimality certificate
assert np.allclose(g[w != 0], lam * np.sign(w[w != 0])) and np.all(np.abs(g) <= lam + 1e-6)
assert np.allclose(w, ista(X, y, lam), atol=1e-6)
assert np.all(lasso_cd(X, y, 1.001 * np.abs(X.T @ y).max()) == 0)  # everything off just above lambda_max
```

### Step 5 — Cross-book synthesis

| Topic | Bishop | Murphy | Goodfellow |
|---|---|---|---|
| Geometry of $\ell_1$ | §3.1.4 with the famous figure | §13.3.1 | — |
| Soft thresholding | — | §13.3.2, subgradients | §7.1.2, diagonal Hessian |
| Subset selection | — | §13.2 | — |
| Algorithms | — | §13.4 (CD, LARS, proximal, EM) | gradient plus $\alpha\operatorname{sign}(\mathbf w)$ |
| Extensions | — | §13.5–13.6 | sparse *activations* instead of weights (§7.10, Part 8) |
| ARD | §7.2 as the relevance vector machine (Part 3) | §13.7, "whence sparsity?" | — |

> [!TEACHER NOTE]
> **Real disagreement.** For Bishop and Murphy sparsity is a *model*: the zeros mean something. For Goodfellow the $\ell_1$ penalty is mostly a *regularizer*, one of many, and in deep networks not the most popular one. And even in Murphy the evidence is mixed: on several problems ridge predicts as well as the lasso. Choose $\ell_1$ when you *need* the zeros and not because it is fashionable.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Subgradient descent does not give exact zeros.** Adding $\lambda\operatorname{sign}(\mathbf w)$ to the gradient makes the weights jump around zero. Use a proximal step.
> - **Reporting $p$-values for features that were selected on the same data.** They are far too optimistic. Split the data, or use methods for selective inference.
> - **"The lasso dropped it, so it is irrelevant."** Perhaps it dropped a twin of the feature it kept.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. $\mathbf x_j^\top\mathbf x_j=2$, $c_j=5$, $\lambda=1$. Give the lasso and ridge updates.
> 2. Which prior on $w$ corresponds to the elastic net?
> 3. Your lasso returns $\hat w_3=0$ but $\lvert\mathbf x_3^\top\mathbf r\rvert=1.4\lambda$. What do you conclude?
>
> **Answers.** (1) Lasso $\frac{5-1}2=2$, ridge $\frac5{2+1}=1.67$. (2) The product of a Laplace and a Gaussian, $\propto\exp(-\lambda_1\lvert w\rvert-\frac{\lambda_2}2w^2)$ in units of $\sigma^2$. (3) The solver has not converged, or has a bug: the KKT conditions are violated.

---

## Putting It All Together

### The six threads of Part 2

1. **One score, one gradient.** Linear, logistic, softmax and Poisson regression are the same machine: $\nabla E\propto\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y)$, *error times input*. The canonical link (P2.8) is the reason, and the last layer of a neural network will inherit it.
2. **The noise story is the loss; the belief is the regularizer.** Gaussian noise gives squares, Laplace noise absolute values, Bernoulli noise cross-entropy. A Gaussian belief gives ridge, a Laplace belief the lasso. When somebody shows you a new objective, ask first which two assumptions it hides.
3. **Count the parameters you use, not the ones you have.** $\operatorname{tr}\mathbf H=M$ (P2.1) became $\operatorname{df}(\lambda)$ (P2.2), then $\gamma$ (P2.3), then one $\gamma_j$ for each weight (P2.11). It is one idea, seen four times.
4. **The behaviour at zero decides about sparsity.** The ridge penalty is flat at zero and never finishes the job. The lasso has a kink there and does. ARD needs no kink, because it *learns* each prior variance and sends the useless ones to zero.
5. **A single best answer cannot say "I do not know".** The predictive band opens like a fan away from the data (P2.3), and the moderated sigmoid falls back toward $\frac12$ (P2.7). The plug-in answer does neither.
6. **Assumptions buy speed and charge interest.** Generative models learn from few examples and stay wrong for ever if their story is wrong. Discriminative models start slowly and arrive at the best line there is (P2.9).

### Cross-Book Synthesis: who teaches what best

| Topic | Bishop (Ch. 3–4) | Murphy (Ch. 4, 7, 8, 9, 13) | Goodfellow et al. | Mitchell | Andrew Ng (C1 W2, C2 W3) |
|---|---|---|---|---|---|
| Least squares | basis functions, **projection picture** (§3.1) | hat matrix, QR (§7.3, 7.5.2) | a first optimization problem (§4.5, 5.1.4) | gradient descent on one linear unit (§4.4.3) | a neuron without activation |
| Ridge | weight decay, constraint picture (§3.1.4) | **MAP, SVD, PCA** (§7.5) | $L^2$ parameter penalty (§7.1.1) | weight decay, in passing | Frobenius penalty (C2 W1) |
| Bayesian regression | **equivalent kernel, evidence, $\gamma$** (§3.3, 3.5) | unknown $\sigma^2$, $g$-prior (§7.6) | short example (§5.6) | squared error as maximum likelihood (§6.4) | — |
| Discriminant functions | **Fisher, perceptron, failures of least squares** (§4.1) | Fisher, perceptron as online learning (§8.6.3, 8.5.4) | — | **perceptron and delta rule** (§4.4) | — |
| Generative classifiers | sigmoid from Bayes' rule (§4.2) | **LDA, QDA, RDA, shrunken centroids** (§4.2), naive Bayes (§3.5) | — | **naive Bayes for text** (§6.9–6.10) | — |
| Logistic and softmax | IRLS (§4.3) | **optimizers compared** (§8.3) | cross-entropy as likelihood (§5.7.1) | cross-entropy for probabilities (§6.5) | **vectorized code** (C1 W2), softmax (C2 W3) |
| Laplace, BIC | **the derivation** (§4.4–4.5) | the same, plus Monte Carlo (§8.4) | — | — | — |
| GLMs | canonical links (§4.3.6) | **dispersion form, probit, ordinal** (§9.3–9.4) | output units (§6.2.2) | — | — |
| Many tasks, ranking | — | **the only source** (§9.5–9.7) | multi-task networks (§7.7) | — | — |
| Sparsity | one figure (§3.1.4); relevance vectors (§7.2) | **the whole of Ch. 13** | $L^1$ with diagonal Hessian (§7.1.2) | — | — |

*Bold marks the book I would open first for that row.*

> [!TEACHER NOTE]
> **The five books want different things from the same formula.** Bishop wants to *integrate* over $\mathbf w$. Murphy wants to *compare* every estimator there is. Goodfellow wants a component that can be *stacked*. Mitchell wants a rule that a machine can *follow*, one example at a time. Ng wants you to *ship* it before lunch. Read a derivation in Bishop, look up the variants in Murphy, write the code like Ng.

### Rosetta vocabulary: one idea, five dialects

| Idea | Bishop | Murphy | Goodfellow et al. | Mitchell | Ng |
|---|---|---|---|---|---|
| the thing we fit | adaptive parameters $\mathbf w$ | regression weights $\mathbf w$ | parameters $\boldsymbol\theta$, weights $\mathbf w$ | weight vector $\vec w$, hypothesis $h$ | parameters $w,b$ |
| the constant term | bias $w_0$ | offset $w_0$ | bias $b$ | threshold weight $w_0$ | $b$, kept separate |
| $\mathbf w^\top\boldsymbol\phi$ | activation $a$ | $\eta$ | logit $z$ | net input | $z$ |
| $\sigma(\cdot)$ | logistic sigmoid | $\operatorname{sigm}$ | logistic sigmoid | squashing function | $\sigma$, "activation" |
| $\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2$ and relatives | sum-of-squares error $E_D$ (with $\frac12$) | RSS, MSE | mean squared error | training error $E$ (with $\frac12$) | squared error |
| minus log likelihood of labels | cross-entropy error | NLL | negative log-likelihood, cross-entropy | cross entropy | loss $\mathcal L$, cost $J$ |
| stochastic update for squares | LMS, sequential learning | LMS, online learning | SGD | delta, LMS, Adaline or Widrow–Hoff rule | stochastic gradient descent (mini-batch of one) |
| $\frac\lambda2\lVert\mathbf w\rVert^2$ | weight decay | ridge, $\ell_2$ regularization | weight decay, ridge, Tikhonov | weight decay | L2 or Frobenius regularization |
| $\lambda\lVert\mathbf w\rVert_1$ | lasso | lasso, $\ell_1$, BPDN | $L^1$ penalty, LASSO | — | L1 regularization |
| maximize $p(\mathbf y\mid\alpha,\beta)$ | evidence approximation, type 2 ML | empirical Bayes, type-II ML | — | — | — |
| shrinking overconfident outputs | predictive distribution via $\kappa(\sigma_a^2)$ | moderated output | — | — | — |
| pseudo-counts | Dirichlet or beta prior | add-one, Laplace smoothing | — | $m$-estimate | — |

> [!PITFALL]
> **"LMS", "error" and "bias" are false friends.** *LMS* is an update rule and not the least-squares solution. *Error* in Bishop is a function to minimize; in Mitchell it is also a rate of mistakes. *Bias* is an intercept in this Part, the systematic error of an estimator in P1.11 and the assumptions of a learner in P1.2.

### Part 2 Formula Sheet

| Name | Formula |
|---|---|
| **Regression** | |
| Normal equations | $\boldsymbol\Phi^\top\boldsymbol\Phi\hat{\mathbf w}=\boldsymbol\Phi^\top\mathbf y,\;\hat{\mathbf w}=\boldsymbol\Phi^\dagger\mathbf y$ |
| Hat matrix | $\mathbf H=\boldsymbol\Phi(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top,\;\mathbf H^2=\mathbf H=\mathbf H^\top,\;\operatorname{tr}\mathbf H=M$ |
| QR and SVD solutions | $\mathbf R\hat{\mathbf w}=\mathbf Q^\top\mathbf y,\;\;\hat{\mathbf w}=\sum_{d_j>0}\frac{\mathbf u_j^\top\mathbf y}{d_j}\mathbf v_j$ |
| Unbiased noise; covariance | $\hat\sigma^2=\frac{\lVert\mathbf r\rVert^2}{N-M},\;\operatorname{cov}[\hat{\mathbf w}]=\sigma^2(\boldsymbol\Phi^\top\boldsymbol\Phi)^{-1}$ |
| Leave-one-out residual | $r_n/(1-S_{nn})$ for a linear smoother $\hat{\mathbf y}=\mathbf S\mathbf y$ (least squares, ridge) |
| Ridge | $(\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I)^{-1}\boldsymbol\Phi^\top\mathbf y=\boldsymbol\Phi^\top(\boldsymbol\Phi\boldsymbol\Phi^\top+\lambda\mathbf I)^{-1}\mathbf y,\;\lambda=\frac{\sigma^2}{\tau^2}=\frac\alpha\beta$ |
| Effective degrees of freedom | $\operatorname{df}(\lambda)=\sum_j\frac{d_j^2}{d_j^2+\lambda}$ |
| Robust reweighting | $\omega_n=\psi(r_n)/r_n$; Huber $\min(1,\delta/\lvert r_n\rvert)$; Student $\frac{\nu+1}{\nu\sigma^2+r_n^2}$ |
| Weight posterior | $\mathbf S_N^{-1}=\mathbf S_0^{-1}+\beta\boldsymbol\Phi^\top\boldsymbol\Phi,\;\mathbf m_N=\mathbf S_N(\mathbf S_0^{-1}\mathbf m_0+\beta\boldsymbol\Phi^\top\mathbf y)$ |
| Predictive distribution | $\mathcal N(\mathbf m_N^\top\boldsymbol\phi_*,\;\beta^{-1}+\boldsymbol\phi_*^\top\mathbf S_N\boldsymbol\phi_*)$ |
| Equivalent kernel | $k(\mathbf x,\mathbf x')=\beta\boldsymbol\phi(\mathbf x)^\top\mathbf S_N\boldsymbol\phi(\mathbf x')$ |
| Log evidence | $\frac M2\ln\alpha+\frac N2\ln\beta-E(\mathbf m_N)-\frac12\ln\lvert\mathbf A\rvert-\frac N2\ln2\pi$ |
| Evidence updates | $\gamma=\sum_i\frac{\lambda_i}{\lambda_i+\alpha},\;\alpha=\frac\gamma{\lVert\mathbf m_N\rVert^2},\;\frac1\beta=\frac{\lVert\mathbf y-\boldsymbol\Phi\mathbf m_N\rVert^2}{N-\gamma}$ |
| **Classification** | |
| Distance to a hyperplane | $a(\mathbf x)/\lVert\mathbf w\rVert$ |
| Fisher | $\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_1-\mathbf m_0)$; at most $K-1$ directions |
| Perceptron | on a mistake $\mathbf w\leftarrow\mathbf w+\eta y_n\boldsymbol\phi_n$; at most $R^2/\gamma^2$ mistakes |
| LDA | $\mathbf w_c=\boldsymbol\Sigma^{-1}\boldsymbol\mu_c,\;w_{c0}=-\frac12\boldsymbol\mu_c^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_c+\ln\pi_c$ |
| Smoothing | $\frac{N_{jc}+1}{N_c+2}$ (Bernoulli), $\frac{n_{jc}+1}{\sum_kn_{kc}+V}$ (multinomial), $\frac{n_c+mp}{n+m}$ ($m$-estimate) |
| Sigmoid | $\sigma'=\sigma(1-\sigma),\;\sigma(-a)=1-\sigma(a),\;a=\ln\frac{\sigma}{1-\sigma}$ |
| Logistic loss | $\nabla E=\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y),\;\mathbf H=\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi\succeq0$ |
| Loss from the score | $\ln(1+e^a)-ya$ |
| Softmax | $\frac{\partial\mu_k}{\partial a_j}=\mu_k(\delta_{kj}-\mu_j),\;\frac{\partial E_n}{\partial a_{nj}}=\mu_{nj}-y_{nj}$ |
| IRLS | $\mathbf w=(\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi)^{-1}\boldsymbol\Phi^\top\mathbf R\mathbf z,\;\mathbf z=\boldsymbol\Phi\mathbf w-\mathbf R^{-1}(\boldsymbol\mu-\mathbf y)$ |
| **Approximation and generalization** | |
| Laplace | $q=\mathcal N(\mathbf z_0,\mathbf A^{-1}),\;Z\approx f(\mathbf z_0)(2\pi)^{M/2}\lvert\mathbf A\rvert^{-1/2}$ |
| BIC | $\ln p(\mathcal D\mid\hat{\boldsymbol\theta})-\frac M2\ln N$ |
| Moderated output | $\sigma(\kappa\mu_a),\;\kappa=(1+\pi\sigma_a^2/8)^{-1/2}$ |
| GLM | $\mu=A'(\theta),\;\operatorname{var}[y]=\varphi A''(\theta)$; canonical link: $\nabla E=\frac1\varphi\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y)$ |
| Ordinal probit | $p(y=c)=\Phi(\gamma_c-a)-\Phi(\gamma_{c-1}-a)$ |
| Regret of online gradient descent | $\le BG\sqrt T$ for $\eta=\frac B{G\sqrt T}$ |
| Robbins–Monro | $\sum_k\eta_k=\infty,\;\sum_k\eta_k^2<\infty$ |
| LMS stability (mean) | $0<\eta<2/\lambda_{\max}(\mathbb E[\boldsymbol\phi\boldsymbol\phi^\top])$ |
| Partial pooling | $B_n\bar y_j+(1-B_n)w_*,\;B_n=\frac n{n+\sigma^2/\tau^2}$ |
| RankNet | $p(j\succ k)=\sigma(s_j-s_k)$ |
| **Sparsity** (convention $\frac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2$) | |
| Soft threshold | $\hat w_j=\frac{\operatorname{soft}(c_j,\lambda)}{a_j},\;\operatorname{soft}(c,\lambda)=\operatorname{sign}(c)(\lvert c\rvert-\lambda)_+$ |
| Lasso optimality | $\mathbf x_j^\top\mathbf r=\lambda\operatorname{sign}(\hat w_j)$ if active, $\lvert\mathbf x_j^\top\mathbf r\rvert\le\lambda$ if not |
| Largest useful penalty | $\lambda_{\max}=\lVert\mathbf X^\top\mathbf y\rVert_\infty$ |
| ISTA | $\mathbf w\leftarrow\operatorname{soft}\big(\mathbf w-\frac1L\mathbf X^\top(\mathbf X\mathbf w-\mathbf y),\frac\lambda L\big),\;L\ge\lambda_{\max}(\mathbf X^\top\mathbf X)$ |
| Group lasso prox | $\big(1-\lambda_g/\lVert\mathbf b_g\rVert\big)_+\mathbf b_g$ |
| ARD test | keep feature $j$ iff $q^2>s$, then $\alpha_j=\frac{s^2}{q^2-s}$ |

### Corrections to the source books used in this Part

I checked the calculations of the sources while writing, and looked up each of these places on the printed page. None of them damages the books; all of them can cost you an evening. Note them in the margin.

| Place | Printed | Should be |
|---|---|---|
| Murphy Eq. 7.27 | minimize $\sum_i(r_i^+-r_i^-)$ subject to $\mathbf w^\top\mathbf x_i+r_i^++r_i^-=y_i$ | the two signs are interchanged: minimize $\sum_i(r_i^++r_i^-)$ subject to $\mathbf w^\top\mathbf x_i+r_i^+-r_i^-=y_i$ |
| Murphy §7.4, after Eq. 7.27 | a convex problem, so "it has a unique solution" | every local minimum is global, but the minimizer need not be unique (Question 3) |
| Murphy Eq. 7.32 and 7.33 | averaged loss $\frac1N\sum_i(\cdot)^2$ with the solution $(\lambda\mathbf I+\mathbf X^\top\mathbf X)^{-1}\mathbf X^\top\mathbf y$ | that solution belongs to the *summed* loss; for the average replace $\lambda$ by $N\lambda$ |
| Murphy Eq. 4.62 | $\delta_c=-\mathbf x^\top\boldsymbol\beta_c+\gamma_c$ | $\delta_c=+\mathbf x^\top\boldsymbol\beta_c+\gamma_c$, as in his Eq. 4.38; an "=" is also missing after $\gamma_c$ |
| Murphy Eq. 8.72 | $\operatorname{sigm}(\kappa\mu)\le\operatorname{sigm}(\mu)$ | true for $\mu\ge0$, reversed for $\mu<0$: the moderated value is closer to $\frac12$ |
| Murphy Eq. 13.35 | $\sum_i-\frac1{2\sigma^2}(\cdot)^2+\lambda\lVert\mathbf w\rVert_1$ | $+\frac1{2\sigma^2}$: it is the *negative* log likelihood |
| Murphy Eq. 13.53 | $\mathbf X^\top(\mathbf X\mathbf w-\mathbf y)_j$ is $-\lambda$ for $w_j<0$ and $+\lambda$ for $w_j>0$ | signs reversed, and with his loss (no $\frac12$) a factor 2 on the left: $2\mathbf x_j^\top(\mathbf X\mathbf w-\mathbf y)=-\lambda\operatorname{sign}(w_j)$ |
| Murphy Eq. 13.57 | $\lambda_{\max}=\lVert\mathbf X^\top\mathbf y\rVert_\infty$ for $\mathrm{RSS}+\lambda\lVert\mathbf w\rVert_1$ | $2\lVert\mathbf X^\top\mathbf y\rVert_\infty$; the printed value is right for *our* convention with $\frac12$ |
| Murphy Eq. 13.149–13.150 | covariances $\beta\mathbf I_N$ and $\mathbf A$ | $\beta^{-1}\mathbf I_N$ and $\mathbf A^{-1}$; his Eq. 13.148 and 13.152 have them right |
| Murphy Eq. 13.153 | $-\frac12\log p=\log\lvert\mathbf C_\alpha\rvert+\mathbf y^\top\mathbf C_\alpha^{-1}\mathbf y$ | $-2\log p$, up to a constant |
| Bishop §4.3.3, Exercise 4.15 | the logistic error function is "concave" with a unique minimum | *convex*; the minimum is unique only for full column rank and exists only without separation |
| Bishop Eq. 3.64 | the equivalent kernel sums to one | exact only for $\alpha\to0$; his Exercise 3.14 states this condition, the main text does not |
| Mitchell §4.4.1 | with inputs $\pm1$, OR is computed by $w_0=-0.3$, $w_1=w_2=0.5$ | $w_0=+0.3$; the printed value is right for inputs in $\{0,1\}$ |
| Ng C1 W2, loop on the slide that removes the loop over features | $dz^{(i)}=a^{(i)}(1-a^{(i)})$ | $dz^{(i)}=a^{(i)}-y^{(i)}$, as on his other slides |

---

## Part 2 Mastery Exam

*Closed book, about three hours and a half. A simple calculator is allowed. Do each question on paper before reading its answer. Full marks require the reasoning, not only the number.*

### Section A — Regression

**Question 1 (projection).** Fit $\hat y=w_0+w_1x$ by least squares to $x=(0,1,2,3)$, $y=(1,3,4,4)$.

- (a) Find $\hat{\mathbf w}$ and the residual, and verify the geometry.
- (b) Give the biased and the unbiased estimate of $\sigma^2$.
- (c) Compute the leverages and, *without refitting*, the leave-one-out mean squared error. Compare it with the training error.
- (d) A colleague adds the column $x_2=3-2x$. What happens to $\hat{\mathbf y}$, to $\hat{\mathbf w}$ and to the normal equations?

> [!CHECKPOINT]
> **Answer 1.** (a) $\bar x=1.5$, $\bar y=3$, $\sum(x-\bar x)^2=5$, $\sum(x-\bar x)(y-\bar y)=5$. So $\hat w_1=1$, $\hat w_0=1.5$, $\hat{\mathbf y}=(1.5,2.5,3.5,4.5)$, $\mathbf r=(-\frac12,\frac12,\frac12,-\frac12)$. Geometry: $\mathbf 1^\top\mathbf r=0$ ✓ and $\mathbf x^\top\mathbf r=\frac12+1-\frac32=0$ ✓.
>
> (b) $\lVert\mathbf r\rVert^2=1$: ML gives $\frac14$, the unbiased estimate is $\frac1{4-2}=\frac12$.
>
> (c) $H_{nn}=\frac14+\frac{(x_n-1.5)^2}5=(0.7,0.3,0.3,0.7)$, with sum $2=M$ ✓. Left-out residuals $\frac{r_n}{1-H_{nn}}=(-1.667,0.714,0.714,-1.667)$, mean square $1.644$. The training error is $0.25$, more than six times smaller. The end points are the ones whose training residual flatters the model most.
>
> (d) $x_2$ is a combination of the columns $\mathbf 1$ and $\mathbf x$, so the column space, and therefore $\hat{\mathbf y}$, does not change. But $\boldsymbol\Phi^\top\boldsymbol\Phi$ is singular and $\hat{\mathbf w}$ is no longer unique. The SVD returns the solution of smallest norm.

**Question 2 (ridge).** (a) Derive ridge regression as a MAP estimate and express $\lambda$ through the variances. (b) The design has singular values $4,1,\frac12$. Compute $\operatorname{df}(1)$. (c) Along one singular direction the true coefficient is $\theta$ and the noise variance is $\sigma^2$. Show that the mean squared error of the ridge estimate is smallest at $\lambda=\sigma^2/\theta^2$ and interpret this. (d) Prove $(\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I_M)^{-1}\boldsymbol\Phi^\top=\boldsymbol\Phi^\top(\boldsymbol\Phi\boldsymbol\Phi^\top+\lambda\mathbf I_N)^{-1}$. Why is it important?

> [!CHECKPOINT]
> **Answer 2.** (a) $-\ln p(\mathbf w\mid\mathbf y)=\frac1{2\sigma^2}\lVert\mathbf y-\boldsymbol\Phi\mathbf w\rVert^2+\frac1{2\tau^2}\lVert\mathbf w\rVert^2+c$. Multiply by $\sigma^2$: $\lambda=\sigma^2/\tau^2$. The gradient $-\boldsymbol\Phi^\top(\mathbf y-\boldsymbol\Phi\mathbf w)+\lambda\mathbf w=\mathbf 0$ gives $\hat{\mathbf w}=(\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I)^{-1}\boldsymbol\Phi^\top\mathbf y$.
>
> (b) $\frac{16}{17}+\frac12+\frac{0.25}{1.25}=0.941+0.5+0.2=1.641$.
>
> (c) Least squares gives $\hat\theta=\theta+e$ with $\operatorname{var}e=\sigma^2/d^2$; ridge multiplies it by $s=\frac{d^2}{d^2+\lambda}$. The error is $(1-s)^2\theta^2+s^2\frac{\sigma^2}{d^2}$, bias squared plus variance. Setting the derivative in $s$ to zero, $s=\frac{\theta^2}{\theta^2+\sigma^2/d^2}=\frac{d^2}{d^2+\sigma^2/\theta^2}$, so $\lambda=\sigma^2/\theta^2$. The best penalty is the one whose prior variance $\tau^2$ equals the *actual* squared size of the coefficient. Since $s<1$ is always optimal, *some* shrinkage always beats least squares. The difficulty is that $\theta$ is unknown.
>
> (d) $\boldsymbol\Phi^\top(\boldsymbol\Phi\boldsymbol\Phi^\top+\lambda\mathbf I_N)=(\boldsymbol\Phi^\top\boldsymbol\Phi+\lambda\mathbf I_M)\boldsymbol\Phi^\top$, since both sides equal $\boldsymbol\Phi^\top\boldsymbol\Phi\boldsymbol\Phi^\top+\lambda\boldsymbol\Phi^\top$. Multiply by the two inverses, which exist for $\lambda>0$. The right-hand form needs an $N\times N$ system and only inner products $\boldsymbol\phi_n^\top\boldsymbol\phi_m$. So $M$ may be huge, or infinite: this is the kernel trick of Part 3.

**Question 3 (robust estimation).** Estimate a single location $m$ from the data $1,2,3,10$. (a) Give the least-squares and the $\ell_1$ answers. Is each unique? (b) Find the Huber estimate for $\delta=1$. (c) Do one step of iteratively reweighted least squares for (b), starting at the mean.

> [!CHECKPOINT]
> **Answer 3.** (a) Least squares: the mean $4$, unique because the loss is strictly convex. $\ell_1$: *every* point of $[2,3]$ has the same loss, $\lvert1-m\rvert+\lvert2-m\rvert+\lvert3-m\rvert+\lvert10-m\rvert=10$. The problem is convex but not strictly convex, so the minimizer is not unique.
>
> (b) The clipped residuals must sum to zero. Try $2<m<3$ with $1$ and $10$ clipped: $-1+(2-m)+(3-m)+1=0$, so $m=2.5$. Check: $1-2.5=-1.5<-1$ ✓ and $10-2.5>1$ ✓. Convexity makes it a global minimum, and here it is unique, because two points lie strictly in the quadratic zone.
>
> (c) Residuals at $m=4$: $(-3,-2,-1,6)$. Weights $\min(1,1/\lvert r\rvert)=(\frac13,\frac12,1,\frac16)$, with sum $2$. New estimate $\frac{\frac13+1+3+\frac{10}6}{2}=3$. The next steps give $2.62,\,2.53,\dots\to2.5$.

**Question 4 (Bayesian regression and evidence).** Data $x=(-1,1)$, $y=(0,2)$, features $\boldsymbol\phi=(1,x)^\top$, prior $\mathcal N(\mathbf 0,\alpha^{-1}\mathbf I)$ with $\alpha=2$, noise precision $\beta=1$.

- (a) Compute the posterior and compare its mean with least squares.
- (b) Give the predictive mean and variance at $x_*=0$ and $x_*=3$, and separate the two kinds of uncertainty.
- (c) Compute $\gamma$ and perform one evidence update of $\alpha$ and $\beta$. What do you notice?
- (d) Show that here the evidence depends on $\alpha,\beta$ only through $c=\frac1\beta+\frac2\alpha$. What does this teach about empirical Bayes?

> [!CHECKPOINT]
> **Answer 4.** (a) $\boldsymbol\Phi^\top\boldsymbol\Phi=2\mathbf I$ and $\boldsymbol\Phi^\top\mathbf y=(2,2)$, so $\mathbf S_N^{-1}=2\mathbf I+2\mathbf I=4\mathbf I$ and $\mathbf m_N=\frac14(2,2)=(\frac12,\frac12)$. Least squares gives $(1,1)$; the prior halves it, since $\frac{d^2}{d^2+\lambda}=\frac2{2+2}$.
>
> (b) Mean $\frac12+\frac12x_*$, variance $1+\frac{1+x_*^2}4$. At $0$: mean $0.5$, variance $1+0.25$. At $3$: mean $2$, variance $1+2.5$. The aleatoric part is $1$ in both; the epistemic part grew tenfold.
>
> (c) The eigenvalues of $\beta\boldsymbol\Phi^\top\boldsymbol\Phi$ are $2,2$, so $\gamma=2\cdot\frac2{2+2}=1$. New $\alpha=\frac\gamma{\mathbf m_N^\top\mathbf m_N}=\frac1{0.5}=2$. The residual is $(0,1)$, so the new $\frac1\beta=\frac1{2-1}=1$. Nothing changed: we are at a stationary point of the evidence.
>
> (d) $\mathbf y\sim\mathcal N(\mathbf 0,\beta^{-1}\mathbf I+\alpha^{-1}\boldsymbol\Phi\boldsymbol\Phi^\top)$ and $\boldsymbol\Phi\boldsymbol\Phi^\top=2\mathbf I$, so the covariance is $c\,\mathbf I$. The log evidence $-\ln(2\pi c)-\frac{4}{2c}$ is largest at $c=2$, with the value $-3.531$. Every pair with $\frac1\beta+\frac2\alpha=2$ is equally good, for example $\alpha=\frac43,\beta=2$. With as many weights as data points and an orthogonal design, signal and noise look the same. *Empirical Bayes can learn a hyperparameter only if the data can distinguish its effect.* A fixed point of the updates is not a proof that you have learned something.

### Section B — Classification

**Question 5 (Fisher).** $\mathbf S_W=\begin{pmatrix}2&1\\1&1\end{pmatrix}$ and $\mathbf m_1-\mathbf m_0=(2,0)$. (a) Derive the optimal direction and compute it. (b) Compare $J$ with the direction $(1,0)$. (c) The second feature has the *same mean* in both classes. Why does it receive a weight? (d) Prove that with $K$ classes there are at most $K-1$ useful directions.

> [!CHECKPOINT]
> **Answer 5.** (a) Stationarity of $J=\frac{\mathbf w^\top\mathbf S_B\mathbf w}{\mathbf w^\top\mathbf S_W\mathbf w}$ gives $\mathbf S_W\mathbf w\propto\mathbf S_B\mathbf w$, and $\mathbf S_B\mathbf w$ always points along $\mathbf m_1-\mathbf m_0$. So $\mathbf w\propto\mathbf S_W^{-1}(\mathbf m_1-\mathbf m_0)=\begin{pmatrix}1&-1\\-1&2\end{pmatrix}\begin{pmatrix}2\\0\end{pmatrix}=(2,-2)\propto(1,-1)$.
>
> (b) For $(1,-1)$: numerator $2^2=4$, denominator $2-2+1=1$, $J=4$. For $(1,0)$: $J=\frac42=2$.
>
> (c) It says nothing about the class by itself, but it is correlated with the *noise* of the first feature. Subtracting it cancels part of this noise: the within-class spread falls from $2$ to $1$. A filter that examines features one by one would have thrown it away.
>
> (d) $\mathbf S_B=\sum_kN_k(\mathbf m_k-\mathbf m)(\mathbf m_k-\mathbf m)^\top$ has as its range the span of the $K$ vectors $\mathbf m_k-\mathbf m$. These satisfy $\sum_kN_k(\mathbf m_k-\mathbf m)=\mathbf 0$, so the rank is at most $K-1$. All other eigenvalues of $\mathbf S_W^{-1}\mathbf S_B$ are zero.

**Question 6 (perceptron).** (a) State and prove the convergence theorem. (b) Run the perceptron without bias from $\mathbf w=\mathbf 0$, $\eta=1$, on $(3,1)$ with label $+1$ and $(1,3)$ with label $-1$, counting a tie as a mistake. Compare with the bound. (c) What does the delta rule do better, and what worse?

> [!CHECKPOINT]
> **Answer 6.** (a) If $\lVert\boldsymbol\phi_n\rVert\le R$ and a unit vector $\mathbf u$ achieves $y_n\mathbf u^\top\boldsymbol\phi_n\ge\gamma>0$ for all $n$, there are at most $R^2/\gamma^2$ mistakes. Proof: after $k$ mistakes, $\mathbf u^\top\mathbf w_k\ge k\gamma$, because each update adds at least $\gamma$. Also $\lVert\mathbf w_k\rVert^2\le kR^2$, because the cross term $2y_n\mathbf w^\top\boldsymbol\phi_n$ is $\le0$ on a mistake. By Cauchy–Schwarz $k\gamma\le\sqrt k\,R$, so $k\le R^2/\gamma^2$.
>
> (b) $(3,1)$: score $0$, mistake, $\mathbf w=(3,1)$. $(1,3)$: score $6$, wrong sign, $\mathbf w=(2,-2)$. Second pass: scores $4$ and $-4$, both correct. Two mistakes. Bound: $R^2=10$; with $\mathbf u=\frac1{\sqrt2}(1,-1)$ both margins are $\sqrt2$, so $\frac{10}2=5$ ✓.
>
> (c) The delta rule converges, for a suitable step size, to the least-squares fit even if the data are *not* separable, and it is the gradient of a differentiable error, so it extends to several layers. But on separable data its limit may still misclassify, because it punishes points for being "too right".

**Question 7 (LDA and QDA).** (a) Show that Gaussian classes with a common covariance give $p(y=1\mid\mathbf x)=\sigma(\mathbf w^\top\mathbf x+w_0)$. Where exactly do you use that it is common? (b) $\boldsymbol\Sigma=\operatorname{diag}(1,4)$, $\boldsymbol\mu_1=(1,2)$, $\boldsymbol\mu_0=(-1,-2)$, equal priors: compute $p(y=1\mid\mathbf x)$ at $\mathbf x=(\frac12,\frac12)$, then for $\pi_1=0.1$. (c) Count the free parameters for $D=50$, $K=3$: QDA, LDA, diagonal LDA, softmax regression.

> [!CHECKPOINT]
> **Answer 7.** (a) $a=\ln\frac{p(\mathbf x\mid1)\pi_1}{p(\mathbf x\mid0)\pi_0}$. The terms $-\frac12\mathbf x^\top\boldsymbol\Sigma_c^{-1}\mathbf x$ and $-\frac12\ln\lvert\boldsymbol\Sigma_c\rvert$ cancel *only because* $\boldsymbol\Sigma_1=\boldsymbol\Sigma_0$. What remains is $\mathbf w=\boldsymbol\Sigma^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_0)$ and $w_0=-\frac12\boldsymbol\mu_1^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_1+\frac12\boldsymbol\mu_0^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_0+\ln\frac{\pi_1}{\pi_0}$. With different covariances a quadratic form in $\mathbf x$ survives: QDA.
>
> (b) $\mathbf w=(2,\frac44)=(2,1)$, and $w_0=0$ by symmetry. $a=1.5$, $p=0.818$. With $\pi_1=0.1$ add $\ln\frac19=-2.197$: $a=-0.697$, $p=0.332$. The decision flips, and $\mathbf w$ did not change.
>
> (c) A covariance has $\frac{50\cdot51}2=1275$ entries, the means $150$, the priors $2$. QDA $3\cdot1275+152=3977$; LDA $1275+152=1427$; diagonal LDA $50+152=202$; softmax regression with one class fixed at zero $2\cdot51=102$.

**Question 8 (naive Bayes).** Spam: "win cash now", "win win prize", "cash prize". Ham: "meeting now", "project meeting tomorrow". (a) With a multinomial model and add-one smoothing compute $P(\text{spam}\mid\text{win now})$. (b) What happens without smoothing? (c) Recompute for "win win now". What does it show about calibration? (d) How do you compute this for a message of 5,000 words?

> [!CHECKPOINT]
> **Answer 8.** (a) $V=7$; spam has $8$ tokens, ham $5$. Spam: $\frac35\cdot\frac{3+1}{15}\cdot\frac{1+1}{15}=0.02133$. Ham: $\frac25\cdot\frac{0+1}{12}\cdot\frac{1+1}{12}=0.00556$. $P=\frac{0.02133}{0.02689}=0.793$.
>
> (b) "win" never occurs in ham, so its estimate is $0$ and $P(\text{spam})=1$ exactly, whatever the other words say. One unseen word has a veto.
>
> (c) The odds are multiplied once more by $\frac{4/15}{1/12}=3.2$: from $3.84$ to $12.3$, and $P=0.925$. Repeated words are far from independent, yet the model counts each as fresh evidence. In long texts the posteriors run to $0$ or $1$. The *ranking* is often usable, the *probability* is not.
>
> (d) With sums of logarithms, $b_c=\ln\pi_c+\sum_jx_j\ln\theta_{jc}$, normalized by log-sum-exp: subtract $\max_cb_c$ before exponentiating. The product itself would underflow to zero.

**Question 9 (exit test 1: logistic regression).** Let $\mu_n=\sigma(\mathbf w^\top\boldsymbol\phi_n)$ and $y_n\in\{0,1\}$. (a) Derive the loss, its gradient and its Hessian. (b) Prove convexity. When is it strict? (c) Can the minimum fail to exist? Prove your answer and give the remedy.

> [!CHECKPOINT]
> **Answer 9.** (a) $p(y_n)=\mu_n^{y_n}(1-\mu_n)^{1-y_n}$ gives $E=-\sum_n[y_n\ln\mu_n+(1-y_n)\ln(1-\mu_n)]=\sum_n[\ln(1+e^{a_n})-y_na_n]$. Then $\frac{dE_n}{da_n}=\sigma(a_n)-y_n$ and $\nabla_{\mathbf w}a_n=\boldsymbol\phi_n$, so $\nabla E=\sum_n(\mu_n-y_n)\boldsymbol\phi_n=\boldsymbol\Phi^\top(\boldsymbol\mu-\mathbf y)$. With $\sigma'=\sigma(1-\sigma)$, $\mathbf H=\sum_n\mu_n(1-\mu_n)\boldsymbol\phi_n\boldsymbol\phi_n^\top=\boldsymbol\Phi^\top\mathbf R\boldsymbol\Phi$.
>
> (b) $\mathbf u^\top\mathbf H\mathbf u=\sum_n\mu_n(1-\mu_n)(\boldsymbol\phi_n^\top\mathbf u)^2\ge0$ for every $\mathbf u$, so $\mathbf H\succeq0$ and $E$ is convex. Because $\mu_n(1-\mu_n)>0$, equality requires $\boldsymbol\Phi\mathbf u=\mathbf 0$. So $E$ is strictly convex iff $\boldsymbol\Phi$ has full column rank.
>
> (c) Yes. If some $\mathbf w$ has $\tilde y_n\mathbf w^\top\boldsymbol\phi_n>0$ for all $n$ (with $\tilde y_n=2y_n-1$), then $E(c\mathbf w)=\sum_n\ln(1+e^{-c\tilde y_na_n})\to0$ as $c\to\infty$. But $E>0$ everywhere, so the infimum $0$ is not attained and the weights diverge. Remedy: add $\frac\lambda2\lVert\mathbf w\rVert^2$. Then $\mathbf H\succeq\lambda\mathbf I$ and $E_\lambda\to\infty$ in all directions, so exactly one minimizer exists.

**Question 10 (Newton and IRLS).** One weight, no bias: $x=(-2,1,3)$, $y=(0,0,1)$. (a) Are the data separable by the sign of $wx$? (b) Do one Newton step from $w=0$. (c) Rewrite this step as a weighted least-squares problem and check that it gives the same number. (d) The iterates are $0,\,0.5714,\,0.7135,\,0.7322,\,0.73249$. What type of convergence is this, and when would you *not* use the method?

> [!CHECKPOINT]
> **Answer 10.** (a) No. $x=1$ and $x=3$ have the same sign but different labels, so a finite minimizer exists.
>
> (b) All $\mu_n=\frac12$. Gradient $\frac12(-2)+\frac12(1)-\frac12(3)=-2$; Hessian $\frac14(4+1+9)=3.5$. $w=0+\frac2{3.5}=0.5714$. The loss falls from $3\ln2=2.079$ to $1.462$.
>
> (c) Working response $z_n=a_n+\frac{y_n-\mu_n}{\mu_n(1-\mu_n)}=(-2,-2,2)$ with equal weights $\frac14$. $w=\frac{\sum x_nz_n}{\sum x_n^2}=\frac{4-2+6}{14}=0.5714$ ✓.
>
> (d) Quadratic: the error goes $0.16,\,0.019,\,3\times10^{-4},\,8\times10^{-8}$, so each error is roughly proportional to the square of the previous one. Avoid it when $M$ is large, because each step costs $O(NM^2+M^3)$: use L-BFGS, or SGD if $N$ is huge too. Without a line search it can also overshoot far from the optimum.

**Question 11 (softmax).** (a) Derive $\frac{\partial E_n}{\partial a_j}$ for the multiclass cross-entropy. (b) Scores $(0,\ln2,\ln3)$, true class 2: compute the probabilities, the loss and the gradient. (c) Show that $K=2$ gives binary logistic regression. (d) Without a penalty the optimal $\mathbf W$ is never unique. Why? Which solution does an $\ell_2$ penalty select?

> [!CHECKPOINT]
> **Answer 11.** (a) $E_n=-\sum_ky_k\ln\mu_k$ with $\ln\mu_k=a_k-\ln\sum_je^{a_j}$, so $\frac{\partial\ln\mu_k}{\partial a_j}=\delta_{kj}-\mu_j$. Hence $\frac{\partial E_n}{\partial a_j}=-\sum_ky_k(\delta_{kj}-\mu_j)=\mu_j-y_j$, because $\sum_ky_k=1$.
>
> (b) Exponentials $1,2,3$: $\boldsymbol\mu=(\frac16,\frac13,\frac12)$. Loss $\ln3=1.099$. Gradient $(\frac16,-\frac23,\frac12)$, with sum $0$ ✓. Descent raises the score of class 2 and lowers most the strongest wrong rival, class 3.
>
> (c) $\mu_1=\frac{e^{a_1}}{e^{a_1}+e^{a_2}}=\sigma(a_1-a_2)$, a logistic regression with weights $\mathbf w_1-\mathbf w_2$.
>
> (d) Replacing every $\mathbf w_k$ by $\mathbf w_k+\mathbf v$ multiplies numerator and denominator by the same $e^{\mathbf v^\top\boldsymbol\phi}$. With $\frac\lambda2\sum_k\lVert\mathbf w_k\rVert^2$ add the stationarity conditions $\sum_n(\mu_{nk}-y_{nk})\boldsymbol\phi_n+\lambda\mathbf w_k=\mathbf 0$ over $k$. The first terms cancel, so $\sum_k\mathbf w_k=\mathbf 0$: the centred solution.

### Section C — Approximation, GLMs and learning in practice

**Question 12 (Laplace and BIC).** (a) Apply Laplace's method to $\int_0^\infty z^ne^{-z}dz=n!$ and evaluate the result for $n=5$. (b) Derive BIC from the Laplace evidence and state each approximation. (c) With $N=200$, model 1 has $M=3$ parameters and log likelihood $-100$, model 2 has $M=5$ and $-96$. Which does BIC prefer, and what Bayes factor does it suggest? What about AIC, $\ln\hat L-M$?

> [!CHECKPOINT]
> **Answer 12.** (a) $\ln f=n\ln z-z$ has its mode at $z_0=n$ and curvature $A=\frac n{z_0^2}=\frac1n$. So $n!\approx n^ne^{-n}\sqrt{2\pi n}$: Stirling's formula. For $n=5$ it gives $118.0$ instead of $120$, an error of 1.7%.
>
> (b) $\ln p(\mathcal D)\approx\ln p(\mathcal D\mid\hat{\boldsymbol\theta})+\ln p(\hat{\boldsymbol\theta})+\frac M2\ln2\pi-\frac12\ln\lvert\mathbf A\rvert$. First, the posterior is approximately Gaussian. Second, $\mathbf A\approx N\bar{\mathbf A}$ with $\bar{\mathbf A}$ of full rank, so $\ln\lvert\mathbf A\rvert=M\ln N+O(1)$. Third, all terms that do not grow with $N$, including the prior, are dropped. Result: $\ln p(\mathcal D\mid\hat{\boldsymbol\theta})-\frac M2\ln N$.
>
> (c) $\ln200=5.298$. Model 1: $-100-7.95=-107.95$. Model 2: $-96-13.25=-109.25$. BIC prefers the smaller model with a Bayes factor of about $e^{1.30}=3.7$: weak evidence. AIC gives $-103$ and $-101$ and prefers the larger one. BIC asks which model is more *probable*, AIC which one *predicts* better. The dropped $O(1)$ terms can easily be as large as this difference.

**Question 13 (moderated output).** For a test point $\mu_a=1.5$ and $\sigma_a^2=4$. (a) Derive the approximation $\sigma(\kappa\mu_a)$. (b) Evaluate it and the plug-in probability. (c) A false alarm costs 4 and a miss costs 1. What does each method decide? (d) With equal costs, can the two methods ever disagree?

> [!CHECKPOINT]
> **Answer 13.** (a) $\sigma(a)\approx\Phi(\lambda a)$ with $\lambda^2=\frac\pi8$ (equal slopes at 0). With $t\sim\mathcal N(0,1)$ independent of $a\sim\mathcal N(\mu_a,\sigma_a^2)$, $\int\Phi(\lambda a)\mathcal N(a\mid\mu_a,\sigma_a^2)da=P(t/\lambda-a\le0)=\Phi\left(\frac{\mu_a}{\sqrt{\lambda^{-2}+\sigma_a^2}}\right)$. Translating back, $\approx\sigma\left(\frac{\mu_a}{\sqrt{1+\lambda^2\sigma_a^2}}\right)=\sigma(\kappa\mu_a)$ with $\kappa=(1+\pi\sigma_a^2/8)^{-1/2}$.
>
> (b) $\kappa=(1+\frac\pi2)^{-1/2}=0.624$, so $\sigma(0.936)=0.718$. Plug-in: $\sigma(1.5)=0.818$. (Numerical integration gives $0.715$.)
>
> (c) Raise the alarm iff $4(1-p)<p$, i.e. $p>0.8$. The plug-in raises it; the Bayesian does not. Overconfidence has a price.
>
> (d) No. $\kappa>0$, so $\kappa\mu_a$ and $\mu_a$ have the same sign and both probabilities lie on the same side of $\frac12$.

**Question 14 (a new GLM).** Waiting times are modelled by $p(y\mid\mu)=\frac1\mu e^{-y/\mu}$, $y>0$. (a) Bring it to the form $\exp\left[\frac{y\theta-A(\theta)}\varphi+c\right]$ and derive the mean and variance from $A$. (b) What is the canonical link, and why is it inconvenient? (c) Use $\ln\mu_n=\mathbf w^\top\boldsymbol\phi_n$ instead. Derive the gradient and the Hessian of the negative log likelihood. Is it convex? (d) Find the Fisher-scoring matrix. What is remarkable?

> [!CHECKPOINT]
> **Answer 14.** (a) $\ln p=-\frac y\mu-\ln\mu$, so $\theta=-\frac1\mu$, $A(\theta)=-\ln(-\theta)$, $\varphi=1$. $A'=-\frac1\theta=\mu$ ✓ and $A''=\frac1{\theta^2}=\mu^2$: the standard deviation equals the mean.
>
> (b) $\theta=a$ means $\mu=-1/a$, which is legal only for $a<0$. A linear score takes both signs, so the weights would need constraints.
>
> (c) $E=\sum_n[a_n+y_ne^{-a_n}]$. Hence $\nabla E=\sum_n\left(1-\frac{y_n}{\mu_n}\right)\boldsymbol\phi_n$ and $\mathbf H=\sum_n\frac{y_n}{\mu_n}\boldsymbol\phi_n\boldsymbol\phi_n^\top\succeq0$, since $y_n>0$: convex although the link is not canonical. The gradient agrees with the general formula $\frac{\mu_n-y_n}{\operatorname{var}[y_n]}\frac{d\mu_n}{da_n}=\frac{\mu_n-y_n}{\mu_n^2}\mu_n$ ✓. It measures *relative* errors.
>
> (d) Replace $y_n$ by $\mathbb E[y_n]=\mu_n$: the matrix is $\boldsymbol\Phi^\top\boldsymbol\Phi$, independent of $\mathbf w$. One factorization serves all iterations, and every step is an ordinary, *unweighted* least-squares problem.

**Question 15 (online learning; generative versus discriminative).** (a) Online gradient descent with $B=1$, $G=2$, $T=10{,}000$: which $\eta$ do you choose, and what average regret is guaranteed? Which assumption about the data did you make? (b) Naive Bayes estimates $2p$ frequencies. How many examples per class ensure that *all* of them are accurate to $\epsilon=0.1$ with probability $0.95$, for $p=10^3$ and for $p=10^6$? (c) Relate (b) to the result of Ng and Jordan. (d) At test time 3 of 20 features are missing. What do LDA and logistic regression do?

> [!CHECKPOINT]
> **Answer 15.** (a) $\eta=\frac B{G\sqrt T}=0.005$, regret $\le BG\sqrt T=200$, on average $0.02$ per round. No probabilistic assumption at all: only convex losses, bounded gradients and a bounded comparator.
>
> (b) Hoeffding and the union bound: $4pe^{-2N\epsilon^2}\le\delta$ gives $N\ge\frac{\ln(4p/\delta)}{2\epsilon^2}$. For $p=10^3$: $\frac{\ln80000}{0.02}=564.5$, so $565$. For $p=10^6$: $909.9$, so $910$. A thousand times more features need only 1.6 times more data.
>
> (c) Naive Bayes approaches *its own* asymptotic error after $O(\log p)$ examples. Logistic regression needs $O(p)$, but its asymptotic error is never larger. With few examples the generative model often wins, with many the discriminative one; if the independence assumption is true, both end at the same place.
>
> (d) LDA marginalizes: delete the missing rows and columns of $\boldsymbol\mu_c$ and $\boldsymbol\Sigma$ and recompute the weights. (Deleting entries of the *old* $\mathbf w$ is wrong unless $\boldsymbol\Sigma$ is diagonal.) This is exact if the values are missing at random. Logistic regression has no model of $\mathbf x$ and must impute.

### Section D — Sparsity and judgement

**Question 16 (exit test 2: why $\ell_1$ gives zeros).** (a) Explain with a picture and with subgradients why the lasso gives exact zeros and ridge does not. (b) Two features of unit length with $\mathbf x_1^\top\mathbf x_2=0.6$ and $\mathbf X^\top\mathbf y=(4,3)$. For $\frac12\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\lambda\lVert\mathbf w\rVert_1$ find $\lambda_{\max}$, the solution for $\lambda=2$, the value of $\lambda$ at which the second feature enters, and the solution for $\lambda=1$. Verify the optimality conditions. (c) Do one sweep of coordinate descent for $\lambda=1$ from zero.

> [!CHECKPOINT]
> **Answer 16.** (a) *Picture:* the elliptical contours of the squared error grow until they touch the allowed region. The $\ell_1$ ball has corners on the axes, and for a whole range of ellipse positions the first contact is a corner, where a coordinate is exactly zero. The $\ell_2$ ball is smooth, so contact on an axis is a coincidence.
>
> *Subgradients:* in one coordinate, $0\in a_jw_j-c_j+\lambda\,\partial\lvert w_j\rvert$. At $w_j=0$ the subdifferential is the *interval* $[-1,1]$, so $w_j=0$ is optimal for every $c_j\in[-\lambda,\lambda]$. Otherwise $w_j=\frac{c_j\mp\lambda}{a_j}$; together $\hat w_j=\operatorname{soft}(c_j,\lambda)/a_j$. The ridge penalty has derivative $\lambda w_j=0$ at zero and cannot balance any $c_j\ne0$: $\hat w_j=\frac{c_j}{a_j+\lambda}$ vanishes only if $c_j=0$ exactly.
>
> (b) $\lambda_{\max}=\max(4,3)=4$. While only feature 1 is active, $w_1=4-\lambda$, and the correlation of feature 2 with the residual is $3-0.6(4-\lambda)=0.6+0.6\lambda$. For $\lambda=2$: $\mathbf w=(2,0)$, and feature 2 has correlation $1.8\le2$ ✓. It enters when $0.6+0.6\lambda=\lambda$, i.e. $\lambda=1.5$, with $w_1=2.5$. For $\lambda=1$ both are active: $\begin{pmatrix}1&0.6\\0.6&1\end{pmatrix}\mathbf w=\begin{pmatrix}3\\2\end{pmatrix}$ gives $w_1=\frac{3-1.2}{0.64}=2.8125$, $w_2=\frac{2-1.8}{0.64}=0.3125$. Both signs are positive, as assumed ✓, and both correlations with the residual equal $1=\lambda$: $4-2.8125-0.1875=1$ ✓ and $3-1.6875-0.3125=1$ ✓. (Least squares: $(3.4375,0.9375)$.)
>
> (c) $w_1=\operatorname{soft}(4,1)=3$; then $w_2=\operatorname{soft}(3-1.8,1)=0.2$. The following sweeps give $(2.88,0.272)$ and $(2.837,0.298)$, approaching the solution of (b).

**Question 17 (beyond the lasso).** (a) Two *identical* columns with $\mathbf x^\top\mathbf x=1$ and $\mathbf x^\top\mathbf y=5$. Describe all lasso solutions for $\lambda_1=1$ and the elastic-net solution for $\lambda_1=1$, $\lambda_2=2$. (b) Apply the proximal operator of the group lasso with $\lambda_g=5$ to $\mathbf b=(6,8)$. What if $\lambda_g=12$? (c) For orthonormal columns let $z_j=\mathbf x_j^\top\mathbf y$ and let $\sigma^2=1/\beta$ be known. Derive the ARD estimate and compare it with the lasso ($\lambda=1$, $\sigma=1$) for $z=3,\,1.2,\,0.8$.

> [!CHECKPOINT]
> **Answer 17.** (a) The fit depends only on $s=w_1+w_2$. Lasso: $s=\operatorname{soft}(5,1)=4$, and *every* split $w_1+w_2=4$ with $w_1,w_2\ge0$ is optimal. Elastic net: stationarity $5-(w_1+w_2)=1+2w_j$ is the same for both, so $w_1=w_2=w$ with $4=4w$, i.e. $\mathbf w=(1,1)$. The $\ell_2$ term makes the solution unique and shares the weight equally.
>
> (b) $\lVert\mathbf b\rVert=10$: $(1-\frac5{10})(6,8)=(3,4)$, the same direction with length $5$. For $\lambda_g=12>10$ the whole block becomes $\mathbf 0$.
>
> (c) With orthonormal columns the other features do not interfere: $\mathbf x_j^\top\mathbf C_{-j}^{-1}=\beta\mathbf x_j^\top$, so $s=\beta$ and $q=\beta z$. The feature survives iff $q^2>s$, i.e. $z^2>\sigma^2$. Then $\alpha=\frac{s^2}{q^2-s}=\frac1{z^2-\sigma^2}$ and the posterior mean is
>
> $$\hat w=\frac{\beta z}{\alpha+\beta}=z\Big(1-\frac{\sigma^2}{z^2}\Big)_{\!+}=z-\frac{\sigma^2}z\quad\text{for }\lvert z\rvert>\sigma,\text{ otherwise }0.$$
>
> ARD: $2.667,\;0.367,\;0$. Lasso: $2,\;0.2,\;0$. Both give exact zeros. But the lasso subtracts the *same* amount from every survivor, while the shrinkage of ARD, $\sigma^2/z$, fades for strong features. That is why ARD is nearly unbiased on large weights. The price in general, when the columns are not orthogonal, is a non-convex objective.

**Question 18 (judgement).** True or false? Correct the false statements.

- (a) "The logistic loss is convex, therefore it has a unique minimizer."
- (b) "LDA and logistic regression have the same functional form, so they give the same classifier."
- (c) "If the noise precision is known, an additional observation never increases the epistemic variance of a prediction."
- (d) "The $\lambda$ that minimizes the cross-validation error of the lasso also identifies the relevant features."
- (e) "I have ten blood tests from each of 50 patients. A random split of the 500 rows gives an honest test error."
- (f) "The Laplace prior is sparse, so the Bayesian posterior mean is sparse too."
- (g) "Naive Bayes reached 90% accuracy, so its independence assumption must be nearly true."
- (h) "Huber regression protects me against all outliers."

> [!CHECKPOINT]
> **Answer 18.** (a) False. Convex means that every local minimum is global. Uniqueness needs full column rank, existence needs non-separable data; an $\ell_2$ penalty gives both. (b) False. LDA maximizes the joint likelihood, logistic regression the conditional one. The estimates differ, and the difference remains for $N\to\infty$ if the classes are not Gaussian with a shared covariance. (c) True. $\mathbf S_{N+1}^{-1}=\mathbf S_N^{-1}+\beta\boldsymbol\phi\boldsymbol\phi^\top$, and Sherman–Morrison subtracts a nonnegative term. (With *estimated* $\beta$, a surprising target can widen the bars.) (d) False. The lasso also shrinks the true effects, so prediction prefers a smaller $\lambda$, which lets irrelevant features in. Use stability selection. (e) False. Rows of the same patient land in both sets, and the model recognizes the patient. Split by patient. (f) False. Only the *mode* is sparse; averaging over the posterior gives nonzero values almost surely. (g) False. Classification needs only the right winner. Strongly dependent features can leave the decision intact and ruin the probabilities. (h) False. It limits the influence of bad *targets*. A point with extreme inputs has high leverage and can still drag the fit.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q9 and Q16 perfect, at least 13 others solid | go to Part 3 |
| Q9 or Q16 shaky | rewrite both derivations from memory on three different days; they return in Parts 3, 7 and 8 |
| Section A weak | redo the three-point example by hand through P2.1, P2.2 and P2.3 |
| Section B weak | derive the sigmoid from Bayes' rule, then run the code of P2.5 and P2.6 and change one thing at a time |
| Section C weak | reread P1.8 and P1.9 first, then P2.7 and P2.8 |
| Q17 weak | not urgent; return to P2.11 when you meet a data set with more features than examples |

---

## Where we go next

We asked how far a weighted sum can take us. The answer: to regression with honest error bars, to classifiers with convex training, to counts, grades and rankings, and to models that choose their own features. The reason is always the same. Because the score is linear *in the weights*, the hard questions stay easy: one bowl, one minimum, often one formula.

And we have seen exactly where it stops. The basis functions $\boldsymbol\phi$ were fixed before we saw any data. In high dimension we would need exponentially many of them, and nobody told us which ones.

There are two ways out, and they divide the rest of this guide. One is to **learn** the basis functions: that is the neural network of Part 7. The other sounds crazy: **use infinitely many of them, and never write one down.**

**Part 3** takes the second road, and the doors are already open. Ridge regression in its dual form (P2.2 and Question 2) needs only inner products between examples; replace them by a *kernel* and the features may be infinite in number. The equivalent kernel of P2.3 turns into the **Gaussian process**, which stays honest far from the data, where local basis functions become falsely confident. The perceptron's bound $R^2/\gamma^2$ never mentioned the dimension; making the margin $\gamma$ as large as possible gives the **support vector machine**. Replace the logistic loss by a hinge and the solution becomes sparse again, this time not in the features but in the *examples*. And ARD, applied to kernels, is the **relevance vector machine**.

Until now we have asked every example the same question: *what are your features?* From now on we ask: *whom do you resemble?*
