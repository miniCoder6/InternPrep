# Master Syllabus & Study Roadmap: Machine Learning and Deep Learning from First Principles

Welcome. On your desk are six books and a five-course specialization that all describe the same subject. They use different notation, start in different places, and assume you have already read the others. This guide turns them into **one course with one voice**: every idea is taught once, properly, in the place where it makes most sense, and every chapter of every source has a known home.

This opening document is the map. It tells you how we will learn, what you need before starting, what the twelve Parts contain, how they depend on each other, and where each chapter of your library is taught.

| If you want to… | Go to |
|---|---|
| Know how each lesson is built | Section 1 |
| Check whether your math is ready | Section 2 |
| See what is in each Part | Section 3 |
| See what depends on what, and choose a route | Section 4 |
| Find where a specific chapter, lecture, quiz or lab is covered | Section 5 |
| Avoid being confused by clashing notation | Section 6 |
| Study effectively and test yourself | Section 7 |

### The library

| Short name | Source | What it does best |
|---|---|---|
| **Bishop** | *Pattern Recognition and Machine Learning* (Ch 1–14, App A–E) | Clean Bayesian derivations: linear models, kernels, EM, variational inference |
| **Murphy** | *Machine Learning: A Probabilistic Perspective* (Ch 1–28) | Breadth: the widest catalogue of models, priors and inference algorithms |
| **Goodfellow** | Goodfellow, Bengio & Courville, *Deep Learning* (Ch 1–20) | Deep networks: optimization, regularization, generative models |
| **Mitchell** | *Machine Learning* (Ch 1–13) | What "learning" means: inductive bias, PAC theory, trees, rules, reinforcement learning |
| **Nielsen** | *Neural Networks and Deep Learning* (Ch 1–6, Appendix) | Slow, honest intuition for backpropagation and universality |
| **Bengio FTML** | *Learning Deep Architectures for AI* (§1–10) | Why depth helps; RBMs, deep belief networks, greedy pretraining |
| **Ng C1–C5** | DeepLearning.AI Specialization (notes, slides, quizzes, labs) | Engineering judgement: what to try next, and working code |

---

## 1. How We Teach: The Pedagogical Philosophy

Think of the best teacher you ever had. They did not begin with the theorem. They began with a problem you could feel, drew a picture, and only then wrote the symbols, by which time the symbols were a relief rather than a threat. Afterwards they made you do it yourself, and they told you exactly where students usually trip.

Every major concept in this guide follows that rhythm.

| Step | Name | The question it answers | What you should be able to do afterwards |
|---|---|---|---|
| 1 | **Intuition** | What problem hurts, and what is the idea in plain words? | Explain it to a friend with no symbols |
| 2 | **Visual mental model** | What does it look like? | Sketch it from memory |
| 3 | **Full mathematical derivation** | Why is it *true*? | Reproduce it on blank paper, justifying each line |
| 4 | **Algorithmic recipe** | What do I actually compute, in what order, at what cost? | Implement it from the recipe |
| 5 | **Cross-book synthesis** | How do the sources agree, differ, and complete each other? | Read any of the books without getting lost |
| 6 | **Pitfalls & checkpoints** | Where do people go wrong? Do I really understand it? | Answer the checkpoint without looking back |

> [!TEACHER NOTE]
> Never skip step 1 because it looks easy, and never stop at step 1 because it feels sufficient. Intuition without derivation breaks on the first unusual case. Derivation without intuition is forgotten in a week. You need both, in that order.

### The six steps in action: ridge regression in miniature

Here is the whole method applied to one small idea, so you know what to expect. The full treatment is in Part 2.

**Step 1 — Intuition.** Fit a flexible model to a few noisy points and the weights become huge, with positive and negative giants cancelling each other to chase the noise. So we charge rent on large weights: a weight may grow only if it pays for itself by reducing the error.

**Step 2 — Visual mental model.** Picture the squared error as an elliptical valley in weight space. Along some directions the walls are steep, meaning the data has a strong opinion. Along others the floor is almost flat, meaning the data barely cares. The penalty is a round bowl centred at the origin. Add the two surfaces and the minimum slides toward the origin, mostly *along the flat directions*.

**Step 3 — Derivation.** Assume Gaussian noise, $y \mid \mathbf{x} \sim \mathcal{N}(\mathbf{w}^\top\mathbf{x}, \sigma^2)$, and a Gaussian prior, $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$. Maximizing the posterior is the same as minimizing its negative logarithm:

$$
\hat{\mathbf{w}} = \arg\min_{\mathbf{w}} \; \frac{1}{2\sigma^2}\lVert \mathbf{y} - \mathbf{X}\mathbf{w} \rVert_2^2 + \frac{1}{2\tau^2}\lVert \mathbf{w} \rVert_2^2
$$

Multiply by $\sigma^2$, write $\lambda = \sigma^2/\tau^2$, and set the gradient to zero:

$$
-\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\mathbf{w}) + \lambda \mathbf{w} = \mathbf{0}
\quad\Longrightarrow\quad
\hat{\mathbf{w}} = (\mathbf{X}^\top\mathbf{X} + \lambda \mathbf{I})^{-1}\mathbf{X}^\top\mathbf{y}
$$

Now substitute the singular value decomposition $\mathbf{X} = \mathbf{U}\mathbf{D}\mathbf{V}^\top$, with singular values $d_j$. The picture from step 2 becomes an exact statement:

$$
\mathbf{X}\hat{\mathbf{w}} = \sum_j \mathbf{u}_j \, \frac{d_j^2}{d_j^2 + \lambda} \, \mathbf{u}_j^\top \mathbf{y}
$$

Directions with large $d_j$ are left almost alone. Directions with small $d_j$, the flat ones, are shrunk toward zero.

**Step 4 — Recipe.** Centre $\mathbf{y}$; standardize the columns of $\mathbf{X}$; choose $\lambda$ by cross-validation; solve $(\mathbf{X}^\top\mathbf{X} + \lambda\mathbf{I})\mathbf{w} = \mathbf{X}^\top\mathbf{y}$ with a Cholesky or QR/SVD solver. Never form the inverse explicitly. For $N$ examples and $D$ features the cost is $O(ND^2 + D^3)$.

**Step 5 — Cross-book synthesis.** One idea, five names:

| Source | What they call it | The angle they add |
|---|---|---|
| Bishop §3.1.4, §3.3 | Regularized least squares | It is the mode of a full Bayesian posterior |
| Murphy §7.5 | Ridge regression | The connection with PCA, and numerically stable computation |
| Goodfellow §7.1.1 | $L^2$ parameter regularization | Shrinkage along the eigenvectors of the Hessian |
| Nielsen Ch 3 | L2 regularization / weight decay | Why it reduces overfitting in networks, shown by experiment |
| Ng C2 W1 | Weight decay, Frobenius norm | The update factor $(1 - \alpha\lambda/m)$ seen in code |

**Step 6 — Pitfalls and checkpoint.** Do not penalize the intercept. Do not forget to standardize, or the penalty depends on your units. If the loss is *averaged* over $m$ examples but the penalty is not, the same $\lambda$ means something different. *Checkpoint: why does adding $\lambda\mathbf{I}$ also repair a singular $\mathbf{X}^\top\mathbf{X}$?*

That is one lesson. The rest of the guide repeats this rhythm, at full depth, for every major idea in the library.

### Our four promises

1. **Nothing is taught twice.** Each topic has exactly one *home Part*. When it returns elsewhere, you get a short reminder and a pointer.
2. **Nothing is silently dropped.** Section 5 accounts for every chapter. Material we skip on purpose is listed openly in Section 2.
3. **No unexplained leaps.** If a derivation needs a tool beyond Section 2.1, we build the tool first.
4. **Disagreements are shown, not hidden.** When sources use different conventions or reach different advice, we say so and explain why.

---

## 2. What You Need Before You Start

### 2.1 Assumed Math Background (Intentionally Skipped to Avoid Redundancy)

You already have basic undergraduate probability and linear algebra. Re-teaching them would cost you many pages and gain you nothing, so we **use** the following without deriving it.

| Area | Assumed known | Where to refresh if rusty |
|---|---|---|
| **Basic probability** | Axioms, sample spaces, random variables, joint / marginal / conditional probability, independence | Goodfellow §3.1–3.7; Murphy §2.1–2.2 |
| | Basic Bayes rule | Goodfellow §3.11; Murphy §2.2.3 |
| | Expectation, variance, covariance | Goodfellow §3.8; Murphy §2.2.7, §2.5.1 |
| | Basic distributions: Bernoulli, binomial, multinomial, Poisson, uniform, exponential, univariate Gaussian | Goodfellow §3.9; Murphy §2.3–2.5; Bishop App B |
| **Basic linear algebra** | Vectors, matrices, products, transpose, trace, determinant | Goodfellow §2.1–2.3, §2.10–2.11; Bishop App C |
| | Inverses, rank, span, linear independence, norms, orthogonality | Goodfellow §2.3–2.6 |
| | Basic eigenvalues and eigenvectors, symmetric diagonalization | Goodfellow §2.7; Bishop App C |
| **Calculus** | Partial derivatives, the chain rule, basic integration | Any first-year calculus text |
| **Programming** | Reading simple Python; basic NumPy arrays | Ng C1 W2 lab, *Python Basics with NumPy* |

> [!TEACHER NOTE]
> **Two-minute readiness test.** (a) If a disease affects 1% of people and a test is 90% sensitive with a 9% false-positive rate, what is the probability of disease given a positive test? (b) If $\mathbf{A}$ is symmetric with eigenvalues 3 and 0, is it invertible, and what is its rank? (c) What is $\operatorname{Var}(2X + 5)$? If you got about 9%, then "no, rank 1", then $4\operatorname{Var}(X)$, you are ready. If not, spend a day with the refresher column first.

### 2.2 The ML-Specific Math Bridge (Taught Rigorously, Where Needed)

This is the mathematics that a typical undergraduate course does *not* give you and that machine learning uses constantly. We do not assume it. We build it from the ground up, at the moment you first need it.

| Bridge topic | What we build | The result to look forward to | Home | Reused in |
|---|---|---|---|---|
| **Information theory** | Entropy, cross-entropy, KL divergence, mutual information | Maximum likelihood *is* minimizing $\mathrm{KL}(\hat p_{\text{data}} \,\Vert\, p_{\text{model}})$ | Part 1 | 4, 6, 7, 11 |
| **Matrix calculus** | Gradients, Jacobians, Hessians, the vector chain rule | Backpropagation is a chain of vector–Jacobian products | Part 1 | 2, 7, 8, 10 |
| **Numerical stability & conditioning** | Overflow, underflow, log-sum-exp, condition number | Why a badly scaled Hessian makes gradient descent zig-zag | Part 1 | 2, 6, 7, 8 |
| **Convexity, Lagrange multipliers, KKT** | Convex sets and functions, duality, complementary slackness | Why only a few training points become support vectors | Part 1 | 2, 3, 8 |
| **Calculus of variations** | Derivatives with respect to a whole *function* | The Gaussian is the maximum-entropy density for fixed mean and variance | Part 1 | 6, 11 |
| **Exponential family & conjugate duality** | Natural parameters, log-partition function, conjugate priors, convex conjugates | Derivatives of $A(\boldsymbol\eta)$ generate the moments | Part 1 | 2, 5, 6, 11 |
| **RKHS & Mercer's theorem** | Positive-definite kernels, feature spaces, the representer theorem | Infinite-dimensional problems with finite-dimensional answers | Part 3 | 5, 11 |

Four formulas from the bridge carry a remarkable share of the whole subject. You need not understand them yet; just notice how often they come back.

$$
\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{p}\!\left[\log \frac{p(\mathbf{x})}{q(\mathbf{x})}\right] \;\ge\; 0
\qquad\text{(why we train the way we do)}
$$

$$
\frac{\partial L}{\partial \mathbf{x}} = \left(\frac{\partial \mathbf{y}}{\partial \mathbf{x}}\right)^{\!\top} \frac{\partial L}{\partial \mathbf{y}}
\qquad\text{(how gradients flow backwards through any layer } \mathbf{x} \mapsto \mathbf{y}\text{)}
$$

$$
p(\mathbf{x} \mid \boldsymbol\eta) = h(\mathbf{x}) \exp\!\big(\boldsymbol\eta^\top \mathbf{T}(\mathbf{x}) - A(\boldsymbol\eta)\big),
\qquad \nabla A(\boldsymbol\eta) = \mathbb{E}[\mathbf{T}(\mathbf{x})]
$$

$$
\log p(\mathbf{x}) = \underbrace{\mathbb{E}_{q}\!\left[\log \frac{p(\mathbf{x}, \mathbf{z})}{q(\mathbf{z})}\right]}_{\text{evidence lower bound}} + \mathrm{KL}\big(q(\mathbf{z}) \,\Vert\, p(\mathbf{z} \mid \mathbf{x})\big)
$$

The last identity alone drives EM (Part 5), variational inference (Part 6), and variational autoencoders and deep belief networks (Part 11). Learn it once, use it four times.

> [!KEY]
> **The dividing line.** If a standard first course in probability or linear algebra covers it, we assume it. If you would normally meet it for the first time *because of* machine learning, we teach it in full.

---

## 3. The Twelve Parts

Each entry gives the driving question, the contents, what it builds on, and an **exit test**. Treat the exit test as the real definition of "finished". *Load* is relative to the other Parts, so you can plan your own pace.

### Part 1: Foundations of Machine Learning, Learning Theory & the ML Math Bridge

**Driving question:** What does it mean to learn from data, and why should it ever work on data we have not seen?

- **Learning as a problem:** tasks, performance and experience; Mitchell's checkers player; concept learning, version spaces, and why a learner with no inductive bias cannot generalize.
- **Generalization:** polynomial curve fitting, capacity, the bias–variance decomposition, cross-validation, the curse of dimensionality, no free lunch.
- **Estimation and decisions:** maximum likelihood, MAP, full Bayes, conjugate priors, Bayesian model comparison and Occam's razor, decision theory, frequentist risk, the bootstrap.
- **Guarantees:** PAC learning, VC dimension, mistake bounds, confidence intervals and tests for comparing learners.
- **The math bridge:** everything marked "Part 1" in Section 2.2, plus inference in multivariate Gaussians.

**Builds on:** Section 2.1 only. **Load:** heavy; it pays for everything after it.

**Exit test:** Derive the bias–variance decomposition for squared loss. Then derive $m \ge \frac{1}{\epsilon}\left(\ln\lvert H\rvert + \ln\frac{1}{\delta}\right)$ for a consistent learner over a finite hypothesis space, and say in words what each symbol costs you.

### Part 2: Linear Models, Generalized Linear Models & Sparsity

**Driving question:** How far can a weighted sum take us?

- **Regression:** least squares as projection, SVD and the pseudoinverse, ridge, robust and Bayesian linear regression, the evidence approximation.
- **Classification:** Fisher's discriminant, the perceptron, Gaussian discriminant analysis, naive Bayes and text classification, logistic and softmax regression, Newton's method and IRLS, the Laplace approximation, Bayesian logistic regression.
- **Unification:** generalized linear models, probit regression, multi-task and mixed models, learning to rank.
- **Sparsity:** the lasso and why corners create zeros, coordinate descent, LARS, proximal methods, group and fused lasso, elastic net, automatic relevance determination.

**Builds on:** Part 1. **Load:** heavy.

**Exit test:** Show that the gradient of the logistic loss is $\mathbf{X}^\top(\boldsymbol\mu - \mathbf{y})$, that its Hessian is positive semidefinite, and explain geometrically why $\ell_1$ gives exact zeros while $\ell_2$ does not.

### Part 3: Instance-Based Learning, Kernel Methods, SVMs & Gaussian Processes

**Driving question:** What if we let the training data itself be the model?

- **Memory-based learning:** $k$-nearest neighbours, kernel density estimation, locally weighted regression, radial basis functions, case-based reasoning, lazy versus eager learning.
- **Kernels:** dual representations, the kernel trick, constructing kernels, Mercer's theorem and RKHS.
- **Sparse kernel machines:** maximum-margin classifiers, soft margins, the SVM dual, support vector regression, relevance vector machines.
- **Gaussian processes:** regression, classification, learning hyperparameters, links to linear smoothers and neural networks, scaling to large data.

**Builds on:** Part 1 (KKT, multivariate Gaussians), Part 2 (ridge, logistic loss). **Load:** medium.

**Exit test:** Derive the SVM dual and use complementary slackness to show that points strictly outside the margin get zero weight. Then show that the Gaussian process predictive mean equals kernel ridge regression with $\lambda = \sigma^2$.

### Part 4: Decision Trees, Rule & Evolutionary Learning, and Ensemble Methods

**Driving question:** Can we learn models people can read, and can many weak models make one strong one?

- **Trees:** ID3, information gain, Gini, CART, pruning, missing values, continuous attributes, additive models and MARS.
- **Rules and logic:** sequential covering, FOIL, induction as inverted deduction, inverse resolution.
- **Learning with prior knowledge:** explanation-based learning, KBANN, FOCL.
- **Evolutionary search:** genetic algorithms, genetic programming, the schema theorem.
- **Ensembles:** committees, bagging, random forests, AdaBoost, gradient boosting, stacking, error-correcting output codes, and why an ensemble is not Bayesian model averaging.

**Builds on:** Part 1 (entropy, bias–variance), Part 2 (loss functions). **Load:** medium.

**Exit test:** Compute the information gain of a split by hand. Then derive the AdaBoost vote weight as a forward stagewise step on exponential loss, and explain why bagging mainly reduces variance.

### Part 5: Unsupervised Learning, Clustering, EM & Latent Variable Models

**Driving question:** With no labels at all, what hidden structure can we recover?

- **Clustering:** $K$-means, kernel $K$-medoids, hierarchical, spectral, affinity propagation, Dirichlet process mixtures, biclustering, evaluating clusterings.
- **EM:** Gaussian, Bernoulli and Student mixtures, missing data, mixtures of experts, and the general proof.
- **Continuous latent variables:** PCA (three derivations), probabilistic PCA, factor analysis, ICA, slow feature analysis, kernel PCA, nonlinear manifolds.
- **Discrete and relational data:** latent Dirichlet allocation and its extensions, non-negative matrix factorization, collaborative filtering, stochastic block models.

**Builds on:** Parts 1 and 2; Part 3 for kernel and spectral methods. **Load:** heavy.

**Exit test:** Prove that one EM iteration cannot decrease the log-likelihood. Then obtain $K$-means as the $\sigma^2 \to 0$ limit of EM on spherical Gaussians.

### Part 6: Probabilistic Graphical Models & Exact/Approximate Inference

**Driving question:** How do we reason with hundreds of interacting uncertain quantities without exponential cost?

- **Representation:** Bayesian networks, d-separation, Markov random fields, Hammersley–Clifford, conditional random fields, structural SVMs, influence diagrams.
- **Exact inference:** variable elimination, sum-product, max-sum, junction trees.
- **Sequential models:** Markov chains, PageRank, hidden Markov models (forward–backward, Viterbi, Baum–Welch), Kalman filters, switching models.
- **Variational inference:** mean field, variational Bayes, local bounds, loopy belief propagation, expectation propagation, MAP by graph cuts and linear programming.
- **Monte Carlo:** rejection and importance sampling, particle filters, Gibbs, Metropolis–Hastings, slice sampling, Hamiltonian Monte Carlo, annealing.
- **Structure learning:** Chow–Liu trees, Bayesian network search, causal graphs, the graphical lasso.

**Builds on:** Parts 1 and 5. **Load:** the heaviest Part. Take it in two passes: representation and exact inference first, approximate inference second.

**Exit test:** Show that forward–backward is sum-product on a chain. Then explain why minimizing $\mathrm{KL}(q \,\Vert\, p)$ with a factorized $q$ tends to underestimate variance.

### Part 7: Neural Network Foundations, Backpropagation & Universal Approximation

**Driving question:** What if the features themselves were learned?

- **From neuron to network:** perceptrons to sigmoid neurons, layers, matrix dimensions, vectorization, activation functions, symmetry breaking.
- **Output units and losses:** why cross-entropy beats squared error for classification, softmax with log-likelihood, mixture density networks.
- **Backpropagation:** computational graphs, the four fundamental equations, full matrix form, Jacobians and Hessians, automatic differentiation.
- **Expressive power:** universal approximation (Nielsen's visual proof), and why depth can be exponentially more compact than width.

**Builds on:** Part 1 (matrix calculus), Part 2 (logistic and softmax regression). **Load:** medium.

**Exit test:** Derive all four backpropagation equations, show that $\boldsymbol\delta^{L} = \mathbf{a}^{L} - \mathbf{y}$ for softmax with cross-entropy, and implement a two-layer network in NumPy that passes a gradient check.

### Part 8: Training Dynamics, Optimization, Regularization & Practical ML Strategy (including Coursera C2 & C3)

**Driving question:** The network is correct on paper. Why does it not train, and what should I try next?

- **Why training is hard:** vanishing and exploding gradients, ill-conditioning, saddle points, plateaus.
- **Optimizers:** mini-batch SGD, momentum, Nesterov, RMSProp, Adam, learning-rate schedules, second-order methods.
- **Conditioning tricks:** input normalization, Xavier and He initialization, batch normalization.
- **Regularization:** weight decay, dropout, early stopping, augmentation, multi-task learning, tangent propagation and EBNN, adversarial training, Bayesian neural networks.
- **Practical strategy (C2 & C3):** hyperparameter search, orthogonalization, single-number metrics, human-level performance, avoidable bias, error analysis, train-dev sets, data mismatch, transfer and end-to-end learning, large-scale training.

**Builds on:** Part 7; Part 2 (ridge, lasso). **Load:** heavy, and the most useful in daily practice.

**Exit test:** Human error 0%, training 1%, train-dev 1.5%, dev 10%. Name the main problem and two sensible next actions. Then show, for a quadratic loss, why early stopping behaves like $\ell_2$ regularization.

### Part 9: Convolutional Neural Networks & Computer Vision (including Coursera C4)

**Driving question:** How do we build the structure of images into the network?

- **Foundations:** convolution versus cross-correlation, padding, stride, volumes, pooling, parameter sharing, equivariance, convolution as an infinitely strong prior.
- **Architectures:** LeNet-5, AlexNet, VGG, ResNet, Inception, MobileNet, EfficientNet, transfer learning.
- **Detection and segmentation:** localization, sliding windows as convolution, YOLO, IoU, non-max suppression, anchor boxes, region proposals, U-Net.
- **Special applications:** face verification with Siamese networks and triplet loss, neural style transfer, 1D and 3D convolutions.

**Builds on:** Parts 7 and 8. **Load:** medium.

**Exit test:** For a $28 \times 28 \times 192$ input, give the output size and parameter count of 32 same-padded $5 \times 5$ filters. Then insert a 16-channel $1 \times 1$ bottleneck and compute how many multiplications you save.

### Part 10: Sequence Models — RNNs, LSTMs, Embeddings, Attention & Transformers (including Coursera C5)

**Driving question:** How do we model data whose meaning lives in its order?

- **Recurrence:** unfolding, backpropagation through time, long-term dependencies, GRU, LSTM, bidirectional, deep and recursive networks, echo state networks, explicit memory.
- **Words as vectors:** embeddings, Word2Vec, negative sampling, GloVe, analogies, debiasing.
- **Sequence to sequence:** encoder–decoder models, beam search and its error analysis, BLEU, attention, speech and CTC.
- **Transformers:** queries, keys and values, scaled dot-product and multi-head attention, positional encoding, masking, the full architecture.

**Builds on:** Parts 7 and 8; Part 6 (hidden Markov models) for perspective. **Load:** heavy.

**Exit test:** Show which matrix product makes recurrent gradients vanish and how the LSTM cell avoids it. Then show that for independent, zero-mean, unit-variance components, $\mathbf{q}^\top\mathbf{k}$ has variance $d_k$, which is why attention divides by $\sqrt{d_k}$.

### Part 11: Representation Learning, Autoencoders, Energy-Based & Deep Generative Models

**Driving question:** Can a machine discover good representations, and then imagine new data?

- **Representations:** distributed codes, local versus non-local generalization, disentangling causes, sparse coding, greedy layer-wise pretraining.
- **Autoencoders:** undercomplete, sparse, denoising, contractive, and their link to manifolds.
- **Energy-based models:** Boltzmann machines, RBMs, contrastive divergence, the partition function, score matching, noise-contrastive estimation.
- **Deep generative models:** deep belief networks, deep Boltzmann machines, variational autoencoders, generative adversarial networks, autoregressive networks, generative stochastic networks, and how to evaluate them.

**Builds on:** Parts 5, 6 and 8. **Load:** heavy.

**Exit test:** Derive the evidence lower bound and explain why the reparameterization trick is needed. Then write the RBM log-likelihood gradient as a positive phase minus a negative phase, and say what contrastive divergence approximates.

### Part 12: Reinforcement Learning, Decision Atlas & Cross-Source Mastery Checkpoints

**Driving question:** How do we learn by acting, and how do we choose among everything we have learned?

- **Reinforcement learning:** Markov decision processes, value functions, Q-learning and its convergence, nondeterministic rewards, temporal-difference learning, function approximation, the link to dynamic programming, exploration versus exploitation, bandits in recommendation.
- **Decision atlas:** which method to use, given data size, label availability, structure, need for uncertainty, interpretability and compute.
- **Mastery checkpoints:** cumulative problems that force several sources and several Parts to work together.
- **Closing perspective:** knowledge and reasoning in neural systems, the future of neural networks, and whether there is a simple algorithm for intelligence.

**Builds on:** everything; RL itself needs mainly Parts 1, 6 and 7. **Load:** medium.

**Exit test:** Run $\hat Q(s,a) \leftarrow r + \gamma \max_{a'} \hat Q(s',a')$ by hand on a four-state deterministic world until it stops changing. Then defend, in one paragraph each, your choice of model for three unfamiliar problems.

---

## 4. How the Parts Connect

### 4.1 Dependency diagram

Solid arrows mean "study this first". Dotted arrows mean "this will deepen your understanding, but you can proceed without it".

```mermaid
flowchart LR
    P1["<b>Part 1</b><br/>Foundations &<br/>Math Bridge"]
    P2["<b>Part 2</b><br/>Linear Models<br/>& Sparsity"]
    P3["<b>Part 3</b><br/>Kernels, SVMs<br/>& GPs"]
    P4["<b>Part 4</b><br/>Trees, Rules<br/>& Ensembles"]
    P5["<b>Part 5</b><br/>Clustering, EM<br/>& Latents"]
    P6["<b>Part 6</b><br/>Graphical Models<br/>& Inference"]
    P7["<b>Part 7</b><br/>Neural Nets<br/>& Backprop"]
    P8["<b>Part 8</b><br/>Training &<br/>ML Strategy"]
    P9["<b>Part 9</b><br/>CNNs &<br/>Vision"]
    P10["<b>Part 10</b><br/>Sequences &<br/>Transformers"]
    P11["<b>Part 11</b><br/>Representation &<br/>Generative Models"]
    P12["<b>Part 12</b><br/>RL, Atlas &<br/>Mastery"]

    P1 --> P2
    P2 --> P3
    P2 --> P4
    P2 --> P5
    P2 --> P7
    P5 --> P6
    P7 --> P8
    P8 --> P9
    P8 --> P10
    P6 --> P11
    P8 --> P11
    P4 --> P12
    P9 --> P12
    P10 --> P12
    P11 --> P12

    P3 -.-> P5
    P6 -.-> P10
    P9 -.-> P10

    classDef core fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef classic fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef prob fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef deep fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef cap fill:#f1f5f9,stroke:#0f172a,color:#0f172a

    class P1,P2 core
    class P3,P4 classic
    class P5,P6 prob
    class P7,P8,P9,P10,P11 deep
    class P12 cap
```

*Blue: shared core. Green: classical methods. Purple: probabilistic modelling. Orange: deep learning. Grey: capstone.*

### 4.2 What actually travels along the important arrows

| Arrow | The idea being handed over |
|---|---|
| 1 → 2 | Maximum likelihood turns a noise assumption into a loss function; convexity guarantees we can minimize it |
| 2 → 3 | Ridge regression rewritten in terms of inner products becomes kernel regression |
| 2 → 4 | Boosting is a stagewise additive model built on Part 2's loss functions |
| 2 → 7 | Logistic regression is a one-neuron network; stack it and you have deep learning |
| 5 → 6 | EM's lower bound, with an approximate posterior, becomes variational inference |
| 6 ⇢ 10 | Hidden Markov models and recurrent networks share the unrolled-chain picture; one sums over discrete states, the other propagates a continuous vector |
| 7 → 8 | Knowing the gradient exactly is what lets you see why it vanishes |
| 6 and 8 → 11 | Deep generative models are probabilistic models (6) trained like deep networks (8) |
| 9 ⇢ 10 | Residual connections, introduced for vision, reappear in every Transformer block |
| All → 12 | The atlas compares methods, so you must have met them |

### 4.3 Choose your route

| Route | For you if… | Order |
|---|---|---|
| **Complete** (recommended) | You want full mastery | 1 → 2 → 3 → 4 → 5 → 6 → 7 → 8 → 9 → 10 → 11 → 12 |
| **Deep learning first** | You need neural networks soon | 1 → 2 → 7 → 8 → 9 → 10, then 5 → 6 → 11, then 3, 4, 12 |
| **Probabilistic** | You are heading toward research or Bayesian modelling | 1 → 2 → 3 → 5 → 6 → 7 → 8 → 11, then the rest |
| **Applied practitioner** | You must ship models on real data | 1 → 2 → 4 → 7 → 8 → 9 or 10, then the Part 12 atlas |

> [!TEACHER NOTE]
> Every route begins 1 → 2. Students who jump straight to Part 7 usually come back, because "why cross-entropy?", "why does weight decay work?" and "what is softmax really?" are all Part 1 and Part 2 questions.

---

## 5. Complete Cross-Source Coverage Matrix

**How to read this.** *Home* is the one Part where the material is taught in full. *Also used in* lists Parts that rely on it. When a chapter covers topics that belong in different places, it is split and every piece is listed. "Assumed" means it is in the background list of Section 2.1.

### 5.1 The whole library at a glance

Cells list the chapters or sections whose **home** is that Part.

| Part | Bishop | Murphy | Goodfellow | Mitchell | Nielsen | Bengio FTML | Ng |
|---|---|---|---|---|---|---|---|
| **1** | 1, 2.1–2.4, 3.2, 3.4, 7.1.5, App A, D, E | 1, 2.6–2.8, 3.1–3.4, 4.1, 4.3–4.6, 5, 6 | 1.1, 3.10, 3.12–3.13, 4, 5.1–5.8, 5.10–5.11 | 1, 2, 5, 6.1–6.8, 7 | — | — | — |
| **2** | 3.1, 3.3, 3.5–3.6, 4 | 3.5, 4.2, 7, 8, 9, 13.1–13.7 | 2.8–2.9 | 4.4, 6.9–6.10 | — | — | — |
| **3** | 2.5, 6, 7.1.1–7.1.4, 7.2 | 14 (except 14.4.2, 14.4.4), 15 | — | 8 | — | — | — |
| **4** | 14.1–14.4 | 16.1–16.4, 16.6–16.8 | — | 3, 9, 10, 11, 12 (except 12.4) | — | — | — |
| **5** | 9, 12 (except 12.4.2), 14.5 | 11, 12, 14.4.2, 14.4.4, 25, 27.1–27.6 | 2.12, 13.1–13.3, 13.5 | 6.12 | — | — | — |
| **6** | 8, 10, 11, 13 | 10, 17–24, 26 | 3.14, 16, 17, 19.1–19.2, 19.4 | 6.11 | — | — | — |
| **7** | 5.1–5.4, 5.6 | 16.5.2–16.5.5 | 1.2, 6 | 4.1–4.3, 4.5, 4.6.1–4.6.4, 4.7 | 1, 2, 3 (costs, neurons), 4 | 2, 4.1 | C1 |
| **8** | 5.5 (except 5.5.6), 5.7 | 16.5.6–16.5.7 | 5.9, 7, 8, 11, 12.1 | 4.6.5, 4.8 (except 4.8.3), 12.4 | 3 (the rest), 5 | 4.2 | C2, C3 |
| **9** | 5.5.6 | 16.5.1 | 9, 12.2 | — | 6 (main) | 4.5 | C4 |
| **10** | — | — | 10, 12.3–12.4 | 4.8.3 | 6 (RNNs, LSTMs) | — | C5 |
| **11** | 12.4.2 | 13.8, 27.7, 28 | 13.4, 14, 15, 18, 19.3, 19.5, 20 | — | 6 (DBNs) | 1, 3, 4.3–4.4, 4.6, 5–10 | — |
| **12** | — | — | 12.5 | 13 | 6 (future), Appendix | — | — |
| **Assumed** | App B, App C | 2.1–2.5 | 2.1–2.7, 2.10–2.11, 3.1–3.9, 3.11 | — | — | — | — |

### 5.2 Bishop — *Pattern Recognition and Machine Learning*

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **1** Introduction | 1.1–1.6: curve fitting, probability, model selection, curse of dimensionality, decision theory, information theory | Part 1 | all |
| **2** Probability Distributions | 2.1–2.4: beta, Dirichlet, multivariate Gaussian, Student's t, periodic variables, exponential family | Part 1 | 2, 5, 6 |
| | 2.5: kernel density estimators, nearest neighbours | Part 3 | 5 |
| **3** Linear Models for Regression | 3.1, 3.3, 3.5, 3.6: basis functions, Bayesian regression, evidence, limits of fixed bases | Part 2 | 3, 7 |
| | 3.2 bias–variance; 3.4 Bayesian model comparison | Part 1 | 2, 8 |
| **4** Linear Models for Classification | 4.1–4.5: discriminants, generative and discriminative models, Laplace approximation, Bayesian logistic regression | Part 2 | 7, 8 |
| **5** Neural Networks | 5.1–5.4: network functions, training, backpropagation, Jacobian and Hessian | Part 7 | 8 |
| | 5.6: mixture density networks | Part 7 | 11 |
| | 5.5.1–5.5.5, 5.5.7: consistent priors, early stopping, invariances, tangent propagation, soft weight sharing | Part 8 | 4 |
| | 5.5.6: convolutional networks | Part 9 | 8 |
| | 5.7: Bayesian neural networks | Part 8 | 2, 6 |
| **6** Kernel Methods | 6.1–6.4: duals, constructing kernels, RBF networks, Gaussian processes | Part 3 | 5 |
| **7** Sparse Kernel Machines | 7.1.1–7.1.4, 7.2: maximum margin, soft margin, multiclass, SVR, relevance vector machines | Part 3 | 2 |
| | 7.1.5: computational learning theory | Part 1 | 3 |
| **8** Graphical Models | 8.1–8.4: Bayesian networks, conditional independence, Markov random fields, sum-product, max-sum | Part 6 | 11 |
| **9** Mixture Models and EM | 9.1–9.4: $K$-means, Gaussian and Bernoulli mixtures, general EM | Part 5 | 6 |
| **10** Approximate Inference | 10.1–10.7: variational inference, variational mixtures and regression, local bounds, expectation propagation | Part 6 | 11 |
| **11** Sampling Methods | 11.1–11.6: basic sampling, MCMC, Gibbs, slice, hybrid Monte Carlo, partition function | Part 6 | 11 |
| **12** Continuous Latent Variables | 12.1–12.3, 12.4.1, 12.4.3: PCA, probabilistic PCA, factor analysis, kernel PCA, ICA, manifolds | Part 5 | 11 |
| | 12.4.2: autoassociative neural networks | Part 11 | 5 |
| **13** Sequential Data | 13.1–13.3: Markov models, hidden Markov models, linear dynamical systems, particle filters | Part 6 | 10 |
| **14** Combining Models | 14.1–14.4: model averaging, committees, boosting, trees | Part 4 | 8 |
| | 14.5: conditional mixtures, mixtures of experts | Part 5 | 4 |
| **App A** Data Sets | Handwritten digits, oil flow, Old Faithful, synthetic data | Part 1 | examples throughout |
| **App B** Probability Distributions | Reference sheet | Assumed | 1, 2 |
| **App C** Properties of Matrices | Reference sheet; its matrix-derivative identities are taught in the Part 1 bridge | Assumed | 1, 2, 7 |
| **App D** Calculus of Variations | Functional derivatives, Euler–Lagrange | Part 1 | 6 |
| **App E** Lagrange Multipliers | Equality and inequality constraints, KKT | Part 1 | 3 |

### 5.3 Murphy — *Machine Learning: A Probabilistic Perspective*

#### Chapters 1–9: foundations and linear models

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **1** Introduction | 1.1–1.4: types of learning, basic concepts, no free lunch | Part 1 | all |
| **2** Probability | 2.1–2.5: rules, common distributions, joint distributions | Assumed | 1 |
| | 2.6–2.8: transformations of variables, Monte Carlo, information theory | Part 1 | 6, 11 |
| **3** Generative Models for Discrete Data | 3.1–3.4: Bayesian concept learning, beta-binomial, Dirichlet-multinomial | Part 1 | 5 |
| | 3.5: naive Bayes, log-sum-exp, bag of words | Part 2 | 6 |
| **4** Gaussian Models | 4.1, 4.3–4.6: MLE and maximum entropy, joint Gaussian inference, linear Gaussian systems, Wishart, posterior over parameters | Part 1 | 3, 5, 6 |
| | 4.2: Gaussian discriminant analysis | Part 2 | 5 |
| **5** Bayesian Statistics | 5.1–5.7: MAP, model selection, priors, hierarchical and empirical Bayes, decision theory | Part 1 | 2, 6 |
| **6** Frequentist Statistics | 6.1–6.6: sampling distributions, risk, estimators, empirical risk minimization, pathologies | Part 1 | 8 |
| **7** Linear Regression | 7.1–7.6: MLE, robust, ridge, Bayesian regression | Part 2 | 3, 8 |
| **8** Logistic Regression | 8.1–8.6: fitting, Bayesian treatment, online learning, generative versus discriminative | Part 2 | 7, 8 |
| **9** GLMs and the Exponential Family | 9.1–9.7: exponential family, GLMs, probit, multi-task, mixed models, ranking | Part 2 | 1, 6 |

#### Chapters 10–19: structure, latent variables and kernels

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **10** Directed Graphical Models | 10.1–10.6: Bayes nets, learning, d-separation, influence diagrams | Part 6 | 12 |
| **11** Mixture Models and EM | 11.1–11.6: mixtures, mixtures of experts, EM theory and variants, missing data | Part 5 | 4, 6 |
| **12** Latent Linear Models | 12.1–12.6: factor analysis, PCA, choosing dimensions, multi-view data, ICA | Part 5 | 11 |
| **13** Sparse Linear Models | 13.1–13.7: spike and slab, lasso, algorithms, extensions, non-convex penalties, ARD | Part 2 | 3, 8 |
| | 13.8: sparse coding, compressed sensing | Part 11 | 5 |
| **14** Kernels | 14.1–14.3, 14.4.1, 14.4.3, 14.5–14.7: kernel functions, kernel ridge, SVMs, kernel density and regression | Part 3 | 5 |
| | 14.4.2 kernel $K$-medoids; 14.4.4 kernel PCA | Part 5 | 3 |
| **15** Gaussian Processes | 15.1–15.6: regression, GLM likelihoods, links to other methods, GP latent variable model, large data | Part 3 | 5 |
| **16** Adaptive Basis Function Models | 16.1–16.4: CART, random forests, additive models, boosting | Part 4 | 12 |
| | 16.5.1: convolutional networks | Part 9 | 7 |
| | 16.5.2–16.5.5: other networks, history, backpropagation, identifiability | Part 7 | 8 |
| | 16.5.6–16.5.7: regularization, Bayesian neural networks | Part 8 | 7 |
| | 16.6–16.8: ensembles, experimental comparison, interpreting black boxes | Part 4 | 12 |
| **17** Markov and Hidden Markov Models | 17.1–17.6: language models, PageRank, HMM inference, learning, generalizations | Part 6 | 10 |
| **18** State Space Models | 18.1–18.6: Kalman filter and smoother, EKF, UKF, hybrid models | Part 6 | 10 |
| **19** Undirected Graphical Models | 19.1–19.7: MRFs, learning, conditional random fields, structural SVMs | Part 6 | 3, 11 |

#### Chapters 20–28: inference, discrete latents and deep learning

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **20** Exact Inference | 20.1–20.5: belief propagation, variable elimination, junction tree, intractability | Part 6 | 5 |
| **21** Variational Inference | 21.1–21.8: mean field, variational Bayes, VBEM, local bounds | Part 6 | 11 |
| **22** More Variational Inference | 22.1–22.6: loopy BP, marginal polytope, EP, MAP estimation | Part 6 | 11 |
| **23** Monte Carlo Inference | 23.1–23.6: rejection and importance sampling, particle filtering | Part 6 | 11 |
| **24** MCMC Inference | 24.1–24.7: Gibbs, Metropolis–Hastings, diagnostics, auxiliary variables, annealing | Part 6 | 11 |
| **25** Clustering | 25.1–25.6: Dirichlet processes, affinity propagation, spectral, hierarchical, biclustering | Part 5 | 6 |
| **26** Graphical Model Structure Learning | 26.1–26.8: trees, DAGs, latent structure, causal DAGs, graphical lasso | Part 6 | 2 |
| **27** Latent Variable Models for Discrete Data | 27.1–27.6: LDA and extensions, graph and relational models, matrix factorization | Part 5 | 6, 12 |
| | 27.7: restricted Boltzmann machines | Part 11 | 6 |
| **28** Deep Learning | 28.1–28.5: deep generative models, deep autoencoders, applications | Part 11 | 7, 8 |

### 5.4 Goodfellow, Bengio & Courville — *Deep Learning*

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **1** Introduction | 1.1: representation and the scope of the field | Part 1 | 11 |
| | 1.2: historical trends | Part 7 | 9 |
| **2** Linear Algebra | 2.1–2.7, 2.10–2.11: basics | Assumed | all |
| | 2.8–2.9: SVD and the pseudoinverse | Part 2 | 5 |
| | 2.12: PCA from linear algebra alone | Part 5 | 11 |
| **3** Probability and Information Theory | 3.1–3.9, 3.11: basics | Assumed | all |
| | 3.10, 3.12, 3.13: sigmoid and softplus, continuous variables, information theory | Part 1 | 7, 11 |
| | 3.14: structured probabilistic models | Part 6 | 11 |
| **4** Numerical Computation | 4.1–4.5: overflow, conditioning, gradient-based and constrained optimization | Part 1 | 3, 8 |
| **5** Machine Learning Basics | 5.1–5.8, 5.10, 5.11: capacity, estimators, MLE, Bayesian statistics, motivation for deep learning | Part 1 | 2, 3, 5, 11 |
| | 5.9: stochastic gradient descent | Part 8 | 2, 7 |
| **6** Deep Feedforward Networks | 6.1–6.6: XOR, output and hidden units, architecture, backpropagation, history | Part 7 | 8 |
| **7** Regularization for Deep Learning | 7.1–7.14: penalties, augmentation, early stopping, dropout, adversarial training, tangent methods | Part 8 | 4, 9, 11 |
| **8** Optimization for Training Deep Models | 8.1–8.7: challenges, algorithms, initialization, adaptive rates, second-order methods, batch normalization | Part 8 | 9, 10 |
| **9** Convolutional Networks | 9.1–9.11: operation, motivation, pooling, variants, structured outputs, neuroscience | Part 9 | 11 |
| **10** Sequence Modeling | 10.1–10.12: RNNs, bidirectional, encoder–decoder, recursive, echo state, LSTM, explicit memory | Part 10 | 8 |
| **11** Practical Methodology | 11.1–11.6: metrics, baselines, more data, hyperparameters, debugging | Part 8 | 12 |
| **12** Applications | 12.1: large-scale deep learning | Part 8 | 9 |
| | 12.2: computer vision | Part 9 | 8 |
| | 12.3–12.4: speech recognition, natural language processing | Part 10 | 11 |
| | 12.5: recommenders, exploration and exploitation, knowledge and question answering | Part 12 | 5, 10 |
| **13** Linear Factor Models | 13.1–13.3, 13.5: probabilistic PCA, factor analysis, ICA, slow features, manifold view | Part 5 | 11 |
| | 13.4: sparse coding | Part 11 | 2 |
| **14** Autoencoders | 14.1–14.9: undercomplete, regularized, denoising, contractive, manifolds | Part 11 | 5 |
| **15** Representation Learning | 15.1–15.6: pretraining, transfer, disentangling, distributed representations, depth | Part 11 | 7, 8 |
| **16** Structured Probabilistic Models | 16.1–16.7: graphs, sampling, inference, the deep learning approach | Part 6 | 11 |
| **17** Monte Carlo Methods | 17.1–17.5: importance sampling, MCMC, Gibbs, mixing | Part 6 | 11 |
| **18** Confronting the Partition Function | 18.1–18.7: contrastive divergence, pseudolikelihood, score matching, NCE | Part 11 | 6 |
| **19** Approximate Inference | 19.1, 19.2, 19.4: inference as optimization, EM, variational inference | Part 6 | 5, 11 |
| | 19.3 MAP inference and sparse coding; 19.5 learned approximate inference | Part 11 | 6 |
| **20** Deep Generative Models | 20.1–20.15: Boltzmann machines, DBNs, directed generative nets, VAEs, GANs, evaluation | Part 11 | 9 |

### 5.5 Mitchell — *Machine Learning*

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **1** Introduction | 1.1–1.5: well-posed problems, designing a checkers learner, issues | Part 1 | 12 |
| **2** Concept Learning | 2.1–2.8: Find-S, version spaces, candidate elimination, inductive bias | Part 1 | 4 |
| **3** Decision Tree Learning | 3.1–3.8: ID3, inductive bias, overfitting, practical issues | Part 4 | 1 |
| **4** Artificial Neural Networks | 4.1–4.3, 4.5, 4.6.1–4.6.4, 4.7: motivation, backpropagation, hidden representations, face recognition | Part 7 | 9 |
| | 4.4: perceptrons and the delta rule | Part 2 | 7 |
| | 4.6.5, 4.8.1, 4.8.2, 4.8.4: overfitting, alternative errors and minimizers, dynamic structure | Part 8 | 7 |
| | 4.8.3: recurrent networks | Part 10 | 7 |
| **5** Evaluating Hypotheses | 5.1–5.7: sample and true error, confidence intervals, comparing learners | Part 1 | 8 |
| **6** Bayesian Learning | 6.1–6.8: MAP, maximum likelihood, minimum description length, Bayes optimal and Gibbs classifiers | Part 1 | 2 |
| | 6.9–6.10: naive Bayes, classifying text | Part 2 | 10 |
| | 6.11: Bayesian belief networks | Part 6 | 5 |
| | 6.12: the EM algorithm | Part 5 | 6 |
| **7** Computational Learning Theory | 7.1–7.6: PAC learning, VC dimension, mistake bounds, weighted majority | Part 1 | 3, 4 |
| **8** Instance-Based Learning | 8.1–8.7: nearest neighbours, locally weighted regression, RBFs, case-based reasoning | Part 3 | 1 |
| **9** Genetic Algorithms | 9.1–9.8: operators, schema theorem, genetic programming, Baldwin effect | Part 4 | 8 |
| **10** Learning Sets of Rules | 10.1–10.8: sequential covering, FOIL, inverse resolution | Part 4 | 1 |
| **11** Analytical Learning | 11.1–11.5: explanation-based learning, search control | Part 4 | 12 |
| **12** Combining Inductive and Analytical Learning | 12.1–12.3, 12.5–12.7: KBANN, FOCL | Part 4 | 7 |
| | 12.4: TangentProp and EBNN | Part 8 | 4 |
| **13** Reinforcement Learning | 13.1–13.8: Q-learning, exploration, nondeterministic case, temporal differences, dynamic programming | Part 12 | 6 |

### 5.6 Nielsen — *Neural Networks and Deep Learning*

| Chapter | Sections and content | Home | Also used in |
|---|---|---|---|
| **1** Recognizing handwritten digits | Perceptrons, sigmoid neurons, architecture, gradient descent, the first network in code | Part 7 | 2, 8 |
| **2** How backpropagation works | Matrix form, two assumptions on the cost, Hadamard product, four equations and proofs, code, the big picture | Part 7 | 8, 9 |
| **3** Improving the way networks learn | Cross-entropy, softmax, other models of the artificial neuron | Part 7 | 2 |
| | Overfitting and regularization, dropout, weight initialization, code revisited, choosing hyperparameters, Hessian technique, momentum, "On stories in neural networks" | Part 8 | 7 |
| **4** Neural nets can compute any function | Visual proof of universality, many inputs, beyond sigmoid neurons | Part 7 | 11 |
| **5** Why are deep networks hard to train? | Vanishing and unstable gradients | Part 8 | 10 |
| **6** Deep learning | Convolutional networks, in practice and in code; progress in image recognition | Part 9 | 8 |
| | Other approaches: recurrent networks, LSTM units | Part 10 | 9 |
| | Other approaches: deep belief nets, generative models, Boltzmann machines | Part 11 | 6 |
| | On the future of neural networks | Part 12 | 11 |
| **Appendix** | Is there a *simple* algorithm for intelligence? | Part 12 | 1 |

### 5.7 Bengio FTML — *Learning Deep Architectures for AI*

| Section | Content | Home | Also used in |
|---|---|---|---|
| **§1** Introduction | 1.1–1.4: training deep architectures, shared features, desiderata for learning AI | Part 11 | 7 |
| **§2** Theoretical Advantages of Deep Architectures | 2.1–2.2: circuit complexity, informal arguments | Part 7 | 11 |
| **§3** Local vs Non-Local Generalization | 3.1–3.2: limits of local templates, distributed representations | Part 11 | 3, 4 |
| **§4** Neural Networks for Deep Architectures | 4.1: multi-layer networks | Part 7 | 8 |
| | 4.2: the challenge of training deep networks | Part 8 | 7 |
| | 4.3, 4.4, 4.6: unsupervised learning, deep generative architectures, autoencoders | Part 11 | 5 |
| | 4.5: convolutional networks | Part 9 | 11 |
| **§5** Energy-Based Models and Boltzmann Machines | 5.1–5.4: products of experts, RBMs, contrastive divergence and its justification | Part 11 | 6 |
| **§6** Greedy Layer-Wise Training | 6.1–6.3: deep belief networks, stacked autoencoders, partial supervision | Part 11 | 8 |
| **§7** Variants of RBMs and Autoencoders | 7.1–7.6: sparse, denoising, lateral, conditional, temporal and factored models | Part 11 | 10 |
| **§8** Stochastic Variational Bounds | 8.1–8.3: unfolding RBMs, justifying greedy training, wake–sleep | Part 11 | 6 |
| **§9** Looking Forward | 9.1–9.3: continuation methods, curriculum learning, why unsupervised learning matters, open questions | Part 11 | 8 |
| **§10** Conclusion | Summary | Part 11 | — |

### 5.8 Andrew Ng — DeepLearning.AI Courses 1–5

Every row covers the PDF notes, the lecture slides, the quiz and the lab for that week. "Helpers only" means your archive has the support code and images for that lab but not the notebook itself.

#### Course 1 — Neural Networks and Deep Learning (home: Part 7)

| Week | Notes and slides | Quiz | Coding assignment | Also used in |
|---|---|---|---|---|
| **C1 W1** | What a neural network is, why deep learning took off | Introduction to deep learning | — | 1 |
| **C1 W2** | Logistic regression as a network, computation graphs, vectorization, broadcasting; four handouts on notation, binary classification, logistic regression and its cost | Neural Network Basics | Python Basics with NumPy; Logistic Regression as a Neural Network | 2 |
| **C1 W3** | Shallow networks, activations, backpropagation, random initialization | Shallow Neural Networks | Planar data classification (helpers only) | 8 |
| **C1 W4** | Deep $L$-layer networks, dimensions, forward and backward blocks, hyperparameters | Key concepts on Deep Neural Networks | Building a deep network step by step; Image classification application (helpers only) | 8 |

#### Course 2 — Improving Deep Neural Networks (home: Part 8)

| Week | Notes and slides | Quiz | Coding assignment | Also used in |
|---|---|---|---|---|
| **C2 W1** | Train/dev/test, bias and variance, L2, dropout, normalizing inputs, initialization, gradient checking | Not in archive | Regularization (helpers only) | 7 |
| **C2 W2** | Mini-batches, weighted averages, momentum, RMSprop, Adam, decay, local optima | Not in archive | Optimization methods (helpers only) | 9, 10 |
| **C2 W3** | Hyperparameter tuning, batch normalization, softmax, TensorFlow | Not in archive | TensorFlow, hand-sign digits (helpers only) | 2, 9 |

#### Course 3 — Structuring Machine Learning Projects (home: Part 8)

| Week | Notes and slides | Quiz | Coding assignment | Also used in |
|---|---|---|---|---|
| **C3 W1** | Orthogonalization, single-number and satisficing metrics, dev/test design, human-level performance, avoidable bias (slides plus 11 handouts) | Bird recognition in Peacetopia (case study) | None by design | 1, 12 |
| **C3 W2** | Error analysis, mislabeled data, mismatched distributions, transfer, multi-task and end-to-end learning (slides plus 8 handouts) | Autonomous driving (case study) | None by design | 11, 12 |

#### Course 4 — Convolutional Neural Networks (home: Part 9)

| Week | Notes and slides | Quiz | Coding assignment | Also used in |
|---|---|---|---|---|
| **C4 W1** | Edge detection, padding, stride, volumes, pooling | The basics of ConvNets | Convolution step by step; Convolution application | 7 |
| **C4 W2** | LeNet-5, AlexNet, VGG, ResNet, $1 \times 1$ convolutions, Inception, MobileNet, EfficientNet, transfer learning | Deep convolutional models | Keras tutorial (Happy House); Residual Networks; Transfer learning with MobileNet | 8 |
| **C4 W3** | Localization, YOLO, IoU, non-max suppression, anchors, U-Net | Detection algorithms | Image segmentation with U-Net; Car detection (helpers only) | 8 |
| **C4 W4** | Face verification, Siamese networks, triplet loss, style transfer, 1D and 3D convolutions | Face Recognition and Neural Style Transfer | Face recognition; Neural style transfer | 11 |

#### Course 5 — Sequence Models (home: Part 10)

| Week | Notes and slides | Quiz | Coding assignment | Also used in |
|---|---|---|---|---|
| **C5 W1** | RNNs, backpropagation through time, language models, GRU, LSTM, bidirectional and deep RNNs | Recurrent Neural Networks | Jazz improvisation with an LSTM; Building an RNN step by step and Dinosaur Island (helpers only) | 6 |
| **C5 W2** | Embeddings, Word2Vec, negative sampling, GloVe, sentiment, debiasing | NLP and Word Embeddings (PDF only) | Operations on word vectors; Emojify | 11 |
| **C5 W3** | Encoder–decoder, beam search, BLEU, attention, speech, trigger words | Sequence models and Attention mechanisms | Neural machine translation with attention; Trigger word detection | 6 |
| **C5 W4** | Self-attention, multi-head attention, positional encoding, Transformer | Not in archive | Transformer network; Named entity recognition; Question answering | 11 |

> [!KEY]
> **Gaps in the archive.** The Course 2 quizzes and the Course 5 Week 4 quiz are missing, as are the notebooks marked "helpers only". The concepts are all in the notes and slides, so nothing is lost from the theory. For practice, use the exit tests in Section 3 and rebuild those labs from the recipes in the corresponding Part.

### 5.9 Where the library itself is thin

An honest syllabus also tells you what its sources do *not* cover well.

| Topic | What your library offers | What to expect |
|---|---|---|
| Transformers | Mainly Ng C5 W4 | Part 10 derives the architecture carefully; large-scale pretraining needs further reading |
| Reinforcement learning | Mainly Mitchell Ch 13 | Part 12 gives the tabular foundations; policy gradients and deep RL are beyond these sources |
| VAEs and GANs | Mainly Goodfellow Ch 20 | Part 11 gives the core derivations; later variants need further reading |
| Diffusion models | No dedicated treatment | Denoising autoencoders and score matching in Part 11 are the right preparation |

---

## 6. A Phrasebook for Clashing Notation

More confusion comes from notation than from mathematics. Keep this page nearby.

| Concept | Bishop / Murphy | Goodfellow | Nielsen | Ng | Mitchell |
|---|---|---|---|---|---|
| Number of examples | $N$ | $m$ | $n$ | $m$ | varies |
| Layout of the data matrix | examples in **rows** | examples in **rows** | — | examples in **columns** | — |
| Target | $t$ (Bishop), $y$ (Murphy) | $y$ | $y(x)$ | $y$ | $t$ |
| Prediction | $y(\mathbf{x}, \mathbf{w})$ (Bishop), $\hat y$ (Murphy) | $\hat y$ | $a^L$ | $\hat y = a^{[L]}$ | $o$ |
| Learning rate | $\eta$ | $\epsilon$ | $\eta$ | $\alpha$ | $\eta$ |
| Momentum coefficient | — | $\alpha$ | $\mu$ | $\beta$ | $\alpha$ |
| Layer index | — | $\mathbf{h}^{(l)}$ | $a^l$ | $a^{[l]}$ | — |

Three traps deserve a special warning:

1. **Rows or columns.** Ng writes $\mathbf{Z} = \mathbf{W}\mathbf{A} + \mathbf{b}$ because his examples are columns. With examples in rows the same layer is $\mathbf{Z} = \mathbf{A}\mathbf{W}^\top + \mathbf{b}^\top$. Same computation, transposed.
2. **Momentum scaling.** Ng averages, $v \leftarrow \beta v + (1-\beta)g$. Goodfellow accumulates, $v \leftarrow \alpha v - \epsilon g$. For the same coefficient, the effective step differs by a factor of $1/(1-\beta)$, so a learning rate cannot be copied from one to the other.
3. **Dropout probability.** Ng's `keep_prob` is the chance of *keeping* a unit. Many frameworks ask for the chance of *dropping* it.

> [!TEACHER NOTE]
> When you open one of the original books, spend thirty seconds on this table first. Most apparent contradictions between the books disappear.

---

## 7. How to Study with This Guide

#### The weekly rhythm

1. **Read** one lesson slowly, pen in hand.
2. **Close the page** and sketch the picture and the derivation from memory. This is the step that creates learning, and the one everybody wants to skip.
3. **Compare**, mark the exact line where you got stuck, and repair only that line.
4. **Compute**: work a tiny numerical example by hand, or implement the recipe.
5. **Cross-read** one source section from the matrix in Section 5. It will now feel easy, which is the point.
6. **Return** to the checkpoint after a few days, and again after a few weeks.

**When to move on.** You are ready for the next Part when you can do its exit test without notes. If you can follow the solution but not produce it, you are not finished yet, and that is normal.

#### When you are stuck

| Symptom | Likely cause | Remedy |
|---|---|---|
| "I follow each line but could not have written it" | You have the derivation without the intuition | Reread steps 1 and 2, then ask what each term is *for* |
| "The idea is clear but the algebra defeats me" | A bridge tool is missing | Go to that tool's home in Section 2.2 |
| "Two books contradict each other" | Usually notation or scaling | Check Section 6 |
| "My code runs but the results are wrong" | A shape or gradient error | Gradient-check it, then try to overfit ten examples (Part 8) |
| "I have forgotten an earlier Part" | Perfectly human | Redo its exit test, not the whole Part |

#### The big milestones

| After | You will be able to |
|---|---|
| Part 2 | Derive and implement the standard linear models, and explain every loss function you use |
| Part 4 | Tackle most tabular problems with a sensible method and an honest evaluation |
| Part 6 | Write down a probabilistic model for a new problem and choose how to perform inference in it |
| Part 8 | Train a deep network and diagnose it when it misbehaves |
| Part 10 | Read a modern vision or language architecture and understand each component |
| Part 11 | Explain how and why the main families of generative models work |
| Part 12 | Choose, justify and combine methods across the entire field |

> [!KEY]
> The whole subject rests on a handful of ideas: **maximize likelihood, control capacity, follow the gradient, bound what you cannot compute, and test on data you have not touched.** Whenever a new method feels overwhelming, ask which of these five it is using. The answer is almost always "several, in a new combination".

Turn the page to Part 1. We begin with a few noisy points, a curve, and the question behind everything that follows: *how can the past tell us anything about data we have never seen?*
