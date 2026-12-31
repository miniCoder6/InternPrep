# Part 4 — Decision Trees, Rules, Evolution and Ensembles

*Unified from Mitchell (Ch. 3, 9, 10, 11, 12), Bishop (§14.1–14.4), Murphy (§16.1–16.4, §16.6–16.8) and Goodfellow–Bengio–Courville (§5.7.3, §5.11.2, §7.11).*

---

## Before we begin

Until now, every model we built was a formula: a weighted sum in Part 2, a sum of kernels in Part 3. Ask such a model *why* it refused a loan and it shows you a vector of numbers.

This Part begins with models that answer in sentences. *"Because the income is below 20 and the applicant has defaulted before."* Trees and rules can be read, argued with and corrected. They have one great weakness: alone, they predict rather badly. So the second half of the Part asks a stranger question. If one readable tree is mediocre, what happens when a thousand of them vote? The answer is still, for tables of data, among the best methods anybody knows.

> [!INTUITION]
> The whole Part is one trade, made twice.
>
> 1. **Learn the features instead of choosing them.** A tree, a rule, a hinge, a boosted stump: each is a *basis function that was found by search*. All of them fit the template $f(\mathbf x)=w_0+\sum_{m=1}^M w_m\phi_m(\mathbf x)$, where now the $\phi_m$ come from the data (Murphy calls this an *adaptive basis-function model*). We gain flexibility and lose convexity, so the search becomes greedy.
> 2. **Repair greedy search by combination.** Greedy learners are unstable or weak. Averaging cures the first disease (bagging, random forests). Adding corrections one after another cures the second (boosting).

**What I assume.** Part 1: entropy and mutual information (P1.4), Jensen's inequality (P1.4), inductive bias (P1.2), bias–variance and the bootstrap (P1.11), Bayesian model comparison (P1.9). Part 2: logistic loss and Newton's method (P2.6), the lasso (P2.11).

**What you should be able to do at the end** (the exit test from the syllabus):

1. Compute the information gain of a split by hand.
2. Derive the AdaBoost vote weight as a forward stagewise step on exponential loss.
3. Explain why bagging mainly reduces *variance*.

| Module | Question it answers |
|---|---|
| **P4.1** Decision trees | Which question should I ask first, and when should I stop asking? |
| **P4.2** Learning sets of rules | Can I learn one sentence at a time, even sentences with variables? |
| **P4.3** Analytical and hybrid learning | What if I already know something about the domain? |
| **P4.4** Evolutionary learning | What if I can only *score* a hypothesis, not differentiate it? |
| **P4.5** Committees, bagging, random forests | Why does a crowd of mediocre models predict well? |
| **P4.6** Boosting | Can a chain of weak models become a strong one? |
| **P4.7** GAMs and MARS | Is there a middle way between a line and a forest? |
| **P4.8** Comparison and interpretation | Which method wins, and how do I look inside the winner? |

### Notation, and a phrasebook for this Part

| Concept | This guide | Mitchell | Bishop | Murphy | Goodfellow |
|---|---|---|---|---|---|
| training set, size | $\mathcal D$, $N$ | $S$, $D$ | $N$ | $\mathcal D$, $N$ | $m$ |
| features (attributes) | $x_1,\dots,x_D$ | attributes $A$ | $x_1,\dots,x_D$ | $x_1,\dots,x_D$ | $\mathbf x$ |
| target | $y_n$; for two classes in P4.5–P4.6, $\tilde y_n\in\{-1,+1\}$ | $c(x)$, $f(x)$ | $t_n$ | $y_i$, $\tilde y_i$ | $y$ |
| members of an ensemble | $M$ models | — | $M$ | $M$ | $k$ |
| base learner number $m$ | $\phi_m(\mathbf x)$ | — | $y_m(\mathbf x)$ | $\phi_m(\mathbf x)$ | — |
| ensemble score after $m$ rounds | $f_m(\mathbf x)$ | — | $f_m(\mathbf x)$ | $f_m(\mathbf x)$ | — |
| vote weight in AdaBoost | $\beta_m$, and $\alpha_m=2\beta_m$ | — | $\alpha_m$ | $\beta_m$, $\alpha_m$ | — |
| tree complexity penalty | $\alpha$ | — | $\lambda$ | — | — |
| leaves of a tree $T$ | $\lvert T\rvert$ | — | $\lvert T\rvert$ | $J$ | — |

> [!PITFALL]
> **The letter $\alpha$ works two jobs in this Part**: the price of a leaf in pruning (P4.1), and a vote weight in AdaBoost (P4.6). And Bishop's vote weight is *twice* the coefficient of the additive model. We will meet this factor of 2 again, and settle it for good.

---

## P4.1 — Decision Trees

### Step 1 — Intuition

You know the game of twenty questions. A good player does not start with "Is it Napoleon?". A good player asks "Is it alive?", because *whatever the answer*, half of the possibilities disappear.

A decision tree is a recorded game of twenty questions. Learning a tree means choosing the questions. The whole theory follows from making one idea precise: **a good question leaves you less uncertain, on average over its answers.**

### Step 2 — Visual mental model

There are two pictures of the same object, and you should be able to jump between them.

```
   AS A FLOWCHART                         AS A MAP

        x₁ ≤ 5 ?                    x₂
        /      \                     │   R₂    │
     yes        no                 7 ┼─────────┤   R₃
     /            \                  │         │
  x₂ ≤ 7 ?         R₃                │   R₁    │
   /    \                            │         │
  R₁     R₂                          └─────────┼──────── x₁
                                               5
```

Each question is a wall across the map, parallel to an axis. Each leaf is a room. In every room the tree says the same thing to everybody. In symbols, with $R_m$ the $m$-th room,

$$
f(\mathbf x)=\sum_{m=1}^{M}w_m\,\mathbb I(\mathbf x\in R_m)
$$

That is our template: the basis functions are indicators of rooms, and learning decides where the walls go.

### Step 3 — Full development

#### What a tree can say

One path from the root to a leaf is an AND of tests. A class is reached by several paths, so it is an OR of these ANDs. Here is Mitchell's famous tree for *"Is this a good Saturday to play tennis?"*:

```
                    Outlook
             /         |          \
        Sunny       Overcast       Rain
          |            |             |
      Humidity        YES          Wind
       /     \                    /     \
    High   Normal            Strong    Weak
      |       |                 |        |
     NO      YES               NO       YES
```

As logic: $(\textit{Sunny}\wedge\textit{Normal})\vee\textit{Overcast}\vee(\textit{Rain}\wedge\textit{Weak})$. With enough depth a tree can represent *every* function of discrete attributes, since in the worst case it gives each row of the truth table its own leaf. For $n$ Boolean attributes that means all $2^{2^n}$ functions. So the hypothesis space is complete, and if the learner generalizes at all, the reason must lie in *how it searches* (recall the futility of bias-free learning, P1.2).

What is expensive for a tree? Anything diagonal. To follow the border $x_2=x_1$ on the unit square, axis-parallel walls must build a staircase. A staircase of $k$ equal steps leaves an error of $\frac1{2k}$, so 1% error needs about 50 steps. Goodfellow and Bishop both use this example, because logistic regression solves it with one line.

#### ID3: grow greedily, from the top

Finding the smallest tree consistent with the data is NP-complete (Hyafil and Rivest, cited by Murphy). So we do what every practical algorithm does:

1. If all examples in this node have the same class, make a leaf.
2. Otherwise choose the attribute that best separates the classes *right now*.
3. Create one branch for each value, send the examples down, and repeat in every child.

There is no backtracking. All the intelligence is in the word "best".

#### Entropy and information gain

Let a node contain a set $S$ of examples with class proportions $p_1,\dots,p_K$. Its uncertainty is the entropy from P1.4,

$$
H(S)=-\sum_{k=1}^{K}p_k\log_2p_k,\qquad 0\log0:=0
$$

which is $0$ for a pure node and at most $\log_2K$. Splitting on attribute $A$ produces subsets $S_v$. The **information gain** is the uncertainty before, minus the average uncertainty after:

$$
\boxed{\;\operatorname{Gain}(S,A)=H(S)-\sum_{v\in\operatorname{Values}(A)}\frac{\lvert S_v\rvert}{\lvert S\rvert}\,H(S_v)\;}
$$

You have seen this before. It is $H(Y)-H(Y\mid A)=I(Y;A)$, the **mutual information** between the class and the attribute, computed with the empirical distribution. Hence two facts for free: the gain is never negative, and it is zero exactly when, in this node, class and attribute are independent.

#### The PlayTennis trace, by hand

| Day | Outlook | Temperature | Humidity | Wind | Play? |
|---|---|---|---|---|---|
| D1 | Sunny | Hot | High | Weak | No |
| D2 | Sunny | Hot | High | Strong | No |
| D3 | Overcast | Hot | High | Weak | Yes |
| D4 | Rain | Mild | High | Weak | Yes |
| D5 | Rain | Cool | Normal | Weak | Yes |
| D6 | Rain | Cool | Normal | Strong | No |
| D7 | Overcast | Cool | Normal | Strong | Yes |
| D8 | Sunny | Mild | High | Weak | No |
| D9 | Sunny | Cool | Normal | Weak | Yes |
| D10 | Rain | Mild | Normal | Weak | Yes |
| D11 | Sunny | Mild | Normal | Strong | Yes |
| D12 | Overcast | Mild | High | Strong | Yes |
| D13 | Overcast | Hot | Normal | Weak | Yes |
| D14 | Rain | Mild | High | Strong | No |

**The root.** There are 9 yes and 5 no, written $[9+,5-]$:

$$
H(S)=-\tfrac9{14}\log_2\tfrac9{14}-\tfrac5{14}\log_2\tfrac5{14}=0.410+0.531=0.940
$$

Now Outlook. Sunny holds $[2+,3-]$ with entropy $0.971$; Overcast holds $[4+,0-]$ with entropy $0$; Rain holds $[3+,2-]$ with entropy $0.971$. So

$$
\operatorname{Gain}(S,\textit{Outlook})=0.940-\left(\tfrac5{14}(0.971)+\tfrac4{14}(0)+\tfrac5{14}(0.971)\right)=0.940-0.694=0.247
$$

The other attributes, computed in the same way:

| Attribute | Children | Average entropy after | Gain |
|---|---|---|---|
| **Outlook** | $[2+,3-],[4+,0-],[3+,2-]$ | $0.694$ | $\mathbf{0.247}$ |
| Humidity | High $[3+,4-]$, Normal $[6+,1-]$ | $0.788$ | $0.152$ |
| Wind | Weak $[6+,2-]$, Strong $[3+,3-]$ | $0.892$ | $0.048$ |
| Temperature | Hot $[2+,2-]$, Mild $[4+,2-]$, Cool $[3+,1-]$ | $0.911$ | $0.029$ |

Outlook wins. Overcast is pure and becomes the leaf YES.

**The Sunny branch**, $\{D1,D2,D8,D9,D11\}=[2+,3-]$, entropy $0.971$:

| Attribute | Children | Gain |
|---|---|---|
| **Humidity** | High $[0+,3-]$, Normal $[2+,0-]$ | $\mathbf{0.971}$ |
| Temperature | Hot $[0+,2-]$, Mild $[1+,1-]$, Cool $[1+,0-]$ | $0.571$ |
| Wind | Weak $[1+,2-]$, Strong $[1+,1-]$ | $0.020$ |

Humidity removes *all* the uncertainty. Both children are pure.

**The Rain branch**, $\{D4,D5,D6,D10,D14\}=[3+,2-]$: Wind gains $0.971$ (Weak $[3+,0-]$, Strong $[0+,2-]$), while Temperature and Humidity gain $0.020$ each. Wind is chosen, both children are pure, and the tree above is complete. Temperature was never used: a tree performs *feature selection* as a side effect.

> [!TEACHER NOTE]
> Do this trace once with a pocket calculator, and never again. The only step where people slip is forgetting the weights $\frac{\lvert S_v\rvert}{\lvert S\rvert}$. A tiny pure child is worth little; the weights are what says so.

#### Entropy, Gini or error rate: why strict concavity matters

Three natural measures of the impurity of a node. For two classes with proportion $p$:

| Measure | General form | Two classes | Read it as |
|---|---|---|---|
| Entropy (deviance) | $-\sum_kp_k\log p_k$ | $H_2(p)$ | bits needed to announce the class |
| Gini index | $\sum_kp_k(1-p_k)=1-\sum_kp_k^2$ | $2p(1-p)$ | error rate if you guess a label *at random* with the leaf's own proportions |
| Misclassification rate | $1-\max_kp_k$ | $\min(p,1-p)$ | error rate if you guess the majority |

![Node Splitting Criteria: Scaled Entropy, Gini Impurity, and Misclassification Error](figures/fig11_impurity_measures.png)

*Entropy (halved, so the peaks agree) and Gini are smooth domes. The error rate is a tent with straight sides. The straight sides are the problem.*

We will *judge* the final tree by its error rate. So why not grow it with the error rate? Murphy's example makes the difficulty visible. A node holds 400 examples of each class. Compare two splits:

| Split | Children | Error rate | Gain, entropy | Gain, Gini |
|---|---|---|---|---|
| A | $(300,100)$ and $(100,300)$ | $0.25$ | $0.189$ | $0.125$ |
| B | $(200,400)$ and $(200,0)$ | $0.25$ | $\mathbf{0.311}$ | $\mathbf{0.167}$ |

The error rate sees no difference. But B has created a *finished* node of 200 examples, so all future work can concentrate on the other one. Entropy and Gini see this.

> [!MATH]
> **The general reason.** Let $\psi(p)$ be an impurity function, and let a split send fractions $q_v$ of the node to children with proportions $p_v$. The parent's proportion is the average, $p=\sum_vq_vp_v$. The gain is
>
> $$\Delta=\psi\Big(\sum_vq_vp_v\Big)-\sum_vq_v\,\psi(p_v)$$
>
> For concave $\psi$, Jensen's inequality (P1.4) gives $\Delta\ge0$. If $\psi$ is **strictly** concave, $\Delta=0$ *only if all $p_v$ are equal*: every split that changes the class proportions at all earns a positive score.
>
> The error rate $\min(p,1-p)$ is concave but *linear on each side* of $\frac12$. If all the children have the same majority class, all $p_v$ lie on one straight side, Jensen becomes an equality, and $\Delta=0$ exactly.

Example: a parent $[80+,20-]$ is split into $[50+,0-]$ and $[30+,20-]$. This is a wonderful split, since half of the data is finished. Both children still vote "+", so the error gain is $0.2-0.2=0$. Entropy awards $0.236$ bits and Gini $0.080$.

> [!KEY]
> **Grow with entropy or Gini; prune with the error rate.** Growing asks "is this progress?" and needs a strictly concave measure. Pruning asks "does this pay?" and may use the measure you are finally judged on. Between entropy and Gini the choice rarely matters; Mingers' experiments, quoted by Mitchell, found that the pruning method matters more than the splitting measure.

#### Many-valued attributes and the gain ratio

Add the column *Day* to the table. It has 14 different values, so it splits the data into 14 pure leaves. Its gain is $0.940$, the maximum possible. It is also useless: tomorrow is a new day.

Information gain favours attributes with many values, because small subsets are pure *by accident*. C4.5 divides by the information needed to describe the split itself:

$$
\operatorname{SplitInfo}(S,A)=-\sum_v\frac{\lvert S_v\rvert}{\lvert S\rvert}\log_2\frac{\lvert S_v\rvert}{\lvert S\rvert},\qquad
\operatorname{GainRatio}(S,A)=\frac{\operatorname{Gain}(S,A)}{\operatorname{SplitInfo}(S,A)}
$$

SplitInfo is the entropy of $S$ with respect to the *attribute*, not the class. Now compute it honestly:

| Attribute | Gain | SplitInfo | Gain ratio |
|---|---|---|---|
| Outlook | $0.247$ | $1.577$ | $0.156$ |
| Humidity | $0.152$ | $1.000$ | $0.152$ |
| Wind | $0.048$ | $0.985$ | $0.049$ |
| Temperature | $0.029$ | $1.557$ | $0.019$ |
| *Day* | $0.940$ | $\log_214=3.807$ | $\mathbf{0.247}$ |

> [!PITFALL]
> **On this table the gain ratio still chooses Day.** Many texts, after introducing the ratio, leave you with the impression that the problem is solved. The penalty grows only like $\log_2N$. With the same class proportions it would need more than 64 examples before Outlook overtook Day ($0.940/\log_2N<0.156$). The gain ratio softens the bias and does not remove it. *You* must remove identifiers, dates and order numbers.

The ratio has a second weakness: if nearly all examples share one value, SplitInfo is close to zero and the ratio explodes. Quinlan's repair is to consider only attributes whose *gain* is at least average, and to use the ratio among those. López de Mántaras proposed instead a distance between the partition made by the attribute and the perfect partition. CART avoids the whole question by allowing only binary splits.

#### CART: binary splits, and trees that predict numbers

| | ID3 | C4.5 | CART |
|---|---|---|---|
| Splits | one branch per value | the same, plus thresholds | always binary |
| Criterion | information gain | gain ratio | Gini; squared error for regression |
| Continuous inputs | no | yes | yes |
| Numeric target | no | no | **yes** |
| Missing values | no | fractional examples | surrogate splits |
| Pruning | no | rule post-pruning, pessimistic | cost-complexity with cross-validation |

For **regression**, use squared error. In a fixed room $R$ the best constant is the mean, because $\frac{d}{dw}\sum_{n\in R}(y_n-w)^2=0$ gives $\hat w=\bar y_R$. So the impurity of a room is its sum of squares around the mean, and we look for

$$
(j^\ast,t^\ast)=\arg\min_{j,\,t}\;\sum_{n:\,x_{nj}\le t}(y_n-\bar y_L)^2+\sum_{n:\,x_{nj}>t}(y_n-\bar y_R)^2
$$

*Worked example.* Take $x=(1,2,3,4,5,6)$ and $y=(1.0,1.4,1.2,3.0,3.4,2.0)$. The mean is $2.0$ and the total sum of squares is $4.96$.

| Threshold | Left mean | Right mean | Sum of squares after |
|---|---|---|---|
| $1.5$ | $1.0$ | $2.2$ | $3.76$ |
| $2.5$ | $1.2$ | $2.4$ | $3.04$ |
| $\mathbf{3.5}$ | $1.2$ | $2.8$ | $\mathbf{1.12}$ |
| $4.5$ | $1.65$ | $2.7$ | $3.49$ |
| $5.5$ | $2.0$ | $2.0$ | $4.96$ |

Split at $3.5$. Within the right room the best next split is $5.5$ (means $3.2$ and $2.0$), and the total falls to $0.16$. Keep this data set: we will prune this tree in a moment, and boost it in P4.6.

> [!PITFALL]
> **Totals or averages, but not a mixture.** The gain needs children weighted by their size. If your impurity is a *total* over the node (sum of squares), the weights are already inside, and you simply add. If it is an *average* (entropy, Gini, error rate, variance), you must multiply by $\frac{\lvert S_v\rvert}{\lvert S\rvert}$. Murphy's Eq. 16.5 adds without weights and his Eq. 16.6 adds with weights; each is correct for only one of the two kinds of cost.

#### Continuous attributes: only the borders matter

For a numeric attribute, sort the values and try thresholds halfway between neighbours. Mitchell's example:

| Temperature | 40 | 48 | 60 | 72 | 80 | 90 |
|---|---|---|---|---|---|---|
| Play? | No | No | Yes | Yes | Yes | No |

There are five possible thresholds, but only two lie where the class changes: $54$ and $85$. Their gains are $0.459$ and $0.191$; the others give $0.191$ (at 44), $0.082$ (at 66) and $0.000$ (at 76). So we choose *Temperature* $>54$. It is not luck that the winner lies at a change of class.

> [!MATH]
> **Fayyad's boundary theorem, with a short proof.** *The best threshold always separates two neighbours of different classes.* Suppose the threshold moves through a run of examples of one class. Let $u$ be the number of run members on the left. The left and right count vectors $\mathbf n_L$ and $\mathbf n_R$ are then *linear* functions of $u$. The quantity to minimize is $G=\lvert\mathbf n_L\rvert\,\psi(\mathbf n_L/\lvert\mathbf n_L\rvert)+\lvert\mathbf n_R\rvert\,\psi(\mathbf n_R/\lvert\mathbf n_R\rvert)$. For concave $\psi$, the map $\mathbf n\mapsto\lvert\mathbf n\rvert\,\psi(\mathbf n/\lvert\mathbf n\rvert)$ is concave (it is the *perspective* of $\psi$). So $G$ is a concave function of $u$, and a concave function on an interval takes its minimum at an end point. The ends of the run are class borders.

After sorting, one pass with running counts evaluates all the thresholds of a feature. A whole tree level costs $O(DN)$ after an initial $O(DN\log N)$ sort, which is why trees scale so well.

Two consequences are worth remembering. Splits depend only on the *order* of the values, so trees do not change when you take logarithms or change units; nothing needs to be standardized. And a numeric attribute, unlike a categorical one, may be tested several times along one path.

#### Missing values

*Hot, High, Weak, but nobody recorded the outlook.* Four strategies, from crude to careful:

| Strategy | How | Comment |
|---|---|---|
| Most common value | fill in the mode of the node (or of the node's examples with the same class) | simple; pretends to be certain |
| "Missing" as a value | one more category | good when absence itself is informative |
| **Fractional examples** (C4.5) | send the example down *every* branch, with weights equal to the branch frequencies | used in training and in prediction |
| **Surrogate splits** (CART) | store backup questions which imitate the chosen split on the cases where it is known | needs correlated features |

*Fractional prediction for our Saturday.* Sunny has weight $\frac5{14}$, and with high humidity the answer is NO. Overcast has $\frac4{14}$: YES. Rain has $\frac5{14}$, and with weak wind the answer is YES. The votes are $\frac9{14}=0.64$ for YES and $0.36$ for NO. We play, and we know how doubtful it is.

#### Attributes that cost money

A thermometer is cheap and a biopsy is not. Replace the gain by a measure that includes the price. Mitchell gives two published examples: $\frac{\operatorname{Gain}^2(S,A)}{\operatorname{Cost}(A)}$ (Tan and Schlimmer, for a robot's sensors) and $\frac{2^{\operatorname{Gain}(S,A)}-1}{(\operatorname{Cost}(A)+1)^w}$ with $w\in[0,1]$ (Nunez, for medical tests). They push cheap tests toward the root and guarantee nothing about optimality.

#### The inductive bias of ID3: Occam's razor by accident

The space of trees is complete, so where does the bias come from? From the order of the search. ID3 goes from simple to complex and stops at the first tree which fits:

> *Shorter trees are preferred over longer ones; trees that place attributes of high information gain close to the root are preferred over those that do not.*

Compare this with Candidate-Elimination (P1.2):

| | Hypothesis space | Search | Bias |
|---|---|---|---|
| Candidate-Elimination | *incomplete* (conjunctions only) | complete | **restriction** (language) bias |
| ID3 | complete | *incomplete* (greedy) | **preference** (search) bias |

A preference is usually healthier than a prohibition. If the truth is complicated, a learner with a preference can still reach it, given enough evidence. A learner with a restriction never will.

But *why* prefer short trees? The usual argument counts: there are few short hypotheses, so it would be a remarkable coincidence if one of them fitted the data by chance. Mitchell shows two holes. First, there are many *other* small sets of hypotheses (say, trees with exactly 17 leaves and attribute $A_1$ at the root) and the argument works for them too. Second, "short" depends on the language: define a new attribute *XYZ = "it is a good tennis day"* and the tree has one node. The PAC bound of P1.12 gives the clean version of the argument: **any** small set chosen *before* seeing the data gives a guarantee. Simplicity is the convention we agreed on in advance, and not a law of nature.

#### Overfitting: what one wrong label does

ID3 as described continues until every leaf is pure. If the labels contain noise, it will explain the noise. In Mitchell's experiment on a diabetes task, the accuracy on test data peaks at about 25 nodes and then falls, while the training accuracy keeps climbing. He quotes a study with five noisy tasks in which overfitting reduced the accuracy of trees by 10 to 25%.

Let us watch it happen. Add one wrong example to our table:

$$
D15=\langle\textit{Sunny},\textit{Hot},\textit{Normal},\textit{Strong}\rangle\mapsto\text{No}
$$

Outlook stays at the root (gain $0.280$). In the Sunny branch, now $[2+,4-]$, the gains are

| Attribute | Before D15 | After D15 |
|---|---|---|
| Humidity | $0.971$ | $0.459$ |
| Temperature | $0.571$ | $\mathbf{0.585}$ |
| Wind | $0.020$ | $0.000$ |

*Temperature* now beats *Humidity*. One bad label has not merely added a twig below the leaf: it has thrown out the correct question and rebuilt the branch around the only attribute that was irrelevant.

```
   before                         after D15

   Sunny                          Sunny
     |                              |
  Humidity                     Temperature
   /    \                     /     |     \
 High  Normal              Hot    Mild    Cool
  NO    YES                 NO  Humidity   YES
                                 /    \
                              High   Normal
                               NO     YES
```

> [!TEACHER NOTE]
> Mitchell uses this same example (§3.7.1), but describes the effect as a refinement *below* the old Humidity leaf. If you actually run ID3 again, the Sunny node itself changes. The lesson becomes stronger: trees are **unstable**. An early choice influences everything beneath it, and small changes of the data can flip early choices. In the language of P1.11, a deep tree has low bias and *high variance*. Remember this sentence; it is the reason for P4.5.

#### Why not simply stop early?

It seems natural to stop when the best gain is small. The XOR function shows why this fails: with $y=x_1\oplus x_2$ and all four corners equally likely, *each attribute alone has gain exactly zero*, although two levels of splitting solve the problem perfectly. The good split is hidden behind a useless one. So the standard strategy is: **grow too far, then cut back.**

How do we decide what to cut? There are three kinds of evidence: a validation set, a statistical test (C4.5's predecessor used a $\chi^2$ test), or an explicit price for complexity (MDL, P1.9).

**Reduced-error pruning.** Hold out a validation set, often one third of the data. For each internal node, ask: if I replaced this subtree by a leaf with the majority class of its training examples, would the validation accuracy get worse? Prune the node whose removal helps most, and repeat until every further cut hurts. A twig that was grown to explain a coincidence of the training set has no friends in the validation set. The method is simple and good, and expensive in data.

**Rule post-pruning** (C4.5). It needs no separate set and is surprisingly effective:

1. Grow the tree completely.
2. Write one IF–THEN rule for each path.
3. In each rule, delete any precondition whose removal does not reduce the estimated accuracy.
4. Sort the rules by estimated accuracy and use the first one that matches.

Why convert to rules first? Because the same node appears in several rules, and may now be useful in one and deleted from another. In a tree, a node near the root is all or nothing.

The accuracy may be estimated *pessimistically* from the training data: observed accuracy minus $1.96$ standard deviations of a binomial. A rule that is right in 16 of 20 cases gets $0.8-1.96\sqrt{0.8\cdot0.2/20}=0.62$. This is a heuristic, as Mitchell says, and not valid statistics. It also breaks for perfect small leaves: with 3 of 3 correct the standard deviation is zero. C4.5 itself uses the exact binomial limit, which for zero errors in $n$ cases gives an upper error of $1-0.25^{1/n}$ at its default confidence. For $n=3$ that is $0.37$: three successes prove very little.

**Cost-complexity pruning** (CART). Give each leaf a price $\alpha$. With $R(T)$ the training error of tree $T$ (squared error, or number of mistakes), minimize

$$
R_\alpha(T)=R(T)+\alpha\lvert T\rvert
$$

This is regularization as in Part 2: fit plus price times size. For $\alpha=0$ the full tree wins, for $\alpha\to\infty$ only the root survives. What happens between?

> [!MATH]
> **Weakest-link pruning.** Consider an internal node $t$ with its subtree $T_t$. Keeping the subtree costs $R(T_t)+\alpha\lvert T_t\rvert$; collapsing it into a leaf costs $R(t)+\alpha$. The two are equal at
>
> $$\alpha_{\text{eff}}(t)=\frac{R(t)-R(T_t)}{\lvert T_t\rvert-1}$$
>
> which reads: *training error gained per leaf removed*. As $\alpha$ rises from zero, the first node to collapse is the one with the smallest $\alpha_{\text{eff}}$, the **weakest link**. Collapse it, recompute, continue. The result is a finite, *nested* sequence of trees $T_0\supset T_1\supset\dots\supset\{\text{root}\}$ that contains the optimal tree for every $\alpha$ (Breiman et al.).

*Regression example.* Our tree has three leaves with total error $0.16$. The node "right of $3.5$" has $R(t)=1.04$ as a leaf and $R(T_t)=0.08$ as a subtree, so $\alpha_{\text{eff}}=0.96$. The root has $\frac{4.96-0.16}{3-1}=2.40$. The weakest link is the right node. After cutting it, the root has $\frac{4.96-1.12}{1}=3.84$. So:

| Price $\alpha$ | Optimal tree | $R$ |
|---|---|---|
| $0\le\alpha<0.96$ | 3 leaves | $0.16$ |
| $0.96\le\alpha<3.84$ | 2 leaves (split at $3.5$) | $1.12$ |
| $\alpha\ge3.84$ | root only | $4.96$ |

*PlayTennis, counting mistakes.* The Sunny node: 2 mistakes as a leaf, 0 as a subtree with 2 leaves, so $\alpha_{\text{eff}}=2$. The same for Rain. The root: 5 mistakes as a leaf, 0 with 5 leaves, so $\frac54=1.25$. *The root is the weakest link.* At $\alpha=1.25$ the optimal tree jumps from five leaves directly to one, and no tree of intermediate size is ever optimal. The sequence may skip sizes; do not be surprised.

Choose $\alpha$ by cross-validation. Many people use the **one-standard-error rule**: take the *simplest* tree whose estimated error lies within one standard error of the best. The curve is usually flat near its minimum, and simplicity is almost free there.

#### Softer relatives

A tree cuts with a knife: a point at $4.99$ and a point at $5.01$ may receive very different answers. Two relatives soften this. *Hierarchical mixtures of experts* replace every hard question by a probability of going left, and can be trained by EM (Part 5); their borders need not be parallel to the axes. *Bayesian additive regression trees* (BART) put a prior on trees and average over many small ones. Both give smoother predictions, and both give up the flowchart.

### Step 4 — Algorithmic recipe

```python
import numpy as np
from collections import Counter

def entropy(y):
    p = np.array(list(Counter(y).values())) / len(y)
    return -(p * np.log2(p)).sum()

def gain(rows, y, j):
    """Information gain of a multiway split on column j."""
    g = entropy(y)
    for v in {r[j] for r in rows}:
        part = [c for r, c in zip(rows, y) if r[j] == v]
        g -= len(part) / len(y) * entropy(part)
    return g

def id3(rows, y, attrs):
    if len(set(y)) == 1 or not attrs:                 # pure, or nothing left to ask
        return Counter(y).most_common(1)[0][0]
    j = max(attrs, key=lambda a: gain(rows, y, a))
    node = {"attr": j, "default": Counter(y).most_common(1)[0][0], "kids": {}}
    for v in {r[j] for r in rows}:
        keep = [i for i, r in enumerate(rows) if r[j] == v]
        node["kids"][v] = id3([rows[i] for i in keep], [y[i] for i in keep],
                              [a for a in attrs if a != j])
    return node

data = """Sunny Hot High Weak No;Sunny Hot High Strong No;Overcast Hot High Weak Yes
Rain Mild High Weak Yes;Rain Cool Normal Weak Yes;Rain Cool Normal Strong No
Overcast Cool Normal Strong Yes;Sunny Mild High Weak No;Sunny Cool Normal Weak Yes
Rain Mild Normal Weak Yes;Sunny Mild Normal Strong Yes;Overcast Mild High Strong Yes
Overcast Hot Normal Weak Yes;Rain Mild High Strong No""".replace("\n", ";").split(";")
rows = [tuple(d.split()[:4]) for d in data]; y = [d.split()[4] for d in data]

assert [round(gain(rows, y, j), 3) for j in range(4)] == [0.247, 0.029, 0.152, 0.048]
tree = id3(rows, y, [0, 1, 2, 3])
assert tree["attr"] == 0 and tree["kids"]["Overcast"] == "Yes"
assert tree["kids"]["Sunny"]["attr"] == 2 and tree["kids"]["Rain"]["attr"] == 3

# One mislabelled day rebuilds the Sunny branch around Temperature (column 1).
noisy = id3(rows + [("Sunny", "Hot", "Normal", "Strong")], y + ["No"], [0, 1, 2, 3])
assert noisy["kids"]["Sunny"]["attr"] == 1
```

In practice: remove identifier columns; grow with Gini or entropy to a small minimum leaf size; prune by cost-complexity with cross-validation; print the tree and show it to somebody who knows the domain.

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Mitchell | Ch. 3 | **the fullest account**: ID3, bias, Occam, pruning, missing values, costs |
| Bishop | §14.4 | trees as input-dependent model selection; the pruning criterion $\sum_\tau Q_\tau+\lambda\lvert T\rvert$ |
| Murphy | §16.2 | trees as adaptive basis functions; why Gini and entropy beat the error rate; surrogate splits |
| Goodfellow | §5.7.3, §5.11.2 | one parameter set per region, so $n$ leaves need at least $n$ examples; the diagonal border |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **"The tree used $x_3$ and not $x_7$, so $x_7$ is irrelevant."** Two correlated features compete for the same split, and the loser disappears from the picture.
> - **Reading a deep tree as an explanation.** Refit on a bootstrap sample. If the top questions change, you were reading noise.
> - **Extrapolation.** Outside the training range a regression tree predicts the constant of its last room, for ever.
> - **Tuning and testing on the same data.** The validation set that pruned the tree cannot also report its accuracy.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. A node $[6+,2-]$ is split into $[4+,0-]$ and $[2+,2-]$. Compute the gain by entropy and by error rate.
> 2. Must the training error of a tree fall, or stay equal, with every split? Must the test error?
> 3. You replace *income* by its logarithm. How does the tree change?
>
> **Answers.** (1) $H=0.811$; after the split $\frac12\cdot0+\frac12\cdot1=0.5$; gain $0.311$. Error rate: $0.25$ before, $\frac12\cdot0+\frac12\cdot0.5=0.25$ after; gain $0$. (2) Training error can never rise, since the children may always repeat the parent's vote. Test error can. (3) The structure and the predictions on the training data are the same, because the order is the same. Only the printed thresholds change; the midpoints are no longer exactly equivalent, so a new point lying between two training values may fall on the other side.

---

## P4.2 — Learning Sets of Rules

### Step 1 — Intuition

A tree must organize everything at once: its first question is imposed on every example. But when a doctor explains a diagnosis, you hear separate sentences. *"If there is a rash and a fever, think of measles."* Each sentence stands alone.

So let us learn sentences, one at a time. Find *one* rule that is right about *some* positive examples, even if it is silent about the rest. Set aside the examples it explains. Find another rule for what remains. This is called **sequential covering**.

Then comes the larger step. A propositional rule can only talk about the columns of a table. *"x is the granddaughter of y if y is the father of z and z is the father of x"* is not about columns: it is about **relations between objects**, and needs **variables**. No tree over fixed attributes can say it. Rules can.

### Step 2 — Visual mental model

```
   TREE: simultaneous covering          RULES: sequential covering

   +---------+---------+                +-------------------+
   | +  +  + | -  -  - |                |  [+ + +]   -   -  |   rule 1 covers a patch
   | +  +    |    -    |                |    -    [+ +]     |   rule 2 covers another
   +---------+----+----+                |  -    -      [+]  |   rule 3 ...
   | -  -    | +  | -  |                |      -    -       |
   +---------+----+----+                +-------------------+
   one question cuts all the data       each rule chooses its own questions
```

### Step 3 — Full development

#### The covering loop

```
SEQUENTIAL-COVERING(target, attributes, examples, threshold)
    rules = []
    rule  = LEARN-ONE-RULE(target, attributes, examples)
    while PERFORMANCE(rule, examples) > threshold:
        rules.append(rule)
        examples = examples minus those the rule classifies correctly
        rule = LEARN-ONE-RULE(target, attributes, examples)
    sort rules by performance over all the examples
    return rules
```

It is greedy in two ways: it never revises an earlier rule, and it does not promise the smallest set of rules.

#### LEARN-ONE-RULE: general to specific, with a beam

The space of preconditions is a lattice. At the top is the empty rule *IF (nothing) THEN Yes*, which covers everybody. Each step down adds one test, covers fewer examples, and (we hope) covers them more purely.

Pure greedy search follows only one path. **Beam search** keeps the $k$ best candidates at every level, extends all of them, and again keeps the best $k$. With $k=1$ we have greedy search. With larger $k$ we insure ourselves against a first test which looks good and leads nowhere. This is the core of **CN2** (Clark and Niblett), which also refuses any rule whose class distribution does not differ significantly from the distribution of all the examples.

How good is a rule that covers $n$ examples, of which $n_c$ are correct?

| Measure | Formula | Character |
|---|---|---|
| Relative frequency | $\frac{n_c}{n}$ | trusts 1 out of 1 more than 98 out of 100 |
| $m$-estimate | $\frac{n_c+mp}{n+m}$ | starts from prior $p$ worth $m$ imaginary examples (P2.5) |
| Negative entropy | $\sum_kp_k\log_2p_k$ | rewards purity for *any* class |

With $p=0.5$ and $m=2$, a rule with 1 of 1 gets $\frac{1+1}{1+2}=0.667$ and a rule with 18 of 20 gets $\frac{18+1}{20+2}=0.864$. The $m$-estimate has understood what the relative frequency has not.

#### PlayTennis again, one rule at a time

Greedy search, relative frequency, ties broken by coverage:

| Rule | Growth | Covers (of the *remaining* examples) |
|---|---|---|
| 1 | Outlook = Overcast ($4/4$) | D3, D7, D12, D13 |
| 2 | Humidity = Normal ($4/5$), then Wind = Weak ($3/3$) | D5, D9, D10 |
| 3 | Temperature = Mild ($2/4$), then Humidity = Normal ($1/1$) | D11 |
| 4 | Outlook = Rain ($1/3$), then Wind = Weak ($1/1$) | D4 |

Four rules with seven tests. The tree needed only three YES-paths with five tests. Look at rule 3: *Temperature = Mild and Normal humidity*. It rests on a single remaining example, and it uses the irrelevant attribute. The data had become thin.

> [!KEY]
> **Sequential or simultaneous covering?** To learn $n$ rules with $k$ tests each, sequential covering makes about $n\cdot k$ separate choices. A tree makes one choice for *all* the rules that pass through a node: a balanced binary tree of depth $k$ has $2^k$ paths but only $2^k-1$ choices, against $k\cdot2^k$ for the rule learner. More independent choices need more data to support them. So **with plentiful data, rules have the advantage of flexibility; with scarce data, the sharing inside a tree is worth more.** If different rules really share their preconditions, prefer the tree.

And the significance test of CN2? Even our perfect first rule, $4$ of $4$ against a base rate of $\frac9{14}$, has a likelihood-ratio statistic of $2\cdot4\ln\frac{1}{9/14}=3.53$, below the 95% point of $\chi^2_1$, which is $3.84$. Four successes are not yet evidence.

**Other design choices.**

| Choice | Options | Trade-off |
|---|---|---|
| Direction | general→specific (CN2, FOIL) or specific→general (GOLEM) | one top, but many possible bottoms |
| Use of data | generate-and-test (CN2) or example-driven (AQ) | testing on *all* examples resists noise; following one seed example prunes the search |
| After learning | post-prune each rule on held-out data | same cure as in P4.1 |

#### First-order rules: when columns are not enough

Suppose the data describe pairs of people, with columns $Name_1, Father_1, Name_2, Father_2,\dots$ A propositional learner may find *IF $Father_1=$ Bob AND $Name_2=$ Bob THEN Daughter*. True, and useless for everybody except Bob. We want the *same variable* in two places:

$$
Daughter(x,y)\leftarrow Father(x,y)\wedge Female(x)
$$

Read $Father(x,y)$ as "the father of $x$ is $y$", and $Daughter(x,y)$ as "the daughter-ship of $x$ to $y$", that is, "$x$ is a daughter of $y$". (Mitchell prints two reading conventions for his predicates in this section. The rule above is written for the convention we use here.)

The vocabulary, quickly:

| Word | Meaning | Example |
|---|---|---|
| term | constant, variable, or function applied to terms | $Bob$, $x$, $age(Bob)$ |
| literal | predicate applied to terms, or its negation | $Female(x)$, $\neg Female(x)$ |
| clause | OR of literals, all variables universally quantified | $Female(x)\vee\neg Mother(y,x)$ |
| **Horn clause** | clause with at most one positive literal | $H\vee\neg L_1\vee\dots\vee\neg L_n$ |
| head, body | the same clause as a rule | $H\leftarrow L_1\wedge\dots\wedge L_n$ |
| substitution $\theta$ | replaces variables by terms | $\{x/Bob\}$ |

A set of Horn clauses is a Prolog program. So learning Horn clauses is *learning programs from examples*, and it includes recursive ones: $Ancestor(x,y)\leftarrow Parent(x,y)$ together with $Ancestor(x,y)\leftarrow Parent(x,z)\wedge Ancestor(z,y)$.

#### FOIL

Quinlan's **FOIL** is sequential covering lifted to first-order rules. The outer loop adds rules until all the positive examples are covered (specific to general). The inner loop adds literals to one rule until it covers no negative example (general to specific).

For the current rule with head $P(x_1,\dots,x_k)$, the candidate literals are

- $Q(v_1,\dots,v_r)$ for any known predicate $Q$, where **at least one variable already occurs in the rule**; the others may be new;
- $Equal(x_j,x_k)$ for variables already in the rule;
- the negation of either.

A *new variable* such as $z$ is where the power comes from: it lets the rule speak about somebody who is not mentioned in the head.

**Counting bindings instead of examples.** With variables, one rule can match one example in several ways. So FOIL counts *bindings*. Let rule $R$ have $p_0$ positive and $n_0$ negative bindings, and let $R'$ (after adding literal $L$) have $p_1$ and $n_1$. Let $t$ be the number of positive bindings of $R$ that still survive in $R'$. Then

$$
\boxed{\;\operatorname{FoilGain}(L,R)=t\left(\log_2\frac{p_1}{p_1+n_1}-\log_2\frac{p_0}{p_0+n_0}\right)\;}
$$

> [!INTUITION]
> $-\log_2\frac{p}{p+n}$ is the number of bits needed to tell somebody "this binding is positive" (P1.4). So the bracket is the number of bits saved *per positive binding*, and $t$ counts how many positive bindings enjoy the saving. The gain is the **total saving in the cost of describing the positives**.

Notice two differences from information gain. FOIL cares only about the positive class, because rules describe positives. And the factor $t$ punishes literals that throw positives away.

**A complete trace.** There are four people: Victor, Sharon, Bob, Tom. The facts, with $Father(a,b)$ read as "the father of $a$ is $b$":

$$
Father(Sharon,Bob),\quad Father(Tom,Bob),\quad Father(Bob,Victor),\quad Female(Sharon)
$$

The target is $GrandDaughter(x,y)$, "the granddaughter of $x$ is $y$", and the only positive pair is $(Victor,Sharon)$. By the closed-world assumption the other $15$ of the $16$ pairs are negative. Start with the empty body: $p_0=1$, $n_0=15$, a cost of $\log_216=4$ bits.

| Candidate first literal | Bindings $(p_1,n_1)$ | Gain |
|---|---|---|
| $Female(y)$ | $(1,3)$ | $1\cdot(-2+4)=\mathbf{2.000}$ |
| $Father(y,z)$ | $(1,11)$ | $1\cdot(-3.585+4)=0.415$ |
| $\neg Female(x)$ | $(1,11)$ | $0.415$ |
| $\neg Equal(x,y)$ | $(1,11)$ | $0.415$ |

FOIL adds $Female(y)$. The three remaining false bindings are $(Sharon,Sharon)$, $(Bob,Sharon)$, $(Tom,Sharon)$. If $Father(y,z)$ is added next, $z$ can only be Bob, and nothing is excluded: gain $0$. But then $Father(z,x)$ becomes possible, and it leaves only Victor, with gain $1\cdot(0+2)=2$. The rule is finished:

$$
GrandDaughter(x,y)\leftarrow Female(y)\wedge Father(y,z)\wedge Father(z,x)
$$

Whatever the order of the three literals, the gains add to exactly $4$ bits, because with $t=1$ the logarithms telescope.

> [!TEACHER NOTE]
> Mitchell illustrates the search by assuming that $Father(y,z)$ is chosen first. If you compute the gains, greedy FOIL prefers $Female(y)$, and afterwards the crucial literal $Father(y,z)$ has **zero** gain. Pure greed would pass over it. It is a *bridge*: it separates nothing itself, but introduces the variable that the next literal needs. This is the XOR problem of P4.1 in first-order clothes. Quinlan's later system adds such *determinate literals* (those with exactly one possible new binding) even when their gain is zero.

With noisy data FOIL must not continue until every negative is excluded. It stops when the description of the rule would need more bits than the description of the positives it covers, an MDL criterion (P1.9), and then post-prunes.

#### Induction as inverted deduction

Now a completely different view, and a beautiful one. Deduction goes from rules to facts. Induction should go backward. Given background knowledge $B$ and examples $\langle x_i,f(x_i)\rangle$, find a hypothesis $h$ such that

$$
(\forall\langle x_i,f(x_i)\rangle\in\mathcal D)\quad(B\wedge h\wedge x_i)\vdash f(x_i)
$$

where $\vdash$ means "can be proved from". Read it slowly: *the examples must follow deductively from the hypothesis and what we already knew*. This is the central equation of **inductive logic programming (ILP)**. Jevons wrote in 1874 that induction is the inverse operation of deduction, and cannot be conceived to exist without it.

Example. Fact: $Child(Bob,Sharon)$, "the child of Bob is Sharon", is positive. Known about it: $Male(Bob)$, $Female(Sharon)$, $Father(Sharon,Bob)$. Background: $Parent(u,v)\leftarrow Father(u,v)$. Two hypotheses satisfy the equation:

$$
h_1:\;Child(u,v)\leftarrow Father(v,u)\qquad\qquad h_2:\;Child(u,v)\leftarrow Parent(v,u)
$$

$h_1$ does not use $B$. $h_2$ needs it: it is expressed with a predicate which does not appear in the description of the example at all. Background knowledge *enlarges* the language of hypotheses. Mitchell calls this *constructive induction*.

**Resolution, forward.** Robinson's resolution rule is a single inference rule, which is enough to refute any inconsistent set of clauses. Given a literal $L$ in one clause and $\neg L$ in another, cancel the pair and join the rest:

$$
\frac{C_1=\textit{PassExam}\vee\neg\textit{KnowMaterial}\qquad C_2=\textit{KnowMaterial}\vee\neg\textit{Study}}{C=\textit{PassExam}\vee\neg\textit{Study}}
$$

**Resolution, backward.** Now we know the result $C$ and one parent $C_1$, and we want the other parent $C_2$. In the propositional case, the **inverse resolution operator** is:

1. Find a literal $L$ in $C_1$ that is not in $C$.
2. Let $C_2=\big(C-(C_1-\{L\})\big)\cup\{\neg L\}$.

With the clauses above: $L=\neg\textit{KnowMaterial}$, and $C_2=\{\neg\textit{Study}\}\cup\{\textit{KnowMaterial}\}$, as it should be. But the answer is not unique. $C_2$ may *also* contain any literals of $C_1-\{L\}$, since duplicates merge when the parents are joined. *Deduction is a function; its inverse is a search.*

> [!MATH]
> **The first-order version.** Resolution first needs a unifying substitution $\theta$ with $L_1\theta=\neg L_2\theta$, and then
>
> $$C=(C_1-\{L_1\})\theta\;\cup\;(C_2-\{L_2\})\theta$$
>
> Factor $\theta=\theta_1\theta_2$, where $\theta_1$ acts only on the variables of $C_1$ and $\theta_2$ only on those of $C_2$. If $C_2$ shares no literal with the rest of $C_1$, then $C-(C_1-\{L_1\})\theta_1=(C_2-\{L_2\})\theta_2$. From $L_2\theta_2=\neg L_1\theta_1$ we get $L_2=\neg L_1\theta_1\theta_2^{-1}$. Together:
>
> $$C_2=\big(C-(C_1-\{L_1\})\theta_1\big)\theta_2^{-1}\;\cup\;\{\neg L_1\theta_1\theta_2^{-1}\}$$
>
> The **inverse substitution** $\theta_2^{-1}$ replaces constants by variables. *This is the exact place where generalization happens.*

**The trace, backward from one fact.** Start with $C=GrandChild(Bob,Shannon)$, "Bob is a grandchild of Shannon".

- Take the fact $C_1=Father(Shannon,Tom)$, so $L_1=C_1$ and $\theta_1=\{\}$. Choose $\theta_2^{-1}=\{Shannon/x\}$. Then $C_2=GrandChild(Bob,x)\vee\neg Father(x,Tom)$.
- Take that clause as the new result, with the fact $C_1=Father(Tom,Bob)$. Choose $\theta_2^{-1}=\{Bob/y,\,Tom/z\}$. Then
$$GrandChild(y,x)\vee\neg Father(x,z)\vee\neg Father(z,y)$$

That is the rule $GrandChild(y,x)\leftarrow Father(x,z)\wedge Father(z,y)$, produced from a *single* example. (Here $Father(a,b)$ reads "$a$ is the father of $b$", as in Mitchell's §10.7.) At each step we had choices of fact, of literal and of inverse substitution, and most of the choices lead to nonsense. CIGOL used this operator with a human answering questions; PROGOL tames the search by first building the single *most specific* clause that entails an example, and then searching general-to-specific only inside its bounds.

**Which hypothesis is more general?** Three notions, each contained in the next:

| Notion | Definition | Relation |
|---|---|---|
| more-general-than | $h_j$ covers every instance that $h_k$ covers (P1.2) | special case of θ-subsumption |
| **θ-subsumption** | $C_j$ θ-subsumes $C_k$ if some $\theta$ gives $C_j\theta\subseteq C_k$ | special case of entailment |
| entailment | $C_j\vdash C_k$ | the full notion; undecidable in general |

Example: $B:\;Mother(x,y)\leftarrow Father(x,z)\wedge Spouse(z,y)$ is θ-subsumed by $A:\;Mother(x,y)\leftarrow Father(x,z)$ with the empty substitution, since the literals of $A$ are a subset of those of $B$. A case of entailment without subsumption: $Elephant(father\_of(x))\leftarrow Elephant(x)$ entails $Elephant(father\_of(father\_of(y)))\leftarrow Elephant(y)$ by using the clause *twice*, but no substitution turns the first into a subset of the second.

> [!PITFALL]
> **Why did ILP not conquer the world?** The equation says "can be *proved*". One noisy example makes the constraints contradictory. The search space of first-order clauses is enormous. And adding background knowledge makes the space *larger*, not smaller. The next module shows a setting in which knowledge shrinks the search.

### Step 4 — Algorithmic recipe

```python
from math import log2
from itertools import product

people = ["Victor", "Sharon", "Bob", "Tom"]
facts = {"Father": {("Sharon", "Bob"), ("Tom", "Bob"), ("Bob", "Victor")},
         "Female": {("Sharon",)}}                    # Father(a, b): father of a is b
target = {("Victor", "Sharon")}                      # GrandDaughter(x, y)

def bindings(body, variables=("x", "y")):
    """All assignments of people to the variables which satisfy every literal."""
    new = {a for _, args in body for a in args} - set(variables)
    names = list(variables) + sorted(new)
    out = []
    for values in product(people, repeat=len(names)):
        b = dict(zip(names, values))
        if all(tuple(b[a] for a in args) in facts[p] for p, args in body):
            out.append(b)
    return out

def counts(body):
    bs = bindings(body)
    pos = [b for b in bs if (b["x"], b["y"]) in target]
    return pos, len(pos), len(bs) - len(pos)

def foil_gain(body, literal):
    pos0, p0, n0 = counts(body)
    pos1, p1, n1 = counts(body + [literal])
    if p1 == 0: return 0.0
    keep = {tuple(sorted(b.items())) for b in pos0}
    t = len({k for k in keep if any(set(k) <= set(b.items()) for b in pos1)})
    return t * (log2(p1 / (p1 + n1)) - log2(p0 / (p0 + n0)))

F, yz, zx = ("Female", ("y",)), ("Father", ("y", "z")), ("Father", ("z", "x"))
assert round(foil_gain([], F), 3) == 2.0
assert round(foil_gain([], yz), 3) == 0.415
assert round(foil_gain([F], yz), 3) == 0.0      # the bridge literal gains nothing...
assert round(foil_gain([F, yz], zx), 3) == 2.0      # ...but makes this one possible
assert counts([F, yz, zx])[1:] == (1, 0)            # one positive, no negatives: done
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Mitchell | Ch. 10 | **the only source on this subject among our books**: covering, CN2, FOIL, inverse resolution |
| Mitchell | §3.7 | rules read off a tree, and pruned as rules |
| Murphy | §16.2 | a tree as a set of non-overlapping rules |
| Bishop, Goodfellow | — | no treatment of rule learning |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Rules in a list are ordered.** Rule 5 means "if none of rules 1 to 4 applied". Read alone it may be false.
> - **Relative frequency on small counts.** It loves rules which cover one example. Use the $m$-estimate or a significance test.
> - **The closed world.** FOIL treats every missing fact as false. In a real database, missing usually means unknown.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. A rule covers $10+$ and $10-$. Adding $L_1$ leaves $8+,2-$. Adding $L_2$ leaves $2+,0-$. Which literal does FOIL prefer (without new variables)?
> 2. Given $C=A\vee B$ and $C_1=B\vee D$, find one possible $C_2$.
> 3. Why does background knowledge enlarge the hypothesis space of ILP?
>
> **Answers.** (1) $L_1$: $8(\log_20.8+1)=8(0.678)=5.42$ bits. $L_2$: $2(0+1)=2$ bits. The purer literal loses, because it abandons 8 positives. (2) $L=D$, so $C_2=A\vee\neg D$. (Also valid: $A\vee B\vee\neg D$.) (3) It supplies new predicates that hypotheses may use, as $Parent$ in $h_2$.

---

## P4.3 — Analytical Learning & Combining Prior Knowledge

### Step 1 — Intuition

Show a chess student *one* position in which a knight attacks the king and the queen at the same time. The student understands immediately: "The king must move, so the queen is lost." And will recognise the pattern in thousands of other positions, with other pawns, on other squares.

Our learners so far would need hundreds of examples to find out that the pawns on the far side do not matter. How does the student do it with one? The student **knows the rules of chess**, and uses them to *explain* why the queen was lost. Only what appears in the explanation matters.

That is **analytical learning**: use prior knowledge and deduction to separate the relevant from the accidental. Its weakness is obvious: the knowledge must be right. Inductive learning has the opposite character. This module presents both ends, and then the interesting middle.

### Step 2 — Visual mental model

```mermaid
flowchart LR
    subgraph IND["Purely inductive"]
        I1["ID3, FOIL, backpropagation, GAs"]
        I2["Needs: many examples<br/>Fails: scarce data, wrong bias"]
        I1 --- I2
    end
    subgraph HYB["Hybrid: approximate theory + data"]
        H1["KBANN<br/>theory sets the starting point"]
        H2["TangentProp, EBNN<br/>theory changes the objective"]
        H3["FOCL<br/>theory adds search steps"]
    end
    subgraph ANA["Purely analytical"]
        A1["PROLOG-EBG"]
        A2["Needs: a correct domain theory<br/>Fails: imperfect theory"]
        A1 --- A2
    end
    IND -->|"add prior knowledge"| HYB
    ANA -->|"allow the theory to be wrong"| HYB
    classDef ind fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef hyb fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef ana fill:#fef3c7,stroke:#b45309,color:#0f172a
    class I1,I2 ind
    class H1,H2,H3 hyb
    class A1,A2 ana
```

*The spectrum of Mitchell's Chapters 11 and 12. Most practical problems live in the middle: we know something, but not everything, and some of what we know is wrong.*

| | Inductive | Analytical |
|---|---|---|
| Goal | hypothesis that fits the data | hypothesis that fits the domain theory |
| Justification | statistical inference | deductive inference |
| Advantage | needs little prior knowledge | learns from very few examples |
| Danger | too little data, incorrect bias | imperfect domain theory |

### Step 3 — Full development

#### Explanation-based learning: the safe-to-stack problem

We want the concept $SafeToStack(x,y)$: may object $x$ be put on object $y$? There is **one** positive example:

| | Type | Material | Colour | Volume | Density | Owner |
|---|---|---|---|---|---|---|
| $Obj_1$ | Box | Cardboard | Red | $2$ | $0.3$ | Fred |
| $Obj_2$ | Endtable | Wood | Blue | — | — | Louise |

and the relation $On(Obj_1,Obj_2)$. An inductive learner cannot know whether the colour, the owner or the weight made it safe. But we also have a **domain theory** $B$:

$$
\begin{aligned}
SafeToStack(x,y)&\leftarrow\neg Fragile(y)\\
SafeToStack(x,y)&\leftarrow Lighter(x,y)\\
Lighter(x,y)&\leftarrow Weight(x,w_x)\wedge Weight(y,w_y)\wedge LessThan(w_x,w_y)\\
Weight(x,w)&\leftarrow Volume(x,v)\wedge Density(x,d)\wedge Equal(w,times(v,d))\\
Weight(x,5)&\leftarrow Type(x,Endtable)\\
Fragile(x)&\leftarrow Material(x,Glass)
\end{aligned}
$$

There is one more ingredient, the **operationality criterion**: the final rule may use only predicates that are cheap to evaluate, here those that describe objects directly (*Volume, Density, Type, …*) plus arithmetic. This matters because $SafeToStack(x,y)\leftarrow Lighter(x,y)$ is already in the theory. It is true, and it is not *usable* without more work.

**PROLOG-EBG** repeats three steps for each positive example which is not yet covered.

**1. Explain.** Prove, with the theory, that the example is positive:

```
                 SafeToStack(Obj1, Obj2)
                           |
                   Lighter(Obj1, Obj2)
              /            |              \
     Weight(Obj1,0.6)  LessThan(0.6,5)  Weight(Obj2,5)
       /      |      \                        |
 Volume    Density    Equal              Type(Obj2, Endtable)
 (Obj1,2) (Obj1,0.3) (0.6, 2*0.3)
```

Look at what is missing from the proof: colour, owner, material. They are irrelevant, *and we did not need a second example to find out*.

**2. Analyze.** We could collect the leaves of the proof and replace constants by variables. This is too careless: which constants may vary, and together with which? The right question is: **what are the weakest conditions under which this same proof still works?** Mitchell's name for the answer is the *weakest preimage*, and it is computed by **regression**: push the goal backward through the proof, one rule at a time, keeping only the substitutions that the rules themselves demand.

| Step | Frontier after regressing |
|---|---|
| goal | $SafeToStack(x,y)$ |
| through rule 2 | $Lighter(x,y)$ |
| through rule 3 | $Weight(x,w_x)\wedge LessThan(w_x,w_y)\wedge Weight(y,w_y)$ |
| through rule 4 | $Volume(x,v_x)\wedge Density(x,d_x)\wedge Equal(w_x,times(v_x,d_x))\wedge LessThan(w_x,w_y)\wedge Weight(y,w_y)$ |
| through rule 5 | the same, with $Type(y,Endtable)$ and therefore $w_y=5$ |

**3. Refine.** Add the learned Horn clause:

$$
\boxed{\begin{aligned}SafeToStack(x,y)\leftarrow{}&Volume(x,v_x)\wedge Density(x,d_x)\wedge Equal(w_x,times(v_x,d_x))\\&\wedge LessThan(w_x,5)\wedge Type(y,Endtable)\end{aligned}}
$$

Notice how the constants were treated. The $2$, the $0.3$ and the $0.6$ became variables, because the proof works for any numbers. The $5$ stayed, because it comes from the *theory* (the default weight of an end table) and not from the example. The product survived as a constraint between three variables, a **new feature** which no training example ever mentioned.

> [!INTUITION]
> **But is this learning?** The rule already followed from the theory. Did we learn anything? In principle, no. In practice, a person who knows the rules of chess also "knows" the best opening move: it follows deductively. EBL is **knowledge compilation**: it turns knowledge that is true into knowledge that is fast. The examples tell the learner *which* consequences are worth compiling, namely those that occur in life. Mitchell gives three readings of the same algorithm: theory-guided generalization of examples, example-guided reformulation of theories, and "just" restating what is already known.

Compare the logical constraints:

| | Constraint | Effect of the knowledge $B$ |
|---|---|---|
| ILP | $(B\wedge h\wedge x_i)\vdash f(x_i)$ | enlarges the space of hypotheses |
| EBL | $(h\wedge x_i)\vdash f(x_i)$ and $\mathcal D\wedge B\vdash h$ | shrinks it: only what $B$ entails |

The inductive bias of PROLOG-EBG is therefore *the domain theory*, plus a preference for small sets of maximally general clauses. This is attractive: the bias is not built into the program but supplied as an input.

**Search control and its price.** EBL was used mostly to speed up planners. PRODIGY learned rules of the kind "if you want $On(x,y)$ and $On(y,z)$, first achieve $On(y,z)$" and became two to four times faster. SOAR learned by *chunking* its own problem-solving episodes. But there is the **utility problem**: every learned rule must be *matched* at every step, and after enough rules the matching costs more than the search it saves. PRODIGY kept statistics and deleted rules that did not earn their living: in one run, from 328 learned rules 69 survived the first estimate and 19 the measurement. Memory is not free.

#### Imperfect theories: the middle of the spectrum

Now the realistic case. The theory is approximate and the data are limited. What would the ideal learner do? With no theory, be as good as induction; with a perfect theory, as good as EBL; otherwise do better than both. One would like to minimize a weighted sum, $k_D\operatorname{error}_{\mathcal D}(h)+k_B\operatorname{error}_B(h)$, and Bayes' theorem says how to weight it if we knew the probabilities, which we do not.

If learning is a search, knowledge can enter at three places:

| Knowledge changes… | Systems | In modern words |
|---|---|---|
| the **starting point** | KBANN | initialization, pretraining |
| the **objective** | TangentProp, EBNN | regularization, auxiliary losses |
| the **search steps** | FOCL | proposals, macros |

Throughout we use Mitchell's *Cup* example. Theory:

$$
\begin{aligned}
Cup&\leftarrow Stable,\,Liftable,\,OpenVessel&\qquad Stable&\leftarrow BottomIsFlat\\
Liftable&\leftarrow Graspable,\,Light&\qquad Graspable&\leftarrow HasHandle\\
OpenVessel&\leftarrow HasConcavity,\,ConcavityPointsUp
\end{aligned}
$$

Ten training objects (four cups, six others) disagree with it: two of the cups have no handle, and two non-cups satisfy the theory. So the theory is right in 6 of 10 cases, no better than always answering "not a cup".

#### KBANN: the theory as the initial weights

*Knowledge-Based Artificial Neural Networks* (Shavlik and Towell):

1. Make one sigmoid unit for each Horn clause.
2. For each antecedent, connect it with weight $W$ (or $-W$ if it is negated). With $n$ non-negated antecedents, set the bias to $w_0=-(n-0.5)W$.
3. Add connections with weights close to zero between all other adjacent units.
4. Train everything by backpropagation.

> [!MATH]
> **Why the bias is $-(n-\frac12)W$.** Suppose inputs are $0$ or $1$. If all antecedents hold, the net input is $nW-(n-\frac12)W=+\frac W2$. If even one of the conditions fails, it is at most $-\frac W2$. So the unit computes a soft AND. With Mitchell's $W=4$ the outputs are $\sigma(2)=0.881$ and $\sigma(-2)=0.119$.
>
> **And the hidden condition.** In the second layer the inputs are not $1$ and $0$, but $0.881$ and $0.119$. With all $n$ antecedents "true", the net input is $W\big(0.881\,n-n+\frac12\big)=W(\frac12-0.119\,n)$. For $W=4$ and $n=5$ this is negative: **the AND unit rejects a case in which everything holds.** In general one needs $n<\frac{1/2}{1-\sigma(W/2)}$, which allows $n\le4$ for $W=4$ and $n\le10$ for $W=6$. Large $W$ means a faithful translation, but also saturated sigmoids that learn slowly.

At the start, the network makes exactly the mistakes of the theory: 6 of 10. Then backpropagation repairs it, using the near-zero connections if it needs features which the theory has ignored. In my own small replication on the ten objects, both this network and a randomly initialized one can fit the training data. With leave-one-out testing the theory-initialized one was right on 9 of 10 held-out objects, the random one on about 6. Ten objects are only an illustration, but Shavlik and Towell's real task shows the same: recognising promoter regions in DNA with 106 examples, leave-one-out, KBANN made $4$ errors in $106$ and standard backpropagation $8$.

> [!KEY]
> KBANN does not *enforce* the theory. It starts there. Gradient descent then finds a local minimum *near* the theory. The knowledge is a good neighbourhood, and the data have the last word. Fine-tuning a pretrained network is the same idea at a much larger scale.

#### TangentProp: knowledge about derivatives

Sometimes we do not know rules, but **invariances**. A digit rotated by a small angle is still the same digit. Let $s_j(\alpha,\mathbf x)$ be a transformation (rotation, translation) with parameter $\alpha$ and $s_j(0,\mathbf x)=\mathbf x$. "The target does not change" means that its derivative with respect to $\alpha$ is zero. **TangentProp** (Simard and colleagues) adds these known derivatives to the training objective:

$$
E=\sum_i\Bigg[\big(f(\mathbf x_i)-\hat f(\mathbf x_i)\big)^2+\mu\sum_j\left(\frac{\partial f(s_j(\alpha,\mathbf x_i))}{\partial\alpha}-\frac{\partial\hat f(s_j(\alpha,\mathbf x_i))}{\partial\alpha}\right)^2_{\alpha=0}\Bigg]
$$

An ordinary example fixes the *height* of the function at a point. TangentProp also fixes its *slope* in the directions we understand. The benefit is greatest when data are few:

| Training examples | 10 | 20 | 40 | 80 | 160 | 320 |
|---|---|---|---|---|---|---|
| Error %, TangentProp | 34 | 17 | 7 | 4 | 0 | 0 |
| Error %, backpropagation | 48 | 33 | 18 | 10 | 3 | 0 |

*(Mitchell's Table 12.4, recognition of handwritten digits.)* The full story, with the tangent plane, double backpropagation and the relation to data augmentation, waits for networks: **see P8.3**.

#### EBNN: let the theory supply the derivatives

TangentProp needs a human to state the derivatives. **EBNN** (Mitchell and Thrun) *computes* them. The domain theory is itself a set of previously trained neural networks. For each training example:

1. **Explain**: run the theory networks on $x_i$ and obtain a prediction $A(x_i)$.
2. **Analyze**: differentiate this prediction with respect to every input feature. A large derivative means *relevant*, and a zero derivative means *irrelevant*. This is the smooth version of "which leaves appear in the proof".
3. **Refine**: train the target network on the value *and* on these slopes, using the TangentProp objective.

How much should we trust the theory? Decide it example by example:

$$
\mu_i=1-\frac{\lvert A(x_i)-f(x_i)\rvert}{c}
$$

where $c$ is a constant that normalizes the difference so that $0\le\mu_i\le1$. *If the theory predicts this example correctly, believe its slopes; if it is wrong here, ignore them.* That is elegant, and it is what makes EBNN robust to bad theories. In a robot-control task quoted by Mitchell it needed about 25 episodes, against 90 for the purely inductive method.

#### FOCL: the theory proposes search steps

**FOCL** (Pazzani and Kibler) extends FOIL. When it specializes a rule, it considers two sources of candidates:

1. every single literal, as FOIL does;
2. **all at once**, the logically sufficient conditions of the target according to the theory, *unfolded* into operational literals and then **pruned** of literals whose removal increases the gain.

For *Cup*, starting from $[4+,6-]$:

| Candidate | Covers | FoilGain |
|---|---|---|
| $HasHandle$ (one literal) | $[2+,3-]$ | $0.000$ |
| $ConcavityPointsUp$ (best single literal) | $[4+,3-]$ | $2.058$ |
| unfolded theory, all five literals | $[2+,2-]$ | $0.644$ |
| **the same without $HasHandle$** | $[4+,2-]$ | $\mathbf{2.948}$ |

The pruned theory wins: *BottomIsFlat, Light, HasConcavity, ConcavityPointsUp*. FOCL has jumped four literals deep in one step, where greedy FOIL must see progress after every single literal. It has also *corrected* the theory: data overruled the handle. One more ordinary literal, $\neg HandleOnTop$, reaches $[4+,0-]$.

And if the theory is bad? Its candidate has a low gain, and is not chosen. The theory proposes and the data decide. On legal and illegal chess positions (60 training examples, theory 76% correct), FOIL reached 86% and FOCL 94%.

### Step 4 — Algorithmic recipe

```python
import numpy as np
sigma = lambda a: 1 / (1 + np.exp(-a))

names = ["BottomIsFlat", "ConcavityPointsUp", "HasConcavity", "HasHandle", "Light"]
X = np.array([[1,1,1,1,1], [1,1,1,0,1], [1,1,1,0,1], [1,1,1,1,1],       # four cups
              [1,1,1,1,1], [1,0,0,0,1], [1,1,1,1,1],                    # six others
              [0,1,1,0,0], [0,0,1,1,1], [1,0,1,0,0]])
y = np.array([1,1,1,1,0,0,0,0,0,0])

def and_unit(inputs, W=4.0):
    """KBANN's translation of a Horn clause with un-negated antecedents."""
    n = inputs.shape[1]
    return sigma(W * inputs.sum(1) - (n - 0.5) * W)

def theory_net(X, W):
    flat, up, conc, handle, light = X.T.astype(float)
    stable    = and_unit(np.c_[flat], W)
    graspable = and_unit(np.c_[handle], W)
    liftable  = and_unit(np.c_[graspable, light], W)
    vessel    = and_unit(np.c_[conc, up], W)
    return and_unit(np.c_[stable, liftable, vessel], W)

out = theory_net(X, 4.0)
print(out.round(2), "accuracy before training:", ((out > .5) == y).mean())
assert ((out > .5) == y).mean() == 0.6            # exactly the errors of the theory

# The faithful-AND condition: net input in layer 2 when all n inputs are "true"
net = lambda n, W: W * n * sigma(W / 2) - (n - 0.5) * W
assert net(4, 4.0) > 0 > net(5, 4.0)
```

To train it further, copy these weights into any neural-network library, add small random weights elsewhere, and run ordinary backpropagation (Part 7).

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Mitchell | Ch. 11 | **PROLOG-EBG**, the weakest preimage, the utility problem |
| Mitchell | Ch. 12 | **KBANN, TangentProp, EBNN, FOCL** in one framework |
| Bishop | §5.5.4 | TangentProp in modern notation (our P8.3) |
| Goodfellow | §7.14 | tangent prop, tangent distance, double backpropagation, and the link to data augmentation |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **EBL cannot repair a wrong theory.** Its conclusions are exactly as true as its premises. It also cannot learn what the theory does not entail.
> - **"Prior knowledge always helps."** A wrong theory used as a hard constraint does harm. The hybrids work because the data can overrule it.
> - **Generalizing constants by hand.** Turning every constant into a variable destroys the $5$ in our rule, or the equality between two arguments. Regression through the proof tells you which ones may vary.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. In the safe-to-stack rule, why is $Material(x,Cardboard)$ missing although it was true in the example?
> 2. KBANN: a clause $A\leftarrow B,\,C,\,\neg D$. Give its weights and bias for $W=4$.
> 3. In EBNN, what does $\mu_i=0$ mean?
>
> **Answers.** (1) It does not occur in the proof, so the proof still works without it. (2) $+4$ for $B$ and $C$, $-4$ for $D$, bias $-(2-0.5)\cdot4=-6$: only *non-negated* antecedents are counted. Check: $B=C=1,D=0$ gives $+2$; with $D=1$ it gives $-2$. (3) The theory is maximally wrong on this example; its derivatives are ignored and only the observed value is used.

---

## P4.4 — Evolutionary Learning

### Step 1 — Intuition

Every learner so far improved *one* hypothesis, step by step. Nature does something else. It keeps a whole **population**, lets the better members have more children, and mixes and slightly corrupts the children. No individual ever computes a gradient. And yet, eyes appeared.

A genetic algorithm copies this. It asks only one thing of your problem: *that you can score a candidate*. No derivatives, no convexity, no probability model. This is its strength, and also the reason why it should be your last choice when derivatives do exist: it uses very little of what you know.

### Step 2 — Visual mental model

```
  generation t                                            generation t+1

  10011  fitness 361  ──┐
  11000  fitness 576  ──┼─ SELECT ──► 11000   CROSSOVER ──► 11|011  ─ MUTATE ─► 11011
  01101  fitness 169  ──┤ (better      10011   (cut, swap)   10|000              10001
  01000  fitness  64  ──┘  = more                                                    ^
                           copies)                              one random bit flipped
```

Selection *exploits* what already works. Crossover *combines*. Mutation *explores*, and restores what has been lost. Remove selection and you have a random walk; remove mutation and any value lost from the population is lost for ever.

### Step 3 — Full development

#### The algorithm

```
GA(Fitness, threshold, p, r, m)            p = population size
    P = p random hypotheses                r = fraction replaced by crossover
    evaluate every h in P                  m = mutation rate
    while max Fitness(h) < threshold:
        1. Select    (1-r)*p members of P, with probability ~ fitness, copy them to Ps
        2. Crossover choose r*p/2 pairs in the same way; add both children to Ps
        3. Mutate    m percent of the members of Ps: flip one random bit
        4. P = Ps;  evaluate every h in P
    return the best h in P
```

#### Representation: how a rule becomes a string

Use one bit for each *allowed value*. *Outlook* has three values, so `011` means "Overcast or Rain", and `111` means "do not care". *Wind* has two values. With *PlayTennis* as a two-bit postcondition:

$$
\text{IF } \textit{Wind}=\textit{Strong}\text{ THEN }\textit{PlayTennis}=\textit{Yes}\quad\longrightarrow\quad\underbrace{111}_{\text{Outlook}}\;\underbrace{10}_{\text{Wind}}\;\underbrace{10}_{\text{PlayTennis}}
$$

Two rules of hygiene. Every string the operators can produce should mean something (what is the postcondition `11`? choose the encoding so that it cannot appear, or give it very low fitness). And parts that belong together should lie close together; the schema theorem will explain why.

#### Selection

| Method | Rule | Character |
|---|---|---|
| Fitness-proportionate (roulette) | $\Pr(h_i)=\frac{f(h_i)}{\sum_jf(h_j)}$ | sensitive to scale: adding 1000 to every fitness removes all selection pressure |
| **Tournament** | draw two at random; the fitter wins with probability $q$ | depends only on the *order* |
| Rank | probability proportional to rank | also only the order |

*Example.* Let the strings be binary numbers and $f(x)=x^2$. The population $01101,\,11000,\,01000,\,10011$ is $13,24,8,19$, with fitness $169,576,64,361$; the mean is $292.5$. Roulette probabilities: $0.144,\,0.492,\,0.055,\,0.309$. The best string is expected to be copied $4\times0.492=1.97$ times, the worst $0.22$ times.

#### Crossover and mutation

A **crossover mask** says which parent supplies each bit of the first child; the second child gets the opposite. (Examples from Mitchell's Table 9.2.)

| Operator | Parents | Mask | Children |
|---|---|---|---|
| Single-point | `11101001000`, `00001010101` | `11111000000` | `11101010101`, `00001001000` |
| Two-point | the same | `00111110000` | `11001011000`, `00101000101` |
| Uniform | the same | `10011010011` | `10001000100`, `01101011001` |
| Point mutation | `11101001000` | — | `11101011000` |

Crossover creates no new bit values: at every position, the children together carry exactly the bits of the parents. Only mutation can bring back a value that has died out.

> [!TEACHER NOTE]
> **A real system.** GABIL learns *sets* of rules, encoded as strings of variable length. Fitness is $(\text{fraction correct})^2$; $r=0.6$, $m=0.001$, and the population is between 100 and 1000. Its crossover chooses two points in one parent, notes their distances from the nearest rule borders, and permits in the other parent only cuts with the same distances, so that children are always whole rules. On twelve tasks its accuracy was 92.1%, while C4.5, AQ14 and similar learners ranged between 91.2% and 96.6%. Two extra operators, *AddAlternative* and *DropCondition* (generalizations known from rule learning), raised it to 95.2%. Knowledge about the problem, again, helped more than evolution did.

#### The Schema Theorem

What is a genetic algorithm really processing? Holland's answer: not strings, but **schemas** (or schemata), patterns over $\{0,1,*\}$ where $*$ means "anything". The string `0010` is an instance of `00**`, `0*10`, `****` and others; in total of $2^4=16$ schemas, because each position either keeps its bit or becomes $*$. By testing one string, we collect evidence on $2^l$ patterns.

For a schema $s$ define

| Symbol | Meaning | For $s=$ `1**0*` |
|---|---|---|
| $m(s,t)$ | number of instances in the population at time $t$ | — |
| $\hat u(s,t)$ | average fitness of these instances | — |
| $\bar f(t)$ | average fitness of the whole population | — |
| $o(s)$ | **order**: number of fixed positions | $2$ |
| $d(s)$ | **defining length**: distance between the first and last fixed position | $4-1=3$ |

**Step 1: selection.** Draw $n$ members with probability $\Pr(h)=\frac{f(h)}{n\bar f(t)}$. One draw gives an instance of $s$ with probability

$$
\sum_{h\in s}\frac{f(h)}{n\bar f(t)}=\frac{m(s,t)\,\hat u(s,t)}{n\,\bar f(t)}
$$

because $\hat u(s,t)=\frac{1}{m(s,t)}\sum_{h\in s}f(h)$. After $n$ independent draws,

$$
\mathbb E[m(s,t+1)]=\frac{\hat u(s,t)}{\bar f(t)}\,m(s,t)
$$

*A schema grows by the ratio of its fitness to the average.* If the ratio stayed at a constant $c>1$, it would grow like $c^t$, exponentially.

**Step 2: single-point crossover.** The cut falls at one of $l-1$ places, uniformly. It can damage $s$ only if it falls *between* its first and last fixed position, which has probability $\frac{d(s)}{l-1}$. Even then the other parent may, by luck, supply the right bits. So

$$
\Pr(\text{survives crossover})\ge1-p_c\frac{d(s)}{l-1}
$$

**Step 3: mutation.** Each bit flips independently with probability $p_m$. All $o(s)$ fixed bits must stay: probability $(1-p_m)^{o(s)}$, which is exact.

Together:

$$
\boxed{\;\mathbb E[m(s,t+1)]\;\ge\;\frac{\hat u(s,t)}{\bar f(t)}\,m(s,t)\left(1-p_c\frac{d(s)}{l-1}\right)(1-p_m)^{o(s)}\;}
$$

> [!INTUITION]
> **Short, low-order, above-average schemas spread.** They are called *building blocks*, and the hope is that crossover assembles them into larger ones. That is why related genes should be neighbours in your encoding.

*Check with our four strings*, with $p_c=1$, $p_m=0.001$, $l=5$. The last column is a simulation of many generations started from the same population.

| Schema | $m$ | $\hat u$ | After selection | Lower bound | Simulated |
|---|---|---|---|---|---|
| `1****` | $2$ | $468.5$ | $3.203$ | $3.200$ | $3.200$ |
| `*10**` | $2$ | $320$ | $2.188$ | $1.638$ | $2.231$ |
| `1***0` | $1$ | $576$ | $1.969$ | $0$ | $1.741$ |

For the first schema the theorem is exact: nothing can cut a single position. For the third, the bound is worthless: it promises $\ge0$ because *every* cut separates the two ends, but in reality the partner very often supplies the missing bit.

> [!PITFALL]
> **What the theorem does not say.** It is an inequality for *one* generation. It ignores the instances *created* by crossover and mutation. $\hat u$ is estimated from the current sample, and changes as the population changes, so "exponential growth" does not continue for long. And growth of good schemas is not a proof that the optimum will be found. Treat it as a design hint and not as a convergence theorem.

#### Crowding, and how to keep diversity

One individual that is fitter than all the others fills the population with its copies and near-copies. Diversity disappears, and crossover of identical parents does nothing. This is **crowding**. The remedies:

| Remedy | Idea |
|---|---|
| Tournament or rank selection | a super-individual cannot win by a factor of a hundred |
| **Fitness sharing** | divide the fitness by the number of similar individuals: crowded hills pay less |
| **Restricted mating (speciation)** | only similar individuals recombine, so that clusters, or *species*, form |
| Spatial populations | individuals live on a grid or on islands and mate locally; migration is rare. This also runs well in parallel |

#### Genetic programming: evolving programs

Koza's step: let the individuals be **syntax trees**. Here is $\sin(x)+\sqrt{x^2+y}$:

```
            +
          /   \
       sin     sqrt
        |        |
        x        +
               /   \
              ^     y
            /   \
           x     2
```

You choose the *primitives* (functions and terminals). Crossover exchanges a random subtree of one parent with a random subtree of another. The child is always syntactically valid, although it may be very different from both parents. Fitness is measured by *running* the program on test cases.

Koza's block-stacking problem asks for a program that spells "universal" from any starting position of the blocks. With a population of 300 and 166 test problems, the following solution appeared after 10 generations:

$$
\texttt{(EQ (DU (MT CS) (NOT CS)) (DU (MS NN) (NOT NN)))}
$$

"Move blocks from the stack to the table until the stack is empty; then move the next necessary block onto the stack until none is needed." Nobody wrote this. In a larger project, a population of 640 000 circuits evolved an electronic filter. 98% of the first random circuits could not even be simulated, but after 137 generations the best was nearly perfect. The choice of primitives and the fitness function carried much of the knowledge, and the computer carried the bill.

#### Learning and evolution: Lamarck and Baldwin

If an animal learns something in its life, do its children inherit it? **Lamarck** (in 1809) said yes. The biological evidence says no: experience does not rewrite the genes. In a *computer* nothing forbids it: improve each individual by a few steps of local search, and write the result back into its string. These hybrids, often called memetic algorithms, frequently work better than either method alone.

More subtle is the **Baldwin effect**: learning can guide evolution *although nothing learned is inherited*.

1. In a changing world, individuals who can learn survive more often.
2. An ability to learn lets a population tolerate imperfect genes, so more diversity survives.
3. A gene combination that is *nearly* right is now worth something, because learning supplies the rest. So evolution can feel its way uphill.

Hinton and Nowlan showed this in a famous small experiment. There are 20 genes. Fitness is high only if *all twenty* are right; otherwise there is no reward at all. It is a needle in a haystack of $2^{20}\approx10^6$ strings, and there is no slope to follow. Now let genes have three alleles, $1$ (right), $0$ (wrong) and $?$ (*learnable*), and give every individual 1000 random trials to guess its question marks. The sooner it succeeds, the higher its fitness.

I ran this (population 1000, alleles drawn with probability $0.25,0.25,0.5$, average of 20 runs):

| | Generation 0 | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| Mean fitness, with learning | $1.0$ | $2.3$ | $10.7$ | $16.3$ | $19.1$ |
| Mean fitness, without learning | $1.0$ | $1.0$ | $1.0$ | $1.0$ | $1.0$ |

With learning, the wrong alleles vanished completely, and the share of right ones rose from $0.25$ to $0.76$. Without it, nothing happened in any of the 20 runs. **Learning turned a needle into a hill.** Notice also that $24\%$ of the genes were still "?" at the end: once learning is quick, there is little pressure to fix the last ones.

### Step 4 — Algorithmic recipe

```python
import numpy as np
rng = np.random.default_rng(0)

def ga(fitness, l, n=100, pc=0.6, pm=0.01, gens=60, q=0.75):
    P = rng.integers(0, 2, (n, l))
    best = max(P, key=fitness).copy()
    for _ in range(gens):
        f = np.array([fitness(h) for h in P])
        a, b = rng.integers(0, n, (2, n))                        # tournaments of two
        hi, lo = np.where(f[a] >= f[b], a, b), np.where(f[a] >= f[b], b, a)
        S = P[np.where(rng.random(n) < q, hi, lo)]
        for i in range(0, n - 1, 2):                     # single-point crossover
            if rng.random() < pc:
                c = rng.integers(1, l)
                S[i, c:], S[i+1, c:] = S[i+1, c:].copy(), S[i, c:].copy()
        P = np.where(rng.random(S.shape) < pm, 1 - S, S) # mutation
        P[0] = best                                      # elitism: keep the best
        best = max(P, key=fitness).copy()
    return best

target = rng.integers(0, 2, 40)
found = ga(lambda h: (h == target).mean() ** 2, 40)
print("bits right:", (found == target).sum(), "of 40")
assert (found == target).sum() >= 38

# The schema theorem on Goldberg's four strings, for s = 1****
pop = np.array([[int(c) for c in s] for s in ["01101", "11000", "01000", "10011"]])
f = (pop @ [16, 8, 4, 2, 1]) ** 2.0
inst = pop[:, 0] == 1
growth = f[inst].mean() / f.mean() * inst.sum()      # expected copies
assert round(growth, 3) == 3.203
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Mitchell | Ch. 9 | **the only treatment among our books**: GABIL, schema theorem, genetic programming, Baldwin effect |
| Bishop, Murphy, Goodfellow | — | gradient-based optimization instead (Parts 7 and 8) |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Using a GA where a gradient exists.** On a smooth problem with thousands of parameters, backpropagation is better by orders of magnitude. Evolution earns its place with discrete structures, programs, and black-box simulators.
> - **Forgetting that fitness overfits.** Thousands of candidates scored on one training set is an enormous multiple comparison. Keep an untouched test set.
> - **A lazy fitness function.** Evolution optimizes what you *wrote* and not what you *meant*, and it finds every loophole.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. For $s=$ `**1*0***` give order, defining length, and the chance to survive single-point crossover with $p_c=0.8$ (bound).
> 2. A schema has twice the average fitness, $d(s)=l-1$ and $p_c=1$. What does the theorem promise?
> 3. How does the Baldwin effect differ from Lamarckian evolution?
>
> **Answers.** (1) Order $2$; $d=5-3=2$; $1-0.8\cdot\frac27=0.771$. (2) Nothing: the bound is zero. It does not say that the schema disappears. (3) In Lamarck's version the learned improvement is written into the genes. In Baldwin's it is not; learning only changes *who survives*.

---

## P4.5 — Committees, Bagging & Random Forests

### Step 1 — Intuition

At a country fair, 787 people guess the weight of an ox. Most of them are quite wrong. The *average* of the guesses is almost exactly right. (Francis Galton published this in 1907.)

Why does it work? Each guess is truth plus error. Some guess too high and some too low, and in the average the errors cancel. But one condition is hidden here. If the farmer first shouts "I say 600 kilos!", everybody's error leans the same way, and then averaging a million people does not help.

> [!KEY]
> A committee is only as good as its **disagreement**. Everything in this module is an answer to one question: *how do we get models that are good individually, but make different mistakes?*

### Step 2 — Visual mental model

```mermaid
flowchart TD
    D["Training data"]
    subgraph P["Bagging and random forests: PARALLEL"]
        B1["bootstrap 1 -> deep tree"]
        B2["bootstrap 2 -> deep tree"]
        B3["bootstrap M -> deep tree"]
        BA["average or vote<br/>reduces VARIANCE"]
        B1 --> BA
        B2 --> BA
        B3 --> BA
    end
    subgraph S["Boosting: SEQUENTIAL"]
        S1["weak tree 1"]
        S2["weak tree 2<br/>fits what is still wrong"]
        S3["weak tree M"]
        SA["weighted sum<br/>reduces BIAS"]
        S1 --> S2 --> S3 --> SA
    end
    subgraph K["Stacking: META-LEARNER"]
        K1["tree, SVM, network, ..."]
        K2["out-of-fold predictions"]
        K3["second model learns<br/>whom to trust"]
        K1 --> K2 --> K3
    end
    D --> P
    D --> S
    D --> K
    classDef data fill:#e2e8f0,stroke:#334155,color:#0f172a
    classDef bag fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef boost fill:#fee2e2,stroke:#b91c1c,color:#0f172a
    classDef stack fill:#dcfce7,stroke:#15803d,color:#0f172a
    class D data
    class B1,B2,B3,BA bag
    class S1,S2,S3,SA boost
    class K1,K2,K3 stack
```

*Three ways to build a committee. Bagging starts from strong, unstable members and calms them. Boosting starts from weak, stable members and strengthens them. Stacking takes different members and learns how much to trust each.*

### Step 3 — Full development

#### How much does averaging help?

Let the truth be $h(\mathbf x)$ and let model $m$ predict $f_m(\mathbf x)=h(\mathbf x)+\epsilon_m(\mathbf x)$. The average error of the members is

$$
E_{\text{AV}}=\frac1M\sum_{m=1}^M\mathbb E_{\mathbf x}\big[\epsilon_m(\mathbf x)^2\big]
$$

and the error of the committee $f_{\text{COM}}=\frac1M\sum_mf_m$ is

$$
E_{\text{COM}}=\mathbb E_{\mathbf x}\left[\Big(\frac1M\sum_{m=1}^M\epsilon_m(\mathbf x)\Big)^2\right]
=\frac{1}{M^2}\sum_{m}\sum_{l}\mathbb E_{\mathbf x}[\epsilon_m\epsilon_l]
$$

**The dream.** Suppose the errors have mean zero and are uncorrelated, $\mathbb E[\epsilon_m\epsilon_l]=0$ for $m\ne l$. Only the $M$ diagonal terms remain:

$$
\boxed{\;E_{\text{COM}}=\frac1M\,E_{\text{AV}}\;}
$$

A hundred models give one hundredth of the error. "This apparently dramatic result", as Bishop calls it, is almost never seen, because models trained on the same data make the same mistakes.

**The guarantee.** Without any assumption, Jensen's inequality for the square gives $\big(\frac1M\sum_m\epsilon_m\big)^2\le\frac1M\sum_m\epsilon_m^2$, so

$$
E_{\text{COM}}\le E_{\text{AV}}
$$

This holds for every error function that is convex in the prediction, and also for weighted averages with non-negative weights summing to one. Read it carefully: the committee is never worse than its *average member*. It may well be worse than its **best** member.

**The reality.** Now let the errors have equal variance $\sigma^2$ and equal pairwise correlation $\rho$:

$$
\operatorname{Var}\Big(\frac1M\sum_m\epsilon_m\Big)=\frac1{M^2}\big(M\sigma^2+M(M-1)\rho\sigma^2\big)
$$

$$
\boxed{\;\operatorname{Var}=\rho\,\sigma^2+\frac{1-\rho}{M}\,\sigma^2\;}
$$

| $\rho$ | $M=1$ | $M=10$ | $M=100$ | $M\to\infty$ |
|---|---|---|---|---|
| $0$ | $1$ | $0.100$ | $0.010$ | $0$ |
| $0.05$ | $1$ | $0.145$ | $0.060$ | $0.05$ |
| $0.3$ | $1$ | $0.370$ | $0.307$ | $0.30$ |
| $0.6$ | $1$ | $0.640$ | $0.604$ | $0.60$ |

The second term can be bought away with computing time. The first cannot: **$\rho\sigma^2$ is a floor.** Past a few dozen models, the only way forward is to reduce the correlation. (Goodfellow writes the same formula for $k$ models with error variance $v$ and covariance $c$: $\frac vk+\frac{k-1}kc$.)

**And for votes?** If $M$ independent classifiers each err with probability $\epsilon$, the majority is wrong with the binomial tail probability $\sum_{k>M/2}\binom Mk\epsilon^k(1-\epsilon)^{M-k}$. For 25 voters with $\epsilon=0.35$ this is $0.06$. For 21 voters with $\epsilon=0.55$ it is $0.68$: *a majority of voters who are worse than chance is worse than one of them.* Condorcet knew this in 1785.

#### A committee is not Bayesian model averaging

The two formulas look like twins:

$$
\begin{aligned}
\text{BMA:}\quad&p(y\mid\mathbf x,\mathcal D)=\sum_{m}p(y\mid\mathbf x,m)\,p(m\mid\mathcal D)\\
\text{Ensemble:}\quad&p(y\mid\mathbf x)=\sum_mw_m\,p(y\mid\mathbf x,m)
\end{aligned}
$$

They answer different questions. **BMA** assumes that *one* of the models generated *all* the data, and we do not know which. The weights express our ignorance, and ignorance disappears with data: as $N\to\infty$, the posterior $p(m\mid\mathcal D)$ concentrates on a single model, the one closest to the truth in KL divergence. An **ensemble** says that the combination *itself* is the model; different points may be explained by different members, and the weights need not go to 0 or 1.

> [!MATH]
> **See it with a coin.** The truth is $\theta=0.5$. We have two models: $\theta_1=0.3$ and $\theta_2=0.6$, with equal priors. The KL divergences from the truth are $0.087$ and $0.020$ nats, so each toss moves the log posterior odds by $0.067$ on average toward model 2. With exactly half heads:
>
> | Tosses $N$ | $p(\theta_1\mid\mathcal D)$ | BMA predicts |
> |---|---|---|
> | 10 | $0.339$ | $0.498$ |
> | 50 | $0.034$ | $0.590$ |
> | 100 | $0.0013$ | $0.600$ |
> | 500 | $3\times10^{-15}$ | $0.600$ |
>
> With *more* data BMA becomes certain of a *wrong* model, and its prediction gets worse: from $0.498$ to $0.600$. The mixture with weights $\frac13,\frac23$ predicts $\frac13(0.3)+\frac23(0.6)=0.5$. Perfect, for ever. The truth was never one of the models, but it was a *combination* of them.

Keep the difference in one sentence.

> [!KEY]
> **BMA is soft model selection. An ensemble is a bigger model.** If the true model is on your list, BMA is optimal. If it is not (and it never is), a combination can represent what no member can. Therefore ensembles gain accuracy, and BMA mostly gives honesty about uncertainty.

#### Bagging

We need many training sets and have one. The bootstrap (P1.11) makes more: draw $N$ examples *with replacement*. Train a model on each bootstrap sample and average (or vote). This is **bagging**, *b*ootstrap *agg*regat*ing*, due to Breiman.

> [!MATH]
> **Why bagging reduces variance and not bias (exit-test question).** Let $\phi_1,\dots,\phi_M$ be the models from the $M$ bootstrap samples. They are *identically distributed* (all made by the same random recipe), but not independent.
>
> - *Bias.* The expectation of an average is the average of the expectations. Since all of these are equal, $\mathbb E[\frac1M\sum_m\phi_m(\mathbf x)]=\mathbb E[\phi_1(\mathbf x)]$. The bias of the ensemble **equals** the bias of a single bootstrap-trained model.
> - *Variance.* By the formula above it falls from $\sigma^2$ to $\rho\sigma^2+\frac{1-\rho}M\sigma^2$.
>
> So bag models with *low bias and high variance*: deep, unpruned trees. Bagging something stable gains nothing.

The last sentence is easy to confirm. On a standard test problem (Friedman's function, described below) with 200 training points, the mean squared distance from the true function fell from $11.4$ for one deep tree to $4.7$ for bagged trees. For linear regression it was $5.50$ alone and $5.50$ bagged. The average of linear models is a linear model, and it was hardly moving.

**Out-of-bag estimation.** An example is missing from a bootstrap sample with probability $(1-\frac1N)^N\to e^{-1}=0.368$. So each tree has not seen about 37% of the data. Predict every example using only the trees that did not see it: this gives an honest error estimate *without a validation set and without cross-validation*. It is slightly pessimistic, because each example is judged by about a third of the forest.

Two prices are paid. A forest cannot be read like a tree. And even the bagged trees remain correlated: if one feature dominates, all of them ask about it first.

#### Random forests

Breiman's idea attacks $\rho$ directly. Grow each tree on a bootstrap sample, but **at every split, consider only a random subset of $m$ of the $p$ features**. The strong feature is absent from most of the menus, so other features get their chance, and the trees become different.

Customary values: $m\approx\sqrt p$ for classification, $m\approx p/3$ for regression. Treat both as starting points for tuning. With $m=p$ we are back at bagging.

*What the trade looks like.* Friedman's function is $y=10\sin(\pi x_1x_2)+20(x_3-\frac12)^2+10x_4+5x_5+\varepsilon$, with ten features, of which five are pure noise. I trained forests on 60 different training sets of size 200 and measured every term of the formula:

| $m$ | Variance of one tree $\sigma^2$ | Correlation $\rho$ | Variance of the infinite forest $\rho\sigma^2$ | Squared bias | Bias² + variance |
|---|---|---|---|---|---|
| 1 | $20.4$ | $0.02$ | $0.51$ | $10.09$ | $10.60$ |
| 3 | $15.4$ | $0.04$ | $0.68$ | $5.25$ | $5.93$ |
| 5 | $13.0$ | $0.07$ | $0.88$ | $4.09$ | $4.98$ |
| 10 (bagging) | $11.0$ | $0.11$ | $1.26$ | $3.55$ | $\mathbf{4.81}$ |

> [!TEACHER NOTE]
> Read the columns. With smaller $m$ the individual trees get *worse* and the forest's variance gets *smaller*: exactly the trade that was promised. But the bias rises, since a tree that must often split on noise features cannot follow the function. On this problem, with half of the features useless, plain bagging wins and $m=\sqrt{10}\approx3$ is a poor choice. On problems with many moderately useful, correlated features the balance is the other way. **"Use $\sqrt p$" is a default, not a theorem.**

Does a forest overfit when we add trees? No: as $M$ grows, the average converges to its expectation, and the variance only falls. More trees cost time, not accuracy. (The *individual depth* may still matter with very noisy labels.) Remember this contrast when we come to boosting, where the number of trees is the dangerous parameter.

#### The same trick with neural networks

Neural networks need no bootstrap to disagree. Different random initializations, different mini-batch orders and different hyperparameters lead them to different solutions, and averaging helps reliably. Goodfellow's warning is good: because any method can buy extra accuracy in this way, benchmark papers should compare single models. Dropout (Part 8) can be understood as bagging an exponential number of networks that share their weights.

#### Stacking

Why should all the members have equal votes? Learn the weights:

$$
\hat{\mathbf w}=\arg\min_{\mathbf w}\sum_{n=1}^NL\Big(y_n,\;\sum_{m=1}^Mw_m\,f_m(\mathbf x_n)\Big)
$$

Written like this, it fails. If model 7 has memorized the training set, it gets weight 1. The model must be judged on examples it has **not** seen. So use out-of-fold predictions:

$$
\hat{\mathbf w}=\arg\min_{\mathbf w}\sum_{n=1}^NL\Big(y_n,\;\sum_{m=1}^Mw_m\,\hat f_m^{(-n)}(\mathbf x_n)\Big)
$$

where $\hat f_m^{(-n)}$ was trained without the fold that contains example $n$. This is **stacking** (Wolpert). A simple second-level model is best, for example a linear one with non-negative weights. Unlike BMA, it never assumes that any member is true. The team that shared the best score in the Netflix competition was named, with justice, *The Ensemble*.

#### Error-correcting output codes

A committee may also share the *work* of a many-class problem. Give each of the $K$ classes a binary codeword of length $B$, and train $B$ binary classifiers, one for each bit. To classify, compute the $B$ bits and choose the class with the nearest codeword (Hamming distance).

| Code for 10 classes | Bits | Minimum distance | Wrong bits corrected |
|---|---|---|---|
| natural binary code | 4 | 1 | 0 |
| one-versus-all | 10 | 2 | 0 |
| **ECOC** | 15 | 7 | 3 |

A code with minimum distance $d_{\min}$ corrects $\lfloor\frac{d_{\min}-1}2\rfloor$ wrong bits. If each bit is wrong independently with probability $0.1$, the 4-bit code fails with probability $1-0.9^4=0.34$. The 15-bit code can fail only when four or more bits are wrong: probability $0.056$. If the bit classifiers err together, the gain shrinks. Independence, once more, is the currency. Murphy reports that random codes work about as well as carefully designed ones.

### Step 4 — Algorithmic recipe

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

def friedman(n, rng, noise=1.0):
    X = rng.random((n, 10))
    f = 10*np.sin(np.pi*X[:,0]*X[:,1]) + 20*(X[:,2]-.5)**2 + 10*X[:,3] + 5*X[:,4]
    return X, f, f + noise * rng.standard_normal(n)

def forest(X, y, Xte, M=200, m=None, seed=0):
    rng, n = np.random.default_rng(seed), len(y)
    test = np.zeros(len(Xte)); oob_sum = np.zeros(n); oob_cnt = np.zeros(n)
    for _ in range(M):
        idx = rng.integers(0, n, n)                   # bootstrap sample
        out = np.setdiff1d(np.arange(n), idx)         # about 37% are left out
        tree = DecisionTreeRegressor(max_features=m,
                                     random_state=int(rng.integers(1 << 31)))
        tree.fit(X[idx], y[idx])
        test += tree.predict(Xte) / M
        oob_sum[out] += tree.predict(X[out]); oob_cnt[out] += 1
    ok = oob_cnt > 0
    return test, np.mean((y[ok] - oob_sum[ok] / oob_cnt[ok]) ** 2)

rng = np.random.default_rng(1)
X, _, y = friedman(200, rng);  Xte, fte, yte = friedman(2000, rng)
single = DecisionTreeRegressor(random_state=0).fit(X, y).predict(Xte)
bag, oob = forest(X, y, Xte)
print("one tree %.2f | bagged %.2f | OOB %.2f" %
      (np.mean((single-yte)**2), np.mean((bag-yte)**2), oob))
assert np.mean((bag-yte)**2) < 0.7 * np.mean((single-yte)**2)

# The correlated-committee formula, by simulation
M, rho = 10, 0.3
common, own = rng.standard_normal((200000, 1)), rng.standard_normal((200000, M))
e = np.sqrt(rho) * common + np.sqrt(1-rho) * own
assert abs(e.mean(1).var() - (rho + (1-rho)/M)) < 0.01
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Bishop | §14.1–14.2 | **BMA versus combination**, stated first; the $\frac1M$ result and the Jensen guarantee |
| Murphy | §16.2.5, §16.6 | **random forests**, stacking, ECOC, and the asymptotic argument on BMA |
| Goodfellow | §7.11 | the correlated formula; ensembles of networks; bridge to dropout |
| Mitchell | — | written before random forests; the weighted-majority bound of P1.12 is his contribution |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **"The ensemble is at least as good as its best member."** No. The guarantee concerns the *average* member. One excellent model diluted by nine bad ones suffers.
> - **Bagging stumps or linear models.** They are stable, so there is no variance to remove. Bagging cannot repair bias.
> - **Stacking with in-sample predictions.** The most overfitted member gets the largest weight.
> - **Reporting the OOB error after choosing $m$ by the OOB error.** It has become a validation score. Use a fresh test set.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Trees have variance $4$ and correlation $0.25$. What is the variance of 20 averaged trees, and the limit?
> 2. Why are the trees in a random forest usually *not* pruned?
> 3. More data make BMA put all its weight on one model. Why is this not the ensemble effect?
>
> **Answers.** (1) $0.25\cdot4+\frac{0.75}{20}\cdot4=1.15$; the limit is $1$. (2) Pruning trades variance for bias. Averaging removes the variance already, and it cannot remove bias. (3) BMA's weights measure uncertainty about *which single model* is right. They vanish with evidence. The ensemble effect is cancellation among errors, and needs several members with positive weight.

---

## P4.6 — Boosting

### Step 1 — Intuition

In 1988 Kearns and Valiant asked a question that sounds like a riddle. Suppose you have a learning algorithm which is only *slightly* better than guessing: right 51% of the time, always, however the examples are weighted. Can it be converted into an algorithm that is right 99.9% of the time?

Schapire answered in 1990: **yes**. Weak and strong learnability are the same thing. A few years later Freund and Schapire found a version so simple that it fits into ten lines. It is called AdaBoost.

Here is how a student boosts herself before an examination. She takes a practice test. Next evening she does not repeat the whole book: she works mainly on *the questions she got wrong*. The third evening, on what is still wrong. No single evening makes her an expert. The sum of the evenings does.

> [!KEY]
> Bagging asks many experts the *same* question and averages. Boosting asks each new expert only about *what the others still get wrong*, and adds.

### Step 2 — Visual mental model

![Single Decision Tree vs Bagged Random Forest vs Gradient Boosting](figures/fig12_tree_bagging_boosting.png)

*Left: one deep tree chases the noise. Middle: an average of many such trees is calmer, since the accidental steps cancel. Right: boosting builds the curve from small trees, each correcting what the sum before it left over; this one stops early and is still a little too flat at the peak and in the valley, which is remaining bias.*

```
  round 1          round 2                 round 3               the sum
  
  + + | - -        misclassified points    again reweighted      + + | - - | + +
      |      + +   have grown heavy        ...                       |     |
  one weak rule    the next rule must      the third rule        together: a border
                   care about them                               no single rule can draw
```

### Step 3 — Full development

#### The common frame: forward stagewise additive modeling

We want an additive model

$$
f(\mathbf x)=\sum_{m=1}^{M}\beta_m\,\phi(\mathbf x;\boldsymbol\gamma_m)
$$

where each $\phi$ is a weak learner, for example a small tree with parameters $\boldsymbol\gamma_m$ (its splits and leaf values). To minimize $\sum_nL(y_n,f(\mathbf x_n))$ over *all* the trees together is hopeless. So be greedy: at round $m$ keep everything built so far, and add the one term that helps most.

$$
\boxed{\;(\beta_m,\boldsymbol\gamma_m)=\arg\min_{\beta,\boldsymbol\gamma}\sum_{n=1}^{N}L\big(y_n,\;f_{m-1}(\mathbf x_n)+\beta\,\phi(\mathbf x_n;\boldsymbol\gamma)\big),\qquad f_m=f_{m-1}+\beta_m\phi(\cdot\,;\boldsymbol\gamma_m)\;}
$$

*Forward*: we only add. *Stagewise*: we never return to adjust the old coefficients. Now choose a loss, and an algorithm falls out.

| Loss | $L(y,f)$ | Population minimizer $f^\ast(\mathbf x)$ | Algorithm |
|---|---|---|---|
| Squared error | $\frac12(y-f)^2$ | $\mathbb E[y\mid\mathbf x]$ | $L_2$Boosting |
| Absolute error | $\lvert y-f\rvert$ | $\operatorname{median}(y\mid\mathbf x)$ | gradient boosting |
| Exponential | $e^{-\tilde yf}$ | $\frac12\ln\frac{\pi(\mathbf x)}{1-\pi(\mathbf x)}$ | **AdaBoost** |
| Log loss | $\ln(1+e^{-2\tilde yf})$ | $\frac12\ln\frac{\pi(\mathbf x)}{1-\pi(\mathbf x)}$ | LogitBoost |

Here $\tilde y\in\{-1,+1\}$ and $\pi(\mathbf x)=p(\tilde y=1\mid\mathbf x)$.

#### $L_2$Boosting: fit the residuals

With squared error the loss of round $m$ is

$$
\tfrac12\big(y_n-f_{m-1}(\mathbf x_n)-\beta\phi(\mathbf x_n)\big)^2=\tfrac12\big(r_n^{(m)}-\beta\phi(\mathbf x_n)\big)^2,\qquad r_n^{(m)}=y_n-f_{m-1}(\mathbf x_n)
$$

So: *fit the next learner to the current residuals*. That is the whole algorithm.

Take our six points from P4.1, $y=(1.0,1.4,1.2,3.0,3.4,2.0)$. Start with the mean, $f_0=2$, and sum of squares $4.96$.

| Round | Residuals before the round | Stump fitted to them | Sum of squares after |
|---|---|---|---|
| 1 | $-1.0,-0.6,-0.8,1.0,1.4,0.0$ | split $3.5$: $-0.8\mid+0.8$ | $1.120$ |
| 2 | $-0.2,\,0.2,\,0.0,\,0.2,\,0.6,-0.8$ | split $5.5$: $+0.16\mid-0.80$ | $0.352$ |
| 3 | … | … | $0.196$ |

#### AdaBoost, derived

Now the exit-test derivation. Use exponential loss, labels $\tilde y_n=\pm1$ and weak classifiers with $\phi(\mathbf x)\in\{-1,+1\}$.

> [!MATH]
> **Step 1. The past becomes a weight.** The loss of round $m$ is
>
> $$L_m=\sum_{n=1}^N\exp\big[-\tilde y_n\big(f_{m-1}(\mathbf x_n)+\beta\phi(\mathbf x_n)\big)\big]=\sum_{n=1}^N w_n^{(m)}\,e^{-\beta\tilde y_n\phi(\mathbf x_n)},\qquad w_n^{(m)}=e^{-\tilde y_nf_{m-1}(\mathbf x_n)}$$
>
> The weights depend neither on $\beta$ nor on $\phi$: for this round they are constants. *A point that the ensemble so far gets badly wrong has a large weight.* Nobody designed this; it is the algebra of the exponential.
>
> **Step 2. Split right from wrong.** The product $\tilde y_n\phi(\mathbf x_n)$ is $+1$ if the classifier is right, $-1$ if it is wrong:
>
> $$L_m=e^{-\beta}\sum_{\text{right}}w_n^{(m)}+e^{\beta}\sum_{\text{wrong}}w_n^{(m)}=(e^{\beta}-e^{-\beta})\sum_{n}w_n^{(m)}\,\mathbb I\big(\phi(\mathbf x_n)\ne\tilde y_n\big)+e^{-\beta}\sum_nw_n^{(m)}$$
>
> **Step 3. The best classifier.** For any $\beta>0$ the factor $e^\beta-e^{-\beta}$ is positive, and the last term does not involve $\phi$. So $\phi_m$ is the classifier that minimizes the **weighted error**
>
> $$\epsilon_m=\frac{\sum_nw_n^{(m)}\,\mathbb I(\phi_m(\mathbf x_n)\ne\tilde y_n)}{\sum_nw_n^{(m)}}$$
>
> **Step 4. The best coefficient.** Divide $L_m$ by $\sum_nw_n^{(m)}$: we minimize $e^{-\beta}(1-\epsilon_m)+e^{\beta}\epsilon_m$. Setting the derivative to zero, $-e^{-\beta}(1-\epsilon_m)+e^\beta\epsilon_m=0$, so $e^{2\beta}=\frac{1-\epsilon_m}{\epsilon_m}$ and
>
> $$\boxed{\;\beta_m=\frac12\ln\frac{1-\epsilon_m}{\epsilon_m}\;}$$
>
> The second derivative is positive, so this is a minimum.
>
> **Step 5. The next weights.** By their definition,
>
> $$w_n^{(m+1)}=w_n^{(m)}e^{-\beta_m\tilde y_n\phi_m(\mathbf x_n)}=w_n^{(m)}\,e^{2\beta_m\mathbb I(\phi_m(\mathbf x_n)\ne\tilde y_n)}\,e^{-\beta_m}$$
>
> where we used $-\tilde y\phi=2\,\mathbb I(\phi\ne\tilde y)-1$. The factor $e^{-\beta_m}$ is the same for all points and disappears in the normalization.

So with $\alpha_m=2\beta_m=\ln\frac{1-\epsilon_m}{\epsilon_m}$ the update reads: *multiply the weight of every mistake by $e^{\alpha_m}=\frac{1-\epsilon_m}{\epsilon_m}$, and leave the others alone.*

> [!TEACHER NOTE]
> **The factor 2, settled.** Bishop writes the ensemble as $f_m=\frac12\sum_l\alpha_ly_l(\mathbf x)$ and gets $\alpha_m=\ln\frac{1-\epsilon_m}{\epsilon_m}$. Murphy writes $f_m=\sum_l\beta_l\phi_l$ and gets $\beta_m=\frac12\ln\frac{1-\epsilon_m}{\epsilon_m}$; the weights are then multiplied by $e^{2\beta_m}$. It is the same algorithm. The final classifier is $\operatorname{sign}\big(\sum_m\alpha_m\phi_m\big)=\operatorname{sign}\big(\sum_m\beta_m\phi_m\big)$, and a factor of 2 does not change a sign. It matters only when you convert the score into a probability: with the $\beta$ convention, $\pi=\sigma(2f)$.

What does the vote weight say?

| $\epsilon_m$ | $\beta_m$ | Meaning |
|---|---|---|
| $\to0$ | $\to\infty$ | a perfect classifier decides alone |
| $0.2$ | $0.69$ | listen carefully |
| $0.4$ | $0.20$ | a weak voice |
| $0.5$ | $0$ | a coin: no voice |
| $>0.5$ | negative | reliably wrong, so do the opposite |

**AdaBoost.M1:**

```
w_n = 1/N for all n
for m = 1..M:
    fit phi_m to the training data with weights w
    eps   = weighted error of phi_m             (stop if eps >= 1/2 or eps == 0)
    alpha = ln((1 - eps)/eps)
    w_n   = w_n * exp(alpha)  for every misclassified n;  then normalize
predict sign( sum_m alpha_m * phi_m(x) )
```

#### A complete trace

Take six points $x=1,\dots,6$ with labels $+,+,-,-,+,+$. No stump can classify them all, since we need two borders.

| | Round 1 | Round 2 | Round 3 |
|---|---|---|---|
| Weights at the start | all $\frac16$ | $\frac18,\frac18,\frac14,\frac14,\frac18,\frac18$ | $\frac1{12},\frac1{12},\frac16,\frac16,\frac14,\frac14$ |
| Classifier | always $+$ | $+$ if $x<2.5$ | $+$ if $x>4.5$ |
| Mistakes | 3, 4 | 5, 6 | 1, 2 |
| $\epsilon_m$ | $\frac13$ | $\frac14$ | $\frac16$ |
| $\beta_m$ | $\frac12\ln2=0.347$ | $\frac12\ln3=0.549$ | $\frac12\ln5=0.805$ |
| $\alpha_m$ | $0.693$ | $1.099$ | $1.609$ |

*Check the weights of round 2.* The mistakes 3 and 4 are multiplied by $e^{\alpha_1}=2$. So the weights are $\frac16(1,1,2,2,1,1)$, with sum $\frac86$; after normalization, $\frac18$ and $\frac14$. The mistakes now carry exactly *half* of the total weight. This is always so: **after reweighting, the previous classifier has weighted error exactly $\frac12$.** It is worth nothing on the new problem, and therefore the next one must be different.

The final score:

| $x$ | $f_3(x)$ | Sign |
|---|---|---|
| 1, 2 | $0.347+0.549-0.805=+0.091$ | $+$ |
| 3, 4 | $0.347-0.549-0.805=-1.007$ | $-$ |
| 5, 6 | $0.347-0.549+0.805=+0.602$ | $+$ |

All six are right after three rounds. The training error went $\frac13,\frac13,0$. In round 2 it did not move at all, while the exponential loss fell steadily: $0.943,\,0.816,\,0.609$. **Watch the loss, not the error.**

#### How fast does the training error fall?

> [!MATH]
> At the optimal $\beta_m$, round $m$ multiplies the average loss by
>
> $$Z_m=e^{-\beta_m}(1-\epsilon_m)+e^{\beta_m}\epsilon_m=2\sqrt{\epsilon_m(1-\epsilon_m)}$$
>
> The loss starts at $1$ (since $f_0=0$). And $\mathbb I(\operatorname{sign}f\ne\tilde y)\le e^{-\tilde yf}$. So with the *edge* $\gamma_m=\frac12-\epsilon_m$,
>
> $$\text{training error}\;\le\;\prod_{m=1}^MZ_m=\prod_m\sqrt{1-4\gamma_m^2}\;\le\;\exp\Big(-2\sum_m\gamma_m^2\Big)$$
>
> using $1-u\le e^{-u}$. If every weak learner has an edge of at least $\gamma$, the training error falls **exponentially**. In our trace, $0.943\cdot0.866\cdot0.745=0.609$, exactly the loss above.

This is the answer to Kearns and Valiant, at least on the training set. With an edge of $\gamma=0.1$ (60% correct), the bound guarantees a training error below one in a thousand after 346 rounds. The assumption hides the difficulty: the weak learner must keep its edge on *every reweighted* problem, and those become harder and harder.

#### What is exponential loss estimating?

Minimize the expected loss at a point $\mathbf x$, where $\pi=p(\tilde y=1\mid\mathbf x)$: $\;\pi e^{-f}+(1-\pi)e^{f}$. The derivative $-\pi e^{-f}+(1-\pi)e^f=0$ gives

$$
f^\ast(\mathbf x)=\frac12\ln\frac{\pi(\mathbf x)}{1-\pi(\mathbf x)}
$$

So AdaBoost approximates half of the log-odds, the same target as logistic regression. That explains why taking the sign is sensible. But the exponential has two weaknesses:

- **It is not robust.** The loss of a point with margin $\tilde yf=-3$ is $e^3=20$, and at $-6$ it is $403$. A mislabelled example is precisely a point that insists on being wrong. AdaBoost gives it more and more weight, until a large part of the ensemble is occupied with a typing error.
- **It is not the negative logarithm of any probability model of a binary $\tilde y$**, so there is no likelihood, and no natural extension to more classes.

#### LogitBoost: the same frame with a better loss

Replace the exponential by the log loss $\ln(1+e^{-2\tilde yf})$. It has the *same* population minimizer, but for badly wrong points it grows only linearly: an outlier gets a loud voice and not a dictatorship. (The factor 2 belongs there. Murphy's Table 16.1 omits it, which contradicts his own $\pi=\sigma(2f)$.)

There is no closed solution, so take a Newton step, exactly as in IRLS (P2.6). With $y_n\in\{0,1\}$ and $\pi_n=\sigma(2f_{m-1}(\mathbf x_n))$:

$$
z_n=\frac{y_n-\pi_n}{\pi_n(1-\pi_n)},\qquad w_n=\pi_n(1-\pi_n)
$$

Fit $\phi_m$ to the *working response* $z_n$ by weighted least squares with weights $w_n$, and update $f_m=f_{m-1}+\frac12\phi_m$.

*Where does the half come from?* The derivatives of the loss with respect to $f$ are $-2(y-\pi)$ and $4\pi(1-\pi)$. The Newton step is their negative ratio, $\frac{2(y-\pi)}{4\pi(1-\pi)}=\frac12z$.

#### Gradient boosting: one algorithm for every loss

AdaBoost, $L_2$Boost and LogitBoost each needed their own derivation. Friedman's insight removes this work.

Look at the predictions on the training set as a vector of $N$ numbers, $\mathbf f=(f(\mathbf x_1),\dots,f(\mathbf x_N))$. The loss is a function of this vector. How do you minimize a function of a vector? Take steps along the negative gradient:

$$
r_n^{(m)}=-\left[\frac{\partial L(y_n,f)}{\partial f}\right]_{f=f_{m-1}(\mathbf x_n)}
$$

The numbers $r_n$ are called **pseudo-residuals**. But a pure gradient step changes only the $N$ training predictions and says nothing about a new $\mathbf x$. So **fit a weak learner to the negative gradient**. The learner turns $N$ numbers into a *function* that generalizes them. This is gradient descent *in the space of functions*.

```
GRADIENT TREE BOOSTING (MART)
1.  f_0 = the best constant
2.  for m = 1..M:
        a. r_n = - dL(y_n, f)/df   at f = f_{m-1}(x_n)
        b. fit a regression tree with J leaves to the pairs (x_n, r_n)
           -> regions R_1 .. R_J
        c. in every leaf choose the best constant for the TRUE loss:
           gamma_j = argmin_g  sum_{x_n in R_j} L(y_n, f_{m-1}(x_n) + g)
        d. f_m(x) = f_{m-1}(x) + nu * sum_j gamma_j * I(x in R_j)
```

| Loss | Pseudo-residual | Best leaf constant $\gamma_j$ |
|---|---|---|
| $\frac12(y-f)^2$ | $y-f$ | mean of the residuals |
| $\lvert y-f\rvert$ | $\operatorname{sign}(y-f)$ | median of $y-f$ |
| log loss, $f$ = log-odds | $y-p$, where $p=\sigma(f)$ | $\approx\frac{\sum_n(y_n-p_n)}{\sum_np_n(1-p_n)}$, one Newton step |
| Poisson, $f$ = log-rate | $y-e^f$ | $\ln\frac{\sum_ny_n}{\sum_ne^{f_n}}$ |

(For the log loss we use here the more common convention that $f$ is the *whole* log-odds.) Step (c) matters: the gradient only decides *where* the regions are, and then the true loss decides *how far* to go in each.

*One round of logistic boosting.* Let $x=1,\dots,6$ and $y=0,0,1,0,1,1$, so $f_0=0$ and $p=0.5$. The pseudo-residuals are $-0.5,-0.5,0.5,-0.5,0.5,0.5$. The best stump splits at $2.5$ (tied with $4.5$). Left: $\gamma=\frac{-1}{2\cdot0.25}=-2$. Right: $\gamma=\frac{+1}{4\cdot0.25}=+1$. The mean log loss falls from $0.693$ to $0.418$. A second round chooses $4.5$, and brings it to $0.276$.

The name MART stands for *multiple additive regression trees*.

#### Regularization: how not to overfit

A forest cannot be harmed by more trees. A boosted ensemble can, because each new tree fits what remains, and at the end only noise remains. There are four brakes.

| Brake | How | Typical range |
|---|---|---|
| **Shrinkage** | $f_m=f_{m-1}+\nu\beta_m\phi_m$ with $0<\nu\le1$ | $\nu=0.01$ to $0.1$ |
| **Early stopping** | choose $M$ on a validation set | hundreds or thousands |
| **Small trees** | $J$ leaves | $J\approx4$ to $8$ classically, more on big data |
| **Subsampling** | each tree sees a random part of the rows (*stochastic* gradient boosting) and of the columns | $0.5$ to $0.8$ |

*Why does shrinkage help?* With $\nu=1$ each tree takes everything it can, including noise. With small $\nu$ many trees must agree before a feature gets a large effect. The path through model space becomes smoother, and in fact resembles the lasso path of P2.11: boosting with very small steps is close to $\ell_1$ regularization over the set of all possible weak learners.

On Friedman's problem (200 points; mean squared distance to the true function; averages over 10 to 20 repetitions):

| Model | Error |
|---|---|
| one deep tree | $11.4$ |
| bagged trees | $4.7$ |
| boosting, $\nu=1$, 20 trees | $9.3$ |
| boosting, $\nu=0.1$, 50 trees | $3.2$ |
| boosting, $\nu=0.1$, 300 trees | $2.5$ |
| boosting, $\nu=0.1$, 2000 trees | $2.6$ |
| **the same, 300 trees, half of the rows for each tree** | $\mathbf{2.2}$ |
| boosted *stumps*, 500 trees | $2.9$ |

*What does tree size mean?* A tree with $J$ leaves can express interactions among at most $J-1$ features. Stumps ($J=2$) give a sum of functions of *one* feature each, an additive model, which leads directly to P4.7. Here the truth contains one interaction, $x_1x_2$, and that is why stumps fall a little short.

#### Modern gradient-boosted trees

XGBoost, LightGBM and CatBoost keep the frame and change the details. The central change: put the regularizer *into* the choice of the tree, and use second derivatives. For a new tree with leaf values $w_j$, with $g_n$ and $h_n$ the first and second derivatives of the loss at the current prediction:

$$
\mathcal L\approx\sum_{n}\Big[g_n\,w_{j(n)}+\tfrac12h_n\,w_{j(n)}^2\Big]+\gamma\lvert T\rvert+\tfrac12\lambda\sum_jw_j^2
$$

> [!MATH]
> Collect the terms by leaves, with $G_j=\sum_{n\in j}g_n$ and $H_j=\sum_{n\in j}h_n$. Each leaf is a separate parabola, $G_jw_j+\frac12(H_j+\lambda)w_j^2$, with minimum
>
> $$w_j^\ast=-\frac{G_j}{H_j+\lambda},\qquad\text{value}\;-\frac12\frac{G_j^2}{H_j+\lambda}$$
>
> So the gain of splitting a leaf into $L$ and $R$ is
>
> $$\operatorname{Gain}=\frac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma$$
>
> Compare P4.1. $\gamma$ is the price of a leaf from cost-complexity pruning, $\lambda$ is ridge shrinkage (P2.2) of the leaf values, and for squared error with $\lambda=\gamma=0$ this is half of the CART reduction in the sum of squares.

*Our logistic example, $\lambda=1$, $\gamma=0$, split at $2.5$.* We have $g=p-y$ and $h=0.25$. Left: $G=1,\,H=0.5$, so $w=-\frac{1}{1.5}=-0.667$. Right: $G=-1,\,H=1$, so $w=+0.5$. The gain is $\frac12[\frac1{1.5}+\frac12-0]=0.583$. The leaf values without $\lambda$ were $-2$ and $+1$: small leaves are shrunk most.

The rest is engineering, but good engineering: histogram binning of the features (fast split search), a learned default direction for missing values, column subsampling as in random forests, leaf-wise growth, and careful encodings for categorical features.

#### Why does boosting generalize?

Two explanations, neither complete. First, the $\ell_1$ picture above: slow boosting with early stopping is a regularized fit in a huge feature space. Second, the **margin**: even after the training error is zero, further rounds continue to increase $\tilde yf$ on the training points, so the classification becomes more confident, as in a support vector machine (Part 3). Because of this effect, the test error sometimes keeps falling after the training error has reached zero, which once surprised everybody. It is not a law. With noisy labels, boosting does overfit.

### Step 4 — Algorithmic recipe

```python
import numpy as np
from sklearn.tree import DecisionTreeRegressor

# --- AdaBoost with stumps in one dimension: reproduces the trace ---
x = np.arange(1, 7); y = np.array([1, 1, -1, -1, 1, 1])
stumps = [(t, s) for t in np.arange(0.5, 6) for s in (1, -1)]  # s if x < t, else -s
h = lambda x, t, s: np.where(x < t, s, -s)
w, f, eps_all, loss = np.full(6, 1/6), np.zeros(6), [], []
for m in range(3):
    errs = [w[h(x, t, s) != y].sum() for t, s in stumps]
    k = int(np.argmin(np.round(errs, 12)))
    eps, pred = errs[k], h(x, *stumps[k])
    beta = 0.5 * np.log((1 - eps) / eps)
    f += beta * pred
    w = w * np.exp(-beta * y * pred); w /= w.sum()
    eps_all.append(eps); loss.append(np.exp(-y * f).mean())
assert np.allclose(eps_all, [1/3, 1/4, 1/6])
assert np.allclose(loss, [0.9428, 0.8165, 0.6086], atol=1e-4)
assert np.isclose(loss[-1], np.prod([2*np.sqrt(e*(1-e)) for e in eps_all]))
assert (np.sign(f) == y).all()

# --- Gradient boosting for any loss, given its negative gradient and leaf rule ---
def boost(X, y, f0, neg_grad, leaf, M=300, nu=0.1, J=6, sub=0.5, seed=0):
    rng, f, trees = np.random.default_rng(seed), np.full(len(y), f0), []
    for _ in range(M):
        idx = rng.choice(len(y), int(sub * len(y)), replace=False)
        r = neg_grad(y, f)
        t = DecisionTreeRegressor(max_leaf_nodes=J).fit(X[idx], r[idx])
        where = t.apply(X)
        gam = {j: leaf(y[i], f[i]) for j in np.unique(where[idx])
               for i in [idx[where[idx] == j]]}
        f = f + nu * np.array([gam[j] for j in where])
        trees.append((t, gam))
    def predict(Xn):
        return f0 + nu * sum(np.array([g[j] for j in t.apply(Xn)]) for t, g in trees)
    return predict

sig = lambda a: 1 / (1 + np.exp(-a))
rng = np.random.default_rng(0)
X = rng.random((2400, 5))
p = sig(8 * (X[:, 0] - .5) + 12 * (X[:, 1] - .5) * (X[:, 2] - .5))
Y = (rng.random(2400) < p).astype(float)
grad = lambda y, f: y - sig(f)
newton = lambda y, f: (y - sig(f)).sum() / ((sig(f) * (1 - sig(f))).sum() + 1e-9)
model = boost(X[:400], Y[:400], 0.0, grad, newton, M=60)
acc = ((model(X[400:]) > 0) == Y[400:]).mean()
ideal = np.maximum(p, 1 - p)[400:].mean()
print("test accuracy %.3f, ideal classifier %.3f" % (acc, ideal))
assert acc > 0.72
```

**A sensible tuning order for tables.** Fix $\nu=0.05$ to $0.1$ and let early stopping choose $M$. Tune tree size. Then subsampling of rows and columns, then $\lambda$ and the minimum leaf weight. At the end, halve $\nu$ and double $M$.

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Bishop | §14.3 | **the cleanest AdaBoost derivation** ($\alpha$ convention), and a critical view of the exponential loss |
| Murphy | §16.4 | **the full family**: stagewise modeling, $L_2$Boost, LogitBoost, gradient boosting, sparse boosting, MART |
| Goodfellow | §7.11 | one remark: boosting builds an ensemble with *higher* capacity than its members |
| Mitchell | — | predates practical boosting; weighted majority (P1.12) is its relative |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Noisy labels with exponential loss.** Prefer the log loss, or a robust regression loss.
> - **"More trees are always safe."** True for forests, false for boosting. Always use early stopping.
> - **Raw scores as probabilities.** Boosted classifiers often need calibration (Platt scaling or isotonic regression). A good ROC curve proves good *ranking*, and says nothing about calibration.
> - **Boosting strong learners.** If the first deep tree fits the training data perfectly, all residuals are zero and nothing is left to boost.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. A weak classifier has weighted error $0.2$. Give $\beta$, $\alpha$ and the factor for the weights of its mistakes.
> 2. Why does the previous classifier have error $\frac12$ under the new weights?
> 3. Which part of "bias or variance" does each of the two ensembles attack, and what follows for the size of the trees?
>
> **Answers.** (1) $\beta=\frac12\ln4=0.693$, $\alpha=1.386$, factor $4$. (2) The mistakes had total weight $\epsilon$ and are multiplied by $\frac{1-\epsilon}\epsilon$, which gives $1-\epsilon$, equal to the weight of the correct ones. (3) Bagging attacks variance, so it uses deep trees with low bias. Boosting attacks mainly bias, so it uses small trees with low variance.

---

## P4.7 — GAMs & MARS

### Step 1 — Intuition

A linear model says: *each extra year of age adds the same amount.* That is easy to explain and often false. A forest says: *it depends on everything.* That is often true and hard to explain.

Between the two stands a reasonable compromise: *each feature has its own curve, and the curves are added.* You can plot every curve, show it to a doctor and ask "does this look right?". This is the **generalized additive model**, or GAM.

### Step 2 — Visual mental model

```
  linear                additive (GAM)              MARS

  f = b1 x1 + b2 x2     f = f1(x1) + f2(x2)         f = sums, PRODUCTS of hinges

    /      \             __         \      /          \                  /
   /    +   \           /    \   +    \__/              \______    ______/
  /          \         /      \                         (t - x)+  (x - t)+

  straight, additive    curved, additive            curved, finds interactions
```

### Step 3 — Full development

#### The additive model

$$
f(\mathbf x)=\alpha+\sum_{j=1}^{D}f_j(x_j)
$$

Each $f_j$ is a smooth function of one variable, for example a spline or a kernel smoother. For classes and counts, put a link function around it, as in P2.8: $p(y=1\mid\mathbf x)=\sigma\big(\alpha+\sum_jf_j(x_j)\big)$. A straight line for every $f_j$ gives back the GLM.

To fit it for regression, penalize roughness:

$$
J(\alpha,f_1,\dots,f_D)=\sum_{n=1}^N\Big(y_n-\alpha-\sum_{j}f_j(x_{nj})\Big)^2+\sum_{j}\lambda_j\int f_j''(t)^2\,dt
$$

One detail first. If we add 3 to $f_1$ and subtract 3 from $f_2$, nothing changes. So the model is not identifiable until we demand $\sum_nf_j(x_{nj})=0$ for every $j$. Then $\hat\alpha=\bar y$.

> [!INTUITION]
> **Why additivity defeats the curse of dimensionality.** To learn an arbitrary function of $D$ variables, one needs data in every corner of a $D$-dimensional cube. To learn $D$ curves, one needs data along $D$ *lines*. The price is the assumption that there are no interactions.

#### Backfitting

Suppose we knew all the curves except $f_1$. Then finding $f_1$ is an ordinary one-dimensional smoothing problem: smooth the *partial residuals* against $x_1$. We do not know the others, but we can go around in a circle:

$$
\hat f_j\leftarrow\operatorname{Smoother}\Big(\big\{x_{nj},\;y_n-\hat\alpha-\sum_{k\ne j}\hat f_k(x_{nk})\big\}_{n=1}^N\Big),\qquad \hat f_j\leftarrow\hat f_j-\frac1N\sum_n\hat f_j(x_{nj})
$$

Repeat for $j=1,\dots,D,1,2,\dots$ until nothing changes. This is **backfitting**, a coordinate descent in which each coordinate is a whole function (compare the lasso's coordinate descent, P2.11). For the penalized criterion with smoothing splines the problem is convex, and backfitting converges.

*By hand, with straight lines as smoothers.* Let $\mathbf x_1=(-1,-1,1,1)$, $\mathbf x_2=(-1,0,0,1)$ and $\mathbf y=5+2\mathbf x_1+\mathbf x_2=(2,3,7,8)$. Start at $b_1=b_2=0$ with $\hat\alpha=5$.

| Sweep | $b_1$ | $b_2$ | Error of $b_1$ |
|---|---|---|---|
| 1 | $2.5$ | $0.5$ | $0.5$ |
| 2 | $2.25$ | $0.75$ | $0.25$ |
| 3 | $2.125$ | $0.875$ | $0.125$ |
| $\infty$ | $2$ | $1$ | $0$ |

Look at the first sweep. $x_1$ goes first and takes more than its share ($2.5$ in place of $2$), because it is correlated with $x_2$. Each sweep reduces the error by the factor $\rho^2$, the squared correlation, here $\frac12$. *Uncorrelated features converge in one sweep; highly correlated ones crawl.* And if two features carry the same information (*concurvity*), the division between their curves is arbitrary, exactly as with collinear columns in P2.2.

For **classification**, wrap backfitting inside IRLS: compute the working response and the weights from P2.6, then backfit the working response with weighted smoothers. (This is called *local scoring*.) The cost is about $O(NDT)$ for $T$ sweeps with a linear-time smoother. When $D$ is large, a group-lasso penalty can remove whole functions; this is *sparse additive modeling* (SpAM).

If an interaction is suspected, add it by name: $f=\alpha+\sum_jf_j(x_j)+\sum_{(j,k)}f_{jk}(x_j,x_k)$. But there are $\frac{D(D-1)}{2}$ possible pairs. Which ones? The next method searches for them.

#### MARS: hinges, and products of hinges

*Multivariate adaptive regression splines* (Friedman) use the simplest bent function, a **hinge**, in mirrored pairs with a knot at a data value $t$:

$$
\mathcal C=\big\{(x_j-t)_+,\;(t-x_j)_+\;:\;t\in\{x_{1j},\dots,x_{Nj}\},\;j=1,\dots,D\big\},\qquad(u)_+=\max(u,0)
$$

The model is $f(\mathbf x)=\beta_0+\sum_m\beta_mh_m(\mathbf x)$, where each $h_m$ is one hinge or a *product* of hinges.

**Forward pass.** Start with $\mathcal M=\{1\}$. In each round, try every product of a basis function $h_\ell\in\mathcal M$ with every mirrored pair from $\mathcal C$, and add the two new functions

$$
h_\ell(\mathbf x)\,(x_j-t)_+\qquad\text{and}\qquad h_\ell(\mathbf x)\,(t-x_j)_+
$$

that reduce the squared error most, refitting all the coefficients by least squares. Each variable may appear at most once in a product.

**Backward pass.** The forward pass overfits on purpose. Now delete, again and again, the function whose removal increases the error least, and choose the size by *generalized cross-validation*, $\frac{\text{RSS}/N}{(1-C/N)^2}$, where the effective number of parameters $C$ includes a charge for having *searched* for the knots.

Because a product can only be built upon an existing factor, an interaction enters only after its parent has proved useful. And a product of hinges is zero outside its corner, so an interaction there does not disturb the rest of the space.

*Example* (after Murphy's Eq. 16.24):

$$
f(\mathbf x)=2-2(x_1-5)_++3(5-x_1)_+-(x_2-10)_+(5-x_1)_+-1.2\,(10-x_2)_+(5-x_1)_+
$$

| $\mathbf x$ | Terms | $f$ |
|---|---|---|
| $(3,12)$ | $2+3\cdot2-2\cdot2$ | $4$ |
| $(3,8)$ | $2+3\cdot2-1.2\cdot2\cdot2$ | $3.2$ |
| $(7,12)$ and $(7,1)$ | $2-2\cdot2$ | $-2$ both times |

For $x_1>5$ the feature $x_2$ has *no* effect; for $x_1<5$ it bends the surface at $10$. An interaction, written so that you can read it.

> [!MATH]
> **MARS and CART are cousins.** Change two things in MARS. Replace the hinges by steps, $\mathbb I(x_j>t)$ and $\mathbb I(x_j\le t)$. And when a function $h_\ell$ has been multiplied, *remove* it from $\mathcal M$. Then every basis function is a product of indicators along a path: it is a leaf of a tree, and each function can be split only once. The forward pass of MARS has become the growing of CART. What CART pays for its tree picture is discontinuity, and trouble with simple additive structure, since a parent cannot be split twice.

| | Linear | GAM | MARS | Boosted stumps | Boosted or bagged trees |
|---|---|---|---|---|---|
| Curved effects | no | yes | yes | yes | yes |
| Interactions | by hand | by hand | searched | none | automatic |
| Output | smooth | smooth | continuous, with kinks | steps | steps |
| Readable | yes | **yes, by plots** | mostly | yes, by plots | no |

### Step 4 — Algorithmic recipe

```python
import numpy as np

def smoother(x, r, width=0.08):
    """A Gaussian kernel smoother (local average) of r against x."""
    K = np.exp(-0.5 * ((x[:, None] - x[None, :]) / width) ** 2)
    return K @ r / K.sum(1)

def backfit(X, y, sweeps=20):
    alpha, F = y.mean(), np.zeros_like(X)
    for _ in range(sweeps):
        for j in range(X.shape[1]):
            partial = y - alpha - F.sum(1) + F[:, j]
            F[:, j] = smoother(X[:, j], partial)
            F[:, j] -= F[:, j].mean()                       # identifiability
    return alpha, F

rng = np.random.default_rng(0)
X = rng.random((400, 3))
truth = np.c_[np.sin(2*np.pi*X[:, 0]), 4*(X[:, 1]-.5)**2, 0*X[:, 2]]
y = 1 + truth.sum(1) + 0.2 * rng.standard_normal(400)
alpha, F = backfit(X, y)
for j in range(3):
    print("curve", j, "RMS error %.3f" % np.std(F[:, j] - truth[:, j]))
    assert np.std(F[:, j] - truth[:, j]) < 0.15

# The hand example: linear smoothers, error halves every sweep
x1, x2, t = np.array([-1,-1,1,1.]), np.array([-1,0,0,1.]), np.array([2,3,7,8.])
b1 = b2 = 0.0
for _ in range(3):
    b1 = x1 @ (t - 5 - b2*x2) / (x1 @ x1);  b2 = x2 @ (t - 5 - b1*x1) / (x2 @ x2)
assert (b1, b2) == (2.125, 0.875)

# The MARS example
hinge = lambda u: max(u, 0.0)
f = lambda a, b: (2 - 2*hinge(a-5) + 3*hinge(5-a)
                  - hinge(b-10)*hinge(5-a) - 1.2*hinge(10-b)*hinge(5-a))
assert np.allclose([f(3,12), f(3,8), f(7,12), f(7,1)], [4, 3.2, -2, -2])
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Murphy | §16.3 | **the only treatment**: backfitting, SpAM, MARS and its relation to CART |
| Bishop | Ch. 3, Ch. 6 | fixed basis functions and kernels, the non-adaptive relatives (Parts 2 and 3) |
| Goodfellow | §6.3 | the rectifier $\max(0,z)$: MARS with learned *directions* instead of single coordinates is one step from a ReLU network (Part 7) |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Interpreting one curve alone.** $f_j$ is the effect of $x_j$ *with the other features held fixed*, under the assumption of additivity. With correlated features, the division between curves is unstable.
> - **Forgetting to center** the functions: the sum is right and the curves drift.
> - **Quoting ordinary standard errors after MARS.** The knots were searched for; the usual formulas ignore this.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. Can a GAM represent $x_1x_2$? Can it represent $\ln(x_1x_2)$ for positive inputs?
> 2. Which ensemble from P4.6 is an additive model in the sense of a GAM?
>
> **Answers.** (1) Not $x_1x_2$; but $\ln(x_1x_2)=\ln x_1+\ln x_2$ is additive. So with a logarithmic link, even the product becomes possible. (2) Boosted stumps: collect all the stumps that use feature $j$, and their sum is $f_j$.

---

## P4.8 — Empirical Comparison & Interpretation

### Step 1 — Intuition

The No Free Lunch theorem (P1.2) says that, averaged over all possible worlds, no learner is better than another. Fortunately we do not live in an average of all possible worlds. On the tables that people really collect, some methods win again and again. This module reports what careful experiments found, and then answers the question that comes next: *it predicts well, but what has it learned?*

### Step 2 — Visual mental model

```
  WHICH FEATURES MATTER?          HOW DO THEY ACT?              FOR WHOM?

  x4 ████████████                 PDP: the average curve        ICE: one per person
  x1 ███████                         _____                          ____ /
  x2 ███████                       /                              /    X
  x5 ██                          _/                             _/   /  \____
  importance                     partial dependence             individual expectation
```

Three questions, in this order. The first answer is one number for each feature. The second is a curve. The third shows whether the curve is true for everybody.

### Step 3 — Full development

#### Low-dimensional tables

Caruana and Niculescu-Mizil (2006) compared ten classifiers on 11 data sets, each with 5000 training cases and between 9 and 200 features, using 8 different measures of quality. Then they used the bootstrap to ask how stable the ranking is. Murphy's Table 16.3 summarizes: the probability of being the *best* method was

| Boosted trees | Random forest | Bagged trees | All the others |
|---|---|---|---|
| $0.580$ | $0.390$ | $0.030$ | $\approx0$ |

After these three came support vector machines, neural networks, nearest neighbours, boosted stumps, single trees, logistic regression and naive Bayes, in roughly this order. (Poorly calibrated methods had been calibrated first.) Three observations:

- A *single* tree is near the bottom, and the *same* trees combined are at the top. All of the gain comes from combination.
- Boosted trees win over boosted *stumps*: interactions matter.
- The first two are close. A random forest almost without tuning is a serious competitor.

#### High-dimensional data with few examples

The feature-selection challenge at NIPS 2003 was the opposite case: 500 to 100 000 features, of which 30 to 96% were useless "probes", and for most problems only hundreds of examples. In the follow-up study, the average rank over five data sets (1 is best) was

| Method | Rank, screened features | Time (min) | Rank, ARD features | Time (min) |
|---|---|---|---|---|
| **Bayesian neural network** (HMC) | $\mathbf{1.5}$ | $384$ | $\mathbf{1.6}$ | $600$ |
| Random forest | $2.7$ | $1.9$ | $3.2$ | $11.2$ |
| Boosted trees | $3.4$ | $3.0$ | $4.0$ | $34.1$ |
| Bagged neural networks | $3.6$ | $3.5$ | $4.0$ | $6.4$ |
| Boosted neural networks | $3.8$ | $9.4$ | $2.2$ | $35.6$ |

The Bayesian network integrates over many plausible weights (Part 8), which is itself a kind of committee, and it won. The forest came second on the screened features with less than one hundredth of the computing time.

> [!KEY]
> **What to do on Monday.** Start with a regularized linear model: it is your baseline, and with many features and few examples it may be the end of the story. For a table with up to hundreds of features, train a random forest (robust, almost no tuning) and a boosted ensemble (usually a little better if tuned). For images, sound and text, where single features mean nothing, use the networks of Parts 7 to 10. And let your own validation data overrule this paragraph.

**How to compare two methods fairly.** Use the same folds for both and compare the *paired* differences (P1.11). Give the same tuning effort to both. Report the spread and not only the mean. If you try twenty methods, the best of them will look better than it is.

#### Importance: two different numbers under one name

**Impurity importance** (also "Gini importance" or MDI). For a feature, add the impurity reductions of all the splits that use it, weighted by the share of examples reaching the node; average over the trees. It is free, because it is computed during training.

**Permutation importance.** Take *held-out* (or out-of-bag) data. Shuffle the column $x_j$, which destroys its relation to everything else, and measure how much the error increases:

$$
\operatorname{VI}_j=\frac1B\sum_{b=1}^{B}\Big[\operatorname{Err}\big(f,\mathcal D^{\text{test}}\text{ with column }j\text{ shuffled}\big)-\operatorname{Err}\big(f,\mathcal D^{\text{test}}\big)\Big]
$$

*Where they agree.* On Friedman's function (500 points, a forest of 300 trees), both give the order $x_4$, then $x_1\approx x_2$, then the weaker $x_5$ and $x_3$. For the five noise features the permutation importance is $0$, while the impurity importance is $0.03$ each: noise is used in the depth of the trees, and gets credit for it.

*Where they disagree.* Let $y$ depend only on a *binary* feature, plus noise in the labels. Add a useless feature with five levels, and a useless continuous one:

| Feature | Impurity importance | Permutation importance |
|---|---|---|
| binary, the **only** useful one | $0.10$ | $\mathbf{0.049}$ |
| five levels, useless | $0.09$ | $0.003$ |
| continuous, useless | $\mathbf{0.82}$ | $0.001$ |

The impurity importance names a random number as the most important feature. The reason is the old problem of P4.1: a feature with many values offers many thresholds, deep trees use them to separate the noise in the *training* data, and each such split counts as a gain.

*Where both mislead.* Add to Friedman's data a near-copy of $x_4$. The permutation importance of $x_4$ falls from $0.51$ to $0.16$, and the copy gets $0.17$. Nothing about the world has changed; the forest simply uses the copy when the original is shuffled. **Correlated features share, and hide, their importance.** Permute them as a group, or remove one and refit.

A third measure, for example in Murphy's discussion of Bayesian trees, just counts how often a feature is used.

#### Partial dependence

How does the prediction depend on a feature $x_s$? Average over all the others:

$$
\hat f_{\text{PD}}(x_s)=\frac1N\sum_{n=1}^{N}f\big(x_s,\,\mathbf x_{n,-s}\big)
$$

In words: *set $x_s$ to this value for everybody, predict, average; then take the next value.* For an additive model, this returns the curve $f_s$ up to a constant. For Friedman's function it recovers the straight line of $x_4$, the parabola of $x_3$ and flat lines for the noise.

> [!PITFALL]
> **An average can hide everything.** Let $f=x_1x_2$, where $x_2$ is $+1$ for half of the people and $-1$ for the others. The partial dependence on $x_1$ is $\frac12x_1-\frac12x_1=0$: a flat line. "The feature has no effect." In truth, it has a strong effect on *everybody*, but in opposite directions.

**ICE plots** (individual conditional expectation) are the remedy: do not average. Draw the $N$ curves $x_s\mapsto f(x_s,\mathbf x_{n,-s})$. In the example you see two bundles of lines, with slopes $+1$ and $-1$. The PDP is the mean of the ICE curves. If the curves are parallel, there is no interaction with $x_s$ and the PDP tells the truth. If they cross, look for the feature that separates the bundles.

A second danger is **extrapolation**. "Set the height to 1.90 m for everybody" includes the two-year-olds. If $x_s$ is correlated with the others, the PDP asks the model about people who do not exist, and there a flexible model may answer anything. *Accumulated local effects*, which use only small local changes, are safer in this case.

> [!TEACHER NOTE]
> All of these tools describe **the model**, not the world. If the PDP of "number of doctor visits" rises with the risk of death, this does not mean that doctors kill. The model has learned an association. Causal questions need causal assumptions (Part 6 begins that conversation with graphical models).

### Step 4 — Algorithmic recipe

```python
import numpy as np
from sklearn.ensemble import RandomForestRegressor

rng = np.random.default_rng(0)
def make(n):
    # a pure interaction of columns 0 and 1; column 2 is noise
    X = np.c_[rng.uniform(-1, 1, n), rng.choice([-1., 1.], n), rng.uniform(-1, 1, n)]
    return X, 3 * X[:, 0] * X[:, 1] + 0.3 * rng.standard_normal(n)
Xtr, ytr = make(1500); Xte, yte = make(1000)
rf = RandomForestRegressor(100, min_samples_leaf=5, random_state=0).fit(Xtr, ytr)

def permutation_importance(model, X, y, repeats=5):
    base = np.mean((y - model.predict(X)) ** 2)
    out = []
    for j in range(X.shape[1]):
        inc = 0.0
        for _ in range(repeats):
            Z = X.copy(); Z[:, j] = rng.permutation(Z[:, j])
            inc += np.mean((y - model.predict(Z)) ** 2) - base
        out.append(inc / repeats)
    return np.array(out)

def ice(model, X, s, grid):
    curves = np.empty((len(X), len(grid)))
    for g, v in enumerate(grid):
        Z = X.copy(); Z[:, s] = v
        curves[:, g] = model.predict(Z)
    return curves                                            # PDP = curves.mean(0)

vi = permutation_importance(rf, Xte, yte)
grid = np.linspace(-.8, .8, 9)
C = ice(rf, Xte[:300], 0, grid)
slopes = np.polyfit(grid, C.T, 1)[0]
print("permutation importance", vi.round(2))
down, up = slopes[slopes < 0].mean(), slopes[slopes > 0].mean()
pdp = np.polyfit(grid, C.mean(0), 1)[0]
print("PDP slope %.2f, ICE slopes about %.1f and %.1f" % (pdp, down, up))
assert vi[0] > 1 and vi[1] > 1 and abs(vi[2]) < 0.1
assert up > 2 and down < -2 and abs(pdp) < 0.3
```

### Step 5 — Cross-book synthesis

| Source | Where | What it adds |
|---|---|---|
| Murphy | §16.7–16.8 | **the comparisons**, partial dependence, usage counts |
| Mitchell | Ch. 5 | how to compare learners honestly (our P1.11) |
| Goodfellow | §7.11 | do not compare an ensemble with a single model in a benchmark |
| Bishop | §14.4 | a warning that a readable tree may be an accident of the sample |

(Permutation importance goes back to Breiman's forests. ICE and accumulated local effects are younger than our books.)

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Using impurity importance to select features** with different numbers of levels. Use permutation on held-out data.
> - **Permutation importance on the training data.** It measures what the model has memorized.
> - **Reading importance as causation**, or as advice for an intervention.

**Check yourself.**

> [!CHECKPOINT]
>
> 1. A feature has high impurity importance and zero permutation importance on test data. Explain.
> 2. The PDP is flat, but the permutation importance is large. Explain.
>
> **Answers.** (1) It was used to fit noise in the training data, probably because it has many distinct values. (2) An interaction: its effects have opposite signs for different groups, and cancel in the average. Draw the ICE curves.

---

## Putting It All Together

### The six threads of Part 4

1. **Features by search.** Rooms of a tree, rules, hinges, boosted stumps: all are basis functions chosen by the data. The price is always the same: a non-convex problem, and greedy search.
2. **Greed needs a sensitive guide.** Entropy and Gini reward progress which the error rate cannot see. FOIL's gain counts bits. The exponential loss falls while the training error stands still. *Steer by a smooth measure, and judge by the one you care about.*
3. **Greed is blind to teamwork.** XOR in a tree, the bridge literal in FOIL, long schemas in a genetic algorithm: whenever two pieces are useful only *together*, greedy search passes by. The remedies are look-ahead, growing first and pruning later, or prior knowledge which proposes both at once (FOCL).
4. **Small pure groups are liars.** They mislead information gain (many-valued attributes), relative frequency (rules covering one example) and impurity importance. The cures are all of one kind: demand more evidence from small numbers.
5. **Knowledge can replace data.** One example is enough for EBL if the theory is right. If the theory is only approximately right, use it as a starting point, as a term in the objective, or as a proposal, and let the data overrule it.
6. **Combine, but know which disease you treat.** Averaging lowers variance and is limited by correlation. Adding corrections lowers bias and is limited by noise.

### Cross-Book Synthesis: who teaches what best

| Topic | Mitchell | Bishop | Murphy | Goodfellow et al. |
|---|---|---|---|---|
| Trees | **the whole of Ch. 3** | §14.4, pruning criterion | §16.2, impurity measures compared | §5.7.3, limits of axis-parallel cuts |
| Rules, FOIL, ILP | **Ch. 10** | — | — | — |
| Explanation-based and hybrid learning | **Ch. 11–12** | tangent propagation (§5.5.4) | — | tangent prop (§7.14) |
| Evolutionary learning | **Ch. 9** | — | — | — |
| Committees and BMA | weighted majority (Ch. 7) | **§14.1–14.2** | §16.6 | §7.11, correlated errors |
| Random forests, stacking, ECOC | — | — | **§16.2.5, §16.6** | — |
| Boosting | — | **§14.3, AdaBoost** | **§16.4, everything after AdaBoost** | one remark (§7.11) |
| GAM, MARS | — | — | **§16.3** | — |
| Comparison, interpretation | comparing learners (Ch. 5) | — | **§16.7–16.8** | — |

*Bold marks the book I would open first for that row.*

> [!TEACHER NOTE]
> **Two generations in one Part.** Mitchell writes in 1997. His heroes are symbols, search and knowledge, and he asks *what a learner can express and why it generalizes*. Murphy and Bishop write after boosting and forests had won. They ask *which loss is minimized, and what is averaged*. Read Mitchell for the questions and the others for the machinery. The old questions have returned: how to put prior knowledge into a learner that is mostly driven by data is an open problem today.

### Rosetta vocabulary: one idea, four dialects

| Idea | Mitchell | Bishop | Murphy | Goodfellow et al. |
|---|---|---|---|---|
| impurity by logarithms | entropy | cross-entropy $Q_\tau$ | entropy, deviance | entropy |
| gain of a split | information gain | reduction in residual error | reduction in cost | — |
| price of leaves | description length, pessimistic estimate | $\lambda\lvert T\rvert$ | cost-complexity pruning | — |
| a group of models | — | committee | ensemble, committee | ensemble, model averaging |
| average over bootstrap samples | — | bagging | bagging | bagging |
| probabilities over models | Bayes optimal classifier | Bayesian model averaging | BMA | — |
| vote weight | $w_i$ (weighted majority) | $\alpha_m$ | $\beta_m$, and $\alpha_m=2\beta_m$ | — |
| slope constraints from knowledge | TangentProp | tangent propagation | — | tangent prop |
| assumptions of the learner | inductive bias | prior, model choice | prior, inductive bias | prior, preference for functions |

> [!PITFALL]
> **Three false friends.** *Bagging* is not every averaging: it means bootstrap samples. *Model averaging* in Goodfellow means an ensemble, and in Bishop and Murphy usually BMA, which behaves differently. And a *mixture of experts* chooses a member depending on $\mathbf x$, while a committee uses the same weights everywhere.

### Part 4 Formula Sheet

| Name | Formula |
|---|---|
| **Trees** | |
| Entropy; Gini; error rate | $-\sum_kp_k\log_2p_k$; $\;1-\sum_kp_k^2$; $\;1-\max_kp_k$ |
| Information gain | $H(S)-\sum_v\frac{\lvert S_v\rvert}{\lvert S\rvert}H(S_v)=I(Y;A)$ |
| Gain ratio | $\operatorname{Gain}\big/\big(-\sum_v\frac{\lvert S_v\rvert}{\lvert S\rvert}\log_2\frac{\lvert S_v\rvert}{\lvert S\rvert}\big)$ |
| Regression split | minimize $\sum_L(y_n-\bar y_L)^2+\sum_R(y_n-\bar y_R)^2$ |
| Cost-complexity; weakest link | $R(T)+\alpha\lvert T\rvert$; $\;\alpha_{\text{eff}}(t)=\frac{R(t)-R(T_t)}{\lvert T_t\rvert-1}$ |
| **Rules and prior knowledge** | |
| $m$-estimate of a rule | $\frac{n_c+mp}{n+m}$ |
| FOIL gain | $t\big(\log_2\frac{p_1}{p_1+n_1}-\log_2\frac{p_0}{p_0+n_0}\big)$ |
| Induction as inverted deduction | $(B\wedge h\wedge x_i)\vdash f(x_i)$ for all $i$ |
| Resolution | $C=(C_1-\{L_1\})\theta\cup(C_2-\{L_2\})\theta,\;L_1\theta=\neg L_2\theta$ |
| Inverse resolution | $C_2=\big(C-(C_1-\{L_1\})\theta_1\big)\theta_2^{-1}\cup\{\neg L_1\theta_1\theta_2^{-1}\}$ |
| KBANN unit | weights $\pm W$, bias $-(n-\frac12)W$, $n$ = number of non-negated antecedents |
| TangentProp | squared error $+\,\mu\sum_j\big(\partial_\alpha f(s_j)-\partial_\alpha\hat f(s_j)\big)^2_{\alpha=0}$ |
| EBNN trust | $\mu_i=1-\lvert A(x_i)-f(x_i)\rvert/c$ |
| **Evolution** | |
| Roulette selection | $\Pr(h_i)=f(h_i)/\sum_jf(h_j)$ |
| Schema theorem | $\mathbb E[m(s,t+1)]\ge\frac{\hat u(s,t)}{\bar f(t)}m(s,t)\big(1-p_c\frac{d(s)}{l-1}\big)(1-p_m)^{o(s)}$ |
| **Committees** | |
| Uncorrelated; guaranteed | $E_{\text{COM}}=\frac1ME_{\text{AV}}$; $\;E_{\text{COM}}\le E_{\text{AV}}$ |
| Correlated | $\rho\sigma^2+\frac{1-\rho}M\sigma^2$ |
| Out-of-bag share | $(1-\frac1N)^N\to e^{-1}\approx0.368$ |
| Stacking | $\min_{\mathbf w}\sum_nL\big(y_n,\sum_mw_m\hat f_m^{(-n)}(\mathbf x_n)\big)$ |
| ECOC | corrects $\lfloor(d_{\min}-1)/2\rfloor$ wrong bits |
| **Boosting** | |
| Stagewise step | $\min_{\beta,\phi}\sum_nL(y_n,f_{m-1}(\mathbf x_n)+\beta\phi(\mathbf x_n))$ |
| AdaBoost | $\beta_m=\frac12\ln\frac{1-\epsilon_m}{\epsilon_m}$, $\;\alpha_m=2\beta_m$, $\;w_n\leftarrow w_ne^{\alpha_m\mathbb I(\text{wrong})}$ |
| Training-error bound | $\prod_m2\sqrt{\epsilon_m(1-\epsilon_m)}\le e^{-2\sum_m\gamma_m^2}$ |
| Exponential-loss minimizer | $f^\ast=\frac12\ln\frac{\pi}{1-\pi}$ |
| Pseudo-residual | $r_n=-\partial L(y_n,f)/\partial f$ at $f_{m-1}(\mathbf x_n)$ |
| Second-order leaf; gain | $w^\ast=-\frac{G}{H+\lambda}$; $\;\frac12\big[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{G^2}{H+\lambda}\big]-\gamma$ |
| **Additive models and interpretation** | |
| GAM; backfitting | $\alpha+\sum_jf_j(x_j)$; smooth $y-\hat\alpha-\sum_{k\ne j}\hat f_k$ on $x_j$, then center |
| MARS pair | $(x_j-t)_+,\;(t-x_j)_+$ |
| Partial dependence | $\frac1N\sum_nf(x_s,\mathbf x_{n,-s})$; without the average: ICE |

### Corrections to the source books used in this Part

I recalculated the examples of the sources while writing, and looked up each of these places on the printed page. None of them damages the books. Note them in the margin.

| Place | Printed | Should be |
|---|---|---|
| Mitchell §3.7.1 | the noisy example D15 refines the tree below the old Humidity leaf | with plain information gain the Sunny node itself changes, from Humidity ($0.459$) to Temperature ($0.585$) |
| Mitchell §3.4 | gains $0.246$ and $0.151$ | $0.247$ and $0.152$; the printed values were computed from rounded entropies |
| Mitchell §9.6.1 | Lamarck was a scientist of the late nineteenth century | early nineteenth: his theory dates from 1809 |
| Mitchell §10.4.1 | the $Daughter$ rule uses $Father(y,x)\wedge Female(y)$ | with the reading stated there, $Father(x,y)\wedge Female(x)$; the printed form belongs to the other reading convention |
| Mitchell §11.3.1 | the condition $Volume\cdot Density>5$ | $<5$: the box must be *lighter* than the table |
| Mitchell Fig. 12.9, caption | "FOIL" also considers adding several literals | FOCL |
| Bishop Eq. 14.32 | cross-entropy $\sum_kp_{\tau k}\ln p_{\tau k}$ | a minus sign is missing |
| Bishop Eq. 14.31 with 14.32 or 14.33 | $\sum_\tau Q_\tau(T)$ with $Q_\tau$ an average over the leaf | weight each leaf by its number of points $N_\tau$ |
| Bishop §14.3, after Eq. 14.18 | the weights of correctly classified points are decreased | Eq. 14.18 leaves them unchanged; they decrease only relative to the others |
| Murphy Eq. 16.5 | children's costs added without weights | weight by $\lvert\mathcal D_L\rvert/\lvert\mathcal D\rvert$ whenever the cost is an average, as in his classification costs |
| Murphy Eq. 16.6 with 16.7 | weighted gain with the *total* squared error | the total is weighted already; use the average or drop the weights |
| Murphy Table 16.1, log loss | $\log(1+e^{-\tilde yf})$ | $\log(1+e^{-2\tilde yf})$, to agree with $\pi=\operatorname{sigm}(2f)$ and with the stated minimizer |
| Murphy Table 16.1, "derivative" | squared, absolute and log loss show the *negative* gradient, the exponential the positive one | choose one sign for the whole column |
| Murphy Eq. 16.40 | the sum over the examples is missing | $\sum_{i=1}^N$ |
| Murphy Eq. 16.24 | the term $(5-x_1)_+$ has no sign in front | $+$ |
| Murphy §16.4 | MART = "multivariate adaptive regression trees" | *multiple additive regression trees* |
| Murphy §16.4, introduction | well-calibrated probabilities "as judged by ROC curves" | ROC curves measure ranking; calibration needs a reliability diagram, and boosted trees usually need correcting |
| Murphy §16.8 | usage $\frac1M\sum_m\mathbb I(j\in T_m)$ is the share of *splitting rules* | it is the share of *trees* that use feature $j$ |
| Goodfellow §7.11 | the error "decreases linearly with the ensemble size" | it is proportional to $\frac1k$ |
| Goodfellow §7.11 | the ensemble performs at least as well as any of its members | in expectation, for members of equal quality; in general, as well as the *average* member |

---

## Part 4 Mastery Exam

*Closed book, about three hours and a half. A simple calculator is allowed. Do each question on paper before reading its answer. Questions 1, 11 and 13 together are the exit test of the syllabus. Full marks require the reasoning, not only the number.*

### Section A — Trees

**Question 1 (gain by hand; exit test).** A node holds $[5+,3-]$. Attribute $A$ produces $[4+,1-]$ and $[1+,2-]$. Attribute $B$ produces $[2+,0-]$ and $[3+,3-]$.

- (a) Compute the information gain of both.
- (b) Compute the Gini gain and the gain in error rate. Do all three measures agree?
- (c) Compute the gain ratios.
- (d) Prove that a strictly concave impurity gives a positive gain whenever the children's class proportions differ.

> [!CHECKPOINT]
> **Answer 1.** (a) $H(5,3)=0.954$. $A$: $H(4,1)=0.722$ and $H(1,2)=0.918$, average $\frac58(0.722)+\frac38(0.918)=0.796$, gain $\mathbf{0.159}$. $B$: $\frac28(0)+\frac68(1)=0.75$, gain $\mathbf{0.204}$.
>
> (b) Gini of the parent: $1-\frac{25+9}{64}=0.469$. $A$: $\frac58(0.32)+\frac38(0.444)=0.367$, gain $0.102$. $B$: $\frac68(0.5)=0.375$, gain $0.094$. Error rate: parent $\frac38$; $A$ leaves $\frac{1+1}8$, gain $0.125$; $B$ leaves $\frac38$, gain $0$. So entropy prefers $B$, and Gini and the error rate prefer $A$. Entropy rewards completely pure nodes more strongly, since its slope is infinite at $p=0$ and $p=1$.
>
> (c) SplitInfo: $A$ $0.954$, $B$ $0.811$. Ratios $0.166$ and $0.252$: $B$ again.
>
> (d) The parent's proportions are the weighted average of the children's, $p=\sum_vq_vp_v$. Jensen's inequality gives $\psi(p)\ge\sum_vq_v\psi(p_v)$, with equality for strictly concave $\psi$ only if all the $p_v$ (with $q_v>0$) are equal.

**Question 2 (continuous attribute).** $x=1,2,4,5,7,9,10$ has the labels $-,-,+,+,+,-,+$. (a) Which thresholds need to be tested, and why? (b) Find the best. (c) After this split, is a second threshold on the *same* attribute allowed?

> [!CHECKPOINT]
> **Answer 2.** (a) Only those between neighbours of different classes: $3$, $8$ and $9.5$. Within a run of one class, the weighted child impurity is a concave function of the threshold's position, so its minimum is at an end of the run.
>
> (b) The parent is $[4+,3-]$ with $H=0.985$. At $3$: $[0,2]$ and $[4,1]$, average $\frac57(0.722)=0.516$, gain $\mathbf{0.470}$. At $8$: $[3,2]$ and $[1,1]$, gain $0.006$. At $9.5$: $[3,3]$ and $[1,0]$, gain $0.128$. Choose $x>3$.
>
> (c) Yes. A numeric attribute can be tested again with another threshold. A categorical attribute with one branch for each value cannot give more information on the same path.

**Question 3 (regression and pruning).** $x=1,\dots,6$ and $y=2,4,9,11,20,22$. The total sum of squares around the mean is $335.33$.

- (a) The best first split is at $4.5$. Compute its sum of squares.
- (b) Split the left child once more. Give the three-leaf tree.
- (c) Find the ranges of $\alpha$ for which each size of tree is optimal under cost-complexity pruning.

> [!CHECKPOINT]
> **Answer 3.** (a) Left mean $\frac{26}4=6.5$, squares $20.25+6.25+6.25+20.25=53$. Right mean $21$, squares $2$. Total $55$.
>
> (b) At $2.5$: means $3$ and $10$, squares $2+2=4$. The tree predicts $3$, $10$, $21$, with total $6$.
>
> (c) For the left node, $\alpha_{\text{eff}}=\frac{53-4}{2-1}=49$. For the root of the full tree, $\frac{335.33-6}{3-1}=164.7$. The weakest link is the left node. After collapsing it, the root has $335.33-55=280.3$. So: three leaves for $\alpha<49$, two for $49\le\alpha<280.3$, one above. (At the borders two sizes are tied.)

**Question 4 (greed).** (a) Show that for XOR with the four corners equally likely, both attributes have zero information gain at the root. (b) What does this say about the rule "stop when the best gain is below a threshold"? (c) State the inductive bias of ID3, and explain the difference from the bias of Candidate-Elimination.

> [!CHECKPOINT]
> **Answer 4.** (a) The root is $[2+,2-]$ with $H=1$. Each value of $x_1$ leaves $[1+,1-]$ with $H=1$. The gain is $0$, and by symmetry the same for $x_2$. In the language of P1.4: $I(Y;X_1)=0$, but $I(Y;X_1,X_2)=1$.
>
> (b) The rule stops at the root and misses a perfect tree of depth two. Grow first, prune afterwards.
>
> (c) Shorter trees are preferred, and those with high-gain attributes near the root. This is a *preference* among the members of a complete space, imposed by an incomplete search. Candidate-Elimination searches an incomplete space completely: its bias is a *restriction*, and a target outside the space can never be learned.

### Section B — Rules and prior knowledge

**Question 5 (rule quality).** A rule covers $20+$ and $20-$. Literal $L_1$ would leave $18+,6-$ and literal $L_2$ would leave $5+,0-$. No new variables are introduced. (a) Compute both FOIL gains. (b) Compute both $m$-estimates with $p=0.5,\,m=4$. (c) They disagree. Who is right?

> [!CHECKPOINT]
> **Answer 5.** (a) $L_1$: $18\,(\log_2\frac{18}{24}+1)=18(0.585)=10.5$. $L_2$: $5\,(0+1)=5$. (b) $\frac{18+2}{24+4}=0.714$ and $\frac{5+2}{5+4}=0.778$.
>
> (c) They answer different questions. The $m$-estimate judges how *reliable* the rule is as it stands. FOIL's gain judges *progress*: $L_1$ keeps 18 positives in play, and further literals can remove the 6 negatives. During the search use the gain, and for the final ordering of finished rules the estimate.

**Question 6 (inverted deduction).** (a) $C=A\vee B$ and $C_1=A\vee B\vee G$. Give all clauses $C_2$ (over these letters, without tautologies) such that $C$ is a resolvent of $C_1$ and $C_2$. (b) Write down the logical condition for ILP and the one for explanation-based learning. What does background knowledge do to the hypothesis space in each?

> [!CHECKPOINT]
> **Answer 6.** (a) The cancelled literal must be $G$, because it is in $C_1$ and not in $C$. So $C_2$ contains $\neg G$, and any subset of $\{A,B\}$ may be added: $\neg G$, $\;A\vee\neg G$, $\;B\vee\neg G$, $\;A\vee B\vee\neg G$. Four answers: inverting deduction is a search.
>
> (b) ILP: $(B\wedge h\wedge x_i)\vdash f(x_i)$. $B$ supplies new predicates and proof steps, so the space grows. EBL: $(h\wedge x_i)\vdash f(x_i)$ together with $\mathcal D\wedge B\vdash h$. Only hypotheses that follow from $B$ (and the observed data) are allowed, so the space shrinks.

**Question 7 (explanation-based generalization).** The domain theory is

$$
\begin{aligned}
HouseMates(x,y)&\leftarrow InSameFamily(x,y)\\
InSameFamily(x,y)&\leftarrow Youngster(x)\wedge Youngster(y)\wedge SameMother(x,y)\\
SameMother(x,y)&\leftarrow Mother(x,z)\wedge Mother(y,z)\\
Youngster(x)&\leftarrow Age(x,a)\wedge LessThan(a,10)
\end{aligned}
$$

The example is $HouseMates(Joe,Sue)$, with $Age(Joe,3)$, $Age(Sue,6)$, $Mother(Joe,Mary)$, $Mother(Sue,Mary)$, $HairColour(Sue,Brown)$. Only $Age$, $Mother$, $HairColour$ and $LessThan$ are operational. (a) Give the learned rule. (b) Explain what happens to $3$, $6$, $10$, $Mary$ and *Brown*.

> [!CHECKPOINT]
> **Answer 7.** (a) Regress the goal through the four rules:
>
> $$\begin{aligned}HouseMates(x,y)\leftarrow{}&Age(x,a)\wedge LessThan(a,10)\wedge Age(y,b)\wedge LessThan(b,10)\\&\wedge Mother(x,z)\wedge Mother(y,z)\end{aligned}$$
>
> (b) $3$ and $6$ become *different* variables $a$ and $b$: the proof does not need them to be equal or special. $10$ stays, since it comes from the theory. *Mary* becomes one variable $z$ *shared* by both literals, because the proof requires the same mother. *Brown* disappears: it is not in the proof. Naive replacement of constants would get at least one of these wrong.

**Question 8 (KBANN).** Theory: $GoodRisk\leftarrow Employed,\,LowDebt$; $\;Employed\leftarrow\neg IsStudent$; $\;LowDebt\leftarrow\neg HasLoan,\,HasSavings$. (a) Give the weights and biases for $W=4$. (b) Compute the output for a non-student without a loan and with savings. (c) How does KBANN differ from FOCL and EBNN in the way it uses the theory?

> [!CHECKPOINT]
> **Answer 8.** (a) *Employed*: weight $-4$, $n=0$, bias $-(0-\frac12)4=+2$. *LowDebt*: weights $-4$ and $+4$, $n=1$, bias $-2$. *GoodRisk*: weights $+4,+4$, $n=2$, bias $-6$. All other connections start near zero.
>
> (b) *Employed* $=\sigma(2)=0.881$. *LowDebt* $=\sigma(0+4-2)=0.881$. Output $\sigma\big(4(0.881+0.881)-6\big)=\sigma(1.05)=0.74$: accepted. With any condition violated, the output is at most $0.12$.
>
> (c) KBANN uses the theory once, as the *starting point*. EBNN uses it for every example, through slopes in the *objective*, weighted by its accuracy there. FOCL uses it at every *search step*, as an additional candidate.

### Section C — Evolution

**Question 9 (schema theorem).** (a) Derive the theorem for fitness-proportionate selection, single-point crossover and mutation. (b) Let $m=10$, $\hat u/\bar f=1.5$, $p_c=0.7$, $p_m=0.01$ and $l=10$. Compute the bounds for `1**0******` and `1********0`. (c) How large must $\hat u/\bar f$ be for the first schema to have a guaranteed growth? (d) Why is the result a lower bound?

> [!CHECKPOINT]
> **Answer 9.** (a) Selection: $n$ draws, each hitting $s$ with probability $\sum_{h\in s}\frac{f(h)}{n\bar f}=\frac{m\hat u}{n\bar f}$, so the expected number is $m\frac{\hat u}{\bar f}$. Crossover: only a cut between the outermost fixed positions can disrupt, so the survival probability is at least $1-p_c\frac{d}{l-1}$. Mutation: all $o$ fixed bits stay with probability $(1-p_m)^o$. Multiply.
>
> (b) First: $d=3$, $o=2$: $15\,(1-0.7\cdot\frac39)(0.99)^2=15(0.7667)(0.9801)=11.3$. Second: $d=9$: $15(0.3)(0.9801)=4.4$. The same fitness, but the long schema has no guarantee of survival.
>
> (c) $\frac{1}{0.7667\cdot0.9801}=1.33$.
>
> (d) Two sources of instances are ignored: the partner may supply the missing bits after a disrupting cut, and crossover or mutation can create new instances from strings outside the schema.

**Question 10 (choices).** (a) All fitness values lie between 1000 and 1010. What happens with roulette selection, and what would you use? (b) Explain the Baldwin effect in the "needle in a haystack" experiment. (c) Name one problem where you would prefer a genetic algorithm to gradient descent, and one where you would not.

> [!CHECKPOINT]
> **Answer 10.** (a) All the probabilities are nearly equal: selection is almost random. Tournament or rank selection uses only the order. (b) Without learning, a string with 19 of 20 correct genes has the same fitness as a bad one. With learnable genes, an individual with few open genes finds the solution quickly and is rewarded for it, so being *nearly* right pays. The landscape gets a slope, although what was learned is not inherited. (c) For: the structure of a circuit or program scored by a simulator. Against: the weights of a differentiable network.

### Section D — Ensembles and boosting

**Question 11 (variance; exit test).** (a) Derive the variance of the mean of $M$ identically distributed predictors with variance $\sigma^2$ and pairwise correlation $\rho$. (b) Bagged trees have $\sigma^2=9$ and $\rho=0.4$. A random forest has $\sigma^2=11$ and $\rho=0.15$. Compare for $M=10$ and $M\to\infty$. (c) Explain why bagging mainly reduces variance and not bias. (d) What must be true of the bias for the forest in (b) to be the better choice?

> [!CHECKPOINT]
> **Answer 11.** (a) $\operatorname{Var}\big(\frac1M\sum_m\phi_m\big)=\frac1{M^2}\big[M\sigma^2+M(M-1)\rho\sigma^2\big]=\rho\sigma^2+\frac{1-\rho}M\sigma^2$.
>
> (b) Bagging: $3.6+0.54=4.14$, limit $3.6$. Forest: $1.65+0.935=2.585$, limit $1.65$. Worse trees, better forest.
>
> (c) The bootstrap models are identically distributed, so the expectation of their average equals the expectation of one: the bias does not change. The accidental differences among them partly cancel, so the variance falls, as far as the correlation allows. Therefore one bags deep trees and not stumps.
>
> (d) The squared bias of the forest may exceed that of bagging by less than the variance saved: $3.6-1.65=1.95$ in the limit.

**Question 12 (BMA).** A coin has $\theta=0.6$. We consider two models, $\theta_1=0.7$ and $\theta_2=0.4$, with equal priors. (a) After 10 tosses with 6 heads, what is $p(\theta_1\mid\mathcal D)$? (b) What happens as $N\to\infty$, and what does BMA then predict? (c) Give a fixed mixture that predicts perfectly. (d) What is the moral?

> [!CHECKPOINT]
> **Answer 12.** (a) $\frac{0.7^6\,0.3^4}{0.7^6\,0.3^4+0.4^6\,0.6^4}=\frac{9.53\times10^{-4}}{9.53\times10^{-4}+5.31\times10^{-4}}=0.642$.
>
> (b) $\theta_1$ is closer to the truth in KL divergence, so its posterior tends to $1$; with 60 heads in 100 tosses it is already $0.997$. BMA then predicts $0.7$, and is certain of a wrong value.
>
> (c) $w\,0.7+(1-w)\,0.4=0.6$ gives $w=\frac23$.
>
> (d) BMA averages over our *ignorance* of which model is true, and ignorance ends. An ensemble enlarges the model space. If the truth is not on the list, only the second helps.

**Question 13 (AdaBoost; exit test).** (a) Starting from forward stagewise additive modeling with loss $e^{-\tilde yf}$, derive which classifier is chosen, its vote weight, and the update of the example weights. (b) Reconcile $\ln\frac{1-\epsilon}\epsilon$ (Bishop) with $\frac12\ln\frac{1-\epsilon}\epsilon$ (Murphy). (c) There are ten examples with equal weights, and the first classifier makes two mistakes. Compute $\beta$, $\alpha$ and the new normalized weights. (d) If every round has $\epsilon_m\le0.3$, how many rounds guarantee a training error below $1\%$?

> [!CHECKPOINT]
> **Answer 13.** (a) $\sum_ne^{-\tilde y_n(f_{m-1}+\beta\phi)}=\sum_nw_ne^{-\beta\tilde y_n\phi_n}$ with $w_n=e^{-\tilde y_nf_{m-1}(\mathbf x_n)}$. Separate right and wrong: $(e^\beta-e^{-\beta})\sum_nw_n\mathbb I(\text{wrong})+e^{-\beta}\sum_nw_n$. For $\beta>0$ this is smallest for the classifier with the smallest weighted error $\epsilon$. Differentiate $e^{-\beta}(1-\epsilon)+e^\beta\epsilon$: $\;e^{2\beta}=\frac{1-\epsilon}\epsilon$, so $\beta=\frac12\ln\frac{1-\epsilon}\epsilon$. New weights $w_ne^{-\beta\tilde y_n\phi_n}\propto w_ne^{2\beta\mathbb I(\text{wrong})}$.
>
> (b) Bishop's model is $\frac12\sum_m\alpha_my_m$, so $\alpha=2\beta$. The classifiers, the weights and the signs are the same.
>
> (c) $\epsilon=0.2$: $\beta=0.693$, $\alpha=1.386$, factor $4$. Unnormalized sum: $0.8+0.2\cdot4=1.6$. Mistakes: $\frac{0.4}{1.6}=0.25$ each, the others $\frac{0.1}{1.6}=0.0625$. Check: the two mistakes together carry $\frac12$ ✓.
>
> (d) Each round multiplies the bound by at most $2\sqrt{0.3\cdot0.7}=0.9165$. We need $0.9165^M<0.01$, so $M\ge53$. (The weaker bound $e^{-2M(0.2)^2}$ asks for 58.)

**Question 14 (gradient boosting for counts).** The loss is Poisson, $L=e^f-yf$ with $f$ the log-rate. (a) Find the pseudo-residual and the second derivative. (b) A leaf contains $y=1,3,4$, and currently $f=\ln2$ for all three. Compute the exact best leaf value, the Newton value, and the regularized value for $\lambda=1$. (c) Why do we fit a tree to the gradient, when we could simply move the predictions along it?

> [!CHECKPOINT]
> **Answer 14.** (a) $r=y-e^f$, and the second derivative is $e^f$. (b) Exact: minimize $\sum_n(e^{f_n+\gamma}-y_n\gamma)$, so $e^\gamma=\frac{\sum y_n}{\sum e^{f_n}}=\frac86$ and $\gamma=0.288$. Newton: $\frac{\sum r_n}{\sum e^{f_n}}=\frac26=0.333$. Regularized: $\frac{2}{6+1}=0.286$. (c) Moving the $N$ predictions changes nothing at new inputs. The tree is a *function* which approximates the gradient and carries it to every $\mathbf x$.

### Section E — Additive models, interpretation, judgement

**Question 15 (backfitting).** Two centred columns have correlation $\rho$, and the smoothers are least-squares lines through the origin. (a) Show that each sweep multiplies the error of $b_2$ by $\rho^2$. (b) What does this say about $\rho=0$ and $\rho\to\pm1$? (c) Why must the functions of a GAM be centred?

> [!CHECKPOINT]
> **Answer 15.** (a) Let $e_1,e_2$ be the deviations from the least-squares solution. The normal equation for $b_1$ gives $e_1^{\text{new}}=-e_2\frac{\mathbf x_1^\top\mathbf x_2}{\lVert\mathbf x_1\rVert^2}$, and then $e_2^{\text{new}}=-e_1^{\text{new}}\frac{\mathbf x_1^\top\mathbf x_2}{\lVert\mathbf x_2\rVert^2}=e_2\frac{(\mathbf x_1^\top\mathbf x_2)^2}{\lVert\mathbf x_1\rVert^2\lVert\mathbf x_2\rVert^2}=\rho^2e_2$.
>
> (b) For $\rho=0$ one sweep is enough. For $\lvert\rho\rvert\to1$ convergence becomes arbitrarily slow, and at $\pm1$ the individual coefficients are not determined at all.
>
> (c) Otherwise a constant can be moved from one function to another without any change in the predictions.

**Question 16 (looking inside).** A model has learned $f(\mathbf x)=2x_1+x_1x_2$. In the population, $x_2=3$ for 75% and $x_2=-1$ for 25%, independently of $x_1$. (a) Compute the partial dependence on $x_1$. (b) What do the ICE curves show? (c) For whom does the PDP tell the truth? (d) A useless feature with 1000 distinct values has the highest impurity importance in a forest. What do you do?

> [!CHECKPOINT]
> **Answer 16.** (a) $\mathbb E[x_2]=0.75\cdot3-0.25=2$, so the PDP is $2x_1+2x_1=4x_1$. (b) Two bundles of lines: slope $5$ for 75% and slope $1$ for 25% of the people. (c) For nobody. It is an average of two groups. (d) Compute permutation importance on held-out data. Features with many values offer many thresholds and collect spurious training gains in deep nodes.

**Question 17 (judgement).** True or false? Correct the false statements.

- (a) "The gain ratio guarantees that identifiers are not chosen."
- (b) "Adding trees to a random forest eventually makes it overfit."
- (c) "Adding trees to a boosted ensemble eventually makes it overfit."
- (d) "The committee is always at least as good as its best member."
- (e) "The first split of my tree is on income, so income is the most important cause of default."
- (f) "AdaBoost with $\epsilon_m=0.6$ in some round must stop."
- (g) "Monotone transformations of the inputs do not matter for trees."
- (h) "The schema theorem proves that genetic algorithms find the optimum."
- (i) "Bagging linear regression improves it."
- (j) "An imperfect domain theory is worse than none."

> [!CHECKPOINT]
> **Answer 17.** (a) False. In PlayTennis the ratio still chooses *Day* ($0.247$ against $0.156$). Remove identifiers yourself. (b) False. The average converges, and the variance only falls. (c) True in general, above all with noise; it may take long with small $\nu$. (d) False. It is at least as good as the *average* member, for convex losses. (e) False twice: the first split is unstable among correlated features, and prediction is not causation. (f) False. Reverse its predictions, and the error is $0.4$ (the formula does it for you with a negative $\beta$). Only $\epsilon=\frac12$ is useless. (g) True for the structure and the training predictions; thresholds taken as midpoints may move slightly relative to new points. (h) False. It bounds the expected number of instances for one generation, from below. (i) False. It is stable, so there is almost no variance to remove, and the bias does not change. (j) False if it is used softly: hybrid methods let the data overrule it. True only if it is a hard constraint and wrong where it matters.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q1, Q11 and Q13 perfect, at least 11 others solid | go to Part 5 |
| Q1 shaky | repeat the PlayTennis trace with *Gini* in place of entropy; does the tree change? (It does not.) |
| Q13 or Q14 shaky | write the derivation of P4.6 from memory on three different days; the idea of a gradient in function space is worth it |
| Q11 or Q12 weak | reread bias–variance (P1.11) and model comparison (P1.9), then P4.5 |
| Section B weak | not urgent for daily practice; return to it when you have good knowledge and few data |
| Section C weak | run the code of P4.4 and change one operator at a time |

---

## Where we go next

We began with a flowchart that a child can read, and ended with a sum of a thousand trees that nobody can. On the way we learned the exchange rate: how much understanding one pays for how much accuracy, and which tools buy some of the understanding back.

We also learned something about combination. An ensemble says: *several simple models together describe the data.* But who decides which model speaks for which point? In a committee, everybody votes everywhere. Suppose now that every data point belongs *secretly* to one of the models, and nobody has told us to which one.

That is the situation of **Part 5**. The labels disappear. We have points, and we suspect that they come from groups, or lie near a thin sheet in a large space. We must estimate the models and the hidden memberships *at the same time*, and each would be easy if we knew the other. The method that breaks this circle, the **EM algorithm**, will resemble something you have seen here: like backfitting, it improves one half while holding the other half fixed.

So far, somebody always gave us the answers and we learned to imitate them. From now on we ask: *what is there to see when nobody tells us what to look for?*
