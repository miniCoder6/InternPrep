# Part 10 — Sequences: RNNs, LSTMs, Embeddings, Attention and Transformers

*Unified from Goodfellow–Bengio–Courville (Ch. 10 complete, §12.3, §12.4, §12.5.2), Murphy (§17.2.2), Nielsen (Ch. 6, "Other approaches to deep neural nets"), Mitchell (§4.8.3), Andrew Ng's Course 5,* Sequence Models *(weeks 1–4: notes, slides, quizzes and labs), and Vaswani et al.,* Attention Is All You Need *(the paper in your Course 5 archive).*

---

## Before we begin

Take the sentence "dog bites man" and shuffle it: "man bites dog". Same three words. A different newspaper.

Everything we built so far would have trouble here. The networks of Part 7 read a vector of fixed length. The convolutions of Part 9 look for small local patterns, wherever they are. But in language, speech, music and DNA, the meaning lives in the **order**, the input can have **any length**, and the piece you need may lie **far back**:

> The **cat**, which already ate a lot of fish and apples and …, **was** full.
>
> The **cats**, which already ate a lot of fish and apples and …, **were** full.

To choose between *was* and *were*, the network must carry one bit, singular or plural, across a dozen words that do not care about it. This little sentence from Ng's lectures is the whole Part in one line. We will fail at it, learn exactly why, and repair it three times.

The driving question: **how do we model data whose meaning lives in its order?**

> [!INTUITION]
> Imagine three students who must answer questions about a long story that is read aloud.
>
> *The first* takes no notes. She holds everything in her head and mixes each new sentence into what she remembers. Early details blur. That is the plain **recurrent network**.
>
> *The second* has a small notebook, and rules for when to write, when to erase and when to look. That is the **LSTM**.
>
> *The third* has a copy of the text, and for every question she lets her eyes jump to the lines that matter. That is **attention**. When we notice that she no longer needs to listen in order at all, we have the **Transformer**.

**What I assume.** Eigenvalues, norms and softmax (P1.4, P1.5); maximum likelihood and cross-entropy (P1.7, P2.6); hidden Markov models with the forward algorithm (P6.4); backpropagation, error signals and the gradient check (P7.4); vanishing gradients, clipping, Adam and dropout (Part 8); convolution, parameter sharing and skip connections (Part 9).

**What you should be able to do at the end** (the exit test from the syllabus):

1. Show which matrix product makes recurrent gradients vanish, and how the LSTM cell avoids it.
2. Show that for independent, zero-mean, unit-variance components, $\mathbf q^\top\mathbf k$ has variance $d_k$, which is why attention divides by $\sqrt{d_k}$.

### The map of the territory

```mermaid
flowchart LR
    A["<b>P10.1</b><br/>RNNs and<br/>unfolding"] --> B["<b>P10.2</b><br/>BPTT and<br/>its illness"]
    B --> C["<b>P10.3</b><br/>GRU and<br/>LSTM"]
    C --> D["<b>P10.4</b><br/>Bidirectional,<br/>deep, recursive"]
    A --> E["<b>P10.5</b><br/>Language models,<br/>embeddings"]
    D --> F["<b>P10.6</b><br/>Seq2seq, beam<br/>search, BLEU"]
    E --> F
    F --> G["<b>P10.7</b><br/>Attention and<br/>memory"]
    D --> H["<b>P10.8</b><br/>Speech<br/>and audio"]
    G --> I["<b>P10.9</b><br/>The<br/>Transformer"]
    I --> J["<b>P10.10</b><br/>NER and<br/>QA"]

    classDef rec fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef lang fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef att fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef app fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,B,C,D rec
    class E,F lang
    class G,I att
    class H,J app
```

| Module | Question it answers |
|---|---|
| **P10.1** RNNs and unfolding | How can a fixed set of weights read an input of any length? |
| **P10.2** BPTT and gradient pathology | Why do RNNs forget, and why do they sometimes explode? |
| **P10.3** GRU and LSTM | How do we build a memory that gradients can pass through? |
| **P10.4** Bidirectional, deep, recursive | What if the answer depends on the future, on many levels, or on a tree? |
| **P10.5** Language models and embeddings | How do we give probabilities to sentences, and meaning to words? |
| **P10.6** Seq2seq, beam search, BLEU | How do we turn one sequence into another, search for the best one, and grade it? |
| **P10.7** Attention and explicit memory | How do we escape from squeezing a whole sentence into one vector? |
| **P10.8** Speech and audio | What do we do when we do not know which input step belongs to which output? |
| **P10.9** The Transformer | What remains if we keep the attention and throw away the recurrence? |
| **P10.10** NER and QA | How do we use a pretrained Transformer on Monday morning? |

And the same story told as a history. Each step repairs one failure of the step before it.

```mermaid
flowchart TB
    R["<b>Vanilla RNN</b><br/>one state, rewritten at every step<br/><i>memory: about 10 steps</i>"]
    L["<b>LSTM / GRU</b><br/>a cell that is added to, not overwritten<br/><i>memory: hundreds of steps</i>"]
    B["<b>BiRNN + Bahdanau attention</b><br/>keep every encoder state, look back at will<br/><i>long sentences survive</i>"]
    T["<b>Transformer</b><br/>only attention, plus positions<br/><i>any word to any word in one step</i>"]
    R -->|"failure: gradients vanish through<br/>a product of T matrices"| L
    L -->|"failure: one fixed vector must<br/>hold the whole sentence"| B
    B -->|"failure: steps must still be<br/>computed one after the other"| T

    classDef a fill:#fee2e2,stroke:#b91c1c,color:#0f172a
    classDef b fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef c fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef d fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class R a
    class L b
    class B c
    class T d
```

### Notation, and a phrasebook for this Part

We follow Ng. $\mathbf x^{\langle t\rangle}$ is the input at **time step** $t$, $\mathbf a^{\langle t\rangle}$ the hidden state (the *activation*), $\mathbf c^{\langle t\rangle}$ the memory cell, $\hat{\mathbf y}^{\langle t\rangle}$ the prediction. $T_x$ and $T_y$ are the lengths of input and output. Example $i$ has its own lengths $T_x^{(i)},T_y^{(i)}$, so the $j$-th word of the $i$-th sentence is $\mathbf x^{(i)\langle j\rangle}$. (That is question 1 of the Week 1 quiz: round brackets first, "which example", then angle brackets, "which word".) $\sigma$ is the logistic function, $\odot$ the element-wise product, and $[\mathbf a;\mathbf x]$ stacks two columns on top of each other.

| Idea | This guide (Ng) | Goodfellow et al. | Elsewhere |
|---|---|---|---|
| hidden state | $\mathbf a^{\langle t\rangle}$ | $\boldsymbol h^{(t)}$ | $h_t$ (papers, PyTorch) |
| state → state | $\mathbf W_{aa}$ | $\boldsymbol W$ | $\mathbf W_{hh}$ |
| input → state | $\mathbf W_{ax}$ | $\boldsymbol U$ | $\mathbf W_{hx}$ |
| state → output | $\mathbf W_{ya}$ | $\boldsymbol V$ | $\mathbf W_{yh}$ |
| memory cell | $\mathbf c^{\langle t\rangle}$ | $\boldsymbol s^{(t)}$ | $c_t$ |
| gates: forget, update, output | $\Gamma_f,\Gamma_u,\Gamma_o$ | $f,\,g,\,q$ | $f_t,i_t,o_t$ ("input gate" = update) |
| length of the sequence | $T_x$, $T_y$ | $\tau$ | $n$ (Transformer paper) |
| decoder state | $\mathbf s^{\langle t\rangle}$ | $\boldsymbol s^{(t)}$ | $s_t$ |
| attention context | $\mathbf c^{\langle t\rangle}$; here **context**$^{\langle t\rangle}$ | $\boldsymbol c$ | $c_t$ |
| queries, keys, values | $\mathbf Q,\mathbf K,\mathbf V$ | — | same in all sources |

> [!PITFALL]
> **Vocabulary traps.**
>
> - **$c$ has two jobs in Ng's slides.** In week 1 it is the LSTM's memory cell. In week 3 it is the attention context. The lab renames the second one `context`. So do we.
> - **The update gate changes sides.** In Ng's GRU, $\Gamma_u$ multiplies the **new** candidate. In Goodfellow (10.45), the update gate $u$ multiplies the **old** state. "Update gate near 1" means *rewrite* in one book and *keep* in the other.
> - **Rows or columns.** In P10.1–P10.8 a token is a **column**, as in the lectures. In P10.9–P10.10 a token is a **row**, as in the Transformer paper and the lab. The lab says so itself: *"in the lectures Andrew uses vertical vectors, but in this assignment all vectors are horizontal."* I will remind you at the border.
> - **"Length"** is the number of time steps, not a norm. **"Token"** is whatever unit you feed in: a word, a piece of a word, a character.
> - **"Recurrent" is not "recursive".** A recurrent net unfolds into a chain, a recursive net into a tree (P10.4).

Two warnings about the experiments. They are small on purpose: each runs on a laptop CPU, all but two in under a minute. They show *mechanisms*, not records. And all outputs below are real; when a run contradicts a textbook sentence, I tell you.

---

## P10.1 — Recurrent Networks and Unfolding

### Step 1 — Intuition

You read this sentence from left to right. After each word your understanding has changed a little, and you do not re-read the beginning to understand the end. You carry a **state** with you, and each new word updates it.

Now the important part. You used *the same* reading skill for word 3 and for word 30. You did not learn a separate "how to read the seventh word".

> [!INTUITION]
> A recurrent network is one small machine with a memory, used again and again:
>
> new memory = machine(old memory, new input).
>
> Sharing weights over *space* gave us convolution in Part 9: one detector for all places. Sharing weights over *time* gives us recurrence: one update rule for all moments.

### Step 2 — Visual mental model

Goodfellow draws the same network in two ways. On the left a *circuit* with a loop, where the black square means "a delay of one step". On the right the loop is **unfolded**: one copy of the machine for each time step.

```text
        yhat                      yhat<1>        yhat<2>        yhat<3>
         ^                          ^              ^              ^
         | Wya                      | Wya          | Wya          | Wya
        [a]<--+                     |              |              |
         ^    | Waa     ==>  a<0>->[a<1>]--Waa-->[a<2>]--Waa-->[a<3>]--> ...
         |    |  [delay]            ^              ^              ^
         +----+                     | Wax          | Wax          | Wax
         | Wax                      |              |              |
         x                         x<1>           x<2>           x<3>

    circuit: any length       computational graph: exactly this length
```

The three arrows called `Waa` are *the same matrix*. The unfolded graph is an ordinary feed-forward network. It is just as deep as the sequence is long, and all its layers share their weights. Hold on to this sentence. The whole of P10.2 follows from it.

### Step 3 — Full development

#### Why a dense network is the wrong tool

Suppose we want to find names in "Harry Potter and Hermione Granger invented a new spell". With a vocabulary of 10,000 words, each word is a **one-hot** vector $\mathbf x^{\langle t\rangle}\in\{0,1\}^{10000}$: a single 1 in the row of that word. Words we do not know share one entry, `<UNK>`.

We could glue all nine words together and feed the long vector to a dense network. Three things go wrong.

1. **Lengths differ.** The next sentence has fourteen words. You could pad everything to the longest sentence you allow, but that is ugly and wasteful.
2. **Nothing is shared.** The network learns at position 1 that "Harry" is a name. At position 5 it uses *different* weights and must learn it again.
3. **There are too many weights.** One hidden unit would need $9\times10\,000$ of them.

A one-dimensional convolution solves points 1 and 2 for *short* patterns. But each output sees only a few neighbours. We want each output to be able to depend on *everything* that came before.

#### Unfolding a recurrence

Start with the oldest idea in physics: a system whose next state depends on its present state,

$$
\mathbf a^{\langle t\rangle}=f(\mathbf a^{\langle t-1\rangle};\boldsymbol\theta).
$$

Write it out for three steps and the recursion is gone:

$$
\mathbf a^{\langle3\rangle}=f(f(\mathbf a^{\langle1\rangle};\boldsymbol\theta);\boldsymbol\theta).
$$

Drive the system from outside with a signal, $\mathbf a^{\langle t\rangle}=f(\mathbf a^{\langle t-1\rangle},\mathbf x^{\langle t\rangle};\boldsymbol\theta)$, and the state becomes a **summary of the past**. In principle we could write $\mathbf a^{\langle t\rangle}=g^{\langle t\rangle}(\mathbf x^{\langle t\rangle},\dots,\mathbf x^{\langle1\rangle})$, with a different function $g^{\langle t\rangle}$ for every length. Unfolding replaces this family of functions by one function $f$, applied $t$ times. That buys two things (Goodfellow §10.1):

- the input size of $f$ is always the same, because it sees a *transition* from state to state and not a history;
- there is one $f$ with one $\boldsymbol\theta$ to learn. It can be trained on short sequences and used on long ones, even on lengths it has never seen.

The summary is **lossy**, and it must be: it maps a sequence of any length to a vector of fixed length. Training decides what is kept. To predict the next word you may forget most of the text. To reproduce the text you may not. This tension returns with force in P10.7.

#### The equations

$$
\boxed{\;
\begin{aligned}
\mathbf z^{\langle t\rangle}&=\mathbf W_{aa}\mathbf a^{\langle t-1\rangle}+\mathbf W_{ax}\mathbf x^{\langle t\rangle}+\mathbf b_a, &\mathbf a^{\langle t\rangle}&=\tanh(\mathbf z^{\langle t\rangle}),\\
\mathbf o^{\langle t\rangle}&=\mathbf W_{ya}\mathbf a^{\langle t\rangle}+\mathbf b_y, &\hat{\mathbf y}^{\langle t\rangle}&=\mathrm{softmax}(\mathbf o^{\langle t\rangle}),
\end{aligned}\;}
$$

with $\mathbf a^{\langle0\rangle}=\mathbf 0$. How to read the indices: in $\mathbf W_{ax}$ the first letter says what is *computed* (an $a$), the second what it is *multiplied by* (an $x$). In other books you meet exactly the same line as $\mathbf h^{\langle t\rangle}=g(\mathbf W_{hh}\mathbf h^{\langle t-1\rangle}+\mathbf W_{hx}\mathbf x^{\langle t\rangle}+\mathbf b_h)$.

**Ng's compact form.** Put the two matrices side by side and the two vectors on top of each other:

$$
\mathbf W_a=\big[\,\mathbf W_{aa}\;\big|\;\mathbf W_{ax}\,\big],\qquad
\mathbf a^{\langle t\rangle}=g\!\left(\mathbf W_a\begin{bmatrix}\mathbf a^{\langle t-1\rangle}\\ \mathbf x^{\langle t\rangle}\end{bmatrix}+\mathbf b_a\right).
$$

Check the shapes with Ng's numbers. For 100 hidden units and 10,000 words, $\mathbf W_{aa}$ is $100\times100$, $\mathbf W_{ax}$ is $100\times10\,000$, so $\mathbf W_a$ is $100\times10\,100$. It multiplies a column of length $10\,100$. Block multiplication gives back the sum of the two products. Nothing new is computed; we only write less. For the LSTM, with four such pairs, you will be thankful.

**Why tanh?** Because the state is fed back, a function that stays in $(-1,1)$ keeps the state from growing without limit. ReLU is possible, but needs care (P10.2).

**The loss** is the sum over time of the ordinary cross-entropies, $\mathcal L=\sum_t\mathcal L^{\langle t\rangle}$ with $\mathcal L^{\langle t\rangle}=-\log\hat y^{\langle t\rangle}_{\text{true}}$.

**A tiny example by hand.** One hidden unit, $w_{aa}=0.5$, $w_{ax}=1$, no bias, input $(1,0,0)$. Then $a^{\langle1\rangle}=\tanh1=0.762$, $a^{\langle2\rangle}=\tanh0.381=0.363$, $a^{\langle3\rangle}=\tanh0.182=0.180$. The network still remembers at step 3 that something happened at step 1. But the memory halves each time. Remember these numbers in P10.2.

#### Five shapes of the same machine

What changes from task to task is only *where* inputs come in and *where* outputs are read.

| Shape | Example | How it is wired |
|---|---|---|
| **one-to-one** | an ordinary network | no recurrence at all |
| **one-to-many** | music from a genre; a caption from an image | one input at $t=1$; after that the output of each step is the input of the next |
| **many-to-one** | sentiment: review → 1 to 5 stars | read everything, one output at the end |
| **many-to-many, aligned** ($T_x=T_y$) | named entities: one label per word | one output at each step |
| **many-to-many, unaligned** ($T_x\neq T_y$) | translation | an **encoder** reads everything, then a **decoder** writes (P10.6) |

The Week 1 quiz asks for the sentiment task and for "gender from a voice recording". Both are many-to-one: one label for the whole clip.

For an image caption the single input is a vector $\mathbf x$ from a CNN. Goodfellow (§10.2.4) names three ways to give it to the RNN: as an extra input at *every* step, as the *initial state* $\mathbf a^{\langle0\rangle}$, or both. The first is the most common in his account. The second is what the encoder–decoder does.

#### What can such a machine compute?

With recurrence from hidden state to hidden state, an RNN with rational weights is **universal**: it can simulate any Turing machine, and a known construction needs 886 units (Siegelmann and Sontag; Goodfellow §10.2). Do not get excited. This is a statement about *existence*, like the universal approximation theorem of P7.6. It says nothing about whether gradient descent finds the weights. P10.2 is one long explanation why, for long memories, it does not.

The price of this power is time. Step $t$ needs the result of step $t-1$. The forward pass costs $O(T)$ and **cannot be parallelized over time**, however many processors you own. The backward pass needs all states, so memory is $O(T)$ as well. Write this sentence down too; the Transformer is the answer to it.

#### Teacher forcing

Consider a weaker machine. Its only recurrence goes from the **output** of one step to the hidden layer of the next. The output is trained to look like the target, so it carries less information about the past than a free hidden state could. The network is less powerful. What do we gain?

*Training falls apart into independent pieces.* Look at the likelihood for two steps:

$$
\log p(\mathbf y^{\langle1\rangle},\mathbf y^{\langle2\rangle}\mid\mathbf x^{\langle1\rangle},\mathbf x^{\langle2\rangle})
=\log p(\mathbf y^{\langle2\rangle}\mid\mathbf y^{\langle1\rangle},\mathbf x^{\langle1\rangle},\mathbf x^{\langle2\rangle})+\log p(\mathbf y^{\langle1\rangle}\mid\mathbf x^{\langle1\rangle},\mathbf x^{\langle2\rangle}).
$$

This is only the product rule. But look at what is behind the bar in the first term: the **true** $\mathbf y^{\langle1\rangle}$, not the network's guess. Maximum likelihood itself tells us to feed the *correct* previous output during training. This is **teacher forcing**. The teacher does not wait for your wrong answer; she tells you the right one and asks the next question.

If outputs are the only recurrence, the steps are now decoupled and can be trained in parallel, without backpropagation through time. If there are hidden recurrences as well, we still need BPTT, but we use teacher forcing on top.

> [!PITFALL]
> **Exposure bias.** At test time there is no teacher. The network is fed its own samples (**open-loop** or free-running mode). One small mistake leads to an input it has never seen in training, which produces a larger mistake, and so on.
>
> Goodfellow's two remedies: train with both kinds of input, so that the network learns to find its way back; or **scheduled sampling** (Bengio et al. 2015), which flips a coin at each step between the true value and the network's own value, and slowly moves the coin from "true" to "own". The second makes the objective a moving target, so use it only when you see the disease.

#### Recurrent networks as graphical models

Ask a Part 6 question: which joint distribution does this network represent? Let the outputs be random variables $y^{\langle1\rangle},\dots,y^{\langle\tau\rangle}$ and drop the inputs. If each output is fed back, the network defines

$$
P(y^{\langle1\rangle},\dots,y^{\langle\tau\rangle})=\prod_{t=1}^{\tau}P(y^{\langle t\rangle}\mid y^{\langle t-1\rangle},\dots,y^{\langle1\rangle}).
$$

As a directed graph over the $y$'s this is **complete**: every past variable is a parent of every later one. Nothing was assumed independent. How many numbers would a table need? If $y$ takes $k$ values, $O(k^\tau)$. A Markov model saves parameters by *cutting edges*: "only the last word matters". An RNN keeps **all** edges and saves parameters by *sharing*: the number of weights does not grow with $\tau$ at all, $O(1)$.

Put the hidden states into the graph and it becomes clear how. The state $\mathbf a^{\langle t\rangle}$ is a deterministic node that separates past from future. The graph is now a simple chain, and $y^{\langle1\rangle}$ influences $y^{\langle100\rangle}$ only through the states between them.

**The bill** comes in three items (Goodfellow §10.2.3).

- We assume **stationarity**: the rule from step $t$ to $t+1$ does not depend on $t$. (You may give $t$ as an extra input, if it does.)
- Optimizing the shared parameters can be hard.
- Sampling and scoring left to right are easy, but other questions are hard. "Fill in the missing word in the middle" is not a cheap query.

Compare the hidden Markov model of P6.4. There the state is *one of $K$ values* and it is *random*: we need sums over states. In the RNN the state is a *vector* and, given the inputs, it is *certain*: we just compute it. $K$ hidden values can carry at most $\log_2K$ bits about the past; $n$ binary units can carry $n$ bits.

#### When does the sequence stop?

A model that generates must also know when to be silent. Three ways:

1. A special symbol `<EOS>` in the vocabulary. When it is sampled, stop. This is the usual one for words.
2. An extra Bernoulli output "stop now?" at every step. It works also for sequences of real numbers.
3. Predict the length $\tau$ first, sample it, and tell the network how much is left. Otherwise it may end abruptly in the middle of a sentence.

### Step 4 — Algorithmic recipe

**Forward pass through an RNN**

1. Choose $n_a$. Create $\mathbf W_{ax}$ ($n_a\times n_x$), $\mathbf W_{aa}$ ($n_a\times n_a$), $\mathbf W_{ya}$ ($n_y\times n_a$) and two biases.
2. Set $\mathbf a^{\langle0\rangle}=\mathbf 0$ for all $m$ examples. Data have the shape $(n_x,m,T_x)$, as in the lab.
3. For $t=1,\dots,T_x$: take the slice $\mathbf X[:,:,t]$, compute $\mathbf a^{\langle t\rangle}$ and $\hat{\mathbf y}^{\langle t\rangle}$, store both.
4. Sum the losses of the steps that have a target. Padded steps have none.

Cost: $O(n_a(n_a+n_x))$ per step and example; $T_x$ sequential steps. With one-hot inputs, $\mathbf W_{ax}\mathbf x^{\langle t\rangle}$ is a column look-up, not a multiplication.

The block below also shows exposure bias in its purest form. A point turns on a circle, $\mathbf x^{\langle t+1\rangle}=\mathbf R\mathbf x^{\langle t\rangle}$. We estimate $\mathbf R$ from 40 noisy pairs, by maximum likelihood, and then let the model run.

```python
# Block 1 — the RNN cell, Ng's stacked matrix, and the price of open-loop generation
import numpy as np
rng = np.random.default_rng(0)
softmax = lambda z: np.exp(z - z.max(0)) / np.exp(z - z.max(0)).sum(0)

n_x, n_a, n_y, m, T = 3, 5, 2, 10, 4
P = dict(Wax=rng.normal(size=(n_a, n_x)), Waa=rng.normal(size=(n_a, n_a)),
         Wya=rng.normal(size=(n_y, n_a)), ba=rng.normal(size=(n_a, 1)),
         by=rng.normal(size=(n_y, 1)))

def rnn_forward(X, a0, P):                         # X: (n_x, m, T_x), one slice per step
    a, A, Y = a0, [], []
    for t in range(X.shape[2]):                    # the SAME parameters at every step
        a = np.tanh(P["Waa"] @ a + P["Wax"] @ X[:, :, t] + P["ba"])
        A.append(a);  Y.append(softmax(P["Wya"] @ a + P["by"]))
    return np.stack(A, 2), np.stack(Y, 2)

X = rng.normal(size=(n_x, m, T));  a0 = np.zeros((n_a, m))
A, Y = rnn_forward(X, a0, P)
print("a:", A.shape, " yhat:", Y.shape, " each yhat sums to 1:", np.allclose(Y.sum(0), 1))

Wa = np.hstack([P["Waa"], P["Wax"]])               # Ng's [Waa | Wax]
first = np.tanh(Wa @ np.vstack([a0, X[:, :, 0]]) + P["ba"])
print("Wa:", Wa.shape, " stacked form equals split form:", np.allclose(first, A[:, :, 0]))
print("parameters:", sum(v.size for v in P.values()), "for T = 4, and also for T =",
      rnn_forward(rng.normal(size=(n_x, m, 400)), a0, P)[0].shape[2])

# Teacher forcing against free running: learn x<t+1> = R x<t> from noisy pairs
th = 0.3;  R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
S = rng.normal(size=(2, 40));  N = R @ S + 0.1 * rng.normal(size=(2, 40))
Rhat = N @ S.T @ np.linalg.inv(S @ S.T)            # one-step maximum likelihood
true = [np.array([1., 0.])]
for _ in range(100): true.append(R @ true[-1])
free = [true[0]]
for _ in range(100): free.append(Rhat @ free[-1])
print("step   error, true history fed in   error, own output fed in")
for k in (1, 10, 50, 100):
    print(f"{k:4d}   {np.linalg.norm(Rhat @ true[k-1] - true[k]):18.4f}"
          f"   {np.linalg.norm(free[k] - true[k]):24.4f}")
```

```text
a: (5, 10, 4)  yhat: (2, 10, 4)  each yhat sums to 1: True
Wa: (5, 8)  stacked form equals split form: True
parameters: 57 for T = 4, and also for T = 400
step   error, true history fed in   error, own output fed in
   1               0.0027                     0.0027
  10               0.0183                     0.1970
  50               0.0377                     0.8112
 100               0.0451                     1.2054
```

57 parameters, for four steps or for four hundred. The last table shows the same model in two lives. With the true history as input, its error stays small even at step 100 (the small growth has a reason: noise in training made $\hat{\mathbf R}$ shrink a little, and the errors are measured along the true orbit). Fed with its own output, the error after 50 steps is twenty times larger, and after 100 steps larger than the radius of the circle: the model is on the wrong side. *A model with an excellent one-step error can be useless as a generator.*

### Step 5 — Cross-book synthesis

| Topic | Goodfellow et al. | Ng (C5 W1) | Mitchell §4.8.3 | Nielsen Ch. 6 |
|---|---|---|---|---|
| Motivation | a compact, shared representation of $g^{\langle t\rangle}(\mathbf x^{\langle t\rangle},\dots,\mathbf x^{\langle1\rangle})$ | dense nets fail on lengths and on sharing | tomorrow's stock price from today's data *and* a longer past | networks with "some notion of dynamic change over time" |
| Architecture | three patterns: hidden→hidden, output→hidden, many-to-one | five input–output shapes | one *context unit* with $c(t)=b(t-1)$ | described in words only |
| Probability | full treatment as a graphical model | $P(y^{\langle t\rangle}\mid\text{past})$, product rule | — | — |
| Teacher forcing | derived from maximum likelihood | used, seldom named | — | — |
| Best for | *why* | *how* | the idea in one page, already in 1997 | a map for the curious |

One historical detail deserves a note. Mitchell unfolds the network, trains the copies as if their weights were *independent*, and then uses the **mean** of the copies as the final recurrent weight. Today we keep the weights tied from the start and **add** the gradients of all copies. P10.2 shows why the sum is the exact answer.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Shuffling the wrong thing.** Shuffle *sequences*, never the steps inside one.
> - **Averaging over padding.** If you pad short sentences with zeros, mask those steps out of the loss. Otherwise the network earns applause for predicting nothing.
> - **Off by one.** In a language model the target of step $t$ is the input of step $t+1$. If the input at step $t$ already contains the target, your loss will be wonderfully low, and your model worthless.
> - **Confusing teacher forcing with the test situation.** Report the free-running error if the product runs free.

Check yourself.

> [!CHECKPOINT]
>
> 1. An RNN has $n_x=50$, $n_a=20$, $n_y=3$. How many parameters does it have, and how many for sequences twice as long? *($20\cdot50+20\cdot20+3\cdot20+20+3=1483$. The same.)*
> 2. A Markov chain and an RNN both avoid the $O(k^\tau)$ table. What does each give up? *(The chain gives up dependencies: it deletes edges. The RNN gives up freedom of the function: it shares parameters and assumes stationarity.)*
> 3. Why can a network with output-to-hidden recurrence only be trained in parallel over time? *(With teacher forcing, the input of step $t$ is the true $\mathbf y^{\langle t-1\rangle}$, which we already know. No step waits for another one.)*
> 4. "Is this sentence rude?" Which shape? And "mark the rude words"? *(Many-to-one; many-to-many, aligned.)*

---

## P10.2 — Backpropagation Through Time and the Illness of Gradients

### Step 1 — Intuition

Whisper a sentence into the ear of your neighbour, who whispers it to the next one, and so on through fifty people. If each person loses 10% of the message, the last one hears $0.9^{50}=0.5\%$ of it. If each exaggerates by 10%, the last one hears a scream, $1.1^{50}=117$.

Between "nothing" and "scream" there is only the exact value 1. That is the trouble with recurrent networks. Part 8 had the same trouble with depth. But there every layer had its *own* matrix, and good and bad luck could cancel. Here **the same matrix** is applied every time. There is no luck.

> [!INTUITION]
> Learning over time means sending the blame backwards: *"the error at step 50 is your fault, step 3."* The message passes 47 relay stations, all of the same kind. If the station weakens messages, step 3 never learns that it did something wrong. The network can *in principle* remember; nobody ever tells it to.

### Step 2 — Visual mental model

Take the unfolded graph of P10.1 and turn the arrows around.

```text
        L<1>             L<2>             L<3>
         |                |                |          each step adds its own error
         v                v                v
  <---[a<1>] <--J<2>-- [a<2>] <--J<3>-- [a<3>]        J<t> = diag(1 - a<t>^2) Waa
         |                |                |
         +-------> dWaa <-+-------> dWaa <-+          contributions are SUMMED
```

The blame of $\mathcal L^{\langle3\rangle}$ reaches $\mathbf a^{\langle1\rangle}$ after two multiplications. For $\mathcal L^{\langle50\rangle}$ it takes 49. And the loss landscape that results looks like Goodfellow's Figure 10.17: wide plains, where the gradient is nearly zero, and suddenly a **cliff**, where it is enormous.

### Step 3 — Full development

#### BPTT: the exact equations

BPTT is not a new algorithm. It is backpropagation (P7.4) on the unfolded graph. We walk through the nodes in reverse order and collect, at each node, the gradients of all its children.

**The outputs.** For softmax with cross-entropy, as always,

$$
\frac{\partial\mathcal L}{\partial\mathbf o^{\langle t\rangle}}=\hat{\mathbf y}^{\langle t\rangle}-\mathbf y^{\langle t\rangle}.
$$

**The last state** has only one child, its own output:

$$
\boldsymbol\delta_a^{\langle T\rangle}\equiv\frac{\partial\mathcal L}{\partial\mathbf a^{\langle T\rangle}}=\mathbf W_{ya}^\top(\hat{\mathbf y}^{\langle T\rangle}-\mathbf y^{\langle T\rangle}).
$$

**Every other state** has two children: its output $\mathbf o^{\langle t\rangle}$ and the next state $\mathbf a^{\langle t+1\rangle}$. The next state is $\tanh(\mathbf W_{aa}\mathbf a^{\langle t\rangle}+\dots)$, so its Jacobian is

$$
\mathbf J^{\langle t+1\rangle}=\frac{\partial\mathbf a^{\langle t+1\rangle}}{\partial\mathbf a^{\langle t\rangle}}=\mathrm{diag}\big(1-(\mathbf a^{\langle t+1\rangle})^2\big)\,\mathbf W_{aa},
$$

and a gradient passes a Jacobian backwards through its transpose:

$$
\boxed{\;\boldsymbol\delta_a^{\langle t\rangle}=\mathbf W_{ya}^\top(\hat{\mathbf y}^{\langle t\rangle}-\mathbf y^{\langle t\rangle})+\mathbf W_{aa}^\top\,\mathrm{diag}\big(1-(\mathbf a^{\langle t+1\rangle})^2\big)\,\boldsymbol\delta_a^{\langle t+1\rangle}\;}
$$

> [!NOTE]
> Goodfellow's equation (10.21) prints the last term as $\boldsymbol W^\top(\nabla_{\boldsymbol h^{(t+1)}}L)\,\mathrm{diag}(\dots)$. The gradient is a column of length $n$, and a column times an $n\times n$ matrix is not defined. The diagonal matrix must stand *between* $\boldsymbol W^\top$ and the gradient, as in our box. Block 2 checks our version against finite differences.

**The parameters.** Here is the one new thought. $\mathbf W_{aa}$ appears in the graph $T$ times. Pretend for a moment that there are $T$ separate copies $\mathbf W_{aa}^{\langle1\rangle},\dots,\mathbf W_{aa}^{\langle T\rangle}$, all with the same value. Moving the real $\mathbf W_{aa}$ moves all copies at once, so by the chain rule the total effect is the **sum** of the effects. With $\boldsymbol\delta_z^{\langle t\rangle}=(1-(\mathbf a^{\langle t\rangle})^2)\odot\boldsymbol\delta_a^{\langle t\rangle}$:

$$
\boxed{\;
\begin{aligned}
\frac{\partial\mathcal L}{\partial\mathbf W_{aa}}&=\sum_t\boldsymbol\delta_z^{\langle t\rangle}\,\mathbf a^{\langle t-1\rangle\top},&
\frac{\partial\mathcal L}{\partial\mathbf W_{ax}}&=\sum_t\boldsymbol\delta_z^{\langle t\rangle}\,\mathbf x^{\langle t\rangle\top},&
\frac{\partial\mathcal L}{\partial\mathbf b_a}&=\sum_t\boldsymbol\delta_z^{\langle t\rangle},\\
\frac{\partial\mathcal L}{\partial\mathbf W_{ya}}&=\sum_t(\hat{\mathbf y}^{\langle t\rangle}-\mathbf y^{\langle t\rangle})\,\mathbf a^{\langle t\rangle\top},&
\frac{\partial\mathcal L}{\partial\mathbf b_y}&=\sum_t(\hat{\mathbf y}^{\langle t\rangle}-\mathbf y^{\langle t\rangle}).
\end{aligned}\;}
$$

**By hand.** One linear unit, $a^{\langle t\rangle}=wa^{\langle t-1\rangle}+x^{\langle t\rangle}$, input $(1,0,0)$, target 1 at the end, $\mathcal L=\frac12(a^{\langle3\rangle}-1)^2$, $w=0.5$.

- Forward: $a^{\langle1\rangle}=1$, $a^{\langle2\rangle}=0.5$, $a^{\langle3\rangle}=0.25$.
- Backward: $\delta^{\langle3\rangle}=0.25-1=-0.75$, $\delta^{\langle2\rangle}=w\delta^{\langle3\rangle}=-0.375$.
- Contributions $\delta^{\langle t\rangle}a^{\langle t-1\rangle}$: step 3 gives $-0.75\cdot0.5=-0.375$; step 2 gives $-0.375\cdot1=-0.375$; step 1 gives $\delta^{\langle1\rangle}\cdot0=0$.
- Sum: $-0.75$.

Check it directly: $a^{\langle3\rangle}=w^2$, so $\mathcal L=\frac12(w^2-1)^2$ and $\mathcal L'=(w^2-1)\,2w=-0.75\cdot1=-0.75$ ✓. The average of the copies would have given a third of the truth.

#### The product that makes gradients vanish or explode

This is the first half of the exit test. Go from step $T$ back to step $k$:

$$
\frac{\partial\mathbf a^{\langle T\rangle}}{\partial\mathbf a^{\langle k\rangle}}=\prod_{t=k+1}^{T}\mathbf J^{\langle t\rangle}=\prod_{t=k+1}^{T}\mathrm{diag}\big(1-(\mathbf a^{\langle t\rangle})^2\big)\,\mathbf W_{aa}
$$

(later steps to the left). *This is the guilty product.* First take the tanh away. Then it is simply $\mathbf W_{aa}^{\,T-k}$. If $\mathbf W_{aa}=\mathbf V\,\mathrm{diag}(\boldsymbol\lambda)\,\mathbf V^{-1}$,

$$
\mathbf W_{aa}^{\,n}=\mathbf V\,\mathrm{diag}(\lambda_1^n,\dots,\lambda_d^n)\,\mathbf V^{-1}.
$$

- $|\lambda_i|\lt1$: the component along $\mathbf v_i$ dies exponentially: **vanishing**.
- $|\lambda_i|\gt1$: it grows exponentially: **exploding**.
- After many steps, everything that does not lie along the largest eigenvector is gone.

With the tanh, each factor also contains $1-a^2\le1$, which can only shrink. This gives a clean **sufficient condition for vanishing**. Norms multiply, so if $\lVert\mathbf W_{aa}\rVert_2=s$ (largest singular value),

$$
\left\lVert\frac{\partial\mathbf a^{\langle T\rangle}}{\partial\mathbf a^{\langle k\rangle}}\right\rVert_2\le\prod_t\big\lVert\mathrm{diag}(1-(\mathbf a^{\langle t\rangle})^2)\big\rVert_2\,\lVert\mathbf W_{aa}\rVert_2\le s^{\,T-k}.
$$

If $s\lt1$, vanishing is *certain*. For explosion, $s\gt1$ is necessary but not sufficient.

**And you cannot simply avoid the bad region.** To store a bit safely against noise, the state must sit in a valley from which small pushes do not remove it. In such a stable valley the map contracts, so the Jacobian has norm below one, so the gradient vanishes. *Whenever the network can remember robustly, the gradient of long-term interactions is exponentially smaller than that of short-term ones* (Goodfellow §10.7). It is not zero. But it is hidden under the smallest fluctuations of the short-term part. In the experiments he cites (Bengio et al.), simple RNNs trained by SGD had almost no chance already at spans of 10 to 20 steps.

> [!TEACHER]
> Be precise about what vanishes. The *total* gradient $\partial\mathcal L/\partial\mathbf W_{aa}$ is a sum over all pairs of steps. Its short-range terms are perfectly healthy. The network trains, the loss goes down, everything looks fine. Only the long-range terms are missing. This illness has no fever. Explosion is the opposite: rare, loud, and easy to cure.

#### Clipping: the cure for explosion

The Week 1 quiz describes a training run in which weights and activations become `NaN` and asks for the cause: exploding gradients. The cure is one line. If the gradient is too long, keep its direction and cut its length:

$$
\boxed{\;\text{if }\lVert\mathbf g\rVert\gt v:\qquad\mathbf g\leftarrow v\,\frac{\mathbf g}{\lVert\mathbf g\rVert}\;}
$$

Here $\mathbf g$ contains *all* parameters, stacked together. This is **norm clipping** (Pascanu et al.). The Dinosaur lab uses the other version, **element-wise clipping**: every component is cut to $[-N,N]$ on its own. It changes the direction of the step. In practice both work. Even a random step of moderate size, taken when the gradient is above the threshold, works nearly as well (Goodfellow §10.11.1): the point is to get away from the unstable place.

Why does cutting help? The gradient promises a decrease only for an *infinitely small* step. On the wall of a cliff the promise expires after a hair's breadth. The gradient's direction is information. Its length is an accident.

A subtlety. With mini-batches, the clipped gradient is no longer an unbiased estimate: large gradients of rare examples are cut before they enter the average. We accept this little dishonesty.

**Clipping does nothing against vanishing.** You cannot multiply zero into a message. For that we need a different architecture, or one of the following tricks.

#### Four ways to live with long memories

**1. Do not learn the recurrence at all: echo state networks.** If $\mathbf W_{aa}$ is so hard to train, fix it at random and learn only the output weights. With a squared error, that is linear regression: no BPTT, no local minima. Call the fixed recurrent part a **reservoir**: it turns the history of the input into a rich vector of echoes, and the read-out picks what it needs. (The family is called *reservoir computing*; the variant with spiking neurons is the *liquid state machine*. You know the idea from P2.1: fixed basis functions, linear weights. Here the basis functions are random and have a memory.)

How should the random matrix be chosen? Near the edge of stability. The number that matters is the **spectral radius** $\rho$, the largest absolute eigenvalue. In a linear network $\rho\lt1$ makes old inputs fade. With tanh, which itself squeezes, larger values such as $\rho=3$ are used. The trained networks have learned from this: initialize an ordinary RNN with $\rho\approx1.2$, combine it with sparse initialization, and it learns longer memories (Goodfellow §10.8).

> [!PITFALL]
> The book says that when $\rho\lt1$ the linear map is *contractive*, that is, two states come closer in every step. That is true for symmetric (more generally, normal) matrices. In general $\rho\lt1$ promises only that distances shrink *in the end*. Block 3 has a matrix with $\rho=0.9$ that first stretches a vector to nineteen times its length. A contraction needs the largest **singular** value below one.

**2. Leaky units.** Keep a running average, $\mu^{\langle t\rangle}=\alpha\mu^{\langle t-1\rangle}+(1-\alpha)v^{\langle t\rangle}$. You know it from momentum (P8.4). With $\alpha$ near 1 the unit remembers for about $1/(1-\alpha)$ steps. The time constant can be chosen by hand, a different one for each unit, or learned. Look closely at this formula. The LSTM is the same formula with an $\alpha$ that *decides anew at every step*.

**3. Skip connections through time.** Add direct edges from step $t$ to step $t+d$. Gradients now decay with $T/d$ instead of $T$. They can still explode, because ordinary edges remain.

**4. Remove the short connections**, so that some units are *forced* to work on a slow clock, for instance updated only every fourth step.

There is also a regularizer (Pascanu et al.) that asks each step to pass gradients on with undiminished length,

$$
\Omega=\sum_t\left(\frac{\left\lVert\big(\nabla_{\mathbf a^{\langle t\rangle}}\mathcal L\big)^\top\mathbf J^{\langle t\rangle}\right\rVert}{\left\lVert\nabla_{\mathbf a^{\langle t\rangle}}\mathcal L\right\rVert}-1\right)^{2}.
$$

It helps, but with much data the LSTM is better. Let us now see the illness; the real cure comes in P10.3.

### Step 4 — Algorithmic recipe

**Truncated BPTT with clipping**, the standard loop

1. Cut the long text into chunks of, say, 50 to 200 steps.
2. Forward through one chunk, starting from the final state of the previous one.
3. Backward through this chunk only; do not send gradients into the previous chunk. The state passes the border, the blame does not.
4. Compute the norm of the whole gradient. If it is above $v$, rescale. (Typical thresholds: 1 to 10. Plot the norms for a while and put $v$ a little above the usual ones.)
5. Update with Adam or RMSProp.

Cost: time and memory $O(T)$ per chunk. If your loss is `nan`, clip *before* you look for anything else.

First, are the boxed equations right? Never trust a backward pass you have not checked.

```python
# Block 2 — backpropagation through time, by hand and against finite differences
import numpy as np
rng = np.random.default_rng(1)

def forward(P, X, Y):                              # X: list of input ids, Y: list of targets
    a = {-1: np.zeros((n_a, 1))};  p = {};  x = {};  L = 0.
    for t, (i, j) in enumerate(zip(X, Y)):
        x[t] = np.zeros((n_x, 1));  x[t][i] = 1
        a[t] = np.tanh(P["Waa"] @ a[t-1] + P["Wax"] @ x[t] + P["ba"])
        z = P["Wya"] @ a[t] + P["by"]
        p[t] = np.exp(z - z.max());  p[t] /= p[t].sum()
        L -= np.log(p[t][j, 0])
    return L, (x, a, p)

def bptt(P, X, Y, cache):
    x, a, p = cache
    g = {k: np.zeros_like(v) for k, v in P.items()}
    dz_next = np.zeros((n_a, 1))                   # error signal arriving from step t+1
    for t in reversed(range(len(X))):
        dy = p[t].copy();  dy[Y[t]] -= 1                          # yhat - y
        da = P["Wya"].T @ dy + P["Waa"].T @ dz_next               # two children: y<t>, a<t+1>
        dz = (1 - a[t]**2) * da                                   # through the tanh
        g["Wya"] += dy @ a[t].T;    g["by"] += dy
        g["Waa"] += dz @ a[t-1].T;  g["Wax"] += dz @ x[t].T;  g["ba"] += dz
        dz_next = dz
    return g

n_x = n_y = 6;  n_a = 8;  T = 12
P = dict(Waa=rng.normal(size=(n_a, n_a)) * .3, Wax=rng.normal(size=(n_a, n_x)) * .5,
         Wya=rng.normal(size=(n_y, n_a)) * .5, ba=rng.normal(size=(n_a, 1)) * .1,
         by=rng.normal(size=(n_y, 1)) * .1)
X, Y = rng.integers(0, n_x, T), rng.integers(0, n_y, T)
L, cache = forward(P, X, Y);  g = bptt(P, X, Y, cache)
for k in P:
    num = np.zeros_like(P[k])
    for idx in np.ndindex(P[k].shape):
        old = P[k][idx]
        P[k][idx] = old + 1e-5;  up = forward(P, X, Y)[0]
        P[k][idx] = old - 1e-5;  dn = forward(P, X, Y)[0]
        P[k][idx] = old;  num[idx] = (up - dn) / 2e-5
    rel = np.linalg.norm(num - g[k]) / (np.linalg.norm(num) + np.linalg.norm(g[k]))
    print(f"d{k:4s} relative error {rel:.1e}")

# the hand example: a<t> = w a<t-1> + x<t>, x = (1,0,0), L = (a<3> - 1)^2 / 2, w = 0.5
w = 0.5;  a1, a2, a3 = 1.0, w, w * w;  d3 = a3 - 1;  d2 = w * d3;  d1 = w * d2
print("hand example: contributions", (d3 * a2, d2 * a1, d1 * 0.), "sum", d3 * a2 + d2 * a1)
```

```text
dWaa  relative error 9.2e-11
dWax  relative error 1.0e-10
dWya  relative error 1.2e-10
dba   relative error 3.3e-11
dby   relative error 3.8e-11
hand example: contributions (-0.375, -0.375, -0.0) sum -0.75
```

Agreement to ten digits, and the hand example comes out as computed. Now the pathology.

```python
# Block 3 — why gradients vanish or explode, and what clipping does about the second
import numpy as np
rng = np.random.default_rng(2)
n = 50;  G = rng.normal(size=(n, n));  G /= np.abs(np.linalg.eigvals(G)).max()   # rho = 1
S = (G + G.T) / 2;  S /= np.abs(np.linalg.eigvalsh(S)).max()
print("||J^T||_2 for a symmetric W, linear RNN     T=10       T=50      T=100")
for rho in (0.9, 1.0, 1.1):
    v = [np.linalg.norm(np.linalg.matrix_power(rho * S, T), 2) for T in (10, 50, 100)]
    print(f"  rho = {rho:3.1f}                         " + "".join(f"{q:11.2e}" for q in v))

print("\ntanh RNN driven by noise: ||d a<T> / d a<0>||_2")
for rho in (0.9, 1.5, 3.0):
    W = rho * G;  a = np.zeros(n);  J = np.eye(n);  out = []
    for t in range(1, 101):
        a = np.tanh(W @ a + 0.5 * rng.normal(size=n))
        J = (1 - a**2)[:, None] * W @ J            # diag(1 - a^2) Waa
        if t in (10, 50, 100): out.append(np.linalg.norm(J, 2))
    print(f"  rho = {rho:3.1f}   mean (1 - a^2) = {np.mean(1 - a**2):.2f}  "
          + "".join(f"{q:11.2e}" for q in out))

# spectral radius below one does NOT mean every step shrinks the vector
W = np.array([[0.9, 5.0], [0.0, 0.9]]);  h = np.array([0., 1.]);  path = [1.0]
for _ in range(100): h = W @ h;  path.append(float(np.linalg.norm(h)))
print("\nnon-normal W, rho = 0.9: ||h|| at t = 0, 1, 9, 100:",
      [round(path[t], 3) for t in (0, 1, 9, 100)])

# the cliff: h<t> = w sigmoid(h<t-1>) + b, 50 steps, loss (h<50> - 0.7)^2
def loss_grad(w, b, T=50):
    h, dw, db = 0.5, 0., 0.
    for _ in range(T):
        s = 1 / (1 + np.exp(-h));  k = w * s * (1 - s)
        h, dw, db = w * s + b, s + k * dw, 1 + k * db
    return (h - 0.7)**2, 2 * (h - 0.7) * np.array([dw, db])
w, lo, hi = 6.0, -4.0, -3.0                        # find the b where h<50> jumps
for _ in range(60):
    mid = (lo + hi) / 2
    lo, hi = (lo, mid) if loss_grad(w, mid)[0] < loss_grad(w, lo)[0] * .5 or \
             loss_grad(w, mid)[0] > loss_grad(w, lo)[0] * 2 else (mid, hi)
print(f"\ncliff at w = 6, b = {lo:.6f};  learning rate 0.05, clipping threshold 1")
print("distance to the cliff     ||g||    step without clipping   step with clipping")
for d in (1e-1, 1e-3, 1e-5, 1e-7):
    s = np.linalg.norm(loss_grad(w, lo + d)[1])
    print(f"      {d:.0e}         {s:10.2e} {0.05 * s:16.2e} {0.05 * min(s, 1):22.2e}")
```

```text
||J^T||_2 for a symmetric W, linear RNN     T=10       T=50      T=100
  rho = 0.9                            3.49e-01   5.15e-03   2.66e-05
  rho = 1.0                            1.00e+00   1.00e+00   1.00e+00
  rho = 1.1                            2.59e+00   1.17e+02   1.38e+04

tanh RNN driven by noise: ||d a<T> / d a<0>||_2
  rho = 0.9   mean (1 - a^2) = 0.73     6.74e-02   1.41e-08   2.02e-17
  rho = 1.5   mean (1 - a^2) = 0.53     2.13e+00   3.32e-02   1.25e-04
  rho = 3.0   mean (1 - a^2) = 0.30     1.69e+02   1.17e+06   9.94e+10

non-normal W, rho = 0.9: ||h|| at t = 0, 1, 9, 100: [1.0, 5.08, 19.375, 0.015]

cliff at w = 6, b = -3.234756;  learning rate 0.05, clipping threshold 1
distance to the cliff     ||g||    step without clipping   step with clipping
      1e-01           8.56e+00         4.28e-01               5.00e-02
      1e-03           8.92e+00         4.46e-01               5.00e-02
      1e-05           4.74e+01         2.37e+00               5.00e-02
      1e-07           8.30e+06         4.15e+05               5.00e-02
```

Read it slowly; there are four lessons.

- **Linear.** $0.9^{100}=2.7\cdot10^{-5}$ and $1.1^{100}=1.4\cdot10^{4}$. Exactly the theory.
- **Tanh.** With $\rho=0.9$ the gradient after 100 steps is $10^{-17}$, far below the linear value, because every step also multiplies by $1-a^2\approx0.73$. Even $\rho=1.5$ vanishes. With $\rho=3$ it explodes, *although* the units are partly saturated (mean slope 0.30).
- **Non-normal.** $\rho=0.9$, and yet the vector grows from 1 to 19.4 in nine steps before it dies.
- **The cliff.** A single recurrent unit, 50 steps. Between "the state settles low" and "the state settles high" lies a wall. At a distance of $10^{-7}$ from it the gradient is eight million, and one ordinary step with learning rate 0.05 throws the parameters 415,000 units away. With clipping the step has length 0.05. Note also how *narrow* the wall is: at a distance of $10^{-3}$ you do not notice anything. You can train for hours and hit it once.

And the reservoir. We ask a random, untrained network to repeat the input it saw $k$ steps ago. Only a linear read-out is fitted.

```python
# Block 4 — an echo state network: random recurrence, one linear solve
import numpy as np
rng = np.random.default_rng(3)
N, T, wash = 200, 4000, 200
mask = rng.random((N, N)) < 0.1
W0 = rng.normal(size=(N, N)) * mask;  W0 /= np.abs(np.linalg.eigvals(W0)).max()
Win = rng.uniform(-1, 1, N);  u = rng.uniform(-1, 1, T)

def reservoir(rho, scale):
    h, H = np.zeros(N), np.empty((T, N))
    for t in range(T):
        h = np.tanh(rho * W0 @ h + scale * Win * u[t])
        H[t] = h
    return H

def recall(H, delay):                              # R^2 of reading u<t-delay> from h<t>
    idx = np.arange(wash, T);  tr, te = idx[:2800], idx[2800:]
    A = H[tr];  y = u[tr - delay]
    beta = np.linalg.solve(A.T @ A + 1e-8 * np.eye(N), A.T @ y)     # the only training
    return np.corrcoef(H[te] @ beta, u[te - delay])[0, 1]**2

print("R^2 of recalling the input k steps back         total memory")
print("  rho   input scale   k=1    k=5   k=10   k=20   k=40   (sum, k = 1..100)")
for rho, sc in ((0.1, .1), (0.5, .1), (0.9, .1), (0.99, .1), (3.0, .1), (3.0, 10.)):
    H = reservoir(rho, sc);  r = [recall(H, k) for k in range(1, 101)]
    print(f" {rho:4.2f}   {sc:8.1f}   " +
          "".join(f"{r[k-1]:7.2f}" for k in (1, 5, 10, 20, 40))
          + f"{sum(r):12.1f}")
```

```text
R^2 of recalling the input k steps back         total memory
  rho   input scale   k=1    k=5   k=10   k=20   k=40   (sum, k = 1..100)
 0.10        0.1      1.00   1.00   0.00   0.00   0.00         5.2
 0.50        0.1      1.00   1.00   1.00   0.00   0.00        16.0
 0.90        0.1      1.00   1.00   1.00   1.00   0.29        37.2
 0.99        0.1      1.00   1.00   1.00   0.98   0.59        43.8
 3.00        0.1      0.01   0.00   0.00   0.00   0.00         0.1
 3.00       10.0      0.97   0.46   0.00   0.00   0.00         4.4
```

The reservoir with $\rho=0.99$ still knows the input of twenty steps ago almost perfectly, and nothing in it was trained except 200 output weights. With $\rho=0.1$ it knows five steps. So "near the edge of stability" is good advice.

And $\rho=3$? With a small input this network does not listen: it is chaotic and makes its own noise, so old inputs cannot be recovered. With strong input, the tanh units are driven into their flat parts, and the network follows the input again, though not for long. So the book's $\rho=3$ is not a universal recipe. The product of $\rho$ *and the slope of the tanh* must be near one, and the slope depends on how strong your input is.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow et al. | Ng | Nielsen |
|---|---|---|---|
| BPTT | complete node-by-node derivation, §10.2.2 | a picture with red arrows, equations in the optional lab | "straightforward modifications" of backpropagation |
| Vanishing | power method and eigenvalues; storing needs contraction, §10.7 | "the cat … was" | same product as in his Ch. 5, now also in time |
| Exploding | cliffs, clipping, bias of clipping, §10.11 | `NaN`; clip | — |
| ESNs, leaky units, skips | §10.8–10.9 | — | — |
| Information-flow regularizer | (10.52) | — | — |

Nielsen's remark is the most economical: an unstable gradient in a deep network comes from a product of many terms, one per layer. An RNN is a network with one layer per time step. So of course.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **"My RNN trains, so its gradients are fine."** Short-range gradients are. Test long memory with a task that *needs* it, as Block 6 does.
> - **Clipping each matrix separately** changes the direction. For norm clipping, compute one norm over all parameters.
> - **Clipping after the optimizer.** Clip the gradient, then give it to Adam.
> - **A clip that is always active.** If 95% of your steps are clipped, the threshold is your real learning rate. Raise it, or lower the learning rate openly.
> - **Forgetting to cut the graph** between chunks in truncated BPTT. Memory then grows until the machine stops.

Check yourself.

> [!CHECKPOINT]
>
> 1. Write down the product that makes the gradient vanish. *($\prod_t\mathrm{diag}(1-(\mathbf a^{\langle t\rangle})^2)\,\mathbf W_{aa}$: the same matrix $T-k$ times, with factors at most 1 between.)*
> 2. $\mathbf W_{aa}$ is orthogonal and there is no activation function. What happens to the length of the gradient? *(Nothing. All singular values are 1. With tanh it would still shrink.)*
> 3. Why does the sum over time, and not the mean, give the derivative for a shared weight? *(A change of the shared weight changes all copies at once. The total differential adds the effects.)*
> 4. Clipping at $v=5$; $\mathbf g=(6,8)$. New gradient with norm clipping? With element-wise clipping at 5? *($(3,4)$, the same direction. $(5,5)$, a different direction.)*

---

## P10.3 — Gated Memory: GRU and LSTM

### Step 1 — Intuition

The plain RNN has a whiteboard, and a strange habit: after every word it wipes the *whole* board and writes a new summary from what it remembers. To keep one bit for fifty words, it must copy that bit correctly fifty times. Copies of copies fade.

What would you do? You would leave the bit on the board, and touch only the parts that need changing.

> [!INTUITION]
> *"The cat, which already ate …, was full."*
>
> A gated unit has a **memory cell** $c$. At "cat" it writes $c=1$ (singular). For every word of the long clause a **gate** says: *do not touch*. At "was" it reads $c$, uses it, and may then forget it.
>
> The secret is one symbol: a **plus sign**. A plain RNN computes *new = f(matrix × old)*. A gated unit computes *new = old + change*. A sum passes gradients on unchanged. A product does not. It is the same discovery as the skip connection of ResNet (Part 9), made eighteen years earlier, over time instead of depth.

### Step 2 — Visual mental model

![LSTM Constant Error Carousel and Transformer Self-Attention Weight Matrix](figures/fig22_lstm_and_attention.png)

Look at **panel A** now, and keep panel B for P10.9.

The green line at the top is the **highway** of the cell state $c$. Follow it with your finger from left to right. Only two things happen to it. At the red $\times$ it is multiplied by the **forget gate** (a number between 0 and 1 for each component). At the blue $+$ something new is added: the candidate $\tilde c$, dosed by the **update gate**. There is no matrix and no tanh on the green line. That is why the gradient can travel back along it. The bottom line is the ordinary hidden state $a$: a filtered look at the cell, let out by the **output gate**.

### Step 3 — Full development

#### The simplified GRU: one gate

Start small (Cho et al. 2014; Ng introduces it in this order). The unit has a memory $\mathbf c^{\langle t\rangle}$, which here is also its output, $\mathbf a^{\langle t\rangle}=\mathbf c^{\langle t\rangle}$.

$$
\begin{aligned}
\tilde{\mathbf c}^{\langle t\rangle}&=\tanh(\mathbf W_c[\mathbf c^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_c) &&\text{a proposal}\\
\Gamma_u&=\sigma(\mathbf W_u[\mathbf c^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_u) &&\text{a decision}\\
\mathbf c^{\langle t\rangle}&=\Gamma_u\odot\tilde{\mathbf c}^{\langle t\rangle}+(1-\Gamma_u)\odot\mathbf c^{\langle t-1\rangle} &&\text{the update}
\end{aligned}
$$

If $\Gamma_u=0$, then $\mathbf c^{\langle t\rangle}=\mathbf c^{\langle t-1\rangle}$, exactly. The memory stays, and $\partial c^{\langle t\rangle}/\partial c^{\langle t-1\rangle}=1$. And the sigmoid can come very near to zero easily: a pre-activation of $-15$ gives $3\cdot10^{-7}$. So "do nothing" is easy to learn. For a plain RNN, "do nothing" would mean $\tanh(\mathbf W\mathbf a)=\mathbf a$, which is nearly impossible.

$\Gamma_u$ is a **vector**, with one entry for each memory component. Some components can hold the subject's number while others follow the topic. (Quiz: with 100 hidden units, what is the dimension of $\Gamma_u$? 100.)

#### The full GRU: two gates

Add a **relevance gate** (others say *reset gate*), which decides how much of the old memory is used to form the proposal:

$$
\boxed{\;
\begin{aligned}
\Gamma_r&=\sigma(\mathbf W_r[\mathbf c^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_r)\\
\Gamma_u&=\sigma(\mathbf W_u[\mathbf c^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_u)\\
\tilde{\mathbf c}^{\langle t\rangle}&=\tanh(\mathbf W_c[\Gamma_r\odot\mathbf c^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_c)\\
\mathbf c^{\langle t\rangle}&=\Gamma_u\odot\tilde{\mathbf c}^{\langle t\rangle}+(1-\Gamma_u)\odot\mathbf c^{\langle t-1\rangle},\qquad\mathbf a^{\langle t\rangle}=\mathbf c^{\langle t\rangle}
\end{aligned}\;}
$$

With $\Gamma_r\approx0$ the proposal ignores the past: a fresh start, useful at a full stop.

**Which gate is the important one?** The quiz has two colleagues who simplify the GRU. Alice removes the update gate, Betty removes the relevance gate. Betty's network can still learn long memories: whenever $\Gamma_u\approx0$, the memory and its gradient pass through untouched. Alice has cut the highway.

#### The LSTM: three gates and a separate cell

The LSTM is older (Hochreiter and Schmidhuber 1997) and more general. Two differences from the GRU: keeping and writing get **separate** gates, and the cell $\mathbf c$ is separate from the visible state $\mathbf a$.

$$
\boxed{\;
\begin{aligned}
\Gamma_f^{\langle t\rangle}&=\sigma(\mathbf W_f[\mathbf a^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_f) &&\text{forget: what to keep}\\
\Gamma_u^{\langle t\rangle}&=\sigma(\mathbf W_u[\mathbf a^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_u) &&\text{update: what to write}\\
\tilde{\mathbf c}^{\langle t\rangle}&=\tanh(\mathbf W_c[\mathbf a^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_c) &&\text{candidate}\\
\mathbf c^{\langle t\rangle}&=\Gamma_f^{\langle t\rangle}\odot\mathbf c^{\langle t-1\rangle}+\Gamma_u^{\langle t\rangle}\odot\tilde{\mathbf c}^{\langle t\rangle} &&\text{the cell}\\
\Gamma_o^{\langle t\rangle}&=\sigma(\mathbf W_o[\mathbf a^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_o) &&\text{output: what to show}\\
\mathbf a^{\langle t\rangle}&=\Gamma_o^{\langle t\rangle}\odot\tanh(\mathbf c^{\langle t\rangle})
\end{aligned}\;}
$$

Careful with the name. A forget gate of **1** means *keep everything*. It should be called the "remember gate".

In the GRU, writing and keeping are coupled: $\Gamma_u$ and $1-\Gamma_u$ do what $\Gamma_u$ and $\Gamma_f$ do in the LSTM (another quiz question). An LSTM cell can keep the old value *and* add to it. So it can **count**. A GRU's state is always an average of values in $(-1,1)$ and cannot leave this interval.

**Peephole connections.** In a common variant the gates also see the old cell $\mathbf c^{\langle t-1\rangle}$, each gate component only its *own* cell component (a diagonal matrix).

**One step by hand.** One unit, with $c^{\langle t-1\rangle}=2$, $\Gamma_f=0.9$, $\Gamma_u=0.1$, $\tilde c=-0.5$, $\Gamma_o=0.5$.

$$
c^{\langle t\rangle}=0.9\cdot2+0.1\cdot(-0.5)=1.75,\qquad a^{\langle t\rangle}=0.5\cdot\tanh(1.75)=0.471 .
$$

#### Why the gradient survives: the constant error carousel

The second half of the exit test's first question. Differentiate the cell along the green line, treating the gates as given:

$$
\boxed{\;\frac{\partial\mathbf c^{\langle t\rangle}}{\partial\mathbf c^{\langle t-1\rangle}}=\mathrm{diag}\big(\Gamma_f^{\langle t\rangle}\big),\qquad
\frac{\partial\mathbf c^{\langle T\rangle}}{\partial\mathbf c^{\langle k\rangle}}=\mathrm{diag}\Big(\prod_{t=k+1}^{T}\Gamma_f^{\langle t\rangle}\Big)\;}
$$

Put it next to the guilty product of P10.2:

| | plain RNN | LSTM, along the cell |
|---|---|---|
| one step | $\mathrm{diag}(1-\mathbf a^2)\,\mathbf W_{aa}$ | $\mathrm{diag}(\Gamma_f)$ |
| fixed or flexible? | the same $\mathbf W_{aa}$ at every step | a new decision at every step, from the data |
| mixing | components are mixed by a matrix | each component travels alone |
| activation slope | always $\le1$, often much smaller | none |
| can it be exactly 1 for long? | only by accident | yes: open the gate |

With $\Gamma_f=1$ the error rides through time without loss, like a horse on a carousel. Hence the name **constant error carousel** (CEC).

Honesty requires three remarks.

1. The gates and the candidate depend on $\mathbf a^{\langle t-1\rangle}$, which depends on $\mathbf c^{\langle t-1\rangle}$. So there are *additional* paths, and they contain weight matrices. They can vanish without harm, since the highway remains. But they can also **explode**. LSTMs still need clipping.
2. If the network *decides* to forget ($\Gamma_f\approx0$), the gradient is cut. That is correct: what was forgotten had no influence.
3. In the original 1997 paper there was **no forget gate**. The self-loop had the fixed weight 1. Gers et al. (2000) added the gate, because a memory that can never be emptied overflows.

**Initialize $\mathbf b_f$ to a positive number.** With $\mathbf b_f=0$, the gate starts near $\sigma(0)=0.5$, and after 60 steps the gradient has the factor $0.5^{60}\approx10^{-18}$. We are back in P10.2! Jozefowicz et al. (2015), who tested very many architectures, found that a bias of 1 makes the LSTM as strong as the best variants they knew. For really long memories even that is little: $\sigma(1)^{60}=0.73^{60}\approx7\cdot10^{-9}$, whereas $\sigma(3)^{60}=0.95^{60}\approx0.05$. Block 6 tests these three numbers.

#### LSTM_cell_backward, step by step

Here is the backward pass of one cell, as in the optional part of the lab, but with every reason stated. We know $d\mathbf a\equiv\partial\mathcal L/\partial\mathbf a^{\langle t\rangle}$ and $d\mathbf c\equiv\partial\mathcal L/\partial\mathbf c^{\langle t\rangle}$, where $d\mathbf c$ is, for the moment, only the part that arrives from the *next* cell. Write $\mathbf v=[\mathbf a^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]$, and call $d\mathbf z_f,d\mathbf z_u,d\mathbf z_c,d\mathbf z_o$ the gradients at the *arguments* of the four nonlinearities. (The lab names them $d\Gamma_f$ and so on, although they belong to the pre-activation. A frequent source of confusion.)

**Step 1: complete the cell gradient.** $\mathbf c^{\langle t\rangle}$ influences the loss by two roads: directly into the next cell, and through $\mathbf a^{\langle t\rangle}=\Gamma_o\odot\tanh(\mathbf c^{\langle t\rangle})$. Two roads, so add:

$$
d\mathbf c\leftarrow d\mathbf c+d\mathbf a\odot\Gamma_o\odot\big(1-\tanh^2(\mathbf c^{\langle t\rangle})\big).
$$

**Step 2: the four pre-activations.** Each is (gradient at the product) × (the partner in the product) × (the derivative of the nonlinearity). Recall $\sigma'=\sigma(1-\sigma)$ and $\tanh'=1-\tanh^2$.

$$
\begin{aligned}
d\mathbf z_o&=d\mathbf a\odot\tanh(\mathbf c^{\langle t\rangle})\odot\Gamma_o\odot(1-\Gamma_o)\\
d\mathbf z_u&=d\mathbf c\odot\tilde{\mathbf c}^{\langle t\rangle}\odot\Gamma_u\odot(1-\Gamma_u)\\
d\mathbf z_f&=d\mathbf c\odot\mathbf c^{\langle t-1\rangle}\odot\Gamma_f\odot(1-\Gamma_f)\\
d\mathbf z_c&=d\mathbf c\odot\Gamma_u\odot\big(1-(\tilde{\mathbf c}^{\langle t\rangle})^2\big)
\end{aligned}
$$

**Step 3: the parameters.** Each pre-activation is $\mathbf W\mathbf v+\mathbf b$, a dense layer. So for each $k\in\{f,u,c,o\}$, summed over the $m$ columns of the batch:

$$
d\mathbf W_k=d\mathbf z_k\,\mathbf v^\top,\qquad d\mathbf b_k=\sum_{\text{examples}}d\mathbf z_k .
$$

**Step 4: what goes to the previous cell and down to the input.** The vector $\mathbf v$ feeds four layers, so four contributions are added; split the result at position $n_a$:

$$
\begin{bmatrix}d\mathbf a^{\langle t-1\rangle}\\ d\mathbf x^{\langle t\rangle}\end{bmatrix}=\sum_{k\in\{f,u,c,o\}}\mathbf W_k^\top\,d\mathbf z_k,\qquad
\boxed{\;d\mathbf c^{\langle t-1\rangle}=d\mathbf c\odot\Gamma_f\;}
$$

The boxed equation *is* the carousel. No matrix, no slope: only the gate.

**Over the sequence.** Go from $t=T$ down to 1. Before each step, add the loss gradient of that step's own output to $d\mathbf a^{\langle t\rangle}$. Sum all $d\mathbf W_k$ over time.

Our numbers: let $d a=1$ and nothing arrive from the next cell. Then $dc=0.5\,(1-0.941^2)=0.057$, and $dc^{\langle t-1\rangle}=0.9\cdot0.057=0.051$.

#### GRU or LSTM?

| | GRU | LSTM |
|---|---|---|
| gates | 2 | 3 |
| states | $\mathbf c=\mathbf a$ | $\mathbf c$ and $\mathbf a$ |
| parameters | $3\,[n_a(n_a+n_x)+n_a]$ | $4\,[n_a(n_a+n_x)+n_a]$ |
| keep and write | coupled | independent; can count |
| habit | smaller, faster, scales a bit more easily | the proven first choice |

Greff et al. and Jozefowicz et al. compared many variants. None beat both everywhere. The forget gate is the crucial ingredient. If you must choose: LSTM by default, GRU if parameters or time are short. The trigger-word lab uses GRUs, the translation lab an LSTM.

### Step 4 — Algorithmic recipe

1. Stack $\mathbf a^{\langle t-1\rangle}$ on $\mathbf x^{\langle t\rangle}$. Compute the three gates and the candidate, all from the *same* stacked vector.
2. Update the cell. Then compute $\mathbf a^{\langle t\rangle}$ *from the new cell*.
3. Store the cache: $\mathbf a,\mathbf c$, the previous ones, all gates.
4. Backward: steps 1 to 4 above, in this order. Accumulate over $t$.
5. Initialize $\mathbf b_f$ to 1 or more. Clip the gradient norm.

Cost per step: $4n_a(n_a+n_x)$ multiplications, four times the plain RNN.

```python
# Block 5 — LSTM and GRU cells, forward and backward, with a gradient check
import numpy as np
rng = np.random.default_rng(4)
sig = lambda z: 1 / (1 + np.exp(-z))

def lstm_cell_forward(xt, a_prev, c_prev, P):
    v = np.vstack([a_prev, xt])                    # [a<t-1>; x<t>]
    f = sig(P["Wf"] @ v + P["bf"]);  u = sig(P["Wu"] @ v + P["bu"])
    o = sig(P["Wo"] @ v + P["bo"]);  cc = np.tanh(P["Wc"] @ v + P["bc"])
    c = f * c_prev + u * cc;  a = o * np.tanh(c)
    return a, c, (a, c, a_prev, c_prev, f, u, cc, o, v)

def lstm_cell_backward(da, dc, cache, P):
    a, c, a_prev, c_prev, f, u, cc, o, v = cache;  n_a, m = a.shape
    dc = dc + da * o * (1 - np.tanh(c)**2)         # both roads into c<t>
    d = dict(o=da * np.tanh(c) * o * (1 - o),      # d of each gate's pre-activation
             u=dc * cc * u * (1 - u),
             f=dc * c_prev * f * (1 - f),
             c=dc * u * (1 - cc**2))
    g = {}
    for k, dz in d.items():
        g["W" + k] = dz @ v.T;  g["b" + k] = dz.sum(1, keepdims=True)
    dv = sum(P["W" + k].T @ dz for k, dz in d.items())
    return dv[:n_a], dc * f, dv[n_a:], g           # da<t-1>, dc<t-1>, dx<t>, gradients

def gru_step(xt, c_prev, P):
    v = np.vstack([c_prev, xt])
    u = sig(P["Wu"] @ v + P["bu"]);  r = sig(P["Wr"] @ v + P["br"])
    cc = np.tanh(P["Wc"] @ np.vstack([r * c_prev, xt]) + P["bc"])
    return u * cc + (1 - u) * c_prev

n_a, n_x, m, T = 5, 3, 4, 7
P = {}
for k in "fuoc":
    P["W" + k] = rng.normal(size=(n_a, n_a + n_x)) * .5
    P["b" + k] = rng.normal(size=(n_a, 1))
X = rng.normal(size=(T, n_x, m));  target = rng.normal(size=(n_a, m))

def run(P):                                        # loss only at the last step
    a = c = np.zeros((n_a, m));  C = []
    for t in range(T): a, c, k = lstm_cell_forward(X[t], a, c, P);  C.append(k)
    return 0.5 * np.sum((a - target)**2), a, C
L, a, C = run(P)
da, dc = a - target, np.zeros((n_a, m));  G = {k: np.zeros_like(v) for k, v in P.items()}
for t in reversed(range(T)):
    da, dc, dx, g = lstm_cell_backward(da, dc, C[t], P)
    for k in g: G[k] += g[k]
worst = 0
for k in P:
    num = np.zeros_like(P[k])
    for i in np.ndindex(P[k].shape):
        o = P[k][i];  P[k][i] = o + 1e-5;  up = run(P)[0];  P[k][i] = o - 1e-5
        dn = run(P)[0]
        P[k][i] = o;  num[i] = (up - dn) / 2e-5
    size = np.linalg.norm(num) + np.linalg.norm(G[k])
    worst = max(worst, np.linalg.norm(num - G[k]) / size)
print("LSTM, 7 steps: worst relative gradient error over 8 parameter arrays: %.1e" % worst)

count = lambda gates, n_a, n_x: gates * (n_a * (n_a + n_x) + n_a)
print("parameters, n_a = 100, n_x = 100:  RNN %d   GRU %d   LSTM %d"
      % tuple(count(k, 100, 100) for k in (1, 3, 4)))

# a GRU whose update gate is almost shut keeps its memory
Q = {k: rng.normal(size=(1, 2)) for k in ("Wu", "Wr", "Wc")};  Q |= dict(br=0., bc=0.)
for bu in (0., -4., -10.):
    c = np.array([[0.8]])
    for t in range(100): c = gru_step(rng.normal(size=(1, 1)) * .1, c, Q | dict(bu=bu))
    print(f"GRU, update bias {bu:5.1f}: c<0> = 0.800, after 100 steps c = {c[0, 0]:+.3f}")
```

```text
LSTM, 7 steps: worst relative gradient error over 8 parameter arrays: 3.3e-10
parameters, n_a = 100, n_x = 100:  RNN 20100   GRU 60300   LSTM 80400
GRU, update bias   0.0: c<0> = 0.800, after 100 steps c = +0.105
GRU, update bias  -4.0: c<0> = 0.800, after 100 steps c = +0.057
GRU, update bias -10.0: c<0> = 0.800, after 100 steps c = +0.795
```

All eight arrays pass the check. The GRU lines are worth a second look. An update bias of $-10$ keeps the memory: 0.795 after a hundred steps. With $-4$ each step replaces only 1.8%. That sounds harmless, but $0.982^{100}=0.16$: nearly all is gone. *"Almost closed" is not closed when you multiply a hundred times.*

Now the decisive test. The network sees one of four symbols, then noise, and must name the first symbol at the end.

```python
# Block 6 — remember the first symbol, answer T steps later: tanh RNN against LSTM
import torch, torch.nn as nn
from concurrent.futures import ProcessPoolExecutor
torch.set_num_threads(1)

class Net(nn.Module):
    def __init__(self, kind, forget_bias, n_a=32):
        super().__init__();  self.rnn = getattr(nn, kind)(8, n_a, batch_first=True)
        self.out = nn.Linear(n_a, 4)
        if kind == "LSTM":                         # PyTorch keeps two bias vectors; use one
            with torch.no_grad():
                self.rnn.bias_ih_l0[n_a:2*n_a] = forget_bias;  self.rnn.bias_hh_l0[:] = 0
    def forward(self, x): return self.out(self.rnn(x)[0][:, -1])

def batch(T, B, gen):                              # symbol 0..3 first, then noise 4..7
    s = torch.randint(4, 8, (B, T), generator=gen)
    s[:, 0] = torch.randint(4, (B,), generator=gen)
    return nn.functional.one_hot(s, 8).float(), s[:, 0]

def train(job, steps=500):
    kind, fb, T, seed = job
    torch.manual_seed(seed);  gen = torch.Generator().manual_seed(seed)
    net = Net(kind, fb);  opt = torch.optim.Adam(net.parameters(), 5e-3)
    for _ in range(steps):
        x, y = batch(T, 64, gen);  loss = nn.functional.cross_entropy(net(x), y)
        opt.zero_grad();  loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0);  opt.step()
    x, y = batch(T, 1000, gen)
    with torch.no_grad(): return (net(x).argmax(1) == y).float().mean().item()

if __name__ == "__main__":                         # 12 independent runs, 6 at a time
    nets = [("tanh RNN", "RNN", 0.), ("LSTM, forget bias 1", "LSTM", 1.),
            ("LSTM, forget bias 3", "LSTM", 3.)]
    jobs = [(k, fb, T, s) for _, k, fb in nets for T in (10, 60) for s in (0, 1)]
    with ProcessPoolExecutor(6) as pool: acc = list(pool.map(train, jobs))
    print("test accuracy, two seeds (chance = 0.25)      T = 10          T = 60")
    for i, (name, _, _) in enumerate(nets):
        a = acc[4*i:4*i+4]
        print(f"  {name:38s}  {a[0]:.2f}  {a[1]:.2f}      {a[2]:.2f}  {a[3]:.2f}")
```

```text
test accuracy, two seeds (chance = 0.25)      T = 10          T = 60
  tanh RNN                                0.49  1.00      0.23  0.26
  LSTM, forget bias 1                     1.00  1.00      0.22  0.25
  LSTM, forget bias 3                     1.00  1.00      1.00  1.00
```

Look carefully, because this result is not what the slogans say.

- The tanh RNN handles 10 steps for one seed and only half of the task for the other. At 60 steps it guesses.
- The LSTM with forget bias 1 **also guesses at 60 steps**. The architecture alone did not save it. Its gradient arrives with a factor of about $10^{-8}$ at the start of training, and 500 steps are not enough.
- With forget bias 3 the problem is solved completely.

So the LSTM does not *guarantee* long memory. It makes long memory **reachable**, because one number per cell, the gate, controls it. If your task needs memory over $T$ steps, start with $\sigma(b_f)\approx1-1/T$, so with $b_f\approx\ln T$. For $T=60$ that is 4.1. (Tallec and Ollivier 2018 derive such a rule; it goes beyond your library.)

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §10.10 | Ng C5 W1 | Nielsen |
|---|---|---|---|
| Order | LSTM first, GRU as a simplification | GRU first, in two steps, then LSTM | "they make it much easier to get good results" (in essence) |
| View | a leaky unit whose time constant is computed at every step | a memory cell with gates, "the cat … was" | a cure for the unstable gradient |
| Candidate activation | $\sigma$ in (10.41), (10.45) | $\tanh$ | — |
| GRU's $u$ | multiplies the **old** state | multiplies the **new** candidate | — |
| Backward pass | left to automatic differentiation | written out in the optional lab | — |

About the third row: it is a variant, not a mistake. With $\sigma$ the cell can only be increased by new input. With $\tanh$ it can also be decreased. Practically all software uses $\tanh$.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Library defaults.** PyTorch's LSTM has two bias vectors whose sum acts, and both start near zero. Set the forget part yourself. Keras has `unit_forget_bias=True` by default, which gives 1.
> - **Mixing up $\mathbf a$ and $\mathbf c$** when passing states from encoder to decoder. You must pass both.
> - **Order in the backward pass.** If you compute $d\mathbf z_f$ before completing $d\mathbf c$ (step 1), everything runs and everything is wrong. Only the gradient check will tell you.
> - **"LSTMs have no vanishing gradients."** Block 6 says otherwise.

Check yourself.

> [!CHECKPOINT]
>
> 1. How does the LSTM avoid the guilty product? *(Along the cell, one step's Jacobian is $\mathrm{diag}(\Gamma_f)$: no weight matrix, no activation slope. If the learned gate stays near 1, so does the product.)*
> 2. $n_a=64$, $n_x=128$. Parameters of an LSTM? *($4\,(64\cdot192+64)=49\,408$.)*
> 3. In a GRU all entries of $\Gamma_u$ are 0 for ten steps. What is $\partial\mathbf c^{\langle10\rangle}/\partial\mathbf c^{\langle0\rangle}$? *(The identity, if the gates are held fixed.)*
> 4. Which numbers of $(\Gamma_f,\Gamma_u)$ let a cell count events? *($\Gamma_f=1$ always, and $\Gamma_u\approx1$ with $\tilde c\approx1$ at each event, otherwise $\Gamma_u=0$. A GRU cannot do this.)*

---

## P10.4 — Looking Both Ways, Going Deep, Growing Trees

### Step 1 — Intuition

> He said, "**Teddy** bears are on sale!"
>
> He said, "**Teddy** Roosevelt was a great President!"

Is "Teddy" a person's name? Up to and including the word "Teddy", the two sentences are *identical*. No amount of memory helps, no LSTM, no training. The information is not in the past. It is in the future.

> [!INTUITION]
> Three questions, three extensions, and you can combine them.
>
> - *The answer depends on what comes later?* Read a second time, from right to left: **bidirectional**.
> - *One layer of understanding is not enough?* Stack several: **deep**.
> - *The sentence is not a chain but a structure of phrases?* Compute along the parse tree: **recursive**.

### Step 2 — Visual mental model

```text
 BIDIRECTIONAL                     DEEP (3 layers)                RECURSIVE

 yhat<1> yhat<2> yhat<3>        a[3]<1> -> a[3]<2> -> a[3]<3>          o
   ^       ^       ^               ^          ^          ^            / \
 <-a <---- <-a <--- <-a         a[2]<1> -> a[2]<2> -> a[2]<3>        o   o
   |       |       |               ^          ^          ^          / \ / \
 ->a ----> ->a ---> ->a         a[1]<1> -> a[1]<2> -> a[1]<3>      w1 w2 w3 w4
   ^       ^       ^               ^          ^          ^
 x<1>    x<2>    x<3>            x<1>       x<2>       x<3>      depth: log2(4) = 2
```

On the left, note that the two chains never touch each other. There is no cycle. Both are computed completely, and only then the outputs are formed.

### Step 3 — Full development

#### Bidirectional RNNs

Run one RNN forward and an independent one backward (Schuster and Paliwal 1997):

$$
\begin{aligned}
\overrightarrow{\mathbf a}^{\langle t\rangle}&=g(\overrightarrow{\mathbf W}_a[\overrightarrow{\mathbf a}^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\overrightarrow{\mathbf b}_a),\\
\overleftarrow{\mathbf a}^{\langle t\rangle}&=g(\overleftarrow{\mathbf W}_a[\overleftarrow{\mathbf a}^{\langle t+1\rangle};\mathbf x^{\langle t\rangle}]+\overleftarrow{\mathbf b}_a),\\
\hat{\mathbf y}^{\langle t\rangle}&=g(\mathbf W_y[\overrightarrow{\mathbf a}^{\langle t\rangle};\overleftarrow{\mathbf a}^{\langle t\rangle}]+\mathbf b_y).
\end{aligned}
$$

At step $t$ the concatenated state knows the whole sentence and is most sensitive to the words *around* $t$. And no window size had to be chosen. The blocks can be plain, GRU or LSTM. **The BiLSTM was for years the standard first choice for text.**

> [!WARNING]
> **You need the whole sequence before you can say anything.** For a finished document that is fine. A speech recognizer that should write while you talk cannot wait until you are silent.
>
> The quiz makes the same point with a dog. Its mood on day $t$ depends on the weather of days $1,\dots,t$. Should the model be bidirectional? No: the *future* weather does not influence today's mood. It is not a question of taste, but of which variables may influence $\hat y^{\langle t\rangle}$.

The same thought works in two dimensions. Four RNNs that sweep an image up, down, left and right give each pixel a summary of the entire picture (Goodfellow §10.3). It is more expensive than a convolution, but features at the two ends of the picture can influence each other *within one layer*. Keep this wish in mind. Self-attention will fulfil it for everybody.

#### Deep RNNs

Stack layers. Unit $\mathbf a^{[l]\langle t\rangle}$ receives its own past (from the left) and the layer below (from below):

$$
\mathbf a^{[l]\langle t\rangle}=g\big(\mathbf W_a^{[l]}[\mathbf a^{[l]\langle t-1\rangle};\mathbf a^{[l-1]\langle t\rangle}]+\mathbf b_a^{[l]}\big),\qquad\mathbf a^{[0]\langle t\rangle}=\mathbf x^{\langle t\rangle}.
$$

Weights are shared along time, not between layers.

A CNN with 100 layers is nothing special. An RNN with **three** is already deep, because it is also deep in time. If you need more depth, a common trick is to put more ordinary layers *on top*, between $\mathbf a^{[3]\langle t\rangle}$ and $\hat{\mathbf y}^{\langle t\rangle}$, without horizontal connections.

Goodfellow §10.5 sees it more generally. A plain RNN has three maps: input→state, state→state, state→output. Each is *shallow*: one matrix, one nonlinearity. We can deepen (a) the state by a hierarchy of layers, as above; or (b) each of the three maps by an MLP. But (b) makes the shortest path from step $t$ to $t+1$ longer, twice as long with one extra layer. That is bad for gradients (P10.2). The repair is (c): (b) plus **skip connections** along the state path. Experiments supported depth (Graves et al. 2013 for speech, Pascanu et al. 2014).

#### Recursive networks

A chain of $\tau$ words has a longest path of $\tau$ compositions. Combine neighbours pairwise in a **tree** instead, and it can be as short as $\log_2\tau$. The basic step takes two children and makes a parent of the *same* size, always with the same weights:

$$
\mathbf p=\tanh\!\left(\mathbf W\begin{bmatrix}\mathbf h_{\text{left}}\\ \mathbf h_{\text{right}}\end{bmatrix}+\mathbf b\right),\qquad\mathbf W\in\mathbb R^{n\times2n}.
$$

The vector at the root represents the whole sentence. "Not (very good)" and "(not very) good" differ in structure, and so does the result.

Where does the tree come from? Three answers: a fixed one that ignores the data, such as a balanced binary tree; one from outside, such as the parse tree of a linguistic parser (Socher et al. used this for sentiment, with a label on every phrase); or, ideally, one that the learner finds itself. The composition may also be richer than one matrix, for instance with tensor products, so that one word can *act on* another, as "not" acts on "good".

Recursive networks are elegant and rarely used today. One practical reason: every sentence has a different graph, so batches are awkward. A deeper reason: attention lets the network build its own soft structure, a new one in each head and layer. One can read a Transformer as the third answer.

### Step 4 — Algorithmic recipe

**Choosing the shape**

1. May the output at $t$ use the future? *No* (streaming, forecasting, text generation): one direction. *Yes* (tagging, classification of finished text, encoders): bidirectional.
2. Start with one layer. Add a second and third only while the *training* error is too high (P8.8).
3. Use dropout between layers, not on the recurrent connection from step to step, where the noise would accumulate.
4. In a stack that ends in one label per sequence, all layers but the last must return their full sequence (`return_sequences=True` in Keras).

```python
# Block 7 — is "Teddy" a person?  One direction against two.  And: chain against tree
import torch, torch.nn as nn, math
torch.set_num_threads(1);  torch.manual_seed(0)
V = ("<pad> he said yesterday , teddy bears roosevelt are was on a sale "
     "great president").split()
ix = {w: i for i, w in enumerate(V)}
pre = ["he said , teddy", "yesterday he said , teddy", "teddy"]
post = {0: ["bears are on sale", "bears are great"],
        1: ["roosevelt was a great president", "roosevelt was on sale"]}

def batch(B):
    X = torch.zeros(B, 11, dtype=torch.long);  pos = torch.zeros(B, dtype=torch.long)
    y = torch.randint(2, (B,)).float()
    for b in range(B):
        p = pre[torch.randint(3, (1,)).item()].split()
        s = p + post[int(y[b])][torch.randint(2, (1,)).item()].split()
        X[b, :len(s)] = torch.tensor([ix[w] for w in s]);  pos[b] = len(p) - 1
    return X, pos, y                               # pos = where the word "teddy" stands

for bi in (False, True):
    E, R = nn.Embedding(len(V), 8), nn.GRU(8, 16, batch_first=True, bidirectional=bi)
    F = nn.Linear(16 * (1 + bi), 1);  ps = [*E.parameters(), *R.parameters(), *F.parameters()]
    opt = torch.optim.Adam(ps, 1e-2)
    def logit(X, pos): return F(R(E(X))[0][torch.arange(len(X)), pos]).squeeze(1)
    for _ in range(150):
        X, pos, y = batch(64)
        L = nn.functional.binary_cross_entropy_with_logits(logit(X, pos), y)
        opt.zero_grad();  L.backward();  opt.step()
    X, pos, y = batch(2000)
    acc = ((logit(X, pos) > 0) == (y > 0)).float().mean().item()
    print(f"{'bidirectional' if bi else 'forward only ':13s} "
          f"loss {L.item():.3f}  accuracy {acc:.3f}")

print("\nlongest path from first word to the root, chain against balanced tree")
for tau in (8, 64, 1024):
    print(f"  tau = {tau:5d}   chain {tau:5d}   tree {math.ceil(math.log2(tau)):3d}")
```

```text
forward only  loss 0.705  accuracy 0.491
bidirectional loss 0.001  accuracy 1.000

longest path from first word to the root, chain against balanced tree
  tau =     8   chain     8   tree   3
  tau =    64   chain    64   tree   6
  tau =  1024   chain  1024   tree  10
```

The forward-only network scores 49%. That is chance, and it stays chance however long you train: its loss $0.705$ is about $\ln2$. This is not a failure of learning. The information is *not there*. In the words of P8.8: the **Bayes error of the task you gave it** is 50%. The bidirectional network is perfect after 150 steps.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow et al. | Ng |
|---|---|---|
| Bidirectional | handwriting, speech, bioinformatics; 2-D version with four RNNs (§10.3) | Teddy; BRNN with LSTM as the default for NLP |
| Deep | three places to add depth; longer paths need skips (§10.5) | "three layers is quite a lot"; dense layers on top |
| Recursive | $O(\log\tau)$; where the tree comes from (§10.6) | not covered |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Bidirectional language models that cheat.** If the network predicts the *next* word and its backward half has already read it, the loss goes to zero and nothing is learned. This is exactly why the Transformer decoder needs a mask (P10.9), and why BERT hides words (P10.10).
> - **Backward state at the padding.** Reversed padded sentences *begin* with padding. Use packed sequences or masks, so that the backward RNN starts at the last real word.
> - **The wrong state for classification.** The summary of the backward RNN is at position 1, not at position $T$.

Check yourself.

> [!CHECKPOINT]
>
> 1. A BiLSTM has $n_a=32$ per direction. How long is the vector at each step? *(64: the two states are concatenated.)*
> 2. Why is a three-layer RNN over 100 steps expensive although it has few parameters? *(300 cells, computed largely one after the other.)*
> 3. Which of the three extensions shortens the path between two distant words? *(Only the tree: from $\tau$ to $\log\tau$. Attention will bring it to 1.)*

---

## P10.5 — Language Models and Word Embeddings

### Step 1 — Intuition

You hear a voice in a noisy room: *"The apple and p… salad."* Was it *pair* or *pear*? The two words sound exactly alike. Your ear cannot decide, but you are not in doubt for a second, because you know which sentence people say.

A **language model** is this knowledge as a number: it gives every sentence a probability. Ng's speech recognizer writes *pear* because $P(\text{the apple and pear salad})$ is much larger than $P(\text{the apple and pair salad})$.

Now a second question. You have read "a glass of **orange** juice" a hundred times and never "a glass of **apple** juice". Does the second sentence surprise you? Not at all: you know that apples and oranges are similar things. A model that treats words as mere numbers in a list does not know this. To it, *apple* and *orange* are as different as *apple* and *although*.

> [!INTUITION]
> Think of a city map. A one-hot vector is a name in a telephone book: it identifies you, but it says nothing about who lives near you. An **embedding** is an address. Words with similar lives get similar addresses, and whatever you learn about one house tells you something about the neighbours.
>
> And where do the addresses come from? From company. *"You shall know a word by the company it keeps"* (the linguist J. R. Firth, 1957). Words that appear in the same surroundings are pushed to the same place.

### Step 2 — Visual mental model

Ng's table with four invented features. Each column is the embedding of a word:

| | man | woman | king | queen | apple | orange |
|---|---|---|---|---|---|---|
| gender | $-1$ | $1$ | $-0.95$ | $0.97$ | $0.00$ | $0.01$ |
| royal | $0.01$ | $0.02$ | $0.93$ | $0.95$ | $-0.01$ | $0.00$ |
| age | $0.03$ | $0.02$ | $0.70$ | $0.69$ | $0.03$ | $-0.02$ |
| food | $0.09$ | $0.01$ | $0.02$ | $0.01$ | $0.95$ | $0.97$ |

The step from *man* to *woman* and the step from *king* to *queen* are nearly the same arrow. Meaning has become geometry:

```text
   royal
     ^    king ------------------> queen
     |     ^                         ^
     |     |                         |        the same arrow twice:
     |     |                         |        a parallelogram
     |    man -------------------> woman
     +---------------------------------------> gender
```

### Step 3 — Full development

#### n-grams: counting

By the product rule, $P(w_1,\dots,w_\tau)=\prod_tP(w_t\mid w_1,\dots,w_{t-1})$. An **$n$-gram model** is a Markov model: it shortens the memory to the last $n-1$ words. For $n=1,2,3$ we say unigram, bigram, trigram. Maximum likelihood is counting (Murphy 17.12). With $N_{jk}$ = how often word $k$ follows word $j$, and $N_j=\sum_kN_{jk}$:

$$
\hat A_{jk}=\frac{N_{jk}}{N_j}.
$$

Goodfellow's example for a trigram model shows the book-keeping at the start of the sentence:

$$
P(\text{the dog ran away})=P_3(\text{the dog ran})\,\frac{P_3(\text{dog ran away})}{P_2(\text{dog ran})}.
$$

**The trouble.** There are $\lvert V\rvert^n$ possible $n$-grams. With 50,000 words, a bigram table has 2.5 billion entries, and nearly all of them are zero, in any amount of text. One zero factor makes the whole sentence impossible. If the context itself was never seen, we even divide zero by zero.

**Smoothing** takes a little probability from what was seen and gives it to what was not.

- **Add one** to every count: a Dirichlet prior (P1.7). Simple and too generous: it believes that all unseen pairs are equally likely.
- **Interpolation**: $(1-\lambda)f_{jk}+\lambda f_k$, a mixture of bigram and unigram frequencies.
- **Back-off**: use the long context if it was seen often enough, otherwise a shorter one.

**What should we back off to?** Murphy's answer (after MacKay and Peto) is a small jewel. Give each row of $\mathbf A$ the same prior $\mathrm{Dir}(\alpha_0\mathbf m)$. The posterior mean is

$$
\boxed{\;\bar A_{jk}=\frac{N_{jk}+\alpha_0m_k}{N_j+\alpha_0}=(1-\lambda_j)f_{jk}+\lambda_jm_k,\qquad\lambda_j=\frac{\alpha_0}{N_j+\alpha_0}\;}
$$

So interpolation *is* Bayesian inference, with two improvements. The weight $\lambda_j$ depends on the context: a context seen often trusts its own counts. And fitting $\mathbf m$ by empirical Bayes gives approximately $m_k\propto$ *the number of different contexts in which $k$ occurs*, not the number of times it occurs. Block 8 shows why this is right.

**Perplexity** measures a language model: $\mathrm{PP}=\exp\!\big(-\frac1\tau\sum_t\ln P(w_t\mid\text{past})\big)$. It is the exponential of the cross-entropy per word. Read it as: *the model is as unsure as if it had to choose among PP equally likely words.* A uniform model over $K$ words has perplexity $K$.

But no smoothing cures the real illness. An $n$-gram model is a nearest-neighbour method (Goodfellow §12.4.1): it can use only training contexts that are *literally equal*. In one-hot space every pair of different words has the same distance $\sqrt2$, so "similar context" has no meaning. This is the curse of dimensionality (P1.3) in its purest form. *Class-based* models, which count over clusters of words, were a first repair.

#### Neural language models

**Bengio et al. (2001, 2003).** Give each word a vector of, say, 300 numbers, the same one wherever the word stands. Collect them as columns of the **embedding matrix** $\mathbf E\in\mathbb R^{d\times\lvert V\rvert}$. With the one-hot vector $\mathbf o_j$,

$$
\mathbf e_j=\mathbf E\,\mathbf o_j=\text{column }j\text{ of }\mathbf E .
$$

(In code you never multiply; you look up the column. Quiz: computing $\mathbf E\mathbf o_j$ is "computationally wasteful".) Take the last four words, stack their embeddings into a vector of length 1200, add a hidden layer and a softmax over the vocabulary, and train everything by backpropagation, *including $\mathbf E$*.

Why does this beat the curse? If *cat* and *dog* have similar vectors, then every sentence about a cat teaches the model something about the same sentence with a dog. Replace several words at once and one training sentence informs an exponential number of others. And nobody told the model that the two are similar. It found out, because similar vectors make its predictions better.

**With an RNN** there is no need to choose a window. Training: the input at step $t$ is the true previous word (teacher forcing), the target is the next one, and the last target is `<EOS>`. **Sampling**: draw a word from $\hat{\mathbf y}^{\langle1\rangle}$, feed it in as the next input, draw again, until `<EOS>` appears. *Draw*, not argmax: always taking the best word gives the same text every time, and often a loop.

**Characters or words?** A character model has no unknown words and a tiny softmax. But its sequences are many times longer, so the grammar lies farther back, and training is more expensive.

The two labs of the course are this recipe twice.

- **Dinosaur Island** learns names letter by letter. The newline is the `<EOS>`.
- **The jazz lab** does it with music: 90 different musical values instead of 27 letters, snippets of 30 steps, an LSTM with 64 units. Its technical point is worth remembering: generation needs a loop in which the output of step $t$ becomes the input of step $t+1$, so you create the layers *once* and call them in the loop. Create them inside the loop, and you have thirty untrained copies.

**Temperature.** Divide the scores by $T$ before the softmax. $T\lt1$ makes the model careful, $T\gt1$ adventurous. It trades quality for variety.

#### Word2Vec: forget the sentence, learn the words

If we want only the vectors and not the language model, we may make the task as simple as we like. *It does not matter that we are bad at it* (quiz question 6).

**Skip-gram** (Mikolov et al. 2013). Choose a **context** word $c$, then a random **target** $t$ within, say, $\pm5$ words. Predict $t$ from $c$ alone. Every word has two vectors, $\mathbf e_c$ as context and $\boldsymbol\theta_t$ as target:

$$
P(t\mid c)=\frac{\exp(\boldsymbol\theta_t^\top\mathbf e_c)}{\sum_{j=1}^{\lvert V\rvert}\exp(\boldsymbol\theta_j^\top\mathbf e_c)}.
$$

**CBOW** (continuous bag of words) turns it around: average the vectors of the surrounding words and predict the one in the middle. It is faster; skip-gram is better for rare words.

One practical detail: if you draw $c$ uniformly from the text, you will mostly draw *the*, *of*, *and*. So frequent words are deliberately skipped more often.

**The price is the denominator.** One training step needs a sum over the whole vocabulary, perhaps a million terms. Goodfellow §12.4.3 collects the ways out.

| Idea | How | Cost per example |
|---|---|---|
| short list | neural net for frequent words, $n$-gram model for the rest | size of the list |
| **hierarchical softmax** | words are the leaves of a binary tree; at each node on the path, one logistic decision | $O(\log\lvert V\rvert)$, about 20 for a million words |
| importance sampling | estimate the sum from a few sampled words, with weights | number of samples |
| ranking loss | $\sum_i\max(0,1-a_y+a_i)$: the right word must win by 1 | no probabilities come out |
| noise-contrastive estimation, **negative sampling** | tell real words from noise words | $k+1$ |

Hierarchical softmax in one line, for a word whose path from the root is left, right, right: $P(w\mid c)=(1-\sigma_1)\,\sigma_2\,\sigma_3$. The probabilities of all leaves sum to one automatically. In practice the tree is built so that frequent words have short paths. It is cheap when you ask for *one* word, but finding the *most likely* word is still expensive, and Goodfellow reports that it tends to give worse results than the sampling methods.

#### Negative sampling

Change the question. Not "which of the 10,000 words stands near *orange*?" but "here is a pair; is it real?"

| context | word | real? |
|---|---|---|
| orange | juice | 1 |
| orange | king | 0 |
| orange | book | 0 |
| orange | the | 0 |
| orange | of | 0 |

The first row comes from the text. The other $k$ rows are made by drawing random words. (Here "of" may really stand near "orange". Never mind, this is rare.) Each row is one logistic regression, $P(y=1\mid c,t)=\sigma(\boldsymbol\theta_t^\top\mathbf e_c)$, and the loss of the group is

$$
\boxed{\;\mathcal L=-\log\sigma(\boldsymbol\theta_t^\top\mathbf e_c)-\sum_{i=1}^{k}\log\sigma(-\boldsymbol\theta_{n_i}^\top\mathbf e_c)\;}
$$

The gradients are the ones you know from logistic regression: $\partial\mathcal L/\partial\mathbf e_c=\sum_r(\sigma_r-y_r)\boldsymbol\theta_r$ over the $k+1$ rows. Only $k+1$ target vectors are touched, instead of 10,000. Use $k=5$ to $20$ for small data sets, $2$ to $5$ for large ones.

**By hand.** Scores: $2$ for the real pair, $1$ and $-1$ for two negatives. Then $\mathcal L=-\ln0.881-\ln0.269-\ln0.731=0.127+1.313+0.313=1.753$. The errors $\sigma-y$ are $-0.119$, $0.731$ and $0.269$: the negative with the high score is pushed away hardest.

**How to draw the negatives?** By frequency you would get mostly *the*. Uniformly, you would get mostly words nobody uses. The authors chose something between, and it works well:

$$
P_n(w)=\frac{f(w)^{3/4}}{\sum_jf(w_j)^{3/4}}.
$$

For frequencies $0.9,\,0.09,\,0.01$ this gives $0.825,\,0.147,\,0.028$: the rarest word is drawn almost three times as often as its frequency says.

**What does it really learn?** Here is a beautiful result (Levy and Goldberg 2014; it goes beyond your library, but we have all the tools). Collect the whole loss for one pair $(c,t)$ with score $s=\boldsymbol\theta_t^\top\mathbf e_c$. Real pairs arrive at the rate $P(c,t)$, negatives at the rate $k\,P(c)P_n(t)$:

$$
\ell(s)=-P(c,t)\log\sigma(s)-k\,P(c)P_n(t)\log\sigma(-s).
$$

Set the derivative to zero. With $\sigma'=\sigma(1-\sigma)$ we get $P(c,t)\,(1-\sigma(s))=k\,P(c)P_n(t)\,\sigma(s)$. Since $\sigma/(1-\sigma)=e^s$,

$$
\boxed{\;\boldsymbol\theta_t^\top\mathbf e_c=\log\frac{P(c,t)}{P(c)\,P_n(t)}-\log k\;}
$$

If $P_n$ is the plain word frequency, the first term is the **pointwise mutual information** (compare P1.4): how much more often do the two words meet than they would by chance? So Word2Vec *factorizes a matrix of word statistics*, without ever writing it down. It is a relative of the SVD (P1.5).

#### GloVe: factorize openly

Pennington et al. (2014) say: if it is a factorization, let us do it directly. Let $X_{ij}$ be the number of times word $i$ appears in the context of word $j$. Minimize

$$
\boxed{\;\sum_{i,j}f(X_{ij})\big(\boldsymbol\theta_i^\top\mathbf e_j+b_i+b'_j-\log X_{ij}\big)^2\;}
$$

- It is weighted least squares. The biases absorb how frequent each word is.
- $f(0)=0$ is necessary. Otherwise $\log0=-\infty$ enters the sum. With the convention $0\cdot\log0=0$, pairs that never met are simply left out.
- $f$ grows with $X$, but is capped: $f(x)=\min(1,(x/x_{\max})^{3/4})$ with $x_{\max}=100$ in the paper. So *the* does not dominate everything.
- $\boldsymbol\theta$ and $\mathbf e$ play symmetric roles, so the final vector is the average $(\mathbf e_w+\boldsymbol\theta_w)/2$.
- Initialize at random. With zeros, all components would stay equal: the symmetry problem of P7.2.

> [!PITFALL]
> **The axes mean nothing.** In the table of Step 2, row 1 was "gender". Do not expect this from a trained embedding. For any invertible $\mathbf A$,
> $$(\mathbf A\boldsymbol\theta_i)^\top(\mathbf A^{-\top}\mathbf e_j)=\boldsymbol\theta_i^\top\mathbf A^\top\mathbf A^{-\top}\mathbf e_j=\boldsymbol\theta_i^\top\mathbf e_j .$$
> The loss cannot tell the two solutions apart. Gender, if it was learned, is a *direction* in the space, not a coordinate.

#### Using embeddings

**Transfer learning** (P8.9), in three steps: learn $\mathbf E$ on a huge text (1 to 100 billion words) or download one; use it in your task with a small labelled set; continue to train $\mathbf E$ only if your set is not small. It pays when the unlabelled text is much larger than the labelled one. This is why a model that saw only *"Sally Johnson is an orange farmer"* can find the name in *"Robert Lin is an apple farmer"*, and, with luck, even in *"…is a durian cultivator"*.

**Similarity** is usually measured by the angle: $\cos(\mathbf u,\mathbf v)=\dfrac{\mathbf u^\top\mathbf v}{\lVert\mathbf u\rVert\,\lVert\mathbf v\rVert}$.

**Analogies.** "Man is to woman as king is to ?":

$$
\hat w=\arg\max_{w}\;\cos\big(\mathbf e_w,\;\mathbf e_{\text{king}}-\mathbf e_{\text{man}}+\mathbf e_{\text{woman}}\big).
$$

With the numbers of Step 2: $(-0.95+1+1,\;0.93-0.01+0.02,\;0.70-0.03+0.02,\;0.02-0.09+0.01)=(1.05,\,0.94,\,0.69,\,-0.06)$. The column of *queen* is $(0.97,\,0.95,\,0.69,\,0.01)$. The cosine is $0.998$.

Why should differences work at all? By the boxed equation above, the score is a log ratio of probabilities. Then $(\mathbf e_{\text{king}}-\mathbf e_{\text{man}})^\top\boldsymbol\theta_t$ is the log of how much more $t$ likes *king* than *man*: large for *throne*, near zero for *he*. *Queen minus woman* gives the same pattern, and so the same vector.

**t-SNE pictures** show clusters well. But t-SNE is nonlinear, so you must not look for parallelograms in such a picture.

#### Sentiment

*"Completely lacking in good taste, good service, and good ambience."* One star. But the word *good* appears three times.

- **Averaging** the embeddings of all words and applying a softmax is a strong, cheap first model. It works for short and long texts alike. But it ignores the order, so here it sees three times *good* and is delighted.
- A many-to-one **RNN** reads *lacking* first and can turn the rest around.

The **Emojify** lab builds both, with 127 training sentences and five emojis. The first version averages GloVe vectors. It assigns the heart to *"I adore you"* although *adore* was never in the training set: the embedding did that. And it fails on *"not feeling happy"*. The second version, two LSTM layers of 128 units, gets it right. Look at its parameter count: $400\,001\times50=20\,000\,050$ numbers in the embedding, all **frozen**, and only $223\,877$ trainable ones. With 127 sentences you have no business moving twenty million numbers.

#### Relations between things

Goodfellow §12.5.2 goes one step further. A fact is a triple: (*Paris*, *capital-of*, *France*). Learn a vector for each entity and something for each relation, for instance a matrix that acts on the entity. Then missing facts can be guessed (**link prediction**). Training needs false facts, and a database has only true ones. So one takes a true triple and replaces an entity at random. You have just seen this trick: it is negative sampling. Be careful when you grade such a model: a "wrong" new fact may be true and simply absent from the database.

#### Debiasing

Embeddings learn what the text says, and the text was written by people. Bolukbasi et al. (2016) found *"man is to computer programmer as woman is to homemaker"*. If such vectors sort job applications, this is no curiosity but harm. Their repair has three steps.

**1. Identify the direction.** Average several differences that should contain only gender, and normalize:

$$
\mathbf g\propto(\mathbf e_{\text{she}}-\mathbf e_{\text{he}})+(\mathbf e_{\text{woman}}-\mathbf e_{\text{man}})+\dots,\qquad\lVert\mathbf g\rVert=1 .
$$

(The paper uses the first singular vectors of the differences instead of the mean.)

**2. Neutralize.** For every word that is not gendered *by definition* (doctor, receptionist), remove the component along $\mathbf g$:

$$
\mathbf e\leftarrow\mathbf e-(\mathbf e^\top\mathbf g)\,\mathbf g .
$$

This is an orthogonal projection (P2.1). Words like *grandmother* or *king* stay. Which words belong to which group? The authors trained a small classifier. Most words are not definitional.

**3. Equalize.** After step 2, *babysitter* is neutral, but it may still be nearer to *grandmother* than to *grandfather*, because these two differ in *other* components too. So make each pair a mirror image. Write $\boldsymbol\mu=\frac12(\mathbf e_1+\mathbf e_2)$ and split it into $\boldsymbol\mu_B$ along $\mathbf g$ and $\boldsymbol\mu_\perp$ across. Both words get the common part $\boldsymbol\mu_\perp$, plus opposite parts along $\mathbf g$, with the length chosen so that the result has length 1:

$$
\boxed{\;\mathbf e_i\leftarrow\boldsymbol\mu_\perp+\sqrt{1-\lVert\boldsymbol\mu_\perp\rVert^2}\;\frac{\mathbf e_{i,B}-\boldsymbol\mu_B}{\lVert\mathbf e_{i,B}-\boldsymbol\mu_B\rVert}\;}
$$

*Check.* The two terms are orthogonal, so $\lVert\mathbf e_i\rVert^2=\lVert\boldsymbol\mu_\perp\rVert^2+1-\lVert\boldsymbol\mu_\perp\rVert^2=1$ ✓. A neutral word $\mathbf n\perp\mathbf g$ sees only $\mathbf n^\top\boldsymbol\mu_\perp$, the same number for both ✓.

> [!WARNING]
> **The lab's formula differs from the paper.** In equations (9) and (10) of the lab, the denominator is $\lVert(\mathbf e_i-\boldsymbol\mu_\perp)-\boldsymbol\mu_B\rVert=\lVert\mathbf e_i-\boldsymbol\mu\rVert$, which contains *all* components of the difference, not only the one along $\mathbf g$. The pair is still symmetric, but its length is no longer 1. Also, the derivation assumes vectors of length 1, and the raw GloVe vectors of the lab are longer. The absolute value under the square root hides the problem instead of reporting it. Block 11 shows the difference.

One more honest sentence. This removes *one linear direction*. Later work (Gonen and Goldberg 2019, beyond your library) showed that stereotyped words still cluster together afterwards. Debiasing reduces the harm; it does not certify that there is none.

### Step 4 — Algorithmic recipe

**Skip-gram with negative sampling**

1. Build the vocabulary; replace rare words by `<UNK>`. Initialize $\mathbf E$ and $\boldsymbol\Theta$ with small random numbers.
2. Walk through the text. For each context word $c$ draw a target $t$ from its window.
3. Draw $k$ negatives from $f(w)^{3/4}$.
4. One gradient step on the $k+1$ logistic losses. Only $\mathbf e_c$ and $k+1$ columns of $\boldsymbol\Theta$ change.
5. Return $\mathbf E$. Cost per pair: $O(kd)$, independent of $\lvert V\rvert$.

First, counting, with the text that MacKay and Peto wrote to annoy the unigram.

```python
# Block 8 — n-grams: counts, zeros, smoothing, and MacKay & Peto's "you see"
import numpy as np, re
from collections import Counter, defaultdict
text = """Imagine, you see, that the language, you see, has, you see, a frequently occuring
couplet 'you see', you see, in which the second word of the couplet, see, follows the first
word, you, with very high probability, you see. Then the marginal statistics, you see, are
going to become hugely dominated, you see, by the words you and see, with equal frequency,
you see."""
w = re.findall(r"[a-z]+", text.lower());  uni = Counter(w);  ctx = defaultdict(set)
big = Counter(zip(w, w[1:]))
for a, b in big: ctx[b].add(a)
N, K = len(w), len(uni);  types = sum(len(s) for s in ctx.values())
print(f"{N} words, {K} different; {len(big)} of {K*K} possible bigrams seen")
print("word   count   f_k = N_k/N   contexts   m_k (contexts / total)")
for k in ("you", "see"):
    print(f"{k:5s} {uni[k]:5d} {uni[k]/N:12.3f} {len(ctx[k]):10d} {len(ctx[k])/types:12.3f}")

def model(kind, a0=5., lam=.3):
    Nj = Counter(w[:-1])
    def p(k, j):
        f = big[j, k] / Nj[j] if Nj[j] else 0.
        if kind == "MLE": return f
        if kind == "add-one": return (big[j, k] + 1) / (Nj[j] + K)
        if kind == "interpolation": return (1 - lam) * f + lam * uni[k] / N
        l = a0 / (Nj[j] + a0);  return (1 - l) * f + l * len(ctx[k]) / types      # Dirichlet
    return p

seen, new = "the language you see".split(), "the words are you see".split()
print("\nperplexity of           'the language you see'   'the words are you see'")
for kind in ("MLE", "add-one", "interpolation", "Dirichlet"):
    p = model(kind);  r = []
    for s in (seen, new):
        q = [p(b, a) for a, b in zip(s, s[1:])]
        r.append(np.exp(-np.mean(np.log(q))) if min(q) > 0 else np.inf)
    print(f"  {kind:22s} {r[0]:16.2f} {r[1]:22.2f}")
p, q = model("interpolation"), model("Dirichlet")
print("\nafter the unseen context 'novel':  interpolation P(you), P(see) = %.3f, %.3f"
      % (.3 * uni["you"]/N, .3 * uni["see"]/N))
print("                                   Dirichlet     P(you), P(see) = %.3f, %.3f"
      % (q("you", "novel"), q("see", "novel")))
```

```text
64 words, 36 different; 55 of 1296 possible bigrams seen
word   count   f_k = N_k/N   contexts   m_k (contexts / total)
you      11        0.172         11        0.200
see      11        0.172          3        0.055

perplexity of           'the language you see'   'the words are you see'
  MLE                                1.94                    inf
  add-one                           12.22                  19.17
  interpolation                      2.60                  15.29
  Dirichlet                          3.74                   9.11

after the unseen context 'novel':  interpolation P(you), P(see) = 0.052, 0.052
                                   Dirichlet     P(you), P(see) = 0.200, 0.055
```

*You* and *see* both occur 11 times, so a unigram cannot tell them apart. But *you* follows eleven different words, *see* only three. After a new word, *you* is indeed a likely guess and *see* is not. The Dirichlet back-off knows it ($0.200$ against $0.055$); plain interpolation does not. (Murphy says that *see* follows *only* "you". In the text itself it has three contexts, because it is also mentioned after "couplet" and "and".) In the perplexity table, look at the last column: one unseen pair, and the maximum-likelihood model is infinitely surprised. Add-one is saved, but it pays everywhere.

Now a character model. 53 dinosaur names, 50 hidden units, everything by hand, including BPTT.

```python
# Block 9 — a character-level language model in the style of Dinosaur Island
import numpy as np
names = """aachenosaurus abelisaurus allosaurus ankylosaurus apatosaurus archaeopteryx
bactrosaurus baryonyx brachiosaurus brontosaurus camarasaurus carnotaurus ceratosaurus
coelophysis compsognathus corythosaurus deinonychus dilophosaurus diplodocus edmontosaurus
euoplocephalus gallimimus giganotosaurus hadrosaurus herrerasaurus hypsilophodon iguanodon
kentrosaurus lambeosaurus maiasaura mamenchisaurus megalosaurus ornithomimus oviraptor
pachycephalosaurus parasaurolophus plateosaurus protoceratops psittacosaurus saltasaurus
spinosaurus stegosaurus styracosaurus suchomimus tarbosaurus therizinosaurus torosaurus
triceratops troodon tyrannosaurus utahraptor velociraptor yangchuanosaurus""".split()
chars = ["\n"] + [chr(97 + i) for i in range(26)];  ix = {c: i for i, c in enumerate(chars)}
rng = np.random.default_rng(0);  V, H = 27, 50
P = dict(Wax=rng.normal(size=(H, V)) * .1, Waa=np.eye(H) * .5,
         Wya=rng.normal(size=(V, H)) * .1,
         ba=np.zeros((H, 1)), by=np.zeros((V, 1)))

def step(name, a_prev):                           # forward, BPTT; x<1> = 0, targets end in \n
    X = [None] + [ix[c] for c in name];  Y = X[1:] + [0];  a = {-1: a_prev};  p = {};  L = 0
    for t, i in enumerate(X):
        z = P["Waa"] @ a[t-1] + P["ba"] + (P["Wax"][:, i:i+1] if i is not None else 0)
        a[t] = np.tanh(z);  q = P["Wya"] @ a[t] + P["by"];  q = np.exp(q - q.max())
        p[t] = q / q.sum();  L -= np.log(p[t][Y[t], 0])
    g = {k: np.zeros_like(v) for k, v in P.items()};  dz = np.zeros((H, 1))
    for t in reversed(range(len(X))):
        dy = p[t].copy();  dy[Y[t]] -= 1
        dz = (1 - a[t]**2) * (P["Wya"].T @ dy + P["Waa"].T @ dz)
        g["Wya"] += dy @ a[t].T;  g["by"] += dy;  g["Waa"] += dz @ a[t-1].T;  g["ba"] += dz
        if X[t] is not None: g["Wax"][:, X[t]] += dz[:, 0]
    return L, g, len(X)

def sample(temp, rng):
    a, i, s = np.zeros((H, 1)), None, ""
    while len(s) < 30:
        a = np.tanh(P["Waa"] @ a + P["ba"] + (P["Wax"][:, i:i+1] if i is not None else 0))
        q = (P["Wya"] @ a + P["by"])[:, 0] / temp;  q = np.exp(q - q.max())
        i = rng.choice(V, p=q / q.sum())           # sample; do not take the argmax
        if i == 0: break                           # "\n" plays the part of <EOS>
        s += chars[i]
    return s

cache = {k: np.zeros_like(v) for k, v in P.items()};  smooth = np.log(27)
print(f"iteration     0  loss per character {smooth:.3f}  (= ln 27)")
for it in range(1, 6001):
    L, g, n = step(names[rng.integers(len(names))], np.zeros((H, 1)))
    for k in P:                                    # element-wise clipping, then Adagrad
        d = np.clip(g[k], -5, 5);  cache[k] += d * d
        P[k] -= .05 * d / np.sqrt(cache[k] + 1e-8)
    smooth = .998 * smooth + .002 * L / n
    if it in (500, 2000, 6000):
        print(f"iteration {it:5d}  loss per character {smooth:.3f}  ",
              " ".join(sample(1., rng) for _ in range(3)))
r = np.random.default_rng(5)
for T in (0.3, 1.0, 2.0):
    S = [sample(T, r) for _ in range(300)];  print(f"temperature {T}: {S[:4]}\n"
          f"                 copies of training names {np.mean([s in names for s in S]):.1%}")
```

```text
iteration     0  loss per character 3.296  (= ln 27)
iteration   500  loss per character 2.266   cegoraerosaurus cornooeus hymasaarys
iteration  2000  loss per character 0.915   sackosaurus vinyctrosaurus argsaurulophus
iteration  6000  loss per character 0.442   lacheosaurus gpaloonss yallosuutur
temperature 0.3: ['troodon', 'aucheoopeosaurus', 'troodon', 'corythosaurus']
                 copies of training names 89.7%
temperature 1.0: ['miganathosaurus', 'arysaetoryon', 'vrlotiraptor', 'megalosaurus']
                 copies of training names 32.7%
temperature 2.0: ['santyodimup', 'bartodounhus', 'cmlalosaurus', 'lomreiealusauhurodpu']
                 copies of training names 0.7%
```

*Vinyctrosaurus* and *miganathosaurus* never lived, but you would believe them. Yet look at the percentages. At temperature 0.3, 90% of the "new" names are copies of training names. The network has learned the list by heart; 53 names are few. **Low loss and beautiful samples do not prove generalization. Count the copies.**

Third, the theory of negative sampling, GloVe, and the famous analogy, on a toy language whose grammar we know.

```python
# Block 10 — skip-gram with negative sampling learns PMI - ln k;  GloVe;  an analogy
import numpy as np
rng = np.random.default_rng(0)
who = dict(king=("m", "r"), queen=("f", "r"), man=("m", "c"), woman=("f", "c"),
           prince=("m", "r"), princess=("f", "r"), boy=("m", "c"), girl=("f", "c"),
           uncle=("m", "c"), aunt=("f", "c"))
near = dict(m=["he", "his", "beard", "sir"], f=["she", "her", "dress", "madam"],
            r=["throne", "crown", "palace", "realm"], c=["street", "shop", "bus", "work"])
young = {"prince", "princess", "boy", "girl"}
age = {1: ["toy", "school"], 0: ["office", "wine"]}
V = [*who, *sum(near.values(), []), *sum(age.values(), [])]
ix = {w: i for i, w in enumerate(V)}
K, k = len(V), 5
X = np.zeros((K, K))                               # X[c, t] = how often t stands near c
for _ in range(60000):
    p = V[rng.integers(10)];  g, s = who[p]
    sent = [p, near[g][rng.integers(4)], near[s][rng.integers(4)],
            age[p in young][rng.integers(2)], V[rng.integers(K)]]        # last word: noise
    for i in range(5):
        for j in range(5):
            if i != j: X[ix[sent[i]], ix[sent[j]]] += 1
sig = lambda z: 1 / (1 + np.exp(-z))
f = X.sum(1);  Pc = f / f.sum();  Pn = f**.75 / (f**.75).sum()           # Mikolov's 3/4

def sgns(d, steps=4000, lr=2.):                    # expected gradient over all pairs
    E, Th = rng.normal(size=(K, d)) * .1, rng.normal(size=(K, d)) * .1
    pos, neg = X / X.sum(), k * Pc[:, None] * Pn[None]
    mE, mT = np.zeros_like(E), np.zeros_like(Th)
    for _ in range(steps):
        S = E @ Th.T;  G = pos * (sig(S) - 1) + neg * sig(S)     # d loss / d score
        mE, mT = .9 * mE + G @ Th, .9 * mT + G.T @ E
        E, Th = E - lr * mE, Th - lr * mT
    return E, Th

E, Th = sgns(K)
target = np.log(X / X.sum() / (Pc[:, None] * Pn[None])) - np.log(k)
print("full dimension: correlation of theta_t . e_c with the theory %.4f, largest gap %.3f"
      % (np.corrcoef((E @ Th.T).ravel(), target.ravel())[0, 1],
         np.abs(E @ Th.T - target).max()))

def glove(d, steps=3000, lr=.05):
    W = np.minimum(1, (X / X.max())**.75);  L = np.log(X)
    p = [rng.normal(size=(K, d)) * .1, rng.normal(size=(K, d)) * .1, np.zeros((K, 1)),
         np.zeros((1, K))];  h = [np.zeros_like(q) for q in p]
    for _ in range(steps):
        G = 2 * W * (p[0] @ p[1].T + p[2] + p[3] - L)
        gs = [G @ p[1], G.T @ p[0], G.sum(1, keepdims=True), G.sum(0, keepdims=True)]
        for q, g, c in zip(p, gs, h): c += g * g;  q -= lr * g / np.sqrt(c + 1e-9)
    return (p[0] + p[1]) / 2                       # theta and e play symmetric roles

def analogy(E, a, b, c):                           # a is to b as c is to ?
    q = E[ix[b]] - E[ix[a]] + E[ix[c]]
    s = E @ q / (np.linalg.norm(E, axis=1) * np.linalg.norm(q))
    for w in (a, b, c): s[ix[w]] = -9              # the three question words are excluded
    o = np.argsort(-s)[:2];  return ", ".join(f"{V[i]} {s[i]:.2f}" for i in o)

for name, M in (("SGNS, d = 6", sgns(6)[0]), ("GloVe, d = 6", glove(6))):
    print(name)
    for q in (("man", "woman", "king"), ("man", "king", "woman"), ("boy", "man", "girl")):
        print("   %s : %s  ::  %s : ?" % q, "  ->  ", analogy(M, *q))
```

```text
full dimension: correlation of theta_t . e_c with the theory 1.0000, largest gap 0.015
SGNS, d = 6
   man : woman  ::  king : ?   ->   queen 1.00, aunt 0.99
   man : king  ::  woman : ?   ->   queen 1.00, aunt 0.99
   boy : man  ::  girl : ?   ->   woman 1.00, aunt 1.00
GloVe, d = 6
   man : woman  ::  king : ?   ->   queen 0.99, realm 0.99
   man : king  ::  woman : ?   ->   queen 0.99, realm 0.99
   boy : man  ::  girl : ?   ->   aunt 1.00, woman 1.00
```

With vectors as long as the vocabulary, the learned products agree with $\log\frac{P(c,t)}{P(c)P_n(t)}-\log k$ to within 0.015: the box is not an approximation. With only 6 dimensions, both methods answer *queen*. (*Woman* and *aunt* tie in the last question, and they should: in this toy language they live exactly the same life.) Note the line `s[ix[w]] = -9`. Everybody excludes the three question words, because otherwise the best answer is often *king* itself. Remember this when you read about miraculous analogies.

Finally, debiasing.

```python
# Block 11 — debiasing: neutralize, equalize, and a slip in the lab's formula
import numpy as np
rng = np.random.default_rng(0);  d = 50
unit = lambda v: v / np.linalg.norm(v)
cos = lambda u, v: float(u @ v / np.linalg.norm(u) / np.linalg.norm(v))
g0 = unit(rng.normal(size=d))                      # hidden "gender" axis of a toy embedding
base = {k: rng.normal(size=d) * .14
        for k in ("person", "parent", "actor", "royal", "job", "care")}
e = {}
for a, b, k in (("man", "woman", "person"), ("father", "mother", "parent"),
                ("actor", "actress", "actor"), ("king", "queen", "royal")):
    e[a] = unit(base[k] - .35 * g0 + .05 * rng.normal(size=d))
    e[b] = unit(base[k] + .45 * g0 + .05 * rng.normal(size=d))
e["engineer"] = unit(base["job"] - .30 * g0)
e["receptionist"] = unit(base["care"] + .40 * g0)

pairs = [("man", "woman"), ("father", "mother"), ("king", "queen")]
g = unit(sum(e[b] - e[a] for a, b in pairs))       # step 1: average of differences
print("cos(g, hidden axis) = %.3f,  from one pair only: %.3f"
      % (cos(g, g0), cos(e["woman"] - e["man"], g0)))
proj = lambda v: (v @ g) * g                       # g has unit length
def neutralize(v): return unit(v - proj(v))        # step 2
def equalize(a, b, lab=False):                     # step 3
    mu = (a + b) / 2;  perp = mu - proj(mu);  r = np.sqrt(1 - perp @ perp);  out = []
    for v in (a, b):
        num = proj(v) - proj(mu)
        den = np.linalg.norm(v - perp - proj(mu)) if lab else np.linalg.norm(num)
        out.append(perp + r * num / den)
    return out

for w in ("engineer", "receptionist"):
    n = neutralize(e[w])
    print(f"{w:13s} cos with g: {cos(e[w], g):+.3f} -> {abs(cos(n, g)):.3f}")
job = neutralize(e["receptionist"])
print("cos(receptionist, actor), cos(receptionist, actress)      lengths")
for name, (a, b) in (("before equalizing", (e["actor"], e["actress"])),
                     ("equalized", equalize(e["actor"], e["actress"])),
                     ("equalized, lab formula", equalize(e["actor"], e["actress"], True))):
    print(f"  {name:24s} {cos(job, a):+.4f}  {cos(job, b):+.4f}          "
          f"{np.linalg.norm(a):.3f} {np.linalg.norm(b):.3f}")
```

```text
cos(g, hidden axis) = 0.931,  from one pair only: 0.871
engineer      cos with g: -0.342 -> 0.000
receptionist  cos with g: +0.430 -> 0.000
cos(receptionist, actor), cos(receptionist, actress)      lengths
  before equalizing        -0.0354  +0.0293          1.000 1.000
  equalized                -0.0030  -0.0030          1.000 1.000
  equalized, lab formula   -0.0032  -0.0032          0.958 0.958
```

Averaging three pairs finds the hidden axis better than one pair does ($0.93$ against $0.87$). After neutralizing, the cosine is zero. After equalizing, the receptionist is equally far from actor and actress. With the lab's formula this holds too, but the vectors have shrunk to $0.958$.

### Step 5 — Cross-book synthesis

| Topic | Murphy §17.2.2 | Goodfellow §12.4 | Ng C5 W2 |
|---|---|---|---|
| $n$-grams | counts, interpolation as a Dirichlet posterior | nearest neighbour; curse of dimensionality | — |
| Why embeddings | — | share strength between similar words; exponential gain | orange juice, apple juice |
| The large softmax | — | full menu, §12.4.3 | hierarchical, negative sampling |
| Learning the vectors | — | inside a language model | as a goal of its own: Word2Vec, GloVe |
| Uses | completion, compression, classification | ensembles with $n$-grams, relations | NER, sentiment, analogies |
| Ethics | — | — | debiasing |

Goodfellow explains *why* it works, Ng shows *what to type*, and Murphy reminds us that the old counting methods had a clean theory. Note that the neural language model stands in a longer story: Rumelhart et al. learned vectors for family members in 1986, Deerwester et al. word vectors by SVD in 1990, and noise-contrastive estimation returns in P11.5 as a general tool.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Same word, same vector.** *Bank* of a river and *bank* with money share one address here. Vectors that depend on the sentence come in P10.9 and P10.10.
> - **Opposites are neighbours.** *Good* and *bad* appear in the same surroundings, so their vectors are close. For sentiment this hurts.
> - **Preprocess exactly as the embedding did.** Lower case, hyphens, numbers: otherwise half of your words become `<UNK>` without any error message.
> - **Fine-tuning $\mathbf E$ on little data.** The words in your training set move, the others stay, and the map tears.
> - **Comparing perplexities** across different vocabularies or tokenizations. It is meaningless.

Check yourself.

> [!CHECKPOINT]
>
> 1. Vocabulary 10,000, embeddings of length 500. How long is $\boldsymbol\theta_t$? Will it be close to $\mathbf e_t$ for the same word? *(500. No: a word seldom stands next to itself.)*
> 2. Which hold for good embeddings: $\mathbf e_{boy}-\mathbf e_{girl}\approx\mathbf e_{brother}-\mathbf e_{sister}$, or $\approx\mathbf e_{sister}-\mathbf e_{brother}$? *(The first. Also $\mathbf e_{boy}-\mathbf e_{brother}\approx\mathbf e_{girl}-\mathbf e_{sister}$.)*
> 3. A pair occurs ten times more often than chance, $k=5$, $P_n$ = word frequency. Optimal score? *($\ln10-\ln5=0.69$.)*
> 4. Why not average the word vectors for *"not good"*? *(The average ignores order, and* not *is one small vote. What is needed is a function in which one word changes the effect of another.)*

---

## P10.6 — Sequence to Sequence, Beam Search and BLEU

### Step 1 — Intuition

*Jane visite l'Afrique en septembre.* You read the French sentence to the end, understand it, put the book down, and say it in English. Two different jobs: **reading** and **writing**. They need not have the same length, nor the same word order.

And when you write, you do not choose each word for itself. "Jane is going…" begins well, since *going* is a very common word after *is*. But it leads to "Jane is going to be visiting Africa in September", which is clumsier than "Jane is visiting Africa in September". A good first step can lead into a bad street.

> [!INTUITION]
> Looking for the best translation is like looking for the best route in a city at night. At each crossing you see only how bright the next street is.
>
> *Greedy search* always takes the brightest street. It is fast, and it may end in a yard.
>
> *Beam search* sends out three friends. After each crossing the three best routes so far continue, and the others are called back. That is not a guarantee, but it is much better than walking alone.

### Step 2 — Visual mental model

```text
 ENCODER reads                        DECODER writes
 x<1>    x<2>    ...  x<Tx>           Jane     is     visiting  ...  <EOS>
  |       |            |               ^       ^        ^              ^
 [a<1>]->[a<2>]-> ...[a<Tx>] =======> [s<1>]->[s<2>]->[s<3>]-> ... -->[s<Ty>]
                       |               ^       ^        ^
              ONE vector carries     <SOS>   Jane      is      (previous word)
              the whole sentence

 BEAM SEARCH, B = 3
 step 1:   in             jane            september          keep 3 of |V|
           |  \           |   \               |
 step 2:   in september   jane is  jane visits   ...         keep 3 of 3|V|
```

Replace the encoder by a convolutional network that reads an image, and the same decoder writes a caption: *"A cat sitting on a chair."* Goodfellow's Figure 12.5 makes the point in general: an encoder leads from one surface (French, an image) to a meaning, and a decoder from the meaning to another surface.

### Step 3 — Full development

#### The model

The decoder is the language model of P10.5 with one change. It does not start from the zero vector but from the encoder's summary. So it is a **conditional language model**:

$$
P(\mathbf y\mid\mathbf x)=\prod_{t=1}^{T_y}P\big(y^{\langle t\rangle}\mid\mathbf x,\,y^{\langle1\rangle},\dots,y^{\langle t-1\rangle}\big).
$$

(Cho et al. 2014; Sutskever et al. 2014.) Encoder and decoder are trained *together*, by maximum likelihood with teacher forcing, on pairs of sentences. The encoder models no probability of its own: nobody asks how likely the French sentence is. This is quiz question 1.

The summary can enter the decoder as its initial state, or as an extra input at every step, or both (Goodfellow §10.4).

#### Why not sample, and why not be greedy?

In P10.5 we *sampled*, because we wanted new dinosaurs. A translation should not be a surprise. We want

$$
\hat{\mathbf y}=\arg\max_{\mathbf y}P(\mathbf y\mid\mathbf x).
$$

There are $\lvert V\rvert^{T_y}$ candidates: for 10,000 words and ten positions, $10^{40}$. Exact search is impossible.

**Greedy** takes the best word at each step. But the maximum of a product over *dependent* choices is not the product of the maxima. Example: $P(\text{jane})=0.55$, $P(\text{in})=0.45$. Greedy takes *jane*. If all continuations of *jane* are mediocre and one continuation of *in* is excellent, we have lost at the first word, and there is no way back.

#### Beam search

Keep the $B$ best partial sentences (**beam width** $B$).

1. Compute $P(y^{\langle1\rangle}\mid\mathbf x)$ for all words. Keep the best $B$.
2. Extend each of them by every word: $B\lvert V\rvert$ candidates. Score the *whole* beginning, $P(y^{\langle1\rangle},y^{\langle2\rangle}\mid\mathbf x)=P(y^{\langle1\rangle}\mid\mathbf x)\,P(y^{\langle2\rangle}\mid\mathbf x,y^{\langle1\rangle})$. Keep the best $B$. It may happen that all survivors have the same first word.
3. Continue. A sentence that produces `<EOS>` is finished and goes into a list.

With $B=3$ you need only three copies of the decoder, whatever the size of the vocabulary. With $B=1$ you have greedy search again. With $B$ unlimited, exact search.

**How large?** In products, about 10 is common; 100 is already large; researchers who want the last tenth of a percent have used thousands. The gain from 1 to 10 is large, from 1000 to 3000 tiny. Time and memory grow in proportion to $B$.

Beam search has no guarantee. Breadth-first and depth-first search find the exact maximum, if you can wait.

#### Two refinements

**Logarithms.** A product of 400 factors of $0.1$ is $10^{-400}$, and your computer says $0$. So maximize the *sum* $\sum_t\log P(y^{\langle t\rangle}\mid\cdot)$. The logarithm is monotone, so the winner is the same.

**Length normalization.** Every further word multiplies by a number below 1. So the objective likes **short** sentences, for a reason that has nothing to do with translation. Divide by (a power of) the length:

$$
\boxed{\;\hat{\mathbf y}=\arg\max_{\mathbf y}\;\frac1{T_y^{\,\alpha}}\sum_{t=1}^{T_y}\log P\big(y^{\langle t\rangle}\mid\mathbf x,y^{\langle1\rangle},\dots,y^{\langle t-1\rangle}\big)\;}
$$

$\alpha=0$: no normalization. $\alpha=1$: the mean log-probability per word, in other words minus the log of the perplexity. $\alpha\approx0.7$ is a heuristic in between; tune it on the dev set. In practice: run the beam for, say, 30 steps, collect all finished sentences, and choose the best by this normalized score. (The Transformer paper uses $B=4$ and $\alpha=0.6$, with a slightly different penalty from Wu et al.)

**By hand.** Candidate 1 has three tokens and $P=0.18$; candidate 2 has six tokens and $P=0.1154$. Without normalization candidate 1 wins. With $\alpha=0.7$: $\ln0.18/3^{0.7}=-1.715/2.158=-0.795$, and $\ln0.1154/6^{0.7}=-2.159/3.505=-0.616$. Candidate 2 wins.

#### Whose fault is it?

Your system makes a mistake. Two components could be guilty: the **model**, which gives probabilities, and the **search**, which looks for the best one. If you do not ask, you will buy more computers for a larger beam, and possibly waste three months. (This is the error analysis of P8.8, applied to a system with two parts.)

Ask the model itself. Let $\mathbf y^*$ be the human translation and $\hat{\mathbf y}$ the output of your system, where $\mathbf y^*$ is clearly better. Compute both probabilities with the same network:

| Case | What happened | Guilty |
|---|---|---|
| $P(\mathbf y^*\mid\mathbf x)\gt P(\hat{\mathbf y}\mid\mathbf x)$ | the model *knew* that $\mathbf y^*$ is better; the search did not find it | **beam search** |
| $P(\mathbf y^*\mid\mathbf x)\le P(\hat{\mathbf y}\mid\mathbf x)$ | the model prefers the bad sentence; a perfect search would return it, or something worse | **the model** |

Go through the errors of your dev set, write a B or an M next to each, and count. Many B: widen the beam. Many M: more data, regularization, a better architecture.

The quiz gives an example. $\hat{\mathbf y}$ = *"I'm building an A Eye system in Silly con Valley"* has $1.09\cdot10^{-7}$, the correct sentence $7.21\cdot10^{-8}$. The model prefers nonsense. A wider beam will not help.

> [!PITFALL]
> **Compare the quantity that the search maximizes.** If you use length normalization, compare the *normalized* scores and not the probabilities. Otherwise you will blame the beam for doing exactly what you told it.

#### BLEU: grading without a human

A sentence has many good translations, so "percentage correct" does not work. Papineni et al. (2002) proposed: a translation is good if its pieces appear in the references of human translators. **BLEU** stands for *bilingual evaluation understudy*, like the actor who waits behind the stage in case the star falls ill.

Ng's example. Reference 1: *The cat is on the mat.* Reference 2: *There is a cat on the mat.*

**Precision has a hole.** The output *"the the the the the the the"* has seven words, and each of them appears in a reference. Precision $7/7$! So **clip**: a word gets credit at most as often as it occurs in any *single* reference. *The* occurs twice in reference 1, once in reference 2. Clipped precision: $2/7$.

**For $n$-grams** the same with pairs, triples, quadruples:

$$
p_n=\frac{\sum_{g}\min\big(\text{count}(g),\;\max_{\text{ref}}\text{count}_{\text{ref}}(g)\big)}{\sum_g\text{count}(g)}.
$$

Unigrams measure whether the right words are there, long $n$-grams whether they are in a fluent order.

**By hand**, for *"the cat the cat on the mat"*: the bigrams are *the cat* (2, clipped to 1), *cat the* (1, clipped to 0), *cat on* (1), *on the* (1), *the mat* (1). So $p_2=4/6$. In the same way $p_1=5/7$, $p_3=2/5$, $p_4=1/4$.

**Combine** by the geometric mean, with a **brevity penalty**:

$$
\boxed{\;\text{BLEU}=\mathrm{BP}\cdot\exp\Big(\frac14\sum_{n=1}^{4}\log p_n\Big),\qquad
\mathrm{BP}=\begin{cases}1&c\gt r\\ \exp(1-r/c)&c\le r\end{cases}\;}
$$

Here $c$ is the length of the output and $r$ the length of the reference nearest to it. Why a penalty? Precision asks only "is what you said right?" Whoever says little is rarely wrong. (Recall would be natural, but with several references it is not well defined.)

Our example: $(\frac57\cdot\frac46\cdot\frac25\cdot\frac14)^{1/4}=0.467$.

> [!WARNING]
> **Two slips on the slide** "Bleu details". It writes $\mathrm{BP}\cdot\exp(\frac14\sum p_n)$: the logarithm is missing (the course notes copy this). And the penalty is printed as $\exp(1-\text{output}/\text{reference})$: the fraction is upside down. With output 4 and reference 6, the slide gives $e^{1/3}=1.40$: a *bonus* for being short. The right value is $e^{-1/2}=0.61$.

BLEU was a great service: a single number, computed in a second, and translation research could suddenly move at the speed of experiments (P8.8). Know its limits. It is defined on a whole corpus, by adding up counts first; for single sentences, one missing 4-gram gives zero. It knows no synonyms. And values are only comparable with the same tokenization and the same references. For speech recognition, where there is one correct answer, one uses the word error rate instead.

### Step 4 — Algorithmic recipe

**Beam search with length normalization**

1. `beam = [(empty, 0.0)]`, `finished = []`.
2. Repeat up to a maximum length:
    - extend every sequence in the beam by every word, adding log-probabilities;
    - keep the best $B$;
    - move those that end in `<EOS>` to `finished`.
3. Return the finished sequence with the largest $\frac{1}{T_y^\alpha}\sum\log P$.

Cost: $O(B\,\lvert V\rvert\,T_y)$ scores, plus $B\,T_y$ steps of the decoder.

We take a tiny "translation model" given by a table, so small that we can also search exactly.

```python
# Block 12 — greedy decoding, beam search, exact search, and length normalization
import numpy as np, itertools
LM = {                                             # P(next word | words so far), given x
 "": dict(jane=.55, in_=.45),
 "jane": dict(is_=.60, visits=.40),
 "jane is_": dict(going=.60, visiting=.40),
 "jane is_ going": dict(to=1.), "jane is_ going to": dict(visit=.5, be=.5),
 "jane is_ going to visit": dict(africa=.6, soon=.4),
 "jane is_ going to be": dict(visiting=.7, there=.3),
 "jane is_ going to be visiting": dict(africa=.8, soon=.2),
 "jane is_ visiting": dict(africa=.9, soon=.1), "jane visits": dict(africa=.95, soon=.05),
 "in_": dict(september=.6, autumn=.4), "in_ september": dict(jane=.9, she=.1),
 "in_ september jane": dict(visits=.5, will=.5),
 "in_ september jane visits": dict(africa=.95, soon=.05)}
def nxt(p):
    if p in LM: return LM[p]
    if p.endswith("africa") and not p.startswith("in_"): return dict(in_september=.4, EOS=.6)
    return dict(EOS=1.)

def beam(B, alpha=0., T=12):
    live, done, looked = [("", 0., 0)], [], 0      # (words, sum of log P, length)
    for _ in range(T):
        cand = [((p + " " + w).strip(), s + np.log(q), n + 1)
                for p, s, n in live for w, q in nxt(p).items()]
        looked += len(cand)
        cand = sorted(cand, key=lambda c: -c[1])[:B]
        done += [c for c in cand if c[0].endswith("EOS")]
        live = [c for c in cand if not c[0].endswith("EOS")]
        if not live: break
    return max(done, key=lambda c: c[1] / c[2]**alpha), done, looked

for B in (1, 2, 3, 100):
    (s, lp, n), done, looked = beam(B)
    print(f"B = {B:3d}  P = {np.exp(lp):.4f}  candidates scored {looked:3d}   {s}")
_, done, _ = beam(100)
print("\nlength normalization: score = log P / T_y^alpha over all", len(done), "sentences")
for a in (0., .7, 1.):
    s, lp, n = max(done, key=lambda c: c[1] / c[2]**a)
    print(f"alpha = {a:.1f}  T_y = {n}  P = {np.exp(lp):.4f}   {s}")
print("\nunderflow: 0.1^400 =", 0.1**400, "  but 400 ln 0.1 = %.1f" % (400 * np.log(.1)))
```

```text
B =   1  P = 0.0356  candidates scored  13   jane is_ going to visit africa EOS
B =   2  P = 0.1154  candidates scored  23   in_ september jane visits africa EOS
B =   3  P = 0.1254  candidates scored  34   jane visits africa EOS
B = 100  P = 0.1800  candidates scored  49   in_ autumn EOS

length normalization: score = log P / T_y^alpha over all 18 sentences
alpha = 0.0  T_y = 3  P = 0.1800   in_ autumn EOS
alpha = 0.7  T_y = 6  P = 0.1154   in_ september jane visits africa EOS
alpha = 1.0  T_y = 6  P = 0.1154   in_ september jane visits africa EOS

underflow: 0.1^400 = 0.0   but 400 ln 0.1 = -921.0
```

Read it as a detective story.

- **Greedy** returns a correct, clumsy sentence with $P=0.036$. It took *jane*, then *is*, then *going*, and each time the brightest street.
- $B=2$ and $B=3$ find much better ones.
- The **exact** search finds the most probable sentence of all: *"in autumn"*. It is useless! It has lost Jane, and Africa. But it is short.

So the better search gave the worse translation. The small beam had *hidden* an error of the objective. This happens in real systems: quality sometimes falls when the beam becomes very wide. Length normalization repairs the objective, and then the exact search returns *"in september jane visits africa"*.

Now BLEU.

```python
# Block 13 — BLEU from scratch
import numpy as np
from collections import Counter
grams = lambda s, n: Counter(tuple(s[i:i+n]) for i in range(len(s) - n + 1))

def precision(cand, refs, n, clip=True):
    c = grams(cand, n)
    best = {g: max(grams(r, n)[g] for r in refs) for g in c}
    hit = sum(min(k, best[g]) if clip else k * (best[g] > 0) for g, k in c.items())
    return hit, sum(c.values())

def bleu(cand, refs, N=4):
    p = [precision(cand, refs, n) for n in range(1, N + 1)]
    c = len(cand);  r = min((abs(len(q) - c), len(q)) for q in refs)[1]     # closest length
    bp = 1. if c > r else np.exp(1 - r / c)
    geo = np.exp(np.mean([np.log(h / t) for h, t in p])) if all(h for h, _ in p) else 0.
    return bp * geo, bp, [h / t if t else 0 for h, t in p]

refs = ["the cat is on the mat".split(), "there is a cat on the mat".split()]
s = "the the the the the the the".split()
print("'the' x 7:  plain precision %d/%d,  clipped %d/%d"
      % (*precision(s, refs, 1, False), *precision(s, refs, 1)))
s = "the cat the cat on the mat".split()
for n in (1, 2, 3, 4): print(f"  p_{n} = %d/%d" % precision(s, refs, n), end="")
print("\n")
for s in ("the cat the cat on the mat", "there is a cat on the mat", "the cat is on",
          "a cat is sitting on the mat"):
    b, bp, p = bleu(s.split(), refs)
    print(f"{s:30s} BLEU {b:.3f}  BP {bp:.3f}  p = {np.round(p, 2)}")
c, r = 4, 6
print("\nbrevity penalty for output 4, reference 6: exp(1 - r/c) = %.3f, "
      "slide's exp(1 - c/r) = %.3f"
      % (np.exp(1 - r / c), np.exp(1 - c / r)))
print("without the logs, exp(mean p) runs from %.2f (nothing right) to %.2f (all right)"
      % (np.exp(0), np.exp(1)))
```

```text
'the' x 7:  plain precision 7/7,  clipped 2/7
  p_1 = 5/7  p_2 = 4/6  p_3 = 2/5  p_4 = 1/4

the cat the cat on the mat     BLEU 0.467  BP 1.000  p = [0.71 0.67 0.4  0.25]
there is a cat on the mat      BLEU 1.000  BP 1.000  p = [1. 1. 1. 1.]
the cat is on                  BLEU 0.607  BP 0.607  p = [1. 1. 1. 1.]
a cat is sitting on the mat    BLEU 0.000  BP 1.000  p = [0.86 0.67 0.2  0.  ]

brevity penalty for output 4, reference 6: exp(1 - r/c) = 0.607, slide's exp(1 - c/r) = 1.396
without the logs, exp(mean p) runs from 1.00 (nothing right) to 2.72 (all right)
```

The third sentence, *"the cat is on"*, has perfect precision in all four orders. Only the brevity penalty notices that half is missing. And the last one, *"a cat is sitting on the mat"*, is a fine translation with BLEU 0: none of its 4-grams is in a reference. That is why one does not judge single sentences by BLEU.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow et al. | Ng C5 W3 | Transformer paper |
|---|---|---|---|
| Encoder–decoder | §10.4: the context $C$ may be a vector *or a sequence of vectors* | "the same idea also writes captions" | keeps the frame, changes the blocks |
| Training | maximum likelihood, jointly | the same | the same, plus label smoothing |
| Search | not discussed here | complete, with error analysis | $B=4$, $\alpha=0.6$ |
| Evaluation | — | BLEU | 28.4 on English–German |
| History | neural models first *re-scored* the proposals of older systems, §12.4.5 | — | — |

You have met beam search's relatives. Viterbi (P6.4) is *exact*, because in a Markov chain the best path to a state does not depend on how it continues, so one survivor per state is enough. An RNN's state contains the whole past. Two beginnings never merge, and dynamic programming has nothing to hold on to. Beam search is Viterbi without its licence.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Adding raw probabilities** or multiplying hundreds of them. Use sums of logs.
> - **Comparing finished and unfinished sentences.** Collect finished ones separately, otherwise short ones crowd the beam.
> - **Forgetting `<EOS>` in the vocabulary.** The decoder then talks forever.
> - **Optimizing BLEU blindly.** It is an understudy, not the star. Read your outputs.

Check yourself.

> [!CHECKPOINT]
>
> 1. $B=3$, $\lvert V\rvert=10\,000$. How many candidates are scored at step 2, and how many decoder copies are needed? *(30,000; three.)*
> 2. Without normalization, are the outputs too short or too long? *(Too short: every factor is below 1.)*
> 3. In most errors $P(\mathbf y^*\mid\mathbf x)\gt P(\hat{\mathbf y}\mid\mathbf x)$. What do you improve? *(The search: a wider beam.)*
> 4. Output *"the cat"*, reference *"the cat is on the mat"*. $p_1$, $p_2$ and BP? *($1$, $1$, $e^{1-6/2}=0.135$.)*

---

## P10.7 — Attention and Explicit Memory

### Step 1 — Intuition

Ask a professional translator to translate a page. She will not read the whole page, close the book and then write the translation from memory. She looks at a part, writes a few words, looks again.

The encoder–decoder of P10.6 is the unfortunate colleague who must close the book. Whether the sentence has five words or sixty, it has to fit into **one vector of fixed length**. For short sentences that works. For long ones, details fall out.

> [!INTUITION]
> Attention lets the decoder keep the book open. Before it writes word $t$, it asks every input word: *"how much do you matter to me right now?"* The answers are turned into percentages, and the decoder reads the corresponding **mixture** of the input.
>
> When it writes *Africa*, perhaps 80% of the look goes to *l'Afrique*, and a little to its neighbours.

### Step 2 — Visual mental model

```text
                     s<t-1> ------>[  s<t>  ]------> yhat<t>
                       |               ^
       "what do I need now?"           | context<t> = sum_t' alpha<t,t'> a<t'>
                       v               |
              energies e<t,t'> --softmax--> alpha:  0.02  0.05  0.85  0.06  0.02
                       ^                              |     |     |     |     |
  annotations:       a<1>   a<2>   a<3>   a<4>   a<5>   (forward and backward states)
  input:             Jane  visite l'Afrique en  septembre
```

The encoder is a bidirectional RNN. Its state $\mathbf a^{\langle t'\rangle}=[\overrightarrow{\mathbf a}^{\langle t'\rangle};\overleftarrow{\mathbf a}^{\langle t'\rangle}]$ describes input word $t'$ *together with its surroundings*; Bahdanau calls it an **annotation**. All annotations are kept. The bottleneck is gone.

### Step 3 — Full development

#### The bottleneck

Ng draws BLEU against sentence length. Human translators stay high. The plain encoder–decoder is good up to about twenty words and then falls. Goodfellow says the same in words (§12.4.5.1): to press a sentence of 60 words into a vector can be done with a large enough network, trained long enough, but it is not an efficient way. Bahdanau, Cho and Bengio (2014) removed the cause instead: the context becomes a *sequence* of vectors, and the decoder learns to choose.

#### Bahdanau's additive attention

Two kinds of time step: $t'$ counts input words, $t$ output words.

**1. Energies.** A small network with one hidden layer compares the previous decoder state with each annotation:

$$
e^{\langle t,t'\rangle}=\mathbf v^\top\tanh\big(\mathbf W_s\,\mathbf s^{\langle t-1\rangle}+\mathbf W_h\,\mathbf a^{\langle t'\rangle}\big).
$$

It is called **additive** because the two vectors are added after their projections. (Stacking $[\mathbf s;\mathbf a]$ and applying one matrix, as in the lab, is the same thing.)

**2. Weights.** A softmax over the *input* positions:

$$
\alpha^{\langle t,t'\rangle}=\frac{\exp(e^{\langle t,t'\rangle})}{\sum_{t''=1}^{T_x}\exp(e^{\langle t,t''\rangle})},\qquad\sum_{t'}\alpha^{\langle t,t'\rangle}=1 .
$$

Read $\alpha^{\langle t,t'\rangle}$ as: the attention that output $t$ pays to input $t'$.

**3. Context.** A weighted average, different for each output step:

$$
\boxed{\;\mathbf{context}^{\langle t\rangle}=\sum_{t'=1}^{T_x}\alpha^{\langle t,t'\rangle}\,\mathbf a^{\langle t'\rangle}\;}
$$

**4. Decode.** $\mathbf s^{\langle t\rangle}=\mathrm{RNN}(\mathbf s^{\langle t-1\rangle},[\mathbf{context}^{\langle t\rangle};\mathbf y^{\langle t-1\rangle}])$, then a softmax for the word.

**Why $\mathbf s^{\langle t-1\rangle}$ and not $\mathbf s^{\langle t\rangle}$?** Because $\mathbf s^{\langle t\rangle}$ needs the context, which needs $\alpha$, which needs the energies. At this moment $\mathbf s^{\langle t\rangle}$ does not exist yet (quiz question 7).

**By hand.** Three annotations $(1,0)$, $(0,1)$, $(1,1)$ and energies $(1,3,0)$. Then $e^1,e^3,e^0=2.72,\,20.09,\,1$ with sum $23.80$, so $\alpha=(0.114,\,0.844,\,0.042)$, and the context is $(0.114+0.042,\;0.844+0.042)=(0.156,\,0.886)$: nearly the second annotation.

#### Why it can be learned

*Nobody tells the network which word belongs to which.* It learns the alignment as a by-product of translating. This works because the look is **soft**. Pointing at exactly one word would be cheaper, but a choice has no derivative. A weighted average has one. Differentiate the context with respect to one energy, using the softmax derivative $\partial\alpha_i/\partial e_j=\alpha_i(\delta_{ij}-\alpha_j)$:

$$
\frac{\partial\,\mathbf{context}}{\partial e_j}=\sum_i\alpha_i(\delta_{ij}-\alpha_j)\mathbf a_i=\alpha_j\,(\mathbf a_j-\mathbf{context}).
$$

A lovely formula. Raising energy $j$ pulls the context towards annotation $j$. If the loss wants the context to move in that direction, the energy rises. But look at the factor $\alpha_j$: a position that gets almost no attention also gets almost no gradient. Remember this for the factor $1/\sqrt{d_k}$ in P10.9.

There is a second gift. From the loss at output step $t$ to input word $t'$ there is now a **direct path**: one weight, one sum. The gradient need not travel through all the steps of the encoder. Attention is a skip connection with learned, data-dependent strength.

**The price.** $T_x\cdot T_y$ energies. For sentences that is acceptable; for a book it is not.

#### Where else?

- **Image captions** (Xu et al. 2015): the annotations are the cells of a convolutional feature map. While the network writes *frisbee*, it looks at the frisbee.
- **Dates**, the lab: *"Tuesday 09 Oct 1993"* becomes `1993-10-09`. A bidirectional LSTM with 32 units per direction reads 30 characters, an LSTM with 64 units writes 10. When it writes the year, the attention map lights up at the year. In this lab the decoder does *not* receive its previous output. A good exercise: why is that acceptable here and not in translation? (In a date, the next character hardly depends on the previous one once the input is known.)

#### Explicit memory

Goodfellow §10.12 looks at the same idea from further away. Neural networks are good at **implicit** knowledge: how a cat looks, how to ride a bicycle. They are bad at **facts**: *"the meeting is at 3 p.m. in room 141"*. SGD needs many repetitions to press a fact into the weights, and even then it is stored imprecisely. What is missing is something like our working memory.

**Memory networks** (Weston et al. 2014) and the **neural Turing machine**, NTM (Graves et al. 2014) give the network a table of memory cells $\mathbf M_1,\dots,\mathbf M_N$, each a vector, and a controller that reads and writes.

*Reading* is attention: $\mathbf r=\sum_iw_i\mathbf M_i$ with weights that sum to 1. *Writing* changes every cell a little, in proportion to its weight: first erase, then add,

$$
\mathbf M_i\leftarrow\mathbf M_i\odot(1-w_i\,\mathbf{erase})+w_i\,\mathbf{add}.
$$

An exact integer address has no gradient; that is why many cells are touched at the same time.

*Two ways to choose the weights.*

- **By content**: "give me the song with the line about the yellow submarine". The controller produces a key $\mathbf k$, and $w_i\propto\exp(\beta\cos(\mathbf k,\mathbf M_i))$. A large $\beta$ focuses sharply.
- **By location**: "give me slot 347", or "the slot after the last one". The NTM shifts its previous weights and sharpens them.

Why should cells be *vectors* and not single numbers as in the LSTM? Because looking up is expensive, so each look should bring much; and because you can recognize a vector by a part of it, which is impossible for one number.

A memory that is mostly copied passes information and gradients over long times, for the same reason as the LSTM cell. One may also choose a single cell at random and read only it (*hard* attention); this needs special gradient estimators (Goodfellow §20.9) and is harder to train.

The lesson to take along: **query, keys, values**. A query is compared with keys, and a mixture of values comes back. In Bahdanau's model the query is $\mathbf s^{\langle t-1\rangle}$, and the annotations are keys and values at the same time. P10.9 is built from nothing else.

### Step 4 — Algorithmic recipe

**One decoding step with attention**

1. Encoder once: all annotations, shape $(m,T_x,2n_a)$.
2. Copy $\mathbf s^{\langle t-1\rangle}$ to all $T_x$ positions and concatenate: $(m,T_x,n_s+2n_a)$.
3. Small network → energies $(m,T_x,1)$. Padding: set those energies to $-10^9$.
4. Softmax **over the axis $T_x$**. (In Keras the default axis is the last one, which has length 1 here. The result would be 1 everywhere. The lab provides its own softmax for this reason.)
5. Weighted sum → context $(m,2n_a)$. One decoder step. Use the *same* small network at every $t$.

Cost: $O(T_xT_y)$ energies.

Is the bottleneck real? Two networks learn to translate a toy language: every word gets replaced and the order is reversed. They differ in one line.

```python
# Block 14 — Bahdanau attention against a fixed vector, on sentences of growing length
import torch, torch.nn as nn
torch.manual_seed(0);  torch.set_num_threads(2);  K, Lmax = 10, 15
code = torch.randperm(K)                           # a toy language pair: translate every
def batch(n, lo=2, hi=Lmax):                       # word, and reverse the word order
    L = int(torch.randint(lo, hi + 1, (1,)));  x = torch.randint(K, (n, L))
    return x, code[x].flip(1)
hot = lambda i: nn.functional.one_hot(i, K).float()

class Translator(nn.Module):
    def __init__(self, attention, n_a=32, n_s=64):
        super().__init__();  self.attention, self.n_s = attention, n_s
        self.enc = nn.GRU(K, n_a, batch_first=True, bidirectional=True)
        self.e = nn.Sequential(nn.Linear(n_s + 2 * n_a, 32), nn.Tanh(), nn.Linear(32, 1))
        self.init = nn.Linear(2 * n_a, n_s)
        self.dec = nn.GRUCell(2 * n_a + K, n_s);  self.out = nn.Linear(n_s, K)
    def forward(self, x, y=None):                  # y given: teacher forcing
        a, h = self.enc(hot(x));  fixed = torch.cat([h[0], h[1]], 1)
        s, prev = self.init(fixed).tanh(), a.new_zeros(len(x), K);  L, A = [], []
        for t in range(x.shape[1]):
            if self.attention:
                e = self.e(torch.cat([s[:, None].expand(-1, x.shape[1], -1), a], 2))[:, :, 0]
                alpha = e.softmax(1);  A.append(alpha)               # sums to 1 over t'
                context = (alpha[:, :, None] * a).sum(1)
            else: context = fixed                  # the same vector at every step
            s = self.dec(torch.cat([context, prev], 1), s);  L.append(self.out(s))
            prev = hot(L[-1].argmax(1) if y is None else y[:, t])
        return torch.stack(L, 1), A

lengths = (3, 6, 9, 12, 15);  print("words right, by sentence length ", lengths)
for attention in (False, True):
    net = Translator(attention);  opt = torch.optim.Adam(net.parameters(), 8e-3)
    for it in range(700):
        x, y = batch(64)
        loss = nn.functional.cross_entropy(net(x, y)[0].flatten(0, 1), y.flatten())
        opt.zero_grad();  loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.);  opt.step()
    with torch.no_grad():
        r = [(net(x)[0].argmax(2) == y).float().mean().item() for x, y in
             (batch(300, L, L) for L in lengths)]
    print(f"  {'attention' if attention else 'fixed vector':14s}" +
          "".join(f"{v:8.3f}" for v in r))
x, y = batch(1, 6, 6)
with torch.no_grad(): P, A = net(x)
print("\nattention weights, one 6-word sentence (rows: output t, columns: input t')")
for a in A: print("   " + " ".join(f"{v:.2f}" for v in a[0]))
```

```text
words right, by sentence length  (3, 6, 9, 12, 15)
  fixed vector     1.000   0.960   0.780   0.597   0.468
  attention        1.000   0.983   0.974   0.930   0.898

attention weights, one 6-word sentence (rows: output t, columns: input t')
   0.07 0.15 0.16 0.14 0.27 0.20
   0.00 0.02 0.09 0.18 0.48 0.23
   0.00 0.02 0.09 0.33 0.52 0.04
   0.01 0.04 0.61 0.33 0.00 0.00
   0.01 0.16 0.83 0.00 0.00 0.00
   0.33 0.65 0.02 0.00 0.00 0.00
```

At three words both are perfect. At fifteen, the fixed vector gets less than half of the words right, attention 90%. This is Ng's BLEU curve on your laptop.

Now read the weights honestly. The language reverses the order, so you expect a diagonal from the upper right to the lower left. Roughly you see it. But it is blurred, and the first row is almost flat. Two reasons. An annotation of a bidirectional RNN also knows its *neighbours*, so looking one place to the side does no harm. And the last input words are still fresh in the initial state of the decoder, so at the first step it hardly needs to look. *An attention map shows where the network looked, not why, and not what it would have done without looking.*

And the memory of the neural Turing machine:

```python
# Block 22 — how a Neural Turing Machine points at its memory
import numpy as np
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
cos = lambda M, k: M @ k / np.linalg.norm(M, axis=1) / np.linalg.norm(k)
M = np.array([[1, 0, 0], [0, 1, 0], [.9, .1, .2], [0, 0, 1], [0, .7, .7]])     # 5 cells
k = np.array([1, 0, .1]);  prev = np.array([0, 0, 0, 1., 0])
np.set_printoptions(precision=3, suppress=True)
for beta in (1, 20): print(f"content weights, beta = {beta:2d}:", softmax(beta * cos(M, k)))
def address(M, k, beta, gate, shift, gamma, prev):
    w = gate * softmax(beta * cos(M, k)) + (1 - gate) * prev         # content or last place
    w = sum(s * np.roll(w, d) for d, s in zip((-1, 0, 1), shift))    # move the head
    w = w**gamma;  return w / w.sum()                                # sharpen
w = address(M, k, 20, 0., (0, .1, .9), 1, prev)
print("location: shift by one, blurred:   ", w)
w = address(M, k, 20, 0., (0, .1, .9), 3, prev)
print("location: shift by one, sharpened: ", w)
print("read r = sum_i w_i M_i =", w @ M)
erase, add = np.array([1, 1, 1.]), np.array([.5, .5, 0])
M2 = M * (1 - np.outer(w, erase)) + np.outer(w, add);  print("cell 5 after the write:", M2[4])
```

```text
content weights, beta =  1: [0.316 0.117 0.313 0.129 0.125]
content weights, beta = 20: [0.539 0.    0.461 0.    0.   ]
location: shift by one, blurred:    [0.  0.  0.  0.1 0.9]
location: shift by one, sharpened:  [0.    0.    0.    0.001 0.999]
read r = sum_i w_i M_i = [0.    0.699 0.7  ]
cell 5 after the write: [0.499 0.5   0.001]
```

With $\beta=1$ the head looks everywhere; with $\beta=20$ it finds the two cells that resemble the key. The second part moves the head by one cell without asking for the content. Shifting blurs the focus (0.9 and 0.1), and sharpening repairs it. The write replaces cell 5, and nothing else, by a new vector. All of it is differentiable.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow et al. | Ng C5 W3 |
|---|---|---|
| Motivation | 60 words in one vector; reading, storing and using as three parts | BLEU falls with length |
| Energies | "relevance scores" from another part of the model | a small network of $\mathbf s^{\langle t-1\rangle}$ and $\mathbf a^{\langle t'\rangle}$ |
| Soft or hard | soft, because indexing has no gradient | soft |
| Memory | memory networks, NTM, content and location | — |
| Origin | handwriting generation (Graves 2013), attention moving only forward | Bahdanau et al. |

An older relative is hidden in P3.2: the kernel regression of Nadaraya and Watson, $\hat y=\sum_i\frac{k(x,x_i)}{\sum_jk(x,x_j)}\,y_i$. Query $x$, keys $x_i$, values $y_i$. Attention is kernel regression with a learned kernel, learned keys and learned values.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Softmax over the wrong axis.** Check that the weights sum to 1 over the *input* positions.
> - **Attention to padding.** Mask it, or short sentences in long batches are diluted.
> - **A ReLU on the energies.** The lab's last layer uses it. It works there, but all negative energies become the same zero, and a word can no longer be pushed below the others. A linear output is the normal choice.
> - **Attention maps as explanations.** They are hints.

Check yourself.

> [!CHECKPOINT]
>
> 1. When does attention help most, compared with the plain encoder–decoder? *(When $T_x$ is large.)*
> 2. $T_x=30$, $T_y=10$. How many energies, and how many sets of attention parameters? *(300; one.)*
> 3. All energies are equal. What is the context? *(The mean of the annotations.)*
> 4. What do you lose if you point at exactly one word? *(The gradient with respect to the choice.)*

---

## P10.8 — Speech Recognition and Audio

### Step 1 — Intuition

Somebody says "the quick brown fox". A microphone measures the air pressure 44,100 times per second. After two seconds you have 88,200 numbers, and you want 19 characters.

The new difficulty is not the length. It is that *nobody tells you where the letters are*. The label says "the quick brown fox". It does not say that the *q* begins after 410 milliseconds. People speak slowly and quickly, they stretch vowels and they pause.

> [!INTUITION]
> Imagine a typist with a strange machine: every hundredth of a second she **must** press a key. For a long *e* she presses *e e e e*. For silence, or when she is not sure, she presses a special key, the **blank**. Afterwards a second person cleans the strip of paper: repeated letters are merged, and blanks are removed.
>
> `ttt_h_eee___ ___qqq__` becomes `the q`.
>
> We do not care *when* she pressed the *t*. Every strip that cleans up to the right text is fine. That is the idea of **CTC**.

### Step 2 — Visual mental model

**From air to a picture.** Cut the sound into short, overlapping windows. For each window, a Fourier transform tells how much energy there is at each frequency. Put these columns side by side:

```text
 frequency
   ^   . . : : . . . . . : # : . .
   |   . : # # : . . . : # # # : .        a SPECTROGRAM: time goes to the right,
   |   : # # # # : . : # # # # # :        pitch goes up, dark = loud
   |   . : : : . . . . : : : : . .
   +-----------------------------------> time
```

In the trigger-word lab, ten seconds at 44,100 Hz are 441,000 numbers. Windows of 200 samples, each moved on by 80, give $\lfloor(441\,000-200)/80\rfloor+1=5511$ columns, with $200/2+1=101$ frequencies each. So $T_x=5511$, and $\mathbf x^{\langle t\rangle}\in\mathbb R^{101}$. Our ear does something similar: in the cochlea, different places respond to different frequencies.

### Step 3 — Full development

#### A short history

The task (Goodfellow 12.4): $f^*(\mathbf X)=\arg\max_{\mathbf y}P(\mathbf y\mid\mathbf X)$.

**1980s to about 2010: GMM-HMM.** People believed that one needs **phonemes**, the elementary sounds of a language. A hidden Markov model (P6.4) generates a sequence of phoneme parts: beginning, middle, end. In each state, a Gaussian mixture (P5.2) generates a short piece of sound. Neural networks reached the same quality around 1990, but the industry had invested so much in the other system that nobody wanted to change.

**2009 to 2012: DNN-HMM hybrids.** Keep the HMM, replace the mixtures by a deep network that looks at a window of frames and predicts the state. One detail is instructive. The HMM needs $p(\mathbf x\mid s)$, but a network gives $P(s\mid\mathbf x)$. Bayes' rule helps:

$$
p(\mathbf x\mid s)=\frac{P(s\mid\mathbf x)\,p(\mathbf x)}{P(s)}\;\propto\;\frac{P(s\mid\mathbf x)}{P(s)}.
$$

Divide the network's output by the frequency of the state; $p(\mathbf x)$ is the same for all paths. The first of these networks were pretrained with RBMs (Part 11). On the TIMIT benchmark the phoneme error fell from about 26% to 20.7%; in large systems the word error fell by around 30%, after ten years of near standstill. Later, with more data, ReLU and dropout, the pretraining turned out to be unnecessary. Convolutional networks followed, which treat the spectrogram as an image.

**From 2013: end to end.** Graves et al. removed the HMM: a deep LSTM with CTC reached 17.7% on TIMIT. Phonemes are no longer needed either. With enough data (industrial systems use ten to a hundred thousand hours, says Ng) the network learns letters directly.

Two end-to-end designs: **attention** (P10.7), with the spectrogram as input and letters as output; or **CTC**.

#### CTC: connectionist temporal classification

Graves et al. 2006. The network, for instance a bidirectional LSTM, gives for every frame $t=1,\dots,T$ a softmax over all characters **plus a blank**, written `_`. A **path** $\pi$ is one symbol per frame. Given the audio, the frames are treated as independent:

$$
P(\pi\mid\mathbf x)=\prod_{t=1}^{T}\hat y^{\langle t\rangle}_{\pi_t}.
$$

Let $\mathcal B$ be the cleaning rule: **first merge repeated symbols, then remove blanks.** Then

$$
\boxed{\;P(\mathbf y\mid\mathbf x)=\sum_{\pi:\,\mathcal B(\pi)=\mathbf y}\;\prod_{t=1}^{T}\hat y^{\langle t\rangle}_{\pi_t},\qquad\mathcal L=-\log P(\mathbf y\mid\mathbf x)\;}
$$

The alignment is a hidden variable, and we sum it out. That is the idea of EM and of HMMs (P5.3, P6.4).

**What is the blank for?** Two jobs. It means "nothing new". And it separates true double letters. `cooookbook` would become *cokbok*; to write *cookbook*, a blank must stand between the two *o*'s: `c o _ o k b o _ o k`. So a text needs at least (its length + number of double letters) frames: here $8+2=10$.

**How to sum over so many paths?** For 1000 frames and 28 symbols there are $28^{1000}$. Use dynamic programming, as in the forward algorithm. Insert blanks everywhere: $\mathbf z=(\_,y_1,\_,y_2,\_,\dots,y_L,\_)$, of length $S=2L+1$. Let $\alpha_t(s)$ be the total probability of all path beginnings that have arrived at $z_s$ at time $t$. Where can they come from? From the same symbol, from the one before, or, by jumping over a blank, from two before, but only if the two letters differ:

$$
\alpha_t(s)=\hat y^{\langle t\rangle}_{z_s}\Big[\alpha_{t-1}(s)+\alpha_{t-1}(s-1)+\mathbb 1\big[z_s\neq\_,\;z_s\neq z_{s-2}\big]\,\alpha_{t-1}(s-2)\Big].
$$

Start: $\alpha_1(1)=\hat y^{\langle1\rangle}_{\_}$, $\alpha_1(2)=\hat y^{\langle1\rangle}_{y_1}$. End: $P(\mathbf y\mid\mathbf x)=\alpha_T(S)+\alpha_T(S-1)$. Cost: $O(TL)$ instead of exponential. Everything is made of sums and products, so backpropagation does the rest. (In real code, work with logarithms.)

**By hand.** Two frames, symbols blank and *a*, $\hat y=(0.6,0.4)$ in both. Which paths give *a*? `aa`, `a_`, `_a`: $0.16+0.24+0.24=0.64$. The path `__` has $0.36$ and gives the empty text. But 0.36 is larger than each single one of the others! So the most probable *path* leads to the wrong *text*. **Greedy decoding of CTC is an approximation**; a beam search over texts, adding up paths, does better.

> [!NOTE]
> **What CTC cannot do.** Given the audio, each frame votes alone. The model itself does not know that after *q* comes *u*, apart from what the recurrent layers put into the frames. That is why a CTC network is often decoded together with a language model (P10.5). Attention models have a language model inside, because the decoder sees its own past output. But they can, in theory, jump back and forth in the audio, which speech never does. CTC only moves forward.

#### Trigger word detection

*"Okay Google"*, *"Hey Siri"*. A small task with few data, and a school of practical thinking. The lab detects the word *activate* in ten seconds of sound.

**Data.** Nobody has recordings of ten seconds with exact labels. So **synthesize** them: take background noise, lay 0 to 4 recordings of *activate* and 0 to 2 other words over it, at random times without overlap. Since you placed them yourself, the labels are exact and free. But the **development set** is real, recorded sound, labelled by hand. Rule of P8.8: the dev set must look like the future.

**Labels.** $T_y=1375$ steps. The label is 0, and after the *end* of a trigger word it is 1. Why not one single 1? Because then the ones are 0.07% of the labels, and the network says "0" for ever, with excellent accuracy. The lab sets **50 consecutive ones**. It is a small hack that changes the balance, and also says honestly that it does not matter whether the chime comes 50 milliseconds later.

**Network.** Conv1D (196 filters of length 15, stride 4): it extracts features and shortens the sequence, $\lfloor(5511-15)/4\rfloor+1=1375$. Then two GRU layers with 128 units, and a sigmoid at each step with shared weights. **Unidirectional!** A bidirectional network would have to hear the ten seconds to the end before answering.

**Evaluation.** With labels that are mostly 0, accuracy is worthless (the all-zeros network gets over 90%). Use precision, recall and $F_1$ per *event*. After a detection, be silent for a while, so that one word gives one chime.

> [!WARNING]
> **Dropout of 0.8.** The lab text asks for dropout "using a keep rate of 0.8", but the code is `Dropout(0.8)`. In Keras the argument is the fraction to *drop*. So this network throws away 80% of its activations, in four places. If you train it yourself, write `Dropout(0.2)`. (The confusion has a history: Course 2 works with `keep_prob`, P8.2.)

### Step 4 — Algorithmic recipe

**CTC training step**

1. Spectrogram → network → log-softmax over $K$ characters + blank, for each frame.
2. Check $T\ge L+\text{number of doubles}$. If not, the loss is infinite.
3. Forward recursion over $(t,s)$, in the log domain. Loss $=-\log P$.
4. Backpropagate. Decode with a beam, and a language model if you have one.

We check the recursion against brute force, which is possible for 7 frames, and against PyTorch.

```python
# Block 15 — CTC: collapse, forward algorithm, brute force, and torch.ctc_loss
import numpy as np, itertools, torch
def collapse(path, blank=0):                       # merge repeats first, then drop blanks
    return [k for k, _ in itertools.groupby(path) if k != blank]
print("ttt_h_eee___ ___qqq__  ->", "".join(k for k, _ in
      itertools.groupby("ttt_h_eee___ ___qqq__") if k != "_"))

def ctc_forward(P, y, blank=0):                    # P: T x K, columns = symbols
    z = [blank] + [s for c in y for s in (c, blank)];  S = len(z)
    al = np.zeros(S);  al[0], al[1] = P[0, z[0]], P[0, z[1]]
    for t in range(1, len(P)):
        new = np.zeros(S)
        for s in range(S):
            a = al[s] + (al[s-1] if s > 0 else 0)
            if s > 1 and z[s] != blank and z[s] != z[s-2]: a += al[s-2]   # skip the blank
            new[s] = a * P[t, z[s]]
        al = new
    return al[-1] + al[-2]

rng = np.random.default_rng(0);  T, K = 7, 4
P = np.exp(rng.normal(size=(T, K)));  P /= P.sum(1, keepdims=True)
for y in ([1, 2, 3], [1, 1, 2]):
    paths = [p for p in itertools.product(range(K), repeat=T) if collapse(p) == y]
    brute = sum(np.prod(P[range(T), p]) for p in paths);  f = ctc_forward(P, y)
    L = torch.nn.functional.ctc_loss(torch.tensor(np.log(P))[:, None], torch.tensor([y]),
                                     [T], [len(y)], reduction="sum").item()
    print(f"y = {y}: {len(paths):4d} of {K**T} paths,  brute {brute:.6f},  "
          f"forward {f:.6f},  torch {np.exp(-L):.6f}")

P = np.array([[.6, .4], [.6, .4]])                 # columns: blank, 'a'
print("\nbest path (_,_) has P = %.2f and collapses to ''" % (.6 * .6))
print("but P('a') = %.2f, summed over aa, a_, _a" % ctc_forward(P, [1]))
```

```text
ttt_h_eee___ ___qqq__  -> the q
y = [1, 2, 3]:  210 of 16384 paths,  brute 0.005310,  forward 0.005310,  torch 0.005310
y = [1, 1, 2]:   84 of 16384 paths,  brute 0.000593,  forward 0.000593,  torch 0.000593

best path (_,_) has P = 0.36 and collapses to ''
but P('a') = 0.64, summed over aa, a_, _a
```

Three independent ways, the same numbers. Note that *(1,1,2)* has fewer valid paths than *(1,2,3)*, 84 against 210: the double letter forces a blank.

And the trigger word, in miniature: noise with 8 "frequencies", a word that is a fixed pattern of 24 frames, and other words that should not trigger.

```python
# Block 16 — trigger-word detection: labels, shapes, the accuracy trap, one 1 or many
import numpy as np, torch, torch.nn as nn
print("Conv1D output length: (5511 - 15) // 4 + 1 =", (5511 - 15) // 4 + 1)
print("a trigger ending at 6000 ms ends at output step", int(6000 * 1375 / 10000.))
torch.manual_seed(0);  torch.set_num_threads(2);  rng = np.random.default_rng(0)
Tx, F, K, S = 303, 8, 15, 4;  Ty = (Tx - K) // S + 1
word = rng.normal(size=(24, F));  other = rng.normal(size=(24, F))
def make(n, ones):                                 # noise + 0-2 trigger words + 0-2 others
    X = rng.normal(size=(n, Tx, F)).astype("f") * .8;  Y = np.zeros((n, Ty), "f");  ends = []
    for i in range(n):
        slots = rng.permutation(5);  k = rng.integers(0, 3);  E = []
        for j, sl in enumerate(slots[:k + rng.integers(0, 3)]):
            b = sl * 55 + rng.integers(0, 30);  X[i, b:b+24] += word if j < k else other
            if j < k: e = int((b + 24) * Ty / Tx);  Y[i, e+1:e+1+ones] = 1;  E.append(e)
        ends.append(sorted(E))
    return torch.tensor(X), torch.tensor(Y), ends

class Net(nn.Module):
    def __init__(self):
        super().__init__();  self.c = nn.Conv1d(F, 32, K, S)
        self.g = nn.GRU(32, 32, batch_first=True)
        self.o = nn.Linear(32, 1)
    def forward(self, x):                          # a forward-only GRU: usable in real time
        return self.o(self.g(self.c(x.transpose(1, 2)).relu().transpose(1, 2))[0])[..., 0]

def detections(p):                                 # chime on p > .5, then stay quiet 8 steps
    out, last = [], -99
    for t, v in enumerate(p):
        if v > .5 and t - last > 8: out.append(t);  last = t
    return out
print("\nones after each trigger   share of 1s   all-zeros accuracy   "
      "net accuracy   precision  recall")
for ones in (1, 8):
    torch.manual_seed(1);  net = Net();  opt = torch.optim.Adam(net.parameters(), .005)
    for _ in range(150):
        x, y, _ = make(32, ones)
        loss = nn.functional.binary_cross_entropy_with_logits(net(x), y)
        opt.zero_grad();  loss.backward();  opt.step()
    x, y, ends = make(400, ones);  p = net(x).sigmoid().detach();  tp = fp = tot = 0
    for q, E in zip(p.numpy(), ends):
        D = detections(q);  hit = {e for e in E if any(0 <= d - e <= 8 for d in D)}
        tp += len(hit);  tot += len(E)
        fp += sum(not any(0 <= d - e <= 8 for e in E) for d in D)
    print(f"{ones:12d} {y.mean().item():22.3f} {1 - y.mean().item():18.3f} "
          f"{((p > .5) == y).float().mean().item():15.3f} "
          f"{tp / max(tp + fp, 1):13.3f} {tp / tot:8.3f}")
```

```text
Conv1D output length: (5511 - 15) // 4 + 1 = 1375
a trigger ending at 6000 ms ends at output step 825

ones after each trigger   share of 1s   all-zeros accuracy   net accuracy   precision  recall
           1                  0.013              0.987           0.987         0.000    0.000
           8                  0.113              0.887           0.983         0.995    0.995
```

With a single 1 after each trigger, the accuracy is 98.7%, and the detector has never detected anything. It is exactly the all-zeros network. With eight ones, precision and recall are both 99.5%. We changed neither the network nor the amount of data. *We changed the question.* (Given much more training, the first network would probably start to learn as well; the point is how hard you make it.)

### Step 5 — Cross-book synthesis

| Topic | Goodfellow §12.3 | Ng C5 W3 | Elsewhere in this guide |
|---|---|---|---|
| Classical systems | GMM-HMM, then hybrids, with numbers | "hand-engineered phonemes" | P6.4, P5.2 |
| End-to-end | deep LSTM with CTC; learned alignments | attention, or CTC with its collapse rule | P10.7 |
| The sum over alignments | named, not derived | not derived | derived here |
| Trigger words | — | complete lab | P8.8: skewed data, synthetic data |

Mitchell (§4.8.3) and Goodfellow mention the ancestor of it all, the **time-delay network**: a convolution over time, used for phonemes in the late 1980s. The Conv1D layer in the trigger-word network is its grandchild.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **The wrong order of cleaning.** Merge first, then remove blanks. The other way round, `o_o` becomes `o`.
> - **The blank is not the space.** The space between two words is an ordinary character.
> - **Synthetic data with too little variety.** If you have one hour of street noise and ten thousand hours of speech, the network learns that hour by heart.
> - **Labels before the end of the word.** The network would have to guess the future.

Check yourself.

> [!CHECKPOINT]
>
> 1. What does `__c_oo_o_kk___b_ooooo__oo__kkk` collapse to? *(cookbook.)*
> 2. How many frames does "hello" need at least? *(6.)*
> 3. A trigger word ends after 6 s; $T_y=1375$ for 10 s. Which labels are 1, if you set 50? *(Word ends at step $\lfloor0.6\cdot1375\rfloor=825$; steps 826 to 875.)*
> 4. Why does a CTC output with probability 0.36 for the empty path not mean that the empty text is most likely? *(Other texts collect the probability of several paths: here 0.64.)*

---

## P10.9 — The Transformer

### Step 1 — Intuition

Look at P10.7 again and ask a rude question. The decoder can look at every input word directly. So what are the recurrent connections still good for?

They cost us dearly. Step 30 must wait for step 29. And inside the encoder, a message from word 1 to word 30 still passes through 29 stations. Vaswani et al. (2017) gave the answer as the title of their paper: **Attention Is All You Need**. Throw the recurrence away. Let every word look at every other word, all at the same time.

> [!INTUITION]
> Imagine a room full of people, one for each word. In an RNN they stand in a line and whisper to the next one. In a Transformer they sit around a table.
>
> Everyone writes three notes.
>
> - A **query**: *"I am a pronoun. Which noun am I standing for?"*
> - A **key**, which hangs around the neck like a badge: *"I am an animal, singular."*
> - A **value**: what I am willing to tell those who are interested in me.
>
> Everyone compares his own query with all badges, and collects a mixture of the values, mostly from those who fit best. After this round *it* knows that it is the animal. Then the next round begins, with better informed people.

### Step 2 — Visual mental model

Look at **panel B** of the figure in P10.3. Each row is one word that asks, each column a word that is asked, and every row sums to 1. Go to the row *it*. The darkest cell is at *animal*. In the sentence *"The animal didn't cross because it was tired"* this is exactly what you did in your head. (The picture is a schematic, drawn to show the idea, not taken from a trained network.)

And here is the whole machine.

```mermaid
flowchart LR
    subgraph ENC["<b>ENCODER</b> — colored boxes repeated N = 6 times"]
        direction TB
        IN["Input tokens<br/>Jane visite l'Afrique …"] --> IE["Embedding × √d<br/>+ positional encoding"]
        IE --> E1["Multi-Head Self-Attention<br/>Q, K, V from the layer below<br/><i>padding mask</i>"]
        E1 --> E2["Add and Norm"]
        E2 --> E3["Feed-Forward<br/>each position alone<br/>512 → 2048 → 512"]
        E3 --> E4["Add and Norm"]
        E4 --> EO["Encoder output<br/>one row per input token"]
    end
    subgraph DEC["<b>DECODER</b> — colored boxes repeated N = 6 times"]
        direction TB
        OUT["Output so far, shifted right<br/>SOS Jane visits …"] --> OE["Embedding × √d<br/>+ positional encoding"]
        OE --> D1["<b>Masked</b> Self-Attention<br/><i>look-ahead mask</i>"]
        D1 --> D2["Add and Norm"]
        D2 --> D3["<b>Cross</b>-Attention<br/>Q from the decoder<br/>K, V from the encoder"]
        D3 --> D4["Add and Norm"]
        D4 --> D5["Feed-Forward"]
        D5 --> D6["Add and Norm"]
        D6 --> P["Linear + softmax<br/>P(next token)"]
    end
    ENC ==>|"K, V"| DEC

    classDef att fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef norm fill:#fef9c3,stroke:#a16207,color:#0f172a
    classDef ff fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef io fill:#f1f5f9,stroke:#475569,color:#0f172a
    class E1,D1,D3 att
    class E2,E4,D2,D4,D6 norm
    class E3,D5 ff
    class IN,OUT,IE,OE,EO,P io
```

The thick arrow feeds the cross-attention box, and it does so in all six decoder layers: each of them reads the same final encoder output.

(Around every orange and every blue box there is a residual connection; the sum is taken in the yellow box that follows.)

Attention is the only place where words talk to each other. The blue box thinks about each word *alone*. So a Transformer alternates: **talk, think, talk, think.**

### Step 3 — Full development

> [!NOTE]
> **We cross the border now.** From here on **a token is a row**. A sentence is a matrix $\mathbf X\in\mathbb R^{n\times d}$, with $n$ tokens and $d=d_{\text{model}}$ features. Parameters multiply from the *right*. This is the convention of the paper, the lab and all software.

#### Scaled dot-product attention

Three learned projections of the same input:

$$
\mathbf Q=\mathbf X\mathbf W^Q,\qquad\mathbf K=\mathbf X\mathbf W^K,\qquad\mathbf V=\mathbf X\mathbf W^V .
$$

For one token with query $\mathbf q$ (Ng writes it this way first, and you see Bahdanau shining through):

$$
A(\mathbf q,\mathbf K,\mathbf V)=\sum_i\frac{\exp(\mathbf q\cdot\mathbf k^{\langle i\rangle})}{\sum_j\exp(\mathbf q\cdot\mathbf k^{\langle j\rangle})}\,\mathbf v^{\langle i\rangle}.
$$

For all tokens at once, with a scale and a mask $\mathbf M$:

$$
\boxed{\;\mathrm{Attention}(\mathbf Q,\mathbf K,\mathbf V)=\mathrm{softmax}\!\left(\frac{\mathbf Q\mathbf K^\top}{\sqrt{d_k}}+\mathbf M\right)\mathbf V\;}
$$

Read the shapes, and you have understood half. $\mathbf Q$ is $n_q\times d_k$, $\mathbf K$ is $n_k\times d_k$. The product $\mathbf Q\mathbf K^\top$ is $n_q\times n_k$: one score for each pair *(who asks, who is asked)*. The softmax runs along each **row**. Times $\mathbf V$ ($n_k\times d_v$) gives $n_q\times d_v$: one answer for each asker.

**By hand**, with the numbers of the lab's test. Query $\mathbf q_1=(1,0,1,1)$, four keys $(1,1,0,1)$, $(1,0,1,1)$, $(0,1,1,0)$, $(0,0,0,1)$.

- Dot products: $2,\,3,\,1,\,1$. Divided by $\sqrt4=2$: $1,\,1.5,\,0.5,\,0.5$.
- Exponentials: $2.718,\,4.482,\,1.649,\,1.649$, sum $10.498$.
- Weights: $0.259,\,0.427,\,0.157,\,0.157$.
- Values $(0,0),(1,0),(1,0),(1,1)$. Output: $(0.427+0.157+0.157,\;0.157)=(0.741,\,0.157)$.

Compared with additive attention (P10.7), the small network with its hidden layer is replaced by a dot product. In theory the cost is similar. In practice, one large matrix multiplication is far faster than many small networks.

#### Why divide by $\sqrt{d_k}$?

This is the second exit test. **Claim.** Let $q_1,\dots,q_{d_k}$ and $k_1,\dots,k_{d_k}$ be independent, with mean 0 and variance 1. Then $\mathbf q^\top\mathbf k$ has mean 0 and variance $d_k$.

*Proof.* One product first. By independence,

$$
\mathbb E[q_ik_i]=\mathbb E[q_i]\,\mathbb E[k_i]=0,\qquad
\operatorname{Var}(q_ik_i)=\mathbb E[q_i^2k_i^2]-0=\mathbb E[q_i^2]\,\mathbb E[k_i^2]=1\cdot1=1 .
$$

(Here $\mathbb E[q_i^2]=\operatorname{Var}(q_i)+\mathbb E[q_i]^2=1$.) The products for different $i$ depend on different variables, so they are independent, and variances of independent terms add:

$$
\operatorname{Var}(\mathbf q^\top\mathbf k)=\sum_{i=1}^{d_k}\operatorname{Var}(q_ik_i)=d_k .
$$

Since $\operatorname{Var}(cX)=c^2\operatorname{Var}(X)$,

$$
\boxed{\;\operatorname{Var}\!\left(\frac{\mathbf q^\top\mathbf k}{\sqrt{d_k}}\right)=\frac{d_k}{d_k}=1\;}\qquad\blacksquare
$$

Note: we divide by the **standard deviation**, so by $\sqrt{d_k}$ and not by $d_k$.

**And why is a large variance bad?** For $d_k=512$ the scores have a typical size of $\sqrt{512}\approx23$. In a softmax, a lead of 10 already means a factor $e^{10}=22\,000$. So one weight is nearly 1 and the rest nearly 0, *before anything has been learned*. Now look at the derivative of the softmax:

$$
\frac{\partial\mathbf p}{\partial\mathbf s}=\mathrm{diag}(\mathbf p)-\mathbf p\mathbf p^\top .
$$

For a one-hot $\mathbf p$ this is the **zero matrix**. No gradient, no learning. It is the saturated sigmoid of P8.1 in a new dress, and the cure is the same as in Xavier's initialization: keep the variance at 1. Block 17 measures it.

> [!TEACHER]
> The assumption "independent, variance 1" is true at most at the start of training. Later the network *wants* some large scores. That is fine: it may earn its sharp attention, but it should not be born with it.

#### Masks

Two kinds of cells must not be looked at. In the boxed formula, $\mathbf M$ is $0$ where looking is allowed and $-\infty$ (in code $-10^9$) where it is forbidden. Since $e^{-10^9}=0$, a forbidden cell gets the weight 0, and the other weights still sum to 1. (Setting weights to zero *after* the softmax would destroy the sum.)

- **Padding mask.** Short sentences are filled with zeros to equal length. Nobody should look at the filling. Shape $(m,1,1,n_k)$: the same columns are closed for all heads and all askers.
- **Look-ahead mask**, or *causal* mask. In training, the decoder gets the whole correct translation at once. But when position $t$ predicts the next word, it must not see that word. So position $t$ may look only at positions $\le t$:

$$
\text{allowed}=\begin{pmatrix}1&0&0&0\\1&1&0&0\\1&1&1&0\\1&1&1&1\end{pmatrix},\qquad
\mathbf M=(1-\text{allowed})\cdot(-10^9).
$$

This mask is the reason for the Transformer's fast training: with teacher forcing, **all** $T_y$ predictions are computed in one pass. At test time there is no future to hide, but there the words really must be produced one after another.

> [!PITFALL]
> **Is 1 "look" or "don't look"?** In the lab and in Keras, 1 means *may look*. In PyTorch's `nn.MultiheadAttention` a boolean `True` means *may not look*. In PyTorch's function `scaled_dot_product_attention`, `True` means *may look* again. Nothing crashes if you get it wrong. The network then sees *only* the future, its training loss is splendid, and the output at test time is garbage. Block 18 shows the two-line test that finds it: change the future, and see whether the past moves.

(The lab's function `create_look_ahead_mask` says "upper triangular" in its description. It returns the **lower** triangle, and that is right.)

#### Multi-head attention

One round of attention gives one mixture. But *visits* wants to know several things: who? where? when? One softmax would have to average them. So ask several questions in parallel:

$$
\boxed{\;
\begin{aligned}
\mathrm{head}_i&=\mathrm{Attention}(\mathbf Q\mathbf W_i^Q,\;\mathbf K\mathbf W_i^K,\;\mathbf V\mathbf W_i^V),\qquad i=1,\dots,h,\\
\mathrm{MultiHead}(\mathbf Q,\mathbf K,\mathbf V)&=\big[\mathrm{head}_1\,\big|\,\cdots\,\big|\,\mathrm{head}_h\big]\,\mathbf W^O .
\end{aligned}\;}
$$

(In this notation of the paper, $\mathbf Q,\mathbf K,\mathbf V$ are the inputs *before* projection; in self-attention all three are $\mathbf X$.)

**The heads share the width.** With $d=512$ and $h=8$, each head works with $d_k=d_v=d/h=64$. Then the total work is about that of one head with full width, and the parameters are four matrices of $d\times d$: $4d^2=1\,048\,576$, *whatever $h$ is*. In code there is one large projection, which is then cut into $h$ pieces: $(m,n,d)\to(m,n,h,d_k)\to(m,h,n,d_k)$. The matrix $\mathbf W^O$ lets the heads mix their results again.

(The lab deviates: it passes `key_dim=embedding_dim` to Keras, so *each* head has the full width. That works, but it costs $h$ times as many attention parameters as in the paper.)

The paper tried it out. One head: 0.9 BLEU worse. Thirty-two heads: worse again, because each has only 16 dimensions.

#### Where are we? Positional encoding

Shuffle the input words. What does self-attention do? Let $\mathbf P$ be a permutation matrix. Queries, keys and values are all permuted, and

$$
\mathrm{softmax}\Big(\tfrac{\mathbf P\mathbf Q\,(\mathbf P\mathbf K)^\top}{\sqrt{d_k}}\Big)\mathbf P\mathbf V
=\mathbf P\,\mathrm{softmax}\Big(\tfrac{\mathbf Q\mathbf K^\top}{\sqrt{d_k}}\Big)\mathbf P^\top\mathbf P\mathbf V=\mathbf P\,\mathrm{Attention}(\mathbf Q,\mathbf K,\mathbf V).
$$

The outputs are the same, only shuffled. Self-attention is **permutation-equivariant**: it reads a sentence as a *set*. "Dog bites man" and "man bites dog" are the same thing to it. We began this Part with this sentence, and now we have built a machine that cannot tell the difference!

So write the position into the vector. The paper adds to each embedding

$$
\boxed{\;PE_{(pos,\,2i)}=\sin\!\Big(\frac{pos}{10000^{2i/d}}\Big),\qquad PE_{(pos,\,2i+1)}=\cos\!\Big(\frac{pos}{10000^{2i/d}}\Big)\;}
$$

Think of a clock with many hands. The first pair turns quickly (one turn in $2\pi\approx6.3$ words), the last one extremely slowly (almost $10000\cdot2\pi$ words). Together they show the position uniquely. It is like a binary counter, where the last bit flips at every step and the first one seldom, but smooth.

*Numbers for $d=4$:* $PE(1)=(\sin1,\cos1,\sin0.01,\cos0.01)=(0.841,\,0.540,\,0.010,\,1.000)$ and $PE(2)=(0.909,\,-0.416,\,0.020,\,1.000)$.

**Why sine and cosine in pairs?** Because then a shift is a *rotation*. With $\omega=10000^{-2i/d}$, the addition theorems give

$$
\begin{pmatrix}\sin\omega(pos+k)\\ \cos\omega(pos+k)\end{pmatrix}
=\begin{pmatrix}\cos\omega k&\sin\omega k\\-\sin\omega k&\cos\omega k\end{pmatrix}
\begin{pmatrix}\sin\omega\,pos\\ \cos\omega\,pos\end{pmatrix}.
$$

The matrix contains $k$, but **not** $pos$. So "three words back" is the same linear map everywhere in the sentence, and a head can learn it. Further, $PE(p)\cdot PE(p+k)=\sum_i\cos(\omega_ik)$ depends only on the distance.

Three remarks.

- *Added, not appended.* In 512 dimensions there is room for both, and the network can learn to keep them apart.
- *The embedding is multiplied by $\sqrt d$ first.* Embeddings are initialized with a variance of about $1/d$. The factor brings them to the size of the encodings, whose entries lie in $[-1,1]$.
- *Learned position vectors work equally well* (the paper: 25.7 against 25.8 BLEU). The sines were kept in the hope that they extend to lengths never seen in training.

> [!WARNING]
> Ng's slide "Transformer Details" prints **1000** in the denominator. The paper and the lab use **10000**.

#### The encoder layer

Two sub-layers, each wrapped in the same way:

$$
\begin{aligned}
\mathbf X'&=\mathrm{LayerNorm}\big(\mathbf X+\mathrm{MultiHead}(\mathbf X,\mathbf X,\mathbf X)\big),\\
\mathbf X''&=\mathrm{LayerNorm}\big(\mathbf X'+\mathrm{FFN}(\mathbf X')\big),\qquad
\mathrm{FFN}(\mathbf x)=\max(0,\,\mathbf x\mathbf W_1+\mathbf b_1)\,\mathbf W_2+\mathbf b_2 .
\end{aligned}
$$

- **Add** is the residual connection of P9.4: the gradient has a motorway through all layers, and a layer which knows nothing does nothing. This is why all sub-layers must have the same width $d$.
- **Norm** is layer normalization (P8.6): for each token *alone*, subtract the mean of its $d$ features, divide by their standard deviation, and apply a learned scale $\boldsymbol\gamma$ and shift $\boldsymbol\beta$. Batch norm would be awkward here, since sentences differ in length and batches may be small.
- **FFN** is a small dense network with $d_{ff}=2048=4d$ hidden units, *the same for every position*. It is two $1\times1$ convolutions (P9.4). It holds two thirds of the layer's parameters. Without it, a stack of attention layers would have the softmax as its only nonlinearity.

Stack $N=6$ of them. Inputs and outputs have the same shape, so you can stack as many as you like.

> [!NOTE]
> The paper normalizes *after* the addition (**post-norm**), and so does the lab. Most later models normalize the *input* of each sub-layer, $\mathbf X+f(\mathrm{LayerNorm}(\mathbf X))$ (**pre-norm**). Then the motorway has no obstacle at all, and deep stacks train more easily, often without warm-up.

#### The decoder layer

Three sub-layers, each with Add & Norm.

1. **Masked self-attention** over what has been written so far. Look-ahead mask.
2. **Cross-attention**: $\mathbf Q$ from the decoder, $\mathbf K$ and $\mathbf V$ from the *last* encoder layer. Here is the old attention of Bahdanau: "I am about to write a verb; which French words matter?" The weight matrix is $T_y\times T_x$, and the mask is the padding mask of the *input*.
3. **FFN.**

On top: a linear layer and a softmax over the vocabulary. In the paper this linear layer shares its matrix with both embeddings.

**The input is shifted right by one**: `<SOS> Jane visits Africa` must predict `Jane visits Africa in`. Shift and mask together guarantee that the prediction for position $i$ uses only words before $i$. Forget one of the two, and the network copies.

| | self-attention, encoder | self-attention, decoder | cross-attention |
|---|---|---|---|
| $\mathbf Q$ | encoder | decoder | decoder |
| $\mathbf K,\mathbf V$ | encoder | decoder | **encoder output** |
| mask | padding | look-ahead | padding of the input |
| weights | $T_x\times T_x$ | $T_y\times T_y$ | $T_y\times T_x$ |

#### What do we gain, and what does it cost?

Table 1 of the paper, for length $n$, width $d$, filter width $k$:

| Layer | operations | sequential steps | longest path between two words |
|---|---|---|---|
| **self-attention** | $O(n^2d)$ | $O(1)$ | $O(1)$ |
| recurrent | $O(nd^2)$ | $O(n)$ | $O(n)$ |
| convolutional | $O(knd^2)$ | $O(1)$ | $O(\log_kn)$, if dilated |

- **Path length 1.** The guilty product of P10.2 had as many factors as there are steps between two words. Here it has one, for *any* two words. There is nothing left to vanish over time.
- **Parallel.** All positions at once. The graphics card is finally busy.
- **Cheaper, for sentences.** With $n=50$ and $d=512$: $n^2d=1.3$ million against $nd^2=13$ million. But for $n\gt d$ it turns around. **The $n^2$ is the price of the Transformer**, in time and, for the weights, in memory. For books and long recordings this is the problem that occupies research until today.

There is another, quieter price. The Transformer has *fewer* built-in beliefs than an RNN or a CNN: no locality, no order except what we add. By the logic of P9.1 it must learn these from data, so it needs much data, or pretraining (P10.10).

#### Training details of the paper

4.5 million sentence pairs for English–German; words cut into about 37,000 word pieces. Adam with $\beta_2=0.98$, and a learning rate that first climbs and then falls:

$$
\text{lr}=d^{-1/2}\,\min\!\big(\text{step}^{-1/2},\;\text{step}\cdot\text{warmup}^{-3/2}\big),\qquad\text{warmup}=4000 .
$$

The peak is at step 4000: $(512\cdot4000)^{-1/2}=7.0\cdot10^{-4}$. Why warm up? At the beginning Adam's estimates are poor and post-norm layers are fragile; large first steps can ruin the run. Dropout 0.1 on every sub-layer's output, and label smoothing 0.1, which *hurts* perplexity and *helps* BLEU. Result: 28.4 BLEU on English–German, more than 2 points better than all predecessors, in 3.5 days on eight GPUs, a small fraction of the usual cost.

### Step 4 — Algorithmic recipe

**Training step**

1. Embed the source, times $\sqrt d$, plus $PE$, dropout. Run $N$ encoder layers with the padding mask.
2. Embed the target *shifted right*, the same way. Run $N$ decoder layers with look-ahead mask and source padding mask.
3. Linear, softmax, cross-entropy at all positions; padding positions do not count.
4. Adam with warm-up.

**Translation**

1. Run the encoder **once**.
2. Start with `<SOS>`. Run the decoder, take the output at the last position, append the chosen word, repeat until `<EOS>`. Use beam search (P10.6).
3. Keep the keys and values of old positions in a cache. They cannot change, thanks to the causal mask.

First the heart, with the lab's numbers, and the proof as an experiment.

```python
# Block 17 — scaled dot-product attention: the lab's example, the variance, the saturation
import numpy as np
def softmax(z): z = np.exp(z - z.max(-1, keepdims=True));  return z / z.sum(-1, keepdims=True)
def attention(Q, K, V, mask=None):                 # rows = tokens;  mask: 1 = may look
    S = Q @ K.swapaxes(-1, -2) / np.sqrt(K.shape[-1])
    if mask is not None: S = S + (1 - mask) * -1e9
    A = softmax(S);  return A @ V, A

Q = np.array([[1, 0, 1, 1], [0, 1, 1, 1], [1, 0, 0, 1.]])
K = np.array([[1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 0], [0, 0, 0, 1.]])
V = np.array([[0, 0], [1, 0], [1, 0], [1, 1.]])
np.set_printoptions(precision=4, suppress=True)
out, A = attention(Q, K, V)
print("Q K^T =\n", Q @ K.T, "\nweights =\n", A, "\noutput =\n", out)
_, A = attention(Q, K, V, np.array([1, 1, 0, 1]))
print("weights of query 1 when position 3 is masked:", A[0])

rng = np.random.default_rng(0)
print("\n  d_k   var(q.k)  var(q.k/sqrt(d_k))    largest weight, 10 keys       "
      "mean |d softmax|")
print("                                          raw        scaled          raw       scaled")
for d in (4, 64, 512):
    q, k = rng.normal(size=(5000, 1, d)), rng.normal(size=(5000, 10, d))
    s = (q @ k.swapaxes(1, 2))[:, 0];  p, r = softmax(s), softmax(s / np.sqrt(d))
    g = lambda p: np.mean([np.linalg.norm(np.diag(v) - np.outer(v, v)) for v in p])
    print(f"{d:5d} {s.var():9.1f} {(s / np.sqrt(d)).var():14.3f} {p.max(1).mean():18.3f} "
          f"{r.max(1).mean():10.3f} {g(p):14.4f} {g(r):10.4f}")
```

```text
Q K^T =
 [[2. 3. 1. 1.]
 [2. 2. 2. 1.]
 [2. 2. 0. 1.]] 
weights =
 [[0.2589 0.4269 0.1571 0.1571]
 [0.2773 0.2773 0.2773 0.1682]
 [0.3362 0.3362 0.1237 0.2039]] 
output =
 [[0.7411 0.1571]
 [0.7227 0.1682]
 [0.6638 0.2039]]
weights of query 1 when position 3 is masked: [0.3072 0.5065 0.     0.1863]

  d_k   var(q.k)  var(q.k/sqrt(d_k))    largest weight, 10 keys       mean |d softmax|
                                          raw        scaled          raw       scaled
    4       4.0          0.997              0.490      0.303         0.3386     0.3408
   64      64.0          1.000              0.865      0.321         0.1605     0.3468
  512     516.6          1.009              0.956      0.324         0.0601     0.3479
```

The first row agrees with our hand calculation. Then the variance: $4,\,64,\,517$ without the scale, and $1$ with it. And the consequence: for $d_k=512$ the largest of ten random weights is on average $0.96$, and the softmax has lost five sixths of its derivative. With the scale, nothing depends on $d_k$ any more.

Next, heads, positions, masks and a census of parameters.

```python
# Block 18 — multi-head attention, positions, masks, and a parameter count
import numpy as np
rng = np.random.default_rng(0)
def softmax(z): z = np.exp(z - z.max(-1, keepdims=True));  return z / z.sum(-1, keepdims=True)
n, d, h = 6, 32, 4;  WQ, WK, WV, WO = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(4))
split = lambda M: M.reshape(-1, h, d // h).swapaxes(0, 1)            # (n, d) -> (h, n, d_k)
def mha(X, mask=None):
    Q, K, V = split(X @ WQ), split(X @ WK), split(X @ WV)
    S = Q @ K.swapaxes(1, 2) / np.sqrt(d // h)
    if mask is not None: S = np.where(mask == 1, S, -1e9)            # 1 = may look
    A = softmax(S);  return (A @ V).swapaxes(0, 1).reshape(-1, d) @ WO, A
def pe(n, d):
    ang = np.arange(n)[:, None] / 10000 ** (2 * (np.arange(d) // 2) / d)
    P = np.zeros((n, d));  P[:, 0::2], P[:, 1::2] = np.sin(ang[:, 0::2]), np.cos(ang[:, 1::2])
    return P

X = rng.normal(size=(n, d));  perm = rng.permutation(n);  out, A = mha(X)
print("shapes: output", out.shape, " weights", A.shape)
print("no positions:   f(PX) = P f(X)?  ", np.allclose(mha(X[perm])[0], out[perm]))
print("with positions: f(PX) = P f(X)?  ",
      np.allclose(mha(X[perm] + pe(n, d))[0], mha(X + pe(n, d))[0][perm]))

k, P = 7, pe(60, d);  M = np.zeros((d, d))         # one matrix shifts EVERY position by k
for i in range(0, d, 2):
    w = 1 / 10000 ** (i / d);  c, s = np.cos(k * w), np.sin(k * w)
    M[i:i+2, i:i+2] = [[c, s], [-s, c]]
print("max |PE(pos + 7) - M_7 PE(pos)| = %.1e" % np.abs(P[k:] - P[:-k] @ M.T).max())
print("PE(p) . PE(p + 7) for p = 0, 20, 50:",
      np.round([P[p] @ P[p + 7] for p in (0, 20, 50)], 4))

causal = np.tril(np.ones((n, n)));  X2 = X.copy();  X2[4:] += 1.   # change the future
for name, m in (("lower triangle, 1 = may look", causal),
                ("same matrix read backwards", 1 - causal)):
    diff = np.abs(mha(X, m)[0] - mha(X2, m)[0]).max(1)
    print(f"{name:30s} change at positions 1..6: {np.round(diff, 2)}")

D, F, N, Vo = 512, 2048, 6, 37000;  att = 4 * D * D;  ffn = 2 * D * F + F + D;  ln = 2 * D
enc, dec = att + ffn + 2 * ln, 2 * att + ffn + 3 * ln
print(f"\nencoder layer {enc:,}   decoder layer {dec:,}   embeddings {Vo * D:,}")
print(f"base Transformer, N = 6: {N * (enc + dec) + Vo * D:,} parameters "
      "(the paper reports 65M)")
```

```text
shapes: output (6, 32)  weights (4, 6, 6)
no positions:   f(PX) = P f(X)?   True
with positions: f(PX) = P f(X)?   False
max |PE(pos + 7) - M_7 PE(pos)| = 2.2e-15
PE(p) . PE(p + 7) for p = 0, 20, 50: [11.4269 11.4269 11.4269]
lower triangle, 1 = may look   change at positions 1..6: [0.   0.   0.   0.   1.54 1.44]
same matrix read backwards     change at positions 1..6: [1.09 1.55 1.31 2.21 2.21 0.74]

encoder layer 3,150,336   decoder layer 4,199,936   embeddings 18,944,000
base Transformer, N = 6: 63,045,632 parameters (the paper reports 65M)
```

- Without positions, $f(\mathbf P\mathbf X)=\mathbf Pf(\mathbf X)$: a bag of words. With them, no longer.
- One matrix $\mathbf M_7$ moves *every* position by seven, up to rounding error. And the scalar product of positions at distance 7 is the same at the beginning and at the end.
- The mask test: with the correct mask, a change at positions 5 and 6 leaves 1 to 4 untouched, exactly zero. With the mask read backwards, everything moves.
- The census gives 63 million; the paper reports 65. We did not reconstruct the last two million (the exact vocabulary size matters: 1000 tokens are half a million parameters).

And now the entire machine, encoder, decoder, masks, warm-up and translation, in eighty lines. The task is that of Ng's attention lab: *"saturday, 9 may 1998"* → `1998-05-09`.

```python
# Block 19 — a complete Transformer, from scratch, on the date task of the attention lab
import torch, torch.nn as nn, datetime, random, math
torch.manual_seed(0);  random.seed(0);  torch.set_num_threads(2)
MON = ("january february march april may june july august september "
       "october november december").split()
DAY = "monday tuesday wednesday thursday friday saturday sunday".split()
SRC = "_ .,/abcdefghijklmnopqrstuvwxyz0123456789";  TGT = "0123456789-S";  Tx, Ty = 30, 10
def pair():
    d = datetime.date(1970, 1, 1) + datetime.timedelta(random.randrange(20000))
    m = MON[d.month - 1]
    return random.choice([f"{d.day} {m} {d.year}", f"{m} {d.day}, {d.year}",
        f"{DAY[d.weekday()]} {m} {d.day} {d.year}", f"{d.day} {m[:3]} {d.year}",
        f"{d.month}/{d.day}/{d.year}",
        f"{DAY[d.weekday()]}, {d.day} {m} {d.year}"]), d.isoformat()
def tensors(P):
    return (torch.tensor([[SRC.index(c) for c in s.ljust(Tx, "_")] for s, _ in P]),
            torch.tensor([[TGT.index(c) for c in "S" + t] for _, t in P]))     # S = <SOS>

class MHA(nn.Module):
    def __init__(self, d, h):
        super().__init__();  self.h = h
        self.q, self.k, self.v, self.o = (nn.Linear(d, d, bias=False) for _ in range(4))
    def forward(self, x, mem, mask):               # queries from x, keys and values from mem
        B, n, d = x.shape;  f = lambda t: t.view(B, -1, self.h, d // self.h).transpose(1, 2)
        Q, K, V = f(self.q(x)), f(self.k(mem)), f(self.v(mem))
        S = Q @ K.transpose(2, 3) / math.sqrt(d // self.h)
        A = S.masked_fill(~mask, -1e9).softmax(-1) # mask: True = may look
        return self.o((A @ V).transpose(1, 2).reshape(B, n, d))

class Layer(nn.Module):                            # encoder layer, or decoder layer if cross
    def __init__(self, d, h, ff, cross):
        super().__init__();  self.sa = MHA(d, h);  self.ca = MHA(d, h) if cross else None
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.ReLU(), nn.Linear(ff, d))
        self.ln = nn.ModuleList(nn.LayerNorm(d) for _ in range(3 if cross else 2))
    def forward(self, x, mask, mem=None, mem_mask=None):
        x = self.ln[0](x + self.sa(x, x, mask))                      # Add & Norm (post-norm)
        if self.ca: x = self.ln[2](x + self.ca(x, mem, mem_mask))    # cross-attention
        return self.ln[1](x + self.ff(x))

class Transformer(nn.Module):
    def __init__(self, d=64, h=4, ff=128, N=2):
        super().__init__();  self.d = d
        self.es, self.et = nn.Embedding(len(SRC), d), nn.Embedding(len(TGT), d)
        pos = torch.arange(64.)[:, None] / 10000 ** (torch.arange(0, d, 2) / d)
        self.register_buffer("pe", torch.stack([pos.sin(), pos.cos()], 2).flatten(1))
        for e in (self.es, self.et): nn.init.normal_(e.weight, std=d**-.5)
        self.enc = nn.ModuleList(Layer(d, h, ff, False) for _ in range(N))
        self.dec = nn.ModuleList(Layer(d, h, ff, True) for _ in range(N))
        self.out = nn.Linear(d, len(TGT))
    def encode(self, x):
        pad = (x != 0)[:, None, None]
        z = self.es(x) * math.sqrt(self.d) + self.pe[:x.shape[1]]
        for l in self.enc: z = l(z, pad)
        return z, pad
    def decode(self, y, z, pad):
        n = y.shape[1];  causal = torch.ones(n, n, dtype=torch.bool).tril()
        t = self.et(y) * math.sqrt(self.d) + self.pe[:n]
        for l in self.dec: t = l(t, causal, z, pad)
        return self.out(t)
    def translate(self, x):                        # one token at a time; encoder runs once
        z, pad = self.encode(x);  y = torch.full((len(x), 1), TGT.index("S"))
        for _ in range(Ty):
            y = torch.cat([y, self.decode(y, z, pad)[:, -1].argmax(1, True)], 1)
        return y

net = Transformer();  print("parameters:", f"{sum(p.numel() for p in net.parameters()):,}")
X, Y = tensors([pair() for _ in range(300)])
opt = torch.optim.Adam(net.parameters(), betas=(.9, .98), eps=1e-9, lr=1.)
warm = 150;  sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: .5 * 64**-.5 * min((s + 1)**-.5, (s + 1) * warm**-1.5))
for it in range(1, 601):
    x, y = tensors([pair() for _ in range(64)])
    logits = net.decode(y[:, :-1], *net.encode(x))                   # all steps in parallel
    loss = nn.functional.cross_entropy(logits.flatten(0, 1), y[:, 1:].flatten())
    opt.zero_grad();  loss.backward();  opt.step();  sched.step()
    if it % 200 == 0:
        with torch.no_grad(): acc = (net.translate(X) == Y).all(1).float().mean()
        print(f"step {it}  loss {loss.item():.4f}  whole dates right {acc:.3f}")
with torch.no_grad():
    z = net.encode(X[:1]);  y2 = Y[:1].clone();  y2[0, 5:] = 0       # tamper with the future
    diff = (net.decode(Y[:1], *z) - net.decode(y2, *z)).abs().amax(2)[0]
    print("causal check, change in logits per step:\n  ",
          [round(v, 2) for v in diff.tolist()])
    for s in ("saturday, 9 may 1998", "3/14/2015"):
        p = net.translate(tensors([(s, "0" * 10)])[0])[0, 1:]
        print(s, "->", "".join(TGT[i] for i in p))
```

```text
parameters: 170,060
step 200  loss 0.0991  whole dates right 0.803
step 400  loss 0.0199  whole dates right 0.980
step 600  loss 0.0008  whole dates right 0.977
causal check, change in logits per step:
   [0.0, 0.0, 0.0, 0.0, 0.0, 13.84, 11.87, 1.05, 13.71, 9.06, 2.99]
saturday, 9 may 1998 -> 1998-05-09
3/14/2015 -> 2015-03-14
```

After 200 steps, 80% of the dates are *completely* right, all ten characters; after 400 steps, 98%. (The small drop at step 600 is one date out of 300: noise.) The causal check works on the trained network too: we tampered with the decoder input from position 5 on, and the outputs 0 to 4 did not move at all. Make this test a habit.

### Step 5 — Cross-book synthesis

Your textbooks were written before 2017. None of them knows the Transformer, but all of its parts are in them:

| Part of the Transformer | You know it from |
|---|---|
| query, key, value | Bahdanau's attention, P10.7; kernel regression, P3.2 |
| dot product as similarity | embeddings, P10.5; kernels, P3.3 |
| division by $\sqrt{d_k}$ | Xavier initialization, P8.1 |
| softmax and its saturation | P2.6, P7.3 |
| residual connection | ResNet, P9.4 |
| layer norm | P8.6 |
| position-wise FFN | $1\times1$ convolution, P9.4 |
| look-ahead mask | the product rule for sequences, P10.1 |
| sines and cosines | Fourier features: fixed basis functions, P2.1 |
| encoder–decoder | P10.6; Goodfellow §10.4 |

| | Ng C5 W4 | Vaswani et al. | the lab |
|---|---|---|---|
| Starts from | RNN attention, one query | the whole architecture | positions, then masks |
| $\sqrt{d_k}$ | in the formula, without a reason | footnote 4: the variance | "so the softmax doesn't explode" |
| Masks | named | inside the attention box | complete code |
| Base in the $PE$ | 1000 on the slide | 10000 | 10000 |
| Width of a head | "$W_i$" | $d/h$ | $d$ |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Dividing by $d_k$** instead of $\sqrt{d_k}$: the scores become tiny and the attention nearly uniform.
> - **`reshape` where `transpose` is needed.** $(n,d)\to(h,n,d_k)$ needs a reshape to $(n,h,d_k)$ *and then* an exchange of axes. A direct reshape runs without error and mixes the words.
> - **Target not shifted.** Loss zero after ten minutes: the decoder copies its input.
> - **No warm-up with post-norm.** The loss gets stuck or explodes.
> - **Running the encoder again for every output word.** Correct and slow.

Check yourself.

> [!CHECKPOINT]
>
> 1. $q_i,k_i$ have variance 4 instead of 1. What is the variance of $\mathbf q^\top\mathbf k/\sqrt{d_k}$? *($4\cdot4=16$: each product has variance $16$.)*
> 2. $d=512$, $h=8$, batch 2, 10 tokens. Shape of the attention weights in the encoder? *($(2,8,10,10)$.)*
> 3. Where do $\mathbf Q,\mathbf K,\mathbf V$ of the cross-attention come from? *($\mathbf Q$ from the decoder; $\mathbf K,\mathbf V$ from the encoder's output.)*
> 4. Why is training parallel over time, but not generation? *(In training all target words are known, and the mask hides the future. In generation the next input is the last output.)*
> 5. Which component would you remove to make the model blind for word order? *(The positional encoding. In the decoder, the causal mask would still leave a trace of it.)*

---

## P10.10 — Transformers at Work: Entities and Answers

### Step 1 — Intuition

You have 200 CVs with marked names, companies and degrees. That is far too little to teach a network English. But English is the same in every task. So let the network learn the *language* first, from text without any labels, of which there is as much as you like. Then teach it your small task in an afternoon.

> [!INTUITION]
> Whom would you hire to mark the names in legal documents? Somebody who has read books all her life and is shown twenty examples, or somebody who has never seen a written word and is shown two hundred?
>
> **Pretraining** is the reading. **Fine-tuning** is the twenty examples.

This is the transfer learning of P8.9 and P9.5, and the embeddings of P10.5 taken one step further. There we transferred one vector per *word*. Now we transfer the whole network, and it gives one vector per word *in its sentence*. The *bank* at the river and the *bank* with the money finally part.

### Step 2 — Visual mental model

```text
 NER: one label per token               QA: two pointers into the text

   B-PER  O   B-LOC  O   B-DATE          start scores:  .1 .2 .1  .1  .1  [9]
     ^    ^     ^    ^     ^             end scores:    .1 .1 .2  .1  .1  [9]
   [ linear + softmax, shared ]          [ linear: 2 numbers per token ]
     ^    ^     ^    ^     ^                 ^  ^  ^   ^   ^   ^
 +--------------------------------------------------------------------+
 |              PRETRAINED TRANSFORMER ENCODER (DistilBERT)           |
 +--------------------------------------------------------------------+
     ^    ^     ^    ^     ^                 ^  ^  ^   ^   ^   ^
   Jane visits Africa in September       [CLS] question [SEP] context [SEP]
```

The same large body, two tiny heads. For NER the head has $d\times K$ weights, for QA only $d\times2$.

### Step 3 — Full development

#### Three families

| Family | Attention | Pretraining task | Good for |
|---|---|---|---|
| **encoder only** (BERT, DistilBERT) | everyone sees everyone | fill in hidden words | tagging, classification, extraction |
| **decoder only** (GPT) | causal | predict the next word | writing |
| **encoder–decoder** (the original, T5) | both | translate, repair text | sequence to sequence |

**Masked language modelling.** An encoder sees the whole sentence, so "predict the next word" would be cheating (P10.4). Instead, hide about 15% of the tokens, and let the network guess them: *"Jane [MASK] Africa in September"*. The labels are the text itself. This is called *self-supervised* learning. Is it new? It is CBOW (P10.5), with a deep network between the context and the guess.

The course labs use **DistilBERT**: a smaller network, trained to imitate the outputs of the larger BERT. (BERT, GPT, T5 and distillation are not in your books; the labs take them as given.)

#### Word pieces

A vocabulary of whole words is too large, and always incomplete. Letters make sequences too long. The compromise is **subword tokens**: frequent words stay whole, rare ones are cut into pieces: `Bengaluru` → `Ben ##gal ##uru`. The mark `##` means "continues the last piece". There are no unknown words any more. Special tokens are added: `[CLS]` at the beginning, `[SEP]` between and after the parts, `[PAD]` for filling.

Tokenizer and model belong together like lock and key. With another tokenizer, number 2054 means another word, and nothing will warn you.

#### Named entity recognition

Token classification: for each token, a softmax over the tags. With **BIO tags**, `B-PER` begins a person, `I-PER` continues it, `O` is outside. Why the B? To separate two names that stand side by side.

**The one tricky step: aligning labels.** You have one tag per *word*, but the network sees *pieces*. The rule:

1. the **first** piece of a word carries the word's tag;
2. the other pieces get $-100$, or the same tag again. Decide once (`label_all_tokens` in the lab);
3. special tokens and padding get $-100$.

The number $-100$ has no meaning. It is the value which the loss function of the library *ignores*.

**Evaluation.** Count **entities**, not tokens. An entity is right only if type, start and end are all right. Then compute precision, recall and $F_1$. Most tokens are `O`, so the token accuracy is always beautiful.

> [!WARNING]
> **Two traps in the NER lab.**
>
> - *Labels may slip.* The lab makes one tag per word by splitting at **spaces**. But it gives the tokenizer the raw text (`is_split_into_words=False`), and this tokenizer's `word_ids` also count **punctuation marks** as words of their own: `e-mail:` is one word for the tags and four for the tokenizer. After the first comma, all following labels are shifted by one. Pass the list of words with `is_split_into_words=True` instead.
> - *No attention mask, no test set.* The training data contain only `input_ids` and labels, so the network also looks at hundreds of `[PAD]` tokens. And the variable `test` holds the *training* set. The accuracy printed at the end says little.

#### Extractive question answering

The answer is a **piece of the given text**. *"When will Jane go to Africa?"* Context: *"Jane visits Africa in September"*. Answer: *September*. So the network has to give only two positions. With $\mathbf h_i$ the output vector of token $i$:

$$
P_{\text{start}}(i)=\frac{\exp(\mathbf w_s^\top\mathbf h_i)}{\sum_j\exp(\mathbf w_s^\top\mathbf h_j)},\qquad
P_{\text{end}}(i)=\frac{\exp(\mathbf w_e^\top\mathbf h_i)}{\sum_j\exp(\mathbf w_e^\top\mathbf h_j)} .
$$

Here the softmax runs **over the positions**, not over classes. It is a pointer, like attention. The loss is the mean of two cross-entropies, as in the lab:

$$
\mathcal L=-\tfrac12\big[\log P_{\text{start}}(i^*)+\log P_{\text{end}}(j^*)\big].
$$

**At test time** do not take the two maxima separately: the end could come before the start. Choose the best *valid* pair:

$$
\boxed{\;(\hat\imath,\hat\jmath)=\arg\max_{i\le j\lt i+L_{\max}}\;s_i+e_j\;}
$$

($s_i,e_j$: the scores before the softmax. The sum of logs differs from it only by a constant.)

**Preparation.** The data give the answer as *character* positions. Translate them into *token* positions with `char_to_token`; for the end, use the last character of the answer, so `end_idx - 1`. Both numbers must count in the joint sequence of question and context. Long texts are cut into overlapping windows, otherwise the answer may be cut away.

(The lab looks for the answer with `find`, which returns the *first* place where the word occurs. In *"The bedroom is west of the hall. The office is east of the bedroom"* that can be the wrong one. For such a data set you would check it against the supporting fact.)

Extractive QA cannot answer *"how many?"* if the number is not written there, and it cannot say "I don't know" unless you teach it to: a common trick is to let the span point at `[CLS]`. In Goodfellow's book (2016, §12.5.2), general question answering was "a difficult open problem", solved only in toy worlds. The lab's stories, the bAbI data, are exactly such a toy world.

### Step 4 — Algorithmic recipe

**Fine-tuning**

1. Load tokenizer and body *of the same model*. Put a new, random head on top.
2. Tokenize, truncate, pad, build the attention mask, align labels.
3. Train **everything**, with a small learning rate ($10^{-5}$ to $5\cdot10^{-5}$; the labs use $10^{-5}$ and $3\cdot10^{-5}$) for 2 to 4 epochs. A large rate destroys in an hour what the pretraining built in weeks.
4. Evaluate on held-out data, with a metric for entities or answers.

The book-keeping first. It is where most of the bugs are.

```python
# Block 20 — the bookkeeping of fine-tuning: label alignment for NER, spans for QA
import numpy as np
pieces = {"Priya": ["Pri", "##ya"], "Raman": ["Ram", "##an"],
          "Bengaluru": ["Ben", "##gal", "##uru"]}
words = "Priya Raman works in Bengaluru".split()
tags = ["B-PER", "I-PER", "O", "O", "B-LOC"]
tok, lab = ["[CLS]"], ["-100"]
for w, t in zip(words, tags):
    p = pieces.get(w, [w]);  tok += p;  lab += [t] + ["-100"] * (len(p) - 1)
tok += ["[SEP]", "[PAD]"];  lab += ["-100"] * 2
print("tokens:", *tok);  print("labels:", *lab)

def entities(t):                                   # BIO tags -> set of (type, start, end)
    out, s = set(), None
    for i, x in enumerate(list(t) + ["O"]):
        if s is not None and x != "I-" + t[s][2:]: out.add((t[s][2:], s, i - 1));  s = None
        if x.startswith("B-"): s = i
    return out
pred = ["B-PER", "O", "O", "O", "B-LOC"]
G, P = entities(tags), entities(pred);  tp = len(G & P)
print("token accuracy %.2f,  entity F1 %.2f"
      % (np.mean([a == b for a, b in zip(tags, pred)]), 2 * tp / (len(G) + len(P))))

ctx = "Goodfellow wrote the book in 2016 with Bengio and Courville".split()
s = np.array([1.0, .1, .3, .2, .4, 3.0, .1, 3.2, .1, 1.5])           # start logits
e = np.array([1.2, .1, .2, .3, .1, 3.4, .1, .4, .2, 2.0])            # end logits
i, j = s.argmax(), e.argmax()
print(f"\nseparate argmax: start {i}, end {j}  -> invalid span")
S = s[:, None] + e[None];  ok = np.triu(np.ones_like(S)) - np.triu(np.ones_like(S), 4)
i, j = np.unravel_index(np.where(ok == 1, S, -np.inf).argmax(), S.shape)
print(f"best span with start <= end, length <= 4: "
      f"'{' '.join(ctx[i:j+1])}', score {S[i, j]:.1f}")
```

```text
tokens: [CLS] Pri ##ya Ram ##an works in Ben ##gal ##uru [SEP] [PAD]
labels: -100 B-PER -100 I-PER -100 O O B-LOC -100 -100 -100 -100
token accuracy 0.80,  entity F1 0.50

separate argmax: start 7, end 5  -> invalid span
best span with start <= end, length <= 4: '2016', score 6.4
```

The prediction found *Priya* but lost *Raman*. Token accuracy: 80%. Entities: one of two is right, and $F_1=0.5$. In the QA example, the best start is token 7 and the best end token 5: an answer of length minus one. The search over valid pairs returns *2016*.

Now the main claim of this module, as an experiment: does reading without labels help? We invent a language with 40 persons and 40 places. In the "clear" sentences the context betrays what a word is (*"… was born in L7"*). In the "vague" ones it does not (*"i really like P3"*). Only vague sentences are labelled, and only with ten persons and ten places. Then we test on the *other* thirty of each.

```python
# Block 21 — pretrain by filling blanks, then fine-tune NER on a handful of labels
import torch, torch.nn as nn, random
torch.set_num_threads(2)
per = [f"P{i}" for i in range(40)];  loc = [f"L{i}" for i in range(40)]
clear = ["{p} was born in {l}", "{p} said that she likes {q}", "we flew to {l} last night",
         "{p} moved from {l} to {m}", "the mayor of {l} met {p}", "{p} ate lunch with {q}"]
vague = ["i really like {e}", "{e} is on the news", "we talked about {e} today"]
V = ["[PAD]", "[MASK]"] + per + loc
for s in clear + vague: V += [w for w in s.split() if w[0] != "{" and w not in V]
ix = {w: i for i, w in enumerate(V)};  L = 8

def sentence(templates, P, Q):                     # words and tags: 0 = O, 1 = PER, 2 = LOC
    p, l = random.choice(P), random.choice(Q)
    s = random.choice(templates).format(p=p, q=random.choice(P), l=l, m=random.choice(Q),
                                        e=random.choice([p, l])).split()
    y = [1 if w in per else 2 if w in loc else 0 for w in s];  n = L - len(s)
    return [ix[w] for w in s] + [0] * n, y + [-100] * n
def batch(n, *a):
    x, y = zip(*[sentence(*a) for _ in range(n)]);  return torch.tensor(x), torch.tensor(y)

class Encoder(nn.Module):
    def __init__(self, d=32):
        super().__init__();  self.e, self.p = nn.Embedding(len(V), d), nn.Embedding(L, d)
        nn.init.normal_(self.e.weight, std=.1);  nn.init.normal_(self.p.weight, std=.1)
        layer = nn.TransformerEncoderLayer(d, 4, 64, 0., batch_first=True)
        self.t = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
    def forward(self, x):
        return self.t(self.e(x) + self.p.weight, src_key_padding_mask=x == 0)

CE = nn.CrossEntropyLoss();  d = 32                # ignore_index = -100 is the default
def pretrain(steps=900):                           # masked language model: no labels used
    enc, b = Encoder(), nn.Parameter(torch.zeros(len(V)))
    opt = torch.optim.Adam([*enc.parameters(), b], 3e-3)
    for _ in range(steps):
        x, _ = batch(64, clear + vague, per, loc);  m = (torch.rand(x.shape) < .2) & (x != 0)
        logits = enc(x.masked_fill(m, 1)) @ enc.e.weight.T + b       # tied to the embedding
        loss = CE(logits.flatten(0, 1), x.masked_fill(~m, -100).flatten())
        opt.zero_grad();  loss.backward();  opt.step()
    return enc.state_dict()

def finetune(state, n, steps=60):                  # n labelled vague sentences, 10 + 10 names
    enc, head = Encoder(), nn.Linear(d, 3)
    if state: enc.load_state_dict(state)
    x, y = batch(n, vague, per[:10], loc[:10])
    opt = torch.optim.Adam([*enc.parameters(), *head.parameters()], 1e-3)
    for _ in range(steps):
        loss = CE(head(enc(x)).flatten(0, 1), y.flatten())
        opt.zero_grad();  loss.backward();  opt.step()
    X, Y = batch(1000, vague, per[10:], loc[10:])  # names never seen with a label
    ent = Y > 0;  return (head(enc(X)).argmax(2) == Y)[ent].float().mean().item()

random.seed(0);  torch.manual_seed(0);  state = pretrain()
print("accuracy on entity words never seen with a label (chance about 0.5)")
print("labelled sentences      from scratch            pretrained")
for n in (10, 40):
    r = [[finetune(s, n) for _ in range(3)] for s in (None, state)]
    print(f"{n:10d}         " + "      ".join("  ".join(f"{v:.2f}" for v in q) for q in r))
E = state["e.weight"];  E = E / E.norm(dim=1, keepdim=True);  p, l = E[2:42], E[42:82]
print("\nmean cosine between word vectors after pretraining:  person-person %.2f,  "
      "person-place %.2f" % ((p @ p.T).mean(), (p @ l.T).mean()))
```

```text
accuracy on entity words never seen with a label (chance about 0.5)
labelled sentences      from scratch            pretrained
        10         0.38  0.38  0.36      0.95  0.69  0.88
        40         0.26  0.41  0.25      0.82  0.95  0.62

mean cosine between word vectors after pretraining:  person-person 0.61,  person-place -0.16
```

Think about what is asked here. In *"i really like P25"*, nothing tells you that P25 is a person, and no label ever said so. **From scratch** it is impossible, and the network is even below 0.5, since it often answers `O` for a word it does not know. The **pretrained** network has read *"P25 was born in L7"* and has put all persons into one region and all places into another (the cosines in the last line: $0.61$ against $-0.16$). Ten labels are then enough to give the two regions their names.

Do not read more into the numbers than they say. Three runs per cell, and they scatter between 0.62 and 0.95. That 40 labels look no better than 10 is noise of this kind. The gap between the two columns is not: the worst pretrained run is better than the best run from scratch.

### Step 5 — Cross-book synthesis

| Idea | Where it began in this guide | What it became |
|---|---|---|
| transfer | P8.9, P9.5: ImageNet | the normal way to work in NLP |
| context → word | CBOW, P10.5 | masked language modelling |
| past → next word | $n$-grams, P10.5 | GPT |
| unsupervised pretraining | Bengio's RBMs (Part 11) | given up for images, victorious for language |
| BIO tags | conditional random fields, P6.6 | a softmax per token; a CRF on top is still possible |
| pointing at the input | attention, P10.7 | start and end of an answer |

Goodfellow wrote in 2016 that unsupervised pretraining had largely been abandoned, *except in natural language processing*. This exception became the rule.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
>
> - **Another tokenizer than in pretraining.** Silent and fatal.
> - **Learning rate $10^{-3}$.** The pretrained knowledge is gone after a few steps.
> - **Tokens without a mask.** Padding changes your predictions; the same sentence then gives different answers in different batches.
> - **Believing the token accuracy.** Always compare with "everything is `O`".
> - **The same person in training and test.** For CVs, split by document.

Check yourself.

> [!CHECKPOINT]
>
> 1. Why can BERT not simply be asked to write a story? *(It was trained to see both sides of a gap. It has no causal mask, and no notion of "next".)*
> 2. `Ram ##an` carries the tag `I-PER`. Which labels do you give? *(`I-PER`, $-100$.)*
> 3. 1000 tokens, 950 of them `O`; the model always says `O`. Accuracy and entity $F_1$? *(95%; 0.)*
> 4. Start scores $(1,5,2)$, end scores $(6,1,3)$. Best valid span, counted from 0? *($1$–$2$ with $5+3=8$. The pair $(0,0)$ has 7. The separate maxima, $(1,0)$, are not valid.)*

---

## Putting It All Together

### The seven threads of Part 10

1. **Share over time.** One rule, applied at every step, reads sequences of any length. The gradient of a shared weight is the sum over its uses (P10.1, P10.2).
2. **A product forgets, a sum remembers.** The repeated matrix kills or explodes the gradient. The cell of the LSTM, the residual connection and attention all replace the product by a sum (P10.2, P10.3, P10.7, P10.9).
3. **Let the data decide.** A gate is a leaky unit whose time constant is computed anew at every step. An attention weight is a connection whose strength is computed anew for every sentence (P10.3, P10.7).
4. **You shall know a word by its company.** Counting, Word2Vec, GloVe and masked language models are four ways to use one fact (P10.5, P10.10).
5. **Sum over what you do not know.** CTC sums over alignments; soft attention averages over places. Both make a hidden choice differentiable (P10.7, P10.8).
6. **Model, objective, search: three suspects.** Before you repair, find out which one is guilty (P10.6).
7. **Hide the future.** Whoever may see the answer learns nothing. Teacher forcing shifts, the decoder masks, BERT covers words (P10.1, P10.4, P10.9).

### Four architectures side by side

| | RNN | LSTM / GRU | RNN + attention | Transformer |
|---|---|---|---|---|
| path between distant words | $n$ steps | $n$ steps, but a motorway | 1, from output to input | 1, between all |
| one step's Jacobian | $\mathrm{diag}(1-\mathbf a^2)\mathbf W_{aa}$ | $\mathrm{diag}(\Gamma_f)$ along the cell | direct sum | residual $+$ attention |
| parallel over time | no | no | no | yes, in training |
| cost per layer | $nd^2$ | $4nd^2$ | $+\,T_xT_y$ energies | $n^2d+nd^2$ |
| memory while streaming | one vector | two vectors | all annotations | all keys and values |
| built-in belief | order, recency | order, with gates | order $+$ look-up | none; positions are added |
| choose it when | rarely | few data, streams, small devices | history | there is data, or a pretrained model |

### One table to place every idea

| If the difficulty is… | then the tool is… | and its price is… |
|---|---|---|
| inputs of any length | recurrence, or attention with positions | no parallelism, or $n^2$ |
| loss becomes `nan` | gradient clipping | a slightly biased gradient |
| long memory | LSTM with a positive forget bias | four times the parameters of an RNN |
| the answer depends on the future | bidirectional | the whole sequence must be there |
| unseen $n$-grams | smoothing; better, embeddings | a belief about similarity |
| softmax over a million words | negative sampling, hierarchical softmax | no exact probabilities; a tree |
| the best whole sentence | beam search | $B$ times the work, no guarantee |
| outputs too short | length normalization | one more parameter, $\alpha$ |
| long inputs | attention | $T_xT_y$ |
| unknown alignment | CTC | frames vote independently |
| rare positives | more ones, precision and recall | a different question |
| saturated attention | $1/\sqrt{d_k}$ | none |
| several relations at once | several heads | narrower heads |
| few labels | pretraining and fine-tuning | someone must have paid for the pretraining |

### Cross-Book Synthesis: who teaches what best

| Topic | Read first | Then | Why |
|---|---|---|---|
| RNN basics | **Ng C5 W1** | Goodfellow §10.1–10.2 | pictures first, then the graph |
| BPTT | **Goodfellow §10.2.2** | Ng's optional lab | every node once (and mind the order in 10.21) |
| Long-term dependencies | **Goodfellow §10.7–10.11** | — | the only complete account in your library |
| LSTM, GRU | **Ng C5 W1** | Goodfellow §10.10 | *the cat was full*; then the variants |
| $n$-grams, smoothing | **Murphy §17.2.2** | Goodfellow §12.4.1 | smoothing as Bayes |
| Embeddings | **Ng C5 W2** | Goodfellow §12.4.2–12.4.3 | how, then why |
| Beam search, BLEU | **Ng C5 W3** | — | the only source, and very good |
| Attention, memory | **Ng C5 W3** | Goodfellow §10.12, §12.4.5 | the formula, then the larger idea |
| Speech | **Goodfellow §12.3** | Ng's trigger-word lab | history, then craft |
| Transformer | **Vaswani et al.** with Ng C5 W4 | the lab | ten pages that changed the field |
| A first glance | **Mitchell §4.8.3**, Nielsen Ch. 6 | — | one page each |

**Where the books disagree, or seem to.**

- *Is the forget gate essential?* The LSTM of 1997 had none. Later comparisons found it the most important part. Both are right: for memories that must never be emptied, the fixed weight 1 is perfect.
- *Is unsupervised pretraining dead?* Goodfellow says: yes, except for language. P10.10 shows the exception.
- *Are explicit memories the future?* Goodfellow ends his chapter with the neural Turing machine. What won was simpler: the sentence itself is the memory, and attention reads it.

### Rosetta vocabulary

| You read… | …it is the same as |
|---|---|
| hidden state, $h_t$, activation | $\mathbf a^{\langle t\rangle}$ |
| unrolling, unfolding | writing the recurrence as a feed-forward graph |
| backpropagation through time | backpropagation on that graph |
| teacher forcing | maximum likelihood with the true past as input |
| free running, open loop, autoregressive generation | the model's own output as input |
| input gate; $i_t$ | update gate $\Gamma_u$ |
| reset gate | relevance gate $\Gamma_r$ |
| constant error carousel | the cell line with $\Gamma_f=1$ |
| reservoir computing | echo state networks, liquid state machines |
| word vector, distributed representation | embedding $\mathbf e_w$ |
| context vector $\boldsymbol\theta$, output embedding | the second vector of Word2Vec and GloVe |
| deleted interpolation, Jelinek–Mercer smoothing | mixture of $n$-gram orders |
| reader, input RNN; writer, output RNN | encoder; decoder |
| alignment scores, energies | $e^{\langle t,t'\rangle}$ |
| annotations | encoder states |
| additive, concat attention | Bahdanau attention |
| multiplicative attention | dot-product attention |
| encoder–decoder attention, source attention | cross-attention |
| intra-attention | self-attention |
| causal, look-ahead, subsequent mask | lower triangle of ones |
| MFCCs, filter banks | features computed from a spectrogram |
| wake word, keyword spotting | trigger word detection |
| sequence labelling, token classification | NER, and its relatives |
| span prediction, reading comprehension | extractive QA |

### Part 10 Formula Sheet

**RNN.** $\mathbf a^{\langle t\rangle}=\tanh(\mathbf W_{aa}\mathbf a^{\langle t-1\rangle}+\mathbf W_{ax}\mathbf x^{\langle t\rangle}+\mathbf b_a)$, $\;\hat{\mathbf y}^{\langle t\rangle}=\mathrm{softmax}(\mathbf W_{ya}\mathbf a^{\langle t\rangle}+\mathbf b_y)$, $\;\mathcal L=\sum_t\mathcal L^{\langle t\rangle}$.

**BPTT.** $\boldsymbol\delta_a^{\langle t\rangle}=\mathbf W_{ya}^\top(\hat{\mathbf y}^{\langle t\rangle}-\mathbf y^{\langle t\rangle})+\mathbf W_{aa}^\top\mathrm{diag}(1-(\mathbf a^{\langle t+1\rangle})^2)\,\boldsymbol\delta_a^{\langle t+1\rangle}$, $\;\dfrac{\partial\mathcal L}{\partial\mathbf W_{aa}}=\sum_t\boldsymbol\delta_z^{\langle t\rangle}\mathbf a^{\langle t-1\rangle\top}$.

**The guilty product.**

$$
\frac{\partial\mathbf a^{\langle T\rangle}}{\partial\mathbf a^{\langle k\rangle}}=\prod_{t=k+1}^T\mathrm{diag}\big(1-(\mathbf a^{\langle t\rangle})^2\big)\mathbf W_{aa},\qquad\lVert\cdot\rVert_2\le\lVert\mathbf W_{aa}\rVert_2^{\,T-k}
$$

**Clipping.** If $\lVert\mathbf g\rVert\gt v$: $\mathbf g\leftarrow v\,\mathbf g/\lVert\mathbf g\rVert$.

**GRU.** $\mathbf c^{\langle t\rangle}=\Gamma_u\odot\tilde{\mathbf c}^{\langle t\rangle}+(1-\Gamma_u)\odot\mathbf c^{\langle t-1\rangle}$, $\;\tilde{\mathbf c}^{\langle t\rangle}=\tanh(\mathbf W_c[\Gamma_r\odot\mathbf c^{\langle t-1\rangle};\mathbf x^{\langle t\rangle}]+\mathbf b_c)$. Parameters $3\,[n_a(n_a+n_x)+n_a]$.

**LSTM.** $\mathbf c^{\langle t\rangle}=\Gamma_f\odot\mathbf c^{\langle t-1\rangle}+\Gamma_u\odot\tilde{\mathbf c}^{\langle t\rangle}$, $\;\mathbf a^{\langle t\rangle}=\Gamma_o\odot\tanh\mathbf c^{\langle t\rangle}$, $\;d\mathbf c^{\langle t-1\rangle}=d\mathbf c\odot\Gamma_f$. Parameters $4\,[n_a(n_a+n_x)+n_a]$. Start with $b_f\approx\ln T$.

**Language models.** $\hat A_{jk}=N_{jk}/N_j$; smoothed $(N_{jk}+\alpha_0m_k)/(N_j+\alpha_0)$; perplexity $\exp(-\frac1\tau\sum_t\ln P)$.

**Word vectors.** $\mathcal L=-\log\sigma(\boldsymbol\theta_t^\top\mathbf e_c)-\sum_i\log\sigma(-\boldsymbol\theta_{n_i}^\top\mathbf e_c)$; optimum $\log\frac{P(c,t)}{P(c)P_n(t)}-\log k$; $P_n\propto f^{3/4}$. GloVe: $\sum f(X_{ij})(\boldsymbol\theta_i^\top\mathbf e_j+b_i+b_j'-\log X_{ij})^2$.

**Debiasing.** Neutralize $\mathbf e-(\mathbf e^\top\mathbf g)\mathbf g$; equalize $\boldsymbol\mu_\perp\pm\sqrt{1-\lVert\boldsymbol\mu_\perp\rVert^2}\,\mathbf g$.

**Beam score.** $T_y^{-\alpha}\sum_t\log P(y^{\langle t\rangle}\mid\mathbf x,y^{\langle\lt t\rangle})$. **BLEU.** $\min(1,e^{1-r/c})\,(p_1p_2p_3p_4)^{1/4}$.

**Additive attention.** $e^{\langle t,t'\rangle}=\mathbf v^\top\tanh(\mathbf W_s\mathbf s^{\langle t-1\rangle}+\mathbf W_h\mathbf a^{\langle t'\rangle})$, $\;\boldsymbol\alpha=\mathrm{softmax}_{t'}(e)$, $\;\mathbf{context}=\sum\alpha\,\mathbf a$, $\;\partial\,\mathbf{context}/\partial e_j=\alpha_j(\mathbf a_j-\mathbf{context})$.

**CTC.** $P(\mathbf y\mid\mathbf x)=\sum_{\mathcal B(\pi)=\mathbf y}\prod_t\hat y^{\langle t\rangle}_{\pi_t}$; merge repeats, then remove blanks; $T\ge L+\#\text{doubles}$.

**Transformer.**

$$
\mathrm{softmax}\!\Big(\frac{\mathbf Q\mathbf K^\top}{\sqrt{d_k}}+\mathbf M\Big)\mathbf V,\qquad\operatorname{Var}(\mathbf q^\top\mathbf k)=d_k,\qquad d_k=\frac dh,\qquad\mathbf X\leftarrow\mathrm{LN}(\mathbf X+f(\mathbf X))
$$

$PE_{(pos,2i)}=\sin(pos/10000^{2i/d})$, $PE_{(pos,2i+1)}=\cos(pos/10000^{2i/d})$. Encoder layer without attention biases: $4d^2+2dd_{ff}+d_{ff}+d+4d$ parameters. Cost $O(n^2d)$, path length 1.

### Corrections to the source books and slides used in this Part

Nobody writes thousands of formulas without a slip. Keep this list next to the originals.

| Place | Printed | Should be |
|---|---|---|
| Goodfellow (10.21) | $\boldsymbol W^\top(\nabla_{\boldsymbol h^{(t+1)}}L)\,\mathrm{diag}(\dots)$ | $\boldsymbol W^\top\mathrm{diag}(\dots)\,(\nabla_{\boldsymbol h^{(t+1)}}L)$ |
| Goodfellow §10.8 | spectral radius below 1 makes the map *contractive* | only in the long run; a contraction needs the largest *singular* value below 1 |
| Goodfellow (12.18) | $\frac1m\sum_iw_i\,\partial a_{n_i}/\partial\theta$ with weights (12.17) that already sum to 1 | $\sum_iw_i\,\partial a_{n_i}/\partial\theta$, without $\frac1m$ |
| Murphy §17.2.2 | "0-gram … (i.e., only unigram statistics)" | 1-gram |
| Murphy (17.15), (17.16) | $\alpha m_k$ and $\lambda_j=\alpha/(N_j+\alpha_0)$ | $\alpha_0m_k$ and $\lambda_j=\alpha_0/(N_j+\alpha_0)$ |
| Mitchell §4.8.3 | the recurrent weight is the *mean* of the trained copies | keep the copies tied and *sum* their gradients |
| Ng C5 W1, slide "Full GRU" | $\Gamma_u*\tilde c^{\langle t\rangle}+(1-\Gamma_u)+c^{\langle t-1\rangle}$ | $\dots+(1-\Gamma_u)*c^{\langle t-1\rangle}$ |
| Ng C5 W2, slide "featurization view" | GloVe with $+\,b_i-b_j'-\log X_{ij}$ | $+\,b_i+b_j'-\log X_{ij}$ |
| Ng C5 W2 quiz, question 9, comment | $f(0)=0$ "is not necessary" | it is, because of $\log0$; the marked answer is right |
| Ng C5 W2 lab, equations (9) and (10) | denominator $\lVert(\mathbf e_w-\boldsymbol\mu_\perp)-\boldsymbol\mu_B\rVert$ | $\lVert\mathbf e_{wB}-\boldsymbol\mu_B\rVert$, with vectors of length 1 |
| Ng C5 W3, slide "Bleu details"; course notes §3.5 | $\exp(\frac14\sum p_n)$ | $\exp(\frac14\sum\log p_n)$ |
| the same slide | $\mathrm{BP}=\exp(1-\text{output}/\text{reference})$ | $\exp(1-\text{reference}/\text{output})$ |
| Ng C5 W3, trigger-word lab | keep rate 0.8, coded as `Dropout(0.8)` | `Dropout(0.2)` |
| Ng C5 W4, slide "Transformer Details" | $1000^{2i/d}$ | $10000^{2i/d}$ |
| Ng C5 W4 lab, `create_look_ahead_mask` | "upper triangular" | lower triangular (the code is right) |
| Ng C5 W4 NER lab | tags by spaces, `is_split_into_words=False` | tokenize the list of words, `is_split_into_words=True` |
| Vaswani et al., §6.1 | big model, English–French: 41.0 | 41.8 in the abstract and in Table 2 |

---

## Part 10 Mastery Exam

*Closed book. Three and a half hours. Paper, pencil, a calculator, and for Question 17 an editor.*

### Section A — Recurrence and memory

**Question 1 (exit test, first half).** (a) For $\mathbf a^{\langle t\rangle}=\tanh(\mathbf W_{aa}\mathbf a^{\langle t-1\rangle}+\mathbf W_{ax}\mathbf x^{\langle t\rangle}+\mathbf b)$, write $\partial\mathbf a^{\langle T\rangle}/\partial\mathbf a^{\langle k\rangle}$ as a product. (b) Show that it vanishes if $\lVert\mathbf W_{aa}\rVert_2\lt1$. (c) Write the corresponding product along the cell of an LSTM, and say in two sentences why it can behave well. (d) Does the LSTM guarantee long memory?

> [!CHECKPOINT]
> **Answer 1.** (a) $\prod_{t=k+1}^{T}\mathrm{diag}\big(1-(\mathbf a^{\langle t\rangle})^2\big)\mathbf W_{aa}$, later steps on the left.
>
> (b) Norms multiply at most. The diagonal factor has norm $\le1$, since $0\le1-a^2\le1$. So the product has norm $\le\lVert\mathbf W_{aa}\rVert_2^{T-k}\to0$.
>
> (c) $\mathrm{diag}\big(\prod_t\Gamma_f^{\langle t\rangle}\big)$, with the gates held fixed. There is no weight matrix and no activation slope in it. The gate is computed from the data and can stay near 1 for as long as the network wants.
>
> (d) No. It makes long memory reachable. With a forget bias of 0 or 1, the product at the start of training is already tiny for long spans (Block 6).

**Question 2 (BPTT by hand).** $a^{\langle t\rangle}=wa^{\langle t-1\rangle}+x^{\langle t\rangle}$, $a^{\langle0\rangle}=0$, input $(1,0,1)$, $w=2$, loss $\frac12(a^{\langle3\rangle}-4)^2$. (a) Forward. (b) Backward, with the contribution of each step. (c) Check by differentiating directly. (d) Clip the gradient at norm 1.

> [!CHECKPOINT]
> **Answer 2.** (a) $1,\,2,\,5$.
>
> (b) $\delta^{\langle3\rangle}=1$, $\delta^{\langle2\rangle}=2$, $\delta^{\langle1\rangle}=4$. Contributions $\delta^{\langle t\rangle}a^{\langle t-1\rangle}$: $1\cdot2=2$, $2\cdot1=2$, $4\cdot0=0$. Sum 4.
>
> (c) $a^{\langle3\rangle}=w^2+1$, so $\mathcal L'=(w^2+1-4)\cdot2w=1\cdot4=4$ ✓.
>
> (d) $4\to1$.

**Question 3 (counting).** $n_x=100$, $n_a=64$. Parameters of (a) a plain RNN layer (without output), (b) a GRU, (c) an LSTM, (d) a bidirectional LSTM with a softmax over 5 tags at every step? (e) What changes if the sentences become twice as long?

> [!CHECKPOINT]
> **Answer 3.** (a) $64\cdot164+64=10\,560$. (b) Three times: $31\,680$. (c) Four times: $42\,240$.
>
> (d) $2\cdot42\,240+(128+1)\cdot5=84\,480+645=85\,125$.
>
> (e) Nothing. Only time and memory grow.

**Question 4 (one LSTM cell).** $c^{\langle t-1\rangle}=1$, $\Gamma_f=0.8$, $\Gamma_u=0.5$, $\tilde c=0.4$, $\Gamma_o=0.5$. (a) $c^{\langle t\rangle}$ and $a^{\langle t\rangle}$. (b) From outside come $da=2$ and, from the next cell, $dc=0.1$. Compute the complete $dc$, then $dc^{\langle t-1\rangle}$, and $dz_f$, $dz_u$, $dz_c$, $dz_o$.

> [!CHECKPOINT]
> **Answer 4.** (a) $c=0.8+0.2=1.0$; $a=0.5\tanh1=0.381$.
>
> (b) $dc=0.1+2\cdot0.5\cdot(1-0.762^2)=0.1+0.420=0.520$. $dc^{\langle t-1\rangle}=0.8\cdot0.520=0.416$.
>
> $dz_f=0.520\cdot1\cdot0.8\cdot0.2=0.083$; $\;dz_u=0.520\cdot0.4\cdot0.25=0.052$; $\;dz_c=0.520\cdot0.5\cdot(1-0.16)=0.218$; $\;dz_o=2\cdot0.762\cdot0.25=0.381$.

**Question 5 (forget bias).** You need memory over 200 steps. (a) Which constant gate value lets half of the gradient through? (b) Which bias gives this value, if all other inputs of the gate are zero? (c) What remains with bias 1? (d) Compare with the rule $b_f=\ln T$.

> [!CHECKPOINT]
> **Answer 5.** (a) $0.5^{1/200}=0.99654$. (b) $\ln\frac{0.99654}{0.00346}=5.66$.
>
> (c) $0.731^{200}\approx6\cdot10^{-28}$. Nothing.
>
> (d) $\ln200=5.30$ gives $\sigma(5.30)^{200}=0.37\approx1/e$: a memory of about $T$ steps, as the rule intends.

### Section B — Words

**Question 6 (smoothing).** After context $j$ we have seen 8 words, among them $k$ twice. $\alpha_0=2$, $m_k=0.05$. (a) $P(k\mid j)$? (b) $P(l\mid j)$ for a word with $N_{jl}=0$, $m_l=0.01$? (c) $P(k\mid\text{new context})$? (d) Why should $m_k$ count contexts and not occurrences?

> [!CHECKPOINT]
> **Answer 6.** (a) $(2+0.1)/10=0.21$. (b) $0.02/10=0.002$. (c) $N_j=0$, so $\lambda=1$ and $P=m_k=0.05$.
>
> (d) We back off when the context is unknown. So the question is how likely $k$ is in a *new* context, and the evidence for this is the number of different contexts in which $k$ has already appeared. *See* is frequent, but nearly always after *you*.

**Question 7 (negative sampling).** (a) Derive the optimal score for a pair $(c,t)$. (b) A pair is 8 times more frequent than chance (with respect to $P_n$), $k=4$. Optimal score? (c) Scores are $1$ for the real pair, $-1$ and $0$ for two negatives. Loss, and the gradient with respect to each score? (d) How many vectors change in this step? With the full softmax and $\lvert V\rvert=10\,000$?

> [!CHECKPOINT]
> **Answer 7.** (a) Loss per pair: $-P(c,t)\log\sigma(s)-kP(c)P_n(t)\log\sigma(-s)$. Derivative zero: $P(c,t)(1-\sigma)=kP(c)P_n(t)\sigma$. With $\sigma/(1-\sigma)=e^s$: $s=\log\frac{P(c,t)}{P(c)P_n(t)}-\log k$.
>
> (b) $\ln8-\ln4=0.693$.
>
> (c) $-\ln\sigma(1)-\ln\sigma(1)-\ln\sigma(0)=0.313+0.313+0.693=1.320$. Gradients $\sigma-y$: $-0.269$, $0.269$, $0.5$.
>
> (d) Four: $\mathbf e_c$ and three $\boldsymbol\theta$. With the softmax, $10\,001$.

**Question 8 (debiasing).** Two dimensions, $\mathbf g=(1,0)$. $\mathbf e_1=(0.6,0.8)$ and $\mathbf e_2=(-0.28,0.96)$ are a definitional pair, $\mathbf n=(0.6,0.8)$ an occupation. (a) Neutralize $\mathbf n$ (do not rescale). (b) Equalize the pair. (c) Check lengths and the scalar products with the neutral word.

> [!CHECKPOINT]
> **Answer 8.** (a) $(0,\,0.8)$.
>
> (b) $\boldsymbol\mu=(0.16,0.88)$, $\boldsymbol\mu_\perp=(0,0.88)$, $\sqrt{1-0.7744}=0.475$. So $(0.475,0.88)$ and $(-0.475,0.88)$.
>
> (c) $0.475^2+0.88^2=0.2256+0.7744=1$ ✓. Both scalar products are $0.8\cdot0.88=0.704$ ✓.

### Section C — From sequence to sequence

**Question 9 (beam).** $P(A)=0.6$, $P(B)=0.4$. After $A$: $C\,(0.4)$, $D\,(0.35)$, `<EOS>` $(0.25)$. After $B$: $C\,(0.9)$, `<EOS>` $(0.1)$. After $AC$, $AD$, $BC$: always `<EOS>`. (a) Greedy result? (b) $B=2$, step by step. (c) Two finished sentences have $\ln P=-2.0$ with $T_y=4$, and $-3.6$ with $T_y=9$. Who wins for $\alpha=0$, for $\alpha=1$? At which $\alpha$ is it a tie?

> [!CHECKPOINT]
> **Answer 9.** (a) $A\,C$ `<EOS>`, $P=0.24$.
>
> (b) Step 1: $A$ 0.6, $B$ 0.4. Step 2: $BC$ 0.36, $AC$ 0.24, ($AD$ 0.21, $A$ `<EOS>` 0.15, $B$ `<EOS>` 0.04). Keep $BC$ and $AC$. Step 3: $BC$ `<EOS>` with $0.36$ wins.
>
> (c) $\alpha=0$: the first, $-2.0\gt-3.6$. $\alpha=1$: $-0.5$ against $-0.4$, the second. Tie: $2.0/4^\alpha=3.6/9^\alpha$, so $(9/4)^\alpha=1.8$ and $\alpha=\ln1.8/\ln2.25=0.725$.

**Question 10 (who is guilty?).** Human sentence: $\ln P(\mathbf y^*\mid\mathbf x)=-9$, 10 tokens. System output: $\ln P(\hat{\mathbf y}\mid\mathbf x)=-7$, 5 tokens, and clearly worse. (a) The decoder uses no length normalization. Model or search? (b) It uses $\alpha=1$. Model or search? (c) On your dev set, 80% of the errors are of the type in (a). Your colleague wants to raise $B$ from 10 to 100. Your advice?

> [!CHECKPOINT]
> **Answer 10.** (a) $-9\lt-7$: the model (with its objective) prefers the bad sentence.
>
> (b) Scores $-0.9$ and $-1.4$: now $\mathbf y^*$ is better in the quantity being maximized, and the search did not find it. Search.
>
> (c) Do not. A better search finds sentences with even higher $P$, and the model is wrong about them. Length normalization first, since these outputs are too short; then the model.

**Question 11 (BLEU).** Output *"a cat is on the mat"*. References: *"the cat is on the mat"* and *"there is a cat on the mat"*. (a) $p_1$ to $p_4$. (b) BP and BLEU. (c) Somebody forgets the clipping. Which output gets $p_1=1$ without containing any information? (d) Why not simply use the unigram precision?

> [!CHECKPOINT]
> **Answer 11.** (a) $6/6$; $5/5$ (*a cat* comes from reference 2); $3/4$ (*a cat is* is missing); $2/3$.
>
> (b) $c=r=6$, so $\mathrm{BP}=1$. $(1\cdot1\cdot0.75\cdot0.667)^{1/4}=0.5^{1/4}=0.841$.
>
> (c) *"the the the …"*.
>
> (d) It ignores the order: *"mat the on is cat the"* would be perfect.

### Section D — Attention and sound

**Question 12 (additive attention).** Energies $(0,\ln3,0)$, annotations (numbers) $(1,2,6)$. (a) Weights and context. (b) The derivatives of the context with respect to the three energies, from the general formula. Why do they sum to zero? (c) Why must $\mathbf s^{\langle t-1\rangle}$ and not $\mathbf s^{\langle t\rangle}$ enter the energies?

> [!CHECKPOINT]
> **Answer 12.** (a) $(0.2,\,0.6,\,0.2)$; $0.2+1.2+1.2=2.6$.
>
> (b) $\alpha_j(a_j-2.6)$: $-0.32,\;-0.36,\;0.68$. Adding the same number to all energies does not change a softmax, so the derivative in the direction $(1,1,1)$ is zero.
>
> (c) $\mathbf s^{\langle t\rangle}$ is computed from the context, which is computed from the energies. It does not exist yet.

**Question 13 (CTC).** Three frames, in each $P(\_)=0.5$, $P(a)=0.3$, $P(b)=0.2$. (a) List all paths for *ab* and compute $P(ab)$. (b) $P(aa)$? (c) Which single path is the most probable, and which *text* is the most probable, given $P(a)=0.342$ and $P(b)=0.198$? (d) Minimum number of frames for *balloon*?

> [!CHECKPOINT]
> **Answer 13.** (a) $aab$ $0.018$, $abb$ $0.012$, $a\_b$, $\_ab$, $ab\_$ each $0.030$. Sum $0.120$.
>
> (b) Only $a\_a$: $0.3\cdot0.5\cdot0.3=0.045$.
>
> (c) The path $\_\,\_\,\_$ with $0.125$, which is the empty text. But the text *a* has $0.342$.
>
> (d) 7 letters and two doubles (*ll*, *oo*): 9.

**Question 14 (trigger word).** (a) $T_x=5511$, Conv1D with filter 15 and stride 4. $T_y$? (b) The word ends at 4 s of 10 s. Where are the 50 ones? (c) Your model has 98% accuracy on the dev set. Are you happy? (d) Why no bidirectional GRU? (e) Training data are synthetic. What must the dev set be?

> [!CHECKPOINT]
> **Answer 14.** (a) $\lfloor5496/4\rfloor+1=1375$. (b) $\lfloor0.4\cdot1375\rfloor=550$: steps 551 to 600.
>
> (c) Not yet. Look at the share of zeros: always answering 0 may give as much. Ask for precision and recall per event.
>
> (d) The answer must come at once, not after the whole clip.
>
> (e) Real recordings, like those in use.

### Section E — The Transformer

**Question 15 (exit test, second half).** (a) Prove $\operatorname{Var}(\mathbf q^\top\mathbf k)=d_k$ under suitable assumptions, and name each place where you use one. (b) Why does large variance harm learning? Use the derivative of the softmax. (c) Suppose the components of $\mathbf q$ have mean 1 instead of 0 (everything else unchanged). What is the variance now?

> [!CHECKPOINT]
> **Answer 15.** (a) $\mathbb E[q_ik_i]=0$ (independence, zero mean). $\operatorname{Var}(q_ik_i)=\mathbb E[q_i^2]\mathbb E[k_i^2]=1$ (independence; zero mean and unit variance). Sum over $i$: variances add, because the products are independent. Result $d_k$; after division by $\sqrt{d_k}$, 1.
>
> (b) Large scores make the softmax almost one-hot. Its Jacobian $\mathrm{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ is then almost zero, and no gradient reaches $\mathbf W^Q$ and $\mathbf W^K$.
>
> (c) $\mathbb E[q_i^2]=1+1=2$ and $\mathbb E[q_ik_i]=0$ still, since $\mathbb E[k_i]=0$. So $2d_k$.

**Question 16 (by hand).** $\mathbf Q=\mathbf K=\mathbf V=\mathbf X=\begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}$, one head, no projections. (a) The scaled scores. (b) The output of token 3. (c) The output of token 2 with a causal mask. (d) Exchange tokens 1 and 2, without mask. What happens to the output of token 3? What does that prove, and what is the remedy?

> [!CHECKPOINT]
> **Answer 16.** (a) $\frac1{\sqrt2}\begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}$.
>
> (b) Scores $(0.707,0.707,1.414)$, weights $(0.248,0.248,0.503)$. Output $(0.752,\,0.752)$.
>
> (c) Scores $(0,0.707,-\infty)$, weights $(0.330,0.670,0)$. Output $(0.330,\,0.670)$.
>
> (d) Nothing: the same weights and values appear in another order, and a sum does not care. Self-attention does not know the order. Add positional encodings.

**Question 17 (code).** Write multi-head attention with an optional mask in NumPy, without loops over heads or positions. It must also serve as cross-attention. Test it: against loops, for the sum of the weights, and for causality.

Here is one solution. Read it only after you have written yours.

```python
# Exam, Question 17 — multi-head attention without a loop over heads or positions
import numpy as np
def softmax(z): z = np.exp(z - z.max(-1, keepdims=True));  return z / z.sum(-1, keepdims=True)

def multi_head(X, Mem, WQ, WK, WV, WO, h, allowed=None):   # rows = tokens; 1 = may look
    d = WQ.shape[1];  assert d % h == 0
    cut = lambda M: M.reshape(len(M), h, d // h).transpose(1, 0, 2)   # to (h, n, d_k)
    Q, K, V = cut(X @ WQ), cut(Mem @ WK), cut(Mem @ WV)
    S = Q @ K.transpose(0, 2, 1) / np.sqrt(d // h)                      # (h, n_q, n_k)
    if allowed is not None: S = np.where(allowed == 1, S, -1e9)
    A = softmax(S)
    return (A @ V).transpose(1, 0, 2).reshape(len(X), d) @ WO, A        # glue the heads, mix

rng = np.random.default_rng(0);  n, d, h = 5, 12, 3
W = [rng.normal(size=(d, d)) for _ in range(4)];  X = rng.normal(size=(n, d))
out, A = multi_head(X, X, *W, h, np.tril(np.ones((n, n))))
slow = np.zeros((n, d))                                                 # the same, by loops
for i in range(n):
    for j in range(h):
        c = slice(j * d // h, (j + 1) * d // h);  q = X[i] @ W[0][:, c]
        s = np.array([q @ (X[t] @ W[1][:, c]) for t in range(i + 1)]) / np.sqrt(d // h)
        slow[i, c] = softmax(s) @ np.array([X[t] @ W[2][:, c] for t in range(i + 1)])
print("agrees with the loops:", np.allclose(out, slow @ W[3]))
print("rows sum to one:", np.allclose(A.sum(-1), 1),
      "  weight on the future:", np.triu(A, 1).max())
X2 = X.copy();  X2[3:] += 5;  out2, _ = multi_head(X2, X2, *W, h, np.tril(np.ones((n, n))))
print("change per position when tokens 4 and 5 change:", np.abs(out2 - out).max(1).round(2))
mem = rng.normal(size=(7, d));  o, A = multi_head(X, mem, *W, h)
print("cross-attention, 5 queries on 7 keys:", o.shape, A.shape)
```

```text
agrees with the loops: True
rows sum to one: True   weight on the future: 0.0
change per position when tokens 4 and 5 change: [ 0.    0.    0.   45.5  71.07]
cross-attention, 5 queries on 7 keys: (5, 12) (3, 5, 7)
```

Check yourself: the usual mistakes are a softmax over the wrong axis, a direct `reshape(h, n, d_k)` without `transpose` (the test against loops finds it), and a mask with the opposite meaning (the causality test finds it).

**Question 18 (numbers).** $d=256$, $h=4$, $d_{ff}=1024$, $n=1000$ tokens. Attention without biases. (a) $d_k$? (b) Parameters of one encoder layer? (c) How many attention weights per layer for one sentence, and how many megabytes at 4 bytes each? (d) The text becomes ten times longer. (c) again? (e) For which $n$ is self-attention cheaper than a recurrent layer of the same width, by the orders of Table 1?

> [!CHECKPOINT]
> **Answer 18.** (a) 64.
>
> (b) Attention $4\cdot256^2=262\,144$; FFN $2\cdot256\cdot1024+1024+256=525\,568$; two layer norms $2\cdot2\cdot256=1024$. Together $788\,736$.
>
> (c) $4\cdot1000^2=4$ million; 16 MB. (d) A hundred times more: 1.6 GB, per layer and sentence.
>
> (e) $n^2d\lt nd^2$, so for $n\lt d=256$.

**Question 19 (diagnosis).** Name the most likely cause. (a) The training loss of a Transformer is nearly zero after 200 steps; the translations are garbage. (b) The same sentence gets another translation if it is batched with a longer one. (c) A model whose encoder has no positional encoding gives the same translation for *"dog bites man"* and *"man bites dog"*. (d) The loss of an RNN becomes `nan` after three quiet hours. (e) After fine-tuning with learning rate $10^{-3}$, BERT is no better than a new network. (f) The language model's samples are excellent, and all of them are in the training set.

> [!CHECKPOINT]
> **Answer 19.** (a) The decoder sees the answer: the target is not shifted, or the causal mask is missing or reversed.
>
> (b) The padding mask is missing.
>
> (c) No bug, but mathematics: the encoder's output is only permuted, and cross-attention sums over it, so the decoder sees exactly the same. Add positions.
>
> (d) The cliff. Clip the gradient norm.
>
> (e) The pretrained weights were destroyed. Use $10^{-5}$ to $5\cdot10^{-5}$.
>
> (f) Overfitting. Measure the perplexity on held-out text, and count the copies.

### Section F — Applications

**Question 20 (NER and QA).** (a) Gold entities, as (type, first word, last word): (PER,0,1), (ORG,4,6), (LOC,8,8). Predicted: (PER,0,1), (ORG,4,5), (LOC,8,8), (PER,10,10). Precision, recall, $F_1$? (b) Tag `B-ORG` on a word that becomes three pieces. Labels? (c) Start scores $(2,0,4,1)$, end scores $(3,1,0,2)$ for four tokens. Separate maxima? Best valid span? (d) Why does fine-tuning with 40 labels work at all?

> [!CHECKPOINT]
> **Answer 20.** (a) Two are exactly right (the ORG has the wrong end). Precision $2/4$, recall $2/3$, $F_1=0.571$.
>
> (b) `B-ORG`, $-100$, $-100$.
>
> (c) Maxima: start 2, end 0, not valid. Valid sums: $(0,0)=5$, $(0,1)=3$, $(0,3)=4$, $(2,2)=4$, $(2,3)=6$, $(3,3)=3$ … Best is 2–3 with 6.
>
> (d) Because the body already separates the classes: pretraining without labels has put words with similar surroundings near each other. The labels only give names to the regions.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q1, Q15 and Q17 perfect, at least 13 others solid | go to Part 11 |
| Q1 or Q2 shaky | P10.2 again, with your own numbers; then the backward pass of P7.4 |
| Q4 weak | close the book and write `lstm_cell_backward`; the gradient check is your judge |
| Q7 weak | P2.6 for logistic regression, then the derivation in P10.5 |
| Q9–Q11 weak | change the table in Block 12 and predict the result before you run it |
| Q13 weak | the forward algorithm of P6.4; CTC is the same with a different graph |
| Q15 or Q16 weak | do not go on. Everything modern in language and vision is built on these two pages |
| Q18 weak | count the base Transformer of the paper: 63 million |
| Section F weak | run Block 21 with other numbers of labels, and with ten seeds instead of three |

---

## Where we go next

We began with a shuffled sentence and with a cat that **was** full. We tried to carry one bit through a dozen words, and saw it die in a product of matrices. We gave it a cell in which it could rest. We let the network look back at the source instead of remembering it. And finally we removed the remembering altogether, and only the looking was left.

Look at what we did in P10.10, almost in passing. We hid words and let the network guess them. Nobody had labelled anything. And yet the network came back with an order in its head: persons here, places there. That raises a question larger than language. **Can a machine find good descriptions of the world without a teacher?** And if it knows the world that well, can it *invent* new pieces of it: a face that never existed, as we invented *Vinyctrosaurus*?

**Part 11** is about this. You already own half of the tools. The Transformer decoder is a *generative model*: it writes the joint probability as a product of conditionals, one token after the other. In Part 11 it appears again as one family among several, next to autoencoders, Boltzmann machines, variational autoencoders and adversarial networks. Negative sampling returns as noise-contrastive estimation, and then you will see that it was never a trick, but a way around the hardest sum in machine learning.

You have learned to ask: *what must the network remember, and where should it look?* Now we ask: *what would the network see, if it closed its eyes?*
