# Part 12 — Reinforcement Learning, the Decision Atlas and the Mastery Capstone

*Unified from Mitchell (Ch. 13 and §1.3), Murphy (§5.7.3, §10.6, §16.7), Goodfellow–Bengio–Courville (§12.5), Nielsen (Ch. 6 and the Appendix* Is there a simple algorithm for intelligence?*), Bengio's* Learning Deep Architectures for AI *(§9.2, §9.3), and all thirteen quizzes that we have from Andrew Ng's Courses 1, 3, 4 and 5.*

---

## Before we begin

In eleven Parts we had one luxury, and I never pointed at it. Somebody always told the learner what the right answer was. In supervised learning it was a label. In unsupervised learning it was the data themselves, which the model had to make probable. In both cases the answer was there *at the same moment* as the question.

A child who learns to ride a bicycle has no such luxury. Nobody says "at 14:03 and 12 seconds the handlebar should have been at 7 degrees". There is only the asphalt, four seconds later. Which of the hundred small movements was the wrong one?

That is the last kind of learning in this guide, **reinforcement learning**, and it fills the first four modules. The other four are the harvest. We will turn everything into a decision atlas, put every algorithm into one table, check every quiz answer from first principles, and sit a final exam in which each problem needs at least three of our seven books at once.

> [!INTUITION]
> Think of three ways to learn a city.
>
> *Supervised:* a guide sits next to you and says "left" at each corner. *Unsupervised:* you walk without a goal and slowly notice that the city has districts. *Reinforcement:* you are alone and hungry, and somewhere there is a good restaurant. You learn that a corner is good not because someone praised it, but because it leads to a corner that leads to the restaurant.
>
> The value of the restaurant flows **backwards** through the streets. That one sentence is the whole of modules P12.1 to P12.4.

**What I assume.** Expected loss and Bayes decisions (P1.10); the checkers player and its critic (P1.1); Hoeffding's inequality and PAC bounds (P1.12); running averages and the Robbins–Monro conditions (P2.9); Bayesian linear regression (P2.3); influence diagrams and the oil wildcatter (P6.1); the Viterbi algorithm (P6.4); backpropagation (P7.4). For the capstone modules I assume all of it, and I tell you each time where to look it up.

**What you should be able to do at the end** (the exit test from the syllabus):

1. Run $\hat Q(s,a)\leftarrow r+\gamma\max_{a'}\hat Q(s',a')$ by hand on a four-state deterministic world until it stops changing.
2. Take three problems you have never seen and defend, in one paragraph each, your choice of model.

Both are in the Grand Exam: the first is Problem 1, the second closes Problem 10.

### The map of the territory

```mermaid
flowchart TB
    subgraph R1[" "]
    direction LR
    A["<b>P12.1</b><br/>The task: MDP,<br/>values, Bellman"] --> B["<b>P12.2</b><br/>Q-learning without<br/>a model"]
    B --> C["<b>P12.3</b><br/>Noise, TD(0)<br/>and TD(λ)"]
    C --> D["<b>P12.4</b><br/>Function approximation<br/>and bandits"]
    end
    subgraph R2[" "]
    direction LR
    E["<b>P12.5</b><br/>Decision<br/>atlas"] --> F["<b>P12.6</b><br/>Grand unified<br/>table"]
    F --> G["<b>P12.7</b><br/>Quizzes and<br/>grand exam"]
    G --> H["<b>P12.8</b><br/>Open questions<br/>and farewell"]
    end
    R1 --> R2

    classDef rl fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef atlas fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef exam fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef last fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,B,C,D rl
    class E,F atlas
    class G exam
    class H last
```

| Module | Question it answers |
|---|---|
| **P12.1** The RL task | What does it mean to act *well over time*, and how do I compute it when I know the world? |
| **P12.2** Q-learning | How do I act well when I do not know the world? Why must it converge? |
| **P12.3** Noise and TD | What if the same action has different results? How far ahead should I look before I learn? |
| **P12.4** Generalization, bandits | What if there are more states than atoms in a mountain? How much should I explore? |
| **P12.5** Decision atlas | Here are my data. Which model do I train on Monday? |
| **P12.6** Grand unified table | What do ninety algorithms look like when all of them answer the same seven questions? |
| **P12.7** Quizzes and exam | Can I prove each answer, and can I join the seven books? |
| **P12.8** Closing | What does nobody know yet? |

### Notation, and a phrasebook for this Part

Reinforcement learning borrowed its letters from everybody. Four of them already had another job in this guide.

| Symbol | Meaning here | Meaning elsewhere in this guide |
|---|---|---|
| $s_t,\ a_t$ | state and action at time $t$ | $a$ was an activation |
| $r_t$ | the reward for doing $a_t$ in $s_t$ (Mitchell). The figure, and most modern texts, write $r_{t+1}$ for the same number | $r_{ik}$ was a responsibility |
| $\delta(s,a)$ | the deterministic **transition function**: the next state | $\boldsymbol\delta^{[l]}$ was the error signal of backprop |
| $\delta_t$ | the **TD error** at time $t$: how surprised we are | |
| $P(s'\mid s,a)$ | the transition probabilities in a noisy world | |
| $\pi(s)$ | the policy: which action in which state | $\pi_k$ was a mixing weight |
| $V^\pi,\ V^*$ | value of a state under $\pi$, under the best policy | |
| $Q(s,a),\ \hat Q$ | the true action value, and our current estimate | $Q$ in EM was the expected complete log-likelihood |
| $\gamma\in[0,1)$ | discount factor | $\gamma$ was a kernel width, and batch norm's scale |
| $\lambda\in[0,1]$ | how far TD looks ahead | $\lambda$ was the regularization strength |
| $\alpha_n$ | learning rate at the $n$-th visit | |

> [!PITFALL]
> A $\delta$ with **two arguments** is the world: "where do I land?" A $\delta$ with a **time index** is a feeling: "how wrong was I?" Mitchell uses the first; everybody who writes about TD learning uses the second. Both appear in P12.3, sometimes in one line.

As always in this guide, one example is one **column** when a neural network appears. "Beyond the library" marks the few places where I leave our seven books, because deep reinforcement learning is younger than most of them.

---

## P12.1 — The Reinforcement Learning Task

### Step 1 — Intuition

You play a game of chess and lose at move 40. Which move was the mistake? Perhaps move 39, which only looked bad. Perhaps move 12, which looked brilliant. The game gives you **one number, at the end**, for forty decisions. To divide this one number fairly among forty decisions is the **credit assignment problem**. It is the heart of reinforcement learning.

There is a second difficulty, and it is deeper than it looks. A supervised learner receives its examples. A reinforcement learner *makes* its examples: what it sees tomorrow depends on what it does today. If it always does what looks best now, it will never see the thing that is better. If it always tries something new, it never earns anything. This is the dilemma of **exploration and exploitation**.

> [!INTUITION]
> Imagine you return to the same city every summer. You know one good restaurant. Every evening you must choose: the good one again, or the unknown one around the corner?
>
> On your *last* evening you should go to the good one. On your *first* evening of twenty you should try the unknown one, because if it is better you can enjoy it nineteen more times. The value of an experiment depends on **how much future is left to use its result**. Keep this sentence; in P12.4 it becomes a formula.

### Step 2 — Visual mental model

![Reinforcement Learning MDP Loop and Gridworld Optimal Value Function and Policy](figures/fig24_rl_mdp_and_gridworld.png)

**Panel A** is the loop. The agent sees a state, chooses an action, the world answers with a reward and a new state. Nothing else ever happens. Compare it with supervised learning, where there is no arrow from the learner back to the world.

**Panel B** is a small world that will be with us for three modules. There are $4\times4$ cells, the discount is $\gamma=0.9$. Entering the goal gives $+10$, entering the trap gives $-10$, every other step costs $0.2$, and if you bump into the wall or the border you stay where you are. The number in each cell is $V^*$, the best discounted sum of rewards that you can still collect from there. The arrow is the best action.

Look at the numbers as if they were heat. The goal is a warm stove. Next to it the value is $10.0$. One step further it is $0.9\cdot10-0.2=8.8$, then $0.9\cdot8.8-0.2=7.72$, and so on. The warmth goes through the free cells, *around* the wall, and becomes a little weaker with each step. And the policy? It is simply: **walk towards the warmth.** The agent needs no plan and no map of the route. If the values are right, being greedy one step ahead is being wise about the whole future.

Look also at the cell under the trap (third row, last column). Its value is $6.7$, and its arrow points *left*, away from the goal, although the goal is only two cells above it. The direct way leads through the trap.

Here is the map of the whole subject. Two questions decide where you are: *do I know the world's rules?* and *do the states fit into a table?*

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 28, "rankSpacing": 30}}}%%
flowchart TD
    S["<b>Goal: act well over time</b><br/>maximize the sum of discounted rewards"] --> K{{"Are P(s′|s,a) and r(s,a)<br/>known?"}}
    K -->|"yes: plan"| DP["<b>Model-based<br/>dynamic programming</b><br/>value iteration<br/>policy iteration (P12.1)"]
    K -->|"no: learn from experience"| MF["<b>Model-free</b><br/>learn values from samples"]
    MF --> Q["<b>Q-learning</b><br/>looks one step ahead,<br/>learns off-policy (P12.2)"]
    MF --> TD["<b>TD(λ)</b><br/>λ = 0: one step<br/>λ = 1: Monte Carlo (P12.3)"]
    K -->|"no: learn the rules first"| DY["<b>Dyna</b><br/>learn a model, then<br/>practise inside it (P12.2)"]
    MF --> BA["<b>Bandits</b><br/>only one state:<br/>pure exploration (P12.4)"]
    DP --> T{{"Do all states<br/>fit into a table?"}}
    Q --> T
    TD --> T
    T -->|"yes"| TA["<b>Lookup table</b><br/>convergence theorems hold"]
    T -->|"no"| FA["<b>Function approximation</b><br/>checkers, TD-Gammon,<br/>deep Q-networks (P12.4)<br/>powerful, no guarantee"]

    classDef core fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef good fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef free fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef warn fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef ask fill:#f1f5f9,stroke:#0f172a,color:#0f172a
    class S core
    class K,T ask
    class DP,TA good
    class MF,Q,TD,DY,BA free
    class FA warn
```

### Step 3 — Full development

#### 3.1 Four differences from everything before

Mitchell (§13.1) lists them, and it is worth reading each one against what you know.

1. **Delayed reward.** The training information is not a pair $\langle s,\pi^*(s)\rangle$. It is a sequence of rewards, and the learner must find out which actions deserve them.
2. **Exploration.** The learner chooses its own training distribution. The assumption "i.i.d. examples from a fixed $\mathcal D$" under every theorem of P1.12 is gone.
3. **Partially observable states.** The agent often sees only a part of the state. A camera does not see behind.
4. **Life-long learning.** A robot learns many tasks in the same house with the same sensors. What it learned for one should help in the next (compare transfer learning, P8.9).

#### 3.2 The Markov decision process

> [!MATH]
> A **Markov decision process** (MDP) has a set of states $S$, a set of actions $A$, a reward and a transition rule. In a *deterministic* world,
>
> $$ r_t=r(s_t,a_t),\qquad s_{t+1}=\delta(s_t,a_t). $$
>
> In a *nondeterministic* world both are random, with distributions $P(s'\mid s,a)$ and $P(r\mid s,a)$.
>
> The word **Markov** means: reward and next state depend only on the *current* state and action, not on how we got there.

The Markov property is not a law of nature. It is a demand on *your definition of state*. A photograph of a flying ball is not a Markov state, because the photograph does not show the velocity. Two photographs in a row are nearly one. When somebody tells you "my problem is not Markov", the answer is often: put more into the state.

#### 3.3 The same thing as a diagram: from influence diagrams to MDPs

In P6.1 we met **influence diagrams**: chance nodes are ovals, decision nodes are rectangles, utility nodes are diamonds. The oil wildcatter had to decide whether to buy a seismic test, and then whether to drill. Murphy (§10.6) shows the step from there to here, and it is short: *repeat the diagram over time*.

```mermaid
flowchart LR
    S1(("s₁")) --> S2(("s₂")) --> S3(("s₃"))
    A1["a₁"] --> S2
    A2["a₂"] --> S3
    S1 -.->|"seen before deciding"| A1
    S2 -.-> A2
    S1 --> R1{"r₁"}
    A1 --> R1
    S2 --> R2{"r₂"}
    A2 --> R2

    classDef chance fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef act fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef util fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class S1,S2,S3 chance
    class A1,A2 act
    class R1,R2 util
```

Take away the green and orange nodes and you have a Markov chain. Add noisy observations of the states and take away the actions, and you have the hidden Markov model of P6.4. Keep everything, *with* noisy observations, and you have a **partially observable MDP** (POMDP): an HMM in which somebody acts. In a POMDP the agent cannot know $s_t$. It carries the filtered distribution $p(s_t\mid\text{observations})$, its **belief state**, and treats this distribution itself as the state. That new state is Markov again, but it is continuous, and exact solutions become very hard.

And the method of solution? In P6.1 we solved the wildcatter backwards: first the best drilling decision for each test result, then the decision to test, because its value depends on what you will do afterwards. *Decide the last thing first.* The Bellman equation below is exactly this, for diagrams that never end.

#### 3.4 What does "good over time" mean?

A **policy** $\pi:S\to A$ says what to do in each state. Follow it from $s_t$ and you collect rewards $r_t,r_{t+1},\dots$ We need one number for this stream.

> [!MATH]
> The **discounted cumulative reward** of $\pi$ from $s_t$ is
>
> $$ V^\pi(s_t)=r_t+\gamma r_{t+1}+\gamma^2r_{t+2}+\cdots=\sum_{i=0}^{\infty}\gamma^i\,r_{t+i},\qquad 0\le\gamma<1 . $$
>
> The **optimal policy** is $\pi^*=\arg\max_\pi V^\pi(s)$ for all $s$, and we write $V^*$ for $V^{\pi^*}$.

Why discount? There are three reasons, and it is good to keep them apart.

- *Mathematics.* If $|r|\le r_{\max}$, then $|V^\pi|\le r_{\max}\sum\gamma^i=r_{\max}/(1-\gamma)$. The sum is finite even when life is infinite.
- *Economics.* A reward today is worth more than the same reward tomorrow.
- *Risk.* Suppose that at each step the episode survives with probability $\gamma$. Then the reward $i$ steps ahead arrives with probability $\gamma^i$, and the discounted sum is just the *expected* undiscounted sum. Discounting is the arithmetic of mortality.

The number $1/(1-\gamma)$ is the **horizon**, the distance at which the future stops to matter: 10 steps for $\gamma=0.9$, 100 steps for $\gamma=0.99$. Mitchell names two other criteria. *Finite horizon*, $\sum_{i=0}^{h}r_{t+i}$, is natural when the game has a fixed length, but then the best action depends on the time left (your last evening in the city). *Average reward*, $\lim_{h\to\infty}\frac1h\sum_{i=0}^h r_{t+i}$, suits a machine that runs forever. We use the discounted one.

#### 3.5 The Bellman equations

Take the first reward out of the sum:

$$
V^\pi(s_t)=r_t+\gamma\underbrace{\left(r_{t+1}+\gamma r_{t+2}+\cdots\right)}_{V^\pi(s_{t+1})} .
$$

That is all. The value of a street corner is the reward of the next step plus the discounted value of the next corner. For a noisy world, take the expectation:

$$
V^\pi(s)=\mathbb E\!\left[r(s,\pi(s))\right]+\gamma\sum_{s'}P(s'\mid s,\pi(s))\,V^\pi(s') .
$$

For a fixed policy this is a **linear system**. Collect the values in a vector $\mathbf v$, the rewards in $\mathbf r_\pi$, the transitions in a matrix $\mathbf P_\pi$ (row $s$, column $s'$). Then $\mathbf v=\mathbf r_\pi+\gamma\mathbf P_\pi\mathbf v$, so

$$
\mathbf v=(\mathbf I-\gamma\mathbf P_\pi)^{-1}\mathbf r_\pi=\left(\mathbf I+\gamma\mathbf P_\pi+\gamma^2\mathbf P_\pi^2+\cdots\right)\mathbf r_\pi .
$$

The inverse exists: the rows of $\mathbf P_\pi$ sum to 1, so all its eigenvalues have $|\mu|\le1$, and $1-\gamma\mu$ is never zero. The series on the right says the same as the definition: rewards now, plus rewards after one step, plus rewards after two.

For the *best* policy we replace "what $\pi$ does" by "the best thing to do":

> [!MATH]
> **Bellman's optimality equation.**
>
> $$ V^*(s)=\max_a\left[\,\mathbb E[r(s,a)]+\gamma\sum_{s'}P(s'\mid s,a)\,V^*(s')\right]. $$
>
> In a deterministic world this is $V^*(s)=\max_a\left[r(s,a)+\gamma V^*(\delta(s,a))\right]$, and
>
> $$ \pi^*(s)=\arg\max_a\left[r(s,a)+\gamma V^*(\delta(s,a))\right]. $$

The $\max$ makes the system nonlinear, so we cannot simply invert a matrix. We iterate. And we can prove that iterating works.

#### 3.6 The one theorem behind everything: Bellman's operator is a contraction

Write the right-hand side as an operator $\mathcal T$ that takes any table $V$ and returns a new one:

$$ (\mathcal TV)(s)=\max_a\left[\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V(s')\right]. $$

Then $V^*$ is a *fixed point*, $\mathcal TV^*=V^*$. We measure the distance of two tables by their worst entry, $\lVert U-V\rVert_\infty=\max_s|U(s)-V(s)|$.

**Lemma (max does not enlarge differences).** For any two functions of $a$,
$$ \left|\max_af(a)-\max_ag(a)\right|\le\max_a|f(a)-g(a)| . $$

*Proof.* Let $a_1$ maximize $f$. Then $\max f-\max g\le f(a_1)-g(a_1)\le\max_a|f(a)-g(a)|$, because $\max g\ge g(a_1)$. Exchange $f$ and $g$ for the other sign. $\square$

**Theorem.** $\lVert\mathcal TU-\mathcal TV\rVert_\infty\le\gamma\lVert U-V\rVert_\infty$.

*Proof.* For any state, by the lemma the rewards cancel:

$$
\begin{aligned}
\left|(\mathcal TU)(s)-(\mathcal TV)(s)\right|&\le\max_a\gamma\left|\sum_{s'}P(s'\mid s,a)\left[U(s')-V(s')\right]\right|\\
&\le\gamma\max_a\sum_{s'}P(s'\mid s,a)\,\lVert U-V\rVert_\infty=\gamma\lVert U-V\rVert_\infty. \quad\square
\end{aligned}
$$

Everything follows from this one line.

- **Uniqueness.** If $U$ and $V$ are both fixed points, then $\lVert U-V\rVert\le\gamma\lVert U-V\rVert$, so the distance is 0.
- **Convergence.** $\lVert\mathcal T^kV_0-V^*\rVert\le\gamma^k\lVert V_0-V^*\rVert$, from *any* start $V_0$.
- **The greedy policy is optimal.** Let $\pi$ choose the maximizing action for $V^*$. Then $V^*$ satisfies the *linear* equation of $\pi$, whose solution is unique, so $V^\pi=V^*$.
- **One policy for all starts.** We never said "best for this start". The arrow in each cell is best, whatever the past was (Mitchell's Exercise 13.4). In our notation, $V^{\pi^*}(s)\ge V^\pi(s)$ for all $s$ and all $\pi$ at once.

This proof will come back in P12.2, almost word for word, for a learner that does not know $P$.

#### 3.7 Value iteration

Start with any table, for example zeros, and apply $\mathcal T$ again and again:

$$ V_{k+1}(s)\leftarrow\max_a\left[\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V_k(s')\right]. $$

When may we stop? We do not know $V^*$, but we see how much the table still moves. By the triangle inequality and the contraction,

$$
\lVert V_{k+1}-V^*\rVert\le\lVert\mathcal TV_k-\mathcal TV_{k+1}\rVert+\lVert\mathcal TV_{k+1}-V^*\rVert\le\gamma\lVert V_k-V_{k+1}\rVert+\gamma\lVert V_{k+1}-V^*\rVert ,
$$

and therefore

$$ \lVert V_{k+1}-V^*\rVert_\infty\le\frac{\gamma}{1-\gamma}\,\lVert V_{k+1}-V_k\rVert_\infty . $$

Remember the factor $\gamma/(1-\gamma)$. With $\gamma=0.99$, a table that moves by only $0.01$ per sweep can still be $0.99$ away from the truth.

> [!TEACHER NOTE]
> You have met this algorithm at least three times. With rewards equal to minus the road length and $\gamma=1$ it is the **Bellman–Ford** shortest-path algorithm (same Bellman). With log-probabilities as rewards it is **Viterbi** (P6.4). And like backprop (P7.4), it fills a table backwards from the end, so that shared sub-problems are solved only once. Problem 5 of the exam makes this precise.

#### 3.8 Policy iteration

Values are only a tool; we want the policy. Often the policy is already perfect long before the values are. So iterate over policies:

1. **Evaluate**: solve $\mathbf v=(\mathbf I-\gamma\mathbf P_\pi)^{-1}\mathbf r_\pi$.
2. **Improve**: $\pi'(s)=\arg\max_a\left[\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^\pi(s')\right]$, and keep the old action when it is one of the best.
3. Stop when nothing changes.

**Why does each round help?** By construction $V^\pi(s)\le\bar r(s,\pi'(s))+\gamma\sum_{s'}P(s'\mid s,\pi'(s))V^\pi(s')$: using $\pi'$ for *one* step and $\pi$ afterwards is at least as good. Now replace the $V^\pi(s')$ on the right by the same inequality, and again, and again. After $k$ replacements we follow $\pi'$ for $k$ steps; the remainder is multiplied by $\gamma^k$ and disappears. So $V^\pi\le V^{\pi'}$ in every state. If nothing changes, $V^\pi$ satisfies the optimality equation, so it *is* $V^*$. There are only $|A|^{|S|}$ policies and we never return to a worse one, so the algorithm stops after finitely many rounds. In practice it is a handful.

| | Value iteration | Policy iteration |
|---|---|---|
| One round | a cheap sweep, $O(\lvert S\rvert^2\lvert A\rvert)$ | a linear system, $O(\lvert S\rvert^3)$, plus a sweep |
| Number of rounds | many when $\gamma$ is near 1 | very few |
| Stops | approximately, with the bound above | exactly |

### Step 4 — Algorithmic recipe

> [!KEY]
> **Planning when the world is known.**
>
> 1. Define the state so that the Markov property is (nearly) true.
> 2. Define rewards that say *what* you want, never *how* to do it.
> 3. Choose $\gamma$ from the horizon: $1/(1-\gamma)\approx$ the number of steps that should matter.
> 4. Terminal states have value 0. The reward belongs to the step that *enters* them.
> 5. Few states or $\gamma$ near 1: policy iteration. Many states: value iteration, stop with $\frac{\gamma}{1-\gamma}\lVert\Delta V\rVert_\infty$.
> 6. Act greedily with respect to the result.

Here is the world of the figure, solved in both ways.

```python
# Block 1 — The gridworld of the figure: value iteration and policy iteration
import numpy as np
MOVES = {"^": (-1, 0), "v": (1, 0), "<": (0, -1), ">": (0, 1)}
GOAL, TRAP, WALL, G = (0, 3), (1, 3), (1, 1), 0.9
S = [(r, c) for r in range(4) for c in range(4) if (r, c) not in (GOAL, TRAP, WALL)]

def step(s, a):                                      # the model: delta(s,a) and r(s,a)
    n = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
    if not (0 <= n[0] < 4 and 0 <= n[1] < 4) or n == WALL: n = s
    return n, 10. if n == GOAL else -10. if n == TRAP else -0.2

def backup(V, s, a):
    n, r = step(s, a)
    return r + G * V.get(n, 0.)                      # terminal states have value 0

V, errs = {s: 0. for s in S}, []
for sweep in range(100):                             # value iteration, synchronous
    new = {s: max(backup(V, s, a) for a in MOVES) for s in S}
    errs.append(max(abs(new[s] - V[s]) for s in S)); V = new
    if errs[-1] < 1e-12: break
print("value iteration stops after", sweep + 1, "sweeps")
show = lambda f: print("\n".join("  ".join(f(r, c) for c in range(4)) for r in range(4)))
show(lambda r, c: f"{V[r, c]:5.2f}" if (r, c) in V else "  ---")

pi, rounds = {s: "^" for s in S}, 0                  # policy iteration from "always up"
while True:
    A, b = np.eye(len(S)), np.zeros(len(S))          # evaluation: solve (I - gamma P) V = r
    for i, s in enumerate(S):
        n, b[i] = step(s, pi[s])
        if n in V: A[i, S.index(n)] -= G
    U = dict(zip(S, np.linalg.solve(A, b))); rounds += 1
    score = lambda s, a: (round(backup(U, s, a), 9), a == pi[s])    # keep pi on ties
    better = {s: max(MOVES, key=lambda a: score(s, a)) for s in S}
    if better == pi: break
    pi = better
print("policy iteration stops after", rounds, "evaluations; same values:",
      all(abs(U[s] - V[s]) < 1e-9 for s in S))
show(lambda r, c: pi.get((r, c), "#"))
```

```text
value iteration stops after 7 sweeps
 7.72   8.80  10.00    ---
 6.75    ---   8.80    ---
 5.87   6.75   7.72   6.75
 5.09   5.87   6.75   5.87
policy iteration stops after 4 evaluations; same values: True
>  >  >  #
^  #  ^  #
>  >  ^  <
>  >  ^  <
```

The table is that of the figure, with one more digit. Six sweeps are enough because the farthest cell is six steps from the goal, and each sweep carries the warmth one step further; the seventh sweep only notices that nothing moves any more. Several cells have two equally good arrows, so do not be surprised if your own program draws another optimal policy.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Mitchell Ch. 13** | the learner's view: the world is unknown from the first page; deterministic first, noise later; $r_t$ belongs to $s_t,a_t$ |
| **Murphy §10.6** | the modeller's view: an MDP is an influence diagram in time; the wildcatter, belief states and POMDPs |
| **Murphy §5.7.3** | the statistician's view: bandits, one state only, and the value of information |
| **Goodfellow §12.5.1.1** | the engineer's view: a recommender that shows only what it already likes never learns what it missed |
| **Bishop, Nielsen, Ng** | do not teach it. Bishop (§1.0) gives it one paragraph, with backgammon as the example |

One conflict needs care. Mitchell writes $r_t$ for the reward of the action at time $t$; our figure and most later texts write $r_{t+1}$, because it *arrives* with the next state. Same number, other label. Count from the action and you will never be wrong.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **Bootstrapping from a terminal state.** If the goal has value 10 *and* entering it pays 10, you count the prize twice.
> - **Rewarding the method.** Give a chess player a reward for capturing pieces, and it will learn to capture pieces and lose. Reward winning.
> - **"Adding a constant to all rewards changes nothing."** True when life never ends: every value grows by $c/(1-\gamma)$. *False* when episodes end. Here a step costs $0.2$, so the agent hurries. If each step *paid* $+2$, then bumping into a wall forever would be worth $2/(1-0.9)=20$, twice the goal, and the agent would refuse to finish.
> - **Small change, wrong conclusion.** Small updates do not mean small error. Multiply by $\gamma/(1-\gamma)$.

**Check yourself.**

> [!CHECKPOINT]
> **(a)** Mitchell's Exercise 13.2 in our words. A $2\times3$ world, goal in the middle of the bottom row, reward 10 for entering it and 0 otherwise, $\gamma=0.8$. Give $V^*$ of the five other cells. **(b)** Why does the matrix $\mathbf I-\gamma\mathbf P_\pi$ always have an inverse for $\gamma<1$? **(c)** In the figure, by how much would the value of the start cell (bottom left) change if the step cost were 0?
>
> *Answers.* **(a)** Bottom left, bottom right and top middle are one step away: 10. The top corners are two steps away: $0.8\cdot10=8$. **(b)** The eigenvalues of a matrix with non-negative rows that sum to 1 satisfy $|\mu|\le1$, so the eigenvalues $1-\gamma\mu$ of our matrix have size at least $1-\gamma>0$. **(c)** The goal is six moves away, so without cost the value is $0.9^5\cdot10=5.90$. The five paid steps cost $0.2(1+0.9+0.9^2+0.9^3+0.9^4)=0.82$. The difference: $5.90-0.82=5.09$ (with rounding), as printed.

---

## P12.2 — Model-Free Q-Learning

### Step 1 — Intuition

In P12.1 the agent had a map. It knew where each action leads and what it pays. A robot in an unknown building has no map. It can only *try*, and look what happens.

Suppose a friendly spirit whispers the perfect values $V^*$ of all rooms to this robot. Does it know now what to do? No! It stands in a corridor with three doors. It would like to take the door that leads to the most valuable room. But it does not know *which door leads to which room*. Values of places are useless if you do not know which action brings you to which place.

The repair is small and brilliant: **do not label the rooms, label the doors.** Write on every door the number "total reward if you go through here and behave perfectly afterwards". Then the robot reads the numbers and takes the largest. No map is needed.

> [!INTUITION]
> $V$ is a price list for *cities*. $Q$ is a price list for *train tickets*. If you do not have the timetable, only the second list helps you at the station.

### Step 2 — Visual mental model

One step of learning touches exactly one number.

```mermaid
flowchart LR
    S["state s"] -->|"choose a door a,<br/>explore a little"| W["the world answers:<br/>reward r, new state s′"]
    W --> M["read the best number<br/>on the doors of s′:<br/>max Q̂(s′,a′)"]
    M --> U["write on the door you used:<br/><b>Q̂(s,a) ← r + γ max Q̂(s′,a′)</b>"]
    U -->|"s ← s′"| S

    classDef core fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef env fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef upd fill:#dcfce7,stroke:#15803d,color:#0f172a
    class S,M core
    class W env
    class U upd
```

At the beginning all numbers are zero and mean nothing. Only the door in front of the goal can learn something true, because its number contains the real reward $r$. In the next visit the door *before* that door reads this number, and so on. Truth enters the world at the rewards and spreads backwards, one door per visit.

### Step 3 — Full development

#### 3.1 Why $V^*$ is not enough, in one line

$$ \pi^*(s)=\arg\max_a\left[r(s,a)+\gamma V^*(\delta(s,a))\right] $$

To use this you must know $r$ and $\delta$ for the actions that you have *not* taken. So give a name to the expression in brackets.

> [!MATH]
> $$ Q(s,a)\equiv r(s,a)+\gamma V^*(\delta(s,a)),\qquad \pi^*(s)=\arg\max_aQ(s,a). $$
>
> Since the best action gives the value of the state, $V^*(s)=\max_{a'}Q(s,a')$. Put this into the definition and $V^*$ disappears:
>
> $$ Q(s,a)=r(s,a)+\gamma\max_{a'}Q(\delta(s,a),a'). $$

The last line is a recursive definition of $Q$ in terms of $Q$. Look closely at what stands there. $r(s,a)$ is the reward you *observe* when you do $a$ in $s$. $\delta(s,a)$ is the state where you *find yourself* afterwards. So the right-hand side can be computed by an agent that knows neither function. It only has to *do* $a$ once. The world computes $r$ and $\delta$ for us, free of charge.

#### 3.2 The algorithm

> [!KEY]
> **Q-learning, deterministic world** (Mitchell, Table 13.1)
>
> 1. For all $s,a$: set $\hat Q(s,a)\leftarrow0$. Observe the current state $s$.
> 2. Repeat forever:
>    - select an action $a$ and execute it;
>    - receive the reward $r$, observe the new state $s'$;
>    - update $\hat Q(s,a)\leftarrow r+\gamma\max_{a'}\hat Q(s',a')$;
>    - $s\leftarrow s'$.
>
> When $s'$ is absorbing (the end of an episode), $\max_{a'}\hat Q(s',a')=0$. Then start again somewhere.

**One update by hand.** Mitchell's world has two rows and three columns. The goal is top right, entering it pays 100, everything else pays 0, and $\gamma=0.9$. The robot stands in the top left cell $s_1$. At this moment $\hat Q(s_1,\text{right})=72.9$. It moves right and arrives in $s_2$, whose three doors carry the numbers $66$ (left), $81$ (down) and $100$ (right). Then

$$ \hat Q(s_1,\text{right})\leftarrow r+\gamma\max\{66,81,100\}=0+0.9\cdot100=90 . $$

The old value $72.9$ does not appear in the calculation. In a deterministic world one look is worth as much as a thousand, so we simply overwrite. This will change in P12.3.

#### 3.3 Two pleasant properties

**Claim.** If all rewards satisfy $r\ge0$ and all $\hat Q$ start at 0, then at all times $n$

$$ \hat Q_{n+1}(s,a)\ge\hat Q_n(s,a)\quad\text{and}\quad0\le\hat Q_n(s,a)\le Q(s,a). $$

*Proof by induction.* Second statement: it holds for $\hat Q_0=0$, because $Q\ge0$. If it holds at time $n$, the updated entry becomes $r+\gamma\max_{a'}\hat Q_n(s',a')$, which lies between $0$ and $r+\gamma\max_{a'}Q(s',a')=Q(s,a)$. First statement: consider the update of an entry. If it is its first update, its old value was $0\le$ the new one. If not, its old value was $r+\gamma\max_{a'}\hat Q_m(s',a')$ at an earlier time $m$. By the induction hypothesis all entries only grew since then, so the maximum is not smaller now. $\square$

So the numbers climb from below towards the truth, like water in connected vessels. If you ever see an entry *fall* in such a world, you have a bug.

#### 3.4 The full convergence proof (Mitchell, Theorem 13.1)

> [!KEY]
> **Theorem.** Consider a deterministic MDP with bounded rewards, $|r(s,a)|\le c$, and $0\le\gamma<1$. Initialize $\hat Q$ with any finite values and use the update above. If every pair $(s,a)$ is visited infinitely often, then $\hat Q_n(s,a)\to Q(s,a)$ for all $s,a$.
>
> More precisely: divide time into **intervals** such that in each interval every pair is visited at least once. After $k$ intervals the largest error is at most $\gamma^k\Delta_0$.

*Proof.* Let $\Delta_n=\max_{s,a}|\hat Q_n(s,a)-Q(s,a)|$ be the largest error in the table at time $n$. It is finite at the start, since $|Q|\le c/(1-\gamma)$.

**Step 1: what one update does.** Suppose $(s,a)$ is updated at time $n$, with next state $s'=\delta(s,a)$. The reward is the same in the update rule and in the definition of $Q$, so it cancels:

$$
\begin{aligned}
|\hat Q_{n+1}(s,a)-Q(s,a)|
&=\left|\left(r+\gamma\max_{a'}\hat Q_n(s',a')\right)-\left(r+\gamma\max_{a'}Q(s',a')\right)\right|\\
&=\gamma\left|\max_{a'}\hat Q_n(s',a')-\max_{a'}Q(s',a')\right|\\
&\le\gamma\max_{a'}\left|\hat Q_n(s',a')-Q(s',a')\right|\qquad\text{(the lemma of P12.1)}\\
&\le\gamma\max_{s'',a'}\left|\hat Q_n(s'',a')-Q(s'',a')\right|=\gamma\Delta_n .
\end{aligned}
$$

In words: *the updated entry is better than the **worst** entry of the old table by a factor $\gamma$.* Not better than itself! A good entry may become worse for a while, when it reads from a bad one. But it can never become worse than $\gamma\Delta_n$.

**Step 2: nothing gets worse in the meantime.** Entries that are not updated do not change, and their error is at most $\Delta_n$. The updated one has error at most $\gamma\Delta_n\le\Delta_n$. So $\Delta_{n+1}\le\Delta_n$: the largest error never grows.

**Step 3: one full interval.** Let an interval begin with largest error $\Delta$. By Step 2 the largest error is at most $\Delta$ during the whole interval. Each entry is updated at least once in it. After its first update the error of that entry is at most $\gamma\Delta$ by Step 1, and every later update in this interval leaves it at most $\gamma\Delta$ by the same step. So at the end of the interval *every* entry has an error of at most $\gamma\Delta$.

**Step 4: repeat.** After $k$ intervals the largest error is at most $\gamma^k\Delta_0$. Because each pair is visited infinitely often, there are infinitely many intervals, $k\to\infty$, and $\gamma^k\Delta_0\to0$. $\square$

> [!TEACHER NOTE]
> Mitchell's printed proof jumps from Step 1 to Step 4. Step 2 is the part that students miss: *why* may we use $\Delta$ as a bound for the entries that have not been updated yet? Because the maximum error cannot grow. Without this sentence the proof has a hole.
>
> See also what the theorem does **not** say. It says nothing about *how* you choose the actions, as long as you try everything again and again. You can learn the best policy while behaving like a drunkard. This is called **off-policy** learning, and it is the special gift of the $\max$.

Watch it happen, in a random world with 30 states, 4 actions, rewards of both signs and an absurd starting table:

```python
# Block 3 — The convergence theorem, watched at work on random worlds
import numpy as np
rng = np.random.default_rng(1); nS, nA, G = 30, 4, 0.8
nxt = rng.integers(nS, size=(nS, nA)); rew = rng.uniform(-5, 5, (nS, nA))
Q = np.zeros((nS, nA))
for _ in range(400): Q = rew + G * Q[nxt].max(-1)    # the true Q, by dynamic programming

H = rng.normal(0, 50, (nS, nA))                  # arbitrary start, errors of any sign
D0 = abs(H - Q).max()
print("interval   max error   bound gamma^k * Delta_0")
for k in range(1, 31):
    for i in rng.permutation(nS * nA):           # one interval: each pair once, any order
        s, a = divmod(i, nA); H[s, a] = rew[s, a] + G * H[nxt[s, a]].max()
    err = abs(H - Q).max(); assert err <= G**k * D0 + 1e-9
    if k in (1, 2, 5, 10, 20, 30): print(f"{k:5d}   {err:12.5f}   {G**k * D0:12.5f}")
```

```text
interval   max error   bound gamma^k * Delta_0
    1      110.35257      120.48992
    2       88.28206       96.39194
    5       45.20041       49.35267
   10       14.81127       16.17188
   20        1.59035        1.73644
   30        0.17076        0.18645
```

The error stays just under its bound. The theorem is not a loose guarantee; it nearly describes what happens.

#### 3.5 In which order should we update?

The theorem allows any order. Your patience does not. Take a corridor with $n$ cells, a reward only at the end, and an agent that always walks forward. After the first episode only the *last* door has a true number. All others read zeros and wrote zeros. The second episode corrects the last but one. So one needs $n$ episodes for $n$ doors.

Now store the episode and update it **backwards**, from the end to the beginning. The last door gets its value, the one before reads it at once, and so on. One episode is enough. The cost is the memory for one episode.

There are three more ideas in the same spirit, and all of them are still in use:

- **Replay.** Store old transitions $\langle s,a,r,s'\rangle$ and update with them again. They stay true, and the neighbours may have learned something in the meantime. If acting is expensive and computing is cheap (a robot!), this is a gift.
- **Dyna.** Learn a model of the world from the same transitions, and do extra updates *inside* the model. One real step, a hundred imagined ones.
- **Prioritized sweeping.** When the value of a state has just changed a lot, update its predecessors next. They have the most to learn.

```python
# Block 2 — Q-learning in Mitchell's six-state world, forwards and backwards
import numpy as np
# states 0 1 2 / 3 4 5 (row by row); state 2 is the absorbing goal
NEXT = {0: {"R": 1, "D": 3}, 1: {"L": 0, "R": 2, "D": 4}, 3: {"U": 0, "R": 4},
        4: {"L": 3, "U": 1, "R": 5}, 5: {"L": 4, "U": 2}}
G = 0.9
def target(Q, s, a):
    n = NEXT[s][a]
    return (100. if n == 2 else 0.) + G * max(Q.get(n, {0: 0.}).values())
zeros = lambda: {s: {a: 0. for a in NEXT[s]} for s in NEXT}

star = zeros()
for _ in range(200): star = {s: {a: target(star, s, a) for a in NEXT[s]} for s in NEXT}
for s in star: print("state", s, {a: round(q, 1) for a, q in star[s].items()})

def run(order, rng):                                 # episodes until the table is exact
    Q = zeros(); episodes = updates = 0
    while max(abs(Q[s][a] - star[s][a]) for s in Q for a in Q[s]) > 1e-9:
        s, trace = rng.choice(list(NEXT)), []
        while s != 2:
            a = rng.choice(list(NEXT[s])); trace.append((s, a)); s = NEXT[s][a]
        for s_, a_ in (trace if order == "forward" else trace[::-1]):
            old = Q[s_][a_]; Q[s_][a_] = target(Q, s_, a_)
            assert old <= Q[s_][a_] <= star[s_][a_] + 1e-9   # grows, never overshoots
        episodes += 1; updates += len(trace)
    return episodes, updates
for order in ("forward", "backward"):
    m = np.mean([run(order, np.random.default_rng(i)) for i in range(400)], axis=0)
    print(f"{order:8s}: exact after {m[0]:.1f} episodes, {m[1]:.0f} updates on average")
```

```text
state 0 {'R': 90.0, 'D': 72.9}
state 1 {'L': 81.0, 'R': 100.0, 'D': 81.0}
state 3 {'U': 81.0, 'R': 81.0}
state 4 {'L': 72.9, 'U': 90.0, 'R': 90.0}
state 5 {'L': 81.0, 'U': 100.0}
forward : exact after 8.3 episodes, 66 updates on average
backward: exact after 6.3 episodes, 50 updates on average
```

The table is that of Mitchell's Figure 13.2. Every single update passed the `assert`, so the numbers never fell and never overshot, as we proved. Even in this toy world backwards updating saves a quarter of the work. In a long corridor it saves nearly all of it.

#### 3.6 How should we choose actions?

If the agent always takes the action with the largest $\hat Q$, it commits itself to whatever looked good first. The other doors are never opened again, and the condition "visited infinitely often" is violated. Here are the usual cures.

> [!MATH]
> **Softmax (Boltzmann) exploration.** Mitchell writes, for a constant $k>0$,
>
> $$ P(a_i\mid s)=\frac{k^{\hat Q(s,a_i)}}{\sum_jk^{\hat Q(s,a_j)}} . $$
>
> With $k=e^{1/T}$ this is the softmax of $\hat Q/T$ that you know from P2.6, and $T$ is a temperature as in simulated annealing (P6.10).
>
> **ε-greedy.** With probability $1-\varepsilon$ take the best action, with probability $\varepsilon$ a uniformly random one.
>
> **Optimistic start.** Initialize $\hat Q$ *above* every possible value. Then everything that has not been tried looks wonderful, and the greedy agent explores out of disappointment.

A detail in the book needs a correction. For Mitchell's formula "higher $\hat Q$, higher probability" is true only for $k>1$. For $k=1$ the choice is uniform, and for $0<k<1$ the agent *prefers bad actions*. In the temperature form this mistake cannot happen, because $T>0$ gives $k>1$.

Which cure is best? The following corridor has a trap for the impatient. In each of five cells the agent can *take* a coin worth 1, which ends the episode, or *go* on. Behind the last cell there are 10 coins.

```python
# Block 4 — Exploration: five strategies on a corridor with a decoy
import math, random
# corridor 0..4. "take": reward 1 now, episode ends. "go": walk on; the far end pays 10.
G, L = 0.95, 5
def learn(policy, seed, start=0., episodes=300):
    rng = random.Random(seed); Q = [[start, start] for _ in range(L)]; total = 0.
    for ep in range(episodes):
        s, d = 0, 1.
        while s is not None:
            a = policy(Q[s], ep, rng)                            # 0 = take, 1 = go
            r, n = (1., None) if a == 0 else (10., None) if s == L - 1 else (0., s + 1)
            Q[s][a] = r + (G * max(Q[n]) if n is not None else 0.)
            total += d * r; d *= G; s = n
    return total / episodes, Q[0][1] > Q[0][0]
def greedy(q, ep, rng): return rng.randrange(2) if q[0] == q[1] else int(q[1] > q[0])
def eps(q, ep, rng): return rng.randrange(2) if rng.random() < .1 else greedy(q, ep, rng)
def soft(q, ep, rng):
    T = max(.05, 2 * .98**ep)                                    # temperature, cooling
    return int(rng.random() < 1 / (1 + math.exp(max(-500, min(500, (q[0] - q[1]) / T)))))
print("value of the optimal policy:", round(10 * G**4, 2), "  value of the coin: 1")
for name, p, q0 in [("greedy", greedy, 0), ("epsilon-greedy, 0.1", eps, 0),
                    ("softmax, cooling", soft, 0),
                    ("greedy, optimistic start", greedy, 20)]:
    out = [learn(p, i, q0) for i in range(500)]
    print(f"{name:25s} mean return {sum(o[0] for o in out) / 500:5.2f}"
          f"   ends up preferring 'go' in {sum(o[1] for o in out) / 5:3.0f}% of runs")
```

```text
value of the optimal policy: 8.15   value of the coin: 1
greedy                    mean return  0.99   ends up preferring 'go' in  17% of runs
epsilon-greedy, 0.1       mean return  1.02   ends up preferring 'go' in   1% of runs
softmax, cooling          mean return  3.80   ends up preferring 'go' in  48% of runs
greedy, optimistic start  mean return  8.02   ends up preferring 'go' in 100% of runs
```

Look at ε-greedy: **1%**. It is worse than doing nothing clever! To see the ten coins, the agent must go forward five times *in a row*, against its own preference. After it has learned that "take" gives 1, each forward step needs a lucky coin toss with probability $0.05$, and five of them have probability $3\cdot10^{-7}$. Small independent mistakes do not make an expedition. The hot softmax wanders far in its early episodes, but it cools before all runs have learned the way back. The optimistic agent, which uses *no random numbers at all* except for ties, finds the far reward in every run: it is curious about everything it has not yet tried, and its curiosity travels backwards through $\max\hat Q$ like any other value.

> [!KEY]
> Exploration is not noise. Good exploration is **directed** towards what you do not know yet. This will be the idea of UCB and Thompson sampling in P12.4.

### Step 4 — Algorithmic recipe

> [!KEY]
> **Q-learning, practical form.**
>
> 1. Deterministic world: $\hat Q(s,a)\leftarrow r+\gamma\max_{a'}\hat Q(s',a')$. Noisy world: see P12.3.
> 2. For terminal $s'$ use the target $r$ alone.
> 3. Start optimistic if you know an upper bound; $r_{\max}/(1-\gamma)$ always is one.
> 4. Update each episode backwards, and replay old transitions while the robot is waiting.
> 5. Explore while learning. **Evaluate** with the greedy policy, without exploration.
> 6. Test with a world small enough for value iteration. Both must agree to many digits.

### Step 5 — Cross-book synthesis

| Idea | Where you met it before |
|---|---|
| $\hat Q\leftarrow r+\gamma\max\hat Q$: learn a guess from a guess | the critic of the checkers program, $V_{train}(b)\leftarrow\hat V(\mathrm{Successor}(b))$ (P1.1), and EM, where the E step also uses the current model as a teacher (P5.3) |
| Contraction to a fixed point | IRLS and Newton have fixed points too, but no global contraction (P2.7) |
| Softmax over actions | the output layer of a classifier (P2.6), the temperature of annealing (P6.10) |
| Exploration | choosing the next experiment: version spaces query where hypotheses disagree (P1.2); a Gaussian process queries where the variance is large (P3.7) |
| Off-policy learning | importance sampling: learn about one distribution from samples of another (P6.9) |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **Reading $\max$ over the actions you *took*.** The $\max$ is over all actions possible in $s'$, also those you will not choose next.
> - **"The error of each entry shrinks at every update."** No. Only the *maximum* over the table is controlled.
> - **"Q-learning needs a model to compute $\max_{a'}\hat Q(s',a')$."** No. It needs its own table and the observed $s'$.
> - **Exploring during the exam.** With $\varepsilon=0.1$ your score contains 10% nonsense. Switch it off when you measure.

**Check yourself.**

> [!CHECKPOINT]
> **(a)** $\gamma=0.8$ and the starting error is $\Delta_0=50$. After how many intervals is the largest error surely below $0.1$? **(b)** In a deterministic world, an entry was correct yesterday and is wrong today. Is this a bug? **(c)** A colleague initializes $\hat Q$ with $-100$ in a world with rewards in $[0,1]$ and explores greedily. What will happen?
>
> *Answers.* **(a)** $0.8^k\cdot50<0.1$ gives $k>\ln500/\ln1.25=27.85$, so $k=28$. **(b)** Not necessarily: it may have read from a neighbour that is still wrong. Only the *largest* error must not grow. (With $r\ge0$ and a start at zero it *would* be a bug, because there the values are monotone and never pass the truth.) **(c)** Pessimism. The first action tried gives something better than $-100$ and looks like a miracle; the others are never tried. The table is stuck with the first thing that worked.

---

## P12.3 — Nondeterministic Worlds & Temporal Difference Learning

### Step 1 — Intuition

You try a new way to work and need 40 minutes. The old way takes 30. Do you write "bad" on the new way and never use it again? Of course not. Perhaps there was an accident today. In a noisy world, *one experience is a sample, not the truth*. The rule of P12.2 overwrites the old number with the new one. In a noisy world this means that you believe the last day and forget all the years before.

The cure is what every sensible person does: move your opinion *a little* towards the new experience, and move it less, the more experience you have.

The second idea of this module is about *when* to learn. You leave home and expect to arrive in 30 minutes. After five minutes you stand in a traffic jam. Must you wait until you arrive in order to learn that your first guess was too optimistic? No! You know it *now*, because your **new guess is better informed than your old guess**. Learning from the difference between two successive guesses is called **temporal difference learning**.

> [!INTUITION]
> *Monte Carlo* learning waits for the end of the story and then corrects all its predictions. *Temporal difference* learning corrects each prediction with the next one. Mitchell would say: the learner trains its earlier opinions with its later opinions.

### Step 2 — Visual mental model

For the state you just left, how much real experience do you want to use before you trust your own guess?

```mermaid
flowchart LR
    A["<b>one step</b><br/>r + γV̂(s₁)<br/><i>TD(0)</i>"] --- B["<b>two steps</b><br/>r + γr₁ + γ²V̂(s₂)"] --- C["<b>three steps</b><br/>r + γr₁ + γ²r₂ + γ³V̂(s₃)"] --- D["<b>until the end</b><br/>all real rewards,<br/>no guess at all<br/><i>Monte Carlo</i>"]
    A -.->|"weight 1−λ"| L["<b>TD(λ)</b><br/>the weighted average<br/>of all of them"]
    B -.->|"(1−λ)λ"| L
    C -.->|"(1−λ)λ²"| L
    D -.->|"the rest"| L

    classDef g fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef c fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef o fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class A,B,C c
    class D o
    class L g
```

On the left there is little noise (one random step), but much prejudice (your guess). On the right there is no prejudice, but the noise of the whole random journey. That is the bias–variance trade-off of P1.3 again, and $\lambda$ is its knob.

### Step 3 — Full development

#### 3.1 The definitions, with expectations

Now $r$ and $s'$ are random, with distributions that depend only on $s$ and $a$. All definitions keep their form, but with averages:

> [!MATH]
> $$ V^\pi(s_t)=\mathbb E\left[\sum_{i=0}^\infty\gamma^ir_{t+i}\right],\qquad Q(s,a)=\mathbb E[r(s,a)]+\gamma\sum_{s'}P(s'\mid s,a)\,V^*(s'), $$
>
> and with $V^*(s')=\max_{a'}Q(s',a')$,
>
> $$ Q(s,a)=\mathbb E[r(s,a)]+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q(s',a'). $$

The old rule $\hat Q(s,a)\leftarrow r+\gamma\max\hat Q(s',a')$ cannot converge here. Even if you start with the *perfect* table, the next random $r$ or $s'$ throws the entry away from its mean. It is a sample of the right-hand side, not the right-hand side.

#### 3.2 The decaying average

> [!KEY]
> **Q-learning in a nondeterministic world** (Mitchell, Eqs. 13.10 and 13.11)
>
> $$ \hat Q_n(s,a)\leftarrow(1-\alpha_n)\,\hat Q_{n-1}(s,a)+\alpha_n\left[r+\gamma\max_{a'}\hat Q_{n-1}(s',a')\right],\qquad\alpha_n=\frac1{1+visits_n(s,a)}, $$
>
> where $visits_n(s,a)$ counts the visits of this pair, including the present one.

With $\alpha_n=1$ we recover the deterministic rule. Rearranged it is the most famous shape in this whole guide,

$$ \hat Q\leftarrow\hat Q+\alpha\,(\text{target}-\hat Q), $$

the shape of the delta rule, of LMS, of SGD, of the running mean in batch norm.

**What does $1/(1+visits)$ average?** Suppose for a moment that the targets $y_1,y_2,\dots$ do not depend on $\hat Q$. Claim: after $n$ visits, $\hat Q_n=\frac1{n+1}\left(\hat Q_0+y_1+\dots+y_n\right)$. It is true for $n=0$, and

$$ \hat Q_n=\frac n{n+1}\cdot\frac{\hat Q_0+\sum_{i<n}y_i}{n}+\frac1{n+1}y_n=\frac{\hat Q_0+\sum_{i\le n}y_i}{n+1}. $$

So it is the plain average of all targets *and the initial value*, which counts as one invented observation. A Bayesian smiles: this is the posterior mean with a prior of strength one (P1.7).

> [!MATH]
> **Theorem 13.2 (Watkins and Dayan).** Let rewards be bounded, $0\le\gamma<1$, and let $n(i,s,a)$ be the time of the $i$-th visit of $(s,a)$. If every pair is visited infinitely often and
>
> $$ \sum_{i=1}^\infty\alpha_{n(i,s,a)}=\infty,\qquad\sum_{i=1}^\infty\left[\alpha_{n(i,s,a)}\right]^2<\infty , $$
>
> then $\hat Q_n(s,a)\to Q(s,a)$ with probability 1.

These are the Robbins–Monro conditions of P2.9. The first says: *you can walk arbitrarily far*, so a bad start is forgiven. The second says: *the noise dies out*. The proof joins the two halves that you know: the contraction of P12.2 pulls the mean of the table to the truth, and the decaying average kills the variance.

#### 3.3 A surprise: the textbook rate is slow

The theorem allows $\alpha_n=1/(1+n)$. Is it a *good* choice? The target contains $\hat Q$ itself, so it moves while we average. Take the simplest world: one state, one action, true value $Q$, no noise. With the error $e_n=\hat Q_n-Q$ the target has the error $\gamma e_{n-1}$, and

$$ e_n=(1-\alpha_n)e_{n-1}+\alpha_n\gamma e_{n-1}=\left(1-\frac{1-\gamma}{1+n}\right)e_{n-1}\quad\Longrightarrow\quad e_n\approx C\,n^{-(1-\gamma)} . $$

(Take logarithms: $\sum_i\ln\left(1-\frac{1-\gamma}{i}\right)\approx-(1-\gamma)\ln n$.) With $\gamma=0.8$, *ten times more experience* shrinks the error only by the factor $10^{-0.2}=0.63$. With $\gamma=0.99$ the factor is $0.98$. You would wait until the end of the universe. The average is too loyal to the old targets, which were computed when the table was still nonsense.

A slower decay, $\alpha_n=(1+n)^{-0.7}$, still satisfies both conditions, and forgets faster:

```python
# Block 5 — A noisy world: the deterministic rule never settles, the averaging rule does
import numpy as np
P = np.array([[[.8, .2, 0], [.1, .1, .8]],           # P[s, a, s']
              [[.5, .5, 0], [0, .3, .7]],
              [[.9, 0, .1], [.2, .6, .2]]])
R, G = np.array([[1., 0.], [2., -1.], [0., 5.]]), 0.8    # mean rewards; noise comes below
Q = np.zeros((3, 2))
for _ in range(1000): Q = R + G * P @ Q.max(1)
print("true Q:", Q.round(2).tolist())

RUNS, STEPS, marks = 20, 100000, (100, 1000, 10000, 100000)
rules = {"alpha = 1 (deterministic)": lambda n: 1 + 0 * n,
         "alpha = 0.1": lambda n: .1 + 0 * n,
         "1/(1+visits), Mitchell": lambda n: 1 / (1 + n),
         "1/(1+visits)^0.7": lambda n: (1 + n)**-.7}
rng = np.random.default_rng(0); I, J = np.arange(RUNS), np.arange(len(rules))[:, None]
H, visits = np.zeros((len(rules), RUNS, 3, 2)), np.zeros((RUNS, 3, 2))
s = np.zeros(RUNS, int)
cum, err = P.cumsum(-1), []
for t in range(1, STEPS + 1):                        # every rule sees the same 20 streams
    a = rng.integers(2, size=RUNS)
    n = (rng.random(RUNS)[:, None] > cum[s, a]).sum(1).clip(max=2)
    r = R[s, a] + rng.normal(0, 2, RUNS); visits[I, s, a] += 1; k = visits[I, s, a]
    al = np.array([f(k) for f in rules.values()])
    H[J, I, s, a] += al * (r + G * H[J, I, n].max(-1) - H[J, I, s, a]); s = n
    if t in marks: err.append(abs(H - Q).max((2, 3)).mean(1))
print(f"{'learning rate':27s}largest error after 1e2, 1e3, 1e4, 1e5 steps")
for name, e in zip(rules, np.array(err).T):
    print(f"{name:27s}", "  ".join(f"{x:6.3f}" for x in e))
```

```text
true Q: [[9.43, 10.57], [10.38, 9.27], [8.72, 13.9]]
learning rate              largest error after 1e2, 1e3, 1e4, 1e5 steps
alpha = 1 (deterministic)    4.393   5.746   6.363   6.378
alpha = 0.1                  9.041   1.341   1.186   0.981
1/(1+visits), Mitchell       7.495   4.568   2.820   1.755
1/(1+visits)^0.7             5.594   1.348   0.313   0.125
```

Read the rows. The deterministic rule never settles. The constant rate $0.1$ settles in a *cloud* around the truth, and the cloud never shrinks, because $\sum\alpha^2=\infty$. Mitchell's rate converges, but look at the last three numbers: $4.568,\ 2.820,\ 1.755$. The ratios are $0.617$ and $0.622$, and we predicted $0.63$ on paper. The exponent $0.7$ is fourteen times better at the end.

> [!TEACHER NOTE]
> A theorem that says "it converges" does not say "you will live to see it". Both $1/(1+n)$ and $(1+n)^{-0.7}$ satisfy Theorem 13.2. One of them is useless in practice for $\gamma$ near 1. When you read a convergence theorem, always ask the next question: *how fast?*

#### 3.4 TD(0): learning to predict

For a while forget the actions. The policy is fixed, and we want its values. After one step from $s_t$ to $s_{t+1}$ with reward $r_t$ define the

$$ \textbf{TD error}\qquad\delta_t=r_t+\gamma\hat V(s_{t+1})-\hat V(s_t), $$

the difference between what we now believe and what we believed one step ago. Then **TD(0)** is

$$ \hat V(s_t)\leftarrow\hat V(s_t)+\alpha\,\delta_t . $$

If $\hat V=V^\pi$, then $\mathbb E[\delta_t\mid s_t]=0$ by the Bellman equation. *A perfect predictor can still be surprised, but never in a predictable direction.* You know the checkers program of P1.1, which trained $\hat V(b)$ towards $\hat V(\mathrm{Successor}(b))$. That was TD(0) with $\gamma=1$, found by Samuel in the 1950s.

#### 3.5 TD(λ): the whole range between one step and all steps

Mitchell writes the targets for $Q$. The one-step, two-step and $n$-step estimates are

$$
\begin{aligned}
Q^{(1)}(s_t,a_t)&=r_t+\gamma\max_a\hat Q(s_{t+1},a)\\
Q^{(2)}(s_t,a_t)&=r_t+\gamma r_{t+1}+\gamma^2\max_a\hat Q(s_{t+2},a)\\
Q^{(n)}(s_t,a_t)&=r_t+\gamma r_{t+1}+\dots+\gamma^{n-1}r_{t+n-1}+\gamma^n\max_a\hat Q(s_{t+n},a).
\end{aligned}
$$

Which $n$ is best? Sutton's answer: do not choose. Take all of them, with weights that decay by a factor $\lambda$:

> [!MATH]
> $$ Q^\lambda(s_t,a_t)=(1-\lambda)\left[Q^{(1)}(s_t,a_t)+\lambda Q^{(2)}(s_t,a_t)+\lambda^2Q^{(3)}(s_t,a_t)+\cdots\right]. $$
>
> The factor $1-\lambda$ makes the weights sum to 1, because $1+\lambda+\lambda^2+\dots=1/(1-\lambda)$.

**The recursive form.** Every $Q^{(n)}$ begins with $r_t$, and for $n\ge2$ we have $Q^{(n)}(s_t,a_t)=r_t+\gamma Q^{(n-1)}(s_{t+1},a_{t+1})$. Sum with the weights:

$$
\begin{aligned}
Q^\lambda(s_t,a_t)&=r_t+(1-\lambda)\gamma\max_a\hat Q(s_{t+1},a)+(1-\lambda)\sum_{n\ge2}\lambda^{n-1}\gamma\,Q^{(n-1)}(s_{t+1},a_{t+1})\\
&=r_t+\gamma\left[(1-\lambda)\max_a\hat Q(s_{t+1},a)+\lambda\,Q^\lambda(s_{t+1},a_{t+1})\right].
\end{aligned}
$$

Read the bracket: at $s_{t+1}$ you ask two advisers, your own table and the real continuation of the story, and $\lambda$ says how much you trust the story. (The formula printed in Mitchell has $\max_a\hat Q(s_t,a_t)$ in this place. The indices are wrong: it must be $s_{t+1}$, and the maximum must run over $a$.) For $\lambda=0$ we get Q-learning. For $\lambda=1$ only the real rewards remain: Monte Carlo.

One warning belongs here. For $\lambda>0$ the sum contains rewards from actions that you *really took*, also the exploring ones. With the $\max$ of Q-learning inside, this mixes two policies. For the values of a *fixed* policy (as in 3.4) there is no such problem.

#### 3.6 Eligibility traces: how to look forward without a time machine

$Q^\lambda$ and its little sister for $V$,

$$ G_t=r_t+\gamma\left[(1-\lambda)\hat V(s_{t+1})+\lambda G_{t+1}\right], $$

need the *future*. Can we compute the same correction as we go? Subtract $\hat V(s_t)$ and add and subtract $\gamma\hat V(s_{t+1})$:

$$
\begin{aligned}
G_t-\hat V(s_t)&=\underbrace{r_t+\gamma\hat V(s_{t+1})-\hat V(s_t)}_{\delta_t}+\gamma\lambda\left(G_{t+1}-\hat V(s_{t+1})\right)\\
&=\delta_t+\gamma\lambda\,\delta_{t+1}+(\gamma\lambda)^2\delta_{t+2}+\cdots
\end{aligned}
$$

A beautiful result: **the long-term error is a discounted sum of the one-step surprises that follow.** Now turn it around. Instead of letting state $s_t$ wait for all later surprises, let each surprise, when it happens, be sent *back* to all earlier states, with strength $(\gamma\lambda)^{\text{how long ago}}$. Each state carries a small fading memory of how recently it was visited, its **eligibility trace** $e(s)$:

> [!KEY]
> **TD(λ), backward view.** At each step, after seeing $\delta_t$:
>
> $$ e(s)\leftarrow\gamma\lambda\,e(s)\ \text{ for all }s,\qquad e(s_t)\leftarrow e(s_t)+1,\qquad\hat V(s)\leftarrow\hat V(s)+\alpha\,\delta_t\,e(s)\ \text{ for all }s. $$

If the table is held fixed during the episode and changed at its end, both views give *exactly* the same total update: exchange the order of the double sum $\sum_t\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$. If you update at once, they differ a little.

> [!INTUITION]
> Think of footprints in fresh snow while it is snowing. When you suddenly step on something sharp, you look back: the last footprints are clear, the older ones are almost covered. You blame each place according to how clearly you still see it. The snow falls with the rate $\gamma\lambda$.

**The two ends of the scale.** With $\lambda=1$ and $\gamma=1$ the sum of the $\delta$ telescopes:

$$ \sum_{k}\delta_{t+k}=\sum_k\left[r_{t+k}+\hat V(s_{t+k+1})-\hat V(s_{t+k})\right]=\left(\sum_kr_{t+k}\right)-\hat V(s_t), $$

which is the Monte Carlo error: the full real return minus the guess. All the guesses in between have cancelled.

Now an experiment. A drunkard walks on five places, left or right with probability one half. The left end pays 0, the right end pays 1. The true values are $\frac16,\frac26,\dots,\frac56$.

```python
# Block 6 — TD(lambda): forward view = backward view, and the best lambda is in the middle
import numpy as np
N, G = 5, 1.0                              # walk on 0 | 1 2 3 4 5 | 6; right end pays 1
true = np.arange(1, N + 1) / (N + 1)
def episode(rng):
    s, path = 3, [3]
    while 0 < s <= N: s += 1 if rng.random() < .5 else -1; path.append(s)
    return path
val = lambda V, s: V[..., s - 1] if 1 <= s <= N else 0.

def forward(V, path, lam):                           # lambda-return, built by the recursion
    g, d = 0., np.zeros_like(V)
    for s, n in reversed(list(zip(path, path[1:]))):
        g = float(n == N + 1) + G * ((1 - lam) * val(V, n) + lam * g)
        d[..., s - 1] += g - val(V, s)
    return d
def backward(V, path, lam):                # one-step TD errors and eligibility traces
    e, d = np.zeros(N), np.zeros_like(V)
    for s, n in zip(path, path[1:]):
        delta = float(n == N + 1) + G * val(V, n) - val(V, s)
        e *= G * lam; e[s - 1] += 1; d += np.multiply.outer(delta, e)
    return d
rng = np.random.default_rng(0); V = rng.random(N)
paths = [episode(rng) for _ in range(200)]
gap = max(abs(forward(V, p, l) - backward(V, p, l)).max()
          for p in paths for l in (0, .3, .8, 1))
print("the two views agree to 1e-12:", gap < 1e-12)

steps = np.array([.02, .05, .1, .15, .2, .3, .4])
runs = [[episode(rng) for _ in range(10)] for _ in range(300)]
print("lambda   best step   RMS error after 10 episodes (300 runs)")
for lam in (0, .3, .6, .8, .9, 1):
    tot = 0
    for run in runs:
        V = np.full((len(steps), N), .5)             # one row per step size
        for p in run: V += steps[:, None] * backward(V, p, lam)
        tot = tot + np.sqrt(((V - true)**2).mean(1)) / len(runs)
    print(f"{lam:5.1f}   {steps[tot.argmin()]:8.2f}   {tot.min():.3f}")
```

```text
the two views agree to 1e-12: True
lambda   best step   RMS error after 10 episodes (300 runs)
  0.0       0.20   0.091
  0.3       0.20   0.089
  0.6       0.15   0.099
  0.8       0.10   0.120
  0.9       0.10   0.138
  1.0       0.05   0.180
```

The two views agree to the last digit. Pure Monte Carlo ($\lambda=1$) is worst: it uses the noise of the whole walk. In this small world a little lookahead ($\lambda=0.3$) is best, and only slightly better than none. In long episodes with late rewards the best $\lambda$ moves up, because there TD(0) carries information back by only one state per episode.

### Step 4 — Algorithmic recipe

> [!KEY]
> **Learning in a noisy world.**
>
> 1. Keep a visit counter for each pair. Use $\alpha_n=(1+visits)^{-\omega}$ with $\omega\approx0.6$ to $0.8$, rather than $\omega=1$.
> 2. If the world *changes*, use a small constant $\alpha$: you want to forget. The cloud around the truth is the price.
> 3. To judge a fixed policy, use TD(λ) with traces; try $\lambda\in\{0,\,0.3,\,0.6,\,0.9\}$. Tune $\alpha$ *for each* $\lambda$; a larger $\lambda$ needs a smaller $\alpha$.
> 4. To find the best policy, use Q-learning with $\lambda=0$, or cut the trace whenever you explore.
> 5. Reset all traces at the start of an episode.

### Step 5 — Cross-book synthesis

| Idea | Its relatives |
|---|---|
| $\hat Q\leftarrow\hat Q+\alpha(y-\hat Q)$ | LMS (P1.1), Robbins–Monro and online learning (P2.9), exponentially weighted averages in momentum (P8.4) |
| initial value counts as one observation | pseudo-counts, the $m$-estimate (P2.5), the Beta prior (P1.8) |
| decay $1/(1+n)$ is too loyal to the past | why averages of SGD iterates start late (P2.9) |
| trace factor $\gamma\lambda$ | the fading memory of a recurrent network; vanishing gradients $\prod_tW$ (P10.2). Here the fading is *wanted* |
| $\lambda$ interpolates bias and variance | ridge strength (P2.2), $k$ in nearest neighbours (P3.1), the number of Gibbs steps in contrastive divergence (P11.4) |

The last relation deserves a second look. CD-1 cuts a long Markov chain after one step and accepts a bias in order to escape the variance and the cost. TD(0) cuts a long episode after one step for exactly the same reason.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **One counter for the whole table.** The conditions are about *each pair*. With a global $1/t$, a pair that is visited for the first time at step one million learns nothing.
> - **"A constant α converges if it is small."** It converges to a cloud, not to a point.
> - **Comparing λ with a common α.** Then you measure the step size, not $\lambda$.
> - **Confusing the three λ's.** Regularization, the multiplier in the Rayleigh quotient, and this one. They have nothing in common except the letter.

**Check yourself.**

> [!CHECKPOINT]
> **(a)** $\hat Q(s,a)=20$, and this is the third visit of $(s,a)$. You observe $r=4$, and the best entry of $s'$ is $30$; $\gamma=0.9$. What is the new value by Mitchell's rule? **(b)** An episode has the rewards $0,0,1$ and visits $s_1,s_2,s_3$, then ends. All $\hat V=0$, $\gamma=1$, $\lambda=0.5$. Compute the three TD errors and the total correction of each state for $\alpha=1$. **(c)** Which conditions of Theorem 13.2 are satisfied by $\alpha_n=1/n^2$, and what goes wrong?
>
> *Answers.* **(a)** $\alpha=1/(1+3)=0.25$, target $4+0.9\cdot30=31$, new value $0.75\cdot20+0.25\cdot31=22.75$. **(b)** $\delta_1=\delta_2=0$ and $\delta_3=1$. The corrections are the traces at that moment: $e(s_3)=1$, $e(s_2)=0.5$, $e(s_1)=0.25$. With TD(0) only $s_3$ would have learned; with $\lambda=1$ all three would have received 1. **(c)** The squares have a finite sum, but so has $\sum1/n^2=\pi^2/6$. The total walking distance is limited, and the estimate can freeze before it reaches the truth.

---

## P12.4 — Generalization, Function Approximation & Bandits

### Step 1 — Intuition

Until now every state had its own drawer. In the drawer lay one number, and nobody else touched it. All our theorems were about such a cupboard.

How big must the cupboard be? Checkers has about $5\cdot10^{20}$ positions, backgammon about $10^{20}$. If you visit one position per nanosecond, you need more than three thousand years to see each of them *once*, and the theorem wants infinitely many visits. So the cupboard is not too small. The *idea* of a cupboard is wrong.

What do you do when you enter a kitchen that you have never seen? You do not stand there helplessly because "this kitchen has no drawer in my memory". You recognize a stove. You **generalize**. So we replace the cupboard by a function with a few thousand weights, and all states share these weights. Now one experience changes the opinion about many states at once. This is the whole power of the idea, and, as you will see, its whole danger.

> [!INTUITION]
> A table is a class in which each pupil learns only one line of the poem. A neural network is *one* pupil who learns the whole poem. Each line needs far less practice. But when you correct line 7, line 31 may suddenly go wrong.

The second half of this module goes to the other extreme. We take away *all* states but one, until nothing remains except the dilemma of the first module: shall I use what I know, or shall I learn something new? There we can finally answer it with formulas.

### Step 2 — Visual mental model

```
   TABLE                                 FUNCTION APPROXIMATION

   s1 [ 4.2 ]   <- visit s1,             V(s) ^           .--.   the whole curve moves
   s2 [ 0.0 ]      change s1 only             |   __..--''    \  when you pull at ONE point
   s3 [ 7.7 ]                                 |  /     ^       \
   s4 [ 0.0 ]                                 | /      |        '-.
   ...                                        +--------o------------> s
   exact, but blind                           generalizes, but everything is connected
```

And for the bandits, three arms of a slot machine after some pulls. The dot is the average so far, the bar is how uncertain we are.

```
   arm A   |------o------|                many pulls would shorten the bar
   arm B            |--o--|               best average so far: greedy takes B
   arm C       |---------o---------|      highest upper end:   UCB takes C
           ---------------------------> reward
```

Greedy looks at the dots. An *optimist* looks at the right ends of the bars. Arm C has a high right end for one of two reasons: it is good, or we know little about it. In both cases it is right to pull it! If it is good, we earn. If it is not, the bar becomes shorter, and we will not be fooled again.

### Step 3 — Full development

#### 4.1 Q-learning with a network instead of a table

Let $\hat Q(s,a;\mathbf w)$ be a network with weights $\mathbf w$. After each step $\langle s,a,r,s'\rangle$ we have a training example with the input $s$ and the target $y=r+\gamma\max_{a'}\hat Q(s',a';\mathbf w)$. We do one step of gradient descent on the squared error, and we treat $y$ as a *constant*:

> [!MATH]
> $$ \mathbf w\leftarrow\mathbf w+\alpha\left[\,r+\gamma\max_{a'}\hat Q(s',a';\mathbf w)-\hat Q(s,a;\mathbf w)\right]\nabla_{\mathbf w}\hat Q(s,a;\mathbf w). $$
>
> With one weight per pair $(s,a)$, the gradient is 1 for the visited pair and 0 elsewhere, and this *is* the table rule of P12.3.

Mitchell (§13.6) lists three architectures: a network with $s$ and $a$ as input; one network for each action; one network with $s$ as input and *one output for each action*. The third became the standard, because a single forward pass gives all the numbers for the $\max$.

Why is $y$ a constant, although it contains $\mathbf w$? Because we want to move the *earlier* opinion towards the *later* one, and not the later one down to the earlier. A teacher corrects the pupil; the truth does not move halfway towards the mistake. But note the consequence: this step is *not* the gradient of any fixed loss function. It is called a **semi-gradient**, and the convergence theory of P8.4 does not apply to it. Baird's alternative is to take the true gradient of the squared Bellman error $\left(y(\mathbf w)-\hat Q(\mathbf w)\right)^2$. That converges more safely, but usually slowly, and in a noisy world it needs two independent samples of $s'$ to be unbiased.

#### 4.2 Two famous players

**Samuel's checkers player** (1950s; our running example of P1.1) had a linear function of a few hand-made features: pieces, kings, threatened pieces. The features were the generalization.

**Tesauro's TD-Gammon** (1995) took a neural network with one hidden layer, trained it with TD(λ) and backpropagation, and let it play **against itself**, 1.5 million games. The input is the board, the output is the estimated chance to win, and a move is chosen by trying all legal moves and taking the best resulting position. Mitchell reports that it played nearly as well as the best human players of the world.

For a whole episode, TD(λ) with a network needs only one change in the recipe of P12.3. The trace is no longer one number per state but one number per *weight*:

$$ \mathbf e\leftarrow\gamma\lambda\,\mathbf e+\nabla_{\mathbf w}\hat V(s_t;\mathbf w),\qquad\mathbf w\leftarrow\mathbf w+\alpha\,\delta_t\,\mathbf e . $$

Backpropagation solves the credit assignment *in space* (which weight is responsible?), the trace solves it *in time* (which earlier moment is responsible?).

> [!TEACHER NOTE]
> Why did it work so well for backgammon, and for a long time for nearly nothing else? Three lucky circumstances. The *dice* force the player into all kinds of positions, so exploration comes free of charge. The value function is rather *smooth*: one checker moved by one point changes the chances a little. And the game *always ends*, so real rewards flow in constantly. In chess or Go nothing of this is true. When you read about a success, ask which circumstances made it possible.

#### 4.3 How a good algorithm explodes

Mitchell warns that the theorems hold *only* for tables, and he names the reason: an update for one pair changes the estimates of all others. Let us see it in the smallest possible example.

There are two states with *one* shared weight: $\hat V(1)=w$ and $\hat V(2)=2w$. All rewards are zero, so $w=0$ is exactly right. Now train on the transition $1\to2$ only:

$$ w\leftarrow w+\alpha\left[0+\gamma\cdot2w-w\right]\cdot1=\left(1+\alpha(2\gamma-1)\right)w . $$

For every $\gamma>\frac12$ the factor is greater than 1, and $w$ grows *forever*. What happened? The update says "state 1 should be worth nearly as much as state 2" and raises $w$. But the same weight raises state 2 twice as much. The donkey runs after the carrot, and the carrot hangs on a stick on its own back.

With a table, or with the correct proportion of updates at state 2 (which pull $w$ down), nothing bad happens:

```python
# Block 8 — How a function approximator can destroy a correct algorithm
import numpy as np
# Two states share one weight: V(1) = w, V(2) = 2w. All rewards are 0, so w = 0 is exact.
def td(on_policy, G=.95, lr=.1, steps=200):
    w, x, stay = 1., {1: 1., 2: 2.}, .9              # 1 -> 2; 2 -> 2 (.9) or 1 (.1)
    for _ in range(steps):                           # expected updates, no sampling noise
        up1 = (G * 2 * w - w) * x[1]                 # transition 1 -> 2
        up2 = (G * (stay * 2 * w + (1 - stay) * w) - 2 * w) * x[2]
        d1 = (1 - stay) / (2 - stay)                 # share of time spent in state 1
        w += lr * (d1 * up1 + (1 - d1) * up2 if on_policy else up1)
    return w
print("train on the states as they are visited:  w =", f"{td(True):.1e}")
print("train on transition 1 -> 2 only:          w =", f"{td(False):.1e}")
```

```text
train on the states as they are visited:  w = 4.0e-03
train on transition 1 -> 2 only:          w = 3.1e+07
```

> [!PITFALL]
> **The deadly triad.** (Beyond the library: the name is from Sutton and Barto.) Divergence threatens when three things come together:
>
> - **function approximation** (shared weights),
> - **bootstrapping** (learning a guess from a guess, $\lambda<1$),
> - **off-policy data** (states are not trained as often as the policy visits them).
>
> Any two of them are harmless in the linear case. All three together can explode. Q-learning with a network has all three.

#### 4.4 The bridge to deep reinforcement learning

*Beyond the library.* In 2015 a deep **Q-network** (DQN) learned to play dozens of Atari games from the pixels alone. Its formula is the one in 4.1, and its network is a small convnet of Part 9. New were two bandages for the triad:

- **Experience replay.** Store the transitions and train on random mini-batches from the store. Consecutive pictures of a game look nearly the same; SGD wants independent examples. (You know replay from P12.2. There it only saved time.)
- **A frozen target network.** Compute $y$ with an *old copy* of the weights, and renew the copy only from time to time. For a while the carrot stands still.

Also the state is four pictures in a row and not one, so that velocities are visible: the Markov property by hand (P12.1).

Here is the whole algorithm in NumPy, on the grid of our figure. The network sees only two coordinates and must *learn* that there is a wall and a trap. We switch the two bandages on and off.

```python
# Block 9 — A small deep Q-network: 13 states, seen only through 2 coordinates and a bias
import numpy as np
MOVES = [(-1, 0), (1, 0), (0, -1), (0, 1)]; GOAL, TRAP, WALL, G = (0, 3), (1, 3), (1, 1), .9
S = [(r, c) for r in range(4) for c in range(4) if (r, c) not in (GOAL, TRAP, WALL)]
def step(s, a):
    n = (s[0] + MOVES[a][0], s[1] + MOVES[a][1])
    if not (0 <= n[0] < 4 and 0 <= n[1] < 4) or n == WALL: n = s
    return n, 10. if n == GOAL else -10. if n == TRAP else -.2
V = {s: 0. for s in S}
for _ in range(60):
    V = {s: max(r + G * V.get(n, 0.) for n, r in (step(s, a) for a in range(4))) for s in S}
f = lambda ss: np.array(ss).T / 1.5 - 1              # one example = one column

def net(P, X):
    Z = P[0] @ X + P[1]; A = np.maximum(Z, 0); return Z, A, P[2] @ A + P[3]
def dqn(seed, replay=True, frozen=True, steps=6000, B=32, H=64):
    rng = np.random.default_rng(seed)
    P = [rng.normal(0, 1, (H, 2)), rng.uniform(-1, 1, (H, 1)),
         rng.normal(0, .1, (4, H)), np.zeros((4, 1))]
    T, m, v = [p.copy() for p in P], [0 * p for p in P], [0 * p for p in P]
    mem, s = [], (3, 0)
    for t in range(1, steps + 1):
        eps = max(.1, 1 - t / 3000)
        a = int(rng.integers(4) if rng.random() < eps else net(P, f([s]))[2].argmax())
        n, r = step(s, a); mem.append((s, a, r, n)); mem = mem[-5000:]
        s = n if n in V else S[rng.integers(len(S))]
        if len(mem) < B: continue
        batch = [mem[i] for i in rng.integers(len(mem), size=B)] if replay else mem[-1:]
        ss, aa, rr, nn = zip(*batch); I = np.arange(len(batch)); X = f(ss)
        live = np.array([x in V for x in nn])
        y = np.array(rr) + G * live * net(T if frozen else P, f(nn))[2].max(0)   # constant
        Z, A, Q = net(P, X); D = np.zeros_like(Q)
        D[aa, I] = np.clip(Q[aa, I] - y, -1, 1) / len(I)
        E = (P[2].T @ D) * (Z > 0); add = lambda M: M.sum(1, keepdims=True)
        for i, g in enumerate((E @ X.T, add(E), D @ A.T, add(D))):
            m[i] = .9 * m[i] + .1 * g; v[i] = .999 * v[i] + .001 * g * g
            P[i] -= 2e-3 * m[i] / (1 - .9**t) / (np.sqrt(v[i] / (1 - .999**t)) + 1e-8)
        if t % 200 == 0: T = [p.copy() for p in P]
    Q = net(P, f(S))[2]; best = 0
    for i, s0 in enumerate(S):                       # is the greedy action an optimal one?
        n, r = step(s0, int(Q[:, i].argmax()))
        best += abs(r + G * V.get(n, 0.) - V[s0]) < 1e-9
    return best, abs(Q.max(0) - [V[s] for s in S]).mean()
for name, kw in [("replay + frozen target", {}), ("no replay", dict(replay=False)),
                 ("no frozen target", dict(frozen=False)),
                 ("neither", dict(replay=False, frozen=False))]:
    o = np.array([dqn(i, **kw) for i in range(4)])
    print(f"{name:24s} optimal actions {o[:, 0].mean():4.1f} of 13"
          f"   mean error of V {o[:, 1].mean():.2f}")
```

```text
replay + frozen target   optimal actions 13.0 of 13   mean error of V 0.04
no replay                optimal actions 12.0 of 13   mean error of V 0.44
no frozen target         optimal actions 13.0 of 13   mean error of V 0.03
neither                  optimal actions 11.8 of 13   mean error of V 0.45
```

Look at the numbers honestly. **Replay** makes the error about ten times smaller. The **frozen target** makes *no* measurable difference here: this world is tiny, and the target has little room to run away. On Atari the original paper reports that both matter. An ingredient that is important in one place can be useless in another. So test it where *you* live.

**Policy gradients.** There is a second road, and Part 11 promised it. Do not learn values; make the *policy* itself a network, $\pi_{\boldsymbol\theta}(a\mid s)$, and climb the expected return $J(\boldsymbol\theta)=\mathbb E_\tau[G(\tau)]$, where $\tau$ is a whole episode and $G(\tau)$ its discounted return. The distribution depends on $\boldsymbol\theta$, so we need the trick of P11.8:

$$
\nabla J=\sum_\tau G(\tau)\nabla p_{\boldsymbol\theta}(\tau)=\sum_\tau p_{\boldsymbol\theta}(\tau)\,G(\tau)\,\nabla\log p_{\boldsymbol\theta}(\tau)=\mathbb E\left[G(\tau)\sum_t\nabla\log\pi_{\boldsymbol\theta}(a_t\mid s_t)\right].
$$

In the last step we used $\log p(\tau)=\log p(s_0)+\sum_t\log P(s_{t+1}\mid s_t,a_t)+\sum_t\log\pi_{\boldsymbol\theta}(a_t\mid s_t)$. Only the last sum depends on $\boldsymbol\theta$. *The unknown world drops out of the gradient!* This is **REINFORCE**. An action cannot change earlier rewards, and a baseline $b(s)$ does not change the mean, because $\sum_a\nabla\pi(a\mid s)=\nabla1=0$. So we may write

$$ \nabla J=\mathbb E\left[\sum_t\gamma^t\left(G_t-b(s_t)\right)\nabla\log\pi_{\boldsymbol\theta}(a_t\mid s_t)\right],\qquad G_t=\sum_{k\ge0}\gamma^kr_{t+k} . $$

Choose $b=\hat V$, replace $G_t-\hat V(s_t)$ by the TD error $\delta_t$, and you have an **actor** (the policy) and a **critic** (the values). Read the formula in plain words: *make the actions that went better than expected more probable.* For a softmax policy, $\nabla\log\pi$ with respect to the scores is "one-hot minus probabilities", the same as in classification (P2.6). So a policy gradient is classification in which the "label" is the action you happened to take, and the weight of the example is how well it went.

#### 4.5 Bandits: the dilemma in its purest form

Take away the states. There are $K$ actions ("arms"). Arm $k$ pays a random reward with the unknown mean $\mu_k$. You have $T$ pulls. There are no consequences, no delayed rewards: you always know which action earned what (Goodfellow, §12.5.1). Only exploration is left.

We measure the **regret**, what we lose against somebody who knew the best arm from the beginning:

$$ R_T=\sum_{t=1}^T\left(\mu^*-\mu_{k_t}\right)=\sum_k\Delta_k\,n_k(T),\qquad\Delta_k=\mu^*-\mu_k . $$

With uniform choice, or with ε-greedy and a fixed ε, each bad arm is pulled in proportion to $T$, and the regret grows *linearly*. Pure greed can also be linear: with some probability it locks itself into a wrong arm for all time. The good algorithms reach $R_T=O(\log T)$.

**First, the formula I promised in P12.1.** You know a restaurant with the value $m=0.6$. The new one has an unknown quality $\theta$, uniform on $[0,1]$, and each evening there is "good" (1) or "bad" (0). You have $N$ evenings. Strategy: try the new one once, then stay with whichever looks better. After a good evening the expected quality is $\frac23$ (the Beta posterior of P1.7), after a bad one $\frac13$; each happens with probability $\frac12$. Compare with staying at the old one forever:

$$ \underbrace{(N-1)\cdot\tfrac12\left(\tfrac23-m\right)}_{\text{what the knowledge is worth}}\;>\;\underbrace{m-\tfrac12}_{\text{what the experiment costs}}. $$

With $m=0.6$ it says $(N-1)/30>1/10$, so $N>4$. On the last four evenings of your holiday you go where you have always gone. Before that you should be curious. **The value of information is multiplied by the remaining future.** And with a discount $\gamma$, the remaining future is about the horizon $1/(1-\gamma)$. (If one may experiment optimally and not only once, the exact solution for discounted independent arms is the **Gittins index**, which Murphy mentions: one number for each arm, computed without looking at the other arms.)

**UCB: optimism in the face of uncertainty.** By Hoeffding (P1.12), after $n$ pulls with rewards in $[0,1]$ the true mean is above $\bar x+c$ with probability at most $e^{-2nc^2}$. Let this risk shrink with time, say $t^{-4}$, and solve $e^{-2nc^2}=t^{-4}$:

> [!MATH]
> $$ \textbf{UCB1:}\qquad k_t=\arg\max_k\left[\bar x_k+\sqrt{\frac{2\ln t}{n_k}}\,\right]. $$
>
> The Bayesian form in Murphy (Eq. 5.120) uses the posterior mean and standard deviation: $k^*=\arg\max_k\left(\mu_k+\lambda\sigma_k\right)$.

Why is the regret only logarithmic? Suppose the bounds are true, which is nearly always so. If a bad arm $k$ is pulled, its upper bound must be at least $\mu^*$. But its average is at most $\mu_k$ plus one bonus, so $\mu_k+2\sqrt{2\ln t/n_k}\ge\mu_k+\Delta_k$, and this means

$$ n_k\le\frac{8\ln t}{\Delta_k^2},\qquad\text{so arm }k\text{ costs at most about }\Delta_k\,n_k=\frac{8\ln T}{\Delta_k} . $$

*You are deceived by an arm only until you know it.* And an arm that nobody has pulled for a long time slowly becomes attractive again, because $\ln t$ grows while $n_k$ stands still.

**Thompson sampling: be as curious as you are uncertain.** Keep a posterior distribution for each arm. Draw *one* sample from each posterior and pull the arm with the largest sample. That is all.

> [!MATH]
> For clicks: $\theta_k\sim\mathrm{Beta}(1+\text{clicks}_k,\ 1+\text{non-clicks}_k)$ and $k_t=\arg\max_k\theta_k$.
>
> So arm $k$ is pulled with probability $P(k\text{ is the best}\mid\mathcal D)$, which is Murphy's Eq. 5.121, and nobody has to compute the integral.

An arm that has a 5% chance to be the best gets 5% of the pulls. As the evidence grows, its chance falls, and so does its share. Exploration ends by itself.

Four advertisements with the click rates 4, 5, 7 and 10 percent, ten thousand visitors, 200 repetitions:

```python
# Block 7 — Bandits: regret of greedy, epsilon-greedy, UCB1 and Thompson sampling
import numpy as np
p = np.array([.04, .05, .07, .10])                   # click rates of 4 advertisements
K, T, RUNS = len(p), 10000, 200
rng = np.random.default_rng(0)
def play(choose):                                    # all runs at once; regret at 3 times
    n, w = np.zeros((RUNS, K)), np.zeros((RUNS, K)); reg, marks = np.zeros(RUNS), []
    I = np.arange(RUNS)
    for t in range(1, T + 1):
        k = choose(n, w, t); hit = rng.random(RUNS) < p[k]
        n[I, k] += 1; w[I, k] += hit; reg += p.max() - p[k]
        if t in (100, 1000, 10000): marks.append(reg.mean())
    return marks, np.mean(n.argmax(1) == p.argmax())
def noisy_max(x): return (x + 1e-9 * rng.random(x.shape)).argmax(1)
def greedy(n, w, t): return noisy_max(np.where(n == 0, 1e3, w / np.maximum(n, 1)))
def egreedy(n, w, t):
    return np.where(rng.random(RUNS) < .1, rng.integers(K, size=RUNS), greedy(n, w, t))
def ucb1(n, w, t):
    N = np.maximum(n, 1)
    return noisy_max(np.where(n == 0, 1e3, w / N + np.sqrt(2 * np.log(t) / N)))
def thompson(n, w, t): return rng.beta(1 + w, 1 + n - w).argmax(1)
print(f"{'':16s}regret at 100   1000   10000   best arm played most")
for name, f in [("uniform", lambda n, w, t: rng.integers(K, size=RUNS)),
                ("greedy", greedy), ("epsilon 0.1", egreedy), ("UCB1", ucb1),
                ("Thompson", thompson)]:
    m, ok = play(f)
    print(f"{name:16s}{m[0]:9.1f} {m[1]:9.1f} {m[2]:7.1f} {100 * ok:10.0f}%")
```

```text
                regret at 100   1000   10000   best arm played most
uniform               3.5      35.0   350.0         27%
greedy                2.8      26.8   267.1         38%
epsilon 0.1           2.7      17.1    71.5         92%
UCB1                  3.3      30.3   217.0        100%
Thompson              3.0      16.9    37.6        100%
```

Four lessons in one table.

- **Greedy** grows linearly, from 26.8 to 267. In 62% of the runs it ended with the wrong advertisement and will *never* find out.
- **ε-greedy** is respectable, but it must pay forever: in the long run $0.1\cdot\frac14\cdot(0.06+0.05+0.03)\cdot10^4=35$ clicks for each ten thousand visitors.
- **UCB1** always finds the best arm, but it is a coward. Hoeffding's bound prepares for the worst case of a coin with variance $\frac14$. Clicks at our rates have a variance of only $p(1-p)$, between $0.04$ and $0.09$. In 10 000 rounds it has not yet earned the fruit of its caution.
- **Thompson** uses the right distribution, and wins.

How good can one be at all? Lai and Robbins showed that asymptotically every reasonable algorithm must pay at least $\sum_k\Delta_k/\mathrm{KL}(\mu_k\Vert\mu^*)\cdot\ln T$. The KL divergence of P1.4 stands in the denominator: *two arms that are hard to tell apart are expensive.* Here the constant is $10.8$, so about 25 clicks for each factor of ten in time. Between 1000 and 10 000 visitors Thompson paid $20.7$. (The bound is for $T\to\infty$, so a little less is allowed.) There is not much left to gain.

#### 4.6 Contextual bandits: between a classifier and an agent

Usually the best advertisement depends on the visitor. Let $\mathbf x$ describe visitor and item, and model the reward of arm $k$ as $\boldsymbol\theta_k^\top\mathbf x$ (Murphy, §5.7.3.1). Bayesian linear regression (P2.3) gives the posterior $\mathcal N(\mathbf m_k,\mathbf S_k)$ for each arm, and with it both strategies at once:

$$
\text{UCB: }\ \arg\max_k\ \mathbf m_k^\top\mathbf x+\lambda\sqrt{\mathbf x^\top\mathbf S_k\mathbf x}\,,\qquad
\text{Thompson: }\ \boldsymbol\theta_k\sim\mathcal N(\mathbf m_k,\mathbf S_k),\ \ \arg\max_k\boldsymbol\theta_k^\top\mathbf x .
$$

The term under the root is the predictive variance that we derived for a completely different purpose. There it drew a grey band around a line. Here it *decides what to do*.

Goodfellow (§12.5.1.1) describes what happens without it. A recommender learns only from the items that it has shown. If it gave a good item a low score on the first day, the item is never shown, no data about it arrive, and the error lives forever. More data do not help, because they are more of the *same* data. In Problem 10 of the exam we will learn how to judge a new policy from the log file of an old one.

#### 4.7 The relation to dynamic programming

Mitchell ends his chapter with this comparison (§13.7). Here it is as a table, with everything we learned.

| | Looks at **all** successors (needs $P$) | Looks at **one sampled** successor |
|---|---|---|
| **One step**, then own guess | value iteration, policy iteration | TD(0), Q-learning |
| **Until the end**, no guess | exhaustive search of the game tree | Monte Carlo |
| **In between** | search to depth $d$, then a value function (every chess program) | TD(λ), $n$-step returns |

The classical methods ask: how much *computing* does the best policy cost, if the world is known? Reinforcement learning asks: how many *real actions* does it cost, if it is not? For a robot an action is a second of time and a risk of falling. A processor does a billion operations meanwhile. This is why replay and learned models are worth so much.

### Step 4 — Algorithmic recipe

> [!KEY]
> **Which reinforcement learner?**
>
> 1. Do my actions change what happens *next*? If not, use a **bandit**, or a contextual bandit. Most "reinforcement learning" problems in companies are bandits.
> 2. Is the model known, or is there a good simulator? Plan with it (P12.1).
> 3. Few discrete states: a **table**, with $\alpha_n=(1+visits)^{-0.7}$. You have theorems.
> 4. Many states, few actions: **Q-network** with replay and a frozen target.
> 5. Continuous actions, or you need a random policy: **policy gradient** with a critic.
> 6. Always compare with a random policy, a simple hand-written rule, and the same algorithm on a tiny world that you can solve exactly.

And the bandit recipe: start with the prior $\mathrm{Beta}(1,1)$ for each arm, sample, pull the best, count. If the world changes, multiply all counts by $0.99$ per day, so that old evidence fades.

### Step 5 — Cross-book synthesis

| Source | What it adds |
|---|---|
| **Mitchell §13.5–13.7** | TD-Gammon, three architectures, and the clear warning that the proof is gone |
| **Murphy §5.7.3** | bandits as Bayesian decisions: belief state, Gittins, UCB, Thompson |
| **Goodfellow §12.5.1.1** | the feedback loop of recommenders, and how the time horizon decides how much to explore |
| **Bengio FTML §9.2** | once a good representation is learned, reinforcement learning becomes much easier. Written in 2009; deep Q-networks are this sentence in practice |
| **Bishop, Nielsen, Ng** | silent on the subject, but they supply every component: Bayesian regression, backprop, convnets |

One difference in language. Murphy's UCB, $\mu_k+\lambda\sigma_k$, has a free parameter and a *posterior* deviation that does not grow with $\ln t$. UCB1 has no parameter and a *frequentist* guarantee. Same picture (the right end of a bar), different reasons to trust it.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **Backpropagating through the target.** In a framework you must write `stop_gradient` or `detach` around $y$. Without it you minimize the Bellman error, which is another algorithm, and mostly by accident.
> - **"The loss goes down, so it learns."** The target moves. The loss may fall while the policy gets worse, and rise while it improves. Plot the *return* of the greedy policy.
> - **One random seed.** Reinforcement learning is the noisiest training in this guide. Report at least five seeds, with their spread.
> - **Treating logged data as an experiment.** The old policy chose what you see. Averages per item are biased.
> - **Maximizing a noisy maximum.** $\mathbb E[\max_a\hat Q]\ge\max_a\mathbb E[\hat Q]$: the $\max$ of noisy estimates is too optimistic. The cure is two networks, one that chooses and one that judges (double Q-learning).

**Check yourself.**

> [!CHECKPOINT]
> **(a)** In the two-state example let $\gamma=0.4$. Does $w$ still explode? **(b)** After 100 rounds arm A has 6 successes in 80 pulls, arm B has 3 in 20. Which arm does UCB1 choose, and is the average or the bonus decisive? **(c)** Policy gradient with two actions and softmax scores $(0,0)$. You choose action 1 and get the return $5$; the baseline is $4$. What is the gradient estimate for the two scores? **(d)** Same as (c), but you have no baseline. What changes, and what does not?
>
> *Answers.* **(a)** No. The factor is $1+\alpha(2\cdot0.4-1)=1-0.2\alpha<1$. **(b)** A: $0.075+\sqrt{2\ln100/80}=0.075+0.339=0.414$. B: $0.15+\sqrt{2\ln100/20}=0.15+0.679=0.829$. B wins on both, but the bonus is four times larger than the average and decides. **(c)** $(G-b)(\text{one-hot}-\boldsymbol\pi)=1\cdot(1-0.5,\,0-0.5)=(0.5,-0.5)$. **(d)** $5\cdot(0.5,-0.5)=(2.5,-2.5)$. The *mean* over many episodes is the same, the *variance* is much larger.

---

## P12.5 — The Complete ML & DL Decision Atlas

### Step 1 — Intuition

A good doctor does not know the best medicine. There is none. A good doctor knows *which question to ask first*.

It is the same here. After eleven Parts you own about ninety tools. The beginner asks: "Which is the best algorithm?" The No Free Lunch theorem (P1.2) answers: none, averaged over all possible worlds. The experienced colleague asks five other questions:

1. What do my data **look like**? (a table, a picture, a sequence, a graph)
2. **How many** labelled examples do I have?
3. Must a human **understand** the decision?
4. Must the model **know when it does not know**?
5. What may one prediction **cost**, in milliseconds and in money?

Each answer crosses out half of the list. After five answers two or three candidates remain, and *then* you let the dev set decide.

> [!INTUITION]
> Every model is a **bet about the world**. Linear models bet that effects add up. Trees bet that the world asks yes/no questions about single features. Kernel machines bet that similar inputs have similar outputs. Convnets bet that a pattern means the same everywhere in the picture. Transformers bet that, with enough data, one needs hardly any bet at all.
>
> You win when your bet is *true for your data*. With few data you must bet boldly. With many data you can afford to be open-minded.

### Step 2 — Visual mental model

Start at the top with your problem, and follow the arrows. The colours are the four stages: family, loss, training, diagnosis.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 24, "rankSpacing": 22, "wrappingWidth": 300}}}%%
flowchart TD
    A["<b>1. Problem and data</b><br/>one metric to optimize, baseline, dev and test set"] --> Q0{{"Do my actions change<br/>the data I will see?"}}
    Q0 -->|"yes"| RL["<b>Bandit or RL</b><br/>P12.1 to P12.4"]
    Q0 -->|"no"| Q1{{"Labels?"}}
    Q1 -->|"none"| UN["<b>Structure or density</b><br/>K-means, GMM, PCA, VAE<br/>Parts 5 and 11"]
    Q1 -->|"few, and much<br/>unlabelled data"| TR["<b>Pretrained model</b><br/>plus small head<br/>P8.9, P10.10"]
    Q1 -->|"enough"| Q2{{"What does one<br/>example look like?"}}
    Q2 -->|"row of a table"| TAB["<b>Linear model,<br/>boosted trees, GP</b><br/>Parts 2, 3, 4"]
    Q2 -->|"image"| IM["<b>Convnet</b><br/>Part 9"]
    Q2 -->|"text, sound,<br/>series"| SE["<b>Transformer,<br/>RNN, HMM</b><br/>P6.4, Part 10"]
    Q2 -->|"graph, parts<br/>that interact"| GR["<b>Graphical model,<br/>CRF</b><br/>Part 6"]
    TAB --> L["<b>2. Loss and penalty</b><br/>loss = −log likelihood of the noise<br/>penalty = −log prior (P12.6)"]
    IM --> L
    SE --> L
    GR --> L
    TR --> L
    L --> T["<b>3. Train</b><br/>overfit 10 examples first, then all"]
    T --> D{{"<b>4. Diagnose</b><br/>largest gap?"}}
    D -->|"human to train:<br/>bias"| B["bigger model, train longer,<br/>better optimizer, less penalty"]
    D -->|"train to dev:<br/>variance"| V["more data, augmentation,<br/>more penalty, ensemble"]
    D -->|"train-dev to dev:<br/>mismatch"| M["make training data<br/>look like dev data"]
    D -->|"all small"| S["ship, monitor,<br/>new error analysis"]
    B --> T
    V --> T
    M --> T

    classDef start fill:#f1f5f9,stroke:#0f172a,color:#0f172a
    classDef fam fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef loss fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    classDef fix fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef good fill:#dcfce7,stroke:#15803d,color:#0f172a
    class A,Q0,Q1,Q2,D start
    class RL,UN,TR,TAB,IM,SE,GR fam
    class L,T loss
    class B,V,M fix
    class S good
```

Notice where the arrows *return*. They come back to "train", and not to "choose a family". Most people change the model when they should change the data.

### Step 3 — Full development: the five questions

#### 5.1 By data modality

| Your data | First baseline (one day) | Serious model | Why this bet fits | Avoid |
|---|---|---|---|---|
| **Table**, mixed columns | logistic or ridge regression | gradient-boosted trees; random forest without tuning (P4.5, P4.6) | single features have a meaning; thresholds and interactions; no scaling needed | a deep net as the first attempt |
| **Table**, $D\gg N$ (genes) | nearest shrunken centroids, naive Bayes (P2.5) | lasso or elastic net (P2.11); linear SVM | few examples can fix only few numbers | unregularized anything |
| **Table**, smooth physics, $N<5000$ | ridge on polynomial features | Gaussian process (P3.7) | continuous functions, honest error bars | trees: they answer in steps |
| **Images** | pretrained convnet, new last layer (P9.5) | fine-tuned ResNet or EfficientNet; U-Net for pixels; YOLO for boxes | locality, shared filters, a hierarchy of parts | dense layers on raw pixels |
| **Text** | bag of words with naive Bayes or logistic regression | fine-tuned Transformer (P10.10) | context decides the meaning | averaging word vectors when "not" matters |
| **Sound** | spectrogram with a small convnet | RNN or Transformer with CTC (P10.8) | sequence with unknown alignment | guessing the alignment by hand |
| **Time series**, short | the last value; the seasonal average | Kalman filter (P6.5), boosted trees on lagged values | few data, known dynamics | shuffled cross-validation! |
| **Time series**, many long ones | the same | LSTM or Transformer | many series share their patterns | one network for one series |
| **Hidden states, labels per step** | independent classifier for each step | HMM with few data (P6.4), CRF or BiLSTM with CRF | neighbours constrain each other | ignoring forbidden transitions |
| **Graph or relations** | features of each node, then a table model | MRF, CRF, loopy BP (P6.2, P6.8) | the edges carry information | treating nodes as i.i.d. |
| **User × item** | item averages | matrix factorization (P5.9), then a contextual bandit | low rank; feedback is biased | forgetting who chose the data |
| **Rules with objects** | — | FOIL, inductive logic (P4.2); explanation-based learning (P4.3) | the target speaks about *relations* | one column for each possible object |
| **No labels** | PCA and K-means, and *look* at it | GMM, topic models, autoencoders | find groups, factors, outliers | believing that the clusters are "real" |

*Beyond the library:* on graphs one trains today **graph neural networks**. Each node sends a message to its neighbours, adds up what arrives, and repeats. You know both halves: it is belief propagation (P6.3) whose messages are learned by backpropagation, with weight sharing as in a convnet.

#### 5.2 By the number of labelled examples

| Labelled examples | What usually works | The reason, and where |
|---|---|---|
| **0** | clustering, density models, rules from experts; a large pretrained model with a good question | nothing can be tested without labels: label 100 first |
| **10 to 100** | naive Bayes, LDA, strong priors, GP; nearest neighbours on *pretrained* features; one-shot learning (P9.8) | generative models reach their (higher) final error after fewer examples (P2.9) |
| **100 to 10 000** | regularized linear models, SVM, GP, random forest, boosting; fine-tuning with frozen layers | the classical kingdom. Cross-validate (P1.11) |
| **10 000 to 1 000 000** | boosting on tables; convnets and Transformers, first pretrained, then from scratch | capacity begins to pay |
| **more** | the largest network that you can afford, trained with SGD | the error falls slowly but steadily; exact GPs ($N^3$) and kernel SVMs ($N^2$) are out |

Goodfellow (§1.2.2) gives a rule of thumb for deep supervised learning: about 5000 labelled examples per category for acceptable performance, and ten million to match humans. Take these as the order of magnitude *without* pretraining, and from 2016.

**How do I know whether more data would help?** Do not guess. Train with 10%, 30% and 100% of your data and draw the dev error. Still falling at the right end: collect. Flat, and the training error is nearly equal: collecting is a waste of money, take a bigger model.

#### 5.3 By the need for an explanation

First ask *who* needs it, because the word has three meanings.

| Need | Choose | Price |
|---|---|---|
| **The model itself must be readable** (credit, medicine, courts) | short rule list, tree of depth 3 or 4, sparse logistic regression (lasso), GAM with curves (P4.7) | often 0 to 3 points of accuracy; try it before you believe there is any price |
| **One decision must be justified** | the above; or a black box with a local explanation; nearest examples ("because it looks like these three cases") | the explanation is an approximation of the model |
| **We want to debug** | permutation importance, partial dependence (P4.8); saliency maps, filters, occlusion (P9.9) | tells what the *model* uses, not what causes the world |
| **We want to act on a cause** | experiment, or causal graph with the do-operator (P6.11) | no predictive model gives this, however accurate |

> [!PITFALL]
> The coefficient of a linear model is not automatically "readable". If two columns are strongly correlated, one may get $+5$ and the other $-4$, and both signs are noise. Standardize, check correlations, and bootstrap the coefficients before you show them to a judge.

#### 5.4 By the need for honest uncertainty

| What you need | Tool | Where |
|---|---|---|
| Good probabilities | logistic regression is usually calibrated; boosted trees, SVMs and deep nets need Platt or isotonic or temperature scaling on *held-out* data | P3.5, P4.8 |
| Error bars that grow where there are no data | Gaussian process, Bayesian linear regression; an ensemble of 5 networks | P3.7, P2.3, P4.5 |
| Different noise in different places | network with two outputs, $\mu(\mathbf x)$ and $\log\sigma^2(\mathbf x)$ | P7.3 |
| Several possible answers | mixture density network | P7.8 |
| Intervals with a guarantee, for any model | conformal prediction *(beyond the library, two lines below)* | — |
| The right to say "I do not know" | reject option | P1.10 |
| Uncertainty about a hidden state in time | Kalman filter, particle filter | P6.5, P6.9 |

There are **two kinds** of ignorance, and they need different medicine. *Noise in the world* (aleatoric): the same input has different outputs. More data do not help; better sensors do. *Ignorance about the model* (epistemic): we have never been in this region. More data help. In Bayesian linear regression both stand side by side in one formula, $\sigma^2(\mathbf x)=\beta^{-1}+\mathbf x^\top\mathbf S_N\mathbf x$: first the noise, then the ignorance.

**Conformal prediction** in two lines. On $n$ held-out examples compute the residuals $\lvert y_i-\hat f(\mathbf x_i)\rvert$, and let $q$ be the $\lceil(n+1)(1-\alpha)\rceil$-th smallest. Then $\hat f(\mathbf x)\pm q$ contains the next $y$ with probability at least $1-\alpha$. *Proof:* if the examples are exchangeable, the rank of the new residual among the $n+1$ is uniform. Nothing is assumed about $\hat f$. The price: the guarantee holds on average over $\mathbf x$, not for each single $\mathbf x$.

#### 5.5 By cost: computing and latency

$N$ examples, $D$ features, $T$ trees of depth $h$, $S$ support vectors, $n$ tokens of width $d$.

| Model | Training | One prediction | Memory | Comment |
|---|---|---|---|---|
| Linear, logistic | $O(ND)$ per pass | $O(D)$ | $O(D)$ | microseconds; the king of latency |
| Naive Bayes | $O(ND)$, one pass | $O(DK)$ | $O(DK)$ | can learn while it works |
| $k$-NN | nothing | $O(ND)$ | $O(ND)$ | pays later; trees or hashing help |
| Kernel SVM | $O(N^2)$ to $O(N^3)$ | $O(SD)$ | $O(SD)$ | $S$ grows with $N$ when classes overlap |
| Gaussian process | $O(N^3)$ | mean $O(N)$, variance $O(N^2)$ | $O(N^2)$ | inducing points for large $N$ |
| Forest, boosting | $O(TDN\log N)$ | $O(Th)$ | $O(T2^h)$ | forests run in parallel, boosting does not |
| Convnet | many GPU hours | $\sum_lf_l^2\,c_{l-1}c_l\,h_lw_l$ | small | MobileNet: about 8 to 9 times cheaper (P9.4) |
| RNN | sequential in $n$ | $O(nd^2)$ | $O(d)$ state | streaming with constant memory |
| Transformer | parallel in $n$ | $O(n^2d+nd^2)$ | $O(nd)$ cache | long inputs hurt |

If a good model is too slow, there are four ways, in this order: **distill** it into a small one (P8.10), use 8-bit numbers, remove weights, or build a **cascade**: a cheap model decides the easy 95%, the expensive one sees only the rest.

#### 5.6 The atlas on trial

A theorem about "all worlds" is abstract. So let us build five small worlds, each with 20 input features, and let six models compete in each. *Before you read the output, say aloud who will win where.*

- **clouds**: two Gaussian clouds with independent features and a small shift in each;
- **line**: a noisy linear boundary;
- **rules**: "($x_1>0$ and $x_2>-0.5$) or $x_3>1$";
- **sphere**: inside or outside of a ball in 20 dimensions;
- **spiral**: two spirals in two of the 20 features, the other 18 are noise.

```python
# Block 10 — The atlas on trial: five worlds, six models, two sample sizes
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
rng = np.random.default_rng(0)
def world(name, n):                                  # every world has 20 inputs, one label
    X = rng.normal(size=(n, 20)); u = rng.random(n)
    if name == "line":   return X, u < 1 / (1 + np.exp(-X @ np.linspace(1, 0, 20)))
    if name == "rules":  return X, ((X[:, 0] > 0) & (X[:, 1] > -.5)) | (X[:, 2] > 1)
    if name == "sphere": return X, (X**2).sum(1) > 19.3
    if name == "clouds":                             # independent Gaussians, tiny shifts
        y = u < .5; return X + .25 * y[:, None], y
    X = .15 * X; t = 6 * u; y = rng.random(n) < .5   # "spiral": a curve in 2 of 20 inputs
    X[:, 0] += t * np.cos(t + np.pi * y) / 3; X[:, 1] += t * np.sin(t + np.pi * y) / 3
    return X, y
S = StandardScaler
models = {"naive Bayes": GaussianNB, "logistic": lambda: LogisticRegression(C=.3),
          "k-NN": lambda: make_pipeline(S(), KNeighborsClassifier(15)),
          "RBF-SVM": lambda: make_pipeline(S(), SVC()),
          "forest": lambda: RandomForestClassifier(100, random_state=0),
          "boosting": lambda: GradientBoostingClassifier(random_state=0)}
print("accuracy in %   " + "".join(f"{m:>12s}" for m in models))
for name in ("clouds", "line", "rules", "sphere", "spiral"):
    Xt, yt = world(name, 2000)
    for n in (100, 2000):
        runs = [world(name, n) for _ in range(4 if n == 100 else 1)]
        a = [np.mean([100 * f().fit(X, y).score(Xt, yt) for X, y in runs])
             for f in models.values()]
        print(f"{name:7s} n={n:5d} " + "".join(
            f"{v:11.0f}" + ("*" if v > max(a) - 1 else " ") for v in a))
```

```text
accuracy in %    naive Bayes    logistic        k-NN     RBF-SVM      forest    boosting
clouds  n=  100          63          64*         60          63          60          58 
clouds  n= 2000          69*         69*         66          69*         68          67 
line    n=  100          70          76*         66          73          68          66 
line    n= 2000          81*         82*         75          81*         79          78 
rules   n=  100          74          74          67          73          94          96*
rules   n= 2000          84          80          78          86         100*        100*
sphere  n=  100          80          51          51          82*         66          63 
sphere  n= 2000          93          49          51          95*         81          80 
spiral  n=  100          60          60          57          60          73          84*
spiral  n= 2000          61          58          63          67          93          95*
```

The star marks all models within one point of the best. There is no column full of stars. That is the No Free Lunch theorem as a table of numbers. Now read it *by bets*.

- **Logistic regression** wins on *line*, already with 100 examples, and is a coin toss on *sphere*, with 100 and with 2000. A wrong bet is not cured by data.
- **Naive Bayes** is a surprise on *sphere*: 93%. Its bet was "independent Gaussians with different variances", so its discriminant is a sum of squares, $\sum_jx_j^2$. It contains the truth by accident.
- **The RBF-SVM** is best on *sphere*, where all 20 features matter together and the boundary is smooth, and it loses badly on *spiral*. There 18 useless features enter its distance with the same weight as the two good ones.
- **Trees** choose their features. So they win on *rules* and *spiral*. On *line* they must build a slope out of stairs.
- From $n=100$ to $n=2000$ the *winner* never changes here. What changes is the distance between the winner and the others.

### Step 4 — Algorithmic recipe: the first two weeks

> [!KEY]
> 1. **Write down the decision** that the model will serve, and its costs. From these follow the loss matrix and the metric (P1.10). One optimizing metric, the others as limits (P8.8).
> 2. **Split** the data. Dev and test come from the distribution where you want to be good. Split by person, by day, by machine, if the future will bring *new* persons, days, machines.
> 3. **Three baselines:** the constant answer; the simplest linear model; a human.
> 4. **Two candidates** from the tables above, with default settings.
> 5. **Look at 100 errors** and put them into categories. This hour is the most valuable one of the project.
> 6. **Read the gaps** (human, train, train-dev, dev, test) and treat the largest one.
> 7. Tune with random search (P8.7). Ensemble only at the end.
> 8. Open the test set **once**.

**From symptom to medicine.** This table condenses P8.7 and P8.8.

| Symptom | Likely cause | First thing to try |
|---|---|---|
| Cannot overfit 10 examples | a bug: shapes, labels, sign of the gradient | gradient check (P7.4), look at the inputs *after* preprocessing |
| Training loss is NaN | learning rate, $\log0$, exploding gradient | divide $\alpha$ by 10, clip, use the loss on logits |
| Training error high, dev error the same | bias | more capacity, more steps, Adam, batch norm |
| Training error low, dev error high | variance | more data, augmentation, weight decay, dropout |
| Train-dev good, dev bad | mismatch | look at the differences, collect or synthesize |
| Dev good, test bad | overfitted to the dev set, or the two differ | compare their *distributions* first, then get a bigger dev set |
| Test good, real world bad | leak, drift, wrong metric | search for features that know the future |
| Accuracy 99%, useless | rare class | precision and recall, a loss matrix, a moved threshold |
| 99.9% on the first day | leak, almost surely | train on each feature alone; one of them is the label in disguise |
| Very good on average, bad for one group | too few or different examples | report the metric for each group |

### Step 5 — Cross-book synthesis

| Source | Its answer to "which model?" |
|---|---|
| **Mitchell** | Every learner needs an inductive bias (P1.2). So choose the *bias*, not the algorithm |
| **Bishop** | Write down a probabilistic model of how the data arose; the algorithm follows from it |
| **Murphy** | Try them: §16.7 compares dozens. Trees in low dimension, Bayesian nets and forests on high-dimensional small data |
| **Goodfellow Ch. 11** | Start from the structure of the input: vector, grid, sequence. If the problem may be solved with a few linear weights, begin with logistic regression |
| **Nielsen** | Begin with the smallest version of the problem which gives you feedback in seconds (Ch. 3) |
| **Bengio FTML** | If the function varies strongly and the data are few, only shared, distributed features can help, and depth gives them |
| **Ng** | The first model hardly matters. Build it in two days, and let error analysis tell you what comes next |

They do not contradict each other. They look at different moments of a project: Mitchell and Bishop *before* you begin, Murphy and Goodfellow when you choose, Nielsen and Ng on the day after.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **Choosing by fashion.** "Everybody uses Transformers." For 800 rows with 12 columns?
> - **No baseline.** "92% accuracy!" The constant answer had 91%.
> - **Random splits of data with a time arrow or with repeated persons.** The model recognizes the patient and not the disease.
> - **Preprocessing before the split.** Scaling, feature selection and oversampling must be learned on the training fold only (P1.11).
> - **Comparing a tuned new model with an untuned old one.** The most frequent error in papers.

**Check yourself.**

> [!CHECKPOINT]
> Choose a first model for each and give the bet in one sentence. **(a)** 600 patients, 20 000 gene activities, two diseases. **(b)** 40 million clicks, 200 columns, an answer within 2 ms. **(c)** 300 expensive crash simulations with 6 parameters; you want to choose the next simulation. **(d)** 2000 photos of leaves, 12 plant diseases. **(e)** Accuracy on a fraud data set is 99.8%, and 0.2% of the cases are frauds. What do you say?
>
> *Answers.* **(a)** Logistic regression with lasso or elastic net, baseline nearest shrunken centroids. Bet: a few genes carry the signal, roughly additively. **(b)** Logistic regression with crossed features, online SGD, or small boosted trees. Bet: effects add up; the latency forbids more. **(c)** A Gaussian process, and its uncertainty chooses the next point, just like UCB in P12.4. Bet: the response is smooth. **(d)** A pretrained convnet, new softmax layer, heavy augmentation; unfreeze more layers later. Bet: edges and textures of everyday photos are useful for leaves. **(e)** That the constant answer "no fraud" has 99.8% as well. Ask for precision, recall, and the cost of a missed fraud.

---

## P12.6 — The Grand Unified Table

### Step 1 — Intuition

In the 1860s chemists knew sixty-three elements, and each was a separate story. Then Mendeleev laid them out in a table, and suddenly one could *see* the order: elements in the same column behave alike, and an empty field is a prediction.

We have about ninety algorithms. They look like ninety stories, but each of them is the answer to the same seven questions:

1. **Who are you?** (family)
2. **What hurts you?** (loss, or likelihood)
3. **What did you believe before you saw the data?** (penalty, or prior)
4. **How do you search?** (inference, or optimization)
5. **Do you grow with the data?** (parametric or nonparametric)
6. **Do you explain the input, too, or only the answer?** (generative or discriminative)
7. **How do you die?** (the typical failure)

Who can answer these seven questions for a new algorithm has understood it, even if the paper has forty pages.

### Step 2 — Visual mental model

```
              p(y|x,w)                         p(w)
                 |                               |
        -log     v                      -log     v
            +---------+                     +---------+
            |  LOSS   |          +          | PENALTY |        =   what we minimize
            +---------+                     +---------+
                          \               /
                           v             v
                    posterior  p(w | D)  ~  exp(-(loss + penalty))
                     /            |               \
              climb to the    go around it     fit a simple
              top: MAP        and sample:      shape to it:
              (SGD, Newton)   MCMC             VI, Laplace, EP
```

On the left side you choose *what* you want. On the bottom you choose *how* you get it. Most quarrels between the "schools" are quarrels about the bottom line.

### Step 3 — Full development

#### 6.1 Losses as likelihoods

Maximum likelihood minimizes $-\sum_i\log p(y_i\mid f_i)$ (P1.7). So each choice of a noise model *is* a loss, and the other way round you can ask of a loss: *what noise do you believe in?*

| Loss for target $y$, model output $f$ | Noise model $p(y\mid f)$ | What the minimizer estimates | Home |
|---|---|---|---|
| $(y-f)^2$ | Gaussian, fixed variance | mean $\mathbb E[y\mid\mathbf x]$ | P2.1 |
| $\lvert y-f\rvert$ | Laplace | median | P2.2 |
| Huber | Gaussian centre, exponential tails | between the two | P2.2 |
| $\log(1+(y-f)^2/\nu s^2)$ | Student $t$ | robust mode-like centre | P2.2 |
| pinball, $\max(q(y-f),(q-1)(y-f))$ | asymmetric Laplace | the $q$-quantile | new here |
| $e^{f}-yf$ | Poisson, $\mathbb E[y]=e^f$ | log rate of counts | P2.8 |
| $\log(1+e^{-yf})$, $y=\pm1$ | Bernoulli | log-odds | P2.6 |
| $-\log\mathrm{softmax}(\mathbf f)_y$ | categorical | log-probabilities up to a constant | P2.6 |
| $\frac{(y-\mu)^2}{2\sigma^2}+\log\sigma$ | Gaussian, learned variance | mean *and* noise level | P7.3 |
| $-\log\sum_k\pi_k\mathcal N(y\mid\mu_k,\sigma_k^2)$ | mixture of Gaussians | all the branches | P7.8 |
| CTC | sum over all alignments | $p(\text{transcript}\mid\text{sound})$ | P10.8 |
| reconstruction + KL | latent variable model, lower bound | a bound of $\log p(\mathbf x)$ | P11.8 |
| $\max(0,1-yf)$ (hinge) | **none** | only the *sign*, which class | P3.5 |
| $e^{-yf}$ (AdaBoost) | **none** | half the log-odds | P4.6 |
| triplet, contrastive | **none** | distances that order correctly | P9.8 |

**Why has the hinge no likelihood?** If $e^{-\text{loss}}$ were a probability, its sum over $y=\pm1$ would be 1, or at least a constant that does not depend on $f$. Let us test it:

$$ Z(f)=e^{-\max(0,1-f)}+e^{-\max(0,1+f)}:\qquad Z(0)=0.736,\quad Z(1)=1.135,\quad Z(5)=1.002 . $$

It depends on $f$, so there is no noise model behind it. The logistic loss passes the same test for every $f$: $\sigma(f)+\sigma(-f)=1$. This is the deep reason why an SVM does not know probabilities and needs Platt scaling (P3.5), and why logistic regression knows them from birth.

#### 6.2 Penalties as priors

MAP adds $-\log p(\mathbf w)$. So each penalty is a belief.

| Penalty | Prior | The belief in words | Home |
|---|---|---|---|
| $\lambda\lVert\mathbf w\rVert_2^2$ | Gaussian | all weights are small, none is special | P2.2, P8.2 |
| $\lambda\lVert\mathbf w\rVert_1$ | Laplace | most weights are (nearly) zero | P2.11 |
| $L_1+L_2$ (elastic net) | product of both | sparse, but relatives stay together | P2.11 |
| $\sum_g\lVert\mathbf w_g\rVert_2$ | group Laplace | whole groups are on or off | P2.11 |
| number of non-zeros | spike and slab | exactly zero or free | P2.11 |
| one precision for each weight (ARD) | Gaussian with learned widths | let the evidence switch weights off | P3.6 |
| $\lVert f\rVert_{\mathcal H}^2$ | Gaussian process | the function is smooth in the sense of the kernel | P3.7 |
| add $\alpha$ to each count | Dirichlet | nothing is impossible | P1.8, P2.5 |
| weight sharing | infinitely strong prior: "these weights are *equal*" | the same pattern is useful everywhere | P9.1 |
| early stopping | Gaussian, approximately | we do not go far from the start | P8.2 |
| dropout on a linear model | Gaussian with a width for each feature | do not rely on one input | Problem 3 below |
| augmentation with noise | Tikhonov penalty on the slope | near inputs have the same answer | P8.3 |
| pretraining | Gaussian (or hard) around the pretrained weights | the new task is a cousin of the old one | P8.9 |
| tree depth, pruning, MDL | $2^{-\text{length}}$ | short explanations first | P1.9, P4.1 |

The last row but one is the whole of transfer learning in one line: *the posterior of yesterday is the prior of today.*

#### 6.3 The seven ways to search

| Method | You may use it when | What you get | Algorithms |
|---|---|---|---|
| **Closed form** | the gradient is linear in the parameters, or one only counts | the exact optimum | OLS, ridge, GDA, naive Bayes, PCA, GP mean |
| **Convex iteration** | the loss is convex | the global optimum | IRLS, L-BFGS, coordinate descent, SMO |
| **SGD and backprop** | everything is differentiable | a good point, no certificate | all neural networks |
| **Alternation** | easy if one half is fixed | a local optimum, monotone | K-means, EM, backfitting, ALS, mean field |
| **Dynamic programming** | the problem falls into overlapping parts | the exact optimum or sum | Viterbi, forward–backward, Kalman, value iteration, backprop itself |
| **Sampling** | you can evaluate $p$ up to a constant | averages, correct in the limit | Gibbs, HMC, particle filters, CD |
| **Greedy or evolutionary** | the search space is discrete | something useful | trees, rules, boosting, structure learning, GA |

#### 6.4 The table

*Column 5:* **P** parametric, **N** nonparametric. *Column 6:* **G** generative (models the inputs), **D** discriminative (models only the answer), **–** neither question applies.

**Concepts and linear models (Parts 1 and 2)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **Candidate elimination** (P1.2) | consistent or not (0/1) | the hypothesis language itself | keep two boundary sets | P | D | one wrong label empties the space |
| **Least squares** (P2.1) | Gaussian | none | closed form, QR | P | D | outliers; collinear columns |
| **Ridge** (P2.2) | Gaussian | Gaussian | closed form, SVD | P | D | keeps all features |
| **Robust regression** (P2.2) | Laplace, Student, Huber | optional | linear program, EM | P | D | outliers in $\mathbf x$ still pull |
| **Bayesian linear regression** (P2.3) | Gaussian | Gaussian, learned by evidence | closed form | P | D | sure of itself if the features are wrong |
| **Fisher discriminant** (P2.4) | variance ratio | none | eigenvectors | P | D | singular scatter for $D\gt N$ |
| **Perceptron** (P2.4) | only errors count | none | online corrections | P | D | never stops if not separable |
| **LDA, QDA** (P2.5) | Gaussian classes | shrinkage, shared $\boldsymbol\Sigma$ | closed form | P | G | classes are not Gaussian |
| **Naive Bayes** (P2.5) | product over features | Dirichlet, Beta | counting | P | G | counts the same evidence twice: overconfident |
| **Logistic, softmax regression** (P2.6) | Bernoulli, categorical | Gaussian, Laplace | IRLS, L-BFGS, SGD | P | D | weights explode if separable |
| **Bayesian logistic regression** (P2.7) | Bernoulli | Gaussian | Laplace, VI, MCMC | P | D | posterior not symmetric |
| **Poisson and other GLMs** (P2.8) | exponential family | any | IRLS | P | D | variance larger than the model allows |
| **Ordinal and probit models** (P2.8) | probit | Gaussian | EM, Gibbs | P | D | thresholds depend on the sample |
| **LMS, online SGD** (P2.9) | Gaussian | stopping | one example at a time | P | D | learning rate |
| **Mixed and multi-task models** (P2.10) | GLM | shared Gaussian for the groups | EM, VI | P | D | groups are not cousins |
| **Learning to rank** (P2.10) | pairwise logistic, softmax | any | SGD | P | D | the metric (NDCG) has no gradient |
| **Lasso, elastic net** (P2.11) | Gaussian | Laplace | coordinate descent, LARS | P | D | picks one of two twins at random |
| **Spike and slab** (P2.11) | Gaussian | point mass at zero | MCMC, greedy search | P | D | $2^D$ models |

**Instances and kernels (Part 3)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **$k$-nearest neighbours** (P3.1) | local vote | the metric, $k$ | none; search trees | N | D | useless features, high dimension |
| **LOESS** (P3.1) | locally weighted Gaussian | bandwidth | one small regression per query | N | D | slow; edges of the data |
| **Kernel density** (P3.2) | sum of bumps | bandwidth | none | N | G | hopeless above about 6 dimensions |
| **RBF network** (P3.2) | Gaussian | ridge | centres by K-means, then closed form | P | D | badly placed centres |
| **Kernel ridge** (P3.3) | Gaussian | RKHS norm | solve $N\times N$ | N | D | $N^3$, all points are kept |
| **SVM** (P3.4) | hinge | RKHS norm | SMO, convex | N | D | no probabilities; unscaled features |
| **Support vector regression** (P3.5) | $\epsilon$-insensitive | RKHS norm | SMO | N | D | three knobs to tune |
| **Relevance vector machine** (P3.6) | Gaussian, Bernoulli | ARD | evidence maximization | N | D | most certain *far away* from the data |
| **GP regression** (P3.7) | Gaussian | Gaussian process | Cholesky, closed form | N | D | $N^3$; wrong kernel |
| **GP classification** (P3.8) | Bernoulli | Gaussian process | Laplace, EP | N | D | approximation and cost |

**Trees, rules, evolution, ensembles (Part 4)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **Decision tree** (P4.1) | entropy, Gini, squares | depth, pruning | greedy splits | N | D | unstable; no additive structure |
| **Rule learning, FOIL** (P4.2) | FOIL gain, accuracy | short rules | sequential covering, beam | N | D | a greedy first rule spoils the rest |
| **EBL, KBANN, TangentProp** (P4.3) | loss plus agreement with a theory | the domain theory | proof, backprop | P | D | the theory is wrong |
| **Genetic algorithms** (P4.4) | any fitness | crowding, length | selection, crossover, mutation | N | D | premature convergence; cost |
| **Bagging** (P4.5) | that of the base learner | averaging | bootstrap | N | D | does not reduce bias |
| **Random forest** (P4.5) | entropy, Gini | random features | bootstrap, greedy | N | D | cannot extrapolate |
| **Stacking** (P4.5) | cross-validated loss | non-negative weights | two-level fit | N | D | leak from training predictions |
| **AdaBoost** (P4.6) | exponential | number of rounds | greedy, stage by stage | N | D | wrong labels get giant weights |
| **Gradient boosting** (P4.6) | any differentiable | shrinkage, depth, rounds | gradient descent in function space | N | D | overfits slowly and silently |
| **GAM** (P4.7) | exponential family | smoothness of each curve | backfitting | N | D | misses interactions |
| **MARS** (P4.7) | Gaussian | GCV pruning | greedy pairs of hinges | N | D | collinear hinges |

**Latent variables and unsupervised learning (Part 5)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **K-means** (P5.1) | squared distance | $K$ | alternation | P | G | round clusters only; local optimum |
| **Hierarchical clustering** (P5.1) | linkage | none | greedy merging | N | – | one bad merge stays for ever |
| **Spectral clustering** (P5.1) | normalized cut | $K$ | eigenvectors of the Laplacian | N | – | the choice of the graph |
| **Mixture of Gaussians** (P5.2) | mixture likelihood | Wishart, Dirichlet | EM | P | G | a component collapses on one point |
| **Mixture of experts** (P5.4) | conditional mixture | any | EM, SGD | P | D | one expert takes everything |
| **PCA** (P5.5) | reconstruction, squares | rank $k$ | SVD | P | G | variance is not relevance; units |
| **Probabilistic PCA, factor analysis** (P5.6) | Gaussian, latent Gaussian | Gaussian on $\mathbf z$ | closed form, EM | P | G | rotation is arbitrary |
| **CCA, PLS** (P5.6) | correlation of two views | ridge | SVD | P | – | finds correlation in noise if $D\gt N$ |
| **ICA** (P5.7) | non-Gaussian sources | sparse sources | FastICA, SGD | P | G | at most one Gaussian source |
| **Sparse coding** (P5.7) | Gaussian | Laplace on the code | alternate lasso and dictionary | P | G | inference is an optimization |
| **Kernel PCA** (P5.8) | squares in feature space | rank | $N\times N$ eigenproblem | N | – | no simple way back to the input |
| **Isomap, LLE, t-SNE** (P5.8) | distances, neighbours, KL | neighbourhood size | eigenvectors, SGD | N | – | sizes and gaps in the picture mean little |
| **Topic model, LDA** (P5.9) | multinomial mixture per document | Dirichlet | VI, collapsed Gibbs | P | G | topics need a human interpreter |
| **Matrix factorization** (P5.9) | Gaussian on the known entries | Gaussian | ALS, SGD | P | D | new users; ratings are not missing at random |
| **Dirichlet process mixture** (P5.10) | mixture | Chinese restaurant | Gibbs, VI | N | G | number of clusters grows with $\log N$ |

**Graphical models (Part 6)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **Bayesian network** (P6.1) | product of conditionals | Dirichlet | counting; variable elimination | P | G | treewidth; arrows are not causes |
| **Markov random field, Ising** (P6.2) | energy$/Z$ | potentials | IPF, pseudo-likelihood, MCMC | P | G | the partition function |
| **Hidden Markov model** (P6.4) | chain mixture | Dirichlet | forward–backward, Viterbi, EM | P | G | remembers only one discrete state |
| **Kalman filter** (P6.5) | linear Gaussian chain | Gaussian | closed-form recursion | P | G | nonlinear or multimodal worlds |
| **CRF** (P6.6) | conditional, normalized globally | Gaussian | L-BFGS, SGD with BP | P | D | inference inside every gradient step |
| **Structural SVM** (P6.6) | margin with task loss | Gaussian | cutting planes | P | D | needs an exact arg max |
| **Particle filter** (P6.9) | any chain | the dynamics | importance sampling, resampling | N | G | weights degenerate in high dimension |
| **Structure learning** (P6.11) | BIC, BDe | sparse graphs | greedy search, tests | P | G | equivalent graphs look the same |

**Neural networks (Parts 7 to 10)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **Multilayer network** (P7.3) | by output unit | weight decay, dropout | backprop and SGD | P | D | hungry for data; badly calibrated |
| **Mixture density network** (P7.8) | Gaussian mixture | weight decay | backprop | P | D | mode collapse, tiny variances |
| **Bayesian neural network** (P7.8) | any | Gaussian | Laplace, VI, HMC | P | D | cost; crude approximations |
| **Fine-tuned network** (P8.9) | by output unit | the pretrained weights | SGD, small rate | P | D | source too different from target |
| **Convnet** (P9.1–P9.3) | softmax | shared weights | backprop and SGD | P | D | rotation, texture, adversarial noise |
| **Residual network** (P9.4) | softmax | identity by default | SGD, batch norm | P | D | memory for activations |
| **YOLO** (P9.6) | classes, boxes, objectness | anchors | SGD, then NMS | P | D | small objects in one cell |
| **U-Net** (P9.7) | softmax per pixel, Dice | shared weights | SGD | P | D | rare classes of pixels |
| **Siamese net, triplet loss** (P9.8) | margin on distances | normalized codes | SGD, hard triplets | P | D | easy triplets teach nothing |
| **Style transfer** (P9.9) | content plus Gram matrices | total variation | gradient on the *pixels* | – | – | slow: one optimization per picture |
| **Recurrent network** (P10.1) | softmax per step | sharing over time | BPTT, clipping | P | D | vanishing gradients |
| **LSTM, GRU** (P10.3) | softmax per step | sharing, dropout | BPTT, clipping | P | D | sequential, cannot be parallelized |
| **$n$-gram model** (P10.5) | categorical | Dirichlet, Kneser–Ney | counting | P | G | unseen long contexts |
| **Word2vec, GloVe** (P10.5) | logistic with negatives; weighted squares | low dimension | SGD | P | – | one vector per word; social bias |
| **Encoder–decoder with attention** (P10.6, P10.7) | softmax per token | dropout, label smoothing | SGD; beam search | P | D | errors accumulate while decoding |
| **Transformer** (P10.9) | softmax per token | dropout, pretraining | Adam with warm-up | P | D or G | $n^2$ cost; invents facts fluently |
| **CTC speech model** (P10.8) | sum over alignments | a language model | forward–backward and SGD | P | D | frames are independent given the sound |

**Representation learning and generative models (Part 11)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **Autoencoder** (P11.2) | reconstruction | bottleneck, sparsity, slope | SGD | P | – | learns the identity |
| **Denoising autoencoder** (P11.2) | reconstruction of the clean input | the noise | SGD | P | G | one noise level sees one scale |
| **RBM** (P11.4) | energy$/Z$ | weight decay, sparsity | CD, persistent CD | P | G | bad chains, unknown likelihood |
| **Deep belief net, deep Boltzmann machine** (P11.6) | energy, bound | greedy layers | CD, mean field, fine-tuning | P | G | complicated; no longer needed for classifiers |
| **VAE** (P11.8) | ELBO | $\mathcal N(\mathbf 0,\mathbf I)$ on $\mathbf z$ | reparameterized SGD | P | G | blurred pictures; unused codes |
| **GAN** (P11.8) | a learned classifier | none | two-player SGD | P | G | mode collapse, oscillation |
| **Autoregressive net** (P11.8) | exact product of conditionals | sharing | SGD | P | G | slow sampling |

**Learning to act (Part 12)**

| Family (home) | Loss or likelihood | Prior or regularizer | Inference or optimizer | P/N | G/D | Typical failure |
|---|---|---|---|:-:|:-:|---|
| **Value and policy iteration** (P12.1) | Bellman error | discount | dynamic programming | – | – | the model must be known |
| **Q-learning, TD(λ)** (P12.2, P12.3) | squared TD error | discount, initial values | stochastic approximation | N | – | slow; every pair must be visited |
| **Deep Q-network, TD-Gammon** (P12.4) | squared TD error | replay, frozen target | semi-gradient SGD | P | – | may diverge |
| **Policy gradient** (P12.4) | minus expected return | entropy bonus, baseline | REINFORCE | P | – | enormous variance |
| **Bandits: UCB, Thompson** (P12.4) | regret | Beta, Gaussian | optimism, posterior samples | P | – | the world changes meanwhile |

Read it in three directions.

**Down the loss column.** The same five losses come back everywhere. A modern language model and the logistic regression from 1958 have the *same* entry. What changed in sixty years is the function that stands before the loss.

**Down the failure column.** There are only about six ways to die: *wrong assumption* (linear, independent, Gaussian, low rank), *local optimum*, *too much cost* ($N^3$, treewidth, partition function), *false confidence*, *the distribution moved*, and *nobody can see why*.

**Across the rows, looking for twins.** Here are the most beautiful ones.

| Twins | They differ only in |
|---|---|
| ridge regression, GP mean, kernel ridge, a neural network of infinite width | whether you look at weights, at functions, or at neurons (Problem 3) |
| PCA, linear autoencoder, probabilistic PCA with $\sigma\to0$ | eigenvectors, SGD, or EM |
| K-means and a mixture of Gaussians | temperature zero or one (P5.3) |
| LDA and logistic regression | whether $p(\mathbf x)$ is modelled (Problem 2) |
| HMM and Kalman filter | discrete or continuous state |
| HMM and CRF | normalized at each step, or once for the whole sequence |
| Viterbi, shortest path, value iteration | the meaning of "plus" and "times" (Problem 5) |
| SVM, logistic regression, AdaBoost | hinge, logistic or exponential loss on the *same* margin |
| softmax attention and Nadaraya–Watson | a learned or a fixed similarity (P10.7, P3.2) |
| LSTM cell and residual block | the same "+", once through time and once through depth (Problem 6) |
| TD(0) and contrastive divergence CD-1 | both cut a long chain after one step and pay with bias |

### Step 4 — Algorithmic recipe: how to read a new paper in ten minutes

> [!KEY]
> 1. Find the **loss**. Which likelihood is it? If it is none, what does its minimum estimate?
> 2. Find the **penalty** and everything that acts as one: stopping time, noise, sharing, pretraining.
> 3. Find the **family** of functions. Which inputs are treated *equally* by construction? That is the bias.
> 4. Find the **search**. Exact, convex, or hope?
> 5. Look up the twin in the table. What is *really* new, compared with it?
> 6. Ask for the **failure**. If the authors name none, think of an input for which the bet is false.

### Step 5 — Cross-book synthesis

Each of our books prefers one column. **Mitchell** orders everything by the *search* through a hypothesis space and by the bias. **Bishop** starts from the likelihood and the prior and never leaves them. **Murphy** has the longest list of rows. **Goodfellow** (§5.10) says it in one sentence: nearly all deep learning algorithms are a *dataset, a cost function, an optimization procedure and a model*, and one can replace each part without touching the others. **Nielsen** and **Ng** teach the fourth column with their hands. And **Bengio** asks for a column that is missing in our table: *does the model invent its own features?* For all rows above Part 7 the answer is mostly "no".

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **"Nonparametric means no parameters."** It means that their number grows with the data. A GP has a few hyperparameters and $N$ coefficients.
> - **"Generative is better because it knows more."** It also must be right about more. If $p(\mathbf x\mid y)$ is modelled wrongly, the classifier suffers (P2.9).
> - **"Every regularizer is a prior."** The sum over $\mathbf w$ must be finite, and the penalty must not look at the labels. Batch norm, and dropout in a deep net, are not simply priors.
> - **"Every loss is a likelihood."** We have just seen three that are not.

**Check yourself.**

> [!CHECKPOINT]
> **(a)** A colleague minimizes $\sum_i\lvert y_i-\mathbf w^\top\mathbf x_i\rvert+\lambda\lVert\mathbf w\rVert_2^2$. Name likelihood and prior. **(b)** Your loss is the sum $L=\frac12(y-f)^2+\lambda\lVert\mathbf w\rVert^2$ over one example each, noise variance $\sigma^2=0.5$ and $\lambda=0.1$. Which prior variance is this? **(c)** Answer the seven questions for the word2vec skip-gram with negative sampling. **(d)** Why does K-means have "false confidence" and a mixture of Gaussians less?
>
> *Answers.* **(a)** Laplace noise and a Gaussian prior: outliers in $y$ are tolerated, the weights are all small, and none is exactly zero. **(b)** The negative log posterior is $\frac{(y-f)^2}{2\sigma^2}+\frac{\lVert\mathbf w\rVert^2}{2\tau^2}$. Multiply by $\sigma^2$: $\lambda=\frac{\sigma^2}{2\tau^2}$, so $\tau^2=\frac{0.5}{0.2}=2.5$. **(c)** A bilinear log-odds model; logistic loss on true against random pairs; practically no explicit penalty, the small dimension does the work; SGD; parametric; it discriminates true pairs from noise; it fails for rare words, and for words with two meanings. **(d)** K-means gives each point to one cluster with "probability" 1, also in the middle between two centres. The mixture would say 50 to 50.

---

## P12.7 — Complete Coursera Quiz & Cross-Book Mastery Workbook

### Step 1 — Intuition

There are two ways to pass a quiz. You can remember the answer, or you can *rebuild* it. From outside they look the same. The difference shows on the day when somebody changes one number in the question.

So here is the rule of this module. **No answer counts because a key says so.** Our archive contains thirteen quizzes with the ticks of a former student, and sometimes with the comment of the course. I have checked every question from first principles, and looked at the screenshots wherever the typed text was incomplete. Nearly all keys are right. But in fifteen places the key, its explanation or the question itself is wrong, unclear or only half true, and these fifteen places teach more than the other hundred.

> [!INTUITION]
> A quiz question is a small crime scene. The right option is the suspect with an alibi that holds. But you have not solved the case before you can say, for each of the *other* suspects, **where exactly the alibi breaks**. Train this second skill. In real projects the wrong options are spoken aloud by confident colleagues.

### Step 2 — Visual mental model

Most distractors are built by one of six tricks. Learn the tricks, and the questions become transparent.

```
   TRICK                       EXAMPLE FROM THE QUIZZES       YOUR WEAPON

   1. right word, wrong gap    "high variance, because        write the chain of errors:
                               training error is above        human < train < dev < test
                               human error"
   2. right shape, one slip    W[l] is (n[l-1], n[l])         multiply the shapes through
   3. forgotten bias or depth  100 filters 5x5, RGB: 2600     (f*f*channels + 1) * filters
   4. necessary sold as        "looks real to the eye, so     find one counterexample
      sufficient               it IS the real distribution"
   5. true sentence,           "transfer learning" as the     ask: does it answer
      other question           meaning of parameter sharing   THIS question?
   6. always / never / only    "deeper nets almost always     test the extreme case
                               have lower training error"
```

### Step 3 — Full development: the thirteen quizzes

How to use the tables. Cover the two right columns with a sheet of paper. Answer, *with a reason*. Then uncover. A tag such as **E4** points to the list of errata at the end of this step.

*(Not in our archive: the three quizzes of Course 2 and the quiz of Course 5, week 4. Their subjects are examined in Parts 8 and 10.)*

#### 7.1 Course 1, week 1 — Introduction to deep learning (home: Part 7)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | "AI is the new electricity" means … | it transforms many industries, as electricity did 100 years ago | The analogy is about *effect on society*. Smart grids, devices at home and "computers need electricity" take the word literally (trick 5) |
| 2 | Why did deep learning take off recently? **E1** | much more data; much more computing power; big improvements in applications | "A brand new field" is false: the perceptron is from 1958, backprop from the 1980s (P7.1) |
| 3 | The cycle idea → code → experiment | trying ideas quickly helps; faster computers help; better *algorithms* help, too | A bigger data set is not faster to train on. An example for the third: sigmoid → ReLU made training faster on the *same* hardware |
| 4 | An experienced engineer finds a good model at the first try | False | The best hyperparameters depend on the data (P8.7). Experience improves the *first guess*, not the need to measure |
| 5 | Which plot is ReLU? | flat at 0, then the line $a=z$ | The others were tanh (from $-1$ to $1$), sigmoid (from $0$ to $1$) and leaky ReLU (a small slope on the left) |
| 6 | Cat images are "structured" data, since they are arrays | False | *Structured* means that each column has a meaning of its own ("age", "price"). Pixel 1017 has none |
| 7 | City statistics are "unstructured", since they come from several sources | False | The source does not matter. Population and GDP are named columns: a table |
| 8 | Why an RNN for translation? | trainable as supervised learning on sentence pairs; input and output are sequences | "Strictly more powerful than a CNN" has no meaning without a task. The word *recurrent* has nothing to do with the work cycle of question 3 |
| 9 | The axes of Ng's famous plot | $x$: amount of data; $y$: performance | The *size* of the model is not an axis. It is the label of each curve |
| 10 | What follows from the plot? | more data, or a bigger network, generally does not hurt and may help | See the remark below |

**Question 10 needs its small print.** "Does not hurt" is a statement about the *right* half of the plot, and about networks that are regularized (P8.2). On the left, with few examples, the order of the curves is open, and there a good feature or a Gaussian process beats every large network (P12.5). You may test it in our own numbers: in Block 10 logistic regression won the world *line* at $n=100$ and at $n=2000$.

#### 7.2 Course 1, week 2 — Neural network basics (home: Part 7)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | What does a neuron compute? | a linear function $z=\mathbf w^\top\mathbf x+b$, then an activation | The reverse order (activation first) would end in an unbounded number. Without activation the whole network is one linear map (P7.3) |
| 2 | The logistic loss | $-\left[y\log\hat y+(1-y)\log(1-\hat y)\right]$ | It is minus the log-likelihood of a Bernoulli variable (P12.6). $(y-\hat y)^2$ and $\lvert y-\hat y\rvert$ assume other noise, and with a sigmoid they are not convex in $\mathbf w$. $\max(0,y-\hat y)$ does not punish a false alarm at all: for $y=0$ it is always 0 |
| 3 | `img` is $(32,32,3)$; make a column | `img.reshape((32*32*3, 1))` | One column has the shape $(3072,1)$. `(32*32, 3)` is a matrix |
| 4 | $(2,3)+(2,1)$ | $(2,3)$ | Broadcasting: an axis of length 1 is copied |
| 5 | $(4,3)*(3,2)$ | error | `*` works entry by entry: $4\ne3$, and neither is 1. With `np.dot` it would be $(4,2)$: this is the trap |
| 6 | Shape of $\mathbf X$ | $(n_x,m)$ | One example = one **column** |
| 7 | `np.dot` of $(12288,150)$ and $(150,45)$ | $(12288,45)$ | The inner sizes must agree and disappear |
| 8 | `c[i][j] = a[i][j] + b[j]`, $\mathbf a$ is $(3,4)$, $\mathbf b$ is $(4,1)$ | `c = a + b.T` | `b.T` is $(1,4)$ and is copied down the 3 rows. `a + b` fails, $(3,4)$ against $(4,1)$. And `a.T + b` *runs* and gives $(4,3)$: all numbers right, but transposed. No error message will warn you! |
| 9 | $(3,3)*(3,1)$ | $(3,3)$, entry by entry | It scales the *rows* of $\mathbf a$. It is no matrix product, which would give $(3,1)$ |
| 10 | $u=ab,\ v=ac,\ w=b+c,\ J=u+v-w$ | $J=(a-1)(b+c)$ | $ab+ac-(b+c)$, take out $(b+c)$ |

Use question 10 for one minute of backprop (P7.4): $\partial J/\partial a=b+c$, and $\partial J/\partial b=a-1$, where the $a$ comes along the path through $u$ and the $-1$ along the path through $w$. *Add over paths, multiply along them.*

#### 7.3 Course 1, week 3 — Shallow neural networks (homes: Parts 7 and 8)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Notation | $\mathbf X$ has examples in columns; $a^{[2]}_4$ is neuron 4 of layer 2; $\mathbf a^{[2](12)}$ is layer 2 for example 12 | Square bracket: layer. Round bracket: example. Lower index: neuron. Every false option exchanges two of them |
| 2 | tanh is usually better than sigmoid in hidden layers | True | Its output has a mean near zero. If all inputs of a unit are positive, all its weight gradients have the *same sign*, and the path must zigzag (P7.3) |
| 3 | Forward step of layer $l$ | $\mathbf Z^{[l]}=\mathbf W^{[l]}\mathbf A^{[l-1]}+\mathbf b^{[l]}$, $\ \mathbf A^{[l]}=g^{[l]}(\mathbf Z^{[l]})$ | Everything that belongs to layer $l$ carries $l$; only the *input* carries $l-1$ |
| 4 | Output unit for cucumber or melon | sigmoid | It is the $p$ of a Bernoulli variable. ReLU gives values above 1. tanh gives $(-1,1)$; possible after rescaling, but why? |
| 5 | `np.sum(A, axis=1, keepdims=True)`, $\mathbf A$ is $(4,3)$ | $(4,1)$ | Axis 1 (the columns) is summed away. Without `keepdims` you get `(4,)`, which broadcasts as a *row* and makes silent mistakes |
| 6 | All weights and biases start at zero | the neurons of a layer compute the same, and go on doing so forever | See the experiment below: the truth is even worse |
| 7 | Logistic regression must start with random weights, too | False. **E2** | There is only one unit, so there is no symmetry to break. And the loss is convex: each start leads to the same minimum (P2.6) |
| 8 | tanh network, weights `randn * 1000` | inputs of tanh huge, gradients near 0, slow learning | $1-\tanh^2(z)\approx0$. "Gradients become large" looks only at $\mathbf W$ and forgets the factor $g'$ |
| 9 | Shapes for 2 inputs, 4 hidden units, 1 output | $\mathbf W^{[1]}:(4,2)$, $\mathbf b^{[1]}:(4,1)$, $\mathbf W^{[2]}:(1,4)$, $\mathbf b^{[2]}:(1,1)$ | (to, from). The distractors are the transposes |
| 10 | $\mathbf Z^{[1]}$ and $\mathbf A^{[1]}$ | $(4,m)$ | One column for each example |

> [!COURSERA]
> **Question 6, what the key does not say.** "Every neuron will compute the same thing" sounds as if the network still learned *something*, like one wide neuron. Look at Block 11 below. With **tanh** or **ReLU** and everything at zero, all hidden activations are 0, so the gradient of $\mathbf W^{[2]}$ is 0. And $\mathbf W^{[2]}=0$, so no error flows back to $\mathbf W^{[1]}$. *Nothing* moves, except the output bias. The network learns the share of the positive class, and that is the end. Only with **sigmoid** hidden units (activation $\frac12$ at zero) do the weights move, and then all hidden units move together.

#### 7.4 Course 1, week 4 — Key concepts on deep neural networks (home: Part 7)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | What is the "cache" for? | it carries values of the forward pass to the backward pass | The chain rule needs $\mathbf A^{[l-1]}$ and $\mathbf Z^{[l]}$ again. It does not store costs or hyperparameters, and nothing flows from backward to forward |
| 2 | Which are hyperparameters? | $\alpha$, number of iterations, $L$, $n^{[l]}$ | They are fixed *before* gradient descent. $\mathbf W,\mathbf b$ are parameters; activations are neither, they change with each example |
| 3 | Deeper layers compute … | more complex features | Edges → parts → faces. Each layer composes the features of the one before |
| 4 | Vectorization removes the loop over the *layers* | False | It removes the loop over *examples*. Layer $l$ needs the finished result of layer $l-1$ |
| 5 | A loop that initializes all parameters | `range(1, len(layer_dims))`, $\mathbf W$: `(layer_dims[l], layer_dims[l-1])`, $\mathbf b$: `(layer_dims[l], 1)`. **E3** | `len(layer_dims)/2` stops in the middle. Exchanged sizes give the transpose |
| 6 | Three hidden layers and one output: $L=?$ | $L=4$, with 3 hidden layers | The input is layer 0 and is not counted |
| 7 | The backward function needs to know the activation | True | $\mathrm d\mathbf Z=\mathrm d\mathbf A\odot g'(\mathbf Z)$ |
| 8 | There are functions that need exponentially larger *shallow* circuits | True | Parity: a depth-2 circuit of AND and OR needs $2^{d-1}$ AND gates, a tree of XORs only $d-1$ XOR units (P7.7). The gap depends on the *kind of gate*: see Problem 9 |
| 9 | Shapes for 4 inputs, layers 4, 3, 1 | $(4,4),(4,1)$; $(3,4),(3,1)$; $(1,3),(1,1)$ | (to, from) |
| 10 | Shape of $\mathbf W^{[l]}$ | $(n^{[l]},n^{[l-1]})$ | The product $\mathbf W^{[l]}\mathbf A^{[l-1]}$ must be $(n^{[l]},m)$ |

#### 7.5 Course 3, week 1 — Bird recognition in Peacetopia (home: P8.8)

*The story.* A city is afraid of birds. You have 10 000 000 labelled pictures from its security cameras and must raise an alarm when a bird flies by. The city wants high accuracy, at most 10 seconds per picture and at most 10 MB of memory.

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Three metrics slow the team down | True | Two models can each win on one metric. Then people discuss, and do not iterate |
| 2 | Which model? | 98%, 9 s, 9 MB | 99% needs 13 s and is *forbidden*. Inside the limits only accuracy counts; 1 second instead of 9 earns nothing |
| 3 | Kinds of metrics | accuracy optimizing; time and memory satisficing | One may optimize only one thing; the others become constraints |
| 4 | Split of 10 million | 9 500 000 / 250 000 / 250 000 | At an error of 2% the standard error with 250 000 pictures is $0.03$ points. That is enough. Three million pictures in dev are three million that nobody learns from |
| 5 | Citizens send 1 000 000 different pictures: they must not enter *training* | False (they may) | A training set may differ from dev and test. Then measure it with a train-dev set |
| 6 | But why not into the *test* set? | test would no longer be the camera pictures you care about; dev and test would differ | "Evaluation becomes slow" is not the problem. "The mapping $x\to y$ is inconsistent" is false: a bird is a bird in both |
| 7 | Train 4.0%, dev 4.5%: train a bigger network? | impossible to say | The 4.0% may be all avoidable, or not at all. Without the human error you cannot split it |
| 8 | Errors 0.3, 0.5, 1.0, 1.2%: what is "human level" as a proxy for Bayes? | 0.3%, the best expert. **E4** | Bayes error is at most the error of *anybody*. So take the smallest, never an average |
| 9 | Can a learner beat humans? And Bayes? | humans yes, Bayes never | By definition nobody beats the Bayes error |
| 10 | Human 0.1, train 2.0, dev 2.1: two things to try | bigger model; *less* regularization | Gap 1 is $1.9$, gap 2 is $0.1$: bias. More data and more regularization attack the wrong gap (trick 1) |
| 11 | … and test 7.0 | key: you overfitted the dev set; get a bigger dev set. **E5** | The right *reflex*, but not with these numbers. See below |
| 12 | Human 0.10, train 0.05, dev 0.05 | avoidable bias is now hard to measure; if the estimate is reliable, Bayes $\le0.05$ | "Impossible, so it is noise" contradicts question 9. "Only 0.09 points to go" assumes that zero is reachable |
| 13 | You have the better accuracy, the rival fewer missed birds, and the city likes the rival | define a new metric, then tune to it | Metric and wish disagree, so the metric is wrong. The false negative rate *alone* is a trap: "always alarm" has 0%. "Look at both" means two metrics, see question 1 |
| 14 | A new bird species arrives; you have 1000 pictures of it | first a new dev/test set and metric with the new species | Move the target first. Put the 1000 into 9.5 million training pictures and nobody will see whether anything improved |
| 15 | 100 million cat pictures, two weeks of training | two weeks limit your iterations; faster computers help; with 10 million you could run about 10 times more experiments | "Take the bird model without iterating" is question 4 of week 1 again |

> [!PITFALL]
> **Peacetopia, question 11: luck cannot do this.** The story says that dev and test each have 250 000 pictures *from the same cameras*. Choose the best of $M$ models on the dev set. By Hoeffding (P1.12) the dev error of each model is, with probability 95%, within $\sqrt{\ln(2M/0.05)/(2n)}$ of its true error. For *one million* models this is $0.59$ points. The observed gap is $4.9$.
>
> So a team that only *selected* on the dev set did not overfit it. Something else has happened: the two sets do not have the same distribution after all, or dev pictures have leaked into the training set. In real life, do not buy a bigger dev set here. **Look at the test errors**, and find out in what they differ from the dev pictures.

In the exam room, tick the two options of the key. They are the lesson that Ng wants to teach, and with a dev set of 500 pictures he would be right: then the same bound allows a gap of $13$ points.

#### 7.6 Course 3, week 2 — Autonomous driving (home: P8.8 and P8.9)

*The story.* Your car must detect five things in a picture: stop sign, pedestrian crossing, construction ahead, red light, green light. Several can appear at once. You have 100 000 pictures from the car's camera and 900 000 from the internet.

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | The first thing to do | train a simple model in a few days and look at its mistakes | The other options (more data, human level, internet data) may all be useful. You do not know *which* before you have seen errors |
| 2 | Softmax output, because it is multi-task | False | Softmax says "exactly one of five". Here we need five sigmoids, five independent yes/no questions |
| 3 | Which pictures do you inspect? | 500 *with errors* | Correct ones teach little. The share of a category is known to about $\pm2$ points with 500; 10 000 cost days |
| 4 | Labels with "?" make an example useless | False | Sum the loss only over the known entries. In the language of P12.6: the unknown factors of the likelihood are simply left out |
| 5 | Splitting 100 000 + 900 000 | train: all internet pictures and 80 000 from the car; dev and test: 10 000 car pictures each | After mixing and shuffling, nine of ten dev pictures would come from the internet, and you would aim at the wrong target. With only 20 000 car pictures in training you waste the best ones |
| 6 | Human 0.5, train 8.8, train-dev 9.1, dev 14.3, test 14.8 | large avoidable bias ($8.3$) *and* data mismatch ($5.2$) | Variance is only $0.3$. "Variance, because training is above human" names the wrong gap. Dev and test are close, so nothing is overfitted to dev |
| 7 | "So the training pictures are easier", says a friend | impossible to say | The network is better *where it was trained*. Measure the human error on both sets, then you know |
| 8 | 8.0 of 14.3 points are fog: is fog the top priority? | not automatically. **E6** | 8.0 is the *ceiling* of the gain. Priority = gain $\times$ probability of success $/$ cost. "Synthesizing fog is always cheaper" is a claim without evidence |
| 9 | 2.2 points are raindrops: what can a better wiper bring? | at most about 2.2 | Perfect repair of a category removes at most this category |
| 10 | Adding 1000 pictures of fog to clean pictures | key: fine, as long as it looks real to a human. **E7** | The best of three bad options. See below |
| 11 | You correct wrong labels in the dev set | correct the test set as well; the training set need not be corrected. **E8** | Dev and test must keep the same distribution. Deep networks survive *random* label errors in training, but not systematic ones |
| 12 | A colleague needs yellow lights and has few pictures | pretrain on your data, fine-tune on hers | Same input, related task, much data at the source: all three conditions of transfer (P8.9). "Randomly drop your data to equal size" throws knowledge away |
| 13 | Another one wants to recognize sirens by microphone | neither transfer nor multi-task | The input is another one: sound, not pictures. Low-level features of roads do not help |
| 14 | "First find the lamp, then its colour" is the more end-to-end way | False | End-to-end means one learned map from $x$ to $y$ *without* hand-made steps in between |
| 15 | End-to-end is better when you have … | a large training set | With few data the two-step way wins, because each step is easier and knowledge is built in |

> [!PITFALL]
> **Autonomous driving, question 10.** The key says: if synthetic fog looks realistic to the human eye, *"you can be confident"* that it has the distribution of real fog. This is trick 4. Ng's own lecture of the same week warns of the opposite. Mix 10 000 hours of speech with the same *one* hour of car noise: every second sounds perfect, and the network learns this one hour by heart. Likewise a thousand fog pictures cover a tiny part of all fog, and no single composed picture will show it to you.
>
> "Looks real" is a test of each *single* picture. "Same distribution" is a statement about the *whole set*. The first is necessary for usefulness, more or less; it is not sufficient. Of the three options offered it remains the least wrong, since the other two are clearly false: realistic extra pictures do not create avoidable bias, and there *is* a risk of overfitting to 1000 fogs, however many clean pictures you use.

Now we let the computer be the referee for Courses 1 and 3.

```python
# Block 11 — Checking the quizzes of Courses 1 and 3
import numpy as np
from math import log, sqrt
# C1 W3: what can learn from an all-zero start?
rng = np.random.default_rng(0); m = 9
X = rng.normal(size=(2, m)); Y = (rng.random((1, m)) < .5) * 1.
sig = lambda z: 1 / (1 + np.exp(-z)); add = lambda M: M.mean(1, keepdims=True)
print("logistic regression at w = 0: output", sig(0.), " gradient",
      ((sig(0 * X[:1]) - Y) @ X.T / m).round(3))
def train(g, dg):                                    # 3 hidden units, 50 steps from zero
    W1, b1, W2, b2 = np.zeros((3, 2)), np.zeros((3, 1)), np.zeros((1, 3)), np.zeros((1, 1))
    for _ in range(50):
        Z = W1 @ X + b1; A = g(Z); d2 = sig(W2 @ A + b2) - Y; d1 = W2.T @ d2 * dg(Z)
        W2 -= d2 @ A.T / m; b2 -= add(d2); W1 -= d1 @ X.T / m; b1 -= add(d1)
    return abs(W1).max() > 1e-6, np.ptp(W1, axis=0).max() > 1e-12, abs(b2).max() > 1e-6
for name, g, dg in [("tanh", np.tanh, lambda z: 1 - np.tanh(z)**2),
                    ("ReLU", lambda z: np.maximum(z, 0), lambda z: 1. * (z > 0)),
                    ("sigmoid", sig, lambda z: sig(z) * (1 - sig(z)))]:
    w, d, b = train(g, dg)
    print(f"{name:8s} W1 moved: {w!s:5}  hidden units differ: {d!s:5}"
          f"  output bias moved: {b}")
# C3 W1, Peacetopia: how large can luck be with 250,000 dev and 250,000 test pictures?
n = 250000; se = lambda p: f"{100 * sqrt(p * (1 - p) / n):.4f} points"
print("standard error of a 7.0% test error:", se(.07))
print("Hoeffding, best of a million models:",
      f"{100 * sqrt(log(2 * 1e6 / .05) / (2 * n)):.2f} points;  observed gap 4.9")
print("0.05% of 250,000 pictures =", round(.0005 * n), "mistakes, standard error",
      se(.0005))
```

```text
logistic regression at w = 0: output 0.5  gradient [[-0.07   0.122]]
tanh     W1 moved: False  hidden units differ: False  output bias moved: True
ReLU     W1 moved: False  hidden units differ: False  output bias moved: True
sigmoid  W1 moved: True   hidden units differ: False  output bias moved: True
standard error of a 7.0% test error: 0.0510 points
Hoeffding, best of a million models: 0.59 points;  observed gap 4.9
0.05% of 250,000 pictures = 125 mistakes, standard error 0.0045 points
```

The last line belongs to Peacetopia, question 12. An error of 0.05% on 250 000 pictures means 125 mistakes, give or take 11. So the condition "if the set is big enough" is satisfied: with 95% confidence the true error is below $0.058\%$, and therefore the Bayes error as well.

#### 7.7 Course 4, week 1 — The basics of ConvNets (home: P9.1)

The archive mixes two versions of this quiz. I keep its numbering; the missing numbers are empty there, too.

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Filter with positive numbers on the left, negative on the right | vertical edges | It compares left with right, so it answers where brightness changes *horizontally*, and that is a vertical edge. On a constant picture its sum is 0 |
| 2 | $300\times300$ RGB, 100 dense units | $27\,000\,100$ | $300\cdot300\cdot3\cdot100$ weights $+\,100$ biases. $9\,000\,100$ forgets the colours |
| 3 | The same picture, 100 filters $5\times5$ | $7600$ | $(5\cdot5\cdot3+1)\cdot100$. $2600$ forgets the colours, $7500$ the biases. And the size 300 appears nowhere |
| 4 | $63\times63\times16$, 32 filters $7\times7$, stride 2 | $29\times29\times32$ | $\lfloor(63-7)/2\rfloor+1=29$. Channels out = number of filters |
| 5 | $15\times15\times8$ with pad 2 | $19\times19\times8$ | Both sides of height and width, never the channels |
| 6 | "Same" padding for $7\times7$, stride 1 | 3 | $(f-1)/2$ |
| 7 | $32\times32\times16$, max pool $f=2$, $s=2$ | $16\times16\times16$ | Pooling works on each channel alone, so 16 stays |
| 8 | No parameters, so pooling does not affect backprop | False | It has no gradient *of its own*, but the error must pass *through* it: to the winner (max), or divided equally (average) |
| 9 | Parameter sharing | fewer parameters, thus less overfitting; one detector is used at all positions | Transfer learning shares between *tasks* (trick 5). "Sets weights to zero" is $L_1$ |
| 10 | Sparsity of connections | each output depends on few inputs | *Each filter sees all channels* is true, but it is the part that is *not* sparse |
| 11 | $256\times256$ grey, 128 filters $3\times3$ | $1280$ | $(9+1)\cdot128$ |
| 13 | $127\times127\times16$, 32 filters $5\times5$, stride 2 | $62\times62\times32$ | $\lfloor122/2\rfloor+1=62$ |
| 15 | $31\times31\times32$ with pad 1 | $33\times33\times32$ | as in 5 |
| 17 | Hyperparameters of pooling | stride; max or average | And the window size $f$. There is nothing to learn |
| 19 | Benefits of convolutional layers | fewer parameters. **E9** | Sharing and sparsity, and equivariance: a shifted input gives a shifted output |
| 20 | On which pixels does one output value depend? | on the square under the filter | The **receptive field**: $f\times f$ after one layer, larger after each further one (P9.1) |

#### 7.8 Course 4, week 2 — Deep convolutional models (home: P9.4)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Going deeper in a ConvNet | $n_H,n_W$ fall, $n_C$ rises | From "what is exactly here?" to "what kind of thing is somewhere here?" |
| 2 | Typical patterns | several CONV, then POOL; FC at the end | Two POOL layers in a row only throw away. FC at the start would cost millions of weights and destroy the geometry |
| 3 | Deep networks use "valid" convolutions, and only pooling shrinks | False | They use **"same"** convolutions. With "valid", every $3\times3$ layer would eat two pixels |
| 4 | Deeper *plain* networks almost always have a lower training error | False | In theory they could copy. In practice SGD does not find it: the degradation problem |
| 5 | $\mathbf a^{[l+2]}=g(\mathbf W^{[l+2]}g(\cdots)+\mathbf b^{[l+2]}+\_\_)+\_\_$ | $\mathbf a^{[l]}$ and $0$ | The shortcut enters *before* the last activation |
| 6 | Residual networks | gradients flow better; the identity is easy to learn | The shortcut computes *nothing*, so it is not "complex". $L$ layers have about $L/2$ shortcuts. About $L^2/2$ is a DenseNet |
| 7 | One $1\times1$ filter on $64\times64\times16$ | 17 | 16 channels and a bias |
| 8 | What shrinks what? | $1\times1$ conv: only $n_C$; pooling: only $n_H,n_W$ | Two tools, two directions |
| 9 | Inception | combines $1\times1,3\times3,5\times5$ and pooling; $1\times1$ first, to reduce the volume | "Deeper never hurts training" is question 4. And all branches are always *there*; dropout draws them by lot |
| 10 | Why open-source models? | a working implementation; pretrained weights | Many crops at test time win competitions but are too slow for products. A classifier does not augment data |
| 11 | MobileNet v2 bottleneck with 5 channels in, 30 after expansion, 20 out | $W=5,\ Y=30,\ Z=20$ | The picture is missing in the archive; this is my reading. Without biases: $5\cdot30+3\cdot3\cdot30+30\cdot20=1020$ weights |
| 12 | Depthwise separable convolution | cheaper; depthwise plus pointwise | Cost ratio $\frac1{n_C'}+\frac1{f^2}$: Problem 8 |
| 15 | Inception, second version | the two statements of 9. **E10** | |
| 16 | Bottleneck, $64\times64\times16$, expansion 32, projection 16: the depthwise step | in and out $64\times64\times32$ | It works *inside* the expanded space and changes no number of channels |
| 17 | Depthwise separable convolution, in detail | two steps; each depthwise filter sees one channel; $n_C$ filters $f\times f$; output $n_{out}\times n_{out}\times n_C'$ | All four are true. The mixing of channels happens only in the $1\times1$ step |
| 18 | Small training set | take a network trained on much data, freeze it, train a new softmax | With more data, unfreeze the last layers (P9.5) |
| 20 | A $1\times1$ convolution is multiplication by one number | False | Only for *one* input channel. Otherwise it is a dense layer over the channels, at each pixel |
| 22 | Add a residual block at the end | performance does not suffer: the block can easily be the identity | Strictly: it does not *have to* suffer. Optimization gives no guarantee |
| 24 | Which term is the shortcut? | the added $\mathbf a^{[l]}$ | |
| 26 | ResNets were invented because deep networks *overfit* | False | They *under*fit: the **training** error of deep plain networks was higher |

#### 7.9 Course 4, week 3 — Detection algorithms (homes: P9.6, P9.7)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Label of a picture with one car, $\mathbf y=[p_c,b_x,b_y,b_h,b_w,c_1,c_2,c_3]$ | $[1,0.3,0.7,0.3,0.3,0,1,0]$. **E11** | $p_c=1$, and the one stands at $c_2$ (car). The option with $c_1=1$ calls the car a pedestrian |
| 2 | An empty road | $[0,?,?,?,?,?,?,?]$ | With $p_c=0$ the loss looks at nothing else |
| 3 | Round cans of constant size | a logistic unit, $b_x$, $b_y$ | The size is known, so do not predict it |
| 4 | $N$ landmarks on a face | $2N$ outputs | $x$ and $y$ for each. No $p_c$: there is always exactly one face |
| 5 | Bounding boxes are not needed for training | False | The box is a part of the label. No label, no loss |
| 6 | Sliding windows: a larger stride raises accuracy and lowers cost | False | It lowers the cost, yes, but it also lowers the accuracy: you jump over the best position |
| 7 | YOLO: only the cell with the midpoint is responsible | True | Otherwise nine cells would shout "car" |
| 8 | IoU of a $2\times2$ and a $2\times3$ box, overlap $1\times1$ | $1/9$ | $1/(4+6-1)$. $1/10$ counts the overlap twice |
| 9 | Non-max suppression: drop $p\le0.4$, IoU limit 0.5 | 5 boxes | See below |
| 10 | YOLO, grid $19\times19$, 20 classes, 5 anchors | $19\times19\times(5\cdot25)$ | For each anchor $5+20$ numbers |
| 11 | The best output for the cans is $[p_c,b_x,b_y,b_h,b_w,c_1]$ | False | as in 3; and $c_1$ says the same as $p_c$ |
| 13 | $N$ landmarks: shape of $\hat{\mathbf y}^{(i)}$ | $(2N,1)$ | as in 4 |
| 14 | Semantic segmentation knows only 0 and 1 | False | Softmax over $K$ classes at each pixel |
| 16 | Transposed convolution, $f=3$, $p=1$, $s=2$: three missing numbers | $X=2,\ Y=-6,\ Z=-4$. **E12** | See below |
| 18, 19 | The output of a U-Net is always $h\times w\times c$; always $h\times w$ | False, False | $h\times w\times K$, with $K$ = number of *classes*, not of input channels |
| 20 | Anchor boxes | an object goes to the cell of its midpoint, and there to the anchor with the highest IoU | |
| 23 | Marking each pixel of a tumour is *localization* | False | Localization draws a box. This is segmentation |
| 26 | With anchors we no longer need $b_x,b_y,b_h,b_w$ | False | The anchor is only a starting shape. The network still says how to shift and stretch it |

**Question 9, step by step.** Seven boxes: tree 0.46, tree 0.74, car 0.62, car 0.73, car 0.26, motorcycle 0.58, pedestrian 0.98. (1) The car with 0.26 is below the limit and disappears. (2) Suppression runs *for each class separately*. Of the two boxes around the same car, the weaker one overlaps the better one with IoU $0.69>0.5$ and goes. (3) The two tree boxes overlap, too, but how much? I measured them in the picture: $0.37$. Below 0.5, so both stay. Result: two trees, one car, motorcycle, pedestrian. **Five.** If your eye said "the trees overlap a lot, so four", you have learned why we compute.

**Question 16, step by step.** Input $\begin{pmatrix}1&2\\3&4\end{pmatrix}$, and a filter with three equal rows $(1,0,-1)$. Each input value is a *stamp*: it multiplies the whole filter, and the stamp moves by the stride 2. Overlapping ink is added. In each row of the sheet the two stamps of the input row $(x_1,x_2)$ give $(x_1,\,0,\,x_2-x_1,\,0,\,-x_2)$. Vertically, the stamps of both input rows overlap in the middle row of the sheet, where $1+3$ and $2+4$ are added. Then cut off one line on each side. You see the result in the output below.

```python
# Block 12 — Checking the quizzes of Course 4
import numpy as np
out = lambda n, f, p=0, s=1: (n + 2 * p - f) // s + 1
print("W1  dense layer on 300x300x3, 100 units:", 300 * 300 * 3 * 100 + 100,
      "  100 filters 5x5x3:", 100 * (5 * 5 * 3 + 1))
print("    63,f7,s2 ->", out(63, 7, 0, 2), " 15,pad2 ->", 15 + 4, " same padding f7 ->",
      (7 - 1) // 2, " pool 32,f2,s2 ->", out(32, 2, 0, 2), " 64,f3 ->", out(64, 3))

def iou(a, b):                                       # boxes as (x1, y1, x2, y2)
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return w * h / (area(a) + area(b) - w * h)
print("W3  IoU of a 2x2 and a 2x3 box sharing one unit:",
      round(iou((0, 0, 2, 2), (1, 1, 3, 4)), 4), "= 1/9")
trees = (641, 66, 1088, 599), (860, 140, 1067, 567)  # pixel boxes measured in the picture
cars = (400, 652, 822, 884), (374, 682, 797, 913)
print("    IoU of the two trees", round(iou(*trees), 2),
      " of the two cars", round(iou(*cars), 2))

def transpose_conv(x, k, s, p, extra=0):         # stamp the filter, add overlaps, crop p
    n, f = len(x), len(k); full = np.zeros(((n - 1) * s + f + extra,) * 2)
    for i in range(n):
        for j in range(n): full[i * s:i * s + f, j * s:j * s + f] += x[i, j] * k
    return full[p:len(full) - p, p:len(full) - p].astype(int)
x, k = np.array([[1, 2], [3, 4]]), np.array([[1, 0, -1]] * 3)
print("    transpose conv f3 p1 s2, standard:", transpose_conv(x, k, 2, 1).tolist())
print("    with one extra row and column:")
print(transpose_conv(x, k, 2, 1, 1))
```

```text
W1  dense layer on 300x300x3, 100 units: 27000100   100 filters 5x5x3: 7600
    63,f7,s2 -> 29  15,pad2 -> 19  same padding f7 -> 3  pool 32,f2,s2 -> 16  64,f3 -> 62
W3  IoU of a 2x2 and a 2x3 box sharing one unit: 0.1111 = 1/9
    IoU of the two trees 0.37  of the two cars 0.69
    transpose conv f3 p1 s2, standard: [[0, 1, 0], [0, 2, 0], [0, 1, 0]]
    with one extra row and column:
[[ 0  1  0 -2]
 [ 0  2  0 -6]
 [ 0  1  0 -4]
 [ 0  1  0 -4]]
```

#### 7.10 Course 4, week 4 — Face recognition and style transfer (homes: P9.8, P9.9)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Verification is 1 to 1, recognition is 1 to $K$ | True | If one comparison is wrong in 1% of the cases, $K=100$ of them go wrong in about 63% |
| 2 | Why learn a distance $d(img_1,img_2)$? | a new person needs only *one* picture; it is a one-shot problem | A softmax over employees must be retrained for each new colleague |
| 3 | 100 000 pictures of 100 000 persons are a good training set | False | The triplet loss needs a *positive*: a second picture of the same person |
| 4 | Triplet loss | $\max(\lVert f(A)-f(P)\rVert^2-\lVert f(A)-f(N)\rVert^2+\alpha,\ 0)$ | Small when $P$ is near and $N$ is far. With $-\alpha$ the constant code $f=\mathbf 0$ would have zero loss |
| 5 | Both halves of a Siamese network have the same parameters | True | Otherwise the two codes live in different spaces, and their distance means nothing |
| 6 | A cat neuron is found in layer 4 rather than in layer 1 | True | Layer 1 sees a few pixels: edges and colours |
| 7 | Style transfer is supervised learning with two inputs | False | There is no target picture. One optimizes *one* picture |
| 8 | The style matrix measures how channels vary together | True | It is $\sum a_ka_{k'}$ without subtracting the mean, so "correlate" in Ng's loose sense (P9.9) |
| 9 | What is updated in each step? | the pixels of $G$ | The network is frozen and only *measures* |
| 10 | $32^3$ with 16 channels, 32 filters $3^3$ | $30\times30\times30\times32$ | as in 2D. The filter also has depth 16 |
| 11 | $64^3$ with 3 channels, 16 filters $4^3$, no padding, stride 2 | $31\times31\times31\times16$ | $\lfloor60/2\rfloor+1$. The archive writes "size 2"; it must be the *stride* |
| 12 | Which gradient does style transfer use? | key: $dW/dG$. **E13** | $\partial J/\partial G$. The weights do not depend on $G$ |
| 13 | The cost | $J_{content}(C,G)$ and $J_{style}(S,G)$ | Nobody compares $C$ with $S$ |
| 14 | The triplet loss is larger when … | $f(A)$ is closer to $f(N)$ than to $f(P)$ | |
| 15 | Work group with changing members | learn $d(img_1,img_2)$; one-shot | as in 2 |
| 16 | Recognition needs $K$ comparisons | True | But only *one* forward pass: the $K$ codes are stored |
| 18 | For this one must train with the *members* of the group | False | Train on any people, with several pictures each. The distance then works for strangers |
| 20, 22, 24 | repeat 5, 9 and 8 | True | |

#### 7.11 Course 5, week 1 — Recurrent neural networks (homes: P10.1 to P10.4)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | Word $j$ of sentence $i$ | $x^{(i)\langle j\rangle}$ | round: example, angle: time |
| 2 | One output directly above each input | $T_x=T_y$ | e.g. names in a text. Translation needs encoder and decoder |
| 3 | Many-to-one | sentiment; gender from speech | Transcription is many-to-many. One image gives one label: no sequence |
| 4 | Language model at step $t$ | $P(y^{\langle t\rangle}\mid y^{\langle1\rangle},\dots,y^{\langle t-1\rangle})$ | Only the past. Conditioning on $y^{\langle t\rangle}$ itself would be cheating |
| 5 | Generating a sentence | *sample* a word, feed it to the next step | "Take the most probable" always writes the same sentence. The "true" word exists only in training |
| 6 | Weights become NaN | exploding gradients | Vanishing gradients give *zero* progress, not NaN. Sigmoids cannot overflow. Cure: clipping |
| 7 | LSTM with 100 units, 10 000 words: size of $\Gamma_u$ | 100 | One gate for each memory cell |
| 8 | Alice sets $\Gamma_u=1$, Betty $\Gamma_r=1$. Who keeps long memories? | Betty | If $\Gamma_u\approx0$, then $c^{\langle t\rangle}\approx c^{\langle t-1\rangle}$, derivative 1. Alice overwrites at every step |
| 9 | Update and forget gate of the LSTM correspond in the GRU to … | $\Gamma_u$ and $1-\Gamma_u$ | The GRU saves one gate: it forgets exactly as much as it writes |
| 10 | The mood of a dog depends on today's and earlier weather | unidirectional | $y^{\langle t\rangle}$ does not depend on the future. More inputs without information are only variance |

#### 7.12 Course 5, week 2 — Word embeddings (home: P10.5)

*(Only a PDF without text exists in the archive. I read the questions from its pictures.)*

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | 10 000 words need 10 000-dimensional vectors | False | That is the one-hot code. 50 to 1000 numbers suffice, and *because* there are fewer dimensions, similar words must share them |
| 2 | t-SNE | nonlinear dimensionality reduction | It bends the space, so analogies as parallelograms need not survive in its pictures |
| 3 | "ecstatic" is not in your small training set; can the RNN still understand it? | True | Its pretrained vector lies near "happy" |
| 4 | Which equations should hold? | boy $-$ girl $\approx$ brother $-$ sister; boy $-$ brother $\approx$ girl $-$ sister | One equation in two arrangements (Block 13). The false ones exchange one side |
| 5 | Why not compute $\mathbf E\,\mathbf o_{1234}$? | wasteful | With 500 dimensions five million multiplications, nearly all by zero. Just take the column |
| 6 | It is fine to be bad at the artificial task | True | We want the by-product |
| 7 | How are context and target chosen? | nearby words | The *last* word, or *all* words before, define other models |
| 8 | $P(t\mid c)=e^{\boldsymbol\theta_t^\top\mathbf e_c}/\sum_{t'}e^{\boldsymbol\theta_{t'}^\top\mathbf e_c}$ | both are 500-dimensional and both are trained | $\boldsymbol\theta_t\approx\mathbf e_t$ for the same word is *not* expected: it would say that a word likes to stand next to itself |
| 9 | GloVe | random start; $X_{ij}$ counts $i$ in the context of $j$; $f(0)=0$. **E14** | A start at zero is a symmetry trap again |
| 10 | When do embeddings help? | $m_1\gg m_2$ | Much unlabelled text, few labels: the condition of transfer (P8.9) |

#### 7.13 Course 5, week 3 — Sequence to sequence and attention (homes: P10.6 to P10.8)

| Q | Question, shortened | Answer | Why, and why the others fail |
|:-:|---|---|---|
| 1 | The encoder models the probability of the input $\mathbf x$ | False | The whole models $P(\mathbf y\mid\mathbf x)$. The encoder only makes a summary |
| 2 | A wider beam | slower, more memory, generally larger $P(\mathbf y\mid\mathbf x)$ | It does *not* need fewer steps: the steps are the words. And "larger $P$" is not always "better translation" (P10.6) |
| 3 | Without length normalization the output is too short | True | Each word multiplies by a number below 1 |
| 4 | $P(\hat{\mathbf y})=1.09\cdot10^{-7}$, $P(\mathbf y^*)=7.21\cdot10^{-8}$: a wider beam? | No, the RNN is to blame | The model *prefers* the nonsense. A better search would find it even more reliably |
| 5 | Mostly $P(\mathbf y^*)>P(\hat{\mathbf y})$ | improve the search | The model knows the better sentence; the beam lost it |
| 6 | Attention weights | $\alpha^{\langle t,t'\rangle}$ is large where $\mathbf a^{\langle t'\rangle}$ matters for $y^{\langle t\rangle}$; $\sum_{t'}\alpha^{\langle t,t'\rangle}=1$ | The softmax runs over the *inputs* $t'$. The sum over the outputs $t$ is arbitrary: one word may be needed five times |
| 7 | Why $\mathbf s^{\langle t-1\rangle}$ and not $\mathbf s^{\langle t\rangle}$ in the energy? | $\mathbf s^{\langle t\rangle}$ needs $\alpha$, which needs the energy | A circle |
| 8 | Attention helps most when … | $T_x$ is large | One vector cannot carry a long text |
| 9 | CTC: `__c_oo_o_kk___b_ooooo__oo__kkk` | cookbook | *First* merge repeats, *then* delete blanks. "cokbok" merges too much: a blank separates the two o |
| 10 | $x^{\langle t\rangle}$ in trigger word detection | features of the sound at time $t$ | "Was the word just spoken?" is the *label* $y^{\langle t\rangle}$ |

```python
# Block 13 — Checking the quizzes of Course 5
import re
from math import log
import numpy as np
# W3 Q4: who is to blame, beam search or the network?
machine, human = (1.09e-7, 10), (7.21e-8, 8)         # (probability, number of words)
print("P(machine) > P(human):", machine[0] > human[0], "-> the network is at fault")
print("log P per word: machine", round(log(machine[0]) / machine[1], 3),
      " human", round(log(human[0]) / human[1], 3))
# W3 Q9: CTC collapse = merge repeats, then delete blanks
print("CTC:", re.sub(r"(.)\1+", r"\1", "__c_oo_o_kk___b_ooooo__oo__kkk").replace("_", ""))
# W1 Q8: with update gate u at every step, the old GRU state survives as (1 - u)^T
for u in (0., .1, 1.):
    print(f"update gate {u}: share of c_0 left after 50 steps = {(1 - u)**50:.4f}")
# W2 Q9: GloVe needs f(0) = 0, because log X = -infinity when a pair never occurs
f = lambda c, top=100., a=.75: min(1., (c / top)**a)
term = lambda c, pred=0.: 0. if c == 0 else f(c) * (pred - log(c))**2
print("GloVe terms for counts 0, 1, 10, 1000:",
      [round(term(c), 2) for c in (0, 1, 10, 1000)])
# W2 Q4: the two analogy equations are one equation, rearranged
rng = np.random.default_rng(0); boy, girl, brother = rng.normal(size=(3, 50))
sister = brother - (boy - girl)
print("boy-girl = brother-sister  =>  boy-brother = girl-sister:",
      np.allclose(boy - brother, girl - sister))
```

```text
P(machine) > P(human): True -> the network is at fault
log P per word: machine -1.603  human -2.056
CTC: cookbook
update gate 0.0: share of c_0 left after 50 steps = 1.0000
update gate 0.1: share of c_0 left after 50 steps = 0.0052
update gate 1.0: share of c_0 left after 50 steps = 0.0000
GloVe terms for counts 0, 1, 10, 1000: [0.0, 0.0, 0.94, 47.72]
boy-girl = brother-sister  =>  boy-brother = girl-sister: True
```

The speech example gets even clearer with length normalization: $-1.60$ per word for the nonsense, $-2.06$ for the truth. So the model is not misled by the length. It simply does not know Silicon Valley.

#### 7.14 The fifteen errata

| | Where | Printed | What is right |
|---|---|---|---|
| **E1** | C1 W1, Q2 | the typed text says "check the *two* options" and ticks three | three, as in the screenshot. Logically only data and computing power are *causes*; the success in applications is the *result* |
| **E2** | C1 W3, Q7, comment | with zero weights logistic regression "will output zero" | $\sigma(0)=0.5$. The conclusion is right: the gradient $\frac1m\mathbf X(\hat{\mathbf y}-\mathbf y)$ is not zero |
| **E3** | C1 W4, Q5 | `for(i in range(…)):`, one bracket too many, the list is called `layer_dims` and then `layers` | does not run. Write `for l in range(1, len(layer_dims)):` and use one name |
| **E4** | C3 W1, Q8 | "0.3% (*accuracy* of expert 1)" | *error* |
| **E5** | C3 W1, Q11 | 2.1% on dev, 7.0% on test: overfitted to dev | with 250 000 pictures each, selection can explain at most about half a point; look for a mismatch or a leak |
| **E6** | C3 W2, Q8 | causes $4.1+8.0+2.2+1.0$ of $14.3$ | the sum is $15.3$: some pictures have two causes, or a number is wrong |
| **E7** | C3 W2, Q10 | realistic to the eye, *so* the right distribution | necessary, not sufficient; see 7.6 |
| **E8** | C3 W2, Q11 | do not correct the training labels, "to avoid your training set being *even more different*" from dev | the action is fine, the reason is upside down: dev labels are clean now, so correcting would make them *more similar*. The honest reason is the cost, and the robustness against random errors |
| **E9** | C4 W1, Q19 | "Convolution layers are good" | not an argument; sharing, sparsity, equivariance are |
| **E10** | C4 W2, Q15 | a deeper inception network "*will* lead to overfitting" | it costs more, surely; overfitting *can* happen; without shortcuts even the *training* error can rise |
| **E11** | C4 W3, Q1 | $b_h=b_w=0.3$ | I measured the box: centre $(0.38,0.70)$, size $0.38\times0.39$. The offered boxes $0.3$ and $0.5$ reach IoU $0.50$ and $0.53$: a tie. Accept the key, but never label real data by eye |
| **E12** | C4 W3, Q16 | $p=1$, $s=2$, $f=3$ on $2\times2$ gives $X,Y,Z$ | by the formula $(n-1)s+f-2p$ the output is $3\times3$ and contains no $-6$. The three numbers belong to a $4\times4$ output with one extra row and column, an option that frameworks call *output padding* |
| **E13** | C4 W4, Q12 | $dW/dG$ | $\partial J/\partial G$ |
| **E14** | C5 W2, Q9, comment | $f(0)=0$ "is not necessary" | it is, because of $\log0$; the ticked answer is right |
| **E15** | C4 W2, Q5, typed text | `…+b[l+1])+bl+2+___ )+___` | $\mathbf a^{[l+2]}=g\left(\mathbf W^{[l+2]}\mathbf a^{[l+1]}+\mathbf b^{[l+2]}+\mathbf a^{[l]}\right)$ |

### Step 4 — Algorithmic recipe: how to answer any quiz question

> [!KEY]
> 1. **Read the last sentence first.** What exactly is asked: a shape, a cause, a next action?
> 2. **Answer before you look at the options.** An option that you have already met in your own head cannot seduce you.
> 3. *Shape or count:* write the formula, then the numbers. Parameters $=(f^2c+1)\cdot$filters; size $=\lfloor(n+2p-f)/s\rfloor+1$; $\mathbf W^{[l]}$ is (to, from).
> 4. *Strategy:* write the chain human, train, train-dev, dev, test, and take the largest gap.
> 5. *"Will it help?":* name the ceiling of the gain, then the cost.
> 6. **Kill each other option with one sentence.** If you cannot, you have found your next lesson.
> 7. If a number looks strange, compute its standard error. Sometimes the question is wrong.

### Step 5 — Cross-book synthesis

The quizzes ask the same six things again and again, and the other books give the reasons.

| Ng asks in practice … | … and the theory is in |
|---|---|
| Which gap is largest? | bias and variance: Bishop §3.2, Goodfellow §5.4 (P1.3) |
| How big must dev and test be? | confidence intervals: Mitchell Ch. 5; Hoeffding: Mitchell Ch. 7 (P1.11, P1.12) |
| Which output unit and which loss? | generalized linear models: Murphy Ch. 9 (P2.8, P12.6) |
| How many parameters? | sharing as an infinitely strong prior: Goodfellow §9.4 (P9.1) |
| Where does the gradient die? | Nielsen Ch. 5, Goodfellow §10.7 (P8.1, P10.2) |
| When does transfer help? | shared factors: Bengio §1.3, Goodfellow §15.2 (P8.9, P11.1) |

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **Learning the letter of the answer.** The platform shuffles the options and changes the numbers.
> - **"Check all that apply" as a lottery.** Judge each statement alone: true or false, without looking at its neighbours.
> - **Trusting a green tick.** In E5, E7 and E8 a perfect score of 15/15 went together with a wrong reason.
> - **Ignoring the word *because*.** Half of the false options contain a true statement and a false reason.

**Check yourself.** Here are five questions of my own, each a small mutation of an old one.

> [!CHECKPOINT]
> **(a)** A $128\times128$ RGB picture meets 64 filters of $7\times7$ with stride 2 and padding 3. Output and parameters? **(b)** Human 2, train 2.2, train-dev 6.0, dev 6.3, test 6.2. What now? **(c)** $P(\mathbf y^*\mid\mathbf x)=3\cdot10^{-9}$, $P(\hat{\mathbf y}\mid\mathbf x)=2\cdot10^{-9}$. Who is guilty? **(d)** `a` is $(5,1)$ and `b` is $(5,)$. What is the shape of `a - b`, and why is this dangerous? **(e)** Two triplet distances are $\lVert f(A)-f(P)\rVert^2=0.5$ and $\lVert f(A)-f(N)\rVert^2=0.6$, $\alpha=0.2$. The loss?
>
> *Answers.* **(a)** $\lfloor(128+6-7)/2\rfloor+1=64$, so $64\times64\times64$; $(49\cdot3+1)\cdot64=9472$. **(b)** Variance, $3.8$ points: more data, augmentation, regularization. No mismatch. **(c)** The search: the model prefers the right sentence and the beam has lost it. **(d)** $(5,5)$! `b` is treated as a row. Then `np.mean((a-b)**2)` is a number, and a wrong one. **(e)** $\max(0.5-0.6+0.2,0)=0.1$. The order is right, but the margin is not yet kept.

### The Grand Cross-Book Synthesis Exam

*Ten problems, open book, one evening for each two. A computer may check, but not replace, your derivation. Every problem needs at least three of our seven books at once, because reality does not come with a chapter number.*

| Problem | Subject | Books that meet here |
|:-:|---|---|
| 1 | Q-learning by hand *(exit test, part 1)* | Mitchell, Murphy, Goodfellow |
| 2 | One posterior, two roads | Bishop, Murphy, Mitchell, Ng |
| 3 | One shrinkage, five names | Bishop, Murphy, Goodfellow, Nielsen |
| 4 | One identity behind EM and VAE | Bishop, Murphy, Goodfellow, Mitchell, Bengio |
| 5 | One recursion, six algorithms | Mitchell, Murphy, Bishop, Goodfellow, Ng |
| 6 | Products over time | Nielsen, Goodfellow, Bengio, Ng, Mitchell |
| 7 | How many examples? | Mitchell, Murphy, Goodfellow, Ng |
| 8 | Tied weights and symmetry | Goodfellow, Bishop, Bengio, Ng |
| 9 | Parity, or why depth | Mitchell, Bengio, Nielsen, Murphy |
| 10 | Judging a policy from a log file; three new problems *(exit test, part 2)* | Murphy, Goodfellow, Mitchell, Ng |

Cover the answers. Ten points for each problem.

---

#### Problem 1 — Four states, one rule

A deterministic world has four states. $D$ is absorbing. The discount is $\gamma=0.5$. The actions, with reward and next state:

| From | Action | Reward | To |
|:-:|---|:-:|:-:|
| A | right | 0 | B |
| A | down | 2 | C |
| B | right | 10 | D |
| B | left | 0 | A |
| C | up | 0 | B |
| C | right | 4 | D |

**(a)** Start with $\hat Q=0$ and sweep through the six pairs in this order, again and again, with $\hat Q(s,a)\leftarrow r+\gamma\max_{a'}\hat Q(s',a')$. Write down the tables until nothing changes. **(b)** Give $\pi^*$ and $V^*$. After the first sweep the greedy action in $A$ is wrong. Why? **(c)** Compare the largest error after each sweep with the bound of Theorem 13.1. **(d)** For which $\gamma$ is "right" the best action in $A$? Explain the answer in words. **(e)** You replace the table by a network. Which step of the proof breaks?

> [!CHECKPOINT]
> **Answer 1.** **(a)** Within a sweep each update uses the newest numbers.
>
> *Sweep 1.* $(A,r)$: $0+0.5\cdot0=0$. $(A,d)$: $2+0.5\cdot0=2$. $(B,r)$: $10$. $(B,l)$: $0.5\cdot\max(0,2)=1$. $(C,u)$: $0.5\cdot10=5$. $(C,r)$: $4$.
>
> *Sweep 2.* $(A,r)$: $0.5\cdot10=5$. $(A,d)$: $2+0.5\cdot5=4.5$. $(B,r)$: $10$. $(B,l)$: $0.5\cdot5=2.5$. The rest stays. *Sweep 3* changes nothing.
>
> **(b)** $\pi^*$: A right, B right, C up. $V^*=(5,10,5)$. After one sweep $A$ knew the 2 coins of "down", because rewards are seen at once, but not yet the 10 behind $B$. *Immediate rewards arrive in the table before late ones.* A greedy agent that stops exploring here is caught forever.
>
> **(c)** The true table is $(5,\,4.5,\,10,\,2.5,\,5,\,4)$, so $\Delta_0=10$. After sweep 1 the errors are $(5,\,2.5,\,0,\,1.5,\,0,\,0)$: the largest is $5=\gamma\Delta_0$, *exactly* the bound. After sweep 2 it is $0$; the bound says $2.5$. In a world where all rewards are at most two steps away, the truth arrives in finite time.
>
> **(d)** "Right" is worth $10\gamma$; "down" is worth $2+\gamma\max(10\gamma,4)$. For $\gamma\ge0.4$: $10\gamma\gt2+10\gamma^2$ means $\gamma(1-\gamma)\gt0.2$, so $\gamma\lt0.724$. For $\gamma\lt0.4$: $10\gamma\gt2+4\gamma$ means $\gamma\gt\frac13$. So "right" is best only for $\frac13\lt\gamma\lt0.724$. The *impatient* agent takes the 2 coins at once. The *medium* one hurries to the 10. The *patient* one takes the 2 on its way and loses little by the detour. Patience is not a scale from stupid to wise; each value gives another sensible plan.
>
> **(e)** Step 2: "entries that are not updated do not change". With shared weights they do (P12.4).

```python
# Block 14 — The exit test: a four-state world, by the rule Q <- r + gamma max Q
G = 0.5
world = {("A", "right"): (0, "B"), ("A", "down"): (2, "C"), ("B", "right"): (10, "D"),
         ("B", "left"): (0, "A"), ("C", "up"): (0, "B"), ("C", "right"): (4, "D")}
# D is absorbing: it has no actions, so its best value is 0
Q = {sa: 0. for sa in world}
best = lambda s: max([q for (t, a), q in Q.items() if t == s], default=0.)
print("sweep  " + "  ".join(f"{s},{a:5s}" for s, a in world))
for sweep in range(1, 10):
    old = dict(Q)
    for (s, a), (r, n) in world.items(): Q[s, a] = r + G * best(n)
    print(f"{sweep:5d}  " + "  ".join(f"{q:7.2f}" for q in Q.values()))
    if Q == old: break
print({s: max((q, a) for (t, a), q in Q.items() if t == s) for s in "ABC"})
```

```text
sweep  A,right  A,down   B,right  B,left   C,up     C,right
    1     0.00     2.00    10.00     1.00     5.00     4.00
    2     5.00     4.50    10.00     2.50     5.00     4.00
    3     5.00     4.50    10.00     2.50     5.00     4.00
{'A': (5.0, 'right'), 'B': (10.0, 'right'), 'C': (5.0, 'up')}
```

---

#### Problem 2 — One posterior, two roads

Two classes with Gaussian inputs, $p(\mathbf x\mid y=k)=\mathcal N(\boldsymbol\mu_k,\boldsymbol\Sigma)$ with the *same* $\boldsymbol\Sigma$, and $P(y=1)=\pi$.

**(a)** Show that $P(y=1\mid\mathbf x)=\sigma(\mathbf w^\top\mathbf x+b)$ and find $\mathbf w$ and $b$. **(b)** Compute them for $\boldsymbol\mu_0=(0,0)$, $\boldsymbol\mu_1=(1,2)$, $\boldsymbol\Sigma=\begin{pmatrix}2&0.5\\0.5&1\end{pmatrix}$, $\pi=0.3$, and the posterior at $\mathbf x=(0.7,-0.4)$. **(c)** One weight is zero although the class means differ in this feature. Explain. What would naive Bayes do? **(d)** Count the parameters of both roads for $D=100$. When do you take which? **(e)** Missing a case of class 1 costs nine times as much as a false alarm. What changes in $\mathbf w$ and $b$?

> [!CHECKPOINT]
> **Answer 2.** **(a)** The log-odds are $a=\ln\frac{\pi\,p(\mathbf x\mid1)}{(1-\pi)\,p(\mathbf x\mid0)}$, and $P(y=1\mid\mathbf x)=\frac{1}{1+e^{-a}}$. In
>
> $$ a=-\tfrac12(\mathbf x-\boldsymbol\mu_1)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu_1)+\tfrac12(\mathbf x-\boldsymbol\mu_0)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu_0)+\ln\tfrac{\pi}{1-\pi} $$
>
> the two terms $\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x$ cancel, because $\boldsymbol\Sigma$ is shared. What remains is linear:
>
> $$ \mathbf w=\boldsymbol\Sigma^{-1}(\boldsymbol\mu_1-\boldsymbol\mu_0),\qquad b=-\tfrac12\boldsymbol\mu_1^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_1+\tfrac12\boldsymbol\mu_0^\top\boldsymbol\Sigma^{-1}\boldsymbol\mu_0+\ln\tfrac{\pi}{1-\pi}. $$
>
> With two different matrices the quadratic terms stay, and the boundary is a conic (QDA).
>
> **(b)** $\det\boldsymbol\Sigma=1.75$, $\boldsymbol\Sigma^{-1}=\frac1{1.75}\begin{pmatrix}1&-0.5\\-0.5&2\end{pmatrix}$, so $\mathbf w=\frac1{1.75}(1-1,\,-0.5+4)=(0,2)$. Then $b=-\frac12\cdot4+\ln\frac{0.3}{0.7}=-2.847$. At $\mathbf x$: $a=-0.8-2.847=-3.647$, and $\sigma(a)=0.0254$.
>
> **(c)** Inside each class, $\mathbb E[x_1\mid x_2]$ rises by $0.5$ for each unit of $x_2$. The classes differ by 2 in $x_2$, and this alone *predicts* a shift of $1$ in $x_1$. Exactly this shift is observed. So $x_1$ carries no news once $x_2$ is known. Naive Bayes looks at each feature alone: its weights are $\frac12$ and $2$. It counts the same evidence twice and becomes too sure of itself (P2.5).
>
> **(d)** Generative: $2D$ means, $\frac{D(D+1)}2$ covariances, one prior: $200+5050+1=5251$. Discriminative: $D+1=101$. Yet GDA often needs *fewer examples*, because its parameters come from simple averages (Ng and Jordan, P2.9). Few data and nearly Gaussian classes: GDA. Many data, or strange inputs: logistic regression, which is right for *every* class density of the exponential family with shared dispersion, and does not care which one.
>
> **(e)** Say "1" when $9P(y=1\mid\mathbf x)\gt P(y=0\mid\mathbf x)$, so $a\gt-\ln9=-2.197$. Only the threshold moves, or equivalently $b$ grows by $2.197$. The direction $\mathbf w$ remains. In (b) the boundary moves from $x_2=1.42$ to $x_2=0.33$. *Learning gives probabilities; decisions come later and are cheap to change* (P1.10).

---

#### Problem 3 — One shrinkage, five names

Here, for once, examples are the *rows* of $\mathbf X\in\mathbb R^{N\times D}$. The model is $y=\mathbf w^\top\mathbf x+\epsilon$, $\epsilon\sim\mathcal N(0,\sigma^2)$, with the prior $\mathbf w\sim\mathcal N(\mathbf 0,\tau^2\mathbf I)$.

**(a)** Show that MAP is ridge regression, and find $\lambda$. **(b)** Derive kernel ridge regression from it. **(c)** Show that the Gaussian process with $k(\mathbf x,\mathbf x')=\tau^2\mathbf x^\top\mathbf x'$ has the same mean. What does the GP give in addition? **(d)** Instead of a penalty, use dropout on the *inputs*: multiply each $x_{ij}$ by $m_{ij}/p$ with $m_{ij}\sim\mathrm{Bernoulli}(p)$. Average the squared loss over the masks. Which prior is it? **(e)** A network has one hidden layer with $H\to\infty$ random, *fixed* units, and you train only the output weights with weight decay. What is it?

> [!CHECKPOINT]
> **Answer 3.** **(a)** $-\log p(\mathbf w\mid\mathbf y)=\frac1{2\sigma^2}\lVert\mathbf y-\mathbf X\mathbf w\rVert^2+\frac1{2\tau^2}\lVert\mathbf w\rVert^2+\text{const}$. Multiply by $2\sigma^2$: $\lambda=\sigma^2/\tau^2$, and $\hat{\mathbf w}=(\mathbf X^\top\mathbf X+\lambda\mathbf I)^{-1}\mathbf X^\top\mathbf y$. *More noise or a stricter belief: more shrinkage.*
>
> **(b)** From $\mathbf X^\top(\mathbf X\mathbf X^\top+\lambda\mathbf I)=(\mathbf X^\top\mathbf X+\lambda\mathbf I)\mathbf X^\top$, multiply by the inverses from both sides: $(\mathbf X^\top\mathbf X+\lambda\mathbf I)^{-1}\mathbf X^\top=\mathbf X^\top(\mathbf X\mathbf X^\top+\lambda\mathbf I)^{-1}$. So $\hat f(\mathbf x)=\mathbf x^\top\mathbf X^\top\boldsymbol\alpha=\sum_i\alpha_i\,\mathbf x_i^\top\mathbf x$ with $\boldsymbol\alpha=(\mathbf X\mathbf X^\top+\lambda\mathbf I)^{-1}\mathbf y$. Only inner products remain. Replace them by $k$.
>
> **(c)** The GP mean is $\mathbf k_*^\top(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf y$ with $\mathbf K=\tau^2\mathbf X\mathbf X^\top$ and $\mathbf k_*=\tau^2\mathbf X\mathbf x$. Divide both factors by $\tau^2$: this is (b). In addition the GP gives the variance $k(\mathbf x,\mathbf x)-\mathbf k_*^\top(\mathbf K+\sigma^2\mathbf I)^{-1}\mathbf k_*$, and the evidence, from which one learns $\tau$ and $\sigma$ without a dev set.
>
> **(d)** Let $r_i=\sum_jw_jx_{ij}m_{ij}/p-y_i$. Since $\mathbb E[m/p]=1$ and $\mathrm{Var}[m/p]=\frac{p(1-p)}{p^2}=\frac{1-p}p$,
>
> $$ \mathbb E\sum_ir_i^2=\sum_i(\mathbb E r_i)^2+\sum_i\mathrm{Var}\,r_i=\lVert\mathbf X\mathbf w-\mathbf y\rVert^2+\frac{1-p}p\sum_jw_j^2\sum_ix_{ij}^2. $$
>
> A ridge penalty with its own strength for each feature, so a Gaussian prior with width $\tau_j^2\propto1/\sum_ix_{ij}^2$. It is *invariant to the units*: measure a feature in millimetres, and the penalty changes with it. Plain ridge cannot do this. (P8.2 has the same formula for the version without the factor $1/p$.)
>
> **(e)** The output is $f(\mathbf x)=\frac1{\sqrt H}\sum_hv_hg(\mathbf u_h^\top\mathbf x)$. Training $\mathbf v$ with weight decay is ridge on random features, so by (b) a kernel machine with $k_H(\mathbf x,\mathbf x')=\frac1H\sum_hg(\mathbf u_h^\top\mathbf x)g(\mathbf u_h^\top\mathbf x')$. For $H\to\infty$ this average becomes an expectation (law of large numbers), and the model is the GP of Neal's theorem (P3.8). Bengio's warning belongs here: *the features were never learned.* An infinitely wide network of this kind is a beautiful kernel, and only a kernel.

```python
# Block 15 — Exam 2 and 3: one posterior, one shrinkage, many roads
import numpy as np
rng = np.random.default_rng(0)
# GDA with a shared covariance has a logistic posterior: weights Sigma^-1 (mu1 - mu0)
mu0, mu1, pi = np.array([0., 0.]), np.array([1., 2.]), .3
Si = np.linalg.inv(np.array([[2., .5], [.5, 1.]])); w = Si @ (mu1 - mu0)
b = -.5 * mu1 @ Si @ mu1 + .5 * mu0 @ Si @ mu0 + np.log(pi / (1 - pi))
x = np.array([.7, -.4]); g = lambda mu: np.exp(-.5 * (x - mu) @ Si @ (x - mu))
print("GDA posterior", round(pi * g(mu1) / (pi * g(mu1) + (1 - pi) * g(mu0)), 6),
      " sigmoid(w'x+b)", round(1 / (1 + np.exp(-(w @ x + b))), 6),
      " w =", w.round(3), " b =", b.round(3))
# ridge = MAP = kernel ridge = Gaussian-process mean (examples in ROWS here: 20 x 3)
X = rng.normal(size=(20, 3)); y = X @ [1., -2., .5] + rng.normal(0, .5, 20)
s2, t2 = .25, .5; lam = s2 / t2; new = rng.normal(size=3); I = np.eye(20)
print("ridge", round(new @ np.linalg.solve(X.T @ X + lam * np.eye(3), X.T @ y), 6),
      " kernel ridge", round(X @ new @ np.linalg.solve(X @ X.T + lam * I, y), 6),
      " GP mean", round(t2 * X @ new @ np.linalg.solve(t2 * X @ X.T + s2 * I, y), 6))
# dropout on the inputs of linear regression: keep probability p, inverted scaling
p, w = .8, np.array([.9, -1.5, .3]); M = (rng.random((200000, 20, 3)) < p) / p
print("dropout loss: sampled", round((((X * M) @ w - y)**2).sum(1).mean(), 1), " formula",
      round(((X @ w - y)**2).sum() + (1 - p) / p * (w**2 * (X**2).sum(0)).sum(), 1))
```

```text
GDA posterior 0.0254  sigmoid(w'x+b) 0.0254  w = [0. 2.]  b = -2.847
ridge 1.313304  kernel ridge 1.313304  GP mean 1.313304
dropout loss: sampled 20.4  formula 20.4
```

The first line checks Problem 2. In the second the three names give the same number, to the last digit. The third confirms the formula of (d).

---

#### Problem 4 — One identity behind EM and VAE

Let $\mathbf x$ be observed, $\mathbf z$ hidden, $q(\mathbf z)$ any distribution.

**(a)** Derive $\log p(\mathbf x)=\mathcal L(q)+\mathrm{KL}(q\Vert p(\mathbf z\mid\mathbf x))$. **(b)** $z$ has three values with $p(\mathbf x,z)=(0.10,\,0.25,\,0.05)$, and $q=(0.5,\,0.2,\,0.3)$. Compute all three terms. Which $q$ is best, and how large is $\mathcal L$ then? **(c)** Prove with (a) that EM never lowers the likelihood. **(d)** Derive $\mathrm{KL}(\mathcal N(m,s^2)\Vert\mathcal N(0,1))$, and evaluate it for the two-dimensional code $\mathbf m=(0.5,-1)$, $\mathbf s=(0.8,1.5)$. **(e)** Fill the table: who does what in K-means, EM, variational Bayes and the VAE?

> [!CHECKPOINT]
> **Answer 4.** **(a)** For every $\mathbf z$: $\log p(\mathbf x)=\log\frac{p(\mathbf x,\mathbf z)}{p(\mathbf z\mid\mathbf x)}=\log\frac{p(\mathbf x,\mathbf z)}{q(\mathbf z)}+\log\frac{q(\mathbf z)}{p(\mathbf z\mid\mathbf x)}$. The left side does not depend on $\mathbf z$. Average both sides with $q$. Done. Since $\mathrm{KL}\ge0$, $\mathcal L$ is a lower bound.
>
> **(b)** $p(\mathbf x)=0.40$, $\log p(\mathbf x)=-0.9163$. $\mathcal L=0.5\ln\frac{0.10}{0.5}+0.2\ln\frac{0.25}{0.2}+0.3\ln\frac{0.05}{0.3}=-0.8047+0.0446-0.5375=-1.2976$. The posterior is $(0.25,\,0.625,\,0.125)$, and $\mathrm{KL}=0.3813$. The sum is right. The best $q$ *is* the posterior, and then $\mathcal L=\log p(\mathbf x)$.
>
> **(c)** E step: put $q=p(\mathbf z\mid\mathbf x,\boldsymbol\theta_{old})$. The KL is 0 and the bound touches: $\mathcal L(q,\boldsymbol\theta_{old})=\log p(\mathbf x\mid\boldsymbol\theta_{old})$. M step: maximize $\mathcal L(q,\boldsymbol\theta)$ over $\boldsymbol\theta$. Then
>
> $$ \log p(\mathbf x\mid\boldsymbol\theta_{new})\ge\mathcal L(q,\boldsymbol\theta_{new})\ge\mathcal L(q,\boldsymbol\theta_{old})=\log p(\mathbf x\mid\boldsymbol\theta_{old}). $$
>
> **(d)** $\mathrm{KL}=\mathbb E_q\left[-\ln s-\frac{(z-m)^2}{2s^2}+\frac{z^2}2\right]=-\ln s-\frac12+\frac{m^2+s^2}2=\frac12\left(m^2+s^2-1-\ln s^2\right)$. For the two dimensions: $\frac12(0.25+0.64-1+0.446)=0.168$ and $\frac12(1+2.25-1-0.811)=0.720$. Together $0.888$ nats.
>
> **(e)** See the table below.

| | The hidden $\mathbf z$ | $q$ | How $\boldsymbol\theta$ is improved | What is approximate |
|---|---|---|---|---|
| **K-means** | cluster of each point | one-hot (a *hard* E step) | means | $q$ has zero temperature |
| **EM** | cluster, hidden state | the exact posterior | closed form | nothing |
| **Variational Bayes** | $\mathbf z$ *and* the parameters | factorized $\prod_jq_j$ | included in $q$ | the KL never reaches 0 |
| **VAE** | a code | Gaussian whose $\mathbf m,\mathbf s$ come from a *network* | SGD | family of $q$, shared encoder, sampling |

Mitchell tells this story for two Gaussians (§6.12), Bishop and Murphy for all exponential families, Goodfellow for networks. Bengio's RBMs take the other road: there $q$ is exact, and the trouble sits in the partition function (P11.4).

```python
# Block 16 — Exam 4: the ELBO identity, a monotone EM run, and the Gaussian KL
import numpy as np
rng = np.random.default_rng(0)
joint = np.array([.10, .25, .05]); px = joint.sum(); post = joint / px
q = np.array([.5, .2, .3])
elbo, kl = (q * np.log(joint / q)).sum(), (q * np.log(q / post)).sum()
print("log p(x)", round(np.log(px), 6), " = ELBO", round(elbo, 6), "+ KL", round(kl, 6))
x = np.r_[rng.normal(-2, 1, 60), rng.normal(2, 1, 40)]; 
mu, pi, ll = np.array([-.5, .5]), np.array([.5, .5]), []
for _ in range(40):                                # mixture of two unit-variance Gaussians
    j = pi * np.exp(-.5 * (x[:, None] - mu)**2) / np.sqrt(2 * np.pi)
    ll.append(np.log(j.sum(1)).sum())
    r = j / j.sum(1, keepdims=True)
    mu, pi = (r * x[:, None]).sum(0) / r.sum(0), r.mean(0)
print("EM log-likelihood", np.round(ll[:4], 2), "...", round(ll[-1], 2),
      " monotone:", bool((np.diff(ll) > -1e-9).all()))
m, s = np.array([.5, -1.]), np.array([.8, 1.5])
z = m + s * rng.normal(size=(2000000, 2))
mc = ((-.5 * ((z - m) / s)**2 - np.log(s)) - (-.5 * z**2)).sum(1).mean()
exact = .5 * (m**2 + s**2 - 1 - 2 * np.log(s)).sum()
print("KL(N(m,s^2) || N(0,1)): formula", round(exact, 3), " sampled", round(mc, 3))
```

```text
log p(x) -0.916291  = ELBO -1.297618 + KL 0.381327
EM log-likelihood [-300.65 -211.3  -202.32 -202.03] ... -202.01  monotone: True
KL(N(m,s^2) || N(0,1)): formula 0.888  sampled 0.89
```

---

#### Problem 5 — One recursion, six algorithms

A chain has the positions $1,\dots,T$ and $K$ states at each. A path $z_1,\dots,z_T$ has the weight $w_1(z_1)\otimes w_2(z_1,z_2)\otimes\cdots\otimes w_T(z_{T-1},z_T)$, and we want $\bigoplus_{\text{paths}}$ of all weights.

**(a)** Which laws must $\oplus$ and $\otimes$ obey so that the work falls from $K^T$ to $TK^2$? Show it. **(b)** Name the algorithm for $(+,\times)$, $(\max,\times)$, $(\min,+)$, $(\max,+)$ on suitable chains. Which is *backpropagation*? **(c)** An HMM has $\boldsymbol\pi=(0.6,0.4)$, $\mathbf A=\begin{pmatrix}0.7&0.3\\0.4&0.6\end{pmatrix}$, emissions $\mathbf B=\begin{pmatrix}0.5&0.4&0.1\\0.1&0.3&0.6\end{pmatrix}$ and the observations $0,1,2,2$. Compute the likelihood and the best path. **(d)** Is the best path made of the individually most probable states? **(e)** Where does the discount of reinforcement learning enter, and what does it buy?

> [!CHECKPOINT]
> **Answer 5.** **(a)** $\otimes$ must distribute over $\oplus$: $(a\otimes c)\oplus(b\otimes c)=(a\oplus b)\otimes c$; both must be associative, and $\oplus$ commutative. Let $\alpha_t(j)$ be the $\oplus$-sum over all paths that end in $j$ at time $t$. All of them share the last factor $w_t(i,j)$ for a given predecessor $i$, so we may take it out:
>
> $$ \alpha_t(j)=\bigoplus_i\alpha_{t-1}(i)\otimes w_t(i,j). $$
>
> $K^2$ operations for each step. It works for $\max$ and $+$, since $\max(a+c,b+c)=\max(a,b)+c$.
>
> **(b)** $(+,\times)$: forward algorithm, and also CTC and sum-product. $(\max,\times)$: Viterbi. $(\min,+)$: shortest path. $(\max,+)$: Bellman's value iteration with known rewards. **Backprop** is $(+,\times)$: $\frac{\partial L}{\partial x}=\sum_{\text{paths}}\prod_{\text{edges}}$ local derivatives, computed from the end backwards. So a gradient and an HMM likelihood are the same program.
>
> **(c)** Forward: $\boldsymbol\alpha_1=(0.6\cdot0.5,\ 0.4\cdot0.1)=(0.3,\,0.04)$.
> $\boldsymbol\alpha_2=\left((0.21+0.016)\cdot0.4,\ (0.09+0.024)\cdot0.3\right)=(0.0904,\,0.0342)$.
> $\boldsymbol\alpha_3=(0.007696,\,0.028584)$, $\boldsymbol\alpha_4=(0.001682,\,0.011676)$. The sum is $0.013358$.
>
> Viterbi, the same with $\max$: $(0.3,\,0.04)$, $(0.084,\,0.027)$, $(0.00588,\,0.01512)$, $(0.000605,\,0.005443)$. Backwards: state 2 at $t=4$, from state 2 at $t=3$, which came from state 1 ($0.084\cdot0.3\gt0.027\cdot0.6$), which came from state 1. The best path is $1,1,2,2$ with $0.005443$, so it has $41\%$ of the whole probability.
>
> **(d)** In general no. The individually best states (forward–backward) minimize the expected number of wrong *states*, and may even form a path that is impossible. Viterbi maximizes the probability that *all* are right. Two losses, two decisions (P1.10).
>
> **(e)** In $V=\max_a[r+\gamma V']$ the discount multiplies the whole rest of the path. It buys convergence for *infinite* chains: the operator becomes a contraction (P12.1). Without it, the shortest path also needs the condition "no negative cycles".

```python
# Block 17 — Exam 5: one recursion, many algorithms; only (plus, times) change
import itertools
import numpy as np
def chain(start, trans, emits, plus, times):         # best or total weight of all paths
    a = [times(s, e) for s, e in zip(start, emits[0])]; K = range(len(a))
    for e in emits[1:]:
        a = [times(plus([times(a[i], trans[i][j]) for i in K]), e[j]) for j in K]
    return plus(a)
mul, add = (lambda a, b: a * b), (lambda a, b: a + b)
pi, A, B, obs = [.6, .4], [[.7, .3], [.4, .6]], [[.5, .4, .1], [.1, .3, .6]], [0, 1, 2, 2]
E = [[B[k][o] for k in range(2)] for o in obs]
paths = [pi[z[0]] * E[0][z[0]] * np.prod([A[z[t - 1]][z[t]] * E[t][z[t]]
                                                 for t in (1, 2, 3)])
         for z in itertools.product(range(2), repeat=4)]
print(f"(sum, x)  forward   {chain(pi, A, E, sum, mul):.6f}"
      f"   all 16 paths {sum(paths):.6f}")
print(f"(max, x)  Viterbi   {chain(pi, A, E, max, mul):.6f}"
      f"   best path    {max(paths):.6f}")
inf = float("inf"); D = [[1, 5, inf], [inf, 1, 2], [inf, inf, 0]]
print("(min, +)  shortest 3-move route from node 0:",
      chain([0, inf, inf], D, [[0] * 3] * 4, min, add))
r = [[0, 1], [3, -1]]                                # reward for moving i -> j
print("(max, +)  Bellman, best 3-step return:", chain([0, 0], r, [[0, 0]] * 4, max, add))
W, v = np.array([[1., 2.], [4., -1.]]), np.array([1., 3.])   # y = v'(W x): paths y to x
print("(sum, x)  backprop, dy/dx1 + dy/dx2:", chain(v, W, [[1, 1]] * 2, sum, mul),
      "  matrix product:", (v @ W).sum())
# CTC for the label "ab" over 4 frames: states  - a - b -  against all 3^4 strings
P = np.array([[.5, .4, .1], [.2, .6, .2], [.3, .2, .5], [.6, .1, .3]])   # blank, a, b
lab = [0, 1, 0, 2, 0]; ok = lambda i, j: j in (i, i + 1) or (j == i + 2 and lab[j] != 0)
T = [[1. * ok(i, j) for j in range(5)] for i in range(5)]
em = [[P[t, l] for l in lab] for t in range(4)]
em[3] = [e * (j >= 3) for j, e in enumerate(em[3])]  # must end in b or in the last blank
collapse = lambda s: [k for k, _ in itertools.groupby(s) if k]
brute = sum(np.prod([P[t, k] for t, k in enumerate(s)])
            for s in itertools.product(range(3), repeat=4) if collapse(s) == [1, 2])
print(f"(sum, x)  CTC       {chain([1, 1, 0, 0, 0], T, em, sum, mul):.6f}"
      f"   all strings  {brute:.6f}")
```

```text
(sum, x)  forward   0.013358   all 16 paths 0.013358
(max, x)  Viterbi   0.005443   best path    0.005443
(min, +)  shortest 3-move route from node 0: 3
(max, +)  Bellman, best 3-step return: 7
(sum, x)  backprop, dy/dx1 + dy/dx2: 12.0   matrix product: 12.0
(sum, x)  CTC       0.423600   all strings  0.423600
```

*One* function of five lines, `chain`, and only its two operations change.

---

#### Problem 6 — Products over time

**(a)** In a plain recurrent network each step back in time multiplies the gradient by $w\,g'(z)$. Take $w=1$ and the best case of the sigmoid. What remains after 50 steps? **(b)** In an LSTM the same path has the factor $\Gamma_f$. What remains for $\Gamma_f=0.99$? Why do people start the forget bias at $+1$ or higher, and is $+1$ enough for 50 steps? **(c)** In a residual network $\mathbf a^{[l+1]}=\mathbf a^{[l]}+F_l(\mathbf a^{[l]})$. Write the Jacobian of $L$ blocks, expand it, and interpret. **(d)** What is the difference between a product over *layers* and a product over *time*? **(e)** Eligibility traces multiply by $\gamma\lambda$ in each step. Why does nobody complain about *this* vanishing?

> [!CHECKPOINT]
> **Answer 6.** **(a)** $\max\sigma'=\frac14$, so $0.25^{50}\approx8\cdot10^{-31}$. This is Nielsen's Chapter 5 in one number.
>
> **(b)** $0.99^{50}=0.61$. With the bias $b$ and everything else near zero, $\Gamma_f=\sigma(b)$. For $b=0$: $0.5^{50}\approx10^{-15}$; the memory is dead before learning begins. $\sigma(1)=0.73$ and $0.73^{50}\approx2\cdot10^{-7}$: better, but even after ten steps only 4% is left, and it is useless for 50. $\sigma(5)=0.9933$ leaves $71\%$. Rule: choose $b\approx\ln T$ for memories of length $T$, because $1-\sigma(b)\approx e^{-b}$.
>
> **(c)** With $\mathbf J_l=\partial F_l/\partial\mathbf a^{[l]}$,
>
> $$ \prod_{l=L}^1(\mathbf I+\mathbf J_l)=\mathbf I+\sum_l\mathbf J_l+\sum_{l\gt m}\mathbf J_l\mathbf J_m+\cdots $$
>
> There are $2^L$ terms, one for each path that takes or skips each block. The first is $\mathbf I$: *a road without any toll.* A plain network has only the last term, the longest path. Hence the output below: $10^{-48}$ against $2.6$, with the *same* small weights.
>
> **(d)** Over layers the matrices are different, and a good initialization can balance them (P8.1). Over time the matrix is always the *same* one, so $\mathbf W^T$ goes like $\lvert\mu_{\max}\rvert^T$: it must explode or vanish, and no initialization holds the value 1 during training (Bengio's old result, P10.2). Therefore the cure for recurrent nets had to be structural: gates.
>
> **(e)** Because there the fading is *meant*. $\gamma$ says that late rewards count less, $\lambda$ that we trust our own guesses. In the RNN the fading is an accident that hides a dependency which is really there. The same mathematics, once as a prior and once as an illness.

---

#### Problem 7 — How many examples?

**(a)** Derive the number of examples with which every *consistent* hypothesis of a finite class $\mathcal H$ has an error of at most $\epsilon$, with probability $1-\delta$. Evaluate for EnjoySport, $\lvert\mathcal H\rvert=973$, $\epsilon=0.1$, $\delta=0.05$. **(b)** The same when no hypothesis is perfect. **(c)** You compare 50 models on a dev set of 10 000 examples. How far can the dev error of the winner be from its true error? **(d)** Apply (a) to a network with one million 32-bit weights. What do you learn? **(e)** Give each hypothesis its own code length $\ell(h)$ in bits. How does (a) change, and who smiles?

> [!CHECKPOINT]
> **Answer 7.** **(a)** A bad hypothesis (error $\gt\epsilon$) survives one example with probability less than $1-\epsilon$, and $m$ of them with less than $(1-\epsilon)^m\le e^{-\epsilon m}$. There are at most $\lvert\mathcal H\rvert$ bad ones, so $P(\text{some bad one survives})\le\lvert\mathcal H\rvert e^{-\epsilon m}\le\delta$:
>
> $$ m\ge\frac1\epsilon\left(\ln\lvert\mathcal H\rvert+\ln\frac1\delta\right)=10\,(6.880+2.996)=98.8\ \to\ 99. $$
>
> **(b)** Now we must *estimate* each error, and Hoeffding gives $\lvert\mathcal H\rvert e^{-2\epsilon^2m}\le\delta$, so $m\ge\frac{9.876}{2\cdot0.01}=493.8\to494$. The price of imperfection is $1/\epsilon^2$ instead of $1/\epsilon$.
>
> **(c)** The dev set is a small learning problem with $\lvert\mathcal H\rvert=50$. Two-sided: $\sqrt{\frac{\ln(2\cdot50/0.05)}{2\cdot10\,000}}=0.0195$, about two points. This is why Ng wants *big* dev sets, and why 50 and 500 models make nearly the same difference: the number of models stands inside a logarithm.
>
> **(d)** $\ln\lvert\mathcal H\rvert=32\cdot10^6\cdot\ln2\approx2.2\cdot10^7$, and $m\gtrsim2\cdot10^8$. Real networks learn with far fewer examples than weights. So the bound is *true and useless*: it treats all weight settings as equally likely, while SGD from a small start visits only a tiny, simple part (P8.2, P11.10). Goodfellow (§5.2) says it plainly: such bounds are rarely used for deep learning. Why networks generalize is still not completely understood.
>
> **(e)** Divide $\delta$ unequally: the share $\delta\,2^{-\ell(h)}$ for $h$. By Kraft's inequality $\sum_h2^{-\ell(h)}\le1$, so the total risk is still at most $\delta$. A consistent $h$ then has an error of at most $\frac1m\left(\ell(h)\ln2+\ln\frac1\delta\right)$. *Short hypotheses are guaranteed to be better.* Occam smiles, and MDL, and Bayes with the prior $2^{-\ell(h)}$ (P1.9). But note: the theorem holds for *any* code that was fixed before seeing the data. It rewards not "truth" but "simplicity in a language that you chose in advance".

---

#### Problem 8 — Tied weights and symmetry

**(a)** Let $\mathbf W$ be a linear map on periodic signals of length $n$ that commutes with the shift: $\mathbf W\mathbf S=\mathbf S\mathbf W$. Show that $\mathbf W$ is a convolution. How many free numbers remain? **(b)** In which sense is a ConvNet a *Bayesian* idea? **(c)** A $3\times3$ convolution maps 64 channels to 128. Compute the multiplications per pixel for the standard and for the depthwise separable version, and derive the ratio. **(d)** Which symmetry has self-attention *without* position codes? Prove it in one line. What follows? **(e)** Show that $\mathbf q^\top\mathbf k$ has variance $d_k$ for independent standard entries, and say what happens to the softmax without the factor $1/\sqrt{d_k}$.

> [!CHECKPOINT]
> **Answer 8.** **(a)** Let $\mathbf e_j$ be the signal with a single 1 at place $j$, so $\mathbf e_j=\mathbf S^j\mathbf e_0$. Then the column $j$ is $\mathbf W\mathbf e_j=\mathbf W\mathbf S^j\mathbf e_0=\mathbf S^j\mathbf W\mathbf e_0$: the first column, shifted by $j$. The whole matrix is known from one column, $n$ numbers instead of $n^2$, and $\mathbf W\mathbf x=\sum_jx_j\mathbf S^j(\mathbf W\mathbf e_0)$ is a circular convolution. With a *local* filter of length 3 only 3 remain. **Equivariance is not a lucky property of convolution. Convolution is the only linear answer to the demand for equivariance.**
>
> **(b)** It is a prior with infinite confidence: $p(\mathbf W)=0$ unless the weights are equal along the diagonals and zero outside the window (Goodfellow §9.4). Bishop (§5.5.3) places it in a list of four ways to build in an invariance: transformed copies of the data, a penalty (tangent propagation), invariant features, or structure. If the prior is wrong, for instance in passport photos where the eyes are always at the same place, it hurts.
>
> **(c)** Standard: $3\cdot3\cdot64\cdot128=73\,728$. Separable: $3\cdot3\cdot64+64\cdot128=576+8192=8768$. Ratio:
>
> $$ \frac{f^2n_C+n_Cn_C'}{f^2n_Cn_C'}=\frac1{n_C'}+\frac1{f^2}=0.1189 . $$
>
> **(d)** Permute the tokens, $\mathbf X\to\mathbf P\mathbf X$ (rows are tokens). Then $\mathbf Q,\mathbf K,\mathbf V$ are all permuted, the scores become $\mathbf P\mathbf Q\mathbf K^\top\mathbf P^\top$, the softmax along each row commutes with permutations, and the output is $\mathbf P\,\mathrm{softmax}(\mathbf Q\mathbf K^\top)\mathbf P^\top\mathbf P\mathbf V=\mathbf P\cdot\text{output}$, since $\mathbf P^\top\mathbf P=\mathbf I$. So attention is **permutation equivariant**: it sees a *set*. "Dog bites man" and "man bites dog" give the same vectors. Therefore one must add position codes (P10.9).
>
> **(e)** $\mathbb E[q_ik_i]=0$ and $\mathrm{Var}[q_ik_i]=\mathbb E[q_i^2]\,\mathbb E[k_i^2]=1$; the $d_k$ terms are independent, so the variance is $d_k$. For $d_k=512$ the scores are spread by about $\pm23$. The softmax becomes nearly one-hot, its Jacobian $\mathrm{diag}(\boldsymbol\alpha)-\boldsymbol\alpha\boldsymbol\alpha^\top$ nearly zero, and nothing is learned. It is the saturated sigmoid of Nielsen's Chapter 3 in a new dress.

Problems 6, 7 and 8 share one block:

```python
# Block 18 — Exam 6, 7 and 8: products over time, sample sizes, tied weights
import numpy as np
from math import log, ceil
print("50 factors:", "  ".join(f"{g} -> {g**50:.2g}" for g in (.25, .9, .99, 1.1)))
rng = np.random.default_rng(0); D, n = 50, 32        # 50 layers, the same small weights
plain, skip = np.eye(n), np.eye(n)
for _ in range(D):
    J = rng.normal(0, .02, (n, n)); plain, skip = J @ plain, (np.eye(n) + J) @ skip
print("norm of the 50-layer Jacobian: plain", f"{np.linalg.norm(plain, 2):.0e}",
      "  residual", f"{np.linalg.norm(skip, 2):.2f}")
eps, d = .1, .05; top = log(973) + log(1 / d)
print("m for |H| = 973: consistent", ceil(top / eps),
      "  agnostic", ceil(top / (2 * eps**2)))
k, x = np.array([1., -2., 1.]), rng.normal(size=8)   # circular filter as one 8 x 8 matrix
W = np.array([[k[(j - i) % 8] if (j - i) % 8 < 3 else 0. for j in range(8)]
              for i in range(8)])
print("shift then filter = filter then shift:",
      np.allclose(W @ np.roll(x, 3), np.roll(W @ x, 3)),
      "  free weights:", W.size, "->", k.size)
f, a, b = 3, 64, 128; full, sep = f * f * a * b, f * f * a + a * b
print("3x3 conv, 64 -> 128 channels, per pixel:", full, "  separable:", sep,
      "  ratio", round(sep / full, 4), "=", round(1 / b + 1 / f**2, 4))
def soft(z): e = np.exp(z - z.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)
for dk in (4, 512):
    q, K = rng.normal(size=(2000, dk)), rng.normal(size=(2000, 10, dk))
    s = np.einsum("nd,nkd->nk", q, K); big = lambda z: soft(z).max(1).mean()
    print(f"d_k = {dk:3d}: variance of q.k {s.var():6.1f}   largest attention weight:"
          f" raw {big(s):.2f}, scaled {big(s / dk**.5):.2f}")
```

```text
50 factors: 0.25 -> 7.9e-31  0.9 -> 0.0052  0.99 -> 0.61  1.1 -> 1.2e+02
norm of the 50-layer Jacobian: plain 6e-48   residual 2.61
m for |H| = 973: consistent 99   agnostic 494
shift then filter = filter then shift: True   free weights: 64 -> 3
3x3 conv, 64 -> 128 channels, per pixel: 73728   separable: 8768   ratio 0.1189 = 0.1189
d_k =   4: variance of q.k    4.0   largest attention weight: raw 0.49, scaled 0.30
d_k = 512: variance of q.k  515.3   largest attention weight: raw 0.95, scaled 0.32
```

| Share the weights over … | … and you have | Equivariant to |
|---|---|---|
| places in a picture | convolution | shifts |
| time steps | recurrence | shifts in time (except the start) |
| all pairs of a set | attention | permutations |
| neighbours in a graph | graph network | renaming of the nodes |

---

#### Problem 9 — Parity, or why depth

$y=x_1\oplus x_2\oplus\dots\oplus x_d$: is the number of ones odd? All $2^d$ inputs are equally likely.

**(a)** Show that $y$ is uncorrelated with *every* function of only $d-1$ of the bits. **(b)** What does this mean for the first split of a decision tree? For boosted stumps? For an additive model? **(c)** Give a network with one hidden layer of $d$ threshold units that computes $y$. Does this contradict the theorem that shallow circuits are exponentially large? **(d)** Give a deep solution and count its units. **(e)** An RBF machine is trained on $75\%$ of all $2^{10}$ inputs. Its *test* accuracy is $14\%$. How can it be so much worse than a coin?

> [!CHECKPOINT]
> **Answer 9.** **(a)** Write $c=(-1)^y=\prod_j(-1)^{x_j}$, and let $g$ ignore $x_1$. Then $\mathbb E[c\,g]=\mathbb E[(-1)^{x_1}]\cdot\mathbb E\left[\prod_{j\gt1}(-1)^{x_j}\,g\right]=0\cdot(\dots)=0$, because $x_1$ is independent of the rest. $\square$
>
> **(b)** Information gain 0 for every first split, and for every further one until the *last* bit of a branch: greedy search is blind (P4.1). A sum of stumps is a sum of functions of one bit each, and each has correlation zero with $y$; also GAMs are hopeless (P4.7). The full tree works, and needs $2^d$ leaves.
>
> **(c)** Unit $k$ fires if at least $k$ bits are on, $k=1,\dots,d$. With $n$ bits on, the first $n$ units fire. Output weights $+1,-1,+1,\dots$ give $1$ for odd $n$ and $0$ for even $n$. No contradiction: the theorem (P7.7) counts circuits of AND and OR gates, and a threshold unit is a stronger gate. *"Shallow" and "deep" are words relative to the building blocks.* This is exactly Bengio's first open question (P12.8).
>
> **(d)** A binary tree of two-input XORs: $d-1$ of them, depth $\log_2d$. Each XOR needs 3 threshold units, so $3(d-1)=27$ for $d=10$. (Block 19 pads odd levels with zeros and uses 33.) Change the task a little, say to the parity of the *products* of neighbours: the counting trick of (c) no longer works with one hidden layer, while (d) only needs one more level.
>
> **(e)** The RBF machine believes that *near inputs have equal labels*. For parity the opposite is true: each of the 10 nearest neighbours, one bit away, has the **other** label. About 7 or 8 of them are in the training set and vote, all of them wrongly. The machine is not stupid. Its prior is exactly wrong for this world. Bengio's argument against local generalization (FTML §3) is visible here in one number, and so is No Free Lunch: turn its answers around, and you have $86\%$.

```python
# Block 19 — Exam 9: parity defeats shallow sums, and yields to depth
import itertools
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.svm import SVC
d = 10; X = np.array(list(itertools.product((0, 1), repeat=d))); y = X.sum(1) % 2
c = 1 - 2 * y; rng = np.random.default_rng(0)        # parity as +1 / -1
g = rng.normal(size=2**(d - 1))[X[:, 1:] @ 2**np.arange(d - 1)]
print("correlation of parity with a random function of 9 of the 10 bits:",
      f"{abs((c * g).mean()):.0e}")
H = (X.sum(1)[:, None] >= np.arange(1, d + 1)) * 1   # unit k: at least k bits are on
print("10 threshold units, one hidden layer:  accuracy",
      ((H @ (-1.)**np.arange(d) > .5) == y).mean())
Z = X.copy(); units = 0                    # tree of 2-input XORs, 3 threshold units each
while Z.shape[1] > 1:
    if Z.shape[1] % 2: Z = np.c_[Z, 0 * Z[:, 0]]
    s = Z[:, ::2] + Z[:, 1::2]; Z = (s >= 1) * 1 - (s >= 2); units += 3 * Z.shape[1]
print("tree of XORs:                          accuracy", (Z[:, 0] == y).mean(),
      " with", units, "units")
i = rng.permutation(1024); tr, te = i[:768], i[768:]
stumps = GradientBoostingClassifier(max_depth=1, n_estimators=300, random_state=0)
for name, m in [("boosted stumps, 300", stumps),
                ("RBF support vector machine", SVC(C=100, gamma=.5))]:
    m.fit(X[tr], y[tr]); a, b = m.score(X[tr], y[tr]), m.score(X[te], y[te])
    print(f"{name:28s} train {a:.2f}   test {b:.2f}")
```

```text
correlation of parity with a random function of 9 of the 10 bits: 0e+00
10 threshold units, one hidden layer:  accuracy 1.0
tree of XORs:                          accuracy 1.0  with 33 units
boosted stumps, 300          train 0.53   test 0.40
RBF support vector machine   train 0.93   test 0.14
```

One more warning. We *wrote down* the weights of (c) and (d). Gradient descent from a random start has great difficulty in *finding* them for large $d$, for the reason of (a): as long as not all bits work together, there is no slope. "The network can represent it" and "the network will learn it" are two different sentences.

---

#### Problem 10 — Judging a policy from a log file, and three new problems

A shop shows one of two items. There are two types of visitors, $70\%$ type 1 and $30\%$ type 2. The true click rates, which nobody knows, are:

| | item 1 | item 2 |
|---|:-:|:-:|
| type 1 | 0.10 | 0.04 |
| type 2 | 0.02 | 0.12 |

The old system showed item 1 with probability $0.9$ to type 1 and $0.8$ to type 2. You propose: item 1 to type 1, item 2 to type 2. You have a log of 20 000 visits with type, item, click, and the probability with which the item was shown.

**(a)** Compute the true click rates of both policies. **(b)** A colleague takes the average click rate of each item from the log and predicts the new policy with it. Why does this fail? **(c)** Derive an unbiased estimate from the log alone. What does it require? **(d)** Estimate its standard error. **(e)** Later you have two advertisements with $8$ clicks in $100$ views and $3$ in $20$. What do UCB (mean plus two posterior deviations, uniform prior) and Thompson sampling show next?

> [!CHECKPOINT]
> **Answer 10.** **(a)** Old: $0.7(0.9\cdot0.10+0.1\cdot0.04)+0.3(0.8\cdot0.02+0.2\cdot0.12)=0.0658+0.0120=0.0778$. New: $0.7\cdot0.10+0.3\cdot0.12=0.106$, an improvement by one third.
>
> **(b)** Item 2 was shown to type 1 (7% of all visits) even more often than to type 2 (6%), so its average mixes both types. The colleague gets $0.0776$ and concludes "no improvement". The visitor type is a **confounder**: it influences what is shown *and* what is clicked (P6.11).
>
> **(c)** **Inverse propensity scoring.** Weight each visit by how much more often the new policy would have done the same:
>
> $$ \hat V=\frac1n\sum_ir_i\,\frac{\pi_{new}(a_i\mid x_i)}{\pi_{old}(a_i\mid x_i)},\qquad\mathbb E\hat V=\sum_xP(x)\sum_a\pi_{old}(a\mid x)\,\mathbb E[r\mid x,a]\,\frac{\pi_{new}(a\mid x)}{\pi_{old}(a\mid x)}=V_{new}. $$
>
> It is importance sampling (P6.9) in working clothes. It requires that the old policy did everything *sometimes* that the new one wants, $\pi_{old}\gt0$ where $\pi_{new}\gt0$, and that the probabilities were **logged**. A system that always showed its favourite leaves a log from which nothing can be learned. This is Goodfellow's feedback loop (§12.5.1.1) in statistical form.
>
> **(d)** Clicks are 0 or 1, so the second moment is $\sum_xP(x)\,\frac{p(x,a^*)}{\pi_{old}(a^*\mid x)}=\frac{0.7\cdot0.10}{0.9}+\frac{0.3\cdot0.12}{0.2}=0.0778+0.18=0.2578$. The variance is $0.2578-0.106^2=0.2466$, and $\sqrt{0.2466/20\,000}=0.0035$. A real experiment with as many visitors has $\sqrt{0.106\cdot0.894/20\,000}=0.0022$. So the log is worth about 40% of an experiment, and it costs nothing. Small $\pi_{old}$ makes it worthless quickly.
>
> **(e)** Posteriors $\mathrm{Beta}(9,93)$ and $\mathrm{Beta}(4,18)$: means $0.088$ and $0.182$, deviations $0.028$ and $0.080$. UCB scores: $0.144$ and $0.343$. It shows ad 2. Thompson shows ad 2 with probability $0.87$.

```python
# Block 20 — Exam 10: judging a new recommender from the log of the old one
import numpy as np
rng = np.random.default_rng(0)
ctx = np.array([.7, .3])                             # P(user type)
click = np.array([[.10, .04], [.02, .12]])           # P(click | type, item)
old, new = np.array([[.9, .1], [.8, .2]]), np.eye(2)         # P(item | type)
value = lambda pol: (ctx[:, None] * pol * click).sum()
print("true click rate: old", round(value(old), 4), " new", round(value(new), 4))
n, reps = 20000, 300; naive, ips = [], []
for _ in range(reps):
    x = (rng.random(n) < ctx[1]) * 1; a = (rng.random(n) < old[x, 1]) * 1
    r = rng.random(n) < click[x, a]
    naive.append(sum(r[a == k].mean() * new[x, k].mean() for k in (0, 1)))
    ips.append((r * new[x, a] / old[x, a]).mean())
print("item averages, ignoring the user:", f"{np.mean(naive):.4f}")
print("inverse propensity scoring:      ",
      f"{np.mean(ips):.4f} +- {np.std(ips):.4f} for one log of {n}")
# ad 1: 8 clicks in 100 views; ad 2: 3 clicks in 20 views; uniform prior
a, b = np.array([1 + 8, 1 + 3]), np.array([1 + 92, 1 + 17]); mean = a / (a + b)
th = rng.beta(a, b, (1000000, 2)); sd = np.sqrt(mean * (1 - mean) / (a + b + 1))
print("posterior mean", mean.round(3), " sd", sd.round(3),
      " Thompson shows ad 2 with probability", f"{(th[:, 1] > th[:, 0]).mean():.2f}")
print("UCB score, mean + 2 sd:", (mean + 2 * sd).round(3))
```

```text
true click rate: old 0.0778  new 0.106
item averages, ignoring the user: 0.0776
inverse propensity scoring:       0.1060 +- 0.0035 for one log of 20000
posterior mean [0.088 0.182]  sd [0.028 0.08 ]  Thompson shows ad 2 with probability 0.87
UCB score, mean + 2 sd: [0.144 0.343]
```

**And now the last part of the exit test.** Here are three problems that you have never seen. Take a sheet, and defend your model for each in one paragraph. Then compare. Another choice than mine is fine, if your paragraph names the *bet*, the *loss*, the *data* and the *failure*.

**(f)** *Hospital.* 900 patients, 40 laboratory values, a quarter of them missing. Predict who comes back within 30 days. A doctor must be able to check each decision.

**(g)** *Factory.* 50 000 pictures of metal parts without labels, 400 with labels, 11 kinds of scratches. A small computer at the machine has 30 ms for each picture.

**(h)** *Heating.* 20 office buildings, a sensor reading every 10 minutes for two years. The controller shall save energy without making people cold. There is a physical simulator that is roughly right.

> [!CHECKPOINT]
> **(f)** *Sparse logistic regression*, after the baseline "constant rate". Nine hundred patients with perhaps 150 returns can carry a handful of weights, not a network. My bet: effects are roughly additive in the log-odds, after taking logarithms of skewed values. Loss: Bernoulli likelihood with an $L_1$ or Gaussian prior, chosen by cross-validation *by patient*. Missing values: impute inside the folds, and add an indicator "was not measured", because *that a doctor did not order a test* is information. It is calibrated, and every decision is a sum that can be read aloud. I compare it with boosted trees; if they win by less than about two points, I keep the sum. Failure: correlated values make single weights unstable, so I bootstrap them. And it predicts; it does not say what would *help* (P6.11).
>
> **(g)** *A pretrained small ConvNet* (MobileNet, P9.4), fine-tuned with heavy augmentation that respects physics: rotations yes, if the part may lie in any direction; strong blur no, because it hides scratches. The 50 000 unlabelled pictures are not wasted: pretrain on them by predicting hidden parts (P11.10), or let the first model select the 500 most uncertain ones to be labelled next. Bet: edges and textures of everyday pictures are useful for metal. Loss: softmax with class weights, and as the metric recall at a fixed rate of false alarms, since a missed crack costs more. Split by *production day*. Failure: a new lamp over the belt. So I monitor the distribution of the inputs and keep a reject option (P1.10).
>
> **(h)** *Not reinforcement learning at first.* My actions change the data that I will see, so it is a control problem. But errors make people freeze, and the physics is roughly known. Step one: learn a **model**, a Gaussian process or a small network on the *residual* between simulator and sensors, with uncertainty. Step two: **plan** with it, minimizing energy plus a penalty for cold over the next few hours and replanning every 10 minutes: the Bellman idea with a short horizon (P12.1). Step three, only if this works: a policy learned *inside* the corrected simulator, tested first as a silent adviser. Bet: short-term physics is smooth. Failure: the optimizer finds the holes of the model, and exploits them. Hence limits that no learned part can overrule, and a comparison with the old controller, building by building.

### Scoring the Grand Exam

| Points (of 100) | What it says |
|---|---|
| **85 and more** | You see the threads and not only the methods. Go and read research papers; you have the tools |
| **65 to 84** | Solid. Look at which *problem numbers* are weak: 1, 5 and 10 are about acting; 2, 3 and 4 about probability; 6, 8 and 9 about architecture; 7 about theory |
| **40 to 64** | You know the parts, but not yet the bridges. Read the table of twins in P12.6, and rebuild each bridge with pencil and paper |
| **below 40** | No shame: this exam compresses twelve Parts. Take one problem per week, and begin each time at the Part that is quoted in the answer |

---

## P12.8 — Closing Perspectives: Is There a Simple Algorithm for Intelligence?

### Step 1 — Intuition

Look at the night sky like a person of the year 1600. The sun goes its regular way. The planets wander. A comet comes out of nowhere, burns for a week and disappears. Who would dare to say that *one* law governs all of them, and also the apple in the garden? A dreamer. And then came Newton, and the dreamer turned out to have asked for *too little*.

Michael Nielsen opens the appendix of his book with this story, and then asks our question. Is intelligence like the sky: a bewildering surface over a simple law? Or is it like a city: a thousand different solutions, grown in a thousand years, with no secret behind them?

> [!INTUITION]
> We have met both kinds of knowledge in this guide. The recursion of Problem 5 was like the sky: six algorithms, one law. The symptom table of P12.5 was like a city: twelve rows, each found by somebody who had suffered. Ask yourself which of the two felt more like *understanding*, and which one you will use on Monday.

### Step 2 — Visual mental model

How long is the description of a mind? Two ways to count, and they disagree by nearly nine orders of magnitude.

```
   bits
   10^17 |  ####   all connections of a brain:  10^14 connections x 10 numbers each
         |  ####   about 6 x 10^16 bits
         |  ####
   10^13 |  ####
         |  ####   the gap: a factor of about 500 000 000
         |  ####   must come from GROWING and LEARNING
   10^9  |  ####
         |  ####   ####   the genetic difference between human and chimpanzee brains:
   10^8  |  ####   ####   about 1.25 x 10^8 bits, as much as 16 megabytes
         +------------------------------------------------------------
            brain  recipe
```

### Step 3 — Full development

#### 8.1 Nielsen's calculation

Human and chimpanzee DNA differ in about 125 million of 3 billion base pairs. Each has four possible letters, so 2 bits: 250 million bits. Suppose that half of them concern the brain: **125 million bits**. English text carries about 1 bit per letter, so this is a text of 125 million letters, or 25 million words, some thirty Bibles. Much to read, but on a human scale.

Now the brain itself: about 100 trillion connections. With ten ordinary floating-point numbers for each of them we need $10^{14}\cdot10\cdot64\approx6\cdot10^{16}$ bits. The ratio is

$$ \frac{6.4\cdot10^{16}}{1.25\cdot10^{8}}\approx5\cdot10^{8}. $$

So the genes *cannot* contain the wiring. They can only contain principles: an architecture, a few learning rules, a good initialization. The rest must be learned.

Nielsen is careful, and we should be, too. The number is rough. It measures the *difference* to a chimpanzee, which is already a remarkable thinker. And a short recipe alone is no proof that the recipe is *understandable*.

> [!TEACHER NOTE]
> You have seen this picture before, in our own trade. The program that trains a large network fits on a few pages. The weights that it produces fill hard disks. In the language of P1.9: the *learning algorithm* has a short description, the *learned model* a long one, and the difference is paid by data. What the genome is to the brain, the training script is to the weights. This is an analogy and not a theorem, but it shows where to look for simplicity: in the **learner**, not in the learned.

#### 8.2 Evidence for, and evidence against

| For a simple algorithm | Against it |
|---|---|
| **The rewired ferrets.** In newborn ferrets the signals from the eyes were led to the part of the brain that normally *hears*. It developed maps for visual directions, and the animals could respond to light. So different regions may share one learning principle | The maps were less orderly and the tests coarse. We cannot ask a ferret how well it sees |
| **The short recipe**, as above | **Human universals.** All known cultures share many special behaviours, down to features of language such as verbs and pronouns. Much seems to be built in |
| **History of science.** The periodic table and natural selection brought order into chaos | **Anatomy.** Hundreds of regions with different structure. Minsky's *Society of Mind*: no single principle, the power comes from diversity |

His answer to Minsky is good: different *organs* do not prove different *laws*. Comets and planets look different as well.

And his verdict? He does not believe that intelligence will ever fit into a program of a thousand lines. But he recommends to **work as if it were so**. A pessimist may be right more often, but the optimist sets out and finds something, even if it is not what was looked for. We need *many* simple and powerful ideas. He closes with the mathematician Jack Schwartz, who was asked in a heated debate of the 1980s how near artificial intelligence was. Perhaps, he said, "one hundred Nobel prizes away".

In Chapter 6 Nielsen offers a strange and clever measuring stick, **Conway's law**: the structure of a system copies the structure of the community that builds it. Mature sciences have branches of branches, because their ideas are too deep for one head. In 2015 a single person could still know most of the deep ideas of deep learning. So, said Nielsen, the field is young. Apply the stick today, and you find separate communities for optimization, interpretability, alignment, hardware, evaluation, generative models. By this measure the field has grown up a good deal since.

#### 8.3 Mitchell's six questions (§1.3.1)

On page 15 of his book, in 1997, Mitchell listed what the field must answer. They make a fine final oral exam. Here is where we stand.

| Mitchell asks | What we can say now | Where | Still open |
|---|---|---|---|
| **1.** Which algorithms learn general functions, when do they converge, and which is best for which problem? | convergence for convex losses, tables, EM to local optima; No Free Lunch; the atlas | P1.2, P8.4, P12.2, P12.5 | why SGD works so well on nonconvex networks |
| **2.** How many training data are enough? | PAC and VC bounds; learning curves; scaling laws as an empirical fact | P1.12, Problem 7 | tight bounds for deep networks |
| **3.** How can prior knowledge guide learning, even when it is only *approximately* right? | Bayesian priors, explanation-based learning, tied weights, pretraining | P1.7, P4.3, P9.1, P8.9 | how to tell a *large* network a fact in one sentence, reliably |
| **4.** Which experience should come next? | version spaces, Gaussian processes, bandits, curricula | P1.2, P3.7, P12.4, P11.10 | exploration with sparse rewards |
| **5.** Which *function* should be learned at all, and can this choice be automated? | $Q$ instead of $V^*$ (P12.2); predicting hidden parts instead of labels (P11.10) | P12.2, P11.10 | what we *really* want is hard to write down as a loss |
| **6.** How can the learner change its own *representation*? | hidden layers; the whole of Parts 7 to 11 | P7.1, P11.1 | what the learned representation *means* |

Question 6 was a side remark in 1997. It became deep learning. *Perhaps one of today's side remarks is your subject.*

#### 8.4 Bengio's open questions (FTML §9.3)

In P11.10 we checked ten of his 27 questions of 2009 against the present. Here are some of the others, ordered by what they are really about.

| Group | His questions, shortened | Today |
|---|---|---|
| **Depth** | Do the depth theorems hold beyond logic gates and threshold units? (1) And for circuits that work in time? (3) | for ReLU networks there are theorems with exponentially many linear pieces (P7.7). For computation in time, a recurrent network *is* a deep circuit with tied layers. When depth is needed for *natural* tasks, no theorem says |
| **Optimization** | Could an easier, perhaps convex, problem replace RBMs and autoencoders? (8) Can one train without phases, purely online? (9) Does training fail to use very large data sets? (18) Do continuation methods help? (19) | convex: no, not at the same quality. Online and in one phase: yes, that is the normal case today. Very large data sets: larger networks use them. Continuation: as diffusion, a triumph |
| **Energy models** | How many Gibbs steps, and may the number grow? (10) Can we follow progress without the partition function? (12) Sparsity? (13) | more steps late in training, yes; annealed importance sampling; sparsity returned as a tool to *read* networks (P11.2) |
| **Probabilistic meaning** | What does a stack of denoising autoencoders model? (15) | a denoiser estimates the *score* $\nabla\log p$ (P11.2). One of the finest answers of the whole list |
| **Few labels** | How do we combine supervised and unsupervised criteria? (24, 25) | pretrain without labels, then fine-tune |
| **Brain** | Is there an analogue of contrastive divergence? (26) What about the many *feedback* connections of the cortex? (27) | open. Our best networks are still mostly one-way streets inside one step |

Underneath lie his three great themes: **global optimization** (can we find the good solution?), **disentangling the causes** (does each number of the code mean *one* thing in the world?), and **unsupervised learning at scale** (can we learn from the world without a teacher?). The third succeeded beyond all expectations. The first turned out to matter less than feared. The second remains, and it touches the do-operator of P6.11: a representation in which one can *change one cause* and leave the others alone. Nobody knows yet how to get it reliably from observation alone, and we know theorems which say that, without further assumptions, one cannot.

#### 8.5 What nobody in our seven books could know

*Beyond the library.* Our newest book is from 2016. Since then scale has done something that none of the seven predicted: networks trained on nothing but "guess the next word" can translate, write programs and solve exam problems. The questions have moved with them.

1. **Why does it generalize?** More parameters than examples, and still good. Problem 7(d) is the open wound of the theory.
2. **What does it know, and how do we read it?** We can look at every weight and understand almost none.
3. **Does it know what it does not know?** A fluent wrong answer is the failure from the Transformer row of P12.6. P12.5 offered tools for small models. For large ones much is missing.
4. **Does it want what we want?** Every reward is an approximation of a wish. "Reward winning, not capturing" was a remark about chess in P12.1. For systems that act in the world it is a research field of its own.
5. **Can it learn like a child**, from a thousand times fewer words, and by *acting*? Here reinforcement learning, causality and representation meet.

### Step 4 — Algorithmic recipe: how to go on learning

> [!KEY]
> 1. **Build small things from empty files.** One new algorithm per month, in NumPy, tested on a problem with a known answer.
> 2. **Derive before you read on.** When a paper says "it is easy to see", close it, and see it.
> 3. **Ask the seven questions** of P12.6 about every new method. Who is its twin?
> 4. **Predict before you run.** Write down the number that you expect. You learn only from the difference, and that is the TD error of a human being.
> 5. **Keep a book of mistakes.** Our lists of errata show that great authors make them. They become great by having them corrected.
> 6. **Explain it to somebody.** What you cannot explain simply, you do not own yet.
> 7. **Explore.** Your horizon is long, so the value of information is high (P12.4). Spend one day in ten on something without visible use.

### Step 5 — Cross-book synthesis: seven voices, one conversation

Imagine our authors at one table.

| Voice | The sentence that you should take with you (in my words) |
|---|---|
| **Mitchell** | Learning is a search, and without a bias there is no generalization |
| **Bishop** | Say what you believe, as a probability, and then compute honestly |
| **Murphy** | Every method is a special case of something. Find out of what |
| **Goodfellow, Bengio, Courville** | Dataset, cost, optimizer, model: four parts that you may exchange one at a time |
| **Nielsen** | Understand one small network completely, and you understand much of all the others |
| **Bengio** | The world is made of factors. Learn *them*, in layers, and few examples will go a long way |
| **Ng** | Stop debating, train something, and look at the errors |

They quarrel about the method. About one thing all seven agree: *a learner is defined by what it does with things it has never seen.* That holds for machines, and for you. This is why the exams of this guide never asked you to repeat.

### Step 6 — Pitfalls & checkpoints

> [!PITFALL]
> - **"The brain does it, so our networks should."** Aeroplanes do not flap their wings. The brain is a proof that it is *possible*, not a blueprint.
> - **"It is only statistics" and "it really understands".** Both sentences end the thinking. Ask instead: on which *new* cases does it succeed, and on which does it fail?
> - **Extrapolating a curve in either direction.** Experts announced the breakthrough in the 1960s and the end of neural networks in the 1970s.
> - **Confusing "no proof" with "no reason".** Much of deep learning is understood as medicine once was: by experiment, with good rules and few theorems. That is an invitation.

**Check yourself.** No calculation this time, and no official answers, only mine.

> [!CHECKPOINT]
> **(a)** Is the training script of a large language model a "simple algorithm for intelligence" in Nielsen's sense? **(b)** Which of Mitchell's six questions do you find most important, and why? **(c)** What would change your mind about Nielsen's question?
>
> *My answers.* **(a)** It is a strong hint for the optimist: a few pages of code, and abilities that nobody programmed. But the code is silent about the *data*, and these contain the written thought of millions of people. A child manages with far less. So perhaps we have found *a* simple algorithm that *extracts* intelligence, and not yet the one that *creates* it. **(b)** For me the fifth: what should be learned at all? All great steps of this guide were new *targets* rather than new optimizers: $Q$ instead of $V$, the residual instead of the function, the noise instead of the picture, the next word instead of the meaning. **(c)** For: one principle that learns to see, to speak and to move *with a child's amount of data*. Against: that every new ability always demands a new mechanism, for decades.

---

## Putting It All Together

### The seven threads of Part 12

1. **Value flows backwards.** A state is good because it leads to a good state. One line, $V=\max_a[r+\gamma V']$, carries planning, Q-learning and TD (P12.1 to P12.3).
2. **Label the doors, not the rooms.** $Q$ contains the model of the world that the agent does not have (P12.2).
3. **A contraction forgives every bad start.** The error shrinks by $\gamma$ per round, as long as each entry has its own drawer (P12.1, P12.2). Share the drawers, and the guarantee is gone (P12.4).
4. **Move a little towards the surprise.** $\hat Q\leftarrow\hat Q+\alpha\,(\text{target}-\hat Q)$. How far to look ahead is a question of bias and variance, and $\lambda$ is its knob (P12.3).
5. **Be as curious as you are uncertain, and as your future is long** (P12.4).
6. **Every model is a bet, every loss a noise model (or none), every penalty a belief** (P12.5, P12.6).
7. **No answer without a reason.** The reason survives when the question changes (P12.7).

### One table to place every idea

| If the difficulty is… | then the tool is… | and its price is… |
|---|---|---|
| the world is known, the plan is not | value or policy iteration | all states must be visited in each sweep |
| the world is unknown, states are few | Q-learning with a table | very many real steps |
| real steps are expensive | replay, a learned model (Dyna), a simulator | the model's errors are exploited |
| rewards and moves are noisy | decaying $\alpha_n$ with exponent 0.6 to 0.8 | slower than overwriting |
| rewards come late | TD(λ), traces, backwards replay | variance |
| too many states for a table | a network with replay and a frozen target | no theorem |
| continuous actions | policy gradient with a critic | variance; many episodes |
| no state at all, only choices | UCB, Thompson sampling | a little regret, forever logarithmic |
| a new policy, only old logs | inverse propensity scoring | logged probabilities; variance |
| which model for my data? | the five questions of P12.5 | one hour of thinking |
| a new method in a paper | the seven questions of P12.6 | ten minutes |
| a strange number in a report | its standard error (P12.7) | one line of arithmetic |

### Cross-Book Synthesis: who teaches what best

| Topic | Read first | Then | Why |
|---|---|---|---|
| MDP, $V^*$, Q-learning | **Mitchell §13.1–13.3** | — | the clearest first hour on the subject in any of our books |
| The convergence proof | **Mitchell §13.3.4** | P12.2, steps 2 and 3 | his idea, with the missing step |
| Influence diagrams, POMDP | **Murphy §10.6** | P6.1 | decisions as a part of a graphical model |
| Temporal differences | **Mitchell §13.5** | P12.3 | with the repaired recursion and the backward view |
| Bandits | **Murphy §5.7.3** | Goodfellow §12.5.1 | formulas there, the feedback loop here |
| Function approximation | **Mitchell §13.6** | P12.4 | the warning is from 1997 and still valid |
| Choosing a model | **Murphy §16.7** | Goodfellow Ch. 11, Ng Course 3 | experiments, then practice |
| Losses and priors | **Bishop Ch. 1, 3, 4** | Murphy Ch. 9, 13 | the cleanest derivations |
| Strategy | **Ng Course 3** | Nielsen Ch. 3 | the only systematic course on it |
| The great questions | **Nielsen, Appendix** | Bengio FTML §9.3, Mitchell §1.3 | three honest pages, a list, and six questions |

*What our library does not offer:* a full treatment of reinforcement learning. Its standard work is the book by Sutton and Barto, *Reinforcement Learning: An Introduction*. With Part 12 you can begin it in the middle.

### Rosetta vocabulary

| You read… | …it is the same as |
|---|---|
| cumulative discounted reward, return | $G_t=\sum_i\gamma^ir_{t+i}$ |
| value function, cost-to-go, utility, evaluation function | $V$, with the opposite sign for costs |
| action value, state–action value, quality | $Q(s,a)$ |
| advantage | $Q(s,a)-V(s)$ |
| planning, optimal control, dynamic programming | solving a *known* MDP |
| model-based, indirect | first learn $P$ and $r$, then plan |
| model-free, direct | learn $V$, $Q$ or $\pi$ from samples |
| backup, sweep, Bellman update | one application of $\mathcal T$ |
| bootstrapping (in RL) | learning a guess from a guess. *Not* the bootstrap of P1.11! |
| on-policy, off-policy | learn about the policy that acts, or about another one |
| critic, actor | $\hat V$ or $\hat Q$; the policy $\pi_{\boldsymbol\theta}$ |
| TD error, reward prediction error | $\delta_t$ |
| experience replay | training on stored transitions |
| one-armed bandit, slot machine, arm | an action without consequences for later states |
| contextual bandit, associative search | classification in which you see only the score of your own answer |
| regret | the loss against the best fixed choice |
| propensity | $\pi_{old}(a\mid x)$ |
| belief state | the posterior over the hidden state |
| episode, trial, rollout, trajectory | one run from start to end |
| absorbing state, terminal state | value 0, no actions |
| shaping | easier rewards on the way; compare curriculum (P11.10) |
| inductive bias, prior, architecture, hypothesis space | four words for the same bet |

### Part 12 Formula Sheet

**Return and values.** $V^\pi(s_t)=\sum_{i\ge0}\gamma^ir_{t+i}$; $\ |V|\le r_{\max}/(1-\gamma)$; horizon $\approx1/(1-\gamma)$; for a fixed policy $\mathbf v=(\mathbf I-\gamma\mathbf P_\pi)^{-1}\mathbf r_\pi$.

**Bellman.**

$$
\begin{aligned}
V^*(s)&=\max_a\Big[\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)V^*(s')\Big],\\
Q(s,a)&=\bar r(s,a)+\gamma\sum_{s'}P(s'\mid s,a)\max_{a'}Q(s',a')
\end{aligned}
$$

**Contraction.** $\lVert\mathcal TU-\mathcal TV\rVert_\infty\le\gamma\lVert U-V\rVert_\infty$; $\ \lVert\mathcal T^kV_0-V^*\rVert_\infty\le\gamma^k\lVert V_0-V^*\rVert_\infty$; stop with $\frac\gamma{1-\gamma}\lVert V_{k+1}-V_k\rVert_\infty$.

**Q-learning.** Deterministic: $\hat Q(s,a)\leftarrow r+\gamma\max_{a'}\hat Q(s',a')$, error $\le\gamma^k\Delta_0$ after $k$ intervals. Noisy:

$$
\hat Q\leftarrow(1-\alpha_n)\hat Q+\alpha_n\Big[r+\gamma\max_{a'}\hat Q(s',a')\Big],\qquad\sum_n\alpha_n=\infty,\quad\sum_n\alpha_n^2\lt\infty
$$

With $\alpha_n=\frac1{1+n}$ the error falls only like $n^{-(1-\gamma)}$.

**Temporal differences.** $\delta_t=r_t+\gamma\hat V(s_{t+1})-\hat V(s_t)$; $\ G_t-\hat V(s_t)=\sum_{k\ge0}(\gamma\lambda)^k\delta_{t+k}$;

$$
Q^\lambda(s_t,a_t)=r_t+\gamma\Big[(1-\lambda)\max_a\hat Q(s_{t+1},a)+\lambda\,Q^\lambda(s_{t+1},a_{t+1})\Big]
$$

Trace: $e\leftarrow\gamma\lambda e$, $\ e(s_t)\leftarrow e(s_t)+1$, $\ \hat V\leftarrow\hat V+\alpha\delta_te$. With a network: $\mathbf e\leftarrow\gamma\lambda\mathbf e+\nabla_{\mathbf w}\hat V(s_t)$.

**Function approximation.** $\mathbf w\leftarrow\mathbf w+\alpha\,(y-\hat Q)\,\nabla_{\mathbf w}\hat Q$ with $y=r+\gamma\max_{a'}\hat Q(s',a';\mathbf w^-)$ treated as constant.

**Policy gradient.** $\nabla J=\mathbb E\big[\sum_t\gamma^t(G_t-b(s_t))\nabla\log\pi_{\boldsymbol\theta}(a_t\mid s_t)\big]$; softmax scores: $\nabla\log\pi=\text{one-hot}-\boldsymbol\pi.$

**Bandits.** $R_T=\sum_k\Delta_kn_k(T)$. UCB1: $\bar x_k+\sqrt{2\ln t/n_k}$. Bayesian: $\mu_k+\lambda\sigma_k$. Thompson: one sample per posterior, take the best. Lower bound: $\sum_k\frac{\Delta_k}{\mathrm{KL}(\mu_k\Vert\mu^*)}\ln T$.

**Off-policy evaluation.** $\hat V=\frac1n\sum_ir_i\,\pi_{new}(a_i\mid x_i)/\pi_{old}(a_i\mid x_i)$.

**Atlas.** Total variance = noise + ignorance: $\sigma^2(\mathbf x)=\beta^{-1}+\mathbf x^\top\mathbf S_N\mathbf x$. Conformal: $q$ = the $\lceil(n+1)(1-\alpha)\rceil$-th smallest residual.

**Loss and prior.** loss $=-\log p(y\mid f)$, penalty $=-\log p(\mathbf w)$. Sum of $\frac12(y-f)^2$ plus $\lambda\lVert\mathbf w\rVert^2$: $\tau^2=\sigma^2/2\lambda$. Mean of $\frac12(y-f)^2$ plus $\frac\lambda2\lVert\mathbf w\rVert^2$: $\tau^2=\sigma^2/(N\lambda)$.

**Quiz kit.** Size $\lfloor(n+2p-f)/s\rfloor+1$; transposed $(n-1)s+f-2p$; parameters $(f^2c+1)\cdot$filters; IoU $=\frac{\text{overlap}}{A+B-\text{overlap}}$; separable ratio $\frac1{n_C'}+\frac1{f^2}$; dev set: $\sqrt{\ln(2M/\delta)/2n}$.

### Corrections to the source books used in this Part

| Place | Printed | Should be |
|---|---|---|
| Mitchell §13.5, recursion for $Q^\lambda$ | $(1-\lambda)\max_a\hat Q(s_t,a_t)$ | $(1-\lambda)\max_a\hat Q(s_{t+1},a)$: the maximum must run over $a$, in the *next* state |
| Mitchell §13.5, remark below it | if $\hat Q=Q$, then $Q^\lambda$ is the same for all $\lambda$ | only if the later actions are optimal, too. After an exploring action the longer estimates are smaller (Question 7 below) |
| Mitchell §13.3.5 | $P(a_i\mid s)\propto k^{\hat Q(s,a_i)}$ with $k\gt0$ prefers good actions | with $k\gt1$. For $k\lt1$ it prefers the bad ones |
| Mitchell §13.3.4, proof | "updated entries improve by $\gamma$", then directly "after the interval *all* errors are at most $\gamma\Delta_0$" | add: the largest error never grows, so entries that wait are still bounded by $\Delta_0$ (P12.2, step 2) |
| Mitchell, Exercise 13.2(b) | does not alter $V^*(s,a)$ | $V^*(s)$; it has one argument |
| Ng, thirteen quizzes | fifteen places | see the list E1 to E15 in P12.7 |

And four statements that are right, but need a footnote.

| Statement | The footnote |
|---|---|
| Mitchell Eq. 13.11: $\alpha_n=1/(1+visits)$ converges | yes, but like $n^{-(1-\gamma)}$; for $\gamma$ near 1 nobody lives so long (P12.3) |
| Murphy §5.7.3.1: Gittins indices solve the trade-off optimally | for *independent* arms and *discounted* rewards without end |
| Goodfellow §1.2.2: 5000 examples per category | as of 2016, and without pretraining (P12.5) |
| Nielsen Ch. 6: one person can master most deep ideas of the field | it was true in 2015 |

---

## Part 12 Mastery Exam

*Closed book. Three hours. Paper, pencil and a calculator. The Grand Exam in P12.7 asked for bridges; this one asks whether the pillars stand. All numbers are recomputed in Block 21.*

### Section A — Planning in a known world

**Question 1 (values).** (a) A machine pays 3 in every step, forever, $\gamma=0.95$. Its value? (b) Another pays nothing for three steps and then a single 100. Its value? (c) Which $\gamma$ would make you indifferent between 3 per step forever and a single 100 *now*? (d) State the Markov property, and repair this: "The state is the position of the robot arm", for a task that depends on its velocity.

> [!CHECKPOINT]
> **Answer 1.** (a) $3/0.05=60$. (b) $0.95^3\cdot100=85.7$.
>
> (c) $3/(1-\gamma)=100$, so $\gamma=0.97$.
>
> (d) Next state and reward depend only on the present state and action. Put the velocity, or the last two positions, into the state.

**Question 2 (policy iteration by hand).** Two states, $\gamma=0.5$. Under policy $\pi$: $\mathbf P_\pi=\begin{pmatrix}0.8&0.2\\0.4&0.6\end{pmatrix}$, $\mathbf r_\pi=(1,0)$. (a) Compute $\mathbf v$. (b) In state 2 there is a second action: pay $0.2$ and go to state 1 for sure. Is it better? (c) Evaluate the new policy. (d) Is it optimal?

> [!CHECKPOINT]
> **Answer 2.** (a) $\mathbf I-\gamma\mathbf P_\pi=\begin{pmatrix}0.6&-0.1\\-0.2&0.7\end{pmatrix}$, determinant $0.40$, so $\mathbf v=\frac1{0.4}(0.7,\,0.2)=(1.75,\,0.5)$.
>
> (b) $-0.2+0.5\cdot1.75=0.675\gt0.5$. Yes.
>
> (c) $v_2=-0.2+0.5v_1$ and $0.6v_1=1+0.1v_2$ give $v_1=0.98/0.55=1.7818$, $v_2=0.6909$. Both states gained, also state 1, where nothing was changed.
>
> (d) The old action in state 2 is now worth $0.5(0.4\cdot1.7818+0.6\cdot0.6909)=0.564\lt0.691$. Nothing changes any more, so yes (state 1 has only one action).

**Question 3 (contraction).** (a) Prove $|\max_af(a)-\max_ag(a)|\le\max_a|f(a)-g(a)|$. (b) $\gamma=0.9$ and the first error is 100. How many sweeps until it is surely below 1? (c) The last sweep changed no entry by more than $0.05$. How wrong can the table still be? (d) Which step of the theorem fails for $\gamma=1$?

> [!CHECKPOINT]
> **Answer 3.** (a) Let $a_1$ maximize $f$: $\max f-\max g\le f(a_1)-g(a_1)\le\max|f-g|$. Exchange the roles.
>
> (b) $0.9^k\lt0.01$, $k\gt43.7$, so 44.
>
> (c) $\frac{0.9}{0.1}\cdot0.05=0.45$.
>
> (d) The factor is 1, so distances need not shrink. Uniqueness fails as well: with zero rewards every constant table is a fixed point.

### Section B — Learning from experience

**Question 4 (true or false, with a reason).** (a) Who knows $V^*$ exactly can act optimally. (b) Q-learning can learn the best policy while the agent acts at random. (c) In a deterministic world each update makes the updated entry better. (d) A small constant $\alpha$ makes Q-learning converge in a noisy world. (e) Theorem 13.1 holds for a network, if it is large enough. (f) $\varepsilon$-greedy with $\varepsilon=0.1$ finds everything in reasonable time.

> [!CHECKPOINT]
> **Answer 4.** (a) False: one also needs $r$ and $\delta$ to look one step ahead. $Q$ contains them.
>
> (b) True: the $\max$ makes it off-policy, as long as all pairs are visited again and again.
>
> (c) False: it may read from a bad neighbour. Only the *largest* error cannot grow.
>
> (d) False: it ends in a cloud around the truth, since $\sum\alpha^2=\infty$.
>
> (e) False: an update changes other entries as well. Size does not repair that.
>
> (f) False: in the corridor of P12.2 an expedition of five steps against the current preference had the probability $3\cdot10^{-7}$.

**Question 5 (one noisy update).** $\hat Q(s,a)=12$; this is visit number 4. You see $r=-2$ and the best next entry is 20, $\gamma=0.8$. The new value (a) with Mitchell's rate, (b) with $(1+n)^{-0.7}$? (c) After $n$ visits with fixed targets, which share does the *initial* value still have under Mitchell's rate?

> [!CHECKPOINT]
> **Answer 5.** The target is $-2+16=14$. (a) $\alpha=0.2$: $12.4$. (b) $\alpha=5^{-0.7}=0.324$: $12.648$. (c) $\frac1{n+1}$: it counts as one observation.

**Question 6 (TD by hand).** An episode visits $s_1,s_2,s_3$ and ends. $\hat V=(2,4,3)$, rewards $1,0,5$, $\gamma=0.9$, $\lambda=0.5$. (a) The three TD errors. (b) The total correction of each state for $\alpha=1$, with the table held fixed. (c) Check $s_1$ with the recursion for $G_t$. (d) What would Monte Carlo say for $s_1$?

> [!CHECKPOINT]
> **Answer 6.** (a) $\delta_1=1+3.6-2=2.6$; $\delta_2=0+2.7-4=-1.3$; $\delta_3=5-3=2$.
>
> (b) With $\gamma\lambda=0.45$: $s_3$: $2$. $s_2$: $-1.3+0.9=-0.4$. $s_1$: $2.6-0.585+0.405=2.42$.
>
> (c) $G_3=5$; $G_2=0.9(0.5\cdot3+0.5\cdot5)=3.6$; $G_1=1+0.9(0.5\cdot4+0.5\cdot3.6)=4.42$, and $4.42-2=2.42$.
>
> (d) The true return is $1+0+0.81\cdot5=5.05$, so the correction is $3.05$.

**Question 7 (long looks and exploration).** The table is *perfect*, $\hat Q=Q$, in a deterministic world. At time $t+1$ the agent explores and takes an action that is $5$ worse than the best one; $\gamma=0.9$. (a) By how much do $Q^{(1)}(s_t,a_t)$ and $Q^{(2)}(s_t,a_t)$ differ? (b) What does this mean for $Q^\lambda$ with $\lambda\gt0$? (c) Name a cure.

> [!CHECKPOINT]
> **Answer 7.** (a) $Q^{(1)}=r_t+\gamma\max_aQ(s_{t+1},a)$ is exact. $Q^{(2)}=r_t+\gamma\left[r_{t+1}+\gamma\max_aQ(s_{t+2},a)\right]=r_t+\gamma Q(s_{t+1},a_{t+1})$. The difference is $0.9\cdot5=4.5$.
>
> (b) It spoils a perfect table: the estimate of $(s_t,a_t)$ is punished for a later experiment. Mitchell's remark that all $\lambda$ agree for $\hat Q=Q$ needs optimal later actions.
>
> (c) Cut the trace whenever the agent explores, or learn the values of the policy that really acts.

### Section C — Sharing, choosing, exploring

**Question 8 (divergence).** Two states share one weight, $\hat V(1)=w$, $\hat V(2)=3w$, all rewards are 0. (a) For which $\gamma$ does training on the transition $1\to2$ alone explode? (b) $\gamma=0.9$, $\alpha=0.1$: by which factor has $w$ grown after 20 steps? (c) Now state 2 is also updated, with the transition $2\to2$: once, or twice, for each update of state 1. What happens? (d) Name the three ingredients.

> [!CHECKPOINT]
> **Answer 8.** (a) The factor is $1+\alpha(3\gamma-1)$: explosion for $\gamma\gt\frac13$.
>
> (b) $1.17^{20}=23.1$.
>
> (c) One update of state 2 multiplies $w$ by $1-\alpha\cdot9(1-\gamma)=0.91$. Once: $1.17\cdot0.91=1.065\gt1$, still an explosion. Twice: $0.969\lt1$, convergence. *How often* each state is trained decides, and that is what "off-policy" disturbs.
>
> (d) Function approximation, bootstrapping, off-policy data.

**Question 9 (bandits).** After 200 visitors: arm A has 12 successes in 150 trials, arm B has 5 in 50. (a) Which arm does UCB1 show? (b) The posteriors and their means, uniform priors. (c) What would Thompson sampling do? (d) In P12.4 we tried a new restaurant *once* against an old one with $m=0.6$. Show that for $m=0.7$ one single trial is never worth it, however long the holiday. Does this mean that one should not explore?

> [!CHECKPOINT]
> **Answer 9.** (a) A: $0.08+\sqrt{2\ln200/150}=0.346$. B: $0.10+\sqrt{2\ln200/50}=0.560$. So B.
>
> (b) $\mathrm{Beta}(13,139)$ and $\mathrm{Beta}(6,46)$, means $0.086$ and $0.115$.
>
> (c) B with probability $0.72$, A with $0.28$.
>
> (d) After one good evening the expectation is $\frac23\lt0.7$: even the best result would not change your decision, so the information is worthless. But two good evenings give $\frac34\gt0.7$. So the *plan* "try again if the first was good" can pay. *Information has value only if some result would change what you do*, and sometimes one must buy it in larger portions.

**Question 10 (policy gradient).** Softmax policy with scores $(1,0)$. Action 2 is drawn, the return is 3, the baseline 1. (a) The gradient estimate. (b) Show that a baseline does not change the mean. (c) Why does the unknown world $P(s'\mid s,a)$ not appear?

> [!CHECKPOINT]
> **Answer 10.** (a) $\boldsymbol\pi=(0.731,\,0.269)$, and $2\cdot\left((0,1)-\boldsymbol\pi\right)=(-1.462,\,1.462)$.
>
> (b) $\mathbb E[b\,\nabla\log\pi]=b\sum_a\pi\frac{\nabla\pi}{\pi}=b\,\nabla\sum_a\pi=b\,\nabla1=0$.
>
> (c) $\log p(\tau)$ is a sum, and the terms $\log P$ do not depend on $\boldsymbol\theta$.

### Section D — Atlas, table, outlook

**Question 11 (losses and beliefs).** (a) The observations are $1,2,10$. Which constant minimizes the sum of squares, of absolute errors, and of the pinball loss with $q=0.9$? (b) Which noise model belongs to each? (c) Why is there none for the hinge? (d) You minimize the *mean* of $\frac12(y-f)^2$ over $N=200$ examples plus $\frac\lambda2\lVert\mathbf w\rVert^2$ with $\lambda=0.01$; the noise variance is $0.4$. Which prior variance do you believe in?

> [!CHECKPOINT]
> **Answer 11.** (a) Mean $4.33$, median $2$, the 0.9-quantile $10$.
>
> (b) Gaussian, Laplace, asymmetric Laplace.
>
> (c) $e^{-\max(0,1-f)}+e^{-\max(0,1+f)}$ depends on $f$, so it cannot be normalized by a constant.
>
> (d) Multiply by $N/\sigma^2$: the penalty becomes $\frac{N\lambda}{2\sigma^2}\lVert\mathbf w\rVert^2=\frac1{2\tau^2}\lVert\mathbf w\rVert^2$, so $\tau^2=\frac{0.4}{2}=0.2$. With the same $\lambda$ and more data you believe in a *narrower* prior. Did you want that?

**Question 12 (atlas).** Name a first model and its bet. (a) 2 million rows of a bank, 60 columns, "will the customer leave?" (b) 80 labelled and 30 000 unlabelled sound recordings of engines. (c) 10 years of monthly sales of one product. (d) A robot arm with a perfect simulator. (e) For one of them, describe the leak that you fear most.

> [!CHECKPOINT]
> **Answer 12.** (a) Gradient-boosted trees, baseline logistic regression. Bet: thresholds and interactions of meaningful columns.
>
> (b) A network pretrained on sound, or on the 30 000 recordings without labels; a small classifier on top. Bet: what explains the sounds also separates the faults.
>
> (c) "The same month last year" as a baseline, then a small linear state-space model with trend and season. 120 numbers do not feed a Transformer.
>
> (d) Plan with the simulator; if that is too slow, learn a policy inside it, with randomized friction and masses.
>
> (e) For (a): a column such as "date of the closing letter" that exists only for customers who have already left.

**Question 13 (honest uncertainty).** Nine held-out residuals: $0.3,\,0.1,\,0.9,\,0.4,\,0.2,\,1.5,\,0.6,\,0.5,\,0.8$. (a) The conformal 80% interval around a prediction of $7.0$. (b) What exactly is guaranteed, and under which assumption? (c) Why can nine residuals never give a 95% interval?

> [!CHECKPOINT]
> **Answer 13.** (a) $\lceil10\cdot0.8\rceil=8$; the eighth smallest is $0.9$. Interval $[6.1,\,7.9]$.
>
> (b) On average over calibration sets and new points the interval contains the truth in at least 80% of the cases, if old and new examples are exchangeable. Not for each single $\mathbf x$.
>
> (c) $\lceil10\cdot0.95\rceil=10\gt9$. The new residual is the largest of ten with probability 10%, and then no observed residual covers it. The honest answer is an infinite interval.

**Question 14 (essay, half a page).** "The brain has $10^{14}$ connections, so a simple theory of learning is impossible." Use Nielsen's count, the description length of P1.9, and one counter-argument against yourself.

> [!CHECKPOINT]
> **Answer 14.** *A good answer contains:* the difference between the description of the *learner* and that of the *learned*; the genetic budget of about $10^8$ bits against some $6\cdot10^{16}$ bits of wiring, so most of it must come from development and experience; the parallel of training script and weights; and as an honest counter-argument, that $10^8$ bits are *not* simple for a human reader, that the chimpanzee's share was left out, and that specialized regions (Minsky) may mean many small principles instead of one.

### Check the arithmetic

```python
# Block 21 — The numbers of the Part 12 Mastery Exam
import numpy as np
rng = np.random.default_rng(0)
# Q2: evaluate a policy, improve it, evaluate again
G, P, r = .5, np.array([[.8, .2], [.4, .6]]), np.array([1., 0.])
v = np.linalg.solve(np.eye(2) - G * P, r); print("Q2  v =", v, end="")
P[1], r[1] = [1, 0], -.2
print("  after improvement", np.linalg.solve(np.eye(2) - G * P, r).round(4))
# Q3: sweeps until the error is below 1, and the stopping bound
print("Q3  sweeps", int(np.ceil(np.log(100) / -np.log(.9))), "  bound", round(9 * .05, 2))
# Q5: one noisy update with two learning rates
print("Q5 ", [round(12 + a * (-2 + .8 * 20 - 12), 3) for a in (1 / 5, 5**-.7)])
# Q6: TD errors, lambda-corrections by the sum and by the recursion
V, R, g, lam = [2., 4., 3., 0.], [1., 0., 5.], .9, .5
d = [R[t] + g * V[t + 1] - V[t] for t in range(3)]
by_sum = [sum((g * lam)**(k - t) * d[k] for k in range(t, 3)) for t in range(3)]
T = 0.; by_rec = []
for t in (2, 1, 0): T = R[t] + g * ((1 - lam) * V[t + 1] + lam * T); by_rec.append(T - V[t])
print("Q6  delta", np.round(d, 3), " sum", np.round(by_sum, 3),
      " recursion", np.round(by_rec[::-1], 3))
# Q7: one weight, V(1) = w and V(2) = 3w
up, down = 1 + .1 * (3 * .9 - 1), 1 - .1 * 9 * (1 - .9)
print("Q7  20 steps:", round(up**20, 1), "  one visit of state 2 per step:",
      round(up * down, 4), "  two visits:", round(up * down**2, 4))
# Q8: two arms after 200 rounds
s, n = np.array([12, 5]), np.array([150, 50]); a, b = 1 + s, 1 + n - s
th = rng.beta(a, b, (1000000, 2))
print("Q8  UCB1", (s / n + np.sqrt(2 * np.log(200) / n)).round(3), " posterior means",
      (a / (a + b)).round(3), f" P(B is better) = {(th[:, 1] > th[:, 0]).mean():.2f}")
# Q9: REINFORCE for scores (1, 0), action 2, return 3, baseline 1
p = np.exp([1., 0.]); p /= p.sum(); print("Q9 ", p.round(3), (2 * ([0, 1] - p)).round(3))
# Q11: what three losses estimate from the numbers 1, 2, 10
y, f = np.array([1., 2., 10.]), np.linspace(0, 11, 11001)[:, None]
for name, L in [("squares", (y - f)**2), ("absolute", abs(y - f)),
                ("pinball 0.9", np.maximum(.9 * (y - f), -.1 * (y - f)))]:
    print("Q11", name, round(float(f[L.sum(1).argmin(), 0]), 2), end="; ")
print("prior variance", round(.4 / (200 * .01), 2))
# Q12: a conformal interval from nine residuals
res = np.sort([.3, .1, .9, .4, .2, 1.5, .6, .5, .8])
print("Q12 q =", res[int(np.ceil(10 * .8)) - 1])
```

```text
Q2  v = [1.75 0.5 ]  after improvement [1.7818 0.6909]
Q3  sweeps 44   bound 0.45
Q5  [12.4, 12.648]
Q6  delta [ 2.6 -1.3  2. ]  sum [ 2.42 -0.4   2.  ]  recursion [ 2.42 -0.4   2.  ]
Q7  20 steps: 23.1   one visit of state 2 per step: 1.0647   two visits: 0.9689
Q8  UCB1 [0.346 0.56 ]  posterior means [0.086 0.115]  P(B is better) = 0.72
Q9  [0.731 0.269] [-1.462  1.462]
Q11 squares 4.33; Q11 absolute 2.0; Q11 pinball 0.9 10.0; prior variance 0.2
Q12 q = 0.9
```

### Scoring yourself

| Result | What to do next |
|---|---|
| Problem 1 and the three paragraphs of Problem 10 perfect (the exit test), and at least 11 questions here solid | you have finished the guide |
| Questions 1 to 3 weak | solve the grid of the figure by hand for two sweeps, then reread the contraction proof in P12.1 |
| Questions 4 to 7 weak | invent a world with three states, write its table, and update it with pencil and paper until nothing moves |
| Questions 8 to 10 weak | rerun Blocks 7 to 9 with other rates, and predict the table before you look |
| Questions 11 to 13 weak | write the seven answers of P12.6 for five algorithms, from memory |
| the quizzes of P12.7 weak in one course | go to the home Part named in the heading of that quiz |

---

## Farewell

When we began, in Part 1, a program played checkers against itself and adjusted six numbers. It did not know the word "strategy". After some thousand games it played better than a beginner. We asked: *what has it learned, and why does this work at all?*

Look how far this one question has carried us. The six numbers became a linear model, and the linear model received a prior. The prior grew into a distribution over functions. The functions learned to split, to vote, to cluster, to hide variables and to pass messages. Then came layers, and layers learned their own features; they learned to see, to remember, to attend, to imagine. And in this last Part the circle closed. The network of TD-Gammon plays against itself, like Samuel's program forty years before it, and adjusts its numbers by the difference between two of its own opinions.

It is the same idea. Only now you can prove why it works, say when it will not, write it from an empty file, and name its relatives.

There is a thought in P12.4 that I want to give you for the road. The value of an experiment depends on how much future is left to use its result. If you have read up to this line, you probably have a good deal of future, and now you have the tools to make experiments. Both together mean that for you, at this moment, *curiosity is the optimal policy.*

Most of what you will meet in the coming years has not been written yet. Some of it you will read and recognize: "ah, this is a bound", "this is a tied weight", "this is the same recursion again". Some of it will be new to everybody. And a little of it, I hope, will be yours.

Be exact in your calculations and generous with your explanations. Distrust every number that you have not checked, also those in this guide. And when you are stuck, do what every learner in these twelve Parts has done: make a guess, look at the error, and take a small step in the right direction.

*Now close the book, and go and build something.*
