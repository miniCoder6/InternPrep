# Part 9 — Convolutional Networks and Computer Vision

*Unified from Goodfellow–Bengio–Courville (Ch. 9, §7.9, §12.2), Nielsen (Ch. 6), Bishop (§5.5.6), Murphy (§16.5.1), Bengio's* Learning Deep Architectures for AI *(§4.5) and Andrew Ng's Course 4,* Convolutional Neural Networks *(weeks 1–4: slides, quizzes and labs).*

---

## Before we begin

Part 8 ended with a bill. A colour picture of $1000\times1000$ pixels has three million inputs, and one dense layer of 1000 units on top of it has **three billion weights**. It also ended with a small disaster: digits shifted by a single pixel ruined a classifier that had never seen them shifted.

Both problems have one cause. A dense network does not know that a picture is a picture. For it, the 3 million inputs are an unordered list. Shuffle all pixels with the same secret permutation, in training and in test, and a dense network learns *exactly as well as before*. You could not recognize your own mother in such a picture. The network never had the advantage that you lost.

This Part gives the network that advantage. We tell it three things that we know before seeing any data:

1. What matters is **local**. An edge is a relation between neighbours.
2. What is useful here is useful **there**. An edge detector for the upper left corner works in the lower right one.
3. Things are made of **parts**. Edges form corners, corners form eyes, eyes form faces.

The first two are a new kind of layer. The third is depth, which we already have.

> [!INTUITION]
> You are looking for a coin on a large carpet, in the dark, with a small torch. You do not build a carpet-sized lamp with one bulb for each square centimetre and train every bulb separately to recognize coins. You take **one** torch, learn once what a coin looks like in its light, and **slide** it over the carpet. The torch is the filter. Sliding is the convolution. The map of the places where your heart jumped is the feature map.

**What I assume.** Backpropagation in the form BP1–BP4 (P7.4); softmax with cross-entropy (P7.3); layer shapes (P7.2); He initialization (P8.1); dropout, weight decay, augmentation (P8.2); invariance (P8.3); momentum and Adam (P8.4); batch normalization (P8.6); transfer learning as an idea (P8.9). From the first Parts only the picture of inductive bias (P1.2) and of a prior (P1.7).

**What you should be able to do at the end** (the exit test from the syllabus):

1. For a $28\times28\times192$ input, give the output size and the parameter count of 32 same-padded $5\times5$ filters.
2. Insert a 16-channel $1\times1$ bottleneck, and compute how many multiplications it saves.

If these two are easy, the harder half is waiting in the Mastery Exam: the backward pass of a convolution, a residual block, non-max suppression by hand, and the gradient of a style cost.

### The map of the territory

```mermaid
flowchart LR
    A["<b>P9.1</b><br/>Convolution,<br/>pooling, priors"] --> B["<b>P9.2</b><br/>Inside the layer:<br/>backprop, variants"]
    B --> C["<b>P9.3</b><br/>LeNet, AlexNet,<br/>VGG"]
    C --> D["<b>P9.4</b><br/>ResNet, Inception,<br/>MobileNet"]
    D --> E["<b>P9.5</b><br/>Practice: data<br/>and transfer"]
    E --> F["<b>P9.6</b><br/>Detection<br/>YOLO"]
    E --> G["<b>P9.7</b><br/>Segmentation<br/>U-Net"]
    E --> H["<b>P9.8</b><br/>Faces, metric<br/>learning"]
    D --> I["<b>P9.9</b><br/>What they see,<br/>style transfer"]

    classDef layer fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef arch fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef task fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef look fill:#ede9fe,stroke:#6d28d9,color:#0f172a
    class A,B layer
    class C,D,E arch
    class F,G,H task
    class I look
```

*Blue: the layer. Orange: networks made of it. Green: tasks beyond "what is in the picture?". Purple: looking inside.*

| Module | Question it answers |
|---|---|
| **P9.1** Convolution, pooling, inductive biases | What do we know about pictures before seeing one, and how do we build it in? |
| **P9.2** Inside the layer | How does the gradient flow through a sliding window, and which relatives does the layer have? |
| **P9.3** Classic networks | How do shapes and parameter counts develop from LeNet to VGG? |
| **P9.4** Modern networks | How can a network be 150 layers deep, or small enough for a telephone? |
| **P9.5** Practical vision | I have 300 pictures and one laptop. What now? |
| **P9.6** Detection | Where is it, and how many are there? |
| **P9.7** Segmentation | Which pixels belong to it? |
| **P9.8** Faces and metric learning | Is this the same person, if I have seen this person only once? |
| **P9.9** Inside the network, style transfer | What has the network learned, and what has it in common with a cat's brain? |

### Notation, and a phrasebook for this Part

We keep Ng's conventions. A picture is a **volume** of height, width and channels, $n_H\times n_W\times n_C$. A batch has the shape $(m,n_H,n_W,n_C)$, which programmers call **NHWC** or *channels last*. Layer $l$ has filter size $f^{[l]}$, padding $p^{[l]}$, stride $s^{[l]}$ and $n_C^{[l]}$ filters:

$$
\mathbf A^{[l-1]}:\ (m,\;n_H^{[l-1]},\;n_W^{[l-1]},\;n_C^{[l-1]}),\qquad
\mathbf W^{[l]}:\ (f^{[l]},\;f^{[l]},\;n_C^{[l-1]},\;n_C^{[l]}),\qquad
\mathbf b^{[l]}:\ (1,1,1,\;n_C^{[l]}) .
$$

| Idea | This guide (Ng, TensorFlow) | Goodfellow et al. | Nielsen | PyTorch |
|---|---|---|---|---|
| a batch of activations | $(m,n_H,n_W,n_C)$ | $\mathsf V_{i,j,k}$: channel, row, column | one map at a time | $(m,n_C,n_H,n_W)$, **NCHW** |
| the filters | $(f,f,n_C^{prev},n_C)$ | $\mathsf K_{i,j,k,l}$: **output** channel, input channel, row, column | shared weights $w_{l,m}$ | $(n_C,n_C^{prev},f,f)$ |
| small weight array | filter | kernel | kernel, filter | kernel |
| what comes out | activation map, volume | feature map | feature map | feature map |
| no padding / size kept | valid / same | valid / same | — | `padding=0` / `padding=(f-1)//2` |
| patch that a unit sees | — | receptive field | local receptive field | — |
| nonlinearity | part of the CONV layer | separate "detector stage" | part of the layer | separate module |

> [!PITFALL]
> **Five traps of vocabulary.**
>
> - "Convolution" in every deep learning library is **cross-correlation**. The filter is not flipped (P9.1).
> - "$1\times1$ convolution" hides a number. Every filter reaches through *all* input channels, so it is really $1\times1\times n_C^{prev}$.
> - A layer with "32 filters" outputs 32 channels. The number of *input* channels never appears in its name, only in its parameter count.
> - "FLOPs" may count multiplications only, or multiplications and additions (twice as many). In this Part we count **multiplications**, as Ng does. Goodfellow's $267\,960$ operations in P9.1 are multiplications *and* additions.
> - Tables of boxes come as $(x,y)$ or as (row, column), with corners or with midpoints. Decide once, write it down, and suspect it first when a detector fails.

---


## P9.1 — Convolution, Pooling and Inductive Biases

### Step 1 — Intuition

Start with the bill. A $64\times64\times3$ thumbnail has $12\,288$ inputs, and Part 7 lived comfortably with that. A modest photograph has $1000\times1000\times3=3\,000\,000$. One dense layer with 1000 hidden units needs

$$
3\,000\,000\times1000=3\times10^9\ \text{weights, about 12 GB in single precision, for one layer.}
$$

Nobody has enough pictures to determine three billion numbers, and nobody wants to wait for the multiplications.

Now look at how *you* find a face in a photograph. You do not compare the whole photograph with a memory of whole photographs. You notice small things, a contour here, a dark spot there, and it does not matter where in the picture they are. So let the network do the same. Take a small window, $5\times5$ pixels. Learn 25 weights that light up on, say, a vertical edge. Slide this window over the picture and write down at every position how strongly it lights up. The result is itself a picture: a **map of vertical edges**.

$25$ weights and a bias. Not three billion. And the 26 numbers do not grow when the photograph grows.

> [!INTUITION]
> A dense layer hires a separate guard for every spot of the museum, and each guard must learn alone what a thief looks like. A convolutional layer writes **one** job description and copies it to every spot. Any guard who meets a thief improves the description for all of them. That is why it needs so few thieves to learn.

### Step 2 — Visual mental model

Lay the filter on the picture. Multiply the numbers that lie on top of each other. Add up. Write the sum down, move one step, repeat.

```text
   picture 6x6                  filter 3x3           output 4x4

  [10 10 10] 0  0  0             1  0 -1             0  30  30   0
  [10 10 10] 0  0  0     *       1  0 -1      =      0  30  30   0
  [10 10 10] 0  0  0             1  0 -1             0  30  30   0
   10 10 10  0  0  0                                 0  30  30   0
   10 10 10  0  0  0        "left side minus            ^^^^^^
   10 10 10  0  0  0         right side"            bright line where the edge is
```

The figure shows the whole pipeline of one layer, and in its right panel the residual block that we will need in P9.4.

![Convolutional Layer Spatial Pipeline and ResNet Residual Skip Block](figures/fig21_cnn_and_resnet_block.png)

*Panel A: an input volume, a filter that slides over it, the feature map after ReLU, and the pooled map, with the output size formula. Panel B: a residual block. The input takes a second road around two layers and is added before the last ReLU.*

A second picture is worth keeping, this time of the **connections**. Read it from below: each output sees three inputs, and equal letters are the *same* weight.

```text
   dense layer                       convolutional layer, k = 3

   s1  s2  s3  s4  s5                s1   s2   s3   s4   s5
   |\\/||\/||\/||/|                    \  /|\  /|\  /|\  /
   | every s sees  |                   b c a b c a b c a b     same a, b, c
   | every x: 25   |                    \|/  \|/  \|/  \|/     everywhere:
   | weights       |                 x1   x2   x3   x4   x5    3 weights
```

### Step 3 — Full development

#### The operation, and the matter of the flip

Mathematicians had convolution long before us. Goodfellow introduces it with a laser that tracks a spaceship. The sensor returns a noisy position $x(t)$ at every moment. To get a smooth estimate, average recent measurements, with weights $w(a)$ that depend on the *age* $a$ of the measurement:

$$
s(t)=(x*w)(t)=\int x(a)\,w(t-a)\,da,\qquad\text{discrete, in two dimensions:}\quad
(\mathbf I*\mathbf K)_{ij}=\sum_{m}\sum_{n}I_{m,n}\,K_{i-m,\,j-n}.
$$

Here $x$ is the **input**, $w$ the **kernel**, and the result the **feature map**. Notice the minus signs. As the index of the input grows, the index of the kernel falls. The kernel has been **flipped** in both directions. Substitute, and you can put the minus sign on the other factor:

$$
(\mathbf K*\mathbf I)_{ij}=\sum_m\sum_nI_{i-m,\,j-n}\,K_{m,n}.
$$

So the flip buys one thing: the operation is commutative. For writing proofs this is lovely. For a network it is worth nothing, since the kernel is *learned*. If the flipped kernel is the good one, gradient descent will find the flipped kernel. Hence all libraries leave out the flip, and compute the **cross-correlation**

$$
\boxed{\;Z_{ij}=\sum_{u=0}^{f-1}\sum_{v=0}^{f-1}A_{i+u,\;j+v}\,W_{u,v}+b\;}
$$

and call it convolution. So shall we.

> [!TEACHER NOTE]
> When does the difference matter? In three places. First, when you compare with a signal processing library: `scipy.signal.convolve2d` flips, `scipy.ndimage.correlate` does not. Second, when you use associativity, $(\mathbf A*\mathbf B)*\mathbf C=\mathbf A*(\mathbf B*\mathbf C)$. It holds for true convolution and fails for cross-correlation; Block 1a tests both. Third, in the backward pass: the gradient of a cross-correlation with respect to its input is a *true* convolution, flip included (P9.2). The flip that we threw out at the door comes back through the window.

#### Edge detection, by hand

The filter in the drawing above is a **vertical edge detector**. It computes the left column minus the right column. On constant ground the two cancel. At a bright-to-dark edge it returns $3\times10=30$, at a dark-to-bright edge $-30$. Rotate it by $90^\circ$ and it finds horizontal edges.

Ng's first example uses a picture without structure. Follow the first number yourself:

$$
\begin{pmatrix}\mathbf3&\mathbf0&\mathbf1&2&7&4\\\mathbf1&\mathbf5&\mathbf8&9&3&1\\\mathbf2&\mathbf7&\mathbf2&5&1&3\\0&1&3&1&7&8\\4&2&1&6&2&8\\2&4&5&2&3&9\end{pmatrix}*\begin{pmatrix}1&0&-1\\1&0&-1\\1&0&-1\end{pmatrix}=\begin{pmatrix}-5&-4&0&8\\-10&-2&2&3\\0&-2&-4&-7\\-3&-2&-3&-16\end{pmatrix},
$$

$$
Z_{11}=(3+1+2)-(1+8+2)=6-11=-5 .
$$

People have argued for decades about the best nine numbers. The **Sobel** filter weights the middle row twice; the **Scharr** filter uses $3,10,3$:

$$
\text{Sobel}=\begin{pmatrix}1&0&-1\\2&0&-2\\1&0&-1\end{pmatrix}=\begin{pmatrix}1\\2\\1\end{pmatrix}\begin{pmatrix}1&0&-1\end{pmatrix},\qquad\text{Scharr}=\begin{pmatrix}3&0&-3\\10&0&-10\\3&0&-3\end{pmatrix}.
$$

The factorization shows what Sobel does: smooth along the edge, take the difference across it. The deep learning answer to the whole debate is short. **Treat the nine numbers as parameters and learn them.** The network may find Sobel, or an edge at $73^\circ$, or something nobody has a name for.

#### Padding: what happens at the border

An $n\times n$ picture with an $f\times f$ filter has $n-f+1$ positions per direction. Two things are unpleasant about this. The picture **shrinks** at every layer; after a few layers nothing is left. And the **corner pixels** are used by one window only, while a pixel in the middle is used by $f^2$ of them. The border is almost thrown away.

The cure is to add a frame of $p$ zeros around the picture. There are three standard choices.

| Name | Padding per side | Output size | Character |
|---|---|---|---|
| **valid** | $p=0$ | $n-f+1$ | no invented data; shrinks |
| **same** | $p=\frac{f-1}2$ | $n$ | any depth possible; borders see some zeros |
| **full** | $p=f-1$ | $n+f-1$ | each pixel is used equally often; the border outputs see few real pixels |

"Same" follows from $n+2p-f+1=n$. It needs an odd $f$, or else an asymmetric frame. This is one reason why filters are $3\times3$, $5\times5$, $7\times7$. The other is that an odd filter has a middle pixel, and it is pleasant to say *where* a feature is. Goodfellow adds an observation from practice: the best amount of zero padding, measured by test accuracy, usually lies between valid and same.

The shrinking is not a detail. With a kernel of width 6 and 16 pixels in a row, valid convolution goes $16\to11\to6\to1$. Three layers, and it is over.

#### Stride: skipping positions

Move the window by $s$ pixels instead of one. The output becomes smaller by a factor of about $s$ in each direction. Computing at every position and then throwing most results away would give the same numbers, only more slowly.

How many positions are there? The first window starts at $0$. The $k$-th starts at $ks$ and must still fit: $ks+f\le n+2p$. The largest such $k$ is $\lfloor(n+2p-f)/s\rfloor$, and we count from zero:

$$
\boxed{\;n^{[l]}=\left\lfloor\frac{n^{[l-1]}+2p^{[l]}-f^{[l]}}{s^{[l]}}\right\rfloor+1\;}
$$

This is **the** formula of this Part. You will use it a hundred times. The floor says that a window which hangs over the edge is not computed.

> [!CHECKPOINT]
> Compute the output size: (a) $n=63$, $f=7$, $s=2$, $p=0$. (b) $n=7$, $f=3$, $s=2$, $p=0$. (c) $n=63$, $f=7$, $s=1$: which $p$ keeps the size? (d) $n=224$, $f=11$, $s=4$, $p=0$.
>
> **Answers.** (a) $\lfloor56/2\rfloor+1=29$. (b) $\lfloor4/2\rfloor+1=3$. (c) $p=3$. (d) $\lfloor213/4\rfloor+1=53+1=54$. Remember this last one. The AlexNet paper says 224, and its own drawing says 55 (P9.3).

#### Volumes: the filter goes all the way through

A colour picture has three channels. A filter then has three channels too: $3\times3\times3$. It does **not** slide along the channels. It covers all of them at once, gives $27$ products, and adds them to **one** number. One filter makes one flat map, however many channels come in.

$$
Z_{i,j,c}=\sum_{u=0}^{f-1}\sum_{v=0}^{f-1}\sum_{k=1}^{n_C^{prev}}A^{prev}_{\,is+u,\;js+v,\;k}\;W_{u,v,k,c}+b_c .
$$

For several features use several filters and stack their maps:

$$
\underbrace{(n\times n\times n_C)}_{\text{input}}\;*\;\underbrace{n_C'\ \text{filters of}\ (f\times f\times n_C)}_{\text{weights}}\;\longrightarrow\;\underbrace{(n-f+1)\times(n-f+1)\times n_C'}_{\text{output}} .
$$

A $6\times6\times3$ picture with two $3\times3\times3$ filters gives $4\times4\times2$. Then add one bias per filter and apply ReLU, and you have one layer. Compare with Part 7: $\mathbf W$ plays the same role in $\mathbf z=\mathbf W\mathbf a+\mathbf b$. Only the multiplication pattern is new.

> [!MATH]
> **Two counts to know by heart.** For a layer with $n_C$ input channels and $n_C'$ filters of size $f$, with output $n_H'\times n_W'$:
>
> $$\text{parameters}=(f\cdot f\cdot n_C+1)\,n_C',\qquad\text{multiplications}=\underbrace{n_H'\,n_W'\,n_C'}_{\text{numbers to compute}}\times\underbrace{f\cdot f\cdot n_C}_{\text{cost of each}} .$$
>
> The picture size is missing from the first formula. That is the point of the whole Part. It is present in the second: convolutions have few weights and cost much computation. In a dense layer both numbers are the same.
>
> Example: ten $3\times3$ filters on an RGB picture have $(27+1)\cdot10=280$ parameters, for a thumbnail and for a satellite photograph.

#### The three inductive biases

Goodfellow §9.2 names three ideas. Each is a belief about the world, cast into wiring.

**1. Sparse interactions.** Each output looks at $k$ inputs, not at all $m$. With $n$ outputs, the cost falls from $O(mn)$ to $O(kn)$. Does the network lose the global view? No: it gets it through depth. The units of layer 2 look at units that look at pixels. The region of the input that can influence a unit is its **receptive field**, and it grows with every layer. Direct connections are sparse; indirect connections reach far.

**2. Parameter sharing.** Every position uses the same $k$ weights. Storage falls from $kn$ to $k$. The computing time does not fall further, but learning becomes far more efficient: the training signal for one weight comes from every position of every picture. (This is the *hard* sharing of Goodfellow §7.9. The *soft* version, a penalty $\lVert\mathbf w^{(A)}-\mathbf w^{(B)}\rVert^2$ that merely pulls weights together, was in P8.2.)

**3. Equivariance to translation.** Sharing has a consequence that nobody has to teach the network. A function $f$ is **equivariant** to a transformation $g$ if

$$
f(g(x))=g(f(x)) .
$$

Transform first and compute then, or compute first and transform then: the result is the same. For cross-correlation and a shift by $\mathbf t$, $(T_{\mathbf t}A)_{ij}=A_{i-t_1,\,j-t_2}$, the proof takes one line:

$$
\big((T_{\mathbf t}A)\star W\big)_{ij}=\sum_{u,v}A_{i+u-t_1,\;j+v-t_2}W_{uv}=(A\star W)_{i-t_1,\;j-t_2}=\big(T_{\mathbf t}(A\star W)\big)_{ij} .
$$

Move the cat ten pixels to the right, and the map of cat ears moves ten pixels to the right.

> [!PITFALL]
> **Equivariance is not invariance.** Course notes, slides and even Murphy's text say that convolution gives "translation invariance". It does not. Under a shift the output *changes*; it changes in the same way as the input. **Invariance** means that the output does not change at all: $f(g(x))=f(x)$. You want invariance at the end ("cat", wherever it sits), and equivariance on the way ("ear at row 40", because the relative position of ear and eye matters). Convolution gives the second. Pooling, applied at last over the whole map, gives the first.
>
> And note what is missing: a convolution is **not** equivariant to rotation or to scaling. Block 1b measures it. Those must be learned, or taught by augmentation.

A small warning about the word "exact". The proof assumes an infinite picture. In reality the zeros at the border give a hint about the position. And with stride 2, a shift of the input by 1 pixel is half a pixel in the output, which does not exist. Only shifts by multiples of the total stride remain exact.

#### How much does it save? Goodfellow's edge detector

Take a picture of 280 rows and 320 columns, and subtract from each pixel its left neighbour. The output has $280\times319$ numbers.

| | As a convolution | As a dense matrix |
|---|---|---|
| numbers to store | 2 | $320\cdot280\cdot319\cdot280\approx8.0\times10^9$ |
| operations | $319\cdot280\cdot3=267\,960$ | $\approx1.6\times10^{10}$ |

The convolution is about $60\,000$ times cheaper in operations, and four *billion* times cheaper in storage. It is the same function.

#### Pooling

The typical layer has three stages: **convolution** (many linear responses), **detector** (ReLU), **pooling**. Pooling replaces the values of a neighbourhood by a summary. **Max pooling** with $f=2$, $s=2$ keeps the largest of each $2\times2$ block:

$$
\begin{pmatrix}1&3&2&1\\2&9&1&1\\1&3&2&3\\5&6&1&2\end{pmatrix}\xrightarrow{\ \max\ }\begin{pmatrix}9&2\\6&3\end{pmatrix},\qquad\xrightarrow{\ \text{average}\ }\begin{pmatrix}3.75&1.25\\3.75&2\end{pmatrix}.
$$

Read it as a question: *was the feature anywhere in this block?* The large number survives; where exactly it stood is forgotten.

- Pooling works on **each channel separately**. The number of channels stays the same.
- It has hyperparameters $f,s$ (usually $2,2$; sometimes $3,2$) and **no parameters**. Padding is rare.
- The output size follows the same boxed formula.

Forgetting the exact position gives **local invariance**. Goodfellow's example: the detector stage reads $(0.1,\,1,\,0.2,\,0.1)$. Max pooling over 3 neighbours with stride 1 gives $(1,1,1,0.2)$. Shift the input by one pixel, and the detector reads $(0.3,0.1,1,0.2)$: every value changed. The pooled output reads $(0.3,1,1,1)$: half of the values changed.

Pooling can also be done across *channels* instead of positions. If three filters have learned three rotated versions of a "5", the maximum over them responds to a 5 in any of the rotations. This is the maxout unit (P7.3): the network *learns* which transformation to become invariant to.

**Global average pooling** (GAP) reduces each complete map to its mean: $7\times7\times2048\to2048$. It has three virtues. It has no parameters, whereas a dense layer in the same place can have a hundred million (see VGG, P9.3). It accepts pictures of any size, because the output has one number per channel. And if there is one map per class, that map is a picture of *where* the network sees the class.

#### An infinitely strong prior

Now the idea of Goodfellow §9.4, which connects this Part with Part 1. A prior on the weights says which networks are plausible before we see data. Weight decay is a weak prior: "weights are probably small", and the data can overrule it. An **infinitely strong** prior forbids. The data have no say.

> [!KEY]
> A convolutional layer **is** a dense layer with an infinitely strong prior on its weights: *(i)* the weights of one unit equal those of its neighbour, shifted by one position, and *(ii)* all weights outside a small receptive field are zero. Pooling is an infinitely strong prior that each unit should be invariant to small translations.

You can see it by writing the convolution as a matrix. In one dimension, with kernel $(a,b,c)$ and valid padding:

$$
\mathbf s=\begin{pmatrix}a&b&c&0&0&0&0\\0&a&b&c&0&0&0\\0&0&a&b&c&0&0\\0&0&0&a&b&c&0\\0&0&0&0&a&b&c\end{pmatrix}\mathbf x .
$$

Of 35 entries, 20 are nailed to zero, and the other 15 are only 3 different numbers. A matrix that is constant along its diagonals is a **Toeplitz** matrix. In two dimensions one gets blocks of such matrices, arranged again in Toeplitz fashion. (Goodfellow calls the matrix *doubly block circulant*. This is the exact name if the picture wraps around at its borders.)

Two consequences follow, and both are practical.

- **A prior helps only if it is true.** If the exact position matters, pooling destroys the information and the network *underfits*. This is why some architectures pool on some channels only, and why segmentation needs the skip connections of P9.7. If the task combines things that are far apart, small filters in a shallow network are the wrong belief.
- **Compare like with like.** A network without convolution would learn even if we permuted all pixels. Such *permutation-invariant* models must discover the topology themselves. Benchmarks keep separate records for them.

The second point can be made into an experiment, and Block 3b does it: on permuted pixels the convolutional network loses, because its belief has become false.

> [!CHECKPOINT]
> Faces in passport photos are always centred: eyes at the top, mouth at the bottom. Which of the biases would you give up?
>
> **Answer.** Complete parameter sharing. An eye detector is useless at the chin. One can use a *locally connected* layer (local, but with separate weights at each place), at least in the upper layers. DeepFace, one of the first strong face networks, did this. The price is many more weights and hence many more pictures.

### Step 4 — Algorithmic recipe

1. **Input** $(m,n_H,n_W,n_C)$. Choose $f$, $s$, $p$ and the number of filters $n_C'$.
2. Pad. Slide. At each position: elementwise product of window and filter, over *all* channels; sum; add $b_c$.
3. ReLU. Store $\mathbf A^{prev}$ and $\mathbf Z$ for the backward pass.
4. Optionally pool, channel by channel.
5. As you go deeper: $n_H,n_W$ fall, $n_C$ rises. Typical pattern: CONV–CONV–POOL, repeated; at the end GAP or one or two dense layers, then softmax.
6. Before you train, write a table with four columns: shape, activations, parameters, multiplications.

```python
# Block 1a — sliding a filter: edges, padding, stride, and the flip
import numpy as np

def corr2d(x, w, p=0, s=1):
    """What deep learning calls convolution: no flip, one channel."""
    x = np.pad(x, p);  f = w.shape[0]
    nH, nW = (x.shape[0] - f) // s + 1, (x.shape[1] - f) // s + 1
    return np.array([[np.sum(x[i*s:i*s+f, j*s:j*s+f] * w) for j in range(nW)]
                     for i in range(nH)])

X = np.array([[3,0,1,2,7,4], [1,5,8,9,3,1], [2,7,2,5,1,3],
              [0,1,3,1,7,8], [4,2,1,6,2,8], [2,4,5,2,3,9]])
V = np.array([[1, 0, -1]] * 3)                       # vertical edge detector
print("Ng's 6x6 example:\n", corr2d(X, V))

half = np.array([[10, 10, 10, 0, 0, 0]] * 6)         # bright left, dark right
print("bright->dark, one row:", corr2d(half, V)[0],
      "| dark->bright:", corr2d(half[:, ::-1], V)[0])
sobel = np.array([[1, 0, -1], [2, 0, -2], [1, 0, -1]])
print("Sobel:", corr2d(half, sobel)[0], "| horizontal filter:", corr2d(half, V.T)[0])
print("Sobel = smoothing x difference:", np.array_equal(
      np.outer([1, 2, 1], [1, 0, -1]), sobel))

X7 = np.array([[2,3,7,4,6,2,9], [6,6,9,8,7,4,3], [3,4,8,3,8,9,7], [7,8,3,6,6,3,4],
               [4,2,1,8,3,4,6], [3,2,4,1,9,8,3], [0,1,3,9,2,1,4]])
W7 = np.array([[3, 4, 4], [1, 0, 2], [-1, 0, 3]])
print("stride 2:", corr2d(X7, W7, s=2).tolist())

size = lambda n, f, p, s: (n + 2 * p - f) // s + 1
for n, f, p, s in [(6,3,0,1), (6,3,1,1), (7,3,0,2), (227,11,0,4), (224,11,0,4), (63,7,0,2)]:
    print(f"n={n:3d} f={f:2d} p={p} s={s} -> {size(n, f, p, s)}")

# The flip: true convolution commutes and associates, cross-correlation does not
flip = lambda w: w[::-1, ::-1]
conv = lambda x, w: corr2d(np.pad(x, w.shape[0] - 1), flip(w))      # full, flipped
corr = lambda x, w: corr2d(np.pad(x, w.shape[0] - 1), w)            # full, not flipped
rng = np.random.default_rng(0)
a, b, c = (rng.integers(-3, 4, (3, 3)) for _ in range(3))
for name, op in (("convolution      ", conv), ("cross-correlation", corr)):
    print(name, "a*b == b*a:", np.array_equal(op(a, b), op(b, a)),
          "| (a*b)*c == a*(b*c):", np.array_equal(op(op(a, b), c), op(a, op(b, c))))
```

```text
Ng's 6x6 example:
 [[ -5  -4   0   8]
 [-10  -2   2   3]
 [  0  -2  -4  -7]
 [ -3  -2  -3 -16]]
bright->dark, one row: [ 0 30 30  0] | dark->bright: [  0 -30 -30   0]
Sobel: [ 0 40 40  0] | horizontal filter: [0 0 0 0]
Sobel = smoothing x difference: True
stride 2: [[91, 100, 88], [69, 91, 117], [44, 72, 74]]
n=  6 f= 3 p=0 s=1 -> 4
n=  6 f= 3 p=1 s=1 -> 6
n=  7 f= 3 p=0 s=2 -> 3
n=227 f=11 p=0 s=4 -> 55
n=224 f=11 p=0 s=4 -> 54
n= 63 f= 7 p=0 s=2 -> 29
convolution       a*b == b*a: True | (a*b)*c == a*(b*c): True
cross-correlation a*b == b*a: False | (a*b)*c == a*(b*c): False
```

The first matrix is Ng's. The stripe is $30$ for one direction of the edge and $-30$ for the other; Sobel gives $40$. The strided example comes from Ng's slide, where two of the nine results are miscalculated (83 and 127 instead of 88 and 117; see the corrections at the end). The last two lines show what the flip is for: algebra.

```python
# Block 1b — equivariance, invariance, and convolution as a constrained matrix
import numpy as np
from scipy.ndimage import correlate, maximum_filter, rotate
rng = np.random.default_rng(0)

x = np.zeros((32, 32));  x[8:20, 8:20] = rng.random((12, 12))
w = rng.normal(size=(3, 3))
conv  = lambda z: correlate(z, w, mode="constant")
shift = lambda z, k: np.roll(z, (k, k), axis=(0, 1))
rel   = lambda a, b: np.linalg.norm(a - b) / np.linalg.norm(b)
print(f"conv(shift x) vs shift(conv x)  : {rel(conv(shift(x, 5)), shift(conv(x), 5)):.1e}")
print(f"conv(rotate x) vs rotate(conv x): "
      f"{rel(conv(np.rot90(x)), np.rot90(conv(x))):.2f}")
print(f"conv(shift x) vs conv(x)        : {rel(conv(shift(x, 5)), conv(x)):.2f}")
sub = lambda z: conv(z)[::2, ::2]                    # stride 2
print("stride 2: shift by 2 in = shift by 1 out:",
      np.allclose(sub(shift(x, 2)), shift(sub(x), 1)),
      "| shift by 1 in = any shift out:",
      any(np.allclose(sub(shift(x, 1)), shift(sub(x), k)) for k in range(-3, 4)))

# Goodfellow's Fig. 9.8: detector values, then shifted right by one pixel
pool = lambda d: np.array([max(d[max(0, i-1):i+2]) for i in range(1, 5)])
d1, d2 = [0, .1, 1, .2, .1, 0], [0, .3, .1, 1, .2, .1]
print("detector", d1[1:5], "-> pooled", pool(d1))
print("shifted ", d2[1:5], "-> pooled", pool(d2))

def change(size, n=2000):                            # how much moves after a 1-pixel shift
    r = np.maximum(0, rng.normal(size=(n, 40)) - 1)  # sparse detector activity
    p = np.stack([r[:, i:i+size].max(1) for i in range(30)], 1)
    q = np.stack([r[:, i+1:i+1+size].max(1) for i in range(30)], 1)
    return float(np.mean(p != q))
print("fraction of outputs that change, pool width 1, 3, 5, 9:",
      [round(change(s), 2) for s in (1, 3, 5, 9)])

# Convolution is a matrix multiplication with an infinitely strong prior
k = np.array([1., -2., 1.]);  n = 7
M = np.array([[k[j - i] if 0 <= j - i < 3 else 0. for j in range(n)] for i in range(n - 2)])
print(M.astype(int));  v = rng.normal(size=n)
print("M v == slide k over v:", np.allclose(M @ v, np.correlate(v, k, "valid")),
      f"| entries {M.size}, nonzero {np.count_nonzero(M)}, free {k.size}")

H, W = 280, 320                                      # Goodfellow's edge detection example
print(f"flops by convolution {H*(W-1)*3:,} | dense matrix entries {H*W*H*(W-1):,}"
      f" | ratio {2*H*W*H*(W-1) / (H*(W-1)*3):,.0f}")
```

```text
conv(shift x) vs shift(conv x)  : 0.0e+00
conv(rotate x) vs rotate(conv x): 1.20
conv(shift x) vs conv(x)        : 1.40
stride 2: shift by 2 in = shift by 1 out: True | shift by 1 in = any shift out: False
detector [0.1, 1, 0.2, 0.1] -> pooled [1.  1.  1.  0.2]
shifted  [0.3, 0.1, 1, 0.2] -> pooled [0.3 1.  1.  1. ]
fraction of outputs that change, pool width 1, 3, 5, 9: [0.29, 0.25, 0.22, 0.17]
[[ 1 -2  1  0  0  0  0]
 [ 0  1 -2  1  0  0  0]
 [ 0  0  1 -2  1  0  0]
 [ 0  0  0  1 -2  1  0]
 [ 0  0  0  0  1 -2  1]]
M v == slide k over v: True | entries 35, nonzero 15, free 3
flops by convolution 267,960 | dense matrix entries 8,003,072,000 | ratio 59,733
```

Read the block line by line; it contains the whole module. Shifting and convolving commute *exactly*. Rotating and convolving do not commute at all. The output is far from *invariant*: a relative change of $1.40$ is what two unrelated random vectors would show. With stride 2 only even shifts commute. Wider pooling windows change less under a shift, but the effect is modest: "invariant to small translations" means *more tolerant*, not *blind*. And the last line gives Goodfellow's factor of sixty thousand.

### Step 5 — Cross-book synthesis

| Question | Goodfellow Ch. 9 | Nielsen Ch. 6 | Bishop §5.5.6 | Murphy §16.5.1 | Ng C4 W1 |
|---|---|---|---|---|---|
| Entry point | sensor smoothing, integral | "why ignore the geometry of the picture?" | invariance, as fourth way to get it | a table of 1998 numbers | edge detection by hand |
| The three ideas | sparse, shared, **equivariant** | local fields, shared weights, pooling | local fields, sharing, subsampling | same as Bishop | sharing, sparsity |
| Pooling | a strong prior for invariance | "throw away the exact position" | average with trainable weight and bias, then sigmoid | subsampling | max pooling, no parameters |
| Theory | **infinitely strong prior** | — | approximate invariance | — | — |
| Best at | concepts | motivation and experiments | placing it among the invariance methods | counting connections | shapes |

Bishop's words deserve care. He writes that if the input is shifted, the feature map is shifted "by the same amount but will otherwise be unchanged", and that this is the *basis* for approximate invariance of the network outputs. That was exactly right in 2006, and it is more careful than much of what was written later.

### Step 6 — Pitfalls & checkpoints

- **Forgetting the channels.** A $5\times5$ filter on 192 channels has $4800$ weights, not 25.
- **Off by one.** The output size has a $+1$. If your shape is one short, you forgot it. If the framework gives a different size than your formula, look at its padding rule: TensorFlow's "same" with stride 2 pads asymmetrically.
- **Pooling too early or too much.** Each pooling layer halves the resolution. Five of them divide it by 32: a $64\times64$ picture ends as $2\times2$.
- **Trusting "shift invariance".** A modern classifier can change its answer when the picture moves by one pixel, because of the strides. Augment with random crops (P9.5).

> [!CHECKPOINT]
> **(Ng's quiz.)** (a) A $300\times300$ RGB picture feeds a dense layer with 100 units. Parameters? (b) Instead, 100 filters of $5\times5$. Parameters? (c) A $63\times63\times16$ volume meets 32 filters of $7\times7$ with stride 2 and no padding. Output? (d) A $32\times32\times16$ volume is max-pooled with $f=2,s=2$. Output?
>
> **Answers.** (a) $270\,000\cdot100+100=27\,000\,100$. (b) $(75+1)\cdot100=7600$. (c) $29\times29\times32$. (d) $16\times16\times16$.

---


## P9.2 — Inside the Conv Layer: Backprop and Variants

### Step 1 — Intuition

You will never write a convolution's backward pass in your job. The framework does it. Write it once anyway. After that, a dozen strange words (transposed convolution, unpooling, gradient checkerboards, guided backprop) turn out to be one thing seen from several sides.

There is nothing new to learn. A convolution is a dense layer with two peculiarities: most weights are zero, and the others are shared. Zero weights carry no gradient. For shared weights the chain rule has a simple answer: **if one weight is used in many places, its gradient is the sum over all the places.**

> [!INTUITION]
> A cook uses one spoon of the same salt in every dish of a menu. The guests complain: this dish was too salty by 3, that one by 1, that one too bland by 2. How should the cook change the recipe "one spoon"? Add up all complaints, each weighted by how much salt mattered in that dish. The filter is the recipe, the positions are the dishes, `dZ` holds the complaints, and the picture under the window says how much each weight mattered there.

### Step 2 — Visual mental model

Forward, a window of the input is **gathered** into one output number. Backward, the error at this output number is **scattered** over the same window. Where windows overlap, the scattered errors add up.

```text
  FORWARD: gather                          BACKWARD: scatter

  A_prev            Z                      dA_prev              dZ
  . . . .                                  . . . .
  .[o o].   --->   . x .                   .[+ +].   <---     . e .
  .[o o].          . . .                   .[+ +].            . . .
  . . . .                                  . . . .
  x = sum(window * W) + b                  window of dA_prev += e * W
                                           dW               += e * window of A_prev
                                           db               += e

  MAX POOL:   [1 3]                        [0  0]
              [2 9]  --->  9               [0  e]   <---  e      the winner takes the blame
  AVG POOL:   [1 3]                        [e/4 e/4]
              [2 9]  --->  3.75            [e/4 e/4] <--  e      everybody shares it
```

### Step 3 — Full development

#### The backward pass of a convolution

One example, one output channel $c$; the general case adds sums over both. The forward pass on the padded input is

$$
Z_{h,w,c}=\sum_{u,v,k}A_{hs+u,\;ws+v,\;k}\,W_{u,v,k,c}+b_c .
$$

We are given $\mathrm dZ_{h,w,c}=\partial\mathcal L/\partial Z_{h,w,c}$. In BP1–BP4 language this is $\delta$.

> [!MATH]
> **Weights.** $W_{u,v,k,c}$ is used at every position $(h,w)$. At each one, $\partial Z_{h,w,c}/\partial W_{u,v,k,c}=A_{hs+u,ws+v,k}$. Sum over the uses:
>
> $$\boxed{\;\mathrm dW_{u,v,k,c}=\sum_{h,w}\mathrm dZ_{h,w,c}\;A_{hs+u,\;ws+v,\;k}\;}\qquad\texttt{dW[:,:,:,c] += a\_slice * dZ[h,w,c]}$$
>
> **Bias.** Used at every position with slope 1:
>
> $$\boxed{\;\mathrm db_c=\sum_{h,w}\mathrm dZ_{h,w,c}\;}\qquad\texttt{db[:,:,:,c] += dZ[h,w,c]}$$
>
> **Input.** The pixel $A_{x,y,k}$ takes part in every window that covers it, that is, for all $(h,w,u,v)$ with $hs+u=x$ and $ws+v=y$:
>
> $$\boxed{\;\mathrm dA_{x,y,k}=\sum_{c}\ \sum_{\substack{h,u:\;hs+u=x\\w,v:\;ws+v=y}}W_{u,v,k,c}\;\mathrm dZ_{h,w,c}\;}\qquad\texttt{da\_window += W[:,:,:,c] * dZ[h,w,c]}$$
>
> At the end cut off the frame of padding: $\mathrm d\mathbf A^{prev}=\mathrm d\mathbf A[\,p:n_H+p,\;p:n_W+p\,]$.

These are Ng's three update formulas, and Goodfellow's equations (9.11) and (9.13), written with our indices. For a batch, `dW` and `db` also sum over the examples; whether a factor $\frac1m$ appears depends, as in P7.4, on whether `dZ` already contains it.

**The same in the language of convolutions, stride 1.** Look at the first box again. A sum of products of `dZ` with a shifted input: this is a cross-correlation of the input with the error map. In the third box set $s=1$, so $u=x-h$:

$$
\mathrm d\mathbf W=\mathbf A\star\mathrm d\mathbf Z,\qquad
\mathrm dA_{x,y}=\sum_{h,w}\mathrm dZ_{h,w}\,W_{x-h,\;y-w}=(\mathrm d\mathbf Z*\mathbf W)_{x,y}\quad\text{(true convolution, full padding)}.
$$

There is the flip again. *The gradient of a cross-correlation is a convolution.* Compare with P7.4: a dense layer multiplies by $\mathbf W$ on the way up and by $\mathbf W^\top$ on the way down. Write the convolution as a matrix, $\mathbf z=\mathbf C\mathbf a$, and the backward pass is $\mathbf C^\top\mathrm d\mathbf z$. Transposing a Toeplitz matrix flips its kernel.

#### The backward pass of pooling

Pooling has no weights, so there is only the input to serve.

**Max pooling.** Locally, $\max(a_1,\dots,a_{f^2})$ equals the largest $a$. A small change of the largest one passes through with slope 1. A small change of any other one does nothing. So build a **mask** with a 1 at the winner and 0 elsewhere:

$$
\mathrm d\mathbf A^{prev}_{\text{window}}\mathrel{+}=\mathbb 1\big[\mathbf A_{\text{window}}=\max\mathbf A_{\text{window}}\big]\cdot\mathrm dA_{h,w,c}.
$$

Max pooling is a **router**. The error travels to the one pixel that caused the output, and to nobody else.

**Average pooling.** Every input has slope $1/f^2$, so each receives an equal share: $\mathrm dA_{h,w,c}/f^2$. Average pooling is a **distributor**.

> [!TEACHER NOTE]
> A tie in the window is the one place where implementations differ. The mask `x == max(x)` marks *all* winners and passes the full error to each. PyTorch picks one. With real-valued activations ties are rare, except for one common value: **zero**, after ReLU. A window full of zeros has $f^2$ winners. It does no harm, because the ReLU below blocks the error anyway. But it can make a gradient check fail, if you test with integers.

#### Worked example, by hand

One channel, valid padding, stride 1, then ReLU, then $2\times2$ max pooling; the pooled number is the prediction $\hat y$, with $\mathcal L=\frac12(\hat y-y)^2$ and $y=5$.

$$
\mathbf A=\begin{pmatrix}1&2&0\\0&1&3\\2&1&1\end{pmatrix},\quad\mathbf W=\begin{pmatrix}1&0\\-1&2\end{pmatrix},\;b=0\quad\Longrightarrow\quad\mathbf Z=\begin{pmatrix}3&7\\0&2\end{pmatrix},\quad\hat y=7,\quad\mathcal L=2 .
$$

Check one entry: $Z_{12}=2\cdot1+0\cdot0+1\cdot(-1)+3\cdot2=7$. Now walk back:

| Step | Rule | Result |
|---|---|---|
| loss | $\hat y-y$ | $2$ |
| max pool | route to the winner | $\mathrm d\mathbf Z=\begin{pmatrix}0&2\\0&0\end{pmatrix}$ (ReLU is open there) |
| weights | error × window at (1,2) | $\mathrm d\mathbf W=2\begin{pmatrix}2&0\\1&3\end{pmatrix}=\begin{pmatrix}4&0\\2&6\end{pmatrix}$ |
| bias | sum of $\mathrm d\mathbf Z$ | $\mathrm db=2$ |
| input | error × filter, placed at (1,2) | $\mathrm d\mathbf A=\begin{pmatrix}0&2&0\\0&-2&4\\0&0&0\end{pmatrix}$ |

One step with $\alpha=0.01$ gives $\mathbf W=\begin{pmatrix}0.96&0\\-1.02&1.94\end{pmatrix}$, $b=-0.02$. The winner is again position (1,2), with $1.92-1.02+5.82-0.02=6.70$, and the loss falls from $2$ to $\frac12(1.7)^2=1.445$.

#### What it costs

Forward: $n_H'n_W'n_C'\cdot f^2n_C$ multiplications. Backward: the same number for `dW` and the same again for `dA_prev`. This is the rule of three from P7.4. The special burden of convolutional networks is **memory**. The filters are small, but every activation must wait in the cache. The thirteen conv layers of VGG-16 produce 13.5 million numbers per picture, or 54 MB in single precision. A batch of 128 needs 7 GB before a single gradient has been computed.

#### The family: seven relatives of one layer

All members answer two questions: *which inputs does an output see?* and *which outputs share weights?*

| Variant | Sees | Shares | Weights for $32\times32\times64\to32\times32\times64$, $f=3$ |
|---|---|---|---|
| dense | everything | nothing | $4\,294\,967\,296$ |
| **locally connected** (unshared) | a window | nothing | $37\,748\,736$ |
| **tiled**, $t\times t=16$ tiles | a window | every $t$-th position | $589\,824$ |
| **convolution** | a window, all channels | all positions | $36\,864$ |
| **grouped**, $g=8$ | a window, $\frac18$ of the channels | all positions | $4608$ |
| **depthwise** ($g=n_C$) | a window, one channel | all positions | $576$ |
| **dilated** | a window with holes | all positions | $36\,864$ |

**Locally connected layers** have six-dimensional weights $\mathsf W_{i,j,k,l,m,n}$: output channel, row, column, input channel, row offset, column offset. Use them when a feature belongs to a small region, but there is no reason to expect it elsewhere, as with aligned faces.

**Tiled convolution** is a compromise. Learn $t$ filters and cycle through them as you move: position $j$ uses filter $j\bmod t$. Neighbours differ, as in a locally connected layer; memory grows only by the factor $t$. Together with max pooling over neighbouring units, the pooled output can become invariant to whatever transformation relates the $t$ filters, not only to translation.

**Grouped convolution** cuts the channel dimension into $g$ groups which do not see each other: $g$ times fewer weights and multiplications. AlexNet used it to fit on two graphics cards (P9.3). Taken to the extreme $g=n_C$, it is the depthwise convolution of MobileNet (P9.4).

**Dilated (atrous) convolution** spreads the taps of the filter, with gaps of size $d-1$ between them:

$$
Z_{ij}=\sum_{u,v}A_{i+d\,u,\;j+d\,v}\,W_{u,v},\qquad f_{\text{eff}}=d(f-1)+1 .
$$

A $3\times3$ filter with $d=2$ covers $5\times5$ pixels with nine weights. Stack layers with $d=1,2,4,8,\dots$, and the receptive field grows exponentially with depth while the resolution stays. Segmentation networks love this, and so do networks for raw audio. Its danger is the **gridding** artefact: with the same $d>1$ in all layers, neighbouring outputs look at disjoint sets of pixels.

> [!MATH]
> **The receptive field, computed.** Go from the input upwards. Let $r$ be the receptive field and $j$ the *jump*, the distance in input pixels between neighbouring units. Start with $r=j=1$. A layer with filter $f$, stride $s$, dilation $d$ does
>
> $$r\leftarrow r+(f-1)\,d\,j,\qquad j\leftarrow j\cdot s .$$
>
> Five plain $3\times3$ layers: $r=11$. With dilations 1, 2, 4, 8, 16: $r=1+2(1+2+4+8+16)=63$. The convolutional part of VGG-16: $r=212$ of 224 pixels, thanks to the jumps of its five pooling layers.

#### Transposed convolution

Sometimes we need the opposite road: from a small map to a large one. Segmentation needs it (P9.7), and so do the decoders and generators of Part 11.

A strided convolution is a matrix, $\mathbf z=\mathbf C\mathbf a$, from many numbers to few. We have already met a map from few numbers to many that uses the same weights: its backward pass, $\mathbf C^\top$. Use this as a *forward* layer, and you have the **transposed convolution**. Mechanically: put a copy of the filter, multiplied by the input value, onto the output canvas at distance $s$; where copies overlap, add. Other names are *fractionally strided convolution* and, unfortunately, "deconvolution".

> [!PITFALL]
> **The transpose is not the inverse.** $\mathbf C^\top\mathbf C\ne\mathbf I$. A transposed convolution restores the *shape*, not the *content*. What was lost by the stride is lost. (Real deconvolution, in signal processing, does try to invert the blur.) The lab sheet calls `Conv2DTranspose` the inverse of `Conv2D`; read "of the same shape as the inverse would have".

Its output size inverts the boxed formula of P9.1, up to the floor:

$$
n_{\text{out}}=(n_{\text{in}}-1)\,s-2p+f+\text{output padding}.
$$

Why this last term? With $f=3$, $s=2$, $p=1$, an input of size 9 and one of size 10 are *both* mapped to 5. Going back from 5, the layer cannot know which one you want. You have to tell it.

The defining property of a transpose can be tested without building any matrix. For every $\mathbf x$ and $\mathbf g$

$$
\langle\mathbf C\mathbf x,\;\mathbf g\rangle=\langle\mathbf x,\;\mathbf C^\top\mathbf g\rangle .
$$

Block 2b does this. It is a wonderful unit test for any hand-written backward pass: exact, fast, and free of $\varepsilon$.

#### One dimension, three dimensions

Nothing in the derivation cares about "two".

| Dimension | One channel | Several channels |
|---|---|---|
| **1-D** | an audio waveform, an ECG | joint angles of an animated skeleton over time; word embeddings along a sentence |
| **2-D** | a spectrogram (time × frequency) | a colour picture |
| **3-D** | a CT scan (height × width × depth) | a colour video (height × width × time) |

*After Goodfellow, Table 9.1.*

$$
\underbrace{14\times1}_{\text{ECG}}*\underbrace{16\times(5\times1)}_{\text{filters}}\to10\times16,\quad\text{then }32\times(5\times16):\ \to6\times32;
$$

$$
\underbrace{14^3\times1}_{\text{CT}}*16\times(5^3\times1)\to10^3\times16,\quad\text{then }32\times(5^3\times16):\ \to6^3\times32 .
$$

On a spectrogram, think before you share. A shift in time is harmless. A shift in frequency turns a deep voice into a high one. You may want equivariance along both axes, or only along the first.

Convolution also handles inputs of **different sizes**: simply apply the filter as often as needed. This makes sense when the inputs differ because they show *more or less of the same kind of thing*, longer recordings, larger photographs. It makes no sense when they differ because some measurements are optional.

#### Fast convolutions

Two classical tricks, from Goodfellow §9.8.

**The Fourier transform.** Convolution in space is multiplication in frequency: $\mathcal F(\mathbf a*\mathbf w)=\mathcal F(\mathbf a)\odot\mathcal F(\mathbf w)$. Transform, multiply pointwise, transform back. The cost is $O(n^2\log n)$ for an $n\times n$ picture, whatever the size of the filter, against $O(n^2f^2)$ directly. It pays off for large filters. For $3\times3$ it does not, and this is one reason why you rarely see it.

**Separable kernels.** If a $d$-dimensional kernel is the outer product of $d$ vectors, then one $d$-dimensional convolution equals $d$ one-dimensional ones. Time and storage fall from $O(w^d)$ to $O(w\cdot d)$. The Sobel filter is separable, and so is the Gaussian. For two dimensions "separable" means *rank one*, and the SVD (P1.5) tells you how far a given kernel is from it. A learned kernel is not separable by itself. But you may *decide* that it shall be, and train the factors. This decision is the subject of half of P9.4.

### Step 4 — Algorithmic recipe

**Backward pass of CONV**, given `dZ` and the cache `(A_prev, W, b, s, p)`:

1. Pad `A_prev`; create `dA = 0` in the *padded* shape, `dW = 0`, `db = 0`.
2. For every output position $(h,w)$: take the same window as in the forward pass.
3. `dW += window ⊗ dZ[h,w]`; `dA[window] += W · dZ[h,w]`; `db += dZ[h,w]`. Always `+=`.
4. Remove the frame. Assert `dA_prev.shape == A_prev.shape`.
5. Check with central differences, once with $s=1,p=0$, once with $s=2,p\gt0$.

```python
# Block 2a — Conv2D and pooling, forward and backward, in NumPy (NHWC)
import numpy as np

def conv_forward(A_prev, W, b, s=1, p=0):
    f, _, _, nC = W.shape
    A = np.pad(A_prev, ((0, 0), (p, p), (p, p), (0, 0)))
    m, H, Wd, _ = A.shape
    nH, nW = (H - f) // s + 1, (Wd - f) // s + 1
    Z = np.zeros((m, nH, nW, nC))
    for h in range(nH):
        for w in range(nW):
            a = A[:, h*s:h*s+f, w*s:w*s+f, :]                       # (m, f, f, nC_prev)
            Z[:, h, w, :] = np.tensordot(a, W, axes=([1, 2, 3], [0, 1, 2])) + b[0, 0, 0]
    return Z, (A_prev, W, b, s, p)

def conv_backward(dZ, cache):
    A_prev, W, b, s, p = cache;  f = W.shape[0]
    A = np.pad(A_prev, ((0, 0), (p, p), (p, p), (0, 0)))
    dA, dW = np.zeros_like(A), np.zeros_like(W)
    m, nH, nW, _ = dZ.shape
    for h in range(nH):
        for w in range(nW):
            g = dZ[:, h, w, :]                                      # (m, nC)
            window = (slice(None), slice(h*s, h*s+f), slice(w*s, w*s+f))
            dW += np.tensordot(A[window], g, axes=([0], [0]))       # slice times error
            dA[window] += np.tensordot(g, W, axes=([1], [3]))       # spread the error back
    db = dZ.sum(axis=(0, 1, 2), keepdims=True)
    H, Wd = A.shape[1:3]
    return dA[:, p:H-p, p:Wd-p, :], dW, db                          # correct for p = 0 too

def pool_forward(A_prev, f=2, s=2, mode="max"):
    m, H, Wd, nC = A_prev.shape
    out = np.zeros((m, (H - f) // s + 1, (Wd - f) // s + 1, nC))
    for h in range(out.shape[1]):
        for w in range(out.shape[2]):
            a = A_prev[:, h*s:h*s+f, w*s:w*s+f, :]
            out[:, h, w, :] = a.max((1, 2)) if mode == "max" else a.mean((1, 2))
    return out, (A_prev, f, s, mode)

def pool_backward(dA, cache):
    A_prev, f, s, mode = cache;  dA_prev = np.zeros_like(A_prev)
    for h in range(dA.shape[1]):
        for w in range(dA.shape[2]):
            window = (slice(None), slice(h*s, h*s+f), slice(w*s, w*s+f))
            g, a = dA[:, h, w, :][:, None, None, :], A_prev[window]
            if mode == "max":                                            # route
                dA_prev[window] += (a == a.max((1, 2), keepdims=True)) * g
            else:                                                        # share
                dA_prev[window] += np.broadcast_to(g, a.shape) / f**2
    return dA_prev

if __name__ == "__main__":
    np.random.seed(1)                                               # Ng's lab test case
    A, W = np.random.randn(10, 4, 4, 3), np.random.randn(2, 2, 3, 8)
    b = np.random.randn(1, 1, 1, 8)
    Z, cache = conv_forward(A, W, b, s=2, p=2)
    means = [f"{g.mean():.8f}" for g in conv_backward(Z, cache)]
    print("lab test: mean dA, dW, db =", *means)

    rng = np.random.default_rng(0)
    def check(s, p, mode):                      # loss = <R, pool(relu(conv(A)))>
        A, W = rng.normal(size=(2, 7, 7, 2)), rng.normal(size=(3, 3, 2, 3))
        b = rng.normal(size=(1, 1, 1, 3))
        def run():
            Z, c1 = conv_forward(A, W, b, s, p)
            P, c2 = pool_forward(np.maximum(0, Z), 2, 1, mode)
            return Z, c1, P, c2
        Z, c1, P, c2 = run();  R = rng.normal(size=P.shape)
        grads = conv_backward(pool_backward(R, c2) * (Z > 0), c1)
        for t, g in zip((A, W, b), grads):
            num = np.zeros_like(t)
            for i in np.ndindex(t.shape):
                old = t[i];  t[i] = old + 1e-6;  up = np.sum(R * run()[2])
                t[i] = old - 1e-6;  dn = np.sum(R * run()[2]);  t[i] = old
                num[i] = (up - dn) / 2e-6
            yield np.linalg.norm(num - g) / (np.linalg.norm(num) + np.linalg.norm(g))
    for s, p, mode in [(1, 0, "max"), (2, 1, "max"), (1, 1, "avg")]:
        errs = list(check(s, p, mode))
        print(f"stride {s}, pad {p}, {mode}: all three gradients pass:", max(errs) < 1e-7)
```

```text
lab test: mean dA, dW, db = 1.45243778 1.72699146 7.83923256
stride 1, pad 0, max: all three gradients pass: True
stride 2, pad 1, max: all three gradients pass: True
stride 1, pad 1, avg: all three gradients pass: True
```

The first line reproduces the reference values of Ng's lab, $1.45243777754$, $1.72699145831$ and $7.83923256462$. The gradient checks run through convolution, ReLU and pooling together.

> [!PITFALL]
> **`dA[p:-p, p:-p]` works, until $p=0$.** Then it reads `dA[0:0]` and returns an *empty* array without any complaint. The lab's solution has this bug; its test uses $p=2$ and never notices. Write `dA[p:H-p]`.

Now the relatives, checked against each other:

```python
# Block 2b — the family: transpose, dilation, groups, separable filters, FFT
import numpy as np, torch, torch.nn.functional as F
from scipy.signal import fftconvolve, convolve2d
torch.manual_seed(0);  D = torch.float64

# 1. backward pass = transposed convolution: <conv(x), g> = <x, conv_T(g)>
x, K = torch.randn(1, 3, 9, 9, dtype=D), torch.randn(5, 3, 3, 3, dtype=D)
y = F.conv2d(x, K, stride=2, padding=1);  g = torch.randn_like(y)
back = F.conv_transpose2d(g, K, stride=2, padding=1)
print("shapes:", tuple(x.shape), "->", tuple(y.shape), "->", tuple(back.shape))
print(f"adjoint identity: {(y*g).sum():.10f} = {(x*back).sum():.10f}")
print("input sizes that a stride-2 layer maps to 5:",
      [n for n in range(1, 20) if (n + 2 - 3) // 2 + 1 == 5])

# 2. receptive fields: r grows by (k-1) * jump * dilation
def receptive(layers):
    r = j = 1
    for k, s, d in layers:  r += (k - 1) * j * d;  j *= s
    return r
print("receptive field, 5 layers of 3x3:", receptive([(3,1,1)] * 5),
      "| with dilation 1,2,4,8,16:", receptive([(3,1,2**i) for i in range(5)]),
      "| VGG-16 conv part:", receptive(
      sum([[(3,1,1)]*c + [(2,2,1)] for c in (2,2,3,3,3)], [])))

# 3. parameters of one 32x32x64 -> 32x32x64 layer, f = 3, no bias
n, c, f = 32, 64, 3
for name, count in [("fully connected", (n*n*c)**2), ("locally connected", n*n*f*f*c*c),
                    ("tiled, t = 4", 16*f*f*c*c), ("convolution", f*f*c*c),
                    ("grouped, 8 groups", f*f*c*c//8), ("depthwise", f*f*c)]:
    print(f"  {name:18s}{count:16,d}")

# 4. separable kernels and the FFT give the same numbers for less work
g1 = np.exp(-np.linspace(-2, 2, 15)**2);  G = np.outer(g1, g1)
img = np.random.default_rng(0).random((64, 64))
two_passes = convolve2d(convolve2d(img, g1[:, None]), g1[None, :])
print("rank of Gaussian kernel:", np.linalg.matrix_rank(G), "| max difference:",
      f"separable {abs(two_passes - convolve2d(img, G)).max():.0e},",
      f"FFT {abs(fftconvolve(img, G) - convolve2d(img, G)).max():.0e}")
print("multiplications per pixel: direct", 15 * 15, "| separable", 15 + 15)
_, S, _ = np.linalg.svd(np.random.default_rng(1).normal(size=(5, 5)))
print("singular values of a random 5x5 kernel:", S.round(2), "-> not separable")
```

```text
shapes: (1, 3, 9, 9) -> (1, 5, 5, 5) -> (1, 3, 9, 9)
adjoint identity: 11.7896084181 = 11.7896084181
input sizes that a stride-2 layer maps to 5: [9, 10]
receptive field, 5 layers of 3x3: 11 | with dilation 1,2,4,8,16: 63 | VGG-16 conv part: 212
  fully connected      4,294,967,296
  locally connected       37,748,736
  tiled, t = 4               589,824
  convolution                 36,864
  grouped, 8 groups            4,608
  depthwise                      576
rank of Gaussian kernel: 1 | max difference: separable 2e-14, FFT 2e-14
multiplications per pixel: direct 225 | separable 30
singular values of a random 5x5 kernel: [3.43 1.58 1.37 0.79 0.29] -> not separable
```

The adjoint identity holds to ten digits. The Gaussian kernel has rank one, and its two passes cost 30 multiplications per pixel instead of 225. A random $5\times5$ kernel has five singular values of similar size: nothing to factorize.

### Step 5 — Cross-book synthesis

| Question | Goodfellow | Nielsen | Bishop | Ng's lab |
|---|---|---|---|---|
| Backward pass | (9.11), (9.13), as operations $g$ and $h$ | an exercise: modify BP1–BP4 | Exercise 5.28: "easily adapted" | loops, slice by slice |
| Shared weights | sum of the gradients | sum over the uses | the derivatives of all uses are summed | `+=` |
| Transposed convolution | "multiplication by the transpose of the matrix" | — | — | W3: stamps on a canvas |
| Variants | the only complete account: strided, local, grouped, tiled | — | — | 1-D and 3-D |
| Best at | the matrix view | — | the one sentence that matters | working code |

### Step 6 — Pitfalls & checkpoints

- **`=` instead of `+=`.** Each pixel lies under many windows. With `=` only the last window counts. The shapes are all correct, and the network even learns a little.
- **Same padding with even filters or strides.** Frameworks pad one side more than the other. If you port weights between frameworks, the activations can be shifted by a pixel.
- **Dimension order.** Weights from TensorFlow, $(f,f,n_C,n_C')$, need `transpose(3, 2, 0, 1)` for PyTorch. Do not use `reshape`: it runs and produces garbage.
- **Bias and batch norm.** With BN directly after the convolution, the bias is subtracted again (P8.6). Leave it out.

> [!CHECKPOINT]
> (a) A max pool with $f=2,s=2$ receives the window $\begin{pmatrix}4&1\\2&3\end{pmatrix}$ and the error $\mathrm dA=-2$. What goes down? And for average pooling? (b) A filter of size 3 with stride 1 and no padding slides over a row of 5 inputs. In how many windows does each input take part? What does this say about gradients at the border? (c) A $32\times32\times32\times16$ volume meets 32 filters of $3\times3\times3$. Output?
>
> **Answers.** (a) $\begin{pmatrix}-2&0\\0&0\end{pmatrix}$; $-0.5$ everywhere. (b) $1,2,3,2,1$. The gradients of border pixels are sums of fewer terms: the border teaches less, just as it is seen less. (c) $30\times30\times30\times32$.

---


## P9.3 — Classic Architectures: LeNet-5, AlexNet, VGG-16

### Step 1 — Intuition

You now own three kinds of bricks: CONV, POOL and FC. How do you build a house from them? You could invent your own. It is wiser to first walk through three famous houses, for the reason a young architect visits old cities. An architecture that worked on one vision problem very often works on another.

The three houses tell a story in three sentences. **LeNet-5** (1998) showed that the plan is right. **AlexNet** (2012) showed that the same plan, a thousand times larger, beats everything. **VGG-16** (2014) showed that the plan can be simple: one filter size, one pooling size, repeat.

> [!INTUITION]
> Follow one picture through any of these networks and watch two numbers. The *area* shrinks: 224, 112, 56, 28, 14, 7. The number of *channels* grows: 3, 64, 128, 256, 512. The network trades **where** for **what**. At the start it knows precisely where and nothing about what. At the end it knows what, and hardly where. Remember this trade. Detection (P9.6) and segmentation (P9.7) are the art of getting the "where" back.

### Step 2 — Visual mental model

Each generation added a new belief about pictures, or removed a waste of the one before.

```mermaid
flowchart TB
    L["<b>LeNet-5, 1998</b><br/>local filters, shared weights,<br/>pooling: 60 thousand weights"] --> A["<b>AlexNet, 2012</b><br/>the same plan, larger; ReLU,<br/>dropout, two GPUs: 61 million"]
    A --> V["<b>VGG-16, 2014</b><br/>only 3x3 filters, regular doubling:<br/>138 million"]
    A --> N["<b>Network in Network, 2013</b><br/>1x1 convolution,<br/>global average pooling"]
    N --> I["<b>Inception / GoogLeNet, 2014</b><br/>several scales in parallel,<br/>1x1 bottlenecks: 7 million"]
    V --> R["<b>ResNet, 2015</b><br/>skip connections: layers learn<br/>corrections; 152 layers"]
    I --> M["<b>MobileNet v1, 2017; v2, 2018</b><br/>space and channels separated;<br/>inverted residuals: 3.5 million"]
    R --> M
    M --> E["<b>EfficientNet, 2019</b><br/>depth, width and resolution<br/>grow together: 5.3 million"]

    classDef classic fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef modern fill:#ffedd5,stroke:#c2410c,color:#0f172a
    classDef small fill:#dcfce7,stroke:#15803d,color:#0f172a
    class L,A,V classic
    class N,I,R modern
    class M,E small
```

*Blue: this module. Orange and green: P9.4. The text in each box is the inductive bias or the economy that was new.*

And VGG-16 itself, as a silhouette:

```text
  224x224     112x112     56x56       28x28      14x14     7x7
  +-----+
  |     |     +----+
  | x64 |     |x128|     +---+
  | x2  | P   | x2 |  P  |256|  P    +--+    P  +--+   P          4096  4096  1000
  |     |---> |    |---->|x3 |-----> |512| ---->|512| ---> 25088 --> | --> | --> softmax
  |     |     |    |     |   |       |x3|       |x3|
  +-----+     +----+     +---+       +--+       +--+
      P = 2x2 max pool, stride 2.   every conv: 3x3, same padding, ReLU
```

### Step 3 — Full development

#### LeNet-5, layer by layer

LeCun, Bottou, Bengio and Haffner built it to read digits. A $28\times28$ digit is padded to $32\times32\times1$, so that the strokes at the border also reach the centre of some filter.

| Layer | Operation | Output | Parameters |
|---|---|---|---|
| input | — | $32\times32\times1$ | 0 |
| C1 | 6 filters $5\times5$, $s=1$ | $28\times28\times6$ | $(25\cdot1+1)\cdot6=156$ |
| S2 | $2\times2$ average pool, $s=2$ | $14\times14\times6$ | 0 |
| C3 | 16 filters $5\times5$ | $10\times10\times16$ | $(25\cdot6+1)\cdot16=2416$ |
| S4 | $2\times2$ average pool, $s=2$ | $5\times5\times16=400$ | 0 |
| C5 | dense, 120 units | 120 | $401\cdot120=48\,120$ |
| F6 | dense, 84 units | 84 | $121\cdot84=10\,164$ |
| output | 10 classes | 10 | $85\cdot10=850$ |
| | | **total** | **61 706** |

The three dense lines hold 96% of the parameters. The two convolutional lines do 86% of the multiplications. This division of labour lasts until dense layers disappear.

This is LeNet as we would write it today. The original differs in ways that are instructive.

- The nonlinearity was a scaled **tanh**; nobody used ReLU.
- The subsampling layers had two trainable numbers per map: average, times a coefficient, plus a bias, through a squashing function. (Bishop §5.5.6 describes exactly this layer.)
- C3 was **not** connected to all six maps. Each filter saw 3, 4 or 6 of them, by a hand-made table. This saved computation and forced the maps to differ. The original C3 has 1516 parameters instead of 2416.
- The output consisted of 10 radial basis functions (P3.2) which compared F6 with a drawn $7\times12$ picture of each digit. Hence the strange number 84.

> [!COURSERA]
> Ng's slide calls a slightly different network "LeNet-5": a $32\times32\times3$ input, 8 filters in the first layer, max pooling. His parameter column, $608,\;3216,\;48\,120,\;10\,164,\;850$, follows from the same two formulas: $(25\cdot3+1)\cdot8=608$ and $(25\cdot8+1)\cdot16=3216$. Do both by hand once.

Did it work? LeNet-5 made 0.95% errors on MNIST, and 0.8% when it was trained with distorted digits: 82 errors out of 10 000. By the end of the 1990s, convolutional systems read more than a tenth of all cheques in the United States. The method was not forgotten because it failed. It was overtaken, in a time of small data and slow machines, by kernels that were easier to train.

#### A second small network, and a counting lesson

Murphy reproduces a table for a network by Simard and colleagues: a $29\times29$ input, two convolutional layers with stride 2, then dense layers.

| Layer | Units | Weights | Connections |
|---|---|---|---|
| 1: conv, 6 maps of $13\times13$ | $1014$ | $26\cdot6=156$ | $1014\cdot26=26\,364$ |
| 2: conv, 50 maps of $5\times5$ | $1250$ | $(6\cdot25+1)\cdot50=7550$ | $1250\cdot151=188\,750$ |
| 3: dense, 100 | $100$ | $1251\cdot100=125\,100$ | $125\,100$ |
| 4: dense, 10 | $10$ | $101\cdot10=1010$ | $1010$ |

Weights and connections are different numbers only in convolutional layers; their ratio is the profit from sharing. The second row corrects the book, which forgets that each unit looks at all six maps and prints $1250\cdot26=32\,500$ connections. Trained on elastically distorted digits, this small network goes from 1.40% to **0.74%** error.

#### Nielsen's ladder: what each idea is worth

Nielsen climbs from Part 7's network to the state of the art in one chapter, changing one thing at a time. No table in the literature teaches more in ten lines.

| Step on MNIST | Test accuracy |
|---|---|
| one hidden dense layer, 100 units | 97.80% |
| + one conv–pool layer ($5\times5$, 20 maps, $2\times2$ pool) | 98.78% |
| + a second conv–pool layer (40 maps) | 99.06% |
| sigmoid → ReLU | 99.23% |
| + training set shifted by ±1 pixel (250 000 images) | 99.37% |
| + second dense layer or 1000 units | 99.43–99.48% |
| + dropout in the dense layers, 1000 units | 99.60% |
| + vote of five networks | 99.67% |

The last system makes 33 mistakes in 10 000, and a human would hesitate at many of them. Two of his remarks go deeper than the numbers:

- *Why no dropout in the convolutional layers?* Because shared weights resist overfitting by themselves: a filter must be useful everywhere, so it cannot memorize a peculiarity of one place.
- *Why can we suddenly train deep networks?* He names four reasons. Convolutions have far fewer parameters. Regularization is stronger. ReLU speeds up training by a factor of 3–5. And GPUs let us wait longer. The unstable gradient has not been abolished; we have learned to walk around it.

Bengio, writing in 2009, asks why convolutional networks with five to seven layers could be trained at a time when dense networks of this depth could not. His two hypotheses are still worth knowing. The **small fan-in** of each unit lets gradients travel further before they dissolve. And the hierarchical, local connectivity is a very strong prior that puts the network into a good region *before training starts*: even with random filters in the first layer it does better than a trained dense net.

#### AlexNet

The ImageNet challenge of 2012 had 1.2 million training pictures in 1000 classes. A guess is right with probability 0.1%. Krizhevsky, Sutskever and Hinton reached a top-5 accuracy of **84.7%**; the second-best team had 73.8%. The history of computer vision is usually divided at this point.

| Layer | Output | Parameters (two-GPU version) |
|---|---|---|
| input | $227\times227\times3$ | |
| 96 filters $11\times11$, $s=4$ | $55\times55\times96$ | 34 944 |
| max pool $3\times3$, $s=2$ | $27\times27\times96$ | |
| 256 filters $5\times5$, same, 2 groups | $27\times27\times256$ | 307 456 |
| max pool $3\times3$, $s=2$ | $13\times13\times256$ | |
| 384 filters $3\times3$, same | $13\times13\times384$ | 885 120 |
| 384 filters $3\times3$, same, 2 groups | $13\times13\times384$ | 663 936 |
| 256 filters $3\times3$, same, 2 groups | $13\times13\times256$ | 442 624 |
| max pool $3\times3$, $s=2$ | $6\times6\times256=9216$ | |
| dense 4096 | 4096 | 37 752 832 |
| dense 4096 | 4096 | 16 781 312 |
| softmax 1000 | 1000 | 4 097 000 |
| | **total** | **60 965 224** |

> [!PITFALL]
> **224 or 227?** The paper says the input is $224\times224$. But $(224-11)/4=53.25$, so without padding the output would be $54\times54$, not the $55\times55$ of the paper's own figure. With $227$ everything fits: $216/4+1=55$. Every textbook silently uses 227, or adds padding. Do not search for the mistake in *your* formula.

What was new?

1. **ReLU** instead of tanh. In a small test network the authors saw it reach the same training error about six times faster.
2. **Dropout** with $p=0.5$ in the two large dense layers, where almost 90% of the weights live (P8.2).
3. **Data augmentation**: random crops, mirror images, and shifts of the colours along their principal components (P9.5).
4. **Overlapping pooling**: windows of 3 with stride 2. It lowered the top-5 error by a few tenths of a percent.
5. **Two GPUs** with 3 GB each. Half of the filters lived on each card, and the cards talked only at some layers. This is the birth of grouped convolution. Without groups the network has 62.4 million parameters.
6. **Local response normalization** (LRN). Each activation is divided by the activity of its neighbours among the *channels*, at the same position:

$$
b_{x,y}^{\,i}=\frac{a_{x,y}^{\,i}}{\Big(k+\alpha\sum_{j=\max(0,\,i-n/2)}^{\min(N-1,\,i+n/2)}\big(a_{x,y}^{\,j}\big)^2\Big)^{\beta}},\qquad k=2,\;n=5,\;\alpha=10^{-4},\;\beta=0.75 .
$$

A loud channel silences its neighbours, as nerve cells do (*lateral inhibition*). LRN is history: the VGG authors found that it does not help, and batch normalization replaced it. You should recognize it, not use it.

#### VGG-16

After AlexNet, the design space was a jungle: 11, 5 or 3? Stride 4, 2 or 1? Simonyan and Zisserman cut it down to two rules. **All convolutions are $3\times3$, same, stride 1. All pools are $2\times2$, stride 2.** After each pool the area is a quarter and the channels double, up to 512.

$$
[64]^2\;P\;[128]^2\;P\;[256]^3\;P\;[512]^3\;P\;[512]^3\;P\;\to\;25088\to4096\to4096\to1000 .
$$

Thirteen convolutional and three dense layers make the 16. The total is **138 357 544** parameters.

**Why $3\times3$ is enough.** Two $3\times3$ layers have the receptive field of one $5\times5$; three have that of one $7\times7$. With $C$ channels in and out, and without biases:

$$
\text{one }7\times7:\ 49C^2,\qquad\text{three }3\times3:\ 27C^2 .
$$

That is 45% fewer weights, *and* three nonlinearities instead of one. You can read a stack of small filters as a large filter with a constraint: it must factorize. This is one more prior.

**Where the weights are, and where the work is.** The table that Block 3a prints is worth ten minutes of your time. The first dense layer alone has $25\,088\cdot4096+4096=102\,764\,544$ parameters, **74%** of the network. Almost all the *work*, however, is in the convolutions: 15.3 of 15.5 billion multiplications. So the first thing to throw away is this dense layer. Replace it by global average pooling, and three quarters of the memory are gone. ResNet, Inception and MobileNet all do.

> [!TEACHER NOTE]
> VGG is a poor choice for a product and a wonderful one for study. It is regular and easy to cut open. This is why, years after better networks appeared, style transfer still uses VGG-19 (P9.9).

### Step 4 — Algorithmic recipe

**Reading an architecture**, in five columns:

1. Write the layers one below the other, with $f,s,p$ and the number of filters.
2. *Shape*: the boxed formula of P9.1. Channels out = number of filters.
3. *Parameters*: $(f^2n_C/g+1)n_C'$; pools have none; dense layers $(n_{in}+1)n_{out}$.
4. *Multiplications*: parameters without biases, times the output area.
5. Check: does the last volume, flattened, match the first dense layer? Where are 90% of the weights? Where are 90% of the multiplications?

```python
# Block 3a — a shape, parameter and multiplication calculator for the classics
import torch, torchvision.models as tv

def trace(name, shape, layers, show=True):
    H, W, C = shape;  P = M = 0
    if show: print(f"{name}: input {H}x{W}x{C}")
    for kind, *a in layers:
        if kind == "conv":
            f, n, s, p, g = (a + [1, 0, 1][len(a) - 2:])
            H, W = (H + 2*p - f)//s + 1, (W + 2*p - f)//s + 1
            par, mul = (f*f*C//g + 1) * n, H*W*n * f*f*C//g;  C = n
        elif kind == "pool":
            f, s = a;  H, W = (H - f)//s + 1, (W - f)//s + 1;  par = mul = 0
        else:
            n, = a;  par, mul = (H*W*C + 1) * n, H*W*C*n;  H, W, C = 1, 1, n
        P += par;  M += mul
        if show: print(f"  {kind:4s} {str(tuple(a)):16s} -> {H:3d}x{W:3d}x{C:<5d}"
                       f"{par:12,d} params {mul:14,d} mults")
    print(f"  {name}: {P:,} parameters, {M/1e6:,.1f} M multiplications");  return P

trace("LeNet-5 (modern reading)", (32, 32, 1), [("conv", 5, 6), ("pool", 2, 2),
      ("conv", 5, 16), ("pool", 2, 2), ("fc", 120), ("fc", 84), ("fc", 10)])
fc = [("fc", 4096), ("fc", 4096), ("fc", 1000)]
def alex(g): return [("conv", 11, 96, 4), ("pool", 3, 2), ("conv", 5, 256, 1, 2, g),
      ("pool", 3, 2), ("conv", 3, 384, 1, 1), ("conv", 3, 384, 1, 1, g),
      ("conv", 3, 256, 1, 1, g), ("pool", 3, 2)] + fc
trace("AlexNet, two GPUs", (227, 227, 3), alex(2))
trace("AlexNet, one tower", (227, 227, 3), alex(1), show=False)
vgg = sum([[("conv", 3, c, 1, 1)] * k + [("pool", 2, 2)] for c, k in
           ((64, 2), (128, 2), (256, 3), (512, 3), (512, 3))], []) + fc
P = trace("VGG-16", (224, 224, 3), vgg)
with torch.device("meta"):
    ref = sum(p.numel() for p in tv.vgg16().parameters())
print("torchvision VGG-16:", f"{ref:,}", "| equal:", ref == P,
      f"| first FC layer alone: {(7*7*512 + 1)*4096 / P:.0%}")
```

```text
LeNet-5 (modern reading): input 32x32x1
  conv (5, 6)           ->  28x 28x6             156 params        117,600 mults
  pool (2, 2)           ->  14x 14x6               0 params              0 mults
  conv (5, 16)          ->  10x 10x16          2,416 params        240,000 mults
  pool (2, 2)           ->   5x  5x16              0 params              0 mults
  fc   (120,)           ->   1x  1x120        48,120 params         48,000 mults
  fc   (84,)            ->   1x  1x84         10,164 params         10,080 mults
  fc   (10,)            ->   1x  1x10            850 params            840 mults
  LeNet-5 (modern reading): 61,706 parameters, 0.4 M multiplications
AlexNet, two GPUs: input 227x227x3
  conv (11, 96, 4)      ->  55x 55x96         34,944 params    105,415,200 mults
  pool (3, 2)           ->  27x 27x96              0 params              0 mults
  conv (5, 256, 1, 2, 2) ->  27x 27x256       307,456 params    223,948,800 mults
  pool (3, 2)           ->  13x 13x256             0 params              0 mults
  conv (3, 384, 1, 1)   ->  13x 13x384       885,120 params    149,520,384 mults
  conv (3, 384, 1, 1, 2) ->  13x 13x384       663,936 params    112,140,288 mults
  conv (3, 256, 1, 1, 2) ->  13x 13x256       442,624 params     74,760,192 mults
  pool (3, 2)           ->   6x  6x256             0 params              0 mults
  fc   (4096,)          ->   1x  1x4096   37,752,832 params     37,748,736 mults
  fc   (4096,)          ->   1x  1x4096   16,781,312 params     16,777,216 mults
  fc   (1000,)          ->   1x  1x1000    4,097,000 params      4,096,000 mults
  AlexNet, two GPUs: 60,965,224 parameters, 724.4 M multiplications
  AlexNet, one tower: 62,378,344 parameters, 1,135.3 M multiplications
VGG-16: input 224x224x3
  conv (3, 64, 1, 1)    -> 224x224x64          1,792 params     86,704,128 mults
  conv (3, 64, 1, 1)    -> 224x224x64         36,928 params  1,849,688,064 mults
  pool (2, 2)           -> 112x112x64              0 params              0 mults
  conv (3, 128, 1, 1)   -> 112x112x128        73,856 params    924,844,032 mults
  conv (3, 128, 1, 1)   -> 112x112x128       147,584 params  1,849,688,064 mults
  pool (2, 2)           ->  56x 56x128             0 params              0 mults
  conv (3, 256, 1, 1)   ->  56x 56x256       295,168 params    924,844,032 mults
  conv (3, 256, 1, 1)   ->  56x 56x256       590,080 params  1,849,688,064 mults
  conv (3, 256, 1, 1)   ->  56x 56x256       590,080 params  1,849,688,064 mults
  pool (2, 2)           ->  28x 28x256             0 params              0 mults
  conv (3, 512, 1, 1)   ->  28x 28x512     1,180,160 params    924,844,032 mults
  conv (3, 512, 1, 1)   ->  28x 28x512     2,359,808 params  1,849,688,064 mults
  conv (3, 512, 1, 1)   ->  28x 28x512     2,359,808 params  1,849,688,064 mults
  pool (2, 2)           ->  14x 14x512             0 params              0 mults
  conv (3, 512, 1, 1)   ->  14x 14x512     2,359,808 params    462,422,016 mults
  conv (3, 512, 1, 1)   ->  14x 14x512     2,359,808 params    462,422,016 mults
  conv (3, 512, 1, 1)   ->  14x 14x512     2,359,808 params    462,422,016 mults
  pool (2, 2)           ->   7x  7x512             0 params              0 mults
  fc   (4096,)          ->   1x  1x4096  102,764,544 params    102,760,448 mults
  fc   (4096,)          ->   1x  1x4096   16,781,312 params     16,777,216 mults
  fc   (1000,)          ->   1x  1x1000    4,097,000 params      4,096,000 mults
  VGG-16: 138,357,544 parameters, 15,470.3 M multiplications
torchvision VGG-16: 138,357,544 | equal: True | first FC layer alone: 74%
```

The total agrees with torchvision's VGG-16 to the last digit.

Now the promised experiment on the prior. We paste $8\times8$ digits at random places into a $16\times16$ picture. One dense and one convolutional network, with about the same number of parameters, learn from 1000 examples. Then we do it all again with the pixels **permuted**.

```python
# Block 3b — what the convolutional prior is worth: digits at random positions
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
torch.set_num_threads(1);  torch.manual_seed(0);  rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True);  X = X.reshape(-1, 8, 8) / 16
idx = rng.permutation(len(X));  tr, te = idx[:1000], idx[1000:]

def place(images, lo, hi):                    # paste an 8x8 digit into a 16x16 canvas
    out = np.zeros((len(images), 1, 16, 16), np.float32)
    for o, im in zip(out, images):
        r, c = rng.integers(lo, hi + 1, 2);  o[0, r:r+8, c:c+8] = im
    return torch.tensor(out)
Xtr, Xte = place(X[tr], 0, 8), place(X[te], 0, 8)
ytr, yte = torch.tensor(y[tr]), torch.tensor(y[te])
perm = torch.randperm(256)
scramble = lambda t: t.reshape(-1, 256)[:, perm].reshape(-1, 1, 16, 16)

fc   = lambda: nn.Sequential(nn.Flatten(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 10))
conv = lambda: nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1),
        nn.Flatten(), nn.Linear(32, 10))

def train(make, A, B, epochs=30):
    torch.manual_seed(1);  net = make();  opt = torch.optim.Adam(net.parameters(), 3e-3)
    for _ in range(epochs):
        for i in torch.randperm(len(A)).split(50):
            opt.zero_grad();  nn.functional.cross_entropy(net(A[i]), ytr[i]).backward()
            opt.step()
    acc = lambda U, v: (net(U).argmax(1) == v).float().mean().item()
    return sum(p.numel() for p in net.parameters()), acc(A, ytr), acc(B, yte)
for name, A, B in (("true pixel order", Xtr, Xte),
                   ("pixels permuted ", scramble(Xtr), scramble(Xte))):
    for kind, make in (("fully connected", fc), ("convolutional", conv)):
        n, a, b = train(make, A, B)
        print(f"{name} | {kind:15s} | {n:6,d} params | train {a:.1%} | test {b:.1%}")
```

```text
true pixel order | fully connected | 17,098 params | train 98.9% | test 47.1%
true pixel order | convolutional   | 14,378 params | train 99.7% | test 90.8%
pixels permuted  | fully connected | 17,098 params | train 99.1% | test 47.4%
pixels permuted  | convolutional   | 14,378 params | train 99.5% | test 30.7%
```

This is the most important table of the Part. All four networks fit the training set. On true pictures the convolutional network generalizes, and the dense one does not. On permuted pictures the dense network performs as before, within noise: *it never knew that there was a geometry*. The convolutional network falls below it. Its advantage was a belief, and the belief is now false. **There is no free lunch (P1.2). There is only the right bias for the right world.**

### Step 5 — Cross-book synthesis

| Topic | Where to read | What you get |
|---|---|---|
| LeNet-5 | Ng C4 W2; Murphy §16.5.1; Bishop §5.5.6 | shapes; numbers; the trainable pooling |
| why depth was possible at all | Bengio §4.5; Nielsen Ch. 6 | fan-in and prior; the four reasons |
| one idea at a time | **Nielsen Ch. 6** | the ladder from 97.80 to 99.67 |
| ImageNet history | Nielsen Ch. 6; Goodfellow §9.11 | numbers and anecdotes; the long view |
| AlexNet and VGG in detail | Ng C4 W2 | tables to fill in |

Goodfellow §9.11 makes a point about history. Convolutional networks were the first deep networks that worked in practice, long before 2012, and they carried the torch for the whole field through the years when deep learning was out of fashion. It is not quite clear *why* they succeeded where dense nets failed. Perhaps they were simply small enough to allow many experiments on the machines of the time. Perhaps, he adds, the main obstacle was psychological: people did not expect networks to work, and so did not try hard enough.

### Step 6 — Pitfalls & checkpoints

- **"16 layers" counts only layers with weights.** Pools do not count.
- **Papers count operations differently.** VGG-16 is "15.5 billion" (multiply–adds) in one paper and "31 billion FLOPs" in the next.
- **LRN, tanh, $11\times11$**: recognize them, do not copy them.
- **Human performance is not a constant.** Karpathy trained himself on ImageNet and reached 5.1% top-5 error; a less patient second annotator had 12.0%. GoogLeNet had 6.8%. "Better than a human" needs the question: which human, after how much training?

> [!CHECKPOINT]
> (a) For Ng's LeNet, $32\times32\times3$ with 8 filters $5\times5$: output, activations, parameters? (b) Why does VGG's first dense layer have more parameters than all of AlexNet? (c) Fill in: replacing VGG's three dense layers by GAP and one dense layer of 1000 leaves how many parameters?
>
> **Answers.** (a) $28\times28\times8=6272$ activations, 608 parameters. (b) It connects every one of $7\cdot7\cdot512$ numbers with each of 4096 units; nothing is shared. (c) The convolutions have $138\,357\,544-102\,764\,544-16\,781\,312-4\,097\,000=14\,714\,688$. Add $513\cdot1000=513\,000$: about 15.2 million, a ninth.

---


## P9.4 — Modern Architectures: ResNet, Inception, MobileNet, EfficientNet

### Step 1 — Intuition

VGG ended with 16 or 19 layers. Why not 50? People tried, and something strange happened. The deeper network was worse. Not on the *test* set, which would be ordinary overfitting. It was worse on the **training** set.

Think about how absurd this is. Take a good network with 20 layers. Put 36 more layers on top that simply copy their input. The new network with 56 layers is exactly as good as the old one. So a good solution *exists*. Gradient descent does not find it. A deep stack of ordinary layers cannot easily learn **to do nothing**. This is the **degradation problem**.

The cure of He, Zhang, Ren and Sun is one plus sign. Do not ask two layers to produce the output. Ask them for the **correction**, and add the input yourself. If nothing needs correcting, the layers go to zero, which is easy.

> [!INTUITION]
> Two ways to hand on a manuscript through fifty editors. In the first way each editor *retypes the whole text*, with improvements. After fifty rounds of typing errors nothing is left of it. In the second way each editor attaches a slip: "page 3, line 7, change *is* to *was*". An editor who has no idea attaches an empty slip. The text can only drift slowly, and the author can still see every slip. The second way is a residual network.

The rest of this module is about a different virtue: thrift. Where do the billions of multiplications go, and which of them are needed? The answers are called $1\times1$ convolution, bottleneck, and depthwise separable convolution. All three are one idea: **do not mix space and channels in the same expensive step.**

### Step 2 — Visual mental model

```text
  PLAIN                    RESIDUAL (identity block)       CONVOLUTIONAL BLOCK
                                                           (shape changes, stride s)
   a                        a -----------+                  a -----------+
   |                        |            |                  |            |
  [CONV] BN ReLU           [CONV] BN     |                 [1x1, s]     [1x1, s]
   |                        ReLU         | shortcut         BN ReLU      BN
  [CONV] BN                 |            | (no weights)    [3x3]         |  (shortcut
   |                       [CONV] BN     |                  BN ReLU      |   with weights)
  ReLU                      |            |                 [1x1]         |
   |                       (+)<----------+                  BN           |
   v                        |                               (+)<---------+
                           ReLU                             ReLU
```

The Inception module looks at the same place with several lenses at once and lets the next layer choose:

```text
                           28x28x192
         +-----------+---------+-----------+
         |           |                     |            |
      1x1, 64     1x1, 96               1x1, 16     3x3 max pool, s=1, same
         |           |                     |            |
         |        3x3, 128              5x5, 32      1x1, 32
         |           |                     |            |
     28x28x64    28x28x128             28x28x32     28x28x32
         +-----------+----- concatenate ---+------------+
                           28x28x256
```

And the economy of MobileNet. A normal filter mixes space *and* channels. The separable version does one after the other:

```text
  normal:     each output number = f x f x n_C products

  separable:  DEPTHWISE                         POINTWISE
              one f x f filter per channel      1x1 x n_C filters mix the channels
              R --[f x f]--> R'                 R'\
              G --[f x f]--> G'                 G'-->[1x1x3] --> one output map
              B --[f x f]--> B'                 B'/              (n_C' such filters)
```

### Step 3 — Full development

#### The residual block

Main path, two layers:

$$
\mathbf z^{[l+1]}=\mathbf W^{[l+1]}\mathbf a^{[l]}+\mathbf b^{[l+1]},\quad\mathbf a^{[l+1]}=g(\mathbf z^{[l+1]}),\quad\mathbf z^{[l+2]}=\mathbf W^{[l+2]}\mathbf a^{[l+1]}+\mathbf b^{[l+2]} .
$$

In a plain network we would finish with $g(\mathbf z^{[l+2]})$. The residual block adds the shortcut **before** the last nonlinearity:

$$
\boxed{\;\mathbf a^{[l+2]}=g\big(\mathbf z^{[l+2]}+\mathbf a^{[l]}\big)\;}
$$

**Argument 1: identity is easy.** Let weight decay or initialization bring $\mathbf W^{[l+2]}$ and $\mathbf b^{[l+2]}$ to zero. Then $\mathbf z^{[l+2]}=0$ and

$$
\mathbf a^{[l+2]}=g(\mathbf a^{[l]})=\mathbf a^{[l]},
$$

because $\mathbf a^{[l]}$ is itself the output of a ReLU and therefore not negative. Two extra layers start as a perfect copy and may then learn something useful on top. A plain pair of layers would need weights that reproduce an identity through a nonlinearity. That is a very special point, far from the origin toward which weight decay pulls.

**Argument 2: the gradient has a motorway.** Look at the backward pass. Let $F(\mathbf a)$ be the main path. Ignore the last ReLU for a moment, so $\mathbf a_{k+1}=\mathbf a_k+F_k(\mathbf a_k)$. Unroll:

$$
\mathbf a_K=\mathbf a_k+\sum_{i=k}^{K-1}F_i(\mathbf a_i)\quad\Longrightarrow\quad
\frac{\partial\mathcal L}{\partial\mathbf a_k}=\frac{\partial\mathcal L}{\partial\mathbf a_K}\Big(\mathbf I+\frac{\partial}{\partial\mathbf a_k}\sum_{i=k}^{K-1}F_i(\mathbf a_i)\Big).
$$

The $\mathbf I$ is the motorway. One part of the gradient arrives at every layer *unchanged*, whatever the weights are doing. Compare the plain network, where the gradient is a pure product of Jacobians (P8.1):

$$
\text{plain: }\prod_i\mathbf J_i,\qquad\text{residual: }\prod_i(\mathbf I+\mathbf J_i)=\mathbf I+\sum_i\mathbf J_i+\sum_{i\lt j}\mathbf J_j\mathbf J_i+\cdots
$$

Multiply fifty numbers of size 0.1 and you get $10^{-50}$. Multiply fifty numbers of size $1\pm0.1$ and you stay near 1. The expansion on the right also says that a network of $n$ blocks is a sum over $2^n$ paths of all lengths; most of the gradient comes through the short ones.

> [!TEACHER NOTE]
> **Be careful with the popular explanation.** "Plain nets fail because gradients vanish; skips repair it" is what Ng's course says, and for networks without normalization, such as the one in Block 4b, it is a large part of the truth. But the original paper compared networks *with* batch normalization. Its authors checked that the gradients had healthy norms, and wrote that the degradation is *unlikely* to be caused by vanishing gradients. The deep plain network was simply very slow to optimize. So hold both arguments: skips keep the signal alive, **and** they make the easy thing (do nothing) the default. The second is the one that gave the paper its title, *residual learning*.

**When the shapes differ.** The sum needs equal shapes. In an **identity block** they are equal, thanks to same padding. If the block halves the area or changes the channels, the shortcut needs a matrix too: $\mathbf a^{[l+2]}=g(\mathbf z^{[l+2]}+\mathbf W_s\mathbf a^{[l]})$. In the **convolutional block** $\mathbf W_s$ is a $1\times1$ convolution with stride $s$, followed by batch norm and *no* nonlinearity. The motorway must stay linear.

**ResNet-50.** The deep versions use a **bottleneck**: $1\times1$ to reduce the channels, $3\times3$ on the thin volume, $1\times1$ to restore them. On 256 channels:

$$
\text{two }3\times3:\ 2\cdot9\cdot256^2=1\,179\,648;\qquad
\text{bottleneck }256\to64\to64\to256:\ 16\,384+36\,864+16\,384=69\,632 .
$$

Seventeen times fewer weights. The whole network:

| Stage | Blocks | Filters in a block | Output for $224\times224$ |
|---|---|---|---|
| 1 | $7\times7$, 64, $s=2$; $3\times3$ max pool, $s=2$ | | $56\times56\times64$ |
| 2 | 1 conv block ($s=1$) + 2 identity | 64, 64, 256 | $56\times56\times256$ |
| 3 | 1 conv block ($s=2$) + 3 identity | 128, 128, 512 | $28\times28\times512$ |
| 4 | 1 conv block ($s=2$) + 5 identity | 256, 256, 1024 | $14\times14\times1024$ |
| 5 | 1 conv block ($s=2$) + 2 identity | 512, 512, 2048 | $7\times7\times2048$ |
| end | global average pool, dense 1000 | | 1000 |

Count the layers with weights on the main path: $1+3\cdot(3+4+6+3)+1=50$. (The shortcuts are not counted.) An ensemble of such networks, up to 152 layers deep, won ImageNet 2015 with 3.57% top-5 error.

#### The $1\times1$ convolution

At first it sounds like a joke. Multiply every pixel by one number? With one channel it *is* a joke. With 192 channels it is something else: at every position, take the 192 numbers, form a weighted sum, add a bias, apply ReLU. With $n_C'$ filters you get $n_C'$ such sums. **It is a dense layer that is applied to each pixel separately, with shared weights.** Lin and colleagues called the idea *Network in Network*.

It does three jobs:

1. **Shrink or grow the number of channels.** Pooling shrinks $n_H,n_W$; $1\times1$ shrinks $n_C$.
2. **Add a nonlinearity** without looking at the neighbours.
3. **Mix channels**, after a layer that did not (depthwise convolution).

#### Inception, and the exit test

Should the next filter be $1\times1$, $3\times3$, $5\times5$, or should we pool? Szegedy and colleagues answered: *do all, and concatenate*. The network learns which one to listen to. The idea has a price. Take the $5\times5$ branch.

> [!MATH]
> **The exit test of this Part.** Input $28\times28\times192$, 32 filters of $5\times5$, same padding.
>
> - Output: $28\times28\times32$, with $p=2$.
> - Parameters: $(25\cdot192+1)\cdot32=4801\cdot32=153\,632$.
> - Multiplications: $28\cdot28\cdot32\ \times\ 5\cdot5\cdot192=25\,088\cdot4800=\mathbf{120\,422\,400}$.
>
> Now insert a **bottleneck** of 16 filters $1\times1$:
>
> $$28{\times}28{\times}192\ \xrightarrow{16\ \times\ (1\times1)}\ 28{\times}28{\times}16\ \xrightarrow{32\ \times\ (5\times5)}\ 28{\times}28{\times}32$$
>
> - First step: $28\cdot28\cdot16\times192=2\,408\,448$.
> - Second step: $28\cdot28\cdot32\times25\cdot16=10\,035\,200$.
> - Sum: $\mathbf{12\,443\,648}$. Saved: $107\,978\,752$ multiplications, **89.7%**, a factor of $9.7$.
> - Parameters: $193\cdot16+401\cdot32=3088+12\,832=15\,920$, also about a tenth.

Input and output have the same shapes as before. Does the thin middle hurt? If you do not exaggerate, experience says no. The 192 channels are highly redundant, and the bottleneck is a learned compression, a small PCA with a ReLU (P5.5).

The complete module of the drawing costs $128$ million multiplications; without bottlenecks it would be $303$ million, and since pooling cannot reduce channels, it would output $416$ channels instead of $256$. The next module would suffer again. **GoogLeNet** stacks nine such modules, 22 layers in all. It has **6.6 million** parameters, a twentieth of VGG's, and won ImageNet 2014 with 6.7% top-5 error. During training it also had two *side exits*, small classifiers attached to middle layers. They feed gradient into the early layers and act as a regularizer. (The name honours LeNet; "Inception" honours a film in which people say "we need to go deeper".)

#### Depthwise separable convolution

A normal convolution does two jobs at once. It filters in space, and it combines channels. MobileNet v1 separates them.

**Depthwise step.** One $f\times f$ filter for each input channel; channel $k$ of the output depends only on channel $k$ of the input. **Pointwise step.** $n_C'$ filters of $1\times1\times n_C$.

> [!MATH]
> **The cost ratio, step by step.** Input with $n_C$ channels, output $n_H\times n_W\times n_C'$.
>
> $$\begin{aligned}
> \text{normal:}\quad&n_Hn_Wn_C'\cdot f^2n_C\\
> \text{depthwise:}\quad&n_Hn_Wn_C\cdot f^2\\
> \text{pointwise:}\quad&n_Hn_Wn_C'\cdot n_C
> \end{aligned}$$
>
> Divide the sum of the last two by the first:
>
> $$\frac{n_Hn_Wn_Cf^2+n_Hn_Wn_C'n_C}{n_Hn_Wn_C'f^2n_C}=\boxed{\;\frac1{n_C'}+\frac1{f^2}\;}$$
>
> The picture size and the number of input channels cancel.

Ng's example: $6\times6\times3$ with five $3\times3$ filters gives $4\times4\times5$. Normal: $80\cdot27=2160$. Separable: $4\cdot4\cdot3\cdot9=432$ plus $4\cdot4\cdot5\cdot3=240$, together $672$. The ratio is $0.311=\frac15+\frac19$. In a real network $n_C'$ is large, say 512, and the ratio tends to $1/f^2=\frac19$. **With $3\times3$ filters you save a factor of eight to nine, never more.** Notice also who does the work now: the pointwise step.

What is lost? Freedom. The $f\times f\times n_C\times n_C'$ weights are forced into a factorized form $W_{u,v,k,c}=D_{u,v,k}\,P_{k,c}$. One more prior, and a good one: accuracy falls by about one percentage point.

**MobileNet v1** consists of 13 such pairs, then pooling, dense, softmax.

#### MobileNet v2: the inverted residual

Version 2 repeats a better block 17 times:

$$
n\times n\times c\ \xrightarrow[\text{ReLU6}]{\text{expansion, }1\times1}\ n\times n\times 6c\ \xrightarrow[\text{ReLU6}]{\text{depthwise, }3\times3}\ n\times n\times6c\ \xrightarrow[\textbf{linear}]{\text{projection, }1\times1}\ n\times n\times c,\qquad\text{plus skip.}
$$

Compare with ResNet's bottleneck. ResNet goes *wide → thin → wide* and connects the wide ends. MobileNet v2 goes *thin → wide → thin* and connects the thin ends: an **inverted** residual. Why?

- **Why expand?** The depthwise filter is so cheap that we can afford many channels just for it. More channels mean a richer function inside the block.
- **Why project?** What travels between blocks, and must be kept in the memory of the telephone, is the thin volume.
- **Why no ReLU after the projection?** ReLU sets half of the space to zero. In a wide layer, the information survives in other channels. In a thin layer it is gone for good. Hence the **linear bottleneck**.

For $56\times56\times24$ with expansion 6 the three steps cost $10.8+4.1+10.8=25.7$ million multiplications. One plain $3\times3$ layer on the same 144 channels would cost 585 million.

#### EfficientNet: three dials, one hand

You have a good small network, and suddenly ten times the computing power. What do you enlarge? The **depth** $d$, the **width** $w$ (channels) or the **resolution** $r$? Each alone saturates quickly. A picture with more pixels needs more layers to see an object as a whole, and more channels to describe the finer detail. So turn the three dials together:

$$
d=\alpha^{\phi},\qquad w=\beta^{\phi},\qquad r=\gamma^{\phi},\qquad\alpha\,\beta^2\gamma^2\approx2,\qquad\alpha,\beta,\gamma\ge1 .
$$

Why the squares? The cost of a convolutional network is $\sum_{\text{layers}}n_Hn_W\,n_C\,n_C'\,f^2$. Double the depth and it doubles. Double the width, and *both* $n_C$ and $n_C'$ double: a factor of four. Double the resolution, and both $n_H$ and $n_W$ double: again four. So $\text{cost}\propto d\,w^2r^2$, and with the constraint above, each step of $\phi$ **doubles the bill**. A small grid search at $\phi=1$ gave Tan and Le $\alpha=1.2$, $\beta=1.1$, $\gamma=1.15$. The rule is then used without further search to build the family B0 to B7. The base network B0 itself was found by automatic architecture search and consists of MobileNet v2 blocks.

#### The price list

| Network | Year | Parameters | Multiplications | Top-1 accuracy |
|---|---|---|---|---|
| VGG-16 | 2014 | 138.4 M | 15.5 G | 71.6% |
| GoogLeNet | 2014 | 6.6 M | 1.5 G | 69.8% |
| ResNet-50 | 2015 | 25.6 M | 4.1 G | 76.1% |
| ResNet-152 | 2015 | 60.2 M | 11.5 G | 78.3% |
| MobileNet v2 | 2018 | 3.5 M | 0.30 G | 71.9% |
| EfficientNet-B0 | 2019 | 5.3 M | 0.39 G | 77.7% |

*Parameters and multiplications: computed in Block 4a. Accuracies: as published for the first set of torchvision weights, one central crop, quoted and not measured here.*

Read the first and the last line together. In five years: better by six points, with a twenty-sixth of the weights and a fortieth of the work.

### Step 4 — Algorithmic recipe

**Identity block** (Ng's lab): save `X_shortcut = X`; [1×1 → BN → ReLU]; [3×3 same → BN → ReLU]; [1×1 → BN]; `X = Add()([X, X_shortcut])`; ReLU.

**Choosing a network:**

1. Do not design one. Take a published one with open weights.
2. Accuracy first: ResNet-50 is the honest default baseline. Telephone or browser: MobileNet or EfficientNet-B0.
3. Never build a plain stack deeper than about 15 layers. Add skips.
4. Before an expensive filter, reduce the channels with $1\times1$.
5. Replace the dense head by global average pooling.

```python
# Block 4a — the price list of modern blocks
import torch, torchvision.models as tv
mult = lambda H, W, f, c_in, c_out: H * W * c_out * f * f * c_in

direct = mult(28, 28, 5, 192, 32)                              # the exit test
squeeze, expand = mult(28, 28, 1, 192, 16), mult(28, 28, 5, 16, 32)
print(f"5x5 direct: {direct:,}  |  1x1 then 5x5: {squeeze:,} + {expand:,} = "
      f"{squeeze + expand:,}  |  {direct / (squeeze + expand):.1f} times cheaper")
print(f"parameters: {(25*192 + 1) * 32:,} against {(192 + 1) * 16 + (25*16 + 1) * 32:,}")

one   = mult(28,28,1,192,64)                                   # GoogLeNet module 3a
three = mult(28,28,1,192,96) + mult(28,28,3,96,128)
pool  = mult(28,28,1,192,32)
naive = one + mult(28,28,3,192,128) + direct
print(f"module with bottlenecks {one + three + squeeze + expand + pool:,}, "
      f"without {naive:,}; output channels {64 + 128 + 32 + 32} against {64+128+32+192}")

def separable(H, W, f, c, c2):  return H*W*f*f*c + H*W*c*c2
print("Ng's 6x6x3 example:", mult(4,4,3,3,5), "against", separable(4,4,3,3,5),
      f"= {separable(4,4,3,3,5)/mult(4,4,3,3,5):.4f}, formula {1/5 + 1/9:.4f}")
for c2 in (32, 128, 512, 1024):
    print(f"  f=3, n_c'={c2:4d}: ratio {separable(14,14,3,512,c2)/mult(14,14,3,512,c2):.4f}"
          f" = 1/{mult(14,14,3,512,c2)/separable(14,14,3,512,c2):.2f}")

c, t = 24, 6                                                   # MobileNetV2 block, 56x56x24
e = c * t;  parts = [mult(56,56,1,c,e), 56*56*9*e, mult(56,56,1,e,c)]
print(f"inverted residual 24->{e}->24: {parts}, sum {sum(parts):,}; plain 3x3 on {e} "
      f"channels: {mult(56,56,3,e,e):,}")

a, b, g = 1.2, 1.1, 1.15                                       # EfficientNet
print(f"alpha*beta^2*gamma^2 = {a * b*b * g*g:.3f}")
for phi in (1, 3):
    print(f"  phi={phi}: depth x{a**phi:.2f}, width x{b**phi:.2f}, resolution "
          f"{224 * g**phi:.0f}, flops x{(a*b*b*g*g)**phi:.2f}")

def macs(net, r):                                              # count with forward hooks
    total = [0]
    def hook(m, i, o):
        if isinstance(m, torch.nn.Conv2d):
            total[0] += o[0].numel() * m.weight[0].numel()
        if isinstance(m, torch.nn.Linear): total[0] += m.weight.numel()
    for m in net.modules(): m.register_forward_hook(hook)
    net.eval()(torch.zeros(1, 3, r, r));  return total[0]
print(f"{'network':14s}{'parameters':>13s}{'multiplications':>17s}")
with torch.device("meta"):
    for name, kw in (("vgg16", {}),
                     ("googlenet", dict(aux_logits=False, init_weights=False)),
                     ("resnet50", {}), ("resnet152", {}), ("mobilenet_v2", {}),
                     ("efficientnet_b0", {})):
        net = getattr(tv, name)(**kw)
        print(f"{name:14s}{sum(p.numel() for p in net.parameters()):13,d}"
              f"{macs(net, 224)/1e6:15,.0f} M")
```

```text
5x5 direct: 120,422,400  |  1x1 then 5x5: 2,408,448 + 10,035,200 = 12,443,648  |  9.7 times cheaper
parameters: 153,632 against 15,920
module with bottlenecks 128,049,152, without 303,464,448; output channels 256 against 416
Ng's 6x6x3 example: 2160 against 672 = 0.3111, formula 0.3111
  f=3, n_c'=  32: ratio 0.1424 = 1/7.02
  f=3, n_c'= 128: ratio 0.1189 = 1/8.41
  f=3, n_c'= 512: ratio 0.1131 = 1/8.84
  f=3, n_c'=1024: ratio 0.1121 = 1/8.92
inverted residual 24->144->24: [10838016, 4064256, 10838016], sum 25,740,288; plain 3x3 on 144 channels: 585,252,864
alpha*beta^2*gamma^2 = 1.920
  phi=1: depth x1.20, width x1.10, resolution 258, flops x1.92
  phi=3: depth x1.73, width x1.33, resolution 341, flops x7.08
network          parameters  multiplications
vgg16           138,357,544         15,470 M
googlenet         6,624,904          1,498 M
resnet50         25,557,032          4,089 M
resnet152        60,192,808         11,514 M
mobilenet_v2      3,504,872            301 M
efficientnet_b0    5,288,548            386 M
```

> [!PITFALL]
> Fewer multiplications do not always mean less *time*. A depthwise convolution reads a lot of memory for each multiplication, and on a large GPU it can be hardly faster than a normal one. Measure on the device you will use.

The degradation experiment, in miniature. The blocks have no batch norm. The residual ones start as exact copies, because the second filter starts at zero.

```python
# Block 4b — degradation: the same depth with and without skip connections
import numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
X, y = load_digits(return_X_y=True)
X = torch.tensor(X.reshape(-1, 1, 8, 8) / 8 - 1, dtype=torch.float32);  y = torch.tensor(y)
idx = torch.randperm(len(X), generator=torch.Generator().manual_seed(0))
tr, te = idx[:1200], idx[1200:]

class Block(nn.Module):
    def __init__(self, c, skip):
        super().__init__();  self.skip = skip;  C = lambda: nn.Conv2d(c, c, 3, padding=1)
        self.c1, self.c2 = C(), C()
        for m in (self.c1, self.c2):
            nn.init.kaiming_normal_(m.weight, nonlinearity="relu");  nn.init.zeros_(m.bias)
        if skip: nn.init.zeros_(self.c2.weight)          # start as the identity
    def forward(self, a):
        z = self.c2(torch.relu(self.c1(a)))
        return torch.relu(z + a) if self.skip else torch.relu(z)

def net(blocks, skip, c=12):
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(1, c, 3, padding=1), nn.ReLU(),
        *[Block(c, skip) for _ in range(blocks)],
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c, 10))

loss = nn.CrossEntropyLoss();  torch.set_num_threads(1)
print("depth |  kind    | loss after 10 epochs | train acc | test acc")
for blocks in (2, 8, 20):
    for skip in (False, True):
        n = net(blocks, skip);  opt = torch.optim.Adam(n.parameters(), 2e-3)
        for ep in range(10):
            for i in tr[torch.randperm(len(tr))].split(64):
                opt.zero_grad();  l = loss(n(X[i]), y[i]);  l.backward();  opt.step()
        with torch.no_grad():
            L = loss(n(X[tr]), y[tr]).item()
            a, b = [(n(X[s]).argmax(1) == y[s]).float().mean().item() for s in (tr, te)]
        print(f"{2*blocks + 2:5d} | {'residual' if skip else 'plain   '} | {L:20.3f} |"
              f" {a:9.1%} | {b:8.1%}")

# The scalar model of the argument: product of w against product of (1 + w)
rng = np.random.default_rng(0);  w = rng.normal(0, 0.1, size=(10000, 50))
print(f"50 layers, slopes w ~ N(0, 0.1^2): median |prod w| = "
      f"{np.median(abs(w.prod(1))):.1e}, median prod(1+w) = {np.median((1+w).prod(1)):.2f}")
```

```text
depth |  kind    | loss after 10 epochs | train acc | test acc
    6 | plain    |                0.790 |     78.7% |    76.7%
    6 | residual |                0.750 |     76.6% |    72.0%
   18 | plain    |                0.602 |     76.7% |    75.7%
   18 | residual |                0.211 |     92.8% |    90.5%
   42 | plain    |                2.306 |     10.4% |     8.9%
   42 | residual |                0.134 |     95.3% |    92.8%
50 layers, slopes w ~ N(0, 0.1^2): median |prod w| = 2.2e-64, median prod(1+w) = 0.78
```

At 6 layers the skip makes no difference. At 18 it helps. At 42 the plain network has learned **nothing**: its loss is $\ln10=2.303$, pure guessing, on the *training* set. The residual network of the same depth is the best of all. The last line is the argument in one number: a product of slopes against a product of one-plus-slopes.

### Step 5 — Cross-book synthesis

The books of 2006–2016 end about here; this module lives from Ng's Course 4 (week 2) and the original papers.

| Idea | Old root | Modern form |
|---|---|---|
| skip connection | Bishop §5.1 allows skip-layer weights; Goodfellow §6.4 mentions them as an architectural choice | ResNet; and every Transformer block (Part 10) |
| factorize the kernel | separable filters, Goodfellow §9.8 | depthwise separable convolution |
| restrict channel connections | LeNet's C3 table; grouped channels, Goodfellow §9.5 | groups; depthwise |
| learned compression | PCA (P5.5) | $1\times1$ bottleneck |
| auxiliary outputs | greedy supervised pretraining (P8.6) | side exits of GoogLeNet |

Course and paper differ on one sentence. The course says that extra residual layers "do not hurt". In the paper, a network with 1202 layers on CIFAR-10 had a *worse* test error than one with 110, at a similar training error: plain overfitting. Skips cure the optimization problem, not the statistical one.

### Step 6 — Pitfalls & checkpoints

- **Adding after the ReLU** instead of before: then the main path can only add positive numbers.
- **Two different "bottlenecks".** ResNet and Inception thin out the *middle*. MobileNet v2's bottlenecks are the thin *ends*.
- **"$1\times1$ needs one weight."** On 16 input channels, one such filter has 17 parameters.
- **Concatenate or add?** Inception and U-Net concatenate (channels grow). ResNet adds (channels must match).

> [!CHECKPOINT]
> (a) A residual block has $\mathbf a^{[l]}=(2,0,1)$ and $\mathbf z^{[l+2]}=(-3,1,0)$. Compute $\mathbf a^{[l+2]}$. (b) A depthwise separable layer replaces a normal $5\times5$ layer with 128 output channels. Savings? (c) MobileNet v2 with input $n\times n\times3$, expansion 6: how many expansion filters of which size, and how many projection filters? (d) You scale EfficientNet with $\phi=3$. By how much does the cost rise?
>
> **Answers.** (a) $g(-1,1,1)=(0,1,1)$. (b) $\frac1{128}+\frac1{25}=0.0478$: a factor of 21. (c) 18 filters of $1\times1\times3$; 3 filters of $1\times1\times18$. (d) $1.92^3=7.1$; ideally $2^3=8$.

---


## P9.5 — Practical Computer Vision: Data, Augmentation, Transfer

### Step 1 — Intuition

You have 300 photographs of alpacas and no data centre. VGG was trained with 1.2 million. Give up? No. Three sources of knowledge are available for free.

1. **You know what does not matter.** An alpaca in the mirror is an alpaca. So is an alpaca at dusk. Show the network these variations: *augmentation*.
2. **Somebody else has already trained.** The first layers of a network that has seen a million pictures know edges, textures, fur and eyes. Your alpacas also have edges, textures, fur and eyes. *Transfer learning*.
3. **You may ask several times.** At test time look at the picture in ten slightly different ways, and vote.

> [!INTUITION]
> Ng distinguishes two sources of knowledge: labelled data, and hand engineering. The less you have of the first, the more you need of the second. Speech recognition has a lot of data, object detection has less. Transfer learning is the third way: borrowed data. An apprentice who has worked for ten years as a carpenter needs a week to learn how to build violin cases, not ten years.

### Step 2 — Visual mental model

```text
  a network trained on 1.2 million pictures

  [edges] -> [textures] -> [parts] -> [objects] -> [1000 classes]
     general  --------------------------->  special

  few data:     [======== frozen =============]    [new softmax]     train the head only
  some data:    [==== frozen ====][-- train ---]   [new softmax]     thaw the last blocks
  many data:    [-------- train everything ----]   [new softmax]     old weights = initialization
```

Freeze more when you have less. The early layers are the last ones you should touch: they are the most general.

### Step 3 — Full development

#### Preprocessing: less than you think

Goodfellow §12.2 is refreshingly short. Vision needs little preprocessing. The one thing that is strictly necessary: **all pictures on the same scale**, for example $[0,1]$ or $[-1,1]$. Mixing pictures in $[0,1]$ with pictures in $[0,255]$ usually ends in failure. Cropping or scaling to one size is needed only if the architecture demands it. AlexNet had exactly one more step: subtract from each pixel its mean over the training set.

With large data and large networks, leave the rest to the learning. With small ones, it helps to remove variation that is certainly irrelevant. The most important such variation is **contrast**, the standard deviation of the pixels.

**Global contrast normalization** (GCN) works on one picture at a time:

$$
\mathsf X'_{ijk}=s\;\frac{\mathsf X_{ijk}-\bar{\mathsf X}}{\max\Big\{\epsilon,\ \sqrt{\lambda+\frac1{3rc}\sum_{i,j,k}(\mathsf X_{ijk}-\bar{\mathsf X})^2}\Big\}},\qquad\bar{\mathsf X}=\frac1{3rc}\sum_{i,j,k}\mathsf X_{ijk} .
$$

Why $\lambda$ and $\epsilon$? A photograph of a white wall has almost no contrast. Divide by it, and you blow up sensor noise and compression artefacts to full size. For large natural pictures this rarely matters, and one takes $\lambda=0$, $\epsilon=10^{-8}$. For small random patches, near-constant ones are common, and regularization is needed (Coates and colleagues: $\epsilon=0$, $\lambda=10$, on pixel values up to 255).

*A picture for the mind.* A picture is a vector in $\mathbb R^{3rc}$. Its *direction* is the pattern, its *length* the contrast. GCN with $\lambda=0$ puts all pictures on a sphere. Networks react better to directions than to lengths: a linear unit whose threshold must cut a ray at the right distance needs carefully matched weights and bias, while directions are what $\mathbf w^\top\mathbf x$ measures. (Do not confuse GCN with **sphering** or whitening. Whitening rescales the principal components *of the data set* to equal variance (P5.5), and turns an ellipsoid into a ball. GCN works on each example alone.)

**Local contrast normalization** (LCN) does the same with the mean and standard deviation of a *neighbourhood* of each pixel. GCN of a scene with a bright sky and a dark forest makes the difference of sky and forest stand out, and the trees remain invisible. LCN brings out the edges in both. It is computed with two (separable) convolutions, it is differentiable, and it can even serve as a layer. It needs regularization more urgently, because small windows are often constant.

#### Augmentation for pictures

The principle was derived in P8.2: a transformation that keeps the label adds truthful examples. Vision has the richest supply of such transformations of all fields.

| Transformation | Keeps the label if… | Remember |
|---|---|---|
| **mirror**, left–right | the class has no handedness | fatal for letters, digits, traffic signs with arrows, left/right organs |
| **random crop** (and rescale) | the object is still in the crop | the most valuable one; teaches position and scale |
| rotation, shear | small angles | a "6" becomes a "9" |
| **colour shift**: add to R, G, B | the colour is not the class | not for ripe and unripe tomatoes |
| elastic distortion | handwriting | took Simard's error from 1.40% to 0.74% |
| erase a patch | the rest is sufficient | dropout for the input |

AlexNet's **PCA colour augmentation** is a refined form of the third-last idea. Compute the $3\times3$ covariance of RGB over the training set, with eigenvectors $\mathbf p_i$ and eigenvalues $\lambda_i$. For each picture draw $\alpha_i\sim\mathcal N(0,0.1^2)$ and add to every pixel

$$
[\mathbf p_1,\mathbf p_2,\mathbf p_3]\,[\alpha_1\lambda_1,\;\alpha_2\lambda_2,\;\alpha_3\lambda_3]^\top .
$$

If the pictures vary mostly in red and blue, the noise is mostly in red and blue. It imitates a change in the colour and brightness of the light.

In practice, processor threads load and distort the pictures while the GPU trains on the previous batch. Distort anew in every epoch; do not save ten distorted copies on the disk. **And only the training set is augmented.** Resizing and normalization, on the other hand, are part of the model and must be identical in training and test.

> [!CHECKPOINT]
> Why does shifting the training pictures by one pixel help Nielsen's *convolutional* network (99.23% → 99.37%), if convolution is already equivariant to shifts?
>
> **Answer.** Equivariance holds for the feature maps. The dense layers behind them are not equivariant: a feature that moves to the next pooling cell enters through different weights. Pooling removes only shifts inside a cell, and even this imperfectly (Block 1b). The augmentation teaches the *dense* layers.

#### Transfer learning, in practice

The theory was in P8.9. Now the craft. Ng's lab takes **MobileNet v2**, trained on ImageNet, and builds an alpaca detector from a few hundred pictures.

| Step | What | Why |
|---|---|---|
| 1 | load the network with `include_top=False`; input $160\times160\times3$ | the 1000 old classes are useless |
| 2 | the body returns $5\times5\times1280$ ($160/32=5$) | 2 257 984 parameters |
| 3 | freeze the body: `base_model.trainable = False` | few data cannot move two million weights sensibly |
| 4 | augment: horizontal flip, rotation; scale pixels to $[-1,1]$ | *the scale the body was trained with* |
| 5 | GAP → dropout 0.2 → **one** linear unit | $1280+1=1281$ trainable parameters |
| 6 | train the head: Adam, a few epochs | it is logistic regression on learned features |
| 7 | thaw the layers from number 126 on; learning rate divided by **10**; a few epochs more | fine-tune the specialized part |

Four details decide between success and an afternoon of despair.

- **First the head, then the body.** A new head is random, and its error signal is large noise. Sent into thawed layers, it would destroy in a minute what took weeks to learn.
- **A small learning rate for fine-tuning.** You want to adjust, not to relearn.
- **Batch norm stays in inference mode** (`base_model(x, training=False)`). Its running means come from a million pictures. Do not replace them by means over your batch of 32.
- **Same preprocessing as the original.** A body trained on $[-1,1]$ that is fed $[0,255]$ produces confident nonsense.

If the body is completely frozen, there is a shortcut. Its output for a given picture never changes. Compute the 1280 features once, save them, and train a small classifier on this table in seconds. (With fresh augmentation in each epoch you lose the shortcut.)

How far should you thaw? Follow your data, as in the drawing. With very many pictures train everything, and use the old weights merely as an initialization. Ng's advice for vision is unusually strong: except with an exceptionally large data set of your own, you should almost always start from a pretrained network.

#### Features without labels

Before transfer was common, Goodfellow §9.9 lists cheaper ways to get filters: **random** ones (which work surprisingly well), **hand-made** ones (Gabor filters, P9.9), and **unsupervised** ones, for example $k$-means on small patches, where the centroids serve as filters (P5.1). An elegant use of random filters is due to Saxe and colleagues: train only the last layer of many candidate architectures with random filters, choose the best one, and only then train it completely. It is a fast comparison of *architectures*, not of weights.

#### Winning competitions: vote

- **Ensembles.** Train 3 to 15 networks independently, average their *outputs* $\hat{\mathbf y}$ (not their weights). Typical gain: one or two percent. Price: 3 to 15 times the running time (P4.5).
- **Multi-crop at test time.** Run the classifier on several versions of the test picture and average. The classical **10-crop** takes the centre and four corners, each also mirrored: $5\times2=10$. Only one network is kept in memory, but it runs ten times.

Goodfellow calls the second "a vote of an ensemble whose members see different versions of the input". Both belong in benchmarks and competitions, and only rarely in a product.

### Step 4 — Algorithmic recipe

1. Look at 100 of your pictures. Which variations do *not* change the label?
2. Baseline: pretrained network, frozen, new head. One hour.
3. Error analysis on the dev set (P8.8), by hand, before anything else.
4. Augment with what you found in step 1. Look at a sheet of augmented pictures with your own eyes.
5. Thaw the last block, learning rate a tenth. Compare on the dev set.
6. Multi-crop or an ensemble only if somebody pays for the computing time.

```python
# Block 5a — contrast normalization and label-preserving distortions
import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.datasets import load_digits
rng = np.random.default_rng(0)

def gcn(X, s=1.0, lam=0.0, eps=1e-8):          # Goodfellow (12.3), one image at a time
    axes = tuple(range(1, X.ndim))
    Z = X - X.mean(axis=axes, keepdims=True)
    return s * Z / np.maximum(eps, np.sqrt(lam + (Z**2).mean(axis=axes, keepdims=True)))

img = rng.random((1, 16, 16, 3))
dim = 0.2 * img + 0.5                          # same scene in fog: low contrast, brighter
print("distance before GCN:", round(float(np.linalg.norm(img - dim)), 3),
      "| after:", round(float(np.linalg.norm(gcn(img) - gcn(dim))), 6))
g = gcn(rng.random((1000, 48)))
print("every image has norm sqrt(n):", np.allclose(np.linalg.norm(g, axis=1), 48**.5))
flat = 0.5 + 1e-3 * rng.normal(size=(1, 16, 16, 1))     # an empty wall with sensor noise
print(f"std of an almost empty image: lam=0 -> {gcn(flat).std():.2f}, "
      f"lam=0.01 -> {gcn(flat, lam=0.01).std():.3f}")

def lcn(x, sigma=2.0, eps=1e-2):               # one channel, Gaussian window
    mu = gaussian_filter(x, sigma)
    return (x - mu) / np.maximum(eps, np.sqrt(gaussian_filter((x - mu)**2, sigma)))
r, c = np.indices((32, 64))
tex = np.sin(r) * np.where(c < 32, 1.0, 0.05)  # strong texture left, faint texture right
for name, z in (("raw", tex), ("GCN", gcn(tex[None])[0]), ("LCN", lcn(tex))):
    print(f"{name}: std left {z[8:-8, 4:24].std():.3f}, right {z[8:-8, 40:60].std():.3f}")

# A distortion must keep the label. Does a mirror? Ask a 1-NN trained on real digits.
X, y = load_digits(return_X_y=True);  I = X.reshape(-1, 8, 8)
def knn(Q, own):                               # leave the image itself out
    d = ((Q.reshape(-1, 1, 64) - X[None])**2).sum(2);  d[own, own] = np.inf
    return y[d.argmin(1)]
own = np.arange(len(X));  p0, p1 = knn(I, own), knn(I[:, :, ::-1], own)
print("1-NN label kept after mirroring, per digit:",
      {int(k): round(float((p1 == y)[y == k].mean()), 2) for k in range(10)})
print("accuracy on the true images:", round(float((p0 == y).mean()), 3))
```

```text
distance before GCN: 6.783 | after: 0.0
every image has norm sqrt(n): True
std of an almost empty image: lam=0 -> 1.00, lam=0.01 -> 0.010
raw: std left 0.713, right 0.036
GCN: std left 1.439, right 0.072
LCN: std left 1.009, right 1.009
1-NN label kept after mirroring, per digit: {0: 0.99, 1: 0.65, 2: 0.17, 3: 0.01, 4: 0.6, 5: 0.0, 6: 0.0, 7: 0.03, 8: 0.86, 9: 0.16}
accuracy on the true images: 0.988
```

GCN makes the scene in fog identical to the clear one. The empty wall shows what $\lambda$ is for. In the third experiment GCN leaves the faint half of the texture twenty times fainter than the strong half, and LCN brings both to the same contrast. The last lines are the warning: mirror a digit, and a classifier that is right in 98.8% of all cases agrees with the old label for "0" and "8", and practically never for "3", "5", "6" and "7".

```python
# Block 5b — transfer learning: freeze, fine-tune, or start from scratch
import copy, numpy as np, torch, torch.nn as nn
from sklearn.datasets import load_digits
torch.set_num_threads(1);  rng = np.random.default_rng(0)
X, y = load_digits(return_X_y=True)
def place(images):                                 # digits at random places, with noise
    out = 0.15 * rng.normal(size=(len(images), 1, 16, 16)).astype(np.float32)
    for o, im in zip(out, images):
        r, c = rng.integers(0, 9, 2);  o[0, r:r+8, c:c+8] += im.reshape(8, 8) / 16
    return torch.tensor(out)
src, tgt = np.flatnonzero(y < 6), np.flatnonzero(y >= 6)
Xs, ys = place(X[np.tile(src, 3)]), torch.tensor(np.tile(y[src], 3))    # task 1: 0-5
Xt, yt = place(X[tgt]), torch.tensor(y[tgt] - 6)                        # task 2: 6-9

def body():
    return nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.AdaptiveMaxPool2d(1), nn.Flatten())

def fit(net, params, A, B, steps, lr):
    opt = torch.optim.Adam(params, lr)
    for _ in range(steps):
        i = torch.randint(len(A), (min(32, len(A)),))
        opt.zero_grad();  nn.functional.cross_entropy(net(A[i]), B[i]).backward()
        opt.step()

torch.manual_seed(0);  base = nn.Sequential(body(), nn.Linear(64, 6))
fit(base, base.parameters(), Xs, ys, 700, 2e-3)
start = copy.deepcopy(base[0].state_dict())        # keep the body, throw the head away

print("labels per class | from scratch | frozen body | then fine-tuned, lr/20")
for k in (2, 5, 20, 100):
    res = []
    for seed in range(3):
        torch.manual_seed(seed);  row = []
        idx = torch.cat([torch.nonzero(yt == c)[:, 0][torch.randperm((yt == c).sum())[:k]]
                         for c in range(4)])
        rest = torch.ones(len(yt), dtype=bool);  rest[idx] = False
        acc = lambda n: (n(Xt[rest]).argmax(1) == yt[rest]).float().mean().item()
        net = nn.Sequential(body(), nn.Linear(64, 4))
        fit(net, net.parameters(), Xt[idx], yt[idx], 180, 2e-3);  row.append(acc(net))
        net = nn.Sequential(body(), nn.Linear(64, 4));  net[0].load_state_dict(start)
        fit(net, net[1].parameters(), Xt[idx], yt[idx], 180, 1e-2);  row.append(acc(net))
        fit(net, net.parameters(), Xt[idx], yt[idx], 180, 5e-4);  row.append(acc(net))
        res.append(row)
    a = np.mean(res, 0);  print(f"{k:16d} | {a[0]:12.1%} | {a[1]:11.1%} | {a[2]:12.1%}")
```

```text
labels per class | from scratch | frozen body | then fine-tuned, lr/20
               2 |        33.6% |       55.3% |        58.2%
               5 |        38.7% |       66.6% |        66.0%
              20 |        71.6% |       75.0% |        79.7%
             100 |        83.0% |       80.5% |        90.1%
```

The body has learned to see on the digits 0–5. It never saw a 6, 7, 8 or 9. Read the table from top to bottom, for it is the drawing of Step 2 in numbers. With 2 or 5 labels per class, the borrowed features are worth more than twenty points, and fine-tuning adds little that is not noise. With 20, fine-tuning pays. With 100, the frozen body has become a **cage**: training from scratch overtakes it. But the fine-tuned network, which starts from the borrowed weights and is free to leave them, beats both.

### Step 5 — Cross-book synthesis

| Topic | Goodfellow | Nielsen | Ng C4 W2 |
|---|---|---|---|
| preprocessing | **§12.2: GCN, LCN**, and the advice to do little | subtract nothing, divide by 255 | normalize; same in train and test |
| augmentation | §7.4, §12.2 | shifts by one pixel, step by step | **mirror, crop, colour; the pipeline** |
| features from elsewhere | random, $k$-means, greedy (§9.9) | — | **pretrained networks** |
| voting | test-time ensemble | five networks: 99.67% | ensembles, 10-crop |

### Step 6 — Pitfalls & checkpoints

- **Augmenting before splitting.** Then a distorted copy of a training picture sits in the test set. Split first.
- **Ten photographs of the same alpaca** in both sets are the same mistake. Split by animal, by patient, by day.
- **Forgetting `trainable=False` before `compile`** (Keras), or forgetting to give only the head's parameters to the optimizer (PyTorch).
- **Bilinear resizing here, area averaging there.** Two libraries give different pixels. A few points of accuracy can vanish this way between laboratory and product.

> [!CHECKPOINT]
> You have 100 000 cat pictures from a door camera, three classes: Tigger, Misty, neither. A friend has 300. What do the two of you do?
>
> **Answer.** The friend freezes everything, trains a softmax with three outputs, and precomputes the features. You replace the softmax too, but thaw many layers or all, and use the pretrained weights as initialization with a small learning rate.

---


## P9.6 — Object Detection

### Step 1 — Intuition

So far the network answers one question: *what is in the picture?* A car that drives by itself needs more. Three tasks, each harder than the one before:

- **Classification**: "car".
- **Classification with localization**: "car, and it is *here*". One object, one box.
- **Detection**: "a car here, another one there, a pedestrian at the left". Any number of objects.

The step from the first to the second is astonishingly small. A network can output any numbers you like. So let it output four more: the box. The step from the second to the third is the real problem. How does a network with a *fixed* output size report an *unknown number* of things?

> [!INTUITION]
> A teacher on a school trip must report all birds in a meadow. One person with one sheet of paper would get confused. So the teacher divides the meadow into squares and puts one child into each. The rule: *you report a bird only if its middle is in your square.* Every child has the same small form: "Bird? Where exactly? How large? Which kind?" Most forms come back with "no bird". If two neighbours report the same bird anyway, the teacher keeps the more confident report. That is YOLO: a grid, a fixed form per cell, and non-max suppression.

### Step 2 — Visual mental model

```mermaid
flowchart TB
    I["<b>Image</b><br/>608 x 608 x 3"] --> C["<b>One ConvNet, one pass</b><br/>total stride 32"]
    C --> T["<b>Output tensor</b><br/>19 x 19 x 5 anchors x (5 + classes)"]
    T --> D["<b>Decode</b><br/>cell + offset gives midpoint,<br/>anchor times factor gives size"]
    D --> S["<b>Score</b> = p_c times class probability<br/>1805 boxes, one best class each"]
    S --> F{"score at least 0.6?"}
    F -->|no| X["discard"]
    F -->|yes| P["<b>For each class:</b> take the box<br/>with the highest score, output it"]
    P --> Q["discard all remaining boxes<br/>with IoU at least 0.5 to it"]
    Q --> R{"boxes left?"}
    R -->|yes| P
    R -->|no| O["<b>Final boxes</b>"]

    classDef net fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef dec fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef sup fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class I,C,T net
    class D,S,F,X dec
    class P,Q,R,O sup
```

*Blue: the network. Green: arithmetic on its output, and the threshold. Orange: non-max suppression.*

The box and its coordinates inside a grid cell:

```text
   whole image: (0,0) top left, (1,1) bottom right       one cell of a 3x3 grid

   +-------+-------+-------+                              (0,0)--------------+
   |       |       |       |                                |                |
   +-------+-------+-------+                                |      * (0.4, 0.3) = (b_x, b_y)
   |       |       | [ * ] |  <- midpoint in this cell      |                |
   +-------+-------+-------+                                |                |
   |       |       |       |                                +--------------(1,1)
   +-------+-------+-------+     b_h = 0.5, b_w = 0.9: size in units of CELLS, may exceed 1
```

### Step 3 — Full development

#### Classification with localization

Three classes (pedestrian, car, motorcycle) and background, at most one object. Let the network output

$$
\mathbf y=[\,p_c,\;b_x,\;b_y,\;b_h,\;b_w,\;c_1,\;c_2,\;c_3\,]^\top .
$$

$p_c$ says whether there is an object at all. $(b_x,b_y)$ is the midpoint of the box, $b_h,b_w$ are height and width, all as fractions of the picture. Two labels, one with a car and one without anything:

$$
\mathbf y=[1,\;0.5,\;0.7,\;0.3,\;0.4,\;0,\;1,\;0]^\top,\qquad\mathbf y=[0,\;?,\;?,\;?,\;?,\;?,\;?,\;?]^\top .
$$

The question marks mean **"do not care"**. Where no object is, it makes no sense to punish a wrong box. So the loss comes in two pieces:

$$
\boxed{\;\mathcal L(\hat{\mathbf y},\mathbf y)=\begin{cases}\sum_{k=1}^{8}(\hat y_k-y_k)^2&\text{if }y_1=1,\\[2pt](\hat y_1-y_1)^2&\text{if }y_1=0.\end{cases}\;}
$$

Squared error everywhere is the simple version, and it works. The better version follows Part 7: logistic loss for $p_c$, squared error for the four box numbers, softmax cross-entropy for the classes.

> [!MATH]
> **The gradient of "do not care".** Write the loss with a mask: $\mathcal L=(\hat y_1-y_1)^2+y_1\sum_{k\ge2}(\hat y_k-y_k)^2$. Then $\partial\mathcal L/\partial\hat y_k=2y_1(\hat y_k-y_k)$ for $k\ge2$. In a picture without an object the box outputs receive the gradient **zero**. The network is not told "the box is at 0". It is told nothing. In code: multiply by $y_1$. Forget it, and the network learns to pull all boxes into the upper left corner.

**Landmarks.** Nothing restricts us to boxes. For the corners of the eyes, the tip of the nose, 64 points of a face, output 64 pairs: $1+2\cdot64=129$ numbers. For the pose of a person, take the joints. One condition: the *order* of the points must be the same in all labels. Point 7 is always the left corner of the left eye.

#### Sliding windows, and why they are free

The old road to detection has three steps. Train a classifier on closely cropped pictures: car or no car. Slide a window over the photograph and classify every crop. Repeat with larger windows. With linear classifiers this was fine. With a ConvNet, thousands of forward passes for one photograph are too expensive, and a coarse stride misses the object.

But neighbouring windows overlap almost completely. The network computes the same edges again and again. The remedy (Sermanet and colleagues, *OverFeat*, 2013) has two steps.

**Step 1: turn dense layers into convolutions.** A dense layer that reads a $5\times5\times16$ volume into 400 units computes 400 weighted sums over 400 numbers. A convolution with 400 filters of size $5\times5\times16$ computes *the same* 400 sums and calls the output $1\times1\times400$. The next dense layer becomes a $1\times1$ convolution:

$$
14{\times}14{\times}3\xrightarrow{5\times5}10{\times}10{\times}16\xrightarrow{\text{pool }2}5{\times}5{\times}16\xrightarrow{5\times5}1{\times}1{\times}400\xrightarrow{1\times1}1{\times}1{\times}400\xrightarrow{1\times1}1{\times}1{\times}4 .
$$

**Step 2: feed a larger picture.** A convolution does not care about the size. With $16\times16$ the final output is $2\times2\times4$: the answers for the four possible windows. With $28\times28$ it is $8\times8\times4$: sixty-four windows with a stride of 2, which is the stride of the pooling layer. **One pass, all windows, exactly the same numbers.** Block 6b verifies it.

One weakness remains. The box is always a window. If the car does not fit the window, bad luck.

#### YOLO: you only look once

Redmon and colleagues combine both ideas: the grid of outputs from the sliding window, and the box coordinates from localization. Lay an $S\times S$ grid over the picture ($3\times3$ for teaching, $19\times19$ in practice). Every cell has its own vector $\mathbf y$.

**The rule of assignment.** An object belongs to the *one* cell that contains its **midpoint**, even if it covers ten cells. With three classes the target is a $3\times3\times8$ tensor.

**The encoding.** For a box with midpoint $(x,y)$ and size $(h,w)$, all as fractions of the picture:

$$
\text{col}=\lfloor xS\rfloor,\quad\text{row}=\lfloor yS\rfloor,\qquad b_x=xS-\text{col},\quad b_y=yS-\text{row},\qquad b_h=hS,\quad b_w=wS .
$$

$b_x,b_y$ lie between 0 and 1 by construction. $b_h,b_w$ are measured in cells and *may be larger than 1*.

This is *not* the same as running the localization network 361 times. It is one convolutional network, with shared computation. It runs in real time, and each cell sees far more of the picture than its own area, because its receptive field is large.

#### Intersection over union

When is a predicted box right? Compare the two areas:

$$
\boxed{\;\mathrm{IoU}(A,B)=\frac{\lvert A\cap B\rvert}{\lvert A\cup B\rvert}=\frac{\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert-\lvert A\cap B\rvert}\;}
$$

By convention a detection counts as correct from $\mathrm{IoU}\ge0.5$. The intersection of two boxes given by corners is again a box:

$$
\text{width}=\max\big(0,\ \min(x_2^A,x_2^B)-\max(x_1^A,x_1^B)\big),\qquad\text{height in the same way.}
$$

The $\max(0,\cdot)$ is essential. For two boxes that are apart in *both* directions, two negative numbers would give a positive "area".

#### Non-max suppression, worked step by step

At test time a car often excites several cells, each of which believes to hold the midpoint. **Non-max suppression** (NMS) cleans up. For each class:

1. Discard all boxes with a score below 0.6.
2. Among the rest take the box with the **highest** score. Output it.
3. Discard every remaining box whose IoU with it is at least 0.5.
4. While boxes remain, go to 2.

Six boxes for "car", corners $(x_1,y_1,x_2,y_2)$ in pixels, all with a score above 0.6:

| Box | Corners | Score | IoU with 0 | IoU with 2 |
|---|---|---|---|---|
| 0 | (100, 100, 210, 210) | **0.90** | — | 0 |
| 1 | (105, 98, 215, 208) | 0.75 | $\frac{105\cdot108}{24\,200-11\,340}=0.88$ | 0 |
| 2 | (250, 100, 360, 210) | **0.80** | 0 | — |
| 3 | (245, 110, 350, 215) | 0.70 | 0 | $\frac{100\cdot100}{23\,125-10\,000}=0.76$ |
| 4 | (100, 120, 205, 260) | 0.65 | $\frac{105\cdot90}{26\,800-9450}=0.54$ | 0 |
| 5 | (300, 105, 410, 215) | **0.62** | 0 | $\frac{60\cdot105}{24\,200-6300}=0.35$ |

- **Round 1.** Best: box 0 (0.90). Output. Boxes 1 (0.88) and 4 (0.54) overlap too much: gone.
- **Round 2.** Left: 2, 3, 5. Best: box 2 (0.80). Output. Box 3 (0.76) goes. Box 5 (0.35) stays.
- **Round 3.** Left: 5. Output.

Result: boxes 0, 2, 5. Is box 5 a second car, half hidden behind the first? Or a bad detection of the same one? NMS cannot know. A threshold of 0.3 would delete it; a threshold of 0.7 would keep box 4 as well. **The threshold is a belief about how closely real objects crowd together.** In a parking lot, choose it higher.

#### Anchor boxes

One cell can report one object. What if a pedestrian stands in front of a car, and both midpoints fall into the same cell? Give every cell several forms, each for a different **shape**: anchor 1 tall and narrow, anchor 2 wide and low. The target becomes $3\times3\times2\times8$.

> The object goes to the pair (cell with its midpoint, anchor with the highest IoU *in shape*).

For the shape comparison put both boxes at the same centre, so that only height and width count.

- **What does it not solve?** Three objects in one cell with two anchors; or two objects of the same shape in one cell. With a $19\times19$ grid both are rare. A default rule decides the tie.
- **Where do the anchors come from?** By hand, five to ten shapes, or better: $k$-means (P5.1) on the heights and widths in the training set, with the distance $1-\mathrm{IoU}$. (With the Euclidean distance, large boxes would dominate.)
- **The second benefit** may be the larger one: outputs can *specialize*. Some become experts for pedestrians, others for cars.

YOLO v2, the network of Ng's lab, therefore does not predict sizes directly. It predicts *corrections to anchors*, and squeezes the midpoint into its cell. With raw outputs $t_x,t_y,t_w,t_h,t_o$, cell $(c_x,c_y)$ and anchor $(p_w,p_h)$:

$$
b_x=\sigma(t_x)+c_x,\qquad b_y=\sigma(t_y)+c_y,\qquad b_w=p_we^{t_w},\qquad b_h=p_he^{t_h},\qquad p_c=\sigma(t_o).
$$

The input of $608\times608$ is reduced by 32 to $19\times19$. With 5 anchors and 80 classes, the output is $19\times19\times5\times85$, or $19\times19\times425$.

**The score** of a box for class $i$ is $p_c\cdot c_i$: the probability that there is an object, times the probability of the class given an object. Example: $p_c=0.60$, $c_3=0.73$ gives $0.44$, below 0.6: discarded.

**The loss** is the piecewise idea again, summed over cells and anchors, with weights. Almost all of the 1805 boxes are empty. Unweighted, the sum of their small errors would drown the few real objects. YOLO v2 weights the confidence of true objects with 5 and the other terms with 1. It also *forgives* a box that was not responsible but overlaps a true object with an IoU above 0.6.

> [!COURSERA]
> Slides and lab disagree in one detail. The slides run NMS **separately for each class**. The lab calls `tf.image.non_max_suppression` once on all boxes, regardless of class. The difference shows when a pedestrian stands in front of a car with an IoU of 0.6: the class-blind version deletes one of the two. Per class is right. (A cheap trick: shift the boxes of class $i$ by $i\times$ a very large number; then one call is enough.)

#### Region proposals: the other family

YOLO asks every cell. The other school first asks *where it is worth looking*.

| Network | Proposals | Classification | Bottleneck |
|---|---|---|---|
| **R-CNN** (2013) | classical segmentation: about 2000 regions | one ConvNet pass **per region**; class and corrected box | 2000 passes: most of a minute per picture |
| **Fast R-CNN** (2015) | the same | the convolutions run **once**; each region is cut out of the *feature map* (RoI pooling) | the proposals themselves |
| **Faster R-CNN** (2015) | a small ConvNet on the same feature map, with anchors (*region proposal network*) | the same | still two stages; a fifth of a second |

The step from R-CNN to Fast R-CNN is the sliding-window trick once more: *share the convolutions*. Two-stage detectors were for years the more precise ones, one-stage detectors like YOLO the faster ones.

#### How detectors are judged

A detection is a true positive if the class is right and the IoU with a *not yet used* true box is at least 0.5. Sort all detections by score, draw the precision–recall curve (P1.11), and take the area under it. This is the **average precision** (AP) of one class. The mean over classes is **mAP**. The COCO benchmark also averages over IoU thresholds from 0.5 to 0.95, which rewards precise boxes.

### Step 4 — Algorithmic recipe

**Training.** For each picture build the target tensor $S\times S\times A\times(5+C)$ with zeros; for each object fill the one slot (cell of the midpoint, best anchor). Pretrain the body on classification. Minimize the masked loss.

**Inference.** One pass → decode → score → threshold → NMS per class.

```python
# Block 6a — YOLO's bookkeeping: encode, decode, IoU, non-max suppression
import numpy as np

def iou(a, b):                                    # corners (x1, y1, x2, y2)
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
    return iw * ih / (area(a) + area(b) - iw * ih)
print("quiz: 2x2 and 2x3 boxes, overlap 1x1 ->", round(iou((0, 0, 2, 2), (1, 1, 3, 4)), 4))

ANCHORS = np.array([[1.6, 0.6], [0.7, 1.5]])      # (height, width) in cells: tall, wide
def encode(objects, S=3, C=3):                    # object: (x, y, h, w, class) in [0, 1]
    Y = np.zeros((S, S, len(ANCHORS), 5 + C))
    for x, y, h, w, c in objects:
        col, row = int(x * S), int(y * S);  hc, wc = h * S, w * S
        shape = [iou((0, 0, aw, ah), (0, 0, wc, hc)) for ah, aw in ANCHORS]
        k = int(np.argmax(shape))
        Y[row, col, k, :5] = 1, x * S - col, y * S - row, hc, wc
        Y[row, col, k, 5 + c] = 1
        print(f"  class {c}: cell (row {row}, col {col}), IoU with anchors "
              f"{np.round(shape, 2)} -> anchor {k}, vector {np.round(Y[row, col, k], 2)}")
    return Y

def decode(Y, thresh=0.6):
    out = [];  S = Y.shape[0]
    for row, col, k in np.ndindex(Y.shape[:3]):
        pc, bx, by, bh, bw, *cls = Y[row, col, k];  c = int(np.argmax(cls))
        if pc * cls[c] >= thresh:                 # score = p_c * class probability
            x, y, h, w = (col + bx) / S, (row + by) / S, bh / S, bw / S
            out.append((pc * cls[c], c, (x - w/2, y - h/2, x + w/2, y + h/2)))
    return out
print("two objects with their midpoints in one cell:")
Y = encode([(0.50, 0.80, 0.55, 0.18, 0), (0.52, 0.75, 0.22, 0.50, 1)])
print("target tensor", Y.shape, "| decoded:", [(c, np.round(b, 2).tolist())
                                               for _, c, b in decode(Y)])

def nms(boxes, scores, thresh=0.5):
    order, keep = list(np.argsort(-np.asarray(scores), kind="stable")), []
    while order:
        i = order.pop(0);  keep.append(int(i))
        order = [j for j in order if iou(boxes[i], boxes[j]) < thresh]
    return keep
boxes = [(100, 100, 210, 210), (105, 98, 215, 208), (250, 100, 360, 210),
         (245, 110, 350, 215), (100, 120, 205, 260), (300, 105, 410, 215)]
scores = [0.90, 0.75, 0.80, 0.70, 0.65, 0.62]
for i in (0, 2):
    print(f"IoU with box {i}:", [round(iou(boxes[i], b), 2) for b in boxes])
for t in (0.3, 0.5, 0.7): print(f"NMS at IoU {t}: keep {nms(boxes, scores, t)}")
```

```text
quiz: 2x2 and 2x3 boxes, overlap 1x1 -> 0.1111
two objects with their midpoints in one cell:
  class 0: cell (row 2, col 1), IoU with anchors [0.88 0.24] -> anchor 0, vector [1.   0.5  0.4  1.65 0.54 1.   0.   0.  ]
  class 1: cell (row 2, col 1), IoU with anchors [0.25 0.94] -> anchor 1, vector [1.   0.56 0.25 0.66 1.5  0.   1.   0.  ]
target tensor (3, 3, 2, 8) | decoded: [(0, [0.41, 0.53, 0.59, 1.08]), (1, [0.27, 0.64, 0.77, 0.86])]
IoU with box 0: [1.0, 0.88, 0.0, 0.0, 0.54, 0.0]
IoU with box 2: [0.0, 0.0, 1.0, 0.76, 0.0, 0.35]
NMS at IoU 0.3: keep [0, 2]
NMS at IoU 0.5: keep [0, 2, 5]
NMS at IoU 0.7: keep [0, 2, 4, 5]
```

The pedestrian (class 0) and the car (class 1) have their midpoints in the same cell. The anchors separate them, with shape IoUs of 0.88 and 0.94, and decoding returns both boxes. The six boxes of the hand calculation follow at the end, with three thresholds.

```python
# Block 6b — a sliding window is a convolution, exactly
import torch, torch.nn as nn
torch.manual_seed(0)
conv, act, pool = nn.Conv2d(3, 16, 5), nn.ReLU(), nn.MaxPool2d(2)
fc1, fc2, fc3 = nn.Linear(5*5*16, 400), nn.Linear(400, 400), nn.Linear(400, 4)
window_net = nn.Sequential(conv, act, pool, nn.Flatten(), fc1, act, fc2, act, fc3)

def as_conv(fc, f, c):                       # an FC layer is a convolution of full size
    k = nn.Conv2d(c, fc.out_features, f)
    with torch.no_grad():
        k.weight.copy_(fc.weight.reshape(fc.out_features, c, f, f));  k.bias.copy_(fc.bias)
    return k
full_net = nn.Sequential(conv, act, pool, as_conv(fc1, 5, 16), act,
                         as_conv(fc2, 1, 400), act, as_conv(fc3, 1, 400))

def mults(net, x):
    n = 0
    for layer in net:
        x = layer(x)
        if isinstance(layer, nn.Conv2d): n += x[0].numel() * layer.weight[0].numel()
        if isinstance(layer, nn.Linear): n += layer.weight.numel()
    return n
with torch.no_grad():
    for size in (14, 16, 28):
        x = torch.randn(1, 3, size, size);  y = full_net(x);  S = y.shape[-1]
        crops = torch.stack([torch.stack([window_net(x[:, :, 2*i:2*i+14, 2*j:2*j+14])[0]
                             for j in range(S)], 1) for i in range(S)], 1)[None]
        a = mults(window_net, x[:, :, :14, :14]) * S * S;  b = mults(full_net, x)
        print(f"{size}x{size} image -> {S}x{S} grid x 4 classes | same numbers: "
              f"{torch.allclose(y, crops, atol=1e-5)} | {a:,} -> {b:,} mults")
```

```text
14x14 image -> 1x1 grid x 4 classes | same numbers: True | 441,600 -> 441,600 mults
16x16 image -> 2x2 grid x 4 classes | same numbers: True | 1,766,400 -> 1,459,200 mults
28x28 image -> 8x8 grid x 4 classes | same numbers: True | 28,262,400 -> 21,273,600 mults
```

The numbers agree. Look at the costs, though. Only the convolutions are shared: 64 windows at 120 000 multiplications each, against 691 200 for the complete picture, a factor of eleven. The converted dense layers are still computed for each window, and in this small network they dominate. In a real network, where 99% of the work is in the convolutions, the sharing is worth almost everything.

### Step 5 — Cross-book synthesis

| Idea | In this module | Where it lives elsewhere |
|---|---|---|
| masked loss | "do not care" | missing data (P5.3); padding masks in Part 10 |
| dense layer = full-size convolution | OverFeat | Goodfellow §9.5, matrix view |
| mixed output units | $p_c$, box, class | Goodfellow §6.2: one likelihood for each kind of output (P7.3) |
| anchors by $k$-means | prior shapes | vector quantization (P5.1) |
| greedy suppression | NMS | greedy search; the decoder of Part 10 has the same weakness |

None of the books in our library treats detection; Goodfellow mentions structured outputs (§9.6), Nielsen the reading of house numbers in Street View. The source here is Ng's week 3.

### Step 6 — Pitfalls & checkpoints

- **x is the column.** `Y[row, col]` is `Y[int(y*S), int(x*S)]`. The most frequent bug of all.
- **NMS before the threshold** works but wastes time: 1805 boxes instead of a handful.
- **Boxes that leave the picture** must be clipped after decoding. (The first box of Block 6a ends at $y=1.08$.)
- **Resizing without scaling the boxes back** to the original picture.
- **Confusing the thresholds.** The score threshold decides *whether* something is there. The IoU threshold decides *whether two are one*.

> [!CHECKPOINT]
> (a) Two boxes: the upper left one is $2\times2$, the lower right one $2\times3$, the overlap $1\times1$. IoU? (b) A $19\times19$ grid, 20 classes, 5 anchors. Output volume? (c) You must find a soft-drink can on a conveyor belt; it is round, always the same size, at most one per picture. Which outputs? (d) Is it true that during training only one cell/anchor is responsible for an object?
>
> **Answers.** (a) $\frac1{4+6-1}=\frac19$. (b) $19\times19\times125$, since $5\cdot(5+20)=125$. (c) $p_c$, $b_x$, $b_y$: one logistic unit and two coordinates. The size is known, the class too. (d) Yes. The cell with the midpoint, and there the anchor with the best shape.

---


## P9.7 — Dense Prediction and Segmentation: the U-Net

### Step 1 — Intuition

A box around a tumour is not enough for a surgeon. The surgeon needs the *outline*. A car needs to know which part of the picture in front of it is road, pixel by pixel. **Semantic segmentation** gives every pixel a class. The output is as large as the input.

This brings us into conflict with everything that we built so far. Our networks trade *where* for *what* (P9.3): at the end $7\times7$ positions are left, each with 2048 channels of deep understanding. Now we need $224\times224$ positions again. Two questions arise. How do we make a volume *larger*? And where do we get back the lost precision?

> [!INTUITION]
> Two witnesses saw the same scene. The first stood on a hill. This witness understood everything: "a procession, first the band, then the horses", but could not make out any single face. The second stood in the crowd and can describe every button, but has no idea what was going on. A good report needs both. In the U-Net the witness on the hill is the deep layer, sent through the *decoder*. The witness in the crowd is the early layer, sent directly across by the **skip connection**.

### Step 2 — Visual mental model

```mermaid
flowchart TB
    X["<b>Input</b><br/>96 x 128 x 3"] --> E1["2 x CONV 32<br/>96 x 128 x 32"]
    E1 -->|"max pool"| E2["2 x CONV 64<br/>48 x 64 x 64"]
    E2 -->|"max pool"| E3["2 x CONV 128<br/>24 x 32 x 128"]
    E3 -->|"max pool"| E4["2 x CONV 256<br/>12 x 16 x 256"]
    E4 -->|"max pool"| B["<b>Bottom:</b> 2 x CONV 512<br/>6 x 8 x 512"]
    B -->|"transposed conv, s = 2"| D4["concat 256 + 256, 2 x CONV 256<br/>12 x 16 x 256"]
    D4 -->|"transposed conv"| D3["concat 128 + 128, 2 x CONV 128<br/>24 x 32 x 128"]
    D3 -->|"transposed conv"| D2["concat 64 + 64, 2 x CONV 64<br/>48 x 64 x 64"]
    D2 -->|"transposed conv"| D1["concat 32 + 32, 2 x CONV 32<br/>96 x 128 x 32"]
    D1 --> O["<b>1 x 1 CONV</b><br/>96 x 128 x classes"]
    E4 -.->|"skip"| D4
    E3 -.->|"skip"| D3
    E2 -.->|"skip"| D2
    E1 -.->|"skip"| D1

    classDef enc fill:#dbeafe,stroke:#1d4ed8,color:#0f172a
    classDef dec fill:#dcfce7,stroke:#15803d,color:#0f172a
    classDef bot fill:#ffedd5,stroke:#c2410c,color:#0f172a
    class X,E1,E2,E3,E4 enc
    class D1,D2,D3,D4,O dec
    class B bot
```

*Blue: the encoder, an ordinary ConvNet. Orange: the bottom, all of the "what", hardly any "where". Green: the decoder. Dotted: the skip connections, which copy the high-resolution volume and **concatenate** it. The shapes are those of Ng's lab.*

The transposed convolution, seen as stamping:

```text
   input 2x2           filter 3x3          stamp each input value at distance s = 2, add overlaps

    2  1               1 2 1               stamp of "2"      stamp of "1"
    3  2               2 0 1               2 4 2 . .         . . 1 2 1
                       0 2 1               4 0 2 . .    +    . . 2 0 1    +  "3"  +  "2"
                                           0 4 2 . .         . . 0 2 1
                                           . . . . .         . . . . .
                                           . . . . .         . . . . .
```

### Step 3 — Full development

#### Transposed convolution, by hand

The mechanics are those of the *backward* pass in P9.2: take one input value, multiply the **whole filter** by it, put the result on the output canvas, go on by $s$ positions *in the output*, and add where stamps overlap. All four stamps of the drawing give a $5\times5$ canvas:

$$
\begin{pmatrix}2&4&3&2&1\\4&\mathbf0&\mathbf4&\mathbf0&\mathbf1\\3&\mathbf{10}&\mathbf7&\mathbf6&\mathbf3\\6&\mathbf0&\mathbf7&\mathbf0&\mathbf2\\0&\mathbf6&\mathbf3&\mathbf4&\mathbf2\end{pmatrix}.
$$

Follow the 7 in the middle, where all four stamps meet:

$$
\underbrace{2\cdot1}_{\text{corner of the stamp "2"}}+\underbrace{1\cdot0}_{\text{"1"}}+\underbrace{3\cdot1}_{\text{"3"}}+\underbrace{2\cdot1}_{\text{"2"}}=7 .
$$

Then remove the padding. Ng's slide cuts off the top row and the left column and keeps the bold $4\times4$ block. By the formula of P9.2, $p=1$ alone would give $(2-1)\cdot2-2+3=3$; the $4\times4$ version needs one row and column of **output padding**. This is the usual choice, because it doubles the size exactly: $2\to4$.

> [!PITFALL]
> **Checkerboards.** With $f=3$, $s=2$ the stamps overlap *unevenly*. Block 7a counts how often each output pixel is written: $4,2,4,2$ in one row, $2,1,2,1$ in the next. If all inputs and all weights were equal, the output would show a chessboard. The network can learn to compensate, but often a faint pattern remains, especially in generated pictures (Part 11). Two cures: choose $f$ divisible by $s$ ($f=2$ or $4$ for $s=2$; then every pixel is written equally often), or enlarge the map by simple interpolation and put an ordinary convolution behind it.

#### The road down and the road up

A first idea for segmentation: keep the full resolution in all layers. It works, and it is far too expensive: 512 channels at $224\times224$, and a receptive field that grows only by 2 pixels per layer. The better idea is the **encoder–decoder**. Shrink as usual, understand, and enlarge again.

Without skips the result is a blurred blob in the right place. Look at the bottleneck to see why. The volume $6\times8\times512$ knows "around here is a car". The position of its *outline* within a cell of $16\times16$ pixels was discarded by four poolings. The decoder can only guess it.

#### The skip connection

At each level of the decoder, two volumes of equal height and width are put on top of each other:

- from **below**: low resolution, enlarged; rich in meaning; "this region is a cat";
- from the **left**: high resolution, from the encoder; poor in meaning; "exactly here runs an edge".

The two convolutions that follow learn to combine them: *the edge that belongs to the cat is the outline.*

This skip is a different animal from that of the ResNet. ResNet **adds**, over a short distance, to make optimization easier. U-Net **concatenates**, over a long distance, to carry *information* past the bottleneck. It costs channels: $256$ from below and $256$ from the left give $512$ at the input of the next convolution.

#### The network in numbers

In Ng's lab: input $96\times128\times3$, starting with 32 filters, doubled at each step to 512.

- First convolution: $(9\cdot3+1)\cdot32=896$ parameters. Second: $(9\cdot32+1)\cdot32=9248$.
- First transposed convolution, 512 → 256 channels, $3\times3$: $(9\cdot512+1)\cdot256=1\,179\,904$.
- The convolution after the concatenation has 512 input channels: again $(9\cdot512+1)\cdot256=1\,179\,904$.
- Last layer: $1\times1$ with 23 filters, one for each class: $(32+1)\cdot23=759$. It is a softmax regression at each pixel.

**The original** of Ronneberger, Fischer and Brox (2015) used no padding. A $572\times572$ input gave a $388\times388$ output, and the encoder volumes had to be cropped before concatenation. It was made for microscope pictures of cells, and it won its competition with only **30** training pictures. This is possible because each *pixel* is a training example, and because of strong elastic distortions as augmentation.

#### Loss and evaluation

The target is a map of class numbers. The loss is that of P7.3, averaged over all pixels:

$$
J=-\frac1{m\,n_Hn_W}\sum_{i=1}^m\sum_{h,w}\ln\hat y^{(i)}_{h,w,\,c^{(i)}_{hw}} .
$$

> [!PITFALL]
> **Pixel accuracy lies.** If 92% of the pixels are background, a network that answers "background" everywhere has 92% accuracy. (Compare P1.11.) Report the **IoU for each class** and their mean:
>
> $$\mathrm{IoU}_c=\frac{\#\{\hat y=c\ \text{and}\ y=c\}}{\#\{\hat y=c\ \text{or}\ y=c\}} .$$
>
> In medicine the **Dice** score is common, $D=\frac{2\lvert A\cap B\rvert}{\lvert A\rvert+\lvert B\rvert}=\frac{2\,\mathrm{IoU}}{1+\mathrm{IoU}}$. With rare classes, weight them in the cross-entropy, or add $1-D$, computed with probabilities, to the loss.

**A look back at the books.** Goodfellow §9.6 describes pixel labelling before the U-Net. Produce a rough label map, feed it back together with the picture, refine it, and repeat with the same weights: a *recurrent* convolutional network. Another way is to clean up the label map with a conditional random field (P6.6), which rewards neighbours for having equal labels. Both address the same defect as the skip connection: a coarse output that does not know the edges.

### Step 4 — Algorithmic recipe

1. **Encoder**, 4 times: [CONV 3×3 same, ReLU] twice; keep the volume as `skip`; max pool; double the filters.
2. **Bottom**: two convolutions, dropout.
3. **Decoder**, 4 times: transposed convolution ($s=2$), half the filters; `concat([up, skip])` along the channels; two convolutions.
4. $1\times1$ convolution with one filter per class. Softmax at every pixel. Label = argmax along the channels.
5. Augment picture and mask with **the same** geometric transformation; resize masks with *nearest neighbour*, never by averaging class numbers.
6. The input size should be divisible by $2^{\text{number of pools}}$, or concatenation will fail.

```python
# Block 7a — transposed convolution by hand, and where checkerboards come from
import numpy as np, torch, torch.nn.functional as F

def conv_transpose(x, w, s, p):
    n, f = x.shape[0], w.shape[0];  N = (n - 1) * s + f
    out = np.zeros((N, N))
    for i in range(n):
        for j in range(n):
            out[i*s:i*s+f, j*s:j*s+f] += x[i, j] * w       # stamp, and add where they meet
    return out[p:N-p, p:N-p]

x, w = np.array([[2., 1], [3, 2]]), np.array([[1., 2, 1], [2, 0, 1], [0, 2, 1]])
full = conv_transpose(x, w, 2, 0)
print("before cropping (5x5):\n", full.astype(int))
print("f=3, s=2, p=1 -> (n-1)s - 2p + f =", (2 - 1) * 2 - 2 + 3)
print("Ng's 4x4 (crop top and left only):\n", full[1:, 1:].astype(int))
T = lambda a: torch.tensor(a, dtype=torch.float64)[None, None]
ref = F.conv_transpose2d(T(x), T(w), stride=2, padding=1, output_padding=1)[0, 0].numpy()
print("equal to PyTorch with output_padding=1:", np.array_equal(ref, full[1:, 1:]))

n, f, s = 4, 3, 2                                    # the matrix behind the name
C = np.zeros((n, (n - 1) * s + f));  k = np.array([1., 2, 3])
for i in range(n): C[i, i*s:i*s+f] = k
print("strided conv matrix C is", C.shape, "| C^T maps 4 numbers to",
      (C.T @ np.ones(4)).size)
print("C^T C = identity?", np.allclose(C.T @ C, np.eye(9)), "-> not an inverse")

ones = np.ones((6, 6))                               # how often is each pixel written?
for f in (2, 3, 4):
    hits = conv_transpose(ones, np.ones((f, f)), 2, 0)[4:8, 4:8].astype(int)
    print(f"f={f}, s=2, writes per pixel, two rows:", hits[:2].tolist())
```

```text
before cropping (5x5):
 [[ 2  4  3  2  1]
 [ 4  0  4  0  1]
 [ 3 10  7  6  3]
 [ 6  0  7  0  2]
 [ 0  6  3  4  2]]
f=3, s=2, p=1 -> (n-1)s - 2p + f = 3
Ng's 4x4 (crop top and left only):
 [[ 0  4  0  1]
 [10  7  6  3]
 [ 0  7  0  2]
 [ 6  3  4  2]]
equal to PyTorch with output_padding=1: True
strided conv matrix C is (4, 9) | C^T maps 4 numbers to 9
C^T C = identity? False -> not an inverse
f=2, s=2, writes per pixel, two rows: [[1, 1, 1, 1], [1, 1, 1, 1]]
f=3, s=2, writes per pixel, two rows: [[4, 2, 4, 2], [2, 1, 2, 1]]
f=4, s=2, writes per pixel, two rows: [[4, 4, 4, 4], [4, 4, 4, 4]]
```

Now a small U-Net against the same network without skips. The scenes contain filled discs and thin square frames, one pixel wide, in noise.

```python
# Block 7b — a tiny U-Net, with and without its skip connections
import torch, torch.nn as nn
torch.set_num_threads(1)

def scenes(n, S=32, seed=0):           # discs (class 1), thin square frames (2)
    g = torch.Generator().manual_seed(seed);  yy, xx = torch.meshgrid(
        torch.arange(S), torch.arange(S), indexing="ij")
    X, Y = torch.zeros(n, 1, S, S), torch.zeros(n, S, S, dtype=torch.long)
    for i in range(n):
        for cls in (1, 2):
            cy, cx = torch.randint(5, S - 5, (2,), generator=g)
            r = torch.randint(3, 6, (1,), generator=g)
            far = torch.maximum((yy - cy).abs(), (xx - cx).abs())
            m = (yy-cy)**2 + (xx-cx)**2 <= r*r if cls == 1 else far == r
            Y[i][m] = cls
        X[i, 0] = (Y[i] > 0) * 1.0              # the picture shows only ink, not the class
    return X + 0.3 * torch.randn(X.shape, generator=g), Y

def double(a, b):
    return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                         nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU())

class UNet(nn.Module):
    def __init__(self, skip=True, c=8, classes=3):
        super().__init__();  self.skip = skip;  k = 2 if skip else 1
        self.d1, self.d2, self.d3 = double(1, c), double(c, 2*c), double(2*c, 4*c)
        self.mid, self.pool = double(4*c, 8*c), nn.MaxPool2d(2)
        up = lambda a, b: nn.ConvTranspose2d(a, b, 2, stride=2)
        self.u3, self.u2, self.u1 = up(8*c, 4*c), up(4*c, 2*c), up(2*c, c)
        self.e3, self.e2, self.e1 = double(k*4*c, 4*c), double(k*2*c, 2*c), double(k*c, c)
        self.out = nn.Conv2d(c, classes, 1)
    def forward(self, x, show=False):
        a1 = self.d1(x);  a2 = self.d2(self.pool(a1));  a3 = self.d3(self.pool(a2))
        z = self.mid(self.pool(a3))
        if show: print("encoder", [tuple(t.shape[1:]) for t in (a1, a2, a3, z)])
        join = lambda up, a: torch.cat([up, a], 1) if self.skip else up
        z = self.e3(join(self.u3(z), a3));  z = self.e2(join(self.u2(z), a2))
        z = self.e1(join(self.u1(z), a1))
        return self.out(z)

(X, Y), (Xv, Yv) = scenes(300), scenes(100, seed=1)
print("share of background pixels:", f"{(Yv == 0).float().mean():.1%}")
for skip in (True, False):
    torch.manual_seed(0);  net = UNet(skip)
    print("output", tuple(net(X[:2], show=skip).shape), "|",
          f"{sum(p.numel() for p in net.parameters()):,} parameters")
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    for ep in range(12):
        for i in torch.randperm(300).split(20):
            opt.zero_grad();  nn.functional.cross_entropy(net(X[i]), Y[i]).backward()
            opt.step()
    net.eval()
    with torch.no_grad(): P = net(Xv).argmax(1)
    ious = [((P == c) & (Yv == c)).sum() / ((P == c) | (Yv == c)).sum() for c in range(3)]
    print(f"  skips={skip!s:5}: pixel accuracy {(P == Yv).float().mean():.1%} | IoU of "
          f"background, disc, frame: {[round(v.item(), 2) for v in ious]}")
```

```text
share of background pixels: 92.1%
encoder [(8, 32, 32), (16, 16, 16), (32, 8, 8), (64, 4, 4)]
output (2, 3, 32, 32) | 121,403 parameters
  skips=True : pixel accuracy 99.5% | IoU of background, disc, frame: [1.0, 0.91, 0.88]
output (2, 3, 32, 32) | 109,307 parameters
  skips=False: pixel accuracy 95.6% | IoU of background, disc, frame: [0.96, 0.68, 0.0]
```

Pixel accuracy says $99.5\%$ against $95.6\%$: hardly a difference. The IoU tells the truth. Without skips the network finds the discs roughly, and it marks practically no pixel of a frame correctly: **IoU 0.00** after rounding. A line one pixel wide does not survive three poolings. With skips it is $0.88$, for 11% more parameters.

### Step 5 — Cross-book synthesis

| Idea | Goodfellow | Ng C4 W3 | Elsewhere in this guide |
|---|---|---|---|
| making volumes larger | transpose of the convolution matrix, §9.5 | stamping on a canvas | generators, decoders (Part 11) |
| output for each pixel | structured outputs, §9.6 | U-Net | CRF (P6.6) |
| bottleneck | autoencoder, Ch. 14 | encoder half | PCA (P5.5); autoencoders (Part 11) |
| skip | skip connections between layers, §6.4 | concatenate | ResNet (P9.4); attention (Part 10) |

The last entry is a preview. A sequence-to-sequence network also squeezes a sentence through a narrow bottleneck, and also suffers for it. *Attention* is the long skip connection of language.

### Step 6 — Pitfalls & checkpoints

- **`concat` along the wrong axis.** Channels are the last axis in TensorFlow and axis 1 in PyTorch.
- **Accuracy as the only metric.** See above.
- **Softmax and loss "from logits"** both applied: a double softmax, and training crawls.
- **Semantic is not instance.** Two overlapping cars become *one* region with the label "car". Counting them needs *instance segmentation*, for example a detector that predicts a mask inside each box.

> [!CHECKPOINT]
> (a) A transposed convolution with $f=2,s=2,p=0$ receives $16\times16\times512$ and has 256 filters. Output and parameters? (b) A picture of $100\times100$ enters a U-Net with 4 pools, same padding. What goes wrong? (c) Why does the last layer have no ReLU?
>
> **Answers.** (a) $32\times32\times256$; $(4\cdot512+1)\cdot256=524\,544$. (b) $100\to50\to25\to12\to6$; on the way up $6\to12\to24$, but the skip has 25. Pad to 112. (c) Its outputs are logits, which must be able to be negative.

---


## P9.8 — Face Recognition and Metric Learning

### Step 1 — Intuition

You enter an office building. The door shall open if you work there. Two different tasks hide in this sentence.

- **Verification** (1:1). "I am Kian." Input: a picture *and* a name. Question: is this the person claimed?
- **Recognition** (1:K). No name. Question: is this one of our $K$ people, and which one?

Recognition is much harder, for a purely arithmetical reason. Suppose a verification system errs in one of a thousand comparisons. A visitor who does not work here is compared with 100 stored faces. The probability that *none* of the 100 comparisons goes wrong is $0.999^{100}=0.905$. Almost every tenth stranger gets in. With 10 000 stored people nearly *every* stranger does.

Now the second difficulty. You have **one** picture of each employee, from the badge. And tomorrow a new colleague starts.

Your first reflex, after this Part, is a ConvNet with a softmax over $K$ employees. It fails twice. One picture per class is no training set. And for each new colleague you would have to add an output and train again.

> [!INTUITION]
> Do not learn *who* people are. Learn **how different two pictures are**. A border officer who has never met you can still decide whether you and the passport photo are the same person. The officer has not learned a list of names. The officer has learned a *distance*. With a good distance, one example per person is enough: compare with everybody, take the nearest. That is the nearest-neighbour method of P3.1, and we now learn the space in which it works.

### Step 2 — Visual mental model

```text
  SIAMESE NETWORK: two pictures, ONE set of weights

   picture i --> [ ConvNet, weights theta ] --> f(x_i)  128 numbers --+
                          || same theta                                +--> d = || f(x_i) - f(x_j) ||^2
   picture j --> [ ConvNet, weights theta ] --> f(x_j)  128 numbers --+       small: same person

  TRIPLET LOSS: what training does to the space

     before                                 after
          P (same person)                     P
         /                                    |  d(A,P)
        A ---- N (other person)               A - - - margin alpha - - -|- - - - N
                                                     d(A,P) + alpha <= d(A,N)
```

### Step 3 — Full development

#### The encoder

A ConvNet without its softmax maps a picture $\mathbf x$ to a vector $f(\mathbf x)\in\mathbb R^{128}$, its **encoding** or *embedding*. Define

$$
d(\mathbf x^{(i)},\mathbf x^{(j)})=\lVert f(\mathbf x^{(i)})-f(\mathbf x^{(j)})\rVert_2^2 .
$$

We want: small if $i$ and $j$ show the same person, large otherwise. This design is called a **siamese network**. "Two networks" is a figure of speech. There is one network with one set of weights, applied twice. The gradients of both passes add up: parameter sharing again.

Encodings are usually scaled to length 1. Then $d=2-2\cos\theta$ lies between 0 and 4, and the network can no longer satisfy every wish by simply making all vectors longer.

#### The triplet loss, derived

Take three pictures: an **anchor** $A$, a **positive** $P$ (same person), a **negative** $N$ (someone else). First attempt:

$$
\lVert f(A)-f(P)\rVert^2\;\le\;\lVert f(A)-f(N)\rVert^2 .
$$

There is a hole in it. The network $f\equiv\mathbf0$ satisfies it: $0\le0$. So does any constant function. The trivial solution must be shut out. Demand a **margin** $\alpha\gt0$:

$$
\lVert f(A)-f(P)\rVert^2+\alpha\;\le\;\lVert f(A)-f(N)\rVert^2 .
$$

Now the constant function fails, since $0+\alpha\le0$ is false. Turn the wish into a loss. If it is fulfilled, the loss is zero. If not, the loss is the size of the violation:

$$
\boxed{\;\mathcal L(A,P,N)=\max\Big(\lVert f(A)-f(P)\rVert^2-\lVert f(A)-f(N)\rVert^2+\alpha,\ 0\Big)\;},\qquad J=\sum_{i=1}^m\mathcal L\big(A^{(i)},P^{(i)},N^{(i)}\big).
$$

You know this shape: it is the **hinge** of the support vector machine (P3.4), with the same role for the margin. Being right is not enough; be right with room to spare.

> [!MATH]
> **The gradient.** Write $\mathbf a,\mathbf p,\mathbf n$ for the three encodings. If the hinge is active,
>
> $$\frac{\partial\mathcal L}{\partial\mathbf a}=2(\mathbf a-\mathbf p)-2(\mathbf a-\mathbf n)=2(\mathbf n-\mathbf p),\qquad\frac{\partial\mathcal L}{\partial\mathbf p}=-2(\mathbf a-\mathbf p),\qquad\frac{\partial\mathcal L}{\partial\mathbf n}=2(\mathbf a-\mathbf n).$$
>
> If not, all three are zero. A gradient *step* goes the opposite way: $\mathbf p$ moves toward $\mathbf a$, and $\mathbf n$ away from $\mathbf a$. The three gradients add up to zero: the loss depends on differences only.
>
> *Example.* $\mathbf a=(1,0)$, $\mathbf p=(0.6,0.8)$, $\mathbf n=(0,1)$. Then $d(A,P)=0.16+0.64=0.8$ and $d(A,N)=2$. With $\alpha=0.2$ the wish is fulfilled: loss 0, no learning. With $\alpha=2$ the loss is $0.8-2+2=0.8$, with gradients $(-1.2,0.4)$, $(-0.8,1.6)$, $(2,-2)$.

**What the margin does, and what it does not.** With $\alpha\gt0$ a collapsed network has the loss $\alpha$ and not $0$. Collapse is no longer a *minimum*. But put $\mathbf a=\mathbf p=\mathbf n$ into the gradient: all three formulas give **zero**. Collapse is still a *stationary point*, and a network can get stuck there. We shall watch this happen.

#### Which triplets?

You need several pictures of the same person for training, for example 10 000 pictures of 1000 people. (100 000 pictures of 100 000 people are useless here: no $(A,P)$ pairs. For *use*, afterwards, one picture per person is enough.)

How many triplets? Billions. Choose them at random, and soon nearly all satisfy the inequality. Their gradient is zero, and the network learns nothing while the computer works. **Hard triplets** are needed: $d(A,P)\approx d(A,N)$, people who look alike.

But not the *very* hardest, at least not at the beginning. The hardest negative for each anchor is often a mislabelled or unlucky picture. The gradient then says to everybody "away from everybody", and the easiest way to obey is to pull everything into one point. The FaceNet authors met this collapse and recommend **semi-hard** negatives: farther away than the positive, but still within the margin,

$$
d(A,P)\;\lt\;d(A,N)\;\lt\;d(A,P)+\alpha .
$$

In practice, take a mini-batch with several pictures for each of several people, compute all pairwise distances in one matrix product, and select triplets inside the batch.

#### Verification as binary classification

There is a second way to train the same siamese network. Feed the *difference* of two encodings into one logistic unit:

$$
\hat y=\sigma\Big(\sum_{k=1}^{128}w_k\,\big\lvert f(\mathbf x^{(i)})_k-f(\mathbf x^{(j)})_k\big\rvert+b\Big),\qquad y=1\text{ for the same person.}
$$

The weights learn which of the 128 numbers matter for identity. Training needs *pairs* instead of triplets, and the cross-entropy of Part 7. A variation replaces the absolute value by the $\chi^2$ similarity $\frac{(f_k^{(i)}-f_k^{(j)})^2}{f_k^{(i)}+f_k^{(j)}}$.

In both versions one trick saves half of the work in use: **precompute**. Store the encodings $f(\mathbf x)$ of the employees, not their photographs. At the door only the new picture runs through the network.

#### From a distance to a door

- **Verification:** open if $d(f(\mathbf x),f(\text{badge}))\lt\tau$. In Ng's lab $\tau=0.7$, applied to the *unsquared* norm.
- **Recognition:** find the nearest stored encoding. If its distance is below $\tau$, output the name; otherwise "not in the database". This last case must not be forgotten: the nearest neighbour of a stranger is always *somebody*.
- **The threshold** is a business decision (P1.10). False accepts let strangers in; false rejects lock out employees. Choose $\tau$ on a dev set of people who are *not* in the training set.
- **Liveness.** A photograph held in front of the camera has an excellent distance. Whether the face is alive is a separate, supervised problem.

> [!TEACHER NOTE]
> A word about responsibility, for this module more than for others. A face cannot be changed like a password. Error rates measured on one population can be several times higher on another that was rare in the training set. And recognition at a distance happens without consent. Ask for the error rates per group, not only for the mean, and ask first whether the system should exist.

### Step 4 — Algorithmic recipe

1. Training set: many people, several pictures each. The *number of people* matters more than the number of pictures.
2. Body: a pretrained ConvNet. Head: dense 128, scaled to length 1.
3. Batch: about 20 people with 4 pictures each; all distances; semi-hard negatives; triplet loss with $\alpha\approx0.2$.
4. Watch the spread of the encodings, and the fraction of active triplets. If the loss stays at exactly $\alpha$, the network has collapsed.
5. Choose $\tau$ on new people. Store one or several encodings for each person; average them, or use the nearest.
6. New employee: compute one encoding, store it. **No training.**

```python
# Block 8a — the triplet loss: values, gradient, collapse, and hard negatives
import numpy as np
rng = np.random.default_rng(0)

def triplet(A, P, N, alpha=0.2):                    # rows are examples
    dp, dn = ((A - P)**2).sum(1), ((A - N)**2).sum(1)
    on = (dp - dn + alpha > 0)[:, None]             # is the hinge active?
    gA, gP, gN = 2*on*((A - P) - (A - N)), -2*on*(A - P), 2*on*(A - N)
    return float(np.maximum(dp - dn + alpha, 0).sum()), gA, gP, gN

r = lambda *v: np.array([v], float)
print("A=P=(1,1), N=(0,0):", [triplet(r(1,1), r(1,1), r(0,0), a)[0] for a in (0.2, 3)])
A, P, N = r(1, 0), r(.6, .8), r(0, 1)
L, gA, gP, gN = triplet(A, P, N, alpha=2)
print("A=(1,0) P=(.6,.8) N=(0,1), alpha=2: loss", round(L, 3),
      "| gradients", gA.round(2)[0], gP.round(2)[0], gN.round(2)[0])
T = [rng.normal(size=(5, 4)) for _ in range(3)];  g = triplet(*T)[1:]
def numeric(k):
    G = np.zeros((5, 4))
    for i in np.ndindex(5, 4):
        U = [t.copy() for t in T];  U[k][i] += 1e-6;  hi = triplet(*U)[0]
        U[k][i] -= 2e-6;  G[i] = (hi - triplet(*U)[0]) / 2e-6
    return G
print("gradient check:", all(np.allclose(numeric(k), g[k], atol=1e-6) for k in range(3)))

zero = np.zeros((1, 4));  same = np.ones((1, 4)) / 2
for a in (0.0, 0.2):
    print(f"alpha={a}: loss of f=0: {triplet(zero, zero, zero, a)[0]}, "
          f"loss of f=const: {triplet(same, same, same, a)[0]}")

unit = lambda V: V / np.linalg.norm(V, axis=1, keepdims=True)
centers = unit(rng.normal(size=(100, 16)));  who = np.repeat(np.arange(100), 5)
E = unit(centers[who] + 0.17 * rng.normal(size=(500, 16)))     # a half-trained encoder
D = ((E[:, None] - E[None])**2).sum(2);  eq = who[:, None] == who
pairs = np.argwhere(eq & ~np.eye(500, dtype=bool));  Dn = np.where(eq, np.inf, D)
rand = np.array([rng.choice(np.flatnonzero(~eq[a])) for a, _ in pairs])
hard = Dn[pairs[:, 0]].argmin(1);  dap = D[pairs[:, 0], pairs[:, 1]]
for name, n in (("random", rand), ("hardest", hard)):
    h = dap - D[pairs[:, 0], n] + 0.2
    print(f"{name:7s} negatives: {np.mean(h > 0):.1%} of {len(pairs)} triplets are active")

err = 0.001                                                    # verification -> recognition
print("P(no false match), 0.1% error per pair:",
      {K: round((1 - err)**K, 5) for K in (1, 100, 1000, 10000)})
```

```text
A=P=(1,1), N=(0,0): [0.0, 1.0]
A=(1,0) P=(.6,.8) N=(0,1), alpha=2: loss 0.8 | gradients [-1.2  0.4] [-0.8  1.6] [ 2. -2.]
gradient check: True
alpha=0.0: loss of f=0: 0.0, loss of f=const: 0.0
alpha=0.2: loss of f=0: 0.2, loss of f=const: 0.2
random  negatives: 0.9% of 2000 triplets are active
hardest negatives: 70.4% of 2000 triplets are active
P(no false match), 0.1% error per pair: {1: 0.999, 100: 0.90479, 1000: 0.3677, 10000: 5e-05}
```

The first two lines reproduce Ng's test case and the hand calculation. Of 2000 random triplets less than one in a hundred teaches anything. Of the hardest ones, seventy in a hundred do.

The next block builds toy "faces": every person is a smooth random pattern; every photograph shifts it, lights it from a random side, and adds noise. We train on 300 people and test on 100 *others*.

```python
# Block 8b — metric learning on toy "faces": recognize people never seen in training
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(1);  torch.manual_seed(0)
S = 16;  yy, xx = torch.meshgrid(*[torch.linspace(-1, 1, S)] * 2, indexing="ij")

def photos(ids, k, seed):          # identity = smooth random pattern; photo = nuisances
    g = torch.Generator().manual_seed(seed)
    face = F.interpolate(torch.randn(ids, 1, 5, 5, generator=g), (S + 4, S + 4),
                         mode="bicubic", align_corners=True)
    out = torch.zeros(ids, k, 1, S, S)
    for i in range(ids):
        for j in range(k):
            r, c = torch.randint(0, 5, (2,), generator=g)          # head moves
            a, b, gain = torch.randn(3, generator=g)               # light from one side
            out[i, j, 0] = face[i, 0, r:r+S, c:c+S] * (1 + 0.3 * gain)
            out[i, j, 0] += a*yy + b*xx
    return out + 0.2 * torch.randn(out.shape, generator=g)
train, test = photos(300, 8, 1), photos(100, 5, 2)                 # different people

enc = nn.Sequential(nn.Conv2d(1, 24, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
      nn.Conv2d(24, 48, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
      nn.Linear(768, 32))
f = lambda x: F.normalize(enc(x), dim=1)                           # length 1

def one_shot(embed):                         # database: photo 0 of each of 100 people
    with torch.no_grad(): E = embed(test.flatten(0, 1)).reshape(100, 5, -1)
    d = torch.cdist(E[:, 1:].flatten(0, 1), E[:, 0])
    return (d.argmin(1) == torch.arange(100).repeat_interleave(4)).float().mean().item()
print("1:100 recognition, one stored photo: raw pixels",
      f"{one_shot(lambda x: x.flatten(1)):.1%}, untrained net {one_shot(f):.1%}")

first = {k: v.clone() for k, v in enc.state_dict().items()}
for mining in ("hardest", "semi-hard"):
    enc.load_state_dict(first);  torch.manual_seed(1)
    opt = torch.optim.Adam(enc.parameters(), 1e-3)
    for step in range(500):
        who = torch.randperm(300)[:20];  l = who.repeat_interleave(4)
        pick = torch.stack([torch.randperm(8)[:4] for _ in who])
        e = f(train[who[:, None], pick].flatten(0, 1))
        D = ((e[:, None] - e[None])**2).sum(2);  eq = l[:, None] == l
        a, p = torch.nonzero(eq & ~torch.eye(80, dtype=bool)).T    # all (A, P) pairs
        dn = D[a].masked_fill(eq[a], 9)
        if mining == "semi-hard":                                  # farther than P, if any
            dn = dn.masked_fill(dn <= D[a, p][:, None], 8)
        near = dn.min(1).values;  ok = near < 8
        loss = F.relu(D[a, p] - near + 0.2)[ok].mean()
        opt.zero_grad();  loss.backward();  opt.step()
    print(f"{mining:9s} negatives: last loss {loss.item():.3f}, spread of the encodings "
          f"{e.std(0).norm().item():.3f}, recognition {one_shot(f):.1%}")

with torch.no_grad(): E = f(test.flatten(0, 1))                    # verification 1:1
D = ((E[:, None] - E[None])**2).sum(2).numpy();  p = np.repeat(np.arange(100), 5)
i, j = np.triu_indices(500, 1);  d, same = D[i, j], p[i] == p[j]
for tau in (0.3, 0.5, 0.7, 0.9):
    print(f"threshold {tau}: false accepts {np.mean(d[~same] < tau):6.2%}, "
          f"false rejects {np.mean(d[same] >= tau):6.1%}")
```

```text
1:100 recognition, one stored photo: raw pixels 10.5%, untrained net 12.0%
hardest   negatives: last loss 0.200, spread of the encodings 0.019, recognition 25.5%
semi-hard negatives: last loss 0.033, spread of the encodings 0.969, recognition 59.8%
threshold 0.3: false accepts  0.01%, false rejects  83.1%
threshold 0.5: false accepts  0.13%, false rejects  63.2%
threshold 0.7: false accepts  0.87%, false rejects  41.7%
threshold 0.9: false accepts  3.26%, false rejects  26.6%
```

Chance would be 1%. Raw pixels reach about 10%, because the light changes the pixels more than the person does. With the **hardest** negatives, the loss sits at $0.200$. That is exactly $\alpha$. The spread of the encodings is almost zero: *collapse*, as the gradient formula threatened. With **semi-hard** negatives the same network, with the same initial weights, separates people it has never seen and recognizes 60% of them from one stored photograph.

The thresholds (on *squared* distances here) show the price of a decision. At $\tau=0.3$ hardly any stranger gets in, and 83% of the honest attempts fail. No $\tau$ makes both numbers small. Only a better $f$ does. (FaceNet, with some 200 million pictures, reached 99.63% on the standard test *Labeled Faces in the Wild*.)

### Step 5 — Cross-book synthesis

| Here | Relative | Where |
|---|---|---|
| nearest encoding | $k$-nearest neighbours | P3.1 |
| learned distance | Mahalanobis distance; Fisher's discriminant | P2.4, P2.5 |
| margin | support vector machine | P3.4 |
| shared weights in two branches | parameter sharing | P9.1 |
| one-shot learning | transfer in the extreme | P8.9; Goodfellow §15.2 |
| pull together, push apart | word embeddings with negative sampling; contrastive learning | Parts 10, 11 |

### Step 6 — Pitfalls & checkpoints

- **Evaluating on people from the training set.** This measures memory. Split by person.
- **Squared or not?** $\tau=0.7$ on the norm is $\tau^2=0.49$ on the squared norm. Mixing them up changes the door policy.
- **All triplets easy**: the loss is zero and accuracy stagnates. Mine harder ones, or increase $\alpha$.
- **All triplets hopeless**: the loss is stuck at $\alpha$. See above.

> [!CHECKPOINT]
> (a) Why does the triplet loss contain a $\max$? What would the network do without it? (b) A company has 10 000 employees and a false accept rate of $10^{-5}$ per comparison. How likely is a stranger to be admitted by 1:K recognition? (c) Which of these two sets is suitable for triplet training: 50 000 pictures of 5000 people, or 50 000 pictures of 50 000 people?
>
> **Answers.** (a) Without it, easy triplets give negative losses of unlimited size, and the network improves them for ever instead of repairing the violated ones. (b) $1-(1-10^{-5})^{10\,000}\approx1-e^{-0.1}=9.5\%$. (c) The first.

---


## P9.9 — What ConvNets Learn, Neuroscience, and Style Transfer

### Step 1 — Intuition

In 1959 David Hubel and Torsten Wiesel put a thin electrode into the visual cortex of a cat and showed the animal spots of light on a screen. For hours the cell remained almost silent. Then they pushed a glass slide into the projector, and the cell fired like a machine gun. It did not respond to the spot on the slide. It responded to the **edge of the glass**, a faint line that moved across the screen in one particular direction.

Fifty years later people trained networks to tell a thousand kinds of things apart. Nobody told these networks anything about edges. And when one looks at the filters of their first layer, one finds: edges, in all directions.

This module looks inside, with three questions. What do the layers see? How much of this is in our own heads? And can we use what a network has learned about pictures to *make* one?

> [!INTUITION]
> Suppose you write a letter and I ask you two things about it: *what does it say?* and *in whose hand is it written?* The content is a matter of what stands where. The handwriting is a matter of which strokes tend to occur together, wherever they are. A trained ConvNet offers both readings of a picture. The activations at their positions are the content. The *co-occurrence* of activations, with the positions forgotten, is the style.

### Step 2 — Visual mental model

```text
  THE EYE AND THE NETWORK

  retina --> LGN --> V1 ------------> V2 --> V4 ------------> IT -------> medial temporal lobe
                     simple cells            corners,         objects,    "grandmother cells"
                     (linear + threshold)    parts            faces
                     complex cells
                     (tolerant to shifts)
     ~               ~                       ~                ~
  pixels         conv + ReLU, pooling     middle layers    last conv layer    softmax units

  NEURAL STYLE TRANSFER: the network is frozen, the PICTURE is trained

   content image C --> [ VGG ] --> a(C) at one middle layer ---------+
                                                                     +--> J = alpha J_content
   generated G ------> [ VGG ] --> a(G) at all chosen layers --------+       + beta J_style
       ^                                                             +          |
       |  G := G - lr * dJ/dG                                        |          |
       +------------- backprop through VGG down to the pixels <------|----------+
                                                                     |
   style image S ----> [ VGG ] --> Gram matrices at several layers --+
```

### Step 3 — Full development

#### Looking into the layers

Zeiler and Fergus asked a simple question for each unit. *Which nine patches from all training pictures excite you most?* Then they looked at the patches, and at a projection back to the pixels (a transposed network, P9.2) which shows what in the patch mattered.

| Layer | What excites its units |
|---|---|
| 1 | edges at certain angles, colour contrasts |
| 2 | corners, circles, parallel lines, simple textures |
| 3 | meshes, honeycombs, text, tyres, upper bodies |
| 4 | dog faces, legs of birds, water |
| 5 | whole objects in varying poses: dogs, keyboards, clocks, flowers |

Two things grow at the same time: the *complexity* of the feature and the *size of the patch*, because the receptive field grows. This is the promise of Part 7 made visible: a hierarchy of representations, each made from the one before. It also explains why transfer learning works (P9.5). Layers 1 to 3 would be useful for nearly any photograph.

There are two other ways to ask. *Which pixels matter for this decision?* Compute $\partial(\text{score})/\partial(\text{pixels})$ by backpropagation, and draw its magnitude. *Which picture would excite you most of all?* Start with noise and do gradient **ascent** on the pixels. Keep this last idea in mind: weights fixed, pixels trained. Style transfer will do just that. So did the adversarial examples of P8.3.

#### The visual cortex

Goodfellow §9.10 calls convolutional networks perhaps the greatest success story of biologically inspired AI. The primary visual cortex, **V1**, has three properties which the convolutional layer copies.

1. **It is a map.** Neighbouring places in the retina are handled by neighbouring places in V1. Hence our two-dimensional feature maps.
2. It contains **simple cells**. Each responds roughly linearly to the picture in a small, localized receptive field. Hence the detector units.
3. It contains **complex cells**. They respond to the same features but do not mind small shifts, and some do not mind changes of lighting. Hence pooling, also across channels.

This pattern, detection followed by pooling, seems to repeat along the way to the inferotemporal cortex (**IT**). Still deeper, in the medial temporal lobe, researchers found cells that respond to a *concept*: one patient's cell fired for photographs of the actress Halle Berry, for a drawing of her, and for her written name. No ConvNet unit does that. The closest relative of our last convolutional layer is IT. For the first 100 milliseconds after a glimpse, when information flows only forward, ConvNets predict the firing rates of IT quite well.

**The differences** are as instructive as the similarities.

- The eye sees only a tiny spot in high resolution, the *fovea*, about as large as your thumbnail at arm's length. The rest is a reconstruction by the brain, which moves the eye in jumps, the *saccades*. ConvNets receive the whole picture sharply.
- Vision works together with hearing, mood and thought. It understands scenes and three-dimensional relations, not only names of objects.
- Even V1 receives strong **feedback** from higher areas. Our networks are feedforward.
- A single simple cell in reality uses *several* filters and something like a quadratic function. Perhaps the division into "simple" and "complex" cells is not one of kind but of degree.
- And biology tells us almost nothing about **training**. Fukushima's Neocognitron (1980) had nearly the architecture of today and lacked backpropagation. LeCun and colleagues added it in 1989. (Lang and Hinton had trained a one-dimensional convolutional network for sound, the *time-delay neural network*, in 1988.)

#### Gabor functions, and how to build a complex cell

What does the weight pattern of a simple cell look like? One finds it by *reverse correlation*: show white noise, record the response, fit a linear model. The answer for most cells is a **Gabor function**, a wave under a bell curve:

$$
w(x,y)=\alpha\,\exp\!\big(-\beta_xx'^2-\beta_yy'^2\big)\cos(fx'+\phi),
$$

$$
x'=(x-x_0)\cos\tau+(y-y_0)\sin\tau,\qquad y'=-(x-x_0)\sin\tau+(y-y_0)\cos\tau .
$$

$(x_0,y_0)$ is the place, $\tau$ the orientation, $\beta_x,\beta_y$ the size of the receptive field, $f$ the frequency and $\phi$ the phase. The cell fires if the picture contains a wave of the right frequency, in the right direction, at the right place, *with the right phase*.

A **complex cell** removes the last condition. Take two simple cells that differ only in the phase, by a quarter of a period. This is a *quadrature pair*. Combine them with the $L^2$ norm:

$$
c(I)=\sqrt{s_0(I)^2+s_1(I)^2}.
$$

> [!MATH]
> **Why this is invariant.** Let the picture be stripes that fit the cell, shifted by the phase $\psi$: $I=\cos(fx'+\psi)$. For a bell curve that is wide compared with the wavelength,
>
> $$s_0=\sum_{x,y}e^{-\beta r^2}\cos(fx')\cos(fx'+\psi)\approx A\cos\psi,\qquad s_1=\sum_{x,y}e^{-\beta r^2}\cos\!\big(fx'+\tfrac\pi2\big)\cos(fx'+\psi)\approx A\sin\psi,$$
>
> using $\cos u\cos v=\frac12[\cos(u-v)+\cos(u+v)]$, where the fast term sums to almost zero. Hence
>
> $$c=\sqrt{A^2\cos^2\psi+A^2\sin^2\psi}=A\qquad\text{for every }\psi .$$
>
> Moving the stripes a little, or exchanging black and white ($\psi\to\psi+\pi$), does not change the output. It is a second kind of pooling: $L^2$ pooling over two channels.

Gabor-like filters appear again and again, whoever is asked: in V1, in the first layer of supervised networks, in sparse coding and in ICA on patches of natural pictures (P5.7). So finding them is *no proof* that a network works like a brain. It is a statement about the statistics of pictures. Conversely, if a network trained on natural pictures shows **no** edge detectors in its first layer, something is wrong.

#### Neural style transfer: the set-up

Gatys, Ecker and Bethge (2015) asked for a picture $G$ with the *content* of a photograph $C$ and the *style* of a painting $S$. Nobody can write down a data set for this. But one can write a cost, and then use gradient descent **on the pixels of $G$**:

$$
\boxed{\;J(G)=\alpha\,J_{\text{content}}(C,G)+\beta\,J_{\text{style}}(S,G)\;},\qquad G\leftarrow G-\eta\,\frac{\partial J}{\partial G}.
$$

The network, a pretrained VGG, only measures. Its weights never change.

#### The content cost

Two pictures have the same content if they excite a certain hidden layer $l$ in the same way, *at the same places*:

$$
J_{\text{content}}(C,G)=\tfrac12\big\lVert\mathbf a^{[l](C)}-\mathbf a^{[l](G)}\big\rVert^2 .
$$

Which layer? If $l$ is very early, the pixels themselves are nearly prescribed, and there is no room for a style. If $l$ is very deep, "a dog somewhere" suffices. Take a layer in the middle. (The factor in front varies: $\frac12$ on the slides, $\frac1{4n_Hn_Wn_C}$ in the lab. It only rescales $\alpha$.) The gradient with respect to the activations is $\mathbf a^{(G)}-\mathbf a^{(C)}$, times the constant. From there on, ordinary backpropagation runs down to the pixels.

#### The style cost

What is a style? Ng's explanation is hard to improve. Take two channels of layer $l$. One responds to vertical stripes, the other to orange. In one painting, wherever there are stripes there is orange: the channels are **correlated**. In another painting they are not. The set of all such correlations describes the texture.

Write the activations as a matrix $\mathbf A\in\mathbb R^{n_C\times n_Hn_W}$: one row for each channel, one column for each position. The **Gram matrix** (or style matrix) is

$$
\mathbf G=\mathbf A\mathbf A^\top\in\mathbb R^{n_C\times n_C},\qquad G_{kk'}=\sum_{i=1}^{n_H}\sum_{j=1}^{n_W}a_{ijk}\,a_{ijk'} .
$$

The diagonal entry $G_{kk}$ says how active channel $k$ is. The entry $G_{kk'}$ says how much $k$ and $k'$ occur *together*. (It is the second moment without subtraction of the mean, so strictly speaking not a correlation.) The positions are summed away, and this is the whole point. *Permute all positions, and $\mathbf G$ is the same.* The style does not know where.

$$
J^{[l]}_{\text{style}}(S,G)=\frac1{\big(2\,n_Hn_Wn_C\big)^2}\big\lVert\mathbf G^{[l](S)}-\mathbf G^{[l](G)}\big\rVert_F^2,\qquad J_{\text{style}}=\sum_l\lambda^{[l]}J^{[l]}_{\text{style}} .
$$

Several layers are used at once: early ones for brush strokes and colour, later ones for larger patterns.

> [!MATH]
> **The gradient of the style cost.** Let $\mathbf S$ be the fixed Gram matrix of the style picture, $\mathbf G=\mathbf A\mathbf A^\top$, and $M=n_Hn_Wn_C$. Then $J=\frac1{4M^2}\lVert\mathbf G-\mathbf S\rVert_F^2$ and
>
> $$dJ=\frac1{2M^2}\operatorname{tr}\big[(\mathbf G-\mathbf S)^\top d\mathbf G\big],\qquad d\mathbf G=d\mathbf A\,\mathbf A^\top+\mathbf A\,d\mathbf A^\top .$$
>
> Since $\mathbf G-\mathbf S$ is symmetric, both terms contribute equally: $dJ=\frac1{M^2}\operatorname{tr}\big[\mathbf A^\top(\mathbf G-\mathbf S)\,d\mathbf A\big]$. Therefore
>
> $$\boxed{\;\frac{\partial J^{[l]}_{\text{style}}}{\partial\mathbf A}=\frac{(\mathbf G-\mathbf S)\,\mathbf A}{(n_Hn_Wn_C)^2}\;}$$
>
> *Example with two channels and two positions.* $\mathbf A=\begin{pmatrix}1&2\\0&1\end{pmatrix}$ gives $\mathbf G=\begin{pmatrix}5&2\\2&1\end{pmatrix}$. Exchange the two columns: same $\mathbf G$. Let $\mathbf S=\begin{pmatrix}2&2\\2&2\end{pmatrix}$. Then $\mathbf G-\mathbf S=\begin{pmatrix}3&0\\0&-1\end{pmatrix}$, $J=\frac{10}{4\cdot16}=0.156$, and the gradient is $\frac1{16}\begin{pmatrix}3&6\\0&-1\end{pmatrix}$. Channel 1 is too loud and will be turned down. Channel 2 is too quiet.

### Step 4 — Algorithmic recipe

1. Load a pretrained VGG-19; freeze it. (Average pooling instead of max pooling gives slightly smoother pictures.)
2. Compute $\mathbf a^{(C)}$ at one middle layer, and $\mathbf G^{(S)}$ at five layers. Once.
3. Initialize $G$ = content picture + noise. This converges much faster than noise alone.
4. Repeat: forward $G$; compute $J=\alpha J_{\text{content}}+\beta J_{\text{style}}$; backpropagate **to the pixels**; Adam step on $G$; clip to $[0,1]$.
5. Only the ratio $\alpha/\beta$ matters. Lab values: $\alpha=10$, $\beta=40$, learning rate $0.03$; layer weights $1.0,\,0.8,\,0.7,\,0.2,\,0.1$ from early to late.

```python
# Block 9a — Gabor cells: simple, complex, and what a network learns by itself
import numpy as np
S = 41;  r = np.arange(S) - S // 2;  yy, xx = np.meshgrid(r, r, indexing="ij")

def gabor(tau, phi, f=0.8, beta=0.02):                 # Goodfellow (9.16), alpha = 1
    u = xx * np.cos(tau) + yy * np.sin(tau);  v = -xx * np.sin(tau) + yy * np.cos(tau)
    return np.exp(-beta * u**2 - beta * v**2) * np.cos(f * u + phi)
def grating(tau, phase, f=0.8):                        # a pattern of stripes
    return np.cos(f * (xx * np.cos(tau) + yy * np.sin(tau)) + phase)

s0, s1 = gabor(0, 0), gabor(0, np.pi / 2)              # a quadrature pair
simple   = lambda I: np.sum(s0 * I)
complex_ = lambda I: np.hypot(np.sum(s0 * I), np.sum(s1 * I))
top = complex_(grating(0, 0))
print("stripes move by  | simple cell | complex cell")
for ph in (0, np.pi / 4, np.pi / 2, np.pi):
    I = grating(0, ph);  print(f"{ph / (2*np.pi):.3f} of a period | {simple(I)/top:11.2f}"
                               f" | {complex_(I)/top:12.2f}")
print("orientation tuning of the complex cell:", {d: round(float(
      complex_(grating(np.radians(d), 0)) / top), 2) for d in (0, 5, 10, 20, 45, 90)})
print("contrast reversal: simple", round(float(simple(-grating(0, 0)) / top), 2),
      "| complex", round(float(complex_(-grating(0, 0)) / top), 2))
```

```text
stripes move by  | simple cell | complex cell
0.000 of a period |        1.00 |         1.00
0.125 of a period |        0.71 |         1.00
0.250 of a period |        0.00 |         1.00
0.500 of a period |       -1.00 |         1.00
orientation tuning of the complex cell: {0: 1.0, 5: 0.94, 10: 0.78, 20: 0.38, 45: 0.01, 90: 0.0}
contrast reversal: simple -1.0 | complex 1.0
```

As the stripes move by half a period, the simple cell goes from $1$ through $0$ to $-1$. The complex cell does not notice. It still insists on the right orientation: at $20^\circ$ only 38% remains, at $45^\circ$ almost nothing.

```python
# Block 9b — style transfer in miniature: optimize the pixels, not the weights
import torch, torch.nn as nn
torch.manual_seed(0);  torch.set_num_threads(1);  D = torch.float64

def gram(a):  A = a.flatten(1);  return A @ A.T            # a: (n_C, n_H, n_W)
def J_content(aC, aG): return ((aC - aG)**2).sum() / (4 * aC.numel())
def J_style(aS, aG):
    return ((gram(aS) - gram(aG))**2).sum() / (4 * aS.numel()**2)

a = torch.randn(8, 6, 5, dtype=D)
mixed = a.flatten(1)[:, torch.randperm(30)].reshape(8, 6, 5)
print("shuffle all positions: style cost is zero:", J_style(a, mixed).item() < 1e-20,
      f"| content cost {J_content(a, mixed):.3f}")
aG = torch.randn(8, 6, 5, dtype=D, requires_grad=True);  J_style(a, aG).backward()
A = aG.detach().flatten(1);  by_hand = (A @ A.T - gram(a)) @ A / A.numel()**2
print("gradient formula (G - S) A / (n_H n_W n_C)^2 correct:",
      torch.allclose(aG.grad.flatten(1), by_hand))

# A fixed network with random filters is enough to see the mechanism
net = nn.Sequential(nn.Conv2d(1, 32, 5, padding=2), nn.ReLU(), nn.AvgPool2d(2),
                    nn.Conv2d(32, 64, 3, padding=1), nn.ReLU())
net = net.double().requires_grad_(False)
def acts(img): a1 = net[:2](img);  return a1[0], net[2:](a1)[0]
yy, xx = torch.meshgrid(torch.arange(32.), torch.arange(32.), indexing="ij")
C = ((yy - 16)**2 + (xx - 16)**2 < 81).to(D)[None, None]                 # a disc
S = (0.5 + 0.5 * torch.sin(1.2 * (xx + yy))).to(D)[None, None]           # stripes
c2 = acts(C)[1];  s1, s2 = acts(S)
wave = lambda G, z: abs(((G[0, 0] - G.mean()) * torch.sin(1.2 * z)).sum().item())

print("alpha  beta |  content cost      |  style cost        | like disc | stripes  /   \\")
for alpha, beta in ((1, 0), (1, 100), (0, 100)):
    torch.manual_seed(1)
    G = (C + 0.3 * torch.rand_like(C)).clamp(0, 1).requires_grad_(True)
    opt = torch.optim.Adam([G], 0.03);  log = []
    for step in range(251):
        g1, g2 = acts(G)
        Jc, Js = J_content(c2, g2), (J_style(s1, g1) + J_style(s2, g2)) / 2
        opt.zero_grad();  (alpha * Jc + beta * Js).backward();  opt.step()
        with torch.no_grad(): G.clamp_(0, 1)
        if step in (0, 250): log += [(Jc.item(), Js.item())]
    G = G.detach();  corr = torch.corrcoef(torch.stack([G.flatten(), C.flatten()]))[0, 1]
    (c0, j0), (c1, j1) = log
    print(f"{alpha:5d} {beta:5d} | {c0:.1e} -> {c1:.1e} | {j0:.1e} -> {j1:.1e} | "
          f"{corr:9.2f} | {wave(G, xx + yy):10.0f} {wave(G, xx - yy):3.0f}")
```

```text
shuffle all positions: style cost is zero: True | content cost 0.546
gradient formula (G - S) A / (n_H n_W n_C)^2 correct: True
alpha  beta |  content cost      |  style cost        | like disc | stripes  /   \
    1     0 | 1.2e-04 -> 0.0e+00 | 3.0e-05 -> 5.2e-05 |      1.00 |          5   0
    1   100 | 1.2e-04 -> 7.2e-04 | 3.0e-05 -> 1.6e-06 |      0.49 |        120   3
    0   100 | 1.2e-04 -> 1.5e-03 | 3.0e-05 -> 1.5e-08 |      0.06 |        165   1
```

The first line proves the claim that the style is blind to position. Shuffle all positions, and the style cost is zero, while the content cost is large. In the table a disc is painted in the style of diagonal stripes. With the content cost alone, $G$ becomes the disc. With both, the stripes appear in the right direction ("/", not "\\") and the disc is still recognizable in the correlation of $0.49$. With style alone the disc is gone. And note that the filters of this network are **random**. For real paintings one needs trained ones, but the mechanism is in the Gram matrix.

### Step 5 — Cross-book synthesis

| Theme | Goodfellow §9.10–9.11 | Nielsen Ch. 6 | Ng C4 W4 |
|---|---|---|---|
| filters after training | Gabor-like, as in V1 | pictures of 20 learned $5\times5$ filters: "hard to interpret" | Zeiler and Fergus, layer by layer |
| biology | **the most complete account**: V1, simple, complex, IT, differences | a warning: do not take the metaphor too seriously | — |
| quadrature pair | with formulas | — | — |
| pixels as parameters | adversarial examples (§7.13) | — | **style transfer** |

### Step 6 — Pitfalls & checkpoints

- **Training the network by mistake.** In style transfer only $G$ belongs to the optimizer.
- **Reshape without transpose.** To get $\mathbf A$ with channels as rows from $(n_H,n_W,n_C)$, use `reshape(-1, n_C).T`. A direct `reshape(n_C, -1)` runs without an error and mixes channels with positions.
- **Reading too much into a feature picture.** The nine strongest patches show the tip of the distribution. A unit may respond to quite different things at medium strength.

> [!CHECKPOINT]
> (a) Why is the Gram matrix always symmetric and positive semi-definite? (b) What happens to the result if $\alpha$ and $\beta$ are both multiplied by 10? (c) In the deeper layers of a network, what grows: the patch of the image that a unit sees, or the number of positions?
>
> **Answers.** (a) $\mathbf G=\mathbf A\mathbf A^\top$, so $\mathbf v^\top\mathbf G\mathbf v=\lVert\mathbf A^\top\mathbf v\rVert^2\ge0$. It is the Gram matrix of Part 3 for the rows of $\mathbf A$. (b) The minimum is the same; with plain gradient descent the steps are ten times larger, with Adam almost nothing changes. (c) The patch. The positions become fewer.

---


## Putting It All Together

### The seven threads of Part 9

1. **Build in what you know.** Local filters and shared weights turn three billion parameters into a few hundred. The price is a belief. Where the belief is true, it is worth more than any amount of regularization; where it is false, it hurts (P9.1, Block 3b).
2. **Equivariance on the way, invariance at the end.** Convolution carries a shift through. Pooling forgets it, locally or completely (P9.1).
3. **Shared weight, summed gradient.** One sentence is the whole backward pass, for a filter, for a siamese pair, and in Part 10 for a recurrent network (P9.2).
4. **Where is traded for what.** Area falls, channels rise. Detection and segmentation bring the *where* back: with grids, and with long skip connections (P9.3, P9.6, P9.7).
5. **Make the default easy.** A residual block that knows nothing does nothing. This made depth usable (P9.4).
6. **Do not mix everything at once.** Bottlenecks and separable convolutions factorize an expensive operation into cheap ones (P9.4).
7. **A trained network is a measuring instrument.** Its features serve other tasks (P9.5), its distances recognize faces (P9.8), its correlations describe a painter (P9.9).

### One table to place every idea

| If the difficulty is… | then the tool is… | and its price is… |
|---|---|---|
| too many weights for a picture | convolution | blind to far relations in one layer |
| small shifts change the answer | pooling, random crops | position is lost; more epochs |
| receptive field too small | depth, stride, dilation | computation; resolution; gridding |
| deeper is worse, on the *training* set | residual blocks | none worth mentioning |
| $5\times5$ filters too expensive | $1\times1$ bottleneck | a compression |
| the telephone is too slow | depthwise separable convolution | about a point of accuracy |
| more computing power available | compound scaling | cost $\times2$ per step of $\phi$ |
| few labels | transfer, augmentation | the source must resemble the target |
| unknown number of objects | grid + anchors + NMS | thresholds to choose |
| one label per pixel | encoder–decoder with skips | memory |
| one example per class | metric learning | many *other* classes for training |
| no data set, but a measurable wish | optimize the input | one optimization per picture |

### Cross-Book Synthesis: who teaches what best

| Topic | Read first | Then | Why |
|---|---|---|---|
| Motivation | **Nielsen Ch. 6** | Goodfellow §9.2 | the question first, then the three ideas |
| Shapes and counting | **Ng C4 W1–W2** | — | practice until it is boring |
| Priors | **Goodfellow §9.4** | Bishop §5.5.6 | one page that changes how you see architectures |
| Backward pass | **Ng's lab** | Goodfellow §9.5 | loops first, then the transpose |
| What each trick is worth | **Nielsen Ch. 6** | — | one change at a time |
| Architectures after 2012 | **Ng C4 W2** | the original papers | the books are older |
| Detection, segmentation | **Ng C4 W3** | — | the only source in our library |
| Faces, style | **Ng C4 W4** | — | clear cost functions |
| Preprocessing | **Goodfellow §12.2** | — | contrast normalization, honestly |
| Neuroscience, history | **Goodfellow §9.10–9.11** | Bengio §4.5 | what was copied, and what was not |

### Rosetta vocabulary

| You read… | …it is the same as |
|---|---|
| convolution (in deep learning) | cross-correlation |
| filter, kernel, feature detector | the array $\mathbf W_{:,:,:,c}$ |
| feature map, activation map, channel | one slice $\mathbf A_{:,:,c}$ of the output |
| depth of a volume (never: depth of the network) | number of channels $n_C$ |
| subsampling (old papers) | pooling, often with a trainable factor |
| detector stage | the nonlinearity |
| unshared convolution | locally connected layer |
| atrous convolution, convolution with holes | dilated convolution |
| fractionally strided convolution, up-convolution, "deconvolution" | transposed convolution |
| pointwise convolution, network in network | $1\times1$ convolution |
| shortcut, skip, residual connection | $+\,\mathbf a^{[l]}$ (in the U-Net: concatenation) |
| Jaccard index | IoU |
| prior box, default box | anchor box |
| embedding, encoding, feature vector | $f(\mathbf x)$ |
| style matrix | Gram matrix $\mathbf A\mathbf A^\top$ |
| MACs, multiply–adds, (half of) FLOPs | multiplications, as counted here |

### Part 9 Formula Sheet

**Shapes.** $n'=\big\lfloor\frac{n+2p-f}s\big\rfloor+1$; same: $p=\frac{f-1}2$; full: $n+f-1$; dilation: replace $f$ by $d(f-1)+1$. Transposed: $n'=(n-1)s-2p+f+p_{out}$.

**Counts.** Parameters $(f^2n_C/g+1)\,n_C'$; multiplications $n_H'n_W'n_C'\cdot f^2n_C/g$; dense $(n_{in}+1)\,n_{out}$; pooling $0$.

**Forward.** $Z_{h,w,c}=\sum_{u,v,k}A_{hs+u,\,ws+v,\,k}W_{u,v,k,c}+b_c$.

**Backward.**

$$
\mathrm dW_{u,v,k,c}=\sum_{h,w}\mathrm dZ_{h,w,c}A_{hs+u,\,ws+v,\,k},\qquad\mathrm db_c=\sum_{h,w}\mathrm dZ_{h,w,c},\qquad\mathrm d\mathbf A=\text{conv\_transpose}(\mathrm d\mathbf Z,\mathbf W)
$$

Max pool: route to the winner. Average pool: a share of $1/f^2$ to each. Test: $\langle\mathbf C\mathbf x,\mathbf g\rangle=\langle\mathbf x,\mathbf C^\top\mathbf g\rangle$.

**Receptive field.** $r\leftarrow r+(f-1)dj$, $\;j\leftarrow js$, starting from $r=j=1$.

**Equivariance.** $(T_{\mathbf t}\mathbf A)\star\mathbf W=T_{\mathbf t}(\mathbf A\star\mathbf W)$. Invariance: $f(T_{\mathbf t}\mathbf x)=f(\mathbf x)$.

**Residual.** $\mathbf a^{[l+2]}=g(\mathbf z^{[l+2]}+\mathbf a^{[l]})$; gradient factor $\mathbf I+\mathbf J$ in place of $\mathbf J$.

**Separable.** $\dfrac{\text{depthwise + pointwise}}{\text{normal}}=\dfrac1{n_C'}+\dfrac1{f^2}$. **Compound scaling.** $d=\alpha^\phi,\;w=\beta^\phi,\;r=\gamma^\phi$, $\;\alpha\beta^2\gamma^2\approx2$, cost $\propto dw^2r^2$.

**GCN.** $\mathsf X'=s\,(\mathsf X-\bar{\mathsf X})\,/\max\{\epsilon,\sqrt{\lambda+\operatorname{Var}\mathsf X}\}$.

**Detection.** $\mathbf y=[p_c,b_x,b_y,b_h,b_w,c_1,\dots]^\top$; $\;b_x=xS-\lfloor xS\rfloor$, $\;b_h=hS$; output $S\times S\times A(5+C)$; $\;\mathrm{IoU}=\lvert A\cap B\rvert/\lvert A\cup B\rvert$; Dice $=2\,\mathrm{IoU}/(1+\mathrm{IoU})$. YOLO v2: $b_x=\sigma(t_x)+c_x$, $\;b_w=p_we^{t_w}$.

**Triplet.** $\mathcal L=\max(d(A,P)-d(A,N)+\alpha,0)$; gradients $2(\mathbf n-\mathbf p),\;-2(\mathbf a-\mathbf p),\;2(\mathbf a-\mathbf n)$.

**Gabor.** $w=\alpha e^{-\beta_xx'^2-\beta_yy'^2}\cos(fx'+\phi)$; complex cell $c=\sqrt{s_0^2+s_1^2}$.

**Style.** $\mathbf G=\mathbf A\mathbf A^\top$; $\;J^{[l]}_{\text{style}}=\frac{\lVert\mathbf G-\mathbf S\rVert_F^2}{4(n_Hn_Wn_C)^2}$; $\;\frac{\partial J}{\partial\mathbf A}=\frac{(\mathbf G-\mathbf S)\mathbf A}{(n_Hn_Wn_C)^2}$.

### Corrections to the source books and slides used in this Part

None of these spoils a good book or course. Each of them can cost you an evening if you trust it more than your own calculation.

| Place | Printed | Should be |
|---|---|---|
| Murphy §16.5.1, table of the Simard network | layer 2: $1250\cdot26=32\,500$ connections; total $184\,974$ | each unit sees all 6 maps: $1250\cdot(6\cdot25+1)=188\,750$; total $341\,224$ |
| the same table | $(25+1)\cdot6\cdot50=7800$ weights | with one bias for each output map $(6\cdot25+1)\cdot50=7550$; his number needs one bias for each *pair* of maps |
| Murphy §16.5.1 | Neocognitron: Fukushima 1975 | 1980 (1975 was the Cognitron, without shared weights) |
| Nielsen Ch. 6, expanded MNIST data | "99.37 percent *training* accuracy" | *test* accuracy |
| Nielsen Ch. 6, AlexNet | layers 3, 4 and 5 without max pooling | layer 5 is followed by max pooling, as in his own figure |
| AlexNet paper, and many copies | input $224\times224$ | $227\times227$ (or padding), so that the output is $55\times55$ |
| Goodfellow §9.1 | 2-D convolution is a *doubly block circulant* matrix | exact for periodic borders; with zero borders it is doubly block *Toeplitz* |
| Ng C4 W1, slide "Strided convolution" | third column $83,\,127,\,74$ | $88,\,117,\,74$ |
| Ng C4 W1, "Why convolutions" | translation *invariance* | *equivariance* of the feature maps |
| Ng C4 W1 lab, `conv_backward` | `dA[pad:-pad, pad:-pad]` | empty for `pad=0`; write `dA[pad:H-pad, pad:W-pad]` |
| Ng C4 W2, slides on MobileNet v2 | "Sandler et al. 2019" | 2018 |
| Ng C4 W3 lab | `Conv2DTranspose` is the *inverse* of `Conv2D` | the *transpose*; it restores shapes only |
| Ng C4 W4 quiz | update of $G$ with $dW/dG$ | $dJ/dG$ |

---


## Part 9 Mastery Exam

*Closed book. Three hours. Paper and pencil, a calculator, and for Question 7 an editor. For every shape, write the formula first and the number second.*

### Section A — Convolution and priors

**Question 1 (exit test).** A layer receives $28\times28\times192$. (a) It has 32 filters of $5\times5$, same padding. Padding, output size, parameters, multiplications? (b) Insert a bottleneck with 16 filters of $1\times1$. Multiplications and parameters now? How many multiplications are saved? (c) Why may you do this without fear, and when should you fear it?

> [!CHECKPOINT]
> **Answer 1.** (a) $p=2$; $28\times28\times32$; $(25\cdot192+1)\cdot32=153\,632$; $28\cdot28\cdot32\cdot25\cdot192=120\,422\,400$.
>
> (b) $28\cdot28\cdot16\cdot192+28\cdot28\cdot32\cdot25\cdot16=2\,408\,448+10\,035\,200=12\,443\,648$. Parameters $3088+12\,832=15\,920$. Saved: $107\,978\,752$, or 89.7%.
>
> (c) The 192 channels are redundant, and the $1\times1$ layer *learns* which 16 combinations to keep. If the bottleneck is thinner than the information needs, accuracy falls. Test it.

**Question 2 (by hand).** Let $\mathbf A=\begin{pmatrix}2&1&0&3\\1&3&1&0\\0&2&4&1\\1&0&2&2\end{pmatrix}$ and $\mathbf W=\begin{pmatrix}1&-1\\0&2\end{pmatrix}$. (a) Cross-correlation, valid, stride 1. (b) The same with stride 2. (c) ReLU and then max pooling, $f=2$, $s=1$, on the result of (a). (d) The upper left value of the *true* convolution.

> [!CHECKPOINT]
> **Answer 2.** (a) $\begin{pmatrix}7&3&-3\\2&10&3\\-2&2&7\end{pmatrix}$, for example $2\cdot1-1+0+2\cdot3=7$.
>
> (b) Every second position: $\begin{pmatrix}7&-3\\-2&7\end{pmatrix}$.
>
> (c) The 10 in the centre lies in all four windows: $\begin{pmatrix}10&10\\10&10\end{pmatrix}$.
>
> (d) Flip the filter in both directions, $\begin{pmatrix}2&0\\-1&1\end{pmatrix}$: $4+0-1+3=6$.

**Question 3 (concepts).** (a) Prove that cross-correlation is equivariant to translation. (b) In what sense is a convolutional layer a dense layer with an infinitely strong prior? (c) Give one case in which this prior causes underfitting. (d) All pixels of all pictures are permuted in the same way. Which network suffers, and why?

> [!CHECKPOINT]
> **Answer 3.** (a) $\big((T_{\mathbf t}\mathbf A)\star\mathbf W\big)_{ij}=\sum_{uv}A_{i+u-t_1,\,j+v-t_2}W_{uv}=(\mathbf A\star\mathbf W)_{i-t_1,\,j-t_2}$.
>
> (b) It is $\mathbf W\mathbf x$ with a matrix in which weights outside the receptive field have prior probability zero of being nonzero, and weights along a diagonal have probability zero of being different. No data can change this.
>
> (c) Segmentation with much pooling (exact position needed); centred faces (different features at different places); tasks that combine distant parts in a shallow network.
>
> (d) The convolutional one: neighbours no longer belong together. A dense network is permutation-invariant; its performance does not change.

**Question 4 (receptive field).** Layers: $7\times7$, $s=2$; $3\times3$ pool, $s=2$; $3\times3$, $s=1$; $3\times3$, $s=1$. (a) Receptive field of the last layer? (b) And if the last two layers have dilation 2? (c) By how many pixels must the input be shifted so that the output shifts by exactly one?

> [!CHECKPOINT]
> **Answer 4.** (a) $r=7,\,j=2$; $r=7+2\cdot2=11,\,j=4$; $r=11+2\cdot4=19$; $r=27$.
>
> (b) $11+2\cdot2\cdot4=27$, then $43$.
>
> (c) By the total jump, 4.

### Section B — Backward

**Question 5 (derivation).** (a) Derive `dW`, `db` and `dA` for a convolution with stride $s$. (b) Show that for $s=1$ `dA` is a true convolution with full padding. (c) What does max pooling do with the gradient, and what does average pooling do?

> [!CHECKPOINT]
> **Answer 5.** (a) As in P9.2. $W_{u,v,k,c}$ enters every $Z_{h,w,c}$ with slope $A_{hs+u,\,ws+v,\,k}$; sum over $(h,w)$. The bias enters with slope 1. $A_{x,y,k}$ enters $Z_{h,w,c}$ with slope $W_{x-hs,\,y-ws,\,k,c}$ whenever these indices lie inside the filter; sum over $(h,w,c)$.
>
> (b) With $s=1$: $\mathrm dA_{xy}=\sum_{h,w}\mathrm dZ_{hw}W_{x-h,\,y-w}$, the definition of $(\mathrm d\mathbf Z*\mathbf W)_{xy}$; the indices run wherever at least one element overlaps.
>
> (c) Max pooling routes it to the winner, all others get 0. Average pooling gives $1/f^2$ to each.

**Question 6 (numbers).** $\mathbf A=\begin{pmatrix}1&0&2\\0&1&1\\1&2&0\end{pmatrix}$, $\mathbf W=\begin{pmatrix}1&1\\0&1\end{pmatrix}$, $b=-1$, valid; ReLU; $2\times2$ *average* pooling gives $\hat y$; $\mathcal L=\frac12(\hat y-y)^2$ with $y=0.5$. Compute $\mathbf Z$, $\hat y$, `dW`, `db` and `dA`.

> [!CHECKPOINT]
> **Answer 6.** $\mathbf Z=\begin{pmatrix}1&2\\2&1\end{pmatrix}$, all positive; $\hat y=1.5$, $\mathcal L=0.5$, $\hat y-y=1$. Each $\mathrm dZ=\frac14$.
>
> $\mathrm d\mathbf W=\frac14\times$ the sum of the four windows $=\frac14\begin{pmatrix}2&4\\4&4\end{pmatrix}=\begin{pmatrix}0.5&1\\1&1\end{pmatrix}$; $\;\mathrm db=1$.
>
> $\mathrm d\mathbf A=\frac14\times$ the four stamps of $\mathbf W$, added: $\frac14\begin{pmatrix}1&2&1\\1&3&2\\0&1&1\end{pmatrix}$. Check: its sum is $3=1\cdot\sum\mathbf W$.

**Question 7 (code).** Write forward and backward of a convolution with stride 1 in NumPy *without a loop over positions*, and pass a gradient check.

> [!CHECKPOINT]
> **Answer 7.** One solution follows. The trick of the backward pass is to loop over the $f^2$ filter taps instead of the thousands of positions: each tap adds a shifted copy of the whole error map.

```python
# Exam, Question 7 — a convolution layer without a loop over positions
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def forward(A, W, b, p):                                     # stride 1, NHWC
    f = W.shape[0];  A = np.pad(A, ((0, 0), (p, p), (p, p), (0, 0)))
    S = sliding_window_view(A, (f, f), axis=(1, 2))          # (m, nH, nW, nC_prev, f, f)
    return np.einsum("mhwcij,ijcn->mhwn", S, W) + b, (S, A.shape, W, p)

def backward(dZ, cache):
    S, shape, W, p = cache;  f, m, nH, nW = W.shape[0], *dZ.shape[:3]
    dW = np.einsum("mhwcij,mhwn->ijcn", S, dZ)               # slice times error, summed
    dA = np.zeros(shape)
    for i in range(f):                                       # loop over the FILTER only
        for j in range(f):
            dA[:, i:i+nH, j:j+nW] += dZ @ W[i, j].T          # (.., nC) @ (nC, nC_prev)
    return dA[:, p:shape[1]-p, p:shape[2]-p], dW, dZ.sum((0, 1, 2), keepdims=True)

rng = np.random.default_rng(0)
A, W = rng.normal(size=(2, 6, 6, 3)), rng.normal(size=(3, 3, 3, 4))
b = np.zeros((1, 1, 1, 4))
Z, cache = forward(A, W, b, p=1);  R = rng.normal(size=Z.shape)
for name, t, g in zip(("dA", "dW", "db"), (A, W, b), backward(R, cache)):
    num = np.zeros_like(t)
    for i in np.ndindex(t.shape):
        old = t[i];  t[i] = old + 1e-5;  hi = np.sum(R * forward(A, W, b, 1)[0])
        t[i] = old - 1e-5;  lo = np.sum(R * forward(A, W, b, 1)[0]);  t[i] = old
        num[i] = (hi - lo) / 2e-5
    err = np.linalg.norm(num - g) / (np.linalg.norm(num) + np.linalg.norm(g))
    print(name, g.shape, "passes the gradient check:", err < 1e-7)
```

```text
dA (2, 6, 6, 3) passes the gradient check: True
dW (3, 3, 3, 4) passes the gradient check: True
db (1, 1, 1, 4) passes the gradient check: True
```

### Section C — Architectures

**Question 8 (a table).** Input $64\times64\times3$. CONV 16 filters $5\times5$ same; max pool 2; CONV 32 filters $3\times3$ valid; max pool 2; CONV 64 filters $3\times3$, $s=2$, $p=1$; GAP; softmax 10. (a) All shapes. (b) Parameters. (c) Multiplications. (d) What would the last layer cost with *flatten* instead of GAP?

> [!CHECKPOINT]
> **Answer 8.** (a) $64\times64\times16\to32\times32\times16\to30\times30\times32\to15\times15\times32\to8\times8\times64\to64\to10$. (The last convolution: $\lfloor(15+2-3)/2\rfloor+1=8$.)
>
> (b) $76\cdot16=1216$; $145\cdot32=4640$; $289\cdot64=18\,496$; $65\cdot10=650$. Total $25\,002$.
>
> (c) $4\,915\,200+4\,147\,200+1\,179\,648+640=10\,242\,688$.
>
> (d) $(4096+1)\cdot10=40\,970$ parameters, more than all the rest together.

**Question 9 (residual networks).** (a) What is the degradation problem, and why is it not overfitting? (b) Show that a block with $\mathbf W^{[l+2]}=0$, $\mathbf b^{[l+2]}=0$ is the identity. Where do you use ReLU? (c) Derive the factor of the gradient through $K$ blocks (without the last ReLU). (d) The block halves the area and doubles the channels. What happens on the shortcut?

> [!CHECKPOINT]
> **Answer 9.** (a) A deeper plain network has a higher *training* error than a shallower one, though it could copy it and add identities. Overfitting would show a *low* training error.
>
> (b) $\mathbf a^{[l+2]}=g(0+\mathbf a^{[l]})=\mathbf a^{[l]}$, because $\mathbf a^{[l]}\ge0$ as an output of ReLU. With tanh it would not be exact.
>
> (c) $\prod_k(\mathbf I+\mathbf J_k)=\mathbf I+\sum\mathbf J_k+\cdots$: the identity term reaches every layer unweakened.
>
> (d) A $1\times1$ convolution with stride 2 and twice as many filters, batch norm, no nonlinearity.

**Question 10 (MobileNet).** Input $56\times56\times128$; output $56\times56\times256$; $f=3$, same. (a) Multiplications, normal and separable. (b) Derive the general ratio. (c) Weights, without biases, in both cases. (d) Why does the projection layer of MobileNet v2 have no ReLU?

> [!CHECKPOINT]
> **Answer 10.** (a) Normal: $56^2\cdot256\cdot9\cdot128=924\,844\,032$. Separable: $56^2\cdot128\cdot9=3\,612\,672$ plus $56^2\cdot256\cdot128=102\,760\,448$, sum $106\,373\,120$.
>
> (b) $\frac{n_Cf^2+n_C'n_C}{n_C'f^2n_C}=\frac1{n_C'}+\frac1{f^2}=\frac1{256}+\frac19=0.115$, and $106.4/924.8=0.115$.
>
> (c) $9\cdot128\cdot256=294\,912$ against $1152+32\,768=33\,920$.
>
> (d) In few channels, ReLU destroys information that no other channel still carries.

**Question 11 (scaling).** (a) Why does doubling the width cost four times as much, but doubling the depth only twice? (b) $\alpha=1.2,\ \beta=1.1,\ \gamma=1.15$: cost factor for $\phi=1$ and $\phi=2$? (c) You enlarge only width and resolution, each by 1.5. Cost factor? Factor for the number of parameters?

> [!CHECKPOINT]
> **Answer 11.** (a) The cost of a layer contains $n_C\cdot n_C'$, and both grow. Depth only adds layers.
>
> (b) $1.2\cdot1.21\cdot1.3225=1.92$; $1.92^2=3.69$.
>
> (c) $1.5^2\cdot1.5^2=5.06$; parameters $1.5^2=2.25$, since resolution does not change them.

### Section D — Practice

**Question 12 (transfer).** You have 800 X-ray pictures of hands in 4 classes, and a ResNet-50 trained on ImageNet. (a) Write down your first three experiments. (b) Which three technical mistakes would silently ruin the second one? (c) Which augmentations do you allow?

> [!CHECKPOINT]
> **Answer 12.** (a) Frozen body, new softmax with 4 outputs; then the last stage thawed with a tenth of the learning rate; then more thawed, or stronger augmentation, depending on bias and variance (P8.8).
>
> (b) Thawing before the new head is trained; batch norm in training mode with small batches; a different pixel scale from the original. Also: the same patient in training and test set.
>
> (c) Small rotations, shifts, crops, brightness and contrast. Mirroring only if left and right hand do not matter for the label. No colour shifts: X-rays are grey.

**Question 13 (diagnosis).** Name the most likely cause. (a) Segmentation: 97% pixel accuracy, mean IoU 0.24 with four classes. (b) A triplet loss with $\alpha=0.2$ has stood at 0.200 for hours. (c) A plain network with 40 layers has a higher training loss than one with 20. (d) A detector is good on objects along the main diagonal and bad elsewhere. (e) Your generated pictures show a fine chessboard. (f) A hand-written backward pass works with $p=1$ and returns empty arrays with $p=0$.

> [!CHECKPOINT]
> **Answer 13.** (a) It predicts background everywhere: $0.97/4=0.24$.
>
> (b) Collapse: all encodings are equal. Semi-hard instead of hardest negatives, and check the scaling to length 1.
>
> (c) Degradation. Add skip connections.
>
> (d) Row and column (or $x$ and $y$) are exchanged. On the diagonal nobody notices.
>
> (e) Transposed convolutions with $f$ not divisible by $s$.
>
> (f) `dA[p:-p]` with $p=0$.

### Section E — Detection and segmentation

**Question 14 (boxes).** (a) A $4\times4$ grid. An object has its midpoint at $x=0.4$, $y=0.7$, height $0.5$, width $0.2$. Which cell, which $b_x,b_y,b_h,b_w$? (b) IoU of $(0,0,4,4)$ and $(2,1,6,5)$? (c) Boxes $A=(0,0,4,4)$ with score 0.9, $B=(1,0,5,4)$ with 0.8, $C=(2,1,6,5)$ with 0.7, $D=(10,10,14,14)$ with 0.5. Score threshold 0.6, NMS at 0.5. What remains? (d) Exchange the scores of $A$ and $B$ and use 0.3 for NMS. What remains now, and what do you learn?

> [!CHECKPOINT]
> **Answer 14.** (a) $xS=1.6$, $yS=2.8$: column 1, row 2 (counted from 0); $b_x=0.6$, $b_y=0.8$, $b_h=2$, $b_w=0.8$.
>
> (b) Intersection $2\cdot3=6$; union $16+16-6=26$; $\mathrm{IoU}=0.231$.
>
> (c) $D$ falls at the threshold. Take $A$. $\mathrm{IoU}(A,B)=\frac{12}{20}=0.6$: $B$ goes. $\mathrm{IoU}(A,C)=0.231$: $C$ stays. Result $A$, $C$.
>
> (d) $B$ is best. $\mathrm{IoU}(B,A)=0.6$ and $\mathrm{IoU}(B,C)=\frac9{23}=0.391$: both go. Only $B$ remains. NMS is greedy: a box in the middle can delete two neighbours which are not in conflict with each other.

**Question 15 (convolutional windows).** A classifier takes $14\times14\times3$: CONV 16 filters $5\times5$, pool 2, dense 400, dense 400, softmax 4. (a) Turn the dense layers into convolutions. (b) What comes out for a $20\times20$ picture, and what does it mean? (c) Which windows can this trick *not* evaluate?

> [!CHECKPOINT]
> **Answer 15.** (a) 400 filters of $5\times5\times16$; 400 filters of $1\times1\times400$; 4 filters of $1\times1\times400$.
>
> (b) $20\to16\to8\to4$: $4\times4\times4$. Sixteen windows of size $14\times14$, at a distance of 2 pixels, with class probabilities for each.
>
> (c) Those with an odd offset (the stride is fixed by the pooling), and windows of another size or shape. For these, scale the picture or predict boxes.

**Question 16 (upsampling).** (a) In one dimension: $\mathbf x=(2,1,3)$, filter $(1,2,1)$, $s=2$. Compute the transposed convolution for $p=0$ and $p=1$. (b) Is it the inverse of the strided convolution with the same filter? (c) What do the two inputs of a U-Net concatenation contribute? (d) How does this skip differ from that of the ResNet?

> [!CHECKPOINT]
> **Answer 16.** (a) Stamps $(2,4,2)$ at 0, $(1,2,1)$ at 2, $(3,6,3)$ at 4: $(2,4,3,2,4,6,3)$, length $(3-1)\cdot2+3=7$. With $p=1$ cut both ends: $(4,3,2,4,6)$.
>
> (b) No. It is the transpose. It restores the length, not the values.
>
> (c) From below: meaning at low resolution. From the encoder: exact edges with little meaning.
>
> (d) Concatenation instead of addition, over a long distance instead of two layers, for information instead of easier optimization.

### Section F — Metric learning and style

**Question 17 (triplets).** $f(A)=(1,0)$, $f(P)=(0.8,0.6)$, $f(N)=(0.6,0.8)$. (a) Loss for $\alpha=0.2$ and $\alpha=0.5$. (b) Gradients for $\alpha=0.5$. (c) Is the negative semi-hard? (d) Which false accept rate per comparison do you need, if a stranger may be admitted with at most 1% among $K=5000$ people?

> [!CHECKPOINT]
> **Answer 17.** (a) $d(A,P)=0.04+0.36=0.4$; $d(A,N)=0.16+0.64=0.8$. Losses: $0$ and $0.4-0.8+0.5=0.1$.
>
> (b) $2(\mathbf n-\mathbf p)=(-0.4,0.4)$; $-2(\mathbf a-\mathbf p)=(-0.4,1.2)$; $2(\mathbf a-\mathbf n)=(0.8,-1.6)$. Their sum is zero.
>
> (c) Yes: $0.4\lt0.8\lt0.9$.
>
> (d) $1-(1-q)^{5000}\le0.01$, so $q\approx0.01/5000=2\cdot10^{-6}$.

**Question 18 (style).** $\mathbf A=\begin{pmatrix}1&0&2\\1&1&0\end{pmatrix}$ (two channels, three positions), style Gram matrix $\mathbf S=4\,\mathbf I$. (a) $\mathbf G$ and $J_{\text{style}}$. (b) Derive the gradient with respect to $\mathbf A$ and evaluate it. (c) Give a different $\mathbf A'$ with the same style. (d) A complex cell computes $\sqrt{s_0^2+s_1^2}$. What have it and the Gram matrix in common?

> [!CHECKPOINT]
> **Answer 18.** (a) $\mathbf G=\begin{pmatrix}5&1\\1&2\end{pmatrix}$; $\mathbf G-\mathbf S=\begin{pmatrix}1&1\\1&-2\end{pmatrix}$ with squared norm 7. $n_Hn_Wn_C=6$, so $J=\frac7{4\cdot36}=0.0486$.
>
> (b) $dJ=\frac1{2M^2}\operatorname{tr}[(\mathbf G-\mathbf S)^\top d(\mathbf A\mathbf A^\top)]=\frac1{M^2}\operatorname{tr}[\mathbf A^\top(\mathbf G-\mathbf S)d\mathbf A]$. The gradient is $\frac{(\mathbf G-\mathbf S)\mathbf A}{M^2}=\frac1{36}\begin{pmatrix}2&1&2\\-1&-2&2\end{pmatrix}$.
>
> (c) Any permutation of the columns, for example $\begin{pmatrix}2&1&0\\0&1&1\end{pmatrix}$; more generally $\mathbf A\mathbf Q$ with an orthogonal $\mathbf Q$.
>
> (d) Both are quadratic in linear responses, and both discard one kind of information on purpose: the phase in one case, the position in the other.

### Scoring yourself

| Result | What to do next |
|---|---|
| Q1, Q7 and Q8 perfect, at least 12 others solid | go to Part 10 |
| Q1 or Q8 shaky | make the table of VGG-16 on paper, without looking; then ResNet-50 |
| Q5–Q7 weak | return to P7.4, then repeat the hand example of P9.2 with your own numbers |
| Q3 weak | reread P1.2 and Goodfellow §9.4; this is the idea that outlives every architecture |
| Q9 weak | run Block 4b with batch norm added, and then without He initialization |
| Section E weak | implement `encode`, `decode` and `nms` from an empty file |
| Section F weak | P3.1 and P3.4 for metric and margin; P1.5 for matrix derivatives |

---

## Where we go next

At the beginning of this Part, a picture was a list of three million numbers. We told the network three facts about pictures: neighbours belong together, what is useful here is useful there, things are made of parts. From these facts followed the layer, from the layer the networks, and from the networks machines that classify, locate, outline, recognize and even paint.

But a filter has a fixed width, and a picture has a fixed size. Now read this sentence: *"The alpacas that the farmer from the village behind the hill had bought last year **were** hungry."* To choose "were" rather than "was", you had to remember one word across twelve others. In the next sentence it may be thirty. Sequences have no fixed length, order carries the meaning, and what matters may lie arbitrarily far back.

**Part 10** builds networks for such data. The first idea is one you already own: **share the weights**, this time across *time* instead of space. The result is the recurrent network. Its gradient is a product over many time steps, and you know what happens to such products. The repair is again a motorway for the gradient, a sum instead of a product; there it is called the *cell state* of the LSTM. Then comes a layer that looks at all positions at once and decides by itself what is worth looking at: **attention**. And when you open a Transformer block, you will find an old friend in it, twice: the residual connection.

You have learned to ask: *what does the network not have to learn, because we already know it?* Now we ask: *what must the network remember, and for how long?*
