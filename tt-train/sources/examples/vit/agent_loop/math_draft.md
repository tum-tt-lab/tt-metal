## The math of ViT-S/16 training on ImageNet

This page describes the training of ViT-S/16 on ImageNet-1k with the recipe of Beyer et al. 2022 ("Better plain ViT baselines"). The code in this folder implements it. The name at the right of an equation is how this step is called in the code. Section 1 states the objective and describes the data. Section 2 describes the model and section 3 how its parameters are updated. Section 4 then gives the evaluation of it.

## 1. ERM Formulation

**Data.** The raw data are $N = 1\thinspace 268\thinspace 355$ ImageNet photos $u_i$ with classes $y_i \in \lbrace 1, \dots, C \rbrace$, $C = 1000$; as in the paper, this is 99% of the official training set. Each photo $u_i$ is turned into an input $x_i$ in two steps. Both run on CPUs.

First, a random transform $\tau_i$: an Inception crop (a random rectangle with 5% to 100% of the area and aspect ratio in $[3/4, 4/3]$ (The papers code used the rounded ratio $[0.75, 1.33]$), resized to $224 \times 224$ pixels), a horizontal flip with probability $1/2$, and RandAugment (two operations drawn from a fixed list of 14, at magnitude 10 of 10; the paper's code draws from a slightly different list of 16). The result is an RGB image with values in $\lbrace 0, \dots, 255 \rbrace$.

Second, a fixed map $\mathrm{patch}$: cut the image into $14 \times 14$ patches of $16 \times 16$ pixels; write each patch as one row of $3 \cdot 16 \cdot 16 = 768$ values (channel by channel, each channel row by row). No value changes; the values are only put in another order. The result is the input $x_i$: a matrix with $n = 196$ rows, one per patch, and 768 columns. Its values are still whole numbers from 0 to 255.
$$
\begin{aligned}
x_i &= \mathrm{patch}\big( \tau_i(u_i) \big) \in \lbrace 0, \dots, 255 \rbrace^{n \times 768}, \qquad S = \lbrace (x_i, y_i) : i = 1, \dots, N \rbrace
\end{aligned} \tag{1}
$$
The transforms $\tau_i$ are drawn anew in every epoch, so each epoch has a new training set $S$; the formulas below hold for one epoch.

**Batches.** The recipe fixes the batch size: $G = 1024$ images per parameter update. An epoch splits $S$ at random into $E = \lfloor N/G \rfloor = 1238$ batches $S_1, \dots, S_E$; the remaining 643 images are skipped.

A batch is not computed at once. It is cut into micro-batches of $B$ images, and one chip computes one micro-batch at a time (one micro-step). With $R$ chips and $A$ micro-batches per chip, $G = A \cdot R \cdot B$. So $B$ is not the batch size of the recipe. For now, $B = 128$ is fixed, so $A \cdot R = 8$: training can run on $R = 8$, $4$, $2$ or $1$ chips, with $A = 1$, $2$, $4$ or $8$ micro-steps. Other values of $B$ may be tried later.

**Upload.** The step upload sends the inputs $x_i$ of one micro-batch to the chips. It changes no value. Everything before this step runs on CPUs, and everything after it runs on the chips. The data cross at this point for two reasons. Up to here the work is done photo by photo, which CPUs do well, and every value fits in one byte, so $x_i$ is the smallest form to send. From here on, the same arithmetic with real numbers is done on all values of a micro-batch, which the chips do well.

**Mixup.** The model does not see $x_i$ itself. Each input is blended with a partner $\pi(i)$, the previous image of its micro-batch (the first takes the last), with a weight $\lambda$:
$$
\begin{aligned}
\tilde x_i &= \lambda x_i + (1 - \lambda) x_{\pi(i)}, \qquad \lambda = \max(\lambda_0, 1 - \lambda_0), \quad \lambda_0 \sim \mathrm{Beta}(0.2, 0.2) && \text{mixup}
\end{aligned} \tag{2}
$$
One $\lambda$ is drawn per batch.

**Loss.** The model $h = h_\theta$ maps an input to a vector of $C$ logits; $\theta$ holds all trainable parameters. Let $\hat y_i = h(\tilde x_i)$ and $p_i = \mathrm{softmax}(\hat y_i)$. The loss of image $i$ is the cross-entropy against its own label and the label of its partner, with the same weight as in (2):
$$
\begin{aligned}
\ell_i &= -\lambda \log p_{i, y_i} - (1 - \lambda) \log p_{i, y_{\pi(i)}}, \qquad p_{i,c} = \frac{e^{\hat y_{i,c}}}{\sum_{c'=1}^{C} e^{\hat y_{i,c'}}} && \text{loss}
\end{aligned} \tag{3}
$$
Mixup is a regularizer, like the augmentation: the model cannot become fully confident on any single training image. Without it ($\lambda = 1$), (3) is the plain cross-entropy $-\log p_{i, y_i}$.

**Objective.** Training minimizes the empirical risk over $\theta$:
$$
L_S(h) = \frac{1}{EG} \sum_{k=1}^{E} \sum_{i \in S_k} \ell_i \tag{4}
$$
Each batch $S_k$ gives one parameter update.

## 2. The model $h$

The model maps one mixed input $\tilde x \in \mathbb{R}^{n \times 768}$ to its logits $\hat y \in \mathbb{R}^C$; this section drops the image index $i$. Its first step is a fixed map $\rho$: rescale each value $v$ of $\tilde x$ to $v/127.5 - 1 \in [-1, 1]$; append 28 zero rows. This gives a matrix with one row per token: the $n$ real tokens and 28 padding tokens, $M = 224$ rows in total. The padding makes $M$ a multiple of 32. The mix (2) and $\rho$ are computed in 32 bits; only the result of $\rho$ is rounded to 16 bits. The model keeps one row per token: a matrix $Z \in \mathbb{R}^{M \times D}$ of width $D = 384$. The MLP has the width $F = 4D = 1536$, and the attention has $H = 6$ heads of width $d = D/H = 64$.

### 2.1 The chain
The names at the right are the steps; Section 2.2 defines each of them in more detail if needed. The embedding is a linear layer plus a fixed position table $T\in \mathbb{R}^{M \times D}$:
$$
\begin{aligned}
Z_0 &= \rho(\tilde x) \thinspace W_{\mathrm{emb}} + b_{\mathrm{emb}} + T && \text{rho, embed, pos}
\end{aligned} \tag{5}
$$
The table $T$ tells the model where each patch is. For the patch in row $a_1$ and column $a_2$ of the $14 \times 14$ grid ($a_1, a_2 = 0, \dots, 13$), which is token $14a_1 + a_2 + 1$, the row of $T$ has four parts of 96 values each: $\sin(a_2\omega_q)$, $\cos(a_2\omega_q)$, $\sin(a_1\omega_q)$, $\cos(a_1\omega_q)$, with the frequencies $\omega_q = 10000^{-q/95}$, $q = 0, \dots, 95$. The padding rows of $T$ are zero. $T$ is not trained.

Then 12 blocks follow. Block $l$ maps $Z = Z_{l-1}$ to $Z_l$. The middle column gives the shape of each result:
$$
\begin{aligned}
\big[ \thinspace Q \enspace K \enspace V \thinspace \big] &= \mathrm{LN_1}(Z) \thinspace W_{\mathrm{qkv}} + b_{\mathrm{qkv}} && M \times 3D && \text{ln1, qkv} \cr
O &= \mathrm{Att}(Q, K, V) && M \times D && \text{attn} \cr
Z' &= Z + O \thinspace W_{\mathrm{o}} + b_{\mathrm{o}} && M \times D && \text{out, add1} \cr
U &= \mathrm{GELU}\big( \mathrm{LN_2}(Z') \thinspace W_1 + b_1 \big) && M \times F && \text{ln2, fc1, gelu} \cr
Z_l &= Z' + U \thinspace W_2 + b_2 && M \times D && \text{fc2, add2}
\end{aligned} \tag{6}
$$
The classification head normalizes the last token matrix, averages its real rows, and applies a tanh layer and the classifier:
$$
\begin{aligned}
f &= \mathrm{Pool}\big( \mathrm{LN}(Z_{12}) \big) && D && \text{ln, pool} \cr
\hat y &= \tanh\big( f \thinspace W_{\mathrm{pre}} + b_{\mathrm{pre}} \big) \thinspace W_{\mathrm{cls}} + b_{\mathrm{cls}} && C && \text{pre, tanh, cls}
\end{aligned} \tag{7}
$$
The parameters $\theta$ are the weights and their bias rows
$W_{\mathrm{emb}}$: $768 \times D$, $b_{\mathrm{emb}}$: $D$,
$W_{\mathrm{qkv}}$: $D \times 3D$, $b_{\mathrm{qkv}}$: $3D$,
$W_{\mathrm{o}}$: $D \times D$, $b_{\mathrm{o}}$: $D$,
$W_1$: $D \times F$, $b_1$: $F$,
$W_2$: $F \times D$, $b_2$: $D$,
$W_{\mathrm{pre}}$: $D \times D$, $b_{\mathrm{pre}}$: $D$,
$W_{\mathrm{cls}}$: $D \times C$, $b_{\mathrm{cls}}$: $C$,
and a scale $\gamma \in \mathbb{R}^D$ and a shift $\beta \in \mathbb{R}^D$ for each LayerNorm. Each block has its own parameters. The key part of $b_{\mathrm{qkv}}$ is fixed at 0, as its gradient is zero and the starting value is as well.

### 2.2 The steps

In this subsection, $X$ is the input of a step and $Y$ its output (not to be confused with the data $x$ and $y$). For a matrix $X$, $\partial \ell / \partial X$ is the gradient. Each equation gives the forward computation first. Then it gives the backward computation: from $\partial \ell / \partial Y$ to $\partial \ell / \partial X$ and to the gradients of the parameters.

The backward pass starts at the logits. From (3), for image $i$, with $e_c$ the unit vector of class $c$:
$$
\frac{\partial \ell_i}{\partial \hat y_i} = p_i - \lambda \thinspace e_{y_i} - (1 - \lambda) \thinspace e_{y_{\pi(i)}} \tag{8}
$$
**Linear layer** (embed, qkv, out, fc1, fc2, pre, cls). The bias is added to every row; $\mathbf{1}$ is the all-ones column.
$$
\begin{aligned}
Y &= XW + b, \cr
\frac{\partial \ell}{\partial X} &= \frac{\partial \ell}{\partial Y} \thinspace W^{\top}, \qquad \frac{\partial \ell}{\partial W} = X^{\top} \thinspace \frac{\partial \ell}{\partial Y}, \qquad \frac{\partial \ell}{\partial b} = \mathbf{1}^{\top} \thinspace \frac{\partial \ell}{\partial Y}
\end{aligned} \tag{9}
$$
**LayerNorm** (ln1, ln2, ln). It acts on each row. Let $z$ be a row of $X$ with the mean $\mu$ and the variance $\sigma^2$ of its $D$ values (the biased estimate, with $/D$ instead of $/(D-1)$), $s = \sqrt{\sigma^2 + 10^{-6}}$, and let $v$ be the same row of $Y$. With $\psi = \gamma \odot \partial \ell / \partial v$ and means over the $D$ values:
$$
\begin{aligned}
\zeta &= \frac{z - \mu}{s}, \qquad v = \gamma \odot \zeta + \beta, \cr
\frac{\partial \ell}{\partial z} &= \frac{1}{s} \Big( \psi - \mathrm{mean}(\psi) - \zeta \thinspace \mathrm{mean}(\psi \odot \zeta) \Big), \cr
\frac{\partial \ell}{\partial \gamma} &= \sum_{\mathrm{rows}} \frac{\partial \ell}{\partial v} \odot \zeta, \qquad \frac{\partial \ell}{\partial \beta} = \sum_{\mathrm{rows}} \frac{\partial \ell}{\partial v}
\end{aligned} \tag{10}
$$
**Attention** (attn). The columns of $Q$, $K$, $V$ are split into $H$ heads $Q_j, K_j, V_j \in \mathbb{R}^{M \times d}$, and $O = [ \thinspace O_1 \cdots O_H \thinspace ]$. The mask $\Omega \in \mathbb{R}^{M \times M}$ is $0$ in the columns of the $n$ real tokens and $-\infty$ in the padding columns. The softmax acts on each row.
$$
\begin{aligned}
P_j &= \mathrm{softmax}\Big( \tfrac{1}{\sqrt d} \thinspace Q_j K_j^{\top} + \Omega \Big), \qquad O_j = P_j V_j, \cr
\Delta_j &= P_j \odot \bigg( \frac{\partial \ell}{\partial O_j} \thinspace V_j^{\top} - \mathrm{rowsum}\Big( \frac{\partial \ell}{\partial O_j} \odot O_j \Big) \thinspace \mathbf{1}^{\top} \bigg), \cr
\frac{\partial \ell}{\partial Q_j} &= \tfrac{1}{\sqrt d} \thinspace \Delta_j K_j, \qquad \frac{\partial \ell}{\partial K_j} = \tfrac{1}{\sqrt d} \thinspace \Delta_j^{\top} Q_j, \qquad \frac{\partial \ell}{\partial V_j} = P_j^{\top} \thinspace \frac{\partial \ell}{\partial O_j}
\end{aligned} \tag{11}
$$
**GELU** (gelu). Elementwise, with the standard normal distribution function $\Phi$ and its density $\varphi$ (the paper's code uses the tanh approximation of $\Phi$; the result differs by at most $5 \cdot 10^{-4}$):
$$
Y = X \odot \Phi(X), \qquad \frac{\partial \ell}{\partial X} = \frac{\partial \ell}{\partial Y} \odot \big( \Phi(X) + X \odot \varphi(X) \big) \tag{12}
$$
**Tanh** (tanh). Elementwise:
$$
Y = \tanh(X), \qquad \frac{\partial \ell}{\partial X} = \frac{\partial \ell}{\partial Y} \odot (1 - Y \odot Y) \tag{13}
$$
**Sum** (pos, add1, add2). In pos, the second input is the constant $T$ and needs no gradient.
$$
Y = X + X', \qquad \frac{\partial \ell}{\partial X} = \frac{\partial \ell}{\partial X'} = \frac{\partial \ell}{\partial Y} \tag{14}
$$
**Pool** (pool). The mean of the $n$ real rows; $X_m$ is row $m$ of $X$. The padding rows get the gradient 0.
$$
Y = \frac{1}{n} \sum_{m=1}^{n} X_m, \qquad \frac{\partial \ell}{\partial X_m} = \frac{1}{n} \thinspace \frac{\partial \ell}{\partial Y} \quad (m \le n) \tag{15}
$$

## 3. The update

Training runs 90 epochs. Each batch gives one update, so there are $90E = 111\thinspace 420$ updates, numbered $t = 1, \dots, 90E$. Update $t$ takes the parameters $\theta_{t-1}$ to $\theta_t$; the losses of its batch are computed with $\theta_{t-1}$.

**Start.** The first parameters $\theta_0$ are: $W_{\mathrm{emb}}$ and $W_{\mathrm{pre}}$ truncated normal with mean 0 and the variances $1/768$ and $1/D$ (a standard normal restricted to $[-2, 2]$, then scaled to this variance); $W_{\mathrm{o}}$, $W_1$, $W_2$ and each of the three $D \times D$ parts of $W_{\mathrm{qkv}}$ uniform on $[-\xi, \xi]$ with $\xi = \sqrt{6 / (\mathrm{rows} + \mathrm{columns})}$; $W_{\mathrm{cls}} = 0$; $b_1$ and $b_2$ normal with mean 0 and standard deviation $10^{-6}$; all other biases $0$; all $\gamma = 1$ and $\beta = 0$.

**Gradient.** The updates are numbered through all epochs. Let $S_k$ be the batch that update $t$ uses, and $S_{k,1}, \dots, S_{k,AR}$ its micro-batches. The gradient of the batch is the mean over its $G$ images. This is also the mean over the micro-batches:
$$
\begin{aligned}
g_t &= \frac{1}{G} \sum_{i \in S_k} \frac{\partial \ell_i}{\partial \theta} = \frac{1}{AR} \sum_{r=1}^{AR} \frac{1}{B} \sum_{i \in S_{k,r}} \frac{\partial \ell_i}{\partial \theta} && \text{mean}
\end{aligned} \tag{16}
$$
Section 2 gives $\partial \ell_i / \partial \theta$. Like $\theta$, the gradient $g_t$ holds one array for each parameter.

**Clipping.** The gradient is scaled down to the norm 1 if its norm is larger. The norm runs over all entries of all parameters:
$$
\begin{aligned}
\hat g_t &= \min\Big( 1, \frac{1}{\lVert g_t \rVert_2} \Big) \thinspace g_t && \text{clip}
\end{aligned} \tag{17}
$$
**AdamW.** The moments $\kappa$ and $\nu$ have the shape of $\theta$ and start at $\kappa_0 = \nu_0 = 0$. All operations are elementwise:
$$
\begin{aligned}
\kappa_t &= 0.9 \thinspace \kappa_{t-1} + 0.1 \thinspace \hat g_t, \qquad \nu_t = 0.999 \thinspace \nu_{t-1} + 0.001 \thinspace \hat g_t \odot \hat g_t, && \text{adamw} \cr
\theta_t &= (1 - \eta_t \thinspace \delta) \thinspace \theta_{t-1} - \eta_t \thinspace \frac{\kappa_t / (1 - 0.9^t)}{\sqrt{\nu_t / (1 - 0.999^t)} + 10^{-8}}
\end{aligned} \tag{18}
$$
The weight decay is $\delta = 0.1$ for the weights $W$ and $\delta = 0$ for the biases $b$ and for $\gamma$ and $\beta$.

**Learning rate.** The learning rate $\eta_t$ rises linearly from 0 at update 1 to $10^{-3}$ at update $10^4 + 1$. Then it falls to almost 0 along a cosine (here $\pi$ is the number, not the partner of Section 1):
$$
\eta_t = 10^{-3} \cdot \begin{cases} (t - 1) / 10^4, & t \le 10^4 \cr \tfrac{1}{2} \Big( 1 + \cos\Big( \pi \thinspace \frac{t - 1 - 10^4}{90E - 10^4} \Big) \Big), & t \gt 10^4 \end{cases} \tag{19}
$$


## 4. Evaluation

Evaluation uses two sets of photos that the training never sees: minival, the other 1% of the official training set ($12\thinspace 812$ photos), and val, the official validation set ($50\thinspace 000$ photos).

Each photo $u$ gets a fixed transform $\tau_0$ in place of the random $\tau_i$: resize the photo so that its shorter side has 256 pixels, then cut out the central $224 \times 224$ pixels. The map $\mathrm{patch}$ is the one of Section 1, and there is no mixup: the model sees $x = \mathrm{patch}(\tau_0(u))$.

The model predicts the class with the largest logit. The accuracy on a set $S'$ of pairs $(x, y)$ is the share of correct predictions, with $\hat y = h(x)$:
$$
\mathrm{acc}(S') = \frac{\lvert \lbrace (x, y) \in S' : \arg\max_c \hat y_c = y \rbrace \rvert}{\lvert S' \rvert} \tag{20}
$$
The mean of the loss $-\log p_y$ over $S'$, with $p = \mathrm{softmax}(\hat y)$, is computed as well. Both are computed after every epoch, with the parameters at the end of that epoch. The result of the training is the accuracy on val after epoch 90, with $\theta_{90E}$. The paper reports 76.5%.
