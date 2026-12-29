# How wide must the first message be?

The relay experiment (E3) splits four input vectors between two stages. The sender sees one pair and sends a vector of width $w$. The receiver sees that vector and the other pair. It has no other access to the sender's inputs.

There are two distinct questions. How wide must the message be to recover the exact score? How well do small networks learn the sign of that score from binary labels?

## Exact score

For vectors $a,b,c,h$ of length $d$, with indices taken modulo $d$, the target is

```math
F = \sum_i a_i c_i \left(\alpha_i b_i h_i + \beta_i b_{i-k} h_{i+k}\right).
```

The letter D in a partition name denotes $h$. The coefficients are fixed within a dimension. When $k=0$ we combine the coefficients of identical terms.

Assume nonzero input coordinates on an open product domain, a continuously differentiable encoder and decoder, and real-valued messages. With the coefficient ranks checked in [relay_ranks.csv](../results/experiments/relay_ranks.csv), the minimum width $m$ for exact recovery is

| Sender | Receiver | Minimum width |
|---|---|---:|
| AC | BD | $d$ |
| AB | CD | $2d-\gcd(d,k)$ |
| AD | BC | $2d-\gcd(d,k)$ |

At $k=0$ all three widths are $d$. At $d=10$ and $k=1$, the AB sender needs 19 coordinates. It can send ten ordinary products and nine shifted products. The missing shifted product is the product of the ten ordinary terms divided by the product of the nine transmitted shifted terms.

### Lower bound

Write the score as $L(x)^\top T R(y)$ for the two vectors of distinct pair monomials. Since the right monomials are linearly independent on an open box, some finite set of right inputs gives an invertible evaluation matrix. Evaluating the decoder at these inputs recovers $T^\top L(x)$ from the same message. By the chain rule, the rank of its derivative cannot exceed the message width.

For AB, the left features are $a_i b_i$ and $a_i b_{i-k}$. Divide each differential by the corresponding nonzero product. In relative coordinates the two rows become $u_i+v_i$ and $u_i+v_{i-k}$. The kernel satisfies $u_i=-v_i$ and $v_i=v_{i-k}$. There is one free value per shift cycle, giving rank $2d-\gcd(d,k)$. The AD case reverses the shift. For either pairing the distinct left features map to distinct right products with nonzero coefficients.

For AC the left features are $a_i c_i$. Their derivative has rank $d$. The conclusion needs full row rank of $T$. At a half turn, right products can coincide, so [relay.py](relay.py) checks each two-by-two determinant with exact fractions of the stored coefficients.

### Construction

For AB or AD the shifted and ordinary products have the same product over each cycle. Omit a shifted coordinate per cycle and recover it by division. For AC send $a_i c_i$ directly. For zero shift send the $d$ ordinary products. Across 54 dimension, shift and partition combinations, the largest recorded FP64 reconstruction error was $1.42\times10^{-14}$.

The construction relies on exact division and nonzero coordinates. The bound does not apply directly to finite-bit messages, classification error or the SHOA adapter, which can reread encoder states.

## Learning from labels

Let $p=LW$ be the message, $q=RU$ the receiver projection and $Q$ the packet format. Both networks use the same pair features, parameter count, initialization and minibatch order within each comparison. They differ in where they apply the nonlinearity.

```math
z_{\rm early} = \frac{\sum_j \tanh(Q(p)_j)\,q_j}{\sqrt w},
\qquad
z_{\rm late} = \frac{\sum_j \tanh(Q(p)_j q_j)}{\sqrt w}.
```

Both use binary log loss. For the early network, the derivative with respect to $q_j$ is $\tanh(Q(p)_j)/\sqrt w$. For the late network it is $Q(p)_j[1-\tanh^2(Q(p)_j q_j)]/\sqrt w$. Large products can saturate the late network. Its logit magnitude is at most $\sqrt w$, whereas large receiver projections can produce much larger early logits. These properties are consistent with the accuracy and log-loss results. The experiment does not isolate either derivative as the cause.

| Factor | Levels |
|---|---|
| Dimension | 4, 8, 10, 16, 32, 64 |
| Shift | zero, one, half a turn |
| Sender | AB, AC, AD |
| Message width | $m-1$, $m$, $m+1$ |
| Alignment | Target offsets, four candidate offsets, learned projections |
| Packet | FP32, FP16, INT8 with a two-byte scale per example |
| Training inputs | Clean or noisy |

The grid has 2,916 settings. Two networks and six seeds give 34,992 fits. The extension reproduced all 3,888 clean FP32 classification fits from the initial study. That study also included 1,944 score regressions with richer supervision. Those regressions are excluded from the classification results.

For each dimension and shift, the networks share 768 training examples and three new sets of 192 test examples. The first set follows the training distribution. The second scales the coordinates linearly from 1.5 to 0.5. The third multiplies each coordinate by independent Gaussian noise with mean 1 and standard deviation 0.1, clipped to [0.7, 1.3]. Labels always use clean inputs. All three sets reuse the original target coefficients.

Candidate offsets are $0,1,-1,d/2$. Width can give information about the shift. Learned alignment replaces the shifted vectors with learned linear maps. Training takes 72 updates in 12 epochs. The sender rounds the message during training and evaluation. Gradients pass through rounding unchanged. The optimizer uses FP32.

## Results on new contexts

| Measure | Early | Late |
|---|---:|---:|
| Accuracy | 68.73% | 66.79% |
| Mean negative log likelihood | 0.810 | 0.621 |
| Brier score | 0.231 | 0.214 |
| Mean confidence on errors | 77.91% | 65.19% |

Early led in 2,358 settings, tied in 14 and trailed in 544. The average difference was +1.93 percentage points (95% crossed bootstrap interval 1.81 to 2.06). It was +3.10 points at dimension 4 and +0.23 at dimension 64. Late had lower average log loss and Brier score. The comparison holds the message size fixed within each pair. Hardware FLOPs, traffic and latency were not measured.

[All settings](../results/experiments/relay_cells.csv) · [Factor means](../results/experiments/relay_factors.csv) · [Confidence and loss](../results/experiments/relay_confidence.csv)

## Reproduction

Run from the repository root with NumPy installed.

```bash
python benchmark/relay.py
python benchmark/relay.py --fit 1136
```

The first command recomputes the ranks, the mean accuracy difference, the interval and the exact seed test. In [relay_contexts.csv](../results/experiments/relay_contexts.csv) each integer divided by 324 gives a seed's accuracy difference for one context, averaged over 162 settings. A zero logit earns half credit. Resampling the six seeds together and then contexts within each dimension, shift and panel gives 4,096 bootstrap draws. The sign-flip test uses all 64 sign assignments, assuming symmetric independent seed differences conditional on the inputs. All six favored early, giving the smallest possible two-sided value, $p=0.03125$.

The second command trains both networks for one row of [relay_cells.csv](../results/experiments/relay_cells.csv), counting from 1 after the header. Row 1136 uses AB, dimension 10, unit shift, width 19, known offsets, FP32 and clean training data. The archived accuracies are 77.08% and 73.50%. Different NumPy versions and BLAS libraries can change the fitted weights. The reference runs used NumPy 2.2.6 and one BLAS thread.
