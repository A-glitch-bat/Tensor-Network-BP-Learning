# Generalized tensor network gradients

## 1. General scalar contraction

Consider a real-valued tensor network with a scalar output $f$, in which each trainable tensor appears once. The contraction is multilinear: it is linear in any one tensor when all other tensors are fixed.

Select a tensor $A$ of order $r$ with indices $i_1,\ldots,i_r$. Remove it and contract the remaining network, including any input feature vectors, leaving its incident indices open. The resulting tensor $E$ is called the environment of $A$ and has the same shape as $A$.

$$f=\sum_{i_1,\ldots,i_r}A_{i_1,\ldots,i_r}E_{i_1,\ldots,i_r}.$$

Since $E$ is independent of the selected tensor, differentiating with respect to one element gives

$$
\begin{aligned}
\frac{\partial f}{\partial A_{j_1,\ldots,j_r}}
&=\sum_{i_1,\ldots,i_r}E_{i_1,\ldots,i_r}
\prod_{k=1}^r\delta_{i_kj_k}\\
&=E_{j_1,\ldots,j_r}.
\end{aligned}
$$

Therefore,

$$\boxed{\nabla_A f=E}.$$

For any differentiable scalar loss $\mathcal L(f,y)$, the chain rule gives

$$\boxed{\nabla_A\mathcal L=\frac{\partial\mathcal L}{\partial f}E}.$$

For squared error specifically,

$$\boxed{\nabla_A\mathcal L=2(f-y)E}.$$

Gradient descent is unchanged:

$$A\leftarrow A-\eta\nabla_A\mathcal L.$$

The gradient rule is topology independent. The computation of the environment is topology dependent.

## 2. Environments for different topologies

Assume each node has one physical index connected to its local feature vector $\phi(x_n)$ and one virtual index per incident edge. Contract all other physical indices with their feature vectors.

### Chain endpoint

```text
phi -- A -- [remaining chain]
                 R
```

The remaining virtual network contracts into a vector $R_a$. The full environment is

$$E_{ia}=\phi_i R_a.$$

Thus,

$$\nabla_A\mathcal L=2(f-y)\phi R^\top.$$

This recovers the implemented four-tensor example.

### Internal chain tensor

```text
[L] -- A -- [R]
       |
      phi
```

Removing an internal tensor separates the chain into two independent components. Their contractions give vectors $L_a$ and $R_b$.

$$f=\sum_{i,a,b}A_{iab}\phi_iL_aR_b.$$

$$\boxed{\frac{\partial\mathcal L}{\partial A_{iab}}=2(f-y)\phi_iL_aR_b}.$$

```python
gradient = 2 * (prediction - y) * np.einsum(
    "i,a,b->iab", phi, L, R
)
```

### Arbitrary tree

Removing a node of degree $k$ separates a tree into $k$ independent branches. Contract each branch into a vector $R^{(m)}$ along its incident virtual index $a_m$.

$$E_{i,a_1,\ldots,a_k}=\phi_i\prod_{m=1}^k R^{(m)}_{a_m}.$$

$$\boxed{\frac{\partial\mathcal L}{\partial A_{i,a_1,\ldots,a_k}}=2(f-y)\phi_i\prod_{m=1}^k R^{(m)}_{a_m}}.$$

The environment is a higher-order outer product. Exact branch contractions can be computed by message passing on the tree.

### Arbitrary cyclic network

Removing a node need not disconnect its neighbors. The remaining network may connect several of the removed node's virtual indices, so the environment generally cannot be written as independent vectors.

For a node with two virtual indices, let $C_{ab}$ be the joint virtual environment:

$$f=\sum_{i,a,b}A_{iab}\phi_i C_{ab}.$$

$$\boxed{\frac{\partial\mathcal L}{\partial A_{iab}}=2(f-y)\phi_i C_{ab}}.$$

For arbitrary degree $k$:

$$E_{i,a_1,\ldots,a_k}=\phi_i C_{a_1,\ldots,a_k},$$

$$\boxed{\frac{\partial\mathcal L}{\partial A_{i,a_1,\ldots,a_k}}=2(f-y)\phi_i C_{a_1,\ldots,a_k}}.$$

Here $C$ is obtained by contracting the remaining virtual network with the selected node's incident bonds left open. It may factorize across disconnected components, but generally not across all individual bonds.

## 3. Implications for learning

The exact environment formula works for chains, trees and cyclic networks. Exact contraction can become expensive for networks with large contraction width and bond dimensions. Belief propagation offers a possible approximation to local environments; on cyclic networks its convergence and accuracy are not guaranteed.

Replacing exact environments with approximate ones does not automatically give the exact gradient of an approximate forward-pass objective. Differentiating through an approximate contraction and directly substituting approximate environments are distinct approaches that need to be evaluated separately.

The derivation above assumes a real scalar contraction and independent tensor parameters. For a classifier with multiple output scores $f_c$, the chain rule generalizes to

$$\nabla_A\mathcal L=\sum_c\frac{\partial\mathcal L}{\partial f_c}\nabla_A f_c.$$

For a Born machine, squared amplitudes and the normalization factor introduce additional derivative terms. Shared parameters or tensors appearing more than once also require summing contributions from each occurrence. These extensions do not invalidate the environment identity for an individual multilinear contraction.

The central principle remains: **differentiate a tensor network contraction with respect to a tensor by contracting its environment with the corresponding indices left open.**
