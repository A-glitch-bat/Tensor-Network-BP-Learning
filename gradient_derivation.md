# Gradient derivation for a four-tensor chain

We train a scalar-output tensor network using squared error and gradient descent. Initially, only the first tensor is updated.

## 1. Forward pass

Let the physical dimension be $d=2$ and the bond dimension be $D=3$. The trainable tensors are

$$
A^{(0)},A^{(3)}\in\mathbb R^{d\times D},\qquad
A^{(1)},A^{(2)}\in\mathbb R^{d\times D\times D}.
$$

Each binary attribute is encoded as a column vector:

$$
\phi(x_n)=\begin{pmatrix}1-x_n\\x_n\end{pmatrix}.
$$

The full contraction is

$$
f(\mathbf x)=\sum_{i,j,k,l,a,b,c}
A^{(0)}_{ia}A^{(1)}_{jab}A^{(2)}_{kbc}A^{(3)}_{lc}
\phi_i(x_0)\phi_j(x_1)\phi_k(x_2)\phi_l(x_3).
$$

Contract the physical indices first:

$$
\begin{aligned}
B^{(0)}_a&=\sum_i A^{(0)}_{ia}\phi_i(x_0),\\
B^{(1)}_{ab}&=\sum_j A^{(1)}_{jab}\phi_j(x_1),\\
B^{(2)}_{bc}&=\sum_k A^{(2)}_{kbc}\phi_k(x_2),\\
B^{(3)}_c&=\sum_l A^{(3)}_{lc}\phi_l(x_3).
\end{aligned}
$$

The remaining virtual contraction is ordinary matrix multiplication, treating the first vector as a row and the last as a column:

$$
f=B^{(0)}B^{(1)}B^{(2)}B^{(3)}.
$$

```python
prediction = np.einsum(
    "ia,jab,kbc,lc,i,j,k,l->",
    A0, A1, A2, A3, phi[0], phi[1], phi[2], phi[3],
    optimize=True
)
```

## 2. Loss and gradient computation

### Loss function

For a target $y$, define squared error:

$$\mathcal L=(f-y)^2.$$

We want the partial derivative of the loss with respect to each element of $A^{(0)}$. By the chain rule,

$$
\frac{\partial\mathcal L}{\partial A^{(0)}_{ia}}
=\frac{\partial\mathcal L}{\partial f}
\frac{\partial f}{\partial A^{(0)}_{ia}}.
$$

### Loss derivative

Using the power rule and treating the target as constant:

$$
\frac{\partial\mathcal L}{\partial f}
=\frac{\partial}{\partial f}(f-y)^2
=2(f-y)\frac{\partial(f-y)}{\partial f}
=2(f-y).
$$

### Forward-pass derivative

Hold the remaining tensors fixed and contract them into a right environment:

$$R=B^{(1)}B^{(2)}B^{(3)},\qquad R_a=\sum_{b,c}B^{(1)}_{ab}B^{(2)}_{bc}B^{(3)}_c.$$

The environment is a vector of dimension $D$. Thus,

$$
\begin{aligned}
f&=B^{(0)}R\\
&=\sum_a B^{(0)}_a R_a\\
&=\sum_a\left(\sum_i A^{(0)}_{ia}\phi_i(x_0)\right)R_a\\
&=\sum_{i,a} A^{(0)}_{ia}\phi_i(x_0)R_a.
\end{aligned}
$$

In matrix form, writing $\phi=\phi(x_0)$ and omitting the tensor superscript temporarily:

$$
f=\begin{pmatrix}\phi_0&\phi_1\end{pmatrix}
\begin{pmatrix}A_{00}&A_{01}&A_{02}\\A_{10}&A_{11}&A_{12}\end{pmatrix}
\begin{pmatrix}R_0\\R_1\\R_2\end{pmatrix}.
$$

Expanding:

$$
\begin{aligned}
f={}&\phi_0 A_{00}R_0+\phi_0 A_{01}R_1+\phi_0 A_{02}R_2\\
&+\phi_1 A_{10}R_0+\phi_1 A_{11}R_1+\phi_1 A_{12}R_2.
\end{aligned}
$$

For example, differentiating with respect to $A_{01}$ eliminates every term except the one containing that element:

$$\frac{\partial f}{\partial A_{01}}=\phi_0R_1.$$

More generally, using the Kronecker delta:

$$
\begin{aligned}
\frac{\partial f}{\partial A^{(0)}_{ia}}
&=\sum_{p,q}\frac{\partial A^{(0)}_{pq}}{\partial A^{(0)}_{ia}}\phi_pR_q\\
&=\sum_{p,q}\delta_{pi}\delta_{qa}\phi_pR_q\\
&=\phi_iR_a.
\end{aligned}
$$

Collect all derivatives into a matrix of the same shape as the original tensor:

$$
\nabla_{A^{(0)}}f=
\begin{pmatrix}\phi_0R_0&\phi_0R_1&\phi_0R_2\\\phi_1R_0&\phi_1R_1&\phi_1R_2\end{pmatrix}
=\begin{pmatrix}\phi_0\\\phi_1\end{pmatrix}
\begin{pmatrix}R_0&R_1&R_2\end{pmatrix}
=\phi R^\top.
$$

This is the outer product of the feature vector and the environment, with shape $(d,D)$.

### Combine the derivatives

Substitute into the chain rule:

$$
\boxed{\frac{\partial\mathcal L}{\partial A^{(0)}_{ia}}=2(f-y)\phi_i(x_0)R_a}
$$

Equivalently,

$$\boxed{\nabla_{A^{(0)}}\mathcal L=2(f-y)\phi(x_0)R^\top}.$$

This is exactly the implemented gradient:

```python
R = B1 @ B2 @ B3
prediction = forward(network, x)
return 2 * (prediction - y) * np.outer(feature_map(x[0]), R)
```

For the sample `x = [0, 1, 1, 0]`, the target is $y=2$ and the initial prediction is approximately $-1.56714$. Since $\phi(x_0)=(1,0)^\top$, only the first row of $A^{(0)}$ receives a nonzero gradient (assuming a nonzero environment and error).

## 3. Parameter update

Gradient descent updates every element of the selected tensor:

$$
A^{(0)}_{ia}\leftarrow A^{(0)}_{ia}-\eta\frac{\partial\mathcal L}{\partial A^{(0)}_{ia}},
$$

or, in matrix form,

$$\boxed{A^{(0)}\leftarrow A^{(0)}-\eta\nabla_{A^{(0)}}\mathcal L}.$$

```python
network["tensors"][0] -= lr * gradient
```

Repeat the forward pass, gradient computation and parameter update. In this experiment, the other three tensors remain fixed. This demonstrates optimization on one sample, rather than generalization to unseen data.
