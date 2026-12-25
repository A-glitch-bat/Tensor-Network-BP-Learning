# Dictionary of key concepts

## 1. Tensor network mathematics
- **Tensors and index notation:** tensor order, dimensions, free and contracted indices, graphical notation.
- **Tensor operations:** contraction, outer products, reshaping, matricization, SVD and truncation.
- **Tensor network architectures:** MPS, TTN, PEPS and arbitrary graph-based networks.
- **Physical and bond indices:** feature representation, bond dimension, expressivity and parameter count.
- **Gauge freedom and canonical forms:** equivalent tensor representations, normalization and numerical stability.
- **Contraction complexity:** contraction order, intermediate tensor sizes, graph structure and treewidth.

## 2. Data representation and statistical dependencies
- **Tabular data:** numerical and categorical attributes, preprocessing and discretization where appropriate.
- **Feature maps:** local feature vectors and their tensor-product embedding; basis encoding for discrete data.
- **Probability distributions:** joint, marginal and conditional probabilities, normalization and sampling.
- **Information theory:** entropy, mutual information, KL divergence and statistical dependence.
- **Chow–Liu algorithm:** maximum-weight spanning trees based on pairwise mutual information and tree-structured probability models.
- **Data-adaptive topology:** feature ordering, tree construction, additional cyclic edges and complexity control.

## 3. Tensor network classifiers
- **Discriminative learning:** mapping input features to class scores or conditional probabilities.
- **Tensor network prediction:** contraction of encoded inputs with trainable tensors and a class output index.
- **Classification objectives:** cross-entropy, score normalization and regularization.

## 4. Born machines
- **Born rule:** probability proportional to the squared magnitude of a tensor network amplitude.
- **Normalization:** partition function, squared norm and double-layer tensor networks for discrete basis encoding.
- **Generative learning:** maximum likelihood, negative log-likelihood and sampling from the learned distribution.
- **Marginalization and conditioning:** obtaining probabilities for subsets of variables.

## 5. Optimization and training
- **Gradient descent:** parameter updates, learning rates, stochastic and mini-batch optimization.
- **Automatic differentiation:** gradients through tensor contractions and normalization terms.
- **Tensor environments:** contractions of the surrounding network used to compute local gradients.
- **Training strategies:** simultaneous parameter updates versus local sweeping methods.
- **Numerical stability:** initialization, normalization, gradient scaling and convergence.

## 6. Belief propagation and approximate contraction
- **Graphical models and factor graphs:** relationships between local factors, global distributions and tensor networks.
- **Sum-product belief propagation:** message updates, normalization, scheduling and fixed points.
- **Tree versus loopy BP:** exact contraction on trees under appropriate formulations; approximate contraction on cyclic graphs.
- **Tensor network BP:** messages on virtual bonds, double-layer environments and approximate norms.
- **Bethe approximation:** approximate partition functions and the relationship to BP fixed points.
- **Convergence and accuracy:** initialization, damping, stopping criteria and comparison with exact contraction.
- **BP-based training:** approximate environments or normalization during gradient-based optimization; distinction between differentiating through BP and treating messages as fixed.

## 7. Experimental evaluation
- **Baselines:** MPS classifiers and Born machines, gradient-boosted decision trees for classification, Chow–Liu models for generative learning.
- **Metrics:** classification accuracy, negative log-likelihood, training time and parameter count.
- **Exact reference contraction:** evaluate likelihood exactly where feasible and measure BP approximation error separately.
- **Controlled experiments:** topology, bond dimension, graph density, random seeds and BP convergence.
