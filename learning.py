#--------------------------------
# Imports
import numpy as np
from network_definitions import TN_chain
from forward_pass import forward, feature_map
#--------------------------------


# Network
"""
GENERALIZATION:
Replace the chain-specific network constructor with an arbitrary tensor
network definition containing tensors, topology and index assignments.
"""
network = TN_chain()

# Training sample
x = [0, 1, 1, 0]
y = sum(x)

# Learning parameters
lr = 0.01
epochs = 100

# Loss function
def loss(prediction, target):
    return (prediction - target) ** 2

# Compute the gradients of all tensors
def compute_gradients(network, x, y):
    """
    GENERALIZATION:
    Retrieve tensors dynamically from the network dictionary instead
    of explicitly referencing four individual tensors.
    """
    A0 = network["tensors"][0]
    A1 = network["tensors"][1]
    A2 = network["tensors"][2]
    A3 = network["tensors"][3]

    # Encode input attributes
    phi = [feature_map(xi) for xi in x]

    # Contract the physical indices
    """
    GENERALIZATION:
    Iterate over all tensors and contract their physical indices
    with the corresponding feature vectors.

    Determine the physical axis from the tensor's index assignments
    rather than assuming it is always the first axis.

    Preserve the remaining virtual index assignments for subsequent
    environment contractions.
    """
    B0 = np.tensordot(phi[0], A0, axes=1)
    B1 = np.tensordot(phi[1], A1, axes=1)
    B2 = np.tensordot(phi[2], A2, axes=1)
    B3 = np.tensordot(phi[3], A3, axes=1)

    # Compute left environments
    """
    GENERALIZATION:
    Left and right environments are specific to chain topologies.

    Replace both environment computation blocks with a general
    environment contraction procedure.

    For each target tensor:
        1. Exclude the target tensor from the network.
        2. Contract all remaining feature-contracted tensors.
        3. Leave the virtual indices connected to the target
           tensor open.
        4. Order the remaining indices to match the virtual
           axes of the target tensor.

    For trees, the environment can be constructed by independently
    contracting the branches connected to the target tensor.

    For cyclic networks, these branches may remain connected,
    requiring a joint environment tensor rather than independent
    environment vectors.

    Initially use exact contraction. Later introduce approximate
    environment contraction using belief propagation.
    """
    L1 = B0
    L2 = B0 @ B1
    L3 = B0 @ B1 @ B2

    # Compute right environments
    R0 = B1 @ B2 @ B3
    R1 = B2 @ B3
    R2 = B3

    # Compute the derivative of the loss
    """
    GENERALIZATION:
    The loss derivative is already topology-independent.

    However, forward() must be generalized to construct its
    contraction dynamically from the network's index assignments
    instead of using a hardcoded einsum expression.
    """
    prediction = forward(network, x)
    dL_df = 2 * (prediction - y)

    # Compute gradients using the chain rule
    """
    GENERALIZATION:
    Replace the explicitly defined gradients with a loop over
    all trainable tensors.

    For each tensor, compute the outer product of its physical
    feature vector and its contracted virtual environment.

    The resulting gradient must have the same shape and index
    ordering as the original tensor.

    General mathematical formulation:

        gradient[n] = dL_df * E[n]

    where E[n] is the complete environment of tensor n,
    including its local feature vector.

    This eliminates the distinction between endpoint tensors,
    internal tensors and tensors with arbitrary connectivity.
    """
    gradients = {
        0: dL_df * np.outer(phi[0], R0),
        1: dL_df * np.einsum("i,a,b->iab", phi[1], L1, R1),
        2: dL_df * np.einsum("i,a,b->iab", phi[2], L2, R2),
        3: dL_df * np.outer(phi[3], L3),
    }

    return gradients
#--------------------------------


# Training loop
for epoch in range(epochs):
    gradients = compute_gradients(network, x, y)

    # Update all tensor parameters simultaneously
    for i in network["tensors"]:
        network["tensors"][i] -= lr * gradients[i]

    # Evaluate the updated network
    prediction = forward(network, x)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Prediction = {prediction:.6f}, Loss = {loss(prediction, y):.6f}")
#--------------------------------