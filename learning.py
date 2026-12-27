#--------------------------------
# Imports
import numpy as np
from network_definitions import TN_chain
from forward_pass import forward, feature_map
#--------------------------------


# Network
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

# Compute the gradient of A0
def gradient_A0(network, x, y):
    A1 = network["tensors"][1]
    A2 = network["tensors"][2]
    A3 = network["tensors"][3]

    # Contract the physical indices
    B1 = feature_map(x[1]) @ A1.reshape(2, -1)
    B1 = B1.reshape(3, 3)

    B2 = feature_map(x[2]) @ A2.reshape(2, -1)
    B2 = B2.reshape(3, 3)

    B3 = feature_map(x[3]) @ A3

    # Contract the environment of A0
    R = B1 @ B2 @ B3

    # Compute the gradient using the chain rule
    prediction = forward(network, x)
    return 2 * (prediction - y) * np.outer(feature_map(x[0]), R)
#--------------------------------


# Training loop
for epoch in range(epochs):
    gradient = gradient_A0(network, x, y)

    # Update tensor parameters
    network["tensors"][0] -= lr * gradient

    # Evaluate the updated network
    prediction = forward(network, x)

    if epoch % 10 == 0:
        print(f"Epoch {epoch}: Prediction = {prediction:.6f}, Loss = {loss(prediction, y):.6f}")
#--------------------------------

