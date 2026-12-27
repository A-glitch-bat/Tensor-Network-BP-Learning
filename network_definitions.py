#--------------------------------

# Imports
import numpy as np
from network_generators import (
    make_chain,
    make_ring,
    make_binary_tree,
    make_grid,
)
#--------------------------------


# Network visualization
def display_network(network):
    """Display a chain tensor network in the terminal."""
    n = network["n"]

    # Display virtual connections between tensors
    print(" --- ".join(f"[A{i}]" for i in range(n)))

    # Display physical indices
    print("       ".join(" | " for _ in range(n)))
    print("       ".join(f" s{i}" for i in range(n)))

    # Display tensor dimensions
    print("\nTensor shapes:")
    for i, tensor in network["tensors"].items():
        print(f"A{i}: {tensor.shape}")
#--------------------------------


def TN_chain():
    d = 2  # Physical dimension of TN
    D = 3  # Virtual (bond) dimension of TN

    # Define network topology
    network = make_chain(4)

    # Initialize tensors for each node (with a random number generator)
    rng = np.random.default_rng(42)
    network["tensors"] = {
        0: rng.normal(size=(d, D)),
        1: rng.normal(size=(d, D, D)),
        2: rng.normal(size=(d, D, D)),
        3: rng.normal(size=(d, D)),
    }

    # Define the indices of each tensor
    network["indices"] = {
        0: ("s0", "a"),
        1: ("s1", "a", "b"),
        2: ("s2", "b", "c"),
        3: ("s3", "c"),
    }
    return network
#--------------------------------


# Main
if __name__ == "__main__":
    network = TN_chain()
    display_network(network)
#--------------------------------

