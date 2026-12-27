#--------------------------------
# Imports
import numpy as np
from network_definitions import TN_chain
#--------------------------------


def feature_map(x):
    """Encode a binary attribute as a local feature vector."""
    return np.array([1.0 - x, x])


def forward(network, x):
    """Evaluate an input sample using exact TN contraction."""

    # Encode individual attributes
    phi = [feature_map(xi) for xi in x]

    # Retrieve network tensors
    A0 = network["tensors"][0]
    A1 = network["tensors"][1]
    A2 = network["tensors"][2]
    A3 = network["tensors"][3]

    # Contract physical and virtual indices
    """
    # Tensor network and its indices:
    #     A0 ----a---- A1 ----b---- A2 ----c---- A3
    #      |            |            |            |
    #      i            j            k            l
    #      |            |            |            |
    #    phi[0]       phi[1]       phi[2]       phi[3]
    #
    #    i, j, k, l    Physical indices     (of dimension 2)
    #      a, b, c 	   Virtual indices      (of dimension 3)
    #       ->         No remaining indices (scalar output)
    """
    result = np.einsum(
        "ia, jab, kbc, lc, i, j, k, l ->",
        A0, A1, A2, A3,
        phi[0], phi[1], phi[2], phi[3],
        optimize=True
    )
    """
    #  First contract each tensor with its local feature vector:
    #   B0[a]    = sum_i A0[i,a]   * phi[0][i]
    #   B1[a,b]  = sum_j A1[j,a,b] * phi[1][j]
    #   B2[b,c]  = sum_k A2[k,b,c] * phi[2][k]
    #   B3[c]    = sum_l A3[l,c]   * phi[3][l]
    #
    # Then perform ordinary matrix multiplication:
    #   result = B0 @ B1 @ B2 @ B3
    #
    # Dimensions:
    #   (1 x D) @ (D x D) @ (D x D) @ (D x 1) = (1 x 1) = scalar
    """
    return result
#--------------------------------


# Main
if __name__ == "__main__":
    x = [0, 1, 1, 0]
    network = TN_chain()

    # Explicitly construct the full weight tensor
    W = np.einsum(
        "ia,jab,kbc,lc->ijkl",
        *network["tensors"].values()
    )

    # Compare both approaches
    expected = W[tuple(x)]
    actual = forward(network, x)

    print("Expected:", expected)
    print("Match:", np.isclose(expected, actual))
#--------------------------------

